// src/kernels/decode_s50_fast.hip — Roadmap v5 Stage §50.1 (Pass 3): 35B Hardware-Floor Decode Kernels
//
// Strictly Neon-authored, 0 spills, 0 dynamically-indexed local register arrays (GUARDRAILS §1.13),
// 0 grid arrival barriers (GUARDRAILS §1.3), zero UB 4-byte-aligned NT loads (`ld32B_a2_nt`,
// GUARDRAILS §1.15), parameterized on `Spec::*` (`gx::ActiveSpec`), guarded with `if constexpr (Spec::kTP > 1)`.
//
// Included inside `namespace gx::tp2` at the end of `src/kernels/tp2_tier2_t1.hip`.
//
// Runtime toggles (all default ON for `Spec::kEmbd <= 2048` [35B], OFF for QFN):
//   `GX_S50_MASK`  (default 63 on 35B, 0 on QFN; all bits 0..5 ON by default on 35B):
//     bit 0 (1):  HC (default FP32 0-ULP `GX_S50_A8HC=0`; opt-in rev2 8-slice A8 HC `GX_S50_A8HC=1`,
//                 0 `k_hc_rms` launches, 0 new VRAM allocs reusing xn/hc_xn, 0 atomics, <=8.2 KB LDS).
//     bit 1 (2):  Q8H16 dense GEMVs (256-thr 1-row/warp raw-u16 + block-uniform SWZ for K=2048; KTILE TB>=9)
//                 + Fused GDN `qkv+gate+conv+ab` (T=1 & T=2..16) + 8-split 64-thr Lean GDN SSM.
//     bit 2 (4):  Fused `Router` (T=1: 64 blks, or 128/192 w/ opt-in SHARD_SH; T=2..16: opt-in SHARD_SH).
//     bit 3 (8):  Routed MoE (`ld32B_a2_nt`, `KqPack` 8 VGPRs; default 0-ULP FP32 `dot_kq_f32` GU+Down +
//                 T=1 Win-Only N=16 AR + Q6_K sdot4 `lm_head` [4.85e-5 128-tok KLD, 0 router feedback]).
//     bit 4 (16): T=2..16 fast 35B batch suite (comb_ar_2d + parallel down_part fold + TP=1 do_hcw + Win-Only N=16 AR).
//     bit 5 (32): 16-Split NH=4 Head-Group GQA-8 Shared-KV QSA (default ON in mask 63 on 35B; clear bit 5 to disable).
//   `GX_S50_A8HC`  (default 0 on 35B = 0-ULP FP32 HC; 1 = rev2 8-slice A8 HC opt-in).
//   `GX_S50_Q8MOE` (4-bit mask, default 4 on 35B: bit0=Q8_GU [OFF], bit1=Q8_DOWN [OFF],
//                   bit2=Q8_HEAD [ON -> Q6_K sdot4 lm_head, 4.85e-5 128-tok KLD], bit3=SHARD_SH [OFF];
//                   0 = pure 0-ULP bit-exact FP32 MoE+head control [7.60e-13 128-tok KLD]).
#pragma once

namespace s50_fast {

template <typename Spec>
static inline int s50_mask() {
    static const int v = []() {
        const char* e = std::getenv("GX_S50_MASK");
        if (e && *e) return std::atoi(e);
        return Spec::kUseS50Fast35BPath ? 63 : 0;
    }();
    return v;
}

template <typename Spec>
static inline bool s50_f32hc_on() {
    static const int v = []() {
        const char* e = std::getenv("GX_S50_F32HC");
        if (e) return std::atoi(e);
        return Spec::kUseS50Fast35BPath ? 1 : 0;
    }();
    return v != 0;
}

template <typename Spec>
static inline bool s50_rtr_sh_on() {
    static const int v = []() {
        const char* e = std::getenv("GX_S50_RTR_SH");
        if (e) return std::atoi(e);
        return Spec::kUseS50Fast35BPath ? 1 : 0;
    }();
    return v != 0;
}

template <typename Spec>
static inline bool s50_a8hc_on() {
    static const bool on = []() {
        if constexpr (!Spec::kUseS50Fast35BPath) return false;
        const char* e = std::getenv("GX_S50_A8HC");
        return (e && e[0] == '1');
    }();
    return on;
}

template <typename Spec>
static inline int s50_q8moe_mask() {
    static const int m = []() {
        if constexpr (!Spec::kUseS50Fast35BPath) return 0;
        const char* e = std::getenv("GX_S50_Q8MOE");
        if (!e || !*e) return 4;  // Pass 3 rev4 final: 0-ULP FP32 40L + Q8_HEAD (4.85e-5 128-tok KLD!)
        return std::atoi(e);
    }();
    return m;
}

template <typename Spec>
static inline bool s50_q8moe_on() {
    return (s50_q8moe_mask<Spec>() & 1) != 0;
}

template <typename Spec>
static inline bool s50_q8down_on() {
    return (s50_q8moe_mask<Spec>() & 2) != 0;
}

template <typename Spec>
static inline bool s50_q8head_on() {
    return (s50_q8moe_mask<Spec>() & 4) != 0;
}

template <typename Spec>
static inline bool s50_shard_sh_on() {
    return (s50_q8moe_mask<Spec>() & 8) != 0;
}

using s50_u16_a2   = uint16_t __attribute__((aligned(2), may_alias));
using s50_u32_a4   = uint32_t __attribute__((aligned(4), may_alias));
using s50_u32x4_a4 = unsigned int __attribute__((ext_vector_type(4), aligned(4), may_alias));

__device__ __forceinline__ uint16_t ld16_c(const void* p) { return *(const s50_u16_a2*)p; }

__device__ __forceinline__ uint4 ld128_a4_nt(const void* p) {
    const s50_u32x4_a4 v = __builtin_nontemporal_load((const s50_u32x4_a4*)p);
    return make_uint4(v[0], v[1], v[2], v[3]);
}
__device__ __forceinline__ uint32_t ld32_a4_nt(const void* p) {
    return __builtin_nontemporal_load((const s50_u32_a4*)p);
}

// Load 32 bytes from a 2-byte-aligned pointer (`Q6_K` 210B, `Q8_0` 34B) using ONLY 4-byte-aligned
// 128-bit NT loads + 16-bit shift -> ZERO `global_load_ushort` split, ZERO UB (GUARDRAILS §1.15).
__device__ __forceinline__ void ld32B_a2_nt(const uint8_t* p, uint32_t out[8]) {
    if (((uintptr_t)p & 2u) == 0u) {
        const uint4 a = ld128_a4_nt(p + 0);
        const uint4 b = ld128_a4_nt(p + 16);
        out[0] = a.x; out[1] = a.y; out[2] = a.z; out[3] = a.w;
        out[4] = b.x; out[5] = b.y; out[6] = b.z; out[7] = b.w;
    } else {
        const uint8_t* q = p - 2;
        const uint4 a = ld128_a4_nt(q + 0);
        const uint4 b = ld128_a4_nt(q + 16);
        const uint32_t c = ld32_a4_nt(q + 32);
        out[0] = (a.x >> 16) | (a.y << 16);
        out[1] = (a.y >> 16) | (a.z << 16);
        out[2] = (a.z >> 16) | (a.w << 16);
        out[3] = (a.w >> 16) | (b.x << 16);
        out[4] = (b.x >> 16) | (b.y << 16);
        out[5] = (b.y >> 16) | (b.z << 16);
        out[6] = (b.z >> 16) | (b.w << 16);
        out[7] = (b.w >> 16) | (c   << 16);
    }
}

// L1-cached variant of ld32B_a2_nt for Q6_K where lanes ib=0..7 share ql (2x) and qh (4x).
__device__ __forceinline__ void ld32B_a2_c(const uint8_t* p, uint32_t out[8]) {
    if (((uintptr_t)p & 2u) == 0u) {
        const s50_u32x4_a4 a = *(const s50_u32x4_a4*)(p + 0);
        const s50_u32x4_a4 b = *(const s50_u32x4_a4*)(p + 16);
        out[0] = a[0]; out[1] = a[1]; out[2] = a[2]; out[3] = a[3];
        out[4] = b[0]; out[5] = b[1]; out[6] = b[2]; out[7] = b[3];
    } else {
        const uint8_t* q = p - 2;
        const s50_u32x4_a4 a = *(const s50_u32x4_a4*)(q + 0);
        const s50_u32x4_a4 b = *(const s50_u32x4_a4*)(q + 16);
        const uint32_t c = *(const s50_u32_a4*)(q + 32);
        out[0] = (a[0] >> 16) | (a[1] << 16);
        out[1] = (a[1] >> 16) | (a[2] << 16);
        out[2] = (a[2] >> 16) | (a[3] << 16);
        out[3] = (a[3] >> 16) | (b[0] << 16);
        out[4] = (b[0] >> 16) | (b[1] << 16);
        out[5] = (b[1] >> 16) | (b[2] << 16);
        out[6] = (b[2] >> 16) | (b[3] << 16);
        out[7] = (b[3] >> 16) | (c    << 16);
    }
}

__device__ __forceinline__ float warp_sum_32(float v) {
    v += __shfl_xor(v, 16, 32);
    v += __shfl_xor(v,  8, 32);
    v += __shfl_xor(v,  4, 32);
    v += __shfl_xor(v,  2, 32);
    v += __shfl_xor(v,  1, 32);
    return v;
}

__device__ __forceinline__ float warp_sum_16(float v) {
    v += __shfl_xor(v, 8, 32);
    v += __shfl_xor(v, 4, 32);
    v += __shfl_xor(v, 2, 32);
    v += __shfl_xor(v, 1, 32);
    return v;
}

__device__ __forceinline__ void lds_barrier() {
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
}

// Exact 0-ULP 4-tap GDN conv dot locked to k_gdn_qkvz_conv / d4_tree::gdn_conv4_dot (GUARDRAILS §3.10).
__device__ __forceinline__ float conv4_dot_exact(float w0, float h0, float w1, float h1,
                                                 float w2, float h2, float w3, float x) {
    float s = w1 * h1;
    s = fmaf(w0, h0, s);
    s = fmaf(w2, h2, s);
    s = fmaf(w3, x, s);
    return s;
}

// Quantize 32 floats (8 consecutive lanes x float4) into int8 + float scale in LDS.
__device__ __forceinline__ void quant4_lds(float4 v, uint32_t* qout, float* dout, bool lead) {
    float am = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
    am = fmaxf(am, __shfl_xor(am, 4, 32));
    am = fmaxf(am, __shfl_xor(am, 2, 32));
    am = fmaxf(am, __shfl_xor(am, 1, 32));
    const float d = am / 127.0f;
    const float id = (d > 0.0f) ? (127.0f / am) : 0.0f;
    auto cl = [](int q) -> uint32_t {
        if (q > 127) q = 127;
        if (q < -127) q = -127;
        return (uint32_t)(uint8_t)(int8_t)q;
    };
    *qout = cl(__float2int_rn(v.x * id))
          | (cl(__float2int_rn(v.y * id)) << 8)
          | (cl(__float2int_rn(v.z * id)) << 16)
          | (cl(__float2int_rn(v.w * id)) << 24);
    if (lead) *dout = d;
}

// ============================================================================
// 1. Hoisted Raw-u16 + Block-Uniform Swizzled NT Q8H16 (`dm16==10`) & I8SoA (`dm16==0`)
//    - Deferred `h2f(uint16_t)` avoids LLVM `s_waitcnt` serialization -> 620.6 GB/s (probe_s50_bw!)
//    - Block-uniform `swz = ((int)(row >> 3) & 3) << 5` for K == 2048 -> 0-ULP identical across
//      T=1 (`q8h16_row_dot_nt`), T=2..8 (`w6b_dot_q8_row`), AND T=9..16 (`s50_dot_q8_ktile`)!
// ============================================================================
template <int K_CONST = 0>
__device__ __forceinline__ float q8h16_row_dot_nt(const void* __restrict__ Wq,
                                                  const void* __restrict__ Wd,
                                                  const gxi::BlockQ8_1* __restrict__ bq,
                                                  int64_t row, int64_t K_rt, int lane) {
    const int64_t K = (K_CONST > 0) ? (int64_t)K_CONST : K_rt;
    const int64_t ng = K >> 4;
    const int64_t nb = K >> 5;
    const int8_t* wrow = (const int8_t*)Wq + row * K;
    const uint16_t* drow = (const uint16_t*)Wd + row * nb;
    const int off = (lane & 1) << 4;
    float acc = 0.0f;

    if constexpr (K_CONST == 512) {
        const uint4 w0 = gx::gx_ld_nt_u4<true>(wrow + (lane << 4));
        const uint16_t d0 = drow[lane >> 1];
        const gxi::BlockQ8_1& bk = bq[lane >> 1];
        const uint4 qx = *(const uint4*)(bk.qs + off);
        int a = gxi::sdot4((int)w0.x, (int)qx.x, 0);
        a = gxi::sdot4((int)w0.y, (int)qx.y, a);
        a = gxi::sdot4((int)w0.z, (int)qx.z, a);
        a = gxi::sdot4((int)w0.w, (int)qx.w, a);
        acc = fmaf(h2f(d0) * bk.d, (float)a, acc);
    } else if constexpr (K_CONST == 2048) {
        // Block-uniform channel swizzle matching T=2..8 w6b & T=9..16 KTILE exactly!
        const int swz = ((int)(row >> 3) & 3) << 5;
        const int g0 = (lane +  0 + swz) & 127;
        const int g1 = (lane + 32 + swz) & 127;
        const int g2 = (lane + 64 + swz) & 127;
        const int g3 = (lane + 96 + swz) & 127;
        const uint4 w0 = gx::gx_ld_nt_u4<true>(wrow + (g0 << 4));
        const uint4 w1 = gx::gx_ld_nt_u4<true>(wrow + (g1 << 4));
        const uint4 w2 = gx::gx_ld_nt_u4<true>(wrow + (g2 << 4));
        const uint4 w3 = gx::gx_ld_nt_u4<true>(wrow + (g3 << 4));
        const uint16_t d0 = drow[g0 >> 1];
        const uint16_t d1 = drow[g1 >> 1];
        const uint16_t d2 = drow[g2 >> 1];
        const uint16_t d3 = drow[g3 >> 1];
        auto step = [&](const uint4& w, uint16_t dh, int bl) {
            const gxi::BlockQ8_1& bk = bq[bl];
            const uint4 qx = *(const uint4*)(bk.qs + off);
            int a = gxi::sdot4((int)w.x, (int)qx.x, 0);
            a = gxi::sdot4((int)w.y, (int)qx.y, a);
            a = gxi::sdot4((int)w.z, (int)qx.z, a);
            a = gxi::sdot4((int)w.w, (int)qx.w, a);
            acc = fmaf(h2f(dh) * bk.d, (float)a, acc);
        };
        step(w0, d0, g0 >> 1);
        step(w1, d1, g1 >> 1);
        step(w2, d2, g2 >> 1);
        step(w3, d3, g3 >> 1);
    } else if constexpr (K_CONST == 4096) {
#pragma unroll
        for (int ch = 0; ch < 2; ++ch) {
            const int g0 = ch * 128 + lane;
            const uint4 w0 = gx::gx_ld_nt_u4<true>(wrow + ((g0 +  0) << 4));
            const uint4 w1 = gx::gx_ld_nt_u4<true>(wrow + ((g0 + 32) << 4));
            const uint4 w2 = gx::gx_ld_nt_u4<true>(wrow + ((g0 + 64) << 4));
            const uint4 w3 = gx::gx_ld_nt_u4<true>(wrow + ((g0 + 96) << 4));
            const uint16_t d0 = drow[(g0 +  0) >> 1];
            const uint16_t d1 = drow[(g0 + 32) >> 1];
            const uint16_t d2 = drow[(g0 + 64) >> 1];
            const uint16_t d3 = drow[(g0 + 96) >> 1];
            auto step = [&](const uint4& w, uint16_t dh, int bl) {
                const gxi::BlockQ8_1& bk = bq[bl];
                const uint4 qx = *(const uint4*)(bk.qs + off);
                int a = gxi::sdot4((int)w.x, (int)qx.x, 0);
                a = gxi::sdot4((int)w.y, (int)qx.y, a);
                a = gxi::sdot4((int)w.z, (int)qx.z, a);
                a = gxi::sdot4((int)w.w, (int)qx.w, a);
                acc = fmaf(h2f(dh) * bk.d, (float)a, acc);
            };
            step(w0, d0, (g0 +  0) >> 1);
            step(w1, d1, (g0 + 32) >> 1);
            step(w2, d2, (g0 + 64) >> 1);
            step(w3, d3, (g0 + 96) >> 1);
        }
    } else {
        int64_t g = lane;
        for (; g + 96 < ng; g += 128) {
            const uint4 w0 = gx::gx_ld_nt_u4<true>(wrow + ((g +  0) << 4));
            const uint4 w1 = gx::gx_ld_nt_u4<true>(wrow + ((g + 32) << 4));
            const uint4 w2 = gx::gx_ld_nt_u4<true>(wrow + ((g + 64) << 4));
            const uint4 w3 = gx::gx_ld_nt_u4<true>(wrow + ((g + 96) << 4));
            const uint16_t d0 = drow[(g +  0) >> 1];
            const uint16_t d1 = drow[(g + 32) >> 1];
            const uint16_t d2 = drow[(g + 64) >> 1];
            const uint16_t d3 = drow[(g + 96) >> 1];
            auto step = [&](const uint4& w, uint16_t dh, int64_t bl) {
                const gxi::BlockQ8_1& bk = bq[bl];
                const uint4 qx = *(const uint4*)(bk.qs + off);
                int a = gxi::sdot4((int)w.x, (int)qx.x, 0);
                a = gxi::sdot4((int)w.y, (int)qx.y, a);
                a = gxi::sdot4((int)w.z, (int)qx.z, a);
                a = gxi::sdot4((int)w.w, (int)qx.w, a);
                acc = fmaf(h2f(dh) * bk.d, (float)a, acc);
            };
            step(w0, d0, (g +  0) >> 1);
            step(w1, d1, (g + 32) >> 1);
            step(w2, d2, (g + 64) >> 1);
            step(w3, d3, (g + 96) >> 1);
        }
        for (; g < ng; g += 32) {
            const uint4 w = gx::gx_ld_nt_u4<true>(wrow + (g << 4));
            const uint16_t d = drow[g >> 1];
            const gxi::BlockQ8_1& bk = bq[g >> 1];
            const uint4 qx = *(const uint4*)(bk.qs + off);
            int a = gxi::sdot4((int)w.x, (int)qx.x, 0);
            a = gxi::sdot4((int)w.y, (int)qx.y, a);
            a = gxi::sdot4((int)w.z, (int)qx.z, a);
            a = gxi::sdot4((int)w.w, (int)qx.w, a);
            acc = fmaf(h2f(d) * bk.d, (float)a, acc);
        }
    }
    return gxi::warp_red(acc);
}

// Hoisted 4-way split-load NT I8SoA (`dm16 == 0`) dot (matches T=2..16 ascending order!).
template <int K_CONST>
__device__ __forceinline__ float i8soa_dm0_row_dot_nt(const int8_t* __restrict__ Wq,
                                                      const float2* __restrict__ Wdm,
                                                      const gxi::BlockQ8_1* __restrict__ bq,
                                                      int64_t row, int lane) {
    static_assert((K_CONST % 512) == 0, "i8soa_dm0_row_dot_nt expects K % 512 == 0");
    constexpr int kNg = K_CONST >> 4;
    constexpr int kNb = K_CONST >> 5;
    const int8_t* wrow = Wq + row * K_CONST;
    const float2* drow = Wdm + row * kNb;
    const int off = (lane & 1) << 4;
    float acc = 0.0f;
    if constexpr (kNg == 128 || kNg == 256) {
        constexpr int kChunks = kNg / 128;
#pragma unroll
        for (int ch = 0; ch < kChunks; ++ch) {
            const int g0 = ch * 128 + lane;
            const uint4 w0 = gx::gx_ld_nt_u4<true>(wrow + ((g0 +  0) << 4));
            const uint4 w1 = gx::gx_ld_nt_u4<true>(wrow + ((g0 + 32) << 4));
            const uint4 w2 = gx::gx_ld_nt_u4<true>(wrow + ((g0 + 64) << 4));
            const uint4 w3 = gx::gx_ld_nt_u4<true>(wrow + ((g0 + 96) << 4));
            const float2 dm0 = drow[(g0 +  0) >> 1];
            const float2 dm1 = drow[(g0 + 32) >> 1];
            const float2 dm2 = drow[(g0 + 64) >> 1];
            const float2 dm3 = drow[(g0 + 96) >> 1];
            auto step = [&](const uint4& w, const float2& dm, int bl) {
                const gxi::BlockQ8_1& bk = bq[bl];
                const uint4 qx = *(const uint4*)(bk.qs + off);
                int a = gxi::sdot4((int)w.x, (int)qx.x, 0);
                a = gxi::sdot4((int)w.y, (int)qx.y, a);
                a = gxi::sdot4((int)w.z, (int)qx.z, a);
                a = gxi::sdot4((int)w.w, (int)qx.w, a);
                const float sy = off ? bk.sy1 : bk.sy0;
                acc = fmaf(dm.x * bk.d, (float)a, acc) - dm.y * (bk.d * sy);
            };
            step(w0, dm0, (g0 +  0) >> 1);
            step(w1, dm1, (g0 + 32) >> 1);
            step(w2, dm2, (g0 + 64) >> 1);
            step(w3, dm3, (g0 + 96) >> 1);
        }
    } else {
        for (int g = lane; g < kNg; g += 32) {
            const uint4 w = gx::gx_ld_nt_u4<true>(wrow + (g << 4));
            const float2 dm = drow[g >> 1];
            const gxi::BlockQ8_1& bk = bq[g >> 1];
            const uint4 qx = *(const uint4*)(bk.qs + off);
            int a = gxi::sdot4((int)w.x, (int)qx.x, 0);
            a = gxi::sdot4((int)w.y, (int)qx.y, a);
            a = gxi::sdot4((int)w.z, (int)qx.z, a);
            a = gxi::sdot4((int)w.w, (int)qx.w, a);
            const float sy = off ? bk.sy1 : bk.sy0;
            acc = fmaf(dm.x * bk.d, (float)a, acc) - dm.y * (bk.d * sy);
        }
    }
    return gxi::warp_red(acc);
}

// Certified K=512-tiled LDS batch Q8H16 (`DM16==10`) & I8SoA (`DM16==0`) block-wide dot for TB >= 9
// (65 VGPR, 0 spills, 12 KB LDS at TB=16, 100% 0-ULP bit-exact to T=1..8!).
// Caller MUST be a 256-thread block with block-uniform `row_blk = (int)(row >> 3)` (all 8 warps share `tile`).
template <int DM16, int TB>
__device__ __forceinline__ void s50_dot_q8_ktile(const void* __restrict__ Wq,
                                                 const void* __restrict__ Wdm,
                                                 const gxi::BlockQ8_1* __restrict__ bq_t,
                                                 int64_t row, int64_t M, int64_t K,
                                                 int tid, int lane, int row_blk,
                                                 gxi::BlockQ8_1 (*sh_bq)[16], float* acc) {
    const int64_t nb = K >> 5;
    const int ntiles = (int)(K >> 9);  // K / 512 (4 for 2048, 8 for 4096)
    const int half = (lane & 1) << 4;
    const bool valid = (row < M);
    const int8_t* wrow = (const int8_t*)Wq + row * K;
    const int swz_tile = (DM16 == 10 && K == 2048) ? (row_blk & 3) : 0;
#pragma unroll
    for (int t = 0; t < TB; ++t) acc[t] = 0.0f;

    const int total_u4 = TB * 16 * 3;  // 48 B = 3 x uint4 per BlockQ8_1
    for (int ti = 0; ti < ntiles; ++ti) {
        const int tile = (DM16 == 10 && K == 2048) ? ((ti + swz_tile) & 3) : ti;
        const int b_base = tile << 4;
        for (int idx = tid; idx < total_u4; idx += 256) {
            const int blk_idx = idx / 3;
            const int vec_idx = idx - blk_idx * 3;
            const int t = blk_idx >> 4;
            const int b = blk_idx & 15;
            const uint4* src = (const uint4*)(bq_t + (size_t)t * (size_t)nb + b_base + b);
            uint4* dst = (uint4*)(&sh_bq[t][b]);
            dst[vec_idx] = src[vec_idx];
        }
        __syncthreads();
        if (valid) {
            const int g0 = (tile << 5) + lane;
            const int bl = lane >> 1;
            const uint4 w = gx::gx_ld_nt_u4<true>(wrow + ((size_t)g0 << 4));
            if constexpr (DM16 == 10) {
                const float d = h2f(((const uint16_t*)Wdm)[row * nb + b_base + bl]);
#pragma unroll
                for (int t = 0; t < TB; ++t) {
                    const gxi::BlockQ8_1& bk = sh_bq[t][bl];
                    const uint4 qx = *(const uint4*)(bk.qs + half);
                    int a = gxi::sdot4((int)w.x, (int)qx.x, 0);
                    a = gxi::sdot4((int)w.y, (int)qx.y, a);
                    a = gxi::sdot4((int)w.z, (int)qx.z, a);
                    a = gxi::sdot4((int)w.w, (int)qx.w, a);
                    acc[t] = fmaf(d * bk.d, (float)a, acc[t]);
                }
            } else {
                const float2 dm = ((const float2*)Wdm)[row * nb + b_base + bl];
#pragma unroll
                for (int t = 0; t < TB; ++t) {
                    const gxi::BlockQ8_1& bk = sh_bq[t][bl];
                    const uint4 qx = *(const uint4*)(bk.qs + half);
                    int a = gxi::sdot4((int)w.x, (int)qx.x, 0);
                    a = gxi::sdot4((int)w.y, (int)qx.y, a);
                    a = gxi::sdot4((int)w.z, (int)qx.z, a);
                    a = gxi::sdot4((int)w.w, (int)qx.w, a);
                    const float sy = half ? bk.sy1 : bk.sy0;
                    acc[t] = fmaf(dm.x * bk.d, (float)a, acc[t]) - dm.y * (bk.d * sy);
                }
            }
        }
        __syncthreads();
    }
    if (valid) {
#pragma unroll
        for (int t = 0; t < TB; ++t) acc[t] = gxi::warp_red(acc[t]);
    }
}

// §50.2 Rev5g: 0-ULP K=1024-tiled LDS batch Q8H16 (`DM16==10`) dot for TB=2..8 (<= 12.3 KB LDS, 4 WGs/CU!)
// Preloads `w0, w1` BEFORE `lds_barrier()` so weight HBM hides behind LDS staging; 100% 0-ULP to T=1 & w6b!
template <int TB>
__device__ __forceinline__ void s50_dot_q8_lds32(const void* __restrict__ Wq,
                                                 const void* __restrict__ Wdm,
                                                 const gxi::BlockQ8_1* __restrict__ bq_t,
                                                 int64_t row, int64_t M, int64_t K,
                                                 int tid, int lane, int row_blk,
                                                 gxi::BlockQ8_1 (*sh_bq)[32], float* acc) {
    const int64_t nb = K >> 5;
    const int ntiles = (int)(K >> 10);  // K / 1024 (2 for 2048, 4 for 4096)
    const int half = (lane & 1) << 4;
    const int b_lane = lane >> 1;
    const bool valid = (row < M);
    const int8_t* wrow = (const int8_t*)Wq + row * K;
    const uint16_t* drow = (const uint16_t*)Wdm + row * nb;
    const int swz = (K == 2048) ? ((row_blk & 3) << 5) : 0;
#pragma unroll
    for (int t = 0; t < TB; ++t) acc[t] = 0.0f;

    const int total_u4 = TB * 32 * 3;  // 48 B = 3 x uint4 per BlockQ8_1
    for (int ti = 0; ti < ntiles; ++ti) {
        const int g0 = (K == 2048) ? ((lane + ti * 64 +  0 + swz) & 127) : (ti * 64 + lane);
        const int g1 = (K == 2048) ? ((lane + ti * 64 + 32 + swz) & 127) : (ti * 64 + 32 + lane);
        uint4 w0{}, w1{};
        float f0 = 0.0f, f1 = 0.0f;
        if (valid) {
            w0 = gx::gx_ld_nt_u4<true>(wrow + ((size_t)g0 << 4));
            w1 = gx::gx_ld_nt_u4<true>(wrow + ((size_t)g1 << 4));
            f0 = h2f(drow[g0 >> 1]);
            f1 = h2f(drow[g1 >> 1]);
        }
        const int b_base = (K == 2048) ? ((swz >> 1) + ti * 32) : (ti * 32);
        for (int idx = tid; idx < total_u4; idx += 256) {
            const int blk_idx = idx / 3;
            const int vec_idx = idx - blk_idx * 3;
            const int t = blk_idx >> 5;
            const int b = blk_idx & 31;
            const int b_src = (K == 2048) ? ((b_base + b) & 63) : (b_base + b);
            const uint4* src = (const uint4*)(bq_t + (size_t)t * (size_t)nb + (size_t)b_src);
            uint4* dst = (uint4*)(&sh_bq[t][b]);
            dst[vec_idx] = src[vec_idx];
        }
        lds_barrier();
        if (valid) {
#pragma unroll
            for (int t = 0; t < TB; ++t) {
                {
                    const gxi::BlockQ8_1& bk = sh_bq[t][b_lane];
                    const uint4 qx = *(const uint4*)(bk.qs + half);
                    int a = gxi::sdot4((int)w0.x, (int)qx.x, 0);
                    a = gxi::sdot4((int)w0.y, (int)qx.y, a);
                    a = gxi::sdot4((int)w0.z, (int)qx.z, a);
                    a = gxi::sdot4((int)w0.w, (int)qx.w, a);
                    acc[t] = fmaf(f0 * bk.d, (float)a, acc[t]);
                }
                {
                    const gxi::BlockQ8_1& bk = sh_bq[t][16 + b_lane];
                    const uint4 qx = *(const uint4*)(bk.qs + half);
                    int a = gxi::sdot4((int)w1.x, (int)qx.x, 0);
                    a = gxi::sdot4((int)w1.y, (int)qx.y, a);
                    a = gxi::sdot4((int)w1.z, (int)qx.z, a);
                    a = gxi::sdot4((int)w1.w, (int)qx.w, a);
                    acc[t] = fmaf(f1 * bk.d, (float)a, acc[t]);
                }
            }
        }
        if (ti + 1 < ntiles) lds_barrier();
    }
    if (valid) {
#pragma unroll
        for (int t = 0; t < TB; ++t) acc[t] = gxi::warp_red(acc[t]);
    }
}

// ============================================================================
// 2. Bit 0: Unified Split-K A8 HC (TB = 1..16, 0 `k_hc_rms` launches, 0 new VRAM!)
//    - Reuses `P.xn` (T=1, 8192 floats) / `S.hc_xn` (T=2..16, TB*8192 floats) for:
//        part[TB][8][260] (2,080 floats/tok: 0..255 hc_down + 256..259 hc_inj)
//        ss_out[TB][8]    (8 floats/tok, right after part)
//      Total = 2,088 floats/tok << 8,192 floats/tok!
//    - Down: dim3(17, 8) = 136 blks x 256 thr (`rg < 16`: 16 rows/blk A8 sdot4 + `ss_out` on `rg < TB`;
//      `rg == 16`: 4 BF16 hc_inj rows in FP32). Token chunk `CH = min(TB, 8)` -> <= 9.2 KB LDS!
//    - Up:   64 blks x 256 thr (32 cols/blk = 1 BlockQ8_1/blk -> 0 atomics; `bx == 0` publishes
//      `inject` & `rs`; writes `mdst` + `mq8` via `ibq_make_reg_warp`).
//    - 100% 0-ULP BIT-EXACT `T=1 == T=2..16` (exact same two kernels for TB=1 and TB=2..16!).
// ============================================================================
static constexpr int kHcPartRowStride = 260;  // 256 hc_down + 4 hc_inj

template <typename Spec, int TB>
__global__ void __launch_bounds__(256, 4)
k_hc_down_splitk_a8_s50(const float* __restrict__ R_t, const float* __restrict__ gamma,
                        const uint16_t* __restrict__ inj_w, const void* __restrict__ wdown,
                        float* __restrict__ scratch) {
    GX_KACQ();
    static constexpr int kHc = Spec::kHc;
    static constexpr int kD  = Spec::kD;
    static constexpr int kLR = Spec::kLR;
    static constexpr int CH  = (TB <= 7) ? TB : 7;
    static_assert(kHc == 4 && kD == 8192 && kLR == 256 && TB >= 1 && TB <= 16,
                  "k_hc_down_splitk_a8_s50 expects 35B HC geometry");

    const int rg = (int)blockIdx.x;     // 0..15 hc_down, 16 hc_inj
    const int slice = (int)blockIdx.y;  // 0..7 (8 slices of 1024)
    const int tid = (int)threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int e0 = slice * 1024;

    float* part   = scratch;
    float* ss_out = scratch + (size_t)TB * 8u * (size_t)kHcPartRowStride;

    if (rg == 16) {
        // 4 BF16 hc_inj rows (warps 0..3 -> stream c = wid; 32 elems/lane = 4 x uint4 BF16 loads).
        if (wid >= 4) return;
        const uint16_t* irow = inj_w + (size_t)wid * (size_t)kD + (size_t)e0;
        uint4 iv[4];
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            iv[q] = gx::gx_ld_nt_u4<true>(irow + (size_t)(lane + 32 * q) * 8u);
        }
        float4 ga[4], gb[4];
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const int o = e0 + (lane + 32 * q) * 8;
            ga[q] = *(const float4*)(gamma + o);
            gb[q] = *(const float4*)(gamma + o + 4);
        }
#pragma unroll 1
        for (int k = 0; k < TB; ++k) {
            const float* Rk = R_t + (size_t)k * (size_t)kD;
            float s = 0.0f;
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                const int o = e0 + (lane + 32 * q) * 8;
                const float4 ra = *(const float4*)(Rk + o);
                const float4 rb = *(const float4*)(Rk + o + 4);
                const uint4 w = iv[q];
                s = fmaf(bf2f((uint16_t)(w.x & 0xFFFFu)), ra.x * ga[q].x, s);
                s = fmaf(bf2f((uint16_t)(w.x >> 16)),     ra.y * ga[q].y, s);
                s = fmaf(bf2f((uint16_t)(w.y & 0xFFFFu)), ra.z * ga[q].z, s);
                s = fmaf(bf2f((uint16_t)(w.y >> 16)),     ra.w * ga[q].w, s);
                s = fmaf(bf2f((uint16_t)(w.z & 0xFFFFu)), rb.x * gb[q].x, s);
                s = fmaf(bf2f((uint16_t)(w.z >> 16)),     rb.y * gb[q].y, s);
                s = fmaf(bf2f((uint16_t)(w.w & 0xFFFFu)), rb.z * gb[q].z, s);
                s = fmaf(bf2f((uint16_t)(w.w >> 16)),     rb.w * gb[q].w, s);
            }
            const float vr = warp_sum_32(s);
            if (lane == 0)
                part[((size_t)k * 8u + (size_t)slice) * (size_t)kHcPartRowStride + 256u + (size_t)wid] = vr;
        }
        return;
    }

    // Issue ALL hc_down NT weight loads FIRST so DRAM overlaps R*gamma staging!
    const int8_t* codes = (const int8_t*)wdown;
    const uint16_t* scales = (const uint16_t*)(codes + (size_t)kLR * (size_t)kD);
    uint2 wq[2][4];
    uint16_t wd[2][4];
#pragma unroll
    for (int r = 0; r < 2; ++r) {
        const int row = (rg * 8 + wid) * 2 + r;
        const uint2* wp = (const uint2*)(codes + (size_t)row * (size_t)kD + (size_t)e0);
        const uint16_t* sp = scales + (size_t)row * 256u + (size_t)(e0 >> 5);
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            wq[r][q] = gx::gx_ld_nt_u2<true>(wp + lane + 32 * q);
            wd[r][q] = sp[(lane + 32 * q) >> 2];
        }
    }

    __shared__ __align__(16) uint32_t xq[CH][256];
    __shared__ float xd[CH][32];
    __shared__ float sq[8];

    // Exact per-slice sum-of-squares for token k == rg (rg in 0..15 covers all TB <= 16!).
    if (rg < TB) {
        const float4 rv = *(const float4*)(R_t + (size_t)rg * (size_t)kD + (size_t)e0 + (size_t)tid * 4u);
        const float s = warp_sum_32(fmaf(rv.w, rv.w, fmaf(rv.z, rv.z, fmaf(rv.y, rv.y, rv.x * rv.x))));
        if (lane == 0) sq[wid] = s;
    }

    for (int k0 = 0; k0 < TB; k0 += CH) {
        const int kc_n = (TB - k0 < CH) ? (TB - k0) : CH;
        for (int it = tid; it < kc_n * 256; it += 256) {
            const int kc = it >> 8;
            const int f  = it & 255;
            const int k  = k0 + kc;
            const int i  = f << 2;
            const float4 rv = *(const float4*)(R_t + (size_t)k * (size_t)kD + (size_t)e0 + (size_t)i);
            const float4 gv = *(const float4*)(gamma + (size_t)e0 + (size_t)i);
            const float4 v  = make_float4(rv.x * gv.x, rv.y * gv.y, rv.z * gv.z, rv.w * gv.w);
            quant4_lds(v, &xq[kc][f], &xd[kc][f >> 3], (f & 7) == 0);
        }
        lds_barrier();
        if (k0 == 0 && rg < TB && tid == 0) {
            ss_out[rg * 8 + slice] = ((sq[0] + sq[1]) + (sq[2] + sq[3])) +
                                     ((sq[4] + sq[5]) + (sq[6] + sq[7]));
        }
#pragma unroll 1
        for (int kc = 0; kc < kc_n; ++kc) {
            const int k = k0 + kc;
            float acc0 = 0.0f, acc1 = 0.0f;
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                const int ch = lane + 32 * q;
                const uint2 av = *(const uint2*)(&xq[kc][ch * 2]);
                const float ad = xd[kc][ch >> 2];
                int i0 = gxi::sdot4((int)wq[0][q].x, (int)av.x, 0);
                i0 = gxi::sdot4((int)wq[0][q].y, (int)av.y, i0);
                acc0 = fmaf(h2f(wd[0][q]) * ad, (float)i0, acc0);
                int i1 = gxi::sdot4((int)wq[1][q].x, (int)av.x, 0);
                i1 = gxi::sdot4((int)wq[1][q].y, (int)av.y, i1);
                acc1 = fmaf(h2f(wd[1][q]) * ad, (float)i1, acc1);
            }
            const float v0 = warp_sum_32(acc0);
            const float v1 = warp_sum_32(acc1);
            if (lane == 0) {
                const int r0 = (rg * 8 + wid) * 2;
                float* po = part + ((size_t)k * 8u + (size_t)slice) * (size_t)kHcPartRowStride;
                po[r0 + 0] = v0;
                po[r0 + 1] = v1;
            }
        }
        if (k0 + CH < TB) lds_barrier();
    }
}

template <typename Spec, int TB>
__global__ void __launch_bounds__(256, 4)
k_hc_up_splitk_a8_s50(const float* __restrict__ scratch, const float* __restrict__ R_t,
                      const float* __restrict__ gamma, const void* __restrict__ wup,
                      float* __restrict__ mdst, gxi::BlockQ8_1* __restrict__ mq8,
                      float* __restrict__ inject_out, float* __restrict__ rs_out) {
    GX_KACQ();
    static constexpr int kHc = Spec::kHc;
    static constexpr int kEmbd = Spec::kEmbd;
    static constexpr int kD  = Spec::kD;
    static constexpr int kLR = Spec::kLR;
    static constexpr float kInvHc = 1.0f / (float)kHc;
    static_assert(kHc == 4 && kEmbd == 2048 && kLR == 256 && TB >= 1 && TB <= 16,
                  "k_hc_up_splitk_a8_s50 expects 35B HC geometry");

    const float* part  = scratch;
    const float* ss_in = scratch + (size_t)TB * 8u * (size_t)kHcPartRowStride;
    const int8_t* codes = (const int8_t*)wup;
    const uint16_t* scales = (const uint16_t*)(codes + (size_t)kD * (size_t)kLR);

    const int tid = (int)threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int bx = (int)blockIdx.x;  // 0..63 (32 cols/blk = 1 exact BlockQ8_1!)
    const int rr = lane >> 3;
    const int b  = lane & 7;
    const int d_loc = wid * 4 + rr;
    const int d0 = bx << 5;
    const int d  = d0 + d_loc;

    __shared__ float rs[TB][4];
    __shared__ __align__(16) uint32_t loq[TB][64];
    __shared__ float lod[TB][8];
    __shared__ float sh_g[TB][4][32];

    if (tid < TB * 4) {
        const int k = tid >> 2;
        const int cs = tid & 3;
        const float r = rsqrtf((ss_in[k * 8 + 2 * cs] + ss_in[k * 8 + 2 * cs + 1]) / (float)kEmbd + kRmsEps);
        rs[k][cs] = r;
        if (bx == 0 && rs_out) rs_out[tid] = r;
    }
    lds_barrier();

    // Block 0 folds inject[k][0..3] in parallel with lo fold (0 extra launches!).
    if (bx == 0 && tid < TB * 4) {
        const int k = tid >> 2;
        const int c = tid & 3;
        const float* pk = part + (size_t)k * 8u * (size_t)kHcPartRowStride + 256u + (size_t)c;
        float s = 0.0f;
#pragma unroll
        for (int cs = 0; cs < 4; ++cs) {
            s = fmaf(rs[k][cs],
                     pk[(size_t)(2 * cs) * (size_t)kHcPartRowStride] +
                     pk[(size_t)(2 * cs + 1) * (size_t)kHcPartRowStride],
                     s);
        }
        inject_out[tid] = s;
    }

    for (int it = tid; it < TB * 64; it += 256) {
        const int k = it >> 6;
        const int f = it & 63;
        auto fold1 = [&](int j) -> float {
            const float* p = part + (size_t)k * 8u * (size_t)kHcPartRowStride + (size_t)j;
            float s = 0.0f;
#pragma unroll
            for (int cs = 0; cs < 4; ++cs) {
                s = fmaf(rs[k][cs],
                         p[(size_t)(2 * cs) * (size_t)kHcPartRowStride] +
                         p[(size_t)(2 * cs + 1) * (size_t)kHcPartRowStride],
                         s);
            }
            return silu_f(s * kInvHc);
        };
        float4 lv = make_float4(fold1(f * 4 + 0), fold1(f * 4 + 1),
                                fold1(f * 4 + 2), fold1(f * 4 + 3));
        quant4_lds(lv, &loq[k][f], &lod[k][f >> 3], (f & 7) == 0);
    }
    lds_barrier();

#pragma unroll 1
    for (int c = 0; c < 4; ++c) {
        const size_t gi = (size_t)c * (size_t)kEmbd + (size_t)d;
        const int8_t* cp = codes + gi * (size_t)kLR + (size_t)b * 32u;
        const uint4 c0 = gx::gx_ld_nt_u4<true>(cp + 0);
        const uint4 c1 = gx::gx_ld_nt_u4<true>(cp + 16);
        const uint16_t dh = scales[gi * 8u + (size_t)b];
        const float sc = h2f(dh);
#pragma unroll
        for (int k = 0; k < TB; ++k) {
            const uint4 q0 = *(const uint4*)(&loq[k][b * 8 + 0]);
            const uint4 q1 = *(const uint4*)(&loq[k][b * 8 + 4]);
            int i0 = gxi::sdot4((int)c0.x, (int)q0.x, 0);
            i0 = gxi::sdot4((int)c0.y, (int)q0.y, i0);
            i0 = gxi::sdot4((int)c0.z, (int)q0.z, i0);
            i0 = gxi::sdot4((int)c0.w, (int)q0.w, i0);
            i0 = gxi::sdot4((int)c1.x, (int)q1.x, i0);
            i0 = gxi::sdot4((int)c1.y, (int)q1.y, i0);
            i0 = gxi::sdot4((int)c1.z, (int)q1.z, i0);
            i0 = gxi::sdot4((int)c1.w, (int)q1.w, i0);
            float st = (sc * lod[k][b]) * (float)i0;
            st += __shfl_xor(st, 4, 32);
            st += __shfl_xor(st, 2, 32);
            st += __shfl_xor(st, 1, 32);
            if (b == 0) sh_g[k][c][d_loc] = st;
        }
    }
    lds_barrier();

    for (int k = wid; k < TB; k += 8) {
        const int di = d0 + lane;
        float m = 0.0f;
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            const size_t gi = (size_t)c * (size_t)kEmbd + (size_t)di;
            m += (R_t[(size_t)k * (size_t)kD + gi] * gamma[gi] * rs[k][c]) * sigm_f(sh_g[k][c][lane]);
        }
        const float mv = kInvHc * m;
        mdst[(size_t)k * (size_t)kEmbd + (size_t)di] = mv;
        if (mq8)
            gxi::ibq_make_reg_warp(mv, mq8 + (size_t)k * (size_t)(kEmbd >> 5) + bx, lane);
    }
}

// FP32 fallback HC kernels (kept for GX_S50_A8HC=0 4K sym_KLD control — exact 0-ULP to dc9d780!)
template <typename Spec>
__global__ void __launch_bounds__(128, 8)
k_hc_rms_down_inj_t1_fp32_s50(Args P) {
    GX_KACQ();
    static constexpr int kHc = Spec::kHc;
    static constexpr int kEmbd = Spec::kEmbd;
    static constexpr int kD = Spec::kD;
    static constexpr int kLR = Spec::kLR;
    static constexpr int kRmsIt = Spec::kHcRmsIters;
    static constexpr int kDnIt = Spec::kHcDownIters;
    static constexpr float kInvHc = 1.0f / (float)kHc;
    const int bid = (int)blockIdx.x, tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int site = P.hc_site;
    const float* gamma = (const float*)P.lay[0].hc_norm[site];
    __shared__ float sm[4][128];
    __shared__ float sh_rs[4];
#pragma unroll
    for (int c = 0; c < 4; ++c) {
        const float* xs = P.R + (size_t)c * kEmbd;
        float s_lo = 0.0f, s_hi = 0.0f;
#pragma unroll
        for (int j = 0; j < kRmsIt; ++j) {
            const float v0 = xs[tid + j * 256], v1 = xs[tid + 128 + j * 256];
            s_lo = fmaf(v0, v0, s_lo); s_hi = fmaf(v1, v1, s_hi);
        }
        sm[c][tid] = s_lo + s_hi;
    }
    __syncthreads();
    {
        float x = (sm[warp][lane] + sm[warp][lane + 64]) + (sm[warp][lane + 32] + sm[warp][lane + 96]);
        x += __shfl_down(x, 16, 32); x += __shfl_down(x, 8, 32);
        x += __shfl_down(x,  4, 32); x += __shfl_down(x, 2, 32); x += __shfl_down(x, 1, 32);
        if (lane == 0) sh_rs[warp] = rsqrtf(x / (float)kEmbd + kRmsEps);
    }
    __syncthreads();
    if (bid < 4) {
        const float rc_own = sh_rs[bid];
        const float* xs = P.R + (size_t)bid * kEmbd;
        const float* gm = gamma + (size_t)bid * kEmbd;
        float* os = P.xn + (size_t)bid * kEmbd;
        if (tid == 0) P.rs[bid] = rc_own;
#pragma unroll
        for (int j = 0; j < kRmsIt; ++j) {
            const int i0 = tid + j * 256, i1 = i0 + 128;
            os[i0] = xs[i0] * rc_own * gm[i0]; os[i1] = xs[i1] * rc_own * gm[i1];
        }
        const float rs0 = sh_rs[0], rs1 = sh_rs[1], rs2 = sh_rs[2], rs3 = sh_rs[3];
        const uint16_t* row = (const uint16_t*)P.lay[0].hc_inj[site] + (size_t)bid * kD;
        float s = 0.0f;
        for (int base = 0; base < kD; base += 1024) {
            const int st = base / kEmbd;
            const float rc = (st == 0) ? rs0 : ((st == 1) ? rs1 : ((st == 2) ? rs2 : rs3));
            uint16_t rv[8]; float xv[8];
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                const int idx = base + k * 128 + tid;
                rv[k] = gx::gx_ld_nt_u16<true>(&row[idx]);
                xv[k] = P.R[idx] * rc * gamma[idx];
            }
#pragma unroll
            for (int k = 0; k < 8; ++k) s = fmaf(bf2f(rv[k]), xv[k], s);
        }
        sm[0][tid] = s; __syncthreads();
        if (tid < 32) {
            float x = (sm[0][lane] + sm[0][lane + 64]) + (sm[0][lane + 32] + sm[0][lane + 96]);
            x += __shfl_down(x, 16, 32); x += __shfl_down(x, 8, 32);
            x += __shfl_down(x,  4, 32); x += __shfl_down(x, 2, 32); x += __shfl_down(x, 1, 32);
            if (tid == 0) P.inject[bid] = x;
        }
        return;
    }
    const int row = bid - 4;
    const uint8_t* codes = (const uint8_t*)P.lay[0].hc_down[site];
    const uint16_t* scales = (const uint16_t*)(codes + (size_t)kLR * (size_t)kD);
    const uint8_t* crow = codes + (size_t)row * (size_t)kD;
    const uint16_t* srow = scales + (size_t)row * (size_t)Spec::kDSubBlocks;
    const int bb0 = lane >> 2, q = lane & 3;
    const float rc = sh_rs[warp];
#pragma unroll
    for (int ch = 0; ch < 2; ++ch) {
        const int w8 = warp * 2 + ch;
        uint2 wv[kDnIt]; uint16_t sv[kDnIt];
#pragma unroll
        for (int it = 0; it < kDnIt; ++it) {
            const int base = w8 * (kD / 8) + it * 256, b = (base >> 5) + bb0;
            wv[it] = gx::gx_ld_nt_u2<true>(crow + (size_t)b * 32u + (size_t)q * 8u);
            sv[it] = srow[b];
        }
        float s = 0.0f;
#pragma unroll
        for (int it = 0; it < kDnIt; ++it) {
            const int base = w8 * (kD / 8) + it * 256, v0 = base + 32 * bb0 + 8 * q;
            const float d = h2f(sv[it]); const uint2 w = wv[it];
            const float4 ra = *(const float4*)(P.R + (size_t)v0), rb = *(const float4*)(P.R + (size_t)v0 + 4);
            const float4 ga = *(const float4*)(gamma + (size_t)v0), gb = *(const float4*)(gamma + (size_t)v0 + 4);
            s = fmaf(d * (float)(int8_t)(w.x & 0xFFu), (ra.x * rc) * ga.x, s);
            s = fmaf(d * (float)(int8_t)((w.x >> 8) & 0xFFu), (ra.y * rc) * ga.y, s);
            s = fmaf(d * (float)(int8_t)((w.x >> 16) & 0xFFu), (ra.z * rc) * ga.z, s);
            s = fmaf(d * (float)(int8_t)((w.x >> 24) & 0xFFu), (ra.w * rc) * ga.w, s);
            s = fmaf(d * (float)(int8_t)(w.y & 0xFFu), (rb.x * rc) * gb.x, s);
            s = fmaf(d * (float)(int8_t)((w.y >> 8) & 0xFFu), (rb.y * rc) * gb.y, s);
            s = fmaf(d * (float)(int8_t)((w.y >> 16) & 0xFFu), (rb.z * rc) * gb.z, s);
            s = fmaf(d * (float)(int8_t)((w.y >> 24) & 0xFFu), (rb.w * rc) * gb.w, s);
        }
        s = warp_red(s);
        if (lane == 0) sm[0][w8] = s;
    }
    __syncthreads();
    if (tid == 0) {
        float acc = sm[0][0];
#pragma unroll
        for (int i = 1; i < 8; ++i) acc += sm[0][i];
        P.lo[row] = silu_f(acc * kInvHc);
    }
}


// §50.2 Rev5f Pillar 4: Zero-Bank-Conflict Zero-Atomic Pure-FP32 0-ULP 2-Kernel HC
//   - `k_hc_rms_down_f32_s50`: grid `dim3(16 + TB, 8)` = 128 half-stream `hc_down` blocks (RW=2 rows/warp =
//     16 rows/blk -> 2x less R_t RMS/staging + 2x xf LDS reuse; padded `xf[CH][32][36]` -> 0 bank conflicts on
//     every 8-lane quarter-wave; `CH = (TB<=5) ? TB : 4` -> 1 single pass at T=5!) + `TB * 4` parallel `hc_inj`.
//   - `k_hc_up_mix_q8_f32_s50`: grid `64` blocks (`32` cols = 1 exact BlockQ8_1/blk -> 4x less `scratch` L2
//     traffic, ZERO atomics, ZERO L2 mdst bounce!), bank-free `lo_f[TB][8][36]` (`36 % 32 == 4` -> `b=0..7`
//     hits 8 disjoint 4-bank buckets = 0 bank conflicts!), software-pipelined stream pairs `(c=0,1)` & `(c=2,3)`,
//     and EXACT `T=1` `w4a_hc_u4_dot32_q8` FMA + `b=0..7` `__shfl` order -> 100% 0-ULP bit-identical to T=1!
__device__ __forceinline__ uint32_t s50_sel8_u32(int kw, const uint4& c0, const uint4& c1) {
    return (kw < 4) ? ((kw < 2) ? ((kw == 0) ? c0.x : c0.y) : ((kw == 2) ? c0.z : c0.w))
                    : ((kw < 6) ? ((kw == 4) ? c1.x : c1.y) : ((kw == 6) ? c1.z : c1.w));
}

template <typename Spec, int TB>
__global__ void __launch_bounds__(256, (TB == 5) ? 2 : 3)
k_hc_rms_down_f32_s50(const float* __restrict__ R_t, const float* __restrict__ gamma,
                      const uint16_t* __restrict__ inj_w, const void* __restrict__ wdown,
                      float* __restrict__ scratch, float* __restrict__ inject_out,
                      float* __restrict__ rs_out) {
    GX_KACQ();
    static constexpr int kHc = Spec::kHc;
    static constexpr int kEmbd = Spec::kEmbd;
    static constexpr int kHalf = kEmbd >> 1;      // 1024
    static constexpr int kD = Spec::kD;
    static constexpr int kLR = Spec::kLR;
    static constexpr int kRmsIt = Spec::kHcRmsIters;
    static constexpr int CH = (TB <= 5) ? TB : 4;
    static_assert(kHc == 4 && kEmbd == 2048 && kHalf == 1024 && kD == 8192 && kLR == 256 && TB >= 2 && TB <= 16,
                  "k_hc_rms_down_f32_s50 expects 35B HC geometry");

    const int rg    = (int)blockIdx.x;    // 0..15 hc_down (16 rows/blk, RW=2), 16..16+TB-1 hc_inj
    const int slice = (int)blockIdx.y;    // 0..7 half-stream (or inject row 0..3 when rg >= 16)
    const int tid   = (int)threadIdx.x;
    const int wid   = tid >> 5;
    const int lane  = tid & 31;

    __shared__ union {
        struct {
            __align__(16) float xf[CH][32][36];   // <= 23,040 B (2 WGs/CU at T=5, 0 bank conflicts!)
            float sm[CH][128];                    // <=  2,560 B
            float sh_rs[CH];
        } dn;
        struct {
            float sm_i[4][128];
            float sh_rsi[4];
        } ij;
    } lds;

    if (rg >= 16) {
        if (slice >= 4 || tid >= 128) return;
        const int k = rg - 16;
        const int c = slice;
        const float* Rk = R_t + (size_t)k * (size_t)kD;
        const uint16_t* row = inj_w + (size_t)c * (size_t)kD;
#pragma unroll
        for (int cs = 0; cs < 4; ++cs) {
            const float* xs = Rk + (size_t)cs * (size_t)kEmbd;
            float s_lo = 0.0f, s_hi = 0.0f;
#pragma unroll
            for (int j = 0; j < kRmsIt; ++j) {
                const float v0 = xs[tid + j * 256];
                const float v1 = xs[tid + 128 + j * 256];
                s_lo = fmaf(v0, v0, s_lo);
                s_hi = fmaf(v1, v1, s_hi);
            }
            lds.ij.sm_i[cs][tid] = s_lo + s_hi;
        }
        __syncthreads();
        {
            float x = (lds.ij.sm_i[wid][lane] + lds.ij.sm_i[wid][lane + 64]) +
                      (lds.ij.sm_i[wid][lane + 32] + lds.ij.sm_i[wid][lane + 96]);
            x += __shfl_down(x, 16, 32); x += __shfl_down(x, 8, 32);
            x += __shfl_down(x,  4, 32); x += __shfl_down(x, 2, 32); x += __shfl_down(x, 1, 32);
            if (lane == 0) lds.ij.sh_rsi[wid] = rsqrtf(x / (float)kEmbd + kRmsEps);
        }
        __syncthreads();
        const float rs0 = lds.ij.sh_rsi[0], rs1 = lds.ij.sh_rsi[1];
        const float rs2 = lds.ij.sh_rsi[2], rs3 = lds.ij.sh_rsi[3];
        float s = 0.0f;
        for (int base = 0; base < kD; base += 1024) {
            const int st = base / kEmbd;
            const float rc = (st == 0) ? rs0 : ((st == 1) ? rs1 : ((st == 2) ? rs2 : rs3));
            uint16_t rv[8]; float xv[8];
#pragma unroll
            for (int q = 0; q < 8; ++q) {
                const int idx = base + q * 128 + tid;
                rv[q] = gx::gx_ld_nt_u16<true>(&row[idx]);
                xv[q] = Rk[idx] * rc * gamma[idx];
            }
#pragma unroll
            for (int q = 0; q < 8; ++q) s = fmaf(bf2f(rv[q]), xv[q], s);
        }
        lds.ij.sm_i[0][tid] = s;
        __syncthreads();
        if (tid < 32) {
            float x = (lds.ij.sm_i[0][lane] + lds.ij.sm_i[0][lane + 64]) +
                      (lds.ij.sm_i[0][lane + 32] + lds.ij.sm_i[0][lane + 96]);
            x += __shfl_down(x, 16, 32); x += __shfl_down(x, 8, 32);
            x += __shfl_down(x,  4, 32); x += __shfl_down(x, 2, 32); x += __shfl_down(x, 1, 32);
            if (tid == 0) inject_out[k * 4 + c] = x;
        }
        return;
    }

    const int c    = slice >> 1;   // 0..3
    const int h    = slice & 1;    // 0..1
    const int e_st = c * kEmbd;
    const int e_hf = e_st + h * kHalf;
    const int rowA = rg * 16 + wid * 2;
    const int rowB = rowA + 1;
    const int bb0  = lane >> 2;    // 0..7
    const int q    = lane & 3;     // 0..3

    // Issue DRAM weight loads for BOTH rows (RW=2) FIRST so HBM latency overlaps RMS + xf staging!
    const int8_t* codes = (const int8_t*)wdown;
    const uint16_t* scales = (const uint16_t*)(codes + (size_t)kLR * (size_t)kD);
    const int8_t* crowA = codes + (size_t)rowA * (size_t)kD + (size_t)e_st;
    const int8_t* crowB = crowA + (size_t)kD;
    const uint16_t* srowA = scales + (size_t)rowA * 256u + (size_t)(c * 64);
    const uint16_t* srowB = srowA + 256u;
    const int b0 = (h << 5) +  0 + bb0;
    const int b1 = (h << 5) +  8 + bb0;
    const int b2 = (h << 5) + 16 + bb0;
    const int b3 = (h << 5) + 24 + bb0;
    const uint2 wqA0 = gx::gx_ld_nt_u2<true>(crowA + (size_t)b0 * 32u + (size_t)q * 8u);
    const uint2 wqA1 = gx::gx_ld_nt_u2<true>(crowA + (size_t)b1 * 32u + (size_t)q * 8u);
    const uint2 wqA2 = gx::gx_ld_nt_u2<true>(crowA + (size_t)b2 * 32u + (size_t)q * 8u);
    const uint2 wqA3 = gx::gx_ld_nt_u2<true>(crowA + (size_t)b3 * 32u + (size_t)q * 8u);
    const uint2 wqB0 = gx::gx_ld_nt_u2<true>(crowB + (size_t)b0 * 32u + (size_t)q * 8u);
    const uint2 wqB1 = gx::gx_ld_nt_u2<true>(crowB + (size_t)b1 * 32u + (size_t)q * 8u);
    const uint2 wqB2 = gx::gx_ld_nt_u2<true>(crowB + (size_t)b2 * 32u + (size_t)q * 8u);
    const uint2 wqB3 = gx::gx_ld_nt_u2<true>(crowB + (size_t)b3 * 32u + (size_t)q * 8u);
    const uint32_t wsA0 = (uint32_t)srowA[b0] | ((uint32_t)srowA[b1] << 16);
    const uint32_t wsA1 = (uint32_t)srowA[b2] | ((uint32_t)srowA[b3] << 16);
    const uint32_t wsB0 = (uint32_t)srowB[b0] | ((uint32_t)srowB[b1] << 16);
    const uint32_t wsB1 = (uint32_t)srowB[b2] | ((uint32_t)srowB[b3] << 16);

    const float gm0 = gamma[e_hf +   0 + tid];
    const float gm1 = gamma[e_hf + 256 + tid];
    const float gm2 = gamma[e_hf + 512 + tid];
    const float gm3 = gamma[e_hf + 768 + tid];
    const int blk_t = tid >> 5;
    const int off_t = tid & 31;

#pragma unroll 1
    for (int k0 = 0; k0 < TB; k0 += CH) {
        const int kc_n = (TB - k0 < CH) ? (TB - k0) : CH;
        if (tid < 128) {
#pragma unroll
            for (int kc = 0; kc < CH; ++kc) if (kc < kc_n) {
                const float* Rk = R_t + (size_t)(k0 + kc) * (size_t)kD + (size_t)e_st;
                float s_lo = 0.0f, s_hi = 0.0f;
#pragma unroll
                for (int j = 0; j < kRmsIt; ++j) {
                    const float v0 = Rk[tid + j * 256];
                    const float v1 = Rk[tid + 128 + j * 256];
                    s_lo = fmaf(v0, v0, s_lo);
                    s_hi = fmaf(v1, v1, s_hi);
                }
                lds.dn.sm[kc][tid] = s_lo + s_hi;
            }
        }
        lds_barrier();
        if (wid < kc_n) {
            float x = (lds.dn.sm[wid][lane] + lds.dn.sm[wid][lane + 64]) +
                      (lds.dn.sm[wid][lane + 32] + lds.dn.sm[wid][lane + 96]);
            x += __shfl_down(x, 16, 32); x += __shfl_down(x, 8, 32);
            x += __shfl_down(x,  4, 32); x += __shfl_down(x, 2, 32); x += __shfl_down(x, 1, 32);
            if (lane == 0) {
                const float r = rsqrtf(x / (float)kEmbd + kRmsEps);
                lds.dn.sh_rs[wid] = r;
                if (rg == 0 && h == 0 && rs_out) rs_out[(k0 + wid) * 4 + c] = r;
            }
        }
        lds_barrier();
#pragma unroll
        for (int kc = 0; kc < CH; ++kc) if (kc < kc_n) {
            const float* Rh = R_t + (size_t)(k0 + kc) * (size_t)kD + (size_t)e_hf;
            const float r = lds.dn.sh_rs[kc];
            lds.dn.xf[kc][blk_t +  0][off_t] = (Rh[  0 + tid] * r) * gm0;
            lds.dn.xf[kc][blk_t +  8][off_t] = (Rh[256 + tid] * r) * gm1;
            lds.dn.xf[kc][blk_t + 16][off_t] = (Rh[512 + tid] * r) * gm2;
            lds.dn.xf[kc][blk_t + 24][off_t] = (Rh[768 + tid] * r) * gm3;
        }
        lds_barrier();

        float accA[CH], accB[CH];
#pragma unroll
        for (int kc = 0; kc < CH; ++kc) { accA[kc] = 0.0f; accB[kc] = 0.0f; }
#pragma unroll 1
        for (int it = 0; it < 4; ++it) {
            const uint2 wA = (it & 2) ? ((it & 1) ? wqA3 : wqA2) : ((it & 1) ? wqA1 : wqA0);
            const uint2 wB = (it & 2) ? ((it & 1) ? wqB3 : wqB2) : ((it & 1) ? wqB1 : wqB0);
            const uint32_t sA_pk = (it & 2) ? wsA1 : wsA0;
            const uint32_t sB_pk = (it & 2) ? wsB1 : wsB0;
            const float dA = h2f((uint16_t)((it & 1) ? (sA_pk >> 16) : (sA_pk & 0xFFFFu)));
            const float dB = h2f((uint16_t)((it & 1) ? (sB_pk >> 16) : (sB_pk & 0xFFFFu)));
            const float a0 = dA * (float)(int8_t)(wA.x & 0xFFu);
            const float a1 = dA * (float)(int8_t)((wA.x >> 8) & 0xFFu);
            const float a2 = dA * (float)(int8_t)((wA.x >> 16) & 0xFFu);
            const float a3 = dA * (float)(int8_t)((wA.x >> 24) & 0xFFu);
            const float a4 = dA * (float)(int8_t)(wA.y & 0xFFu);
            const float a5 = dA * (float)(int8_t)((wA.y >> 8) & 0xFFu);
            const float a6 = dA * (float)(int8_t)((wA.y >> 16) & 0xFFu);
            const float a7 = dA * (float)(int8_t)((wA.y >> 24) & 0xFFu);
            const float b_0 = dB * (float)(int8_t)(wB.x & 0xFFu);
            const float b_1 = dB * (float)(int8_t)((wB.x >> 8) & 0xFFu);
            const float b_2 = dB * (float)(int8_t)((wB.x >> 16) & 0xFFu);
            const float b_3 = dB * (float)(int8_t)((wB.x >> 24) & 0xFFu);
            const float b_4 = dB * (float)(int8_t)(wB.y & 0xFFu);
            const float b_5 = dB * (float)(int8_t)((wB.y >> 8) & 0xFFu);
            const float b_6 = dB * (float)(int8_t)((wB.y >> 16) & 0xFFu);
            const float b_7 = dB * (float)(int8_t)((wB.y >> 24) & 0xFFu);
            const int blk = (it << 3) + bb0;
            const int off = q << 3;
#pragma unroll
            for (int kc = 0; kc < CH; ++kc) if (kc < kc_n) {
                const float4 xa = *(const float4*)(&lds.dn.xf[kc][blk][off + 0]);
                const float4 xb = *(const float4*)(&lds.dn.xf[kc][blk][off + 4]);
                float sa = accA[kc];
                sa = fmaf(a0, xa.x, sa); sa = fmaf(a1, xa.y, sa);
                sa = fmaf(a2, xa.z, sa); sa = fmaf(a3, xa.w, sa);
                sa = fmaf(a4, xb.x, sa); sa = fmaf(a5, xb.y, sa);
                sa = fmaf(a6, xb.z, sa); sa = fmaf(a7, xb.w, sa);
                accA[kc] = sa;
                float sb = accB[kc];
                sb = fmaf(b_0, xa.x, sb); sb = fmaf(b_1, xa.y, sb);
                sb = fmaf(b_2, xa.z, sb); sb = fmaf(b_3, xa.w, sb);
                sb = fmaf(b_4, xb.x, sb); sb = fmaf(b_5, xb.y, sb);
                sb = fmaf(b_6, xb.z, sb); sb = fmaf(b_7, xb.w, sb);
                accB[kc] = sb;
            }
        }
#pragma unroll
        for (int kc = 0; kc < CH; ++kc) if (kc < kc_n) {
            const float vrA = warp_red(accA[kc]);
            const float vrB = warp_red(accB[kc]);
            if (lane == 0) {
                const size_t base = ((size_t)(k0 + kc) * 8u + (size_t)slice) * (size_t)kHcPartRowStride;
                scratch[base + (size_t)rowA] = vrA;
                scratch[base + (size_t)rowB] = vrB;
            }
        }
        if (k0 + CH < TB) lds_barrier();
    }
}

__device__ __forceinline__ uint2 s50_sel8_u2(int u, uint2 v0, uint2 v1, uint2 v2, uint2 v3,
                                             uint2 v4, uint2 v5, uint2 v6, uint2 v7) {
    const uint2 lo = (u & 2) ? ((u & 1) ? v3 : v2) : ((u & 1) ? v1 : v0);
    const uint2 hi = (u & 2) ? ((u & 1) ? v7 : v6) : ((u & 1) ? v5 : v4);
    return (u & 4) ? hi : lo;
}

static __device__ unsigned g_s50_hc_q8_cnt[64];

// §50.2 Rev5h: 128-block (UC=16 cols x 4 streams = 64 rows/blk, 4 lanes/row), 1-pass ALL-4-streams,
// 1x W_up read, exact T=1 left-to-right b=0..7 0-ULP FP32 sum, zero-contention 2-blk mq8 tail!
template <typename Spec, int TB>
__global__ void __launch_bounds__(256, 4)
k_hc_up_mix_q8_f32_s50(const float* __restrict__ scratch, const float* __restrict__ R_t,
                       const float* __restrict__ gamma, const void* __restrict__ wup,
                       float* __restrict__ mdst, gxi::BlockQ8_1* __restrict__ mq8,
                       const float* __restrict__ rs_in) {
    GX_KACQ();
    static constexpr int kHc = Spec::kHc;
    static constexpr int kEmbd = Spec::kEmbd;
    static constexpr int kD = Spec::kD;
    static constexpr int kLR = Spec::kLR;
    static constexpr float kInvHc = 1.0f / (float)kHc;
    static_assert(kHc == 4 && kEmbd == 2048 && kD == 8192 && kLR == 256 && TB >= 2 && TB <= 16,
                  "k_hc_up_mix_q8_f32_s50 expects 35B HC geometry");

    const uint8_t* codes = (const uint8_t*)wup;
    const uint16_t* scales = (const uint16_t*)(codes + (size_t)kD * (size_t)kLR);

    const int tid     = (int)threadIdx.x;
    const int wid     = tid >> 5;
    const int lane    = tid & 31;
    const int bx      = (int)blockIdx.x;       // 0..127 (128 blks = 1.33 WGs/CU on ALL 96 CUs, 1x W_up read!)
    const int d0      = bx << 4;               // 16 cols/blk
    const int q       = lane & 3;              // 0..3 (4 lanes/row, 2 sub-blocks/lane)
    const int r_in_w  = lane >> 2;             // 0..7
    const int row_loc = wid * 8 + r_in_w;      // 0..63 = c*16 + d_loc
    const int c       = row_loc >> 4;          // 0..3
    const int d_loc   = row_loc & 15;          // 0..15
    const int d       = d0 + d_loc;
    const int b0      = q << 1;                // 0, 2, 4, 6
    const int b1      = b0 + 1;                // 1, 3, 5, 7

    // Preload ALL 64 B of this thread's W_up row slice BEFORE scratch fold + lds_barrier!
    const size_t row_id = (size_t)c * (size_t)kEmbd + (size_t)d;
    const uint8_t* cp = codes + row_id * (size_t)kLR + (size_t)b0 * 32u;
    const uint4 w0a = gx::gx_ld_nt_u4<true>(cp +  0);
    const uint4 w0b = gx::gx_ld_nt_u4<true>(cp + 16);
    const uint4 w1a = gx::gx_ld_nt_u4<true>(cp + 32);
    const uint4 w1b = gx::gx_ld_nt_u4<true>(cp + 48);
    const uint16_t sc0 = scales[row_id * 8u + (size_t)b0];
    const uint16_t sc1 = scales[row_id * 8u + (size_t)b1];

    __shared__ float rs[TB][4];
    __shared__ __align__(16) float lo_f[TB][8][36];   // 5.76 KB (T=5) .. 18.4 KB (T=16)
    __shared__ float sh_g[TB][4][16];                 // 1.28 KB (T=5) ..  4.1 KB (T=16)
    __shared__ int sh_q_last;

    if (tid < TB * 4) rs[tid >> 2][tid & 3] = rs_in[tid];
    for (int it = tid; it < TB * kLR; it += 256) {
        const int k = it >> 8;
        const int j = it & 255;
        const float* p = scratch + (size_t)k * 8u * (size_t)kHcPartRowStride + (size_t)j;
        float acc = p[0];
#pragma unroll
        for (int i = 1; i < 8; ++i) acc += p[(size_t)i * (size_t)kHcPartRowStride];
        lo_f[k][j >> 5][j & 31] = silu_f(acc * kInvHc);
    }
    lds_barrier();

    const float d0_f = h2f(sc0);
    const float d1_f = h2f(sc1);
    float s0[TB], s1[TB];
#pragma unroll
    for (int k = 0; k < TB; ++k) { s0[k] = 0.0f; s1[k] = 0.0f; }
#pragma unroll 1
    for (int kw = 0; kw < 8; ++kw) {
        const uint32_t u0 = s50_sel8_u32(kw, w0a, w0b);
        const uint32_t u1 = s50_sel8_u32(kw, w1a, w1b);
        const float f00 = d0_f * (float)(int8_t)(u0 & 0xFFu);
        const float f01 = d0_f * (float)(int8_t)((u0 >> 8) & 0xFFu);
        const float f02 = d0_f * (float)(int8_t)((u0 >> 16) & 0xFFu);
        const float f03 = d0_f * (float)(int8_t)(u0 >> 24);
        const float f10 = d1_f * (float)(int8_t)(u1 & 0xFFu);
        const float f11 = d1_f * (float)(int8_t)((u1 >> 8) & 0xFFu);
        const float f12 = d1_f * (float)(int8_t)((u1 >> 16) & 0xFFu);
        const float f13 = d1_f * (float)(int8_t)(u1 >> 24);
        const int j0 = kw << 2;
#pragma unroll
        for (int k = 0; k < TB; ++k) {
            const float4 xv0 = *(const float4*)(&lo_f[k][b0][j0]);
            float a0 = s0[k];
            a0 = fmaf(f00, xv0.x, a0); a0 = fmaf(f01, xv0.y, a0);
            a0 = fmaf(f02, xv0.z, a0); a0 = fmaf(f03, xv0.w, a0);
            s0[k] = a0;
            const float4 xv1 = *(const float4*)(&lo_f[k][b1][j0]);
            float a1 = s1[k];
            a1 = fmaf(f10, xv1.x, a1); a1 = fmaf(f11, xv1.y, a1);
            a1 = fmaf(f12, xv1.z, a1); a1 = fmaf(f13, xv1.w, a1);
            s1[k] = a1;
        }
    }
    // Exact T=1 left-to-right b=0..7 reduction across 4 lanes (0-ULP bit-identical!)
    const int base_lane = lane & ~3;
#pragma unroll
    for (int k = 0; k < TB; ++k) {
        float g = 0.0f;
#pragma unroll
        for (int qq = 0; qq < 4; ++qq) {
            g += __shfl(s0[k], base_lane + qq, 32);
            g += __shfl(s1[k], base_lane + qq, 32);
        }
        if (q == 0) sh_g[k][c][d_loc] = g;
    }
    lds_barrier();

    for (int it = tid; it < TB * 16; it += 256) {
        const int k  = it >> 4;
        const int dl = it & 15;
        const int di = d0 + dl;
        float m = 0.0f;
#pragma unroll
        for (int cs = 0; cs < 4; ++cs) {
            const size_t gj = (size_t)cs * (size_t)kEmbd + (size_t)di;
            m += ((R_t[(size_t)k * (size_t)kD + gj] * rs[k][cs]) * gamma[gj]) * sigm_f(sh_g[k][cs][dl]);
        }
        mdst[(size_t)k * (size_t)kEmbd + (size_t)di] = kInvHc * m;
    }

    if (mq8 != nullptr) {
        __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
        __syncthreads();
        const int grp = bx >> 1;  // 2 blocks x 16 cols = 32 cols = 1 exact BlockQ8_1!
        if (tid == 0) {
            const unsigned prev = __hip_atomic_fetch_add(
                &g_s50_hc_q8_cnt[grp], 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
            if (prev == 1u) {
                __hip_atomic_store(&g_s50_hc_q8_cnt[grp], 0u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
                sh_q_last = 1;
            } else {
                sh_q_last = 0;
            }
        }
        __syncthreads();
        if (sh_q_last) {
            __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
            for (int k = wid; k < TB; k += 8) {
                gxi::ibq_make_warp(mdst + (size_t)k * (size_t)kEmbd + ((size_t)grp << 5),
                                   mq8 + (size_t)k * (size_t)(kEmbd >> 5) + (size_t)grp, lane);
            }
        }
    }
}

template <typename Spec>
__global__ void __launch_bounds__(256, 4)
k_hc_up_mix_q8_t1_fp32_s50(Args P) {
    GX_KACQ();
    static constexpr int kHc = Spec::kHc, kEmbd = Spec::kEmbd, kD = Spec::kD, kLR = Spec::kLR;
    static constexpr float kInvHc = 1.0f / (float)kHc;
    const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int d_blk = (int)blockIdx.x, d0 = d_blk << 5, site = P.hc_site;
    __shared__ float lo_s[kLR];
    __shared__ float sh_g[4][32];
    lo_s[tid] = P.lo[tid]; __syncthreads();
    const int rr = lane >> 3, b = lane & 7, d_loc = warp * 4 + rr, d = d0 + d_loc;
    const uint8_t* codes = (const uint8_t*)P.lay[0].hc_up[site];
    const uint16_t* scales = (const uint16_t*)(codes + (size_t)kD * (size_t)kLR);
    const float* xp = lo_s + b * 32;
#pragma unroll
    for (int pair = 0; pair < 2; ++pair) {
        const int cA = pair * 2, cB = cA + 1;
        const size_t rA = (size_t)cA * (size_t)kEmbd + (size_t)d;
        const size_t rB = (size_t)cB * (size_t)kEmbd + (size_t)d;
        const uint8_t* cpA = codes + rA * (size_t)kLR + (size_t)b * 32u;
        const uint8_t* cpB = codes + rB * (size_t)kLR + (size_t)b * 32u;
        const uint4 c0A = gx::gx_ld_nt_u4<true>(cpA + 0), c1A = gx::gx_ld_nt_u4<true>(cpA + 16);
        const uint4 c0B = gx::gx_ld_nt_u4<true>(cpB + 0), c1B = gx::gx_ld_nt_u4<true>(cpB + 16);
        const uint16_t scA = scales[rA * 8u + (size_t)b], scB = scales[rB * 8u + (size_t)b];
        {
            const float s = w4a_prod::w4a_hc_u4_dot32_q8(c0A, c1A, h2f(scA), xp);
            float ga = 0.0f;
#pragma unroll
            for (int bb = 0; bb < 8; ++bb) ga += __shfl(s, (rr << 3) + bb, 32);
            if (b == 0) sh_g[cA][d_loc] = ga;
        }
        {
            const float s = w4a_prod::w4a_hc_u4_dot32_q8(c0B, c1B, h2f(scB), xp);
            float ga = 0.0f;
#pragma unroll
            for (int bb = 0; bb < 8; ++bb) ga += __shfl(s, (rr << 3) + bb, 32);
            if (b == 0) sh_g[cB][d_loc] = ga;
        }
    }
    __syncthreads();
    if (tid < 32) {
        const int di = d0 + tid;
        float m_acc = 0.0f;
#pragma unroll
        for (int c = 0; c < 4; ++c) m_acc += P.xn[(size_t)c * kEmbd + di] * sigm_f(sh_g[c][tid]);
        const float mv = kInvHc * m_acc;
        P.mixed[di] = mv;
        if ((P.s2_mask & 2) && P.x_q8)
            gxi::ibq_make_reg_warp(mv, (gxi::BlockQ8_1*)P.x_q8 + d_blk, tid);
    }
}

template <typename Spec>
static inline bool launch_hc_read_t1_s50(const Args& P, const LayerAddr& A, int site,
                                         bool write_gate, hipStream_t s) {
    if (!(s50_mask<Spec>() & 1)) return false;
    if constexpr (Spec::kHc == 4 && Spec::kEmbd == 2048 && Spec::kLR == 256 &&
                  Spec::kLrSubBlocks == 8) {
        if (P.hc_quant != 8 || P.hc_defer || write_gate) return false;
        if (s50_a8hc_on<Spec>()) {
            gxi::BlockQ8_1* mq8 = ((P.s2_mask & 2) && P.x_q8) ? (gxi::BlockQ8_1*)P.x_q8 : nullptr;
            k_hc_down_splitk_a8_s50<Spec, 1><<<dim3(17, 8), 256, 0, s>>>(
                P.R, (const float*)A.hc_norm[site], (const uint16_t*)A.hc_inj[site],
                A.hc_down[site], P.xn);
            k_hc_up_splitk_a8_s50<Spec, 1><<<Spec::kEmbdSubBlocks, 256, 0, s>>>(
                P.xn, P.R, (const float*)A.hc_norm[site], A.hc_up[site],
                P.mixed, mq8, P.inject, P.rs);
            return true;
        }
        k_hc_rms_down_inj_t1_fp32_s50<Spec><<<Spec::kHc + Spec::kLR, 128, 0, s>>>(P);
        k_hc_up_mix_q8_t1_fp32_s50<Spec><<<Spec::kEmbdSubBlocks, 256, 0, s>>>(P);
        return true;
    }
    (void)P; (void)A; (void)site; (void)write_gate; (void)s;
    return false;
}

template <typename Spec, int TB>
static inline bool launch_hc_read_b_a8_s50(const float* R_t, const LayerAddr& A, int site,
                                           float* scratch, float* mdst, gxi::BlockQ8_1* mq8,
                                           float* inject_t, float* rs_t, hipStream_t s) {
    if (!(s50_mask<Spec>() & 1) || !(s50_mask<Spec>() & 16)) return false;
    if constexpr (Spec::kHc == 4 && Spec::kEmbd == 2048 && Spec::kLR == 256 && TB >= 2 && TB <= 16) {
        if (s50_a8hc_on<Spec>()) {
            k_hc_down_splitk_a8_s50<Spec, TB><<<dim3(17, 8), 256, 0, s>>>(
                R_t, (const float*)A.hc_norm[site], (const uint16_t*)A.hc_inj[site],
                A.hc_down[site], scratch);
            k_hc_up_splitk_a8_s50<Spec, TB><<<Spec::kEmbdSubBlocks, 256, 0, s>>>(
                scratch, R_t, (const float*)A.hc_norm[site], A.hc_up[site],
                mdst, mq8, inject_t, rs_t);
            return true;
        }
        if (s50_f32hc_on<Spec>() && rs_t != nullptr) {
            k_hc_rms_down_f32_s50<Spec, TB><<<dim3(16 + TB, 8), 256, 0, s>>>(
                R_t, (const float*)A.hc_norm[site], (const uint16_t*)A.hc_inj[site],
                A.hc_down[site], scratch, inject_t, rs_t);
            k_hc_up_mix_q8_f32_s50<Spec, TB><<<(Spec::kEmbd >> 4), 256, 0, s>>>(
                scratch, R_t, (const float*)A.hc_norm[site], A.hc_up[site],
                mdst, mq8, rs_t);
            return true;
        }
    }
    (void)R_t; (void)A; (void)site; (void)scratch; (void)mdst; (void)mq8; (void)inject_t; (void)rs_t; (void)s;
    return false;
}

// ============================================================================
// 3. Bit 1: 256-thr Raw-u16 SWZ Q8H16 Dense GEMVs + Fused GDN qkv+gate+conv+ab
//    + Lean 8-Split 64-thr GDN SSM (128/256 blks, 4 barriers/tok, 0-ULP exact!)
// ============================================================================

// Shared 256-thr parallel alpha+beta block helper (tid 0..127 -> alpha, tid 128..255 -> beta,
// 100% 0-ULP bit-exact to w4a/w4c `kGdnAbIters4` + `block_red_128`!).
template <typename Spec, int TB>
__device__ __forceinline__ void s50_gdn_ab_block(const uint16_t* __restrict__ alpha_base,
                                                 const uint16_t* __restrict__ beta_base,
                                                 const float* __restrict__ av,
                                                 const float* __restrict__ dv,
                                                 const float* __restrict__ mixed_t,
                                                 float* __restrict__ bo_t,
                                                 int lv, int tid) {
    static constexpr int HD = Spec::kGdnHeadDim;
    const int is_b = tid >> 7;   // 0 = alpha, 1 = beta
    const int lt   = tid & 127;  // 0..127
    const uint16_t* wrow = (is_b ? beta_base : alpha_base) + (size_t)lv * (size_t)Spec::kEmbd;
    __shared__ float sm[2][128];
    __shared__ float res[2];
    for (int t = 0; t < TB; ++t) {
        const float* mixt = mixed_t + (size_t)t * (size_t)Spec::kEmbd;
        float s = 0.0f;
        for (int it = 0; it < Spec::kGdnAbIters4; ++it) {
            const int i = it * (4 * HD) + lt;
            const uint16_t w0 = wrow[i + 0 * HD];
            const uint16_t w1 = wrow[i + 1 * HD];
            const uint16_t w2 = wrow[i + 2 * HD];
            const uint16_t w3 = wrow[i + 3 * HD];
            s = fmaf(bf2f(w0), mixt[i + 0 * HD], s);
            s = fmaf(bf2f(w1), mixt[i + 1 * HD], s);
            s = fmaf(bf2f(w2), mixt[i + 2 * HD], s);
            s = fmaf(bf2f(w3), mixt[i + 3 * HD], s);
        }
        sm[is_b][lt] = s;
        __syncthreads();
        if (lt < 32) {
            float x = (sm[is_b][lt] + sm[is_b][lt + 64]) + (sm[is_b][lt + 32] + sm[is_b][lt + 96]);
            x += __shfl_down(x, 16, 32);
            x += __shfl_down(x,  8, 32);
            x += __shfl_down(x,  4, 32);
            x += __shfl_down(x,  2, 32);
            x += __shfl_down(x,  1, 32);
            if (lt == 0) res[is_b] = x;
        }
        __syncthreads();
        if (tid == 0) {
            const float v = res[0] + dv[lv];
            const float sp = (v > 20.0f) ? v : __logf(1.0f + __expf(v));
            bo_t[(size_t)t * (size_t)Spec::kEmbd + (size_t)lv] = sigm_f(res[1]);
            bo_t[(size_t)t * (size_t)Spec::kEmbd + (size_t)Spec::kLocVHeads + (size_t)lv] = sp * av[lv];
        }
        if constexpr (TB > 1) __syncthreads();
    }
}

// T=1 256-thr 1-row/warp raw-u16 SWZ GDN qkv+conv+gate+ab (reverts rev7's 128-thr regression,
// hits 620 GB/s AND precomputes exact beta/g in kLocVHeads extra blocks!).
template <typename Spec, bool DO_AB>
__global__ void __launch_bounds__(256, 4)
k_gdn_qkvz_conv_q8h_s50(Args P) {
    GX_KACQ();
    static constexpr int kQkvBlks  = Spec::kGdnQkvLoc >> 3;
    static constexpr int kGateBlks = Spec::kGdnGateLoc >> 3;
    const int tid = (int)threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int bx = (int)blockIdx.x;
    if constexpr (DO_AB) {
        if (bx >= kQkvBlks + kGateBlks) {
            const int lv = bx - (kQkvBlks + kGateBlks);
            s50_gdn_ab_block<Spec, 1>((const uint16_t*)P.lay[0].alpha, (const uint16_t*)P.lay[0].beta,
                                      (const float*)P.lay[0].ssm_a, (const float*)P.lay[0].dt,
                                      P.mixed, P.block_out, lv, tid);
            return;
        }
    }
    const gxi::BlockQ8_1* bq = (const gxi::BlockQ8_1*)P.x_q8;
    if (bx < kQkvBlks) {
        const int r = bx * 8 + wid;
        const I8Mat m = P.lay[0].qkv8;
        const float x = q8h16_row_dot_nt<Spec::kEmbd>(m.q, m.dm, bq, r, Spec::kEmbd, lane);
        if (lane == 0) {
            const float* w = (const float*)P.lay[0].conv;
            float* h = P.conv_st + (size_t)r * 4u;
            const float s = conv4_dot_exact(w[r * 4 + 0], h[0], w[r * 4 + 1], h[1],
                                            w[r * 4 + 2], h[2], w[r * 4 + 3], x);
            h[0] = h[1]; h[1] = h[2]; h[2] = x;
            P.y[r] = silu_f(s);
        }
    } else {
        const int r = (bx - kQkvBlks) * 8 + wid;
        const I8Mat m = P.lay[0].agate8;
        const float z = q8h16_row_dot_nt<Spec::kEmbd>(m.q, m.dm, bq, r, Spec::kEmbd, lane);
        if (lane == 0) P.z[r] = z;
    }
}

// T=2..16 Fused GDN qkv + conv (updating conv_st & writing BOTH qkv_t AND S.y!) + gate + ab!
// Eliminates 30 `k_gdn_conv_b` launches AND 4x/8x redundant alpha/beta reads from SSM!
template <typename Spec, int TB>
__global__ void __launch_bounds__(256, (TB <= 5) ? 3 : 4)
k_gdn_qkv_gate_conv_ab_s50(Args P, const gxi::BlockQ8_1* __restrict__ bq_t,
                           const float* __restrict__ mixed_t,
                           float* __restrict__ qkv_out, float* __restrict__ y_out,
                           float* __restrict__ gate_out, float* __restrict__ bo_t) {
    GX_KACQ();
    static constexpr int kQkvM     = Spec::kGdnQkvLoc;
    static constexpr int kGateM    = Spec::kGdnGateLoc;
    static constexpr int kRpb      = (TB <= 8) ? 16 : 8;
    static constexpr int kQkvBlks  = kQkvM / kRpb;
    static constexpr int kGateBlks = kGateM / kRpb;
    static constexpr int kEmbd     = Spec::kEmbd;
    static_assert(kEmbd == 2048 && (kQkvM % 64) == 0 && (kGateM % 64) == 0,
                  "k_gdn_qkv_gate_conv_ab_s50 expects kEmbd=2048 and 64-aligned rows");

    const int tid = (int)threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int bx = (int)blockIdx.x;

    if (bx >= kQkvBlks + kGateBlks) {
        const int lv = bx - (kQkvBlks + kGateBlks);
        s50_gdn_ab_block<Spec, TB>((const uint16_t*)P.lay[0].alpha, (const uint16_t*)P.lay[0].beta,
                                   (const float*)P.lay[0].ssm_a, (const float*)P.lay[0].dt,
                                   mixed_t, bo_t, lv, tid);
        return;
    }

    const bool is_qkv = (bx < kQkvBlks);
    const I8Mat m = is_qkv ? P.lay[0].qkv8 : P.lay[0].agate8;
    const int blk = is_qkv ? bx : (bx - kQkvBlks);
    const int M = is_qkv ? kQkvM : kGateM;

    auto emit_row = [&](int r, const float* a_in) {
        if (is_qkv) {
            const float* w = (const float*)P.lay[0].conv + (size_t)r * 4u;
            const float w0 = w[0], w1 = w[1], w2 = w[2], w3 = w[3];
            float* h = P.conv_st + (size_t)r * 4u;
            float h0 = h[0], h1 = h[1], h2 = h[2];
#pragma unroll
            for (int t = 0; t < TB; ++t) {
                const float x = a_in[t];
                qkv_out[(size_t)t * (size_t)kQkvM + (size_t)r] = x;
                const float s = conv4_dot_exact(w0, h0, w1, h1, w2, h2, w3, x);
                h0 = h1; h1 = h2; h2 = x;
                y_out[(size_t)t * (size_t)kQkvM + (size_t)r] = silu_f(s);
            }
            h[0] = h0; h[1] = h1; h[2] = h2;
        } else {
#pragma unroll
            for (int t = 0; t < TB; ++t) gate_out[(size_t)t * (size_t)kGateM + (size_t)r] = a_in[t];
        }
    };

    if constexpr (TB >= 9) {
        const int row = blk * 8 + wid;
        float acc[TB];
        __shared__ __align__(16) gxi::BlockQ8_1 sh_bq[TB][16];
        s50_dot_q8_ktile<10, TB>(m.q, m.dm, bq_t, row, M, kEmbd, tid, lane, blk, sh_bq, acc);
        if (lane == 0) emit_row(row, acc);
        return;
    }

    // §50.2 Rev5g: 2 rows/warp (16 rows/blk) pairing grp8 and grp8+4 so ALL 8 warps share identical `swz = (blk & 3) << 5`!
    const int grp8 = ((blk & ~3) << 1) + (blk & 3) + ((wid >> 2) << 2);
    const int row0 = grp8 * 8 + (wid & 3) * 2;
    const int row1 = row0 + 1;
    const int8_t* wr0 = (const int8_t*)m.q + (size_t)row0 * 2048u;
    const int8_t* wr1 = (const int8_t*)m.q + (size_t)row1 * 2048u;
    const uint16_t* dr0 = (const uint16_t*)m.dm + (size_t)row0 * 64u;
    const uint16_t* dr1 = (const uint16_t*)m.dm + (size_t)row1 * 64u;
    const int half = (lane & 1) << 4;
    const int swz = (blk & 3) << 5;
    float acc0[TB], acc1[TB];
#pragma unroll
    for (int t = 0; t < TB; ++t) { acc0[t] = 0.0f; acc1[t] = 0.0f; }

    if constexpr (TB <= 5) {
        // Full `bq_t[TB][64]` fits in <= 15.4 KB LDS (1 single barrier, 0 loop barriers!)
        __shared__ __align__(16) gxi::BlockQ8_1 sh_bq[TB][64];
        const int g0 = (lane +  0 + swz) & 127;
        const int g1 = (lane + 32 + swz) & 127;
        const uint4 w0a = gx::gx_ld_nt_u4<true>(wr0 + ((size_t)g0 << 4));
        const uint4 w1a = gx::gx_ld_nt_u4<true>(wr0 + ((size_t)g1 << 4));
        const uint4 w0b = gx::gx_ld_nt_u4<true>(wr1 + ((size_t)g0 << 4));
        const uint4 w1b = gx::gx_ld_nt_u4<true>(wr1 + ((size_t)g1 << 4));
        const float f0a = h2f(dr0[g0 >> 1]), f1a = h2f(dr0[g1 >> 1]);
        const float f0b = h2f(dr1[g0 >> 1]), f1b = h2f(dr1[g1 >> 1]);
        const int total_u4 = TB * 64 * 3;
        for (int idx = tid; idx < total_u4; idx += 256) {
            const int blk_idx = idx / 3;
            const int vec_idx = idx - blk_idx * 3;
            const int t = blk_idx >> 6;
            const int b = blk_idx & 63;
            const uint4* src = (const uint4*)(bq_t + (size_t)t * 64u + (size_t)b);
            uint4* dst = (uint4*)(&sh_bq[t][b]);
            dst[vec_idx] = src[vec_idx];
        }
        lds_barrier();
        const int g2 = (lane + 64 + swz) & 127;
        const int g3 = (lane + 96 + swz) & 127;
        const uint4 w2a = gx::gx_ld_nt_u4<true>(wr0 + ((size_t)g2 << 4));
        const uint4 w3a = gx::gx_ld_nt_u4<true>(wr0 + ((size_t)g3 << 4));
        const uint4 w2b = gx::gx_ld_nt_u4<true>(wr1 + ((size_t)g2 << 4));
        const uint4 w3b = gx::gx_ld_nt_u4<true>(wr1 + ((size_t)g3 << 4));
        const float f2a = h2f(dr0[g2 >> 1]), f3a = h2f(dr0[g3 >> 1]);
        const float f2b = h2f(dr1[g2 >> 1]), f3b = h2f(dr1[g3 >> 1]);
        auto step2 = [&](const uint4& wa, float fa, const uint4& wb, float fb, int bl) {
#pragma unroll
            for (int t = 0; t < TB; ++t) {
                const gxi::BlockQ8_1& bk = sh_bq[t][bl];
                const uint4 qx = *(const uint4*)(bk.qs + half);
                const float bd = bk.d;
                int a = gxi::sdot4((int)wa.x, (int)qx.x, 0);
                a = gxi::sdot4((int)wa.y, (int)qx.y, a);
                a = gxi::sdot4((int)wa.z, (int)qx.z, a);
                a = gxi::sdot4((int)wa.w, (int)qx.w, a);
                acc0[t] = fmaf(fa * bd, (float)a, acc0[t]);
                int b = gxi::sdot4((int)wb.x, (int)qx.x, 0);
                b = gxi::sdot4((int)wb.y, (int)qx.y, b);
                b = gxi::sdot4((int)wb.z, (int)qx.z, b);
                b = gxi::sdot4((int)wb.w, (int)qx.w, b);
                acc1[t] = fmaf(fb * bd, (float)b, acc1[t]);
            }
        };
        step2(w0a, f0a, w0b, f0b, g0 >> 1);
        step2(w1a, f1a, w1b, f1b, g1 >> 1);
        step2(w2a, f2a, w2b, f2b, g2 >> 1);
        step2(w3a, f3a, w3b, f3b, g3 >> 1);
    } else {
        // TB=6..8: 2 half-stages of 32 blocks (<= 12.3 KB LDS, 4 WGs/CU!)
        __shared__ __align__(16) gxi::BlockQ8_1 sh_bq[TB][32];
        const int total_u4 = TB * 32 * 3;
        for (int ti = 0; ti < 2; ++ti) {
            const int g0 = (lane + ti * 64 +  0 + swz) & 127;
            const int g1 = (lane + ti * 64 + 32 + swz) & 127;
            const uint4 w0a = gx::gx_ld_nt_u4<true>(wr0 + ((size_t)g0 << 4));
            const uint4 w1a = gx::gx_ld_nt_u4<true>(wr0 + ((size_t)g1 << 4));
            const uint4 w0b = gx::gx_ld_nt_u4<true>(wr1 + ((size_t)g0 << 4));
            const uint4 w1b = gx::gx_ld_nt_u4<true>(wr1 + ((size_t)g1 << 4));
            const float f0a = h2f(dr0[g0 >> 1]), f1a = h2f(dr0[g1 >> 1]);
            const float f0b = h2f(dr1[g0 >> 1]), f1b = h2f(dr1[g1 >> 1]);
            const int b_base = (swz >> 1) + ti * 32;
            for (int idx = tid; idx < total_u4; idx += 256) {
                const int blk_idx = idx / 3;
                const int vec_idx = idx - blk_idx * 3;
                const int t = blk_idx >> 5;
                const int b = blk_idx & 31;
                const int b_src = (b_base + b) & 63;
                const uint4* src = (const uint4*)(bq_t + (size_t)t * 64u + (size_t)b_src);
                uint4* dst = (uint4*)(&sh_bq[t][b]);
                dst[vec_idx] = src[vec_idx];
            }
            lds_barrier();
            const int bl0 = lane >> 1;
#pragma unroll
            for (int t = 0; t < TB; ++t) {
                {
                    const gxi::BlockQ8_1& bk = sh_bq[t][bl0];
                    const uint4 qx = *(const uint4*)(bk.qs + half);
                    const float bd = bk.d;
                    int a = gxi::sdot4((int)w0a.x, (int)qx.x, 0);
                    a = gxi::sdot4((int)w0a.y, (int)qx.y, a);
                    a = gxi::sdot4((int)w0a.z, (int)qx.z, a);
                    a = gxi::sdot4((int)w0a.w, (int)qx.w, a);
                    acc0[t] = fmaf(f0a * bd, (float)a, acc0[t]);
                    int b = gxi::sdot4((int)w0b.x, (int)qx.x, 0);
                    b = gxi::sdot4((int)w0b.y, (int)qx.y, b);
                    b = gxi::sdot4((int)w0b.z, (int)qx.z, b);
                    b = gxi::sdot4((int)w0b.w, (int)qx.w, b);
                    acc1[t] = fmaf(f0b * bd, (float)b, acc1[t]);
                }
                {
                    const gxi::BlockQ8_1& bk = sh_bq[t][16 + bl0];
                    const uint4 qx = *(const uint4*)(bk.qs + half);
                    const float bd = bk.d;
                    int a = gxi::sdot4((int)w1a.x, (int)qx.x, 0);
                    a = gxi::sdot4((int)w1a.y, (int)qx.y, a);
                    a = gxi::sdot4((int)w1a.z, (int)qx.z, a);
                    a = gxi::sdot4((int)w1a.w, (int)qx.w, a);
                    acc0[t] = fmaf(f1a * bd, (float)a, acc0[t]);
                    int b = gxi::sdot4((int)w1b.x, (int)qx.x, 0);
                    b = gxi::sdot4((int)w1b.y, (int)qx.y, b);
                    b = gxi::sdot4((int)w1b.z, (int)qx.z, b);
                    b = gxi::sdot4((int)w1b.w, (int)qx.w, b);
                    acc1[t] = fmaf(f1b * bd, (float)b, acc1[t]);
                }
            }
            if (ti == 0) lds_barrier();
        }
    }
#pragma unroll
    for (int t = 0; t < TB; ++t) {
        acc0[t] = gxi::warp_red(acc0[t]);
        acc1[t] = gxi::warp_red(acc1[t]);
    }
    if (lane == 0) {
        emit_row(row0, acc0);
        emit_row(row1, acc1);
    }
}

template <typename Spec>
static inline bool launch_gdn_qkv_gate_conv_ab_s50(const Args& P0, int T, const LayerAddr& A,
                                                   const gxi::BlockQ8_1* bq_t,
                                                   const float* mixed_t, float* qkv_out,
                                                   float* y_out, float* gate_out, float* bo_t,
                                                   hipStream_t s) {
    if (!(s50_mask<Spec>() & 16) || !bq_t || T < 2 || T > 16) return false;
    if constexpr (Spec::kEmbd == 2048) {
        if (!A.qkv8.q || !A.qkv8.dm || !A.agate8.q || !A.agate8.dm) return false;
        if (A.qkv8.dm16 != 10 || A.agate8.dm16 != 10) return false;
        const int blocks = (Spec::kGdnQkvLoc + Spec::kGdnGateLoc) / ((T <= 8) ? 16 : 8) + Spec::kLocVHeads;
#define GX_S50_GDNB(N)                                                                           \
    case N:                                                                                      \
        k_gdn_qkv_gate_conv_ab_s50<Spec, N><<<blocks, 256, 0, s>>>(                              \
            P0, bq_t, mixed_t, qkv_out, y_out, gate_out, bo_t);                                  \
        return true
        switch (T) {
            GX_S50_GDNB(2);  GX_S50_GDNB(3);  GX_S50_GDNB(4);  GX_S50_GDNB(5);
            GX_S50_GDNB(6);  GX_S50_GDNB(7);  GX_S50_GDNB(8);  GX_S50_GDNB(9);
            GX_S50_GDNB(10); GX_S50_GDNB(11); GX_S50_GDNB(12); GX_S50_GDNB(13);
            GX_S50_GDNB(14); GX_S50_GDNB(15); GX_S50_GDNB(16);
            default: return false;
        }
#undef GX_S50_GDNB
    }
    (void)P0; (void)A; (void)mixed_t; (void)qkv_out; (void)y_out; (void)gate_out; (void)bo_t; (void)s;
    return false;
}

__device__ __forceinline__ float mul_rn_f32(float a, float b) {
    float r;
    asm("v_mul_f32 %0, %1, %2" : "=v"(r) : "v"(a), "v"(b));
    return r;
}

// Lean 8-split 64-thread (2-warp) register-resident GDN SSM for T=1..16 (35B):
//   - Grid = dim3(kLocVHeads, 8) = 128 blks (TP=2, 100% CU saturation!) / 256 blks (TP=1)
//   - 64 threads = 2 warps x 2 half-warps x 16 cols -> exact 0..127 ascending chain in ONLY
//     2 barriers (via intra-warp `__shfl_up(16)`) instead of 4, + 2 barriers for fused sk2+sq2,
//     + ZERO alpha/beta GEMV (reads precomputed beta/g from `bo_t`)!
//   - 100% 0-ULP BIT-EXACT `T=1 == T=2..16` == `w4c_prod::k_gdn_ssm_split_b_w4c`!
// §50.5 Lever 3: QFN 0-ULP Fused GDN Conv + Alpha/Beta (`44` blocks x 256 thr) unlocking `k_gdn_ssm_split8_s50`!
// Strictly guarded on Spec::kEmbd > 2048 so 35B binaries compile 0 new kernels.
template <typename Spec, int TB>
__global__ void __launch_bounds__(256, 4)
k_gdn_conv_ab_qfn_s505(Args P, const float* __restrict__ mixed_t,
                       const float* __restrict__ qkv_t, float* __restrict__ y_t,
                       float* __restrict__ bo_t) {
    GX_KACQ();
    static constexpr int kConvBlks = (Spec::kGdnQkvLoc + 255) / 256;
    const int bx  = (int)blockIdx.x;
    const int tid = (int)threadIdx.x;
    if (bx >= kConvBlks) {
        const int lv = bx - kConvBlks;
        s50_gdn_ab_block<Spec, TB>((const uint16_t*)P.lay[0].alpha, (const uint16_t*)P.lay[0].beta,
                                   (const float*)P.lay[0].ssm_a, (const float*)P.lay[0].dt,
                                   mixed_t, bo_t, lv, tid);
        return;
    }
    const int c = bx * 256 + tid;
    if (c >= Spec::kGdnQkvLoc) return;
    const float* w = (const float*)P.lay[0].conv + (size_t)c * 4u;
    const float w0 = w[0], w1 = w[1], w2 = w[2], w3 = w[3];
    float* h = P.conv_st + (size_t)c * 4u;
    float h0 = h[0], h1 = h[1], h2 = h[2];
#pragma unroll
    for (int t = 0; t < TB; ++t) {
        const float x = qkv_t[(size_t)t * (size_t)Spec::kGdnQkvLoc + (size_t)c];
        const float s = conv4_dot_exact(w0, h0, w1, h1, w2, h2, w3, x);
        h0 = h1; h1 = h2; h2 = x;
        y_t[(size_t)t * (size_t)Spec::kGdnQkvLoc + (size_t)c] = silu_f(s);
    }
    h[0] = h0; h[1] = h1; h[2] = h2;
}

static inline bool s505_qfn_gdn_on() {
    static const bool on = []() {
        const char* e = std::getenv("GX_S505_GDN");
        return !(e && e[0] == '0');
    }();
    return on;
}

template <typename Spec>
static inline bool launch_gdn_conv_ab_qfn_s505(const Args& P, int T,
                                               const float* mixed_t, const float* qkv_t,
                                               float* y_t, float* bo_t, hipStream_t s) {
    if constexpr (Spec::kEmbd <= 2048) {
        (void)P; (void)T; (void)mixed_t; (void)qkv_t; (void)y_t; (void)bo_t; (void)s;
        return false;
    } else {
        if (!s505_qfn_gdn_on()) return false;
        static constexpr int kGrid = ((Spec::kGdnQkvLoc + 255) / 256) + Spec::kLocVHeads;
        switch (T) {
            case 2: k_gdn_conv_ab_qfn_s505<Spec, 2><<<kGrid, 256, 0, s>>>(P, mixed_t, qkv_t, y_t, bo_t); return true;
            case 3: k_gdn_conv_ab_qfn_s505<Spec, 3><<<kGrid, 256, 0, s>>>(P, mixed_t, qkv_t, y_t, bo_t); return true;
            case 4: k_gdn_conv_ab_qfn_s505<Spec, 4><<<kGrid, 256, 0, s>>>(P, mixed_t, qkv_t, y_t, bo_t); return true;
            case 5: k_gdn_conv_ab_qfn_s505<Spec, 5><<<kGrid, 256, 0, s>>>(P, mixed_t, qkv_t, y_t, bo_t); return true;
            case 6: k_gdn_conv_ab_qfn_s505<Spec, 6><<<kGrid, 256, 0, s>>>(P, mixed_t, qkv_t, y_t, bo_t); return true;
            case 7: k_gdn_conv_ab_qfn_s505<Spec, 7><<<kGrid, 256, 0, s>>>(P, mixed_t, qkv_t, y_t, bo_t); return true;
            case 8: k_gdn_conv_ab_qfn_s505<Spec, 8><<<kGrid, 256, 0, s>>>(P, mixed_t, qkv_t, y_t, bo_t); return true;
            default: return false;
        }
    }
}

static __device__ unsigned g_s50_gdn8_done[gx::kMaxLocVHeads];

template <typename Spec>
__global__ void __launch_bounds__(64, 8)
k_gdn_ssm_split8_s50(Args P, int T, const float* __restrict__ z_t, const float* __restrict__ y_t,
                     float* __restrict__ ssm_o_t, const float* __restrict__ bo_t,
                     const float* __restrict__ ssm_src, float* __restrict__ ssm_dst,
                     gxi::BlockQ8_1* __restrict__ ssm_o_q8) {
    GX_KACQ();
    static constexpr int HD = Spec::kGdnHeadDim;
    static constexpr int RN = 32;  // 4 half-warps x 32 rows = 128 rows
    static constexpr int kKOff = Spec::kLocQkHeads * HD;
    static constexpr int kVOff = 2 * Spec::kLocQkHeads * HD;
    static_assert(HD == 128 && Spec::kLocVHeads <= gx::kMaxLocVHeads, "k_gdn_ssm_split8_s50 geometry");

    const int lv    = (int)blockIdx.x;
    const int split = (int)blockIdx.y;  // 0..7 (16 cols/split)
    const int lqh   = lv % Spec::kLocQkHeads;
    const int tid   = (int)threadIdx.x;  // 0..63
    const int wp    = tid >> 5;          // 0..1
    const int lane  = tid & 31;          // 0..31
    const int hww   = lane >> 4;         // 0..1 within warp
    const int hl    = lane & 15;         // 0..15 col offset
    const int hw    = wp * 2 + hww;      // 0..3 row group
    const int col   = split * 16 + hl;
    const int r0    = hw * RN;

    float* S = ssm_dst + (size_t)lv * (size_t)HD * (size_t)HD;
    const float* S0 = (ssm_src != nullptr) ? (ssm_src + (size_t)lv * (size_t)HD * (size_t)HD) : S;

    float sr[RN];
#pragma unroll
    for (int r = 0; r < RN; ++r) sr[r] = S0[(size_t)(r0 + r) * (size_t)HD + (size_t)col];

    __shared__ float sk[HD];
    __shared__ float sq[HD];
    __shared__ float sm_k[64];
    __shared__ float sm_q[64];
    __shared__ float sb2[2];
    __shared__ float sh_kv[16];
    __shared__ float sh_out[16];

    for (int t = 0; t < T; ++t) {
        const float* yt = y_t + (size_t)t * (size_t)Spec::kGdnQkvLoc;
        // Exact 0-ULP fused sk2 + sq2 L2 norm in ONLY 2 barriers (GUARDRAILS §3.10 non-contracted squares!).
        const float k0 = yt[kKOff + (size_t)lqh * HD + tid];
        const float k1 = yt[kKOff + (size_t)lqh * HD + tid + 64];
        const float q0 = yt[(size_t)lqh * HD + tid];
        const float q1 = yt[(size_t)lqh * HD + tid + 64];
        sm_k[tid] = mul_rn_f32(k0, k0) + mul_rn_f32(k1, k1);
        sm_q[tid] = mul_rn_f32(q0, q0) + mul_rn_f32(q1, q1);
        lds_barrier();
        {
            const float* sm = (wp == 0) ? sm_k : sm_q;
            float x = sm[lane] + sm[lane + 32];
            x += __shfl_down(x, 16, 32);
            x += __shfl_down(x,  8, 32);
            x += __shfl_down(x,  4, 32);
            x += __shfl_down(x,  2, 32);
            x += __shfl_down(x,  1, 32);
            if (lane == 0) sb2[wp] = rsqrtf(x + kRmsEps);
        }
        lds_barrier();
        const float rsk = sb2[0];
        const float rsq = sb2[1];
        sk[tid]      = k0 * rsk;
        sk[tid + 64] = k1 * rsk;
        sq[tid]      = q0 * rsq;
        sq[tid + 64] = q1 * rsq;
        lds_barrier();

        const float beta = bo_t[(size_t)t * (size_t)Spec::kEmbd + (size_t)lv];
        const float g    = __expf(bo_t[(size_t)t * (size_t)Spec::kEmbd + (size_t)Spec::kLocVHeads + (size_t)lv]);

        // Exact 0-ULP ascending r = 0..127 chain in ONLY 2 barriers (separate sh_kv/sh_out -> 0 WAR races!).
        if (wp == 0) {
            float a0 = 0.0f;
            if (hww == 0) {
#pragma unroll
                for (int r = 0; r < RN; ++r) a0 = fmaf(sr[r], sk[r], a0);
            }
            const float from0 = __shfl_up(a0, 16, 32);
            if (hww == 1) {
                float a1 = from0;
#pragma unroll
                for (int r = 0; r < RN; ++r) a1 = fmaf(sr[r], sk[32 + r], a1);
                sh_kv[hl] = a1;
            }
        }
        lds_barrier();
        if (wp == 1) {
            float a2 = 0.0f;
            if (hww == 0) {
                a2 = sh_kv[hl];
#pragma unroll
                for (int r = 0; r < RN; ++r) a2 = fmaf(sr[r], sk[64 + r], a2);
            }
            const float from2 = __shfl_up(a2, 16, 32);
            if (hww == 1) {
                float a3 = from2;
#pragma unroll
                for (int r = 0; r < RN; ++r) a3 = fmaf(sr[r], sk[96 + r], a3);
                sh_kv[hl] = a3;
            }
        }
        lds_barrier();
        const float kv = sh_kv[hl];
        const float delta = (yt[kVOff + (size_t)lv * HD + (size_t)col] - g * kv) * beta;

#pragma unroll
        for (int r = 0; r < RN; ++r) sr[r] = fmaf(g, sr[r], sk[r0 + r] * delta);

        // Exact 0-ULP ascending r = 0..127 output dot in ONLY 2 barriers (writes sh_out -> 0 WAR with sh_kv!).
        if (wp == 0) {
            float a0 = 0.0f;
            if (hww == 0) {
#pragma unroll
                for (int r = 0; r < RN; ++r) a0 = fmaf(sr[r], sq[r], a0);
            }
            const float from0 = __shfl_up(a0, 16, 32);
            if (hww == 1) {
                float a1 = from0;
#pragma unroll
                for (int r = 0; r < RN; ++r) a1 = fmaf(sr[r], sq[32 + r], a1);
                sh_out[hl] = a1;
            }
        }
        lds_barrier();
        if (wp == 1) {
            float a2 = 0.0f;
            if (hww == 0) {
                a2 = sh_out[hl];
#pragma unroll
                for (int r = 0; r < RN; ++r) a2 = fmaf(sr[r], sq[64 + r], a2);
            }
            const float from2 = __shfl_up(a2, 16, 32);
            if (hww == 1) {
                float a3 = from2;
#pragma unroll
                for (int r = 0; r < RN; ++r) a3 = fmaf(sr[r], sq[96 + r], a3);
                ssm_o_t[(size_t)t * (size_t)Spec::kGdnGateLoc + (size_t)lv * HD + (size_t)col] =
                    a3 * rsqrtf((float)HD);
            }
        }
        if (t + 1 < T) lds_barrier();
    }

#pragma unroll
    for (int r = 0; r < RN; ++r) S[(size_t)(r0 + r) * (size_t)HD + (size_t)col] = sr[r];

    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
    __syncthreads();
    __shared__ int sh_last;
    if (tid == 0) {
        const unsigned prev = __hip_atomic_fetch_add(&g_s50_gdn8_done[lv], 1u, __ATOMIC_ACQ_REL,
                                                     __HIP_MEMORY_SCOPE_AGENT);
        if (prev == 7u) {
            __hip_atomic_store(&g_s50_gdn8_done[lv], 0u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
            sh_last = 1;
        } else {
            sh_last = 0;
        }
    }
    __syncthreads();
    if (!sh_last) return;
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");

    const float* vh = (const float*)P.lay[0].ssm_norm;
    for (int t = 0; t < T; ++t) {
        const size_t off = (size_t)t * (size_t)Spec::kGdnGateLoc + (size_t)lv * HD;
        const float o0 = ssm_o_t[off + tid];
        const float o1 = ssm_o_t[off + tid + 64];
        sm_k[tid] = mul_rn_f32(o0, o0) + mul_rn_f32(o1, o1);
        lds_barrier();
        if (wp == 0) {
            float x = sm_k[lane] + sm_k[lane + 32];
            x += __shfl_down(x, 16, 32);
            x += __shfl_down(x,  8, 32);
            x += __shfl_down(x,  4, 32);
            x += __shfl_down(x,  2, 32);
            x += __shfl_down(x,  1, 32);
            if (lane == 0) sb2[1] = rsqrtf(x / (float)HD + kRmsEps);
        }
        lds_barrier();
        const float r = sb2[1];
        const float so0 = o0 * r * vh[tid]      * sigm_f(z_t[off + tid]);
        const float so1 = o1 * r * vh[tid + 64] * sigm_f(z_t[off + tid + 64]);
        ssm_o_t[off + tid]      = so0;
        ssm_o_t[off + tid + 64] = so1;
        if (ssm_o_q8) {
            gxi::ibq_make_reg_warp(so0, ssm_o_q8 + ((off + tid) >> 5), lane);
            gxi::ibq_make_reg_warp(so1, ssm_o_q8 + ((off + tid + 64) >> 5), lane);
        }
    }
}

// T=1 256-thr 1-row/warp raw-u16 SWZ QSA qg+k+v GEMV
template <typename Spec>
__global__ void __launch_bounds__(256, 4)
k_qsa_qkv_q8h_s50(Args P) {
    GX_KACQ();
    static constexpr int kKvW   = Spec::kLocKvHeads * Spec::kQsaHeadDim;
    static constexpr int kBqEnd = Spec::kQsaQLoc >> 3;
    static constexpr int kBkEnd = kBqEnd + (kKvW >> 3);
    const int tid = (int)threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int bx = (int)blockIdx.x;
    const gxi::BlockQ8_1* bq = (const gxi::BlockQ8_1*)P.x_q8;
    if (bx < kBqEnd) {
        const int r = bx * 8 + wid;
        const I8Mat m = P.lay[0].qg8;
        const float v = q8h16_row_dot_nt<Spec::kEmbd>(m.q, m.dm, bq, r, Spec::kEmbd, lane);
        if (lane == 0) P.qg[r] = v;
    } else if (bx < kBkEnd) {
        const int r = (bx - kBqEnd) * 8 + wid;
        const I8Mat m = P.lay[0].k8;
        const float v = q8h16_row_dot_nt<Spec::kEmbd>(m.q, m.dm, bq, r, Spec::kEmbd, lane);
        if (lane == 0) P.kv[r] = v;
    } else {
        const int r = (bx - kBkEnd) * 8 + wid;
        const I8Mat m = P.lay[0].v8;
        const float v = q8h16_row_dot_nt<Spec::kEmbd>(m.q, m.dm, bq, r, Spec::kEmbd, lane);
        if (lane == 0) P.kv[kKvW + r] = v;
    }
}

// ============================================================================
// 4. Optimal T=1 Winning-Block-Only N=16 AR Epilogue (Pass 3 rev3!)
//    - Producer blocks (256) write ONLY device-L2 `P.block_out` + agent release (ZERO PCIe flush!).
//    - ONLY the 16 winning blocks (1 warp = 32 lanes = exact kF4G on 35B!) copy 512 B to
//      `P.inbox_self`, issue 1 `__threadfence_system()` (16 vs 256 = -19.2k PCIe flushes/tok!),
//      spin relaxed (`s_sleep(1)`), and fuse `m + v` + `P.R` update with ZERO extra `__syncthreads()`!
//    - TP=1 uses coalesced `float4` stores to `P.block_out` & `P.R`.
// ============================================================================
template <typename Spec>
GXK void ar_epilogue_t1_push(const Args& P, int bid, int tid, int wid, int lane_is0,
                             int r_loc, float my_val) {
    static constexpr int kEmbd = Spec::kEmbd;
    static constexpr int kHc = Spec::kHc;
    __shared__ float sh_w[8];
    if (lane_is0) sh_w[r_loc] = my_val;
    __syncthreads();

    if constexpr (Spec::kTP == 1) {
        if (tid < 2) {
            float4 fv;
            fv.x = sh_w[tid * 4 + 0]; fv.y = sh_w[tid * 4 + 1];
            fv.z = sh_w[tid * 4 + 2]; fv.w = sh_w[tid * 4 + 3];
            const int u = bid * 2 + tid;
            const int d = u << 2;
            ((float4*)P.block_out)[u] = fv;
            const float r2x = fv.x * 2.0f, r2y = fv.y * 2.0f, r2z = fv.z * 2.0f, r2w = fv.w * 2.0f;
#pragma unroll
            for (int c = 0; c < kHc; ++c) {
                const float sc = sigm_f(P.inject[c] * 0.25f);
                float4* rp = (float4*)(P.R + (size_t)c * kEmbd + d);
                float4 rv = *rp;
                rv.x += r2x * sc; rv.y += r2y * sc; rv.z += r2z * sc; rv.w += r2w * sc;
                *rp = rv;
            }
        }
        return;
    }

    constexpr int kBPG = Spec::kArBlocksPerGroup;  // 16 on 35B
    constexpr int kF4G = Spec::kArF4PerGroup;      // 32 on 35B (exact 1 wave32!)
    const int grp = bid / kBPG;
    __shared__ int sh_last;

    if (tid < 2) {
        float4 fv;
        fv.x = sh_w[tid * 4 + 0]; fv.y = sh_w[tid * 4 + 1];
        fv.z = sh_w[tid * 4 + 2]; fv.w = sh_w[tid * 4 + 3];
        ((float4*)P.block_out)[bid * 2 + tid] = fv;
    }
    if (wid == 0) __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
    __syncthreads();

    if (tid == 0) {
        const unsigned prev = __hip_atomic_fetch_add(
            &P.ar_grp_done[grp], 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
        if (prev == (unsigned)(kBPG - 1)) {
            __hip_atomic_store(&P.ar_grp_done[grp], 0u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
            sh_last = 1;
        } else {
            sh_last = 0;
        }
    }
    __syncthreads();
    if (!sh_last) return;

    if constexpr (kF4G == 32) {
        // Single-wave32 lockstep winning epilogue: 0 barriers, 16 system fences total/AR!
        if (wid != 0) return;
        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
        const int round = P.ar_round[grp];
        const int slot  = round % kArRing;
        const int want  = round + 1;
        const int fidx  = slot * kArFlagPerSlot + grp * kArFlagLine;
        const int u     = grp * 32 + tid;
        const int d     = u << 2;

        const float4 m = ((const float4*)P.block_out)[u];
        ((float4*)(P.inbox_self + (size_t)slot * kEmbd))[u] = m;
        float sc[kHc];
#pragma unroll
        for (int c = 0; c < kHc; ++c) sc[c] = sigm_f(P.inject[c] * 0.25f);
        __threadfence_system();

        int abort = 0;
        if (tid == 0) {
            __hip_atomic_store((int*)&P.flag_self[fidx], want, __ATOMIC_RELEASE,
                               __HIP_MEMORY_SCOPE_SYSTEM);
            const long long t0 = wall_clock64();
            while (__hip_atomic_load((int*)&P.flag_peer[fidx], __ATOMIC_RELAXED,
                                     __HIP_MEMORY_SCOPE_SYSTEM) < want) {
                __builtin_amdgcn_s_sleep(1);
                if (spin_expired(t0, kSpinLimit)) { *P.errflag = 1; abort = 1; break; }
            }
        }
        if (__shfl(abort, 0, 32)) return;
        __scoped_atomic_thread_fence(__ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);

        const float4 v = ((const float4*)(P.inbox_peer + (size_t)slot * kEmbd))[u];
        const float4 r = make_float4(m.x + v.x, m.y + v.y, m.z + v.z, m.w + v.w);
        ((float4*)P.block_out)[u] = r;
        const float r2x = r.x * 2.0f, r2y = r.y * 2.0f, r2z = r.z * 2.0f, r2w = r.w * 2.0f;
#pragma unroll
        for (int c = 0; c < kHc; ++c) {
            float4* rp = (float4*)(P.R + (size_t)c * kEmbd + d);
            float4 rv = *rp;
            rv.x += r2x * sc[c]; rv.y += r2y * sc[c]; rv.z += r2z * sc[c]; rv.w += r2w * sc[c];
            *rp = rv;
        }
        if (tid == 0) P.ar_round[grp] = want;
        return;
    }

    // Generic fallback when kF4G != 32
    __shared__ int sh_rnd;
    __shared__ int sh_abort;
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
    if (tid == 0) { sh_rnd = P.ar_round[grp]; sh_abort = 0; }
    __syncthreads();
    const int round = sh_rnd;
    const int slot  = round % kArRing;
    const int want  = round + 1;
    const int fidx  = slot * kArFlagPerSlot + grp * kArFlagLine;
    for (int j = tid; j < kF4G; j += (int)blockDim.x) {
        const int u = grp * kF4G + j;
        ((float4*)(P.inbox_self + (size_t)slot * kEmbd))[u] = ((const float4*)P.block_out)[u];
    }
    __threadfence_system();
    __syncthreads();
    if (tid == 0) {
        __hip_atomic_store((int*)&P.flag_self[fidx], want, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
        const long long t0 = wall_clock64();
        while (__hip_atomic_load((int*)&P.flag_peer[fidx], __ATOMIC_RELAXED,
                                 __HIP_MEMORY_SCOPE_SYSTEM) < want) {
            __builtin_amdgcn_s_sleep(1);
            if (spin_expired(t0, kSpinLimit)) { *P.errflag = 1; sh_abort = 1; break; }
        }
    }
    __syncthreads();
    if (sh_abort) return;
    __scoped_atomic_thread_fence(__ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
    float sc[kHc];
#pragma unroll
    for (int c = 0; c < kHc; ++c) sc[c] = sigm_f(P.inject[c] * 0.25f);
    const float4* pb4 = (const float4*)(P.inbox_peer + (size_t)slot * kEmbd);
    for (int j = tid; j < kF4G; j += (int)blockDim.x) {
        const int u = grp * kF4G + j;
        const int d = u << 2;
        const float4 m = ((const float4*)P.block_out)[u];
        const float4 v = pb4[u];
        const float4 r = make_float4(m.x + v.x, m.y + v.y, m.z + v.z, m.w + v.w);
        ((float4*)P.block_out)[u] = r;
        const float r2x = r.x * 2.0f, r2y = r.y * 2.0f, r2z = r.z * 2.0f, r2w = r.w * 2.0f;
#pragma unroll
        for (int c = 0; c < kHc; ++c) {
            float4* rp = (float4*)(P.R + (size_t)c * kEmbd + d);
            float4 rv = *rp;
            rv.x += r2x * sc[c]; rv.y += r2y * sc[c]; rv.z += r2z * sc[c]; rv.w += r2w * sc[c];
            *rp = rv;
        }
    }
    __syncthreads();
    if (tid == 0) P.ar_round[grp] = want;
}

template <typename Spec, int K_CONST>
__global__ void __launch_bounds__(256, 4)
k_gemv_q8h_l1_ar_s50(Args P, const void* __restrict__ Wq, const void* __restrict__ Wd,
                     const gxi::BlockQ8_1* __restrict__ bq, int64_t K_rt) {
    GX_KACQ();
    const int tid = (int)threadIdx.x;
    const int lane = tid & 31;
    const int wid  = tid >> 5;
    const int64_t row = (int64_t)blockIdx.x * 8 + wid;
    const float acc = q8h16_row_dot_nt<K_CONST>(Wq, Wd, bq, row, K_rt, lane);
    if (P.ar_old || P.ar_warm_peer) {
        t2_ar_epilogue_4grp(P, (int)blockIdx.x, wid, lane, acc);
    } else {
        ar_epilogue_t1_push<Spec>(P, (int)blockIdx.x, tid, wid, lane == 0, wid, acc);
    }
}

static inline bool launch_gemv_q8h_l1_ar_s50(const Args& P, const I8Mat& m,
                                             const gxi::BlockQ8_1* bq, int64_t K, hipStream_t s) {
    const int blocks = gx::ActiveSpec::kEmbd / 8;
    if (K == 2048) {
        k_gemv_q8h_l1_ar_s50<gx::ActiveSpec, 2048><<<blocks, 256, 0, s>>>(P, m.q, m.dm, bq, K);
    } else if (K == 4096) {
        k_gemv_q8h_l1_ar_s50<gx::ActiveSpec, 4096><<<blocks, 256, 0, s>>>(P, m.q, m.dm, bq, K);
    } else if (K == 512) {
        k_gemv_q8h_l1_ar_s50<gx::ActiveSpec, 512><<<blocks, 256, 0, s>>>(P, m.q, m.dm, bq, K);
    } else {
        k_gemv_q8h_l1_ar_s50<gx::ActiveSpec, 0><<<blocks, 256, 0, s>>>(P, m.q, m.dm, bq, K);
    }
    return true;
}

// ============================================================================
// 5. Bit 2: Fused `Router + Sharded shexp GU + sh_h_q8` (T=1 & T=2..16!)
//    - In-place TP=2 shexp sharding: Card 0 runs rows/cols [0..255], Card 1 [256..511],
//      kShScale = 1.0f (0 loader/prefill changes -> -50% shexp HBM & FLOPs!).
//    - Emits pre-quantized `sh_h_q8` directly into unused `P.sh_out` (T=1) / `S.sh_out` (T=2..16)
//      via lock-free 4-block group handoff (`g_s50_shq8_done[16]`), eliminating 40 `swiglu`
//      launches AND 256x redundant `sh_h` quantization in `comb_ar`!
// ============================================================================
static __device__ unsigned g_s50_rtr_done = 0u;
static __device__ unsigned g_s50_rtr_b_done = 0u;
static __device__ unsigned g_s50_shq8_done[16];

// T=1: 64 router blks (4 rows/blk, 128 thr) + kShLoc/8 sharded shexp blks (32 on TP=2, 64 on TP=1)
//      = 96 (TP=2) or 128 (TP=1) blks x 128 thr (100% CU saturation!).
template <typename Spec, int DM_R, bool DO_SHEXP>
__global__ void __launch_bounds__(128, 8)
k_router_sh_q8_t1_s50(Args P) {
    GX_KACQ();
    static constexpr int kE = Spec::kNExperts;
    static constexpr int kK = Spec::kTopK;
    static constexpr int kEmbd = Spec::kEmbd;
    static constexpr int kFfn  = Spec::kFfn;
    static constexpr int kShLoc = kFfn / Spec::kTP;  // 256 (TP=2) or 512 (TP=1)
    static constexpr int kPerLane = kE / 32;
    static constexpr int kRtrBlks = kE / 4;          // 64 blks of 4 rows
    static_assert(kE == 256 && kEmbd == 2048 && kFfn == 512, "k_router_sh_q8_t1_s50 geometry");

    const int bid  = (int)blockIdx.x;
    const int tid  = (int)threadIdx.x;
    const int wp   = tid >> 5;   // 0..3
    const int lane = tid & 31;
    const gxi::BlockQ8_1* bq = (const gxi::BlockQ8_1*)P.x_q8;

    if constexpr (DO_SHEXP) {
        if (bid >= kRtrBlks) {
            // Pass 3 rev3: 4 rows/blk (1 row/warp -> 64 blks TP=2 / 128 blks TP=1, 2x faster shexp!)
            const int sb = bid - kRtrBlks;
            const int sh_off = (Spec::kTP > 1) ? (P.rank * kShLoc) : 0;
            const I8Mat mg = P.lay[0].shg8;
            const I8Mat mu = P.lay[0].shu8;
            const int r_loc = sb * 4 + wp;
            const int r = sh_off + r_loc;
            const float ag = q8h16_row_dot_nt<kEmbd>(mg.q, mg.dm, bq, r, kEmbd, lane);
            const float au = q8h16_row_dot_nt<kEmbd>(mu.q, mu.dm, bq, r, kEmbd, lane);
            if (lane == 0) P.sh_h[r_loc] = silu_f(ag) * au;
            __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
            __syncthreads();
            __shared__ int sh_q_last;
            const int grp = sb >> 3;  // 8 blocks x 4 rows = 32 rows = 1 exact BlockQ8_1!
            if (tid == 0) {
                const unsigned prev = __hip_atomic_fetch_add(
                    &g_s50_shq8_done[grp], 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
                if (prev == 7u) {
                    __hip_atomic_store(&g_s50_shq8_done[grp], 0u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
                    sh_q_last = 1;
                } else {
                    sh_q_last = 0;
                }
            }
            __syncthreads();
            if (sh_q_last && wp == 0) {
                __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
                gxi::BlockQ8_1* sh_q8 = (gxi::BlockQ8_1*)P.sh_out;
                gxi::ibq_make_warp(P.sh_h + (grp << 5), sh_q8 + grp, lane);
            }
            return;
        }
    }

    const int row = bid * 4 + wp;
    const I8Mat mr = P.lay[0].router8;
    float val;
    if constexpr (DM_R == 10) {
        val = q8h16_row_dot_nt<kEmbd>(mr.q, mr.dm, bq, row, kEmbd, lane);
    } else {
        val = i8soa_dm0_row_dot_nt<kEmbd>(mr.q, mr.dm, bq, row, lane);
    }
    if (lane == 0) P.router_logits[row] = val;

    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
    __syncthreads();
    __shared__ int sh_last;
    if (tid == 0) {
        const unsigned prev = __hip_atomic_fetch_add(
            &g_s50_rtr_done, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
        if (prev == (unsigned)(kRtrBlks - 1)) {
            __hip_atomic_store(&g_s50_rtr_done, 0u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
            sh_last = 1;
        } else {
            sh_last = 0;
        }
    }
    __syncthreads();
    if (!sh_last) return;
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");

    if (wp == 1) {
        const uint16_t* gi = (const uint16_t*)P.lay[0].sh_inp;
        float p[8];
#pragma unroll
        for (int w = 0; w < 8; ++w) p[w] = 0.0f;
        for (int blk = 0; blk < kEmbd; blk += 256) {
#pragma unroll
            for (int w = 0; w < 8; ++w) {
                const int i = blk + w * 32 + lane;
                p[w] = fmaf(bf2f(gi[i]), P.mixed[i], p[w]);
            }
        }
        float s = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            const float vr = warp_red(p[w]);
            if (lane == 0) s += vr;
        }
        if (lane == 0) P.sh_gate[0] = sigm_f(s);
        return;
    }
    if (wp != 0) return;

    const float* rl = P.router_logits;
    float lv[kPerLane];
#pragma unroll
    for (int m = 0; m < kPerLane; ++m) lv[m] = rl[m * 32 + lane];
    int ids[kK]; float pw[kK];
    const float kNegInf = -3.402823466e+38f;
#pragma unroll
    for (int k = 0; k < kK; ++k) {
        float bv = kNegInf; int bi = 0;
#pragma unroll
        for (int m = 0; m < kPerLane; ++m) {
            const int idx = m * 32 + lane;
            const float v = lv[m];
            if (v > bv || (v == bv && idx < bi)) { bv = v; bi = idx; }
        }
#pragma unroll
        for (int s = 16; s > 0; s >>= 1) {
            const float ov = __shfl_xor(bv, s);
            const int   oi = __shfl_xor(bi, s);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0) { ids[k] = bi; pw[k] = bv; }
#pragma unroll
        for (int m = 0; m < kPerLane; ++m) if (m * 32 + lane == bi) lv[m] = kNegInf;
    }
    if (lane == 0) {
        const float mx = pw[0];
        float w[kK]; float s = 0.0f;
#pragma unroll
        for (int k = 0; k < kK; ++k) { w[k] = expf(pw[k] - mx); s += w[k]; }
        const float den = s > (1.0f / 16384.0f) ? s : (1.0f / 16384.0f);
        const uint16_t* ex_map = P.lay[0].ex_map;
        int nl = 0;
#pragma unroll
        for (int k = 0; k < kK; ++k) {
            const float ww = w[k] / den;
            P.router_ids[k] = ids[k]; P.router_w[k] = ww;
            const int m = ex_map ? (int)ex_map[ids[k]] : ids[k];
            if ((Spec::kTP == 1) || ((m & 1) == P.rank)) {
                P.local_e[nl] = m; P.lw[nl] = ww; nl++;
            }
        }
        *P.n_local = nl;
    }
}

template <typename Spec>
static inline bool launch_router_t1_s50(const Args& P, const LayerAddr& A, bool use_xq8,
                                        bool do_shexp, hipStream_t s, bool* out_did_sh = nullptr) {
    if (out_did_sh) *out_did_sh = false;
    if (!(s50_mask<Spec>() & 4)) return false;
    if constexpr (Spec::kNExperts == 256 && Spec::kEmbd == 2048 && Spec::kFfn == 512) {
        if (!use_xq8 || !P.x_q8 || !A.router8.q || !A.router8.dm || !(P.s1_mask & 4)) return false;
        const auto ok_wt = [](int t) {
            return t == (int)gx::kT_Q4_K || t == (int)gx::kT_Q5_K ||
                   t == (int)gx::kT_Q6_K || t == (int)gx::kT_Q8_0;
        };
        const bool sh_ok = do_shexp && (s50_mask<Spec>() & 8) && s50_shard_sh_on<Spec>() &&
                           A.ex_gb && A.ex_gt == A.ex_ut && ok_wt((int)A.ex_gt) && ok_wt((int)A.ex_dt) &&
                           A.shg8.q && A.shg8.dm && A.shu8.q && A.shu8.dm &&
                           A.shg8.dm16 == 10 && A.shu8.dm16 == 10 && A.shd8.dm16 == 10 &&
                           !std::getenv("GX_NOFUSESHEXP");
        constexpr int kRtrBlks = Spec::kNExperts / 4;
        constexpr int kShBlks  = (Spec::kFfn / Spec::kTP) / 4;  // 64 (TP=2) or 128 (TP=1) -> 1 row/warp!
        if (sh_ok) {
            if (A.router8.dm16 == 10) {
                k_router_sh_q8_t1_s50<Spec, 10, true><<<kRtrBlks + kShBlks, 128, 0, s>>>(P);
                if (out_did_sh) *out_did_sh = true;
                return true;
            }
            if (A.router8.dm16 == 0) {
                k_router_sh_q8_t1_s50<Spec, 0, true><<<kRtrBlks + kShBlks, 128, 0, s>>>(P);
                if (out_did_sh) *out_did_sh = true;
                return true;
            }
        }
        if (A.router8.dm16 == 10) {
            k_router_sh_q8_t1_s50<Spec, 10, false><<<kRtrBlks, 128, 0, s>>>(P);
            return true;
        }
        if (A.router8.dm16 == 0) {
            k_router_sh_q8_t1_s50<Spec, 0, false><<<kRtrBlks, 128, 0, s>>>(P);
            return true;
        }
    }
    (void)P; (void)A; (void)use_xq8; (void)do_shexp; (void)s;
    return false;
}

// T=2..16 Fused `Router (32 blks, 8 warps = 1-pass Top-K for TB<=8!) + Sharded shexp GU (32/64 blks)`
// = 64 blks (TP=2) or 96 blks (TP=1) x 256 thr! Emits `sh_h_q8` into `sh_out_q8` (`(BlockQ8_1*)S.sh_out`).
template <typename Spec, int DM_R, int TB, bool SHARD_SH = false>
__global__ void __launch_bounds__(256, 4)
k_router_sh_q8_b_s50(const void* __restrict__ rtr_q, const void* __restrict__ rtr_dm,
                     const void* __restrict__ shg_q, const void* __restrict__ shg_dm,
                     const void* __restrict__ shu_q, const void* __restrict__ shu_dm,
                     const gxi::BlockQ8_1* __restrict__ mixed_q8,
                     const float* __restrict__ mixed_t,
                     float* __restrict__ rlogits_t, float* __restrict__ shg,
                     int* __restrict__ ids_t, float* __restrict__ rw_t,
                     int* __restrict__ local_e_t, float* __restrict__ lw_t,
                     int* __restrict__ nl_t, const uint16_t* __restrict__ gi,
                     int rank, int* __restrict__ uniq_li, int* __restrict__ uslot,
                     unsigned* __restrict__ umask, int* __restrict__ ucount,
                     const uint16_t* __restrict__ ex_map,
                     float* __restrict__ sh_h, gxi::BlockQ8_1* __restrict__ sh_h_q8) {
    GX_KACQ();
    static constexpr int kE = Spec::kNExperts;
    static constexpr int kK = Spec::kTopK;
    static constexpr int kEmbd = Spec::kEmbd;
    static constexpr int kFfn  = Spec::kFfn;
    static constexpr int kLocE = Spec::kLocExp;
    static constexpr int kShLoc = SHARD_SH ? (kFfn / Spec::kTP) : kFfn;
    static constexpr int kShBlocks = kShLoc >> 5;        // 8 (TP=2) or 16 (TP=1)
    static constexpr int kRtrBlks = kE >> 3;             // 32 blks of 8 rows
    static constexpr int kPerLane = kE / 32;
    static_assert(kE == 256 && kEmbd == 2048 && kFfn == 512 && TB >= 2 && TB <= 16,
                  "k_router_sh_q8_b_s50 geometry");

    const int bid  = (int)blockIdx.x;
    const int tid  = (int)threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int half = (lane & 1) << 4;

    __shared__ __align__(16) gxi::BlockQ8_1 sh_bq[TB >= 9 ? TB : 1][16];

    if (bid >= kRtrBlks) {
        const int sb = bid - kRtrBlks;
        if constexpr (!SHARD_SH) {
            // §50.2 Rev5e: 64 fused shg+shu blocks (8 rows/blk -> 32+64=96 blks = 1 wave on 96 CUs!)
            // Each warp computes BOTH shg & shu for its row (2x mixed_q8 reuse, 0 sh_u LDS, 0-ULP!)
            const int row = sb * 8 + wid;
            if constexpr (TB >= 9) {
                float acc[TB];
                s50_dot_q8_ktile<10, TB>(shg_q, shg_dm, mixed_q8, row, kFfn, kEmbd, tid, lane, sb, sh_bq, acc);
                if (lane == 0) {
#pragma unroll
                    for (int t = 0; t < TB; ++t) sh_h[(size_t)t * kFfn + row] = silu_f(acc[t]);
                }
                s50_dot_q8_ktile<10, TB>(shu_q, shu_dm, mixed_q8, row, kFfn, kEmbd, tid, lane, sb, sh_bq, acc);
                if (lane == 0) {
#pragma unroll
                    for (int t = 0; t < TB; ++t) sh_h[(size_t)t * kFfn + row] *= acc[t];
                }
            } else {
                // §50.2 Rev5h: 32-block LDS sh_bq32[TB][32] in 64 fused shg+shu blks (8x less mixed_q8 traffic, 0-ULP!)
                __shared__ __align__(16) gxi::BlockQ8_1 sh_bq32[TB][32];
                const int8_t* wg_row = (const int8_t*)shg_q + (size_t)row * 2048u;
                const uint16_t* dg_row = (const uint16_t*)shg_dm + (size_t)row * 64u;
                const int8_t* wu_row = (const int8_t*)shu_q + (size_t)row * 2048u;
                const uint16_t* du_row = (const uint16_t*)shu_dm + (size_t)row * 64u;
                const int swz = (sb & 3) << 5;
                const int bl0 = lane >> 1;
                const int total_u4 = TB * 32 * 3;
                float ag[TB], au[TB];
#pragma unroll
                for (int t = 0; t < TB; ++t) { ag[t] = 0.0f; au[t] = 0.0f; }
                for (int ch = 0; ch < 2; ++ch) {
                    const int g0 = (lane + ch * 64 +  0 + swz) & 127;
                    const int g1 = (lane + ch * 64 + 32 + swz) & 127;
                    const uint4 wg0 = gx::gx_ld_nt_u4<true>(wg_row + ((size_t)g0 << 4));
                    const uint4 wg1 = gx::gx_ld_nt_u4<true>(wg_row + ((size_t)g1 << 4));
                    const uint4 wu0 = gx::gx_ld_nt_u4<true>(wu_row + ((size_t)g0 << 4));
                    const uint4 wu1 = gx::gx_ld_nt_u4<true>(wu_row + ((size_t)g1 << 4));
                    const float fg0 = h2f(dg_row[g0 >> 1]), fg1 = h2f(dg_row[g1 >> 1]);
                    const float fu0 = h2f(du_row[g0 >> 1]), fu1 = h2f(du_row[g1 >> 1]);
                    const int b_base = (swz >> 1) + ch * 32;
                    for (int idx = tid; idx < total_u4; idx += 256) {
                        const int blk_idx = idx / 3;
                        const int vec_idx = idx - blk_idx * 3;
                        const int t = blk_idx >> 5;
                        const int b = blk_idx & 31;
                        const int b_src = (b_base + b) & 63;
                        const uint4* src = (const uint4*)(mixed_q8 + (size_t)t * 64u + (size_t)b_src);
                        uint4* dst = (uint4*)(&sh_bq32[t][b]);
                        dst[vec_idx] = src[vec_idx];
                    }
                    lds_barrier();
#pragma unroll
                    for (int t = 0; t < TB; ++t) {
                        {
                            const gxi::BlockQ8_1& bk = sh_bq32[t][bl0];
                            const uint4 qx = *(const uint4*)(bk.qs + half);
                            int a = gxi::sdot4((int)wg0.x, (int)qx.x, 0);
                            a = gxi::sdot4((int)wg0.y, (int)qx.y, a);
                            a = gxi::sdot4((int)wg0.z, (int)qx.z, a);
                            a = gxi::sdot4((int)wg0.w, (int)qx.w, a);
                            ag[t] = fmaf(fg0 * bk.d, (float)a, ag[t]);
                            int b = gxi::sdot4((int)wu0.x, (int)qx.x, 0);
                            b = gxi::sdot4((int)wu0.y, (int)qx.y, b);
                            b = gxi::sdot4((int)wu0.z, (int)qx.z, b);
                            b = gxi::sdot4((int)wu0.w, (int)qx.w, b);
                            au[t] = fmaf(fu0 * bk.d, (float)b, au[t]);
                        }
                        {
                            const gxi::BlockQ8_1& bk = sh_bq32[t][16 + bl0];
                            const uint4 qx = *(const uint4*)(bk.qs + half);
                            int a = gxi::sdot4((int)wg1.x, (int)qx.x, 0);
                            a = gxi::sdot4((int)wg1.y, (int)qx.y, a);
                            a = gxi::sdot4((int)wg1.z, (int)qx.z, a);
                            a = gxi::sdot4((int)wg1.w, (int)qx.w, a);
                            ag[t] = fmaf(fg1 * bk.d, (float)a, ag[t]);
                            int b = gxi::sdot4((int)wu1.x, (int)qx.x, 0);
                            b = gxi::sdot4((int)wu1.y, (int)qx.y, b);
                            b = gxi::sdot4((int)wu1.z, (int)qx.z, b);
                            b = gxi::sdot4((int)wu1.w, (int)qx.w, b);
                            au[t] = fmaf(fu1 * bk.d, (float)b, au[t]);
                        }
                    }
                    if (ch == 0) lds_barrier();
                }
#pragma unroll
                for (int t = 0; t < TB; ++t) {
                    const float vg = gxi::warp_red(ag[t]);
                    const float vu = gxi::warp_red(au[t]);
                    if (lane == 0) sh_h[(size_t)t * kFfn + row] = silu_f(vg) * vu;
                }
            }
            if (sh_h_q8 != nullptr) {
                __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
                __syncthreads();
                __shared__ int sh_q_last;
                const int grp = sb >> 2;  // 4 blocks x 8 rows = 32 rows = 1 exact BlockQ8_1!
                if (tid == 0) {
                    const unsigned prev = __hip_atomic_fetch_add(
                        &g_s50_shq8_done[grp], 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
                    if (prev == 3u) {
                        __hip_atomic_store(&g_s50_shq8_done[grp], 0u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
                        sh_q_last = 1;
                    } else {
                        sh_q_last = 0;
                    }
                }
                __syncthreads();
                if (sh_q_last) {
                    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
                    for (int t = wid; t < TB; t += 8) {
                        gxi::ibq_make_warp(sh_h + (size_t)t * kFfn + (grp << 5),
                                           sh_h_q8 + (size_t)t * kShBlocks + grp, lane);
                    }
                }
            }
            return;
        }
        const int sh_off = (Spec::kTP > 1) ? (rank * kShLoc) : 0;
        const int is_up = wid >> 2;
        const int r_blk = wid & 3;
        const int r_loc = sb * 4 + r_blk;
        const int row = sh_off + r_loc;
        const int row_blk = row >> 3;
        const void* Wq = is_up ? shu_q : shg_q;
        const void* Wd = is_up ? shu_dm : shg_dm;
        float acc[TB];
        if constexpr (TB >= 9) {
            s50_dot_q8_ktile<10, TB>(Wq, Wd, mixed_q8, row, kFfn, kEmbd, tid, lane, row_blk, sh_bq, acc);
        } else {
            const int8_t* wrow = (const int8_t*)Wq + (size_t)row * 2048u;
            const uint16_t* drow = (const uint16_t*)Wd + (size_t)row * 64u;
            const int swz = (row_blk & 3) << 5;
#pragma unroll
            for (int t = 0; t < TB; ++t) acc[t] = 0.0f;
            for (int ch = 0; ch < 2; ++ch) {
                const int g0 = (lane + ch * 64 +  0 + swz) & 127;
                const int g1 = (lane + ch * 64 + 32 + swz) & 127;
                const uint4 w0 = gx::gx_ld_nt_u4<true>(wrow + ((size_t)g0 << 4));
                const uint4 w1 = gx::gx_ld_nt_u4<true>(wrow + ((size_t)g1 << 4));
                const float f0 = h2f(drow[g0 >> 1]), f1 = h2f(drow[g1 >> 1]);
                const int bl0 = g0 >> 1, bl1 = g1 >> 1;
#pragma unroll
                for (int t = 0; t < TB; ++t) {
                    {
                        const gxi::BlockQ8_1& bk = mixed_q8[t * 64 + bl0];
                        const uint4 qx = *(const uint4*)(bk.qs + half);
                        int a = gxi::sdot4((int)w0.x, (int)qx.x, 0);
                        a = gxi::sdot4((int)w0.y, (int)qx.y, a);
                        a = gxi::sdot4((int)w0.z, (int)qx.z, a);
                        a = gxi::sdot4((int)w0.w, (int)qx.w, a);
                        acc[t] = fmaf(f0 * bk.d, (float)a, acc[t]);
                    }
                    {
                        const gxi::BlockQ8_1& bk = mixed_q8[t * 64 + bl1];
                        const uint4 qx = *(const uint4*)(bk.qs + half);
                        int a = gxi::sdot4((int)w1.x, (int)qx.x, 0);
                        a = gxi::sdot4((int)w1.y, (int)qx.y, a);
                        a = gxi::sdot4((int)w1.z, (int)qx.z, a);
                        a = gxi::sdot4((int)w1.w, (int)qx.w, a);
                        acc[t] = fmaf(f1 * bk.d, (float)a, acc[t]);
                    }
                }
            }
#pragma unroll
            for (int t = 0; t < TB; ++t) acc[t] = gxi::warp_red(acc[t]);
        }
        __shared__ float sh_u[TB][4];
        if (is_up && lane == 0) {
#pragma unroll
            for (int t = 0; t < TB; ++t) sh_u[t][r_blk] = acc[t];
        }
        lds_barrier();
        if (!is_up && lane == 0) {
#pragma unroll
            for (int t = 0; t < TB; ++t) sh_h[(size_t)t * kFfn + r_loc] = silu_f(acc[t]) * sh_u[t][r_blk];
        }
        if (sh_h_q8 != nullptr) {
            __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
            __syncthreads();
            __shared__ int sh_q_last;
            const int grp = sb >> 3;
            if (tid == 0) {
                const unsigned prev = __hip_atomic_fetch_add(
                    &g_s50_shq8_done[grp], 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
                if (prev == 7u) {
                    __hip_atomic_store(&g_s50_shq8_done[grp], 0u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
                    sh_q_last = 1;
                } else {
                    sh_q_last = 0;
                }
            }
            __syncthreads();
            if (sh_q_last) {
                __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
                for (int t = wid; t < TB; t += 8) {
                    gxi::ibq_make_warp(sh_h + (size_t)t * kFfn + (grp << 5),
                                       sh_h_q8 + (size_t)t * kShBlocks + grp, lane);
                }
            }
        }
        return;
    }

    // Router GEMV (bid = 0..31, 8 rows/blk)
    const int64_t row = (int64_t)bid * 8 + wid;
    float acc[TB];
    if constexpr (TB >= 9) {
        s50_dot_q8_ktile<DM_R, TB>(rtr_q, rtr_dm, mixed_q8, row, kE, kEmbd, tid, lane, bid, sh_bq, acc);
    } else {
        const int8_t* wrow = (const int8_t*)rtr_q + row * 2048;
#pragma unroll
        for (int t = 0; t < TB; ++t) acc[t] = 0.0f;
        if constexpr (DM_R == 10) {
            const uint16_t* drow = (const uint16_t*)rtr_dm + row * 64;
            const int swz = (bid & 3) << 5;
            for (int ch = 0; ch < 2; ++ch) {
                const int g0 = (lane + ch * 64 +  0 + swz) & 127;
                const int g1 = (lane + ch * 64 + 32 + swz) & 127;
                const uint4 w0 = gx::gx_ld_nt_u4<true>(wrow + ((size_t)g0 << 4));
                const uint4 w1 = gx::gx_ld_nt_u4<true>(wrow + ((size_t)g1 << 4));
                const float f0 = h2f(drow[g0 >> 1]), f1 = h2f(drow[g1 >> 1]);
                const int bl0 = g0 >> 1, bl1 = g1 >> 1;
#pragma unroll
                for (int t = 0; t < TB; ++t) {
                    {
                        const gxi::BlockQ8_1& bk = mixed_q8[t * 64 + bl0];
                        const uint4 qx = *(const uint4*)(bk.qs + half);
                        int a = gxi::sdot4((int)w0.x, (int)qx.x, 0);
                        a = gxi::sdot4((int)w0.y, (int)qx.y, a);
                        a = gxi::sdot4((int)w0.z, (int)qx.z, a);
                        a = gxi::sdot4((int)w0.w, (int)qx.w, a);
                        acc[t] = fmaf(f0 * bk.d, (float)a, acc[t]);
                    }
                    {
                        const gxi::BlockQ8_1& bk = mixed_q8[t * 64 + bl1];
                        const uint4 qx = *(const uint4*)(bk.qs + half);
                        int a = gxi::sdot4((int)w1.x, (int)qx.x, 0);
                        a = gxi::sdot4((int)w1.y, (int)qx.y, a);
                        a = gxi::sdot4((int)w1.z, (int)qx.z, a);
                        a = gxi::sdot4((int)w1.w, (int)qx.w, a);
                        acc[t] = fmaf(f1 * bk.d, (float)a, acc[t]);
                    }
                }
            }
        } else {
            const float2* drow = (const float2*)rtr_dm + row * 64;
            for (int g = lane; g < 128; g += 64) {
                const uint4 w0 = gx::gx_ld_nt_u4<true>(wrow + ((size_t)(g +  0) << 4));
                const uint4 w1 = gx::gx_ld_nt_u4<true>(wrow + ((size_t)(g + 32) << 4));
                const int bl0 = (g + 0) >> 1, bl1 = (g + 32) >> 1;
                const float2 dm0 = drow[bl0], dm1 = drow[bl1];
#pragma unroll
                for (int t = 0; t < TB; ++t) {
                    {
                        const gxi::BlockQ8_1& bk = mixed_q8[t * 64 + bl0];
                        const uint4 qx = *(const uint4*)(bk.qs + half);
                        int a = gxi::sdot4((int)w0.x, (int)qx.x, 0);
                        a = gxi::sdot4((int)w0.y, (int)qx.y, a);
                        a = gxi::sdot4((int)w0.z, (int)qx.z, a);
                        a = gxi::sdot4((int)w0.w, (int)qx.w, a);
                        const float sy = half ? bk.sy1 : bk.sy0;
                        acc[t] = fmaf(dm0.x * bk.d, (float)a, acc[t]) - dm0.y * (bk.d * sy);
                    }
                    {
                        const gxi::BlockQ8_1& bk = mixed_q8[t * 64 + bl1];
                        const uint4 qx = *(const uint4*)(bk.qs + half);
                        int a = gxi::sdot4((int)w1.x, (int)qx.x, 0);
                        a = gxi::sdot4((int)w1.y, (int)qx.y, a);
                        a = gxi::sdot4((int)w1.z, (int)qx.z, a);
                        a = gxi::sdot4((int)w1.w, (int)qx.w, a);
                        const float sy = half ? bk.sy1 : bk.sy0;
                        acc[t] = fmaf(dm1.x * bk.d, (float)a, acc[t]) - dm1.y * (bk.d * sy);
                    }
                }
            }
        }
#pragma unroll
        for (int t = 0; t < TB; ++t) acc[t] = gxi::warp_red(acc[t]);
    }
    if (lane == 0) {
#pragma unroll
        for (int t = 0; t < TB; ++t) rlogits_t[(size_t)t * kE + row] = acc[t];
    }

    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
    __syncthreads();
    __shared__ int sh_last;
    if (tid == 0) {
        const unsigned prev = __hip_atomic_fetch_add(
            &g_s50_rtr_b_done, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
        if (prev == (unsigned)(kRtrBlks - 1)) {
            __hip_atomic_store(&g_s50_rtr_b_done, 0u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
            sh_last = 1;
        } else {
            sh_last = 0;
        }
    }
    __syncthreads();
    if (!sh_last) {
        if (bid < TB) {
            __shared__ float sh_w[8];
            const float* mixed = mixed_t + (size_t)bid * kEmbd;
            float p = 0.0f;
            for (int blk = 0; blk < kEmbd; blk += 256) {
                const int i = blk + tid;
                p = fmaf(bf2f(gi[i]), mixed[i], p);
            }
            const float vr = warp_red(p);
            if (lane == 0) sh_w[wid] = vr;
            __syncthreads();
            if (tid == 0) {
                float s = 0.0f;
#pragma unroll
                for (int w = 0; w < 8; ++w) s += sh_w[w];
                shg[bid] = sigm_f(s);
            }
        }
        return;
    }
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");

    __shared__ int sh_nl[TB];
    __shared__ int sh_le[TB][kK];
    __shared__ int sh_map[kLocE > 0 ? kLocE : 1];
    for (int i = tid; i < kLocE; i += 256) sh_map[i] = -1;

    // 8 parallel warps run Top-K across all TB <= 16 tokens (1 pass for TB <= 8, 2 passes for TB <= 16!)
    for (int t = wid; t < TB; t += 8) {
        const float* rl = rlogits_t + (size_t)t * kE;
        float lv[kPerLane];
#pragma unroll
        for (int m = 0; m < kPerLane; ++m) lv[m] = rl[m * 32 + lane];
        int ids_r[kK]; float pw[kK];
        const float kNegInf = -3.402823466e+38f;
#pragma unroll
        for (int k = 0; k < kK; ++k) {
            float bv = kNegInf; int bi = 0;
#pragma unroll
            for (int m = 0; m < kPerLane; ++m) {
                const int idx = m * 32 + lane;
                const float v = lv[m];
                if (v > bv || (v == bv && idx < bi)) { bv = v; bi = idx; }
            }
#pragma unroll
            for (int s = 16; s > 0; s >>= 1) {
                const float ov = __shfl_xor(bv, s);
                const int   oi = __shfl_xor(bi, s);
                if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
            }
            if (lane == 0) { ids_r[k] = bi; pw[k] = bv; }
#pragma unroll
            for (int m = 0; m < kPerLane; ++m) if (m * 32 + lane == bi) lv[m] = kNegInf;
        }
        if (lane == 0) {
            int* ids = ids_t + (size_t)t * kK;
            float* rw = rw_t + (size_t)t * kK;
            int* local_e = local_e_t + (size_t)t * kK;
            float* lw = lw_t + (size_t)t * kK;
            const float mx = pw[0];
            float w[kK]; float s = 0.0f;
#pragma unroll
            for (int k = 0; k < kK; ++k) { w[k] = expf(pw[k] - mx); s += w[k]; }
            const float den = s > (1.0f / 16384.0f) ? s : (1.0f / 16384.0f);
            int nl = 0;
#pragma unroll
            for (int k = 0; k < kK; ++k) {
                const float ww = w[k] / den;
                ids[k] = ids_r[k]; rw[k] = ww;
                const int m = ex_map ? (int)ex_map[ids_r[k]] : ids_r[k];
                if constexpr (Spec::kTP > 1) {
                    if ((m & 1) == rank) {
                        local_e[nl] = m; lw[nl] = ww; sh_le[t][nl] = m >> 1; ++nl;
                    }
                } else {
                    local_e[nl] = m; lw[nl] = ww; sh_le[t][nl] = m; ++nl;
                }
            }
            nl_t[t] = nl;
            sh_nl[t] = nl;
        }
    }
    __syncthreads();

    if (tid == 0) {
        int u = 0;
        for (int t = 0; t < TB; ++t) {
            const int nl = sh_nl[t];
            for (int j = 0; j < nl; ++j) {
                const int li = sh_le[t][j];
                int f = sh_map[li];
                if (f < 0) {
                    f = u++;
                    sh_map[li] = f;
                    uniq_li[f] = li;
                    umask[f] = 0u;
                }
                umask[f] |= (1u << t);
                uslot[f * TB + t] = j;
            }
        }
        *ucount = u;
    }
    if (bid < TB) {
        __shared__ float sh_w2[8];
        const float* mixed = mixed_t + (size_t)bid * kEmbd;
        float p = 0.0f;
        for (int blk = 0; blk < kEmbd; blk += 256) {
            const int i = blk + tid;
            p = fmaf(bf2f(gi[i]), mixed[i], p);
        }
        const float vr = warp_red(p);
        if (lane == 0) sh_w2[wid] = vr;
        __syncthreads();
        if (tid == 0) {
            float s = 0.0f;
#pragma unroll
            for (int w = 0; w < 8; ++w) s += sh_w2[w];
            shg[bid] = sigm_f(s);
        }
    }
}

template <typename Spec, int TB, typename BS>
static inline bool launch_router_sh_q8_b_s50(const Args& P0, const LayerAddr& A,
                                             const BS& S, const gxi::BlockQ8_1* mixed_q8,
                                             bool allow_sh, hipStream_t s,
                                             int* out_sh_mode = nullptr) {
    if (out_sh_mode) *out_sh_mode = 0;
    if (!allow_sh || !(s50_mask<Spec>() & 4) || !(s50_mask<Spec>() & 16)) return false;
    const bool shard_sh = s50_shard_sh_on<Spec>();
    if (!shard_sh && !s50_rtr_sh_on<Spec>()) return false;
    if constexpr (Spec::kNExperts == 256 && Spec::kEmbd == 2048 && Spec::kFfn == 512 &&
                  TB >= 2 && TB <= 16) {
        if (!mixed_q8 || !A.router8.q || !A.router8.dm || !S.sh_h) return false;
        if (shard_sh && !S.sh_out) return false;
        if (A.router8.dm16 != 0 && A.router8.dm16 != 10) return false;
        if (!A.shg8.q || !A.shg8.dm || !A.shu8.q || !A.shu8.dm ||
            A.shg8.dm16 != 10 || A.shu8.dm16 != 10 ||
            std::getenv("GX_NOFUSESHEXP"))
            return false;
        if (shard_sh && A.shd8.dm16 != 10) return false;
        if (shard_sh) {
            constexpr int kBlks = (Spec::kNExperts >> 3) + (Spec::kFfn / Spec::kTP) / 4;
            gxi::BlockQ8_1* sh_q8 = (gxi::BlockQ8_1*)S.sh_out;
            if (A.router8.dm16 == 10) {
                k_router_sh_q8_b_s50<Spec, 10, TB, true><<<kBlks, 256, 0, s>>>(
                    A.router8.q, A.router8.dm, A.shg8.q, A.shg8.dm, A.shu8.q, A.shu8.dm,
                    mixed_q8, S.mixed, S.rlogits, S.shg, S.ids, S.rw, S.local_e, S.lw, S.nl,
                    (const uint16_t*)A.sh_inp, P0.rank, S.uniq_li, S.uslot, S.umask, S.ucount,
                    A.ex_map, S.sh_h, sh_q8);
            } else {
                k_router_sh_q8_b_s50<Spec, 0, TB, true><<<kBlks, 256, 0, s>>>(
                    A.router8.q, A.router8.dm, A.shg8.q, A.shg8.dm, A.shu8.q, A.shu8.dm,
                    mixed_q8, S.mixed, S.rlogits, S.shg, S.ids, S.rw, S.local_e, S.lw, S.nl,
                    (const uint16_t*)A.sh_inp, P0.rank, S.uniq_li, S.uslot, S.umask, S.ucount,
                    A.ex_map, S.sh_h, sh_q8);
            }
            if (out_sh_mode) *out_sh_mode = 2;
        } else {
            constexpr int kBlks = (Spec::kNExperts >> 3) + (Spec::kFfn >> 3);  // 32 + 64 = 96 blks = 1 wave on 96 CUs!
            gxi::BlockQ8_1* sh_q8 = (S.sh_out && A.shd8.dm16 == 10) ? (gxi::BlockQ8_1*)S.sh_out : nullptr;
            if (A.router8.dm16 == 10) {
                k_router_sh_q8_b_s50<Spec, 10, TB, false><<<kBlks, 256, 0, s>>>(
                    A.router8.q, A.router8.dm, A.shg8.q, A.shg8.dm, A.shu8.q, A.shu8.dm,
                    mixed_q8, S.mixed, S.rlogits, S.shg, S.ids, S.rw, S.local_e, S.lw, S.nl,
                    (const uint16_t*)A.sh_inp, P0.rank, S.uniq_li, S.uslot, S.umask, S.ucount,
                    A.ex_map, S.sh_h, sh_q8);
            } else {
                k_router_sh_q8_b_s50<Spec, 0, TB, false><<<kBlks, 256, 0, s>>>(
                    A.router8.q, A.router8.dm, A.shg8.q, A.shg8.dm, A.shu8.q, A.shu8.dm,
                    mixed_q8, S.mixed, S.rlogits, S.shg, S.ids, S.rw, S.local_e, S.lw, S.nl,
                    (const uint16_t*)A.sh_inp, P0.rank, S.uniq_li, S.uslot, S.umask, S.ucount,
                    A.ex_map, S.sh_h, sh_q8);
            }
            if (out_sh_mode) *out_sh_mode = sh_q8 ? 3 : 1;
        }
        return true;
    }
    (void)P0; (void)A; (void)S; (void)mixed_q8; (void)s;
    return false;
}

// ============================================================================
// 6. Bit 3: Q8_1 NT Routed MoE (`KqPack` 8 VGPRs, `ld32B_a2_nt`) + FP32 Fallback
//    + Q6_K sdot4 lm_head (`T=1` & `T=2..8`) + 32-Split GQA-8 Shared-KV QSA
// ============================================================================
struct KqPack {
    uint32_t w[8];
    float d0;   // Q4_K/Q5_K: d1;  Q6_K: d0;  Q8_0: d
    float d1;   // Q4_K/Q5_K: m1;  Q6_K: d1;  Q8_0: 0
};

template <int WT>
__device__ __forceinline__ void load_kq_i8(const uint8_t* __restrict__ row, int64_t sb, KqPack& p) {
    if constexpr (WT == (int)gx::kT_Q4_K) {
        const uint8_t* blk = row + (sb >> 3) * 144;
        const int ib = (int)(sb & 7);
        const uint8_t* q = blk + 16 + (ib >> 1) * 32;
        const uint4 q0 = gx::gx_ld_nt_u4<true>(q + 0);
        const uint4 q1 = gx::gx_ld_nt_u4<true>(q + 16);
        const float d = h2f(ld16_c(blk)), dmin = h2f(ld16_c(blk + 2));
        uint8_t sc = 0, m = 0; gx::get_scale_min_k4(ib, blk + 4, &sc, &m);
        p.d0 = d * (float)sc; p.d1 = dmin * (float)m;
        const int sh = (ib & 1) ? 4 : 0;
        p.w[0] = (q0.x >> sh) & 0x0F0F0F0Fu; p.w[1] = (q0.y >> sh) & 0x0F0F0F0Fu;
        p.w[2] = (q0.z >> sh) & 0x0F0F0F0Fu; p.w[3] = (q0.w >> sh) & 0x0F0F0F0Fu;
        p.w[4] = (q1.x >> sh) & 0x0F0F0F0Fu; p.w[5] = (q1.y >> sh) & 0x0F0F0F0Fu;
        p.w[6] = (q1.z >> sh) & 0x0F0F0F0Fu; p.w[7] = (q1.w >> sh) & 0x0F0F0F0Fu;
    } else if constexpr (WT == (int)gx::kT_Q5_K) {
        const uint8_t* blk = row + (sb >> 3) * 176;
        const int ib = (int)(sb & 7);
        const uint8_t* ql = blk + 48 + (ib >> 1) * 32;
        const uint4 h0 = gx::gx_ld_nt_u4<true>(blk + 16), h1 = gx::gx_ld_nt_u4<true>(blk + 32);
        const uint4 l0 = gx::gx_ld_nt_u4<true>(ql + 0),   l1 = gx::gx_ld_nt_u4<true>(ql + 16);
        const float d = h2f(ld16_c(blk)), dmin = h2f(ld16_c(blk + 2));
        uint8_t sc = 0, m = 0; gx::get_scale_min_k4(ib, blk + 4, &sc, &m);
        p.d0 = d * (float)sc; p.d1 = dmin * (float)m;
        const int sh = (ib & 1) ? 4 : 0;
        auto mk = [&](uint32_t lv, uint32_t hv) -> uint32_t {
            return ((lv >> sh) & 0x0F0F0F0Fu) | (((hv >> ib) & 0x01010101u) << 4);
        };
        p.w[0] = mk(l0.x, h0.x); p.w[1] = mk(l0.y, h0.y);
        p.w[2] = mk(l0.z, h0.z); p.w[3] = mk(l0.w, h0.w);
        p.w[4] = mk(l1.x, h1.x); p.w[5] = mk(l1.y, h1.y);
        p.w[6] = mk(l1.z, h1.z); p.w[7] = mk(l1.w, h1.w);
    } else if constexpr (WT == (int)gx::kT_Q6_K) {
        const uint8_t* blk = row + (sb >> 3) * 210;
        const int ib = (int)(sb & 7);
        const int n = ib >> 2, qtr = ib & 3, qsh = 2 * qtr;
        const uint8_t* ql = blk + n * 64 + ((qtr & 1) ? 32 : 0);
        const uint8_t* qh = blk + 128 + n * 32;
        const uint16_t sc16 = ld16_c(blk + 192 + n * 8 + 2 * qtr);
        const float d = h2f(ld16_c(blk + 208));
        p.d0 = d * (float)(int8_t)(sc16 & 0xFFu);
        p.d1 = d * (float)(int8_t)(sc16 >> 8);
        const int lsh = (qtr < 2) ? 0 : 4;
        uint32_t qlw[8], qhw[8];
        ld32B_a2_c(ql, qlw);
        ld32B_a2_c(qh, qhw);
#pragma unroll
        for (int i = 0; i < 8; ++i)
            p.w[i] = ((qlw[i] >> lsh) & 0x0F0F0F0Fu) | (((qhw[i] >> qsh) & 0x03030303u) << 4);
    } else if constexpr (WT == (int)gx::kT_Q8_0) {
        const uint8_t* blk = row + sb * 34;
        p.d0 = h2f(ld16_c(blk));
        p.d1 = 0.0f;
        ld32B_a2_nt(blk + 2, p.w);
    }
}

template <int WT>
__device__ __forceinline__ float dot_kq_q8(const KqPack& p, const gxi::BlockQ8_1& bk) {
    const uint4 q0 = *(const uint4*)(bk.qs + 0);
    const uint4 q1 = *(const uint4*)(bk.qs + 16);
    int i0 = gxi::sdot4((int)p.w[0], (int)q0.x, 0);
    i0 = gxi::sdot4((int)p.w[1], (int)q0.y, i0);
    i0 = gxi::sdot4((int)p.w[2], (int)q0.z, i0);
    i0 = gxi::sdot4((int)p.w[3], (int)q0.w, i0);
    if constexpr (WT == (int)gx::kT_Q6_K) {
        int i1 = gxi::sdot4((int)p.w[4], (int)q1.x, 0);
        i1 = gxi::sdot4((int)p.w[5], (int)q1.y, i1);
        i1 = gxi::sdot4((int)p.w[6], (int)q1.z, i1);
        i1 = gxi::sdot4((int)p.w[7], (int)q1.w, i1);
        return mul_rn_f32(bk.d, p.d0 * ((float)i0 - 32.0f * bk.sy0) + p.d1 * ((float)i1 - 32.0f * bk.sy1));
    } else {
        i0 = gxi::sdot4((int)p.w[4], (int)q1.x, i0);
        i0 = gxi::sdot4((int)p.w[5], (int)q1.y, i0);
        i0 = gxi::sdot4((int)p.w[6], (int)q1.z, i0);
        i0 = gxi::sdot4((int)p.w[7], (int)q1.w, i0);
        if constexpr (WT == (int)gx::kT_Q8_0) {
            return mul_rn_f32(p.d0 * bk.d, (float)i0);
        } else {
            return mul_rn_f32(bk.d, p.d0 * (float)i0 - p.d1 * (bk.sy0 + bk.sy1));
        }
    }
}

// Pass 3 rev4: Streaming zero-LDS 0-ULP FP32 dot directly from 10-VGPR `KqPack`,
// bit-identical to `iq_moe_dot.hip` `dot32_t<WT>` (`fmaf(d*q - m, x, acc)`) across
// ALL 4 formats (Q4_K, Q5_K, Q6_K, Q8_0) and across T=1 & T=2..16!
template <int WT>
__device__ __forceinline__ float dot_kq_f32(const KqPack& p, const float* __restrict__ xp) {
    if constexpr (WT == (int)gx::kT_Q6_K) {
        float sw = 0.0f;
#pragma unroll
        for (int g = 0; g < 8; ++g) {
            const float4 xv = *(const float4*)(xp + g * 4);
            const uint32_t q = p.w[g];
            const float ds = (g < 4) ? p.d0 : p.d1;
            sw = fmaf(ds * (float)((int)(q & 0xFFu)         - 32), xv.x, sw);
            sw = fmaf(ds * (float)((int)((q >>  8) & 0xFFu) - 32), xv.y, sw);
            sw = fmaf(ds * (float)((int)((q >> 16) & 0xFFu) - 32), xv.z, sw);
            sw = fmaf(ds * (float)((int)(q >> 24)           - 32), xv.w, sw);
        }
        return sw;
    } else if constexpr (WT == (int)gx::kT_Q8_0) {
        float sw = 0.0f;
#pragma unroll
        for (int g = 0; g < 8; ++g) {
            const float4 xv = *(const float4*)(xp + g * 4);
            const uint32_t q = p.w[g];
            sw = fmaf(p.d0 * (float)(int8_t)(q & 0xFFu),         xv.x, sw);
            sw = fmaf(p.d0 * (float)(int8_t)((q >>  8) & 0xFFu), xv.y, sw);
            sw = fmaf(p.d0 * (float)(int8_t)((q >> 16) & 0xFFu), xv.z, sw);
            sw = fmaf(p.d0 * (float)(int8_t)(q >> 24),           xv.w, sw);
        }
        return sw;
    } else {
        float sw = 0.0f;
#pragma unroll
        for (int g = 0; g < 8; ++g) {
            const float4 xv = *(const float4*)(xp + g * 4);
            const uint32_t q = p.w[g];
            sw = fmaf(fmaf(p.d0, (float)(q & 0xFFu),         -p.d1), xv.x, sw);
            sw = fmaf(fmaf(p.d0, (float)((q >>  8) & 0xFFu), -p.d1), xv.y, sw);
            sw = fmaf(fmaf(p.d0, (float)((q >> 16) & 0xFFu), -p.d1), xv.z, sw);
            sw = fmaf(fmaf(p.d0, (float)(q >> 24),           -p.d1), xv.w, sw);
        }
        return sw;
    }
}

// T=1 Routed-Only Q8_1 NT MoE GU (hoisted 2-subblock NT loads for 2x MLP; shexp ran in router!)
template <typename Spec, int WT>
__global__ void __launch_bounds__(256, 4)
k_moe_gu_q8_t1_s50(Args P) {
    GX_KACQ();
    static constexpr int kEmbd = Spec::kEmbd;
    static constexpr int kFfn  = Spec::kFfn;
    static constexpr int kNbs  = kEmbd >> 5;
    static_assert(kNbs == 64, "k_moe_gu_q8_t1_s50 expects kEmbd=2048");
    const int wid  = (int)(threadIdx.x >> 5);
    const int lane = (int)(threadIdx.x & 31u);
    const int r    = (int)blockIdx.x * 8 + wid;
    const int j    = (int)blockIdx.y;
    if (r >= kFfn || j >= *P.n_local) return;
    const int li = tp_local_expert(P.local_e[j]);
    const LayerAddr& L = P.lay[0];
    const uint8_t* ex = tp2_ex_range(L, li);
    if (!ex) return;
    const gxi::BlockQ8_1* bq = (const gxi::BlockQ8_1*)P.x_q8;
    float ag;
    {
        const uint8_t* rg = ex + (int64_t)r * L.ex_rbg;
        KqPack p0, p1;
        load_kq_i8<WT>(rg, lane, p0);
        load_kq_i8<WT>(rg, lane + 32, p1);
        ag = warp_sum_32(dot_kq_q8<WT>(p0, bq[lane]) + dot_kq_q8<WT>(p1, bq[lane + 32]));
    }
    float au;
    {
        const uint8_t* ru = ex + L.ex_gb + (int64_t)r * L.ex_rbu;
        KqPack p0, p1;
        load_kq_i8<WT>(ru, lane, p0);
        load_kq_i8<WT>(ru, lane + 32, p1);
        au = warp_sum_32(dot_kq_q8<WT>(p0, bq[lane]) + dot_kq_q8<WT>(p1, bq[lane + 32]));
    }
    if (lane == 0) {
        if (r == 0) {
            if (L.ex_hits) atomicAdd(&L.ex_hits[li], 1u);
            if (L.ex_miss && L.ex_loc && L.ex_loc[li] < 0) atomicAdd(L.ex_miss, 1);
        }
        P.hbuf[(size_t)j * kFfn + r] = silu_f(ag) * au;
    }
}

// T=1 Q8_1 NT Routed Down + Pre-Quantized Sharded shexp Down + Direct-Push N=16 AR!
template <typename Spec, int WT, bool FUSE_AR>
__global__ void __launch_bounds__(128, 8)
k_moe_down_plus_sh_q8_t1_s50(Args P) {
    GX_KACQ();
    static constexpr int kEmbd = Spec::kEmbd;
    static constexpr int kFfn  = Spec::kFfn;
    static constexpr int kTopK = Spec::kTopK;
    static constexpr int kShLoc = kFfn / Spec::kTP;  // 256 (TP=2) or 512 (TP=1)
    static_assert(kFfn == 512 && kTopK <= 8, "k_moe_down_plus_sh_q8_t1_s50 geometry");

    __shared__ __align__(16) gxi::BlockQ8_1 sh_hq[kTopK][16];  // 6 KB max -> 4+ WGs/CU!
    const int tid  = (int)threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int nl   = *P.n_local;

    for (int idx = wid; idx < nl * 16; idx += 4) {
        const int j = idx >> 4;
        const int b = idx & 15;
        gxi::ibq_make_warp(P.hbuf + (size_t)j * kFfn + (b << 5), &sh_hq[j][b], lane);
    }
    __syncthreads();

    const int hw = lane >> 4;
    const int hl = lane & 15;
    const int r_loc = wid * 2 + hw;
    const int bid = (int)blockIdx.x;
    const int r = bid * 8 + r_loc;
    const LayerAddr& L = P.lay[0];

    float acc = 0.0f;
    for (int j = 0; j < nl; ++j) {
        const uint8_t* ex = tp2_ex_range(L, tp_local_expert(P.local_e[j]));
        if (!ex) continue;
        const uint8_t* rd = ex + L.ex_gb + L.ex_ub + (int64_t)r * L.ex_rbd;
        KqPack p; load_kq_i8<WT>(rd, hl, p);
        const float a = dot_kq_q8<WT>(p, sh_hq[j][hl]);
        acc = fmaf(P.lw[j], warp_sum_16(a), acc);
    }

    // Sharded shexp down reading pre-quantized `sh_h_q8` from `P.sh_out` (0 sh_h quant, kShScale=1.0f!)
    const I8Mat md = L.shd8;
    const int sh_off = (Spec::kTP > 1) ? (P.rank * kShLoc) : 0;
    const int8_t* wrow = md.q + (int64_t)r * 512 + sh_off;
    const uint16_t* drow = (const uint16_t*)md.dm + (int64_t)r * 16 + (sh_off >> 5);
    const gxi::BlockQ8_1* sh_q8 = (const gxi::BlockQ8_1*)P.sh_out;
    const int off = (hl & 1) << 4;
    float sh_part = 0.0f;
    {
        const uint4 w0 = gx::gx_ld_nt_u4<true>(wrow + (hl << 4));
        const int b0 = hl >> 1;
        const uint16_t dh0 = drow[b0];
        const gxi::BlockQ8_1& bk0 = sh_q8[b0];
        const uint4 qx0 = *(const uint4*)(bk0.qs + off);
        int i0 = gxi::sdot4((int)w0.x, (int)qx0.x, 0);
        i0 = gxi::sdot4((int)w0.y, (int)qx0.y, i0);
        i0 = gxi::sdot4((int)w0.z, (int)qx0.z, i0);
        i0 = gxi::sdot4((int)w0.w, (int)qx0.w, i0);
        sh_part = fmaf(h2f(dh0) * bk0.d, (float)i0, 0.0f);
    }
    if constexpr (Spec::kTP == 1) {
        const uint4 w1 = gx::gx_ld_nt_u4<true>(wrow + ((hl + 16) << 4));
        const int b1 = (hl + 16) >> 1;
        const uint16_t dh1 = drow[b1];
        const gxi::BlockQ8_1& bk1 = sh_q8[b1];
        const uint4 qx1 = *(const uint4*)(bk1.qs + off);
        int i1 = gxi::sdot4((int)w1.x, (int)qx1.x, 0);
        i1 = gxi::sdot4((int)w1.y, (int)qx1.y, i1);
        i1 = gxi::sdot4((int)w1.z, (int)qx1.z, i1);
        i1 = gxi::sdot4((int)w1.w, (int)qx1.w, i1);
        sh_part += fmaf(h2f(dh1) * bk1.d, (float)i1, 0.0f);
    }
    const float sh_acc = warp_sum_16(sh_part);
    const float val = acc + P.sh_gate[0] * sh_acc;
    if (hl == 0) P.routed[r] = acc;
    if constexpr (FUSE_AR) {
        ar_epilogue_t1_push<Spec>(P, bid, tid, wid, hl == 0, r_loc, val);
    } else {
        if (hl == 0) P.block_out[r] = val;
    }
}

// Pass 3 rev4 DEFAULT T=1 Routed-Only Hoisted 0-ULP FP32 MoE GU (shexp ran in router!)
template <typename Spec, int WT>
__global__ void __launch_bounds__(256, 4)
k_moe_gu_fp32_t1_s50(Args P) {
    GX_KACQ();
    static constexpr int kEmbd = Spec::kEmbd, kFfn = Spec::kFfn, kNbs = kEmbd >> 5;
    static_assert(kNbs == 64, "k_moe_gu_fp32_t1_s50 expects kEmbd=2048");
    const int wid = (int)(threadIdx.x >> 5), lane = (int)(threadIdx.x & 31u);
    const int r = (int)blockIdx.x * 8 + wid, j = (int)blockIdx.y;
    if (r >= kFfn || j >= *P.n_local) return;
    const int li = tp_local_expert(P.local_e[j]);
    const LayerAddr& L = P.lay[0];
    const uint8_t* ex = tp2_ex_range(L, li);
    if (!ex) return;
    const float* x0 = P.mixed + ((int64_t)lane << 5);
    const float* x1 = P.mixed + (((int64_t)lane + 32) << 5);
    float ag;
    {
        const uint8_t* rg = ex + (int64_t)r * L.ex_rbg;
        KqPack p0, p1;
        load_kq_i8<WT>(rg, lane, p0);
        load_kq_i8<WT>(rg, lane + 32, p1);
        ag = warp_sum_32(dot_kq_f32<WT>(p0, x0) + dot_kq_f32<WT>(p1, x1));
    }
    float au;
    {
        const uint8_t* ru = ex + L.ex_gb + (int64_t)r * L.ex_rbu;
        KqPack p0, p1;
        load_kq_i8<WT>(ru, lane, p0);
        load_kq_i8<WT>(ru, lane + 32, p1);
        au = warp_sum_32(dot_kq_f32<WT>(p0, x0) + dot_kq_f32<WT>(p1, x1));
    }
    if (lane == 0) {
        if (r == 0) {
            if (L.ex_hits) atomicAdd(&L.ex_hits[li], 1u);
            if (L.ex_miss && L.ex_loc && L.ex_loc[li] < 0) atomicAdd(L.ex_miss, 1);
        }
        P.hbuf[(size_t)j * kFfn + r] = silu_f(ag) * au;
    }
}

// Unsharded FP32 fallback T=1 MoE GU+shexp (used when SHARD_SH == 0!)
template <typename Spec, int WT>
__global__ void __launch_bounds__(256, 4)
k_moe_gu_plus_sh_fp32_s50(Args P) {
    GX_KACQ();
    static constexpr int kEmbd = Spec::kEmbd, kFfn = Spec::kFfn, kTopK = Spec::kTopK, kNbs = kEmbd >> 5;
    const int wid = (int)(threadIdx.x >> 5), lane = (int)(threadIdx.x & 31u);
    const int r = (int)blockIdx.x * 8 + wid, j = (int)blockIdx.y;
    if (r >= kFfn) return;
    if (j == kTopK) {
        const gxi::BlockQ8_1* bq = (const gxi::BlockQ8_1*)P.x_q8;
        const I8Mat mg = P.lay[0].shg8, mu = P.lay[0].shu8;
        const float ag = (mg.dm16 == 10) ? q8h16_row_dot_nt<kEmbd>(mg.q, mg.dm, bq, r, kEmbd, lane)
                                         : i8soa_dm0_row_dot_nt<kEmbd>(mg.q, mg.dm, bq, r, lane);
        const float au = (mu.dm16 == 10) ? q8h16_row_dot_nt<kEmbd>(mu.q, mu.dm, bq, r, kEmbd, lane)
                                         : i8soa_dm0_row_dot_nt<kEmbd>(mu.q, mu.dm, bq, r, lane);
        if (lane == 0) P.sh_h[r] = silu_f(ag) * au;
        return;
    }
    if (j >= *P.n_local) return;
    const int li = tp_local_expert(P.local_e[j]);
    const LayerAddr& L = P.lay[0];
    const uint8_t* ex = tp2_ex_range(L, li);
    if (!ex) return;
    const float* x0 = P.mixed + ((int64_t)lane << 5);
    const float* x1 = P.mixed + (((int64_t)lane + 32) << 5);
    float ag;
    {
        const uint8_t* rg = ex + (int64_t)r * L.ex_rbg;
        KqPack p0, p1;
        load_kq_i8<WT>(rg, lane, p0);
        load_kq_i8<WT>(rg, lane + 32, p1);
        ag = warp_sum_32(dot_kq_f32<WT>(p0, x0) + dot_kq_f32<WT>(p1, x1));
    }
    float au;
    {
        const uint8_t* ru = ex + L.ex_gb + (int64_t)r * L.ex_rbu;
        KqPack p0, p1;
        load_kq_i8<WT>(ru, lane, p0);
        load_kq_i8<WT>(ru, lane + 32, p1);
        au = warp_sum_32(dot_kq_f32<WT>(p0, x0) + dot_kq_f32<WT>(p1, x1));
    }
    if (lane == 0) {
        if (r == 0) {
            if (L.ex_hits) atomicAdd(&L.ex_hits[li], 1u);
            if (L.ex_miss && L.ex_loc && L.ex_loc[li] < 0) atomicAdd(L.ex_miss, 1);
        }
        P.hbuf[(size_t)j * kFfn + r] = silu_f(ag) * au;
    }
}

// Pass 3 rev3 DEFAULT T=1 Routed FP32-hbuf Down (`dot_kq_f32`, ZERO LDS, ZERO hbuf quant!)
// + Sharded pre-quantized shexp Down (`SHARDED_Q8=true`: reads `P.sh_out`, 0 sh_h quant!)
// + Winning-Block-Only N=16 AR (`ar_epilogue_t1_push`)!
template <typename Spec, int WT, bool FUSE_AR, bool SHARDED_Q8>
__global__ void __launch_bounds__(128, 8)
k_moe_down_plus_sh_fp32_s50(Args P) {
    GX_KACQ();
    static constexpr int kFfn = Spec::kFfn;
    static constexpr int kShLoc = SHARDED_Q8 ? (kFfn / Spec::kTP) : kFfn;
    static constexpr float kShS = SHARDED_Q8 ? 1.0f : ((Spec::kTP > 1) ? 0.5f : 1.0f);
    __shared__ __align__(16) gxi::BlockQ8_1 bq_lds[SHARDED_Q8 ? 1 : 16];
    const int tid = (int)threadIdx.x, wid = tid >> 5, lane = tid & 31;
    if constexpr (!SHARDED_Q8) {
#pragma unroll
        for (int it = 0; it < 4; ++it)
            gxi::ibq_make_warp(P.sh_h + ((it * 4 + wid) << 5), bq_lds + it * 4 + wid, lane);
        __syncthreads();
    }
    const int hw = lane >> 4, hl = lane & 15, r_loc = wid * 2 + hw, bid = (int)blockIdx.x, r = bid * 8 + r_loc;
    const LayerAddr& L = P.lay[0];
    const int nl = *P.n_local;
    float acc = 0.0f;
    for (int j = 0; j < nl; ++j) {
        const uint8_t* ex = tp2_ex_range(L, tp_local_expert(P.local_e[j]));
        if (!ex) continue;
        const uint8_t* rd = ex + L.ex_gb + L.ex_ub + (int64_t)r * L.ex_rbd;
        KqPack p; load_kq_i8<WT>(rd, hl, p);
        acc = fmaf(P.lw[j], warp_sum_16(dot_kq_f32<WT>(p, P.hbuf + (size_t)j * kFfn + (hl << 5))), acc);
    }

    const I8Mat md = L.shd8;
    const int sh_off = (SHARDED_Q8 && Spec::kTP > 1) ? (P.rank * kShLoc) : 0;
    const int8_t* wrow = md.q + (int64_t)r * 512 + sh_off;
    const int b0 = hl >> 1, off = (hl & 1) << 4;
    const gxi::BlockQ8_1* bq_src = SHARDED_Q8 ? (const gxi::BlockQ8_1*)P.sh_out : bq_lds;
    float sh_part = 0.0f;
    if constexpr (SHARDED_Q8) {
        const uint16_t* dr = (const uint16_t*)md.dm + (int64_t)r * 16 + (sh_off >> 5);
        const uint4 w0 = gx::gx_ld_nt_u4<true>(wrow + (hl << 4));
        const float d0 = h2f(dr[b0]);
        const gxi::BlockQ8_1& bk0 = bq_src[b0];
        const uint4 qx0 = *(const uint4*)(bk0.qs + off);
        int i0 = gxi::sdot4((int)w0.x, (int)qx0.x, 0); i0 = gxi::sdot4((int)w0.y, (int)qx0.y, i0);
        i0 = gxi::sdot4((int)w0.z, (int)qx0.z, i0); i0 = gxi::sdot4((int)w0.w, (int)qx0.w, i0);
        sh_part = fmaf(d0 * bk0.d, (float)i0, 0.0f);
        if constexpr (Spec::kTP == 1) {
            const uint4 w1 = gx::gx_ld_nt_u4<true>(wrow + ((hl + 16) << 4));
            const int b1 = (hl + 16) >> 1;
            const float d1 = h2f(dr[b1]);
            const gxi::BlockQ8_1& bk1 = bq_src[b1];
            const uint4 qx1 = *(const uint4*)(bk1.qs + off);
            int i1 = gxi::sdot4((int)w1.x, (int)qx1.x, 0); i1 = gxi::sdot4((int)w1.y, (int)qx1.y, i1);
            i1 = gxi::sdot4((int)w1.z, (int)qx1.z, i1); i1 = gxi::sdot4((int)w1.w, (int)qx1.w, i1);
            sh_part += fmaf(d1 * bk1.d, (float)i1, 0.0f);
        }
    } else {
        const uint4 w0 = gx::gx_ld_nt_u4<true>(wrow + (hl << 4));
        const uint4 w1 = gx::gx_ld_nt_u4<true>(wrow + ((hl + 16) << 4));
        const int b1 = (hl + 16) >> 1;
        float d0f, m0f = 0.0f, d1f, m1f = 0.0f;
        if (md.dm16 == 10) {
            const uint16_t* dr = (const uint16_t*)md.dm + (int64_t)r * 16;
            d0f = h2f(dr[b0]); d1f = h2f(dr[b1]);
        } else {
            const float2* dr = md.dm + (int64_t)r * 16;
            d0f = dr[b0].x; m0f = dr[b0].y; d1f = dr[b1].x; m1f = dr[b1].y;
        }
        const gxi::BlockQ8_1& bk0 = bq_src[b0], &bk1 = bq_src[b1];
        const uint4 qx0 = *(const uint4*)(bk0.qs + off), qx1 = *(const uint4*)(bk1.qs + off);
        int i0 = gxi::sdot4((int)w0.x, (int)qx0.x, 0); i0 = gxi::sdot4((int)w0.y, (int)qx0.y, i0);
        i0 = gxi::sdot4((int)w0.z, (int)qx0.z, i0); i0 = gxi::sdot4((int)w0.w, (int)qx0.w, i0);
        int i1 = gxi::sdot4((int)w1.x, (int)qx1.x, 0); i1 = gxi::sdot4((int)w1.y, (int)qx1.y, i1);
        i1 = gxi::sdot4((int)w1.z, (int)qx1.z, i1); i1 = gxi::sdot4((int)w1.w, (int)qx1.w, i1);
        const float sy0 = off ? bk0.sy1 : bk0.sy0, sy1 = off ? bk1.sy1 : bk1.sy0;
        const float s0 = fmaf(d0f * bk0.d, (float)i0, 0.0f) - m0f * (bk0.d * sy0);
        const float s1 = fmaf(d1f * bk1.d, (float)i1, 0.0f) - m1f * (bk1.d * sy1);
        sh_part = s0 + s1;
    }
    const float val = acc + (kShS * P.sh_gate[0]) * warp_sum_16(sh_part);
    if (hl == 0) P.routed[r] = acc;
    if constexpr (FUSE_AR) ar_epilogue_t1_push<Spec>(P, bid, tid, wid, hl == 0, r_loc, val);
    else if (hl == 0) P.block_out[r] = val;
}

template <typename Spec>
static inline bool launch_moe_t1_s50(const LayerAddr& A, const Args& P, bool use_xq8,
                                     bool do_fuse_ar, bool router_did_sh, hipStream_t s) {
    if (!(s50_mask<Spec>() & 8)) return false;
    if constexpr (Spec::kFfn == 512 && Spec::kFfnSubBlocks == 16 &&
                  Spec::kEmbd == 2048 && Spec::kTopK <= 8) {
        if (!use_xq8 || !P.x_q8 || !A.ex_gb || A.ex_gt != A.ex_ut) return false;
        if (do_fuse_ar && (!(P.s4_mask & 2) || P.ar_old || P.ar_warm_peer)) return false;
        if ((A.shg8.dm16 != 10 && A.shg8.dm16 != 0) ||
            (A.shu8.dm16 != 10 && A.shu8.dm16 != 0) ||
            (A.shd8.dm16 != 10 && A.shd8.dm16 != 0))
            return false;
        const int gt = (int)A.ex_gt, dt = (int)A.ex_dt;
        const auto ok_wt = [](int t) {
            return t == (int)gx::kT_Q4_K || t == (int)gx::kT_Q5_K ||
                   t == (int)gx::kT_Q6_K || t == (int)gx::kT_Q8_0;
        };
        if (!ok_wt(gt) || !ok_wt(dt)) return false;

        const bool use_sharded = router_did_sh && (A.shd8.dm16 == 10);
        if (use_sharded) {
            const dim3 g_gu(Spec::kFfn / 8, Spec::kTopK);
            if (s50_q8moe_on<Spec>()) {
                switch (gt) {
                    case (int)gx::kT_Q4_K: k_moe_gu_q8_t1_s50<Spec, (int)gx::kT_Q4_K><<<g_gu, 256, 0, s>>>(P); break;
                    case (int)gx::kT_Q5_K: k_moe_gu_q8_t1_s50<Spec, (int)gx::kT_Q5_K><<<g_gu, 256, 0, s>>>(P); break;
                    case (int)gx::kT_Q6_K: k_moe_gu_q8_t1_s50<Spec, (int)gx::kT_Q6_K><<<g_gu, 256, 0, s>>>(P); break;
                    case (int)gx::kT_Q8_0: k_moe_gu_q8_t1_s50<Spec, (int)gx::kT_Q8_0><<<g_gu, 256, 0, s>>>(P); break;
                    default: return false;
                }
            } else {
                // Pass 3 rev4 DEFAULT: 0-ULP Hoisted FP32 GU + Sharded shexp!
                switch (gt) {
                    case (int)gx::kT_Q4_K: k_moe_gu_fp32_t1_s50<Spec, (int)gx::kT_Q4_K><<<g_gu, 256, 0, s>>>(P); break;
                    case (int)gx::kT_Q5_K: k_moe_gu_fp32_t1_s50<Spec, (int)gx::kT_Q5_K><<<g_gu, 256, 0, s>>>(P); break;
                    case (int)gx::kT_Q6_K: k_moe_gu_fp32_t1_s50<Spec, (int)gx::kT_Q6_K><<<g_gu, 256, 0, s>>>(P); break;
                    case (int)gx::kT_Q8_0: k_moe_gu_fp32_t1_s50<Spec, (int)gx::kT_Q8_0><<<g_gu, 256, 0, s>>>(P); break;
                    default: return false;
                }
            }
            if (s50_q8moe_on<Spec>() && s50_q8down_on<Spec>()) {
                if (do_fuse_ar) {
                    switch (dt) {
                        case (int)gx::kT_Q4_K: k_moe_down_plus_sh_q8_t1_s50<Spec, (int)gx::kT_Q4_K, true><<<Spec::kArBlocks, 128, 0, s>>>(P); break;
                        case (int)gx::kT_Q5_K: k_moe_down_plus_sh_q8_t1_s50<Spec, (int)gx::kT_Q5_K, true><<<Spec::kArBlocks, 128, 0, s>>>(P); break;
                        case (int)gx::kT_Q6_K: k_moe_down_plus_sh_q8_t1_s50<Spec, (int)gx::kT_Q6_K, true><<<Spec::kArBlocks, 128, 0, s>>>(P); break;
                        case (int)gx::kT_Q8_0: k_moe_down_plus_sh_q8_t1_s50<Spec, (int)gx::kT_Q8_0, true><<<Spec::kArBlocks, 128, 0, s>>>(P); break;
                        default: return false;
                    }
                } else {
                    switch (dt) {
                        case (int)gx::kT_Q4_K: k_moe_down_plus_sh_q8_t1_s50<Spec, (int)gx::kT_Q4_K, false><<<Spec::kArBlocks, 128, 0, s>>>(P); break;
                        case (int)gx::kT_Q5_K: k_moe_down_plus_sh_q8_t1_s50<Spec, (int)gx::kT_Q5_K, false><<<Spec::kArBlocks, 128, 0, s>>>(P); break;
                        case (int)gx::kT_Q6_K: k_moe_down_plus_sh_q8_t1_s50<Spec, (int)gx::kT_Q6_K, false><<<Spec::kArBlocks, 128, 0, s>>>(P); break;
                        case (int)gx::kT_Q8_0: k_moe_down_plus_sh_q8_t1_s50<Spec, (int)gx::kT_Q8_0, false><<<Spec::kArBlocks, 128, 0, s>>>(P); break;
                        default: return false;
                    }
                }
            } else {
                // DEFAULT Pass 3 rev4: 0-ULP FP32 hbuf Down (0 LDS, 0 KLD drift) + Sharded sh_h_q8!
                if (do_fuse_ar) {
                    switch (dt) {
                        case (int)gx::kT_Q4_K: k_moe_down_plus_sh_fp32_s50<Spec, (int)gx::kT_Q4_K, true, true><<<Spec::kArBlocks, 128, 0, s>>>(P); break;
                        case (int)gx::kT_Q5_K: k_moe_down_plus_sh_fp32_s50<Spec, (int)gx::kT_Q5_K, true, true><<<Spec::kArBlocks, 128, 0, s>>>(P); break;
                        case (int)gx::kT_Q6_K: k_moe_down_plus_sh_fp32_s50<Spec, (int)gx::kT_Q6_K, true, true><<<Spec::kArBlocks, 128, 0, s>>>(P); break;
                        case (int)gx::kT_Q8_0: k_moe_down_plus_sh_fp32_s50<Spec, (int)gx::kT_Q8_0, true, true><<<Spec::kArBlocks, 128, 0, s>>>(P); break;
                        default: return false;
                    }
                } else {
                    switch (dt) {
                        case (int)gx::kT_Q4_K: k_moe_down_plus_sh_fp32_s50<Spec, (int)gx::kT_Q4_K, false, true><<<Spec::kArBlocks, 128, 0, s>>>(P); break;
                        case (int)gx::kT_Q5_K: k_moe_down_plus_sh_fp32_s50<Spec, (int)gx::kT_Q5_K, false, true><<<Spec::kArBlocks, 128, 0, s>>>(P); break;
                        case (int)gx::kT_Q6_K: k_moe_down_plus_sh_fp32_s50<Spec, (int)gx::kT_Q6_K, false, true><<<Spec::kArBlocks, 128, 0, s>>>(P); break;
                        case (int)gx::kT_Q8_0: k_moe_down_plus_sh_fp32_s50<Spec, (int)gx::kT_Q8_0, false, true><<<Spec::kArBlocks, 128, 0, s>>>(P); break;
                        default: return false;
                    }
                }
            }
            return true;
        }

        // Unsharded FP32 fallback (GX_S50_Q8MOE bit3==0)
        const dim3 g_gu(Spec::kFfn / 8, Spec::kTopK + 1);
        switch (gt) {
            case (int)gx::kT_Q4_K: k_moe_gu_plus_sh_fp32_s50<Spec, (int)gx::kT_Q4_K><<<g_gu, 256, 0, s>>>(P); break;
            case (int)gx::kT_Q5_K: k_moe_gu_plus_sh_fp32_s50<Spec, (int)gx::kT_Q5_K><<<g_gu, 256, 0, s>>>(P); break;
            case (int)gx::kT_Q6_K: k_moe_gu_plus_sh_fp32_s50<Spec, (int)gx::kT_Q6_K><<<g_gu, 256, 0, s>>>(P); break;
            case (int)gx::kT_Q8_0: k_moe_gu_plus_sh_fp32_s50<Spec, (int)gx::kT_Q8_0><<<g_gu, 256, 0, s>>>(P); break;
            default: return false;
        }
        if (do_fuse_ar) {
            switch (dt) {
                case (int)gx::kT_Q4_K: k_moe_down_plus_sh_fp32_s50<Spec, (int)gx::kT_Q4_K, true, false><<<Spec::kArBlocks, 128, 0, s>>>(P); break;
                case (int)gx::kT_Q5_K: k_moe_down_plus_sh_fp32_s50<Spec, (int)gx::kT_Q5_K, true, false><<<Spec::kArBlocks, 128, 0, s>>>(P); break;
                case (int)gx::kT_Q6_K: k_moe_down_plus_sh_fp32_s50<Spec, (int)gx::kT_Q6_K, true, false><<<Spec::kArBlocks, 128, 0, s>>>(P); break;
                case (int)gx::kT_Q8_0: k_moe_down_plus_sh_fp32_s50<Spec, (int)gx::kT_Q8_0, true, false><<<Spec::kArBlocks, 128, 0, s>>>(P); break;
                default: return false;
            }
        } else {
            switch (dt) {
                case (int)gx::kT_Q4_K: k_moe_down_plus_sh_fp32_s50<Spec, (int)gx::kT_Q4_K, false, false><<<Spec::kArBlocks, 128, 0, s>>>(P); break;
                case (int)gx::kT_Q5_K: k_moe_down_plus_sh_fp32_s50<Spec, (int)gx::kT_Q5_K, false, false><<<Spec::kArBlocks, 128, 0, s>>>(P); break;
                case (int)gx::kT_Q6_K: k_moe_down_plus_sh_fp32_s50<Spec, (int)gx::kT_Q6_K, false, false><<<Spec::kArBlocks, 128, 0, s>>>(P); break;
                case (int)gx::kT_Q8_0: k_moe_down_plus_sh_fp32_s50<Spec, (int)gx::kT_Q8_0, false, false><<<Spec::kArBlocks, 128, 0, s>>>(P); break;
                default: return false;
            }
        }
        return true;
    }
    (void)A; (void)P; (void)use_xq8; (void)do_fuse_ar; (void)router_did_sh; (void)s;
    return false;
}

// ============================================================================
// 7. Bit 4: T=2..16 Certified 2D Q8_1 NT MoE + Zero-LDS TB>=9 + Comb+AR+do_hcw
// ============================================================================
struct S50ExDesc {
    const void*        ex_vram;
    const void*        ex_ovf;
    const void* const* ex_ovf_ptr;   // §50.2: live device &lay_dev[L].ex_ovf (safe across pool_borrow_idle/pool_after_prefill!)
    const void*    ex_host;
    const int32_t* ex_loc;
    uint32_t*      ex_hits;
    int32_t*       ex_miss;
    int64_t        ex_stride;
    int64_t        ex_gb;
    int64_t        ex_ub;
    int64_t        ex_rbg;
    int64_t        ex_rbu;
    int64_t        ex_rbd;
};

__device__ __forceinline__ const uint8_t* s50_ex_base(const S50ExDesc& D, int li) {
    if (D.ex_loc) {
        const int slot = D.ex_loc[li];
        if (slot >= gx::kExOvfBase) {
            const void* ovf = D.ex_ovf_ptr ? *D.ex_ovf_ptr : D.ex_ovf;
            return ovf ? ((const uint8_t*)ovf + (int64_t)(slot - gx::kExOvfBase) * D.ex_stride) : nullptr;
        }
        if (slot >= 0)
            return D.ex_vram ? ((const uint8_t*)D.ex_vram + (int64_t)slot * D.ex_stride) : nullptr;
        return D.ex_host ? ((const uint8_t*)D.ex_host + (int64_t)(-slot - 1) * D.ex_stride) : nullptr;
    }
    return D.ex_vram ? ((const uint8_t*)D.ex_vram + (int64_t)li * D.ex_stride) : nullptr;
}

// T=2..16 Certified 1-rpw Q8_1 NT MoE GU (hoisted 2-subblock NT loads across ALL TB=2..16 -> 0-ULP to T=1!)
template <typename Spec, int TB, int WT>
__global__ void __launch_bounds__(256, (TB <= 8) ? 4 : 2)
k_moe_gu_2d_q8_s50(S50ExDesc D, const gxi::BlockQ8_1* __restrict__ bq_t, float* __restrict__ hbuf,
                   const int* __restrict__ uniq_li, const unsigned* __restrict__ umask,
                   const int* __restrict__ uslot, const int* __restrict__ ucount) {
    GX_KACQ();
    static constexpr int kEmbd = Spec::kEmbd, kFfn = Spec::kFfn, kTopK = Spec::kTopK, kNbs = kEmbd >> 5;
    static_assert(kNbs == 64, "k_moe_gu_2d_q8_s50 expects kEmbd=2048");
    const int u = (int)blockIdx.y;
    if (u >= *ucount) return;
    const unsigned mask = umask[u];
    if (mask == 0u) return;
    const int li = uniq_li[u];
    const uint8_t* ex = s50_ex_base(D, li);
    if (!ex) return;
    const int wid = (int)(threadIdx.x >> 5), lane = (int)(threadIdx.x & 31u);
    const int r = (int)blockIdx.x * 8 + wid;
    if (r >= kFfn) return;
    const uint8_t* rg = ex + (int64_t)r * D.ex_rbg;
    const uint8_t* ru = ex + D.ex_gb + (int64_t)r * D.ex_rbu;

    if ((mask & (mask - 1u)) == 0u) {
        const int t0 = __ffs((int)mask) - 1;
        const gxi::BlockQ8_1* bq0 = bq_t + t0 * kNbs;
        KqPack p0, p1;
        load_kq_i8<WT>(rg, lane, p0);
        load_kq_i8<WT>(rg, lane + 32, p1);
        const float ag = warp_sum_32(dot_kq_q8<WT>(p0, bq0[lane]) + dot_kq_q8<WT>(p1, bq0[lane + 32]));
        load_kq_i8<WT>(ru, lane, p0);
        load_kq_i8<WT>(ru, lane + 32, p1);
        const float au = warp_sum_32(dot_kq_q8<WT>(p0, bq0[lane]) + dot_kq_q8<WT>(p1, bq0[lane + 32]));
        if (lane == 0) {
            if (r == 0) {
                if (D.ex_hits) atomicAdd(&D.ex_hits[li], 1u);
                if (D.ex_miss && D.ex_loc && D.ex_loc[li] < 0) atomicAdd(D.ex_miss, 1);
            }
            const int j = uslot[u * TB + t0];
            hbuf[((int64_t)t0 * kTopK + j) * kFfn + r] = silu_f(ag) * au;
        }
        return;
    }
    {
        float acc[TB];
        KqPack p0, p1;
        load_kq_i8<WT>(rg, lane, p0);
        load_kq_i8<WT>(rg, lane + 32, p1);
#pragma unroll
        for (int t = 0; t < TB; ++t) {
            acc[t] = ((mask >> t) & 1u)
                         ? (dot_kq_q8<WT>(p0, bq_t[t * kNbs + lane]) +
                            dot_kq_q8<WT>(p1, bq_t[t * kNbs + lane + 32]))
                         : 0.0f;
        }
#pragma unroll
        for (int t = 0; t < TB; ++t) if ((mask >> t) & 1u) {
            const float vg = warp_sum_32(acc[t]);
            if (lane == 0) {
                const int j = uslot[u * TB + t];
                hbuf[((int64_t)t * kTopK + j) * kFfn + r] = silu_f(vg);
            }
        }
    }
    {
        float acc[TB];
        KqPack p0, p1;
        load_kq_i8<WT>(ru, lane, p0);
        load_kq_i8<WT>(ru, lane + 32, p1);
#pragma unroll
        for (int t = 0; t < TB; ++t) {
            acc[t] = ((mask >> t) & 1u)
                         ? (dot_kq_q8<WT>(p0, bq_t[t * kNbs + lane]) +
                            dot_kq_q8<WT>(p1, bq_t[t * kNbs + lane + 32]))
                         : 0.0f;
        }
        if (lane == 0 && r == 0) {
            const unsigned c = (unsigned)__popc(mask);
            if (D.ex_hits) atomicAdd(&D.ex_hits[li], c);
            if (D.ex_miss && D.ex_loc && D.ex_loc[li] < 0) atomicAdd(D.ex_miss, (int)c);
        }
#pragma unroll
        for (int t = 0; t < TB; ++t) if ((mask >> t) & 1u) {
            const float vu = warp_sum_32(acc[t]);
            if (lane == 0) {
                const int j = uslot[u * TB + t];
                hbuf[((int64_t)t * kTopK + j) * kFfn + r] *= vu;
            }
        }
    }
}

// T=2..8 Certified 2-rphw Q8_1 NT MoE Down (LDS-quantizes hbuf -> sh_hq[TB][16] <= 6 KB!)
template <typename Spec, int TB, int WT>
__global__ void __launch_bounds__(256, 4)
k_moe_down_2d_q8_s50(S50ExDesc D, const float* __restrict__ hbuf, float* __restrict__ down_part,
                     const int* __restrict__ uniq_li, const unsigned* __restrict__ umask,
                     const int* __restrict__ uslot, const int* __restrict__ ucount) {
    GX_KACQ();
    static constexpr int kEmbd = Spec::kEmbd, kFfn = Spec::kFfn, kTopK = Spec::kTopK;
    static_assert(kFfn == 512 && (kEmbd % 32) == 0 && TB <= 8, "k_moe_down_2d_q8_s50 geometry");
    const int u = (int)blockIdx.y;
    if (u >= *ucount) return;
    const unsigned mask = umask[u];
    if (mask == 0u) return;
    const int li = uniq_li[u];
    const uint8_t* ex = s50_ex_base(D, li);
    if (!ex) return;

    const int wid = (int)(threadIdx.x >> 5), lane = (int)(threadIdx.x & 31u);
    __shared__ __align__(16) gxi::BlockQ8_1 sh_hq[TB][16];
    for (int idx = wid; idx < TB * 16; idx += 8) {
        const int t = idx >> 4, b = idx & 15;
        if ((mask >> t) & 1u) {
            const int j = uslot[u * TB + t];
            gxi::ibq_make_warp(hbuf + ((int64_t)t * kTopK + j) * kFfn + (b << 5), &sh_hq[t][b], lane);
        }
    }
    __syncthreads();

    const int hw = lane >> 4, hl = lane & 15;
    const uint8_t* ex_d = ex + D.ex_gb + D.ex_ub;
    if ((mask & (mask - 1u)) == 0u) {
        const int t0 = __ffs((int)mask) - 1;
        const int j0 = uslot[u * TB + t0];
        const gxi::BlockQ8_1& bkh = sh_hq[t0][hl];
#pragma unroll
        for (int rp = 0; rp < 2; ++rp) {
            const int r = (int)blockIdx.x * 32 + rp * 16 + wid * 2 + hw;
            KqPack p; load_kq_i8<WT>(ex_d + (int64_t)r * D.ex_rbd, hl, p);
            const float a = warp_sum_16(dot_kq_q8<WT>(p, bkh));
            if (hl == 0) down_part[((size_t)t0 * kTopK + j0) * kEmbd + r] = a;
        }
        return;
    }
#pragma unroll 1
    for (int rp = 0; rp < 2; ++rp) {
        const int r = (int)blockIdx.x * 32 + rp * 16 + wid * 2 + hw;
        KqPack p; load_kq_i8<WT>(ex_d + (int64_t)r * D.ex_rbd, hl, p);
#pragma unroll
        for (int t = 0; t < TB; ++t) if ((mask >> t) & 1u) {
            const int j = uslot[u * TB + t];
            const float a = warp_sum_16(dot_kq_q8<WT>(p, sh_hq[t][hl]));
            if (hl == 0) down_part[((size_t)t * kTopK + j) * kEmbd + r] = a;
        }
    }
}

// T=9..16 Certified 4-rpw emitq8 GU (`dim3(16, maxu)`, writes BlockQ8_1 directly into `(BlockQ8_1*)S.hbuf`!)
// + ZERO-LDS, ZERO-BARRIER Down (`dim3(64, maxu)`, 755.5 GB/s in probe_s50_bw2!).
template <typename Spec, int TB, int WT>
__global__ void __launch_bounds__(256, 4)
k_moe_gu_2d_emitq8_s50(S50ExDesc D, const gxi::BlockQ8_1* __restrict__ bq_t,
                       gxi::BlockQ8_1* __restrict__ hq8,
                       const int* __restrict__ uniq_li, const unsigned* __restrict__ umask,
                       const int* __restrict__ uslot, const int* __restrict__ ucount) {
    GX_KACQ();
    static constexpr int kEmbd = Spec::kEmbd, kFfn = Spec::kFfn, kTopK = Spec::kTopK, kNbs = kEmbd >> 5;
    static_assert(kFfn == 512 && TB >= 9 && TB <= 16, "k_moe_gu_2d_emitq8_s50 geometry");
    const int u = (int)blockIdx.y;
    if (u >= *ucount) return;
    const unsigned mask = umask[u];
    if (mask == 0u) return;
    const int li = uniq_li[u];
    const uint8_t* ex = s50_ex_base(D, li);
    if (!ex) return;
    const int wid = (int)(threadIdx.x >> 5), lane = (int)(threadIdx.x & 31u);
    const int b32 = (int)blockIdx.x;  // 0..15 -> 32 rows = 1 BlockQ8_1!
    __shared__ float sh_h[TB][32];

    if ((mask & (mask - 1u)) == 0u) {
        const int t0 = __ffs((int)mask) - 1;
        const gxi::BlockQ8_1* bq0 = bq_t + t0 * kNbs;
#pragma unroll 1
        for (int dr = 0; dr < 4; ++dr) {
            const int r_loc = wid * 4 + dr, r = b32 * 32 + r_loc;
            const uint8_t* rg = ex + (int64_t)r * D.ex_rbg;
            const uint8_t* ru = ex + D.ex_gb + (int64_t)r * D.ex_rbu;
            float ag = 0.0f, au = 0.0f;
            for (int64_t sb = lane; sb < kNbs; sb += 32) { KqPack p; load_kq_i8<WT>(rg, sb, p); ag += dot_kq_q8<WT>(p, bq0[sb]); }
            ag = warp_sum_32(ag);
            for (int64_t sb = lane; sb < kNbs; sb += 32) { KqPack p; load_kq_i8<WT>(ru, sb, p); au += dot_kq_q8<WT>(p, bq0[sb]); }
            au = warp_sum_32(au);
            if (lane == 0) sh_h[t0][r_loc] = silu_f(ag) * au;
        }
        lds_barrier();
        if (wid == 0) {
            if (lane == 0 && b32 == 0) {
                if (D.ex_hits) atomicAdd(&D.ex_hits[li], 1u);
                if (D.ex_miss && D.ex_loc && D.ex_loc[li] < 0) atomicAdd(D.ex_miss, 1);
            }
            const int j0 = uslot[u * TB + t0];
            gxi::ibq_make_reg_warp(sh_h[t0][lane], hq8 + ((int64_t)t0 * kTopK + j0) * 16 + b32, lane);
        }
        return;
    }

#pragma unroll 1
    for (int dr = 0; dr < 4; ++dr) {
        const int r_loc = wid * 4 + dr, r = b32 * 32 + r_loc;
        const uint8_t* rg = ex + (int64_t)r * D.ex_rbg;
        const uint8_t* ru = ex + D.ex_gb + (int64_t)r * D.ex_rbu;
        {
            float ag[TB];
#pragma unroll
            for (int t = 0; t < TB; ++t) ag[t] = 0.0f;
            for (int64_t sb = lane; sb < kNbs; sb += 32) {
                KqPack p; load_kq_i8<WT>(rg, sb, p);
#pragma unroll
                for (int t = 0; t < TB; ++t) if ((mask >> t) & 1u) ag[t] += dot_kq_q8<WT>(p, bq_t[t * kNbs + sb]);
            }
#pragma unroll
            for (int t = 0; t < TB; ++t) if ((mask >> t) & 1u) {
                const float vg = warp_sum_32(ag[t]);
                if (lane == 0) sh_h[t][r_loc] = silu_f(vg);
            }
        }
        {
            float au[TB];
#pragma unroll
            for (int t = 0; t < TB; ++t) au[t] = 0.0f;
            for (int64_t sb = lane; sb < kNbs; sb += 32) {
                KqPack p; load_kq_i8<WT>(ru, sb, p);
#pragma unroll
                for (int t = 0; t < TB; ++t) if ((mask >> t) & 1u) au[t] += dot_kq_q8<WT>(p, bq_t[t * kNbs + sb]);
            }
#pragma unroll
            for (int t = 0; t < TB; ++t) if ((mask >> t) & 1u) {
                const float vu = warp_sum_32(au[t]);
                if (lane == 0) sh_h[t][r_loc] *= vu;
            }
        }
    }
    lds_barrier();
    if (wid == 0 && lane == 0 && b32 == 0) {
        const unsigned c = (unsigned)__popc(mask);
        if (D.ex_hits) atomicAdd(&D.ex_hits[li], c);
        if (D.ex_miss && D.ex_loc && D.ex_loc[li] < 0) atomicAdd(D.ex_miss, (int)c);
    }
    for (int t = wid; t < TB; t += 8) {
        if ((mask >> t) & 1u) {
            const int j = uslot[u * TB + t];
            gxi::ibq_make_reg_warp(sh_h[t][lane], hq8 + ((int64_t)t * kTopK + j) * 16 + b32, lane);
        }
    }
}

template <typename Spec, int TB, int WT>
__global__ void __launch_bounds__(256, 4)
k_moe_down_2d_nold_q8_s50(S50ExDesc D, const gxi::BlockQ8_1* __restrict__ hq8,
                          float* __restrict__ down_part,
                          const int* __restrict__ uniq_li, const unsigned* __restrict__ umask,
                          const int* __restrict__ uslot, const int* __restrict__ ucount) {
    GX_KACQ();
    static constexpr int kEmbd = Spec::kEmbd, kFfn = Spec::kFfn, kTopK = Spec::kTopK;
    static_assert(kFfn == 512 && (kEmbd % 32) == 0 && TB >= 9 && TB <= 16, "k_moe_down_2d_nold_q8_s50");
    const int u = (int)blockIdx.y;
    if (u >= *ucount) return;
    const unsigned mask = umask[u];
    if (mask == 0u) return;
    const int li = uniq_li[u];
    const uint8_t* ex = s50_ex_base(D, li);
    if (!ex) return;
    const int wid = (int)(threadIdx.x >> 5), lane = (int)(threadIdx.x & 31u);
    const int hw = lane >> 4, hl = lane & 15;
    const uint8_t* ex_d = ex + D.ex_gb + D.ex_ub;

    if ((mask & (mask - 1u)) == 0u) {
        const int t0 = __ffs((int)mask) - 1;
        const int j0 = uslot[u * TB + t0];
        const gxi::BlockQ8_1 bkh = hq8[((int64_t)t0 * kTopK + j0) * 16 + hl];
#pragma unroll
        for (int rp = 0; rp < 2; ++rp) {
            const int r = (int)blockIdx.x * 32 + rp * 16 + wid * 2 + hw;
            KqPack p; load_kq_i8<WT>(ex_d + (int64_t)r * D.ex_rbd, hl, p);
            const float a = warp_sum_16(dot_kq_q8<WT>(p, bkh));
            if (hl == 0) down_part[((size_t)t0 * kTopK + j0) * kEmbd + r] = a;
        }
        return;
    }
#pragma unroll 1
    for (int rp = 0; rp < 2; ++rp) {
        const int r = (int)blockIdx.x * 32 + rp * 16 + wid * 2 + hw;
        KqPack p; load_kq_i8<WT>(ex_d + (int64_t)r * D.ex_rbd, hl, p);
#pragma unroll
        for (int t = 0; t < TB; ++t) if ((mask >> t) & 1u) {
            const int j = uslot[u * TB + t];
            const float a = warp_sum_16(dot_kq_q8<WT>(p, hq8[((int64_t)t * kTopK + j) * 16 + hl]));
            if (hl == 0) down_part[((size_t)t * kTopK + j) * kEmbd + r] = a;
        }
    }
}

// Pass 3 rev4 DEFAULT 2D MoE GU (`TB = 2..16`, ZERO LDS, hoisted p0/p1 on TB<=8, 2-pass single-KqPack
// on TB>=9 for <=96 VGPR / 3 WGs/CU, `na == 1` fast path, 0-ULP `dot_kq_f32<WT>` bit-exact to T=1!).
template <typename Spec, int TB, int WT>
__global__ void __launch_bounds__(256, (TB <= 8) ? 4 : 3)
k_moe_gu_2d_fp32_s50(S50ExDesc D, const float* __restrict__ mixed, float* __restrict__ hbuf,
                     const int* __restrict__ uniq_li, const unsigned* __restrict__ umask,
                     const int* __restrict__ uslot, const int* __restrict__ ucount) {
    GX_KACQ();
    static constexpr int kEmbd = Spec::kEmbd, kFfn = Spec::kFfn, kTopK = Spec::kTopK, kNbs = kEmbd >> 5;
    static_assert(kNbs == 64, "k_moe_gu_2d_fp32_s50 expects kEmbd=2048");
    const int u = (int)blockIdx.y; if (u >= *ucount) return;
    const unsigned mask = umask[u]; if (mask == 0u) return;
    const int li = uniq_li[u]; const uint8_t* ex = s50_ex_base(D, li); if (!ex) return;
    const int wid = (int)(threadIdx.x >> 5), lane = (int)(threadIdx.x & 31u), r = (int)blockIdx.x * 8 + wid;
    if (r >= kFfn) return;
    const uint8_t* rg = ex + (int64_t)r * D.ex_rbg;
    const uint8_t* ru = ex + D.ex_gb + (int64_t)r * D.ex_rbu;
    const int64_t xo0 = (int64_t)lane << 5;
    const int64_t xo1 = ((int64_t)lane + 32) << 5;

    if ((mask & (mask - 1u)) == 0u) {
        const int t0 = __ffs((int)mask) - 1;
        const float* xt = mixed + (int64_t)t0 * kEmbd;
        KqPack p0, p1;
        load_kq_i8<WT>(rg, lane, p0);
        load_kq_i8<WT>(rg, lane + 32, p1);
        const float ag = warp_sum_32(dot_kq_f32<WT>(p0, xt + xo0) + dot_kq_f32<WT>(p1, xt + xo1));
        load_kq_i8<WT>(ru, lane, p0);
        load_kq_i8<WT>(ru, lane + 32, p1);
        const float au = warp_sum_32(dot_kq_f32<WT>(p0, xt + xo0) + dot_kq_f32<WT>(p1, xt + xo1));
        if (lane == 0) {
            if (r == 0) {
                if (D.ex_hits) atomicAdd(&D.ex_hits[li], 1u);
                if (D.ex_miss && D.ex_loc && D.ex_loc[li] < 0) atomicAdd(D.ex_miss, 1);
            }
            const int j = uslot[u * TB + t0];
            hbuf[((int64_t)t0 * kTopK + j) * kFfn + r] = silu_f(ag) * au;
        }
        return;
    }
    if constexpr (TB <= 8) {
        {
            float acc[TB];
            KqPack p0, p1;
            load_kq_i8<WT>(rg, lane, p0);
            load_kq_i8<WT>(rg, lane + 32, p1);
#pragma unroll
            for (int t = 0; t < TB; ++t) {
                if ((mask >> t) & 1u) {
                    const float* xt = mixed + (int64_t)t * kEmbd;
                    acc[t] = dot_kq_f32<WT>(p0, xt + xo0) + dot_kq_f32<WT>(p1, xt + xo1);
                } else {
                    acc[t] = 0.0f;
                }
            }
#pragma unroll
            for (int t = 0; t < TB; ++t) if ((mask >> t) & 1u) {
                const float vg = warp_sum_32(acc[t]);
                if (lane == 0) hbuf[((int64_t)t * kTopK + uslot[u * TB + t]) * kFfn + r] = silu_f(vg);
            }
        }
        {
            float acc[TB];
            KqPack p0, p1;
            load_kq_i8<WT>(ru, lane, p0);
            load_kq_i8<WT>(ru, lane + 32, p1);
#pragma unroll
            for (int t = 0; t < TB; ++t) {
                if ((mask >> t) & 1u) {
                    const float* xt = mixed + (int64_t)t * kEmbd;
                    acc[t] = dot_kq_f32<WT>(p0, xt + xo0) + dot_kq_f32<WT>(p1, xt + xo1);
                } else {
                    acc[t] = 0.0f;
                }
            }
            if (lane == 0 && r == 0) {
                const unsigned c = (unsigned)__popc(mask);
                if (D.ex_hits) atomicAdd(&D.ex_hits[li], c);
                if (D.ex_miss && D.ex_loc && D.ex_loc[li] < 0) atomicAdd(D.ex_miss, (int)c);
            }
#pragma unroll
            for (int t = 0; t < TB; ++t) if ((mask >> t) & 1u) {
                const float vu = warp_sum_32(acc[t]);
                if (lane == 0) hbuf[((int64_t)t * kTopK + uslot[u * TB + t]) * kFfn + r] *= vu;
            }
        }
    } else {
        {
            float acc[TB];
#pragma unroll
            for (int t = 0; t < TB; ++t) acc[t] = 0.0f;
#pragma unroll 1
            for (int rd = 0; rd < 2; ++rd) {
                KqPack p;
                load_kq_i8<WT>(rg, lane + rd * 32, p);
                const int64_t xoff = ((int64_t)lane + rd * 32) << 5;
#pragma unroll
                for (int t = 0; t < TB; ++t) if ((mask >> t) & 1u) {
                    const float d = dot_kq_f32<WT>(p, mixed + (int64_t)t * kEmbd + xoff);
                    acc[t] = (rd == 0) ? d : (acc[t] + d);
                }
            }
#pragma unroll
            for (int t = 0; t < TB; ++t) if ((mask >> t) & 1u) {
                const float vg = warp_sum_32(acc[t]);
                if (lane == 0) hbuf[((int64_t)t * kTopK + uslot[u * TB + t]) * kFfn + r] = silu_f(vg);
            }
        }
        {
            float acc[TB];
#pragma unroll
            for (int t = 0; t < TB; ++t) acc[t] = 0.0f;
#pragma unroll 1
            for (int rd = 0; rd < 2; ++rd) {
                KqPack p;
                load_kq_i8<WT>(ru, lane + rd * 32, p);
                const int64_t xoff = ((int64_t)lane + rd * 32) << 5;
#pragma unroll
                for (int t = 0; t < TB; ++t) if ((mask >> t) & 1u) {
                    const float d = dot_kq_f32<WT>(p, mixed + (int64_t)t * kEmbd + xoff);
                    acc[t] = (rd == 0) ? d : (acc[t] + d);
                }
            }
            if (lane == 0 && r == 0) {
                const unsigned c = (unsigned)__popc(mask);
                if (D.ex_hits) atomicAdd(&D.ex_hits[li], c);
                if (D.ex_miss && D.ex_loc && D.ex_loc[li] < 0) atomicAdd(D.ex_miss, (int)c);
            }
#pragma unroll
            for (int t = 0; t < TB; ++t) if ((mask >> t) & 1u) {
                const float vu = warp_sum_32(acc[t]);
                if (lane == 0) hbuf[((int64_t)t * kTopK + uslot[u * TB + t]) * kFfn + r] *= vu;
            }
        }
    }
}

// Pass 3 rev3 DEFAULT 2D MoE Down (`TB = 2..16`, ZERO LDS, ZERO barriers, 2-rphw `dim3(64, maxu)`,
// `na == 1` fast path, streaming `dot_kq_f32<WT>` -> ~34 VGPRs, 0 spills, 0-ULP to T=1, 0 hbuf KLD!).
template <typename Spec, int TB, int WT>
__global__ void __launch_bounds__(256, 4)
k_moe_down_2d_fp32_s50(S50ExDesc D, const float* __restrict__ hbuf, float* __restrict__ down_part,
                       const int* __restrict__ uniq_li, const unsigned* __restrict__ umask,
                       const int* __restrict__ uslot, const int* __restrict__ ucount) {
    GX_KACQ();
    static constexpr int kEmbd = Spec::kEmbd, kFfn = Spec::kFfn, kTopK = Spec::kTopK;
    static_assert(kFfn == 512 && (kEmbd % 32) == 0, "k_moe_down_2d_fp32_s50 geometry");
    const int u = (int)blockIdx.y; if (u >= *ucount) return;
    const unsigned mask = umask[u]; if (mask == 0u) return;
    const int li = uniq_li[u]; const uint8_t* ex = s50_ex_base(D, li); if (!ex) return;
    const int wid = (int)(threadIdx.x >> 5), lane = (int)(threadIdx.x & 31u), hw = lane >> 4, hl = lane & 15;
    const uint8_t* ex_d = ex + D.ex_gb + D.ex_ub;
    const int64_t xoff = (int64_t)hl << 5;

    if ((mask & (mask - 1u)) == 0u) {
        const int t0 = __ffs((int)mask) - 1;
        const int j0 = uslot[u * TB + t0];
        const float* xp0 = hbuf + ((int64_t)t0 * kTopK + j0) * kFfn + xoff;
#pragma unroll
        for (int rp = 0; rp < 2; ++rp) {
            const int r = (int)blockIdx.x * 32 + rp * 16 + wid * 2 + hw;
            KqPack p; load_kq_i8<WT>(ex_d + (int64_t)r * D.ex_rbd, hl, p);
            const float a = warp_sum_16(dot_kq_f32<WT>(p, xp0));
            if (hl == 0) down_part[((size_t)t0 * kTopK + j0) * kEmbd + r] = a;
        }
        return;
    }
#pragma unroll 1
    for (int rp = 0; rp < 2; ++rp) {
        const int r = (int)blockIdx.x * 32 + rp * 16 + wid * 2 + hw;
        KqPack p; load_kq_i8<WT>(ex_d + (int64_t)r * D.ex_rbd, hl, p);
#pragma unroll
        for (int t = 0; t < TB; ++t) if ((mask >> t) & 1u) {
            const int j = uslot[u * TB + t];
            const float a = warp_sum_16(dot_kq_f32<WT>(p, hbuf + ((int64_t)t * kTopK + j) * kFfn + xoff));
            if (hl == 0) down_part[((size_t)t * kTopK + j) * kEmbd + r] = a;
        }
    }
}


// ============================================================================
// §50.2 Rev4 Pillar 4: Persistent 1-Launch 0-ULP FP32 Routed MoE (`k_moe_pers_fp32_s50`)
//   - Fuses `k_moe_gu_2d_fp32_s50` + `k_moe_down_2d_fp32_s50` into ONE persistent claim-ticket launch:
//     eliminates 40 kernel launches/win, 40 GU->Down tail-drain bubbles, and all wasted empty `u >= ucount`
//     grid blocks, while prefetching Down `rp=0` weights during the `grp[u]` wait!
//   - Deadlock-free claim-ticket order (GUARDRAILS §1.3): GU tickets `0..G*64-1` precede Down tickets
//     `G*64..G*128-1`; whole-wave-0 uniform atomics; relaxed spin + `s_sleep(1)` + post-wait acquire
//     (GUARDRAILS §1.4); handles `ex == nullptr` cold CPU-MoE experts without deadlock!
//   - 100% 0-ULP bit-exact `dot_kq_f32` math identical to 2-launch FP32 GU + Down.
// ============================================================================
struct alignas(64) S50MoeCtr {
    unsigned ticket;
    unsigned done;
    unsigned pad[14];
    unsigned grp[256];
};
static __device__ S50MoeCtr g_s50_moe_ctr;

template <typename Spec>
static inline bool s50_moe_pers_on() {
    static const bool on = []() {
        if constexpr (!Spec::kUseS50Fast35BPath) return false;
        const char* e = std::getenv("GX_S50_MOE_PERS");
        return (e == nullptr) || (e[0] != '0');
    }();
    return on;
}

static inline int s50_moe_pers_blocks(int tb) {
    static const int env_b = []() {
        const char* e = std::getenv("GX_S50_MOE_PERS_BLK");
        return (e && *e) ? std::atoi(e) : 0;
    }();
    if (env_b > 0) return env_b;
    (void)tb;
    return gx::rdna3_cu_count() * 2;   // 2 WGs/CU (192 on 96-CU gfx1100, <=112 VGPR -> 0 queue stall!)
}

template <typename Spec, int TB, int WT_G, int WT_D>
__global__ void __launch_bounds__(256, 2)
k_moe_pers_fp32_s50(S50ExDesc D, const float* __restrict__ mixed, float* __restrict__ hbuf,
                    float* __restrict__ down_part, const int* __restrict__ uniq_li,
                    const unsigned* __restrict__ umask, const int* __restrict__ uslot,
                    const int* __restrict__ ucount, int v03_nt = 0) {
    GX_KACQ();
    static constexpr int kEmbd = Spec::kEmbd, kFfn = Spec::kFfn, kTopK = Spec::kTopK;
    static constexpr int kNgu = kFfn / 8;     // 64
    static constexpr int kNd  = kEmbd / 32;   // 64
    static_assert(kEmbd == 2048 && kFfn == 512 && kNgu == 64 && kNd == 64,
                  "k_moe_pers_fp32_s50 geometry");
    static_assert(Spec::kLocExp <= 256 && Spec::kTopK * 16 <= 256,
                  "S50MoeCtr::grp overflow");

    const int G = *ucount;
    if (G <= 0) return;

    const int tot_gu = G * kNgu;
    const int tot    = tot_gu + G * kNd;
    const int tid    = (int)threadIdx.x;
    const int wid    = tid >> 5;
    const int lane   = tid & 31;
    const int hw     = lane >> 4;
    const int hl     = lane & 15;
    const bool w0    = (tid < 32);

    const int64_t xo0  = (int64_t)lane << 5;
    const int64_t xo1  = ((int64_t)lane + 32) << 5;
    const int64_t xoff = (int64_t)hl << 5;

    __shared__ int s_t;
    unsigned nxt = 0u;
    if (w0) nxt = atomicAdd(&g_s50_moe_ctr.ticket, 1u);

    for (;;) {
        __syncthreads();
        if (w0) {
            const int cur = (int)(__builtin_amdgcn_readfirstlane(nxt) >> 5);
            s_t = cur;
            if (cur < tot) nxt = atomicAdd(&g_s50_moe_ctr.ticket, 1u);
        }
        __syncthreads();
        const int tk = s_t;
        if (tk >= tot) break;

        if (tk < tot_gu) {
            const int u  = tk >> 6;
            const int bx = tk & 63;
            const unsigned mask = umask[u];
            const int li = uniq_li[u];
            const uint8_t* ex = (mask != 0u) ? s50_ex_base(D, li) : nullptr;
            if (ex != nullptr) {
                const int r = bx * 8 + wid;
                const uint8_t* rg = ex + (int64_t)r * D.ex_rbg;
                const uint8_t* ru = ex + D.ex_gb + (int64_t)r * D.ex_rbu;
                if ((mask & (mask - 1u)) == 0u) {
                    const int t0 = __ffs((int)mask) - 1;
                    const float* xt = mixed + (int64_t)t0 * kEmbd;
                    KqPack p0, p1;
                    load_kq_i8<WT_G>(rg, lane, p0);
                    load_kq_i8<WT_G>(rg, lane + 32, p1);
                    const float ag = warp_sum_32(dot_kq_f32<WT_G>(p0, xt + xo0) + dot_kq_f32<WT_G>(p1, xt + xo1));
                    load_kq_i8<WT_G>(ru, lane, p0);
                    load_kq_i8<WT_G>(ru, lane + 32, p1);
                    const float au = warp_sum_32(dot_kq_f32<WT_G>(p0, xt + xo0) + dot_kq_f32<WT_G>(p1, xt + xo1));
                    if (lane == 0) {
                        if (r == 0) {
                            if (D.ex_hits) atomicAdd(&D.ex_hits[li], 1u);
                            if (D.ex_miss && D.ex_loc && D.ex_loc[li] < 0) atomicAdd(D.ex_miss, 1);
                        }
                        const int j = uslot[u * TB + t0];
                        hbuf[((int64_t)t0 * kTopK + j) * kFfn + r] = silu_f(ag) * au;
                    }
                } else {
                    if constexpr (TB <= 8) {
                        float vg_r[TB];
#pragma unroll
                        for (int t = 0; t < TB; ++t) vg_r[t] = 0.0f;
                        {
                            float acc[TB];
#pragma unroll
                            for (int t = 0; t < TB; ++t) acc[t] = 0.0f;
#pragma unroll 1
                            for (int rd = 0; rd < 2; ++rd) {
                                KqPack p;
                                load_kq_i8<WT_G>(rg, lane + rd * 32, p);
                                const int64_t xoff_g = ((int64_t)lane + rd * 32) << 5;
#pragma unroll
                                for (int t = 0; t < TB; ++t) if ((mask >> t) & 1u) {
                                    const float d = dot_kq_f32<WT_G>(p, mixed + (int64_t)t * kEmbd + xoff_g);
                                    acc[t] = (rd == 0) ? d : (acc[t] + d);
                                }
                            }
#pragma unroll
                            for (int t = 0; t < TB; ++t) if ((mask >> t) & 1u) {
                                vg_r[t] = silu_f(warp_sum_32(acc[t]));
                            }
                        }
                        {
                            float acc[TB];
#pragma unroll
                            for (int t = 0; t < TB; ++t) acc[t] = 0.0f;
#pragma unroll 1
                            for (int rd = 0; rd < 2; ++rd) {
                                KqPack p;
                                load_kq_i8<WT_G>(ru, lane + rd * 32, p);
                                const int64_t xoff_g = ((int64_t)lane + rd * 32) << 5;
#pragma unroll
                                for (int t = 0; t < TB; ++t) if ((mask >> t) & 1u) {
                                    const float d = dot_kq_f32<WT_G>(p, mixed + (int64_t)t * kEmbd + xoff_g);
                                    acc[t] = (rd == 0) ? d : (acc[t] + d);
                                }
                            }
                            if (lane == 0 && r == 0) {
                                const unsigned c = (unsigned)__popc(mask);
                                if (D.ex_hits) atomicAdd(&D.ex_hits[li], c);
                                if (D.ex_miss && D.ex_loc && D.ex_loc[li] < 0) atomicAdd(D.ex_miss, (int)c);
                            }
#pragma unroll
                            for (int t = 0; t < TB; ++t) if ((mask >> t) & 1u) {
                                const float vu = warp_sum_32(acc[t]);
                                if (lane == 0) hbuf[((int64_t)t * kTopK + uslot[u * TB + t]) * kFfn + r] = vg_r[t] * vu;
                            }
                        }
                    } else {
                        {
                            float acc[TB];
#pragma unroll
                            for (int t = 0; t < TB; ++t) acc[t] = 0.0f;
#pragma unroll 1
                            for (int rd = 0; rd < 2; ++rd) {
                                KqPack p;
                                load_kq_i8<WT_G>(rg, lane + rd * 32, p);
                                const int64_t xoff_g = ((int64_t)lane + rd * 32) << 5;
#pragma unroll
                                for (int t = 0; t < TB; ++t) if ((mask >> t) & 1u) {
                                    const float d = dot_kq_f32<WT_G>(p, mixed + (int64_t)t * kEmbd + xoff_g);
                                    acc[t] = (rd == 0) ? d : (acc[t] + d);
                                }
                            }
#pragma unroll
                            for (int t = 0; t < TB; ++t) if ((mask >> t) & 1u) {
                                const float vg = warp_sum_32(acc[t]);
                                if (lane == 0) hbuf[((int64_t)t * kTopK + uslot[u * TB + t]) * kFfn + r] = silu_f(vg);
                            }
                        }
                        {
                            float acc[TB];
#pragma unroll
                            for (int t = 0; t < TB; ++t) acc[t] = 0.0f;
#pragma unroll 1
                            for (int rd = 0; rd < 2; ++rd) {
                                KqPack p;
                                load_kq_i8<WT_G>(ru, lane + rd * 32, p);
                                const int64_t xoff_g = ((int64_t)lane + rd * 32) << 5;
#pragma unroll
                                for (int t = 0; t < TB; ++t) if ((mask >> t) & 1u) {
                                    const float d = dot_kq_f32<WT_G>(p, mixed + (int64_t)t * kEmbd + xoff_g);
                                    acc[t] = (rd == 0) ? d : (acc[t] + d);
                                }
                            }
                            if (lane == 0 && r == 0) {
                                const unsigned c = (unsigned)__popc(mask);
                                if (D.ex_hits) atomicAdd(&D.ex_hits[li], c);
                                if (D.ex_miss && D.ex_loc && D.ex_loc[li] < 0) atomicAdd(D.ex_miss, (int)c);
                            }
#pragma unroll
                            for (int t = 0; t < TB; ++t) if ((mask >> t) & 1u) {
                                const float vu = warp_sum_32(acc[t]);
                                if (lane == 0) hbuf[((int64_t)t * kTopK + uslot[u * TB + t]) * kFfn + r] *= vu;
                            }
                        }
                    }
                }
            }
            // Always release & count GU completion even if ex == nullptr (TP=1 cold CPU expert safety!).
            __scoped_atomic_thread_fence(__ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
            __syncthreads();
            if (w0) atomicAdd(&g_s50_moe_ctr.grp[u], 1u);
        } else {
            const int d  = tk - tot_gu;
            const int u  = d >> 6;
            const int bx = d & 63;
            const unsigned mask = umask[u];
            const int li = uniq_li[u];
            const uint8_t* ex = (mask != 0u) ? s50_ex_base(D, li) : nullptr;
            if (ex != nullptr) {
                const uint8_t* ex_d = ex + D.ex_gb + D.ex_ub;
                const int r0 = bx * 32 + wid * 2 + hw;
                // Prefetch rp=0 Down weights while waiting for expert u's 64 GU tiles!
                KqPack p0;
                load_kq_i8<WT_D>(ex_d + (int64_t)r0 * D.ex_rbd, hl, p0);
                if (w0) {
                    while (__builtin_amdgcn_readfirstlane(
                               __hip_atomic_load(&g_s50_moe_ctr.grp[u], __ATOMIC_RELAXED,
                                                 __HIP_MEMORY_SCOPE_AGENT)) < (unsigned)(kNgu << 5)) {
                        asm volatile("s_sleep 1" ::: "memory");
                    }
                }
                __syncthreads();
                __scoped_atomic_thread_fence(__ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT);

                if ((mask & (mask - 1u)) == 0u) {
                    const int t0 = __ffs((int)mask) - 1;
                    const int j0 = uslot[u * TB + t0];
                    const float* xp0 = hbuf + ((int64_t)t0 * kTopK + j0) * kFfn + xoff;
                    {
                        const float a = warp_sum_16(dot_kq_f32<WT_D>(p0, xp0));
                        if (hl == 0) down_part[((size_t)t0 * kTopK + j0) * kEmbd + r0] = a;
                    }
                    {
                        const int r1 = r0 + 16;
                        KqPack p1;
                        load_kq_i8<WT_D>(ex_d + (int64_t)r1 * D.ex_rbd, hl, p1);
                        const float a = warp_sum_16(dot_kq_f32<WT_D>(p1, xp0));
                        if (hl == 0) down_part[((size_t)t0 * kTopK + j0) * kEmbd + r1] = a;
                    }
                } else {
                    {
#pragma unroll
                        for (int t = 0; t < TB; ++t) if ((mask >> t) & 1u) {
                            const int j = uslot[u * TB + t];
                            const float a = warp_sum_16(dot_kq_f32<WT_D>(p0, hbuf + ((int64_t)t * kTopK + j) * kFfn + xoff));
                            if (hl == 0) down_part[((size_t)t * kTopK + j) * kEmbd + r0] = a;
                        }
                    }
                    {
                        const int r1 = r0 + 16;
                        KqPack p1;
                        load_kq_i8<WT_D>(ex_d + (int64_t)r1 * D.ex_rbd, hl, p1);
#pragma unroll
                        for (int t = 0; t < TB; ++t) if ((mask >> t) & 1u) {
                            const int j = uslot[u * TB + t];
                            const float a = warp_sum_16(dot_kq_f32<WT_D>(p1, hbuf + ((int64_t)t * kTopK + j) * kFfn + xoff));
                            if (hl == 0) down_part[((size_t)t * kTopK + j) * kEmbd + r1] = a;
                        }
                    }
                }
            }
        }
    }

    __syncthreads();
    if (w0) {
        __scoped_atomic_thread_fence(__ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
        if ((__builtin_amdgcn_readfirstlane(atomicAdd(&g_s50_moe_ctr.done, 1u)) >> 5) ==
            (unsigned)(gridDim.x - 1)) {
            for (int g = tid; g < G; g += 32) {
                __hip_atomic_store(&g_s50_moe_ctr.grp[g], 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            }
            __scoped_atomic_thread_fence(__ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
            if (tid == 0) {
                __hip_atomic_store(&g_s50_moe_ctr.ticket, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                __hip_atomic_store(&g_s50_moe_ctr.done, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            }
        }
    }
}

template <typename Spec, int TB>
static inline bool launch_moe_pers_pair_s50(int gt, int dt, const S50ExDesc& D,
                                            const float* mixed, float* hbuf, float* down_part,
                                            const int* uniq_li, const unsigned* umask,
                                            const int* uslot, const int* ucount, hipStream_t s) {
    if constexpr (TB >= 2 && TB <= 16) {
        const int nb = s50_moe_pers_blocks(TB);
#define GX_S50_PERS_CALL(WG, WD)                                                                           \
    k_moe_pers_fp32_s50<Spec, TB, (int)gx::WG, (int)gx::WD><<<nb, 256, 0, s>>>(                            \
        D, mixed, hbuf, down_part, uniq_li, umask, uslot, ucount);                                         \
    return true
        if (gt == (int)gx::kT_Q4_K) {
            if (dt == (int)gx::kT_Q4_K) { GX_S50_PERS_CALL(kT_Q4_K, kT_Q4_K); }
            if (dt == (int)gx::kT_Q5_K) { GX_S50_PERS_CALL(kT_Q4_K, kT_Q5_K); }
            if (dt == (int)gx::kT_Q6_K) { GX_S50_PERS_CALL(kT_Q4_K, kT_Q6_K); }
        } else if (gt == (int)gx::kT_Q5_K) {
            if (dt == (int)gx::kT_Q5_K) { GX_S50_PERS_CALL(kT_Q5_K, kT_Q5_K); }
            if (dt == (int)gx::kT_Q6_K) { GX_S50_PERS_CALL(kT_Q5_K, kT_Q6_K); }
        } else if (gt == (int)gx::kT_Q6_K) {
            if (dt == (int)gx::kT_Q6_K) { GX_S50_PERS_CALL(kT_Q6_K, kT_Q6_K); }
            if (dt == (int)gx::kT_Q8_0) { GX_S50_PERS_CALL(kT_Q6_K, kT_Q8_0); }
        } else if (gt == (int)gx::kT_Q8_0 && dt == (int)gx::kT_Q8_0) {
            GX_S50_PERS_CALL(kT_Q8_0, kT_Q8_0);
        }
#undef GX_S50_PERS_CALL
    }
    (void)gt; (void)dt; (void)D; (void)mixed; (void)hbuf; (void)down_part;
    (void)uniq_li; (void)umask; (void)uslot; (void)ucount; (void)s;
    return false;
}

template <typename Spec>
static inline bool moe_2d_s50_ok(int gt, int ut, int dt) {
    if constexpr (Spec::kFfn != 512 || Spec::kEmbd != 2048) return false;
    if (!(s50_mask<Spec>() & 16) || gt != ut) return false;
    const auto ok = [](int t) {
        return t == (int)gx::kT_Q4_K || t == (int)gx::kT_Q5_K ||
               t == (int)gx::kT_Q6_K || t == (int)gx::kT_Q8_0;
    };
    return ok(gt) && ok(dt);
}

template <typename Spec, int TB>
static inline bool launch_moe_2d_s50(const LayerAddr& A, const float* mixed,
                                     const gxi::BlockQ8_1* mixed_q8, float* hbuf,
                                     float* down_part, const int* uniq_li, const unsigned* umask,
                                     const int* uslot, const int* ucount, hipStream_t s,
                                     const void* const* ex_ovf_ptr = nullptr) {
    if constexpr (Spec::kFfn == 512 && Spec::kEmbd == 2048) {
        if (!A.ex_gb || !down_part || !moe_2d_s50_ok<Spec>((int)A.ex_gt, (int)A.ex_ut, (int)A.ex_dt))
            return false;
        S50ExDesc D{};
        D.ex_vram = A.ex_vram; D.ex_ovf = A.ex_ovf; D.ex_ovf_ptr = ex_ovf_ptr; D.ex_host = A.ex_host;
        D.ex_loc = A.ex_loc; D.ex_hits = A.ex_hits; D.ex_miss = A.ex_miss;
        D.ex_stride = A.ex_gb + A.ex_ub + A.ex_db;
        D.ex_gb = A.ex_gb; D.ex_ub = A.ex_ub;
        D.ex_rbg = A.ex_rbg; D.ex_rbu = A.ex_rbu; D.ex_rbd = A.ex_rbd;

        const bool use_q8_gu = s50_q8moe_on<Spec>() && (mixed_q8 != nullptr);
        const bool use_q8_dn = use_q8_gu && s50_q8down_on<Spec>();

        if (use_q8_dn) {
            if constexpr (TB <= 8) {
                const dim3 g_gu(Spec::kFfn / 8, TB * Spec::kTopK);
                const dim3 g_dn(Spec::kEmbd / 32, TB * Spec::kTopK);
                switch ((int)A.ex_gt) {
                    case (int)gx::kT_Q4_K: k_moe_gu_2d_q8_s50<Spec, TB, (int)gx::kT_Q4_K><<<g_gu, 256, 0, s>>>(D, mixed_q8, hbuf, uniq_li, umask, uslot, ucount); break;
                    case (int)gx::kT_Q5_K: k_moe_gu_2d_q8_s50<Spec, TB, (int)gx::kT_Q5_K><<<g_gu, 256, 0, s>>>(D, mixed_q8, hbuf, uniq_li, umask, uslot, ucount); break;
                    case (int)gx::kT_Q6_K: k_moe_gu_2d_q8_s50<Spec, TB, (int)gx::kT_Q6_K><<<g_gu, 256, 0, s>>>(D, mixed_q8, hbuf, uniq_li, umask, uslot, ucount); break;
                    case (int)gx::kT_Q8_0: k_moe_gu_2d_q8_s50<Spec, TB, (int)gx::kT_Q8_0><<<g_gu, 256, 0, s>>>(D, mixed_q8, hbuf, uniq_li, umask, uslot, ucount); break;
                    default: return false;
                }
                switch ((int)A.ex_dt) {
                    case (int)gx::kT_Q4_K: k_moe_down_2d_q8_s50<Spec, TB, (int)gx::kT_Q4_K><<<g_dn, 256, 0, s>>>(D, hbuf, down_part, uniq_li, umask, uslot, ucount); break;
                    case (int)gx::kT_Q5_K: k_moe_down_2d_q8_s50<Spec, TB, (int)gx::kT_Q5_K><<<g_dn, 256, 0, s>>>(D, hbuf, down_part, uniq_li, umask, uslot, ucount); break;
                    case (int)gx::kT_Q6_K: k_moe_down_2d_q8_s50<Spec, TB, (int)gx::kT_Q6_K><<<g_dn, 256, 0, s>>>(D, hbuf, down_part, uniq_li, umask, uslot, ucount); break;
                    case (int)gx::kT_Q8_0: k_moe_down_2d_q8_s50<Spec, TB, (int)gx::kT_Q8_0><<<g_dn, 256, 0, s>>>(D, hbuf, down_part, uniq_li, umask, uslot, ucount); break;
                    default: return false;
                }
            } else {
                gxi::BlockQ8_1* hq8 = (gxi::BlockQ8_1*)hbuf;
                const dim3 g_gu(Spec::kFfn / 32, TB * Spec::kTopK);
                const dim3 g_dn(Spec::kEmbd / 32, TB * Spec::kTopK);
                switch ((int)A.ex_gt) {
                    case (int)gx::kT_Q4_K: k_moe_gu_2d_emitq8_s50<Spec, TB, (int)gx::kT_Q4_K><<<g_gu, 256, 0, s>>>(D, mixed_q8, hq8, uniq_li, umask, uslot, ucount); break;
                    case (int)gx::kT_Q5_K: k_moe_gu_2d_emitq8_s50<Spec, TB, (int)gx::kT_Q5_K><<<g_gu, 256, 0, s>>>(D, mixed_q8, hq8, uniq_li, umask, uslot, ucount); break;
                    case (int)gx::kT_Q6_K: k_moe_gu_2d_emitq8_s50<Spec, TB, (int)gx::kT_Q6_K><<<g_gu, 256, 0, s>>>(D, mixed_q8, hq8, uniq_li, umask, uslot, ucount); break;
                    case (int)gx::kT_Q8_0: k_moe_gu_2d_emitq8_s50<Spec, TB, (int)gx::kT_Q8_0><<<g_gu, 256, 0, s>>>(D, mixed_q8, hq8, uniq_li, umask, uslot, ucount); break;
                    default: return false;
                }
                switch ((int)A.ex_dt) {
                    case (int)gx::kT_Q4_K: k_moe_down_2d_nold_q8_s50<Spec, TB, (int)gx::kT_Q4_K><<<g_dn, 256, 0, s>>>(D, hq8, down_part, uniq_li, umask, uslot, ucount); break;
                    case (int)gx::kT_Q5_K: k_moe_down_2d_nold_q8_s50<Spec, TB, (int)gx::kT_Q5_K><<<g_dn, 256, 0, s>>>(D, hq8, down_part, uniq_li, umask, uslot, ucount); break;
                    case (int)gx::kT_Q6_K: k_moe_down_2d_nold_q8_s50<Spec, TB, (int)gx::kT_Q6_K><<<g_dn, 256, 0, s>>>(D, hq8, down_part, uniq_li, umask, uslot, ucount); break;
                    case (int)gx::kT_Q8_0: k_moe_down_2d_nold_q8_s50<Spec, TB, (int)gx::kT_Q8_0><<<g_dn, 256, 0, s>>>(D, hq8, down_part, uniq_li, umask, uslot, ucount); break;
                    default: return false;
                }
            }
            return true;
        }

        // Pass 3 rev4b default (GX_S50_Q8MOE=4: 0-ULP FP32 GU+Down, Q8_1 lm_head) & §50.2 Rev4 persistent MoE:
        if (!use_q8_gu && s50_moe_pers_on<Spec>() &&
            launch_moe_pers_pair_s50<Spec, TB>((int)A.ex_gt, (int)A.ex_dt, D, mixed, hbuf, down_part,
                                               uniq_li, umask, uslot, ucount, s)) {
            return true;
        }
        const dim3 g_gu(Spec::kFfn / 8, TB * Spec::kTopK);
        const dim3 g_dn(Spec::kEmbd / 32, TB * Spec::kTopK);
        if (use_q8_gu) {
            switch ((int)A.ex_gt) {
                case (int)gx::kT_Q4_K: k_moe_gu_2d_q8_s50<Spec, TB, (int)gx::kT_Q4_K><<<g_gu, 256, 0, s>>>(D, mixed_q8, hbuf, uniq_li, umask, uslot, ucount); break;
                case (int)gx::kT_Q5_K: k_moe_gu_2d_q8_s50<Spec, TB, (int)gx::kT_Q5_K><<<g_gu, 256, 0, s>>>(D, mixed_q8, hbuf, uniq_li, umask, uslot, ucount); break;
                case (int)gx::kT_Q6_K: k_moe_gu_2d_q8_s50<Spec, TB, (int)gx::kT_Q6_K><<<g_gu, 256, 0, s>>>(D, mixed_q8, hbuf, uniq_li, umask, uslot, ucount); break;
                case (int)gx::kT_Q8_0: k_moe_gu_2d_q8_s50<Spec, TB, (int)gx::kT_Q8_0><<<g_gu, 256, 0, s>>>(D, mixed_q8, hbuf, uniq_li, umask, uslot, ucount); break;
                default: return false;
            }
        } else {
            switch ((int)A.ex_gt) {
                case (int)gx::kT_Q4_K: k_moe_gu_2d_fp32_s50<Spec, TB, (int)gx::kT_Q4_K><<<g_gu, 256, 0, s>>>(D, mixed, hbuf, uniq_li, umask, uslot, ucount); break;
                case (int)gx::kT_Q5_K: k_moe_gu_2d_fp32_s50<Spec, TB, (int)gx::kT_Q5_K><<<g_gu, 256, 0, s>>>(D, mixed, hbuf, uniq_li, umask, uslot, ucount); break;
                case (int)gx::kT_Q6_K: k_moe_gu_2d_fp32_s50<Spec, TB, (int)gx::kT_Q6_K><<<g_gu, 256, 0, s>>>(D, mixed, hbuf, uniq_li, umask, uslot, ucount); break;
                case (int)gx::kT_Q8_0: k_moe_gu_2d_fp32_s50<Spec, TB, (int)gx::kT_Q8_0><<<g_gu, 256, 0, s>>>(D, mixed, hbuf, uniq_li, umask, uslot, ucount); break;
                default: return false;
            }
        }
        switch ((int)A.ex_dt) {
            case (int)gx::kT_Q4_K: k_moe_down_2d_fp32_s50<Spec, TB, (int)gx::kT_Q4_K><<<g_dn, 256, 0, s>>>(D, hbuf, down_part, uniq_li, umask, uslot, ucount); break;
            case (int)gx::kT_Q5_K: k_moe_down_2d_fp32_s50<Spec, TB, (int)gx::kT_Q5_K><<<g_dn, 256, 0, s>>>(D, hbuf, down_part, uniq_li, umask, uslot, ucount); break;
            case (int)gx::kT_Q6_K: k_moe_down_2d_fp32_s50<Spec, TB, (int)gx::kT_Q6_K><<<g_dn, 256, 0, s>>>(D, hbuf, down_part, uniq_li, umask, uslot, ucount); break;
            case (int)gx::kT_Q8_0: k_moe_down_2d_fp32_s50<Spec, TB, (int)gx::kT_Q8_0><<<g_dn, 256, 0, s>>>(D, hbuf, down_part, uniq_li, umask, uslot, ucount); break;
            default: return false;
        }
        return true;
    }
    (void)A; (void)mixed; (void)mixed_q8; (void)hbuf; (void)down_part;
    (void)uniq_li; (void)umask; (void)uslot; (void)ucount; (void)s;
    return false;
}

// Fast 128-thr `comb + AR + hc_write` reading pre-quantized sharded `sh_h_q8` (ZERO LDS bq,
// ZERO sh_h quant!), parallel `down_part` load across lanes `hl < n` (exact ascending FMA order!),
// `do_hcw` flag for TP=1 `cpu_moe_on`, and certified Winning-Block-Only N=16 AR (0.972 / 1.885 ms)!
template <typename Spec, int TB, bool SHARDED_Q8, bool HAVE_SH_Q8 = SHARDED_Q8, int SH_DM = 10>
__global__ void __launch_bounds__(128, (Spec::kFfn <= 512) ? 8 : 6)
k_gemv_comb_ar_2d_s50(Args P, const void* __restrict__ Wq, const void* __restrict__ Wdm,
                      const float* __restrict__ x_fp32, const gxi::BlockQ8_1* __restrict__ sh_q8_in,
                      const float* __restrict__ down_part,
                      const float* __restrict__ lw, const int* __restrict__ nl,
                      const float* __restrict__ shg, float* __restrict__ routed_t,
                      float* __restrict__ block_out_t,
                      float* __restrict__ R_t, const float* __restrict__ inj_t,
                      int64_t xstride, int ng, int64_t ar_batch_stride, int ar_slots_b,
                      int do_hcw,
                      const float* __restrict__ cold_out_t = nullptr,
                      const uint32_t* __restrict__ cold_ep = nullptr) {
    GX_KACQ();
    static constexpr int kEmbd = Spec::kEmbd;
    static constexpr int kHc = Spec::kHc;
    static constexpr int kD = Spec::kD;
    static constexpr int kTopK = Spec::kTopK;
    static constexpr int kShLoc = SHARDED_Q8 ? (Spec::kFfn / Spec::kTP) : Spec::kFfn;
    static constexpr int kShBlocks = kShLoc >> 5;
    static constexpr float kShScale = SHARDED_Q8 ? 1.0f : ((Spec::kTP > 1) ? 0.5f : 1.0f);
    static constexpr float kInvHc = 1.0f / (float)kHc;
    static constexpr int kRowF4 = kEmbd >> 2;
    static_assert((Spec::kFfn % 32) == 0 && Spec::kFfn <= 640 &&
                  Spec::kArBlocks * 8 == kEmbd && kTopK <= 16 &&
                  (SH_DM == 10 || (SH_DM == 8 && !SHARDED_Q8 && !HAVE_SH_Q8)),
                  "k_gemv_comb_ar_2d_s50 geometry");

    __shared__ __align__(16) gxi::BlockQ8_1 bq_lds[HAVE_SH_Q8 ? 1 : (TB * kShBlocks)];
    __shared__ float sh_w[TB][8];
    __shared__ unsigned sh_cur;
    __shared__ int sh_last;
    __shared__ int sh_abort;
    __shared__ int sh_has_cold;
    __shared__ float sh_sc[TB][kHc];

    const int tid  = (int)threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int bid  = (int)blockIdx.x;

    if (tid == 0) {
        sh_has_cold = (cold_out_t != nullptr && cold_ep != nullptr && *cold_ep != 0u) ? 1 : 0;
    }
    if constexpr (!HAVE_SH_Q8) {
        for (int idx = wid; idx < TB * kShBlocks; idx += 4) {
            const int t = idx / kShBlocks;
            const int b = idx - t * kShBlocks;
            gxi::ibq_make_warp(x_fp32 + (size_t)t * (size_t)xstride + (b << 5), bq_lds + idx, lane);
        }
        __syncthreads();
    } else if (cold_out_t != nullptr) {
        __syncthreads();
    }
    const bool has_cold = (cold_out_t != nullptr) && (sh_has_cold != 0);

    const int hw = lane >> 4;
    const int hl = lane & 15;
    const int hw_base = hw << 4;
    const int r_loc = wid * 2 + hw;
    const int row = bid * 8 + r_loc;

    const gxi::BlockQ8_1* bq_src = HAVE_SH_Q8 ? sh_q8_in : bq_lds;

    if constexpr (SH_DM == 10) {
        static constexpr int kQ8Groups = kShBlocks << 1;          // 32 (35B) / 40 (QFN) / 16 (sharded)
        static constexpr int kTailG = (kQ8Groups > 32) ? (kQ8Groups - 32) : 0;
        const int sh_off = (SHARDED_Q8 && Spec::kTP > 1) ? (P.rank * kShLoc) : 0;
        const int8_t* wrow = (const int8_t*)Wq + (int64_t)row * Spec::kFfn + sh_off;
        const uint16_t* drow = (const uint16_t*)Wdm + (int64_t)row * (Spec::kFfn >> 5) + (sh_off >> 5);
        const int b0 = hl >> 1;
        const int off = (hl & 1) << 4;
        const uint4 w0 = gx::gx_ld_nt_u4<true>(wrow + (hl << 4));
        const uint16_t dh0 = drow[b0];
        uint4 w1{};
        uint16_t dh1 = 0;
        if constexpr (!SHARDED_Q8 || Spec::kTP == 1) {
            w1 = gx::gx_ld_nt_u4<true>(wrow + ((hl + 16) << 4));
            dh1 = drow[(hl + 16) >> 1];
        }
        uint4 w2{};
        uint16_t dh2 = 0;
        if constexpr (kTailG > 0) {
            if (hl < kTailG) {
                w2 = gx::gx_ld_nt_u4<true>(wrow + ((hl + 32) << 4));
                dh2 = drow[(hl + 32) >> 1];
            }
        }
        const float d0 = h2f(dh0);
        const float d1 = (!SHARDED_Q8 || Spec::kTP == 1) ? h2f(dh1) : 0.0f;
        const float d2 = (kTailG > 0 && hl < kTailG) ? h2f(dh2) : 0.0f;

#pragma unroll
        for (int t = 0; t < TB; ++t) {
            const gxi::BlockQ8_1& bk0 = bq_src[t * kShBlocks + b0];
            const uint4 qx0 = *(const uint4*)(bk0.qs + off);
            int i0 = gxi::sdot4((int)w0.x, (int)qx0.x, 0);
            i0 = gxi::sdot4((int)w0.y, (int)qx0.y, i0);
            i0 = gxi::sdot4((int)w0.z, (int)qx0.z, i0);
            i0 = gxi::sdot4((int)w0.w, (int)qx0.w, i0);
            float p0 = fmaf(d0 * bk0.d, (float)i0, 0.0f);
            if constexpr (kTailG > 0) {
                if (hl < kTailG) {
                    const gxi::BlockQ8_1& bk2 = bq_src[t * kShBlocks + ((hl + 32) >> 1)];
                    const uint4 qx2 = *(const uint4*)(bk2.qs + off);
                    int i2 = gxi::sdot4((int)w2.x, (int)qx2.x, 0);
                    i2 = gxi::sdot4((int)w2.y, (int)qx2.y, i2);
                    i2 = gxi::sdot4((int)w2.z, (int)qx2.z, i2);
                    i2 = gxi::sdot4((int)w2.w, (int)qx2.w, i2);
                    p0 = fmaf(d2 * bk2.d, (float)i2, p0);
                }
            }
            float sh_part = p0;
            if constexpr (!SHARDED_Q8 || Spec::kTP == 1) {
                const gxi::BlockQ8_1& bk1 = bq_src[t * kShBlocks + ((hl + 16) >> 1)];
                const uint4 qx1 = *(const uint4*)(bk1.qs + off);
                int i1 = gxi::sdot4((int)w1.x, (int)qx1.x, 0);
                i1 = gxi::sdot4((int)w1.y, (int)qx1.y, i1);
                i1 = gxi::sdot4((int)w1.z, (int)qx1.z, i1);
                i1 = gxi::sdot4((int)w1.w, (int)qx1.w, i1);
                if constexpr (kTailG > 0) {
                    float p1 = fmaf(d1 * bk1.d, (float)i1, 0.0f);
                    asm volatile("" : "+v"(p1));
                    sh_part = p0 + p1;
                } else {
                    sh_part += fmaf(d1 * bk1.d, (float)i1, 0.0f);
                }
            }
            const float sh_acc = warp_sum_16(sh_part);

            const int n = nl[t];
            float w_hl = 0.0f, dp_hl = 0.0f;
            if (hl < n) {
                w_hl = lw[t * kTopK + hl];
                if (w_hl != 0.0f) dp_hl = down_part[((size_t)t * kTopK + hl) * kEmbd + row];
            }
            float racc = 0.0f;
            for (int j = 0; j < n; ++j) {
                const float wj  = __shfl(w_hl,  hw_base + j, 32);
                const float dpj = __shfl(dp_hl, hw_base + j, 32);
                if (hl == 0 && wj != 0.0f) racc = fmaf(wj, dpj, racc);
            }
            if (hl == 0) {
                const float val = racc + (kShScale * shg[t]) * sh_acc;
                if constexpr (Spec::kTP == 1) routed_t[(size_t)t * kEmbd + row] = racc;
                sh_w[t][r_loc] = val;
            }
        }
    } else {
        // SH_DM == 8 (Compact IQ4_NL SoA: 16 B/blk + f16 d, 0-ULP bit-identical to T=1 compact_row_dot_32(8))
        const uint8_t* wrow = (const uint8_t*)Wq + (int64_t)row * (kShLoc >> 1);
        const uint16_t* drow = (const uint16_t*)Wdm + (int64_t)row * kShBlocks;
        const uint4 v0 = gx::gx_ld_nt_u4<true>(wrow + (hl << 4));
        const float d0 = h2f(gx::gx_ld_nt_u16<true>(drow + hl));
        int w0[8];
        gxi::decode_iq4_32(v0, w0);
        float d1 = 0.0f;
        int w1[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        const bool has_hi = (kShBlocks > 16) && (hl + 16 < kShBlocks);
        if constexpr (kShBlocks > 16) {
            if (has_hi) {
                const uint4 v1 = gx::gx_ld_nt_u4<true>(wrow + ((hl + 16) << 4));
                d1 = h2f(gx::gx_ld_nt_u16<true>(drow + hl + 16));
                gxi::decode_iq4_32(v1, w1);
            }
        }

#pragma unroll
        for (int t = 0; t < TB; ++t) {
            const gxi::BlockQ8_1& bk0 = bq_src[t * kShBlocks + hl];
            const uint4 qx0 = *(const uint4*)(bk0.qs + 0);
            const uint4 qx1 = *(const uint4*)(bk0.qs + 16);
            int i0 = gxi::sdot4(w0[0], (int)qx0.x, 0);
            i0 = gxi::sdot4(w0[1], (int)qx0.y, i0);
            i0 = gxi::sdot4(w0[2], (int)qx0.z, i0);
            i0 = gxi::sdot4(w0[3], (int)qx0.w, i0);
            i0 = gxi::sdot4(w0[4], (int)qx1.x, i0);
            i0 = gxi::sdot4(w0[5], (int)qx1.y, i0);
            i0 = gxi::sdot4(w0[6], (int)qx1.z, i0);
            i0 = gxi::sdot4(w0[7], (int)qx1.w, i0);
            float sh_part = fmaf(d0 * bk0.d, (float)i0, 0.0f);
            if constexpr (kShBlocks > 16) {
                if (has_hi) {
                    const gxi::BlockQ8_1& bk1 = bq_src[t * kShBlocks + (hl + 16)];
                    const uint4 qy0 = *(const uint4*)(bk1.qs + 0);
                    const uint4 qy1 = *(const uint4*)(bk1.qs + 16);
                    int i1 = gxi::sdot4(w1[0], (int)qy0.x, 0);
                    i1 = gxi::sdot4(w1[1], (int)qy0.y, i1);
                    i1 = gxi::sdot4(w1[2], (int)qy0.z, i1);
                    i1 = gxi::sdot4(w1[3], (int)qy0.w, i1);
                    i1 = gxi::sdot4(w1[4], (int)qy1.x, i1);
                    i1 = gxi::sdot4(w1[5], (int)qy1.y, i1);
                    i1 = gxi::sdot4(w1[6], (int)qy1.z, i1);
                    i1 = gxi::sdot4(w1[7], (int)qy1.w, i1);
                    float p1 = fmaf(d1 * bk1.d, (float)i1, 0.0f);
                    asm volatile("" : "+v"(p1));
                    sh_part = sh_part + p1;
                }
            }
            const float sh_acc = warp_sum_16(sh_part);

            const int n = nl[t];
            float w_hl = 0.0f, dp_hl = 0.0f;
            if (hl < n) {
                w_hl = lw[t * kTopK + hl];
                if (w_hl != 0.0f) dp_hl = down_part[((size_t)t * kTopK + hl) * kEmbd + row];
            }
            float racc = 0.0f;
            for (int j = 0; j < n; ++j) {
                const float wj  = __shfl(w_hl,  hw_base + j, 32);
                const float dpj = __shfl(dp_hl, hw_base + j, 32);
                if (hl == 0 && wj != 0.0f) racc = fmaf(wj, dpj, racc);
            }
            if (hl == 0) {
                const float val = racc + (kShScale * shg[t]) * sh_acc;
                if constexpr (Spec::kTP == 1) routed_t[(size_t)t * kEmbd + row] = racc;
                sh_w[t][r_loc] = val;
            }
        }
    }
    if constexpr (Spec::kTP == 1) {
        if (do_hcw && tid < TB * kHc) {
            const int t = tid / kHc, c = tid - t * kHc;
            sh_sc[t][c] = sigm_f(inj_t[(size_t)t * kHc + c] * kInvHc);
        }
        __syncthreads();
        if (tid < 2 * TB) {
            const int t = tid >> 1, half = tid & 1;
            const int u = bid * 2 + half;
            float4 fv;
            fv.x = sh_w[t][half * 4 + 0]; fv.y = sh_w[t][half * 4 + 1];
            fv.z = sh_w[t][half * 4 + 2]; fv.w = sh_w[t][half * 4 + 3];
            if (has_cold) {
                const uint4 cu = ld128_a4_nt(cold_out_t + (size_t)t * kEmbd + (u << 2));
                const float cx = __uint_as_float(cu.x), cy = __uint_as_float(cu.y);
                const float cz = __uint_as_float(cu.z), cw = __uint_as_float(cu.w);
                fv.x = fv.x + cx; fv.y = fv.y + cy; fv.z = fv.z + cz; fv.w = fv.w + cw;
                float4* rtp = (float4*)(routed_t + (size_t)t * kEmbd) + u;
                float4 rv = *rtp;
                rv.x = rv.x + cx; rv.y = rv.y + cy; rv.z = rv.z + cz; rv.w = rv.w + cw;
                *rtp = rv;
            }
            ((float4*)(block_out_t + (size_t)t * kEmbd))[u] = fv;
            if (do_hcw) {
                const int d = u << 2;
                const float r2x = fv.x * 2.0f, r2y = fv.y * 2.0f, r2z = fv.z * 2.0f, r2w = fv.w * 2.0f;
#pragma unroll
                for (int c = 0; c < kHc; ++c) {
                    const float sc = sh_sc[t][c];
                    float4* rp = (float4*)(R_t + (size_t)t * kD + (size_t)c * kEmbd + d);
                    float4 rv = *rp;
                    rv.x += r2x * sc; rv.y += r2y * sc; rv.z += r2z * sc; rv.w += r2w * sc;
                    *rp = rv;
                }
            }
        }
        return;
    }

    // Winning-Block-Only __threadfence_system() N=16 AR (register-held `m` on TB<=8!)
    // §50.4 Phase B.2: coalesced 128-bit NT `cold_out_t` load in epilogue (16x fewer PCIe reads, 0-ULP exact!)
    __syncthreads();
    if (tid < 2 * TB) {
        const int t = tid >> 1, half = tid & 1;
        const int u = bid * 2 + half;
        float4 fv;
        fv.x = sh_w[t][half * 4 + 0]; fv.y = sh_w[t][half * 4 + 1];
        fv.z = sh_w[t][half * 4 + 2]; fv.w = sh_w[t][half * 4 + 3];
        if (has_cold) {
            const uint4 cu = ld128_a4_nt(cold_out_t + (size_t)t * kEmbd + (u << 2));
            fv.x = fv.x + __uint_as_float(cu.x);
            fv.y = fv.y + __uint_as_float(cu.y);
            fv.z = fv.z + __uint_as_float(cu.z);
            fv.w = fv.w + __uint_as_float(cu.w);
        }
        ((float4*)(block_out_t + (size_t)t * kEmbd))[u] = fv;
    }
    if (wid == 0) __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
    __syncthreads();

    const int kGrpBlks = (ng == 16) ? (Spec::kArBlocks >> 4) : (Spec::kArBlocks >> 2);
    const int kGrpF4   = (ng == 16) ? (kRowF4 >> 4)          : (kRowF4 >> 2);
    const int grp = bid / kGrpBlks;
    if (tid == 0) {
        const unsigned prev = __hip_atomic_fetch_add(
            &P.ar_grp_done[grp], 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
        if (prev == (unsigned)(kGrpBlks - 1)) {
            __hip_atomic_store(&P.ar_grp_done[grp], 0u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
            sh_last = 1; sh_cur = P.bar_seq[grp]; sh_abort = 0;
        } else {
            sh_last = 0;
        }
    }
    __syncthreads();
    if (!sh_last) return;
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");

    if (tid < TB * kHc) {
        const int t = tid / kHc, c = tid - t * kHc;
        sh_sc[t][c] = sigm_f(inj_t[(size_t)t * kHc + c] * kInvHc);
    }
    const unsigned cur = sh_cur;
    const int slot = (int)(cur & (unsigned)(ar_slots_b - 1));
    const unsigned seq = cur + 1u;
    const int fidx = slot * kArFlagPerSlot + grp * kArFlagLine;
    const int grp_u0 = grp * kGrpF4;
    const int total_f4 = TB * kGrpF4;

    float4* sb4 = (float4*)(P.binbox_self + (size_t)slot * (size_t)ar_batch_stride);
    static constexpr int kMaxReg = (kEmbd <= 2048) ? 2 : 3;
    float4 m_reg[kMaxReg];
    const bool use_reg = (TB <= 8) && (total_f4 <= kMaxReg * 128);
    if (use_reg) {
        if (tid < total_f4) {
            const int t = tid / kGrpF4, j = tid - t * kGrpF4;
            const int u = t * kRowF4 + grp_u0 + j;
            m_reg[0] = ((const float4*)block_out_t)[u];
            sb4[u] = m_reg[0];
        }
        if (tid + 128 < total_f4) {
            const int idx = tid + 128;
            const int t = idx / kGrpF4, j = idx - t * kGrpF4;
            const int u = t * kRowF4 + grp_u0 + j;
            m_reg[1] = ((const float4*)block_out_t)[u];
            sb4[u] = m_reg[1];
        }
        if constexpr (kMaxReg >= 3) {
            if (tid + 256 < total_f4) {
                const int idx = tid + 256;
                const int t = idx / kGrpF4, j = idx - t * kGrpF4;
                const int u = t * kRowF4 + grp_u0 + j;
                m_reg[2] = ((const float4*)block_out_t)[u];
                sb4[u] = m_reg[2];
            }
        }
    } else {
        for (int idx = tid; idx < total_f4; idx += 128) {
            const int t = idx / kGrpF4, j = idx - t * kGrpF4;
            const int u = t * kRowF4 + grp_u0 + j;
            sb4[u] = ((const float4*)block_out_t)[u];
        }
    }
    if ((wid << 5) < total_f4) __threadfence_system();
    __syncthreads();

    if (tid == 0) {
        __hip_atomic_store((unsigned*)&P.bflag_self[fidx], seq, __ATOMIC_RELEASE,
                           __HIP_MEMORY_SCOPE_SYSTEM);
        const long long t0 = wall_clock64();
        while (__hip_atomic_load((unsigned*)&P.bflag_peer[fidx], __ATOMIC_RELAXED,
                                 __HIP_MEMORY_SCOPE_SYSTEM) < seq) {
            __builtin_amdgcn_s_sleep(1);
            if (spin_expired(t0, kSpinLimit)) { *P.errflag = 1; sh_abort = 1; break; }
        }
    }
    __syncthreads();
    if (sh_abort) return;
    __scoped_atomic_thread_fence(__ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);

    const float4* pb4 = (const float4*)(P.binbox_peer + (size_t)slot * (size_t)ar_batch_stride);
    auto finish_f4 = [&](int idx, const float4& m) {
        const int t = idx / kGrpF4, j = idx - t * kGrpF4;
        const int u = t * kRowF4 + grp_u0 + j;
        const int d = (grp_u0 + j) << 2;
        const float4 v = pb4[u];
        const float4 r = make_float4(m.x + v.x, m.y + v.y, m.z + v.z, m.w + v.w);
        ((float4*)block_out_t)[u] = r;
        const float r2x = r.x * 2.0f, r2y = r.y * 2.0f, r2z = r.z * 2.0f, r2w = r.w * 2.0f;
#pragma unroll
        for (int c = 0; c < kHc; ++c) {
            const float sc = sh_sc[t][c];
            float4* rp = (float4*)(R_t + (size_t)t * kD + (size_t)c * kEmbd + d);
            float4 rv = *rp;
            rv.x += r2x * sc; rv.y += r2y * sc; rv.z += r2z * sc; rv.w += r2w * sc;
            *rp = rv;
        }
    };
    if (use_reg) {
        if (tid < total_f4) finish_f4(tid, m_reg[0]);
        if (tid + 128 < total_f4) finish_f4(tid + 128, m_reg[1]);
        if constexpr (kMaxReg >= 3) {
            if (tid + 256 < total_f4) finish_f4(tid + 256, m_reg[2]);
        }
    } else {
        for (int idx = tid; idx < total_f4; idx += 128) {
            const int t = idx / kGrpF4, j = idx - t * kGrpF4;
            const int u = t * kRowF4 + grp_u0 + j;
            finish_f4(idx, ((const float4*)block_out_t)[u]);
        }
    }
    __syncthreads();
    if (tid == 0) P.bar_seq[grp] = seq;
}

// ============================================================================
// 8. Certified Q6_K sdot4 lm_head (T=1 & T=2..8; split T>8 -> 8+(T-8))
//    - probe_s50_p3: T=1 253 us (824 GB/s), T=5 347 us (-131 us vs rev7 478 us!), 40-58 VGPR, 0 spills.
//    - Identical math across T=1 & T=2..8 -> 0-ULP BIT-EXACT `T=1 == T=2..16`!
// ============================================================================
__global__ void k_quant_head_q8_s50(const float* __restrict__ x, gxi::BlockQ8_1* __restrict__ bq,
                                    int64_t K) {
    GX_KACQ();
    const int64_t b = (int64_t)blockIdx.x;
    const int t = (int)blockIdx.y;
    const int lane = (int)(threadIdx.x & 31u);
    const int64_t nb = K >> 5;
    if (b < nb) gxi::ibq_make_warp(x + (int64_t)t * K + (b << 5), bq + (int64_t)t * nb + b, lane);
}

template <int TB>
__global__ void __launch_bounds__(256, 4)
k_head_q6k_q8_s50(const uint8_t* __restrict__ W, const gxi::BlockQ8_1* __restrict__ bq_t,
                  float* __restrict__ y, int64_t M) {
    GX_KACQ();
    const int wid = (int)(threadIdx.x >> 5), lane = (int)(threadIdx.x & 31u);
    const int64_t row = (int64_t)blockIdx.x * 8 + wid;
    if (row >= M) return;
    const uint8_t* wr = W + (size_t)row * (8u * 210u);
    if constexpr (TB <= 8) {
        KqPack p0, p1;
        load_kq_i8<(int)gx::kT_Q6_K>(wr, lane, p0);
        load_kq_i8<(int)gx::kT_Q6_K>(wr, lane + 32, p1);
#pragma unroll
        for (int t = 0; t < TB; ++t) {
            const float vr = warp_sum_32(
                dot_kq_q8<(int)gx::kT_Q6_K>(p0, bq_t[t * 64 + lane]) +
                dot_kq_q8<(int)gx::kT_Q6_K>(p1, bq_t[t * 64 + lane + 32]));
            if (lane == 0) y[(int64_t)t * M + row] = vr;
        }
        return;
    }
    float acc[TB];
#pragma unroll
    for (int t = 0; t < TB; ++t) acc[t] = 0.0f;
#pragma unroll 1
    for (int rd = 0; rd < 2; ++rd) {
        const int sb = lane + rd * 32;
        KqPack p; load_kq_i8<(int)gx::kT_Q6_K>(wr, sb, p);
#pragma unroll
        for (int t = 0; t < TB; ++t) acc[t] += dot_kq_q8<(int)gx::kT_Q6_K>(p, bq_t[t * 64 + sb]);
    }
#pragma unroll
    for (int t = 0; t < TB; ++t) {
        const float vr = warp_sum_32(acc[t]);
        if (lane == 0) y[(int64_t)t * M + row] = vr;
    }
}

// Pass 3 rev4b Zero-LDS Streaming 0-ULP FP32 Q6_K lm_head (active when !(GX_S50_Q8MOE & 4); default Q8MOE=4 uses k_head_q6k_q8_s50)
// - Uses `ld32B_a2_nt` + hoisted p0/p1 + 0-ULP `dot_kq_f32<kT_Q6_K>` -> ~820 GB/s HBM-saturated,
//   0 quant launches, 0 LDS, 0 spills, 0-ULP bit-exact `T=1 == T=2..16` and 0 quantization error!
template <int TB, int K_DIM = 2048>
__global__ void __launch_bounds__(256, 4)
k_head_q6k_f32_s50(const uint8_t* __restrict__ W, const float* __restrict__ x_t,
                   float* __restrict__ y, int64_t M) {
    GX_KACQ();
    static_assert(K_DIM == 2048 || K_DIM == 2560, "k_head_q6k_f32_s50 supports K=2048/2560");
    const int wid = (int)(threadIdx.x >> 5), lane = (int)(threadIdx.x & 31u);
    const int64_t row = (int64_t)blockIdx.x * 8 + wid;
    if (row >= M) return;
    const uint8_t* wr = W + (size_t)row * (size_t)((K_DIM >> 8) * 210);
    if constexpr (K_DIM == 2560) {
        // §50.4 B.4 fix1: Non-unrolled 3-round single-KqPack streaming + per-t sched_barrier(0)
        // prevents LLVM from hoisting all TB*32 x_t loads simultaneously (was 256 VGPR + 76 spills at TB=8;
        // now <= 76 VGPR / 3-4 WGs/CU, 0 spills, 0 LDS, 0-ULP exact `(d0 + d1) + d2`, T=1 == T=2..8!).
        float acc[TB];
#pragma unroll
        for (int t = 0; t < TB; ++t) acc[t] = 0.0f;
#pragma unroll 1
        for (int rd = 0; rd < 3; ++rd) {
            const int64_t sb = (int64_t)lane + (int64_t)rd * 32;
            if (sb < 80) {
                KqPack p;
                load_kq_i8<(int)gx::kT_Q6_K>(wr, sb, p);
                const int64_t xo = sb << 5;
#pragma unroll
                for (int t = 0; t < TB; ++t) {
                    const float d = dot_kq_f32<(int)gx::kT_Q6_K>(p, x_t + (int64_t)t * K_DIM + xo);
                    acc[t] = (rd == 0) ? d : (acc[t] + d);
                    __builtin_amdgcn_sched_barrier(0);
                }
            }
        }
#pragma unroll
        for (int t = 0; t < TB; ++t) {
            const float vr = warp_sum_32(acc[t]);
            if (lane == 0) y[(int64_t)t * M + row] = vr;
        }
        return;
    }
    const int64_t xo0 = (int64_t)lane << 5;
    const int64_t xo1 = ((int64_t)lane + 32) << 5;
    KqPack p0, p1;
    load_kq_i8<(int)gx::kT_Q6_K>(wr, lane, p0);
    load_kq_i8<(int)gx::kT_Q6_K>(wr, lane + 32, p1);
    if constexpr (TB == 1) {
        const float s = dot_kq_f32<(int)gx::kT_Q6_K>(p0, x_t + xo0) +
                        dot_kq_f32<(int)gx::kT_Q6_K>(p1, x_t + xo1);
        const float vr = warp_sum_32(s);
        if (lane == 0) y[row] = vr;
        return;
    }
#pragma unroll
    for (int t = 0; t < TB; ++t) {
        const float* xt = x_t + (int64_t)t * K_DIM;
        const float s = dot_kq_f32<(int)gx::kT_Q6_K>(p0, xt + xo0) +
                        dot_kq_f32<(int)gx::kT_Q6_K>(p1, xt + xo1);
        const float vr = warp_sum_32(s);
        if (lane == 0) y[(int64_t)t * M + row] = vr;
    }
}

template <typename Spec, int TB>
static inline bool launch_head_q6k_q8_s50(const void* W, const float* mixed_t,
                                          gxi::BlockQ8_1* q8_scratch, float* logits_t,
                                          int64_t M, hipStream_t s) {
    if constexpr (Spec::kEmbd == 2048 && TB >= 1 && TB <= 16) {
        if (!(s50_mask<Spec>() & 8)) return false;
        if (s50_q8head_on<Spec>() && q8_scratch) {
            k_quant_head_q8_s50<<<dim3(64, TB), 32, 0, s>>>(mixed_t, q8_scratch, 2048);
            k_head_q6k_q8_s50<TB><<<(int)((M + 7) / 8), 256, 0, s>>>(
                (const uint8_t*)W, q8_scratch, logits_t, M);
            return true;
        }
        if constexpr (TB <= 8) {
            k_head_q6k_f32_s50<TB, 2048><<<(int)((M + 7) / 8), 256, 0, s>>>(
                (const uint8_t*)W, mixed_t, logits_t, M);
            return true;
        }
    } else if constexpr (Spec::kEmbd == 2560 && TB >= 1 && TB <= 8) {
        static const bool qfn_hd_on = []() {
            const char* e = std::getenv("GX_S50_HEAD");
            return e == nullptr || e[0] != '0';
        }();
        if (!qfn_hd_on) return false;
        k_head_q6k_f32_s50<TB, 2560><<<(int)((M + 7) / 8), 256, 0, s>>>(
            (const uint8_t*)W, mixed_t, logits_t, M);
        return true;
    }
    (void)W; (void)mixed_t; (void)q8_scratch; (void)logits_t; (void)M; (void)s;
    return false;
}

// §50.4 Phase B.3 + v0.3.0 UD3.5: 0-ULP FP32 Streaming Q8_0 lm_head (`K_DIM=2048` TB=1..16 for 35B,
// `K_DIM=2560` TB=1..8 for QFN, `GX_KACQ()`!). Replaces slow `gx::gemv_kernel<8u>` (OwnDispatch NONZERO)
// and split 2x `k_head_q8_nt_b<8>` with single-walk 128-bit `aligned(4)` `ld32B_a2_nt`, 0-ULP `T=1 == T=2..16`!
static inline bool s50_head_on() {
    static const bool on = []() {
        const char* e = std::getenv("GX_S50_HEAD");
        return e == nullptr || e[0] != '0';
    }();
    return on;
}

template <int TB, int K_DIM = 2560>
__global__ void __launch_bounds__(256, 4)
k_head_q8_f32_s50(const uint8_t* __restrict__ W, const float* __restrict__ x_t,
                  float* __restrict__ y, int64_t M) {
    GX_KACQ();
    static_assert(K_DIM == 2048 || K_DIM == 2560, "k_head_q8_f32_s50 targets K=2048 (35B) or K=2560 (QFN)");
    static constexpr int kNSb = K_DIM >> 5;           // 64 (35B) or 80 (QFN)
    static constexpr int kNRd = (kNSb + 31) >> 5;     // 2  (35B) or 3  (QFN)
    const int wid = (int)(threadIdx.x >> 5), lane = (int)(threadIdx.x & 31u);
    const int64_t row = (int64_t)blockIdx.x * 8 + wid;
    if (row >= M) return;
    const uint8_t* wr = W + (size_t)row * (size_t)(kNSb * 34);
    // Non-unrolled kNRd-round single-KqPack streaming + per-t sched_barrier(0) prevents LLVM from
    // hoisting all TB*32 x_t loads simultaneously: 0 spills, 0 LDS, 0-ULP exact `T=1 == T=2..16`!
    float acc[TB];
#pragma unroll
    for (int t = 0; t < TB; ++t) acc[t] = 0.0f;
#pragma unroll 1
    for (int rd = 0; rd < kNRd; ++rd) {
        const int64_t sb = (int64_t)lane + (int64_t)rd * 32;
        if (kNRd * 32 == kNSb || sb < kNSb) {
            KqPack p;
            load_kq_i8<(int)gx::kT_Q8_0>(wr, sb, p);
            const int64_t xo = sb << 5;
#pragma unroll
            for (int t = 0; t < TB; ++t) {
                const float d = dot_kq_f32<(int)gx::kT_Q8_0>(p, x_t + (int64_t)t * K_DIM + xo);
                acc[t] = (rd == 0) ? d : (acc[t] + d);
                __builtin_amdgcn_sched_barrier(0);
            }
        }
    }
#pragma unroll
    for (int t = 0; t < TB; ++t) {
        const float vr = warp_sum_32(acc[t]);
        if (lane == 0) y[(int64_t)t * M + row] = vr;
    }
}

template <typename Spec, int TB>
static inline bool launch_head_q8_f32_s50(const void* W, const float* mixed_t,
                                          float* logits_t, int64_t M, hipStream_t s) {
    if constexpr (Spec::kEmbd == 2048 && TB >= 1 && TB <= 16) {
        if (!(s50_mask<Spec>() & 8) || !s50_head_on()) return false;
        k_head_q8_f32_s50<TB, 2048><<<(int)((M + 7) / 8), 256, 0, s>>>(
            (const uint8_t*)W, mixed_t, logits_t, M);
        return true;
    } else if constexpr (Spec::kEmbd == 2560 && TB >= 1 && TB <= 8) {
        if (!s50_head_on()) return false;
        k_head_q8_f32_s50<TB, 2560><<<(int)((M + 7) / 8), 256, 0, s>>>(
            (const uint8_t*)W, mixed_t, logits_t, M);
        return true;
    }
    (void)W; (void)mixed_t; (void)logits_t; (void)M; (void)s;
    return false;
}

// ============================================================================
// 9. Pass 3 rev3 128-Block 4-Head-Group Prefetched GQA-8 QSA (T=1..16, Dense & Sparse!)
//    - Grid = dim3(32, 4 * Spec::kLocKvHeads, T) = 128 blks at T=1 TP=2 (256 TP=1) -> 100% 96-CU
//      saturation! 2 heads/block (`q_reg[2]` = 8 VGPRs -> 4 WGs/CU!), 8-deep prefetched K+V loads
//      (`float kv_r[8]`), 4-way parallel merge, skips empty splits (`si >= n_act`)!
//    - 100% 0-ULP BIT-EXACT `T=1 == T=2..16` (identical 32 splits & 2-head groups across all T!).
// ============================================================================
static constexpr int kS50QsaSplits = 16;   // Exact match to kQsaSplits == 16 (0-ULP!)

static inline bool s505_qfn_qsa_on() {
    static const bool on = []() {
        const char* e = std::getenv("GX_S505_QSA");
        return !(e && e[0] == '0');
    }();
    return on;
}

// §50.2 Rev5g Pillar 2 + §50.5 Wave 2b: 0-ULP 16-Split `NH=4` Head-Group GQA-8/GQA-12 QSA
//   - 35B (GQA-8, kHGrps=2): bit-identical ISA (`dim3(16, 2*kLocKvHeads, T)`, 6.6 KB LDS, 4+ WGs/CU).
//   - QFN (GQA-12, kHGrps=3): `dim3(16, 3, T)` -> 4x less KV bandwidth vs 1-head w6c, 0 spills, 0-ULP!
template <typename Spec>
__global__ void __launch_bounds__(256, 4)
k_qsa_attn_gqa8_s50(Args P, const float* __restrict__ qg_t, const int* __restrict__ pos_t,
                    const int* __restrict__ sel_base, const int* __restrict__ nsel_t,
                    int sel_stride, float* __restrict__ part_base) {
    GX_KACQ();
    static constexpr int HD = Spec::kQsaHeadDim;
    static constexpr int NH = 4;                  // 4 Q heads/block (2 groups for GQA-8, 3 for GQA-12)
    static constexpr int kHGrps = Spec::kGqaRatio / NH;
    static constexpr int kChunk = 128;
    static_assert(HD == 256 && (Spec::kGqaRatio == 8 || Spec::kGqaRatio == 12) && Spec::kLocKvHeads <= 2,
                  "k_qsa_attn_gqa8_s50 expects GQA-8 or GQA-12");

    const int si    = (int)blockIdx.x;  // 0..15
    const int by    = (int)blockIdx.y;  // 0..(kHGrps * kLocKvHeads - 1)
    const int kvh   = (kHGrps == 2) ? (by >> 1) : (by / kHGrps);
    const int hgrp  = (kHGrps == 2) ? (by & 1)  : (by - kvh * kHGrps);
    const int t     = (int)blockIdx.z;  // 0..T-1
    const int hbase = kvh * Spec::kGqaRatio + hgrp * NH;
    const int tid   = (int)threadIdx.x;
    const int wid   = tid >> 5;         // 0..7
    const int lane  = tid & 31;         // 0..31
    const int grp   = tid >> 6;         // 0..3 (int8 KV scale group)

    const int nsel   = (nsel_t != nullptr) ? nsel_t[t] : -1;
    const int sparse = (nsel > 0) ? 1 : 0;
    const int n      = sparse ? nsel : (pos_t[t] + 1);
    const int* sel   = sparse ? (sel_base + (size_t)t * (size_t)sel_stride) : nullptr;
    const int span   = (n + kS50QsaSplits - 1) / kS50QsaSplits;
    const int n_act  = (n + span - 1) / span;
    const int s0     = si * span;
    const float* qg  = qg_t + (size_t)t * (size_t)Spec::kQsaQLoc;
    float* tpart     = part_base + (size_t)t * (size_t)Spec::kLocQHeads * (size_t)kS50QsaSplits * (size_t)(2 + HD);

    if (si >= n_act) {
#pragma unroll
        for (int h = 0; h < NH; ++h) {
            float* p = tpart + ((size_t)(hbase + h) * (size_t)kS50QsaSplits + (size_t)si) * (2 + HD);
            p[2 + tid] = 0.0f;
            if (tid == 0) { p[0] = -1e30f; p[1] = 0.0f; }
        }
        return;
    }

    __shared__ __align__(16) float sq[NH][HD];      // 4,096 B (reused for spt[128][4] during V phase!)
    __shared__ float sp[NH][kChunk];                // 2,048 B (scores)
    __shared__ int   scell[kChunk];                 //   512 B (resolved cell index)
    __shared__ float sh_m[NH];                      //    16 B
    __shared__ float sh_l[NH];                      //    16 B
    __shared__ float sh_alpha[NH];                  //    16 B
    float (*const spt)[NH] = reinterpret_cast<float (*)[NH]>(&sq[0][0]);

    const int s1 = min(n, s0 + span);
    float acc[NH];
#pragma unroll
    for (int h = 0; h < NH; ++h) acc[h] = 0.0f;
    if (tid < NH) {
        sh_m[tid] = -1e30f;
        sh_l[tid] = 0.0f;
    }

    auto load_k_elem = [&](int cell, int d) -> float {
        if (P.kv_i8 == 0) {
            const size_t hb = (size_t)kv_fp16_head(P, kvh) * (size_t)kMaxPos;
            return __half2float(P.kc[(hb + (size_t)cell) * HD + (size_t)d]);
        } else if constexpr (kAllowNvfp4Kv) {
            if (P.kv_i8 == 2) return kv4_elem_at(kv8_k(P, cell, kvh), kv8_ksp(P, cell, kvh), d);
        }
        return kv8_ks(P, cell, d >> 6, kvh) * (float)kv8_k(P, cell, kvh)[d];
    };
    auto load_v_elem = [&](int cell, int d) -> float {
        if (P.kv_i8 == 0) {
            const size_t hb = (size_t)kv_fp16_head(P, kvh) * (size_t)kMaxPos;
            return __half2float(P.vc[(hb + (size_t)cell) * HD + (size_t)d]);
        } else if constexpr (kAllowNvfp4Kv) {
            if (P.kv_i8 == 2) return kv4_elem_at(kv8_v(P, cell, kvh), kv8_vsp(P, cell, kvh), d);
        }
        return kv8_vs(P, cell, grp, kvh) * (float)kv8_v(P, cell, kvh)[d];
    };

    for (int t0 = s0; t0 < s1; t0 += kChunk) {
        const int cnt = min(kChunk, s1 - t0);

#pragma unroll
        for (int h = 0; h < NH; ++h) {
            sq[h][tid] = qg[(size_t)(hbase + h) * (2 * HD) + (size_t)tid];
        }
        if (tid < cnt) scell[tid] = sparse ? sel[t0 + tid] : (t0 + tid);
        lds_barrier();

        for (int c0 = 0; c0 < cnt; c0 += 16) {
            const int ca = c0 + wid;
            const int cb = c0 + wid + 8;
            if (cb < cnt) {
                const int cell_a = scell[ca];
                const int cell_b = scell[cb];
                float ka[8], kb[8];
                if (P.kv_i8 == 1) {
                    const int8_t* kpa = kv8_k(P, cell_a, kvh);
                    const int8_t* kpb = kv8_k(P, cell_b, kvh);
                    const __half* ksa = kv8_ksp(P, cell_a, kvh);
                    const __half* ksb = kv8_ksp(P, cell_b, kvh);
                    const float sa0 = __half2float(ksa[0]), sa1 = __half2float(ksa[1]);
                    const float sa2 = __half2float(ksa[2]), sa3 = __half2float(ksa[3]);
                    const float sb0 = __half2float(ksb[0]), sb1 = __half2float(ksb[1]);
                    const float sb2 = __half2float(ksb[2]), sb3 = __half2float(ksb[3]);
                    ka[0] = sa0 * (float)kpa[lane +   0]; kb[0] = sb0 * (float)kpb[lane +   0];
                    ka[1] = sa0 * (float)kpa[lane +  32]; kb[1] = sb0 * (float)kpb[lane +  32];
                    ka[2] = sa1 * (float)kpa[lane +  64]; kb[2] = sb1 * (float)kpb[lane +  64];
                    ka[3] = sa1 * (float)kpa[lane +  96]; kb[3] = sb1 * (float)kpb[lane +  96];
                    ka[4] = sa2 * (float)kpa[lane + 128]; kb[4] = sb2 * (float)kpb[lane + 128];
                    ka[5] = sa2 * (float)kpa[lane + 160]; kb[5] = sb2 * (float)kpb[lane + 160];
                    ka[6] = sa3 * (float)kpa[lane + 192]; kb[6] = sb3 * (float)kpb[lane + 192];
                    ka[7] = sa3 * (float)kpa[lane + 224]; kb[7] = sb3 * (float)kpb[lane + 224];
                } else {
#pragma unroll
                    for (int u = 0; u < 8; ++u) {
                        ka[u] = load_k_elem(cell_a, (u << 5) + lane);
                        kb[u] = load_k_elem(cell_b, (u << 5) + lane);
                    }
                }
#pragma unroll
                for (int h = 0; h < NH; ++h) {
                    float da = 0.0f, db = 0.0f;
#pragma unroll
                    for (int u = 0; u < 8; ++u) {
                        const float qv = sq[h][(u << 5) + lane];
                        da = fmaf(qv, ka[u], da);
                        db = fmaf(qv, kb[u], db);
                    }
#pragma unroll
                    for (int off = 16; off > 0; off >>= 1) {
                        da += __shfl_down(da, off);
                        db += __shfl_down(db, off);
                    }
                    if (lane == 0) {
                        sp[h][ca] = da * 0.0625f;
                        sp[h][cb] = db * 0.0625f;
                    }
                }
            } else if (ca < cnt) {
                const int cell_a = scell[ca];
                float ka[8];
                if (P.kv_i8 == 1) {
                    const int8_t* kpa = kv8_k(P, cell_a, kvh);
                    const __half* ksa = kv8_ksp(P, cell_a, kvh);
                    const float sa0 = __half2float(ksa[0]), sa1 = __half2float(ksa[1]);
                    const float sa2 = __half2float(ksa[2]), sa3 = __half2float(ksa[3]);
                    ka[0] = sa0 * (float)kpa[lane +   0]; ka[1] = sa0 * (float)kpa[lane +  32];
                    ka[2] = sa1 * (float)kpa[lane +  64]; ka[3] = sa1 * (float)kpa[lane +  96];
                    ka[4] = sa2 * (float)kpa[lane + 128]; ka[5] = sa2 * (float)kpa[lane + 160];
                    ka[6] = sa3 * (float)kpa[lane + 192]; ka[7] = sa3 * (float)kpa[lane + 224];
                } else {
#pragma unroll
                    for (int u = 0; u < 8; ++u) ka[u] = load_k_elem(cell_a, (u << 5) + lane);
                }
#pragma unroll
                for (int h = 0; h < NH; ++h) {
                    float da = 0.0f;
#pragma unroll
                    for (int u = 0; u < 8; ++u) da = fmaf(sq[h][(u << 5) + lane], ka[u], da);
#pragma unroll
                    for (int off = 16; off > 0; off >>= 1) da += __shfl_down(da, off);
                    if (lane == 0) sp[h][ca] = da * 0.0625f;
                }
            }
        }
        lds_barrier();

        if (wid < NH) {
            const int h = wid;
            const float s0v = (lane +  0 < cnt) ? sp[h][lane +  0] : -1e30f;
            const float s1v = (lane + 32 < cnt) ? sp[h][lane + 32] : -1e30f;
            const float s2v = (lane + 64 < cnt) ? sp[h][lane + 64] : -1e30f;
            const float s3v = (lane + 96 < cnt) ? sp[h][lane + 96] : -1e30f;
            float tmax = fmaxf(fmaxf(s0v, s1v), fmaxf(s2v, s3v));
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) tmax = fmaxf(tmax, __shfl_xor(tmax, off));
            const float mold  = sh_m[h];
            const float mnew  = fmaxf(mold, tmax);
            const float alpha = (t0 == s0) ? 0.0f : __expf(mold - mnew);
            const float e0 = (lane +  0 < cnt) ? __expf(s0v - mnew) : 0.0f;
            const float e1 = (lane + 32 < cnt) ? __expf(s1v - mnew) : 0.0f;
            const float e2 = (lane + 64 < cnt) ? __expf(s2v - mnew) : 0.0f;
            const float e3 = (lane + 96 < cnt) ? __expf(s3v - mnew) : 0.0f;
            float sum0 = e0, sum1 = e1, sum2 = e2, sum3 = e3;
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                sum0 += __shfl_xor(sum0, off);
                sum1 += __shfl_xor(sum1, off);
                sum2 += __shfl_xor(sum2, off);
                sum3 += __shfl_xor(sum3, off);
            }
            const float tsum = (((sum0 + sum1) + sum2) + sum3);
            if (lane +  0 < cnt) spt[lane +  0][h] = e0;
            if (lane + 32 < cnt) spt[lane + 32][h] = e1;
            if (lane + 64 < cnt) spt[lane + 64][h] = e2;
            if (lane + 96 < cnt) spt[lane + 96][h] = e3;
            if (lane == 0) {
                sh_m[h] = mnew;
                sh_l[h] = sh_l[h] * alpha + tsum;
                sh_alpha[h] = alpha;
            }
        }
        lds_barrier();

        if (t0 > s0) {
#pragma unroll
            for (int h = 0; h < NH; ++h) acc[h] *= sh_alpha[h];
        }

        int c0 = 0;
        for (; c0 + 16 <= cnt; c0 += 16) {
            float vv[16];
            if (P.kv_i8 == 1) {
#pragma unroll
                for (int j = 0; j < 16; ++j) {
                    const int cell = scell[c0 + j];
                    vv[j] = kv8_vs(P, cell, grp, kvh) * (float)kv8_v(P, cell, kvh)[tid];
                }
            } else {
#pragma unroll
                for (int j = 0; j < 16; ++j) vv[j] = load_v_elem(scell[c0 + j], tid);
            }
#pragma unroll
            for (int j = 0; j < 16; ++j) {
                const float v = vv[j];
                const float4 w0 = *(const float4*)(&spt[c0 + j][0]);
                acc[0] = fmaf(w0.x, v, acc[0]);
                acc[1] = fmaf(w0.y, v, acc[1]);
                acc[2] = fmaf(w0.z, v, acc[2]);
                acc[3] = fmaf(w0.w, v, acc[3]);
            }
        }
        for (int c = c0; c < cnt; ++c) {
            const float v = (P.kv_i8 == 1)
                ? (kv8_vs(P, scell[c], grp, kvh) * (float)kv8_v(P, scell[c], kvh)[tid])
                : load_v_elem(scell[c], tid);
            const float4 w0 = *(const float4*)(&spt[c][0]);
            acc[0] = fmaf(w0.x, v, acc[0]);
            acc[1] = fmaf(w0.y, v, acc[1]);
            acc[2] = fmaf(w0.z, v, acc[2]);
            acc[3] = fmaf(w0.w, v, acc[3]);
        }
        if (t0 + kChunk < s1) lds_barrier();
    }

#pragma unroll
    for (int h = 0; h < NH; ++h) {
        float* p = tpart + ((size_t)(hbase + h) * (size_t)kS50QsaSplits + (size_t)si) * (2 + HD);
        if (tid == 0) { p[0] = sh_m[h]; p[1] = sh_l[h]; }
        p[2 + tid] = acc[h];
    }
}

// Fast 0-ULP 16-split QSA merge + sigmoid gate + BlockQ8_1 quant (with GX_KACQ, 3.1 us/layer!)
template <typename Spec>
__global__ void __launch_bounds__(256, 4)
k_qsa_attn_merge_s50(const float* __restrict__ part_base,
                     const float* __restrict__ qg_t,
                     float* __restrict__ attn_o_t,
                     gxi::BlockQ8_1* __restrict__ attn_o_q8) {
    GX_KACQ();
    static constexpr int HD = Spec::kQsaHeadDim;
    const int h = (int)blockIdx.x;
    const int t = (int)blockIdx.y;
    const int dim = (int)threadIdx.x;
    const float* base = part_base + ((size_t)t * (size_t)Spec::kLocQHeads + (size_t)h) *
                                    (size_t)kS50QsaSplits * (size_t)(2 + HD);
    float m = -1e30f;
#pragma unroll
    for (int s = 0; s < kS50QsaSplits; ++s) m = fmaxf(m, base[(size_t)s * (2 + HD)]);
    float acc = 0.0f;
    float l = 0.0f;
#pragma unroll
    for (int s = 0; s < kS50QsaSplits; ++s) {
        const float* p = base + (size_t)s * (2 + HD);
        const float wgt = __expf(p[0] - m);
        l = fmaf(wgt, p[1], l);
        acc = fmaf(wgt, p[2 + dim], acc);
    }
    const float* q = qg_t + (size_t)t * (size_t)Spec::kQsaQLoc + (size_t)h * (2 * HD);
    const float val = (acc / l) * sigm_f(q[HD + dim]);
    const size_t out_idx = (size_t)t * (size_t)Spec::kQsaOutKLoc + (size_t)h * HD + (size_t)dim;
    attn_o_t[out_idx] = val;
    if (attn_o_q8) gxi::ibq_make_reg_warp(val, attn_o_q8 + (out_idx >> 5), dim & 31);
}

template <typename Spec>
static inline bool launch_qsa_attn_gqa8_s50(const Args& P, int T, const float* qg_t,
                                            const int* pos_t, const int* sel_base,
                                            const int* nsel_t, int sel_stride,
                                            float* part_base, float* attn_o_t,
                                            gxi::BlockQ8_1* attn_o_q8, hipStream_t s) {
    if constexpr (Spec::kQsaHeadDim == 256 &&
                  (Spec::kGqaRatio == 8 || Spec::kGqaRatio == 12) && Spec::kLocKvHeads <= 2) {
        if constexpr (Spec::kGqaRatio == 8) {
            if (!(s50_mask<Spec>() & 32)) return false;
        } else {
            if (!s505_qfn_qsa_on()) return false;
        }
        // §52.1: k_qsa_attn_gqa8_s50 already routes every K/V load through kv8_k/kv8_v/kv8_ksp/kv8_vsp
        // (supporting both unspilled identity VRAM and spilled paged kv_page_slot with 0-ULP parity).
        if (!qg_t || !pos_t || !part_base || !attn_o_t || T < 1 || T > 16) return false;
        const dim3 grid(kS50QsaSplits, (Spec::kGqaRatio / 4) * Spec::kLocKvHeads, T);
        k_qsa_attn_gqa8_s50<Spec><<<grid, 256, 0, s>>>(
            P, qg_t, pos_t, sel_base, nsel_t, sel_stride, part_base);
        k_qsa_attn_merge_s50<Spec><<<dim3(Spec::kLocQHeads, T), 256, 0, s>>>(
            part_base, qg_t, attn_o_t, attn_o_q8);
        return true;
    }
    (void)P; (void)T; (void)qg_t; (void)pos_t; (void)sel_base; (void)nsel_t;
    (void)sel_stride; (void)part_base; (void)attn_o_t; (void)attn_o_q8; (void)s;
    return false;
}

// ============================================================================
// 10. Roadmap v6 Phase 4 (§54, v0.2.1): Zero-Spill Multi-Slot Decode Kernels
//     - Strictly additive: existing B==1 / spec kernels above are 100% untouched.
//     - 0-ULP bit-identical to T=1 on QFN TP=2, 35B TP=2, and 35B TP=1!
// ============================================================================

// Parallel multi-slot GDN Conv + Alpha/Beta (`dim3(kConvBlks + kLocVHeads, T)`, 256 thr).
// Each `t = blockIdx.y` updates its own `ms.slots[ms.slot_t[t]].conv_base + L * kGdnQkvLoc * 4`
// with locked `conv4_dot_exact` and computes `s50_gdn_ab_block<Spec, 1>` in parallel across slots.
template <typename Spec>
__global__ void __launch_bounds__(256, 4)
k_gdn_conv_ab_ms(Args P, MultiSlotDesc ms, int L, const float* __restrict__ mixed_t,
                 const float* __restrict__ qkv_t, float* __restrict__ y_t,
                 float* __restrict__ bo_t) {
    GX_KACQ();
    static constexpr int kConvBlks = (Spec::kGdnQkvLoc + 255) / 256;
    const int bx  = (int)blockIdx.x;
    const int t   = (int)blockIdx.y;
    const int tid = (int)threadIdx.x;
    if (bx >= kConvBlks) {
        const int lv = bx - kConvBlks;
        s50_gdn_ab_block<Spec, 1>((const uint16_t*)P.lay[0].alpha, (const uint16_t*)P.lay[0].beta,
                                  (const float*)P.lay[0].ssm_a, (const float*)P.lay[0].dt,
                                  mixed_t + (size_t)t * (size_t)Spec::kEmbd,
                                  bo_t + (size_t)t * (size_t)Spec::kEmbd, lv, tid);
        return;
    }
    const int c = bx * 256 + tid;
    if (c >= Spec::kGdnQkvLoc) return;
    const int sid = ms.slot_t[t];
    float* conv_st = ms.slots[sid].conv_base + (int64_t)L * (int64_t)Spec::kGdnQkvLoc * 4;
    const float* w = (const float*)P.lay[0].conv + (size_t)c * 4u;
    float* h = conv_st + (size_t)c * 4u;
    const float x = qkv_t[(size_t)t * (size_t)Spec::kGdnQkvLoc + (size_t)c];
    const float s = conv4_dot_exact(w[0], h[0], w[1], h[1], w[2], h[2], w[3], x);
    h[0] = h[1]; h[1] = h[2]; h[2] = x;
    y_t[(size_t)t * (size_t)Spec::kGdnQkvLoc + (size_t)c] = silu_f(s);
}

static __device__ unsigned g_s50_gdn8_ms_done[kMaxBatchSlots * gx::kMaxLocVHeads];

// Parallel multi-slot 8-split 64-thread GDN SSM (`dim3(kLocVHeads, 8, T)`, 64 thr, 0 spills).
// Each `t = blockIdx.z` runs 1 independent step on its own `ms.slots[ms.slot_t[t]].ssm_base`,
// using per-(t, lv) claim/done atomic counter (zero arrival barriers, GUARDRAILS §1.3).
template <typename Spec>
__global__ void __launch_bounds__(64, 8)
k_gdn_ssm_split8_ms(Args P, MultiSlotDesc ms, int L, const float* __restrict__ z_t,
                    const float* __restrict__ y_t, float* __restrict__ ssm_o_t,
                    const float* __restrict__ bo_t, gxi::BlockQ8_1* __restrict__ ssm_o_q8) {
    GX_KACQ();
    static constexpr int HD = Spec::kGdnHeadDim;
    static constexpr int RN = 32;
    static constexpr int kKOff = Spec::kLocQkHeads * HD;
    static constexpr int kVOff = 2 * Spec::kLocQkHeads * HD;
    static_assert(HD == 128 && Spec::kLocVHeads <= gx::kMaxLocVHeads, "k_gdn_ssm_split8_ms geometry");

    const int lv    = (int)blockIdx.x;
    const int split = (int)blockIdx.y;  // 0..7
    const int t     = (int)blockIdx.z;  // 0..T-1
    const int lqh   = lv % Spec::kLocQkHeads;
    const int tid   = (int)threadIdx.x;  // 0..63
    const int wp    = tid >> 5;
    const int lane  = tid & 31;
    const int hww   = lane >> 4;
    const int hl    = lane & 15;
    const int hw    = wp * 2 + hww;
    const int col   = split * 16 + hl;
    const int r0    = hw * RN;

    const int sid = ms.slot_t[t];
    float* S = ms.slots[sid].ssm_base +
               ((int64_t)L * (int64_t)Spec::kLocVHeads + (int64_t)lv) * (int64_t)HD * (int64_t)HD;

    float sr[RN];
#pragma unroll
    for (int r = 0; r < RN; ++r) sr[r] = S[(size_t)(r0 + r) * (size_t)HD + (size_t)col];

    __shared__ float sk[HD];
    __shared__ float sq[HD];
    __shared__ float sm_k[64];
    __shared__ float sm_q[64];
    __shared__ float sb2[2];
    __shared__ float sh_kv[16];
    __shared__ float sh_out[16];

    const float* yt = y_t + (size_t)t * (size_t)Spec::kGdnQkvLoc;
    const float k0 = yt[kKOff + (size_t)lqh * HD + tid];
    const float k1 = yt[kKOff + (size_t)lqh * HD + tid + 64];
    const float q0 = yt[(size_t)lqh * HD + tid];
    const float q1 = yt[(size_t)lqh * HD + tid + 64];
    sm_k[tid] = mul_rn_f32(k0, k0) + mul_rn_f32(k1, k1);
    sm_q[tid] = mul_rn_f32(q0, q0) + mul_rn_f32(q1, q1);
    lds_barrier();
    {
        const float* sm = (wp == 0) ? sm_k : sm_q;
        float x = sm[lane] + sm[lane + 32];
        x += __shfl_down(x, 16, 32);
        x += __shfl_down(x,  8, 32);
        x += __shfl_down(x,  4, 32);
        x += __shfl_down(x,  2, 32);
        x += __shfl_down(x,  1, 32);
        if (lane == 0) sb2[wp] = rsqrtf(x + kRmsEps);
    }
    lds_barrier();
    const float rsk = sb2[0];
    const float rsq = sb2[1];
    sk[tid]      = k0 * rsk;
    sk[tid + 64] = k1 * rsk;
    sq[tid]      = q0 * rsq;
    sq[tid + 64] = q1 * rsq;
    lds_barrier();

    const float beta = bo_t[(size_t)t * (size_t)Spec::kEmbd + (size_t)lv];
    const float g    = __expf(bo_t[(size_t)t * (size_t)Spec::kEmbd + (size_t)Spec::kLocVHeads + (size_t)lv]);

    if (wp == 0) {
        float a0 = 0.0f;
        if (hww == 0) {
#pragma unroll
            for (int r = 0; r < RN; ++r) a0 = fmaf(sr[r], sk[r], a0);
        }
        const float from0 = __shfl_up(a0, 16, 32);
        if (hww == 1) {
            float a1 = from0;
#pragma unroll
            for (int r = 0; r < RN; ++r) a1 = fmaf(sr[r], sk[32 + r], a1);
            sh_kv[hl] = a1;
        }
    }
    lds_barrier();
    if (wp == 1) {
        float a2 = 0.0f;
        if (hww == 0) {
            a2 = sh_kv[hl];
#pragma unroll
            for (int r = 0; r < RN; ++r) a2 = fmaf(sr[r], sk[64 + r], a2);
        }
        const float from2 = __shfl_up(a2, 16, 32);
        if (hww == 1) {
            float a3 = from2;
#pragma unroll
            for (int r = 0; r < RN; ++r) a3 = fmaf(sr[r], sk[96 + r], a3);
            sh_kv[hl] = a3;
        }
    }
    lds_barrier();
    const float kv = sh_kv[hl];
    const float delta = (yt[kVOff + (size_t)lv * HD + (size_t)col] - g * kv) * beta;

#pragma unroll
    for (int r = 0; r < RN; ++r) sr[r] = fmaf(g, sr[r], sk[r0 + r] * delta);

    if (wp == 0) {
        float a0 = 0.0f;
        if (hww == 0) {
#pragma unroll
            for (int r = 0; r < RN; ++r) a0 = fmaf(sr[r], sq[r], a0);
        }
        const float from0 = __shfl_up(a0, 16, 32);
        if (hww == 1) {
            float a1 = from0;
#pragma unroll
            for (int r = 0; r < RN; ++r) a1 = fmaf(sr[r], sq[32 + r], a1);
            sh_out[hl] = a1;
        }
    }
    lds_barrier();
    if (wp == 1) {
        float a2 = 0.0f;
        if (hww == 0) {
            a2 = sh_out[hl];
#pragma unroll
            for (int r = 0; r < RN; ++r) a2 = fmaf(sr[r], sq[64 + r], a2);
        }
        const float from2 = __shfl_up(a2, 16, 32);
        if (hww == 1) {
            float a3 = from2;
#pragma unroll
            for (int r = 0; r < RN; ++r) a3 = fmaf(sr[r], sq[96 + r], a3);
            ssm_o_t[(size_t)t * (size_t)Spec::kGdnGateLoc + (size_t)lv * HD + (size_t)col] =
                a3 * rsqrtf((float)HD);
        }
    }

#pragma unroll
    for (int r = 0; r < RN; ++r) S[(size_t)(r0 + r) * (size_t)HD + (size_t)col] = sr[r];

    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
    __syncthreads();
    __shared__ int sh_last;
    const int done_idx = t * gx::kMaxLocVHeads + lv;
    if (tid == 0) {
        const unsigned prev = __hip_atomic_fetch_add(&g_s50_gdn8_ms_done[done_idx], 1u,
                                                     __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
        if (prev == 7u) {
            __hip_atomic_store(&g_s50_gdn8_ms_done[done_idx], 0u, __ATOMIC_RELEASE,
                               __HIP_MEMORY_SCOPE_AGENT);
            sh_last = 1;
        } else {
            sh_last = 0;
        }
    }
    __syncthreads();
    if (!sh_last) return;
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");

    const float* vh = (const float*)P.lay[0].ssm_norm;
    const size_t off = (size_t)t * (size_t)Spec::kGdnGateLoc + (size_t)lv * HD;
    const float o0 = ssm_o_t[off + tid];
    const float o1 = ssm_o_t[off + tid + 64];
    sm_k[tid] = mul_rn_f32(o0, o0) + mul_rn_f32(o1, o1);
    lds_barrier();
    if (wp == 0) {
        float x = sm_k[lane] + sm_k[lane + 32];
        x += __shfl_down(x, 16, 32);
        x += __shfl_down(x,  8, 32);
        x += __shfl_down(x,  4, 32);
        x += __shfl_down(x,  2, 32);
        x += __shfl_down(x,  1, 32);
        if (lane == 0) sb2[1] = rsqrtf(x / (float)HD + kRmsEps);
    }
    lds_barrier();
    const float r = sb2[1];
    const float so0 = o0 * r * vh[tid]      * sigm_f(z_t[off + tid]);
    const float so1 = o1 * r * vh[tid + 64] * sigm_f(z_t[off + tid + 64]);
    ssm_o_t[off + tid]      = so0;
    ssm_o_t[off + tid + 64] = so1;
    if (ssm_o_q8) {
        gxi::ibq_make_reg_warp(so0, ssm_o_q8 + ((off + tid) >> 5), lane);
        gxi::ibq_make_reg_warp(so1, ssm_o_q8 + ((off + tid + 64) >> 5), lane);
    }
}

// Parallel multi-slot 16-split NH=4 QSA Attention (`dim3(16, kHGrps * kLocKvHeads, T)`, 256 thr).
// Block-uniform slot KV base pointers live in SGPRs (0 extra VGPRs, 0 spills, 6.6 KB LDS).
// 0-ULP bit-identical to `k_qsa_attn_gqa8_s50` on both GQA-8 (35B TP=2/TP=1) and GQA-12 (QFN).
template <typename Spec>
__global__ void __launch_bounds__(256, 4)
k_qsa_attn_gqa8_ms(Args P, MultiSlotDesc ms, int ql, const float* __restrict__ qg_t,
                   const int* __restrict__ pos_t, const int* __restrict__ sel_base,
                   const int* __restrict__ nsel_t, int sel_stride, float* __restrict__ part_base) {
    GX_KACQ();
    static constexpr int HD = Spec::kQsaHeadDim;
    static constexpr int NH = 4;
    static constexpr int kHGrps = Spec::kGqaRatio / NH;
    static constexpr int kChunk = 128;
    static_assert(HD == 256 && (Spec::kGqaRatio == 8 || Spec::kGqaRatio == 12) && Spec::kLocKvHeads <= 2,
                  "k_qsa_attn_gqa8_ms expects GQA-8 or GQA-12");

    const int si    = (int)blockIdx.x;
    const int by    = (int)blockIdx.y;
    const int kvh   = (kHGrps == 2) ? (by >> 1) : (by / kHGrps);
    const int hgrp  = (kHGrps == 2) ? (by & 1)  : (by - kvh * kHGrps);
    const int t     = (int)blockIdx.z;
    const int hbase = kvh * Spec::kGqaRatio + hgrp * NH;
    const int tid   = (int)threadIdx.x;
    const int wid   = tid >> 5;
    const int lane  = tid & 31;
    const int grp   = tid >> 6;

    const int nsel   = (nsel_t != nullptr) ? nsel_t[t] : -1;
    const int sparse = (nsel > 0) ? 1 : 0;
    const int n      = sparse ? nsel : (pos_t[t] + 1);
    const int* sel   = sparse ? (sel_base + (size_t)t * (size_t)sel_stride) : nullptr;
    const int span   = (n + kS50QsaSplits - 1) / kS50QsaSplits;
    const int n_act  = (n + span - 1) / span;
    const int s0     = si * span;
    const float* qg  = qg_t + (size_t)t * (size_t)Spec::kQsaQLoc;
    float* tpart     = part_base + (size_t)t * (size_t)Spec::kLocQHeads * (size_t)kS50QsaSplits * (size_t)(2 + HD);

    if (si >= n_act) {
#pragma unroll
        for (int h = 0; h < NH; ++h) {
            float* p = tpart + ((size_t)(hbase + h) * (size_t)kS50QsaSplits + (size_t)si) * (2 + HD);
            p[2 + tid] = 0.0f;
            if (tid == 0) { p[0] = -1e30f; p[1] = 0.0f; }
        }
        return;
    }

    // Resolve this slot's QSA layer pointers once per block (uniform -> SGPRs, 0 VGPR overhead).
    const int sid = ms.slot_t[t];
    const SlotDevState& st = ms.slots[sid];
    const int kh = (kLocKvHeads == 1) ? 0 : kvh;
    const size_t kcs = kv_code_stride(P.kv_i8);
    const size_t ksh = kv_sc_halves(P.kv_i8);
    const int64_t l_fp16 = (int64_t)ql * (int64_t)kKvSlotElems;
    const int64_t sl = (int64_t)ql * (int64_t)P.kv_res * (int64_t)kLocKvHeads;
    const int64_t hl = (int64_t)ql * (int64_t)(P.kv_max - P.kv_res) * (int64_t)kLocKvHeads;
    const __half* s_kc  = st.kc  ? (st.kc  + l_fp16) : nullptr;
    const __half* s_vc  = st.vc  ? (st.vc  + l_fp16) : nullptr;
    const int8_t* s_k8  = st.k8  ? (st.k8  + sl * (int64_t)kcs) : nullptr;
    const int8_t* s_v8  = st.v8  ? (st.v8  + sl * (int64_t)kcs) : nullptr;
    const __half* s_ks  = st.ks  ? (st.ks  + sl * (int64_t)ksh) : nullptr;
    const __half* s_vs  = st.vs  ? (st.vs  + sl * (int64_t)ksh) : nullptr;
    const int8_t* s_k8h = st.k8h ? (st.k8h + hl * (int64_t)kcs) : nullptr;
    const int8_t* s_v8h = st.v8h ? (st.v8h + hl * (int64_t)kcs) : nullptr;
    const __half* s_ksh = st.ksh ? (st.ksh + hl * (int64_t)ksh) : nullptr;
    const __half* s_vsh = st.vsh ? (st.vsh + hl * (int64_t)ksh) : nullptr;
    const size_t fp16_hb = (size_t)kv_fp16_head(P, kvh) * (size_t)kMaxPos;

    auto ms_k8 = [&](int cell) -> const int8_t* {
        return (cell < P.kv_res)
            ? (s_k8  + ((size_t)cell * (size_t)kLocKvHeads + (size_t)kh) * kcs)
            : (s_k8h + ((size_t)(cell - P.kv_res) * (size_t)kLocKvHeads + (size_t)kh) * kcs);
    };
    auto ms_v8 = [&](int cell) -> const int8_t* {
        return (cell < P.kv_res)
            ? (s_v8  + ((size_t)cell * (size_t)kLocKvHeads + (size_t)kh) * kcs)
            : (s_v8h + ((size_t)(cell - P.kv_res) * (size_t)kLocKvHeads + (size_t)kh) * kcs);
    };
    auto ms_ksp = [&](int cell) -> const __half* {
        return (cell < P.kv_res)
            ? (s_ks  + ((size_t)cell * (size_t)kLocKvHeads + (size_t)kh) * ksh)
            : (s_ksh + ((size_t)(cell - P.kv_res) * (size_t)kLocKvHeads + (size_t)kh) * ksh);
    };
    auto ms_vsp = [&](int cell) -> const __half* {
        return (cell < P.kv_res)
            ? (s_vs  + ((size_t)cell * (size_t)kLocKvHeads + (size_t)kh) * ksh)
            : (s_vsh + ((size_t)(cell - P.kv_res) * (size_t)kLocKvHeads + (size_t)kh) * ksh);
    };

    __shared__ __align__(16) float sq[NH][HD];
    __shared__ float sp[NH][kChunk];
    __shared__ int   scell[kChunk];
    __shared__ float sh_m[NH];
    __shared__ float sh_l[NH];
    __shared__ float sh_alpha[NH];
    float (*const spt)[NH] = reinterpret_cast<float (*)[NH]>(&sq[0][0]);

    const int s1 = min(n, s0 + span);
    float acc[NH];
#pragma unroll
    for (int h = 0; h < NH; ++h) acc[h] = 0.0f;
    if (tid < NH) {
        sh_m[tid] = -1e30f;
        sh_l[tid] = 0.0f;
    }

    auto load_k_elem = [&](int cell, int d) -> float {
        if (P.kv_i8 == 0) {
            return __half2float(s_kc[(fp16_hb + (size_t)cell) * HD + (size_t)d]);
        } else if constexpr (kAllowNvfp4Kv) {
            if (P.kv_i8 == 2) return kv4_elem_at(ms_k8(cell), ms_ksp(cell), d);
        }
        return __half2float(ms_ksp(cell)[d >> 6]) * (float)ms_k8(cell)[d];
    };
    auto load_v_elem = [&](int cell, int d) -> float {
        if (P.kv_i8 == 0) {
            return __half2float(s_vc[(fp16_hb + (size_t)cell) * HD + (size_t)d]);
        } else if constexpr (kAllowNvfp4Kv) {
            if (P.kv_i8 == 2) return kv4_elem_at(ms_v8(cell), ms_vsp(cell), d);
        }
        return __half2float(ms_vsp(cell)[grp]) * (float)ms_v8(cell)[d];
    };

    for (int t0 = s0; t0 < s1; t0 += kChunk) {
        const int cnt = min(kChunk, s1 - t0);

#pragma unroll
        for (int h = 0; h < NH; ++h) {
            sq[h][tid] = qg[(size_t)(hbase + h) * (2 * HD) + (size_t)tid];
        }
        if (tid < cnt) scell[tid] = sparse ? sel[t0 + tid] : (t0 + tid);
        lds_barrier();

        for (int c0 = 0; c0 < cnt; c0 += 16) {
            const int ca = c0 + wid;
            const int cb = c0 + wid + 8;
            if (cb < cnt) {
                const int cell_a = scell[ca];
                const int cell_b = scell[cb];
                float ka[8], kb[8];
                if (P.kv_i8 == 1) {
                    const int8_t* kpa = ms_k8(cell_a);
                    const int8_t* kpb = ms_k8(cell_b);
                    const __half* ksa = ms_ksp(cell_a);
                    const __half* ksb = ms_ksp(cell_b);
                    const float sa0 = __half2float(ksa[0]), sa1 = __half2float(ksa[1]);
                    const float sa2 = __half2float(ksa[2]), sa3 = __half2float(ksa[3]);
                    const float sb0 = __half2float(ksb[0]), sb1 = __half2float(ksb[1]);
                    const float sb2 = __half2float(ksb[2]), sb3 = __half2float(ksb[3]);
                    ka[0] = sa0 * (float)kpa[lane +   0]; kb[0] = sb0 * (float)kpb[lane +   0];
                    ka[1] = sa0 * (float)kpa[lane +  32]; kb[1] = sb0 * (float)kpb[lane +  32];
                    ka[2] = sa1 * (float)kpa[lane +  64]; kb[2] = sb1 * (float)kpb[lane +  64];
                    ka[3] = sa1 * (float)kpa[lane +  96]; kb[3] = sb1 * (float)kpb[lane +  96];
                    ka[4] = sa2 * (float)kpa[lane + 128]; kb[4] = sb2 * (float)kpb[lane + 128];
                    ka[5] = sa2 * (float)kpa[lane + 160]; kb[5] = sb2 * (float)kpb[lane + 160];
                    ka[6] = sa3 * (float)kpa[lane + 192]; kb[6] = sb3 * (float)kpb[lane + 192];
                    ka[7] = sa3 * (float)kpa[lane + 224]; kb[7] = sb3 * (float)kpb[lane + 224];
                } else {
#pragma unroll
                    for (int u = 0; u < 8; ++u) {
                        ka[u] = load_k_elem(cell_a, (u << 5) + lane);
                        kb[u] = load_k_elem(cell_b, (u << 5) + lane);
                    }
                }
#pragma unroll
                for (int h = 0; h < NH; ++h) {
                    float da = 0.0f, db = 0.0f;
#pragma unroll
                    for (int u = 0; u < 8; ++u) {
                        const float qv = sq[h][(u << 5) + lane];
                        da = fmaf(qv, ka[u], da);
                        db = fmaf(qv, kb[u], db);
                    }
#pragma unroll
                    for (int off = 16; off > 0; off >>= 1) {
                        da += __shfl_down(da, off);
                        db += __shfl_down(db, off);
                    }
                    if (lane == 0) {
                        sp[h][ca] = da * 0.0625f;
                        sp[h][cb] = db * 0.0625f;
                    }
                }
            } else if (ca < cnt) {
                const int cell_a = scell[ca];
                float ka[8];
                if (P.kv_i8 == 1) {
                    const int8_t* kpa = ms_k8(cell_a);
                    const __half* ksa = ms_ksp(cell_a);
                    const float sa0 = __half2float(ksa[0]), sa1 = __half2float(ksa[1]);
                    const float sa2 = __half2float(ksa[2]), sa3 = __half2float(ksa[3]);
                    ka[0] = sa0 * (float)kpa[lane +   0]; ka[1] = sa0 * (float)kpa[lane +  32];
                    ka[2] = sa1 * (float)kpa[lane +  64]; ka[3] = sa1 * (float)kpa[lane +  96];
                    ka[4] = sa2 * (float)kpa[lane + 128]; ka[5] = sa2 * (float)kpa[lane + 160];
                    ka[6] = sa3 * (float)kpa[lane + 192]; ka[7] = sa3 * (float)kpa[lane + 224];
                } else {
#pragma unroll
                    for (int u = 0; u < 8; ++u) ka[u] = load_k_elem(cell_a, (u << 5) + lane);
                }
#pragma unroll
                for (int h = 0; h < NH; ++h) {
                    float da = 0.0f;
#pragma unroll
                    for (int u = 0; u < 8; ++u) da = fmaf(sq[h][(u << 5) + lane], ka[u], da);
#pragma unroll
                    for (int off = 16; off > 0; off >>= 1) da += __shfl_down(da, off);
                    if (lane == 0) sp[h][ca] = da * 0.0625f;
                }
            }
        }
        lds_barrier();

        if (wid < NH) {
            const int h = wid;
            const float s0v = (lane +  0 < cnt) ? sp[h][lane +  0] : -1e30f;
            const float s1v = (lane + 32 < cnt) ? sp[h][lane + 32] : -1e30f;
            const float s2v = (lane + 64 < cnt) ? sp[h][lane + 64] : -1e30f;
            const float s3v = (lane + 96 < cnt) ? sp[h][lane + 96] : -1e30f;
            float tmax = fmaxf(fmaxf(s0v, s1v), fmaxf(s2v, s3v));
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) tmax = fmaxf(tmax, __shfl_xor(tmax, off));
            const float mold  = sh_m[h];
            const float mnew  = fmaxf(mold, tmax);
            const float alpha = (t0 == s0) ? 0.0f : __expf(mold - mnew);
            const float e0 = (lane +  0 < cnt) ? __expf(s0v - mnew) : 0.0f;
            const float e1 = (lane + 32 < cnt) ? __expf(s1v - mnew) : 0.0f;
            const float e2 = (lane + 64 < cnt) ? __expf(s2v - mnew) : 0.0f;
            const float e3 = (lane + 96 < cnt) ? __expf(s3v - mnew) : 0.0f;
            float sum0 = e0, sum1 = e1, sum2 = e2, sum3 = e3;
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                sum0 += __shfl_xor(sum0, off);
                sum1 += __shfl_xor(sum1, off);
                sum2 += __shfl_xor(sum2, off);
                sum3 += __shfl_xor(sum3, off);
            }
            const float tsum = (((sum0 + sum1) + sum2) + sum3);
            if (lane +  0 < cnt) spt[lane +  0][h] = e0;
            if (lane + 32 < cnt) spt[lane + 32][h] = e1;
            if (lane + 64 < cnt) spt[lane + 64][h] = e2;
            if (lane + 96 < cnt) spt[lane + 96][h] = e3;
            if (lane == 0) {
                sh_m[h] = mnew;
                sh_l[h] = sh_l[h] * alpha + tsum;
                sh_alpha[h] = alpha;
            }
        }
        lds_barrier();

        if (t0 > s0) {
#pragma unroll
            for (int h = 0; h < NH; ++h) acc[h] *= sh_alpha[h];
        }

        int c0 = 0;
        for (; c0 + 16 <= cnt; c0 += 16) {
            float vv[16];
            if (P.kv_i8 == 1) {
#pragma unroll
                for (int j = 0; j < 16; ++j) {
                    const int cell = scell[c0 + j];
                    vv[j] = __half2float(ms_vsp(cell)[grp]) * (float)ms_v8(cell)[tid];
                }
            } else {
#pragma unroll
                for (int j = 0; j < 16; ++j) vv[j] = load_v_elem(scell[c0 + j], tid);
            }
#pragma unroll
            for (int j = 0; j < 16; ++j) {
                const float v = vv[j];
                const float4 w0 = *(const float4*)(&spt[c0 + j][0]);
                acc[0] = fmaf(w0.x, v, acc[0]);
                acc[1] = fmaf(w0.y, v, acc[1]);
                acc[2] = fmaf(w0.z, v, acc[2]);
                acc[3] = fmaf(w0.w, v, acc[3]);
            }
        }
        for (int c = c0; c < cnt; ++c) {
            const float v = (P.kv_i8 == 1)
                ? (__half2float(ms_vsp(scell[c])[grp]) * (float)ms_v8(scell[c])[tid])
                : load_v_elem(scell[c], tid);
            const float4 w0 = *(const float4*)(&spt[c][0]);
            acc[0] = fmaf(w0.x, v, acc[0]);
            acc[1] = fmaf(w0.y, v, acc[1]);
            acc[2] = fmaf(w0.z, v, acc[2]);
            acc[3] = fmaf(w0.w, v, acc[3]);
        }
        if (t0 + kChunk < s1) lds_barrier();
    }

#pragma unroll
    for (int h = 0; h < NH; ++h) {
        float* p = tpart + ((size_t)(hbase + h) * (size_t)kS50QsaSplits + (size_t)si) * (2 + HD);
        if (tid == 0) { p[0] = sh_m[h]; p[1] = sh_l[h]; }
        p[2 + tid] = acc[h];
    }
}

template <typename Spec>
static inline bool launch_qsa_attn_gqa8_ms(const Args& P, const MultiSlotDesc& ms, int ql, int T,
                                           const float* qg_t, const int* pos_t,
                                           const int* sel_base, const int* nsel_t, int sel_stride,
                                           float* part_base, float* attn_o_t,
                                           gxi::BlockQ8_1* attn_o_q8, hipStream_t s) {
    if constexpr (Spec::kQsaHeadDim == 256 &&
                  (Spec::kGqaRatio == 8 || Spec::kGqaRatio == 12) && Spec::kLocKvHeads <= 2) {
        if (!qg_t || !pos_t || !part_base || !attn_o_t || T < 1 || T > kMaxBatchSlots) return false;
        const dim3 grid(kS50QsaSplits, (Spec::kGqaRatio / 4) * Spec::kLocKvHeads, T);
        k_qsa_attn_gqa8_ms<Spec><<<grid, 256, 0, s>>>(
            P, ms, ql, qg_t, pos_t, sel_base, nsel_t, sel_stride, part_base);
        k_qsa_attn_merge_s50<Spec><<<dim3(Spec::kLocQHeads, T), 256, 0, s>>>(
            part_base, qg_t, attn_o_t, attn_o_q8);
        return true;
    }
    (void)P; (void)ms; (void)ql; (void)T; (void)qg_t; (void)pos_t; (void)sel_base; (void)nsel_t;
    (void)sel_stride; (void)part_base; (void)attn_o_t; (void)attn_o_q8; (void)s;
    return false;
}

}  // namespace s50_fast
