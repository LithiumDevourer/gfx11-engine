// src/kernels/qsa_exact_prefilter_v055.hip — gfx11-engine v0.5.5 Track P2:
// 0-ULP Analytical Error-Bounded QSA Indexer Suite
//   1. QSA_QUAD      (`GX_V055_QSA_QUAD`,      >= 32K ctx): NQ_MAX = 16 (DDTree B=16) & 32 (Dense/CB),
//                    QG[8]={0,16,8,24,4,20,12,28}, 4 lanes/block x 8 blocks/Wave32, xor 2/1 quad
//                    shuffles, <= 16 KiB LDS, dead-key tail loop `for (qi = slot; qi < nq; qi += 8)`,
//                    0 spills, 100% GX_KACQ(), 0-ULP exact FP32 scores -> feeds T1b GVR.
//   2. QSA_DPF       (`GX_V055_QSA_DPF`,       >= 96K ctx): 144 B/block INT8 shadow buffer (auto-disabled
//                    when free_vram < 512 MiB), inline asm `v_dot4_i32_i8` (GUARDRAILS §1.8), dual
//                    `min(box, cs)` proven analytical error bound E(q, b), NaN-safe `!(hi < sL[qi])`,
//                    multi-CTA `list_mc` survivor collector, exact FP32 production rescore + GVR-order
//                    exact selector, `ctl[kCtlW]` reset on request start / rewind / epoch change.
//   3. QSA_PREFILTER (`GX_V055_QSA_PREFILTER`, >= 192K ctx): 1-WMMA FP16 approx (`<= 32 KiB` LDS @ QT=2)
//                    + Cauchy-Schwarz error bound (`C1=1.1e-3, C2=3.5e-7`, `>= 65000 -> +inf`) +
//                    2x 12-bit radix L(q) + exact FP32 production rescore + exact two-run selector.
//
// Standing Invariants (`GUARDRAILS.md` & `gfx11_v055_polish_roadmap.md`):
//   - Clean-room MIT distillation from nicejunjie/Strata-rdna3 @ f37edc6; ZERO Pyroclast.
//   - ALL env flags default OFF (= 0) until desktop-rig certified.
//   - 0 B added to `gx::tp2::Args` (`sizeof(Args) == 1120 && alignof(Args) == 8` intact).
//   - 100% `GX_KACQ()` on every `__global__` kernel, 0 grid barriers, 0 spills, 0 priv,
//     `max_lds <= 32,768 B`, 0 `AMDGPUPromoteAlloca`, zero pageable D2H transfers.
//   - Preserves `g_mrope_dev.delta` (`§3.21`) in upstream Q/K prep and separate `w_max`/`w_sum` (`§3.5`).
//   - Dual-mode header: pure C++20 reference math & bound helpers compile without HIP so
//     `tests/host_unit_v055_p2_qsa_bound.cpp` exercises the exact same formulas and constants.
#pragma once

#define GX_V055_QSA_EXACT_LOADED 1

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <vector>

#if defined(__HIPCC__)
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#endif

#ifndef GX_V055_HD
#if defined(__HIPCC__)
#define GX_V055_HD __host__ __device__ __forceinline__
#else
#define GX_V055_HD inline
#endif
#endif

#ifndef GX_KACQ
#define GX_KACQ() do {} while (0)
#endif

namespace gx {
namespace v055_qsa {

// ============================================================================
// Common QSA Indexer Geometry & Threshold Constants
// ============================================================================
static constexpr int kIdxH = 4;
static constexpr int kIdxD = 128;
static constexpr int kIdxR = 4;                  // block-4 pooling (cells per block)
static constexpr int kIdxDefaultWidth = 2051;    // default QSA sparse selection width

static constexpr int kQuadMinBlocks = 8192;      // >= 32K ctx (32768 / 4)
static constexpr int kDpfMinBlocks = 24576;      // >= 96K ctx (98304 / 4)
static constexpr int kPrefilterMinBlocks = 49152;// >= 192K ctx (196608 / 4)

static constexpr size_t kDpfMinFreeVramBytes = 512ull * 1024ull * 1024ull;  // 512 MiB floor

// Analytical Cauchy-Schwarz prefilter constants (Strata-rdna3 qsa_select.cu:2978)
static constexpr float kPfC1 = 1.1e-3f;
static constexpr float kPfC2 = 3.5e-7f;
static constexpr float kPfNormLimit = 65000.0f;

// DPF shadow row & control layout
static constexpr int kDpfSrow = 144;             // 128 B int8 codes + float2{s_b,l1} + float2{r2u,c2u}
static constexpr int kDpfCtlW = 0;               // watermark: first unconverted shadow block
static constexpr int kDpfCtlCnt = 1;             // survivor list count
static constexpr int kDpfCtlSeen = 2;            // last seen epoch
static constexpr int kDpfCtlWords = 4;           // 16 B aligned device control block

static constexpr int kDpfHb = 65536;             // 16-bit top-of-ordkey histogram bins
static constexpr int kDpfCt = 256;               // mark CTA threads (= blocks per mark CTA)
static constexpr int kDpfLc = 256;               // list_mc CTA threads (= bit-words per list CTA)
static constexpr int kDpfLmw = kDpfCt / 32;      // 8 bit-words per mark CTA
static constexpr int kDpfMaxNq = 32;             // maximum decode/tree batch size
static constexpr int kDpfMaxQp = kDpfMaxNq * kIdxH;
static constexpr int kDpfCcap = 2048;            // LDS kept-candidate cap (16 KiB cb+ck)

// Offsets inside the unified device `L_buf` (sized for up to NQ_MAX = 32 -> 4,800 floats = 19.2 KiB)
static constexpr int kDpfOffL   = 0;
static constexpr int kDpfOffQd  = kDpfMaxNq;                                 // 32
static constexpr int kDpfOffSA  = kDpfOffQd + kDpfMaxQp * (kIdxD / 4);       // 32 + 4096 = 4128
static constexpr int kDpfOffSB  = kDpfOffSA + kDpfMaxQp;                     // 4256
static constexpr int kDpfOffSS  = kDpfOffSB + kDpfMaxQp;                     // 4384
static constexpr int kDpfOffQ2  = kDpfOffSS + kDpfMaxQp;                     // 4512
static constexpr int kDpfOffET  = kDpfOffQ2 + kDpfMaxQp;                     // 4640
static constexpr int kDpfOffBad = kDpfOffET + kDpfMaxQp;                     // 4768
static constexpr int kDpfLBufFloats = kDpfOffBad + kDpfMaxNq;                // 4800

static constexpr int kPfSub = 256;               // prefill queries per sub-pass (16 groups of 16)
static constexpr int kPfNg = kPfSub / 16;        // 16 query groups per sub-pass
static constexpr int kPfIter = 4;                // blocks-tile iterations per approx CTA
static constexpr int kPfNw = 8;                  // waves per approx CTA (256 threads)

// Empty sentinel tree metadata for non-tree template instantiations
struct V055NullTreeMeta {
    int32_t B;
    int32_t max_depth;
    int32_t n_spines;
    int32_t pos0;
    int16_t par[32];
    int16_t depth[32];
    uint32_t anc_mask[32];
    int8_t gdn_src[32];
    int8_t gdn_dst[32];
    int8_t anc_slot[32][16];
    int8_t blk_node[32][5];
};

// ============================================================================
// Runtime Environment Toggles
//   - GX_V055_QSA_QUAD:      default OFF (0) — opt-in only (v0.6.0-rc2 F1): v055_quad_score uses a
//                            4-lane permuted quad binary tree vs k_idx_score_fast / k_idx_score_fast_b's
//                            128-step sequential ascending FMA loop, causing rank-513/514 boundary swaps
//                            (~1/2400 queries) on --ddtree at >= 32K ctx (`k_idx_score_dyntree_v045`
//                            already runs the exact 128-step ascending FMA loop for 0-ULP parity).
//   - GX_V055_QSA_DPF:       default OFF (0) — opt-in (neutral vs QUAD=1 at 128K/512K)
//   - GX_V055_QSA_PREFILTER: default OFF (0) — opt-in (D69: -6..-11% on 512K/950K WMMA prefill)
// ============================================================================
inline int quad_env_mode() {
    static const int v = []() {
        const char* e = std::getenv("GX_V055_QSA_QUAD");
        return (e && *e) ? std::atoi(e) : 0;
    }();
    return v;
}

inline int dpf_env_mode() {
    static const int v = []() {
        const char* e = std::getenv("GX_V055_QSA_DPF");
        return (e && *e) ? std::atoi(e) : 0;
    }();
    return v;
}

inline int prefilter_env_mode() {
    static const int v = []() {
        const char* e = std::getenv("GX_V055_QSA_PREFILTER");
        return (e && *e) ? std::atoi(e) : 0;
    }();
    return v;
}

inline int quad_grid_override() {
    static const int v = []() {
        const char* e = std::getenv("GX_V055_QSA_QUAD_GRID");
        const int g = (e && *e) ? std::atoi(e) : 384;
        return (g >= 1 && g <= 4096) ? g : 384;
    }();
    return v;
}

inline int prefilter_qt_override() {
    static const int v = []() {
        const char* e = std::getenv("GX_V055_QSA_PREFILTER_QT");
        const int qt = (e && *e) ? std::atoi(e) : 2;
        return (qt == 1) ? 1 : 2;
    }();
    return v;
}

inline int prefilter_min_blocks() {
    static const int v = []() {
        const char* e = std::getenv("GX_V055_QSA_PREFILTER_MIN");
        return (e && *e) ? std::atoi(e) : kPrefilterMinBlocks;
    }();
    return v;
}

inline bool quad_enabled(int nb_est) {
    const int m = quad_env_mode();
    if (m <= 0) return false;
    if (m >= 2) return true;
    return nb_est >= kQuadMinBlocks;
}

inline bool dpf_enabled(int nb_est) {
    const int m = dpf_env_mode();
    if (m <= 0) return false;
    if (m >= 2) return true;
    return nb_est >= kDpfMinBlocks;
}

inline bool prefilter_enabled(int nb_est) {
    const int m = prefilter_env_mode();
    if (m <= 0) return false;
    if (m >= 2) return true;
    return nb_est >= prefilter_min_blocks();
}

// ============================================================================
// Pure C++20 + Device Shared IEEE-754 Order Keys & Analytical Error Bounds
// ============================================================================
GX_V055_HD uint32_t v055_f32_to_u32(float f) {
#if defined(__HIP_DEVICE_COMPILE__)
    return __float_as_uint(f);
#else
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    return u;
#endif
}

GX_V055_HD float v055_u32_to_f32(uint32_t u) {
#if defined(__HIP_DEVICE_COMPILE__)
    return __uint_as_float(u);
#else
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
#endif
}

// Exact mirror of `gx::tp2::idx_ordkey` (`tp2_fast_decode.hip:283`)
GX_V055_HD uint32_t v055_ordkey(float s) {
    const uint32_t b = v055_f32_to_u32(s);
    return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}

GX_V055_HD float v055_okey_inv(uint32_t k) {
    const uint32_t u = (k & 0x80000000u) ? (k & 0x7fffffffu) : ~k;
    return v055_u32_to_f32(u);
}

// Safe lower-edge inversion: prevents `-inf` bin truncation (`0x007f0000` -> `-NaN`)
// and maps any NaN / `-inf` boundary to `-inf` so `!(hi < L)` never drops a valid block.
GX_V055_HD float v055_safe_lower_edge_from_key(uint32_t key_lo) {
    if (key_lo <= 0x007fffffu) return -std::numeric_limits<float>::infinity();
    const float v = v055_okey_inv(key_lo);
    return std::isnan(v) ? -std::numeric_limits<float>::infinity() : v;
}

// Safe order key for lower-bound histogramming (`lo = s~ - E`): maps NaN -> `-inf`
// so `(+inf) - (+inf) = NaN` never lands in the top bin and inflates `L(q)`.
GX_V055_HD uint32_t v055_lo_ordkey(float lo) {
    const float safe_lo = std::isnan(lo) ? -std::numeric_limits<float>::infinity() : lo;
    return v055_ordkey(safe_lo);
}

// Analytical Cauchy-Schwarz prefilter error bound (C1=1.1e-3, C2=3.5e-7, >=65000 -> +inf)
GX_V055_HD float v055_pf_ebound(float qn0, float qn1, float qn2, float qn3, float knb) {
    if (!(knb < kPfNormLimit)) return std::numeric_limits<float>::infinity();
    if (!(qn0 < kPfNormLimit) || !(qn1 < kPfNormLimit) ||
        !(qn2 < kPfNormLimit) || !(qn3 < kPfNormLimit)) {
        return std::numeric_limits<float>::infinity();
    }
    float e = 1e-30f;
    e += kPfC1 * qn0 * knb + kPfC2 * (qn0 + knb);
    e += kPfC1 * qn1 * knb + kPfC2 * (qn1 + knb);
    e += kPfC1 * qn2 * knb + kPfC2 * (qn2 + knb);
    e += kPfC1 * qn3 * knb + kPfC2 * (qn3 + knb);
    return e;
}

// Dual analytical DPF per-head error bound: min(box, cs) + 1e-6 * |a| (NaN-preserving!)
GX_V055_HD float v055_dpf_head_ebound(float sb, float l1, float r2b, float c2b,
                                      float sA, float sB, float sQ2, float sET,
                                      float a_val) {
    const float box = sb * (sA + sB * l1);
    const float cs = sQ2 * r2b + sb * sET * c2b + 8e-6f * sQ2 * (sb * c2b + r2b);
    // If sb is NaN, `box` is NaN -> `cs < box` is false -> returns NaN -> `!(hi < L)` is true!
    return (cs < box ? cs : box) + 1e-6f * std::fabs(a_val);
}

// Final NaN-safe DPF upper bound & survivor predicate
GX_V055_HD float v055_dpf_hi(float sapx, float e_sum) {
    return sapx + (1.001f * e_sum + 1e-6f * sapx + 1e-30f);
}

GX_V055_HD bool v055_dpf_is_survivor(float hi, float L_thr) {
    return !(hi < L_thr);
}

// Locked FMA 4-element partial dot matching GPU & host (`0-ULP` across x86-64-v3 & gfx1100)
GX_V055_HD float v055_quad_part4(float k0, float k1, float k2, float k3,
                                 float q0, float q1, float q2, float q3) {
    float s = k0 * q0;
    s = std::fma(k1, q1, s);
    s = std::fma(k2, q2, s);
    s = std::fma(k3, q3, s);
    return s;
}

// Host exact quad-tree reference score (identical FP32 tree to GPU `quad_score` / `QG[8]`)
inline float v055_quad_score_host(const float* k128, const float* q512) {
    static constexpr int QG[8] = {0, 16, 8, 24, 4, 20, 12, 28};
    float score = 0.0f;
    for (int h = 0; h < kIdxH; ++h) {
        const float* qh = q512 + h * kIdxD;
        float c[4];
        for (int j4 = 0; j4 < 4; ++j4) {
            float p[8];
            for (int m = 0; m < 8; ++m) {
                const int s = (j4 + QG[m]) * 4;
                p[m] = v055_quad_part4(k128[s + 0], k128[s + 1], k128[s + 2], k128[s + 3],
                                       qh[s + 0], qh[s + 1], qh[s + 2], qh[s + 3]);
            }
            c[j4] = ((p[0] + p[1]) + (p[2] + p[3])) + ((p[4] + p[5]) + (p[6] + p[7]));
        }
        const float d0 = c[0] + c[2];
        const float d1 = c[1] + c[3];
        const float e = d0 + d1;
        score += (e > 0.0f) ? e : 0.0f;
    }
    return score;
}

// Host INT8 shadow row quantization (exact mirror of `dpf_convert_rows`, 144 B/block)
inline void v055_dpf_quantize_row_host(const float* k128, uint8_t* dst144) {
    bool all_fin = true;
    float m = 0.0f;
    for (int i = 0; i < kIdxD; ++i) {
        if (!std::isfinite(k128[i])) all_fin = false;
        const float a = std::fabs(k128[i]);
        if (a > m) m = a;
    }
    float s = m / 127.0f;
    int l1 = 0;
    int c2 = 0;
    float r2 = 0.0f;
    int8_t* codes = reinterpret_cast<int8_t*>(dst144);
    if (!all_fin) {
        s = v055_u32_to_f32(0x7fc00000u);  // quiet NaN
        std::memset(codes, 0, kIdxD);
    } else if (s > 0.0f) {
        for (int i = 0; i < kIdxD; ++i) {
            float c = std::rint(k128[i] / s);
            c = std::fmin(std::fmax(c, -127.0f), 127.0f);
            const int ci = (int)c;
            l1 += (ci < 0) ? -ci : ci;
            c2 += ci * ci;
            const float e = k128[i] - s * c;
            r2 += e * e;
            codes[i] = (int8_t)ci;
        }
    } else {
        std::memset(codes, 0, kIdxD);
    }
    const float meta0[2] = {s, (float)l1};
    const float r2u = std::sqrt(r2) * 1.0001f + 2e-4f * s;
    const float c2u = std::sqrt((float)c2) * 1.000001f;
    const float meta1[2] = {r2u, c2u};
    std::memcpy(dst144 + kIdxD, meta0, sizeof(meta0));
    std::memcpy(dst144 + kIdxD + 8, meta1, sizeof(meta1));
}

// Host INT8 query-head quantization (exact mirror of `dpf_quantize_head`)
inline void v055_dpf_quantize_qhead_host(const float* q128, int8_t* qd128,
                                         float& sA, float& sB, float& sS,
                                         float& sQ2, float& sET, bool& bad) {
    bool all_fin = true;
    float m = 0.0f;
    float a1 = 0.0f;
    float q2 = 0.0f;
    for (int i = 0; i < kIdxD; ++i) {
        const float x = q128[i];
        if (!std::isfinite(x)) all_fin = false;
        const float ax = std::fabs(x);
        if (ax > m) m = ax;
        a1 += ax;
        q2 += x * x;
    }
    bad = !all_fin;
    const float sq = m / 127.0f;
    float et = 0.0f;
    if (sq > 0.0f && all_fin) {
        for (int i = 0; i < kIdxD; ++i) {
            float c = std::rint(q128[i] / sq);
            c = std::fmin(std::fmax(c, -127.0f), 127.0f);
            const float e = q128[i] - sq * c;
            et += e * e;
            qd128[i] = (int8_t)(int)c;
        }
    } else {
        std::memset(qd128, 0, kIdxD);
    }
    sA = 0.5025f * a1 * 1.0001f;
    sB = 0.5025f * sq;
    sS = sq;
    sQ2 = std::sqrt(q2) * 1.0001f;
    sET = std::sqrt(et) * 1.0001f + 2e-4f * sq;
}

// ============================================================================
// HIP Device Kernels & Launchers (gfx1100, 0 spills, 0 priv, <= 32 KiB LDS,
//                                 0 AMDGPUPromoteAlloca, 0 grid barriers, 100% GX_KACQ)
// ============================================================================
#if defined(__HIPCC__)

struct alignas(8) Half4 {
    __half x, y, z, w;
};

using h16_v055 = _Float16 __attribute__((ext_vector_type(16)));
using h2_v055  = _Float16 __attribute__((ext_vector_type(2)));
using f8_v055  = float    __attribute__((ext_vector_type(8)));
using u8_v055  = uint32_t __attribute__((ext_vector_type(8)));

// GUARDRAILS §1.8: ROCm 10.2 gfx1100 inline asm `v_dot4_i32_i8` (NEVER __dp4a / __builtin_amdgcn_sdot4!)
__device__ __forceinline__ int v055_sdot4(int a, int b, int c) {
#if defined(__HIP_DEVICE_COMPILE__)
    int r;
    asm volatile("v_dot4_i32_i8 %0, %1, %2, %3" : "=v"(r) : "v"(a), "v"(b), "v"(c));
    return r;
#else
    const int8_t* pa = reinterpret_cast<const int8_t*>(&a);
    const int8_t* pb = reinterpret_cast<const int8_t*>(&b);
    return c + (int)pa[0] * (int)pb[0] + (int)pa[1] * (int)pb[1] +
               (int)pa[2] * (int)pb[2] + (int)pa[3] * (int)pb[3];
#endif
}

__device__ __forceinline__ uint32_t v055_pk_h2(float a, float b) {
    const h2_v055 v = {(_Float16)a, (_Float16)b};
    return __builtin_bit_cast(uint32_t, v);
}

__device__ __forceinline__ float4 v055_load_half4(const __half* ptr, int slice_idx) {
    const Half4 h = reinterpret_cast<const Half4*>(ptr)[slice_idx];
    return make_float4(__half2float(h.x), __half2float(h.y),
                       __half2float(h.z), __half2float(h.w));
}

__device__ __forceinline__ float v055_quad_part(float4 k4, float4 q4) {
    return v055_quad_part4(k4.x, k4.y, k4.z, k4.w, q4.x, q4.y, q4.z, q4.w);
}

// 4-lane quad exact binary-tree score (`QG[8] = {0,16,8,24,4,20,12,28}`, xor 2 / xor 1)
// Exact commutative sub-tree of 32-lane warp xor 16,8,4,2,1 reduction -> 0-ULP FP32!
__device__ __forceinline__ float v055_quad_score(const float4 (&kk)[8],
                                                 const float4* __restrict__ qv) {
    constexpr int QG[8] = {0, 16, 8, 24, 4, 20, 12, 28};
    float score = 0.0f;
#pragma unroll 1
    for (int h = 0; h < kIdxH; ++h) {
        const float4* qh = qv + h * (kIdxD / 4);
        const float p01 = v055_quad_part(kk[0], qh[QG[0]]) + v055_quad_part(kk[1], qh[QG[1]]);
        const float p23 = v055_quad_part(kk[2], qh[QG[2]]) + v055_quad_part(kk[3], qh[QG[3]]);
        const float p45 = v055_quad_part(kk[4], qh[QG[4]]) + v055_quad_part(kk[5], qh[QG[5]]);
        const float p67 = v055_quad_part(kk[6], qh[QG[6]]) + v055_quad_part(kk[7], qh[QG[7]]);
        const float c = (p01 + p23) + (p45 + p67);
        const float d = c + __shfl_xor(c, 2, 32);
        const float e = d + __shfl_xor(d, 1, 32);
        score += (e > 0.0f) ? e : 0.0f;
#if defined(__HIP_DEVICE_COMPILE__)
        __builtin_amdgcn_sched_barrier(0);
#endif
    }
    return score;
}

// Exclusive block prefix scan for 256 threads (8 Wave32s, 36 B LDS, 0 spills)
__device__ __forceinline__ int v055_scan_excl_256(int v, int* s_w, int& total) {
    const int tid = (int)threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    int x = v;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const int y = __shfl_up(x, o, 32);
        if (lane >= o) x += y;
    }
    if (lane == 31) s_w[wid] = x;
    __syncthreads();
    if (wid == 0) {
        const int w = (lane < 8) ? s_w[lane] : 0;
        int z = w;
#pragma unroll
        for (int o = 1; o < 8; o <<= 1) {
            const int y = __shfl_up(z, o, 32);
            if (lane >= o) z += y;
        }
        if (lane < 8) s_w[lane] = z - w;
        if (lane == 7) s_w[8] = z;
    }
    __syncthreads();
    const int r = s_w[wid] + x - v;
    total = s_w[8];
    __syncthreads();
    return r;
}

// ============================================================================
// 1. QSA_QUAD (`NQ_MAX = 16` -> ~8.3 KiB LDS; `NQ_MAX = 32` -> ~14.6 KiB LDS)
//    - 4 lanes/block x 8 blocks/Wave32, `QG[8]`, xor 2 / xor 1 shuffles.
//    - Dead-key tail loop fix: `for (int qi = slot; qi < nq; qi += 8)` in CTA 0 Wave 7
//      (wave-uniform `qi_base = 0; qi_base < nq; qi_base += 8` so all 32 lanes participate!).
//    - Supports both linear batch (`IS_TREE=false`) and DDTree (`IS_TREE=true`) with
//      tree-tip override blocks `[b_tree0 .. n_full-1]` scored in Wave 7.
//    - Writes exact FP32 scores to `out[qi * nbmax + b]`, feeding `T1b` `GVR` directly!
// ============================================================================
template <int NQ_MAX, bool IS_TREE = false, typename TreeMetaT = V055NullTreeMeta>
__global__ void __launch_bounds__(256, 2)
k_qsa_quad_v055(const __half* __restrict__ pool,
                const float* __restrict__ dead,
                const float* __restrict__ q_idx,
                const int* __restrict__ pos_t,
                int nq, int nbmax, int width,
                float* __restrict__ out,
                const TreeMetaT* __restrict__ tree_meta = nullptr,
                const __half* __restrict__ tree_idx_pool = nullptr) {
    GX_KACQ();
    static_assert(NQ_MAX == 16 || NQ_MAX == 32, "QSA_QUAD supports NQ_MAX == 16 or 32");
    // Q_LDS = 4 -> 8,192 B (NQ=16); Q_LDS = 7 -> 14,336 B (NQ=32): strictly <= 16 KiB LDS!
    // Queries >= Q_LDS read directly from L0/GL1-hot `q_idx` while reading `pool` ONCE.
    static constexpr int Q_LDS = (NQ_MAX == 16) ? 4 : 7;
    constexpr int QG[8] = {0, 16, 8, 24, 4, 20, 12, 28};

    __shared__ __align__(16) float4 qs[Q_LDS * kIdxH * (kIdxD / 4)];
    __shared__ int s_nkv[NQ_MAX];
    __shared__ int s_nfull[NQ_MAX];

    if (nq <= 0 || nbmax <= 0) return;
    if (nq > NQ_MAX) nq = NQ_MAX;

    const int t = (int)threadIdx.x;
    const int lane = t & 31;
    const int w = t >> 5;
    const int slot = lane >> 2;
    const int j4 = lane & 3;

    if (t < NQ_MAX) {
        int nkv = 0;
        if (t < nq) {
            if constexpr (IS_TREE) {
                nkv = tree_meta->pos0 + (int)tree_meta->depth[t] + 1;
            } else {
                nkv = pos_t[t] + 1;
            }
        }
        s_nkv[t] = nkv;
        s_nfull[t] = nkv >> 2;
    }
    __syncthreads();

    int max_nkv = 0;
    int top_full = 0;
#pragma unroll
    for (int i = 0; i < NQ_MAX; ++i) {
        if (s_nkv[i] > max_nkv) max_nkv = s_nkv[i];
        if (s_nfull[i] > top_full) top_full = s_nfull[i];
    }
    if (max_nkv <= width) return;

    const int b_tree0 = IS_TREE ? (tree_meta->pos0 >> 2) : top_full;
    int lim = (top_full < nbmax) ? top_full : nbmax;
    if constexpr (IS_TREE) {
        if (b_tree0 < lim) lim = b_tree0;
    }
    const int ngroups = (lim > 0) ? ((lim + 7) >> 3) : 0;
    if ((int)blockIdx.x * 8 >= ngroups && blockIdx.x != 0) return;

    const int nq_lds = (nq < Q_LDS) ? nq : Q_LDS;
    const int lds_f4 = nq_lds * kIdxH * (kIdxD / 4);
    const float4* q_f4 = reinterpret_cast<const float4*>(q_idx);
    for (int i = t; i < lds_f4; i += 256) {
        qs[i] = q_f4[i];
    }
    __syncthreads();

    // CTA 0 Wave 7: dead-key partial tail block (+ DDTree tip blocks) across ALL qi in [0..nq)
    // Fixed dead-key tail loop: strides `qi = slot; qi < nq; qi += 8` (wave-uniform outer base!).
    if (blockIdx.x == 0 && w == 7) {
        float4 kd[8];
#pragma unroll
        for (int m = 0; m < 8; ++m) {
            kd[m] = reinterpret_cast<const float4*>(dead)[j4 + QG[m]];
        }
        for (int qi_base = 0; qi_base < nq; qi_base += 8) {
            const int qi = qi_base + slot;
            const bool qv = (qi < nq);
            const int q_eff = qv ? qi : 0;
            const float4* qv_ptr = (q_eff < Q_LDS)
                ? (qs + q_eff * (kIdxH * (kIdxD / 4)) + j4)
                : (q_f4 + (size_t)q_eff * (kIdxH * (kIdxD / 4)) + j4);
            const float score = v055_quad_score(kd, qv_ptr);
            if (j4 == 0 && qv) {
                const int nkv = s_nkv[qi];
                const int nfull = s_nfull[qi];
                if (nkv > width && ((nkv & 3) != 0) && nfull < nbmax) {
                    out[(size_t)qi * (size_t)nbmax + (size_t)nfull] = score + 1e9f;
                }
            }
            if constexpr (IS_TREE) {
                // Score up to 5 in-tree full blocks `[b_tree0 .. min(nfull, nbmax))` wave-uniformly.
#pragma unroll 1
                for (int off = 0; off < 5; ++off) {
                    const int b_tip = b_tree0 + off;
                    const bool tip_v = qv && (s_nkv[qi] > width) && (b_tip < s_nfull[qi]) && (b_tip < nbmax);
                    const int wn = tip_v ? (int)tree_meta->blk_node[qi][off] : -1;
                    const __half* kptr = (wn >= 0 && tree_idx_pool != nullptr)
                        ? (tree_idx_pool + (size_t)wn * kIdxD)
                        : (pool + (size_t)(tip_v ? b_tip : 0) * kIdxD);
                    float4 kt[8];
#pragma unroll
                    for (int m = 0; m < 8; ++m) kt[m] = v055_load_half4(kptr, j4 + QG[m]);
                    const float ts = v055_quad_score(kt, qv_ptr);
                    if (j4 == 0 && tip_v) {
                        out[(size_t)qi * (size_t)nbmax + (size_t)b_tip] = ts;
                    }
                }
            }
        }
    }

    // Main shared pooled-key loop: reads each block ONCE for all `nq` queries!
    const int wstride = (int)gridDim.x * 8;
    for (int g = (int)blockIdx.x * 8 + w; g < ngroups; g += wstride) {
        const int b = g * 8 + slot;
        const bool valid = (b < lim);
        const __half* kp = pool + (size_t)(valid ? b : 0) * kIdxD;
        float4 kk[8];
#pragma unroll
        for (int m = 0; m < 8; ++m) {
            kk[m] = v055_load_half4(kp, j4 + QG[m]);
        }
        for (int qi = 0; qi < nq; ++qi) {
            const float4* qv_ptr = (qi < Q_LDS)
                ? (qs + qi * (kIdxH * (kIdxD / 4)) + j4)
                : (q_f4 + (size_t)qi * (kIdxH * (kIdxD / 4)) + j4);
            const float score = v055_quad_score(kk, qv_ptr);
            if (j4 == 0 && valid && s_nkv[qi] > width && b < s_nfull[qi]) {
                out[(size_t)qi * (size_t)nbmax + (size_t)b] = score;
            }
        }
    }
}

// ============================================================================
// 2. QSA_DPF (`144 B/block` INT8 shadow + dual `min(box, cs)` analytical bound
//             + multi-CTA `list_mc` + exact FP32 rescore + GVR two-run selector)
// ============================================================================

// Control reset kernel (`ctl[kCtlW] = 0` on request start / rewind / epoch change)
__global__ void __launch_bounds__(32)
k_dpf_reset_ctl_v055(int32_t* __restrict__ ctl, int32_t* __restrict__ epoch, int bump_epoch) {
    GX_KACQ();
    if (threadIdx.x == 0) {
        if (ctl != nullptr) {
            ctl[kDpfCtlW] = 0;
            ctl[kDpfCtlCnt] = 0;
            ctl[kDpfCtlSeen] = 0;
        }
        if (bump_epoch && epoch != nullptr) {
            *epoch = (*epoch) + 1;
        }
    }
}

// Scalar element quantization helper (zero local arrays -> 0 AMDGPUPromoteAlloca!)
__device__ __forceinline__ void dpf_q_elem(float x, float s, int shift,
                                           int& l1, int& c2, float& r2, uint32_t& packed) {
    float c = rintf(x / s);
    c = fminf(fmaxf(c, -127.0f), 127.0f);
    const int ci = (int)c;
    l1 += (ci < 0) ? -ci : ci;
    c2 += ci * ci;
    const float e = x - s * c;
    r2 += e * e;
    packed |= ((uint32_t)(uint8_t)(int8_t)ci) << shift;
}

__device__ __forceinline__ void dpf_qhead_elem(float x, float sq, int shift,
                                               float& et, uint32_t& packed) {
    float c = rintf(x / sq);
    c = fminf(fmaxf(c, -127.0f), 127.0f);
    const float e = x - sq * c;
    et += e * e;
    packed |= ((uint32_t)(uint8_t)(int8_t)(int)c) << shift;
}

// 2.1 Convert newly completed `__half` pooled blocks `[lo, nb_max)` -> 144 B INT8 shadow rows
template <bool IS_TREE = false, typename TreeMetaT = V055NullTreeMeta>
__global__ void __launch_bounds__(256)
k_dpf_convert_v055(const __half* __restrict__ pool,
                   uint8_t* __restrict__ shadow,
                   const int* __restrict__ pos_t,
                   int nq, int nbmax,
                   const int32_t* __restrict__ ctl,
                   const int32_t* __restrict__ epoch,
                   const TreeMetaT* __restrict__ tree_meta = nullptr) {
    GX_KACQ();
    if (nq <= 0 || nbmax <= 0) return;

    int nb_min = nbmax;
    int nb_max = 0;
    if constexpr (IS_TREE) {
        const int b_tree0 = tree_meta->pos0 >> 2;
        nb_min = b_tree0;
        nb_max = b_tree0;
    } else {
        for (int i = 0; i < nq; ++i) {
            const int nf = (pos_t[i] + 1) >> 2;
            if (nf < nb_min) nb_min = nf;
            if (nf > nb_max) nb_max = nf;
        }
    }
    if (nb_max > nbmax) nb_max = nbmax;
    if (nb_max <= 0) return;

    int lo = nb_min - 1;
    const int wv = (ctl[kDpfCtlSeen] == *epoch) ? (int)ctl[kDpfCtlW] : 0;
    if (wv < lo) lo = wv;
    if (lo < 0) lo = 0;

    const int lane = (int)threadIdx.x & 31;
    const int wave = ((int)blockIdx.x * 256 + (int)threadIdx.x) >> 5;
    const int nwaves = ((int)gridDim.x * 256) >> 5;

    for (int b = lo + wave; b < nb_max; b += nwaves) {
        const float4 x = v055_load_half4(pool + (size_t)b * kIdxD, lane);
        const bool fin = isfinite(x.x) && isfinite(x.y) && isfinite(x.z) && isfinite(x.w);
        float m = fmaxf(fmaxf(fabsf(x.x), fabsf(x.y)), fmaxf(fabsf(x.z), fabsf(x.w)));
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor(m, o, 32));
        const bool all_fin = (__all(fin) != 0);
        float s = m / 127.0f;
        uint32_t packed = 0u;
        int l1 = 0;
        int c2 = 0;
        float r2 = 0.0f;
        if (!all_fin) {
            s = __int_as_float(0x7fc00000);  // NaN -> always marked for exact rescore
        } else if (s > 0.0f) {
            dpf_q_elem(x.x, s, 0,  l1, c2, r2, packed);
            dpf_q_elem(x.y, s, 8,  l1, c2, r2, packed);
            dpf_q_elem(x.z, s, 16, l1, c2, r2, packed);
            dpf_q_elem(x.w, s, 24, l1, c2, r2, packed);
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            l1 += __shfl_xor(l1, o, 32);
            c2 += __shfl_xor(c2, o, 32);
            r2 += __shfl_xor(r2, o, 32);
        }
        uint8_t* rowp = shadow + (size_t)b * kDpfSrow;
        reinterpret_cast<uint32_t*>(rowp)[lane] = packed;
        if (lane == 0) {
            *reinterpret_cast<float2*>(rowp + kIdxD) = make_float2(s, (float)l1);
            const float r2u = sqrtf(r2) * 1.0001f + 2e-4f * s;
            const float c2u = sqrtf((float)c2) * 1.000001f;
            *reinterpret_cast<float2*>(rowp + kIdxD + 8) = make_float2(r2u, c2u);
        }
    }
}

// 2.2 Exact FP32 rescore of survivor list `list[0..n-1]` (+ tail & tree-tip) + 16-bit hist
template <int NQ_MAX, bool IS_TREE = false, typename TreeMetaT = V055NullTreeMeta>
__global__ void __launch_bounds__(256, 2)
k_dpf_rescore_v055(const __half* __restrict__ pool,
                   const float* __restrict__ dead,
                   const float* __restrict__ q_idx,
                   const int* __restrict__ pos_t,
                   int nq, int nbmax, int width,
                   float* __restrict__ out,
                   const int32_t* __restrict__ list,
                   const int32_t* __restrict__ ctl,
                   const int32_t* __restrict__ epoch,
                   int* __restrict__ hist,
                   const TreeMetaT* __restrict__ tree_meta = nullptr,
                   const __half* __restrict__ tree_idx_pool = nullptr) {
    GX_KACQ();
    static_assert(NQ_MAX == 16 || NQ_MAX == 32, "DPF rescore supports NQ_MAX == 16 or 32");
    static constexpr int Q_LDS = (NQ_MAX == 16) ? 4 : 7;
    constexpr int QG[8] = {0, 16, 8, 24, 4, 20, 12, 28};

    __shared__ __align__(16) float4 qs[Q_LDS * kIdxH * (kIdxD / 4)];
    __shared__ int s_nkv[NQ_MAX];
    __shared__ int s_nfull[NQ_MAX];

    if (nq <= 0 || nbmax <= 0) return;
    if (nq > NQ_MAX) nq = NQ_MAX;

    const int n = (ctl[kDpfCtlSeen] == *epoch) ? (int)ctl[kDpfCtlCnt] : 0;
    const int ngroups = (n > 0) ? ((n + 7) >> 3) : 0;
    if ((int)blockIdx.x * 8 >= ngroups && blockIdx.x != 0) return;

    const int t = (int)threadIdx.x;
    const int lane = t & 31;
    const int w = t >> 5;
    const int slot = lane >> 2;
    const int j4 = lane & 3;

    if (t < NQ_MAX) {
        int nkv = 0;
        if (t < nq) {
            if constexpr (IS_TREE) {
                nkv = tree_meta->pos0 + (int)tree_meta->depth[t] + 1;
            } else {
                nkv = pos_t[t] + 1;
            }
        }
        s_nkv[t] = nkv;
        s_nfull[t] = nkv >> 2;
    }
    const int nq_lds = (nq < Q_LDS) ? nq : Q_LDS;
    const int lds_f4 = nq_lds * kIdxH * (kIdxD / 4);
    const float4* q_f4 = reinterpret_cast<const float4*>(q_idx);
    for (int i = t; i < lds_f4; i += 256) {
        qs[i] = q_f4[i];
    }
    __syncthreads();

    int top_full = 0;
#pragma unroll
    for (int i = 0; i < NQ_MAX; ++i) {
        if (s_nfull[i] > top_full) top_full = s_nfull[i];
    }
    const int b_tree0 = IS_TREE ? (tree_meta->pos0 >> 2) : top_full;
    int shared_lim = (top_full < nbmax) ? top_full : nbmax;
    if constexpr (IS_TREE) {
        if (b_tree0 < shared_lim) shared_lim = b_tree0;
    }

    // CTA 0 Wave 7: partial tail block (dead key + 1e9f) + DDTree tip blocks for ALL qi in [0..nq)
    if (blockIdx.x == 0 && w == 7) {
        float4 kd[8];
#pragma unroll
        for (int m = 0; m < 8; ++m) {
            kd[m] = reinterpret_cast<const float4*>(dead)[j4 + QG[m]];
        }
        for (int qi_base = 0; qi_base < nq; qi_base += 8) {
            const int qi = qi_base + slot;
            const bool qv = (qi < nq);
            const int q_eff = qv ? qi : 0;
            const float4* qv_ptr = (q_eff < Q_LDS)
                ? (qs + q_eff * (kIdxH * (kIdxD / 4)) + j4)
                : (q_f4 + (size_t)q_eff * (kIdxH * (kIdxD / 4)) + j4);
            const float score = v055_quad_score(kd, qv_ptr);
            if (j4 == 0 && qv) {
                const int nkv = s_nkv[qi];
                const int nfull = s_nfull[qi];
                const int tailw = nkv & 3;
                if (nkv > width && tailw != 0 && nfull < nbmax) {
                    const float sc_tail = score + 1e9f;
                    out[(size_t)qi * (size_t)nbmax + (size_t)nfull] = sc_tail;
                    atomicAdd(&hist[(size_t)qi * kDpfHb + (v055_ordkey(sc_tail) >> 16)], tailw);
                }
            }
            if constexpr (IS_TREE) {
#pragma unroll 1
                for (int off = 0; off < 5; ++off) {
                    const int b_tip = b_tree0 + off;
                    const bool tip_v = qv && (s_nkv[qi] > width) && (b_tip < s_nfull[qi]) && (b_tip < nbmax);
                    const int wn = tip_v ? (int)tree_meta->blk_node[qi][off] : -1;
                    const __half* kptr = (wn >= 0 && tree_idx_pool != nullptr)
                        ? (tree_idx_pool + (size_t)wn * kIdxD)
                        : (pool + (size_t)(tip_v ? b_tip : 0) * kIdxD);
                    float4 kt[8];
#pragma unroll
                    for (int m = 0; m < 8; ++m) kt[m] = v055_load_half4(kptr, j4 + QG[m]);
                    const float ts = v055_quad_score(kt, qv_ptr);
                    if (j4 == 0 && tip_v) {
                        out[(size_t)qi * (size_t)nbmax + (size_t)b_tip] = ts;
                        atomicAdd(&hist[(size_t)qi * kDpfHb + (v055_ordkey(ts) >> 16)], kIdxR);
                    }
                }
            }
        }
    }

    const int wstride = (int)gridDim.x * 8;
    for (int g = (int)blockIdx.x * 8 + w; g < ngroups; g += wstride) {
        const int li = g * 8 + slot;
        const int b0 = (li < n) ? (int)list[li] : -1;
        const bool valid = (b0 >= 0 && b0 < shared_lim);
        const int b = valid ? b0 : 0;
        const __half* kp = pool + (size_t)b * kIdxD;
        float4 kk[8];
#pragma unroll
        for (int m = 0; m < 8; ++m) {
            kk[m] = v055_load_half4(kp, j4 + QG[m]);
        }
        for (int qi = 0; qi < nq; ++qi) {
            const float4* qv_ptr = (qi < Q_LDS)
                ? (qs + qi * (kIdxH * (kIdxD / 4)) + j4)
                : (q_f4 + (size_t)qi * (kIdxH * (kIdxD / 4)) + j4);
            const float score = v055_quad_score(kk, qv_ptr);
            if (j4 == 0 && valid && s_nkv[qi] > width && b < s_nfull[qi]) {
                out[(size_t)qi * (size_t)nbmax + (size_t)b] = score;
                atomicAdd(&hist[(size_t)qi * kDpfHb + (v055_ordkey(score) >> 16)], kIdxR);
            }
        }
    }
}

// Streaming zero-local-array 65,536-bin descending boundary finder + self-zeroing
// (256 threads, 0 local arrays -> 0 AMDGPUPromoteAlloca, 0 spills, 44 B LDS!)
__device__ __forceinline__ void dpf_hist_boundary_256(int* __restrict__ h, int64_t width,
                                                      int& out_B, int& out_above,
                                                      int* s_w, int* s_res) {
    const int t = (int)threadIdx.x;
    // Thread `t` owns descending chunk `[lo, lo + 255]` (`64` int4s = 256 bins)
    const int lo = kDpfHb - 256 * (t + 1);
    const int4* hp = reinterpret_cast<const int4*>(h + lo);
    int sum = 0;
#pragma unroll 4
    for (int k = 0; k < 64; ++k) {
        const int4 x = hp[k];
        sum += (x.x + x.y) + (x.z + x.w);
    }
    if (t == 0) {
        s_res[0] = -1;
        s_res[1] = 0;
    }
    int total = 0;
    const int before = v055_scan_excl_256(sum, s_w, total);
    if ((int64_t)before < width && (int64_t)(before + sum) >= width) {
        int cum = before;
        for (int k = 255; k >= 0; --k) {
            const int c = h[lo + k];
            if ((int64_t)(cum + c) >= width) {
                s_res[0] = lo + k;
                s_res[1] = cum;
                break;
            }
            cum += c;
        }
    }
    __syncthreads();
    int4* hpw = reinterpret_cast<int4*>(h + lo);
    const int4 z4 = make_int4(0, 0, 0, 0);
#pragma unroll 4
    for (int k = 0; k < 64; ++k) {
        hpw[k] = z4;
    }
    __syncthreads();
    out_B = s_res[0];
    out_above = s_res[1];
}

// Quantize one (query, head) pair into `L_buf` (1 Wave32 per head, 0 local arrays)
__device__ __forceinline__ void dpf_quantize_head_w32(const float* __restrict__ q_idx,
                                                      int rh, int lane,
                                                      int32_t* qd, float* sA, float* sB,
                                                      float* sS, float* sQ2, float* sET,
                                                      bool& bad) {
    const float4 v = reinterpret_cast<const float4*>(q_idx)[rh * (kIdxD / 4) + lane];
    const bool fin = isfinite(v.x) && isfinite(v.y) && isfinite(v.z) && isfinite(v.w);
    float m = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
    float a1 = (fabsf(v.x) + fabsf(v.y)) + (fabsf(v.z) + fabsf(v.w));
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        m = fmaxf(m, __shfl_xor(m, o, 32));
        a1 += __shfl_xor(a1, o, 32);
    }
    bad = (__all(fin) == 0);
    const float sq = m / 127.0f;
    uint32_t packed = 0u;
    float q2 = (v.x * v.x + v.y * v.y) + (v.z * v.z + v.w * v.w);
    float et = 0.0f;
    if (sq > 0.0f && !bad) {
        dpf_qhead_elem(v.x, sq, 0,  et, packed);
        dpf_qhead_elem(v.y, sq, 8,  et, packed);
        dpf_qhead_elem(v.z, sq, 16, et, packed);
        dpf_qhead_elem(v.w, sq, 24, et, packed);
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        q2 += __shfl_xor(q2, o, 32);
        et += __shfl_xor(et, o, 32);
    }
    qd[rh * (kIdxD / 4) + lane] = (int32_t)packed;
    if (lane == 0) {
        sA[rh] = 0.5025f * a1 * 1.0001f;
        sB[rh] = 0.5025f * sq;
        sS[rh] = sq;
        sQ2[rh] = sqrtf(q2) * 1.0001f;
        sET[rh] = sqrtf(et) * 1.0001f + 2e-4f * sq;
    }
}

// 2.3 Lower-bound threshold L(qi) from Pass-1 hist + one-time query quantization into `L_buf`
template <bool IS_TREE = false, typename TreeMetaT = V055NullTreeMeta>
__global__ void __launch_bounds__(256)
k_dpf_thr_v055(const int* __restrict__ pos_t, int width,
               int* __restrict__ hist, float* __restrict__ L_buf,
               const float* __restrict__ q_idx,
               const TreeMetaT* __restrict__ tree_meta = nullptr) {
    GX_KACQ();
    __shared__ int s_w[9];
    __shared__ int s_res[2];
    __shared__ int s_qbad;

    const int qi = (int)blockIdx.x;
    const int tid = (int)threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;

    if (tid == 0) s_qbad = 0;
    __syncthreads();

    if (wid < kIdxH) {
        bool bad = false;
        dpf_quantize_head_w32(q_idx, qi * kIdxH + wid, lane,
                              reinterpret_cast<int32_t*>(L_buf + kDpfOffQd),
                              L_buf + kDpfOffSA, L_buf + kDpfOffSB, L_buf + kDpfOffSS,
                              L_buf + kDpfOffQ2, L_buf + kDpfOffET, bad);
        if (bad && lane == 0) s_qbad = 1;
    }
    __syncthreads();
    if (tid == 0) reinterpret_cast<int32_t*>(L_buf + kDpfOffBad)[qi] = s_qbad;

    const int nkv = IS_TREE ? (tree_meta->pos0 + (int)tree_meta->depth[qi] + 1) : (pos_t[qi] + 1);
    const int64_t eff_w = (nkv <= width) ? ((int64_t)1 << 40) : (int64_t)width;
    int B = -1;
    int above = 0;
    dpf_hist_boundary_256(hist + (size_t)qi * kDpfHb, eff_w, B, above, s_w, s_res);
    if (tid == 0) {
        L_buf[kDpfOffL + qi] = (B <= 0) ? -__builtin_inff()
                                        : v055_safe_lower_edge_from_key((uint32_t)B << 16);
    }
}

// 2.4 Analytical dual-bound INT8 survivor marker (`NQ_MAX = 16` -> ~9.6 KiB LDS; `32` -> ~19.2 KiB LDS)
//     Uses inline asm `v_dot4_i32_i8` (`§1.8`), dual `min(box, cs)`, NaN-safe `!(hi < sL[qi])`.
template <int NQ_MAX, bool IS_TREE = false, typename TreeMetaT = V055NullTreeMeta>
__global__ void __launch_bounds__(256)
k_dpf_mark_v055(const uint8_t* __restrict__ shadow,
                const int* __restrict__ pos_t,
                int nq, int nbmax, int width,
                const float* __restrict__ L_buf,
                uint32_t* __restrict__ bits,
                int words,
                int32_t* __restrict__ ctl,
                const int32_t* __restrict__ epoch,
                const TreeMetaT* __restrict__ tree_meta = nullptr) {
    GX_KACQ();
    static_assert(NQ_MAX == 16 || NQ_MAX == 32, "DPF mark supports NQ_MAX == 16 or 32");

    __shared__ __align__(16) int32_t qd[NQ_MAX * kIdxH * (kIdxD / 4)];
    __shared__ float sA[NQ_MAX * kIdxH];
    __shared__ float sB[NQ_MAX * kIdxH];
    __shared__ float sS[NQ_MAX * kIdxH];
    __shared__ float sQ2[NQ_MAX * kIdxH];
    __shared__ float sET[NQ_MAX * kIdxH];
    __shared__ float sL[NQ_MAX];
    __shared__ int s_nfull[NQ_MAX];
    __shared__ int s_nkv[NQ_MAX];
    __shared__ int s_top;
    __shared__ int s_bad;
    __shared__ int s_cnt;

    if (nq <= 0 || nbmax <= 0) return;
    if (nq > NQ_MAX) nq = NQ_MAX;

    const int t = (int)threadIdx.x;
    if (t == 0) {
        s_cnt = 0;
        s_bad = 0;
        int top = 0;
        if constexpr (IS_TREE) {
            top = tree_meta->pos0 >> 2;
        } else {
            for (int i = 0; i < nq; ++i) {
                const int nf = (pos_t[i] + 1) >> 2;
                if (nf > top) top = nf;
            }
        }
        if (top > nbmax) top = nbmax;
        s_top = top;
        if (blockIdx.x == 0) {
            ctl[kDpfCtlW] = top;
            ctl[kDpfCtlSeen] = *epoch;
        }
    }
    __syncthreads();

    const int b0 = (int)blockIdx.x * kDpfCt;
    if (b0 >= s_top) {
        const int wd = (b0 >> 5) + t;
        if (t < (kDpfCt >> 5) && wd < words) bits[wd] = 0u;
        if (t == 0) reinterpret_cast<int32_t*>(bits + words)[blockIdx.x] = 0;
        return;
    }

    if (t < NQ_MAX) {
        if (t < nq) {
            const int nkv = IS_TREE ? (tree_meta->pos0 + (int)tree_meta->depth[t] + 1) : (pos_t[t] + 1);
            s_nkv[t] = nkv;
            s_nfull[t] = nkv >> 2;
            sL[t] = L_buf[kDpfOffL + t];
        } else {
            s_nkv[t] = 0;
            s_nfull[t] = -1;
            sL[t] = 0.0f;
        }
    }
    const int32_t* gqd = reinterpret_cast<const int32_t*>(L_buf + kDpfOffQd);
    const int total_qd = nq * kIdxH * (kIdxD / 4);
    for (int i = t; i < total_qd; i += kDpfCt) {
        qd[i] = gqd[i];
    }
    if (t < nq * kIdxH) {
        sA[t]  = L_buf[kDpfOffSA + t];
        sB[t]  = L_buf[kDpfOffSB + t];
        sS[t]  = L_buf[kDpfOffSS + t];
        sQ2[t] = L_buf[kDpfOffQ2 + t];
        sET[t] = L_buf[kDpfOffET + t];
    }
    if (t < nq && reinterpret_cast<const int32_t*>(L_buf + kDpfOffBad)[t] != 0) {
        s_bad = 1;
    }
    __syncthreads();

    const int b = b0 + t;
    bool cand = false;
    if (b < s_top) {
        if (s_bad) {
            cand = true;
        } else {
            const uint8_t* rowp = shadow + (size_t)b * kDpfSrow;
            const int4* cp = reinterpret_cast<const int4*>(rowp);
            const int4 c0 = cp[0], c1 = cp[1], c2 = cp[2], c3 = cp[3];
            const int4 c4 = cp[4], c5 = cp[5], c6 = cp[6], c7 = cp[7];
            const float2 mt  = *reinterpret_cast<const float2*>(rowp + kIdxD);
            const float2 mt2 = *reinterpret_cast<const float2*>(rowp + kIdxD + 8);
            const float sb = mt.x, l1 = mt.y;
            const float r2b = mt2.x, c2b = mt2.y;

            for (int qi = 0; qi < nq && !cand; ++qi) {
                if (s_nkv[qi] <= width || b >= s_nfull[qi]) continue;
                float sapx = 0.0f;
                float e = 0.0f;
#pragma unroll
                for (int h = 0; h < kIdxH; ++h) {
                    const int rh = qi * kIdxH + h;
                    const int4* dh = reinterpret_cast<const int4*>(qd + rh * (kIdxD / 4));
                    int acc = 0;
                    { const int4 d = dh[0]; acc = v055_sdot4(c0.x, d.x, acc); acc = v055_sdot4(c0.y, d.y, acc); acc = v055_sdot4(c0.z, d.z, acc); acc = v055_sdot4(c0.w, d.w, acc); }
                    { const int4 d = dh[1]; acc = v055_sdot4(c1.x, d.x, acc); acc = v055_sdot4(c1.y, d.y, acc); acc = v055_sdot4(c1.z, d.z, acc); acc = v055_sdot4(c1.w, d.w, acc); }
                    { const int4 d = dh[2]; acc = v055_sdot4(c2.x, d.x, acc); acc = v055_sdot4(c2.y, d.y, acc); acc = v055_sdot4(c2.z, d.z, acc); acc = v055_sdot4(c2.w, d.w, acc); }
                    { const int4 d = dh[3]; acc = v055_sdot4(c3.x, d.x, acc); acc = v055_sdot4(c3.y, d.y, acc); acc = v055_sdot4(c3.z, d.z, acc); acc = v055_sdot4(c3.w, d.w, acc); }
                    { const int4 d = dh[4]; acc = v055_sdot4(c4.x, d.x, acc); acc = v055_sdot4(c4.y, d.y, acc); acc = v055_sdot4(c4.z, d.z, acc); acc = v055_sdot4(c4.w, d.w, acc); }
                    { const int4 d = dh[5]; acc = v055_sdot4(c5.x, d.x, acc); acc = v055_sdot4(c5.y, d.y, acc); acc = v055_sdot4(c5.z, d.z, acc); acc = v055_sdot4(c5.w, d.w, acc); }
                    { const int4 d = dh[6]; acc = v055_sdot4(c6.x, d.x, acc); acc = v055_sdot4(c6.y, d.y, acc); acc = v055_sdot4(c6.z, d.z, acc); acc = v055_sdot4(c6.w, d.w, acc); }
                    { const int4 d = dh[7]; acc = v055_sdot4(c7.x, d.x, acc); acc = v055_sdot4(c7.y, d.y, acc); acc = v055_sdot4(c7.z, d.z, acc); acc = v055_sdot4(c7.w, d.w, acc); }
                    const float a = sb * sS[rh] * (float)acc;
                    sapx += (a > 0.0f) ? a : 0.0f;
                    e += v055_dpf_head_ebound(sb, l1, r2b, c2b, sA[rh], sB[rh], sQ2[rh], sET[rh], a);
                }
                const float hi = v055_dpf_hi(sapx, e);
                if (v055_dpf_is_survivor(hi, sL[qi])) cand = true;
            }
        }
    }

    const uint32_t m = (uint32_t)__ballot(cand);
    if ((t & 31) == 0 && (b >> 5) < words) bits[b >> 5] = m;
    if ((t & 31) == 0) atomicAdd(&s_cnt, __popc(m));
    __syncthreads();
    if (t == 0) reinterpret_cast<int32_t*>(bits + words)[blockIdx.x] = s_cnt;
}

// 2.5 Multi-CTA lock-free ascending survivor collector (`list_mc`, 0 grid barriers, 40 B LDS)
__global__ void __launch_bounds__(256)
k_dpf_list_mc_v055(const uint32_t* __restrict__ bits, int words,
                   int32_t* __restrict__ list, int32_t* __restrict__ cnt) {
    GX_KACQ();
    __shared__ int s_w[9];
    __shared__ int s_off;

    const int t = (int)threadIdx.x;
    const int32_t* counts = reinterpret_cast<const int32_t*>(bits + words);
    const int w0 = (int)blockIdx.x * kDpfLc;
    const int nprev = w0 / kDpfLmw;
    int part = 0;
    for (int i = t; i < nprev; i += kDpfLc) {
        part += counts[i];
    }
    int tot = 0;
    (void)v055_scan_excl_256(part, s_w, tot);
    if (t == 0) s_off = tot;
    __syncthreads();

    const int w = w0 + t;
    const uint32_t m0 = (w < words) ? bits[w] : 0u;
    int ltot = 0;
    int pos = s_off + v055_scan_excl_256(__popc(m0), s_w, ltot);
    uint32_t m = m0;
    while (m) {
        const int j = __ffs(m) - 1;
        m &= (m - 1u);
        list[pos++] = (int32_t)(w * 32 + j);
    }
    if (blockIdx.x == gridDim.x - 1 && t == 0) {
        *cnt = s_off + ltot;
    }
}

// 2.6 Exact GVR-order selector over DPF survivor list (`<= 17.5 KiB` LDS, 0 spills, 0-ULP!)
//     Emits exact `gfx11-engine` two-run ascending order: `[k > thr ascending b]` then `[k == thr ascending b]`
//     matching `k_idx_select_gvr_v03` / `k_idx_select_1blk_w6c` / `k_idx_select` slot-for-slot!
template <bool IS_TREE = false, typename TreeMetaT = V055NullTreeMeta>
__global__ void __launch_bounds__(256, 2)
k_dpf_select_gvr_v055(const float* __restrict__ scores,
                      const int* __restrict__ pos_t,
                      int nbmax, int width, int sel_stride,
                      const int32_t* __restrict__ list,
                      const int32_t* __restrict__ cnt,
                      int* __restrict__ hist,
                      int* __restrict__ sel_base,
                      int* __restrict__ nsel_t,
                      const TreeMetaT* __restrict__ tree_meta = nullptr) {
    GX_KACQ();
    __shared__ int cb[kDpfCcap];
    __shared__ uint32_t ck[kDpfCcap];
    __shared__ int hist8[256];
    __shared__ int s_w[9];
    __shared__ int s_res[2];
    __shared__ int s_digit;
    __shared__ int s_above;
    __shared__ int s_nl;
    __shared__ int s_kept;

    const int qi = (int)blockIdx.x;
    const int t = (int)threadIdx.x;
    const int nkv = IS_TREE ? (tree_meta->pos0 + (int)tree_meta->depth[qi] + 1) : (pos_t[qi] + 1);
    const int nfull = nkv >> 2;
    const int tailw = nkv & 3;
    const bool has_tail = (tailw != 0 && nfull < nbmax);
    const int b_tree0 = IS_TREE ? (tree_meta->pos0 >> 2) : nfull;
    const int shared_end = (IS_TREE && b_tree0 < nfull) ? ((b_tree0 < nbmax) ? b_tree0 : nbmax)
                                                        : ((nfull < nbmax) ? nfull : nbmax);
    const int n_tip = (IS_TREE && nfull > b_tree0)
        ? (((nfull < nbmax) ? nfull : nbmax) - b_tree0)
        : 0;

    int B = -1;
    int above16 = 0;
    const int64_t eff_w = (nkv <= width) ? ((int64_t)1 << 40) : (int64_t)width;
    dpf_hist_boundary_256(hist + (size_t)qi * kDpfHb, eff_w, B, above16, s_w, s_res);

    if (nkv <= width || width <= 0) {
        if (t == 0) nsel_t[qi] = 0;
        return;
    }

    const float* sc = scores + (size_t)qi * (size_t)nbmax;
    int* out = sel_base + (size_t)qi * (size_t)sel_stride;

    if (t == 0) {
        int lo = 0;
        int hi = *cnt;
        while (lo < hi) {
            const int mid = (lo + hi) >> 1;
            if (list[mid] < shared_end) lo = mid + 1;
            else hi = mid;
        }
        s_nl = lo;
        s_kept = 0;
    }
    __syncthreads();

    const int nl = s_nl;
    const int ne = nl + n_tip + (has_tail ? 1 : 0);
    auto blk_at = [&](int e) -> int {
        if (e < nl) return (int)list[e];
        if (e < nl + n_tip) return b_tree0 + (e - nl);
        return nfull;
    };
    auto weight_of = [&](int b) -> int {
        return (b < nfull) ? kIdxR : tailw;
    };

    const uint32_t bmin = (B < 0) ? 0u : (uint32_t)B;

    // Collect entries with (key >> 16) >= bmin in strictly ascending entry order into LDS
    for (int base = 0; base < ne; base += 256) {
        const int e = base + t;
        int b = 0;
        uint32_t kk = 0u;
        int keep = 0;
        if (e < ne) {
            b = blk_at(e);
            kk = v055_ordkey(sc[b]);
            keep = (weight_of(b) > 0 && (kk >> 16) >= bmin) ? 1 : 0;
        }
        int tot = 0;
        const int pos = v055_scan_excl_256(keep, s_w, tot) + s_kept;
        if (keep && pos < kDpfCcap) {
            cb[pos] = b;
            ck[pos] = kk;
        }
        __syncthreads();
        if (t == 0) s_kept += tot;
        __syncthreads();
    }

    const bool use_lds = (s_kept <= kDpfCcap);
    const int n_ent = use_lds ? s_kept : ne;

    // 2 passes of 8-bit radix to pin exact 32-bit threshold `thr`
    uint32_t prefix = bmin << 16;
    int above = above16;
    for (int shift = 8; shift >= 0; shift -= 8) {
        hist8[t] = 0;
        __syncthreads();
        const uint32_t hi_mask = 0xffffffffu << (shift + 8);
        for (int i = t; i < n_ent; i += 256) {
            const int b = use_lds ? cb[i] : blk_at(i);
            const uint32_t kk = use_lds ? ck[i] : v055_ordkey(sc[b]);
            if ((kk & hi_mask) == (prefix & hi_mask)) {
                atomicAdd(&hist8[(kk >> shift) & 255u], weight_of(b));
            }
        }
        __syncthreads();
        const int d = 255 - t;
        const int hv = hist8[d];
        int tot = 0;
        const int before = v055_scan_excl_256(hv, s_w, tot) + above;
        if ((before < width && before + hv >= width) || (d == 0 && before < width)) {
            s_digit = d;
            s_above = before;
        }
        __syncthreads();
        prefix |= (uint32_t)s_digit << shift;
        above = s_above;
        __syncthreads();
    }
    const uint32_t thr = prefix;

    // Pass 1: emit ALL strictly-greater blocks (kk > thr) in ascending block order
    int out_base = 0;
    for (int s0 = 0; s0 < n_ent; s0 += 256) {
        const int i = s0 + t;
        int b = 0;
        int w = 0;
        if (i < n_ent) {
            b = use_lds ? cb[i] : blk_at(i);
            const uint32_t kk = use_lds ? ck[i] : v055_ordkey(sc[b]);
            if (kk > thr) w = weight_of(b);
        }
        int tot = 0;
        const int at = out_base + v055_scan_excl_256(w, s_w, tot);
        if (w > 0) {
            for (int c = 0; c < w; ++c) {
                if (at + c < width) out[at + c] = b * kIdxR + c;
            }
        }
        out_base += tot;
    }

    // Pass 2: emit tied blocks (kk == thr) in ascending block order up to `width`
    const int need = width - out_base;
    int used = 0;
    if (need > 0) {
        for (int s0 = 0; s0 < n_ent && used < need; s0 += 256) {
            const int i = s0 + t;
            int b = 0;
            int w = 0;
            if (i < n_ent) {
                b = use_lds ? cb[i] : blk_at(i);
                const uint32_t kk = use_lds ? ck[i] : v055_ordkey(sc[b]);
                if (kk == thr) w = weight_of(b);
            }
            int tot = 0;
            const int at = used + v055_scan_excl_256(w, s_w, tot);
            if (w > 0) {
                for (int c = 0; c < w; ++c) {
                    if (at + c < need) out[out_base + at + c] = b * kIdxR + c;
                }
            }
            used += tot;
        }
    }
    if (t == 0) {
        const int final_n = out_base + ((used < need) ? used : need);
        nsel_t[qi] = (final_n < width) ? final_n : width;
    }
}

// ============================================================================
// 3. QSA_PREFILTER (`>= 192K` ctx prefill):
//    1-WMMA FP16 approx (`32,768 B` LDS @ QT=2) + Cauchy-Schwarz bound
//    (`C1=1.1e-3, C2=3.5e-7`, `>= 65000 -> +inf`) + 2x 12-bit radix L(q) +
//    per-16-query survivor mark/list + exact FP32 production rescore + exact selector
// ============================================================================

// 3.1 1-WMMA FP16 approximate scorer + FP32 key/query L2 norms (`<= 32,768 B` LDS @ QT=2)
template <int QT = 2>
__global__ void __launch_bounds__(256)
k_pf_approx_v055(const __half* __restrict__ pool,
                 const float* __restrict__ q_idx,
                 int pos0, int nq, int nbmax, int reach,
                 float* __restrict__ out,
                 float* __restrict__ kn,
                 float* __restrict__ qn) {
    GX_KACQ();
    static_assert(QT == 1 || QT == 2, "QSA_PREFILTER supports QT == 1 (16 KiB) or QT == 2 (32 KiB)");
    // Exact 32,768 B LDS @ QT=2 (16,384 B @ QT=1), zero other __shared__ allocations!
    __shared__ __align__(16) _Float16 sq[QT * 8 * kIdxH * 16 * 16];

    const int t = (int)threadIdx.x;
    const int lane = t & 31;
    const int warp = t >> 5;
    const int l16 = lane & 15;
    const int half = lane >> 4;

    const int bx = (int)blockIdx.x;
    const int by = (int)blockIdx.y;
    const int gy = (int)gridDim.y;
    const int q0 = by * QT * 16;

    // Cooperative load of QT*16 queries into WMMA fragment order [a][kk][h][r16][16]
    for (int i = t; i < QT * 16 * kIdxH * (kIdxD / 4); i += 256) {
        const int qr = i / (kIdxH * (kIdxD / 4));
        const int h  = (i / (kIdxD / 4)) % kIdxH;
        const int c  = i % (kIdxD / 4);
        float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (q0 + qr < nq) {
            v = reinterpret_cast<const float4*>(q_idx + (size_t)(q0 + qr) * (kIdxH * kIdxD))[h * (kIdxD / 4) + c];
        }
        const int a  = qr >> 4;
        const int r  = qr & 15;
        const int kk = c >> 2;
        const int e  = (c & 3) * 4;
        *reinterpret_cast<uint2*>(&sq[((((a * 8 + kk) * kIdxH + h) * 16 + r) * 16) + e]) =
            make_uint2(v055_pk_h2(v.x, v.y), v055_pk_h2(v.z, v.w));
    }

    // Query L2 norms in FP32 (computed once by bx == 0)
    if (bx == 0 && t < QT * 16 * kIdxH) {
        const int qi = q0 + (t >> 2);
        const int h = t & 3;
        if (qi < nq) {
            const float* qp = q_idx + (size_t)qi * (kIdxH * kIdxD) + h * kIdxD;
            float ss = 0.0f;
            for (int i = 0; i < kIdxD; ++i) ss = fmaf(qp[i], qp[i], ss);
            qn[(size_t)qi * kIdxH + h] = sqrtf(ss);
        }
    }
    __syncthreads();

    const int qlast = ((q0 + QT * 16 < nq) ? (q0 + QT * 16) : nq) - 1;
    const int hi_nfull = (qlast >= 0) ? ((pos0 + qlast + 1) >> 2) : 0;

    for (int it = 0; it < kPfIter; ++it) {
        const int b0 = ((bx * kPfIter + it) * kPfNw + warp) * 16;
        if (b0 >= reach || b0 >= hi_nfull) break;
        const int row = b0 + l16;
        const bool rv = (row < hi_nfull && row < nbmax);
        const __half* kp = pool + (size_t)(rv ? row : 0) * kIdxD;

        f8_v055 acc[QT][kIdxH];
#pragma unroll
        for (int a = 0; a < QT; ++a)
#pragma unroll
            for (int h = 0; h < kIdxH; ++h)
                acc[a][h] = f8_v055{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

        float ss = 0.0f;
#pragma unroll 1
        for (int kk = 0; kk < kIdxD / 16; ++kk) {
            u8_v055 f;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                float4 u = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                if (rv) u = v055_load_half4(kp, kk * 4 + j);
                ss = fmaf(u.x, u.x, ss);
                ss = fmaf(u.y, u.y, ss);
                ss = fmaf(u.z, u.z, ss);
                ss = fmaf(u.w, u.w, ss);
                f[2 * j]     = v055_pk_h2(u.x, u.y);
                f[2 * j + 1] = v055_pk_h2(u.z, u.w);
            }
            const h16_v055 A = __builtin_bit_cast(h16_v055, f);
#pragma unroll
            for (int a = 0; a < QT; ++a) {
#pragma unroll
                for (int h = 0; h < kIdxH; ++h) {
                    const h16_v055 Q = *reinterpret_cast<const h16_v055*>(
                        &sq[(((a * 8 + kk) * kIdxH + h) * 16 + l16) * 16]);
                    acc[a][h] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(Q, A, acc[a][h]);
                }
            }
        }
        // Last query tile always has maximum `hi_nfull` and writes every live block's key norm once
        if (by == gy - 1 && half == 0 && rv) {
            kn[row] = sqrtf(ss);
        }
        if (rv) {
#pragma unroll
            for (int a = 0; a < QT; ++a) {
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int qi = q0 + a * 16 + i * 2 + half;
                    if (qi >= nq) continue;
                    const int nf_q = (pos0 + qi + 1) >> 2;
                    if (row >= nf_q) continue;
                    float score = 0.0f;
#pragma unroll
                    for (int h = 0; h < kIdxH; ++h) {
                        const float d = acc[a][h][i];
                        score += (d > 0.0f) ? d : 0.0f;
                    }
                    out[(size_t)qi * (size_t)nbmax + (size_t)row] = score;
                }
            }
        }
    }
}

// 3.2 Exact partial tail block scorer (dead key + 1e9f, 32 threads/query, 0 B LDS)
__global__ void __launch_bounds__(32)
k_pf_tail_v055(const float* __restrict__ dead,
               const float* __restrict__ q_idx,
               int pos0, int nbmax, int width,
               float* __restrict__ out) {
    GX_KACQ();
    const int qi = (int)blockIdx.x;
    const int lane = (int)threadIdx.x;
    const int nkv = pos0 + qi + 1;
    const int nfull = nkv >> 2;
    if (nkv <= width || ((nkv & 3) == 0) || nfull >= nbmax) return;

    const float4 kd = reinterpret_cast<const float4*>(dead)[lane];
    const float4* q4_base = reinterpret_cast<const float4*>(q_idx + (size_t)qi * (kIdxH * kIdxD));
    float score = 0.0f;
#pragma unroll
    for (int h = 0; h < kIdxH; ++h) {
        const float4 q4 = q4_base[h * (kIdxD / 4) + lane];
        float d = v055_quad_part(kd, q4);
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) d += __shfl_xor(d, o, 32);
        score += (d > 0.0f) ? d : 0.0f;
    }
    if (lane == 0) {
        out[(size_t)qi * (size_t)nbmax + (size_t)nfull] = score + 1e9f;
    }
}

// 3.3 2x 12-bit radix lower-bound L(q) over `lo = s~ - ebound(qn, kn)` (~16.4 KiB LDS, 0 spills)
__global__ void __launch_bounds__(256)
k_pf_thr_v055(const float* __restrict__ sc,
              const float* __restrict__ kn,
              const float* __restrict__ qn,
              int pos0, int nbmax, int width,
              float* __restrict__ L_out) {
    GX_KACQ();
    __shared__ int hist[4096];
    __shared__ int s_w[9];
    __shared__ int s_digit;
    __shared__ int s_above;

    const int qi = (int)blockIdx.x;
    const int t = (int)threadIdx.x;
    const int nkv = pos0 + qi + 1;
    if (nkv <= width || width <= 0) {
        if (t == 0) L_out[qi] = -__builtin_inff();
        return;
    }
    const int nfull = nkv >> 2;
    const int tailw = nkv & 3;
    const int bend = (nfull < nbmax) ? nfull : nbmax;
    const bool has_tail = (tailw != 0 && nfull < nbmax);
    const int total_b = bend + (has_tail ? 1 : 0);

    const float q0 = qn[(size_t)qi * kIdxH + 0];
    const float q1 = qn[(size_t)qi * kIdxH + 1];
    const float q2 = qn[(size_t)qi * kIdxH + 2];
    const float q3 = qn[(size_t)qi * kIdxH + 3];
    const float* s = sc + (size_t)qi * (size_t)nbmax;

    uint32_t prefix = 0u;
    int above = 0;
    for (int pass = 0; pass < 2; ++pass) {
        const int shift = (pass == 0) ? 20 : 8;
        for (int i = t; i < 4096; i += 256) hist[i] = 0;
        __syncthreads();
        for (int b = t; b < total_b; b += 256) {
            const bool is_tail = (b == bend);
            const int w = is_tail ? tailw : kIdxR;
            const uint32_t kk = is_tail
                ? v055_lo_ordkey(s[b])
                : v055_lo_ordkey(s[b] - v055_pf_ebound(q0, q1, q2, q3, kn[b]));
            if (pass == 0 || (kk >> 20) == (prefix >> 20)) {
                atomicAdd(&hist[(kk >> shift) & 4095u], w);
            }
        }
        __syncthreads();
        // Thread `t` owns 16 descending bins `[4095 - 16*t .. 4080 - 16*t]`
        int part = 0;
        const int d_hi = 4095 - 16 * t;
#pragma unroll
        for (int j = 0; j < 16; ++j) part += hist[d_hi - j];
        int tot = 0;
        const int before = v055_scan_excl_256(part, s_w, tot) + above;
        if ((before < width && before + part >= width) || (t == 255 && before < width)) {
            int cum = before;
            int d = d_hi;
            for (int j = 0; j < 16; ++j, --d) {
                if (cum + hist[d] >= width || j == 15) break;
                cum += hist[d];
            }
            s_digit = d;
            s_above = cum;
        }
        __syncthreads();
        prefix |= (uint32_t)s_digit << shift;
        above = s_above;
        __syncthreads();
    }
    if (t == 0) {
        L_out[qi] = v055_safe_lower_edge_from_key(prefix);
    }
}

// 3.4 Per-16-query group survivor marker (`!(s~ + ebound < L)`, NaN-safe, 0 B LDS)
__global__ void __launch_bounds__(256)
k_pf_mark_v055(const float* __restrict__ sc,
               const float* __restrict__ kn,
               const float* __restrict__ qn,
               const float* __restrict__ L_in,
               int pos0, int nq, int nbmax, int width,
               uint32_t* __restrict__ bits, int words) {
    GX_KACQ();
    const int g = (int)blockIdx.y;
    const int q0 = g * 16;
    const int b = (int)blockIdx.x * 256 + (int)threadIdx.x;
    bool cand = false;
    if (b < nbmax) {
        const float knb = kn[b];
        for (int j = 0; j < 16 && (q0 + j) < nq; ++j) {
            const int qi = q0 + j;
            const int nkv = pos0 + qi + 1;
            if (nkv <= width || b >= (nkv >> 2)) continue;
            const float qn0 = qn[(size_t)qi * kIdxH + 0];
            const float qn1 = qn[(size_t)qi * kIdxH + 1];
            const float qn2 = qn[(size_t)qi * kIdxH + 2];
            const float qn3 = qn[(size_t)qi * kIdxH + 3];
            const float hi = sc[(size_t)qi * (size_t)nbmax + (size_t)b] +
                             v055_pf_ebound(qn0, qn1, qn2, qn3, knb);
            if (!(hi < L_in[qi])) {
                cand = true;
                break;
            }
        }
    }
    const uint32_t m = (uint32_t)__ballot(cand);
    if (((int)threadIdx.x & 31) == 0 && (b >> 5) < words) {
        bits[(size_t)g * (size_t)words + (size_t)(b >> 5)] = m;
    }
}

// 3.5 Per-16-query group ascending survivor list compaction (36 B LDS, 0 spills)
__global__ void __launch_bounds__(256)
k_pf_list_v055(const uint32_t* __restrict__ bits, int words,
               int32_t* __restrict__ list, int32_t* __restrict__ cnt, int list_stride) {
    GX_KACQ();
    __shared__ int s_w[9];
    const int g = (int)blockIdx.x;
    const int t = (int)threadIdx.x;
    const uint32_t* bw = bits + (size_t)g * (size_t)words;
    int32_t* lst = list + (size_t)g * (size_t)list_stride;

    const int per = (words + 255) >> 8;
    const int w0 = t * per;
    const int w1 = (w0 + per < words) ? (w0 + per) : words;
    int c = 0;
    for (int w = w0; w < w1; ++w) c += __popc(bw[w]);
    int tot = 0;
    int pos = v055_scan_excl_256(c, s_w, tot);
    for (int w = w0; w < w1; ++w) {
        uint32_t m = bw[w];
        while (m) {
            const int j = __ffs(m) - 1;
            m &= (m - 1u);
            lst[pos++] = (int32_t)(w * 32 + j);
        }
    }
    if (t == 0) cnt[g] = tot;
}

// 3.6 Exact FP32 production rescore of ONLY survivor blocks for each 16-query group
//     Uses `v055_quad_score` (`8.2 KiB` LDS @ Q_LDS=4, 0 spills, 0-ULP FP32 exact!)
__global__ void __launch_bounds__(256, 2)
k_pf_rescore_v055(const __half* __restrict__ pool,
                  const float* __restrict__ q_idx,
                  int pos0, int nq, int nbmax, int width,
                  float* __restrict__ out,
                  const int32_t* __restrict__ list,
                  const int32_t* __restrict__ cnt,
                  int list_stride) {
    GX_KACQ();
    static constexpr int Q_LDS = 4;  // 8,192 B LDS -> full occupancy!
    constexpr int QG[8] = {0, 16, 8, 24, 4, 20, 12, 28};

    __shared__ __align__(16) float4 qs[Q_LDS * kIdxH * (kIdxD / 4)];
    __shared__ int s_nkv[16];
    __shared__ int s_nfull[16];

    const int g = (int)blockIdx.y;
    const int q0 = g * 16;
    const int q_cnt = ((nq - q0) < 16) ? (nq - q0) : 16;
    if (q_cnt <= 0) return;

    const int n_rows = (int)cnt[g];
    const int ngroups = (n_rows + 7) >> 3;
    if ((int)blockIdx.x * 8 >= ngroups) return;

    const int t = (int)threadIdx.x;
    const int lane = t & 31;
    const int w = t >> 5;
    const int slot = lane >> 2;
    const int j4 = lane & 3;

    if (t < 16) {
        const int nkv = (t < q_cnt) ? (pos0 + q0 + t + 1) : 0;
        s_nkv[t] = nkv;
        s_nfull[t] = nkv >> 2;
    }
    const int nq_lds = (q_cnt < Q_LDS) ? q_cnt : Q_LDS;
    const float4* q_f4 = reinterpret_cast<const float4*>(q_idx + (size_t)q0 * (kIdxH * kIdxD));
    const int lds_f4 = nq_lds * kIdxH * (kIdxD / 4);
    for (int i = t; i < lds_f4; i += 256) {
        qs[i] = q_f4[i];
    }
    __syncthreads();

    const int32_t* lst = list + (size_t)g * (size_t)list_stride;
    const int wstride = (int)gridDim.x * 8;
    for (int grp = (int)blockIdx.x * 8 + w; grp < ngroups; grp += wstride) {
        const int li = grp * 8 + slot;
        const bool valid = (li < n_rows);
        const int b = valid ? (int)lst[li] : 0;
        const __half* kp = pool + (size_t)((valid && b >= 0 && b < nbmax) ? b : 0) * kIdxD;
        float4 kk[8];
#pragma unroll
        for (int m = 0; m < 8; ++m) kk[m] = v055_load_half4(kp, j4 + QG[m]);

        for (int j = 0; j < q_cnt; ++j) {
            const float4* qv_ptr = (j < Q_LDS)
                ? (qs + j * (kIdxH * (kIdxD / 4)) + j4)
                : (q_f4 + (size_t)j * (kIdxH * (kIdxD / 4)) + j4);
            const float score = v055_quad_score(kk, qv_ptr);
            if (j4 == 0 && valid && s_nkv[j] > width && b < s_nfull[j] && b < nbmax) {
                out[(size_t)(q0 + j) * (size_t)nbmax + (size_t)b] = score;
            }
        }
    }
}

// 3.7 Exact 4x 8-bit radix selector over survivor list + partial tail (`~1.1 KiB` LDS, 0 spills)
//     Emits exact `gfx11-engine` two-run ascending order matching `k_pfc_idx_gvr_v03` / `idx_select_v2`!
__global__ void __launch_bounds__(256)
k_pf_topk_v055(const float* __restrict__ scores,
               int pos0, int nbmax, int width,
               const int32_t* __restrict__ list,
               const int32_t* __restrict__ cnt,
               int list_stride,
               int* __restrict__ sel_out,
               int* __restrict__ nsel_out) {
    GX_KACQ();
    __shared__ int hist[256];
    __shared__ int s_w[9];
    __shared__ int s_digit;
    __shared__ int s_above;
    __shared__ int s_nl;

    const int qi = (int)blockIdx.x;
    const int t = (int)threadIdx.x;
    const int nkv = pos0 + qi + 1;
    if (nkv <= width || width <= 0) {
        if (t == 0) nsel_out[qi] = 0;
        return;
    }

    const int nfull = nkv >> 2;
    const int tailw = nkv & 3;
    const int bend = (nfull < nbmax) ? nfull : nbmax;
    const bool has_tail = (tailw != 0 && nfull < nbmax);
    const float* sc = scores + (size_t)qi * (size_t)nbmax;
    int* out = sel_out + (size_t)qi * (size_t)width;
    const int32_t* lst = list + (size_t)(qi >> 4) * (size_t)list_stride;

    if (t == 0) {
        int lo = 0;
        int hi = (int)cnt[qi >> 4];
        while (lo < hi) {
            const int mid = (lo + hi) >> 1;
            if (lst[mid] < bend) lo = mid + 1;
            else hi = mid;
        }
        s_nl = lo;
    }
    __syncthreads();

    const int nl = s_nl;
    const int ne = nl + (has_tail ? 1 : 0);
    auto blk_at = [&](int e) -> int { return (e < nl) ? (int)lst[e] : bend; };
    auto weight_of = [&](int b) -> int { return (b < bend) ? kIdxR : tailw; };

    uint32_t prefix = 0u;
    int above = 0;
    for (int shift = 24; shift >= 0; shift -= 8) {
        hist[t] = 0;
        __syncthreads();
        const uint32_t hi_mask = (shift == 24) ? 0u : (0xffffffffu << (shift + 8));
        for (int e = t; e < ne; e += 256) {
            const int b = blk_at(e);
            const uint32_t kk = v055_ordkey(sc[b]);
            if ((kk & hi_mask) == (prefix & hi_mask)) {
                atomicAdd(&hist[(kk >> shift) & 255u], weight_of(b));
            }
        }
        __syncthreads();
        const int d = 255 - t;
        const int hv = hist[d];
        int tot = 0;
        const int before = v055_scan_excl_256(hv, s_w, tot) + above;
        if ((before < width && before + hv >= width) || (d == 0 && before < width)) {
            s_digit = d;
            s_above = before;
        }
        __syncthreads();
        prefix |= (uint32_t)s_digit << shift;
        above = s_above;
        __syncthreads();
    }
    const uint32_t thr = prefix;

    // Pass 1: emit ALL strictly-greater blocks (kk > thr) in ascending block order
    int out_base = 0;
    for (int s0 = 0; s0 < ne; s0 += 256) {
        const int e = s0 + t;
        int b = 0;
        int w = 0;
        if (e < ne) {
            b = blk_at(e);
            if (v055_ordkey(sc[b]) > thr) w = weight_of(b);
        }
        int tot = 0;
        const int at = out_base + v055_scan_excl_256(w, s_w, tot);
        if (w > 0) {
            for (int c = 0; c < w; ++c) {
                if (at + c < width) out[at + c] = b * kIdxR + c;
            }
        }
        out_base += tot;
    }

    // Pass 2: emit tied blocks (kk == thr) in ascending block order up to `width`
    const int need = width - out_base;
    int used = 0;
    if (need > 0) {
        for (int s0 = 0; s0 < ne && used < need; s0 += 256) {
            const int e = s0 + t;
            int b = 0;
            int w = 0;
            if (e < ne) {
                b = blk_at(e);
                if (v055_ordkey(sc[b]) == thr) w = weight_of(b);
            }
            int tot = 0;
            const int at = used + v055_scan_excl_256(w, s_w, tot);
            if (w > 0) {
                for (int c = 0; c < w; ++c) {
                    if (at + c < need) out[out_base + at + c] = b * kIdxR + c;
                }
            }
            used += tot;
        }
    }
    if (t == 0) {
        const int final_n = out_base + ((used < need) ? used : need);
        nsel_out[qi] = (final_n < width) ? final_n : width;
    }
}

// ============================================================================
// Device-Side Scratch & Shadow Pool Managers (Strictly Outside `gx::tp2::Args`!)
// ============================================================================
static constexpr int kV055MaxDevs = 8;
static constexpr int kV055MaxQsaLayers = 16;

struct DpfDevState {
    int*      hist   = nullptr;  // [kDpfMaxNq * kDpfHb]
    float*    L_buf  = nullptr;  // [kDpfLBufFloats]
    uint32_t* bits   = nullptr;  // [words + n_mark_ctas + 16]
    int32_t*  list   = nullptr;  // [cap_blocks]
    int32_t*  epoch  = nullptr;  // [1]
    uint8_t*  shadow[kV055MaxQsaLayers] = {};
    int32_t*  ctl[kV055MaxQsaLayers]    = {};
    int       cap_blocks = 0;
    int       layer_cap[kV055MaxQsaLayers] = {};
    bool      vram_disabled = false;
};

struct PrefilterDevState {
    float*    kn   = nullptr;    // [cap_blocks]
    float*    qn   = nullptr;    // [kPfSub * kIdxH]
    float*    L    = nullptr;    // [kPfSub]
    uint32_t* bits = nullptr;    // [kPfNg * words]
    int32_t*  list = nullptr;    // [kPfNg * cap_blocks]
    int32_t*  cnt  = nullptr;    // [kPfNg]
    int       cap_blocks = 0;
};

inline DpfDevState& dpf_dev_state(int dev) {
    static DpfDevState st[kV055MaxDevs];
    return st[(dev >= 0 && dev < kV055MaxDevs) ? dev : 0];
}

inline PrefilterDevState& pf_dev_state(int dev) {
    static PrefilterDevState st[kV055MaxDevs];
    return st[(dev >= 0 && dev < kV055MaxDevs) ? dev : 0];
}

inline bool dpf_check_vram_headroom(size_t need_bytes) {
    size_t free_b = 0, total_b = 0;
    if (hipMemGetInfo(&free_b, &total_b) != hipSuccess) {
        (void)hipGetLastError();
        return false;
    }
    return free_b >= (kDpfMinFreeVramBytes + need_bytes);
}

inline void dpf_free_dev(int dev) {
    if (dev < 0 || dev >= kV055MaxDevs) return;
    DpfDevState& d = dpf_dev_state(dev);
    if (d.hist)  { (void)hipFree(d.hist);  d.hist = nullptr; }
    if (d.L_buf) { (void)hipFree(d.L_buf); d.L_buf = nullptr; }
    if (d.bits)  { (void)hipFree(d.bits);  d.bits = nullptr; }
    if (d.list)  { (void)hipFree(d.list);  d.list = nullptr; }
    if (d.epoch) { (void)hipFree(d.epoch); d.epoch = nullptr; }
    for (int i = 0; i < kV055MaxQsaLayers; ++i) {
        if (d.shadow[i]) { (void)hipFree(d.shadow[i]); d.shadow[i] = nullptr; }
        if (d.ctl[i])    { (void)hipFree(d.ctl[i]);    d.ctl[i] = nullptr; }
        d.layer_cap[i] = 0;
    }
    d.cap_blocks = 0;
    d.vram_disabled = false;
}

inline bool dpf_ensure_layer(int dev, int isl, int nbmax, hipStream_t s) {
    if (dev < 0 || dev >= kV055MaxDevs || isl < 0 || isl >= kV055MaxQsaLayers || nbmax <= 0)
        return false;
    DpfDevState& d = dpf_dev_state(dev);
    if (d.vram_disabled) return false;

    const size_t words = (size_t)((nbmax + 31) >> 5);
    const size_t n_ctas = (size_t)((nbmax + kDpfCt - 1) / kDpfCt);
    const size_t bits_bytes = (words + n_ctas + 16u) * sizeof(uint32_t);
    const size_t list_bytes = (size_t)nbmax * sizeof(int32_t);
    const size_t hist_bytes = (size_t)kDpfMaxNq * (size_t)kDpfHb * sizeof(int);
    const size_t lbuf_bytes = (size_t)kDpfLBufFloats * sizeof(float);
    const size_t sh_bytes   = (size_t)nbmax * (size_t)kDpfSrow;

    if (d.cap_blocks < nbmax) {
        const size_t need = hist_bytes + lbuf_bytes + bits_bytes + list_bytes + 64u;
        if (!dpf_check_vram_headroom(need)) {
            d.vram_disabled = true;
            return false;
        }
        if (d.hist)  { (void)hipFree(d.hist);  d.hist = nullptr; }
        if (d.L_buf) { (void)hipFree(d.L_buf); d.L_buf = nullptr; }
        if (d.bits)  { (void)hipFree(d.bits);  d.bits = nullptr; }
        if (d.list)  { (void)hipFree(d.list);  d.list = nullptr; }
        if (!d.epoch) {
            if (hipMalloc((void**)&d.epoch, sizeof(int32_t)) != hipSuccess) {
                (void)hipGetLastError();
                d.vram_disabled = true;
                return false;
            }
            (void)hipMemsetAsync(d.epoch, 0, sizeof(int32_t), s);
        }
        if (hipMalloc((void**)&d.hist, hist_bytes) != hipSuccess ||
            hipMalloc((void**)&d.L_buf, lbuf_bytes) != hipSuccess ||
            hipMalloc((void**)&d.bits, bits_bytes) != hipSuccess ||
            hipMalloc((void**)&d.list, list_bytes) != hipSuccess) {
            (void)hipGetLastError();
            dpf_free_dev(dev);
            d.vram_disabled = true;
            return false;
        }
        (void)hipMemsetAsync(d.hist, 0, hist_bytes, s);
        (void)hipMemsetAsync(d.L_buf, 0, lbuf_bytes, s);
        (void)hipMemsetAsync(d.bits, 0, bits_bytes, s);
        d.cap_blocks = nbmax;
    }

    if (d.layer_cap[isl] < nbmax) {
        if (!dpf_check_vram_headroom(sh_bytes + 64u)) {
            d.vram_disabled = true;
            return false;
        }
        if (d.shadow[isl]) { (void)hipFree(d.shadow[isl]); d.shadow[isl] = nullptr; }
        if (d.ctl[isl])    { (void)hipFree(d.ctl[isl]);    d.ctl[isl] = nullptr; }
        if (hipMalloc((void**)&d.shadow[isl], sh_bytes) != hipSuccess ||
            hipMalloc((void**)&d.ctl[isl], (size_t)kDpfCtlWords * sizeof(int32_t)) != hipSuccess) {
            (void)hipGetLastError();
            if (d.shadow[isl]) { (void)hipFree(d.shadow[isl]); d.shadow[isl] = nullptr; }
            if (d.ctl[isl])    { (void)hipFree(d.ctl[isl]);    d.ctl[isl] = nullptr; }
            d.layer_cap[isl] = 0;
            d.vram_disabled = true;
            return false;
        }
        k_dpf_reset_ctl_v055<<<1, 32, 0, s>>>(d.ctl[isl], d.epoch, 0);
        d.layer_cap[isl] = nbmax;
    }
    return true;
}

// Reset `ctl[kCtlW] = 0` on request start, KV rewind, or epoch bump (zero pageable D2H)
inline void dpf_reset_on_rewind(int dev, hipStream_t s, bool bump_epoch = true) {
    if (dev < 0 || dev >= kV055MaxDevs) return;
    DpfDevState& d = dpf_dev_state(dev);
    if (!d.epoch) return;
    bool bumped = false;
    for (int i = 0; i < kV055MaxQsaLayers; ++i) {
        if (d.ctl[i] != nullptr) {
            k_dpf_reset_ctl_v055<<<1, 32, 0, s>>>(d.ctl[i], d.epoch, (bump_epoch && !bumped) ? 1 : 0);
            bumped = true;
        }
    }
    if (bump_epoch && !bumped) {
        k_dpf_reset_ctl_v055<<<1, 32, 0, s>>>(nullptr, d.epoch, 1);
    }
}

inline bool pf_ensure_scratch(int dev, int nbmax, hipStream_t s) {
    if (dev < 0 || dev >= kV055MaxDevs || nbmax <= 0) return false;
    PrefilterDevState& x = pf_dev_state(dev);
    if (x.cap_blocks >= nbmax) return true;

    const size_t words = (size_t)((nbmax + 31) >> 5);
    const size_t kn_b = (size_t)nbmax * sizeof(float);
    const size_t qn_b = (size_t)kPfSub * kIdxH * sizeof(float);
    const size_t l_b  = (size_t)kPfSub * sizeof(float);
    const size_t bt_b = (size_t)kPfNg * words * sizeof(uint32_t);
    const size_t ls_b = (size_t)kPfNg * (size_t)nbmax * sizeof(int32_t);
    const size_t cn_b = (size_t)kPfNg * sizeof(int32_t);
    if (!dpf_check_vram_headroom(kn_b + qn_b + l_b + bt_b + ls_b + cn_b)) return false;

    if (x.kn)   { (void)hipFree(x.kn);   x.kn = nullptr; }
    if (x.qn)   { (void)hipFree(x.qn);   x.qn = nullptr; }
    if (x.L)    { (void)hipFree(x.L);    x.L = nullptr; }
    if (x.bits) { (void)hipFree(x.bits); x.bits = nullptr; }
    if (x.list) { (void)hipFree(x.list); x.list = nullptr; }
    if (x.cnt)  { (void)hipFree(x.cnt);  x.cnt = nullptr; }
    x.cap_blocks = 0;

    if (hipMalloc((void**)&x.kn, kn_b) != hipSuccess ||
        hipMalloc((void**)&x.qn, qn_b) != hipSuccess ||
        hipMalloc((void**)&x.L, l_b) != hipSuccess ||
        hipMalloc((void**)&x.bits, bt_b) != hipSuccess ||
        hipMalloc((void**)&x.list, ls_b) != hipSuccess ||
        hipMalloc((void**)&x.cnt, cn_b) != hipSuccess) {
        (void)hipGetLastError();
        if (x.kn)   { (void)hipFree(x.kn);   x.kn = nullptr; }
        if (x.qn)   { (void)hipFree(x.qn);   x.qn = nullptr; }
        if (x.L)    { (void)hipFree(x.L);    x.L = nullptr; }
        if (x.bits) { (void)hipFree(x.bits); x.bits = nullptr; }
        if (x.list) { (void)hipFree(x.list); x.list = nullptr; }
        if (x.cnt)  { (void)hipFree(x.cnt);  x.cnt = nullptr; }
        return false;
    }
    (void)hipMemsetAsync(x.cnt, 0, cn_b, s);
    x.cap_blocks = nbmax;
    return true;
}

// ============================================================================
// High-Level Guarded Launchers (Called by Minimal Hooks in Decode / DDTree / Prefill)
// ============================================================================

// Launch `QSA_QUAD` (`NQ_MAX = 16` or `32`) -> writes `score_out` (caller runs `T1b` `GVR`).
template <bool IS_TREE = false, typename TreeMetaT = V055NullTreeMeta>
inline bool launch_qsa_quad_v055(const __half* pool, const float* dead, const float* q_idx,
                                 const int* pos_t, int nq, int nbmax, int width,
                                 float* score_out, hipStream_t s,
                                 const TreeMetaT* tree_meta = nullptr,
                                 const __half* tree_idx_pool = nullptr,
                                 bool force = false) {
    if (!force && !quad_enabled(nbmax)) return false;
    if (!pool || !dead || !q_idx || !score_out || nq < 1 || nq > kDpfMaxNq || nbmax <= 0)
        return false;
    if (!IS_TREE && !pos_t) return false;
    if (IS_TREE && !tree_meta) return false;

    const int g = quad_grid_override();
    if (nq <= 16) {
        k_qsa_quad_v055<16, IS_TREE, TreeMetaT><<<(unsigned)g, 256, 0, s>>>(
            pool, dead, q_idx, pos_t, nq, nbmax, width, score_out, tree_meta, tree_idx_pool);
    } else {
        k_qsa_quad_v055<32, IS_TREE, TreeMetaT><<<(unsigned)g, 256, 0, s>>>(
            pool, dead, q_idx, pos_t, nq, nbmax, width, score_out, tree_meta, tree_idx_pool);
    }
    return true;
}

// Launch full `QSA_DPF` pipeline (`NQ_MAX = 16` or `32`) -> writes exact `sel_base` & `nsel_t`.
template <bool IS_TREE = false, typename TreeMetaT = V055NullTreeMeta>
inline bool launch_qsa_dpf_v055(int isl, const __half* pool, const float* dead, const float* q_idx,
                                const int* pos_t, int nq, int nbmax, int width, int sel_stride,
                                float* score_scratch, int* sel_base, int* nsel_t, hipStream_t s,
                                const TreeMetaT* tree_meta = nullptr,
                                const __half* tree_idx_pool = nullptr,
                                bool force = false) {
    if (!force && !dpf_enabled(nbmax)) return false;
    if (!pool || !dead || !q_idx || !score_scratch || !sel_base || !nsel_t) return false;
    if (nq < 1 || nq > kDpfMaxNq || nbmax <= 0) return false;
    if (!IS_TREE && !pos_t) return false;
    if (IS_TREE && !tree_meta) return false;

    int dev = 0;
    if (hipGetDevice(&dev) != hipSuccess) return false;
    if (!dpf_ensure_layer(dev, isl, nbmax, s)) return false;

    DpfDevState& d = dpf_dev_state(dev);
    const int words = (nbmax + 31) >> 5;
    const int mark_ctas = (nbmax + kDpfCt - 1) / kDpfCt;
    const int list_ctas = ((words + kDpfLc - 1) / kDpfLc > 0) ? ((words + kDpfLc - 1) / kDpfLc) : 1;
    const int rg = quad_grid_override();
    int32_t* ctl = d.ctl[isl];
    int32_t* cnt = ctl + kDpfCtlCnt;
    uint8_t* sh  = d.shadow[isl];

    k_dpf_convert_v055<IS_TREE, TreeMetaT><<<128, 256, 0, s>>>(
        pool, sh, pos_t, nq, nbmax, ctl, d.epoch, tree_meta);
    if (nq <= 16) {
        k_dpf_rescore_v055<16, IS_TREE, TreeMetaT><<<(unsigned)rg, 256, 0, s>>>(
            pool, dead, q_idx, pos_t, nq, nbmax, width, score_scratch, d.list, ctl, d.epoch,
            d.hist, tree_meta, tree_idx_pool);
    } else {
        k_dpf_rescore_v055<32, IS_TREE, TreeMetaT><<<(unsigned)rg, 256, 0, s>>>(
            pool, dead, q_idx, pos_t, nq, nbmax, width, score_scratch, d.list, ctl, d.epoch,
            d.hist, tree_meta, tree_idx_pool);
    }
    k_dpf_thr_v055<IS_TREE, TreeMetaT><<<(unsigned)nq, 256, 0, s>>>(
        pos_t, width, d.hist, d.L_buf, q_idx, tree_meta);
    if (nq <= 16) {
        k_dpf_mark_v055<16, IS_TREE, TreeMetaT><<<(unsigned)mark_ctas, kDpfCt, 0, s>>>(
            sh, pos_t, nq, nbmax, width, d.L_buf, d.bits, words, ctl, d.epoch, tree_meta);
    } else {
        k_dpf_mark_v055<32, IS_TREE, TreeMetaT><<<(unsigned)mark_ctas, kDpfCt, 0, s>>>(
            sh, pos_t, nq, nbmax, width, d.L_buf, d.bits, words, ctl, d.epoch, tree_meta);
    }
    k_dpf_list_mc_v055<<<(unsigned)list_ctas, kDpfLc, 0, s>>>(d.bits, words, d.list, cnt);
    if (nq <= 16) {
        k_dpf_rescore_v055<16, IS_TREE, TreeMetaT><<<(unsigned)rg, 256, 0, s>>>(
            pool, dead, q_idx, pos_t, nq, nbmax, width, score_scratch, d.list, ctl, d.epoch,
            d.hist, tree_meta, tree_idx_pool);
    } else {
        k_dpf_rescore_v055<32, IS_TREE, TreeMetaT><<<(unsigned)rg, 256, 0, s>>>(
            pool, dead, q_idx, pos_t, nq, nbmax, width, score_scratch, d.list, ctl, d.epoch,
            d.hist, tree_meta, tree_idx_pool);
    }
    k_dpf_select_gvr_v055<IS_TREE, TreeMetaT><<<(unsigned)nq, 256, 0, s>>>(
        score_scratch, pos_t, nbmax, width, sel_stride, d.list, cnt, d.hist,
        sel_base, nsel_t, tree_meta);
    return true;
}

// Launch full `QSA_PREFILTER` pipeline for prefill sub-block (`>= 192K` ctx)
inline bool launch_prefill_prefilter_v055(const __half* pool, const float* dead, const float* q_idx,
                                          int pos0, int tok_n, int nbmax, int width,
                                          float* score_scratch, int* sel_out, int* nsel_out,
                                          hipStream_t s, bool force = false) {
    const int bend_max = std::min(nbmax, (pos0 + tok_n + 3) >> 2);
    if (!force && !prefilter_enabled(bend_max)) return false;
    if (!pool || !dead || !q_idx || !score_scratch || !sel_out || !nsel_out) return false;
    if (tok_n <= 0 || nbmax <= 0 || bend_max <= 0) return false;

    int dev = 0;
    if (hipGetDevice(&dev) != hipSuccess) return false;
    if (!pf_ensure_scratch(dev, nbmax, s)) return false;

    PrefilterDevState& x = pf_dev_state(dev);
    const int qt = prefilter_qt_override();
    const int per = kPfNw * kPfIter * 16;  // 512 blocks/CTA

    for (int q0 = 0; q0 < tok_n; q0 += kPfSub) {
        const int n = std::min(kPfSub, tok_n - q0);
        const int p0 = pos0 + q0;
        const int reach = std::min(nbmax, (p0 + n + 3) >> 2);
        const int words = (reach + 31) >> 5;
        const int ng = (n + 15) >> 4;
        const float* q = q_idx + (size_t)q0 * (kIdxH * kIdxD);
        float* scr = score_scratch + (size_t)q0 * (size_t)nbmax;
        int* so = sel_out + (size_t)q0 * (size_t)width;
        int* no = nsel_out + q0;

        if (qt == 1) {
            k_pf_approx_v055<1><<<dim3((unsigned)((reach + per - 1) / per),
                                       (unsigned)((n + 15) / 16)), 256, 0, s>>>(
                pool, q, p0, n, nbmax, reach, scr, x.kn, x.qn);
        } else {
            k_pf_approx_v055<2><<<dim3((unsigned)((reach + per - 1) / per),
                                       (unsigned)((n + 31) / 32)), 256, 0, s>>>(
                pool, q, p0, n, nbmax, reach, scr, x.kn, x.qn);
        }
        k_pf_tail_v055<<<(unsigned)n, 32, 0, s>>>(dead, q, p0, nbmax, width, scr);
        k_pf_thr_v055<<<(unsigned)n, 256, 0, s>>>(scr, x.kn, x.qn, p0, nbmax, width, x.L);
        k_pf_mark_v055<<<dim3((unsigned)((reach + 255) / 256), (unsigned)ng), 256, 0, s>>>(
            scr, x.kn, x.qn, x.L, p0, n, nbmax, width, x.bits, words);
        k_pf_list_v055<<<(unsigned)ng, 256, 0, s>>>(x.bits, words, x.list, x.cnt, nbmax);
        k_pf_rescore_v055<<<dim3(64u, (unsigned)ng), 256, 0, s>>>(
            pool, q, p0, n, nbmax, width, scr, x.list, x.cnt, nbmax);
        k_pf_topk_v055<<<(unsigned)n, 256, 0, s>>>(
            scr, p0, nbmax, width, x.list, x.cnt, nbmax, so, no);
    }
    return true;
}

// ============================================================================
// Standalone On-GPU Selftest (`--qsa-exact-selftest`, zero model weights needed)
// ============================================================================
inline int run_qsa_exact_selftest(int dev_id) {
    if (hipSetDevice(dev_id) != hipSuccess) {
        std::printf("!! qsa-exact-selftest: hipSetDevice(%d) failed\n", dev_id);
        return 1;
    }
    hipStream_t s = nullptr;
    if (hipStreamCreate(&s) != hipSuccess) return 1;

    constexpr int kNb = 4096;
    constexpr int kWidth = 257;
    constexpr int kNq = 32;
    constexpr int kSelStride = 2056;

    std::vector<__half> h_pool((size_t)kNb * kIdxD);
    std::vector<float>  h_pool_f((size_t)kNb * kIdxD);
    std::vector<float>  h_dead(kIdxD);
    std::vector<float>  h_q((size_t)kNq * kIdxH * kIdxD);
    std::vector<int>    h_pos(kNq);

    uint32_t rng = 0x55a1c391u;
    auto next_f = [&]() -> float {
        rng = rng * 1664525u + 1013904223u;
        return ((float)(int)(rng >> 8) * (1.0f / 8388608.0f)) - 1.0f;
    };
    for (int i = 0; i < kNb * kIdxD; ++i) {
        const __half hv = __float2half_rn(next_f() * 0.5f);
        h_pool[i] = hv;
        h_pool_f[i] = __half2float(hv);
    }
    for (int i = 0; i < kIdxD; ++i) h_dead[i] = next_f() * 0.25f;
    for (int i = 0; i < kNq * kIdxH * kIdxD; ++i) h_q[i] = next_f() * 0.5f;
    for (int qi = 0; qi < kNq; ++qi) h_pos[qi] = (kNb - 64) * 4 + qi * 3;  // mixed partial & full tails

    // Compute exact host reference scores (identical `v055_quad_score_host`)
    std::vector<float> ref_sc((size_t)kNq * kNb, 0.0f);
    std::vector<std::vector<int>> ref_ids(kNq);
    for (int qi = 0; qi < kNq; ++qi) {
        const int nkv = h_pos[qi] + 1;
        const int nfull = nkv >> 2;
        const int tailw = nkv & 3;
        const int nb = nfull + (tailw ? 1 : 0);
        for (int b = 0; b < nfull; ++b) {
            ref_sc[(size_t)qi * kNb + b] = v055_quad_score_host(&h_pool_f[(size_t)b * kIdxD],
                                                                 &h_q[(size_t)qi * kIdxH * kIdxD]);
        }
        if (tailw) {
            ref_sc[(size_t)qi * kNb + nfull] =
                v055_quad_score_host(h_dead.data(), &h_q[(size_t)qi * kIdxH * kIdxD]) + 1e9f;
        }
        std::vector<uint32_t> keys(nb);
        for (int b = 0; b < nb; ++b) keys[b] = v055_ordkey(ref_sc[(size_t)qi * kNb + b]);
        uint32_t thr = 0u;
        for (int bit = 31; bit >= 0; --bit) {
            const uint32_t cand = thr | (1u << bit);
            int c = 0;
            for (int b = 0; b < nb; ++b) if (keys[b] >= cand) c += (b < nfull) ? 4 : tailw;
            if (c >= kWidth) thr = cand;
        }
        for (int b = 0; b < nb; ++b) {
            if (keys[b] > thr) {
                const int w = (b < nfull) ? 4 : tailw;
                for (int c = 0; c < w; ++c) ref_ids[qi].push_back(b * 4 + c);
            }
        }
        for (int b = 0; b < nb && (int)ref_ids[qi].size() < kWidth; ++b) {
            if (keys[b] == thr) {
                const int w = (b < nfull) ? 4 : tailw;
                for (int c = 0; c < w && (int)ref_ids[qi].size() < kWidth; ++c)
                    ref_ids[qi].push_back(b * 4 + c);
            }
        }
    }

    __half* d_pool = nullptr;
    float *d_dead = nullptr, *d_q = nullptr, *d_sc = nullptr;
    int *d_pos = nullptr, *d_sel = nullptr, *d_nsel = nullptr;
    float* h_sc_pin = nullptr;
    int *h_sel_pin = nullptr, *h_nsel_pin = nullptr;
    bool ok = true;
    ok = ok && (hipMalloc((void**)&d_pool, h_pool.size() * sizeof(__half)) == hipSuccess);
    ok = ok && (hipMalloc((void**)&d_dead, h_dead.size() * sizeof(float)) == hipSuccess);
    ok = ok && (hipMalloc((void**)&d_q, h_q.size() * sizeof(float)) == hipSuccess);
    ok = ok && (hipMalloc((void**)&d_pos, h_pos.size() * sizeof(int)) == hipSuccess);
    ok = ok && (hipMalloc((void**)&d_sc, (size_t)kNq * kNb * sizeof(float)) == hipSuccess);
    ok = ok && (hipMalloc((void**)&d_sel, (size_t)kNq * kSelStride * sizeof(int)) == hipSuccess);
    ok = ok && (hipMalloc((void**)&d_nsel, (size_t)kNq * sizeof(int)) == hipSuccess);
    // GUARDRAILS §1.9: pinned host buffers for D2H readback (zero pageable D2H!)
    ok = ok && (hipHostMalloc((void**)&h_sc_pin, (size_t)kNq * kNb * sizeof(float), hipHostMallocPortable) == hipSuccess);
    ok = ok && (hipHostMalloc((void**)&h_sel_pin, (size_t)kNq * kSelStride * sizeof(int), hipHostMallocPortable) == hipSuccess);
    ok = ok && (hipHostMalloc((void**)&h_nsel_pin, (size_t)kNq * sizeof(int), hipHostMallocPortable) == hipSuccess);

    int fail = ok ? 0 : 1;
    if (ok) {
        (void)hipMemcpyAsync(d_pool, h_pool.data(), h_pool.size() * sizeof(__half), hipMemcpyHostToDevice, s);
        (void)hipMemcpyAsync(d_dead, h_dead.data(), h_dead.size() * sizeof(float), hipMemcpyHostToDevice, s);
        (void)hipMemcpyAsync(d_q, h_q.data(), h_q.size() * sizeof(float), hipMemcpyHostToDevice, s);
        (void)hipMemcpyAsync(d_pos, h_pos.data(), h_pos.size() * sizeof(int), hipMemcpyHostToDevice, s);

        // Test 1: QSA_QUAD NQ=16 & NQ=32 exact 0-ULP score parity (incl. dead-key tail qi >= 8)
        for (int nq_case : {16, 32}) {
            (void)hipMemsetAsync(d_sc, 0, (size_t)kNq * kNb * sizeof(float), s);
            launch_qsa_quad_v055<false, V055NullTreeMeta>(d_pool, d_dead, d_q, d_pos, nq_case, kNb, kWidth, d_sc, s, nullptr, nullptr, true);
            (void)hipMemcpyAsync(h_sc_pin, d_sc, (size_t)nq_case * kNb * sizeof(float), hipMemcpyDeviceToHost, s);
            (void)hipStreamSynchronize(s);
            int bad_sc = 0;
            for (int qi = 0; qi < nq_case; ++qi) {
                const int nb = (h_pos[qi] + 4) >> 2;
                for (int b = 0; b < nb; ++b) {
                    if (v055_f32_to_u32(h_sc_pin[(size_t)qi * kNb + b]) !=
                        v055_f32_to_u32(ref_sc[(size_t)qi * kNb + b])) {
                        ++bad_sc;
                    }
                }
            }
            std::printf("  [qsa-exact-selftest] QSA_QUAD NQ=%d: bit_diffs=%d\n", nq_case, bad_sc);
            if (bad_sc != 0) ++fail;
        }

        // Test 2: QSA_DPF NQ=16 & NQ=32 + rewind reset (0 block-ID diffs!)
        for (int nq_case : {16, 32}) {
            dpf_reset_on_rewind(dev_id, s, true);
            // Run 2 consecutive windows so window 2 exercises warm INT8 survivor filtering
            for (int win = 0; win < 2; ++win) {
                launch_qsa_dpf_v055<false, V055NullTreeMeta>(0, d_pool, d_dead, d_q, d_pos, nq_case, kNb, kWidth, kSelStride,
                                           d_sc, d_sel, d_nsel, s, nullptr, nullptr, true);
            }
            (void)hipMemcpyAsync(h_sel_pin, d_sel, (size_t)nq_case * kSelStride * sizeof(int), hipMemcpyDeviceToHost, s);
            (void)hipMemcpyAsync(h_nsel_pin, d_nsel, (size_t)nq_case * sizeof(int), hipMemcpyDeviceToHost, s);
            (void)hipStreamSynchronize(s);
            int id_diffs = 0;
            for (int qi = 0; qi < nq_case; ++qi) {
                if (h_nsel_pin[qi] != kWidth) { ++id_diffs; continue; }
                for (int j = 0; j < kWidth; ++j) {
                    if (h_sel_pin[(size_t)qi * kSelStride + j] != ref_ids[qi][j]) ++id_diffs;
                }
            }
            std::printf("  [qsa-exact-selftest] QSA_DPF NQ=%d (2-win warm): id_diffs=%d\n", nq_case, id_diffs);
            if (id_diffs != 0) ++fail;
        }

        // Test 3: QSA_PREFILTER contiguous pos0 (0 block-ID diffs!)
        {
            const int pf_pos0 = (kNb - 64) * 4;
            launch_prefill_prefilter_v055(d_pool, d_dead, d_q, pf_pos0, kNq, kNb, kWidth,
                                          d_sc, d_sel, d_nsel, s, true);
            (void)hipMemcpyAsync(h_sel_pin, d_sel, (size_t)kNq * kWidth * sizeof(int), hipMemcpyDeviceToHost, s);
            (void)hipMemcpyAsync(h_nsel_pin, d_nsel, (size_t)kNq * sizeof(int), hipMemcpyDeviceToHost, s);
            (void)hipStreamSynchronize(s);
            int id_diffs = 0;
            for (int qi = 0; qi < kNq; ++qi) {
                const int nkv = pf_pos0 + qi + 1;
                const int nfull = nkv >> 2;
                const int tailw = nkv & 3;
                const int nb = nfull + (tailw ? 1 : 0);
                std::vector<uint32_t> keys(nb);
                for (int b = 0; b < nfull; ++b)
                    keys[b] = v055_ordkey(v055_quad_score_host(&h_pool_f[(size_t)b * kIdxD], &h_q[(size_t)qi * kIdxH * kIdxD]));
                if (tailw)
                    keys[nfull] = v055_ordkey(v055_quad_score_host(h_dead.data(), &h_q[(size_t)qi * kIdxH * kIdxD]) + 1e9f);
                uint32_t thr = 0u;
                for (int bit = 31; bit >= 0; --bit) {
                    const uint32_t cand = thr | (1u << bit);
                    int c = 0;
                    for (int b = 0; b < nb; ++b) if (keys[b] >= cand) c += (b < nfull) ? 4 : tailw;
                    if (c >= kWidth) thr = cand;
                }
                std::vector<int> exp_ids;
                for (int b = 0; b < nb; ++b)
                    if (keys[b] > thr) for (int c = 0; c < ((b < nfull) ? 4 : tailw); ++c) exp_ids.push_back(b * 4 + c);
                for (int b = 0; b < nb && (int)exp_ids.size() < kWidth; ++b)
                    if (keys[b] == thr) for (int c = 0; c < ((b < nfull) ? 4 : tailw) && (int)exp_ids.size() < kWidth; ++c) exp_ids.push_back(b * 4 + c);
                if (h_nsel_pin[qi] != kWidth) { ++id_diffs; continue; }
                for (int j = 0; j < kWidth; ++j)
                    if (h_sel_pin[(size_t)qi * kWidth + j] != exp_ids[j]) ++id_diffs;
            }
            std::printf("  [qsa-exact-selftest] QSA_PREFILTER NQ=%d: id_diffs=%d\n", kNq, id_diffs);
            if (id_diffs != 0) ++fail;
        }
    }

    if (h_sc_pin)   (void)hipHostFree(h_sc_pin);
    if (h_sel_pin)  (void)hipHostFree(h_sel_pin);
    if (h_nsel_pin) (void)hipHostFree(h_nsel_pin);
    if (d_pool) (void)hipFree(d_pool);
    if (d_dead) (void)hipFree(d_dead);
    if (d_q)    (void)hipFree(d_q);
    if (d_pos)  (void)hipFree(d_pos);
    if (d_sc)   (void)hipFree(d_sc);
    if (d_sel)  (void)hipFree(d_sel);
    if (d_nsel) (void)hipFree(d_nsel);
    (void)hipStreamDestroy(s);
    return (fail == 0) ? 0 : 1;
}

#endif  // __HIPCC__

}  // namespace v055_qsa
}  // namespace gx
