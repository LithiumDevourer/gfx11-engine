// src/kernels/decode_v04_wmma_moe.hip — gfx11-engine v0.4.0 Stage W3:
// Weight-Major Persistent Hybrid WMMA + Skinny/VALU Routed MoE (`gfx1100` Wave32)
//
// Clean-room implementation referencing existing `gfx11-engine` kernels (`decode_s50_fast.hip`,
// `iq_moe_dot.hip`, `prefill_moe_wmma_v3/v4.hip`, `burst_exact.hip`) and MIT-licensed upstream
// RDNA3 WMMA references (`carnelian/moe_wmma_kq_exact_hip.cuh`, `strata_rdna3/kq_wmma.cuh`).
//
// Invariants (reference/GUARDRAILS.md):
//   1. 100% parameterized on `Spec::*` (`QfnSpec`, `Qwen4_35B_TP2_Spec`, `Qwen4_35B_TP1_Spec`).
//   2. Zero grid arrival barriers (GUARDRAILS §1.3): dedicated `alignas(64) V04MoeCtr` using
//      whole-wave-0 uniform `atomicAdd`, relaxed `grp[u]` spin + `s_sleep(1)` + post-wait
//      agent acquire fence (GUARDRAILS §1.4).
//   3. Cold-expert & Early-AR safe: when `v04_ex_base(...) == nullptr` (CPU/CUDA/HIP/Tier-4 cold
//      expert), GU tickets still release & increment `grp[u]` and Down tickets skip cleanly.
//   4. True hardware 0-ULP bit-identity (`DIFF == 0`) across T=1, Light (`1 <= cnt < min_tok`),
//      Heavy (`cnt >= min_tok`), and CSR PfBurst (`T = 17..128`):
//        - Default `f16` mode (`GX_V04_MOE_MODE=f16|0`): ALL 13 native GGML quant formats +
//          `Q2SoA` execute single-source `V04SubBlk<WT>` dequant + `v_wmma_f32_16x16x16_f16_w32`
//          in exact linear `k = 0, 16, 32, ...` order (Heavy stages BM=64 rows in XOR-swizzled
//          LDS; Light & T=1 unpack register-direct with zero `smW` LDS).
//        - Opt-in `iu8` mode (`GX_V04_MOE_MODE=iu8|1`): `Q4_K`/`Q5_K`/`Q6_K`/`Q8_0`/`IQ4_XS`/
//          `IQ4_NL` use 8-wave `v_wmma_i32_16x16x16_iu8_w32` (Heavy) and 8-group `v_dot4_i32_i8`
//          (Light & T=1) with identical per-sub-block FP32 FMA + 8-way binary reduction tree.
//   5. Strict RDNA3 hygiene: UB-free unaligned/2B-aligned loaders (GUARDRAILS §1.10, §1.15),
//      `v_perm_b32` restricted to `IQ4_NL`/`IQ4_XS`/`Q2_0`/`Q2SoA` only (GUARDRAILS §1.2),
//      zero runtime-indexed local register arrays (GUARDRAILS §1.13), `GX_KACQ()` on every kernel.
#pragma once

#if defined(__HIPCC__)
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#endif

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>

#include "common/iq_decode.hpp"
#include "common/iq_tables.hpp"
#include "common/model_spec.hpp"
#include "common/quant_all.hpp"
#if defined(__HIPCC__)
#include "kernels/gemv_i8soa_sdot4.hip"
#include "kernels/iq_moe_dot.hip"
#include "kernels/kacq_s50.cuh"
#endif

namespace gx {
namespace v04 {
namespace w3 {

// ============================================================================
// 1. Toggles & Constants
// ============================================================================
static constexpr int kV04WtQ2SoA = -1;
static constexpr int kV04BM      = 64;

enum V04MoeMode : int {
    kV04ModeF16 = 0,
    kV04ModeIu8 = 1,
};

inline bool v04_w3_enabled_eval(const char* env_wmma, const char* env_w3) {
    if (env_wmma && *env_wmma && std::atoi(env_wmma) == 0) return false;
    if (env_w3 && *env_w3) return std::atoi(env_w3) != 0;
    if (env_wmma && *env_wmma) return std::atoi(env_wmma) == 1;
    return false;
}

inline bool v04_w3_enabled() {
    static const bool on = v04_w3_enabled_eval(
        std::getenv("GX_V04_WMMA"), std::getenv("GX_V04_WMMA_W3"));
    return on;
}

inline int v04_w3_min_t_eval(const char* env_w3, const char* env_min_t) {
    if (env_min_t && *env_min_t) {
        int v = std::atoi(env_min_t);
        if (v < 1) v = 1;
        return v;
    }
    // Explicit GX_V04_WMMA_W3=1 enables all T>=1 for A/B testing; master GX_V04_WMMA=1
    // reserves W3 for burst T>=17 where mean expert cnt>=6 beats s50_fast persistent FP32.
    if (env_w3 && *env_w3 && std::atoi(env_w3) != 0) return 1;
    return 17;
}

inline int v04_w3_min_t() {
    static const int v = v04_w3_min_t_eval(
        std::getenv("GX_V04_WMMA_W3"), std::getenv("GX_V04_W3_MIN_T"));
    return v;
}

static constexpr bool kV04W3DefaultT17 = false;

inline bool v04_w3_for_t_eval(const char* env_wmma, const char* env_w3, const char* env_min_t,
                              int T, bool default_t17_on = kV04W3DefaultT17) {
    if (env_wmma && *env_wmma && std::atoi(env_wmma) == 0) return false;
    if (env_w3 && *env_w3 && std::atoi(env_w3) == 0) return false;
    const bool en = v04_w3_enabled_eval(env_wmma, env_w3) || (default_t17_on && T >= 17);
    if (!en) return false;
    return T >= v04_w3_min_t_eval(env_w3, env_min_t);
}

inline bool v04_w3_for_t(int T) {
    static const char* const env_wmma  = std::getenv("GX_V04_WMMA");
    static const char* const env_w3    = std::getenv("GX_V04_WMMA_W3");
    static const char* const env_min_t = std::getenv("GX_V04_W3_MIN_T");
    return v04_w3_for_t_eval(env_wmma, env_w3, env_min_t, T, kV04W3DefaultT17);
}

inline int v04_wmma_min_tok_eval(const char* env_min_tok) {
    if (!env_min_tok || !*env_min_tok) return 6;
    int v = std::atoi(env_min_tok);
    if (v < 1) v = 1;
    if (v > 17) v = 17;  // 1..16 sweepable; 17 forces light branch on TB <= 16 for rig A/B
    return v;
}

inline int v04_wmma_min_tok() {
    static const int v = v04_wmma_min_tok_eval(std::getenv("GX_V04_WMMA_MIN_TOK"));
    return v;
}

inline int v04_moe_mode_eval(const char* env_mode) {
    // v0.5.1 Track R4: default to `kV04ModeIu8` (hardware `v_wmma_i32_16x16x16_iu8`, 0-ULP to
    // 8-group `BlockQ8_1` `sdot4` for Q4_K/Q5_K/Q6_K/Q8_0/IQ4_XS/IQ4_NL); keep "f16"/"0" as overrides.
    if (!env_mode || !*env_mode) return (int)kV04ModeIu8;
    if (env_mode[0] == '0' || env_mode[0] == 'f' || env_mode[0] == 'F') return (int)kV04ModeF16;
    if (env_mode[0] == '1' || env_mode[0] == 'i' || env_mode[0] == 'I') return (int)kV04ModeIu8;
    return (int)kV04ModeIu8;
}

inline int v04_moe_mode() {
    static const int m = v04_moe_mode_eval(std::getenv("GX_V04_MOE_MODE"));
    return m;
}

#if defined(__HIPCC__)
inline int v04_moe_pers_blocks() {
    static const int env_b = []() {
        const char* e = std::getenv("GX_V04_MOE_PERS_BLK");
        if (e && *e) {
            const int v = std::atoi(e);
            if (v >= 32 && v <= 512) return v;
        }
        return 0;
    }();
    if (env_b > 0) return env_b;
    int nb = gx::rdna3_cu_count() * 2;  // 192 blocks on 96-CU gfx1100 (2 WGs/CU)
    if (nb < 32) nb = 32;
    if (nb > 384) nb = 384;
    return nb;
}
#endif

inline bool v04_wt_f16_supported(int wt) {
    switch (wt) {
        case kV04WtQ2SoA:
        case (int)gx::kT_Q4_K:
        case (int)gx::kT_Q5_K:
        case (int)gx::kT_Q6_K:
        case (int)gx::kT_Q8_0:
        case (int)gx::kT_IQ2_S:
        case (int)gx::kT_IQ3_S:
        case (int)gx::kT_IQ3_XXS:
        case (int)gx::kT_IQ4_XS:
        case (int)gx::kT_IQ4_NL:
        case (int)gx::kT_Q5_0:
        case (int)gx::kT_Q5_1:
        case (int)gx::kT_Q4_0:
        case (int)gx::kT_Q2_0:
            return true;
        default:
            return false;
    }
}

// Formats whose T=1 / s50_fast baseline pairs with BlockQ8_1: `kV04ModeIu8` is 0-ULP bit-identical!
// FP32-oracle formats (`kV04WtQ2SoA` on 35B nvfp4 -> Track R1 `k_moe_{gu,down}_q2*_w6b` TB=2..16;
// `kT_IQ3_S` on QFN IQ3_S -> `w7a_iq_nt::launch_moe_*_iqn_2d_opt`) MUST stay on their FP32 2D paths
// at T <= 16 to preserve default `DIFF == 0`.
inline bool v04_wt_iu8_supported(int wt) {
    switch (wt) {
        case (int)gx::kT_Q4_K:
        case (int)gx::kT_Q5_K:
        case (int)gx::kT_Q6_K:
        case (int)gx::kT_Q8_0:
        case (int)gx::kT_IQ4_XS:
        case (int)gx::kT_IQ4_NL:
            return true;
        default:
            return false;
    }
}

inline bool v04_wt_iu8_0ulp_eligible(int wt) {
    return v04_wt_iu8_supported(wt);
}

inline bool v04_wt_fp32_oracle_at_t16(int wt) {
    return !v04_wt_iu8_supported(wt);
}

// Pigeonhole upper bound on hot experts (`cnt >= min_tok`) for CSR Y-grid compaction:
//   nhot * min_tok <= sum_{u < nhot} csr_cnt[u] <= T_total * Spec::kTopK
//   => nhot <= min(Spec::kLocExp, max(1, (T_total * Spec::kTopK) / min_tok)).
template <typename Spec>
inline unsigned v04_csr_max_hot_grid_y(int T_total, int min_tok) {
    if (T_total <= 0) return 1u;
    const int eff_min = (min_tok < 1) ? 1 : min_tok;
    const int64_t bound = ((int64_t)T_total * (int64_t)Spec::kTopK) / (int64_t)eff_min;
    const unsigned lo = (bound < 1) ? 1u : (unsigned)bound;
    return (lo < (unsigned)Spec::kLocExp) ? lo : (unsigned)Spec::kLocExp;
}

struct V04CsrHotTailSplit {
    int      nhot;            // hot experts [0 .. nhot) with csr_cnt[u] >= min_tok -> WMMA
    int      nuniq;           // total active experts [0 .. nuniq) with csr_cnt[u] >= 1
    int      tail_begin;      // == nhot
    int      tail_count;      // sparse tail [nhot .. nuniq) with 1 <= cnt < min_tok -> s50_fast / w6b
    unsigned max_hot_grid_y;  // compacted Y-grid ceiling for hot CSR WMMA launch
};

// Host-unit-testable hot/tail partition over descending-sorted `csr_cnt[0..nuniq-1]`.
template <typename Spec>
inline V04CsrHotTailSplit v04_csr_partition_hot_tail_host(
    const int* csr_cnt, int nuniq, int T_total, int min_tok) {
    V04CsrHotTailSplit out{};
    const int eff_n = (nuniq < 0) ? 0 : ((nuniq > Spec::kLocExp) ? Spec::kLocExp : nuniq);
    const int eff_min = (min_tok < 1) ? 1 : min_tok;
    int nhot = 0;
    while (nhot < eff_n && csr_cnt != nullptr && csr_cnt[nhot] >= eff_min) {
        ++nhot;
    }
    out.nhot           = nhot;
    out.nuniq          = eff_n;
    out.tail_begin     = nhot;
    out.tail_count     = eff_n - nhot;
    out.max_hot_grid_y = v04_csr_max_hot_grid_y<Spec>(T_total, eff_min);
    return out;
}

// ============================================================================
// 2. Descriptors, Persistent Claim-Ticket Counter & Low-Level Primitives
// ============================================================================
struct V04ExDesc {
    const void*        ex_vram;
    const void*        ex_ovf;
    const void* const* ex_ovf_ptr;   // live device &lay_dev[L].ex_ovf (HIP-graph safe)
    const void*        ex_host;
    const int32_t*     ex_loc;
    uint32_t*          ex_hits;
    int32_t*           ex_miss;
    int64_t            ex_stride;
    int64_t            ex_gb;
    int64_t            ex_ub;
    int64_t            ex_rbg;
    int64_t            ex_rbu;
    int64_t            ex_rbd;
    const void*        exps;         // Q2SoA expert slab when ex_gb == 0 (WT == kV04WtQ2SoA)
};

struct alignas(64) V04MoeCtr {
    unsigned ticket;
    unsigned done;
    unsigned pad[14];
    unsigned grp[512];
};

template <typename Spec>
#if defined(__HIPCC__)
__host__ __device__ __forceinline__
#else
inline
#endif
int v04_local_expert(int m) {
    if constexpr (Spec::kTP > 1) return m >> 1;
    return m;
}

#if defined(__HIPCC__)
static __device__ V04MoeCtr g_v04_moe_ctr;

using v16f16 = _Float16 __attribute__((ext_vector_type(16)));
using v8f32  = float    __attribute__((ext_vector_type(8)));
using v4i32  = int      __attribute__((ext_vector_type(4)));
using v8i32  = int      __attribute__((ext_vector_type(8)));

using v04_u16_a2   = uint16_t     __attribute__((aligned(2), may_alias));
using v04_u32_a4   = uint32_t     __attribute__((aligned(4), may_alias));
using v04_u32x2_a4 = unsigned int __attribute__((ext_vector_type(2), aligned(4), may_alias));
using v04_u32x4_a4 = unsigned int __attribute__((ext_vector_type(4), aligned(4), may_alias));

__device__ __forceinline__ int v04_moe_shfl_xor16(int v) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX11__)
    return __builtin_amdgcn_permlanex16(0, v, 0x76543210u, 0xfedcba98u, false, false);
#else
    return __shfl_xor(v, 16, 32);
#endif
}

__device__ __forceinline__ float v04_moe_shfl_xor16_f(float v) {
    return __int_as_float(v04_moe_shfl_xor16(__float_as_int(v)));
}

// Strictly in-bounds 8-byte load from a 2-byte-aligned pointer (IQ4_NL 18B dedup half-loads)
// using ONLY 4-byte-aligned 64-bit load + trailing 16-bit load when (p & 2) != 0 (GUARDRAILS §1.15).
__device__ __forceinline__ void v04_ld_8B_a2(const uint8_t* p, uint32_t& o0, uint32_t& o1) {
    if (((uintptr_t)p & 2u) == 0u) {
        const v04_u32x2_a4 a = *(const v04_u32x2_a4*)p;
        o0 = a[0];
        o1 = a[1];
    } else {
        const uint8_t* q = p - 2;
        const v04_u32x2_a4 a = *(const v04_u32x2_a4*)q;
        const uint32_t b16 = (uint32_t)(*(const v04_u16_a2*)(p + 6));
        o0 = (a[0] >> 16) | (a[1] << 16);
        o1 = (a[1] >> 16) | (b16  << 16);
    }
}

template <typename Spec, int WT>
__device__ __forceinline__ const uint8_t* v04_ex_base(const V04ExDesc& D, int li) {
    if constexpr (WT == kV04WtQ2SoA) {
        return D.exps ? ((const uint8_t*)D.exps + (int64_t)li * (int64_t)Spec::kExpertBytesQ2) : nullptr;
    } else {
        if (D.ex_loc) {
            static constexpr int kOvfBase = (Spec::kLocExp > 256) ? 512 : 256;
            static_assert(Spec::kLocExp <= kOvfBase, "v04_ex_base kLocExp must fit below kOvfBase");
            const int slot = D.ex_loc[li];
            if (slot >= kOvfBase) {
                const void* ovf = D.ex_ovf_ptr ? *D.ex_ovf_ptr : D.ex_ovf;
                return ovf ? ((const uint8_t*)ovf + (int64_t)(slot - kOvfBase) * D.ex_stride) : nullptr;
            }
            if (slot >= 0) {
                return D.ex_vram ? ((const uint8_t*)D.ex_vram + (int64_t)slot * D.ex_stride) : nullptr;
            }
            return D.ex_host ? ((const uint8_t*)D.ex_host + (int64_t)(-slot - 1) * D.ex_stride) : nullptr;
        }
        return D.ex_vram ? ((const uint8_t*)D.ex_vram + (int64_t)li * D.ex_stride) : nullptr;
    }
}

__device__ __forceinline__ uint16_t v04_ld_u16_u(const uint8_t* p) {
    uint16_t v;
    __builtin_memcpy(&v, p, sizeof(v));
    return v;
}

__device__ __forceinline__ uint32_t v04_ld_u32_u(const uint8_t* p) {
    uint32_t v;
    __builtin_memcpy(&v, p, sizeof(v));
    return v;
}

__device__ __forceinline__ float v04_h2f(uint16_t h) {
    return __half2float(*reinterpret_cast<const __half*>(&h));
}

__device__ __forceinline__ float v04_silu_f(float x) {
    return x * (1.0f / (1.0f + __expf(-x)));
}

// Single-source FP32 -> _Float16 clamp+cast shared by T=1, Light, Heavy, and CSR PfBurst.
__device__ __forceinline__ _Float16 v04_f32_to_f16(float x) {
    return (_Float16)fmaxf(-65504.0f, fminf(65504.0f, x));
}

__device__ __forceinline__ uint2 v04_f4_to_f16x4(float4 v) {
    _Float16 h[4];
    h[0] = v04_f32_to_f16(v.x);
    h[1] = v04_f32_to_f16(v.y);
    h[2] = v04_f32_to_f16(v.z);
    h[3] = v04_f32_to_f16(v.w);
    uint2 u;
    __builtin_memcpy(&u, h, sizeof(u));
    return u;
}

__device__ __forceinline__ v16f16 v04_u4x2_to_v16f16(uint4 lo, uint4 hi) {
    v16f16 out;
    uint4 pair[2] = {lo, hi};
    __builtin_memcpy(&out, pair, 32);
    return out;
}

__device__ __forceinline__ void v04_v16f16_to_u4x2(v16f16 v, uint4& lo, uint4& hi) {
    uint4 pair[2];
    __builtin_memcpy(pair, &v, 32);
    lo = pair[0];
    hi = pair[1];
}

// Strictly in-bounds 16-byte load from a 2-byte-aligned pointer (Q6_K 210B, Q8_0 34B,
// IQ4_NL 18B, Q4_0 18B, Q5_0 22B) using ONLY 4-byte-aligned 128-bit load + trailing 16-bit
// load when (p & 2) != 0 -> zero global_load_ushort split, zero OOB, zero UB (GUARDRAILS §1.15).
__device__ __forceinline__ void v04_ld_16B_a2(const uint8_t* p, uint32_t out[4]) {
    if (((uintptr_t)p & 2u) == 0u) {
        const v04_u32x4_a4 a = *(const v04_u32x4_a4*)p;
        out[0] = a[0];
        out[1] = a[1];
        out[2] = a[2];
        out[3] = a[3];
    } else {
        const uint8_t* q = p - 2;
        const v04_u32x4_a4 a = *(const v04_u32x4_a4*)q;
        const uint32_t b16 = (uint32_t)(*(const v04_u16_a2*)(p + 14));
        out[0] = (a[0] >> 16) | (a[1] << 16);
        out[1] = (a[1] >> 16) | (a[2] << 16);
        out[2] = (a[2] >> 16) | (a[3] << 16);
        out[3] = (a[3] >> 16) | (b16  << 16);
    }
}

// GUARDRAILS §1.2: v_perm_b32 codebook lookup for IQ4_NL/IQ4_XS (strict 3-bit mask + * 0xFFu)
// and Q2_0/Q2SoA (1-op 2-bit LUT). NEVER used on IQ3_S or IQ2_S.
__device__ __forceinline__ uint32_t v04_lut4_iq4nl(uint32_t codes) {
    const uint32_t c3 = codes & 0x07070707u;
    const uint32_t lo = __builtin_amdgcn_perm(gx::iqmoe::kIq4nlPerm1, gx::iqmoe::kIq4nlPerm0, c3);
    const uint32_t hi = __builtin_amdgcn_perm(gx::iqmoe::kIq4nlPerm3, gx::iqmoe::kIq4nlPerm2, c3);
    const uint32_t m  = ((codes >> 3) & 0x01010101u) * 0xFFu;
    return (hi & m) | (lo & ~m);
}

__device__ __forceinline__ uint32_t v04_lut2_q20(uint32_t codes) {
    return __builtin_amdgcn_perm(0u, gx::iqmoe::kQ20Perm, codes & 0x03030303u);
}

__device__ __forceinline__ v8f32 v04_wmma_f16(v16f16 a, v16f16 b, v8f32 c) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX11__)
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c);
#else
    (void)a; (void)b;
    return c;
#endif
}

__device__ __forceinline__ v8i32 v04_wmma_iu8(v4i32 a, v4i32 b, v8i32 c) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX11__)
    return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a, true, b, c, false);
#else
    (void)a; (void)b;
    return c;
#endif
}

// ============================================================================
// 3. Single-Source Two-Half FP16 Dequantizer (ALL 13 Native Formats + Q2SoA)
//    Guarantees 0-ULP identical weight fragments across T=1, Light, Heavy, and PfBurst
//    while keeping only ONE v16f16 (8 VGPRs) live at a time.
// ============================================================================
template <int WT>
struct V04SubBlk;

// ---- Q4_K (144 B / 256) ----
template <>
struct V04SubBlk<(int)gx::kT_Q4_K> {
    const uint8_t* q;
    float d1, m1;
    int sh;
    __device__ __forceinline__ void init(const uint8_t* row, const uint16_t*, int64_t sb) {
        const uint8_t* blk = row + (sb >> 3) * 144;
        const int ib = (int)(sb & 7);
        const float d = v04_h2f(v04_ld_u16_u(blk));
        const float dmin = v04_h2f(v04_ld_u16_u(blk + 2));
        uint8_t sc = 0, m = 0;
        gx::get_scale_min_k4(ib, blk + 4, &sc, &m);
        d1 = d * (float)sc;
        m1 = dmin * (float)m;
        q  = blk + 16 + (ib >> 1) * 32;
        sh = (ib & 1) ? 4 : 0;
    }
    template <int H>
    __device__ __forceinline__ v16f16 half() const {
        const v04_u32x4_a4 qv = *(const v04_u32x4_a4*)(q + H * 16);
        v16f16 out;
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            const uint32_t nibs = (qv[g] >> sh) & 0x0F0F0F0Fu;
            out[4 * g + 0] = (_Float16)fmaf(d1, (float)((nibs >>  0) & 0xFu), -m1);
            out[4 * g + 1] = (_Float16)fmaf(d1, (float)((nibs >>  8) & 0xFu), -m1);
            out[4 * g + 2] = (_Float16)fmaf(d1, (float)((nibs >> 16) & 0xFu), -m1);
            out[4 * g + 3] = (_Float16)fmaf(d1, (float)((nibs >> 24) & 0xFu), -m1);
        }
        return out;
    }
};

// ---- Q5_K (176 B / 256) ----
template <>
struct V04SubBlk<(int)gx::kT_Q5_K> {
    const uint8_t* ql;
    const uint8_t* qh;
    float d1, m1;
    int sh, ib;
    __device__ __forceinline__ void init(const uint8_t* row, const uint16_t*, int64_t sb) {
        const uint8_t* blk = row + (sb >> 3) * 176;
        ib = (int)(sb & 7);
        const float d = v04_h2f(v04_ld_u16_u(blk));
        const float dmin = v04_h2f(v04_ld_u16_u(blk + 2));
        uint8_t sc = 0, m = 0;
        gx::get_scale_min_k4(ib, blk + 4, &sc, &m);
        d1 = d * (float)sc;
        m1 = dmin * (float)m;
        qh = blk + 16;
        ql = blk + 48 + (ib >> 1) * 32;
        sh = (ib & 1) ? 4 : 0;
    }
    template <int H>
    __device__ __forceinline__ v16f16 half() const {
        const v04_u32x4_a4 lv = *(const v04_u32x4_a4*)(ql + H * 16);
        const v04_u32x4_a4 hv = *(const v04_u32x4_a4*)(qh + H * 16);
        v16f16 out;
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            const uint32_t q5 = ((lv[g] >> sh) & 0x0F0F0F0Fu) |
                                (((hv[g] >> ib) & 0x01010101u) << 4);
            out[4 * g + 0] = (_Float16)fmaf(d1, (float)((q5 >>  0) & 0x1Fu), -m1);
            out[4 * g + 1] = (_Float16)fmaf(d1, (float)((q5 >>  8) & 0x1Fu), -m1);
            out[4 * g + 2] = (_Float16)fmaf(d1, (float)((q5 >> 16) & 0x1Fu), -m1);
            out[4 * g + 3] = (_Float16)fmaf(d1, (float)((q5 >> 24) & 0x1Fu), -m1);
        }
        return out;
    }
};

// ---- Q6_K (210 B / 256, 2-byte aligned) ----
template <>
struct V04SubBlk<(int)gx::kT_Q6_K> {
    const uint8_t* ql;
    const uint8_t* qh;
    float d0, d1;
    int lsh, qsh;
    __device__ __forceinline__ void init(const uint8_t* row, const uint16_t*, int64_t sb) {
        const uint8_t* blk = row + (sb >> 3) * 210;
        const int ib = (int)(sb & 7);
        const int n = ib >> 2, qtr = ib & 3;
        ql  = blk + n * 64 + ((qtr & 1) ? 32 : 0);
        qh  = blk + 128 + n * 32;
        lsh = (qtr < 2) ? 0 : 4;
        qsh = 2 * qtr;
        const uint16_t sc16 = v04_ld_u16_u(blk + 192 + n * 8 + 2 * qtr);
        const float d = v04_h2f(v04_ld_u16_u(blk + 208));
        d0 = d * (float)(int8_t)(sc16 & 0xFFu);
        d1 = d * (float)(int8_t)(sc16 >> 8);
    }
    template <int H>
    __device__ __forceinline__ v16f16 half() const {
        uint32_t qlw[4], qhw[4];
        v04_ld_16B_a2(ql + H * 16, qlw);
        v04_ld_16B_a2(qh + H * 16, qhw);
        const float ds = (H == 0) ? d0 : d1;
        v16f16 out;
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            const uint32_t q6 = ((qlw[g] >> lsh) & 0x0F0F0F0Fu) |
                                (((qhw[g] >> qsh) & 0x03030303u) << 4);
            out[4 * g + 0] = (_Float16)(ds * (float)((int)((q6 >>  0) & 0x3Fu) - 32));
            out[4 * g + 1] = (_Float16)(ds * (float)((int)((q6 >>  8) & 0x3Fu) - 32));
            out[4 * g + 2] = (_Float16)(ds * (float)((int)((q6 >> 16) & 0x3Fu) - 32));
            out[4 * g + 3] = (_Float16)(ds * (float)((int)((q6 >> 24) & 0x3Fu) - 32));
        }
        return out;
    }
};

// ---- Q8_0 (34 B / 32, 2-byte aligned) ----
template <>
struct V04SubBlk<(int)gx::kT_Q8_0> {
    const uint8_t* qs;
    float d;
    __device__ __forceinline__ void init(const uint8_t* row, const uint16_t*, int64_t sb) {
        const uint8_t* blk = row + sb * 34;
        d  = v04_h2f(v04_ld_u16_u(blk));
        qs = blk + 2;
    }
    template <int H>
    __device__ __forceinline__ v16f16 half() const {
        uint32_t qw[4];
        v04_ld_16B_a2(qs + H * 16, qw);
        v16f16 out;
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            const uint32_t q = qw[g];
            out[4 * g + 0] = (_Float16)(d * (float)(int8_t)(q >>  0));
            out[4 * g + 1] = (_Float16)(d * (float)(int8_t)(q >>  8));
            out[4 * g + 2] = (_Float16)(d * (float)(int8_t)(q >> 16));
            out[4 * g + 3] = (_Float16)(d * (float)(int8_t)(q >> 24));
        }
        return out;
    }
};

// ---- IQ4_XS (136 B / 256, 4-byte aligned, v_perm_b32 codebook) ----
template <>
struct V04SubBlk<(int)gx::kT_IQ4_XS> {
    uint32_t q[4];
    float dl;
    __device__ __forceinline__ void init(const uint8_t* row, const uint16_t*, int64_t sb) {
        const uint8_t* blk = row + (sb >> 3) * 136;
        const int ib = (int)(sb & 7);
        const float d = v04_h2f(v04_ld_u16_u(blk));
        const uint32_t sh = v04_ld_u16_u(blk + 2);
        const uint32_t sl = v04_ld_u32_u(blk + 4);
        const int ls = (int)((sl >> (4 * ib)) & 0xFu) | (int)(((sh >> (2 * ib)) & 3u) << 4);
        dl = d * (float)(ls - 32);
        const v04_u32x4_a4 qv = *(const v04_u32x4_a4*)(blk + 8 + 16 * ib);
        q[0] = qv[0]; q[1] = qv[1]; q[2] = qv[2]; q[3] = qv[3];
    }
    template <int H>
    __device__ __forceinline__ v16f16 half() const {
        v16f16 out;
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            const uint32_t nibs = (H == 0) ? (q[g] & 0x0F0F0F0Fu) : ((q[g] >> 4) & 0x0F0F0F0Fu);
            const uint32_t w = v04_lut4_iq4nl(nibs);
            out[4 * g + 0] = (_Float16)(dl * (float)(int8_t)(w >>  0));
            out[4 * g + 1] = (_Float16)(dl * (float)(int8_t)(w >>  8));
            out[4 * g + 2] = (_Float16)(dl * (float)(int8_t)(w >> 16));
            out[4 * g + 3] = (_Float16)(dl * (float)(int8_t)(w >> 24));
        }
        return out;
    }
};

// ---- IQ4_NL (18 B / 32, 2-byte aligned, v_perm_b32 codebook) ----
template <>
struct V04SubBlk<(int)gx::kT_IQ4_NL> {
    uint32_t q[4];
    float d;
    __device__ __forceinline__ void init(const uint8_t* row, const uint16_t*, int64_t sb) {
        const uint8_t* blk = row + sb * 18;
        d = v04_h2f(v04_ld_u16_u(blk));
        v04_ld_16B_a2(blk + 2, q);
    }
    template <int H>
    __device__ __forceinline__ v16f16 half() const {
        v16f16 out;
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            const uint32_t nibs = (H == 0) ? (q[g] & 0x0F0F0F0Fu) : ((q[g] >> 4) & 0x0F0F0F0Fu);
            const uint32_t w = v04_lut4_iq4nl(nibs);
            out[4 * g + 0] = (_Float16)(d * (float)(int8_t)(w >>  0));
            out[4 * g + 1] = (_Float16)(d * (float)(int8_t)(w >>  8));
            out[4 * g + 2] = (_Float16)(d * (float)(int8_t)(w >> 16));
            out[4 * g + 3] = (_Float16)(d * (float)(int8_t)(w >> 24));
        }
        return out;
    }
};

// ---- IQ3_S (110 B / 256, 2-byte aligned, 512-entry grid, NO v_perm_b32) ----
template <>
struct V04SubBlk<(int)gx::kT_IQ3_S> {
    const uint8_t* qs;
    const uint8_t* sgp;
    uint32_t qhb;
    float db;
    __device__ __forceinline__ void init(const uint8_t* row, const uint16_t*, int64_t sb) {
        const uint8_t* blk = row + (sb >> 3) * 110;
        const int ib = (int)(sb & 7);
        const int pair = ib >> 1, h = ib & 1;
        const float d = v04_h2f(v04_ld_u16_u(blk));
        const int scb = blk[106 + pair];
        db  = d * (1.0f + 2.0f * (float)(h == 0 ? (scb & 0xf) : (scb >> 4)));
        qhb = blk[66 + 2 * pair + h];
        qs  = blk + 2 + 16 * pair + 8 * h;
        sgp = blk + 74 + 8 * pair + 4 * h;
    }
    template <int H>
    __device__ __forceinline__ v16f16 half() const {
        v16f16 out;
#pragma unroll
        for (int ll = 0; ll < 2; ++ll) {
            const int l = H * 2 + ll;
            const uint32_t i1 = (uint32_t)qs[2 * l + 0] | ((qhb << (8 - 2 * l)) & 256u);
            const uint32_t i2 = (uint32_t)qs[2 * l + 1] | ((qhb << (7 - 2 * l)) & 256u);
            const uint32_t g1 = gxiq::iq3s_grid[i1 & 511u];
            const uint32_t g2 = gxiq::iq3s_grid[i2 & 511u];
            const uint8_t sg = sgp[l];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float w1 = (float)(int)((g1 >> (8 * j)) & 0xFFu);
                const float w2 = (float)(int)((g2 >> (8 * j)) & 0xFFu);
                const float s1 = (sg & (1u << j)) ? -db : db;
                const float s2 = (sg & (1u << (j + 4))) ? -db : db;
                out[8 * ll + j]     = (_Float16)(s1 * w1);
                out[8 * ll + j + 4] = (_Float16)(s2 * w2);
            }
        }
        return out;
    }
};

// ---- IQ2_S (82 B / 256, 2-byte aligned, 1024-entry u64 grid, NO v_perm_b32) ----
template <>
struct V04SubBlk<(int)gx::kT_IQ2_S> {
    const uint8_t* qs_g;
    const uint8_t* qs_s;
    uint32_t qhb;
    float db0, db1;
    __device__ __forceinline__ void init(const uint8_t* row, const uint16_t*, int64_t sb) {
        const uint8_t* blk = row + (sb >> 3) * 82;
        const int ib = (int)(sb & 7);
        const float d = v04_h2f(v04_ld_u16_u(blk));
        const uint8_t sc = blk[74 + ib];
        db0  = d * (0.5f + (float)(sc & 0xf)) * 0.25f;
        db1  = d * (0.5f + (float)(sc >> 4))  * 0.25f;
        qhb  = blk[66 + ib];
        qs_g = blk + 2 + 4 * ib;
        qs_s = blk + 34 + 4 * ib;
    }
    template <int H>
    __device__ __forceinline__ v16f16 half() const {
        const float dl = (H == 0) ? db0 : db1;
        v16f16 out;
#pragma unroll
        for (int ll = 0; ll < 2; ++ll) {
            const int l = H * 2 + ll;
            const uint32_t gi = (uint32_t)qs_g[l] | ((qhb << (8 - 2 * l)) & 0x300u);
            const uint64_t g = gxiq::iq2s_grid[gi & 1023u];
            const uint8_t sg = qs_s[l];
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float w = (float)(int)((g >> (8 * j)) & 0xFFull);
                const float s = (sg & (1u << j)) ? -dl : dl;
                out[8 * ll + j] = (_Float16)(s * w);
            }
        }
        return out;
    }
};

// ---- IQ3_XXS (98 B / 256, 2-byte aligned, UB-free aux32 load) ----
template <>
struct V04SubBlk<(int)gx::kT_IQ3_XXS> {
    const uint8_t* qs;
    uint32_t aux32;
    float db;
    __device__ __forceinline__ void init(const uint8_t* row, const uint16_t*, int64_t sb) {
        const uint8_t* blk = row + (sb >> 3) * 98;
        const int ib = (int)(sb & 7);
        const float d = v04_h2f(v04_ld_u16_u(blk));
        aux32 = v04_ld_u32_u(blk + 66 + 4 * ib);  // GUARDRAILS §1.10
        db    = d * (0.5f + (float)(aux32 >> 28)) * 0.5f;
        qs    = blk + 2 + 8 * ib;
    }
    template <int H>
    __device__ __forceinline__ v16f16 half() const {
        v16f16 out;
#pragma unroll
        for (int ll = 0; ll < 2; ++ll) {
            const int l = H * 2 + ll;
            const uint8_t sg = gxiq::ksigns_iq2xs[(aux32 >> (7 * l)) & 127u];
            const uint32_t g1 = gxiq::iq3xxs_grid[qs[2 * l + 0]];
            const uint32_t g2 = gxiq::iq3xxs_grid[qs[2 * l + 1]];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float w1 = (float)(int)((g1 >> (8 * j)) & 0xFFu);
                const float w2 = (float)(int)((g2 >> (8 * j)) & 0xFFu);
                const float s1 = (sg & (1u << j)) ? -db : db;
                const float s2 = (sg & (1u << (j + 4))) ? -db : db;
                out[8 * ll + j]     = (_Float16)(s1 * w1);
                out[8 * ll + j + 4] = (_Float16)(s2 * w2);
            }
        }
        return out;
    }
};

// ---- Q5_0 (22 B / 32, 2-byte aligned, UB-free qh load) ----
template <>
struct V04SubBlk<(int)gx::kT_Q5_0> {
    uint32_t q[4];
    uint32_t qh;
    float d;
    __device__ __forceinline__ void init(const uint8_t* row, const uint16_t*, int64_t sb) {
        const uint8_t* blk = row + sb * 22;
        d  = v04_h2f(v04_ld_u16_u(blk));
        qh = v04_ld_u32_u(blk + 2);  // GUARDRAILS §1.10
        v04_ld_16B_a2(blk + 6, q);
    }
    template <int H>
    __device__ __forceinline__ v16f16 half() const {
        v16f16 out;
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            const uint32_t q4 = q[g];
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int j = 4 * g + k;
                const uint32_t qb = (q4 >> (8 * k)) & 0xFFu;
                const int nib = (H == 0) ? (int)(qb & 0x0Fu) : (int)(qb >> 4);
                const int xh  = (H == 0) ? (int)(((qh >> j) << 4) & 0x10u)
                                         : (int)((qh >> (j + 12)) & 0x10u);
                out[j] = (_Float16)(d * ((float)(nib | xh) - 16.0f));
            }
        }
        return out;
    }
};

// ---- Q5_1 (24 B / 32, 4-byte aligned) ----
template <>
struct V04SubBlk<(int)gx::kT_Q5_1> {
    uint32_t q[4];
    uint32_t qh;
    float d, m;
    __device__ __forceinline__ void init(const uint8_t* row, const uint16_t*, int64_t sb) {
        const uint8_t* blk = row + sb * 24;
        d  = v04_h2f(v04_ld_u16_u(blk));
        m  = v04_h2f(v04_ld_u16_u(blk + 2));
        qh = v04_ld_u32_u(blk + 4);
        const v04_u32x4_a4 qv = *(const v04_u32x4_a4*)(blk + 8);
        q[0] = qv[0]; q[1] = qv[1]; q[2] = qv[2]; q[3] = qv[3];
    }
    template <int H>
    __device__ __forceinline__ v16f16 half() const {
        v16f16 out;
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            const uint32_t q4 = q[g];
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int j = 4 * g + k;
                const uint32_t qb = (q4 >> (8 * k)) & 0xFFu;
                const int nib = (H == 0) ? (int)(qb & 0x0Fu) : (int)(qb >> 4);
                const int xh  = (H == 0) ? (int)(((qh >> j) << 4) & 0x10u)
                                         : (int)((qh >> (j + 12)) & 0x10u);
                out[j] = (_Float16)fmaf(d, (float)(nib | xh), m);
            }
        }
        return out;
    }
};

// ---- Q4_0 (18 B / 32, 2-byte aligned) ----
template <>
struct V04SubBlk<(int)gx::kT_Q4_0> {
    uint32_t q[4];
    float d;
    __device__ __forceinline__ void init(const uint8_t* row, const uint16_t*, int64_t sb) {
        const uint8_t* blk = row + sb * 18;
        d = v04_h2f(v04_ld_u16_u(blk));
        v04_ld_16B_a2(blk + 2, q);
    }
    template <int H>
    __device__ __forceinline__ v16f16 half() const {
        v16f16 out;
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            const uint32_t q4 = q[g];
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const uint32_t qb = (q4 >> (8 * k)) & 0xFFu;
                const int nib = (H == 0) ? (int)(qb & 0x0Fu) : (int)(qb >> 4);
                out[4 * g + k] = (_Float16)(d * (float)(nib - 8));
            }
        }
        return out;
    }
};

// ---- Q2_0 (18 B / 64, 2-byte aligned, 1-op v_perm_b32 LUT) ----
template <>
struct V04SubBlk<(int)gx::kT_Q2_0> {
    uint32_t w0, w1;
    float d;
    __device__ __forceinline__ void init(const uint8_t* row, const uint16_t*, int64_t sb) {
        const uint8_t* blk = row + (sb >> 1) * 18;
        const int h = (int)(sb & 1);
        d  = v04_h2f(v04_ld_u16_u(blk));
        const uint8_t* qs = blk + 2 + 8 * h;
        w0 = v04_ld_u32_u(qs + 0);
        w1 = v04_ld_u32_u(qs + 4);
    }
    template <int H>
    __device__ __forceinline__ v16f16 half() const {
        const uint32_t ww = (H == 0) ? w0 : w1;
        v16f16 out;
#pragma unroll
        for (int b = 0; b < 4; ++b) {
            const uint32_t qb = (ww >> (8 * b)) & 0xFFu;
            const uint32_t codes =
                (qb & 0x03u) |
                (((qb >> 2) & 0x03u) << 8) |
                (((qb >> 4) & 0x03u) << 16) |
                (((qb >> 6) & 0x03u) << 24);
            const uint32_t lut = v04_lut2_q20(codes);
            out[4 * b + 0] = (_Float16)(d * (float)(int8_t)(lut >>  0));
            out[4 * b + 1] = (_Float16)(d * (float)(int8_t)(lut >>  8));
            out[4 * b + 2] = (_Float16)(d * (float)(int8_t)(lut >> 16));
            out[4 * b + 3] = (_Float16)(d * (float)(int8_t)(lut >> 24));
        }
        return out;
    }
};

// ---- Q2SoA (kV04WtQ2SoA == -1, SoA packed Q2_0, 1-op v_perm_b32 LUT) ----
template <>
struct V04SubBlk<kV04WtQ2SoA> {
    uint32_t w0, w1;
    float d;
    __device__ __forceinline__ void init(const uint8_t* codes_row, const uint16_t* sc_row, int64_t sb) {
        w0 = v04_ld_u32_u(codes_row + sb * 8 + 0);
        w1 = v04_ld_u32_u(codes_row + sb * 8 + 4);
        d  = v04_h2f(sc_row[sb >> 1]);
    }
    template <int H>
    __device__ __forceinline__ v16f16 half() const {
        const uint32_t ww = (H == 0) ? w0 : w1;
        v16f16 out;
#pragma unroll
        for (int b = 0; b < 4; ++b) {
            const uint32_t qb = (ww >> (8 * b)) & 0xFFu;
            const uint32_t codes =
                (qb & 0x03u) |
                (((qb >> 2) & 0x03u) << 8) |
                (((qb >> 4) & 0x03u) << 16) |
                (((qb >> 6) & 0x03u) << 24);
            const uint32_t lut = v04_lut2_q20(codes);
            out[4 * b + 0] = (_Float16)(d * (float)(int8_t)(lut >>  0));
            out[4 * b + 1] = (_Float16)(d * (float)(int8_t)(lut >>  8));
            out[4 * b + 2] = (_Float16)(d * (float)(int8_t)(lut >> 16));
            out[4 * b + 3] = (_Float16)(d * (float)(int8_t)(lut >> 24));
        }
        return out;
    }
};

template <int WT>
__device__ __forceinline__ void v04_dequant_to_swz_lds(
    const uint8_t* row, const uint16_t* q2_sc, int64_t sb, uint4 sm[][4], int lr) {
    V04SubBlk<WT> sub;
    sub.init(row, q2_sc, sb);
    const int s = (lr >> 1) & 3;
    uint4 u0, u1;
    v04_v16f16_to_u4x2(sub.template half<0>(), u0, u1);
    sm[lr][0 ^ s] = u0;
    sm[lr][1 ^ s] = u1;
    __builtin_amdgcn_sched_barrier(0);
    v04_v16f16_to_u4x2(sub.template half<1>(), u0, u1);
    sm[lr][2 ^ s] = u0;
    sm[lr][3 ^ s] = u1;
}

// ============================================================================
// 4. Single-Source INT8 Unpacker (Opt-In `iu8` WMMA + 0-ULP Matching `sdot4`)
//    Supports Q4_K, Q5_K, Q6_K, Q8_0, IQ4_XS, IQ4_NL.
// ============================================================================
struct V04Iu8Row {
    v4i32 a;     // 16 signed int8 codes (elements 0..15)
    v4i32 b;     // 16 signed int8 codes (elements 16..31)
    float fa;    // scale for 0..15 (and 16..31 except Q6_K)
    float fb;    // scale for 16..31 (Q6_K)
    float fm;    // min scale (Q4_K, Q5_K; 0 otherwise)
};

template <int WT>
struct V04Iu8Traits {
    static constexpr bool kHasMin   = (WT == (int)gx::kT_Q4_K || WT == (int)gx::kT_Q5_K);
    static constexpr bool kSplit16  = (WT == (int)gx::kT_Q6_K);
};

template <int WT>
__device__ __forceinline__ V04Iu8Row v04_load_iu8_sb(const uint8_t* row, int64_t sb) {
    V04Iu8Row r{};
    if constexpr (WT == (int)gx::kT_Q4_K) {
        const uint8_t* blk = row + (sb >> 3) * 144;
        const int ib = (int)(sb & 7);
        const int sh = (ib & 1) ? 4 : 0;
        const uint8_t* q = blk + 16 + (ib >> 1) * 32;
        const v04_u32x4_a4 q0 = *(const v04_u32x4_a4*)(q + 0);
        const v04_u32x4_a4 q1 = *(const v04_u32x4_a4*)(q + 16);
        r.a = v4i32{(int)((q0[0] >> sh) & 0x0F0F0F0Fu), (int)((q0[1] >> sh) & 0x0F0F0F0Fu),
                    (int)((q0[2] >> sh) & 0x0F0F0F0Fu), (int)((q0[3] >> sh) & 0x0F0F0F0Fu)};
        r.b = v4i32{(int)((q1[0] >> sh) & 0x0F0F0F0Fu), (int)((q1[1] >> sh) & 0x0F0F0F0Fu),
                    (int)((q1[2] >> sh) & 0x0F0F0F0Fu), (int)((q1[3] >> sh) & 0x0F0F0F0Fu)};
        const float d = v04_h2f(v04_ld_u16_u(blk));
        const float dmin = v04_h2f(v04_ld_u16_u(blk + 2));
        uint8_t sc = 0, m = 0;
        gx::get_scale_min_k4(ib, blk + 4, &sc, &m);
        r.fa = r.fb = d * (float)sc;
        r.fm = dmin * (float)m;
    } else if constexpr (WT == (int)gx::kT_Q5_K) {
        const uint8_t* blk = row + (sb >> 3) * 176;
        const int ib = (int)(sb & 7);
        const int sh = (ib & 1) ? 4 : 0;
        const uint8_t* ql = blk + 48 + (ib >> 1) * 32;
        const uint8_t* qh = blk + 16;
        const v04_u32x4_a4 l0 = *(const v04_u32x4_a4*)(ql + 0);
        const v04_u32x4_a4 l1 = *(const v04_u32x4_a4*)(ql + 16);
        const v04_u32x4_a4 h0 = *(const v04_u32x4_a4*)(qh + 0);
        const v04_u32x4_a4 h1 = *(const v04_u32x4_a4*)(qh + 16);
        auto mk = [&](uint32_t lv, uint32_t hv) -> int {
            return (int)(((lv >> sh) & 0x0F0F0F0Fu) | (((hv >> ib) & 0x01010101u) << 4));
        };
        r.a = v4i32{mk(l0[0], h0[0]), mk(l0[1], h0[1]), mk(l0[2], h0[2]), mk(l0[3], h0[3])};
        r.b = v4i32{mk(l1[0], h1[0]), mk(l1[1], h1[1]), mk(l1[2], h1[2]), mk(l1[3], h1[3])};
        const float d = v04_h2f(v04_ld_u16_u(blk));
        const float dmin = v04_h2f(v04_ld_u16_u(blk + 2));
        uint8_t sc = 0, m = 0;
        gx::get_scale_min_k4(ib, blk + 4, &sc, &m);
        r.fa = r.fb = d * (float)sc;
        r.fm = dmin * (float)m;
    } else if constexpr (WT == (int)gx::kT_Q6_K) {
        const uint8_t* blk = row + (sb >> 3) * 210;
        const int ib = (int)(sb & 7);
        const int n = ib >> 2, qtr = ib & 3;
        const int lsh = (qtr < 2) ? 0 : 4, qsh = 2 * qtr;
        const uint8_t* ql = blk + n * 64 + ((qtr & 1) ? 32 : 0);
        const uint8_t* qh = blk + 128 + n * 32;
        uint32_t ql0[4], ql1[4], qh0[4], qh1[4];
        v04_ld_16B_a2(ql + 0, ql0);
        v04_ld_16B_a2(qh + 0, qh0);
        v04_ld_16B_a2(ql + 16, ql1);
        v04_ld_16B_a2(qh + 16, qh1);
        auto mk = [&](uint32_t lv, uint32_t hv) -> int {
            const uint32_t u = ((lv >> lsh) & 0x0F0F0F0Fu) | (((hv >> qsh) & 0x03030303u) << 4);
            // Subtract 32 per signed byte without cross-byte borrow (u_byte in [0..63])
            return (int)(((u | 0x80808080u) - 0x20202020u) ^ 0x80808080u);
        };
        r.a = v4i32{mk(ql0[0], qh0[0]), mk(ql0[1], qh0[1]), mk(ql0[2], qh0[2]), mk(ql0[3], qh0[3])};
        r.b = v4i32{mk(ql1[0], qh1[0]), mk(ql1[1], qh1[1]), mk(ql1[2], qh1[2]), mk(ql1[3], qh1[3])};
        const uint16_t sc16 = v04_ld_u16_u(blk + 192 + n * 8 + 2 * qtr);
        const float d = v04_h2f(v04_ld_u16_u(blk + 208));
        r.fa = d * (float)(int8_t)(sc16 & 0xFFu);
        r.fb = d * (float)(int8_t)(sc16 >> 8);
        r.fm = 0.0f;
    } else if constexpr (WT == (int)gx::kT_Q8_0) {
        const uint8_t* blk = row + sb * 34;
        uint32_t q0[4], q1[4];
        v04_ld_16B_a2(blk + 2, q0);
        v04_ld_16B_a2(blk + 18, q1);
        r.a = v4i32{(int)q0[0], (int)q0[1], (int)q0[2], (int)q0[3]};
        r.b = v4i32{(int)q1[0], (int)q1[1], (int)q1[2], (int)q1[3]};
        r.fa = r.fb = v04_h2f(v04_ld_u16_u(blk));
        r.fm = 0.0f;
    } else if constexpr (WT == (int)gx::kT_IQ4_XS) {
        const uint8_t* blk = row + (sb >> 3) * 136;
        const int ib = (int)(sb & 7);
        const v04_u32x4_a4 qv = *(const v04_u32x4_a4*)(blk + 8 + 16 * ib);
        r.a = v4i32{(int)v04_lut4_iq4nl(qv[0] & 0x0F0F0F0Fu),
                    (int)v04_lut4_iq4nl(qv[1] & 0x0F0F0F0Fu),
                    (int)v04_lut4_iq4nl(qv[2] & 0x0F0F0F0Fu),
                    (int)v04_lut4_iq4nl(qv[3] & 0x0F0F0F0Fu)};
        r.b = v4i32{(int)v04_lut4_iq4nl((qv[0] >> 4) & 0x0F0F0F0Fu),
                    (int)v04_lut4_iq4nl((qv[1] >> 4) & 0x0F0F0F0Fu),
                    (int)v04_lut4_iq4nl((qv[2] >> 4) & 0x0F0F0F0Fu),
                    (int)v04_lut4_iq4nl((qv[3] >> 4) & 0x0F0F0F0Fu)};
        const float d = v04_h2f(v04_ld_u16_u(blk));
        const uint32_t sh = v04_ld_u16_u(blk + 2);
        const uint32_t sl = v04_ld_u32_u(blk + 4);
        const int ls = (int)((sl >> (4 * ib)) & 0xFu) | (int)(((sh >> (2 * ib)) & 3u) << 4);
        r.fa = r.fb = d * (float)(ls - 32);
        r.fm = 0.0f;
    } else if constexpr (WT == (int)gx::kT_IQ4_NL) {
        const uint8_t* blk = row + sb * 18;
        uint32_t qv[4];
        v04_ld_16B_a2(blk + 2, qv);
        r.a = v4i32{(int)v04_lut4_iq4nl(qv[0] & 0x0F0F0F0Fu),
                    (int)v04_lut4_iq4nl(qv[1] & 0x0F0F0F0Fu),
                    (int)v04_lut4_iq4nl(qv[2] & 0x0F0F0F0Fu),
                    (int)v04_lut4_iq4nl(qv[3] & 0x0F0F0F0Fu)};
        r.b = v4i32{(int)v04_lut4_iq4nl((qv[0] >> 4) & 0x0F0F0F0Fu),
                    (int)v04_lut4_iq4nl((qv[1] >> 4) & 0x0F0F0F0Fu),
                    (int)v04_lut4_iq4nl((qv[2] >> 4) & 0x0F0F0F0Fu),
                    (int)v04_lut4_iq4nl((qv[3] >> 4) & 0x0F0F0F0Fu)};
        r.fa = r.fb = v04_h2f(v04_ld_u16_u(blk));
        r.fm = 0.0f;
    }
    return r;
}

// v0.5.1 Track R4: Half-wave `shfl_xor16` deduplicated INT8 weight unpacker (`0-ULP` bit-identical
// to `v04_load_iu8_sb<WT>`). Lanes `0..15` (`hi==0`) load/unpack elements `0..15` + block scales;
// lanes `16..31` (`hi==1`) load/unpack elements `16..31` (2x fewer global loads, 2x fewer scale
// decodes, 2x fewer `v_perm_b32` LUT calls on IQ4_XS/IQ4_NL), then exchange via `permlanex16`.
template <int WT>
__device__ __forceinline__ V04Iu8Row v04_load_iu8_sb_dedup(const uint8_t* row, int64_t sb, int hi) {
    V04Iu8Row r{};
    if constexpr (WT == (int)gx::kT_Q4_K) {
        const uint8_t* blk = row + (sb >> 3) * 144;
        const int ib = (int)(sb & 7);
        const int sh = (ib & 1) ? 4 : 0;
        const uint8_t* q = blk + 16 + (ib >> 1) * 32 + hi * 16;
        const v04_u32x4_a4 qv = *(const v04_u32x4_a4*)q;
        const v4i32 mine = v4i32{(int)((qv[0] >> sh) & 0x0F0F0F0Fu),
                                 (int)((qv[1] >> sh) & 0x0F0F0F0Fu),
                                 (int)((qv[2] >> sh) & 0x0F0F0F0Fu),
                                 (int)((qv[3] >> sh) & 0x0F0F0F0Fu)};
        const v4i32 oth = v4i32{v04_moe_shfl_xor16(mine[0]), v04_moe_shfl_xor16(mine[1]),
                                v04_moe_shfl_xor16(mine[2]), v04_moe_shfl_xor16(mine[3])};
        r.a = (hi == 0) ? mine : oth;
        r.b = (hi == 0) ? oth  : mine;
        float fa = 0.0f, fm = 0.0f;
        if (hi == 0) {
            const float d = v04_h2f(v04_ld_u16_u(blk));
            const float dmin = v04_h2f(v04_ld_u16_u(blk + 2));
            uint8_t sc = 0, m = 0;
            gx::get_scale_min_k4(ib, blk + 4, &sc, &m);
            fa = d * (float)sc;
            fm = dmin * (float)m;
        }
        const float fa_o = v04_moe_shfl_xor16_f(fa);
        const float fm_o = v04_moe_shfl_xor16_f(fm);
        r.fa = r.fb = (hi == 0) ? fa : fa_o;
        r.fm        = (hi == 0) ? fm : fm_o;
    } else if constexpr (WT == (int)gx::kT_Q5_K) {
        const uint8_t* blk = row + (sb >> 3) * 176;
        const int ib = (int)(sb & 7);
        const int sh = (ib & 1) ? 4 : 0;
        const uint8_t* ql = blk + 48 + (ib >> 1) * 32 + hi * 16;
        const uint8_t* qh = blk + 16 + hi * 16;
        const v04_u32x4_a4 lv = *(const v04_u32x4_a4*)ql;
        const v04_u32x4_a4 hv = *(const v04_u32x4_a4*)qh;
        auto mk = [&](uint32_t l, uint32_t h) -> int {
            return (int)(((l >> sh) & 0x0F0F0F0Fu) | (((h >> ib) & 0x01010101u) << 4));
        };
        const v4i32 mine = v4i32{mk(lv[0], hv[0]), mk(lv[1], hv[1]), mk(lv[2], hv[2]), mk(lv[3], hv[3])};
        const v4i32 oth  = v4i32{v04_moe_shfl_xor16(mine[0]), v04_moe_shfl_xor16(mine[1]),
                                 v04_moe_shfl_xor16(mine[2]), v04_moe_shfl_xor16(mine[3])};
        r.a = (hi == 0) ? mine : oth;
        r.b = (hi == 0) ? oth  : mine;
        float fa = 0.0f, fm = 0.0f;
        if (hi == 0) {
            const float d = v04_h2f(v04_ld_u16_u(blk));
            const float dmin = v04_h2f(v04_ld_u16_u(blk + 2));
            uint8_t sc = 0, m = 0;
            gx::get_scale_min_k4(ib, blk + 4, &sc, &m);
            fa = d * (float)sc;
            fm = dmin * (float)m;
        }
        const float fa_o = v04_moe_shfl_xor16_f(fa);
        const float fm_o = v04_moe_shfl_xor16_f(fm);
        r.fa = r.fb = (hi == 0) ? fa : fa_o;
        r.fm        = (hi == 0) ? fm : fm_o;
    } else if constexpr (WT == (int)gx::kT_Q6_K) {
        const uint8_t* blk = row + (sb >> 3) * 210;
        const int ib = (int)(sb & 7);
        const int n = ib >> 2, qtr = ib & 3;
        const int lsh = (qtr < 2) ? 0 : 4, qsh = 2 * qtr;
        const uint8_t* ql = blk + n * 64 + ((qtr & 1) ? 32 : 0) + hi * 16;
        const uint8_t* qh = blk + 128 + n * 32 + hi * 16;
        uint32_t qlw[4], qhw[4];
        v04_ld_16B_a2(ql, qlw);
        v04_ld_16B_a2(qh, qhw);
        auto mk = [&](uint32_t lv, uint32_t hv) -> int {
            const uint32_t u = ((lv >> lsh) & 0x0F0F0F0Fu) | (((hv >> qsh) & 0x03030303u) << 4);
            return (int)(((u | 0x80808080u) - 0x20202020u) ^ 0x80808080u);
        };
        const v4i32 mine = v4i32{mk(qlw[0], qhw[0]), mk(qlw[1], qhw[1]),
                                 mk(qlw[2], qhw[2]), mk(qlw[3], qhw[3])};
        const v4i32 oth  = v4i32{v04_moe_shfl_xor16(mine[0]), v04_moe_shfl_xor16(mine[1]),
                                 v04_moe_shfl_xor16(mine[2]), v04_moe_shfl_xor16(mine[3])};
        r.a = (hi == 0) ? mine : oth;
        r.b = (hi == 0) ? oth  : mine;
        float fa = 0.0f, fb = 0.0f;
        if (hi == 0) {
            const uint16_t sc16 = v04_ld_u16_u(blk + 192 + n * 8 + 2 * qtr);
            const float d = v04_h2f(v04_ld_u16_u(blk + 208));
            fa = d * (float)(int8_t)(sc16 & 0xFFu);
            fb = d * (float)(int8_t)(sc16 >> 8);
        }
        const float fa_o = v04_moe_shfl_xor16_f(fa);
        const float fb_o = v04_moe_shfl_xor16_f(fb);
        r.fa = (hi == 0) ? fa : fa_o;
        r.fb = (hi == 0) ? fb : fb_o;
        r.fm = 0.0f;
    } else if constexpr (WT == (int)gx::kT_Q8_0) {
        const uint8_t* blk = row + sb * 34;
        uint32_t qw[4];
        v04_ld_16B_a2(blk + 2 + hi * 16, qw);
        const v4i32 mine = v4i32{(int)qw[0], (int)qw[1], (int)qw[2], (int)qw[3]};
        const v4i32 oth  = v4i32{v04_moe_shfl_xor16(mine[0]), v04_moe_shfl_xor16(mine[1]),
                                 v04_moe_shfl_xor16(mine[2]), v04_moe_shfl_xor16(mine[3])};
        r.a = (hi == 0) ? mine : oth;
        r.b = (hi == 0) ? oth  : mine;
        float fa = 0.0f;
        if (hi == 0) fa = v04_h2f(v04_ld_u16_u(blk));
        const float fa_o = v04_moe_shfl_xor16_f(fa);
        r.fa = r.fb = (hi == 0) ? fa : fa_o;
        r.fm = 0.0f;
    } else if constexpr (WT == (int)gx::kT_IQ4_XS) {
        const uint8_t* blk = row + (sb >> 3) * 136;
        const int ib = (int)(sb & 7);
        const v04_u32x2_a4 qh2 = *(const v04_u32x2_a4*)(blk + 8 + 16 * ib + hi * 8);
        const uint32_t o0 = (uint32_t)v04_moe_shfl_xor16((int)qh2[0]);
        const uint32_t o1 = (uint32_t)v04_moe_shfl_xor16((int)qh2[1]);
        const uint32_t vx = (hi == 0) ? qh2[0] : o0;
        const uint32_t vy = (hi == 0) ? qh2[1] : o1;
        const uint32_t vz = (hi == 0) ? o0     : qh2[0];
        const uint32_t vw = (hi == 0) ? o1     : qh2[1];
        const int nsh = hi * 4;
        const v4i32 mine = v4i32{(int)v04_lut4_iq4nl((vx >> nsh) & 0x0F0F0F0Fu),
                                 (int)v04_lut4_iq4nl((vy >> nsh) & 0x0F0F0F0Fu),
                                 (int)v04_lut4_iq4nl((vz >> nsh) & 0x0F0F0F0Fu),
                                 (int)v04_lut4_iq4nl((vw >> nsh) & 0x0F0F0F0Fu)};
        const v4i32 oth  = v4i32{v04_moe_shfl_xor16(mine[0]), v04_moe_shfl_xor16(mine[1]),
                                 v04_moe_shfl_xor16(mine[2]), v04_moe_shfl_xor16(mine[3])};
        r.a = (hi == 0) ? mine : oth;
        r.b = (hi == 0) ? oth  : mine;
        float fa = 0.0f;
        if (hi == 0) {
            const float d = v04_h2f(v04_ld_u16_u(blk));
            const uint32_t sh = v04_ld_u16_u(blk + 2);
            const uint32_t sl = v04_ld_u32_u(blk + 4);
            const int ls = (int)((sl >> (4 * ib)) & 0xFu) | (int)(((sh >> (2 * ib)) & 3u) << 4);
            fa = d * (float)(ls - 32);
        }
        const float fa_o = v04_moe_shfl_xor16_f(fa);
        r.fa = r.fb = (hi == 0) ? fa : fa_o;
        r.fm = 0.0f;
    } else if constexpr (WT == (int)gx::kT_IQ4_NL) {
        const uint8_t* blk = row + sb * 18;
        uint32_t qh0 = 0u, qh1 = 0u;
        v04_ld_8B_a2(blk + 2 + hi * 8, qh0, qh1);
        const uint32_t o0 = (uint32_t)v04_moe_shfl_xor16((int)qh0);
        const uint32_t o1 = (uint32_t)v04_moe_shfl_xor16((int)qh1);
        const uint32_t vx = (hi == 0) ? qh0 : o0;
        const uint32_t vy = (hi == 0) ? qh1 : o1;
        const uint32_t vz = (hi == 0) ? o0  : qh0;
        const uint32_t vw = (hi == 0) ? o1  : qh1;
        const int nsh = hi * 4;
        const v4i32 mine = v4i32{(int)v04_lut4_iq4nl((vx >> nsh) & 0x0F0F0F0Fu),
                                 (int)v04_lut4_iq4nl((vy >> nsh) & 0x0F0F0F0Fu),
                                 (int)v04_lut4_iq4nl((vz >> nsh) & 0x0F0F0F0Fu),
                                 (int)v04_lut4_iq4nl((vw >> nsh) & 0x0F0F0F0Fu)};
        const v4i32 oth  = v4i32{v04_moe_shfl_xor16(mine[0]), v04_moe_shfl_xor16(mine[1]),
                                 v04_moe_shfl_xor16(mine[2]), v04_moe_shfl_xor16(mine[3])};
        r.a = (hi == 0) ? mine : oth;
        r.b = (hi == 0) ? oth  : mine;
        float fa = 0.0f;
        if (hi == 0) fa = v04_h2f(v04_ld_u16_u(blk));
        const float fa_o = v04_moe_shfl_xor16_f(fa);
        r.fa = r.fb = (hi == 0) ? fa : fa_o;
        r.fm = 0.0f;
    }
    return r;
}

// Single-source hoisted-`a_frag` 4-row-pass (`p = 0..3`) `iu8` WMMA accumulator step.
// Reuses register-resident `a_frag` `(xa, xb)` across all 4 16-row passes (`BM = 64`)
// with `v04_load_iu8_sb_dedup<WT>` -> 4x fewer smU.x stagings/barriers & a_frag LDS loads,
// 2x fewer weight loads/unpacks, 0-ULP bit-identical to 8-group `v04_iu8_row_sdot4`!
template <int WT>
__device__ __forceinline__ void v04_iu8_wmma_64row_step(
    const uint8_t* __restrict__ w_my, int64_t rstride16,
    int sb, int wid, int hi,
    v4i32 xa, v4i32 xb,
    const float (*__restrict__ sm_d)[8],
    const float (*__restrict__ sm_sy)[8],
    float acc[4][8]) {
    const v8i32 z = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
    for (int p = 0; p < 4; ++p) {
        __builtin_amdgcn_sched_barrier(0);
        const V04Iu8Row wr = v04_load_iu8_sb_dedup<WT>(w_my, sb, hi);
        __builtin_amdgcn_sched_barrier(0);
        if constexpr (V04Iu8Traits<WT>::kSplit16) {
            const v8i32 d0 = v04_wmma_iu8(xa, wr.a, z);
            __builtin_amdgcn_sched_barrier(0);
            const v8i32 d1 = v04_wmma_iu8(xb, wr.b, z);
            __builtin_amdgcn_sched_barrier(0);
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float d8 = sm_d[i * 2 + hi][wid];
                acc[p][i] = fmaf(d8, fmaf(wr.fb, (float)d1[i], wr.fa * (float)d0[i]), acc[p][i]);
            }
        } else {
            v8i32 d01 = v04_wmma_iu8(xa, wr.a, z);
            __builtin_amdgcn_sched_barrier(0);
            d01 = v04_wmma_iu8(xb, wr.b, d01);
            __builtin_amdgcn_sched_barrier(0);
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int tk_i = i * 2 + hi;
                const float d8 = sm_d[tk_i][wid];
                if constexpr (V04Iu8Traits<WT>::kHasMin) {
                    const float sy = sm_sy[tk_i][wid];
                    acc[p][i] = fmaf(d8, fmaf(wr.fa, (float)d01[i], -(wr.fm * sy)), acc[p][i]);
                } else {
                    acc[p][i] = fmaf(d8 * wr.fa, (float)d01[i], acc[p][i]);
                }
            }
        }
        w_my += rstride16;
        // Zero-instruction IR/MIR serialization tie between p=0..3 passes so LLVM frees each
        // pass's `wr`/`d01` temporaries before starting the next pass (-30..-53 VGPRs, 0 spills!).
        asm volatile(""
                     : "+v"(w_my),
                       "+v"(acc[p][0]), "+v"(acc[p][1]), "+v"(acc[p][2]), "+v"(acc[p][3]),
                       "+v"(acc[p][4]), "+v"(acc[p][5]), "+v"(acc[p][6]), "+v"(acc[p][7])
                     :: "memory");
    }
    __builtin_amdgcn_sched_barrier(0);
}

// 8-group x 4-lane sdot4 single-row dot matching 8-wave `v_wmma_i32_16x16x16_iu8_w32`
// + 8-way binary tree reduction at EXACT 0-ULP!
template <int WT, int K_DIM>
__device__ __forceinline__ float v04_iu8_row_sdot4(
    const uint8_t* __restrict__ row, const gxi::BlockQ8_1* __restrict__ bq, int lane) {
    static constexpr int kNsb = K_DIM >> 5;
    const int jb = lane >> 2;   // 0..7 (matches wave jb in Heavy iu8 WMMA)
    const int q  = lane & 3;    // 0..3 (4 lanes x 8 weights = 32 weights/sub-block)
    const int qh = q >> 1;      // 0 = first 16, 1 = second 16
    const int qp = q & 1;       // 0 = words 0..1, 1 = words 2..3

    float acc = 0.0f;
    for (int sb = jb; sb < kNsb; sb += 8) {
        int w0 = 0, w1 = 0;
        float fa = 0.0f, fb = 0.0f, fm = 0.0f;
        if constexpr (WT == (int)gx::kT_Q4_K) {
            const uint8_t* blk = row + (sb >> 3) * 144;
            const int ib = sb & 7, sh = (ib & 1) ? 4 : 0;
            const uint8_t* qp_ptr = blk + 16 + (ib >> 1) * 32 + q * 8;
            w0 = (int)((v04_ld_u32_u(qp_ptr + 0) >> sh) & 0x0F0F0F0Fu);
            w1 = (int)((v04_ld_u32_u(qp_ptr + 4) >> sh) & 0x0F0F0F0Fu);
            const float d = v04_h2f(v04_ld_u16_u(blk));
            const float dmin = v04_h2f(v04_ld_u16_u(blk + 2));
            uint8_t sc = 0, m = 0;
            gx::get_scale_min_k4(ib, blk + 4, &sc, &m);
            fa = d * (float)sc;
            fm = dmin * (float)m;
        } else if constexpr (WT == (int)gx::kT_Q5_K) {
            const uint8_t* blk = row + (sb >> 3) * 176;
            const int ib = sb & 7, sh = (ib & 1) ? 4 : 0;
            const uint8_t* lp = blk + 48 + (ib >> 1) * 32 + q * 8;
            const uint8_t* hp = blk + 16 + q * 8;
            w0 = (int)(((v04_ld_u32_u(lp + 0) >> sh) & 0x0F0F0F0Fu) |
                       (((v04_ld_u32_u(hp + 0) >> ib) & 0x01010101u) << 4));
            w1 = (int)(((v04_ld_u32_u(lp + 4) >> sh) & 0x0F0F0F0Fu) |
                       (((v04_ld_u32_u(hp + 4) >> ib) & 0x01010101u) << 4));
            const float d = v04_h2f(v04_ld_u16_u(blk));
            const float dmin = v04_h2f(v04_ld_u16_u(blk + 2));
            uint8_t sc = 0, m = 0;
            gx::get_scale_min_k4(ib, blk + 4, &sc, &m);
            fa = d * (float)sc;
            fm = dmin * (float)m;
        } else if constexpr (WT == (int)gx::kT_Q6_K) {
            const uint8_t* blk = row + (sb >> 3) * 210;
            const int ib = sb & 7, n = ib >> 2, qtr = ib & 3;
            const int lsh = (qtr < 2) ? 0 : 4, qsh = 2 * qtr;
            const uint8_t* lp = blk + n * 64 + ((qtr & 1) ? 32 : 0) + q * 8;
            const uint8_t* hp = blk + 128 + n * 32 + q * 8;
            const uint32_t u0 = ((v04_ld_u32_u(lp + 0) >> lsh) & 0x0F0F0F0Fu) |
                                (((v04_ld_u32_u(hp + 0) >> qsh) & 0x03030303u) << 4);
            const uint32_t u1 = ((v04_ld_u32_u(lp + 4) >> lsh) & 0x0F0F0F0Fu) |
                                (((v04_ld_u32_u(hp + 4) >> qsh) & 0x03030303u) << 4);
            w0 = (int)(((u0 | 0x80808080u) - 0x20202020u) ^ 0x80808080u);
            w1 = (int)(((u1 | 0x80808080u) - 0x20202020u) ^ 0x80808080u);
            const uint16_t sc16 = v04_ld_u16_u(blk + 192 + n * 8 + 2 * qtr);
            const float d = v04_h2f(v04_ld_u16_u(blk + 208));
            fa = d * (float)(int8_t)(sc16 & 0xFFu);
            fb = d * (float)(int8_t)(sc16 >> 8);
        } else if constexpr (WT == (int)gx::kT_Q8_0) {
            const uint8_t* blk = row + sb * 34;
            w0 = (int)v04_ld_u32_u(blk + 2 + q * 8 + 0);
            w1 = (int)v04_ld_u32_u(blk + 2 + q * 8 + 4);
            fa = v04_h2f(v04_ld_u16_u(blk));
        } else if constexpr (WT == (int)gx::kT_IQ4_XS) {
            const uint8_t* blk = row + (sb >> 3) * 136;
            const int ib = sb & 7;
            const uint8_t* qp_ptr = blk + 8 + 16 * ib + qp * 8;
            const int sh = qh ? 4 : 0;
            w0 = (int)v04_lut4_iq4nl((v04_ld_u32_u(qp_ptr + 0) >> sh) & 0x0F0F0F0Fu);
            w1 = (int)v04_lut4_iq4nl((v04_ld_u32_u(qp_ptr + 4) >> sh) & 0x0F0F0F0Fu);
            const float d = v04_h2f(v04_ld_u16_u(blk));
            const uint32_t sh16 = v04_ld_u16_u(blk + 2);
            const uint32_t sl32 = v04_ld_u32_u(blk + 4);
            const int ls = (int)((sl32 >> (4 * ib)) & 0xFu) | (int)(((sh16 >> (2 * ib)) & 3u) << 4);
            fa = d * (float)(ls - 32);
        } else if constexpr (WT == (int)gx::kT_IQ4_NL) {
            const uint8_t* blk = row + sb * 18;
            const uint8_t* qp_ptr = blk + 2 + qp * 8;
            const int sh = qh ? 4 : 0;
            w0 = (int)v04_lut4_iq4nl((v04_ld_u32_u(qp_ptr + 0) >> sh) & 0x0F0F0F0Fu);
            w1 = (int)v04_lut4_iq4nl((v04_ld_u32_u(qp_ptr + 4) >> sh) & 0x0F0F0F0Fu);
            fa = v04_h2f(v04_ld_u16_u(blk));
        }

        const gxi::BlockQ8_1& bk = bq[sb];
        const int* xq = reinterpret_cast<const int*>(bk.qs) + q * 2;
        int s = gxi::sdot4(w0, xq[0], 0);
        s = gxi::sdot4(w1, xq[1], s);
        s += __shfl_xor(s, 1, 32);  // exact 16-element int32 dot (dot0 in q=0,1; dot1 in q=2,3)
        if constexpr (V04Iu8Traits<WT>::kSplit16) {
            const int d1 = __shfl_xor(s, 2, 32);  // lane q==0 receives dot1 from lane q==2
            if (q == 0) {
                acc = fmaf(bk.d, fmaf(fb, (float)d1, fa * (float)s), acc);
            }
        } else {
            s += __shfl_xor(s, 2, 32);  // exact 32-element int32 dot32
            if (q == 0) {
                if constexpr (V04Iu8Traits<WT>::kHasMin) {
                    const float sy = bk.sy0 + bk.sy1;
                    acc = fmaf(bk.d, fmaf(fa, (float)s, -(fm * sy)), acc);
                } else {
                    acc = fmaf(bk.d * fa, (float)s, acc);
                }
            }
        }
    }
    // Exact 8-way binary tree over jb = 0..7 (lanes 0, 4, 8, 12, 16, 20, 24, 28):
    //   ((A0 + A1) + (A2 + A3)) + ((A4 + A5) + (A6 + A7))
    acc = acc + __shfl_xor(acc, 4, 32);
    acc = acc + __shfl_xor(acc, 8, 32);
    acc = acc + __shfl_xor(acc, 16, 32);
    return acc;
}

// ============================================================================
// 5. Part 3A: Descending-Count Hot-First Expert Binning (`k_v04_moe_uniq_sort`)
//    Single-block <<<1, 256>>>, O(G + TB) LDS counting sort:
//      - Sorted descending by `cnt = __popc(umask[u])`
//      - Deterministic ascending `li` tie-break
// ============================================================================
template <typename Spec, int TB>
__global__ void __launch_bounds__(256, 4)
k_v04_moe_uniq_sort(const int* __restrict__ local_e, const int* __restrict__ nl,
                    int* __restrict__ uniq_li, int* __restrict__ uslot,
                    unsigned* __restrict__ umask, int* __restrict__ ucount) {
    GX_KACQ();
    static constexpr int kLE   = Spec::kLocExp;
    static constexpr int kTopK = Spec::kTopK;
    static_assert(kLE <= 512, "k_v04_moe_uniq_sort requires kLocExp <= 512");
    static_assert(TB >= 1 && TB <= 16, "k_v04_moe_uniq_sort requires TB in [1..16]");

    __shared__ unsigned sh_mask[kLE];       // 1,024 B (256) / 2,048 B (512)
    __shared__ uint8_t  sh_slot[kLE][TB];   // <= 4,096 B (256) / <= 8,192 B (512)
    __shared__ unsigned sh_hist[TB + 2];    // <= 72 B
    __shared__ uint16_t sh_off[TB + 2];     // <= 36 B
    __shared__ uint16_t sh_pos[kLE];        // 512 B (256) / 1,024 B (512)

    const int tid = (int)threadIdx.x;
    for (int li = tid; li < kLE; li += 256) sh_mask[li] = 0u;
    if (tid <= TB + 1) sh_hist[tid] = 0u;
    __syncthreads();

    const int tot_entries = TB * kTopK;
    for (int idx = tid; idx < tot_entries; idx += 256) {
        const int t = idx / kTopK;
        const int j = idx - t * kTopK;
        if (j < nl[t]) {
            const int li = v04_local_expert<Spec>(local_e[idx]);
            if (li >= 0 && li < kLE) {
                atomicOr(&sh_mask[li], 1u << t);
                sh_slot[li][t] = (uint8_t)j;
            }
        }
    }
    __syncthreads();

    for (int li = tid; li < kLE; li += 256) {
        const unsigned m = sh_mask[li];
        if (m != 0u) {
            const int c = __popc(m);
            atomicAdd(&sh_hist[c], 1u);
        }
    }
    __syncthreads();

    if (tid == 0) {
        uint16_t run = 0;
        for (int b = TB; b >= 1; --b) {
            sh_off[b] = run;
            run = (uint16_t)(run + sh_hist[b]);
        }
        *ucount = (int)run;
        for (int li = 0; li < kLE; ++li) {
            const unsigned m = sh_mask[li];
            if (m != 0u) {
                const int c = __popc(m);
                sh_pos[li] = sh_off[c]++;
            }
        }
    }
    __syncthreads();

    for (int li = tid; li < kLE; li += 256) {
        const unsigned m = sh_mask[li];
        if (m != 0u) {
            const int u = (int)sh_pos[li];
            uniq_li[u] = li;
            umask[u]   = m;
#pragma unroll
            for (int t = 0; t < TB; ++t) {
                uslot[u * TB + t] = ((m >> t) & 1u) ? (int)sh_slot[li][t] : 0;
            }
        }
    }
}

template <typename Spec, int TB>
static inline void launch_v04_moe_uniq_sort(const int* local_e, const int* nl,
                                            int* uniq_li, int* uslot,
                                            unsigned* umask, int* ucount,
                                            hipStream_t s) {
    k_v04_moe_uniq_sort<Spec, TB><<<1, 256, 0, s>>>(local_e, nl, uniq_li, uslot, umask, ucount);
}

// ============================================================================
// 6. Helper: Row Pointer Resolution for Native vs Q2SoA
// ============================================================================
template <typename Spec, int WT, int STAGE>
__device__ __forceinline__ void v04_mat_row_ptr(
    const uint8_t* ex, const V04ExDesc& D, int r,
    const uint8_t*& row_ptr, const uint16_t*& q2_sc) {
    // STAGE: 0 = Gate, 1 = Up, 2 = Down
    if constexpr (WT == kV04WtQ2SoA) {
        if constexpr (STAGE == 0) {
            constexpr int64_t kCb = Spec::kEmbd >> 2;
            constexpr int64_t kNb = Spec::kEmbd >> 6;
            row_ptr = ex + (int64_t)r * kCb;
            q2_sc   = (const uint16_t*)(ex + (int64_t)Spec::kFfn * kCb) + (int64_t)r * kNb;
        } else if constexpr (STAGE == 1) {
            constexpr int64_t kCb = Spec::kEmbd >> 2;
            constexpr int64_t kNb = Spec::kEmbd >> 6;
            const uint8_t* ub = ex + (int64_t)Spec::kExpertMatBytesQ2;
            row_ptr = ub + (int64_t)r * kCb;
            q2_sc   = (const uint16_t*)(ub + (int64_t)Spec::kFfn * kCb) + (int64_t)r * kNb;
        } else {
            constexpr int64_t kCb = Spec::kFfn >> 2;
            constexpr int64_t kNb = Spec::kFfn >> 6;
            const uint8_t* db = ex + 2 * (int64_t)Spec::kExpertMatBytesQ2;
            row_ptr = db + (int64_t)r * kCb;
            q2_sc   = (const uint16_t*)(db + (int64_t)Spec::kEmbd * kCb) + (int64_t)r * kNb;
        }
    } else {
        q2_sc = nullptr;
        if constexpr (STAGE == 0) {
            row_ptr = ex + (int64_t)r * D.ex_rbg;
        } else if constexpr (STAGE == 1) {
            row_ptr = ex + D.ex_gb + (int64_t)r * D.ex_rbu;
        } else {
            row_ptr = ex + D.ex_gb + D.ex_ub + (int64_t)r * D.ex_rbd;
        }
    }
}

// Cooperative 128-thread FP32 -> swizzled uint4 _Float16 loader for <=16 compact tokens (1 K=32 sub-block)
__device__ __forceinline__ void v04_load_smx_gu_16(
    const float* __restrict__ mixed, int kEmbd, int sb, int cnt,
    const int* __restrict__ smTok, uint4 smX[][4], int lt) {
    // lt in [0..127]: tok = lt >> 3 (0..15), c8 = lt & 7 (0..7) -> 4 floats/thread = 128 float4s
    const int tok = lt >> 3;
    const int c8  = lt & 7;
    const int swz = (c8 >> 1) ^ ((tok >> 1) & 3);
    uint2 v = make_uint2(0u, 0u);
    if (tok < cnt) {
        const float4 xf = *reinterpret_cast<const float4*>(
            mixed + (int64_t)smTok[tok] * kEmbd + (sb << 5) + (c8 << 2));
        v = v04_f4_to_f16x4(xf);
    }
    reinterpret_cast<uint2*>(&smX[tok][swz])[c8 & 1] = v;
}

__device__ __forceinline__ void v04_load_smx_down_16(
    const float* __restrict__ hbuf, int kFfn, int kTopK, int sb, int cnt,
    const int* __restrict__ smTok, const int* __restrict__ smSlot,
    uint4 smX[][4], int lt) {
    const int tok = lt >> 3;
    const int c8  = lt & 7;
    const int swz = (c8 >> 1) ^ ((tok >> 1) & 3);
    uint2 v = make_uint2(0u, 0u);
    if (tok < cnt) {
        const int t = smTok[tok];
        const int j = smSlot[tok];
        const float4 hf = *reinterpret_cast<const float4*>(
            hbuf + ((int64_t)t * kTopK + j) * kFfn + (sb << 5) + (c8 << 2));
        v = v04_f4_to_f16x4(hf);
    }
    reinterpret_cast<uint2*>(&smX[tok][swz])[c8 & 1] = v;
}

// ============================================================================
// 7. Part 3B (Default `f16` Mode): Weight-Major Persistent Hybrid WMMA MoE
//    `k_v04_moe_pers_wmma<Spec, TB, WT_G, WT_D>`
//      - BM = 64 rows/ticket, 256 threads (8 waves), <= 112 VGPR target, <= 18.6 KiB LDS
//      - Heavy (`cnt >= min_tok`): double-buffered XOR-swizzled LDS smW + smX, 1 barrier/sb
//      - Light (`1 <= cnt < min_tok`): register-direct V04SubBlk<WT> + double-buffered smX (0 smW!)
//      - Both branches execute exact linear `k = 0, 16, 32, ...` `v_wmma_f32_16x16x16_f16_w32`
//        -> TRUE HARDWARE 0-ULP BIT-IDENTITY across T=1, Light, Heavy, and PfBurst!
// ============================================================================
template <typename Spec, int TB, int WT_G, int WT_D>
__global__ void __launch_bounds__(256, 2)
k_v04_moe_pers_wmma(V04ExDesc D, const float* __restrict__ mixed,
                    float* __restrict__ hbuf, float* __restrict__ down_part,
                    const int* __restrict__ uniq_li, const unsigned* __restrict__ umask,
                    const int* __restrict__ uslot, const int* __restrict__ ucount,
                    int min_tok) {
    GX_KACQ();
    static constexpr int kEmbd   = Spec::kEmbd;
    static constexpr int kFfn    = Spec::kFfn;
    static constexpr int kTopK   = Spec::kTopK;
    static constexpr int kNgu    = kFfn / kV04BM;   // 8 (35B) / 10 (QFN)
    static constexpr int kNd     = kEmbd / kV04BM;  // 32 (35B) / 40 (QFN)
    static constexpr int kNbsGu  = kEmbd >> 5;      // 64 (35B) / 80 (QFN)
    static constexpr int kNbsDn  = kFfn >> 5;       // 16 (35B) / 20 (QFN)
    static_assert((kFfn % kV04BM) == 0 && (kEmbd % kV04BM) == 0, "BM=64 alignment");
    static_assert(Spec::kLocExp <= 512 && TB >= 1 && TB <= 16, "V04MoeCtr bounds");

    const int G = *ucount;
    if (G <= 0) return;

    const int tot_gu = G * kNgu;
    const int tot    = tot_gu + G * kNd;
    const int tid    = (int)threadIdx.x;
    const int wid    = tid >> 5;
    const int lane   = tid & 31;
    const int l16    = lane & 15;
    const int half   = lane >> 4;
    const bool w0    = (tid < 32);

    // 18,564 B total LDS (<= 28,672 B -> guaranteed 2 WGs/CU on 64 KiB RDNA3 CU LDS!)
    __shared__ union {
        struct {
            uint4 wg[2][64][4];  // 8,192 B (also used as wd[2][64][4] during Down)
            uint4 wu[2][64][4];  // 8,192 B
        } w;
        float gu[64][17];        // 4,352 B padded SwiGLU Gate handoff (0 bank conflicts)
    } smW;
    __shared__ uint4 smX[2][16][4];  // 2,048 B double-buffered compact active tokens
    __shared__ int   smTok[16];      //    64 B
    __shared__ int   smSlot[16];     //    64 B
    __shared__ int   s_t;            //     4 B

    const int xs = (l16 >> 1) & 3;
    unsigned nxt_tk = 0u;
    if (w0) nxt_tk = atomicAdd(&g_v04_moe_ctr.ticket, 1u);

    for (;;) {
        __syncthreads();
        if (w0) {
            const int cur = (int)((unsigned)__builtin_amdgcn_readfirstlane((int)nxt_tk) >> 5);
            s_t = cur;
            if (cur < tot) nxt_tk = atomicAdd(&g_v04_moe_ctr.ticket, 1u);
        }
        __syncthreads();
        const int tk = s_t;
        if (tk >= tot) break;

        if (tk < tot_gu) {
            // ---------------- Gate + Up + SwiGLU ticket ----------------
            const int u  = tk / kNgu;
            const int bx = tk - u * kNgu;
            const unsigned mask = umask[u];
            const int li = uniq_li[u];
            const uint8_t* ex = (mask != 0u) ? v04_ex_base<Spec, WT_G>(D, li) : nullptr;
            if (ex != nullptr) {
                const int cnt = __popc(mask);
                const int m0  = bx * kV04BM;

                // O(1) parallel compaction of active tokens in exact ascending order
                if (tid < TB) {
                    if ((mask >> tid) & 1u) {
                        const int pos = __popc(mask & ((1u << tid) - 1u));
                        smTok[pos]  = tid;
                        smSlot[pos] = uslot[u * TB + tid];
                    }
                }
                if (bx == 0 && tid == 0) {
                    if (D.ex_hits) atomicAdd(&D.ex_hits[li], (unsigned)cnt);
                    if (D.ex_miss && D.ex_loc && D.ex_loc[li] < 0) atomicAdd(D.ex_miss, cnt);
                }
                __syncthreads();

                v8f32 acc = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

                if (cnt >= min_tok) {
                    // ---- Heavy branch: cooperative BM=64 double-buffered LDS WMMA ----
                    const int lr_w = tid & 63;
                    const uint8_t* w_row = nullptr;
                    const uint16_t* w_sc = nullptr;
                    if (wid < 2) {
                        v04_mat_row_ptr<Spec, WT_G, 0>(ex, D, m0 + lr_w, w_row, w_sc);
                    } else if (wid < 4) {
                        v04_mat_row_ptr<Spec, WT_G, 1>(ex, D, m0 + lr_w, w_row, w_sc);
                    }

                    // Prologue: sb = 0 -> buffer 0
                    if (wid < 2) {
                        v04_dequant_to_swz_lds<WT_G>(w_row, w_sc, 0, smW.w.wg[0], lr_w);
                    } else if (wid < 4) {
                        v04_dequant_to_swz_lds<WT_G>(w_row, w_sc, 0, smW.w.wu[0], lr_w);
                    } else {
                        v04_load_smx_gu_16(mixed, kEmbd, 0, cnt, smTok, smX[0], tid - 128);
                    }
                    __syncthreads();

                    const int wr = (wid & 3) * 16 + l16;
                    const int ws = (wr >> 1) & 3;
                    const bool is_up = (wid >= 4);

#pragma unroll 1
                    for (int sb = 0; sb < kNbsGu; ++sb) {
                        const int cur = sb & 1;
                        const int nxt = cur ^ 1;
#pragma unroll
                        for (int ks = 0; ks < 2; ++ks) {
                            const int c0 = ks * 2 + 0;
                            const int c1 = ks * 2 + 1;
                            const v16f16 ax = v04_u4x2_to_v16f16(
                                smX[cur][l16][c0 ^ xs], smX[cur][l16][c1 ^ xs]);
                            const v16f16 bw = is_up
                                ? v04_u4x2_to_v16f16(smW.w.wu[cur][wr][c0 ^ ws], smW.w.wu[cur][wr][c1 ^ ws])
                                : v04_u4x2_to_v16f16(smW.w.wg[cur][wr][c0 ^ ws], smW.w.wg[cur][wr][c1 ^ ws]);
                            acc = v04_wmma_f16(ax, bw, acc);
                        }
                        if (sb + 1 < kNbsGu) {
                            if (wid < 2) {
                                v04_dequant_to_swz_lds<WT_G>(w_row, w_sc, sb + 1, smW.w.wg[nxt], lr_w);
                            } else if (wid < 4) {
                                v04_dequant_to_swz_lds<WT_G>(w_row, w_sc, sb + 1, smW.w.wu[nxt], lr_w);
                            } else {
                                v04_load_smx_gu_16(mixed, kEmbd, sb + 1, cnt, smTok, smX[nxt], tid - 128);
                            }
                            __syncthreads();
                        }
                    }
                    __syncthreads();  // ensure smW.w reads finished before reusing union smW.gu
                } else {
                    // ---- Light branch: register-direct 16-row/wave WMMA (ZERO smW LDS!) ----
                    // Waves 0..3 = Gate rows [0..63], Waves 4..7 = Up rows [0..63]
                    const int r_my = m0 + (wid & 3) * 16 + l16;
                    const uint8_t* w_row = nullptr;
                    const uint16_t* w_sc = nullptr;
                    if (wid < 4) {
                        v04_mat_row_ptr<Spec, WT_G, 0>(ex, D, r_my, w_row, w_sc);
                    } else {
                        v04_mat_row_ptr<Spec, WT_G, 1>(ex, D, r_my, w_row, w_sc);
                    }

                    // Zero inactive rows of smX[0] and smX[1] once, and load sb = 0 into smX[0]
                    if (tid < 128) {
                        const int tok = tid >> 3;
                        const int c8  = tid & 7;
                        const int swz = (c8 >> 1) ^ ((tok >> 1) & 3);
                        if (tok >= cnt) {
                            reinterpret_cast<uint2*>(&smX[0][tok][swz])[c8 & 1] = make_uint2(0u, 0u);
                            reinterpret_cast<uint2*>(&smX[1][tok][swz])[c8 & 1] = make_uint2(0u, 0u);
                        } else {
                            const float4 xf = *reinterpret_cast<const float4*>(
                                mixed + (int64_t)smTok[tok] * kEmbd + (c8 << 2));
                            reinterpret_cast<uint2*>(&smX[0][tok][swz])[c8 & 1] = v04_f4_to_f16x4(xf);
                        }
                    }
                    __syncthreads();

#pragma unroll 1
                    for (int sb = 0; sb < kNbsGu; ++sb) {
                        const int cur = sb & 1;
                        const int nxt = cur ^ 1;
                        if (sb + 1 < kNbsGu && tid < (cnt << 3)) {
                            const int tok = tid >> 3;
                            const int c8  = tid & 7;
                            const int swz = (c8 >> 1) ^ ((tok >> 1) & 3);
                            const float4 xf = *reinterpret_cast<const float4*>(
                                mixed + (int64_t)smTok[tok] * kEmbd + ((sb + 1) << 5) + (c8 << 2));
                            reinterpret_cast<uint2*>(&smX[nxt][tok][swz])[c8 & 1] = v04_f4_to_f16x4(xf);
                        }
                        V04SubBlk<WT_G> sub;
                        sub.init(w_row, w_sc, sb);
                        {
                            const v16f16 bw0 = sub.template half<0>();
                            __builtin_amdgcn_sched_barrier(0);
                            const v16f16 ax0 = v04_u4x2_to_v16f16(
                                smX[cur][l16][0 ^ xs], smX[cur][l16][1 ^ xs]);
                            acc = v04_wmma_f16(ax0, bw0, acc);
                        }
                        __builtin_amdgcn_sched_barrier(0);
                        {
                            const v16f16 bw1 = sub.template half<1>();
                            __builtin_amdgcn_sched_barrier(0);
                            const v16f16 ax1 = v04_u4x2_to_v16f16(
                                smX[cur][l16][2 ^ xs], smX[cur][l16][3 ^ xs]);
                            acc = v04_wmma_f16(ax1, bw1, acc);
                        }
                        if (sb + 1 < kNbsGu) __syncthreads();
                    }
                }

                // Shared SwiGLU epilogue (identical for Heavy & Light)
                if (wid < 4) {
                    const int r_loc = wid * 16 + l16;
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        const int k = i * 2 + half;
                        if (k < cnt) smW.gu[r_loc][k] = acc[i];
                    }
                }
                __syncthreads();
                if (wid >= 4) {
                    const int r_loc = (wid - 4) * 16 + l16;
                    const int r = m0 + r_loc;
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        const int k = i * 2 + half;
                        if (k < cnt) {
                            const int t = smTok[k];
                            const int j = smSlot[k];
                            hbuf[((int64_t)t * kTopK + j) * kFfn + r] =
                                v04_silu_f(smW.gu[r_loc][k]) * acc[i];
                        }
                    }
                }
            }
            // Always release & increment grp[u] even when ex == nullptr (cold-expert safety!)
            __scoped_atomic_thread_fence(__ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
            __syncthreads();
            if (w0) atomicAdd(&g_v04_moe_ctr.grp[u], 1u);
        } else {
            // ---------------- Down ticket ----------------
            const int d  = tk - tot_gu;
            const int u  = d / kNd;
            const int bx = d - u * kNd;
            const unsigned mask = umask[u];
            const int li = uniq_li[u];
            const uint8_t* ex = (mask != 0u) ? v04_ex_base<Spec, WT_D>(D, li) : nullptr;
            if (ex != nullptr) {
                const int cnt = __popc(mask);
                const int m0  = bx * kV04BM;

                if (tid < TB) {
                    if ((mask >> tid) & 1u) {
                        const int pos = __popc(mask & ((1u << tid) - 1u));
                        smTok[pos]  = tid;
                        smSlot[pos] = uslot[u * TB + tid];
                    }
                }

                // Relaxed spin + s_sleep(1) + post-wait acquire fence (GUARDRAILS §1.4)
                if (w0) {
                    while ((unsigned)__builtin_amdgcn_readfirstlane(
                               (int)__hip_atomic_load(&g_v04_moe_ctr.grp[u], __ATOMIC_RELAXED,
                                                      __HIP_MEMORY_SCOPE_AGENT)) < (unsigned)(kNgu << 5)) {
                        asm volatile("s_sleep 1" ::: "memory");
                    }
                }
                __syncthreads();
                __scoped_atomic_thread_fence(__ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT);

                v8f32 acc = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

                if (cnt >= min_tok) {
                    // ---- Heavy Down: cooperative BM=64 double-buffered LDS WMMA ----
                    const int lr_w = tid & 63;
                    const uint8_t* w_row = nullptr;
                    const uint16_t* w_sc = nullptr;
                    if (wid < 2) {
                        v04_mat_row_ptr<Spec, WT_D, 2>(ex, D, m0 + lr_w, w_row, w_sc);
                    }

                    if (wid < 2) {
                        v04_dequant_to_swz_lds<WT_D>(w_row, w_sc, 0, smW.w.wg[0], lr_w);
                    } else if (wid >= 4) {
                        v04_load_smx_down_16(hbuf, kFfn, kTopK, 0, cnt, smTok, smSlot,
                                             smX[0], tid - 128);
                    }
                    __syncthreads();

                    const int wr = wid * 16 + l16;
                    const int ws = (wr >> 1) & 3;

#pragma unroll 1
                    for (int sb = 0; sb < kNbsDn; ++sb) {
                        const int cur = sb & 1;
                        const int nxt = cur ^ 1;
                        if (wid < 4) {
#pragma unroll
                            for (int ks = 0; ks < 2; ++ks) {
                                const int c0 = ks * 2 + 0;
                                const int c1 = ks * 2 + 1;
                                const v16f16 ax = v04_u4x2_to_v16f16(
                                    smX[cur][l16][c0 ^ xs], smX[cur][l16][c1 ^ xs]);
                                const v16f16 bw = v04_u4x2_to_v16f16(
                                    smW.w.wg[cur][wr][c0 ^ ws], smW.w.wg[cur][wr][c1 ^ ws]);
                                acc = v04_wmma_f16(ax, bw, acc);
                            }
                        }
                        if (sb + 1 < kNbsDn) {
                            if (wid < 2) {
                                v04_dequant_to_swz_lds<WT_D>(w_row, w_sc, sb + 1, smW.w.wg[nxt], lr_w);
                            } else if (wid >= 4) {
                                v04_load_smx_down_16(hbuf, kFfn, kTopK, sb + 1, cnt, smTok, smSlot,
                                                     smX[nxt], tid - 128);
                            }
                            __syncthreads();
                        }
                    }
                } else {
                    // ---- Light Down: register-direct 16-row/wave WMMA (ZERO smW LDS!) ----
                    const uint8_t* w_row = nullptr;
                    const uint16_t* w_sc = nullptr;
                    if (wid < 4) {
                        v04_mat_row_ptr<Spec, WT_D, 2>(ex, D, m0 + wid * 16 + l16, w_row, w_sc);
                    }

                    if (tid < 128) {
                        const int tok = tid >> 3;
                        const int c8  = tid & 7;
                        const int swz = (c8 >> 1) ^ ((tok >> 1) & 3);
                        if (tok >= cnt) {
                            reinterpret_cast<uint2*>(&smX[0][tok][swz])[c8 & 1] = make_uint2(0u, 0u);
                            reinterpret_cast<uint2*>(&smX[1][tok][swz])[c8 & 1] = make_uint2(0u, 0u);
                        } else {
                            const int t = smTok[tok], j = smSlot[tok];
                            const float4 hf = *reinterpret_cast<const float4*>(
                                hbuf + ((int64_t)t * kTopK + j) * kFfn + (c8 << 2));
                            reinterpret_cast<uint2*>(&smX[0][tok][swz])[c8 & 1] = v04_f4_to_f16x4(hf);
                        }
                    }
                    __syncthreads();

#pragma unroll 1
                    for (int sb = 0; sb < kNbsDn; ++sb) {
                        const int cur = sb & 1;
                        const int nxt = cur ^ 1;
                        if (sb + 1 < kNbsDn && tid < (cnt << 3)) {
                            const int tok = tid >> 3;
                            const int c8  = tid & 7;
                            const int swz = (c8 >> 1) ^ ((tok >> 1) & 3);
                            const int t = smTok[tok], j = smSlot[tok];
                            const float4 hf = *reinterpret_cast<const float4*>(
                                hbuf + ((int64_t)t * kTopK + j) * kFfn + ((sb + 1) << 5) + (c8 << 2));
                            reinterpret_cast<uint2*>(&smX[nxt][tok][swz])[c8 & 1] = v04_f4_to_f16x4(hf);
                        }
                        if (wid < 4) {
                            V04SubBlk<WT_D> sub;
                            sub.init(w_row, w_sc, sb);
                            {
                                const v16f16 bw0 = sub.template half<0>();
                                __builtin_amdgcn_sched_barrier(0);
                                const v16f16 ax0 = v04_u4x2_to_v16f16(
                                    smX[cur][l16][0 ^ xs], smX[cur][l16][1 ^ xs]);
                                acc = v04_wmma_f16(ax0, bw0, acc);
                            }
                            __builtin_amdgcn_sched_barrier(0);
                            {
                                const v16f16 bw1 = sub.template half<1>();
                                __builtin_amdgcn_sched_barrier(0);
                                const v16f16 ax1 = v04_u4x2_to_v16f16(
                                    smX[cur][l16][2 ^ xs], smX[cur][l16][3 ^ xs]);
                                acc = v04_wmma_f16(ax1, bw1, acc);
                            }
                        }
                        if (sb + 1 < kNbsDn) __syncthreads();
                    }
                }

                if (wid < 4) {
                    const int r = m0 + wid * 16 + l16;
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        const int k = i * 2 + half;
                        if (k < cnt) {
                            const int t = smTok[k];
                            const int j = smSlot[k];
                            down_part[((size_t)t * kTopK + j) * kEmbd + r] = acc[i];
                        }
                    }
                }
            }
        }
    }

    // Last-exiting block resets V04MoeCtr cleanly for next layer / HIP graph replay
    __syncthreads();
    if (w0) {
        __scoped_atomic_thread_fence(__ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
        if (((unsigned)__builtin_amdgcn_readfirstlane((int)atomicAdd(&g_v04_moe_ctr.done, 1u)) >> 5) ==
            (unsigned)(gridDim.x - 1)) {
            for (int g = tid; g < G; g += 32) {
                __hip_atomic_store(&g_v04_moe_ctr.grp[g], 0u, __ATOMIC_RELAXED,
                                   __HIP_MEMORY_SCOPE_AGENT);
            }
            __scoped_atomic_thread_fence(__ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
            if (tid == 0) {
                __hip_atomic_store(&g_v04_moe_ctr.ticket, 0u, __ATOMIC_RELAXED,
                                   __HIP_MEMORY_SCOPE_AGENT);
                __hip_atomic_store(&g_v04_moe_ctr.done, 0u, __ATOMIC_RELAXED,
                                   __HIP_MEMORY_SCOPE_AGENT);
            }
        }
    }
}

// ============================================================================
// 8. Part 3B (Exotic Heterogeneous Pair 2-Launch Fallback, 0-ULP Exact `f16` WMMA)
//    Guarantees 100% coverage of all 14 x 14 = 196 (WT_G, WT_D) pairs without
//    instantiating 196 persistent template pairs!
// ============================================================================
template <typename Spec, int TB, int WT_G>
__global__ void __launch_bounds__(256, 2)
k_v04_moe_gu_wmma_2d(V04ExDesc D, const float* __restrict__ mixed, float* __restrict__ hbuf,
                     const int* __restrict__ uniq_li, const unsigned* __restrict__ umask,
                     const int* __restrict__ uslot, const int* __restrict__ ucount,
                     int min_tok) {
    GX_KACQ();
    static constexpr int kEmbd  = Spec::kEmbd;
    static constexpr int kFfn   = Spec::kFfn;
    static constexpr int kTopK  = Spec::kTopK;
    static constexpr int kNbsGu = kEmbd >> 5;
    static_assert((kFfn % kV04BM) == 0 && TB >= 1 && TB <= 16, "gu_2d bounds");

    const int u = (int)blockIdx.y;
    if (u >= *ucount) return;
    const unsigned mask = umask[u];
    if (mask == 0u) return;
    const int li = uniq_li[u];
    const uint8_t* ex = v04_ex_base<Spec, WT_G>(D, li);
    if (!ex) return;

    const int bx   = (int)blockIdx.x;
    const int m0   = bx * kV04BM;
    const int tid  = (int)threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int l16  = lane & 15;
    const int half = lane >> 4;
    const int cnt  = __popc(mask);

    __shared__ union {
        struct {
            uint4 wg[2][64][4];
            uint4 wu[2][64][4];
        } w;
        float gu[64][17];
    } smW;
    __shared__ uint4 smX[2][16][4];
    __shared__ int   smTok[16];
    __shared__ int   smSlot[16];

    if (tid < TB) {
        if ((mask >> tid) & 1u) {
            const int pos = __popc(mask & ((1u << tid) - 1u));
            smTok[pos]  = tid;
            smSlot[pos] = uslot[u * TB + tid];
        }
    }
    if (bx == 0 && tid == 0) {
        if (D.ex_hits) atomicAdd(&D.ex_hits[li], (unsigned)cnt);
        if (D.ex_miss && D.ex_loc && D.ex_loc[li] < 0) atomicAdd(D.ex_miss, cnt);
    }
    __syncthreads();

    const int xs = (l16 >> 1) & 3;
    v8f32 acc = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    if (cnt >= min_tok) {
        const int lr_w = tid & 63;
        const uint8_t* w_row = nullptr;
        const uint16_t* w_sc = nullptr;
        if (wid < 2)      v04_mat_row_ptr<Spec, WT_G, 0>(ex, D, m0 + lr_w, w_row, w_sc);
        else if (wid < 4) v04_mat_row_ptr<Spec, WT_G, 1>(ex, D, m0 + lr_w, w_row, w_sc);

        if (wid < 2)      v04_dequant_to_swz_lds<WT_G>(w_row, w_sc, 0, smW.w.wg[0], lr_w);
        else if (wid < 4) v04_dequant_to_swz_lds<WT_G>(w_row, w_sc, 0, smW.w.wu[0], lr_w);
        else              v04_load_smx_gu_16(mixed, kEmbd, 0, cnt, smTok, smX[0], tid - 128);
        __syncthreads();

        const int wr = (wid & 3) * 16 + l16;
        const int ws = (wr >> 1) & 3;
        const bool is_up = (wid >= 4);

#pragma unroll 1
        for (int sb = 0; sb < kNbsGu; ++sb) {
            const int cur = sb & 1, nxt = cur ^ 1;
#pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                const int c0 = ks * 2, c1 = ks * 2 + 1;
                const v16f16 ax = v04_u4x2_to_v16f16(smX[cur][l16][c0 ^ xs], smX[cur][l16][c1 ^ xs]);
                const v16f16 bw = is_up
                    ? v04_u4x2_to_v16f16(smW.w.wu[cur][wr][c0 ^ ws], smW.w.wu[cur][wr][c1 ^ ws])
                    : v04_u4x2_to_v16f16(smW.w.wg[cur][wr][c0 ^ ws], smW.w.wg[cur][wr][c1 ^ ws]);
                acc = v04_wmma_f16(ax, bw, acc);
            }
            if (sb + 1 < kNbsGu) {
                if (wid < 2)      v04_dequant_to_swz_lds<WT_G>(w_row, w_sc, sb + 1, smW.w.wg[nxt], lr_w);
                else if (wid < 4) v04_dequant_to_swz_lds<WT_G>(w_row, w_sc, sb + 1, smW.w.wu[nxt], lr_w);
                else              v04_load_smx_gu_16(mixed, kEmbd, sb + 1, cnt, smTok, smX[nxt], tid - 128);
                __syncthreads();
            }
        }
        __syncthreads();
    } else {
        const int r_my = m0 + (wid & 3) * 16 + l16;
        const uint8_t* w_row = nullptr;
        const uint16_t* w_sc = nullptr;
        if (wid < 4) v04_mat_row_ptr<Spec, WT_G, 0>(ex, D, r_my, w_row, w_sc);
        else         v04_mat_row_ptr<Spec, WT_G, 1>(ex, D, r_my, w_row, w_sc);

        if (tid < 128) {
            const int tok = tid >> 3, c8 = tid & 7, swz = (c8 >> 1) ^ ((tok >> 1) & 3);
            if (tok >= cnt) {
                reinterpret_cast<uint2*>(&smX[0][tok][swz])[c8 & 1] = make_uint2(0u, 0u);
                reinterpret_cast<uint2*>(&smX[1][tok][swz])[c8 & 1] = make_uint2(0u, 0u);
            } else {
                const float4 xf = *reinterpret_cast<const float4*>(
                    mixed + (int64_t)smTok[tok] * kEmbd + (c8 << 2));
                reinterpret_cast<uint2*>(&smX[0][tok][swz])[c8 & 1] = v04_f4_to_f16x4(xf);
            }
        }
        __syncthreads();

#pragma unroll 1
        for (int sb = 0; sb < kNbsGu; ++sb) {
            const int cur = sb & 1, nxt = cur ^ 1;
            if (sb + 1 < kNbsGu && tid < (cnt << 3)) {
                const int tok = tid >> 3, c8 = tid & 7, swz = (c8 >> 1) ^ ((tok >> 1) & 3);
                const float4 xf = *reinterpret_cast<const float4*>(
                    mixed + (int64_t)smTok[tok] * kEmbd + ((sb + 1) << 5) + (c8 << 2));
                reinterpret_cast<uint2*>(&smX[nxt][tok][swz])[c8 & 1] = v04_f4_to_f16x4(xf);
            }
            V04SubBlk<WT_G> sub;
            sub.init(w_row, w_sc, sb);
            {
                const v16f16 bw0 = sub.template half<0>();
                __builtin_amdgcn_sched_barrier(0);
                acc = v04_wmma_f16(v04_u4x2_to_v16f16(smX[cur][l16][0 ^ xs], smX[cur][l16][1 ^ xs]),
                                   bw0, acc);
            }
            __builtin_amdgcn_sched_barrier(0);
            {
                const v16f16 bw1 = sub.template half<1>();
                __builtin_amdgcn_sched_barrier(0);
                acc = v04_wmma_f16(v04_u4x2_to_v16f16(smX[cur][l16][2 ^ xs], smX[cur][l16][3 ^ xs]),
                                   bw1, acc);
            }
            if (sb + 1 < kNbsGu) __syncthreads();
        }
    }

    if (wid < 4) {
        const int r_loc = wid * 16 + l16;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int k = i * 2 + half;
            if (k < cnt) smW.gu[r_loc][k] = acc[i];
        }
    }
    __syncthreads();
    if (wid >= 4) {
        const int r_loc = (wid - 4) * 16 + l16;
        const int r = m0 + r_loc;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int k = i * 2 + half;
            if (k < cnt) {
                hbuf[((int64_t)smTok[k] * kTopK + smSlot[k]) * kFfn + r] =
                    v04_silu_f(smW.gu[r_loc][k]) * acc[i];
            }
        }
    }
}

template <typename Spec, int TB, int WT_D>
__global__ void __launch_bounds__(256, 2)
k_v04_moe_down_wmma_2d(V04ExDesc D, const float* __restrict__ hbuf, float* __restrict__ down_part,
                       const int* __restrict__ uniq_li, const unsigned* __restrict__ umask,
                       const int* __restrict__ uslot, const int* __restrict__ ucount,
                       int min_tok) {
    GX_KACQ();
    static constexpr int kEmbd  = Spec::kEmbd;
    static constexpr int kFfn   = Spec::kFfn;
    static constexpr int kTopK  = Spec::kTopK;
    static constexpr int kNbsDn = kFfn >> 5;
    static_assert((kEmbd % kV04BM) == 0 && TB >= 1 && TB <= 16, "down_2d bounds");

    const int u = (int)blockIdx.y;
    if (u >= *ucount) return;
    const unsigned mask = umask[u];
    if (mask == 0u) return;
    const int li = uniq_li[u];
    const uint8_t* ex = v04_ex_base<Spec, WT_D>(D, li);
    if (!ex) return;

    const int m0   = (int)blockIdx.x * kV04BM;
    const int tid  = (int)threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int l16  = lane & 15;
    const int half = lane >> 4;
    const int cnt  = __popc(mask);

    __shared__ uint4 smWd[2][64][4];  // 8,192 B
    __shared__ uint4 smX[2][16][4];   // 2,048 B -> 10.4 KiB total LDS
    __shared__ int   smTok[16];
    __shared__ int   smSlot[16];

    if (tid < TB) {
        if ((mask >> tid) & 1u) {
            const int pos = __popc(mask & ((1u << tid) - 1u));
            smTok[pos]  = tid;
            smSlot[pos] = uslot[u * TB + tid];
        }
    }
    __syncthreads();

    const int xs = (l16 >> 1) & 3;
    v8f32 acc = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    if (cnt >= min_tok) {
        const int lr_w = tid & 63;
        const uint8_t* w_row = nullptr;
        const uint16_t* w_sc = nullptr;
        if (wid < 2) v04_mat_row_ptr<Spec, WT_D, 2>(ex, D, m0 + lr_w, w_row, w_sc);

        if (wid < 2)      v04_dequant_to_swz_lds<WT_D>(w_row, w_sc, 0, smWd[0], lr_w);
        else if (wid >= 4) v04_load_smx_down_16(hbuf, kFfn, kTopK, 0, cnt, smTok, smSlot, smX[0], tid - 128);
        __syncthreads();

        const int wr = wid * 16 + l16;
        const int ws = (wr >> 1) & 3;

#pragma unroll 1
        for (int sb = 0; sb < kNbsDn; ++sb) {
            const int cur = sb & 1, nxt = cur ^ 1;
            if (wid < 4) {
#pragma unroll
                for (int ks = 0; ks < 2; ++ks) {
                    const int c0 = ks * 2, c1 = ks * 2 + 1;
                    acc = v04_wmma_f16(
                        v04_u4x2_to_v16f16(smX[cur][l16][c0 ^ xs], smX[cur][l16][c1 ^ xs]),
                        v04_u4x2_to_v16f16(smWd[cur][wr][c0 ^ ws], smWd[cur][wr][c1 ^ ws]),
                        acc);
                }
            }
            if (sb + 1 < kNbsDn) {
                if (wid < 2)       v04_dequant_to_swz_lds<WT_D>(w_row, w_sc, sb + 1, smWd[nxt], lr_w);
                else if (wid >= 4) v04_load_smx_down_16(hbuf, kFfn, kTopK, sb + 1, cnt, smTok, smSlot, smX[nxt], tid - 128);
                __syncthreads();
            }
        }
    } else {
        const uint8_t* w_row = nullptr;
        const uint16_t* w_sc = nullptr;
        if (wid < 4) v04_mat_row_ptr<Spec, WT_D, 2>(ex, D, m0 + wid * 16 + l16, w_row, w_sc);

        if (tid < 128) {
            const int tok = tid >> 3, c8 = tid & 7, swz = (c8 >> 1) ^ ((tok >> 1) & 3);
            if (tok >= cnt) {
                reinterpret_cast<uint2*>(&smX[0][tok][swz])[c8 & 1] = make_uint2(0u, 0u);
                reinterpret_cast<uint2*>(&smX[1][tok][swz])[c8 & 1] = make_uint2(0u, 0u);
            } else {
                const float4 hf = *reinterpret_cast<const float4*>(
                    hbuf + ((int64_t)smTok[tok] * kTopK + smSlot[tok]) * kFfn + (c8 << 2));
                reinterpret_cast<uint2*>(&smX[0][tok][swz])[c8 & 1] = v04_f4_to_f16x4(hf);
            }
        }
        __syncthreads();

#pragma unroll 1
        for (int sb = 0; sb < kNbsDn; ++sb) {
            const int cur = sb & 1, nxt = cur ^ 1;
            if (sb + 1 < kNbsDn && tid < (cnt << 3)) {
                const int tok = tid >> 3, c8 = tid & 7, swz = (c8 >> 1) ^ ((tok >> 1) & 3);
                const float4 hf = *reinterpret_cast<const float4*>(
                    hbuf + ((int64_t)smTok[tok] * kTopK + smSlot[tok]) * kFfn + ((sb + 1) << 5) + (c8 << 2));
                reinterpret_cast<uint2*>(&smX[nxt][tok][swz])[c8 & 1] = v04_f4_to_f16x4(hf);
            }
            if (wid < 4) {
                V04SubBlk<WT_D> sub;
                sub.init(w_row, w_sc, sb);
                {
                    const v16f16 bw0 = sub.template half<0>();
                    __builtin_amdgcn_sched_barrier(0);
                    acc = v04_wmma_f16(v04_u4x2_to_v16f16(smX[cur][l16][0 ^ xs], smX[cur][l16][1 ^ xs]),
                                       bw0, acc);
                }
                __builtin_amdgcn_sched_barrier(0);
                {
                    const v16f16 bw1 = sub.template half<1>();
                    __builtin_amdgcn_sched_barrier(0);
                    acc = v04_wmma_f16(v04_u4x2_to_v16f16(smX[cur][l16][2 ^ xs], smX[cur][l16][3 ^ xs]),
                                       bw1, acc);
                }
            }
            if (sb + 1 < kNbsDn) __syncthreads();
        }
    }

    if (wid < 4) {
        const int r = m0 + wid * 16 + l16;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int k = i * 2 + half;
            if (k < cnt) {
                down_part[((size_t)smTok[k] * kTopK + smSlot[k]) * kEmbd + r] = acc[i];
            }
        }
    }
}

// ============================================================================
// 9. Part 3B (Opt-In `iu8` Mode): Persistent Hybrid `v_wmma_i32_16x16x16_iu8_w32`
//    + 0-ULP Matching 8-Group `sdot4` Light Branch (`k_v04_moe_pers_iu8_wmma`)
//    Formats: Q4_K, Q5_K, Q6_K, Q8_0, IQ4_XS, IQ4_NL
// ============================================================================
template <typename Spec, int TB, int WT_G, int WT_D>
__global__ void __launch_bounds__(256, 2)
k_v04_moe_pers_iu8_wmma(V04ExDesc D, const float* __restrict__ mixed,
                        const gxi::BlockQ8_1* __restrict__ mixed_q8,
                        float* __restrict__ hbuf, float* __restrict__ down_part,
                        const int* __restrict__ uniq_li, const unsigned* __restrict__ umask,
                        const int* __restrict__ uslot, const int* __restrict__ ucount,
                        int min_tok) {
    GX_KACQ();
    static constexpr int kEmbd  = Spec::kEmbd;
    static constexpr int kFfn   = Spec::kFfn;
    static constexpr int kTopK  = Spec::kTopK;
    static constexpr int kNgu   = kFfn / kV04BM;
    static constexpr int kNd    = kEmbd / kV04BM;
    static constexpr int kNbsGu = kEmbd >> 5;
    static constexpr int kNbsDn = kFfn >> 5;
    static constexpr int kMaxSbGu = (kNbsGu + 7) >> 3;
    static constexpr int kMaxSbDn = (kNbsDn + 7) >> 3;
    static_assert((kFfn % kV04BM) == 0 && (kEmbd % kV04BM) == 0, "iu8 BM=64 alignment");
    static_assert(Spec::kLocExp <= 512 && TB >= 1 && TB <= 16, "iu8 ctr bounds");

    const int G = *ucount;
    if (G <= 0) return;

    const int tot_gu = G * kNgu;
    const int tot    = tot_gu + G * kNd;
    const int tid    = (int)threadIdx.x;
    const int wid    = tid >> 5;   // 0..7 -> wave jb
    const int lane   = tid & 31;
    const int l16    = lane & 15;
    const int hi     = lane >> 4;
    const bool w0    = (tid < 32);

    // 14,916 B total LDS (<= 16 KiB -> 3-4 WGs/CU LDS-wise, 2 WGs/CU at <=112 VGPR!)
    __shared__ union {
        struct {
            int   q[16][8][8];  // 8,192 B: [tok 0..15][jb 0..7][8 int32 = 32 int8]
            float d[16][8];     //   512 B
            float sy[16][8];    //   512 B
        } x;
        float v[8][16][17];     // 8,704 B: padded 8-way binary tree reduction buffer
        gxi::BlockQ8_1 bq[80];  // 3,840 B: single-token Q8_1 buffer for Light branch
    } smU;
    __shared__ float smGu[64][17];  // 4,352 B: Gate FP32 handoff for SwiGLU fusion
    __shared__ int   smTok[16];     //    64 B
    __shared__ int   smSlot[16];    //    64 B
    __shared__ int   s_t;           //     4 B

    unsigned nxt_tk = 0u;
    if (w0) nxt_tk = atomicAdd(&g_v04_moe_ctr.ticket, 1u);

    for (;;) {
        __syncthreads();
        if (w0) {
            const int cur = (int)((unsigned)__builtin_amdgcn_readfirstlane((int)nxt_tk) >> 5);
            s_t = cur;
            if (cur < tot) nxt_tk = atomicAdd(&g_v04_moe_ctr.ticket, 1u);
        }
        __syncthreads();
        const int tk = s_t;
        if (tk >= tot) break;

        if (tk < tot_gu) {
            const int u  = tk / kNgu;
            const int bx = tk - u * kNgu;
            const unsigned mask = umask[u];
            const int li = uniq_li[u];
            const uint8_t* ex = (mask != 0u) ? v04_ex_base<Spec, WT_G>(D, li) : nullptr;
            if (ex != nullptr) {
                const int cnt = __popc(mask);
                const int m0  = bx * kV04BM;

                if (tid < TB) {
                    if ((mask >> tid) & 1u) {
                        const int pos = __popc(mask & ((1u << tid) - 1u));
                        smTok[pos]  = tid;
                        smSlot[pos] = uslot[u * TB + tid];
                    }
                }
                if (bx == 0 && tid == 0) {
                    if (D.ex_hits) atomicAdd(&D.ex_hits[li], (unsigned)cnt);
                    if (D.ex_miss && D.ex_loc && D.ex_loc[li] < 0) atomicAdd(D.ex_miss, cnt);
                }
                __syncthreads();

                if (cnt >= min_tok) {
                    // ---- Heavy iu8 GU (v0.5.1 Track R4): `s0` outer, hoisted `a_frag` across
                    //      all 4 row passes `p = 0..3`, `shfl_xor16` weight unpack dedup! ----
#pragma unroll 1
                    for (int pass = 0; pass < 2; ++pass) {
                        const uint8_t* base_mat = (pass == 0) ? ex : (ex + D.ex_gb);
                        const int64_t rstride   = (pass == 0) ? D.ex_rbg : D.ex_rbu;
                        float acc[4][8];
#pragma unroll
                        for (int p = 0; p < 4; ++p)
#pragma unroll
                            for (int i = 0; i < 8; ++i) acc[p][i] = 0.0f;

#pragma unroll 1
                        for (int s0 = 0; s0 < kMaxSbGu; ++s0) {
                            const int kb0 = s0 << 3;
                            // Stage cnt <= 16 tokens x up to 8 Q8_1 blocks into smU.x ONCE for all 4 passes
                            if (mixed_q8 != nullptr) {
                                const int st_blk  = tid >> 1;
                                const int st_half = tid & 1;
                                const int st_tk   = st_blk >> 3;
                                const int st_jb   = st_blk & 7;
                                const int sb_idx  = kb0 + st_jb;
                                if (st_tk < cnt && sb_idx < kNbsGu) {
                                    const gxi::BlockQ8_1& bk =
                                        mixed_q8[(size_t)smTok[st_tk] * kNbsGu + sb_idx];
                                    if (st_half == 0) {
                                        smU.x.d[st_tk][st_jb]  = bk.d;
                                        smU.x.sy[st_tk][st_jb] = bk.sy0 + bk.sy1;
                                    }
                                    const int* src_q = reinterpret_cast<const int*>(bk.qs) + st_half * 4;
                                    smU.x.q[st_tk][st_jb][st_half * 4 + 0] = src_q[0];
                                    smU.x.q[st_tk][st_jb][st_half * 4 + 1] = src_q[1];
                                    smU.x.q[st_tk][st_jb][st_half * 4 + 2] = src_q[2];
                                    smU.x.q[st_tk][st_jb][st_half * 4 + 3] = src_q[3];
                                } else {
                                    if (st_half == 0) {
                                        smU.x.d[st_tk][st_jb]  = 0.0f;
                                        smU.x.sy[st_tk][st_jb] = 0.0f;
                                    }
                                    smU.x.q[st_tk][st_jb][st_half * 4 + 0] = 0;
                                    smU.x.q[st_tk][st_jb][st_half * 4 + 1] = 0;
                                    smU.x.q[st_tk][st_jb][st_half * 4 + 2] = 0;
                                    smU.x.q[st_tk][st_jb][st_half * 4 + 3] = 0;
                                }
                            } else {
#pragma unroll 1
                                for (int blk_i = wid; blk_i < 128; blk_i += 8) {
                                    const int st_tk  = blk_i >> 3;
                                    const int st_jb  = blk_i & 7;
                                    const int sb_idx = kb0 + st_jb;
                                    if (st_tk < cnt && sb_idx < kNbsGu) {
                                        const float xv = mixed[(size_t)smTok[st_tk] * kEmbd + (sb_idx << 5) + lane];
                                        float amax = fabsf(xv);
#pragma unroll
                                        for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor(amax, o));
                                        const float d = amax / 127.0f;
                                        const float inv = (d != 0.0f) ? (1.0f / d) : 0.0f;
                                        int qv = (int)rintf(xv * inv);
                                        qv = qv < -127 ? -127 : (qv > 127 ? 127 : qv);
                                        reinterpret_cast<int8_t*>(smU.x.q[st_tk][st_jb])[lane] = (int8_t)qv;
                                        int qs = qv;
                                        qs += __shfl_down(qs, 8);
                                        qs += __shfl_down(qs, 4);
                                        qs += __shfl_down(qs, 2);
                                        qs += __shfl_down(qs, 1);
                                        const float sy0 = (float)qs;
                                        const float sy1 = __shfl(sy0, 16);
                                        if (lane == 0) {
                                            smU.x.d[st_tk][st_jb]  = d;
                                            smU.x.sy[st_tk][st_jb] = sy0 + sy1;
                                        }
                                    } else {
                                        reinterpret_cast<int8_t*>(smU.x.q[st_tk][st_jb])[lane] = 0;
                                        if (lane == 0) {
                                            smU.x.d[st_tk][st_jb]  = 0.0f;
                                            smU.x.sy[st_tk][st_jb] = 0.0f;
                                        }
                                    }
                                }
                            }
                            __syncthreads();

                            const int sb = kb0 + wid;
                            if (sb < kNbsGu) {
                                const v4i32 xa = {smU.x.q[l16][wid][0], smU.x.q[l16][wid][1],
                                                  smU.x.q[l16][wid][2], smU.x.q[l16][wid][3]};
                                const v4i32 xb = {smU.x.q[l16][wid][4], smU.x.q[l16][wid][5],
                                                  smU.x.q[l16][wid][6], smU.x.q[l16][wid][7]};
                                v04_iu8_wmma_64row_step<WT_G>(
                                    base_mat + (int64_t)(m0 + l16) * rstride, rstride * 16,
                                    sb, wid, hi, xa, xb, smU.x.d, smU.x.sy, acc);
                            }
                            __syncthreads();
                        }

                        // Exact 8-way binary tree reduction for each 16-row slice p = 0..3
#pragma unroll
                        for (int p = 0; p < 4; ++p) {
                            const int r0 = m0 + p * 16;
#pragma unroll
                            for (int i = 0; i < 8; ++i) {
                                const int tk_i = i * 2 + hi;
                                if (tk_i < cnt) smU.v[wid][l16][tk_i] = acc[p][i];
                            }
                            __syncthreads();

                            for (int idx = tid; idx < 16 * cnt; idx += 256) {
                                const int rr   = idx / cnt;
                                const int tk_i = idx - rr * cnt;
                                const float v01 = smU.v[0][rr][tk_i] + smU.v[1][rr][tk_i];
                                const float v23 = smU.v[2][rr][tk_i] + smU.v[3][rr][tk_i];
                                const float v45 = smU.v[4][rr][tk_i] + smU.v[5][rr][tk_i];
                                const float v67 = smU.v[6][rr][tk_i] + smU.v[7][rr][tk_i];
                                const float res = (v01 + v23) + (v45 + v67);
                                if (pass == 0) {
                                    smGu[p * 16 + rr][tk_i] = res;
                                } else {
                                    const int t = smTok[tk_i];
                                    const int j = smSlot[tk_i];
                                    hbuf[((int64_t)t * kTopK + j) * kFfn + (r0 + rr)] =
                                        v04_silu_f(smGu[p * 16 + rr][tk_i]) * res;
                                }
                            }
                            __syncthreads();
                        }
                    }
                } else {
                    // ---- Light iu8 GU: exact 0-ULP 8-group sdot4 matching Heavy iu8 WMMA ----
                    for (int k = 0; k < cnt; ++k) {
                        const int t = smTok[k];
                        const int j = smSlot[k];
                        const gxi::BlockQ8_1* bq_ptr = nullptr;
                        if (mixed_q8 != nullptr) {
                            bq_ptr = mixed_q8 + (size_t)t * kNbsGu;
                        } else {
                            for (int b = wid; b < kNbsGu; b += 8) {
                                gxi::ibq_make_warp(mixed + (size_t)t * kEmbd + (b << 5), &smU.bq[b], lane);
                            }
                            __syncthreads();
                            bq_ptr = smU.bq;
                        }
                        for (int rr = wid; rr < kV04BM; rr += 8) {
                            const int r = m0 + rr;
                            const float ag = v04_iu8_row_sdot4<WT_G, kEmbd>(
                                ex + (int64_t)r * D.ex_rbg, bq_ptr, lane);
                            const float au = v04_iu8_row_sdot4<WT_G, kEmbd>(
                                ex + D.ex_gb + (int64_t)r * D.ex_rbu, bq_ptr, lane);
                            if (lane == 0) {
                                hbuf[((int64_t)t * kTopK + j) * kFfn + r] = v04_silu_f(ag) * au;
                            }
                        }
                        if (mixed_q8 == nullptr) __syncthreads();
                    }
                }
            }
            __scoped_atomic_thread_fence(__ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
            __syncthreads();
            if (w0) atomicAdd(&g_v04_moe_ctr.grp[u], 1u);
        } else {
            // ---------------- Down iu8 ticket ----------------
            const int d  = tk - tot_gu;
            const int u  = d / kNd;
            const int bx = d - u * kNd;
            const unsigned mask = umask[u];
            const int li = uniq_li[u];
            const uint8_t* ex = (mask != 0u) ? v04_ex_base<Spec, WT_D>(D, li) : nullptr;
            if (ex != nullptr) {
                const int cnt = __popc(mask);
                const int m0  = bx * kV04BM;
                const uint8_t* ex_d = ex + D.ex_gb + D.ex_ub;

                if (tid < TB) {
                    if ((mask >> tid) & 1u) {
                        const int pos = __popc(mask & ((1u << tid) - 1u));
                        smTok[pos]  = tid;
                        smSlot[pos] = uslot[u * TB + tid];
                    }
                }

                if (w0) {
                    while ((unsigned)__builtin_amdgcn_readfirstlane(
                               (int)__hip_atomic_load(&g_v04_moe_ctr.grp[u], __ATOMIC_RELAXED,
                                                      __HIP_MEMORY_SCOPE_AGENT)) < (unsigned)(kNgu << 5)) {
                        asm volatile("s_sleep 1" ::: "memory");
                    }
                }
                __syncthreads();
                __scoped_atomic_thread_fence(__ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT);

                if (cnt >= min_tok) {
                    // ---- Heavy iu8 Down (v0.5.1 Track R4): `s0` outer, hoisted `a_frag` across
                    //      all 4 row passes `p = 0..3`, `shfl_xor16` weight unpack dedup! ----
                    float acc[4][8];
#pragma unroll
                    for (int p = 0; p < 4; ++p)
#pragma unroll
                        for (int i = 0; i < 8; ++i) acc[p][i] = 0.0f;

#pragma unroll 1
                    for (int s0 = 0; s0 < kMaxSbDn; ++s0) {
                        const int kb0 = s0 << 3;
#pragma unroll 1
                        for (int blk_i = wid; blk_i < 128; blk_i += 8) {
                            const int st_tk  = blk_i >> 3;
                            const int st_jb  = blk_i & 7;
                            const int sb_idx = kb0 + st_jb;
                            if (st_tk < cnt && sb_idx < kNbsDn) {
                                const int t = smTok[st_tk], j = smSlot[st_tk];
                                const float hv = hbuf[((size_t)t * kTopK + j) * kFfn + (sb_idx << 5) + lane];
                                float amax = fabsf(hv);
#pragma unroll
                                for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor(amax, o));
                                const float dsc = amax / 127.0f;
                                const float inv = (dsc != 0.0f) ? (1.0f / dsc) : 0.0f;
                                int qv = (int)rintf(hv * inv);
                                qv = qv < -127 ? -127 : (qv > 127 ? 127 : qv);
                                reinterpret_cast<int8_t*>(smU.x.q[st_tk][st_jb])[lane] = (int8_t)qv;
                                int qs = qv;
                                qs += __shfl_down(qs, 8);
                                qs += __shfl_down(qs, 4);
                                qs += __shfl_down(qs, 2);
                                qs += __shfl_down(qs, 1);
                                const float sy0 = (float)qs;
                                const float sy1 = __shfl(sy0, 16);
                                if (lane == 0) {
                                    smU.x.d[st_tk][st_jb]  = dsc;
                                    smU.x.sy[st_tk][st_jb] = sy0 + sy1;
                                }
                            } else {
                                reinterpret_cast<int8_t*>(smU.x.q[st_tk][st_jb])[lane] = 0;
                                if (lane == 0) {
                                    smU.x.d[st_tk][st_jb]  = 0.0f;
                                    smU.x.sy[st_tk][st_jb] = 0.0f;
                                }
                            }
                        }
                        __syncthreads();

                        const int sb = kb0 + wid;
                        if (sb < kNbsDn) {
                            const v4i32 xa = {smU.x.q[l16][wid][0], smU.x.q[l16][wid][1],
                                              smU.x.q[l16][wid][2], smU.x.q[l16][wid][3]};
                            const v4i32 xb = {smU.x.q[l16][wid][4], smU.x.q[l16][wid][5],
                                              smU.x.q[l16][wid][6], smU.x.q[l16][wid][7]};
                            v04_iu8_wmma_64row_step<WT_D>(
                                ex_d + (int64_t)(m0 + l16) * D.ex_rbd, D.ex_rbd * 16,
                                sb, wid, hi, xa, xb, smU.x.d, smU.x.sy, acc);
                        }
                        __syncthreads();
                    }

#pragma unroll
                    for (int p = 0; p < 4; ++p) {
                        const int r0 = m0 + p * 16;
#pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            const int tk_i = i * 2 + hi;
                            if (tk_i < cnt) smU.v[wid][l16][tk_i] = acc[p][i];
                        }
                        __syncthreads();

                        for (int idx = tid; idx < 16 * cnt; idx += 256) {
                            const int rr   = idx / cnt;
                            const int tk_i = idx - rr * cnt;
                            const float v01 = smU.v[0][rr][tk_i] + smU.v[1][rr][tk_i];
                            const float v23 = smU.v[2][rr][tk_i] + smU.v[3][rr][tk_i];
                            const float v45 = smU.v[4][rr][tk_i] + smU.v[5][rr][tk_i];
                            const float v67 = smU.v[6][rr][tk_i] + smU.v[7][rr][tk_i];
                            const int t = smTok[tk_i], j = smSlot[tk_i];
                            down_part[((size_t)t * kTopK + j) * kEmbd + (r0 + rr)] = (v01 + v23) + (v45 + v67);
                        }
                        __syncthreads();
                    }
                } else {
                    for (int k = 0; k < cnt; ++k) {
                        const int t = smTok[k], j = smSlot[k];
                        for (int b = wid; b < kNbsDn; b += 8) {
                            gxi::ibq_make_warp(
                                hbuf + ((size_t)t * kTopK + j) * kFfn + (b << 5), &smU.bq[b], lane);
                        }
                        __syncthreads();
                        for (int rr = wid; rr < kV04BM; rr += 8) {
                            const int r = m0 + rr;
                            const float a = v04_iu8_row_sdot4<WT_D, kFfn>(
                                ex_d + (int64_t)r * D.ex_rbd, smU.bq, lane);
                            if (lane == 0) {
                                down_part[((size_t)t * kTopK + j) * kEmbd + r] = a;
                            }
                        }
                        __syncthreads();
                    }
                }
            }
        }
    }

    __syncthreads();
    if (w0) {
        __scoped_atomic_thread_fence(__ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
        if (((unsigned)__builtin_amdgcn_readfirstlane((int)atomicAdd(&g_v04_moe_ctr.done, 1u)) >> 5) ==
            (unsigned)(gridDim.x - 1)) {
            for (int g = tid; g < G; g += 32) {
                __hip_atomic_store(&g_v04_moe_ctr.grp[g], 0u, __ATOMIC_RELAXED,
                                   __HIP_MEMORY_SCOPE_AGENT);
            }
            __scoped_atomic_thread_fence(__ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
            if (tid == 0) {
                __hip_atomic_store(&g_v04_moe_ctr.ticket, 0u, __ATOMIC_RELAXED,
                                   __HIP_MEMORY_SCOPE_AGENT);
                __hip_atomic_store(&g_v04_moe_ctr.done, 0u, __ATOMIC_RELAXED,
                                   __HIP_MEMORY_SCOPE_AGENT);
            }
        }
    }
}

// ============================================================================
// 10. Part 3B (Standalone T=1 Helpers — 0-ULP Bit-Identical to Light/Heavy/Burst!)
//     `k_v04_moe_t1_f16_wmma` (GU + Down) and `k_v04_moe_t1_iu8_sdot4` (GU + Down)
// ============================================================================
template <typename Spec, int WT_G>
__global__ void __launch_bounds__(256, 3)
k_v04_moe_t1_f16_wmma(V04ExDesc D, const float* __restrict__ mixed,
                      const int* __restrict__ local_e, const int* __restrict__ n_local,
                      float* __restrict__ hbuf) {
    GX_KACQ();
    static constexpr int kEmbd  = Spec::kEmbd;
    static constexpr int kFfn   = Spec::kFfn;
    static constexpr int kNbsGu = kEmbd >> 5;
    static_assert((kFfn % kV04BM) == 0 && (kEmbd % 32) == 0, "t1_gu geometry");

    const int j = (int)blockIdx.y;
    if (j >= *n_local) return;
    const int li = v04_local_expert<Spec>(local_e[j]);
    const uint8_t* ex = v04_ex_base<Spec, WT_G>(D, li);
    if (!ex) return;

    const int bx   = (int)blockIdx.x;
    const int m0   = bx * kV04BM;
    const int tid  = (int)threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int l16  = lane & 15;
    const int half = lane >> 4;

    // 5,376 B LDS: entire _Float16 mixed[kEmbd] loaded ONCE -> ZERO barriers in K-loop!
    __shared__ __align__(16) _Float16 smX1[kEmbd];
    __shared__ float smGu[64];

    for (int idx = tid; idx < (kEmbd >> 2); idx += 256) {
        const float4 xf = reinterpret_cast<const float4*>(mixed)[idx];
        reinterpret_cast<uint2*>(smX1)[idx] = v04_f4_to_f16x4(xf);
    }
    if (bx == 0 && tid == 0) {
        if (D.ex_hits) atomicAdd(&D.ex_hits[li], 1u);
        if (D.ex_miss && D.ex_loc && D.ex_loc[li] < 0) atomicAdd(D.ex_miss, 1);
    }
    __syncthreads();

    const int r_loc = (wid & 3) * 16 + l16;
    const int r_my  = m0 + r_loc;
    const uint8_t* w_row = nullptr;
    const uint16_t* w_sc = nullptr;
    if (wid < 4) v04_mat_row_ptr<Spec, WT_G, 0>(ex, D, r_my, w_row, w_sc);
    else         v04_mat_row_ptr<Spec, WT_G, 1>(ex, D, r_my, w_row, w_sc);

    const v16f16 z16 = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
    v8f32 acc = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    const uint4* smX_u4 = reinterpret_cast<const uint4*>(smX1);

#pragma unroll 1
    for (int sb = 0; sb < kNbsGu; ++sb) {
        V04SubBlk<WT_G> sub;
        sub.init(w_row, w_sc, sb);
        {
            const v16f16 bw0 = sub.template half<0>();
            __builtin_amdgcn_sched_barrier(0);
            const v16f16 ax0 = (l16 == 0)
                ? v04_u4x2_to_v16f16(smX_u4[sb * 4 + 0], smX_u4[sb * 4 + 1])
                : z16;
            acc = v04_wmma_f16(ax0, bw0, acc);
        }
        __builtin_amdgcn_sched_barrier(0);
        {
            const v16f16 bw1 = sub.template half<1>();
            __builtin_amdgcn_sched_barrier(0);
            const v16f16 ax1 = (l16 == 0)
                ? v04_u4x2_to_v16f16(smX_u4[sb * 4 + 2], smX_u4[sb * 4 + 3])
                : z16;
            acc = v04_wmma_f16(ax1, bw1, acc);
        }
    }

    // Token t = 0 lives at half == 0, i == 0 (lanes 0..15)
    if (wid < 4 && half == 0) smGu[r_loc] = acc[0];
    __syncthreads();
    if (wid >= 4 && half == 0) {
        hbuf[(size_t)j * kFfn + r_my] = v04_silu_f(smGu[r_loc]) * acc[0];
    }
}

template <typename Spec, int WT_D>
__global__ void __launch_bounds__(256, 3)
k_v04_moe_t1_down_f16_wmma(V04ExDesc D, const float* __restrict__ hbuf,
                           const int* __restrict__ local_e, const float* __restrict__ lw,
                           const int* __restrict__ n_local,
                           float* __restrict__ down_part, float* __restrict__ routed) {
    GX_KACQ();
    static constexpr int kEmbd  = Spec::kEmbd;
    static constexpr int kFfn   = Spec::kFfn;
    static constexpr int kNbsDn = kFfn >> 5;
    static_assert((kEmbd % 128) == 0 && (kFfn % 32) == 0, "t1_down geometry");

    // 8 waves x 16 rows = 128 output rows per CTA
    const int tid  = (int)threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int l16  = lane & 15;
    const int half = lane >> 4;
    const int r_my = (int)blockIdx.x * 128 + wid * 16 + l16;

    __shared__ __align__(16) _Float16 smH1[kFfn];  // <= 1,280 B LDS!

    const int nl = *n_local;
    const v16f16 z16 = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
    const uint4* smH_u4 = reinterpret_cast<const uint4*>(smH1);
    float routed_acc = 0.0f;

    for (int j = 0; j < nl; ++j) {
        const float wj = lw[j];
        const int li = v04_local_expert<Spec>(local_e[j]);
        const uint8_t* ex = v04_ex_base<Spec, WT_D>(D, li);
        if (!ex) continue;

        for (int idx = tid; idx < (kFfn >> 2); idx += 256) {
            const float4 hf = reinterpret_cast<const float4*>(hbuf + (size_t)j * kFfn)[idx];
            reinterpret_cast<uint2*>(smH1)[idx] = v04_f4_to_f16x4(hf);
        }
        __syncthreads();

        const uint8_t* w_row = nullptr;
        const uint16_t* w_sc = nullptr;
        v04_mat_row_ptr<Spec, WT_D, 2>(ex, D, r_my, w_row, w_sc);

        v8f32 acc = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll 1
        for (int sb = 0; sb < kNbsDn; ++sb) {
            V04SubBlk<WT_D> sub;
            sub.init(w_row, w_sc, sb);
            {
                const v16f16 bw0 = sub.template half<0>();
                __builtin_amdgcn_sched_barrier(0);
                const v16f16 ax0 = (l16 == 0)
                    ? v04_u4x2_to_v16f16(smH_u4[sb * 4 + 0], smH_u4[sb * 4 + 1])
                    : z16;
                acc = v04_wmma_f16(ax0, bw0, acc);
            }
            __builtin_amdgcn_sched_barrier(0);
            {
                const v16f16 bw1 = sub.template half<1>();
                __builtin_amdgcn_sched_barrier(0);
                const v16f16 ax1 = (l16 == 0)
                    ? v04_u4x2_to_v16f16(smH_u4[sb * 4 + 2], smH_u4[sb * 4 + 3])
                    : z16;
                acc = v04_wmma_f16(ax1, bw1, acc);
            }
        }
        if (half == 0) {
            const float val = acc[0];
            if (down_part != nullptr) down_part[(size_t)j * kEmbd + r_my] = val;
            if (wj != 0.0f) routed_acc = fmaf(wj, val, routed_acc);
        }
        __syncthreads();
    }

    if (routed != nullptr && half == 0) {
        routed[r_my] = routed_acc;
    }
}

template <typename Spec, int WT_G>
__global__ void __launch_bounds__(256, 4)
k_v04_moe_t1_gu_iu8_sdot4(V04ExDesc D, const float* __restrict__ mixed,
                          const gxi::BlockQ8_1* __restrict__ mixed_q8,
                          const int* __restrict__ local_e, const int* __restrict__ n_local,
                          float* __restrict__ hbuf) {
    GX_KACQ();
    static constexpr int kEmbd  = Spec::kEmbd;
    static constexpr int kFfn   = Spec::kFfn;
    static constexpr int kNbsGu = kEmbd >> 5;

    const int j = (int)blockIdx.y;
    if (j >= *n_local) return;
    const int li = v04_local_expert<Spec>(local_e[j]);
    const uint8_t* ex = v04_ex_base<Spec, WT_G>(D, li);
    if (!ex) return;

    const int wid  = (int)(threadIdx.x >> 5);
    const int lane = (int)(threadIdx.x & 31u);
    const int r    = (int)blockIdx.x * 8 + wid;

    __shared__ gxi::BlockQ8_1 smBq[kNbsGu];
    const gxi::BlockQ8_1* bq = mixed_q8;
    if (bq == nullptr) {
        for (int b = wid; b < kNbsGu; b += 8) {
            gxi::ibq_make_warp(mixed + (b << 5), &smBq[b], lane);
        }
        __syncthreads();
        bq = smBq;
    }
    if (r >= kFfn) return;

    const float ag = v04_iu8_row_sdot4<WT_G, kEmbd>(ex + (int64_t)r * D.ex_rbg, bq, lane);
    const float au = v04_iu8_row_sdot4<WT_G, kEmbd>(ex + D.ex_gb + (int64_t)r * D.ex_rbu, bq, lane);
    if (lane == 0) {
        if (r == 0) {
            if (D.ex_hits) atomicAdd(&D.ex_hits[li], 1u);
            if (D.ex_miss && D.ex_loc && D.ex_loc[li] < 0) atomicAdd(D.ex_miss, 1);
        }
        hbuf[(size_t)j * kFfn + r] = v04_silu_f(ag) * au;
    }
}

template <typename Spec, int WT_D>
__global__ void __launch_bounds__(256, 4)
k_v04_moe_t1_down_iu8_sdot4(V04ExDesc D, const float* __restrict__ hbuf,
                            const int* __restrict__ local_e, const float* __restrict__ lw,
                            const int* __restrict__ n_local,
                            float* __restrict__ down_part, float* __restrict__ routed) {
    GX_KACQ();
    static constexpr int kEmbd  = Spec::kEmbd;
    static constexpr int kFfn   = Spec::kFfn;
    static constexpr int kNbsDn = kFfn >> 5;

    const int wid  = (int)(threadIdx.x >> 5);
    const int lane = (int)(threadIdx.x & 31u);
    const int r    = (int)blockIdx.x * 8 + wid;

    __shared__ gxi::BlockQ8_1 smBq[kNbsDn];
    const int nl = *n_local;
    float routed_acc = 0.0f;

    for (int j = 0; j < nl; ++j) {
        const float wj = lw[j];
        const int li = v04_local_expert<Spec>(local_e[j]);
        const uint8_t* ex = v04_ex_base<Spec, WT_D>(D, li);
        if (!ex) continue;

        for (int b = wid; b < kNbsDn; b += 8) {
            gxi::ibq_make_warp(hbuf + (size_t)j * kFfn + (b << 5), &smBq[b], lane);
        }
        __syncthreads();

        if (r < kEmbd) {
            const float val = v04_iu8_row_sdot4<WT_D, kFfn>(
                ex + D.ex_gb + D.ex_ub + (int64_t)r * D.ex_rbd, smBq, lane);
            if (lane == 0) {
                if (down_part != nullptr) down_part[(size_t)j * kEmbd + r] = val;
                if (wj != 0.0f) routed_acc = fmaf(wj, val, routed_acc);
            }
        }
        __syncthreads();
    }

    if (routed != nullptr && lane == 0 && r < kEmbd) {
        routed[r] = routed_acc;
    }
}

// ============================================================================
// 11. Part 3C: Multi-Token CSR `PfBurst` MoE WMMA Entrypoints (`T = 17..128`)
//     Operates directly on `BurstCard`'s CSR arrays `(csr_nhot, csr_li, csr_off,
//     csr_cnt, csr_tok, csr_slot)`. Tiles `cnt` in 16-token WMMA chunks (32 tokens
//     per weight pass on hot burst experts!) with the EXACT SAME linear `k = 0, 16, ...`
//     `v_wmma_f32_16x16x16_f16_w32` math -> 0-ULP bit-identical to T=1 and T=2..16!
// ============================================================================
template <typename Spec, int WT_G>
__global__ void __launch_bounds__(256, 2)
k_v04_burst_moe_gu_wmma(V04ExDesc D, const float* __restrict__ mixed, float* __restrict__ hbuf,
                        const int* __restrict__ csr_li, const int* __restrict__ csr_off,
                        const int* __restrict__ csr_cnt, const int* __restrict__ csr_tok,
                        const int* __restrict__ csr_slot, const int* __restrict__ csr_nhot,
                        int min_tok) {
    GX_KACQ();
    static constexpr int kEmbd  = Spec::kEmbd;
    static constexpr int kFfn   = Spec::kFfn;
    static constexpr int kTopK  = Spec::kTopK;
    static constexpr int kNbsGu = kEmbd >> 5;
    static_assert((kFfn % kV04BM) == 0 && (kEmbd % 32) == 0, "burst_gu geometry");

    const int u = (int)blockIdx.y;
    if (u >= *csr_nhot) return;
    const int cnt = csr_cnt[u];
    if (cnt <= 0) return;
    const int li = csr_li[u];
    const uint8_t* ex = v04_ex_base<Spec, WT_G>(D, li);
    if (!ex) return;

    const int off  = csr_off[u];
    const int m0   = (int)blockIdx.x * kV04BM;
    const int tid  = (int)threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int l16  = lane & 15;
    const int half = lane >> 4;
    const int xs   = (l16 >> 1) & 3;

    // 20,736 B total LDS (<= 28,672 B -> 2 WGs/CU!)
    // Double-buffered BM=64 smW + 32-token smX (2 x 16-token WMMA tiles per weight pass!)
    __shared__ union {
        struct {
            uint4 wg[2][64][4];  // 8,192 B
            uint4 wu[2][64][4];  // 8,192 B
        } w;
        float gu[64][33];        // 8,448 B padded SwiGLU Gate handoff for up to 32 tokens
    } smW;
    __shared__ uint4 smX[2][32][4];  // 4,096 B
    __shared__ int   smTok[32];      //   128 B
    __shared__ int   smSlot[32];     //   128 B

    const int lr_w = tid & 63;
    const uint8_t* hw_row = nullptr;
    const uint16_t* hw_sc = nullptr;
    if (wid < 2)      v04_mat_row_ptr<Spec, WT_G, 0>(ex, D, m0 + lr_w, hw_row, hw_sc);
    else if (wid < 4) v04_mat_row_ptr<Spec, WT_G, 1>(ex, D, m0 + lr_w, hw_row, hw_sc);

    const uint8_t* lw_row = nullptr;
    const uint16_t* lw_sc = nullptr;
    if (wid < 4) v04_mat_row_ptr<Spec, WT_G, 0>(ex, D, m0 + wid * 16 + l16, lw_row, lw_sc);
    else         v04_mat_row_ptr<Spec, WT_G, 1>(ex, D, m0 + (wid - 4) * 16 + l16, lw_row, lw_sc);

    const int wr = (wid & 3) * 16 + l16;
    const int ws = (wr >> 1) & 3;
    const bool is_up = (wid >= 4);

    for (int c0 = 0; c0 < cnt; c0 += 32) {
        const int cn = (cnt - c0 < 32) ? (cnt - c0) : 32;
        if (tid < cn) {
            smTok[tid]  = csr_tok[off + c0 + tid];
            smSlot[tid] = csr_slot[off + c0 + tid];
        }
        __syncthreads();

        v8f32 acc0 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        v8f32 acc1 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        const bool do_hi = (cn > 16);

        if (cn >= min_tok) {
            // Load 32 tokens x 32 floats = 256 float4s using Waves 4..7 (2 float4s/thread)
            auto load_x32 = [&](int sb_i, int buf) {
                const int lt = tid - 128;  // 0..127
                const int c8 = lt & 7;
                const int t0 = lt >> 3;         // 0..15
                const int t1 = t0 + 16;         // 16..31
                const int sw0 = (c8 >> 1) ^ ((t0 >> 1) & 3);
                const int sw1 = (c8 >> 1) ^ ((t1 >> 1) & 3);
                uint2 v0 = make_uint2(0u, 0u), v1 = make_uint2(0u, 0u);
                if (t0 < cn) {
                    v0 = v04_f4_to_f16x4(*reinterpret_cast<const float4*>(
                        mixed + (int64_t)smTok[t0] * kEmbd + (sb_i << 5) + (c8 << 2)));
                }
                if (t1 < cn) {
                    v1 = v04_f4_to_f16x4(*reinterpret_cast<const float4*>(
                        mixed + (int64_t)smTok[t1] * kEmbd + (sb_i << 5) + (c8 << 2)));
                }
                reinterpret_cast<uint2*>(&smX[buf][t0][sw0])[c8 & 1] = v0;
                reinterpret_cast<uint2*>(&smX[buf][t1][sw1])[c8 & 1] = v1;
            };

            if (wid < 2)      v04_dequant_to_swz_lds<WT_G>(hw_row, hw_sc, 0, smW.w.wg[0], lr_w);
            else if (wid < 4) v04_dequant_to_swz_lds<WT_G>(hw_row, hw_sc, 0, smW.w.wu[0], lr_w);
            else              load_x32(0, 0);
            __syncthreads();

#pragma unroll 1
            for (int sb = 0; sb < kNbsGu; ++sb) {
                const int cur = sb & 1, nxt = cur ^ 1;
#pragma unroll
                for (int ks = 0; ks < 2; ++ks) {
                    const int c0_u4 = ks * 2, c1_u4 = ks * 2 + 1;
                    const v16f16 bw = is_up
                        ? v04_u4x2_to_v16f16(smW.w.wu[cur][wr][c0_u4 ^ ws], smW.w.wu[cur][wr][c1_u4 ^ ws])
                        : v04_u4x2_to_v16f16(smW.w.wg[cur][wr][c0_u4 ^ ws], smW.w.wg[cur][wr][c1_u4 ^ ws]);
                    const v16f16 ax0 = v04_u4x2_to_v16f16(
                        smX[cur][l16][c0_u4 ^ xs], smX[cur][l16][c1_u4 ^ xs]);
                    acc0 = v04_wmma_f16(ax0, bw, acc0);
                    if (do_hi) {
                        const v16f16 ax1 = v04_u4x2_to_v16f16(
                            smX[cur][16 + l16][c0_u4 ^ xs], smX[cur][16 + l16][c1_u4 ^ xs]);
                        acc1 = v04_wmma_f16(ax1, bw, acc1);
                    }
                }
                if (sb + 1 < kNbsGu) {
                    if (wid < 2)      v04_dequant_to_swz_lds<WT_G>(hw_row, hw_sc, sb + 1, smW.w.wg[nxt], lr_w);
                    else if (wid < 4) v04_dequant_to_swz_lds<WT_G>(hw_row, hw_sc, sb + 1, smW.w.wu[nxt], lr_w);
                    else              load_x32(sb + 1, nxt);
                    __syncthreads();
                }
            }
            __syncthreads();
        } else {
            // cn < min_tok (<= 16): exact register-direct light path
            if (tid < 128) {
                const int tok = tid >> 3, c8 = tid & 7, swz = (c8 >> 1) ^ ((tok >> 1) & 3);
                if (tok >= cn) {
                    reinterpret_cast<uint2*>(&smX[0][tok][swz])[c8 & 1] = make_uint2(0u, 0u);
                    reinterpret_cast<uint2*>(&smX[1][tok][swz])[c8 & 1] = make_uint2(0u, 0u);
                } else {
                    const float4 xf = *reinterpret_cast<const float4*>(
                        mixed + (int64_t)smTok[tok] * kEmbd + (c8 << 2));
                    reinterpret_cast<uint2*>(&smX[0][tok][swz])[c8 & 1] = v04_f4_to_f16x4(xf);
                }
            }
            __syncthreads();

#pragma unroll 1
            for (int sb = 0; sb < kNbsGu; ++sb) {
                const int cur = sb & 1, nxt = cur ^ 1;
                if (sb + 1 < kNbsGu && tid < (cn << 3)) {
                    const int tok = tid >> 3, c8 = tid & 7, swz = (c8 >> 1) ^ ((tok >> 1) & 3);
                    const float4 xf = *reinterpret_cast<const float4*>(
                        mixed + (int64_t)smTok[tok] * kEmbd + ((sb + 1) << 5) + (c8 << 2));
                    reinterpret_cast<uint2*>(&smX[nxt][tok][swz])[c8 & 1] = v04_f4_to_f16x4(xf);
                }
                V04SubBlk<WT_G> sub;
                sub.init(lw_row, lw_sc, sb);
                {
                    const v16f16 bw0 = sub.template half<0>();
                    __builtin_amdgcn_sched_barrier(0);
                    acc0 = v04_wmma_f16(v04_u4x2_to_v16f16(smX[cur][l16][0 ^ xs], smX[cur][l16][1 ^ xs]),
                                        bw0, acc0);
                }
                __builtin_amdgcn_sched_barrier(0);
                {
                    const v16f16 bw1 = sub.template half<1>();
                    __builtin_amdgcn_sched_barrier(0);
                    acc0 = v04_wmma_f16(v04_u4x2_to_v16f16(smX[cur][l16][2 ^ xs], smX[cur][l16][3 ^ xs]),
                                        bw1, acc0);
                }
                if (sb + 1 < kNbsGu) __syncthreads();
            }
        }

        if (wid < 4) {
            const int r_loc = wid * 16 + l16;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int k0 = i * 2 + half;
                if (k0 < cn) smW.gu[r_loc][k0] = acc0[i];
                if (do_hi && k0 + 16 < cn) smW.gu[r_loc][k0 + 16] = acc1[i];
            }
        }
        __syncthreads();
        if (wid >= 4) {
            const int r_loc = (wid - 4) * 16 + l16;
            const int r = m0 + r_loc;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int k0 = i * 2 + half;
                if (k0 < cn) {
                    hbuf[((int64_t)smTok[k0] * kTopK + smSlot[k0]) * kFfn + r] =
                        v04_silu_f(smW.gu[r_loc][k0]) * acc0[i];
                }
                if (do_hi && k0 + 16 < cn) {
                    const int k1 = k0 + 16;
                    hbuf[((int64_t)smTok[k1] * kTopK + smSlot[k1]) * kFfn + r] =
                        v04_silu_f(smW.gu[r_loc][k1]) * acc1[i];
                }
            }
        }
        __syncthreads();
    }
}

template <typename Spec, int WT_D>
__global__ void __launch_bounds__(256, 2)
k_v04_burst_moe_down_wmma(V04ExDesc D, const float* __restrict__ hbuf,
                          float* __restrict__ down_part,
                          const int* __restrict__ csr_li, const int* __restrict__ csr_off,
                          const int* __restrict__ csr_cnt, const int* __restrict__ csr_tok,
                          const int* __restrict__ csr_slot, const int* __restrict__ csr_nhot,
                          int min_tok) {
    GX_KACQ();
    static constexpr int kEmbd  = Spec::kEmbd;
    static constexpr int kFfn   = Spec::kFfn;
    static constexpr int kTopK  = Spec::kTopK;
    static constexpr int kNbsDn = kFfn >> 5;
    static_assert((kEmbd % kV04BM) == 0 && (kFfn % 32) == 0, "burst_down geometry");

    const int u = (int)blockIdx.y;
    if (u >= *csr_nhot) return;
    const int cnt = csr_cnt[u];
    if (cnt <= 0) return;
    const int li = csr_li[u];
    const uint8_t* ex = v04_ex_base<Spec, WT_D>(D, li);
    if (!ex) return;

    const int off  = csr_off[u];
    const int m0   = (int)blockIdx.x * kV04BM;
    const int tid  = (int)threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int l16  = lane & 15;
    const int half = lane >> 4;
    const int xs   = (l16 >> 1) & 3;

    // 12,544 B total LDS (<= 16 KiB -> 3-4 WGs/CU LDS-wise!)
    // Waves 0..3 compute tokens [c0..c0+15], Waves 4..7 compute tokens [c0+16..c0+31]
    __shared__ uint4 smWd[2][64][4];  // 8,192 B
    __shared__ uint4 smX[2][32][4];   // 4,096 B
    __shared__ int   smTok[32];       //   128 B
    __shared__ int   smSlot[32];      //   128 B

    const int lr_w = tid & 63;
    const uint8_t* hw_row = nullptr;
    const uint16_t* hw_sc = nullptr;
    if (wid < 2) v04_mat_row_ptr<Spec, WT_D, 2>(ex, D, m0 + lr_w, hw_row, hw_sc);

    const uint8_t* lw_row = nullptr;
    const uint16_t* lw_sc = nullptr;
    if (wid < 4) v04_mat_row_ptr<Spec, WT_D, 2>(ex, D, m0 + wid * 16 + l16, lw_row, lw_sc);

    const int w_m = wid & 3;
    const int w_n = wid >> 2;  // 0 = tokens 0..15, 1 = tokens 16..31
    const int wr  = w_m * 16 + l16;
    const int ws  = (wr >> 1) & 3;

    for (int c0 = 0; c0 < cnt; c0 += 32) {
        const int cn = (cnt - c0 < 32) ? (cnt - c0) : 32;
        if (tid < cn) {
            smTok[tid]  = csr_tok[off + c0 + tid];
            smSlot[tid] = csr_slot[off + c0 + tid];
        }
        __syncthreads();

        v8f32 acc = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

        if (cn >= min_tok) {
            auto load_h32 = [&](int sb_i, int buf) {
                const int lt = tid - 128;
                const int c8 = lt & 7;
                const int t0 = lt >> 3;
                const int t1 = t0 + 16;
                const int sw0 = (c8 >> 1) ^ ((t0 >> 1) & 3);
                const int sw1 = (c8 >> 1) ^ ((t1 >> 1) & 3);
                uint2 v0 = make_uint2(0u, 0u), v1 = make_uint2(0u, 0u);
                if (t0 < cn) {
                    v0 = v04_f4_to_f16x4(*reinterpret_cast<const float4*>(
                        hbuf + ((int64_t)smTok[t0] * kTopK + smSlot[t0]) * kFfn + (sb_i << 5) + (c8 << 2)));
                }
                if (t1 < cn) {
                    v1 = v04_f4_to_f16x4(*reinterpret_cast<const float4*>(
                        hbuf + ((int64_t)smTok[t1] * kTopK + smSlot[t1]) * kFfn + (sb_i << 5) + (c8 << 2)));
                }
                reinterpret_cast<uint2*>(&smX[buf][t0][sw0])[c8 & 1] = v0;
                reinterpret_cast<uint2*>(&smX[buf][t1][sw1])[c8 & 1] = v1;
            };

            if (wid < 2)      v04_dequant_to_swz_lds<WT_D>(hw_row, hw_sc, 0, smWd[0], lr_w);
            else if (wid >= 4) load_h32(0, 0);
            __syncthreads();

            const bool wave_active = (w_n == 0) || (cn > 16);
            const int x_row = w_n * 16 + l16;

#pragma unroll 1
            for (int sb = 0; sb < kNbsDn; ++sb) {
                const int cur = sb & 1, nxt = cur ^ 1;
                if (wave_active) {
#pragma unroll
                    for (int ks = 0; ks < 2; ++ks) {
                        const int c0_u4 = ks * 2, c1_u4 = ks * 2 + 1;
                        acc = v04_wmma_f16(
                            v04_u4x2_to_v16f16(smX[cur][x_row][c0_u4 ^ xs], smX[cur][x_row][c1_u4 ^ xs]),
                            v04_u4x2_to_v16f16(smWd[cur][wr][c0_u4 ^ ws], smWd[cur][wr][c1_u4 ^ ws]),
                            acc);
                    }
                }
                if (sb + 1 < kNbsDn) {
                    if (wid < 2)       v04_dequant_to_swz_lds<WT_D>(hw_row, hw_sc, sb + 1, smWd[nxt], lr_w);
                    else if (wid >= 4) load_h32(sb + 1, nxt);
                    __syncthreads();
                }
            }
            if (wave_active) {
                const int r = m0 + w_m * 16 + l16;
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int k = w_n * 16 + i * 2 + half;
                    if (k < cn) {
                        down_part[((size_t)smTok[k] * kTopK + smSlot[k]) * kEmbd + r] = acc[i];
                    }
                }
            }
        } else {
            if (tid < 128) {
                const int tok = tid >> 3, c8 = tid & 7, swz = (c8 >> 1) ^ ((tok >> 1) & 3);
                if (tok >= cn) {
                    reinterpret_cast<uint2*>(&smX[0][tok][swz])[c8 & 1] = make_uint2(0u, 0u);
                    reinterpret_cast<uint2*>(&smX[1][tok][swz])[c8 & 1] = make_uint2(0u, 0u);
                } else {
                    const float4 hf = *reinterpret_cast<const float4*>(
                        hbuf + ((int64_t)smTok[tok] * kTopK + smSlot[tok]) * kFfn + (c8 << 2));
                    reinterpret_cast<uint2*>(&smX[0][tok][swz])[c8 & 1] = v04_f4_to_f16x4(hf);
                }
            }
            __syncthreads();

#pragma unroll 1
            for (int sb = 0; sb < kNbsDn; ++sb) {
                const int cur = sb & 1, nxt = cur ^ 1;
                if (sb + 1 < kNbsDn && tid < (cn << 3)) {
                    const int tok = tid >> 3, c8 = tid & 7, swz = (c8 >> 1) ^ ((tok >> 1) & 3);
                    const float4 hf = *reinterpret_cast<const float4*>(
                        hbuf + ((int64_t)smTok[tok] * kTopK + smSlot[tok]) * kFfn + ((sb + 1) << 5) + (c8 << 2));
                    reinterpret_cast<uint2*>(&smX[nxt][tok][swz])[c8 & 1] = v04_f4_to_f16x4(hf);
                }
                if (wid < 4) {
                    V04SubBlk<WT_D> sub;
                    sub.init(lw_row, lw_sc, sb);
                    {
                        const v16f16 bw0 = sub.template half<0>();
                        __builtin_amdgcn_sched_barrier(0);
                        acc = v04_wmma_f16(v04_u4x2_to_v16f16(smX[cur][l16][0 ^ xs], smX[cur][l16][1 ^ xs]),
                                           bw0, acc);
                    }
                    __builtin_amdgcn_sched_barrier(0);
                    {
                        const v16f16 bw1 = sub.template half<1>();
                        __builtin_amdgcn_sched_barrier(0);
                        acc = v04_wmma_f16(v04_u4x2_to_v16f16(smX[cur][l16][2 ^ xs], smX[cur][l16][3 ^ xs]),
                                           bw1, acc);
                    }
                }
                if (sb + 1 < kNbsDn) __syncthreads();
            }
            if (wid < 4) {
                const int r = m0 + wid * 16 + l16;
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int k = i * 2 + half;
                    if (k < cn) {
                        down_part[((size_t)smTok[k] * kTopK + smSlot[k]) * kEmbd + r] = acc[i];
                    }
                }
            }
        }
        __syncthreads();
    }
}

// Opt-in `iu8` CSR PfBurst GU + Down (exact 0-ULP to `iu8` T=1 and `iu8` persistent MoE!)
template <typename Spec, int WT_G>
__global__ void __launch_bounds__(256, 2)
k_v04_burst_moe_gu_iu8_wmma(V04ExDesc D, const float* __restrict__ mixed,
                            const gxi::BlockQ8_1* __restrict__ mixed_q8,
                            float* __restrict__ hbuf,
                            const int* __restrict__ csr_li, const int* __restrict__ csr_off,
                            const int* __restrict__ csr_cnt, const int* __restrict__ csr_tok,
                            const int* __restrict__ csr_slot, const int* __restrict__ csr_nhot,
                            int min_tok) {
    GX_KACQ();
    static constexpr int kEmbd    = Spec::kEmbd;
    static constexpr int kFfn     = Spec::kFfn;
    static constexpr int kTopK    = Spec::kTopK;
    static constexpr int kNbsGu   = kEmbd >> 5;
    static constexpr int kMaxSbGu = (kNbsGu + 7) >> 3;

    const int u = (int)blockIdx.y;
    if (u >= *csr_nhot) return;
    const int cnt = csr_cnt[u];
    if (cnt <= 0) return;
    const int li = csr_li[u];
    const uint8_t* ex = v04_ex_base<Spec, WT_G>(D, li);
    if (!ex) return;

    const int off  = csr_off[u];
    const int m0   = (int)blockIdx.x * kV04BM;
    const int tid  = (int)threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int l16  = lane & 15;
    const int hi   = lane >> 4;

    __shared__ union {
        struct {
            int   q[16][8][8];
            float d[16][8];
            float sy[16][8];
        } x;
        float v[8][16][17];
        gxi::BlockQ8_1 bq[80];
    } smU;
    __shared__ float smGu[64][17];
    __shared__ int   smTok[16];
    __shared__ int   smSlot[16];

    for (int c0 = 0; c0 < cnt; c0 += 16) {
        const int cn = (cnt - c0 < 16) ? (cnt - c0) : 16;
        if (tid < cn) {
            smTok[tid]  = csr_tok[off + c0 + tid];
            smSlot[tid] = csr_slot[off + c0 + tid];
        }
        __syncthreads();

        if (cn >= min_tok) {
#pragma unroll 1
            for (int pass = 0; pass < 2; ++pass) {
                const uint8_t* base_mat = (pass == 0) ? ex : (ex + D.ex_gb);
                const int64_t rstride   = (pass == 0) ? D.ex_rbg : D.ex_rbu;
                float acc[4][8];
#pragma unroll
                for (int p = 0; p < 4; ++p)
#pragma unroll
                    for (int i = 0; i < 8; ++i) acc[p][i] = 0.0f;

#pragma unroll 1
                for (int s0 = 0; s0 < kMaxSbGu; ++s0) {
                    const int kb0 = s0 << 3;
                    if (mixed_q8 != nullptr) {
                        const int st_blk = tid >> 1, st_half = tid & 1;
                        const int st_tk = st_blk >> 3, st_jb = st_blk & 7;
                        const int sb_idx = kb0 + st_jb;
                        if (st_tk < cn && sb_idx < kNbsGu) {
                            const gxi::BlockQ8_1& bk =
                                mixed_q8[(size_t)smTok[st_tk] * kNbsGu + sb_idx];
                            if (st_half == 0) {
                                smU.x.d[st_tk][st_jb]  = bk.d;
                                smU.x.sy[st_tk][st_jb] = bk.sy0 + bk.sy1;
                            }
                            const int* src_q = reinterpret_cast<const int*>(bk.qs) + st_half * 4;
                            smU.x.q[st_tk][st_jb][st_half * 4 + 0] = src_q[0];
                            smU.x.q[st_tk][st_jb][st_half * 4 + 1] = src_q[1];
                            smU.x.q[st_tk][st_jb][st_half * 4 + 2] = src_q[2];
                            smU.x.q[st_tk][st_jb][st_half * 4 + 3] = src_q[3];
                        } else {
                            if (st_half == 0) { smU.x.d[st_tk][st_jb] = 0.0f; smU.x.sy[st_tk][st_jb] = 0.0f; }
                            smU.x.q[st_tk][st_jb][st_half * 4 + 0] = 0;
                            smU.x.q[st_tk][st_jb][st_half * 4 + 1] = 0;
                            smU.x.q[st_tk][st_jb][st_half * 4 + 2] = 0;
                            smU.x.q[st_tk][st_jb][st_half * 4 + 3] = 0;
                        }
                    } else {
#pragma unroll 1
                        for (int blk_i = wid; blk_i < 128; blk_i += 8) {
                            const int st_tk = blk_i >> 3, st_jb = blk_i & 7, sb_idx = kb0 + st_jb;
                            if (st_tk < cn && sb_idx < kNbsGu) {
                                const float xv = mixed[(size_t)smTok[st_tk] * kEmbd + (sb_idx << 5) + lane];
                                float amax = fabsf(xv);
#pragma unroll
                                for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor(amax, o));
                                const float d = amax / 127.0f;
                                const float inv = (d != 0.0f) ? (1.0f / d) : 0.0f;
                                int qv = (int)rintf(xv * inv);
                                qv = qv < -127 ? -127 : (qv > 127 ? 127 : qv);
                                reinterpret_cast<int8_t*>(smU.x.q[st_tk][st_jb])[lane] = (int8_t)qv;
                                int qs = qv;
                                qs += __shfl_down(qs, 8); qs += __shfl_down(qs, 4);
                                qs += __shfl_down(qs, 2); qs += __shfl_down(qs, 1);
                                const float sy0 = (float)qs, sy1 = __shfl(sy0, 16);
                                if (lane == 0) { smU.x.d[st_tk][st_jb] = d; smU.x.sy[st_tk][st_jb] = sy0 + sy1; }
                            } else {
                                reinterpret_cast<int8_t*>(smU.x.q[st_tk][st_jb])[lane] = 0;
                                if (lane == 0) { smU.x.d[st_tk][st_jb] = 0.0f; smU.x.sy[st_tk][st_jb] = 0.0f; }
                            }
                        }
                    }
                    __syncthreads();

                    const int sb = kb0 + wid;
                    if (sb < kNbsGu) {
                        const v4i32 xa = {smU.x.q[l16][wid][0], smU.x.q[l16][wid][1],
                                          smU.x.q[l16][wid][2], smU.x.q[l16][wid][3]};
                        const v4i32 xb = {smU.x.q[l16][wid][4], smU.x.q[l16][wid][5],
                                          smU.x.q[l16][wid][6], smU.x.q[l16][wid][7]};
                        v04_iu8_wmma_64row_step<WT_G>(
                            base_mat + (int64_t)(m0 + l16) * rstride, rstride * 16,
                            sb, wid, hi, xa, xb, smU.x.d, smU.x.sy, acc);
                    }
                    __syncthreads();
                }

#pragma unroll
                for (int p = 0; p < 4; ++p) {
                    const int r0 = m0 + p * 16;
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        const int tk_i = i * 2 + hi;
                        if (tk_i < cn) smU.v[wid][l16][tk_i] = acc[p][i];
                    }
                    __syncthreads();

                    for (int idx = tid; idx < 16 * cn; idx += 256) {
                        const int rr = idx / cn, tk_i = idx - rr * cn;
                        const float res = ((smU.v[0][rr][tk_i] + smU.v[1][rr][tk_i]) +
                                           (smU.v[2][rr][tk_i] + smU.v[3][rr][tk_i])) +
                                          ((smU.v[4][rr][tk_i] + smU.v[5][rr][tk_i]) +
                                           (smU.v[6][rr][tk_i] + smU.v[7][rr][tk_i]));
                        if (pass == 0) {
                            smGu[p * 16 + rr][tk_i] = res;
                        } else {
                            hbuf[((int64_t)smTok[tk_i] * kTopK + smSlot[tk_i]) * kFfn + (r0 + rr)] =
                                v04_silu_f(smGu[p * 16 + rr][tk_i]) * res;
                        }
                    }
                    __syncthreads();
                }
            }
        } else {
            for (int k = 0; k < cn; ++k) {
                const int t = smTok[k], j = smSlot[k];
                const gxi::BlockQ8_1* bq_ptr = mixed_q8 ? (mixed_q8 + (size_t)t * kNbsGu) : smU.bq;
                if (mixed_q8 == nullptr) {
                    for (int b = wid; b < kNbsGu; b += 8) {
                        gxi::ibq_make_warp(mixed + (size_t)t * kEmbd + (b << 5), &smU.bq[b], lane);
                    }
                    __syncthreads();
                }
                for (int rr = wid; rr < kV04BM; rr += 8) {
                    const int r = m0 + rr;
                    const float ag = v04_iu8_row_sdot4<WT_G, kEmbd>(ex + (int64_t)r * D.ex_rbg, bq_ptr, lane);
                    const float au = v04_iu8_row_sdot4<WT_G, kEmbd>(ex + D.ex_gb + (int64_t)r * D.ex_rbu, bq_ptr, lane);
                    if (lane == 0) hbuf[((int64_t)t * kTopK + j) * kFfn + r] = v04_silu_f(ag) * au;
                }
                if (mixed_q8 == nullptr) __syncthreads();
            }
        }
        __syncthreads();
    }
}

template <typename Spec, int WT_D>
__global__ void __launch_bounds__(256, 2)
k_v04_burst_moe_down_iu8_wmma(V04ExDesc D, const float* __restrict__ hbuf,
                              float* __restrict__ down_part,
                              const int* __restrict__ csr_li, const int* __restrict__ csr_off,
                              const int* __restrict__ csr_cnt, const int* __restrict__ csr_tok,
                              const int* __restrict__ csr_slot, const int* __restrict__ csr_nhot,
                              int min_tok) {
    GX_KACQ();
    static constexpr int kEmbd    = Spec::kEmbd;
    static constexpr int kFfn     = Spec::kFfn;
    static constexpr int kTopK    = Spec::kTopK;
    static constexpr int kNbsDn   = kFfn >> 5;
    static constexpr int kMaxSbDn = (kNbsDn + 7) >> 3;

    const int u = (int)blockIdx.y;
    if (u >= *csr_nhot) return;
    const int cnt = csr_cnt[u];
    if (cnt <= 0) return;
    const int li = csr_li[u];
    const uint8_t* ex = v04_ex_base<Spec, WT_D>(D, li);
    if (!ex) return;

    const uint8_t* ex_d = ex + D.ex_gb + D.ex_ub;
    const int off  = csr_off[u];
    const int m0   = (int)blockIdx.x * kV04BM;
    const int tid  = (int)threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int l16  = lane & 15;
    const int hi   = lane >> 4;

    __shared__ union {
        struct {
            int   q[16][8][8];
            float d[16][8];
            float sy[16][8];
        } x;
        float v[8][16][17];
        gxi::BlockQ8_1 bq[24];
    } smU;
    __shared__ int smTok[16];
    __shared__ int smSlot[16];

    for (int c0 = 0; c0 < cnt; c0 += 16) {
        const int cn = (cnt - c0 < 16) ? (cnt - c0) : 16;
        if (tid < cn) {
            smTok[tid]  = csr_tok[off + c0 + tid];
            smSlot[tid] = csr_slot[off + c0 + tid];
        }
        __syncthreads();

        if (cn >= min_tok) {
            float acc[4][8];
#pragma unroll
            for (int p = 0; p < 4; ++p)
#pragma unroll
                for (int i = 0; i < 8; ++i) acc[p][i] = 0.0f;

#pragma unroll 1
            for (int s0 = 0; s0 < kMaxSbDn; ++s0) {
                const int kb0 = s0 << 3;
#pragma unroll 1
                for (int blk_i = wid; blk_i < 128; blk_i += 8) {
                    const int st_tk = blk_i >> 3, st_jb = blk_i & 7, sb_idx = kb0 + st_jb;
                    if (st_tk < cn && sb_idx < kNbsDn) {
                        const int t = smTok[st_tk], j = smSlot[st_tk];
                        const float hv = hbuf[((size_t)t * kTopK + j) * kFfn + (sb_idx << 5) + lane];
                        float amax = fabsf(hv);
#pragma unroll
                        for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor(amax, o));
                        const float dsc = amax / 127.0f;
                        const float inv = (dsc != 0.0f) ? (1.0f / dsc) : 0.0f;
                        int qv = (int)rintf(hv * inv);
                        qv = qv < -127 ? -127 : (qv > 127 ? 127 : qv);
                        reinterpret_cast<int8_t*>(smU.x.q[st_tk][st_jb])[lane] = (int8_t)qv;
                        int qs = qv;
                        qs += __shfl_down(qs, 8); qs += __shfl_down(qs, 4);
                        qs += __shfl_down(qs, 2); qs += __shfl_down(qs, 1);
                        const float sy0 = (float)qs, sy1 = __shfl(sy0, 16);
                        if (lane == 0) { smU.x.d[st_tk][st_jb] = dsc; smU.x.sy[st_tk][st_jb] = sy0 + sy1; }
                    } else {
                        reinterpret_cast<int8_t*>(smU.x.q[st_tk][st_jb])[lane] = 0;
                        if (lane == 0) { smU.x.d[st_tk][st_jb] = 0.0f; smU.x.sy[st_tk][st_jb] = 0.0f; }
                    }
                }
                __syncthreads();

                const int sb = kb0 + wid;
                if (sb < kNbsDn) {
                    const v4i32 xa = {smU.x.q[l16][wid][0], smU.x.q[l16][wid][1],
                                      smU.x.q[l16][wid][2], smU.x.q[l16][wid][3]};
                    const v4i32 xb = {smU.x.q[l16][wid][4], smU.x.q[l16][wid][5],
                                      smU.x.q[l16][wid][6], smU.x.q[l16][wid][7]};
                    v04_iu8_wmma_64row_step<WT_D>(
                        ex_d + (int64_t)(m0 + l16) * D.ex_rbd, D.ex_rbd * 16,
                        sb, wid, hi, xa, xb, smU.x.d, smU.x.sy, acc);
                }
                __syncthreads();
            }

#pragma unroll
            for (int p = 0; p < 4; ++p) {
                const int r0 = m0 + p * 16;
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int tk_i = i * 2 + hi;
                    if (tk_i < cn) smU.v[wid][l16][tk_i] = acc[p][i];
                }
                __syncthreads();

                for (int idx = tid; idx < 16 * cn; idx += 256) {
                    const int rr = idx / cn, tk_i = idx - rr * cn;
                    const float res = ((smU.v[0][rr][tk_i] + smU.v[1][rr][tk_i]) +
                                       (smU.v[2][rr][tk_i] + smU.v[3][rr][tk_i])) +
                                      ((smU.v[4][rr][tk_i] + smU.v[5][rr][tk_i]) +
                                       (smU.v[6][rr][tk_i] + smU.v[7][rr][tk_i]));
                    down_part[((size_t)smTok[tk_i] * kTopK + smSlot[tk_i]) * kEmbd + (r0 + rr)] = res;
                }
                __syncthreads();
            }
        } else {
            for (int k = 0; k < cn; ++k) {
                const int t = smTok[k], j = smSlot[k];
                for (int b = wid; b < kNbsDn; b += 8) {
                    gxi::ibq_make_warp(hbuf + ((size_t)t * kTopK + j) * kFfn + (b << 5), &smU.bq[b], lane);
                }
                __syncthreads();
                for (int rr = wid; rr < kV04BM; rr += 8) {
                    const int r = m0 + rr;
                    const float a = v04_iu8_row_sdot4<WT_D, kFfn>(ex_d + (int64_t)r * D.ex_rbd, smU.bq, lane);
                    if (lane == 0) down_part[((size_t)t * kTopK + j) * kEmbd + r] = a;
                }
                __syncthreads();
            }
        }
        __syncthreads();
    }
}

// ============================================================================
// 11b. v0.5.1 Track R4: Hot/Tail CSR Partition & Ragged-Batch (`T_total > 16`)
//      Plan Kernels (0 spills, <= 8 KiB LDS, `GX_KACQ()`).
//      Partitions active experts `[0 .. *csr_nuniq)` (sorted descending by `csr_cnt`) into:
//        - Hot experts `[0 .. *csr_nhot)` (`csr_cnt[u] >= min_tok`) -> compacted WMMA grid
//        - Sparse tail `[*csr_nhot .. *csr_nuniq)` (`1 <= cnt < min_tok`) -> 2D `s50_fast`/`w6b`
// ============================================================================
__global__ void __launch_bounds__(32, 1)
k_v04_csr_partition_hot_tail(const int* __restrict__ csr_cnt,
                             const int* __restrict__ csr_nuniq,
                             int min_tok,
                             int* __restrict__ csr_nhot) {
    GX_KACQ();
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    const int nuniq = *csr_nuniq;
    const int eff_min = (min_tok < 1) ? 1 : min_tok;
    int lo = 0, hi = nuniq;
    while (lo < hi) {
        const int mid = (lo + hi) >> 1;
        if (csr_cnt[mid] >= eff_min) lo = mid + 1;
        else hi = mid;
    }
    *csr_nhot = lo;
}

template <typename Spec, int kMaxCsrT = 128>
__global__ void __launch_bounds__(256, 4)
k_v04_csr_plan_hot_tail(int T_total,
                        int min_tok,
                        const int* __restrict__ local_e,
                        const int* __restrict__ nl,
                        const int* __restrict__ ex_loc,
                        unsigned int* __restrict__ ex_hits,
                        int* __restrict__ ex_miss,
                        int offload_cold,
                        int* __restrict__ csr_nhot,
                        int* __restrict__ csr_nuniq,
                        int* __restrict__ csr_li,
                        int* __restrict__ csr_off,
                        int* __restrict__ csr_cnt,
                        int* __restrict__ csr_tok,
                        int* __restrict__ csr_slot) {
    GX_KACQ();
    static constexpr int kLE = Spec::kLocExp;
    static constexpr int kTK = Spec::kTopK;
    static_assert(kLE <= 512, "k_v04_csr_plan_hot_tail requires kLocExp <= 512");

    __shared__ int     sh_cnt[kLE];
    __shared__ int     sh_off[kLE];
    __shared__ uint8_t sh_nl[kMaxCsrT];
    __shared__ int16_t sh_le[kMaxCsrT * kTK];
    __shared__ int     sh_bkt[kMaxCsrT + 2];

    const int tid = (int)threadIdx.x;
    const int T   = (T_total > kMaxCsrT) ? kMaxCsrT : ((T_total < 0) ? 0 : T_total);
    const int eff_min = (min_tok < 1) ? 1 : min_tok;

    for (int li = tid; li < kLE; li += 256) sh_cnt[li] = 0;
    if (tid < T) sh_nl[tid] = (uint8_t)nl[tid];
    if (tid <= kMaxCsrT + 1) sh_bkt[tid] = 0;

    const int tot_slots = T * kTK;
    for (int idx = tid; idx < tot_slots; idx += 256) {
        const int t = idx / kTK;
        const int j = idx - t * kTK;
        int li = -1;
        if (j < nl[t]) {
            li = v04_local_expert<Spec>(local_e[idx]);
        }
        sh_le[idx] = (int16_t)li;
    }
    __syncthreads();

    for (int idx = tid; idx < tot_slots; idx += 256) {
        const int li = (int)sh_le[idx];
        if (li >= 0 && li < kLE) {
            if (!(offload_cold && ex_loc && ex_loc[li] < 0)) {
                atomicAdd(&sh_cnt[li], 1);
            }
        }
    }
    __syncthreads();

    if (tid == 0) {
        int nuniq = 0;
        int nhot  = 0;
        for (int li = 0; li < kLE; ++li) {
            const int c = sh_cnt[li];
            if (c > 0) {
                ++sh_bkt[c];
                ++nuniq;
                if (c >= eff_min) ++nhot;
                if (ex_hits) atomicAdd(&ex_hits[li], (unsigned)c);
                if (!offload_cold && ex_miss && ex_loc && ex_loc[li] < 0) atomicAdd(ex_miss, c);
            }
        }
        int ord = 0;
        for (int c = T; c >= 1; --c) {
            const int k = sh_bkt[c];
            sh_bkt[c] = ord;
            ord += k;
        }
        for (int li = 0; li < kLE; ++li) {
            const int c = sh_cnt[li];
            if (c > 0) {
                const int u = sh_bkt[c]++;
                csr_li[u]  = li;
                csr_cnt[u] = c;
            }
        }
        int run = 0;
        for (int u = 0; u < nuniq; ++u) {
            const int li = csr_li[u];
            csr_off[u] = run;
            sh_off[li] = run;
            run += csr_cnt[u];
        }
        *csr_nhot  = nhot;
        if (csr_nuniq != nullptr) *csr_nuniq = nuniq;
    }
    __syncthreads();

    for (int li = tid; li < kLE; li += 256) {
        if (sh_cnt[li] > 0) {
            int pos = sh_off[li];
            for (int t = 0; t < T; ++t) {
                const int n    = (int)sh_nl[t];
                const int base = t * kTK;
                for (int j = 0; j < n; ++j) {
                    if ((int)sh_le[base + j] == li) {
                        csr_tok[pos]  = t;
                        csr_slot[pos] = j;
                        ++pos;
                    }
                }
            }
        }
    }
}

// ----------------------------------------------------------------------------
// 11c. v0.5.1 Track R4: Sparse-Tail `iu8` 2D CSR Kernels (`[*csr_nhot .. *csr_nuniq)`)
//      & Generic Multi-Token `down_part` Fold (`T > 16` `MultiSlotDesc` Serving).
//      - Strictly 0-ULP bit-identical to `k_v04_moe_t1_{gu,down}_iu8_sdot4` and
//        `k_v04_burst_moe_{gu,down}_iu8_wmma` (`v04_iu8_row_sdot4`).
//      - 100% HIP-graph capturable (zero D2H sync), `GX_KACQ()`, 0 spills!
// ----------------------------------------------------------------------------
template <typename Spec, int WT_G>
__global__ void __launch_bounds__(256, 4)
k_v04_csr_tail_gu_iu8_sdot4(V04ExDesc D, const float* __restrict__ mixed,
                            const gxi::BlockQ8_1* __restrict__ mixed_q8,
                            float* __restrict__ hbuf,
                            const int* __restrict__ csr_li, const int* __restrict__ csr_off,
                            const int* __restrict__ csr_cnt, const int* __restrict__ csr_tok,
                            const int* __restrict__ csr_slot, const int* __restrict__ csr_nhot,
                            const int* __restrict__ csr_nuniq) {
    GX_KACQ();
    static constexpr int kEmbd  = Spec::kEmbd;
    static constexpr int kFfn   = Spec::kFfn;
    static constexpr int kTopK  = Spec::kTopK;
    static constexpr int kNbsGu = kEmbd >> 5;

    const int u = *csr_nhot + (int)blockIdx.y;
    if (u >= *csr_nuniq) return;
    const int cnt = csr_cnt[u];
    if (cnt <= 0) return;
    const int li = csr_li[u];
    const uint8_t* ex = v04_ex_base<Spec, WT_G>(D, li);
    if (!ex) return;

    const int wid  = (int)(threadIdx.x >> 5);
    const int lane = (int)(threadIdx.x & 31u);
    const int r    = (int)blockIdx.x * 8 + wid;
    const int off  = csr_off[u];

    __shared__ gxi::BlockQ8_1 smBq[kNbsGu];
#pragma unroll 1
    for (int k = 0; k < cnt; ++k) {
        const int t = csr_tok[off + k];
        const int j = csr_slot[off + k];
        const gxi::BlockQ8_1* bq = mixed_q8 ? (mixed_q8 + (size_t)t * kNbsGu) : smBq;
        if (mixed_q8 == nullptr) {
            for (int b = wid; b < kNbsGu; b += 8) {
                gxi::ibq_make_warp(mixed + (size_t)t * kEmbd + (b << 5), &smBq[b], lane);
            }
            __syncthreads();
        }
        if (r < kFfn) {
            const float ag = v04_iu8_row_sdot4<WT_G, kEmbd>(ex + (int64_t)r * D.ex_rbg, bq, lane);
            const float au = v04_iu8_row_sdot4<WT_G, kEmbd>(ex + D.ex_gb + (int64_t)r * D.ex_rbu, bq, lane);
            if (lane == 0) hbuf[((size_t)t * kTopK + j) * kFfn + r] = v04_silu_f(ag) * au;
        }
        if (mixed_q8 == nullptr) __syncthreads();
    }
}

template <typename Spec, int WT_D>
__global__ void __launch_bounds__(256, 4)
k_v04_csr_tail_down_iu8_sdot4(V04ExDesc D, const float* __restrict__ hbuf,
                              float* __restrict__ down_part,
                              const int* __restrict__ csr_li, const int* __restrict__ csr_off,
                              const int* __restrict__ csr_cnt, const int* __restrict__ csr_tok,
                              const int* __restrict__ csr_slot, const int* __restrict__ csr_nhot,
                              const int* __restrict__ csr_nuniq) {
    GX_KACQ();
    static constexpr int kEmbd  = Spec::kEmbd;
    static constexpr int kFfn   = Spec::kFfn;
    static constexpr int kTopK  = Spec::kTopK;
    static constexpr int kNbsDn = kFfn >> 5;

    const int u = *csr_nhot + (int)blockIdx.y;
    if (u >= *csr_nuniq) return;
    const int cnt = csr_cnt[u];
    if (cnt <= 0) return;
    const int li = csr_li[u];
    const uint8_t* ex = v04_ex_base<Spec, WT_D>(D, li);
    if (!ex) return;

    const uint8_t* ex_d = ex + D.ex_gb + D.ex_ub;
    const int wid  = (int)(threadIdx.x >> 5);
    const int lane = (int)(threadIdx.x & 31u);
    const int r    = (int)blockIdx.x * 8 + wid;
    const int off  = csr_off[u];

    __shared__ gxi::BlockQ8_1 smBq[kNbsDn];
#pragma unroll 1
    for (int k = 0; k < cnt; ++k) {
        const int t = csr_tok[off + k];
        const int j = csr_slot[off + k];
        for (int b = wid; b < kNbsDn; b += 8) {
            gxi::ibq_make_warp(hbuf + ((size_t)t * kTopK + j) * kFfn + (b << 5), &smBq[b], lane);
        }
        __syncthreads();
        if (r < kEmbd) {
            const float a = v04_iu8_row_sdot4<WT_D, kFfn>(ex_d + (int64_t)r * D.ex_rbd, smBq, lane);
            if (lane == 0) down_part[((size_t)t * kTopK + j) * kEmbd + r] = a;
        }
        __syncthreads();
    }
}

template <typename Spec>
__global__ void __launch_bounds__(256, 4)
k_v04_down_fold_gen(const float* __restrict__ down_part,
                    const float* __restrict__ lw,
                    const int* __restrict__ nl,
                    float* __restrict__ routed,
                    int T) {
    GX_KACQ();
    static constexpr int kEmbd = Spec::kEmbd;
    static constexpr int kTopK = Spec::kTopK;
    const int r = (int)blockIdx.x * 256 + (int)threadIdx.x;
    const int t = (int)blockIdx.y;
    if (r >= kEmbd || t >= T) return;
    const int n = nl[t];
    float acc = 0.0f;
    for (int j = 0; j < n; ++j) {
        const float w = lw[(size_t)t * kTopK + j];
        if (w != 0.0f) acc = fmaf(w, down_part[((size_t)t * kTopK + j) * kEmbd + r], acc);
    }
    routed[(size_t)t * kEmbd + r] = acc;
}

// ============================================================================
// 12. Clean Host Launchers (`launch_v04_moe_pers_wmma`, `launch_v04_moe_t1_wmma`,
//     `launch_v04_burst_moe_wmma`, `launch_v04_csr_hot_moe_wmma`,
//     `launch_v04_csr_tail_moe_iu8`, `launch_v04_down_fold_gen`)
// ============================================================================
template <typename Spec, int TB>
static inline bool launch_v04_moe_pers_wmma(
    int gt, int ut, int dt, const V04ExDesc& D,
    const float* mixed, const gxi::BlockQ8_1* mixed_q8,
    float* hbuf, float* down_part,
    const int* uniq_li, const unsigned* umask,
    const int* uslot, const int* ucount, hipStream_t s,
    bool bypass_w3_toggle = false,
    bool force_iu8 = false) {
    if ((!bypass_w3_toggle && !v04_w3_enabled()) || !down_part || !hbuf) return false;
    if constexpr (TB < 1 || TB > 16 || (Spec::kFfn % kV04BM) != 0 || (Spec::kEmbd % kV04BM) != 0) {
        return false;
    } else {
        const bool is_q2soa = (D.ex_gb == 0);
        const int eff_gt = is_q2soa ? kV04WtQ2SoA : gt;
        const int eff_ut = is_q2soa ? kV04WtQ2SoA : ut;
        const int eff_dt = is_q2soa ? kV04WtQ2SoA : dt;
        if (eff_gt != eff_ut) return false;

        const int min_tok = v04_wmma_min_tok();
        const int nb      = v04_moe_pers_blocks();

        // Default `iu8` mode when requested AND both quant types are supported
        if ((force_iu8 || v04_moe_mode() == (int)kV04ModeIu8) &&
            !is_q2soa && v04_wt_iu8_supported(eff_gt) && v04_wt_iu8_supported(eff_dt)) {
#define GX_V04_IU8_PERS(WG, WD)                                                                           \
    k_v04_moe_pers_iu8_wmma<Spec, TB, (int)gx::WG, (int)gx::WD><<<nb, 256, 0, s>>>(                       \
        D, mixed, mixed_q8, hbuf, down_part, uniq_li, umask, uslot, ucount, min_tok);                     \
    return true
            if constexpr ((Spec::kFfn % 256) == 0) {
                if (eff_gt == (int)gx::kT_Q4_K) {
                    if (eff_dt == (int)gx::kT_Q4_K) { GX_V04_IU8_PERS(kT_Q4_K, kT_Q4_K); }
                    if (eff_dt == (int)gx::kT_Q5_K) { GX_V04_IU8_PERS(kT_Q4_K, kT_Q5_K); }
                    if (eff_dt == (int)gx::kT_Q6_K) { GX_V04_IU8_PERS(kT_Q4_K, kT_Q6_K); }
                } else if (eff_gt == (int)gx::kT_Q5_K) {
                    if (eff_dt == (int)gx::kT_Q5_K) { GX_V04_IU8_PERS(kT_Q5_K, kT_Q5_K); }
                    if (eff_dt == (int)gx::kT_Q6_K) { GX_V04_IU8_PERS(kT_Q5_K, kT_Q6_K); }
                } else if (eff_gt == (int)gx::kT_Q6_K) {
                    if (eff_dt == (int)gx::kT_Q6_K) { GX_V04_IU8_PERS(kT_Q6_K, kT_Q6_K); }
                    if (eff_dt == (int)gx::kT_Q8_0) { GX_V04_IU8_PERS(kT_Q6_K, kT_Q8_0); }
                } else if (eff_gt == (int)gx::kT_Q8_0) {
                    if (eff_dt == (int)gx::kT_Q8_0) { GX_V04_IU8_PERS(kT_Q8_0, kT_Q8_0); }
                } else if (eff_gt == (int)gx::kT_IQ4_XS) {
                    if (eff_dt == (int)gx::kT_IQ4_XS) { GX_V04_IU8_PERS(kT_IQ4_XS, kT_IQ4_XS); }
                    if (eff_dt == (int)gx::kT_Q4_K)   { GX_V04_IU8_PERS(kT_IQ4_XS, kT_Q4_K); }
                    if (eff_dt == (int)gx::kT_Q5_K)   { GX_V04_IU8_PERS(kT_IQ4_XS, kT_Q5_K); }
                    if (eff_dt == (int)gx::kT_Q6_K)   { GX_V04_IU8_PERS(kT_IQ4_XS, kT_Q6_K); }
                } else if (eff_gt == (int)gx::kT_IQ4_NL) {
                    if (eff_dt == (int)gx::kT_IQ4_NL) { GX_V04_IU8_PERS(kT_IQ4_NL, kT_IQ4_NL); }
                    if (eff_dt == (int)gx::kT_Q4_K)   { GX_V04_IU8_PERS(kT_IQ4_NL, kT_Q4_K); }
                    if (eff_dt == (int)gx::kT_Q5_K)   { GX_V04_IU8_PERS(kT_IQ4_NL, kT_Q5_K); }
                    if (eff_dt == (int)gx::kT_Q6_K)   { GX_V04_IU8_PERS(kT_IQ4_NL, kT_Q6_K); }
                }
            } else {
                if (eff_gt == (int)gx::kT_Q8_0 && eff_dt == (int)gx::kT_Q8_0) {
                    GX_V04_IU8_PERS(kT_Q8_0, kT_Q8_0);
                } else if (eff_gt == (int)gx::kT_IQ4_XS && eff_dt == (int)gx::kT_IQ4_NL) {
                    GX_V04_IU8_PERS(kT_IQ4_XS, kT_IQ4_NL);
                } else if (eff_gt == (int)gx::kT_IQ4_NL && eff_dt == (int)gx::kT_IQ4_NL) {
                    GX_V04_IU8_PERS(kT_IQ4_NL, kT_IQ4_NL);
                }
            }
#undef GX_V04_IU8_PERS
        }

        if (!v04_wt_f16_supported(eff_gt) || !v04_wt_f16_supported(eff_dt)) return false;

        // Default `f16` persistent 1-launch WMMA covering all real QFN & 35B quant pairs
#define GX_V04_F16_PERS(WG, WD)                                                                           \
    k_v04_moe_pers_wmma<Spec, TB, (WG), (WD)><<<nb, 256, 0, s>>>(                                         \
        D, mixed, hbuf, down_part, uniq_li, umask, uslot, ucount, min_tok);                               \
    return true
        if (eff_gt == kV04WtQ2SoA && eff_dt == kV04WtQ2SoA) { GX_V04_F16_PERS(kV04WtQ2SoA, kV04WtQ2SoA); }
        else if (eff_gt == (int)gx::kT_Q4_K) {
            if (eff_dt == (int)gx::kT_Q4_K)  { GX_V04_F16_PERS((int)gx::kT_Q4_K, (int)gx::kT_Q4_K); }
            if (eff_dt == (int)gx::kT_Q5_K)  { GX_V04_F16_PERS((int)gx::kT_Q4_K, (int)gx::kT_Q5_K); }
            if (eff_dt == (int)gx::kT_Q6_K)  { GX_V04_F16_PERS((int)gx::kT_Q4_K, (int)gx::kT_Q6_K); }
            if (eff_dt == (int)gx::kT_Q5_0)  { GX_V04_F16_PERS((int)gx::kT_Q4_K, (int)gx::kT_Q5_0); }
        } else if (eff_gt == (int)gx::kT_Q5_K) {
            if (eff_dt == (int)gx::kT_Q5_K)  { GX_V04_F16_PERS((int)gx::kT_Q5_K, (int)gx::kT_Q5_K); }
            if (eff_dt == (int)gx::kT_Q6_K)  { GX_V04_F16_PERS((int)gx::kT_Q5_K, (int)gx::kT_Q6_K); }
            if (eff_dt == (int)gx::kT_Q5_0)  { GX_V04_F16_PERS((int)gx::kT_Q5_K, (int)gx::kT_Q5_0); }
        } else if (eff_gt == (int)gx::kT_Q6_K) {
            if (eff_dt == (int)gx::kT_Q6_K)  { GX_V04_F16_PERS((int)gx::kT_Q6_K, (int)gx::kT_Q6_K); }
            if (eff_dt == (int)gx::kT_Q8_0)  { GX_V04_F16_PERS((int)gx::kT_Q6_K, (int)gx::kT_Q8_0); }
            if (eff_dt == (int)gx::kT_Q5_0)  { GX_V04_F16_PERS((int)gx::kT_Q6_K, (int)gx::kT_Q5_0); }
        } else if (eff_gt == (int)gx::kT_Q8_0 && eff_dt == (int)gx::kT_Q8_0) {
            GX_V04_F16_PERS((int)gx::kT_Q8_0, (int)gx::kT_Q8_0);
        } else if (eff_gt == (int)gx::kT_IQ3_S) {
            if (eff_dt == (int)gx::kT_IQ3_S)  { GX_V04_F16_PERS((int)gx::kT_IQ3_S, (int)gx::kT_IQ3_S); }
            if (eff_dt == (int)gx::kT_Q2_0)   { GX_V04_F16_PERS((int)gx::kT_IQ3_S, (int)gx::kT_Q2_0); }
            if (eff_dt == (int)gx::kT_Q5_0)   { GX_V04_F16_PERS((int)gx::kT_IQ3_S, (int)gx::kT_Q5_0); }
            if (eff_dt == (int)gx::kT_IQ4_XS) { GX_V04_F16_PERS((int)gx::kT_IQ3_S, (int)gx::kT_IQ4_XS); }
            if (eff_dt == (int)gx::kT_IQ4_NL) { GX_V04_F16_PERS((int)gx::kT_IQ3_S, (int)gx::kT_IQ4_NL); }
            if (eff_dt == (int)gx::kT_Q4_K)   { GX_V04_F16_PERS((int)gx::kT_IQ3_S, (int)gx::kT_Q4_K); }
            if (eff_dt == (int)gx::kT_Q5_K)   { GX_V04_F16_PERS((int)gx::kT_IQ3_S, (int)gx::kT_Q5_K); }
            if (eff_dt == (int)gx::kT_Q6_K)   { GX_V04_F16_PERS((int)gx::kT_IQ3_S, (int)gx::kT_Q6_K); }
        } else if (eff_gt == (int)gx::kT_IQ2_S) {
            if (eff_dt == (int)gx::kT_IQ2_S)   { GX_V04_F16_PERS((int)gx::kT_IQ2_S, (int)gx::kT_IQ2_S); }
            if (eff_dt == (int)gx::kT_IQ3_S)   { GX_V04_F16_PERS((int)gx::kT_IQ2_S, (int)gx::kT_IQ3_S); }
            if (eff_dt == (int)gx::kT_IQ3_XXS) { GX_V04_F16_PERS((int)gx::kT_IQ2_S, (int)gx::kT_IQ3_XXS); }
            if (eff_dt == (int)gx::kT_Q2_0)    { GX_V04_F16_PERS((int)gx::kT_IQ2_S, (int)gx::kT_Q2_0); }
            if (eff_dt == (int)gx::kT_Q5_0)    { GX_V04_F16_PERS((int)gx::kT_IQ2_S, (int)gx::kT_Q5_0); }
            if (eff_dt == (int)gx::kT_IQ4_XS)  { GX_V04_F16_PERS((int)gx::kT_IQ2_S, (int)gx::kT_IQ4_XS); }
        } else if (eff_gt == (int)gx::kT_IQ3_XXS) {
            if (eff_dt == (int)gx::kT_IQ3_XXS) { GX_V04_F16_PERS((int)gx::kT_IQ3_XXS, (int)gx::kT_IQ3_XXS); }
            if (eff_dt == (int)gx::kT_IQ3_S)   { GX_V04_F16_PERS((int)gx::kT_IQ3_XXS, (int)gx::kT_IQ3_S); }
            if (eff_dt == (int)gx::kT_Q2_0)    { GX_V04_F16_PERS((int)gx::kT_IQ3_XXS, (int)gx::kT_Q2_0); }
            if (eff_dt == (int)gx::kT_Q5_0)    { GX_V04_F16_PERS((int)gx::kT_IQ3_XXS, (int)gx::kT_Q5_0); }
        } else if (eff_gt == (int)gx::kT_IQ4_XS) {
            if (eff_dt == (int)gx::kT_IQ4_XS)  { GX_V04_F16_PERS((int)gx::kT_IQ4_XS, (int)gx::kT_IQ4_XS); }
            if (eff_dt == (int)gx::kT_Q4_K)    { GX_V04_F16_PERS((int)gx::kT_IQ4_XS, (int)gx::kT_Q4_K); }
            if (eff_dt == (int)gx::kT_Q5_K)    { GX_V04_F16_PERS((int)gx::kT_IQ4_XS, (int)gx::kT_Q5_K); }
            if (eff_dt == (int)gx::kT_Q6_K)    { GX_V04_F16_PERS((int)gx::kT_IQ4_XS, (int)gx::kT_Q6_K); }
            if (eff_dt == (int)gx::kT_Q2_0)    { GX_V04_F16_PERS((int)gx::kT_IQ4_XS, (int)gx::kT_Q2_0); }
            if (eff_dt == (int)gx::kT_Q5_0)    { GX_V04_F16_PERS((int)gx::kT_IQ4_XS, (int)gx::kT_Q5_0); }
        } else if (eff_gt == (int)gx::kT_IQ4_NL) {
            if (eff_dt == (int)gx::kT_IQ4_NL)  { GX_V04_F16_PERS((int)gx::kT_IQ4_NL, (int)gx::kT_IQ4_NL); }
            if (eff_dt == (int)gx::kT_Q4_K)    { GX_V04_F16_PERS((int)gx::kT_IQ4_NL, (int)gx::kT_Q4_K); }
            if (eff_dt == (int)gx::kT_Q5_K)    { GX_V04_F16_PERS((int)gx::kT_IQ4_NL, (int)gx::kT_Q5_K); }
            if (eff_dt == (int)gx::kT_Q6_K)    { GX_V04_F16_PERS((int)gx::kT_IQ4_NL, (int)gx::kT_Q6_K); }
        } else if (eff_gt == (int)gx::kT_Q5_0 && eff_dt == (int)gx::kT_Q5_0) {
            GX_V04_F16_PERS((int)gx::kT_Q5_0, (int)gx::kT_Q5_0);
        } else if (eff_gt == (int)gx::kT_Q5_1 && eff_dt == (int)gx::kT_Q5_1) {
            GX_V04_F16_PERS((int)gx::kT_Q5_1, (int)gx::kT_Q5_1);
        } else if (eff_gt == (int)gx::kT_Q4_0 && eff_dt == (int)gx::kT_Q4_0) {
            GX_V04_F16_PERS((int)gx::kT_Q4_0, (int)gx::kT_Q4_0);
        } else if (eff_gt == (int)gx::kT_Q2_0 && eff_dt == (int)gx::kT_Q2_0) {
            GX_V04_F16_PERS((int)gx::kT_Q2_0, (int)gx::kT_Q2_0);
        }
#undef GX_V04_F16_PERS

        // Exact 0-ULP 2-launch fallback for any other heterogeneous (WT_G, WT_D) pair
        const int maxu = (TB * Spec::kTopK < Spec::kLocExp) ? (TB * Spec::kTopK) : Spec::kLocExp;
        const dim3 g_gu((unsigned)(Spec::kFfn / kV04BM), (unsigned)maxu);
        const dim3 g_dn((unsigned)(Spec::kEmbd / kV04BM), (unsigned)maxu);
#define GX_V04_GU2D(WT)                                                                                   \
    case (WT): k_v04_moe_gu_wmma_2d<Spec, TB, (WT)><<<g_gu, 256, 0, s>>>(                                 \
        D, mixed, hbuf, uniq_li, umask, uslot, ucount, min_tok); break
        switch (eff_gt) {
            GX_V04_GU2D(kV04WtQ2SoA);
            GX_V04_GU2D((int)gx::kT_Q4_K);
            GX_V04_GU2D((int)gx::kT_Q5_K);
            GX_V04_GU2D((int)gx::kT_Q6_K);
            GX_V04_GU2D((int)gx::kT_Q8_0);
            GX_V04_GU2D((int)gx::kT_IQ2_S);
            GX_V04_GU2D((int)gx::kT_IQ3_S);
            GX_V04_GU2D((int)gx::kT_IQ3_XXS);
            GX_V04_GU2D((int)gx::kT_IQ4_XS);
            GX_V04_GU2D((int)gx::kT_IQ4_NL);
            GX_V04_GU2D((int)gx::kT_Q5_0);
            GX_V04_GU2D((int)gx::kT_Q5_1);
            GX_V04_GU2D((int)gx::kT_Q4_0);
            GX_V04_GU2D((int)gx::kT_Q2_0);
            default: return false;
        }
#undef GX_V04_GU2D
#define GX_V04_DN2D(WT)                                                                                   \
    case (WT): k_v04_moe_down_wmma_2d<Spec, TB, (WT)><<<g_dn, 256, 0, s>>>(                               \
        D, hbuf, down_part, uniq_li, umask, uslot, ucount, min_tok); break
        switch (eff_dt) {
            GX_V04_DN2D(kV04WtQ2SoA);
            GX_V04_DN2D((int)gx::kT_Q4_K);
            GX_V04_DN2D((int)gx::kT_Q5_K);
            GX_V04_DN2D((int)gx::kT_Q6_K);
            GX_V04_DN2D((int)gx::kT_Q8_0);
            GX_V04_DN2D((int)gx::kT_IQ2_S);
            GX_V04_DN2D((int)gx::kT_IQ3_S);
            GX_V04_DN2D((int)gx::kT_IQ3_XXS);
            GX_V04_DN2D((int)gx::kT_IQ4_XS);
            GX_V04_DN2D((int)gx::kT_IQ4_NL);
            GX_V04_DN2D((int)gx::kT_Q5_0);
            GX_V04_DN2D((int)gx::kT_Q5_1);
            GX_V04_DN2D((int)gx::kT_Q4_0);
            GX_V04_DN2D((int)gx::kT_Q2_0);
            default: return false;
        }
#undef GX_V04_DN2D
        return true;
    }
}

template <typename Spec>
static inline bool launch_v04_moe_t1_wmma(
    int gt, int ut, int dt, const V04ExDesc& D,
    const float* mixed, const gxi::BlockQ8_1* mixed_q8,
    const int* local_e, const float* lw, const int* n_local,
    float* hbuf, float* down_part, float* routed, hipStream_t s,
    bool bypass_w3_toggle = false,
    bool force_iu8 = false) {
    if ((!bypass_w3_toggle && !v04_w3_enabled()) || !hbuf) return false;
    const bool is_q2soa = (D.ex_gb == 0);
    const int eff_gt = is_q2soa ? kV04WtQ2SoA : gt;
    const int eff_ut = is_q2soa ? kV04WtQ2SoA : ut;
    const int eff_dt = is_q2soa ? kV04WtQ2SoA : dt;
    if (eff_gt != eff_ut) return false;

    if ((force_iu8 || v04_moe_mode() == (int)kV04ModeIu8) &&
        !is_q2soa && v04_wt_iu8_supported(eff_gt) && v04_wt_iu8_supported(eff_dt)) {
        const bool k256_dn = ((Spec::kFfn % 256) == 0);
        const bool dn_ok_k = k256_dn || (eff_dt == (int)gx::kT_Q8_0 || eff_dt == (int)gx::kT_IQ4_NL);
        if (dn_ok_k) {
            const dim3 g_gu((unsigned)((Spec::kFfn + 7) / 8), (unsigned)Spec::kTopK);
            const unsigned g_dn = (unsigned)((Spec::kEmbd + 7) / 8);
#define GX_V04_T1_IU8_GU(WT)                                                                              \
    case (int)gx::WT: k_v04_moe_t1_gu_iu8_sdot4<Spec, (int)gx::WT><<<g_gu, 256, 0, s>>>(                  \
        D, mixed, mixed_q8, local_e, n_local, hbuf); break
            switch (eff_gt) {
                GX_V04_T1_IU8_GU(kT_Q4_K);
                GX_V04_T1_IU8_GU(kT_Q5_K);
                GX_V04_T1_IU8_GU(kT_Q6_K);
                GX_V04_T1_IU8_GU(kT_Q8_0);
                GX_V04_T1_IU8_GU(kT_IQ4_XS);
                GX_V04_T1_IU8_GU(kT_IQ4_NL);
                default: return false;
            }
#undef GX_V04_T1_IU8_GU
#define GX_V04_T1_IU8_DN(WT)                                                                              \
    case (int)gx::WT: k_v04_moe_t1_down_iu8_sdot4<Spec, (int)gx::WT><<<g_dn, 256, 0, s>>>(                \
        D, hbuf, local_e, lw, n_local, down_part, routed); break
            if constexpr ((Spec::kFfn % 256) == 0) {
                switch (eff_dt) {
                    GX_V04_T1_IU8_DN(kT_Q4_K);
                    GX_V04_T1_IU8_DN(kT_Q5_K);
                    GX_V04_T1_IU8_DN(kT_Q6_K);
                    GX_V04_T1_IU8_DN(kT_Q8_0);
                    GX_V04_T1_IU8_DN(kT_IQ4_XS);
                    GX_V04_T1_IU8_DN(kT_IQ4_NL);
                    default: return false;
                }
            } else {
                switch (eff_dt) {
                    GX_V04_T1_IU8_DN(kT_Q8_0);
                    GX_V04_T1_IU8_DN(kT_IQ4_NL);
                    default: return false;
                }
            }
#undef GX_V04_T1_IU8_DN
            return true;
        }
    }

    if (!v04_wt_f16_supported(eff_gt) || !v04_wt_f16_supported(eff_dt)) return false;
    const dim3 g_gu((unsigned)(Spec::kFfn / kV04BM), (unsigned)Spec::kTopK);
    const unsigned g_dn = (unsigned)(Spec::kEmbd / 128);
#define GX_V04_T1_F16_GU(WT)                                                                              \
    case (WT): k_v04_moe_t1_f16_wmma<Spec, (WT)><<<g_gu, 256, 0, s>>>(                                    \
        D, mixed, local_e, n_local, hbuf); break
    switch (eff_gt) {
        GX_V04_T1_F16_GU(kV04WtQ2SoA);
        GX_V04_T1_F16_GU((int)gx::kT_Q4_K);
        GX_V04_T1_F16_GU((int)gx::kT_Q5_K);
        GX_V04_T1_F16_GU((int)gx::kT_Q6_K);
        GX_V04_T1_F16_GU((int)gx::kT_Q8_0);
        GX_V04_T1_F16_GU((int)gx::kT_IQ2_S);
        GX_V04_T1_F16_GU((int)gx::kT_IQ3_S);
        GX_V04_T1_F16_GU((int)gx::kT_IQ3_XXS);
        GX_V04_T1_F16_GU((int)gx::kT_IQ4_XS);
        GX_V04_T1_F16_GU((int)gx::kT_IQ4_NL);
        GX_V04_T1_F16_GU((int)gx::kT_Q5_0);
        GX_V04_T1_F16_GU((int)gx::kT_Q5_1);
        GX_V04_T1_F16_GU((int)gx::kT_Q4_0);
        GX_V04_T1_F16_GU((int)gx::kT_Q2_0);
        default: return false;
    }
#undef GX_V04_T1_F16_GU
#define GX_V04_T1_F16_DN(WT)                                                                              \
    case (WT): k_v04_moe_t1_down_f16_wmma<Spec, (WT)><<<g_dn, 256, 0, s>>>(                               \
        D, hbuf, local_e, lw, n_local, down_part, routed); break
    switch (eff_dt) {
        GX_V04_T1_F16_DN(kV04WtQ2SoA);
        GX_V04_T1_F16_DN((int)gx::kT_Q4_K);
        GX_V04_T1_F16_DN((int)gx::kT_Q5_K);
        GX_V04_T1_F16_DN((int)gx::kT_Q6_K);
        GX_V04_T1_F16_DN((int)gx::kT_Q8_0);
        GX_V04_T1_F16_DN((int)gx::kT_IQ2_S);
        GX_V04_T1_F16_DN((int)gx::kT_IQ3_S);
        GX_V04_T1_F16_DN((int)gx::kT_IQ3_XXS);
        GX_V04_T1_F16_DN((int)gx::kT_IQ4_XS);
        GX_V04_T1_F16_DN((int)gx::kT_IQ4_NL);
        GX_V04_T1_F16_DN((int)gx::kT_Q5_0);
        GX_V04_T1_F16_DN((int)gx::kT_Q5_1);
        GX_V04_T1_F16_DN((int)gx::kT_Q4_0);
        GX_V04_T1_F16_DN((int)gx::kT_Q2_0);
        default: return false;
    }
#undef GX_V04_T1_F16_DN
    return true;
}

template <typename Spec>
static inline void launch_v04_csr_partition_hot_tail(
    const int* csr_cnt, const int* csr_nuniq, int min_tok, int* csr_nhot, hipStream_t s) {
    k_v04_csr_partition_hot_tail<<<1, 32, 0, s>>>(csr_cnt, csr_nuniq, min_tok, csr_nhot);
}

template <typename Spec, int kMaxCsrT = 128>
static inline void launch_v04_csr_plan_hot_tail(
    int T_total, int min_tok,
    const int* local_e, const int* nl, const int* ex_loc,
    unsigned int* ex_hits, int* ex_miss, int offload_cold,
    int* csr_nhot, int* csr_nuniq, int* csr_li, int* csr_off,
    int* csr_cnt, int* csr_tok, int* csr_slot, hipStream_t s) {
    k_v04_csr_plan_hot_tail<Spec, kMaxCsrT><<<1, 256, 0, s>>>(
        T_total, min_tok, local_e, nl, ex_loc, ex_hits, ex_miss, offload_cold,
        csr_nhot, csr_nuniq, csr_li, csr_off, csr_cnt, csr_tok, csr_slot);
}

template <typename Spec>
static inline bool launch_v04_burst_moe_wmma_impl(
    int gt, int ut, int dt, const V04ExDesc& D,
    const float* mixed, const gxi::BlockQ8_1* mixed_q8,
    float* hbuf, float* down_part,
    const int* csr_li, const int* csr_off, const int* csr_cnt,
    const int* csr_tok, const int* csr_slot, const int* csr_nhot,
    int min_tok, unsigned grid_y, hipStream_t s,
    bool force_iu8 = false) {
    if (!hbuf || !down_part || grid_y == 0u) return false;
    const bool is_q2soa = (D.ex_gb == 0);
    const int eff_gt = is_q2soa ? kV04WtQ2SoA : gt;
    const int eff_ut = is_q2soa ? kV04WtQ2SoA : ut;
    const int eff_dt = is_q2soa ? kV04WtQ2SoA : dt;
    if (eff_gt != eff_ut) return false;

    const dim3 g_gu((unsigned)(Spec::kFfn / kV04BM), grid_y);
    const dim3 g_dn((unsigned)(Spec::kEmbd / kV04BM), grid_y);

    if ((force_iu8 || v04_moe_mode() == (int)kV04ModeIu8) &&
        !is_q2soa && v04_wt_iu8_supported(eff_gt) && v04_wt_iu8_supported(eff_dt)) {
        const bool k256_dn = ((Spec::kFfn % 256) == 0);
        const bool dn_ok_k = k256_dn || (eff_dt == (int)gx::kT_Q8_0 || eff_dt == (int)gx::kT_IQ4_NL);
        if (dn_ok_k) {
#define GX_V04_B_IU8_GU(WT)                                                                               \
    case (int)gx::WT: k_v04_burst_moe_gu_iu8_wmma<Spec, (int)gx::WT><<<g_gu, 256, 0, s>>>(                \
        D, mixed, mixed_q8, hbuf, csr_li, csr_off, csr_cnt, csr_tok, csr_slot, csr_nhot, min_tok); break
            switch (eff_gt) {
                GX_V04_B_IU8_GU(kT_Q4_K);
                GX_V04_B_IU8_GU(kT_Q5_K);
                GX_V04_B_IU8_GU(kT_Q6_K);
                GX_V04_B_IU8_GU(kT_Q8_0);
                GX_V04_B_IU8_GU(kT_IQ4_XS);
                GX_V04_B_IU8_GU(kT_IQ4_NL);
                default: return false;
            }
#undef GX_V04_B_IU8_GU
#define GX_V04_B_IU8_DN(WT)                                                                               \
    case (int)gx::WT: k_v04_burst_moe_down_iu8_wmma<Spec, (int)gx::WT><<<g_dn, 256, 0, s>>>(              \
        D, hbuf, down_part, csr_li, csr_off, csr_cnt, csr_tok, csr_slot, csr_nhot, min_tok); break
            if constexpr ((Spec::kFfn % 256) == 0) {
                switch (eff_dt) {
                    GX_V04_B_IU8_DN(kT_Q4_K);
                    GX_V04_B_IU8_DN(kT_Q5_K);
                    GX_V04_B_IU8_DN(kT_Q6_K);
                    GX_V04_B_IU8_DN(kT_Q8_0);
                    GX_V04_B_IU8_DN(kT_IQ4_XS);
                    GX_V04_B_IU8_DN(kT_IQ4_NL);
                    default: return false;
                }
            } else {
                switch (eff_dt) {
                    GX_V04_B_IU8_DN(kT_Q8_0);
                    GX_V04_B_IU8_DN(kT_IQ4_NL);
                    default: return false;
                }
            }
#undef GX_V04_B_IU8_DN
            return true;
        }
    }

    if (!v04_wt_f16_supported(eff_gt) || !v04_wt_f16_supported(eff_dt)) return false;
#define GX_V04_B_F16_GU(WT)                                                                               \
    case (WT): k_v04_burst_moe_gu_wmma<Spec, (WT)><<<g_gu, 256, 0, s>>>(                                  \
        D, mixed, hbuf, csr_li, csr_off, csr_cnt, csr_tok, csr_slot, csr_nhot, min_tok); break
    switch (eff_gt) {
        GX_V04_B_F16_GU(kV04WtQ2SoA);
        GX_V04_B_F16_GU((int)gx::kT_Q4_K);
        GX_V04_B_F16_GU((int)gx::kT_Q5_K);
        GX_V04_B_F16_GU((int)gx::kT_Q6_K);
        GX_V04_B_F16_GU((int)gx::kT_Q8_0);
        GX_V04_B_F16_GU((int)gx::kT_IQ2_S);
        GX_V04_B_F16_GU((int)gx::kT_IQ3_S);
        GX_V04_B_F16_GU((int)gx::kT_IQ3_XXS);
        GX_V04_B_F16_GU((int)gx::kT_IQ4_XS);
        GX_V04_B_F16_GU((int)gx::kT_IQ4_NL);
        GX_V04_B_F16_GU((int)gx::kT_Q5_0);
        GX_V04_B_F16_GU((int)gx::kT_Q5_1);
        GX_V04_B_F16_GU((int)gx::kT_Q4_0);
        GX_V04_B_F16_GU((int)gx::kT_Q2_0);
        default: return false;
    }
#undef GX_V04_B_F16_GU
#define GX_V04_B_F16_DN(WT)                                                                               \
    case (WT): k_v04_burst_moe_down_wmma<Spec, (WT)><<<g_dn, 256, 0, s>>>(                                \
        D, hbuf, down_part, csr_li, csr_off, csr_cnt, csr_tok, csr_slot, csr_nhot, min_tok); break
    switch (eff_dt) {
        GX_V04_B_F16_DN(kV04WtQ2SoA);
        GX_V04_B_F16_DN((int)gx::kT_Q4_K);
        GX_V04_B_F16_DN((int)gx::kT_Q5_K);
        GX_V04_B_F16_DN((int)gx::kT_Q6_K);
        GX_V04_B_F16_DN((int)gx::kT_Q8_0);
        GX_V04_B_F16_DN((int)gx::kT_IQ2_S);
        GX_V04_B_F16_DN((int)gx::kT_IQ3_S);
        GX_V04_B_F16_DN((int)gx::kT_IQ3_XXS);
        GX_V04_B_F16_DN((int)gx::kT_IQ4_XS);
        GX_V04_B_F16_DN((int)gx::kT_IQ4_NL);
        GX_V04_B_F16_DN((int)gx::kT_Q5_0);
        GX_V04_B_F16_DN((int)gx::kT_Q5_1);
        GX_V04_B_F16_DN((int)gx::kT_Q4_0);
        GX_V04_B_F16_DN((int)gx::kT_Q2_0);
        default: return false;
    }
#undef GX_V04_B_F16_DN
    return true;
}

template <typename Spec>
static inline bool launch_v04_burst_moe_wmma(
    int gt, int ut, int dt, const V04ExDesc& D,
    const float* mixed, const gxi::BlockQ8_1* mixed_q8,
    float* hbuf, float* down_part,
    const int* csr_li, const int* csr_off, const int* csr_cnt,
    const int* csr_tok, const int* csr_slot, const int* csr_nhot,
    hipStream_t s,
    int T_total = 0,
    bool hot_only = false) {
    if (!v04_w3_enabled()) return false;
    const int min_tok = v04_wmma_min_tok();
    unsigned grid_y = (unsigned)Spec::kLocExp;
    if (T_total > 0) {
        if (hot_only) {
            grid_y = v04_csr_max_hot_grid_y<Spec>(T_total, min_tok);
        } else {
            const int64_t cap = (int64_t)T_total * (int64_t)Spec::kTopK;
            const unsigned lo = (cap < 1) ? 1u : (unsigned)cap;
            grid_y = (lo < (unsigned)Spec::kLocExp) ? lo : (unsigned)Spec::kLocExp;
        }
    }
    return launch_v04_burst_moe_wmma_impl<Spec>(
        gt, ut, dt, D, mixed, mixed_q8, hbuf, down_part,
        csr_li, csr_off, csr_cnt, csr_tok, csr_slot, csr_nhot,
        min_tok, grid_y, s);
}

// v0.5.1 Track R4: Dedicated compacted-Y-grid hot-expert CSR WMMA launcher for v0.5.0
// `MultiSlotDesc` ragged batching (`T_total > 16`).
//   - Dispatches ONLY hot experts `idx in [0 .. *csr_nhot)` (`csr_cnt[idx] >= min_tok`) with
//     `grid.y = v04_csr_max_hot_grid_y<Spec>(T_total, min_tok)` instead of `Spec::kLocExp`.
//   - Sparse tail experts `[*csr_nhot .. *csr_nuniq)` (`1 <= cnt < min_tok`) remain cleanly
//     partitioned for zero-LDS 2D `s50_fast` / `w6b`!
template <typename Spec>
static inline bool launch_v04_csr_hot_moe_wmma(
    int gt, int ut, int dt, const V04ExDesc& D,
    const float* mixed, const gxi::BlockQ8_1* mixed_q8,
    float* hbuf, float* down_part,
    const int* csr_li, const int* csr_off, const int* csr_cnt,
    const int* csr_tok, const int* csr_slot, const int* csr_nhot,
    int T_total, hipStream_t s,
    int min_tok_override = 0,
    bool bypass_w3_toggle = false,
    bool force_iu8 = false) {
    if (!bypass_w3_toggle && !v04_w3_enabled()) return false;
    if (T_total <= 0) return false;
    const int min_tok = (min_tok_override > 0) ? min_tok_override : v04_wmma_min_tok();
    const unsigned max_hot = v04_csr_max_hot_grid_y<Spec>(T_total, min_tok);
    return launch_v04_burst_moe_wmma_impl<Spec>(
        gt, ut, dt, D, mixed, mixed_q8, hbuf, down_part,
        csr_li, csr_off, csr_cnt, csr_tok, csr_slot, csr_nhot,
        min_tok, max_hot, s, force_iu8);
}

template <typename Spec>
static inline bool launch_v04_csr_tail_moe_iu8(
    int gt, int ut, int dt, const V04ExDesc& D,
    const float* mixed, const gxi::BlockQ8_1* mixed_q8,
    float* hbuf, float* down_part,
    const int* csr_li, const int* csr_off, const int* csr_cnt,
    const int* csr_tok, const int* csr_slot,
    const int* csr_nhot, const int* csr_nuniq,
    int T_total, hipStream_t s) {
    if (!hbuf || !down_part || T_total <= 0 || D.ex_gb == 0) return false;
    if (gt != ut || !v04_wt_iu8_supported(gt) || !v04_wt_iu8_supported(dt)) return false;
    const bool k256_dn = ((Spec::kFfn % 256) == 0);
    if (!k256_dn && dt != (int)gx::kT_Q8_0 && dt != (int)gx::kT_IQ4_NL) return false;

    const int64_t cap = (int64_t)T_total * (int64_t)Spec::kTopK;
    const unsigned max_tail = (cap < (int64_t)Spec::kLocExp)
                                  ? (unsigned)((cap < 1) ? 1 : cap)
                                  : (unsigned)Spec::kLocExp;
    const dim3 g_gu((unsigned)((Spec::kFfn + 7) / 8), max_tail);
    const dim3 g_dn((unsigned)((Spec::kEmbd + 7) / 8), max_tail);

#define GX_V04_TAIL_IU8_GU(WT)                                                                            \
    case (int)gx::WT: k_v04_csr_tail_gu_iu8_sdot4<Spec, (int)gx::WT><<<g_gu, 256, 0, s>>>(                \
        D, mixed, mixed_q8, hbuf, csr_li, csr_off, csr_cnt, csr_tok, csr_slot, csr_nhot, csr_nuniq); break
    switch (gt) {
        GX_V04_TAIL_IU8_GU(kT_Q4_K);
        GX_V04_TAIL_IU8_GU(kT_Q5_K);
        GX_V04_TAIL_IU8_GU(kT_Q6_K);
        GX_V04_TAIL_IU8_GU(kT_Q8_0);
        GX_V04_TAIL_IU8_GU(kT_IQ4_XS);
        GX_V04_TAIL_IU8_GU(kT_IQ4_NL);
        default: return false;
    }
#undef GX_V04_TAIL_IU8_GU
#define GX_V04_TAIL_IU8_DN(WT)                                                                            \
    case (int)gx::WT: k_v04_csr_tail_down_iu8_sdot4<Spec, (int)gx::WT><<<g_dn, 256, 0, s>>>(              \
        D, hbuf, down_part, csr_li, csr_off, csr_cnt, csr_tok, csr_slot, csr_nhot, csr_nuniq); break
    if constexpr ((Spec::kFfn % 256) == 0) {
        switch (dt) {
            GX_V04_TAIL_IU8_DN(kT_Q4_K);
            GX_V04_TAIL_IU8_DN(kT_Q5_K);
            GX_V04_TAIL_IU8_DN(kT_Q6_K);
            GX_V04_TAIL_IU8_DN(kT_Q8_0);
            GX_V04_TAIL_IU8_DN(kT_IQ4_XS);
            GX_V04_TAIL_IU8_DN(kT_IQ4_NL);
            default: return false;
        }
    } else {
        switch (dt) {
            GX_V04_TAIL_IU8_DN(kT_Q8_0);
            GX_V04_TAIL_IU8_DN(kT_IQ4_NL);
            default: return false;
        }
    }
#undef GX_V04_TAIL_IU8_DN
    return true;
}

template <typename Spec>
static inline void launch_v04_down_fold_gen(
    const float* down_part, const float* lw, const int* nl,
    float* routed, int T, hipStream_t s) {
    if (T <= 0) return;
    const dim3 g((unsigned)((Spec::kEmbd + 255) / 256), (unsigned)T);
    k_v04_down_fold_gen<Spec><<<g, 256, 0, s>>>(down_part, lw, nl, routed, T);
}

#endif  // __HIPCC__

}  // namespace w3
}  // namespace v04
}  // namespace gx
