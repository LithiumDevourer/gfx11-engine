// src/kernels/decode_v04_wmma_head.hip — gfx11-engine v0.4.0 Stage W1:
// Wave32 16x16x16 iu8 WMMA lm_head + 0-ULP Matching T=1..3 sdot4 Kernel
//
// Clean-room implementation for RDNA3 (gfx1100) using direct LLVM Wave32 WMMA builtins
// (`__builtin_amdgcn_wmma_i32_16x16x16_iu8_w32`, clamp=false).
//
// Design & Guardrails:
//   - 100% parameterized on runtime (M, K, T) / Spec::* — zero hardcoded dimension literals.
//   - Every __global__ kernel starts with GX_KACQ() for OwnDispatch AQL compatibility.
//   - GUARDRAILS §1.8: inline asm `v_dot4_i32_i8` (never `__builtin_amdgcn_sdot4`).
//   - GUARDRAILS §1.13: zero runtime-indexed local register arrays (0 AMDGPUPromoteAlloca, 0 spills).
//   - GUARDRAILS §1.15: 4-byte-aligned 128-bit cached helper `v04_ld32B_a2_c` via
//     `__builtin_amdgcn_alignbit` on 2-byte-aligned Q8_0 (34 B) & Q6_K (210 B) blocks
//     (zero `global_load_ushort` splits, zero UB).
//   - GUARDRAILS §3.5: L1-cached weight loads (no NT hints on T>=2 batched/shared weights).
//   - 0-ULP Bit-Identical Contract across ALL batch sizes:
//       T=1 == T=2..3 (k_v04_head_sdot4_t13, 8 lanes/row, 0 B LDS)
//           == T=4..16 (k_v04_head_wmma CT=1, 8 KiB LDS, 4 WGs/CU)
//           == T=17..32 (k_v04_head_wmma CT=2, 16 KiB LDS, 4 WGs/CU)
//           == T=33..128 (tiled along T in chunks of 32)
//     across Q8_0, Q6_K, Q4_K, Q5_K, and IQ4_XS (v_perm_b32 LUT with strict 3-bit mask).
#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>

#include "common/model_spec.hpp"
#include "common/quant_all.hpp"

#if defined(__HIPCC__)
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include "kernels/gemv_i8soa_sdot4.hip"
#include "kernels/kacq_s50.cuh"
#endif

namespace gx {
namespace v04 {
namespace w1 {

// ============================================================================
// 1. Runtime Toggles (Safe Offline Pre-Cert Default OFF)
// ============================================================================

// Pure evaluators (directly testable without process restart).
inline int eval_v04_wmma_master(const char* env_master) {
    if (!env_master || !env_master[0]) return -1;
    return (std::atoi(env_master) != 0) ? 1 : 0;
}

inline bool eval_v04_w1_enabled(const char* env_master, const char* env_w1) {
    const int master = eval_v04_wmma_master(env_master);
    if (master == 0) return false;
    if (env_w1 && env_w1[0]) return std::atoi(env_w1) != 0;
    return true;  // v0.4.0 certified default ON (GX_V04_WMMA=0 or GX_V04_WMMA_W1=0 reverts 0-ULP)
}

inline int eval_v04_df2_wmma_min_b(const char* env_min_b) {
    if (env_min_b && env_min_b[0]) return std::atoi(env_min_b);
    return 9;  // 35B B=16 uses WMMA; B<=8 keeps dp4a unless overridden
}

// Cached runtime toggles.
static inline int v04_wmma_master() {
    static const int v = eval_v04_wmma_master(std::getenv("GX_V04_WMMA"));
    return v;
}

static inline bool v04_w1_enabled() {
    static const bool on = eval_v04_w1_enabled(
        std::getenv("GX_V04_WMMA"), std::getenv("GX_V04_WMMA_W1"));
    return on;
}

static inline int v04_df2_wmma_min_b() {
    static const int v = eval_v04_df2_wmma_min_b(std::getenv("GX_V04_DF2_MIN_B"));
    return v;
}

static inline bool eval_v04_p2_dedup_from_env(const char* env_mask) {
    if (!env_mask || !env_mask[0]) return true;  // Fold-In 2.1 shfl_xor16 dedup certified default ON
    char* end = nullptr;
    const unsigned long v = std::strtoul(env_mask, &end, 0);
    if (end == env_mask) return true;
    return (v & 1ul) != 0ul;
}

static inline bool v04_w1_dedup_enabled() {
    static const bool on = (v04_wmma_master() != 0) &&
                           eval_v04_p2_dedup_from_env(std::getenv("GX_V04_P2_MASK"));
    return on;
}

// ============================================================================
// 2. Shared Layout Contracts & IQ4_NL v_perm_b32 Constants (Host + Device)
// ============================================================================

// Unified 48-byte, 16-byte-aligned Q8_1 view matching BOTH gxi::BlockQ8_1 and df2_s50::HeadQ8Blk.
struct alignas(16) HeadQ8View {
    float d;
    float sy0;
    float sy1;
    uint32_t pad_;
    int8_t qs[32];
};
static_assert(sizeof(HeadQ8View) == 48, "HeadQ8View must be 48 B");
static_assert(offsetof(HeadQ8View, d) == 0, "HeadQ8View.d offset");
static_assert(offsetof(HeadQ8View, sy0) == 4, "HeadQ8View.sy0 offset");
static_assert(offsetof(HeadQ8View, sy1) == 8, "HeadQ8View.sy1 offset");
static_assert(offsetof(HeadQ8View, qs) == 16, "HeadQ8View.qs offset");

// Exact kvalues_iq4nl[16] = {-127,-104,-83,-65, -49,-35,-22,-10, 1,13,25,38, 53,69,89,113}
// packed as four little-endian uint32_t v_perm_b32 register tables.
static constexpr uint32_t kIq4nlPerm0 = 0xBFAD9881u;
static constexpr uint32_t kIq4nlPerm1 = 0xF6EADDCFu;
static constexpr uint32_t kIq4nlPerm2 = 0x26190D01u;
static constexpr uint32_t kIq4nlPerm3 = 0x71594535u;

// Host-side exact model of RDNA3 v_perm_b32 (selectors 0..7 index bytes 0..3 of lo, 4..7 of hi).
inline uint32_t v04_perm_b32_host(uint32_t hi, uint32_t lo, uint32_t sel) {
    const uint64_t src = (static_cast<uint64_t>(hi) << 32) | static_cast<uint64_t>(lo);
    uint32_t out = 0u;
    for (int b = 0; b < 4; ++b) {
        const uint32_t s = (sel >> (8 * b)) & 0xFFu;
        uint32_t byte_v = 0u;
        if (s < 8u) {
            byte_v = static_cast<uint32_t>((src >> (8u * s)) & 0xFFu);
        } else if (s == 0x0Cu) {
            byte_v = 0x00u;
        } else {
            // RDNA3 sign-extend/special selectors (>=8) must never be reached for IQ4_NL LUT.
            byte_v = 0xFFu;
        }
        out |= (byte_v << (8 * b));
    }
    return out;
}

inline uint32_t v04_iq4nl_lut4_host(uint32_t nibs4) {
    const uint32_t sel = nibs4 & 0x07070707u;
    const uint32_t lo  = v04_perm_b32_host(kIq4nlPerm1, kIq4nlPerm0, sel);
    const uint32_t hi  = v04_perm_b32_host(kIq4nlPerm3, kIq4nlPerm2, sel);
    const uint32_t m   = ((nibs4 & 0x08080808u) >> 3) * 0xFFu;
    return (lo & ~m) | (hi & m);
}

inline bool v04_head_type_supported(uint32_t head_type) {
    return head_type == gx::kT_Q8_0 || head_type == gx::kT_Q6_K ||
           head_type == gx::kT_Q4_K || head_type == gx::kT_Q5_K ||
           head_type == gx::kT_IQ4_XS || head_type == gx::kT_NVFP4;
}

inline bool v04_head_k_valid(uint32_t head_type, int64_t K) {
    if (K <= 0) return false;
    if (head_type == gx::kT_Q8_0) return (K & 31) == 0;
    if (head_type == gx::kT_NVFP4) return (K & 63) == 0;
    return (K & 255) == 0;
}

inline int64_t v04_head_row_bytes(uint32_t head_type, int64_t K) {
    switch (head_type) {
        case gx::kT_Q8_0:   return (K >> 5) * 34;
        case gx::kT_Q6_K:   return (K >> 8) * 210;
        case gx::kT_Q4_K:   return (K >> 8) * 144;
        case gx::kT_Q5_K:   return (K >> 8) * 176;
        case gx::kT_IQ4_XS: return (K >> 8) * 136;
        case gx::kT_NVFP4:  return (K >> 6) * 36;
        default:            return 0;
    }
}

#if defined(__HIPCC__)

static_assert(sizeof(gxi::BlockQ8_1) == sizeof(HeadQ8View), "BlockQ8_1 layout mismatch");
static_assert(offsetof(gxi::BlockQ8_1, d) == offsetof(HeadQ8View, d), "BlockQ8_1.d mismatch");
static_assert(offsetof(gxi::BlockQ8_1, sy0) == offsetof(HeadQ8View, sy0), "BlockQ8_1.sy0 mismatch");
static_assert(offsetof(gxi::BlockQ8_1, sy1) == offsetof(HeadQ8View, sy1), "BlockQ8_1.sy1 mismatch");
static_assert(offsetof(gxi::BlockQ8_1, qs) == offsetof(HeadQ8View, qs), "BlockQ8_1.qs mismatch");

// ============================================================================
// 3. RDNA3 Device Primitives (Aligned-4 128b Loads, Inline sdot4/v_perm, LDS Barrier)
// ============================================================================

using v04_i32x4     = int __attribute__((ext_vector_type(4)));
using v04_i32x8     = int __attribute__((ext_vector_type(8)));
using v04_u32x4_a16 = uint32_t __attribute__((ext_vector_type(4), aligned(16), may_alias));
using v04_u32x4_a4  = uint32_t __attribute__((ext_vector_type(4), aligned(4), may_alias));
using v04_u32x2_a4  = uint32_t __attribute__((ext_vector_type(2), aligned(4), may_alias));
using v04_u32_a4    = uint32_t __attribute__((aligned(4), may_alias));
using v04_u16_a2    = uint16_t __attribute__((aligned(2), may_alias));

__device__ __forceinline__ int v04_shfl_xor16(int v) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX11__)
    return __builtin_amdgcn_permlanex16(0, v, 0x76543210u, 0xfedcba98u, false, false);
#else
    return __shfl_xor(v, 16, 32);
#endif
}

__device__ __forceinline__ uint16_t v04_ld_u16_c(const void* p) {
    return *reinterpret_cast<const v04_u16_a2*>(p);
}

__device__ __forceinline__ float v04_h2f(uint16_t h) {
    return __half2float(*reinterpret_cast<const __half*>(&h));
}

// 4-byte-aligned 128-bit non-temporal load (emits single global_load_b128 glc slc, GUARDRAILS §1.14/§1.15).
__device__ __forceinline__ uint4 v04_ld_nt_u4_a4(const void* p) {
    const v04_u32x4_a4 v = __builtin_nontemporal_load(reinterpret_cast<const v04_u32x4_a4*>(p));
    return make_uint4(v[0], v[1], v[2], v[3]);
}

// Zero-Extra-LDS Coalesced 128B-NT -> V-LDS staging tile for native GGUF Q4_K (WT == kT_Q4_K == 12):
//   - `sh_qs[16][9]`  : 2,304 B (stride 36 words -> 0 bank conflicts on both ds_store_b128 & ds_load_b128)
//   - `sh_hdr[16][5]` :   320 B (stride  5 words -> 0 bank conflicts on 16-row uint32 header reads)
// Total = 2,624 B (16B-aligned); 2 ping-pong superblocks = 5,248 B <= 8,192 B (idle V[8][16][16])!
struct alignas(16) V04HeadQ4kStageLds {
    uint4    sh_qs[16][9];
    uint32_t sh_hdr[16][5];
};
static_assert(sizeof(V04HeadQ4kStageLds) == 2624u && (sizeof(V04HeadQ4kStageLds) % 16u) == 0u,
              "V04HeadQ4kStageLds 16B-aligned size invariant");

// Branchless zero-UB 4-byte-aligned 128-bit L1-cached loader for 2-byte-aligned 32B blocks.
// Emits 2x global_load_b128 (+1x b32 if mis!=0) + v_alignbit_b32; NEVER global_load_ushort (GUARDRAILS §1.15).
__device__ __forceinline__ void v04_ld32B_a2_c(const uint8_t* p, uint32_t out[8]) {
    const uint32_t mis = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(p) & 2u);
    const uint8_t* q = p - mis;
    const v04_u32x4_a4 a = *reinterpret_cast<const v04_u32x4_a4*>(q + 0);
    const v04_u32x4_a4 b = *reinterpret_cast<const v04_u32x4_a4*>(q + 16);
    const uint32_t c = mis ? *reinterpret_cast<const v04_u32_a4*>(q + 32) : 0u;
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

// Branchless zero-UB 4-byte-aligned 128-bit L1-cached loader for 2-byte-aligned 16B blocks.
__device__ __forceinline__ void v04_ld16B_a2_c(const uint8_t* p, uint32_t out[4]) {
    const uint32_t mis = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(p) & 2u);
    const uint8_t* q = p - mis;
    const v04_u32x4_a4 a = *reinterpret_cast<const v04_u32x4_a4*>(q + 0);
    const uint32_t c = mis ? *reinterpret_cast<const v04_u32_a4*>(q + 16) : 0u;
    const uint32_t sh = mis << 3;
    out[0] = __builtin_amdgcn_alignbit(a[1], a[0], sh);
    out[1] = __builtin_amdgcn_alignbit(a[2], a[1], sh);
    out[2] = __builtin_amdgcn_alignbit(a[3], a[2], sh);
    out[3] = __builtin_amdgcn_alignbit(c,    a[3], sh);
}

__device__ __forceinline__ void v04_ld32B_a4_c(const uint8_t* p, uint32_t out[8]) {
    const v04_u32x4_a4 a = *reinterpret_cast<const v04_u32x4_a4*>(p + 0);
    const v04_u32x4_a4 b = *reinterpret_cast<const v04_u32x4_a4*>(p + 16);
    out[0] = a[0]; out[1] = a[1]; out[2] = a[2]; out[3] = a[3];
    out[4] = b[0]; out[5] = b[1]; out[6] = b[2]; out[7] = b[3];
}

__device__ __forceinline__ void v04_ld16B_a4_c(const uint8_t* p, uint32_t out[4]) {
    const v04_u32x4_a4 a = *reinterpret_cast<const v04_u32x4_a4*>(p + 0);
    out[0] = a[0]; out[1] = a[1]; out[2] = a[2]; out[3] = a[3];
}

// Inline asm v_dot4_i32_i8 (GUARDRAILS §1.8: never call __builtin_amdgcn_sdot4).
__device__ __forceinline__ int32_t v04_sdot4_i8(uint32_t a, uint32_t b, int32_t c) {
    int32_t r;
    asm volatile("v_dot4_i32_i8 %0, %1, %2, %3" : "=v"(r) : "v"(a), "v"(b), "v"(c));
    return r;
}

__device__ __forceinline__ uint32_t v04_perm_b32(uint32_t hi, uint32_t lo, uint32_t sel) {
    uint32_t out;
    asm volatile("v_perm_b32 %0, %1, %2, %3" : "=v"(out) : "v"(hi), "v"(lo), "v"(sel));
    return out;
}

// Exact 16-entry IQ4_NL LUT via v_perm_b32 with strict 3-bit selector mask & * 0xFFu blend.
__device__ __forceinline__ uint32_t v04_iq4nl_lut4(uint32_t nibs4) {
    const uint32_t sel = nibs4 & 0x07070707u;
    const uint32_t lo  = v04_perm_b32(kIq4nlPerm1, kIq4nlPerm0, sel);
    const uint32_t hi  = v04_perm_b32(kIq4nlPerm3, kIq4nlPerm2, sel);
    const uint32_t m   = ((nibs4 & 0x08080808u) >> 3) * 0xFFu;
    return (lo & ~m) | (hi & m);
}

// Exact 16-entry NVFP4 2*E2M1 -> int8 LUT via v_perm_b32 (GUARDRAILS §3.6: 3-bit mask + * 0xFFu).
__device__ __forceinline__ uint32_t v04_nvfp4_e2m1x2_lut4(uint32_t nibs4) {
    const uint32_t sel = nibs4 & 0x07070707u;
    const uint32_t pos = v04_perm_b32(0x0C080604u, 0x03020100u, sel);
    const uint32_t neg = v04_perm_b32(0xF4F8FAFCu, 0xFDFEFF00u, sel);
    const uint32_t m   = ((nibs4 & 0x08080808u) >> 3) * 0xFFu;
    return (pos & ~m) | (neg & m);
}

__device__ __forceinline__ float v04_ue4m3_to_f32(uint32_t e) {
    const uint32_t u    = e & 0x7Fu;
    const uint32_t exp  = u >> 3;
    const uint32_t mant = u & 0x07u;
    if (exp == 0u) return static_cast<float>(mant) * (1.0f / 512.0f);
    return __uint_as_float(((exp + 120u) << 23) | (mant << 20));
}

__device__ __forceinline__ float v04_apply_logit_softcap(float v, float out_mult, float softcap) {
    if (out_mult != 1.0f) v *= out_mult;
    if (softcap > 0.0f) {
        const float x  = v / softcap;
        const float ax = fabsf(x);
        const float sgn = (x >= 0.0f) ? 1.0f : -1.0f;
        if (ax >= 10.0f) {
            v = softcap * sgn;
        } else {
            const float e = __expf(-2.0f * ax);
            v = softcap * sgn * ((1.0f - e) / (1.0f + e));
        }
    }
    return v;
}

// WGP-safe LDS-only barrier on gfx11 (avoids waiting on unrelated vmcnt).
__device__ __forceinline__ void v04_lds_barrier() {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX11__)
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
    __builtin_amdgcn_s_waitcnt(0x7 | (0x3f << 10));  // lgkmcnt(0) only
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
#else
    __syncthreads();
#endif
}

// ============================================================================
// 4. Single-Source Weight Sub-Block Decoder (Q8_0, Q6_K, Q4_K, Q5_K, IQ4_XS)
//    Shared verbatim by k_v04_head_wmma (T>=4) AND k_v04_head_sdot4_t13 (T=1..3).
// ============================================================================

struct HeadBlkDecoded {
    uint32_t a[4];  // 16 signed int8 weights for k = 0..15
    uint32_t b[4];  // 16 signed int8 weights for k = 16..31
    float fa;       // scale for k = 0..15 (and 16..31 except Q6_K)
    float fb;       // scale for k = 16..31 (distinct for Q6_K only)
    float fm;       // min scale for Q4_K / Q5_K (0 otherwise)
};

template <int WT>
__device__ __forceinline__ void v04_load_head_blk(const uint8_t* __restrict__ wr,
                                                  int64_t sb, HeadBlkDecoded& out) {
    if constexpr (WT == static_cast<int>(gx::kT_Q8_0)) {
        const uint8_t* blk = wr + sb * 34;
        uint32_t w[8];
        v04_ld32B_a2_c(blk + 2, w);
        out.a[0] = w[0]; out.a[1] = w[1]; out.a[2] = w[2]; out.a[3] = w[3];
        out.b[0] = w[4]; out.b[1] = w[5]; out.b[2] = w[6]; out.b[3] = w[7];
        out.fa = v04_h2f(v04_ld_u16_c(blk));
        out.fb = out.fa;
        out.fm = 0.0f;
    } else if constexpr (WT == static_cast<int>(gx::kT_Q6_K)) {
        const uint8_t* blk = wr + (sb >> 3) * 210;
        const int ib = static_cast<int>(sb & 7);
        const int n = ib >> 2;
        const int qtr = ib & 3;
        const int qsh = 2 * qtr;
        const int lsh = (qtr < 2) ? 0 : 4;
        const uint8_t* ql = blk + n * 64 + ((qtr & 1) ? 32 : 0);
        const uint8_t* qh = blk + 128 + n * 32;
        uint32_t qlw[8], qhw[8];
        v04_ld32B_a2_c(ql, qlw);
        v04_ld32B_a2_c(qh, qhw);
        // Unpack 6-bit unsigned [0..63] and sign-center to signed int8 [-32..31] branchlessly.
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint32_t q0 = ((qlw[i] >> lsh) & 0x0F0F0F0Fu) |
                                (((qhw[i] >> qsh) & 0x03030303u) << 4);
            const uint32_t q1 = ((qlw[i + 4] >> lsh) & 0x0F0F0F0Fu) |
                                (((qhw[i + 4] >> qsh) & 0x03030303u) << 4);
            out.a[i] = (((q0 | 0x80808080u) - 0x20202020u) ^ 0x80808080u);
            out.b[i] = (((q1 | 0x80808080u) - 0x20202020u) ^ 0x80808080u);
        }
        const uint16_t sc16 = v04_ld_u16_c(blk + 192 + n * 8 + 2 * qtr);
        const float d = v04_h2f(v04_ld_u16_c(blk + 208));
        out.fa = d * static_cast<float>(static_cast<int8_t>(sc16 & 0xFFu));
        out.fb = d * static_cast<float>(static_cast<int8_t>(sc16 >> 8));
        out.fm = 0.0f;
    } else if constexpr (WT == static_cast<int>(gx::kT_Q4_K)) {
        const uint8_t* blk = wr + (sb >> 3) * 144;
        const int ib = static_cast<int>(sb & 7);
        const uint8_t* q = blk + 16 + (ib >> 1) * 32;
        uint32_t qw[8];
        v04_ld32B_a4_c(q, qw);
        const int sh = (ib & 1) ? 4 : 0;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            out.a[i] = (qw[i] >> sh) & 0x0F0F0F0Fu;
            out.b[i] = (qw[i + 4] >> sh) & 0x0F0F0F0Fu;
        }
        const float d = v04_h2f(v04_ld_u16_c(blk + 0));
        const float dmin = v04_h2f(v04_ld_u16_c(blk + 2));
        uint8_t sc = 0, m = 0;
        gx::get_scale_min_k4(ib, blk + 4, &sc, &m);
        out.fa = d * static_cast<float>(sc);
        out.fb = out.fa;
        out.fm = dmin * static_cast<float>(m);
    } else if constexpr (WT == static_cast<int>(gx::kT_Q5_K)) {
        const uint8_t* blk = wr + (sb >> 3) * 176;
        const int ib = static_cast<int>(sb & 7);
        const uint8_t* ql = blk + 48 + (ib >> 1) * 32;
        uint32_t qlw[8], qhw[8];
        v04_ld32B_a4_c(ql, qlw);
        v04_ld32B_a4_c(blk + 16, qhw);
        const int sh = (ib & 1) ? 4 : 0;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            out.a[i] = ((qlw[i] >> sh) & 0x0F0F0F0Fu) |
                       (((qhw[i] >> ib) & 0x01010101u) << 4);
            out.b[i] = ((qlw[i + 4] >> sh) & 0x0F0F0F0Fu) |
                       (((qhw[i + 4] >> ib) & 0x01010101u) << 4);
        }
        const float d = v04_h2f(v04_ld_u16_c(blk + 0));
        const float dmin = v04_h2f(v04_ld_u16_c(blk + 2));
        uint8_t sc = 0, m = 0;
        gx::get_scale_min_k4(ib, blk + 4, &sc, &m);
        out.fa = d * static_cast<float>(sc);
        out.fb = out.fa;
        out.fm = dmin * static_cast<float>(m);
    } else if constexpr (WT == static_cast<int>(gx::kT_IQ4_XS)) {
        const uint8_t* blk = wr + (sb >> 3) * 136;
        const int ib = static_cast<int>(sb & 7);
        uint32_t qv[4];
        v04_ld16B_a4_c(blk + 8 + ib * 16, qv);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            out.a[i] = v04_iq4nl_lut4(qv[i] & 0x0F0F0F0Fu);
            out.b[i] = v04_iq4nl_lut4((qv[i] >> 4) & 0x0F0F0F0Fu);
        }
        const float d = v04_h2f(v04_ld_u16_c(blk + 0));
        const uint32_t scales_h = static_cast<uint32_t>(v04_ld_u16_c(blk + 2));
        const uint32_t scales_l = *reinterpret_cast<const v04_u32_a4*>(blk + 4);
        const int ls = static_cast<int>((scales_l >> (4 * ib)) & 0xFu) |
                       static_cast<int>(((scales_h >> (2 * ib)) & 3u) << 4);
        out.fa = d * static_cast<float>(ls - 32);
        out.fb = out.fa;
        out.fm = 0.0f;
    } else if constexpr (WT == static_cast<int>(gx::kT_NVFP4)) {
        // GGML_TYPE_NVFP4 = 40: 64 elems / 36 B = d[4] + qs[32] (4 sub-blocks of 16, split-half nibbles).
        const uint8_t* blk = wr + (sb >> 1) * 36;
        const int sub0 = (sb & 1) ? 2 : 0;
        const uint8_t* q0p = blk + 4 + sub0 * 8;
        const uint8_t* q1p = q0p + 8;
        const uint32_t q00 = *reinterpret_cast<const v04_u32_a4*>(q0p + 0);
        const uint32_t q01 = *reinterpret_cast<const v04_u32_a4*>(q0p + 4);
        const uint32_t q10 = *reinterpret_cast<const v04_u32_a4*>(q1p + 0);
        const uint32_t q11 = *reinterpret_cast<const v04_u32_a4*>(q1p + 4);
        out.a[0] = v04_nvfp4_e2m1x2_lut4(q00 & 0x0F0F0F0Fu);
        out.a[1] = v04_nvfp4_e2m1x2_lut4(q01 & 0x0F0F0F0Fu);
        out.a[2] = v04_nvfp4_e2m1x2_lut4((q00 >> 4) & 0x0F0F0F0Fu);
        out.a[3] = v04_nvfp4_e2m1x2_lut4((q01 >> 4) & 0x0F0F0F0Fu);
        out.b[0] = v04_nvfp4_e2m1x2_lut4(q10 & 0x0F0F0F0Fu);
        out.b[1] = v04_nvfp4_e2m1x2_lut4(q11 & 0x0F0F0F0Fu);
        out.b[2] = v04_nvfp4_e2m1x2_lut4((q10 >> 4) & 0x0F0F0F0Fu);
        out.b[3] = v04_nvfp4_e2m1x2_lut4((q11 >> 4) & 0x0F0F0F0Fu);
        out.fa = 0.5f * v04_ue4m3_to_f32(blk[sub0 + 0]);
        out.fb = 0.5f * v04_ue4m3_to_f32(blk[sub0 + 1]);
        out.fm = 0.0f;
    }
}

// Fold-In 2.1 (`GX_V04_P2_MASK & 1`): Half-wave `shfl_xor16` A-fragment load & unpack dedup
// for Q4_K, Q5_K, and IQ4_XS (2x fewer global weight loads, 2x fewer unpacks/v_perm_b32,
// 2x fewer scale loads on hi==0 only). Produces 0-ULP bit-identical `HeadBlkDecoded` to
// `v04_load_head_blk<WT>` across all 32 lanes (wa/wb) and lanes 0..15 (fa/fm).
// Strictly aligned(4) loads (§1.15) and 3-bit v_perm_b32 mask + * 0xFFu (§3.17).
template <int WT>
__device__ __forceinline__ void v04_load_head_blk_dedup(const uint8_t* __restrict__ wr,
                                                        int64_t sb, int hi,
                                                        HeadBlkDecoded& out) {
    if constexpr (WT == static_cast<int>(gx::kT_Q4_K)) {
        const uint8_t* blk = wr + (sb >> 3) * 144;
        const int ib = static_cast<int>(sb & 7);
        const uint8_t* q = blk + 16 + (ib >> 1) * 32 + hi * 16;
        uint32_t qw[4];
        v04_ld16B_a4_c(q, qw);
        const int sh = (ib & 1) ? 4 : 0;
        uint32_t mine[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            mine[i] = (qw[i] >> sh) & 0x0F0F0F0Fu;
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint32_t oth = static_cast<uint32_t>(v04_shfl_xor16(static_cast<int>(mine[i])));
            out.a[i] = (hi == 0) ? mine[i] : oth;
            out.b[i] = (hi == 0) ? oth : mine[i];
        }
        out.fa = 0.0f;
        out.fm = 0.0f;
        if (hi == 0) {
            const float d = v04_h2f(v04_ld_u16_c(blk + 0));
            const float dmin = v04_h2f(v04_ld_u16_c(blk + 2));
            uint8_t sc = 0, m = 0;
            gx::get_scale_min_k4(ib, blk + 4, &sc, &m);
            out.fa = d * static_cast<float>(sc);
            out.fm = dmin * static_cast<float>(m);
        }
        out.fb = out.fa;
    } else if constexpr (WT == static_cast<int>(gx::kT_Q5_K)) {
        const uint8_t* blk = wr + (sb >> 3) * 176;
        const int ib = static_cast<int>(sb & 7);
        const uint8_t* ql = blk + 48 + (ib >> 1) * 32 + hi * 16;
        const uint8_t* qh = blk + 16 + hi * 16;
        uint32_t qlw[4], qhw[4];
        v04_ld16B_a4_c(ql, qlw);
        v04_ld16B_a4_c(qh, qhw);
        const int sh = (ib & 1) ? 4 : 0;
        uint32_t mine[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            mine[i] = ((qlw[i] >> sh) & 0x0F0F0F0Fu) |
                      (((qhw[i] >> ib) & 0x01010101u) << 4);
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint32_t oth = static_cast<uint32_t>(v04_shfl_xor16(static_cast<int>(mine[i])));
            out.a[i] = (hi == 0) ? mine[i] : oth;
            out.b[i] = (hi == 0) ? oth : mine[i];
        }
        out.fa = 0.0f;
        out.fm = 0.0f;
        if (hi == 0) {
            const float d = v04_h2f(v04_ld_u16_c(blk + 0));
            const float dmin = v04_h2f(v04_ld_u16_c(blk + 2));
            uint8_t sc = 0, m = 0;
            gx::get_scale_min_k4(ib, blk + 4, &sc, &m);
            out.fa = d * static_cast<float>(sc);
            out.fm = dmin * static_cast<float>(m);
        }
        out.fb = out.fa;
    } else if constexpr (WT == static_cast<int>(gx::kT_IQ4_XS)) {
        const uint8_t* blk = wr + (sb >> 3) * 136;
        const int ib = static_cast<int>(sb & 7);
        const v04_u32x2_a4 qhalf = *reinterpret_cast<const v04_u32x2_a4*>(
            blk + 8 + ib * 16 + hi * 8);
        const uint32_t o0 = static_cast<uint32_t>(v04_shfl_xor16(static_cast<int>(qhalf[0])));
        const uint32_t o1 = static_cast<uint32_t>(v04_shfl_xor16(static_cast<int>(qhalf[1])));
        uint32_t qv[4];
        qv[0] = (hi == 0) ? qhalf[0] : o0;
        qv[1] = (hi == 0) ? qhalf[1] : o1;
        qv[2] = (hi == 0) ? o0 : qhalf[0];
        qv[3] = (hi == 0) ? o1 : qhalf[1];
        const int nsh = hi * 4;
        uint32_t mine[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            mine[i] = v04_iq4nl_lut4((qv[i] >> nsh) & 0x0F0F0F0Fu);
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint32_t oth = static_cast<uint32_t>(v04_shfl_xor16(static_cast<int>(mine[i])));
            out.a[i] = (hi == 0) ? mine[i] : oth;
            out.b[i] = (hi == 0) ? oth : mine[i];
        }
        out.fa = 0.0f;
        if (hi == 0) {
            const float d = v04_h2f(v04_ld_u16_c(blk + 0));
            const uint32_t scales_h = static_cast<uint32_t>(v04_ld_u16_c(blk + 2));
            const uint32_t scales_l = *reinterpret_cast<const v04_u32_a4*>(blk + 4);
            const int ls = static_cast<int>((scales_l >> (4 * ib)) & 0xFu) |
                           static_cast<int>(((scales_h >> (2 * ib)) & 3u) << 4);
            out.fa = d * static_cast<float>(ls - 32);
        }
        out.fb = out.fa;
        out.fm = 0.0f;
    } else {
        v04_load_head_blk<WT>(wr, sb, out);
    }
}

// ============================================================================
// 5. Quantizer Kernel: mixed_t[T, K] -> BlockQ8_1[T, K/32]
// ============================================================================

__global__ void __launch_bounds__(32, 8)
k_v04_quant_q8_1_b(const float* __restrict__ x, gxi::BlockQ8_1* __restrict__ bq, int64_t K) {
    GX_KACQ();
    const int64_t b = static_cast<int64_t>(blockIdx.x);
    const int t = static_cast<int>(blockIdx.y);
    const int lane = static_cast<int>(threadIdx.x & 31u);
    const int64_t nb = K >> 5;
    if (b < nb) {
        gxi::ibq_make_warp(x + static_cast<int64_t>(t) * K + (b << 5),
                           bq + static_cast<int64_t>(t) * nb + b, lane);
    }
}

// ============================================================================
// 6. 8-Wave iu8 WMMA lm_head Kernel (T = 4..128)
//    - 256 threads (8 waves, jb = 0..7): 16 output rows x NC = 16 * CT tokens.
//    - CT = 1 (T = 4..16):  8 KiB LDS -> 4 WGs/CU.
//    - CT = 2 (T = 17..32): 16 KiB LDS -> 4 WGs/CU (tiled along T for T = 33..128).
//    - Final reduction: exact binary tree ((V0+V1)+(V2+V3)) + ((V4+V5)+(V6+V7)).
// ============================================================================

template <int WT, int CT, typename BlkT = gxi::BlockQ8_1, bool DEDUP = false>
__global__ void __launch_bounds__(256, (CT == 1) ? 4 : 2)
k_v04_head_wmma(const uint8_t* __restrict__ W, const BlkT* __restrict__ bq_t,
                const int32_t* __restrict__ local_ids,
                float* __restrict__ logits_t, int64_t M_out, int64_t K, int nc,
                float out_mult = 1.0f, float softcap = 0.0f) {
    GX_KACQ();
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX11__)
    static_assert(CT == 1 || CT == 2, "k_v04_head_wmma supports CT in {1, 2}");
    constexpr int NC = 16 * CT;
    constexpr bool kHasMin = (WT == static_cast<int>(gx::kT_Q4_K) ||
                              WT == static_cast<int>(gx::kT_Q5_K));
    constexpr bool kSplit16 = (WT == static_cast<int>(gx::kT_Q6_K) ||
                               WT == static_cast<int>(gx::kT_NVFP4));

    alignas(16) __shared__ float V[8][16][NC];

    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int jb = tid >> 5;       // 0..7: sub-block lane index within 8-block group
    const int r16 = lane & 15;     // 0..15: row in A / token col in B
    const int hi = lane >> 4;      // 0..1: interleaved output row half (2*i + hi)

    const int64_t sidx0 = static_cast<int64_t>(blockIdx.x) * 16;
    if (sidx0 >= M_out) return;
    const int64_t sidx = (sidx0 + r16 < M_out) ? (sidx0 + r16) : (M_out - 1);
    const int64_t row = local_ids ? static_cast<int64_t>(local_ids[sidx]) : sidx;
    const int64_t nb = K >> 5;

    int64_t row_bytes = 0;
    if constexpr (WT == static_cast<int>(gx::kT_Q8_0))        row_bytes = nb * 34;
    else if constexpr (WT == static_cast<int>(gx::kT_Q6_K))   row_bytes = (K >> 8) * 210;
    else if constexpr (WT == static_cast<int>(gx::kT_Q4_K))   row_bytes = (K >> 8) * 144;
    else if constexpr (WT == static_cast<int>(gx::kT_Q5_K))   row_bytes = (K >> 8) * 176;
    else if constexpr (WT == static_cast<int>(gx::kT_IQ4_XS)) row_bytes = (K >> 8) * 136;
    else if constexpr (WT == static_cast<int>(gx::kT_NVFP4))  row_bytes = (K >> 6) * 36;
    const uint8_t* __restrict__ wr = W + static_cast<size_t>(row) * static_cast<size_t>(row_bytes);

    float acc[CT][8];
#pragma unroll
    for (int t = 0; t < CT; ++t) {
#pragma unroll
        for (int i = 0; i < 8; ++i) acc[t][i] = 0.0f;
    }

    const v04_i32x8 z = v04_i32x8{0, 0, 0, 0, 0, 0, 0, 0};

    if constexpr (WT == static_cast<int>(gx::kT_Q4_K) && DEDUP) {
        // v0.6.0-rc2: Zero-Extra-LDS Coalesced 128B-NT -> V-LDS Software-Pipelined Ping-Pong for Q4_K lm_head!
        //   - Eliminates 8x strided 16B cache-line amplification across 16 rows -> 100%-coalesced 128B-NT qs loads!
        //   - Reuses 2 x 2,624 = 5,248 B inside idle V[8][16][NC] (>= 8,192 B, 0 B extra LDS!).
        //   - Overlaps sb+1 global loads (ONLY 4 live VGPRs!) with st[cur] WMMA compute; 0 spills, 0-ULP exact!
        static_assert(2u * sizeof(V04HeadQ4kStageLds) <= sizeof(float) * 8u * 16u * static_cast<size_t>(NC),
                      "2x V04HeadQ4kStageLds must fit inside idle V");
        (void)wr;
        const int64_t nsb = K >> 8;
        if (nsb > 0) {
            V04HeadQ4kStageLds* const st = reinterpret_cast<V04HeadQ4kStageLds*>(&V[0][0][0]);
            const int ld_r = tid >> 3;    // 0..15 when tid < 128
            const int ld_q = tid & 7;     // 0..7 (8 x 16 B = 128 B contiguous qs per superblock!)
            const int64_t ld_sidx = sidx0 + static_cast<int64_t>(ld_r);
            const bool ld_ok = (tid < 128) && (ld_sidx < M_out);
            const int64_t ld_row = ld_ok
                ? (local_ids ? static_cast<int64_t>(local_ids[ld_sidx]) : ld_sidx)
                : 0;
            const uint8_t* const ld_wr = W + static_cast<size_t>(ld_row) * static_cast<size_t>(row_bytes);

            const int m_r = tid - 128;    // 0..15 when 128 <= tid < 144
            const int64_t m_sidx = sidx0 + static_cast<int64_t>(m_r);
            const bool m_ok = (tid >= 128 && tid < 144) && (m_sidx < M_out);
            const int64_t m_row = m_ok
                ? (local_ids ? static_cast<int64_t>(local_ids[m_sidx]) : m_sidx)
                : 0;
            const uint8_t* const m_wr = W + static_cast<size_t>(m_row) * static_cast<size_t>(row_bytes);

            const int q_slot = ((jb >> 1) << 1) + hi;  // 0..7: hi==0 reads a-half, hi==1 reads b-half!
            const int nsh    = (jb & 1) ? 4 : 0;

            auto run_head_sb = [&](const V04HeadQ4kStageLds& sbuf, int64_t b_base) {
                const int64_t b = b_base + static_cast<int64_t>(jb);
                const uint4 qv = sbuf.sh_qs[r16][q_slot];
                const uint32_t m0 = (qv.x >> nsh) & 0x0F0F0F0Fu;
                const uint32_t m1 = (qv.y >> nsh) & 0x0F0F0F0Fu;
                const uint32_t m2 = (qv.z >> nsh) & 0x0F0F0F0Fu;
                const uint32_t m3 = (qv.w >> nsh) & 0x0F0F0F0Fu;
                const uint32_t o0 = static_cast<uint32_t>(v04_shfl_xor16(static_cast<int>(m0)));
                const uint32_t o1 = static_cast<uint32_t>(v04_shfl_xor16(static_cast<int>(m1)));
                const uint32_t o2 = static_cast<uint32_t>(v04_shfl_xor16(static_cast<int>(m2)));
                const uint32_t o3 = static_cast<uint32_t>(v04_shfl_xor16(static_cast<int>(m3)));
                const v04_i32x4 wa_frag = (hi == 0)
                    ? v04_i32x4{static_cast<int>(m0), static_cast<int>(m1), static_cast<int>(m2), static_cast<int>(m3)}
                    : v04_i32x4{static_cast<int>(o0), static_cast<int>(o1), static_cast<int>(o2), static_cast<int>(o3)};
                const v04_i32x4 wb_frag = (hi == 0)
                    ? v04_i32x4{static_cast<int>(o0), static_cast<int>(o1), static_cast<int>(o2), static_cast<int>(o3)}
                    : v04_i32x4{static_cast<int>(m0), static_cast<int>(m1), static_cast<int>(m2), static_cast<int>(m3)};

                float fa_my = 0.0f, fm_my = 0.0f;
                if (hi == 0) {
                    const uint32_t h0 = sbuf.sh_hdr[r16][0];
                    const uint32_t s0 = sbuf.sh_hdr[r16][1];
                    const uint32_t s1 = sbuf.sh_hdr[r16][2];
                    const uint32_t s2 = sbuf.sh_hdr[r16][3];
                    const float d    = v04_h2f(static_cast<uint16_t>(h0 & 0xFFFFu));
                    const float dmin = v04_h2f(static_cast<uint16_t>(h0 >> 16));
                    uint32_t sc = 0u, mn = 0u;
                    if (jb < 4) {
                        const int sh8 = jb << 3;
                        sc = (s0 >> sh8) & 63u;
                        mn = (s1 >> sh8) & 63u;
                    } else {
                        const int sh8 = (jb - 4) << 3;
                        sc = ((s2 >> sh8) & 0xFu) | (((s0 >> (sh8 + 6)) & 3u) << 4);
                        mn = ((s2 >> (sh8 + 4)) & 0xFu) | (((s1 >> (sh8 + 6)) & 3u) << 4);
                    }
                    fa_my = d * static_cast<float>(sc);
                    fm_my = dmin * static_cast<float>(mn);
                }

                float f1[8], fm[8];
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int rsrc = 2 * i + hi;
                    f1[i] = __shfl(fa_my, rsrc, 32);
                    fm[i] = __shfl(fm_my, rsrc, 32);
                }

#pragma unroll
                for (int t = 0; t < CT; ++t) {
                    const int c = t * 16 + r16;
                    v04_i32x4 xa_frag = v04_i32x4{0, 0, 0, 0};
                    v04_i32x4 xb_frag = v04_i32x4{0, 0, 0, 0};
                    float d8 = 0.0f;
                    float m_sum = 0.0f;
                    if (c < nc) {
                        const BlkT& bk = bq_t[static_cast<size_t>(c) * static_cast<size_t>(nb) + static_cast<size_t>(b)];
                        const v04_u32x4_a16 q0 = *reinterpret_cast<const v04_u32x4_a16*>(bk.qs + 0);
                        const v04_u32x4_a16 q1 = *reinterpret_cast<const v04_u32x4_a16*>(bk.qs + 16);
                        xa_frag = v04_i32x4{
                            static_cast<int>(q0[0]), static_cast<int>(q0[1]),
                            static_cast<int>(q0[2]), static_cast<int>(q0[3])};
                        xb_frag = v04_i32x4{
                            static_cast<int>(q1[0]), static_cast<int>(q1[1]),
                            static_cast<int>(q1[2]), static_cast<int>(q1[3])};
                        d8 = bk.d;
                        m_sum = bk.sy0 + bk.sy1;
                    }
                    const v04_i32x8 D0 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(
                        true, wa_frag, true, xa_frag, z, false);
                    const v04_i32x8 D = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(
                        true, wb_frag, true, xb_frag, D0, false);
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        acc[t][i] = fmaf(d8, fmaf(f1[i], static_cast<float>(D[i]),
                                                  -(fm[i] * m_sum)), acc[t][i]);
                    }
                }
            };

            // Prologue: load superblock 0 into st[0]
            if (tid < 128) {
                st[0].sh_qs[ld_r][ld_q] = ld_ok
                    ? v04_ld_nt_u4_a4(ld_wr + 16u + static_cast<size_t>(ld_q) * 16u)
                    : make_uint4(0u, 0u, 0u, 0u);
            } else if (tid < 144) {
                if (m_ok) {
                    const v04_u32x4_a4 hv = *reinterpret_cast<const v04_u32x4_a4*>(m_wr);
                    st[0].sh_hdr[m_r][0] = hv[0];
                    st[0].sh_hdr[m_r][1] = hv[1];
                    st[0].sh_hdr[m_r][2] = hv[2];
                    st[0].sh_hdr[m_r][3] = hv[3];
                } else {
                    st[0].sh_hdr[m_r][0] = 0u;
                    st[0].sh_hdr[m_r][1] = 0u;
                    st[0].sh_hdr[m_r][2] = 0u;
                    st[0].sh_hdr[m_r][3] = 0u;
                }
            }
            v04_lds_barrier();

            // Software-pipelined ping-pong loop: overlap sb+1 global loads with st[cur] WMMA!
#pragma unroll 1
            for (int64_t sb = 0; sb < nsb; ++sb) {
                const int cur = static_cast<int>(sb & 1);
                const int nxt = cur ^ 1;
                const bool has_next = (sb + 1 < nsb);

                uint4 pf_w = make_uint4(0u, 0u, 0u, 0u);
                if (has_next) {
                    const size_t sb_off = static_cast<size_t>(sb + 1) * 144u;
                    if (ld_ok) {
                        pf_w = v04_ld_nt_u4_a4(ld_wr + sb_off + 16u + static_cast<size_t>(ld_q) * 16u);
                    } else if (m_ok) {
                        const v04_u32x4_a4 hv = *reinterpret_cast<const v04_u32x4_a4*>(m_wr + sb_off);
                        pf_w = make_uint4(hv[0], hv[1], hv[2], hv[3]);
                    }
                }
#if defined(__HIP_DEVICE_COMPILE__)
                __builtin_amdgcn_sched_barrier(0);
#endif
                run_head_sb(st[cur], sb * 8);
#if defined(__HIP_DEVICE_COMPILE__)
                __builtin_amdgcn_sched_barrier(0);
#endif
                if (has_next) {
                    if (tid < 128) {
                        st[nxt].sh_qs[ld_r][ld_q] = pf_w;
                    } else if (tid < 144) {
                        st[nxt].sh_hdr[m_r][0] = pf_w.x;
                        st[nxt].sh_hdr[m_r][1] = pf_w.y;
                        st[nxt].sh_hdr[m_r][2] = pf_w.z;
                        st[nxt].sh_hdr[m_r][3] = pf_w.w;
                    }
                    v04_lds_barrier();
                }
            }
            v04_lds_barrier();  // ensure all waves finish reading st[cur] before writing V[jb][...]!
        }
    } else {
#pragma unroll 1
        for (int64_t b = jb; b < nb; b += 8) {
            HeadBlkDecoded wb;
            if constexpr (DEDUP && (WT == static_cast<int>(gx::kT_Q4_K) ||
                                    WT == static_cast<int>(gx::kT_Q5_K) ||
                                    WT == static_cast<int>(gx::kT_IQ4_XS))) {
                v04_load_head_blk_dedup<WT>(wr, b, hi, wb);
            } else {
                v04_load_head_blk<WT>(wr, b, wb);
            }
            const v04_i32x4 wa_frag = v04_i32x4{
                static_cast<int>(wb.a[0]), static_cast<int>(wb.a[1]),
                static_cast<int>(wb.a[2]), static_cast<int>(wb.a[3])};
            const v04_i32x4 wb_frag = v04_i32x4{
                static_cast<int>(wb.b[0]), static_cast<int>(wb.b[1]),
                static_cast<int>(wb.b[2]), static_cast<int>(wb.b[3])};

            float f1[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) f1[i] = __shfl(wb.fa, 2 * i + hi, 32);

            float f2[8];
            if constexpr (kSplit16) {
#pragma unroll
                for (int i = 0; i < 8; ++i) f2[i] = __shfl(wb.fb, 2 * i + hi, 32);
            }

            float fm[8];
            if constexpr (kHasMin) {
#pragma unroll
                for (int i = 0; i < 8; ++i) fm[i] = __shfl(wb.fm, 2 * i + hi, 32);
            }

#pragma unroll
            for (int t = 0; t < CT; ++t) {
                const int c = t * 16 + r16;
                v04_i32x4 xa_frag = v04_i32x4{0, 0, 0, 0};
                v04_i32x4 xb_frag = v04_i32x4{0, 0, 0, 0};
                float d8 = 0.0f;
                float m_sum = 0.0f;
                if (c < nc) {
                    const BlkT& bk = bq_t[static_cast<size_t>(c) * static_cast<size_t>(nb) + static_cast<size_t>(b)];
                    const v04_u32x4_a16 q0 = *reinterpret_cast<const v04_u32x4_a16*>(bk.qs + 0);
                    const v04_u32x4_a16 q1 = *reinterpret_cast<const v04_u32x4_a16*>(bk.qs + 16);
                    xa_frag = v04_i32x4{
                        static_cast<int>(q0[0]), static_cast<int>(q0[1]),
                        static_cast<int>(q0[2]), static_cast<int>(q0[3])};
                    xb_frag = v04_i32x4{
                        static_cast<int>(q1[0]), static_cast<int>(q1[1]),
                        static_cast<int>(q1[2]), static_cast<int>(q1[3])};
                    d8 = bk.d;
                    if constexpr (kHasMin) m_sum = bk.sy0 + bk.sy1;
                }
                if constexpr (kSplit16) {
                    const v04_i32x8 D1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(
                        true, wa_frag, true, xa_frag, z, false);
                    const v04_i32x8 D2 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(
                        true, wb_frag, true, xb_frag, z, false);
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        acc[t][i] = fmaf(d8, fmaf(f2[i], static_cast<float>(D2[i]),
                                                  f1[i] * static_cast<float>(D1[i])), acc[t][i]);
                    }
                } else {
                    const v04_i32x8 D0 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(
                        true, wa_frag, true, xa_frag, z, false);
                    const v04_i32x8 D = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(
                        true, wb_frag, true, xb_frag, D0, false);
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        if constexpr (kHasMin) {
                            acc[t][i] = fmaf(d8, fmaf(f1[i], static_cast<float>(D[i]),
                                                      -(fm[i] * m_sum)), acc[t][i]);
                        } else {
                            acc[t][i] = fmaf(d8 * f1[i], static_cast<float>(D[i]), acc[t][i]);
                        }
                    }
                }
            }
        }
    }

#pragma unroll
    for (int t = 0; t < CT; ++t) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            V[jb][2 * i + hi][t * 16 + r16] = acc[t][i];
        }
    }
    v04_lds_barrier();

    for (int e = tid; e < 16 * NC; e += 256) {
        const int mr = e / NC;
        const int c = e - mr * NC;
        if (c >= nc || sidx0 + mr >= M_out) continue;
        const float sum = ((V[0][mr][c] + V[1][mr][c]) + (V[2][mr][c] + V[3][mr][c])) +
                          ((V[4][mr][c] + V[5][mr][c]) + (V[6][mr][c] + V[7][mr][c]));
        logits_t[static_cast<size_t>(c) * static_cast<size_t>(M_out) +
                 static_cast<size_t>(sidx0 + mr)] = v04_apply_logit_softcap(sum, out_mult, softcap);
    }
#else
    (void)W; (void)bq_t; (void)local_ids; (void)logits_t; (void)M_out; (void)K; (void)nc;
    (void)out_mult; (void)softcap;
#endif
}

// ============================================================================
// 7. Canonical 0-ULP Matching T = 1..3 sdot4 Kernel (0 B LDS!)
//    - 8 lanes per row (jb = lane & 7, 4 rows/wave = 32 rows/block at 256 threads).
//    - Exact same b = jb, jb+8, ... chain and shfl_xor(1)->shfl_xor(2)->shfl_xor(4)
//      binary tree -> 0-ULP BIT-IDENTICAL to k_v04_head_wmma (T=4..128)!
// ============================================================================

template <int WT, int TB, typename BlkT = gxi::BlockQ8_1>
__global__ void __launch_bounds__(256, 4)
k_v04_head_sdot4_t13(const uint8_t* __restrict__ W, const BlkT* __restrict__ bq_t,
                     const int32_t* __restrict__ local_ids,
                     float* __restrict__ logits_t, int64_t M_out, int64_t K,
                     float out_mult = 1.0f, float softcap = 0.0f) {
    GX_KACQ();
    static_assert(TB >= 1 && TB <= 3, "k_v04_head_sdot4_t13 supports TB in {1, 2, 3}");
    constexpr bool kHasMin = (WT == static_cast<int>(gx::kT_Q4_K) ||
                              WT == static_cast<int>(gx::kT_Q5_K));
    constexpr bool kSplit16 = (WT == static_cast<int>(gx::kT_Q6_K) ||
                               WT == static_cast<int>(gx::kT_NVFP4));

    const int tid = static_cast<int>(threadIdx.x);
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int jb = lane & 7;       // 0..7: exact match to WMMA wave jb!
    const int sub = lane >> 3;     // 0..3: 4 rows per wave -> 32 rows/block!

    const int64_t sidx = static_cast<int64_t>(blockIdx.x) * 32 +
                         static_cast<int64_t>(wid) * 4 + static_cast<int64_t>(sub);
    if (sidx >= M_out) return;
    const int64_t row = local_ids ? static_cast<int64_t>(local_ids[sidx]) : sidx;
    const int64_t nb = K >> 5;

    int64_t row_bytes = 0;
    if constexpr (WT == static_cast<int>(gx::kT_Q8_0))        row_bytes = nb * 34;
    else if constexpr (WT == static_cast<int>(gx::kT_Q6_K))   row_bytes = (K >> 8) * 210;
    else if constexpr (WT == static_cast<int>(gx::kT_Q4_K))   row_bytes = (K >> 8) * 144;
    else if constexpr (WT == static_cast<int>(gx::kT_Q5_K))   row_bytes = (K >> 8) * 176;
    else if constexpr (WT == static_cast<int>(gx::kT_IQ4_XS)) row_bytes = (K >> 8) * 136;
    else if constexpr (WT == static_cast<int>(gx::kT_NVFP4))  row_bytes = (K >> 6) * 36;
    const uint8_t* __restrict__ wr = W + static_cast<size_t>(row) * static_cast<size_t>(row_bytes);

    float acc[TB];
#pragma unroll
    for (int t = 0; t < TB; ++t) acc[t] = 0.0f;

#pragma unroll 1
    for (int64_t b = jb; b < nb; b += 8) {
        HeadBlkDecoded wb;
        v04_load_head_blk<WT>(wr, b, wb);
#pragma unroll
        for (int t = 0; t < TB; ++t) {
            const BlkT& bk = bq_t[static_cast<size_t>(t) * static_cast<size_t>(nb) + static_cast<size_t>(b)];
            const v04_u32x4_a16 q0 = *reinterpret_cast<const v04_u32x4_a16*>(bk.qs + 0);
            const v04_u32x4_a16 q1 = *reinterpret_cast<const v04_u32x4_a16*>(bk.qs + 16);
            int32_t d1 = v04_sdot4_i8(wb.a[0], q0[0], 0);
            d1 = v04_sdot4_i8(wb.a[1], q0[1], d1);
            d1 = v04_sdot4_i8(wb.a[2], q0[2], d1);
            d1 = v04_sdot4_i8(wb.a[3], q0[3], d1);
            if constexpr (kSplit16) {
                int32_t d2 = v04_sdot4_i8(wb.b[0], q1[0], 0);
                d2 = v04_sdot4_i8(wb.b[1], q1[1], d2);
                d2 = v04_sdot4_i8(wb.b[2], q1[2], d2);
                d2 = v04_sdot4_i8(wb.b[3], q1[3], d2);
                acc[t] = fmaf(bk.d, fmaf(wb.fb, static_cast<float>(d2),
                                         wb.fa * static_cast<float>(d1)), acc[t]);
            } else {
                d1 = v04_sdot4_i8(wb.b[0], q1[0], d1);
                d1 = v04_sdot4_i8(wb.b[1], q1[1], d1);
                d1 = v04_sdot4_i8(wb.b[2], q1[2], d1);
                d1 = v04_sdot4_i8(wb.b[3], q1[3], d1);
                if constexpr (kHasMin) {
                    const float m_sum = bk.sy0 + bk.sy1;
                    acc[t] = fmaf(bk.d, fmaf(wb.fa, static_cast<float>(d1),
                                             -(wb.fm * m_sum)), acc[t]);
                } else {
                    acc[t] = fmaf(bk.d * wb.fa, static_cast<float>(d1), acc[t]);
                }
            }
        }
    }

    // Exact binary-tree reduction matching ((V0+V1)+(V2+V3)) + ((V4+V5)+(V6+V7)) at jb==0.
#pragma unroll
    for (int t = 0; t < TB; ++t) {
        float v = acc[t];
        v += __shfl_xor(v, 1, 32);
        v += __shfl_xor(v, 2, 32);
        v += __shfl_xor(v, 4, 32);
        if (jb == 0) {
            logits_t[static_cast<size_t>(t) * static_cast<size_t>(M_out) +
                     static_cast<size_t>(sidx)] = v04_apply_logit_softcap(v, out_mult, softcap);
        }
    }
}

// ============================================================================
// 8. Clean Host Launchers (Target lm_head & DFlash-2 Split Draft lm_head)
// ============================================================================

template <int WT, typename BlkT>
static inline void dispatch_v04_head_wt(const uint8_t* W, const BlkT* bq_t,
                                        const int32_t* local_ids, float* logits_t,
                                        int64_t M_out, int64_t K, int T, hipStream_t s,
                                        float out_mult = 1.0f, float softcap = 0.0f) {
    const int64_t nb = K >> 5;
    const unsigned grd_w = static_cast<unsigned>((M_out + 15) / 16);
    const unsigned grd_s = static_cast<unsigned>((M_out + 31) / 32);
    for (int c0 = 0; c0 < T; c0 += 32) {
        const int nc = ((T - c0) < 32) ? (T - c0) : 32;
        const BlkT* bqc = bq_t + static_cast<size_t>(c0) * static_cast<size_t>(nb);
        float* yc = logits_t + static_cast<size_t>(c0) * static_cast<size_t>(M_out);
        if (nc == 1) {
            k_v04_head_sdot4_t13<WT, 1, BlkT><<<grd_s, 256, 0, s>>>(W, bqc, local_ids, yc, M_out, K, out_mult, softcap);
        } else if (nc == 2) {
            k_v04_head_sdot4_t13<WT, 2, BlkT><<<grd_s, 256, 0, s>>>(W, bqc, local_ids, yc, M_out, K, out_mult, softcap);
        } else if (nc == 3) {
            k_v04_head_sdot4_t13<WT, 3, BlkT><<<grd_s, 256, 0, s>>>(W, bqc, local_ids, yc, M_out, K, out_mult, softcap);
        } else if (nc <= 16) {
            if constexpr (WT == static_cast<int>(gx::kT_Q4_K) ||
                          WT == static_cast<int>(gx::kT_Q5_K) ||
                          WT == static_cast<int>(gx::kT_IQ4_XS)) {
                if (v04_w1_dedup_enabled()) {
                    k_v04_head_wmma<WT, 1, BlkT, true><<<grd_w, 256, 0, s>>>(W, bqc, local_ids, yc, M_out, K, nc, out_mult, softcap);
                    continue;
                }
            }
            k_v04_head_wmma<WT, 1, BlkT, false><<<grd_w, 256, 0, s>>>(W, bqc, local_ids, yc, M_out, K, nc, out_mult, softcap);
        } else {
            if constexpr (WT == static_cast<int>(gx::kT_Q4_K) ||
                          WT == static_cast<int>(gx::kT_Q5_K) ||
                          WT == static_cast<int>(gx::kT_IQ4_XS)) {
                if (v04_w1_dedup_enabled()) {
                    k_v04_head_wmma<WT, 2, BlkT, true><<<grd_w, 256, 0, s>>>(W, bqc, local_ids, yc, M_out, K, nc, out_mult, softcap);
                    continue;
                }
            }
            k_v04_head_wmma<WT, 2, BlkT, false><<<grd_w, 256, 0, s>>>(W, bqc, local_ids, yc, M_out, K, nc, out_mult, softcap);
        }
    }
}

template <typename BlkT>
static inline bool dispatch_v04_head_q8_unchecked(uint32_t head_type, const void* W,
                                                  const BlkT* bq_t, const int32_t* local_ids,
                                                  float* logits_t, int64_t M_out, int64_t K,
                                                  int T, hipStream_t s,
                                                  float out_mult = 1.0f, float softcap = 0.0f) {
    static_assert(sizeof(BlkT) == 48, "BlkT must be 48-byte Q8_1 block");
    if (!W || !bq_t || !logits_t || M_out <= 0 || T < 1 || T > 128) return false;
    if (!v04_head_type_supported(head_type) || !v04_head_k_valid(head_type, K)) return false;
    const uint8_t* Wb = static_cast<const uint8_t*>(W);
    switch (head_type) {
        case gx::kT_Q8_0:
            dispatch_v04_head_wt<static_cast<int>(gx::kT_Q8_0), BlkT>(Wb, bq_t, local_ids, logits_t, M_out, K, T, s, out_mult, softcap);
            return true;
        case gx::kT_Q6_K:
            dispatch_v04_head_wt<static_cast<int>(gx::kT_Q6_K), BlkT>(Wb, bq_t, local_ids, logits_t, M_out, K, T, s, out_mult, softcap);
            return true;
        case gx::kT_Q4_K:
            dispatch_v04_head_wt<static_cast<int>(gx::kT_Q4_K), BlkT>(Wb, bq_t, local_ids, logits_t, M_out, K, T, s, out_mult, softcap);
            return true;
        case gx::kT_Q5_K:
            dispatch_v04_head_wt<static_cast<int>(gx::kT_Q5_K), BlkT>(Wb, bq_t, local_ids, logits_t, M_out, K, T, s, out_mult, softcap);
            return true;
        case gx::kT_IQ4_XS:
            dispatch_v04_head_wt<static_cast<int>(gx::kT_IQ4_XS), BlkT>(Wb, bq_t, local_ids, logits_t, M_out, K, T, s, out_mult, softcap);
            return true;
        case gx::kT_NVFP4:
            dispatch_v04_head_wt<static_cast<int>(gx::kT_NVFP4), BlkT>(Wb, bq_t, local_ids, logits_t, M_out, K, T, s, out_mult, softcap);
            return true;
        default:
            return false;
    }
}

// Target lm_head launcher: quantizes mixed_t[T, K] -> q8_scratch[T, K/32] then dispatches
// 0-ULP matching sdot4 (T=1..3) or 8-wave iu8 WMMA (T=4..128). Returns false cleanly if
// disabled, unsupported type, or invalid geometry.
static inline bool launch_v04_head_wmma(uint32_t head_type, const void* W,
                                        const float* mixed_t, gxi::BlockQ8_1* q8_scratch,
                                        float* logits_t, int64_t M, int64_t K, int T,
                                        hipStream_t s,
                                        float out_mult = 1.0f, float softcap = 0.0f) {
    if (!v04_w1_enabled()) return false;
    if (!W || !mixed_t || !q8_scratch || !logits_t || M <= 0 || T < 1 || T > 128) return false;
    if (!v04_head_type_supported(head_type) || !v04_head_k_valid(head_type, K)) return false;
    k_v04_quant_q8_1_b<<<dim3(static_cast<unsigned>(K >> 5), static_cast<unsigned>(T)), 32, 0, s>>>(
        mixed_t, q8_scratch, K);
    return dispatch_v04_head_q8_unchecked<gxi::BlockQ8_1>(
        head_type, W, q8_scratch, nullptr, logits_t, M, K, T, s, out_mult, softcap);
}

// ModelSpec-parameterized convenience wrapper (zero hardcoded dimension literals).
template <typename Spec>
static inline bool launch_v04_head_wmma_spec(uint32_t head_type, const void* W,
                                             const float* mixed_t, gxi::BlockQ8_1* q8_scratch,
                                             float* logits_t, int T, hipStream_t s,
                                             float out_mult = 1.0f, float softcap = 0.0f) {
    return launch_v04_head_wmma(
        head_type, W, mixed_t, q8_scratch, logits_t,
        static_cast<int64_t>(Spec::kHeadRowsLoc), static_cast<int64_t>(Spec::kEmbd), T, s,
        out_mult, softcap);
}

// DFlash-2 draft lm_head launcher (Card 0 & Card 1 56%/44% split, optional --draft-vocab local_ids).
// Works directly with df2_s50::HeadQ8Blk, gxi::BlockQ8_1, or HeadQ8View!
template <typename BlkT>
static inline bool launch_v04_df2_head_wmma(uint32_t head_type, const void* W,
                                            const BlkT* bq_t, const int32_t* local_ids,
                                            float* logits_t, int64_t M_out, int64_t K, int T,
                                            hipStream_t s,
                                            float out_mult = 1.0f, float softcap = 0.0f) {
    if (!v04_w1_enabled()) return false;
    return dispatch_v04_head_q8_unchecked<BlkT>(
        head_type, W, bq_t, local_ids, logits_t, M_out, K, T, s, out_mult, softcap);
}

#endif  // defined(__HIPCC__)

}  // namespace w1
}  // namespace v04
}  // namespace gx
