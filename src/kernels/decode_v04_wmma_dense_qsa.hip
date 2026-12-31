// src/kernels/decode_v04_wmma_dense_qsa.hip — gfx11-engine v0.4.0 Stage W2:
// Skinny-N Wave32 16x16x16 WMMA Dense (I8Mat / Q2SoA), Shared SwiGLU+Q8, GDN, 4x HC,
// and Head-Folded Wave32 WMMA QSA Sparse Attention (T = 1..128).
//
// Clean-room MIT implementation for AMD RDNA3 (gfx1100, ROCm 10.2):
//   - 100% parameterized on `Spec::*` (`QfnSpec`, `Qwen4_35B_TP2_Spec`, `Qwen4_35B_TP1_Spec`),
//     guarded with `if constexpr (Spec::kTP > 1)`, zero hardcoded dimension literals.
//   - Every `__global__` kernel starts with `GX_KACQ();`, zero grid barriers (GUARDRAILS §1.3),
//     zero runtime-indexed local register arrays (GUARDRAILS §1.13), inline asm `v_dot4_i32_i8`
//     (GUARDRAILS §1.8), strict 3-bit `v_perm_b32` IQ4_NL LUT with `* 0xFFu` (GUARDRAILS §3.6),
//     locked `conv4_dot_exact` explicit `fmaf` tap order (GUARDRAILS §3.10), and separate
//     `w_max`/`w_sum` LDS arrays in QSA softmax (GUARDRAILS §3.6 Stage 4).
//   - 0-ULP intra-mode bit-identity across T = 1..128:
//       * `iu8` WMMA (`dm16 in {0, 1, 2, 4, 5, 6, 7, 8, 9, 10}`): 8-wave x 16-row WMMA with
//         exact `((V[0]+V[1])+(V[2]+V[3])) + ((V[4]+V[5])+(V[6]+V[7]))` binary tree matching
//         `T = 1..3` 8-lane-per-row `sdot4` (`jb = lane & 7`, `shfl_xor 1,2,4`) bit-for-bit.
//       * `f16` WMMA (`Q2SoA` `dm16 == 3`, precision-safe FP16 HC, and GQA-8/12 QSA): executes
//         identical `v_wmma_f32_16x16x16_f16_w32` hardware instructions and reduction trees
//         across `T = 1`, `T = 2..16`, and `T = 17..128` -> exact 0-ULP bit-identity.
//   - Pager invariant: every QSA K/V/scale read routes through `gx::tp2::kv8_k/v/ksp/vsp/ks/vs`,
//     `kv4_eff_sc`/`kv4_unpack_g16`, and `kv_fp16_head`, preserving `--kv-resident`,
//     `--kv-dram-only`, and Tier-3 NVMe `--kv-auto` seamlessly.
//   - Opt-in OFF by default until desktop rig certification (`GX_V04_WMMA=0` overrides all).
#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "common/model_spec.hpp"

#ifndef GX_V045_DYNTREE_TYPES_DEFINED
#define GX_V045_DYNTREE_TYPES_DEFINED
namespace gx { namespace v045 {
static constexpr int kMaxTreeNodes = 32;
static constexpr int kMaxTreeDepth = 15;
static constexpr int kMaxTopK      = 16;
static constexpr int kHeapCap      = 64;

struct alignas(16) DynTreeMeta {
    int32_t  B;                // total nodes in [1..32] (root 0 + B-1 draft nodes)
    int32_t  max_depth;        // max depth[u] in [0..15]
    int32_t  n_spines;         // 1 or 2 for GDN 2-spine caterpillar
    int32_t  pos0;             // anchor logical position (pos_t[u] = pos0 + depth[u])
    int16_t  par[32];          // parent index in [-1..B-2], par[0] = -1, par[u] < u
    int16_t  depth[32];        // logical depth in [0..15], depth[0] = 0
    uint32_t anc_mask[32];     // bit k is 1 iff k <= u is ancestor of u (incl. k == u)
    int8_t   gdn_src[32];      // 0 = read reg sr[], 1 = read scratch spine1_ssm[]
    int8_t   gdn_dst[32];      // -1 = leaf (no mutate), 0 = update sr[], 1 = write spine1_ssm[]
    int8_t   anc_slot[32][16]; // anc_slot[u][d] = unique ancestor node k of u at depth d, else -1
    int8_t   blk_node[32][5];  // for in-tree block off = b - (pos0>>2) in 0..4, completing node w, else -1
    int32_t  tok[32];          // drafted token id at node u (tok[0] = anchor)
    float    score[32];        // cumulative log-survival sigma(u) (score[0] = 0.0f)
};

struct alignas(16) PathDesc32 {
    int32_t a;                 // accepted length in [1..32]
    int32_t bonus_node;        // final accepted node cur = idx[a - 1]
    int8_t  idx[32];           // strictly ascending topological node indices (idx[0] == 0)
};
}}  // namespace gx::v045
#endif

#if defined(__HIPCC__)
#if defined(__linux__)
#include <dirent.h>
#include <fcntl.h>
#include <sys/statfs.h>
#include <sys/statvfs.h>
#include <sys/sysmacros.h>
#include <unistd.h>
#endif
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include "kernels/kacq_s50.cuh"
#include "kernels/gemv_fast_quants.hip"
#include "kernels/gemv_i8soa_sdot4.hip"
#include "kernels/gemv_n4soa_sdot4.hip"
#include "kernels/gemv_compact_sdot4.hip"
#include "kernels/kv_nvfp4.hip"
#include "kernels/tp2_fast_decode.hip"
#if !GX_ACTIVE_IS_GLIMMER15
#include "kernels/tp2_tier2_t1.hip"
#endif
#endif

namespace gx {
namespace v04 {
namespace w2 {

// ============================================================================
// 0. Runtime Toggles & Shared Constants (Host-Unit Testable Without HIP!)
// ============================================================================
static constexpr int kV04QsaSplits  = 16;   // Exact match to gx::tp2::s50_fast::kS50QsaSplits
static constexpr int kV04WmmaMinT   = 4;    // T=1..3 -> 8-lane sdot4; T=4..128 -> 8-wave WMMA
static constexpr int kV04MaxT       = 128;

// Canonical IQ4_NL LUT packing constants (GUARDRAILS §3.6 `542a913`):
//   kvalues_iq4nl[16] = {-127,-104,-83,-65, -49,-35,-22,-10, 1,13,25,38, 53,69,89,113}
static constexpr uint32_t kIq4LutLo0 = 0xBFAD9881u;  // indices 0..3
static constexpr uint32_t kIq4LutLo1 = 0xF6EADDCFu;  // indices 4..7
static constexpr uint32_t kIq4LutHi0 = 0x26190D01u;  // indices 8..11
static constexpr uint32_t kIq4LutHi1 = 0x71594535u;  // indices 12..15

// Canonical Q2SoA FP16 high-byte LUT: {-1.0h, 0.0h, +1.0h, +2.0h} = {0xBC00, 0x0000, 0x3C00, 0x4000}
static constexpr uint32_t kQ2F16HiBytes = 0x403C00BCu;

static inline bool v04_master_forced_off_from_env(const char* master) {
    return (master != nullptr && master[0] != '\0' && std::atoi(master) == 0);
}

static inline bool v04_w2_enabled_from_env(const char* master, const char* w2_env) {
    if (v04_master_forced_off_from_env(master)) return false;
    if (w2_env != nullptr && w2_env[0] != '\0') return std::atoi(w2_env) != 0;
#if GX_ACTIVE_IS_GLIMMER15
    if (master != nullptr && master[0] != '\0') return std::atoi(master) == 1;
    return true;
#else
    return (master != nullptr && master[0] != '\0' && std::atoi(master) == 1);
#endif
}

static inline bool v04_t1_nt_enabled_from_env(const char* nt_env) {
    if (nt_env != nullptr && nt_env[0] != '\0') return std::atoi(nt_env) != 0;
    return true;
}

static inline bool v04_t1_nt_enabled() {
    static const bool on = v04_t1_nt_enabled_from_env(std::getenv("GX_V04_T1_NT"));
    return on;
}

// v0.6.0-rc2: T=1 2-row-per-8-lanes NT GEMV block-size policy (`GX_V04_T1_2R_BLK`):
//   - unset / -1 : auto (32 threads = 8 rows/CTA for M < 12288, 64 threads = 16 rows/CTA for M >= 12288)
//   - 32         : force 32-thread 2r kernel (8 rows/CTA)
//   - 64         : force 64-thread 2r kernel (16 rows/CTA)
//   - 0          : opt-out fallback to legacy 1-row/8-lanes 128-thread kernel
static inline int v04_t1_2r_blk_from_env(const char* env) {
    if (env != nullptr && env[0] != '\0') {
        const int v = std::atoi(env);
        if (v == 0) return 0;
        if (v == 32) return 32;
        if (v == 64) return 64;
    }
    return -1;
}

static inline int v04_t1_2r_select_blk(int64_t M, int env_blk) {
    if (env_blk == 0 || env_blk == 32 || env_blk == 64) return env_blk;
    return (M < 12288) ? 32 : 64;
}

static inline int v04_t1_2r_blk() {
    static const int v = v04_t1_2r_blk_from_env(std::getenv("GX_V04_T1_2R_BLK"));
    return v;
}

static inline bool v04_hc_iu8_enabled_from_env(const char* master, const char* hc_env) {
    if (v04_master_forced_off_from_env(master)) return false;
    return (hc_env != nullptr && hc_env[0] != '\0' && std::atoi(hc_env) != 0);
}

static inline bool v04_qsa_pair_enabled_from_env(const char* master, const char* pair_env) {
    if (v04_master_forced_off_from_env(master)) return false;
    return (pair_env != nullptr && pair_env[0] != '\0' && std::atoi(pair_env) != 0);
}

static inline bool v04_w2_enabled() {
    static const bool on = v04_w2_enabled_from_env(
        std::getenv("GX_V04_WMMA"), std::getenv("GX_V04_WMMA_W2"));
    return on;
}

// Per-subsystem bitmask (`GX_V04_W2_MASK`, default `0x0Fu` in v0.5.1 Track R3):
//   - Rescued dense WMMA sub-bits ON by default: GdnQkv | QsaQkv | OutProj | MoeDense (`0x0Fu`).
//   - Permanently retired from default mask:
//       * `kW2BitHcRead` (`0x10`): tiny kLR=256/320 loses to zero-barrier `w6b_batch::launch_hc_read_w6b`.
//       * `kW2BitQsaAttn` (`0x20`, D61): FP16 Q/P/V rounding violates router KLD at 128K.
//     Both remain explicitly opt-in via `GX_V04_W2_MASK` for A/B diagnostics.
static constexpr uint32_t kW2BitGdnQkv   = 1u << 0;  // 0x01: GDN qkv+gate+conv+ab WMMA
static constexpr uint32_t kW2BitQsaQkv   = 1u << 1;  // 0x02: QSA qg+k+v WMMA
static constexpr uint32_t kW2BitOutProj  = 1u << 2;  // 0x04: aout8 + ssmout8 (+ 16-grp P2.2 AR tail)
static constexpr uint32_t kW2BitMoeDense = 1u << 3;  // 0x08: sh_gu_swiglu + shd8 (router stays on w6b at T<=16)
static constexpr uint32_t kW2BitHcRead   = 1u << 4;  // 0x10: 4x HC read WMMA (retired from default)
static constexpr uint32_t kW2BitQsaAttn  = 1u << 5;  // 0x20: QSA sparse attention WMMA (retired from default)
static constexpr uint32_t kW2BitT1       = 1u << 6;  // 0x40: T=1 tp2_forward hooks (default OFF)
static constexpr uint32_t kW2DefaultMask = kW2BitGdnQkv | kW2BitQsaQkv | kW2BitOutProj | kW2BitMoeDense;  // 0x0Fu

static constexpr int kV04W2DefaultMinT = 6;  // v0.5.1 Track R3 crossover threshold (`GX_V04_W2_MIN_T`)

static inline uint32_t v04_w2_mask_from_env(const char* env_mask) {
    if (!env_mask || !env_mask[0]) return kW2DefaultMask;
    char* end = nullptr;
    const unsigned long v = std::strtoul(env_mask, &end, 0);
    if (end == env_mask) return kW2DefaultMask;
    return static_cast<uint32_t>(v);
}

static inline uint32_t v04_w2_mask() {
    static const uint32_t m = v04_w2_mask_from_env(std::getenv("GX_V04_W2_MASK"));
    return m;
}

static inline int v04_w2_min_t_from_env(const char* env_min_t) {
    if (!env_min_t || !env_min_t[0]) return kV04W2DefaultMinT;
    char* end = nullptr;
    const long v = std::strtol(env_min_t, &end, 10);
    if (end == env_min_t) return kV04W2DefaultMinT;
    if (v < 1) return 1;
    if (v > kV04MaxT) return kV04MaxT;
    return static_cast<int>(v);
}

static inline int v04_w2_min_t() {
    static const int v = v04_w2_min_t_from_env(std::getenv("GX_V04_W2_MIN_T"));
    return v;
}

static inline bool v04_w2_sub(uint32_t bit) {
    return v04_w2_enabled() && ((v04_w2_mask() & bit) != 0u);
}

static inline bool v04_w2_sub_for_t(uint32_t bit, int T) {
    if (bit == kW2BitT1) return v04_w2_sub(bit);
    return v04_w2_sub(bit) && (T >= v04_w2_min_t());
}

// Keep `w6b_batch::launch_router_fused_w6b` active at T <= 16 even when `kW2BitMoeDense` is ON
// (M = 256/512 router fused with sh_gate + parallel top-K + O(1) LDS uniq beats standalone WMMA).
// Explicitly overridable via `GX_V04_W2_ROUTER_WMMA=1|0`; defaults to `false` for T <= 16, `true` for T > 16.
static inline bool v04_w2_router_wmma_from_env(const char* master, const char* w2_env,
                                               const char* mask_env, const char* rtr_env,
                                               int T = 16) {
    if (!v04_w2_enabled_from_env(master, w2_env)) return false;
    if ((v04_w2_mask_from_env(mask_env) & kW2BitMoeDense) == 0u) return false;
    if (rtr_env && rtr_env[0]) return std::atoi(rtr_env) != 0;
    return (T > 16);
}

static inline bool v04_w2_router_wmma_on(int T = 16) {
    static const char* const rtr_env = std::getenv("GX_V04_W2_ROUTER_WMMA");
    if (!v04_w2_sub(kW2BitMoeDense)) return false;
    if (rtr_env && rtr_env[0]) return std::atoi(rtr_env) != 0;
    return (T > 16);
}

static inline bool v04_hc_iu8_enabled() {
    static const bool on = v04_hc_iu8_enabled_from_env(
        std::getenv("GX_V04_WMMA"), std::getenv("GX_V04_HC_IU8"));
    return on;
}

static inline bool v04_qsa_pair_enabled() {
    static const bool on = v04_qsa_pair_enabled_from_env(
        std::getenv("GX_V04_WMMA"), std::getenv("GX_V04_QSA_PAIR"));
    return on;
}

static inline bool v04_w2_dedup_enabled_from_env(const char* env_mask) {
    if (!env_mask || !env_mask[0]) return true;  // Fold-In 2.1 certified default ON
    char* end = nullptr;
    const unsigned long v = std::strtoul(env_mask, &end, 0);
    if (end == env_mask) return true;
    return (v & 1ul) != 0ul;
}

static inline bool v04_p21_dedup_on_from_env(const char* master, const char* env_mask) {
    return !v04_master_forced_off_from_env(master) && v04_w2_dedup_enabled_from_env(env_mask);
}

static inline bool v04_w2_dedup_enabled() {
    static const bool on = v04_p21_dedup_on_from_env(
        std::getenv("GX_V04_WMMA"), std::getenv("GX_V04_P2_MASK"));
    return on;
}

static inline bool v04_p21_dedup_on() {
    return v04_w2_dedup_enabled();
}

// Host-unit-testable exact 4-tap GDN conv dot (GUARDRAILS §3.10: w1*h1 -> fma(w0,h0) -> fma(w2,h2) -> fma(w3,x))
static inline float v04_conv4_dot_exact_host(float w0, float h0, float w1, float h1,
                                             float w2, float h2, float w3, float x) {
    float s = w1 * h1;
    s = std::fma(w0, h0, s);
    s = std::fma(w2, h2, s);
    s = std::fma(w3, x, s);
    return s;
}

static inline float v04_silu_host(float x) {
    return x * (1.0f / (1.0f + std::exp(-x)));
}

// Host-side exact model of DM16 == 11 (NVFP4 2*E2M1 -> signed int8) v_perm_b32 LUT
// (GUARDRAILS §3.6: 3-bit selector mask + * 0xFFu high-bit blend).
static inline uint32_t v04_nvfp4_e2m1x2_lut4_host(uint32_t nibs4) {
    constexpr uint64_t kPos = (0x0C080604ULL << 32) | 0x03020100ULL;
    constexpr uint64_t kNeg = (0xF4F8FAFCULL << 32) | 0xFDFEFF00ULL;
    uint32_t out = 0u;
    for (int b = 0; b < 4; ++b) {
        const uint32_t n   = (nibs4 >> (8 * b)) & 0x0Fu;
        const uint32_t sel = n & 7u;
        const uint32_t pv  = static_cast<uint32_t>((kPos >> (8u * sel)) & 0xFFu);
        const uint32_t nv  = static_cast<uint32_t>((kNeg >> (8u * sel)) & 0xFFu);
        const uint32_t val = (n & 8u) ? nv : pv;
        out |= (val << (8 * b));
    }
    return out;
}

static inline float v04_fp8_ue4m3_to_f32_host(uint8_t e) {
    const uint32_t u    = static_cast<uint32_t>(e) & 0x7Fu;
    const uint32_t exp  = u >> 3;
    const uint32_t mant = u & 0x07u;
    if (exp == 0u) return static_cast<float>(mant) * (1.0f / 512.0f);
    const uint32_t bits = ((exp + 120u) << 23) | (mant << 20);
    float f = 0.0f;
    std::memcpy(&f, &bits, 4);
    return f;
}

// Host reference matching `k_v04_gdn_qkv_gate_conv_ab_wmma` epilogue for a single channel `ch`.
static inline void v04_gdn_conv_channel_host(
    const float w[4], float conv_st[4], const float* raw_qkv_ch,
    float* y_ch, int T, const gx::v045::DynTreeMeta* dyntree, bool update_conv_st) {
    const float w0 = w[0], w1 = w[1], w2 = w[2], w3 = w[3];
    if (dyntree == nullptr) {
        float h0 = conv_st[0], h1 = conv_st[1], h2 = conv_st[2];
        for (int c = 0; c < T; ++c) {
            const float x = raw_qkv_ch[c];
            const float s = v04_conv4_dot_exact_host(w0, h0, w1, h1, w2, h2, w3, x);
            h0 = h1; h1 = h2; h2 = x;
            y_ch[c] = v04_silu_host(s);
        }
        if (update_conv_st) {
            conv_st[0] = h0;
            conv_st[1] = h1;
            conv_st[2] = h2;
        }
    } else {
        const int B = (dyntree->B < T) ? dyntree->B : T;
        const float ch0 = conv_st[0], ch1 = conv_st[1], ch2 = conv_st[2];
        for (int u = 0; u < B; ++u) {
            const int d = (int)dyntree->depth[u];
            const float h0 = (d >= 3) ? raw_qkv_ch[dyntree->anc_slot[u][d - 3]]
                                      : ((d == 0) ? ch0 : ((d == 1) ? ch1 : ch2));
            const float h1 = (d >= 2) ? raw_qkv_ch[dyntree->anc_slot[u][d - 2]]
                                      : ((d == 0) ? ch1 : ch2);
            const float h2 = (d >= 1) ? raw_qkv_ch[dyntree->anc_slot[u][d - 1]] : ch2;
            const float x  = raw_qkv_ch[u];
            const float s  = v04_conv4_dot_exact_host(w0, h0, w1, h1, w2, h2, w3, x);
            y_ch[u] = v04_silu_host(s);
        }
    }
}

// Host-unit-testable Q4KSoA (dm16 == 12, 148 B / 256 = 0.578125 B/w) exact layout & lossless packer.
// Exact byte-for-byte mirror of gxi::q4k_exact_bytes / gxi::compact_repack(kT_Q4_K).
static inline size_t v04_align256_host(size_t n) { return (n + 255u) & ~static_cast<size_t>(255u); }
static inline size_t v04_q4ksoa_codes_bytes_host(int64_t M, int64_t K) {
    return v04_align256_host(static_cast<size_t>(M) * static_cast<size_t>(K >> 1));
}
static inline size_t v04_q4ksoa_scm_bytes_host(int64_t M, int64_t K) {
    return v04_align256_host(2u * static_cast<size_t>(M) * static_cast<size_t>(K >> 5));
}
static inline size_t v04_q4ksoa_exact_bytes_host(int64_t M, int64_t K) {
    return v04_q4ksoa_codes_bytes_host(M, K) + v04_q4ksoa_scm_bytes_host(M, K) +
           4u * static_cast<size_t>(M) * static_cast<size_t>(K >> 8);
}
static inline bool v04_q4ksoa_repack_host(const uint8_t* src, int64_t K, int64_t M,
                                          std::vector<uint8_t>& out) {
    if (!src || M <= 0 || K <= 0 || (K & 255) != 0) return false;
    const int64_t nb  = K >> 5;
    const int64_t nsb = K >> 8;
    const int64_t rb  = nsb * 144;
    const size_t cb    = v04_q4ksoa_codes_bytes_host(M, K);
    const size_t scm_b = v04_q4ksoa_scm_bytes_host(M, K);
    out.assign(v04_q4ksoa_exact_bytes_host(M, K), 0);
    uint8_t*  ql_out  = out.data();
    uint16_t* scm_out = reinterpret_cast<uint16_t*>(out.data() + cb);
    uint32_t* dd_out  = reinterpret_cast<uint32_t*>(out.data() + cb + scm_b);
    for (int64_t r = 0; r < M; ++r) {
        const uint8_t* row = src + static_cast<size_t>(r) * static_cast<size_t>(rb);
        uint8_t*  ql_r  = ql_out  + static_cast<size_t>(r) * static_cast<size_t>(K >> 1);
        uint16_t* scm_r = scm_out + static_cast<size_t>(r) * static_cast<size_t>(nb);
        uint32_t* dd_r  = dd_out  + static_cast<size_t>(r) * static_cast<size_t>(nsb);
        for (int64_t sb = 0; sb < nsb; ++sb) {
            const uint8_t* blk     = row + static_cast<size_t>(sb) * 144u;
            uint32_t dd_bits = 0u;
            std::memcpy(&dd_bits, blk, 4);
            dd_r[sb]               = dd_bits;
            const uint8_t* sc12    = blk + 4;
            const uint8_t* ql_bptr = blk + 16;
            for (int ib = 0; ib < 8; ++ib) {
                const int64_t b  = sb * 8 + ib;
                const int j64    = ib >> 1;
                const int sub    = ib & 1;
                uint8_t sc = 0, m = 0;
                if (ib < 4) {
                    sc = static_cast<uint8_t>(sc12[ib] & 63u);
                    m  = static_cast<uint8_t>(sc12[ib + 4] & 63u);
                } else {
                    sc = static_cast<uint8_t>((sc12[ib + 4] & 0x0Fu) | ((sc12[ib - 4] >> 6) << 4));
                    m  = static_cast<uint8_t>((sc12[ib + 4] >> 4)    | ((sc12[ib]     >> 6) << 4));
                }
                uint8_t* dst_ql     = ql_r + static_cast<size_t>(b) * 16u;
                const uint8_t* qs32 = ql_bptr + j64 * 32;
                if (sub == 0) {
                    for (int j = 0; j < 16; ++j) {
                        dst_ql[j] = static_cast<uint8_t>((qs32[j] & 0x0Fu) | ((qs32[j + 16] & 0x0Fu) << 4));
                    }
                } else {
                    for (int j = 0; j < 16; ++j) {
                        dst_ql[j] = static_cast<uint8_t>((qs32[j] >> 4) | (qs32[j + 16] & 0xF0u));
                    }
                }
                scm_r[b] = static_cast<uint16_t>(sc) | (static_cast<uint16_t>(m) << 8);
            }
        }
    }
    return true;
}

#if defined(__HIPCC__)

#if !GX_ACTIVE_IS_GLIMMER15
static_assert(kV04QsaSplits == gx::tp2::s50_fast::kS50QsaSplits,
              "v04 QSA split count must match kS50QsaSplits (16)");
#endif

// ============================================================================
// 1. gfx1100 Wave32 WMMA & Bit-Exact Primitives
// ============================================================================
using v4i32  = int      __attribute__((ext_vector_type(4)));
using v8i32  = int      __attribute__((ext_vector_type(8)));
using v2f16  = _Float16 __attribute__((ext_vector_type(2)));
using v16f16 = _Float16 __attribute__((ext_vector_type(16)));
using v8f32  = float    __attribute__((ext_vector_type(8)));
using v04_w2_u32x2_a4 = uint32_t __attribute__((ext_vector_type(2), aligned(4), may_alias));
using v04_w2_u32x4_a4 = uint32_t __attribute__((ext_vector_type(4), aligned(4), may_alias));

__device__ __forceinline__ int v04_w2_shfl_xor16(int v) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX11__)
    return __builtin_amdgcn_permlanex16(0, v, 0x76543210u, 0xfedcba98u, false, false);
#else
    return __shfl_xor(v, 16, 32);
#endif
}

__device__ __forceinline__ void v04_lds_barrier() {
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
}

// Intra-wave32 LDS drain (zero cross-wave stall; strictly for wave-private LDS slices!).
__device__ __forceinline__ void v04_wave_lds_fence() {
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX11__)
    asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
#endif
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
}

__device__ __forceinline__ float v04_warp_sum_32(float v) {
    v += __shfl_xor(v, 16, 32);
    v += __shfl_xor(v,  8, 32);
    v += __shfl_xor(v,  4, 32);
    v += __shfl_xor(v,  2, 32);
    v += __shfl_xor(v,  1, 32);
    return v;
}

__device__ __forceinline__ float v04_tree8(float a0, float a1, float a2, float a3,
                                           float a4, float a5, float a6, float a7) {
    return ((a0 + a1) + (a2 + a3)) + ((a4 + a5) + (a6 + a7));
}

// Locked 4-tap GDN conv dot matching k_gdn_qkvz_conv / conv4_dot_exact (GUARDRAILS §3.10).
__device__ __forceinline__ float v04_conv4_dot_exact(float w0, float h0, float w1, float h1,
                                                     float w2, float h2, float w3, float x) {
    float s = w1 * h1;
    s = fmaf(w0, h0, s);
    s = fmaf(w2, h2, s);
    s = fmaf(w3, x, s);
    return s;
}

// Strict GUARDRAILS §3.6 `v_perm_b32` 16-entry IQ4_NL LUT (3-bit sel + `* 0xFFu`).
__device__ __forceinline__ uint32_t v04_iq4nl_lut4(uint32_t nibs4) {
    const uint32_t sel = nibs4 & 0x07070707u;
    uint32_t lo, hi;
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX11__)
    asm volatile("v_perm_b32 %0, %1, %2, %3" : "=v"(lo) : "v"(kIq4LutLo1), "v"(kIq4LutLo0), "v"(sel));
    asm volatile("v_perm_b32 %0, %1, %2, %3" : "=v"(hi) : "v"(kIq4LutHi1), "v"(kIq4LutHi0), "v"(sel));
#else
    lo = __builtin_amdgcn_perm(kIq4LutLo1, kIq4LutLo0, sel);
    hi = __builtin_amdgcn_perm(kIq4LutHi1, kIq4LutHi0, sel);
#endif
    const uint32_t m = ((nibs4 & 0x08080808u) >> 3) * 0xFFu;
    return (lo & ~m) | (hi & m);
}

// Strict GUARDRAILS §3.6 `v_perm_b32` 16-entry NVFP4 2*E2M1 -> int8 LUT (3-bit sel + `* 0xFFu`).
// Maps 4 E2M1 nibbles -> exact signed int8 in {-12,-8,-6,-4,-3,-2,-1,0,+1,+2,+3,+4,+6,+8,+12}.
__device__ __forceinline__ uint32_t v04_nvfp4_e2m1x2_lut4(uint32_t nibs4) {
    constexpr uint32_t kPosLo = 0x03020100u;
    constexpr uint32_t kPosHi = 0x0C080604u;
    constexpr uint32_t kNegLo = 0xFDFEFF00u;
    constexpr uint32_t kNegHi = 0xF4F8FAFCu;
    const uint32_t sel = nibs4 & 0x07070707u;
    uint32_t pos, neg;
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX11__)
    asm volatile("v_perm_b32 %0, %1, %2, %3" : "=v"(pos) : "v"(kPosHi), "v"(kPosLo), "v"(sel));
    asm volatile("v_perm_b32 %0, %1, %2, %3" : "=v"(neg) : "v"(kNegHi), "v"(kNegLo), "v"(sel));
#else
    pos = __builtin_amdgcn_perm(kPosHi, kPosLo, sel);
    neg = __builtin_amdgcn_perm(kNegHi, kNegLo, sel);
#endif
    const uint32_t m = ((nibs4 & 0x08080808u) >> 3) * 0xFFu;
    return (pos & ~m) | (neg & m);
}

__device__ __forceinline__ float v04_fp8_ue4m3_to_f32(uint32_t e) {
    const uint32_t u    = e & 0x7Fu;
    const uint32_t exp  = u >> 3;
    const uint32_t mant = u & 0x07u;
    if (exp == 0u) return static_cast<float>(mant) * (1.0f / 512.0f);
    return __uint_as_float(((exp + 120u) << 23) | (mant << 20));
}

__device__ __forceinline__ v8i32 v04_wmma_iu8(v4i32 a, v4i32 b, v8i32 c) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX11__)
    return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a, true, b, c, false);
#else
    (void)a; (void)b;
    return c;
#endif
}

__device__ __forceinline__ v8f32 v04_wmma_f16(v16f16 a, v16f16 b, v8f32 c) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX11__)
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c);
#else
    (void)a; (void)b;
    return c;
#endif
}

__device__ __forceinline__ v2f16 v04_u32_to_h2(uint32_t u) {
    v2f16 h;
    __builtin_memcpy(&h, &u, 4);
    return h;
}

__device__ __forceinline__ uint32_t v04_h2_to_u32(v2f16 h) {
    uint32_t u;
    __builtin_memcpy(&u, &h, 4);
    return u;
}

__device__ __forceinline__ v16f16 v04_u4x2_to_v16f16(uint4 lo, uint4 hi) {
    uint4 pair[2] = {lo, hi};
    v16f16 out;
    __builtin_memcpy(&out, pair, 32);
    return out;
}

__device__ __forceinline__ v16f16 v04_ld_v16f16(const _Float16* p) {
    const uint4 lo = *reinterpret_cast<const uint4*>(p);
    const uint4 hi = *reinterpret_cast<const uint4*>(p + 8);
    return v04_u4x2_to_v16f16(lo, hi);
}

// Exact signed int8x16 -> v16f16 via `v_perm_b32` + `v_pk_add_f16(-1152)` (0 rounding error).
__device__ __forceinline__ v16f16 v04_unpack_i8_u4_to_f16(uint4 packed) {
    const v2f16 m1152 = {(_Float16)(-1152.0f), (_Float16)(-1152.0f)};
    const uint32_t q0 = packed.x ^ 0x80808080u;
    const uint32_t q1 = packed.y ^ 0x80808080u;
    const uint32_t q2 = packed.z ^ 0x80808080u;
    const uint32_t q3 = packed.w ^ 0x80808080u;
    uint32_t w[8];
    w[0] = v04_h2_to_u32(v04_u32_to_h2(__builtin_amdgcn_perm(0x00000064u, q0, 0x04010400u)) + m1152);
    w[1] = v04_h2_to_u32(v04_u32_to_h2(__builtin_amdgcn_perm(0x00000064u, q0, 0x04030402u)) + m1152);
    w[2] = v04_h2_to_u32(v04_u32_to_h2(__builtin_amdgcn_perm(0x00000064u, q1, 0x04010400u)) + m1152);
    w[3] = v04_h2_to_u32(v04_u32_to_h2(__builtin_amdgcn_perm(0x00000064u, q1, 0x04030402u)) + m1152);
    w[4] = v04_h2_to_u32(v04_u32_to_h2(__builtin_amdgcn_perm(0x00000064u, q2, 0x04010400u)) + m1152);
    w[5] = v04_h2_to_u32(v04_u32_to_h2(__builtin_amdgcn_perm(0x00000064u, q2, 0x04030402u)) + m1152);
    w[6] = v04_h2_to_u32(v04_u32_to_h2(__builtin_amdgcn_perm(0x00000064u, q3, 0x04010400u)) + m1152);
    w[7] = v04_h2_to_u32(v04_u32_to_h2(__builtin_amdgcn_perm(0x00000064u, q3, 0x04030402u)) + m1152);
    return __builtin_bit_cast(v16f16, w);
}

// Exact Q2SoA 16 x 2-bit codes -> v16f16 in {-1.0h, 0.0h, +1.0h, +2.0h} via 8x v_perm_b32.
__device__ __forceinline__ v16f16 v04_unpack_q2_u32_to_f16(uint32_t w) {
    uint32_t out[8];
#pragma unroll
    for (int p = 0; p < 8; ++p) {
        const uint32_t q0 = (w >> (4 * p)) & 3u;
        const uint32_t q1 = (w >> (4 * p + 2)) & 3u;
        const uint32_t sel = 0x00040004u | (q0 << 8) | (q1 << 24);
        out[p] = __builtin_amdgcn_perm(0u, kQ2F16HiBytes, sel);
    }
    return __builtin_bit_cast(v16f16, out);
}

// Exact NVFP4 E2M1 16-nibble (8 B) -> v16f16 via 8x v_perm_b32.
__device__ __forceinline__ v16f16 v04_unpack_nvfp4_u2_to_f16(uint32_t ux, uint32_t uy) {
    uint32_t w[8];
    w[0] = v04_h2_to_u32(gx::nvfp4::unpack_e2m1_pair_f16(ux & 0xFFu));
    w[1] = v04_h2_to_u32(gx::nvfp4::unpack_e2m1_pair_f16((ux >> 8) & 0xFFu));
    w[2] = v04_h2_to_u32(gx::nvfp4::unpack_e2m1_pair_f16((ux >> 16) & 0xFFu));
    w[3] = v04_h2_to_u32(gx::nvfp4::unpack_e2m1_pair_f16((ux >> 24) & 0xFFu));
    w[4] = v04_h2_to_u32(gx::nvfp4::unpack_e2m1_pair_f16(uy & 0xFFu));
    w[5] = v04_h2_to_u32(gx::nvfp4::unpack_e2m1_pair_f16((uy >> 8) & 0xFFu));
    w[6] = v04_h2_to_u32(gx::nvfp4::unpack_e2m1_pair_f16((uy >> 16) & 0xFFu));
    w[7] = v04_h2_to_u32(gx::nvfp4::unpack_e2m1_pair_f16((uy >> 24) & 0xFFu));
    return __builtin_bit_cast(v16f16, w);
}

__device__ __forceinline__ _Float16 v04_clamp_f16(float x) {
    return (_Float16)fmaxf(-65000.0f, fminf(65000.0f, x));
}

// ============================================================================
// 2. Part 2A — Unified I8Mat Block Decoder & 0-ULP WMMA / sdot4 Primitives
//    Supports DM16 in {10=Q8H16, 0=I8SoA32, 1=I8SoA16, 2=N4SoA, 4=IQ4SoA,
//                      5=Q5KSoA, 6=Q6KSoA, 7=Q3KSoA, 8=IQ4NL, 9=Q50SoA, 3=Q2SoA}
// ============================================================================
struct V04BlkW {
    v4i32 w0;     // weights 0..15  (signed int8x16)
    v4i32 w1;     // weights 16..31 (signed int8x16)
    float d0;     // scale for 0..15 (or all 0..31)
    float d1;     // scale for 16..31 (when split-16: DM16 in {1, 6, 7})
    float m0;     // min term for 0..15 (or all 0..31)
    float m1;     // min term for 16..31 (when DM16 == 1)
};

template <int DM16>
__device__ __forceinline__ constexpr bool v04_dm_split16() {
    return (DM16 == 1 || DM16 == 6 || DM16 == 7 || DM16 == 11);
}

template <int DM16>
__device__ __forceinline__ constexpr bool v04_dm_has_min() {
    return (DM16 == 0 || DM16 == 1 || DM16 == 2 || DM16 == 5 || DM16 == 12);
}

// Decode ONE 32-weight block `b` of `row` into V04BlkW (exact byte offsets matching
// gemv_i8soa_sdot4.hip, gemv_n4soa_sdot4.hip, and gemv_compact_sdot4.hip).
// `NT == true` uses `gx::gx_ld_nt_u4` / `gx_ld_nt_u2` / `gx_ld_nt_u32` STRICTLY on wide
// contiguous payload streams (`>= 32-128 B` per 8 lanes); small 1B/2B/4B scale planes stay
// L1/L2-cached so 1 DRAM cache line serves 8..32 superblocks with ZERO read amplification!
template <int DM16, bool NT = false>
__device__ __forceinline__ V04BlkW v04_load_blk_w(const void* __restrict__ Wq,
                                                  const void* __restrict__ Wdm,
                                                  int64_t row, int64_t b,
                                                  int64_t M, int64_t K) {
    V04BlkW out;
    out.d1 = 0.0f;
    out.m0 = 0.0f;
    out.m1 = 0.0f;
    const int64_t nb  = K >> 5;
    const int64_t nsb = K >> 8;

    if constexpr (DM16 == 10) {
        // Q8H16: int8[M][K] + L1/L2-cached uint16 fp16[M][K/32]
        const int8_t* wr = (const int8_t*)Wq + row * K + (b << 5);
        const uint4 a0 = gx::gx_ld_nt_u4<NT>(wr + 0);
        const uint4 a1 = gx::gx_ld_nt_u4<NT>(wr + 16);
        out.w0 = v4i32{(int)a0.x, (int)a0.y, (int)a0.z, (int)a0.w};
        out.w1 = v4i32{(int)a1.x, (int)a1.y, (int)a1.z, (int)a1.w};
        out.d0 = gxi::cmp_h2f(((const uint16_t*)Wdm)[row * nb + b]);
    } else if constexpr (DM16 == 0) {
        // I8SoA per-32: int8[M][K] + float2(d,m)[M][K/32]
        const int8_t* wr = (const int8_t*)Wq + row * K + (b << 5);
        const uint4 a0 = gx::gx_ld_nt_u4<NT>(wr + 0);
        const uint4 a1 = gx::gx_ld_nt_u4<NT>(wr + 16);
        out.w0 = v4i32{(int)a0.x, (int)a0.y, (int)a0.z, (int)a0.w};
        out.w1 = v4i32{(int)a1.x, (int)a1.y, (int)a1.z, (int)a1.w};
        const uint2 dmu = gx::gx_ld_nt_u2<NT>(&((const float2*)Wdm)[row * nb + b]);
        out.d0 = __uint_as_float(dmu.x);
        out.m0 = __uint_as_float(dmu.y);
    } else if constexpr (DM16 == 1) {
        // I8SoA per-16: int8[M][K] + float2(d,m)[M][K/16]
        const int8_t* wr = (const int8_t*)Wq + row * K + (b << 5);
        const uint4 a0 = gx::gx_ld_nt_u4<NT>(wr + 0);
        const uint4 a1 = gx::gx_ld_nt_u4<NT>(wr + 16);
        out.w0 = v4i32{(int)a0.x, (int)a0.y, (int)a0.z, (int)a0.w};
        out.w1 = v4i32{(int)a1.x, (int)a1.y, (int)a1.z, (int)a1.w};
        const float2* drow = (const float2*)Wdm + row * (K >> 4);
        const uint4 dm01 = gx::gx_ld_nt_u4<NT>(&drow[b << 1]);
        out.d0 = __uint_as_float(dm01.x); out.m0 = __uint_as_float(dm01.y);
        out.d1 = __uint_as_float(dm01.z); out.m1 = __uint_as_float(dm01.w);
    } else if constexpr (DM16 == 2) {
        // N4SoA: packed uint8[M][K/2] + float2(d,m)[M][K/32]
        const uint4 v = gx::gx_ld_nt_u4<NT>((const uint8_t*)Wq + row * (K >> 1) + (b << 4));
        out.w0 = v4i32{(int)(v.x & 0x0F0F0F0Fu), (int)(v.y & 0x0F0F0F0Fu),
                       (int)(v.z & 0x0F0F0F0Fu), (int)(v.w & 0x0F0F0F0Fu)};
        out.w1 = v4i32{(int)((v.x >> 4) & 0x0F0F0F0Fu), (int)((v.y >> 4) & 0x0F0F0F0Fu),
                       (int)((v.z >> 4) & 0x0F0F0F0Fu), (int)((v.w >> 4) & 0x0F0F0F0Fu)};
        const uint2 dmu = gx::gx_ld_nt_u2<NT>(&((const float2*)Wdm)[row * nb + b]);
        out.d0 = __uint_as_float(dmu.x);
        out.m0 = __uint_as_float(dmu.y);
    } else if constexpr (DM16 == 12) {
        // Q4KSoA (148 B / 256 = 0.578125 B/w): ql[M][K/2] (NT) + L1/L2-cached u16 scm[M*nb] + half2 ddmin[M*nsb]
        const uint4 v = gx::gx_ld_nt_u4<NT>((const uint8_t*)Wq + row * (K >> 1) + (b << 4));
        const uint16_t scm = ((const uint16_t*)Wdm)[row * nb + b];
        const size_t scm_b = gxi::q5k_scm_bytes(M, K);
        const uint32_t ddu = ((const uint32_t*)((const uint8_t*)Wdm + scm_b))[row * nsb + (b >> 3)];
        out.w0 = v4i32{(int)(v.x & 0x0F0F0F0Fu), (int)(v.y & 0x0F0F0F0Fu),
                       (int)(v.z & 0x0F0F0F0Fu), (int)(v.w & 0x0F0F0F0Fu)};
        out.w1 = v4i32{(int)((v.x >> 4) & 0x0F0F0F0Fu), (int)((v.y >> 4) & 0x0F0F0F0Fu),
                       (int)((v.z >> 4) & 0x0F0F0F0Fu), (int)((v.w >> 4) & 0x0F0F0F0Fu)};
        const float2 dd = gxi::cmp_h22f2(ddu);
        out.d0 = dd.x * (float)(scm & 0xFFu);
        out.m0 = dd.y * (float)(scm >> 8);
    } else if constexpr (DM16 == 4) {
        // IQ4SoA (IQ4_XS): ql[M][K/2] (NT) + L1/L2-cached int8 sc[M*nb] + fp16 d_sb[M*nsb]
        const uint4 v = gx::gx_ld_nt_u4<NT>((const uint8_t*)Wq + row * (K >> 1) + (b << 4));
        out.w0 = v4i32{(int)v04_iq4nl_lut4(v.x & 0x0F0F0F0Fu),
                       (int)v04_iq4nl_lut4(v.y & 0x0F0F0F0Fu),
                       (int)v04_iq4nl_lut4(v.z & 0x0F0F0F0Fu),
                       (int)v04_iq4nl_lut4(v.w & 0x0F0F0F0Fu)};
        out.w1 = v4i32{(int)v04_iq4nl_lut4((v.x >> 4) & 0x0F0F0F0Fu),
                       (int)v04_iq4nl_lut4((v.y >> 4) & 0x0F0F0F0Fu),
                       (int)v04_iq4nl_lut4((v.z >> 4) & 0x0F0F0F0Fu),
                       (int)v04_iq4nl_lut4((v.w >> 4) & 0x0F0F0F0Fu)};
        const int8_t sc = ((const int8_t*)Wdm)[row * nb + b];
        const uint16_t* d_base = (const uint16_t*)((const uint8_t*)Wdm + gxi::iq4xs_sc_bytes(M, K));
        out.d0 = gxi::cmp_h2f(d_base[row * nsb + (b >> 3)]) * (float)sc;
    } else if constexpr (DM16 == 8) {
        // IQ4_NL: ql[M][K/2] (NT) + L1/L2-cached fp16 d[M*nb]
        const uint4 v = gx::gx_ld_nt_u4<NT>((const uint8_t*)Wq + row * (K >> 1) + (b << 4));
        out.w0 = v4i32{(int)v04_iq4nl_lut4(v.x & 0x0F0F0F0Fu),
                       (int)v04_iq4nl_lut4(v.y & 0x0F0F0F0Fu),
                       (int)v04_iq4nl_lut4(v.z & 0x0F0F0F0Fu),
                       (int)v04_iq4nl_lut4(v.w & 0x0F0F0F0Fu)};
        out.w1 = v4i32{(int)v04_iq4nl_lut4((v.x >> 4) & 0x0F0F0F0Fu),
                       (int)v04_iq4nl_lut4((v.y >> 4) & 0x0F0F0F0Fu),
                       (int)v04_iq4nl_lut4((v.z >> 4) & 0x0F0F0F0Fu),
                       (int)v04_iq4nl_lut4((v.w >> 4) & 0x0F0F0F0Fu)};
        out.d0 = gxi::cmp_h2f(((const uint16_t*)Wdm)[row * nb + b]);
    } else if constexpr (DM16 == 11) {
        // NVFP4SoA (GGML_TYPE_NVFP4 = 40):
        //   Wq  = packed uint8[M][K/2] (NT)
        //   Wdm = 16 B header [float half_tensor_scale, u32 pad[3]] + L1/L2-cached uint8_t sc[M][K/16]
        const uint4 v = gx::gx_ld_nt_u4<NT>((const uint8_t*)Wq + row * (K >> 1) + (b << 4));
        out.w0 = v4i32{(int)v04_nvfp4_e2m1x2_lut4(v.x & 0x0F0F0F0Fu),
                       (int)v04_nvfp4_e2m1x2_lut4(v.y & 0x0F0F0F0Fu),
                       (int)v04_nvfp4_e2m1x2_lut4(v.z & 0x0F0F0F0Fu),
                       (int)v04_nvfp4_e2m1x2_lut4(v.w & 0x0F0F0F0Fu)};
        out.w1 = v4i32{(int)v04_nvfp4_e2m1x2_lut4((v.x >> 4) & 0x0F0F0F0Fu),
                       (int)v04_nvfp4_e2m1x2_lut4((v.y >> 4) & 0x0F0F0F0Fu),
                       (int)v04_nvfp4_e2m1x2_lut4((v.z >> 4) & 0x0F0F0F0Fu),
                       (int)v04_nvfp4_e2m1x2_lut4((v.w >> 4) & 0x0F0F0F0Fu)};
        const float hsc = ((const float*)Wdm)[0];
        const uint16_t sc01 = ((const uint16_t*)((const uint8_t*)Wdm + 16))[row * nb + b];
        out.d0 = hsc * v04_fp8_ue4m3_to_f32(sc01 & 0xFFu);
        out.d1 = hsc * v04_fp8_ue4m3_to_f32(sc01 >> 8);
    } else if constexpr (DM16 == 5) {
        // Q5KSoA: ql[M][K/2] (NT) + u32 qh[M*nb] (NT) + L1/L2-cached u16 scm[M*nb] + half2 ddmin[M*nsb]
        const uint4 v = gx::gx_ld_nt_u4<NT>((const uint8_t*)Wq + row * (K >> 1) + (b << 4));
        const uint32_t qh = gx::gx_ld_nt_u32<NT>(&((const uint32_t*)Wdm)[row * nb + b]);
        const size_t qh_b = gxi::q5k_qh_bytes(M, K);
        const size_t scm_b = gxi::q5k_scm_bytes(M, K);
        const uint16_t scm = ((const uint16_t*)((const uint8_t*)Wdm + qh_b))[row * nb + b];
        const uint32_t ddu = ((const uint32_t*)((const uint8_t*)Wdm + qh_b + scm_b))[row * nsb + (b >> 3)];
        out.w0 = v4i32{(int)((v.x & 0x0F0F0F0Fu) | ((qh << 4) & 0x10101010u)),
                       (int)((v.y & 0x0F0F0F0Fu) | ((qh << 3) & 0x10101010u)),
                       (int)((v.z & 0x0F0F0F0Fu) | ((qh << 2) & 0x10101010u)),
                       (int)((v.w & 0x0F0F0F0Fu) | ((qh << 1) & 0x10101010u))};
        out.w1 = v4i32{(int)(((v.x >> 4) & 0x0F0F0F0Fu) | (qh & 0x10101010u)),
                       (int)(((v.y >> 4) & 0x0F0F0F0Fu) | ((qh >> 1) & 0x10101010u)),
                       (int)(((v.z >> 4) & 0x0F0F0F0Fu) | ((qh >> 2) & 0x10101010u)),
                       (int)(((v.w >> 4) & 0x0F0F0F0Fu) | ((qh >> 3) & 0x10101010u))};
        const float2 dd = gxi::cmp_h22f2(ddu);
        out.d0 = dd.x * (float)(scm & 0xFFu);
        out.m0 = dd.y * (float)(scm >> 8);
    } else if constexpr (DM16 == 9) {
        // Q5_0 compact: ql[M][K/2] (NT) + u32 qh[M*nb] (NT) + L1/L2-cached fp16 d[M*nb] (code offset -16)
        const uint4 v = gx::gx_ld_nt_u4<NT>((const uint8_t*)Wq + row * (K >> 1) + (b << 4));
        const uint32_t qh = gx::gx_ld_nt_u32<NT>(&((const uint32_t*)Wdm)[row * nb + b]);
        const size_t qh_b = gxi::q5k_qh_bytes(M, K);
        const uint16_t dh = ((const uint16_t*)((const uint8_t*)Wdm + qh_b))[row * nb + b];
        out.w0 = v4i32{(int)((v.x & 0x0F0F0F0Fu) | ((qh << 4) & 0x10101010u)),
                       (int)((v.y & 0x0F0F0F0Fu) | ((qh << 3) & 0x10101010u)),
                       (int)((v.z & 0x0F0F0F0Fu) | ((qh << 2) & 0x10101010u)),
                       (int)((v.w & 0x0F0F0F0Fu) | ((qh << 1) & 0x10101010u))};
        out.w1 = v4i32{(int)(((v.x >> 4) & 0x0F0F0F0Fu) | (qh & 0x10101010u)),
                       (int)(((v.y >> 4) & 0x0F0F0F0Fu) | ((qh >> 1) & 0x10101010u)),
                       (int)(((v.z >> 4) & 0x0F0F0F0Fu) | ((qh >> 2) & 0x10101010u)),
                       (int)(((v.w >> 4) & 0x0F0F0F0Fu) | ((qh >> 3) & 0x10101010u))};
        out.d0 = gxi::cmp_h2f(dh);
    } else if constexpr (DM16 == 6) {
        // Q6KSoA: ql[M][K/2] (NT) + u2 qh[M*nb] (NT) + L1/L2-cached u16 sc2[M*nb] + fp16 d_sb[M*nsb]
        const uint4 v = gx::gx_ld_nt_u4<NT>((const uint8_t*)Wq + row * (K >> 1) + (b << 4));
        const uint2 qh = gx::gx_ld_nt_u2<NT>(&((const uint2*)Wdm)[row * nb + b]);
        const size_t qh_b = gxi::q6ksoa_qh_bytes(M, K);
        const size_t sc_b = gxi::q6k_sc_bytes(M, K);
        const uint16_t sc2 = ((const uint16_t*)((const uint8_t*)Wdm + qh_b))[row * nb + b];
        const uint16_t dh = ((const uint16_t*)((const uint8_t*)Wdm + qh_b + sc_b))[row * nsb + (b >> 3)];
        out.w0 = v4i32{(int)((v.x & 0x0F0F0F0Fu) | ((qh.x << 4) & 0x30303030u)),
                       (int)((v.y & 0x0F0F0F0Fu) | ((qh.x << 2) & 0x30303030u)),
                       (int)((v.z & 0x0F0F0F0Fu) | (qh.x & 0x30303030u)),
                       (int)((v.w & 0x0F0F0F0Fu) | ((qh.x >> 2) & 0x30303030u))};
        out.w1 = v4i32{(int)(((v.x >> 4) & 0x0F0F0F0Fu) | ((qh.y << 4) & 0x30303030u)),
                       (int)(((v.y >> 4) & 0x0F0F0F0Fu) | ((qh.y << 2) & 0x30303030u)),
                       (int)(((v.z >> 4) & 0x0F0F0F0Fu) | (qh.y & 0x30303030u)),
                       (int)(((v.w >> 4) & 0x0F0F0F0Fu) | ((qh.y >> 2) & 0x30303030u))};
        const float d = gxi::cmp_h2f(dh);
        out.d0 = d * (float)(int8_t)(sc2 & 0xFFu);
        out.d1 = d * (float)(int8_t)(sc2 >> 8);
    } else if constexpr (DM16 == 7) {
        // Q3KSoA: uint4[M*nb] (code offset -4)
        const uint4 blk = gx::gx_ld_nt_u4<NT>(&((const uint4*)Wq)[row * nb + b]);
        out.w0 = v4i32{(int)((blk.x & 0x03030303u) | ((blk.z << 2) & 0x04040404u)),
                       (int)(((blk.x >> 2) & 0x03030303u) | ((blk.z << 1) & 0x04040404u)),
                       (int)(((blk.x >> 4) & 0x03030303u) | (blk.z & 0x04040404u)),
                       (int)(((blk.x >> 6) & 0x03030303u) | ((blk.z >> 1) & 0x04040404u))};
        out.w1 = v4i32{(int)((blk.y & 0x03030303u) | ((blk.z >> 2) & 0x04040404u)),
                       (int)(((blk.y >> 2) & 0x03030303u) | ((blk.z >> 3) & 0x04040404u)),
                       (int)(((blk.y >> 4) & 0x03030303u) | ((blk.z >> 4) & 0x04040404u)),
                       (int)(((blk.y >> 6) & 0x03030303u) | ((blk.z >> 5) & 0x04040404u))};
        const float d_all = gxi::cmp_h2f((uint16_t)(blk.w & 0xFFFFu));
        out.d0 = d_all * (float)(int8_t)((blk.w >> 16) & 0xFFu);
        out.d1 = d_all * (float)(int8_t)((blk.w >> 24) & 0xFFu);
    }
    return out;
}

// Fold-In 2.1 (`GX_V04_P2_MASK & 1`): Half-wave `shfl_xor16` A-fragment load & unpack dedup
// for dense I8Mat formats (DM16 in {2=N4SoA/Q4_K, 4=IQ4SoA/IQ4_XS, 5=Q5KSoA/Q5_K, 8=IQ4_NL,
// 10=Q8H16, 0=I8SoA32, 1=I8SoA16}). 2x fewer global weight loads, 2x fewer unpacks/v_perm_b32,
// 2x fewer scale loads (hi==0 only). Produces 0-ULP bit-identical `V04BlkW` to `v04_load_blk_w`.
template <int DM16>
__device__ __forceinline__ V04BlkW v04_load_blk_w_dedup(const void* __restrict__ Wq,
                                                        const void* __restrict__ Wdm,
                                                        int64_t row, int64_t b,
                                                        int64_t M, int64_t K, int hi) {
    V04BlkW out;
    out.d0 = 0.0f;
    out.d1 = 0.0f;
    out.m0 = 0.0f;
    out.m1 = 0.0f;
    const int64_t nb  = K >> 5;
    const int64_t nsb = K >> 8;

    if constexpr (DM16 == 10 || DM16 == 0 || DM16 == 1) {
        const int8_t* wr = (const int8_t*)Wq + row * K + (b << 5) + hi * 16;
        const v04_w2_u32x4_a4 my = *reinterpret_cast<const v04_w2_u32x4_a4*>(wr);
        const v4i32 mine = v4i32{(int)my[0], (int)my[1], (int)my[2], (int)my[3]};
        const v4i32 oth  = v4i32{v04_w2_shfl_xor16(mine[0]), v04_w2_shfl_xor16(mine[1]),
                                 v04_w2_shfl_xor16(mine[2]), v04_w2_shfl_xor16(mine[3])};
        out.w0 = (hi == 0) ? mine : oth;
        out.w1 = (hi == 0) ? oth : mine;
        if (hi == 0) {
            if constexpr (DM16 == 10) {
                out.d0 = gxi::cmp_h2f(((const uint16_t*)Wdm)[row * nb + b]);
            } else if constexpr (DM16 == 0) {
                const float2 dm = ((const float2*)Wdm)[row * nb + b];
                out.d0 = dm.x;
                out.m0 = dm.y;
            } else {
                const float2* drow = (const float2*)Wdm + row * (K >> 4);
                const float2 dm0 = drow[(b << 1) + 0];
                const float2 dm1 = drow[(b << 1) + 1];
                out.d0 = dm0.x; out.m0 = dm0.y;
                out.d1 = dm1.x; out.m1 = dm1.y;
            }
        }
        return out;
    } else if constexpr (DM16 == 2 || DM16 == 4 || DM16 == 8 || DM16 == 5 || DM16 == 11 || DM16 == 12) {
        const uint8_t* qp = (const uint8_t*)Wq + row * (K >> 1) + (b << 4) + hi * 8;
        const v04_w2_u32x2_a4 qh2 = *reinterpret_cast<const v04_w2_u32x2_a4*>(qp);
        const uint32_t o0 = (uint32_t)v04_w2_shfl_xor16((int)qh2[0]);
        const uint32_t o1 = (uint32_t)v04_w2_shfl_xor16((int)qh2[1]);
        const uint32_t vx = (hi == 0) ? qh2[0] : o0;
        const uint32_t vy = (hi == 0) ? qh2[1] : o1;
        const uint32_t vz = (hi == 0) ? o0 : qh2[0];
        const uint32_t vw = (hi == 0) ? o1 : qh2[1];
        const int nsh = hi * 4;
        v4i32 mine;
        if constexpr (DM16 == 2 || DM16 == 12) {
            mine = v4i32{(int)((vx >> nsh) & 0x0F0F0F0Fu), (int)((vy >> nsh) & 0x0F0F0F0Fu),
                         (int)((vz >> nsh) & 0x0F0F0F0Fu), (int)((vw >> nsh) & 0x0F0F0F0Fu)};
            if (hi == 0) {
                if constexpr (DM16 == 2) {
                    const float2 dm = ((const float2*)Wdm)[row * nb + b];
                    out.d0 = dm.x;
                    out.m0 = dm.y;
                } else {
                    const uint16_t scm = ((const uint16_t*)Wdm)[row * nb + b];
                    const size_t scm_b = gxi::q5k_scm_bytes(M, K);
                    const uint32_t ddu = ((const uint32_t*)((const uint8_t*)Wdm + scm_b))[row * nsb + (b >> 3)];
                    const float2 dd = gxi::cmp_h22f2(ddu);
                    out.d0 = dd.x * (float)(scm & 0xFFu);
                    out.m0 = dd.y * (float)(scm >> 8);
                }
            }
        } else if constexpr (DM16 == 11) {
            mine = v4i32{(int)v04_nvfp4_e2m1x2_lut4((vx >> nsh) & 0x0F0F0F0Fu),
                         (int)v04_nvfp4_e2m1x2_lut4((vy >> nsh) & 0x0F0F0F0Fu),
                         (int)v04_nvfp4_e2m1x2_lut4((vz >> nsh) & 0x0F0F0F0Fu),
                         (int)v04_nvfp4_e2m1x2_lut4((vw >> nsh) & 0x0F0F0F0Fu)};
            if (hi == 0) {
                const float hsc = ((const float*)Wdm)[0];
                const uint16_t sc01 = ((const uint16_t*)((const uint8_t*)Wdm + 16))[row * nb + b];
                out.d0 = hsc * v04_fp8_ue4m3_to_f32(sc01 & 0xFFu);
                out.d1 = hsc * v04_fp8_ue4m3_to_f32(sc01 >> 8);
            }
        } else if constexpr (DM16 == 4 || DM16 == 8) {
            mine = v4i32{(int)v04_iq4nl_lut4((vx >> nsh) & 0x0F0F0F0Fu),
                         (int)v04_iq4nl_lut4((vy >> nsh) & 0x0F0F0F0Fu),
                         (int)v04_iq4nl_lut4((vz >> nsh) & 0x0F0F0F0Fu),
                         (int)v04_iq4nl_lut4((vw >> nsh) & 0x0F0F0F0Fu)};
            if (hi == 0) {
                if constexpr (DM16 == 4) {
                    const int8_t sc = ((const int8_t*)Wdm)[row * nb + b];
                    const uint16_t* d_base = (const uint16_t*)((const uint8_t*)Wdm + gxi::iq4xs_sc_bytes(M, K));
                    out.d0 = gxi::cmp_h2f(d_base[row * nsb + (b >> 3)]) * (float)sc;
                } else {
                    out.d0 = gxi::cmp_h2f(((const uint16_t*)Wdm)[row * nb + b]);
                }
            }
        } else {
            // DM16 == 5 (Q5KSoA)
            uint32_t qh = (hi == 0) ? ((const uint32_t*)Wdm)[row * nb + b] : 0u;
            const uint32_t qh_oth = (uint32_t)v04_w2_shfl_xor16((int)qh);
            if (hi != 0) qh = qh_oth;
            if (hi == 0) {
                mine = v4i32{(int)((vx & 0x0F0F0F0Fu) | ((qh << 4) & 0x10101010u)),
                             (int)((vy & 0x0F0F0F0Fu) | ((qh << 3) & 0x10101010u)),
                             (int)((vz & 0x0F0F0F0Fu) | ((qh << 2) & 0x10101010u)),
                             (int)((vw & 0x0F0F0F0Fu) | ((qh << 1) & 0x10101010u))};
                const size_t qh_b  = gxi::q5k_qh_bytes(M, K);
                const size_t scm_b = gxi::q5k_scm_bytes(M, K);
                const uint16_t scm = ((const uint16_t*)((const uint8_t*)Wdm + qh_b))[row * nb + b];
                const uint32_t ddu = ((const uint32_t*)((const uint8_t*)Wdm + qh_b + scm_b))[row * nsb + (b >> 3)];
                const float2 dd = gxi::cmp_h22f2(ddu);
                out.d0 = dd.x * (float)(scm & 0xFFu);
                out.m0 = dd.y * (float)(scm >> 8);
            } else {
                mine = v4i32{(int)(((vx >> 4) & 0x0F0F0F0Fu) | (qh & 0x10101010u)),
                             (int)(((vy >> 4) & 0x0F0F0F0Fu) | ((qh >> 1) & 0x10101010u)),
                             (int)(((vz >> 4) & 0x0F0F0F0Fu) | ((qh >> 2) & 0x10101010u)),
                             (int)(((vw >> 4) & 0x0F0F0F0Fu) | ((qh >> 3) & 0x10101010u))};
            }
        }
        const v4i32 oth = v4i32{v04_w2_shfl_xor16(mine[0]), v04_w2_shfl_xor16(mine[1]),
                                v04_w2_shfl_xor16(mine[2]), v04_w2_shfl_xor16(mine[3])};
        out.w0 = (hi == 0) ? mine : oth;
        out.w1 = (hi == 0) ? oth : mine;
        return out;
    } else {
        return v04_load_blk_w<DM16>(Wq, Wdm, row, b, M, K);
    }
}

// Single-source per-block FP32 accumulation step (identical explicit fmaf order in BOTH
// 8-wave iu8 WMMA and T=1..3 8-lane sdot4 -> 0-ULP bit-identity across T=1..128!).
template <int DM16>
__device__ __forceinline__ float v04_acc_step_32(float acc, int dot0, int dot1,
                                                 float d0, float d1, float m0, float m1,
                                                 float bd, float sy0, float sy1) {
    if constexpr (DM16 == 10 || DM16 == 4 || DM16 == 8) {
        (void)dot1; (void)d1; (void)m0; (void)m1; (void)sy0; (void)sy1;
        return fmaf(d0 * bd, (float)dot0, acc);
    } else if constexpr (DM16 == 0 || DM16 == 2 || DM16 == 5 || DM16 == 12) {
        (void)dot1; (void)d1; (void)m1;
        const float sy = sy0 + sy1;
        const float t = fmaf(d0 * bd, (float)dot0, acc);
        return fmaf(-m0, bd * sy, t);
    } else if constexpr (DM16 == 9) {
        (void)dot1; (void)d1; (void)m0; (void)m1;
        return fmaf(d0 * bd, fmaf(-16.0f, sy0 + sy1, (float)dot0), acc);
    } else if constexpr (DM16 == 1) {
        float t = fmaf(-m0, bd * sy0, fmaf(d0 * bd, (float)dot0, acc));
        return fmaf(-m1, bd * sy1, fmaf(d1 * bd, (float)dot1, t));
    } else if constexpr (DM16 == 6) {
        (void)m0; (void)m1;
        float t = fmaf(d0 * bd, fmaf(-32.0f, sy0, (float)dot0), acc);
        return fmaf(d1 * bd, fmaf(-32.0f, sy1, (float)dot1), t);
    } else if constexpr (DM16 == 7) {
        (void)m0; (void)m1;
        float t = fmaf(d0 * bd, fmaf(-4.0f, sy0, (float)dot0), acc);
        return fmaf(d1 * bd, fmaf(-4.0f, sy1, (float)dot1), t);
    } else if constexpr (DM16 == 11) {
        (void)m0; (void)m1; (void)sy0; (void)sy1;
        float t = fmaf(d0 * bd, (float)dot0, acc);
        return fmaf(d1 * bd, (float)dot1, t);
    }
    return acc;
}

// Zero-Extra-LDS Coalesced 128B-NT -> V-LDS staging tile for Q4KSoA (DM16 == 12):
//   - `sh_ql[16][9]`  : 2,304 B (stride 36 words -> 0 bank conflicts on both ds_store_b128 & ds_load_b128)
//   - `sh_scm[16][5]` :   320 B (stride  5 words -> 0 bank conflicts on 16-row uint32 reads, 0 aliasing UB)
//   - `sh_dd[16]`     :    64 B (16 distinct banks -> 0 bank conflicts)
//   Total = 2,688 B (16B-aligned); 2 superblocks = 5,376 B <= 8,192 B (idle V_lds[8][16][16])!
struct alignas(16) V04Q4kStageLds {
    uint4    sh_ql[16][9];
    uint32_t sh_scm[16][5];
    uint32_t sh_dd[16];
};
static_assert(sizeof(V04Q4kStageLds) == 2688u && (sizeof(V04Q4kStageLds) % 16u) == 0u,
              "V04Q4kStageLds 16B-aligned size invariant");

// Compute 16 rows x nc tokens (nc <= 16*CT) into `acc[CT][8]` for ONE 16-row tile using
// 8-wave Wave32 WMMA (iu8 for DM16 != 3; canonical _Float16 f16 WMMA for DM16 == 3 Q2SoA).
// `V_lds` is shared float[8][16][16*CT] (`8 KiB` CT=1, `16 KiB` CT=2), reused as wave-private
// staging for DM16 == 3 Q2SoA (zero extra LDS!).
template <int DM16, int CT, bool DEDUP = false>
__device__ __forceinline__ void v04_tile16_wmma_accum(
    const void* __restrict__ Wq, const void* __restrict__ Wdm,
    const gxi::BlockQ8_1* __restrict__ bq_tile, const float* __restrict__ x_tile,
    int64_t row0, int64_t M, int64_t K, int nc,
    int jb, int l16, int hi,
    float (*V_lds)[16][16 * CT],
    float acc[CT][8]) {
    constexpr int NC = 16 * CT;
#pragma unroll
    for (int t = 0; t < CT; ++t)
#pragma unroll
        for (int i = 0; i < 8; ++i) acc[t][i] = 0.0f;

    const int64_t r_rd = (row0 + l16 < M) ? (row0 + l16) : (M - 1);

    if constexpr (DM16 == 3) {
        // Canonical Q2SoA (DM16 == 3): codes[M][K/4] + fp16 scales[M][K/64]
        // Exact 0-ULP f16 WMMA across T = 1..128 (4x K=16 WMMAs per 64-elem block, FP32 scale outside).
        const int64_t nb64 = K >> 6;
        const int64_t cpr  = K >> 2;
        const uint8_t* W   = (const uint8_t*)Wq;
        const uint8_t* crow = W + r_rd * cpr;
        const uint16_t* srow = (const uint16_t*)(W + M * cpr) + r_rd * nb64;
        // Wave-private staging inside V_lds[jb] (16*NC floats = 2*16*NC halves >= NC*16 halves!)
        _Float16 (*const sx)[16] = reinterpret_cast<_Float16 (*)[16]>(&V_lds[jb][0][0]);

        for (int64_t b = jb; b < nb64; b += 8) {
            const uint4 cw = *reinterpret_cast<const uint4*>(crow + (b << 4));
            const float d_my = gx::tp2::h2f(srow[b]);
            float d0_sh[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) d0_sh[i] = __shfl(d_my, 2 * i + hi, 32);

            v8f32 d_blk[CT];
#pragma unroll
            for (int t = 0; t < CT; ++t) d_blk[t] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

#pragma unroll
            for (int p = 0; p < 4; ++p) {
                const uint32_t wp = (p == 0) ? cw.x : ((p == 1) ? cw.y : ((p == 2) ? cw.z : cw.w));
                const v16f16 aw = v04_unpack_q2_u32_to_f16(wp);
                const int64_t k_off = (b << 6) + (p << 4) + l16;
                // Coalesced 16-float x_tile loads across lanes 0..15 / 16..31 (2 tokens per step).
                for (int c0 = 0; c0 < NC; c0 += 2) {
                    const int c = c0 + hi;
                    sx[c][l16] = (c < nc) ? v04_clamp_f16(x_tile[(size_t)c * (size_t)K + (size_t)k_off])
                                          : (_Float16)0.0f;
                }
                v04_wave_lds_fence();
#pragma unroll
                for (int t = 0; t < CT; ++t) {
                    const v16f16 bx = v04_ld_v16f16(&sx[t * 16 + l16][0]);
                    d_blk[t] = v04_wmma_f16(aw, bx, d_blk[t]);
                }
            }
#pragma unroll
            for (int t = 0; t < CT; ++t) {
#pragma unroll
                for (int i = 0; i < 8; ++i) acc[t][i] = fmaf(d0_sh[i], d_blk[t][i], acc[t][i]);
            }
        }
        v04_lds_barrier();  // ensure sx writes complete before V_lds reduction store
        return;
    } else if constexpr (DM16 == 12) {
        // v0.6.0-rc2: Zero-Extra-LDS Software-Pipelined 128B-NT -> V-LDS Ping-Pong Staging for Q4KSoA (DM16 == 12):
        //   - Reuses 2 x 2,688 = 5,376 B (`st[0]` / `st[1]`) inside idle `float V_lds[8][16][16*CT]` (>= 8,192 B, 0 B extra LDS!).
        //   - Overlaps `sb + 1` GDDR6 128B-NT prefetch (`tid < 128` -> `pf_v` [ql], `128..143` -> `pf_v`/`pf_dd` [scm/dd];
        //     ONLY 5 live VGPRs!) directly with `run_staged_sb(st[cur], sb * 8)` WMMA execution!
        //   - Cuts barriers in HALF (1 barrier/superblock + 1 final barrier before returning to V_lds reduction).
        //   - Exact ascending `b = sb * 8 + jb` + `v04_acc_step_32<12>` order -> 100% 0-ULP bit-identical to T=1 sdot4!
        (void)x_tile;
        (void)r_rd;
        static_assert(2u * sizeof(V04Q4kStageLds) <= sizeof(float) * 8u * 16u * (size_t)NC,
                      "2x V04Q4kStageLds must fit inside idle V_lds");

        V04Q4kStageLds* const st       = reinterpret_cast<V04Q4kStageLds*>(&V_lds[0][0][0]);
        const int64_t         nb       = K >> 5;
        const int64_t         nsb      = K >> 8;
        if (nsb <= 0) return;
        const uint8_t*  const wq_u8    = (const uint8_t*)Wq;
        const uint16_t* const scm_base = (const uint16_t*)Wdm;
        const uint32_t* const dd_base  = reinterpret_cast<const uint32_t*>(
            reinterpret_cast<const uint8_t*>(Wdm) + gxi::q5k_scm_bytes(M, K));
        const v8i32 zero_i8 = {0, 0, 0, 0, 0, 0, 0, 0};

        const int tid        = (jb << 5) | (hi << 4) | l16;  // 0..255
        const int ld_r       = tid >> 3;                      // 0..15 when tid < 128
        const int ld_jb      = tid & 7;                       // 0..7
        const int64_t ld_row = row0 + (int64_t)ld_r;
        const bool ld_row_ok = (tid < 128) && (ld_row < M);
        const int m_r        = tid - 128;                     // 0..15 when 128 <= tid < 144
        const int64_t m_row  = row0 + (int64_t)m_r;
        const bool m_row_ok  = (tid >= 128 && tid < 144) && (m_row < M);

        auto run_staged_sb = [&](const V04Q4kStageLds& sbuf, int64_t b_base) {
            const int64_t b = b_base + (int64_t)jb;
            if (b >= nb) return;
            const uint4 v = sbuf.sh_ql[l16][jb];
            const v4i32 w0 = v4i32{(int)(v.x & 0x0F0F0F0Fu), (int)(v.y & 0x0F0F0F0Fu),
                                   (int)(v.z & 0x0F0F0F0Fu), (int)(v.w & 0x0F0F0F0Fu)};
            const v4i32 w1 = v4i32{(int)((v.x >> 4) & 0x0F0F0F0Fu), (int)((v.y >> 4) & 0x0F0F0F0Fu),
                                   (int)((v.z >> 4) & 0x0F0F0F0Fu), (int)((v.w >> 4) & 0x0F0F0F0Fu)};
            float d0_my = 0.0f, m0_my = 0.0f;
            if (hi == 0) {
                const uint32_t scm_pair = sbuf.sh_scm[l16][jb >> 1];
                const uint32_t scm      = (jb & 1) ? (scm_pair >> 16) : (scm_pair & 0xFFFFu);
                const float2   dd       = gxi::cmp_h22f2(sbuf.sh_dd[l16]);
                d0_my = dd.x * (float)(scm & 0xFFu);
                m0_my = dd.y * (float)(scm >> 8);
            }
            float d0_sh[8], m0_sh[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int rsrc = 2 * i + hi;
                d0_sh[i] = __shfl(d0_my, rsrc, 32);
                m0_sh[i] = __shfl(m0_my, rsrc, 32);
            }
#pragma unroll
            for (int t = 0; t < CT; ++t) {
                const int c = t * 16 + l16;
                v4i32 qx0 = {0, 0, 0, 0};
                v4i32 qx1 = {0, 0, 0, 0};
                float bd = 0.0f, sy0 = 0.0f, sy1 = 0.0f;
                if (c < nc) {
                    const gxi::BlockQ8_1& bk = bq_tile[(size_t)c * (size_t)nb + (size_t)b];
                    const uint4 a0 = *reinterpret_cast<const uint4*>(bk.qs + 0);
                    const uint4 a1 = *reinterpret_cast<const uint4*>(bk.qs + 16);
                    qx0 = v4i32{(int)a0.x, (int)a0.y, (int)a0.z, (int)a0.w};
                    qx1 = v4i32{(int)a1.x, (int)a1.y, (int)a1.z, (int)a1.w};
                    bd  = bk.d;
                    sy0 = bk.sy0;
                    sy1 = bk.sy1;
                }
                const v8i32 D32 = v04_wmma_iu8(w1, qx1, v04_wmma_iu8(w0, qx0, zero_i8));
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    acc[t][i] = v04_acc_step_32<12>(
                        acc[t][i], D32[i], 0, d0_sh[i], 0.0f, m0_sh[i], 0.0f,
                        bd, sy0, sy1);
                }
            }
        };

        // Prologue: load superblock 0 into st[0]
        if (tid < 128) {
            st[0].sh_ql[ld_r][ld_jb] = ld_row_ok
                ? gx::gx_ld_nt_u4<true>(wq_u8 + (size_t)ld_row * (size_t)(K >> 1) + ((size_t)ld_jb << 4))
                : make_uint4(0u, 0u, 0u, 0u);
        } else if (tid < 144) {
            if (m_row_ok) {
                const v04_w2_u32x4_a4 sv = *reinterpret_cast<const v04_w2_u32x4_a4*>(
                    scm_base + (size_t)m_row * (size_t)nb);
                st[0].sh_scm[m_r][0] = sv[0];
                st[0].sh_scm[m_r][1] = sv[1];
                st[0].sh_scm[m_r][2] = sv[2];
                st[0].sh_scm[m_r][3] = sv[3];
                st[0].sh_dd[m_r] = dd_base[(size_t)m_row * (size_t)nsb];
            } else {
                st[0].sh_scm[m_r][0] = 0u;
                st[0].sh_scm[m_r][1] = 0u;
                st[0].sh_scm[m_r][2] = 0u;
                st[0].sh_scm[m_r][3] = 0u;
                st[0].sh_dd[m_r] = 0u;
            }
        }
        v04_lds_barrier();

        // Main software-pipelined loop: prefetch sb + 1 into VGPRs while computing st[cur]!
#pragma unroll 1
        for (int64_t sb = 0; sb < nsb; ++sb) {
            const int cur = (int)(sb & 1);
            const int nxt = cur ^ 1;
            const bool has_next = (sb + 1 < nsb);

            uint4 pf_v = make_uint4(0u, 0u, 0u, 0u);
            uint32_t pf_dd = 0u;
            if (has_next) {
                const int64_t sb_n = sb + 1;
                if (ld_row_ok) {
                    pf_v = gx::gx_ld_nt_u4<true>(
                        wq_u8 + (size_t)ld_row * (size_t)(K >> 1) + ((size_t)(sb_n * 8 + ld_jb) << 4));
                } else if (m_row_ok) {
                    const v04_w2_u32x4_a4 sv = *reinterpret_cast<const v04_w2_u32x4_a4*>(
                        scm_base + (size_t)m_row * (size_t)nb + (size_t)(sb_n * 8));
                    pf_v = make_uint4(sv[0], sv[1], sv[2], sv[3]);
                    pf_dd = dd_base[(size_t)m_row * (size_t)nsb + (size_t)sb_n];
                }
            }
#if defined(__HIP_DEVICE_COMPILE__)
            __builtin_amdgcn_sched_barrier(0);
#endif
            run_staged_sb(st[cur], sb * 8);
#if defined(__HIP_DEVICE_COMPILE__)
            __builtin_amdgcn_sched_barrier(0);
#endif
            if (has_next) {
                if (tid < 128) {
                    st[nxt].sh_ql[ld_r][ld_jb] = pf_v;
                } else if (tid < 144) {
                    st[nxt].sh_scm[m_r][0] = pf_v.x;
                    st[nxt].sh_scm[m_r][1] = pf_v.y;
                    st[nxt].sh_scm[m_r][2] = pf_v.z;
                    st[nxt].sh_scm[m_r][3] = pf_v.w;
                    st[nxt].sh_dd[m_r] = pf_dd;
                }
                v04_lds_barrier();
            }
        }
        v04_lds_barrier();  // ensure all waves finish reading st[cur] before caller writes V_lds!
        return;
    } else {
        (void)x_tile;
        (void)V_lds;
        const int64_t nb = K >> 5;
        const v8i32 zero_i8 = {0, 0, 0, 0, 0, 0, 0, 0};

        for (int64_t b = jb; b < nb; b += 8) {
            const V04BlkW bw = [&]() {
                if constexpr (DEDUP && (DM16 == 0 || DM16 == 1 || DM16 == 2 || DM16 == 4 ||
                                        DM16 == 5 || DM16 == 8 || DM16 == 10 || DM16 == 11 || DM16 == 12)) {
                    return v04_load_blk_w_dedup<DM16>(Wq, Wdm, r_rd, b, M, K, hi);
                } else {
                    return v04_load_blk_w<DM16>(Wq, Wdm, r_rd, b, M, K);
                }
            }();
            float d0_sh[8], d1_sh[8], m0_sh[8], m1_sh[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int rsrc = 2 * i + hi;
                d0_sh[i] = __shfl(bw.d0, rsrc, 32);
                if constexpr (v04_dm_split16<DM16>()) d1_sh[i] = __shfl(bw.d1, rsrc, 32);
                else d1_sh[i] = 0.0f;
                if constexpr (v04_dm_has_min<DM16>()) m0_sh[i] = __shfl(bw.m0, rsrc, 32);
                else m0_sh[i] = 0.0f;
                if constexpr (DM16 == 1) m1_sh[i] = __shfl(bw.m1, rsrc, 32);
                else m1_sh[i] = 0.0f;
            }

#pragma unroll
            for (int t = 0; t < CT; ++t) {
                const int c = t * 16 + l16;
                v4i32 qx0 = {0, 0, 0, 0};
                v4i32 qx1 = {0, 0, 0, 0};
                float bd = 0.0f, sy0 = 0.0f, sy1 = 0.0f;
                if (c < nc) {
                    const gxi::BlockQ8_1& bk = bq_tile[(size_t)c * (size_t)nb + (size_t)b];
                    const uint4 a0 = *reinterpret_cast<const uint4*>(bk.qs + 0);
                    const uint4 a1 = *reinterpret_cast<const uint4*>(bk.qs + 16);
                    qx0 = v4i32{(int)a0.x, (int)a0.y, (int)a0.z, (int)a0.w};
                    qx1 = v4i32{(int)a1.x, (int)a1.y, (int)a1.z, (int)a1.w};
                    bd  = bk.d;
                    sy0 = bk.sy0;
                    sy1 = bk.sy1;
                }
                if constexpr (v04_dm_split16<DM16>()) {
                    const v8i32 D0 = v04_wmma_iu8(bw.w0, qx0, zero_i8);
                    const v8i32 D1 = v04_wmma_iu8(bw.w1, qx1, zero_i8);
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        acc[t][i] = v04_acc_step_32<DM16>(
                            acc[t][i], D0[i], D1[i], d0_sh[i], d1_sh[i], m0_sh[i], m1_sh[i],
                            bd, sy0, sy1);
                    }
                } else {
                    const v8i32 D32 = v04_wmma_iu8(bw.w1, qx1, v04_wmma_iu8(bw.w0, qx0, zero_i8));
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        acc[t][i] = v04_acc_step_32<DM16>(
                            acc[t][i], D32[i], 0, d0_sh[i], 0.0f, m0_sh[i], 0.0f,
                            bd, sy0, sy1);
                    }
                }
            }
        }
    }
}

// Single-block exact sdot4 + FP32 scale step matching `v04_tile16_wmma_accum` 0-ULP!
template <int DM16>
__device__ __forceinline__ float v04_dot_blk_step(
    float acc, const V04BlkW& bw,
    uint4 qx0, uint4 qx1, float bd, float sy0, float sy1) {
    int d0 = gxi::sdot4(bw.w0[0], (int)qx0.x, 0);
    d0 = gxi::sdot4(bw.w0[1], (int)qx0.y, d0);
    d0 = gxi::sdot4(bw.w0[2], (int)qx0.z, d0);
    d0 = gxi::sdot4(bw.w0[3], (int)qx0.w, d0);
    if constexpr (v04_dm_split16<DM16>()) {
        int d1 = gxi::sdot4(bw.w1[0], (int)qx1.x, 0);
        d1 = gxi::sdot4(bw.w1[1], (int)qx1.y, d1);
        d1 = gxi::sdot4(bw.w1[2], (int)qx1.z, d1);
        d1 = gxi::sdot4(bw.w1[3], (int)qx1.w, d1);
        return v04_acc_step_32<DM16>(
            acc, d0, d1, bw.d0, bw.d1, bw.m0, bw.m1, bd, sy0, sy1);
    } else {
        d0 = gxi::sdot4(bw.w1[0], (int)qx1.x, d0);
        d0 = gxi::sdot4(bw.w1[1], (int)qx1.y, d0);
        d0 = gxi::sdot4(bw.w1[2], (int)qx1.z, d0);
        d0 = gxi::sdot4(bw.w1[3], (int)qx1.w, d0);
        return v04_acc_step_32<DM16>(
            acc, d0, 0, bw.d0, 0.0f, bw.m0, 0.0f, bd, sy0, sy1);
    }
}

// High-BW T=1 NT-streaming 8-lane-per-row sdot4 helper:
//   - DM16 == 10 (Q8H16): 100%-contiguous 128B global_load_b128 NT loads (zero 2x cache-line
//     amplification!) + 1-cycle DPP shfl_xor(1) half-merge + exact xor(2)->xor(4)->xor(1) tree
//     -> 512 B/row in flight, ~900 GB/s GDDR6 target, 0-ULP bit-identical to WMMA!
//   - DM16 == 12 (Q4KSoA): 4-way hoisted 128B contiguous ql NT loads (512 B/row in flight) +
//     L1/L2-cached scm/dd (0 scale amplification) + exact ascending b FMA chain -> 0-ULP vs WMMA!
//   - All other DM16: 2-way hoisted NT weight loads, exact ascending b FMA chain -> 0-ULP vs WMMA!
template <int DM16, bool NT = true>
__device__ __forceinline__ float v04_row_sdot4_t1_nt(
    const void* __restrict__ Wq, const void* __restrict__ Wdm,
    const gxi::BlockQ8_1* __restrict__ bq,
    int64_t row, int64_t M, int64_t K, int jb) {
    float acc = 0.0f;
    const int64_t nb = K >> 5;

    if constexpr (DM16 == 10) {
        if ((nb & 7) == 0) {
            const int8_t* wr   = (const int8_t*)Wq + row * K;
            const uint16_t* dr = (const uint16_t*)Wdm + row * nb;
            const int half = jb & 1;   // 0=lo16, 1=hi16
            const int k4   = jb >> 1;  // 0..3
            const int qoff = half << 4;
            const int m_off = (half << 2) + k4;
            auto step_q8_8blk = [&](const uint4& c0, const uint4& c1, int64_t b0) {
                const gxi::BlockQ8_1& bk_lo = bq[b0 + k4];
                const gxi::BlockQ8_1& bk_hi = bq[b0 + 4 + k4];
                const uint4 qlo = *reinterpret_cast<const uint4*>(bk_lo.qs + qoff);
                const uint4 qhi = *reinterpret_cast<const uint4*>(bk_hi.qs + qoff);
                int p_lo = gxi::sdot4((int)c0.x, (int)qlo.x, 0);
                p_lo = gxi::sdot4((int)c0.y, (int)qlo.y, p_lo);
                p_lo = gxi::sdot4((int)c0.z, (int)qlo.z, p_lo);
                p_lo = gxi::sdot4((int)c0.w, (int)qlo.w, p_lo);
                int p_hi = gxi::sdot4((int)c1.x, (int)qhi.x, 0);
                p_hi = gxi::sdot4((int)c1.y, (int)qhi.y, p_hi);
                p_hi = gxi::sdot4((int)c1.z, (int)qhi.z, p_hi);
                p_hi = gxi::sdot4((int)c1.w, (int)qhi.w, p_hi);
                const int send_v = (half == 0) ? p_hi : p_lo;
                const int recv_v = __shfl_xor(send_v, 1, 32);
                const int dot32  = ((half == 0) ? p_lo : p_hi) + recv_v;
                const float d0   = gxi::cmp_h2f(dr[b0 + m_off]);
                const float bd   = (half == 0) ? bk_lo.d : bk_hi.d;
                acc = fmaf(d0 * bd, (float)dot32, acc);
            };
            int64_t b0 = 0;
#pragma unroll 1
            for (; b0 + 16 <= nb; b0 += 16) {
                const int8_t* p0 = wr + (b0 << 5) + (jb << 4);
                const uint4 c0a = gx::gx_ld_nt_u4<NT>(p0 +   0);
                const uint4 c1a = gx::gx_ld_nt_u4<NT>(p0 + 128);
                const uint4 c0b = gx::gx_ld_nt_u4<NT>(p0 + 256);
                const uint4 c1b = gx::gx_ld_nt_u4<NT>(p0 + 384);
                step_q8_8blk(c0a, c1a, b0);
                step_q8_8blk(c0b, c1b, b0 + 8);
            }
            if (b0 + 8 <= nb) {
                const int8_t* p0 = wr + (b0 << 5) + (jb << 4);
                const uint4 c0a = gx::gx_ld_nt_u4<NT>(p0 +   0);
                const uint4 c1a = gx::gx_ld_nt_u4<NT>(p0 + 128);
                step_q8_8blk(c0a, c1a, b0);
            }
            // Exact v04_tree8 ((a0+a1)+(a2+a3)) + ((a4+a5)+(a6+a7)) for layout [a0,a4,a1,a5,a2,a6,a3,a7]
            acc += __shfl_xor(acc, 2, 32);
            acc += __shfl_xor(acc, 4, 32);
            acc += __shfl_xor(acc, 1, 32);
            return acc;
        }
    } else if constexpr (DM16 == 12) {
        // 4-way hoisted 128B contiguous NT ql loads (512 B/row in flight) + cached scm & dd
        const int64_t nsb = K >> 8;
        const uint8_t*  wrow   = (const uint8_t*)Wq + row * (K >> 1);
        const uint16_t* scmrow = (const uint16_t*)Wdm + row * nb;
        const uint32_t* ddrow  = (const uint32_t*)((const uint8_t*)Wdm + gxi::q5k_scm_bytes(M, K)) + row * nsb;
        auto step_q4k = [&](const uint4& v, int64_t bi) {
            const uint16_t scm = scmrow[bi];
            const uint32_t ddu = ddrow[bi >> 3];
            const gxi::BlockQ8_1& bk = bq[bi];
            const uint4 qx0 = *reinterpret_cast<const uint4*>(bk.qs + 0);
            const uint4 qx1 = *reinterpret_cast<const uint4*>(bk.qs + 16);
            int d = gxi::sdot4((int)(v.x & 0x0F0F0F0Fu), (int)qx0.x, 0);
            d = gxi::sdot4((int)(v.y & 0x0F0F0F0Fu), (int)qx0.y, d);
            d = gxi::sdot4((int)(v.z & 0x0F0F0F0Fu), (int)qx0.z, d);
            d = gxi::sdot4((int)(v.w & 0x0F0F0F0Fu), (int)qx0.w, d);
            d = gxi::sdot4((int)((v.x >> 4) & 0x0F0F0F0Fu), (int)qx1.x, d);
            d = gxi::sdot4((int)((v.y >> 4) & 0x0F0F0F0Fu), (int)qx1.y, d);
            d = gxi::sdot4((int)((v.z >> 4) & 0x0F0F0F0Fu), (int)qx1.z, d);
            d = gxi::sdot4((int)((v.w >> 4) & 0x0F0F0F0Fu), (int)qx1.w, d);
            const float2 dd = gxi::cmp_h22f2(ddu);
            const float d0 = dd.x * (float)(scm & 0xFFu);
            const float m0 = dd.y * (float)(scm >> 8);
            const float sy = bk.sy0 + bk.sy1;
            const float t  = fmaf(d0 * bk.d, (float)d, acc);
            acc = fmaf(-m0, bk.d * sy, t);
        };
        int64_t b = jb;
#pragma unroll 1
        for (; b + 24 < nb; b += 32) {
            const uint4 v0 = gx::gx_ld_nt_u4<NT>(wrow + ((b +  0) << 4));
            const uint4 v1 = gx::gx_ld_nt_u4<NT>(wrow + ((b +  8) << 4));
            const uint4 v2 = gx::gx_ld_nt_u4<NT>(wrow + ((b + 16) << 4));
            const uint4 v3 = gx::gx_ld_nt_u4<NT>(wrow + ((b + 24) << 4));
            step_q4k(v0, b +  0);
            step_q4k(v1, b +  8);
            step_q4k(v2, b + 16);
            step_q4k(v3, b + 24);
        }
        for (; b < nb; b += 8) {
            step_q4k(gx::gx_ld_nt_u4<NT>(wrow + (b << 4)), b);
        }
        acc += __shfl_xor(acc, 1, 32);
        acc += __shfl_xor(acc, 2, 32);
        acc += __shfl_xor(acc, 4, 32);
        return acc;
    }

    int64_t b = jb;
#pragma unroll 1
    for (; b + 8 < nb; b += 16) {
        const V04BlkW bw0 = v04_load_blk_w<DM16, NT>(Wq, Wdm, row, b,     M, K);
        const V04BlkW bw1 = v04_load_blk_w<DM16, NT>(Wq, Wdm, row, b + 8, M, K);
        {
            const gxi::BlockQ8_1& bk0 = bq[b];
            const uint4 qx0 = *reinterpret_cast<const uint4*>(bk0.qs + 0);
            const uint4 qx1 = *reinterpret_cast<const uint4*>(bk0.qs + 16);
            acc = v04_dot_blk_step<DM16>(acc, bw0, qx0, qx1, bk0.d, bk0.sy0, bk0.sy1);
        }
        {
            const gxi::BlockQ8_1& bk1 = bq[b + 8];
            const uint4 qx0 = *reinterpret_cast<const uint4*>(bk1.qs + 0);
            const uint4 qx1 = *reinterpret_cast<const uint4*>(bk1.qs + 16);
            acc = v04_dot_blk_step<DM16>(acc, bw1, qx0, qx1, bk1.d, bk1.sy0, bk1.sy1);
        }
    }
    if (b < nb) {
        const V04BlkW bw = v04_load_blk_w<DM16, NT>(Wq, Wdm, row, b, M, K);
        const gxi::BlockQ8_1& bk = bq[b];
        const uint4 qx0 = *reinterpret_cast<const uint4*>(bk.qs + 0);
        const uint4 qx1 = *reinterpret_cast<const uint4*>(bk.qs + 16);
        acc = v04_dot_blk_step<DM16>(acc, bw, qx0, qx1, bk.d, bk.sy0, bk.sy1);
    }
    acc += __shfl_xor(acc, 1, 32);
    acc += __shfl_xor(acc, 2, 32);
    acc += __shfl_xor(acc, 4, 32);
    return acc;
}

// High-BW T=1 fused Gate+Up NT-streaming 8-lane-per-row sdot4 helper:
// reads `bq[b]` ONCE into registers and streams `Wg` + `Wu` concurrently via 128B-contiguous NT loads
// -> 2x fewer activation loads, 512 B/row weight MLP, 0 spills, 0-ULP bit-identical to WMMA!
template <int DM16, bool NT = true>
__device__ __forceinline__ void v04_row_gu_sdot4_t1_nt(
    const void* __restrict__ Wg, const void* __restrict__ Dg,
    const void* __restrict__ Wu, const void* __restrict__ Du,
    const gxi::BlockQ8_1* __restrict__ bq,
    int64_t row, int64_t M, int64_t K, int jb,
    float& out_g, float& out_u) {
    float acc_g = 0.0f;
    float acc_u = 0.0f;
    const int64_t nb = K >> 5;

    if constexpr (DM16 == 10) {
        if ((nb & 7) == 0) {
            const int8_t* wgr   = (const int8_t*)Wg + row * K;
            const int8_t* wur   = (const int8_t*)Wu + row * K;
            const uint16_t* dgr = (const uint16_t*)Dg + row * nb;
            const uint16_t* dur = (const uint16_t*)Du + row * nb;
            const int half  = jb & 1;
            const int k4    = jb >> 1;
            const int qoff  = half << 4;
            const int m_off = (half << 2) + k4;
#pragma unroll 1
            for (int64_t b0 = 0; b0 < nb; b0 += 8) {
                const int64_t boff = (b0 << 5) + (jb << 4);
                const uint4 cg0 = gx::gx_ld_nt_u4<NT>(wgr + boff +   0);
                const uint4 cg1 = gx::gx_ld_nt_u4<NT>(wgr + boff + 128);
                const uint4 cu0 = gx::gx_ld_nt_u4<NT>(wur + boff +   0);
                const uint4 cu1 = gx::gx_ld_nt_u4<NT>(wur + boff + 128);
                const gxi::BlockQ8_1& bk_lo = bq[b0 + k4];
                const gxi::BlockQ8_1& bk_hi = bq[b0 + 4 + k4];
                const uint4 qlo = *reinterpret_cast<const uint4*>(bk_lo.qs + qoff);
                const uint4 qhi = *reinterpret_cast<const uint4*>(bk_hi.qs + qoff);
                const float bd  = (half == 0) ? bk_lo.d : bk_hi.d;
                {
                    int pg_lo = gxi::sdot4((int)cg0.x, (int)qlo.x, 0);
                    pg_lo = gxi::sdot4((int)cg0.y, (int)qlo.y, pg_lo);
                    pg_lo = gxi::sdot4((int)cg0.z, (int)qlo.z, pg_lo);
                    pg_lo = gxi::sdot4((int)cg0.w, (int)qlo.w, pg_lo);
                    int pg_hi = gxi::sdot4((int)cg1.x, (int)qhi.x, 0);
                    pg_hi = gxi::sdot4((int)cg1.y, (int)qhi.y, pg_hi);
                    pg_hi = gxi::sdot4((int)cg1.z, (int)qhi.z, pg_hi);
                    pg_hi = gxi::sdot4((int)cg1.w, (int)qhi.w, pg_hi);
                    const int rg = __shfl_xor((half == 0) ? pg_hi : pg_lo, 1, 32);
                    const int dg = ((half == 0) ? pg_lo : pg_hi) + rg;
                    acc_g = fmaf(gxi::cmp_h2f(dgr[b0 + m_off]) * bd, (float)dg, acc_g);
                }
                {
                    int pu_lo = gxi::sdot4((int)cu0.x, (int)qlo.x, 0);
                    pu_lo = gxi::sdot4((int)cu0.y, (int)qlo.y, pu_lo);
                    pu_lo = gxi::sdot4((int)cu0.z, (int)qlo.z, pu_lo);
                    pu_lo = gxi::sdot4((int)cu0.w, (int)qlo.w, pu_lo);
                    int pu_hi = gxi::sdot4((int)cu1.x, (int)qhi.x, 0);
                    pu_hi = gxi::sdot4((int)cu1.y, (int)qhi.y, pu_hi);
                    pu_hi = gxi::sdot4((int)cu1.z, (int)qhi.z, pu_hi);
                    pu_hi = gxi::sdot4((int)cu1.w, (int)qhi.w, pu_hi);
                    const int ru = __shfl_xor((half == 0) ? pu_hi : pu_lo, 1, 32);
                    const int du = ((half == 0) ? pu_lo : pu_hi) + ru;
                    acc_u = fmaf(gxi::cmp_h2f(dur[b0 + m_off]) * bd, (float)du, acc_u);
                }
            }
            acc_g += __shfl_xor(acc_g, 2, 32);
            acc_g += __shfl_xor(acc_g, 4, 32);
            acc_g += __shfl_xor(acc_g, 1, 32);
            acc_u += __shfl_xor(acc_u, 2, 32);
            acc_u += __shfl_xor(acc_u, 4, 32);
            acc_u += __shfl_xor(acc_u, 1, 32);
            out_g = acc_g;
            out_u = acc_u;
            return;
        }
    } else if constexpr (DM16 == 12) {
        // 2-way hoisted fused Gate+Up Q4KSoA (4 x 128 B = 512 B NT in flight/row, reads bq once!)
        const int64_t nsb  = K >> 8;
        const size_t scm_b = gxi::q5k_scm_bytes(M, K);
        const uint8_t*  wgr   = (const uint8_t*)Wg + row * (K >> 1);
        const uint8_t*  wur   = (const uint8_t*)Wu + row * (K >> 1);
        const uint16_t* scmg  = (const uint16_t*)Dg + row * nb;
        const uint16_t* scmu  = (const uint16_t*)Du + row * nb;
        const uint32_t* ddg   = (const uint32_t*)((const uint8_t*)Dg + scm_b) + row * nsb;
        const uint32_t* ddu   = (const uint32_t*)((const uint8_t*)Du + scm_b) + row * nsb;
        auto step_gu_q4k = [&](const uint4& vg, const uint4& vu, int64_t bi) {
            const gxi::BlockQ8_1& bk = bq[bi];
            const uint4 qx0 = *reinterpret_cast<const uint4*>(bk.qs + 0);
            const uint4 qx1 = *reinterpret_cast<const uint4*>(bk.qs + 16);
            const float bd  = bk.d;
            const float bsy = bd * (bk.sy0 + bk.sy1);
            {
                int dg = gxi::sdot4((int)(vg.x & 0x0F0F0F0Fu), (int)qx0.x, 0);
                dg = gxi::sdot4((int)(vg.y & 0x0F0F0F0Fu), (int)qx0.y, dg);
                dg = gxi::sdot4((int)(vg.z & 0x0F0F0F0Fu), (int)qx0.z, dg);
                dg = gxi::sdot4((int)(vg.w & 0x0F0F0F0Fu), (int)qx0.w, dg);
                dg = gxi::sdot4((int)((vg.x >> 4) & 0x0F0F0F0Fu), (int)qx1.x, dg);
                dg = gxi::sdot4((int)((vg.y >> 4) & 0x0F0F0F0Fu), (int)qx1.y, dg);
                dg = gxi::sdot4((int)((vg.z >> 4) & 0x0F0F0F0Fu), (int)qx1.z, dg);
                dg = gxi::sdot4((int)((vg.w >> 4) & 0x0F0F0F0Fu), (int)qx1.w, dg);
                const uint16_t s = scmg[bi];
                const float2 dd  = gxi::cmp_h22f2(ddg[bi >> 3]);
                const float t    = fmaf((dd.x * (float)(s & 0xFFu)) * bd, (float)dg, acc_g);
                acc_g = fmaf(-(dd.y * (float)(s >> 8)), bsy, t);
            }
            {
                int du = gxi::sdot4((int)(vu.x & 0x0F0F0F0Fu), (int)qx0.x, 0);
                du = gxi::sdot4((int)(vu.y & 0x0F0F0F0Fu), (int)qx0.y, du);
                du = gxi::sdot4((int)(vu.z & 0x0F0F0F0Fu), (int)qx0.z, du);
                du = gxi::sdot4((int)(vu.w & 0x0F0F0F0Fu), (int)qx0.w, du);
                du = gxi::sdot4((int)((vu.x >> 4) & 0x0F0F0F0Fu), (int)qx1.x, du);
                du = gxi::sdot4((int)((vu.y >> 4) & 0x0F0F0F0Fu), (int)qx1.y, du);
                du = gxi::sdot4((int)((vu.z >> 4) & 0x0F0F0F0Fu), (int)qx1.z, du);
                du = gxi::sdot4((int)((vu.w >> 4) & 0x0F0F0F0Fu), (int)qx1.w, du);
                const uint16_t s = scmu[bi];
                const float2 dd  = gxi::cmp_h22f2(ddu[bi >> 3]);
                const float t    = fmaf((dd.x * (float)(s & 0xFFu)) * bd, (float)du, acc_u);
                acc_u = fmaf(-(dd.y * (float)(s >> 8)), bsy, t);
            }
        };
        int64_t b = jb;
#pragma unroll 1
        for (; b + 8 < nb; b += 16) {
            const uint4 vg0 = gx::gx_ld_nt_u4<NT>(wgr + ((b + 0) << 4));
            const uint4 vu0 = gx::gx_ld_nt_u4<NT>(wur + ((b + 0) << 4));
            const uint4 vg1 = gx::gx_ld_nt_u4<NT>(wgr + ((b + 8) << 4));
            const uint4 vu1 = gx::gx_ld_nt_u4<NT>(wur + ((b + 8) << 4));
            step_gu_q4k(vg0, vu0, b + 0);
            step_gu_q4k(vg1, vu1, b + 8);
        }
        if (b < nb) {
            const uint4 vg = gx::gx_ld_nt_u4<NT>(wgr + (b << 4));
            const uint4 vu = gx::gx_ld_nt_u4<NT>(wur + (b << 4));
            step_gu_q4k(vg, vu, b);
        }
        acc_g += __shfl_xor(acc_g, 1, 32);
        acc_g += __shfl_xor(acc_g, 2, 32);
        acc_g += __shfl_xor(acc_g, 4, 32);
        acc_u += __shfl_xor(acc_u, 1, 32);
        acc_u += __shfl_xor(acc_u, 2, 32);
        acc_u += __shfl_xor(acc_u, 4, 32);
        out_g = acc_g;
        out_u = acc_u;
        return;
    }

#pragma unroll 1
    for (int64_t b = jb; b < nb; b += 8) {
        const gxi::BlockQ8_1& bk = bq[b];
        const uint4 qx0 = *reinterpret_cast<const uint4*>(bk.qs + 0);
        const uint4 qx1 = *reinterpret_cast<const uint4*>(bk.qs + 16);
        const float bd  = bk.d;
        const float sy0 = bk.sy0;
        const float sy1 = bk.sy1;
        const V04BlkW bwg = v04_load_blk_w<DM16, NT>(Wg, Dg, row, b, M, K);
        const V04BlkW bwu = v04_load_blk_w<DM16, NT>(Wu, Du, row, b, M, K);
        acc_g = v04_dot_blk_step<DM16>(acc_g, bwg, qx0, qx1, bd, sy0, sy1);
        acc_u = v04_dot_blk_step<DM16>(acc_u, bwu, qx0, qx1, bd, sy0, sy1);
    }
    acc_g += __shfl_xor(acc_g, 1, 32);
    acc_g += __shfl_xor(acc_g, 2, 32);
    acc_g += __shfl_xor(acc_g, 4, 32);
    acc_u += __shfl_xor(acc_u, 1, 32);
    acc_u += __shfl_xor(acc_u, 2, 32);
    acc_u += __shfl_xor(acc_u, 4, 32);
    out_g = acc_g;
    out_u = acc_u;
}

// 8-lane-per-row `sdot4` helper for T = 1..3 (DM16 != 3):
// Exact `b = jb, jb+8, ...` chain + `shfl_xor(1) -> shfl_xor(2) -> shfl_xor(4)` reduction
// -> 0-ULP bit-identical to `v04_tile16_wmma_accum` + `v04_tree8`!
template <int DM16, int TB>
__device__ __forceinline__ void v04_row_sdot4_t13(
    const void* __restrict__ Wq, const void* __restrict__ Wdm,
    const gxi::BlockQ8_1* __restrict__ bq_t,
    int64_t row, int64_t M, int64_t K, int jb,
    float acc[TB]) {
    if constexpr (TB == 1) {
        acc[0] = v04_row_sdot4_t1_nt<DM16, true>(Wq, Wdm, bq_t, row, M, K, jb);
        return;
    }
#pragma unroll
    for (int t = 0; t < TB; ++t) acc[t] = 0.0f;
    const int64_t nb = K >> 5;
    for (int64_t b = jb; b < nb; b += 8) {
        const V04BlkW bw = v04_load_blk_w<DM16, false>(Wq, Wdm, row, b, M, K);
#pragma unroll
        for (int t = 0; t < TB; ++t) {
            const gxi::BlockQ8_1& bk = bq_t[(size_t)t * (size_t)nb + (size_t)b];
            const uint4 qx0 = *reinterpret_cast<const uint4*>(bk.qs + 0);
            const uint4 qx1 = *reinterpret_cast<const uint4*>(bk.qs + 16);
            acc[t] = v04_dot_blk_step<DM16>(acc[t], bw, qx0, qx1, bk.d, bk.sy0, bk.sy1);
        }
    }
#pragma unroll
    for (int t = 0; t < TB; ++t) {
        float v = acc[t];
        v += __shfl_xor(v, 1, 32);
        v += __shfl_xor(v, 2, 32);
        v += __shfl_xor(v, 4, 32);
        acc[t] = v;
    }
}

// High-BW T=1 2-row-per-8-lanes NT-streaming sdot4 helper (exact mirror of v04_row_gu_sdot4_t1_nt!):
// reads `bq[b]` ONCE into registers and streams BOTH `row0` and `row1` concurrently via 128B-contiguous
// NT loads -> 2x fewer activation loads (eliminates GL0 thrash on K=9984/19968!), 512 B/subgroup weight
// MLP, 0 B LDS, 0 spills, NO Split-K, 100% 0-ULP bit-identical to T=1 sdot4 and T>=2 WMMA!
template <int DM16, bool NT = true>
__device__ __forceinline__ void v04_row_sdot4_t1_nt_2r(
    const void* __restrict__ Wq, const void* __restrict__ Wdm,
    const gxi::BlockQ8_1* __restrict__ bq,
    int64_t row0, int64_t row1, int64_t M, int64_t K, int jb,
    float& out0, float& out1) {
    float acc0 = 0.0f;
    float acc1 = 0.0f;
    const int64_t nb = K >> 5;
    const int64_t r1 = (row1 < M) ? row1 : row0;  // branchless in-bounds guard (caller guards y[row1] write!)

    if constexpr (DM16 == 10) {
        if ((nb & 7) == 0) {
            const int8_t* w0r   = (const int8_t*)Wq + row0 * K;
            const int8_t* w1r   = (const int8_t*)Wq + r1 * K;
            const uint16_t* d0r = (const uint16_t*)Wdm + row0 * nb;
            const uint16_t* d1r = (const uint16_t*)Wdm + r1 * nb;
            const int half  = jb & 1;
            const int k4    = jb >> 1;
            const int qoff  = half << 4;
            const int m_off = (half << 2) + k4;
#pragma unroll 1
            for (int64_t b0 = 0; b0 < nb; b0 += 8) {
                const int64_t boff = (b0 << 5) + (jb << 4);
                const uint4 c0_lo = gx::gx_ld_nt_u4<NT>(w0r + boff +   0);
                const uint4 c0_hi = gx::gx_ld_nt_u4<NT>(w0r + boff + 128);
                const uint4 c1_lo = gx::gx_ld_nt_u4<NT>(w1r + boff +   0);
                const uint4 c1_hi = gx::gx_ld_nt_u4<NT>(w1r + boff + 128);
                const gxi::BlockQ8_1& bk_lo = bq[b0 + k4];
                const gxi::BlockQ8_1& bk_hi = bq[b0 + 4 + k4];
                const uint4 qlo = *reinterpret_cast<const uint4*>(bk_lo.qs + qoff);
                const uint4 qhi = *reinterpret_cast<const uint4*>(bk_hi.qs + qoff);
                const float bd  = (half == 0) ? bk_lo.d : bk_hi.d;
                {
                    int p_lo = gxi::sdot4((int)c0_lo.x, (int)qlo.x, 0);
                    p_lo = gxi::sdot4((int)c0_lo.y, (int)qlo.y, p_lo);
                    p_lo = gxi::sdot4((int)c0_lo.z, (int)qlo.z, p_lo);
                    p_lo = gxi::sdot4((int)c0_lo.w, (int)qlo.w, p_lo);
                    int p_hi = gxi::sdot4((int)c0_hi.x, (int)qhi.x, 0);
                    p_hi = gxi::sdot4((int)c0_hi.y, (int)qhi.y, p_hi);
                    p_hi = gxi::sdot4((int)c0_hi.z, (int)qhi.z, p_hi);
                    p_hi = gxi::sdot4((int)c0_hi.w, (int)qhi.w, p_hi);
                    const int r = __shfl_xor((half == 0) ? p_hi : p_lo, 1, 32);
                    const int d = ((half == 0) ? p_lo : p_hi) + r;
                    acc0 = fmaf(gxi::cmp_h2f(d0r[b0 + m_off]) * bd, (float)d, acc0);
                }
                {
                    int p_lo = gxi::sdot4((int)c1_lo.x, (int)qlo.x, 0);
                    p_lo = gxi::sdot4((int)c1_lo.y, (int)qlo.y, p_lo);
                    p_lo = gxi::sdot4((int)c1_lo.z, (int)qlo.z, p_lo);
                    p_lo = gxi::sdot4((int)c1_lo.w, (int)qlo.w, p_lo);
                    int p_hi = gxi::sdot4((int)c1_hi.x, (int)qhi.x, 0);
                    p_hi = gxi::sdot4((int)c1_hi.y, (int)qhi.y, p_hi);
                    p_hi = gxi::sdot4((int)c1_hi.z, (int)qhi.z, p_hi);
                    p_hi = gxi::sdot4((int)c1_hi.w, (int)qhi.w, p_hi);
                    const int r = __shfl_xor((half == 0) ? p_hi : p_lo, 1, 32);
                    const int d = ((half == 0) ? p_lo : p_hi) + r;
                    acc1 = fmaf(gxi::cmp_h2f(d1r[b0 + m_off]) * bd, (float)d, acc1);
                }
            }
            acc0 += __shfl_xor(acc0, 2, 32);
            acc0 += __shfl_xor(acc0, 4, 32);
            acc0 += __shfl_xor(acc0, 1, 32);
            acc1 += __shfl_xor(acc1, 2, 32);
            acc1 += __shfl_xor(acc1, 4, 32);
            acc1 += __shfl_xor(acc1, 1, 32);
            out0 = acc0;
            out1 = acc1;
            return;
        }
    } else if constexpr (DM16 == 12) {
        // 2-way hoisted 2-row Q4KSoA (4 x 128 B = 512 B NT in flight/subgroup, reads bq once!)
        const int64_t nsb  = K >> 8;
        const size_t scm_b = gxi::q5k_scm_bytes(M, K);
        const uint8_t*  w0r  = (const uint8_t*)Wq + row0 * (K >> 1);
        const uint8_t*  w1r  = (const uint8_t*)Wq + r1 * (K >> 1);
        const uint16_t* scm0 = (const uint16_t*)Wdm + row0 * nb;
        const uint16_t* scm1 = (const uint16_t*)Wdm + r1 * nb;
        const uint32_t* dd0  = (const uint32_t*)((const uint8_t*)Wdm + scm_b) + row0 * nsb;
        const uint32_t* dd1  = (const uint32_t*)((const uint8_t*)Wdm + scm_b) + r1 * nsb;
        auto step_2r_q4k = [&](const uint4& v0, const uint4& v1, int64_t bi) {
            const gxi::BlockQ8_1& bk = bq[bi];
            const uint4 qx0 = *reinterpret_cast<const uint4*>(bk.qs + 0);
            const uint4 qx1 = *reinterpret_cast<const uint4*>(bk.qs + 16);
            const float bd  = bk.d;
            const float bsy = bd * (bk.sy0 + bk.sy1);
            {
                int d = gxi::sdot4((int)(v0.x & 0x0F0F0F0Fu), (int)qx0.x, 0);
                d = gxi::sdot4((int)(v0.y & 0x0F0F0F0Fu), (int)qx0.y, d);
                d = gxi::sdot4((int)(v0.z & 0x0F0F0F0Fu), (int)qx0.z, d);
                d = gxi::sdot4((int)(v0.w & 0x0F0F0F0Fu), (int)qx0.w, d);
                d = gxi::sdot4((int)((v0.x >> 4) & 0x0F0F0F0Fu), (int)qx1.x, d);
                d = gxi::sdot4((int)((v0.y >> 4) & 0x0F0F0F0Fu), (int)qx1.y, d);
                d = gxi::sdot4((int)((v0.z >> 4) & 0x0F0F0F0Fu), (int)qx1.z, d);
                d = gxi::sdot4((int)((v0.w >> 4) & 0x0F0F0F0Fu), (int)qx1.w, d);
                const uint16_t s = scm0[bi];
                const float2 dd  = gxi::cmp_h22f2(dd0[bi >> 3]);
                const float t    = fmaf((dd.x * (float)(s & 0xFFu)) * bd, (float)d, acc0);
                acc0 = fmaf(-(dd.y * (float)(s >> 8)), bsy, t);
            }
            {
                int d = gxi::sdot4((int)(v1.x & 0x0F0F0F0Fu), (int)qx0.x, 0);
                d = gxi::sdot4((int)(v1.y & 0x0F0F0F0Fu), (int)qx0.y, d);
                d = gxi::sdot4((int)(v1.z & 0x0F0F0F0Fu), (int)qx0.z, d);
                d = gxi::sdot4((int)(v1.w & 0x0F0F0F0Fu), (int)qx0.w, d);
                d = gxi::sdot4((int)((v1.x >> 4) & 0x0F0F0F0Fu), (int)qx1.x, d);
                d = gxi::sdot4((int)((v1.y >> 4) & 0x0F0F0F0Fu), (int)qx1.y, d);
                d = gxi::sdot4((int)((v1.z >> 4) & 0x0F0F0F0Fu), (int)qx1.z, d);
                d = gxi::sdot4((int)((v1.w >> 4) & 0x0F0F0F0Fu), (int)qx1.w, d);
                const uint16_t s = scm1[bi];
                const float2 dd  = gxi::cmp_h22f2(dd1[bi >> 3]);
                const float t    = fmaf((dd.x * (float)(s & 0xFFu)) * bd, (float)d, acc1);
                acc1 = fmaf(-(dd.y * (float)(s >> 8)), bsy, t);
            }
        };
        int64_t b = jb;
#pragma unroll 1
        for (; b + 8 < nb; b += 16) {
            const uint4 v0a = gx::gx_ld_nt_u4<NT>(w0r + ((b + 0) << 4));
            const uint4 v1a = gx::gx_ld_nt_u4<NT>(w1r + ((b + 0) << 4));
            const uint4 v0b = gx::gx_ld_nt_u4<NT>(w0r + ((b + 8) << 4));
            const uint4 v1b = gx::gx_ld_nt_u4<NT>(w1r + ((b + 8) << 4));
            step_2r_q4k(v0a, v1a, b + 0);
            step_2r_q4k(v0b, v1b, b + 8);
        }
        if (b < nb) {
            const uint4 v0 = gx::gx_ld_nt_u4<NT>(w0r + (b << 4));
            const uint4 v1 = gx::gx_ld_nt_u4<NT>(w1r + (b << 4));
            step_2r_q4k(v0, v1, b);
        }
        acc0 += __shfl_xor(acc0, 1, 32);
        acc0 += __shfl_xor(acc0, 2, 32);
        acc0 += __shfl_xor(acc0, 4, 32);
        acc1 += __shfl_xor(acc1, 1, 32);
        acc1 += __shfl_xor(acc1, 2, 32);
        acc1 += __shfl_xor(acc1, 4, 32);
        out0 = acc0;
        out1 = acc1;
        return;
    }

#pragma unroll 1
    for (int64_t b = jb; b < nb; b += 8) {
        const gxi::BlockQ8_1& bk = bq[b];
        const uint4 qx0 = *reinterpret_cast<const uint4*>(bk.qs + 0);
        const uint4 qx1 = *reinterpret_cast<const uint4*>(bk.qs + 16);
        const float bd  = bk.d;
        const float sy0 = bk.sy0;
        const float sy1 = bk.sy1;
        const V04BlkW bw0 = v04_load_blk_w<DM16, NT>(Wq, Wdm, row0, b, M, K);
        const V04BlkW bw1 = v04_load_blk_w<DM16, NT>(Wq, Wdm, r1,   b, M, K);
        acc0 = v04_dot_blk_step<DM16>(acc0, bw0, qx0, qx1, bd, sy0, sy1);
        acc1 = v04_dot_blk_step<DM16>(acc1, bw1, qx0, qx1, bd, sy0, sy1);
    }
    acc0 += __shfl_xor(acc0, 1, 32);
    acc0 += __shfl_xor(acc0, 2, 32);
    acc0 += __shfl_xor(acc0, 4, 32);
    acc1 += __shfl_xor(acc1, 1, 32);
    acc1 += __shfl_xor(acc1, 2, 32);
    acc1 += __shfl_xor(acc1, 4, 32);
    out0 = acc0;
    out1 = acc1;
}

// High-BW T=1 NT-streaming 16-row/block (128 threads = 4 waves, 0 B LDS, 0 spills, GX_KACQ())
// Opt-out 1-row/8-lanes fallback (`GX_V04_T1_2R_BLK=0`); 0-ULP vs WMMA!
template <int DM16, bool NT = true>
__global__ void __launch_bounds__(128, 8)
k_v04_i8mat_sdot4_t1_nt(const void* __restrict__ Wq, const void* __restrict__ Wdm,
                        const gxi::BlockQ8_1* __restrict__ bq,
                        float* __restrict__ y, int64_t M, int64_t K) {
    GX_KACQ();
    const int tid    = (int)threadIdx.x;
    const int wid    = tid >> 5;   // 0..3
    const int lane   = tid & 31;
    const int r_in_w = lane >> 3;  // 0..3 (4 rows/wave = 16 rows/block, 0 B LDS!)
    const int jb     = lane & 7;   // 0..7
    const int64_t row = (int64_t)blockIdx.x * 16 + (int64_t)(wid * 4 + r_in_w);
    if (row >= M) return;
    const float val = v04_row_sdot4_t1_nt<DM16, NT>(Wq, Wdm, bq, row, M, K, jb);
    if (jb == 0) y[row] = val;
}

// High-BW T=1 NT-streaming 2-row/8-lanes GEMV, 32 threads = 1 Wave32 = 8 rows/CTA (0 B LDS, 0 spills, GX_KACQ())
// Default for M < 12288 (e.g. M = 6656 -> 832 CTAs = 8.67 CTAs/CU, 2x fewer bq loads, NO Split-K, 0-ULP!).
template <int DM16, bool NT = true>
__global__ void __launch_bounds__(32, 16)
k_v04_i8mat_sdot4_t1_nt_2r_b32(const void* __restrict__ Wq, const void* __restrict__ Wdm,
                               const gxi::BlockQ8_1* __restrict__ bq,
                               float* __restrict__ y, int64_t M, int64_t K) {
    GX_KACQ();
    const int lane   = (int)threadIdx.x;  // 0..31 (1 Wave32 = 8 rows/CTA, 2 rows/8-lanes!)
    const int r_in_w = lane >> 3;         // 0..3
    const int jb     = lane & 7;          // 0..7
    const int64_t row0 = (int64_t)blockIdx.x * 8 + (int64_t)(r_in_w * 2);
    if (row0 >= M) return;
    const int64_t row1 = row0 + 1;
    float v0 = 0.0f, v1 = 0.0f;
    v04_row_sdot4_t1_nt_2r<DM16, NT>(Wq, Wdm, bq, row0, row1, M, K, jb, v0, v1);
    if (jb == 0) {
        y[row0] = v0;
        if (row1 < M) y[row1] = v1;
    }
}

// High-BW T=1 NT-streaming 2-row/8-lanes GEMV, 64 threads = 2 Wave32 = 16 rows/CTA (0 B LDS, 0 spills, GX_KACQ())
// Default for M >= 12288 (and A/B-selectable via GX_V04_T1_2R_BLK=64); NO Split-K, 0-ULP!
template <int DM16, bool NT = true>
__global__ void __launch_bounds__(64, 8)
k_v04_i8mat_sdot4_t1_nt_2r_b64(const void* __restrict__ Wq, const void* __restrict__ Wdm,
                               const gxi::BlockQ8_1* __restrict__ bq,
                               float* __restrict__ y, int64_t M, int64_t K) {
    GX_KACQ();
    const int tid    = (int)threadIdx.x;  // 0..63 (2 Wave32 = 16 rows/CTA, 2 rows/8-lanes!)
    const int wid    = tid >> 5;          // 0..1
    const int lane   = tid & 31;          // 0..31
    const int r_in_w = lane >> 3;         // 0..3
    const int jb     = lane & 7;          // 0..7
    const int64_t row0 = (int64_t)blockIdx.x * 16 + (int64_t)((wid * 4 + r_in_w) * 2);
    if (row0 >= M) return;
    const int64_t row1 = row0 + 1;
    float v0 = 0.0f, v1 = 0.0f;
    v04_row_sdot4_t1_nt_2r<DM16, NT>(Wq, Wdm, bq, row0, row1, M, K, jb, v0, v1);
    if (jb == 0) {
        y[row0] = v0;
        if (row1 < M) y[row1] = v1;
    }
}

// ----------------------------------------------------------------------------
// Kernel 2A.1: Unified 8-Wave x 16-Row WMMA Dense GEMM (T = 4..128; also T=1..128 for Q2SoA!)
//   CT = 1: 8 KiB LDS (4 WGs/CU), NC = 16
//   CT = 2: 16 KiB LDS (4 WGs/CU), NC = 32, tiled along blockIdx.y for T = 33..128
// ----------------------------------------------------------------------------
template <int DM16, int CT, bool DEDUP = false>
__global__ void __launch_bounds__(256, 4)
k_v04_i8mat_wmma(const void* __restrict__ Wq, const void* __restrict__ Wdm,
                 const gxi::BlockQ8_1* __restrict__ bq_t, const float* __restrict__ x_t,
                 float* __restrict__ y, int64_t M, int64_t K, int64_t ystride, int T) {
    GX_KACQ();
    static_assert(CT == 1 || CT == 2, "k_v04_i8mat_wmma supports CT in {1, 2}");
    constexpr int NC = 16 * CT;
    alignas(16) __shared__ float V[8][16][NC];

    const int tid  = (int)threadIdx.x;
    const int jb   = tid >> 5;
    const int lane = tid & 31;
    const int l16  = lane & 15;
    const int hi   = lane >> 4;
    const int64_t row0 = (int64_t)blockIdx.x * 16;
    const int t0   = (int)blockIdx.y * NC;
    const int nc   = (T - t0 < NC) ? (T - t0) : NC;
    if (nc <= 0 || row0 >= M) return;

    const gxi::BlockQ8_1* bq_tile = (bq_t != nullptr) ? (bq_t + (size_t)t0 * (size_t)(K >> 5)) : nullptr;
    const float* x_tile = (x_t != nullptr) ? (x_t + (size_t)t0 * (size_t)K) : nullptr;

    float acc[CT][8];
    v04_tile16_wmma_accum<DM16, CT, DEDUP>(Wq, Wdm, bq_tile, x_tile, row0, M, K, nc, jb, l16, hi, V, acc);

#pragma unroll
    for (int t = 0; t < CT; ++t) {
#pragma unroll
        for (int i = 0; i < 8; ++i) V[jb][2 * i + hi][t * 16 + l16] = acc[t][i];
    }
    v04_lds_barrier();

    for (int e = tid; e < 16 * NC; e += 256) {
        const int mr = e / NC;
        const int c  = e - mr * NC;
        if (c < nc && row0 + mr < M) {
            y[(size_t)(t0 + c) * (size_t)ystride + (size_t)(row0 + mr)] = v04_tree8(
                V[0][mr][c], V[1][mr][c], V[2][mr][c], V[3][mr][c],
                V[4][mr][c], V[5][mr][c], V[6][mr][c], V[7][mr][c]);
        }
    }
}

// ----------------------------------------------------------------------------
// Kernel 2A.2: Exact 0-ULP-Matching T = 1..3 8-Lane-Per-Row sdot4 Helper
//   (For DM16 == 3 Q2SoA, uses register-direct 16-row f16 WMMA matching CT=1/2 bit-for-bit!)
// ----------------------------------------------------------------------------
template <int DM16, int TB>
__global__ void __launch_bounds__(256, 4)
k_v04_i8mat_sdot4_t13(const void* __restrict__ Wq, const void* __restrict__ Wdm,
                      const gxi::BlockQ8_1* __restrict__ bq_t, const float* __restrict__ x_t,
                      float* __restrict__ y, int64_t M, int64_t K, int64_t ystride) {
    GX_KACQ();
    static_assert(TB >= 1 && TB <= 3, "k_v04_i8mat_sdot4_t13 expects TB in 1..3");
    if constexpr (DM16 == 3) {
        // Canonical Q2SoA f16 WMMA (exact same 8-wave tree as k_v04_i8mat_wmma<3, CT>!)
        __shared__ float V[8][16][16];
        const int tid  = (int)threadIdx.x;
        const int jb   = tid >> 5;
        const int lane = tid & 31;
        const int l16  = lane & 15;
        const int hi   = lane >> 4;
        const int64_t row0 = (int64_t)blockIdx.x * 16;
        if (row0 >= M) return;
        float acc[1][8];
        v04_tile16_wmma_accum<3, 1>(Wq, Wdm, bq_t, x_t, row0, M, K, TB, jb, l16, hi, V, acc);
#pragma unroll
        for (int i = 0; i < 8; ++i) V[jb][2 * i + hi][l16] = acc[0][i];
        v04_lds_barrier();
        if (tid < 16 * TB) {
            const int mr = tid / TB;
            const int c  = tid - mr * TB;
            if (row0 + mr < M) {
                y[(size_t)c * (size_t)ystride + (size_t)(row0 + mr)] = v04_tree8(
                    V[0][mr][c], V[1][mr][c], V[2][mr][c], V[3][mr][c],
                    V[4][mr][c], V[5][mr][c], V[6][mr][c], V[7][mr][c]);
            }
        }
    } else {
        (void)x_t;
        const int tid    = (int)threadIdx.x;
        const int wid    = tid >> 5;
        const int lane   = tid & 31;
        const int r_in_w = lane >> 3;  // 0..3 (4 rows/wave = 32 rows/block, 0 B LDS!)
        const int jb     = lane & 7;   // 0..7
        const int64_t row = (int64_t)blockIdx.x * 32 + (int64_t)(wid * 4 + r_in_w);
        if (row >= M) return;
        float acc[TB];
        v04_row_sdot4_t13<DM16, TB>(Wq, Wdm, bq_t, row, M, K, jb, acc);
        if (jb == 0) {
#pragma unroll
            for (int t = 0; t < TB; ++t) y[(size_t)t * (size_t)ystride + (size_t)row] = acc[t];
        }
    }
}

// ============================================================================
// 3. Part 2A Fused Sublayer Kernels (0 Extra Launches!)
// ============================================================================

// ----------------------------------------------------------------------------
// 3.1 Fused GDN `qkv8 + agate8` WMMA (1 launch) + Exact `conv + alpha/beta`
// ----------------------------------------------------------------------------
template <typename Spec, int DM16, int CT, bool DEDUP = true>
__global__ void __launch_bounds__(256, 4)
k_v04_gdn_qkv_gate_wmma(const void* __restrict__ qkv_q, const void* __restrict__ qkv_dm,
                        const void* __restrict__ gate_q, const void* __restrict__ gate_dm,
                        const gxi::BlockQ8_1* __restrict__ bq_t, const float* __restrict__ x_t,
                        float* __restrict__ qkv_out, float* __restrict__ gate_out, int T) {
    GX_KACQ();
    static_assert(CT == 1 || CT == 2, "k_v04_gdn_qkv_gate_wmma supports CT in {1, 2}");
    static constexpr int64_t kQkvM  = Spec::kGdnQkvLoc;
    static constexpr int64_t kGateM = Spec::kGdnGateLoc;
    static constexpr int64_t kEmbd  = Spec::kEmbd;
    static constexpr int kQkvBlks   = (int)((kQkvM + 15) / 16);
    constexpr int NC = 16 * CT;
    alignas(16) __shared__ float V[8][16][NC];

    const int tid  = (int)threadIdx.x;
    const int jb   = tid >> 5;
    const int lane = tid & 31;
    const int l16  = lane & 15;
    const int hi   = lane >> 4;
    const int bx   = (int)blockIdx.x;
    const int t0   = (int)blockIdx.y * NC;
    const int nc   = (T - t0 < NC) ? (T - t0) : NC;
    if (nc <= 0) return;

    const bool is_qkv  = (bx < kQkvBlks);
    const void* Wq     = is_qkv ? qkv_q  : gate_q;
    const void* Wdm    = is_qkv ? qkv_dm : gate_dm;
    const int64_t M    = is_qkv ? kQkvM  : kGateM;
    const int64_t row0 = (int64_t)(is_qkv ? bx : (bx - kQkvBlks)) * 16;
    float* dst         = is_qkv ? qkv_out : gate_out;
    if (row0 >= M) return;

    const gxi::BlockQ8_1* bq_tile = (bq_t != nullptr) ? (bq_t + (size_t)t0 * (size_t)(kEmbd >> 5)) : nullptr;
    const float* x_tile = (x_t != nullptr) ? (x_t + (size_t)t0 * (size_t)kEmbd) : nullptr;

    float acc[CT][8];
    v04_tile16_wmma_accum<DM16, CT, DEDUP>(Wq, Wdm, bq_tile, x_tile, row0, M, kEmbd, nc, jb, l16, hi, V, acc);

#pragma unroll
    for (int t = 0; t < CT; ++t) {
#pragma unroll
        for (int i = 0; i < 8; ++i) V[jb][2 * i + hi][t * 16 + l16] = acc[t][i];
    }
    v04_lds_barrier();

    for (int e = tid; e < 16 * NC; e += 256) {
        const int mr = e / NC;
        const int c  = e - mr * NC;
        if (c < nc && row0 + mr < M) {
            dst[(size_t)(t0 + c) * (size_t)M + (size_t)(row0 + mr)] = v04_tree8(
                V[0][mr][c], V[1][mr][c], V[2][mr][c], V[3][mr][c],
                V[4][mr][c], V[5][mr][c], V[6][mr][c], V[7][mr][c]);
        }
    }
}

template <typename Spec, int DM16, int TB>
__global__ void __launch_bounds__(256, 4)
k_v04_gdn_qkv_gate_sdot4_t13(const void* __restrict__ qkv_q, const void* __restrict__ qkv_dm,
                             const void* __restrict__ gate_q, const void* __restrict__ gate_dm,
                             const gxi::BlockQ8_1* __restrict__ bq_t, const float* __restrict__ x_t,
                             float* __restrict__ qkv_out, float* __restrict__ gate_out) {
    GX_KACQ();
    static_assert(TB >= 1 && TB <= 3, "k_v04_gdn_qkv_gate_sdot4_t13 expects TB in 1..3");
    static constexpr int64_t kQkvM  = Spec::kGdnQkvLoc;
    static constexpr int64_t kGateM = Spec::kGdnGateLoc;
    static constexpr int64_t kEmbd  = Spec::kEmbd;
    const int tid = (int)threadIdx.x;
    const int bx  = (int)blockIdx.x;

    if constexpr (DM16 == 3) {
        static constexpr int kQkvBlks = (int)((kQkvM + 15) / 16);
        const bool is_qkv  = (bx < kQkvBlks);
        const void* Wq     = is_qkv ? qkv_q : gate_q;
        const int64_t M    = is_qkv ? kQkvM : kGateM;
        const int64_t row0 = (int64_t)(is_qkv ? bx : (bx - kQkvBlks)) * 16;
        float* dst         = is_qkv ? qkv_out : gate_out;
        if (row0 >= M) return;
        __shared__ float V[8][16][16];
        const int jb = tid >> 5, lane = tid & 31, l16 = lane & 15, hi = lane >> 4;
        float acc[1][8];
        v04_tile16_wmma_accum<3, 1>(Wq, nullptr, bq_t, x_t, row0, M, kEmbd, TB, jb, l16, hi, V, acc);
#pragma unroll
        for (int i = 0; i < 8; ++i) V[jb][2 * i + hi][l16] = acc[0][i];
        v04_lds_barrier();
        if (tid < 16 * TB) {
            const int mr = tid / TB, c = tid - mr * TB;
            if (row0 + mr < M) {
                dst[(size_t)c * (size_t)M + (size_t)(row0 + mr)] = v04_tree8(
                    V[0][mr][c], V[1][mr][c], V[2][mr][c], V[3][mr][c],
                    V[4][mr][c], V[5][mr][c], V[6][mr][c], V[7][mr][c]);
            }
        }
    } else {
        (void)x_t;
        static constexpr int kQkvBlks = (int)((kQkvM + 31) / 32);
        const bool is_qkv  = (bx < kQkvBlks);
        const void* Wq     = is_qkv ? qkv_q  : gate_q;
        const void* Wdm    = is_qkv ? qkv_dm : gate_dm;
        const int64_t M    = is_qkv ? kQkvM  : kGateM;
        float* dst         = is_qkv ? qkv_out : gate_out;
        const int wid = tid >> 5, lane = tid & 31;
        const int64_t row = (int64_t)(is_qkv ? bx : (bx - kQkvBlks)) * 32 + (int64_t)(wid * 4 + (lane >> 3));
        if (row >= M) return;
        float acc[TB];
        v04_row_sdot4_t13<DM16, TB>(Wq, Wdm, bq_t, row, M, kEmbd, lane & 7, acc);
        if ((lane & 7) == 0) {
#pragma unroll
            for (int t = 0; t < TB; ++t) dst[(size_t)t * (size_t)M + (size_t)row] = acc[t];
        }
    }
}

// Locked 4-tap conv4_dot_exact + parallel alpha/beta for any T = 1..128 (0-ULP across T!).
template <typename Spec>
__global__ void __launch_bounds__(256, 4)
k_v04_gdn_conv_ab_v04(gx::tp2::Args P, int T,
                      const float* __restrict__ mixed_t,
                      const float* __restrict__ qkv_t,
                      float* __restrict__ y_t,
                      float* __restrict__ bo_t) {
    GX_KACQ();
    static constexpr int kConvBlks = (Spec::kGdnQkvLoc + 255) / 256;
    static constexpr int HD = Spec::kGdnHeadDim;
    const int bx  = (int)blockIdx.x;
    const int tid = (int)threadIdx.x;

    if (bx >= kConvBlks) {
        const int lv = bx - kConvBlks;
        if (lv >= Spec::kLocVHeads) return;
        const int is_b = tid >> 7;   // 0 = alpha, 1 = beta
        const int lt   = tid & 127;  // 0..127
        const uint16_t* wrow = (const uint16_t*)(is_b ? P.lay[0].beta : P.lay[0].alpha) +
                               (size_t)lv * (size_t)Spec::kEmbd;
        const float* av = (const float*)P.lay[0].ssm_a;
        const float* dv = (const float*)P.lay[0].dt;
        __shared__ float sm[2][128];
        __shared__ float res[2];
        for (int t = 0; t < T; ++t) {
            const float* mixt = mixed_t + (size_t)t * (size_t)Spec::kEmbd;
            float s = 0.0f;
            for (int it = 0; it < Spec::kGdnAbIters4; ++it) {
                const int i = it * (4 * HD) + lt;
                const uint16_t w0 = wrow[i + 0 * HD];
                const uint16_t w1 = wrow[i + 1 * HD];
                const uint16_t w2 = wrow[i + 2 * HD];
                const uint16_t w3 = wrow[i + 3 * HD];
                s = fmaf(gx::tp2::bf2f(w0), mixt[i + 0 * HD], s);
                s = fmaf(gx::tp2::bf2f(w1), mixt[i + 1 * HD], s);
                s = fmaf(gx::tp2::bf2f(w2), mixt[i + 2 * HD], s);
                s = fmaf(gx::tp2::bf2f(w3), mixt[i + 3 * HD], s);
            }
            sm[is_b][lt] = s;
            v04_lds_barrier();
            if (lt < 32) {
                float x = (sm[is_b][lt] + sm[is_b][lt + 64]) + (sm[is_b][lt + 32] + sm[is_b][lt + 96]);
                x += __shfl_down(x, 16, 32);
                x += __shfl_down(x,  8, 32);
                x += __shfl_down(x,  4, 32);
                x += __shfl_down(x,  2, 32);
                x += __shfl_down(x,  1, 32);
                if (lt == 0) res[is_b] = x;
            }
            v04_lds_barrier();
            if (tid == 0) {
                const float v = res[0] + dv[lv];
                const float sp = (v > 20.0f) ? v : __logf(1.0f + __expf(v));
                bo_t[(size_t)t * (size_t)Spec::kEmbd + (size_t)lv] = gx::tp2::sigm_f(res[1]);
                bo_t[(size_t)t * (size_t)Spec::kEmbd + (size_t)Spec::kLocVHeads + (size_t)lv] = sp * av[lv];
            }
            if (t + 1 < T) v04_lds_barrier();
        }
        return;
    }

    const int c = bx * 256 + tid;
    if (c >= Spec::kGdnQkvLoc) return;
    const float* w = (const float*)P.lay[0].conv + (size_t)c * 4u;
    const float w0 = w[0], w1 = w[1], w2 = w[2], w3 = w[3];
    float* h = P.conv_st + (size_t)c * 4u;
    float h0 = h[0], h1 = h[1], h2 = h[2];
    for (int t = 0; t < T; ++t) {
        const float x = qkv_t[(size_t)t * (size_t)Spec::kGdnQkvLoc + (size_t)c];
        const float s = v04_conv4_dot_exact(w0, h0, w1, h1, w2, h2, w3, x);
        h0 = h1; h1 = h2; h2 = x;
        y_t[(size_t)t * (size_t)Spec::kGdnQkvLoc + (size_t)c] = gx::tp2::silu_f(s);
    }
    h[0] = h0; h[1] = h1; h[2] = h2;
}

// ----------------------------------------------------------------------------
// 3.1b v0.5.1 Track R3 (`D59` Fix): 1-Launch Fused GDN `qkv8 + agate8 + conv1d + SiLU + alpha/beta`
//      - Parameterized on `Spec::*`: supports BOTH `kEmbd == 2048` (35B) AND `kEmbd == 2560` (QFN).
//      - Supports BOTH linear (`d_dyntree == nullptr`) AND branched `DynTreeMeta` (`d_dyntree != nullptr`).
//      - Zero global round-trip on `qkv -> conv`: each QKV 16-row CTA owns all `eff_T` token outputs
//        for channels `[row0, row0 + 16)` in LDS `raw_qkv[16][NC + 1]` and computes depthwise 4-tap
//        `v04_conv4_dot_exact` (GUARDRAILS §3.10) + SiLU directly in its epilogue!
//      - `+ Spec::kLocVHeads` extra blocks in the SAME launch compute `alpha/beta` (`bo_t`) from `mixed_t`.
//      - `0` grid barriers, `0` spills, `<= 18.5 KiB` LDS (`CT=1`: `9.3 KiB`, `CT=2`: `18.5 KiB`).
// ----------------------------------------------------------------------------
template <typename Spec, int DM16, bool DEDUP = true, int CT = 1>
__global__ void __launch_bounds__(256, (CT == 1) ? 4 : 2)
k_v04_gdn_qkv_gate_conv_ab_wmma(
    gx::tp2::Args P,
    const void* __restrict__ qkv_q, const void* __restrict__ qkv_dm,
    const void* __restrict__ gate_q, const void* __restrict__ gate_dm,
    const gxi::BlockQ8_1* __restrict__ bq_t,
    const float* __restrict__ mixed_t,
    float* __restrict__ qkv_out,
    float* __restrict__ y_out,
    float* __restrict__ gate_out,
    float* __restrict__ bo_t,
    int T,
    const gx::v045::DynTreeMeta* __restrict__ d_dyntree,
    int update_conv_st) {
    GX_KACQ();
    static_assert(CT == 1 || CT == 2, "k_v04_gdn_qkv_gate_conv_ab_wmma supports CT in {1, 2}");
    static constexpr int64_t kQkvM  = Spec::kGdnQkvLoc;
    static constexpr int64_t kGateM = Spec::kGdnGateLoc;
    static constexpr int64_t kEmbd  = Spec::kEmbd;
    static constexpr int kQkvBlks   = (int)((kQkvM + 15) / 16);
    static constexpr int kGateBlks  = (int)((kGateM + 15) / 16);
    static constexpr int HD         = Spec::kGdnHeadDim;
    constexpr int NC = 16 * CT;

    const int eff_T_raw = (d_dyntree != nullptr) ? d_dyntree->B : T;
    const int eff_T = (eff_T_raw < NC) ? eff_T_raw : NC;
    if (eff_T <= 0) return;

    alignas(16) __shared__ union {
        struct {
            float V[8][16][NC];         // 8,192 B (CT=1) / 16,384 B (CT=2)
            float raw_qkv[16][NC + 1];  // 1,088 B (CT=1) /  2,112 B (CT=2), 0-conflict stride
        } w;
        struct {
            float sm[2][128];           // 1,024 B
            float res[2];               //     8 B
        } ab;
    } lds;

    const int tid = (int)threadIdx.x;
    const int bx  = (int)blockIdx.x;

    // Last `Spec::kLocVHeads` blocks compute exact `alpha/beta` (`bo_t`) matching `k_v04_gdn_conv_ab_v04`
    // and `k_gdn_conv_ab_dyntree_v045` at 0-ULP!
    if (bx >= kQkvBlks + kGateBlks) {
        const int lv = bx - (kQkvBlks + kGateBlks);
        if (lv >= Spec::kLocVHeads) return;
        const int is_b = tid >> 7;   // 0 = alpha, 1 = beta
        const int lt   = tid & 127;  // 0..127
        const uint16_t* wrow = (const uint16_t*)(is_b ? P.lay[0].beta : P.lay[0].alpha) +
                               (size_t)lv * (size_t)kEmbd;
        const float* av = (const float*)P.lay[0].ssm_a;
        const float* dv = (const float*)P.lay[0].dt;
        for (int t = 0; t < eff_T; ++t) {
            const float* mixt = mixed_t + (size_t)t * (size_t)kEmbd;
            float s = 0.0f;
            for (int it = 0; it < Spec::kGdnAbIters4; ++it) {
                const int i = it * (4 * HD) + lt;
                const uint16_t w0 = wrow[i + 0 * HD];
                const uint16_t w1 = wrow[i + 1 * HD];
                const uint16_t w2 = wrow[i + 2 * HD];
                const uint16_t w3 = wrow[i + 3 * HD];
                s = fmaf(gx::tp2::bf2f(w0), mixt[i + 0 * HD], s);
                s = fmaf(gx::tp2::bf2f(w1), mixt[i + 1 * HD], s);
                s = fmaf(gx::tp2::bf2f(w2), mixt[i + 2 * HD], s);
                s = fmaf(gx::tp2::bf2f(w3), mixt[i + 3 * HD], s);
            }
            lds.ab.sm[is_b][lt] = s;
            v04_lds_barrier();
            if (lt < 32) {
                float x = (lds.ab.sm[is_b][lt] + lds.ab.sm[is_b][lt + 64]) +
                          (lds.ab.sm[is_b][lt + 32] + lds.ab.sm[is_b][lt + 96]);
                x += __shfl_down(x, 16, 32);
                x += __shfl_down(x,  8, 32);
                x += __shfl_down(x,  4, 32);
                x += __shfl_down(x,  2, 32);
                x += __shfl_down(x,  1, 32);
                if (lt == 0) lds.ab.res[is_b] = x;
            }
            v04_lds_barrier();
            if (tid == 0) {
                const float v = lds.ab.res[0] + dv[lv];
                const float sp = (v > 20.0f) ? v : __logf(1.0f + __expf(v));
                bo_t[(size_t)t * (size_t)kEmbd + (size_t)lv] = gx::tp2::sigm_f(lds.ab.res[1]);
                bo_t[(size_t)t * (size_t)kEmbd + (size_t)Spec::kLocVHeads + (size_t)lv] =
                    sp * av[lv];
            }
            if (t + 1 < eff_T) v04_lds_barrier();
        }
        return;
    }

    const int jb   = tid >> 5;
    const int lane = tid & 31;
    const int l16  = lane & 15;
    const int hi   = lane >> 4;

    const bool is_qkv  = (bx < kQkvBlks);
    const void* Wq     = is_qkv ? qkv_q  : gate_q;
    const void* Wdm    = is_qkv ? qkv_dm : gate_dm;
    const int64_t M    = is_qkv ? kQkvM  : kGateM;
    const int64_t row0 = (int64_t)(is_qkv ? bx : (bx - kQkvBlks)) * 16;
    if (row0 >= M) return;

    float acc[CT][8];
    v04_tile16_wmma_accum<DM16, CT, DEDUP>(
        Wq, Wdm, bq_t, mixed_t, row0, M, kEmbd, eff_T, jb, l16, hi, lds.w.V, acc);

#pragma unroll
    for (int t = 0; t < CT; ++t) {
#pragma unroll
        for (int i = 0; i < 8; ++i) lds.w.V[jb][2 * i + hi][t * 16 + l16] = acc[t][i];
    }
    v04_lds_barrier();

    if (!is_qkv) {
        for (int e = tid; e < 16 * NC; e += 256) {
            const int mr = e / NC;
            const int c  = e - mr * NC;
            if (c < eff_T && row0 + mr < kGateM) {
                gate_out[(size_t)c * (size_t)kGateM + (size_t)(row0 + mr)] = v04_tree8(
                    lds.w.V[0][mr][c], lds.w.V[1][mr][c], lds.w.V[2][mr][c], lds.w.V[3][mr][c],
                    lds.w.V[4][mr][c], lds.w.V[5][mr][c], lds.w.V[6][mr][c], lds.w.V[7][mr][c]);
            }
        }
        return;
    }

    // QKV CTA: reduce into LDS `raw_qkv[mr][c]` (zero global round-trip) + optional `qkv_out`
    for (int e = tid; e < 16 * NC; e += 256) {
        const int mr = e / NC;
        const int c  = e - mr * NC;
        if (c < eff_T && row0 + mr < kQkvM) {
            const float val = v04_tree8(
                lds.w.V[0][mr][c], lds.w.V[1][mr][c], lds.w.V[2][mr][c], lds.w.V[3][mr][c],
                lds.w.V[4][mr][c], lds.w.V[5][mr][c], lds.w.V[6][mr][c], lds.w.V[7][mr][c]);
            lds.w.raw_qkv[mr][c] = val;
            if (qkv_out != nullptr) {
                qkv_out[(size_t)c * (size_t)kQkvM + (size_t)(row0 + mr)] = val;
            }
        }
    }
    v04_lds_barrier();

    // Fused depthwise 4-tap conv1d + SiLU for this CTA's 16 channels across c = 0..eff_T-1
    if (tid < 16) {
        const int mr = tid;
        const int64_t ch = row0 + mr;
        if (ch < kQkvM) {
            const float* w = (const float*)P.lay[0].conv + (size_t)ch * 4u;
            const float w0 = w[0], w1 = w[1], w2 = w[2], w3 = w[3];
            float* h = P.conv_st + (size_t)ch * 4u;
            if (d_dyntree == nullptr) {
                float h0 = h[0], h1 = h[1], h2 = h[2];
                for (int c = 0; c < eff_T; ++c) {
                    const float x = lds.w.raw_qkv[mr][c];
                    const float s = v04_conv4_dot_exact(w0, h0, w1, h1, w2, h2, w3, x);
                    h0 = h1; h1 = h2; h2 = x;
                    y_out[(size_t)c * (size_t)kQkvM + (size_t)ch] = gx::tp2::silu_f(s);
                }
                if (update_conv_st != 0) {
                    h[0] = h0; h[1] = h1; h[2] = h2;
                }
            } else {
                // Non-mutating branched tree conv matching `k_gdn_conv_ab_dyntree_v045` 0-ULP!
                const float ch0 = h[0], ch1 = h[1], ch2 = h[2];
                for (int u = 0; u < eff_T; ++u) {
                    const int d = (int)d_dyntree->depth[u];
                    const float h0 = (d >= 3)
                        ? lds.w.raw_qkv[mr][d_dyntree->anc_slot[u][d - 3]]
                        : ((d == 0) ? ch0 : ((d == 1) ? ch1 : ch2));
                    const float h1 = (d >= 2)
                        ? lds.w.raw_qkv[mr][d_dyntree->anc_slot[u][d - 2]]
                        : ((d == 0) ? ch1 : ch2);
                    const float h2 = (d >= 1)
                        ? lds.w.raw_qkv[mr][d_dyntree->anc_slot[u][d - 1]]
                        : ch2;
                    const float x = lds.w.raw_qkv[mr][u];
                    const float s = v04_conv4_dot_exact(w0, h0, w1, h1, w2, h2, w3, x);
                    y_out[(size_t)u * (size_t)kQkvM + (size_t)ch] = gx::tp2::silu_f(s);
                }
            }
        }
    }
}

// ----------------------------------------------------------------------------
// 3.2 Fused QSA `qg8 + k8 + v8` WMMA (1 launch) + T=1..3 Exact Helper
// ----------------------------------------------------------------------------
template <typename Spec, int DM16, int CT, bool ALL_QKV = true, bool DEDUP = true>
__global__ void __launch_bounds__(256, 4)
k_v04_qsa_qkv_wmma(const void* __restrict__ qg_q, const void* __restrict__ qg_dm,
                   const void* __restrict__ k_q,  const void* __restrict__ k_dm,
                   const void* __restrict__ v_q,  const void* __restrict__ v_dm,
                   const gxi::BlockQ8_1* __restrict__ bq_t, const float* __restrict__ x_t,
                   float* __restrict__ qg_t, float* __restrict__ kv_t, int T) {
    GX_KACQ();
    static_assert(CT == 1 || CT == 2, "k_v04_qsa_qkv_wmma supports CT in {1, 2}");
    static constexpr int64_t kEmbd = Spec::kEmbd;
    static constexpr int64_t kQsaQ = Spec::kQsaQLoc;
    static constexpr int64_t kKvW  = (int64_t)Spec::kLocKvHeads * (int64_t)Spec::kQsaHeadDim;
    static constexpr int kBqEnd = ALL_QKV ? (int)((kQsaQ + 15) / 16) : 0;
    static constexpr int kBkEnd = kBqEnd + (int)((kKvW + 15) / 16);
    constexpr int NC = 16 * CT;
    alignas(16) __shared__ float V[8][16][NC];

    const int tid  = (int)threadIdx.x;
    const int jb   = tid >> 5;
    const int lane = tid & 31;
    const int l16  = lane & 15;
    const int hi   = lane >> 4;
    const int bx   = (int)blockIdx.x;
    const int t0   = (int)blockIdx.y * NC;
    const int nc   = (T - t0 < NC) ? (T - t0) : NC;
    if (nc <= 0) return;

    const bool is_q = ALL_QKV && (bx < kBqEnd);
    const bool is_k = (!is_q) && (bx < kBkEnd);
    const void* Wq  = is_q ? qg_q  : (is_k ? k_q  : v_q);
    const void* Wdm = is_q ? qg_dm : (is_k ? k_dm : v_dm);
    const int64_t M = is_q ? kQsaQ : kKvW;
    const int64_t row0 = (int64_t)(is_q ? bx : (is_k ? (bx - kBqEnd) : (bx - kBkEnd))) * 16;
    if (row0 >= M) return;

    const gxi::BlockQ8_1* bq_tile = (bq_t != nullptr) ? (bq_t + (size_t)t0 * (size_t)(kEmbd >> 5)) : nullptr;
    const float* x_tile = (x_t != nullptr) ? (x_t + (size_t)t0 * (size_t)kEmbd) : nullptr;

    float acc[CT][8];
    v04_tile16_wmma_accum<DM16, CT, DEDUP>(Wq, Wdm, bq_tile, x_tile, row0, M, kEmbd, nc, jb, l16, hi, V, acc);

#pragma unroll
    for (int t = 0; t < CT; ++t) {
#pragma unroll
        for (int i = 0; i < 8; ++i) V[jb][2 * i + hi][t * 16 + l16] = acc[t][i];
    }
    v04_lds_barrier();

    for (int e = tid; e < 16 * NC; e += 256) {
        const int mr = e / NC;
        const int c  = e - mr * NC;
        if (c < nc && row0 + mr < M) {
            const float val = v04_tree8(
                V[0][mr][c], V[1][mr][c], V[2][mr][c], V[3][mr][c],
                V[4][mr][c], V[5][mr][c], V[6][mr][c], V[7][mr][c]);
            if (is_q) {
                qg_t[(size_t)(t0 + c) * (size_t)kQsaQ + (size_t)(row0 + mr)] = val;
            } else if (is_k) {
                kv_t[(size_t)(t0 + c) * (size_t)(2 * kKvW) + (size_t)(row0 + mr)] = val;
            } else {
                kv_t[(size_t)(t0 + c) * (size_t)(2 * kKvW) + (size_t)kKvW + (size_t)(row0 + mr)] = val;
            }
        }
    }
}

template <typename Spec, int DM16, int TB, bool ALL_QKV = true>
__global__ void __launch_bounds__(256, 4)
k_v04_qsa_qkv_sdot4_t13(const void* __restrict__ qg_q, const void* __restrict__ qg_dm,
                        const void* __restrict__ k_q,  const void* __restrict__ k_dm,
                        const void* __restrict__ v_q,  const void* __restrict__ v_dm,
                        const gxi::BlockQ8_1* __restrict__ bq_t, const float* __restrict__ x_t,
                        float* __restrict__ qg_t, float* __restrict__ kv_t) {
    GX_KACQ();
    static_assert(TB >= 1 && TB <= 3, "k_v04_qsa_qkv_sdot4_t13 expects TB in 1..3");
    static constexpr int64_t kEmbd = Spec::kEmbd;
    static constexpr int64_t kQsaQ = Spec::kQsaQLoc;
    static constexpr int64_t kKvW  = (int64_t)Spec::kLocKvHeads * (int64_t)Spec::kQsaHeadDim;
    const int tid = (int)threadIdx.x;
    const int bx  = (int)blockIdx.x;

    if constexpr (DM16 == 3) {
        static constexpr int kBqEnd = ALL_QKV ? (int)((kQsaQ + 15) / 16) : 0;
        static constexpr int kBkEnd = kBqEnd + (int)((kKvW + 15) / 16);
        const bool is_q = ALL_QKV && (bx < kBqEnd);
        const bool is_k = (!is_q) && (bx < kBkEnd);
        const void* Wq  = is_q ? qg_q : (is_k ? k_q : v_q);
        const int64_t M = is_q ? kQsaQ : kKvW;
        const int64_t row0 = (int64_t)(is_q ? bx : (is_k ? (bx - kBqEnd) : (bx - kBkEnd))) * 16;
        if (row0 >= M) return;
        __shared__ float V[8][16][16];
        const int jb = tid >> 5, lane = tid & 31, l16 = lane & 15, hi = lane >> 4;
        float acc[1][8];
        v04_tile16_wmma_accum<3, 1>(Wq, nullptr, bq_t, x_t, row0, M, kEmbd, TB, jb, l16, hi, V, acc);
#pragma unroll
        for (int i = 0; i < 8; ++i) V[jb][2 * i + hi][l16] = acc[0][i];
        v04_lds_barrier();
        if (tid < 16 * TB) {
            const int mr = tid / TB, c = tid - mr * TB;
            if (row0 + mr < M) {
                const float val = v04_tree8(
                    V[0][mr][c], V[1][mr][c], V[2][mr][c], V[3][mr][c],
                    V[4][mr][c], V[5][mr][c], V[6][mr][c], V[7][mr][c]);
                if (is_q)      qg_t[(size_t)c * (size_t)kQsaQ + (size_t)(row0 + mr)] = val;
                else if (is_k) kv_t[(size_t)c * (size_t)(2 * kKvW) + (size_t)(row0 + mr)] = val;
                else           kv_t[(size_t)c * (size_t)(2 * kKvW) + (size_t)kKvW + (size_t)(row0 + mr)] = val;
            }
        }
    } else {
        (void)x_t;
        static constexpr int kBqEnd = ALL_QKV ? (int)((kQsaQ + 31) / 32) : 0;
        static constexpr int kBkEnd = kBqEnd + (int)((kKvW + 31) / 32);
        const bool is_q = ALL_QKV && (bx < kBqEnd);
        const bool is_k = (!is_q) && (bx < kBkEnd);
        const void* Wq  = is_q ? qg_q  : (is_k ? k_q  : v_q);
        const void* Wdm = is_q ? qg_dm : (is_k ? k_dm : v_dm);
        const int64_t M = is_q ? kQsaQ : kKvW;
        const int wid = tid >> 5, lane = tid & 31;
        const int64_t row = (int64_t)(is_q ? bx : (is_k ? (bx - kBqEnd) : (bx - kBkEnd))) * 32 +
                            (int64_t)(wid * 4 + (lane >> 3));
        if (row >= M) return;
        float acc[TB];
        v04_row_sdot4_t13<DM16, TB>(Wq, Wdm, bq_t, row, M, kEmbd, lane & 7, acc);
        if ((lane & 7) == 0) {
            if (is_q) {
#pragma unroll
                for (int t = 0; t < TB; ++t) qg_t[(size_t)t * (size_t)kQsaQ + (size_t)row] = acc[t];
            } else if (is_k) {
#pragma unroll
                for (int t = 0; t < TB; ++t) kv_t[(size_t)t * (size_t)(2 * kKvW) + (size_t)row] = acc[t];
            } else {
#pragma unroll
                for (int t = 0; t < TB; ++t) kv_t[(size_t)t * (size_t)(2 * kKvW) + (size_t)kKvW + (size_t)row] = acc[t];
            }
        }
    }
}

// ----------------------------------------------------------------------------
// 3.3 Fused Shared `Gate + Up -> SwiGLU -> BlockQ8_1` WMMA (32 rows/blk = 0 atomics!)
//     Writes BOTH `sh_h[t * ystride + row]` AND optional `sh_q8[t * (ystride>>5) + blk]`!
// ----------------------------------------------------------------------------
template <typename Spec, int DM16, int CT, bool DEDUP = true>
__global__ void __launch_bounds__(256, 4)
k_v04_sh_gu_swiglu_q8_wmma(const void* __restrict__ Wg, const void* __restrict__ Dg,
                           const void* __restrict__ Wu, const void* __restrict__ Du,
                           const gxi::BlockQ8_1* __restrict__ bq_t, const float* __restrict__ x_t,
                           float* __restrict__ sh_h, gxi::BlockQ8_1* __restrict__ sh_q8,
                           int64_t M, int64_t ystride, int T) {
    GX_KACQ();
    static_assert(CT == 1 || CT == 2, "k_v04_sh_gu_swiglu_q8_wmma supports CT in {1, 2}");
    static constexpr int64_t kEmbd = Spec::kEmbd;
    constexpr int NC = 16 * CT;
    alignas(16) __shared__ float V[8][16][NC];       //  8 KiB (CT=1) / 16 KiB (CT=2)
    __shared__ float sh_g[NC][16];       //  1 KiB (CT=1) /  2 KiB (CT=2)
    __shared__ float sh_act[NC][32];     //  2 KiB (CT=1) /  4 KiB (CT=2)  -> Total <= 22 KiB!

    const int tid  = (int)threadIdx.x;
    const int jb   = tid >> 5;
    const int lane = tid & 31;
    const int l16  = lane & 15;
    const int hi   = lane >> 4;
    const int bx   = (int)blockIdx.x;    // 32 output rows per block = 1 exact BlockQ8_1!
    const int64_t rbase = (int64_t)bx * 32;
    const int t0   = (int)blockIdx.y * NC;
    const int nc   = (T - t0 < NC) ? (T - t0) : NC;
    if (nc <= 0 || rbase >= M) return;

    const gxi::BlockQ8_1* bq_tile = (bq_t != nullptr) ? (bq_t + (size_t)t0 * (size_t)(kEmbd >> 5)) : nullptr;
    const float* x_tile = (x_t != nullptr) ? (x_t + (size_t)t0 * (size_t)kEmbd) : nullptr;

#pragma unroll 1
    for (int sub = 0; sub < 2; ++sub) {
        const int64_t row0 = rbase + (int64_t)(sub * 16);
        if (row0 >= M) break;

        // Pass 1: Gate
        float acc[CT][8];
        v04_tile16_wmma_accum<DM16, CT, DEDUP>(Wg, Dg, bq_tile, x_tile, row0, M, kEmbd, nc, jb, l16, hi, V, acc);
#pragma unroll
        for (int t = 0; t < CT; ++t) {
#pragma unroll
            for (int i = 0; i < 8; ++i) V[jb][2 * i + hi][t * 16 + l16] = acc[t][i];
        }
        v04_lds_barrier();
        for (int e = tid; e < 16 * NC; e += 256) {
            const int mr = e / NC;
            const int c  = e - mr * NC;
            if (c < nc) {
                sh_g[c][mr] = v04_tree8(
                    V[0][mr][c], V[1][mr][c], V[2][mr][c], V[3][mr][c],
                    V[4][mr][c], V[5][mr][c], V[6][mr][c], V[7][mr][c]);
            }
        }
        v04_lds_barrier();

        // Pass 2: Up + fused SwiGLU
        v04_tile16_wmma_accum<DM16, CT, DEDUP>(Wu, Du, bq_tile, x_tile, row0, M, kEmbd, nc, jb, l16, hi, V, acc);
#pragma unroll
        for (int t = 0; t < CT; ++t) {
#pragma unroll
            for (int i = 0; i < 8; ++i) V[jb][2 * i + hi][t * 16 + l16] = acc[t][i];
        }
        v04_lds_barrier();
        for (int e = tid; e < 16 * NC; e += 256) {
            const int mr = e / NC;
            const int c  = e - mr * NC;
            if (c < nc && row0 + mr < M) {
                const float uval = v04_tree8(
                    V[0][mr][c], V[1][mr][c], V[2][mr][c], V[3][mr][c],
                    V[4][mr][c], V[5][mr][c], V[6][mr][c], V[7][mr][c]);
                const float val = gx::tp2::silu_f(sh_g[c][mr]) * uval;
                sh_h[(size_t)(t0 + c) * (size_t)ystride + (size_t)(row0 + mr)] = val;
                sh_act[c][sub * 16 + mr] = val;
            } else if (c < nc) {
                sh_act[c][sub * 16 + mr] = 0.0f;
            }
        }
        v04_lds_barrier();
    }

    if (sh_q8 != nullptr) {
        const size_t qstride = (size_t)(ystride >> 5);
        for (int c = jb; c < nc; c += 8) {
            gxi::ibq_make_reg_warp(sh_act[c][lane],
                                   sh_q8 + (size_t)(t0 + c) * qstride + (size_t)bx, lane);
        }
    }
}

template <typename Spec, int DM16, int TB, bool NT = true>
__global__ void __launch_bounds__(256, 4)
k_v04_sh_gu_swiglu_q8_sdot4_t13(const void* __restrict__ Wg, const void* __restrict__ Dg,
                                const void* __restrict__ Wu, const void* __restrict__ Du,
                                const gxi::BlockQ8_1* __restrict__ bq_t, const float* __restrict__ x_t,
                                float* __restrict__ sh_h, gxi::BlockQ8_1* __restrict__ sh_q8,
                                int64_t M, int64_t ystride) {
    GX_KACQ();
    static_assert(TB >= 1 && TB <= 3, "k_v04_sh_gu_swiglu_q8_sdot4_t13 expects TB in 1..3");
    static constexpr int64_t kEmbd = Spec::kEmbd;
    const int tid  = (int)threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int bx   = (int)blockIdx.x;
    const int64_t rbase = (int64_t)bx * 32;
    if (rbase >= M) return;

    if constexpr (DM16 == 3) {
        __shared__ float V[8][16][16];
        __shared__ float sh_g[TB][16];
        __shared__ float sh_act[TB][32];
        const int l16 = lane & 15, hi = lane >> 4;
#pragma unroll 1
        for (int sub = 0; sub < 2; ++sub) {
            const int64_t row0 = rbase + (int64_t)(sub * 16);
            if (row0 >= M) break;
            float acc[1][8];
            v04_tile16_wmma_accum<3, 1>(Wg, nullptr, bq_t, x_t, row0, M, kEmbd, TB, wid, l16, hi, V, acc);
#pragma unroll
            for (int i = 0; i < 8; ++i) V[wid][2 * i + hi][l16] = acc[0][i];
            v04_lds_barrier();
            if (tid < 16 * TB) {
                const int mr = tid / TB, c = tid - mr * TB;
                sh_g[c][mr] = v04_tree8(V[0][mr][c], V[1][mr][c], V[2][mr][c], V[3][mr][c],
                                        V[4][mr][c], V[5][mr][c], V[6][mr][c], V[7][mr][c]);
            }
            v04_lds_barrier();
            v04_tile16_wmma_accum<3, 1>(Wu, nullptr, bq_t, x_t, row0, M, kEmbd, TB, wid, l16, hi, V, acc);
#pragma unroll
            for (int i = 0; i < 8; ++i) V[wid][2 * i + hi][l16] = acc[0][i];
            v04_lds_barrier();
            if (tid < 16 * TB) {
                const int mr = tid / TB, c = tid - mr * TB;
                if (row0 + mr < M) {
                    const float uval = v04_tree8(V[0][mr][c], V[1][mr][c], V[2][mr][c], V[3][mr][c],
                                                 V[4][mr][c], V[5][mr][c], V[6][mr][c], V[7][mr][c]);
                    const float val = gx::tp2::silu_f(sh_g[c][mr]) * uval;
                    sh_h[(size_t)c * (size_t)ystride + (size_t)(row0 + mr)] = val;
                    sh_act[c][sub * 16 + mr] = val;
                } else {
                    sh_act[c][sub * 16 + mr] = 0.0f;
                }
            }
            v04_lds_barrier();
        }
        if (sh_q8 != nullptr && wid < TB) {
            gxi::ibq_make_reg_warp(sh_act[wid][lane],
                                   sh_q8 + (size_t)wid * (size_t)(ystride >> 5) + (size_t)bx, lane);
        }
    } else {
        (void)x_t;
        __shared__ float sh_act[TB][32];
        const int r_loc = wid * 4 + (lane >> 3);
        const int jb    = lane & 7;
        const int64_t row = rbase + r_loc;
        if (row < M) {
            if constexpr (TB == 1) {
                float g0 = 0.0f, u0 = 0.0f;
                v04_row_gu_sdot4_t1_nt<DM16, NT>(Wg, Dg, Wu, Du, bq_t, row, M, kEmbd, jb, g0, u0);
                if (jb == 0) {
                    const float val = gx::tp2::silu_f(g0) * u0;
                    sh_h[(size_t)row] = val;
                    sh_act[0][r_loc] = val;
                }
            } else {
                float ga[TB], ua[TB];
                v04_row_sdot4_t13<DM16, TB>(Wg, Dg, bq_t, row, M, kEmbd, jb, ga);
                v04_row_sdot4_t13<DM16, TB>(Wu, Du, bq_t, row, M, kEmbd, jb, ua);
                if (jb == 0) {
#pragma unroll
                    for (int t = 0; t < TB; ++t) {
                        const float val = gx::tp2::silu_f(ga[t]) * ua[t];
                        sh_h[(size_t)t * (size_t)ystride + (size_t)row] = val;
                        sh_act[t][r_loc] = val;
                    }
                }
            }
        } else if (jb == 0) {
#pragma unroll
            for (int t = 0; t < TB; ++t) sh_act[t][r_loc] = 0.0f;
        }
        if (sh_q8 != nullptr) {
            v04_lds_barrier();
            if (wid < TB) {
                gxi::ibq_make_reg_warp(sh_act[wid][lane],
                                       sh_q8 + (size_t)wid * (size_t)(ystride >> 5) + (size_t)bx, lane);
            }
        }
    }
}

// ----------------------------------------------------------------------------
// 3.4 4x Hyper-Connections (HC) WMMA:
//     Default (GX_V04_HC_IU8=0): Precision-safe FP16 WMMA (zero 8-bit activation drift,
//       0-ULP bit-exact T=1 == T=2..16 == T=17..128 across QFN & 35B!).
//     Opt-in  (GX_V04_HC_IU8=1): Exact `iu8` WMMA HC for rig Gate B1 A/B!
//
//     Scratch layout (reuses S.hc_xn / P.xn with 0 B new VRAM):
//       part[t][8][Spec::kLR + 4]  (slots 0..kLR-1 = hc_down partial, kLR..kLR+3 = hc_inj partial)
//       Total floats/tok: 8 * (256+4) = 2080 << 8192 (35B), 8 * (320+4) = 2592 << 10240 (QFN).
// ----------------------------------------------------------------------------
template <typename Spec>
__device__ __forceinline__ float v04_hc_stream_rs(const float* __restrict__ R_stream,
                                                  float* __restrict__ sm128,
                                                  int tid, int lane) {
    static constexpr int kEmbd  = Spec::kEmbd;
    static constexpr int kRmsIt = Spec::kHcRmsIters;
    if (tid < 128) {
        float s_lo = 0.0f, s_hi = 0.0f;
#pragma unroll
        for (int j = 0; j < kRmsIt; ++j) {
            const float v0 = R_stream[tid + j * 256];
            const float v1 = R_stream[tid + 128 + j * 256];
            s_lo = fmaf(v0, v0, s_lo);
            s_hi = fmaf(v1, v1, s_hi);
        }
        sm128[tid] = s_lo + s_hi;
    }
    v04_lds_barrier();
    if (tid < 32) {
        float x = (sm128[lane] + sm128[lane + 64]) + (sm128[lane + 32] + sm128[lane + 96]);
        x += __shfl_down(x, 16, 32);
        x += __shfl_down(x,  8, 32);
        x += __shfl_down(x,  4, 32);
        x += __shfl_down(x,  2, 32);
        x += __shfl_down(x,  1, 32);
        if (lane == 0) sm128[0] = rsqrtf(x / (float)kEmbd + gx::tp2::kRmsEps);
    }
    v04_lds_barrier();
    return sm128[0];
}

// Precision-safe FP16 WMMA HC Down + RMS + Inject (T = 1..128, 0-ULP bit-exact!)
template <typename Spec, int CT>
__global__ void __launch_bounds__(256, 4)
k_v04_hc_down_f16_wmma(const float* __restrict__ R_t, const float* __restrict__ gamma,
                       const uint16_t* __restrict__ inj_w, const void* __restrict__ wdown,
                       float* __restrict__ scratch, float* __restrict__ rs_out, int T) {
    GX_KACQ();
    static_assert(CT == 1 || CT == 2, "k_v04_hc_down_f16_wmma supports CT in {1, 2}");
    static constexpr int kHc     = Spec::kHc;
    static constexpr int kEmbd   = Spec::kEmbd;
    static constexpr int kHalf   = kEmbd >> 1;
    static constexpr int kD      = Spec::kD;
    static constexpr int kLR     = Spec::kLR;
    static constexpr int kLrBlks = kLR / 16;
    static constexpr int kPartW  = kLR + kHc;
    static constexpr int kNbHalf = kHalf >> 5;
    static_assert((kEmbd % 512) == 0 && (kLR % 16) == 0 && kHc == 4, "HC geometry alignment");
    constexpr int NC = 16 * CT;

    __shared__ union {
        float    sm128[128];
        _Float16 xf16[8][NC][32];  //  8 KiB (CT=1) / 16 KiB (CT=2)
        float    V[8][16][NC];     //  8 KiB (CT=1) / 16 KiB (CT=2)
    } lds;
    __shared__ float sh_rs[NC];

    const int rg    = (int)blockIdx.x;  // 0..kLrBlks-1 hc_down, kLrBlks hc_inj
    const int slice = (int)blockIdx.y;  // 0..7 half-stream
    const int tz    = (int)blockIdx.z;
    const int t0    = tz * NC;
    const int nc    = (T - t0 < NC) ? (T - t0) : NC;
    if (nc <= 0) return;

    const int tid   = (int)threadIdx.x;
    const int jb    = tid >> 5;
    const int lane  = tid & 31;
    const int l16   = lane & 15;
    const int hi    = lane >> 4;
    const int c_st  = slice >> 1;       // 0..3 stream
    const int h_idx = slice & 1;        // 0..1 half
    const int e_st  = c_st * kEmbd;
    const int e_hf  = e_st + h_idx * kHalf;

    // Step 1: Exact stream RMS inverse scale for all nc tokens in this tile (0-ULP across T!)
    for (int c_tok = 0; c_tok < nc; ++c_tok) {
        const float r = v04_hc_stream_rs<Spec>(
            R_t + (size_t)(t0 + c_tok) * (size_t)kD + (size_t)e_st, lds.sm128, tid, lane);
        if (tid == 0) sh_rs[c_tok] = r;
        v04_lds_barrier();
    }
    if (rg == 0 && h_idx == 0 && rs_out != nullptr && tid < nc) {
        rs_out[(size_t)(t0 + tid) * (size_t)kHc + (size_t)c_st] = sh_rs[tid];
    }

    // Step 2a: Exact FP32 BF16 hc_inj partial (4 warps = 4 inject rows)
    if (rg == kLrBlks) {
        if (jb >= kHc) return;
        const uint16_t* irow = inj_w + (size_t)jb * (size_t)kD + (size_t)e_hf;
        for (int c_tok = 0; c_tok < nc; ++c_tok) {
            const float* Rk = R_t + (size_t)(t0 + c_tok) * (size_t)kD + (size_t)e_hf;
            const float r = sh_rs[c_tok];
            float s = 0.0f;
            for (int e = lane; e < kHalf; e += 32) {
                const float xn = (Rk[e] * r) * gamma[e_hf + e];
                s = fmaf(gx::tp2::bf2f(irow[e]), xn, s);
            }
            const float vr = v04_warp_sum_32(s);
            if (lane == 0) {
                scratch[((size_t)(t0 + c_tok) * 8u + (size_t)slice) * (size_t)kPartW +
                        (size_t)kLR + (size_t)jb] = vr;
            }
        }
        return;
    }

    // Step 2b: Precision-safe FP16 WMMA hc_down (wdown Q8_0 SoA -> exact f16 codes, O(1) xn -> f16)
    const int row0 = rg * 16;
    const int row  = row0 + l16;
    const int8_t* codes = (const int8_t*)wdown;
    const uint16_t* scales = (const uint16_t*)(codes + (size_t)kLR * (size_t)kD);
    const int8_t* crow = codes + (size_t)row * (size_t)kD + (size_t)e_hf;
    const uint16_t* srow = scales + (size_t)row * (size_t)(kD >> 5) + (size_t)(e_hf >> 5);

    float acc[CT][8];
#pragma unroll
    for (int t = 0; t < CT; ++t)
#pragma unroll
        for (int i = 0; i < 8; ++i) acc[t][i] = 0.0f;

    for (int b = jb; b < kNbHalf; b += 8) {
        const uint4 w0 = *reinterpret_cast<const uint4*>(crow + (size_t)b * 32u + 0u);
        const uint4 w1 = *reinterpret_cast<const uint4*>(crow + (size_t)b * 32u + 16u);
        const v16f16 aw0 = v04_unpack_i8_u4_to_f16(w0);
        const v16f16 aw1 = v04_unpack_i8_u4_to_f16(w1);
        const float d_my = gx::tp2::h2f(srow[b]);
        float d0_sh[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) d0_sh[i] = __shfl(d_my, 2 * i + hi, 32);

        const float gm = gamma[e_hf + b * 32 + lane];
        for (int c_tok = 0; c_tok < NC; ++c_tok) {
            if (c_tok < nc) {
                const float r = sh_rs[c_tok];
                const float xv = (R_t[(size_t)(t0 + c_tok) * (size_t)kD + (size_t)(e_hf + b * 32 + lane)] * r) * gm;
                lds.xf16[jb][c_tok][lane] = v04_clamp_f16(xv);
            } else {
                lds.xf16[jb][c_tok][lane] = (_Float16)0.0f;
            }
        }
        v04_wave_lds_fence();

#pragma unroll
        for (int t = 0; t < CT; ++t) {
            const int c = t * 16 + l16;
            const v16f16 bx0 = v04_ld_v16f16(&lds.xf16[jb][c][0]);
            const v16f16 bx1 = v04_ld_v16f16(&lds.xf16[jb][c][16]);
            v8f32 d_blk = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
            d_blk = v04_wmma_f16(aw0, bx0, d_blk);
            d_blk = v04_wmma_f16(aw1, bx1, d_blk);
#pragma unroll
            for (int i = 0; i < 8; ++i) acc[t][i] = fmaf(d0_sh[i], d_blk[i], acc[t][i]);
        }
    }
    v04_lds_barrier();

#pragma unroll
    for (int t = 0; t < CT; ++t) {
#pragma unroll
        for (int i = 0; i < 8; ++i) lds.V[jb][2 * i + hi][t * 16 + l16] = acc[t][i];
    }
    v04_lds_barrier();

    for (int e = tid; e < 16 * NC; e += 256) {
        const int mr = e / NC;
        const int c  = e - mr * NC;
        if (c < nc) {
            scratch[((size_t)(t0 + c) * 8u + (size_t)slice) * (size_t)kPartW + (size_t)(row0 + mr)] =
                v04_tree8(lds.V[0][mr][c], lds.V[1][mr][c], lds.V[2][mr][c], lds.V[3][mr][c],
                          lds.V[4][mr][c], lds.V[5][mr][c], lds.V[6][mr][c], lds.V[7][mr][c]);
        }
    }
}

// Precision-safe FP16 WMMA HC Up + Mix + Zero-Atomic BlockQ8_1 (T = 1..128, <= 31.2 KiB LDS!)
template <typename Spec, int CT>
__global__ void __launch_bounds__(256, 2)
k_v04_hc_up_mix_f16_wmma(const float* __restrict__ scratch, const float* __restrict__ R_t,
                         const float* __restrict__ gamma, const void* __restrict__ wup,
                         const float* __restrict__ rs_in, float* __restrict__ mdst,
                         gxi::BlockQ8_1* __restrict__ mq8, float* __restrict__ inject_out,
                         float* __restrict__ host_mixed, int T) {
    GX_KACQ();
    static_assert(CT == 1 || CT == 2, "k_v04_hc_up_mix_f16_wmma supports CT in {1, 2}");
    static constexpr int kHc     = Spec::kHc;
    static constexpr int kEmbd   = Spec::kEmbd;
    static constexpr int kD      = Spec::kD;
    static constexpr int kLR     = Spec::kLR;
    static constexpr int kNbLr   = kLR >> 5;  // 8 (35B) or 10 (QFN)
    static constexpr int kPartW  = kLR + kHc;
    static constexpr float kInvHc = 1.0f / (float)kHc;
    constexpr int NC = 16 * CT;

    // Total LDS <= 20,480 + 8,192 + 2,048 + 512 = 31,232 B (QFN CT=2) <= 32,768 B!
    __shared__ __align__(16) _Float16 lo_h[NC][kLR];
    __shared__ float V[8][16][16];
    __shared__ float sh_mix[NC][16];
    __shared__ float sh_rs[NC][kHc];

    const int bx   = (int)blockIdx.x;  // 0..kEmbdSubBlocks-1 (32 cols = 1 exact BlockQ8_1!)
    const int tz   = (int)blockIdx.z;
    const int t0   = tz * NC;
    const int nc   = (T - t0 < NC) ? (T - t0) : NC;
    if (nc <= 0) return;

    const int tid  = (int)threadIdx.x;
    const int jb   = tid >> 5;
    const int lane = tid & 31;
    const int l16  = lane & 15;
    const int hi   = lane >> 4;
    const int d0   = bx << 5;

    // Load rs + fold inject_out (in bx == 0) + fold lo_h[c][j] = f16(silu(sum8 * kInvHc))
    for (int it = tid; it < nc * kHc; it += 256) {
        const int c = it >> 2;
        const int s = it & 3;
        sh_rs[c][s] = rs_in[(size_t)(t0 + c) * (size_t)kHc + (size_t)s];
        if (bx == 0 && inject_out != nullptr) {
            const float* pk = scratch + (size_t)(t0 + c) * 8u * (size_t)kPartW + (size_t)kLR + (size_t)s;
            inject_out[(size_t)(t0 + c) * (size_t)kHc + (size_t)s] = v04_tree8(
                pk[0 * kPartW], pk[1 * kPartW], pk[2 * kPartW], pk[3 * kPartW],
                pk[4 * kPartW], pk[5 * kPartW], pk[6 * kPartW], pk[7 * kPartW]);
        }
    }
    for (int it = tid; it < NC * kLR; it += 256) {
        const int c = it / kLR;
        const int j = it - c * kLR;
        if (c < nc) {
            const float* pk = scratch + (size_t)(t0 + c) * 8u * (size_t)kPartW + (size_t)j;
            const float sum = v04_tree8(
                pk[0 * kPartW], pk[1 * kPartW], pk[2 * kPartW], pk[3 * kPartW],
                pk[4 * kPartW], pk[5 * kPartW], pk[6 * kPartW], pk[7 * kPartW]);
            lo_h[c][j] = v04_clamp_f16(gx::tp2::silu_f(sum * kInvHc));
        } else {
            lo_h[c][j] = (_Float16)0.0f;
        }
    }
    v04_lds_barrier();

    const int8_t* codes = (const int8_t*)wup;
    const uint16_t* scales = (const uint16_t*)(codes + (size_t)kD * (size_t)kLR);

    // Two 16-column sub-tiles (d0..d0+15 and d0+16..d0+31) -> exact 32 cols = 1 BlockQ8_1!
#pragma unroll 1
    for (int sub = 0; sub < 2; ++sub) {
        for (int e = tid; e < NC * 16; e += 256) sh_mix[e >> 4][e & 15] = 0.0f;
        v04_lds_barrier();

#pragma unroll 1
        for (int cs = 0; cs < kHc; ++cs) {
            const int di = d0 + sub * 16 + l16;
            const size_t row_id = (size_t)cs * (size_t)kEmbd + (size_t)di;
            const int8_t* crow = codes + row_id * (size_t)kLR;
            const uint16_t* srow = scales + row_id * (size_t)kNbLr;

            float acc[CT][8];
#pragma unroll
            for (int t = 0; t < CT; ++t)
#pragma unroll
                for (int i = 0; i < 8; ++i) acc[t][i] = 0.0f;

            for (int b = jb; b < kNbLr; b += 8) {
                const uint4 w0 = *reinterpret_cast<const uint4*>(crow + (size_t)b * 32u + 0u);
                const uint4 w1 = *reinterpret_cast<const uint4*>(crow + (size_t)b * 32u + 16u);
                const v16f16 aw0 = v04_unpack_i8_u4_to_f16(w0);
                const v16f16 aw1 = v04_unpack_i8_u4_to_f16(w1);
                const float d_my = gx::tp2::h2f(srow[b]);
                float d0_sh[8];
#pragma unroll
                for (int i = 0; i < 8; ++i) d0_sh[i] = __shfl(d_my, 2 * i + hi, 32);

#pragma unroll
                for (int t = 0; t < CT; ++t) {
                    const int c = t * 16 + l16;
                    const v16f16 bx0 = v04_ld_v16f16(&lo_h[c][b * 32 + 0]);
                    const v16f16 bx1 = v04_ld_v16f16(&lo_h[c][b * 32 + 16]);
                    v8f32 d_blk = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
                    d_blk = v04_wmma_f16(aw0, bx0, d_blk);
                    d_blk = v04_wmma_f16(aw1, bx1, d_blk);
#pragma unroll
                    for (int i = 0; i < 8; ++i) acc[t][i] = fmaf(d0_sh[i], d_blk[i], acc[t][i]);
                }
            }

            // Reduce one 16-token chunk at a time through V[8][16][16] (keeps LDS <= 31.2 KiB!)
#pragma unroll
            for (int t = 0; t < CT; ++t) {
#pragma unroll
                for (int i = 0; i < 8; ++i) V[jb][2 * i + hi][l16] = acc[t][i];
                v04_lds_barrier();
                const int mr = tid >> 4;  // 0..15 col offset within sub
                const int c16 = tid & 15; // 0..15 token within chunk
                const int c = t * 16 + c16;
                if (c < nc) {
                    const float g = v04_tree8(
                        V[0][mr][c16], V[1][mr][c16], V[2][mr][c16], V[3][mr][c16],
                        V[4][mr][c16], V[5][mr][c16], V[6][mr][c16], V[7][mr][c16]);
                    const size_t gj = (size_t)cs * (size_t)kEmbd + (size_t)(d0 + sub * 16 + mr);
                    const float xn = (R_t[(size_t)(t0 + c) * (size_t)kD + gj] * sh_rs[c][cs]) * gamma[gj];
                    sh_mix[c][mr] += xn * gx::tp2::sigm_f(g);
                }
                v04_lds_barrier();
            }
        }

        // Write final mixed output for this 16-col sub-tile
        for (int e = tid; e < nc * 16; e += 256) {
            const int c  = e >> 4;
            const int mr = e & 15;
            const float mv = kInvHc * sh_mix[c][mr];
            const size_t oidx = (size_t)(t0 + c) * (size_t)kEmbd + (size_t)(d0 + sub * 16 + mr);
            mdst[oidx] = mv;
            if (host_mixed != nullptr) host_mixed[oidx] = mv;
        }
        if (sub == 0) v04_lds_barrier();
    }

    if (mq8 != nullptr) {
        __syncthreads();  // CTA-local L1 visibility of mdst[d0..d0+31]
        for (int c = jb; c < nc; c += 8) {
            gxi::ibq_make_warp(mdst + (size_t)(t0 + c) * (size_t)kEmbd + (size_t)d0,
                               mq8 + (size_t)(t0 + c) * (size_t)Spec::kEmbdSubBlocks + (size_t)bx, lane);
        }
    }
    if (host_mixed != nullptr) __threadfence_system();
}

// Opt-in `iu8` WMMA HC Down + RMS + Inject (GX_V04_HC_IU8=1 for rig Gate B1 A/B!)
template <typename Spec, int CT>
__global__ void __launch_bounds__(256, 4)
k_v04_hc_down_iu8_wmma(const float* __restrict__ R_t, const float* __restrict__ gamma,
                       const uint16_t* __restrict__ inj_w, const void* __restrict__ wdown,
                       float* __restrict__ scratch, float* __restrict__ rs_out, int T) {
    GX_KACQ();
    static_assert(CT == 1 || CT == 2, "k_v04_hc_down_iu8_wmma supports CT in {1, 2}");
    static constexpr int kHc     = Spec::kHc;
    static constexpr int kEmbd   = Spec::kEmbd;
    static constexpr int kHalf   = kEmbd >> 1;
    static constexpr int kD      = Spec::kD;
    static constexpr int kLR     = Spec::kLR;
    static constexpr int kLrBlks = kLR / 16;
    static constexpr int kPartW  = kLR + kHc;
    static constexpr int kNbHalf = kHalf >> 5;
    constexpr int NC = 16 * CT;

    __shared__ union {
        float sm128[128];
        struct {
            __align__(16) int8_t xq[8][NC][32];  // 4 KiB (CT=1) / 8 KiB (CT=2)
            float                xd[8][NC];      // 512 B (CT=1) / 1 KiB (CT=2)
        } q;
        float V[8][16][NC];                      // 8 KiB (CT=1) / 16 KiB (CT=2)
    } lds;
    __shared__ float sh_rs[NC];

    const int rg    = (int)blockIdx.x;
    const int slice = (int)blockIdx.y;
    const int tz    = (int)blockIdx.z;
    const int t0    = tz * NC;
    const int nc    = (T - t0 < NC) ? (T - t0) : NC;
    if (nc <= 0) return;

    const int tid   = (int)threadIdx.x;
    const int jb    = tid >> 5;
    const int lane  = tid & 31;
    const int l16   = lane & 15;
    const int hi    = lane >> 4;
    const int c_st  = slice >> 1;
    const int h_idx = slice & 1;
    const int e_st  = c_st * kEmbd;
    const int e_hf  = e_st + h_idx * kHalf;

    for (int c_tok = 0; c_tok < nc; ++c_tok) {
        const float r = v04_hc_stream_rs<Spec>(
            R_t + (size_t)(t0 + c_tok) * (size_t)kD + (size_t)e_st, lds.sm128, tid, lane);
        if (tid == 0) sh_rs[c_tok] = r;
        v04_lds_barrier();
    }
    if (rg == 0 && h_idx == 0 && rs_out != nullptr && tid < nc) {
        rs_out[(size_t)(t0 + tid) * (size_t)kHc + (size_t)c_st] = sh_rs[tid];
    }

    if (rg == kLrBlks) {
        if (jb >= kHc) return;
        const uint16_t* irow = inj_w + (size_t)jb * (size_t)kD + (size_t)e_hf;
        for (int c_tok = 0; c_tok < nc; ++c_tok) {
            const float* Rk = R_t + (size_t)(t0 + c_tok) * (size_t)kD + (size_t)e_hf;
            const float r = sh_rs[c_tok];
            float s = 0.0f;
            for (int e = lane; e < kHalf; e += 32) {
                const float xn = (Rk[e] * r) * gamma[e_hf + e];
                s = fmaf(gx::tp2::bf2f(irow[e]), xn, s);
            }
            const float vr = v04_warp_sum_32(s);
            if (lane == 0) {
                scratch[((size_t)(t0 + c_tok) * 8u + (size_t)slice) * (size_t)kPartW +
                        (size_t)kLR + (size_t)jb] = vr;
            }
        }
        return;
    }

    const int row0 = rg * 16;
    const int row  = row0 + l16;
    const int8_t* codes = (const int8_t*)wdown;
    const uint16_t* scales = (const uint16_t*)(codes + (size_t)kLR * (size_t)kD);
    const int8_t* crow = codes + (size_t)row * (size_t)kD + (size_t)e_hf;
    const uint16_t* srow = scales + (size_t)row * (size_t)(kD >> 5) + (size_t)(e_hf >> 5);
    const v8i32 zero_i8 = {0, 0, 0, 0, 0, 0, 0, 0};

    float acc[CT][8];
#pragma unroll
    for (int t = 0; t < CT; ++t)
#pragma unroll
        for (int i = 0; i < 8; ++i) acc[t][i] = 0.0f;

    for (int b = jb; b < kNbHalf; b += 8) {
        const uint4 a0 = *reinterpret_cast<const uint4*>(crow + (size_t)b * 32u + 0u);
        const uint4 a1 = *reinterpret_cast<const uint4*>(crow + (size_t)b * 32u + 16u);
        const v4i32 w0 = v4i32{(int)a0.x, (int)a0.y, (int)a0.z, (int)a0.w};
        const v4i32 w1 = v4i32{(int)a1.x, (int)a1.y, (int)a1.z, (int)a1.w};
        const float d_my = gx::tp2::h2f(srow[b]);
        float d0_sh[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) d0_sh[i] = __shfl(d_my, 2 * i + hi, 32);

        const float gm = gamma[e_hf + b * 32 + lane];
        for (int c_tok = 0; c_tok < NC; ++c_tok) {
            if (c_tok < nc) {
                const float xv = (R_t[(size_t)(t0 + c_tok) * (size_t)kD +
                                      (size_t)(e_hf + b * 32 + lane)] * sh_rs[c_tok]) * gm;
                float am = fabsf(xv);
#pragma unroll
                for (int off = 16; off > 0; off >>= 1) am = fmaxf(am, __shfl_xor(am, off));
                const float dx = am / 127.0f;
                const float inv = (dx != 0.0f) ? (1.0f / dx) : 0.0f;
                int q = (int)rintf(xv * inv);
                q = (q < -127) ? -127 : ((q > 127) ? 127 : q);
                lds.q.xq[jb][c_tok][lane] = (int8_t)q;
                if (lane == 0) lds.q.xd[jb][c_tok] = dx;
            } else {
                lds.q.xq[jb][c_tok][lane] = (int8_t)0;
                if (lane == 0) lds.q.xd[jb][c_tok] = 0.0f;
            }
        }
        v04_wave_lds_fence();

#pragma unroll
        for (int t = 0; t < CT; ++t) {
            const int c = t * 16 + l16;
            const uint4 q0 = *reinterpret_cast<const uint4*>(&lds.q.xq[jb][c][0]);
            const uint4 q1 = *reinterpret_cast<const uint4*>(&lds.q.xq[jb][c][16]);
            const v4i32 bx0 = v4i32{(int)q0.x, (int)q0.y, (int)q0.z, (int)q0.w};
            const v4i32 bx1 = v4i32{(int)q1.x, (int)q1.y, (int)q1.z, (int)q1.w};
            const float dx = lds.q.xd[jb][c];
            const v8i32 D32 = v04_wmma_iu8(w1, bx1, v04_wmma_iu8(w0, bx0, zero_i8));
#pragma unroll
            for (int i = 0; i < 8; ++i) acc[t][i] = fmaf(d0_sh[i] * dx, (float)D32[i], acc[t][i]);
        }
    }
    v04_lds_barrier();

#pragma unroll
    for (int t = 0; t < CT; ++t) {
#pragma unroll
        for (int i = 0; i < 8; ++i) lds.V[jb][2 * i + hi][t * 16 + l16] = acc[t][i];
    }
    v04_lds_barrier();

    for (int e = tid; e < 16 * NC; e += 256) {
        const int mr = e / NC;
        const int c  = e - mr * NC;
        if (c < nc) {
            scratch[((size_t)(t0 + c) * 8u + (size_t)slice) * (size_t)kPartW + (size_t)(row0 + mr)] =
                v04_tree8(lds.V[0][mr][c], lds.V[1][mr][c], lds.V[2][mr][c], lds.V[3][mr][c],
                          lds.V[4][mr][c], lds.V[5][mr][c], lds.V[6][mr][c], lds.V[7][mr][c]);
        }
    }
}

// Opt-in `iu8` WMMA HC Up + Mix + Zero-Atomic BlockQ8_1 (GX_V04_HC_IU8=1)
template <typename Spec, int CT>
__global__ void __launch_bounds__(256, 3)
k_v04_hc_up_mix_iu8_wmma(const float* __restrict__ scratch, const float* __restrict__ R_t,
                         const float* __restrict__ gamma, const void* __restrict__ wup,
                         const float* __restrict__ rs_in, float* __restrict__ mdst,
                         gxi::BlockQ8_1* __restrict__ mq8, float* __restrict__ inject_out,
                         float* __restrict__ host_mixed, int T) {
    GX_KACQ();
    static_assert(CT == 1 || CT == 2, "k_v04_hc_up_mix_iu8_wmma supports CT in {1, 2}");
    static constexpr int kHc     = Spec::kHc;
    static constexpr int kEmbd   = Spec::kEmbd;
    static constexpr int kD      = Spec::kD;
    static constexpr int kLR     = Spec::kLR;
    static constexpr int kNbLr   = kLR >> 5;
    static constexpr int kPartW  = kLR + kHc;
    static constexpr float kInvHc = 1.0f / (float)kHc;
    constexpr int NC = 16 * CT;

    // Total LDS <= 10,240 + 1,280 + 8,192 + 2,048 + 512 = 22,272 B <= 32,768 B!
    __shared__ __align__(16) int8_t lo_q[NC][kLR];
    __shared__ float lo_d[NC][kNbLr];
    __shared__ float V[8][16][16];
    __shared__ float sh_mix[NC][16];
    __shared__ float sh_rs[NC][kHc];

    const int bx   = (int)blockIdx.x;
    const int tz   = (int)blockIdx.z;
    const int t0   = tz * NC;
    const int nc   = (T - t0 < NC) ? (T - t0) : NC;
    if (nc <= 0) return;

    const int tid  = (int)threadIdx.x;
    const int jb   = tid >> 5;
    const int lane = tid & 31;
    const int l16  = lane & 15;
    const int hi   = lane >> 4;
    const int d0   = bx << 5;

    for (int it = tid; it < nc * kHc; it += 256) {
        const int c = it >> 2;
        const int s = it & 3;
        sh_rs[c][s] = rs_in[(size_t)(t0 + c) * (size_t)kHc + (size_t)s];
        if (bx == 0 && inject_out != nullptr) {
            const float* pk = scratch + (size_t)(t0 + c) * 8u * (size_t)kPartW + (size_t)kLR + (size_t)s;
            inject_out[(size_t)(t0 + c) * (size_t)kHc + (size_t)s] = v04_tree8(
                pk[0 * kPartW], pk[1 * kPartW], pk[2 * kPartW], pk[3 * kPartW],
                pk[4 * kPartW], pk[5 * kPartW], pk[6 * kPartW], pk[7 * kPartW]);
        }
    }
    // Cooperative warp-level per-32 quantization of folded silu(sum8 * kInvHc)
    const int total_blks = NC * kNbLr;
    for (int bi = jb; bi < total_blks; bi += 8) {
        const int c = bi / kNbLr;
        const int b = bi - c * kNbLr;
        if (c < nc) {
            const int j = b * 32 + lane;
            const float* pk = scratch + (size_t)(t0 + c) * 8u * (size_t)kPartW + (size_t)j;
            const float sum = v04_tree8(
                pk[0 * kPartW], pk[1 * kPartW], pk[2 * kPartW], pk[3 * kPartW],
                pk[4 * kPartW], pk[5 * kPartW], pk[6 * kPartW], pk[7 * kPartW]);
            const float lv = gx::tp2::silu_f(sum * kInvHc);
            float am = fabsf(lv);
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) am = fmaxf(am, __shfl_xor(am, off));
            const float d = am / 127.0f;
            const float inv = (d != 0.0f) ? (1.0f / d) : 0.0f;
            int q = (int)rintf(lv * inv);
            q = (q < -127) ? -127 : ((q > 127) ? 127 : q);
            lo_q[c][j] = (int8_t)q;
            if (lane == 0) lo_d[c][b] = d;
        } else {
            lo_q[c][b * 32 + lane] = (int8_t)0;
            if (lane == 0) lo_d[c][b] = 0.0f;
        }
    }
    v04_lds_barrier();

    const int8_t* codes = (const int8_t*)wup;
    const uint16_t* scales = (const uint16_t*)(codes + (size_t)kD * (size_t)kLR);
    const v8i32 zero_i8 = {0, 0, 0, 0, 0, 0, 0, 0};

#pragma unroll 1
    for (int sub = 0; sub < 2; ++sub) {
        for (int e = tid; e < NC * 16; e += 256) sh_mix[e >> 4][e & 15] = 0.0f;
        v04_lds_barrier();

#pragma unroll 1
        for (int cs = 0; cs < kHc; ++cs) {
            const int di = d0 + sub * 16 + l16;
            const size_t row_id = (size_t)cs * (size_t)kEmbd + (size_t)di;
            const int8_t* crow = codes + row_id * (size_t)kLR;
            const uint16_t* srow = scales + row_id * (size_t)kNbLr;

            float acc[CT][8];
#pragma unroll
            for (int t = 0; t < CT; ++t)
#pragma unroll
                for (int i = 0; i < 8; ++i) acc[t][i] = 0.0f;

            for (int b = jb; b < kNbLr; b += 8) {
                const uint4 a0 = *reinterpret_cast<const uint4*>(crow + (size_t)b * 32u + 0u);
                const uint4 a1 = *reinterpret_cast<const uint4*>(crow + (size_t)b * 32u + 16u);
                const v4i32 w0 = v4i32{(int)a0.x, (int)a0.y, (int)a0.z, (int)a0.w};
                const v4i32 w1 = v4i32{(int)a1.x, (int)a1.y, (int)a1.z, (int)a1.w};
                const float d_my = gx::tp2::h2f(srow[b]);
                float d0_sh[8];
#pragma unroll
                for (int i = 0; i < 8; ++i) d0_sh[i] = __shfl(d_my, 2 * i + hi, 32);

#pragma unroll
                for (int t = 0; t < CT; ++t) {
                    const int c = t * 16 + l16;
                    const uint4 q0 = *reinterpret_cast<const uint4*>(&lo_q[c][b * 32 + 0]);
                    const uint4 q1 = *reinterpret_cast<const uint4*>(&lo_q[c][b * 32 + 16]);
                    const v4i32 bx0 = v4i32{(int)q0.x, (int)q0.y, (int)q0.z, (int)q0.w};
                    const v4i32 bx1 = v4i32{(int)q1.x, (int)q1.y, (int)q1.z, (int)q1.w};
                    const float dx = lo_d[c][b];
                    const v8i32 D32 = v04_wmma_iu8(w1, bx1, v04_wmma_iu8(w0, bx0, zero_i8));
#pragma unroll
                    for (int i = 0; i < 8; ++i) acc[t][i] = fmaf(d0_sh[i] * dx, (float)D32[i], acc[t][i]);
                }
            }

#pragma unroll
            for (int t = 0; t < CT; ++t) {
#pragma unroll
                for (int i = 0; i < 8; ++i) V[jb][2 * i + hi][l16] = acc[t][i];
                v04_lds_barrier();
                const int mr  = tid >> 4;
                const int c16 = tid & 15;
                const int c   = t * 16 + c16;
                if (c < nc) {
                    const float g = v04_tree8(
                        V[0][mr][c16], V[1][mr][c16], V[2][mr][c16], V[3][mr][c16],
                        V[4][mr][c16], V[5][mr][c16], V[6][mr][c16], V[7][mr][c16]);
                    const size_t gj = (size_t)cs * (size_t)kEmbd + (size_t)(d0 + sub * 16 + mr);
                    const float xn = (R_t[(size_t)(t0 + c) * (size_t)kD + gj] * sh_rs[c][cs]) * gamma[gj];
                    sh_mix[c][mr] += xn * gx::tp2::sigm_f(g);
                }
                v04_lds_barrier();
            }
        }

        for (int e = tid; e < nc * 16; e += 256) {
            const int c  = e >> 4;
            const int mr = e & 15;
            const float mv = kInvHc * sh_mix[c][mr];
            const size_t oidx = (size_t)(t0 + c) * (size_t)kEmbd + (size_t)(d0 + sub * 16 + mr);
            mdst[oidx] = mv;
            if (host_mixed != nullptr) host_mixed[oidx] = mv;
        }
        if (sub == 0) v04_lds_barrier();
    }

    if (mq8 != nullptr) {
        __syncthreads();
        for (int c = jb; c < nc; c += 8) {
            gxi::ibq_make_warp(mdst + (size_t)(t0 + c) * (size_t)kEmbd + (size_t)d0,
                               mq8 + (size_t)(t0 + c) * (size_t)Spec::kEmbdSubBlocks + (size_t)bx, lane);
        }
    }
    if (host_mixed != nullptr) __threadfence_system();
}

// ============================================================================
// 4. Part 2B — Head-Folded Wave32 WMMA QSA Sparse Attention (T = 1..128)
//    - CRITICAL PAGER INVARIANT: every K/V/scale read routes through `gx::tp2::kv8_k/v/ksp/vsp`,
//      `kv8_ks/vs`, `kv4_eff_sc`/`kv4_unpack_g16`, and `kv_fp16_head`.
//    - CRITICAL WAR-RACE INVARIANT (GUARDRAILS §3.6 Stage 4): separate `w_max[8][16]` and
//      `w_sum[8][16]` arrays in LDS.
//    - Writes exact `kV04QsaSplits` (16) partials compatible with `k_qsa_attn_merge_s50`.
// ============================================================================

// Kernel 1 (Default 0-ULP T=1 == T=2..16 == T=17..128): Full-Group GQA-8 (35B) / GQA-12 (QFN) WMMA
template <typename Spec, int KV_MODE>
__global__ void __launch_bounds__(256, 2)
k_v04_qsa_gqa_wmma(gx::tp2::Args P,
                   const float* __restrict__ qg_t,
                   const int* __restrict__ pos_t,
                   const int* __restrict__ sel_base,
                   const int* __restrict__ nsel_t,
                   int sel_stride,
                   float* __restrict__ part_base) {
    GX_KACQ();
    static constexpr int HD  = Spec::kQsaHeadDim;
    static constexpr int KGR = Spec::kGqaRatio;
    static_assert(HD == 256 && (KGR == 8 || KGR == 12) && Spec::kLocKvHeads <= 2,
                  "k_v04_qsa_gqa_wmma expects HD=256 and GQA-8 or GQA-12");
    static_assert(KV_MODE == 0 || KV_MODE == 1 || KV_MODE == 2, "KV_MODE must be 0, 1, or 2");

    const int si   = (int)blockIdx.x;  // 0..15
    const int kvh  = (int)blockIdx.y;  // 0..kLocKvHeads-1
    const int t    = (int)blockIdx.z;  // 0..T-1
    const int tid  = (int)threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int l16  = lane & 15;
    const int half = lane >> 4;

    const int nsel   = (nsel_t != nullptr) ? nsel_t[t] : -1;
    const int sparse = (nsel > 0) ? 1 : 0;
    const int n      = sparse ? nsel : (pos_t[t] + 1);
    const int* sel   = sparse ? (sel_base + (size_t)t * (size_t)sel_stride) : nullptr;
    const int span   = (n + kV04QsaSplits - 1) / kV04QsaSplits;
    const int n_act  = (span > 0) ? ((n + span - 1) / span) : 0;
    const int s0     = si * span;

    float* tpart = part_base + (size_t)t * (size_t)Spec::kLocQHeads *
                               (size_t)kV04QsaSplits * (size_t)(2 + HD);

    if (si >= n_act) {
#pragma unroll
        for (int h = 0; h < KGR; ++h) {
            float* p = tpart + ((size_t)(kvh * KGR + h) * (size_t)kV04QsaSplits + (size_t)si) * (2 + HD);
            p[2 + tid] = 0.0f;
            if (tid == 0) { p[0] = -1e30f; p[1] = 0.0f; }
        }
        return;
    }

    // Exact 32,512 B total LDS (<= 32,768 B -> 2 WGs/CU!), 0 bank conflicts, separate w_max/w_sum!
    __shared__ __align__(16) _Float16 smQ[16][256];       //  8,192 B (XOR-swizzled u4)
    __shared__ union {
        __align__(16) uint8_t  K_i8[64][256];             // 16,384 B (INT8 64-key coalesced burst)
        __align__(16) uint2    K_u2[128][16];             // 16,384 B (NVFP4 128-key coalesced burst)
        __align__(16) _Float16 V[2][16][256];             // 16,384 B (ping-pong XOR-swizzled V)
    } smKV;                                               // 16,384 B
    __shared__ union {
        __align__(16) _Float16 P[8][16][24];              //  6,144 B (0-conflict ds_load_b128)
        float    S_half[4][16][16];                       //  4,096 B (INT8 split-D combine)
        uint16_t K_nvsc[128][10];                         //  2,560 B (NVFP4 raw 20B scale blocks)
    } smPS;                                               //  6,144 B
    __shared__ union {
        struct {
            float w_max[8][16];                           //    512 B (separate -> 0 WAR race!)
            float w_sum[8][16];                           //    512 B
        } red;                                            //  1,024 B
        float K_sc[64][4];                                //  1,024 B (INT8 scales, disjoint lifetime)
    } smR;                                                //  1,024 B
    __shared__ float sm_m[16];                            //     64 B
    __shared__ float sm_mnew[16];                         //     64 B
    __shared__ float sm_l[16];                            //     64 B
    __shared__ float sm_alpha[16];                        //     64 B
    __shared__ int   smCell[128];                         //    512 B

    const float* qg = qg_t + (size_t)t * (size_t)Spec::kQsaQLoc + (size_t)(kvh * KGR) * (2 * HD);
    const int q_u4 = tid >> 3;  // 0..31
    const int q_in = tid & 7;   // 0..7
#pragma unroll
    for (int h = 0; h < 16; ++h) {
        const int swz_q = ((q_u4 ^ (h & 7)) << 3) | q_in;
        if (h < KGR) {
            smQ[h][swz_q] = v04_clamp_f16(qg[(size_t)h * (2 * HD) + (size_t)tid]);
        } else {
            smQ[h][swz_q] = (_Float16)0.0f;
        }
    }
    if (tid < 16) {
        sm_m[tid]     = -1e30f;
        sm_l[tid]     = 0.0f;
        sm_alpha[tid] = 0.0f;
    }

    v8f32 accO[2] = {{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f},
                     {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f}};

    const int ld_j  = tid >> 4;                 // 0..15 key within 16-key sub-tile
    const int ld_g  = tid & 15;                 // 0..15 dim-group of 16 elems
    const int ld_d0 = ld_g * 16;
    const int ld_sg = ld_g >> 2;                // 0..3 INT8 scale group
    const int v_u4  = ld_g * 2 + (ld_j >> 3);   // 0..31 uint4 index along smKV.V row
    const int v_in  = ld_j & 7;                 // 0..7 half within uint4
    const int k_j   = wid * 16 + l16;           // 0..127 key owned by this lane
    const int w_k   = wid & 3;                  // 0..3 (INT8 64-key split-D)
    const int w_d   = wid >> 2;                 // 0..1 (dims 0..127 vs 128..255)
    const size_t fp16_kv_off = (KV_MODE == 0)
        ? ((size_t)gx::tp2::kv_fp16_head(P, kvh) * (size_t)gx::tp2::kMaxPos)
        : 0u;

    auto fetch_v_raw = [&](int cell, bool valid, uint4& raw, float& sc) {
        raw = make_uint4(0u, 0u, 0u, 0u);
        sc  = 0.0f;
        if (!valid) return;
        if constexpr (KV_MODE == 2 && Spec::kAllowNvfp4Kv) {
            uint2 u2;
            __builtin_memcpy(&u2, gx::tp2::kv8_v(P, cell, kvh) + ld_g * 8, 8);
            raw.x = u2.x; raw.y = u2.y;
            sc = gx::tp2::kv4_eff_sc(gx::tp2::kv8_vsp(P, cell, kvh), ld_g);
        } else if constexpr (KV_MODE == 1) {
            raw = *reinterpret_cast<const uint4*>(gx::tp2::kv8_v(P, cell, kvh) + ld_d0);
            sc  = gx::tp2::kv8_vs(P, cell, ld_sg, kvh);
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
        if constexpr (KV_MODE == 2 && Spec::kAllowNvfp4Kv) {
            _Float16 tmp[16];
            gx::tp2::kv4_unpack_g16(raw.x, raw.y, sc, tmp);
#pragma unroll
            for (int dk = 0; dk < 16; ++dk) {
                const int swz_u4 = v_u4 ^ (dk & 7);
                smKV.V[buf][dk][(swz_u4 << 3) | v_in] = tmp[dk];
            }
        } else if constexpr (KV_MODE == 1) {
            const v16f16 rv = v04_unpack_i8_u4_to_f16(raw);
#pragma unroll
            for (int dk = 0; dk < 16; ++dk) {
                const int swz_u4 = v_u4 ^ (dk & 7);
                smKV.V[buf][dk][(swz_u4 << 3) | v_in] = (_Float16)(sc * (float)rv[dk]);
            }
        } else {
            const __half* vr = P.vc + (fp16_kv_off + (size_t)cell) * HD + ld_d0;
            const uint4 lo = *reinterpret_cast<const uint4*>(vr);
            const uint4 hi = *reinterpret_cast<const uint4*>(vr + 8);
            const v16f16 vv = v04_u4x2_to_v16f16(lo, hi);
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
        return v04_u4x2_to_v16f16(
            *reinterpret_cast<const uint4*>(&smKV.V[buf][l16][swz_lo]),
            *reinterpret_cast<const uint4*>(&smKV.V[buf][l16][swz_hi]));
    };

    __syncthreads();

    const int s1 = (n < s0 + span) ? n : (s0 + span);
    for (int t0 = s0; t0 < s1; t0 += 128) {
        const int cnt128 = (s1 - t0 < 128) ? (s1 - t0) : 128;
        const int nsub   = (cnt128 + 15) >> 4;
        if (tid < cnt128) smCell[tid] = sparse ? sel[t0 + tid] : (t0 + tid);
        __syncthreads();

        // ---- Step 1: Coalesced Pager-Invariant K Load + Exact FP32-Scaled Q @ K^T WMMA ----
        const bool k_valid = (k_j < cnt128);
        v8f32 s_acc = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

        if constexpr (KV_MODE == 2 && Spec::kAllowNvfp4Kv) {
#pragma unroll 1
            for (int sub = 0; sub < 8; ++sub) {
                const int r = sub * 16 + ld_j;
                const int swz_g = ld_g ^ (r & 15);
                uint2 u2 = make_uint2(0u, 0u);
                if (r < cnt128) {
                    __builtin_memcpy(&u2, gx::tp2::kv8_k(P, smCell[r], kvh) + ld_g * 8, 8);
                }
                smKV.K_u2[r][swz_g] = u2;
            }
            if (tid < 128) {
                if (tid < cnt128) {
                    const uint16_t* sp = reinterpret_cast<const uint16_t*>(
                        gx::tp2::kv8_ksp(P, smCell[tid], kvh));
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
                const v16f16 aq = v04_u4x2_to_v16f16(
                    *reinterpret_cast<const uint4*>(&smQ[l16][swz_lo]),
                    *reinterpret_cast<const uint4*>(&smQ[l16][swz_hi]));
                const uint2 u2 = smKV.K_u2[k_j][kg ^ (k_j & 15)];
                const v16f16 bk = v04_unpack_nvfp4_u2_to_f16(u2.x, u2.y);
                const float ksc = k_valid
                    ? gx::tp2::kv4_eff_sc(reinterpret_cast<const __half*>(smPS.K_nvsc[k_j]), kg)
                    : 0.0f;
                const v8f32 z = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
                const v8f32 g_acc = v04_wmma_f16(aq, bk, z);
#pragma unroll
                for (int i = 0; i < 8; ++i) s_acc[i] = fmaf(g_acc[i], ksc, s_acc[i]);
            }
            v04_lds_barrier();
        } else if constexpr (KV_MODE == 1) {
#pragma unroll 1
            for (int h64 = 0; h64 < 2; ++h64) {
                const int base64 = h64 * 64;
                if (base64 >= cnt128) break;
#pragma unroll
                for (int sub = 0; sub < 4; ++sub) {
                    const int r = sub * 16 + ld_j;
                    const int idx = base64 + r;
                    const int swz_g = ld_g ^ (r & 7);
                    uint4 qv = make_uint4(0u, 0u, 0u, 0u);
                    if (idx < cnt128) {
                        qv = *reinterpret_cast<const uint4*>(gx::tp2::kv8_k(P, smCell[idx], kvh) + ld_d0);
                    }
                    *reinterpret_cast<uint4*>(&smKV.K_i8[r][swz_g * 16]) = qv;
                }
                {
                    const int r = tid >> 2;
                    const int sg = tid & 3;
                    const int idx = base64 + r;
                    smR.K_sc[r][sg] = (idx < cnt128) ? gx::tp2::kv8_ks(P, smCell[idx], sg, kvh) : 0.0f;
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
                        const v16f16 aq = v04_u4x2_to_v16f16(
                            *reinterpret_cast<const uint4*>(&smQ[l16][swz_lo]),
                            *reinterpret_cast<const uint4*>(&smQ[l16][swz_hi]));
                        const int swz_kg = kg ^ (r_loc & 7);
                        const uint4 raw_k = *reinterpret_cast<const uint4*>(&smKV.K_i8[r_loc][swz_kg * 16]);
                        const v16f16 bk = v04_unpack_i8_u4_to_f16(raw_k);
                        g_acc = v04_wmma_f16(aq, bk, g_acc);
                    }
#pragma unroll
                    for (int i = 0; i < 8; ++i) h_acc[i] = fmaf(g_acc[i], ksc, h_acc[i]);
                }
                if (w_d != h64) {
#pragma unroll
                    for (int i = 0; i < 8; ++i) smPS.S_half[w_k][i * 2 + half][l16] = h_acc[i];
                }
                v04_lds_barrier();
                if (w_d == h64) {
#pragma unroll
                    for (int i = 0; i < 8; ++i) s_acc[i] = h_acc[i] + smPS.S_half[w_k][i * 2 + half][l16];
                }
                v04_lds_barrier();
            }
        } else {
            // KV_MODE == 0 (FP16 KV)
            const int cell_k = k_valid ? smCell[k_j] : 0;
            const __half* kr = k_valid ? (P.kc + (fp16_kv_off + (size_t)cell_k) * HD) : nullptr;
#pragma unroll 1
            for (int kg = 0; kg < 16; ++kg) {
                const int swz_lo = ((2 * kg) ^ (l16 & 7)) << 3;
                const int swz_hi = ((2 * kg + 1) ^ (l16 & 7)) << 3;
                const v16f16 aq = v04_u4x2_to_v16f16(
                    *reinterpret_cast<const uint4*>(&smQ[l16][swz_lo]),
                    *reinterpret_cast<const uint4*>(&smQ[l16][swz_hi]));
                v16f16 bk = {0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0};
                if (k_valid) {
                    const uint4 lo = *reinterpret_cast<const uint4*>(kr + kg * 16);
                    const uint4 hi = *reinterpret_cast<const uint4*>(kr + kg * 16 + 8);
                    bk = v04_u4x2_to_v16f16(lo, hi);
                }
                s_acc = v04_wmma_f16(aq, bk, s_acc);
            }
        }

        // ---- Step 2: Race-Free Online Softmax (Separate w_max / w_sum Arrays!) ----
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int row = i * 2 + half;
            const float sc = (row < KGR && k_valid) ? (s_acc[i] * 0.0625f) : -1e30f;
            s_acc[i] = sc;
            float rmax = sc;
            rmax = fmaxf(rmax, __shfl_xor(rmax, 8, 32));
            rmax = fmaxf(rmax, __shfl_xor(rmax, 4, 32));
            rmax = fmaxf(rmax, __shfl_xor(rmax, 2, 32));
            rmax = fmaxf(rmax, __shfl_xor(rmax, 1, 32));
            if (l16 == 0) smR.red.w_max[wid][row] = rmax;
        }
        v04_lds_barrier();

        if (tid < 16) {
            const float tmax = fmaxf(
                fmaxf(fmaxf(smR.red.w_max[0][tid], smR.red.w_max[1][tid]),
                      fmaxf(smR.red.w_max[2][tid], smR.red.w_max[3][tid])),
                fmaxf(fmaxf(smR.red.w_max[4][tid], smR.red.w_max[5][tid]),
                      fmaxf(smR.red.w_max[6][tid], smR.red.w_max[7][tid])));
            const float mold = sm_m[tid];
            const float mnew = fmaxf(mold, tmax);
            sm_mnew[tid]  = mnew;
            sm_alpha[tid] = (t0 == s0 || tid >= KGR) ? 0.0f : __expf(mold - mnew);
        }
        v04_lds_barrier();

#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int row = i * 2 + half;
            const float mnew = sm_mnew[row];
            const float e = (row < KGR && k_valid) ? __expf(s_acc[i] - mnew) : 0.0f;
            smPS.P[wid][row][l16] = (_Float16)e;
            float rsum = e;
            rsum += __shfl_xor(rsum, 8, 32);
            rsum += __shfl_xor(rsum, 4, 32);
            rsum += __shfl_xor(rsum, 2, 32);
            rsum += __shfl_xor(rsum, 1, 32);
            if (l16 == 0) smR.red.w_sum[wid][row] = rsum;
        }
        if (t0 > s0) {
#pragma unroll
            for (int dt = 0; dt < 2; ++dt) {
#pragma unroll
                for (int i = 0; i < 8; ++i) accO[dt][i] *= sm_alpha[i * 2 + half];
            }
        }
        v04_lds_barrier();

        if (tid < 16) {
            const float tsum = v04_tree8(
                smR.red.w_sum[0][tid], smR.red.w_sum[1][tid],
                smR.red.w_sum[2][tid], smR.red.w_sum[3][tid],
                smR.red.w_sum[4][tid], smR.red.w_sum[5][tid],
                smR.red.w_sum[6][tid], smR.red.w_sum[7][tid]);
            sm_m[tid] = sm_mnew[tid];
            sm_l[tid] = sm_l[tid] * sm_alpha[tid] + tsum;
        }

        // ---- Step 3: Ping-Pong Double-Buffered XOR smKV.V[2] P @ V WMMA ----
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
            v04_lds_barrier();

            for (int s = 0; s < nsub; ++s) {
                const int cur = s & 1;
                const int nxt = cur ^ 1;
                const v16f16 ap  = v04_ld_v16f16(&smPS.P[s][l16][0]);
                const v16f16 bv0 = ld_v_frag(cur, wid * 2 + 0);
                const v16f16 bv1 = ld_v_frag(cur, wid * 2 + 1);
                accO[0] = v04_wmma_f16(ap, bv0, accO[0]);
                accO[1] = v04_wmma_f16(ap, bv1, accO[1]);
                if (s + 1 < nsub) {
                    const int cur_nxt = (s + 1) * 16 + ld_j;
                    const bool ok_nxt = (cur_nxt < cnt128);
                    store_v_to_sm(nxt, ok_nxt ? smCell[cur_nxt] : 0, ok_nxt, v_raw, v_sc);
                    if (s + 2 < nsub) {
                        const int idx2 = (s + 2) * 16 + ld_j;
                        const bool ok2 = (idx2 < cnt128);
                        fetch_v_raw(ok2 ? smCell[idx2] : 0, ok2, v_raw, v_sc);
                    }
                    v04_lds_barrier();
                }
            }
        }
        if (t0 + 128 < s1) v04_lds_barrier();
    }

    // ---- Step 4: Emit 16-split partials compatible with `k_qsa_attn_merge_s50` ----
#pragma unroll
    for (int dt = 0; dt < 2; ++dt) {
        const int col_d = wid * 32 + dt * 16 + l16;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int h = i * 2 + half;
            if (h < KGR) {
                float* p = tpart + ((size_t)(kvh * KGR + h) * (size_t)kV04QsaSplits + (size_t)si) * (2 + HD);
                p[2 + col_d] = accO[dt][i];
                if (col_d == 0) {
                    p[0] = sm_m[h];
                    p[1] = sm_l[h];
                }
            }
        }
    }
}

// Kernel 2 (Opt-In `GX_V04_QSA_PAIR=1` BitDecoding A/B for 35B GQA-8 `T >= 2`):
// Packs 2 tokens x 8 Q-heads = 16 active rows (100% M=16 WMMA fill!) per `(split, kvh, tok_pair)`!
// Supports BOTH dense causal AND sparse GVR (on-device per-split union with per-key active mask).
template <typename Spec, int KV_MODE>
__global__ void __launch_bounds__(256, 2)
k_v04_qsa_pair_wmma(gx::tp2::Args P, int T,
                    const float* __restrict__ qg_t,
                    const int* __restrict__ pos_t,
                    const int* __restrict__ sel_base,
                    const int* __restrict__ nsel_t,
                    int sel_stride,
                    float* __restrict__ part_base) {
    GX_KACQ();
    static constexpr int HD  = Spec::kQsaHeadDim;
    static constexpr int KGR = Spec::kGqaRatio;
    static_assert(HD == 256 && KGR == 8 && Spec::kLocKvHeads <= 2,
                  "k_v04_qsa_pair_wmma expects HD=256 and GQA-8");
    static_assert(KV_MODE == 0 || KV_MODE == 1 || KV_MODE == 2, "KV_MODE must be 0, 1, or 2");

    const int si    = (int)blockIdx.x;  // 0..15
    const int kvh   = (int)blockIdx.y;  // 0..kLocKvHeads-1
    const int pi    = (int)blockIdx.z;  // 0..(T+1)/2 - 1
    const int ta    = 2 * pi;
    if (ta >= T) return;
    const int tb    = ta + 1;
    const bool has_b = (tb < T);

    const int tid  = (int)threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int l16  = lane & 15;
    const int half = lane >> 4;

    const int pos_a  = pos_t[ta];
    const int pos_b  = has_b ? pos_t[tb] : pos_a;
    const int nsel_a = (nsel_t != nullptr) ? nsel_t[ta] : -1;
    const int nsel_b = (has_b && nsel_t != nullptr) ? nsel_t[tb] : -1;
    const bool sp_a  = (nsel_a > 0);
    const bool sp_b  = (has_b && nsel_b > 0);
    const bool any_sp = sp_a || sp_b;

    const int* sel_a = sp_a ? (sel_base + (size_t)ta * (size_t)sel_stride) : nullptr;
    const int* sel_b = sp_b ? (sel_base + (size_t)tb * (size_t)sel_stride) : nullptr;

    // Dense split range (shared across pair); sparse split ranges per token
    const int n_a    = sp_a ? nsel_a : (pos_a + 1);
    const int n_b    = has_b ? (sp_b ? nsel_b : (pos_b + 1)) : 0;
    const int n_max  = (n_a > n_b) ? n_a : n_b;
    const int span_d = (n_max + kV04QsaSplits - 1) / kV04QsaSplits;
    const int s0_d   = si * span_d;
    const int s1_d   = (s0_d < n_max) ? ((n_max < s0_d + span_d) ? n_max : (s0_d + span_d)) : s0_d;

    const int span_a = (n_a + kV04QsaSplits - 1) / kV04QsaSplits;
    const int s0_a   = si * span_a;
    const int s1_a   = (s0_a < n_a) ? ((n_a < s0_a + span_a) ? n_a : (s0_a + span_a)) : s0_a;

    const int span_b = has_b ? ((n_b + kV04QsaSplits - 1) / kV04QsaSplits) : 0;
    const int s0_b   = has_b ? (si * span_b) : 0;
    const int s1_b   = (has_b && s0_b < n_b) ? ((n_b < s0_b + span_b) ? n_b : (s0_b + span_b)) : s0_b;

    const bool active_split = any_sp ? ((s0_a < s1_a) || (s0_b < s1_b)) : (s0_d < s1_d);

    float* tpart_a = part_base + (size_t)ta * (size_t)Spec::kLocQHeads *
                                 (size_t)kV04QsaSplits * (size_t)(2 + HD);
    float* tpart_b = has_b ? (part_base + (size_t)tb * (size_t)Spec::kLocQHeads *
                                          (size_t)kV04QsaSplits * (size_t)(2 + HD))
                           : nullptr;

    if (!active_split) {
#pragma unroll
        for (int h = 0; h < KGR; ++h) {
            float* pa = tpart_a + ((size_t)(kvh * KGR + h) * (size_t)kV04QsaSplits + (size_t)si) * (2 + HD);
            pa[2 + tid] = 0.0f;
            if (tid == 0) { pa[0] = -1e30f; pa[1] = 0.0f; }
            if (has_b) {
                float* pb = tpart_b + ((size_t)(kvh * KGR + h) * (size_t)kV04QsaSplits + (size_t)si) * (2 + HD);
                pb[2 + tid] = 0.0f;
                if (tid == 0) { pb[0] = -1e30f; pb[1] = 0.0f; }
            }
        }
        return;
    }

    // Exact 32,640 B total LDS (<= 32,768 B -> 2 WGs/CU!), separate w_max/w_sum!
    __shared__ __align__(16) _Float16 smQ[16][256];       //  8,192 B
    __shared__ union {
        __align__(16) uint8_t  K_i8[64][256];             // 16,384 B
        __align__(16) uint2    K_u2[128][16];             // 16,384 B
        __align__(16) _Float16 V[2][16][256];             // 16,384 B
    } smKV;                                               // 16,384 B
    __shared__ union {
        __align__(16) _Float16 P[8][16][24];              //  6,144 B
        float    S_half[4][16][16];                       //  4,096 B
        uint16_t K_nvsc[128][10];                         //  2,560 B
    } smPS;                                               //  6,144 B
    __shared__ union {
        struct {
            float w_max[8][16];                           //    512 B (separate -> 0 WAR race!)
            float w_sum[8][16];                           //    512 B
        } red;                                            //  1,024 B
        float K_sc[64][4];                                //  1,024 B
    } smR;                                                //  1,024 B
    __shared__ float   sm_m[16];                          //     64 B
    __shared__ float   sm_mnew[16];                       //     64 B
    __shared__ float   sm_l[16];                          //     64 B
    __shared__ float   sm_alpha[16];                      //     64 B
    __shared__ int     smCell[128];                       //    512 B
    __shared__ uint8_t smFl[128];                         //    128 B
    __shared__ int     smCnt[4];                          //     16 B (chunk cnt, ia, ib)

    const float* qA = qg_t + (size_t)ta * (size_t)Spec::kQsaQLoc + (size_t)(kvh * KGR) * (2 * HD);
    const float* qB = has_b ? (qg_t + (size_t)tb * (size_t)Spec::kQsaQLoc + (size_t)(kvh * KGR) * (2 * HD))
                            : nullptr;
    const int q_u4 = tid >> 3;
    const int q_in = tid & 7;
#pragma unroll
    for (int h = 0; h < KGR; ++h) {
        const int swz_q = ((q_u4 ^ (h & 7)) << 3) | q_in;
        smQ[h][swz_q] = v04_clamp_f16(qA[(size_t)h * (2 * HD) + (size_t)tid]);
        smQ[KGR + h][swz_q] = has_b ? v04_clamp_f16(qB[(size_t)h * (2 * HD) + (size_t)tid]) : (_Float16)0.0f;
    }
    if (tid < 16) {
        sm_m[tid]     = -1e30f;
        sm_l[tid]     = 0.0f;
        sm_alpha[tid] = 0.0f;
    }
    if (tid == 0) {
        smCnt[0] = 0;
        smCnt[1] = s0_a;
        smCnt[2] = s0_b;
        smCnt[3] = 0;
    }

    v8f32 accO[2] = {{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f},
                     {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f}};

    const int ld_j  = tid >> 4;
    const int ld_g  = tid & 15;
    const int ld_d0 = ld_g * 16;
    const int ld_sg = ld_g >> 2;
    const int v_u4  = ld_g * 2 + (ld_j >> 3);
    const int v_in  = ld_j & 7;
    const int k_j   = wid * 16 + l16;
    const int w_k   = wid & 3;
    const int w_d   = wid >> 2;
    const size_t fp16_kv_off = (KV_MODE == 0)
        ? ((size_t)gx::tp2::kv_fp16_head(P, kvh) * (size_t)gx::tp2::kMaxPos)
        : 0u;

    auto fetch_v_raw = [&](int cell, bool valid, uint4& raw, float& sc) {
        raw = make_uint4(0u, 0u, 0u, 0u);
        sc  = 0.0f;
        if (!valid) return;
        if constexpr (KV_MODE == 2 && Spec::kAllowNvfp4Kv) {
            uint2 u2;
            __builtin_memcpy(&u2, gx::tp2::kv8_v(P, cell, kvh) + ld_g * 8, 8);
            raw.x = u2.x; raw.y = u2.y;
            sc = gx::tp2::kv4_eff_sc(gx::tp2::kv8_vsp(P, cell, kvh), ld_g);
        } else if constexpr (KV_MODE == 1) {
            raw = *reinterpret_cast<const uint4*>(gx::tp2::kv8_v(P, cell, kvh) + ld_d0);
            sc  = gx::tp2::kv8_vs(P, cell, ld_sg, kvh);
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
        if constexpr (KV_MODE == 2 && Spec::kAllowNvfp4Kv) {
            _Float16 tmp[16];
            gx::tp2::kv4_unpack_g16(raw.x, raw.y, sc, tmp);
#pragma unroll
            for (int dk = 0; dk < 16; ++dk) {
                const int swz_u4 = v_u4 ^ (dk & 7);
                smKV.V[buf][dk][(swz_u4 << 3) | v_in] = tmp[dk];
            }
        } else if constexpr (KV_MODE == 1) {
            const v16f16 rv = v04_unpack_i8_u4_to_f16(raw);
#pragma unroll
            for (int dk = 0; dk < 16; ++dk) {
                const int swz_u4 = v_u4 ^ (dk & 7);
                smKV.V[buf][dk][(swz_u4 << 3) | v_in] = (_Float16)(sc * (float)rv[dk]);
            }
        } else {
            const __half* vr = P.vc + (fp16_kv_off + (size_t)cell) * HD + ld_d0;
            const uint4 lo = *reinterpret_cast<const uint4*>(vr);
            const uint4 hi = *reinterpret_cast<const uint4*>(vr + 8);
            const v16f16 vv = v04_u4x2_to_v16f16(lo, hi);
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
        return v04_u4x2_to_v16f16(
            *reinterpret_cast<const uint4*>(&smKV.V[buf][l16][swz_lo]),
            *reinterpret_cast<const uint4*>(&smKV.V[buf][l16][swz_hi]));
    };

    __syncthreads();

    int dense_t0 = s0_d;
    bool is_first = true;
    while (true) {
        int cnt128 = 0;
        // Populate next <= 128 union (smCell, smFl) entries (zero WAR races!)
        if (!any_sp) {
            if (dense_t0 >= s1_d) break;
            cnt128 = (s1_d - dense_t0 < 128) ? (s1_d - dense_t0) : 128;
            if (tid < cnt128) {
                const int idx = dense_t0 + tid;
                smCell[tid] = idx;
                smFl[tid]   = (uint8_t)((idx <= pos_a ? 1u : 0u) |
                                        ((has_b && idx <= pos_b) ? 2u : 0u));
            }
            dense_t0 += cnt128;
            __syncthreads();
        } else {
            if (tid == 0) {
                int ia = smCnt[1];
                int ib = smCnt[2];
                int cnt = 0;
                while (cnt < 128 && (ia < s1_a || ib < s1_b)) {
                    const int ca = (ia < s1_a) ? (sp_a ? sel_a[ia] : ia) : 0x7FFFFFFF;
                    const int cb = (ib < s1_b) ? (sp_b ? sel_b[ib] : ib) : 0x7FFFFFFF;
                    if (ca == cb) {
                        smCell[cnt] = ca;
                        smFl[cnt]   = 3u;
                        ++ia; ++ib;
                    } else if (ca < cb) {
                        smCell[cnt] = ca;
                        smFl[cnt]   = 1u;
                        ++ia;
                    } else {
                        smCell[cnt] = cb;
                        smFl[cnt]   = 2u;
                        ++ib;
                    }
                    ++cnt;
                }
                smCnt[0] = cnt;
                smCnt[1] = ia;
                smCnt[2] = ib;
            }
            __syncthreads();
            cnt128 = smCnt[0];
            if (cnt128 <= 0) break;
        }
        const int nsub   = (cnt128 + 15) >> 4;
        const bool k_valid = (k_j < cnt128);
        const uint8_t fl_k = k_valid ? smFl[k_j] : 0u;
        v8f32 s_acc = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

        if constexpr (KV_MODE == 2 && Spec::kAllowNvfp4Kv) {
#pragma unroll 1
            for (int sub = 0; sub < 8; ++sub) {
                const int r = sub * 16 + ld_j;
                const int swz_g = ld_g ^ (r & 15);
                uint2 u2 = make_uint2(0u, 0u);
                if (r < cnt128) {
                    __builtin_memcpy(&u2, gx::tp2::kv8_k(P, smCell[r], kvh) + ld_g * 8, 8);
                }
                smKV.K_u2[r][swz_g] = u2;
            }
            if (tid < 128) {
                if (tid < cnt128) {
                    const uint16_t* sp = reinterpret_cast<const uint16_t*>(
                        gx::tp2::kv8_ksp(P, smCell[tid], kvh));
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
                const v16f16 aq = v04_u4x2_to_v16f16(
                    *reinterpret_cast<const uint4*>(&smQ[l16][swz_lo]),
                    *reinterpret_cast<const uint4*>(&smQ[l16][swz_hi]));
                const uint2 u2 = smKV.K_u2[k_j][kg ^ (k_j & 15)];
                const v16f16 bk = v04_unpack_nvfp4_u2_to_f16(u2.x, u2.y);
                const float ksc = k_valid
                    ? gx::tp2::kv4_eff_sc(reinterpret_cast<const __half*>(smPS.K_nvsc[k_j]), kg)
                    : 0.0f;
                const v8f32 z = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
                const v8f32 g_acc = v04_wmma_f16(aq, bk, z);
#pragma unroll
                for (int i = 0; i < 8; ++i) s_acc[i] = fmaf(g_acc[i], ksc, s_acc[i]);
            }
            v04_lds_barrier();
        } else if constexpr (KV_MODE == 1) {
#pragma unroll 1
            for (int h64 = 0; h64 < 2; ++h64) {
                const int base64 = h64 * 64;
                if (base64 >= cnt128) break;
#pragma unroll
                for (int sub = 0; sub < 4; ++sub) {
                    const int r = sub * 16 + ld_j;
                    const int idx = base64 + r;
                    const int swz_g = ld_g ^ (r & 7);
                    uint4 qv = make_uint4(0u, 0u, 0u, 0u);
                    if (idx < cnt128) {
                        qv = *reinterpret_cast<const uint4*>(gx::tp2::kv8_k(P, smCell[idx], kvh) + ld_d0);
                    }
                    *reinterpret_cast<uint4*>(&smKV.K_i8[r][swz_g * 16]) = qv;
                }
                {
                    const int r = tid >> 2;
                    const int sg = tid & 3;
                    const int idx = base64 + r;
                    smR.K_sc[r][sg] = (idx < cnt128) ? gx::tp2::kv8_ks(P, smCell[idx], sg, kvh) : 0.0f;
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
                        const v16f16 aq = v04_u4x2_to_v16f16(
                            *reinterpret_cast<const uint4*>(&smQ[l16][swz_lo]),
                            *reinterpret_cast<const uint4*>(&smQ[l16][swz_hi]));
                        const int swz_kg = kg ^ (r_loc & 7);
                        const uint4 raw_k = *reinterpret_cast<const uint4*>(&smKV.K_i8[r_loc][swz_kg * 16]);
                        const v16f16 bk = v04_unpack_i8_u4_to_f16(raw_k);
                        g_acc = v04_wmma_f16(aq, bk, g_acc);
                    }
#pragma unroll
                    for (int i = 0; i < 8; ++i) h_acc[i] = fmaf(g_acc[i], ksc, h_acc[i]);
                }
                if (w_d != h64) {
#pragma unroll
                    for (int i = 0; i < 8; ++i) smPS.S_half[w_k][i * 2 + half][l16] = h_acc[i];
                }
                v04_lds_barrier();
                if (w_d == h64) {
#pragma unroll
                    for (int i = 0; i < 8; ++i) s_acc[i] = h_acc[i] + smPS.S_half[w_k][i * 2 + half][l16];
                }
                v04_lds_barrier();
            }
        } else {
            const int cell_k = k_valid ? smCell[k_j] : 0;
            const __half* kr = k_valid ? (P.kc + (fp16_kv_off + (size_t)cell_k) * HD) : nullptr;
#pragma unroll 1
            for (int kg = 0; kg < 16; ++kg) {
                const int swz_lo = ((2 * kg) ^ (l16 & 7)) << 3;
                const int swz_hi = ((2 * kg + 1) ^ (l16 & 7)) << 3;
                const v16f16 aq = v04_u4x2_to_v16f16(
                    *reinterpret_cast<const uint4*>(&smQ[l16][swz_lo]),
                    *reinterpret_cast<const uint4*>(&smQ[l16][swz_hi]));
                v16f16 bk = {0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0};
                if (k_valid) {
                    const uint4 lo = *reinterpret_cast<const uint4*>(kr + kg * 16);
                    const uint4 hi = *reinterpret_cast<const uint4*>(kr + kg * 16 + 8);
                    bk = v04_u4x2_to_v16f16(lo, hi);
                }
                s_acc = v04_wmma_f16(aq, bk, s_acc);
            }
        }

        // ---- Step 2: Separate w_max / w_sum Online Softmax with Per-Key Token Mask ----
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int row = i * 2 + half;
            const bool active = (row < KGR) || has_b;
            const uint8_t qbit = (row < KGR) ? 1u : 2u;
            const float sc = (active && k_valid && ((fl_k & qbit) != 0u)) ? (s_acc[i] * 0.0625f) : -1e30f;
            s_acc[i] = sc;
            float rmax = sc;
            rmax = fmaxf(rmax, __shfl_xor(rmax, 8, 32));
            rmax = fmaxf(rmax, __shfl_xor(rmax, 4, 32));
            rmax = fmaxf(rmax, __shfl_xor(rmax, 2, 32));
            rmax = fmaxf(rmax, __shfl_xor(rmax, 1, 32));
            if (l16 == 0) smR.red.w_max[wid][row] = rmax;
        }
        v04_lds_barrier();

        if (tid < 16) {
            const float tmax = fmaxf(
                fmaxf(fmaxf(smR.red.w_max[0][tid], smR.red.w_max[1][tid]),
                      fmaxf(smR.red.w_max[2][tid], smR.red.w_max[3][tid])),
                fmaxf(fmaxf(smR.red.w_max[4][tid], smR.red.w_max[5][tid]),
                      fmaxf(smR.red.w_max[6][tid], smR.red.w_max[7][tid])));
            const float mold = sm_m[tid];
            const float mnew = fmaxf(mold, tmax);
            sm_mnew[tid] = mnew;
            const bool row_on = (tid < KGR) || has_b;
            sm_alpha[tid] = (is_first || !row_on || mold <= -1e29f) ? 0.0f : __expf(mold - mnew);
        }
        v04_lds_barrier();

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
            if (l16 == 0) smR.red.w_sum[wid][row] = rsum;
        }
        if (!is_first) {
#pragma unroll
            for (int dt = 0; dt < 2; ++dt) {
#pragma unroll
                for (int i = 0; i < 8; ++i) accO[dt][i] *= sm_alpha[i * 2 + half];
            }
        }
        v04_lds_barrier();

        if (tid < 16) {
            const float tsum = v04_tree8(
                smR.red.w_sum[0][tid], smR.red.w_sum[1][tid],
                smR.red.w_sum[2][tid], smR.red.w_sum[3][tid],
                smR.red.w_sum[4][tid], smR.red.w_sum[5][tid],
                smR.red.w_sum[6][tid], smR.red.w_sum[7][tid]);
            sm_m[tid] = sm_mnew[tid];
            sm_l[tid] = sm_l[tid] * sm_alpha[tid] + tsum;
        }
        is_first = false;

        // ---- Step 3: Ping-Pong Double-Buffered XOR smKV.V[2] P @ V WMMA ----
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
            v04_lds_barrier();

            for (int s = 0; s < nsub; ++s) {
                const int cur = s & 1;
                const int nxt = cur ^ 1;
                const v16f16 ap  = v04_ld_v16f16(&smPS.P[s][l16][0]);
                const v16f16 bv0 = ld_v_frag(cur, wid * 2 + 0);
                const v16f16 bv1 = ld_v_frag(cur, wid * 2 + 1);
                accO[0] = v04_wmma_f16(ap, bv0, accO[0]);
                accO[1] = v04_wmma_f16(ap, bv1, accO[1]);
                if (s + 1 < nsub) {
                    const int cur_nxt = (s + 1) * 16 + ld_j;
                    const bool ok_nxt = (cur_nxt < cnt128);
                    store_v_to_sm(nxt, ok_nxt ? smCell[cur_nxt] : 0, ok_nxt, v_raw, v_sc);
                    if (s + 2 < nsub) {
                        const int idx2 = (s + 2) * 16 + ld_j;
                        const bool ok2 = (idx2 < cnt128);
                        fetch_v_raw(ok2 ? smCell[idx2] : 0, ok2, v_raw, v_sc);
                    }
                    v04_lds_barrier();
                }
            }
        }
        v04_lds_barrier();
    }

    // ---- Step 4: Emit 16-split partials for BOTH ta and tb (if has_b) ----
#pragma unroll
    for (int dt = 0; dt < 2; ++dt) {
        const int col_d = wid * 32 + dt * 16 + l16;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int row = i * 2 + half;
            if (row < KGR) {
                float* pa = tpart_a + ((size_t)(kvh * KGR + row) * (size_t)kV04QsaSplits + (size_t)si) * (2 + HD);
                pa[2 + col_d] = accO[dt][i];
                if (col_d == 0) { pa[0] = sm_m[row]; pa[1] = sm_l[row]; }
            } else if (has_b) {
                const int hb = row - KGR;
                float* pb = tpart_b + ((size_t)(kvh * KGR + hb) * (size_t)kV04QsaSplits + (size_t)si) * (2 + HD);
                pb[2 + col_d] = accO[dt][i];
                if (col_d == 0) { pb[0] = sm_m[row]; pb[1] = sm_l[row]; }
            }
        }
    }
}

// ============================================================================
// 5. Clean Host Launchers (All Parameterized on Spec, Default OFF via Toggle)
// ============================================================================
static inline bool v04_dm16_supported(int dm16, int64_t K) {
    switch (dm16) {
        case 0: case 1: case 2: case 8: case 9: case 10: case 11: return (K & 31) == 0;
        case 3: return (K & 63) == 0;
        case 4: case 5: case 6: case 7: case 12: return (K & 255) == 0;
        default: return false;
    }
}

// Dense I8Mat / Q2SoA launcher (T = 1..128; 0-ULP bit-identical across all T!)
static inline bool launch_v04_i8mat_wmma(const gx::tp2::I8Mat& m,
                                         const gxi::BlockQ8_1* bq_t,
                                         const float* x_t,
                                         float* y,
                                         int64_t M, int64_t K, int64_t ystride,
                                         int T, hipStream_t s,
                                         bool bypass_toggle = false) {
    if ((!bypass_toggle && !v04_w2_enabled()) || M <= 0 || K <= 0 || T < 1 || T > kV04MaxT || !y) return false;
    if (!m.q || !v04_dm16_supported(m.dm16, K)) return false;
    if (m.dm16 == 3) {
        if (!x_t) return false;
    } else {
        if (!bq_t) return false;
        if (m.dm16 != 7 && !m.dm) return false;
    }

    if (T < kV04WmmaMinT) {
        const unsigned grd_r8 = (unsigned)((M + 7) / 8);
        const unsigned grd_q2 = (unsigned)((M + 15) / 16);
        const unsigned grd_s4 = (unsigned)((M + 31) / 32);
        const bool t1_nt = v04_t1_nt_enabled();
        const int blk_2r = v04_t1_2r_select_blk(M, v04_t1_2r_blk());
#define GX_V04_T13_CASE(D)                                                                       \
    case D: {                                                                                    \
        if (T == 1) {                                                                            \
            if constexpr ((D) == 3) {                                                            \
                k_v04_i8mat_sdot4_t13<3, 1><<<grd_q2, 256, 0, s>>>(m.q, m.dm, bq_t, x_t, y, M, K, ystride); \
            } else if (blk_2r == 32) {                                                           \
                if (t1_nt) {                                                                     \
                    k_v04_i8mat_sdot4_t1_nt_2r_b32<D, true><<<grd_r8, 32, 0, s>>>(m.q, m.dm, bq_t, y, M, K); \
                } else {                                                                         \
                    k_v04_i8mat_sdot4_t1_nt_2r_b32<D, false><<<grd_r8, 32, 0, s>>>(m.q, m.dm, bq_t, y, M, K); \
                }                                                                                \
            } else if (blk_2r == 64) {                                                           \
                if (t1_nt) {                                                                     \
                    k_v04_i8mat_sdot4_t1_nt_2r_b64<D, true><<<grd_q2, 64, 0, s>>>(m.q, m.dm, bq_t, y, M, K); \
                } else {                                                                         \
                    k_v04_i8mat_sdot4_t1_nt_2r_b64<D, false><<<grd_q2, 64, 0, s>>>(m.q, m.dm, bq_t, y, M, K); \
                }                                                                                \
            } else if (t1_nt) {                                                                  \
                k_v04_i8mat_sdot4_t1_nt<D, true><<<grd_q2, 128, 0, s>>>(m.q, m.dm, bq_t, y, M, K); \
            } else {                                                                             \
                k_v04_i8mat_sdot4_t1_nt<D, false><<<grd_q2, 128, 0, s>>>(m.q, m.dm, bq_t, y, M, K); \
            }                                                                                    \
        } else if (T == 2) {                                                                     \
            const unsigned grd = ((D) == 3) ? grd_q2 : grd_s4;                                   \
            k_v04_i8mat_sdot4_t13<D, 2><<<grd, 256, 0, s>>>(m.q, m.dm, bq_t, x_t, y, M, K, ystride); \
        } else {                                                                                 \
            const unsigned grd = ((D) == 3) ? grd_q2 : grd_s4;                                   \
            k_v04_i8mat_sdot4_t13<D, 3><<<grd, 256, 0, s>>>(m.q, m.dm, bq_t, x_t, y, M, K, ystride); \
        }                                                                                        \
        return true;                                                                             \
    }
        switch (m.dm16) {
            GX_V04_T13_CASE(10); GX_V04_T13_CASE(0); GX_V04_T13_CASE(1); GX_V04_T13_CASE(2);
            GX_V04_T13_CASE(3);  GX_V04_T13_CASE(4); GX_V04_T13_CASE(5); GX_V04_T13_CASE(6);
            GX_V04_T13_CASE(7);  GX_V04_T13_CASE(8); GX_V04_T13_CASE(9); GX_V04_T13_CASE(11);
            GX_V04_T13_CASE(12);
            default: return false;
        }
#undef GX_V04_T13_CASE
    }

    const unsigned gx_m = (unsigned)((M + 15) / 16);
    const bool dedup = v04_w2_dedup_enabled();
    if (T <= 16) {
        const dim3 grid(gx_m, 1u);
#define GX_V04_W1_CASE(D)                                                                        \
    case D:                                                                                      \
        if constexpr ((D) == 0 || (D) == 1 || (D) == 2 || (D) == 4 || (D) == 5 || (D) == 8 ||    \
                      (D) == 10 || (D) == 11 || (D) == 12) {                                     \
            if (dedup) {                                                                         \
                k_v04_i8mat_wmma<D, 1, true><<<grid, 256, 0, s>>>(m.q, m.dm, bq_t, x_t, y, M, K, ystride, T); \
                return true;                                                                     \
            }                                                                                    \
        }                                                                                        \
        k_v04_i8mat_wmma<D, 1, false><<<grid, 256, 0, s>>>(m.q, m.dm, bq_t, x_t, y, M, K, ystride, T); \
        return true
        switch (m.dm16) {
            GX_V04_W1_CASE(10); GX_V04_W1_CASE(0); GX_V04_W1_CASE(1); GX_V04_W1_CASE(2);
            GX_V04_W1_CASE(3);  GX_V04_W1_CASE(4); GX_V04_W1_CASE(5); GX_V04_W1_CASE(6);
            GX_V04_W1_CASE(7);  GX_V04_W1_CASE(8); GX_V04_W1_CASE(9); GX_V04_W1_CASE(11);
            GX_V04_W1_CASE(12);
            default: return false;
        }
#undef GX_V04_W1_CASE
    } else {
        const dim3 grid(gx_m, (unsigned)((T + 31) / 32));
#define GX_V04_W2_CASE(D)                                                                        \
    case D:                                                                                      \
        if constexpr ((D) == 0 || (D) == 1 || (D) == 2 || (D) == 4 || (D) == 5 || (D) == 8 ||    \
                      (D) == 10 || (D) == 11 || (D) == 12) {                                     \
            if (dedup) {                                                                         \
                k_v04_i8mat_wmma<D, 2, true><<<grid, 256, 0, s>>>(m.q, m.dm, bq_t, x_t, y, M, K, ystride, T); \
                return true;                                                                     \
            }                                                                                    \
        }                                                                                        \
        k_v04_i8mat_wmma<D, 2, false><<<grid, 256, 0, s>>>(m.q, m.dm, bq_t, x_t, y, M, K, ystride, T); \
        return true
        switch (m.dm16) {
            GX_V04_W2_CASE(10); GX_V04_W2_CASE(0); GX_V04_W2_CASE(1); GX_V04_W2_CASE(2);
            GX_V04_W2_CASE(3);  GX_V04_W2_CASE(4); GX_V04_W2_CASE(5); GX_V04_W2_CASE(6);
            GX_V04_W2_CASE(7);  GX_V04_W2_CASE(8); GX_V04_W2_CASE(9); GX_V04_W2_CASE(11);
            GX_V04_W2_CASE(12);
            default: return false;
        }
#undef GX_V04_W2_CASE
    }
}

// Overload without x_t for pure BlockQ8_1 callers (DM16 != 3)
static inline bool launch_v04_i8mat_wmma(const gx::tp2::I8Mat& m,
                                         const gxi::BlockQ8_1* bq_t,
                                         float* y,
                                         int64_t M, int64_t K, int64_t ystride,
                                         int T, hipStream_t s,
                                         bool bypass_toggle = false) {
    return launch_v04_i8mat_wmma(m, bq_t, nullptr, y, M, K, ystride, T, s, bypass_toggle);
}

// Fused GDN `qkv8 + agate8` launcher (1 launch when dm16 matches, else 2 exact launches)
template <typename Spec>
static inline bool launch_v04_gdn_qkv_gate_wmma(const gx::tp2::LayerAddr& A, int T,
                                                const gxi::BlockQ8_1* bq_t,
                                                const float* x_t,
                                                float* qkv_out, float* gate_out,
                                                hipStream_t s,
                                                bool bypass_toggle = false) {
    if ((!bypass_toggle && !v04_w2_enabled()) || T < 1 || T > kV04MaxT || !qkv_out || !gate_out) return false;
    if (!A.qkv8.q || !A.agate8.q) return false;
    if (!v04_dm16_supported(A.qkv8.dm16, Spec::kEmbd) ||
        !v04_dm16_supported(A.agate8.dm16, Spec::kEmbd)) return false;

    if (A.qkv8.dm16 != A.agate8.dm16) {
        return launch_v04_i8mat_wmma(A.qkv8, bq_t, x_t, qkv_out,
                                     Spec::kGdnQkvLoc, Spec::kEmbd, Spec::kGdnQkvLoc, T, s, bypass_toggle) &&
               launch_v04_i8mat_wmma(A.agate8, bq_t, x_t, gate_out,
                                     Spec::kGdnGateLoc, Spec::kEmbd, Spec::kGdnGateLoc, T, s, bypass_toggle);
    }
    const int dm16 = A.qkv8.dm16;
    if (dm16 == 3) {
        if (!x_t) return false;
    } else {
        if (!bq_t) return false;
        if (dm16 != 7 && (!A.qkv8.dm || !A.agate8.dm)) return false;
    }

    if (T < kV04WmmaMinT) {
        const unsigned g_q2 = (unsigned)(((Spec::kGdnQkvLoc + 15) / 16) + ((Spec::kGdnGateLoc + 15) / 16));
        const unsigned g_s4 = (unsigned)(((Spec::kGdnQkvLoc + 31) / 32) + ((Spec::kGdnGateLoc + 31) / 32));
#define GX_V04_GDN_T13(D)                                                                        \
    case D: {                                                                                    \
        const unsigned g = ((D) == 3) ? g_q2 : g_s4;                                             \
        if (T == 1)      k_v04_gdn_qkv_gate_sdot4_t13<Spec, D, 1><<<g, 256, 0, s>>>(A.qkv8.q, A.qkv8.dm, A.agate8.q, A.agate8.dm, bq_t, x_t, qkv_out, gate_out); \
        else if (T == 2) k_v04_gdn_qkv_gate_sdot4_t13<Spec, D, 2><<<g, 256, 0, s>>>(A.qkv8.q, A.qkv8.dm, A.agate8.q, A.agate8.dm, bq_t, x_t, qkv_out, gate_out); \
        else             k_v04_gdn_qkv_gate_sdot4_t13<Spec, D, 3><<<g, 256, 0, s>>>(A.qkv8.q, A.qkv8.dm, A.agate8.q, A.agate8.dm, bq_t, x_t, qkv_out, gate_out); \
        return true;                                                                             \
    }
        switch (dm16) {
            GX_V04_GDN_T13(10); GX_V04_GDN_T13(0); GX_V04_GDN_T13(1); GX_V04_GDN_T13(2);
            GX_V04_GDN_T13(3);  GX_V04_GDN_T13(4); GX_V04_GDN_T13(5); GX_V04_GDN_T13(6);
            GX_V04_GDN_T13(7);  GX_V04_GDN_T13(8); GX_V04_GDN_T13(9);
            default: return false;
        }
#undef GX_V04_GDN_T13
    }

    const unsigned gx_m = (unsigned)(((Spec::kGdnQkvLoc + 15) / 16) + ((Spec::kGdnGateLoc + 15) / 16));
    const bool dedup = v04_p21_dedup_on();
    if (T <= 16) {
        const dim3 grid(gx_m, 1u);
#define GX_V04_GDN_W1(D)                                                                         \
    case D:                                                                                      \
        if constexpr ((D) == 0 || (D) == 1 || (D) == 2 || (D) == 4 || (D) == 5 || (D) == 8 ||    \
                      (D) == 10) {                                                               \
            if (dedup) {                                                                         \
                k_v04_gdn_qkv_gate_wmma<Spec, D, 1, true><<<grid, 256, 0, s>>>(A.qkv8.q, A.qkv8.dm, A.agate8.q, A.agate8.dm, bq_t, x_t, qkv_out, gate_out, T); \
                return true;                                                                     \
            }                                                                                    \
        }                                                                                        \
        k_v04_gdn_qkv_gate_wmma<Spec, D, 1, false><<<grid, 256, 0, s>>>(A.qkv8.q, A.qkv8.dm, A.agate8.q, A.agate8.dm, bq_t, x_t, qkv_out, gate_out, T); \
        return true
        switch (dm16) {
            GX_V04_GDN_W1(10); GX_V04_GDN_W1(0); GX_V04_GDN_W1(1); GX_V04_GDN_W1(2);
            GX_V04_GDN_W1(3);  GX_V04_GDN_W1(4); GX_V04_GDN_W1(5); GX_V04_GDN_W1(6);
            GX_V04_GDN_W1(7);  GX_V04_GDN_W1(8); GX_V04_GDN_W1(9);
            default: return false;
        }
#undef GX_V04_GDN_W1
    } else {
        const dim3 grid(gx_m, (unsigned)((T + 31) / 32));
#define GX_V04_GDN_W2(D)                                                                         \
    case D:                                                                                      \
        if constexpr ((D) == 0 || (D) == 1 || (D) == 2 || (D) == 4 || (D) == 5 || (D) == 8 ||    \
                      (D) == 10) {                                                               \
            if (dedup) {                                                                         \
                k_v04_gdn_qkv_gate_wmma<Spec, D, 2, true><<<grid, 256, 0, s>>>(A.qkv8.q, A.qkv8.dm, A.agate8.q, A.agate8.dm, bq_t, x_t, qkv_out, gate_out, T); \
                return true;                                                                     \
            }                                                                                    \
        }                                                                                        \
        k_v04_gdn_qkv_gate_wmma<Spec, D, 2, false><<<grid, 256, 0, s>>>(A.qkv8.q, A.qkv8.dm, A.agate8.q, A.agate8.dm, bq_t, x_t, qkv_out, gate_out, T); \
        return true
        switch (dm16) {
            GX_V04_GDN_W2(10); GX_V04_GDN_W2(0); GX_V04_GDN_W2(1); GX_V04_GDN_W2(2);
            GX_V04_GDN_W2(3);  GX_V04_GDN_W2(4); GX_V04_GDN_W2(5); GX_V04_GDN_W2(6);
            GX_V04_GDN_W2(7);  GX_V04_GDN_W2(8); GX_V04_GDN_W2(9);
            default: return false;
        }
#undef GX_V04_GDN_W2
    }
}

// 1-launch fused GDN `qkv8 + agate8 + conv1d + SiLU + alpha/beta` launcher (`T = 1..32`):
// supports BOTH `Spec::kEmbd == 2048` (35B) AND `Spec::kEmbd == 2560` (QFN), and BOTH linear
// (`d_dyntree == nullptr`) AND branched `DynTreeMeta` (`d_dyntree != nullptr`).
template <typename Spec>
static inline bool launch_v04_gdn_qkv_gate_conv_ab_wmma(
    const gx::tp2::Args& P, const gx::tp2::LayerAddr& A, int T,
    const gxi::BlockQ8_1* bq_t, const float* mixed_t,
    float* qkv_out, float* y_out, float* gate_out, float* bo_t,
    hipStream_t s,
    const gx::v045::DynTreeMeta* d_dyntree = nullptr,
    bool update_conv_st = true,
    bool bypass_toggle = false) {
    if ((!bypass_toggle && !v04_w2_enabled()) || T < 1 || T > 32 || !mixed_t || !y_out || !gate_out || !bo_t) return false;
    if (!A.qkv8.q || !A.agate8.q || A.qkv8.dm16 != A.agate8.dm16) return false;
    const int dm16 = A.qkv8.dm16;
    if (!v04_dm16_supported(dm16, Spec::kEmbd)) return false;
    if (dm16 != 3) {
        if (!bq_t) return false;
        if (dm16 != 7 && (!A.qkv8.dm || !A.agate8.dm)) return false;
    }

    const unsigned gx_m = (unsigned)(((Spec::kGdnQkvLoc + 15) / 16) +
                                     ((Spec::kGdnGateLoc + 15) / 16) +
                                     Spec::kLocVHeads);
    const int eff_upd = (update_conv_st && (d_dyntree == nullptr)) ? 1 : 0;
    const bool dedup = v04_p21_dedup_on();

    if (T <= 16) {
#define GX_V04_GDN_FUSED_W1(D)                                                                   \
    case D:                                                                                      \
        if constexpr ((D) == 0 || (D) == 1 || (D) == 2 || (D) == 4 || (D) == 5 || (D) == 8 ||    \
                      (D) == 10) {                                                               \
            if (dedup) {                                                                         \
                k_v04_gdn_qkv_gate_conv_ab_wmma<Spec, D, true, 1><<<gx_m, 256, 0, s>>>(          \
                    P, A.qkv8.q, A.qkv8.dm, A.agate8.q, A.agate8.dm, bq_t, mixed_t,              \
                    qkv_out, y_out, gate_out, bo_t, T, d_dyntree, eff_upd);                      \
                return true;                                                                     \
            }                                                                                    \
        }                                                                                        \
        k_v04_gdn_qkv_gate_conv_ab_wmma<Spec, D, false, 1><<<gx_m, 256, 0, s>>>(                 \
            P, A.qkv8.q, A.qkv8.dm, A.agate8.q, A.agate8.dm, bq_t, mixed_t,                      \
            qkv_out, y_out, gate_out, bo_t, T, d_dyntree, eff_upd);                              \
        return true
        switch (dm16) {
            GX_V04_GDN_FUSED_W1(10); GX_V04_GDN_FUSED_W1(0); GX_V04_GDN_FUSED_W1(1); GX_V04_GDN_FUSED_W1(2);
            GX_V04_GDN_FUSED_W1(3);  GX_V04_GDN_FUSED_W1(4); GX_V04_GDN_FUSED_W1(5); GX_V04_GDN_FUSED_W1(6);
            GX_V04_GDN_FUSED_W1(7);  GX_V04_GDN_FUSED_W1(8); GX_V04_GDN_FUSED_W1(9);
            default: return false;
        }
#undef GX_V04_GDN_FUSED_W1
    } else {
#define GX_V04_GDN_FUSED_W2(D)                                                                   \
    case D:                                                                                      \
        if constexpr ((D) == 0 || (D) == 1 || (D) == 2 || (D) == 4 || (D) == 5 || (D) == 8 ||    \
                      (D) == 10) {                                                               \
            if (dedup) {                                                                         \
                k_v04_gdn_qkv_gate_conv_ab_wmma<Spec, D, true, 2><<<gx_m, 256, 0, s>>>(          \
                    P, A.qkv8.q, A.qkv8.dm, A.agate8.q, A.agate8.dm, bq_t, mixed_t,              \
                    qkv_out, y_out, gate_out, bo_t, T, d_dyntree, eff_upd);                      \
                return true;                                                                     \
            }                                                                                    \
        }                                                                                        \
        k_v04_gdn_qkv_gate_conv_ab_wmma<Spec, D, false, 2><<<gx_m, 256, 0, s>>>(                 \
            P, A.qkv8.q, A.qkv8.dm, A.agate8.q, A.agate8.dm, bq_t, mixed_t,                      \
            qkv_out, y_out, gate_out, bo_t, T, d_dyntree, eff_upd);                              \
        return true
        switch (dm16) {
            GX_V04_GDN_FUSED_W2(10); GX_V04_GDN_FUSED_W2(0); GX_V04_GDN_FUSED_W2(1); GX_V04_GDN_FUSED_W2(2);
            GX_V04_GDN_FUSED_W2(3);  GX_V04_GDN_FUSED_W2(4); GX_V04_GDN_FUSED_W2(5); GX_V04_GDN_FUSED_W2(6);
            GX_V04_GDN_FUSED_W2(7);  GX_V04_GDN_FUSED_W2(8); GX_V04_GDN_FUSED_W2(9);
            default: return false;
        }
#undef GX_V04_GDN_FUSED_W2
    }
}

template <typename Spec>
static inline bool launch_v04_gdn_conv_ab(const gx::tp2::Args& P, int T,
                                          const float* mixed_t, const float* qkv_t,
                                          float* y_t, float* bo_t, hipStream_t s,
                                          bool bypass_toggle = false) {
    if ((!bypass_toggle && !v04_w2_enabled()) || T < 1 || T > kV04MaxT || !mixed_t || !qkv_t || !y_t || !bo_t) return false;
    static constexpr int kGrid = ((Spec::kGdnQkvLoc + 255) / 256) + Spec::kLocVHeads;
    k_v04_gdn_conv_ab_v04<Spec><<<kGrid, 256, 0, s>>>(P, T, mixed_t, qkv_t, y_t, bo_t);
    return true;
}

// Fused QSA `qg8 + k8 + v8` launcher (returns 2 if all 3 fused, 1 if k+v only, 0 if skipped)
template <typename Spec>
static inline int launch_v04_qsa_qkv_wmma(const gx::tp2::LayerAddr& A, int T,
                                          const gxi::BlockQ8_1* bq_t,
                                          const float* x_t,
                                          float* qg_t, float* kv_t,
                                          hipStream_t s) {
    if (!v04_w2_enabled() || T < 1 || T > kV04MaxT || !qg_t || !kv_t) return 0;
    if (!A.k8.q || !A.v8.q || A.k8.dm16 != A.v8.dm16) return 0;
    const int dm16 = A.k8.dm16;
    if (!v04_dm16_supported(dm16, Spec::kEmbd)) return 0;
    if (dm16 == 3) {
        if (!x_t) return 0;
    } else {
        if (!bq_t) return 0;
        if (dm16 != 7 && (!A.k8.dm || !A.v8.dm)) return 0;
    }
    const bool all = (A.qg8.q != nullptr && A.qg8.dm16 == dm16 &&
                      (dm16 == 3 || dm16 == 7 || A.qg8.dm != nullptr));
    static constexpr int kKvW = Spec::kLocKvHeads * Spec::kQsaHeadDim;

    if (T < kV04WmmaMinT) {
        const unsigned g16 = (unsigned)((all ? ((Spec::kQsaQLoc + 15) / 16) : 0) + 2 * ((kKvW + 15) / 16));
        const unsigned g32 = (unsigned)((all ? ((Spec::kQsaQLoc + 31) / 32) : 0) + 2 * ((kKvW + 31) / 32));
#define GX_V04_QSA_T13(D, ALL)                                                                   \
    case D: {                                                                                    \
        const unsigned g = ((D) == 3) ? g16 : g32;                                               \
        if (T == 1)      k_v04_qsa_qkv_sdot4_t13<Spec, D, 1, ALL><<<g, 256, 0, s>>>(A.qg8.q, A.qg8.dm, A.k8.q, A.k8.dm, A.v8.q, A.v8.dm, bq_t, x_t, qg_t, kv_t); \
        else if (T == 2) k_v04_qsa_qkv_sdot4_t13<Spec, D, 2, ALL><<<g, 256, 0, s>>>(A.qg8.q, A.qg8.dm, A.k8.q, A.k8.dm, A.v8.q, A.v8.dm, bq_t, x_t, qg_t, kv_t); \
        else             k_v04_qsa_qkv_sdot4_t13<Spec, D, 3, ALL><<<g, 256, 0, s>>>(A.qg8.q, A.qg8.dm, A.k8.q, A.k8.dm, A.v8.q, A.v8.dm, bq_t, x_t, qg_t, kv_t); \
        return (ALL) ? 2 : 1;                                                                    \
    }
        if (all) {
            switch (dm16) {
                GX_V04_QSA_T13(10, true); GX_V04_QSA_T13(0, true); GX_V04_QSA_T13(1, true);
                GX_V04_QSA_T13(2, true);  GX_V04_QSA_T13(3, true); GX_V04_QSA_T13(4, true);
                GX_V04_QSA_T13(5, true);  GX_V04_QSA_T13(6, true); GX_V04_QSA_T13(7, true);
                GX_V04_QSA_T13(8, true);  GX_V04_QSA_T13(9, true);
                default: return 0;
            }
        } else {
            switch (dm16) {
                GX_V04_QSA_T13(10, false); GX_V04_QSA_T13(0, false); GX_V04_QSA_T13(1, false);
                GX_V04_QSA_T13(2, false);  GX_V04_QSA_T13(3, false); GX_V04_QSA_T13(4, false);
                GX_V04_QSA_T13(5, false);  GX_V04_QSA_T13(6, false); GX_V04_QSA_T13(7, false);
                GX_V04_QSA_T13(8, false);  GX_V04_QSA_T13(9, false);
                default: return 0;
            }
        }
#undef GX_V04_QSA_T13
    }

    const unsigned gx_m = (unsigned)((all ? ((Spec::kQsaQLoc + 15) / 16) : 0) + 2 * ((kKvW + 15) / 16));
    const unsigned gy_t = (T <= 16) ? 1u : (unsigned)((T + 31) / 32);
    const dim3 grid(gx_m, gy_t);
    const bool dedup = v04_p21_dedup_on();
#define GX_V04_QSA_W(D, CT, ALL)                                                                 \
    case D:                                                                                      \
        if constexpr ((D) == 0 || (D) == 1 || (D) == 2 || (D) == 4 || (D) == 5 || (D) == 8 ||    \
                      (D) == 10) {                                                               \
            if (dedup) {                                                                         \
                k_v04_qsa_qkv_wmma<Spec, D, CT, ALL, true><<<grid, 256, 0, s>>>(A.qg8.q, A.qg8.dm, A.k8.q, A.k8.dm, A.v8.q, A.v8.dm, bq_t, x_t, qg_t, kv_t, T); \
                return (ALL) ? 2 : 1;                                                            \
            }                                                                                    \
        }                                                                                        \
        k_v04_qsa_qkv_wmma<Spec, D, CT, ALL, false><<<grid, 256, 0, s>>>(A.qg8.q, A.qg8.dm, A.k8.q, A.k8.dm, A.v8.q, A.v8.dm, bq_t, x_t, qg_t, kv_t, T); \
        return (ALL) ? 2 : 1
    if (T <= 16) {
        if (all) {
            switch (dm16) {
                GX_V04_QSA_W(10, 1, true); GX_V04_QSA_W(0, 1, true); GX_V04_QSA_W(1, 1, true);
                GX_V04_QSA_W(2, 1, true);  GX_V04_QSA_W(3, 1, true); GX_V04_QSA_W(4, 1, true);
                GX_V04_QSA_W(5, 1, true);  GX_V04_QSA_W(6, 1, true); GX_V04_QSA_W(7, 1, true);
                GX_V04_QSA_W(8, 1, true);  GX_V04_QSA_W(9, 1, true);
                default: return 0;
            }
        } else {
            switch (dm16) {
                GX_V04_QSA_W(10, 1, false); GX_V04_QSA_W(0, 1, false); GX_V04_QSA_W(1, 1, false);
                GX_V04_QSA_W(2, 1, false);  GX_V04_QSA_W(3, 1, false); GX_V04_QSA_W(4, 1, false);
                GX_V04_QSA_W(5, 1, false);  GX_V04_QSA_W(6, 1, false); GX_V04_QSA_W(7, 1, false);
                GX_V04_QSA_W(8, 1, false);  GX_V04_QSA_W(9, 1, false);
                default: return 0;
            }
        }
    } else {
        if (all) {
            switch (dm16) {
                GX_V04_QSA_W(10, 2, true); GX_V04_QSA_W(0, 2, true); GX_V04_QSA_W(1, 2, true);
                GX_V04_QSA_W(2, 2, true);  GX_V04_QSA_W(3, 2, true); GX_V04_QSA_W(4, 2, true);
                GX_V04_QSA_W(5, 2, true);  GX_V04_QSA_W(6, 2, true); GX_V04_QSA_W(7, 2, true);
                GX_V04_QSA_W(8, 2, true);  GX_V04_QSA_W(9, 2, true);
                default: return 0;
            }
        } else {
            switch (dm16) {
                GX_V04_QSA_W(10, 2, false); GX_V04_QSA_W(0, 2, false); GX_V04_QSA_W(1, 2, false);
                GX_V04_QSA_W(2, 2, false);  GX_V04_QSA_W(3, 2, false); GX_V04_QSA_W(4, 2, false);
                GX_V04_QSA_W(5, 2, false);  GX_V04_QSA_W(6, 2, false); GX_V04_QSA_W(7, 2, false);
                GX_V04_QSA_W(8, 2, false);  GX_V04_QSA_W(9, 2, false);
                default: return 0;
            }
        }
    }
#undef GX_V04_QSA_W
}

// Fused Shared `Gate + Up -> SwiGLU -> BlockQ8_1` launcher (0 atomics!)
template <typename Spec>
static inline bool launch_v04_sh_gu_swiglu_q8_wmma(const gx::tp2::I8Mat& g,
                                                   const gx::tp2::I8Mat& u,
                                                   const gxi::BlockQ8_1* bq_t,
                                                   const float* x_t,
                                                   float* sh_h,
                                                   gxi::BlockQ8_1* sh_q8,
                                                   int64_t M, int64_t ystride,
                                                   int T, hipStream_t s,
                                                   bool bypass_toggle = false) {
    if ((!bypass_toggle && !v04_w2_enabled()) || M <= 0 || (M & 31) != 0 || (ystride & 31) != 0 ||
        T < 1 || T > kV04MaxT || !sh_h) return false;
    if (!g.q || !u.q || g.dm16 != u.dm16 || !v04_dm16_supported(g.dm16, Spec::kEmbd)) return false;
    const int dm16 = g.dm16;
    if (dm16 == 3) {
        if (!x_t) return false;
    } else {
        if (!bq_t) return false;
        if (dm16 != 7 && (!g.dm || !u.dm)) return false;
    }

    const unsigned gx_b = (unsigned)(M >> 5);  // 32 rows/blk = 1 exact BlockQ8_1!
    if (T < kV04WmmaMinT) {
        const bool t1_nt = v04_t1_nt_enabled();
#define GX_V04_SH_T13(D)                                                                         \
    case D:                                                                                      \
        if (T == 1) {                                                                            \
            if (t1_nt) k_v04_sh_gu_swiglu_q8_sdot4_t13<Spec, D, 1, true><<<gx_b, 256, 0, s>>>(g.q, g.dm, u.q, u.dm, bq_t, x_t, sh_h, sh_q8, M, ystride); \
            else       k_v04_sh_gu_swiglu_q8_sdot4_t13<Spec, D, 1, false><<<gx_b, 256, 0, s>>>(g.q, g.dm, u.q, u.dm, bq_t, x_t, sh_h, sh_q8, M, ystride); \
        }                                                                                        \
        else if (T == 2) k_v04_sh_gu_swiglu_q8_sdot4_t13<Spec, D, 2, false><<<gx_b, 256, 0, s>>>(g.q, g.dm, u.q, u.dm, bq_t, x_t, sh_h, sh_q8, M, ystride); \
        else             k_v04_sh_gu_swiglu_q8_sdot4_t13<Spec, D, 3, false><<<gx_b, 256, 0, s>>>(g.q, g.dm, u.q, u.dm, bq_t, x_t, sh_h, sh_q8, M, ystride); \
        return true
        switch (dm16) {
            GX_V04_SH_T13(10); GX_V04_SH_T13(0); GX_V04_SH_T13(1); GX_V04_SH_T13(2);
            GX_V04_SH_T13(3);  GX_V04_SH_T13(4); GX_V04_SH_T13(5); GX_V04_SH_T13(6);
            GX_V04_SH_T13(7);  GX_V04_SH_T13(8); GX_V04_SH_T13(9); GX_V04_SH_T13(11);
            GX_V04_SH_T13(12);
            default: return false;
        }
#undef GX_V04_SH_T13
    }

    const bool dedup = v04_p21_dedup_on();
    if (T <= 16) {
        const dim3 grid(gx_b, 1u);
#define GX_V04_SH_W1(D)                                                                          \
    case D:                                                                                      \
        if constexpr ((D) == 0 || (D) == 1 || (D) == 2 || (D) == 4 || (D) == 5 || (D) == 8 ||    \
                      (D) == 10 || (D) == 11 || (D) == 12) {                                     \
            if (dedup) {                                                                         \
                k_v04_sh_gu_swiglu_q8_wmma<Spec, D, 1, true><<<grid, 256, 0, s>>>(g.q, g.dm, u.q, u.dm, bq_t, x_t, sh_h, sh_q8, M, ystride, T); \
                return true;                                                                     \
            }                                                                                    \
        }                                                                                        \
        k_v04_sh_gu_swiglu_q8_wmma<Spec, D, 1, false><<<grid, 256, 0, s>>>(g.q, g.dm, u.q, u.dm, bq_t, x_t, sh_h, sh_q8, M, ystride, T); \
        return true
        switch (dm16) {
            GX_V04_SH_W1(10); GX_V04_SH_W1(0); GX_V04_SH_W1(1); GX_V04_SH_W1(2);
            GX_V04_SH_W1(3);  GX_V04_SH_W1(4); GX_V04_SH_W1(5); GX_V04_SH_W1(6);
            GX_V04_SH_W1(7);  GX_V04_SH_W1(8); GX_V04_SH_W1(9); GX_V04_SH_W1(11);
            GX_V04_SH_W1(12);
            default: return false;
        }
#undef GX_V04_SH_W1
    } else {
        const dim3 grid(gx_b, (unsigned)((T + 31) / 32));
#define GX_V04_SH_W2(D)                                                                          \
    case D:                                                                                      \
        if constexpr ((D) == 0 || (D) == 1 || (D) == 2 || (D) == 4 || (D) == 5 || (D) == 8 ||    \
                      (D) == 10 || (D) == 11 || (D) == 12) {                                     \
            if (dedup) {                                                                         \
                k_v04_sh_gu_swiglu_q8_wmma<Spec, D, 2, true><<<grid, 256, 0, s>>>(g.q, g.dm, u.q, u.dm, bq_t, x_t, sh_h, sh_q8, M, ystride, T); \
                return true;                                                                     \
            }                                                                                    \
        }                                                                                        \
        k_v04_sh_gu_swiglu_q8_wmma<Spec, D, 2, false><<<grid, 256, 0, s>>>(g.q, g.dm, u.q, u.dm, bq_t, x_t, sh_h, sh_q8, M, ystride, T); \
        return true
        switch (dm16) {
            GX_V04_SH_W2(10); GX_V04_SH_W2(0); GX_V04_SH_W2(1); GX_V04_SH_W2(2);
            GX_V04_SH_W2(3);  GX_V04_SH_W2(4); GX_V04_SH_W2(5); GX_V04_SH_W2(6);
            GX_V04_SH_W2(7);  GX_V04_SH_W2(8); GX_V04_SH_W2(9); GX_V04_SH_W2(11);
            GX_V04_SH_W2(12);
            default: return false;
        }
#undef GX_V04_SH_W2
    }
}

// 4x HC Read WMMA launcher (Default FP16 WMMA; opt-in `GX_V04_HC_IU8=1` for `iu8` WMMA)
template <typename Spec>
static inline bool launch_v04_hc_read_wmma(const float* R_t, const gx::tp2::LayerAddr& A,
                                           int site, int T,
                                           float* scratch, float* mdst,
                                           gxi::BlockQ8_1* mq8,
                                           float* inject_t, float* rs_t,
                                           hipStream_t s,
                                           float* host_mixed = nullptr) {
    if (!v04_w2_enabled() || T < 1 || T > kV04MaxT) return false;
    if (!R_t || !scratch || !mdst || !rs_t) return false;
    if (!A.hc_norm[site] || !A.hc_inj[site] || !A.hc_down[site] || !A.hc_up[site]) return false;
    if constexpr (Spec::kHc != 4 || (Spec::kEmbd % 512) != 0 || (Spec::kLR % 16) != 0) {
        return false;
    } else {
        const float* gamma = (const float*)A.hc_norm[site];
        const uint16_t* inj_w = (const uint16_t*)A.hc_inj[site];
        const void* wdown = A.hc_down[site];
        const void* wup   = A.hc_up[site];
        const unsigned kLrBlks = (unsigned)(Spec::kLR / 16);
        const bool use_iu8 = v04_hc_iu8_enabled();

        if (T <= 16) {
            const dim3 g_dn(kLrBlks + 1u, 8u, 1u);
            const dim3 g_up((unsigned)Spec::kEmbdSubBlocks, 1u, 1u);
            if (use_iu8) {
                k_v04_hc_down_iu8_wmma<Spec, 1><<<g_dn, 256, 0, s>>>(R_t, gamma, inj_w, wdown, scratch, rs_t, T);
                k_v04_hc_up_mix_iu8_wmma<Spec, 1><<<g_up, 256, 0, s>>>(
                    scratch, R_t, gamma, wup, rs_t, mdst, mq8, inject_t, host_mixed, T);
            } else {
                k_v04_hc_down_f16_wmma<Spec, 1><<<g_dn, 256, 0, s>>>(R_t, gamma, inj_w, wdown, scratch, rs_t, T);
                k_v04_hc_up_mix_f16_wmma<Spec, 1><<<g_up, 256, 0, s>>>(
                    scratch, R_t, gamma, wup, rs_t, mdst, mq8, inject_t, host_mixed, T);
            }
        } else {
            const unsigned nt = (unsigned)((T + 31) / 32);
            const dim3 g_dn(kLrBlks + 1u, 8u, nt);
            const dim3 g_up((unsigned)Spec::kEmbdSubBlocks, 1u, nt);
            if (use_iu8) {
                k_v04_hc_down_iu8_wmma<Spec, 2><<<g_dn, 256, 0, s>>>(R_t, gamma, inj_w, wdown, scratch, rs_t, T);
                k_v04_hc_up_mix_iu8_wmma<Spec, 2><<<g_up, 256, 0, s>>>(
                    scratch, R_t, gamma, wup, rs_t, mdst, mq8, inject_t, host_mixed, T);
            } else {
                k_v04_hc_down_f16_wmma<Spec, 2><<<g_dn, 256, 0, s>>>(R_t, gamma, inj_w, wdown, scratch, rs_t, T);
                k_v04_hc_up_mix_f16_wmma<Spec, 2><<<g_up, 256, 0, s>>>(
                    scratch, R_t, gamma, wup, rs_t, mdst, mq8, inject_t, host_mixed, T);
            }
        }
        return true;
    }
}

// Head-Folded Wave32 WMMA QSA Sparse Attention launcher (T = 1..128, pager-invariant!)
template <typename Spec>
static inline bool launch_v04_qsa_wmma(const gx::tp2::Args& P, int T,
                                       const float* qg_t, const int* pos_t,
                                       const int* sel_base, const int* nsel_t,
                                       int sel_stride, float* part_base,
                                       float* attn_o_t, gxi::BlockQ8_1* attn_o_q8,
                                       hipStream_t s) {
    if (!v04_w2_enabled()) return false;
    if (!qg_t || !pos_t || !part_base || !attn_o_t || T < 1 || T > kV04MaxT) return false;
    if constexpr (Spec::kQsaHeadDim != 256 ||
                  (Spec::kGqaRatio != 8 && Spec::kGqaRatio != 12) ||
                  Spec::kLocKvHeads > 2) {
        return false;
    } else {
#if !GX_ACTIVE_IS_GLIMMER15
        const int kv_mode = P.kv_i8;
        if (kv_mode < 0 || kv_mode > 2) return false;
        if (kv_mode == 2 && !Spec::kAllowNvfp4Kv) return false;

        if constexpr (Spec::kGqaRatio == 8) {
            if (T >= 2 && v04_qsa_pair_enabled()) {
                const dim3 grid((unsigned)kV04QsaSplits, (unsigned)Spec::kLocKvHeads, (unsigned)((T + 1) / 2));
                if (kv_mode == 0)
                    k_v04_qsa_pair_wmma<Spec, 0><<<grid, 256, 0, s>>>(P, T, qg_t, pos_t, sel_base, nsel_t, sel_stride, part_base);
                else if (kv_mode == 1)
                    k_v04_qsa_pair_wmma<Spec, 1><<<grid, 256, 0, s>>>(P, T, qg_t, pos_t, sel_base, nsel_t, sel_stride, part_base);
                else if constexpr (Spec::kAllowNvfp4Kv)
                    k_v04_qsa_pair_wmma<Spec, 2><<<grid, 256, 0, s>>>(P, T, qg_t, pos_t, sel_base, nsel_t, sel_stride, part_base);
                gx::tp2::s50_fast::k_qsa_attn_merge_s50<Spec><<<dim3((unsigned)Spec::kLocQHeads, (unsigned)T), 256, 0, s>>>(
                    part_base, qg_t, attn_o_t, attn_o_q8);
                return true;
            }
        }

        const dim3 grid((unsigned)kV04QsaSplits, (unsigned)Spec::kLocKvHeads, (unsigned)T);
        if (kv_mode == 0)
            k_v04_qsa_gqa_wmma<Spec, 0><<<grid, 256, 0, s>>>(P, qg_t, pos_t, sel_base, nsel_t, sel_stride, part_base);
        else if (kv_mode == 1)
            k_v04_qsa_gqa_wmma<Spec, 1><<<grid, 256, 0, s>>>(P, qg_t, pos_t, sel_base, nsel_t, sel_stride, part_base);
        else if constexpr (Spec::kAllowNvfp4Kv)
            k_v04_qsa_gqa_wmma<Spec, 2><<<grid, 256, 0, s>>>(P, qg_t, pos_t, sel_base, nsel_t, sel_stride, part_base);
        gx::tp2::s50_fast::k_qsa_attn_merge_s50<Spec><<<dim3((unsigned)Spec::kLocQHeads, (unsigned)T), 256, 0, s>>>(
            part_base, qg_t, attn_o_t, attn_o_q8);
        return true;
#else
        (void)P; (void)T; (void)qg_t; (void)pos_t; (void)sel_base; (void)nsel_t;
        (void)sel_stride; (void)part_base; (void)attn_o_t; (void)attn_o_q8; (void)s;
        return false;
#endif
    }
}

#endif  // defined(__HIPCC__)

}  // namespace w2
}  // namespace v04
}  // namespace gx
