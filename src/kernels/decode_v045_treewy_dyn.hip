// src/kernels/decode_v045_treewy_dyn.hip — gfx11-engine v0.4.5 Stage T2:
// Single-Graph Dynamic `TreeWY` (`B = 1..32`, `depth <= 15`, 2-Spine Caterpillar `GDN`)
//
// Standing Invariants (`GUARDRAILS.md` & `gfx11_v045_dflash2_ddtree_roadmap.md`):
//   - Global `namespace gx::v045` (zero collision with `gx::tp2::d4_tree`, `v0.4.0`, `v0.5.0`).
//   - 100% `Spec::*` parameterized across `QfnSpec`, `Qfn_TP1_Spec`, `Qwen4_35B_TP2_Spec`, `Qwen4_35B_TP1_Spec`.
//   - `0 B` added to `gx::tp2::Args` (`sizeof(Args) == 1120`).
//   - Exact 0-ULP sequential 2-spine caterpillar GDN (NO WY matrix inversion, `GUARDRAILS §3.18`),
//     exact `gdn_conv4_dot` FMA order (`GUARDRAILS §3.10`), separate `w[nw], w_sum[nw]` in QSA
//     (`GUARDRAILS §3.18` Stage 4 WAR fix).
//   - Every `__global__` kernel begins with `GX_KACQ()`, has `0` VGPR spills, `0` priv,
//     `max_lds <= 55,296 B`, `0` grid barriers (`§1.3`), and `0 AMDGPUPromoteAlloca` (`§1.13`).
//   - Cross-track `v0.3.5` M-RoPE wired through `dyntree_rope_pos` and
//     `dyntree_idx_grp_pos` onto `gx::tp2::g_mrope_dev` (0-ULP multimodal + `--ddtree`).
//   - Dual-mode include: pure C++20 ABI + validation/indexing helpers compile without HIP so
//     host unit oracles (`tests/host_unit_v045_dyntree_gdn.cpp`) share the exact same ABI & math.
#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>

#if defined(__has_include)
#if __has_include("mtp/df2_ddtree_v045.hpp")
#include "mtp/df2_ddtree_v045.hpp"
#endif
#endif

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
}}
#endif

#ifndef GX_V045_HD
#if defined(__HIPCC__)
#define GX_V045_HD __host__ __device__ __forceinline__
#else
#define GX_V045_HD inline
#endif
#endif

namespace gx {
namespace v045 {

// ============================================================================
// Pure C++20 + Device Shared Math, Indexing & Metadata Validation Helpers
// ============================================================================

// Exact `gfx1100` ISA contraction order matching `k_gdn_qkvz_conv` (T=1), `k_gdn_conv_b`,
// and `d4_tree::gdn_conv4_dot` (`GUARDRAILS §3.10`):
//   v_mul_f32(w1, h1) -> v_fmac_f32(w0, h0) -> v_fmac_f32(w2, h2) -> v_fmac_f32(w3, x)
GX_V045_HD float gdn_conv4_dot(float w0, float w1, float w2, float w3,
                               float h0, float h1, float h2, float x) {
    float s = w1 * h1;
    s = fmaf(w0, h0, s);
    s = fmaf(w2, h2, s);
    s = fmaf(w3, x, s);
    return s;
}

// Cross-track `v0.3.5` M-RoPE seam: wired onto `gx::tp2::g_mrope_dev` on device.
GX_V045_HD int dyntree_rope_pos(int pos) {
#if defined(__HIP_DEVICE_COMPILE__)
    return pos + gx::tp2::g_mrope_dev.delta;
#else
    return pos;
#endif
}

GX_V045_HD int dyntree_idx_grp_pos(int pos, int i_pair) {
#if defined(__HIP_DEVICE_COMPILE__)
    return (pos == 0)
               ? 0
               : gx::vis::mrope_idx_grp_pos(pos >> 2, i_pair, gx::tp2::g_mrope_dev.delta,
                                            gx::tp2::g_mrope_dev.open_grp);
#else
    (void)i_pair;
    return (pos == 0) ? 0 : (4 * (pos >> 2));
#endif
}

// Ancestor-masked physical KV cell lookup (exact 1:1 with `anc_mask[tok]`):
//   - Committed prefix (`raw_c < pos0`) -> `raw_c` (transparent across FP16/INT8/NVFP4/NV-KV+).
//   - In-tree logical position (`raw_c >= pos0`, depth `d = raw_c - pos0`) -> `pos0 + anc_slot[tok][d]`.
GX_V045_HD int dyntree_phys_cell(const DynTreeMeta& meta, int tok, int raw_c) {
    const int pos0 = meta.pos0;
    if (raw_c < pos0) return raw_c;
    const int d = raw_c - pos0;
    const int k_tree = (d >= 0 && d <= kMaxTreeDepth) ? (int)meta.anc_slot[tok][d] : -1;
    if (k_tree >= 0 && k_tree < kMaxTreeNodes &&
        (((meta.anc_mask[tok] >> (unsigned)k_tree) & 1u) != 0u)) {
        return pos0 + k_tree;
    }
    return pos0 + tok;
}

// Populate `anc_mask[32]`, `anc_slot[32][16]`, `blk_node[32][5]`, and `max_depth` from
// `(B, pos0, par[], depth[])`. Assumes topological ordering `par[0] == -1`, `0 <= par[u] < u`.
inline bool dyntree_populate_tables_v045(DynTreeMeta& m) {
    if (m.B < 1 || m.B > kMaxTreeNodes || m.pos0 < 0) return false;
    if (m.par[0] != -1 || m.depth[0] != 0) return false;

    int max_d = 0;
    const int b0 = m.pos0 >> 2;
    for (int u = 0; u < kMaxTreeNodes; ++u) {
        m.anc_mask[u] = 0u;
        for (int d = 0; d <= kMaxTreeDepth; ++d) m.anc_slot[u][d] = -1;
        for (int o = 0; o < 5; ++o) m.blk_node[u][o] = -1;
    }
    for (int u = 0; u < m.B; ++u) {
        if (u == 0) {
            m.anc_mask[0] = 1u;
            m.anc_slot[0][0] = 0;
        } else {
            const int p = (int)m.par[u];
            if (p < 0 || p >= u) return false;
            const int d = (int)m.depth[p] + 1;
            if (d > kMaxTreeDepth) return false;
            m.depth[u] = (int16_t)d;
            if (d > max_d) max_d = d;
            m.anc_mask[u] = m.anc_mask[p] | (1u << (unsigned)u);
            for (int dd = 0; dd < d; ++dd) m.anc_slot[u][dd] = m.anc_slot[p][dd];
            m.anc_slot[u][d] = (int8_t)u;
        }
        // Record the deepest completing node `w` along `u`'s ancestor chain for each in-tree block.
        const int du = (int)m.depth[u];
        for (int dd = 0; dd <= du; ++dd) {
            const int w = (int)m.anc_slot[u][dd];
            const int pos_w = m.pos0 + dd;
            if (pos_w == 0 || (pos_w & 3) == 3) {
                const int off = (pos_w >> 2) - b0;
                if (off >= 0 && off < 5) m.blk_node[u][off] = (int8_t)w;
            }
        }
    }
    m.max_depth = max_d;
    return true;
}

// Validate every structural, ancestor-table, block-table, and 2-spine state-ownership invariant
// required for 0-ULP GPU verification.
inline bool dyntree_validate_meta_v045(const DynTreeMeta& m, bool check_2spine_gdn = true) {
    if (m.B < 1 || m.B > kMaxTreeNodes) return false;
    if (m.max_depth < 0 || m.max_depth > kMaxTreeDepth) return false;
    if (m.pos0 < 0) return false;
    if (check_2spine_gdn && (m.n_spines < 1 || m.n_spines > 2)) return false;
    if (m.par[0] != -1 || m.depth[0] != 0 || m.anc_mask[0] != 1u) return false;

    int seen_max_d = 0;
    const int b0 = m.pos0 >> 2;
    for (int u = 0; u < m.B; ++u) {
        if (u > 0) {
            const int p = (int)m.par[u];
            if (p < 0 || p >= u) return false;
            if ((int)m.depth[u] != (int)m.depth[p] + 1) return false;
            if ((int)m.depth[u] > m.max_depth) return false;
            if (m.anc_mask[u] != (m.anc_mask[p] | (1u << (unsigned)u))) return false;
            if ((int)m.depth[u] > seen_max_d) seen_max_d = (int)m.depth[u];
        }
        const int du = (int)m.depth[u];
        uint32_t rebuilt_mask = 0u;
        for (int d = 0; d <= kMaxTreeDepth; ++d) {
            const int k = (int)m.anc_slot[u][d];
            if (d <= du) {
                if (k < 0 || k > u || (int)m.depth[k] != d) return false;
                if (((m.anc_mask[u] >> (unsigned)k) & 1u) == 0u) return false;
                rebuilt_mask |= (1u << (unsigned)k);
            } else {
                if (k != -1) return false;
            }
        }
        if (rebuilt_mask != m.anc_mask[u]) return false;

        int8_t exp_blk[5] = {-1, -1, -1, -1, -1};
        for (int dd = 0; dd <= du; ++dd) {
            const int w = (int)m.anc_slot[u][dd];
            const int pos_w = m.pos0 + dd;
            if (pos_w == 0 || (pos_w & 3) == 3) {
                const int off = (pos_w >> 2) - b0;
                if (off < 0 || off >= 5) return false;
                exp_blk[off] = (int8_t)w;
            }
        }
        for (int o = 0; o < 5; ++o) {
            if (m.blk_node[u][o] != exp_blk[o]) return false;
        }
    }
    if (seen_max_d != m.max_depth) return false;

    if (check_2spine_gdn) {
        int owner[2] = {-1, -2};  // reg 0 initially holds committed S0 (par = -1)
        for (int u = 0; u < m.B; ++u) {
            const int sr = (int)m.gdn_src[u];
            const int dr = (int)m.gdn_dst[u];
            if (sr < 0 || sr > 1) return false;
            if (dr < -1 || dr > 1) return false;
            if (sr == 1 && dr == 0) return false;  // Spine 1 never overwrites Spine 0 sr[]
            if (owner[sr] != (int)m.par[u]) return false;
            if (dr >= 0) owner[dr] = u;
        }
    }
    return true;
}

inline bool dyntree_validate_path32_v045(const PathDesc32& path, const DynTreeMeta& m) {
    if (path.a < 1 || path.a > m.B || path.a > kMaxTreeNodes) return false;
    if (path.idx[0] != 0) return false;
    for (int step = 1; step < path.a; ++step) {
        const int u = (int)path.idx[step];
        const int prev = (int)path.idx[step - 1];
        if (u <= prev || u >= m.B) return false;
        if ((int)m.par[u] != prev) return false;
    }
    if (path.bonus_node != (int)path.idx[path.a - 1]) return false;
    return true;
}

#if defined(__HIPCC__)

// ============================================================================
// GPU Kernels & Launchers (gfx1100, 0 spills, 0 priv, 100% GX_KACQ(), 0 grid barriers)
// ============================================================================

static __device__ unsigned g_v045_dyntree_done[gx::kMaxLocVHeads];

__device__ __forceinline__ void v045_lds_barrier() {
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
}

__device__ __forceinline__ float v045_mul_rn_f32(float a, float b) {
    float r;
    asm("v_mul_f32 %0, %1, %2" : "=v"(r) : "v"(a), "v"(b));
    return r;
}

// ----------------------------------------------------------------------------
// Helper Kernel: Fill physical scratch KV slots `pos0 + u` (and optional logical
// `pos0 + depth[u]`) in 1 warp so `k_kv_pager_probe_batch_v03` maps all scratch
// pages under `NV-KV+` before `k_qsa_prep_dyntree_v045`.
// ----------------------------------------------------------------------------
__global__ void __launch_bounds__(32, 4)
k_dyntree_fill_phys_pos_v045(const DynTreeMeta* __restrict__ meta,
                             int* __restrict__ phys_pos,
                             int* __restrict__ log_pos = nullptr) {
    GX_KACQ();
    const int u = (int)threadIdx.x;
    const int B = meta->B;
    if (u < B) {
        const int pos0 = meta->pos0;
        if (phys_pos) phys_pos[u] = pos0 + u;
        if (log_pos)  log_pos[u]  = pos0 + (int)meta->depth[u];
    }
}

#if !GX_ACTIVE_IS_GLIMMER15 && !GX_ACTIVE_IS_HY41
// ----------------------------------------------------------------------------
// 1. Non-Mutating 0-ULP Dynamic-Tree PLE 9-Deep Conv (`k_ple_conv_dyntree_v045`)
//    O(1) zero-loop gather via `anc_slot[u][d - lag]`, exact `fmaf` order
//    matching `k_ple_conv` (`T=1`) & `k_ple_conv_tree_b`. Never mutates `ple_hist`.
//    Zero thread-local register arrays -> 0 LDS, 0 priv, 0 AMDGPUPromoteAlloca.
// ----------------------------------------------------------------------------
template <typename Spec>
__global__ void k_ple_conv_dyntree_v045(const __half* __restrict__ w,
                                        const float* __restrict__ ple_hist,
                                        const float* __restrict__ xn_t,
                                        const float* __restrict__ gated_t,
                                        float* __restrict__ R_t,
                                        const DynTreeMeta* __restrict__ meta) {
    GX_KACQ();
    static constexpr int kD = Spec::kD;
    static constexpr int kH = gx::tp2::kPleHist;
    static_assert(kH == 9, "k_ple_conv_dyntree_v045 expects kPleHist == 9");
    const int B = meta->B;
    if (B <= 0) return;

    for (int c = (int)(threadIdx.x + blockIdx.x * blockDim.x); c < kD;
         c += (int)(blockDim.x * gridDim.x)) {
        const float w0 = __half2float(w[(size_t)c * 4u + 0u]);
        const float w1 = __half2float(w[(size_t)c * 4u + 1u]);
        const float w2 = __half2float(w[(size_t)c * 4u + 2u]);
        const float w3 = __half2float(w[(size_t)c * 4u + 3u]);
        const float* h = ple_hist + (size_t)c * (size_t)kH;

        for (int u = 0; u < B; ++u) {
            const int d = (int)meta->depth[u];
            const float h9 = (d >= 9) ? xn_t[(size_t)meta->anc_slot[u][d - 9] * (size_t)kD + c]
                                      : h[d];
            const float h6 = (d >= 6) ? xn_t[(size_t)meta->anc_slot[u][d - 6] * (size_t)kD + c]
                                      : h[d + 3];
            const float h3 = (d >= 3) ? xn_t[(size_t)meta->anc_slot[u][d - 3] * (size_t)kD + c]
                                      : h[d + 6];
            const float cur = xn_t[(size_t)u * (size_t)kD + c];

            float s = fmaf(w0, h9, 0.0f);
            s = fmaf(w1, h6, s);
            s = fmaf(w2, h3, s);
            s = fmaf(w3, cur, s);
            R_t[(size_t)u * (size_t)kD + c] +=
                gated_t[(size_t)u * (size_t)kD + c] + gx::tp2::silu_f(s);
        }
    }
}

#if !defined(GX_V045_KERNELS_ONLY)
template <typename Spec, int TB>
static inline void launch_ple_kv_chunk_v045(const gx::tp2::Args& P0, const float* emb_p,
                                            float* key_out_p, float* val_out_p, hipStream_t s) {
    if (P0.ple_key_dm >= 0) {
        const int8_t* Wq = (const int8_t*)P0.ple_key;
        const float2* Wdm =
            (const float2*)(Wq + gxi::i8soa_codes_bytes(Spec::kD, Spec::kEmbd));
        const size_t smem = (size_t)TB * 16u * sizeof(gxi::BlockQ8_1);
        const int coop = (gx::s1_mask() & 2) ? 1 : 0;
        if (P0.ple_key_dm) {
            gx::tp2::k_gemv_i8soa_b<1, TB><<<gx::tp2::grd(Spec::kD, 8), 256, smem, s>>>(
                Wq, Wdm, emb_p, key_out_p, Spec::kD, Spec::kEmbd, Spec::kEmbd, Spec::kD, coop);
        } else {
            gx::tp2::k_gemv_i8soa_b<0, TB><<<gx::tp2::grd(Spec::kD, 8), 256, smem, s>>>(
                Wq, Wdm, emb_p, key_out_p, Spec::kD, Spec::kEmbd, Spec::kEmbd, Spec::kD, coop);
        }
    } else {
        gx::tp2::d1_batch::k_ple_key_q2_b<Spec, TB><<<gx::tp2::grd(Spec::kD, 8), 256, 0, s>>>(
            (const uint8_t*)P0.ple_key, emb_p, key_out_p);
    }
    gx::tp2::d1_batch::k_ple_value_b<Spec, TB><<<gx::tp2::grd(Spec::kEmbd, 8), 256, 0, s>>>(
        (const uint16_t*)P0.ple_value, emb_p, val_out_p);
}

template <typename Spec>
static inline bool launch_ple_dyntree_v045(const gx::tp2::Args& P0, gx::tp2::BatchSpace& S,
                                           const DynTreeMeta* d_meta, int B, hipStream_t s) {
    if (!d_meta || B < 1 || B > kMaxTreeNodes) return false;
    if (B == 1) {
        gx::tp2::Args A1 = P0;
        A1.ple_emb = S.ple_emb;
        A1.ple_key_out = S.hc_xn;
        A1.ple_value_out = S.mixed;
        if (P0.ple_key_dm >= 0) {
            gxi::gemv_i8soa((const void*)P0.ple_key, P0.ple_key_dm, 1, S.ple_emb, S.hc_xn,
                            Spec::kD, Spec::kEmbd, 0, s);
        } else {
            gx::tp2::k_ple_key<<<gx::tp2::grd(Spec::kD, 8), 256, 0, s>>>(A1);
        }
        gx::tp2::k_ple_value<<<gx::tp2::grd(Spec::kEmbd, 8), 256, 0, s>>>(A1);
    } else {
        // Chunk into TB in [2..8] (already instantiated with 0 spills across all 3 specs;
        // never instantiates TB=1 or QFN TB=9..16 so SPILL_SUM stays strictly invariant).
        int off = 0;
        while (off < B) {
            const int rem = B - off;
            const int chunk = (rem <= 8) ? rem : ((rem == 9) ? 5 : 8);
            const float* emb_p = S.ple_emb + (size_t)off * (size_t)Spec::kEmbd;
            float* key_p = S.hc_xn + (size_t)off * (size_t)Spec::kD;
            float* val_p = S.mixed + (size_t)off * (size_t)Spec::kEmbd;
            switch (chunk) {
                case 2: launch_ple_kv_chunk_v045<Spec, 2>(P0, emb_p, key_p, val_p, s); break;
                case 3: launch_ple_kv_chunk_v045<Spec, 3>(P0, emb_p, key_p, val_p, s); break;
                case 4: launch_ple_kv_chunk_v045<Spec, 4>(P0, emb_p, key_p, val_p, s); break;
                case 5: launch_ple_kv_chunk_v045<Spec, 5>(P0, emb_p, key_p, val_p, s); break;
                case 6: launch_ple_kv_chunk_v045<Spec, 6>(P0, emb_p, key_p, val_p, s); break;
                case 7: launch_ple_kv_chunk_v045<Spec, 7>(P0, emb_p, key_p, val_p, s); break;
                case 8: launch_ple_kv_chunk_v045<Spec, 8>(P0, emb_p, key_p, val_p, s); break;
                default: return false;
            }
            off += chunk;
        }
    }
    gx::tp2::d1_batch::k_ple_norm_score_gate_b<Spec><<<dim3(Spec::kHc, (unsigned)B), 256, 0, s>>>(
        S.R, S.hc_xn, (const float*)P0.ple_nq, (const float*)P0.ple_nk, S.rs_t);
    gx::tp2::d1_batch::k_ple_bcast_norm_b<Spec><<<dim3(Spec::kHc, (unsigned)B), 256, 0, s>>>(
        S.mixed, S.rs_t, (const float*)P0.ple_nc, S.gate_t, S.xn_t);
    k_ple_conv_dyntree_v045<Spec><<<gx::tp2::grd(Spec::kD, 64), 64, 0, s>>>(
        (const __half*)P0.ple_conv, P0.ple_hist, S.xn_t, S.gate_t, S.R, d_meta);
    GXH(hipGetLastError());
    return true;
}
#endif  // !defined(GX_V045_KERNELS_ONLY)

// ----------------------------------------------------------------------------
// 2. Non-Mutating 0-ULP Dynamic-Tree Fused GDN 4-Tap Conv + Alpha/Beta
//    (`k_gdn_conv_ab_dyntree_v045<Spec>`):
//    - First `kConvBlks = (kGdnQkvLoc + 255) / 256` blocks compute non-mutating
//      tree conv via `anc_slot[u][d - lag]` + exact `gdn_conv4_dot` (`GUARDRAILS §3.10`).
//    - Last `kLocVHeads` blocks compute exact `s50_gdn_ab_block` alpha/beta ONCE
//      per head into `bo_t` (eliminating 4x redundant BF16 GEMVs inside SSM splits).
// ----------------------------------------------------------------------------
template <typename Spec>
__global__ void __launch_bounds__(256, 4)
k_gdn_conv_ab_dyntree_v045(gx::tp2::Args P, const DynTreeMeta* __restrict__ meta,
                           const float* __restrict__ mixed_t,
                           const float* __restrict__ qkv_t,
                           float* __restrict__ y_t,
                           float* __restrict__ bo_t) {
    GX_KACQ();
    static constexpr int HD = Spec::kGdnHeadDim;
    static constexpr int kConvBlks = (Spec::kGdnQkvLoc + 255) / 256;
    const int B = meta->B;
    if (B <= 0) return;

    const int bx  = (int)blockIdx.x;
    const int tid = (int)threadIdx.x;
    if (bx >= kConvBlks) {
        const int lv = bx - kConvBlks;
        if (lv >= Spec::kLocVHeads) return;
        const int is_b = tid >> 7;   // 0 = alpha, 1 = beta
        const int lt   = tid & 127;  // 0..127
        const uint16_t* wrow =
            (is_b ? (const uint16_t*)P.lay[0].beta : (const uint16_t*)P.lay[0].alpha) +
            (size_t)lv * (size_t)Spec::kEmbd;
        const float* av = (const float*)P.lay[0].ssm_a;
        const float* dv = (const float*)P.lay[0].dt;
        __shared__ float sm[2][128];
        __shared__ float res[2];
        for (int u = 0; u < B; ++u) {
            const float* mixt = mixed_t + (size_t)u * (size_t)Spec::kEmbd;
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
            v045_lds_barrier();
            if (lt < 32) {
                float x = (sm[is_b][lt] + sm[is_b][lt + 64]) + (sm[is_b][lt + 32] + sm[is_b][lt + 96]);
                x += __shfl_down(x, 16, 32);
                x += __shfl_down(x,  8, 32);
                x += __shfl_down(x,  4, 32);
                x += __shfl_down(x,  2, 32);
                x += __shfl_down(x,  1, 32);
                if (lt == 0) res[is_b] = x;
            }
            v045_lds_barrier();
            if (tid == 0) {
                const float v = res[0] + dv[lv];
                const float sp = (v > 20.0f) ? v : __logf(1.0f + __expf(v));
                bo_t[(size_t)u * (size_t)Spec::kEmbd + (size_t)lv] = gx::tp2::sigm_f(res[1]);
                bo_t[(size_t)u * (size_t)Spec::kEmbd + (size_t)Spec::kLocVHeads + (size_t)lv] =
                    sp * av[lv];
            }
            if (u + 1 < B) v045_lds_barrier();
        }
        return;
    }

    const int c = bx * 256 + tid;
    if (c >= Spec::kGdnQkvLoc) return;
    const float* w = (const float*)P.lay[0].conv;
    const float* h = P.conv_st + (size_t)c * 4u;
    const float ch0 = h[0], ch1 = h[1], ch2 = h[2];
    const float w0 = w[(size_t)c * 4u + 0u];
    const float w1 = w[(size_t)c * 4u + 1u];
    const float w2 = w[(size_t)c * 4u + 2u];
    const float w3 = w[(size_t)c * 4u + 3u];

    for (int u = 0; u < B; ++u) {
        const int d = (int)meta->depth[u];
        const float h0 = (d >= 3)
                             ? qkv_t[(size_t)meta->anc_slot[u][d - 3] * (size_t)Spec::kGdnQkvLoc + c]
                             : ((d == 0) ? ch0 : ((d == 1) ? ch1 : ch2));
        const float h1 = (d >= 2)
                             ? qkv_t[(size_t)meta->anc_slot[u][d - 2] * (size_t)Spec::kGdnQkvLoc + c]
                             : ((d == 0) ? ch1 : ch2);
        const float h2 = (d >= 1)
                             ? qkv_t[(size_t)meta->anc_slot[u][d - 1] * (size_t)Spec::kGdnQkvLoc + c]
                             : ch2;
        const float x = qkv_t[(size_t)u * (size_t)Spec::kGdnQkvLoc + c];
        const float sv = gdn_conv4_dot(w0, w1, w2, w3, h0, h1, h2, x);
        y_t[(size_t)u * (size_t)Spec::kGdnQkvLoc + c] = gx::tp2::silu_f(sv);
    }
}

// ----------------------------------------------------------------------------
// 3. Fast Zero-Spill 8-Split 64-Thread 2-Spine Exact Sequential GDN SSM
//    (`k_gdn_ssm_split8_dyntree_v045<Spec>`):
//    - Exact `s50_fast::k_gdn_ssm_split8_s50` geometry: `grid = (kLocVHeads, 8)`,
//      `block = 64` (2 warps x 2 half-warps x 16 cols -> 128 CTAs on 35B TP=2,
//      256 CTAs on QFN TP=2, 100% CU saturation!), reads precomputed `bo_t`.
//    - `float sr[32]` holds Spine 0 (pure VGPRs, 0 spills); coalesced 64B-strided
//      `S1_base[r * 16]` in `S.ssm_tmp` (0 B new VRAM) holds Spine 1.
//    - 100% 0-ULP bit-identical to `T=1` & `k_gdn_ssm_split8_s50`; never mutates `ssm_src`.
// ----------------------------------------------------------------------------
template <typename Spec>
__global__ void __launch_bounds__(64, 8)
k_gdn_ssm_split8_dyntree_v045(gx::tp2::Args P, const DynTreeMeta* __restrict__ meta,
                              const float* __restrict__ z_t,
                              const float* __restrict__ y_t,
                              float* __restrict__ ssm_o_t,
                              const float* __restrict__ bo_t,
                              const float* __restrict__ ssm_src,
                              float* __restrict__ spine1_ssm,
                              gxi::BlockQ8_1* __restrict__ ssmo_q8 = nullptr) {
    GX_KACQ();
    static constexpr int HD = Spec::kGdnHeadDim;
    static constexpr int RN = 32;  // 4 half-warps x 32 rows = 128 rows
    static constexpr int kKOff = Spec::kLocQkHeads * HD;
    static constexpr int kVOff = 2 * Spec::kLocQkHeads * HD;
    static_assert(HD == 128 && Spec::kLocVHeads <= gx::kMaxLocVHeads,
                  "k_gdn_ssm_split8_dyntree_v045 geometry");

    const int B = meta->B;
    if (B <= 0) return;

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

    const float* S0 = ssm_src + (size_t)lv * (size_t)HD * (size_t)HD;
    // Coalesced 64-byte per-half-warp private layout inside `spine1_ssm` (exact HD*HD floats/head):
    // stride between consecutive `r` is 16 floats = 64 B (`r * 64 B in [0..1984]`, 1 base ptr).
    float* S1_base = (spine1_ssm != nullptr)
                         ? (spine1_ssm + (size_t)lv * (size_t)HD * (size_t)HD +
                            ((size_t)split * (size_t)HD + (size_t)r0) * 16u + (size_t)hl)
                         : nullptr;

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

    for (int u = 0; u < B; ++u) {
        const int src_reg = (int)meta->gdn_src[u];
        const int dst_reg = (int)meta->gdn_dst[u];
        const float* yt = y_t + (size_t)u * (size_t)Spec::kGdnQkvLoc;

        // Exact 0-ULP fused sk2 + sq2 L2 norm in 2 barriers (GUARDRAILS §3.10 non-contracted squares).
        const float k0 = yt[kKOff + (size_t)lqh * HD + tid];
        const float k1 = yt[kKOff + (size_t)lqh * HD + tid + 64];
        const float q0 = yt[(size_t)lqh * HD + tid];
        const float q1 = yt[(size_t)lqh * HD + tid + 64];
        sm_k[tid] = v045_mul_rn_f32(k0, k0) + v045_mul_rn_f32(k1, k1);
        sm_q[tid] = v045_mul_rn_f32(q0, q0) + v045_mul_rn_f32(q1, q1);
        v045_lds_barrier();
        {
            const float* sm = (wp == 0) ? sm_k : sm_q;
            float x = sm[lane] + sm[lane + 32];
            x += __shfl_down(x, 16, 32);
            x += __shfl_down(x,  8, 32);
            x += __shfl_down(x,  4, 32);
            x += __shfl_down(x,  2, 32);
            x += __shfl_down(x,  1, 32);
            if (lane == 0) sb2[wp] = rsqrtf(x + gx::tp2::kRmsEps);
        }
        v045_lds_barrier();
        const float rsk = sb2[0];
        const float rsq = sb2[1];
        sk[tid]      = k0 * rsk;
        sk[tid + 64] = k1 * rsk;
        sq[tid]      = q0 * rsq;
        sq[tid + 64] = q1 * rsq;
        v045_lds_barrier();

        const float beta = bo_t[(size_t)u * (size_t)Spec::kEmbd + (size_t)lv];
        const float g    = __expf(bo_t[(size_t)u * (size_t)Spec::kEmbd + (size_t)Spec::kLocVHeads + (size_t)lv]);

        // Exact 0-ULP ascending r = 0..127 kv chain in ONLY 2 barriers.
        if (src_reg == 0) {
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
            v045_lds_barrier();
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
            v045_lds_barrier();
        } else {
            if (wp == 0) {
                float a0 = 0.0f;
                if (hww == 0) {
#pragma unroll 1
                    for (int r = 0; r < RN; ++r) a0 = fmaf(S1_base[(size_t)r * 16u], sk[r], a0);
                }
                const float from0 = __shfl_up(a0, 16, 32);
                if (hww == 1) {
                    float a1 = from0;
#pragma unroll 1
                    for (int r = 0; r < RN; ++r) a1 = fmaf(S1_base[(size_t)r * 16u], sk[32 + r], a1);
                    sh_kv[hl] = a1;
                }
            }
            v045_lds_barrier();
            if (wp == 1) {
                float a2 = 0.0f;
                if (hww == 0) {
                    a2 = sh_kv[hl];
#pragma unroll 1
                    for (int r = 0; r < RN; ++r) a2 = fmaf(S1_base[(size_t)r * 16u], sk[64 + r], a2);
                }
                const float from2 = __shfl_up(a2, 16, 32);
                if (hww == 1) {
                    float a3 = from2;
#pragma unroll 1
                    for (int r = 0; r < RN; ++r) a3 = fmaf(S1_base[(size_t)r * 16u], sk[96 + r], a3);
                    sh_kv[hl] = a3;
                }
            }
            v045_lds_barrier();
        }

        const float kv = sh_kv[hl];
        const float delta = (yt[kVOff + (size_t)lv * HD + (size_t)col] - g * kv) * beta;

        if (src_reg == 0 && dst_reg == 0) {
            // Spine 0 in-place update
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
            v045_lds_barrier();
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
                    ssm_o_t[(size_t)u * (size_t)Spec::kGdnGateLoc + (size_t)lv * HD + (size_t)col] =
                        a3 * rsqrtf((float)HD);
                }
            }
        } else if (src_reg == 0) {
            // Spine 0 leaf (dst_reg == -1) or fork onto Spine 1 (dst_reg == 1): NEVER mutate sr[]!
            const bool save_s1 = (dst_reg == 1 && S1_base != nullptr);
            if (wp == 0) {
                float a0 = 0.0f;
                if (hww == 0) {
#pragma unroll
                    for (int r = 0; r < RN; ++r) {
                        const float sv = fmaf(g, sr[r], sk[r] * delta);
                        if (save_s1) S1_base[(size_t)r * 16u] = sv;
                        a0 = fmaf(sv, sq[r], a0);
                    }
                }
                const float from0 = __shfl_up(a0, 16, 32);
                if (hww == 1) {
                    float a1 = from0;
#pragma unroll
                    for (int r = 0; r < RN; ++r) {
                        const float sv = fmaf(g, sr[r], sk[32 + r] * delta);
                        if (save_s1) S1_base[(size_t)r * 16u] = sv;
                        a1 = fmaf(sv, sq[32 + r], a1);
                    }
                    sh_out[hl] = a1;
                }
            }
            v045_lds_barrier();
            if (wp == 1) {
                float a2 = 0.0f;
                if (hww == 0) {
                    a2 = sh_out[hl];
#pragma unroll
                    for (int r = 0; r < RN; ++r) {
                        const float sv = fmaf(g, sr[r], sk[64 + r] * delta);
                        if (save_s1) S1_base[(size_t)r * 16u] = sv;
                        a2 = fmaf(sv, sq[64 + r], a2);
                    }
                }
                const float from2 = __shfl_up(a2, 16, 32);
                if (hww == 1) {
                    float a3 = from2;
#pragma unroll
                    for (int r = 0; r < RN; ++r) {
                        const float sv = fmaf(g, sr[r], sk[96 + r] * delta);
                        if (save_s1) S1_base[(size_t)r * 16u] = sv;
                        a3 = fmaf(sv, sq[96 + r], a3);
                    }
                    ssm_o_t[(size_t)u * (size_t)Spec::kGdnGateLoc + (size_t)lv * HD + (size_t)col] =
                        a3 * rsqrtf((float)HD);
                }
            }
        } else {
            // Spine 1 read (src_reg == 1): update S1_base iff dst_reg == 1, NEVER mutate sr[]!
            const bool save_s1 = (dst_reg == 1);
            if (wp == 0) {
                float a0 = 0.0f;
                if (hww == 0) {
#pragma unroll 1
                    for (int r = 0; r < RN; ++r) {
                        const float sv = fmaf(g, S1_base[(size_t)r * 16u], sk[r] * delta);
                        if (save_s1) S1_base[(size_t)r * 16u] = sv;
                        a0 = fmaf(sv, sq[r], a0);
                    }
                }
                const float from0 = __shfl_up(a0, 16, 32);
                if (hww == 1) {
                    float a1 = from0;
#pragma unroll 1
                    for (int r = 0; r < RN; ++r) {
                        const float sv = fmaf(g, S1_base[(size_t)r * 16u], sk[32 + r] * delta);
                        if (save_s1) S1_base[(size_t)r * 16u] = sv;
                        a1 = fmaf(sv, sq[32 + r], a1);
                    }
                    sh_out[hl] = a1;
                }
            }
            v045_lds_barrier();
            if (wp == 1) {
                float a2 = 0.0f;
                if (hww == 0) {
                    a2 = sh_out[hl];
#pragma unroll 1
                    for (int r = 0; r < RN; ++r) {
                        const float sv = fmaf(g, S1_base[(size_t)r * 16u], sk[64 + r] * delta);
                        if (save_s1) S1_base[(size_t)r * 16u] = sv;
                        a2 = fmaf(sv, sq[64 + r], a2);
                    }
                }
                const float from2 = __shfl_up(a2, 16, 32);
                if (hww == 1) {
                    float a3 = from2;
#pragma unroll 1
                    for (int r = 0; r < RN; ++r) {
                        const float sv = fmaf(g, S1_base[(size_t)r * 16u], sk[96 + r] * delta);
                        if (save_s1) S1_base[(size_t)r * 16u] = sv;
                        a3 = fmaf(sv, sq[96 + r], a3);
                    }
                    ssm_o_t[(size_t)u * (size_t)Spec::kGdnGateLoc + (size_t)lv * HD + (size_t)col] =
                        a3 * rsqrtf((float)HD);
                }
            }
        }
        if (u + 1 < B) v045_lds_barrier();
    }

    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
    __syncthreads();
    __shared__ int sh_last;
    if (tid == 0) {
        const unsigned prev = __hip_atomic_fetch_add(&g_v045_dyntree_done[lv], 1u,
                                                     __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
        if (prev == 7u) {
            __hip_atomic_store(&g_v045_dyntree_done[lv], 0u, __ATOMIC_RELEASE,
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
    for (int u = 0; u < B; ++u) {
        const size_t off = (size_t)u * (size_t)Spec::kGdnGateLoc + (size_t)lv * HD;
        const float o0 = ssm_o_t[off + tid];
        const float o1 = ssm_o_t[off + tid + 64];
        sm_k[tid] = v045_mul_rn_f32(o0, o0) + v045_mul_rn_f32(o1, o1);
        v045_lds_barrier();
        if (wp == 0) {
            float x = sm_k[lane] + sm_k[lane + 32];
            x += __shfl_down(x, 16, 32);
            x += __shfl_down(x,  8, 32);
            x += __shfl_down(x,  4, 32);
            x += __shfl_down(x,  2, 32);
            x += __shfl_down(x,  1, 32);
            if (lane == 0) sb2[1] = rsqrtf(x / (float)HD + gx::tp2::kRmsEps);
        }
        v045_lds_barrier();
        const float r = sb2[1];
        const float so0 = o0 * r * vh[tid]      * gx::tp2::sigm_f(z_t[off + tid]);
        const float so1 = o1 * r * vh[tid + 64] * gx::tp2::sigm_f(z_t[off + tid + 64]);
        ssm_o_t[off + tid]      = so0;
        ssm_o_t[off + tid + 64] = so1;
        if (ssmo_q8 != nullptr) {
            gxi::ibq_make_reg_warp(so0, ssmo_q8 + ((off + tid) >> 5), lane);
            gxi::ibq_make_reg_warp(so1, ssmo_q8 + ((off + tid + 64) >> 5), lane);
        }
    }
}

#if !defined(GX_V045_KERNELS_ONLY)
// Track R5.3: Extended GDN dynamic-tree launcher allowing `skip_conv_ab = true` when Track R3's
// fused `k_v04_gdn_qkv_gate_conv_ab_wmma` already computed `S.y` and `S.block_out` via `anc_slot`.
// Guarantees `ssmo_q8` is ALWAYS populated with 0-ULP `ibq_make_reg_warp` when non-null.
template <typename Spec>
static inline void launch_gdn_dyntree_v045_ex(const gx::tp2::Args& P, const DynTreeMeta* d_meta,
                                              const float* mixed_in, const float* qkv_in,
                                              gx::tp2::BatchSpace& S, hipStream_t s,
#if defined(GX_V045_QSA_LAUNCH_FWD_DECL)
                                              gxi::BlockQ8_1* ssmo_q8,
                                              bool skip_conv_ab,
                                              bool* out_have_soq8) {
#else
                                              gxi::BlockQ8_1* ssmo_q8 = nullptr,
                                              bool skip_conv_ab = false,
                                              bool* out_have_soq8 = nullptr) {
#endif
    if (out_have_soq8) *out_have_soq8 = false;
    if (!skip_conv_ab) {
        static constexpr int kConvAbGrid = ((Spec::kGdnQkvLoc + 255) / 256) + Spec::kLocVHeads;
        k_gdn_conv_ab_dyntree_v045<Spec><<<kConvAbGrid, 256, 0, s>>>(
            P, d_meta, mixed_in, qkv_in, S.y, S.block_out);
    }
    k_gdn_ssm_split8_dyntree_v045<Spec><<<dim3((unsigned)Spec::kLocVHeads, 8u), 64, 0, s>>>(
        P, d_meta, S.z, S.y, S.ssmo, S.block_out, P.ssm_st, S.ssm_tmp, ssmo_q8);
    if (out_have_soq8) *out_have_soq8 = (ssmo_q8 != nullptr);
    GXH(hipGetLastError());
}

template <typename Spec>
static inline void launch_gdn_dyntree_v045(const gx::tp2::Args& P, const DynTreeMeta* d_meta,
                                           const float* mixed_in, const float* qkv_in,
                                           gx::tp2::BatchSpace& S, hipStream_t s,
#if defined(GX_V045_QSA_LAUNCH_FWD_DECL)
                                           gxi::BlockQ8_1* ssmo_q8) {
#else
                                           gxi::BlockQ8_1* ssmo_q8 = nullptr) {
#endif
    launch_gdn_dyntree_v045_ex<Spec>(P, d_meta, mixed_in, qkv_in, S, s, ssmo_q8, false, nullptr);
}
#endif  // !defined(GX_V045_KERNELS_ONLY)

// ----------------------------------------------------------------------------
// 4. Dynamic-Tree QSA Prep (`k_qsa_prep_dyntree_v045<Spec>`)
//    Q/K RMSNorm + RoPE at `dyntree_rope_pos(meta->pos0 + meta->depth[u])`,
//    writing K/V into physical slot `meta->pos0 + u` across FP16, INT8, NVFP4,
//    and NV-KV+ (`P.kv_page_slot`).
// ----------------------------------------------------------------------------
template <typename Spec>
__global__ void k_qsa_prep_dyntree_v045(gx::tp2::Args P, const DynTreeMeta* __restrict__ meta,
                                        float* __restrict__ qg_t, float* __restrict__ kv_t,
                                        int tok_base = 0) {
    GX_KACQ();
    static constexpr int HD = Spec::kQsaHeadDim;
    static constexpr int KVH = Spec::kLocKvHeads;
    const int b = (int)blockIdx.x;
    const int u = tok_base + (int)blockIdx.y;
    const int tid = (int)threadIdx.x;
    if (u >= meta->B) return;

    const int pos = dyntree_rope_pos(meta->pos0 + (int)meta->depth[u]);
    const int kvslot = meta->pos0 + u;

    if (b >= Spec::kLocQHeads) {
        const int kvh = b - Spec::kLocQHeads;
        float* x = kv_t + (size_t)u * (size_t)(2 * KVH * HD) + (size_t)kvh * HD;
        float* xv = kv_t + (size_t)u * (size_t)(2 * KVH * HD) + (size_t)(KVH + kvh) * HD;
        const float* gamma = (const float*)P.lay[0].k_norm;
        float ss = 0.0f;
        for (int i = tid; i < HD; i += (int)blockDim.x) ss = fmaf(x[i], x[i], ss);
        ss = gx::tp2::block_red(ss);
        __shared__ float r;
        if (tid == 0) r = rsqrtf(ss / (float)HD + gx::tp2::kRmsEps);
        __syncthreads();
        for (int i = tid; i < HD; i += (int)blockDim.x) x[i] = x[i] * r * gamma[i];
        __syncthreads();
        if (tid < (gx::tp2::kNrot >> 1)) {
            const int i = tid;
            const float th =
                (float)pos * __powf(gx::tp2::kRopeBase, -2.0f * (float)i / (float)gx::tp2::kNrot);
            const float cs = __cosf(th), sn = __sinf(th);
            const float a = x[i], bb = x[i + (gx::tp2::kNrot >> 1)];
            x[i] = a * cs - bb * sn;
            x[i + (gx::tp2::kNrot >> 1)] = a * sn + bb * cs;
        }
        __syncthreads();
        if (P.kv_i8) {
            if constexpr (gx::tp2::kAllowNvfp4Kv) {
                if (P.kv_i8 == 2) {
                    gx::tp2::kv4_store_pair(P, x, xv, kvslot, kvh);
                    return;
                }
            }
            gx::tp2::kv8_store(x, gx::tp2::kv8_kw(P, kvslot, kvh),
                               gx::tp2::kv8_ksw(P, kvslot, kvh), HD);
            gx::tp2::kv8_store(xv, gx::tp2::kv8_vw(P, kvslot, kvh),
                               gx::tp2::kv8_vsw(P, kvslot, kvh), HD);
            return;
        }
        __half* kc =
            P.kc + ((size_t)gx::tp2::kv_fp16_head(P, kvh) * (size_t)gx::tp2::kMaxPos + (size_t)kvslot) * HD;
        __half* vc =
            P.vc + ((size_t)gx::tp2::kv_fp16_head(P, kvh) * (size_t)gx::tp2::kMaxPos + (size_t)kvslot) * HD;
        for (int i = tid; i < HD; i += (int)blockDim.x) {
            kc[i] = __float2half(x[i]);
            vc[i] = __float2half(xv[i]);
        }
        return;
    }

    float* qv = qg_t + (size_t)u * (size_t)Spec::kQsaQLoc + (size_t)b * (2 * HD);
    const float* gamma = (const float*)P.lay[0].q_norm;
    float ss = 0.0f;
    if (tid < HD) ss = fmaf(qv[tid], qv[tid], ss);
    ss = gx::tp2::block_red(ss);
    __shared__ float r;
    if (tid == 0) r = rsqrtf(ss / (float)HD + gx::tp2::kRmsEps);
    __syncthreads();
    if (tid < HD) qv[tid] = qv[tid] * r * gamma[tid];
    __syncthreads();
    if (tid < (gx::tp2::kNrot >> 1)) {
        const int i = tid;
        const float th =
            (float)pos * __powf(gx::tp2::kRopeBase, -2.0f * (float)i / (float)gx::tp2::kNrot);
        const float cs = __cosf(th), sn = __sinf(th);
        const float a = qv[i], bb = qv[i + (gx::tp2::kNrot >> 1)];
        qv[i] = a * cs - bb * sn;
        qv[i + (gx::tp2::kNrot >> 1)] = a * sn + bb * cs;
    }
}

// Companion M-RoPE-ready dynamic-tree indexer Q prep (0-ULP identical to `d1_batch::k_idx_q_b`).
template <typename Spec>
__global__ void k_idx_q_dyntree_v045(float* __restrict__ q_t,
                                     const float* __restrict__ gamma,
                                     const DynTreeMeta* __restrict__ meta) {
    GX_KACQ();
    static constexpr int kH = Spec::kIdxHeads;
    static constexpr int kD = Spec::kIdxDim;
    const int h = (int)blockIdx.x;
    const int tok = (int)blockIdx.y;
    const int t = (int)threadIdx.x;
    if (tok >= meta->B) return;

    const int pos = dyntree_rope_pos(meta->pos0 + (int)meta->depth[tok]);
    float* row = q_t + ((size_t)tok * (size_t)kH + (size_t)h) * (size_t)kD;
    __shared__ float sm[kD];
    const float x = row[t];
    sm[t] = x * x;
    __syncthreads();
    for (int s = kD >> 1; s > 0; s >>= 1) {
        if (t < s) sm[t] += sm[t + s];
        __syncthreads();
    }
    const float r = rsqrtf(sm[0] * (1.0f / (float)kD) + gx::tp2::kRmsEps);
    sm[t] = x * r * gamma[t];
    __syncthreads();
    if (t < (gx::tp2::kNrot >> 1)) {
        const int i = t, j = t + (gx::tp2::kNrot >> 1);
        const float th =
            (float)pos * __powf(gx::tp2::kRopeBase, -2.0f * (float)i / (float)gx::tp2::kNrot);
        const float cs = __cosf(th), sn = __sinf(th);
        const float a = sm[i], b = sm[j];
        sm[i] = a * cs - b * sn;
        sm[j] = a * sn + b * cs;
    }
    __syncthreads();
    row[t] = sm[t];
}

// ----------------------------------------------------------------------------
// 5. Non-Mutating Block-4 Pooled Indexer Key Builder (`k_idx_k_append_dyntree_v045<Spec>`)
//    `grid = B`, `block = 128`. Emits pooled+normed+RoPE'd key into `tree_idx_pool[w * 128]`
//    for every completing node `w` (`pos_w == 0 || (pos_w & 3) == 3`).
//    NEVER mutates `P.idx_pool`, `P.idx_tail`, or `P.idx_dead`!
// ----------------------------------------------------------------------------
template <typename Spec>
__global__ void k_idx_k_append_dyntree_v045(const DynTreeMeta* __restrict__ meta,
                                            const float* __restrict__ ktmp_t,
                                            const float* __restrict__ gamma,
                                            const float* __restrict__ idx_tail,
                                            __half* __restrict__ tree_idx_pool) {
    GX_KACQ();
    static constexpr int kD = Spec::kIdxDim;
    static_assert(kD == 128, "k_idx_k_append_dyntree_v045 expects kIdxDim == 128");
    const int w = (int)blockIdx.x;
    const int tid = (int)threadIdx.x;
    if (w >= meta->B) return;

    const int d = (int)meta->depth[w];
    const int pos_w = meta->pos0 + d;
    if (pos_w > 0 && (pos_w & 3) != 3) return;

    const float vw = __half2float(__float2half_rn(ktmp_t[(size_t)w * (size_t)kD + tid]));
    float s;
    if (pos_w == 0) {
        s = 4.0f * vw;
    } else {
        // Match `k_idx_k_append`: at pos==0, tail[0] is NOT overwritten, so pos_w==3 reads idx_tail[0].
        const float t0 = (d >= 3 && pos_w > 3)
                             ? __half2float(__float2half_rn(
                                   ktmp_t[(size_t)meta->anc_slot[w][d - 3] * (size_t)kD + tid]))
                             : idx_tail[0 * kD + tid];
        const float t1 = (d >= 2)
                             ? __half2float(__float2half_rn(
                                   ktmp_t[(size_t)meta->anc_slot[w][d - 2] * (size_t)kD + tid]))
                             : idx_tail[1 * kD + tid];
        const float t2 = (d >= 1)
                             ? __half2float(__float2half_rn(
                                   ktmp_t[(size_t)meta->anc_slot[w][d - 1] * (size_t)kD + tid]))
                             : idx_tail[2 * kD + tid];
        s = ((t0 + t1) + t2) + vw;
    }

    const float mean = s * 0.25f;
    __shared__ float sm[kD];
    sm[tid] = mean * mean;
    __syncthreads();
    for (int q = kD >> 1; q > 0; q >>= 1) {
        if (tid < q) sm[tid] += sm[tid + q];
        __syncthreads();
    }
    const float r = rsqrtf(sm[0] * (1.0f / (float)kD) + gx::tp2::kRmsEps);
    sm[tid] = r * mean * gamma[tid];
    __syncthreads();
    if (tid < (gx::tp2::kNrot >> 1)) {
        const int i = tid, j = tid + (gx::tp2::kNrot >> 1);
        const int rp = dyntree_idx_grp_pos(pos_w, i);
        const float th =
            (float)rp * __powf(gx::tp2::kRopeBase, -2.0f * (float)i / (float)gx::tp2::kNrot);
        const float cs = __cosf(th), sn = __sinf(th);
        const float a0 = sm[i], b0 = sm[j];
        sm[i] = a0 * cs - b0 * sn;
        sm[j] = a0 * sn + b0 * cs;
    }
    __syncthreads();
    tree_idx_pool[(size_t)w * (size_t)kD + tid] = __float2half(sm[tid]);
}

// ----------------------------------------------------------------------------
// 6. Dynamic-Tree Block-4 Indexer Scorer (`k_idx_score_dyntree_v045<Spec, kTileQ>`)
//    Tiles queries in chunks of `kTileQ` (default 16: LDS = 41,920 B <= 42 KiB <= 55,296 B,
//    1 pass for B <= 16, 2 passes/grid.y tiles for B = 17..32; 0 spills, 0 local arrays).
//    - Committed blocks `b < (pos0 >> 2)` read `sk[j]` (from `P.idx_pool`).
//    - In-tree completed blocks `b >= (pos0 >> 2)` read `tree_idx_pool[blk_node[u][b - b0] * 128]`.
//    - Partial tail blocks read `dead[i]` and add `+ 1e9f`.
// ----------------------------------------------------------------------------
template <typename Spec, int kTileQ = 16>
__global__ void k_idx_score_dyntree_v045(const DynTreeMeta* __restrict__ meta,
                                         const __half* __restrict__ pool,
                                         const float* __restrict__ dead,
                                         const __half* __restrict__ tree_idx_pool,
                                         const float* __restrict__ q_t,
                                         int nbmax,
                                         float* __restrict__ score_t) {
    GX_KACQ();
    static constexpr int kH = Spec::kIdxHeads;
    static constexpr int kD = Spec::kIdxDim;
    static_assert(kH == 4 && kD == 128, "k_idx_score_dyntree_v045 expects 4 heads x 128 dim");
    static_assert(kTileQ >= 1 && kTileQ <= 16, "k_idx_score_dyntree_v045 requires kTileQ in [1..16]");

    const int B = meta->B;
    if (B <= 0 || nbmax <= 0) return;

    const int pos0 = meta->pos0;
    const int b_tree0 = pos0 >> 2;
    const int tid = (int)threadIdx.x;
    const int j = tid >> 2;
    const int h = tid & 3;
    const int stride_blk = (int)gridDim.x * 32;

    __shared__ float sq[kTileQ][4][129];
    __shared__ __align__(16) __half sk[32][136];
    __shared__ int sh_nkv[kTileQ];
    __shared__ int sh_nb[kTileQ];
    __shared__ int sh_bend[kTileQ];
    __shared__ int sh_max_nkv;
    __shared__ int sh_bend_max;

    for (int q0 = (int)blockIdx.y * kTileQ; q0 < B; q0 += (int)gridDim.y * kTileQ) {
        const int q_cnt = ((B - q0) < kTileQ) ? (B - q0) : kTileQ;
        if (tid == 0) {
            int mnkv = 0, bmax = 0;
            for (int t = 0; t < q_cnt; ++t) {
                const int u = q0 + t;
                const int nkv = pos0 + (int)meta->depth[u] + 1;
                const int nb = (nkv + 3) >> 2;
                const int bend = (nb < nbmax) ? nb : nbmax;
                sh_nkv[t] = nkv;
                sh_nb[t] = nb;
                sh_bend[t] = bend;
                if (nkv > mnkv) mnkv = nkv;
                if (bend > bmax) bmax = bend;
            }
            sh_max_nkv = mnkv;
            sh_bend_max = bmax;
        }
        __syncthreads();
        if (sh_max_nkv <= Spec::kIdxWidth) {
            __syncthreads();
            continue;
        }

        const int bend_max = sh_bend_max;
#pragma unroll 1
        for (int t = 0; t < q_cnt; ++t) {
            const float* qt = q_t + (size_t)(q0 + t) * (size_t)(kH * kD);
            sq[t][0][tid] = qt[tid];
            sq[t][1][tid] = qt[128 + tid];
            sq[t][2][tid] = qt[256 + tid];
            sq[t][3][tid] = qt[384 + tid];
        }
        __syncthreads();

        for (int b0 = (int)blockIdx.x * 32; b0 < bend_max; b0 += stride_blk) {
            const int nblk = (bend_max - b0 < 32) ? (bend_max - b0) : 32;
            const uint4* src = (const uint4*)(pool + (size_t)b0 * 128u);
            const int nu4 = nblk * 16;
            for (int v = tid; v < nu4; v += 128) ((uint4*)sk[v >> 4])[v & 15] = src[v];
            __syncthreads();

            const int b = b0 + j;
#pragma unroll 1
            for (int t = 0; t < q_cnt; ++t) {
                const int nkv_t = sh_nkv[t];
                if (nkv_t <= Spec::kIdxWidth) continue;
                const int nb_t = sh_nb[t];
                const int bend_t = sh_bend[t];
                const int u = q0 + t;

                float r = 0.0f;
                bool part = false;
                const bool act = (j < nblk && b < bend_t);
                if (act) {
                    part = (b == nb_t - 1) && ((nkv_t & 3) != 0);
                    float d = 0.0f;
                    if (part) {
                        for (int i = 0; i < 128; ++i) d = fmaf(sq[t][h][i], dead[i], d);
                    } else if (b >= b_tree0) {
                        const int off = b - b_tree0;
                        const int w = (off >= 0 && off < 5) ? (int)meta->blk_node[u][off] : -1;
                        const __half* kk = (w >= 0) ? (tree_idx_pool + (size_t)w * 128u) : sk[j];
                        for (int i = 0; i < 128; ++i) d = fmaf(sq[t][h][i], __half2float(kk[i]), d);
                    } else {
                        const __half* kk = sk[j];
                        for (int i = 0; i < 128; ++i) d = fmaf(sq[t][h][i], __half2float(kk[i]), d);
                    }
                    r = fmaxf(d, 0.0f);
                }
                const float r1 = __shfl_down(r, 1);
                const float r2 = __shfl_down(r, 2);
                const float r3 = __shfl_down(r, 3);
                if (act && h == 0) {
                    const float s = ((r + r1) + r2) + r3;
                    score_t[(size_t)u * (size_t)nbmax + (size_t)b] = part ? (s + 1e9f) : s;
                }
            }
            __syncthreads();
        }
    }
}

// ----------------------------------------------------------------------------
// 7. Ancestor-Masked 4-Head Split-KV QSA Attention (`k_qsa_attn_gqa8_dyntree_v045<Spec>`)
//    Exact `s50_fast::k_qsa_attn_gqa8_s50` geometry (`NH=4`, `kChunk=128`, 16-deep
//    prefetched `vv[16]`, 6.6 KB static LDS, 0 spills):
//    - 100% 0-ULP bit-identical online-softmax tile boundaries (`kChunk=128`) to `T=1`
//      and linear `T=2..16` across ALL sequence lengths (5 -> 950K), FP16/INT8/NVFP4,
//      and paged `NV-KV+` (`kv_page_slot`).
//    - 4x lower KV bandwidth than 1-head `k_qsa_dyntree_wmma_v045`.
// ----------------------------------------------------------------------------
template <typename Spec>
__global__ void __launch_bounds__(256, 4)
k_qsa_attn_gqa8_dyntree_v045(gx::tp2::Args P, const DynTreeMeta* __restrict__ meta,
                             const float* __restrict__ qg_t,
                             const int* __restrict__ sel_base,
                             const int* __restrict__ nsel_t,
                             int sel_stride,
                             float* __restrict__ part_base,
                             int tok_base = 0) {
    GX_KACQ();
    static constexpr int HD = Spec::kQsaHeadDim;
    static constexpr int NH = 4;                  // 4 Q heads/block (2 groups for GQA-8, 3 for GQA-12)
    static constexpr int kHGrps = Spec::kGqaRatio / NH;
    static constexpr int kChunk = 128;
    static constexpr int kSplits = gx::tp2::kQsaSplits;
    static_assert(HD == 256 && kSplits == 16 &&
                      (Spec::kGqaRatio == 8 || Spec::kGqaRatio == 12) && Spec::kLocKvHeads <= 2,
                  "k_qsa_attn_gqa8_dyntree_v045 expects GQA-8 or GQA-12");

    const int si      = (int)blockIdx.x;  // 0..15
    const int by      = (int)blockIdx.y;  // 0..(kHGrps * kLocKvHeads - 1)
    const int kvh     = (kHGrps == 2) ? (by >> 1) : (by / kHGrps);
    const int hgrp    = (kHGrps == 2) ? (by & 1)  : (by - kvh * kHGrps);
    const int local_t = (int)blockIdx.z;
    const int tok     = tok_base + local_t;
    if (tok >= meta->B) return;

    const int hbase = kvh * Spec::kGqaRatio + hgrp * NH;
    const int tid   = (int)threadIdx.x;
    const int wid   = tid >> 5;           // 0..7
    const int lane  = tid & 31;           // 0..31
    const int grp   = tid >> 6;           // 0..3 (int8 KV scale group)

    const int nsel   = (sel_base != nullptr && nsel_t != nullptr) ? nsel_t[tok] : -1;
    const int sparse = (nsel > 0) ? 1 : 0;
    const int n      = sparse ? nsel : (meta->pos0 + (int)meta->depth[tok] + 1);
    const int* sel   = sparse ? (sel_base + (size_t)tok * (size_t)sel_stride) : nullptr;
    const int span   = (n + kSplits - 1) / kSplits;
    const int n_act  = (n + span - 1) / span;
    const int s0     = si * span;
    const float* qg  = qg_t + (size_t)tok * (size_t)Spec::kQsaQLoc;
    float* tpart     = part_base + (size_t)local_t * (size_t)Spec::kLocQHeads * (size_t)kSplits * (size_t)(2 + HD);

    if (si >= n_act) {
#pragma unroll
        for (int h = 0; h < NH; ++h) {
            float* p = tpart + ((size_t)(hbase + h) * (size_t)kSplits + (size_t)si) * (2 + HD);
            p[2 + tid] = 0.0f;
            if (tid == 0) { p[0] = -1e30f; p[1] = 0.0f; }
        }
        return;
    }

    __shared__ __align__(16) float sq[NH][HD];      // 4,096 B (reused for spt[128][4] during V phase)
    __shared__ float sp[NH][kChunk];                // 2,048 B (scores)
    __shared__ int   scell[kChunk];                 //   512 B (ancestor-masked physical cell index)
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
            const size_t hb = (size_t)gx::tp2::kv_fp16_head(P, kvh) * (size_t)gx::tp2::kMaxPos;
            return __half2float(P.kc[(hb + (size_t)cell) * HD + (size_t)d]);
        } else if constexpr (gx::tp2::kAllowNvfp4Kv) {
            if (P.kv_i8 == 2) {
                return gx::tp2::kv4_elem_at(gx::tp2::kv8_k(P, cell, kvh),
                                            gx::tp2::kv8_ksp(P, cell, kvh), d);
            }
        }
        return gx::tp2::kv8_ks(P, cell, d >> 6, kvh) * (float)gx::tp2::kv8_k(P, cell, kvh)[d];
    };
    auto load_v_elem = [&](int cell, int d) -> float {
        if (P.kv_i8 == 0) {
            const size_t hb = (size_t)gx::tp2::kv_fp16_head(P, kvh) * (size_t)gx::tp2::kMaxPos;
            return __half2float(P.vc[(hb + (size_t)cell) * HD + (size_t)d]);
        } else if constexpr (gx::tp2::kAllowNvfp4Kv) {
            if (P.kv_i8 == 2) {
                return gx::tp2::kv4_elem_at(gx::tp2::kv8_v(P, cell, kvh),
                                            gx::tp2::kv8_vsp(P, cell, kvh), d);
            }
        }
        return gx::tp2::kv8_vs(P, cell, grp, kvh) * (float)gx::tp2::kv8_v(P, cell, kvh)[d];
    };

    for (int t0 = s0; t0 < s1; t0 += kChunk) {
        const int cnt = min(kChunk, s1 - t0);

#pragma unroll
        for (int h = 0; h < NH; ++h) {
            sq[h][tid] = qg[(size_t)(hbase + h) * (2 * HD) + (size_t)tid];
        }
        if (tid < cnt) {
            const int raw_c = sparse ? sel[t0 + tid] : (t0 + tid);
            scell[tid] = dyntree_phys_cell(*meta, tok, raw_c);
        }
        v045_lds_barrier();

        for (int c0 = 0; c0 < cnt; c0 += 16) {
            const int ca = c0 + wid;
            const int cb = c0 + wid + 8;
            if (cb < cnt) {
                const int cell_a = scell[ca];
                const int cell_b = scell[cb];
                float ka[8], kb[8];
                if (P.kv_i8 == 1) {
                    const int8_t* kpa = gx::tp2::kv8_k(P, cell_a, kvh);
                    const int8_t* kpb = gx::tp2::kv8_k(P, cell_b, kvh);
                    const __half* ksa = gx::tp2::kv8_ksp(P, cell_a, kvh);
                    const __half* ksb = gx::tp2::kv8_ksp(P, cell_b, kvh);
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
                    const int8_t* kpa = gx::tp2::kv8_k(P, cell_a, kvh);
                    const __half* ksa = gx::tp2::kv8_ksp(P, cell_a, kvh);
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
        v045_lds_barrier();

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
        v045_lds_barrier();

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
                    vv[j] = gx::tp2::kv8_vs(P, cell, grp, kvh) * (float)gx::tp2::kv8_v(P, cell, kvh)[tid];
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
                ? (gx::tp2::kv8_vs(P, scell[c], grp, kvh) * (float)gx::tp2::kv8_v(P, scell[c], kvh)[tid])
                : load_v_elem(scell[c], tid);
            const float4 w0 = *(const float4*)(&spt[c][0]);
            acc[0] = fmaf(w0.x, v, acc[0]);
            acc[1] = fmaf(w0.y, v, acc[1]);
            acc[2] = fmaf(w0.z, v, acc[2]);
            acc[3] = fmaf(w0.w, v, acc[3]);
        }
        if (t0 + kChunk < s1) v045_lds_barrier();
    }

#pragma unroll
    for (int h = 0; h < NH; ++h) {
        float* p = tpart + ((size_t)(hbase + h) * (size_t)kSplits + (size_t)si) * (2 + HD);
        if (tid == 0) { p[0] = sh_m[h]; p[1] = sh_l[h]; }
        p[2 + tid] = acc[h];
    }
}

#if !defined(GX_V045_KERNELS_ONLY)
// Track R5.3: Audited dynamic-tree QSA launcher guaranteeing 0-ULP `attn_o_q8` write across ALL
// paths (1-split & multi-split merge, dense & sparse indexer, unpaged FP16/INT8/NVFP4 & paged
// NV-KV+, kLocKvHeads == 1 & 2, B in 1..32) whenever `attn_o_q8 != nullptr`, reporting exact
// status via `*out_have_aoq8` so `tp2_batch.hip` dispatches Track R3's 1-launch `aout8` +
// 16-group `P2.2` AR+HCW with zero standalone `k_quant_q8_b`.
template <typename Spec>
static inline bool launch_qsa_dyntree_v045_ex(gx::tp2::Args* Pt, const DynTreeMeta* d_meta, int B,
                                              const gx::tp2::LayerAddr& A, gx::tp2::BatchSpace& S,
                                              int L, hipStream_t s,
#if defined(GX_V045_QSA_LAUNCH_FWD_DECL)
                                              __half* tree_idx_pool,
                                              int* phys_pos_buf,
                                              gxi::BlockQ8_1* attn_o_q8,
                                              const gxi::BlockQ8_1* mq8,
                                              bool* out_have_aoq8) {
#else
                                              __half* tree_idx_pool = nullptr,
                                              int* phys_pos_buf = nullptr,
                                              gxi::BlockQ8_1* attn_o_q8 = nullptr,
                                              const gxi::BlockQ8_1* mq8 = nullptr,
                                              bool* out_have_aoq8 = nullptr) {
#endif
    if constexpr (Spec::kFamily == gx::ModelFamily::kNemoChonk95B ||
                  Spec::kFamily == gx::ModelFamily::kDeepSeekV41Flash) {
        (void)Pt; (void)d_meta; (void)B; (void)A; (void)S; (void)L; (void)s;
        (void)tree_idx_pool; (void)phys_pos_buf; (void)attn_o_q8; (void)mq8;
        if (out_have_aoq8) *out_have_aoq8 = false;
        return false;
    } else {
    static_assert(Spec::kQsaHeadDim == 256 && (Spec::kQsaOutKLoc & 31) == 0 &&
                      (Spec::kGqaRatio % 4) == 0 && Spec::kLocKvHeads >= 1 &&
                      Spec::kLocKvHeads <= 2,
                  "launch_qsa_dyntree_v045_ex requires HD=256, 32-elem aligned QSA out, GQA%4==0, KVH in [1..2]");
    if (out_have_aoq8) *out_have_aoq8 = false;
    if (!Pt || !d_meta || B < 1 || B > kMaxTreeNodes || B > S.maxt) return false;
    if (!S.qsa_part_b || !S.qg || !S.kv || !S.attn_o) return false;
    __half* tpool = tree_idx_pool ? tree_idx_pool : reinterpret_cast<__half*>(S.scr);
    int* ppos = phys_pos_buf ? phys_pos_buf : reinterpret_cast<int*>(S.scr2);
    if (!tpool || !ppos) return false;

    // Populate `ppos[u] = pos0 + u` (NV-KV+ physical scratch pages) and `S.pos[u] = pos0 + depth[u]`.
    k_dyntree_fill_phys_pos_v045<<<1, 32, 0, s>>>(d_meta, ppos, S.pos);
    GXH(hipGetLastError());

    const int* sel_ptr = nullptr;
    const int* nsel_ptr = nullptr;
    if (A.idx_on && Pt[0].idx_pool != nullptr) {
        if (!A.idxq8.q || !A.idxk8.q || !S.idx_q_t || !S.idx_ktmp_t || !S.idx_sel_t ||
            !S.idx_nsel_t || !S.aux_isc || Pt[0].idx_blocks <= 0)
            return false;
        const int qdim = Spec::kIdxHeads * Spec::kIdxDim;
        const int kdim = Spec::kIdxDim;
        const int isl = Spec::global_kv_slot(L);
        float* ktmp_L = S.idx_ktmp_t + (size_t)isl * (size_t)S.maxt * (size_t)kdim;
        bool idx_qk_done = false;
        if (mq8 != nullptr && (gx::tp2::w6c_idx::w6c_mask() & 4) && B >= 2 && B <= gx::tp2::kMaxT) {
            if (gx::tp2::w6b_batch::launch_gemv_q8_w6b(A.idxq8, mq8, S.idx_q_t, qdim,
                                                       Spec::kEmbd, B, qdim, s) &&
                gx::tp2::w6b_batch::launch_gemv_q8_w6b(A.idxk8, mq8, ktmp_L, kdim,
                                                       Spec::kEmbd, B, kdim, s)) {
                idx_qk_done = true;
            }
        }
        if (!idx_qk_done) {
            if (!gx::tp2::tq8_b(A.idxq8, S.mixed, S.idx_q_t, qdim, Spec::kEmbd, B, Spec::kEmbd, qdim, s))
                return false;
            if (!gx::tp2::tq8_b(A.idxk8, S.mixed, ktmp_L, kdim, Spec::kEmbd, B, Spec::kEmbd, kdim, s))
                return false;
        }
        k_idx_q_dyntree_v045<Spec><<<dim3(Spec::kIdxHeads, (unsigned)B), Spec::kIdxDim, 0, s>>>(
            S.idx_q_t, (const float*)A.idx_qn, d_meta);
        k_idx_k_append_dyntree_v045<Spec><<<(unsigned)B, Spec::kIdxDim, 0, s>>>(
            d_meta, ktmp_L, (const float*)A.idx_kn, Pt[0].idx_tail, tpool);

        const int nbmax = Pt[0].idx_blocks > 0 ? Pt[0].idx_blocks : 1;
        int* sel_base = (int*)S.idx_sel_t;
        bool v055_dpf_done = false;
        bool v055_quad_done = false;
#ifdef GX_V055_QSA_EXACT_LOADED
        if (::gx::v055_qsa::dpf_enabled(nbmax)) {
            v055_dpf_done = ::gx::v055_qsa::launch_qsa_dpf_v055<true, DynTreeMeta>(
                isl, Pt[0].idx_pool, Pt[0].idx_dead, S.idx_q_t, S.pos, B, nbmax,
                Spec::kIdxWidth, 2056, S.aux_isc, sel_base, S.idx_nsel_t, s, d_meta, tpool);
        }
        if (!v055_dpf_done && ::gx::v055_qsa::quad_enabled(nbmax)) {
            v055_quad_done = ::gx::v055_qsa::launch_qsa_quad_v055<true, DynTreeMeta>(
                Pt[0].idx_pool, Pt[0].idx_dead, S.idx_q_t, S.pos, B, nbmax,
                Spec::kIdxWidth, S.aux_isc, s, d_meta, tpool);
        }
#endif
        if (!v055_dpf_done && !v055_quad_done) {
            const int sblk = ((nbmax + 31) / 32 < 768) ? ((nbmax + 31) / 32) : 768;
            const int g_sc = sblk > 0 ? sblk : 1;
            const int q_tiles = (B + 15) / 16;
            k_idx_score_dyntree_v045<Spec, 16><<<dim3((unsigned)g_sc, (unsigned)q_tiles), 128, 0, s>>>(
                d_meta, Pt[0].idx_pool, Pt[0].idx_dead, tpool, S.idx_q_t, nbmax, S.aux_isc);
        }
        // Chunk by 16 so `launch_idx_select_1blk` / `GVR` (`kDecSel2MaxT == 16`) accelerates
        // both B <= 16 (1 launch) and B = 17..32 (2 launches) transparently!
        if (!v055_dpf_done)
        for (int s0 = 0; s0 < B; s0 += 16) {
            const int cT = ((B - s0) < 16) ? (B - s0) : 16;
            if (!gx::tp2::w6c_idx::launch_idx_select_1blk<Spec>(
                    S.aux_isc + (size_t)s0 * (size_t)nbmax, nbmax, Spec::kIdxWidth, S.pos + s0,
                    sel_base + (size_t)s0 * 2056u, S.idx_nsel_t + s0, cT, 2056, s)) {
                for (int t = 0; t < cT; ++t) {
                    const int u = s0 + t;
                    gx::tp2::w4f_prod::launch_idx_select_cd<Spec>(
                        S.aux_isc + (size_t)u * (size_t)nbmax, nbmax, Spec::kIdxWidth, S.pos + u,
                        sel_base + (size_t)u * 2056u, S.idx_nsel_t + u, Pt[0].errflag, s);
                }
            }
        }
        sel_ptr = sel_base;
        nsel_ptr = S.idx_nsel_t;
    }

    static constexpr unsigned kQsaGqaY = (unsigned)((Spec::kGqaRatio / 4) * Spec::kLocKvHeads);
    if (Pt[0].kv_page_slot != nullptr && Pt[0].kv_pager.ring != nullptr) {
        const int subT_cap = gx::tp2::gxt3_v03::p1_decode_sub_t(
            B, Pt[0].kv_pager.vram_pages, gx::tp2::gxt3::kMaxMissPages,
            gx::tp2::gxt3_v03::p1_strict_subt_enabled());
        for (int s0 = 0; s0 < B; s0 += subT_cap) {
            const int subT = ((B - s0) < subT_cap) ? (B - s0) : subT_cap;
            const int* sel_sl = sel_ptr ? (sel_ptr + (size_t)s0 * 2056u) : nullptr;
            const int* nsel_sl = nsel_ptr ? (nsel_ptr + s0) : nullptr;
            gx::tp2::gxt3_v03::k_kv_pager_probe_batch_v03<<<1, 256, 0, s>>>(
                Pt[0].kv_pager, ppos + s0, subT, sel_sl, nsel_sl, 2056,
                Pt[0].k8, Pt[0].v8, Pt[0].errflag, Pt[0].qsa_layer, /*is_spec=*/1);
            gx::tp2::gxt3::k_kv_pager_wait_install<<<1, 256, 0, s>>>(
                Pt[0].kv_pager, Pt[0].k8, Pt[0].v8, Pt[0].errflag, Pt[0].qsa_layer);
            k_qsa_prep_dyntree_v045<Spec>
                <<<dim3(Spec::kLocQHeads + Spec::kLocKvHeads, (unsigned)subT), Spec::kQsaHeadDim, 0, s>>>(
                    Pt[0], d_meta, S.qg, S.kv, s0);
            k_qsa_attn_gqa8_dyntree_v045<Spec>
                <<<dim3(gx::tp2::kQsaSplits, kQsaGqaY, (unsigned)subT), 256, 0, s>>>(
                    Pt[0], d_meta, S.qg, sel_ptr, nsel_ptr, 2056, S.qsa_part_b, s0);
            gx::tp2::s50_fast::k_qsa_attn_merge_s50<Spec>
                <<<dim3(Spec::kLocQHeads, (unsigned)subT), Spec::kQsaHeadDim, 0, s>>>(
                    S.qsa_part_b, S.qg + (size_t)s0 * (size_t)Spec::kQsaQLoc,
                    S.attn_o + (size_t)s0 * (size_t)Spec::kQsaOutKLoc,
                    attn_o_q8 ? (attn_o_q8 + (size_t)s0 * (size_t)(Spec::kQsaOutKLoc >> 5))
                              : nullptr);
        }
    } else {
        k_qsa_prep_dyntree_v045<Spec>
            <<<dim3(Spec::kLocQHeads + Spec::kLocKvHeads, (unsigned)B), Spec::kQsaHeadDim, 0, s>>>(
                Pt[0], d_meta, S.qg, S.kv, 0);
        k_qsa_attn_gqa8_dyntree_v045<Spec>
            <<<dim3(gx::tp2::kQsaSplits, kQsaGqaY, (unsigned)B), 256, 0, s>>>(
                Pt[0], d_meta, S.qg, sel_ptr, nsel_ptr, 2056, S.qsa_part_b, 0);
        gx::tp2::s50_fast::k_qsa_attn_merge_s50<Spec>
            <<<dim3(Spec::kLocQHeads, (unsigned)B), Spec::kQsaHeadDim, 0, s>>>(
                S.qsa_part_b, S.qg, S.attn_o, attn_o_q8);
    }
    if (out_have_aoq8) *out_have_aoq8 = (attn_o_q8 != nullptr);
    GXH(hipGetLastError());
    return true;
    }  // else (!kNemoChonk95B)
}

template <typename Spec>
static inline bool launch_qsa_dyntree_v045(gx::tp2::Args* Pt, const DynTreeMeta* d_meta, int B,
                                           const gx::tp2::LayerAddr& A, gx::tp2::BatchSpace& S,
                                           int L, hipStream_t s,
#if defined(GX_V045_QSA_LAUNCH_FWD_DECL)
                                           __half* tree_idx_pool,
                                           int* phys_pos_buf,
                                           gxi::BlockQ8_1* attn_o_q8,
                                           const gxi::BlockQ8_1* mq8) {
#else
                                           __half* tree_idx_pool = nullptr,
                                           int* phys_pos_buf = nullptr,
                                           gxi::BlockQ8_1* attn_o_q8 = nullptr,
                                           const gxi::BlockQ8_1* mq8 = nullptr) {
#endif
    return launch_qsa_dyntree_v045_ex<Spec>(
        Pt, d_meta, B, A, S, L, s, tree_idx_pool, phys_pos_buf, attn_o_q8, mq8, nullptr);
}
#endif  // !defined(GX_V045_KERNELS_ONLY)

// ----------------------------------------------------------------------------
// 8. 1-Launch All-`Spec::kGdnLayers` Exact Commit Along `PathDesc32` (`a in 1..32`)
//    0-ULP bit-exact to `k_gdn_commit_tree_b` & sequential `T=1`.
// ----------------------------------------------------------------------------
template <typename Spec, int NW = 4>
__global__ void __launch_bounds__(NW * 32, NW == 4 ? 4 : 2)
k_gdn_commit_tree_v045(const gx::tp2::LayerAddr* __restrict__ lay_dev,
                       const PathDesc32* __restrict__ path, int maxt,
                       const float* __restrict__ snap_conv, float* __restrict__ conv_base,
                       const float* __restrict__ snap_ssm, float* __restrict__ ssm_base,
                       const float* __restrict__ qkv_t, const float* __restrict__ mixed0) {
    GX_KACQ();
    static constexpr int HD = Spec::kGdnHeadDim;
    static constexpr int RN = HD / NW;
    static constexpr int kKOff = Spec::kLocQkHeads * HD;
    static constexpr int kVOff = 2 * Spec::kLocQkHeads * HD;
    static constexpr int kGdnPerBlock = Spec::kQsaInterval - 1;
    static_assert(HD == 128 && (HD % NW) == 0, "k_gdn_commit_tree_v045 expects HD=128 divisible by NW");
    static_assert(Spec::kGdnStateSplits == HD / 32, "k_gdn_commit_tree_v045 expects 32 cols/split");

    const int a = path->a;
    if (a <= 0) return;

    const int lv = (int)blockIdx.x;
    const int split = (int)blockIdx.y;
    const int g = (int)blockIdx.z;
    const int L = g + (g / kGdnPerBlock);
    const int lqh = lv % Spec::kLocQkHeads;

    const int tid = (int)threadIdx.x;
    const int wp = tid >> 5;
    const int lane = tid & 31;
    const int col = split * 32 + lane;
    const int r0 = wp * RN;

    const gx::tp2::LayerAddr& LA = lay_dev[L];
    const float* cw = (const float*)LA.conv;
    const float* c_src = snap_conv + (size_t)L * (size_t)Spec::kGdnQkvLoc * 4u;
    float* c_dst = conv_base + (size_t)L * (size_t)Spec::kGdnQkvLoc * 4u;
    const float* qkv_L = qkv_t + (size_t)L * (size_t)maxt * (size_t)Spec::kGdnQkvLoc;
    const float* mix_L = mixed0 + (size_t)L * (size_t)maxt * (size_t)Spec::kEmbd;

    const size_t s_off =
        ((size_t)L * (size_t)Spec::kLocVHeads + (size_t)lv) * (size_t)HD * (size_t)HD;
    float* S = ssm_base + s_off;
    const float* S0 = (snap_ssm != nullptr) ? (snap_ssm + s_off) : S;

    float sr[RN];
#pragma unroll
    for (int r = 0; r < RN; ++r) sr[r] = S0[(size_t)(r0 + r) * (size_t)HD + col];

    const int k_ch = kKOff + lqh * HD + tid;
    float hk0 = c_src[(size_t)k_ch * 4u + 0u];
    float hk1 = c_src[(size_t)k_ch * 4u + 1u];
    float hk2 = c_src[(size_t)k_ch * 4u + 2u];
    const float hk3 = c_src[(size_t)k_ch * 4u + 3u];
    const float wk0 = cw[(size_t)k_ch * 4u + 0u];
    const float wk1 = cw[(size_t)k_ch * 4u + 1u];
    const float wk2 = cw[(size_t)k_ch * 4u + 2u];
    const float wk3 = cw[(size_t)k_ch * 4u + 3u];

    const int v_ch = kVOff + lv * HD + col;
    float hv0 = 0.0f, hv1 = 0.0f, hv2 = 0.0f, hv3 = 0.0f;
    float wv0 = 0.0f, wv1 = 0.0f, wv2 = 0.0f, wv3 = 0.0f;
    if (wp == 0) {
        hv0 = c_src[(size_t)v_ch * 4u + 0u];
        hv1 = c_src[(size_t)v_ch * 4u + 1u];
        hv2 = c_src[(size_t)v_ch * 4u + 2u];
        hv3 = c_src[(size_t)v_ch * 4u + 3u];
        wv0 = cw[(size_t)v_ch * 4u + 0u];
        wv1 = cw[(size_t)v_ch * 4u + 1u];
        wv2 = cw[(size_t)v_ch * 4u + 2u];
        wv3 = cw[(size_t)v_ch * 4u + 3u];
    }

    __shared__ float sk[HD];
    __shared__ float sv[32];
    __shared__ float sb2[2];
    __shared__ float smred[HD];
    __shared__ float sh_chain[32];

    const uint16_t* arow = (const uint16_t*)LA.alpha + (size_t)lv * (size_t)Spec::kEmbd;
    const uint16_t* brow = (const uint16_t*)LA.beta + (size_t)lv * (size_t)Spec::kEmbd;
    const float* av = (const float*)LA.ssm_a;
    const float* dv = (const float*)LA.dt;

    for (int step = 0; step < a; ++step) {
        const int src_t = (int)path->idx[step];
        const float* qkvt = qkv_L + (size_t)src_t * (size_t)Spec::kGdnQkvLoc;
        const float* mixt = mix_L + (size_t)src_t * (size_t)Spec::kEmbd;

        const float xk = qkvt[k_ch];
        const float sk_raw = gx::tp2::silu_f(gdn_conv4_dot(wk0, wk1, wk2, wk3, hk0, hk1, hk2, xk));
        hk0 = hk1;
        hk1 = hk2;
        hk2 = xk;
        sk[tid] = sk_raw;

        if (wp == 0) {
            const float xv = qkvt[v_ch];
            sv[lane] = gx::tp2::silu_f(gdn_conv4_dot(wv0, wv1, wv2, wv3, hv0, hv1, hv2, xv));
            hv0 = hv1;
            hv1 = hv2;
            hv2 = xv;
        }

        const float sk2 = gx::tp2::w4a_prod::block_red_128(sk_raw * sk_raw, smred);
        if (tid == 0) sb2[0] = rsqrtf(sk2 + gx::tp2::kRmsEps);
        __syncthreads();
        sk[tid] *= sb2[0];

        float sa = 0.0f, sb = 0.0f;
        for (int it = 0; it < Spec::kGdnAbIters4; ++it) {
            const int i = it * (4 * HD) + tid;
            sa = fmaf(gx::tp2::bf2f(arow[i + 0 * HD]), mixt[i + 0 * HD], sa);
            sb = fmaf(gx::tp2::bf2f(brow[i + 0 * HD]), mixt[i + 0 * HD], sb);
            sa = fmaf(gx::tp2::bf2f(arow[i + 1 * HD]), mixt[i + 1 * HD], sa);
            sb = fmaf(gx::tp2::bf2f(brow[i + 1 * HD]), mixt[i + 1 * HD], sb);
            sa = fmaf(gx::tp2::bf2f(arow[i + 2 * HD]), mixt[i + 2 * HD], sa);
            sb = fmaf(gx::tp2::bf2f(brow[i + 2 * HD]), mixt[i + 2 * HD], sb);
            sa = fmaf(gx::tp2::bf2f(arow[i + 3 * HD]), mixt[i + 3 * HD], sa);
            sb = fmaf(gx::tp2::bf2f(brow[i + 3 * HD]), mixt[i + 3 * HD], sb);
        }
        sa = gx::tp2::w4a_prod::block_red_128(sa, smred);
        __syncthreads();
        sb = gx::tp2::w4a_prod::block_red_128(sb, smred);
        __syncthreads();
        if (tid == 0) {
            const float v = sa + dv[lv];
            const float sp = (v > 20.0f) ? v : __logf(1.0f + __expf(v));
            const float bv = gx::tp2::sigm_f(sb);
            const float lv_g = sp * av[lv];
            sb2[0] = bv;
            sb2[1] = __expf(lv_g);
        }
        __syncthreads();
        const float beta = sb2[0];
        const float g_dec = sb2[1];

#pragma unroll
        for (int w = 0; w < NW; ++w) {
            if (wp == w) {
                float acc = (w == 0) ? 0.0f : sh_chain[lane];
#pragma unroll
                for (int r = 0; r < RN; ++r) acc = fmaf(sr[r], sk[r0 + r], acc);
                sh_chain[lane] = acc;
            }
            __syncthreads();
        }
        const float kv = sh_chain[lane];
        const float delta = (sv[lane] - g_dec * kv) * beta;

#pragma unroll
        for (int r = 0; r < RN; ++r) sr[r] = fmaf(g_dec, sr[r], sk[r0 + r] * delta);
        __syncthreads();
    }

#pragma unroll
    for (int r = 0; r < RN; ++r) S[(size_t)(r0 + r) * (size_t)HD + col] = sr[r];

    if (wp == 0) {
        c_dst[(size_t)v_ch * 4u + 0u] = hv0;
        c_dst[(size_t)v_ch * 4u + 1u] = hv1;
        c_dst[(size_t)v_ch * 4u + 2u] = hv2;
        c_dst[(size_t)v_ch * 4u + 3u] = hv3;
    }

    if (split == 0 && lv < Spec::kLocQkHeads) {
        c_dst[(size_t)k_ch * 4u + 0u] = hk0;
        c_dst[(size_t)k_ch * 4u + 1u] = hk1;
        c_dst[(size_t)k_ch * 4u + 2u] = hk2;
        c_dst[(size_t)k_ch * 4u + 3u] = hk3;

        const int q_ch = lv * HD + tid;
        float hq0 = c_src[(size_t)q_ch * 4u + 0u];
        float hq1 = c_src[(size_t)q_ch * 4u + 1u];
        float hq2 = c_src[(size_t)q_ch * 4u + 2u];
        const float hq3 = c_src[(size_t)q_ch * 4u + 3u];
        for (int step = 0; step < a; ++step) {
            const int src_t = (int)path->idx[step];
            const float xq = qkv_L[(size_t)src_t * (size_t)Spec::kGdnQkvLoc + q_ch];
            hq0 = hq1;
            hq1 = hq2;
            hq2 = xq;
        }
        c_dst[(size_t)q_ch * 4u + 0u] = hq0;
        c_dst[(size_t)q_ch * 4u + 1u] = hq1;
        c_dst[(size_t)q_ch * 4u + 2u] = hq2;
        c_dst[(size_t)q_ch * 4u + 3u] = hq3;
    }
}

// ----------------------------------------------------------------------------
// 9. 1-Launch Exact PLE Ring Push Along `PathDesc32` (`a in 1..32`)
//    Handles BOTH `a < kPleHist` AND `a >= kPleHist` (`a` up to `32`) with zero
//    negative indexing!
// ----------------------------------------------------------------------------
template <typename Spec>
__global__ void k_ple_ring_push_tree_v045(const float* __restrict__ snap_ple,
                                          float* __restrict__ ple_hist,
                                          const float* __restrict__ xn_t,
                                          const PathDesc32* __restrict__ path) {
    GX_KACQ();
    static constexpr int kH = gx::tp2::kPleHist;
    static_assert(kH >= 1, "k_ple_ring_push_tree_v045 requires kPleHist >= 1");
    const int a = path->a;
    if (a <= 0) return;

    const int keep = kH - a;  // in [1..kH-1] when a < kH; <= 0 when a >= kH
    for (int c = (int)(threadIdx.x + blockIdx.x * blockDim.x); c < Spec::kD;
         c += (int)(blockDim.x * gridDim.x)) {
        const float* hs = snap_ple + (size_t)c * (size_t)kH;
        float* hd = ple_hist + (size_t)c * (size_t)kH;
#pragma unroll
        for (int r = 0; r < kH; ++r) {
            if (r < keep) {
                hd[r] = hs[r + a];
            } else {
                const int step = r - keep;  // strictly in [0 .. a - 1]
                hd[r] = xn_t[(size_t)path->idx[step] * (size_t)Spec::kD + c];
            }
        }
    }
}

// ----------------------------------------------------------------------------
// 10. 1-Launch All-`Spec::kQsaLayers` Block-4 Indexer Commit (`PathDesc32`, `a in 1..32`)
//     Uses `dyntree_idx_grp_pos` (`v0.3.5` M-RoPE seam).
// ----------------------------------------------------------------------------
template <typename Spec>
__global__ void k_idx_k_append_commit_tree_v045(const gx::tp2::LayerAddr* __restrict__ lay_dev,
                                                const PathDesc32* __restrict__ path,
                                                int maxt, int idx_blocks,
                                                const float* __restrict__ idx_ktmp_t,
                                                __half* __restrict__ idx_pool,
                                                const float* __restrict__ snap_tail,
                                                const float* __restrict__ snap_dead,
                                                float* __restrict__ idx_tail,
                                                float* __restrict__ idx_dead,
                                                const int* __restrict__ pos_arr) {
    GX_KACQ();
    static constexpr int kDim = Spec::kIdxDim;
    static_assert(kDim == 128, "k_idx_k_append_commit_tree_v045 expects kIdxDim == 128");
    const int a = path->a;
    if (a <= 0) return;

    const int isl = (int)blockIdx.x;
    const int L = isl * Spec::kQsaInterval + (Spec::kQsaInterval - 1);
    const gx::tp2::LayerAddr& LA = lay_dev[L];
    if (!LA.idx_on) return;

    const int tid = (int)threadIdx.x;
    const int pos0 = pos_arr[0];
    const float* gamma = (const float*)LA.idx_kn;
    __half* pool_L = idx_pool + (size_t)isl * (size_t)(idx_blocks + 1) * (size_t)kDim;
    const float* st = snap_tail + (size_t)isl * 3u * (size_t)kDim;
    float* dt = idx_tail + (size_t)isl * 3u * (size_t)kDim;
    const float* sd = snap_dead + (size_t)isl * (size_t)kDim;
    float* dd = idx_dead + (size_t)isl * (size_t)kDim;

    float tl0 = st[0 * kDim + tid];
    float tl1 = st[1 * kDim + tid];
    float tl2 = st[2 * kDim + tid];
    float dcur = sd[tid];
    __shared__ float sm[kDim];

    for (int step = 0; step < a; ++step) {
        const int pos = pos0 + step;
        const int src_t = (int)path->idx[step];
        const float* kraw = idx_ktmp_t + ((size_t)isl * (size_t)maxt + (size_t)src_t) * (size_t)kDim;
        const float v = __half2float(__float2half_rn(kraw[tid]));
        const int pb = pos & 3;
        if (pos > 0 && pb < 3) {
            if (pb == 0) tl0 = v;
            else if (pb == 1) tl1 = v;
            else tl2 = v;
            continue;
        }
        const float s = (pos == 0) ? (4.0f * v) : (((tl0 + tl1) + tl2) + v);
        const float mean = s * 0.25f;
        sm[tid] = mean * mean;
        __syncthreads();
        for (int q = 64; q > 0; q >>= 1) {
            if (tid < q) sm[tid] += sm[tid + q];
            __syncthreads();
        }
        const float r = rsqrtf(sm[0] * (1.0f / 128.0f) + gx::tp2::kRmsEps);
        sm[tid] = r * mean * gamma[tid];
        __syncthreads();
        if (tid < (gx::tp2::kNrot >> 1)) {
            const int i = tid, j = tid + (gx::tp2::kNrot >> 1);
            const int rp = dyntree_idx_grp_pos(pos, i);
            const float th =
                (float)rp * __powf(gx::tp2::kRopeBase, -2.0f * (float)i / (float)gx::tp2::kNrot);
            const float cs = __cosf(th), sn = __sinf(th);
            const float a0 = sm[i], b0 = sm[j];
            sm[i] = a0 * cs - b0 * sn;
            sm[j] = a0 * sn + b0 * cs;
        }
        __syncthreads();
        const int b = pos >> 2;
        pool_L[(size_t)b * (size_t)kDim + tid] = __float2half(sm[tid]);
        if (pos == 0) dcur = sm[tid];
        __syncthreads();
    }

    dt[0 * kDim + tid] = tl0;
    dt[1 * kDim + tid] = tl1;
    dt[2 * kDim + tid] = tl2;
    dd[tid] = dcur;
}

// ----------------------------------------------------------------------------
// 11. 1-Launch All-`Spec::kQsaLayers` Hazard-Free Ascending KV Compaction
//     Compacts `pos0 + path->idx[m] -> pos0 + m` for `m = 0 .. a-1` whenever
//     `path->idx[m] != m` (hazard-free because topological `par[u] < u` implies
//     `path->idx[m] >= m` and `path->idx[m'] > m` for all `m' > m`), with
//     `__syncthreads()` between steps.
//     Supports ALL 4 KV modes:
//       1) FP16 (`kv_i8 == 0`)
//       2) INT8 unpaged resident + host overflow (`kv_i8 == 1 && kv_page_slot_base == nullptr`)
//       3) NVFP4 unpaged resident + host overflow (`kv_i8 == 2 && kv_page_slot_base == nullptr`)
//       4) NV-KV+ paged INT8 / NVFP4 (`kv_i8 != 0 && kv_page_slot_base != nullptr`,
//          codes via `kv_page_slot_L[slot >> 3] * 8 + (slot & 7)`, scales linear `[kv_max]`)
// ----------------------------------------------------------------------------
template <typename Spec>
__global__ void k_kv_compact_tree_v045(int kv_i8, int rank, int kv_res, int kv_max,
                                       __half* __restrict__ kc_base, __half* __restrict__ vc_base,
                                       int8_t* __restrict__ k8_base, int8_t* __restrict__ v8_base,
                                       __half* __restrict__ ks_base, __half* __restrict__ vs_base,
                                       int8_t* __restrict__ k8h_base, int8_t* __restrict__ v8h_base,
                                       __half* __restrict__ ksh_base, __half* __restrict__ vsh_base,
                                       const int32_t* __restrict__ kv_page_slot_base,
                                       int vram_pages, int max_pages,
                                       const int* __restrict__ pos_arr,
                                       const PathDesc32* __restrict__ path) {
    GX_KACQ();
    static constexpr int HD = Spec::kQsaHeadDim;
    static constexpr int KVH = Spec::kLocKvHeads;
    static constexpr bool kAllowNv4 = Spec::kAllowNvfp4Kv;
    static constexpr size_t kKvSlotElemsSpec =
        (size_t)Spec::kQsaKvHeads * (size_t)gx::tp2::kMaxPos * (size_t)HD;

    const int a = path->a;
    if (a <= 0) return;

    const int isl = (int)blockIdx.x;
    const int tid = (int)threadIdx.x;
    if (tid >= HD) return;
    const int pos0 = pos_arr[0];

    if (kv_i8 != 0) {
        const size_t kcs = (kAllowNv4 && kv_i8 == 2) ? (size_t)(HD >> 1) : (size_t)HD;
        const size_t ksh = (kAllowNv4 && kv_i8 == 2) ? (size_t)10 : (size_t)4;

        if (kv_page_slot_base != nullptr) {
            const int32_t* pslot_L = kv_page_slot_base + (size_t)isl * (size_t)max_pages;
            const size_t pl = (size_t)isl * (size_t)vram_pages * 8u * (size_t)KVH;
            const size_t sl = (size_t)isl * (size_t)kv_max * (size_t)KVH;

            for (int m = 0; m < a; ++m) {
                const int src_off = (int)path->idx[m];
                if (src_off != m) {
                    const int src_slot = pos0 + src_off;
                    const int dst_slot = pos0 + m;
                    const int s_pg = pslot_L[src_slot >> 3];
                    const int d_pg = pslot_L[dst_slot >> 3];
                    const size_t s_phys =
                        (size_t)((s_pg >= 0) ? s_pg : 0) * 8u + (size_t)(src_slot & 7);
                    const size_t d_phys =
                        (size_t)((d_pg >= 0) ? d_pg : 0) * 8u + (size_t)(dst_slot & 7);
#pragma unroll
                    for (int kvh = 0; kvh < KVH; ++kvh) {
                        if ((size_t)tid < kcs) {
                            const size_t sc_idx = (pl + s_phys * (size_t)KVH + (size_t)kvh) * kcs + (size_t)tid;
                            const size_t dc_idx = (pl + d_phys * (size_t)KVH + (size_t)kvh) * kcs + (size_t)tid;
                            k8_base[dc_idx] = k8_base[sc_idx];
                            v8_base[dc_idx] = v8_base[sc_idx];
                        }
                        if ((size_t)tid < ksh) {
                            const size_t ss_idx = (sl + (size_t)src_slot * (size_t)KVH + (size_t)kvh) * ksh + (size_t)tid;
                            const size_t ds_idx = (sl + (size_t)dst_slot * (size_t)KVH + (size_t)kvh) * ksh + (size_t)tid;
                            ks_base[ds_idx] = ks_base[ss_idx];
                            vs_base[ds_idx] = vs_base[ss_idx];
                        }
                    }
                    __syncthreads();
                }
            }
            return;
        }

        const size_t sl = (size_t)isl * (size_t)kv_res * (size_t)KVH;
        const size_t hl = (size_t)isl * (size_t)(kv_max - kv_res) * (size_t)KVH;
        for (int m = 0; m < a; ++m) {
            const int src_off = (int)path->idx[m];
            if (src_off != m) {
                const int src_slot = pos0 + src_off;
                const int dst_slot = pos0 + m;
                const bool sv = (src_slot < kv_res);
                const bool dv = (dst_slot < kv_res);
#pragma unroll
                for (int kvh = 0; kvh < KVH; ++kvh) {
                    const size_t sidx = sv ? (sl + (size_t)src_slot * (size_t)KVH + (size_t)kvh)
                                           : (hl + (size_t)(src_slot - kv_res) * (size_t)KVH + (size_t)kvh);
                    const size_t didx = dv ? (sl + (size_t)dst_slot * (size_t)KVH + (size_t)kvh)
                                           : (hl + (size_t)(dst_slot - kv_res) * (size_t)KVH + (size_t)kvh);
                    if ((size_t)tid < kcs) {
                        const int8_t* ks_p = sv ? (k8_base + sidx * kcs) : (k8h_base + sidx * kcs);
                        int8_t* kd_p = dv ? (k8_base + didx * kcs) : (k8h_base + didx * kcs);
                        const int8_t* vs_p = sv ? (v8_base + sidx * kcs) : (v8h_base + sidx * kcs);
                        int8_t* vd_p = dv ? (v8_base + didx * kcs) : (v8h_base + didx * kcs);
                        kd_p[tid] = ks_p[tid];
                        vd_p[tid] = vs_p[tid];
                    }
                    if ((size_t)tid < ksh) {
                        const __half* kss = sv ? (ks_base + sidx * ksh) : (ksh_base + sidx * ksh);
                        __half* ksd = dv ? (ks_base + didx * ksh) : (ksh_base + didx * ksh);
                        const __half* vss = sv ? (vs_base + sidx * ksh) : (vsh_base + sidx * ksh);
                        __half* vsd = dv ? (vs_base + didx * ksh) : (vsh_base + didx * ksh);
                        ksd[tid] = kss[tid];
                        vsd[tid] = vss[tid];
                    }
                }
                __syncthreads();
            }
        }
        return;
    }

    __half* kc_L = kc_base + (size_t)isl * kKvSlotElemsSpec;
    __half* vc_L = vc_base + (size_t)isl * kKvSlotElemsSpec;
    for (int m = 0; m < a; ++m) {
        const int src_off = (int)path->idx[m];
        if (src_off != m) {
            const int src_slot = pos0 + src_off;
            const int dst_slot = pos0 + m;
#pragma unroll
            for (int kvh = 0; kvh < KVH; ++kvh) {
                const int gkv = (KVH == 1) ? rank : kvh;
                const size_t s_off =
                    ((size_t)gkv * (size_t)gx::tp2::kMaxPos + (size_t)src_slot) * (size_t)HD + (size_t)tid;
                const size_t d_off =
                    ((size_t)gkv * (size_t)gx::tp2::kMaxPos + (size_t)dst_slot) * (size_t)HD + (size_t)tid;
                kc_L[d_off] = kc_L[s_off];
                vc_L[d_off] = vc_L[s_off];
            }
            __syncthreads();
        }
    }
}
#endif  // !GX_ACTIVE_IS_GLIMMER15 && !GX_ACTIVE_IS_HY41

// ----------------------------------------------------------------------------
// 12. 1-Launch Coalesced Gather of `a` Accepted Target Hidden Taps
//     `d_tap_bt[path->idx[m] * fk + i] -> d_tap_accepted[m * fk + i]` (`m in 0..a-1`)
//     so `DFlash-2`'s 2,048-token KV ring ingests ONLY the committed path.
//     Supports both eager (`grid.y = a`) and static HIP graph (`grid.y = B`) launches.
// ----------------------------------------------------------------------------
__global__ void __launch_bounds__(256, 4)
k_df2_tap_compact_tree_v045(const float* __restrict__ d_tap_bt,
                            float* __restrict__ d_tap_accepted,
                            const PathDesc32* __restrict__ path,
                            int fk) {
    GX_KACQ();
    const int a = path->a;
    if (a <= 0 || fk <= 0) return;
    if ((fk & 3) == 0) {
        const int fk4 = fk >> 2;
        const int i = (int)blockIdx.x * 256 + (int)threadIdx.x;
        if (i >= fk4) return;
        for (int m = (int)blockIdx.y; m < a; m += (int)gridDim.y) {
            const int src_u = (int)path->idx[m];
            const float4* src4 = (const float4*)(d_tap_bt + (size_t)src_u * (size_t)fk);
            float4* dst4 = (float4*)(d_tap_accepted + (size_t)m * (size_t)fk);
            dst4[i] = src4[i];
        }
        return;
    }
    const int i = (int)blockIdx.x * 256 + (int)threadIdx.x;
    if (i >= fk) return;
    for (int m = (int)blockIdx.y; m < a; m += (int)gridDim.y) {
        const int src_u = (int)path->idx[m];
        d_tap_accepted[(size_t)m * (size_t)fk + (size_t)i] =
            d_tap_bt[(size_t)src_u * (size_t)fk + (size_t)i];
    }
}

#if !defined(GX_V045_KERNELS_ONLY)
template <typename Spec>
static inline bool launch_commit_dyntree_v045(const gx::tp2::BatchSnap& snap,
                                              const gx::tp2::Args& P0,
                                              const PathDesc32* d_path,
                                              const gx::tp2::LayerAddr* lay_dev,
                                              float* conv_base, float* ssm_base,
                                              __half* kc_base, __half* vc_base,
                                              const gx::tp2::BatchSpace& S,
                                              const int* pos_arr, hipStream_t s) {
    if constexpr (Spec::kFamily == gx::ModelFamily::kNemoChonk95B ||
                  Spec::kFamily == gx::ModelFamily::kDeepSeekV41Flash) {
        (void)snap; (void)P0; (void)d_path; (void)lay_dev; (void)conv_base;
        (void)ssm_base; (void)kc_base; (void)vc_base; (void)S; (void)pos_arr; (void)s;
        return false;
    } else {
    if (!d_path || !pos_arr) return false;
#if GX_ACTIVE_IS_GLIMMER15
    (void)snap; (void)lay_dev; (void)conv_base; (void)ssm_base;
    (void)kc_base; (void)vc_base; (void)S;
    auto& RT = gx::glimmer15::g15_card_rt(P0.rank);
    if (!RT.initialized) return false;
    gx::glimmer15::SlotKvDesc sdesc{0, 0, RT.max_pages, RT.page_table_dev};
    gx::glimmer15::k_glimmer15_kv_compact_path32<<<dim3((unsigned)Spec::kLayers, (unsigned)Spec::kLocKvHeads), 256, 0, s>>>(
        RT.kv, sdesc, 0, 0, d_path, pos_arr);
    GXH(hipGetLastError());
    if (gx::tp2::dc_box::enabled() && RT.dcbox.enabled && RT.dcbox.boxes != nullptr) {
        gx::glimmer15::launch_glimmer15_dcbox_rebuild_path32<Spec>(
            RT.kv, sdesc, RT.dcbox, d_path, pos_arr, s);
        GXH(hipGetLastError());
    }
    return true;
#elif GX_ACTIVE_IS_HY41
    (void)snap; (void)P0; (void)lay_dev; (void)conv_base; (void)ssm_base;
    (void)kc_base; (void)vc_base; (void)S; (void)s;
    return true;
#else
    if (P0.gdn_i8) return false;
    if (!snap.conv || snap.conv == conv_base) return false;
    if (!snap.ple || snap.ple == P0.ple_hist) return false;
    if (snap.ssm && snap.ssm == ssm_base) return false;

    const dim3 g_grid((unsigned)Spec::kLocVHeads, (unsigned)Spec::kGdnStateSplits,
                      (unsigned)Spec::kGdnLayers);
    k_gdn_commit_tree_v045<Spec, 4><<<g_grid, 128, 0, s>>>(
        lay_dev, d_path, S.maxt, snap.conv, conv_base, snap.ssm, ssm_base, S.qkv_t, S.mixed0);
    GXH(hipGetLastError());

    k_ple_ring_push_tree_v045<Spec><<<gx::tp2::grd(Spec::kD, 256), 256, 0, s>>>(
        snap.ple, P0.ple_hist, S.xn_t, d_path);
    GXH(hipGetLastError());

    if (P0.idx_pool != nullptr && S.aux_init && S.idx_ktmp_t != nullptr &&
        snap.idx_tail != nullptr && snap.idx_dead != nullptr) {
        k_idx_k_append_commit_tree_v045<Spec><<<Spec::kQsaLayers, Spec::kIdxDim, 0, s>>>(
            lay_dev, d_path, S.maxt, P0.idx_blocks, S.idx_ktmp_t, (__half*)S.aux_ip,
            snap.idx_tail, snap.idx_dead, S.aux_it, S.aux_id, pos_arr);
        GXH(hipGetLastError());
    }

    const bool has_pager =
        (P0.kv_i8 != 0) && (P0.kv_pager.ring != nullptr) && (P0.pslot_pool != nullptr);
    int8_t* k8_b = has_pager ? P0.k8_pool : S.aux_k8;
    int8_t* v8_b = has_pager ? P0.v8_pool : S.aux_v8;
    // MUST NOT gate on !P0.kv_pager_unspilled: dyntree_rb_capture() captures this graph once at
    // pos==0 (before NV-KV+ spills), while k8h_base is nullptr under NV-KV+; pslot_pool is
    // identity-mapped before spill and paged after spill.
    const int32_t* pslot_b = has_pager ? P0.pslot_pool : nullptr;
    const int vram_pgs = has_pager ? P0.kv_pager.vram_pages : 0;
    const int max_pgs = has_pager ? P0.kv_pager.max_pages : 0;
    k_kv_compact_tree_v045<Spec><<<Spec::kQsaLayers, Spec::kQsaHeadDim, 0, s>>>(
        P0.kv_i8, P0.rank, P0.kv_res, P0.kv_max, kc_base, vc_base, k8_b, v8_b, S.aux_ks, S.aux_vs,
        S.aux_k8h, S.aux_v8h, S.aux_ksh, S.aux_vsh, pslot_b, vram_pgs, max_pgs, pos_arr, d_path);
    GXH(hipGetLastError());
    return true;
#endif  // !GX_ACTIVE_IS_GLIMMER15 && !GX_ACTIVE_IS_HY41
    }  // else (!kNemoChonk95B)
}

static inline bool launch_df2_tap_compact_v045(const float* d_tap_bt, float* d_tap_accepted,
                                               const PathDesc32* d_path, int max_a, int fk,
                                               hipStream_t s) {
    if (!d_tap_bt || !d_tap_accepted || d_tap_bt == d_tap_accepted || !d_path || max_a < 1 ||
        fk <= 0)
        return false;
    const int n_elem = ((fk & 3) == 0) ? (fk >> 2) : fk;
    k_df2_tap_compact_tree_v045<<<dim3((unsigned)gx::tp2::grd(n_elem, 256), (unsigned)max_a),
                                  256, 0, s>>>(d_tap_bt, d_tap_accepted, d_path, fk);
    GXH(hipGetLastError());
    return true;
}
#endif  // !defined(GX_V045_KERNELS_ONLY)

#endif  // defined(__HIPCC__)

}  // namespace v045
}  // namespace gx
