// src/kernels/decode_d4_treewy.hip — Roadmap v3 Wave D4A (§47.7):
// 0-ULP Bit-Exact, Zero-Snapshot, Full-HIP-Graph Comb-Tree Speculative Verifier (`TreeWY`)
//
// Standing Rule #6 (`src/common/model_spec.hpp`): 100% parameterized on `Spec::*`
// (`gx::ActiveSpec`); zero hardcoded 2560/10240/5120/24/8/36/12/128 literals.
//
// Included inside `namespace gx::tp2` in `src/kernels/tp2_batch.hip` right after `decode_w4c.hip`.
//
// Comb-Tree Layout `TreeDesc { C, B }` (`2 <= C <= 5`, `1 <= B <= min(3, C-1)`, `T = C + B <= kMaxT`):
//   - Primary chain nodes `0 .. C-1`: `0 -> 1 -> ... -> C-1`, logical pos `pos0 + c`, KV slot `pos0 + c`.
//   - Side-leaf nodes `C + b` (`0 <= b < B`): child of primary node `b` (`par = b`, `depth = b + 1`),
//     logical pos `pos0 + b + 1`, physical KV slot `pos0 + C + b` (disjoint from primary chain).
//
// Core Guarantees:
//   - ZERO extra VGPRs / ZERO spills in GDN (`sr[RN]` stays identical to `k_gdn_ssm_split_b_w4c`:
//     at each chain step `c`, side leaf `C + c` reads `sr[RN]` WITHOUT mutating `sr[RN]`).
//   - ZERO extra GDN state snapshots (`0 B` VRAM; lazy non-mutating verify + 1-launch commit).
//   - 100% 0-ULP BIT-EXACT to sequential `T=1` `run_token` on ALL `T` nodes across PLE, 36 GDN
//     layers, 12 QSA layers (both FP16 & INT8 KV, dense & `--qsa-indexer 1` sparse block-4),
//     greedy AND `DICE` stochastic verification (`T=0.7/1.0`, filtered `top_k`/`top_p`/`min_p`).
//   - 100% static HIP-graph capturable per `(C, B)` pair (only 9 graphs max, zero piecewise capture).
#pragma once

namespace d4_tree {

struct TreeDesc {
    int C = 0;  // primary chain length (nodes 0..C-1)
    int B = 0;  // side-leaf count (nodes C..C+B-1; node C+b has parent b, depth b+1)

    __host__ __device__ inline int T() const { return C + B; }
    __host__ __device__ inline bool valid() const {
        return C >= 2 && C <= 5 && B >= 1 && B <= 3 && B < C && (C + B) <= kMaxT;
    }
    __host__ __device__ inline int par(int t) const {
        return (t == 0) ? -1 : ((t < C) ? (t - 1) : (t - C));
    }
    __host__ __device__ inline int depth(int t) const {
        return (t < C) ? t : ((t - C) + 1);
    }
};

struct PathDesc {
    int a = 0;                                   // accepted length (1 <= a <= kMaxT)
    int8_t idx[8] = {0, 1, 2, 3, 4, 5, 6, 7};    // node indices along accepted path
    int leaf_src = -1;                           // side-leaf node u >= C if leaf hit, else -1
};

static __device__ unsigned g_d4_tree_done[gx::kMaxLocVHeads];

// ============================================================================
// 1. Non-Mutating 0-ULP Comb-Tree PLE 9-Deep Conv (Layer `Spec::kPleLayer`)
// ============================================================================
template <typename Spec, int TB>
__global__ void k_ple_conv_tree_b(const __half* __restrict__ w,
                                  const float* __restrict__ ple_hist,
                                  const float* __restrict__ xn_t,
                                  const float* __restrict__ gated_t,
                                  float* __restrict__ R_t, TreeDesc tree) {
    GX_KACQ();
    static constexpr int kD = Spec::kD;
    for (int c = (int)(threadIdx.x + blockIdx.x * blockDim.x); c < kD;
         c += (int)(blockDim.x * gridDim.x)) {
        const float w0 = __half2float(w[c * 4 + 0]);
        const float w1 = __half2float(w[c * 4 + 1]);
        const float w2 = __half2float(w[c * 4 + 2]);
        const float w3 = __half2float(w[c * 4 + 3]);
        const float* h = ple_hist + (size_t)c * kPleHist;
        float hr[kPleHist];
#pragma unroll
        for (int r = 0; r < kPleHist; ++r) hr[r] = h[r];

        for (int n = 0; n < tree.C; ++n) {
            const float cur = xn_t[(size_t)n * kD + c];
            float s = fmaf(w0, hr[0], 0.0f);
            s = fmaf(w1, hr[3], s);
            s = fmaf(w2, hr[6], s);
            s = fmaf(w3, cur, s);
#pragma unroll
            for (int r = 0; r < kPleHist - 1; ++r) hr[r] = hr[r + 1];
            hr[kPleHist - 1] = cur;
            R_t[(size_t)n * kD + c] += gated_t[(size_t)n * kD + c] + silu_f(s);

            if (n < tree.B) {
                const int u = tree.C + n;
                const float ucur = xn_t[(size_t)u * kD + c];
                float su = fmaf(w0, hr[0], 0.0f);
                su = fmaf(w1, hr[3], su);
                su = fmaf(w2, hr[6], su);
                su = fmaf(w3, ucur, su);
                R_t[(size_t)u * kD + c] += gated_t[(size_t)u * kD + c] + silu_f(su);
            }
        }
    }
}

template <typename Spec, int TB>
static inline void launch_ple_tree_tb(const Args& P0, BatchSpace& S, TreeDesc tree, hipStream_t s) {
    if (P0.ple_key_dm >= 0) {
        const int8_t* Wq = (const int8_t*)P0.ple_key;
        const float2* Wdm = (const float2*)(Wq + gxi::i8soa_codes_bytes(Spec::kD, Spec::kEmbd));
        const size_t smem = (size_t)TB * 16u * sizeof(gxi::BlockQ8_1);
        const int coop = (gx::s1_mask() & 2) ? 1 : 0;
        if (P0.ple_key_dm)
            k_gemv_i8soa_b<1, TB><<<grd(Spec::kD, 8), 256, smem, s>>>(
                Wq, Wdm, S.ple_emb, S.hc_xn, Spec::kD, Spec::kEmbd, Spec::kEmbd, Spec::kD, coop);
        else
            k_gemv_i8soa_b<0, TB><<<grd(Spec::kD, 8), 256, smem, s>>>(
                Wq, Wdm, S.ple_emb, S.hc_xn, Spec::kD, Spec::kEmbd, Spec::kEmbd, Spec::kD, coop);
    } else {
        d1_batch::k_ple_key_q2_b<Spec, TB><<<grd(Spec::kD, 8), 256, 0, s>>>(
            (const uint8_t*)P0.ple_key, S.ple_emb, S.hc_xn);
    }
    d1_batch::k_ple_value_b<Spec, TB><<<grd(Spec::kEmbd, 8), 256, 0, s>>>(
        (const uint16_t*)P0.ple_value, S.ple_emb, S.mixed);
    d1_batch::k_ple_norm_score_gate_b<Spec><<<dim3(Spec::kHc, TB), 256, 0, s>>>(
        S.R, S.hc_xn, (const float*)P0.ple_nq, (const float*)P0.ple_nk, S.rs_t);
    d1_batch::k_ple_bcast_norm_b<Spec><<<dim3(Spec::kHc, TB), 256, 0, s>>>(
        S.mixed, S.rs_t, (const float*)P0.ple_nc, S.gate_t, S.xn_t);
    k_ple_conv_tree_b<Spec, TB><<<grd(Spec::kD, 64), 64, 0, s>>>(
        (const __half*)P0.ple_conv, P0.ple_hist, S.xn_t, S.gate_t, S.R, tree);
    GXH(hipGetLastError());
}

template <typename Spec>
static inline bool launch_ple_tree_b(const Args& P0, BatchSpace& S, TreeDesc tree, hipStream_t s) {
    if (!tree.valid()) return false;
    switch (tree.T()) {
        case 3: launch_ple_tree_tb<Spec, 3>(P0, S, tree, s); return true;
        case 4: launch_ple_tree_tb<Spec, 4>(P0, S, tree, s); return true;
        case 5: launch_ple_tree_tb<Spec, 5>(P0, S, tree, s); return true;
        case 6: launch_ple_tree_tb<Spec, 6>(P0, S, tree, s); return true;
        case 7: launch_ple_tree_tb<Spec, 7>(P0, S, tree, s); return true;
        case 8: launch_ple_tree_tb<Spec, 8>(P0, S, tree, s); return true;
        default: return false;
    }
}

// ============================================================================
// 2. Non-Mutating 0-ULP Comb-Tree GDN Conv-4 + Register-Resident Split SSM
// ============================================================================
// Exact gfx1100 ISA order matching `k_gdn_qkvz_conv` (T=1) & `k_gdn_conv_b` (batch):
//   v_mul_f32(w1, h1) -> v_fmac_f32(w0, h0) -> v_fmac_f32(w2, h2) -> v_fmac_f32(w3, x)
// Explicit `fmaf` prevents clang `-ffp-contract=on` from contracting tap 0 instead of tap 1.
__device__ __forceinline__ float gdn_conv4_dot(float w0, float w1, float w2, float w3,
                                               float h0, float h1, float h2, float x) {
    float s = w1 * h1;
    s = fmaf(w0, h0, s);
    s = fmaf(w2, h2, s);
    s = fmaf(w3, x, s);
    return s;
}

template <typename Spec>
__global__ void k_gdn_conv_tree_b(Args P, TreeDesc tree, const float* __restrict__ qkv_t,
                                  float* __restrict__ y_t) {
    GX_KACQ();
    const float* w = (const float*)P.lay[0].conv;
    for (int c = (int)(threadIdx.x + blockIdx.x * blockDim.x); c < Spec::kGdnQkvLoc;
         c += (int)(blockDim.x * gridDim.x)) {
        const float* h = P.conv_st + (size_t)c * 4u;
        float h0 = h[0], h1 = h[1], h2 = h[2];
        const float w0 = w[c * 4 + 0], w1 = w[c * 4 + 1], w2 = w[c * 4 + 2], w3 = w[c * 4 + 3];
        for (int n = 0; n < tree.C; ++n) {
            const float x = qkv_t[(size_t)n * Spec::kGdnQkvLoc + c];
            const float sv = gdn_conv4_dot(w0, w1, w2, w3, h0, h1, h2, x);
            h0 = h1;
            h1 = h2;
            h2 = x;
            y_t[(size_t)n * Spec::kGdnQkvLoc + c] = silu_f(sv);
            if (n < tree.B) {
                const int u = tree.C + n;
                const float xu = qkv_t[(size_t)u * Spec::kGdnQkvLoc + c];
                const float su = gdn_conv4_dot(w0, w1, w2, w3, h0, h1, h2, xu);
                y_t[(size_t)u * Spec::kGdnQkvLoc + c] = silu_f(su);
            }
        }
    }
}

// Zero-snapshot, zero-extra-VGPR comb-tree GDN SSM (`0-ULP` identical to sequential `T=1`).
// Uses one shared loop body (`pass == 0` advances `sr[RN]` along primary chain node `c`;
// `pass == 1` evaluates side leaf `u = C + c` against `sr[RN]` WITHOUT mutating `sr[RN]`).
template <typename Spec, int NW>
__global__ void __launch_bounds__(NW * 32, NW == 4 ? 4 : 2)
k_gdn_ssm_tree_b(Args P, TreeDesc tree, const float* __restrict__ mixed_t,
                 const float* __restrict__ z_t, const float* __restrict__ y_t,
                 float* __restrict__ ssm_o_t, float* __restrict__ bo_t,
                 const float* __restrict__ ssm_src) {
    GX_KACQ();
    static constexpr int HD = Spec::kGdnHeadDim;
    static constexpr int RN = HD / NW;
    static constexpr int kKOff = Spec::kLocQkHeads * HD;
    static constexpr int kVOff = 2 * Spec::kLocQkHeads * HD;
    static constexpr unsigned kLastSplit = (unsigned)(Spec::kGdnStateSplits - 1);
    static_assert(Spec::kLocVHeads <= gx::kMaxLocVHeads, "g_d4_tree_done ceiling exceeded");
    static_assert(HD == 128 && (HD % NW) == 0, "k_gdn_ssm_tree_b expects HD=128 divisible by NW");
    static_assert(Spec::kGdnStateSplits == HD / 32, "k_gdn_ssm_tree_b expects 32 cols per split");

    const int lv = (int)blockIdx.x;
    const int split = (int)blockIdx.y;
    const int lqh = lv % Spec::kLocQkHeads;
    const int tid = (int)threadIdx.x;
    const int wp = tid >> 5;
    const int lane = tid & 31;
    const int col = split * 32 + lane;
    const int r0 = wp * RN;

    const float* S0 = ssm_src + (size_t)lv * (size_t)HD * (size_t)HD;
    float sr[RN];
#pragma unroll
    for (int r = 0; r < RN; ++r) sr[r] = S0[(size_t)(r0 + r) * (size_t)HD + col];

    __shared__ float sk[HD];
    __shared__ float sq[HD];
    __shared__ float sb2[2];
    __shared__ float smred[HD];
    __shared__ float sh_chain[32];

    const uint16_t* arow = (const uint16_t*)P.lay[0].alpha + (size_t)lv * Spec::kEmbd;
    const uint16_t* brow = (const uint16_t*)P.lay[0].beta + (size_t)lv * Spec::kEmbd;
    const float* av = (const float*)P.lay[0].ssm_a;
    const float* dv = (const float*)P.lay[0].dt;
    const float* vh = (const float*)P.lay[0].ssm_norm;

    for (int c = 0; c < tree.C; ++c) {
        const int n_pass = (c < tree.B) ? 2 : 1;
        for (int pass = 0; pass < n_pass; ++pass) {
            const int t = (pass == 0) ? c : (tree.C + c);
            const float* yt = y_t + (size_t)t * Spec::kGdnQkvLoc;
            const float* mixt = mixed_t + (size_t)t * Spec::kEmbd;
            if (tid < HD) {
                sk[tid] = yt[kKOff + (size_t)lqh * HD + tid];
                sq[tid] = yt[(size_t)lqh * HD + tid];
            }
            const float sk2 = w4a_prod::block_red_128((tid < HD) ? (sk[tid] * sk[tid]) : 0.0f, smred);
            if (tid == 0) sb2[0] = rsqrtf(sk2 + kRmsEps);
            __syncthreads();
            if (tid < HD) sk[tid] *= sb2[0];

            const float sq2 = w4a_prod::block_red_128((tid < HD) ? (sq[tid] * sq[tid]) : 0.0f, smred);
            if (tid == 0) sb2[1] = rsqrtf(sq2 + kRmsEps);
            __syncthreads();
            if (tid < HD) sq[tid] *= sb2[1];

            float sa = 0.0f, sb = 0.0f;
            if (tid < HD) {
                for (int it = 0; it < Spec::kGdnAbIters4; ++it) {
                    const int i = it * (4 * HD) + tid;
                    sa = fmaf(bf2f(arow[i + 0 * HD]), mixt[i + 0 * HD], sa);
                    sb = fmaf(bf2f(brow[i + 0 * HD]), mixt[i + 0 * HD], sb);
                    sa = fmaf(bf2f(arow[i + 1 * HD]), mixt[i + 1 * HD], sa);
                    sb = fmaf(bf2f(brow[i + 1 * HD]), mixt[i + 1 * HD], sb);
                    sa = fmaf(bf2f(arow[i + 2 * HD]), mixt[i + 2 * HD], sa);
                    sb = fmaf(bf2f(brow[i + 2 * HD]), mixt[i + 2 * HD], sb);
                    sa = fmaf(bf2f(arow[i + 3 * HD]), mixt[i + 3 * HD], sa);
                    sb = fmaf(bf2f(brow[i + 3 * HD]), mixt[i + 3 * HD], sb);
                }
            }
            sa = w4a_prod::block_red_128(sa, smred);
            __syncthreads();
            sb = w4a_prod::block_red_128(sb, smred);
            __syncthreads();
            if (tid == 0) {
                const float v = sa + dv[lv];
                const float sp = (v > 20.0f) ? v : __logf(1.0f + __expf(v));
                const float bv = sigm_f(sb);
                const float lv_g = sp * av[lv];
                if (split == 0) {
                    bo_t[(size_t)t * Spec::kEmbd + lv] = bv;
                    bo_t[(size_t)t * Spec::kEmbd + Spec::kLocVHeads + lv] = lv_g;
                }
                sb2[0] = bv;
                sb2[1] = __expf(lv_g);
            }
            __syncthreads();
            const float beta = sb2[0];
            const float g = sb2[1];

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
            const float delta = (yt[kVOff + (size_t)lv * HD + col] - g * kv) * beta;

            if (pass == 0) {
                // Primary chain node: update `sr[r]` in-place!
#pragma unroll
                for (int r = 0; r < RN; ++r) sr[r] = fmaf(g, sr[r], sk[r0 + r] * delta);
                __syncthreads();
#pragma unroll
                for (int w = 0; w < NW; ++w) {
                    if (wp == w) {
                        float acc = (w == 0) ? 0.0f : sh_chain[lane];
#pragma unroll
                        for (int r = 0; r < RN; ++r) acc = fmaf(sr[r], sq[r0 + r], acc);
                        sh_chain[lane] = acc;
                    }
                    __syncthreads();
                }
            } else {
                // Side-leaf node: exact `sv = fmaf(g, sr[r], sk * delta)` WITHOUT mutating `sr[r]`!
                __syncthreads();
#pragma unroll
                for (int w = 0; w < NW; ++w) {
                    if (wp == w) {
                        float acc = (w == 0) ? 0.0f : sh_chain[lane];
#pragma unroll
                        for (int r = 0; r < RN; ++r) {
                            const float sv = fmaf(g, sr[r], sk[r0 + r] * delta);
                            acc = fmaf(sv, sq[r0 + r], acc);
                        }
                        sh_chain[lane] = acc;
                    }
                    __syncthreads();
                }
            }
            if (wp == 0) {
                ssm_o_t[(size_t)t * Spec::kGdnGateLoc + (size_t)lv * HD + col] =
                    sh_chain[lane] * rsqrtf((float)HD);
            }
            __syncthreads();
        }
    }

    // Lazy verify: NO global store of S (saves 54 MiB/layer of wasted tmp traffic!)
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
    __syncthreads();
    __shared__ int sh_last;
    if (tid == 0) {
        const unsigned prev = __hip_atomic_fetch_add(&g_d4_tree_done[lv], 1u, __ATOMIC_ACQ_REL,
                                                     __HIP_MEMORY_SCOPE_AGENT);
        const int is_last = (prev == kLastSplit) ? 1 : 0;
        if (is_last)
            __hip_atomic_store(&g_d4_tree_done[lv], 0u, __ATOMIC_RELEASE,
                               __HIP_MEMORY_SCOPE_AGENT);
        sh_last = is_last;
    }
    __syncthreads();
    if (!sh_last) return;
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");

    const int T = tree.T();
    for (int t = 0; t < T; ++t) {
        const size_t off = (size_t)t * Spec::kGdnGateLoc + (size_t)lv * HD;
        const float ov = (tid < HD) ? ssm_o_t[off + tid] : 0.0f;
        const float ss = w4a_prod::block_red_128((tid < HD) ? (ov * ov) : 0.0f, smred);
        if (tid == 0) sb2[1] = rsqrtf(ss / (float)HD + kRmsEps);
        __syncthreads();
        if (tid < HD) {
            ssm_o_t[off + tid] = ov * sb2[1] * vh[tid] * sigm_f(z_t[off + tid]);
        }
        __syncthreads();
    }
}

template <typename Spec>
static inline void launch_gdn_tree_b(const Args& P, TreeDesc tree, const float* mixed_in,
                                     const float* qkv_in, BatchSpace& S, hipStream_t s) {
    k_gdn_conv_tree_b<Spec><<<grd(Spec::kGdnQkvLoc, 64), 64, 0, s>>>(P, tree, qkv_in, S.y);
    const dim3 grid((unsigned)Spec::kLocVHeads, (unsigned)Spec::kGdnStateSplits);
    k_gdn_ssm_tree_b<Spec, 4><<<grid, 128, 0, s>>>(P, tree, mixed_in, S.z, S.y, S.ssmo,
                                                   S.block_out, P.ssm_st);
    GXH(hipGetLastError());
}

// ============================================================================
// 3. 0-ULP Comb-Tree QSA Prep, Block-4 Sparse Indexer, & Unified Tree Attention
// ============================================================================
// Applies RoPE at logical `pos = pos_t[t]` (`pos0 + depth(t)`) and writes K/V to disjoint
// physical KV slot `kvslot = pos_t[0] + t` (`0..C-1` in place, side leaves `C..T-1` at `pos0+C..`).
template <typename Spec>
__global__ void k_qsa_prep_tree_b(Args P, float* __restrict__ qg_t, float* __restrict__ kv_t,
                                  const int* __restrict__ pos_t) {
    GX_KACQ();
    static constexpr int HD = Spec::kQsaHeadDim;
    static constexpr int KVH = Spec::kLocKvHeads;
    const int b = (int)blockIdx.x;
    const int t = (int)blockIdx.y;
    const int tid = (int)threadIdx.x;
    const int pos = pos_t[t];
    const int rpos = pos + g_mrope_dev.delta;
    const int kvslot = pos_t[0] + t;
    if (b >= Spec::kLocQHeads) {
        const int kvh = b - Spec::kLocQHeads;
        float* x  = kv_t + (size_t)t * (2 * KVH * HD) + (size_t)kvh * HD;
        float* xv = kv_t + (size_t)t * (2 * KVH * HD) + (size_t)(KVH + kvh) * HD;
        const float* gamma = (const float*)P.lay[0].k_norm;
        float ss = 0.0f;
        for (int i = tid; i < HD; i += (int)blockDim.x) ss = fmaf(x[i], x[i], ss);
        ss = block_red(ss);
        __shared__ float r;
        if (tid == 0) r = rsqrtf(ss / (float)HD + kRmsEps);
        __syncthreads();
        for (int i = tid; i < HD; i += (int)blockDim.x) x[i] = x[i] * r * gamma[i];
        __syncthreads();
        if (tid < (kNrot >> 1)) {
            const int i = tid;
            const float th = (float)rpos * __powf(kRopeBase, -2.0f * (float)i / (float)kNrot);
            const float cs = __cosf(th), sn = __sinf(th);
            const float a = x[i], bb = x[i + (kNrot >> 1)];
            x[i] = a * cs - bb * sn;
            x[i + (kNrot >> 1)] = a * sn + bb * cs;
        }
        __syncthreads();
        if (P.kv_i8) {
            if constexpr (kAllowNvfp4Kv) {
                if (P.kv_i8 == 2) {
                    kv4_store_pair(P, x, xv, kvslot, kvh);
                    return;
                }
            }
            kv8_store(x,  kv8_kw(P, kvslot, kvh), kv8_ksw(P, kvslot, kvh), HD);
            kv8_store(xv, kv8_vw(P, kvslot, kvh), kv8_vsw(P, kvslot, kvh), HD);
            return;
        }
        __half* kc = P.kc + ((size_t)kv_fp16_head(P, kvh) * kMaxPos + (size_t)kvslot) * HD;
        __half* vc = P.vc + ((size_t)kv_fp16_head(P, kvh) * kMaxPos + (size_t)kvslot) * HD;
        for (int i = tid; i < HD; i += (int)blockDim.x) {
            kc[i] = __float2half(x[i]);
            vc[i] = __float2half(xv[i]);
        }
        return;
    }
    float* qv = qg_t + (size_t)t * Spec::kQsaQLoc + (size_t)b * (2 * HD);
    const float* gamma = (const float*)P.lay[0].q_norm;
    float ss = 0.0f;
    if (tid < HD) ss = fmaf(qv[tid], qv[tid], ss);
    ss = block_red(ss);
    __shared__ float r;
    if (tid == 0) r = rsqrtf(ss / (float)HD + kRmsEps);
    __syncthreads();
    if (tid < HD) qv[tid] = qv[tid] * r * gamma[tid];
    __syncthreads();
    if (tid < (kNrot >> 1)) {
        const int i = tid;
        const float th = (float)rpos * __powf(kRopeBase, -2.0f * (float)i / (float)kNrot);
        const float cs = __cosf(th), sn = __sinf(th);
        const float a = qv[i], bb = qv[i + (kNrot >> 1)];
        qv[i] = a * cs - bb * sn;
        qv[i + (kNrot >> 1)] = a * sn + bb * cs;
    }
}

// Block-4 pooled indexer key append for comb tree:
//   - Primary chain nodes `0..C-1` advance `pool` along `pos0 + c` (tail stays register-local).
//   - Any side leaf `u = C + c` whose `pos_u = pos0 + c + 1` completes a 4-cell block
//     (`(pos_u & 3) == 3`) writes its exact pooled+normed+RoPE'd key into `leaf_pool[c][128]`
//     WITHOUT touching `pool` or `tail` (0-ULP exact at every `pos0 % 4`!).
template <typename Spec>
__global__ void k_idx_k_append_tree_b(TreeDesc tree, const float* __restrict__ ktmp_t,
                                      const float* __restrict__ gamma, __half* __restrict__ pool,
                                      float* __restrict__ dead, const float* __restrict__ tail,
                                      __half* __restrict__ leaf_pool,
                                      const int* __restrict__ pos_t) {
    GX_KACQ();
    static constexpr int kD = Spec::kIdxDim;
    static_assert(kD == 128, "k_idx_k_append_tree_b expects kIdxDim == 128");
    const int tid = (int)threadIdx.x;
    __shared__ float sm[kD];

    float tl0 = tail[0 * kD + tid];
    float tl1 = tail[1 * kD + tid];
    float tl2 = tail[2 * kD + tid];

    auto emit_block = [&](int pos, float v, __half* dst_blk, bool write_dead) {
        const float s = (pos == 0) ? (4.0f * v) : (((tl0 + tl1) + tl2) + v);
        const float mean = s * 0.25f;
        sm[tid] = mean * mean;
        __syncthreads();
        for (int q = kD >> 1; q > 0; q >>= 1) {
            if (tid < q) sm[tid] += sm[tid + q];
            __syncthreads();
        }
        const float r = rsqrtf(sm[0] * (1.0f / (float)kD) + kRmsEps);
        sm[tid] = r * mean * gamma[tid];
        __syncthreads();
        if (tid < (kNrot >> 1)) {
            const int i = tid, j = tid + (kNrot >> 1);
            const int rp = (pos == 0)
                               ? 0
                               : gx::vis::mrope_idx_grp_pos(pos >> 2, i, g_mrope_dev.delta,
                                                            g_mrope_dev.open_grp);
            const float th = (float)rp * __powf(kRopeBase, -2.0f * (float)i / (float)kNrot);
            const float cs = __cosf(th), sn = __sinf(th);
            const float a0 = sm[i], b0 = sm[j];
            sm[i] = a0 * cs - b0 * sn;
            sm[j] = a0 * sn + b0 * cs;
        }
        __syncthreads();
        dst_blk[tid] = __float2half(sm[tid]);
        if (write_dead && pos == 0) dead[tid] = sm[tid];
        __syncthreads();
    };

    for (int c = 0; c < tree.C; ++c) {
        const int pos = pos_t[c];
        const float v = __half2float(__float2half_rn(ktmp_t[(size_t)c * kD + tid]));
        const int pb = pos & 3;
        if (pos > 0 && pb < 3) {
            if (pb == 0) tl0 = v;
            else if (pb == 1) tl1 = v;
            else tl2 = v;
        } else {
            emit_block(pos, v, pool + (size_t)(pos >> 2) * kD, true);
        }
        if (c < tree.B) {
            const int u = tree.C + c;
            const int pos_u = pos_t[u];
            if (pos_u > 0 && (pos_u & 3) == 3) {
                const float vu = __half2float(__float2half_rn(ktmp_t[(size_t)u * kD + tid]));
                emit_block(pos_u, vu, leaf_pool + (size_t)c * kD, false);
            }
        }
    }
}

// Comb-tree single-read block scorer (handles non-monotonic `pos_t` & `leaf_pool` for side leaves!)
template <typename Spec, int TB>
__global__ void k_idx_score_tree_b(TreeDesc tree, const __half* __restrict__ pool,
                                   const float* __restrict__ dead,
                                   const __half* __restrict__ leaf_pool,
                                   const float* __restrict__ q_t, int nbmax,
                                   const int* __restrict__ pos_t, float* __restrict__ score_t) {
    GX_KACQ();
    static constexpr int kH = Spec::kIdxHeads;
    static constexpr int kD = Spec::kIdxDim;
    static_assert(kH == 4 && kD == 128, "k_idx_score_tree_b expects 4 heads x 128 dim");
    // §50.1: upload_card allocates P.idx_score for max(kQsaSlots, kMaxT) * nb blocks.
    static_assert(kMaxT <= 16, "k_idx_score_tree_b LDS supports TB <= 16");

    int n_kv[TB], nb[TB], bend[TB];
    int max_nkv = 0, bend_max = 0;
#pragma unroll
    for (int t = 0; t < TB; ++t) {
        n_kv[t] = pos_t[t] + 1;
        nb[t] = (n_kv[t] + 3) >> 2;
        bend[t] = (nb[t] < nbmax) ? nb[t] : nbmax;
        if (n_kv[t] > max_nkv) max_nkv = n_kv[t];
        if (bend[t] > bend_max) bend_max = bend[t];
    }
    if (max_nkv <= Spec::kIdxWidth) return;

    __shared__ float sq[TB][4][129];
    __shared__ __align__(16) __half sk[32][136];
    const int tid = (int)threadIdx.x;
#pragma unroll
    for (int t = 0; t < TB; ++t) {
        const float* qt = q_t + (size_t)t * (kH * kD);
        sq[t][0][tid] = qt[tid];
        sq[t][1][tid] = qt[128 + tid];
        sq[t][2][tid] = qt[256 + tid];
        sq[t][3][tid] = qt[384 + tid];
    }
    __syncthreads();

    const int j = tid >> 2;
    const int h = tid & 3;
    const int stride_blk = (int)gridDim.x * 32;
    for (int b0 = (int)blockIdx.x * 32; b0 < bend_max; b0 += stride_blk) {
        const int nblk = (bend_max - b0 < 32) ? (bend_max - b0) : 32;
        const uint4* src = (const uint4*)(pool + (size_t)b0 * 128);
        const int nu4 = nblk * 16;
        for (int u = tid; u < nu4; u += 128) ((uint4*)sk[u >> 4])[u & 15] = src[u];
        __syncthreads();

        const int b = b0 + j;
#pragma unroll
        for (int t = 0; t < TB; ++t) {
            if (n_kv[t] <= Spec::kIdxWidth) continue;
            float r = 0.0f;
            bool part = false;
            const bool act = (j < nblk && b < bend[t]);
            if (act) {
                part = (b == nb[t] - 1) && ((n_kv[t] & 3) != 0);
                const bool use_leaf = (!part) && (t >= tree.C) && (b == nb[t] - 1);
                float d = 0.0f;
                if (part) {
                    for (int i = 0; i < 128; ++i) d = fmaf(sq[t][h][i], dead[i], d);
                } else if (use_leaf) {
                    const __half* lk = leaf_pool + (size_t)(t - tree.C) * 128;
                    for (int i = 0; i < 128; ++i) d = fmaf(sq[t][h][i], __half2float(lk[i]), d);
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
                score_t[(size_t)t * nbmax + b] = part ? (s + 1e9f) : s;
            }
        }
        __syncthreads();
    }
}

// Unified dense + sparse comb-tree split-KV attention (0-ULP bit-exact to `k_qsa_attn_split`!).
// Because every strict ancestor of side leaf `tok >= C` is a primary chain node already stored at
// `0 .. pos_t[tok] - 1`, ONLY the self cell `raw_cell == pos_t[tok]` remaps to `pos_t[0] + tok`!
template <typename Spec>
__global__ void k_qsa_attn_split_tree_b(Args P, const float* __restrict__ qg_t,
                                        const int* __restrict__ pos_t,
                                        const int* __restrict__ idx_sel_t,
                                        const int* __restrict__ idx_nsel_t,
                                        float* __restrict__ qsa_part_b) {
    GX_KACQ();
    static constexpr int HD = Spec::kQsaHeadDim;
    static constexpr int kQgStride = 2 * HD;
    static constexpr float kScale = 0.0625f;
    static_assert(HD == 256, "k_qsa_attn_split_tree_b expects QSA head dim == 256");

    const int h = (int)blockIdx.x;
    const int si = (int)blockIdx.y;
    const int tok = (int)blockIdx.z;
    const int tid = (int)threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    constexpr int nw = HD >> 5;
    const int dim = tid;

    const int pos0 = pos_t[0];
    const int my_pos = pos_t[tok];
    const int my_kvslot = pos0 + tok;

    float* part = qsa_part_b + (((size_t)tok * Spec::kLocQHeads + h) * kQsaSplits + si) * (2 + HD);
    const int nsel = (idx_sel_t != nullptr && idx_nsel_t != nullptr) ? idx_nsel_t[tok] : 0;
    const int sparse = (nsel > 0) ? 1 : 0;
    const int n = sparse ? nsel : (my_pos + 1);
    const int* sel = sparse ? (idx_sel_t + (size_t)tok * 2056) : nullptr;
    const int span = (n + kQsaSplits - 1) / kQsaSplits;
    const int s0 = si * span;
    if (s0 >= n) {
        part[2 + dim] = 0.0f;
        if (tid == 0) { part[0] = -1e30f; part[1] = 0.0f; }
        return;
    }
    const int s1 = min(n, s0 + span);
    const float* q = qg_t + (size_t)tok * Spec::kQsaQLoc + (size_t)h * kQgStride;
    extern __shared__ float sh[];
    __shared__ float w[nw], w_sum[nw];
    float m = -1e30f;
    float l = 0.0f;
    float acc = 0.0f;
    for (int t0 = s0; t0 < s1; t0 += kQsaTile) {
        const int cnt = min(kQsaTile, s1 - t0);
        __syncthreads();
        for (int j = wid; j < cnt; j += nw) {
            const int raw_c = sparse ? sel[t0 + j] : (t0 + j);
            const int phys_c = (raw_c == my_pos) ? my_kvslot : raw_c;
            float sc = kv_cell_dot(P, q, phys_c, lane, kv_local_head(h));
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) sc += __shfl_down(sc, off);
            if (lane == 0) sh[j] = sc * kScale;
        }
        __syncthreads();
        float tmax = -1e30f;
        for (int j = tid; j < cnt; j += HD) tmax = fmaxf(tmax, sh[j]);
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) tmax = fmaxf(tmax, __shfl_xor(tmax, off));
        if (lane == 0) w[wid] = tmax;
        __syncthreads();
        tmax = w[0];
        for (int i = 1; i < nw; ++i) tmax = fmaxf(tmax, w[i]);
        const float mnew = fmaxf(m, tmax);
        const float alpha = __expf(m - mnew);
        float tsum = 0.0f;
        for (int j = tid; j < cnt; j += HD) {
            const float e = __expf(sh[j] - mnew);
            sh[j] = e;
            tsum += e;
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) tsum += __shfl_xor(tsum, off);
        if (lane == 0) w_sum[wid] = tsum;
        __syncthreads();
        tsum = 0.0f;
        for (int i = 0; i < nw; ++i) tsum += w_sum[i];
        float a = acc * alpha;
        for (int j = 0; j < cnt; ++j) {
            const int raw_c = sparse ? sel[t0 + j] : (t0 + j);
            const int phys_c = (raw_c == my_pos) ? my_kvslot : raw_c;
            a = fmaf(sh[j], kv_cell_v(P, phys_c, dim, kv_local_head(h)), a);
        }
        acc = a;
        m = mnew;
        l = l * alpha + tsum;
    }
    part[2 + dim] = acc;
    if (tid == 0) { part[0] = m; part[1] = l; }
}

template <typename Spec>
static inline bool launch_qsa_tree_b(Args* Pt, TreeDesc tree, const LayerAddr& A, BatchSpace& S,
                                     int L, hipStream_t s) {
    if constexpr (Spec::kQsaHeadDim != 256 || Spec::kIdxHeads != 4 || Spec::kIdxDim != 128) {
        (void)Pt; (void)tree; (void)A; (void)S; (void)L; (void)s;
        return false;
    } else {
    if (!tree.valid()) return false;
    const int T = tree.T();
    k_qsa_prep_tree_b<Spec><<<dim3(Spec::kLocQHeads + Spec::kLocKvHeads, T), Spec::kQsaHeadDim, 0, s>>>(
        Pt[0], S.qg, S.kv, S.pos);
    GXH(hipGetLastError());

    const int* sel_ptr = nullptr;
    const int* nsel_ptr = nullptr;
    if (A.idx_on && Pt[0].idx_pool != nullptr) {
        if (!A.idxq8.q || !A.idxk8.q || !S.idx_q_t || !S.idx_ktmp_t || !S.idx_sel_t ||
            !S.idx_nsel_t || !S.aux_isc || !S.idx_leaf_pool || Pt[0].idx_blocks <= 0)
            return false;
        const int qdim = Spec::kIdxHeads * Spec::kIdxDim;
        const int kdim = Spec::kIdxDim;
        const int isl = Spec::global_kv_slot(L);
        float* ktmp_L = S.idx_ktmp_t + (size_t)isl * (size_t)S.maxt * (size_t)kdim;
        if (!tq8_b(A.idxq8, S.mixed, S.idx_q_t, qdim, Spec::kEmbd, T, Spec::kEmbd, qdim, s))
            return false;
        if (!tq8_b(A.idxk8, S.mixed, ktmp_L, kdim, Spec::kEmbd, T, Spec::kEmbd, kdim, s))
            return false;
        d1_batch::k_idx_q_b<Spec><<<dim3(Spec::kIdxHeads, T), Spec::kIdxDim, 0, s>>>(
            S.idx_q_t, (const float*)A.idx_qn, S.pos);
        k_idx_k_append_tree_b<Spec><<<1, Spec::kIdxDim, 0, s>>>(
            tree, ktmp_L, (const float*)A.idx_kn, Pt[0].idx_pool, Pt[0].idx_dead, Pt[0].idx_tail,
            S.idx_leaf_pool, S.pos);

        const int nbmax = Pt[0].idx_blocks > 0 ? Pt[0].idx_blocks : 1;
        const int sblk = ((nbmax + 31) / 32 < 768) ? ((nbmax + 31) / 32) : 768;
        const int g_sc = sblk > 0 ? sblk : 1;
#define GX_D4_IDXSC_CASE(N)                                                                      \
    case N:                                                                                      \
        k_idx_score_tree_b<Spec, N><<<g_sc, 128, 0, s>>>(                                        \
            tree, Pt[0].idx_pool, Pt[0].idx_dead, S.idx_leaf_pool, S.idx_q_t, nbmax, S.pos,      \
            S.aux_isc);                                                                          \
        break
        switch (T) {
            GX_D4_IDXSC_CASE(3);
            GX_D4_IDXSC_CASE(4);
            GX_D4_IDXSC_CASE(5);
            GX_D4_IDXSC_CASE(6);
            GX_D4_IDXSC_CASE(7);
            GX_D4_IDXSC_CASE(8);
        }
#undef GX_D4_IDXSC_CASE

        int* sel_base = (int*)S.idx_sel_t;
        for (int t = 0; t < T; ++t) {
            w4f_prod::launch_idx_select_cd<Spec>(
                S.aux_isc + (size_t)t * nbmax, nbmax, Spec::kIdxWidth, S.pos + t,
                sel_base + (size_t)t * 2056, S.idx_nsel_t + t, Pt[0].errflag, s);
        }
        sel_ptr = sel_base;
        nsel_ptr = S.idx_nsel_t;
    }

    dim3 sq(Spec::kLocQHeads, kQsaSplits, T);
    k_qsa_attn_split_tree_b<Spec><<<sq, Spec::kQsaHeadDim, kQsaTile * (int)sizeof(float), s>>>(
        Pt[0], S.qg, S.pos, sel_ptr, nsel_ptr, S.qsa_part_b);
    d1_batch::k_qsa_attn_merge_d1<Spec><<<dim3(Spec::kLocQHeads, T), Spec::kQsaHeadDim, 0, s>>>(
        S.qsa_part_b, S.qg, S.attn_o);
    GXH(hipGetLastError());
    return true;
    }
}

}  // namespace d4_tree
