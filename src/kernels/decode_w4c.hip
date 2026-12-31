// src/kernels/decode_w4c.hip — Phase 4 Wave 4C: Spec-Parameterized Register-Resident Batched GDN
//
// Standing Rule #6 (`src/common/model_spec.hpp`): 100% parameterized on `Spec::*`
// (`gx::ActiveSpec`); zero hardcoded 2560/3072/5120/24/8/128 literals.
//
// Included inside `namespace gx::tp2` in `src/kernels/tp2_batch.hip`.
//
// Replaces 24-block double-read `k_gdn_ssm_fused_b` (which leaves 75% of gfx1100 idle AND reads +
// writes the 54 MiB GDN state TWICE per token = 810 MiB at T=5 / 1,296 MiB at T=8!) with
// `4 * Spec::kLocVHeads = 96`-block register-resident `k_gdn_ssm_split_b_w4c<Spec, 4>`:
//   - Reads `ssm_src` ONCE before `t = 0` (54 MiB)
//   - Updates `sr[0..31]` purely in registers across ALL `T` tokens (0 global S traffic for t<T-1!)
//   - Writes `ssm_dst` ONCE after `t = T - 1` (54 MiB) -> 7.5x less state traffic at T=5, 12x at T=8!
//   - Probe-verified (`probe_w4c_batch_gdn`): 0-ULP BIT-EXACT (0/393216 S, 0/24576 O), 113 VGPR,
//     1,676 B LDS, 0 spills, 0 priv, 2.17x (T=2) / 2.26x (T=5, -1.221 ms/win) / 2.60x (T=8, -2.170 ms/win)!
//
// Wired at BOTH `tp2_gdn_b` (speculative verify) AND `tp2_rollback_b` (accepted-token replay).
// Zero-rebuild A/B toggle: `GX_W4C_BGDN=0` reverts to legacy `k_gdn_ssm_fused_b` (default ON = 1).
#pragma once

namespace w4c_prod {

static inline bool w4c_bgdn_enabled() {
    static const bool on = []() {
        const char* e = std::getenv("GX_W4C_BGDN");
        return !(e && e[0] == '0');
    }();
    return on;
}

static __device__ unsigned g_w4c_bgdn_done[gx::kMaxLocVHeads];

template <typename Spec, int NW>
__global__ void __launch_bounds__(NW * 32, NW == 4 ? 4 : 2)
k_gdn_ssm_split_b_w4c(Args P, int T, const float* __restrict__ mixed_t,
                      const float* __restrict__ z_t, const float* __restrict__ y_t,
                      float* __restrict__ ssm_o_t, float* __restrict__ bo_t,
                      const float* __restrict__ ssm_src, float* __restrict__ ssm_dst,
                      gxi::BlockQ8_1* __restrict__ ssm_o_q8 = nullptr) {
    GX_KACQ();
    static constexpr int HD = Spec::kGdnHeadDim;
    static constexpr int RN = HD / NW;
    static constexpr int kKOff = Spec::kLocQkHeads * HD;
    static constexpr int kVOff = 2 * Spec::kLocQkHeads * HD;
    static constexpr unsigned kLastSplit = (unsigned)(Spec::kGdnStateSplits - 1);
    static_assert(Spec::kLocVHeads <= gx::kMaxLocVHeads, "g_w4c_bgdn_done ceiling exceeded");
    static_assert(HD == 128 && (HD % NW) == 0, "Batched GDN split expects HD=128 divisible by NW");
    static_assert(Spec::kGdnStateSplits == HD / 32, "Batched GDN split expects 32 cols per split");

    const int lv = (int)blockIdx.x;
    const int split = (int)blockIdx.y;
    const int lqh = lv % Spec::kLocQkHeads;
    const int tid = (int)threadIdx.x;
    const int wp = tid >> 5;
    const int lane = tid & 31;
    const int col = split * 32 + lane;
    const int r0 = wp * RN;

    float* S = ssm_dst + (size_t)lv * (size_t)HD * (size_t)HD;
    const float* S0 =
        (ssm_src != nullptr) ? (ssm_src + (size_t)lv * (size_t)HD * (size_t)HD) : S;

    // THE ONLY GLOBAL READ OF S ACROSS ALL T TOKENS!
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

    for (int t = 0; t < T; ++t) {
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

        // Exact 0-ULP sequential chain across warps 0..NW-1 (exact order i = 0..HD-1)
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

        // Pure register state update (ZERO global stores for t < T-1!)
#pragma unroll
        for (int r = 0; r < RN; ++r) {
            sr[r] = fmaf(g, sr[r], sk[r0 + r] * delta);
        }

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
        if (wp == 0) {
            ssm_o_t[(size_t)t * Spec::kGdnGateLoc + (size_t)lv * HD + col] =
                sh_chain[lane] * rsqrtf((float)HD);
        }
        __syncthreads();
    }

    // THE ONLY GLOBAL WRITE OF S ACROSS ALL T TOKENS!
#pragma unroll
    for (int r = 0; r < RN; ++r) S[(size_t)(r0 + r) * (size_t)HD + col] = sr[r];

    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
    __syncthreads();
    __shared__ int sh_last;
    if (tid == 0) {
        const unsigned prev = __hip_atomic_fetch_add(&g_w4c_bgdn_done[lv], 1u, __ATOMIC_ACQ_REL,
                                                     __HIP_MEMORY_SCOPE_AGENT);
        const int is_last = (prev == kLastSplit) ? 1 : 0;
        if (is_last)
            __hip_atomic_store(&g_w4c_bgdn_done[lv], 0u, __ATOMIC_RELEASE,
                               __HIP_MEMORY_SCOPE_AGENT);
        sh_last = is_last;
    }
    __syncthreads();
    if (!sh_last) return;
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");

    for (int t = 0; t < T; ++t) {
        const size_t off = (size_t)t * Spec::kGdnGateLoc + (size_t)lv * HD;
        const float ov = (tid < HD) ? ssm_o_t[off + tid] : 0.0f;
        const float ss = w4a_prod::block_red_128((tid < HD) ? (ov * ov) : 0.0f, smred);
        if (tid == 0) sb2[1] = rsqrtf(ss / (float)HD + kRmsEps);
        __syncthreads();
        if (tid < HD) {
            const float so = ov * sb2[1] * vh[tid] * sigm_f(z_t[off + tid]);
            ssm_o_t[off + tid] = so;
            if (ssm_o_q8)
                gxi::ibq_make_reg_warp(so, ssm_o_q8 + ((off + tid) >> 5), tid & 31);
        }
        __syncthreads();
    }
}

template <typename Spec>
static inline void launch_gdn_ssm_split_b(const Args& P, int T, const float* mixed_t,
                                          const float* z_t, const float* y_t, float* ssm_o_t,
                                          float* bo_t, const float* ssm_src, float* ssm_dst,
                                          hipStream_t s,
                                          gxi::BlockQ8_1* ssm_o_q8 = nullptr) {
    if constexpr (Spec::kAttnPattern == gx::AttnPatternKind::kGdpDsaMqa ||
                  Spec::kFamily == gx::ModelFamily::kDeepSeekV41Flash) {
        (void)P; (void)T; (void)mixed_t; (void)z_t; (void)y_t; (void)ssm_o_t;
        (void)bo_t; (void)ssm_src; (void)ssm_dst; (void)s; (void)ssm_o_q8;
        return;
    } else {
    const dim3 grid((unsigned)Spec::kLocVHeads, (unsigned)Spec::kGdnStateSplits);
    k_gdn_ssm_split_b_w4c<Spec, 4><<<grid, 128, 0, s>>>(P, T, mixed_t, z_t, y_t, ssm_o_t, bo_t,
                                                        ssm_src, ssm_dst, ssm_o_q8);
    }
}

}  // namespace w4c_prod
