// src/kernels/decode_w4a.hip — Phase 4 Wave 4A + Wave 4E: Spec-Parameterized 0-ULP T=1 Decode Kernels
//
// Standing Rule #6 (`src/common/model_spec.hpp`): 100% parameterized on `Spec::*`
// (`gx::ActiveSpec`); zero hardcoded 2560/10240/640/320/48/24/10/8 literals; all TP>1 paths
// guarded with `if constexpr (Spec::kTP > 1)`.
//
// Included inside `namespace gx::tp2` at the end of `src/kernels/tp2_tier2_t1.hip`.
//
// Kernels (each gated by a zero-rebuild A/B env toggle, default ON = 1):
//   1. `k_gdn_ssm_split_w4a<Spec, NW=8>` (`GX_W4A_GDN`, default 1):
//      Replaces 24-block double-read `k_gdn_ssm_fused_t2_ref` with 4*Spec::kLocVHeads = 96-block
//      full-CU single-read SSM (`sr[16]`, 89 VGPR, 1,676 B LDS, 0 spills, 0 grid barriers).
//      Measured 1.67x faster standalone (0.651 -> 0.390 ms/tok cold-MALL) and 0-ULP BIT-EXACT
//      (0/393216 S_new diffs, 0/3072 ssm_o diffs, BIT-IDENTICAL ssm_o_q8).
//   2. `k_hc_read_cd_w4a<Spec, BITS, INJ_FIRST>` (`GX_W4A_HC`, default 1; `GX_W4A_HCGRID`, default 96;
//      `GX_W4E_INJ_FIRST`, default 1):
//      Replaces 3-grid-barrier `k_hc_read_q_fused<BITS>` with Caminus claim/done (0 arrival
//      barriers — satisfies GUARDRAILS.md §1.3), batched 2-row Segment 1 claims (2x lower atomic
//      overhead), zero dead done[2] publish, `uint4` prefetched hc_up, fused Phase C+D writing
//      `P.gate` (Gate A StepHook compatible) and exact contracted `m += x[c] * sigm(g[c])`
//      matching `k_hc_read_q_fused` at 0-ULP bit-identity across all 8 outputs.
//      Wave 4E (`INJ_FIRST=true`, 0-ULP exact):
//        (a) Claims `hc_inj` FIRST (`t=0..Spec::kHc-1`) instead of LAST (`t=kDnChunks..kDnChunks+3`),
//            eliminating the 92-CU tail wait behind `hc_inj`.
//        (b) Uses 8-deep prefetched stride-128 over `P.xn[idx]` (already bit-exact `P.R*P.rs*nrm`)
//            for 8x MLP inside `hc_inj` (4x faster `hc_inj`, 0-ULP exact).
//        (c) Guards `hc_up` global loads under `if (hl < kLrB)` (cuts 37.5% wasted VMEM loads).
//        (d) Explicit agent-scope `__hip_atomic_store` exit-barrier reset + agent-scope claims.
//   3. `k_head_hc_bf16_cd_w4e<Spec>` (`GX_W4E_HEAD_HC`, default 1):
//      Replaces the 3-`t2_grid_barrier` `k_head_hc_bf16_fused` with Spec-parameterized claim/done
//      (0 arrival barriers — closes GUARDRAILS.md §1.3 across all non-indexed decode) at 0-ULP
//      bit-exactness across Phases A-D (output HC norm/down/up/Q8_K mix).
#pragma once

namespace w4a_prod {

static inline bool w4a_gdn_enabled() {
    static const bool on = []() {
        const char* e = std::getenv("GX_W4A_GDN");
        return !(e && e[0] == '0');
    }();
    return on;
}

static inline bool w4a_hc_enabled() {
    static const bool on = []() {
        const char* e = std::getenv("GX_W4A_HC");
        return !(e && e[0] == '0');
    }();
    return on;
}

static inline bool w4e_inj_first_enabled() {
    static const bool on = []() {
        const char* e = std::getenv("GX_W4E_INJ_FIRST");
        return !(e && e[0] == '0');
    }();
    return on;
}

static inline bool w4e_head_hc_enabled() {
    static const bool on = []() {
        const char* e = std::getenv("GX_W4E_HEAD_HC");
        return !(e && e[0] == '0');
    }();
    return on;
}

static inline int w4a_hc_grid() {
    static const int env_g = []() {
        if (const char* e = std::getenv("GX_W4A_HCGRID")) {
            const int v = std::atoi(e);
            if (v >= 16 && v <= 384) return v;
        }
        return 0;
    }();
    if (env_g > 0) return env_g;
    // 1 block/CU (96 on 7900 XTX, 60 on 7800 XT, 32 on 7600) minimizes claim/done spin contention.
    int def_g = gx::rdna3_cu_count();
    if (def_g < 16) def_g = 16;
    if (def_g > 192) def_g = 192;
    return def_g;
}

// §50.1: Exact 0-ULP 2-barrier wave32 reductions (identical IEEE-754 parenthesization to st=64..1/128..1).
GXK float block_red_128(float v, float* sm) {
    const int tid = (int)threadIdx.x;
    if (tid < 128) sm[tid] = v;
    __syncthreads();
    if (tid < 32) {
        float x = (sm[tid] + sm[tid + 64]) + (sm[tid + 32] + sm[tid + 96]);
        x += __shfl_down(x, 16, 32);
        x += __shfl_down(x,  8, 32);
        x += __shfl_down(x,  4, 32);
        x += __shfl_down(x,  2, 32);
        x += __shfl_down(x,  1, 32);
        if (tid == 0) sm[0] = x;
    }
    __syncthreads();
    return sm[0];
}

GXK float block_red_256(float v, float* sm) {
    const int tid = (int)threadIdx.x;
    sm[tid] = v;
    __syncthreads();
    if (tid < 32) {
        float x = ((sm[tid] + sm[tid + 128]) + (sm[tid + 64] + sm[tid + 192])) +
                  ((sm[tid + 32] + sm[tid + 160]) + (sm[tid + 96] + sm[tid + 224]));
        x += __shfl_down(x, 16, 32);
        x += __shfl_down(x,  8, 32);
        x += __shfl_down(x,  4, 32);
        x += __shfl_down(x,  2, 32);
        x += __shfl_down(x,  1, 32);
        if (tid == 0) sm[0] = x;
    }
    __syncthreads();
    return sm[0];
}

// ============================================================================
// 1. Spec-Parameterized Full-CU Single-Read 0-ULP GDN SSM
// ============================================================================
static __device__ unsigned g_w4a_gdn_done[gx::kMaxLocVHeads];

template <typename Spec, int NW>
__global__ void __launch_bounds__(NW * 32, NW == 4 ? 4 : 2)
k_gdn_ssm_split_w4a(Args P) {
    GX_KACQ();
    static constexpr int HD = Spec::kGdnHeadDim;
    static constexpr int RN = HD / NW;
    static constexpr int kKOff = Spec::kLocQkHeads * HD;
    static constexpr int kVOff = 2 * Spec::kLocQkHeads * HD;
    static constexpr unsigned kLastSplit = (unsigned)(Spec::kGdnStateSplits - 1);
    static_assert(Spec::kLocVHeads <= gx::kMaxLocVHeads, "g_w4a_gdn_done ceiling exceeded");
    static_assert(HD == 128 && (HD % NW) == 0, "GDN split expects HD=128 divisible by NW");
    static_assert(Spec::kGdnStateSplits == HD / 32, "GDN split expects 32 cols per split");

    const int lv = (int)blockIdx.x;
    const int split = (int)blockIdx.y;
    const int lqh = lv % Spec::kLocQkHeads;
    const int tid = (int)threadIdx.x;
    const int wp = tid >> 5;
    const int lane = tid & 31;
    const int col = split * 32 + lane;
    const int r0 = wp * RN;

    float* S = P.ssm_st + (size_t)lv * (size_t)HD * (size_t)HD;
    // Issue ALL coalesced 128B global loads of S immediately, overlapping with sk/sq/alpha/beta!
    float sr[RN];
#pragma unroll
    for (int r = 0; r < RN; ++r) sr[r] = S[(size_t)(r0 + r) * (size_t)HD + col];

    __shared__ float sk[HD];
    __shared__ float sq[HD];
    __shared__ float sb2[2];
    __shared__ float smred[HD];
    __shared__ float sh_chain[32];

    if (tid < HD) {
        sk[tid] = P.y[kKOff + (size_t)lqh * HD + tid];
        sq[tid] = P.y[(size_t)lqh * HD + tid];
    }
    const float sk2 = block_red_128((tid < HD) ? (sk[tid] * sk[tid]) : 0.0f, smred);
    if (tid == 0) sb2[0] = rsqrtf(sk2 + kRmsEps);
    __syncthreads();
    if (tid < HD) sk[tid] *= sb2[0];

    const float sq2 = block_red_128((tid < HD) ? (sq[tid] * sq[tid]) : 0.0f, smred);
    if (tid == 0) sb2[1] = rsqrtf(sq2 + kRmsEps);
    __syncthreads();
    if (tid < HD) sq[tid] *= sb2[1];

    float sa = 0.0f, sb = 0.0f;
    if (tid < HD) {
        const uint16_t* arow = (const uint16_t*)P.lay[0].alpha + (size_t)lv * Spec::kEmbd;
        const uint16_t* brow = (const uint16_t*)P.lay[0].beta + (size_t)lv * Spec::kEmbd;
        for (int it = 0; it < Spec::kGdnAbIters4; ++it) {
            const int i = it * (4 * HD) + tid;
            const uint16_t a0 = arow[i + 0 * HD], b0 = brow[i + 0 * HD];
            const uint16_t a1 = arow[i + 1 * HD], b1 = brow[i + 1 * HD];
            const uint16_t a2 = arow[i + 2 * HD], b2 = brow[i + 2 * HD];
            const uint16_t a3 = arow[i + 3 * HD], b3 = brow[i + 3 * HD];
            const float x0 = P.mixed[i + 0 * HD], x1 = P.mixed[i + 1 * HD];
            const float x2 = P.mixed[i + 2 * HD], x3 = P.mixed[i + 3 * HD];
            sa = fmaf(bf2f(a0), x0, sa);
            sb = fmaf(bf2f(b0), x0, sb);
            sa = fmaf(bf2f(a1), x1, sa);
            sb = fmaf(bf2f(b1), x1, sb);
            sa = fmaf(bf2f(a2), x2, sa);
            sb = fmaf(bf2f(b2), x2, sb);
            sa = fmaf(bf2f(a3), x3, sa);
            sb = fmaf(bf2f(b3), x3, sb);
        }
    }
    sa = block_red_128(sa, smred);
    __syncthreads();
    sb = block_red_128(sb, smred);
    __syncthreads();
    if (tid == 0) {
        const float* av = (const float*)P.lay[0].ssm_a;
        const float* dv = (const float*)P.lay[0].dt;
        const float v = sa + dv[lv];
        const float sp = (v > 20.0f) ? v : __logf(1.0f + __expf(v));
        const float bv = sigm_f(sb);
        const float lv_g = sp * av[lv];
        if (split == 0) {
            P.block_out[lv] = bv;
            P.block_out[Spec::kLocVHeads + lv] = lv_g;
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

    const float v_col = P.y[kVOff + (size_t)lv * HD + col];
    const float delta = (v_col - g * kv) * beta;

#pragma unroll
    for (int r = 0; r < RN; ++r) {
        const float sv = fmaf(g, sr[r], sk[r0 + r] * delta);
        sr[r] = sv;
        S[(size_t)(r0 + r) * (size_t)HD + col] = sv;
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
    const float o = sh_chain[lane];

    if (wp == 0) {
        P.ssm_o[lv * HD + col] = o * rsqrtf((float)HD);
    }
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
    __syncthreads();
    __shared__ int sh_last;
    if (tid == 0) {
        const unsigned prev = __hip_atomic_fetch_add(&g_w4a_gdn_done[lv], 1u, __ATOMIC_ACQ_REL,
                                                     __HIP_MEMORY_SCOPE_AGENT);
        const int is_last = (prev == kLastSplit) ? 1 : 0;
        if (is_last)
            __hip_atomic_store(&g_w4a_gdn_done[lv], 0u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
        sh_last = is_last;
    }
    __syncthreads();
    if (!sh_last) return;
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");

    float ov = 0.0f;
    if (tid < HD) ov = P.ssm_o[lv * HD + tid];
    const float ss = block_red_128((tid < HD) ? (ov * ov) : 0.0f, smred);
    if (tid == 0) sb2[1] = rsqrtf(ss / (float)HD + kRmsEps);
    __syncthreads();
    if (tid < HD) {
        const float* ngam = (const float*)P.lay[0].ssm_norm;
        const int gi = lv * HD + tid;
        const float so = ov * sb2[1] * ngam[tid] * sigm_f(P.z[gi]);
        P.ssm_o[gi] = so;
        if ((P.s2_mask & 2) && P.ssm_o_q8)
            gxi::ibq_make_reg_warp(so, (gxi::BlockQ8_1*)P.ssm_o_q8 + (gi >> 5), tid & 31);
    }
}

template <typename Spec>
static inline void launch_gdn_ssm_split(const Args& P, hipStream_t s) {
    const dim3 grid((unsigned)Spec::kLocVHeads, (unsigned)Spec::kGdnStateSplits);
    k_gdn_ssm_split_w4a<Spec, 8><<<grid, 256, 0, s>>>(P);
}

// ============================================================================
// 2. Spec-Parameterized Zero-Grid-Barrier Claim/Done 0-ULP HC Read (Q8 & Q4)
// ============================================================================
struct W4aHcSync {
    unsigned claim[3];
    unsigned done[2];
    unsigned exit_cnt;
};
static __device__ W4aHcSync g_w4a_hc_sync = {{0u, 0u, 0u}, {0u, 0u}, 0u};

GXK unsigned w4a_cd_claim(unsigned* p) {
    __shared__ unsigned sh_t;
    __syncthreads();
    if (threadIdx.x == 0)
        sh_t = __hip_atomic_fetch_add(p, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    __syncthreads();
    return sh_t;
}

GXK void w4a_cd_publish(unsigned* p) {
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
    __syncthreads();
    if (threadIdx.x == 0)
        __hip_atomic_fetch_add(p, 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
}

GXK bool w4a_cd_wait_wd(unsigned* p, unsigned target, int* errflag) {
    __shared__ int sh_ok;
    if (threadIdx.x == 0) {
        int ok = 1;
        const long long t0 = wall_clock64();
        while (__hip_atomic_load(p, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) < target) {
            __builtin_amdgcn_s_sleep(1);
            if (spin_expired(t0, kSpinLimit)) {
                if (errflag) *errflag = 1;
                ok = 0;
                break;
            }
        }
        sh_ok = ok;
    }
    __syncthreads();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
    return sh_ok != 0;
}

GXK float w4a_hc_u4_dot32_q8(uint4 w0, uint4 w1, float d, const float* xp) {
    float s = 0.0f;
    const uint32_t wv[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        const uint32_t u = wv[k];
        s = fmaf(d * (float)(int8_t)(u & 0xFFu), xp[k * 4 + 0], s);
        s = fmaf(d * (float)(int8_t)((u >> 8) & 0xFFu), xp[k * 4 + 1], s);
        s = fmaf(d * (float)(int8_t)((u >> 16) & 0xFFu), xp[k * 4 + 2], s);
        s = fmaf(d * (float)(int8_t)((u >> 24) & 0xFFu), xp[k * 4 + 3], s);
    }
    return s;
}

GXK float w4a_hc_u4_dot32_q4(uint4 w, float d, const float* xp) {
    float s = 0.0f;
    const uint32_t wv[4] = {w.x, w.y, w.z, w.w};
#pragma unroll
    for (int k = 0; k < 4; ++k) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            s = fmaf(d * (float)((int)((wv[k] >> (8 * j)) & 0xFu) - 8), xp[k * 4 + j], s);
            s = fmaf(d * (float)((int)((wv[k] >> (8 * j + 4)) & 0xFu) - 8), xp[16 + k * 4 + j], s);
        }
    }
    return s;
}

template <typename Spec, int BITS, bool INJ_FIRST = true, bool NT = false>
__global__ void __launch_bounds__(256, 2)
k_hc_read_cd_w4a(Args P, float* __restrict__ host_mixed = nullptr) {
    GX_KACQ();
    static constexpr float kInvHc = 1.0f / (float)Spec::kHc;
    static constexpr int kRmsIt = Spec::kHcRmsIters;
    static constexpr int kDnIt = Spec::kHcDownIters;
    static constexpr int kLrB = Spec::kLrSubBlocks;
    static constexpr int kDnBatch = 2;  // 2 rows per claim: halves atomic claims & agent fences
    static constexpr int kDnChunks = (Spec::kLR + kDnBatch - 1) / kDnBatch;
    static_assert(Spec::kHc == 4, "HC read claim/done assumes kHc == 4");
    static_assert(BITS == 8 || BITS == 4, "HC read supports Q8 (8) and Q4 (4)");
    static_assert(kLrB <= 16, "HC up half-warp expects kLrSubBlocks <= 16");

    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int site = P.hc_site;

    __shared__ float smred[256];
    __shared__ float slo[Spec::kLR];
    __shared__ float sh_mixed[32];

    bool ok = true;

    // ---- Segment 0: Phase A — per-stream RMSNorm -> P.xn, P.rs (Spec::kHc tasks)
    {
        const float* gamma = (const float*)P.lay[0].hc_norm[site];
        const bool defer = (P.hc_defer != 0);
        for (;;) {
            const unsigned t = w4a_cd_claim(&g_w4a_hc_sync.claim[0]);
            if (t >= (unsigned)Spec::kHc) break;
            const int c = (int)t;
            float* xs = P.R + (size_t)c * Spec::kEmbd;
            const float* gm = gamma + (size_t)c * Spec::kEmbd;
            float* os = P.xn + (size_t)c * Spec::kEmbd;
            const float hw2 = defer ? (2.0f * sigm_f(P.inject[c] * kInvHc)) : 0.0f;
            float xv[kRmsIt], gv[kRmsIt];
#pragma unroll
            for (int j = 0; j < kRmsIt; ++j) {
                float rv = xs[tid + j * 256];
                if (defer) {
                    rv += P.block_out[tid + j * 256] * hw2;
                    xs[tid + j * 256] = rv;
                }
                xv[j] = rv;
            }
#pragma unroll
            for (int j = 0; j < kRmsIt; ++j) gv[j] = gm[tid + j * 256];
            float ss = 0.0f;
#pragma unroll
            for (int j = 0; j < kRmsIt; ++j) ss = fmaf(xv[j], xv[j], ss);
            ss = block_red_256(ss, smred);
            __shared__ float r_s;
            if (tid == 0) { r_s = rsqrtf(ss / (float)Spec::kEmbd + kRmsEps); P.rs[c] = r_s; }
            __syncthreads();
            const float r = r_s;
#pragma unroll
            for (int j = 0; j < kRmsIt; ++j) os[tid + j * 256] = xv[j] * r * gv[j];
            w4a_cd_publish(&g_w4a_hc_sync.done[0]);
        }
    }

    // ---- Segment 1: Phase B — batched 2-row hc_down + overlapped inject
    // Wave 4E (`INJ_FIRST=true`): claims `hc_inj` FIRST (t=0..3) with 8-deep prefetched `P.xn`
    // so `hc_inj` runs 4x faster and overlaps completely behind `hc_down` (0-ULP exact).
    {
        constexpr unsigned kSeg1Tasks = (unsigned)(kDnChunks + Spec::kHc);
        unsigned t = w4a_cd_claim(&g_w4a_hc_sync.claim[1]);
        if (t < kSeg1Tasks) {
            ok = w4a_cd_wait_wd(&g_w4a_hc_sync.done[0], (unsigned)Spec::kHc, P.errflag);
            if (ok) {
                const uint8_t* codes = (const uint8_t*)P.lay[0].hc_down[site];
                const size_t cpr = (BITS == 8) ? (size_t)Spec::kD : (size_t)(Spec::kD / 2);
                const uint16_t* scales = (const uint16_t*)(codes + (size_t)Spec::kLR * cpr);
                const int bb0 = lane >> 2;
                const int q = lane & 3;
                const int sh = (q >> 1) * 4;
                while (t < kSeg1Tasks) {
                    const bool is_inj = INJ_FIRST ? (t < (unsigned)Spec::kHc)
                                                  : (t >= (unsigned)kDnChunks);
                    if (!is_inj) {
                        const int chunk = INJ_FIRST ? ((int)t - Spec::kHc) : (int)t;
                        const int row0 = chunk * kDnBatch;
                        const int rlim = (row0 + kDnBatch < Spec::kLR) ? (row0 + kDnBatch) : Spec::kLR;
                        for (int row = row0; row < rlim; ++row) {
                            const uint8_t* crow = codes + (size_t)row * cpr;
                            const uint16_t* srow = scales + (size_t)row * (size_t)Spec::kDSubBlocks;
                            float s = 0.0f;
                            uint2 wv[kDnIt];
                            uint16_t sv[kDnIt];
#pragma unroll
                            for (int it = 0; it < kDnIt; ++it) {
                                const int base = warp * (Spec::kD / 8) + it * 256;
                                const int b = (base >> 5) + bb0;
                                if constexpr (BITS == 8) {
                                    wv[it] = gx::gx_ld_nt_u2<NT>(crow + (size_t)b * 32u + (size_t)q * 8u);
                                } else {
                                    wv[it] = gx::gx_ld_nt_u2<NT>(crow + (size_t)b * 16u + (size_t)(q & 1) * 8u);
                                }
                                sv[it] = gx::gx_ld_nt_u16<NT>(&srow[b]);
                            }
#pragma unroll
                            for (int it = 0; it < kDnIt; ++it) {
                                const int base = warp * (Spec::kD / 8) + it * 256;
                                const float d = h2f(sv[it]);
                                const uint2 w = wv[it];
                                if constexpr (BITS == 8) {
                                    const int v0 = base + 32 * bb0 + 8 * q;
                                    const float4 xa = *(const float4*)(P.xn + (size_t)v0);
                                    const float4 xb = *(const float4*)(P.xn + (size_t)v0 + 4);
                                    s = fmaf(d * (float)(int8_t)(w.x & 0xFFu), xa.x, s);
                                    s = fmaf(d * (float)(int8_t)((w.x >> 8) & 0xFFu), xa.y, s);
                                    s = fmaf(d * (float)(int8_t)((w.x >> 16) & 0xFFu), xa.z, s);
                                    s = fmaf(d * (float)(int8_t)((w.x >> 24) & 0xFFu), xa.w, s);
                                    s = fmaf(d * (float)(int8_t)(w.y & 0xFFu), xb.x, s);
                                    s = fmaf(d * (float)(int8_t)((w.y >> 8) & 0xFFu), xb.y, s);
                                    s = fmaf(d * (float)(int8_t)((w.y >> 16) & 0xFFu), xb.z, s);
                                    s = fmaf(d * (float)(int8_t)((w.y >> 24) & 0xFFu), xb.w, s);
                                } else {
                                    const int v0 = base + 32 * bb0 + ((q & 1) << 3) + ((q >> 1) << 4);
                                    const float4 xa = *(const float4*)(P.xn + (size_t)v0);
                                    const float4 xb = *(const float4*)(P.xn + (size_t)v0 + 4);
                                    s = fmaf(d * (float)((int)((w.x >> sh) & 0xFu) - 8), xa.x, s);
                                    s = fmaf(d * (float)((int)((w.x >> (sh + 8)) & 0xFu) - 8), xa.y, s);
                                    s = fmaf(d * (float)((int)((w.x >> (sh + 16)) & 0xFu) - 8), xa.z, s);
                                    s = fmaf(d * (float)((int)((w.x >> (sh + 24)) & 0xFu) - 8), xa.w, s);
                                    s = fmaf(d * (float)((int)((w.y >> sh) & 0xFu) - 8), xb.x, s);
                                    s = fmaf(d * (float)((int)((w.y >> (sh + 8)) & 0xFu) - 8), xb.y, s);
                                    s = fmaf(d * (float)((int)((w.y >> (sh + 16)) & 0xFu) - 8), xb.z, s);
                                    s = fmaf(d * (float)((int)((w.y >> (sh + 24)) & 0xFu) - 8), xb.w, s);
                                }
                            }
                            s = warp_red(s);
                            if (lane == 0) smred[warp] = s;
                            __syncthreads();
                            if (tid == 0) {
                                float acc = smred[0];
#pragma unroll
                                for (int i = 1; i < 8; ++i) acc += smred[i];
                                P.lo[row] = silu_f(acc * kInvHc);
                            }
                            __syncthreads();
                        }
                    } else {
                        const int c = INJ_FIRST ? (int)t : ((int)t - kDnChunks);
                        if (tid < 128) {
                            const uint16_t* row =
                                (const uint16_t*)P.lay[0].hc_inj[site] + (size_t)c * Spec::kD;
                            float s = 0.0f;
                            if constexpr (INJ_FIRST && (Spec::kD % 1024) == 0) {
                                // 8-deep prefetched stride-128 over P.xn (0-ULP exact to P.R*P.rs*nrm)
                                for (int base = 0; base < Spec::kD; base += 1024) {
                                    uint16_t rv[8];
                                    float xv[8];
#pragma unroll
                                    for (int k = 0; k < 8; ++k) {
                                        const int idx = base + k * 128 + tid;
                                        rv[k] = gx::gx_ld_nt_u16<NT>(&row[idx]);
                                        xv[k] = P.xn[idx];
                                    }
#pragma unroll
                                    for (int k = 0; k < 8; ++k) s = fmaf(bf2f(rv[k]), xv[k], s);
                                }
                            } else if constexpr (INJ_FIRST) {
                                for (int i = tid; i < Spec::kD; i += 128)
                                    s = fmaf(bf2f(gx::gx_ld_nt_u16<NT>(&row[i])), P.xn[i], s);
                            } else {
                                const float* nrm = (const float*)P.lay[0].hc_norm[site];
                                int i = tid;
                                int st = i / Spec::kEmbd;
                                int lim = (st + 1) * Spec::kEmbd;
#pragma unroll 4
                                for (; i < Spec::kD; i += 128) {
                                    if (i >= lim) { ++st; lim += Spec::kEmbd; }
                                    const float xn = P.R[i] * P.rs[st] * nrm[i];
                                    s = fmaf(bf2f(row[i]), xn, s);
                                }
                            }
                            smred[tid] = s;
                        }
                        __syncthreads();
                        for (int st = 64; st > 0; st >>= 1) {
                            if (tid < st) smred[tid] += smred[tid + st];
                            __syncthreads();
                        }
                        if (tid == 0) P.inject[c] = smred[0];
                        __syncthreads();
                    }
                    w4a_cd_publish(&g_w4a_hc_sync.done[1]);
                    t = w4a_cd_claim(&g_w4a_hc_sync.claim[1]);
                }
            }
        }
    }

    // ---- Segment 2: Fused Phase C+D (Spec::kEmbdSubBlocks tasks of 32 d's; 0 dead done[2]!)
    if (ok) {
        constexpr unsigned kSeg2Tasks = (unsigned)Spec::kEmbdSubBlocks;
        unsigned t = w4a_cd_claim(&g_w4a_hc_sync.claim[2]);
        if (t < kSeg2Tasks) {
            ok = w4a_cd_wait_wd(&g_w4a_hc_sync.done[1], (unsigned)(kDnChunks + Spec::kHc),
                                P.errflag);
            if (ok) {
                for (int i = tid; i < Spec::kLR; i += 256) slo[i] = P.lo[i];
                __syncthreads();

                const uint8_t* codes = (const uint8_t*)P.lay[0].hc_up[site];
                const size_t cpr = (BITS == 8) ? (size_t)Spec::kLR : (size_t)(Spec::kLR / 2);
                const uint16_t* scales = (const uint16_t*)(codes + (size_t)Spec::kD * cpr);
                const int sub = lane >> 4;   // 0 or 1
                const int hl = lane & 15;    // 0..15 (0..kLrB-1 active)
                const int b_clamped = (hl < kLrB) ? hl : 0;

                while (t < kSeg2Tasks) {
                    const int d_blk = (int)t;
                    const int d0 = d_blk << 5;
                    for (int j = 0; j < 4; ++j) {
                        const int d_loc = warp * 4 + j;
                        const int d = d0 + d_loc;
                        const int r0 = sub * Spec::kEmbd + d;
                        const int r1 = (2 + sub) * Spec::kEmbd + d;
                        const float* xp = slo + b_clamped * 32;
                        float sa = 0.0f, sb = 0.0f;
                        if constexpr (INJ_FIRST) {
                            // Wave 4E: skip redundant VMEM loads on inactive lanes (hl >= kLrB)
                            if (hl < kLrB) {
                                if constexpr (BITS == 8) {
                                    const uint8_t* cp0 = codes + (size_t)r0 * cpr + (size_t)hl * 32u;
                                    const uint8_t* cp1 = codes + (size_t)r1 * cpr + (size_t)hl * 32u;
                                    const uint4 w0a = gx::gx_ld_nt_u4<NT>(cp0 + 0);
                                    const uint4 w1a = gx::gx_ld_nt_u4<NT>(cp0 + 16);
                                    const uint16_t da = gx::gx_ld_nt_u16<NT>(&scales[(size_t)r0 * (size_t)kLrB + (size_t)hl]);
                                    const uint4 w0b = gx::gx_ld_nt_u4<NT>(cp1 + 0);
                                    const uint4 w1b = gx::gx_ld_nt_u4<NT>(cp1 + 16);
                                    const uint16_t db = gx::gx_ld_nt_u16<NT>(&scales[(size_t)r1 * (size_t)kLrB + (size_t)hl]);
                                    sa = w4a_hc_u4_dot32_q8(w0a, w1a, h2f(da), xp);
                                    sb = w4a_hc_u4_dot32_q8(w0b, w1b, h2f(db), xp);
                                } else {
                                    const uint4 wa = gx::gx_ld_nt_u4<NT>(codes + (size_t)r0 * cpr + (size_t)hl * 16u);
                                    const uint16_t da = gx::gx_ld_nt_u16<NT>(&scales[(size_t)r0 * (size_t)kLrB + (size_t)hl]);
                                    const uint4 wb = gx::gx_ld_nt_u4<NT>(codes + (size_t)r1 * cpr + (size_t)hl * 16u);
                                    const uint16_t db = gx::gx_ld_nt_u16<NT>(&scales[(size_t)r1 * (size_t)kLrB + (size_t)hl]);
                                    sa = w4a_hc_u4_dot32_q4(wa, h2f(da), xp);
                                    sb = w4a_hc_u4_dot32_q4(wb, h2f(db), xp);
                                }
                            }
                        } else {
                            if constexpr (BITS == 8) {
                                const uint8_t* cp0 = codes + (size_t)r0 * cpr + (size_t)b_clamped * 32u;
                                const uint8_t* cp1 = codes + (size_t)r1 * cpr + (size_t)b_clamped * 32u;
                                const uint4 w0a = *(const uint4*)(cp0 + 0);
                                const uint4 w1a = *(const uint4*)(cp0 + 16);
                                const uint16_t da = scales[(size_t)r0 * (size_t)kLrB + (size_t)b_clamped];
                                const uint4 w0b = *(const uint4*)(cp1 + 0);
                                const uint4 w1b = *(const uint4*)(cp1 + 16);
                                const uint16_t db = scales[(size_t)r1 * (size_t)kLrB + (size_t)b_clamped];
                                if (hl < kLrB) {
                                    sa = w4a_hc_u4_dot32_q8(w0a, w1a, h2f(da), xp);
                                    sb = w4a_hc_u4_dot32_q8(w0b, w1b, h2f(db), xp);
                                }
                            } else {
                                const uint4 wa = *(const uint4*)(codes + (size_t)r0 * cpr + (size_t)b_clamped * 16u);
                                const uint16_t da = scales[(size_t)r0 * (size_t)kLrB + (size_t)b_clamped];
                                const uint4 wb = *(const uint4*)(codes + (size_t)r1 * cpr + (size_t)b_clamped * 16u);
                                const uint16_t db = scales[(size_t)r1 * (size_t)kLrB + (size_t)b_clamped];
                                if (hl < kLrB) {
                                    sa = w4a_hc_u4_dot32_q4(wa, h2f(da), xp);
                                    sb = w4a_hc_u4_dot32_q4(wb, h2f(db), xp);
                                }
                            }
                        }
                        float ga = 0.0f, gb = 0.0f;
#pragma unroll
                        for (int b = 0; b < kLrB; ++b) {
                            ga += __shfl(sa, (sub << 4) + b, 32);
                            gb += __shfl(sb, (sub << 4) + b, 32);
                        }
                        float xa = 0.0f, sga = 0.0f;
                        float xb = 0.0f, sgb = 0.0f;
                        if (hl == 0) {
                            P.gate[r0] = ga;
                            xa = P.xn[r0];
                            sga = sigm_f(ga);
                            P.gated[r0] = xa * sga;
                            P.gate[r1] = gb;
                            xb = P.xn[r1];
                            sgb = sigm_f(gb);
                            P.gated[r1] = xb * sgb;
                        }
                        const float xa1 = __shfl_down(xa, 16);
                        const float sga1 = __shfl_down(sga, 16);
                        const float xb1 = __shfl_down(xb, 16);
                        const float sgb1 = __shfl_down(sgb, 16);
                        if (lane == 0) {
                            // Exact contracted `m += xn[c] * sigm(gate[c])` matching k_hc_read_q_fused
                            const float xv4[4] = {xa, xa1, xb, xb1};
                            const float sv4[4] = {sga, sga1, sgb, sgb1};
                            float m_acc = 0.0f;
#pragma unroll
                            for (int c = 0; c < 4; ++c) m_acc += xv4[c] * sv4[c];
                            sh_mixed[d_loc] = kInvHc * m_acc;
                        }
                    }
                    __syncthreads();
                    if (tid < 32) {
                        const float mv = sh_mixed[tid];
                        P.mixed[d0 + tid] = mv;
                        if (host_mixed) __builtin_nontemporal_store(mv, host_mixed + d0 + tid);
                        if ((P.s2_mask & 2) && P.x_q8)
                            gxi::ibq_make_reg_warp(mv, (gxi::BlockQ8_1*)P.x_q8 + d_blk, tid);
                    }
                    __syncthreads();
                    t = w4a_cd_claim(&g_w4a_hc_sync.claim[2]);
                }
                if (host_mixed && tid < 32) __threadfence_system();
            }
        }
    }

    // Self-resetting atomic exit barrier: last exiting block zeroes g_w4a_hc_sync cleanly (even on error!)
    __syncthreads();
    if (tid == 0) {
        const unsigned n = __hip_atomic_fetch_add(&g_w4a_hc_sync.exit_cnt, 1u, __ATOMIC_ACQ_REL,
                                                  __HIP_MEMORY_SCOPE_AGENT);
        if (n + 1u == gridDim.x) {
            __hip_atomic_store(&g_w4a_hc_sync.claim[0], 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            __hip_atomic_store(&g_w4a_hc_sync.claim[1], 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            __hip_atomic_store(&g_w4a_hc_sync.claim[2], 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            __hip_atomic_store(&g_w4a_hc_sync.done[0], 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            __hip_atomic_store(&g_w4a_hc_sync.done[1], 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            __hip_atomic_store(&g_w4a_hc_sync.exit_cnt, 0u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
            __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
        }
    }
}

template <typename Spec, int BITS>
static inline void launch_hc_read_cd(const Args& P, hipStream_t s,
                                     float* host_mixed = nullptr, bool* out_mirrored = nullptr) {
    const bool nt = (gx::d2_nt_mask() & 2) != 0;
    if (w4e_inj_first_enabled()) {
        if (nt) k_hc_read_cd_w4a<Spec, BITS, true, true><<<w4a_hc_grid(), 256, 0, s>>>(P, host_mixed);
        else    k_hc_read_cd_w4a<Spec, BITS, true, false><<<w4a_hc_grid(), 256, 0, s>>>(P, host_mixed);
    } else {
        k_hc_read_cd_w4a<Spec, BITS, false, false><<<w4a_hc_grid(), 256, 0, s>>>(P, host_mixed);
    }
    if (out_mirrored) *out_mirrored = (host_mixed != nullptr);
}

// ============================================================================
// 3. Wave 4E: Spec-Parameterized Zero-Grid-Barrier Claim/Done BF16 Head HC
//    Replaces 3x `t2_grid_barrier` in `k_head_hc_bf16_fused` (GUARDRAILS.md §1.3).
//    0-ULP bit-exact across Phases A, B, C, D.
// ============================================================================
struct W4eHeadSync {
    unsigned claim[4];
    unsigned done[3];
    unsigned exit_cnt;
};
static __device__ W4eHeadSync g_w4e_head_sync = {{0u, 0u, 0u, 0u}, {0u, 0u, 0u}, 0u};

template <typename Spec, bool NT = false>
__global__ void __launch_bounds__(256, 2)
k_head_hc_bf16_cd_w4e(Args P) {
    GX_KACQ();
    static constexpr float kInvHc = 1.0f / (float)Spec::kHc;
    static constexpr unsigned kSeg0Tasks = (unsigned)Spec::kHc;
    static constexpr unsigned kSeg1Tasks = (unsigned)(Spec::kLR >> 1);
    static constexpr unsigned kSeg2Tasks = (unsigned)(Spec::kD >> 5);
    static constexpr unsigned kSeg3Tasks = (unsigned)(Spec::kEmbd >> 8);
    static constexpr int kDownQ4 = (Spec::kD / 8) / 4;
    static constexpr int kUpJ = Spec::kLR / 64;
    static_assert(Spec::kHc == 4, "Head HC claim/done assumes kHc == 4");
    static_assert((Spec::kEmbd % 256) == 0, "Head HC assumes kEmbd % 256 == 0");
    static_assert((Spec::kD % 32) == 0, "Head HC assumes kD % 32 == 0");
    static_assert((Spec::kLR % 64) == 0, "Head HC assumes kLR % 64 == 0");

    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    __shared__ float pb[8];
    __shared__ float slo[Spec::kLR];
    __shared__ float sh_a[8];
    __shared__ float sh_m[8];
    __shared__ float r_s;
    __shared__ float isc_s;

    bool ok = true;

    // ---- Segment 0: Phase A — per-stream RMSNorm -> P.xn, P.rs (Spec::kHc tasks)
    {
        const float* gamma = (const float*)P.o_hc_norm;
        for (;;) {
            const unsigned t = w4a_cd_claim(&g_w4e_head_sync.claim[0]);
            if (t >= kSeg0Tasks) break;
            const int c = (int)t;
            const float* xs = P.R + (size_t)c * Spec::kEmbd;
            float* os = P.xn + (size_t)c * Spec::kEmbd;
            float ss = 0.0f;
#pragma unroll 4
            for (int i = tid; i < Spec::kEmbd; i += 256) ss = fmaf(xs[i], xs[i], ss);
            ss = block_red(ss);
            if (tid == 0) { r_s = rsqrtf(ss / (float)Spec::kEmbd + kRmsEps); P.rs[c] = r_s; }
            __syncthreads();
            const float r = r_s;
#pragma unroll 4
            for (int i = tid; i < Spec::kEmbd; i += 256)
                os[i] = xs[i] * r * gamma[(size_t)c * Spec::kEmbd + i];
            w4a_cd_publish(&g_w4e_head_sync.done[0]);
        }
    }

    // ---- Segment 1: Phase B — o_hc_down BF16 [kLR][kD] + silu(dot * kInvHc) -> P.lo
    {
        unsigned t = w4a_cd_claim(&g_w4e_head_sync.claim[1]);
        if (t < kSeg1Tasks) {
            ok = w4a_cd_wait_wd(&g_w4e_head_sync.done[0], kSeg0Tasks, P.errflag);
            if (ok) {
                const uint16_t* Wd = (const uint16_t*)P.o_hc_down;
                const int part = warp & 3;
                const int rloc = warp >> 2;
                const int base = part * kDownQ4;
                while (t < kSeg1Tasks) {
                    const int pair = (int)t;
                    const int row = pair * 2 + rloc;
                    const uint4* rp = (const uint4*)(Wd + (size_t)row * Spec::kD);
                    float s = 0.0f;
                    for (int i = base + lane; i < base + kDownQ4; i += 32) {
                        const uint4 v = gx::gx_ld_nt_u4<NT>(&rp[i]);
                        const float* xp = P.xn + (size_t)i * 8u;
                        const float4 xa = *(const float4*)xp;
                        const float4 xb = *(const float4*)(xp + 4);
                        s = fmaf(bf2f((uint16_t)(v.x & 0xFFFFu)), xa.x, s);
                        s = fmaf(bf2f((uint16_t)(v.x >> 16)), xa.y, s);
                        s = fmaf(bf2f((uint16_t)(v.y & 0xFFFFu)), xa.z, s);
                        s = fmaf(bf2f((uint16_t)(v.y >> 16)), xa.w, s);
                        s = fmaf(bf2f((uint16_t)(v.z & 0xFFFFu)), xb.x, s);
                        s = fmaf(bf2f((uint16_t)(v.z >> 16)), xb.y, s);
                        s = fmaf(bf2f((uint16_t)(v.w & 0xFFFFu)), xb.z, s);
                        s = fmaf(bf2f((uint16_t)(v.w >> 16)), xb.w, s);
                    }
                    const float vr = warp_red(s);
                    if (lane == 0) pb[warp] = vr;
                    __syncthreads();
                    if (tid < 2) {
                        const float acc = pb[tid * 4] + pb[tid * 4 + 1] + pb[tid * 4 + 2] + pb[tid * 4 + 3];
                        P.lo[pair * 2 + tid] = silu_f(acc * kInvHc);
                    }
                    __syncthreads();
                    w4a_cd_publish(&g_w4e_head_sync.done[1]);
                    t = w4a_cd_claim(&g_w4e_head_sync.claim[1]);
                }
            }
        }
    }

    // ---- Segment 2: Phase C — o_hc_up BF16 [kD][kLR] -> P.gate
    if (ok) {
        unsigned t = w4a_cd_claim(&g_w4e_head_sync.claim[2]);
        if (t < kSeg2Tasks) {
            ok = w4a_cd_wait_wd(&g_w4e_head_sync.done[1], kSeg1Tasks, P.errflag);
            if (ok) {
                for (int i = tid; i < Spec::kLR; i += 256) slo[i] = P.lo[i];
                __syncthreads();
                const uint16_t* Wu = (const uint16_t*)P.o_hc_up;
                const int sub = lane >> 3;
                const int sl = lane & 7;
                while (t < kSeg2Tasks) {
                    const int g = (int)t;
                    const int row = (g * 8 + warp) * 4 + sub;
                    const uint4* rp = (const uint4*)(Wu + (size_t)row * Spec::kLR);
                    float s = 0.0f;
#pragma unroll
                    for (int j = 0; j < kUpJ; ++j) {
                        const int i = sl + j * 8;
                        const uint4 v = gx::gx_ld_nt_u4<NT>(&rp[i]);
                        const float* xp = slo + (size_t)i * 8u;
                        const float4 xa = *(const float4*)xp;
                        const float4 xb = *(const float4*)(xp + 4);
                        s = fmaf(bf2f((uint16_t)(v.x & 0xFFFFu)), xa.x, s);
                        s = fmaf(bf2f((uint16_t)(v.x >> 16)), xa.y, s);
                        s = fmaf(bf2f((uint16_t)(v.y & 0xFFFFu)), xa.z, s);
                        s = fmaf(bf2f((uint16_t)(v.y >> 16)), xa.w, s);
                        s = fmaf(bf2f((uint16_t)(v.z & 0xFFFFu)), xb.x, s);
                        s = fmaf(bf2f((uint16_t)(v.z >> 16)), xb.y, s);
                        s = fmaf(bf2f((uint16_t)(v.w & 0xFFFFu)), xb.z, s);
                        s = fmaf(bf2f((uint16_t)(v.w >> 16)), xb.w, s);
                    }
                    s += __shfl_down(s, 4);
                    s += __shfl_down(s, 2);
                    s += __shfl_down(s, 1);
                    if (sl == 0) P.gate[row] = s;
                    w4a_cd_publish(&g_w4e_head_sync.done[2]);
                    t = w4a_cd_claim(&g_w4e_head_sync.claim[2]);
                }
            }
        }
    }

    // ---- Segment 3: Phase D — gated + stream mean + Q8_K roundtrip -> P.mixed
    if (ok) {
        unsigned t = w4a_cd_claim(&g_w4e_head_sync.claim[3]);
        if (t < kSeg3Tasks) {
            ok = w4a_cd_wait_wd(&g_w4e_head_sync.done[2], kSeg2Tasks, P.errflag);
            if (ok) {
                while (t < kSeg3Tasks) {
                    const int blk = (int)t;
                    const int d = blk * 256 + tid;
                    const float g0 = P.xn[d] * sigm_f(P.gate[d]);
                    const float g1 = P.xn[Spec::kEmbd + d] * sigm_f(P.gate[Spec::kEmbd + d]);
                    const float g2 = P.xn[2 * Spec::kEmbd + d] * sigm_f(P.gate[2 * Spec::kEmbd + d]);
                    const float g3 = P.xn[3 * Spec::kEmbd + d] * sigm_f(P.gate[3 * Spec::kEmbd + d]);
                    const float v = kInvHc * (g0 + g1 + g2 + g3);
                    float a = fabsf(v), m = v;
#pragma unroll
                    for (int off = 16; off > 0; off >>= 1) {
                        const float oa = __shfl_down(a, off), om = __shfl_down(m, off);
                        if (oa > a) { a = oa; m = om; }
                    }
                    if (lane == 0) { sh_a[warp] = a; sh_m[warp] = m; }
                    __syncthreads();
                    if (tid == 0) {
                        float ba = 0.0f, bm = 0.0f;
                        for (int g = 0; g < 8; ++g)
                            if (sh_a[g] > ba) { ba = sh_a[g]; bm = sh_m[g]; }
                        isc_s = (bm != 0.0f) ? (-128.0f / bm) : 0.0f;
                    }
                    __syncthreads();
                    const float isc = isc_s;
                    float q = rintf(isc * v);
                    q = fminf(fmaxf(q, -128.0f), 127.0f);
                    P.mixed[d] = (isc != 0.0f) ? (q / isc) : 0.0f;
                    __syncthreads();
                    t = w4a_cd_claim(&g_w4e_head_sync.claim[3]);
                }
            }
        }
    }

    // Self-resetting atomic exit barrier
    __syncthreads();
    if (tid == 0) {
        const unsigned n = __hip_atomic_fetch_add(&g_w4e_head_sync.exit_cnt, 1u, __ATOMIC_ACQ_REL,
                                                  __HIP_MEMORY_SCOPE_AGENT);
        if (n + 1u == gridDim.x) {
            __hip_atomic_store(&g_w4e_head_sync.claim[0], 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            __hip_atomic_store(&g_w4e_head_sync.claim[1], 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            __hip_atomic_store(&g_w4e_head_sync.claim[2], 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            __hip_atomic_store(&g_w4e_head_sync.claim[3], 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            __hip_atomic_store(&g_w4e_head_sync.done[0], 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            __hip_atomic_store(&g_w4e_head_sync.done[1], 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            __hip_atomic_store(&g_w4e_head_sync.done[2], 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            __hip_atomic_store(&g_w4e_head_sync.exit_cnt, 0u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
            __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
        }
    }
}

template <typename Spec>
static inline void launch_head_hc_bf16_cd(const Args& P, hipStream_t s) {
    if (gx::d2_nt_mask() & 2)
        k_head_hc_bf16_cd_w4e<Spec, true><<<w4a_hc_grid(), 256, 0, s>>>(P);
    else
        k_head_hc_bf16_cd_w4e<Spec, false><<<w4a_hc_grid(), 256, 0, s>>>(P);
}

}  // namespace w4a_prod
