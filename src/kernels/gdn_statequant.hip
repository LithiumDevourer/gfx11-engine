// src/kernels/gdn_statequant.hip — Phase 4 Wave 4D: Calibration-Free StateQuant INT8 g16 + BDR GDN
//
// Standing Rule #6 (`src/common/model_spec.hpp`): 100% parameterized on `Spec::*`
// (`gx::ActiveSpec`); zero hardcoded QFN dims.
//
// Included inside `namespace gx::tp2` at the end of `src/kernels/tp2_tier2_t1.hip`.
//
// Architecture (arXiv:2610.15709 BDR + StateQuant symmetric INT8 per-key-group g=16):
//   - State layout per GDN layer per card:
//       ssm_q8: [Spec::kLocVHeads][8_grp][4_u32][128_col] (packed 4 int8 key rows per u32 ->
//               4 coalesced 128B global transactions across 32 lanes per warp!)
//       ssm_sc: [Spec::kLocVHeads][8_grp][128_col] uint16_t (fp16 scale per 16-key group)
//     Total: 18.0 KB/head = 15.19 MiB active (20.25 MiB 48L) vs 54.0 MiB active (72.0 MiB 48L) FP32
//     -> 3.56x smaller state, frees 38.8 MiB of 96 MiB MALL AND saves 50.25 MiB VRAM/card!
//   - Branchless BDR (Eq. 9, default eps_B = 0.30f; override via `GX_GDN_BDR_EPS`, `<=0` = RTN):
//     uses exact decayed state `s_dec = g * sr[r]` and update `d_upd = sk[r] * delta` in registers.
//   - Wired consistently in BOTH prefill (chunk-boundary F32<->I8 around FlashQLA/reg96,
//     GUARDRAILS.md §3.5) AND T=1 / batched T=2..8 decode!
//   - Probe-verified (`probe_statequant_gdn`): 89 VGPR, 2,572 B LDS, 0 spills, 0 priv,
//     1,000-step multi-regime drift cos = 0.99957, 1.32x faster than Wave 4A FP32 split96!
#pragma once

namespace sq_gdn {

static inline float gdn_i8_bdr_eps() {
    static const float v = []() {
        const char* e = std::getenv("GX_GDN_BDR_EPS");
        return (e && *e) ? (float)std::atof(e) : 0.30f;
    }();
    return v;
}

template <typename Spec>
struct SqLayout {
    static constexpr int kHD = Spec::kGdnHeadDim;
    static constexpr int kGrps = kHD / 16;                               // 8
    static constexpr size_t kQ8LayerU32 = (size_t)Spec::kLocVHeads * (size_t)kGrps * 4u * (size_t)kHD;
    static constexpr size_t kScLayerU16 = (size_t)Spec::kLocVHeads * (size_t)kGrps * (size_t)kHD;
    static constexpr size_t kF32LayerElems = (size_t)Spec::kLocVHeads * (size_t)kHD * (size_t)kHD;
};

GXK uint16_t sq_f2h(float x) {
    __half h = __float2half(x);
    return *reinterpret_cast<const uint16_t*>(&h);
}

GXK uint32_t sq_pack4_i8(int q0, int q1, int q2, int q3) {
    return ((uint32_t)(uint8_t)(int8_t)q0) |
           (((uint32_t)(uint8_t)(int8_t)q1) << 8) |
           (((uint32_t)(uint8_t)(int8_t)q2) << 16) |
           (((uint32_t)(uint8_t)(int8_t)q3) << 24);
}

static __device__ unsigned g_sq_gdn_done[gx::kMaxLocVHeads];

// ============================================================================
// 1. Prefill chunk-boundary converters (FP32 <-> StateQuant INT8 g16)
// ============================================================================
template <typename Spec>
__global__ void k_gdn_f32_to_i8_g16_w4d(const float* __restrict__ S_f32,
                                        uint32_t* __restrict__ S_q8,
                                        uint16_t* __restrict__ S_sc) {
    GX_KACQ();
    static constexpr int HD = Spec::kGdnHeadDim;
    static constexpr int NW = 8;
    static constexpr int RN = HD / NW;  // 16
    const int lv = (int)blockIdx.x;
    const int split = (int)blockIdx.y;
    const int tid = (int)threadIdx.x;
    const int wp = tid >> 5;
    const int lane = tid & 31;
    const int col = split * 32 + lane;
    const int r0 = wp * RN;

    const float* S = S_f32 + (size_t)lv * (size_t)HD * (size_t)HD;
    float sv[RN];
    float amax = 0.0f;
#pragma unroll
    for (int r = 0; r < RN; ++r) {
        sv[r] = S[(size_t)(r0 + r) * (size_t)HD + col];
        amax = fmaxf(amax, fabsf(sv[r]));
    }
    const uint16_t sc_h = sq_f2h(fmaxf(amax, 1e-8f) * (1.0f / 127.0f));
    const float sc = h2f(sc_h);
    const float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
    int qi[RN];
#pragma unroll
    for (int r = 0; r < RN; ++r) {
        float qf = rintf(sv[r] * inv);
        qi[r] = (int)fminf(fmaxf(qf, -127.0f), 127.0f);
    }
    uint32_t* Sq = S_q8 + ((size_t)lv * NW + (size_t)wp) * (4u * (size_t)HD);
    uint16_t* Ss = S_sc + ((size_t)lv * NW + (size_t)wp) * (size_t)HD;
    Ss[col] = sc_h;
    Sq[0 * HD + col] = sq_pack4_i8(qi[0], qi[1], qi[2], qi[3]);
    Sq[1 * HD + col] = sq_pack4_i8(qi[4], qi[5], qi[6], qi[7]);
    Sq[2 * HD + col] = sq_pack4_i8(qi[8], qi[9], qi[10], qi[11]);
    Sq[3 * HD + col] = sq_pack4_i8(qi[12], qi[13], qi[14], qi[15]);
}

template <typename Spec>
__global__ void k_gdn_i8_g16_to_f32_w4d(const uint32_t* __restrict__ S_q8,
                                        const uint16_t* __restrict__ S_sc,
                                        float* __restrict__ S_f32) {
    GX_KACQ();
    static constexpr int HD = Spec::kGdnHeadDim;
    static constexpr int NW = 8;
    static constexpr int RN = HD / NW;  // 16
    const int lv = (int)blockIdx.x;
    const int split = (int)blockIdx.y;
    const int tid = (int)threadIdx.x;
    const int wp = tid >> 5;
    const int lane = tid & 31;
    const int col = split * 32 + lane;
    const int r0 = wp * RN;

    const uint32_t* Sq = S_q8 + ((size_t)lv * NW + (size_t)wp) * (4u * (size_t)HD);
    const uint16_t* Ss = S_sc + ((size_t)lv * NW + (size_t)wp) * (size_t)HD;
    const float sc = h2f(Ss[col]);
    float* S = S_f32 + (size_t)lv * (size_t)HD * (size_t)HD;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const uint32_t u = Sq[k * HD + col];
        S[(size_t)(r0 + 4 * k + 0) * (size_t)HD + col] = sc * (float)(int8_t)(u & 0xFFu);
        S[(size_t)(r0 + 4 * k + 1) * (size_t)HD + col] = sc * (float)(int8_t)((u >> 8) & 0xFFu);
        S[(size_t)(r0 + 4 * k + 2) * (size_t)HD + col] = sc * (float)(int8_t)((u >> 16) & 0xFFu);
        S[(size_t)(r0 + 4 * k + 3) * (size_t)HD + col] = sc * (float)(int8_t)((u >> 24) & 0xFFu);
    }
}

template <typename Spec>
static inline void launch_f32_to_i8(const float* s_f32, uint32_t* s_q8, uint16_t* s_sc,
                                    hipStream_t s) {
    const dim3 grid((unsigned)Spec::kLocVHeads, (unsigned)Spec::kGdnStateSplits);
    k_gdn_f32_to_i8_g16_w4d<Spec><<<grid, 256, 0, s>>>(s_f32, s_q8, s_sc);
}

template <typename Spec>
static inline void launch_i8_to_f32(const uint32_t* s_q8, const uint16_t* s_sc, float* s_f32,
                                    hipStream_t s) {
    const dim3 grid((unsigned)Spec::kLocVHeads, (unsigned)Spec::kGdnStateSplits);
    k_gdn_i8_g16_to_f32_w4d<Spec><<<grid, 256, 0, s>>>(s_q8, s_sc, s_f32);
}

// ============================================================================
// 2. T=1 Decode StateQuant INT8 g16 + Branchless BDR Kernel (96 blocks x 256 thr)
// ============================================================================
template <typename Spec>
__global__ void __launch_bounds__(256, 2)
k_gdn_i8_g16_bdr_w4d(Args P, float eps_B) {
    GX_KACQ();
    static constexpr int HD = Spec::kGdnHeadDim;
    static constexpr int NW = 8;
    static constexpr int RN = HD / NW;  // 16 == group size
    static constexpr int kKOff = Spec::kLocQkHeads * HD;
    static constexpr int kVOff = 2 * Spec::kLocQkHeads * HD;
    static constexpr unsigned kLastSplit = (unsigned)(Spec::kGdnStateSplits - 1);
    static_assert(Spec::kLocVHeads <= gx::kMaxLocVHeads, "g_sq_gdn_done ceiling exceeded");

    const int lv = (int)blockIdx.x;
    const int split = (int)blockIdx.y;
    const int lqh = lv % Spec::kLocQkHeads;
    const int tid = (int)threadIdx.x;
    const int wp = tid >> 5;
    const int lane = tid & 31;
    const int col = split * 32 + lane;
    const int r0 = wp * RN;

    // Issue ALL 4 coalesced uint32 loads + 1 fp16 scale BEFORE sk/sq/alpha/beta!
    uint32_t* Sq = P.ssm_q8 + ((size_t)lv * NW + (size_t)wp) * (4u * (size_t)HD);
    uint16_t* Ss = P.ssm_sc + ((size_t)lv * NW + (size_t)wp) * (size_t)HD;
    const uint32_t q0 = Sq[0 * HD + col];
    const uint32_t q1 = Sq[1 * HD + col];
    const uint32_t q2 = Sq[2 * HD + col];
    const uint32_t q3 = Sq[3 * HD + col];
    const uint16_t sc_bits = Ss[col];

    __shared__ float sk[HD];
    __shared__ float sq[HD];
    __shared__ float sb2[2];
    __shared__ float smred[HD];
    __shared__ float sh_part[NW][32];

    if (tid < HD) {
        sk[tid] = P.y[kKOff + (size_t)lqh * HD + tid];
        sq[tid] = P.y[(size_t)lqh * HD + tid];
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
        const uint16_t* arow = (const uint16_t*)P.lay[0].alpha + (size_t)lv * Spec::kEmbd;
        const uint16_t* brow = (const uint16_t*)P.lay[0].beta + (size_t)lv * Spec::kEmbd;
        for (int it = 0; it < Spec::kGdnAbIters4; ++it) {
            const int i = it * (4 * HD) + tid;
            sa = fmaf(bf2f(arow[i + 0 * HD]), P.mixed[i + 0 * HD], sa);
            sb = fmaf(bf2f(brow[i + 0 * HD]), P.mixed[i + 0 * HD], sb);
            sa = fmaf(bf2f(arow[i + 1 * HD]), P.mixed[i + 1 * HD], sa);
            sb = fmaf(bf2f(brow[i + 1 * HD]), P.mixed[i + 1 * HD], sb);
            sa = fmaf(bf2f(arow[i + 2 * HD]), P.mixed[i + 2 * HD], sa);
            sb = fmaf(bf2f(brow[i + 2 * HD]), P.mixed[i + 2 * HD], sb);
            sa = fmaf(bf2f(arow[i + 3 * HD]), P.mixed[i + 3 * HD], sa);
            sb = fmaf(bf2f(brow[i + 3 * HD]), P.mixed[i + 3 * HD], sb);
        }
    }
    sa = w4a_prod::block_red_128(sa, smred);
    __syncthreads();
    sb = w4a_prod::block_red_128(sb, smred);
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

    const float sc_old = h2f(sc_bits);
    const uint32_t qw[4] = {q0, q1, q2, q3};
    float sr[RN];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const uint32_t u = qw[k];
        sr[4 * k + 0] = sc_old * (float)(int8_t)(u & 0xFFu);
        sr[4 * k + 1] = sc_old * (float)(int8_t)((u >> 8) & 0xFFu);
        sr[4 * k + 2] = sc_old * (float)(int8_t)((u >> 16) & 0xFFu);
        sr[4 * k + 3] = sc_old * (float)(int8_t)((u >> 24) & 0xFFu);
    }

    float kvw = 0.0f;
#pragma unroll
    for (int r = 0; r < RN; ++r) kvw = fmaf(sr[r], sk[r0 + r], kvw);
    sh_part[wp][lane] = kvw;
    __syncthreads();
    float kv = 0.0f;
#pragma unroll
    for (int w = 0; w < NW; ++w) kv += sh_part[w][lane];

    const float delta = (P.y[kVOff + (size_t)lv * HD + col] - g * kv) * beta;

    float sv[RN];
    float amax = 0.0f;
#pragma unroll
    for (int r = 0; r < RN; ++r) {
        const float v = fmaf(g, sr[r], sk[r0 + r] * delta);
        sv[r] = v;
        amax = fmaxf(amax, fabsf(v));
    }
    const uint16_t sc_new_h = sq_f2h(fmaxf(amax, 1e-8f) * (1.0f / 127.0f));
    const float sc_new = h2f(sc_new_h);
    const float inv = (sc_new > 0.0f) ? (1.0f / sc_new) : 0.0f;
    const float thr_bdr = eps_B * sc_new;
    const bool use_bdr = (eps_B > 0.0f);

    int qi[RN];
    float ow = 0.0f;
#pragma unroll
    for (int r = 0; r < RN; ++r) {
        float qf = rintf(sv[r] * inv);
        qf = fminf(fmaxf(qf, -127.0f), 127.0f);
        if (use_bdr) {
            const float s_dec = g * sr[r];
            const float d_upd = sk[r0 + r] * delta;
            const float deq = qf * sc_new;
            const bool rev = ((deq - s_dec) * d_upd) < 0.0f;
            const bool big = fabsf(d_upd) > thr_bdr;
            const float nq = qf + ((d_upd > 0.0f) ? 1.0f : -1.0f);
            if (rev && big && nq >= -127.0f && nq <= 127.0f) qf = nq;
        }
        qi[r] = (int)qf;
        ow = fmaf(sv[r], sq[r0 + r], ow);
    }

    Ss[col] = sc_new_h;
    Sq[0 * HD + col] = sq_pack4_i8(qi[0], qi[1], qi[2], qi[3]);
    Sq[1 * HD + col] = sq_pack4_i8(qi[4], qi[5], qi[6], qi[7]);
    Sq[2 * HD + col] = sq_pack4_i8(qi[8], qi[9], qi[10], qi[11]);
    Sq[3 * HD + col] = sq_pack4_i8(qi[12], qi[13], qi[14], qi[15]);

    __syncthreads();
    sh_part[wp][lane] = ow;
    __syncthreads();
    if (wp == 0) {
        float o = 0.0f;
#pragma unroll
        for (int w = 0; w < NW; ++w) o += sh_part[w][lane];
        P.ssm_o[lv * HD + col] = o * rsqrtf((float)HD);
    }
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
    __syncthreads();
    __shared__ int sh_last;
    if (tid == 0) {
        const unsigned prev = __hip_atomic_fetch_add(&g_sq_gdn_done[lv], 1u, __ATOMIC_ACQ_REL,
                                                     __HIP_MEMORY_SCOPE_AGENT);
        const int is_last = (prev == kLastSplit) ? 1 : 0;
        if (is_last)
            __hip_atomic_store(&g_sq_gdn_done[lv], 0u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
        sh_last = is_last;
    }
    __syncthreads();
    if (!sh_last) return;
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");

    const float ov = (tid < HD) ? P.ssm_o[lv * HD + tid] : 0.0f;
    const float ss = w4a_prod::block_red_128((tid < HD) ? (ov * ov) : 0.0f, smred);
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
static inline void launch_gdn_i8_bdr(const Args& P, hipStream_t s) {
    const dim3 grid((unsigned)Spec::kLocVHeads, (unsigned)Spec::kGdnStateSplits);
    k_gdn_i8_g16_bdr_w4d<Spec><<<grid, 256, 0, s>>>(P, gdn_i8_bdr_eps());
}

// ============================================================================
// 3. Batched T=1..8 Register-Resident StateQuant INT8 GDN (for verify + rollback)
//    WRITE_I8 == false: lazy verify (reads I8 ONCE, runs T tokens in FP32 regs, no state write)
//    WRITE_I8 == true : rollback/in-place (reads I8 ONCE, runs T tokens in FP32 regs, BDR writes I8)
// ============================================================================
template <typename Spec, bool WRITE_I8>
__global__ void __launch_bounds__(256, 2)
k_gdn_i8_g16_b_w4d(Args P, int T, const float* __restrict__ mixed_t,
                   const float* __restrict__ z_t, const float* __restrict__ y_t,
                   float* __restrict__ ssm_o_t, float* __restrict__ bo_t,
                   uint32_t* __restrict__ s_q8, uint16_t* __restrict__ s_sc, float eps_B) {
    GX_KACQ();
    static constexpr int HD = Spec::kGdnHeadDim;
    static constexpr int NW = 8;
    static constexpr int RN = HD / NW;  // 16 == group size
    static constexpr int kKOff = Spec::kLocQkHeads * HD;
    static constexpr int kVOff = 2 * Spec::kLocQkHeads * HD;
    static constexpr unsigned kLastSplit = (unsigned)(Spec::kGdnStateSplits - 1);
    static_assert(Spec::kLocVHeads <= gx::kMaxLocVHeads, "g_sq_gdn_done ceiling exceeded");

    const int lv = (int)blockIdx.x;
    const int split = (int)blockIdx.y;
    const int lqh = lv % Spec::kLocQkHeads;
    const int tid = (int)threadIdx.x;
    const int wp = tid >> 5;
    const int lane = tid & 31;
    const int col = split * 32 + lane;
    const int r0 = wp * RN;

    uint32_t* Sq = s_q8 + ((size_t)lv * NW + (size_t)wp) * (4u * (size_t)HD);
    uint16_t* Ss = s_sc + ((size_t)lv * NW + (size_t)wp) * (size_t)HD;
    const float sc_old = h2f(Ss[col]);
    const uint32_t qw[4] = {Sq[0 * HD + col], Sq[1 * HD + col], Sq[2 * HD + col], Sq[3 * HD + col]};
    float sr[RN];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const uint32_t u = qw[k];
        sr[4 * k + 0] = sc_old * (float)(int8_t)(u & 0xFFu);
        sr[4 * k + 1] = sc_old * (float)(int8_t)((u >> 8) & 0xFFu);
        sr[4 * k + 2] = sc_old * (float)(int8_t)((u >> 16) & 0xFFu);
        sr[4 * k + 3] = sc_old * (float)(int8_t)((u >> 24) & 0xFFu);
    }

    __shared__ float sk[HD];
    __shared__ float sq[HD];
    __shared__ float sb2[2];
    __shared__ float smred[HD];
    __shared__ float sh_part[NW][32];

    const uint16_t* arow = (const uint16_t*)P.lay[0].alpha + (size_t)lv * Spec::kEmbd;
    const uint16_t* brow = (const uint16_t*)P.lay[0].beta + (size_t)lv * Spec::kEmbd;
    const float* av = (const float*)P.lay[0].ssm_a;
    const float* dv = (const float*)P.lay[0].dt;
    const float* vh = (const float*)P.lay[0].ssm_norm;

    float g_acc = 1.0f;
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
        g_acc *= g;

        float kvw = 0.0f;
#pragma unroll
        for (int r = 0; r < RN; ++r) kvw = fmaf(sr[r], sk[r0 + r], kvw);
        sh_part[wp][lane] = kvw;
        __syncthreads();
        float kv = 0.0f;
#pragma unroll
        for (int w = 0; w < NW; ++w) kv += sh_part[w][lane];

        const float delta = (yt[kVOff + (size_t)lv * HD + col] - g * kv) * beta;
        float ow = 0.0f;
#pragma unroll
        for (int r = 0; r < RN; ++r) {
            sr[r] = fmaf(g, sr[r], sk[r0 + r] * delta);
            ow = fmaf(sr[r], sq[r0 + r], ow);
        }
        __syncthreads();
        sh_part[wp][lane] = ow;
        __syncthreads();
        if (wp == 0) {
            float o = 0.0f;
#pragma unroll
            for (int w = 0; w < NW; ++w) o += sh_part[w][lane];
            ssm_o_t[(size_t)t * Spec::kGdnGateLoc + (size_t)lv * HD + col] =
                o * rsqrtf((float)HD);
        }
        __syncthreads();
    }

    if constexpr (WRITE_I8) {
        float amax = 0.0f;
#pragma unroll
        for (int r = 0; r < RN; ++r) amax = fmaxf(amax, fabsf(sr[r]));
        const uint16_t sc_new_h = sq_f2h(fmaxf(amax, 1e-8f) * (1.0f / 127.0f));
        const float sc_new = h2f(sc_new_h);
        const float inv = (sc_new > 0.0f) ? (1.0f / sc_new) : 0.0f;
        const float thr_bdr = eps_B * sc_new;
        const bool use_bdr = (eps_B > 0.0f);
        // Re-read pre-window I8 state from L1/L2 (not yet overwritten) to avoid keeping s_init[16]
        // live in VGPRs across the T-token recurrence loop.
        const float sc_i0 = use_bdr ? (g_acc * h2f(Ss[col])) : 0.0f;
        uint32_t out_w[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const uint32_t u0 = use_bdr ? Sq[k * HD + col] : 0u;
            int q4[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int r = 4 * k + j;
                float qf = rintf(sr[r] * inv);
                qf = fminf(fmaxf(qf, -127.0f), 127.0f);
                if (use_bdr) {
                    const float s_dec = sc_i0 * (float)(int8_t)((u0 >> (8 * j)) & 0xFFu);
                    const float d_upd = sr[r] - s_dec;
                    const float deq = qf * sc_new;
                    const bool rev = ((deq - s_dec) * d_upd) < 0.0f;
                    const bool big = fabsf(d_upd) > thr_bdr;
                    const float nq = qf + ((d_upd > 0.0f) ? 1.0f : -1.0f);
                    if (rev && big && nq >= -127.0f && nq <= 127.0f) qf = nq;
                }
                q4[j] = (int)qf;
            }
            out_w[k] = sq_pack4_i8(q4[0], q4[1], q4[2], q4[3]);
        }
        Ss[col] = sc_new_h;
        Sq[0 * HD + col] = out_w[0];
        Sq[1 * HD + col] = out_w[1];
        Sq[2 * HD + col] = out_w[2];
        Sq[3 * HD + col] = out_w[3];
    }

    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
    __syncthreads();
    __shared__ int sh_last;
    if (tid == 0) {
        const unsigned prev = __hip_atomic_fetch_add(&g_sq_gdn_done[lv], 1u, __ATOMIC_ACQ_REL,
                                                     __HIP_MEMORY_SCOPE_AGENT);
        const int is_last = (prev == kLastSplit) ? 1 : 0;
        if (is_last)
            __hip_atomic_store(&g_sq_gdn_done[lv], 0u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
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
            ssm_o_t[off + tid] = ov * sb2[1] * vh[tid] * sigm_f(z_t[off + tid]);
        }
        __syncthreads();
    }
}

template <typename Spec, bool WRITE_I8>
static inline void launch_gdn_i8_b(const Args& P, int T, const float* mixed_t, const float* z_t,
                                   const float* y_t, float* ssm_o_t, float* bo_t,
                                   uint32_t* s_q8, uint16_t* s_sc, hipStream_t s) {
    const dim3 grid((unsigned)Spec::kLocVHeads, (unsigned)Spec::kGdnStateSplits);
    k_gdn_i8_g16_b_w4d<Spec, WRITE_I8><<<grid, 256, 0, s>>>(P, T, mixed_t, z_t, y_t, ssm_o_t, bo_t,
                                                            s_q8, s_sc, gdn_i8_bdr_eps());
}

}  // namespace sq_gdn
