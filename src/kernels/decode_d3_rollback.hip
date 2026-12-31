// src/kernels/decode_d3_rollback.hip — Roadmap v3 Wave D3A (§47.4):
// 0-ULP All-Layer Single-Launch GDN State Commit + Batched PLE & QSA-Indexer Rollback
//
// Standing Rule #6 (`src/common/model_spec.hpp`): 100% parameterized on `Spec::*`
// (`gx::ActiveSpec`); zero hardcoded 2560/10240/5120/24/8/36/12/128 literals.
//
// Included inside `namespace gx::tp2` in `src/kernels/tp2_batch.hip` right after `BatchSnap`.
//
// Replaces the 78-124 node rollback graph (3-4 D2D snapshot restores + 36x k_gdn_conv_b +
// 36x k_gdn_ssm_split_b_w4c + a x k_ple_ring_push + 12*a x k_idx_k_append = ~0.62 ms/win):
//   1. `k_gdn_commit_all_b<Spec, 4>`: ONE single launch (`dim3(kLocVHeads, 4, kGdnLayers)`)
//      reading initial conv state directly from `snap.conv` (read-only -> zero aliasing, zero
//      3.75 MiB conv D2D memcpy!) + `S.qkv_t` + `S.mixed0` + `ssm_base`, fusing the 4-tap conv
//      in registers (zero `S.y` global traffic, 0 B extra VRAM!) and committing all 36 GDN layers'
//      SSM + conv states in-place while dropping ALL dead verify-only work (no `sq` norm, no
//      `S^T*sq`, no `ssm_o_t`, no `bo_t`, no `g_w4c_bgdn_done` atomic barrier, no output RMSNorm).
//   2. `k_ple_ring_push_all_b<Spec>`: ONE launch reading `snap.ple` + `S.xn_t` -> `ple_hist`
//      (eliminates `a` launches + 160 KB D2D memcpy).
//   3. `k_idx_k_append_all_b<Spec>` (when `--qsa-indexer 1`): ONE launch (`dim3(kQsaLayers)`)
//      reading `snap.idx_tail`/`snap.idx_dead` + `S.idx_ktmp_t` -> `pool`/`idx_tail`/`idx_dead`
//      (eliminates `12*a` launches + 2 D2D memcpys).
//
// Zero-rebuild A/B toggle: `GX_D3_RB=0` restores legacy rollback path (default ON = 1).
#pragma once

namespace d3_rb {

static inline bool d3_rb_enabled() {
    static const bool on = []() {
        const char* e = std::getenv("GX_D3_RB");
        return !(e && e[0] == '0');
    }();
    return on;
}

#if !GX_ACTIVE_IS_GLIMMER15 && !GX_ACTIVE_IS_HY41
// ============================================================================
// 1. Single-Launch All-Layer GDN Conv + SSM State Commit (0-ULP Bit-Exact)
// ============================================================================
template <typename Spec, int NW>
__global__ void __launch_bounds__(NW * 32, NW == 4 ? 4 : 2)
k_gdn_commit_all_b(const LayerAddr* __restrict__ lay_dev, int a, int maxt,
                   const float* __restrict__ snap_conv, float* __restrict__ conv_base,
                   const float* __restrict__ snap_ssm, float* __restrict__ ssm_base,
                   const float* __restrict__ qkv_t, const float* __restrict__ mixed0) {
    GX_KACQ();
    static constexpr int HD = Spec::kGdnHeadDim;
    static constexpr int RN = HD / NW;
    static constexpr int kKOff = Spec::kLocQkHeads * HD;
    static constexpr int kVOff = 2 * Spec::kLocQkHeads * HD;
    static constexpr int kGdnPerBlock = Spec::kQsaInterval - 1;
    static_assert(HD == 128 && (HD % NW) == 0, "k_gdn_commit_all_b expects HD=128 divisible by NW");
    static_assert(Spec::kGdnStateSplits == HD / 32, "k_gdn_commit_all_b expects 32 cols per split");
    static_assert(Spec::kLocQkHeads <= Spec::kLocVHeads, "k_gdn_commit_all_b expects QK <= V heads");
    static_assert(Spec::kQsaInterval >= 2, "k_gdn_commit_all_b expects kQsaInterval >= 2");
    static_assert(Spec::kLayers == Spec::kGdnLayers + Spec::kQsaLayers, "layer count mismatch");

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

    const LayerAddr& LA = lay_dev[L];
    const float* cw = (const float*)LA.conv;
    const float* c_src = snap_conv + (size_t)L * (size_t)Spec::kGdnQkvLoc * 4u;
    float* c_dst = conv_base + (size_t)L * (size_t)Spec::kGdnQkvLoc * 4u;
    const float* qkv_L = qkv_t + (size_t)L * (size_t)maxt * (size_t)Spec::kGdnQkvLoc;
    const float* mix_L = mixed0 + (size_t)L * (size_t)maxt * (size_t)Spec::kEmbd;

    const size_t s_off = ((size_t)L * (size_t)Spec::kLocVHeads + (size_t)lv) * (size_t)HD * (size_t)HD;
    float* S = ssm_base + s_off;
    const float* S0 = (snap_ssm != nullptr) ? (snap_ssm + s_off) : S;

    // Load SSM state ONCE across all `a` accepted tokens
    float sr[RN];
#pragma unroll
    for (int r = 0; r < RN; ++r) sr[r] = S0[(size_t)(r0 + r) * (size_t)HD + col];

    // Load `k` conv state & weights (128 threads -> 1 channel per thread for head `lqh`)
    const int k_ch = kKOff + lqh * HD + tid;
    float hk0 = c_src[(size_t)k_ch * 4u + 0u];
    float hk1 = c_src[(size_t)k_ch * 4u + 1u];
    float hk2 = c_src[(size_t)k_ch * 4u + 2u];
    const float hk3 = c_src[(size_t)k_ch * 4u + 3u];
    const float wk0 = cw[(size_t)k_ch * 4u + 0u];
    const float wk1 = cw[(size_t)k_ch * 4u + 1u];
    const float wk2 = cw[(size_t)k_ch * 4u + 2u];
    const float wk3 = cw[(size_t)k_ch * 4u + 3u];

    // Load `v` conv state & weights in warp 0 ONLY (32 lanes -> 32 unique v cols for this split)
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

    for (int t = 0; t < a; ++t) {
        const float* qkvt = qkv_L + (size_t)t * (size_t)Spec::kGdnQkvLoc;
        const float* mixt = mix_L + (size_t)t * (size_t)Spec::kEmbd;

        // Exact 0-ULP 4-tap conv for `k` (explicit fmaf matching k_gdn_conv_b / k_gdn_qkvz_conv)
        const float xk = qkvt[k_ch];
        const float sk_raw = silu_f(d4_tree::gdn_conv4_dot(wk0, wk1, wk2, wk3, hk0, hk1, hk2, xk));
        hk0 = hk1;
        hk1 = hk2;
        hk2 = xk;
        sk[tid] = sk_raw;

        // Exact 0-ULP 4-tap conv for `v` (computed once in warp 0 -> shared sv[32])
        if (wp == 0) {
            const float xv = qkvt[v_ch];
            sv[lane] = silu_f(d4_tree::gdn_conv4_dot(wv0, wv1, wv2, wv3, hv0, hv1, hv2, xv));
            hv0 = hv1;
            hv1 = hv2;
            hv2 = xv;
        }

        // Exact 0-ULP L2 norm of `sk` (identical to k_gdn_ssm_split_b_w4c)
        const float sk2 = w4a_prod::block_red_128(sk_raw * sk_raw, smred);
        if (tid == 0) sb2[0] = rsqrtf(sk2 + kRmsEps);
        __syncthreads();
        sk[tid] *= sb2[0];

        // Exact 0-ULP alpha & beta projection (identical FMA order to k_gdn_ssm_split_b_w4c)
        float sa = 0.0f, sb = 0.0f;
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
        sa = w4a_prod::block_red_128(sa, smred);
        __syncthreads();
        sb = w4a_prod::block_red_128(sb, smred);
        __syncthreads();
        if (tid == 0) {
            const float v = sa + dv[lv];
            const float sp = (v > 20.0f) ? v : __logf(1.0f + __expf(v));
            const float bv = sigm_f(sb);
            const float lv_g = sp * av[lv];
            sb2[0] = bv;
            sb2[1] = __expf(lv_g);
        }
        __syncthreads();
        const float beta = sb2[0];
        const float g_dec = sb2[1];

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
        const float delta = (sv[lane] - g_dec * kv) * beta;

        // Pure register state update (ZERO sq/output/atomic/norm work!)
#pragma unroll
        for (int r = 0; r < RN; ++r) {
            sr[r] = fmaf(g_dec, sr[r], sk[r0 + r] * delta);
        }
        __syncthreads();
    }

    // Store SSM state ONCE
#pragma unroll
    for (int r = 0; r < RN; ++r) S[(size_t)(r0 + r) * (size_t)HD + col] = sr[r];

    // Store committed `v` conv state ONCE (disjoint per (lv, split))
    if (wp == 0) {
        c_dst[(size_t)v_ch * 4u + 0u] = hv0;
        c_dst[(size_t)v_ch * 4u + 1u] = hv1;
        c_dst[(size_t)v_ch * 4u + 2u] = hv2;
        c_dst[(size_t)v_ch * 4u + 3u] = hv3;
    }

    // Store committed `k` and `q` conv states ONCE (disjoint owner: split==0 && lv < kLocQkHeads)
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
        for (int t = 0; t < a; ++t) {
            const float xq = qkv_L[(size_t)t * (size_t)Spec::kGdnQkvLoc + q_ch];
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

// ============================================================================
// 2. Single-Launch PLE Ring Push (replaces `a` launches + 160 KB D2D memcpy)
// ============================================================================
template <typename Spec>
__global__ void k_ple_ring_push_all_b(const float* __restrict__ snap_ple,
                                      float* __restrict__ ple_hist,
                                      const float* __restrict__ xn_t, int a) {
    GX_KACQ();
    // §50.1: keep = kPleHist - a; when a >= kPleHist (keep <= 0), r - keep spans [a-kPleHist, a-1]
    // selecting the exact last kPleHist entries of xn_t with zero out-of-bounds access.
    static_assert(kPleHist >= 1, "k_ple_ring_push_all_b requires kPleHist >= 1");
    for (int c = (int)(threadIdx.x + blockIdx.x * blockDim.x); c < Spec::kD;
         c += (int)(blockDim.x * gridDim.x)) {
        const float* hs = snap_ple + (size_t)c * kPleHist;
        float* hd = ple_hist + (size_t)c * kPleHist;
        const int keep = kPleHist - a;
#pragma unroll
        for (int r = 0; r < kPleHist; ++r) {
            if (r < keep)
                hd[r] = hs[r + a];
            else
                hd[r] = xn_t[(size_t)(r - keep) * (size_t)Spec::kD + c];
        }
    }
}

// ============================================================================
// 3. Single-Launch All-QSA-Layer Indexer Key Append (replaces `12*a` launches + 2 D2D memcpys)
// ============================================================================
template <typename Spec>
__global__ void k_idx_k_append_all_b(const LayerAddr* __restrict__ lay_dev, int a, int maxt,
                                     int idx_blocks, const float* __restrict__ idx_ktmp_t,
                                     __half* __restrict__ idx_pool,
                                     const float* __restrict__ snap_tail,
                                     const float* __restrict__ snap_dead,
                                     float* __restrict__ idx_tail,
                                     float* __restrict__ idx_dead,
                                     const int* __restrict__ pos_arr) {
    GX_KACQ();
    static constexpr int kDim = Spec::kIdxDim;
    static_assert(kDim == 128, "k_idx_k_append_all_b expects kIdxDim == 128");
    const int isl = (int)blockIdx.x;
    const int L = isl * Spec::kQsaInterval + (Spec::kQsaInterval - 1);
    const LayerAddr& LA = lay_dev[L];
    if (!LA.idx_on) return;

    const int tid = (int)threadIdx.x;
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

    for (int t = 0; t < a; ++t) {
        const int pos = pos_arr[t];
        const float* kraw = idx_ktmp_t + ((size_t)isl * (size_t)maxt + (size_t)t) * (size_t)kDim;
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
        const float r = rsqrtf(sm[0] * (1.0f / 128.0f) + kRmsEps);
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

// ============================================================================
// Unified Rollback Entry Point (2-3 launches total, 0 D2D snapshot restores)
// ============================================================================
// Returns true if Wave D3 fast fused rollback ran (caller MUST NOT run batch_snap_copy restore
// beforehand when using this path — snap buffers are read directly with zero aliasing!).
template <typename Spec>
static inline bool launch_rollback_d3(const BatchSnap& snap, const Args* Pt, int a,
                                      const LayerAddr* lay_dev, float* conv_base, float* ssm_base,
                                      const BatchSpace& S, hipStream_t s) {
    if constexpr (Spec::kAttnPattern == gx::AttnPatternKind::kGdpDsaMqa) {
        (void)snap; (void)lay_dev; (void)conv_base; (void)ssm_base; (void)S;
        if (a < 0 || a > kMaxT) return false;
        gx::nemochonk::nc_rollback_single(Pt[0].rank, a, s);
        return true;
    } else if constexpr (Spec::kFamily == gx::ModelFamily::kDeepSeekV41Flash) {
        (void)snap; (void)lay_dev; (void)conv_base; (void)ssm_base; (void)S;
        return gx::dsv41::dsv41_rollback_single(Pt[0].rank, a, s);
    } else {
    if (!d3_rb_enabled()) return false;
    if (a < 1 || a > kMaxT) return false;
    if (Pt[0].gdn_i8) return false;  // --gdn-i8 stays on legacy sq_gdn path
    if (!w4c_prod::w4c_bgdn_enabled()) return false;
    // Strict non-aliasing invariant: snap buffers must be distinct read-only sources
    if (!snap.conv || snap.conv == conv_base) return false;
    if (!snap.ple || snap.ple == Pt[0].ple_hist) return false;
    if (snap.ssm && snap.ssm == ssm_base) return false;

    // 1. All Spec::kGdnLayers GDN conv + SSM state commit in ONE launch
    const dim3 g_grid((unsigned)Spec::kLocVHeads, (unsigned)Spec::kGdnStateSplits,
                      (unsigned)Spec::kGdnLayers);
    k_gdn_commit_all_b<Spec, 4><<<g_grid, 128, 0, s>>>(
        lay_dev, a, S.maxt, snap.conv, conv_base, snap.ssm, ssm_base, S.qkv_t, S.mixed0);
    GXH(hipGetLastError());

    // 2. PLE ring shift in ONE launch
    k_ple_ring_push_all_b<Spec><<<grd(Spec::kD, 256), 256, 0, s>>>(
        snap.ple, Pt[0].ple_hist, S.xn_t, a);
    GXH(hipGetLastError());

    // 3. All Spec::kQsaLayers indexer key appends in ONE launch (only when indexer active)
    if (Pt[0].idx_pool != nullptr && S.aux_init && S.idx_ktmp_t != nullptr &&
        snap.idx_tail != nullptr && snap.idx_dead != nullptr) {
        k_idx_k_append_all_b<Spec><<<Spec::kQsaLayers, Spec::kIdxDim, 0, s>>>(
            lay_dev, a, S.maxt, Pt[0].idx_blocks, S.idx_ktmp_t, (__half*)S.aux_ip,
            snap.idx_tail, snap.idx_dead, S.aux_it, S.aux_id, S.pos);
        GXH(hipGetLastError());
    }
    return true;
    }  // else (!kGdpDsaMqa)
}


// ============================================================================
// 4. §47.7 Wave D4A: Single-Launch 0-ULP Comb-Tree Path Commit + 1-Cell KV Copy
// ============================================================================
template <typename Spec, int NW>
__global__ void __launch_bounds__(NW * 32, NW == 4 ? 4 : 2)
k_gdn_commit_tree_b(const LayerAddr* __restrict__ lay_dev, d4_tree::PathDesc path, int maxt,
                    const float* __restrict__ snap_conv, float* __restrict__ conv_base,
                    const float* __restrict__ snap_ssm, float* __restrict__ ssm_base,
                    const float* __restrict__ qkv_t, const float* __restrict__ mixed0) {
    GX_KACQ();
    static constexpr int HD = Spec::kGdnHeadDim;
    static constexpr int RN = HD / NW;
    static constexpr int kKOff = Spec::kLocQkHeads * HD;
    static constexpr int kVOff = 2 * Spec::kLocQkHeads * HD;
    static constexpr int kGdnPerBlock = Spec::kQsaInterval - 1;
    static_assert(HD == 128 && (HD % NW) == 0, "k_gdn_commit_tree_b expects HD=128 divisible by NW");
    static_assert(Spec::kGdnStateSplits == HD / 32, "k_gdn_commit_tree_b expects 32 cols per split");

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

    const LayerAddr& LA = lay_dev[L];
    const float* cw = (const float*)LA.conv;
    const float* c_src = snap_conv + (size_t)L * (size_t)Spec::kGdnQkvLoc * 4u;
    float* c_dst = conv_base + (size_t)L * (size_t)Spec::kGdnQkvLoc * 4u;
    const float* qkv_L = qkv_t + (size_t)L * (size_t)maxt * (size_t)Spec::kGdnQkvLoc;
    const float* mix_L = mixed0 + (size_t)L * (size_t)maxt * (size_t)Spec::kEmbd;

    const size_t s_off = ((size_t)L * (size_t)Spec::kLocVHeads + (size_t)lv) * (size_t)HD * (size_t)HD;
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

    for (int step = 0; step < path.a; ++step) {
        const int src_t = (int)path.idx[step];
        const float* qkvt = qkv_L + (size_t)src_t * (size_t)Spec::kGdnQkvLoc;
        const float* mixt = mix_L + (size_t)src_t * (size_t)Spec::kEmbd;

        const float xk = qkvt[k_ch];
        const float sk_raw = silu_f(d4_tree::gdn_conv4_dot(wk0, wk1, wk2, wk3, hk0, hk1, hk2, xk));
        hk0 = hk1;
        hk1 = hk2;
        hk2 = xk;
        sk[tid] = sk_raw;

        if (wp == 0) {
            const float xv = qkvt[v_ch];
            sv[lane] = silu_f(d4_tree::gdn_conv4_dot(wv0, wv1, wv2, wv3, hv0, hv1, hv2, xv));
            hv0 = hv1;
            hv1 = hv2;
            hv2 = xv;
        }

        const float sk2 = w4a_prod::block_red_128(sk_raw * sk_raw, smred);
        if (tid == 0) sb2[0] = rsqrtf(sk2 + kRmsEps);
        __syncthreads();
        sk[tid] *= sb2[0];

        float sa = 0.0f, sb = 0.0f;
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
        sa = w4a_prod::block_red_128(sa, smred);
        __syncthreads();
        sb = w4a_prod::block_red_128(sb, smred);
        __syncthreads();
        if (tid == 0) {
            const float v = sa + dv[lv];
            const float sp = (v > 20.0f) ? v : __logf(1.0f + __expf(v));
            const float bv = sigm_f(sb);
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
        for (int r = 0; r < RN; ++r) {
            sr[r] = fmaf(g_dec, sr[r], sk[r0 + r] * delta);
        }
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
        for (int step = 0; step < path.a; ++step) {
            const int src_t = (int)path.idx[step];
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

template <typename Spec>
__global__ void k_ple_ring_push_tree_b(const float* __restrict__ snap_ple,
                                       float* __restrict__ ple_hist,
                                       const float* __restrict__ xn_t,
                                       d4_tree::PathDesc path) {
    GX_KACQ();
    // §50.1: keep = kPleHist - path.a; valid for all path.a >= 1 (TreeWY has path.a <= 5 < kPleHist).
    static_assert(kPleHist >= 1, "k_ple_ring_push_tree_b requires kPleHist >= 1");
    for (int c = (int)(threadIdx.x + blockIdx.x * blockDim.x); c < Spec::kD;
         c += (int)(blockDim.x * gridDim.x)) {
        const float* hs = snap_ple + (size_t)c * kPleHist;
        float* hd = ple_hist + (size_t)c * kPleHist;
        const int keep = kPleHist - path.a;
#pragma unroll
        for (int r = 0; r < kPleHist; ++r) {
            if (r < keep)
                hd[r] = hs[r + path.a];
            else
                hd[r] = xn_t[(size_t)path.idx[r - keep] * (size_t)Spec::kD + c];
        }
    }
}

template <typename Spec>
__global__ void k_idx_k_append_tree_commit_b(const LayerAddr* __restrict__ lay_dev,
                                             d4_tree::PathDesc path, int maxt, int idx_blocks,
                                             const float* __restrict__ idx_ktmp_t,
                                             __half* __restrict__ idx_pool,
                                             const float* __restrict__ snap_tail,
                                             const float* __restrict__ snap_dead,
                                             float* __restrict__ idx_tail,
                                             float* __restrict__ idx_dead,
                                             const int* __restrict__ pos_arr) {
    GX_KACQ();
    static constexpr int kDim = Spec::kIdxDim;
    static_assert(kDim == 128, "k_idx_k_append_tree_commit_b expects kIdxDim == 128");
    const int isl = (int)blockIdx.x;
    const int L = isl * Spec::kQsaInterval + (Spec::kQsaInterval - 1);
    const LayerAddr& LA = lay_dev[L];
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

    for (int step = 0; step < path.a; ++step) {
        const int pos = pos0 + step;
        const int src_t = (int)path.idx[step];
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
        const float r = rsqrtf(sm[0] * (1.0f / 128.0f) + kRmsEps);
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

// 1-launch all-QSA-layer KV cell relocation when a side leaf `leaf_src` is committed at `dst_off`:
// copies physical KV cell `pos0 + leaf_src` -> `pos0 + dst_off` across all `Spec::kQsaLayers`.
template <typename Spec>
__global__ void k_qsa_kv_copy_cell_all(int kv_i8, int rank, int kv_res, int kv_max,
                                       __half* __restrict__ kc_base, __half* __restrict__ vc_base,
                                       int8_t* __restrict__ k8_base, int8_t* __restrict__ v8_base,
                                       __half* __restrict__ ks_base, __half* __restrict__ vs_base,
                                       int8_t* __restrict__ k8h_base, int8_t* __restrict__ v8h_base,
                                       __half* __restrict__ ksh_base, __half* __restrict__ vsh_base,
                                       const int* __restrict__ pos_arr, int src_off, int dst_off) {
    GX_KACQ();
    static constexpr int HD = Spec::kQsaHeadDim;
    static constexpr int KVH = Spec::kLocKvHeads;
    const int isl = (int)blockIdx.x;
    const int tid = (int)threadIdx.x;
    if (tid >= HD) return;
    const int pos0 = pos_arr[0];
    const int src_slot = pos0 + src_off;
    const int dst_slot = pos0 + dst_off;
    if (src_slot == dst_slot) return;

    if (kv_i8) {
        const size_t sl = (size_t)isl * (size_t)kv_res * (size_t)KVH;
        const size_t hl = (size_t)isl * (size_t)(kv_max - kv_res) * (size_t)KVH;
        const bool sv = (src_slot < kv_res);
        const bool dv = (dst_slot < kv_res);
#pragma unroll
        for (int kvh = 0; kvh < KVH; ++kvh) {
            const size_t sidx = sv ? (sl + (size_t)src_slot * KVH + (size_t)kvh)
                                   : (hl + (size_t)(src_slot - kv_res) * KVH + (size_t)kvh);
            const size_t didx = dv ? (sl + (size_t)dst_slot * KVH + (size_t)kvh)
                                   : (hl + (size_t)(dst_slot - kv_res) * KVH + (size_t)kvh);
            const size_t kcs = kv_code_stride(kv_i8);
            const size_t ksh = kv_sc_halves(kv_i8);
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
        return;
    }
    __half* kc_L = kc_base + (size_t)isl * (size_t)kKvSlotElems;
    __half* vc_L = vc_base + (size_t)isl * (size_t)kKvSlotElems;
#pragma unroll
    for (int kvh = 0; kvh < KVH; ++kvh) {
        const int gkv = (KVH == 1) ? rank : kvh;
        const size_t s_off = ((size_t)gkv * (size_t)kMaxPos + (size_t)src_slot) * (size_t)HD + tid;
        const size_t d_off = ((size_t)gkv * (size_t)kMaxPos + (size_t)dst_slot) * (size_t)HD + tid;
        kc_L[d_off] = kc_L[s_off];
        vc_L[d_off] = vc_L[s_off];
    }
}

template <typename Spec>
static inline bool launch_rollback_tree_d4(const BatchSnap& snap, const Args& P0,
                                           d4_tree::PathDesc path, const LayerAddr* lay_dev,
                                           float* conv_base, float* ssm_base, __half* kc_base,
                                           __half* vc_base, const BatchSpace& S, hipStream_t s) {
    if constexpr (Spec::kAttnPattern == gx::AttnPatternKind::kGdpDsaMqa) {
        (void)snap; (void)lay_dev; (void)conv_base; (void)ssm_base;
        (void)kc_base; (void)vc_base; (void)S;
        if (path.a < 0 || path.a > kMaxT) return false;
        gx::nemochonk::nc_rollback_single(P0.rank, path.a, s);
        return true;
    } else if constexpr (Spec::kFamily == gx::ModelFamily::kDeepSeekV41Flash) {
        (void)snap; (void)lay_dev; (void)conv_base; (void)ssm_base;
        (void)kc_base; (void)vc_base; (void)S;
        return gx::dsv41::dsv41_rollback_single(P0.rank, path.a, s);
    } else {
    if (path.a < 1 || path.a > kMaxT) return false;
    if (P0.gdn_i8) return false;
    if (!snap.conv || snap.conv == conv_base) return false;
    if (!snap.ple || snap.ple == P0.ple_hist) return false;
    if (snap.ssm && snap.ssm == ssm_base) return false;

    const dim3 g_grid((unsigned)Spec::kLocVHeads, (unsigned)Spec::kGdnStateSplits,
                      (unsigned)Spec::kGdnLayers);
    k_gdn_commit_tree_b<Spec, 4><<<g_grid, 128, 0, s>>>(
        lay_dev, path, S.maxt, snap.conv, conv_base, snap.ssm, ssm_base, S.qkv_t, S.mixed0);
    GXH(hipGetLastError());

    k_ple_ring_push_tree_b<Spec><<<grd(Spec::kD, 256), 256, 0, s>>>(
        snap.ple, P0.ple_hist, S.xn_t, path);
    GXH(hipGetLastError());

    if (P0.idx_pool != nullptr && S.aux_init && S.idx_ktmp_t != nullptr &&
        snap.idx_tail != nullptr && snap.idx_dead != nullptr) {
        k_idx_k_append_tree_commit_b<Spec><<<Spec::kQsaLayers, Spec::kIdxDim, 0, s>>>(
            lay_dev, path, S.maxt, P0.idx_blocks, S.idx_ktmp_t, (__half*)S.aux_ip,
            snap.idx_tail, snap.idx_dead, S.aux_it, S.aux_id, S.pos);
        GXH(hipGetLastError());
    }

    if (path.leaf_src >= 0 && path.leaf_src != (path.a - 1)) {
        k_qsa_kv_copy_cell_all<Spec><<<Spec::kQsaLayers, Spec::kQsaHeadDim, 0, s>>>(
            P0.kv_i8, P0.rank, P0.kv_res, P0.kv_max, kc_base, vc_base, S.aux_k8, S.aux_v8,
            S.aux_ks, S.aux_vs, S.aux_k8h, S.aux_v8h, S.aux_ksh, S.aux_vsh, S.pos,
            path.leaf_src, path.a - 1);
        GXH(hipGetLastError());
    }
    return true;
    }  // else (!kGdpDsaMqa)
}
#else
// Muse-Glimmer-1.5 (pure-attention dense) and Hy4.1-Flash (SWA-512 ring KV + MLA IndexPool)
// both have 0 GDN and 0 Qwen4 PLE; linear/ring KV writes are 0-ULP rollback-invariant!
template <typename Spec>
static inline bool launch_rollback_d3(const BatchSnap& snap, const Args* Pt, int a,
                                      const LayerAddr* lay_dev, float* conv_base, float* ssm_base,
                                      const BatchSpace& S, hipStream_t s) {
    (void)snap; (void)Pt; (void)lay_dev; (void)conv_base; (void)ssm_base; (void)S; (void)s;
    return (a >= 1 && a <= kMaxT);
}

template <typename Spec>
static inline bool launch_rollback_tree_d4(const BatchSnap& snap, const Args& P0,
                                           d4_tree::PathDesc path, const LayerAddr* lay_dev,
                                           float* conv_base, float* ssm_base, __half* kc_base,
                                           __half* vc_base, const BatchSpace& S, hipStream_t s) {
    (void)snap; (void)P0; (void)lay_dev; (void)conv_base; (void)ssm_base;
    (void)kc_base; (void)vc_base; (void)S; (void)s;
    return (path.a >= 1 && path.a <= kMaxT);
}
#endif  // !GX_ACTIVE_IS_GLIMMER15 && !GX_ACTIVE_IS_HY41

}  // namespace d3_rb
