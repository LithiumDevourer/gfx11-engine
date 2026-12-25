// plans/prefill_gdn_wy.hip — BT=32 Chunked WY RDNA3 FP16->FP32 WMMA GDN Prefill
//
// Included inside namespace gx::prefill::pfch (right after k_pfc_gdn_norm_gate).
// Replaces serial per-token k_pfc_gdn_ssm_reg96 (8,192 barriers at C=2048 -> ~1,900 ms at 34K)
// with an algebraically exact BT=32 Chunked WY decomposition + RDNA3 FP16->FP32 WMMA recurrence:
//   Stage 1 (k_pfc_gdn_wy_prep):  ALL (ceil(C/32) x 24) chunks in parallel -> L2 norm, exact
//     (I + A)^{-1} triangular solve in registers/LDS (0 syncs inside solve), W, U(f32), Qs, Kd, P.
//   Stage 2 (k_pfc_gdn_wy_recur): 96 blocks (24 heads x 4 col-tiles of 32), S[128][32] stays 100%
//     in FP32 registers across chunks, updating 32 tokens per iteration via 26 WMMAs/warp!
//
// Handles ANY C >= 1 (including odd tails C % 32 != 0). Uses ~63 MiB scratch at C=2048.
#pragma once

using v16f16_wy = _Float16 __attribute__((ext_vector_type(16)));
using v8f32_wy  = float    __attribute__((ext_vector_type(8)));

struct PfGdnWy {
    _Float16* W    = nullptr;  // [kVH][Ccap][128]
    float*    U    = nullptr;  // [kVH][Ccap][128] (kept in f32 for accuracy)
    _Float16* Qs   = nullptr;  // [kVH][Ccap][128]
    _Float16* Kd   = nullptr;  // [kVH][Ccap][128]
    _Float16* P    = nullptr;  // [kVH][nchunks_max][32][32]
    float*    gend = nullptr;  // [kVH][nchunks_max]
    int Ccap = 0;
    int nch_max = 0;
};

static inline void pf_gdn_wy_free(PfGdnWy& G) {
    if (G.W)    { hipFree(G.W);    G.W    = nullptr; }
    if (G.U)    { hipFree(G.U);    G.U    = nullptr; }
    if (G.Qs)   { hipFree(G.Qs);   G.Qs   = nullptr; }
    if (G.Kd)   { hipFree(G.Kd);   G.Kd   = nullptr; }
    if (G.P)    { hipFree(G.P);    G.P    = nullptr; }
    if (G.gend) { hipFree(G.gend); G.gend = nullptr; }
    G.Ccap = 0;
    G.nch_max = 0;
}

static inline bool pf_gdn_wy_alloc(PfGdnWy& G, int Ccap) {
    pf_gdn_wy_free(G);
    const int nch = (Ccap + 31) / 32;
    const size_t n_hcd = (size_t)kVH * (size_t)Ccap * 128u;
    const size_t n_p   = (size_t)kVH * (size_t)nch * 32u * 32u;
    const size_t n_g   = (size_t)kVH * (size_t)nch;
    if (hipMalloc(&G.W,    n_hcd * sizeof(_Float16)) != hipSuccess ||
        hipMalloc(&G.U,    n_hcd * sizeof(float))    != hipSuccess ||
        hipMalloc(&G.Qs,   n_hcd * sizeof(_Float16)) != hipSuccess ||
        hipMalloc(&G.Kd,   n_hcd * sizeof(_Float16)) != hipSuccess ||
        hipMalloc(&G.P,    n_p   * sizeof(_Float16)) != hipSuccess ||
        hipMalloc(&G.gend, n_g   * sizeof(float))    != hipSuccess) {
        pf_gdn_wy_free(G);
        return false;
    }
    G.Ccap = Ccap;
    G.nch_max = nch;
    return true;
}

__device__ __forceinline__ float wy_warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor(v, o, 32);
    return v;
}

__device__ __forceinline__ v16f16_wy wy_load_v16(const _Float16* p) {
    v16f16_wy out;
    __builtin_memcpy(&out, p, 32);
    return out;
}

// ============================================================================
// Stage 1: Parallel BT=32 WY Chunk Prep
// Grid: dim3(nchunks, kVH), Block: 128 threads (4 warps)
// ============================================================================
__global__ void __launch_bounds__(128, 2)
k_pfc_gdn_wy_prep(const float* __restrict__ y,
                  const float* __restrict__ ab,
                  PfGdnWy G, int C, int nchunks) {
    const int c   = (int)blockIdx.x;
    const int lv  = (int)blockIdx.y;  // 0..23
    constexpr int kQKH  = gx::ActiveSpec::kLocQkHeads;
    constexpr int kKOff = kQKH * 128;
    constexpr int kVOff = 2 * kKOff;
    const int lqh = lv % kQKH;
    const int tid = (int)threadIdx.x; // 0..127
    const int wid = tid >> 5;         // 0..3
    const int lane = tid & 31;

    const int t0 = c * 32;
    const int L  = (C - t0 < 32) ? (C - t0) : 32;

    // 25.0 KB total LDS -> 2 blocks/CU
    __shared__ float smK[32][128];   // 16,384 B: L2-normalized k
    __shared__ float smA[32][33];    //  4,224 B: strictly lower-triangular A
    __shared__ float smT[32][33];    //  4,224 B: T = (I + A)^{-1}
    __shared__ float smG[32];        //    128 B: cumulative log_g
    __shared__ float smB[32];        //    128 B: beta

    // Zero smA / smT
    for (int u = tid; u < 32 * 32; u += 128) {
        smA[u >> 5][u & 31] = 0.0f;
        smT[u >> 5][u & 31] = 0.0f;
    }

    // 1. Load & L2-normalize k[0..L-1] into smK; compute prefix sum smG and load smB
    for (int t = wid; t < L; t += 4) {
        const float* kt = y + (int64_t)(t0 + t) * kQkvW + kKOff + (size_t)lqh * 128;
        float k0 = kt[lane + 0];
        float k1 = kt[lane + 32];
        float k2 = kt[lane + 64];
        float k3 = kt[lane + 96];
        float ss = k0 * k0 + k1 * k1 + k2 * k2 + k3 * k3;
        ss = wy_warp_sum(ss);
        const float inv = rsqrtf(ss + gx::tp2::kRmsEps);
        smK[t][lane + 0]  = k0 * inv;
        smK[t][lane + 32] = k1 * inv;
        smK[t][lane + 64] = k2 * inv;
        smK[t][lane + 96] = k3 * inv;
    }
    if (wid == 0) {
        float lg = (lane < L) ? ab[(int64_t)(t0 + lane) * 2 * kVH + kVH + lv] : 0.0f;
        if (lane < L) smB[lane] = ab[(int64_t)(t0 + lane) * 2 * kVH + lv];
        else          smB[lane] = 0.0f;
        // Inclusive prefix sum across wave32
#pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const float prev = __shfl_up(lg, off, 32);
            if (lane >= off) lg += prev;
        }
        smG[lane] = lg;
        if (lane == L - 1) {
            G.gend[(size_t)lv * nchunks + c] = __expf(lg);
        }
    }
    __syncthreads();

    // 2. Compute strictly lower-triangular A[t][i] = beta[t] * exp(G[t] - G[i]) * (k_t . k_i)
    for (int t = 1; t < L; ++t) {
        const float bt = smB[t];
        const float gt = smG[t];
        for (int i = wid; i < t; i += 4) {
            float d = 0.0f;
            d = fmaf(smK[t][lane + 0],  smK[i][lane + 0],  d);
            d = fmaf(smK[t][lane + 32], smK[i][lane + 32], d);
            d = fmaf(smK[t][lane + 64], smK[i][lane + 64], d);
            d = fmaf(smK[t][lane + 96], smK[i][lane + 96], d);
            d = wy_warp_sum(d);
            if (lane == 0) {
                smA[t][i] = bt * __expf(gt - smG[i]) * d;
            }
        }
    }
    __syncthreads();

    // 3. Exact unit lower-triangular inverse T = (I + A)^{-1}: 1 thread per column j in 0..L-1
    if (tid < L) {
        const int j = tid;
        smT[j][j] = 1.0f;
        for (int t = j + 1; t < L; ++t) {
            float s = -smA[t][j];
            for (int m = j + 1; m < t; ++m) {
                s = fmaf(-smA[t][m], smT[m][j], s);
            }
            smT[t][j] = s;
        }
    }
    __syncthreads();

    // 4. Write W = T @ (beta * exp(G) * K), U = T @ (beta * V), Kd = exp(G[L-1] - G) * K
    //    128 threads = 1 thread per feature dimension d = tid (0..127), 100% coalesced!
    {
        const int d = tid;
        const float g_last = smG[L - 1];
        const size_t base_hc = (size_t)lv * (size_t)G.Ccap;
        _Float16* W_lv  = G.W  + base_hc * 128u;
        float*    U_lv  = G.U  + base_hc * 128u;
        _Float16* Kd_lv = G.Kd + base_hc * 128u;

        float wr[32], ur[32];
        for (int i = 0; i < L; ++i) {
            const float bi = smB[i];
            const float ki = smK[i][d];
            const float vi = y[(int64_t)(t0 + i) * kQkvW + kVOff + (size_t)lv * 128 + d];
            wr[i] = bi * __expf(smG[i]) * ki;
            ur[i] = bi * vi;
            Kd_lv[(size_t)(t0 + i) * 128u + d] = (_Float16)(__expf(g_last - smG[i]) * ki);
        }
        for (int t = 0; t < L; ++t) {
            float wt = wr[t];
            float ut = ur[t];
            for (int i = 0; i < t; ++i) {
                const float ti = smT[t][i];
                wt = fmaf(ti, wr[i], wt);
                ut = fmaf(ti, ur[i], ut);
            }
            W_lv[(size_t)(t0 + t) * 128u + d] = (_Float16)fmaxf(-65000.f, fminf(65000.f, wt));
            U_lv[(size_t)(t0 + t) * 128u + d] = ut;
        }
    }

    // 5. Load & L2-normalize q[0..L-1] in 4 regs/lane, write Qs and causal P[t][i]
    {
        const size_t base_hc = (size_t)lv * (size_t)G.Ccap;
        _Float16* Qs_lv = G.Qs + base_hc * 128u;
        _Float16* P_c   = G.P + ((size_t)lv * (size_t)nchunks + (size_t)c) * 1024u;

        for (int t = wid; t < 32; t += 4) {
            if (t < L) {
                const float* qt = y + (int64_t)(t0 + t) * kQkvW + (size_t)lqh * 128;
                float q0 = qt[lane + 0];
                float q1 = qt[lane + 32];
                float q2 = qt[lane + 64];
                float q3 = qt[lane + 96];
                float ss = q0 * q0 + q1 * q1 + q2 * q2 + q3 * q3;
                ss = wy_warp_sum(ss);
                const float inv = rsqrtf(ss + gx::tp2::kRmsEps);
                q0 *= inv; q1 *= inv; q2 *= inv; q3 *= inv;

                const float eg_t = __expf(smG[t]);
                Qs_lv[(size_t)(t0 + t) * 128u + lane + 0]  = (_Float16)(eg_t * q0);
                Qs_lv[(size_t)(t0 + t) * 128u + lane + 32] = (_Float16)(eg_t * q1);
                Qs_lv[(size_t)(t0 + t) * 128u + lane + 64] = (_Float16)(eg_t * q2);
                Qs_lv[(size_t)(t0 + t) * 128u + lane + 96] = (_Float16)(eg_t * q3);

                const float gt = smG[t];
                for (int i = 0; i <= t; ++i) {
                    float d = 0.0f;
                    d = fmaf(q0, smK[i][lane + 0],  d);
                    d = fmaf(q1, smK[i][lane + 32], d);
                    d = fmaf(q2, smK[i][lane + 64], d);
                    d = fmaf(q3, smK[i][lane + 96], d);
                    d = wy_warp_sum(d);
                    if (lane == 0) {
                        P_c[t * 32 + i] = (_Float16)(__expf(gt - smG[i]) * d);
                    }
                }
                if (lane > t) P_c[t * 32 + lane] = (_Float16)0.0f;
            } else {
                P_c[t * 32 + lane] = (_Float16)0.0f;
            }
        }
    }
}

// ============================================================================
// Stage 2: Chunk-Recurrent FP16->FP32 WMMA State Propagation
// Grid: dim3(kVH, 4) = 96 blocks, Block: 128 threads (4 warps = 2x2 warp grid)
// ============================================================================
__global__ void __launch_bounds__(128, 2)
k_pfc_gdn_wy_recur(PfGdnWy G, float* __restrict__ ssm_st, float* __restrict__ out,
                   int C, int nchunks) {
    const int lv    = (int)blockIdx.x;  // 0..23
    const int c_blk = (int)blockIdx.y;  // 0..3 -> 32 V-cols [c0 .. c0+31]
    const int c0    = c_blk * 32;
    const int tid   = (int)threadIdx.x; // 0..127
    const int wid   = tid >> 5;         // 0..3
    const int lane  = tid & 31;
    const int l16   = lane & 15;
    const int half  = lane >> 4;
    const int w_m   = wid & 1;          // 0..1
    const int w_n   = wid >> 1;         // 0..1

    float* S = ssm_st + (size_t)lv * 128u * 128u;
    const size_t base_hc = (size_t)lv * (size_t)G.Ccap;
    const _Float16* W_lv  = G.W  + base_hc * 128u;
    const float*    U_lv  = G.U  + base_hc * 128u;
    const _Float16* Qs_lv = G.Qs + base_hc * 128u;
    const _Float16* Kd_lv = G.Kd + base_hc * 128u;
    const float inv_sqrt128 = rsqrtf(128.0f);

    // Hold S[128][c0..c0+31] in FP32 registers matching WMMA accumulator layout!
    // s_acc[tm][i] = S[row = tm*32 + w_m*16 + i*2 + half, col = c0 + w_n*16 + l16]
    v8f32_wy s_acc[4];
    const int my_col = w_n * 16 + l16;
#pragma unroll
    for (int tm = 0; tm < 4; ++tm) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int row = tm * 32 + w_m * 16 + i * 2 + half;
            s_acc[tm][i] = S[(size_t)row * 128u + (size_t)(c0 + my_col)];
        }
    }

    // 22,528 B total LDS (22.0 KB -> 2 blocks/CU, all rows 16-byte aligned!)
    __shared__ _Float16 smS[32][136];    // S^T [col_loc][k]
    __shared__ _Float16 smX[32][136];    // W / Qs / Kd [t][k]
    __shared__ _Float16 smUtT[32][40];   // U_tilde^T [col_loc][t] (80 B/row = 16B-aligned)
    __shared__ _Float16 smP[32][40];     // P [t][i] (80 B/row = 16B-aligned)

    const int ld_t = tid >> 4;   // 0..7
    const int ld_c = tid & 15;   // 0..15 (each thread loads 1 uint4 = 8 halfs -> 4 passes = 32 rows)

    for (int c = 0; c < nchunks; ++c) {
        const int t0 = c * 32;
        const int L  = (C - t0 < 32) ? (C - t0) : 32;
        const float g_end = G.gend[(size_t)lv * nchunks + c];

        // ---- Substep 1: Store S -> smS (f16) and load W -> smX
#pragma unroll
        for (int tm = 0; tm < 4; ++tm) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int row = tm * 32 + w_m * 16 + i * 2 + half;
                smS[my_col][row] = (_Float16)fmaxf(-65000.f, fminf(65000.f, s_acc[tm][i]));
            }
        }
        {
            const uint4* w_u4 = (const uint4*)(W_lv + (size_t)t0 * 128u);
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                const int t = p * 8 + ld_t;
                const uint4 v = (t < L) ? w_u4[(size_t)t * 16u + ld_c] : make_uint4(0, 0, 0, 0);
                __builtin_memcpy(&smX[t][ld_c * 8], &v, 16);
            }
        }
        __syncthreads();

        // WS = W @ S (32x128 @ 128x32 -> 32x32, 8 K-steps of 16)
        v8f32_wy ws = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            const v16f16_wy a = wy_load_v16(&smX[w_m * 16 + l16][ks * 16]);
            const v16f16_wy b = wy_load_v16(&smS[my_col][ks * 16]);
            ws = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, ws);
        }
        // U_tilde = U - WS -> store transposed into smUtT[col_loc][t]
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int t = w_m * 16 + i * 2 + half;
            float ut = 0.0f;
            if (t < L) {
                ut = U_lv[(size_t)(t0 + t) * 128u + (size_t)(c0 + my_col)] - ws[i];
            }
            smUtT[my_col][t] = (_Float16)fmaxf(-65000.f, fminf(65000.f, ut));
        }

        // ---- Substep 2: Load Qs -> smX and P -> smP
        __syncthreads();
        {
            const uint4* q_u4 = (const uint4*)(Qs_lv + (size_t)t0 * 128u);
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                const int t = p * 8 + ld_t;
                const uint4 v = (t < L) ? q_u4[(size_t)t * 16u + ld_c] : make_uint4(0, 0, 0, 0);
                __builtin_memcpy(&smX[t][ld_c * 8], &v, 16);
            }
            const _Float16* P_c = G.P + ((size_t)lv * (size_t)nchunks + (size_t)c) * 1024u;
            const uint4* p_u4 = (const uint4*)P_c;
            const int pt = tid >> 2;  // 0..31
            const int pc = tid & 3;   // 0..3 (4 uint4s = 32 halfs per row!)
            const uint4 pv = p_u4[(size_t)pt * 4u + pc];
            __builtin_memcpy(&smP[pt][pc * 8], &pv, 16);
        }
        __syncthreads();

        // O = (Qs @ S + P @ U_tilde) * inv_sqrt128
        v8f32_wy o_acc = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            const v16f16_wy a = wy_load_v16(&smX[w_m * 16 + l16][ks * 16]);
            const v16f16_wy b = wy_load_v16(&smS[my_col][ks * 16]);
            o_acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, o_acc);
        }
#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const v16f16_wy a = wy_load_v16(&smP[w_m * 16 + l16][ks * 16]);
            const v16f16_wy b = wy_load_v16(&smUtT[my_col][ks * 16]);
            o_acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, o_acc);
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int t = w_m * 16 + i * 2 + half;
            if (t < L) {
                out[(int64_t)(t0 + t) * kGateW + lv * 128 + c0 + my_col] = o_acc[i] * inv_sqrt128;
            }
        }

        // ---- Substep 3: Load Kd -> smX and update S = g_end * S + Kd^T @ U_tilde
        __syncthreads();
        {
            const uint4* kd_u4 = (const uint4*)(Kd_lv + (size_t)t0 * 128u);
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                const int t = p * 8 + ld_t;
                const uint4 v = (t < L) ? kd_u4[(size_t)t * 16u + ld_c] : make_uint4(0, 0, 0, 0);
                __builtin_memcpy(&smX[t][ld_c * 8], &v, 16);
            }
        }
        __syncthreads();

#pragma unroll
        for (int tm = 0; tm < 4; ++tm) {
            v8f32_wy dS = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
            const int k_row = tm * 32 + w_m * 16 + l16;
#pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                v16f16_wy a;
#pragma unroll
                for (int j = 0; j < 16; ++j) a[j] = smX[ks * 16 + j][k_row];
                const v16f16_wy b = wy_load_v16(&smUtT[my_col][ks * 16]);
                dS = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, dS);
            }
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                s_acc[tm][i] = fmaf(g_end, s_acc[tm][i], dS[i]);
            }
        }
        __syncthreads();
    }

    // Store updated S[128][c0..c0+31] ONCE back to VRAM
#pragma unroll
    for (int tm = 0; tm < 4; ++tm) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int row = tm * 32 + w_m * 16 + i * 2 + half;
            S[(size_t)row * 128u + (size_t)(c0 + my_col)] = s_acc[tm][i];
        }
    }
}
