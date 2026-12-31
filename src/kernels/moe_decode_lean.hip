// src/kernels/moe_decode_lean.hip - Stage 1 Wave 1A (s46.1) Lean <=64-VGPR / <=16KB-LDS Decode MoE + FUSE_AR
//
// Included inside namespace gx::tp2 (in src/kernels/tp2_tier2_t1.hip right after k_moe_down_plus_sh).
// Structural wins over k_moe_gu_plus_sh / k_moe_down_plus_sh:
//   1. Single-source gx::iqmoe::dot32_or_rt<T_EX>() (from src/kernels/iq_moe_dot.hip): eliminates
//      11 dead quant decoders from inlined ISA -> <= 64 VGPR, 0 spills, 4 WGs/CU on gfx1100, while
//      guaranteeing 0-ULP FP32 parity with gx::iqmoe::dot32() by construction (A-13).
//   2. LDS-cached activations (10 KB smX[2560] in gu_plus_sh; 12.8 KB smH[5*640] + 2.56 KB sh_raw
//      = 15.4 KB <= 16 KB in down_plus_sh -> guaranteed 4 WGs/CU), cutting L1 activation traffic 8x.
//   3. Exact per-expert reduction order `for (j < nl) acc = fmaf(lw, warp_sum(a), acc)` in both
//      native (T_EX >= 0) and Q2SoA (T_EX == -1) down_lean (A-14: 0-ULP parity on 48L MoE router).
//   4. Full launch dispatch coverage including outlier kT_Q2_0 (IQ3_S L1, v3.1) and kT_Q5_0 (v3.1)
//      so no real layer hits the 138-VGPR TYPE==0 fallback (A-15).
//   5. Preserves exact 320 x 8 t2_ar_epilogue_4grp FUSE_AR contract (delegates to s45.3 relaxed-spin
//      t2_ar_epilogue_4grp_fast whenever s4_mask() & 2, which defaults to 3) (A-16).
#pragma once

namespace lean_moe {

// ============================================================================
// Lean k_moe_gu_plus_sh_lean<T_EX, USE_XQ8>
//   T_EX == -1 : Q2SoA (Q2_0) - LDS smX[2560], exact sequential xv[16] order
//   T_EX >   0 : Compile-time specialized native quant - LDS smX[2560], <= 64 VGPR
//   T_EX ==  0 : Runtime native fallback - LDS smX[2560]
// Static LDS: 10,240 B <= 16 KB -> 4 WGs/CU on gfx1100!
// ============================================================================
template <int T_EX, bool USE_XQ8>
__global__ void __launch_bounds__(256, 4)
k_moe_gu_plus_sh_lean(Args P) {
    GX_KACQ();
    const int j = (int)blockIdx.y;
    const int tid = (int)threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int r = (int)blockIdx.x * 8 + wid;

    __shared__ __align__(16) union {
        float smX[kEmbd];                                       // 10,240 B
        __align__(16) char bq_raw[80 * sizeof(gxi::BlockQ8_1)]; // 3,840 B
    } sm;

    // Shared-expert CTA (uniform across all 256 threads in CTA)
    if (j == kTopK) {
        gxi::BlockQ8_1* bqw = (gxi::BlockQ8_1*)sm.bq_raw;
        const gxi::BlockQ8_1* bq = bqw;
        const I8Mat mg = P.lay[0].shg8;
        const I8Mat mu = P.lay[0].shu8;
        if constexpr (USE_XQ8) {
            bq = (const gxi::BlockQ8_1*)P.x_q8;
        } else if (mg.dm16 != 3 || mu.dm16 != 3) {
            gxi::ibq_make_block(P.mixed, bqw, kEmbd >> 5, (P.s1_mask & 2) ? 1 : 0);
            __syncthreads();
        }
        if (r >= kFfn) return;
        const float ag = t2_row_dot_any(mg, P.mixed, bq, r, kFfn, kEmbd, lane);
        const float au = t2_row_dot_any(mu, P.mixed, bq, r, kFfn, kEmbd, lane);
        if (lane == 0) P.sh_h[r] = silu_f(ag) * au;
        return;
    }

    // Routed-expert CTA (j < *P.n_local is uniform across all 256 threads)
    if (j >= *P.n_local) return;

    // Cooperative float4 load of P.mixed[0..2559] into LDS ONCE for all 8 warps (640 float4s)
    const float4* mx4 = reinterpret_cast<const float4*>(P.mixed);
    float4* sm4 = reinterpret_cast<float4*>(sm.smX);
#pragma unroll
    for (int i = tid; i < (kEmbd >> 2); i += 256) sm4[i] = mx4[i];
    __syncthreads();

    if (r >= kFfn) return;
    const int li = tp_local_expert(P.local_e[j]);

    if constexpr (T_EX >= 0) {
        const LayerAddr& L = P.lay[0];
        const uint8_t* ex = tp2_ex_range(L, li);
        const uint8_t* row_g = ex + (int64_t)r * L.ex_rbg;
        const uint8_t* row_u = ex + L.ex_gb + (int64_t)r * L.ex_rbu;
        const int64_t nbs = kEmbd >> 5;
        float ag = 0.0f, au = 0.0f;
        for (int64_t sb = lane; sb < nbs; sb += 32) {
            ag += gx::iqmoe::dot32_or_rt<T_EX>(row_g, sb, (int)L.ex_gt, sm.smX);
            au += gx::iqmoe::dot32_or_rt<T_EX>(row_u, sb, (int)L.ex_ut, sm.smX);
        }
        ag = gx::iqmoe::warp_sum(ag);
        au = gx::iqmoe::warp_sum(au);
        if (lane == 0) {
            if (r == 0) {
                if (L.ex_hits) atomicAdd(&L.ex_hits[li], 1u);
                if (L.ex_miss && L.ex_loc && L.ex_loc[li] < 0) atomicAdd(L.ex_miss, 1);
            }
            P.hbuf[(size_t)j * kFfn + r] = silu_f(ag) * au;
        }
    } else {
        // Q2SoA (Q2_0): sequential xv[16] in index order matching k_moe_gu_plus_sh<0> (s45.12)
        const uint8_t* ex = (const uint8_t*)P.lay[0].exps + (int64_t)li * kExpertBytes;
        const int sub = lane >> 2, part = lane & 3;
        const int64_t nb = kEmbd >> 6, cb = kEmbd >> 2, xo = 16 * (int64_t)part;
        const uint8_t* cg = ex + (int64_t)r * cb;
        const uint8_t* cu = cg + kExpertMatBytes;
        const uint16_t* sg = (const uint16_t*)(ex + (int64_t)kFfn * cb) + (int64_t)r * nb;
        const uint16_t* su =
            (const uint16_t*)(ex + kExpertMatBytes + (int64_t)kFfn * cb) + (int64_t)r * nb;
        float ag = 0.0f, au = 0.0f;
        for (int64_t b = sub; b < nb; b += 8) {
            const uint32_t wg = *(const uint32_t*)(cg + b * 16 + 4 * part);
            const uint32_t wu = *(const uint32_t*)(cu + b * 16 + 4 * part);
            float xv[16];
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                const float4 v = *(const float4*)(sm.smX + (b << 6) + xo + 4 * c);
                xv[4 * c + 0] = v.x; xv[4 * c + 1] = v.y;
                xv[4 * c + 2] = v.z; xv[4 * c + 3] = v.w;
            }
            float sx = 0.0f, qg = 0.0f, qu = 0.0f;
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                const int sh = 2 * i;
                sx += xv[i];
                qg = fmaf((float)((wg >> sh) & 3u), xv[i], qg);
                qu = fmaf((float)((wu >> sh) & 3u), xv[i], qu);
            }
            ag = fmaf(h2f(sg[b]), qg - sx, ag);
            au = fmaf(h2f(su[b]), qu - sx, au);
        }
        ag = warp_red(ag);
        au = warp_red(au);
        if (lane == 0) P.hbuf[(size_t)j * kFfn + r] = silu_f(ag) * au;
    }
}

// ============================================================================
// Lean k_moe_down_plus_sh_lean<T_EX, FUSE_AR>
//   T_EX == -1 : Q2SoA (Q2_0) - per-expert loop, LDS smH
//   T_EX >   0 : Compile-time specialized native quant - per-expert loop, LDS smH, <= 64 VGPR
//   T_EX ==  0 : Runtime native fallback - per-expert loop, LDS smH
// Static LDS: 2,560 + 12,800 + 80 = 15,440 B <= 16,384 B -> 4 WGs/CU on gfx1100!
// Preserves exact 320 x 8 t2_ar_epilogue_4grp FUSE_AR contract.
// ============================================================================
template <int T_EX, bool FUSE_AR = false>
__global__ void __launch_bounds__(256, 4)
k_moe_down_plus_sh_lean(Args P) {
    GX_KACQ();
    static constexpr int kMaxLdsExp = 5;                   // 5 * 640 * 4 = 12,800 B -> total LDS <= 16 KB
    __shared__ __align__(16) char sh_raw[2560];            // shared expert xsh[640] or 20*BlockQ8_1
    __shared__ __align__(16) float smH[kMaxLdsExp * kFfn]; // 12,800 B cached routed hbuf[0..min(nl,5))
    __shared__ int   smLi[kTopK];                          // 40 B cached local expert indices
    __shared__ float smLw[kTopK];                          // 40 B cached expert weights

    gxi::BlockQ8_1* bq = (gxi::BlockQ8_1*)sh_raw;
    float* xsh = (float*)sh_raw;
    const int tid = (int)threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;

    const I8Mat md = P.lay[0].shd8;
    if (md.dm16 == 3) {
        for (int i = tid; i < kFfn; i += 256) xsh[i] = P.sh_h[i];
    } else {
        gxi::ibq_make_block(P.sh_h, bq, kFfn >> 5, (P.s1_mask & 2) ? 1 : 0);
    }

    const int nl = *P.n_local;
    if (tid < nl && tid < kTopK) {
        smLi[tid] = tp_local_expert(P.local_e[tid]);
        smLw[tid] = P.lw[tid];
    }
    const int nl_lds = (nl < kMaxLdsExp) ? nl : kMaxLdsExp;
    const int h_f4 = nl_lds * (kFfn >> 2);  // <= 5 * 160 = 800 float4s -> ~3 loads/thread
    const float4* hsrc4 = reinterpret_cast<const float4*>(P.hbuf);
    float4* hdst4 = reinterpret_cast<float4*>(smH);
    for (int i = tid; i < h_f4; i += 256) hdst4[i] = hsrc4[i];
    __syncthreads();

    const int64_t r = (int64_t)blockIdx.x * 8 + wid;
    if (r >= kEmbd) return;

    float acc = 0.0f;
    if constexpr (T_EX >= 0) {
        // Wave 1A (A-14): exact per-expert reduction order matching k_moe_down_plus_sh<1>.
        const LayerAddr& L = P.lay[0];
        const int64_t nbs = kFfn >> 5;  // 20
        for (int j = 0; j < nl; ++j) {
            const int   li = (j < kTopK) ? smLi[j] : tp_local_expert(P.local_e[j]);
            const float lw = (j < kTopK) ? smLw[j] : P.lw[j];
            const uint8_t* ex = tp2_ex_range(L, li) + L.ex_gb + L.ex_ub + r * L.ex_rbd;
            const float* hj = (j < kMaxLdsExp) ? (smH + j * kFfn) : (P.hbuf + (size_t)j * kFfn);
            float a = 0.0f;
            for (int64_t sb = lane; sb < nbs; sb += 32) {
                a += gx::iqmoe::dot32_or_rt<T_EX>(ex, sb, (int)L.ex_dt, hj);
            }
            acc = fmaf(lw, gx::iqmoe::warp_sum(a), acc);
        }
    } else {
        // Q2SoA (Q2_0): per-expert loop kept in k_moe_down_plus_sh<0>'s exact order (s45.13).
        const int sub = lane >> 2, part = lane & 3;
        const int64_t nb = kFfn >> 6, cb = kFfn >> 2, xo = 16 * (int64_t)part;
        for (int j = 0; j < nl; ++j) {
            const int   li = (j < kTopK) ? smLi[j] : tp_local_expert(P.local_e[j]);
            const float lw = (j < kTopK) ? smLw[j] : P.lw[j];
            const uint8_t* ex = (const uint8_t*)P.lay[0].exps + (int64_t)li * kExpertBytes;
            const uint8_t* base = ex + 2 * kExpertMatBytes;
            const uint8_t* cd = base + r * cb;
            const uint16_t* sd = (const uint16_t*)(base + (int64_t)kEmbd * cb) + r * nb;
            const float* h = (j < kMaxLdsExp) ? (smH + j * kFfn) : (P.hbuf + (size_t)j * kFfn);
            float a = 0.0f;
            for (int64_t b = sub; b < nb; b += 8) {
                float xv[16];
#pragma unroll
                for (int c = 0; c < 4; ++c) {
                    const float4 v = *reinterpret_cast<const float4*>(h + (b << 6) + xo + 4 * c);
                    xv[4 * c + 0] = v.x; xv[4 * c + 1] = v.y;
                    xv[4 * c + 2] = v.z; xv[4 * c + 3] = v.w;
                }
                const uint32_t w = *(const uint32_t*)(cd + b * 16 + 4 * part);
                float sx = 0.0f;
#pragma unroll
                for (int i = 0; i < 16; ++i) sx += xv[i];
                float q = 0.0f;
#pragma unroll
                for (int i = 0; i < 16; ++i) q = fmaf((float)((w >> (2 * i)) & 3u), xv[i], q);
                a += h2f(sd[b]) * (q - sx);
            }
            acc = fmaf(lw, warp_red(a), acc);
        }
    }

    const float sh_acc = t2_row_dot_any(md, xsh, bq, r, kEmbd, kFfn, lane);
    const float val = acc + (kShScale * P.sh_gate[0]) * sh_acc;
    if (lane == 0) P.routed[r] = acc;
    if constexpr (FUSE_AR) {
        t2_ar_epilogue_4grp(P, (int)blockIdx.x, wid, lane, val);
    } else {
        if (lane == 0) P.block_out[r] = val;
    }
}

// Host launch dispatchers - specialize by compile-time quant type so hot kernels stay <= 64 VGPR!
template <bool USE_XQ8>
static inline void launch_moe_gu_plus_sh_lean(const LayerAddr& A, const Args& P, hipStream_t s) {
    if constexpr (gx::ActiveSpec::kFamily != gx::ModelFamily::kQwen4) {
        (void)A; (void)P; (void)s;
        return;
    } else {
    const dim3 grid((unsigned)((kFfn + 7) / 8), (unsigned)(kTopK + 1));
    if (!A.ex_gb) {
        k_moe_gu_plus_sh_lean<-1, USE_XQ8><<<grid, 256, 0, s>>>(P);
        return;
    }
    const int t = (A.ex_gt == A.ex_ut) ? (int)A.ex_gt : 0;
    switch (t) {
        case (int)gx::kT_IQ2_S:   k_moe_gu_plus_sh_lean<(int)gx::kT_IQ2_S,   USE_XQ8><<<grid, 256, 0, s>>>(P); break;
        case (int)gx::kT_IQ3_S:   k_moe_gu_plus_sh_lean<(int)gx::kT_IQ3_S,   USE_XQ8><<<grid, 256, 0, s>>>(P); break;
        case (int)gx::kT_IQ3_XXS: k_moe_gu_plus_sh_lean<(int)gx::kT_IQ3_XXS, USE_XQ8><<<grid, 256, 0, s>>>(P); break;
        case (int)gx::kT_IQ4_NL:  k_moe_gu_plus_sh_lean<(int)gx::kT_IQ4_NL,  USE_XQ8><<<grid, 256, 0, s>>>(P); break;
        case (int)gx::kT_IQ4_XS:  k_moe_gu_plus_sh_lean<(int)gx::kT_IQ4_XS,  USE_XQ8><<<grid, 256, 0, s>>>(P); break;
        case (int)gx::kT_Q2_0:    k_moe_gu_plus_sh_lean<(int)gx::kT_Q2_0,    USE_XQ8><<<grid, 256, 0, s>>>(P); break;
        case (int)gx::kT_Q5_0:    k_moe_gu_plus_sh_lean<(int)gx::kT_Q5_0,    USE_XQ8><<<grid, 256, 0, s>>>(P); break;
        case (int)gx::kT_Q5_1:    k_moe_gu_plus_sh_lean<(int)gx::kT_Q5_1,    USE_XQ8><<<grid, 256, 0, s>>>(P); break;
        case (int)gx::kT_Q4_K:    k_moe_gu_plus_sh_lean<(int)gx::kT_Q4_K,    USE_XQ8><<<grid, 256, 0, s>>>(P); break;
        case (int)gx::kT_Q5_K:    k_moe_gu_plus_sh_lean<(int)gx::kT_Q5_K,    USE_XQ8><<<grid, 256, 0, s>>>(P); break;
        case (int)gx::kT_Q6_K:    k_moe_gu_plus_sh_lean<(int)gx::kT_Q6_K,    USE_XQ8><<<grid, 256, 0, s>>>(P); break;
        default:                  k_moe_gu_plus_sh_lean<0,                    USE_XQ8><<<grid, 256, 0, s>>>(P); break;
    }
    }
}

template <bool FUSE_AR>
static inline void launch_moe_down_plus_sh_lean(const LayerAddr& A, const Args& P, hipStream_t s) {
    if constexpr (gx::ActiveSpec::kFamily != gx::ModelFamily::kQwen4) {
        (void)A; (void)P; (void)s;
        return;
    } else {
    const unsigned grid = (unsigned)((kEmbd + 7) / 8);
    if (!A.ex_gb) {
        k_moe_down_plus_sh_lean<-1, FUSE_AR><<<grid, 256, 0, s>>>(P);
        return;
    }
    switch ((int)A.ex_dt) {
        case (int)gx::kT_IQ2_S:   k_moe_down_plus_sh_lean<(int)gx::kT_IQ2_S,   FUSE_AR><<<grid, 256, 0, s>>>(P); break;
        case (int)gx::kT_IQ3_S:   k_moe_down_plus_sh_lean<(int)gx::kT_IQ3_S,   FUSE_AR><<<grid, 256, 0, s>>>(P); break;
        case (int)gx::kT_IQ3_XXS: k_moe_down_plus_sh_lean<(int)gx::kT_IQ3_XXS, FUSE_AR><<<grid, 256, 0, s>>>(P); break;
        case (int)gx::kT_IQ4_NL:  k_moe_down_plus_sh_lean<(int)gx::kT_IQ4_NL,  FUSE_AR><<<grid, 256, 0, s>>>(P); break;
        case (int)gx::kT_IQ4_XS:  k_moe_down_plus_sh_lean<(int)gx::kT_IQ4_XS,  FUSE_AR><<<grid, 256, 0, s>>>(P); break;
        case (int)gx::kT_Q2_0:    k_moe_down_plus_sh_lean<(int)gx::kT_Q2_0,    FUSE_AR><<<grid, 256, 0, s>>>(P); break;
        case (int)gx::kT_Q5_0:    k_moe_down_plus_sh_lean<(int)gx::kT_Q5_0,    FUSE_AR><<<grid, 256, 0, s>>>(P); break;
        case (int)gx::kT_Q5_1:    k_moe_down_plus_sh_lean<(int)gx::kT_Q5_1,    FUSE_AR><<<grid, 256, 0, s>>>(P); break;
        case (int)gx::kT_Q4_K:    k_moe_down_plus_sh_lean<(int)gx::kT_Q4_K,    FUSE_AR><<<grid, 256, 0, s>>>(P); break;
        case (int)gx::kT_Q5_K:    k_moe_down_plus_sh_lean<(int)gx::kT_Q5_K,    FUSE_AR><<<grid, 256, 0, s>>>(P); break;
        case (int)gx::kT_Q6_K:    k_moe_down_plus_sh_lean<(int)gx::kT_Q6_K,    FUSE_AR><<<grid, 256, 0, s>>>(P); break;
        default:                  k_moe_down_plus_sh_lean<0,                  FUSE_AR><<<grid, 256, 0, s>>>(P); break;
    }
    }
}

}  // namespace lean_moe
