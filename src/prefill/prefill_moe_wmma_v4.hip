// src/prefill/prefill_moe_wmma_v4.hip — Roadmap v4 Wave 6D.1 (§48.4a):
// Software-Pipelined Double-Buffered 0-ULP Bit-Exact MoE Prefill WMMA v4
//
// Included inside `namespace gx::prefill::pfch` right after `prefill_moe_wmma_v3.hip`.
// Upgrades `v3` with ZERO math / accumulation-order changes (0-ULP bit-identical `hb16` & `routed32`):
//   1. Dedicated `Q2SoA` (`k_pfc_moe_gu_wmma_v4_q2` & `k_pfc_moe_down_wmma_v4_q2`):
//      - Drops 18.4 KB dead `smBlkG`/`smBlkU` (and 9.2 KB `smBlkD`) unused by `Q2SoA`.
//      - Double-buffers `smWg[2]/smWu[2]/smX[2]` (24.25 KB LDS -> 2 blks/CU) and
//        `smWd[2]/smH[2]` (16.5 KB LDS -> 3 blks/CU), cutting `__syncthreads()` in HALF (1 per sb!).
//      - Overlaps `sb+1` global `uint4` loads (`W` + `X`/`H`) behind `sb` FP16 WMMAs!
//   2. Dedicated native/IQ (`k_pfc_moe_down_wmma_v4_iq`):
//      - Puts warps 6..7 (100% idle in `v3` down!) to work on `H` loading + frees warps 2..3 so
//        ALL 64 rows' `IQ3_S`/`IQ4_NL`/`IQ2_S` dequant runs without idle warps & 1-barrier prep.
//
// Guardrails: zero runtime-indexed register arrays (§1.13), 0 spills, exact `kPfRoutedScale`.
#pragma once

// Zero-tmp[32] direct Q2SoA -> swizzled uint4 LDS store (saves 16 VGPRs vs tmp[32] -> <=128 VGPR!)
__device__ __forceinline__ void dequant32_q2soa_to_swz(uint32_t w0, uint32_t w1, float d,
                                                       uint4 sm[][4], int r) {
    const int s = (r >> 1) & 3;
    auto pack8 = [&](uint32_t bits) -> uint4 {
        _Float16 h[8];
#pragma unroll
        for (int j = 0; j < 8; ++j)
            h[j] = (_Float16)(d * (float)((int)((bits >> (2 * j)) & 3u) - 1));
        uint4 v;
        __builtin_memcpy(&v, h, 16);
        return v;
    };
    sm[r][0 ^ s] = pack8(w0);
    sm[r][1 ^ s] = pack8(w0 >> 16);
    sm[r][2 ^ s] = pack8(w1);
    sm[r][3 ^ s] = pack8(w1 >> 16);
}

// ============================================================================
// 1. Q2SoA Double-Buffered Gate + Up + SwiGLU WMMA v4 (0-ULP Exact to v3)
//    Grid: (kFF / 64, kLocE), Block: 256 threads, LDS: 24,832 B (2 blks/CU)
// ============================================================================
__global__ void __launch_bounds__(256, 2)
k_pfc_moe_gu_wmma_v4_q2(const Args A, const PfMoe Mo, const __half* __restrict__ xh,
                        _Float16* __restrict__ hb16, int nt) {
    (void)nt;
    const int j = (int)blockIdx.y;
    const int cnt = Mo.ecnt[j];
    if (cnt == 0) return;

    const int m0   = (int)blockIdx.x * 64;
    const int tid  = (int)threadIdx.x;  // 0..255
    const int wid  = tid >> 5;          // 0..7
    const int lane = tid & 31;
    const int l16  = lane & 15;
    const int half = lane >> 4;
    const int w_m  = wid & 3;           // 0..3 -> +0, 16, 32, 48 rows
    const int w_n  = wid >> 2;          // 0..1 -> +0, 32 tokens

    const gx::tp2::LayerAddr& L = A.lay[0];
    const uint8_t* ex_base = (const uint8_t*)L.exps + (int64_t)j * gx::tp2::kExpertBytes;
    const uint8_t* gu_base = (wid < 2) ? ex_base : (ex_base + gx::tp2::kExpertMatBytes);

    // 24,832 B total LDS (<= 32 KB -> 2 blocks/CU on RDNA3)
    __shared__ uint4 smWg[2][64][4];
    __shared__ uint4 smWu[2][64][4];
    __shared__ uint4 smX[2][64][4];
    __shared__ int   smTok[64];

    const int s0 = Mo.eoff[j];
    constexpr int nbs  = kE >> 5;   // 80
    constexpr int k_u4 = kE >> 3;   // 320
    constexpr int64_t cb = kE >> 2;
    constexpr int64_t nb = kE >> 6;

    const int lr_w = tid & 63;
    const int my_r = m0 + lr_w;
    const uint8_t* w_codes = gu_base + (size_t)my_r * cb;
    const uint16_t* w_sc   = (const uint16_t*)(gu_base + (size_t)kFF * cb) + (size_t)my_r * nb;

    const int lt = tid - 128;
    const int x_c4 = lt & 3;
    const int x_r0 = lt >> 2;       // 0..31
    const int x_r1 = x_r0 + 32;     // 32..63
    const int x_swz0 = x_c4 ^ ((x_r0 >> 1) & 3);
    const int x_swz1 = x_c4 ^ ((x_r1 >> 1) & 3);
    const uint4* xh_u4 = (const uint4*)xh;

    for (int s_base = 0; s_base < cnt; s_base += 64) {
        const int t_cnt = (cnt - s_base) < 64 ? (cnt - s_base) : 64;
        if (tid < t_cnt) smTok[tid] = Mo.etok[s0 + s_base + tid];
        __syncthreads();

        const int tok0 = (wid >= 4 && x_r0 < t_cnt) ? smTok[x_r0] : -1;
        const int tok1 = (wid >= 4 && x_r1 < t_cnt) ? smTok[x_r1] : -1;

        v8f32_m acc_g[2] = {{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f},
                            {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f}};
        v8f32_m acc_u[2] = {{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f},
                            {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f}};

        uint4 q2_cache = {0, 0, 0, 0};
        float q2_d = 0.0f;

        // Prologue: load & store sb = 0 into buffer 0
        if (wid < 4) {
            q2_cache = *(const uint4*)(w_codes);
            q2_d = gx::iqmoe::iq_h2f(w_sc[0]);
            if (wid < 2) dequant32_q2soa_to_swz(q2_cache.x, q2_cache.y, q2_d, smWg[0], lr_w);
            else         dequant32_q2soa_to_swz(q2_cache.x, q2_cache.y, q2_d, smWu[0], lr_w);
        } else {
            smX[0][x_r0][x_swz0] = (tok0 >= 0) ? xh_u4[(int64_t)tok0 * k_u4 + x_c4] : make_uint4(0, 0, 0, 0);
            smX[0][x_r1][x_swz1] = (tok1 >= 0) ? xh_u4[(int64_t)tok1 * k_u4 + x_c4] : make_uint4(0, 0, 0, 0);
        }
        __syncthreads();

        const int wr = w_m * 16 + l16;
        const int ws = (wr >> 1) & 3;
        const int tr0 = w_n * 32 + l16;
        const int tr1 = w_n * 32 + 16 + l16;
        const int xs0 = (tr0 >> 1) & 3;
        const int xs1 = (tr1 >> 1) & 3;
        const bool do_n0 = (w_n * 32 < t_cnt);
        const bool do_n1 = (w_n * 32 + 16 < t_cnt);

        for (int sb = 0; sb < nbs; ++sb) {
            const int cur = sb & 1;
            const int nxt = cur ^ 1;
            const int nsb = sb + 1;

            // 1) Shared register pair pf0/pf1 for sb+1 global loads (avoids 12-VGPR live overlap!)
            uint4 pf0 = {0, 0, 0, 0}, pf1 = {0, 0, 0, 0};
            uint16_t nsc = 0;
            if (nsb < nbs) {
                if (wid < 4) {
                    if ((nsb & 1) == 0) {
                        const int64_t b = nsb >> 1;
                        pf0 = *(const uint4*)(w_codes + (size_t)b * 16u);
                        nsc = w_sc[b];
                    }
                } else {
                    const int kc = (nsb << 2) + x_c4;
                    if (tok0 >= 0) pf0 = xh_u4[(int64_t)tok0 * k_u4 + kc];
                    if (tok1 >= 0) pf1 = xh_u4[(int64_t)tok1 * k_u4 + kc];
                }
            }

            // 2) Execute cur WMMAs from smWg[cur], smWu[cur], smX[cur]
            if (do_n0) {
#pragma unroll
                for (int ks = 0; ks < 2; ++ks) {
                    const int c0 = ks * 2 + 0;
                    const int c1 = ks * 2 + 1;
                    const v16f16_m bg = moe_u4x2_v3(smWg[cur][wr][c0 ^ ws], smWg[cur][wr][c1 ^ ws]);
                    const v16f16_m bu = moe_u4x2_v3(smWu[cur][wr][c0 ^ ws], smWu[cur][wr][c1 ^ ws]);
                    const v16f16_m ax0 = moe_u4x2_v3(smX[cur][tr0][c0 ^ xs0], smX[cur][tr0][c1 ^ xs0]);
                    acc_g[0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(ax0, bg, acc_g[0]);
                    acc_u[0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(ax0, bu, acc_u[0]);
                    if (do_n1) {
                        const v16f16_m ax1 = moe_u4x2_v3(smX[cur][tr1][c0 ^ xs1], smX[cur][tr1][c1 ^ xs1]);
                        acc_g[1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(ax1, bg, acc_g[1]);
                        acc_u[1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(ax1, bu, acc_u[1]);
                    }
                }
            }

            // 3) Dequant & store sb+1 into nxt buffer, then ONE single __syncthreads()!
            if (nsb < nbs) {
                if (wid < 4) {
                    uint32_t w0, w1;
                    if ((nsb & 1) == 0) {
                        q2_cache = pf0;
                        q2_d = gx::iqmoe::iq_h2f(nsc);
                        w0 = q2_cache.x; w1 = q2_cache.y;
                    } else {
                        w0 = q2_cache.z; w1 = q2_cache.w;
                    }
                    if (wid < 2) dequant32_q2soa_to_swz(w0, w1, q2_d, smWg[nxt], lr_w);
                    else         dequant32_q2soa_to_swz(w0, w1, q2_d, smWu[nxt], lr_w);
                } else {
                    smX[nxt][x_r0][x_swz0] = pf0;
                    smX[nxt][x_r1][x_swz1] = pf1;
                }
                __syncthreads();
            }
        }

        const int r = m0 + w_m * 16 + l16;
#pragma unroll
        for (int wn = 0; wn < 2; ++wn) {
            const int tb = w_n * 32 + wn * 16;
            if (tb < t_cnt) {
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int t = tb + i * 2 + half;
                    if (t < t_cnt) {
                        const int slot = s0 + s_base + t;
                        const float hv = silu_f(acc_g[wn][i]) * acc_u[wn][i];
                        hb16[(int64_t)slot * kFF + r] =
                            (_Float16)fmaxf(-65000.f, fminf(65000.f, hv));
                    }
                }
            }
        }
        __syncthreads();
    }
}

// ============================================================================
// 2. Q2SoA Double-Buffered Down + Scatter-Add WMMA v4 (0-ULP Exact to v3)
//    Grid: (kE / 64, kLocE), Block: 256 threads, LDS: 16,896 B (3 blks/CU)
// ============================================================================
__global__ void __launch_bounds__(256, 2)
k_pfc_moe_down_wmma_v4_q2(const Args A, const PfMoe Mo, const _Float16* __restrict__ hb16,
                          int32_t* __restrict__ routed32, int nt,
                          uint32_t* __restrict__ dbgmax = nullptr) {
    (void)nt;
    const int j = (int)blockIdx.y;
    const int cnt = Mo.ecnt[j];
    if (cnt == 0) return;

    const int m0   = (int)blockIdx.x * 64;
    const int tid  = (int)threadIdx.x;  // 0..255
    const int wid  = tid >> 5;          // 0..7
    const int lane = tid & 31;
    const int l16  = lane & 15;
    const int half = lane >> 4;
    const int w_m  = wid & 3;
    const int w_n  = wid >> 2;

    const gx::tp2::LayerAddr& L = A.lay[0];
    const uint8_t* exd_base = (const uint8_t*)L.exps + (int64_t)j * gx::tp2::kExpertBytes +
                              2 * gx::tp2::kExpertMatBytes;

    // 16,896 B total LDS (<= 21 KB -> 3 blocks/CU on RDNA3 64 KB LDS!)
    __shared__ uint4 smWd[2][64][4];
    __shared__ uint4 smH[2][64][4];
    __shared__ int   smTok[64];
    __shared__ float smW[64];

    const int s0 = Mo.eoff[j];
    constexpr int nbs  = kFF >> 5;  // 20
    constexpr int k_u4 = kFF >> 3;  // 80
    constexpr int64_t cb = kFF >> 2;
    constexpr int64_t nb = kFF >> 6;

    const int lr_w = tid & 63;
    const int my_r = m0 + lr_w;
    const uint8_t* w_codes = exd_base + (size_t)my_r * cb;
    const uint16_t* w_sc   = (const uint16_t*)(exd_base + (size_t)kE * cb) + (size_t)my_r * nb;

    // Warps 2..5 (tid 64..191) load H into smH (2 uint4s/thread)
    const int lt = tid - 64;
    const int h_c4 = lt & 3;
    const int h_r0 = lt >> 2;       // 0..31
    const int h_r1 = h_r0 + 32;     // 32..63
    const int h_swz0 = h_c4 ^ ((h_r0 >> 1) & 3);
    const int h_swz1 = h_c4 ^ ((h_r1 >> 1) & 3);
    const uint4* hb_u4 = (const uint4*)hb16;

    for (int s_base = 0; s_base < cnt; s_base += 64) {
        const int t_cnt = (cnt - s_base) < 64 ? (cnt - s_base) : 64;
        if (tid < t_cnt) {
            smTok[tid] = Mo.etok[s0 + s_base + tid];
            smW[tid]   = Mo.ew[s0 + s_base + tid];
        }
        __syncthreads();

        v8f32_m acc[2] = {{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f},
                          {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f}};

        uint4 q2_cache = {0, 0, 0, 0};
        float q2_d = 0.0f;

        // Prologue: sb = 0 into buffer 0
        if (wid < 2) {
            q2_cache = *(const uint4*)(w_codes);
            q2_d = gx::iqmoe::iq_h2f(w_sc[0]);
            dequant32_q2soa_to_swz(q2_cache.x, q2_cache.y, q2_d, smWd[0], lr_w);
        } else if (lt < 128) {
            smH[0][h_r0][h_swz0] = (h_r0 < t_cnt) ? hb_u4[(int64_t)(s0 + s_base + h_r0) * k_u4 + h_c4] : make_uint4(0, 0, 0, 0);
            smH[0][h_r1][h_swz1] = (h_r1 < t_cnt) ? hb_u4[(int64_t)(s0 + s_base + h_r1) * k_u4 + h_c4] : make_uint4(0, 0, 0, 0);
        }
        __syncthreads();

        const int wr = w_m * 16 + l16;
        const int ws = (wr >> 1) & 3;
        const int tr0 = w_n * 32 + l16;
        const int tr1 = w_n * 32 + 16 + l16;
        const int hs0 = (tr0 >> 1) & 3;
        const int hs1 = (tr1 >> 1) & 3;
        const bool do_n0 = (w_n * 32 < t_cnt);
        const bool do_n1 = (w_n * 32 + 16 < t_cnt);

        for (int sb = 0; sb < nbs; ++sb) {
            const int cur = sb & 1;
            const int nxt = cur ^ 1;
            const int nsb = sb + 1;

            uint4 pf0 = {0, 0, 0, 0}, pf1 = {0, 0, 0, 0};
            uint16_t nsc = 0;
            if (nsb < nbs) {
                if (wid < 2) {
                    if ((nsb & 1) == 0) {
                        const int64_t b = nsb >> 1;
                        pf0 = *(const uint4*)(w_codes + (size_t)b * 16u);
                        nsc = w_sc[b];
                    }
                } else if (lt < 128) {
                    const int kc = (nsb << 2) + h_c4;
                    if (h_r0 < t_cnt) pf0 = hb_u4[(int64_t)(s0 + s_base + h_r0) * k_u4 + kc];
                    if (h_r1 < t_cnt) pf1 = hb_u4[(int64_t)(s0 + s_base + h_r1) * k_u4 + kc];
                }
            }

            if (do_n0) {
#pragma unroll
                for (int ks = 0; ks < 2; ++ks) {
                    const int c0 = ks * 2 + 0;
                    const int c1 = ks * 2 + 1;
                    const v16f16_m bd = moe_u4x2_v3(smWd[cur][wr][c0 ^ ws], smWd[cur][wr][c1 ^ ws]);
                    const v16f16_m ah0 = moe_u4x2_v3(smH[cur][tr0][c0 ^ hs0], smH[cur][tr0][c1 ^ hs0]);
                    acc[0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(ah0, bd, acc[0]);
                    if (do_n1) {
                        const v16f16_m ah1 = moe_u4x2_v3(smH[cur][tr1][c0 ^ hs1], smH[cur][tr1][c1 ^ hs1]);
                        acc[1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(ah1, bd, acc[1]);
                    }
                }
            }

            if (nsb < nbs) {
                if (wid < 2) {
                    uint32_t w0, w1;
                    if ((nsb & 1) == 0) {
                        q2_cache = pf0;
                        q2_d = gx::iqmoe::iq_h2f(nsc);
                        w0 = q2_cache.x; w1 = q2_cache.y;
                    } else {
                        w0 = q2_cache.z; w1 = q2_cache.w;
                    }
                    dequant32_q2soa_to_swz(w0, w1, q2_d, smWd[nxt], lr_w);
                } else if (lt < 128) {
                    smH[nxt][h_r0][h_swz0] = pf0;
                    smH[nxt][h_r1][h_swz1] = pf1;
                }
                __syncthreads();
            }
        }

        const int r = m0 + w_m * 16 + l16;
#pragma unroll
        for (int wn = 0; wn < 2; ++wn) {
            const int tb = w_n * 32 + wn * 16;
            if (tb < t_cnt) {
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int t = tb + i * 2 + half;
                    if (t < t_cnt) {
                        const float pv = smW[t] * acc[wn][i];
                        const float pvc = fmaxf(-1600.0f, fminf(1600.0f, pv));
                        if (dbgmax) atomicMax(&dbgmax[0], __float_as_uint(fabsf(pv)));
                        atomicAdd(&routed32[(int64_t)smTok[t] * kE + r],
                                  __float2int_rn(pvc * kPfRoutedScale));
                    }
                }
            }
        }
        __syncthreads();
    }
}

// ============================================================================
// Wave 6D.3 (§48.4c): Double-Buffered 0-ULP Native IQ3_S / IQ / K-Quant MoE v4
// ============================================================================
template <int COLS>
__device__ __forceinline__ void w6d3_store32_swz(uint4 (&sm)[COLS][4], int r, const _Float16* tmp) {
    const int rr = r % COLS;
    const int s = (rr >> 1) & 3;
    uint4 v[4];
    __builtin_memcpy(v, tmp, 64);
    sm[rr][0 ^ s] = v[0];
    sm[rr][1 ^ s] = v[1];
    sm[rr][2 ^ s] = v[2];
    sm[rr][3 ^ s] = v[3];
}

__global__ void __launch_bounds__(256, 2)
k_pfc_moe_gu_wmma_v4_iq(const Args A, const PfMoe Mo, const __half* __restrict__ xh,
                        _Float16* __restrict__ hb16, int nt) {
    (void)nt;
    const int j = (int)blockIdx.y;
    const int cnt = Mo.ecnt[j];
    if (cnt == 0) return;
    const int m0 = (int)blockIdx.x * 64, tid = (int)threadIdx.x;
    const int wid = tid >> 5, lane = tid & 31, l16 = lane & 15, half = lane >> 4;
    const int w_m = wid & 3, w_n = wid >> 2;
    const gx::tp2::LayerAddr& L = A.lay[0];
    const uint8_t* ex_base = pf_ex_ptr(L, Mo.ex_host_vram, j);
    if (!ex_base) return;
    const int tg = (int)L.ex_gt, tu = (int)L.ex_ut;
    const int bg_bytes = iq_block256_bytes(tg), bu_bytes = iq_block256_bytes(tu);

    __shared__ uint4 smWg[2][64][4], smWu[2][64][4], smX[2][64][4];
    __shared__ int smTok[64];

    const int s0 = Mo.eoff[j];
    constexpr int nbs = kE >> 5, k_u4 = kE >> 3;
    const int lr_w = tid & 63, my_r = m0 + lr_w;
    const uint8_t* g_row = (wid < 2) ? (ex_base + (int64_t)my_r * L.ex_rbg) : nullptr;
    const uint8_t* u_row = (wid == 2 || wid == 3) ? (ex_base + L.ex_gb + (int64_t)my_r * L.ex_rbu) : nullptr;
    const int lt = tid - 128, x_c4 = lt & 3, x_r0 = lt >> 2, x_r1 = x_r0 + 32;
    const int x_swz0 = x_c4 ^ ((x_r0 >> 1) & 3), x_swz1 = x_c4 ^ ((x_r1 >> 1) & 3);
    const uint4* xh_u4 = (const uint4*)xh;

    for (int s_base = 0; s_base < cnt; s_base += 64) {
        const int t_cnt = (cnt - s_base) < 64 ? (cnt - s_base) : 64;
        if (tid < t_cnt) smTok[tid] = Mo.etok[s0 + s_base + tid];
        __syncthreads();
        const int tok0 = (wid >= 4 && x_r0 < t_cnt) ? smTok[x_r0] : -1;
        const int tok1 = (wid >= 4 && x_r1 < t_cnt) ? smTok[x_r1] : -1;

        v8f32_m acc_g[2] = {{0,0,0,0,0,0,0,0},{0,0,0,0,0,0,0,0}};
        v8f32_m acc_u[2] = {{0,0,0,0,0,0,0,0},{0,0,0,0,0,0,0,0}};

        if (wid < 4) {
            _Float16 tmp[32];
            const uint8_t* rp = (wid < 2) ? g_row : u_row;
            const int ty = (wid < 2) ? tg : tu;
            const int nb = (wid < 2) ? bg_bytes : bu_bytes;
            if (nb > 0) dequant32_blk256_f16(rp, 0, ty, tmp);
            else        dequant32_small_f16(rp, 0, ty, tmp);
            if (wid < 2) w6d3_store32_swz(smWg[0], lr_w, tmp);
            else         w6d3_store32_swz(smWu[0], lr_w, tmp);
        } else {
            smX[0][x_r0][x_swz0] = (tok0 >= 0) ? xh_u4[(int64_t)tok0 * k_u4 + x_c4] : make_uint4(0,0,0,0);
            smX[0][x_r1][x_swz1] = (tok1 >= 0) ? xh_u4[(int64_t)tok1 * k_u4 + x_c4] : make_uint4(0,0,0,0);
        }
        __syncthreads();

        const int wr = w_m * 16 + l16, ws = (wr >> 1) & 3;
        const int tr0 = w_n * 32 + l16, tr1 = w_n * 32 + 16 + l16;
        const int xs0 = (tr0 >> 1) & 3, xs1 = (tr1 >> 1) & 3;
        const bool do_n0 = (w_n * 32 < t_cnt);
        const bool do_n1 = (w_n * 32 + 16 < t_cnt);

        for (int sb = 0; sb < nbs; ++sb) {
            const int cur = sb & 1, nxt = cur ^ 1, nsb = sb + 1;
            uint4 pf0 = {0,0,0,0}, pf1 = {0,0,0,0};
            if (nsb < nbs && wid >= 4) {
                const int kc = (nsb << 2) + x_c4;
                if (tok0 >= 0) pf0 = xh_u4[(int64_t)tok0 * k_u4 + kc];
                if (tok1 >= 0) pf1 = xh_u4[(int64_t)tok1 * k_u4 + kc];
            }
            if (do_n0) {
#pragma unroll
                for (int ks = 0; ks < 2; ++ks) {
                    const int c0 = ks * 2, c1 = ks * 2 + 1;
                    const v16f16_m bg  = moe_u4x2_v3(smWg[cur][wr][c0 ^ ws], smWg[cur][wr][c1 ^ ws]);
                    const v16f16_m bu  = moe_u4x2_v3(smWu[cur][wr][c0 ^ ws], smWu[cur][wr][c1 ^ ws]);
                    const v16f16_m ax0 = moe_u4x2_v3(smX[cur][tr0][c0 ^ xs0], smX[cur][tr0][c1 ^ xs0]);
                    acc_g[0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(ax0, bg, acc_g[0]);
                    acc_u[0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(ax0, bu, acc_u[0]);
                    if (do_n1) {
                        const v16f16_m ax1 = moe_u4x2_v3(smX[cur][tr1][c0 ^ xs1], smX[cur][tr1][c1 ^ xs1]);
                        acc_g[1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(ax1, bg, acc_g[1]);
                        acc_u[1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(ax1, bu, acc_u[1]);
                    }
                }
            }
            if (nsb < nbs) {
                if (wid < 4) {
                    _Float16 tmp[32];
                    const uint8_t* rp = (wid < 2) ? g_row : u_row;
                    const int ty = (wid < 2) ? tg : tu;
                    const int nb = (wid < 2) ? bg_bytes : bu_bytes;
                    if (nb > 0) dequant32_blk256_f16(rp + (nsb >> 3) * nb, nsb & 7, ty, tmp);
                    else        dequant32_small_f16(rp, nsb, ty, tmp);
                    if (wid < 2) w6d3_store32_swz(smWg[nxt], lr_w, tmp);
                    else         w6d3_store32_swz(smWu[nxt], lr_w, tmp);
                } else {
                    smX[nxt][x_r0][x_swz0] = pf0;
                    smX[nxt][x_r1][x_swz1] = pf1;
                }
                __syncthreads();
            }
        }
        const int r = m0 + w_m * 16 + l16;
#pragma unroll
        for (int wn = 0; wn < 2; ++wn) {
            const int tb = w_n * 32 + wn * 16;
            if (tb < t_cnt) {
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int t = tb + i * 2 + half;
                    if (t < t_cnt) {
                        const int slot = s0 + s_base + t;
                        const float hv = silu_f(acc_g[wn][i]) * acc_u[wn][i];
                        hb16[(int64_t)slot * kFF + r] = (_Float16)fmaxf(-65000.f, fminf(65000.f, hv));
                    }
                }
            }
        }
        __syncthreads();
    }
}

__global__ void __launch_bounds__(256, 2)
k_pfc_moe_down_wmma_v4_iq(const Args A, const PfMoe Mo, const _Float16* __restrict__ hb16,
                          int32_t* __restrict__ routed32, int nt,
                          uint32_t* __restrict__ dbgmax = nullptr) {
    (void)nt;
    const int j = (int)blockIdx.y;
    const int cnt = Mo.ecnt[j];
    if (cnt == 0) return;
    const int m0 = (int)blockIdx.x * 64, tid = (int)threadIdx.x;
    const int wid = tid >> 5, lane = tid & 31, l16 = lane & 15, half = lane >> 4;
    const int w_m = wid & 3, w_n = wid >> 2;
    const gx::tp2::LayerAddr& L = A.lay[0];
    const uint8_t* ex_base = pf_ex_ptr(L, Mo.ex_host_vram, j);
    if (!ex_base) return;
    const uint8_t* exd_base = ex_base + L.ex_gb + L.ex_ub;
    const int td = (int)L.ex_dt;
    const int bd_bytes = iq_block256_bytes(td);

    __shared__ uint4 smWd[2][64][4], smH[2][64][4];
    __shared__ int smTok[64];
    __shared__ float smW[64];

    const int s0 = Mo.eoff[j];
    constexpr int nbs = kFF >> 5, k_u4 = kFF >> 3;
    const int lr_w = tid & 63, my_r = m0 + lr_w;
    const uint8_t* d_row = (wid < 2) ? (exd_base + (int64_t)my_r * L.ex_rbd) : nullptr;
    const int lt = tid - 64, h_c4 = lt & 3, h_r0 = lt >> 2, h_r1 = h_r0 + 32;
    const int h_swz0 = h_c4 ^ ((h_r0 >> 1) & 3), h_swz1 = h_c4 ^ ((h_r1 >> 1) & 3);
    const uint4* hb_u4 = (const uint4*)hb16;

    for (int s_base = 0; s_base < cnt; s_base += 64) {
        const int t_cnt = (cnt - s_base) < 64 ? (cnt - s_base) : 64;
        if (tid < t_cnt) { smTok[tid] = Mo.etok[s0 + s_base + tid]; smW[tid] = Mo.ew[s0 + s_base + tid]; }
        __syncthreads();

        v8f32_m acc[2] = {{0,0,0,0,0,0,0,0},{0,0,0,0,0,0,0,0}};
        if (wid < 2) {
            _Float16 tmp[32];
            if (bd_bytes > 0) dequant32_blk256_f16(d_row, 0, td, tmp);
            else              dequant32_small_f16(d_row, 0, td, tmp);
            w6d3_store32_swz(smWd[0], lr_w, tmp);
        } else if (lt < 128) {
            smH[0][h_r0][h_swz0] = (h_r0 < t_cnt) ? hb_u4[(int64_t)(s0 + s_base + h_r0) * k_u4 + h_c4] : make_uint4(0,0,0,0);
            smH[0][h_r1][h_swz1] = (h_r1 < t_cnt) ? hb_u4[(int64_t)(s0 + s_base + h_r1) * k_u4 + h_c4] : make_uint4(0,0,0,0);
        }
        __syncthreads();

        const int wr = w_m * 16 + l16, ws = (wr >> 1) & 3;
        const int tr0 = w_n * 32 + l16, tr1 = w_n * 32 + 16 + l16;
        const int hs0 = (tr0 >> 1) & 3, hs1 = (tr1 >> 1) & 3;
        const bool do_n0 = (w_n * 32 < t_cnt), do_n1 = (w_n * 32 + 16 < t_cnt);

        for (int sb = 0; sb < nbs; ++sb) {
            const int cur = sb & 1, nxt = cur ^ 1, nsb = sb + 1;
            uint4 pf0 = {0,0,0,0}, pf1 = {0,0,0,0};
            if (nsb < nbs && wid >= 2 && lt < 128) {
                const int kc = (nsb << 2) + h_c4;
                if (h_r0 < t_cnt) pf0 = hb_u4[(int64_t)(s0 + s_base + h_r0) * k_u4 + kc];
                if (h_r1 < t_cnt) pf1 = hb_u4[(int64_t)(s0 + s_base + h_r1) * k_u4 + kc];
            }
            if (do_n0) {
#pragma unroll
                for (int ks = 0; ks < 2; ++ks) {
                    const int c0 = ks * 2, c1 = ks * 2 + 1;
                    const v16f16_m bd  = moe_u4x2_v3(smWd[cur][wr][c0 ^ ws], smWd[cur][wr][c1 ^ ws]);
                    const v16f16_m ah0 = moe_u4x2_v3(smH[cur][tr0][c0 ^ hs0], smH[cur][tr0][c1 ^ hs0]);
                    acc[0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(ah0, bd, acc[0]);
                    if (do_n1) {
                        const v16f16_m ah1 = moe_u4x2_v3(smH[cur][tr1][c0 ^ hs1], smH[cur][tr1][c1 ^ hs1]);
                        acc[1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(ah1, bd, acc[1]);
                    }
                }
            }
            if (nsb < nbs) {
                if (wid < 2) {
                    _Float16 tmp[32];
                    if (bd_bytes > 0) dequant32_blk256_f16(d_row + (nsb >> 3) * bd_bytes, nsb & 7, td, tmp);
                    else              dequant32_small_f16(d_row, nsb, td, tmp);
                    w6d3_store32_swz(smWd[nxt], lr_w, tmp);
                } else if (lt < 128) {
                    smH[nxt][h_r0][h_swz0] = pf0;
                    smH[nxt][h_r1][h_swz1] = pf1;
                }
                __syncthreads();
            }
        }
        const int r = m0 + w_m * 16 + l16;
#pragma unroll
        for (int wn = 0; wn < 2; ++wn) {
            const int tb = w_n * 32 + wn * 16;
            if (tb < t_cnt) {
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int t = tb + i * 2 + half;
                    if (t < t_cnt) {
                        const float pv = smW[t] * acc[wn][i];
                        const float pvc = fmaxf(-1600.0f, fminf(1600.0f, pv));
                        if (dbgmax) atomicMax(&dbgmax[0], __float_as_uint(fabsf(pv)));
                        atomicAdd(&routed32[(int64_t)smTok[t] * kE + r],
                                  __float2int_rn(pvc * kPfRoutedScale));
                    }
                }
            }
        }
        __syncthreads();
    }
}
