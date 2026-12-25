// plans/prefill_moe_wmma_v3.hip — Fast BM=64 XOR-Swizzled uint4-LDS RDNA3 MoE Prefill WMMA
//
// Included inside namespace gx::prefill::pfch (right after k_pfc_moe_down_wmma).
// Upgrades v2 (6,734 ms = 40.9% of IQ3_S 34K prefill) with four zero-math-change wins:
//   1. BM=64, BN=64, 256 threads (4x2 warp grid): 2x fewer redundant activation reads across experts
//      (grid.x: 20 -> 10 on gate/up, 80 -> 40 on down) and 2x more dequant warps (64 rows in parallel!)
//   2. 128-bit uint4 (ds_load_b128 / ds_store_b128) XOR-swizzled LDS (c ^ ((r >> 1) & 3)),
//      replacing 64 scalar ds_load_u16 ops/step with 8 bank-conflict-free ds_load_b128 ops!
//   3. Reads pre-cast f16 C.xh directly (zero float4->f16 conversion inside 2,560 blocks)
//      and writes/reads Mo.hb as f16 (reusing Mo.hb storage, 2x smaller -> fits in 96 MB L3!)
//   4. Compact LDS: 30.25 KB on gu_v3 (2 blk/CU), 17.5 KB on down_v3 (3 blk/CU).
//
// Requires kFF % 64 == 0 (640) and kE % 64 == 0 (2560). Paired gu_v3 + down_v3 share f16 Mo.hb.
#pragma once

__device__ __forceinline__ v16f16_m moe_u4x2_v3(uint4 lo, uint4 hi) {
    v16f16_m out;
    uint4 pair[2] = {lo, hi};
    __builtin_memcpy(&out, pair, 32);
    return out;
}

__device__ __forceinline__ void moe_store32_swz(uint4 sm[][4], int r, const _Float16* tmp) {
    const int s = (r >> 1) & 3;
    uint4 v[4];
    __builtin_memcpy(v, tmp, 64);
    sm[r][0 ^ s] = v[0];
    sm[r][1 ^ s] = v[1];
    sm[r][2 ^ s] = v[2];
    sm[r][3 ^ s] = v[3];
}

// -----------------------------------------------------------------------------------------
// Gate + Up + SwiGLU WMMA v3 (f16 input xh -> f16 output hb16)
// Grid: (kFF / 64, kLocE), Block: 256 threads (8 warps = 4x2 warp grid)
// -----------------------------------------------------------------------------------------
__global__ void __launch_bounds__(256, 2)
k_pfc_moe_gu_wmma_v3(const Args A, const PfMoe Mo, const __half* __restrict__ xh,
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
    const bool native = (L.ex_gb != 0);
    const uint8_t* ex_base = native ? pf_ex_ptr(L, Mo.ex_host_vram, j)
                                    : ((const uint8_t*)L.exps + (int64_t)j * gx::tp2::kExpertBytes);
    const int tg = native ? (int)L.ex_gt : 0;
    const int tu = native ? (int)L.ex_ut : 0;
    const int bg_bytes = native ? iq_block256_bytes(tg) : 0;
    const int bu_bytes = native ? iq_block256_bytes(tu) : 0;

    // 30,976 B total LDS (<= 32 KB -> 2 blocks/CU on RDNA3 64 KB CU LDS)
    __shared__ uint4    smWg[64][4];
    __shared__ uint4    smWu[64][4];
    __shared__ uint4    smX[64][4];
    __shared__ uint32_t smBlkG[64][36];
    __shared__ uint32_t smBlkU[64][36];
    __shared__ int      smTok[64];

    const int s0 = Mo.eoff[j];
    constexpr int nbs  = kE >> 5;  // 80
    constexpr int k_u4 = kE >> 3;  // 320

    // Warps 0..1 (tid 0..63) own 64 gate rows; Warps 2..3 (tid 64..127) own 64 up rows
    const int lr_w = tid & 63;
    const int my_r = m0 + lr_w;
    const uint8_t* g_row = (native && wid < 2) ? (ex_base + (int64_t)my_r * L.ex_rbg) : nullptr;
    const uint8_t* u_row = (native && (wid == 2 || wid == 3))
                               ? (ex_base + L.ex_gb + (int64_t)my_r * L.ex_rbu)
                               : nullptr;

    // Warps 4..7 (tid 128..255) load 64x4 uint4s of f16 X (2 uint4s/thread)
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

        v8f32_m acc_g[2] = {{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f},
                            {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f}};
        v8f32_m acc_u[2] = {{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f},
                            {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f}};

        uint4 q2_cache = {0, 0, 0, 0};
        float q2_d = 0.0f;

        for (int sb = 0; sb < nbs; ++sb) {
            if (wid < 2) {
                _Float16 tmp[32];
                if (native) {
                    if (bg_bytes > 0) {
                        if ((sb & 7) == 0)
                            load_iq256_blk(g_row + (sb >> 3) * bg_bytes, (uint8_t*)smBlkG[lr_w], bg_bytes);
                        dequant32_blk256_f16((const uint8_t*)smBlkG[lr_w], sb & 7, tg, tmp);
                    } else {
                        dequant32_small_f16(g_row, sb, tg, tmp);
                    }
                } else {
                    if ((sb & 1) == 0) {
                        const int64_t b = sb >> 1;
                        constexpr int64_t cb = kE >> 2, nb = kE >> 6;
                        q2_cache = *(const uint4*)(ex_base + (size_t)my_r * cb + (size_t)b * 16u);
                        const uint16_t* sc = (const uint16_t*)(ex_base + (size_t)kFF * cb) + (size_t)my_r * nb;
                        q2_d = gx::iqmoe::iq_h2f(sc[b]);
                        dequant32_q2soa_cached_f16(q2_cache.x, q2_cache.y, q2_d, tmp);
                    } else {
                        dequant32_q2soa_cached_f16(q2_cache.z, q2_cache.w, q2_d, tmp);
                    }
                }
                moe_store32_swz(smWg, lr_w, tmp);
            } else if (wid < 4) {
                _Float16 tmp[32];
                if (native) {
                    if (bu_bytes > 0) {
                        if ((sb & 7) == 0)
                            load_iq256_blk(u_row + (sb >> 3) * bu_bytes, (uint8_t*)smBlkU[lr_w], bu_bytes);
                        dequant32_blk256_f16((const uint8_t*)smBlkU[lr_w], sb & 7, tu, tmp);
                    } else {
                        dequant32_small_f16(u_row, sb, tu, tmp);
                    }
                } else {
                    const uint8_t* ub = ex_base + gx::tp2::kExpertMatBytes;
                    if ((sb & 1) == 0) {
                        const int64_t b = sb >> 1;
                        constexpr int64_t cb = kE >> 2, nb = kE >> 6;
                        q2_cache = *(const uint4*)(ub + (size_t)my_r * cb + (size_t)b * 16u);
                        const uint16_t* sc = (const uint16_t*)(ub + (size_t)kFF * cb) + (size_t)my_r * nb;
                        q2_d = gx::iqmoe::iq_h2f(sc[b]);
                        dequant32_q2soa_cached_f16(q2_cache.x, q2_cache.y, q2_d, tmp);
                    } else {
                        dequant32_q2soa_cached_f16(q2_cache.z, q2_cache.w, q2_d, tmp);
                    }
                }
                moe_store32_swz(smWu, lr_w, tmp);
            } else {
                const int kc = (sb << 2) + x_c4;
                smX[x_r0][x_swz0] = (x_r0 < t_cnt)
                                        ? xh_u4[(int64_t)smTok[x_r0] * k_u4 + kc]
                                        : make_uint4(0, 0, 0, 0);
                smX[x_r1][x_swz1] = (x_r1 < t_cnt)
                                        ? xh_u4[(int64_t)smTok[x_r1] * k_u4 + kc]
                                        : make_uint4(0, 0, 0, 0);
            }
            __syncthreads();

            if (w_n * 32 < t_cnt) {
                const int wr = w_m * 16 + l16;
                const int ws = (wr >> 1) & 3;
#pragma unroll
                for (int ks = 0; ks < 2; ++ks) {
                    const int c0 = ks * 2 + 0;
                    const int c1 = ks * 2 + 1;
                    const v16f16_m bg = moe_u4x2_v3(smWg[wr][c0 ^ ws], smWg[wr][c1 ^ ws]);
                    const v16f16_m bu = moe_u4x2_v3(smWu[wr][c0 ^ ws], smWu[wr][c1 ^ ws]);
#pragma unroll
                    for (int wn = 0; wn < 2; ++wn) {
                        const int tb = w_n * 32 + wn * 16;
                        if (tb < t_cnt) {
                            const int tr = tb + l16;
                            const int xs = (tr >> 1) & 3;
                            const v16f16_m ax = moe_u4x2_v3(smX[tr][c0 ^ xs], smX[tr][c1 ^ xs]);
                            acc_g[wn] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(ax, bg, acc_g[wn]);
                            acc_u[wn] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(ax, bu, acc_u[wn]);
                        }
                    }
                }
            }
            __syncthreads();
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

// -----------------------------------------------------------------------------------------
// Down + Scatter-Add WMMA v3 (f16 input hb16 -> f32 routed)
// Grid: (kE / 64, kLocE), Block: 256 threads (8 warps = 4x2 warp grid)
// -----------------------------------------------------------------------------------------
__global__ void __launch_bounds__(256, 3)
k_pfc_moe_down_wmma_v3(const Args A, const PfMoe Mo, const _Float16* __restrict__ hb16,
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
    const bool native = (L.ex_gb != 0);
    const uint8_t* exd_base = native
        ? (pf_ex_ptr(L, Mo.ex_host_vram, j) + L.ex_gb + L.ex_ub)
        : ((const uint8_t*)L.exps + (int64_t)j * gx::tp2::kExpertBytes + 2 * gx::tp2::kExpertMatBytes);
    const int td = native ? (int)L.ex_dt : 0;
    const int bd_bytes = native ? iq_block256_bytes(td) : 0;

    // 17,920 B total LDS (17.5 KB -> 3 blocks/CU on RDNA3 64 KB CU LDS)
    __shared__ uint4    smWd[64][4];
    __shared__ uint4    smH[64][4];
    __shared__ uint32_t smBlkD[64][36];
    __shared__ int      smTok[64];
    __shared__ float    smW[64];

    const int s0 = Mo.eoff[j];
    constexpr int nbs  = kFF >> 5;  // 20
    constexpr int k_u4 = kFF >> 3;  // 80

    const int lr_w = tid & 63;
    const int my_r = m0 + lr_w;
    const uint8_t* d_row = (native && wid < 2) ? (exd_base + (int64_t)my_r * L.ex_rbd) : nullptr;

    // Warps 2..5 (tid 64..191) load 64x4 uint4s of f16 hb16 (2 uint4s/thread)
    const int lt = tid - 64;
    const int h_c4 = lt & 3;
    const int h_r0 = lt >> 2;       // 0..31 (valid for lt in 0..127)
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

        for (int sb = 0; sb < nbs; ++sb) {
            if (wid < 2) {
                _Float16 tmp[32];
                if (native) {
                    if (bd_bytes > 0) {
                        if ((sb & 7) == 0)
                            load_iq256_blk(d_row + (sb >> 3) * bd_bytes, (uint8_t*)smBlkD[lr_w], bd_bytes);
                        dequant32_blk256_f16((const uint8_t*)smBlkD[lr_w], sb & 7, td, tmp);
                    } else {
                        dequant32_small_f16(d_row, sb, td, tmp);
                    }
                } else {
                    if ((sb & 1) == 0) {
                        const int64_t b = sb >> 1;
                        constexpr int64_t cb = kFF >> 2, nb = kFF >> 6;
                        q2_cache = *(const uint4*)(exd_base + (size_t)my_r * cb + (size_t)b * 16u);
                        const uint16_t* sc = (const uint16_t*)(exd_base + (size_t)kE * cb) + (size_t)my_r * nb;
                        q2_d = gx::iqmoe::iq_h2f(sc[b]);
                        dequant32_q2soa_cached_f16(q2_cache.x, q2_cache.y, q2_d, tmp);
                    } else {
                        dequant32_q2soa_cached_f16(q2_cache.z, q2_cache.w, q2_d, tmp);
                    }
                }
                moe_store32_swz(smWd, lr_w, tmp);
            } else if (lt < 128) {
                const int kc = (sb << 2) + h_c4;
                smH[h_r0][h_swz0] = (h_r0 < t_cnt)
                                        ? hb_u4[(int64_t)(s0 + s_base + h_r0) * k_u4 + kc]
                                        : make_uint4(0, 0, 0, 0);
                smH[h_r1][h_swz1] = (h_r1 < t_cnt)
                                        ? hb_u4[(int64_t)(s0 + s_base + h_r1) * k_u4 + kc]
                                        : make_uint4(0, 0, 0, 0);
            }
            __syncthreads();

            if (w_n * 32 < t_cnt) {
                const int wr = w_m * 16 + l16;
                const int ws = (wr >> 1) & 3;
#pragma unroll
                for (int ks = 0; ks < 2; ++ks) {
                    const int c0 = ks * 2 + 0;
                    const int c1 = ks * 2 + 1;
                    const v16f16_m bd = moe_u4x2_v3(smWd[wr][c0 ^ ws], smWd[wr][c1 ^ ws]);
#pragma unroll
                    for (int wn = 0; wn < 2; ++wn) {
                        const int tb = w_n * 32 + wn * 16;
                        if (tb < t_cnt) {
                            const int tr = tb + l16;
                            const int hs = (tr >> 1) & 3;
                            const v16f16_m ah = moe_u4x2_v3(smH[tr][c0 ^ hs], smH[tr][c1 ^ hs]);
                            acc[wn] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(ah, bd, acc[wn]);
                        }
                    }
                }
            }
            __syncthreads();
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
                        // §45.7d: fixed-point atomic -> the ten-expert sum is integer and therefore
                        // identical no matter which CTA arrives first (a float atomicAdd is not).
                        // §45.7e: clamp before the fixed-point cast so int32 can never wrap modulo 2^32
                        // (the true |routed| on 4K prose is orders below this bound; measured in notes).
                        const float pv = smW[t] * acc[wn][i];
                        // 45.7h: bound so kTopK experts can never wrap int32_t at the 2^17 scale:
                        //   10 * 1600 * 131072 = 2,097,152,000 < INT32_MAX = 2,147,483,647
                        //   (INT32_MAX / (kTopK * kPfRoutedScale) = 1638.4), and 1600 is ~700x the
                        //   measured max|pv| = 2.24364 on Q2_0 4K real prose.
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

