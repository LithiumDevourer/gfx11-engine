// §44.30 Tier 2 — T=1 launch-collapse / kernel fusion + vectorized 1M QSA indexer.
//
// Included by tp2_forward.hip right after tp2_fast_decode.hip (all helpers in gx::tp2).
// Every fusion is gated by cached GX_T2_MASK (default 63 = all enabled) for zero-rebuild A/B
// and instant bisection:
//   bit 0 (1):  k_ar hcw=1 (fold 96 k_hc_write launches into k_ar / k_ar_b)
//   bit 1 (2):  k_hc_read_q8_fused / k_hc_read_q4_fused (96 x 4 -> 96 launches, -288)
//   bit 2 (4):  k_gdn_qkvz_conv (36 x 3 -> 36 launches, -72) + fused S-update/dot k_gdn_ssm_fused_t2
//   bit 3 (8):  k_qsa_qkv_fused (-24) + atomic-combine k_qsa_attn_split_comb (-12) + tmax=w[0] fix
//   bit 4 (16): k_router_sdot4_fused (-48) + k_moe_gu_plus_sh (-48..-144) + k_moe_down_plus_sh (-48..-96)
//   bit 5 (32): k_hc_mix_q8k_1 + k_head_hc_down_bf16 (-4) + vectorized k_idx_score_fast + radix k_idx_select_fast
//
// Total T=1 launch collapse on Q2_0 (--mode sdot4 --hc-quant q8): ~1,291 -> ~507 launches (-784).
// Total 1M decode indexer speedup: ~48 ms/tok -> ~1.1 ms/tok.
#pragma once

namespace gx {
namespace tp2 {

static inline int t2_mask() {
    static const int v = []() {
        const char* e = std::getenv("GX_T2_MASK");
        return e ? std::atoi(e) : 63;
    }();
    return v;
}

// RDNA3-coherent sense-reversing grid barrier (ACQ_REL + ACQUIRE emits L1 writeback + gl0 inv).
static __device__ unsigned int g_t2_gbar_cnt = 0u;
static __device__ unsigned int g_t2_gbar_gen = 0u;

GXK float t2_ld_acq_f32(const float* p) {
    return __uint_as_float(
        __hip_atomic_load((unsigned*)p, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT));
}

GXK void t2_grid_barrier(int* errflag) {
    __syncthreads();
    if (threadIdx.x == 0) {
        const unsigned int my =
            __hip_atomic_load(&g_t2_gbar_gen, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        __threadfence();
        const unsigned int prev =
            __hip_atomic_fetch_add(&g_t2_gbar_cnt, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
        if ((int)prev == (int)gridDim.x - 1) {
            __hip_atomic_store(&g_t2_gbar_cnt, 0u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
            __threadfence();
            __hip_atomic_fetch_add(&g_t2_gbar_gen, 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
        } else {
            const unsigned long long t0 = wall_clock64();
            while (__hip_atomic_load(&g_t2_gbar_gen, __ATOMIC_ACQUIRE,
                                     __HIP_MEMORY_SCOPE_AGENT) == my) {
                if (spin_expired(t0, kSpinLimit)) { *errflag = 1; break; }
            }
        }
    }
    __syncthreads();
}

// ---------------------------------------------------------------- shared row-dot helper (all dm16)
// Exact 0-ULP match to gxi::k_gemv_i8soa_sdot4 (dm16=0/1), gxi::k_gemv_n4soa_sdot4 (dm16=2),
// and gxf::q2soa_gemv_kernel (dm16=3).  Caller populates `bq` when m.dm16 != 3.
GXK float t2_row_dot_any(const I8Mat& m, const float* __restrict__ x,
                         const gxi::BlockQ8_1* __restrict__ bq, int64_t row, int64_t M,
                         int64_t K, int lane) {
    if (m.dm16 == 3) {
        // Q2SoA: codes[M][K/4] then f16 scales[M][K/64] (derived from m.q, matching q2soa_gemv_kernel)
        const int64_t nb = K >> 6;
        const int64_t cpr = K >> 2;
        const uint8_t* W = (const uint8_t*)m.q;
        const uint8_t* crow = W + row * cpr;
        const uint16_t* srow = (const uint16_t*)(W + M * cpr) + row * nb;
        const int sub = lane >> 2;
        const int part = lane & 3;
        const int64_t xo = 16 * (int64_t)part;
        float acc = 0.0f;
        for (int64_t b = sub; b < nb; b += 8) {
            const uint32_t w = *(const uint32_t*)(crow + b * 16 + 4 * part);
            float xv[16];
            ld_x8f(x + (b << 6) + xo, xv);
            ld_x8f(x + (b << 6) + xo + 8, xv + 8);
            float sq = 0.0f, sx = 0.0f;
#pragma unroll
            for (int k = 0; k < 16; ++k) {
                sq += (float)((w >> (2 * k)) & 3u) * xv[k];
                sx += xv[k];
            }
            acc += h2f(srow[b]) * (sq - sx);
        }
        return warp_red(acc);
    }
    if (m.dm16 >= 4) {   // §44.32: lossless compact native formats (IQ4SoA / Q5KSoA / Q6KSoA)
        return gxi::compact_row_dot_32(m.dm16, m.q, m.dm, bq, row, M, K, lane);
    }
    if (m.dm16 == 2) {
        // N4SoA: codes[M][K/2] then float2 dm[M][K/32]
        const int64_t nb = K >> 5;
        const uint8_t* wrow = (const uint8_t*)m.q + row * (K >> 1);
        const float2* drow = m.dm + row * nb;
        float acc = 0.0f;
        for (int64_t b = lane; b < nb; b += 32) {
            const uint4 w = *(const uint4*)(wrow + (b << 4));
            const gxi::BlockQ8_1& bk = bq[b];
            const uint4 qx = *(const uint4*)(bk.qs);
            const uint4 qy = *(const uint4*)(bk.qs + 16);
            int a = gxi::sdot4((int)(w.x & 0x0F0F0F0Fu), (int)qx.x, 0);
            a = gxi::sdot4((int)(w.y & 0x0F0F0F0Fu), (int)qx.y, a);
            a = gxi::sdot4((int)(w.z & 0x0F0F0F0Fu), (int)qx.z, a);
            a = gxi::sdot4((int)(w.w & 0x0F0F0F0Fu), (int)qx.w, a);
            a = gxi::sdot4((int)((w.x >> 4) & 0x0F0F0F0Fu), (int)qy.x, a);
            a = gxi::sdot4((int)((w.y >> 4) & 0x0F0F0F0Fu), (int)qy.y, a);
            a = gxi::sdot4((int)((w.z >> 4) & 0x0F0F0F0Fu), (int)qy.z, a);
            a = gxi::sdot4((int)((w.w >> 4) & 0x0F0F0F0Fu), (int)qy.w, a);
            const float2 dm = drow[b];
            acc = fmaf(dm.x * bk.d, (float)a, acc) - dm.y * (bk.d * (bk.sy0 + bk.sy1));
        }
        return warp_red(acc);
    }
    // I8SoA: dm16 == 1 (per-16) or dm16 == 0 (per-32)
    const int64_t ng = K >> 4;
    const int64_t nd = m.dm16 ? (K >> 4) : (K >> 5);
    const int8_t* wrow = m.q + row * K;
    const float2* drow = m.dm + row * nd;
    float acc = 0.0f;
    for (int64_t g = lane; g < ng; g += 32) {
        const uint4 w = *(const uint4*)(wrow + (g << 4));
        const gxi::BlockQ8_1& bk = bq[g >> 1];
        const uint4 qx = *(const uint4*)(bk.qs + (((int)g & 1) << 4));
        int a = gxi::sdot4((int)w.x, (int)qx.x, 0);
        a = gxi::sdot4((int)w.y, (int)qx.y, a);
        a = gxi::sdot4((int)w.z, (int)qx.z, a);
        a = gxi::sdot4((int)w.w, (int)qx.w, a);
        const float2 dm = drow[m.dm16 ? g : (g >> 1)];
        const float sy = ((int)g & 1) ? bk.sy1 : bk.sy0;
        acc = fmaf(dm.x * bk.d, (float)a, acc) - dm.y * (bk.d * sy);
    }
    return warp_red(acc);
}

// §44.34 bit2: 2-barrier uint4 + sdot4 Q8 HC read (T=1).  Bit-identical to the batched
// k_hc_down_q8_sdot4_b / k_hc_up_q8_sdot4_b: same 32-block integer sdot4 order, same scale apply.
__global__ void k_hc_read_q8_sdot4(Args P) {
    GX_KACQ();
    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    gxi::BlockQ8_1* xnq8 = (gxi::BlockQ8_1*)P.xn_q8;

    // ---- Phase A: per-stream RMSNorm -> P.xn, P.rs + register-direct P.xn_q8[320]
    if (blockIdx.x < kHc) {
        const int c = (int)blockIdx.x;
        const float* gamma = (const float*)P.lay[0].hc_norm[P.hc_site];
        const float* xs = P.R + (size_t)c * kEmbd;
        float* os = P.xn + (size_t)c * kEmbd;
        // §45.4: when the caller deferred it (P.hc_defer == 1), the pending post write-back
        // R[c] += block_out * 2 * sigm(inject[c] * 0.25) is applied here instead of in its own
        // k_hc_write launch.  The expression and the accumulation order are identical to
        // k_hc_write + the old Phase A (ss over the UPDATED R, i ascending per thread), so Rn is
        // bit-identical and the 40 KB block_out read / 40 KB R read are folded into the norm pass.
        const bool defer = (P.hc_defer != 0);
        const float hw = sigm_f(P.inject[c] * 0.25f);
        float* xw = (float*)xs;
        float ss = 0.0f;
#pragma unroll 4
        for (int i = tid; i < kEmbd; i += 256) {
            float rv = xs[i];
            if (defer) {
                rv += P.block_out[i] * 2.0f * hw;
                xw[i] = rv;
            }
            ss = fmaf(rv, rv, ss);
        }
        ss = block_red(ss);
        __shared__ float r_s;
        if (tid == 0) { r_s = rsqrtf(ss / (float)kEmbd + kRmsEps); P.rs[c] = r_s; }
        __syncthreads();
        const float r = r_s;
        for (int base = 0; base < kEmbd; base += 256) {
            const int i = base + tid;
            const float xv = xs[i] * r * gamma[(size_t)c * kEmbd + i];
            os[i] = xv;
            gxi::ibq_make_reg_warp(xv, xnq8 + (c * (kEmbd >> 5) + (i >> 5)), lane);
        }
    }
    t2_grid_barrier(P.errflag);

    // ---- Phase B: hc_down Q8 sdot4 [320 x 10240] -> P.lo[320] + inject[0..3] overlapped
    {
        __shared__ float part[8];
        __shared__ float sm_inj[128];
        const uint8_t* codes = (const uint8_t*)P.lay[0].hc_down[P.hc_site];
        const uint16_t* scales = (const uint16_t*)(codes + (size_t)kLR * (size_t)kD);
        for (int work = (int)blockIdx.x; work < kLR + kHc; work += (int)gridDim.x) {
            if (work < kLR) {
                const int row = work;
                const uint8_t* crow = codes + (size_t)row * (size_t)kD;
                const uint16_t* srow = scales + (size_t)row * (size_t)(kD >> 5);
                const int b_beg = warp * 40;
                const int b_end = b_beg + 40;
                float s = 0.0f;
                for (int b = b_beg + lane; b < b_end; b += 32) {
                    const uint4 w0 = *(const uint4*)(crow + (size_t)b * 32u + 0u);
                    const uint4 w1 = *(const uint4*)(crow + (size_t)b * 32u + 16u);
                    const gxi::BlockQ8_1& bk = xnq8[b];
                    const uint4 qx0 = *(const uint4*)(bk.qs + 0);
                    const uint4 qx1 = *(const uint4*)(bk.qs + 16);
                    int a = gxi::sdot4((int)w0.x, (int)qx0.x, 0);
                    a = gxi::sdot4((int)w0.y, (int)qx0.y, a);
                    a = gxi::sdot4((int)w0.z, (int)qx0.z, a);
                    a = gxi::sdot4((int)w0.w, (int)qx0.w, a);
                    a = gxi::sdot4((int)w1.x, (int)qx1.x, a);
                    a = gxi::sdot4((int)w1.y, (int)qx1.y, a);
                    a = gxi::sdot4((int)w1.z, (int)qx1.z, a);
                    a = gxi::sdot4((int)w1.w, (int)qx1.w, a);
                    s = fmaf(h2f(srow[b]) * bk.d, (float)a, s);
                }
                s = warp_red(s);
                if (lane == 0) part[warp] = s;
                __syncthreads();
                if (tid == 0) {
                    float t = part[0];
#pragma unroll
                    for (int i = 1; i < 8; ++i) t += part[i];
                    P.lo[row] = silu_f(t * 0.25f);
                }
                __syncthreads();
            } else {
                const int c = work - kLR;
                if (tid < 128) {
                    const uint16_t* row =
                        (const uint16_t*)P.lay[0].hc_inj[P.hc_site] + (size_t)c * kD;
                    const float* nrm = (const float*)P.lay[0].hc_norm[P.hc_site];
                    int i = tid;
                    int st = i / kEmbd;
                    int lim = (st + 1) * kEmbd;
                    float s = 0.0f;
#pragma unroll 4
                    for (; i < kD; i += 128) {
                        if (i >= lim) { ++st; lim += kEmbd; }
                        const float xn = P.R[i] * P.rs[st] * nrm[i];
                        s = fmaf(bf2f(row[i]), xn, s);
                    }
                    sm_inj[tid] = s;
                }
                __syncthreads();
                for (int st = 64; st > 0; st >>= 1) {
                    if (tid < st) sm_inj[tid] += sm_inj[tid + st];
                    __syncthreads();
                }
                if (tid == 0) P.inject[c] = sm_inj[0];
                __syncthreads();
            }
        }
    }
    t2_grid_barrier(P.errflag);

    // ---- Phase C+D FUSED: hc_up Q8 sdot4 [10240 x 320] + gated + mixed + P.x_q8 (ZERO 3rd barrier)
    {
        __shared__ gxi::BlockQ8_1 slo_q8[10];
        __shared__ float sh_mixed[32];
        for (int b = warp; b < 10; b += 8)
            gxi::ibq_make_warp(P.lo + b * 32, slo_q8 + b, lane);
        __syncthreads();

        const uint8_t* codes = (const uint8_t*)P.lay[0].hc_up[P.hc_site];
        const uint16_t* scales = (const uint16_t*)(codes + (size_t)kD * (size_t)kLR);
        const int sub = lane >> 4;   // 0 or 1
        const int hl = lane & 15;    // 0..15 (0..9 active for 10 blocks of 320)
        for (int d_blk = (int)blockIdx.x; d_blk < (kEmbd >> 5); d_blk += (int)gridDim.x) {
            const int d0 = d_blk << 5;
            for (int j = 0; j < 4; ++j) {
                const int d_loc = warp * 4 + j;
                const int d = d0 + d_loc;
                float m_acc = 0.0f;
#pragma unroll
                for (int cp = 0; cp < 2; ++cp) {
                    const int c = cp * 2 + sub;
                    const int r = c * kEmbd + d;
                    float s = 0.0f;
                    if (hl < 10) {
                        const uint8_t* cp_ptr = codes + (size_t)r * (size_t)kLR + (size_t)hl * 32u;
                        const uint4 w0 = *(const uint4*)(cp_ptr + 0);
                        const uint4 w1 = *(const uint4*)(cp_ptr + 16);
                        const gxi::BlockQ8_1& bk = slo_q8[hl];
                        const uint4 qx0 = *(const uint4*)(bk.qs + 0);
                        const uint4 qx1 = *(const uint4*)(bk.qs + 16);
                        int a = gxi::sdot4((int)w0.x, (int)qx0.x, 0);
                        a = gxi::sdot4((int)w0.y, (int)qx0.y, a);
                        a = gxi::sdot4((int)w0.z, (int)qx0.z, a);
                        a = gxi::sdot4((int)w0.w, (int)qx0.w, a);
                        a = gxi::sdot4((int)w1.x, (int)qx1.x, a);
                        a = gxi::sdot4((int)w1.y, (int)qx1.y, a);
                        a = gxi::sdot4((int)w1.z, (int)qx1.z, a);
                        a = gxi::sdot4((int)w1.w, (int)qx1.w, a);
                        s = h2f(scales[(size_t)r * 10u + (size_t)hl]) * bk.d * (float)a;
                    }
                    s += __shfl_down(s, 8, 16);
                    s += __shfl_down(s, 4, 16);
                    s += __shfl_down(s, 2, 16);
                    s += __shfl_down(s, 1, 16);
                    float gv = 0.0f;
                    if (hl == 0) {
                        gv = P.xn[r] * sigm_f(s);
                        P.gated[r] = gv;
                    }
                    const float gv_hi = __shfl_down(gv, 16);
                    if (lane == 0) {
                        m_acc += gv;
                        m_acc += gv_hi;
                    }
                }
                if (lane == 0) sh_mixed[d_loc] = 0.25f * m_acc;
            }
            __syncthreads();
            if (tid < 32) {
                const float mv = sh_mixed[tid];
                P.mixed[d0 + tid] = mv;
                if ((P.s2_mask & 2) && P.x_q8)
                    gxi::ibq_make_reg_warp(mv, (gxi::BlockQ8_1*)P.x_q8 + d_blk, tid);
            }
            __syncthreads();
        }
    }
}

static inline int hc_q8_sdot4_grid() {
    static int g = -1;
    if (g < 0) {
        int mb = 0, ncu = 0;
        if (hipOccupancyMaxActiveBlocksPerMultiprocessor(
                &mb, (const void*)k_hc_read_q8_sdot4, 256, 0) != hipSuccess || mb <= 0)
            mb = 2;
        int dev = 0;
        if (hipGetDevice(&dev) != hipSuccess || dev < 0) dev = 0;
        if (hipDeviceGetAttribute(&ncu, hipDeviceAttributeMultiprocessorCount, dev) != hipSuccess ||
            ncu <= 0)
            ncu = 48;
        g = mb * ncu;
        const int cap = ncu * 2;
        if (g > cap) g = cap;
        if (const char* ev = std::getenv("GX_HCGRID")) {
            const int v = std::atoi(ev);
            if (v > 0) g = v;
        }
        if (g < 16) g = 16;
    }
    return g;
}

// ---------------------------------------------------------------- Bit 1: fused Q8/Q4 HC read
// Collapses k_hc_rms + k_hc_down_{q8,q4} + k_hc_up_{q8,q4} + k_hc_tail (4 launches -> 1).
// 0-ULP bit-identical to the 4-launch sequence: identical 8-warp down, 10-lane up (with P.lo
// staged once in LDS), and 128-thread inject/tail reduction.  Co-resident grid <= 192 blocks.
template <int BITS>
__global__ void k_hc_read_q_fused(Args P) {
    GX_KACQ();
    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    // ---- Phase A: per-stream RMSNorm -> P.xn, P.rs (blocks 0..3)
    if (blockIdx.x < kHc) {
        const int c = (int)blockIdx.x;
        const float* gamma = (const float*)P.lay[0].hc_norm[P.hc_site];
        const float* xs = P.R + (size_t)c * kEmbd;
        float* os = P.xn + (size_t)c * kEmbd;
        float ss = 0.0f;
#pragma unroll 4
        for (int i = tid; i < kEmbd; i += 256) ss = fmaf(xs[i], xs[i], ss);
        ss = block_red(ss);
        __shared__ float r_s;
        if (tid == 0) { r_s = rsqrtf(ss / (float)kEmbd + kRmsEps); P.rs[c] = r_s; }
        __syncthreads();
        const float r = r_s;
#pragma unroll 4
        for (int i = tid; i < kEmbd; i += 256) os[i] = xs[i] * r * gamma[(size_t)c * kEmbd + i];
    }
    t2_grid_barrier(P.errflag);

    // ---- Phase B: hc_down_{q8,q4} [kLR=320][kD=10240] -> P.lo[320] = silu(dot * 0.25f)
    {
        __shared__ float part[8];
        const uint8_t* codes = (const uint8_t*)P.lay[0].hc_down[P.hc_site];
        const size_t cpr = (BITS == 8) ? (size_t)kD : (size_t)(kD / 2);
        const uint16_t* scales = (const uint16_t*)(codes + (size_t)kLR * cpr);
        const int bb0 = lane >> 2;
        const int q = lane & 3;
        const int sh = (q >> 1) * 4;
        for (int row = (int)blockIdx.x; row < kLR; row += (int)gridDim.x) {
            const uint8_t* crow = codes + (size_t)row * cpr;
            const uint16_t* srow = scales + (size_t)row * (size_t)(kD / 32);
            float s = 0.0f;
            for (int it = 0; it < (kD / 8) / 256; ++it) {
                const int base = warp * (kD / 8) + it * 256;
                const int b = (base >> 5) + bb0;
                const float d = h2f(srow[b]);
                if (BITS == 8) {
                    const int v0 = base + 32 * bb0 + 8 * q;
                    const uint2 w = *(const uint2*)(crow + (size_t)b * 32u + (size_t)q * 8u);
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
                    const uint2 w = *(const uint2*)(crow + (size_t)b * 16u + (size_t)(q & 1) * 8u);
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
            if (lane == 0) part[warp] = s;
            __syncthreads();
            if (tid == 0) {
                float t = part[0];
#pragma unroll
                for (int i = 1; i < 8; ++i) t += part[i];
                P.lo[row] = silu_f(t * 0.25f);
            }
            __syncthreads();
        }
    }
    t2_grid_barrier(P.errflag);

    // ---- Phase C: hc_up_{q8,q4} [kD=10240][kLR=320] -> P.gate[10240] (P.lo staged in LDS)
    {
        __shared__ float slo[kLR > 0 ? kLR : 1];
        __shared__ float red[8 * 32];
        for (int i = tid; i < kLR; i += 256) slo[i] = P.lo[i];
        __syncthreads();
        const uint8_t* codes = (const uint8_t*)P.lay[0].hc_up[P.hc_site];
        const size_t cpr = (BITS == 8) ? (size_t)kLR : (size_t)(kLR / 2);
        const uint16_t* scales = (const uint16_t*)(codes + (size_t)kD * cpr);
        const int rr = lane / 10, b = lane % 10;
        const int ng = (kD + 23) / 24;
        for (int g = (int)blockIdx.x; g < ng; g += (int)gridDim.x) {
            const int64_t r = (int64_t)(g * 8 + warp) * 3 + rr;
            float s = 0.0f;
            if (lane < 30 && r < kD) {
                const float d = h2f(scales[(size_t)r * (size_t)(kLR / 32) + b]);
                const float* xp = slo + b * 32;
                if (BITS == 8) {
                    const int8_t* cp = (const int8_t*)(codes + (size_t)r * cpr + (size_t)b * 32u);
#pragma unroll
                    for (int j = 0; j < 32; ++j) s = fmaf(d * (float)cp[j], xp[j], s);
                } else {
                    const uint4 w = *(const uint4*)(codes + (size_t)r * cpr + (size_t)b * 16u);
                    const uint32_t wv[4] = {w.x, w.y, w.z, w.w};
#pragma unroll
                    for (int k = 0; k < 4; ++k)
#pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            s = fmaf(d * (float)((int)((wv[k] >> (8 * j)) & 0xFu) - 8), xp[k * 4 + j], s);
                            s = fmaf(d * (float)((int)((wv[k] >> (8 * j + 4)) & 0xFu) - 8),
                                     xp[16 + k * 4 + j], s);
                        }
                }
            }
            red[warp * 32 + lane] = s;
            __syncthreads();
            if (tid < 24) {
                const int w = tid / 3, q = tid % 3;
                const int64_t rq = (int64_t)(g * 8 + w) * 3 + q;
                if (rq < kD) P.gate[rq] = hc_up_group_red(red, w, q);
            }
            __syncthreads();
        }
    }
    t2_grid_barrier(P.errflag);

    // ---- Phase D: gated + mixed (20 units) + inject (4 units, exact 128-thread tree)
    {
        __shared__ float sm_inj[128];
        const int nb = kEmbd / 128;
        for (int bx = (int)blockIdx.x; bx < nb + kHc; bx += (int)gridDim.x) {
            if (bx < nb) {
                if (tid < 128) {
                    const int d = bx * 128 + tid;
                    float m = 0.0f;
#pragma unroll
                    for (int c = 0; c < kHc; ++c) {
                        const int i = c * kEmbd + d;
                        const float gv = P.xn[i] * sigm_f(P.gate[i]);
                        P.gated[i] = gv;
                        m += gv;
                    }
                    P.mixed[d] = 0.25f * m;
                    if ((P.s2_mask & 2) && P.x_q8)
                        gxi::ibq_make_reg_warp(0.25f * m, (gxi::BlockQ8_1*)P.x_q8 + (d >> 5), lane);
                }
            } else {
                const int c = bx - nb;
                if (tid < 128) {
                    const uint16_t* row =
                        (const uint16_t*)P.lay[0].hc_inj[P.hc_site] + (size_t)c * kD;
                    const float* nrm = (const float*)P.lay[0].hc_norm[P.hc_site];
                    int i = tid;
                    int st = i / kEmbd;
                    int lim = (st + 1) * kEmbd;
                    float s = 0.0f;
#pragma unroll 4
                    for (; i < kD; i += 128) {
                        if (i >= lim) { ++st; lim += kEmbd; }
                        const float xn = P.R[i] * P.rs[st] * nrm[i];
                        s = fmaf(bf2f(row[i]), xn, s);
                    }
                    sm_inj[tid] = s;
                }
                __syncthreads();
                for (int st = 64; st > 0; st >>= 1) {
                    if (tid < st) sm_inj[tid] += sm_inj[tid + st];
                    __syncthreads();
                }
                if (tid == 0) P.inject[c] = sm_inj[0];
                __syncthreads();
            }
        }
    }
}

template <int BITS>
static inline int hc_q_fused_grid() {
    static int g = -1;
    if (g < 0) {
        int mb = 0, ncu = 0;
        if (hipOccupancyMaxActiveBlocksPerMultiprocessor(
                &mb, (const void*)k_hc_read_q_fused<BITS>, 256, 0) != hipSuccess || mb <= 0)
            mb = 2;
        int dev = 0;
        if (hipGetDevice(&dev) != hipSuccess || dev < 0) dev = 0;
        if (hipDeviceGetAttribute(&ncu, hipDeviceAttributeMultiprocessorCount, dev) != hipSuccess ||
            ncu <= 0)
            ncu = 48;
        g = mb * ncu;
        const int cap = ncu * 2;   // 192 blocks = 2/CU on 96-CU gfx1100 (proven co-resident)
        if (g > cap) g = cap;
        if (const char* ev = std::getenv("GX_HCGRID")) {
            const int v = std::atoi(ev);
            if (v > 0) g = v;
        }
        if (g < 16) g = 16;
    }
    return g;
}

// ---------------------------------------------------------------- Bit 2: fused GDN qkv+conv+gate + S-fused SSM
// Blocks 0..639 compute qkv row + inline 4-tap conv + SiLU directly into P.y[row] (zero P.qkv
// roundtrip).  Blocks 640..1023 compute agate row directly into P.z[row].
template <bool USE_XQ8>
__global__ void k_gdn_qkvz_conv(Args P) {
    GX_KACQ();
    __shared__ __align__(16) char bq_raw[USE_XQ8 ? 1 : (80 * sizeof(gxi::BlockQ8_1))];
    gxi::BlockQ8_1* bqw = (gxi::BlockQ8_1*)bq_raw;
    const gxi::BlockQ8_1* bq = bqw;
    const int tid = (int)threadIdx.x;
    const int lane = tid & 31;
    const int wp = tid >> 5;
    const int b_qkv = kGdnQkvLoc >> 3;   // 640
    const bool is_qkv = ((int)blockIdx.x < b_qkv);
    const I8Mat m = is_qkv ? P.lay[0].qkv8 : P.lay[0].agate8;
    if constexpr (USE_XQ8) {
        bq = (const gxi::BlockQ8_1*)P.x_q8;
    } else if (m.dm16 != 3) {
        gxi::ibq_make_block(P.mixed, bqw, kEmbd >> 5, (P.s1_mask & 2) ? 1 : 0);
        __syncthreads();
    }
    if (is_qkv) {
        const int row = (int)blockIdx.x * 8 + wp;
        if (row >= kGdnQkvLoc) return;
        const float x = t2_row_dot_any(m, P.mixed, bq, row, kGdnQkvLoc, kEmbd, lane);
        if (lane == 0) {
            const float* w = (const float*)P.lay[0].conv;
            float* h = P.conv_st + (size_t)row * 4;
            const float s = w[row * 4 + 0] * h[0] + w[row * 4 + 1] * h[1] +
                            w[row * 4 + 2] * h[2] + w[row * 4 + 3] * x;
            h[0] = h[1];
            h[1] = h[2];
            h[2] = x;
            P.y[row] = silu_f(s);
        }
    } else {
        const int row = ((int)blockIdx.x - b_qkv) * 8 + wp;
        if (row >= kGdnGateLoc) return;
        const float z = t2_row_dot_any(m, P.mixed, bq, row, kGdnGateLoc, kEmbd, lane);
        if (lane == 0) P.z[row] = z;
    }
}

// Same 0-ULP math as k_gdn_ssm_fused (writing P.ssm_o so P.y is read-only), with S-update and
// o = S^T q fused into one pass (saves 1 full 64 KB S read per head x 24 x 36 = 55 MB/token).
// §45.4: single-read state pass, BIT-IDENTICAL to the double-read body below.
// The old body walks the 64 KB state matrix S twice per (head, layer): once for
// kv = S^T k (line ~632) and again for the update o = S'^T q (line ~636).  This body reads every
// S[i][col] from global exactly ONCE: rows 0..63 land in registers (float sr[64]) and rows
// 64..127 are staged in the dynamic shared buffer (ldS), so the kv chain, the update chain and the
// o accumulation all walk i = 0..127 in the ORIGINAL order and produce the same bits.  GDN state
// traffic per token therefore drops 162 -> 108 MiB (-33 %) with no gate change.
// GX_GDN_OLD=1 selects the old body for the A/B.
static const int kGdnShmFloats = 258 + 128 * 64;   // sk[128] | sq[128] | sb2[2] | ldS[64][128]
static const int kGdnShmBytes = kGdnShmFloats * 4;
__global__ void k_gdn_ssm_fused_t2(Args P) {
    GX_KACQ();
    const int lv = (int)blockIdx.x;
    const int lqh = lv % kLocQkHeads;
    const int tid = (int)threadIdx.x;
    extern __shared__ float sh[];
    float* sk = sh;
    float* sq = sh + 128;
    float* sb2 = sh + 256;
    float* ldS = sh + 258;                     // ldS[r * 128 + col] = S[64 + r][col]
    sk[tid] = P.y[(size_t)kLocQkHeads * 128 + (size_t)lqh * 128 + tid];
    sq[tid] = P.y[(size_t)lqh * 128 + tid];
    float sk2 = sk[tid] * sk[tid];
    sk2 = block_red(sk2);
    if (tid == 0) sb2[0] = rsqrtf(sk2 + kRmsEps);
    __syncthreads();
    sk[tid] *= sb2[0];
    float sq2 = sq[tid] * sq[tid];
    sq2 = block_red(sq2);
    if (tid == 0) sb2[1] = rsqrtf(sq2 + kRmsEps);
    __syncthreads();
    sq[tid] *= sb2[1];

    const uint16_t* arow = (const uint16_t*)P.lay[0].alpha + (size_t)lv * kEmbd;
    const uint16_t* brow = (const uint16_t*)P.lay[0].beta + (size_t)lv * kEmbd;
    const float* av = (const float*)P.lay[0].ssm_a;
    const float* dv = (const float*)P.lay[0].dt;
    float sa = 0.0f, sb = 0.0f;
    for (int i = tid; i < kEmbd; i += 128) {
        sa = fmaf(bf2f(arow[i]), P.mixed[i], sa);
        sb = fmaf(bf2f(brow[i]), P.mixed[i], sb);
    }
    sa = block_red(sa);
    __syncthreads();
    sb = block_red(sb);
    __syncthreads();
    if (tid == 0) {
        const float v = sa + dv[lv];
        const float sp = (v > 20.0f) ? v : __logf(1.0f + __expf(v));
        P.block_out[lv] = sigm_f(sb);
        P.block_out[kLocVHeads + lv] = sp * av[lv];
        sb2[0] = sigm_f(sb);
        sb2[1] = __expf(sp * av[lv]);
    }
    __syncthreads();
    const float beta = sb2[0];
    const float g = sb2[1];

    const int col = tid;
    const float* v = P.y + (size_t)(2 * kLocQkHeads) * 128 + (size_t)lv * 128;
    float* S = P.ssm_st + (size_t)lv * 128 * 128;
    // ---- the ONE global read of S: rows 0..63 to registers, rows 64..127 staged in LDS
    float sr[64];
#pragma unroll
    for (int r = 0; r < 64; ++r) sr[r] = S[(size_t)r * 128 + col];
#pragma unroll
    for (int r = 0; r < 64; ++r) ldS[r * 128 + col] = S[(size_t)(64 + r) * 128 + col];
    float kv = 0.0f;
#pragma unroll
    for (int r = 0; r < 64; ++r) kv = fmaf(sr[r], sk[r], kv);
#pragma unroll
    for (int r = 0; r < 64; ++r) kv = fmaf(ldS[r * 128 + col], sk[64 + r], kv);
    const float delta = (v[col] - g * kv) * beta;
    float o = 0.0f;
#pragma unroll
    for (int r = 0; r < 64; ++r) {
        const float sv = fmaf(g, sr[r], sk[r] * delta);
        S[(size_t)r * 128 + col] = sv;
        o = fmaf(sv, sq[r], o);
    }
#pragma unroll
    for (int r = 0; r < 64; ++r) {
        const float sv = fmaf(g, ldS[r * 128 + col], sk[64 + r] * delta);
        S[(size_t)(64 + r) * 128 + col] = sv;
        o = fmaf(sv, sq[64 + r], o);
    }
    const float ov = o * rsqrtf(128.0f);
    {
        float ss = ov * ov;
        ss = block_red(ss);
        if (tid == 0) sb2[1] = rsqrtf(ss / 128.0f + kRmsEps);
        __syncthreads();
        const float* ngam = (const float*)P.lay[0].ssm_norm;
        const int gi = lv * 128 + col;
        const float so = ov * sb2[1] * ngam[col] * sigm_f(P.z[gi]);
        P.ssm_o[gi] = so;
        if ((P.s2_mask & 2) && P.ssm_o_q8)
            gxi::ibq_make_reg_warp(so, (gxi::BlockQ8_1*)P.ssm_o_q8 + (gi >> 5), col & 31);
    }
}

// §45.4: pre-change body kept verbatim for GX_GDN_OLD=1 (reads S twice).
__global__ void k_gdn_ssm_fused_t2_ref(Args P) {
    GX_KACQ();
    const int lv = (int)blockIdx.x;
    const int lqh = lv % kLocQkHeads;
    const int tid = (int)threadIdx.x;
    __shared__ float sk[128];
    __shared__ float sq[128];
    __shared__ float sb2[2];
    sk[tid] = P.y[(size_t)kLocQkHeads * 128 + (size_t)lqh * 128 + tid];
    sq[tid] = P.y[(size_t)lqh * 128 + tid];
    float sk2 = sk[tid] * sk[tid];
    sk2 = block_red(sk2);
    if (tid == 0) sb2[0] = rsqrtf(sk2 + kRmsEps);
    __syncthreads();
    sk[tid] *= sb2[0];
    float sq2 = sq[tid] * sq[tid];
    sq2 = block_red(sq2);
    if (tid == 0) sb2[1] = rsqrtf(sq2 + kRmsEps);
    __syncthreads();
    sq[tid] *= sb2[1];

    const uint16_t* arow = (const uint16_t*)P.lay[0].alpha + (size_t)lv * kEmbd;
    const uint16_t* brow = (const uint16_t*)P.lay[0].beta + (size_t)lv * kEmbd;
    const float* av = (const float*)P.lay[0].ssm_a;
    const float* dv = (const float*)P.lay[0].dt;
    float sa = 0.0f, sb = 0.0f;
    for (int i = tid; i < kEmbd; i += 128) {
        sa = fmaf(bf2f(arow[i]), P.mixed[i], sa);
        sb = fmaf(bf2f(brow[i]), P.mixed[i], sb);
    }
    sa = block_red(sa);
    __syncthreads();
    sb = block_red(sb);
    __syncthreads();
    if (tid == 0) {
        const float v = sa + dv[lv];
        const float sp = (v > 20.0f) ? v : __logf(1.0f + __expf(v));
        P.block_out[lv] = sigm_f(sb);
        P.block_out[kLocVHeads + lv] = sp * av[lv];
        sb2[0] = sigm_f(sb);
        sb2[1] = __expf(sp * av[lv]);
    }
    __syncthreads();
    const float beta = sb2[0];
    const float g = sb2[1];

    const int col = tid;
    const float* v = P.y + (size_t)(2 * kLocQkHeads) * 128 + (size_t)lv * 128;
    float* S = P.ssm_st + (size_t)lv * 128 * 128;
    float kv = 0.0f;
    for (int i = 0; i < 128; ++i) kv = fmaf(S[(size_t)i * 128 + col], sk[i], kv);
    const float delta = (v[col] - g * kv) * beta;
    float o = 0.0f;
    for (int i = 0; i < 128; ++i) {
        const float sv = fmaf(g, S[(size_t)i * 128 + col], sk[i] * delta);
        S[(size_t)i * 128 + col] = sv;
        o = fmaf(sv, sq[i], o);
    }
    const float ov = o * rsqrtf(128.0f);
    {
        float ss = ov * ov;
        ss = block_red(ss);
        if (tid == 0) sb2[1] = rsqrtf(ss / 128.0f + kRmsEps);
        __syncthreads();
        const float* ngam = (const float*)P.lay[0].ssm_norm;
        const int gi = lv * 128 + col;
        const float so = ov * sb2[1] * ngam[col] * sigm_f(P.z[gi]);
        P.ssm_o[gi] = so;
        if ((P.s2_mask & 2) && P.ssm_o_q8)
            gxi::ibq_make_reg_warp(so, (gxi::BlockQ8_1*)P.ssm_o_q8 + (gi >> 5), col & 31);
    }
}

// ---------------------------------------------------------------- Bit 3: fused QSA q+k+v & atomic-combine split-KV
// Grid: (6144 + 256 + 256) / 8 = 832 blocks x 256 threads.  0-ULP bit-exact to 3 separate GEMVs.
template <bool USE_XQ8>
__global__ void k_qsa_qkv_fused(Args P) {
    GX_KACQ();
    constexpr int kKvW = kLocKvHeads * kHeadDim;
    __shared__ __align__(16) char bq_raw[USE_XQ8 ? 1 : (gx::ActiveSpec::kEmbdSubBlocks * sizeof(gxi::BlockQ8_1))];
    gxi::BlockQ8_1* bqw = (gxi::BlockQ8_1*)bq_raw;
    const gxi::BlockQ8_1* bq = bqw;
    const int tid = (int)threadIdx.x;
    const int lane = tid & 31;
    const int wp = tid >> 5;
    const int bq_end = kQsaQLoc >> 3;
    const int bk_end = bq_end + (kKvW >> 3);
    const int bx = (int)blockIdx.x;
    const I8Mat m = (bx < bq_end) ? P.lay[0].qg8 : ((bx < bk_end) ? P.lay[0].k8 : P.lay[0].v8);
    if constexpr (USE_XQ8) {
        bq = (const gxi::BlockQ8_1*)P.x_q8;
    } else if (m.dm16 != 3) {
        gxi::ibq_make_block(P.mixed, bqw, kEmbd >> 5, (P.s1_mask & 2) ? 1 : 0);
        __syncthreads();
    }
    if (bx < bq_end) {
        const int row = bx * 8 + wp;
        const float val = t2_row_dot_any(m, P.mixed, bq, row, kQsaQLoc, kEmbd, lane);
        if (lane == 0) P.qg[row] = val;
    } else if (bx < bk_end) {
        const int row = (bx - bq_end) * 8 + wp;
        const float val = t2_row_dot_any(m, P.mixed, bq, row, kKvW, kEmbd, lane);
        if (lane == 0) P.kv[row] = val;
    } else {
        const int row = (bx - bk_end) * 8 + wp;
        const float val = t2_row_dot_any(m, P.mixed, bq, row, kKvW, kEmbd, lane);
        if (lane == 0) P.kv[kKvW + row] = val;
    }
}

// Per-head atomic completion counter (self-resetting by last split block -> capture-safe!).
static __device__ unsigned g_qsa_done[kLocQHeads];

__global__ void k_qsa_attn_split_comb(Args P) {
    GX_KACQ();
    const int h = (int)blockIdx.x;
    const int si = (int)blockIdx.y;
    const int tid = (int)threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    const int nw = (int)(blockDim.x >> 5);
    const int dim = tid;
    float* part = P.qsa_part + ((size_t)h * kQsaSplits + si) * (2 + kHeadDim);
    const int nsel = (P.idx_nsel != nullptr) ? *P.idx_nsel : -1;
    const int sparse = (nsel > 0) ? 1 : 0;
    const int n = sparse ? nsel : (*P.cur_pos + 1);
    const int* sel = P.idx_sel;
    const int span = (n + kQsaSplits - 1) / kQsaSplits;
    const int s0 = si * span;
    if (s0 >= n) {
        part[2 + dim] = 0.0f;
        if (tid == 0) { part[0] = -1e30f; part[1] = 0.0f; }
    } else {
        const int s1 = min(n, s0 + span);
        const float* q = P.qg + (size_t)h * 512;
        extern __shared__ float sh[];
        __shared__ float w[8], w_sum[8];
        float m = -1e30f;
        float l = 0.0f;
        float acc = 0.0f;
        for (int t0 = s0; t0 < s1; t0 += kQsaTile) {
            const int cnt = min(kQsaTile, s1 - t0);
            __syncthreads();
            for (int j = wid; j < cnt; j += nw) {
                float sc = kv_cell_dot(P, q, sparse ? sel[t0 + j] : (t0 + j), lane, kv_local_head(h));
#pragma unroll
                for (int off = 16; off > 0; off >>= 1) sc += __shfl_down(sc, off);
                if (lane == 0) sh[j] = sc * 0.0625f;
            }
            __syncthreads();
            float tmax = -1e30f;
            for (int j = tid; j < cnt; j += (int)blockDim.x) tmax = fmaxf(tmax, sh[j]);
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) tmax = fmaxf(tmax, __shfl_xor(tmax, off));
            if (lane == 0) w[wid] = tmax;
            __syncthreads();
            tmax = w[0];   // §44.30 FIX: include w[0] for warps 1..7 (fixes ctx >= 512 softmax bug!)
            for (int i = 1; i < nw; ++i) tmax = fmaxf(tmax, w[i]);
            const float mnew = fmaxf(m, tmax);
            const float alpha = __expf(m - mnew);
            float tsum = 0.0f;
            for (int j = tid; j < cnt; j += (int)blockDim.x) {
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
            for (int j = 0; j < cnt; ++j)
                a = fmaf(sh[j], kv_cell_v(P, sparse ? sel[t0 + j] : (t0 + j), dim, kv_local_head(h)), a);
            acc = a;
            m = mnew;
            l = l * alpha + tsum;
        }
        part[2 + dim] = acc;
        if (tid == 0) { part[0] = m; part[1] = l; }
    }
    // In-kernel atomic combine (SILVERTHRONE32 §9.1 pattern, RDNA3 L1-coherent via ACQ_REL + ACQUIRE loads)
    __syncthreads();
    __threadfence();
    __shared__ int sh_last;
    if (tid == 0) {
        const unsigned prev =
            __hip_atomic_fetch_add(&g_qsa_done[h], 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
        const int is_last = (prev == (unsigned)(kQsaSplits - 1)) ? 1 : 0;
        if (is_last)
            __hip_atomic_store(&g_qsa_done[h], 0u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
        sh_last = is_last;
    }
    __syncthreads();
    if (!sh_last) return;
    __threadfence();
    const float* base = P.qsa_part + (size_t)h * kQsaSplits * (2 + kHeadDim);
    float m = -1e30f;
    float ms[kQsaSplits], ls[kQsaSplits], as[kQsaSplits];
#pragma unroll
    for (int s = 0; s < kQsaSplits; ++s) {
        const float* p = base + (size_t)s * (2 + kHeadDim);
        ms[s] = t2_ld_acq_f32(&p[0]);
        ls[s] = t2_ld_acq_f32(&p[1]);
        as[s] = t2_ld_acq_f32(&p[2 + dim]);
        m = fmaxf(m, ms[s]);
    }
    float acc = 0.0f, l = 0.0f;
#pragma unroll
    for (int s = 0; s < kQsaSplits; ++s) {
        const float wgt = __expf(ms[s] - m);
        l = fmaf(wgt, ls[s], l);
        acc = fmaf(wgt, as[s], acc);
    }
    const float* q = P.qg + (size_t)h * 512;
    const int gi = h * kHeadDim + dim;
    const float ao = (acc / l) * sigm_f(q[kHeadDim + dim]);
    P.attn_o[gi] = ao;
    if ((P.s2_mask & 2) && P.attn_o_q8)
        gxi::ibq_make_reg_warp(ao, (gxi::BlockQ8_1*)P.attn_o_q8 + (gi >> 5), dim & 31);
}

static inline int gqa12_mode() {
    static const int v = []() {
        const char* e = std::getenv("GX_GQA12");
        return e ? std::atoi(e) : -1;   // -1 = auto (on when P.kv_i8 && P.k8h != nullptr)
    }();
    return v;
}

static __device__ unsigned g_qsa_gqa_done[4] = {0u, 0u, 0u, 0u};

// GQA split-KV attention for int8/nvfp4 KV (auto-enabled when host-tier KV P.k8h is active, e.g. 1M):
// Grid dim3(kQsaSplits, kLocKvHeads): 1 block per (split, local KV head) handles all NH = kGqaRatio
// Q heads sharing that KV head, reading each K/V cell ONCE via a coalesced burst instead of NHx.
// Reuses P.qsa_part [kLocQHeads * kQsaSplits * (2 + kHeadDim)] (0 extra VRAM) + per-KV-head atomic merge.
__global__ void k_qsa_attn_gqa12_comb(Args P) {
    GX_KACQ();
    if constexpr (gx::ActiveSpec::kKvLayoutKind != gx::KvLayoutKind::kSplitGqa) {
        (void)P;
        return;
    } else {
    static_assert(kLocKvHeads <= 4, "k_qsa_attn_gqa12_comb supports up to 4 local KV heads");
    constexpr int NH = gx::ActiveSpec::kGqaRatio;
    const int si = (int)blockIdx.x;
    const int kvh = (kLocKvHeads == 1) ? 0 : (int)blockIdx.y;
    const int hbase = kvh * NH;
    const int tid = (int)threadIdx.x;          // 0..255 == head dim
    const int lane = tid & 31;
    const int wid = tid >> 5;                  // 0..7
    const int grp = tid >> 6;                  // 0..3 (int8 scale group)
    const int nsel = (P.idx_nsel != nullptr) ? *P.idx_nsel : -1;
    const int sparse = (nsel > 0) ? 1 : 0;
    const int n = sparse ? nsel : (*P.cur_pos + 1);
    const int* sel = P.idx_sel;
    const int span = (n + kQsaSplits - 1) / kQsaSplits;
    const int s0 = si * span;

    if (s0 >= n) {
#pragma unroll
        for (int h = 0; h < NH; ++h) {
            const int gh = hbase + h;
            float* part = P.qsa_part + ((size_t)gh * kQsaSplits + si) * (2 + kHeadDim);
            part[2 + tid] = 0.0f;
            if (tid == 0) { part[0] = -1e30f; part[1] = 0.0f; }
        }
    } else {
        const int s1 = min(n, s0 + span);
        float q_reg[NH];
        float m[NH];
        float l[NH];
        float acc[NH];
#pragma unroll
        for (int h = 0; h < NH; ++h) {
            const int gh = hbase + h;
            q_reg[h] = P.qg[(size_t)gh * 512 + tid];
            m[h] = -1e30f;
            l[h] = 0.0f;
            acc[h] = 0.0f;
        }
        constexpr int kGqaTile = 16;
        __shared__ float sh_v[kGqaTile][kHeadDim];
        __shared__ float sh_ws[kGqaTile][NH][8];
        __shared__ float sh_sc[NH][kGqaTile];

        for (int t0 = s0; t0 < s1; t0 += kGqaTile) {
            const int cnt = min(kGqaTile, s1 - t0);
            for (int j = 0; j < cnt; ++j) {
                const int cell = sparse ? sel[t0 + j] : (t0 + j);
                float kv;
                if constexpr (kAllowNvfp4Kv) {
                    if (P.kv_i8 == 2) {
                        kv = kv4_elem_at(kv8_k(P, cell, kvh), kv8_ksp(P, cell, kvh), tid);
                        sh_v[j][tid] = kv4_elem_at(kv8_v(P, cell, kvh), kv8_vsp(P, cell, kvh), tid);
                    } else {
                        kv = kv8_ks(P, cell, grp, kvh) * (float)kv8_k(P, cell, kvh)[tid];
                        sh_v[j][tid] = kv8_vs(P, cell, grp, kvh) * (float)kv8_v(P, cell, kvh)[tid];
                    }
                } else {
                    kv = kv8_ks(P, cell, grp, kvh) * (float)kv8_k(P, cell, kvh)[tid];
                    sh_v[j][tid] = kv8_vs(P, cell, grp, kvh) * (float)kv8_v(P, cell, kvh)[tid];
                }
#pragma unroll
                for (int h = 0; h < NH; ++h) {
                    const float s = warp_red(q_reg[h] * kv);
                    if (lane == 0) sh_ws[j][h][wid] = s;
                }
            }
            __syncthreads();
            if (tid < cnt * NH) {
                const int h = tid / cnt;
                const int j = tid - h * cnt;
                const float tot =
                    ((sh_ws[j][h][0] + sh_ws[j][h][1]) + (sh_ws[j][h][2] + sh_ws[j][h][3])) +
                    ((sh_ws[j][h][4] + sh_ws[j][h][5]) + (sh_ws[j][h][6] + sh_ws[j][h][7]));
                sh_sc[h][j] = tot * 0.0625f;
            }
            __syncthreads();
#pragma unroll
            for (int h = 0; h < NH; ++h) {
                float tmax = -1e30f;
                for (int j = 0; j < cnt; ++j) tmax = fmaxf(tmax, sh_sc[h][j]);
                const float mnew = fmaxf(m[h], tmax);
                const float alpha = __expf(m[h] - mnew);
                float tsum = 0.0f;
                float a = acc[h] * alpha;
                for (int j = 0; j < cnt; ++j) {
                    const float e = __expf(sh_sc[h][j] - mnew);
                    tsum += e;
                    a = fmaf(e, sh_v[j][tid], a);
                }
                acc[h] = a;
                m[h] = mnew;
                l[h] = l[h] * alpha + tsum;
            }
            __syncthreads();
        }
#pragma unroll
        for (int h = 0; h < NH; ++h) {
            const int gh = hbase + h;
            float* part = P.qsa_part + ((size_t)gh * kQsaSplits + si) * (2 + kHeadDim);
            part[2 + tid] = acc[h];
            if (tid == 0) { part[0] = m[h]; part[1] = l[h]; }
        }
    }

    __syncthreads();
    __threadfence();
    __shared__ int sh_last;
    if (tid == 0) {
        const unsigned prev =
            __hip_atomic_fetch_add(&g_qsa_gqa_done[kvh], 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
        const int is_last = (prev == (unsigned)(kQsaSplits - 1)) ? 1 : 0;
        if (is_last)
            __hip_atomic_store(&g_qsa_gqa_done[kvh], 0u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
        sh_last = is_last;
    }
    __syncthreads();
    if (!sh_last) return;
    __threadfence();

    for (int h = 0; h < NH; ++h) {
        const int gh = hbase + h;
        const float* base = P.qsa_part + (size_t)gh * kQsaSplits * (2 + kHeadDim);
        float gm = -1e30f;
        float ms[kQsaSplits], ls[kQsaSplits], as[kQsaSplits];
#pragma unroll
        for (int s = 0; s < kQsaSplits; ++s) {
            const float* p = base + (size_t)s * (2 + kHeadDim);
            ms[s] = t2_ld_acq_f32(&p[0]);
            ls[s] = t2_ld_acq_f32(&p[1]);
            as[s] = t2_ld_acq_f32(&p[2 + tid]);
            gm = fmaxf(gm, ms[s]);
        }
        float gacc = 0.0f, gl = 0.0f;
#pragma unroll
        for (int s = 0; s < kQsaSplits; ++s) {
            const float wgt = __expf(ms[s] - gm);
            gl = fmaf(wgt, ls[s], gl);
            gacc = fmaf(wgt, as[s], gacc);
        }
        const float* q = P.qg + (size_t)gh * 512;
        const int gi = gh * kHeadDim + tid;
        const float ao = (gacc / gl) * sigm_f(q[kHeadDim + tid]);
        P.attn_o[gi] = ao;
        if ((P.s2_mask & 2) && P.attn_o_q8)
            gxi::ibq_make_reg_warp(ao, (gxi::BlockQ8_1*)P.attn_o_q8 + (gi >> 5), tid & 31);
    }
    }
}

// ---------------------------------------------------------------- Bit 4: fused sdot4 router + MoE/ShExp collapse
static __device__ unsigned g_rtr_done;

// 64 blocks x 256 threads: computes all 512 router logits via I8SoA sdot4, then the last finishing
// block runs the exact k_router_tail body (sh_gate + FP32 top-10 + softmax) with zero grid_barrier!
// §44.31 Bit 2: 8-warp register exact top-10 (0-ULP bit-identical to the 1-warp LDS version).
GXK void router_top10_8warp(float v0, int i0, float v1, int i1, int tid, int wp, int lane,
                            int rank, int* __restrict__ out_ids, float* __restrict__ out_w,
                            int* __restrict__ out_local_e, float* __restrict__ out_lw,
                            int* __restrict__ out_nl, const uint16_t* ex_map = nullptr) {
    __shared__ float sh_topv[8 * kTopK];   // 80 floats (320 B)
    __shared__ int   sh_topi[8 * kTopK];   // 80 ints   (320 B)
    const float kNegInf = -3.402823466e+38f;
#pragma unroll
    for (int k = 0; k < kTopK; ++k) {
        float bv = v0;
        int bi = i0;
        if (v1 > bv || (v1 == bv && i1 < bi)) { bv = v1; bi = i1; }
#pragma unroll
        for (int s = 16; s > 0; s >>= 1) {
            const float ov = __shfl_xor(bv, s);
            const int   oi = __shfl_xor(bi, s);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0) {
            sh_topv[wp * kTopK + k] = bv;
            sh_topi[wp * kTopK + k] = bi;
        }
        if (i0 == bi) v0 = kNegInf;
        if (i1 == bi) v1 = kNegInf;
    }
    __syncthreads();
    if (tid < 32) {
        float m0 = sh_topv[tid];
        int   j0 = sh_topi[tid];
        float m1 = sh_topv[tid + 32];
        int   j1 = sh_topi[tid + 32];
        float m2 = (tid + 64 < 8 * kTopK) ? sh_topv[tid + 64] : kNegInf;
        int   j2 = (tid + 64 < 8 * kTopK) ? sh_topi[tid + 64] : kExperts;
        int ids[kTopK];
        float pw[kTopK];
#pragma unroll
        for (int k = 0; k < kTopK; ++k) {
            float bv = m0;
            int bi = j0;
            if (m1 > bv || (m1 == bv && j1 < bi)) { bv = m1; bi = j1; }
            if (m2 > bv || (m2 == bv && j2 < bi)) { bv = m2; bi = j2; }
#pragma unroll
            for (int s = 16; s > 0; s >>= 1) {
                const float ov = __shfl_xor(bv, s);
                const int   oi = __shfl_xor(bi, s);
                if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
            }
            if (tid == 0) { ids[k] = bi; pw[k] = bv; }
            if (j0 == bi) m0 = kNegInf;
            if (j1 == bi) m1 = kNegInf;
            if (j2 == bi) m2 = kNegInf;
        }
        if (tid == 0) {
            const float mx = pw[0];
            float w[kTopK];
            float s = 0.0f;
#pragma unroll
            for (int k = 0; k < kTopK; ++k) { w[k] = expf(pw[k] - mx); s += w[k]; }
            const float den = s > (1.0f / 16384.0f) ? s : (1.0f / 16384.0f);
            int nl = 0;
#pragma unroll
            for (int k = 0; k < kTopK; ++k) {
                const float ww = w[k] / den;
                out_ids[k] = ids[k];
                out_w[k] = ww;
                // §45.1: owner-GPU permutation; ids stay global for the downstream router_ids.
                const int m = ex_map ? (int)ex_map[ids[k]] : ids[k];
                if ((gx::ActiveSpec::kTP == 1) || ((m & 1) == rank)) {
                    out_local_e[nl] = m;
                    out_lw[nl] = ww;
                    nl++;
                }
            }
            *out_nl = nl;
        }
    }
}

template <bool USE_XQ8>
__global__ void k_router_sdot4_fused(Args P) {
    GX_KACQ();
    __shared__ __align__(16) char bq_raw[USE_XQ8 ? 1 : (80 * sizeof(gxi::BlockQ8_1))];
    gxi::BlockQ8_1* bqw = (gxi::BlockQ8_1*)bq_raw;
    const gxi::BlockQ8_1* bq = bqw;
    const int tid = (int)threadIdx.x;
    const int lane = tid & 31;
    const int wp = tid >> 5;
    if constexpr (USE_XQ8) {
        bq = (const gxi::BlockQ8_1*)P.x_q8;
    } else {
        gxi::ibq_make_block(P.mixed, bqw, kEmbd >> 5, (P.s1_mask & 2) ? 1 : 0);
        __syncthreads();
    }
    const int row = (int)blockIdx.x * 8 + wp;
    if (row < kExperts) {
        const float val = t2_row_dot_any(P.lay[0].router8, P.mixed, bq, row, kExperts, kEmbd, lane);
        if (lane == 0) P.router_logits[row] = val;
    }
    __syncthreads();
    __threadfence();
    __shared__ int sh_last;
    if (tid == 0) {
        const unsigned prev =
            __hip_atomic_fetch_add(&g_rtr_done, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
        const int is_last = (prev == (unsigned)(gridDim.x - 1)) ? 1 : 0;
        if (is_last)
            __hip_atomic_store(&g_rtr_done, 0u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
        sh_last = is_last;
    }
    __syncthreads();
    if (!sh_last) return;
    __threadfence();

    __shared__ float lg[512];
    {   // shared-expert gate scalar (exact copy of k_router_tail)
        const uint16_t* gi = (const uint16_t*)P.lay[0].sh_inp;
        __shared__ float red[8];
        float acc = 0.0f;
        for (int i = tid; i < kEmbd; i += 256) acc = fmaf(bf2f(gi[i]), P.mixed[i], acc);
        acc = warp_red(acc);
        if (lane == 0) red[tid >> 5] = acc;
        __syncthreads();
        if (tid == 0) {
            float s = 0.0f;
            for (int w = 0; w < 8; ++w) s += red[w];
            P.sh_gate[0] = sigm_f(s);
        }
    }
    if (P.s1_mask & 4) {
        const float kNegInf = -3.402823466e+38f;
        const int i0 = wp * 64 + lane;
        const int i1 = wp * 64 + 32 + lane;
        const float v0 = (i0 < kExperts) ? t2_ld_acq_f32(&P.router_logits[i0]) : kNegInf;
        const float v1 = (i1 < kExperts) ? t2_ld_acq_f32(&P.router_logits[i1]) : kNegInf;
        router_top10_8warp(v0, i0, v1, i1, tid, wp, lane, P.rank, P.router_ids, P.router_w,
                           P.local_e, P.lw, P.n_local, P.lay[0].ex_map);
        return;
    }
    for (int i = tid; i < kExperts; i += 256)
        lg[i] = t2_ld_acq_f32(&P.router_logits[i]);
    __syncthreads();
    if (tid < 32) {
        int ids[kTopK];
        float pw[kTopK];
#pragma unroll
        for (int k = 0; k < kTopK; ++k) {
            float bv = -3.402823466e+38f;
            int bi = 0;
            for (int i = tid; i < kExperts; i += 32) {
                const float v = lg[i];
                if (v > bv || (v == bv && i < bi)) { bv = v; bi = i; }
            }
#pragma unroll
            for (int s = 16; s > 0; s >>= 1) {
                const float ov = __shfl_xor_sync(0xFFFFFFFFFFFFFFFFull, bv, s);
                const int oi = __shfl_xor_sync(0xFFFFFFFFFFFFFFFFull, bi, s);
                if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
            }
            if (tid == 0) { ids[k] = bi; pw[k] = bv; lg[bi] = -3.402823466e+38f; }
            __syncwarp();
        }
        if (tid == 0) {
            const float mx = pw[0];
            float w[kTopK];
            float s = 0.0f;
#pragma unroll
            for (int k = 0; k < kTopK; ++k) { w[k] = expf(pw[k] - mx); s += w[k]; }
            const float den = s > (1.0f / 16384.0f) ? s : (1.0f / 16384.0f);
            int nl = 0;
#pragma unroll
            for (int k = 0; k < kTopK; ++k) {
                const float ww = w[k] / den;
                P.router_ids[k] = ids[k];
                P.router_w[k] = ww;
                const uint16_t* em = P.lay[0].ex_map;
                const int m = em ? (int)em[ids[k]] : ids[k];
                if (tp_owns_expert(m, P.rank)) {
                    P.local_e[nl] = m;
                    P.lw[nl] = ww;
                    nl++;
                }
            }
            *P.n_local = nl;
        }
    }
}

// Routed gate+up+SwiGLU (blockIdx.y = 0..kTopK-1) + Shared expert gate+up+SwiGLU (blockIdx.y == kTopK)
// in ONE launch across ALL 4 packs (IQ_NATIVE = 0 for Q2_0, 1 for IQ3/v3.1).
template <int IQ_NATIVE, bool USE_XQ8>
__global__ void k_moe_gu_plus_sh(Args P) {
    GX_KACQ();
    const int j = (int)blockIdx.y;
    const int tid = (int)threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int r = (int)blockIdx.x * 8 + wid;
    if (j == kTopK) {
        __shared__ __align__(16) char bq_raw[USE_XQ8 ? 1 : (80 * sizeof(gxi::BlockQ8_1))];
        gxi::BlockQ8_1* bqw = (gxi::BlockQ8_1*)bq_raw;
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
    if (j >= *P.n_local || r >= kFfn) return;
    const int li = tp_local_expert(P.local_e[j]);
    if (IQ_NATIVE) {
        const LayerAddr& L = P.lay[0];
        const uint8_t* ex = tp2_ex_range(L, li);
        const int64_t nbs = kEmbd >> 5;
        float ag = 0.0f, au = 0.0f;
        for (int64_t sb = lane; sb < nbs; sb += 32) {
            ag += gx::iqmoe::dot32(ex + (int64_t)r * L.ex_rbg, sb, (int)L.ex_gt, P.mixed);
            au += gx::iqmoe::dot32(ex + L.ex_gb + (int64_t)r * L.ex_rbu, sb, (int)L.ex_ut, P.mixed);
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
            float xv[16];
            ld_x8f(P.mixed + (b << 6) + xo, xv);
            ld_x8f(P.mixed + (b << 6) + xo + 8, xv + 8);
            const uint32_t wg = *(const uint32_t*)(cg + b * 16 + 4 * part);
            const uint32_t wu = *(const uint32_t*)(cu + b * 16 + 4 * part);
            float sx = 0.0f;
#pragma unroll
            for (int i = 0; i < 16; ++i) sx += xv[i];
            float qg = 0.0f, qu = 0.0f;
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                qg = fmaf((float)((wg >> (2 * i)) & 3u), xv[i], qg);
                qu = fmaf((float)((wu >> (2 * i)) & 3u), xv[i], qu);
            }
            ag += h2f(sg[b]) * (qg - sx);
            au += h2f(su[b]) * (qu - sx);
        }
        ag = warp_red(ag);
        au = warp_red(au);
        if (lane == 0) P.hbuf[(size_t)j * kFfn + r] = silu_f(ag) * au;
    }
}

// ---------------------------------------------------------------- §44.33 bit1: producer-folded AR
// Self-resetting 4-group arrival counter for the 320-block (4 x 80) producer-epilogue AR.
// Each group covers 80 blocks x 8 rows = 640 floats = 160 float4 (identical to k_ar<<<4, 256>>>).

// §44.34 bit1: fast local-fence 4-group AR epilogue.  The 320 producer blocks only fence their own
// L0->L2 writes (device scope, NO PCIe stall); the 4 winning blocks alone do ONE 2.5 KB coalesced
// host-visible burst + ONE __threadfence_system() + flag publish + peer spin, and reduce straight
// from the registers they already hold (no second read of P.block_out).
GXK void t2_ar_epilogue_4grp_fast(const Args& P, int bid, int wid, int lane, float my_val) {
    if constexpr (gx::ActiveSpec::kTP == 1) {
        const int d = bid * 8 + wid;
        if (lane == 0) {
            P.block_out[d] = my_val;
            const float r2 = my_val * 2.0f;
#pragma unroll
            for (int c = 0; c < kHc; ++c)
                P.R[(size_t)c * kEmbd + d] += r2 * sigm_f(P.inject[c] * 0.25f);
        }
        return;
    }
    constexpr int kBPG = gx::ActiveSpec::kArBlocksPerGroup;
    constexpr int kF4G = gx::ActiveSpec::kArF4PerGroup;
    const int tid = (wid << 5) | lane;
    const int grp = bid / kBPG;
    __shared__ float sh_w[8];
    __shared__ int sh_rnd;
    __shared__ int sh_abort;
    __shared__ int sh_last;

    if (lane == 0) sh_w[wid] = my_val;
    __syncthreads();
    if (tid < 2) {
        float4 fv;
        fv.x = sh_w[tid * 4 + 0];
        fv.y = sh_w[tid * 4 + 1];
        fv.z = sh_w[tid * 4 + 2];
        fv.w = sh_w[tid * 4 + 3];
        ((float4*)P.block_out)[bid * 2 + tid] = fv;
    }
    if (wid == 0) __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
    __syncthreads();

    if (tid == 0) {
        const unsigned prev =
            __hip_atomic_fetch_add(&P.ar_grp_done[grp], 1u, __ATOMIC_ACQ_REL,
                                   __HIP_MEMORY_SCOPE_AGENT);
        if (prev == (unsigned)(kBPG - 1)) {
            __hip_atomic_store(&P.ar_grp_done[grp], 0u, __ATOMIC_RELEASE,
                               __HIP_MEMORY_SCOPE_AGENT);
            sh_last = 1;
        } else {
            sh_last = 0;
        }
    }
    __syncthreads();
    if (!sh_last) return;
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");

    if (tid == 0) { sh_rnd = P.ar_round[grp]; sh_abort = 0; }
    __syncthreads();
    const int round = sh_rnd;
    const int slot = round % kArRing;
    const int want = round + 1;
    const int fidx = slot * kArFlagPerSlot + grp * kArFlagLine;

    float4 m;
    const int u = grp * kF4G + tid;
    const int d = u << 2;
    if (tid < kF4G) {
        m = ((const float4*)P.block_out)[u];
        ((float4*)(P.inbox_self + (size_t)slot * kEmbd))[u] = m;
    }
    __threadfence_system();   // flush all 5 writer warps (tid 0..159) before flag publish (only 4 blocks!)
    __syncthreads();
    if (tid == 0) {
        __hip_atomic_store((int*)&P.flag_self[fidx], want, __ATOMIC_RELEASE,
                           __HIP_MEMORY_SCOPE_SYSTEM);
        const long long t0 = wall_clock64();
        if (P.ar_old) {   // 45.3 A/B: shipped baseline spin
            __threadfence_system();
            while (__hip_atomic_load((int*)&P.flag_peer[fidx], __ATOMIC_ACQUIRE,
                                     __HIP_MEMORY_SCOPE_SYSTEM) < want) {
                if (spin_expired(t0, kSpinLimit)) { *P.errflag = 1; sh_abort = 1; break; }
            }
        } else {          // 45.3 arm 1: relaxed poll + s_sleep + link warm-store
            long long nxt = t0 + 800;
            while (__hip_atomic_load((int*)&P.flag_peer[fidx], __ATOMIC_RELAXED,
                                     __HIP_MEMORY_SCOPE_SYSTEM) < want) {
                const long long tn = wall_clock64();
                if (tn >= nxt) {
                    if (P.ar_warm_peer)
                        __hip_atomic_store((int*)P.ar_warm_peer, (int)(unsigned)want,
                                           __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
                    nxt = tn + 800;
                }
                __builtin_amdgcn_s_sleep(1);
                if (spin_expired(t0, kSpinLimit)) { *P.errflag = 1; sh_abort = 1; break; }
            }
            __scoped_atomic_thread_fence(__ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
        }
    }
    __syncthreads();
    if (sh_abort) return;   // 44.37: never write stale peer data into P.R

    float sc[kHc];
#pragma unroll
    for (int c = 0; c < kHc; ++c) sc[c] = sigm_f(P.inject[c] * 0.25f);
    const float4* pb4 = (const float4*)(P.inbox_peer + (size_t)slot * kEmbd);
    if (tid < kF4G) {
        const float4 v = pb4[u];
        float4 r;
        r.x = m.x + v.x;
        r.y = m.y + v.y;
        r.z = m.z + v.z;
        r.w = m.w + v.w;
        ((float4*)P.block_out)[u] = r;
        const float r2x = r.x * 2.0f;
        const float r2y = r.y * 2.0f;
        const float r2z = r.z * 2.0f;
        const float r2w = r.w * 2.0f;
#pragma unroll
        for (int c = 0; c < kHc; ++c) {
            float4* rp = (float4*)(P.R + (size_t)c * kEmbd + d);
            float4 rv = *rp;
            rv.x += r2x * sc[c];
            rv.y += r2y * sc[c];
            rv.z += r2z * sc[c];
            rv.w += r2w * sc[c];
            *rp = rv;
        }
    }
    __syncthreads();
    if (tid == 0) P.ar_round[grp] = want;
}

GXK void t2_ar_epilogue_4grp(const Args& P, int bid, int wid, int lane, float my_val) {
    // §44.34 bit1: 320 producer-side system fences -> 4 (only the winning block of each group).
    if (P.s4_mask & 2) {
        t2_ar_epilogue_4grp_fast(P, bid, wid, lane, my_val);
        return;
    }
    if constexpr (gx::ActiveSpec::kTP == 1) {
        t2_ar_epilogue_4grp_fast(P, bid, wid, lane, my_val);
        return;
    }
    constexpr int kBPG = gx::ActiveSpec::kArBlocksPerGroup;
    constexpr int kF4G = gx::ActiveSpec::kArF4PerGroup;
    const int tid = (wid << 5) | lane;
    const int grp = bid / kBPG;
    __shared__ float sh_w[8];
    __shared__ int sh_rnd;
    __shared__ int sh_abort;
    __shared__ int sh_last;

    if (lane == 0) sh_w[wid] = my_val;
    if (tid == 0) { sh_rnd = P.ar_round[grp]; sh_abort = 0; }
    __syncthreads();

    const int round = sh_rnd;
    const int slot = round % kArRing;
    if (tid < 2) {
        float4 fv;
        fv.x = sh_w[tid * 4 + 0];
        fv.y = sh_w[tid * 4 + 1];
        fv.z = sh_w[tid * 4 + 2];
        fv.w = sh_w[tid * 4 + 3];
        const int u = bid * 2 + tid;
        ((float4*)P.block_out)[u] = fv;
        ((float4*)(P.inbox_self + (size_t)slot * kEmbd))[u] = fv;
    }
    // Wave 0 holds tid 0..1; flush its float4 stores to L2 + host-pinned PCIe RAM before atomic signal!
    if (wid == 0) __threadfence_system();
    __syncthreads();

    if (tid == 0) {
        const unsigned prev =
            __hip_atomic_fetch_add(&P.ar_grp_done[grp], 1u, __ATOMIC_ACQ_REL,
                                   __HIP_MEMORY_SCOPE_AGENT);
        if (prev == (unsigned)(kBPG - 1)) {
            __hip_atomic_store(&P.ar_grp_done[grp], 0u, __ATOMIC_RELEASE,
                               __HIP_MEMORY_SCOPE_AGENT);
            sh_last = 1;
        } else {
            sh_last = 0;
        }
    }
    __syncthreads();
    if (!sh_last) return;

    // Last finishing block of group `grp` publishes the flag, spins for the peer, reduces + hc_write.
    const int want = round + 1;
    const int fidx = slot * kArFlagPerSlot + grp * kArFlagLine;
    if (tid == 0) {
        __threadfence_system();
        __hip_atomic_store((int*)&P.flag_self[fidx], want, __ATOMIC_RELEASE,
                           __HIP_MEMORY_SCOPE_SYSTEM);
        __threadfence_system();
        const long long t0 = wall_clock64();
        while (__hip_atomic_load((int*)&P.flag_peer[fidx], __ATOMIC_ACQUIRE,
                                 __HIP_MEMORY_SCOPE_SYSTEM) < want) {
            if (spin_expired(t0, kSpinLimit)) { *P.errflag = 1; sh_abort = 1; break; }
        }
    }
    __syncthreads();
    if (sh_abort) return;   // 44.37: never write stale peer data into P.R

    float sc[kHc];
#pragma unroll
    for (int c = 0; c < kHc; ++c) sc[c] = sigm_f(P.inject[c] * 0.25f);
    const float4* pb4 = (const float4*)(P.inbox_peer + (size_t)slot * kEmbd);
    if (tid < kF4G) {
        const int u = grp * kF4G + tid;
        const int d = u << 2;
        const float4 v = pb4[u];
        // RDNA3-coherent L2 read of mine (fresh across all 80 producer CUs of this group).
        float4 m;
        m.x = t2_ld_acq_f32(P.block_out + d + 0);
        m.y = t2_ld_acq_f32(P.block_out + d + 1);
        m.z = t2_ld_acq_f32(P.block_out + d + 2);
        m.w = t2_ld_acq_f32(P.block_out + d + 3);
        float4 r;
        r.x = m.x + v.x;
        r.y = m.y + v.y;
        r.z = m.z + v.z;
        r.w = m.w + v.w;
        ((float4*)P.block_out)[u] = r;
        const float r2x = r.x * 2.0f;
        const float r2y = r.y * 2.0f;
        const float r2z = r.z * 2.0f;
        const float r2w = r.w * 2.0f;
#pragma unroll
        for (int c = 0; c < kHc; ++c) {
            float4* rp = (float4*)(P.R + (size_t)c * kEmbd + d);
            float4 rv = *rp;
            rv.x += r2x * sc[c];
            rv.y += r2y * sc[c];
            rv.z += r2z * sc[c];
            rv.w += r2w * sc[c];
            *rp = rv;
        }
    }
    __syncthreads();
    if (tid == 0) P.ar_round[grp] = want;
}

// Direct-L1 sdot4 GEMV [M=kEmbd, K] with the producer-epilogue 4-group AR + hc_write folded in.
// Grid MUST be exactly 320 blocks x 256 threads (320 * 8 == kEmbd); no thread may return early.
template <int DM16>
__global__ void k_gemv_sdot4_l1_ar(Args P, const void* __restrict__ Wq,
                                   const void* __restrict__ Wdm,
                                   const gxi::BlockQ8_1* __restrict__ bq, int64_t K) {
    GX_KACQ();
    const int lane = (int)(threadIdx.x & 31u);
    const int wid = (int)(threadIdx.x >> 5);
    const int64_t row = (int64_t)blockIdx.x * 8 + wid;
    float acc = 0.0f;
    if constexpr (DM16 >= 4) {
        acc = gxi::compact_row_dot_32(DM16, Wq, Wdm, bq, row, kEmbd, K, lane);
    } else if constexpr (DM16 == 2) {
        const int64_t nb = K >> 5;
        const uint8_t* wrow = (const uint8_t*)Wq + row * (K >> 1);
        const float2* drow = (const float2*)Wdm + row * nb;
        for (int64_t b = lane; b < nb; b += 32) {
            const uint4 w = *(const uint4*)(wrow + (b << 4));
            const gxi::BlockQ8_1& bk = bq[b];
            const uint4 qx = *(const uint4*)(bk.qs);
            const uint4 qy = *(const uint4*)(bk.qs + 16);
            int a = gxi::sdot4((int)(w.x & 0x0F0F0F0Fu), (int)qx.x, 0);
            a = gxi::sdot4((int)(w.y & 0x0F0F0F0Fu), (int)qx.y, a);
            a = gxi::sdot4((int)(w.z & 0x0F0F0F0Fu), (int)qx.z, a);
            a = gxi::sdot4((int)(w.w & 0x0F0F0F0Fu), (int)qx.w, a);
            a = gxi::sdot4((int)((w.x >> 4) & 0x0F0F0F0Fu), (int)qy.x, a);
            a = gxi::sdot4((int)((w.y >> 4) & 0x0F0F0F0Fu), (int)qy.y, a);
            a = gxi::sdot4((int)((w.z >> 4) & 0x0F0F0F0Fu), (int)qy.z, a);
            a = gxi::sdot4((int)((w.w >> 4) & 0x0F0F0F0Fu), (int)qy.w, a);
            const float2 dm = drow[b];
            acc = fmaf(dm.x * bk.d, (float)a, acc) - dm.y * (bk.d * (bk.sy0 + bk.sy1));
        }
        acc = gxi::warp_red(acc);
    } else {
        const int64_t ng = K >> 4;
        const int8_t* wrow = (const int8_t*)Wq + row * K;
        const float2* drow = (const float2*)Wdm + row * (DM16 ? (K >> 4) : (K >> 5));
        for (int64_t g = lane; g < ng; g += 32) {
            const uint4 w = *(const uint4*)(wrow + (g << 4));
            const gxi::BlockQ8_1& bk = bq[g >> 1];
            const uint4 qx = *(const uint4*)(bk.qs + (((int)g & 1) << 4));
            int a = gxi::sdot4((int)w.x, (int)qx.x, 0);
            a = gxi::sdot4((int)w.y, (int)qx.y, a);
            a = gxi::sdot4((int)w.z, (int)qx.z, a);
            a = gxi::sdot4((int)w.w, (int)qx.w, a);
            const float2 dm = drow[DM16 ? g : (g >> 1)];
            const float sy = ((int)g & 1) ? bk.sy1 : bk.sy0;
            acc = fmaf(dm.x * bk.d, (float)a, acc) - dm.y * (bk.d * sy);
        }
        acc = gxi::warp_red(acc);
    }
    t2_ar_epilogue_4grp(P, (int)blockIdx.x, wid, lane, acc);
}

static inline bool launch_gemv_sdot4_l1_ar(const Args& P, const I8Mat& m, const void* xq,
                                           int64_t K, hipStream_t s) {
    if (!m.q || !m.dm || !xq || m.dm16 == 3) return false;
    const gxi::BlockQ8_1* bq = (const gxi::BlockQ8_1*)xq;
    const int blocks = kEmbd / 8;  // 320
    switch (m.dm16) {
        case 0: k_gemv_sdot4_l1_ar<0><<<blocks, 256, 0, s>>>(P, m.q, m.dm, bq, K); break;
        case 1: k_gemv_sdot4_l1_ar<1><<<blocks, 256, 0, s>>>(P, m.q, m.dm, bq, K); break;
        case 2: k_gemv_sdot4_l1_ar<2><<<blocks, 256, 0, s>>>(P, m.q, m.dm, bq, K); break;
        case 4: k_gemv_sdot4_l1_ar<4><<<blocks, 256, 0, s>>>(P, m.q, m.dm, bq, K); break;
        case 5: k_gemv_sdot4_l1_ar<5><<<blocks, 256, 0, s>>>(P, m.q, m.dm, bq, K); break;
        case 6: k_gemv_sdot4_l1_ar<6><<<blocks, 256, 0, s>>>(P, m.q, m.dm, bq, K); break;
        case 7: k_gemv_sdot4_l1_ar<7><<<blocks, 256, 0, s>>>(P, m.q, m.dm, bq, K); break;
        case 8: k_gemv_sdot4_l1_ar<8><<<blocks, 256, 0, s>>>(P, m.q, m.dm, bq, K); break;
        case 9: k_gemv_sdot4_l1_ar<9><<<blocks, 256, 0, s>>>(P, m.q, m.dm, bq, K); break;
        case 10: k_gemv_sdot4_l1_ar<10><<<blocks, 256, 0, s>>>(P, m.q, m.dm, bq, K); break;
        default: return false;
    }
    return true;
}

// Routed down + Shared expert down + k_moe_combine directly into P.block_out in ONE launch.
// FUSE_AR: run the 4-group AR + hc_write epilogue in this kernel (no separate k_ar launch).
template <int IQ_NATIVE, bool FUSE_AR = false>
__global__ void k_moe_down_plus_sh(Args P) {
    GX_KACQ();
    __shared__ __align__(16) char sh_raw[2560];   // >= 20*BlockQ8_1 (960 B) and >= 640*float (2560 B)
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
    __syncthreads();
    const int64_t r = (int64_t)blockIdx.x * 8 + wid;
    if (r >= kEmbd) return;
    const int nl = *P.n_local;
    float acc = 0.0f;
    if (IQ_NATIVE) {
        const LayerAddr& L = P.lay[0];
        const int64_t nbs = kFfn >> 5;
        for (int j = 0; j < nl; ++j) {
            const uint8_t* ex =
                tp2_ex_range(L, tp_local_expert(P.local_e[j])) + L.ex_gb + L.ex_ub + r * L.ex_rbd;
            float a = 0.0f;
            for (int64_t sb = lane; sb < nbs; sb += 32)
                a += gx::iqmoe::dot32(ex, sb, (int)L.ex_dt, P.hbuf + (size_t)j * kFfn);
            acc = fmaf(P.lw[j], gx::iqmoe::warp_sum(a), acc);
        }
    } else {
        const int sub = lane >> 2, part = lane & 3;
        const int64_t nb = kFfn >> 6, cb = kFfn >> 2, xo = 16 * (int64_t)part;
        for (int j = 0; j < nl; ++j) {
            const uint8_t* ex =
                (const uint8_t*)P.lay[0].exps + (int64_t)tp_local_expert(P.local_e[j]) * kExpertBytes;
            const uint8_t* base = ex + 2 * kExpertMatBytes;
            const uint8_t* cd = base + r * cb;
            const uint16_t* sd = (const uint16_t*)(base + (int64_t)kEmbd * cb) + r * nb;
            const float* h = P.hbuf + (size_t)j * kFfn;
            float a = 0.0f;
            for (int64_t b = sub; b < nb; b += 8) {
                float xv[16];
                ld_x8f(h + (b << 6) + xo, xv);
                ld_x8f(h + (b << 6) + xo + 8, xv + 8);
                const uint32_t w = *(const uint32_t*)(cd + b * 16 + 4 * part);
                float sx = 0.0f;
#pragma unroll
                for (int i = 0; i < 16; ++i) sx += xv[i];
                float q = 0.0f;
#pragma unroll
                for (int i = 0; i < 16; ++i) q = fmaf((float)((w >> (2 * i)) & 3u), xv[i], q);
                a += h2f(sd[b]) * (q - sx);
            }
            acc = fmaf(P.lw[j], warp_red(a), acc);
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

// ---------------------------------------------------------------- Bit 5a: head HC mix+Q8_K fusion
__global__ void k_head_mix_q8k_1(const float* __restrict__ xn, const float* __restrict__ gate,
                                 float* __restrict__ mixed) {
    GX_KACQ();
    const int d = (int)blockIdx.x * 256 + (int)threadIdx.x;
    const int tid = (int)threadIdx.x;
    const float g0 = xn[d] * sigm_f(gate[d]);
    const float g1 = xn[kEmbd + d] * sigm_f(gate[kEmbd + d]);
    const float g2 = xn[2 * kEmbd + d] * sigm_f(gate[2 * kEmbd + d]);
    const float g3 = xn[3 * kEmbd + d] * sigm_f(gate[3 * kEmbd + d]);
    const float v = 0.25f * (g0 + g1 + g2 + g3);
    float a = fabsf(v), m = v;
    for (int off = 16; off > 0; off >>= 1) {
        const float oa = __shfl_down(a, off), om = __shfl_down(m, off);
        if (oa > a) { a = oa; m = om; }
    }
    __shared__ float sh_a[8], sh_m[8];
    if ((tid & 31) == 0) { sh_a[tid >> 5] = a; sh_m[tid >> 5] = m; }
    __syncthreads();
    __shared__ float isc_s;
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
    mixed[d] = (isc != 0.0f) ? (q / isc) : 0.0f;
}

// §44.31 Bit 0: single-launch fused BF16 head HC (5 launches -> 1 co-resident launch).
__global__ void k_head_hc_bf16_fused(Args P) {
    GX_KACQ();
    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    // ---- Phase A: per-stream RMSNorm -> P.xn, P.rs (persistent over kHc=4)
    for (int c = (int)blockIdx.x; c < kHc; c += (int)gridDim.x) {
        const float* gamma = (const float*)P.o_hc_norm;
        const float* xs = P.R + (size_t)c * kEmbd;
        float* os = P.xn + (size_t)c * kEmbd;
        float ss = 0.0f;
#pragma unroll 4
        for (int i = tid; i < kEmbd; i += 256) ss = fmaf(xs[i], xs[i], ss);
        ss = block_red(ss);
        __shared__ float r_s;
        if (tid == 0) { r_s = rsqrtf(ss / (float)kEmbd + kRmsEps); P.rs[c] = r_s; }
        __syncthreads();
        const float r = r_s;
#pragma unroll 4
        for (int i = tid; i < kEmbd; i += 256) os[i] = xs[i] * r * gamma[(size_t)c * kEmbd + i];
    }
    t2_grid_barrier(P.errflag);

    // ---- Phase B: o_hc_down BF16 [kLR=320][kD=10240] + silu(dot * 0.25f) -> P.lo[320]
    {
        __shared__ float pb[8];
        const uint16_t* Wd = (const uint16_t*)P.o_hc_down;
        const int part = warp & 3;
        const int rloc = warp >> 2;
        const int q4 = (kD / 4) / 8;   // 320 uint4 per quarter
        const int base = part * q4;
        for (int pair = (int)blockIdx.x; pair < (kLR >> 1); pair += (int)gridDim.x) {
            const int row = pair * 2 + rloc;
            const uint4* rp = (const uint4*)(Wd + (size_t)row * kD);
            float s = 0.0f;
            for (int i = base + lane; i < base + q4; i += 32) {
                const uint4 v = rp[i];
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
                P.lo[pair * 2 + tid] = silu_f(acc * 0.25f);
            }
            __syncthreads();
        }
    }
    t2_grid_barrier(P.errflag);

    // ---- Phase C: o_hc_up BF16 [kD=10240][kLR=320] -> P.gate[10240]
    {
        __shared__ float slo[kLR > 0 ? kLR : 1];
        for (int i = tid; i < kLR; i += 256) slo[i] = P.lo[i];
        __syncthreads();
        const uint16_t* Wu = (const uint16_t*)P.o_hc_up;
        const int sub = lane >> 3;      // 0..3
        const int sl = lane & 7;        // 0..7
        const int ng = kD >> 5;         // 320 groups of 32 rows
        for (int g = (int)blockIdx.x; g < ng; g += (int)gridDim.x) {
            const int row = (g * 8 + warp) * 4 + sub;
            const uint4* rp = (const uint4*)(Wu + (size_t)row * kLR);
            float s = 0.0f;
#pragma unroll
            for (int j = 0; j < 5; ++j) {
                const int i = sl + j * 8;
                const uint4 v = rp[i];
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
        }
    }
    t2_grid_barrier(P.errflag);

    // ---- Phase D: gated + stream mean + Q8_K roundtrip -> P.mixed (10 units)
    {
        __shared__ float sh_a[8], sh_m[8], isc_s;
        for (int blk = (int)blockIdx.x; blk < (kEmbd >> 8); blk += (int)gridDim.x) {
            const int d = blk * 256 + tid;
            const float g0 = P.xn[d] * sigm_f(P.gate[d]);
            const float g1 = P.xn[kEmbd + d] * sigm_f(P.gate[kEmbd + d]);
            const float g2 = P.xn[2 * kEmbd + d] * sigm_f(P.gate[2 * kEmbd + d]);
            const float g3 = P.xn[3 * kEmbd + d] * sigm_f(P.gate[3 * kEmbd + d]);
            const float v = 0.25f * (g0 + g1 + g2 + g3);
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
        }
    }
}

static inline int head_hc_fused_grid() {
    static int g = -1;
    if (g < 0) {
        int mb = 0, ncu = 0;
        if (hipOccupancyMaxActiveBlocksPerMultiprocessor(
                &mb, (const void*)k_head_hc_bf16_fused, 256, 0) != hipSuccess || mb <= 0)
            mb = 2;
        int dev = 0;
        if (hipGetDevice(&dev) != hipSuccess || dev < 0) dev = 0;
        if (hipDeviceGetAttribute(&ncu, hipDeviceAttributeMultiprocessorCount, dev) != hipSuccess ||
            ncu <= 0)
            ncu = 48;
        g = mb * ncu;
        const int cap = ncu * 2;   // 192 blocks = 2/CU on 96-CU gfx1100 (co-resident)
        if (g > cap) g = cap;
        if (g < 16) g = 16;
    }
    return g;
}


// ---------------------------------------------------------------- Bit 5b: vectorized 1M QSA indexer
// Coalesced single-read 0-ULP bit-exact block scorer: 128 threads/block process 32 pooled blocks
// per tile (32 blocks x 4 heads = 128 threads).  Reads pool ONCE via 100% coalesced 16-byte uint4
// loads into bank-conflict-free sk[32][136] + sq[4][129], then runs the EXACT 128-step ascending
// FMA loop and (((r0+r1)+r2)+r3) head sum of k_idx_score -> 0-ULP bit-identical!
__global__ void k_idx_score_fast(const __half* __restrict__ pool, const float* __restrict__ dead,
                                 const float* __restrict__ q, int nbmax, const int* __restrict__ posp,
                                 float* __restrict__ score) {
    GX_KACQ();
    const int n_kv = *posp + 1;
    if (n_kv <= kIdxWidth) return;   // below sparse bound, k_idx_select sets nsel = 0
    const int nb = (n_kv + 3) >> 2;
    const int bend = nb < nbmax ? nb : nbmax;
    __shared__ float sq[4][129];                   // +1 pad: 0 bank conflicts across h=0..3
    __shared__ __align__(16) __half sk[32][136];   // +8 half pad (272 B): 0 bank conflicts across j=0..7
    const int tid = (int)threadIdx.x;              // 0..127
    sq[0][tid] = q[tid];
    sq[1][tid] = q[128 + tid];
    sq[2][tid] = q[256 + tid];
    sq[3][tid] = q[384 + tid];
    __syncthreads();

    const int j = tid >> 2;                        // 0..31 pooled block in tile
    const int h = tid & 3;                         // 0..3 indexer head
    const int stride_blk = (int)gridDim.x * 32;
    for (int b0 = (int)blockIdx.x * 32; b0 < bend; b0 += stride_blk) {
        const int nblk = (bend - b0 < 32) ? (bend - b0) : 32;
        const uint4* src = (const uint4*)(pool + (size_t)b0 * 128);
        const int nu4 = nblk * 16;                 // 16 uint4 (256 B) per pooled block
        for (int u = tid; u < nu4; u += 128) {
            ((uint4*)sk[u >> 4])[u & 15] = src[u];
        }
        __syncthreads();

        float r = 0.0f;
        const int b = b0 + j;
        bool part = false;
        if (j < nblk) {
            part = (b == nb - 1) && ((n_kv & 3) != 0);
            float d = 0.0f;
            if (part) {
                for (int i = 0; i < 128; ++i) d = fmaf(sq[h][i], dead[i], d);
            } else {
                const __half* kk = sk[j];
                for (int i = 0; i < 128; ++i) d = fmaf(sq[h][i], __half2float(kk[i]), d);
            }
            r = fmaxf(d, 0.0f);
        }
        const float r1 = __shfl_down(r, 1);
        const float r2 = __shfl_down(r, 2);
        const float r3 = __shfl_down(r, 3);
        if (j < nblk && h == 0) {
            const float s = ((r + r1) + r2) + r3;
            score[b] = part ? (s + 1e9f) : s;
        }
        __syncthreads();
    }
}

// Multi-block 4-pass 8-bit radix histogram + parallel ascending emit (64 co-resident blocks x 256).
// Replaces the single-block 32-pass k_idx_select (~35 ms at 1M -> < 0.15 ms at 1M), set- and
// order-exact to k_idx_select.
static const int kIdxSelBlocks = 64;
static __device__ unsigned g_rad_hist[4][256];
static __device__ int g_blk_gt[kIdxSelBlocks];
static __device__ int g_blk_eq[kIdxSelBlocks];

__global__ void k_idx_select_fast(const float* __restrict__ score, int nbmax, int width,
                                  const int* __restrict__ posp, int* __restrict__ sel,
                                  int* __restrict__ nsel, int* __restrict__ errflag) {
    GX_KACQ();
    const int n_kv = *posp + 1;
    const int bid = (int)blockIdx.x;
    const int tid = (int)threadIdx.x;
    if (n_kv <= width) {
        if (bid == 0 && tid == 0) nsel[0] = 0;
        return;
    }
    const int nb_raw = (n_kv + 3) >> 2;
    const int nb = nb_raw < nbmax ? nb_raw : nbmax;
    const int tailw = (n_kv & 3) ? (n_kv & 3) : 4;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    const int nw = 8;

    __shared__ unsigned sh_h[256];
    __shared__ unsigned sh_chosen;
    __shared__ int sh_rem;

    unsigned thr = 0u;
    unsigned mask = 0u;
    int rem = width;

    // 4 passes of 8-bit radix counting over idx_ordkey(score[0..nb-1]), dedicated hist per pass
    // (zero reset race between passes and only 1 grid barrier per pass!).
    for (int pass = 0; pass < 4; ++pass) {
        const int shift = 24 - pass * 8;
        sh_h[tid] = 0u;
        __syncthreads();
        for (int b = bid * 256 + tid; b < nb; b += kIdxSelBlocks * 256) {
            const unsigned k = idx_ordkey(score[b]);
            if ((k & mask) == thr) {
                const unsigned w = (unsigned)((b == nb - 1) ? tailw : 4);
                atomicAdd(&sh_h[(k >> shift) & 0xFFu], w);
            }
        }
        __syncthreads();
        if (sh_h[tid])
            __hip_atomic_fetch_add(&g_rad_hist[pass][tid], sh_h[tid], __ATOMIC_RELAXED,
                                   __HIP_MEMORY_SCOPE_AGENT);
        t2_grid_barrier(errflag);
        sh_h[tid] =
            __hip_atomic_load(&g_rad_hist[pass][tid], __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT);
        __syncthreads();
        if (tid == 0) {
            int acc = 0;
            unsigned ch = 0u;
            for (int bin = 255; bin >= 0; --bin) {
                const int c = (int)sh_h[bin];
                if (acc + c >= rem) { ch = (unsigned)bin; break; }
                acc += c;
            }
            sh_chosen = ch;
            sh_rem = rem - acc;
        }
        __syncthreads();
        thr |= (sh_chosen << shift);
        mask |= (0xFFu << shift);
        rem = sh_rem;
    }

    // Partition [0, nb) into kIdxSelBlocks contiguous ascending slices so emit preserves exact order
    const int chunk = (nb + kIdxSelBlocks - 1) / kIdxSelBlocks;
    const int b0 = bid * chunk;
    const int b1 = (b0 + chunk < nb) ? (b0 + chunk) : nb;
    int c_gt = 0, c_eq = 0;
    for (int b = b0 + tid; b < b1; b += 256) {
        const unsigned k = idx_ordkey(score[b]);
        const int w = (b == nb - 1) ? tailw : 4;
        if (k > thr) c_gt += w;
        else if (k == thr) c_eq += w;
    }
    // Exact integer warp + block sum (avoids float precision loss)
    __shared__ int sgt[8], seq[8];
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        c_gt += __shfl_down(c_gt, o);
        c_eq += __shfl_down(c_eq, o);
    }
    if (lane == 0) { sgt[wid] = c_gt; seq[wid] = c_eq; }
    __syncthreads();
    if (tid == 0) {
        int tgt = 0, teq = 0;
        for (int i = 0; i < nw; ++i) { tgt += sgt[i]; teq += seq[i]; }
        __hip_atomic_store(&g_blk_gt[bid], tgt, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
        __hip_atomic_store(&g_blk_eq[bid], teq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
    }
    t2_grid_barrier(errflag);
    // All 64 blocks have finished reading all 4 pass histograms -> safe for block 0 to clear them.
    if (bid == 0) {
#pragma unroll
        for (int p = 0; p < 4; ++p)
            __hip_atomic_store(&g_rad_hist[p][tid], 0u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
    }

    __shared__ int sh_off[4];   // [0]=off_gt, [1]=tot_gt, [2]=off_eq, [3]=tot_eq
    if (tid == 0) {
        int ogt = 0, tgt = 0, oeq = 0, teq = 0;
        for (int i = 0; i < kIdxSelBlocks; ++i) {
            const int vgt = __hip_atomic_load(&g_blk_gt[i], __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT);
            const int veq = __hip_atomic_load(&g_blk_eq[i], __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT);
            if (i < bid) { ogt += vgt; oeq += veq; }
            tgt += vgt;
            teq += veq;
        }
        sh_off[0] = ogt; sh_off[1] = tgt; sh_off[2] = oeq; sh_off[3] = teq;
        if (bid == 0) {
            const int tot = tgt + teq;
            nsel[0] = (tot < width) ? tot : width;
        }
    }
    __syncthreads();

    __shared__ int sw[8], soff[9];
    // Pass 1: emit blocks with k > thr in ascending order
    if (sh_off[0] < width) {
        int base = sh_off[0];
        for (int start = b0; start < b1; start += 256) {
            const int b = start + tid;
            int w = 0;
            if (b < b1 && idx_ordkey(score[b]) > thr) w = (b == nb - 1) ? tailw : 4;
            int inc = w;
#pragma unroll
            for (int off = 1; off < 32; off <<= 1) {
                const int v = __shfl_up_sync(0xFFFFFFFFFFFFFFFFull, inc, off);
                if (lane >= off) inc += v;
            }
            if (lane == 31) sw[wid] = inc;
            __syncthreads();
            if (tid == 0) {
                int acc = 0;
                for (int i = 0; i < nw; ++i) { soff[i] = acc; acc += sw[i]; }
                soff[nw] = acc;
            }
            __syncthreads();
            const int at = base + soff[wid] + (inc - w);
            if (w) for (int c = 0; c < w; ++c) {
                const int po = at + c;
                if (po >= 0 && po < width) sel[po] = b * 4 + c;
            }
            base += soff[nw];
            __syncthreads();
            if (base >= width) break;
        }
    }
    // Pass 2: emit blocks with k == thr filling remainder up to width
    const int tot_gt = sh_off[1];
    const int need_global = width - tot_gt;
    if (need_global > 0 && sh_off[2] < need_global) {
        int base = tot_gt + sh_off[2];
        for (int start = b0; start < b1; start += 256) {
            const int b = start + tid;
            int w = 0;
            if (b < b1 && idx_ordkey(score[b]) == thr) w = (b == nb - 1) ? tailw : 4;
            int inc = w;
#pragma unroll
            for (int off = 1; off < 32; off <<= 1) {
                const int v = __shfl_up_sync(0xFFFFFFFFFFFFFFFFull, inc, off);
                if (lane >= off) inc += v;
            }
            if (lane == 31) sw[wid] = inc;
            __syncthreads();
            if (tid == 0) {
                int acc = 0;
                for (int i = 0; i < nw; ++i) { soff[i] = acc; acc += sw[i]; }
                soff[nw] = acc;
            }
            __syncthreads();
            const int at = base + soff[wid] + (inc - w);
            if (w) for (int c = 0; c < w; ++c) {
                const int po = at + c;
                if (po >= 0 && po < width) sel[po] = b * 4 + c;
            }
            base += soff[nw];
            __syncthreads();
            if (base >= width) break;
        }
    }
}

// §45.9: lean decode MoE (<=96 VGPR / <=16 KB LDS) + flattened FUSE_AR epilogue.
#include "kernels/moe_decode_lean.hip"
// Phase 4 Wave 4A: Spec-parameterized 0-ULP GDN split + zero-barrier claim/done HC read.
#include "kernels/decode_w4a.hip"
// Phase 4 Wave 4B: Persistent claim/done MoE mini-megakernel (6 -> 1 launch on cpu-moe-cold).
#include "kernels/moe_k3.hip"
// Phase 4 Wave 4D: Calibration-Free StateQuant INT8 g16 + BDR GDN (3.56x smaller state).
#include "kernels/gdn_statequant.hip"
// Phase 4 Wave 4F: Final zero-grid-barrier indexer select + 0-ULP prefetched/single-acq QSA decode.
#include "kernels/decode_w4f.hip"
// Roadmap v4 Wave 6C.1 (§48.3a): device-threshold QSA + 1-block 0..128K LDS radix indexer.
#include "kernels/decode_w6c_idx.hip"
// Roadmap v5 Stage §50.1 Pass 3: Split-K A8 HC, Q8H16 SWZ/KTILE, GDN 8-split, Direct-Push AR,
// Fused Router+shexp Q8, Q8_1 NT MoE, Q6_K sdot4 lm_head, 32-split GQA-8 Shared-KV QSA.
#include "kernels/decode_s50_fast.hip"

}  // namespace tp2
}  // namespace gx
