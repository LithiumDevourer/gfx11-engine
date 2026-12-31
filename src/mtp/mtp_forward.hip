// src/mtp/mtp_forward.hip — Qwen3.8-Flash-Next MTP draft layer (1 dense layer + 512 S2 Q2_0 experts)
//
// Cell semantics (same bookkeeping as the reference drafter):
//   cell c = (main-model post-L47 residual at position c, token at position c+1) at rope position c;
//   its output predicts the token at position c+2.
// The MTP owns a dense QSA KV cache (NKV=2 heads x kMaxCells x 256) and is driven one cell at a
// time: `front` fills the KV slot and the attention-site hyper-connection read, `rest` runs
// attention -> MLP -> mixer -> draft head.
//
// Both cards replicate the dense path bit-identically (the main model's residual stream R is
// already replicated); only the 512 experts (parity split, card r owns (id&1)==r) and the draft-head
// rows (card r owns global rows [rank*124160, +124160)) are split.  The MoE routed sum reuses the
// harness `ar2()` reduction over E.c[r].P.block_out.
#pragma once

#include <chrono>
#include <algorithm>
#include "mtp/ngram_draft.hpp"

namespace mtp {

static constexpr int kNH = 24;                // q heads (24 x [256 q | 256 gate] = 12288)
static constexpr int kNKV = 2;                // kv heads (GQA 12:1)
static constexpr int kHD = 256;               // head dim
static constexpr int kMaxCells = 8192;   // drafter KV ring capacity (power of two); 8 MB/card
static constexpr int kCellMask = kMaxCells - 1;
static_assert((kMaxCells & kCellMask) == 0, "mtp::kMaxCells must be a power of two");
static constexpr int kQRows = kNH * 2 * kHD;  // 12288 q_proj rows
static constexpr int kORows = kNH * kHD;      // 6144 o_proj cols

#define MTP_TQ(m, xp, yp, MM, KK, s, tag)                                                       \
    do {                                                                                        \
        if (!tq8((m), (xp), (yp), (MM), (KK), (s), (tag))) {                                     \
            std::fprintf(stderr, "mtp: %s has no I8SoA blob\n", (tag));                           \
            std::fflush(stderr);                                                                 \
            std::exit(2);                                                                        \
        }                                                                                        \
    } while (0)

// ---------------------------------------------------------------- device kernels

__device__ __forceinline__ void mtp_neox(float* v, int cell) {
    if (threadIdx.x < tp2::kNrot / 2) {
        const int i = (int)threadIdx.x;
        const float th = (float)cell * __powf(tp2::kRopeBase, -2.0f * (float)i / (float)tp2::kNrot);
        const float cs = __cosf(th), sn = __sinf(th);
        const float a = v[i], b = v[i + tp2::kNrot / 2];
        v[i] = a * cs - b * sn;
        v[i + tp2::kNrot / 2] = a * sn + b * cs;
    }
}

// out = x * rms(x) * gamma over one row of n elements (n <= 10240), single block.
__global__ void k_mtp_rms_w(const float* __restrict__ x, const float* __restrict__ gamma,
                            float* __restrict__ out, int n) {
    float ss = 0.f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) ss = fmaf(x[i], x[i], ss);
    ss = tp2::block_red(ss);
    const float r = rsqrtf(ss / (float)n + tp2::kRmsEps);
    for (int i = threadIdx.x; i < n; i += blockDim.x) out[i] = x[i] * r * gamma[i];
}

// R[c*2560 + d] = h2[c*2560 + d] + e2[d]
__global__ void k_mtp_add_bcast(float* __restrict__ R, const float* __restrict__ h2,
                                const float* __restrict__ e2) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < tp2::kD; i += blockDim.x * gridDim.x) {
        const int d = i - (i / tp2::kEmbd) * tp2::kEmbd;
        R[i] = h2[i] + e2[d];
    }
}

// k row: per-head RMSNorm (k_norm; the +1 Gemma offset is already folded in the pack) + NEOX rope.
__global__ void k_mtp_k_rope(const float* __restrict__ k, const float* __restrict__ gamma,
                             __half* __restrict__ kc, int cell) {
    const int h = (int)blockIdx.x;
    const float* src = k + (int64_t)h * kHD;
    float ss = 0.f;
    for (int i = threadIdx.x; i < kHD; i += blockDim.x) ss = fmaf(src[i], src[i], ss);
    ss = tp2::block_red(ss);
    const float r = rsqrtf(ss / (float)kHD + tp2::kRmsEps);
    __shared__ float v[kHD];
    for (int i = threadIdx.x; i < kHD; i += blockDim.x) v[i] = src[i] * r * gamma[i];
    __syncthreads();
    mtp_neox(v, cell);
    __syncthreads();
    __half* dst = kc + ((int64_t)h * kMaxCells + (cell & kCellMask)) * kHD;
    for (int i = threadIdx.x; i < kHD; i += blockDim.x) dst[i] = __float2half(v[i]);
}

__global__ void k_mtp_v_append(const float* __restrict__ v, __half* __restrict__ vc, int cell) {
    const int h = (int)blockIdx.x;
    const float* src = v + (int64_t)h * kHD;
    __half* dst = vc + ((int64_t)h * kMaxCells + (cell & kCellMask)) * kHD;
    for (int i = threadIdx.x; i < kHD; i += blockDim.x) dst[i] = __float2half(src[i]);
}

// q rows: 24 heads x [256 q | 256 gate]; qcur[h*256 + i] = rmsnorm(q[h*512 + i], q_norm) roped.
__global__ void k_mtp_q_rope(const float* __restrict__ qfull, const float* __restrict__ gamma,
                             float* __restrict__ qcur, int cell) {
    const int h = (int)blockIdx.x;
    const float* src = qfull + (int64_t)h * 2 * kHD;
    float ss = 0.f;
    for (int i = threadIdx.x; i < kHD; i += blockDim.x) ss = fmaf(src[i], src[i], ss);
    ss = tp2::block_red(ss);
    const float r = rsqrtf(ss / (float)kHD + tp2::kRmsEps);
    __shared__ float v[kHD];
    for (int i = threadIdx.x; i < kHD; i += blockDim.x) v[i] = src[i] * r * gamma[i];
    __syncthreads();
    mtp_neox(v, cell);
    float* dst = qcur + (int64_t)h * kHD;
    for (int i = threadIdx.x; i < kHD; i += blockDim.x) dst[i] = v[i];
}

// Dense causal attention over cells [0, n) for one q head; the sigmoid output gate is read from the
// second half of the same q row.  Mirrors tp2::k_qsa_attn (softmax scale 1/16, online max).
__global__ void k_mtp_attn(const float* __restrict__ qfull, const float* __restrict__ qcur,
                           const __half* __restrict__ kc, const __half* __restrict__ vc,
                           float* __restrict__ out, int n) {
    const int h = (int)blockIdx.x;
    const int kv = (h * kNKV) / kNH;
    const float* q = qcur + (int64_t)h * kHD;
    const float* gate = qfull + (int64_t)h * 2 * kHD + kHD;
    const __half* kbase = kc + (int64_t)kv * kMaxCells * kHD;
    const __half* vbase = vc + (int64_t)kv * kMaxCells * kHD;
    float* o = out + (int64_t)h * kHD;
    const int tid = (int)threadIdx.x;
    const int lane = tid & 31, wid = tid >> 5, nw = (int)(blockDim.x >> 5);
    __shared__ float sh[tp2::kQsaTile];
    __shared__ float wr[8];
    float m = -1e30f, l = 0.f, acc = 0.f;
    const int c_beg = (n > kMaxCells) ? (n - kMaxCells) : 0;
    const int n_eff = n - c_beg;
    for (int t0 = 0; t0 < n_eff; t0 += tp2::kQsaTile) {
        const int cnt = min(tp2::kQsaTile, n_eff - t0);
        __syncthreads();
        for (int j = wid; j < cnt; j += nw) {
            const __half* kr = kbase + (int64_t)((c_beg + t0 + j) & kCellMask) * kHD;
            float s = 0.f;
            for (int u = 0; u < kHD / 32; ++u) {
                const int dd = u * 32 + lane;
                s = fmaf(q[dd], __half2float(kr[dd]), s);
            }
            for (int off = 16; off > 0; off >>= 1) s += __shfl_down(s, off);
            if (lane == 0) sh[j] = s * 0.0625f;
        }
        __syncthreads();
        float tmax = -1e30f;
        if (tid < 32) {
            for (int j = tid; j < cnt; j += 32) tmax = fmaxf(tmax, sh[j]);
            for (int off = 16; off > 0; off >>= 1) tmax = fmaxf(tmax, __shfl_xor(tmax, off));
            if (tid == 0) wr[0] = tmax;
        }
        __syncthreads();
        const float mnew = fmaxf(m, wr[0]);
        const float alpha = __expf(m - mnew);
        float ts = 0.f;
        for (int j = tid; j < cnt; j += blockDim.x) {
            const float e = __expf(sh[j] - mnew);
            sh[j] = e;
            ts += e;
        }
        ts = tp2::block_red(ts);
        __syncthreads();
        float a = acc * alpha;
        for (int j = 0; j < cnt; ++j)
            a = fmaf(sh[j], __half2float(vbase[(int64_t)((c_beg + t0 + j) & kCellMask) * kHD + tid]), a);
        acc = a;
        m = mnew;
        l = l * alpha + ts;
        __syncthreads();
    }
    o[tid] = (acc / l) * tp2::sigm_f(gate[tid]);
}

// Wave 2A (§46.3): device-pointer cell variants so MTP front & full capture into ONE HIP graph
// per card serving all cells 0..kMaxCells-1 with zero recaptures.
__global__ void k_mtp_k_rope_d(const float* __restrict__ k, const float* __restrict__ gamma,
                               __half* __restrict__ kc, const int* __restrict__ d_cell, int pos_off) {
    const int c = *d_cell;
    const int h = (int)blockIdx.x;
    const float* src = k + (int64_t)h * kHD;
    float ss = 0.f;
    for (int i = threadIdx.x; i < kHD; i += blockDim.x) ss = fmaf(src[i], src[i], ss);
    ss = tp2::block_red(ss);
    const float r = rsqrtf(ss / (float)kHD + tp2::kRmsEps);
    __shared__ float v[kHD];
    for (int i = threadIdx.x; i < kHD; i += blockDim.x) v[i] = src[i] * r * gamma[i];
    __syncthreads();
    mtp_neox(v, c + pos_off);
    __syncthreads();
    __half* dst = kc + ((int64_t)h * kMaxCells + (c & kCellMask)) * kHD;
    for (int i = threadIdx.x; i < kHD; i += blockDim.x) dst[i] = __float2half(v[i]);
}

__global__ void k_mtp_v_append_d(const float* __restrict__ v, __half* __restrict__ vc,
                                 const int* __restrict__ d_cell) {
    const int cell = *d_cell;
    const int h = (int)blockIdx.x;
    const float* src = v + (int64_t)h * kHD;
    __half* dst = vc + ((int64_t)h * kMaxCells + (cell & kCellMask)) * kHD;
    for (int i = threadIdx.x; i < kHD; i += blockDim.x) dst[i] = __float2half(src[i]);
}

__global__ void k_mtp_q_rope_d(const float* __restrict__ qfull, const float* __restrict__ gamma,
                               float* __restrict__ qcur, const int* __restrict__ d_cell, int pos_off) {
    const int cell = *d_cell + pos_off;
    const int h = (int)blockIdx.x;
    const float* src = qfull + (int64_t)h * 2 * kHD;
    float ss = 0.f;
    for (int i = threadIdx.x; i < kHD; i += blockDim.x) ss = fmaf(src[i], src[i], ss);
    ss = tp2::block_red(ss);
    const float r = rsqrtf(ss / (float)kHD + tp2::kRmsEps);
    __shared__ float v[kHD];
    for (int i = threadIdx.x; i < kHD; i += blockDim.x) v[i] = src[i] * r * gamma[i];
    __syncthreads();
    mtp_neox(v, cell);
    float* dst = qcur + (int64_t)h * kHD;
    for (int i = threadIdx.x; i < kHD; i += blockDim.x) dst[i] = v[i];
}

// §47.1 Wave D0: ring-buffer causal attention over [max(*d_start, *d_cell - kMaxCells + 1), *d_cell].
// Bit-identical to [0, *d_cell] whenever *d_start == 0 and *d_cell < kMaxCells; scales cleanly to 32K-1M.
__global__ void k_mtp_attn_d(const float* __restrict__ qfull, const float* __restrict__ qcur,
                             const __half* __restrict__ kc, const __half* __restrict__ vc,
                             float* __restrict__ out, const int* __restrict__ d_cell,
                             const int* __restrict__ d_start) {
    const int c_end = *d_cell;
    const int c_st = d_start ? *d_start : 0;
    const int c_min = c_end - kMaxCells + 1;
    int c_beg = (c_st > c_min) ? c_st : c_min;
    if (c_beg < 0) c_beg = 0;
    const int n = c_end - c_beg + 1;
    const int h = (int)blockIdx.x;
    const int kv = (h * kNKV) / kNH;
    const float* q = qcur + (int64_t)h * kHD;
    const float* gate = qfull + (int64_t)h * 2 * kHD + kHD;
    const __half* kbase = kc + (int64_t)kv * kMaxCells * kHD;
    const __half* vbase = vc + (int64_t)kv * kMaxCells * kHD;
    float* o = out + (int64_t)h * kHD;
    const int tid = (int)threadIdx.x;
    if (n <= 0) { o[tid] = 0.f; return; }
    const int lane = tid & 31, wid = tid >> 5, nw = (int)(blockDim.x >> 5);
    __shared__ float sh[tp2::kQsaTile];
    __shared__ float wr[8];
    float m = -1e30f, l = 0.f, acc = 0.f;
    for (int t0 = 0; t0 < n; t0 += tp2::kQsaTile) {
        const int cnt = min(tp2::kQsaTile, n - t0);
        __syncthreads();
        for (int j = wid; j < cnt; j += nw) {
            const __half* kr = kbase + (int64_t)((c_beg + t0 + j) & kCellMask) * kHD;
            float s = 0.f;
            for (int u = 0; u < kHD / 32; ++u) {
                const int dd = u * 32 + lane;
                s = fmaf(q[dd], __half2float(kr[dd]), s);
            }
            for (int off = 16; off > 0; off >>= 1) s += __shfl_down(s, off);
            if (lane == 0) sh[j] = s * 0.0625f;
        }
        __syncthreads();
        float tmax = -1e30f;
        if (tid < 32) {
            for (int j = tid; j < cnt; j += 32) tmax = fmaxf(tmax, sh[j]);
            for (int off = 16; off > 0; off >>= 1) tmax = fmaxf(tmax, __shfl_xor(tmax, off));
            if (tid == 0) wr[0] = tmax;
        }
        __syncthreads();
        const float mnew = fmaxf(m, wr[0]);
        const float alpha = __expf(m - mnew);
        float ts = 0.f;
        for (int j = tid; j < cnt; j += blockDim.x) {
            const float e = __expf(sh[j] - mnew);
            sh[j] = e;
            ts += e;
        }
        ts = tp2::block_red(ts);
        __syncthreads();
        float a = acc * alpha;
        for (int j = 0; j < cnt; ++j)
            a = fmaf(sh[j], __half2float(vbase[(int64_t)((c_beg + t0 + j) & kCellMask) * kHD + tid]), a);
        acc = a;
        m = mnew;
        l = l * alpha + ts;
        __syncthreads();
    }
    o[tid] = (acc / l) * tp2::sigm_f(gate[tid]);
}

// S2 Q2_0 gate/up: inter[2r] = gate row r, inter[2r+1] = up row r; scales live at kS2InterScales.
// Same math as tp2::q2soa_gu4 (sum q*x - sum x == sum (q-1)*x), different plane strides.
#if !GX_ACTIVE_IS_GLIMMER15
__device__ __forceinline__ void mtp_gu4_s2(const uint8_t* __restrict__ ex, const float* __restrict__ x,
                                           int lane, int64_t r0, float* __restrict__ g,
                                           float* __restrict__ u) {
    const int sub = lane >> 2, part = lane & 3;
    const int64_t nb = tp2::kEmbd >> 6;   // 40 blocks of 64 values per 2560-row
    const int64_t cb = tp2::kEmbd >> 2;   // 640 code bytes per row
    const int64_t xo = 16 * (int64_t)part;
    const uint8_t* cg = ex + 2 * r0 * cb;
    const uint8_t* cu = cg + cb;
    const uint16_t* sg = (const uint16_t*)(ex + kS2InterScales) + 2 * r0 * nb;
    const uint16_t* su = sg + nb;
    float ag[4] = {0.f, 0.f, 0.f, 0.f}, au[4] = {0.f, 0.f, 0.f, 0.f};
    for (int64_t b = sub; b < nb; b += 8) {
        float xv[16];
        tp2::ld_x8f(x + (b << 6) + xo, xv);
        tp2::ld_x8f(x + (b << 6) + xo + 8, xv + 8);
        uint32_t wg[4], wu[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            wg[k] = *(const uint32_t*)(cg + k * 2 * cb + b * 16 + 4 * part);
            wu[k] = *(const uint32_t*)(cu + k * 2 * cb + b * 16 + 4 * part);
        }
        float sx = 0.f;
#pragma unroll
        for (int i = 0; i < 16; ++i) sx += xv[i];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            float qg = 0.f, qu = 0.f;
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                qg = fmaf((float)((wg[k] >> (2 * i)) & 3u), xv[i], qg);
                qu = fmaf((float)((wu[k] >> (2 * i)) & 3u), xv[i], qu);
            }
            ag[k] += tp2::h2f(sg[k * 2 * nb + b]) * (qg - sx);
            au[k] += tp2::h2f(su[k * 2 * nb + b]) * (qu - sx);
        }
    }
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        g[k] = tp2::warp_red(ag[k]);
        u[k] = tp2::warp_red(au[k]);
    }
}

// S2 Q2_0 down projection (K = 640): codes at kS2DownCodes, scales at kS2DownScales.
__device__ __forceinline__ void mtp_down4_s2(const uint8_t* __restrict__ ex, const float* __restrict__ h,
                                             int lane, int64_t r0, float* __restrict__ out) {
    const int sub = lane >> 2, part = lane & 3;
    const int64_t nb = tp2::kFfn >> 6;   // 10
    const int64_t cb = tp2::kFfn >> 2;   // 160
    const int64_t xo = 16 * (int64_t)part;
    const uint8_t* cd = ex + kS2DownCodes + r0 * cb;
    const uint16_t* sd = (const uint16_t*)(ex + kS2DownScales) + r0 * nb;
    float acc[4] = {0.f, 0.f, 0.f, 0.f};
    for (int64_t b = sub; b < nb; b += 8) {
        float xv[16];
        tp2::ld_x8f(h + (b << 6) + xo, xv);
        tp2::ld_x8f(h + (b << 6) + xo + 8, xv + 8);
        uint32_t w[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) w[k] = *(const uint32_t*)(cd + k * cb + b * 16 + 4 * part);
        float sx = 0.f;
#pragma unroll
        for (int i = 0; i < 16; ++i) sx += xv[i];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            float q = 0.f;
#pragma unroll
            for (int i = 0; i < 16; ++i) q = fmaf((float)((w[k] >> (2 * i)) & 3u), xv[i], q);
            acc[k] += tp2::h2f(sd[k * nb + b]) * (q - sx);
        }
    }
#pragma unroll
    for (int k = 0; k < 4; ++k) out[k] = tp2::warp_red(acc[k]);
}

__global__ void k_mtp_moe_gu(tp2::Args P) {
    const int j = (int)blockIdx.y;
    if (j >= *P.n_local) return;
    const uint8_t* ex = (const uint8_t*)P.lay[0].exps + (int64_t)(P.local_e[j] >> 1) * kExpertBlobBytes;
    const int nw = (int)(blockDim.x >> 5);
    const int wid = (int)(threadIdx.x >> 5);
    const int lane = (int)(threadIdx.x & 31);
    const int64_t r0 = (int64_t)(blockIdx.x * nw + wid) * 4;
    if (r0 >= tp2::kFfn) return;
    float g[4], u[4];
    mtp_gu4_s2(ex, P.mixed, lane, r0, g, u);
    if (lane == 0) {
        float* h = P.hbuf + (int64_t)j * tp2::kFfn;
#pragma unroll
        for (int k = 0; k < 4; ++k) h[r0 + k] = tp2::silu_f(g[k]) * u[k];
    }
}

__global__ void k_mtp_moe_down(tp2::Args P) {
    const int nw = (int)((blockDim.x * gridDim.x) >> 5);
    const int gw = (int)((blockIdx.x * blockDim.x + threadIdx.x) >> 5);
    const int lane = (int)(threadIdx.x & 31);
    const int nl = *P.n_local;
    for (int64_t r0 = (int64_t)gw * 4; r0 < tp2::kEmbd; r0 += (int64_t)nw * 4) {
        float acc[4] = {0.f, 0.f, 0.f, 0.f};
        for (int j = 0; j < nl; ++j) {
            const uint8_t* ex = (const uint8_t*)P.lay[0].exps +
                                (int64_t)(P.local_e[j] >> 1) * kExpertBlobBytes;
            float d[4];
            mtp_down4_s2(ex, P.hbuf + (int64_t)j * tp2::kFfn, lane, r0, d);
#pragma unroll
            for (int k = 0; k < 4; ++k) acc[k] = fmaf(P.lw[j], d[k], acc[k]);
        }
        if (lane == 0) {
#pragma unroll
            for (int k = 0; k < 4; ++k) P.routed[r0 + k] = acc[k];
        }
    }
}

// Draft-vocab head scan: this card's compacted subset -> (max logit, sumexp, subset index) into
// out3 so one 12-byte D2H per card delivers everything the host fold needs.
__global__ void k_mtp_head_scan(const float* __restrict__ logits, const int32_t* __restrict__ gid,
                                const int32_t* __restrict__ idx, int n, int rowbase,
                                float* __restrict__ out3) {
    int bi = -1;
    float bv = -INFINITY;
    for (int i = (int)threadIdx.x; i < n; i += (int)blockDim.x) {
        const float v = logits[gid[i] - rowbase];
        const int ii = idx[i];
        if (v > bv || (v == bv && (bi < 0 || ii < bi))) { bv = v; bi = ii; }
    }
    __shared__ int si[256];
    __shared__ float sv[256];
    si[threadIdx.x] = bi;
    sv[threadIdx.x] = bv;
    __syncthreads();
    for (int s = (int)(blockDim.x >> 1); s > 0; s >>= 1) {
        if ((int)threadIdx.x < s) {
            const int o = (int)threadIdx.x + s;
            const bool take = sv[o] > sv[threadIdx.x] ||
                              (sv[o] == sv[threadIdx.x] && si[o] >= 0 &&
                               (si[threadIdx.x] < 0 || si[o] < si[threadIdx.x]));
            if (take) { sv[threadIdx.x] = sv[o]; si[threadIdx.x] = si[o]; }
        }
        __syncthreads();
    }
    const float gmax = sv[0];
    float ss = 0.f;
    for (int i = (int)threadIdx.x; i < n; i += (int)blockDim.x)
        ss += __expf(logits[gid[i] - rowbase] - gmax);
    ss = tp2::block_red(ss);
    if (threadIdx.x == 0) { out3[0] = gmax; out3[1] = ss; out3[2] = (float)si[0]; }
}

// Wave 2B (§46.4): 0-ULP indexed dvocab mtp.head GEMV. Computes ONLY the d.dv_n rows
// actually scanned by k_mtp_head_scan (68,514 on card 0 / 37,785 on card 1 vs 124,160/card),
// calling the identical gxf::kq_lane<T> + gxf::warp_reduce_sum sequence as gemv_fast_n_kernel.
template <uint32_t T, int R>
__global__ void k_mtp_head_dvocab(const uint8_t* __restrict__ W, const float* __restrict__ x,
                                  float* __restrict__ logits, const int32_t* __restrict__ dv_gid,
                                  int dv_n, int rowbase, int64_t K) {
    constexpr int BB = gx::QT<T>::kBB;
    const int lane = (int)(threadIdx.x & 31u);
    const int warp = (int)((blockIdx.x * blockDim.x + threadIdx.x) >> 5);
    const int i0 = warp * R;
    if (i0 >= dv_n) return;
    const int64_t nb = K >> 8;
    const int64_t rstride = nb * (int64_t)BB;
    const float* xl = x + lane;
    const int cnt = (dv_n - i0 < R) ? (dv_n - i0) : R;
    int rows[R];
    float acc[R];
#pragma unroll
    for (int t = 0; t < R; ++t) {
        rows[t] = (t < cnt) ? (dv_gid[i0 + t] - rowbase) : 0;
        acc[t] = 0.0f;
    }
    if (cnt == R) {
        for (int64_t b = 0; b < nb; ++b) {
            float xv[8];
#pragma unroll
            for (int u = 0; u < 8; ++u) xv[u] = xl[(b << 8) + 32 * u];
#pragma unroll
            for (int t = 0; t < R; ++t)
                acc[t] = gxf::kq_lane<T>(acc[t], W + (int64_t)rows[t] * rstride + b * BB, lane, xv);
        }
    } else {
        for (int64_t b = 0; b < nb; ++b) {
            float xv[8];
#pragma unroll
            for (int u = 0; u < 8; ++u) xv[u] = xl[(b << 8) + 32 * u];
            for (int t = 0; t < cnt; ++t)
                acc[t] = gxf::kq_lane<T>(acc[t], W + (int64_t)rows[t] * rstride + b * BB, lane, xv);
        }
    }
#pragma unroll
    for (int t = 0; t < R; ++t) {
        const float v = gxf::warp_reduce_sum(acc[t]);
        if (lane == 0 && t < cnt) logits[rows[t]] = v;
    }
}

#include "mtp/decode_d3_mtp.hip"
#endif  // !GX_ACTIVE_IS_GLIMMER15

// ---------------------------------------------------------------- host side

// GX_MTP_TRACE=1 prints each launch group so a hang is localisable from the log.
// Rope-position offset for the drafter's K/V (debug knob: the cell index is the reference's
// convention, but an off-by-one here is invisible in the code and loud in the hit rate).
static int g_pos_off = 0;

static inline void mtp_trace(const char* what) {
    static const bool on = std::getenv("GX_MTP_TRACE") != nullptr;
    if (!on) return;
    std::printf("[mtp] %s\n", what);
    std::fflush(stdout);
}

struct EvictCost {
    double t1_ms = 0.0;
    double verify_ms[tp2::kMaxT + 1] = {0.0};
    double rb_ms = 0.0;
    double draft_ms = 0.0;
    double catch_ms = 0.0;
    int max_K = 0;
    bool use_graph = false;
    bool lazy = false;
    bool ready = false;
};

static constexpr int kPinSlots = 16;

struct Mtp {
    Pack pack;
    Dev c[2];
    bool ready = false;
    std::vector<float> hR;     // 10240 staging for the residual rows
    std::vector<float> hEmb;   // 2560 staging for the embedding rows
    std::vector<float> fold;   // per-card [mx, lse] pulled back
    std::vector<int32_t> foldi;
    int n_push = 0;
    // Wave 2A (§46.3): device cell scalar, 16-slot pinned H2D ring, and captured per-card MTP graphs.
    // Wave D0 (§47.1): d_start / h_start_pin anchor the ring-buffer valid window for 32K-1M ctx.
    int* d_cell[2] = {nullptr, nullptr};
    int* d_start[2] = {nullptr, nullptr};
    gx_dice::DiceParam* d_dice[2] = {nullptr, nullptr};
    gx_dice::DiceParam* h_dice_pin = nullptr;
    float* hblk[2] = {nullptr, nullptr};
    int hblk_n[2] = {0, 0};
    int* h_cell_pin = nullptr;
    int* h_start_pin = nullptr;
    float* h_emb_pin = nullptr;
    float* h_R_pin = nullptr;
    int pin_slot = 0;
    int pin_inflight = 0;
    hipGraph_t front_graph[2] = {nullptr, nullptr};
    hipGraphExec_t front_exec[2] = {nullptr, nullptr};
    hipGraph_t full_graph[2] = {nullptr, nullptr};
    hipGraphExec_t full_exec[2] = {nullptr, nullptr};
    bool graph_ready = false;
    int graph_pos_off = 0;
    EvictCost evict;
    NgramDrafter ngram;
    int32_t last_tok2 = -1;   // Wave D4A: free top-2 draft candidate
    float last_prob2 = 0.0f;
    // v0.6.0-rc2 (F5): Native blk.40 .gguf MTP runtime state for NemoChonk-Nano-95B
    bool is_nc_gguf = false;
    bool nc_chain_ready = false;
    bool nc_hid_primed = false;
    gx::Shard nc_mtp_shard;
    std::vector<void*> nc_mtp_allocs[2];
    float* d_nc_emb[2] = {nullptr, nullptr};
    float* d_nc_hid[2] = {nullptr, nullptr};
    float* d_nc_out[2] = {nullptr, nullptr};
    float* d_nc_logits[2] = {nullptr, nullptr};
    float* h_nc_logits_pin = nullptr;
    int nc_head_rows[2] = {0, 0};
    int nc_head_off[2]  = {0, 0};
    int nc_rt_vocab     = 0;
};

// §45.5: lazy GDN verify is on by default; GX_LAZY_GDN=0 restores the §45.4 snapshot path (A/B).
static inline bool lazy_gdn() {
    static const char* e = std::getenv("GX_LAZY_GDN");
    static const bool on = (e == nullptr) || (std::atoi(e) != 0);
    return on;
}

// Wave 2A (§46.3): graphed MTP cell + in-stream tp2_ar default ON; GX_MTP_GRAPH=0 disables for A/B.
static inline bool mtp_graph_on() {
    static const char* e = std::getenv("GX_MTP_GRAPH");
    static const bool on = (e == nullptr) || (std::atoi(e) != 0);
    return on;
}

// Wave 2A (§46.3): lossless EVICT (arXiv:2605.00342 Eq. 7-10) default ON; GX_SPEC_EVICT=0 uses min_p.
static inline bool spec_evict_on() {
    static const char* e = std::getenv("GX_SPEC_EVICT");
    static const bool on = (e == nullptr) || (std::atoi(e) != 0);
    return on;
}

// Wave 2B (§46.4): indexed dvocab mtp.head default ON; GX_MTP_DVHEAD=0 disables for A/B.
static inline bool mtp_dvhead_on() {
    static const char* e = std::getenv("GX_MTP_DVHEAD");
    static const bool on = (e == nullptr) || (std::atoi(e) != 0);
    return on;
}

// Wave 2B (§46.4): zero-latency CPU exact N-gram context drafter default ON; GX_SPEC_SAM=0 disables.
static inline bool spec_sam_on() {
    static const char* e = std::getenv("GX_SPEC_SAM");
    static const bool on = (e == nullptr) || (std::atoi(e) != 0);
    return on;
}

// Cleanup 4G (§46.16): route SAM strong matches and 3-gram extensions through EVICT cost model;
// default ON (=1), GX_SAM_EVICT=0 restores legacy Wave 2B blind SAM for zero-rebuild A/B.
static inline bool spec_sam_evict_on() {
    static const char* e = std::getenv("GX_SAM_EVICT");
    static const bool on = (e == nullptr) || (std::atoi(e) != 0);
    return on;
}

// Wave 2B (§46.4): Caminus-style T=1 cruise cooldown on sustained low-acceptance stretches default ON;
// GX_SPEC_CRUISE=0 disables for A/B.
static inline bool spec_cruise_on() {
    static const char* e = std::getenv("GX_SPEC_CRUISE");
    static const bool on = (e == nullptr) || (std::atoi(e) != 0);
    return on;
}

// Wave 6C.1 (§48.3a): TreeWY cal_K cap (prof_K = K) + jitter-immune 5-sample median EVICT
// calibration (default ON = 1, GX_EVICT_MED=0 restores legacy static pre-prefill EVICT for A/B).
static inline bool spec_evict_med_on() {
    static const char* e = std::getenv("GX_EVICT_MED");
    static const bool on = (e == nullptr) || (std::atoi(e) != 0);
    return on;
}

static inline double evict_med5(const double* buf, int n) {
    double a[5];
    const int k = n < 5 ? n : 5;
    for (int i = 0; i < k; ++i) a[i] = buf[i];
    std::sort(a, a + k);
    return a[k / 2];
}

#if !GX_ACTIVE_IS_GLIMMER15
static inline void mtp_launch_head(const Dev& d, hipStream_t s) {
    if (mtp_dvhead_on() && d.dv_n > 0 && d.dv_gid != nullptr && (tp2::kEmbd % 256) == 0) {
        const uint8_t* W = (const uint8_t*)d.P.head_rows;
        const int nw = (d.dv_n + 3) / 4;
        const int blocks = (nw + 3) / 4;
        switch (d.P.head_type) {
            case gx::kT_Q5_K:
                k_mtp_head_dvocab<gx::kT_Q5_K, 4><<<blocks, 128, 0, s>>>(
                    W, d.mixed, d.logits, d.dv_gid, d.dv_n, d.rowbase, tp2::kEmbd);
                return;
            case gx::kT_Q6_K:
                k_mtp_head_dvocab<gx::kT_Q6_K, 4><<<blocks, 128, 0, s>>>(
                    W, d.mixed, d.logits, d.dv_gid, d.dv_n, d.rowbase, tp2::kEmbd);
                return;
            case gx::kT_Q4_K:
                k_mtp_head_dvocab<gx::kT_Q4_K, 4><<<blocks, 128, 0, s>>>(
                    W, d.mixed, d.logits, d.dv_gid, d.dv_n, d.rowbase, tp2::kEmbd);
                return;
            case gx::kT_Q3_K:
                k_mtp_head_dvocab<gx::kT_Q3_K, 4><<<blocks, 128, 0, s>>>(
                    W, d.mixed, d.logits, d.dv_gid, d.dv_n, d.rowbase, tp2::kEmbd);
                return;
            case gx::kT_IQ4_XS:
                k_mtp_head_dvocab<gx::kT_IQ4_XS, 4><<<blocks, 128, 0, s>>>(
                    W, d.mixed, d.logits, d.dv_gid, d.dv_n, d.rowbase, tp2::kEmbd);
                return;
            default:
                break;
        }
    }
    tq(d.P.head_type, d.P.head_rows, d.mixed, d.logits, tp2::kHeadRowsLoc, tp2::kEmbd, s, "mtp.head");
}

static inline bool mtp_launch_head_fused_scan(const Mtp& M, int r, hipStream_t s) {
    const Dev& d = M.c[r];
    if (!d3_mtp::mtp_fuse_scan_on() || !mtp_dvhead_on()) return false;
    if (!M.hblk[r] || d.dv_n <= 0 || !d.dv_gid || !d.dv_idx || (tp2::kEmbd % 256) != 0) return false;
    const uint8_t* W = (const uint8_t*)d.P.head_rows;
    const int nw = (d.dv_n + 3) / 4;
    const int blocks = (nw + 3) / 4;
    if (blocks <= 0 || blocks > M.hblk_n[r]) return false;
    switch (d.P.head_type) {
        case gx::kT_Q5_K:
            d3_mtp::k_mtp_head_dvocab_scan<gx::kT_Q5_K, 4><<<blocks, 128, 0, s>>>(
                W, d.mixed, d.logits, d.dv_gid, d.dv_idx, d.dv_n, d.rowbase, tp2::kEmbd, M.hblk[r], M.d_dice[r]);
            break;
        case gx::kT_Q6_K:
            d3_mtp::k_mtp_head_dvocab_scan<gx::kT_Q6_K, 4><<<blocks, 128, 0, s>>>(
                W, d.mixed, d.logits, d.dv_gid, d.dv_idx, d.dv_n, d.rowbase, tp2::kEmbd, M.hblk[r], M.d_dice[r]);
            break;
        case gx::kT_Q4_K:
            d3_mtp::k_mtp_head_dvocab_scan<gx::kT_Q4_K, 4><<<blocks, 128, 0, s>>>(
                W, d.mixed, d.logits, d.dv_gid, d.dv_idx, d.dv_n, d.rowbase, tp2::kEmbd, M.hblk[r], M.d_dice[r]);
            break;
        case gx::kT_Q3_K:
            d3_mtp::k_mtp_head_dvocab_scan<gx::kT_Q3_K, 4><<<blocks, 128, 0, s>>>(
                W, d.mixed, d.logits, d.dv_gid, d.dv_idx, d.dv_n, d.rowbase, tp2::kEmbd, M.hblk[r], M.d_dice[r]);
            break;
        case gx::kT_IQ4_XS:
            d3_mtp::k_mtp_head_dvocab_scan<gx::kT_IQ4_XS, 4><<<blocks, 128, 0, s>>>(
                W, d.mixed, d.logits, d.dv_gid, d.dv_idx, d.dv_n, d.rowbase, tp2::kEmbd, M.hblk[r], M.d_dice[r]);
            break;
        default:
            return false;
    }
    d3_mtp::k_mtp_head_reduce<<<1, 256, 0, s>>>(M.hblk[r], blocks, d.hscan, M.d_dice[r]);
    return true;
}
#endif  // !GX_ACTIVE_IS_GLIMMER15

static inline void mtp_die(const char* what) {
    std::fprintf(stderr, "mtp: %s failed\n", what);
    std::fflush(stderr);
    std::exit(2);
}

static inline void mtp_scratch(Dev& d) {
    struct Ent { void** p; size_t bytes; };
    Ent a[] = {
        {(void**)&d.emb, (size_t)tp2::kEmbd * 4}, {(void**)&d.e2, (size_t)tp2::kEmbd * 4},
        {(void**)&d.h2, (size_t)tp2::kD * 4}, {(void**)&d.R, (size_t)tp2::kD * 4},
        {(void**)&d.xn, (size_t)tp2::kD * 4}, {(void**)&d.lo, (size_t)tp2::kLR * 4},
        {(void**)&d.gate, (size_t)tp2::kD * 4}, {(void**)&d.gated, (size_t)tp2::kD * 4},
        {(void**)&d.mixed, (size_t)tp2::kEmbd * 4}, {(void**)&d.inject, (size_t)tp2::kHc * 4}, {(void**)&d.rs, (size_t)tp2::kHc * 4},
        {(void**)&d.qfull, (size_t)kQRows * 4}, {(void**)&d.qcur, (size_t)kORows * 4},
        {(void**)&d.attn32, (size_t)kORows * 4}, {(void**)&d.bo, (size_t)tp2::kEmbd * 4},
        {(void**)&d.y, (size_t)tp2::kEmbd * 4}, {(void**)&d.sh_h, (size_t)tp2::kFfn * 4}, {(void**)&d.sh_out, (size_t)tp2::kEmbd * 4},
        {(void**)&d.sh_gate, 4}, {(void**)&d.routed, (size_t)tp2::kEmbd * 4},
        {(void**)&d.rlogits, (size_t)tp2::kExperts * 4}, {(void**)&d.logits, (size_t)tp2::kHeadRowsLoc * 4},
        {(void**)&d.kvk, (size_t)kNKV * kHD * 4}, {(void**)&d.kvv, (size_t)kNKV * kHD * 4},
        {(void**)&d.hbuf, (size_t)tp2::kTopK * tp2::kFfn * 4}, {(void**)&d.hscan, 32 * 4},
        {(void**)&d.router_ids, (size_t)tp2::kTopK * 4}, {(void**)&d.local_e, (size_t)tp2::kTopK * 4},
        {(void**)&d.router_w, (size_t)tp2::kTopK * 4}, {(void**)&d.lw, (size_t)tp2::kTopK * 4}, {(void**)&d.n_local, 4},
        {(void**)&d.kc, (size_t)kNKV * kMaxCells * kHD * 2},
        {(void**)&d.vc, (size_t)kNKV * kMaxCells * kHD * 2},
        {(void**)&d.lay_d, sizeof(tp2::LayerAddr) * 4},
    };
    for (auto& e : a) {
        if (*e.p) continue;
        if (hipMalloc(e.p, e.bytes) != hipSuccess) mtp_die("hipMalloc(scratch)");
        if (hipMemset(*e.p, 0, e.bytes) != hipSuccess) mtp_die("hipMemset(scratch)");
        d.vram += e.bytes;
    }
    if (!d.hfold && hipHostMalloc((void**)&d.hfold, 32 * sizeof(float), 0) == hipSuccess) {
        for (int i = 0; i < 8; ++i) d.hfold[i] = 0.f;
    }
}

// Bind the kernel-visible Args.  `main_block_out` is the main model's outgoing buffer on this card,
// so ar2() reduces the MTP MoE across the wire exactly like a main-model layer.
static inline void mtp_bind(Dev& d, int rank, float* main_block_out) {
    for (int site = 0; site < 4; ++site) {
        d.lay_h[site] = tp2::LayerAddr{};
        d.lay_h[site].exps = d.exps;   // every site: the MoE kernels read lay[0].exps
        for (int half = 0; half < 2; ++half) {
            if (site < 3) {
                d.lay_h[site].hc_norm[half] = d.hc_norm[site];
                d.lay_h[site].hc_down[half] = d.hc_down[site];
                d.lay_h[site].hc_up[half] = d.hc_up[site];
                d.lay_h[site].hc_inj[half] = d.hc_inj[site];
            }
        }
    }
    d.lay_h[3].sh_inp = d.sh_gate_bf16;
    if (hipMemcpy(d.lay_d, d.lay_h, sizeof(tp2::LayerAddr) * 4, hipMemcpyHostToDevice) != hipSuccess)
        mtp_die("lay_d upload");
    tp2::Args& P = d.P;
    P.lay = d.lay_d;
    P.rank = rank;
    P.hc_site = 0;
    P.R = d.R;
    P.xn = d.xn;
    P.lo = d.lo;
    P.gate = d.gate;
    P.gated = d.gated;
    P.mixed = d.mixed;
    P.inject = d.inject;
    P.rs = d.rs;
    P.block_out = main_block_out;
    P.routed = d.routed;
    P.hbuf = d.hbuf;
    P.sh_h = d.sh_h;
    P.sh_out = d.sh_out;
    P.sh_gate = d.sh_gate;
    P.router_logits = d.rlogits;
    P.lw = d.lw;
    P.router_ids = d.router_ids;
    P.local_e = d.local_e;
    P.router_w = d.router_w;
    P.n_local = d.n_local;
    P.hc_quant = -1;   // we launch rms/down/up/tail explicitly; keeps the engine's fused paths off
    P.i8soa = 1;
    P.ar_bf16 = 0;
    P.ar_prof = nullptr;
}

// Wave D3B (§47.5): opt-in lossless trimmed draft vocab filter (raw little-endian uint32_t[]
// matching Strata-rdna3 draft_vocab_*.bin format). Intersects with M.pack.dvocab in-place.
static inline bool mtp_filter_dvocab(const Pack& pk, int r, Dev& d, const char* path,
                                     std::string* err) {
    FILE* f = std::fopen(path, "rb");
    if (!f) { if (err) *err = std::string("mtp: cannot open draft-vocab ") + path; return false; }
    std::fseek(f, 0, SEEK_END);
    const long sz = std::ftell(f);
    std::fseek(f, 0, SEEK_SET);
    if (sz <= 0 || (sz & 3) != 0) {
        std::fclose(f);
        if (err) *err = "mtp: draft-vocab file size must be a positive multiple of 4 bytes";
        return false;
    }
    std::vector<uint32_t> keep((size_t)(sz / 4));
    if (std::fread(keep.data(), 4, keep.size(), f) != keep.size()) {
        std::fclose(f);
        if (err) *err = "mtp: short read on draft-vocab";
        return false;
    }
    std::fclose(f);
    std::sort(keep.begin(), keep.end());
    keep.erase(std::unique(keep.begin(), keep.end()), keep.end());
    const int lo = r * tp2::kHeadRowsLoc;
    const int hi = lo + tp2::kHeadRowsLoc;
    std::vector<int32_t> fgid, fidx;
    fgid.reserve((size_t)d.dv_n);
    fidx.reserve((size_t)d.dv_n);
    for (int i = 0; i < kDvocabCount; ++i) {
        const int32_t g = pk.dvocab[i];
        if (g >= lo && g < hi && std::binary_search(keep.begin(), keep.end(), (uint32_t)g)) {
            fgid.push_back(g);
            fidx.push_back(i);
        }
    }
    if (fgid.empty() || (int)fgid.size() > d.dv_n) {
        if (err) *err = "mtp: draft-vocab intersection empty or exceeds card dvocab";
        return false;
    }
    if (hipMemcpy(d.dv_gid, fgid.data(), fgid.size() * sizeof(int32_t), hipMemcpyHostToDevice) != hipSuccess ||
        hipMemcpy(d.dv_idx, fidx.data(), fidx.size() * sizeof(int32_t), hipMemcpyHostToDevice) != hipSuccess) {
        if (err) *err = "mtp: draft-vocab H2D failed";
        return false;
    }
    const int old_n = d.dv_n;
    d.dv_n = (int)fgid.size();
    std::printf("  mtp: draft-vocab trimmed (%s) card %d: %d -> %d rows\n", path, r, old_n, d.dv_n);
    return true;
}

static inline bool mtp_is_gguf_path(const char* path) {
    if (!path || !path[0]) return false;
    const size_t n = std::strlen(path);
    if (n >= 5 && std::strcmp(path + n - 5, ".gguf") == 0) return true;
    FILE* f = std::fopen(path, "rb");
    if (!f) return false;
    uint32_t magic = 0;
    const size_t nr = std::fread(&magic, 1, 4, f);
    std::fclose(f);
    return (nr == 4 && magic == 0x46554747u);  // "GGUF"
}

static inline bool mtp_init(Engine& E, Mtp& M, const char* dir, std::string* err) {
    std::string e2;
    // v0.6.0-rc2 (F5): Native blk.40 .gguf MTP dispatch for NemoChonk-Nano-95B
    if (mtp_is_gguf_path(dir)) {
#if !GX_ACTIVE_IS_GLIMMER15 && !GX_ACTIVE_IS_HY41
        if constexpr (gx::ActiveSpec::kFamily == gx::ModelFamily::kNemoChonk95B) {
            if (!M.nc_mtp_shard.open(dir, e2)) {
                if (err) *err = "mtp gguf open: " + e2;
                return false;
            }
            gx::tp2::ShardSet ss{};
            ss.s[0] = &M.nc_mtp_shard;
            ss.n = 1;
            const int target_vocab = (int)engine_vocab_size(E);
            M.hR.resize(tp2::kD);
            M.hEmb.resize(tp2::kEmbd);
            int max_end_row = target_vocab;
            for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
                if (hipSetDevice(E.c[r].dev) != hipSuccess) { if (err) *err = "mtp: hipSetDevice"; return false; }
                size_t f0 = 0, t0 = 0;
                if (hipMemGetInfo(&f0, &t0) != hipSuccess) f0 = t0 = 0;
                gx::tp2::LayerBlob blob{};
                if (!mtp::load_mtp_gguf_nemochonk(ss, r, target_vocab, blob, e2)) {
                    if (err) *err = e2;
                    return false;
                }
                auto up_raw = [&](const std::vector<uint8_t>& v) -> void* {
                    if (v.empty()) return nullptr;
                    void* p = nullptr;
                    if (hipMalloc(&p, v.size()) != hipSuccess) return nullptr;
                    if (hipMemcpy(p, v.data(), v.size(), hipMemcpyHostToDevice) != hipSuccess) { (void)hipFree(p); return nullptr; }
                    M.nc_mtp_allocs[r].push_back(p);
                    return p;
                };
                auto up_f32_raw = [&](const std::vector<uint8_t>& v) -> const float* {
                    return (const float*)up_raw(v);
                };

                auto& NC = gx::nemochonk::nc_ctx(r);
                auto& LM = NC.h_layers[gx::nemochonk::kMtpBlockIndex];
                std::memset(&LM, 0, sizeof(LM));
                LM.is_mtp      = 1;
                LM.is_mqa      = 1;
                LM.ffn_kind    = 2;
                LM.rec_slot    = -1;
                LM.gkv_slot    = -1;
                LM.moe_slot    = -1;
                LM.mtp_eh_proj = up_raw(blob.nc_mtp_eh_proj);
                LM.t_mtp_eh    = blob.t_nc_mtp_eh;
                LM.mtp_enorm   = up_f32_raw(blob.nc_mtp_enorm);
                LM.mtp_hnorm   = up_f32_raw(blob.nc_mtp_hnorm);
                LM.mtp_sh_norm = up_f32_raw(blob.nc_mtp_sh_norm);
                LM.attn_norm   = up_f32_raw(blob.nc_attn_norm);
                LM.ffn_norm    = up_f32_raw(blob.nc_ffn_norm);
                LM.pre_exp_norm= up_f32_raw(blob.nc_pre_exp_norm);
                LM.mqa_q       = up_raw(blob.qg);             LM.t_mqa_q   = blob.t_qg;
                LM.mqa_k       = up_raw(blob.k);              LM.t_mqa_k   = blob.t_k;
                LM.mqa_v       = up_raw(blob.v);              LM.t_mqa_v   = blob.t_v;
                LM.mqa_out     = up_raw(blob.aout);           LM.t_mqa_out = blob.t_aout;
                LM.idx_qn_w    = up_f32_raw(blob.idx_qn);     LM.idx_qn_b  = up_f32_raw(blob.nc_idx_qb);
                LM.idx_kn_w    = up_f32_raw(blob.idx_kn);     LM.idx_kn_b  = up_f32_raw(blob.nc_idx_kb);
                LM.idx_qb      = up_raw(blob.idxq);           LM.t_idx_qb  = blob.t_idxq;
                LM.idx_k       = up_raw(blob.idxk);           LM.t_idx_k   = blob.t_idxk;
                LM.idx_proj    = (const uint16_t*)up_raw(blob.nc_idx_proj);
                LM.router_w    = (const uint16_t*)up_raw(blob.router);
                LM.exp_probs_b = up_f32_raw(blob.nc_exp_probs_b);
                LM.latent_down = up_raw(blob.nc_latent_down); LM.t_lat_dn  = blob.t_nc_lat_dn;
                LM.latent_up   = up_raw(blob.nc_latent_up);   LM.t_lat_up  = blob.t_nc_lat_up;
                LM.routed_norm = up_f32_raw(blob.nc_routed_norm);
                LM.sh_up       = up_raw(blob.sh_up);          LM.t_sh_up   = blob.t_shu;
                LM.sh_down     = up_raw(blob.sh_down);        LM.t_sh_down = blob.t_shd;
                if (blob.ex_native && blob.ex_ub > 0 && blob.ex_db > 0) {
                    const gx::tp2::Ref rue = gx::tp2::ref(ss, "blk.40.ffn_up_exps.weight", &e2);
                    const gx::tp2::Ref rde = gx::tp2::ref(ss, "blk.40.ffn_down_exps.weight", &e2);
                    if (!rue.ok() || !rde.ok()) {
                        if (err) *err = "mtp: blk.40 routed expert tensors missing: " + e2;
                        return false;
                    }
                    constexpr int kTP = gx::ActiveSpec::kTP;
                    constexpr int kLocE = gx::nemochonk::SpecTP2::kNExperts / kTP;
                    const size_t stride = (size_t)(blob.ex_ub + blob.ex_db);
                    std::vector<uint8_t> ex_pack((size_t)kLocE * stride);
                    for (int li = 0; li < kLocE; ++li) {
                        const int e = (kTP > 1) ? (li * kTP + r) : li;
                        uint8_t* dst = ex_pack.data() + (size_t)li * stride;
                        std::memcpy(dst, rue.p + (size_t)e * (size_t)blob.ex_ub, (size_t)blob.ex_ub);
                        std::memcpy(dst + (size_t)blob.ex_ub, rde.p + (size_t)e * (size_t)blob.ex_db, (size_t)blob.ex_db);
                    }
                    LM.ex_vram = (const uint8_t*)up_raw(ex_pack);
                    if (!LM.ex_vram) {
                        if (err) *err = "mtp: blk.40 routed expert VRAM upload failed";
                        return false;
                    }
                    LM.ex_loc  = nullptr;  // identity slot == local expert index [0..kLocE-1]
                    LM.ex_ut   = blob.ex_ut;
                    LM.ex_dt   = blob.ex_dt;
                    LM.ex_ub   = blob.ex_ub;
                    LM.ex_db   = blob.ex_db;
                    LM.ex_rbu  = blob.ex_rbu;
                    LM.ex_rbd  = blob.ex_rbd;
                    LM.ex_nres = kLocE;
                }
                if (!gx::nemochonk::nc_init_mtp_blk40_kv(r, E.c[r].P.kv_max, E.st[r])) {
                    if (err) *err = "mtp: nc_init_mtp_blk40_kv failed";
                    return false;
                }
                gx::nemochonk::nc_sync_layers_dev(r, E.st[r]);
                auto dalloc_f = [&](float*& ptr, size_t cnt) -> bool {
                    if (hipMalloc((void**)&ptr, cnt * sizeof(float)) != hipSuccess) return false;
                    M.nc_mtp_allocs[r].push_back(ptr);
                    return true;
                };
                const int rows_loc = (NC.h_dev.head_row_cnt > 0)
                                         ? NC.h_dev.head_row_cnt
                                         : engine_head_rows_loc(E, r);
                const int row_off  = (NC.h_dev.head_row_cnt > 0)
                                         ? NC.h_dev.head_row_off
                                         : engine_head_row_off(E, r);
                M.nc_head_rows[r] = rows_loc;
                M.nc_head_off[r]  = row_off;
                if (row_off + rows_loc > max_end_row) max_end_row = row_off + rows_loc;
                const size_t scan_floats = (size_t)std::max(32, 2 * (int)tp2::kMaxT);
                if (!dalloc_f(M.d_nc_emb[r], (size_t)tp2::kEmbd) ||
                    !dalloc_f(M.d_nc_hid[r], (size_t)tp2::kEmbd) ||
                    !dalloc_f(M.d_nc_out[r], (size_t)tp2::kEmbd) ||
                    !dalloc_f(M.d_nc_logits[r], (size_t)std::max((int)tp2::kHeadRowsLoc, rows_loc)) ||
                    !dalloc_f(M.c[r].hscan, scan_floats)) {
                    if (err) *err = "mtp: blk.40 scratch alloc failed";
                    return false;
                }
                if (!M.c[r].hfold) {
                    if (hipHostMalloc((void**)&M.c[r].hfold, scan_floats * sizeof(float),
                                      hipHostMallocPortable | hipHostMallocMapped) != hipSuccess) {
                        if (err) *err = "mtp: blk.40 hfold alloc failed";
                        return false;
                    }
                    std::memset(M.c[r].hfold, 0, scan_floats * sizeof(float));
                }
                size_t f1 = 0, t1 = 0;
                if (hipMemGetInfo(&f1, &t1) == hipSuccess && f0 > f1) M.c[r].vram = f0 - f1;
            }
            if (!M.h_emb_pin &&
                hipHostMalloc((void**)&M.h_emb_pin, (size_t)kPinSlots * (size_t)tp2::kEmbd * sizeof(float), hipHostMallocPortable) != hipSuccess)
                mtp_die("h_emb_pin alloc");
            if (!M.h_R_pin &&
                hipHostMalloc((void**)&M.h_R_pin, (size_t)kPinSlots * (size_t)tp2::kD * sizeof(float), hipHostMallocPortable) != hipSuccess)
                mtp_die("h_R_pin alloc");
            const size_t nc_pin_floats = std::max<size_t>((size_t)tp2::kNVocab, (size_t)max_end_row);
            if (!M.h_nc_logits_pin &&
                hipHostMalloc((void**)&M.h_nc_logits_pin, nc_pin_floats * sizeof(float),
                              hipHostMallocPortable | hipHostMallocMapped) != hipSuccess)
                mtp_die("h_nc_logits_pin alloc");
            M.nc_rt_vocab = target_vocab;
            M.is_nc_gguf = true;
            M.nc_chain_ready = false;
            M.nc_hid_primed = false;
            M.ready = true;
            std::printf("mtp: loaded NemoChonk blk.40 native GGUF (%s), %.1f MB/card, vocab %d (loc=%d/%d off=%d/%d)\n",
                        dir, (double)(M.c[0].vram >> 20), target_vocab,
                        M.nc_head_rows[0], M.nc_head_rows[1], M.nc_head_off[0], M.nc_head_off[1]);
            std::fflush(stdout);
            return true;
        }
#endif
        if (err) *err = "mtp: .gguf MTP loader is only supported for NemoChonk-Nano-95B";
        return false;
    }

    if (!load(dir, M.pack, &e2)) { if (err) *err = e2; return false; }
    M.hR.resize(tp2::kD);
    M.hEmb.resize(tp2::kEmbd);
    M.fold.resize(4);
    M.foldi.resize(2);
    for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
        Dev& d = M.c[r];
        if (hipSetDevice(E.c[r].dev) != hipSuccess) { if (err) *err = "mtp: hipSetDevice"; return false; }
        size_t f0 = 0, t0 = 0;
        if (hipMemGetInfo(&f0, &t0) != hipSuccess) f0 = t0 = 0;
        if (!upload_dense(M.pack, d, &e2)) { if (err) *err = e2; return false; }
        if (!upload_experts(M.pack, r, d, &e2)) { if (err) *err = e2; return false; }
        if (!upload_dvocab(M.pack, r, d, &e2)) { if (err) *err = e2; return false; }
        const char* dv_path = g_draft_vocab_path ? g_draft_vocab_path : std::getenv("GX_MTP_DVOCAB");
        if (dv_path && dv_path[0]) {
            if (!mtp_filter_dvocab(M.pack, r, d, dv_path, &e2)) { if (err) *err = e2; return false; }
        }
        mtp_scratch(d);
        size_t f1 = 0, t1 = 0;
        if (hipMemGetInfo(&f1, &t1) == hipSuccess && f0 > f1) d.vram = f0 - f1;   // measured residency
        if (!d.lay_h) d.lay_h = new tp2::LayerAddr[4]();   // host mirror of the 4 Args.lay entries
        mtp_bind(d, r, E.c[r].P.block_out);
        d.P.head_type = E.c[r].P.head_type;
        d.P.head_rows = E.c[r].P.head_rows;
        d.P.cur_pos = E.c[r].P.cur_pos;
        d.P.errflag = E.c[r].P.errflag;
        if (!M.hblk[r]) {
            const int max_b = (tp2::kHeadRowsLoc + 15) / 16;
            if (hipMalloc((void**)&M.hblk[r], (size_t)max_b * 5u * sizeof(float)) != hipSuccess)
                mtp_die("hblk alloc");
            M.hblk_n[r] = max_b;
        }
        if (!M.d_cell[r]) {
            if (hipMalloc((void**)&M.d_cell[r], sizeof(int)) != hipSuccess) mtp_die("d_cell alloc");
            if (hipMemset(M.d_cell[r], 0, sizeof(int)) != hipSuccess) mtp_die("d_cell memset");
        }
        if (!M.d_start[r]) {
            if (hipMalloc((void**)&M.d_start[r], sizeof(int)) != hipSuccess) mtp_die("d_start alloc");
            if (hipMemset(M.d_start[r], 0, sizeof(int)) != hipSuccess) mtp_die("d_start memset");
        }
        if (!M.d_dice[r]) {
            if (hipMalloc((void**)&M.d_dice[r], sizeof(gx_dice::DiceParam)) != hipSuccess)
                mtp_die("d_dice alloc");
            if (hipMemset(M.d_dice[r], 0, sizeof(gx_dice::DiceParam)) != hipSuccess)
                mtp_die("d_dice memset");
        }
    }
    if (!M.h_cell_pin &&
        hipHostMalloc((void**)&M.h_cell_pin, (size_t)kPinSlots * sizeof(int), hipHostMallocPortable) != hipSuccess)
        mtp_die("h_cell_pin alloc");
    if (!M.h_start_pin) {
        if (hipHostMalloc((void**)&M.h_start_pin, sizeof(int), hipHostMallocPortable) != hipSuccess)
            mtp_die("h_start_pin alloc");
        *M.h_start_pin = 0;
    }
    if (!M.h_emb_pin &&
        hipHostMalloc((void**)&M.h_emb_pin, (size_t)kPinSlots * (size_t)tp2::kEmbd * sizeof(float), hipHostMallocPortable) != hipSuccess)
        mtp_die("h_emb_pin alloc");
    if (!M.h_R_pin &&
        hipHostMalloc((void**)&M.h_R_pin, (size_t)kPinSlots * (size_t)tp2::kD * sizeof(float), hipHostMallocPortable) != hipSuccess)
        mtp_die("h_R_pin alloc");
    if (!M.h_dice_pin &&
        hipHostMalloc((void**)&M.h_dice_pin, (size_t)kPinSlots * sizeof(gx_dice::DiceParam), hipHostMallocPortable) != hipSuccess)
        mtp_die("h_dice_pin alloc");
    M.ready = true;
    std::printf("mtp: pack loaded (%s), dense+experts %.1f MB/card, dvocab %d/%d (total %d)\n", dir,
                (double)(M.c[0].vram >> 20), M.c[0].dv_n, M.c[1].dv_n, M.c[0].dv_n + M.c[1].dv_n);
    std::fflush(stdout);
    return true;
}

// §47.1 Wave D0: update ring-buffer lower bound on both cards (pinned H2D, 0 syncs).
static inline void mtp_set_start(Engine& E, Mtp& M, int start_cell) {
    if (start_cell < 0) start_cell = 0;
#if !GX_ACTIVE_IS_GLIMMER15 && !GX_ACTIVE_IS_HY41
    if constexpr (gx::ActiveSpec::kFamily == gx::ModelFamily::kNemoChonk95B) {
        if (M.is_nc_gguf) {
            M.nc_chain_ready = false;
            M.nc_hid_primed = false;
            if (start_cell == 0) {
                for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
                    gx::nemochonk::nc_reset_mtp_blk40_kv(r, E.st[r]);
                }
            }
            return;
        }
    }
#endif
    if (!M.h_start_pin) return;
    *M.h_start_pin = start_cell;
    for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
        if (!M.d_start[r]) continue;
        if (hipSetDevice(E.c[r].dev) != hipSuccess) mtp_die("hipSetDevice");
        if (hipMemcpyAsync(M.d_start[r], M.h_start_pin, sizeof(int),
                           hipMemcpyHostToDevice, E.st[r]) != hipSuccess)
            mtp_die("d_start H2D");
    }
}

static inline int mtp_prime_win() {
    static const int w = [] {
        const char* e = std::getenv("GX_MTP_PRIME_WIN");
        int v = e ? std::atoi(e) : 2048;
        if (v < 1) v = 1;
        if (v > kMaxCells) v = kMaxCells;
        return v;
    }();
    return w;
}

// Enqueue one card's MTP cell (front or full) using device d_cell and in-stream tp2_ar.
// 100% single-stream per card -> cleanly HIP-graph capturable with zero host syncs.
static inline void mtp_enqueue_card(Engine& E, Mtp& M, int r, bool full) {
    if (M.is_nc_gguf) return;
#if GX_ACTIVE_IS_GLIMMER15 || GX_ACTIVE_IS_HY41
    (void)E; (void)M; (void)r; (void)full;
    return; // Glimmer-1.5 / Hy4.1-Flash do not use Qwen4 MTP!
#else
    Dev& d = M.c[r];
    hipStream_t s = E.st[r];
    // e2 = fc_embedding * rmsnorm(emb)
    k_mtp_rms_w<<<1, 256, 0, s>>>(d.emb, (const float*)d.n_emb, d.xn, tp2::kEmbd);
    MTP_TQ(d.fc_emb, d.xn, d.e2, tp2::kEmbd, tp2::kEmbd, s, "mtp.fc_embedding");
    // h2 = fc_hidden per 2560-wide stream slice of the joint rmsnorm over all 10240
    k_mtp_rms_w<<<1, 256, 0, s>>>(d.R, (const float*)d.n_hid, d.xn, tp2::kD);
    for (int c = 0; c < tp2::kHc; ++c)
        MTP_TQ(d.fc_hid, d.xn + c * tp2::kEmbd, d.h2 + c * tp2::kEmbd, tp2::kEmbd, tp2::kEmbd, s,
               "mtp.fc_hidden");
    k_mtp_add_bcast<<<20, 256, 0, s>>>(d.R, d.h2, d.e2);
    // attention-site hyper-connection read -> mixed + inject
    tp2::k_hc_rms<<<tp2::kHc, 256, 0, s>>>(d.R, (const float*)d.hc_norm[0], d.xn, d.rs);
    tp2::k_hc_down<<<tp2::kLR, 256, 0, s>>>(d.P, d.hc_down[0]);
    tp2::k_hc_up<<<tp2::kD / 24 + 1, 256, 0, s>>>(d.P, d.hc_up[0]);
    d.P.lay = d.lay_d + 0;
    tp2::k_hc_tail<<<tp2::kEmbd / 128 + tp2::kHc, 128, 0, s>>>(d.P);
    // own KV cache append at *d_cell
    MTP_TQ(d.k_proj, d.mixed, d.kvk, kNKV * kHD, tp2::kEmbd, s, "mtp.k_proj");
    MTP_TQ(d.v_proj, d.mixed, d.kvv, kNKV * kHD, tp2::kEmbd, s, "mtp.v_proj");
    k_mtp_k_rope_d<<<kNKV, 256, 0, s>>>(d.kvk, (const float*)d.k_norm, d.kc, M.d_cell[r], g_pos_off);
    k_mtp_v_append_d<<<kNKV, 256, 0, s>>>(d.kvv, d.vc, M.d_cell[r]);
    if (!full) return;

    // ---- full layer at *d_cell
    MTP_TQ(d.q_proj, d.mixed, d.qfull, kQRows, tp2::kEmbd, s, "mtp.q_proj");
    k_mtp_q_rope_d<<<kNH, 256, 0, s>>>(d.qfull, (const float*)d.q_norm, d.qcur, M.d_cell[r], g_pos_off);
    k_mtp_attn_d<<<kNH, 256, 0, s>>>(d.qfull, d.qcur, d.kc, d.vc, d.attn32, M.d_cell[r], M.d_start[r]);
    MTP_TQ(d.o_proj, d.attn32, d.bo, tp2::kEmbd, kORows, s, "mtp.o_proj");
    {
        float* saved = d.P.block_out;
        d.P.block_out = d.bo;
        tp2::k_hc_write<<<(tp2::kD + 255) / 256, 256, 0, s>>>(d.P);
        d.P.block_out = saved;
    }
    // mlp-site hyper-connection read on the updated R
    tp2::k_hc_rms<<<tp2::kHc, 256, 0, s>>>(d.R, (const float*)d.hc_norm[1], d.xn, d.rs);
    tp2::k_hc_down<<<tp2::kLR, 256, 0, s>>>(d.P, d.hc_down[1]);
    tp2::k_hc_up<<<tp2::kD / 24 + 1, 256, 0, s>>>(d.P, d.hc_up[1]);
    d.P.lay = d.lay_d + 1;
    tp2::k_hc_tail<<<tp2::kEmbd / 128 + tp2::kHc, 128, 0, s>>>(d.P);
    // router -> top-10 (parity filtered)
    gxi::gemv_i8soa(d.router.q, d.router.dm16, 1, d.mixed, d.rlogits, tp2::kExperts, tp2::kEmbd, 0, s);
    tp2::k_router_top10<<<1, 256, 0, s>>>(d.P);
    // 512 S2 experts (card-local half) + shared expert
    k_mtp_moe_gu<<<dim3((tp2::kFfn / 4 + 7) / 8, tp2::kTopK), 256, 0, s>>>(d.P);
    k_mtp_moe_down<<<64, 256, 0, s>>>(d.P);
    if (!tq8_swiglu(d.sh_gate_proj, d.sh_up, d.mixed, d.sh_h, tp2::kFfn, tp2::kEmbd, s))
        mtp_die("mtp.shared_expert");
    d.P.lay = d.lay_d + 3;
    tp2::k_sh_gate<<<1, 256, 0, s>>>(d.P);
    if (!tq8_comb(d.sh_down, d.sh_h, d.P.block_out, d.routed, d.sh_gate, tp2::kEmbd, tp2::kFfn, s))
        mtp_die("mtp.shared_expert.down");
    // In-stream P2P reduction over E.c[r].P.block_out (replaces cross-stream ar2 -> graph-capturable!)
    tp2::tp2_ar(E.c[r].P, E.c[r].P.block_out, E.c[r].P.block_out, tp2::kEmbd, 0, 0, s);
    // MLP write-back, mixer, draft head, draft-vocab scan
    tp2::k_hc_write<<<(tp2::kD + 255) / 256, 256, 0, s>>>(d.P);
    tp2::k_hc_rms<<<tp2::kHc, 256, 0, s>>>(d.R, (const float*)d.hc_norm[2], d.xn, d.rs);
    tp2::k_hc_down<<<tp2::kLR, 256, 0, s>>>(d.P, d.hc_down[2]);
    tp2::k_hc_up<<<tp2::kD / 24 + 1, 256, 0, s>>>(d.P, d.hc_up[2]);
    d.P.lay = d.lay_d + 2;
    tp2::k_hc_tail<<<tp2::kEmbd / 128 + tp2::kHc, 128, 0, s>>>(d.P);
    if (!mtp_launch_head_fused_scan(M, r, s)) {
        mtp_launch_head(d, s);
        k_mtp_head_scan<<<1, 256, 0, s>>>(d.logits, d.dv_gid, d.dv_idx, d.dv_n, d.rowbase, d.hscan);
    }
#endif  // !GX_ACTIVE_IS_GLIMMER15 && !GX_ACTIVE_IS_HY41
}

static inline bool mtp_capture(Engine& E, Mtp& M) {
    if (M.is_nc_gguf) return true;
    if (!mtp_graph_on()) return true;
    if (M.graph_ready && M.graph_pos_off == g_pos_off) return true;
    // Safe teardown with device bind + stream drain (GUARDRAILS §1.12)
    for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
        if (hipSetDevice(E.c[r].dev) != hipSuccess) mtp_die("hipSetDevice");
        if (hipStreamSynchronize(E.st[r]) != hipSuccess) mtp_die("sync before mtp destroy");
        if (M.front_exec[r]) { (void)hipGraphExecDestroy(M.front_exec[r]); M.front_exec[r] = nullptr; }
        if (M.front_graph[r]) { (void)hipGraphDestroy(M.front_graph[r]); M.front_graph[r] = nullptr; }
        if (M.full_exec[r]) { (void)hipGraphExecDestroy(M.full_exec[r]); M.full_exec[r] = nullptr; }
        if (M.full_graph[r]) { (void)hipGraphDestroy(M.full_graph[r]); M.full_graph[r] = nullptr; }
    }
    for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
        if (hipSetDevice(E.c[r].dev) != hipSuccess) mtp_die("hipSetDevice");
        if (hipStreamSynchronize(E.st[r]) != hipSuccess) mtp_die("sync before mtp capture");
        if (hipStreamBeginCapture(E.st[r], hipStreamCaptureModeRelaxed) != hipSuccess) mtp_die("mtp front begin");
        mtp_enqueue_card(E, M, r, false);
        if (hipStreamEndCapture(E.st[r], &M.front_graph[r]) != hipSuccess) mtp_die("mtp front end");
        if (hipGraphInstantiate(&M.front_exec[r], M.front_graph[r], nullptr, nullptr, 0) != hipSuccess)
            mtp_die("mtp front instantiate");

        if (hipStreamBeginCapture(E.st[r], hipStreamCaptureModeRelaxed) != hipSuccess) mtp_die("mtp full begin");
        mtp_enqueue_card(E, M, r, true);
        if (hipStreamEndCapture(E.st[r], &M.full_graph[r]) != hipSuccess) mtp_die("mtp full end");
        if (hipGraphInstantiate(&M.full_exec[r], M.full_graph[r], nullptr, nullptr, 0) != hipSuccess)
            mtp_die("mtp full instantiate");
    }
    M.graph_ready = true;
    M.graph_pos_off = g_pos_off;
    size_t nf = 0, nu = 0;
    (void)hipGraphGetNodes(M.front_graph[0], nullptr, &nf);
    (void)hipGraphGetNodes(M.full_graph[0], nullptr, &nu);
    std::printf("  mtp graphs captured: front %zu nodes, full %zu nodes per card\n", nf, nu);
    return true;
}

static inline bool mtp_copy_R_d2d(Engine& E, Mtp& M, const float* dR0, const float* dR1) {
#if !GX_ACTIVE_IS_GLIMMER15 && !GX_ACTIVE_IS_HY41
    if constexpr (gx::ActiveSpec::kFamily == gx::ModelFamily::kNemoChonk95B) {
        if (M.is_nc_gguf) {
            const float* src[2] = {dR0, dR1};
            for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
                if (hipSetDevice(E.c[r].dev) != hipSuccess) mtp_die("hipSetDevice");
                auto& NC = gx::nemochonk::nc_ctx(r);
                const float* srcR = src[r] ? src[r] : E.c[r].P.R;
                gx::hc4::k_wide_res3_head<gx::nemochonk::kEmbd><<<1, 256, 0, E.st[r]>>>(
                    srcR, NC.h_dev.hc_head_read, NC.h_dev.output_norm, gx::nemochonk::kRmsEps, 1, M.d_nc_hid[r]);
            }
            M.nc_hid_primed = true;
            M.nc_chain_ready = false;
            return true;
        }
    }
#endif
    const float* src[2] = {dR0, dR1};
    for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
        if (hipSetDevice(E.c[r].dev) != hipSuccess) mtp_die("hipSetDevice");
        if (hipMemcpyAsync(M.c[r].R, src[r], (size_t)tp2::kD * sizeof(float),
                           hipMemcpyDeviceToDevice, E.st[r]) != hipSuccess)
            mtp_die("mtp R D2D");
    }
    return true;
}

// One cell's front (+ optional full layer) on both cards. Supports host hR, device dR[0..1], or
// nullptr (reuse M.c[r].R for draft chaining / pre-copied D2D residual).
static inline bool mtp_cell_ex(Engine& E, Mtp& M, const float* hEmb, const float* hR,
                               const float* dR0, const float* dR1, int cell, bool full,
                               int32_t* tok, float* prob) {
    if (cell < 0) return false;
    mtp_trace(full ? "cell full" : "cell front");
    if (mtp_graph_on() && (!M.graph_ready || M.graph_pos_off != g_pos_off)) {
        if (!mtp_capture(E, M)) return false;
    }
    if (M.pin_inflight >= kPinSlots) {
        for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
            if (hipSetDevice(E.c[r].dev) != hipSuccess) mtp_die("hipSetDevice");
            if (hipStreamSynchronize(E.st[r]) != hipSuccess) mtp_die("pin ring drain");
        }
        M.pin_inflight = 0;
    }
    const int slot = (M.pin_slot++) & (kPinSlots - 1);
    ++M.pin_inflight;
    float* emb_pin = M.h_emb_pin + (size_t)slot * (size_t)tp2::kEmbd;
    int* cell_pin = M.h_cell_pin + slot;
    float* R_pin = M.h_R_pin + (size_t)slot * (size_t)tp2::kD;
    gx_dice::DiceParam* dice_pin = M.h_dice_pin + slot;
    std::memcpy(emb_pin, hEmb, (size_t)tp2::kEmbd * sizeof(float));
    *cell_pin = cell;
    const bool dice_active = g_dice_cfg.is_stochastic() && gx_dice::dice_drafter_enabled();
    dice_pin->seed = g_dice_cfg.seed;
    dice_pin->abs_pos = cell + 2;  // cell c predicts abs_pos = c + 2 (matches target verify!)
    dice_pin->temp = dice_active ? g_dice_cfg.temp : 0.0f;
    dice_pin->alpha = gx_dice::dice_alpha_cfg();
    dice_pin->inv_sigma = dice_active ? (1.0f / gx_dice::dice_sigma_cfg(g_dice_cfg.temp)) : 1.0f;
    dice_pin->use_dice = dice_active ? 1 : 0;
    dice_pin->pad = 0;
    if (hR && !dR0) std::memcpy(R_pin, hR, (size_t)tp2::kD * sizeof(float));
    const float* dR[2] = {dR0, dR1};
    const bool use_g = mtp_graph_on() && M.graph_ready;
    int* ep = g_err_pin();
    if (gx::ActiveSpec::kTP > 1 && full && use_g && d2_par_launch_enabled()) {
        struct MtpCtx {
            Engine* E; Mtp* M; int r;
            const float* emb_pin; const int* cell_pin; const gx_dice::DiceParam* dice_pin;
            const float* dR; const float* R_pin; bool has_hR; int* ep_slot;
        };
        auto run_card = [](void* vp) -> hipError_t {
            const MtpCtx* c = static_cast<const MtpCtx*>(vp);
            const int r = c->r;
            Dev& d = c->M->c[r];
            hipStream_t s = c->E->st[r];
            hipError_t e = hipSetDevice(c->E->c[r].dev);
            if (e == hipSuccess) e = hipMemcpyAsync(d.emb, c->emb_pin, tp2::kEmbd * 4, hipMemcpyHostToDevice, s);
            if (e == hipSuccess) e = hipMemcpyAsync(c->M->d_cell[r], c->cell_pin, sizeof(int), hipMemcpyHostToDevice, s);
            if (e == hipSuccess) e = hipMemcpyAsync(c->M->d_dice[r], c->dice_pin, sizeof(gx_dice::DiceParam), hipMemcpyHostToDevice, s);
            if (e == hipSuccess) {
                if (c->dR) e = hipMemcpyAsync(d.R, c->dR, (size_t)tp2::kD * 4, hipMemcpyDeviceToDevice, s);
                else if (c->has_hR) e = hipMemcpyAsync(d.R, c->R_pin, (size_t)tp2::kD * 4, hipMemcpyHostToDevice, s);
            }
            if (e == hipSuccess) e = hipGraphLaunch(c->M->full_exec[r], s);
            if (e == hipSuccess) e = hipMemcpyAsync(d.hfold, d.hscan, 5 * sizeof(float), hipMemcpyDeviceToHost, s);
            if (e == hipSuccess) e = hipMemcpyAsync(c->ep_slot, c->E->c[r].P.errflag, 4, hipMemcpyDeviceToHost, s);
            if (e == hipSuccess) e = hipStreamSynchronize(s);
            return e;
        };
        MtpCtx c0{&E, &M, 0, emb_pin, cell_pin, dice_pin, dR[0], R_pin, hR != nullptr, ep + 0};
        MtpCtx c1{&E, &M, 1, emb_pin, cell_pin, dice_pin, dR[1], R_pin, hR != nullptr, ep + 16};
        if (g_dual_launch().run_parallel(run_card, &c0, run_card, &c1) != hipSuccess)
            mtp_die("mtp parallel launch");
        mtp_trace("enqueued");
        M.pin_inflight = 0;
        if (ep[0] != 0 || (gx::ActiveSpec::kTP > 1 && ep[16] != 0)) {
            std::printf("!! mtp: peer exchange timeout at cell %d: err %d %d\n", cell, ep[0], ep[16]);
            return false;
        }
    } else {
        for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
            Dev& d = M.c[r];
            if (hipSetDevice(E.c[r].dev) != hipSuccess) mtp_die("hipSetDevice");
            hipStream_t s = E.st[r];
            if (hipMemcpyAsync(d.emb, emb_pin, tp2::kEmbd * 4, hipMemcpyHostToDevice, s) != hipSuccess)
                mtp_die("emb H2D");
            if (hipMemcpyAsync(M.d_cell[r], cell_pin, sizeof(int), hipMemcpyHostToDevice, s) != hipSuccess)
                mtp_die("cell H2D");
            if (full && hipMemcpyAsync(M.d_dice[r], dice_pin, sizeof(gx_dice::DiceParam), hipMemcpyHostToDevice, s) != hipSuccess)
                mtp_die("dice H2D");
            if (dR[r]) {
                if (hipMemcpyAsync(d.R, dR[r], (size_t)tp2::kD * 4, hipMemcpyDeviceToDevice, s) != hipSuccess)
                    mtp_die("h D2D");
            } else if (hR) {
                if (hipMemcpyAsync(d.R, R_pin, (size_t)tp2::kD * 4, hipMemcpyHostToDevice, s) != hipSuccess)
                    mtp_die("h H2D");
            }
            if (use_g) {
                if (hipGraphLaunch(full ? M.full_exec[r] : M.front_exec[r], s) != hipSuccess)
                    mtp_die("mtp graph launch");
            } else {
                mtp_enqueue_card(E, M, r, full);
            }
            if (full) {
                if (hipMemcpyAsync(d.hfold, d.hscan, 5 * sizeof(float), hipMemcpyDeviceToHost, s) != hipSuccess)
                    mtp_die("mtp: d2h scan");
            }
        }
        mtp_trace("enqueued");
        if (!full) return true;
        for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
            if (hipSetDevice(E.c[r].dev) != hipSuccess) mtp_die("hipSetDevice");
            if (hipStreamSynchronize(E.st[r]) != hipSuccess) mtp_die("stream sync mtp");
        }
        M.pin_inflight = 0;
        for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
            if (hipSetDevice(E.c[r].dev) != hipSuccess) mtp_die("hipSetDevice");
            if (hipMemcpy(ep + r, E.c[r].P.errflag, 4, hipMemcpyDeviceToHost) != hipSuccess)
                mtp_die("mtp errflag");
        }
        if (ep[0] != 0 || (gx::ActiveSpec::kTP > 1 && ep[1] != 0)) {
            std::printf("!! mtp: peer exchange timeout at cell %d: err %d %d\n", cell, ep[0], ep[1]);
            return false;
        }
    }
    float mx[2] = {0.f, 0.f}, lse[2] = {0.f, 0.f};
    int32_t idx[2] = {-1, -1};
    float mx2[2] = {-INFINITY, -INFINITY};
    int32_t idx2[2] = {-1, -1};
#if GX_ACTIVE_IS_GLIMMER15
    const bool have_top2 = false;
#else
    const bool have_top2 = d3_mtp::mtp_fuse_scan_on() && mtp_dvhead_on() && M.hblk[0] != nullptr;
#endif
    for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
        mx[r] = M.c[r].hfold[0];
        lse[r] = M.c[r].hfold[1];
        idx[r] = (int32_t)M.c[r].hfold[2];
        if (have_top2) {
            mx2[r] = M.c[r].hfold[3];
            idx2[r] = (int32_t)M.c[r].hfold[4];
        }
    }
    int best = -1;
    if (idx[0] >= 0 && (idx[1] < 0 || mx[0] > mx[1] || (mx[0] == mx[1] && idx[0] <= idx[1]))) best = 0;
    else if (idx[1] >= 0) best = 1;
    if (best < 0) return false;
    const float gmax = mx[best];
    const int32_t best_id = idx[best];
    const double inv_sig = (double)dice_pin->inv_sigma;
    double den = 0.0;
    for (int r = 0; r < gx::ActiveSpec::kTP; ++r)
        if (idx[r] >= 0) den += (double)lse[r] * std::exp(((double)mx[r] - (double)gmax) * inv_sig);
    if (tok) *tok = M.pack.dvocab[best_id];
    if (prob) *prob = (float)(1.0 / den);

    // Wave D4A: extract exact global runner-up `(tok2, prob2)` from the 4 rank top-2 slots (0 extra GPU work)
    float g2 = -INFINITY;
    int32_t id2 = -1;
    auto consider2 = [&](float cv, int32_t ci) {
        if (ci < 0 || ci == best_id) return;
        if (cv > g2 || (cv == g2 && (id2 < 0 || ci < id2))) {
            g2 = cv;
            id2 = ci;
        }
    };
    if constexpr (gx::ActiveSpec::kTP > 1) consider2(mx[1 - best], idx[1 - best]);
    if (have_top2) {
        consider2(mx2[0], idx2[0]);
        if constexpr (gx::ActiveSpec::kTP > 1) consider2(mx2[1], idx2[1]);
    }
    if (id2 >= 0 && den > 0.0) {
        M.last_tok2 = M.pack.dvocab[id2];
        M.last_prob2 = (float)(std::exp(((double)g2 - (double)gmax) * inv_sig) / den);
    } else {
        M.last_tok2 = -1;
        M.last_prob2 = 0.0f;
    }
    ++M.n_push;
    return true;
}

static inline bool mtp_cell(Engine& E, Mtp& M, const float* hEmb, const float* hR, int cell,
                            bool full, int32_t* tok, float* prob) {
    return mtp_cell_ex(E, M, hEmb, hR, nullptr, nullptr, cell, full, tok, prob);
}

// Convenience: current MTP residual lives in M.c[r].R (needed for draft chaining and for the
// cell's own K/V).  `mtp_cell(..., hR=nullptr, ...)` reuses it.
static inline bool mtp_ready(const Mtp& M) { return M.ready; }

// Host-side token embedding gather (token_embd stays mmap'd; same dequant as push_token).
static inline bool mtp_emb(Engine& E, int64_t tok, float* out) {
    const int64_t nv = engine_vocab_size(E);
    if (tok < 0 || tok >= nv) return false;
    const size_t rb = gx::row_bytes(E.tok_emb.type, gx::tp2::kEmbd);
    gx::dequant_row(E.tok_emb.type, E.tok_emb.p + (size_t)tok * rb, out, gx::tp2::kEmbd);
    return true;
}

// One draft step: predict the token that follows the pair (residual at `cell`, token `tok`).
// Pass hR = nullptr to chain on the residual the previous step left in the card (draft j -> j+1).
static inline bool mtp_step(Engine& E, Mtp& M, const float* hR, int32_t tok, int cell, int32_t* out,
                            float* prob) {
#if !GX_ACTIVE_IS_GLIMMER15 && !GX_ACTIVE_IS_HY41
    if constexpr (gx::ActiveSpec::kFamily == gx::ModelFamily::kNemoChonk95B) {
        if (!M.is_nc_gguf) return false;
        if (!mtp_emb(E, tok, M.hEmb.data())) return false;
        if (M.pin_inflight >= kPinSlots) {
            for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
                if (hipSetDevice(E.c[r].dev) != hipSuccess) return false;
                if (hipStreamSynchronize(E.st[r]) != hipSuccess) return false;
            }
            M.pin_inflight = 0;
        }
        const int slot = (M.pin_slot++) & (kPinSlots - 1);
        ++M.pin_inflight;
        float* emb_pin = M.h_emb_pin + (size_t)slot * (size_t)tp2::kEmbd;
        float* R_pin   = M.h_R_pin   + (size_t)slot * (size_t)tp2::kD;
        std::memcpy(emb_pin, M.hEmb.data(), (size_t)tp2::kEmbd * sizeof(float));
        for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
            if (hipSetDevice(E.c[r].dev) != hipSuccess) return false;
            if (hipMemcpyAsync(M.d_nc_emb[r], emb_pin, (size_t)tp2::kEmbd * sizeof(float),
                               hipMemcpyHostToDevice, E.st[r]) != hipSuccess) return false;
            if (hR != nullptr) {
                auto& NC = gx::nemochonk::nc_ctx(r);
                const float r0 = NC.h_dev.hc_head_read.w[0];
                const float r1 = NC.h_dev.hc_head_read.w[1];
                const float r2 = NC.h_dev.hc_head_read.w[2];
                float* r_dst = R_pin + (size_t)r * (size_t)tp2::kEmbd;
                for (int d = 0; d < tp2::kEmbd; ++d) {
                    r_dst[d] = r0 * hR[d] + r1 * hR[tp2::kEmbd + d] + r2 * hR[2 * tp2::kEmbd + d];
                }
                if (hipMemcpyAsync(M.d_nc_out[r], r_dst, (size_t)tp2::kEmbd * sizeof(float),
                                   hipMemcpyHostToDevice, E.st[r]) != hipSuccess) return false;
                gx::nemochonk::k_nc_rmsnorm_f32<<<1, 256, 0, E.st[r]>>>(
                    M.d_nc_out[r], NC.h_dev.output_norm, gx::nemochonk::kRmsEps, 1, tp2::kEmbd, M.d_nc_hid[r]);
            } else if (M.nc_chain_ready) {
                if (hipMemcpyAsync(M.d_nc_hid[r], M.d_nc_out[r], (size_t)tp2::kEmbd * sizeof(float),
                                   hipMemcpyDeviceToDevice, E.st[r]) != hipSuccess) return false;
            } else if (M.nc_hid_primed) {
                // M.d_nc_hid[r] already populated by mtp_copy_R_d2d!
            } else {
                auto& NC = gx::nemochonk::nc_ctx(r);
                gx::hc4::k_wide_res3_head<gx::nemochonk::kEmbd><<<1, 256, 0, E.st[r]>>>(
                    E.c[r].P.R, NC.h_dev.hc_head_read, NC.h_dev.output_norm, gx::nemochonk::kRmsEps, 1, M.d_nc_hid[r]);
            }
        }
        bool need_ar0 = false;
        for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
            if (hipSetDevice(E.c[r].dev) != hipSuccess) return false;
            need_ar0 = gx::nemochonk::nc_mtp_blk40_phase(
                r, 0, 1, cell, M.d_nc_emb[r], M.d_nc_hid[r], E.c[r].P.block_out, M.d_nc_out[r], E.st[r], false);
        }
        if (need_ar0) {
            for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
                if (hipSetDevice(E.c[r].dev) != hipSuccess) return false;
                tp2_ar(E.c[r].P, E.c[r].P.block_out, E.c[r].P.block_out, tp2::kEmbd, 0, 0, E.st[r]);
            }
        }
        bool need_ar1 = false;
        for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
            if (hipSetDevice(E.c[r].dev) != hipSuccess) return false;
            need_ar1 = gx::nemochonk::nc_mtp_blk40_phase(
                r, 1, 1, cell, M.d_nc_emb[r], M.d_nc_hid[r], E.c[r].P.block_out, M.d_nc_out[r], E.st[r], false);
        }
        if (need_ar1) {
            for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
                if (hipSetDevice(E.c[r].dev) != hipSuccess) return false;
                tp2_ar(E.c[r].P, E.c[r].P.block_out, E.c[r].P.block_out, tp2::kEmbd, 0, 0, E.st[r]);
            }
        }
        int tot_rows = 0;
        for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
            if (hipSetDevice(E.c[r].dev) != hipSuccess) return false;
            (void)gx::nemochonk::nc_mtp_blk40_phase(
                r, 2, 1, cell, M.d_nc_emb[r], M.d_nc_hid[r], E.c[r].P.block_out, M.d_nc_out[r], E.st[r], false);
            const auto& NC = gx::nemochonk::nc_ctx(r).h_dev;
            const int rows_loc = (NC.head_row_cnt > 0) ? NC.head_row_cnt : engine_head_rows_loc(E, r);
            const int row_off  = (NC.head_row_cnt > 0) ? NC.head_row_off : engine_head_row_off(E, r);
            tot_rows += rows_loc;
            gxi::BlockQ8_1* q8s = reinterpret_cast<gxi::BlockQ8_1*>(
                NC.x_q8_buf ? NC.x_q8_buf : E.c[r].P.x_q8);
            const bool head_ok =
                (E.c[r].P.head_type == gx::kT_BF16)
                    ? gx::nemochonk::launch_nc_bf16_gemm(E.c[r].P.head_rows, M.d_nc_out[r], M.d_nc_logits[r],
                                                         rows_loc, tp2::kEmbd, /*T=*/1, 0, E.st[r])
                    : gx::v04::w1::launch_v04_head_wmma(
                          E.c[r].P.head_type, E.c[r].P.head_rows, M.d_nc_out[r], q8s, M.d_nc_logits[r],
                          rows_loc, tp2::kEmbd, /*T=*/1, E.st[r]);
            if (!head_ok) {
                (void)gx::gemv_quant(E.c[r].P.head_type, E.c[r].P.head_rows, M.d_nc_out[r],
                                     M.d_nc_logits[r], rows_loc, tp2::kEmbd, 0, E.st[r]);
            }
            if (hipMemcpyAsync(M.h_nc_logits_pin + (size_t)row_off, M.d_nc_logits[r],
                               (size_t)rows_loc * sizeof(float), hipMemcpyDeviceToHost, E.st[r]) != hipSuccess)
                return false;
        }
        for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
            if (hipSetDevice(E.c[r].dev) != hipSuccess) return false;
            if (hipStreamSynchronize(E.st[r]) != hipSuccess) return false;
        }
        M.pin_inflight = 0;
        M.nc_hid_primed = false;
        M.nc_chain_ready = true;
        const int nv = std::min((int)engine_vocab_size(E), tot_rows);
        if (nv <= 0) return false;
        const bool dice_active = g_dice_cfg.is_stochastic() && gx_dice::dice_drafter_enabled();
        int best_i = 0;
        float best_v = -INFINITY;
        if (!dice_active) {
            best_v = M.h_nc_logits_pin[0];
            for (int i = 1; i < nv; ++i) {
                if (M.h_nc_logits_pin[i] > best_v) { best_v = M.h_nc_logits_pin[i]; best_i = i; }
            }
            if (prob) {
                double den = 0.0;
                for (int i = 0; i < nv; ++i) den += std::exp((double)M.h_nc_logits_pin[i] - (double)best_v);
                *prob = (float)(1.0 / (den > 0.0 ? den : 1.0));
            }
        } else {
            const float alpha   = gx_dice::dice_alpha_cfg();
            const float temp    = g_dice_cfg.temp;
            const double inv_s  = 1.0 / (double)gx_dice::dice_sigma_cfg(temp);
            const uint64_t seed = g_dice_cfg.seed;
            const int abs_pos   = cell + 2;
            best_v = alpha * M.h_nc_logits_pin[0] + temp * gx_dice::dice_gumbel(seed, abs_pos, 0);
            for (int i = 1; i < nv; ++i) {
                const float sc = alpha * M.h_nc_logits_pin[i] + temp * gx_dice::dice_gumbel(seed, abs_pos, i);
                if (sc > best_v) { best_v = sc; best_i = i; }
            }
            if (prob) {
                double den = 0.0;
                for (int i = 0; i < nv; ++i) {
                    const float sc = alpha * M.h_nc_logits_pin[i] + temp * gx_dice::dice_gumbel(seed, abs_pos, i);
                    den += std::exp(((double)sc - (double)best_v) * inv_s);
                }
                *prob = (float)(1.0 / (den > 0.0 ? den : 1.0));
            }
        }
        if (out) *out = (int32_t)best_i;
        M.last_tok2 = -1;
        M.last_prob2 = 0.0f;
        return true;
    } else if constexpr (gx::ActiveSpec::kFamily == gx::ModelFamily::kDeepSeekV41Flash) {
        // DeepSeek-V4.1 uses DSpark (`dflash`, 3L, B=5, NORM RoPE), not QFN MTP.
        (void)E; (void)M; (void)hR; (void)tok; (void)cell; (void)out; (void)prob;
        return false;
    } else
#endif
    {
    if (!mtp_emb(E, tok, M.hEmb.data())) return false;
    return mtp_cell(E, M, M.hEmb.data(), hR, cell, true, out, prob);
    }
}

// Front-only cell: fill the MTP KV slot for (residual at `cell`, token at cell+1) plus the
// attention-site hyper-connection read, without running the layer.  Used to prime the prompt cells
// and to catch the drafter up after a verify window.
static inline bool mtp_front(Engine& E, Mtp& M, const float* hR, int32_t tok, int cell) {
#if !GX_ACTIVE_IS_GLIMMER15 && !GX_ACTIVE_IS_HY41
    if constexpr (gx::ActiveSpec::kFamily == gx::ModelFamily::kNemoChonk95B) {
        if (M.is_nc_gguf) {
            if (!mtp_emb(E, tok, M.hEmb.data())) return false;
            if (M.pin_inflight >= kPinSlots) {
                for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
                    if (hipSetDevice(E.c[r].dev) != hipSuccess) return false;
                    if (hipStreamSynchronize(E.st[r]) != hipSuccess) return false;
                }
                M.pin_inflight = 0;
            }
            const int slot = (M.pin_slot++) & (kPinSlots - 1);
            ++M.pin_inflight;
            float* emb_pin = M.h_emb_pin + (size_t)slot * (size_t)tp2::kEmbd;
            float* R_pin   = M.h_R_pin   + (size_t)slot * (size_t)tp2::kD;
            std::memcpy(emb_pin, M.hEmb.data(), (size_t)tp2::kEmbd * sizeof(float));
            for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
                if (hipSetDevice(E.c[r].dev) != hipSuccess) return false;
                if (hipMemcpyAsync(M.d_nc_emb[r], emb_pin, (size_t)tp2::kEmbd * sizeof(float),
                                   hipMemcpyHostToDevice, E.st[r]) != hipSuccess) return false;
                auto& NC = gx::nemochonk::nc_ctx(r);
                if (hR != nullptr) {
                    const float r0 = NC.h_dev.hc_head_read.w[0];
                    const float r1 = NC.h_dev.hc_head_read.w[1];
                    const float r2 = NC.h_dev.hc_head_read.w[2];
                    float* r_dst = R_pin + (size_t)r * (size_t)tp2::kEmbd;
                    for (int d = 0; d < tp2::kEmbd; ++d) {
                        r_dst[d] = r0 * hR[d] + r1 * hR[tp2::kEmbd + d] + r2 * hR[2 * tp2::kEmbd + d];
                    }
                    if (hipMemcpyAsync(M.d_nc_out[r], r_dst, (size_t)tp2::kEmbd * sizeof(float),
                                       hipMemcpyHostToDevice, E.st[r]) != hipSuccess) return false;
                    gx::nemochonk::k_nc_rmsnorm_f32<<<1, 256, 0, E.st[r]>>>(
                        M.d_nc_out[r], NC.h_dev.output_norm, gx::nemochonk::kRmsEps, 1, tp2::kEmbd, M.d_nc_hid[r]);
                } else if (M.nc_hid_primed) {
                    // Reuse M.d_nc_hid[r] preserved by prior mtp_copy_R_d2d (e.g. !j0_ran catch-up)
                } else {
                    gx::hc4::k_wide_res3_head<gx::nemochonk::kEmbd><<<1, 256, 0, E.st[r]>>>(
                        E.c[r].P.R, NC.h_dev.hc_head_read, NC.h_dev.output_norm, gx::nemochonk::kRmsEps, 1, M.d_nc_hid[r]);
                }
                (void)gx::nemochonk::nc_mtp_blk40_phase(
                    r, 0, 1, cell, M.d_nc_emb[r], M.d_nc_hid[r], E.c[r].P.block_out, M.d_nc_out[r], E.st[r], /*front_only=*/true);
            }
            M.nc_hid_primed = false;
            M.nc_chain_ready = false;
            return true;
        }
    }
#endif
    if (!mtp_emb(E, tok, M.hEmb.data())) return false;
    return mtp_cell(E, M, M.hEmb.data(), hR, cell, false, nullptr, nullptr);
}

static inline bool mtp_front_d2d(Engine& E, Mtp& M, const float* dR0, const float* dR1,
                                 int32_t tok, int cell) {
#if !GX_ACTIVE_IS_GLIMMER15 && !GX_ACTIVE_IS_HY41
    if constexpr (gx::ActiveSpec::kFamily == gx::ModelFamily::kNemoChonk95B) {
        if (M.is_nc_gguf) {
            if (!mtp_emb(E, tok, M.hEmb.data())) return false;
            if (M.pin_inflight >= kPinSlots) {
                for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
                    if (hipSetDevice(E.c[r].dev) != hipSuccess) return false;
                    if (hipStreamSynchronize(E.st[r]) != hipSuccess) return false;
                }
                M.pin_inflight = 0;
            }
            const int slot = (M.pin_slot++) & (kPinSlots - 1);
            ++M.pin_inflight;
            float* emb_pin = M.h_emb_pin + (size_t)slot * (size_t)tp2::kEmbd;
            std::memcpy(emb_pin, M.hEmb.data(), (size_t)tp2::kEmbd * sizeof(float));
            const float* dR[2] = {dR0, dR1};
            for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
                if (hipSetDevice(E.c[r].dev) != hipSuccess) return false;
                if (hipMemcpyAsync(M.d_nc_emb[r], emb_pin, (size_t)tp2::kEmbd * sizeof(float),
                                   hipMemcpyHostToDevice, E.st[r]) != hipSuccess) return false;
                auto& NC = gx::nemochonk::nc_ctx(r);
                const float* srcR = dR[r] ? dR[r] : E.c[r].P.R;
                gx::hc4::k_wide_res3_head<gx::nemochonk::kEmbd><<<1, 256, 0, E.st[r]>>>(
                    srcR, NC.h_dev.hc_head_read, NC.h_dev.output_norm, gx::nemochonk::kRmsEps, 1, M.d_nc_hid[r]);
                (void)gx::nemochonk::nc_mtp_blk40_phase(
                    r, 0, 1, cell, M.d_nc_emb[r], M.d_nc_hid[r], E.c[r].P.block_out, M.d_nc_out[r], E.st[r], /*front_only=*/true);
            }
            M.nc_hid_primed = false;
            M.nc_chain_ready = false;
            return true;
        }
    }
#endif
    if (!mtp_emb(E, tok, M.hEmb.data())) return false;
    return mtp_cell_ex(E, M, M.hEmb.data(), nullptr, dR0, dR1, cell, false, nullptr, nullptr);
}

// Debug: fold both cards' draft logits on the host and print the top-k of the draft distribution
// (global token ids, probabilities), so a misaligned drafter can be seen instead of guessed at.
static inline bool mtp_probe_topk(Engine& E, Mtp& M, int k, const int32_t* extra, int nextra) {
    if (M.is_nc_gguf) {
        const int nv = (M.nc_rt_vocab > 0) ? M.nc_rt_vocab : (int)engine_vocab_size(E);
        if (!M.h_nc_logits_pin || nv <= 0) return false;
        const float* lg = M.h_nc_logits_pin;
        float gmax = lg[0];
        for (int i = 1; i < nv; ++i) if (lg[i] > gmax) gmax = lg[i];
        double den = 0.0;
        for (int i = 0; i < nv; ++i) den += std::exp((double)lg[i] - (double)gmax);
        std::printf("mtp: probe top-%d (nc-gguf, nv=%d, den %.6g):", k, nv, den);
        std::vector<int> picked;
        picked.reserve((size_t)std::max(0, k));
        for (int j = 0; j < k; ++j) {
            int bi = -1;
            float bv = -INFINITY;
            for (int i = 0; i < nv; ++i) {
                bool seen = false;
                for (int p : picked) if (p == i) { seen = true; break; }
                if (seen) continue;
                if (lg[i] > bv) { bv = lg[i]; bi = i; }
            }
            if (bi < 0) break;
            picked.push_back(bi);
            std::printf(" %d(%.3f)", bi, std::exp((double)bv - (double)gmax) / den);
        }
        for (int e = 0; e < nextra; ++e) {
            const int32_t want = extra[e];
            if (want >= 0 && want < nv)
                std::printf(" %d=%.3f", (int)want, std::exp((double)lg[want] - (double)gmax) / den);
            else
                std::printf(" %d=absent", (int)want);
        }
        std::printf("\n");
        std::fflush(stdout);
        return true;
    }
    const int rows = tp2::kHeadRowsLoc;
    M.fold.resize((size_t)2 * rows);
    for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
        if (hipSetDevice(E.c[r].dev) != hipSuccess) return false;
        if (hipMemcpy(M.fold.data() + (size_t)r * rows, M.c[r].logits, (size_t)rows * sizeof(float),
                      hipMemcpyDeviceToHost) != hipSuccess)
            return false;
    }
    const int32_t* dv = M.pack.dvocab;
    auto logit = [&](int32_t gid) {
        return gid < rows ? M.fold[(size_t)gid] : M.fold[(size_t)rows + (gid - rows)];
    };
    float gmax = -INFINITY;
    for (int i = 0; i < kDvocabCount; ++i) {
        const float v = logit(dv[i]);
        if (v > gmax) gmax = v;
    }
    double den = 0.0;
    for (int i = 0; i < kDvocabCount; ++i) den += std::exp((double)logit(dv[i]) - (double)gmax);
    std::printf("mtp: probe top-%d (den %.6g):", k, den);
    std::vector<char> used((size_t)kDvocabCount, 0);
    for (int j = 0; j < k; ++j) {
        int bi = -1;
        float bv = -INFINITY;
        for (int i = 0; i < kDvocabCount; ++i) {
            if (used[(size_t)i]) continue;
            const float v = logit(dv[i]);
            if (v > bv) { bv = v; bi = i; }
        }
        if (bi < 0) break;
        used[(size_t)bi] = 1;
        std::printf(" %d(%.3f)", (int)dv[bi], std::exp((double)bv - (double)gmax) / den);
    }
    for (int e = 0; e < nextra; ++e) {
        const int32_t want = extra[e];
        int idx = -1;
        for (int i = 0; i < kDvocabCount; ++i)
            if (dv[i] == want) { idx = i; break; }
        if (idx >= 0)
            std::printf(" %d=%.3f", (int)want, std::exp((double)logit(want) - (double)gmax) / den);
        else
            std::printf(" %d=absent", (int)want);
    }
    std::printf("\n");
    std::fflush(stdout);
    return true;
}

// ---- §44.21 Step 1 unit gate ------------------------------------------------
// (a) non-finite scan over all 29 dense tensors and all 512 expert blobs;
// (b) the "The capital of France is" probe: real post-L47 residual + the *given* next token, expect
//     the continuation (draft_prob > 0.3);
// (c) standalone chain hit rate over `ngen` real greedy tokens of the main model.
static inline bool mtp_selftest(Engine& E, Mtp& M, const std::vector<int64_t>& prompt_in, int ngen,
                               int probe_tok, int probe_expect) {
    std::vector<int64_t> prompt = prompt_in;
    if (const char* ps = std::getenv("GX_MTP_PROMPT_IDS")) {   // "760,6511,..." overrides the prompt
        prompt.clear();
        const char* q = ps;
        while (*q) {
            char* end = nullptr;
            const long v = std::strtol(q, &end, 10);
            if (end == q) break;
            prompt.push_back((int64_t)v);
            q = (*end == ',') ? end + 1 : end;
        }
        if (prompt.empty()) prompt = prompt_in;
        std::printf("mtp: prompt override, %d ids\n", (int)prompt.size());
    }
    if (!M.is_nc_gguf) {
        std::string det;
        const int bad = scan_nonfinite(M.pack, &det);
        std::printf("mtp: nonfinite scan -> %d bad %s\n", bad, (det.empty() ? "(none)" : det.c_str()));
        std::fflush(stdout);
        if (bad) return false;
    }

    if (const char* po = std::getenv("GX_MTP_POS_OFF")) g_pos_off = std::atoi(po);
    const int tk = std::getenv("GX_MTP_PROBE_TOPK") ? std::atoi(std::getenv("GX_MTP_PROBE_TOPK")) : 0;
    if (g_pos_off) std::printf("mtp: rope pos offset %+d\n", g_pos_off);

    reset_state(E);
    mtp_set_start(E, M, 0);
    int pos = 0;
    std::vector<std::vector<float>> Rp;   // post-L47 residual per prompt position
    for (size_t i = 0; i < prompt.size(); ++i, ++pos) {
        if (!run_token(E, prompt[i], pos, i == 0, nullptr)) return false;
        Rp.emplace_back((size_t)tp2::kD);
        read_R(E, Rp.back().data());
    }
    // prime the drafter's own KV cache with cells 0..P-2 (cell c pairs R_c with the token at c+1)
    for (int i = 0; i + 1 < pos; ++i)
        if (!mtp_front(E, M, Rp[(size_t)i].data(), (int32_t)prompt[(size_t)i + 1], i)) return false;

    std::vector<float> hR = Rp.back();
    const int main_arg = pick_tok(E);
    std::printf("mtp: prefill %d tok (mtp cells primed 0..%d), main argmax %d\n", pos, pos - 2,
                main_arg);

    int32_t pred = -1;
    float pp = 0.f;
    auto t0 = std::chrono::steady_clock::now();
    if (!mtp_step(E, M, hR.data(), probe_tok, pos - 1, &pred, &pp)) return false;
    const double ms0 = std::chrono::duration<double, std::milli>(
                           std::chrono::steady_clock::now() - t0).count();
    std::printf("mtp: probe cell %d tok %d -> pred %d (p %.4f) %s | %.3f ms/draft\n", pos - 1,
                probe_tok, pred, pp, pred == probe_expect ? "OK" : "(differs)", ms0);
    std::fflush(stdout);
    if (tk > 0) {
        const int64_t nv_st = engine_vocab_size(E);
        const int32_t extra_eos = (nv_st > 248046) ? 248046 : (int32_t)(248046 % nv_st);
        const int32_t extra[3] = {(int32_t)probe_expect, extra_eos, 271};
        if (!mtp_probe_topk(E, M, tk, extra, 3)) return false;
    }

    // greedy chain: v[k] is the token at position P+k, Rk[k] the residual at position P-1+k
    std::vector<std::vector<float>> Rk;
    std::vector<int32_t> v;
    Rk.push_back(hR);
    const int P = pos;
    for (int k = 0; k < ngen; ++k) {
        v.push_back((int32_t)pick_tok(E));
        if (k + 1 < ngen) {
            if (!run_token(E, v.back(), P + k, false, nullptr)) return false;
            Rk.emplace_back((size_t)tp2::kD);
            read_R(E, Rk.back().data());
        }
    }
    if ((int)v.size() < 3) return false;
    int hit1 = 0, hit2 = 0, tot2 = 0;
    double msd = 0.0;
    int nstep = 0;
    for (size_t k = 0; k + 2 < v.size(); ++k) {
        int32_t t0v = -1, t1v = -1;
        float p0 = 0.f, p1 = 0.f;
        auto s0 = std::chrono::steady_clock::now();
        if (!mtp_step(E, M, Rk[k].data(), v[k], (int)(P - 1 + k), &t0v, &p0)) return false;
        msd += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - s0).count();
        ++nstep;
        if (t0v == v[k + 1]) ++hit1;
        // draft 1 chains on the cell's own residual and its own drafted token
        if (!mtp_step(E, M, nullptr, t0v, (int)(P - 1 + k) + 1, &t1v, &p1)) return false;
        ++tot2;
        if (t1v == v[k + 2]) ++hit2;
    }
    const int tot1 = (int)nstep;
    std::printf("mtp: standalone hit d0 %d/%d = %.1f%% | d1 %d/%d = %.1f%% | %.3f ms/draft\n", hit1,
                tot1, 100.0 * hit1 / (tot1 ? tot1 : 1), hit2, tot2,
                100.0 * hit2 / (tot2 ? tot2 : 1), msd / (nstep ? nstep : 1));
    std::fflush(stdout);

    // ---- diagnostics: which input actually drives the draft?  Feed a shuffled residual (the front
    // path is then fed a residual from the wrong position) and a shuffled token; a drafter whose
    // hidden path works must lose most of its hit rate on the first, and one whose embedding path
    // works must lose it on the second.
    if (std::getenv("GX_MTP_DIAG")) {
        const int nR = (int)Rk.size();
        for (int mode = 0; mode < 2; ++mode) {
            int h = 0, n = 0;
            for (size_t k = 0; k + 2 < v.size(); ++k) {
                int32_t tv = -1;
                float pv = 0.f;
                const float* rp = mode == 0 ? Rk[(size_t)((k + nR / 2) % (size_t)nR)].data() : Rk[k].data();
                const int32_t tk2 = mode == 1 ? v[(k + 5) % v.size()] : v[k];
                if (!mtp_step(E, M, rp, tk2, (int)(P - 1 + k), &tv, &pv)) return false;
                if (tv == v[k + 1]) ++h;
                ++n;
            }
            std::printf("mtp: diag %s shuffled -> d0 %d/%d = %.1f%%\n",
                        mode == 0 ? "residual" : "token   ", h, n, 100.0 * h / (n ? n : 1));
            std::fflush(stdout);
        }
    }
    return hit1 > 0;
}


// ============================ §44.21 Phase 4A-4 STEP 2 ==========================
// Greedy speculative decoding on top of the bit-exact T=1..8 verify + rollback engine.
// Window invariant on entry: `pos` = position of `tok` (not yet emitted), `hR` = the main
// model's post-L47 residual at pos-1 (the drafter's cell input), MTP cells < pos-1 primed.
struct SpecStats {
    long win = 0, drafted = 0, accepted = 0, t1_wins = 0, sam_wins = 0, cruise_wins = 0;
    long tree_wins = 0, tree_leaf_hits = 0;
    double prefill_ms = 0.0;
    double draft_ms = 0.0, verify_ms = 0.0, snap_ms = 0.0, rollback_ms = 0.0, catch_ms = 0.0, other_ms = 0.0;
    double ev_t1_ms = 0.0;
    double ev_ver_ms[tp2::kMaxT + 1] = {0.0};
    int ev_max_T = 0;
    bool ev_med_on = false;
};

static inline bool treewy_enabled() {
    if (g_treewy) return true;
    const char* e = std::getenv("GX_TREEWY");
    return e && *e && e[0] != '0';
}

// Per-row argmax over one card's resident head half, so a verify window needs 2*T scalars back
// instead of T*248,320 logits.  blockIdx.x = row, 256 threads, same tree as k_mtp_head_scan.
__global__ void k_mtp_row_argmax(const float* __restrict__ logits, int rows, float* __restrict__ out) {
    GX_KACQ();
    const int t = (int)blockIdx.x;
    const float* src = logits + (size_t)t * (size_t)rows;
    int bi = -1;
    float bv = -3.0e38f;
    for (int i = (int)threadIdx.x; i < rows; i += (int)blockDim.x) {
        const float v = src[i];
        if (v > bv || (v == bv && (bi < 0 || i < bi))) { bv = v; bi = i; }
    }
    __shared__ int si[256];
    __shared__ float sv[256];
    si[threadIdx.x] = bi;
    sv[threadIdx.x] = bv;
    __syncthreads();
    for (int s = (int)(blockDim.x >> 1); s > 0; s >>= 1) {
        if ((int)threadIdx.x < s) {
            const int o = (int)threadIdx.x + s;
            const bool take = sv[o] > sv[threadIdx.x] ||
                              (sv[o] == sv[threadIdx.x] && si[o] >= 0 &&
                               (si[threadIdx.x] < 0 || si[o] < si[threadIdx.x]));
            if (take) { sv[threadIdx.x] = sv[o]; si[threadIdx.x] = si[o]; }
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) { out[2 * t] = sv[0]; out[2 * t + 1] = (float)si[0]; }
}

// Wave 2A (§46.3): one-time hardware cost calibration for lossless EVICT (arXiv:2605.00342).
// Runs BEFORE timed prefill/decode, measures median-of-3 latencies for T=1, verify T=2..K+1,
// rollback, draft, and catch-up using distinct real tokens, then resets engine state cleanly.
static inline bool spec_profile_evict(Engine& E, Mtp& M, int K, bool use_graph, bool lazy) {
    if (M.evict.ready && M.evict.max_K >= K && M.evict.use_graph == use_graph &&
        M.evict.lazy == lazy) {
        return true;
    }
    const int maxT = std::min(K + 1, tp2::kMaxT);
    static const int64_t kProfToks[8] = {6511, 314, 9338, 369, 13, 561, 198, 220};
    auto med3 = [](double a[3]) {
        std::sort(a, a + 3);
        return a[1];
    };
    reset_state(E);
    mtp_set_start(E, M, 0);
    // Prime a 5-token prefix so KV/GDN/PLE states are non-trivial.
    for (int p = 0; p < 5; ++p) {
        if (use_graph) {
            if (!run_token_graph(E, kProfToks[p], p, nullptr)) return false;
        } else {
            if (!run_token(E, kProfToks[p], p, false, nullptr)) return false;
        }
    }
    if (!mtp_copy_R_d2d(E, M, E.c[0].P.R, E.c[1].P.R)) return false;

    EvictCost C{};
    C.max_K = K;
    C.use_graph = use_graph;
    C.lazy = lazy;

    // 1. T=1 decode latency (widen to 7 warm reps on --cpu-moe-cold so per-token cold variance averages cleanly)
    double s3[3] = {0.0, 0.0, 0.0};
    const int t1_reps = (E.c[0].P.cpu_moe.ring != nullptr) ? 8 : 4;
    double s7[7] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    for (int rep = 0; rep < t1_reps; ++rep) {
        const auto t0 = std::chrono::steady_clock::now();
        if (use_graph) {
            if (!run_token_graph(E, kProfToks[rep & 7], 5 + rep, nullptr)) return false;
        } else {
            if (!run_token(E, kProfToks[rep & 7], 5 + rep, false, nullptr)) return false;
        }
        const double ms = std::chrono::duration<double, std::milli>(
                              std::chrono::steady_clock::now() - t0).count();
        if (rep > 0) s7[rep - 1] = ms;
    }
    const int t1_n = t1_reps - 1;
    std::sort(s7, s7 + t1_n);
    C.t1_ms = (t1_n == 7) ? ((s7[1] + s7[2] + s7[3] + s7[4] + s7[5]) * 0.2) : s7[t1_n / 2];

    // 2. Verify T=2..K+1 latency (includes snap + batch verify + argmax + sync)
    for (int T = 2; T <= maxT; ++T) {
        for (int rep = 0; rep < 4; ++rep) {
            const auto t0 = std::chrono::steady_clock::now();
            if (!M.is_nc_gguf) {
                for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
                    if (hipSetDevice(E.c[r].dev) != hipSuccess) mtp_die("hipSetDevice");
                    batch_snap_copy(g_snap[r], E.c[r].ssm_base, E.c[r].conv_base, E.c[r].P.ple_hist,
                                    true, E.st[r], E.c[r].P.idx_tail, E.c[r].P.idx_dead,
                                    E.c[r].ssm_q8_base, E.c[r].ssm_sc_base);
                }
            }
            if (!run_batch_fast(E, kProfToks, T, 10, use_graph, false, lazy)) return false;
            for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
                if (hipSetDevice(E.c[r].dev) != hipSuccess) mtp_die("hipSetDevice");
                k_mtp_row_argmax<<<T, 256, 0, E.st[r]>>>(E.c[r].bs.logits_loc, engine_head_rows_loc(E, r),
                                                        M.c[r].hscan);
                if (hipMemcpyAsync(M.c[r].hfold, M.c[r].hscan, (size_t)T * 2 * sizeof(float),
                                   hipMemcpyDeviceToHost, E.st[r]) != hipSuccess)
                    mtp_die("evict argmax D2H");
            }
            for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
                if (hipSetDevice(E.c[r].dev) != hipSuccess) mtp_die("hipSetDevice");
                if (hipStreamSynchronize(E.st[r]) != hipSuccess) mtp_die("evict verify sync");
            }
            const double ms = std::chrono::duration<double, std::milli>(
                                  std::chrono::steady_clock::now() - t0).count();
            if (rep > 0) s3[rep - 1] = ms;
            // Restore E.hist size so repeated profiling doesn't grow it.
            if (E.hist.size() >= (size_t)T) E.hist.resize(E.hist.size() - (size_t)T);
        }
        C.verify_ms[T] = med3(s3);
    }
    for (int T = 3; T <= maxT; ++T) {
        if (C.verify_ms[T] < C.verify_ms[T - 1]) C.verify_ms[T] = C.verify_ms[T - 1];
    }

    // 3. Rollback latency (measured at a = min(2, maxT))
    const int rb_a = std::min(2, maxT);
    for (int rep = 0; rep < 4; ++rep) {
        const auto t0 = std::chrono::steady_clock::now();
        if (!run_rollback_fast(E, rb_a, use_graph)) return false;
        const double ms = std::chrono::duration<double, std::milli>(
                              std::chrono::steady_clock::now() - t0).count();
        if (rep > 0) s3[rep - 1] = ms;
    }
    C.rb_ms = med3(s3);

    // 4. Draft (full MTP cell) latency
    for (int rep = 0; rep < 4; ++rep) {
        int32_t pt = 0;
        float pp = 0.f;
        const auto t0 = std::chrono::steady_clock::now();
        if (!mtp_step(E, M, nullptr, (int32_t)kProfToks[rep & 7], 4 + rep, &pt, &pp)) return false;
        const double ms = std::chrono::duration<double, std::milli>(
                              std::chrono::steady_clock::now() - t0).count();
        if (rep > 0) s3[rep - 1] = ms;
    }
    C.draft_ms = med3(s3);

    // 5. Catch-up (front MTP cell) latency
    for (int rep = 0; rep < 4; ++rep) {
        const auto t0 = std::chrono::steady_clock::now();
        if (!mtp_front_d2d(E, M, E.c[0].P.R, E.c[1].P.R, (int32_t)kProfToks[rep & 7], 4 + rep))
            return false;
        for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
            if (hipSetDevice(E.c[r].dev) != hipSuccess) mtp_die("hipSetDevice");
            if (hipStreamSynchronize(E.st[r]) != hipSuccess) mtp_die("evict catch sync");
        }
        M.pin_inflight = 0;
        const double ms = std::chrono::duration<double, std::milli>(
                              std::chrono::steady_clock::now() - t0).count();
        if (rep > 0) s3[rep - 1] = ms;
    }
    C.catch_ms = med3(s3);
    C.ready = true;
    M.evict = C;

    std::printf("  evict profile (K=%d, graph=%d, lazy=%d): t1=%.2f draft=%.2f rb=%.2f catch=%.2f | ver[2..%d]=",
                K, use_graph ? 1 : 0, lazy ? 1 : 0, C.t1_ms, C.draft_ms, C.rb_ms, C.catch_ms, maxT);
    for (int T = 2; T <= maxT; ++T) std::printf("%s%.2f", T == 2 ? "" : ",", C.verify_ms[T]);
    std::printf(" ms\n");
    std::fflush(stdout);
    reset_state(E);
    return true;
}

// One speculative window plus the drafter catch-up; see the loop body for the bookkeeping.
static inline bool spec_decode(Engine& E, Mtp& M, const std::vector<int64_t>& prompt, int ngen,
                               int K, float min_p, std::vector<int32_t>* out, SpecStats* st) {
    if (!mtp_ready(M)) { std::printf("!! spec_decode: MTP not initialised\n"); return false; }
    if (K < 1 || K > 7) { std::printf("!! spec_decode: K must be 1..7\n"); return false; }
    if (prompt.empty() || ngen <= 0) return false;
    const bool lazy = lazy_gdn();
    const bool use_graph = !(std::getenv("GX_SPEC_GRAPH") != nullptr &&
                             std::getenv("GX_SPEC_GRAPH")[0] == '0');
    const bool use_evict = spec_evict_on();
    if (!snap_ensure(E, !lazy)) return false;   // §45.5: lazy verify -> no ssm snapshot

    const bool use_treewy = treewy_enabled() && !M.is_nc_gguf && !E.c[0].P.gdn_i8 && !gx::tp2::Q_kv_paged(E.c[0].P) &&
                            !std::getenv("GX_SPEC_FAKE_D") && !std::getenv("GX_SPEC_D0") &&
                            !std::getenv("GX_SPEC_HOSTARG");
    const bool use_evict_med = use_evict && spec_evict_med_on();
    const int cal_K = use_treewy ? std::min(tp2::kMaxT - 1, K + 3) : K;
    const int prof_K = use_evict_med ? K : cal_K;

    // Wave 2A (§46.3) + Wave D4A (§47.7) + Wave 6C.1 (§48.3a): pre-capture chain + comb-tree graphs
    // & profile EVICT BEFORE timing. Under GX_EVICT_MED=1, chain prewarm & pre-prefill EVICT profile
    // stop at prof_K = K (chain verify/rollback never exceed K+1; avoids cold T=6..8 pre-prefill distortion).
    const bool pre_chunk_pf = (g_prefill_chunk >= 32 && (int)prompt.size() >= 2 &&
                               std::getenv("GX_SPEC_NO_CHUNK_PF") == nullptr);
    if (pre_chunk_pf && !M.is_nc_gguf && !prefill::pfch::pf_is_preallocated(g_prefill_chunk) &&
        !std::getenv("GX_PF_NO_PREALLOC")) {
        prefill::pfch::pf_prealloc(E, g_prefill_chunk, (int)prompt.size(), false);
    }
    if (use_graph) {
        if (!spec_prewarm_graphs(E, prof_K, lazy)) return false;
        if (use_treewy && !spec_prewarm_tree_graphs(E, cal_K, lazy)) return false;
    }
    if (mtp_graph_on()) {
        if (!mtp_capture(E, M)) return false;
    }
    if (use_evict) {
        if (!M.evict.ready) pool_borrow_idle(E);   // Wave D0: profile EVICT at borrowed decode residency
        if (!spec_profile_evict(E, M, prof_K, use_graph, lazy)) return false;
        if (pre_chunk_pf) pool_ovf_release(E);
    }

    SpecStats s;
    auto tprev = std::chrono::steady_clock::now();
    auto lap = [&tprev]() {
        const auto t = std::chrono::steady_clock::now();
        const double ms = std::chrono::duration<double, std::milli>(t - tprev).count();
        tprev = t;
        return ms;
    };

    // ---- prefill + zero-copy D2D prime of drafter KV tail [pbeg .. P-2]
    reset_state(E);
    M.pin_inflight = 0;
    const bool use_sam = spec_sam_on();
    const bool use_cruise = spec_cruise_on() && use_evict;
    M.ngram.reset();
    const int P = (int)prompt.size();
    for (int i = 0; i < P; ++i) M.ngram.push((int32_t)prompt[(size_t)i]);
    int pos = 0;
    double t1_post_pf = 0.0;
    const bool use_chunk_pf = (g_prefill_chunk >= 32 && P >= 2 &&
                               std::getenv("GX_SPEC_NO_CHUNK_PF") == nullptr);
    if (use_chunk_pf) {
        if (!kv_fits_or_die(E, (size_t)P, "spec chunked prefill")) return false;
#if !GX_ACTIVE_IS_GLIMMER15 && !GX_ACTIVE_IS_HY41
        if constexpr (gx::ActiveSpec::kFamily == gx::ModelFamily::kNemoChonk95B) {
            if (M.is_nc_gguf) {
                mtp_set_start(E, M, 0);
                const int tile_cap = std::max(1, std::min(gx::nemochonk::kDefaultPrefillMaxT,
                                                          gx::nemochonk::nc_ctx(0).h_dev.max_t));
                for (int off = 0; off < P - 1; off += tile_cap) {
                    const int nt = std::min(tile_cap, (P - 1) - off);
                    const int prc = gx::nemochonk::nc_prefill_run_at(E, prompt.data() + off, nt, off, g_nlayers, nullptr);
                    if (prc != 0) {
                        std::printf("!! spec_decode[nc-mtp]: nc_prefill_run_at failed (rc=%d, off=%d, nt=%d)\n",
                                    prc, off, nt);
                        return false;
                    }
                    const float* dR0 = gx::nemochonk::nc_ctx(0).d_pf_R;
                    const float* dR1 = (gx::ActiveSpec::kTP > 1) ? gx::nemochonk::nc_ctx(1).d_pf_R : nullptr;
                    if (!dR0 || (gx::ActiveSpec::kTP > 1 && !dR1)) return false;
                    for (int t = 0; t < nt; ++t) {
                        const int c = off + t;
                        if (c + 1 >= P) break;
                        if (!mtp_front_d2d(E, M, dR0 + (size_t)t * (size_t)tp2::kD,
                                           dR1 ? (dR1 + (size_t)t * (size_t)tp2::kD) : nullptr,
                                           (int32_t)prompt[(size_t)(c + 1)], c)) {
                            return false;
                        }
                    }
                    for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
                        if (hipSetDevice(E.c[r].dev) != hipSuccess ||
                            hipStreamSynchronize(E.st[r]) != hipSuccess) return false;
                    }
                    M.pin_inflight = 0;
                }
                pool_after_prefill(E);
                const auto pf_t1_0 = std::chrono::steady_clock::now();
                if (use_graph) {
                    if (!run_token_graph(E, prompt[(size_t)(P - 1)], P - 1, nullptr)) return false;
                } else {
                    if (!run_token(E, prompt[(size_t)(P - 1)], P - 1, false, nullptr)) return false;
                }
                t1_post_pf = std::chrono::duration<double, std::milli>(
                                 std::chrono::steady_clock::now() - pf_t1_0).count();
                M.pin_inflight = 0;
                pos = P;
            }
        }
#endif
        if (pos == 0) {
        const int pwin = mtp_prime_win();
        const int pbeg = (P - 1 > pwin) ? (P - 1 - pwin) : 0;
        mtp_set_start(E, M, pbeg);
        struct SpecPrimeCtx {
            Mtp* M;
            const std::vector<int64_t>* prompt;
            int pbeg;
            int P;
            bool ok;
        };
        static SpecPrimeCtx s_pctx{nullptr, nullptr, 0, 0, true};
        s_pctx = SpecPrimeCtx{&M, &prompt, pbeg, P, true};
        auto hook = [](Engine& E2, const int64_t*, int T, int cpos, int64_t) {
            if (!s_pctx.ok || !s_pctx.M || !s_pctx.prompt) return;
            const int cend = cpos + T;
            if (cend <= s_pctx.pbeg) return;
            const float* dR0 = prefill::pfch::pf_chunk_residual_card(E2, 0);
            const float* dR1 = prefill::pfch::pf_chunk_residual_card(E2, 1);
            if (!dR0 || !dR1) { s_pctx.ok = false; return; }
            const int t0 = (s_pctx.pbeg > cpos) ? (s_pctx.pbeg - cpos) : 0;
            for (int t = t0; t < T; ++t) {
                const int c = cpos + t;
                if (c + 1 >= s_pctx.P) break;
                if (!mtp_front_d2d(E2, *s_pctx.M, dR0 + (int64_t)t * tp2::kD,
                                   dR1 + (int64_t)t * tp2::kD,
                                   (int32_t)(*s_pctx.prompt)[(size_t)(c + 1)], c)) {
                    s_pctx.ok = false;
                    return;
                }
            }
            for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
                if (hipSetDevice(E2.c[r].dev) != hipSuccess ||
                    hipStreamSynchronize(E2.st[r]) != hipSuccess) {
                    s_pctx.ok = false;
                    return;
                }
            }
            s_pctx.M->pin_inflight = 0;
        };
        struct HookGuard {
            ~HookGuard() { prefill::pfch::pf_set_chunk_hook(nullptr); }
        } hguard;
        prefill::pfch::pf_set_chunk_hook(hook);
        const int prc = prefill::pf_chunk_run(E, prompt.data(), P - 1, g_prefill_chunk, nullptr);
        prefill::pfch::pf_set_chunk_hook(nullptr);
        if (prc != 0 || !s_pctx.ok) {
            std::printf("!! spec_decode: chunked prefill failed (rc=%d, prime_ok=%d)\n", prc, (int)s_pctx.ok);
            return false;
        }
        pool_after_prefill(E);
        const auto pf_t1_0 = std::chrono::steady_clock::now();
        if (use_graph) {
            if (!run_token_graph(E, prompt[(size_t)(P - 1)], P - 1, nullptr)) return false;
        } else {
            if (!run_token(E, prompt[(size_t)(P - 1)], P - 1, false, nullptr)) return false;
        }
        t1_post_pf = std::chrono::duration<double, std::milli>(
                         std::chrono::steady_clock::now() - pf_t1_0).count();
        M.pin_inflight = 0;
        pos = P;
        }
    } else {
        pool_borrow_idle(E);
        mtp_set_start(E, M, 0);
        for (int i = 0; i < P; ++i, ++pos) {
            if (use_graph) {
                if (!run_token_graph(E, prompt[(size_t)i], pos, nullptr)) return false;
            } else {
                if (!run_token(E, prompt[(size_t)i], pos, false, nullptr)) return false;
            }
            M.pin_inflight = 0;
            if (i + 1 < P) {
                if (!mtp_front_d2d(E, M, E.c[0].P.R, E.c[1].P.R, (int32_t)prompt[(size_t)i + 1], i))
                    return false;
            }
        }
    }
    if (!mtp_copy_R_d2d(E, M, E.c[0].P.R, E.c[1].P.R)) return false;
    int32_t tok = (int32_t)pick_tok_eval(E, pos);
    s.prefill_ms = lap();   // prefill + drafter priming, not window overhead

    // Wave 6C.1 (§48.3a): local per-request EVICT cost model using a jitter-immune 5-sample
    // sliding median (rejects single-window host outliers that skewed raw EMA) + clean TreeWY extrapolation.
    EvictCost ec_live = M.evict;
    const int ec_maxT = std::min(cal_K + 1, tp2::kMaxT);
    const int prof_maxT = std::min(prof_K + 1, tp2::kMaxT);
    double t1_ring[5] = {0.0, 0.0, 0.0, 0.0, 0.0};
    double ver_ring[tp2::kMaxT + 1][5] = {{0.0}};
    double rb_ring[5] = {0.0, 0.0, 0.0, 0.0, 0.0};
    int t1_cnt = 0;
    int ver_cnt[tp2::kMaxT + 1] = {0};
    int rb_cnt = 0;
    if (use_evict_med && ec_live.ready) {
        if (ec_maxT > prof_maxT && prof_maxT >= 2) {
            const double slope = (prof_maxT >= 3)
                                     ? std::max(0.5, ec_live.verify_ms[prof_maxT] - ec_live.verify_ms[prof_maxT - 1])
                                     : std::max(0.5, 0.35 * ec_live.t1_ms);
            for (int T = prof_maxT + 1; T <= ec_maxT; ++T)
                ec_live.verify_ms[T] = ec_live.verify_ms[T - 1] + slope;
            ec_live.max_K = cal_K;
        }
        // Only seed t1 on long prompts (P >= kIdxWidth) when post-prefill T=1 is non-outlier.
        if (use_chunk_pf && P >= tp2::kIdxWidth && t1_post_pf > 0.4 * ec_live.t1_ms &&
            t1_post_pf < 2.2 * ec_live.t1_ms) {
            t1_ring[0] = t1_post_pf;
            t1_cnt = 1;
            ec_live.t1_ms = 0.5 * ec_live.t1_ms + 0.5 * t1_post_pf;
            for (int T = 2; T <= ec_maxT; ++T)
                if (ec_live.verify_ms[T] < ec_live.t1_ms * 1.05)
                    ec_live.verify_ms[T] = ec_live.t1_ms * 1.05;
        }
    }

    std::vector<int64_t> toks((size_t)tp2::kMaxT);
    std::vector<float> am((size_t)2 * 2 * tp2::kMaxT, 0.0f);   // [card][row] -> (val, local idx)
    const bool env_fake_d = std::getenv("GX_SPEC_FAKE_D") != nullptr;
    const bool env_d0 = std::getenv("GX_SPEC_D0") != nullptr;
    const bool env_trace = std::getenv("GX_SPEC_TRACE") != nullptr;
    const bool env_hostarg = std::getenv("GX_SPEC_HOSTARG") != nullptr;
    const bool env_win = std::getenv("GX_SPEC_WIN") != nullptr;

    int win = 0;
    int t1_streak = 0;
    int cruise_rem = 0;
    pool_det_reset();
    struct DetDrainGuard {
        ~DetDrainGuard() { pool_det_drain(); }
    } det_drain_guard;
    int dec_fwd = 0;
    const int max_pos = E.c[0].P.kv_i8 ? E.c[0].P.kv_max : tp2::kMaxPos;
    while ((int)out->size() < ngen) {
        const int32_t tok_prev = tok;
        out->push_back(tok_prev);
        const int need = ngen - (int)out->size();
        if (need <= 0) break;   // Wave 2A: never run a dead verify window after emitting the final token!
        if (pos + 8 >= max_pos) {
            std::printf("!! spec_decode: window leaves the position range (pos %d / max %d)\n", pos, max_pos);
            return false;
        }
        ++win;
        ++s.win;
        M.ngram.push(tok_prev);

        const int det_next_b = pool_det_next_boundary(dec_fwd);
        const int det_kcap = (det_next_b > dec_fwd) ? (det_next_b - dec_fwd - 1) : K;
        const int K_eff = std::min(det_kcap, std::min(K, need - 1));
        int32_t drafts[7] = {0, 0, 0, 0, 0, 0, 0};
        float probs[7] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        int32_t drafts2[7] = {-1, -1, -1, -1, -1, -1, -1};
        float probs2[7] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        double tree_sunk = 0.0;
        int D = 0;
        int tree_B = 0;
        int last_leaf_node = -1;
        bool j0_ran = false;
        bool sam_used = false;
        bool in_cruise = false;

        if (K_eff > 0) {
            int32_t sam_toks[7] = {0, 0, 0, 0, 0, 0, 0};
            int sam_n = 0;
            const int mlen = (use_sam && !env_fake_d && !env_d0)
                                 ? M.ngram.query(K_eff, sam_toks, &sam_n)
                                 : 0;
            const bool sam_strong =
                (mlen >= 4 && sam_n >= 1) || (mlen >= 3 && sam_n >= 1 && sam_toks[0] == tok_prev);

            if (sam_strong) {
                // Wave 2B + Cleanup 4G (C-02): zero-latency CPU N-gram strong match (< 0.5 us, 0 MTP calls).
                // When EVICT + GX_SAM_EVICT (default 1) are active, gate SAM through EVICT Eq. 7-10
                // using match-length continuation priors so SAM never launches negative-EV verifies
                // (especially on cold-MoE IQ3_S/v3.1 and short 4-gram false triggers); fall through if 0.
                const int cap = (mlen >= 5) ? K_eff : std::min(K_eff, 4);
                const int max_d = std::min(cap, sam_n);
                int chosen_d = max_d;
                if (use_evict && spec_sam_evict_on()) {
                    const EvictCost& ec = ec_live;
                    const double p0 = (mlen >= 6) ? 0.90 : (mlen == 5 ? 0.82 : 0.55);
                    const double q_cont = (mlen >= 6) ? 0.92 : (mlen == 5 ? 0.88 : 0.72);
                    double cprod = 1.0;
                    double etok = 1.0;
                    int best_k = 0;
                    double best_etpt = ec.t1_ms;
                    for (int k = 1; k <= max_d; ++k) {
                        cprod *= (k == 1) ? p0 : q_cont;
                        etok += cprod;
                        const double cost_k = ec.verify_ms[k + 1] + ec.rb_ms +
                                              (etok - 1.0) * ec.catch_ms;
                        const double etpt_k = cost_k / etok;
                        if (etpt_k < best_etpt) {
                            best_etpt = etpt_k;
                            best_k = k;
                        }
                    }
                    chosen_d = best_k;
                }
                if (chosen_d > 0) {
                    D = chosen_d;
                    for (int j = 0; j < D; ++j) drafts[j] = sam_toks[j];
                    sam_used = true;
                    ++s.sam_wins;
                }
            }
            if (!sam_used) {
                if (use_cruise && cruise_rem > 0 && !env_fake_d) {
                    // Wave 2B: Caminus-style T=1 cruise cooldown (skip 1 ms j=0 MTP probe; keep KV warm
                    // via async ~0.15 ms mtp_front in catch-up; SAM still checks every token above!).
                    --cruise_rem;
                    D = 0;
                    in_cruise = true;
                    ++s.cruise_wins;
                } else if (use_evict && !env_fake_d) {
                    // Wave 2A/2B + Cleanup 4G: Lossless EVICT (arXiv:2605.00342 Eq. 7-10) + EVICT-gated 3-gram confirm.
                    const EvictCost& ec = ec_live;
                    double cprod = 1.0;
                    double etok[8] = {1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
                    int n_ran = 0;
                    int best_k = 0;
                    double best_etpt = 1e30;
                    for (int j = 0; j < K_eff; ++j) {
                        const int32_t tt = (j == 0) ? tok_prev : drafts[j - 1];
                        if (!mtp_step(E, M, nullptr, tt, pos - 1 + j, &drafts[j], &probs[j])) return false;
                        drafts2[j] = M.last_tok2;
                        probs2[j] = M.last_prob2;
                        if (j == 0) j0_ran = true;
                        // Wave 2B + Cleanup 4G: if 3-gram context matches MTP's j=0 prediction, extend
                        // from N-gram only when EVICT predicts positive net speedup over sunk + t1_ms.
                        if (j == 0 && mlen == 3 && sam_n >= 2 && drafts[0] == sam_toks[0] && probs[0] >= 0.25f) {
                            const int ext = std::min(std::min(K_eff, sam_n), 4);
                            if (!spec_sam_evict_on()) {
                                for (int q = 1; q < ext; ++q) drafts[q] = sam_toks[q];
                                best_k = ext;
                                sam_used = true;
                                ++s.sam_wins;
                                break;
                            }
                            double p0 = (double)probs[0];
                            if (!(p0 >= 0.0)) p0 = 0.0;
                            if (p0 > 1.0) p0 = 1.0;
                            const double q_cont = 0.75 * std::min(1.0, p0 + 0.15);
                            const double sunk1 = ec.draft_ms;
                            double cp = 1.0;
                            double et = 1.0;
                            int sam_k = 0;
                            double sam_etpt = sunk1 + ec.t1_ms;
                            for (int k = 1; k <= ext; ++k) {
                                cp *= (k == 1) ? p0 : q_cont;
                                et += cp;
                                const double cost_k = sunk1 + ec.verify_ms[k + 1] + ec.rb_ms +
                                                      (et - 1.0) * ec.catch_ms;
                                const double etpt_k = cost_k / et;
                                if (etpt_k < sam_etpt) {
                                    sam_etpt = etpt_k;
                                    sam_k = k;
                                }
                            }
                            if (sam_k >= 2) {
                                for (int q = 1; q < sam_k; ++q) drafts[q] = sam_toks[q];
                                best_k = sam_k;
                                sam_used = true;
                                ++s.sam_wins;
                                break;
                            }
                        }
                        n_ran = j + 1;
                        double pj = (double)probs[j];
                        if (!(pj >= 0.0)) pj = 0.0;
                        if (pj > 1.0) pj = 1.0;
                        cprod *= pj;
                        etok[n_ran] = etok[n_ran - 1] + cprod;

                        const double sunk = (double)n_ran * ec.draft_ms;
                        best_k = 0;
                        best_etpt = sunk + ec.t1_ms;
                        for (int k = 1; k <= n_ran; ++k) {
                            const double cost_k = sunk + ec.verify_ms[k + 1] + ec.rb_ms +
                                                  (etok[k] - 1.0) * ec.catch_ms;
                            const double etpt_k = cost_k / etok[k];
                            if (etpt_k < best_etpt) {
                                best_etpt = etpt_k;
                                best_k = k;
                            }
                        }

                        bool can_improve = false;
                        for (int m = n_ran + 1; m <= K_eff; ++m) {
                            const double emax = etok[n_ran] + (double)(m - n_ran) * cprod;
                            const double cmin = (double)m * ec.draft_ms + ec.verify_ms[m + 1] +
                                                ec.rb_ms + (emax - 1.0) * ec.catch_ms;
                            if (cmin / emax < best_etpt) {
                                can_improve = true;
                                break;
                            }
                        }
                        if (!can_improve) break;
                    }
                    D = best_k;
                    tree_sunk = (double)n_ran * ec.draft_ms;
                } else {
                    // Legacy fixed min_p stopping rule (GX_SPEC_EVICT=0 A/B baseline).
                    for (int j = 0; j < K_eff; ++j) {
                        const int32_t tt = (j == 0) ? tok_prev : drafts[j - 1];
                        if (!mtp_step(E, M, nullptr, tt, pos - 1 + j, &drafts[j], &probs[j])) return false;
                        drafts2[j] = M.last_tok2;
                        probs2[j] = M.last_prob2;
                        if (j == 0) j0_ran = true;
                        D = j + 1;
                        if (probs[j] < min_p) break;
                    }
                }
            }
            if (env_fake_d) {   // diagnosis: no drafting at all, one fake draft
                D = 1;
                drafts[0] = 0;
            }
        }
        // §47.7 Wave D4A: EVICT-gated zero-extra-draft `TreeWY` comb-tree promotion (`top-2` branches)
        if (use_treewy && !sam_used && !in_cruise && j0_ran && use_evict && M.evict.ready) {
            const EvictCost& ec = ec_live;
            if (D == 0 && K_eff >= 1 && drafts2[0] >= 0 && drafts2[0] != drafts[0] && probs2[0] > 0.0f &&
                pos + 3 < max_pos && need >= 2) {
                double p0 = (double)probs[0];
                double p1 = (double)probs2[0];
                if (!(p0 >= 0.0)) p0 = 0.0;
                if (p0 > 1.0) p0 = 1.0;
                if (!(p1 >= 0.0)) p1 = 0.0;
                if (p0 + p1 > 1.0) p1 = 1.0 - p0;
                const double et_t3 = 1.0 + p0 + p1;
                const double cost_t3 = tree_sunk + ec.verify_ms[3] + ec.rb_ms + (et_t3 - 1.0) * ec.catch_ms;
                if (cost_t3 / et_t3 < tree_sunk + ec.t1_ms) {
                    D = 1;
                    tree_B = 1;
                }
            } else if (D >= 1 && D <= 4) {
                const int C = D + 1;
                double cprod = 1.0;
                double et_cur = 1.0;
                double reach[4] = {1.0, 0.0, 0.0, 0.0};
                for (int i = 0; i < D; ++i) {
                    reach[i] = cprod;
                    double pi = (double)probs[i];
                    if (!(pi >= 0.0)) pi = 0.0;
                    if (pi > 1.0) pi = 1.0;
                    cprod *= pi;
                    et_cur += cprod;
                }
                double best_etpt = (tree_sunk + ec.verify_ms[C] + ec.rb_ms +
                                    (et_cur - 1.0) * ec.catch_ms) / et_cur;
                int best_B = 0;
                const int max_b = std::min(3, std::min(D, tp2::kMaxT - C));
                for (int b = 0; b < max_b; ++b) {
                    if (pos + C + b + 1 >= max_pos) break;
                    if (b + 2 > need) break;
                    if (drafts2[b] < 0 || drafts2[b] == drafts[b] || !(probs2[b] > 0.0f)) break;
                    double p2 = (double)probs2[b];
                    if (p2 > 1.0) p2 = 1.0;
                    const double de = reach[b] * p2;
                    et_cur += de;
                    const int T_new = C + b + 1;
                    const double etpt_new = (tree_sunk + ec.verify_ms[T_new] + ec.rb_ms +
                                             (et_cur - 1.0) * ec.catch_ms) / et_cur;
                    if (etpt_new < best_etpt) {
                        best_B = b + 1;
                        best_etpt = etpt_new;
                    }
                }
                tree_B = best_B;
            }
        }
        if (env_d0) { D = 0; tree_B = 0; }   // diagnosis: never draft, force the T=1 path
        s.drafted += (D + tree_B);
        s.draft_ms += lap();

        // ---- verify
        int a = 1;
        int32_t tok_new = 0;
        const float* dR_last0 = nullptr;
        const float* dR_last1 = nullptr;
        if (D == 0) {
            ++s.t1_wins;
            if (use_graph) {
                if (!run_token_graph(E, tok_prev, pos, nullptr)) return false;
            } else {
                if (!run_token(E, tok_prev, pos, false, nullptr)) return false;
            }
            pool_note_committed(E, 1, nullptr);
            M.pin_inflight = 0;
            tok_new = (int32_t)pick_tok_eval(E, pos + 1);
            dR_last0 = E.c[0].P.R;
            dR_last1 = E.c[1].P.R;
            if (env_trace && win <= 3)
                std::printf("[spec] T1 win %d pos %d am_val %.3f %.3f am_idx %d %d -> %d\n", win, pos,
                            E.c[0].P.am_val[0], E.c[0].P.am_val[1], E.c[0].P.am_idx[0],
                            E.c[0].P.am_idx[1], tok_new);
            const double w_t1 = lap();
            s.verify_ms += w_t1;
            if (use_evict_med && ec_live.ready && w_t1 > 0.5) {
                t1_ring[t1_cnt % 5] = w_t1;
                ++t1_cnt;
                if (t1_cnt >= 3) ec_live.t1_ms = evict_med5(t1_ring, t1_cnt);
            }
        } else {
            const bool is_tree = (tree_B > 0);
            const int C = D + 1;
            const int T = C + tree_B;
            const gx::tp2::d4_tree::TreeDesc tdesc{C, tree_B};
            if (is_tree) ++s.tree_wins;
            toks[0] = (int64_t)tok_prev;
            for (int j = 0; j < D; ++j) toks[(size_t)j + 1] = (int64_t)drafts[j];
            for (int b = 0; b < tree_B; ++b) toks[(size_t)(C + b)] = (int64_t)drafts2[b];
            if (!M.is_nc_gguf) {
                for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
                    if (hipSetDevice(E.c[r].dev) != hipSuccess) { mtp_die("hipSetDevice"); return false; }
                    batch_snap_copy(g_snap[r], E.c[r].ssm_base, E.c[r].conv_base, E.c[r].P.ple_hist,
                                    true, E.st[r], E.c[r].P.idx_tail, E.c[r].P.idx_dead,
                                    E.c[r].ssm_q8_base, E.c[r].ssm_sc_base);
                }
            }
            const double w_snap = lap();
            s.snap_ms += w_snap;
            std::vector<std::vector<float>> lg;
            if (is_tree) {
                if (!run_tree_fast(E, toks.data(), tdesc, pos, use_graph, false, lazy)) return false;
            } else if (env_hostarg) {
                if (!run_batch(E, toks.data(), T, pos, &lg, nullptr)) return false;
            } else if (!run_batch_fast(E, toks.data(), T, pos, use_graph, false, lazy)) {
                return false;
            }
            const bool filt_dice = g_dice_cfg.is_filtered();
            const bool pure_dice = g_dice_cfg.is_stochastic() && !filt_dice;
            if (filt_dice) ensure_topk_batch_pin();
            for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {   // enqueue both cards, pay ONE rendezvous below
                if (hipSetDevice(E.c[r].dev) != hipSuccess) { mtp_die("hipSetDevice"); return false; }
                const int rloc = engine_head_rows_loc(E, r);
                const int roff = engine_head_row_off(E, r);
                if (filt_dice) {
                    k_head_topk<<<T, 1024, 2 * 1024 * sizeof(float), E.st[r]>>>(
                        E.c[r].bs.logits_loc, rloc,
                        g_topk_pin_b_dev + (size_t)r * (size_t)kPinMaxT, 1.0f / g_dice_cfg.temp);
                } else if (pure_dice) {
                    if (is_tree) {
                        gx_dice::k_row_gumbel_argmax_pos<<<T, 256, 0, E.st[r]>>>(
                            E.c[r].bs.logits_loc, rloc, roff,
                            g_dice_cfg.seed, E.c[r].bs.pos, 1.0f / g_dice_cfg.temp, M.c[r].hscan);
                    } else {
                        gx_dice::k_row_gumbel_argmax<<<T, 256, 0, E.st[r]>>>(
                            E.c[r].bs.logits_loc, rloc, roff,
                            g_dice_cfg.seed, pos + 1, 1.0f / g_dice_cfg.temp, M.c[r].hscan);
                    }
                    if (hipMemcpyAsync(M.c[r].hfold, M.c[r].hscan, (size_t)T * 2 * sizeof(float),
                                       hipMemcpyDeviceToHost, E.st[r]) != hipSuccess) {
                        mtp_die("row gumbel D2H");
                        return false;
                    }
                } else {
                    k_mtp_row_argmax<<<T, 256, 0, E.st[r]>>>(E.c[r].bs.logits_loc, rloc,
                                                            M.c[r].hscan);
                    if (hipMemcpyAsync(M.c[r].hfold, M.c[r].hscan, (size_t)T * 2 * sizeof(float),
                                       hipMemcpyDeviceToHost, E.st[r]) != hipSuccess) {
                        mtp_die("row argmax D2H");
                        return false;
                    }
                }
            }
            {   // §44.28b + Wave 2A: single rendezvous + pinned errflag check (GUARDRAILS §1.9)
                int* ep = g_err_pin();
                for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
                    if (hipSetDevice(E.c[r].dev) != hipSuccess) { mtp_die("hipSetDevice"); return false; }
                    if (hipStreamSynchronize(E.st[r]) != hipSuccess) { mtp_die("argmax sync"); return false; }
                    if (hipMemcpy(ep + r, E.c[r].P.errflag, 4, hipMemcpyDeviceToHost) != hipSuccess) {
                        mtp_die("errflag read");
                        return false;
                    }
                }
                M.pin_inflight = 0;
                if (ep[0] != 0 || (gx::ActiveSpec::kTP > 1 && ep[1] != 0)) {
                    std::printf("!! spec: peer exchange timeout at pos %d T=%d: err %d %d\n", pos, T,
                                ep[0], ep[1]);
                    return false;
                }
                if (env_trace && !filt_dice) {
                    for (int t = 0; t < T; ++t) {
                        am[(size_t)(t * 2) + 0] = M.c[0].hfold[(size_t)(t * 2) + 0];
                        am[(size_t)(t * 2) + 1] = M.c[0].hfold[(size_t)(t * 2) + 1];
                        if constexpr (gx::ActiveSpec::kTP > 1) {
                            am[(size_t)(2 * tp2::kMaxT + t * 2) + 0] = M.c[1].hfold[(size_t)(t * 2) + 0];
                            am[(size_t)(2 * tp2::kMaxT + t * 2) + 1] = M.c[1].hfold[(size_t)(t * 2) + 1];
                        }
                    }
                }
                if (!env_hostarg) set_pos(E, pos + T);
            }
            int vg[tp2::kMaxT + 1] = {0};
            if (filt_dice) {
                float vbuf[2 * kHeadTopkOut];
                int ibuf[2 * kHeadTopkOut];
                for (int t = 0; t < T; ++t) {
                    const TkPin* a0 = g_topk_pin_b + t;
                    const TkPin* b0 = (gx::ActiveSpec::kTP > 1) ? (g_topk_pin_b + kPinMaxT + t) : nullptr;
                    const double mx = (b0 && b0->mx > a0->mx) ? (double)b0->mx : (double)a0->mx;
                    double sum = (double)a0->sum * std::exp((double)a0->mx - mx);
                    if (b0) sum += (double)b0->sum * std::exp((double)b0->mx - mx);
                    int nc = 0;
                    for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
                        const TkPin* p = (r == 0) ? a0 : b0;
                        const int roff = engine_head_row_off(E, r);
                        const int lim = p->n < 0 ? 0 : (p->n > kHeadTopkOut ? kHeadTopkOut : p->n);
                        for (int i = 0; i < lim; ++i) {
                            if (p->idx[i] < 0) break;
                            vbuf[nc] = p->val[i];
                            ibuf[nc] = roff + p->idx[i];
                            ++nc;
                        }
                    }
                    const int depth_t = is_tree ? tdesc.depth(t) : t;
                    vg[t] = gx_dice::dice_select_topk(vbuf, ibuf, nc, mx, sum, g_dice_cfg, pos + 1 + depth_t);
                }
            } else {
                const int off0 = engine_head_row_off(E, 0);
                const int off1 = (gx::ActiveSpec::kTP > 1) ? engine_head_row_off(E, 1) : 0;
                for (int t = 0; t < T; ++t) {
                    const int i0 = (int)M.c[0].hfold[(size_t)(t * 2) + 1];
                    if constexpr (gx::ActiveSpec::kTP > 1) {
                        const float v0 = M.c[0].hfold[(size_t)(t * 2) + 0];
                        const float v1 = M.c[1].hfold[(size_t)(t * 2) + 0];
                        const int i1 = (int)M.c[1].hfold[(size_t)(t * 2) + 1];
                        vg[t] = (v1 > v0) ? (off1 + i1) : (off0 + i0);
                    } else {
                        vg[t] = off0 + i0;
                    }   // ties -> lower global id
                }
            }
            if (env_trace && win == 1) {
                int max_rloc = engine_head_rows_loc(E, 0);
                if constexpr (gx::ActiveSpec::kTP > 1)
                    max_rloc = std::max(max_rloc, engine_head_rows_loc(E, 1));
                float* row_pin = nullptr;
                if (hipHostMalloc((void**)&row_pin, (size_t)max_rloc * sizeof(float),
                                  hipHostMallocPortable) != hipSuccess || !row_pin) {
                    mtp_die("row dump pin");
                    return false;
                }
                struct RowPinGuard {
                    float* p;
                    ~RowPinGuard() { if (p) (void)hipHostFree(p); }
                } row_pin_guard{row_pin};
                std::vector<float> row((size_t)max_rloc, 0.0f);
                for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
                    const int rloc = engine_head_rows_loc(E, r);
                    const int roff = engine_head_row_off(E, r);
                    if (hipSetDevice(E.c[r].dev) != hipSuccess) { mtp_die("hipSetDevice"); return false; }
                    if (hipMemcpy(row_pin, E.c[r].bs.logits_loc, (size_t)rloc * 4,
                                  hipMemcpyDeviceToHost) != hipSuccess) { mtp_die("row dump"); return false; }
                    std::memcpy(row.data(), row_pin, (size_t)rloc * sizeof(float));
                    int bi[5] = {-1, -1, -1, -1, -1};
                    float bv[5] = {-3e38f, -3e38f, -3e38f, -3e38f, -3e38f};
                    for (int i = 0; i < rloc; ++i)
                        if (row[(size_t)i] > bv[4]) {
                            int q = 4;
                            while (q > 0 && row[(size_t)i] > bv[q - 1]) {
                                bv[q] = bv[q - 1];
                                bi[q] = bi[q - 1];
                                --q;
                            }
                            bv[q] = row[(size_t)i];
                            bi[q] = i;
                        }
                    std::printf("[spec] dump card %d row0: top %d(%.3f) %d(%.3f) %d(%.3f) | logits[13618]=%.3f logits[24145]=%.3f\n",
                                r, bi[0], bv[0], bi[1], bv[1], bi[2], bv[2],
                                rloc > 13618 ? row[13618] : 0.0f, rloc > 24145 ? row[24145] : 0.0f);
                    if (r == 1) {
                        std::printf("[spec] dump card 1 row0 global: top %d(%.3f) %d(%.3f)\n",
                                    roff + bi[0], bv[0], roff + bi[1], bv[1]);
                    }
                    std::fflush(stdout);
                }
            }
            if (env_trace && win <= 3) {
                std::printf("[spec] win %d pos %d T %d toks %lld,%lld,%lld,%lld | am0 (%.3f %d) "
                            "(%.3f %d) | am1 (%.3f %d) (%.3f %d) | vg %d,%d,%d,%d | drafts %d,%d,%d,%d\n",
                            win, pos, T, (long long)toks[0], (long long)toks[1], (long long)toks[2],
                            (long long)toks[3], am[0], (int)am[1], am[2], (int)am[3], am[2 * tp2::kMaxT], (int)am[2 * tp2::kMaxT + 1],
                            am[2 * tp2::kMaxT + 2], (int)am[2 * tp2::kMaxT + 3], vg[0], vg[1], vg[2], vg[3], drafts[0], drafts[1],
                            drafts[2], drafts[3]);
                std::fflush(stdout);
            }
            if (env_hostarg) {   // diagnosis: fold the full logits rows on the host instead
                for (int t = 0; t < T; ++t) {
                    const float* row = lg[(size_t)t].data();
                    const int nv_row = (int)lg[(size_t)t].size();
                    int bi = 0;
                    float bv = nv_row > 0 ? row[0] : -INFINITY;
                    for (int i = 1; i < nv_row; ++i)
                        if (row[i] > bv) { bv = row[i]; bi = i; }
                    vg[t] = bi;
                }
                std::printf("[spec] hostarg win %d pos %d vg %d,%d,%d | max %.3f %.3f %.3f\n", win, pos,
                            vg[0], vg[1], vg[2], lg[0].empty() ? 0.f : *std::max_element(lg[0].begin(), lg[0].end()),
                            T > 1 ? *std::max_element(lg[1].begin(), lg[1].end()) : 0.f,
                            T > 2 && lg.size() > 2 ? *std::max_element(lg[2].begin(), lg[2].end()) : 0.f);
                std::fflush(stdout);
            }
            int j = D;
            int leaf_hit = -1;
            for (int t = 0; t < D; ++t) {
                if (vg[t] != (int)drafts[t]) {
                    if (is_tree && t < tree_B && vg[t] == (int)drafts2[t]) {
                        leaf_hit = C + t;
                    }
                    j = t;
                    break;
                }
            }
            gx::tp2::d4_tree::PathDesc cpath{};
            last_leaf_node = leaf_hit;
            if (leaf_hit >= 0) {
                ++s.tree_leaf_hits;
                a = j + 2;
                tok_new = (int32_t)vg[leaf_hit];
                cpath.a = a;
                for (int q = 0; q <= j; ++q) cpath.idx[q] = (int8_t)q;
                cpath.idx[j + 1] = (int8_t)leaf_hit;
                cpath.leaf_src = leaf_hit;
                dR_last0 = E.c[0].bs.R + (size_t)leaf_hit * (size_t)tp2::kD;
                dR_last1 = E.c[1].bs.R + (size_t)leaf_hit * (size_t)tp2::kD;
            } else {
                a = j + 1;
                tok_new = (int32_t)vg[j];
                cpath.a = a;
                for (int q = 0; q < a; ++q) cpath.idx[q] = (int8_t)q;
                cpath.leaf_src = -1;
                // Wave 2A: zero-copy GPU D2D — tp2_rollback_b never modifies E.c[r].bs.R.
                dR_last0 = E.c[0].bs.R + (size_t)(a - 1) * (size_t)tp2::kD;
                dR_last1 = E.c[1].bs.R + (size_t)(a - 1) * (size_t)tp2::kD;
            }
            const double w_ver = lap();
            s.verify_ms += w_ver;
            if (use_evict_med && ec_live.ready && T >= 2 && T <= tp2::kMaxT) {
                const double obs_v = w_snap + w_ver;
                if (obs_v > 0.5) {
                    ver_ring[T][ver_cnt[T] % 5] = obs_v;
                    ++ver_cnt[T];
                    if (ver_cnt[T] >= 3) {
                        ec_live.verify_ms[T] = evict_med5(ver_ring[T], ver_cnt[T]);
                        for (int q = T + 1; q <= ec_maxT; ++q)
                            if (ec_live.verify_ms[q] < ec_live.verify_ms[q - 1])
                                ec_live.verify_ms[q] = ec_live.verify_ms[q - 1];
                        for (int q = T - 1; q >= 2; --q)
                            if (ec_live.verify_ms[q] > ec_live.verify_ms[q + 1])
                                ec_live.verify_ms[q] = ec_live.verify_ms[q + 1];
                    }
                }
            }
            pool_note_committed(E, a, leaf_hit >= 0 ? cpath.idx : nullptr);
            for (int i = 1; i < a; ++i) {
                const int32_t acc_t = (int32_t)toks[(size_t)cpath.idx[i]];
                out->push_back(acc_t);
                M.ngram.push(acc_t);
            }
            {   // §45.5 + §47.7: commit accepted chain or side-leaf path in 1 launch
                if (leaf_hit >= 0) {
                    if (!run_rollback_tree_fast(E, cpath)) {
                        std::printf("!! spec_decode: tree rollback failed\n");
                        return false;
                    }
                    E.hist.resize((size_t)pos);
                    for (int i = 0; i < a; ++i) E.hist.push_back(toks[(size_t)cpath.idx[i]]);
                } else {
                    if (!run_rollback_fast(E, a, use_graph)) {   // §44.28b: 72 kernels, graph-ready
                        std::printf("!! spec_decode: rollback failed\n");
                        return false;
                    }
                    if (is_tree) {
                        E.hist.resize((size_t)pos);
                        for (int i = 0; i < a; ++i) E.hist.push_back(toks[(size_t)i]);
                    } else {
                        E.hist.resize((size_t)(pos + a));   // the rejected suffix never happened
                    }
                }
                set_pos(E, pos + a);
                const double w_rb = lap();
                s.rollback_ms += w_rb;
                if (use_evict_med && ec_live.ready && w_rb > 0.01) {
                    rb_ring[rb_cnt % 5] = w_rb;
                    ++rb_cnt;
                    if (rb_cnt >= 3) ec_live.rb_ms = evict_med5(rb_ring, rb_cnt);
                }
            }
        }
        s.accepted += a;
        kv_pager_commit_pos(E, pos + a);
        dec_fwd += a;
        if (det_next_b > 0 && dec_fwd == det_next_b && dec_fwd < ngen - 1) {
            pool_adapt_det(E, dec_fwd);
        }

        // Wave 2B: update Caminus-style T=1 cruise streak (only on non-cruise, non-SAM windows).
        if (use_cruise && K_eff > 0 && !in_cruise) {
            if (a >= 2) {
                t1_streak = 0;
                cruise_rem = 0;
            } else if (!sam_used) {
                ++t1_streak;
                if (t1_streak >= 3) {
                    cruise_rem = 6;
                    t1_streak = 0;
                }
            }
        }

        // ---- Wave 2A zero-copy drafter catch-up:
        //      - cell pos-1 (i=0) was ALREADY written with verified (R_{pos-1}, tok_prev) by j=0;
        //      - cells pos .. pos+a-2 (i=1..a-1) use bs.R[i-1] directly via D2D;
        //      - cell pos+a-1 (i=a) is skipped because next window's j=0 immediately computes it;
        //      - when out->size() + 1 >= ngen, tok_new is the final token so skip catch-up entirely.
        if ((int)out->size() + 1 < ngen) {
            if (!j0_ran) {
                if (!mtp_front(E, M, nullptr, tok_prev, pos - 1)) return false;
            }
            for (int i = 1; i < a; ++i) {
                const int prev_node = (i - 1);
                const int cur_node = (last_leaf_node >= 0 && i == a - 1) ? last_leaf_node : i;
                const float* s0 = E.c[0].bs.R + (size_t)prev_node * (size_t)tp2::kD;
                const float* s1 = (gx::ActiveSpec::kTP > 1)
                                      ? (E.c[1].bs.R + (size_t)prev_node * (size_t)tp2::kD)
                                      : nullptr;
                if (!mtp_front_d2d(E, M, s0, s1, (int32_t)toks[(size_t)cur_node], pos - 1 + i))
                    return false;
            }
            if (!mtp_copy_R_d2d(E, M, dR_last0, dR_last1)) return false;
        }
        s.catch_ms += lap();

        pos += a;
        tok = tok_new;
        if (env_win)
            std::printf("[win] win %d pos %d a %d D %d size %zu tok %d\n", win, pos, a, D,
                        out->size(), (int)out->back());
        if (!pool_det_adapt_on()) pool_adapt(E, win);
        s.other_ms += lap();
    }
    pool_det_drain();
    if ((int)out->size() > ngen) out->resize((size_t)ngen);
    if (use_evict_med && ec_live.ready) {
        s.ev_med_on = true;
        s.ev_t1_ms = ec_live.t1_ms;
        s.ev_max_T = ec_maxT;
        for (int T = 2; T <= ec_maxT; ++T) s.ev_ver_ms[T] = ec_live.verify_ms[T];
    }
    if (st) *st = s;
    return true;
}

// One-line scoreboard row for a finished speculative run.
static inline void spec_stats_line(const SpecStats& s, int ntok) {
    const double w = s.win ? (double)s.win : 1.0;
    const double tot = s.draft_ms + s.verify_ms + s.snap_ms + s.rollback_ms + s.catch_ms + s.other_ms;
    const double dec = (double)(ntok > 1 ? ntok - 1 : 1);
    std::printf("  spec: %ld tok in %ld win (t1=%ld sam=%ld cr=%ld) | drafted %.2f/win accepted %.2f/win | "
                "draft %.3f verify %.3f snap %.3f rollback %.3f catch %.3f other %.3f ms/win | "
                "prefill %.1f ms | acc %.1f%% | %.3f ms/tok (%.1f tok/s)\n",
                (long)ntok, s.win, s.t1_wins, s.sam_wins, s.cruise_wins,
                (double)s.drafted / w, (double)s.accepted / w,
                s.draft_ms / w, s.verify_ms / w, s.snap_ms / w, s.rollback_ms / w, s.catch_ms / w,
                s.other_ms / w, s.prefill_ms,
                s.drafted > 0 ? 100.0 * ((double)s.accepted - (double)s.win) / (double)s.drafted : 0.0,
                tot / dec, tot > 0.0 ? dec * 1000.0 / tot : 0.0);
    if (s.tree_wins > 0) {
        std::printf("  treewy: %ld tree win | %ld leaf hits (%.1f%% of tree win)\n",
                    s.tree_wins, s.tree_leaf_hits, 100.0 * (double)s.tree_leaf_hits / (double)s.tree_wins);
    }
    if (s.ev_med_on && s.ev_max_T >= 2) {
        std::printf("  evict-med: t1=%.2f | ver[2..%d]=", s.ev_t1_ms, s.ev_max_T);
        for (int T = 2; T <= s.ev_max_T; ++T) std::printf("%s%.2f", T == 2 ? "" : ",", s.ev_ver_ms[T]);
        std::printf(" ms\n");
    }
}

// Greedy reference for the parity gate: the exact loop `run_eval` runs with --spec 0.
static inline bool spec_greedy(Engine& E, const std::vector<int64_t>& prompt, int ngen,
                               std::vector<int32_t>* out) {
    reset_state(E);
    int pos = 0;
    for (size_t i = 0; i < prompt.size(); ++i, ++pos)
        if (!run_token(E, prompt[i], pos, false, nullptr)) return false;
    for (int k = 0; k < ngen; ++k) {
        if (!pool_det_adapt_on()) pool_adapt(E, k + 1);
        const int nx = pick_tok(E);
        out->push_back((int32_t)nx);
        if (k + 1 == ngen) break;
        if (!run_token(E, nx, pos, false, nullptr)) return false;
        ++pos;
    }
    return true;
}

// Reads `<tag>|<id>,<id>,...` lines (the run_eval format) and diffs greedy vs speculative.
static inline int spec_parity_file(Engine& E, Mtp& M, const char* in_path, int ngen, int K,
                                   float min_p) {
    FILE* f = std::fopen(in_path, "r");
    if (!f) { std::printf("!! parity: cannot open %s\n", in_path); return 2; }
    static char line[1 << 20];
    int ncase = 0, nbad = 0, ndiff_total = 0;
    while (std::fgets(line, sizeof line, f)) {
        char* bar = std::strchr(line, '|');
        if (!bar) continue;
        *bar = 0;
        const std::string tag(line);
        std::vector<int64_t> ids;
        for (char* q = bar + 1; *q;) {
            while (*q == ' ' || *q == ',' || *q == '\t') ++q;
            if (*q == '\n' || *q == '\r' || !*q) break;
            char* e = nullptr;
            const long long v = std::strtoll(q, &e, 10);
            if (e == q) break;
            ids.push_back((int64_t)v);
            q = e;
        }
        if (ids.empty()) continue;
        ++ncase;
        std::vector<int32_t> ref, got;
        SpecStats st;
        if (!spec_greedy(E, ids, ngen, &ref)) { std::printf("!! parity: greedy failed\n"); std::fclose(f); return 2; }
        if (!spec_decode(E, M, ids, ngen, K, min_p, &got, &st)) {
            std::printf("!! parity: speculative failed\n");
            std::fclose(f);
            return 2;
        }
        int diffs = 0;
        const size_t nn = std::min(ref.size(), got.size());
        for (size_t k = 0; k < nn; ++k)
            if (ref[k] != got[k]) {
                if (diffs < 4)
                    std::printf("  parity[%s] id[%zu] greedy %d spec %d\n", tag.c_str(), k, ref[k],
                                got[k]);
                ++diffs;
            }
        diffs += (int)(ref.size() > nn ? ref.size() - nn : 0) + (int)(got.size() > nn ? got.size() - nn : 0);
        ndiff_total += diffs;
        if (diffs) ++nbad;
        std::printf("parity %-10s %3zu tok: %d/%zu diffs | spec %ld win (t1=%ld), %.2f drafted/win, "
                    "%.2f tok/win (draft_acc %.1f%%), draft %.2f verify %.2f rollback %.2f catch %.2f ms/win\n",
                    tag.c_str(), nn, diffs, nn, st.win, st.t1_wins,
                    st.win ? (double)st.drafted / st.win : 0.0,
                    st.win ? (double)st.accepted / st.win : 0.0,
                    st.drafted ? 100.0 * ((double)st.accepted - (double)st.win) / (double)st.drafted : 0.0,
                    st.win ? st.draft_ms / st.win : 0.0, st.win ? st.verify_ms / st.win : 0.0,
                    st.win ? st.rollback_ms / st.win : 0.0, st.win ? st.catch_ms / st.win : 0.0);
        std::fflush(stdout);
    }
    std::fclose(f);
    std::printf("parity: %d cases, %d bad, %d total diffs -> %s\n", ncase, nbad, ndiff_total,
                ndiff_total == 0 ? "PASS" : "FAIL");
    return ndiff_total == 0 ? 0 : 5;
}

}  // namespace mtp
