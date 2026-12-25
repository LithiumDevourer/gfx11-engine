// §44.4 Phase 2A — exact Qwen3.8-Flash-Next (qwen4exp) ops on real Q2_0 weights.
//
// Correctness first: every GEMV runs through the §44.4 `gemv_quant()` reference kernel with FP32
// accumulation, and every elementwise op is written to match the Strata kernels quoted in the doc
// comments (gr.cu HC, fused_gdn.cu, native_qsa/verify.cpp, native_ple_postops.cu). Speed is §44.5's
// problem — the only structural choice made here is one token at a time.
//
// Layout notes that cost time to rediscover:
//   * R is the 10240-wide hyper-connection residual, stream c at [c*2560, (c+1)*2560).
//   * The HC read projects the *concatenated* 4-stream vector: xn (10240, per-stream RMS mean but a
//     10240-wide gamma) -> lo (320) -> gate (10240) -> gated -> mixed (2560, mean over streams).
//   * GDN conv is kernel 4, dilation 1, taps oldest->newest at ssm_conv1d[k + 4*c]; the L2 norm on
//     q,k is `rsqrtf(ss + eps)` over each 128-channel head with NO division by 128, applied to the
//     SILU'd conv output. PLE's conv is the dilation-3 one (9-deep history, taps 0/3/6).
//   * GDN readout is `(S^T q) * 1/sqrt(128)` once, then the gated norm uses `rsqrt(ss/128 + eps)`.
#pragma once

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>

#include "common/ple_cache.hpp"
#include "common/quant_all.hpp"
#include "kernels/gemv_ref.hip"

namespace gx {
namespace q4x {

// ---------------------------------------------------------------- geometry (from the GGUF KV)
constexpr int kNEmbd = 2560;      // embedding_length
constexpr int kHc = 4;            // hyper_connection.count
constexpr int kHcDim = kNEmbd * kHc;   // 10240
constexpr int kHcRank = 320;      // hyper_connection.low_rank
constexpr int kHeadDim = 256;     // key_length / value_length
constexpr int kQHeads = 24;       // attention.head_count
constexpr int kKvHeads = 2;       // attention.head_count_kv
constexpr int kNrot = 64;         // rope.dimension_count
constexpr float kRopeBase = 1e7f; // rope.freq_base
constexpr int kQRot = kQHeads * 2 * kHeadDim;   // 12288 = [q|gate] per head
constexpr int kKvRot = kKvHeads * kHeadDim;     // 512
constexpr int kQkvWidth = 10240;  // GDN: q 2048 | k 2048 | v 6144
constexpr int kSsmQk = 2048;      // 16 q/k heads of 128
constexpr int kSsmV = 6144;       // 48 v heads of 128
constexpr int kSsmGroups = 16;    // ssm.group_count (k heads)
constexpr int kSsmHeads = 48;     // ssm.time_step_rank (v heads)
constexpr int kSsmState = 128;    // ssm.state_size
constexpr int kConvCh = 10240;    // ssm.inner_size == conv width
constexpr int kConvK = 4;         // ssm.conv_kernel
constexpr int kExperts = 512;
constexpr int kTopK = 10;
constexpr int kFfn = 640;         // expert_feed_forward_length
constexpr int kNVocab = 248320;
constexpr float kRmsEps = 1e-6f;
constexpr int kPleHeads = ple::kHeads;      // 16
constexpr int kPleDim = ple::kHeadDim;      // 160
constexpr int kPleD = kHcDim;               // PLE works on the full 10240
constexpr int kPleHist = 9;

#define GXK_CHECK(call)                                                                     \
    do {                                                                                    \
        hipError_t _e = (call);                                                             \
        if (_e != hipSuccess) {                                                             \
            std::fprintf(stderr, "HIP error %s at %s:%d: %s\n", hipGetErrorName(_e),        \
                         __FILE__, __LINE__, hipGetErrorString(_e));                        \
            std::abort();                                                                   \
        }                                                                                   \
    } while (0)

// ---------------------------------------------------------------- elementwise kernels
/// Per-stream RMS normalisation with a full-width gamma: out[i] = x[i] * rsqrt(ss/den + eps) * gamma[i].
/// `gamma == nullptr` and `den == 1` gives the bare L2 norm fused_gdn.cu applies to the conv output.
__global__ void rms_streams_kernel(const float* __restrict__ x, const float* __restrict__ gamma,
                                   float* __restrict__ out, int n, float eps, int den) {
    const int s = blockIdx.x;
    const float* xs = x + (int64_t)s * n;
    float* os = out + (int64_t)s * n;
    float ss = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) ss += xs[i] * xs[i];
    __shared__ float red[32];
    float v = ss;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down(v, off);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = v;
    __syncthreads();
    if (threadIdx.x == 0) {
        float t = 0.0f;
        for (int i = 0; i < (int)(blockDim.x >> 5); ++i) t += red[i];
        red[0] = rsqrtf(t / (float)den + eps);
    }
    __syncthreads();
    const float sc = red[0];
    const int64_t base = (int64_t)s * n;
    for (int i = threadIdx.x; i < n; i += blockDim.x)
        os[i] = gamma ? xs[i] * sc * gamma[base + i] : xs[i] * sc;
}

__global__ void silu_kernel(float* __restrict__ v, int n, float scale) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
        const float t = v[i] * scale;
        v[i] = t / (1.0f + __expf(-t));
    }
}

/// gated[i] = xn[i] * sigmoid(gate[i])  (gr.cu gr_gate_kernel)
__global__ void gated_kernel(const float* __restrict__ xn, const float* __restrict__ gate,
                             float* __restrict__ gated, int n) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x)
        gated[i] = xn[i] * (1.0f / (1.0f + __expf(-gate[i])));
}

/// mixed[d] = (1/hc) * sum_c gated[c*n + d]   (gr.cu gr_mean_kernel)
__global__ void mixed_kernel(const float* __restrict__ gated, float* __restrict__ mixed, int n,
                             int hc) {
    for (int d = blockIdx.x * blockDim.x + threadIdx.x; d < n; d += gridDim.x * blockDim.x) {
        float t = 0.0f;
        for (int c = 0; c < hc; ++c) t += gated[(int64_t)c * n + d];
        mixed[d] = t * (1.0f / (float)hc);
    }
}

/// R[c*n + d] += block_out[d] * 2*sigmoid(inject[c]/hc)   (gr.cu gr_write_kernel)
__global__ void hc_write_kernel(float* __restrict__ R, const float* __restrict__ block_out,
                                const float* __restrict__ inject, int n, int hc) {
    float w[8];
    for (int c = 0; c < hc; ++c) w[c] = 2.0f * (1.0f / (1.0f + __expf(-inject[c] / (float)hc)));
    for (int d = blockIdx.x * blockDim.x + threadIdx.x; d < n; d += gridDim.x * blockDim.x) {
        const float b = block_out[d];
        for (int c = 0; c < hc; ++c) R[(int64_t)c * n + d] += b * w[c];
    }
}

__global__ void axpy_kernel(float* __restrict__ y, const float* __restrict__ x, float a, int n) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x)
        y[i] += a * x[i];
}

/// h = silu(gate_out) * up_out  (the per-expert MLP middle)
__global__ void silu_mul_kernel(float* __restrict__ h, const float* __restrict__ up, int n) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
        const float t = h[i];
        h[i] = (t / (1.0f + __expf(-t))) * up[i];
    }
}

/// moe_out = routed + sigmoid(sh_gate) * shared   (`out = routed + sh_out * sigmoid(dot(x, gate))`)
__global__ void moe_combine_kernel(float* __restrict__ routed, const float* __restrict__ shared,
                                   const float* __restrict__ sh_gate, int n) {
    const float g = 1.0f / (1.0f + __expf(-sh_gate[0]));
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x)
        routed[i] += g * shared[i];
}

// ---------------------------------------------------------------- GDN
/// Causal conv1d (kernel 4, dilation 1) over 10240 channels of the pre-silu qkv, with SiLU applied
/// to the whole conv output before the q|k|v split (fused_gdn.cu gdn_conv_l2_kernel).
/// hist layout: 3 floats per channel, oldest first; w layout: ssm_conv1d as [4, 10240] -> k + 4*c.
__global__ void gdn_conv_kernel(const float* __restrict__ qkv, const float* __restrict__ w,
                                float* __restrict__ hist, float* __restrict__ y, int nch) {
    for (int c = blockIdx.x * blockDim.x + threadIdx.x; c < nch; c += gridDim.x * blockDim.x) {
        const float v0 = hist[(int64_t)c * 3 + 0];
        const float v1 = hist[(int64_t)c * 3 + 1];
        const float v2 = hist[(int64_t)c * 3 + 2];
        const float x = qkv[c];
        const float s = v0 * w[c * 4 + 0] + v1 * w[c * 4 + 1] + v2 * w[c * 4 + 2] +
                        x * w[c * 4 + 3];
        hist[(int64_t)c * 3 + 0] = v1;
        hist[(int64_t)c * 3 + 1] = v2;
        hist[(int64_t)c * 3 + 2] = x;
        y[c] = s;
    }
}

/// beta = sigmoid(ssm_beta @ x);  gate = ssm_a * softplus(ssm_alpha @ x + ssm_dt.bias)
__global__ void gdn_ab_kernel(const float* __restrict__ beta_raw, const float* __restrict__ alpha_raw,
                              const float* __restrict__ dt, const float* __restrict__ a,
                              float* __restrict__ beta, float* __restrict__ gate, int nh) {
    const int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= nh) return;
    beta[r] = 1.0f / (1.0f + __expf(-beta_raw[r]));
    const float v = alpha_raw[r] + dt[r];
    const float sp = v > 20.0f ? v : __logf(1.0f + __expf(v));
    gate[r] = sp * a[r];
}

/// The gated delta rule, one block per v-head:  S[i][col] with i = key dim (row of qh), col = value.
///   kv[col] = sum_i S[i][col] k[i]
///   delta[col] = (v[col] - exp(g) * kv[col]) * beta
///   S[i][col] = exp(g) * S[i][col] + k[i] * delta[col]
///   o[col] = (sum_i S[i][col] q[i]) / sqrt(128)
__global__ void gdn_step_kernel(const float* __restrict__ q, const float* __restrict__ k,
                                const float* __restrict__ v, const float* __restrict__ beta,
                                const float* __restrict__ gate, float* __restrict__ state,
                                float* __restrict__ o, int h_v, int h_k, int S) {
    const int head = blockIdx.x;
    const int col = threadIdx.x;
    const int qh = head % h_k;
    const float* sk = k + (int64_t)qh * S;
    const float* sq = q + (int64_t)qh * S;   // 16 q-heads feed 48 v-heads: the group repeats 3x
    const float g = __expf(gate[head]);
    float* base = state + (int64_t)head * S + col;   // (i*h_v + head)*S + col, stride h_v*S
    const int64_t stride = (int64_t)h_v * S;

    float kv = 0.0f;
    for (int i = 0; i < S; ++i) kv += base[(int64_t)i * stride] * sk[i];
    const float delta = (v[(int64_t)head * S + col] - g * kv) * beta[head];
    float acc = 0.0f;
    for (int i = 0; i < S; ++i) {
        const int64_t idx = (int64_t)i * stride;
        const float s = base[idx] * g + sk[i] * delta;
        base[idx] = s;
        acc += s * sq[i];
    }
    o[(int64_t)head * S + col] = acc * rsqrtf((float)S);
}

/// Gated per-head RMSNorm: y = o*rsqrt(mean(o^2)+eps)*gamma*sigmoid(z)  (SILU=false path)
__global__ void gdn_norm_kernel(const float* __restrict__ o, const float* __restrict__ z,
                                const float* __restrict__ gamma, float* __restrict__ y, int nh,
                                int S, float eps) {
    const int head = blockIdx.x;
    const float* op = o + (int64_t)head * S;
    float ss = 0.0f;
    for (int i = threadIdx.x; i < S; i += blockDim.x) ss += op[i] * op[i];
    __shared__ float red[32];
    float v = ss;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down(v, off);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = v;
    __syncthreads();
    if (threadIdx.x == 0) {
        float t = 0.0f;
        for (int i = 0; i < (int)(blockDim.x >> 5); ++i) t += red[i];
        red[0] = rsqrtf(t / (float)S + eps);
    }
    __syncthreads();
    const float sc = red[0];
    for (int i = threadIdx.x; i < S; i += blockDim.x) {
        const float zz = z[(int64_t)head * S + i];
        y[(int64_t)head * S + i] = op[i] * sc * gamma[i] * (1.0f / (1.0f + __expf(-zz)));
    }
}

// ---------------------------------------------------------------- QSA
/// Per-head RMSNorm followed by NEOX RoPE on the first `nrot` dims of each head.
/// RoPE pairs are (i, i + nrot/2) with theta_i = pos * powf(base, -2i/nrot)  (qsa.cu / rope_neox).
__global__ void norm_rope_kernel(float* __restrict__ x, const float* __restrict__ gamma, int hd,
                                 int nrot, int pos, float base, float eps) {
    const int head = blockIdx.x;
    float* xp = x + (int64_t)head * hd;
    float ss = 0.0f;
    for (int i = threadIdx.x; i < hd; i += blockDim.x) ss += xp[i] * xp[i];
    __shared__ float red[32];
    float v = ss;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down(v, off);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = v;
    __syncthreads();
    if (threadIdx.x == 0) {
        float t = 0.0f;
        for (int i = 0; i < (int)(blockDim.x >> 5); ++i) t += red[i];
        red[0] = rsqrtf(t / (float)hd + eps);
    }
    __syncthreads();
    const float sc = red[0];
    for (int i = threadIdx.x; i < hd; i += blockDim.x) xp[i] = xp[i] * sc * gamma[i];
    __syncthreads();
    const int half = nrot >> 1;
    if (threadIdx.x < half) {
        const int i = threadIdx.x;
        const float th = (float)pos * powf(base, -2.0f * (float)i / (float)nrot);
        const float c = cosf(th), s = sinf(th);
        const float a = xp[i], b = xp[i + half];
        xp[i] = a * c - b * s;
        xp[i + half] = a * s + b * c;
    }
}

/// Split the 12288-wide [q|gate] per head into a dense q buffer and a gate buffer.
__global__ void qsa_split_q_gate_kernel(const float* __restrict__ qfull,
                                        float* __restrict__ q, float* __restrict__ gate, int nh,
                                        int hd) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < nh * hd; i += gridDim.x * blockDim.x) {
        const int h = i / hd, d = i % hd;
        q[i] = qfull[(int64_t)h * 2 * hd + d];
        gate[i] = qfull[(int64_t)h * 2 * hd + hd + d];
    }
}

/// k/v (fp16) append at `pos`.
__global__ void kv_append_kernel(__half* __restrict__ kc, __half* __restrict__ vc,
                                 const float* __restrict__ k, const float* __restrict__ v,
                                 int pos, int nkv, int hd, int maxpos) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= nkv * hd) return;
    const int h = i / hd, d = i % hd;
    const int64_t at = ((int64_t)h * maxpos + pos) * hd + d;
    kc[at] = __float2half_rn(k[i]);
    vc[at] = __float2half_rn(v[i]);
}

/// Causal attention over the cached 0..pos for one q head, then the sigmoid output gate.
/// scale = 1/sqrt(hd) = 1/16 for hd = 256.
__global__ void qsa_attn_kernel(const float* __restrict__ q, const __half* __restrict__ kc,
                                const __half* __restrict__ vc, const float* __restrict__ gate,
                                float* __restrict__ o, int pos, int nkv, int hd, int maxpos,
                                float scale) {
    extern __shared__ float sh[];
    float* sc = sh;              // [maxpos]
    float* qs = sh + 512;        // [hd]
    const int head = blockIdx.x;
    const float* qp = q + (int64_t)head * hd;
    for (int d = threadIdx.x; d < hd; d += blockDim.x) qs[d] = qp[d];
    __syncthreads();
    const int kv_head = (int)((int64_t)head * nkv / gridDim.x);
    for (int t = 0; t <= pos; ++t) {
        const __half* krow = kc + (((int64_t)kv_head * maxpos + t) * hd);
        float part = 0.0f;
        for (int d = threadIdx.x; d < hd; d += blockDim.x) part += qs[d] * __half2float(krow[d]);
        float v = part;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) v += __shfl_down(v, off);
        __shared__ float partial[32];
        if ((threadIdx.x & 31) == 0) partial[threadIdx.x >> 5] = v;
        __syncthreads();
        if (threadIdx.x == 0) {
            float s = 0.0f;
            for (int i = 0; i < (int)(blockDim.x >> 5); ++i) s += partial[i];
            sc[t] = s * scale;
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        float mx = -INFINITY;
        for (int t = 0; t <= pos; ++t) mx = fmaxf(mx, sc[t]);
        float sum = 0.0f;
        for (int t = 0; t <= pos; ++t) {
            sc[t] = __expf(sc[t] - mx);
            sum += sc[t];
        }
        const float inv = 1.0f / sum;
        for (int t = 0; t <= pos; ++t) sc[t] *= inv;
    }
    __syncthreads();
    for (int d = threadIdx.x; d < hd; d += blockDim.x) {
        float acc = 0.0f;
        for (int t = 0; t <= pos; ++t)
            acc += sc[t] * __half2float(vc[(((int64_t)kv_head * maxpos + t) * hd) + d]);
        o[(int64_t)head * hd + d] = acc * (1.0f / (1.0f + __expf(-gate[(int64_t)head * hd + d])));
    }
}

// ---------------------------------------------------------------- PLE (layer 1 only)
/// score[c] = sum_d key[c*n+d] * query[c*n+d] / sqrt(n)  (per stream, before the warped gate)
__global__ void ple_score_kernel(const float* __restrict__ key, const float* __restrict__ query,
                                 float* __restrict__ out, int n) {
    const int c = blockIdx.x;
    const float* kp = key + (int64_t)c * n;
    const float* qp = query + (int64_t)c * n;
    float ss = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) ss += kp[i] * qp[i];
    float v = ss;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down(v, off);
    __shared__ float red[32];
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = v;
    __syncthreads();
    if (threadIdx.x == 0) {
        float t = 0.0f;
        for (int i = 0; i < (int)(blockDim.x >> 5); ++i) t += red[i];
        out[c] = t * rsqrtf((float)n);
    }
}

inline void ple_score(const float* key, const float* query, float* out, int n, int nstream,
                      hipStream_t st = 0) {
    ple_score_kernel<<<nstream, 256, 0, st>>>(key, query, out, n);
}

/// gate[s] = sigmoid(sign(ss) * sqrt(max(|ss|, 1e-6))) for the 4 stream scalars.
__global__ void ple_gate_kernel(const float* __restrict__ score, float* __restrict__ g, int hc) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= hc) return;
    const float s = score[c];
    const float mag = sqrtf(fmaxf(fabsf(s), 1e-6f));
    const float sign = (float)((s > 0.0f) - (s < 0.0f));
    g[c] = 1.0f / (1.0f + __expf(-(sign * mag)));
}

/// gated[i] = value[i % n] * gate[i / n]   (native_ple_postops broadcast_kernel)
__global__ void ple_broadcast_kernel(const float* __restrict__ value, const float* __restrict__ g,
                                     float* __restrict__ gated, int n, int hc) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n * hc; i += gridDim.x * blockDim.x)
        gated[i] = value[i % n] * g[i / n];
}

/// dilation-3 conv over the 9-deep `normalized` history + the residual add:
///   conv[c] = silu(sum_k w[k + 4c] * frame[k]), frame = {hist[0], hist[3], hist[6], normalized[c]}
///   result[c] = hidden[c] + gated[c] + conv[c]
__global__ void ple_conv_kernel(const float* __restrict__ normalized, const __half* __restrict__ w,
                                float* __restrict__ hist, const float* __restrict__ hidden,
                                const float* __restrict__ gated, float* __restrict__ result,
                                int nch) {
    for (int c = blockIdx.x * blockDim.x + threadIdx.x; c < nch; c += gridDim.x * blockDim.x) {
        float* h = hist + (int64_t)c * kPleHist;
        const float f0 = h[0], f1 = h[3], f2 = h[6];
        const float cur = normalized[c];
        const float s = f0 * __half2float(w[c * 4 + 0]) + f1 * __half2float(w[c * 4 + 1]) +
                        f2 * __half2float(w[c * 4 + 2]) + cur * __half2float(w[c * 4 + 3]);
        // advance the ring: h[r] = h[r+1], h[8] = current normalized
        for (int r = 0; r < kPleHist - 1; ++r) h[r] = h[r + 1];
        h[kPleHist - 1] = cur;
        const float act = s / (1.0f + __expf(-s));
        result[c] = hidden[c] + gated[c] + act;
    }
}

// ---------------------------------------------------------------- Q8_K activation image
/// Requantise a 2560-wide activation in place into the Q8_K image the oracle's head GEMV uses:
/// per 256-element block `iscale = -128/max`, `q = round(iscale*x)` clamped to [-128,127], and the
/// value fed to the dot is `q / iscale` (i.e. `q * d` with `d = 1/iscale`).
__global__ void q8k_roundtrip_kernel(float* __restrict__ x, int64_t n) {
    const int64_t b = blockIdx.x;
    float* xb = x + b * 256;
    __shared__ float sh[256];
    __shared__ float sh_max;
    const int t = threadIdx.x;
    sh[t] = xb[t];
    __syncthreads();
    if (t == 0) {
        float mx = 0.0f, amax = 0.0f;
        for (int i = 0; i < 256; ++i)
            if (fabsf(sh[i]) > amax) {
                amax = fabsf(sh[i]);
                mx = sh[i];
            }
        sh_max = mx;
    }
    __syncthreads();
    const float mx = sh_max;
    if (mx == 0.0f) return;
    const float iscale = -128.0f / mx;
    int q = (int)roundf(iscale * sh[t]);
    if (q > 127) q = 127;
    if (q < -128) q = -128;
    xb[t] = (float)q / iscale;
}

// ---------------------------------------------------------------- host-side helpers
inline void rms_streams(const float* x, const float* gamma, float* out, int n, int nstream,
                        float eps, int den, hipStream_t st = 0) {
    rms_streams_kernel<<<nstream, 256, 0, st>>>(x, gamma, out, n, eps, den);
}

inline void silu(float* v, int n, float scale, hipStream_t st = 0) {
    silu_kernel<<<64, 256, 0, st>>>(v, n, scale);
}

/// Σ|dequant(row)·x| style scalar dot of a 1-D tensor (used for ffn_gate_inp_shexp).
inline void dot1(uint32_t type, const void* W, const float* x, float* y, int64_t K,
                 hipStream_t st = 0) {
    gemv_quant(type, W, x, y, 1, K, 0, st);
}

/// Rewrite an activation vector into the Q8_K image the oracle's final head consumes.
inline void q8k_roundtrip(float* x, int64_t n, hipStream_t st = 0) {
    q8k_roundtrip_kernel<<<(unsigned)(n / 256), 256, 0, st>>>(x, n);
}

}  // namespace q4x
}  // namespace gx
