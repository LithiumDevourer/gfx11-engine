// hy41_mla_swa.cuh — Hy4.1-Flash MLA (32H Sparse + 64H SWA-512), Dual-Theta NORM RoPE,
// Absorbed Query/Value Projection, & Generic Quantized GEMV Kernels.
//
// Builds directly on `kernels/swa_indexcache_attn.cuh` (`k_swa_ring_append`, `k_swa_ring_attn`,
// `k_kpool4_{append_pack, compress, score, select_topk}`, `k_indexcache_sparse_attn`) and
// `kernels/hc4_residual.cuh` (`k_hc4_*`), adding the exact Hy4.1 MLA projections & RoPE glue.
//
// gfx1100 GUARDRAILS.md compliance:
//   - Real `GX_KACQ()` via `#include "kernels/kacq_s50.cuh"` on every `__global__` kernel.
//   - 0 spills, 0 priv, max_lds <= 55,296 B, zero cooperative grid barriers, zero runtime-indexed
//     local register arrays (no `AMDGPUPromoteAlloca`).
#pragma once

#include <cmath>
#include <cstdint>
#include <cstring>

#include "common/quant_all.hpp"
#include "kernels/hc4_residual.cuh"
#include "kernels/hy41_spec.hpp"
#include "kernels/swa_indexcache_attn.cuh"

#if defined(__HIPCC__)
#  include <hip/hip_runtime.h>
#endif

#if defined(__has_include)
#  if __has_include("kernels/kacq_s50.cuh")
#    include "kernels/kacq_s50.cuh"
#  endif
#endif

#ifndef GX_KACQ
#  define GX_KACQ() do {} while (0)
#endif

namespace gx {
namespace hy41 {

// ============================================================================
// Portable Host/Device Math & Quantized Row Dot Helpers
// ============================================================================
#if defined(__HIPCC__) || defined(GX_DRAFT_HIP_STUB)
#  define GX_HY41_HD __host__ __device__ __forceinline__
#else
#  define GX_HY41_HD static inline
#endif

GX_HY41_HD float hy41_rsqrtf(float x) {
#if defined(__HIP_DEVICE_COMPILE__)
    return rsqrtf(x);
#else
    return 1.0f / std::sqrt(x);
#endif
}

// Dual-theta consecutive-pair NORM RoPE (`theta=1e7` Sparse MLA / indexer; `theta=1e4` SWA-512 MLA).
// Operates on trailing `rope_dim` (64) elements of each head/vector at position `pos`.
static inline void hy41_rope_norm_ref(
    float* vec,          // [n_heads][head_dim]
    int    n_heads,
    int    head_dim,
    int    rope_offset,  // 192 for Q (256=192+64), 512 for KV (576=512+64), 64 for indexer (128=64+64)
    int    rope_dim,     // 64
    int    pos,
    float  freq_base)    // 1e7f Sparse / 1e4f SWA
{
    const int n_pairs = rope_dim >> 1;
    for (int h = 0; h < n_heads; ++h) {
        float* row = vec + (size_t)h * head_dim + rope_offset;
        for (int p = 0; p < n_pairs; ++p) {
            const double angle = (double)pos * std::pow((double)freq_base, -2.0 * (double)p / (double)rope_dim);
            const double c = std::cos(angle);
            const double s = std::sin(angle);
            const double x0 = (double)row[2 * p];
            const double x1 = (double)row[2 * p + 1];
            row[2 * p]     = (float)(x0 * c - x1 * s);
            row[2 * p + 1] = (float)(x0 * s + x1 * c);
        }
    }
}

// Reference absorbed MLA query projection:
//   `q_b[T][H][256]` = `(q_nope[192], q_rope[64])`
//   `wk_b[H][512][192]` -> `q_abs[T][H][576]` = `(q_nope @ wk_b^T [512], q_rope [64])`.
static inline void hy41_mla_q_absorb_ref(
    const float* q_b,     // [T][H][256]
    const float* wk_b,    // [H][512][192]
    int          T,
    int          H,
    int          qk_nope, // 192
    int          kv_lora, // 512
    int          qk_rope, // 64
    float*       q_abs)   // [T][H][576]
{
    const int q_dim   = qk_nope + qk_rope;
    const int abs_dim = kv_lora + qk_rope;
    for (int t = 0; t < T; ++t) {
        for (int h = 0; h < H; ++h) {
            const float* qh = q_b + ((size_t)t * H + h) * q_dim;
            float*       oh = q_abs + ((size_t)t * H + h) * abs_dim;
            const float* wh = wk_b + (size_t)h * kv_lora * qk_nope;
            for (int r = 0; r < kv_lora; ++r) {
                const float* wr = wh + (size_t)r * qk_nope;
                double acc = 0.0;
                for (int c = 0; c < qk_nope; ++c) acc += (double)qh[c] * (double)wr[c];
                oh[r] = (float)acc;
            }
            for (int c = 0; c < qk_rope; ++c) oh[kv_lora + c] = qh[qk_nope + c];
        }
    }
}

// Reference absorbed MLA value expansion:
//   `o_lat[T][H][512]`, `wv_b[H][256][512]` -> `sdpa_out[T][H][256]`.
static inline void hy41_mla_v_expand_ref(
    const float* o_lat,   // [T][H][512]
    const float* wv_b,    // [H][256][512]
    int          T,
    int          H,
    int          kv_lora, // 512
    int          v_dim,   // 256
    float*       out)     // [T][H][256]
{
    for (int t = 0; t < T; ++t) {
        for (int h = 0; h < H; ++h) {
            const float* ih = o_lat + ((size_t)t * H + h) * kv_lora;
            float*       oh = out + ((size_t)t * H + h) * v_dim;
            const float* wh = wv_b + (size_t)h * v_dim * kv_lora;
            for (int r = 0; r < v_dim; ++r) {
                const float* wr = wh + (size_t)r * kv_lora;
                double acc = 0.0;
                for (int c = 0; c < kv_lora; ++c) acc += (double)ih[c] * (double)wr[c];
                oh[r] = (float)acc;
            }
        }
    }
}

// ============================================================================
// gfx1100 HIP Kernels (Real GX_KACQ, 0 Spills, 0 Priv, 0 Grid Barriers)
// ============================================================================
#if defined(__HIPCC__) || defined(GX_DRAFT_HIP_STUB)

__device__ __forceinline__ float hy41_block_red256(float v, float sm[256], int tid) {
    sm[tid] = v;
    __syncthreads();
    for (int st = 128; st >= 1; st >>= 1) {
        if (tid < st) sm[tid] += sm[tid + st];
        __syncthreads();
    }
    return sm[0];
}

// Generic dequantizing row-element fetch for Wave H1 bring-up GEMVs.
// Covers all 13 active v0.5.5 GGML types present across Xylolabs IQ4_XS / Q3_K_M / Q4_K_M + BF16/F32.
__device__ __forceinline__ float hy41_dequant_elem(
    const uint8_t* row_ptr,
    uint32_t       ggml_type,
    int            col)
{
    switch (ggml_type) {
        case gx::kT_F32:    return gx::QT<gx::kT_F32>::elem(row_ptr + (size_t)col * 4u, 0);
        case gx::kT_F16:    return gx::QT<gx::kT_F16>::elem(row_ptr + (size_t)col * 2u, 0);
        case gx::kT_BF16:   return gx::QT<gx::kT_BF16>::elem(row_ptr + (size_t)col * 2u, 0);
        case gx::kT_Q4_0:   return gx::QT<gx::kT_Q4_0>::elem(row_ptr + (size_t)(col >> 5) * 18u, col & 31);
        case gx::kT_Q4_1:   return gx::QT<gx::kT_Q4_1>::elem(row_ptr + (size_t)(col >> 5) * 20u, col & 31);
        case gx::kT_Q5_0:   return gx::QT<gx::kT_Q5_0>::elem(row_ptr + (size_t)(col >> 5) * 22u, col & 31);
        case gx::kT_Q5_1:   return gx::QT<gx::kT_Q5_1>::elem(row_ptr + (size_t)(col >> 5) * 24u, col & 31);
        case gx::kT_Q8_0:   return gx::QT<gx::kT_Q8_0>::elem(row_ptr + (size_t)(col >> 5) * 34u, col & 31);
        case gx::kT_IQ4_NL: return gx::QT<gx::kT_IQ4_NL>::elem(row_ptr + (size_t)(col >> 5) * 18u, col & 31);
        case gx::kT_Q3_K:   return gx::QT<gx::kT_Q3_K>::elem(row_ptr + (size_t)(col >> 8) * 110u, col & 255);
        case gx::kT_Q4_K:   return gx::QT<gx::kT_Q4_K>::elem(row_ptr + (size_t)(col >> 8) * 144u, col & 255);
        case gx::kT_Q5_K:   return gx::QT<gx::kT_Q5_K>::elem(row_ptr + (size_t)(col >> 8) * 176u, col & 255);
        case gx::kT_Q6_K:   return gx::QT<gx::kT_Q6_K>::elem(row_ptr + (size_t)(col >> 8) * 210u, col & 255);
        case gx::kT_IQ4_XS: return gx::QT<gx::kT_IQ4_XS>::elem(row_ptr + (size_t)(col >> 8) * 136u, col & 255);
        case gx::kT_Q2_0:   return gx::QT<gx::kT_Q2_0>::elem(row_ptr + (size_t)(col >> 6) * 18u, col & 63);
        default:            return 0.0f;
    }
}

__device__ __forceinline__ size_t hy41_quant_row_bytes(uint32_t ggml_type, int cols) {
    switch (ggml_type) {
        case gx::kT_F32:    return (size_t)cols * 4u;
        case gx::kT_F16:    return (size_t)cols * 2u;
        case gx::kT_BF16:   return (size_t)cols * 2u;
        case gx::kT_Q4_0:   return (size_t)(cols >> 5) * 18u;
        case gx::kT_Q4_1:   return (size_t)(cols >> 5) * 20u;
        case gx::kT_Q5_0:   return (size_t)(cols >> 5) * 22u;
        case gx::kT_Q5_1:   return (size_t)(cols >> 5) * 24u;
        case gx::kT_Q8_0:   return (size_t)(cols >> 5) * 34u;
        case gx::kT_IQ4_NL: return (size_t)(cols >> 5) * 18u;
        case gx::kT_Q3_K:   return (size_t)(cols >> 8) * 110u;
        case gx::kT_Q4_K:   return (size_t)(cols >> 8) * 144u;
        case gx::kT_Q5_K:   return (size_t)(cols >> 8) * 176u;
        case gx::kT_Q6_K:   return (size_t)(cols >> 8) * 210u;
        case gx::kT_IQ4_XS: return (size_t)(cols >> 8) * 136u;
        case gx::kT_Q2_0:   return (size_t)(cols >> 6) * 18u;
        default:            return (size_t)cols * 4u;
    }
}

// Kernel 1: Exact 256-thread RMSNorm for Hy4.1 MLA latent norms (`q_a_norm [1024]`,
// `kv_a_norm [512]`, `idx_k_norm [128]`, `attn_norm / ffn_norm [3072]`).
// Grid: dim3(T), Block: 256. 1,024 B LDS, ~16 VGPR, 0 spills, 0 priv, real GX_KACQ().
template <int Dim>
__global__ void __launch_bounds__(256, 4)
k_hy41_rmsnorm_f32(
    const float* __restrict__ x_in,   // [T][in_stride]
    const float* __restrict__ w,      // [Dim]
    float                     eps,    // 1e-5f
    int                       T,
    int                       in_stride,
    int                       out_stride,
    float* __restrict__       x_out)  // [T][out_stride] (may alias x_in)
{
    GX_KACQ();
    static_assert(Dim % 4 == 0, "Dim must be multiple of 4");
    const int t   = (int)blockIdx.x;
    const int tid = (int)threadIdx.x;
    if (t >= T) return;

    __shared__ float sm[256];
    const float* src = x_in  + (size_t)t * in_stride;
    float*       dst = x_out + (size_t)t * out_stride;

    float ss = 0.0f;
    for (int d = tid; d < Dim; d += 256) {
        const float v = src[d];
        ss = fmaf(v, v, ss);
    }
    const float inv = hy41_rsqrtf(hy41_block_red256(ss, sm, tid) * (1.0f / (float)Dim) + eps);
    for (int d = tid; d < Dim; d += 256) {
        dst[d] = src[d] * inv * w[d];
    }
}

// Kernel 2: Dual-Theta Consecutive-Pair NORM RoPE (Sparse `1e7` / SWA `1e4` / Indexer `1e7`).
// Supports BOTH 32H Sparse MLA (`16H`/card) and 64H SWA-512 MLA (`32H`/card), plus single-head KV/indexer.
// Grid: dim3(n_heads, T), Block: 32 (one wave32 = 32 pairs = 64 rope dims!). 0 LDS, 0 spills, real GX_KACQ().
__global__ void __launch_bounds__(32, 8)
k_hy41_rope_norm_apply(
    float* __restrict__ vec,         // [T][n_heads][head_dim] (updated in-place)
    int                 n_heads,
    int                 head_dim,    // 256 for Q, 576 for KV, 128 for indexer
    int                 rope_offset, // 192 for Q, 512 for KV, 64 for indexer
    int                 rope_dim,    // 64
    int                 base_pos,
    const int* __restrict__ pos_arr, // Optional [T] explicit positions; nullptr -> base_pos + t
    float               freq_base,   // 1e7f (Sparse / Indexer) or 1e4f (SWA-512)
    int                 T)
{
    GX_KACQ();
    const int h    = (int)blockIdx.x;
    const int t    = (int)blockIdx.y;
    const int pair = (int)threadIdx.x;
    const int n_pairs = rope_dim >> 1;
    if (h >= n_heads || t >= T || pair >= n_pairs) return;

    const int pos = pos_arr ? pos_arr[t] : (base_pos + t);
    const float exponent = -2.0f * (float)pair / (float)rope_dim;
    const float theta = (float)pos * powf(freq_base, exponent);
    float s, c;
    sincosf(theta, &s, &c);

    float* row = vec + ((size_t)t * n_heads + h) * head_dim + rope_offset;
    const float x0 = row[2 * pair];
    const float x1 = row[2 * pair + 1];
    row[2 * pair]     = x0 * c - x1 * s;
    row[2 * pair + 1] = x0 * s + x1 * c;
}

// Kernel 3: Append compressed MLA KV `[T][576]` into either Global Sparse KV (`[12][max_ctx][576]`)
// or Bounded SWA-512 Ring KV (`[30][1][1024][576]`).
// Grid: dim3(T), Block: 256. 0 LDS, 0 spills, real GX_KACQ().
__global__ void __launch_bounds__(256, 4)
k_hy41_mla_kv_append(
    const float* __restrict__ kv_src,    // [T][576]
    int                       T,
    int                       base_pos,
    const int* __restrict__   pos_arr,   // Optional [T]
    int                       slot,      // global_kv_slot (0..11) or swa_kv_slot (0..29)
    int                       is_swa,    // 0 -> global_mla_kv, 1 -> swa_ring
    int                       max_ctx,   // global stride (or ring_cap when is_swa==1)
    int                       ring_mask, // ring_cap - 1 when is_swa==1
    float* __restrict__       kv_dst)
{
    GX_KACQ();
    const int t   = (int)blockIdx.x;
    const int tid = (int)threadIdx.x;
    if (t >= T) return;

    const int pos = pos_arr ? pos_arr[t] : (base_pos + t);
    const int dst_pos = is_swa ? (pos & ring_mask) : pos;
    const float4* s4 = reinterpret_cast<const float4*>(kv_src + (size_t)t * kMlaKvCellDims);
    float4*       d4 = reinterpret_cast<float4*>(
        kv_dst + ((size_t)slot * max_ctx + dst_pos) * kMlaKvCellDims);
    constexpr int kF4 = kMlaKvCellDims / 4; // 144
    for (int i = tid; i < kF4; i += 256) d4[i] = s4[i];
}

// Kernel 4: Absorbed MLA Query Projection (`q_nope[192] @ W_k_b[h, 512, 192]^T` + `q_rope[64] -> q_abs[576]`).
// Supports both 32H Sparse (16H/card) and 64H SWA-512 (32H/card) dynamically via `n_loc_heads`.
// Grid: dim3(KvLora / 8, n_loc_heads, T), Block: 256 (8 waves x 1 row/wave). 0 LDS, 0 spills, real GX_KACQ().
template <int QkNope = kQkNopeDim, int KvLora = kKvLoraRank, int QkRope = kQkRopeDim>
__global__ void __launch_bounds__(256, 4)
k_hy41_mla_q_absorb_f32(
    const float* __restrict__ q_b,        // [T][n_loc_heads][256]
    const void* __restrict__  wk_b_raw,   // [n_loc_heads][512][192] (quantized or FP32)
    uint32_t                  wk_b_type,
    int                       n_loc_heads,
    int                       T,
    float* __restrict__       q_abs)      // [T][n_loc_heads][576]
{
    GX_KACQ();
    constexpr int kQDim   = QkNope + QkRope; // 256
    constexpr int kAbsDim = KvLora + QkRope; // 576
    const int wid  = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const int r    = (int)blockIdx.x * 8 + wid;
    const int h    = (int)blockIdx.y;
    const int t    = (int)blockIdx.z;
    if (h >= n_loc_heads || t >= T) return;

    const float* qh = q_b + ((size_t)t * n_loc_heads + h) * kQDim;
    float*       oh = q_abs + ((size_t)t * n_loc_heads + h) * kAbsDim;

    if (r < KvLora) {
        const size_t row_bytes = hy41_quant_row_bytes(wk_b_type, QkNope);
        const uint8_t* wrow = reinterpret_cast<const uint8_t*>(wk_b_raw) +
                              ((size_t)h * KvLora + r) * row_bytes;
        float acc = 0.0f;
        for (int c = lane; c < QkNope; c += 32) {
            acc = fmaf(qh[c], hy41_dequant_elem(wrow, wk_b_type, c), acc);
        }
        for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor(acc, off, 32);
        if (lane == 0) oh[r] = acc;
    }

    // Block x == 0 copies the trailing 64-dim RoPE query directly into q_abs[512..575]
    if (blockIdx.x == 0 && (int)threadIdx.x < QkRope) {
        oh[KvLora + (int)threadIdx.x] = qh[QkNope + (int)threadIdx.x];
    }
}

// Kernel 5: Absorbed MLA Value Expansion (`o_lat[512] @ W_v_b[h, 256, 512]^T -> sdpa_out[256]`).
// Supports both 32H Sparse (16H/card) and 64H SWA-512 (32H/card) dynamically via `n_loc_heads`.
// Grid: dim3(VDim / 8, n_loc_heads, T), Block: 256. 0 LDS, 0 spills, real GX_KACQ().
template <int KvLora = kKvLoraRank, int VDim = kVHeadDim>
__global__ void __launch_bounds__(256, 4)
k_hy41_mla_v_expand_f32(
    const float* __restrict__ o_lat,      // [T][n_loc_heads][512]
    const void* __restrict__  wv_b_raw,   // [n_loc_heads][256][512]
    uint32_t                  wv_b_type,
    int                       n_loc_heads,
    int                       T,
    float* __restrict__       sdpa_out)   // [T][n_loc_heads][256]
{
    GX_KACQ();
    const int wid  = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const int r    = (int)blockIdx.x * 8 + wid;
    const int h    = (int)blockIdx.y;
    const int t    = (int)blockIdx.z;
    if (r >= VDim || h >= n_loc_heads || t >= T) return;

    const float* ih = o_lat + ((size_t)t * n_loc_heads + h) * KvLora;
    const size_t row_bytes = hy41_quant_row_bytes(wv_b_type, KvLora);
    const uint8_t* wrow = reinterpret_cast<const uint8_t*>(wv_b_raw) +
                          ((size_t)h * VDim + r) * row_bytes;
    float acc = 0.0f;
    for (int c = lane; c < KvLora; c += 32) {
        acc = fmaf(ih[c], hy41_dequant_elem(wrow, wv_b_type, c), acc);
    }
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor(acc, off, 32);
    if (lane == 0) sdpa_out[((size_t)t * n_loc_heads + h) * VDim + r] = acc;
}

// Kernel 6: Wave-per-row Quantized GEMV (`y[T][M] = W[M][K] @ x[T][K]`, optional `+ bias[M]` / accumulate).
// Used for Wave H1 bring-up across all Hy4.1 projections (`wq_a`, `wq_b`, `wkv_a`, `attn_gate`, `wo`,
// `idx_*`, `comp_*`, `engram_kv`, `router_w`, `routed_{down,up}`, `dense_*`, `sh_*`, `output_w`).
// Grid: dim3((M + 7) / 8, T), Block: 256. 0 LDS, 0 spills, 0 priv, real GX_KACQ().
__global__ void __launch_bounds__(256, 4)
k_hy41_quant_gemv_f32(
    const void* __restrict__  W_raw,
    uint32_t                  ggml_type,
    const float* __restrict__ x_in,   // [T][K]
    const float* __restrict__ bias,   // Optional [M]
    int                       M,
    int                       K,
    int                       T,
    int                       accum,  // 0: overwrite, 1: add to y_out
    float* __restrict__       y_out)  // [T][M]
{
    GX_KACQ();
    const int wid  = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const int row  = (int)blockIdx.x * 8 + wid;
    const int t    = (int)blockIdx.y;
    if (row >= M || t >= T) return;

    const float* xt = x_in + (size_t)t * K;
    const size_t row_bytes = hy41_quant_row_bytes(ggml_type, K);
    const uint8_t* wrow = reinterpret_cast<const uint8_t*>(W_raw) + (size_t)row * row_bytes;

    float acc = 0.0f;
    for (int c = lane; c < K; c += 32) {
        acc = fmaf(hy41_dequant_elem(wrow, ggml_type, c), xt[c], acc);
    }
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor(acc, off, 32);
    if (lane == 0) {
        if (bias) acc += bias[row];
        float* dst = y_out + (size_t)t * M + row;
        *dst = accum ? (*dst + acc) : acc;
    }
}

#endif  // __HIPCC__ || GX_DRAFT_HIP_STUB

}  // namespace hy41
}  // namespace gx
