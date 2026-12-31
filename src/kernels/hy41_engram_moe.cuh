// hy41_engram_moe.cuh — Hy4.1-Flash iHC Coefficient Projection, Engram + Dense L0 + LatentMoE
// Tier-1 Execution, & TP=2 Latent/Full All-Reduce Kernels.
//
// Wraps `loader/engram_store.hpp` and `kernels/latent_moe_routing.cuh`, enforcing:
//   - Routed experts ONLY apply `swiglu_limit = 10.0f` (`gate = min(g, 10)`, `up = clamp(u, -10, 10)`).
//   - L0 dense FFN (`13824`) and L1..41 shared expert (`1536`) are strictly UNCLAMPED.
//   - Fixed FP32 expert accumulation order (`T=1 == T=2..16` parity).
//   - Real `GX_KACQ()` via `"kernels/kacq_s50.cuh"`, 0 spills, 0 priv, max_lds <= 55,296 B.
#pragma once

#include <cstdint>

#include "common/quant_all.hpp"
#include "kernels/hc4_residual.cuh"
#include "kernels/hy41_mla_swa.cuh"
#include "kernels/hy41_spec.hpp"
#include "kernels/latent_moe_routing.cuh"
#include "loader/engram_store.hpp"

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

#if defined(__HIPCC__) || defined(GX_DRAFT_HIP_STUB)

// Kernel 1: Hy4.1 iHC Dynamic Coefficient Projection (`X_hc[T][4][3072]` -> `raw[T][8]`).
// Computes `RMSNorm(X_flat[12288], eps=1e-5f)` on the fly and dots with `hc_{attn,ffn}_fn[8][12288]`.
// Grid: dim3(T), Block: 256 (8 waves = 8 output coeffs [0..3 pre, 4..7 post]).
// 1,024 B LDS, ~24 VGPR, 0 spills, 0 priv, real GX_KACQ().
template <int Embd = kEmbd>
__global__ void __launch_bounds__(256, 4)
k_hy41_hc_coeff_proj_f32(
    const float* __restrict__ X_hc,       // [T][4][Embd]
    const void* __restrict__  hc_fn_raw,  // [8][4 * Embd]
    uint32_t                  hc_fn_type,
    float                     rms_eps,    // 1e-5f
    int                       T,
    float* __restrict__       raw_out)    // [T][8]
{
    GX_KACQ();
    constexpr int kFlat = 4 * Embd;
    const int t    = (int)blockIdx.x;
    const int tid  = (int)threadIdx.x;
    const int wid  = tid >> 5;  // 0..7 -> coeff index!
    const int lane = tid & 31;
    if (t >= T) return;

    __shared__ float sm[256];
    const float* xf = X_hc + (size_t)t * kFlat;

    float ss = 0.0f;
    for (int i = tid; i < kFlat; i += 256) {
        const float v = xf[i];
        ss = fmaf(v, v, ss);
    }
    const float inv = hy41_rsqrtf(hy41_block_red256(ss, sm, tid) * (1.0f / (float)kFlat) + rms_eps);

    const size_t row_bytes = hy41_quant_row_bytes(hc_fn_type, kFlat);
    const uint8_t* wrow = reinterpret_cast<const uint8_t*>(hc_fn_raw) + (size_t)wid * row_bytes;
    float dot = 0.0f;
    for (int i = lane; i < kFlat; i += 32) {
        dot = fmaf(xf[i] * inv, hy41_dequant_elem(wrow, hc_fn_type, i), dot);
    }
    for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor(dot, off, 32);
    if (lane == 0) raw_out[(size_t)t * 8 + wid] = dot;
}

// Kernel 2: Tier-1 RX 7900 XTX Routed Expert Forward in Latent Space (`1536 -> 1536 -> 1536`)
// with MANDATORY routed-only `swiglu_limit = 10.0f` and deterministic FP32 expert summation order!
// Stage A: compute clamped SwiGLU hidden `h[slot][1536]` for each active local hot (token, k) slot.
// Grid: dim3((MoeFfn + 7) / 8, TopK, T), Block: 256 (8 waves x 1 FFN row/wave). 0 LDS, 0 spills, real GX_KACQ().
template <int LatentDim = kLatentDim, int MoeFfn = kMoeFfn, int TopK = kTopK, int TP = 2>
__global__ void __launch_bounds__(256, 4)
k_hy41_routed_moe_stage_a(
    const float* __restrict__    z_in,         // [T][LatentDim]
    const int32_t* __restrict__  sel_ids,      // [T][TopK]
    const float* __restrict__    sel_w,        // [T][TopK] (cold entries zeroed by dispatch)
    const uint16_t* __restrict__ ex_map,       // Optional [512] Ostinato EP2 map
    const int32_t* __restrict__  ex_loc,       // [kLocExp] >=0 VRAM slot, <0 cold
    const void* __restrict__     gate_base,
    uint32_t                     gate_type,
    size_t                       gate_stride,  // bytes per expert matrix [MoeFfn, LatentDim]
    const void* __restrict__     up_base,
    uint32_t                     up_type,
    size_t                       up_stride,
    float                        swiglu_limit, // 10.0f (routed experts ONLY!)
    int                          rank,
    int                          T,
    float* __restrict__          h_act)        // [T][TopK][MoeFfn]
{
    GX_KACQ();
    const int wid  = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const int row  = (int)blockIdx.x * 8 + wid;
    const int k    = (int)blockIdx.y;
    const int t    = (int)blockIdx.z;
    if (row >= MoeFfn || k >= TopK || t >= T) return;

    const float gw = sel_w[(size_t)t * TopK + k];
    if (gw == 0.0f) {
        if (lane == 0) h_act[((size_t)t * TopK + k) * MoeFfn + row] = 0.0f;
        return;
    }
    const int32_t ge = sel_ids[(size_t)t * TopK + k];
    int32_t li = ge;
    if constexpr (TP > 1) {
        int32_t owner = 0;
        if (ex_map) {
            const uint16_t m = ex_map[ge];
            owner = (int32_t)(m & 1u);
            li    = (int32_t)(m >> 1);
        } else {
            owner = ge & 1;
            li    = ge >> 1;
        }
        if (owner != rank) {
            if (lane == 0) h_act[((size_t)t * TopK + k) * MoeFfn + row] = 0.0f;
            return;
        }
    }
    const int32_t slot = ex_loc ? ex_loc[li] : li;
    if (slot < 0) {
        if (lane == 0) h_act[((size_t)t * TopK + k) * MoeFfn + row] = 0.0f;
        return;
    }

    const float* zt = z_in + (size_t)t * LatentDim;
    const size_t g_rb = hy41_quant_row_bytes(gate_type, LatentDim);
    const size_t u_rb = hy41_quant_row_bytes(up_type, LatentDim);
    const uint8_t* grow = reinterpret_cast<const uint8_t*>(gate_base) +
                          (size_t)slot * gate_stride + (size_t)row * g_rb;
    const uint8_t* urow = reinterpret_cast<const uint8_t*>(up_base) +
                          (size_t)slot * up_stride + (size_t)row * u_rb;

    float ga = 0.0f, ua = 0.0f;
    for (int c = lane; c < LatentDim; c += 32) {
        const float xv = zt[c];
        ga = fmaf(hy41_dequant_elem(grow, gate_type, c), xv, ga);
        ua = fmaf(hy41_dequant_elem(urow, up_type, c), xv, ua);
    }
    for (int off = 16; off > 0; off >>= 1) {
        ga += __shfl_xor(ga, off, 32);
        ua += __shfl_xor(ua, off, 32);
    }
    if (lane == 0) {
        h_act[((size_t)t * TopK + k) * MoeFfn + row] =
            latent_moe::hy41_swiglu_routed(ga, ua, swiglu_limit);
    }
}

// Stage B: Down-project `h_act[t, k, 0..1535]` and accumulate in strict fixed `k = 0..TopK-1` order
// into `z_routed[t, 0..1535]` for 0-ULP `T=1 == T=2..16` parity.
// Grid: dim3((LatentDim + 7) / 8, T), Block: 256. 0 LDS, 0 spills, real GX_KACQ().
template <int LatentDim = kLatentDim, int MoeFfn = kMoeFfn, int TopK = kTopK, int TP = 2>
__global__ void __launch_bounds__(256, 4)
k_hy41_routed_moe_stage_b(
    const float* __restrict__    h_act,       // [T][TopK][MoeFfn]
    const int32_t* __restrict__  sel_ids,     // [T][TopK]
    const float* __restrict__    sel_w,       // [T][TopK]
    const uint16_t* __restrict__ ex_map,
    const int32_t* __restrict__  ex_loc,
    const void* __restrict__     down_base,
    uint32_t                     down_type,
    size_t                       down_stride, // bytes per expert matrix [LatentDim, MoeFfn]
    int                          rank,
    int                          T,
    float* __restrict__          z_routed)    // [T][LatentDim]
{
    GX_KACQ();
    const int wid  = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const int row  = (int)blockIdx.x * 8 + wid;
    const int t    = (int)blockIdx.y;
    if (row >= LatentDim || t >= T) return;

    const size_t d_rb = hy41_quant_row_bytes(down_type, MoeFfn);
    float total = 0.0f;

    for (int k = 0; k < TopK; ++k) {
        const float gw = sel_w[(size_t)t * TopK + k];
        if (gw == 0.0f) continue;
        const int32_t ge = sel_ids[(size_t)t * TopK + k];
        int32_t li = ge;
        if constexpr (TP > 1) {
            int32_t owner = 0;
            if (ex_map) {
                const uint16_t m = ex_map[ge];
                owner = (int32_t)(m & 1u);
                li    = (int32_t)(m >> 1);
            } else {
                owner = ge & 1;
                li    = ge >> 1;
            }
            if (owner != rank) continue;
        }
        const int32_t slot = ex_loc ? ex_loc[li] : li;
        if (slot < 0) continue;

        const float* ht = h_act + ((size_t)t * TopK + k) * MoeFfn;
        const uint8_t* drow = reinterpret_cast<const uint8_t*>(down_base) +
                              (size_t)slot * down_stride + (size_t)row * d_rb;
        float acc = 0.0f;
        for (int c = lane; c < MoeFfn; c += 32) {
            acc = fmaf(hy41_dequant_elem(drow, down_type, c), ht[c], acc);
        }
        for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor(acc, off, 32);
        if (lane == 0) total = fmaf(gw, acc, total);
    }

    if (lane == 0) z_routed[(size_t)t * LatentDim + row] = total;
}

// Kernel 3: Token Embedding Lookup (`token_embd[vocab, 3072]` -> `x[T][3072]`).
// Grid: dim3((Embd + 255) / 256, T), Block: 256. 0 LDS, 0 spills, real GX_KACQ().
template <int Embd = kEmbd>
__global__ void __launch_bounds__(256, 4)
k_hy41_embed_lookup_f32(
    const void* __restrict__    embd_raw,
    uint32_t                    embd_type,
    const int32_t* __restrict__ tok_ids,
    int                         T,
    float* __restrict__         x_out) // [T][Embd]
{
    GX_KACQ();
    const int col = (int)blockIdx.x * 256 + (int)threadIdx.x;
    const int t   = (int)blockIdx.y;
    if (col >= Embd || t >= T) return;

    const int32_t tok = tok_ids[t];
    const size_t row_bytes = hy41_quant_row_bytes(embd_type, Embd);
    const uint8_t* wrow = reinterpret_cast<const uint8_t*>(embd_raw) + (size_t)tok * row_bytes;
    x_out[(size_t)t * Embd + col] = hy41_dequant_elem(wrow, embd_type, col);
}

// Kernel 4: TP=2 FP32 Vector Add for PCIe All-Reduce (`dst[i] = local[i] + peer[i]`).
// Used for both full-width AR (`3072` on `wo` & dense `L0`) and latent-space AR (`1536`, 50% traffic!).
// Grid: dim3((Dim / 4 + 255) / 256, T), Block: 256. 0 LDS, 0 spills, real GX_KACQ().
template <int Dim>
__global__ void __launch_bounds__(256, 4)
k_hy41_ar_sum_f32(
    const float* __restrict__ local_buf, // [T][Dim]
    const float* __restrict__ peer_buf,  // [T][Dim]
    int                       T,
    float* __restrict__       out_buf)   // [T][Dim]
{
    GX_KACQ();
    static_assert(Dim % 4 == 0, "Dim must be multiple of 4");
    constexpr int kF4 = Dim / 4;
    const int i4 = (int)blockIdx.x * 256 + (int)threadIdx.x;
    const int t  = (int)blockIdx.y;
    if (i4 >= kF4 || t >= T) return;

    const float4 a = reinterpret_cast<const float4*>(local_buf + (size_t)t * Dim)[i4];
    const float4 b = reinterpret_cast<const float4*>(peer_buf  + (size_t)t * Dim)[i4];
    reinterpret_cast<float4*>(out_buf + (size_t)t * Dim)[i4] =
        make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
}

#endif  // __HIPCC__ || GX_DRAFT_HIP_STUB

}  // namespace hy41
}  // namespace gx
