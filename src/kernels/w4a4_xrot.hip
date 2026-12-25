// 44.45: activation-side SmoothQuant + parallel FWHT + fused A4 quantizer for the prefill W4 GEMM.
// Verbatim from probe_w4a4_wmma.hip (kernel k_x_rot_quant), same math as
// the packer's offline rotation, so the W4 sidecar weights stay valid for chunked prefill.
#pragma once
#include <hip/hip_runtime.h>
#include <cstdint>

namespace gx {
namespace tp2 {

template <int B, int G, bool IS_A8>
__global__ void k_x_rot_quant(const float* __restrict__ X, const float* __restrict__ inv_s,
                              uint8_t* __restrict__ X_lo, uint8_t* __restrict__ X_hi,
                              float* __restrict__ X_sc, int N, int K) {
    static_assert(B == 128 || B == 64, "B must be 64 or 128");
    static_assert(G == 32 || G == 16, "G must be 16 or 32");
    const int tok = (int)blockIdx.x;
    const int blk = (int)blockIdx.y;
    const int tid = (int)threadIdx.x;
    if (tok >= N) return;
    const int k_idx = blk * B + tid;
    float v = X[(int64_t)tok * K + k_idx] * inv_s[k_idx];
    const int lane = tid & 31;
#pragma unroll
    for (int step = 1; step < 32; step <<= 1) {
        const float peer = __shfl_xor(v, step, 32);
        v = (lane & step) ? (peer - v) : (v + peer);
    }
    __shared__ float sm[B];
    sm[tid] = v;
    __syncthreads();
    {
        const int partner = tid ^ 32;
        const float peer = sm[partner];
        v = (tid & 32) ? (peer - v) : (v + peer);
    }
    if constexpr (B == 128) {
        __syncthreads();
        sm[tid] = v;
        __syncthreads();
        const int partner = tid ^ 64;
        const float peer = sm[partner];
        v = (tid & 64) ? (peer - v) : (v + peer);
    }
    v *= rsqrtf((float)B);

    float amax = fabsf(v);
#pragma unroll
    for (int off = (G >> 1); off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor(amax, off, 32));
    const float qmax = IS_A8 ? 119.0f : 7.0f;
    const float dq = (amax > 0.0f) ? (amax / qmax) : 0.0f;
    const float idq = (dq > 0.0f) ? (1.0f / dq) : 0.0f;
    int q = (int)lrintf(v * idq);
    const int iqmax = IS_A8 ? 119 : 7;
    if (q > iqmax) q = iqmax;
    if (q < -iqmax) q = -iqmax;
    const int g_in_blk = tid / G;
    if ((tid & (G - 1)) == 0) X_sc[(int64_t)tok * (K / G) + blk * (B / G) + g_in_blk] = dq;
    uint32_t nib_lo = 0, nib_hi = 0;
    if constexpr (IS_A8) {
        const int ql = ((q + 8) & 15) - 8;
        const int qh = (q - ql) >> 4;
        nib_lo = (uint32_t)(ql & 0x0F);
        nib_hi = (uint32_t)(qh & 0x0F);
    } else {
        nib_lo = (uint32_t)(q & 0x0F);
    }
    const int sub = lane & 7;
    uint32_t pack_lo = nib_lo << (sub * 4);
    pack_lo |= __shfl_xor(pack_lo, 1, 32);
    pack_lo |= __shfl_xor(pack_lo, 2, 32);
    pack_lo |= __shfl_xor(pack_lo, 4, 32);
    if (sub == 0) {
        uint32_t* out_lo = (uint32_t*)(X_lo + (int64_t)tok * (K >> 1));
        out_lo[(blk * B + tid) >> 3] = pack_lo;
    }
    if constexpr (IS_A8) {
        uint32_t pack_hi = nib_hi << (sub * 4);
        pack_hi |= __shfl_xor(pack_hi, 1, 32);
        pack_hi |= __shfl_xor(pack_hi, 2, 32);
        pack_hi |= __shfl_xor(pack_hi, 4, 32);
        if (sub == 0) {
            uint32_t* out_hi = (uint32_t*)(X_hi + (int64_t)tok * (K >> 1));
            out_hi[(blk * B + tid) >> 3] = pack_hi;
        }
    }
}

}  // namespace tp2
}  // namespace gx
