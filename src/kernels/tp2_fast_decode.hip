// ??44.5 Phase 2B - real-weight dual-gfx1100 TP2 fast decode kernels.
//
// One lean launch per stage (??44.3's "Variant 2" winner: no monolithic megakernel,
// no in-kernel device barrier), every kernel far under the 112 VGPR budget, all of
// them captured into a single HIP graph per card by tp2_forward.hip.
//
// PER-CARD DATA (produced by tp2_q2_loader.hpp):
//   * HC projections: hc_down K-split (5120 of 10240 input cols), hc_up M-split
//     (5120 of 10240 outputs), both Q4_0 SoA -> 1 peer reduction for `lo`
//     (320 values) and 1 for `mixed` (2560) per site.
//   * GDN: q/k heads 0..7 on rank 0, 8..15 on rank 1, v heads by (h%16)/8 == rank;
//     qkv 5120 rows, gate 3072 rows, ssm_out K-split (3072) -> 1 reduction.
//   * QSA: kv head == rank, 12 q heads, attn_output K-split (3072) -> 1 reduction.
//   * MoE: 256 experts (e%2 == rank) + shared expert ff half -> 1 reduction.
//   * head: rows [rank*124160, +124160) of Q5_K.
//
// The 4x2560 residual R is REPLICATED and bit-identical on both cards: every
// reduction computes mine + peer (exact, commutative), and hc_write is fused into
// the reduction kernel so both cards apply the identical update.
#pragma once

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>

#include "common/quant_all.hpp"
#include "common/quant_q2_0.hpp"
#include "common/ple_cache.hpp"
#include "kernels/kacq_s50.cuh"
#include "kernels/gemv_ref.hip"          // gx::gemv_quant for native rows (bf16 / Q5_K)
#include "loader/tp2_q2_loader.hpp"      // geometry constants + SoA layout helpers
#if !GX_ACTIVE_IS_GLIMMER15
#include "kernels/iq_moe_dot.hip"
#include "kernels/moe_t4_p2p.hip"        // Stage 6.5: Tier-4 NVMe-to-VRAM HipFile P2P MoE
#include "kernels/cpu_moe_avx512.hpp"   // §45.2 plain-CPU-RAM cold experts (7800X3D AVX-512)
#else
namespace gx {
namespace cpumoe {
struct CpuMoeRingStub { float* mixed_buf[2][1]; int active; int cpu_busy; };
using CpuMoeRing = CpuMoeRingStub;
static constexpr int kMaxT = 16;
static constexpr int kMaxLayers = 64;
static constexpr int kTopK = 1;
struct CpuMoeDev { CpuMoeRingStub* ring; void* pad[3]; };
static_assert(sizeof(CpuMoeDev) == 32, "CpuMoeDev stub must stay 32 B for sizeof(Args)==1120");
}  // namespace cpumoe
namespace nvmemoe {
static inline bool nvme_dyn_spec_active() { return false; }
static inline int nvme_dyn_spec_cap_k(int k, int, const float*, int, double) { return k; }
static inline void nvme_dyn_spec_observe(int, int) {}
}  // namespace nvmemoe
}  // namespace gx
#endif
#include "kernels/decode_w7a_bp4_lmhead.hip"
#include "kernels/kv_nvfp4.hip"          // Roadmap v4 Wave 7B (§49.3): NVFP4 E2M1+UE4M3 G=16 KV
#include "vision/vis_types.hpp"          // v0.3.5: 3D Interleaved M-RoPE + Vision shared contract
#if GX_ACTIVE_IS_HY41
#include "kernels/hy41_forward.hip"      // v0.6.0 Wave H1: Hy4.1-Flash runtime (outside gx::tp2::Args!)
#endif

namespace gx {
namespace tp2 {

// device-only helper marker
#ifndef GXK
#define GXK __device__ __forceinline__
#endif

// ---------------------------------------------------------------- geometry
static constexpr int kLocVHeads = gx::ActiveSpec::kLocVHeads;    // GDN v heads per card
static constexpr int kLocQkHeads = gx::ActiveSpec::kLocQkHeads;  // GDN q/k heads per card
static constexpr int kLocQHeads = gx::ActiveSpec::kLocQHeads;    // QSA q heads per card
static constexpr int kHcHalf = kD / 2;                           // 5120
static constexpr int kMaxPos = 16896;                            // KV cache depth (44.8 Step 4: 16K ctx + gen headroom)
static constexpr int kQsaTile = 512;                             // 44.8: score tile held in LDS by k_qsa_attn (2 KB)
static constexpr int kQsaSplits = 16;                            // 44.13: KV splits per q head (12 x 16 = 192 blocks)
static constexpr int kQsaSlots = gx::ActiveSpec::kQsaLayers;     // every 4th layer is QSA -> its own KV cache
static const int64_t kKvSlotElems = (int64_t)kKvHeads * kMaxPos * kHeadDim;
// §44.22 Phase 4B-1: int8 KV.  One cell of one kv head = 256 int8 codes + one f16 scale (516 B);
// a card owns ONE local kv head, so a layer slot is [kv_max] such cells and the fp16 kc/vc slots
// (two heads, kMaxPos deep) are simply unused when --kv int8 is live.
static const int kKvI8CellBytes = kHeadDim + 8;
// 44.22 Phase 4B-1: the indexer keeps min(n_kv, idx_top_k + idx_block - 1) = 2051 cells, i.e.
// whole 4-cell blocks plus whatever cells do not fill one; below that bound it is the identity.
static constexpr int kIdxWidth = gx::ActiveSpec::kIdxWidth;      // 256 int8 + four f16 group scales (reference kv_q8 layout)
static const int kArRing = 97;           // ??44.3 winner (2.44 us)
static const long long kSpinLimit = 300000000ll;   // 3 s at 100 MHz
static constexpr float kRmsEps = 1e-6f;
static const int kNrot = 64;
static const float kRopeBase = 1e7f;
static const int kPleHist = 9;

// v0.3.5: Per-device 3D Interleaved M-RoPE state (kept strictly outside `Args` so
// `sizeof(Args) == 1120` and captured HIP graphs remain byte-invariant).
__device__ gx::vis::MropeDevState g_mrope_dev = {
    0,
    gx::vis::kInactiveOpenGrp,
    {0, 0, 0, 0, 0, 0, 0, 0},
    {
        gx::vis::kInactiveOpenGrp, gx::vis::kInactiveOpenGrp,
        gx::vis::kInactiveOpenGrp, gx::vis::kInactiveOpenGrp,
        gx::vis::kInactiveOpenGrp, gx::vis::kInactiveOpenGrp,
        gx::vis::kInactiveOpenGrp, gx::vis::kInactiveOpenGrp
    }
};

inline void mrope_upload_dev(int dev, hipStream_t st, const gx::vis::MropeDevState& h_state) {
    (void)hipSetDevice(dev);
    (void)hipMemcpyToSymbolAsync(HIP_SYMBOL(gx::tp2::g_mrope_dev), &h_state, sizeof(h_state),
                                 0, hipMemcpyHostToDevice, st);
}

// ---------------------------------------------------------------- primitives
GXK float bf2f(uint16_t b) { return __uint_as_float((uint32_t)b << 16); }
// hardware f16 -> f32 (`v_cvt_f32_f16`, 1 cycle on gfx1100, IEEE-exact incl. denormals ???
// ??44.4.2 found real denormal block scales, so never hand-roll this conversion again).
GXK float h2f(uint16_t h) { return __half2float(*reinterpret_cast<const __half*>(&h)); }
GXK float sigm_f(float x) { return 1.0f / (1.0f + __expf(-x)); }
GXK float silu_f(float x) { return x * (1.0f / (1.0f + __expf(-x))); }
// §45.4: butterfly wave sum — the partners and order of ggml's warp_reduce_sum<32>
// (xor 16, 8, 4, 2, 1).  permlanex16 covers the 16 step and mov_dpp row_xmask 8/4/2/1 the rest;
// bound_ctrl = true lets LLVM fold each step straight into its add (v_add_f32_dpp), and because
// every step is a commutative add of the same operands every lane ends with lane 0's exact bits,
// so callers that read lane 0 are unchanged.
GXK float gx_wsum_dpp(float x) {
    const unsigned u = __float_as_uint(x);
    x = x + __uint_as_float(__builtin_amdgcn_permlanex16(u, u, 0x76543210u, 0xfedcba98u, false, false));
    x = x + __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(x), 0x168, 0xf, 0xf, true));  // row_xmask:8
    x = x + __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(x), 0x164, 0xf, 0xf, true));  // row_xmask:4
    x = x + __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(x), 0x162, 0xf, 0xf, true));  // row_xmask:2
    x = x + __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(x), 0x161, 0xf, 0xf, true));  // row_xmask:1
    return x;
}
GXK float warp_red(float v) { return gx_wsum_dpp(v); }
GXK bool spin_expired(long long t0, long long lim) {
    return (long long)(wall_clock64() - t0) > lim;
}
// sum over the whole block (blockDim must be a multiple of 32)
// §45.4: KEPT AT THE EXACT PRE-§45.4 TREE ON PURPOSE.  A 1-barrier DPP block sum was measured
// (-0.66 % on Q2_0 decode, 8.586 vs 8.643 ms/tok) but re-associates the fp32 sum, which flips the
// RMSNorm inputs by ~1 ulp and moves the greedy chain 11751->13->248046 to ...->198: the oracle
// Gate A/B then fails 3 gates (greedy chain, Gate B chain, router ids 1662/1920).  The tree below
// is the reference order (lane-wise across waves first, then across lanes), so every consumer of
// block_red stays bit-identical.  warp_red/warp_sum DID take the DPP path: same partners, same
// order, same bits.
GXK float block_red(float v) {
    // §50.1: Exact 0-ULP 2-barrier wave32 paths for 256/128-thread blocks (identical IEEE-754 tree).
    __shared__ float sm[1024];
    const unsigned tid = threadIdx.x;
    sm[tid] = v;
    __syncthreads();
    if (blockDim.x == 256u) {
        if (tid < 32u) {
            float x = ((sm[tid] + sm[tid + 128u]) + (sm[tid + 64u] + sm[tid + 192u])) +
                      ((sm[tid + 32u] + sm[tid + 160u]) + (sm[tid + 96u] + sm[tid + 224u]));
            x += __shfl_down(x, 16, 32);
            x += __shfl_down(x,  8, 32);
            x += __shfl_down(x,  4, 32);
            x += __shfl_down(x,  2, 32);
            x += __shfl_down(x,  1, 32);
            if (tid == 0u) sm[0] = x;
        }
        __syncthreads();
        return sm[0];
    }
    if (blockDim.x == 128u) {
        if (tid < 32u) {
            float x = (sm[tid] + sm[tid + 64u]) + (sm[tid + 32u] + sm[tid + 96u]);
            x += __shfl_down(x, 16, 32);
            x += __shfl_down(x,  8, 32);
            x += __shfl_down(x,  4, 32);
            x += __shfl_down(x,  2, 32);
            x += __shfl_down(x,  1, 32);
            if (tid == 0u) sm[0] = x;
        }
        __syncthreads();
        return sm[0];
    }
    for (int st = (int)(blockDim.x >> 1); st > 0; st >>= 1) {
        if ((int)tid < st) sm[tid] += sm[tid + st];
        __syncthreads();
    }
    return sm[0];
}

// ---------------------------------------------------------------- Q4_0 SoA row dot
// codes[rows][cols/2] then scales[rows][cols/32]; one warp per row, each lane
// reads one 128-bit uint4 of 32 codes per stride step.
GXK float q4soa_row_dot(const uint8_t* __restrict__ mat, int64_t rows, int64_t cols,
                        int64_t row, const float* __restrict__ x, int lane) {
    const int64_t nb = cols >> 5;
    const uint8_t* codes = mat + (size_t)row * (size_t)(cols >> 1);
    const uint16_t* scales =
        (const uint16_t*)(mat + (size_t)rows * (size_t)(cols >> 1)) + (size_t)row * (size_t)nb;
    float acc = 0.0f;
    for (int64_t b = lane; b < nb; b += 32) {
        const uint4 v = *(const uint4*)(codes + (size_t)b * 16u);
        const float* xb = x + (size_t)b * 32u;
        float s = 0.0f;
        // byte 4j+t holds elements 8j+2t (low nibble) and 8j+2t+1 (high nibble)
#define GXW(J, W)                                                              \
        { const float* xx = xb + (J) * 8;                                      \
          const uint32_t w_ = (W);                                             \
          s = fmaf((float)((int)(w_ & 0xFu) - 8), xx[0], s);                    \
          s = fmaf((float)((int)((w_ >> 4) & 0xFu) - 8), xx[1], s);             \
          s = fmaf((float)((int)((w_ >> 8) & 0xFu) - 8), xx[2], s);             \
          s = fmaf((float)((int)((w_ >> 12) & 0xFu) - 8), xx[3], s);            \
          s = fmaf((float)((int)((w_ >> 16) & 0xFu) - 8), xx[4], s);            \
          s = fmaf((float)((int)((w_ >> 20) & 0xFu) - 8), xx[5], s);            \
          s = fmaf((float)((int)((w_ >> 24) & 0xFu) - 8), xx[6], s);            \
          s = fmaf((float)((int)((w_ >> 28) & 0xFu) - 8), xx[7], s); }
        GXW(0, v.x) GXW(1, v.y) GXW(2, v.z) GXW(3, v.w)
#undef GXW
        acc = fmaf(h2f(scales[b]), s, acc);
    }
    return warp_red(acc);
}

// ---------------------------------------------------------------- Q2_0 SoA row dot
GXK float q2soa_row_dot(const uint8_t* __restrict__ mat, int64_t rows, int64_t cols,
                        int64_t row, const float* __restrict__ x, int lane) {
    const int64_t nb = cols >> 6;
    const uint8_t* codes = mat + (size_t)row * (size_t)(cols >> 2);
    const uint16_t* scales =
        (const uint16_t*)(mat + (size_t)rows * (size_t)(cols >> 2)) + (size_t)row * (size_t)nb;
    float acc = 0.0f;
    for (int64_t b = lane; b < nb; b += 32) {
        const uint4 v = *(const uint4*)(codes + (size_t)b * 16u);
        const uint32_t w[4] = {v.x, v.y, v.z, v.w};
        const float* xb = x + (size_t)b * 64u;
        float s = 0.0f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
#pragma unroll
            for (int t = 0; t < 4; ++t) {
                const uint32_t q = (w[j] >> (8 * t)) & 0xFFu;
                const float* xx = xb + 16 * j + 4 * t;
                s = fmaf((float)((int)((q >> 0) & 3u) - 1), xx[0], s);
                s = fmaf((float)((int)((q >> 2) & 3u) - 1), xx[1], s);
                s = fmaf((float)((int)((q >> 4) & 3u) - 1), xx[2], s);
                s = fmaf((float)((int)((q >> 6) & 3u) - 1), xx[3], s);
            }
        }
        acc = fmaf(h2f(scales[b]), s, acc);
    }
    return warp_red(acc);
}

// ------------------------------------------------------------ Q2_0 SoA, R rows per warp
// Â§44.6: one row per warp left the memory system starved (MoE measured 35 GB/s). Here each warp
// keeps R independent row accumulators, so one loop step issues R 16-byte code loads plus the R
// scale loads before any decode work - that multiplies in-flight bytes per warp by R while the
// lane->block striping (and therefore the reduction order) stays exactly the same.
GXK void q2soa_rows_dot(const uint8_t* __restrict__ mat, int64_t rows, int64_t cols,
                        int64_t row0, int R, const float* __restrict__ x, int lane,
                        float* __restrict__ acc) {
    const int64_t nb = cols >> 6;
    const int64_t cb = cols >> 2;
    const uint8_t* codes = mat + (size_t)row0 * (size_t)cb;
    const uint16_t* scales =
        (const uint16_t*)(mat + (size_t)rows * (size_t)cb) + (size_t)row0 * (size_t)nb;
    float s[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int64_t b = lane; b < nb; b += 32) {
        uint4 v[4];
#pragma unroll
        for (int k = 0; k < R; ++k)
            v[k] = *(const uint4*)(codes + (size_t)k * (size_t)cb + (size_t)b * 16u);
        const float* xb = x + (size_t)b * 64u;
#pragma unroll
        for (int k = 0; k < R; ++k) {
            const uint32_t w[4] = {v[k].x, v[k].y, v[k].z, v[k].w};
            float sd = 0.0f;
#pragma unroll
            for (int jj = 0; jj < 4; ++jj) {
#pragma unroll
                for (int t = 0; t < 4; ++t) {
                    const uint32_t q = (w[jj] >> (8 * t)) & 0xFFu;
                    const float* xx = xb + 16 * jj + 4 * t;
                    sd = fmaf((float)((int)((q >> 0) & 3u) - 1), xx[0], sd);
                    sd = fmaf((float)((int)((q >> 2) & 3u) - 1), xx[1], sd);
                    sd = fmaf((float)((int)((q >> 4) & 3u) - 1), xx[2], sd);
                    sd = fmaf((float)((int)((q >> 6) & 3u) - 1), xx[3], sd);
                }
            }
            s[k] = fmaf(h2f(scales[(size_t)k * (size_t)nb + b]), sd, s[k]);
        }
    }
#pragma unroll
    for (int k = 0; k < R; ++k) acc[k] = warp_red(s[k]);
}

// ---------------------------------------------------------------------------
// 44.22 Phase 4B-1: QSA block-4 ReLU top-2051 indexer.
// Exactly the reference math (engine/src/kernels/cuda/native_qsa_indexer.cu and
// qsa_select.cu): 4 indexer heads x 128 dims, block-4 pooling of an f16-rounded
// key with mean -> RMS -> k_norm gamma -> NEOX rope at 4*block, block score
// sum_h ReLU(pooled_b . q_h), monotone-key radix top-k over the blocks, and the
// selected cells emitted in ascending order.  Below 2051 cells the selection is
// the identity (nsel = 0) and the dense attention path runs unchanged.
// ---------------------------------------------------------------------------
GXK unsigned idx_ordkey(float s) {
    const unsigned b = __float_as_uint(s);
    return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}

// One block per indexer head (128 threads); normalises with indexer.q_norm and applies
// NEOX rope at the token position to the first 64 dims (pairs i, i+32), in place.
__global__ void k_idx_q(float* q, const float* gamma, const int* posp) {
    GX_KACQ();
    const int pos = *posp;
    const int h = (int)blockIdx.x;
    const int t = (int)threadIdx.x;
    float* row = q + (size_t)h * 128;
    __shared__ float sm[128];
    const float x = row[t];
    sm[t] = x * x;
    __syncthreads();
    for (int s = 64; s > 0; s >>= 1) { if (t < s) sm[t] += sm[t + s]; __syncthreads(); }
    const float r = rsqrtf(sm[0] * (1.0f / 128.0f) + kRmsEps);
    sm[t] = x * r * gamma[t];
    __syncthreads();
    if (t < (kNrot >> 1)) {
        const int i = t, j = t + (kNrot >> 1);
        const int rpos = pos + g_mrope_dev.delta;
        const float th = (float)rpos * __powf(kRopeBase, -2.0f * (float)i / (float)kNrot);
        const float cs = __cosf(th), sn = __sinf(th);
        const float a = sm[i], b = sm[j];
        sm[i] = a * cs - b * sn;
        sm[j] = a * sn + b * cs;
    }
    __syncthreads();
    row[t] = sm[t];
}

// One block, 128 threads: append the raw key cell (f16 rounded, as the reference does) and,
// on a completed block of four, pool it (mean -> RMS -> gamma -> rope at 4*block) into the
// f16 block cache.  Cell 0 also defines the `dead` key the incomplete tail block scores with.
__global__ void k_idx_k_append(const float* kraw, const float* gamma, __half* pool, float* dead,
                                    float* tail, const int* posp) {
    GX_KACQ();
    const int pos = *posp;
    const int t = (int)threadIdx.x;
    const float v = __half2float(__float2half_rn(kraw[t]));
    const int pb = pos & 3;
    if (pos > 0 && pb < 3) { tail[pb * 128 + t] = v; return; }
    const float s = (pos == 0)
                        ? (4.0f * v)
                        : (((tail[0 * 128 + t] + tail[1 * 128 + t]) + tail[2 * 128 + t]) + v);
    const float mean = s * 0.25f;
    __shared__ float sm[128];
    sm[t] = mean * mean;
    __syncthreads();
    for (int q = 64; q > 0; q >>= 1) { if (t < q) sm[t] += sm[t + q]; __syncthreads(); }
    const float r = rsqrtf(sm[0] * (1.0f / 128.0f) + kRmsEps);
    sm[t] = r * mean * gamma[t];
    __syncthreads();
    if (t < (kNrot >> 1)) {
        const int i = t, j = t + (kNrot >> 1);
        const int rp = (pos == 0)
                           ? 0
                           : gx::vis::mrope_idx_grp_pos(pos >> 2, i, g_mrope_dev.delta,
                                                        g_mrope_dev.open_grp);
        const float th = (float)rp * __powf(kRopeBase, -2.0f * (float)i / (float)kNrot);
        const float cs = __cosf(th), sn = __sinf(th);
        const float a = sm[i], b = sm[j];
        sm[i] = a * cs - b * sn;
        sm[j] = a * sn + b * cs;
    }
    __syncthreads();
    const int b = pos >> 2;
    pool[(size_t)b * 128 + t] = __float2half(sm[t]);
    if (pos == 0) dead[t] = sm[t];
}

// Block scores: sum over the four indexer heads of ReLU(pooled_b . q_h).  The incomplete
// tail block scores against the `dead` key and carries the reference's +1e9 so it is always
// selected (its own cells exist; only its pooled key would be unreliable).
__global__ void k_idx_score(const __half* pool, const float* dead, const float* q, int nbmax,
                               const int* posp, float* score) {
    GX_KACQ();
    const int n_kv = *posp + 1;
    const int nb = (n_kv + 3) >> 2;
    const int bend = nb < nbmax ? nb : nbmax;
    const int stride = (int)(gridDim.x * blockDim.x);
    for (int b = (int)(blockIdx.x * blockDim.x + threadIdx.x); b < bend; b += stride) {
        const bool part = (b == nb - 1) && ((n_kv & 3) != 0);
        const __half* kk = pool + (size_t)b * 128;
        float s = 0.0f;
        for (int h = 0; h < 4; ++h) {
            const float* qh = q + (size_t)h * 128;
            float d = 0.0f;
            if (part) { for (int i = 0; i < 128; ++i) d = fmaf(qh[i], dead[i], d); }
            else      { for (int i = 0; i < 128; ++i) d = fmaf(qh[i], __half2float(kk[i]), d); }
            s += fmaxf(d, 0.0f);
        }
        score[b] = part ? (s + 1e9f) : s;
    }
}

// Deterministic top-k over the block scores (cell-weighted weights, ascending cell order).
// One block, 256 threads: 4 radix passes pin the exact threshold key, then two chunked
// parallel scans emit the cells of the blocks strictly above the threshold and afterwards
// the first cells of the tied blocks, exactly like the reference.
__global__ void k_idx_select(const float* score, int nbmax, int width, const int* posp, int* sel,
                             int* nsel) {
    GX_KACQ();
    const int tid = (int)threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    const int nw = (int)(blockDim.x >> 5);
    const int n_kv = *posp + 1;
    if (n_kv <= width) {                       // identity: keep the dense path bit-identical
        if (tid == 0) nsel[0] = 0;
        return;
    }
    const int nb_raw = (n_kv + 3) >> 2;
    const int nb = nb_raw < nbmax ? nb_raw : nbmax;
    const int tailw = (n_kv & 3) ? (n_kv & 3) : 4;
    // Bit-by-bit threshold on the order-preserving key: the largest key whose cell count is still
    // >= width.  Cells of blocks strictly above it are always taken whole; the tied blocks then
    // fill the remainder in ascending order, exactly like the reference selector.
    unsigned thr = 0u;
    for (int bit = 31; bit >= 0; --bit) {
        const unsigned cand = thr | (1u << bit);
        int cnt = 0;
        for (int b = tid; b < nb; b += (int)blockDim.x) {
            if (idx_ordkey(score[b]) >= cand) cnt += (b == nb - 1) ? tailw : 4;
        }
        cnt = (int)tp2::block_red((float)cnt);
        if (cnt >= width) thr = cand;
    }
    __shared__ int sw[32];
    __shared__ int soff[33];
    // pass 1: whole cells of blocks strictly above the threshold, ascending block order
    int base = 0;
    for (int start = 0; start < nb; start += (int)blockDim.x) {
        const int b = start + tid;
        int w = 0;
        if (b < nb) {
            const unsigned k = idx_ordkey(score[b]);
            if (k > thr) w = (b == nb - 1) ? tailw : 4;
        }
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
            const int po = at + c;   // never write past the selection slot (width cells)
            if (po >= 0 && po < width) sel[po] = b * 4 + c;
        }
        base += soff[nw];
        __syncthreads();
    }
    // pass 2: the tied blocks fill the remainder in ascending order
    const int need = width - base;
    if (need > 0) {
        int used = 0;
        for (int start = 0; start < nb; start += (int)blockDim.x) {
            const int b = start + tid;
            int w = 0;
            if (b < nb) {
                const unsigned k = idx_ordkey(score[b]);
                if (k == thr) w = (b == nb - 1) ? tailw : 4;
            }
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
            const int at = used + soff[wid] + (inc - w);
            if (w) {
                for (int c = 0; c < w; ++c) {
                    const int pos = at + c;
                    if (pos < need) sel[base + pos] = b * 4 + c;
                }
            }
            used += soff[nw];
            __syncthreads();
            if (used >= need) break;
        }
        // §44.30: pass 2 wrote the tied (k == thr) cells to sel[base..] but never added
        // them to `base`, so nsel under-reported by up to one whole block.  Count them.
        base += (used < need) ? used : need;
    }
    if (tid == 0) nsel[0] = base < width ? base : width;
}
// ---------------------------------------------------------------- Params
// 44.11 --mode sdot4: one dense projection as universal I8SoA.  `q` points at the int8 code
// block, `dm` at the float2 (d,m) array that follows it inside the SAME allocation, so a
// projection is one contiguous blob (see gxi::i8soa_bytes).  dm16 selects one (d,m) pair per 16
// weights (Q3_K / Q6_K) instead of one per 32.
struct I8Mat {
    const int8_t* q;
    const float2* dm;
    int dm16;
    int pad_;
};

struct LayerAddr {
    const void* hc_norm[2];
    const void* hc_down[2];
    const void* hc_up[2];
    const void* hc_inj[2];
    const void* qkv;
    const void* agate;
    const void* ssm_out;
    const void* alpha;
    const void* beta;
    const void* ssm_a;
    const void* dt;
    const void* conv;
    const void* ssm_norm;
    const void* qg;
    const void* k;
    const void* v;
    const void* aout;
    const void* q_norm;
    const void* k_norm;
    const void* router;
    const void* sh_inp;
    const void* sh_gate;
    const void* sh_up;
    const void* sh_down;
    const void* exps;
    // §44.15 native-quant routed experts (IQ2_S/IQ3_S/IQ3_XXS/IQ4_NL blocks, kept byte-exact).
    // §47.1 Wave D0: two-zone layout: base slab ex_vram (0 <= s < 256), reclaimable overflow slab
    // ex_ovf borrowed from PfRun VRAM during decode (s >= 256 -> slot s - 256), or host (~s < 0).
    const void* ex_vram;
    const void* ex_ovf;
    const void* ex_host;
    const int* ex_loc;
    int* ex_miss;
    unsigned int* ex_hits;   // §44.16: per-local-expert touch counter (one atomic per touched slot)
    const uint16_t* ex_map;  // §45.1: global expert -> (local_slot << 1 | rank); null = identity
    const uint64_t* ex_res_mask;  // Phase 4 Wave 4J: 64-byte global VRAM-resident bitmask (identical on Card 0/1; null = all resident)
    int64_t ex_gb, ex_ub, ex_db;
    int64_t ex_rbg, ex_rbu, ex_rbd;
    uint32_t ex_gt, ex_ut, ex_dt;
    // §44.9 fast mode: Q4_0 SoA copies of the dense projections (null when the native path runs)
    const void* qkv_q4;
    const void* agate_q4;
    const void* ssmout_q4;
    const void* qg_q4;
    const void* aout_q4;
    int gdn_q4;
    int qsa_q4;
    // native GGUF types of the dense weight blobs above (dispatch for gx::gemv_quant)
    uint32_t t_qkv, t_agate, t_ssmout, t_qg, t_k, t_v, t_aout, t_shg, t_shu, t_shd;
    int is_qsa;
    int idx_on;              // 44.22: --qsa-indexer 1 (this layer has indexer weights)
    int pad[3];
    // 44.11 --mode sdot4: the same ten dense projections as weight-lossless I8SoA blobs.
    I8Mat qkv8, agate8, ssmout8, qg8, k8, v8, aout8, shg8, shu8, shd8;
    I8Mat router8;   // 44.12: ffn_gate_inp 512x2560 bf16 -> lossless Q8_0 I8SoA
    // 44.22 Phase 4B-1: QSA indexer projections (QSA layers only) and their two norms.
    I8Mat idxq8, idxk8;      // 512x2560 (4 heads x 128) and 128x2560
    const void* idx_qn;      // f32 128
    const void* idx_kn;      // f32 128
    I8Mat hcd8[2], hcu8[2];   // HC down/up per site: bf16 -> Q8_0 codes (bits == 8)
    // v0.6.0 Wave G1 (Muse-Glimmer-1.5 dense 30B — strictly outside gx::tp2::Args!)
    const void* post_attn_norm;   // F32[kEmbd] post_attention_norm.weight (eps=1e-8)
    const void* post_ffn_norm;    // F32[kEmbd] post_ffw_norm.weight (eps=1e-8)
    const void* attn_gate;        // native attn_gate.weight [kLocQDim, kEmbd]
    uint32_t    t_attn_gate;
    int         swa_slot;         // 0..38 on SWA layers, -1 on Global NoPE layers
    I8Mat       attn_gate8;       // packed I8Mat (DM16 in {2,4,6,10,11,...}) for attn_gate
    float       nvfp4_w_scale[8]; // F32[1] *.scale for q,k,v,gate,o,ffn_g,ffn_u,ffn_d
};

#include "serve/kv_tier3_pager.hpp"

struct Args {
    const LayerAddr* lay;      // advanced to the current layer inside the step
    int rank;
    int peer;
    int hc_site;               // 0 = attn site, 1 = ffn site (HC projection pair)
    int hc_defer;              // 45.4: 1 = k_hc_read_q8_sdot4 applies the pending post write-back

    float* R;                  // 10240 replicated residual
    float* xn;                 // 10240
    float* lo;                 // 320
    float* gate;               // 10240
    float* gated;              // 10240
    float* mixed;              // 2560
    float* inject;             // 4
    float* qkv;                // 5120
    float* z;                  // 3072
    float* y;                  // 5120
    float* ssm_o;              // 3072
    float* block_out;          // 2560
    float* qg;                 // 6144 local q heads [12 x (256 q | 256 gate)]
    float* kv;                 // 512 local kv head: k[0..255] | v[256..511]
    float* attn_o;             // 3072
    float* qsa_part;           // 44.13: kLocQHeads * kQsaSplits * (2 + kHeadDim) partial softmax state
    float* routed;             // 2560
    float* hbuf;               // 640 * kTopK
    float* sh_h;               // 640
    float* sh_out;             // 2560 (first 512 slots double as router logits)
    float* sh_gate;            // 1
    float* router_logits;      // 512
    float* rs;                 // 4 per-stream rms scales (replicated)
    float* lw;                 // kTopK
    float* logits_loc;         // 124160
    float* ple_emb;            // 2560

    float* conv_st;            // per layer: 5120 * 4
    float* ssm_st;             // per layer: 24 * 128 * 128 (or 1-layer scratch when gdn_i8=1)
    uint32_t* ssm_q8;          // Phase 4 Wave 4D (--gdn-i8): per-layer StateQuant INT8 g16 codes
    uint16_t* ssm_sc;          // Phase 4 Wave 4D (--gdn-i8): per-layer StateQuant FP16 scales
    int gdn_i8;                // Phase 4 Wave 4D: 1 = StateQuant INT8 g16 + BDR GDN active
    float* ple_hist;           // 10240 * 9 (layer 1)

    const void* ple_key;
    int ple_key_dm;            // -1 = Q2SoA, else I8SoA dm16 (§44.15)
    const void* ple_value;
    const void* ple_conv;
    const void* ple_nk;
    const void* ple_nq;
    const void* ple_nc;
    float* ple_key_out;        // 10240
    float* ple_value_out;      // 2560
    float* ple_score;          // 4
    float* ple_gate;           // 4

    const void* o_hc_norm;
    const void* o_hc_down;     // bf16 [10240,320]
    const void* o_hc_up;       // bf16 [320,10240]
    const void* head_rows;     // local head rows, native type = head_type
    uint32_t head_type;        // 44.15: Q5_K on Q2_0, Q6_K on the UD/IQ3 mixes

    __half* kc;
    __half* vc;

    // §44.22 Phase 4B-1: int8 two-tier KV, per layer, this card's own kv head only.
    // Tier 1 (VRAM, cells pos < kv_res): k8/v8 [kv_res][kHeadDim] codes + ks/vs [kv_res] scales.
    // Tier 2 (hipHostMallocMapped, cells pos >= kv_res): k8h/... of (kv_max - kv_res) cells.
    // Only allocated when the tier is non-empty, so a 32K run allocates no host KV at all.
    int8_t* k8;
    int8_t* v8;
    __half* ks;
    __half* vs;
    int8_t* k8h;
    int8_t* v8h;
    __half* ksh;
    __half* vsh;
    // 44.22 Phase 4B-1: QSA block-4 ReLU top-2051 indexer state (per QSA layer).
    // idx_pool is f16 [blocks+1][128] (block b = cells 4b..4b+3), idx_tail the f32 [3][128]
    // incomplete-block staging, idx_score f32 [blocks], idx_sel int32 [2056] the ascending
    // cell list and idx_nsel its size (-1 = dense scan of every cell).
    __half* idx_pool;
    float* idx_dead;
    float* idx_tail;
    float* idx_score;
    int* idx_sel;
    int* idx_nsel;
    float* idx_q;            // [512] indexer query for the current token
    float* idx_ktmp;         // [128] indexer key projection scratch
    float* idx_qsave;        // [kQsaSlots][512] per-layer saved indexer query (parity dumps)
    int idx_blocks;          // ceil(kv_max / 4) for this layer
    int idx_on;              // --qsa-indexer 1 and n_kv > 2051
    int kv_i8;                 // 1 = the int8 layout is live (kc/vc unused)
    int kv_res;                // cells resident in VRAM (pos < kv_res)
    int kv_max;                // total cells (--max-context)

    int* router_ids;
    int* n_local;
    int* local_e;
    float* router_w;

    int* cur_pos;

    float* am_val;             // pinned [2]
    int* am_idx;               // pinned [2]

    float* inbox_self;         // my kArRing * 2560-float ring (local VRAM)
    float* inbox_peer;         // the PEER card's ring (same VA, peer-accessible)
    unsigned* flag_self;       // kArRing pinned
    unsigned* flag_peer;       // kArRing pinned
    unsigned* ack_self;        // §44.19: kArRing consumed counters (pinned), back-pressure
    unsigned* ack_peer;        // §44.19: the peer's consumed counters
    float* binbox_self;        // §44.19: 16-slot batched AR ring (pinned host)
    float* binbox_peer;
    unsigned* bflag_self;      // §44.19: monotonic sequence stamp per batched slot
    unsigned* bflag_peer;
    unsigned* bar_seq;         // §44.19: monotonic exchange counter (device)
    int* ar_round;
    int hc_quant;              // 0 = native bf16 HC, 4 / 8 = Q4_0 / Q8_0 SoA repack (§44.7)
    int i8soa;                 // 44.11 --mode sdot4: dense (+HC) live in I8Mat blobs
    void* x_q8;                // 44.14 2.1: Q8_1 blocks of P.mixed, quantised once per site
    void* ssm_o_q8;            // §44.32: 96 Q8_1 blocks of P.ssm_o, built by the producer kernel
    void* attn_o_q8;           // §44.32: 96 Q8_1 blocks of P.attn_o, built by the producer kernel
    int s2_mask;               // §44.32: GX_S2_MASK bits (1 compact dense, 2 producer x_q8, 4 batch compact)
    void* xn_q8;               // 44.34: BlockQ8_1[320] of P.xn (15.4 KB) for 2-bar sdot4 Q8 HC
    int s4_mask;               // 44.34: cached GX_S4_MASK
    unsigned* ar_grp_done;   // §44.36: 4-group folded AR arrival counters (reset in reset_state!)

    int* errflag;
    int s1_mask;               // §44.31: GX_S1_MASK bits (1 head HC, 2 ibq coop, 4 top10, 8 multi-CU AR)
    int ar_bf16;               // 44.14: 1 = bf16-packed peer payload (5,120 B)
    int ar_old;                // 45.3 A/B: 1 = shipped baseline AR spin (GX_AR_OLD=1)
    unsigned* ar_warm_peer;    // 45.3: peer-side unused pinned word for the link warm store
    unsigned long long* ar_prof;   // 44.14 GX_AR_PROF: [kArRing][8] wall_clock64 taps
    // 44.57 Phase 4B-2: 3-tier paged KV. ring == nullptr keeps every 2-tier path byte-identical.
    gxt3::KvPagerDev kv_pager;
    int32_t* kv_page_slot;     // [qsa_layer][page] -> Tier-1 slot (negative = not resident)
    int qsa_layer;
    int8_t* k8_pool;           // full per-card paged pool bases (per-layer + batch slicing)
    int8_t* v8_pool;
    int32_t* pslot_pool;
    int kv_pager_unspilled;    // §52.1: 1 when Tier-1 VRAM is 1:1 identity-mapped & unspilled
    // §45.2: plain-CPU-RAM cold-expert doorbell.  ring == nullptr (the Args{} default) keeps every
    // existing PCIe-mapped-host path byte-identical; only --cpu-moe-cold wires it.
    gx::cpumoe::CpuMoeDev cpu_moe;
    uint64_t cpu_moe_layer_mask; // §50.4 H18: bit L set iff immutable nhost_l[L] > 0 (kLayers <= 64)
    // Roadmap v4 Wave 6C.2 (§48.3b): optional DFlash-2 5-layer raw-R HC-mean tap (Card 0).
    float* df2_tap;
    int df2_n_taps;
    int df2_tap_entry[8];
    int df2_tap_block_input;
    // Roadmap v4 Wave 7A.2 (§49.2): provably 0-ULP Q8_0 bit-plane greedy lm_head (graph-safe).
    const gx_bp4::Bp4LmHead* bp4;
    int bp4_greedy;
};
static_assert(sizeof(Args) == 1120 && alignof(Args) == 8,
              "v0.3.0 Wave-A invariant: sizeof(Args) must remain byte-identical to v0.2.1");

// Roadmap v6 Phase 4 (§54, v0.2.1 -> v0.5.0): Multi-slot state descriptor for continuous batching
// (--max-batch B, 1 <= B <= 32). Kept strictly outside `Args` so sizeof(Args) and all B==1 /
// speculative kernel kernargs/ISA remain 100% byte-identical.
static constexpr int kMaxBatchSlots = 32;
static_assert(gx::vis::kMaxMropeSlots == kMaxBatchSlots,
              "v0.3.5 invariant: kMaxMropeSlots must match kMaxBatchSlots");

struct SlotDevState {
    float*    conv_base;   // [kLayers * kGdnQkvLoc * 4]
    float*    ssm_base;    // [kLayers * kLocVHeads * 128 * 128]
    float*    ple_hist;    // [kD * kPleHist]
    __half*   kc;          // [kQsaSlots * kKvSlotElems] (when kv_i8 == 0)
    __half*   vc;          // [kQsaSlots * kKvSlotElems] (when kv_i8 == 0)
    int8_t*   k8;          // [kQsaSlots * kv_res * kLocKvHeads * kcs] (when kv_i8 != 0)
    int8_t*   v8;
    __half*   ks;          // [kQsaSlots * kv_res * kLocKvHeads * ksh]
    __half*   vs;
    int8_t*   k8h;         // [kQsaSlots * (kv_max - kv_res) * kLocKvHeads * kcs] (optional mapped host)
    int8_t*   v8h;
    __half*   ksh;
    __half*   vsh;
    __half*   idx_pool;    // [kQsaSlots * (idx_blocks + 1) * 128] (optional --qsa-indexer 1)
    float*    idx_dead;    // [kQsaSlots * 128]
    float*    idx_tail;    // [kQsaSlots * 3 * 128]
};

struct MultiSlotDesc {
    const SlotDevState* slots;   // device array [max_slots]
    const int*          slot_t;  // device array [T], each entry in [0, max_slots)
    int                 max_slots;
    int                 pad_;
};

static_assert(gx::ActiveSpec::kLayers <= 64, "cpu_moe_layer_mask requires kLayers <= 64");
static inline bool cpu_moe_layer_on(const Args& P, const LayerAddr& A, int L_idx) {
#if GX_ACTIVE_IS_GLIMMER15
    (void)P; (void)A; (void)L_idx;
    return false;
#else
    return P.cpu_moe.ring != nullptr && A.ex_gb != 0 &&
           L_idx >= 0 && L_idx < 64 && (((P.cpu_moe_layer_mask >> L_idx) & 1ull) != 0ull);
#endif
}
static inline bool nvme_moe_layer_on(const Args& P, int L_idx) {
#if GX_ACTIVE_IS_GLIMMER15
    (void)P; (void)L_idx;
    return false;
#else
    return P.cpu_moe.ring != nullptr && P.cpu_moe.ring->t4_ring != nullptr &&
           L_idx >= 0 && L_idx < 64 && (((P.cpu_moe.ring->t4_layer_mask >> L_idx) & 1ull) != 0ull);
#endif
}

// Wave 6C.2 (§48.3b) + Stage 3C: float4-vectorized 5-layer raw-R HC-mean tap kernels (0-ULP, 0 LDS, 0 spills).
__global__ void __launch_bounds__(256, 4)
k_df2_tap_hc_mean_t1(const float* __restrict__ R, float* __restrict__ dst) {
    GX_KACQ();
    static_assert((kEmbd & 3) == 0, "kEmbd must be multiple of 4");
    const int i = (int)blockIdx.x * 256 + (int)threadIdx.x;
    if (i < (kEmbd >> 2)) {
        constexpr int kEmbd4 = kEmbd >> 2;
        const float4* R4 = (const float4*)R;
        float ax = 0.0f, ay = 0.0f, az = 0.0f, aw = 0.0f;
#pragma unroll
        for (int c = 0; c < kHc; ++c) {
            const float4 v = R4[(size_t)c * (size_t)kEmbd4 + (size_t)i];
            ax += v.x; ay += v.y; az += v.z; aw += v.w;
        }
        const float inv = 1.0f / (float)kHc;
        ((float4*)dst)[i] = make_float4(ax * inv, ay * inv, az * inv, aw * inv);
    }
}

__global__ void __launch_bounds__(256, 4)
k_df2_tap_hc_mean_b(const float* __restrict__ R_t, float* __restrict__ dst_base,
                    int n_taps, int tap_idx) {
    GX_KACQ();
    static_assert((kEmbd & 3) == 0, "kEmbd must be multiple of 4");
    const int i = (int)blockIdx.x * 256 + (int)threadIdx.x;
    const int t = (int)blockIdx.y;
    if (i < (kEmbd >> 2)) {
        constexpr int kEmbd4 = kEmbd >> 2;
        const float4* R4 = (const float4*)(R_t + (size_t)t * (size_t)kD);
        float ax = 0.0f, ay = 0.0f, az = 0.0f, aw = 0.0f;
#pragma unroll
        for (int c = 0; c < kHc; ++c) {
            const float4 v = R4[(size_t)c * (size_t)kEmbd4 + (size_t)i];
            ax += v.x; ay += v.y; az += v.z; aw += v.w;
        }
        const float inv = 1.0f / (float)kHc;
        ((float4*)(dst_base + ((size_t)t * (size_t)n_taps + (size_t)tap_idx) * (size_t)kEmbd))[i] =
            make_float4(ax * inv, ay * inv, az * inv, aw * inv);
    }
}

// §50.2 + Stage 3C: float4-vectorized RadixArk Qwen4-35B-A3B-DFlash2 block-input tap kernels.
__global__ void __launch_bounds__(256, 4)
k_df2_tap_copy_t1(const float* __restrict__ mixed, float* __restrict__ dst) {
    GX_KACQ();
    static_assert((kEmbd & 3) == 0, "kEmbd must be multiple of 4");
    const int i = (int)blockIdx.x * 256 + (int)threadIdx.x;
    if (i < (kEmbd >> 2)) ((float4*)dst)[i] = ((const float4*)mixed)[i];
}

__global__ void __launch_bounds__(256, 4)
k_df2_tap_copy_b(const float* __restrict__ mixed_t, float* __restrict__ dst_base,
                 int n_taps, int tap_idx) {
    GX_KACQ();
    static_assert((kEmbd & 3) == 0, "kEmbd must be multiple of 4");
    const int i = (int)blockIdx.x * 256 + (int)threadIdx.x;
    const int t = (int)blockIdx.y;
    if (i < (kEmbd >> 2)) {
        ((float4*)(dst_base + ((size_t)t * (size_t)n_taps + (size_t)tap_idx) * (size_t)kEmbd))[i] =
            ((const float4*)(mixed_t + (size_t)t * (size_t)kEmbd))[i];
    }
}

// ---------------------------------------------------------------- int8 KV accessors (§44.22 + Wave 7A kLocKvHeads)
// One cell = kLocKvHeads x (256 codes + four f16 scales), interleaved [pos][kvh] so kLocKvHeads==1
// compiles to 100% bit-identical ISA on TP=2 while cleanly supporting kLocKvHeads==2 on TP=1!
static constexpr int kLocKvHeads = gx::ActiveSpec::kLocKvHeads;
static constexpr float kShScale = (gx::ActiveSpec::kTP > 1) ? 0.5f : 1.0f;
__device__ __host__ __forceinline__ bool tp_owns_expert(int m, int rank) {
    if constexpr (gx::ActiveSpec::kTP > 1) return (m & 1) == rank;
    return true;
}
__device__ __host__ __forceinline__ int tp_local_expert(int m) {
    if constexpr (gx::ActiveSpec::kTP > 1) return m >> 1;
    return m;
}
GXK int kv_local_head(int qh) {
    if constexpr (kLocKvHeads == 1) return 0;
    else return qh / gx::ActiveSpec::kGqaRatio;
}
// Wave 7B (§49.3): NVFP4 KV (`kv_i8 == 2`, E2M1+UE4M3 G=16) is restricted strictly to
// Qwen4-35B (`kEmbd <= 2048`); QFN keeps `--kv int8` as its hard floor with 0 ISA change.
// Layout per 256-dim vector: `k8/v8` = 128 B packed nibbles; `ks/vs` = 10 x __half (20 B =
// 16 x UE4M3 block scales at bytes 0..15 + 4-byte aligned FP32 `cell_sc` at bytes 16..19).
static constexpr bool kAllowNvfp4Kv = gx::ActiveSpec::kAllowNvfp4Kv;
static __host__ __device__ __forceinline__ size_t kv_code_stride(int kv_i8) {
    if constexpr (kAllowNvfp4Kv) return (kv_i8 == 2) ? (size_t)(kHeadDim >> 1) : (size_t)kHeadDim;
    (void)kv_i8;
    return (size_t)kHeadDim;
}
static __host__ __device__ __forceinline__ size_t kv_sc_halves(int kv_i8) {
    if constexpr (kAllowNvfp4Kv) return (kv_i8 == 2) ? (size_t)10 : (size_t)4;
    (void)kv_i8;
    return (size_t)4;
}
static __host__ __device__ __forceinline__ int kv_fp16_head(const Args& P, int kvh) {
    if constexpr (kLocKvHeads == 1) return P.rank;
    return kvh;
}
GXK const int8_t* kv8_k(const Args& P, int pos, int kvh = 0) {
    const int kh = (kLocKvHeads == 1) ? 0 : kvh;
    const size_t cs = kv_code_stride(P.kv_i8);
    if (P.kv_page_slot != nullptr) {   // 44.57: Tier-1 page arena; negatives clamp to slot 0
        const int s_ = P.kv_page_slot[pos >> 3];
        const int slot = (s_ >= 0) ? s_ : 0;
        return P.k8 + (((size_t)slot * 8 + (size_t)(pos & 7)) * (size_t)kLocKvHeads + (size_t)kh) * cs;
    }
    return pos < P.kv_res
        ? P.k8 + ((size_t)pos * (size_t)kLocKvHeads + (size_t)kh) * cs
        : P.k8h + ((size_t)(pos - P.kv_res) * (size_t)kLocKvHeads + (size_t)kh) * cs;
}
GXK const int8_t* kv8_v(const Args& P, int pos, int kvh = 0) {
    const int kh = (kLocKvHeads == 1) ? 0 : kvh;
    const size_t cs = kv_code_stride(P.kv_i8);
    if (P.kv_page_slot != nullptr) {
        const int s_ = P.kv_page_slot[pos >> 3];
        const int slot = (s_ >= 0) ? s_ : 0;
        return P.v8 + (((size_t)slot * 8 + (size_t)(pos & 7)) * (size_t)kLocKvHeads + (size_t)kh) * cs;
    }
    return pos < P.kv_res
        ? P.v8 + ((size_t)pos * (size_t)kLocKvHeads + (size_t)kh) * cs
        : P.v8h + ((size_t)(pos - P.kv_res) * (size_t)kLocKvHeads + (size_t)kh) * cs;
}
// Four f16 scales per 256-value vector for int8, or 10 half-slots (20 B: 16 UE4M3 + FP32 gsc) for nvfp4.
GXK const __half* kv8_ksp(const Args& P, int pos, int kvh = 0) {
    const int kh = (kLocKvHeads == 1) ? 0 : kvh;
    const size_t sh = kv_sc_halves(P.kv_i8);
    if (P.kv_page_slot != nullptr) return P.ks + ((size_t)pos * (size_t)kLocKvHeads + (size_t)kh) * sh;
    return pos < P.kv_res
        ? P.ks + ((size_t)pos * (size_t)kLocKvHeads + (size_t)kh) * sh
        : P.ksh + ((size_t)(pos - P.kv_res) * (size_t)kLocKvHeads + (size_t)kh) * sh;
}
GXK const __half* kv8_vsp(const Args& P, int pos, int kvh = 0) {
    const int kh = (kLocKvHeads == 1) ? 0 : kvh;
    const size_t sh = kv_sc_halves(P.kv_i8);
    if (P.kv_page_slot != nullptr) return P.vs + ((size_t)pos * (size_t)kLocKvHeads + (size_t)kh) * sh;
    return pos < P.kv_res
        ? P.vs + ((size_t)pos * (size_t)kLocKvHeads + (size_t)kh) * sh
        : P.vsh + ((size_t)(pos - P.kv_res) * (size_t)kLocKvHeads + (size_t)kh) * sh;
}
GXK float kv8_ks(const Args& P, int pos, int g, int kvh = 0) { return __half2float(kv8_ksp(P, pos, kvh)[g]); }
GXK float kv8_vs(const Args& P, int pos, int g, int kvh = 0) { return __half2float(kv8_vsp(P, pos, kvh)[g]); }

// 44.57 Phase 4B-2: paged write-side addresses (same slot math, same negative-slot clamp).
GXK int8_t* kv8_kw(const Args& P, int pos, int kvh = 0) {
    const int kh = (kLocKvHeads == 1) ? 0 : kvh;
    const size_t cs = kv_code_stride(P.kv_i8);
    if (P.kv_page_slot != nullptr) {
        const int s_ = P.kv_page_slot[pos >> 3];
        const int slot = (s_ >= 0) ? s_ : 0;
        return P.k8 + (((size_t)slot * 8 + (size_t)(pos & 7)) * (size_t)kLocKvHeads + (size_t)kh) * cs;
    }
    return pos < P.kv_res
        ? P.k8 + ((size_t)pos * (size_t)kLocKvHeads + (size_t)kh) * cs
        : P.k8h + ((size_t)(pos - P.kv_res) * (size_t)kLocKvHeads + (size_t)kh) * cs;
}
GXK int8_t* kv8_vw(const Args& P, int pos, int kvh = 0) {
    const int kh = (kLocKvHeads == 1) ? 0 : kvh;
    const size_t cs = kv_code_stride(P.kv_i8);
    if (P.kv_page_slot != nullptr) {
        const int s_ = P.kv_page_slot[pos >> 3];
        const int slot = (s_ >= 0) ? s_ : 0;
        return P.v8 + (((size_t)slot * 8 + (size_t)(pos & 7)) * (size_t)kLocKvHeads + (size_t)kh) * cs;
    }
    return pos < P.kv_res
        ? P.v8 + ((size_t)pos * (size_t)kLocKvHeads + (size_t)kh) * cs
        : P.v8h + ((size_t)(pos - P.kv_res) * (size_t)kLocKvHeads + (size_t)kh) * cs;
}
GXK __half* kv8_ksw(const Args& P, int pos, int kvh = 0) {
    const int kh = (kLocKvHeads == 1) ? 0 : kvh;
    const size_t sh = kv_sc_halves(P.kv_i8);
    if (P.kv_page_slot != nullptr) return P.ks + ((size_t)pos * (size_t)kLocKvHeads + (size_t)kh) * sh;
    return pos < P.kv_res
        ? P.ks + ((size_t)pos * (size_t)kLocKvHeads + (size_t)kh) * sh
        : P.ksh + ((size_t)(pos - P.kv_res) * (size_t)kLocKvHeads + (size_t)kh) * sh;
}
GXK __half* kv8_vsw(const Args& P, int pos, int kvh = 0) {
    const int kh = (kLocKvHeads == 1) ? 0 : kvh;
    const size_t sh = kv_sc_halves(P.kv_i8);
    if (P.kv_page_slot != nullptr) return P.vs + ((size_t)pos * (size_t)kLocKvHeads + (size_t)kh) * sh;
    return pos < P.kv_res
        ? P.vs + ((size_t)pos * (size_t)kLocKvHeads + (size_t)kh) * sh
        : P.vsh + ((size_t)(pos - P.kv_res) * (size_t)kLocKvHeads + (size_t)kh) * sh;
}
GXK void kv4_store_pair(const Args& P, const float* k_in, const float* v_in, int pos, int kvh = 0) {
    if constexpr (kAllowNvfp4Kv) {
        const int tid = (int)threadIdx.x;
        if (tid < 32) {
            uint8_t* kc = reinterpret_cast<uint8_t*>(kv8_kw(P, pos, kvh));
            uint8_t* vc = reinterpret_cast<uint8_t*>(kv8_vw(P, pos, kvh));
            uint8_t* ks = reinterpret_cast<uint8_t*>(kv8_ksw(P, pos, kvh));
            uint8_t* vs = reinterpret_cast<uint8_t*>(kv8_vsw(P, pos, kvh));
            gx::nvfp4::pack_kv256_warp(k_in, v_in,
                                       kc, ks, reinterpret_cast<float*>(ks + 16),
                                       vc, vs, reinterpret_cast<float*>(vs + 16), tid);
        }
    } else {
        (void)P; (void)k_in; (void)v_in; (void)pos; (void)kvh;
    }
}
GXK float kv4_eff_sc(const __half* sp_h, int grp16) {
    const uint8_t* sp = reinterpret_cast<const uint8_t*>(sp_h);
    float gsc;
    __builtin_memcpy(&gsc, sp + 16, 4);
    return gsc * gx::nvfp4::ue4m3_to_f32(sp[grp16]);
}
GXK float kv4_nib_f32(uint32_t nib) {
    const uint32_t mag = __builtin_amdgcn_perm(gx::nvfp4::kE2m1Hi, gx::nvfp4::kE2m1Lo, (nib & 7u) << 8);
    const uint16_t h16 = (uint16_t)((mag | ((nib & 8u) << 12)) & 0xFFFFu);
    _Float16 h;
    __builtin_memcpy(&h, &h16, 2);
    return (float)h;
}
GXK float kv4_elem_at(const int8_t* codes_i8, const __half* sp_h, int dim) {
    const uint8_t byte = reinterpret_cast<const uint8_t*>(codes_i8)[dim >> 1];
    const uint32_t nib = (dim & 1) ? ((uint32_t)byte >> 4) : ((uint32_t)byte & 0xFu);
    return kv4_eff_sc(sp_h, dim >> 4) * kv4_nib_f32(nib);
}
GXK void kv4_load_lane8(const int8_t* codes_i8, const __half* sp_h, int lane, float out[8]) {
    const uint8_t* cr = reinterpret_cast<const uint8_t*>(codes_i8);
    const uint8_t* sp = reinterpret_cast<const uint8_t*>(sp_h);
    float gsc;
    __builtin_memcpy(&gsc, sp + 16, 4);
    const int g_hi = lane >> 4;
    const int l_odd = lane & 1;
    const int byte_off = lane >> 1;
#pragma unroll
    for (int u = 0; u < 8; ++u) {
        const uint8_t byte = cr[(u << 4) + byte_off];
        const uint32_t nib = l_odd ? ((uint32_t)byte >> 4) : ((uint32_t)byte & 0xFu);
        out[u] = (gsc * gx::nvfp4::ue4m3_to_f32(sp[(u << 1) + g_hi])) * kv4_nib_f32(nib);
    }
}
GXK void kv4_unpack_g16(uint32_t w0, uint32_t w1, float sc, _Float16* dst16) {
    const gx::nvfp4::v2f16 p0 = gx::nvfp4::unpack_e2m1_pair_f16(w0 & 0xFFu);
    const gx::nvfp4::v2f16 p1 = gx::nvfp4::unpack_e2m1_pair_f16((w0 >> 8) & 0xFFu);
    const gx::nvfp4::v2f16 p2 = gx::nvfp4::unpack_e2m1_pair_f16((w0 >> 16) & 0xFFu);
    const gx::nvfp4::v2f16 p3 = gx::nvfp4::unpack_e2m1_pair_f16((w0 >> 24) & 0xFFu);
    const gx::nvfp4::v2f16 p4 = gx::nvfp4::unpack_e2m1_pair_f16(w1 & 0xFFu);
    const gx::nvfp4::v2f16 p5 = gx::nvfp4::unpack_e2m1_pair_f16((w1 >> 8) & 0xFFu);
    const gx::nvfp4::v2f16 p6 = gx::nvfp4::unpack_e2m1_pair_f16((w1 >> 16) & 0xFFu);
    const gx::nvfp4::v2f16 p7 = gx::nvfp4::unpack_e2m1_pair_f16((w1 >> 24) & 0xFFu);
    dst16[ 0] = (_Float16)(sc * (float)p0[0]); dst16[ 1] = (_Float16)(sc * (float)p0[1]);
    dst16[ 2] = (_Float16)(sc * (float)p1[0]); dst16[ 3] = (_Float16)(sc * (float)p1[1]);
    dst16[ 4] = (_Float16)(sc * (float)p2[0]); dst16[ 5] = (_Float16)(sc * (float)p2[1]);
    dst16[ 6] = (_Float16)(sc * (float)p3[0]); dst16[ 7] = (_Float16)(sc * (float)p3[1]);
    dst16[ 8] = (_Float16)(sc * (float)p4[0]); dst16[ 9] = (_Float16)(sc * (float)p4[1]);
    dst16[10] = (_Float16)(sc * (float)p5[0]); dst16[11] = (_Float16)(sc * (float)p5[1]);
    dst16[12] = (_Float16)(sc * (float)p6[0]); dst16[13] = (_Float16)(sc * (float)p6[1]);
    dst16[14] = (_Float16)(sc * (float)p7[0]); dst16[15] = (_Float16)(sc * (float)p7[1]);
}
GXK void kv8_store(const float* x, int8_t* dst, __half* sc, int n) {
    const int tid = (int)threadIdx.x;                  // one value per thread
    const int g = tid >> 6, e = tid & 63;
    const float v = x[(g << 6) + e];
    float a = fabsf(v);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) a = fmaxf(a, __shfl_xor(a, o));
    __shared__ float wmax[8];                          // one amax per warp
    __shared__ __half sbuf[4];
    if ((tid & 31) == 0) wmax[tid >> 5] = a;
    __syncthreads();
    if (tid < 4) {
        const float am = fmaxf(wmax[2 * tid], wmax[2 * tid + 1]);
        const __half s16 = __float2half(am * (1.0f / 127.0f));
        sbuf[tid] = s16;
        sc[tid] = s16;
    }
    __syncthreads();
    const float sf = __half2float(sbuf[g]);
    int q = 0;
    if (sf > 0.0f) {
        q = (int)__float2int_rn(v / sf);
        q = q < -127 ? -127 : (q > 127 ? 127 : q);
    }
    dst[(g << 6) + e] = (int8_t)q;
}

// §44.22: one K cell dotted against the q row (lane-strided 256 / 32), fp16 or int8 tier.
GXK float kv_cell_dot(const Args& P, const float* q, int cell, int lane, int kvh = 0) {
    float s = 0.0f;
    if (P.kv_i8) {
        if constexpr (kAllowNvfp4Kv) {
            if (P.kv_i8 == 2) {
                float kf[8];
                kv4_load_lane8(kv8_k(P, cell, kvh), kv8_ksp(P, cell, kvh), lane, kf);
#pragma unroll
                for (int u = 0; u < 8; ++u) s = fmaf(q[u * 32 + lane], kf[u], s);
                return s;
            }
        }
        const int8_t* kr = kv8_k(P, cell, kvh);
        const __half* sh = kv8_ksp(P, cell, kvh);
        const float sg0 = __half2float(sh[0]), sg1 = __half2float(sh[1]);
        const float sg2 = __half2float(sh[2]), sg3 = __half2float(sh[3]);
        const float sg[4] = {sg0, sg1, sg2, sg3};
#pragma unroll
        for (int u = 0; u < kHeadDim / 32; ++u) {
            const int dd = u * 32 + lane;
            s = fmaf(q[dd], sg[u >> 1] * (float)kr[dd], s);
        }
    } else {
        const __half* kr = P.kc + ((size_t)kv_fp16_head(P, kvh) * kMaxPos + (size_t)cell) * kHeadDim;
#pragma unroll
        for (int u = 0; u < kHeadDim / 32; ++u) {
            const int dd = u * 32 + lane;
            s = fmaf(q[dd], __half2float(kr[dd]), s);
        }
    }
    return s;
}

// §44.22: one V element of one cell, fp16 or int8 tier.
GXK float kv_cell_v(const Args& P, int cell, int dim, int kvh = 0) {
    if (P.kv_i8) {
        if constexpr (kAllowNvfp4Kv) {
            if (P.kv_i8 == 2) return kv4_elem_at(kv8_v(P, cell, kvh), kv8_vsp(P, cell, kvh), dim);
        }
        return kv8_vs(P, cell, dim >> 6, kvh) * (float)kv8_v(P, cell, kvh)[dim];
    }
    return __half2float(P.vc[((size_t)kv_fp16_head(P, kvh) * kMaxPos + (size_t)cell) * kHeadDim + dim]);
}

// ---------------------------------------------------------------- HC read
__global__ void k_hc_rms(float* R, const float* gamma, float* out, float* rs) {
    GX_KACQ();
    const int c = blockIdx.x;
    const float* xs = R + (size_t)c * kEmbd;
    float* os = out + (size_t)c * kEmbd;
    float ss = 0.0f;
#pragma unroll 4
    for (int i = threadIdx.x; i < kEmbd; i += blockDim.x) ss = fmaf(xs[i], xs[i], ss);
    ss = block_red(ss);
    __shared__ float r;
    if (threadIdx.x == 0) { r = rsqrtf(ss / (float)kEmbd + kRmsEps); if (rs) rs[c] = r; }
    __syncthreads();
#pragma unroll 4
    for (int i = threadIdx.x; i < kEmbd; i += blockDim.x)
        os[i] = xs[i] * r * gamma[(size_t)c * kEmbd + i];
}

// inject: 4 dots over the FULL 10240-wide xn, computed from the replicated R so
// both cards get bit-identical values without any exchange.
__global__ void k_hc_inject(Args P) {
    GX_KACQ();
    const int c = blockIdx.x;
    const uint16_t* row = (const uint16_t*)P.lay[0].hc_inj[P.hc_site] + (size_t)c * kD;
    float s = 0.0f;
    for (int i = threadIdx.x; i < kD; i += blockDim.x) {
        const int st = i / kEmbd;                    // stream index (NOT i/2048!)
        const float xn = P.R[i] * P.rs[st] * ((const float*)P.lay[0].hc_norm[P.hc_site])[i];
        s = fmaf(bf2f(row[i]), xn, s);
    }
    s = block_red(s);
    if (threadIdx.x == 0) P.inject[c] = s;
}

// 44.7 Step 5: gated + mixed + inject as ONE node (3 -> 1 launch per HC site, i.e. 288
// fewer graph nodes per token at 2.45 us each). The three are mutually independent -- the
// gated/mixed pair needs only xn/gate, inject needs only R/rs/hc_norm/hc_inj -- so they can
// share a launch with the inject blocks appended after the gated/mixed blocks, no grid sync.
// 128 threads on purpose: block_red's tree order must stay bit-identical to k_hc_inject's.
__global__ void k_hc_tail(Args P) {
    GX_KACQ();
    const int nb = kEmbd / 128;   // 20 blocks of gated+mixed, then kHc of inject
    const int bx = (int)blockIdx.x;
    if (bx < nb) {
        for (int d = bx * 128 + (int)threadIdx.x; d < kEmbd; d += nb * 128) {
            float m = 0.0f;
#pragma unroll
            for (int c = 0; c < kHc; ++c) {
                const int i = c * kEmbd + d;
                const float g = P.xn[i] * sigm_f(P.gate[i]);
                P.gated[i] = g;
                m += g;
            }
            P.mixed[d] = 0.25f * m;
        }
    } else {
        const int c = bx - nb;
        const uint16_t* row = (const uint16_t*)P.lay[0].hc_inj[P.hc_site] + (size_t)c * kD;
        const float* nrm = (const float*)P.lay[0].hc_norm[P.hc_site];
        int i = (int)threadIdx.x;
        int st = i / kEmbd;                            // stream index (NOT i/2048!)
        int lim = (st + 1) * kEmbd;                    // 128 < kEmbd: at most one bump/step
        float s = 0.0f;
#pragma unroll 4
        for (; i < kD; i += 128) {
            if (i >= lim) { ++st; lim += kEmbd; }
            const float xn = P.R[i] * P.rs[st] * nrm[i];
            s = fmaf(bf2f(row[i]), xn, s);
        }
        s = block_red(s);
        if (threadIdx.x == 0) P.inject[c] = s;
    }
}

// hc_write: R[i] += block_out[i % 2560] * 2 * sigmoid(inject[i / 2560] / 4)
// §44.9 dispatch-floor probe: a launch that touches nothing.  Injected with --pad to
// measure the marginal cost of one extra graph node (HIP graph node dispatch + ramp).
__global__ void k_nop(int* out) {
    GX_KACQ();
    if (threadIdx.x > blockDim.x) out[0] = 1;
}

__global__ void k_hc_write(Args P) {
    GX_KACQ();
    for (int i = threadIdx.x + blockIdx.x * blockDim.x; i < kD;
         i += blockDim.x * gridDim.x) {
        const int c = i / kEmbd;
        const int d = i - c * kEmbd;
        P.R[i] += P.block_out[d] * 2.0f * sigm_f(P.inject[c] * 0.25f);
    }
}

// ---------------------------------------------------------------- device-wide grid barrier
// The 96 decode sites are a strict dependency chain, but each individual projection pair is a
// 1-D chain of cheap launches.  Profiling showed the per-launch dispatch gap, not bytes, sets the
// price of these shapes (MoE: 81 us/layer of launch+duration against ~14 us of DRAM work), so the
// cheapest win is to fold neighbouring launches into one co-resident grid and separate the phases
// with a barrier instead of a kernel boundary.  Sense-reversing, so back-to-back uses in the same
// kernel cannot lose a generation; the counter is reset by the last arriver before the generation
// flips.  ALL blocks must be co-resident (the launchers size the grid accordingly).
static __device__ unsigned int g_gbar_cnt = 0u;
static __device__ unsigned int g_gbar_gen = 0u;

__device__ __forceinline__ void grid_barrier(int* errflag) {
    __syncthreads();
    if (threadIdx.x == 0) {
        volatile unsigned int* pgen = &g_gbar_gen;
        const unsigned int my = *pgen;
        __threadfence();
        if ((int)atomicAdd(&g_gbar_cnt, 1u) == (int)gridDim.x - 1) {
            g_gbar_cnt = 0u;
            __threadfence();
            atomicAdd(&g_gbar_gen, 1u);
        } else {
            const unsigned long long t0 = wall_clock64();
            while (*pgen == my) {
                if (spin_expired(t0, kSpinLimit)) { *errflag = 1; break; }
            }
        }
    }
    __syncthreads();
}

// ---------------------------------------------------------------- router (one launch)
// §44.9: k_router_gemv + k_router_top10 collapsed into ONE co-resident launch (64 blocks = 2.3 us
// of dispatch plus ~10 us of inter-kernel gap per layer for a 512x2560 dot and a 512-element
// selection).  Block 0 also absorbs the shared-expert gate scalar (k_sh_gate), which is a 1-block
// 2560-dot that existed only to own a graph node.
__global__ void k_router_fused(Args P) {
    GX_KACQ();
    const uint16_t* W = (const uint16_t*)P.lay[0].router;
    const int nw = (int)((blockDim.x * gridDim.x) >> 5);
    const int wid = (int)((blockIdx.x * blockDim.x + threadIdx.x) >> 5);
    const int lane = (int)(threadIdx.x & 31);
    for (int r = wid; r < 512; r += nw) {
        const uint4* row = (const uint4*)(W + (size_t)r * kEmbd);
        float s0 = 0.0f, s1 = 0.0f;
#pragma unroll
        for (int it = 0; it < kEmbd / 8 / 32; ++it) {
            const int v = it * 32 + lane;
            const uint4 w = row[v];
            const float4 xa = *(const float4*)(P.mixed + 8 * v);
            const float4 xb = *(const float4*)(P.mixed + 8 * v + 4);
            s0 = fmaf(bf2f((uint16_t)(w.x & 0xFFFFu)), xa.x, s0);
            s1 = fmaf(bf2f((uint16_t)(w.x >> 16)), xa.y, s1);
            s0 = fmaf(bf2f((uint16_t)(w.y & 0xFFFFu)), xa.z, s0);
            s1 = fmaf(bf2f((uint16_t)(w.y >> 16)), xa.w, s1);
            s0 = fmaf(bf2f((uint16_t)(w.z & 0xFFFFu)), xb.x, s0);
            s1 = fmaf(bf2f((uint16_t)(w.z >> 16)), xb.y, s1);
            s0 = fmaf(bf2f((uint16_t)(w.w & 0xFFFFu)), xb.z, s0);
            s1 = fmaf(bf2f((uint16_t)(w.w >> 16)), xb.w, s1);
        }
        float s = warp_red(s0 + s1);
        if (lane == 0) P.router_logits[r] = s;
    }
    grid_barrier(P.errflag);
    if (blockIdx.x != 0) return;

    const int t = (int)threadIdx.x;
    const int nthr = (int)blockDim.x;
    __shared__ float lg[512];
    // shared-expert gate scalar (§44.9: was its own 1-block node)
    {
        const uint16_t* gi = (const uint16_t*)P.lay[0].sh_inp;
        __shared__ float red[8];
        float acc = 0.0f;
        for (int i = t; i < kEmbd; i += nthr) acc = fmaf(bf2f(gi[i]), P.mixed[i], acc);
        acc = warp_red(acc);
        if (lane == 0) red[t >> 5] = acc;
        __syncthreads();
        if (t == 0) {
            float s = 0.0f;
            for (int w = 0; w < (int)(nthr >> 5); ++w) s += red[w];
            P.sh_gate[0] = sigm_f(s);
        }
    }
    for (int i = t; i < 512; i += nthr) lg[i] = P.router_logits[i];
    __syncthreads();
    if (t < 32) {
        int ids[kTopK > 0 ? kTopK : 1];
        float pw[kTopK > 0 ? kTopK : 1];
#pragma unroll
        for (int k = 0; k < kTopK; ++k) {
            float bv = -3.402823466e+38f;
            int bi = 0;
            for (int i = t; i < 512; i += 32) {
                const float v = lg[i];
                if (v > bv || (v == bv && i < bi)) { bv = v; bi = i; }
            }
#pragma unroll
            for (int s = 16; s > 0; s >>= 1) {
                const float ov = __shfl_xor_sync(0xFFFFFFFFFFFFFFFFull, bv, s);
                const int oi = __shfl_xor_sync(0xFFFFFFFFFFFFFFFFull, bi, s);
                if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
            }
            if (t == 0) { ids[k] = bi; pw[k] = bv; lg[bi] = -3.402823466e+38f; }
            __syncwarp();
        }
        if (t == 0) {
            const float mx = pw[0];
            float w[kTopK > 0 ? kTopK : 1];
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
                // §45.1: ex_map permutes the owner GPU; router_ids keeps the GLOBAL id 0..511.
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

// 44.12: the fused router's tail (shared-expert gate scalar + FP32 top-10 + 10-exp softmax) as its
// own tiny launch.  k_router_fused paid two grid barriers for ONE 2.6 MB GEMV; profiling put the
// whole node at 27.4 us of which the barrier skew was ~15 us.  With the router weights in the
// lossless Q8_0 I8SoA form (gxi::gemv_i8soa, no barrier) plus this 1-block tail, the pair costs
// ~8 us and one extra graph node.  Identical arithmetic to the fused tail, so the oracle taps and
// the greedy chain are unchanged.
__global__ void k_router_tail(Args P) {
    GX_KACQ();
    const int t = (int)threadIdx.x;
    const int nthr = (int)blockDim.x;
    const int lane = (int)(t & 31);
    __shared__ float lg[512];
    // shared-expert gate scalar
    {
        const uint16_t* gi = (const uint16_t*)P.lay[0].sh_inp;
        __shared__ float red[8];
        float acc = 0.0f;
        for (int i = t; i < kEmbd; i += nthr) acc = fmaf(bf2f(gi[i]), P.mixed[i], acc);
        acc = warp_red(acc);
        if (lane == 0) red[t >> 5] = acc;
        __syncthreads();
        if (t == 0) {
            float s = 0.0f;
            for (int w = 0; w < (int)(nthr >> 5); ++w) s += red[w];
            P.sh_gate[0] = sigm_f(s);
        }
    }
    for (int i = t; i < 512; i += nthr) lg[i] = P.router_logits[i];
    __syncthreads();
    if (t < 32) {
        int ids[kTopK > 0 ? kTopK : 1];
        float pw[kTopK > 0 ? kTopK : 1];
#pragma unroll
        for (int k = 0; k < kTopK; ++k) {
            float bv = -3.402823466e+38f;
            int bi = 0;
            for (int i = t; i < 512; i += 32) {
                const float v = lg[i];
                if (v > bv || (v == bv && i < bi)) { bv = v; bi = i; }
            }
#pragma unroll
            for (int s = 16; s > 0; s >>= 1) {
                const float ov = __shfl_xor_sync(0xFFFFFFFFFFFFFFFFull, bv, s);
                const int oi = __shfl_xor_sync(0xFFFFFFFFFFFFFFFFull, bi, s);
                if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
            }
            if (t == 0) { ids[k] = bi; pw[k] = bv; lg[bi] = -3.402823466e+38f; }
            __syncwarp();
        }
        if (t == 0) {
            const float mx = pw[0];
            float w[kTopK > 0 ? kTopK : 1];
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
                // §45.1: ex_map permutes the owner GPU; router_ids keeps the GLOBAL id 0..511.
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

__global__ void k_router_gemv(Args P) {
    GX_KACQ();
    const uint16_t* W = (const uint16_t*)P.lay[0].router;
    const int nw = (int)((blockDim.x * gridDim.x) >> 5);
    const int wid = (int)((blockIdx.x * blockDim.x + threadIdx.x) >> 5);
    const int lane = (int)(threadIdx.x & 31);
    // §44.9: 8 bf16 per uint4 load.  The 2560-wide row is 10 vector loads per lane instead of
    // the 80 two-byte strided ones the §44.8 form issued, which is what kept this GEMV at
    // 9 GB/s (0.29 ms/token for 2.6 MB).
    for (int r = wid; r < 512; r += nw) {
        const uint4* row = (const uint4*)(W + (size_t)r * kEmbd);
        float s0 = 0.0f, s1 = 0.0f;
#pragma unroll
        for (int it = 0; it < kEmbd / 8 / 32; ++it) {
            const int v = it * 32 + lane;
            const uint4 w = row[v];
            const float4 xa = *(const float4*)(P.mixed + 8 * v);
            const float4 xb = *(const float4*)(P.mixed + 8 * v + 4);
            s0 = fmaf(bf2f((uint16_t)(w.x & 0xFFFFu)), xa.x, s0);
            s1 = fmaf(bf2f((uint16_t)(w.x >> 16)), xa.y, s1);
            s0 = fmaf(bf2f((uint16_t)(w.y & 0xFFFFu)), xa.z, s0);
            s1 = fmaf(bf2f((uint16_t)(w.y >> 16)), xa.w, s1);
            s0 = fmaf(bf2f((uint16_t)(w.z & 0xFFFFu)), xb.x, s0);
            s1 = fmaf(bf2f((uint16_t)(w.z >> 16)), xb.y, s1);
            s0 = fmaf(bf2f((uint16_t)(w.w & 0xFFFFu)), xb.z, s0);
            s1 = fmaf(bf2f((uint16_t)(w.w >> 16)), xb.w, s1);
        }
        float s = warp_red(s0 + s1);
        if (lane == 0) P.router_logits[r] = s;
    }
}

// hc_down: native bf16 [kLR][kD], one warp per output row (matches the oracle's
// gemv_quant over the same bf16 rows, so the only difference is f32 sum order).
// §44.7 Step 2 — Q4_0 / Q8_0 SoA hyper-connection projections.  The 96 HC site visits
// stream 1.258 GB/token/card of bf16, so shrinking the WEIGHTS is the only lever
// (bf16 13.1 MB/site, q8 3.32 MB/site, q4 1.76 MB/site).  Blob layout = codes first,
// then f16 scales[rows][cols/32]; the dense Q4_0 nibble pairing is kept (byte k of a
// 32-value block = value k | value k+16 << 4).
// down: one block (8 warps) per output row, each warp owns 1280 of the 10240 columns,
// 4 lanes per 32-value block, 8 values per lane from one 8-byte load.
// up: THREE rows per warp, one 32-value block per lane (10 lanes per row, 30-31 idle),
// so each lane owns a whole row segment and needs no cross-lane reduction.
// ---------------------------------------------------------------- HC read, one launch
// §44.10: k_hc_rms + k_hc_down + k_hc_up + k_hc_tail were FOUR launches per site (96 sites =
// 384 graph nodes) of 4.8 + 10.4 + 11.4 + 9.4 us.  Only ~19 us of that is the 13.1 MB the site
// actually streams, so two thirds of the cost was launch and gap.  They are one co-resident grid
// now, separated by three sense-reversing grid barriers.  The grid is sized from
// hipOccupancyMaxActiveBlocksPerMultiprocessor at launch (see hc_fused_grid()) so every block is
// resident and a barrier can never deadlock; the phases use grid-stride row loops.
__global__ void k_hc_read_fused(Args P) {
    GX_KACQ();
    const int tid = (int)threadIdx.x;
    const int lane = tid & 31;
    const int nthr = (int)blockDim.x;
    const int nw = (int)((blockDim.x * gridDim.x) >> 5);
    const int wid = (int)((blockIdx.x * blockDim.x + tid) >> 5);

    // ---- phase A: per-stream RMSNorm -> P.xn (kHc blocks, one stream each)
    if (blockIdx.x < kHc) {
        const int c = (int)blockIdx.x;
        const float* gamma = (const float*)P.lay[0].hc_norm[P.hc_site];
        const float* xs = P.R + (size_t)c * kEmbd;
        float* os = P.xn + (size_t)c * kEmbd;
        float ss = 0.0f;
#pragma unroll 4
        for (int i = tid; i < kEmbd; i += nthr) ss = fmaf(xs[i], xs[i], ss);
        ss = block_red(ss);
        __shared__ float r;
        if (tid == 0) { r = rsqrtf(ss / (float)kEmbd + kRmsEps); P.rs[c] = r; }
        __syncthreads();
#pragma unroll 4
        for (int i = tid; i < kEmbd; i += nthr)
            os[i] = xs[i] * r * gamma[(size_t)c * kEmbd + i];
    }
    grid_barrier(P.errflag);

    // ---- phase B: down [kLR][kD] bf16 -> lo[320] = silu(dot/4)
    // 44.12: this phase used to put ONE warp on each of the 320 rows, so only 320 of the grid's
    // ~1536 warps ever touched the 6.55 MB read and it ran at ~330 GB/s while phase C (8 rows per
    // warp) streamed at ~700 GB/s.  Every block now owns 2 rows with 4 warps each (320 rows over
    // 160 blocks) and combines the four partial sums in shared memory -- no extra barrier, no atomics.
    {
        const uint16_t* W = (const uint16_t*)P.lay[0].hc_down[P.hc_site];
        __shared__ float pb[8];
        if (tid < 8) pb[tid] = 0.0f;
        __syncthreads();
        const int lw = tid >> 5;
        const int part = lw & 3;
        // 44.13: grid-stride over rows.  Without the outer loop a grid below 160 blocks left
        // rows >= 2*gridDim uncomputed and phase C silently consumed a truncated lo[] (it showed
        // up as 7 token diffs at GX_HCGRID=96 while every gate still passed at 192).
        for (int row = (int)blockIdx.x * 2 + (lw >> 2); row < kLR;
             row += (int)gridDim.x * 2) {
            const uint4* rp = (const uint4*)(W + (size_t)row * kD);
            const int q4 = (kD / 4) / 8;            // 320 uint4 per quarter
            const int base = part * q4;
            float s = 0.0f;
#pragma unroll 4
            for (int i = base + lane; i < base + q4; i += 32) {
                const uint4 v = rp[i];
                const float* xb = P.xn + (size_t)i * 8;
                s = fmaf(bf2f((uint16_t)(v.x & 0xFFFFu)), xb[0], s);
                s = fmaf(bf2f((uint16_t)(v.x >> 16)), xb[1], s);
                s = fmaf(bf2f((uint16_t)(v.y & 0xFFFFu)), xb[2], s);
                s = fmaf(bf2f((uint16_t)(v.y >> 16)), xb[3], s);
                s = fmaf(bf2f((uint16_t)(v.z & 0xFFFFu)), xb[4], s);
                s = fmaf(bf2f((uint16_t)(v.z >> 16)), xb[5], s);
                s = fmaf(bf2f((uint16_t)(v.w & 0xFFFFu)), xb[6], s);
                s = fmaf(bf2f((uint16_t)(v.w >> 16)), xb[7], s);
            }
            s = warp_red(s);
            if (lane == 0) pb[lw] = s;
            __syncthreads();            // publish this row group before the next iteration
        }
        __syncthreads();
        if (lw < 2 && lane == 0) {
            const int r2 = (int)blockIdx.x * 2 + lw;
            if (r2 < kLR)
                P.lo[r2] = silu_f((pb[lw * 4] + pb[lw * 4 + 1] + pb[lw * 4 + 2] + pb[lw * 4 + 3]) * 0.25f);
        }
    }
    grid_barrier(P.errflag);

    // ---- phase C: up [kD][kLR] bf16 -> gate[10240] (8 rows per warp)
    {
        const uint16_t* W = (const uint16_t*)P.lay[0].hc_up[P.hc_site];
        for (int64_t r0 = (int64_t)wid * 8; r0 < kD; r0 += (int64_t)nw * 8) {
            const uint4* rp[8];
            float s[8];
#pragma unroll
            for (int q = 0; q < 8; ++q) {
                rp[q] = (const uint4*)(W + (size_t)(r0 + q) * kLR);
                s[q] = 0.0f;
            }
#pragma unroll 4
            for (int i = lane; i < kLR / 8; i += 32) {
                const float4 xa = *(const float4*)(P.lo + (size_t)i * 8);
                const float4 xc = *(const float4*)(P.lo + (size_t)i * 8 + 4);
                const float xb0 = xa.x, xb1 = xa.y, xb2 = xa.z, xb3 = xa.w;
                const float xb4 = xc.x, xb5 = xc.y, xb6 = xc.z, xb7 = xc.w;
#pragma unroll
                for (int q = 0; q < 8; ++q) {
                    const uint4 v = rp[q][i];
                    float t = s[q];
                    t = fmaf(bf2f((uint16_t)(v.x & 0xFFFFu)), xb0, t);
                    t = fmaf(bf2f((uint16_t)(v.x >> 16)), xb1, t);
                    t = fmaf(bf2f((uint16_t)(v.y & 0xFFFFu)), xb2, t);
                    t = fmaf(bf2f((uint16_t)(v.y >> 16)), xb3, t);
                    t = fmaf(bf2f((uint16_t)(v.z & 0xFFFFu)), xb4, t);
                    t = fmaf(bf2f((uint16_t)(v.z >> 16)), xb5, t);
                    t = fmaf(bf2f((uint16_t)(v.w & 0xFFFFu)), xb6, t);
                    t = fmaf(bf2f((uint16_t)(v.w >> 16)), xb7, t);
                    s[q] = t;
                }
            }
#pragma unroll
            for (int q = 0; q < 8; ++q) {
                const float t = warp_red(s[q]);
                if (lane == 0) P.gate[r0 + q] = t;
            }
        }
    }
    grid_barrier(P.errflag);

    // ---- phase D: gated + mixed (20 block-units) and inject (kHc block-units)
    const int nb = kEmbd / 128;
    for (int bx = (int)blockIdx.x; bx < nb + kHc; bx += (int)gridDim.x) {
        if (bx < nb) {
            for (int d = bx * 128 + tid; d < kEmbd; d += nb * 128) {
                float m = 0.0f;
#pragma unroll
                for (int c = 0; c < kHc; ++c) {
                    const int i = c * kEmbd + d;
                    const float g = P.xn[i] * sigm_f(P.gate[i]);
                    P.gated[i] = g;
                    m += g;
                }
                P.mixed[d] = 0.25f * m;
            }
        } else {
            const int c = bx - nb;
            const uint16_t* row =
                (const uint16_t*)P.lay[0].hc_inj[P.hc_site] + (size_t)c * kD;
            const float* nrm = (const float*)P.lay[0].hc_norm[P.hc_site];
            int i = tid;
            int st = i / kEmbd;
            int lim = (st + 1) * kEmbd;
            float s = 0.0f;
#pragma unroll 4
            for (; i < kD; i += nthr) {
                if (i >= lim) { ++st; lim += kEmbd; }
                const float xn = P.R[i] * P.rs[st] * nrm[i];
                s = fmaf(bf2f(row[i]), xn, s);
            }
            s = block_red(s);
            if (tid == 0) P.inject[c] = s;
        }
    }
}


// 44.11 --mode sdot4: the whole HC read as ONE co-resident 48-block launch over universal I8SoA
// HC weights.  Phase A (per-stream RMSNorm -> P.xn) is bit-identical to k_hc_read_fused; phases B
// (lo[320]) and C (gate[10240]) then run on Q8_1 activations with hardware v_dot4_i32_i8 instead
// of bf16 fma: 1.6x fewer bytes and ~4x the MAC throughput.  Phase D is unchanged.
// GRID MUST BE EXACTLY 48 (one block per WGP) -- the 44.10 co-residency rule for grid_barrier.
// Dynamic smem: (kD/32 + kLR/32) BlockQ8_1 = 330 * 48 B = 15840 B.
// 16-weight inner dot for the sdot4 HC pipeline: one 16 B code load, four sdot4, one fp32
// scale/min update.  dm is per 32 weights (bf16-derived I8SoA never uses per-16 dm) and the
// Q8_1 activation block carries the two independent half-block code sums sy0 / sy1.
__device__ __forceinline__ float hc_dot16(const uint4& v, const gxi::BlockQ8_1* bxq,
                                         const float2* dmr, int g) {
    const gxi::BlockQ8_1& bk = bxq[g >> 1];
    const float2 dmv = dmr[g >> 1];
    // qs is 16 B aligned and sh4 is 0 or 16, so the 16 activation codes arrive in ONE dwordx4
    // LDS load (four scalar loads were 3 extra issue slots per 16 weights).
    const uint4 xq = *(const uint4*)(bk.qs + ((g & 1) << 4));
    int a = gxi::sdot4((int)v.x, (int)xq.x, 0);
    a = gxi::sdot4((int)v.y, (int)xq.y, a);
    a = gxi::sdot4((int)v.z, (int)xq.z, a);
    a = gxi::sdot4((int)v.w, (int)xq.w, a);
    const float sy = (g & 1) ? bk.sy1 : bk.sy0;
    return fmaf(dmv.x * bk.d, (float)a, 0.0f) - dmv.y * (bk.d * sy);
}

__global__ void k_hc_read_sdot4_fused(Args P) {
    GX_KACQ();
    extern __shared__ __align__(16) char hc_smem[];
    gxi::BlockQ8_1* bxq = (gxi::BlockQ8_1*)hc_smem;          // xn[10240] -> 320 blocks
    gxi::BlockQ8_1* blq = bxq + (kD / 32);                   // lo[kLR]    ->  10 blocks
    __shared__ float hc_r;
    const int tid = (int)threadIdx.x;
    const int lane = tid & 31;
    const int nthr = (int)blockDim.x;
    const int nw = (int)((blockDim.x * gridDim.x) >> 5);
    const int wid = (int)((blockIdx.x * blockDim.x + tid) >> 5);
    const I8Mat& md = P.lay[0].hcd8[P.hc_site];
    const I8Mat& mu = P.lay[0].hcu8[P.hc_site];

    // ---- phase A: per-stream RMSNorm -> P.xn (identical to the bf16 kernel)
    if (blockIdx.x < kHc) {
        const int c = (int)blockIdx.x;
        const float* gamma = (const float*)P.lay[0].hc_norm[P.hc_site];
        const float* xs = P.R + (size_t)c * kEmbd;
        float* os = P.xn + (size_t)c * kEmbd;
        float ss = 0.0f;
#pragma unroll 4
        for (int i = tid; i < kEmbd; i += nthr) ss = fmaf(xs[i], xs[i], ss);
        ss = block_red(ss);
        if (tid == 0) { hc_r = rsqrtf(ss / (float)kEmbd + kRmsEps); P.rs[c] = hc_r; }
        __syncthreads();
        const float r = hc_r;
#pragma unroll 4
        for (int i = tid; i < kEmbd; i += nthr)
            os[i] = xs[i] * r * gamma[(size_t)c * kEmbd + i];
    }
    grid_barrier(P.errflag);

    // ---- quantise xn[kD] to Q8_1 in LDS (rows are grid-strided, so every block needs all of it)
    for (int b = tid; b < kD / 32; b += nthr) gxi::ibq_make(P.xn + (size_t)b * 32, bxq + b);
    __syncthreads();

    // ---- phase B: lo[kLR] = silu(dot(hc_down row [kD], xn) / 4), one row per warp
    for (int64_t rr = wid; rr < kLR; rr += nw) {
        const int8_t* row = md.q + (size_t)rr * kD;
        const float2* dmr = md.dm + (size_t)rr * (kD / 32);
        float acc = 0.0f;
        // kD/16 = 640 groups, 32 per lane, two in flight.
        for (int g = lane; g < kD / 16; g += 64) {
            const uint4 v0 = *(const uint4*)(row + (size_t)g * 16);
            const uint4 v1 = *(const uint4*)(row + (size_t)(g + 32) * 16);
            acc += hc_dot16(v0, bxq, dmr, g) + hc_dot16(v1, bxq, dmr, g + 32);
        }
        acc = warp_red(acc);
        if (lane == 0) P.lo[rr] = silu_f(acc * 0.25f);
    }
    grid_barrier(P.errflag);

    // ---- quantise lo[kLR] to Q8_1 in LDS
    if (tid < kLR / 32) gxi::ibq_make(P.lo + (size_t)tid * 32, blq + tid);
    __syncthreads();

    // ---- phase C: gate[kD] = dot(hc_up row [kLR], lo), one row per warp (kLR/16 = 20 groups)
    // kLR = 320 = 20 groups of 16, so lanes 0..19 carry one row and one warp carries eight
    // rows at a time -- eight independent 320 B row reads in flight per warp instead of one.
    const bool hc_on = (lane < kLR / 16);
    for (int64_t r0 = (int64_t)wid * 8; r0 < kD; r0 += (int64_t)nw * 8) {
        uint4 hv[8];
        float hacc[8];
        const int64_t rem = (int64_t)kD - r0;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            hv[k] = (k < rem && hc_on)
                        ? *(const uint4*)(mu.q + (size_t)(r0 + k) * kLR + (size_t)lane * 16)
                        : make_uint4(0u, 0u, 0u, 0u);
        }
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const float a =
                (k < rem && hc_on) ? hc_dot16(hv[k], blq, mu.dm + (size_t)(r0 + k) * (kLR / 32), lane)
                                   : 0.0f;
            hacc[k] = warp_red(a);
        }
        if (lane == 0) {
#pragma unroll
            for (int k = 0; k < 8; ++k)
                if (k < rem) P.gate[r0 + k] = hacc[k];
        }
    }
    grid_barrier(P.errflag);

    // ---- phase D: gated + mixed (20 block-units) and inject (kHc block-units), unchanged
    const int nb = kEmbd / 128;
    for (int bu = (int)blockIdx.x; bu < nb + kHc; bu += (int)gridDim.x) {
        if (bu < nb) {
            for (int dd = bu * 128 + tid; dd < kEmbd; dd += nb * 128) {
                float m = 0.0f;
#pragma unroll
                for (int c = 0; c < kHc; ++c) {
                    const int i = c * kEmbd + dd;
                    const float g = P.xn[i] * sigm_f(P.gate[i]);
                    P.gated[i] = g;
                    m += g;
                }
                P.mixed[dd] = 0.25f * m;
            }
        } else {
            const int c = bu - nb;
            const uint16_t* row = (const uint16_t*)P.lay[0].hc_inj[P.hc_site] + (size_t)c * kD;
            const float* nrm = (const float*)P.lay[0].hc_norm[P.hc_site];
            int i = tid;
            int st = i / kEmbd;
            int lim = (st + 1) * kEmbd;
            float s = 0.0f;
#pragma unroll 4
            for (; i < kD; i += nthr) {
                if (i >= lim) { ++st; lim += kEmbd; }
                const float xn = P.R[i] * P.rs[st] * nrm[i];
                s = fmaf(bf2f(row[i]), xn, s);
            }
            s = block_red(s);
            if (tid == 0) P.inject[c] = s;
        }
    }
}

__global__ void k_hc_down_q4(Args P, const void* mat) {
    GX_KACQ();
    __shared__ float part[8];
    const int row = (int)blockIdx.x;
    const int warp = (int)(threadIdx.x >> 5);
    const int lane = (int)(threadIdx.x & 31);
    const uint8_t* codes = (const uint8_t*)mat;
    const uint16_t* scales = (const uint16_t*)(codes + (size_t)kLR * (size_t)(kD / 2));
    const uint8_t* crow = codes + (size_t)row * (size_t)(kD / 2);
    const uint16_t* srow = scales + (size_t)row * (size_t)(kD / 32);
    const int bb0 = lane >> 2;         // 8 blocks per warp step
    const int q = lane & 3;            // 4 lanes per block, 8 values each
    const int sh = (q >> 1) * 4;
    float s = 0.0f;
    for (int it = 0; it < (kD / 8) / 256; ++it) {   // 44.8: was kD/256 (8x over-count + OOB)
        const int base = warp * (kD / 8) + it * 256;
        const int b = (base >> 5) + bb0;
        const int v0 = base + 32 * bb0 + ((q & 1) << 3) + ((q >> 1) << 4);
        const uint2 w = *(const uint2*)(crow + (size_t)b * 16u + (size_t)(q & 1) * 8u);
        const float d = h2f(srow[b]);
        const float4 xa = *(const float4*)(P.xn + (size_t)v0);
        const float4 xb = *(const float4*)(P.xn + (size_t)v0 + 4);
        // 44.8 FIX: Q4_0 packs value m in the LOW nibble of byte m and value m+16 in its
        // HIGH nibble, so the eight values a lane owns sit one-per-byte at bit offset
        // 8*j (+4 for the high half).  The 44.7 code stepped the shift by 4 bits, which
        // read both nibbles of the same byte (cos 0.88 vs the reference).
        s = fmaf(d * (float)((int)((w.x >> sh) & 0xFu) - 8), xa.x, s);
        s = fmaf(d * (float)((int)((w.x >> (sh + 8)) & 0xFu) - 8), xa.y, s);
        s = fmaf(d * (float)((int)((w.x >> (sh + 16)) & 0xFu) - 8), xa.z, s);
        s = fmaf(d * (float)((int)((w.x >> (sh + 24)) & 0xFu) - 8), xa.w, s);
        s = fmaf(d * (float)((int)((w.y >> sh) & 0xFu) - 8), xb.x, s);
        s = fmaf(d * (float)((int)((w.y >> (sh + 8)) & 0xFu) - 8), xb.y, s);
        s = fmaf(d * (float)((int)((w.y >> (sh + 16)) & 0xFu) - 8), xb.z, s);
        s = fmaf(d * (float)((int)((w.y >> (sh + 24)) & 0xFu) - 8), xb.w, s);
    }
    s = warp_red(s);
    if (lane == 0) part[warp] = s;
    __syncthreads();
    if (threadIdx.x == 0) {
        float t = part[0];
        for (int i = 1; i < 8; ++i) t += part[i];
        P.lo[row] = silu_f(t * 0.25f);   // 44.7: silu folded in
    }
}

__global__ void k_hc_down_q8(Args P, const void* mat) {
    GX_KACQ();
    __shared__ float part[8];
    const int row = (int)blockIdx.x;
    const int warp = (int)(threadIdx.x >> 5);
    const int lane = (int)(threadIdx.x & 31);
    const uint8_t* codes = (const uint8_t*)mat;
    const uint16_t* scales = (const uint16_t*)(codes + (size_t)kLR * (size_t)kD);
    const uint8_t* crow = codes + (size_t)row * (size_t)kD;
    const uint16_t* srow = scales + (size_t)row * (size_t)(kD / 32);
    const int bb0 = lane >> 2;
    const int q = lane & 3;
    float s = 0.0f;
    for (int it = 0; it < (kD / 8) / 256; ++it) {   // 44.8: was kD/256 (8x over-count + OOB)
        const int base = warp * (kD / 8) + it * 256;
        const int b = (base >> 5) + bb0;
        const int v0 = base + 32 * bb0 + 8 * q;
        const uint2 w = *(const uint2*)(crow + (size_t)b * 32u + (size_t)q * 8u);
        const float d = h2f(srow[b]);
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
    }
    s = warp_red(s);
    if (lane == 0) part[warp] = s;
    __syncthreads();
    if (threadIdx.x == 0) {
        float t = part[0];
        for (int i = 1; i < 8; ++i) t += part[i];
        P.lo[row] = silu_f(t * 0.25f);   // 44.7: was P.gate (bug), silu folded in
    }
}

// One block covers 8 warps x 3 rows; each row is 10 lanes x one 32-value block, so the
// partial sums MUST be reduced across those 10 lanes (the 44.7 version let every lane
// store its own partial to P.gate[r], leaving whichever lane wrote last -- cos 0.80).
GXK float hc_up_group_red(const float* red, int w, int q) {
    float acc = 0.0f;
    for (int i = 0; i < 10; ++i) acc += red[w * 32 + q * 10 + i];
    return acc;
}

__global__ void k_hc_up_q4(Args P, const void* mat) {
    GX_KACQ();
    __shared__ float red[8 * 32];
    const int lane = (int)(threadIdx.x & 31u);
    const int warp = (int)(threadIdx.x >> 5);
    const int rr = lane / 10, b = lane % 10;
    const int64_t r = (int64_t)(blockIdx.x * 8 + warp) * 3 + rr;
    float s = 0.0f;
    if (lane < 30 && r < kD) {
        const uint8_t* codes = (const uint8_t*)mat;
        const uint16_t* scales = (const uint16_t*)(codes + (size_t)kD * (size_t)(kLR / 2));
        const uint4 w = *(const uint4*)(codes + (size_t)r * (size_t)(kLR / 2) + (size_t)b * 16u);
        const float d = h2f(scales[(size_t)r * (size_t)(kLR / 32) + b]);
        const float* xp = P.lo + b * 32;
        const uint32_t wv[4] = {w.x, w.y, w.z, w.w};
#pragma unroll
        for (int k = 0; k < 4; ++k)
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                s = fmaf(d * (float)((int)((wv[k] >> (8 * j)) & 0xFu) - 8), xp[k * 4 + j], s);
                s = fmaf(d * (float)((int)((wv[k] >> (8 * j + 4)) & 0xFu) - 8), xp[16 + k * 4 + j], s);
            }
    }
    red[warp * 32 + lane] = s;
    __syncthreads();
    const int t = (int)threadIdx.x;
    if (t < 24) {
        const int w = t / 3, q = t % 3;
        const int64_t rq = (int64_t)(blockIdx.x * 8 + w) * 3 + q;
        if (rq < kD) P.gate[rq] = hc_up_group_red(red, w, q);
    }
}

__global__ void k_hc_up_q8(Args P, const void* mat) {
    GX_KACQ();
    __shared__ float red[8 * 32];
    const int lane = (int)(threadIdx.x & 31u);
    const int warp = (int)(threadIdx.x >> 5);
    const int rr = lane / 10, b = lane % 10;
    const int64_t r = (int64_t)(blockIdx.x * 8 + warp) * 3 + rr;
    float s = 0.0f;
    if (lane < 30 && r < kD) {
        const uint8_t* codes = (const uint8_t*)mat;
        const uint16_t* scales = (const uint16_t*)(codes + (size_t)kD * (size_t)kLR);
        const int8_t* cp = (const int8_t*)(codes + (size_t)r * (size_t)kLR + (size_t)b * 32u);
        const float d = h2f(scales[(size_t)r * (size_t)(kLR / 32) + b]);
        const float* xp = P.lo + b * 32;
#pragma unroll
        for (int j = 0; j < 32; ++j) s = fmaf(d * (float)cp[j], xp[j], s);
    }
    red[warp * 32 + lane] = s;
    __syncthreads();
    const int t = (int)threadIdx.x;
    if (t < 24) {
        const int w = t / 3, q = t % 3;
        const int64_t rq = (int64_t)(blockIdx.x * 8 + w) * 3 + q;
        if (rq < kD) P.gate[rq] = hc_up_group_red(red, w, q);
    }
}

__global__ void k_hc_down(Args P, const void* mat) {
    GX_KACQ();
    const uint16_t* W = (const uint16_t*)mat;
    const int nw = (int)((blockDim.x * gridDim.x) >> 5);
    const int wid = (int)((blockIdx.x * blockDim.x + threadIdx.x) >> 5);
    const int lane = (int)(threadIdx.x & 31);
    for (int64_t r = wid; r < kLR; r += nw) {
        const uint4* row = (const uint4*)(W + (size_t)r * kD);
        float s = 0.0f;
        // 8 bf16 per 16-byte load: 32 lanes cover 512 contiguous bytes per step (a 2-byte
        // strided read wastes a whole 32-byte sector per element).
#pragma unroll 4
        for (int i = lane; i < kD / 8; i += 32) {
            const uint4 v = row[i];
            const float* xb = P.xn + (size_t)i * 8;
            s = fmaf(bf2f((uint16_t)(v.x & 0xFFFFu)), xb[0], s);
            s = fmaf(bf2f((uint16_t)(v.x >> 16)), xb[1], s);
            s = fmaf(bf2f((uint16_t)(v.y & 0xFFFFu)), xb[2], s);
            s = fmaf(bf2f((uint16_t)(v.y >> 16)), xb[3], s);
            s = fmaf(bf2f((uint16_t)(v.z & 0xFFFFu)), xb[4], s);
            s = fmaf(bf2f((uint16_t)(v.z >> 16)), xb[5], s);
            s = fmaf(bf2f((uint16_t)(v.w & 0xFFFFu)), xb[6], s);
            s = fmaf(bf2f((uint16_t)(v.w >> 16)), xb[7], s);
        }
        s = warp_red(s);
        if (lane == 0) P.lo[r] = silu_f(s * 0.25f);   // 44.7: silu folded in
    }
}

// hc_up: native bf16 [kD][kLR], one warp per output row.
__global__ void k_hc_up(Args P, const void* mat) {
    GX_KACQ();
    const uint16_t* W = (const uint16_t*)mat;
    const int nw = (int)((blockDim.x * gridDim.x) >> 5);
    const int wid = (int)((blockIdx.x * blockDim.x + threadIdx.x) >> 5);
    const int lane = (int)(threadIdx.x & 31);
    for (int64_t r0 = (int64_t)wid * 8; r0 < kD; r0 += (int64_t)nw * 8) {
        const uint4* rp[8];
        float s[8];
#pragma unroll
        for (int q = 0; q < 8; ++q) {
            rp[q] = (const uint4*)(W + (size_t)(r0 + q) * kLR);
            s[q] = 0.0f;
        }
#pragma unroll 4
        for (int i = lane; i < kLR / 8; i += 32) {
            // 44.8: hoist the 8 activations of this column block out of the row loop.  They were
            // re-loaded once per row, i.e. 64 loads of P.lo per 8 weight loads -- the up kernel
            // was issue-bound on redundant x traffic, not on weights.
            const float4 xa = *(const float4*)(P.lo + (size_t)i * 8);
            const float4 xc = *(const float4*)(P.lo + (size_t)i * 8 + 4);
            const float xb0 = xa.x, xb1 = xa.y, xb2 = xa.z, xb3 = xa.w;
            const float xb4 = xc.x, xb5 = xc.y, xb6 = xc.z, xb7 = xc.w;
#pragma unroll
            for (int q = 0; q < 8; ++q) {
                const uint4 v = rp[q][i];
                float t = s[q];
                t = fmaf(bf2f((uint16_t)(v.x & 0xFFFFu)), xb0, t);
                t = fmaf(bf2f((uint16_t)(v.x >> 16)), xb1, t);
                t = fmaf(bf2f((uint16_t)(v.y & 0xFFFFu)), xb2, t);
                t = fmaf(bf2f((uint16_t)(v.y >> 16)), xb3, t);
                t = fmaf(bf2f((uint16_t)(v.z & 0xFFFFu)), xb4, t);
                t = fmaf(bf2f((uint16_t)(v.z >> 16)), xb5, t);
                t = fmaf(bf2f((uint16_t)(v.w & 0xFFFFu)), xb6, t);
                t = fmaf(bf2f((uint16_t)(v.w >> 16)), xb7, t);
                s[q] = t;
            }
        }
#pragma unroll
        for (int q = 0; q < 8; ++q) {
            const float t = warp_red(s[q]);
            if (lane == 0) P.gate[r0 + q] = t;
        }
    }
}

__global__ void k_hc_gated(Args P) {
    GX_KACQ();
    for (int i = threadIdx.x + blockIdx.x * blockDim.x; i < kHcHalf;
         i += blockDim.x * gridDim.x) {
        const int64_t gi = (int64_t)P.rank * kHcHalf + i;
        P.gated[i] = P.xn[gi] * sigm_f(P.gate[i]);
    }
}

__global__ void k_hc_mixed_partial(Args P) {
    GX_KACQ();
    for (int d = threadIdx.x + blockIdx.x * blockDim.x; d < kEmbd;
         d += blockDim.x * gridDim.x)
        P.mixed[d] = 0.25f * (P.gated[d] + P.gated[kEmbd + d]);
}

__global__ void k_silu_scale(float* v, int n, float scale) {
    GX_KACQ();
    for (int i = threadIdx.x + blockIdx.x * blockDim.x; i < n;
         i += blockDim.x * gridDim.x)
        v[i] = silu_f(v[i] * scale);
}

// ---------------------------------------------------------------- peer exchange
// ??44.3 winner: each card publishes into its OWN inbox slot and the receiver PULLS the
// peer's slot with a PLAIN load (a `slc`/nontemporal load bypasses the peer's L2 and returns
// stale DRAM - that trap cost 2,560 wrong lanes per round); the flag stays in coherent HOST
// memory and moves with SYSTEM-scope release/acquire atomics (a plain volatile store was
// never observed on this rig).
// 44.14: (a) the ring moved from pinned host memory into each card's OWN VRAM ring - the
// GX_AR_PROF=1 taps show a pinned-host pull runs at ~2 GB/s (5.0 us for 10 KB) while a peer
// BAR pull runs at ~4 GB/s; (b) P.ar_bf16 packs the wire to bf16 (2,560 -> 5,120 B = 320
// uint4), halving it again.  The taps are the GX_AR_PROF=1 record.
//   mode 0 (sum)   : out[j] = mine[j] + peer[j]
//   mode 1 (place) : out[rank*n + j] = mine[j]; out[peer*n + j] = peer[j]
__device__ __forceinline__ unsigned int gx_bf16x2(float lo, float hi) {
    unsigned int a = __float_as_uint(lo), b = __float_as_uint(hi);
    a = (a + 0x7fffu + ((a >> 16) & 1u)) >> 16;   // round-to-nearest-even
    b = (b + 0x7fffu + ((b >> 16) & 1u)) >> 16;
    return (a & 0xffffu) | (b << 16);
}
__device__ __forceinline__ float gx_bf16_lo(unsigned int v) { return __uint_as_float(v << 16); }
__device__ __forceinline__ float gx_bf16_hi(unsigned int v) { return __uint_as_float(v & 0xffff0000u); }

static const int kArMaxBlocks = 16;
static const int kArFlagLine = 16;        // 16 unsigneds = 64 B per flag (zero false sharing)
static const int kArFlagPerSlot = kArMaxBlocks * kArFlagLine;  // 256 unsigneds per ring slot

static inline int ar_launch_blk(bool batched) {
    if (!(gx::s1_mask() & 8)) return 1;
    const char* e = std::getenv(batched ? "GX_ARB_BLK" : "GX_AR_BLK");
    int b = e ? std::atoi(e) : (batched ? 16 : gx::ActiveSpec::kArGroups);
    if (b < 1) b = 1;
    if (b > kArMaxBlocks) b = kArMaxBlocks;
    return b;
}

static inline int ar_launch_thr(bool batched) {
    if (!(gx::s1_mask() & 8)) return 256;
    const char* e = std::getenv(batched ? "GX_ARB_THR" : "GX_AR_THR");
    int t = e ? std::atoi(e) : 256;
    if (t < 64) t = 64;
    if (t > 1024) t = 1024;
    return t;
}

__global__ void k_ar(Args P, const float* mine, float* out, int n, int mode, int hcw) {
    GX_KACQ();
    const int bid = (int)blockIdx.x;
    if constexpr (gx::ActiveSpec::kTP == 1) {
        const int gtid = bid * (int)blockDim.x + (int)threadIdx.x;
        const int gstr = (int)gridDim.x * (int)blockDim.x;
        if (out != mine) {
            for (int i = gtid; i < n; i += gstr) out[i] = mine[i];
        }
        if (hcw && mode == 0) {
            const float* src_v = (out != mine) ? mine : out;
            for (int i = gtid; i < kD; i += gstr) {
                const int c = i / kEmbd;
                const int d = i - c * kEmbd;
                P.R[i] += src_v[d] * 2.0f * sigm_f(P.inject[c] * 0.25f);
            }
        }
        return;
    }
    const int nb = (int)gridDim.x;
    if (bid >= kArMaxBlocks) return;
    const int round = P.ar_round[bid];
    const int slot = round % kArRing;
    const int want = round + 1;
    const int fidx = slot * kArFlagPerSlot + bid * kArFlagLine;
    const int bf = (P.ar_bf16 && nb == 1 && (n & 7) == 0) ? 1 : 0;
    const int nq = bf ? (n / 8) : (n / 4);
    const int chunk = (nq + nb - 1) / nb;
    const int u0 = bid * chunk;
    const int u1 = (u0 + chunk < nq) ? (u0 + chunk) : nq;

    const long long tp_entry = (bid == 0 && P.ar_prof) ? wall_clock64() : 0ll;
    if (bf) {
        unsigned* mb = (unsigned*)P.inbox_self + (size_t)slot * (kEmbd / 2);
        for (int u = (int)threadIdx.x; u < nq; u += (int)blockDim.x) {
            const float4 a = *(const float4*)(mine + u * 8);
            const float4 b = *(const float4*)(mine + u * 8 + 4);
            uint4 p;
            p.x = gx_bf16x2(a.x, a.y);
            p.y = gx_bf16x2(a.z, a.w);
            p.z = gx_bf16x2(b.x, b.y);
            p.w = gx_bf16x2(b.z, b.w);
            *(uint4*)(mb + (size_t)u * 4) = p;
        }
    } else {
        float4* mb4 = (float4*)(P.inbox_self + (size_t)slot * kEmbd);
        for (int u = u0 + (int)threadIdx.x; u < u1; u += (int)blockDim.x)
            mb4[u] = *(const float4*)(mine + (u << 2));
    }
    __syncthreads();
    const long long tp_pub = (bid == 0 && P.ar_prof) ? wall_clock64() : 0ll;
    long long t_sent = 0, t_seen = 0;
    if (threadIdx.x == 0) {
        // 45.3: the payload is flushed by ONE system fence; the redundant post-store fence and
        // the ACQUIRE spin cost ~15% of a back-to-back exchange (probe arm A0 -> A1).
        __threadfence_system();
        __hip_atomic_store((int*)&P.flag_self[fidx], want, __ATOMIC_RELEASE,
                           __HIP_MEMORY_SCOPE_SYSTEM);
        const long long t0 = wall_clock64();
        t_sent = t0;
        if (P.ar_old) {
            __threadfence_system();
            while (__hip_atomic_load((int*)&P.flag_peer[fidx], __ATOMIC_ACQUIRE,
                                     __HIP_MEMORY_SCOPE_SYSTEM) < want) {
                if (spin_expired(t0, kSpinLimit)) { *P.errflag = 1; break; }
            }
        } else {
            // Relaxed poll + s_sleep backoff; one ACQUIRE fence after the wait orders the payload.
            // While waiting, poke a peer-pinned word every ~8 us so the xGMI/PCIe link never idles
            // into a low-power state between exchanges (K3_XWARM).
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
                if (spin_expired(t0, kSpinLimit)) { *P.errflag = 1; break; }
            }
            __scoped_atomic_thread_fence(__ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
        }
        t_seen = wall_clock64();
    }
    __syncthreads();
    float* o0 = (mode == 0) ? out : (out + (size_t)P.rank * n);
    float* o1 = out + (size_t)P.peer * n;
    if (bf) {
        const unsigned* pb = (const unsigned*)P.inbox_peer + (size_t)slot * (kEmbd / 2);
        for (int u = (int)threadIdx.x; u < nq; u += (int)blockDim.x) {
            const uint4 v = *(const uint4*)(pb + (size_t)u * 4);
            const float pe[8] = {gx_bf16_lo(v.x), gx_bf16_hi(v.x), gx_bf16_lo(v.y), gx_bf16_hi(v.y),
                                 gx_bf16_lo(v.z), gx_bf16_hi(v.z), gx_bf16_lo(v.w), gx_bf16_hi(v.w)};
            for (int k2 = 0; k2 < 8; ++k2) {
                const int j = u * 8 + k2;
                if (mode == 0) o0[j] = mine[j] + pe[k2];
                else { o0[j] = mine[j]; o1[j] = pe[k2]; }
            }
        }
        __syncthreads();
        if (hcw) {
            for (int i = (int)threadIdx.x; i < kD; i += (int)blockDim.x) {
                const int c = i / kEmbd;
                const int d = i - c * kEmbd;
                P.R[i] += out[d] * 2.0f * sigm_f(P.inject[c] * 0.25f);
            }
        }
    } else {
        float sc[kHc];
        if (hcw && mode == 0) {
#pragma unroll
            for (int c = 0; c < kHc; ++c) sc[c] = sigm_f(P.inject[c] * 0.25f);
        }
        const float4* pb4 = (const float4*)(P.inbox_peer + (size_t)slot * kEmbd);
        for (int u = u0 + (int)threadIdx.x; u < u1; u += (int)blockDim.x) {
            const float4 v = pb4[u];
            const float4 m = *(const float4*)(mine + (u << 2));
            if (mode == 0) {
                float4 r;
                r.x = m.x + v.x;
                r.y = m.y + v.y;
                r.z = m.z + v.z;
                r.w = m.w + v.w;
                *(float4*)(o0 + (u << 2)) = r;
                if (hcw) {
                    const int d = u << 2;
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
            } else {
                *(float4*)(o0 + (u << 2)) = m;
                *(float4*)(o1 + (u << 2)) = v;
            }
        }
    }
    __syncthreads();
    const long long tp_load = (bid == 0 && P.ar_prof) ? wall_clock64() : 0ll;
    if (threadIdx.x == 0) {
        if (bid == 0 && P.ar_prof) {
            unsigned long long* rec = P.ar_prof + (size_t)slot * 8;
            rec[0] = (unsigned long long)(unsigned)round;
            rec[1] = (unsigned long long)tp_entry;
            rec[2] = (unsigned long long)tp_pub;
            rec[3] = (unsigned long long)t_sent;
            rec[4] = (unsigned long long)t_seen;
            rec[5] = (unsigned long long)tp_load;
            rec[6] = (unsigned long long)wall_clock64();
            rec[7] = (unsigned long long)(unsigned)want;
        }
        P.ar_round[bid] = want;
    }
}

static inline void tp2_ar(const Args& P, const float* mine, float* out, int n, int mode, int hcw,
                          hipStream_t s) {
    if constexpr (gx::ActiveSpec::kTP == 1) {
        if (out == mine && !(hcw && mode == 0)) return;
        const int nb = (hcw && mode == 0) ? ((kD + 255) / 256) : ((n + 255) / 256);
        k_ar<<<nb > 0 ? nb : 1, 256, 0, s>>>(P, mine, out, n, mode, hcw);
        return;
    }
    const int nb = (P.ar_bf16) ? 1 : ar_launch_blk(false);
    const int nthr = (P.ar_bf16) ? 256 : ar_launch_thr(false);
    k_ar<<<nb, nthr, 0, s>>>(P, mine, out, n, mode, hcw);
}
// ---------------------------------------------------------------- GDN
// The four dense projections (qkv / agate / ssm_out / ...) are native rows dispatched through
// gx::gemv_quant at runtime, so there is no per-shape kernel left here. Re-quantising them into
// Q4_0 SoA cost ~8% weight error per projection -> r_all cos 0.779 over 48 layers, hence native.

__global__ void k_gdn_conv(Args P) {
    GX_KACQ();
    const float* w = (const float*)P.lay[0].conv;
    for (int c = threadIdx.x + blockIdx.x * blockDim.x; c < kGdnQkvLoc;
         c += blockDim.x * gridDim.x) {
        float* h = P.conv_st + (size_t)c * 4;
        const float x = P.qkv[c];
        const float s = w[c * 4 + 0] * h[0] + w[c * 4 + 1] * h[1] +
                        w[c * 4 + 2] * h[2] + w[c * 4 + 3] * x;
        h[0] = h[1];
        h[1] = h[2];
        h[2] = x;
        P.y[c] = silu_f(s);       // SiLU on the whole 5120-wide conv output
    }
}

__global__ void k_gdn_l2(Args P) {
    GX_KACQ();
    const int h = blockIdx.x;                 // 0..15: 8 q heads then 8 k heads
    float* v = P.y + (h < kLocQkHeads ? (size_t)h * 128
                                      : (size_t)kLocQkHeads * 128 + (size_t)(h - kLocQkHeads) * 128);
    float ss = 0.0f;
    if (threadIdx.x < 128) ss = fmaf(v[threadIdx.x], v[threadIdx.x], ss);
    ss = block_red(ss);
    __shared__ float r;
    if (threadIdx.x == 0) r = rsqrtf(ss + kRmsEps);   // absolute floor, no /128
    __syncthreads();
    if (threadIdx.x < 128) v[threadIdx.x] *= r;
}

__global__ void k_gdn_ab(Args P) {
    GX_KACQ();
    const int lv = blockIdx.x;
    // ssm_a / ssm_dt.bias / alpha / beta were GATHERED into local-v-head order by the
    // loader, so the local index lv (not the global head id) selects them.
    const uint16_t* arow = (const uint16_t*)P.lay[0].alpha + (size_t)lv * kEmbd;
    const uint16_t* brow = (const uint16_t*)P.lay[0].beta + (size_t)lv * kEmbd;
    const float* av = (const float*)P.lay[0].ssm_a;
    const float* dv = (const float*)P.lay[0].dt;
    float sa = 0.0f, sb = 0.0f;
    for (int i = threadIdx.x; i < kEmbd; i += blockDim.x) {
        sa = fmaf(bf2f(arow[i]), P.mixed[i], sa);
        sb = fmaf(bf2f(brow[i]), P.mixed[i], sb);
    }
    sa = block_red(sa);
    __syncthreads();
    sb = block_red(sb);
    if (threadIdx.x == 0) {
        const float v = sa + dv[lv];
        const float sp = (v > 20.0f) ? v : __logf(1.0f + __expf(v));
        P.block_out[lv] = sigm_f(sb);
        P.block_out[kLocVHeads + lv] = sp * av[lv];
    }
}

#if !GX_ACTIVE_IS_GLIMMER15
__global__ void k_gdn_step(Args P) {
    GX_KACQ();
    const int lv = blockIdx.x;
    const int lqh = lv % kLocQkHeads;
    const float beta = P.block_out[lv];
    const float g = __expf(P.block_out[kLocVHeads + lv]);
    const float* q = P.y + (size_t)lqh * 128;
    const float* k = P.y + (size_t)kLocQkHeads * 128 + (size_t)lqh * 128;
    const float* v = P.y + (size_t)(2 * kLocQkHeads) * 128 + (size_t)lv * 128;
    float* S = P.ssm_st + (size_t)lv * 128 * 128;   // S[i][col]
    const int col = (int)threadIdx.x;
    float kv = 0.0f;
    for (int i = 0; i < 128; ++i) kv = fmaf(S[(size_t)i * 128 + col], k[i], kv);
    const float delta = (v[col] - g * kv) * beta;
    for (int i = 0; i < 128; ++i) {
        float* s = &S[(size_t)i * 128 + col];
        *s = fmaf(g, *s, k[i] * delta);
    }
    float o = 0.0f;
    for (int i = 0; i < 128; ++i) o = fmaf(S[(size_t)i * 128 + col], q[i], o);
    P.ssm_o[(size_t)lv * 128 + col] = o * rsqrtf(128.0f);
}

// 44.12: l2 + ab + step as ONE launch, 24 blocks (one per local v-head) x 128 threads.  These
// three kernels used to be three launches per GDN layer (108 per token) and each one re-read the
// conv output and the g/beta scratch from global.  The normalised q/k slices now live in shared
// memory and beta/g stay in registers, so nothing is written back to P.y -- the old k_gdn_l2
// normalised P.y in place, but only k_gdn_step ever reads those slices (k_gdn_norm overwrites them
// afterwards).  No grid barrier: every head is independent.
__global__ void k_gdn_ssm_fused(Args P) {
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
        sb2[0] = sigm_f(sb);            // beta
        sb2[1] = __expf(sp * av[lv]);   // g (the step's decay)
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
    for (int i = 0; i < 128; ++i) {
        float* sp = &S[(size_t)i * 128 + col];
        *sp = fmaf(g, *sp, sk[i] * delta);
    }
    float o = 0.0f;
    for (int i = 0; i < 128; ++i) o = fmaf(S[(size_t)i * 128 + col], sq[i], o);
    const float ov = o * rsqrtf(128.0f);
/* §44.28b2: this block used to write its gated-normed output over P.y[q|k|v] in place, which raced
   the sibling head blocks that are still reading q/k/v of the same token (cross-block WAR).  The
   output now lands in P.ssm_o, so P.y stays 100% read-only inside this kernel. */
    // 44.14 Step 2.3: k_gdn_norm folded here.  This block owns all 128 values of head lv, so the
    // per-head RMSNorm + sigmoid(attn_gate) epilogue needs no extra barrier or launch and keeps
    // the standalone kernel's exact operation order (bit-identical result).
    {
        float ss = ov * ov;
        ss = block_red(ss);
        if (tid == 0) sb2[1] = rsqrtf(ss / 128.0f + kRmsEps);
        __syncthreads();
        const float* ngam = (const float*)P.lay[0].ssm_norm;
        const int gi = lv * 128 + col;
        P.ssm_o[gi] = ov * sb2[1] * ngam[col] * sigm_f(P.z[gi]);
    }
}

__global__ void k_gdn_norm(Args P) {
    GX_KACQ();
    const int h = blockIdx.x;
    const float* o = P.ssm_o + (size_t)h * 128;
    const float* gamma = (const float*)P.lay[0].ssm_norm;
    float ss = 0.0f;
    if (threadIdx.x < 128) ss = fmaf(o[threadIdx.x], o[threadIdx.x], ss);
    ss = block_red(ss);
    __shared__ float r;
    if (threadIdx.x == 0) r = rsqrtf(ss / 128.0f + kRmsEps);
    __syncthreads();
    if (threadIdx.x < 128) {
        const int i = h * 128 + (int)threadIdx.x;
        P.y[i] = o[threadIdx.x] * r * gamma[threadIdx.x] * sigm_f(P.z[i]);
    }
}

// ---------------------------------------------------------------- QSA
// attn_k / attn_v / attn_q / attn_output are native rows dispatched through gx::gemv_quant.

// 44.14 Step 2.3: one launch for QSA prep.  Blocks 0..kLocQHeads-1 own one local q head each
// (RMSNorm over 256 + NEOX RoPE on the first quarter); block kLocQHeads does the single kv head
// (RMSNorm over kHeadDim + RoPE) and then appends k and v to the cache.  Every byte written is
// private to one block, so no grid barrier is needed and the arithmetic is the same op order as
// the three kernels it replaces.
__global__ void k_qsa_prep_fused(Args P) {
    GX_KACQ();
    const int b = (int)blockIdx.x;
    const int tid = (int)threadIdx.x;
    const int pos = *P.cur_pos;
    const int rpos = pos + g_mrope_dev.delta;
    if (b >= kLocQHeads) {                      // ---- kv head(s): k norm+rope, then k+v append
        const int kvh = b - kLocQHeads;
        float* x  = P.kv + (size_t)kvh * kHeadDim;
        float* xv = P.kv + (size_t)(kLocKvHeads + kvh) * kHeadDim;
        const float* gamma = (const float*)P.lay[0].k_norm;
        float ss = 0.0f;
        for (int i = tid; i < kHeadDim; i += blockDim.x) ss = fmaf(x[i], x[i], ss);
        ss = block_red(ss);
        __shared__ float r;
        if (tid == 0) r = rsqrtf(ss / (float)kHeadDim + kRmsEps);
        __syncthreads();
        for (int i = tid; i < kHeadDim; i += blockDim.x) x[i] = x[i] * r * gamma[i];
        __syncthreads();
        if (tid < 32) {
            const int i = tid;
            const float th = (float)rpos * __powf(kRopeBase, -2.0f * (float)i / (float)kNrot);
            const float cs = __cosf(th), sn = __sinf(th);
            const float a = x[i], bb = x[i + 32];
            x[i] = a * cs - bb * sn;
            x[i + 32] = a * sn + bb * cs;
        }
        __syncthreads();                        // roped k must be visible to every appender thread
        if (P.kv_i8) {
            if constexpr (kAllowNvfp4Kv) {
                if (P.kv_i8 == 2) {
                    kv4_store_pair(P, x, xv, pos, kvh);
                    return;
                }
            }
            kv8_store(x, kv8_kw(P, pos, kvh), kv8_ksw(P, pos, kvh), kHeadDim);
            kv8_store(xv, kv8_vw(P, pos, kvh), kv8_vsw(P, pos, kvh), kHeadDim);
            return;
        }
        __half* kc = P.kc + ((size_t)kv_fp16_head(P, kvh) * kMaxPos + (size_t)pos) * kHeadDim;
        __half* vc = P.vc + ((size_t)kv_fp16_head(P, kvh) * kMaxPos + (size_t)pos) * kHeadDim;
        for (int i = tid; i < kHeadDim; i += blockDim.x) {
            kc[i] = __float2half(x[i]);
            vc[i] = __float2half(xv[i]);
        }
        return;
    }
    float* qv = P.qg + (size_t)b * 512;          // ---- one local q head
    const float* gamma = (const float*)P.lay[0].q_norm;
    float ss = 0.0f;
    if (tid < 256) ss = fmaf(qv[tid], qv[tid], ss);
    ss = block_red(ss);
    __shared__ float r;
    if (tid == 0) r = rsqrtf(ss / 256.0f + kRmsEps);
    __syncthreads();
    if (tid < 256) qv[tid] = qv[tid] * r * gamma[tid];
    __syncthreads();
    if (tid < 32) {
        const int i = tid;
        const float th = (float)rpos * __powf(kRopeBase, -2.0f * (float)i / (float)kNrot);
        const float cs = __cosf(th), sn = __sinf(th);
        const float a = qv[i], bb = qv[i + 32];
        qv[i] = a * cs - bb * sn;
        qv[i + 32] = a * sn + bb * cs;
    }
}

__global__ void k_qsa_attn(Args P) {
    GX_KACQ();
    // 44.8 Step 4: online (flash-decoding) softmax over KV tiles. The old version kept the whole
    // score vector in dynamic shared memory (kMaxPos floats = 32 KB) and walked it three times,
    // which capped the context at ~8192 and needed 32 KB of LDS. It now streams tiles of
    // kQsaTile scores through a 2 KB LDS window, carrying (m, l, acc[d]) in registers, so the
    // context depth costs no shared memory at all.
    const int h = (int)blockIdx.x;             // local q head 0..11
    const int pos = *P.cur_pos;
    const int n = pos + 1;
    const float* q = P.qg + (size_t)h * 512;
    const __half* kc = P.kc + (size_t)P.rank * kMaxPos * kHeadDim;
    const __half* vc = P.vc + (size_t)P.rank * kMaxPos * kHeadDim;
    extern __shared__ float sh[];              // kQsaTile slots: attention scores of one tile
    const int tid = (int)threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    const int nw = (int)(blockDim.x >> 5);
    __shared__ float w[8], w_sum[8];
    float m = -1e30f;                          // running max
    float l = 0.0f;                            // running denominator
    float acc = 0.0f;                          // this thread owns head dim d = tid
    for (int t0 = 0; t0 < n; t0 += kQsaTile) {
        const int cnt = min(kQsaTile, n - t0);
        __syncthreads();                       // previous tile finished reading sh[]
        // ---- scores: warp per key, 8 head dims per lane, warp-shuffle reduce ----
        for (int j = wid; j < cnt; j += nw) {
            float s = kv_cell_dot(P, q, t0 + j, lane, kv_local_head(h));
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) s += __shfl_down(s, off);
            if (lane == 0) sh[j] = s * 0.0625f;
        }
        __syncthreads();
        // ---- tile max ----
        float tmax = -1e30f;
        for (int j = tid; j < cnt; j += (int)blockDim.x) tmax = fmaxf(tmax, sh[j]);
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) tmax = fmaxf(tmax, __shfl_xor(tmax, off));
        if (lane == 0) w[wid] = tmax;
        __syncthreads();
        // §44.30: seed the cross-warp max with w[0]; without this warps 1..7 never
        // compared against lane group 0 and the softmax was corrupted for cnt > 32
        // (i.e. every ctx >= 512 whose max score sat in positions 0..31).
        tmax = w[0];
        for (int i = 1; i < nw; ++i) tmax = fmaxf(tmax, w[i]);
        const float mnew = fmaxf(m, tmax);
        const float alpha = __expf(m - mnew);   // 0 on the very first tile
        // ---- tile exponentials + sum ----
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
        // ---- rescale and accumulate this tile's V (this thread owns dim d = tid) ----
        const int dd = tid;
        float a = acc * alpha;
        for (int j = 0; j < cnt; ++j)
            a = fmaf(sh[j], kv_cell_v(P, t0 + j, dd, kv_local_head(h)), a);
        acc = a;
        m = mnew;
        l = l * alpha + tsum;
    }
    if (tid < kHeadDim) {
        float* o = P.attn_o + (size_t)h * kHeadDim;
        o[tid] = (acc / l) * sigm_f(q[kHeadDim + tid]);
    }
}

// --44.13 Step 1: split-KV flash decoding.  The 44.8 kernel walked the whole KV in ONE block
// per q head, so 12 of 96 CUs were busy and the 16K pass cost +14.45 ms.  Each head is now cut
// into kQsaSplits independent key ranges (12 x 16 = 192 blocks = 4 per CU on all 96 CUs) and a
// 12-block merge combines them with exact log-sum-exp weighting.  Both launches are fixed-size and
// derive their range from *P.cur_pos, so the pair is safe inside a captured graph at any depth.
__global__ void k_qsa_attn_split(Args P) {
    GX_KACQ();
    const int h = (int)blockIdx.x;
    const int si = (int)blockIdx.y;
    const int tid = (int)threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    const int nw = (int)(blockDim.x >> 5);
    const int dim = tid;                       // this thread owns head dim d = tid
    float* part = P.qsa_part + ((size_t)h * kQsaSplits + si) * (2 + kHeadDim);
    // §44.22 Phase 4B-1: when the block-4 ReLU indexer selected a cell set, every split scans a
    // contiguous slice of that ascending list instead of the dense [0, n) range.  nsel <= 0 keeps
    // the dense path bit-identical (identical cell order, identical tile boundaries).
    const int nsel = (P.idx_nsel != nullptr) ? *P.idx_nsel : -1;
    const int sparse = (nsel > 0) ? 1 : 0;
    const int n = sparse ? nsel : (*P.cur_pos + 1);
    const int* sel = P.idx_sel;
    const int span = (n + kQsaSplits - 1) / kQsaSplits;
    const int s0 = si * span;
    if (s0 >= n) {                             // empty split: contribute the neutral element
        part[2 + dim] = 0.0f;
        if (tid == 0) { part[0] = -1e30f; part[1] = 0.0f; }
        return;
    }
    const int s1 = min(n, s0 + span);
    const float* q = P.qg + (size_t)h * 512;
    const __half* kc = P.kc + (size_t)P.rank * kMaxPos * kHeadDim;
    const __half* vc = P.vc + (size_t)P.rank * kMaxPos * kHeadDim;
    extern __shared__ float sh[];              // kQsaTile score slots (2 KB)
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
        // §44.30: seed the cross-warp max with w[0]; without this warps 1..7 never
        // compared against lane group 0 and the softmax was corrupted for cnt > 32
        // (i.e. every ctx >= 512 whose max score sat in positions 0..31).
        tmax = w[0];
        for (int i = 1; i < nw; ++i) tmax = fmaxf(tmax, w[i]);
        const float mnew = fmaxf(m, tmax);
        const float alpha = __expf(m - mnew);   // 0 on the first tile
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

__global__ void k_qsa_attn_merge(Args P) {
    GX_KACQ();
    const int h = (int)blockIdx.x;
    const int dim = (int)threadIdx.x;           // one thread per head dim (256)
    const float* base = P.qsa_part + (size_t)h * kQsaSplits * (2 + kHeadDim);
    float m = -1e30f;
    for (int s = 0; s < kQsaSplits; ++s) m = fmaxf(m, base[(size_t)s * (2 + kHeadDim)]);
    float acc = 0.0f;
    float l = 0.0f;
    for (int s = 0; s < kQsaSplits; ++s) {
        const float* p = base + (size_t)s * (2 + kHeadDim);
        const float wgt = __expf(p[0] - m);
        l = fmaf(wgt, p[1], l);
        acc = fmaf(wgt, p[2 + dim], acc);
    }
    const float* q = P.qg + (size_t)h * 512;
    P.attn_o[(size_t)h * kHeadDim + dim] = (acc / l) * sigm_f(q[kHeadDim + dim]);
}

// ---------------------------------------------------------------- router + MoE
// §44.9 Step 1 — the FP64 exp(512) bug.  The 512-way partition function CANCELS IDENTICALLY,
// because Qwen3.8 renormalizes over the top-10 only:
//   (exp(z_i)/Z) / sum_{j in top10}(exp(z_j)/Z)  ==  exp(z_i-m) / sum_{j in top10}(exp(z_j-m))
// for any shift m, and exp() is strictly increasing, so the top-10 of the raw FP32 logits IS
// the top-10 of the softmax (same "ties -> lowest id" rule).  So: select on the raw logits,
// then run exp() on the TEN winners only.  RDNA3 runs FP64 at 1/32 rate, so the 512 double
// exp() calls were the single hottest instruction block in the token (0.97 ms/token).
// The shift is m = pw[0] (the winning logit), which also makes the guard needless: w[0] == 1
// exactly, hence s >= 1 > 2^-14, so the §44.6 max(sum,2^-14) clamp can never bite.
__global__ void k_router_top10(Args P) {
    GX_KACQ();
    __shared__ float lg[512];
    const int t = (int)threadIdx.x;
    const int nthr = (int)blockDim.x;
    for (int i = t; i < 512; i += nthr) lg[i] = P.router_logits[i];
    __syncthreads();
    if (t < 32) {
        int ids[kTopK > 0 ? kTopK : 1];
        float pw[kTopK > 0 ? kTopK : 1];
#pragma unroll
        for (int k = 0; k < kTopK; ++k) {
            float bv = -3.402823466e+38f;
            int bi = 0;
            for (int i = t; i < 512; i += 32) {
                const float v = lg[i];
                if (v > bv || (v == bv && i < bi)) { bv = v; bi = i; }
            }
#pragma unroll
            for (int s = 16; s > 0; s >>= 1) {
                const float ov = __shfl_xor_sync(0xFFFFFFFFFFFFFFFFull, bv, s);
                const int oi = __shfl_xor_sync(0xFFFFFFFFFFFFFFFFull, bi, s);
                if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
            }
            if (t == 0) { ids[k] = bi; pw[k] = bv; lg[bi] = -3.402823466e+38f; }
            __syncwarp();
        }
        if (t == 0) {
            const float mx = pw[0];
            float w[kTopK > 0 ? kTopK : 1];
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
                // §45.1: ex_map permutes the owner GPU; router_ids keeps the GLOBAL id 0..511.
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


// ---- §44.15 native-quant expert MoE. The routed experts stay in their checkpoint blocks
// (IQ2_S gate/up, IQ4_NL down, IQ3_S/IQ3_XXS where the mix uses them) and every block is decoded
// inline by gx::iqmoe::dot32, so an expert that lives in mapped host memory only pays the PCIe
// read on the miss path -- no repack, no staging copy, no graph break (Design A).
__device__ __forceinline__ const uint8_t* tp2_ex_range(const LayerAddr& L, int j) {
    static_assert(gx::ActiveSpec::kLocExp <= gx::kExOvfBase,
                  "Wave D0 ex_ovf sentinel requires ActiveSpec::kLocExp <= kExOvfBase");
    const int s = L.ex_loc ? L.ex_loc[j] : j;
    const int64_t stride = L.ex_gb + L.ex_ub + L.ex_db;
    if (s >= gx::kExOvfBase) return (const uint8_t*)L.ex_ovf + (int64_t)(s - gx::kExOvfBase) * stride;
    return (s >= 0) ? ((const uint8_t*)L.ex_vram + (int64_t)s * stride)
                    : ((const uint8_t*)L.ex_host + (int64_t)(-s - 1) * stride);
}

__global__ void k_moe_gu_iqn(Args P) {
    GX_KACQ();
    const int j = (int)blockIdx.y;
    if (j >= *P.n_local) return;
    const LayerAddr& L = P.lay[0];
    const int nw = (int)(blockDim.x >> 5);
    const int wid = (int)(threadIdx.x >> 5);
    const int lane = (int)(threadIdx.x & 31);
    const int r = (int)blockIdx.x * nw + wid;
    if (r >= kFfn) return;
    const int li = tp_local_expert(P.local_e[j]);   // local expert index of this slot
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
        // §44.16: exactly ONE warp (r == 0) reports the touch/miss for this slot, so a decode step
        // costs kTopK/(2 ranks) = 5 atomics per layer per card instead of 640 (one per row-warp).
        if (r == 0) {
            if (L.ex_hits) atomicAdd(&L.ex_hits[li], 1u);
            if (L.ex_miss && L.ex_loc && L.ex_loc[li] < 0) atomicAdd(L.ex_miss, 1);
        }
        P.hbuf[(size_t)j * kFfn + r] = silu_f(ag) * au;
    }
}

__global__ void k_moe_down_iqn(Args P) {
    GX_KACQ();
    const int nw = (int)(blockDim.x >> 5);
    const int wid = (int)(threadIdx.x >> 5);
    const int lane = (int)(threadIdx.x & 31);
    const int r = (int)blockIdx.x * nw + wid;
    if (r >= kEmbd) return;
    const LayerAddr& L = P.lay[0];
    const int nl = *P.n_local;
    const int64_t nbs = kFfn >> 5;
    float acc = 0.0f;
    for (int j = 0; j < nl; ++j) {
        const uint8_t* ex =
            tp2_ex_range(L, tp_local_expert(P.local_e[j])) + L.ex_gb + L.ex_ub + (int64_t)r * L.ex_rbd;
        float a = 0.0f;
        for (int64_t sb = lane; sb < nbs; sb += 32)
            a += gx::iqmoe::dot32(ex, sb, (int)L.ex_dt, P.hbuf + (size_t)j * kFfn);
        acc = fmaf(P.lw[j], gx::iqmoe::warp_sum(a), acc);
    }
    if (lane == 0) P.routed[r] = acc;
}

__global__ void k_moe_gu(Args P) {
    GX_KACQ();
    // 4 output rows per warp (grid.x = kFfn/4 rows / warps, grid.y = expert slot). One row per
    // warp was latency-bound at ~35 GB/s; the 4-row form keeps 4 code streams in flight.
    const int j = (int)blockIdx.y;
    if (j >= *P.n_local) return;
    const uint8_t* ex = (const uint8_t*)P.lay[0].exps +
                        (int64_t)tp_local_expert(P.local_e[j]) * kExpertBytes;
    const int nw = (int)(blockDim.x >> 5);
    const int wid = (int)(threadIdx.x >> 5);
    const int lane = (int)(threadIdx.x & 31);
    const int r0 = (blockIdx.x * nw + wid) * 4;
    if (r0 >= kFfn) return;
    float g[4], u[4];
    q2soa_rows_dot(ex, kFfn, kEmbd, r0, 4, P.mixed, lane, g);
    q2soa_rows_dot(ex + kExpertMatBytes, kFfn, kEmbd, r0, 4, P.mixed, lane, u);
    if (lane == 0) {
        float* h = P.hbuf + (size_t)j * kFfn;
#pragma unroll
        for (int k = 0; k < 4; ++k) h[r0 + k] = silu_f(g[k]) * u[k];
    }
}

__global__ void k_moe_down(Args P) {
    GX_KACQ();
    const int nw = (int)((blockDim.x * gridDim.x) >> 5);
    const int wid = (int)((blockIdx.x * blockDim.x + threadIdx.x) >> 5);
    const int lane = (int)(threadIdx.x & 31);
    const int nl = *P.n_local;
    for (int64_t r0 = (int64_t)wid * 4; r0 < kEmbd; r0 += (int64_t)nw * 4) {
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (int j = 0; j < nl; ++j) {
            const uint8_t* ex = (const uint8_t*)P.lay[0].exps +
                                (int64_t)tp_local_expert(P.local_e[j]) * kExpertBytes;
            const float* h = P.hbuf + (size_t)j * kFfn;
            float d[4];
            q2soa_rows_dot(ex + 2 * kExpertMatBytes, kEmbd, kFfn, r0, 4, h, lane, d);
#pragma unroll
            for (int k = 0; k < 4; ++k) acc[k] = fmaf(P.lw[j], d[k], acc[k]);
        }
        if (lane == 0) {
#pragma unroll
            for (int k = 0; k < 4; ++k) P.routed[r0 + k] = acc[k];
        }
    }
}

// ------------------------------------------------------------------ Â§44.7 Step 1: MoE Q2_0 fast
// The Â§44.6 form gave one LANE a whole 64-value block, so a lane needed 64 x floats live and the
// R=4 variant blew up to 192 VGPRs and 46 GB/s.  Here four lanes split one block (16 codes each
// from a single uint32) and eight blocks are covered per warp step, so a lane keeps just 16 x
// floats - shared by all eight dots of the four gate rows and four up rows.  Eight code loads are
// issued before the first decode, which is what keeps the memory system fed at ~40 VGPRs.
GXK void ld_x8f(const float* __restrict__ p, float* __restrict__ o) {
    const float4 a = *(const float4*)p;
    const float4 b = *(const float4*)(p + 4);
    o[0] = a.x; o[1] = a.y; o[2] = a.z; o[3] = a.w;
    o[4] = b.x; o[5] = b.y; o[6] = b.z; o[7] = b.w;
}

GXK void q2soa_gu4(const uint8_t* __restrict__ ex, const float* __restrict__ x, int lane,
                   int64_t r0, float* __restrict__ g, float* __restrict__ u) {
    const int sub = lane >> 2;    // which of the 8 blocks in this warp step
    const int part = lane & 3;    // 16-value slice inside the block
    const int64_t nb = kEmbd >> 6;
    const int64_t cb = kEmbd >> 2;
    const int64_t xo = 16 * (int64_t)part;
    const uint8_t* cg = ex + r0 * cb;
    const uint8_t* cu = cg + kExpertMatBytes;
    const uint16_t* sg = (const uint16_t*)(ex + (int64_t)kFfn * cb) + r0 * nb;
    const uint16_t* su = (const uint16_t*)(ex + kExpertMatBytes + (int64_t)kFfn * cb) + r0 * nb;
    float ag[4] = {0.f, 0.f, 0.f, 0.f};
    float au[4] = {0.f, 0.f, 0.f, 0.f};
    for (int64_t b = sub; b < nb; b += 8) {
        float xv[16];
        ld_x8f(x + (b << 6) + xo, xv);
        ld_x8f(x + (b << 6) + xo + 8, xv + 8);
        uint32_t wg[4], wu[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            wg[k] = *(const uint32_t*)(cg + k * cb + b * 16 + 4 * part);
            wu[k] = *(const uint32_t*)(cu + k * cb + b * 16 + 4 * part);
        }
        float sx = 0.0f;
#pragma unroll
        for (int i = 0; i < 16; ++i) sx += xv[i];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            float qg = 0.0f, qu = 0.0f;
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                qg = fmaf((float)((wg[k] >> (2 * i)) & 3u), xv[i], qg);
                qu = fmaf((float)((wu[k] >> (2 * i)) & 3u), xv[i], qu);
            }
            ag[k] += h2f(sg[k * nb + b]) * (qg - sx);   // sum q*x - sum x  ==  sum (q-1)*x
            au[k] += h2f(su[k * nb + b]) * (qu - sx);
        }
    }
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        g[k] = warp_red(ag[k]);
        u[k] = warp_red(au[k]);
    }
}

__global__ void k_moe_gu4(Args P) {
    GX_KACQ();
    const int j = (int)blockIdx.y;
    if (j >= *P.n_local) return;
    const uint8_t* ex =
        (const uint8_t*)P.lay[0].exps + (int64_t)tp_local_expert(P.local_e[j]) * kExpertBytes;
    const int nw = (int)(blockDim.x >> 5);
    const int wid = (int)(threadIdx.x >> 5);
    const int lane = (int)(threadIdx.x & 31);
    const int r0 = (blockIdx.x * nw + wid) * 4;
    if (r0 >= kFfn) return;
    float g[4], u[4];
    q2soa_gu4(ex, P.mixed, lane, r0, g, u);
    if (lane == 0) {
        float* h = P.hbuf + (size_t)j * kFfn;
#pragma unroll
        for (int k = 0; k < 4; ++k) h[r0 + k] = silu_f(g[k]) * u[k];
    }
}

// Down projection (K = kFfn = 640) for one expert, four rows per warp sharing one h window.
GXK void q2soa_down4(const uint8_t* __restrict__ exd, const float* __restrict__ h, int lane,
                     int64_t r0, float* __restrict__ out) {
    const int sub = lane >> 2;
    const int part = lane & 3;
    const int64_t nb = kFfn >> 6;
    const int64_t cb = kFfn >> 2;
    const int64_t xo = 16 * (int64_t)part;
    const uint8_t* cd = exd + r0 * cb;
    const uint16_t* sd = (const uint16_t*)(exd + (int64_t)kEmbd * cb) + r0 * nb;
    float acc[4] = {0.f, 0.f, 0.f, 0.f};
    for (int64_t b = sub; b < nb; b += 8) {
        float xv[16];
        ld_x8f(h + (b << 6) + xo, xv);
        ld_x8f(h + (b << 6) + xo + 8, xv + 8);
        uint32_t w[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) w[k] = *(const uint32_t*)(cd + k * cb + b * 16 + 4 * part);
        float sx = 0.0f;
#pragma unroll
        for (int i = 0; i < 16; ++i) sx += xv[i];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            float q = 0.0f;
#pragma unroll
            for (int i = 0; i < 16; ++i) q = fmaf((float)((w[k] >> (2 * i)) & 3u), xv[i], q);
            acc[k] += h2f(sd[k * nb + b]) * (q - sx);
        }
    }
#pragma unroll
    for (int k = 0; k < 4; ++k) out[k] = warp_red(acc[k]);
}

__global__ void k_moe_down4(Args P) {
    GX_KACQ();
    const int nw = (int)((blockDim.x * gridDim.x) >> 5);
    const int wid = (int)((blockIdx.x * blockDim.x + threadIdx.x) >> 5);
    const int lane = (int)(threadIdx.x & 31);
    const int nl = *P.n_local;
    for (int64_t r0 = (int64_t)wid * 4; r0 < kEmbd; r0 += (int64_t)nw * 4) {
        float acc[4] = {0.f, 0.f, 0.f, 0.f};
        for (int j = 0; j < nl; ++j) {
            const uint8_t* ex =
                (const uint8_t*)P.lay[0].exps + (int64_t)tp_local_expert(P.local_e[j]) * kExpertBytes;
            float d[4];
            q2soa_down4(ex + 2 * kExpertMatBytes, P.hbuf + (size_t)j * kFfn, lane, r0, d);
#pragma unroll
            for (int k = 0; k < 4; ++k) acc[k] = fmaf(P.lw[j], d[k], acc[k]);
        }
        if (lane == 0) {
#pragma unroll
            for (int k = 0; k < 4; ++k) P.routed[r0 + k] = acc[k];
        }
    }
}


// Â§44.7 Step 1 (second geometry): the four-rows-per-warp variants launch only 200 blocks
// (1600 warps) for gate+up and 640 warps for down â€” roughly one block per CU â€” and measured
// 63 GB/s.  One warp per row-pair (gate/up) and one warp per output row (down) keep the exact
// per-lane arithmetic (same block stripe b = sub, sub+8, ...; same warp_red; same expert order)
// while raising the resident warp count to 6400 / 2560.
__global__ void k_moe_gu1(Args P) {
    GX_KACQ();
    const int j = (int)blockIdx.y;
    if (j >= *P.n_local) return;
    const uint8_t* ex =
        (const uint8_t*)P.lay[0].exps + (int64_t)tp_local_expert(P.local_e[j]) * kExpertBytes;
    const int nw = (int)(blockDim.x >> 5);
    const int wid = (int)(threadIdx.x >> 5);
    const int lane = (int)(threadIdx.x & 31);
    const int r = (int)blockIdx.x * nw + wid;
    if (r >= kFfn) return;
    const int sub = lane >> 2;    // which of the 8 blocks in this warp step
    const int part = lane & 3;    // 16-value slice inside the block
    const int64_t nb = kEmbd >> 6;
    const int64_t cb = kEmbd >> 2;
    const int64_t xo = 16 * (int64_t)part;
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

__global__ void k_moe_down1(Args P) {
    GX_KACQ();
    const int nw = (int)((blockDim.x * gridDim.x) >> 5);
    const int wid = (int)((blockIdx.x * blockDim.x + threadIdx.x) >> 5);
    const int lane = (int)(threadIdx.x & 31);
    const int sub = lane >> 2;
    const int part = lane & 3;
    const int64_t nb = kFfn >> 6;     // 10 blocks of 64 values
    const int64_t cb = kFfn >> 2;     // 160 codes per row
    const int64_t xo = 16 * (int64_t)part;
    const int nl = *P.n_local;
    for (int64_t r = wid; r < kEmbd; r += nw) {
        float acc = 0.0f;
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
        if (lane == 0) P.routed[r] = acc;
    }
}

// Shared expert: two native gemvs (gate -> sh_h, up -> hbuf scratch) then this silu-mul.
// §44.7 Step 1b — shared-memory x staging for the expert GEMVs.  Both kernels used to
// re-read the ENTIRE input vector once per output row (each warp walked all 2560 floats),
// i.e. ~32 MB of redundant x traffic per layer against only 4.6 MB of expert weights; that
// redundancy, not the DRAM stream, WAS the measured 3.3 ms.  A block now stages the input
// in shared memory once and every warp reads it from there.  The per-element arithmetic
// order is untouched (same values, same order), so results stay bit-identical.
__global__ void k_moe_gu2(Args P) {
    GX_KACQ();
    __shared__ float xs[kEmbd];
    const int j = (int)blockIdx.y;
    if (j >= *P.n_local) return;
    for (int i = (int)threadIdx.x; i < (int)kEmbd; i += (int)blockDim.x) xs[i] = P.mixed[i];
    __syncthreads();
    const uint8_t* ex =
        (const uint8_t*)P.lay[0].exps + (int64_t)tp_local_expert(P.local_e[j]) * kExpertBytes;
    const int nw = (int)(blockDim.x >> 5);
    const int wid = (int)(threadIdx.x >> 5);
    const int lane = (int)(threadIdx.x & 31);
    const int r = (int)blockIdx.x * nw + wid;
    if (r >= kFfn) return;
    const int sub = lane >> 2;
    const int part = lane & 3;
    const int64_t nb = kEmbd >> 6;
    const int64_t cb = kEmbd >> 2;
    const int64_t xo = 16 * (int64_t)part;
    const uint8_t* cg = ex + (int64_t)r * cb;
    const uint8_t* cu = cg + kExpertMatBytes;
    const uint16_t* sg = (const uint16_t*)(ex + (int64_t)kFfn * cb) + (int64_t)r * nb;
    const uint16_t* su =
        (const uint16_t*)(ex + kExpertMatBytes + (int64_t)kFfn * cb) + (int64_t)r * nb;
    float ag = 0.0f, au = 0.0f;
    for (int64_t b = sub; b < nb; b += 8) {
        const int64_t o = (b << 6) + xo;
        const float4 xa = *(const float4*)(xs + o);
        const float4 xb = *(const float4*)(xs + o + 4);
        const float4 xc = *(const float4*)(xs + o + 8);
        const float4 xd = *(const float4*)(xs + o + 12);
        const float xv[16] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w,
                              xc.x, xc.y, xc.z, xc.w, xd.x, xd.y, xd.z, xd.w};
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

__global__ void k_moe_down2(Args P) {
    GX_KACQ();
    __shared__ float hs[kFfn];
    const int nw = (int)(blockDim.x >> 5);
    const int wid = (int)(threadIdx.x >> 5);
    const int lane = (int)(threadIdx.x & 31);
    const int r = (int)blockIdx.x * nw + wid;   // one output row per warp (grid is exact)
    if (r >= kEmbd) return;
    const int sub = lane >> 2;
    const int part = lane & 3;
    const int64_t nb = kFfn >> 6;
    const int64_t cb = kFfn >> 2;
    const int64_t xo = 16 * (int64_t)part;
    const int nl = *P.n_local;
    float acc = 0.0f;
    for (int j = 0; j < nl; ++j) {
        __syncthreads();
        for (int i = (int)threadIdx.x; i < (int)kFfn; i += (int)blockDim.x)
            hs[i] = P.hbuf[(size_t)j * kFfn + i];
        __syncthreads();
        const uint8_t* ex =
            (const uint8_t*)P.lay[0].exps + (int64_t)tp_local_expert(P.local_e[j]) * kExpertBytes;
        const uint8_t* base = ex + 2 * kExpertMatBytes;
        const uint8_t* cd = base + (int64_t)r * cb;
        const uint16_t* sd = (const uint16_t*)(base + (int64_t)kEmbd * cb) + (int64_t)r * nb;
        float a = 0.0f;
        for (int64_t b = sub; b < nb; b += 8) {
            const int64_t o = (b << 6) + xo;
            const float4 xa = *(const float4*)(hs + o);
            const float4 xb = *(const float4*)(hs + o + 4);
            const float4 xc = *(const float4*)(hs + o + 8);
            const float4 xd = *(const float4*)(hs + o + 12);
            const float xv[16] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w,
                                  xc.x, xc.y, xc.z, xc.w, xd.x, xd.y, xd.z, xd.w};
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
    if (lane == 0) P.routed[r] = acc;
}

__global__ void k_sh_mul(Args P) {
    GX_KACQ();
    for (int r = threadIdx.x + blockIdx.x * blockDim.x; r < kFfn;
         r += blockDim.x * gridDim.x)
        P.sh_h[r] = silu_f(P.sh_h[r]) * P.hbuf[r];
}

// 44.14 Step 2.2: shared-expert gate+up+SwiGLU in ONE launch.  Row r of the gate matrix and row r
// of the up matrix are reduced by the same warp from the same 32-value activation block, so the
// SwiGLU silu(g)*u lands in sh_h without the separate up-GEMV launch and the k_sh_mul pass.  The
// dot products keep gemv_i8soa_sdot4 / gemv_n4soa_sdot4's exact lane order, so sh_h is bit-identical
// to that three-launch sequence.
template <int DM16>
__global__ void k_gemv_swiglu_i8(const int8_t* __restrict__ Wg, const float2* __restrict__ Dg,
                                 const int8_t* __restrict__ Wu, const float2* __restrict__ Du,
                                 const float* __restrict__ x, float* __restrict__ out, int64_t M,
                                 int64_t K) {
    GX_KACQ();
    extern __shared__ __align__(16) char bq_raw[];
    gxi::BlockQ8_1* bq = (gxi::BlockQ8_1*)bq_raw;
    const int64_t nb = K >> 5;
    for (int64_t b = (int64_t)threadIdx.x; b < nb; b += (int64_t)blockDim.x)
        gxi::ibq_make(x + (b << 5), bq + b);
    __syncthreads();
    const int lane = (int)(threadIdx.x & 31u);
    const int wp = (int)(threadIdx.x >> 5);
    const int64_t row = (int64_t)(blockIdx.x * 8 + wp);
    if (row >= M) return;
    const int64_t ng = K >> 4;
    const int64_t nd = DM16 ? (K >> 4) : (K >> 5);
    const int8_t* wg = Wg + row * K;
    const int8_t* wu = Wu + row * K;
    const float2* dg = Dg + row * nd;
    const float2* du = Du + row * nd;
    float ag = 0.0f, au = 0.0f;
    for (int64_t g = lane; g < ng; g += 32) {
        const gxi::BlockQ8_1& bk = bq[g >> 1];
        const uint4 qx = *(const uint4*)(bk.qs + (((int)(g) & 1) << 4));
        const float sy = ((int)(g) & 1) ? bk.sy1 : bk.sy0;
        const uint4 w1 = *(const uint4*)(wg + (g << 4));
        int a = gxi::sdot4((int)w1.x, (int)qx.x, 0);
        a = gxi::sdot4((int)w1.y, (int)qx.y, a);
        a = gxi::sdot4((int)w1.z, (int)qx.z, a);
        a = gxi::sdot4((int)w1.w, (int)qx.w, a);
        const float2 d1 = dg[DM16 ? g : (g >> 1)];
        ag = fmaf(d1.x * bk.d, (float)a, ag) - d1.y * (bk.d * sy);
        const uint4 w2 = *(const uint4*)(wu + (g << 4));
        int c = gxi::sdot4((int)w2.x, (int)qx.x, 0);
        c = gxi::sdot4((int)w2.y, (int)qx.y, c);
        c = gxi::sdot4((int)w2.z, (int)qx.z, c);
        c = gxi::sdot4((int)w2.w, (int)qx.w, c);
        const float2 d2 = du[DM16 ? g : (g >> 1)];
        au = fmaf(d2.x * bk.d, (float)c, au) - d2.y * (bk.d * sy);
    }
    ag = gxi::warp_red(ag);
    au = gxi::warp_red(au);
    if (lane == 0) out[row] = silu_f(ag) * au;
}

__global__ void k_gemv_swiglu_n4(const uint8_t* __restrict__ Wg, const float2* __restrict__ Dg,
                                 const uint8_t* __restrict__ Wu, const float2* __restrict__ Du,
                                 const float* __restrict__ x, float* __restrict__ out, int64_t M,
                                 int64_t K) {
    GX_KACQ();
    extern __shared__ __align__(16) char bq_raw[];
    gxi::BlockQ8_1* bq = (gxi::BlockQ8_1*)bq_raw;
    const int64_t nb = K >> 5;
    for (int64_t b = (int64_t)threadIdx.x; b < nb; b += (int64_t)blockDim.x)
        gxi::ibq_make(x + (b << 5), bq + b);
    __syncthreads();
    const int lane = (int)(threadIdx.x & 31u);
    const int wp = (int)(threadIdx.x >> 5);
    const int64_t row = (int64_t)(blockIdx.x * 8 + wp);
    if (row >= M) return;
    const uint8_t* wg = Wg + row * (K >> 1);
    const uint8_t* wu = Wu + row * (K >> 1);
    const float2* dg = Dg + row * nb;
    const float2* du = Du + row * nb;
    float ag = 0.0f, au = 0.0f;
    for (int64_t b = lane; b < nb; b += 32) {
        const gxi::BlockQ8_1& bk = bq[b];
        const uint4 qx = *(const uint4*)(bk.qs);
        const uint4 qy = *(const uint4*)(bk.qs + 16);
        const uint4 w1 = *(const uint4*)(wg + (b << 4));
        int a = gxi::sdot4((int)(w1.x & 0x0F0F0F0Fu), (int)qx.x, 0);
        a = gxi::sdot4((int)(w1.y & 0x0F0F0F0Fu), (int)qx.y, a);
        a = gxi::sdot4((int)(w1.z & 0x0F0F0F0Fu), (int)qx.z, a);
        a = gxi::sdot4((int)(w1.w & 0x0F0F0F0Fu), (int)qx.w, a);
        a = gxi::sdot4((int)((w1.x >> 4) & 0x0F0F0F0Fu), (int)qy.x, a);
        a = gxi::sdot4((int)((w1.y >> 4) & 0x0F0F0F0Fu), (int)qy.y, a);
        a = gxi::sdot4((int)((w1.z >> 4) & 0x0F0F0F0Fu), (int)qy.z, a);
        a = gxi::sdot4((int)((w1.w >> 4) & 0x0F0F0F0Fu), (int)qy.w, a);
        const float2 d1 = dg[b];
        ag = fmaf(d1.x * bk.d, (float)a, ag) - d1.y * (bk.d * (bk.sy0 + bk.sy1));
        const uint4 w2 = *(const uint4*)(wu + (b << 4));
        int c = gxi::sdot4((int)(w2.x & 0x0F0F0F0Fu), (int)qx.x, 0);
        c = gxi::sdot4((int)(w2.y & 0x0F0F0F0Fu), (int)qx.y, c);
        c = gxi::sdot4((int)(w2.z & 0x0F0F0F0Fu), (int)qx.z, c);
        c = gxi::sdot4((int)(w2.w & 0x0F0F0F0Fu), (int)qx.w, c);
        c = gxi::sdot4((int)((w2.x >> 4) & 0x0F0F0F0Fu), (int)qy.x, c);
        c = gxi::sdot4((int)((w2.y >> 4) & 0x0F0F0F0Fu), (int)qy.y, c);
        c = gxi::sdot4((int)((w2.z >> 4) & 0x0F0F0F0Fu), (int)qy.z, c);
        c = gxi::sdot4((int)((w2.w >> 4) & 0x0F0F0F0Fu), (int)qy.w, c);
        const float2 d2 = du[b];
        au = fmaf(d2.x * bk.d, (float)c, au) - d2.y * (bk.d * (bk.sy0 + bk.sy1));
    }
    ag = gxi::warp_red(ag);
    au = gxi::warp_red(au);
    if (lane == 0) out[row] = silu_f(ag) * au;
}

// 44.14 Step 2.2b: shared-expert sh_down GEMV with the k_moe_combine affine folded into its
// epilogue: out[row] = routed[row] + 0.5*sh_gate[0]*dot, bit-identical to sh_down + k_moe_combine
// (same dot, same fma order, and the 0.5 factor is an exact binary scaling).
template <int DM16>
__global__ void k_gemv_comb_i8(const int8_t* __restrict__ W, const float2* __restrict__ D,
                               const float* __restrict__ x, float* __restrict__ out,
                               const float* __restrict__ routed, const float* __restrict__ sh_gate,
                               int64_t M, int64_t K) {
    GX_KACQ();
    extern __shared__ __align__(16) char bq_raw[];
    gxi::BlockQ8_1* bq = (gxi::BlockQ8_1*)bq_raw;
    const int64_t nb = K >> 5;
    for (int64_t b = (int64_t)threadIdx.x; b < nb; b += (int64_t)blockDim.x)
        gxi::ibq_make(x + (b << 5), bq + b);
    __syncthreads();
    const int lane = (int)(threadIdx.x & 31u);
    const int wp = (int)(threadIdx.x >> 5);
    const int64_t row = (int64_t)(blockIdx.x * 8 + wp);
    if (row >= M) return;
    const int64_t ng = K >> 4;
    const int64_t nd = DM16 ? (K >> 4) : (K >> 5);
    const int8_t* w = W + row * K;
    const float2* d = D + row * nd;
    float acc = 0.0f;
    for (int64_t g = lane; g < ng; g += 32) {
        const gxi::BlockQ8_1& bk = bq[g >> 1];
        const uint4 qx = *(const uint4*)(bk.qs + (((int)(g) & 1) << 4));
        const uint4 wv = *(const uint4*)(w + (g << 4));
        int a = gxi::sdot4((int)wv.x, (int)qx.x, 0);
        a = gxi::sdot4((int)wv.y, (int)qx.y, a);
        a = gxi::sdot4((int)wv.z, (int)qx.z, a);
        a = gxi::sdot4((int)wv.w, (int)qx.w, a);
        const float2 dv = d[DM16 ? g : (g >> 1)];
        const float sy = ((int)(g) & 1) ? bk.sy1 : bk.sy0;
        acc = fmaf(dv.x * bk.d, (float)a, acc) - dv.y * (bk.d * sy);
    }
    acc = gxi::warp_red(acc);
    if (lane == 0) out[row] = routed[row] + (kShScale * sh_gate[0]) * acc;
}

__global__ void k_gemv_comb_n4(const uint8_t* __restrict__ W, const float2* __restrict__ D,
                               const float* __restrict__ x, float* __restrict__ out,
                               const float* __restrict__ routed, const float* __restrict__ sh_gate,
                               int64_t M, int64_t K) {
    GX_KACQ();
    extern __shared__ __align__(16) char bq_raw[];
    gxi::BlockQ8_1* bq = (gxi::BlockQ8_1*)bq_raw;
    const int64_t nb = K >> 5;
    for (int64_t b = (int64_t)threadIdx.x; b < nb; b += (int64_t)blockDim.x)
        gxi::ibq_make(x + (b << 5), bq + b);
    __syncthreads();
    const int lane = (int)(threadIdx.x & 31u);
    const int wp = (int)(threadIdx.x >> 5);
    const int64_t row = (int64_t)(blockIdx.x * 8 + wp);
    if (row >= M) return;
    const uint8_t* w = W + row * (K >> 1);
    const float2* d = D + row * nb;
    float acc = 0.0f;
    for (int64_t b = lane; b < nb; b += 32) {
        const gxi::BlockQ8_1& bk = bq[b];
        const uint4 qx = *(const uint4*)(bk.qs);
        const uint4 qy = *(const uint4*)(bk.qs + 16);
        const uint4 wv = *(const uint4*)(w + (b << 4));
        int a = gxi::sdot4((int)(wv.x & 0x0F0F0F0Fu), (int)qx.x, 0);
        a = gxi::sdot4((int)(wv.y & 0x0F0F0F0Fu), (int)qx.y, a);
        a = gxi::sdot4((int)(wv.z & 0x0F0F0F0Fu), (int)qx.z, a);
        a = gxi::sdot4((int)(wv.w & 0x0F0F0F0Fu), (int)qx.w, a);
        a = gxi::sdot4((int)((wv.x >> 4) & 0x0F0F0F0Fu), (int)qy.x, a);
        a = gxi::sdot4((int)((wv.y >> 4) & 0x0F0F0F0Fu), (int)qy.y, a);
        a = gxi::sdot4((int)((wv.z >> 4) & 0x0F0F0F0Fu), (int)qy.z, a);
        a = gxi::sdot4((int)((wv.w >> 4) & 0x0F0F0F0Fu), (int)qy.w, a);
        const float2 dv = d[b];
        acc = fmaf(dv.x * bk.d, (float)a, acc) - dv.y * (bk.d * (bk.sy0 + bk.sy1));
    }
    acc = gxi::warp_red(acc);
    if (lane == 0) out[row] = routed[row] + (kShScale * sh_gate[0]) * acc;
}

__global__ void k_sh_gate(Args P) {
    GX_KACQ();
    const uint16_t* w = (const uint16_t*)P.lay[0].sh_inp;
    float s = 0.0f;
    for (int i = threadIdx.x; i < kEmbd; i += blockDim.x) s = fmaf(bf2f(w[i]), P.mixed[i], s);
    s = block_red(s);
    if (threadIdx.x == 0) P.sh_gate[0] = sigm_f(s);
}

__global__ void k_moe_combine(Args P) {
    GX_KACQ();
    // The shared expert is replicated on BOTH cards, so each card contributes exactly half of
    // it: 0.5*x is an exact binary scaling, hence 0.5s + 0.5s == s bit-exactly after the peer
    // AR sum (round(0.5*x) == 0.5*round(x) for every finite x).
    const float w = kShScale * P.sh_gate[0];
    for (int i = threadIdx.x + blockIdx.x * blockDim.x; i < kEmbd;
         i += blockDim.x * gridDim.x)
        P.block_out[i] = P.routed[i] + w * P.sh_out[i];
}

// ---------------------------------------------------------------- PLE (layer 1)
__global__ void k_ple_key(Args P) {
    GX_KACQ();
    const int nw = (int)((blockDim.x * gridDim.x) >> 5);
    const int wid = (int)((blockIdx.x * blockDim.x + threadIdx.x) >> 5);
    const int lane = (int)(threadIdx.x & 31);
    for (int64_t r = wid; r < kD; r += nw) {
        const float v = q2soa_row_dot((const uint8_t*)P.ple_key, kD, kEmbd, r, P.ple_emb, lane);
        if (lane == 0) P.ple_key_out[r] = v;
    }
}

__global__ void k_ple_value(Args P) {
    GX_KACQ();
    const int nw = (int)((blockDim.x * gridDim.x) >> 5);
    const int wid = (int)((blockIdx.x * blockDim.x + threadIdx.x) >> 5);
    const int lane = (int)(threadIdx.x & 31);
    const uint16_t* W = (const uint16_t*)P.ple_value;
    for (int64_t r = wid; r < kEmbd; r += nw) {
        const uint16_t* row = W + (size_t)r * kEmbd;
        float s = 0.0f;
        for (int64_t i = lane; i < kEmbd; i += 32) s = fmaf(bf2f(row[i]), P.ple_emb[i], s);
        s = warp_red(s);
        if (lane == 0) P.ple_value_out[r] = s;
    }
}

__global__ void k_ple_norm(float* v, const float* gamma) {
    GX_KACQ();
    float* x = v + (size_t)blockIdx.x * kEmbd;
    float ss = 0.0f;
    for (int i = threadIdx.x; i < kEmbd; i += blockDim.x) ss = fmaf(x[i], x[i], ss);
    ss = block_red(ss);
    __shared__ float r;
    if (threadIdx.x == 0) r = rsqrtf(ss / (float)kEmbd + kRmsEps);
    __syncthreads();
    for (int i = threadIdx.x; i < kEmbd; i += blockDim.x) x[i] = x[i] * r * gamma[(size_t)blockIdx.x * kEmbd + i];
}

__global__ void k_ple_norm_to(const float* src, const float* gamma, float* dst) {
    GX_KACQ();
    const float* x = src + (size_t)blockIdx.x * kEmbd;
    float* y = dst + (size_t)blockIdx.x * kEmbd;
    float ss = 0.0f;
    for (int i = threadIdx.x; i < kEmbd; i += blockDim.x) ss = fmaf(x[i], x[i], ss);
    ss = block_red(ss);
    __shared__ float r;
    if (threadIdx.x == 0) r = rsqrtf(ss / (float)kEmbd + kRmsEps);
    __syncthreads();
    for (int i = threadIdx.x; i < kEmbd; i += blockDim.x) y[i] = x[i] * r * gamma[(size_t)blockIdx.x * kEmbd + i];
}

__global__ void k_ple_score(Args P) {
    GX_KACQ();
    const int c = blockIdx.x;
    const float* k = P.ple_key_out + (size_t)c * kEmbd;
    const float* q = P.gated + (size_t)c * kEmbd;    // normalised R (query)
    float s = 0.0f;
    for (int i = threadIdx.x; i < kEmbd; i += blockDim.x) s = fmaf(k[i], q[i], s);
    s = block_red(s);
    if (threadIdx.x == 0) P.ple_score[c] = s * rsqrtf((float)kEmbd);
}

__global__ void k_ple_gate(Args P) {
    GX_KACQ();
    if (threadIdx.x < 4) {
        const int c = (int)threadIdx.x;
        const float s = P.ple_score[c];
        const float mag = sqrtf(fmaxf(fabsf(s), 1e-6f));
        const float sg = (s > 0.0f) ? 1.0f : ((s < 0.0f) ? -1.0f : 0.0f);
        P.ple_gate[c] = sigm_f(sg * mag);
    }
}

__global__ void k_ple_broadcast(Args P) {
    GX_KACQ();
    for (int i = threadIdx.x + blockIdx.x * blockDim.x; i < kD; i += blockDim.x * gridDim.x)
        P.gated[i] = P.ple_value_out[i % kEmbd] * P.ple_gate[i / kEmbd];
}

__global__ void k_ple_conv(Args P) {
    GX_KACQ();
    // result = hidden + gated + silu(conv); history stores the *normalised* stream.
    // ple_conv1d.weight arrives as f16 (gather_conv(..., true)) -- read it as __half.
    const __half* w = (const __half*)P.ple_conv;
    for (int c = threadIdx.x + blockIdx.x * blockDim.x; c < kD; c += blockDim.x * gridDim.x) {
        float* h = P.ple_hist + (size_t)c * kPleHist;
        const float cur = P.xn[c];
        float s = fmaf(__half2float(w[c * 4 + 0]), h[0], 0.0f);
        s = fmaf(__half2float(w[c * 4 + 1]), h[3], s);
        s = fmaf(__half2float(w[c * 4 + 2]), h[6], s);
        s = fmaf(__half2float(w[c * 4 + 3]), cur, s);
        // the reference keeps a 9-deep ring and reads taps 0/3/6, then shifts by ONE
        // (h[r] = h[r+1], h[8] = cur): taps are (cur-9, cur-6, cur-3, cur), not (cur-3..cur)
#pragma unroll
        for (int r = 0; r < kPleHist - 1; ++r) h[r] = h[r + 1];
        h[kPleHist - 1] = cur;
        P.R[c] += P.gated[c] + silu_f(s);
    }
}

// ---------------------------------------------------------------- final head
__global__ void k_hc_gated_full(Args P) {
    GX_KACQ();
    for (int i = threadIdx.x + blockIdx.x * blockDim.x; i < kD;
         i += blockDim.x * gridDim.x)
        P.gated[i] = P.xn[i] * sigm_f(P.gate[i]);
}

__global__ void k_hc_mixed_full(Args P) {
    GX_KACQ();
    for (int d = threadIdx.x + blockIdx.x * blockDim.x; d < kEmbd;
         d += blockDim.x * gridDim.x)
        P.mixed[d] = 0.25f * (P.gated[d] + P.gated[kEmbd + d] +
                              P.gated[2 * kEmbd + d] + P.gated[3 * kEmbd + d]);
}
#endif  // !GX_ACTIVE_IS_GLIMMER15

// Q8_K round-trip, exactly like the oracle/ggml: ONE 256-element block per blockIdx,
// signed extreme of the block (not |max|), iscale = -128/mx, clamp [-128,127].
__global__ void k_q8k_roundtrip(float* x, int n) {
    GX_KACQ();
    const int base = (int)blockIdx.x * 256;
    if (base >= n) return;
    const int cnt = min(256, n - base);
    float a = 0.0f, m = 0.0f;
    for (int i = (int)threadIdx.x; i < cnt; i += (int)blockDim.x) {
        const float v = x[base + i];
        const float av = fabsf(v);
        if (av > a) { a = av; m = v; }
    }
    // reduce (|v|, signed v) within each 32-lane group, then across groups
    for (int off = 16; off > 0; off >>= 1) {
        const float oa = __shfl_down(a, off), om = __shfl_down(m, off);
        if (oa > a) { a = oa; m = om; }
    }
    __shared__ float sh_a[32], sh_m[32];
    const int ng = (int)(blockDim.x >> 5);
    if ((threadIdx.x & 31) == 0) { sh_a[threadIdx.x >> 5] = a; sh_m[threadIdx.x >> 5] = m; }
    __syncthreads();
    __shared__ float isc_s;
    if (threadIdx.x == 0) {
        float ba = 0.0f, bm = 0.0f;
        for (int g = 0; g < ng; ++g)
            if (sh_a[g] > ba) { ba = sh_a[g]; bm = sh_m[g]; }
        isc_s = (bm != 0.0f) ? (-128.0f / bm) : 0.0f;
    }
    __syncthreads();
    const float isc = isc_s;
    for (int i = (int)threadIdx.x; i < cnt; i += (int)blockDim.x) {
        float q = rintf(isc * x[base + i]);
        q = fminf(fmaxf(q, -128.0f), 127.0f);
        x[base + i] = (isc != 0.0f) ? q / isc : 0.0f;
    }
}

// 16 blocks: one CU scanning 124160 logits cost 107 us/token (measured with rocprofv3).
// Each block reduces its own contiguous slice here; k_step_end folds the 16 (v, i) pairs in
// block order with a strict '>', so the winner is the lowest index on an exact tie.
__device__ float g_am_v[16];
__device__ int g_am_i[16];

__global__ void k_head_argmax(Args P) {
    GX_KACQ();
    __shared__ float sv[256];
    __shared__ int si[256];
    const int nb = 16;
    const int chunk = (int)((kHeadRowsLoc + nb - 1) / nb);
    const int lo = (int)blockIdx.x * chunk;
    const int hi = (lo + chunk < (int)kHeadRowsLoc) ? lo + chunk : (int)kHeadRowsLoc;
    float bv = -1e30f;
    int bi = 0;
    for (int i = lo + (int)threadIdx.x; i < hi; i += (int)blockDim.x) {
        const float v = P.logits_loc[i];
        if (v > bv) { bv = v; bi = i; }
    }
    sv[threadIdx.x] = bv;
    si[threadIdx.x] = bi;
    __syncthreads();
    for (unsigned s = blockDim.x >> 1; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            if (sv[threadIdx.x + s] > sv[threadIdx.x]) {
                sv[threadIdx.x] = sv[threadIdx.x + s];
                si[threadIdx.x] = si[threadIdx.x + s];
            }
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        g_am_v[blockIdx.x] = sv[0];
        g_am_i[blockIdx.x] = si[0];
    }
}

__global__ void k_step_end(Args P) {
    GX_KACQ();
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        if (!P.bp4_greedy) {
            // fold the 16 k_head_argmax partials in block order (strict '>' keeps the lowest index)
            float bv = -1e30f;
            int bi = 0;
            for (int b = 0; b < 16; ++b) {
                if (g_am_v[b] > bv) { bv = g_am_v[b]; bi = g_am_i[b]; }
            }
            P.am_val[P.rank] = bv;
            P.am_idx[P.rank] = P.rank * kHeadRowsLoc + bi;
        }
        *P.cur_pos += 1;
    }
}

}  // namespace tp2
}  // namespace gx

#include "kernels/tp2_head_topk.hip"
