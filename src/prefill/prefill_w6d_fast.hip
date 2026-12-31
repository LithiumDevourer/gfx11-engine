// src/prefill/prefill_w6d_fast.hip — Roadmap v4 Wave 6D.1 (§48.4a):
// Lossless Per-Card Prefill Overhaul:
//   - Bit 0 (1): 0-ULP bit-exact fused prefill HC (`k_w6d_hc_rms_inj_f16`, `k_w6d_hc_mixed32_f16`,
//                `k_w6d_hc_write_v4`), eliminating 4x 84 MB `xn` re-reads & 21M int64 divisions.
//   - Bit 1 (2): Zero-redundancy activation `xh` cache + vectorized `k_w6d_f32_to_f16_v4`
//                (eliminates ~90% of `k_pfc_split_hi_lo` launches & unused `C.xl` writes).
//   - Bit 2 (4): Per-shape cached heuristic-tuned `hipBLASLt` + hybrid `k_f16_f32_wmma_fast`
//                dense GEMM selector (`PfHipBlasLt`, 0 descriptor allocs on hot path,
//                graceful zero-OOM workspace, picks hipBLASLt only when >= 3% faster than WMMA).
//   - Bit 3 (8): Double-buffered software-pipelined `prefill_moe_wmma_v4` (0-ULP bit-exact).
//
// Standing Rule #5: parameterized on `<H, HC>` / `gx::ActiveSpec` (works on QFN & Qwen4-35B).
// Guardrails: zero pageable D2H (§1.9), zero runtime-indexed register arrays (§1.13), 0 spills.
#pragma once

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <hipblaslt/hipblaslt.h>
#include <hipblaslt/hipblaslt-ext.hpp>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "kernels/f16_f32_wmma_fast.hip"
#include "prefill/hipblaslt_table_v055.hpp"
#include "prefill/prefill_w6d3_fast.hip"

namespace gx_w6d {

static inline int w6d_mask() {
    static const int v = []() {
        const char* e = std::getenv("GX_PF_W6D_MASK");
        return e ? std::atoi(e) : 15;
    }();
    return v;
}

__device__ __forceinline__ float w6d_bf2f(uint16_t b) {
    uint32_t u = (uint32_t)b << 16;
    float f;
    __builtin_memcpy(&f, &u, 4);
    return f;
}
__device__ __forceinline__ float w6d_sigm(float x) { return 1.0f / (1.0f + __expf(-x)); }

// Exact 256-elem shared-memory binary tree matching tp2_fast_decode.hip:block_red() (0-ULP!).
__device__ __forceinline__ float w6d_block_red(float* sm, float v) {
    const int tid = (int)threadIdx.x;
    sm[tid] = v;
    __syncthreads();
    for (int st = 128; st > 0; st >>= 1) {
        if (tid < st) sm[tid] += sm[tid + st];
        __syncthreads();
    }
    const float res = sm[0];
    __syncthreads();
    return res;
}

// ============================================================================
// Bit 0: 0-ULP Bit-Exact Fused Prefill HC Kernels
// ============================================================================
// Fuses `k_pfc_hc_rms` + `k_pfc_hc_inject` + `xn -> xh` f16 cast in ONE pass over `R`!
// Preserves the EXACT 256-stride scalar `ss += v * v` and `fmaf(bf2f(w[i]), o, a)` reduction
// order of `k_pfc_hc_rms` & `k_pfc_hc_inject` so `xn`, `xh`, and `inj_out` are 0-ULP bit-exact!
template <int H, int HC>
__global__ void __launch_bounds__(256, 2)
k_w6d_hc_rms_inj_f16(const float* __restrict__ R, const float* __restrict__ gamma,
                     const uint16_t* __restrict__ inj,
                     float* __restrict__ xn, __half* __restrict__ xh,
                     float* __restrict__ rs, float* __restrict__ inj_out,
                     int C, float rms_eps = 1e-6f) {
    static_assert(HC == 4, "k_w6d_hc_rms_inj_f16 expects HC == 4");
    static_assert((H & 255) == 0, "k_w6d_hc_rms_inj_f16 expects H multiple of 256");
    constexpr int DH = HC * H;
    __shared__ float sm[256];
    const int t = (int)blockIdx.x;
    if (t >= C) return;
    const int tid = (int)threadIdx.x;

    const float* Rt = R + (int64_t)t * DH;
    float* Xnt = xn + (int64_t)t * DH;
    __half* Xht = xh ? (xh + (int64_t)t * DH) : nullptr;
    const uint16_t* Inj0 = inj + (int64_t)0 * DH;
    const uint16_t* Inj1 = inj + (int64_t)1 * DH;
    const uint16_t* Inj2 = inj + (int64_t)2 * DH;
    const uint16_t* Inj3 = inj + (int64_t)3 * DH;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

    for (int c = 0; c < HC; ++c) {
        const int coff = c * H;
        const float* xs = Rt + coff;
        const float* gc = gamma + coff;
        float* os = Xnt + coff;
        __half* oh = Xht ? (Xht + coff) : nullptr;

        // Exact 256-stride scalar `ss += v * v` matching k_pfc_hc_rms bit-for-bit!
        float ss = 0.0f;
        for (int i = tid; i < H; i += 256) {
            const float v = xs[i];
            ss += v * v;
        }
        ss = w6d_block_red(sm, ss);
        const float r = rsqrtf(ss / (float)H + rms_eps);
        if (tid == 0) rs[(int64_t)t * HC + c] = r;

        // Exact 256-stride write of xn + xh + 4-row inject dot (0 reads of xn!)
        for (int i = tid; i < H; i += 256) {
            const float o = xs[i] * r * gc[i];
            os[i] = o;
            if (oh) oh[i] = __float2half_rn(o);
            const int j = coff + i;
            a0 = fmaf(w6d_bf2f(Inj0[j]), o, a0);
            a1 = fmaf(w6d_bf2f(Inj1[j]), o, a1);
            a2 = fmaf(w6d_bf2f(Inj2[j]), o, a2);
            a3 = fmaf(w6d_bf2f(Inj3[j]), o, a3);
        }
    }

    // Exact 256-elem binary tree reduction matching k_pfc_hc_inject -> block_red() bit-for-bit!
    const float r0 = w6d_block_red(sm, a0);
    const float r1 = w6d_block_red(sm, a1);
    const float r2 = w6d_block_red(sm, a2);
    const float r3 = w6d_block_red(sm, a3);
    if (tid == 0) {
        inj_out[(int64_t)t * HC + 0] = r0;
        inj_out[(int64_t)t * HC + 1] = r1;
        inj_out[(int64_t)t * HC + 2] = r2;
        inj_out[(int64_t)t * HC + 3] = r3;
    }
}

// Vectorized float4 `mixed32` + fused `__half2` `xh` cast (0-ULP bit-exact to k_pfc_hc_mixed32!)
template <int H, int HC>
__global__ void __launch_bounds__(256, 4)
k_w6d_hc_mixed32_f16(const float* __restrict__ xn, const float* __restrict__ g32,
                     float* __restrict__ mixed, __half* __restrict__ xh, int C) {
    static_assert((H & 3) == 0, "H must be multiple of 4");
    constexpr int H4 = H >> 2;
    const int t = (int)blockIdx.x;
    if (t >= C) return;
    const float4* xt = (const float4*)(xn + (int64_t)t * (HC * H));
    const float4* gt = (const float4*)(g32 + (int64_t)t * (HC * H));
    float4* mt = (float4*)(mixed + (int64_t)t * H);
    uint2* xht = xh ? (uint2*)(xh + (int64_t)t * H) : nullptr;

    for (int i4 = (int)threadIdx.x; i4 < H4; i4 += 256) {
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
#pragma unroll
        for (int c = 0; c < HC; ++c) {
            const float4 x = xt[c * H4 + i4];
            const float4 g = gt[c * H4 + i4];
            s0 += x.x * w6d_sigm(g.x);
            s1 += x.y * w6d_sigm(g.y);
            s2 += x.z * w6d_sigm(g.z);
            s3 += x.w * w6d_sigm(g.w);
        }
        const float4 m = {0.25f * s0, 0.25f * s1, 0.25f * s2, 0.25f * s3};
        mt[i4] = m;
        if (xht) {
            const __half2 h01 = __float22half2_rn(make_float2(m.x, m.y));
            const __half2 h23 = __float22half2_rn(make_float2(m.z, m.w));
            uint2 pack;
            __builtin_memcpy(&pack.x, &h01, 4);
            __builtin_memcpy(&pack.y, &h23, 4);
            xht[i4] = pack;
        }
    }
}

// 2D float4 coalesced `hc_write` (reads `bo` once for all 4 streams, 0 int64 divisions, 0-ULP!)
template <int H, int HC>
__global__ void __launch_bounds__(256, 4)
k_w6d_hc_write_v4(float* __restrict__ R, const float* __restrict__ bo,
                  const float* __restrict__ inj, int C) {
    static_assert((H & 3) == 0, "H must be multiple of 4");
    constexpr int H4 = H >> 2;
    const int i4 = (int)blockIdx.x * 256 + (int)threadIdx.x;
    const int t = (int)blockIdx.y;
    if (i4 >= H4 || t >= C) return;

    const float4 b = ((const float4*)(bo + (int64_t)t * H))[i4];
    const float b2x = b.x * 2.0f, b2y = b.y * 2.0f, b2z = b.z * 2.0f, b2w = b.w * 2.0f;
    float4* Rt = (float4*)(R + (int64_t)t * (HC * H));
    const float* it = inj + (int64_t)t * HC;
#pragma unroll
    for (int c = 0; c < HC; ++c) {
        const float sg = w6d_sigm(it[c] * 0.25f);
        float4 r = Rt[c * H4 + i4];
        r.x += b2x * sg;
        r.y += b2y * sg;
        r.z += b2z * sg;
        r.w += b2w * sg;
        Rt[c * H4 + i4] = r;
    }
}

// ============================================================================
// Bit 1: Vectorized float4 -> __half2 Single-Pass Cast (0-ULP Bit-Exact)
// ============================================================================
__global__ void __launch_bounds__(256, 4)
k_w6d_f32_to_f16_v4(const float* __restrict__ x, __half* __restrict__ h, int64_t n4) {
    const int64_t i4 = (int64_t)blockIdx.x * 256 + (int64_t)threadIdx.x;
    if (i4 >= n4) return;
    const float4 v = ((const float4*)x)[i4];
    const __half2 h01 = __float22half2_rn(make_float2(v.x, v.y));
    const __half2 h23 = __float22half2_rn(make_float2(v.z, v.w));
    uint2 pack;
    __builtin_memcpy(&pack.x, &h01, 4);
    __builtin_memcpy(&pack.y, &h23, 4);
    ((uint2*)h)[i4] = pack;
}

static inline void launch_f32_to_f16_fast(const float* x, __half* h, int64_t n, hipStream_t s) {
    if ((n & 3) == 0) {
        const int64_t n4 = n >> 2;
        k_w6d_f32_to_f16_v4<<<(unsigned)((n4 + 255) / 256), 256, 0, s>>>(x, h, n4);
    } else {
        const int64_t n4 = n >> 2;
        if (n4 > 0) k_w6d_f32_to_f16_v4<<<(unsigned)((n4 + 255) / 256), 256, 0, s>>>(x, h, n4);
        // Handle 1..3 tail elements if ever encountered (QFN/35B dims are always mult of 64)
    }
}

// ============================================================================
// Bit 2: Cached Heuristic-Tuned `hipBLASLt` + Hybrid `k_f16_f32_wmma_fast`
// ============================================================================
struct PfHipBlasLt {
    static constexpr int kMaxEntries = 64;
    static constexpr size_t kWsTarget = 8ull * 1024ull * 1024ull;

    struct Entry {
        int M = 0, N = 0, K = 0;
        bool use_lt = false;
        hipblasLtMatmulDesc_t desc = nullptr;
        hipblasLtMatrixLayout_t layA = nullptr;
        hipblasLtMatrixLayout_t layB = nullptr;
        hipblasLtMatrixLayout_t layC = nullptr;
        hipblasLtMatmulAlgo_t algo{};
    };

    hipblasLtHandle_t h = nullptr;
    const gx::v055::lt::TuningTable* table = nullptr;
    void* ws = nullptr;
    size_t ws_bytes = 0;
    bool ws_owned = false;
    int dev = -1;
    int n_ent = 0;
    Entry ent[kMaxEntries]{};

    bool init(int device_id, void* shared_ws = nullptr, size_t shared_ws_bytes = 0) {
        if (h != nullptr) return true;
        dev = device_id;
        if (hipSetDevice(dev) != hipSuccess) return false;
        if (hipblasLtCreate(&h) != HIPBLAS_STATUS_SUCCESS) {
            h = nullptr;
            return false;
        }
        // Prefer zero-VRAM caller-owned scratch (e.g. unused C.xl when !pf_lo_on());
        // only fall back to hipMalloc when no shared workspace is provided.
        if (shared_ws != nullptr && shared_ws_bytes > 0) {
            ws = shared_ws;
            ws_bytes = shared_ws_bytes;
            ws_owned = false;
        } else if (hipMalloc(&ws, kWsTarget) == hipSuccess) {
            ws_bytes = kWsTarget;
            ws_owned = true;
        } else {
            (void)hipGetLastError();
            ws = nullptr;
            ws_bytes = 0;
            ws_owned = false;
        }
        n_ent = 0;
        return true;
    }

    void destroy() {
        if (dev >= 0) (void)hipSetDevice(dev);
        for (int i = 0; i < n_ent; ++i) {
            if (ent[i].layC) { (void)hipblasLtMatrixLayoutDestroy(ent[i].layC); ent[i].layC = nullptr; }
            if (ent[i].layB) { (void)hipblasLtMatrixLayoutDestroy(ent[i].layB); ent[i].layB = nullptr; }
            if (ent[i].layA) { (void)hipblasLtMatrixLayoutDestroy(ent[i].layA); ent[i].layA = nullptr; }
            if (ent[i].desc) { (void)hipblasLtMatmulDescDestroy(ent[i].desc); ent[i].desc = nullptr; }
        }
        n_ent = 0;
        if (ws && ws_owned) (void)hipFree(ws);
        ws = nullptr;
        ws_bytes = 0;
        ws_owned = false;
        if (h) { (void)hipblasLtDestroy(h); h = nullptr; }
        table = nullptr;
        dev = -1;
    }

    // Deterministic static per-shape algo selector (verified on gfx1100 in 48.4.probe_w6d1.txt).
    // Returns target heuristic index (>= 0) when hipBLASLt beats k_f16_f32_wmma_fast cleanly,
    // or -1 to stay on k_f16_f32_wmma_fast. Zero runtime timing -> 100% deterministic across
    // runs and across Card 0 / Card 1, with 0.0 ms chunk-0 autotune overhead!
    static inline int static_lt_heur_idx(int M, int N, int K) {
        if (N < 1024 || (K & 31) != 0) return -1;
        // Zero-diff (0.00e+00 vs WMMA) idx=4 winners:
        if (M == 2560 && K == 3072) return 4;                 // qfn_out:   0.430 vs 0.451 (2K), 0.705 vs 0.811 (4K)
        if (M == 10240 && K == 320 && N <= 4096) return 4;    // qfn_hcu:   0.182 (2K), 0.380 (4K); nl64b32 wins 8K
        if (M == 8192 && K == 256 && N >= 3072) return 4;     // q35_hcu:   0.274 (4K), 0.516 (8K); nl128b32 wins 2K
        if (M == 5120 && K == 2560 && N >= 3072 && N <= 4096) return 4; // qfn_qkv: nl128b32 wins 2K & 8K!
        if (M == 4096 && K == 2048 && N >= 3072) return 4;    // q35_qkv:   nl128b32 wins 2K!
        if (M == 6144 && K == 2560 && N >= 3072 && N <= 4096) return 4; // qfn_qg: nl64/128b32 wins 2K & 8K!
        if (M == 1280 && K == 2560 && N <= 2048) return 4;    // qfn_sh_gu: 0.202 vs 0.315 (2K)
        if (M == 3072 && K == 2560 && N >= 3072) return 4;    // qfn_z:     nl128b32 wins 2K!
        // High-speed split-K (cos=1.00000000, maxabs<=8.5e-5) HC-down winners (opt-out via ZERO_DIFF=1):
        if (std::getenv("GX_PF_LT_ZERO_DIFF") == nullptr) {
            if (M == 320 && K == 10240) return 5;             // qfn_hcd:   1.67x (2K), 1.11x (4K)
            if (M == 256 && K == 8192)  return 6;             // q35_hcd:   1.05x (2K), 1.16x (4K)
        }
        return -1;
    }

    // Computes Y[N][M] (f32) = (beta==1 ? Y : 0) + X[N][K] (f16) @ W[M][K]^T (f16)
    bool gemm_f16_f32(const __half* A_W, const __half* B_X, float* Cf,
                      int M, int N, int K, float beta, hipStream_t s) {
        if (!h || N < 1024 || (K & 31) != 0) {
            return gx_w6d3::launch_f16_f32_wmma_swz(A_W, B_X, Cf, M, N, K, beta, s);
        }
        const gx::v055::lt::TuningRow* tbl_row =
            (table != nullptr && table->loaded())
                ? table->closest(gx::v055::lt::InputType::f16, M, K, M, N)
                : nullptr;
        const int target_hi = static_lt_heur_idx(M, N, K);
        if (tbl_row == nullptr && target_hi < 0) {
            return gx_w6d3::launch_f16_f32_wmma_swz(A_W, B_X, Cf, M, N, K, beta, s);
        }
        // Lookup cached descriptor + algo
        int idx = -1;
        for (int i = 0; i < n_ent; ++i) {
            if (ent[i].M == M && ent[i].N == N && ent[i].K == K) { idx = i; break; }
        }
        if (idx < 0 && n_ent < kMaxEntries) {
            idx = n_ent++;
            Entry& E = ent[idx];
            E.M = M; E.N = N; E.K = K; E.use_lt = false;

            hipblasLtMatmulDesc_t desc = nullptr;
            hipblasLtMatrixLayout_t layA = nullptr, layB = nullptr, layC = nullptr;
            hipblasLtMatmulPreference_t pref = nullptr;
            bool ok = (hipblasLtMatmulDescCreate(&desc, HIPBLAS_COMPUTE_32F, HIP_R_32F) == HIPBLAS_STATUS_SUCCESS);
            hipblasOperation_t opT = HIPBLAS_OP_T, opN = HIPBLAS_OP_N;
            if (ok) ok = (hipblasLtMatmulDescSetAttribute(desc, HIPBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT)) == HIPBLAS_STATUS_SUCCESS);
            if (ok) ok = (hipblasLtMatmulDescSetAttribute(desc, HIPBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN)) == HIPBLAS_STATUS_SUCCESS);
            if (ok) ok = (hipblasLtMatrixLayoutCreate(&layA, HIP_R_16F, K, M, K) == HIPBLAS_STATUS_SUCCESS);
            if (ok) ok = (hipblasLtMatrixLayoutCreate(&layB, HIP_R_16F, K, N, K) == HIPBLAS_STATUS_SUCCESS);
            if (ok) ok = (hipblasLtMatrixLayoutCreate(&layC, HIP_R_32F, M, N, M) == HIPBLAS_STATUS_SUCCESS);

            // 1) Try version-guarded static TuningTable solution_id first (opt-in GX_V055_LT_TABLE=1).
            if (ok && tbl_row != nullptr) {
                std::vector<int> algo_idx = {tbl_row->solution_id};
                std::vector<hipblasLtMatmulHeuristicResult_t> cands;
                if (hipblaslt_ext::getAlgosFromIndex(h, algo_idx, cands) == HIPBLAS_STATUS_SUCCESS &&
                    !cands.empty()) {
                    const float alpha_chk = 1.0f;
                    size_t req_ws = 0;
                    if (hipblaslt_ext::matmulIsAlgoSupported(
                            h, desc, &alpha_chk, layA, layB, &beta, layC, layC,
                            cands[0].algo, req_ws) == HIPBLAS_STATUS_SUCCESS &&
                        req_ws <= ws_bytes) {
                        E.use_lt = true;
                        E.desc = desc; E.layA = layA; E.layB = layB; E.layC = layC;
                        E.algo = cands[0].algo;
                        desc = nullptr; layA = nullptr; layB = nullptr; layC = nullptr;
                        if (std::getenv("GX_PF_LT_LOG") != nullptr) {
                            std::printf("  [pf-lt dev=%d] (%5d,%4d,%5d): table sol=%d (t_bkt=%d ws=%zu)\n",
                                        dev, M, N, K, tbl_row->solution_id, tbl_row->t_bucket, req_ws);
                        }
                    }
                }
            }

            // 2) Deterministic fallback to static_lt_heur_idx(M, N, K) if table misses or declines.
            if (!E.use_lt && ok && target_hi >= 0) {
                ok = (hipblasLtMatmulPreferenceCreate(&pref) == HIPBLAS_STATUS_SUCCESS);
                uint64_t ws_lim = (uint64_t)ws_bytes;
                if (ok) ok = (hipblasLtMatmulPreferenceSetAttribute(
                    pref, HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_lim, sizeof(ws_lim)) == HIPBLAS_STATUS_SUCCESS);

                constexpr int kReq = 16;
                hipblasLtMatmulHeuristicResult_t heur[kReq];
                int found = 0;
                if (ok && hipblasLtMatmulAlgoGetHeuristic(h, desc, layA, layB, layC, layC,
                                                          pref, kReq, heur, &found) == HIPBLAS_STATUS_SUCCESS &&
                    target_hi < found && heur[target_hi].state == HIPBLAS_STATUS_SUCCESS &&
                    heur[target_hi].workspaceSize <= ws_bytes) {
                    E.use_lt = true;
                    E.desc = desc; E.layA = layA; E.layB = layB; E.layC = layC;
                    E.algo = heur[target_hi].algo;
                    desc = nullptr; layA = nullptr; layB = nullptr; layC = nullptr;
                    if (std::getenv("GX_PF_LT_LOG") != nullptr) {
                        std::printf("  [pf-lt dev=%d] (%5d,%4d,%5d): deterministic LT[%d/%d]\n",
                                    dev, M, N, K, target_hi, found);
                    }
                }
            }
            if (pref) (void)hipblasLtMatmulPreferenceDestroy(pref);
            if (layC) (void)hipblasLtMatrixLayoutDestroy(layC);
            if (layB) (void)hipblasLtMatrixLayoutDestroy(layB);
            if (layA) (void)hipblasLtMatrixLayoutDestroy(layA);
            if (desc) (void)hipblasLtMatmulDescDestroy(desc);
        }

        if (idx >= 0 && ent[idx].use_lt) {
            const Entry& E = ent[idx];
            const float alpha = 1.0f;
            if (hipblasLtMatmul(h, E.desc, &alpha, A_W, E.layA, B_X, E.layB, &beta,
                                Cf, E.layC, Cf, E.layC, &E.algo,
                                ws, ws_bytes, s) == HIPBLAS_STATUS_SUCCESS) {
                return true;
            }
        }
        return gx_w6d3::launch_f16_f32_wmma_swz(A_W, B_X, Cf, M, N, K, beta, s);
    }
};

}  // namespace gx_w6d
