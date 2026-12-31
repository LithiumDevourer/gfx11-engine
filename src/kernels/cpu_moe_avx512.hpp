// plans/cpu_moe_avx512.hpp — §45.2 Decoupled 7800X3D AVX-512 Cold-Expert Branch in Plain CPU RAM.
//
// Architecture:
//   - Moves overflow (cold) routed experts OUT of GPU-pinned hipHostMalloc into plain anonymous
//     CPU RAM (posix_memalign(64) + MADV_HUGEPAGE), eliminating Linux's 50% TTM pin cap (~31 GiB)
//     and unlocking ~46-48 GiB cold overflow so Unsloth v3.1 UD-Q4_K_XL (~78-83 GiB excl. ngram)
//     fits natively with ~10-15 GiB host RAM free.
//   - Uses a tiny coherent GPU<->CPU doorbell per card (~168 KiB, hipHostMallocCoherent, HIP-graph
//     safe, monotonic epoch counter, wall_clock64 errflag watchdog).
//   - Supports BOTH T=1 decode AND expert-deduplicated batched verify (T=2..8, e.g., --spec 4 T=5):
//     each cold expert is read ONCE from DDR5 / 96 MiB 3D V-Cache across all active tokens in its
//     bitmask, overlapped behind VRAM hot experts + shared expert on both 7900 XTX cards.
//   - Compiles cleanly under hipcc: all x86_64 AVX-512 intrinsics are strictly guarded under
//     `#if !defined(__HIP_DEVICE_COMPILE__) && defined(__x86_64__)` with target attributes
//     `avx512f,avx512bw,avx512vl,fma,f16c` (plus a portable scalar fallback).
#pragma once

#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>

#if !defined(__HIP_DEVICE_COMPILE__) && defined(__x86_64__)
#include <immintrin.h>
#include <pthread.h>
#include <sched.h>
#endif

#if !defined(GX_CPU_MOE_HOST_ONLY_DOT_TEST)
#include <hip/hip_runtime.h>
#endif

#include "common/iq_decode.hpp"
#include "common/iq_tables.hpp"
#include "common/model_spec.hpp"
#include "common/quant_all.hpp"
#include "kernels/kacq_s50.cuh"
#include "kernels/mxfp4_rdna3.cuh"
#if !defined(__HIP_DEVICE_COMPILE__)
#include "kernels/cu_moe_bridge.hpp"
#endif
#if !defined(GX_CPU_MOE_HOST_ONLY_DOT_TEST)
#include "kernels/moe_v03_lookahead_ar.hip"
#endif

namespace gx {
namespace cpumoe {
namespace gxiq = gx::iq;

static constexpr int kMaxLayers = gx::ActiveSpec::kLayers;
static constexpr int kEmbd      = gx::ActiveSpec::kEmbd;
static constexpr int kMoeIn     = (gx::ActiveSpec::kMoeInputDim > 0) ? gx::ActiveSpec::kMoeInputDim : gx::ActiveSpec::kEmbd;
static constexpr int kFfn       = gx::ActiveSpec::kFfn;
static constexpr int kTopK      = gx::ActiveSpec::kTopK;
static constexpr int kMaxT      = 16;
static constexpr int kMaxCold   = kMaxT * kTopK;   // <= kMaxT * kTopK unique cold local experts per layer
#if !defined(GX_CPU_MOE_HOST_ONLY_DOT_TEST)
static_assert(kMaxT == gx::nvmemoe::kT4MaxT, "kMaxT must match gx::nvmemoe::kT4MaxT");

static inline bool cpu_moe_mirror_enabled() {
    static const bool v = []() {
        const char* e = std::getenv("GX_CPU_MOE_MIRROR");
        return !(e && e[0] == '0');
    }();
    return v;
}

static inline bool cpu_moe_bal_enabled() {
    static const bool v = []() {
        const char* e = std::getenv("GX_CPU_MOE_BAL");
        return !(e && e[0] == '0');
    }();
    return v;
}

// Coherent GPU<->CPU doorbell & activation/output exchange ring (double-buffered mixed_buf[2]).
struct alignas(4096) CpuMoeRing {
    alignas(64) uint32_t req_epoch;
    alignas(64) uint32_t ack_epoch;
    alignas(64) uint32_t req_layer;
    uint32_t req_T;
    uint32_t req_ncold;
    uint32_t req_slot;
    int32_t  cold_host_slot[kMaxCold];
    uint32_t cold_mask[kMaxCold];
    float    cold_w[kMaxCold][kMaxT];
    // §45.2c: per-token order table, cold_by_slot[t][j] = cold-entry index of token t's
    // top-k slot j (-1 = no cold expert in that slot).  Line 3 sums each token in THIS order.
    int16_t  cold_by_slot[kMaxT][kTopK];
    alignas(64) float mixed_buf[2][kMaxT][kMoeIn];
    alignas(64) float cold_out[kMaxT][kMoeIn];
    // §50.5 Lever 1: per-token local expert IDs captured by tid==0 for 100%-DIFF=0 live adapt.
    // v0.5.0 S5: widen to uint16_t ONLY when kLocExp > 256 (Qfn_TP1_Spec) so QfnSpec/35B stay byte-identical.
    using TokLiT = gx::ActiveSpec::LocalExpIdxT;
    uint8_t tok_nl[kMaxT][kMaxLayers];
    TokLiT  tok_li[kMaxT][kMaxLayers][kTopK];
    // Stage 6.5: Tier-4 NVMe-to-VRAM HipFile P2P staging pointers (nullptr/0 when --nvme-moe OFF).
    gx::nvmemoe::T4Ring* t4_ring;
    uint8_t*             t4_vram_uc;
    float*               t4_hbuf;
    uint32_t             t4_cap;
    uint32_t             t4_pad0;
    uint64_t             t4_layer_mask;
    // Wave-A T6 (GX_V03_MOE_LOOK=1): isolated tail sidecar ring (v0.2.1 fields untouched above).
    gx::v03_moe::V03LookTail v03_look;
};

// Device-side descriptor stored inside gx::tp2::Args (POD, HIP-graph safe).
struct CpuMoeDev {
    CpuMoeRing* ring;        // Device alias of CpuMoeRing (nullptr when disabled)
    uint32_t*   epoch_ctr;   // [1] monotonic GPU-side doorbell epoch
    uint32_t*   pending_ep;  // [1] 0 if current layer had 0 cold experts, else awaited epoch
    int32_t     timeout_us;  // Watchdog timeout (default 500000 us = 500 ms)
};
#endif  // !GX_CPU_MOE_HOST_ONLY_DOT_TEST

// ============================================================================================
// DEVICE KERNELS (HIP-graph safe, zero host round-trip, fast-path 0.3 us when ncold == 0)
// ============================================================================================
#if defined(__HIPCC__)

// T=1 cold-expert split & doorbell ring (1 block x 256 threads).
// Filters P.local_e[0..nl-1] in place: VRAM-resident (ex_loc[li] >= 0) stay for GPU kernels,
// cold (ex_loc[li] < 0) are published to ring->cold_* and trigger the 7800X3D worker pool.
__global__ void k_cpu_moe_dispatch_t1(CpuMoeDev D, const float* __restrict__ mixed,
                                      int* __restrict__ local_e, float* __restrict__ lw,
                                      int* __restrict__ n_local, const int* __restrict__ ex_loc,
                                      unsigned int* __restrict__ ex_hits, int* __restrict__ ex_miss,
                                      int L, int mixed_prewritten = 0) {
    GX_KACQ();
    __shared__ int sh_ncold;
    const int tid = (int)threadIdx.x;
    if (tid == 0) {
        const int nl = *n_local;
        int nhot = 0;
        int ncold = 0;
        CpuMoeRing* R = D.ring;
        const int nl_c = (nl < 0) ? 0 : (nl > kTopK ? kTopK : nl);
        if (L >= 0 && L < kMaxLayers) R->tok_nl[0][L] = (uint8_t)nl_c;
        bool init_cbs = false;
        for (int j = 0; j < nl; ++j) {
            const int le = local_e[j];
            const int li = (gx::ActiveSpec::kTP > 1) ? (le >> 1) : le;
            if (L >= 0 && L < kMaxLayers && j < kTopK) R->tok_li[0][L][j] = (CpuMoeRing::TokLiT)li;
            const int s = ex_loc ? ex_loc[li] : li;
            if (s >= 0) {
                local_e[nhot] = le;
                lw[nhot] = lw[j];
                ++nhot;
            } else {
                if (!init_cbs) {
                    init_cbs = true;
                    for (int c0 = 0; c0 < kTopK; ++c0) R->cold_by_slot[0][c0] = (int16_t)-1;
                }
                R->cold_host_slot[ncold] = ~s;
                R->cold_mask[ncold] = 1u;
                R->cold_w[ncold][0] = lw[j];
                R->cold_by_slot[0][j] = (int16_t)ncold;
                ++ncold;
                if (ex_hits) atomicAdd(&ex_hits[li], 1u);
                if (ex_miss) atomicAdd(ex_miss, 1);
            }
        }
        *n_local = nhot;
        sh_ncold = ncold;
        if (ncold == 0) {
            *D.pending_ep = 0u;
            __threadfence_system();
        }
    }
    __syncthreads();
    const int ncold = sh_ncold;
    if (ncold == 0) return;

    const uint32_t slot = (uint32_t)(L & 1);
    if (!mixed_prewritten) {
        const float4* src4 = (const float4*)mixed;
        float4* dst4 = (float4*)D.ring->mixed_buf[slot][0];
        for (int i = tid; i < (kMoeIn >> 2); i += 256) dst4[i] = src4[i];
        __threadfence_system();
        __syncthreads();
    }

    if (tid == 0) {
        CpuMoeRing* R = D.ring;
        R->req_layer = (uint32_t)L;
        R->req_T = 1u;
        R->req_ncold = (uint32_t)ncold;
        R->req_slot = slot;
        __threadfence_system();
        const uint32_t ep = (*D.epoch_ctr) + 1u;
        *D.epoch_ctr = ep;
        *D.pending_ep = ep;
        __hip_atomic_store(&R->req_epoch, ep, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
    }
}

// T=1 wait on CPU completion & accumulate cold_out[0] into P.routed and P.block_out (1 block x 256).
__global__ void k_cpu_moe_wait_add_t1(CpuMoeDev D, float* __restrict__ routed,
                                      float* __restrict__ block_out, int* __restrict__ errflag,
                                      float* __restrict__ R_hcw = nullptr,
                                      const float* __restrict__ inj_hcw = nullptr,
                                      int hcw_delta_only = 0) {
    GX_KACQ();
    __shared__ uint32_t sh_ep;
    __shared__ int sh_ok;
    const int tid = (int)threadIdx.x;
    if (tid == 0) {
        const uint32_t ep = *D.pending_ep;
        sh_ep = ep;
        sh_ok = 1;
        if (ep != 0u) {
            CpuMoeRing* R = D.ring;
            const long long t0 = wall_clock64();
            const long long lim = (long long)(D.timeout_us > 0 ? D.timeout_us : 500000) * 100ll;
            while (__hip_atomic_load(&R->ack_epoch, __ATOMIC_RELAXED,
                                     __HIP_MEMORY_SCOPE_SYSTEM) < ep) {
                __builtin_amdgcn_s_sleep(1);
                if ((long long)(wall_clock64() - t0) > lim) {
                    if (errflag) *errflag = 1;
                    sh_ok = 0;
                    break;
                }
            }
            if (sh_ok) {
                (void)__hip_atomic_load(&R->ack_epoch, __ATOMIC_ACQUIRE,
                                        __HIP_MEMORY_SCOPE_SYSTEM);
                __threadfence_system();
            }
        }
    }
    __syncthreads();
    if (!sh_ok) return;
    if (sh_ep == 0u && (hcw_delta_only != 0 || R_hcw == nullptr || inj_hcw == nullptr)) return;
    if (sh_ep != 0u) {
        const float4* c4 = (const float4*)D.ring->cold_out[0];
        float4* r4 = (float4*)routed;
        float4* b4 = (float4*)block_out;
        float sc[gx::ActiveSpec::kHc];
        const bool add_delta = (kMoeIn == kEmbd && hcw_delta_only != 0 && R_hcw != nullptr && inj_hcw != nullptr);
        if (add_delta) {
#pragma unroll
            for (int c = 0; c < gx::ActiveSpec::kHc; ++c)
                sc[c] = 1.0f / (1.0f + __expf(-(inj_hcw[c] * 0.25f)));
        }
        for (int i = tid; i < (kMoeIn >> 2); i += 256) {
            const float4 cv = c4[i];
            float4 rv = r4[i];
            rv.x += cv.x; rv.y += cv.y; rv.z += cv.z; rv.w += cv.w;
            r4[i] = rv;
            float4 bv = b4[i];
            bv.x += cv.x; bv.y += cv.y; bv.z += cv.z; bv.w += cv.w;
            b4[i] = bv;
            if constexpr (kMoeIn == kEmbd) {
                if (add_delta) {
                    const float r2x = cv.x * 2.0f, r2y = cv.y * 2.0f, r2z = cv.z * 2.0f, r2w = cv.w * 2.0f;
#pragma unroll
                    for (int c = 0; c < gx::ActiveSpec::kHc; ++c) {
                        float4* rp = (float4*)(R_hcw + (size_t)c * kEmbd) + i;
                        float4 hv = *rp;
                        hv.x += r2x * sc[c]; hv.y += r2y * sc[c]; hv.z += r2z * sc[c]; hv.w += r2w * sc[c];
                        *rp = hv;
                    }
                }
            }
        }
        if (add_delta) return;
    }
    if constexpr (kMoeIn == kEmbd) {
        if (hcw_delta_only == 0 && R_hcw != nullptr && inj_hcw != nullptr) {
            const float4* b4 = (const float4*)block_out;
            float sc[gx::ActiveSpec::kHc];
#pragma unroll
            for (int c = 0; c < gx::ActiveSpec::kHc; ++c)
                sc[c] = 1.0f / (1.0f + __expf(-(inj_hcw[c] * 0.25f)));
            for (int i = tid; i < (kEmbd >> 2); i += 256) {
                const float4 bv = b4[i];
                const float r2x = bv.x * 2.0f, r2y = bv.y * 2.0f, r2z = bv.z * 2.0f, r2w = bv.w * 2.0f;
#pragma unroll
                for (int c = 0; c < gx::ActiveSpec::kHc; ++c) {
                    float4* rp = (float4*)(R_hcw + (size_t)c * kEmbd) + i;
                    float4 rv = *rp;
                    rv.x += r2x * sc[c]; rv.y += r2y * sc[c]; rv.z += r2z * sc[c]; rv.w += r2w * sc[c];
                    *rp = rv;
                }
            }
        }
    }
}

// Batched T=2..8 cold-expert split & doorbell ring (1 block x 256 threads).
// Filters (uniq_li, umask, uslot, ucount) in place so GPU kernels run ONLY VRAM-resident unique
// experts; zeroes S.lw[t*kTopK + j] for CPU-offloaded slots (after saving weights into ring->cold_w).
__global__ void k_cpu_moe_dispatch_b(CpuMoeDev D, int T, const float* __restrict__ mixed_t,
                                     float* __restrict__ lw_t, int* __restrict__ uniq_li,
                                     unsigned* __restrict__ umask, int* __restrict__ uslot,
                                     int* __restrict__ ucount, const int* __restrict__ ex_loc,
                                     unsigned int* __restrict__ ex_hits, int* __restrict__ ex_miss,
                                     int L, int mixed_prewritten = 0, int tok_off = 0) {
    GX_KACQ();
    // §50.4 Phase B.2: Stage cold-expert ring metadata in LDS (~3.4 KB) while tid==0 compacts
    // uniq_li/umask/uslot, then flush ONLY active ncold entries to PCIe in parallel across 256 threads!
    __shared__ int      sh_ncold;
    __shared__ int32_t  s_slot[kMaxCold];
    __shared__ uint32_t s_mask[kMaxCold];
    __shared__ float    s_w[kMaxCold][kMaxT];
    __shared__ int16_t  s_cbs[kMaxT][kTopK];
    __shared__ CpuMoeRing::TokLiT s_tli[kMaxT][kTopK];
    __shared__ uint8_t  s_tnl[kMaxT];
    const int tid = (int)threadIdx.x;
    const bool rec_tok = (L >= 0 && L < kMaxLayers);
    if (tid == 0) {
        if (rec_tok) {
            for (int t0 = 0; t0 < T; ++t0) s_tnl[t0] = 0u;
        }
        const int uc = *ucount;
        int nhot = 0;
        int ncold = 0;
        bool init_cbs = false;
        for (int u = 0; u < uc; ++u) {
            const int li = uniq_li[u];
            const unsigned mask = umask[u];
            if (rec_tok) {
                for (int t0 = 0; t0 < T; ++t0) {
                    if (((mask >> t0) & 1u) && s_tnl[t0] < (uint8_t)kTopK) {
                        const uint8_t idx = s_tnl[t0];
                        s_tli[t0][idx] = (CpuMoeRing::TokLiT)li;
                        s_tnl[t0] = (uint8_t)(idx + 1u);
                    }
                }
            }
            const int s = ex_loc ? ex_loc[li] : li;
            if (s >= 0) {
                if (nhot != u) {
                    uniq_li[nhot] = li;
                    umask[nhot] = mask;
                    for (int t = 0; t < T; ++t) uslot[nhot * T + t] = uslot[u * T + t];
                }
                ++nhot;
            } else {
                if (!init_cbs) {
                    init_cbs = true;
                    for (int t0 = 0; t0 < T; ++t0)
                        for (int c0 = 0; c0 < kTopK; ++c0) s_cbs[t0][c0] = (int16_t)-1;
                }
                s_slot[ncold] = ~s;
                s_mask[ncold] = mask;
                for (int t = 0; t < T; ++t) {
                    if ((mask >> t) & 1u) {
                        const int j = uslot[u * T + t];
                        s_w[ncold][t] = lw_t[t * kTopK + j];
                        lw_t[t * kTopK + j] = 0.0f;
                        s_cbs[t][j] = (int16_t)ncold;
                    } else {
                        s_w[ncold][t] = 0.0f;
                    }
                }
                ++ncold;
                const int cnt = __popc(mask);
                if (ex_hits) atomicAdd(&ex_hits[li], (unsigned)cnt);
                if (ex_miss) atomicAdd(ex_miss, cnt);
            }
        }
        *ucount = nhot;
        sh_ncold = ncold;
        if (ncold == 0) {
            *D.pending_ep = 0u;
        }
    }
    __syncthreads();
    CpuMoeRing* R = D.ring;
    // §50.5 Wave 2g: Parallel coalesced PCIe flush of tok_li/tok_nl (eliminates 40-80 serialized
    // 1-byte PCIe writes by tid==0 per layer -> -0.6..-0.85 ms/win on both Arm A & Arm B!).
    const int n_tl = T * kTopK;
    if (rec_tok) {
        if (tid < n_tl) {
            const int t0 = tid / kTopK;
            const int c0 = tid - t0 * kTopK;
            const int gt = tok_off + t0;
            if (gt >= 0 && gt < kMaxT && c0 < (int)s_tnl[t0]) R->tok_li[gt][L][c0] = s_tli[t0][c0];
        }
        if (tid < T) {
            const int gt = tok_off + tid;
            if (gt >= 0 && gt < kMaxT) R->tok_nl[gt][L] = s_tnl[tid];
        }
    }
    const int ncold = sh_ncold;
    if (ncold == 0) {
        if (rec_tok && tid < n_tl) __threadfence_system();
        return;
    }
    // Parallel coalesced PCIe metadata copy (replaces 1-thread scalar PCIe loop: 19.3 -> ~4 us!)
    if (tid < ncold) {
        R->cold_host_slot[tid] = s_slot[tid];
        R->cold_mask[tid] = s_mask[tid];
    }
    const int n_w = ncold * T;
    for (int i = tid; i < n_w; i += 256) {
        const int ci = i / T;
        const int t0 = i - ci * T;
        R->cold_w[ci][t0] = s_w[ci][t0];
    }
    const int n_cbs = T * kTopK;
    if (tid < n_cbs) {
        const int t0 = tid / kTopK;
        const int c0 = tid - t0 * kTopK;
        R->cold_by_slot[t0][c0] = s_cbs[t0][c0];
    }

    const uint32_t slot = (uint32_t)(L & 1);
    if (!mixed_prewritten) {
        const int nq = (T * kMoeIn) >> 2;
        const float4* src4 = (const float4*)mixed_t;
        float4* dst4 = (float4*)R->mixed_buf[slot][0];
        for (int i = tid; i < nq; i += 256) dst4[i] = src4[i];
    }
    // §50.4 Phase B.3: Critical wavefront-scope system fence BEFORE __syncthreads() so wid=1..7
    // writes to R->cold_w / R->cold_by_slot / R->mixed_buf drain to PCIe before tid==0 rings req_epoch!
    __threadfence_system();
    __syncthreads();

    if (tid == 0) {
        R->req_layer = (uint32_t)L;
        R->req_T = (uint32_t)T;
        R->req_ncold = (uint32_t)ncold;
        R->req_slot = slot;
        __threadfence_system();
        const uint32_t ep = (*D.epoch_ctr) + 1u;
        *D.epoch_ctr = ep;
        *D.pending_ep = ep;
        __hip_atomic_store(&R->req_epoch, ep, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
    }
}

// Batched T=2..8 wait on CPU completion & accumulate cold_out[0..T-1] into S.routed & S.block_out.
// 1-warp wait-only barrier feeding fused k_gemv_comb_ar_2d_s50 (ZERO VRAM traffic!).
__global__ void __launch_bounds__(32, 1)
k_cpu_moe_wait_only(CpuMoeDev D, int* __restrict__ errflag) {
    GX_KACQ();
    if (threadIdx.x != 0) return;
    const uint32_t ep = *D.pending_ep;
    if (ep == 0u) return;
    CpuMoeRing* R = D.ring;
    const long long t0 = wall_clock64();
    const long long lim = (long long)(D.timeout_us > 0 ? D.timeout_us : 500000) * 100ll;
    while (__hip_atomic_load(&R->ack_epoch, __ATOMIC_RELAXED,
                             __HIP_MEMORY_SCOPE_SYSTEM) < ep) {
        __builtin_amdgcn_s_sleep(1);
        if ((long long)(wall_clock64() - t0) > lim) {
            if (errflag) *errflag = 1;
            *D.pending_ep = 0u;
            return;
        }
    }
    (void)__hip_atomic_load(&R->ack_epoch, __ATOMIC_ACQUIRE,
                            __HIP_MEMORY_SCOPE_SYSTEM);
    __threadfence_system();
}

__global__ void k_cpu_moe_wait_add_b(CpuMoeDev D, int T, float* __restrict__ routed_t,
                                     float* __restrict__ block_out_t, int* __restrict__ errflag,
                                     float* __restrict__ R_hcw = nullptr,
                                     const float* __restrict__ inj_hcw = nullptr,
                                     int hcw_delta_only = 0) {
    GX_KACQ();
    __shared__ uint32_t sh_ep;
    __shared__ int sh_ok;
    const int tid = (int)threadIdx.x;
    if (tid == 0) {
        const uint32_t ep = *D.pending_ep;
        sh_ep = ep;
        sh_ok = 1;
        if (ep != 0u) {
            CpuMoeRing* R = D.ring;
            const long long t0 = wall_clock64();
            const long long lim = (long long)(D.timeout_us > 0 ? D.timeout_us : 500000) * 100ll;
            while (__hip_atomic_load(&R->ack_epoch, __ATOMIC_RELAXED,
                                     __HIP_MEMORY_SCOPE_SYSTEM) < ep) {
                __builtin_amdgcn_s_sleep(1);
                if ((long long)(wall_clock64() - t0) > lim) {
                    if (errflag) *errflag = 1;
                    sh_ok = 0;
                    break;
                }
            }
            if (sh_ok) {
                (void)__hip_atomic_load(&R->ack_epoch, __ATOMIC_ACQUIRE,
                                        __HIP_MEMORY_SCOPE_SYSTEM);
                __threadfence_system();
            }
        }
    }
    __syncthreads();
    if (!sh_ok) return;
    if (sh_ep == 0u && (hcw_delta_only != 0 || R_hcw == nullptr || inj_hcw == nullptr)) return;
    const int nq = (T * kMoeIn) >> 2;
    if (sh_ep != 0u) {
        const float4* c4 = (const float4*)D.ring->cold_out[0];
        float4* r4 = (float4*)routed_t;
        float4* b4 = (float4*)block_out_t;
        if constexpr (kMoeIn == kEmbd) {
            if (hcw_delta_only != 0 && R_hcw != nullptr && inj_hcw != nullptr) {
                static constexpr int kHc = gx::ActiveSpec::kHc;
                static constexpr int kD  = gx::ActiveSpec::kD;
                const int r4n = kEmbd >> 2;
                for (int t = 0; t < T; ++t) {
                    float sc[kHc];
#pragma unroll
                    for (int c = 0; c < kHc; ++c)
                        sc[c] = 1.0f / (1.0f + __expf(-(inj_hcw[(size_t)t * kHc + c] * (1.0f / (float)kHc))));
                    const float4* ct = c4 + (size_t)t * r4n;
                    float4* rt = r4 + (size_t)t * r4n;
                    float4* bt = b4 + (size_t)t * r4n;
                    for (int i = tid; i < r4n; i += 256) {
                        const float4 cv = ct[i];
                        float4 rv = rt[i];
                        rv.x += cv.x; rv.y += cv.y; rv.z += cv.z; rv.w += cv.w;
                        rt[i] = rv;
                        float4 bv = bt[i];
                        bv.x += cv.x; bv.y += cv.y; bv.z += cv.z; bv.w += cv.w;
                        bt[i] = bv;
                        const float r2x = cv.x * 2.0f, r2y = cv.y * 2.0f, r2z = cv.z * 2.0f, r2w = cv.w * 2.0f;
#pragma unroll
                        for (int c = 0; c < kHc; ++c) {
                            float4* rp = (float4*)(R_hcw + (size_t)t * kD + (size_t)c * kEmbd) + i;
                            float4 hv = *rp;
                            hv.x += r2x * sc[c]; hv.y += r2y * sc[c]; hv.z += r2z * sc[c]; hv.w += r2w * sc[c];
                            *rp = hv;
                        }
                    }
                }
                return;
            }
        }
        for (int i = tid; i < nq; i += 256) {
            const float4 cv = c4[i];
            float4 rv = r4[i];
            rv.x += cv.x; rv.y += cv.y; rv.z += cv.z; rv.w += cv.w;
            r4[i] = rv;
            float4 bv = b4[i];
            bv.x += cv.x; bv.y += cv.y; bv.z += cv.z; bv.w += cv.w;
            b4[i] = bv;
        }
    }
    if constexpr (kMoeIn == kEmbd) {
        if (hcw_delta_only == 0 && R_hcw != nullptr && inj_hcw != nullptr) {
            static constexpr int kHc = gx::ActiveSpec::kHc;
            static constexpr int kD  = gx::ActiveSpec::kD;
            const int r4n = kEmbd >> 2;
            for (int t = 0; t < T; ++t) {
                const float4* b4 = (const float4*)(block_out_t + (size_t)t * kEmbd);
                float sc[kHc];
#pragma unroll
                for (int c = 0; c < kHc; ++c)
                    sc[c] = 1.0f / (1.0f + __expf(-(inj_hcw[(size_t)t * kHc + c] * (1.0f / (float)kHc))));
                for (int i = tid; i < r4n; i += 256) {
                    const float4 bv = b4[i];
                    const float r2x = bv.x * 2.0f, r2y = bv.y * 2.0f, r2z = bv.z * 2.0f, r2w = bv.w * 2.0f;
#pragma unroll
                    for (int c = 0; c < kHc; ++c) {
                        float4* rp = (float4*)(R_hcw + (size_t)t * kD + (size_t)c * kEmbd) + i;
                        float4 rv = *rp;
                        rv.x += r2x * sc[c]; rv.y += r2y * sc[c]; rv.z += r2z * sc[c]; rv.w += r2w * sc[c];
                        *rp = rv;
                    }
                }
            }
        }
    }
}

#endif  // __HIPCC__

// ============================================================================================
// HOST-SIDE QUANTIZED ROW DOT KERNELS (Zen 4 AVX-512F/BW/VL/FMA/F16C + scalar fallback)
// ============================================================================================
#if !defined(__HIP_DEVICE_COMPILE__)

// Wave D2: 7800X3D T=1-only non-temporal weight prefetch + T=1 worker count cap (0-ULP exact).
//   GX_CPU_MOE_NTA=1 (default OFF per §47.3 audit; 1 = opt-in): _MM_HINT_NTA 2-6 blocks ahead in T=1 dots so cold
//     weight streams stop thrashing 96 MiB 3D V-Cache (NgramDrafter + mixed[]/hbuf[]).
//   GX_CPU_MOE_T1_THREADS=0 (default 0 = all physical cores; e.g. 4 or 6 caps T==1 claims to
//     tid < lim while T>=2 verify keeps all 8 physical cores).
static inline bool cpu_moe_nta_enabled() {
    static const bool on = []() {
        const char* e = std::getenv("GX_CPU_MOE_NTA");
        return (e != nullptr && e[0] == '1');
    }();
    return on;
}
static inline int cpu_moe_t1_threads() {
    static const int lim = []() {
        const char* e = std::getenv("GX_CPU_MOE_T1_THREADS");
        return e ? std::atoi(e) : 0;
    }();
    return lim;
}

static inline bool cpu_moe_no_avx512() {
    const char* e = std::getenv("GX_CPU_MOE_NO_AVX512");
    return (e != nullptr && e[0] != '\0' && e[0] != '0');
}

static inline bool cpu_moe_hw_avx512() {
#if defined(__x86_64__)
    return __builtin_cpu_supports("avx512f") &&
           __builtin_cpu_supports("avx512bw") &&
           __builtin_cpu_supports("avx512vl") &&
           __builtin_cpu_supports("fma") &&
           __builtin_cpu_supports("f16c");
#else
    return false;
#endif
}

static inline bool cpu_moe_avx512_supported() {
    if (cpu_moe_no_avx512()) return false;
    return cpu_moe_hw_avx512();
}

static inline float cpu_h2f(uint16_t h) { return gx::f16_to_f32(h); }

// Portable scalar reference row dot for `nact` active vectors `ax[0..nact-1]` (K % 32 == 0).
static inline void dot_row_scalar(const uint8_t* __restrict__ row, int K, uint32_t type,
                                  const float* const* ax, int nact, float* out) {
    for (int a = 0; a < nact; ++a) out[a] = 0.0f;
    const int nsb = K >> 5;
    if (type == gx::kT_IQ4_NL) {
        for (int sb = 0; sb < nsb; ++sb) {
            const uint8_t* blk = row + (size_t)sb * 18;
            const float d = cpu_h2f(gx::u16_load(blk));
            const uint8_t* qs = blk + 2;
            const int xoff = sb << 5;
            for (int j = 0; j < 16; ++j) {
                const float w0 = d * (float)gxiq::kvalues_iq4nl[qs[j] & 0xf];
                const float w1 = d * (float)gxiq::kvalues_iq4nl[qs[j] >> 4];
                for (int a = 0; a < nact; ++a)
                    out[a] += w0 * ax[a][xoff + j] + w1 * ax[a][xoff + j + 16];
            }
        }
    } else if (type == gx::kT_IQ4_XS) {
        const int nb = K >> 8;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* blk = row + (size_t)b * 136;
            const float d = cpu_h2f(gx::u16_load(blk));
            const uint32_t sh = gx::u16_load(blk + 2);
            const uint8_t* sl = blk + 4;
            for (int ib = 0; ib < 8; ++ib) {
                const int ls = (int)((sl[ib >> 1] >> (4 * (ib & 1))) & 0xf) |
                               (int)(((sh >> (2 * ib)) & 3u) << 4);
                const float dl = d * (float)(ls - 32);
                const uint8_t* qs = blk + 8 + 16 * ib;
                const int xoff = (b << 8) + (ib << 5);
                for (int j = 0; j < 16; ++j) {
                    const float w0 = dl * (float)gxiq::kvalues_iq4nl[qs[j] & 0xf];
                    const float w1 = dl * (float)gxiq::kvalues_iq4nl[qs[j] >> 4];
                    for (int a = 0; a < nact; ++a)
                        out[a] += w0 * ax[a][xoff + j] + w1 * ax[a][xoff + j + 16];
                }
            }
        }
    } else if (type == gx::kT_IQ2_S) {
        const int nb = K >> 8;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* blk = row + (size_t)b * 82;
            const float d = cpu_h2f(gx::u16_load(blk));
            const uint8_t* qs = blk + 2;
            const uint8_t* qh = blk + 66;
            const uint8_t* sc = blk + 74;
            for (int ib = 0; ib < 8; ++ib) {
                const float db0 = d * (0.5f + (float)(sc[ib] & 0xf)) * 0.25f;
                const float db1 = d * (0.5f + (float)(sc[ib] >> 4)) * 0.25f;
                const int xoff = (b << 8) + (ib << 5);
                for (int l = 0; l < 4; ++l) {
                    const float dl = (l < 2) ? db0 : db1;
                    const uint32_t gi =
                        (uint32_t)qs[4 * ib + l] | (((uint32_t)qh[ib] << (8 - 2 * l)) & 0x300u);
                    const uint64_t g = gxiq::iq2s_grid[gi & 1023u];
                    const uint8_t sg = qs[32 + 4 * ib + l];
                    for (int j = 0; j < 8; ++j) {
                        const float w = (float)(int)((g >> (8 * j)) & 0xFFull);
                        const float dls = (sg & (1u << j)) ? -dl : dl;
                        for (int a = 0; a < nact; ++a)
                            out[a] += dls * w * ax[a][xoff + 8 * l + j];
                    }
                }
            }
        }
    } else if (type == gx::kT_IQ3_S) {
        const int nb = K >> 8;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* blk = row + (size_t)b * 110;
            const float d = cpu_h2f(gx::u16_load(blk));
            const uint8_t* qh = blk + 66;
            const uint8_t* signs = blk + 74;
            const uint8_t* sc = blk + 106;
            for (int ib = 0; ib < 8; ++ib) {
                const int pair = ib >> 1, half = ib & 1;
                const int scb = sc[pair];
                const float db = d * (1.0f + 2.0f * (float)(half == 0 ? (scb & 0xf) : (scb >> 4)));
                const uint32_t qhb = qh[2 * pair + half];
                const uint8_t* qs = blk + 2 + 16 * pair + 8 * half;
                const uint8_t* sgp = signs + 8 * pair + 4 * half;
                const int xoff = (b << 8) + (ib << 5);
                for (int l = 0; l < 4; ++l) {
                    const uint32_t i1 = (uint32_t)qs[2 * l + 0] | ((qhb << (8 - 2 * l)) & 256u);
                    const uint32_t i2 = (uint32_t)qs[2 * l + 1] | ((qhb << (7 - 2 * l)) & 256u);
                    const uint32_t g1 = gxiq::iq3s_grid[i1 & 511u];
                    const uint32_t g2 = gxiq::iq3s_grid[i2 & 511u];
                    const uint8_t sg = sgp[l];
                    for (int j = 0; j < 4; ++j) {
                        const float w1 = (float)(int)((g1 >> (8 * j)) & 0xFFu);
                        const float w2 = (float)(int)((g2 >> (8 * j)) & 0xFFu);
                        const float s1 = (sg & (1u << j)) ? -db : db;
                        const float s2 = (sg & (1u << (j + 4))) ? -db : db;
                        for (int a = 0; a < nact; ++a)
                            out[a] += s1 * w1 * ax[a][xoff + 8 * l + j] +
                                      s2 * w2 * ax[a][xoff + 8 * l + j + 4];
                    }
                }
            }
        }
    } else if (type == gx::kT_IQ3_XXS) {
        const int nb = K >> 8;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* blk = row + (size_t)b * 98;
            const float d = cpu_h2f(gx::u16_load(blk));
            const uint8_t* qs = blk + 2;
            for (int ib = 0; ib < 8; ++ib) {
                const uint32_t aux32 = gx::u32_load(blk + 66 + 4 * ib);
                const float db = d * (0.5f + (float)(aux32 >> 28)) * 0.5f;
                const int xoff = (b << 8) + (ib << 5);
                for (int l = 0; l < 4; ++l) {
                    const uint8_t sg = gxiq::ksigns_iq2xs[(aux32 >> (7 * l)) & 127u];
                    const uint32_t g1 = gxiq::iq3xxs_grid[qs[8 * ib + 2 * l + 0]];
                    const uint32_t g2 = gxiq::iq3xxs_grid[qs[8 * ib + 2 * l + 1]];
                    for (int j = 0; j < 4; ++j) {
                        const float w1 = (float)(int)((g1 >> (8 * j)) & 0xFFu);
                        const float w2 = (float)(int)((g2 >> (8 * j)) & 0xFFu);
                        const float s1 = (sg & (1u << j)) ? -db : db;
                        const float s2 = (sg & (1u << (j + 4))) ? -db : db;
                        for (int a = 0; a < nact; ++a)
                            out[a] += s1 * w1 * ax[a][xoff + 8 * l + j] +
                                      s2 * w2 * ax[a][xoff + 8 * l + j + 4];
                    }
                }
            }
        }
    } else if (type == gx::kT_Q4_K) {
        const int nb = K >> 8;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* blk = row + (size_t)b * 144;
            const float d = cpu_h2f(gx::u16_load(blk));
            const float dmin = cpu_h2f(gx::u16_load(blk + 2));
            for (int ib = 0; ib < 8; ++ib) {
                const int j64 = ib >> 1, sub = ib & 1;
                uint8_t sc, m;
                gx::get_scale_min_k4(ib, blk + 4, &sc, &m);
                const float d1 = d * (float)sc, m1 = dmin * (float)m;
                const uint8_t* q = blk + 16 + j64 * 32;
                const int xoff = (b << 8) + (ib << 5);
                for (int j = 0; j < 32; ++j) {
                    const int qq = sub ? (int)(q[j] >> 4) : (int)(q[j] & 0x0F);
                    const float w = d1 * (float)qq - m1;
                    for (int a = 0; a < nact; ++a) out[a] += w * ax[a][xoff + j];
                }
            }
        }
    } else if (type == gx::kT_Q5_K) {
        const int nb = K >> 8;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* blk = row + (size_t)b * 176;
            const float d = cpu_h2f(gx::u16_load(blk));
            const float dmin = cpu_h2f(gx::u16_load(blk + 2));
            const uint8_t* qh = blk + 16;
            for (int ib = 0; ib < 8; ++ib) {
                const int j64 = ib >> 1, sub = ib & 1;
                uint8_t sc, m;
                gx::get_scale_min_k4(ib, blk + 4, &sc, &m);
                const float d1 = d * (float)sc, m1 = dmin * (float)m;
                const uint8_t* ql = blk + 48 + j64 * 32;
                const uint8_t u = (uint8_t)(1u << ib);
                const int xoff = (b << 8) + (ib << 5);
                for (int j = 0; j < 32; ++j) {
                    const int hi = (qh[j] & u) ? 16 : 0;
                    const int qq = (sub ? (int)(ql[j] >> 4) : (int)(ql[j] & 0x0F)) + hi;
                    const float w = d1 * (float)qq - m1;
                    for (int a = 0; a < nact; ++a) out[a] += w * ax[a][xoff + j];
                }
            }
        }
    } else if (type == gx::kT_Q6_K) {
        const int nb = K >> 8;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* blk = row + (size_t)b * 210;
            const float d = cpu_h2f(gx::u16_load(blk + 208));
            for (int ib = 0; ib < 8; ++ib) {
                const int n = ib >> 2, qtr = ib & 3;
                const uint8_t* ql = blk + n * 64 + ((qtr & 1) ? 32 : 0);
                const uint8_t* qh = blk + 128 + n * 32;
                const int8_t* sc = (const int8_t*)(blk + 192 + n * 8 + 2 * qtr);
                const float d0 = d * (float)sc[0], d1 = d * (float)sc[1];
                const int qshift = 2 * qtr;
                const int xoff = (b << 8) + (ib << 5);
                for (int j = 0; j < 32; ++j) {
                    const int q4 = (qtr < 2) ? (int)(ql[j] & 0x0F) : (int)(ql[j] >> 4);
                    const int hi = (int)((qh[j] >> qshift) & 3);
                    const int qv = (q4 | (hi << 4)) - 32;
                    const float w = ((j < 16) ? d0 : d1) * (float)qv;
                    for (int a = 0; a < nact; ++a) out[a] += w * ax[a][xoff + j];
                }
            }
        }
    } else if (type == gx::kT_Q4_0) {
        for (int sb = 0; sb < nsb; ++sb) {
            const uint8_t* blk = row + (size_t)sb * 18;
            const float d = cpu_h2f(gx::u16_load(blk));
            const uint8_t* qs = blk + 2;
            const int xoff = sb << 5;
            for (int j = 0; j < 16; ++j) {
                const float w0 = d * (float)((int)(qs[j] & 0xf) - 8);
                const float w1 = d * (float)((int)(qs[j] >> 4) - 8);
                for (int a = 0; a < nact; ++a)
                    out[a] += w0 * ax[a][xoff + j] + w1 * ax[a][xoff + j + 16];
            }
        }
    } else if (type == gx::kT_Q5_0) {
        for (int sb = 0; sb < nsb; ++sb) {
            const uint8_t* blk = row + (size_t)sb * 22;
            const float d = cpu_h2f(gx::u16_load(blk));
            const uint32_t qh = gx::u32_load(blk + 2);
            const uint8_t* qs = blk + 6;
            const int xoff = sb << 5;
            for (int j = 0; j < 16; ++j) {
                const int xh0 = (int)(((qh >> j) << 4) & 0x10u);
                const int xh1 = (int)((qh >> (j + 12)) & 0x10u);
                const float w0 = d * ((float)((int)(qs[j] & 0x0f) | xh0) - 16.0f);
                const float w1 = d * ((float)((int)(qs[j] >> 4) | xh1) - 16.0f);
                for (int a = 0; a < nact; ++a)
                    out[a] += w0 * ax[a][xoff + j] + w1 * ax[a][xoff + j + 16];
            }
        }
    } else if (type == gx::kT_Q5_1) {
        for (int sb = 0; sb < nsb; ++sb) {
            const uint8_t* blk = row + (size_t)sb * 24;
            const float d = cpu_h2f(gx::u16_load(blk));
            const float m = cpu_h2f(gx::u16_load(blk + 2));
            const uint32_t qh = gx::u32_load(blk + 4);
            const uint8_t* qs = blk + 8;
            const int xoff = sb << 5;
            for (int j = 0; j < 16; ++j) {
                const int xh0 = (int)(((qh >> j) << 4) & 0x10u);
                const int xh1 = (int)((qh >> (j + 12)) & 0x10u);
                const float w0 = d * (float)((int)(qs[j] & 0x0f) | xh0) + m;
                const float w1 = d * (float)((int)(qs[j] >> 4) | xh1) + m;
                for (int a = 0; a < nact; ++a)
                    out[a] += w0 * ax[a][xoff + j] + w1 * ax[a][xoff + j + 16];
            }
        }
    } else if (type == gx::kT_Q8_0) {
        for (int sb = 0; sb < nsb; ++sb) {
            const uint8_t* blk = row + (size_t)sb * 34;
            const float d = cpu_h2f(gx::u16_load(blk));
            const int8_t* qs = (const int8_t*)(blk + 2);
            const int xoff = sb << 5;
            for (int j = 0; j < 32; ++j) {
                const float w = d * (float)qs[j];
                for (int a = 0; a < nact; ++a) out[a] += w * ax[a][xoff + j];
            }
        }
    } else if (type == gx::kT_Q2_0) {
        const int nb = K >> 6;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* blk = row + (size_t)b * 18;
            const float d = cpu_h2f(gx::u16_load(blk));
            const uint8_t* qs = blk + 2;
            const int xoff = b << 6;
            for (int j = 0; j < 64; ++j) {
                const float w = d * (float)((int)((qs[j >> 2] >> (2 * (j & 3))) & 3u) - 1);
                for (int a = 0; a < nact; ++a) out[a] += w * ax[a][xoff + j];
            }
        }
    } else if (type == gx::kT_MXFP4) {
        for (int a = 0; a < nact; ++a) out[a] = gx::mxfp4::dot_row_mxfp4_scalar(row, ax[a], K);
    } else if (type == gx::kT_Q2_K) {
        const int nb = K >> 8;
        float acc[kMaxT][16];
        for (int a = 0; a < nact; ++a) for (int l = 0; l < 16; ++l) acc[a][l] = 0.0f;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* blk = row + (size_t)b * 84;
            const float d    = cpu_h2f(gx::u16_load(blk + 80));
            const float dmin = cpu_h2f(gx::u16_load(blk + 82));
            const uint8_t* scales = blk;
            const uint8_t* qs     = blk + 16;
            for (int n = 0; n < 2; ++n) {
                const uint8_t* q = qs + n * 32;
                for (int jj = 0; jj < 4; ++jj) {
                    const int ib = 4 * n + jj;
                    const int sh = 2 * jj;
                    const int xoff = (b << 8) + (ib << 5);
                    const uint8_t sc0 = scales[2 * ib];
                    const uint8_t sc1 = scales[2 * ib + 1];
                    const float dl0 = d * (float)(sc0 & 0x0Fu);
                    const float ml0 = dmin * (float)(sc0 >> 4);
                    const float dl1 = d * (float)(sc1 & 0x0Fu);
                    const float ml1 = dmin * (float)(sc1 >> 4);
                    for (int a = 0; a < nact; ++a) {
                        const float* xp = ax[a] + xoff;
                        for (int l = 0; l < 16; ++l) {
                            const float w0 = std::fma(dl0, (float)((q[l] >> sh) & 3u), -ml0);
                            acc[a][l] = std::fma(w0, xp[l], acc[a][l]);
                        }
                        for (int l = 0; l < 16; ++l) {
                            const float w1 = std::fma(dl1, (float)((q[l + 16] >> sh) & 3u), -ml1);
                            acc[a][l] = std::fma(w1, xp[l + 16], acc[a][l]);
                        }
                    }
                }
            }
        }
        for (int a = 0; a < nact; ++a) {
            float s8[8], s4[4];
            for (int i = 0; i < 8; ++i) s8[i] = acc[a][i] + acc[a][i + 8];
            for (int i = 0; i < 4; ++i) s4[i] = s8[i] + s8[i + 4];
            out[a] = (s4[0] + s4[2]) + (s4[1] + s4[3]);
        }
    } else if (type == gx::kT_IQ2_XXS) {
        const int nb = K >> 8;
        float acc[kMaxT][16];
        for (int a = 0; a < nact; ++a) for (int l = 0; l < 16; ++l) acc[a][l] = 0.0f;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* blk = row + (size_t)b * 66;
            const float d = cpu_h2f(gx::u16_load(blk));
            for (int ib = 0; ib < 8; ++ib) {
                const uint32_t aux0 = gx::u32_load(blk + 2 + 8 * ib);
                const uint32_t aux1 = gx::u32_load(blk + 6 + 8 * ib);
                const float db = d * (0.5f + (float)(aux1 >> 28)) * 0.25f;
                const uint64_t g[4] = {
                    gxiq::iq2xxs_grid[aux0 & 0xFFu],
                    gxiq::iq2xxs_grid[(aux0 >> 8) & 0xFFu],
                    gxiq::iq2xxs_grid[(aux0 >> 16) & 0xFFu],
                    gxiq::iq2xxs_grid[aux0 >> 24]
                };
                const uint8_t sg[4] = {
                    gxiq::ksigns_iq2xs[aux1 & 127u],
                    gxiq::ksigns_iq2xs[(aux1 >> 7) & 127u],
                    gxiq::ksigns_iq2xs[(aux1 >> 14) & 127u],
                    gxiq::ksigns_iq2xs[(aux1 >> 21) & 127u]
                };
                const int xoff = (b << 8) + (ib << 5);
                for (int a = 0; a < nact; ++a) {
                    const float* xp = ax[a] + xoff;
                    for (int l = 0; l < 2; ++l) {
                        for (int j = 0; j < 8; ++j) {
                            float w = (float)(int)((g[l] >> (8 * j)) & 0xFFull);
                            if (sg[l] & (1u << j)) w = -w;
                            acc[a][8 * l + j] = std::fma(db * w, xp[8 * l + j], acc[a][8 * l + j]);
                        }
                    }
                    for (int l = 0; l < 2; ++l) {
                        for (int j = 0; j < 8; ++j) {
                            float w = (float)(int)((g[l + 2] >> (8 * j)) & 0xFFull);
                            if (sg[l + 2] & (1u << j)) w = -w;
                            acc[a][8 * l + j] = std::fma(db * w, xp[16 + 8 * l + j], acc[a][8 * l + j]);
                        }
                    }
                }
            }
        }
        for (int a = 0; a < nact; ++a) {
            float s8[8], s4[4];
            for (int i = 0; i < 8; ++i) s8[i] = acc[a][i] + acc[a][i + 8];
            for (int i = 0; i < 4; ++i) s4[i] = s8[i] + s8[i + 4];
            out[a] = (s4[0] + s4[2]) + (s4[1] + s4[3]);
        }
    } else if (type == gx::kT_IQ2_XS) {
        const int nb = K >> 8;
        float acc[kMaxT][16];
        for (int a = 0; a < nact; ++a) for (int l = 0; l < 16; ++l) acc[a][l] = 0.0f;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* blk = row + (size_t)b * 74;
            const float d = cpu_h2f(gx::u16_load(blk));
            const uint8_t* sc = blk + 66;
            for (int ib = 0; ib < 8; ++ib) {
                const float db0 = d * (0.5f + (float)(sc[ib] & 0x0Fu)) * 0.25f;
                const float db1 = d * (0.5f + (float)(sc[ib] >> 4)) * 0.25f;
                uint64_t g[4]; uint8_t sg[4];
                for (int l = 0; l < 4; ++l) {
                    const uint16_t q16 = gx::u16_load(blk + 2 + 2 * (4 * ib + l));
                    g[l] = gxiq::iq2xs_grid[q16 & 511u];
                    sg[l] = gxiq::ksigns_iq2xs[q16 >> 9];
                }
                const int xoff = (b << 8) + (ib << 5);
                for (int a = 0; a < nact; ++a) {
                    const float* xp = ax[a] + xoff;
                    for (int l = 0; l < 2; ++l) {
                        for (int j = 0; j < 8; ++j) {
                            float w = (float)(int)((g[l] >> (8 * j)) & 0xFFull);
                            if (sg[l] & (1u << j)) w = -w;
                            acc[a][8 * l + j] = std::fma(db0 * w, xp[8 * l + j], acc[a][8 * l + j]);
                        }
                    }
                    for (int l = 0; l < 2; ++l) {
                        for (int j = 0; j < 8; ++j) {
                            float w = (float)(int)((g[l + 2] >> (8 * j)) & 0xFFull);
                            if (sg[l + 2] & (1u << j)) w = -w;
                            acc[a][8 * l + j] = std::fma(db1 * w, xp[16 + 8 * l + j], acc[a][8 * l + j]);
                        }
                    }
                }
            }
        }
        for (int a = 0; a < nact; ++a) {
            float s8[8], s4[4];
            for (int i = 0; i < 8; ++i) s8[i] = acc[a][i] + acc[a][i + 8];
            for (int i = 0; i < 4; ++i) s4[i] = s8[i] + s8[i + 4];
            out[a] = (s4[0] + s4[2]) + (s4[1] + s4[3]);
        }
    } else if (type == gx::kT_IQ1_S) {
        const int nb = K >> 8;
        float acc[kMaxT][16];
        for (int a = 0; a < nact; ++a) for (int l = 0; l < 16; ++l) acc[a][l] = 0.0f;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* blk = row + (size_t)b * 50;
            const float d = cpu_h2f(gx::u16_load(blk));
            const uint8_t* qs = blk + 2;
            const uint8_t* qh = blk + 34;
            for (int ib = 0; ib < 8; ++ib) {
                const uint16_t qhi = gx::u16_load(qh + 2 * ib);
                const float dl = d * (float)(2u * ((qhi >> 12) & 7u) + 1u);
                const float delta = (qhi & 0x8000u) ? -0.125f : 0.125f;
                uint16_t g[4];
                for (int l = 0; l < 4; ++l) {
                    const uint32_t gi = (uint32_t)qs[4 * ib + l] | (((uint32_t)(qhi >> (3 * l)) & 7u) << 8);
                    g[l] = gxiq::iq1s_grid16[gi & 2047u];
                }
                const int xoff = (b << 8) + (ib << 5);
                for (int a = 0; a < nact; ++a) {
                    const float* xp = ax[a] + xoff;
                    for (int l = 0; l < 2; ++l) {
                        for (int j = 0; j < 8; ++j) {
                            const float w = dl * ((float)((int)((g[l] >> (2 * j)) & 3u) - 1) + delta);
                            acc[a][8 * l + j] = std::fma(w, xp[8 * l + j], acc[a][8 * l + j]);
                        }
                    }
                    for (int l = 0; l < 2; ++l) {
                        for (int j = 0; j < 8; ++j) {
                            const float w = dl * ((float)((int)((g[l + 2] >> (2 * j)) & 3u) - 1) + delta);
                            acc[a][8 * l + j] = std::fma(w, xp[16 + 8 * l + j], acc[a][8 * l + j]);
                        }
                    }
                }
            }
        }
        for (int a = 0; a < nact; ++a) {
            float s8[8], s4[4];
            for (int i = 0; i < 8; ++i) s8[i] = acc[a][i] + acc[a][i + 8];
            for (int i = 0; i < 4; ++i) s4[i] = s8[i] + s8[i + 4];
            out[a] = (s4[0] + s4[2]) + (s4[1] + s4[3]);
        }
    } else {
        for (int a = 0; a < nact; ++a) out[a] = NAN;
    }
}

#if defined(__x86_64__)
// Wave 1B (§46.2): Thread-safe magic-static 8 KB L1D float grid table for IQ3_S (512 x 4 floats).
// Eliminates 4x GPR->XMM crossings + cvtepu8 + cvtepi32 per 16 weights with ZERO vpgatherdd
// (reference/GUARDRAILS.md §2.1). Verified cos=1.000000000, 333.7 us 1-thread on ROCm 10.2 clang++.
struct alignas(64) Iq3sF32Table {
    float v[512][4];
    Iq3sF32Table() {
        for (int i = 0; i < 512; ++i) {
            const uint32_t g = gxiq::iq3s_grid[i];
            for (int j = 0; j < 4; ++j) v[i][j] = (float)(int)((g >> (8 * j)) & 0xFFu);
        }
    }
};

static inline const float (*iq3s_f32_lut())[4] {
    static const Iq3sF32Table tbl;
    return tbl.v;
}

__attribute__((always_inline, target("avx512f,avx512bw,avx512vl,fma,f16c")))
static inline __m512 concat_ps256_avx512(__m256 lo, __m256 hi) {
    // Pure AVX-512F (avoids _mm512_insertf32x8 which requires avx512dq)
    return _mm512_castpd_ps(_mm512_insertf64x4(_mm512_castps_pd(_mm512_castps256_ps512(lo)),
                                               _mm256_castps_pd(hi), 1));
}

__attribute__((always_inline, target("avx512f,avx512bw,avx512vl,fma,f16c")))
static inline __m512 load_iq3s_f32_16_avx512(const float (*tbl)[4],
                                             uint32_t i0, uint32_t i1, uint32_t i2, uint32_t i3) {
    __m256 lo = _mm256_castps128_ps256(_mm_load_ps(tbl[i0]));
    lo = _mm256_insertf128_ps(lo, _mm_load_ps(tbl[i1]), 1);
    __m256 hi = _mm256_castps128_ps256(_mm_load_ps(tbl[i2]));
    hi = _mm256_insertf128_ps(hi, _mm_load_ps(tbl[i3]), 1);
    return concat_ps256_avx512(lo, hi);
}

__attribute__((always_inline, target("avx512f,avx512bw,avx512vl,fma,f16c")))
static inline __m512 unpack16_q20_avx512(uint32_t q32, __m512i vsh, __m512i vm3, __m512i vm1) {
    const __m512i v = _mm512_srlv_epi32(_mm512_set1_epi32((int)q32), vsh);
    return _mm512_cvtepi32_ps(_mm512_sub_epi32(_mm512_and_si512(v, vm3), vm1));
}

__attribute__((always_inline, target("avx512f,avx512bw,avx512vl,fma,f16c")))
static inline void fold_pair_avx512(__m512 vsc, __m512 w0, __m512 w1, int xoff, int odd,
                                    const float* const* ax, int nact,
                                    __m512* acc0, __m512* acc1) {
    if (odd) {
        for (int a = 0; a < nact; ++a) {
            const float* xp = ax[a] + xoff;
            const __m512 sub = _mm512_fmadd_ps(w1, _mm512_loadu_ps(xp + 16),
                                               _mm512_mul_ps(w0, _mm512_loadu_ps(xp)));
            acc1[a] = _mm512_fmadd_ps(vsc, sub, acc1[a]);
        }
    } else {
        for (int a = 0; a < nact; ++a) {
            const float* xp = ax[a] + xoff;
            const __m512 sub = _mm512_fmadd_ps(w1, _mm512_loadu_ps(xp + 16),
                                               _mm512_mul_ps(w0, _mm512_loadu_ps(xp)));
            acc0[a] = _mm512_fmadd_ps(vsc, sub, acc0[a]);
        }
    }
}

// Dedicated single-token (nact == 1) Zen 4 AVX-512 row dot: zero branch, dual accumulators,
// hoisted sub-block scales, 8 KB L1D IQ3_S float table + 1-cycle vpxord sign flip.
template <bool NTA>
__attribute__((noinline, target("avx512f,avx512bw,avx512vl,fma,f16c")))
static float dot_row_avx512_t1(const uint8_t* __restrict__ row, int K, uint32_t type,
                               const float* __restrict__ x) {
    __m512 acc0 = _mm512_setzero_ps();
    __m512 acc1 = _mm512_setzero_ps();

    if (type == gx::kT_IQ4_NL) {
        const __m128i lut = _mm_loadu_si128((const __m128i*)gxiq::kvalues_iq4nl);
        const __m128i m0f = _mm_set1_epi8(0x0F);
        const int nsb = K >> 5;
        for (int sb = 0; sb < nsb; ++sb) {
            const uint8_t* blk = row + (size_t)sb * 18;
            if constexpr (NTA) {
                if (sb + 6 < nsb) _mm_prefetch((const char*)(blk + 6 * 18), _MM_HINT_NTA);
            }
            const __m512 vd = _mm512_set1_ps(_cvtsh_ss(gx::u16_load(blk)));
            const __m128i qb = _mm_loadu_si128((const __m128i*)(blk + 2));
            const __m512 w0 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_shuffle_epi8(lut, _mm_and_si128(qb, m0f))));
            const __m512 w1 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(qb, 4), m0f))));
            const float* xp = x + (sb << 5);
            const __m512 sub = _mm512_fmadd_ps(w1, _mm512_loadu_ps(xp + 16),
                                               _mm512_mul_ps(w0, _mm512_loadu_ps(xp)));
            if (sb & 1) acc1 = _mm512_fmadd_ps(vd, sub, acc1);
            else        acc0 = _mm512_fmadd_ps(vd, sub, acc0);
        }
    } else if (type == gx::kT_IQ4_XS) {
        const __m128i lut = _mm_loadu_si128((const __m128i*)gxiq::kvalues_iq4nl);
        const __m128i m0f = _mm_set1_epi8(0x0F);
        const int nb = K >> 8;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* blk = row + (size_t)b * 136;
            if constexpr (NTA) {
                if (b + 2 < nb) {
                    const char* pf = (const char*)(blk + 2 * 136);
                    _mm_prefetch(pf, _MM_HINT_NTA);
                    _mm_prefetch(pf + 64, _MM_HINT_NTA);
                    _mm_prefetch(pf + 128, _MM_HINT_NTA);
                }
            }
            const float d = _cvtsh_ss(gx::u16_load(blk));
            const uint32_t sh = gx::u16_load(blk + 2);
            const uint8_t* sl = blk + 4;
            const float* xb = x + (b << 8);
            for (int ib = 0; ib < 8; ++ib) {
                const int ls = (int)((sl[ib >> 1] >> (4 * (ib & 1))) & 0xf) |
                               (int)(((sh >> (2 * ib)) & 3u) << 4);
                const __m512 vdl = _mm512_set1_ps(d * (float)(ls - 32));
                const __m128i qb = _mm_loadu_si128((const __m128i*)(blk + 8 + 16 * ib));
                const __m512 w0 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_shuffle_epi8(lut, _mm_and_si128(qb, m0f))));
                const __m512 w1 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(qb, 4), m0f))));
                const float* xp = xb + (ib << 5);
                const __m512 sub = _mm512_fmadd_ps(w1, _mm512_loadu_ps(xp + 16),
                                                   _mm512_mul_ps(w0, _mm512_loadu_ps(xp)));
                if (ib & 1) acc1 = _mm512_fmadd_ps(vdl, sub, acc1);
                else        acc0 = _mm512_fmadd_ps(vdl, sub, acc0);
            }
        }
    } else if (type == gx::kT_IQ2_S) {
        const __m512 z0 = _mm512_setzero_ps();
        const int nb = K >> 8;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* blk = row + (size_t)b * 82;
            if constexpr (NTA) {
                if (b + 2 < nb) {
                    const char* pf = (const char*)(blk + 2 * 82);
                    _mm_prefetch(pf, _MM_HINT_NTA);
                    _mm_prefetch(pf + 64, _MM_HINT_NTA);
                }
            }
            const float d = _cvtsh_ss(gx::u16_load(blk));
            const uint8_t* qs = blk + 2;
            const uint8_t* qh = blk + 66;
            const uint8_t* sc = blk + 74;
            const float* xb = x + (b << 8);
            for (int ib = 0; ib < 8; ++ib) {
                const __m512 vd0 = _mm512_set1_ps(d * (0.5f + (float)(sc[ib] & 0xf)) * 0.25f);
                const __m512 vd1 = _mm512_set1_ps(d * (0.5f + (float)(sc[ib] >> 4)) * 0.25f);
                const uint32_t qhi = qh[ib];
                const uint8_t* qib = qs + 4 * ib;
                const float* xp = xb + (ib << 5);
                {
                    const __m128i g16 = _mm_set_epi64x(
                        (long long)gxiq::iq2s_grid[(uint32_t)qib[1] | ((qhi << 6) & 0x300u)],
                        (long long)gxiq::iq2s_grid[(uint32_t)qib[0] | ((qhi << 8) & 0x300u)]);
                    __m512 w = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(g16));
                    w = _mm512_mask_sub_ps(w, (__mmask16)gx::u16_load(qib + 32), z0, w);
                    acc0 = _mm512_fmadd_ps(_mm512_mul_ps(vd0, w), _mm512_loadu_ps(xp), acc0);
                }
                {
                    const __m128i g16 = _mm_set_epi64x(
                        (long long)gxiq::iq2s_grid[(uint32_t)qib[3] | ((qhi << 2) & 0x300u)],
                        (long long)gxiq::iq2s_grid[(uint32_t)qib[2] | ((qhi << 4) & 0x300u)]);
                    __m512 w = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(g16));
                    w = _mm512_mask_sub_ps(w, (__mmask16)gx::u16_load(qib + 34), z0, w);
                    acc0 = _mm512_fmadd_ps(_mm512_mul_ps(vd1, w), _mm512_loadu_ps(xp + 16), acc0);
                }
            }
        }
    } else if (type == gx::kT_IQ3_S) {
        const float (*tbl)[4] = iq3s_f32_lut();
        const __m512i vsign = _mm512_set1_epi32((int)0x80000000u);
        const int nb = K >> 8;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* blk = row + (size_t)b * 110;
            if constexpr (NTA) {
                if (b + 2 < nb) {
                    const char* pf = (const char*)(blk + 2 * 110);
                    _mm_prefetch(pf, _MM_HINT_NTA);
                    _mm_prefetch(pf + 64, _MM_HINT_NTA);
                }
            }
            const float d = _cvtsh_ss(gx::u16_load(blk));
            const uint8_t* qh = blk + 66;
            const uint8_t* signs = blk + 74;
            const uint8_t* sc = blk + 106;
            const float* xb = x + (b << 8);
            for (int ib = 0; ib < 8; ++ib) {
                const int scb = sc[ib >> 1];
                const __m512 vdb =
                    _mm512_set1_ps(d * (1.0f + 2.0f * (float)((ib & 1) == 0 ? (scb & 0xf) : (scb >> 4))));
                const uint32_t qhb = qh[ib];
                const uint8_t* qs = blk + 2 + 8 * ib;
                const uint8_t* sgp = signs + 4 * ib;

                const __m512i w0i = _mm512_castps_si512(load_iq3s_f32_16_avx512(
                    tbl,
                    (uint32_t)qs[0] | ((qhb << 8) & 256u),
                    (uint32_t)qs[1] | ((qhb << 7) & 256u),
                    (uint32_t)qs[2] | ((qhb << 6) & 256u),
                    (uint32_t)qs[3] | ((qhb << 5) & 256u)));
                const __m512 w0 = _mm512_castsi512_ps(
                    _mm512_mask_xor_epi32(w0i, (__mmask16)gx::u16_load(sgp), w0i, vsign));

                const __m512i w1i = _mm512_castps_si512(load_iq3s_f32_16_avx512(
                    tbl,
                    (uint32_t)qs[4] | ((qhb << 4) & 256u),
                    (uint32_t)qs[5] | ((qhb << 3) & 256u),
                    (uint32_t)qs[6] | ((qhb << 2) & 256u),
                    (uint32_t)qs[7] | ((qhb << 1) & 256u)));
                const __m512 w1 = _mm512_castsi512_ps(
                    _mm512_mask_xor_epi32(w1i, (__mmask16)gx::u16_load(sgp + 2), w1i, vsign));

                const float* xp = xb + (ib << 5);
                const __m512 sub = _mm512_fmadd_ps(w1, _mm512_loadu_ps(xp + 16),
                                                   _mm512_mul_ps(w0, _mm512_loadu_ps(xp)));
                if (ib & 1) acc1 = _mm512_fmadd_ps(vdb, sub, acc1);
                else        acc0 = _mm512_fmadd_ps(vdb, sub, acc0);
            }
        }
    } else if (type == gx::kT_IQ3_XXS) {
        const __m512i vsign = _mm512_set1_epi32((int)0x80000000u);
        const int nb = K >> 8;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* blk = row + (size_t)b * 98;
            if constexpr (NTA) {
                if (b + 2 < nb) {
                    const char* pf = (const char*)(blk + 2 * 98);
                    _mm_prefetch(pf, _MM_HINT_NTA);
                    _mm_prefetch(pf + 64, _MM_HINT_NTA);
                }
            }
            const float d = _cvtsh_ss(gx::u16_load(blk));
            const uint8_t* qs = blk + 2;
            const float* xb = x + (b << 8);
            for (int ib = 0; ib < 8; ++ib) {
                const uint32_t aux32 = gx::u32_load(blk + 66 + 4 * ib);
                const __m512 vdb = _mm512_set1_ps(d * (0.5f + (float)(aux32 >> 28)) * 0.5f);
                const uint8_t* qib = qs + 8 * ib;
                const uint64_t p0 = (uint64_t)gxiq::iq3xxs_grid[qib[0]] |
                                    ((uint64_t)gxiq::iq3xxs_grid[qib[1]] << 32);
                const uint64_t p1 = (uint64_t)gxiq::iq3xxs_grid[qib[2]] |
                                    ((uint64_t)gxiq::iq3xxs_grid[qib[3]] << 32);
                const __mmask16 sm0 = (__mmask16)((uint32_t)gxiq::ksigns_iq2xs[aux32 & 127u] |
                                                  ((uint32_t)gxiq::ksigns_iq2xs[(aux32 >> 7) & 127u] << 8));
                const __m512i w0i = _mm512_castps_si512(
                    _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_set_epi64x((long long)p1, (long long)p0))));
                const __m512 w0 = _mm512_castsi512_ps(_mm512_mask_xor_epi32(w0i, sm0, w0i, vsign));

                const uint64_t p2 = (uint64_t)gxiq::iq3xxs_grid[qib[4]] |
                                    ((uint64_t)gxiq::iq3xxs_grid[qib[5]] << 32);
                const uint64_t p3 = (uint64_t)gxiq::iq3xxs_grid[qib[6]] |
                                    ((uint64_t)gxiq::iq3xxs_grid[qib[7]] << 32);
                const __mmask16 sm1 = (__mmask16)((uint32_t)gxiq::ksigns_iq2xs[(aux32 >> 14) & 127u] |
                                                  ((uint32_t)gxiq::ksigns_iq2xs[(aux32 >> 21) & 127u] << 8));
                const __m512i w1i = _mm512_castps_si512(
                    _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_set_epi64x((long long)p3, (long long)p2))));
                const __m512 w1 = _mm512_castsi512_ps(_mm512_mask_xor_epi32(w1i, sm1, w1i, vsign));

                const float* xp = xb + (ib << 5);
                const __m512 sub = _mm512_fmadd_ps(w1, _mm512_loadu_ps(xp + 16),
                                                   _mm512_mul_ps(w0, _mm512_loadu_ps(xp)));
                if (ib & 1) acc1 = _mm512_fmadd_ps(vdb, sub, acc1);
                else        acc0 = _mm512_fmadd_ps(vdb, sub, acc0);
            }
        }
    } else if (type == gx::kT_Q4_K) {
        const __m128i m0f = _mm_set1_epi8(0x0F);
        const int nb = K >> 8;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* blk = row + (size_t)b * 144;
            if constexpr (NTA) {
                if (b + 2 < nb) {
                    const char* pf = (const char*)(blk + 2 * 144);
                    _mm_prefetch(pf, _MM_HINT_NTA);
                    _mm_prefetch(pf + 64, _MM_HINT_NTA);
                    _mm_prefetch(pf + 128, _MM_HINT_NTA);
                }
            }
            const float d = _cvtsh_ss(gx::u16_load(blk));
            const float dmin = _cvtsh_ss(gx::u16_load(blk + 2));
            const float* xb = x + (b << 8);
            for (int ib = 0; ib < 8; ++ib) {
                const int j64 = ib >> 1, sub = ib & 1;
                uint8_t sc, m;
                gx::get_scale_min_k4(ib, blk + 4, &sc, &m);
                const __m512 vd1 = _mm512_set1_ps(d * (float)sc);
                const __m512 vm1 = _mm512_set1_ps(dmin * (float)m);
                const uint8_t* q = blk + 16 + j64 * 32;
                const float* xp = xb + (ib << 5);
                const __m128i qb0 = _mm_loadu_si128((const __m128i*)q);
                const __m128i qb1 = _mm_loadu_si128((const __m128i*)(q + 16));
                const __m128i nib0 = sub ? _mm_and_si128(_mm_srli_epi16(qb0, 4), m0f) : _mm_and_si128(qb0, m0f);
                const __m128i nib1 = sub ? _mm_and_si128(_mm_srli_epi16(qb1, 4), m0f) : _mm_and_si128(qb1, m0f);
                acc0 = _mm512_fmadd_ps(_mm512_fmsub_ps(vd1, _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(nib0)), vm1),
                                       _mm512_loadu_ps(xp), acc0);
                acc1 = _mm512_fmadd_ps(_mm512_fmsub_ps(vd1, _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(nib1)), vm1),
                                       _mm512_loadu_ps(xp + 16), acc1);
            }
        }
    } else if (type == gx::kT_Q5_K) {
        const __m128i m0f = _mm_set1_epi8(0x0F);
        const __m128i v16 = _mm_set1_epi8(16);
        const int nb = K >> 8;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* blk = row + (size_t)b * 176;
            if constexpr (NTA) {
                if (b + 2 < nb) {
                    const char* pf = (const char*)(blk + 2 * 176);
                    _mm_prefetch(pf, _MM_HINT_NTA);
                    _mm_prefetch(pf + 64, _MM_HINT_NTA);
                    _mm_prefetch(pf + 128, _MM_HINT_NTA);
                }
            }
            const float d = _cvtsh_ss(gx::u16_load(blk));
            const float dmin = _cvtsh_ss(gx::u16_load(blk + 2));
            const uint8_t* qh = blk + 16;
            const float* xb = x + (b << 8);
            for (int ib = 0; ib < 8; ++ib) {
                const int j64 = ib >> 1, sub = ib & 1;
                uint8_t sc, m;
                gx::get_scale_min_k4(ib, blk + 4, &sc, &m);
                const __m512 vd1 = _mm512_set1_ps(d * (float)sc);
                const __m512 vm1 = _mm512_set1_ps(dmin * (float)m);
                const __m128i vu = _mm_set1_epi8((char)(1u << ib));
                const uint8_t* ql = blk + 48 + j64 * 32;
                const float* xp = xb + (ib << 5);
                const __m128i qb0 = _mm_loadu_si128((const __m128i*)ql);
                const __m128i nib0 = sub ? _mm_and_si128(_mm_srli_epi16(qb0, 4), m0f) : _mm_and_si128(qb0, m0f);
                const __m128i q5_0 = _mm_mask_add_epi8(nib0, _mm_test_epi8_mask(_mm_loadu_si128((const __m128i*)qh), vu), nib0, v16);
                acc0 = _mm512_fmadd_ps(_mm512_fmsub_ps(vd1, _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(q5_0)), vm1),
                                       _mm512_loadu_ps(xp), acc0);
                const __m128i qb1 = _mm_loadu_si128((const __m128i*)(ql + 16));
                const __m128i nib1 = sub ? _mm_and_si128(_mm_srli_epi16(qb1, 4), m0f) : _mm_and_si128(qb1, m0f);
                const __m128i q5_1 = _mm_mask_add_epi8(nib1, _mm_test_epi8_mask(_mm_loadu_si128((const __m128i*)(qh + 16)), vu), nib1, v16);
                acc1 = _mm512_fmadd_ps(_mm512_fmsub_ps(vd1, _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(q5_1)), vm1),
                                       _mm512_loadu_ps(xp + 16), acc1);
            }
        }
    } else if (type == gx::kT_Q6_K) {
        const __m128i m0f = _mm_set1_epi8(0x0F);
        const __m128i m03 = _mm_set1_epi8(0x03);
        const __m128i v32 = _mm_set1_epi8(32);
        const int nb = K >> 8;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* blk = row + (size_t)b * 210;
            if constexpr (NTA) {
                if (b + 2 < nb) {
                    const char* pf = (const char*)(blk + 2 * 210);
                    _mm_prefetch(pf, _MM_HINT_NTA);
                    _mm_prefetch(pf + 64, _MM_HINT_NTA);
                    _mm_prefetch(pf + 128, _MM_HINT_NTA);
                }
            }
            const float d = _cvtsh_ss(gx::u16_load(blk + 208));
            const float* xb = x + (b << 8);
            for (int ib = 0; ib < 8; ++ib) {
                const int n = ib >> 2, qtr = ib & 3;
                const uint8_t* ql = blk + n * 64 + ((qtr & 1) ? 32 : 0);
                const uint8_t* qh = blk + 128 + n * 32;
                const int8_t* sc = (const int8_t*)(blk + 192 + n * 8 + 2 * qtr);
                const __m512 vd0 = _mm512_set1_ps(d * (float)sc[0]);
                const __m512 vd1 = _mm512_set1_ps(d * (float)sc[1]);
                const int qshift = 2 * qtr;
                const float* xp = xb + (ib << 5);
                const __m128i ql0 = _mm_loadu_si128((const __m128i*)ql);
                const __m128i q4_0 = (qtr < 2) ? _mm_and_si128(ql0, m0f) : _mm_and_si128(_mm_srli_epi16(ql0, 4), m0f);
                const __m128i hi0 = _mm_and_si128(_mm_srli_epi16(_mm_loadu_si128((const __m128i*)qh), qshift), m03);
                const __m128i q6_0 = _mm_sub_epi8(_mm_or_si128(q4_0, _mm_slli_epi16(hi0, 4)), v32);
                acc0 = _mm512_fmadd_ps(_mm512_mul_ps(vd0, _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(q6_0))),
                                       _mm512_loadu_ps(xp), acc0);

                const __m128i ql1 = _mm_loadu_si128((const __m128i*)(ql + 16));
                const __m128i q4_1 = (qtr < 2) ? _mm_and_si128(ql1, m0f) : _mm_and_si128(_mm_srli_epi16(ql1, 4), m0f);
                const __m128i hi1 = _mm_and_si128(_mm_srli_epi16(_mm_loadu_si128((const __m128i*)(qh + 16)), qshift), m03);
                const __m128i q6_1 = _mm_sub_epi8(_mm_or_si128(q4_1, _mm_slli_epi16(hi1, 4)), v32);
                acc1 = _mm512_fmadd_ps(_mm512_mul_ps(vd1, _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(q6_1))),
                                       _mm512_loadu_ps(xp + 16), acc1);
            }
        }
    } else if (type == gx::kT_Q4_0) {
        const __m128i m0f = _mm_set1_epi8(0x0F);
        const __m128i v8  = _mm_set1_epi8(8);
        const int nsb = K >> 5;
        for (int sb = 0; sb < nsb; ++sb) {
            const uint8_t* blk = row + (size_t)sb * 18;
            if constexpr (NTA) {
                if (sb + 6 < nsb) _mm_prefetch((const char*)(blk + 6 * 18), _MM_HINT_NTA);
            }
            const __m512 vd = _mm512_set1_ps(_cvtsh_ss(gx::u16_load(blk)));
            const __m128i qb = _mm_loadu_si128((const __m128i*)(blk + 2));
            const __m512 w0 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_sub_epi8(_mm_and_si128(qb, m0f), v8)));
            const __m512 w1 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(qb, 4), m0f), v8)));
            const float* xp = x + (sb << 5);
            const __m512 sub = _mm512_fmadd_ps(w1, _mm512_loadu_ps(xp + 16), _mm512_mul_ps(w0, _mm512_loadu_ps(xp)));
            if (sb & 1) acc1 = _mm512_fmadd_ps(vd, sub, acc1);
            else        acc0 = _mm512_fmadd_ps(vd, sub, acc0);
        }
    } else if (type == gx::kT_Q5_0) {
        const __m128i m0f = _mm_set1_epi8(0x0F);
        const __m128i v16 = _mm_set1_epi8(16);
        const int nsb = K >> 5;
        for (int sb = 0; sb < nsb; ++sb) {
            const uint8_t* blk = row + (size_t)sb * 22;
            if constexpr (NTA) {
                if (sb + 6 < nsb) _mm_prefetch((const char*)(blk + 6 * 22), _MM_HINT_NTA);
            }
            const __m512 vd = _mm512_set1_ps(_cvtsh_ss(gx::u16_load(blk)));
            const uint32_t qh = gx::u32_load(blk + 2);
            const __m128i qb = _mm_loadu_si128((const __m128i*)(blk + 6));
            const __m128i lo4 = _mm_and_si128(qb, m0f);
            const __m128i hi4 = _mm_and_si128(_mm_srli_epi16(qb, 4), m0f);
            const __m512 w0 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(
                _mm_sub_epi8(_mm_mask_add_epi8(lo4, (__mmask16)(qh & 0xFFFFu), lo4, v16), v16)));
            const __m512 w1 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(
                _mm_sub_epi8(_mm_mask_add_epi8(hi4, (__mmask16)(qh >> 16), hi4, v16), v16)));
            const float* xp = x + (sb << 5);
            const __m512 sub = _mm512_fmadd_ps(w1, _mm512_loadu_ps(xp + 16), _mm512_mul_ps(w0, _mm512_loadu_ps(xp)));
            if (sb & 1) acc1 = _mm512_fmadd_ps(vd, sub, acc1);
            else        acc0 = _mm512_fmadd_ps(vd, sub, acc0);
        }
    } else if (type == gx::kT_Q5_1) {
        const __m128i m0f = _mm_set1_epi8(0x0F);
        const __m128i v16 = _mm_set1_epi8(16);
        const int nsb = K >> 5;
        for (int sb = 0; sb < nsb; ++sb) {
            const uint8_t* blk = row + (size_t)sb * 24;
            if constexpr (NTA) {
                if (sb + 6 < nsb) _mm_prefetch((const char*)(blk + 6 * 24), _MM_HINT_NTA);
            }
            const __m512 vd = _mm512_set1_ps(_cvtsh_ss(gx::u16_load(blk)));
            const __m512 vm = _mm512_set1_ps(_cvtsh_ss(gx::u16_load(blk + 2)));
            const uint32_t qh = gx::u32_load(blk + 4);
            const __m128i qb = _mm_loadu_si128((const __m128i*)(blk + 8));
            const __m128i lo4 = _mm_and_si128(qb, m0f);
            const __m128i hi4 = _mm_and_si128(_mm_srli_epi16(qb, 4), m0f);
            const __m128i q0 = _mm_mask_add_epi8(lo4, (__mmask16)(qh & 0xFFFFu), lo4, v16);
            const __m128i q1 = _mm_mask_add_epi8(hi4, (__mmask16)(qh >> 16), hi4, v16);
            const __m512 w0 = _mm512_fmadd_ps(vd, _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(q0)), vm);
            const __m512 w1 = _mm512_fmadd_ps(vd, _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(q1)), vm);
            const float* xp = x + (sb << 5);
            const __m512 sub = _mm512_fmadd_ps(w1, _mm512_loadu_ps(xp + 16), _mm512_mul_ps(w0, _mm512_loadu_ps(xp)));
            if (sb & 1) acc1 = _mm512_add_ps(acc1, sub);
            else        acc0 = _mm512_add_ps(acc0, sub);
        }
    } else if (type == gx::kT_Q8_0) {
        const int nsb = K >> 5;
        for (int sb = 0; sb < nsb; ++sb) {
            const uint8_t* blk = row + (size_t)sb * 34;
            if constexpr (NTA) {
                if (sb + 4 < nsb) _mm_prefetch((const char*)(blk + 4 * 34), _MM_HINT_NTA);
            }
            const __m512 vd = _mm512_set1_ps(_cvtsh_ss(gx::u16_load(blk)));
            const __m512 w0 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i*)(blk + 2))));
            const __m512 w1 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i*)(blk + 18))));
            const float* xp = x + (sb << 5);
            const __m512 sub = _mm512_fmadd_ps(w1, _mm512_loadu_ps(xp + 16), _mm512_mul_ps(w0, _mm512_loadu_ps(xp)));
            if (sb & 1) acc1 = _mm512_fmadd_ps(vd, sub, acc1);
            else        acc0 = _mm512_fmadd_ps(vd, sub, acc0);
        }
    } else if (type == gx::kT_Q2_0) {
        const __m512i vsh = _mm512_set_epi32(30, 28, 26, 24, 22, 20, 18, 16, 14, 12, 10, 8, 6, 4, 2, 0);
        const __m512i vm3 = _mm512_set1_epi32(3);
        const __m512i vm1 = _mm512_set1_epi32(1);
        const int nb = K >> 6;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* blk = row + (size_t)b * 18;
            if constexpr (NTA) {
                if (b + 6 < nb) _mm_prefetch((const char*)(blk + 6 * 18), _MM_HINT_NTA);
            }
            const __m512 vd = _mm512_set1_ps(_cvtsh_ss(gx::u16_load(blk)));
            const uint8_t* qs = blk + 2;
            const float* xp = x + (b << 6);
            const __m512 w0 = unpack16_q20_avx512(gx::u32_load(qs + 0), vsh, vm3, vm1);
            const __m512 w1 = unpack16_q20_avx512(gx::u32_load(qs + 4), vsh, vm3, vm1);
            const __m512 sub0 = _mm512_fmadd_ps(w1, _mm512_loadu_ps(xp + 16), _mm512_mul_ps(w0, _mm512_loadu_ps(xp)));
            acc0 = _mm512_fmadd_ps(vd, sub0, acc0);
            const __m512 w2 = unpack16_q20_avx512(gx::u32_load(qs + 8), vsh, vm3, vm1);
            const __m512 w3 = unpack16_q20_avx512(gx::u32_load(qs + 12), vsh, vm3, vm1);
            const __m512 sub1 = _mm512_fmadd_ps(w3, _mm512_loadu_ps(xp + 48), _mm512_mul_ps(w2, _mm512_loadu_ps(xp + 32)));
            acc1 = _mm512_fmadd_ps(vd, sub1, acc1);
        }
    } else if (type == gx::kT_MXFP4) {
        const __m128i vlut = _mm_setr_epi8(0, 1, 2, 3, 4, 6, 8, 12,
                                           0, -1, -2, -3, -4, -6, -8, -12);
        const __m128i m0f  = _mm_set1_epi8(0x0F);
        const int nsb = K >> 5;
        for (int sb = 0; sb < nsb; ++sb) {
            const uint8_t* blk = row + (size_t)sb * 17;
            if constexpr (NTA) {
                if (sb + 6 < nsb) _mm_prefetch((const char*)(blk + 6 * 17), _MM_HINT_NTA);
            }
            const __m512 vd  = _mm512_set1_ps(gx::mxfp4::e8m0_to_fp32_half(blk[0]));
            const __m128i qb = _mm_loadu_si128((const __m128i*)(blk + 1));
            const __m512 w0  = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_shuffle_epi8(vlut, _mm_and_si128(qb, m0f))));
            const __m512 w1  = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_shuffle_epi8(vlut, _mm_and_si128(_mm_srli_epi16(qb, 4), m0f))));
            const float* xp  = x + (sb << 5);
            const __m512 sub = _mm512_fmadd_ps(w1, _mm512_loadu_ps(xp + 16),
                                               _mm512_mul_ps(w0, _mm512_loadu_ps(xp)));
            acc0 = _mm512_fmadd_ps(vd, sub, acc0);
        }
        return gx::mxfp4::hsum512_ps_avx512(acc0);
    } else if (type == gx::kT_Q2_K) {
        const __m512i m3 = _mm512_set1_epi32(3);
        const int nb = K >> 8;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* blk = row + (size_t)b * 84;
            if constexpr (NTA) {
                if (b + 2 < nb) {
                    const char* pf = (const char*)(blk + 2 * 84);
                    _mm_prefetch(pf, _MM_HINT_NTA);
                    _mm_prefetch(pf + 64, _MM_HINT_NTA);
                }
            }
            const float d    = _cvtsh_ss(gx::u16_load(blk + 80));
            const float dmin = _cvtsh_ss(gx::u16_load(blk + 82));
            const uint8_t* scales = blk;
            const uint8_t* qs     = blk + 16;
            const float* xb       = x + (b << 8);
            for (int n = 0; n < 2; ++n) {
                const __m512i q0_raw = _mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i*)(qs + n * 32)));
                const __m512i q1_raw = _mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i*)(qs + n * 32 + 16)));
                for (int jj = 0; jj < 4; ++jj) {
                    const int ib = 4 * n + jj;
                    const int sh = 2 * jj;
                    const uint8_t sc0 = scales[2 * ib];
                    const uint8_t sc1 = scales[2 * ib + 1];
                    const __m512 vdl0 = _mm512_set1_ps(d * (float)(sc0 & 0x0Fu));
                    const __m512 vml0 = _mm512_set1_ps(dmin * (float)(sc0 >> 4));
                    const __m512 vdl1 = _mm512_set1_ps(d * (float)(sc1 & 0x0Fu));
                    const __m512 vml1 = _mm512_set1_ps(dmin * (float)(sc1 >> 4));
                    const __m512 w0 = _mm512_fmsub_ps(vdl0, _mm512_cvtepi32_ps(_mm512_and_si512(_mm512_srli_epi32(q0_raw, sh), m3)), vml0);
                    const __m512 w1 = _mm512_fmsub_ps(vdl1, _mm512_cvtepi32_ps(_mm512_and_si512(_mm512_srli_epi32(q1_raw, sh), m3)), vml1);
                    const float* xp = xb + (ib << 5);
                    acc0 = _mm512_fmadd_ps(w0, _mm512_loadu_ps(xp), acc0);
                    acc0 = _mm512_fmadd_ps(w1, _mm512_loadu_ps(xp + 16), acc0);
                }
            }
        }
        return gx::mxfp4::hsum512_ps_avx512(acc0);
    } else if (type == gx::kT_IQ2_XXS) {
        const __m512 z0 = _mm512_setzero_ps();
        const int nb = K >> 8;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* blk = row + (size_t)b * 66;
            if constexpr (NTA) {
                if (b + 2 < nb) _mm_prefetch((const char*)(blk + 2 * 66), _MM_HINT_NTA);
            }
            const float d = _cvtsh_ss(gx::u16_load(blk));
            const float* xb = x + (b << 8);
            for (int ib = 0; ib < 8; ++ib) {
                const uint32_t aux0 = gx::u32_load(blk + 2 + 8 * ib);
                const uint32_t aux1 = gx::u32_load(blk + 6 + 8 * ib);
                const __m512 vdb = _mm512_set1_ps(d * (0.5f + (float)(aux1 >> 28)) * 0.25f);
                const float* xp = xb + (ib << 5);
                {
                    const __m128i g16 = _mm_set_epi64x(
                        (long long)gxiq::iq2xxs_grid[(aux0 >> 8) & 0xFFu],
                        (long long)gxiq::iq2xxs_grid[aux0 & 0xFFu]);
                    const uint16_t sm = (uint16_t)gxiq::ksigns_iq2xs[aux1 & 127u] |
                                        ((uint16_t)gxiq::ksigns_iq2xs[(aux1 >> 7) & 127u] << 8);
                    __m512 w = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(g16));
                    w = _mm512_mask_sub_ps(w, (__mmask16)sm, z0, w);
                    acc0 = _mm512_fmadd_ps(_mm512_mul_ps(vdb, w), _mm512_loadu_ps(xp), acc0);
                }
                {
                    const __m128i g16 = _mm_set_epi64x(
                        (long long)gxiq::iq2xxs_grid[aux0 >> 24],
                        (long long)gxiq::iq2xxs_grid[(aux0 >> 16) & 0xFFu]);
                    const uint16_t sm = (uint16_t)gxiq::ksigns_iq2xs[(aux1 >> 14) & 127u] |
                                        ((uint16_t)gxiq::ksigns_iq2xs[(aux1 >> 21) & 127u] << 8);
                    __m512 w = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(g16));
                    w = _mm512_mask_sub_ps(w, (__mmask16)sm, z0, w);
                    acc0 = _mm512_fmadd_ps(_mm512_mul_ps(vdb, w), _mm512_loadu_ps(xp + 16), acc0);
                }
            }
        }
        return gx::mxfp4::hsum512_ps_avx512(acc0);
    } else if (type == gx::kT_IQ2_XS) {
        const __m512 z0 = _mm512_setzero_ps();
        const int nb = K >> 8;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* blk = row + (size_t)b * 74;
            if constexpr (NTA) {
                if (b + 2 < nb) _mm_prefetch((const char*)(blk + 2 * 74), _MM_HINT_NTA);
            }
            const float d = _cvtsh_ss(gx::u16_load(blk));
            const uint8_t* sc = blk + 66;
            const float* xb = x + (b << 8);
            for (int ib = 0; ib < 8; ++ib) {
                const __m512 vd0 = _mm512_set1_ps(d * (0.5f + (float)(sc[ib] & 0x0Fu)) * 0.25f);
                const __m512 vd1 = _mm512_set1_ps(d * (0.5f + (float)(sc[ib] >> 4)) * 0.25f);
                const uint16_t q0 = gx::u16_load(blk + 2 + 2 * (4 * ib + 0));
                const uint16_t q1 = gx::u16_load(blk + 2 + 2 * (4 * ib + 1));
                const uint16_t q2 = gx::u16_load(blk + 2 + 2 * (4 * ib + 2));
                const uint16_t q3 = gx::u16_load(blk + 2 + 2 * (4 * ib + 3));
                const float* xp = xb + (ib << 5);
                {
                    const __m128i g16 = _mm_set_epi64x(
                        (long long)gxiq::iq2xs_grid[q1 & 511u],
                        (long long)gxiq::iq2xs_grid[q0 & 511u]);
                    const uint16_t sm = (uint16_t)gxiq::ksigns_iq2xs[q0 >> 9] |
                                        ((uint16_t)gxiq::ksigns_iq2xs[q1 >> 9] << 8);
                    __m512 w = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(g16));
                    w = _mm512_mask_sub_ps(w, (__mmask16)sm, z0, w);
                    acc0 = _mm512_fmadd_ps(_mm512_mul_ps(vd0, w), _mm512_loadu_ps(xp), acc0);
                }
                {
                    const __m128i g16 = _mm_set_epi64x(
                        (long long)gxiq::iq2xs_grid[q3 & 511u],
                        (long long)gxiq::iq2xs_grid[q2 & 511u]);
                    const uint16_t sm = (uint16_t)gxiq::ksigns_iq2xs[q2 >> 9] |
                                        ((uint16_t)gxiq::ksigns_iq2xs[q3 >> 9] << 8);
                    __m512 w = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(g16));
                    w = _mm512_mask_sub_ps(w, (__mmask16)sm, z0, w);
                    acc0 = _mm512_fmadd_ps(_mm512_mul_ps(vd1, w), _mm512_loadu_ps(xp + 16), acc0);
                }
            }
        }
        return gx::mxfp4::hsum512_ps_avx512(acc0);
    } else if (type == gx::kT_IQ1_S) {
        const __m512i vsh = _mm512_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30);
        const __m512i vm3 = _mm512_set1_epi32(3);
        const __m512i vm1 = _mm512_set1_epi32(1);
        const int nb = K >> 8;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* blk = row + (size_t)b * 50;
            if constexpr (NTA) {
                if (b + 2 < nb) _mm_prefetch((const char*)(blk + 2 * 50), _MM_HINT_NTA);
            }
            const float d = _cvtsh_ss(gx::u16_load(blk));
            const uint8_t* qs = blk + 2;
            const uint8_t* qh = blk + 34;
            const float* xb = x + (b << 8);
            for (int ib = 0; ib < 8; ++ib) {
                const uint16_t qhi = gx::u16_load(qh + 2 * ib);
                const __m512 vdl = _mm512_set1_ps(d * (float)(2u * ((qhi >> 12) & 7u) + 1u));
                const __m512 vdt = _mm512_set1_ps((qhi & 0x8000u) ? -0.125f : 0.125f);
                const uint32_t g01 = (uint32_t)gxiq::iq1s_grid16[(uint32_t)qs[4 * ib + 0] | (((uint32_t)(qhi >> 0) & 7u) << 8)] |
                                     ((uint32_t)gxiq::iq1s_grid16[(uint32_t)qs[4 * ib + 1] | (((uint32_t)(qhi >> 3) & 7u) << 8)] << 16);
                const uint32_t g23 = (uint32_t)gxiq::iq1s_grid16[(uint32_t)qs[4 * ib + 2] | (((uint32_t)(qhi >> 6) & 7u) << 8)] |
                                     ((uint32_t)gxiq::iq1s_grid16[(uint32_t)qs[4 * ib + 3] | (((uint32_t)(qhi >> 9) & 7u) << 8)] << 16);
                const __m512 w0 = _mm512_mul_ps(vdl, _mm512_add_ps(unpack16_q20_avx512(g01, vsh, vm3, vm1), vdt));
                const __m512 w1 = _mm512_mul_ps(vdl, _mm512_add_ps(unpack16_q20_avx512(g23, vsh, vm3, vm1), vdt));
                const float* xp = xb + (ib << 5);
                acc0 = _mm512_fmadd_ps(w0, _mm512_loadu_ps(xp), acc0);
                acc0 = _mm512_fmadd_ps(w1, _mm512_loadu_ps(xp + 16), acc0);
            }
        }
        return gx::mxfp4::hsum512_ps_avx512(acc0);
    } else {
        float tmp = 0.0f;
        const float* axp[1] = {x};
        dot_row_scalar(row, K, type, axp, 1, &tmp);
        return tmp;
    }

    return _mm512_reduce_add_ps(_mm512_add_ps(acc0, acc1));
}

// Wave 1B (§46.2): 2-row paired T=1 Zen 4 AVX-512 dots for IQ4_NL (down_proj, 1.37x) & IQ2_S (1.07x).
// Exact same even/odd accumulator split as dot_row_avx512_t1 -> 0-ULP identical to 1-row path.
template <bool NTA>
__attribute__((noinline, target("avx512f,avx512bw,avx512vl,fma,f16c")))
static void dot_2row_iq4nl_avx512_t1(const uint8_t* __restrict__ r0, const uint8_t* __restrict__ r1,
                              int K, const float* __restrict__ x, float& o0, float& o1) {
    __m512 a00 = _mm512_setzero_ps(), a01 = _mm512_setzero_ps();
    __m512 a10 = _mm512_setzero_ps(), a11 = _mm512_setzero_ps();
    const __m128i lut = _mm_loadu_si128((const __m128i*)gxiq::kvalues_iq4nl);
    const __m128i m0f = _mm_set1_epi8(0x0F);
    const int nsb = K >> 5;
    for (int sb = 0; sb < nsb; ++sb) {
        const float* xp = x + (sb << 5);
        const __m512 xv0 = _mm512_loadu_ps(xp);
        const __m512 xv1 = _mm512_loadu_ps(xp + 16);
        const uint8_t* b0 = r0 + (size_t)sb * 18;
        const uint8_t* b1 = r1 + (size_t)sb * 18;
        if constexpr (NTA) {
            if (sb + 6 < nsb) {
                _mm_prefetch((const char*)(b0 + 6 * 18), _MM_HINT_NTA);
                _mm_prefetch((const char*)(b1 + 6 * 18), _MM_HINT_NTA);
            }
        }
        const __m512 vd0 = _mm512_set1_ps(_cvtsh_ss(gx::u16_load(b0)));
        const __m512 vd1 = _mm512_set1_ps(_cvtsh_ss(gx::u16_load(b1)));
        const __m128i q0 = _mm_loadu_si128((const __m128i*)(b0 + 2));
        const __m128i q1 = _mm_loadu_si128((const __m128i*)(b1 + 2));
        const __m512 w00 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_shuffle_epi8(lut, _mm_and_si128(q0, m0f))));
        const __m512 w01 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(q0, 4), m0f))));
        const __m512 w10 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_shuffle_epi8(lut, _mm_and_si128(q1, m0f))));
        const __m512 w11 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(q1, 4), m0f))));
        const __m512 s0 = _mm512_fmadd_ps(w01, xv1, _mm512_mul_ps(w00, xv0));
        const __m512 s1 = _mm512_fmadd_ps(w11, xv1, _mm512_mul_ps(w10, xv0));
        if (sb & 1) {
            a01 = _mm512_fmadd_ps(vd0, s0, a01);
            a11 = _mm512_fmadd_ps(vd1, s1, a11);
        } else {
            a00 = _mm512_fmadd_ps(vd0, s0, a00);
            a10 = _mm512_fmadd_ps(vd1, s1, a10);
        }
    }
    o0 = _mm512_reduce_add_ps(_mm512_add_ps(a00, a01));
    o1 = _mm512_reduce_add_ps(_mm512_add_ps(a10, a11));
}

template <bool NTA>
__attribute__((noinline, target("avx512f,avx512bw,avx512vl,fma,f16c")))
static void dot_2row_iq2s_avx512_t1(const uint8_t* __restrict__ r0, const uint8_t* __restrict__ r1,
                             int K, const float* __restrict__ x, float& o0, float& o1) {
    __m512 a0 = _mm512_setzero_ps(), a1 = _mm512_setzero_ps();
    const __m512 z0 = _mm512_setzero_ps();
    const int nb = K >> 8;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* b0 = r0 + (size_t)b * 82;
        const uint8_t* b1 = r1 + (size_t)b * 82;
        if constexpr (NTA) {
            if (b + 2 < nb) {
                _mm_prefetch((const char*)(b0 + 2 * 82), _MM_HINT_NTA);
                _mm_prefetch((const char*)(b0 + 2 * 82 + 64), _MM_HINT_NTA);
                _mm_prefetch((const char*)(b1 + 2 * 82), _MM_HINT_NTA);
                _mm_prefetch((const char*)(b1 + 2 * 82 + 64), _MM_HINT_NTA);
            }
        }
        const float d0 = _cvtsh_ss(gx::u16_load(b0));
        const float d1 = _cvtsh_ss(gx::u16_load(b1));
        const float* xb = x + (b << 8);
        for (int ib = 0; ib < 8; ++ib) {
            const float* xp = xb + (ib << 5);
            const __m512 xv0 = _mm512_loadu_ps(xp);
            const __m512 xv1 = _mm512_loadu_ps(xp + 16);
            {
                const uint8_t* qib = b0 + 2 + 4 * ib;
                const uint32_t qhi = b0[66 + ib];
                const uint8_t sc = b0[74 + ib];
                const __m512 vd0 = _mm512_set1_ps(d0 * (0.5f + (float)(sc & 0xf)) * 0.25f);
                const __m512 vd1 = _mm512_set1_ps(d0 * (0.5f + (float)(sc >> 4)) * 0.25f);
                const __m128i g0 = _mm_set_epi64x(
                    (long long)gxiq::iq2s_grid[(uint32_t)qib[1] | ((qhi << 6) & 0x300u)],
                    (long long)gxiq::iq2s_grid[(uint32_t)qib[0] | ((qhi << 8) & 0x300u)]);
                __m512 w0 = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(g0));
                w0 = _mm512_mask_sub_ps(w0, (__mmask16)gx::u16_load(qib + 32), z0, w0);
                a0 = _mm512_fmadd_ps(_mm512_mul_ps(vd0, w0), xv0, a0);

                const __m128i g1 = _mm_set_epi64x(
                    (long long)gxiq::iq2s_grid[(uint32_t)qib[3] | ((qhi << 2) & 0x300u)],
                    (long long)gxiq::iq2s_grid[(uint32_t)qib[2] | ((qhi << 4) & 0x300u)]);
                __m512 w1 = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(g1));
                w1 = _mm512_mask_sub_ps(w1, (__mmask16)gx::u16_load(qib + 34), z0, w1);
                a0 = _mm512_fmadd_ps(_mm512_mul_ps(vd1, w1), xv1, a0);
            }
            {
                const uint8_t* qib = b1 + 2 + 4 * ib;
                const uint32_t qhi = b1[66 + ib];
                const uint8_t sc = b1[74 + ib];
                const __m512 vd0 = _mm512_set1_ps(d1 * (0.5f + (float)(sc & 0xf)) * 0.25f);
                const __m512 vd1 = _mm512_set1_ps(d1 * (0.5f + (float)(sc >> 4)) * 0.25f);
                const __m128i g0 = _mm_set_epi64x(
                    (long long)gxiq::iq2s_grid[(uint32_t)qib[1] | ((qhi << 6) & 0x300u)],
                    (long long)gxiq::iq2s_grid[(uint32_t)qib[0] | ((qhi << 8) & 0x300u)]);
                __m512 w0 = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(g0));
                w0 = _mm512_mask_sub_ps(w0, (__mmask16)gx::u16_load(qib + 32), z0, w0);
                a1 = _mm512_fmadd_ps(_mm512_mul_ps(vd0, w0), xv0, a1);

                const __m128i g1 = _mm_set_epi64x(
                    (long long)gxiq::iq2s_grid[(uint32_t)qib[3] | ((qhi << 2) & 0x300u)],
                    (long long)gxiq::iq2s_grid[(uint32_t)qib[2] | ((qhi << 4) & 0x300u)]);
                __m512 w1 = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(g1));
                w1 = _mm512_mask_sub_ps(w1, (__mmask16)gx::u16_load(qib + 34), z0, w1);
                a1 = _mm512_fmadd_ps(_mm512_mul_ps(vd1, w1), xv1, a1);
            }
        }
    }
    o0 = _mm512_reduce_add_ps(a0);
    o1 = _mm512_reduce_add_ps(a1);
}

template <bool NTA>
__attribute__((noinline, target("avx512f,avx512bw,avx512vl,fma,f16c")))
static void dot_2row_q20_avx512_t1(const uint8_t* __restrict__ r0, const uint8_t* __restrict__ r1,
                            int K, const float* __restrict__ x, float& o0, float& o1) {
    __m512 a00 = _mm512_setzero_ps(), a01 = _mm512_setzero_ps();
    __m512 a10 = _mm512_setzero_ps(), a11 = _mm512_setzero_ps();
    const __m512i vsh = _mm512_set_epi32(30, 28, 26, 24, 22, 20, 18, 16, 14, 12, 10, 8, 6, 4, 2, 0);
    const __m512i vm3 = _mm512_set1_epi32(3);
    const __m512i vm1 = _mm512_set1_epi32(1);

    const int nb = K >> 6;
    for (int b = 0; b < nb; ++b) {
        const float* xp = x + (b << 6);
        const __m512 xv0 = _mm512_loadu_ps(xp + 0);
        const __m512 xv1 = _mm512_loadu_ps(xp + 16);
        const __m512 xv2 = _mm512_loadu_ps(xp + 32);
        const __m512 xv3 = _mm512_loadu_ps(xp + 48);
        const uint8_t* b0 = r0 + (size_t)b * 18;
        const uint8_t* b1 = r1 + (size_t)b * 18;
        if constexpr (NTA) {
            if (b + 6 < nb) {
                _mm_prefetch((const char*)(b0 + 6 * 18), _MM_HINT_NTA);
                _mm_prefetch((const char*)(b1 + 6 * 18), _MM_HINT_NTA);
            }
        }
        const __m512 vd0 = _mm512_set1_ps(_cvtsh_ss(gx::u16_load(b0)));
        const __m512 vd1 = _mm512_set1_ps(_cvtsh_ss(gx::u16_load(b1)));
        const __m512 s00 = _mm512_fmadd_ps(unpack16_q20_avx512(gx::u32_load(b0 + 6), vsh, vm3, vm1),  xv1, _mm512_mul_ps(unpack16_q20_avx512(gx::u32_load(b0 + 2), vsh, vm3, vm1),  xv0));
        const __m512 s01 = _mm512_fmadd_ps(unpack16_q20_avx512(gx::u32_load(b0 + 14), vsh, vm3, vm1), xv3, _mm512_mul_ps(unpack16_q20_avx512(gx::u32_load(b0 + 10), vsh, vm3, vm1), xv2));
        const __m512 s10 = _mm512_fmadd_ps(unpack16_q20_avx512(gx::u32_load(b1 + 6), vsh, vm3, vm1),  xv1, _mm512_mul_ps(unpack16_q20_avx512(gx::u32_load(b1 + 2), vsh, vm3, vm1),  xv0));
        const __m512 s11 = _mm512_fmadd_ps(unpack16_q20_avx512(gx::u32_load(b1 + 14), vsh, vm3, vm1), xv3, _mm512_mul_ps(unpack16_q20_avx512(gx::u32_load(b1 + 10), vsh, vm3, vm1), xv2));
        a00 = _mm512_fmadd_ps(vd0, s00, a00);
        a01 = _mm512_fmadd_ps(vd0, s01, a01);
        a10 = _mm512_fmadd_ps(vd1, s10, a10);
        a11 = _mm512_fmadd_ps(vd1, s11, a11);
    }
    o0 = _mm512_reduce_add_ps(_mm512_add_ps(a00, a01));
    o1 = _mm512_reduce_add_ps(_mm512_add_ps(a10, a11));
}

template <bool NTA>
__attribute__((noinline, target("avx512f,avx512bw,avx512vl,fma,f16c")))
static void dot_2row_q4_k_avx512_t1(const uint8_t* __restrict__ r0, const uint8_t* __restrict__ r1,
                             int K, const float* __restrict__ x, float& o0, float& o1) {
    // 0-ULP bit-exact to dot_row_avx512_t1<NTA>(..., kT_Q4_K, x): loads xp once for both rows!
    const __m128i m0f = _mm_set1_epi8(0x0F);
    __m512 a00 = _mm512_setzero_ps(), a01 = _mm512_setzero_ps();
    __m512 a10 = _mm512_setzero_ps(), a11 = _mm512_setzero_ps();
    const int nb = K >> 8;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* b0 = r0 + (size_t)b * 144;
        const uint8_t* b1 = r1 + (size_t)b * 144;
        if constexpr (NTA) {
            if (b + 2 < nb) {
                const char* pf0 = (const char*)(b0 + 2 * 144);
                const char* pf1 = (const char*)(b1 + 2 * 144);
                _mm_prefetch(pf0, _MM_HINT_NTA); _mm_prefetch(pf0 + 64, _MM_HINT_NTA); _mm_prefetch(pf0 + 128, _MM_HINT_NTA);
                _mm_prefetch(pf1, _MM_HINT_NTA); _mm_prefetch(pf1 + 64, _MM_HINT_NTA); _mm_prefetch(pf1 + 128, _MM_HINT_NTA);
            }
        }
        const float d0 = _cvtsh_ss(gx::u16_load(b0));
        const float m0 = _cvtsh_ss(gx::u16_load(b0 + 2));
        const float d1 = _cvtsh_ss(gx::u16_load(b1));
        const float m1 = _cvtsh_ss(gx::u16_load(b1 + 2));
        const float* xb = x + (b << 8);
        for (int ib = 0; ib < 8; ++ib) {
            const int j64 = ib >> 1, sub = ib & 1;
            uint8_t sc0, mn0, sc1, mn1;
            gx::get_scale_min_k4(ib, b0 + 4, &sc0, &mn0);
            gx::get_scale_min_k4(ib, b1 + 4, &sc1, &mn1);
            const __m512 vd0 = _mm512_set1_ps(d0 * (float)sc0);
            const __m512 vm0 = _mm512_set1_ps(m0 * (float)mn0);
            const __m512 vd1 = _mm512_set1_ps(d1 * (float)sc1);
            const __m512 vm1 = _mm512_set1_ps(m1 * (float)mn1);
            const float* xp = xb + (ib << 5);
            const __m512 vx0 = _mm512_loadu_ps(xp);
            const __m512 vx1 = _mm512_loadu_ps(xp + 16);

            const uint8_t* q0 = b0 + 16 + j64 * 32;
            const __m128i q00 = _mm_loadu_si128((const __m128i*)q0);
            const __m128i q01 = _mm_loadu_si128((const __m128i*)(q0 + 16));
            const __m128i n00 = sub ? _mm_and_si128(_mm_srli_epi16(q00, 4), m0f) : _mm_and_si128(q00, m0f);
            const __m128i n01 = sub ? _mm_and_si128(_mm_srli_epi16(q01, 4), m0f) : _mm_and_si128(q01, m0f);
            a00 = _mm512_fmadd_ps(_mm512_fmsub_ps(vd0, _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(n00)), vm0), vx0, a00);
            a01 = _mm512_fmadd_ps(_mm512_fmsub_ps(vd0, _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(n01)), vm0), vx1, a01);

            const uint8_t* q1 = b1 + 16 + j64 * 32;
            const __m128i q10 = _mm_loadu_si128((const __m128i*)q1);
            const __m128i q11 = _mm_loadu_si128((const __m128i*)(q1 + 16));
            const __m128i n10 = sub ? _mm_and_si128(_mm_srli_epi16(q10, 4), m0f) : _mm_and_si128(q10, m0f);
            const __m128i n11 = sub ? _mm_and_si128(_mm_srli_epi16(q11, 4), m0f) : _mm_and_si128(q11, m0f);
            a10 = _mm512_fmadd_ps(_mm512_fmsub_ps(vd1, _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(n10)), vm1), vx0, a10);
            a11 = _mm512_fmadd_ps(_mm512_fmsub_ps(vd1, _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(n11)), vm1), vx1, a11);
        }
    }
    o0 = _mm512_reduce_add_ps(_mm512_add_ps(a00, a01));
    o1 = _mm512_reduce_add_ps(_mm512_add_ps(a10, a11));
}

template <bool NTA>
__attribute__((noinline, target("avx512f,avx512bw,avx512vl,fma,f16c")))
static void dot_2row_q5_1_avx512_t1(const uint8_t* __restrict__ r0, const uint8_t* __restrict__ r1,
                             int K, const float* __restrict__ x, float& o0, float& o1) {
    __m512 a00 = _mm512_setzero_ps(), a01 = _mm512_setzero_ps();
    __m512 a10 = _mm512_setzero_ps(), a11 = _mm512_setzero_ps();
    const __m128i m0f = _mm_set1_epi8(0x0F);
    const __m128i v16 = _mm_set1_epi8(16);
    const int nsb = K >> 5;
    for (int sb = 0; sb < nsb; ++sb) {
        const float* xp = x + (sb << 5);
        const __m512 xv0 = _mm512_loadu_ps(xp);
        const __m512 xv1 = _mm512_loadu_ps(xp + 16);
        const uint8_t* b0 = r0 + (size_t)sb * 24;
        const uint8_t* b1 = r1 + (size_t)sb * 24;
        if constexpr (NTA) {
            if (sb + 6 < nsb) {
                _mm_prefetch((const char*)(b0 + 6 * 24), _MM_HINT_NTA);
                _mm_prefetch((const char*)(b1 + 6 * 24), _MM_HINT_NTA);
            }
        }
        const __m512 vd0 = _mm512_set1_ps(_cvtsh_ss(gx::u16_load(b0)));
        const __m512 vm0 = _mm512_set1_ps(_cvtsh_ss(gx::u16_load(b0 + 2)));
        const uint32_t qh0 = gx::u32_load(b0 + 4);
        const __m128i qb0 = _mm_loadu_si128((const __m128i*)(b0 + 8));
        const __m128i lo0 = _mm_and_si128(qb0, m0f);
        const __m128i hi0 = _mm_and_si128(_mm_srli_epi16(qb0, 4), m0f);
        const __m512 w00 = _mm512_fmadd_ps(vd0, _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(
            _mm_mask_add_epi8(lo0, (__mmask16)(qh0 & 0xFFFFu), lo0, v16))), vm0);
        const __m512 w01 = _mm512_fmadd_ps(vd0, _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(
            _mm_mask_add_epi8(hi0, (__mmask16)(qh0 >> 16), hi0, v16))), vm0);
        const __m512 s0 = _mm512_fmadd_ps(w01, xv1, _mm512_mul_ps(w00, xv0));

        const __m512 vd1 = _mm512_set1_ps(_cvtsh_ss(gx::u16_load(b1)));
        const __m512 vm1 = _mm512_set1_ps(_cvtsh_ss(gx::u16_load(b1 + 2)));
        const uint32_t qh1 = gx::u32_load(b1 + 4);
        const __m128i qb1 = _mm_loadu_si128((const __m128i*)(b1 + 8));
        const __m128i lo1 = _mm_and_si128(qb1, m0f);
        const __m128i hi1 = _mm_and_si128(_mm_srli_epi16(qb1, 4), m0f);
        const __m512 w10 = _mm512_fmadd_ps(vd1, _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(
            _mm_mask_add_epi8(lo1, (__mmask16)(qh1 & 0xFFFFu), lo1, v16))), vm1);
        const __m512 w11 = _mm512_fmadd_ps(vd1, _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(
            _mm_mask_add_epi8(hi1, (__mmask16)(qh1 >> 16), hi1, v16))), vm1);
        const __m512 s1 = _mm512_fmadd_ps(w11, xv1, _mm512_mul_ps(w10, xv0));

        if (sb & 1) {
            a01 = _mm512_add_ps(a01, s0);
            a11 = _mm512_add_ps(a11, s1);
        } else {
            a00 = _mm512_add_ps(a00, s0);
            a10 = _mm512_add_ps(a10, s1);
        }
    }
    o0 = _mm512_reduce_add_ps(_mm512_add_ps(a00, a01));
    o1 = _mm512_reduce_add_ps(_mm512_add_ps(a10, a11));
}

template <bool NTA>
__attribute__((noinline, target("avx512f,avx512bw,avx512vl,fma,f16c")))
static void dot_2row_q8_0_avx512_t1(const uint8_t* __restrict__ r0, const uint8_t* __restrict__ r1,
                             int K, const float* __restrict__ x, float& o0, float& o1) {
    __m512 a00 = _mm512_setzero_ps(), a01 = _mm512_setzero_ps();
    __m512 a10 = _mm512_setzero_ps(), a11 = _mm512_setzero_ps();
    const int nsb = K >> 5;
    for (int sb = 0; sb < nsb; ++sb) {
        const float* xp = x + (sb << 5);
        const __m512 xv0 = _mm512_loadu_ps(xp);
        const __m512 xv1 = _mm512_loadu_ps(xp + 16);
        const uint8_t* b0 = r0 + (size_t)sb * 34;
        const uint8_t* b1 = r1 + (size_t)sb * 34;
        if constexpr (NTA) {
            if (sb + 4 < nsb) {
                _mm_prefetch((const char*)(b0 + 4 * 34), _MM_HINT_NTA);
                _mm_prefetch((const char*)(b1 + 4 * 34), _MM_HINT_NTA);
            }
        }
        const __m512 vd0 = _mm512_set1_ps(_cvtsh_ss(gx::u16_load(b0)));
        const __m512 vd1 = _mm512_set1_ps(_cvtsh_ss(gx::u16_load(b1)));
        const __m512 w00 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i*)(b0 + 2))));
        const __m512 w01 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i*)(b0 + 18))));
        const __m512 w10 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i*)(b1 + 2))));
        const __m512 w11 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i*)(b1 + 18))));
        const __m512 s0 = _mm512_fmadd_ps(w01, xv1, _mm512_mul_ps(w00, xv0));
        const __m512 s1 = _mm512_fmadd_ps(w11, xv1, _mm512_mul_ps(w10, xv0));
        if (sb & 1) {
            a01 = _mm512_fmadd_ps(vd0, s0, a01);
            a11 = _mm512_fmadd_ps(vd1, s1, a11);
        } else {
            a00 = _mm512_fmadd_ps(vd0, s0, a00);
            a10 = _mm512_fmadd_ps(vd1, s1, a10);
        }
    }
    o0 = _mm512_reduce_add_ps(_mm512_add_ps(a00, a01));
    o1 = _mm512_reduce_add_ps(_mm512_add_ps(a10, a11));
}

template <bool NTA>
__attribute__((noinline, target("avx512f,avx512bw,avx512vl,fma,f16c")))
static void dot_2row_iq3s_avx512_t1(const uint8_t* __restrict__ r0, const uint8_t* __restrict__ r1,
                             int K, const float* __restrict__ x, float& o0, float& o1) {
    __m512 a00 = _mm512_setzero_ps(), a01 = _mm512_setzero_ps();
    __m512 a10 = _mm512_setzero_ps(), a11 = _mm512_setzero_ps();
    const float (*tbl)[4] = iq3s_f32_lut();
    const __m512i vsign = _mm512_set1_epi32((int)0x80000000u);
    const int nb = K >> 8;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* b0 = r0 + (size_t)b * 110;
        const uint8_t* b1 = r1 + (size_t)b * 110;
        if constexpr (NTA) {
            if (b + 2 < nb) {
                _mm_prefetch((const char*)(b0 + 2 * 110), _MM_HINT_NTA);
                _mm_prefetch((const char*)(b0 + 2 * 110 + 64), _MM_HINT_NTA);
                _mm_prefetch((const char*)(b1 + 2 * 110), _MM_HINT_NTA);
                _mm_prefetch((const char*)(b1 + 2 * 110 + 64), _MM_HINT_NTA);
            }
        }
        const float d0 = _cvtsh_ss(gx::u16_load(b0));
        const float d1 = _cvtsh_ss(gx::u16_load(b1));
        const float* xb = x + (b << 8);
        for (int ib = 0; ib < 8; ++ib) {
            const float* xp = xb + (ib << 5);
            const __m512 xv0 = _mm512_loadu_ps(xp);
            const __m512 xv1 = _mm512_loadu_ps(xp + 16);
            {
                const int scb = b0[106 + (ib >> 1)];
                const __m512 vdb = _mm512_set1_ps(d0 * (1.0f + 2.0f * (float)((ib & 1) == 0 ? (scb & 0xf) : (scb >> 4))));
                const uint32_t qhb = b0[66 + ib];
                const uint8_t* qs = b0 + 2 + 8 * ib;
                const uint8_t* sgp = b0 + 74 + 4 * ib;
                const __m512i w0i = _mm512_castps_si512(load_iq3s_f32_16_avx512(
                    tbl,
                    (uint32_t)qs[0] | ((qhb << 8) & 256u),
                    (uint32_t)qs[1] | ((qhb << 7) & 256u),
                    (uint32_t)qs[2] | ((qhb << 6) & 256u),
                    (uint32_t)qs[3] | ((qhb << 5) & 256u)));
                const __m512 w0 = _mm512_castsi512_ps(_mm512_mask_xor_epi32(w0i, (__mmask16)gx::u16_load(sgp), w0i, vsign));
                const __m512i w1i = _mm512_castps_si512(load_iq3s_f32_16_avx512(
                    tbl,
                    (uint32_t)qs[4] | ((qhb << 4) & 256u),
                    (uint32_t)qs[5] | ((qhb << 3) & 256u),
                    (uint32_t)qs[6] | ((qhb << 2) & 256u),
                    (uint32_t)qs[7] | ((qhb << 1) & 256u)));
                const __m512 w1 = _mm512_castsi512_ps(_mm512_mask_xor_epi32(w1i, (__mmask16)gx::u16_load(sgp + 2), w1i, vsign));
                const __m512 sub = _mm512_fmadd_ps(w1, xv1, _mm512_mul_ps(w0, xv0));
                if (ib & 1) a01 = _mm512_fmadd_ps(vdb, sub, a01);
                else        a00 = _mm512_fmadd_ps(vdb, sub, a00);
            }
            {
                const int scb = b1[106 + (ib >> 1)];
                const __m512 vdb = _mm512_set1_ps(d1 * (1.0f + 2.0f * (float)((ib & 1) == 0 ? (scb & 0xf) : (scb >> 4))));
                const uint32_t qhb = b1[66 + ib];
                const uint8_t* qs = b1 + 2 + 8 * ib;
                const uint8_t* sgp = b1 + 74 + 4 * ib;
                const __m512i w0i = _mm512_castps_si512(load_iq3s_f32_16_avx512(
                    tbl,
                    (uint32_t)qs[0] | ((qhb << 8) & 256u),
                    (uint32_t)qs[1] | ((qhb << 7) & 256u),
                    (uint32_t)qs[2] | ((qhb << 6) & 256u),
                    (uint32_t)qs[3] | ((qhb << 5) & 256u)));
                const __m512 w0 = _mm512_castsi512_ps(_mm512_mask_xor_epi32(w0i, (__mmask16)gx::u16_load(sgp), w0i, vsign));
                const __m512i w1i = _mm512_castps_si512(load_iq3s_f32_16_avx512(
                    tbl,
                    (uint32_t)qs[4] | ((qhb << 4) & 256u),
                    (uint32_t)qs[5] | ((qhb << 3) & 256u),
                    (uint32_t)qs[6] | ((qhb << 2) & 256u),
                    (uint32_t)qs[7] | ((qhb << 1) & 256u)));
                const __m512 w1 = _mm512_castsi512_ps(_mm512_mask_xor_epi32(w1i, (__mmask16)gx::u16_load(sgp + 2), w1i, vsign));
                const __m512 sub = _mm512_fmadd_ps(w1, xv1, _mm512_mul_ps(w0, xv0));
                if (ib & 1) a11 = _mm512_fmadd_ps(vdb, sub, a11);
                else        a10 = _mm512_fmadd_ps(vdb, sub, a10);
            }
        }
    }
    o0 = _mm512_reduce_add_ps(_mm512_add_ps(a00, a01));
    o1 = _mm512_reduce_add_ps(_mm512_add_ps(a10, a11));
}

template <bool NTA>
__attribute__((noinline, target("avx512f,avx512bw,avx512vl,fma,f16c")))
static void dot_2row_iq3xxs_avx512_t1(const uint8_t* __restrict__ r0, const uint8_t* __restrict__ r1,
                               int K, const float* __restrict__ x, float& o0, float& o1) {
    __m512 a00 = _mm512_setzero_ps(), a01 = _mm512_setzero_ps();
    __m512 a10 = _mm512_setzero_ps(), a11 = _mm512_setzero_ps();
    const __m512i vsign = _mm512_set1_epi32((int)0x80000000u);
    const int nb = K >> 8;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* b0 = r0 + (size_t)b * 98;
        const uint8_t* b1 = r1 + (size_t)b * 98;
        if constexpr (NTA) {
            if (b + 2 < nb) {
                _mm_prefetch((const char*)(b0 + 2 * 98), _MM_HINT_NTA);
                _mm_prefetch((const char*)(b0 + 2 * 98 + 64), _MM_HINT_NTA);
                _mm_prefetch((const char*)(b1 + 2 * 98), _MM_HINT_NTA);
                _mm_prefetch((const char*)(b1 + 2 * 98 + 64), _MM_HINT_NTA);
            }
        }
        const float d0 = _cvtsh_ss(gx::u16_load(b0));
        const float d1 = _cvtsh_ss(gx::u16_load(b1));
        const float* xb = x + (b << 8);
        for (int ib = 0; ib < 8; ++ib) {
            const float* xp = xb + (ib << 5);
            const __m512 xv0 = _mm512_loadu_ps(xp);
            const __m512 xv1 = _mm512_loadu_ps(xp + 16);
            {
                const uint32_t aux32 = gx::u32_load(b0 + 66 + 4 * ib);
                const __m512 vdb = _mm512_set1_ps(d0 * (0.5f + (float)(aux32 >> 28)) * 0.5f);
                const uint8_t* qib = b0 + 2 + 8 * ib;
                const uint64_t p0 = (uint64_t)gxiq::iq3xxs_grid[qib[0]] | ((uint64_t)gxiq::iq3xxs_grid[qib[1]] << 32);
                const uint64_t p1 = (uint64_t)gxiq::iq3xxs_grid[qib[2]] | ((uint64_t)gxiq::iq3xxs_grid[qib[3]] << 32);
                const __mmask16 sm0 = (__mmask16)((uint32_t)gxiq::ksigns_iq2xs[aux32 & 127u] |
                                                  ((uint32_t)gxiq::ksigns_iq2xs[(aux32 >> 7) & 127u] << 8));
                const __m512i w0i = _mm512_castps_si512(_mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_set_epi64x((long long)p1, (long long)p0))));
                const __m512 w0 = _mm512_castsi512_ps(_mm512_mask_xor_epi32(w0i, sm0, w0i, vsign));
                const uint64_t p2 = (uint64_t)gxiq::iq3xxs_grid[qib[4]] | ((uint64_t)gxiq::iq3xxs_grid[qib[5]] << 32);
                const uint64_t p3 = (uint64_t)gxiq::iq3xxs_grid[qib[6]] | ((uint64_t)gxiq::iq3xxs_grid[qib[7]] << 32);
                const __mmask16 sm1 = (__mmask16)((uint32_t)gxiq::ksigns_iq2xs[(aux32 >> 14) & 127u] |
                                                  ((uint32_t)gxiq::ksigns_iq2xs[(aux32 >> 21) & 127u] << 8));
                const __m512i w1i = _mm512_castps_si512(_mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_set_epi64x((long long)p3, (long long)p2))));
                const __m512 w1 = _mm512_castsi512_ps(_mm512_mask_xor_epi32(w1i, sm1, w1i, vsign));
                const __m512 sub = _mm512_fmadd_ps(w1, xv1, _mm512_mul_ps(w0, xv0));
                if (ib & 1) a01 = _mm512_fmadd_ps(vdb, sub, a01);
                else        a00 = _mm512_fmadd_ps(vdb, sub, a00);
            }
            {
                const uint32_t aux32 = gx::u32_load(b1 + 66 + 4 * ib);
                const __m512 vdb = _mm512_set1_ps(d1 * (0.5f + (float)(aux32 >> 28)) * 0.5f);
                const uint8_t* qib = b1 + 2 + 8 * ib;
                const uint64_t p0 = (uint64_t)gxiq::iq3xxs_grid[qib[0]] | ((uint64_t)gxiq::iq3xxs_grid[qib[1]] << 32);
                const uint64_t p1 = (uint64_t)gxiq::iq3xxs_grid[qib[2]] | ((uint64_t)gxiq::iq3xxs_grid[qib[3]] << 32);
                const __mmask16 sm0 = (__mmask16)((uint32_t)gxiq::ksigns_iq2xs[aux32 & 127u] |
                                                  ((uint32_t)gxiq::ksigns_iq2xs[(aux32 >> 7) & 127u] << 8));
                const __m512i w0i = _mm512_castps_si512(_mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_set_epi64x((long long)p1, (long long)p0))));
                const __m512 w0 = _mm512_castsi512_ps(_mm512_mask_xor_epi32(w0i, sm0, w0i, vsign));
                const uint64_t p2 = (uint64_t)gxiq::iq3xxs_grid[qib[4]] | ((uint64_t)gxiq::iq3xxs_grid[qib[5]] << 32);
                const uint64_t p3 = (uint64_t)gxiq::iq3xxs_grid[qib[6]] | ((uint64_t)gxiq::iq3xxs_grid[qib[7]] << 32);
                const __mmask16 sm1 = (__mmask16)((uint32_t)gxiq::ksigns_iq2xs[(aux32 >> 14) & 127u] |
                                                  ((uint32_t)gxiq::ksigns_iq2xs[(aux32 >> 21) & 127u] << 8));
                const __m512i w1i = _mm512_castps_si512(_mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_set_epi64x((long long)p3, (long long)p2))));
                const __m512 w1 = _mm512_castsi512_ps(_mm512_mask_xor_epi32(w1i, sm1, w1i, vsign));
                const __m512 sub = _mm512_fmadd_ps(w1, xv1, _mm512_mul_ps(w0, xv0));
                if (ib & 1) a11 = _mm512_fmadd_ps(vdb, sub, a11);
                else        a10 = _mm512_fmadd_ps(vdb, sub, a10);
            }
        }
    }
    o0 = _mm512_reduce_add_ps(_mm512_add_ps(a00, a01));
    o1 = _mm512_reduce_add_ps(_mm512_add_ps(a10, a11));
}

// Multi-token (nact = 2..8, batched verify) Zen 4 AVX-512 row dot: decodes weights ONCE across
// all active tokens using the EXACT SAME dual-accumulator + hoisted-scale FP32 arithmetic tree as
// dot_row_avx512_t1, guaranteeing 0-ULP bit-exact parity between T=1 sequential and T=2..8 batched!
__attribute__((noinline, target("avx512f,avx512bw,avx512vl,fma,f16c")))
static void dot_row_avx512_n(const uint8_t* __restrict__ row, int K, uint32_t type,
                             const float* const* ax, int nact, float* out) {
    __m512 acc0[kMaxT];
    __m512 acc1[kMaxT];
    const __m512 z0 = _mm512_setzero_ps();
    for (int a = 0; a < nact; ++a) { acc0[a] = z0; acc1[a] = z0; }



    if (type == gx::kT_IQ4_NL) {
        const __m128i lut = _mm_loadu_si128((const __m128i*)gxiq::kvalues_iq4nl);
        const __m128i m0f = _mm_set1_epi8(0x0F);
        const int nsb = K >> 5;
        for (int sb = 0; sb < nsb; ++sb) {
            const uint8_t* blk = row + (size_t)sb * 18;
            if (sb + 6 < nsb) _mm_prefetch((const char*)(blk + 6 * 18), _MM_HINT_NTA);
            const __m512 vd = _mm512_set1_ps(_cvtsh_ss(gx::u16_load(blk)));
            const __m128i qb = _mm_loadu_si128((const __m128i*)(blk + 2));
            const __m512 w0 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_shuffle_epi8(lut, _mm_and_si128(qb, m0f))));
            const __m512 w1 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(qb, 4), m0f))));
            fold_pair_avx512(vd, w0, w1, sb << 5, sb & 1, ax, nact, acc0, acc1);
        }
    } else if (type == gx::kT_IQ4_XS) {
        const __m128i lut = _mm_loadu_si128((const __m128i*)gxiq::kvalues_iq4nl);
        const __m128i m0f = _mm_set1_epi8(0x0F);
        const int nb = K >> 8;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* blk = row + (size_t)b * 136;
            const float d = _cvtsh_ss(gx::u16_load(blk));
            const uint32_t sh = gx::u16_load(blk + 2);
            const uint8_t* sl = blk + 4;
            for (int ib = 0; ib < 8; ++ib) {
                const int ls = (int)((sl[ib >> 1] >> (4 * (ib & 1))) & 0xf) |
                               (int)(((sh >> (2 * ib)) & 3u) << 4);
                const __m512 vdl = _mm512_set1_ps(d * (float)(ls - 32));
                const __m128i qb = _mm_loadu_si128((const __m128i*)(blk + 8 + 16 * ib));
                const __m512 w0 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_shuffle_epi8(lut, _mm_and_si128(qb, m0f))));
                const __m512 w1 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(qb, 4), m0f))));
                fold_pair_avx512(vdl, w0, w1, (b << 8) + (ib << 5), ib & 1, ax, nact, acc0, acc1);
            }
        }
    } else if (type == gx::kT_IQ2_S) {
        const int nb = K >> 8;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* blk = row + (size_t)b * 82;
            if (b + 2 < nb) { _mm_prefetch((const char*)(blk + 2 * 82), _MM_HINT_NTA); _mm_prefetch((const char*)(blk + 2 * 82 + 64), _MM_HINT_NTA); }
            const float d = _cvtsh_ss(gx::u16_load(blk));
            const uint8_t* qs = blk + 2;
            const uint8_t* qh = blk + 66;
            const uint8_t* sc = blk + 74;
            for (int ib = 0; ib < 8; ++ib) {
                const __m512 vd0 = _mm512_set1_ps(d * (0.5f + (float)(sc[ib] & 0xf)) * 0.25f);
                const __m512 vd1 = _mm512_set1_ps(d * (0.5f + (float)(sc[ib] >> 4)) * 0.25f);
                const uint32_t qhi = qh[ib];
                const uint8_t* qib = qs + 4 * ib;
                const int xoff = (b << 8) + (ib << 5);
                {
                    const __m128i g16 = _mm_set_epi64x(
                        (long long)gxiq::iq2s_grid[(uint32_t)qib[1] | ((qhi << 6) & 0x300u)],
                        (long long)gxiq::iq2s_grid[(uint32_t)qib[0] | ((qhi << 8) & 0x300u)]);
                    __m512 w = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(g16));
                    w = _mm512_mask_sub_ps(w, (__mmask16)gx::u16_load(qib + 32), z0, w);
                    const __m512 vw = _mm512_mul_ps(vd0, w);
                    for (int a = 0; a < nact; ++a)
                        acc0[a] = _mm512_fmadd_ps(vw, _mm512_loadu_ps(ax[a] + xoff), acc0[a]);
                }
                {
                    const __m128i g16 = _mm_set_epi64x(
                        (long long)gxiq::iq2s_grid[(uint32_t)qib[3] | ((qhi << 2) & 0x300u)],
                        (long long)gxiq::iq2s_grid[(uint32_t)qib[2] | ((qhi << 4) & 0x300u)]);
                    __m512 w = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(g16));
                    w = _mm512_mask_sub_ps(w, (__mmask16)gx::u16_load(qib + 34), z0, w);
                    const __m512 vw = _mm512_mul_ps(vd1, w);
                    for (int a = 0; a < nact; ++a)
                        acc0[a] = _mm512_fmadd_ps(vw, _mm512_loadu_ps(ax[a] + xoff + 16), acc0[a]);
                }
            }
        }
    } else if (type == gx::kT_IQ3_S) {
        const float (*tbl)[4] = iq3s_f32_lut();
        const __m512i vsign = _mm512_set1_epi32((int)0x80000000u);
        const int nb = K >> 8;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* blk = row + (size_t)b * 110;
            if (b + 2 < nb) { _mm_prefetch((const char*)(blk + 2 * 110), _MM_HINT_NTA); _mm_prefetch((const char*)(blk + 2 * 110 + 64), _MM_HINT_NTA); }
            const float d = _cvtsh_ss(gx::u16_load(blk));
            const uint8_t* qh = blk + 66;
            const uint8_t* signs = blk + 74;
            const uint8_t* sc = blk + 106;
            for (int ib = 0; ib < 8; ++ib) {
                const int scb = sc[ib >> 1];
                const __m512 vdb =
                    _mm512_set1_ps(d * (1.0f + 2.0f * (float)((ib & 1) == 0 ? (scb & 0xf) : (scb >> 4))));
                const uint32_t qhb = qh[ib];
                const uint8_t* qs = blk + 2 + 8 * ib;
                const uint8_t* sgp = signs + 4 * ib;
                const __m512i w0i = _mm512_castps_si512(load_iq3s_f32_16_avx512(
                    tbl,
                    (uint32_t)qs[0] | ((qhb << 8) & 256u),
                    (uint32_t)qs[1] | ((qhb << 7) & 256u),
                    (uint32_t)qs[2] | ((qhb << 6) & 256u),
                    (uint32_t)qs[3] | ((qhb << 5) & 256u)));
                const __m512 w0 = _mm512_castsi512_ps(
                    _mm512_mask_xor_epi32(w0i, (__mmask16)gx::u16_load(sgp), w0i, vsign));
                const __m512i w1i = _mm512_castps_si512(load_iq3s_f32_16_avx512(
                    tbl,
                    (uint32_t)qs[4] | ((qhb << 4) & 256u),
                    (uint32_t)qs[5] | ((qhb << 3) & 256u),
                    (uint32_t)qs[6] | ((qhb << 2) & 256u),
                    (uint32_t)qs[7] | ((qhb << 1) & 256u)));
                const __m512 w1 = _mm512_castsi512_ps(
                    _mm512_mask_xor_epi32(w1i, (__mmask16)gx::u16_load(sgp + 2), w1i, vsign));
                fold_pair_avx512(vdb, w0, w1, (b << 8) + (ib << 5), ib & 1, ax, nact, acc0, acc1);
            }
        }
    } else if (type == gx::kT_IQ3_XXS) {
        const __m512i vsign = _mm512_set1_epi32((int)0x80000000u);
        const int nb = K >> 8;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* blk = row + (size_t)b * 98;
            if (b + 2 < nb) { _mm_prefetch((const char*)(blk + 2 * 98), _MM_HINT_NTA); _mm_prefetch((const char*)(blk + 2 * 98 + 64), _MM_HINT_NTA); }
            const float d = _cvtsh_ss(gx::u16_load(blk));
            const uint8_t* qs = blk + 2;
            for (int ib = 0; ib < 8; ++ib) {
                const uint32_t aux32 = gx::u32_load(blk + 66 + 4 * ib);
                const __m512 vdb = _mm512_set1_ps(d * (0.5f + (float)(aux32 >> 28)) * 0.5f);
                const uint8_t* qib = qs + 8 * ib;
                const uint64_t p0 = (uint64_t)gxiq::iq3xxs_grid[qib[0]] | ((uint64_t)gxiq::iq3xxs_grid[qib[1]] << 32);
                const uint64_t p1 = (uint64_t)gxiq::iq3xxs_grid[qib[2]] | ((uint64_t)gxiq::iq3xxs_grid[qib[3]] << 32);
                const __mmask16 sm0 = (__mmask16)((uint32_t)gxiq::ksigns_iq2xs[aux32 & 127u] |
                                                  ((uint32_t)gxiq::ksigns_iq2xs[(aux32 >> 7) & 127u] << 8));
                const __m512i w0i = _mm512_castps_si512(
                    _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_set_epi64x((long long)p1, (long long)p0))));
                const __m512 w0 = _mm512_castsi512_ps(_mm512_mask_xor_epi32(w0i, sm0, w0i, vsign));

                const uint64_t p2 = (uint64_t)gxiq::iq3xxs_grid[qib[4]] | ((uint64_t)gxiq::iq3xxs_grid[qib[5]] << 32);
                const uint64_t p3 = (uint64_t)gxiq::iq3xxs_grid[qib[6]] | ((uint64_t)gxiq::iq3xxs_grid[qib[7]] << 32);
                const __mmask16 sm1 = (__mmask16)((uint32_t)gxiq::ksigns_iq2xs[(aux32 >> 14) & 127u] |
                                                  ((uint32_t)gxiq::ksigns_iq2xs[(aux32 >> 21) & 127u] << 8));
                const __m512i w1i = _mm512_castps_si512(
                    _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_set_epi64x((long long)p3, (long long)p2))));
                const __m512 w1 = _mm512_castsi512_ps(_mm512_mask_xor_epi32(w1i, sm1, w1i, vsign));
                fold_pair_avx512(vdb, w0, w1, (b << 8) + (ib << 5), ib & 1, ax, nact, acc0, acc1);
            }
        }
    } else if (type == gx::kT_Q4_K) {
        const __m128i m0f = _mm_set1_epi8(0x0F);
        const int nb = K >> 8;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* blk = row + (size_t)b * 144;
            if (b + 2 < nb) { _mm_prefetch((const char*)(blk + 2 * 144), _MM_HINT_NTA); _mm_prefetch((const char*)(blk + 2 * 144 + 64), _MM_HINT_NTA); _mm_prefetch((const char*)(blk + 2 * 144 + 128), _MM_HINT_NTA); }
            const float d = _cvtsh_ss(gx::u16_load(blk));
            const float dmin = _cvtsh_ss(gx::u16_load(blk + 2));
            for (int ib = 0; ib < 8; ++ib) {
                const int j64 = ib >> 1, sub = ib & 1;
                uint8_t sc, m;
                gx::get_scale_min_k4(ib, blk + 4, &sc, &m);
                const __m512 vd1 = _mm512_set1_ps(d * (float)sc);
                const __m512 vm1 = _mm512_set1_ps(dmin * (float)m);
                const uint8_t* q = blk + 16 + j64 * 32;
                const int xoff = (b << 8) + (ib << 5);
                const __m128i qb0 = _mm_loadu_si128((const __m128i*)q);
                const __m128i qb1 = _mm_loadu_si128((const __m128i*)(q + 16));
                const __m128i nib0 = sub ? _mm_and_si128(_mm_srli_epi16(qb0, 4), m0f) : _mm_and_si128(qb0, m0f);
                const __m128i nib1 = sub ? _mm_and_si128(_mm_srli_epi16(qb1, 4), m0f) : _mm_and_si128(qb1, m0f);
                const __m512 w0 = _mm512_fmsub_ps(vd1, _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(nib0)), vm1);
                const __m512 w1 = _mm512_fmsub_ps(vd1, _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(nib1)), vm1);
                for (int a = 0; a < nact; ++a) {
                    acc0[a] = _mm512_fmadd_ps(w0, _mm512_loadu_ps(ax[a] + xoff), acc0[a]);
                    acc1[a] = _mm512_fmadd_ps(w1, _mm512_loadu_ps(ax[a] + xoff + 16), acc1[a]);
                }
            }
        }
    } else if (type == gx::kT_Q5_K) {
        const __m128i m0f = _mm_set1_epi8(0x0F);
        const __m128i v16 = _mm_set1_epi8(16);
        const int nb = K >> 8;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* blk = row + (size_t)b * 176;
            const float d = _cvtsh_ss(gx::u16_load(blk));
            const float dmin = _cvtsh_ss(gx::u16_load(blk + 2));
            const uint8_t* qh = blk + 16;
            for (int ib = 0; ib < 8; ++ib) {
                const int j64 = ib >> 1, sub = ib & 1;
                uint8_t sc, m;
                gx::get_scale_min_k4(ib, blk + 4, &sc, &m);
                const __m512 vd1 = _mm512_set1_ps(d * (float)sc);
                const __m512 vm1 = _mm512_set1_ps(dmin * (float)m);
                const __m128i vu = _mm_set1_epi8((char)(1u << ib));
                const uint8_t* ql = blk + 48 + j64 * 32;
                const int xoff = (b << 8) + (ib << 5);
                const __m128i qb0 = _mm_loadu_si128((const __m128i*)ql);
                const __m128i nib0 = sub ? _mm_and_si128(_mm_srli_epi16(qb0, 4), m0f) : _mm_and_si128(qb0, m0f);
                const __m128i q5_0 = _mm_mask_add_epi8(nib0, _mm_test_epi8_mask(_mm_loadu_si128((const __m128i*)qh), vu), nib0, v16);
                const __m512 w0 = _mm512_fmsub_ps(vd1, _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(q5_0)), vm1);
                const __m128i qb1 = _mm_loadu_si128((const __m128i*)(ql + 16));
                const __m128i nib1 = sub ? _mm_and_si128(_mm_srli_epi16(qb1, 4), m0f) : _mm_and_si128(qb1, m0f);
                const __m128i q5_1 = _mm_mask_add_epi8(nib1, _mm_test_epi8_mask(_mm_loadu_si128((const __m128i*)(qh + 16)), vu), nib1, v16);
                const __m512 w1 = _mm512_fmsub_ps(vd1, _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(q5_1)), vm1);
                for (int a = 0; a < nact; ++a) {
                    acc0[a] = _mm512_fmadd_ps(w0, _mm512_loadu_ps(ax[a] + xoff), acc0[a]);
                    acc1[a] = _mm512_fmadd_ps(w1, _mm512_loadu_ps(ax[a] + xoff + 16), acc1[a]);
                }
            }
        }
    } else if (type == gx::kT_Q6_K) {
        const __m128i m0f = _mm_set1_epi8(0x0F);
        const __m128i m03 = _mm_set1_epi8(0x03);
        const __m128i v32 = _mm_set1_epi8(32);
        const int nb = K >> 8;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* blk = row + (size_t)b * 210;
            const float d = _cvtsh_ss(gx::u16_load(blk + 208));
            for (int ib = 0; ib < 8; ++ib) {
                const int n = ib >> 2, qtr = ib & 3;
                const uint8_t* ql = blk + n * 64 + ((qtr & 1) ? 32 : 0);
                const uint8_t* qh = blk + 128 + n * 32;
                const int8_t* sc = (const int8_t*)(blk + 192 + n * 8 + 2 * qtr);
                const __m512 vd0 = _mm512_set1_ps(d * (float)sc[0]);
                const __m512 vd1 = _mm512_set1_ps(d * (float)sc[1]);
                const int qshift = 2 * qtr;
                const int xoff = (b << 8) + (ib << 5);
                const __m128i ql0 = _mm_loadu_si128((const __m128i*)ql);
                const __m128i q4_0 = (qtr < 2) ? _mm_and_si128(ql0, m0f) : _mm_and_si128(_mm_srli_epi16(ql0, 4), m0f);
                const __m128i hi0 = _mm_and_si128(_mm_srli_epi16(_mm_loadu_si128((const __m128i*)qh), qshift), m03);
                const __m128i q6_0 = _mm_sub_epi8(_mm_or_si128(q4_0, _mm_slli_epi16(hi0, 4)), v32);
                const __m512 w0 = _mm512_mul_ps(vd0, _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(q6_0)));

                const __m128i ql1 = _mm_loadu_si128((const __m128i*)(ql + 16));
                const __m128i q4_1 = (qtr < 2) ? _mm_and_si128(ql1, m0f) : _mm_and_si128(_mm_srli_epi16(ql1, 4), m0f);
                const __m128i hi1 = _mm_and_si128(_mm_srli_epi16(_mm_loadu_si128((const __m128i*)(qh + 16)), qshift), m03);
                const __m128i q6_1 = _mm_sub_epi8(_mm_or_si128(q4_1, _mm_slli_epi16(hi1, 4)), v32);
                const __m512 w1 = _mm512_mul_ps(vd1, _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(q6_1)));
                for (int a = 0; a < nact; ++a) {
                    acc0[a] = _mm512_fmadd_ps(w0, _mm512_loadu_ps(ax[a] + xoff), acc0[a]);
                    acc1[a] = _mm512_fmadd_ps(w1, _mm512_loadu_ps(ax[a] + xoff + 16), acc1[a]);
                }
            }
        }
    } else if (type == gx::kT_Q4_0) {
        const __m128i m0f = _mm_set1_epi8(0x0F);
        const __m128i v8  = _mm_set1_epi8(8);
        const int nsb = K >> 5;
        for (int sb = 0; sb < nsb; ++sb) {
            const uint8_t* blk = row + (size_t)sb * 18;
            const __m512 vd = _mm512_set1_ps(_cvtsh_ss(gx::u16_load(blk)));
            const __m128i qb = _mm_loadu_si128((const __m128i*)(blk + 2));
            const __m512 w0 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_sub_epi8(_mm_and_si128(qb, m0f), v8)));
            const __m512 w1 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(qb, 4), m0f), v8)));
            fold_pair_avx512(vd, w0, w1, sb << 5, sb & 1, ax, nact, acc0, acc1);
        }
    } else if (type == gx::kT_Q5_0) {
        const __m128i m0f = _mm_set1_epi8(0x0F);
        const __m128i v16 = _mm_set1_epi8(16);
        const int nsb = K >> 5;
        for (int sb = 0; sb < nsb; ++sb) {
            const uint8_t* blk = row + (size_t)sb * 22;
            const __m512 vd = _mm512_set1_ps(_cvtsh_ss(gx::u16_load(blk)));
            const uint32_t qh = gx::u32_load(blk + 2);
            const __m128i qb = _mm_loadu_si128((const __m128i*)(blk + 6));
            const __m128i lo4 = _mm_and_si128(qb, m0f);
            const __m128i hi4 = _mm_and_si128(_mm_srli_epi16(qb, 4), m0f);
            const __m512 w0 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(
                _mm_sub_epi8(_mm_mask_add_epi8(lo4, (__mmask16)(qh & 0xFFFFu), lo4, v16), v16)));
            const __m512 w1 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(
                _mm_sub_epi8(_mm_mask_add_epi8(hi4, (__mmask16)(qh >> 16), hi4, v16), v16)));
            fold_pair_avx512(vd, w0, w1, sb << 5, sb & 1, ax, nact, acc0, acc1);
        }
    } else if (type == gx::kT_Q5_1) {
        const __m128i m0f = _mm_set1_epi8(0x0F);
        const __m128i v16 = _mm_set1_epi8(16);
        const int nsb = K >> 5;
        for (int sb = 0; sb < nsb; ++sb) {
            const uint8_t* blk = row + (size_t)sb * 24;
            if (sb + 6 < nsb) _mm_prefetch((const char*)(blk + 6 * 24), _MM_HINT_NTA);
            const __m512 vd = _mm512_set1_ps(_cvtsh_ss(gx::u16_load(blk)));
            const __m512 vm = _mm512_set1_ps(_cvtsh_ss(gx::u16_load(blk + 2)));
            const uint32_t qh = gx::u32_load(blk + 4);
            const __m128i qb = _mm_loadu_si128((const __m128i*)(blk + 8));
            const __m128i lo4 = _mm_and_si128(qb, m0f);
            const __m128i hi4 = _mm_and_si128(_mm_srli_epi16(qb, 4), m0f);
            const __m128i q0 = _mm_mask_add_epi8(lo4, (__mmask16)(qh & 0xFFFFu), lo4, v16);
            const __m128i q1 = _mm_mask_add_epi8(hi4, (__mmask16)(qh >> 16), hi4, v16);
            const __m512 w0 = _mm512_fmadd_ps(vd, _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(q0)), vm);
            const __m512 w1 = _mm512_fmadd_ps(vd, _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(q1)), vm);
            const int xoff = sb << 5;
            if (sb & 1) {
                for (int a = 0; a < nact; ++a) {
                    const float* xp = ax[a] + xoff;
                    const __m512 sub = _mm512_fmadd_ps(w1, _mm512_loadu_ps(xp + 16),
                                                       _mm512_mul_ps(w0, _mm512_loadu_ps(xp)));
                    acc1[a] = _mm512_add_ps(acc1[a], sub);
                }
            } else {
                for (int a = 0; a < nact; ++a) {
                    const float* xp = ax[a] + xoff;
                    const __m512 sub = _mm512_fmadd_ps(w1, _mm512_loadu_ps(xp + 16),
                                                       _mm512_mul_ps(w0, _mm512_loadu_ps(xp)));
                    acc0[a] = _mm512_add_ps(acc0[a], sub);
                }
            }
        }
    } else if (type == gx::kT_Q8_0) {
        const int nsb = K >> 5;
        for (int sb = 0; sb < nsb; ++sb) {
            const uint8_t* blk = row + (size_t)sb * 34;
            const __m512 vd = _mm512_set1_ps(_cvtsh_ss(gx::u16_load(blk)));
            const __m512 w0 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i*)(blk + 2))));
            const __m512 w1 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i*)(blk + 18))));
            fold_pair_avx512(vd, w0, w1, sb << 5, sb & 1, ax, nact, acc0, acc1);
        }
    } else if (type == gx::kT_Q2_0) {
        const __m512i vsh = _mm512_set_epi32(30, 28, 26, 24, 22, 20, 18, 16, 14, 12, 10, 8, 6, 4, 2, 0);
        const __m512i vm3 = _mm512_set1_epi32(3);
        const __m512i vm1 = _mm512_set1_epi32(1);
        const int nb = K >> 6;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* blk = row + (size_t)b * 18;
            const __m512 vd = _mm512_set1_ps(_cvtsh_ss(gx::u16_load(blk)));
            const uint8_t* qs = blk + 2;
            const __m512 w0 = unpack16_q20_avx512(gx::u32_load(qs + 0), vsh, vm3, vm1);
            const __m512 w1 = unpack16_q20_avx512(gx::u32_load(qs + 4), vsh, vm3, vm1);
            fold_pair_avx512(vd, w0, w1, (b << 6), 0, ax, nact, acc0, acc1);
            const __m512 w2 = unpack16_q20_avx512(gx::u32_load(qs + 8), vsh, vm3, vm1);
            const __m512 w3 = unpack16_q20_avx512(gx::u32_load(qs + 12), vsh, vm3, vm1);
            fold_pair_avx512(vd, w2, w3, (b << 6) + 32, 1, ax, nact, acc0, acc1);
        }
    } else if (type == gx::kT_MXFP4) {
        const __m128i vlut = _mm_setr_epi8(0, 1, 2, 3, 4, 6, 8, 12,
                                           0, -1, -2, -3, -4, -6, -8, -12);
        const __m128i m0f  = _mm_set1_epi8(0x0F);
        const int nsb = K >> 5;
        for (int sb = 0; sb < nsb; ++sb) {
            const uint8_t* blk = row + (size_t)sb * 17;
            if (sb + 6 < nsb) _mm_prefetch((const char*)(blk + 6 * 17), _MM_HINT_NTA);
            const __m512 vd  = _mm512_set1_ps(gx::mxfp4::e8m0_to_fp32_half(blk[0]));
            const __m128i qb = _mm_loadu_si128((const __m128i*)(blk + 1));
            const __m512 w0  = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_shuffle_epi8(vlut, _mm_and_si128(qb, m0f))));
            const __m512 w1  = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_shuffle_epi8(vlut, _mm_and_si128(_mm_srli_epi16(qb, 4), m0f))));
            const int xoff = sb << 5;
            for (int a = 0; a < nact; ++a) {
                const float* xp  = ax[a] + xoff;
                const __m512 sub = _mm512_fmadd_ps(w1, _mm512_loadu_ps(xp + 16),
                                                   _mm512_mul_ps(w0, _mm512_loadu_ps(xp)));
                acc0[a] = _mm512_fmadd_ps(vd, sub, acc0[a]);
            }
        }
        for (int a = 0; a < nact; ++a) out[a] = gx::mxfp4::hsum512_ps_avx512(acc0[a]);
        return;
    } else if (type == gx::kT_Q2_K) {
        const __m512i m3 = _mm512_set1_epi32(3);
        const int nb = K >> 8;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* blk = row + (size_t)b * 84;
            const float d    = _cvtsh_ss(gx::u16_load(blk + 80));
            const float dmin = _cvtsh_ss(gx::u16_load(blk + 82));
            const uint8_t* scales = blk;
            const uint8_t* qs     = blk + 16;
            for (int n = 0; n < 2; ++n) {
                const __m512i q0_raw = _mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i*)(qs + n * 32)));
                const __m512i q1_raw = _mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i*)(qs + n * 32 + 16)));
                for (int jj = 0; jj < 4; ++jj) {
                    const int ib = 4 * n + jj;
                    const int sh = 2 * jj;
                    const uint8_t sc0 = scales[2 * ib];
                    const uint8_t sc1 = scales[2 * ib + 1];
                    const __m512 vdl0 = _mm512_set1_ps(d * (float)(sc0 & 0x0Fu));
                    const __m512 vml0 = _mm512_set1_ps(dmin * (float)(sc0 >> 4));
                    const __m512 vdl1 = _mm512_set1_ps(d * (float)(sc1 & 0x0Fu));
                    const __m512 vml1 = _mm512_set1_ps(dmin * (float)(sc1 >> 4));
                    const __m512 w0 = _mm512_fmsub_ps(vdl0, _mm512_cvtepi32_ps(_mm512_and_si512(_mm512_srli_epi32(q0_raw, sh), m3)), vml0);
                    const __m512 w1 = _mm512_fmsub_ps(vdl1, _mm512_cvtepi32_ps(_mm512_and_si512(_mm512_srli_epi32(q1_raw, sh), m3)), vml1);
                    const int xoff = (b << 8) + (ib << 5);
                    for (int a = 0; a < nact; ++a) {
                        const float* xp = ax[a] + xoff;
                        acc0[a] = _mm512_fmadd_ps(w0, _mm512_loadu_ps(xp), acc0[a]);
                        acc0[a] = _mm512_fmadd_ps(w1, _mm512_loadu_ps(xp + 16), acc0[a]);
                    }
                }
            }
        }
        for (int a = 0; a < nact; ++a) out[a] = gx::mxfp4::hsum512_ps_avx512(acc0[a]);
        return;
    } else if (type == gx::kT_IQ2_XXS) {
        const __m512 z0 = _mm512_setzero_ps();
        const int nb = K >> 8;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* blk = row + (size_t)b * 66;
            const float d = _cvtsh_ss(gx::u16_load(blk));
            for (int ib = 0; ib < 8; ++ib) {
                const uint32_t aux0 = gx::u32_load(blk + 2 + 8 * ib);
                const uint32_t aux1 = gx::u32_load(blk + 6 + 8 * ib);
                const __m512 vdb = _mm512_set1_ps(d * (0.5f + (float)(aux1 >> 28)) * 0.25f);
                const __m128i g01 = _mm_set_epi64x((long long)gxiq::iq2xxs_grid[(aux0 >> 8) & 0xFFu], (long long)gxiq::iq2xxs_grid[aux0 & 0xFFu]);
                const uint16_t sm0 = (uint16_t)gxiq::ksigns_iq2xs[aux1 & 127u] | ((uint16_t)gxiq::ksigns_iq2xs[(aux1 >> 7) & 127u] << 8);
                __m512 w0 = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(g01));
                w0 = _mm512_mul_ps(vdb, _mm512_mask_sub_ps(w0, (__mmask16)sm0, z0, w0));
                const __m128i g23 = _mm_set_epi64x((long long)gxiq::iq2xxs_grid[aux0 >> 24], (long long)gxiq::iq2xxs_grid[(aux0 >> 16) & 0xFFu]);
                const uint16_t sm1 = (uint16_t)gxiq::ksigns_iq2xs[(aux1 >> 14) & 127u] | ((uint16_t)gxiq::ksigns_iq2xs[(aux1 >> 21) & 127u] << 8);
                __m512 w1 = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(g23));
                w1 = _mm512_mul_ps(vdb, _mm512_mask_sub_ps(w1, (__mmask16)sm1, z0, w1));
                const int xoff = (b << 8) + (ib << 5);
                for (int a = 0; a < nact; ++a) {
                    const float* xp = ax[a] + xoff;
                    acc0[a] = _mm512_fmadd_ps(w0, _mm512_loadu_ps(xp), acc0[a]);
                    acc0[a] = _mm512_fmadd_ps(w1, _mm512_loadu_ps(xp + 16), acc0[a]);
                }
            }
        }
        for (int a = 0; a < nact; ++a) out[a] = gx::mxfp4::hsum512_ps_avx512(acc0[a]);
        return;
    } else if (type == gx::kT_IQ2_XS) {
        const __m512 z0 = _mm512_setzero_ps();
        const int nb = K >> 8;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* blk = row + (size_t)b * 74;
            const float d = _cvtsh_ss(gx::u16_load(blk));
            const uint8_t* sc = blk + 66;
            for (int ib = 0; ib < 8; ++ib) {
                const __m512 vd0 = _mm512_set1_ps(d * (0.5f + (float)(sc[ib] & 0x0Fu)) * 0.25f);
                const __m512 vd1 = _mm512_set1_ps(d * (0.5f + (float)(sc[ib] >> 4)) * 0.25f);
                const uint16_t q0 = gx::u16_load(blk + 2 + 2 * (4 * ib + 0));
                const uint16_t q1 = gx::u16_load(blk + 2 + 2 * (4 * ib + 1));
                const uint16_t q2 = gx::u16_load(blk + 2 + 2 * (4 * ib + 2));
                const uint16_t q3 = gx::u16_load(blk + 2 + 2 * (4 * ib + 3));
                const __m128i g01 = _mm_set_epi64x((long long)gxiq::iq2xs_grid[q1 & 511u], (long long)gxiq::iq2xs_grid[q0 & 511u]);
                const uint16_t sm0 = (uint16_t)gxiq::ksigns_iq2xs[q0 >> 9] | ((uint16_t)gxiq::ksigns_iq2xs[q1 >> 9] << 8);
                __m512 w0 = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(g01));
                w0 = _mm512_mul_ps(vd0, _mm512_mask_sub_ps(w0, (__mmask16)sm0, z0, w0));
                const __m128i g23 = _mm_set_epi64x((long long)gxiq::iq2xs_grid[q3 & 511u], (long long)gxiq::iq2xs_grid[q2 & 511u]);
                const uint16_t sm1 = (uint16_t)gxiq::ksigns_iq2xs[q2 >> 9] | ((uint16_t)gxiq::ksigns_iq2xs[q3 >> 9] << 8);
                __m512 w1 = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(g23));
                w1 = _mm512_mul_ps(vd1, _mm512_mask_sub_ps(w1, (__mmask16)sm1, z0, w1));
                const int xoff = (b << 8) + (ib << 5);
                for (int a = 0; a < nact; ++a) {
                    const float* xp = ax[a] + xoff;
                    acc0[a] = _mm512_fmadd_ps(w0, _mm512_loadu_ps(xp), acc0[a]);
                    acc0[a] = _mm512_fmadd_ps(w1, _mm512_loadu_ps(xp + 16), acc0[a]);
                }
            }
        }
        for (int a = 0; a < nact; ++a) out[a] = gx::mxfp4::hsum512_ps_avx512(acc0[a]);
        return;
    } else if (type == gx::kT_IQ1_S) {
        const __m512i vsh = _mm512_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30);
        const __m512i vm3 = _mm512_set1_epi32(3);
        const __m512i vm1 = _mm512_set1_epi32(1);
        const int nb = K >> 8;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* blk = row + (size_t)b * 50;
            const float d = _cvtsh_ss(gx::u16_load(blk));
            const uint8_t* qs = blk + 2;
            const uint8_t* qh = blk + 34;
            for (int ib = 0; ib < 8; ++ib) {
                const uint16_t qhi = gx::u16_load(qh + 2 * ib);
                const __m512 vdl = _mm512_set1_ps(d * (float)(2u * ((qhi >> 12) & 7u) + 1u));
                const __m512 vdt = _mm512_set1_ps((qhi & 0x8000u) ? -0.125f : 0.125f);
                const uint32_t g01 = (uint32_t)gxiq::iq1s_grid16[(uint32_t)qs[4 * ib + 0] | (((uint32_t)(qhi >> 0) & 7u) << 8)] |
                                     ((uint32_t)gxiq::iq1s_grid16[(uint32_t)qs[4 * ib + 1] | (((uint32_t)(qhi >> 3) & 7u) << 8)] << 16);
                const uint32_t g23 = (uint32_t)gxiq::iq1s_grid16[(uint32_t)qs[4 * ib + 2] | (((uint32_t)(qhi >> 6) & 7u) << 8)] |
                                     ((uint32_t)gxiq::iq1s_grid16[(uint32_t)qs[4 * ib + 3] | (((uint32_t)(qhi >> 9) & 7u) << 8)] << 16);
                const __m512 w0 = _mm512_mul_ps(vdl, _mm512_add_ps(unpack16_q20_avx512(g01, vsh, vm3, vm1), vdt));
                const __m512 w1 = _mm512_mul_ps(vdl, _mm512_add_ps(unpack16_q20_avx512(g23, vsh, vm3, vm1), vdt));
                const int xoff = (b << 8) + (ib << 5);
                for (int a = 0; a < nact; ++a) {
                    const float* xp = ax[a] + xoff;
                    acc0[a] = _mm512_fmadd_ps(w0, _mm512_loadu_ps(xp), acc0[a]);
                    acc0[a] = _mm512_fmadd_ps(w1, _mm512_loadu_ps(xp + 16), acc0[a]);
                }
            }
        }
        for (int a = 0; a < nact; ++a) out[a] = gx::mxfp4::hsum512_ps_avx512(acc0[a]);
        return;
    } else {
        dot_row_scalar(row, K, type, ax, nact, out);
        return;
    }

    for (int a = 0; a < nact; ++a) out[a] = _mm512_reduce_add_ps(_mm512_add_ps(acc0[a], acc1[a]));
}

static inline void dot_row_avx512(const uint8_t* __restrict__ row, int K, uint32_t type,
                                  const float* const* ax, int nact, float* out) {
    if (nact == 1) {
        out[0] = cpu_moe_nta_enabled() ? dot_row_avx512_t1<true>(row, K, type, ax[0])
                                       : dot_row_avx512_t1<false>(row, K, type, ax[0]);
    } else {
        dot_row_avx512_n(row, K, type, ax, nact, out);
    }
}
#endif  // __x86_64__

static inline float cpu_moe_eval_act(int act_kind, float act_clamp, float g, float u) {
    if (act_kind == GX_CU_ACT_RELU2_CLAMP) return gx::mxfp4::relu2_tanh_clamp_f32(u, act_clamp);
    if (act_kind == GX_CU_ACT_SWIGLU_CLAMP) return gx::mxfp4::swiglu_clamp_f32(g, u, act_clamp);
    return (g / (1.0f + std::exp(-g))) * u;
}

}  // namespace cpumoe
}  // namespace gx

#if !defined(__HIP_DEVICE_COMPILE__) && defined(__x86_64__)
#include "kernels/cpu_moe_avx2.hpp"
#endif

namespace gx {
namespace cpumoe {
#if !defined(GX_CPU_MOE_HOST_ONLY_DOT_TEST)

// ============================================================================================
// SHARED LOCK-FREE 7800X3D WORKER POOL (serves BOTH GPU 0 and GPU 1 concurrently)
// ============================================================================================
struct LayerMeta {
    const uint8_t* host_base = nullptr;  // plain CPU RAM base for layer L cold experts (anon mode)
    // Stage 3A: zero-copy read-only GGUF mmap bases (0 B anonymous cold-expert RAM)
    bool mmap_mode = false;
    const uint8_t* mmap_g = nullptr;
    const uint8_t* mmap_u = nullptr;
    const uint8_t* mmap_d = nullptr;
    uint16_t mmap_slot_ge[gx::ActiveSpec::kLocExp];
    int64_t stride = 0;
    int64_t ex_gb = 0, ex_ub = 0, ex_db = 0;
    int64_t ex_rbg = 0, ex_rbu = 0, ex_rbd = 0;
    uint32_t ex_gt = 0, ex_ut = 0, ex_dt = 0;
    // §53 + Stage 6.5 4-way tiering:
    //   cu_slot[hs] >= 0   => Tier 2 (4070 Ti CUDA)
    //   nvme_slot[hs] >= 0 => Tier 4 (NVMe HipFile P2P -> XTX VRAM)
    //   otherwise          => Tier 3 (DDR5 AVX-512)
    // cu_slot_by_exp[li] / nvme_slot_by_exp[li]: immutable per-(L, li) slots for det-adapt consistency.
    std::vector<int32_t> cu_slot;
    std::vector<int32_t> nvme_slot;
    std::vector<uint8_t> tier;
    int32_t cu_slot_by_exp[gx::ActiveSpec::kLocExp];
    int32_t nvme_slot_by_exp[gx::ActiveSpec::kLocExp];
    LayerMeta() {
        for (int i = 0; i < gx::ActiveSpec::kLocExp; ++i) {
            cu_slot_by_exp[i] = -1;
            nvme_slot_by_exp[i] = -1;
            mmap_slot_ge[i] = 0u;
        }
    }
    inline const uint8_t* gate_ptr(int hs) const {
        return mmap_mode ? (mmap_g + (int64_t)mmap_slot_ge[hs] * ex_gb)
                         : (host_base + (int64_t)hs * stride);
    }
    inline const uint8_t* up_ptr(int hs) const {
        return mmap_mode ? (mmap_u + (int64_t)mmap_slot_ge[hs] * ex_ub)
                         : (host_base + (int64_t)hs * stride + ex_gb);
    }
    inline const uint8_t* down_ptr(int hs) const {
        return mmap_mode ? (mmap_d + (int64_t)mmap_slot_ge[hs] * ex_db)
                         : (host_base + (int64_t)hs * stride + ex_gb + ex_ub);
    }
};

struct CpuMoePool {
    static constexpr int kRowChunk = 32;
    static constexpr int kGuChunksPerExp = kFfn / kRowChunk;   // 20 (QFN) / 16 (35B) / 128 (NemoChonk)
    static constexpr int kDnChunks       = kMoeIn / kRowChunk; // 80 (QFN) / 64 (35B) / 24 (NemoChonk)

    struct CardCtx {
        CpuMoeRing* ring = nullptr;
        LayerMeta lay[kMaxLayers];
        int nlayers = 0;
        // ABA-free lock-free 2-phase work descriptor:
        //   state = (ep << 2) | phase (phase: 0=idle, 1=gu, 2=down).
        //   gu_head / dn_head are strictly monotonic uint64 counters (never reset!), so any worker
        //   observing a stale epoch sees head >= old_end and does zero work and zero writes.
        alignas(64) std::atomic<uint64_t> state{0};
        alignas(64) std::atomic<uint32_t> claimed_ep{0};
        alignas(64) std::atomic<uint32_t> cu_submit_ep{0};
        int      cu_submit_rc = 0;
        alignas(64) std::atomic<uint32_t> t4_submit_ep{0};
        int      t4_submit_rc = 0;
        alignas(64) std::atomic<uint64_t> gu_head{0};
        alignas(64) std::atomic<uint64_t> gu_done{0};
        alignas(64) std::atomic<uint64_t> dn_head{0};
        alignas(64) std::atomic<uint64_t> dn_done{0};
        uint64_t gu_base = 0, gu_end = 0;
        uint64_t dn_base = 0, dn_end = 0;
        uint32_t cur_ep = 0;
        uint32_t cur_L = 0;
        uint32_t cur_T = 0;
        uint32_t cur_ncold = 0;
        uint32_t cur_slot = 0;
        // §53 + Stage 6.5 hybrid Tier-2 CUDA + Tier-3 DDR5 + Tier-4 NVMe P2P/Path-2 partitioning
        bool     cur_has_cu = false;
        bool     cur_has_t3 = false;
        bool     cur_has_t4 = false;
        bool     cur_has_p1 = false;
        bool     cur_t4_async = false;
        bool     cur_t4_exact = false;
        bool     cur_cpu_slot_fold = false;
        uint32_t cur_ncpu = 0;
        uint32_t cur_np2 = 0;
        uint32_t cur_t4_cpu = 0;
        int32_t  cpu_u_map[kMaxCold];
        uint8_t  u_is_cu[kMaxCold];
        uint8_t  u_is_t4[kMaxCold];  // 0 = not T4, 1 = Path-1 HipFile P2P GPU, 2 = Path-2/Tier-3.5 CPU
        uint8_t  u_rp1[kMaxCold][kMaxT];
        const uint8_t* p2_g[kMaxCold];
        const uint8_t* p2_u[kMaxCold];
        const uint8_t* p2_d[kMaxCold];
        int32_t  p2_b_slot[kMaxCold];
        // SwiGLU / ReLU^2 intermediate hbuf[u][t][kFfn], lazily heap-allocated on start() to avoid
        // 84 MiB static BSS on kFfn=4096 specs (NemoChonk) when CpuMoePool is unused.
        static constexpr size_t kHbufElems = (size_t)kMaxCold * (size_t)kMaxT * (size_t)kFfn;
        float* hbuf_raw = nullptr;
        alignas(64) float t4_cpu_out[kMaxT][kMoeIn];
        inline float* hbuf_ptr(uint32_t u, int t) noexcept {
            return hbuf_raw + ((size_t)u * (size_t)kMaxT + (size_t)t) * (size_t)kFfn;
        }
        inline const float* hbuf_ptr(uint32_t u, int t) const noexcept {
            return hbuf_raw + ((size_t)u * (size_t)kMaxT + (size_t)t) * (size_t)kFfn;
        }
        bool ensure_hbuf() {
            if (hbuf_raw) return true;
            const size_t bytes = ((kHbufElems * sizeof(float) + 63ull) & ~63ull);
            void* p = nullptr;
            if (posix_memalign(&p, 64, bytes) != 0 || !p) return false;
            std::memset(p, 0, bytes);
            hbuf_raw = static_cast<float*>(p);
            return true;
        }
        void free_hbuf() {
            if (hbuf_raw) { std::free(hbuf_raw); hbuf_raw = nullptr; }
        }
        // Telemetry
        std::atomic<uint64_t> req_calls{0};
        std::atomic<uint64_t> cold_experts{0};
        std::atomic<uint64_t> total_ns{0};
        uint64_t t_start_ns = 0;
    };

    static inline bool claim_monotonic(std::atomic<uint64_t>& head, uint64_t end, uint64_t& out) {
        uint64_t c = head.load(std::memory_order_relaxed);
        while (c < end) {
            if (head.compare_exchange_weak(c, c + 1ull, std::memory_order_acq_rel,
                                           std::memory_order_relaxed)) {
                out = c;
                return true;
            }
        }
        return false;
    }

    CardCtx card[2];
    std::atomic<bool> stop{false};
    std::vector<std::thread> workers;
    bool use_avx512 = false;
    bool use_avx2 = false;
    int nthreads = 0;
    gx::cumoe::CuMoeBridge* cu_bridge = nullptr;
    gx::nvmemoe::NvmeMoeBridge* nvme_bridge = nullptr;
    std::atomic<uint64_t> cu_hits{0};
    std::atomic<uint64_t> cpu_fallbacks{0};
    std::atomic<bool> cu_err_logged{false};
    std::atomic<bool> t4_err_logged{false};
    gx::v03_moe::LookaheadRuntime<CpuMoePool>* v03_rt = nullptr;

    static inline uint64_t now_ns() {
        struct timespec ts;
        clock_gettime(CLOCK_MONOTONIC_RAW, &ts);
        return (uint64_t)ts.tv_sec * 1000000000ull + (uint64_t)ts.tv_nsec;
    }

    inline void eval_dot(const uint8_t* row, int K, uint32_t type,
                         const float* const* ax, int nact, float* out) const {
#if defined(__x86_64__)
        if (use_avx512) {
            dot_row_avx512(row, K, type, ax, nact, out);
            return;
        }
        if (use_avx2) {
            dot_row_avx2(row, K, type, ax, nact, out);
            return;
        }
#endif
        dot_row_scalar(row, K, type, ax, nact, out);
    }

    static inline float silu_h(float x) { return x / (1.0f + std::exp(-x)); }

    static inline float eval_act_h(int act_kind, float act_clamp, float g, float u) {
        if (act_kind == GX_CU_ACT_RELU2_CLAMP) return gx::mxfp4::relu2_tanh_clamp_f32(u, act_clamp);
        if (act_kind == GX_CU_ACT_SWIGLU_CLAMP) return gx::mxfp4::swiglu_clamp_f32(g, u, act_clamp);
        return silu_h(g) * u;
    }

    void run_gu_chunk(int r, uint32_t chunk, uint32_t ep, uint64_t gu_end) {
        CardCtx& C = card[r];
        const uint32_t cu_idx = chunk / kGuChunksPerExp;
        const uint32_t u = (C.cur_has_cu || C.cur_has_t4) ? (uint32_t)C.cpu_u_map[cu_idx] : cu_idx;
        const int r0 = (int)(chunk % kGuChunksPerExp) * kRowChunk;
        const LayerMeta& M = C.lay[C.cur_L];
        const CpuMoeRing* R = C.ring;
        const int hs = R->cold_host_slot[u];
        const bool is_p2 = (C.cur_has_t4 && C.u_is_t4[u] == 2u && C.p2_u[u] != nullptr);
        if (v03_rt && !is_p2 && M.mmap_mode) v03_rt->mark_warm(r, (int)C.cur_L, hs);
        const bool non_gated = (M.ex_gb <= 0 || gx::ActiveSpec::kRelu2ClampLimit > 0.0f);
        const float swiglu_lim = gx::ActiveSpec::kSwiGluLimit;
        const float relu2_lim  = gx::ActiveSpec::kRelu2ClampLimit;
        const uint8_t* ex_g = non_gated ? nullptr : (is_p2 ? C.p2_g[u] : M.gate_ptr(hs));
        const uint8_t* ex_u = is_p2 ? C.p2_u[u] : M.up_ptr(hs);
        const uint32_t mask = R->cold_mask[u];
        const float* ax[kMaxT];
        int at[kMaxT];
        int nact = 0;
        const uint32_t mslot = C.cur_slot & 1u;
        for (uint32_t t = 0; t < C.cur_T; ++t) {
            if ((mask >> t) & 1u) { ax[nact] = R->mixed_buf[mslot][t]; at[nact] = (int)t; ++nact; }
        }
        if (nact > 0) {
            if (non_gated) {
                float au[kMaxT];
                for (int row = r0; row < r0 + kRowChunk; ++row) {
                    eval_dot(ex_u + (int64_t)row * M.ex_rbu, kMoeIn, M.ex_ut, ax, nact, au);
                    for (int a = 0; a < nact; ++a)
                        C.hbuf_ptr(u, at[a])[row] = gx::mxfp4::relu2_tanh_clamp_f32(au[a], relu2_lim);
                }
            } else if (is_p2 && C.cur_t4_exact) {
                float ag[kMaxT], au[kMaxT];
                for (int row = r0; row < r0 + kRowChunk; ++row) {
                    gx::nvmemoe::dot_row_t4_exact(ex_g + (int64_t)row * M.ex_rbg, kMoeIn, M.ex_gt, ax, nact, ag);
                    gx::nvmemoe::dot_row_t4_exact(ex_u + (int64_t)row * M.ex_rbu, kMoeIn, M.ex_ut, ax, nact, au);
                    for (int a = 0; a < nact; ++a)
                        C.hbuf_ptr(u, at[a])[row] = (swiglu_lim > 0.0f)
                            ? gx::mxfp4::swiglu_clamp_f32(ag[a], au[a], swiglu_lim)
                            : (gx::nvmemoe::t4_silu_ieee(ag[a]) * au[a]);
                }
            } else
#if defined(__x86_64__)
            // §50.4 Phase B.2 + v0.3.0 UD3.5: IQ3_S/Q5_K/Q6_K 2row omitted (Zen 4 ZMM register pressure
            // proved +6..+21% slower vs 1row); Q8_0 2row added (-6.8% GU / -36.8% DN, 0-ULP exact).
            if (use_avx512 && nact == 1 && M.ex_gt == M.ex_ut &&
                (M.ex_gt == gx::kT_IQ2_S || M.ex_gt == gx::kT_IQ3_XXS ||
                 M.ex_gt == gx::kT_IQ4_NL || M.ex_gt == gx::kT_Q4_K ||
                 M.ex_gt == gx::kT_Q8_0)) {
                const float* x0 = ax[0];
                float* dst = C.hbuf_ptr(u, at[0]);
                const bool nta = cpu_moe_nta_enabled();
                for (int row = r0; row < r0 + kRowChunk; ++row) {
                    float g0 = 0.0f, u0 = 0.0f;
                    const uint8_t* pg = ex_g + (int64_t)row * M.ex_rbg;
                    const uint8_t* pu = ex_u + (int64_t)row * M.ex_rbu;
                    if (M.ex_gt == gx::kT_IQ2_S) {
                        if (nta) dot_2row_iq2s_avx512_t1<true>(pg, pu, kMoeIn, x0, g0, u0);
                        else     dot_2row_iq2s_avx512_t1<false>(pg, pu, kMoeIn, x0, g0, u0);
                    } else if (M.ex_gt == gx::kT_IQ3_XXS) {
                        if (nta) dot_2row_iq3xxs_avx512_t1<true>(pg, pu, kMoeIn, x0, g0, u0);
                        else     dot_2row_iq3xxs_avx512_t1<false>(pg, pu, kMoeIn, x0, g0, u0);
                    } else if (M.ex_gt == gx::kT_Q4_K) {
                        if (nta) dot_2row_q4_k_avx512_t1<true>(pg, pu, kMoeIn, x0, g0, u0);
                        else     dot_2row_q4_k_avx512_t1<false>(pg, pu, kMoeIn, x0, g0, u0);
                    } else if (M.ex_gt == gx::kT_Q8_0) {
                        if (nta) dot_2row_q8_0_avx512_t1<true>(pg, pu, kMoeIn, x0, g0, u0);
                        else     dot_2row_q8_0_avx512_t1<false>(pg, pu, kMoeIn, x0, g0, u0);
                    } else {
                        if (nta) dot_2row_iq4nl_avx512_t1<true>(pg, pu, kMoeIn, x0, g0, u0);
                        else     dot_2row_iq4nl_avx512_t1<false>(pg, pu, kMoeIn, x0, g0, u0);
                    }
                    dst[row] = (swiglu_lim > 0.0f) ? gx::mxfp4::swiglu_clamp_f32(g0, u0, swiglu_lim) : (silu_h(g0) * u0);
                }
            } else
#endif
            {
                float ag[kMaxT], au[kMaxT];
                for (int row = r0; row < r0 + kRowChunk; ++row) {
                    eval_dot(ex_g + (int64_t)row * M.ex_rbg, kMoeIn, M.ex_gt, ax, nact, ag);
                    eval_dot(ex_u + (int64_t)row * M.ex_rbu, kMoeIn, M.ex_ut, ax, nact, au);
                    for (int a = 0; a < nact; ++a)
                        C.hbuf_ptr(u, at[a])[row] = (swiglu_lim > 0.0f)
                            ? gx::mxfp4::swiglu_clamp_f32(ag[a], au[a], swiglu_lim)
                            : (silu_h(ag[a]) * au[a]);
                }
            }
        }
        if (C.gu_done.fetch_add(1ull, std::memory_order_acq_rel) + 1ull == gu_end) {
            C.state.store(((uint64_t)ep << 2) | 2ull, std::memory_order_release);
        }
    }

    void run_dn_chunk(int r, uint32_t chunk, uint32_t ep, uint64_t dn_end) {
        CardCtx& C = card[r];
        const int r0 = (int)chunk * kRowChunk;
        const LayerMeta& M = C.lay[C.cur_L];
        CpuMoeRing* R = C.ring;
        const uint32_t ncold = C.cur_ncold;
        const uint32_t T = C.cur_T;

        float acc[kMaxT][kRowChunk];
        for (uint32_t t = 0; t < T; ++t)
            for (int i = 0; i < kRowChunk; ++i) acc[t][i] = 0.0f;

        // §50.4 Phase B.3: u-outer / i-inner sequential DRAM streaming!
        // Streams all kRowChunk=32 contiguous rows per cold expert sequentially (eliminating ncold-way
        // DRAM row-buffer thrashing & 16x redundant mask decoding), then Pass B accumulates in exact
        // R->cold_by_slot[t][j] top-k order (0-ULP bit-exact to T=1!).
        alignas(64) float dotv[kMaxCold][kMaxT][kRowChunk];
#if defined(__x86_64__)
        const bool nta = cpu_moe_nta_enabled();
        const bool can_2row_dn = use_avx512 &&
                                 (M.ex_dt == gx::kT_IQ4_NL || M.ex_dt == gx::kT_Q2_0 ||
                                  M.ex_dt == gx::kT_Q5_1   || M.ex_dt == gx::kT_Q8_0);
#endif
        for (uint32_t u = 0; u < ncold; ++u) {
            if (C.cur_has_cu && C.u_is_cu[u]) continue;
            if (C.cur_has_t4 && C.u_is_t4[u] == 1u) continue;
            const uint32_t mask = R->cold_mask[u];
            const float* ax[kMaxT];
            float aw[kMaxT];
            int at[kMaxT];
            int nact = 0;
            for (uint32_t t = 0; t < T; ++t) {
                if ((mask >> t) & 1u) {
                    ax[nact] = C.hbuf_ptr(u, (int)t);
                    aw[nact] = R->cold_w[u][t];
                    at[nact] = (int)t;
                    ++nact;
                }
            }
            if (nact == 0) continue;
            const bool is_p2 = (C.cur_has_t4 && C.u_is_t4[u] == 2u && C.p2_d[u] != nullptr);
            const uint8_t* ex_dn = is_p2 ? C.p2_d[u] : M.down_ptr(R->cold_host_slot[u]);
            if (is_p2 && C.cur_t4_exact) {
                float* cso = (C.cur_cpu_slot_fold && R->t4_ring) ? R->t4_ring->cpu_slot_out : nullptr;
                for (int i = 0; i < kRowChunk; ++i) {
                    float dv[kMaxT];
                    gx::nvmemoe::dot_row_t4_exact(ex_dn + (int64_t)(r0 + i) * M.ex_rbd, kFfn, M.ex_dt, ax, nact, dv);
                    if (cso) {
                        for (int a = 0; a < nact; ++a) {
                            const int t = at[a];
                            const int j = (int)C.u_rp1[u][t] - 1;
                            if (j >= 0 && j < kTopK) {
                                cso[((size_t)t * kTopK + (size_t)j) * kMoeIn + (size_t)(r0 + i)] = dv[a];
                            }
                        }
                    } else {
                        for (int a = 0; a < nact; ++a) dotv[u][at[a]][i] = dv[a];
                    }
                }
                continue;
            }
#if defined(__x86_64__)
            if (can_2row_dn && nact == 1) {
                const int t0 = at[0];
                const float w0 = aw[0];
                const float* x0 = ax[0];
                float* du = dotv[u][t0];
                for (int i = 0; i < kRowChunk; i += 2) {
                    const uint8_t* p0 = ex_dn + (int64_t)(r0 + i) * M.ex_rbd;
                    const uint8_t* p1 = p0 + M.ex_rbd;
                    float v0 = 0.0f, v1 = 0.0f;
                    if (M.ex_dt == gx::kT_IQ4_NL) {
                        if (nta) dot_2row_iq4nl_avx512_t1<true>(p0, p1, kFfn, x0, v0, v1);
                        else     dot_2row_iq4nl_avx512_t1<false>(p0, p1, kFfn, x0, v0, v1);
                    } else if (M.ex_dt == gx::kT_Q5_1) {
                        if (nta) dot_2row_q5_1_avx512_t1<true>(p0, p1, kFfn, x0, v0, v1);
                        else     dot_2row_q5_1_avx512_t1<false>(p0, p1, kFfn, x0, v0, v1);
                    } else if (M.ex_dt == gx::kT_Q8_0) {
                        if (nta) dot_2row_q8_0_avx512_t1<true>(p0, p1, kFfn, x0, v0, v1);
                        else     dot_2row_q8_0_avx512_t1<false>(p0, p1, kFfn, x0, v0, v1);
                    } else {
                        if (nta) dot_2row_q20_avx512_t1<true>(p0, p1, kFfn, x0, v0, v1);
                        else     dot_2row_q20_avx512_t1<false>(p0, p1, kFfn, x0, v0, v1);
                    }
                    du[i]     = w0 * v0;
                    du[i + 1] = w0 * v1;
                }
                continue;
            }
#endif
            for (int i = 0; i < kRowChunk; ++i) {
                float dv[kMaxT];
                eval_dot(ex_dn + (int64_t)(r0 + i) * M.ex_rbd, kFfn, M.ex_dt, ax, nact, dv);
                for (int a = 0; a < nact; ++a) {
                    dotv[u][at[a]][i] = aw[a] * dv[a];
                }
            }
        }
        if (C.cur_t4_exact) {
            const bool write_cold_out = (C.cur_has_t3 || C.cur_has_cu || !C.cur_has_p1);
            for (uint32_t t = 0; t < T; ++t) {
                float* dst = R->cold_out[t] + r0;
                if (C.cur_has_t3) {
                    for (int j = 0; j < kTopK; ++j) {
                        const int16_t u = R->cold_by_slot[t][j];
                        if (u < (int16_t)0) continue;
                        if (C.cur_has_cu && C.u_is_cu[(int)u]) continue;
                        if (C.cur_has_t4 && C.u_is_t4[(int)u] != 0u) continue;
                        const float* src = dotv[(int)u][t];
                        for (int i = 0; i < kRowChunk; ++i) acc[t][i] += src[i];
                    }
                }
                if (!C.cur_cpu_slot_fold && C.cur_t4_cpu > 0u) {
                    float t4a[kRowChunk];
                    for (int i = 0; i < kRowChunk; ++i) t4a[i] = 0.0f;
                    for (int j = 0; j < kTopK; ++j) {
                        const int16_t u = R->cold_by_slot[t][j];
                        if (u < (int16_t)0) continue;
                        if (!(C.cur_has_t4 && C.u_is_t4[(int)u] == 2u && C.p2_d[(int)u] != nullptr)) continue;
                        const float w = R->cold_w[(int)u][t];
                        const float* src = dotv[(int)u][t];
                        for (int i = 0; i < kRowChunk; ++i) t4a[i] = std::fmaf(w, src[i], t4a[i]);
                    }
                    if (C.cur_has_cu) {
                        for (int i = 0; i < kRowChunk; ++i) {
                            dst[i] = acc[t][i];
                            C.t4_cpu_out[t][r0 + i] = t4a[i];
                        }
                    } else if (C.cur_has_t3) {
                        for (int i = 0; i < kRowChunk; ++i) dst[i] = acc[t][i] + t4a[i];
                    } else {
                        for (int i = 0; i < kRowChunk; ++i) dst[i] = t4a[i];
                    }
                } else if (write_cold_out) {
                    for (int i = 0; i < kRowChunk; ++i) dst[i] = acc[t][i];
                }
            }
        } else {
            for (uint32_t t = 0; t < T; ++t) {
                float* dst = R->cold_out[t] + r0;
                for (int j = 0; j < kTopK; ++j) {
                    const int16_t u = R->cold_by_slot[t][j];
                    if (u < (int16_t)0) continue;
                    if (C.cur_has_cu && C.u_is_cu[(int)u]) continue;
                    if (C.cur_has_t4 && C.u_is_t4[(int)u] == 1u) continue;
                    const float* src = dotv[(int)u][t];
                    for (int i = 0; i < kRowChunk; ++i) acc[t][i] += src[i];
                }
                for (int i = 0; i < kRowChunk; ++i) dst[i] = acc[t][i];
            }
        }
        if (v03_rt && C.cur_has_cu) v03_rt->on_dn_chunk_done(r, ep, chunk, r0, kRowChunk, T, R->cold_out[0]);
        if (C.dn_done.fetch_add(1ull, std::memory_order_acq_rel) + 1ull == dn_end) {
            const bool v03_t2_done = (v03_rt && C.cur_has_cu && cu_bridge && cu_bridge->enabled() &&
                                      v03_rt->finish_tier2_fold(r, ep, T, R->cold_out[0], cu_err_logged));
            if (!v03_t2_done && C.cur_has_cu && cu_bridge && cu_bridge->enabled()) {
                while (C.cu_submit_ep.load(std::memory_order_acquire) != ep) {
#if defined(__x86_64__)
                    _mm_pause();
#endif
                }
                if (C.cu_submit_rc == 0) {
                    (void)cu_bridge->wait(r, (int)C.cur_T, R->cold_out[0], kMoeIn, /*accumulate=*/1);
                } else if (!cu_err_logged.exchange(true, std::memory_order_relaxed)) {
                    std::fprintf(stderr, "!! [cuda-moe] submit_async failed (rc=%d, card=%d, L=%u, T=%u); skipping stale wait\n",
                                 C.cu_submit_rc, r, C.cur_L, C.cur_T);
                }
            }
            if (C.cur_t4_exact && !C.cur_cpu_slot_fold && C.cur_has_cu && C.cur_t4_cpu > 0u) {
                for (uint32_t tk = 0; tk < C.cur_T; ++tk) {
                    float* dst = R->cold_out[tk];
                    const float* src = C.t4_cpu_out[tk];
                    for (int i = 0; i < kMoeIn; ++i) dst[i] += src[i];
                }
            }
            if (C.cur_has_p1 && nvme_bridge && nvme_bridge->enabled()) {
                while (C.t4_submit_ep.load(std::memory_order_acquire) != ep) {
#if defined(__x86_64__)
                    _mm_pause();
#endif
                }
                if (C.cur_t4_async && C.t4_submit_rc == 0) {
                    C.t4_submit_rc = nvme_bridge->wait_p2p(r);
                }
                if (C.t4_submit_rc != 0) {
                    if (!t4_err_logged.exchange(true, std::memory_order_relaxed)) {
                        std::fprintf(stderr, "!! [nvme-moe] %s failed (rc=%d, card=%d, L=%u, T=%u)\n",
                                     C.cur_t4_async ? "wait_p2p" : "stage_p2p_sync",
                                     C.t4_submit_rc, r, C.cur_L, C.cur_T);
                    }
                    if (C.cur_t4_exact && !C.cur_has_t3 && !C.cur_has_cu &&
                        (C.cur_t4_cpu == 0u || C.cur_cpu_slot_fold)) {
                        for (uint32_t tk = 0; tk < C.cur_T; ++tk)
                            std::memset(R->cold_out[tk], 0, (size_t)kMoeIn * sizeof(float));
                    }
                }
            }
            if ((C.cur_np2 > 0u || C.cur_t4_cpu > 0u) && nvme_bridge && nvme_bridge->enabled()) {
                for (uint32_t u = 0; u < C.cur_ncold; ++u) {
                    if (C.u_is_t4[u] == 2u) {
                        if (C.p2_b_slot[u] >= 0) nvme_bridge->release_path2_slot(r, C.p2_b_slot[u]);
                        C.p2_b_slot[u] = -1;
                        C.p2_g[u] = C.p2_u[u] = C.p2_d[u] = nullptr;
                    }
                }
                C.cur_np2 = 0u;
                C.cur_t4_cpu = 0u;
            }
            C.total_ns.fetch_add(now_ns() - C.t_start_ns, std::memory_order_relaxed);
            C.state.store(((uint64_t)ep << 2) | 0ull, std::memory_order_release);
            __atomic_store_n(&R->ack_epoch, ep, __ATOMIC_RELEASE);
        }
    }

    // §45.8c + §52.2: one CPU per PHYSICAL core, honoring --cpu-moe-skip-core0 / GX_CPU_MOE_SKIP_CORE0
    // and explicit GX_CPU_MOE_CORES overrides.
    std::vector<int> pin_cpus;

    static const std::vector<int>& phys_core_cpus() {
        return gx::host_phys_core_cpus();
    }
    static bool cpu_no_pin() {
        static const bool v = []() {
            const char* e = std::getenv("GX_CPU_NO_PIN");
            return (e && e[0] == '1');
        }();
        return v;
    }

    void worker_loop(int tid) {
#if defined(__x86_64__)
        cpu_set_t cs;
        CPU_ZERO(&cs);
        if (!cpu_no_pin()) {
            const std::vector<int>& cpus = pin_cpus.empty() ? phys_core_cpus() : pin_cpus;
            if (!cpus.empty()) {
                CPU_SET(cpus[(size_t)tid % cpus.size()], &cs);
                (void)pthread_setaffinity_np(pthread_self(), sizeof(cs), &cs);
            }
        }
#else
        (void)tid;
#endif
        int idle = 0;
        const bool bal = cpu_moe_bal_enabled();
        const int r0 = bal ? (tid & 1) : 0;
        while (!stop.load(std::memory_order_relaxed)) {
            bool did = false;
            for (int rk = 0; rk < 2; ++rk) {
                const int r = r0 ^ rk;
                CardCtx& C = card[r];
                CpuMoeRing* R = C.ring;
                if (!R) continue;
                const uint64_t st = C.state.load(std::memory_order_acquire);
                const uint32_t ph = (uint32_t)(st & 3ull);
                const uint32_t ep = (uint32_t)(st >> 2);
                if (ph == 0u) {
                    const uint32_t req = __atomic_load_n(&R->req_epoch, __ATOMIC_ACQUIRE);
                    uint32_t prev = C.claimed_ep.load(std::memory_order_relaxed);
                    if (req > prev &&
                        C.claimed_ep.compare_exchange_strong(prev, req, std::memory_order_acq_rel)) {
                        C.t_start_ns = now_ns();
                        C.cur_ep = req;
                        C.cur_L = R->req_layer;
                        C.cur_T = R->req_T;
                        C.cur_ncold = R->req_ncold;
                        C.cur_slot = R->req_slot & 1u;
                        if (v03_rt) v03_rt->on_layer_active(r, C.cur_L, nvme_bridge);
                        C.req_calls.fetch_add(1ull, std::memory_order_relaxed);
                        C.cold_experts.fetch_add((uint64_t)C.cur_ncold, std::memory_order_relaxed);
                        if (C.cur_ncold == 0u || C.cur_L >= (uint32_t)C.nlayers ||
                            C.cur_T == 0u || C.cur_T > kMaxT) {
                            if (R->t4_ring) R->t4_ring->n4 = 0u;
                            C.state.store(((uint64_t)req << 2) | 0ull, std::memory_order_release);
                            __atomic_store_n(&R->ack_epoch, req, __ATOMIC_RELEASE);
                        } else {
                            // §53 + Stage 6.5: Partition cold tasks into Tier-2 CUDA, Tier-3 DDR5, and Tier-4 NVMe P2P.
                            C.cur_has_cu = false;
                            C.cur_has_t3 = false;
                            C.cur_has_t4 = false;
                            C.cur_has_p1 = false;
                            C.cur_t4_async = false;
                            C.cur_t4_exact = false;
                            C.cur_cpu_slot_fold = false;
                            C.cur_ncpu   = C.cur_ncold;
                            C.cur_np2    = 0u;
                            C.cur_t4_cpu = 0u;
                            const bool have_cu = (cu_bridge && cu_bridge->enabled());
                            const bool have_t4 = (nvme_bridge && nvme_bridge->enabled());
                            GxCuTask cu_tasks[kMaxCold];
                            gx::nvmemoe::T4TaskReq t4_p1_tasks[gx::nvmemoe::kMaxT4Slots];
                            int n_cu = 0;
                            int n_p1 = 0;
                            int n_p2 = 0;
                            uint32_t t4_ring_flags = 0u;
                            bool t4_overwrite_cold = false;
                            bool p1_already_submitted = false;
                            if (have_cu || have_t4) {
                                const LayerMeta& M = C.lay[C.cur_L];
                                for (uint32_t u = 0; u < C.cur_ncold; ++u) {
                                    C.u_is_cu[u] = 0u;
                                    C.u_is_t4[u] = 0u;
                                    C.p2_b_slot[u] = -1;
                                    C.p2_g[u] = C.p2_u[u] = C.p2_d[u] = nullptr;
                                    for (uint32_t tk = 0; tk < C.cur_T; ++tk) C.u_rp1[u][tk] = 0u;
                                }
                                for (uint32_t tk = 0; tk < C.cur_T; ++tk) {
                                    for (int j = 0; j < kTopK && j < GX_CU_MAX_RANKS; ++j) {
                                        const int16_t ui = R->cold_by_slot[tk][j];
                                        if (ui >= (int16_t)0 && (uint32_t)ui < C.cur_ncold) {
                                            C.u_rp1[(uint32_t)ui][tk] = (uint8_t)(j + 1);
                                        }
                                    }
                                }
                                uint32_t t4_raw_u[kMaxCold];
                                int32_t  t4_raw_slot[kMaxCold];
                                int      n_t4_raw = 0;
                                uint32_t n_cpu = 0;
                                uint32_t n_t3_only = 0;
                                for (uint32_t u = 0; u < C.cur_ncold; ++u) {
                                    const int32_t hs = R->cold_host_slot[u];
                                    const int32_t cs = (have_cu && hs >= 0 && (size_t)hs < M.cu_slot.size())
                                                           ? M.cu_slot[(size_t)hs] : -1;
                                    if (cs >= 0) {
                                        C.u_is_cu[u] = 1u;
                                        GxCuTask& t = cu_tasks[n_cu++];
                                        t.cu_slot = cs;
                                        t.tok_mask = R->cold_mask[u];
                                        for (uint32_t tk = 0; tk < C.cur_T; ++tk) {
                                            t.weights[tk] = R->cold_w[u][tk];
                                            t.rank_plus1[tk] = C.u_rp1[u][tk];
                                        }
                                        for (uint32_t tk = C.cur_T; tk < GX_CU_MAX_T; ++tk) {
                                            t.weights[tk] = 0.0f;
                                            t.rank_plus1[tk] = 0u;
                                        }
                                        continue;
                                    }
                                    const int32_t ns = (have_t4 && hs >= 0 && (size_t)hs < M.nvme_slot.size())
                                                           ? M.nvme_slot[(size_t)hs] : -1;
                                    if (ns >= 0) {
                                        t4_raw_u[n_t4_raw] = u;
                                        t4_raw_slot[n_t4_raw] = ns;
                                        ++n_t4_raw;
                                    } else {
                                        C.cpu_u_map[n_cpu++] = (int32_t)u;
                                        ++n_t3_only;
                                    }
                                }

                                // Split Tier-4 misses into Path-1 (HipFile P2P -> XTX VRAM),
                                // NV-W2 Tier-3.5 plain-anon hot ring (0 B GPU-pinned), and
                                // NV-W3 HybriMoE dynamic Path-2 io_uring -> exact CPU fold.
                                if (n_t4_raw > 0) {
                                    const bool p2p_ok = nvme_bridge->card[r].p2p_active;
                                    const int cap = p2p_ok ? (int)nvme_bridge->card[r].slot_cap : 0;
                                    const bool use_nvw2 = gx::nvmemoe::nvw2_enabled();
                                    const bool use_nvw3 = gx::nvmemoe::nvw3_enabled();
                                    auto emit_p1 = [&](uint32_t u, int32_t ns) {
                                        C.u_is_t4[u] = 1u;
                                        auto& tr = t4_p1_tasks[n_p1++];
                                        tr.nvme_slot = ns;
                                        tr.orig_u    = u;
                                        tr.tok_mask  = R->cold_mask[u];
                                        for (uint32_t tk = 0; tk < C.cur_T; ++tk) {
                                            tr.w[tk] = R->cold_w[u][tk];
                                            tr.rank_plus1[tk] = C.u_rp1[u][tk];
                                        }
                                        for (uint32_t tk = C.cur_T; tk < (uint32_t)kMaxT; ++tk) {
                                            tr.w[tk] = 0.0f;
                                            tr.rank_plus1[tk] = 0u;
                                        }
                                    };
                                    int32_t p2_slots[kMaxCold];
                                    uint32_t p2_u_list[kMaxCold];
                                    int n_uncached_miss = 0;
                                    if (use_nvw2 || use_nvw3) {
                                        if (use_nvw2) nvme_bridge->begin_t35_layer(r);
                                        C.cur_t4_exact = true;
                                        t4_ring_flags |= gx::nvmemoe::kT4FlagIeeeSilu;
                                        int miss_idx[kMaxCold];
                                        int n_miss = 0;
                                        // Pass 1: Bind MTYPE_UC VRAM cache hits (0 B NVMe) and Tier-3.5 hits (0 B NVMe).
                                        for (int i = 0; i < n_t4_raw; ++i) {
                                            const uint32_t u = t4_raw_u[i];
                                            const int32_t ns = t4_raw_slot[i];
                                            if (use_nvw2 && p2p_ok && n_p1 < cap &&
                                                nvme_bridge->has_vram_cache_hit(r, ns)) {
                                                emit_p1(u, ns);
                                                continue;
                                            }
                                            if (use_nvw2) {
                                                const uint8_t *og = nullptr, *ou = nullptr, *od = nullptr;
                                                if (nvme_bridge->try_serve_t35_hit(r, ns, og, ou, od)) {
                                                    C.u_is_t4[u]   = 2u;
                                                    C.p2_g[u]      = og;
                                                    C.p2_u[u]      = ou;
                                                    C.p2_d[u]      = od;
                                                    C.p2_b_slot[u] = -2;
                                                    C.cpu_u_map[n_cpu++] = (int32_t)u;
                                                    ++C.cur_t4_cpu;
                                                    continue;
                                                }
                                            }
                                            miss_idx[n_miss++] = i;
                                        }
                                        n_uncached_miss = n_miss;
                                        // Pass 2: Sort uncached misses by popcount descending (deterministic nvme_slot tie-break).
                                        std::stable_sort(miss_idx, miss_idx + n_miss, [&](int a, int b) {
                                            const int pa = __builtin_popcount(R->cold_mask[t4_raw_u[a]]);
                                            const int pb = __builtin_popcount(R->cold_mask[t4_raw_u[b]]);
                                            if (pa != pb) return pa > pb;
                                            return t4_raw_slot[a] < t4_raw_slot[b];
                                        });
                                        int want_p1_miss = p2p_ok ? std::max(0, cap - n_p1) : 0;
                                        if (use_nvw3 && n_miss > 0) {
                                            auto& rt = nvme_bridge->card[r].router;
                                            rt.set_kv_nvme_pressure(gx::nvme::shared_nvme_arbiter().kv_bw_share());
                                            gx::nvme_router::LayerDemand ld{};
                                            ld.layer             = (int)C.cur_L;
                                            ld.T                 = (int)C.cur_T;
                                            ld.quant_type        = M.ex_gt;
                                            ld.expert_bytes      = nvme_bridge->card[r].slot_stride;
                                            ld.n_t2              = n_cu;
                                            ld.n_t3              = (int)n_t3_only + (int)C.cur_t4_cpu;
                                            ld.n_t4              = n_miss;
                                            ld.single_gpu_target = (gx::ActiveSpec::kTP == 1);
                                            ld.t4_act_counts.resize((size_t)n_miss);
                                            ld.t4_nvme_slots.resize((size_t)n_miss);
                                            for (int mi = 0; mi < n_miss; ++mi) {
                                                const int idx = miss_idx[mi];
                                                ld.t4_act_counts[(size_t)mi] =
                                                    (uint8_t)std::max(1, __builtin_popcount(R->cold_mask[t4_raw_u[idx]]));
                                                ld.t4_nvme_slots[(size_t)mi] = t4_raw_slot[idx];
                                            }
                                            const auto lp = rt.plan_layer(ld);
                                            want_p1_miss = std::min(lp.n_p1, std::max(0, cap - n_p1));
                                        }
                                        int p1_miss_assigned = 0;
                                        for (int mi = 0; mi < n_miss; ++mi) {
                                            const int idx = miss_idx[mi];
                                            const uint32_t u = t4_raw_u[idx];
                                            const int32_t ns = t4_raw_slot[idx];
                                            const uint32_t pc = (uint32_t)__builtin_popcount(R->cold_mask[u]);
                                            const bool want_gpu = (p2p_ok && p1_miss_assigned < want_p1_miss && n_p1 < cap);
                                            const uint8_t *og = nullptr, *ou = nullptr, *od = nullptr;
                                            if (use_nvw2 &&
                                                nvme_bridge->try_promote_t35_odirect(r, C.cur_L, ns, pc, !want_gpu, og, ou, od)) {
                                                C.u_is_t4[u]   = 2u;
                                                C.p2_g[u]      = og;
                                                C.p2_u[u]      = ou;
                                                C.p2_d[u]      = od;
                                                C.p2_b_slot[u] = -2;
                                                C.cpu_u_map[n_cpu++] = (int32_t)u;
                                                ++C.cur_t4_cpu;
                                            } else if (want_gpu) {
                                                emit_p1(u, ns);
                                                ++p1_miss_assigned;
                                            } else {
                                                if (use_nvw2) nvme_bridge->record_t4_access(r, ns);
                                                C.u_is_t4[u] = 2u;
                                                p2_slots[n_p2] = ns;
                                                p2_u_list[n_p2] = u;
                                                C.cpu_u_map[n_cpu++] = (int32_t)u;
                                                ++n_p2;
                                            }
                                        }
                                        if (use_nvw3) {
                                            nvme_bridge->record_layer_telemetry(
                                                r, C.cur_T, n_cu, (int)n_t3_only, n_uncached_miss);
                                        }
                                    } else {
                                        int ord[kMaxCold];
                                        for (int i = 0; i < n_t4_raw; ++i) ord[i] = i;
                                        if (n_t4_raw > cap && cap > 0) {
                                            // Prioritize highest active-token reuse experts for GPU Path-1.
                                            std::stable_sort(ord, ord + n_t4_raw, [&](int a, int b) {
                                                return __builtin_popcount(R->cold_mask[t4_raw_u[a]]) >
                                                       __builtin_popcount(R->cold_mask[t4_raw_u[b]]);
                                            });
                                        }
                                        const int want_p1 = (n_t4_raw < cap) ? n_t4_raw : cap;
                                        for (int i = 0; i < want_p1; ++i) {
                                            const int idx = ord[i];
                                            emit_p1(t4_raw_u[idx], t4_raw_slot[idx]);
                                        }
                                        for (int i = want_p1; i < n_t4_raw; ++i) {
                                            const int idx = ord[i];
                                            const uint32_t u = t4_raw_u[idx];
                                            C.u_is_t4[u] = 2u;
                                            p2_slots[n_p2] = t4_raw_slot[idx];
                                            p2_u_list[n_p2] = u;
                                            C.cpu_u_map[n_cpu++] = (int32_t)u;
                                            ++n_p2;
                                        }
                                    }
                                    if (n_p2 > 0) {
                                        const uint8_t* og[kMaxCold];
                                        const uint8_t* ou[kMaxCold];
                                        const uint8_t* od[kMaxCold];
                                        int32_t ob[kMaxCold];
                                        bool p2_ok = false;
                                        if (use_nvw3 && n_p1 > 0) {
                                            // NV-W3 ([N4] HybriMoE + [N6] DualPath): Submit Path-2 io_uring SQEs
                                            // strictly BEFORE Path-1 HipFile submit so Path-2 completes first
                                            // and overlaps CPU compute with remaining Path-1 HipFile P2P DMA!
                                            const bool sub2_ok = nvme_bridge->submit_path2_async(r, p2_slots, n_p2);
                                            C.t4_submit_rc = nvme_bridge->submit_p2p_async(
                                                r, C.cur_T, /*overwrite_cold_out=*/false,
                                                t4_p1_tasks, n_p1, C.cur_L, t4_ring_flags);
                                            p1_already_submitted = true;
                                            const bool wait2_ok = nvme_bridge->wait_path2_async(r, og, ou, od, ob);
                                            p2_ok = sub2_ok && wait2_ok;
                                        } else {
                                            p2_ok = nvme_bridge->read_path2_batch(r, p2_slots, n_p2, og, ou, od, ob);
                                        }
                                        if (p2_ok) {
                                            for (int i = 0; i < n_p2; ++i) {
                                                const uint32_t u = p2_u_list[i];
                                                C.p2_g[u] = og[i];
                                                C.p2_u[u] = ou[i];
                                                C.p2_d[u] = od[i];
                                                C.p2_b_slot[u] = ob[i];
                                            }
                                            C.cur_np2 = (uint32_t)n_p2;
                                            C.cur_t4_cpu += (uint32_t)n_p2;
                                        } else {
                                            // Fall back to mmap/host pointers on io_uring read error (keeps DIFF=0).
                                            for (int i = 0; i < n_p2; ++i) C.u_is_t4[p2_u_list[i]] = 0u;
                                            n_t3_only += (uint32_t)n_p2;
                                        }
                                    }
                                    C.cur_has_t4 = true;
                                    C.cur_has_p1 = (n_p1 > 0);
                                    if (C.cur_t4_exact && n_p1 > 0 && C.cur_t4_cpu > 0u &&
                                        R->t4_ring && R->t4_ring->cpu_slot_out != nullptr) {
                                        C.cur_cpu_slot_fold = true;
                                        t4_ring_flags |= gx::nvmemoe::kT4FlagCpuSlotFold;
                                        for (uint32_t tk = 0; tk < C.cur_T; ++tk) {
                                            for (int j = 0; j < kTopK; ++j) {
                                                const int16_t ui = R->cold_by_slot[tk][j];
                                                if (ui >= (int16_t)0 && (uint32_t)ui < C.cur_ncold &&
                                                    C.u_is_t4[(uint32_t)ui] == 2u &&
                                                    C.p2_d[(uint32_t)ui] != nullptr) {
                                                    R->t4_ring->cpu_slot_valid[tk][j] = 1u;
                                                    R->t4_ring->cpu_slot_w[tk][j] = R->cold_w[(uint32_t)ui][tk];
                                                } else {
                                                    R->t4_ring->cpu_slot_valid[tk][j] = 0u;
                                                    R->t4_ring->cpu_slot_w[tk][j] = 0.0f;
                                                }
                                            }
                                        }
                                    }
                                }

                                C.cur_has_t3 = (n_t3_only > 0u);
                                t4_overwrite_cold = C.cur_t4_exact
                                    ? (!C.cur_has_t3 && n_cu == 0 && (C.cur_t4_cpu == 0u || C.cur_cpu_slot_fold))
                                    : false;
                                if (p1_already_submitted && R->t4_ring) {
                                    R->t4_ring->flags = t4_ring_flags;
                                    R->t4_ring->overwrite_cold_out = t4_overwrite_cold ? 1u : 0u;
                                }

                                if (n_cu > 0) cu_hits.fetch_add((uint64_t)n_cu, std::memory_order_relaxed);
                                if (have_cu && n_t3_only > 0u) cpu_fallbacks.fetch_add((uint64_t)n_t3_only, std::memory_order_relaxed);
                                if (n_p1 == 0 && R->t4_ring) R->t4_ring->n4 = 0u;

                                if (n_cpu == 0u && (n_cu > 0 || n_p1 > 0)) {
                                    // 100% Tier-2 CUDA and/or Tier-4 HipFile P2P: skip waking AVX-512 workers!
                                    int sub_rc = 0;
                                    if (n_cu > 0) {
                                        if (v03_rt) v03_rt->score_t2_hits(r, C.cur_L, cu_tasks, n_cu);
                                        sub_rc = cu_bridge->submit_async(r, (int)C.cur_L, (int)C.cur_T,
                                                                         R->mixed_buf[C.cur_slot][0], kMoeIn,
                                                                         cu_tasks, n_cu);
                                    }
                                    int t4_rc = 0;
                                    if (n_p1 > 0) {
                                        if (gx::nvmemoe::nvw1_enabled() || gx::nvmemoe::nvw3_enabled()) {
                                            t4_rc = nvme_bridge->submit_p2p_async(
                                                r, C.cur_T, /*overwrite_cold_out=*/(n_cu == 0),
                                                t4_p1_tasks, n_p1, C.cur_L, t4_ring_flags);
                                            if (t4_rc == 0) t4_rc = nvme_bridge->wait_p2p(r);
                                        } else {
                                            t4_rc = nvme_bridge->stage_p2p_sync(
                                                r, C.cur_T, /*overwrite_cold_out=*/(n_cu == 0),
                                                t4_p1_tasks, n_p1, C.cur_L, t4_ring_flags);
                                        }
                                        if (t4_rc != 0) {
                                            if (!t4_err_logged.exchange(true, std::memory_order_relaxed)) {
                                                std::fprintf(stderr, "!! [nvme-moe] %s failed (rc=%d, card=%d, L=%u, T=%u)\n",
                                                             (gx::nvmemoe::nvw1_enabled() || gx::nvmemoe::nvw3_enabled()) ? "p2p_async" : "stage_p2p_sync",
                                                             t4_rc, r, C.cur_L, C.cur_T);
                                            }
                                            if (n_cu == 0) {
                                                for (uint32_t tk = 0; tk < C.cur_T; ++tk)
                                                    std::memset(R->cold_out[tk], 0, (size_t)kMoeIn * sizeof(float));
                                            }
                                        }
                                    }
                                    if (n_cu > 0) {
                                        if (sub_rc == 0) {
                                            (void)cu_bridge->wait(r, (int)C.cur_T, R->cold_out[0], kMoeIn, /*accumulate=*/0);
                                        } else {
                                            if (!cu_err_logged.exchange(true, std::memory_order_relaxed)) {
                                                std::fprintf(stderr, "!! [cuda-moe] submit_async failed (rc=%d, card=%d, L=%u, T=%u); zeroing cold_out\n",
                                                             sub_rc, r, C.cur_L, C.cur_T);
                                            }
                                            for (uint32_t tk = 0; tk < C.cur_T; ++tk)
                                                std::memset(R->cold_out[tk], 0, (size_t)kMoeIn * sizeof(float));
                                        }
                                    }
                                    C.total_ns.fetch_add(now_ns() - C.t_start_ns, std::memory_order_relaxed);
                                    C.state.store(((uint64_t)req << 2) | 0ull, std::memory_order_release);
                                    __atomic_store_n(&R->ack_epoch, req, __ATOMIC_RELEASE);
                                    did = true;
                                    continue;
                                }
                                C.cur_has_cu = (n_cu > 0);
                                C.cur_ncpu = n_cpu;
                            } else if (R->t4_ring) {
                                R->t4_ring->n4 = 0u;
                            }
                            const int cu_L = (int)C.cur_L;
                            const int cu_T = (int)C.cur_T;
                            const uint32_t cu_slot = C.cur_slot;
                            if (C.cur_ncpu > 0u && !C.hbuf_raw) {
                                (void)C.ensure_hbuf();
                            }
                            C.gu_base = C.gu_end;
                            C.gu_end  = C.gu_base + (uint64_t)C.cur_ncpu * kGuChunksPerExp;
                            C.dn_base = C.dn_end;
                            C.dn_end  = C.dn_base + (uint64_t)kDnChunks;
                            const bool use_t4_async = (n_p1 > 0 && (p1_already_submitted || gx::nvmemoe::nvw1_enabled() || gx::nvmemoe::nvw3_enabled()));
                            C.cur_t4_async = use_t4_async;
                            // Publish phase 1 BEFORE submit_async() & HipFile P2P I/O so the other 7
                            // AVX-512 cores immediately execute Tier-3 DDR5 gate/up concurrently with
                            // both Tier-2 CUDA and Tier-4 Crucial T710 P2P DMA! With NV-W1/W3 async
                            // submit_p2p_async(), Worker 0 also joins Phase-1/2 DDR5 chunks immediately
                            // after fn_bsubmit_, completing fn_bstatus_ strictly before ack_epoch!
                            C.state.store(((uint64_t)req << 2) | 1ull, std::memory_order_release);
                            if (n_cu > 0) {
                                if (!(v03_rt && v03_rt->submit_tier2_async(r, req, cu_L, cu_T,
                                                                           R->mixed_buf[cu_slot][0], cu_tasks, n_cu))) {
                                    C.cu_submit_rc = cu_bridge->submit_async(r, cu_L, cu_T,
                                                                             R->mixed_buf[cu_slot][0], kMoeIn,
                                                                             cu_tasks, n_cu);
                                    C.cu_submit_ep.store(req, std::memory_order_release);
                                }
                            }
                            if (n_p1 > 0) {
                                if (!p1_already_submitted) {
                                    if (use_t4_async) {
                                        C.t4_submit_rc = nvme_bridge->submit_p2p_async(
                                            r, (uint32_t)cu_T, t4_overwrite_cold,
                                            t4_p1_tasks, n_p1, (uint32_t)cu_L, t4_ring_flags);
                                    } else {
                                        C.t4_submit_rc = nvme_bridge->stage_p2p_sync(
                                            r, (uint32_t)cu_T, t4_overwrite_cold,
                                            t4_p1_tasks, n_p1, (uint32_t)cu_L, t4_ring_flags);
                                    }
                                }
                                C.t4_submit_ep.store(req, std::memory_order_release);
                            }
                        }
                        did = true;
                        continue;
                    }
                } else if (ph == 1u) {
                    const int t1_lim = cpu_moe_t1_threads();
                    if (t1_lim > 0 && C.cur_T == 1u && tid >= t1_lim) continue;
                    const uint64_t base = C.gu_base;
                    const uint64_t end  = C.gu_end;
                    std::atomic_thread_fence(std::memory_order_acquire);
                    if (C.state.load(std::memory_order_acquire) != st) continue;
                    uint64_t c = 0;
                    if (claim_monotonic(C.gu_head, end, c)) {
                        run_gu_chunk(r, (uint32_t)(c - base), ep, end);
                        did = true;
                        if (bal) break;
                    }
                } else if (ph == 2u) {
                    const int t1_lim = cpu_moe_t1_threads();
                    if (t1_lim > 0 && C.cur_T == 1u && tid >= t1_lim) continue;
                    const uint64_t base = C.dn_base;
                    const uint64_t end  = C.dn_end;
                    std::atomic_thread_fence(std::memory_order_acquire);
                    if (C.state.load(std::memory_order_acquire) != st) continue;
                    uint64_t c = 0;
                    if (claim_monotonic(C.dn_head, end, c)) {
                        run_dn_chunk(r, (uint32_t)(c - base), ep, end);
                        did = true;
                        if (bal) break;
                    }
                }
            }
            if (did) {
                idle = 0;
            } else {
                ++idle;
                if (idle < 40000) {
#if defined(__x86_64__)
                    _mm_pause();
#endif
                } else {
                    std::this_thread::sleep_for(std::chrono::microseconds(50));
                }
            }
        }
    }

    void start(int req_threads = 0) {
        if (!workers.empty()) return;
        stop.store(false, std::memory_order_relaxed);
#if defined(__x86_64__)
        use_avx512 = (!cpu_moe_force_avx2()) && cpu_moe_avx512_supported();
        use_avx2   = (!use_avx512) && cpu_moe_avx2_supported();
        if (use_avx512 || use_avx2) (void)iq3s_f32_lut();
#else
        use_avx512 = false;
        use_avx2   = false;
#endif
        pin_cpus = gx::host_cpu_moe_cores();
        int nt = req_threads;
        if (nt <= 0) nt = gx::cli_threads();
        if (const char* ev = std::getenv("GX_CPU_MOE_THREADS")) {
            const int v = std::atoi(ev);
            if (v > 0) nt = v;
        }
        if (nt <= 0) {
            const int np = (int)pin_cpus.size();
            nt = (np > 0) ? np : gx::host_physical_cores();
        }
        if (nt < 1) nt = 1;
        if (nt > 64) nt = 64;
        for (int r = 0; r < gx::ActiveSpec::kTP && r < 2; ++r) {
            if (!card[r].ensure_hbuf()) {
                std::fprintf(stderr, "ERROR: [cpu-moe] failed to allocate %.1f MiB hbuf for card %d\n",
                             (double)(CardCtx::kHbufElems * sizeof(float)) / 1048576.0, r);
            }
        }
        nthreads = nt;
        workers.reserve((size_t)nt);
        for (int i = 0; i < nt; ++i)
            workers.emplace_back([this, i]() { worker_loop(i); });
        const char* isa_name = use_avx512 ? "AVX-512" : (use_avx2 ? "AVX2" : "scalar");
        std::printf("  [cpu-moe] started %d ISA=%s (AVX-512=%d AVX2=%d) nta=%d t1_threads=%d skip_core0=%d worker thread(s) (%s cold experts)\n",
                    nthreads, isa_name, use_avx512 ? 1 : 0, use_avx2 ? 1 : 0,
                    cpu_moe_nta_enabled() ? 1 : 0, cpu_moe_t1_threads(),
                    gx::cpu_moe_core0_is_isolated() ? 1 : 0,
                    card[0].lay[0].mmap_mode ? "zero-copy mmap" : "plain CPU RAM");
        if (!cpu_no_pin() && !pin_cpus.empty()) {
            std::printf("  [cpu-moe] pinned to %zu physical core(s):", pin_cpus.size());
            for (size_t i = 0; i < pin_cpus.size(); ++i) std::printf(" %d", pin_cpus[i]);
            std::printf("\n");
        }
        gx::v03_moe::pool_on_start(*this);
    }

    void shutdown() {
        stop.store(true, std::memory_order_release);
        for (auto& th : workers)
            if (th.joinable()) th.join();
        workers.clear();
        gx::v03_moe::pool_on_shutdown(*this);
        for (int r = 0; r < 2; ++r) card[r].free_hbuf();
    }

    void print_stats(const char* tag) const {
        for (int r = 0; r < 2; ++r) {
            const uint64_t calls = card[r].req_calls.load(std::memory_order_relaxed);
            const uint64_t exps  = card[r].cold_experts.load(std::memory_order_relaxed);
            const uint64_t ns    = card[r].total_ns.load(std::memory_order_relaxed);
            if (!calls) continue;
            std::printf("  [cpu-moe] %-12s gpu%d  calls %7llu  cold_exps %8llu  "
                        "avg_call %6.1f us  avg_exp %5.1f us  total %.1f ms\n",
                        tag, r, (unsigned long long)calls, (unsigned long long)exps,
                        calls ? (double)ns / (1000.0 * (double)calls) : 0.0,
                        exps ? (double)ns / (1000.0 * (double)exps) : 0.0,
                        (double)ns / 1e6);
        }
        gx::v03_moe::pool_on_print_stats(*this, tag);
    }

    ~CpuMoePool() { shutdown(); }
};
#endif  // !GX_CPU_MOE_HOST_ONLY_DOT_TEST

#endif  // !__HIP_DEVICE_COMPILE__

}  // namespace cpumoe
}  // namespace gx
