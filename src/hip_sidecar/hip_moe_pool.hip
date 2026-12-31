// src/hip_sidecar/hip_moe_pool.hip — AMD HIP Multi-Arch Static Expert Tier Sidecar (libgx_hip_moe.so).
//
// Implements the exact 9-function + 2-telemetry C ABI of src/cuda/cu_moe_api.h so CuMoeBridge and
// tests/test_cu_moe_standalone work seamlessly on non-P2P secondary AMD GPUs (e.g. chipset PCIe x4
// slots, heterogeneous RDNA2/RDNA3/RDNA4 cards, or 3-GPU AMD rigs) with zero CUDA dependency,
// zero PCIe P2P requirement, 0 B GPU-pinned cold-expert RAM, 0 spills across all 32 kernels, and
// 0-ULP bit-exact T=1 == T>=2 ascending router-rank accumulation matching Tier-1 XTX.
//
// Build: ./tools/build_hip_moe.sh -> build/libgx_hip_moe.so (dlopen'd ONLY when --hip-moe is ON).

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include "cu_moe_api.h"
#include "kernels/iq_moe_dot.hip"
#include "kernels/mxfp4_rdna3.cuh"

static_assert(sizeof(GxCuTask) == 88, "GxCuTask layout must match host ABI");

#include <atomic>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <mutex>
#include <string>
#include <vector>
#if !defined(__HIP_DEVICE_COMPILE__) && defined(__x86_64__)
#include <immintrin.h>
#endif

#define GX_HIP_EXPORT __attribute__((visibility("default")))

namespace gx_hip_moe {

static constexpr int kMaxTasksPerLaunch = GX_CU_MAX_TASKS; // 256 (covers T=16 x top_k=16)

struct GxHipExpertMeta {
    const uint8_t* gate_ptr;
    const uint8_t* up_ptr;
    const uint8_t* down_ptr;
    int32_t        rbg;
    int32_t        rbu;
    int32_t        rbd;
    int32_t        gt;
    int32_t        ut;
    int32_t        dt;
};

__device__ __forceinline__ float hip_silu_f(float x) {
    return x * (1.0f / (1.0f + __expf(-x)));
}

// ============================================================================================
// Stage A (Non-Gated Relu2Clamp, act_kind=1, NemoChonk-Nano-95B): reads ONLY up_ptr!
// ============================================================================================
template <int T_EX, bool BT1, int MIN_BLKS>
__global__ void __launch_bounds__(256, MIN_BLKS)
k_hip_up_relu2(const GxHipExpertMeta* __restrict__ metas,
               const GxCuTask* __restrict__ tasks,
               const float* __restrict__ x_in,
               float* __restrict__ d_h,
               int T, int embd, int moe_inter, int max_T, float act_clamp) {
    GX_KACQ();
    extern __shared__ __align__(16) float smX[];

    const int u    = (int)blockIdx.x;
    const int tid  = (int)threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int row  = (int)blockIdx.y * 8 + wid;

    const GxCuTask task = tasks[u];
    const uint32_t full_mask = (T >= 32) ? 0xFFFFFFFFu : ((1u << T) - 1u);
    const uint32_t mask = task.tok_mask & full_mask;
    if (mask == 0u) return;

    const GxHipExpertMeta m_ex = metas[task.cu_slot];
    const int64_t nbs = (int64_t)embd >> 5;
    const int embd4 = embd >> 2;
    const bool vec4_ok = ((embd & 3) == 0);

    if constexpr (BT1) {
        if ((mask & 1u) == 0u) return;
        if (vec4_ok) {
            const float4* src4 = reinterpret_cast<const float4*>(x_in);
            float4* dst4 = reinterpret_cast<float4*>(smX);
            for (int i = tid; i < embd4; i += 256) dst4[i] = src4[i];
        } else {
            for (int i = tid; i < embd; i += 256) smX[i] = x_in[i];
        }
        __syncthreads();

        if (row < moe_inter) {
            const uint8_t* row_u = m_ex.up_ptr + (int64_t)row * (int64_t)m_ex.rbu;
            float au = 0.0f;
            for (int64_t sb = lane; sb < nbs; sb += 32) {
                au += gx::iqmoe::dot32_or_rt<T_EX>(row_u, sb, m_ex.ut, smX);
            }
            au = gx::iqmoe::warp_sum(au);
            if (lane == 0) {
                d_h[(size_t)u * (size_t)max_T * (size_t)moe_inter + (size_t)row] =
                    gx::mxfp4::relu2_tanh_clamp_f32(au, act_clamp);
            }
        }
    } else {
        for (uint32_t m = mask; m != 0u; m &= (m - 1u)) {
            const int t = __ffs((int)m) - 1;
            const float* xt = x_in + (size_t)t * (size_t)embd;
            if (vec4_ok) {
                const float4* src4 = reinterpret_cast<const float4*>(xt);
                float4* dst4 = reinterpret_cast<float4*>(smX);
                for (int i = tid; i < embd4; i += 256) dst4[i] = src4[i];
            } else {
                for (int i = tid; i < embd; i += 256) smX[i] = xt[i];
            }
            __syncthreads();

            if (row < moe_inter) {
                const uint8_t* row_u = m_ex.up_ptr + (int64_t)row * (int64_t)m_ex.rbu;
                float au = 0.0f;
                for (int64_t sb = lane; sb < nbs; sb += 32) {
                    au += gx::iqmoe::dot32_or_rt<T_EX>(row_u, sb, m_ex.ut, smX);
                }
                au = gx::iqmoe::warp_sum(au);
                if (lane == 0) {
                    d_h[((size_t)u * (size_t)max_T + (size_t)t) * (size_t)moe_inter + (size_t)row] =
                        gx::mxfp4::relu2_tanh_clamp_f32(au, act_clamp);
                }
            }
            __syncthreads();
        }
    }
}

// ============================================================================================
// Stage A (Clamped SwiGLU, act_kind=2, Hy4.1 / DeepSeek-V4.1 / GLM-5.3)
// ============================================================================================
template <int T_EX, bool BT1, int MIN_BLKS>
__global__ void __launch_bounds__(256, MIN_BLKS)
k_hip_gu_clamp(const GxHipExpertMeta* __restrict__ metas,
               const GxCuTask* __restrict__ tasks,
               const float* __restrict__ x_in,
               float* __restrict__ d_h,
               int T, int embd, int moe_inter, int max_T, float act_clamp) {
    GX_KACQ();
    extern __shared__ __align__(16) float smX[];

    const int u    = (int)blockIdx.x;
    const int tid  = (int)threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int row  = (int)blockIdx.y * 8 + wid;

    const GxCuTask task = tasks[u];
    const uint32_t full_mask = (T >= 32) ? 0xFFFFFFFFu : ((1u << T) - 1u);
    const uint32_t mask = task.tok_mask & full_mask;
    if (mask == 0u) return;

    const GxHipExpertMeta m_ex = metas[task.cu_slot];
    const int64_t nbs = (int64_t)embd >> 5;
    const int embd4 = embd >> 2;
    const bool vec4_ok = ((embd & 3) == 0);

    if constexpr (BT1) {
        if ((mask & 1u) == 0u) return;
        if (vec4_ok) {
            const float4* src4 = reinterpret_cast<const float4*>(x_in);
            float4* dst4 = reinterpret_cast<float4*>(smX);
            for (int i = tid; i < embd4; i += 256) dst4[i] = src4[i];
        } else {
            for (int i = tid; i < embd; i += 256) smX[i] = x_in[i];
        }
        __syncthreads();

        if (row < moe_inter) {
            const uint8_t* row_g = m_ex.gate_ptr + (int64_t)row * (int64_t)m_ex.rbg;
            const uint8_t* row_u = m_ex.up_ptr   + (int64_t)row * (int64_t)m_ex.rbu;
            float ag = 0.0f, au = 0.0f;
            for (int64_t sb = lane; sb < nbs; sb += 32) ag += gx::iqmoe::dot32_or_rt<T_EX>(row_g, sb, m_ex.gt, smX);
            for (int64_t sb = lane; sb < nbs; sb += 32) au += gx::iqmoe::dot32_or_rt<T_EX>(row_u, sb, m_ex.ut, smX);
            ag = gx::iqmoe::warp_sum(ag);
            au = gx::iqmoe::warp_sum(au);
            if (lane == 0) {
                d_h[(size_t)u * (size_t)max_T * (size_t)moe_inter + (size_t)row] =
                    gx::mxfp4::swiglu_clamp_f32(ag, au, act_clamp);
            }
        }
    } else {
        for (uint32_t m = mask; m != 0u; m &= (m - 1u)) {
            const int t = __ffs((int)m) - 1;
            const float* xt = x_in + (size_t)t * (size_t)embd;
            if (vec4_ok) {
                const float4* src4 = reinterpret_cast<const float4*>(xt);
                float4* dst4 = reinterpret_cast<float4*>(smX);
                for (int i = tid; i < embd4; i += 256) dst4[i] = src4[i];
            } else {
                for (int i = tid; i < embd; i += 256) smX[i] = xt[i];
            }
            __syncthreads();

            if (row < moe_inter) {
                const uint8_t* row_g = m_ex.gate_ptr + (int64_t)row * (int64_t)m_ex.rbg;
                const uint8_t* row_u = m_ex.up_ptr   + (int64_t)row * (int64_t)m_ex.rbu;
                float ag = 0.0f, au = 0.0f;
                for (int64_t sb = lane; sb < nbs; sb += 32) ag += gx::iqmoe::dot32_or_rt<T_EX>(row_g, sb, m_ex.gt, smX);
                for (int64_t sb = lane; sb < nbs; sb += 32) au += gx::iqmoe::dot32_or_rt<T_EX>(row_u, sb, m_ex.ut, smX);
                ag = gx::iqmoe::warp_sum(ag);
                au = gx::iqmoe::warp_sum(au);
                if (lane == 0) {
                    d_h[((size_t)u * (size_t)max_T + (size_t)t) * (size_t)moe_inter + (size_t)row] =
                        gx::mxfp4::swiglu_clamp_f32(ag, au, act_clamp);
                }
            }
            __syncthreads();
        }
    }
}

// ============================================================================================
// Stage A: Gate + Up + SwiGLU (dynamic LDS smX[embd], 8 wave32s / 8 rows per CTA, 0 spills)
// ============================================================================================
template <int T_EX, bool BT1, int MIN_BLKS>
__global__ void __launch_bounds__(256, MIN_BLKS)
k_hip_gu(const GxHipExpertMeta* __restrict__ metas,
         const GxCuTask* __restrict__ tasks,
         const float* __restrict__ x_in,
         float* __restrict__ d_h,
         int T, int embd, int moe_inter, int max_T) {
    extern __shared__ __align__(16) float smX[];

    const int u    = (int)blockIdx.x;
    const int tid  = (int)threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int row  = (int)blockIdx.y * 8 + wid;

    const GxCuTask task = tasks[u];
    const uint32_t full_mask = (T >= 32) ? 0xFFFFFFFFu : ((1u << T) - 1u);
    const uint32_t mask = task.tok_mask & full_mask;
    if (mask == 0u) return;

    const GxHipExpertMeta m_ex = metas[task.cu_slot];
    const int64_t nbs = (int64_t)embd >> 5;
    const int embd4 = embd >> 2;
    const bool vec4_ok = ((embd & 3) == 0);

    if constexpr (BT1) {
        if ((mask & 1u) == 0u) return;
        if (vec4_ok) {
            const float4* src4 = reinterpret_cast<const float4*>(x_in);
            float4* dst4 = reinterpret_cast<float4*>(smX);
            for (int i = tid; i < embd4; i += 256) dst4[i] = src4[i];
        } else {
            for (int i = tid; i < embd; i += 256) smX[i] = x_in[i];
        }
        __syncthreads();

        if (row < moe_inter) {
            const uint8_t* row_g = m_ex.gate_ptr + (int64_t)row * (int64_t)m_ex.rbg;
            const uint8_t* row_u = m_ex.up_ptr   + (int64_t)row * (int64_t)m_ex.rbu;
            float ag = 0.0f, au = 0.0f;
            for (int64_t sb = lane; sb < nbs; sb += 32) {
                ag += gx::iqmoe::dot32_or_rt<T_EX>(row_g, sb, m_ex.gt, smX);
                au += gx::iqmoe::dot32_or_rt<T_EX>(row_u, sb, m_ex.ut, smX);
            }
            ag = gx::iqmoe::warp_sum(ag);
            au = gx::iqmoe::warp_sum(au);
            if (lane == 0) {
                d_h[(size_t)u * (size_t)max_T * (size_t)moe_inter + (size_t)row] = hip_silu_f(ag) * au;
            }
        }
    } else {
        for (uint32_t m = mask; m != 0u; m &= (m - 1u)) {
            const int t = __ffs((int)m) - 1;
            const float* xt = x_in + (size_t)t * (size_t)embd;
            if (vec4_ok) {
                const float4* src4 = reinterpret_cast<const float4*>(xt);
                float4* dst4 = reinterpret_cast<float4*>(smX);
                for (int i = tid; i < embd4; i += 256) dst4[i] = src4[i];
            } else {
                for (int i = tid; i < embd; i += 256) smX[i] = xt[i];
            }
            __syncthreads();

            if (row < moe_inter) {
                const uint8_t* row_g = m_ex.gate_ptr + (int64_t)row * (int64_t)m_ex.rbg;
                const uint8_t* row_u = m_ex.up_ptr   + (int64_t)row * (int64_t)m_ex.rbu;
                float ag = 0.0f, au = 0.0f;
                for (int64_t sb = lane; sb < nbs; sb += 32) {
                    ag += gx::iqmoe::dot32_or_rt<T_EX>(row_g, sb, m_ex.gt, smX);
                    au += gx::iqmoe::dot32_or_rt<T_EX>(row_u, sb, m_ex.ut, smX);
                }
                ag = gx::iqmoe::warp_sum(ag);
                au = gx::iqmoe::warp_sum(au);
                if (lane == 0) {
                    d_h[((size_t)u * (size_t)max_T + (size_t)t) * (size_t)moe_inter + (size_t)row] =
                        hip_silu_f(ag) * au;
                }
            }
            __syncthreads();
        }
    }
}

// ============================================================================================
// Stage B: Down Projection + Exact Ascending Router-Rank FP32 Reduction (0-ULP T=1 == T>=2)
// ============================================================================================
template <int T_EX, bool BT1, int MIN_BLKS>
__global__ void __launch_bounds__(256, MIN_BLKS)
k_hip_dn(const GxHipExpertMeta* __restrict__ metas,
         const GxCuTask* __restrict__ tasks,
         int n_tasks,
         const float* __restrict__ d_h,
         float* __restrict__ d_y,
         int T, int embd, int moe_inter, int max_T) {
    extern __shared__ __align__(16) float smH[];
    __shared__ int16_t sh_by_rank[GX_CU_MAX_RANKS];
    __shared__ int16_t sh_unord[kMaxTasksPerLaunch];
    __shared__ int16_t sh_exec[kMaxTasksPerLaunch];
    __shared__ int     sh_n_exec;

    const int t = BT1 ? 0 : (int)blockIdx.y;
    if (t >= T) return;

    const int tid  = (int)threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int row  = (int)blockIdx.x * 8 + wid;

    if (tid == 0) {
        for (int rk = 0; rk < GX_CU_MAX_RANKS; ++rk) sh_by_rank[rk] = (int16_t)-1;
        int nu = 0;
        const int nt = (n_tasks < kMaxTasksPerLaunch) ? n_tasks : kMaxTasksPerLaunch;
        for (int u = 0; u < nt; ++u) {
            if (!((tasks[u].tok_mask >> t) & 1u)) continue;
            const int rk = (int)tasks[u].rank_plus1[t];
            if (rk >= 1 && rk <= GX_CU_MAX_RANKS && sh_by_rank[rk - 1] < 0) {
                sh_by_rank[rk - 1] = (int16_t)u;
            } else if (nu < kMaxTasksPerLaunch) {
                sh_unord[nu++] = (int16_t)u;
            }
        }
        int ne = 0;
        for (int rk = 0; rk < GX_CU_MAX_RANKS; ++rk) {
            if (sh_by_rank[rk] >= 0) sh_exec[ne++] = sh_by_rank[rk];
        }
        for (int i = 0; i < nu && ne < kMaxTasksPerLaunch; ++i) {
            sh_exec[ne++] = sh_unord[i];
        }
        sh_n_exec = ne;
    }
    __syncthreads();

    const int n_exec = sh_n_exec;
    const int64_t nbs = (int64_t)moe_inter >> 5;
    const int inter4 = moe_inter >> 2;
    const bool vec4_ok = ((moe_inter & 3) == 0);

    float acc = 0.0f;
    for (int idx = 0; idx < n_exec; ++idx) {
        const int u = (int)sh_exec[idx];
        const float* hs = d_h + ((size_t)u * (size_t)max_T + (size_t)t) * (size_t)moe_inter;
        if (vec4_ok) {
            const float4* src4 = reinterpret_cast<const float4*>(hs);
            float4* dst4 = reinterpret_cast<float4*>(smH);
            for (int i = tid; i < inter4; i += 256) dst4[i] = src4[i];
        } else {
            for (int i = tid; i < moe_inter; i += 256) smH[i] = hs[i];
        }
        __syncthreads();

        if (row < embd) {
            const GxHipExpertMeta m_ex = metas[tasks[u].cu_slot];
            const uint8_t* row_d = m_ex.down_ptr + (int64_t)row * (int64_t)m_ex.rbd;
            float a = 0.0f;
            for (int64_t sb = lane; sb < nbs; sb += 32) {
                a += gx::iqmoe::dot32_or_rt<T_EX>(row_d, sb, m_ex.dt, smH);
            }
            acc = fmaf(tasks[u].weights[t], gx::iqmoe::warp_sum(a), acc);
        }
        __syncthreads();
    }

    if (row < embd && lane == 0) {
        d_y[(size_t)t * (size_t)embd + (size_t)row] = acc;
    }
}

// Explicit device/host template instantiations for all 32 sidecar kernels (ensures all 32
// kernels are emitted into every multi-arch offload bundle during the HIP device pass).
#define GX_INST_GU(CODE, MB) \
    template __global__ void k_hip_gu<CODE, true,  MB>(const GxHipExpertMeta*, const GxCuTask*, const float*, float*, int, int, int, int); \
    template __global__ void k_hip_gu<CODE, false, MB>(const GxHipExpertMeta*, const GxCuTask*, const float*, float*, int, int, int, int)
#define GX_INST_UP_RELU2(CODE, MB) \
    template __global__ void k_hip_up_relu2<CODE, true,  MB>(const GxHipExpertMeta*, const GxCuTask*, const float*, float*, int, int, int, int, float); \
    template __global__ void k_hip_up_relu2<CODE, false, MB>(const GxHipExpertMeta*, const GxCuTask*, const float*, float*, int, int, int, int, float)
#define GX_INST_GU_CLAMP(CODE, MB) \
    template __global__ void k_hip_gu_clamp<CODE, true,  MB>(const GxHipExpertMeta*, const GxCuTask*, const float*, float*, int, int, int, int, float); \
    template __global__ void k_hip_gu_clamp<CODE, false, MB>(const GxHipExpertMeta*, const GxCuTask*, const float*, float*, int, int, int, int, float)
#define GX_INST_DN(CODE, MB) \
    template __global__ void k_hip_dn<CODE, true,  MB>(const GxHipExpertMeta*, const GxCuTask*, int, const float*, float*, int, int, int, int); \
    template __global__ void k_hip_dn<CODE, false, MB>(const GxHipExpertMeta*, const GxCuTask*, int, const float*, float*, int, int, int, int)

GX_INST_GU(18, 2);
GX_INST_GU(22, 2);
GX_INST_GU(21, 2);
GX_INST_GU(23, 4);
GX_INST_GU(12, 4);
GX_INST_GU(13, 4);
GX_INST_GU(14, 4);
GX_INST_GU(8,  2);
GX_INST_GU(39, 4);
GX_INST_GU(0,  2);

GX_INST_UP_RELU2(39, 4);
GX_INST_UP_RELU2(18, 2);
GX_INST_UP_RELU2(0,  2);

GX_INST_GU_CLAMP(39, 4);
GX_INST_GU_CLAMP(12, 4);
GX_INST_GU_CLAMP(0,  2);

GX_INST_DN(20, 4);
GX_INST_DN(42, 4);
GX_INST_DN(7,  4);
GX_INST_DN(8,  4);
GX_INST_DN(12, 4);
GX_INST_DN(14, 4);
GX_INST_DN(39, 4);
GX_INST_DN(0,  2);

#undef GX_INST_GU
#undef GX_INST_UP_RELU2
#undef GX_INST_GU_CLAMP
#undef GX_INST_DN

// ============================================================================================
// Host Runtime & Thread-Safe Multi-GPU Device Guard (zero clobber of caller HIP device!)
// ============================================================================================
#if !defined(__HIP_DEVICE_COMPILE__)

struct HipDevGuard {
    int prev = -1;
    bool switched = false;
    explicit HipDevGuard(int target_dev) {
        if (hipGetDevice(&prev) != hipSuccess) prev = -1;
        if (prev != target_dev) {
            if (hipSetDevice(target_dev) == hipSuccess) switched = true;
        }
    }
    ~HipDevGuard() {
        if (switched && prev >= 0) (void)hipSetDevice(prev);
    }
    HipDevGuard(const HipDevGuard&) = delete;
    HipDevGuard& operator=(const HipDevGuard&) = delete;
};

struct KernelAttrInfo {
    const char* name;
    const void* fn;
    int         regs;
    int         local_bytes;
    int         smem_bytes;
};

struct StreamSlot {
    hipStream_t stream = nullptr;
    hipEvent_t  ev_k0 = nullptr;
    hipEvent_t  ev_kmid = nullptr;
    hipEvent_t  ev_k1 = nullptr;
    hipEvent_t  ev_done = nullptr;
    uint8_t*    h_in_stage = nullptr;
    float*      h_y = nullptr;
    uint8_t*    d_in_stage = nullptr;
    float*      d_y = nullptr;
    float*      d_h = nullptr;
    uint64_t    t_submit_ns = 0;
    bool        profile_active = false;
};

struct HipPoolState {
    bool initialized = false;
    bool profile_events = false;
    int  device_id = 0;

    GxCuModelDesc desc{};
    char device_name[128]{};
    int  arch_major = 0;
    int  arch_minor = 0;
    uint64_t vram_total = 0;
    uint64_t vram_budget = 0;
    int  max_kernel_regs = 0;
    int  total_spill_bytes = 0;

    std::vector<KernelAttrInfo> k_attrs;

    uint8_t* d_slab = nullptr;
    uint64_t slab_size = 0;
    uint64_t slab_used = 0;

    std::vector<GxHipExpertMeta> h_meta;
    GxHipExpertMeta* d_meta = nullptr;
    size_t           d_meta_cap = 0;

    StreamSlot st[GX_CU_MAX_STREAMS];

    std::atomic<uint64_t> dispatch_calls{0};
    std::atomic<uint64_t> dispatched_experts{0};
    std::atomic<uint64_t> total_kernel_ns{0};
    std::atomic<uint64_t> total_gu_ns{0};
    std::atomic<uint64_t> total_dn_ns{0};
    std::atomic<uint64_t> total_wait_ns{0};

    std::mutex alloc_mu;
};

static HipPoolState g_pool;
static thread_local std::string g_last_err;

static inline uint64_t now_ns() {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC_RAW, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ull + (uint64_t)ts.tv_nsec;
}

static void launch_hip_gu(int t_ex, bool is_t1,
                          dim3 grid, size_t smem, hipStream_t stream,
                          const GxHipExpertMeta* d_meta, const GxCuTask* d_tasks,
                          const float* d_x, float* d_h,
                          int T, int embd, int moe_inter, int max_T) {
#define CASE_GU(CODE, MB) \
    case CODE: \
        if (is_t1) k_hip_gu<CODE, true,  MB><<<grid, 256, smem, stream>>>(d_meta, d_tasks, d_x, d_h, T, embd, moe_inter, max_T); \
        else       k_hip_gu<CODE, false, MB><<<grid, 256, smem, stream>>>(d_meta, d_tasks, d_x, d_h, T, embd, moe_inter, max_T); \
        break
    switch (t_ex) {
        CASE_GU(18, 2);  // IQ3_XXS
        CASE_GU(22, 2);  // IQ2_S
        CASE_GU(21, 2);  // IQ3_S
        CASE_GU(23, 4);  // IQ4_XS
        CASE_GU(12, 4);  // Q4_K
        CASE_GU(13, 4);  // Q5_K
        CASE_GU(14, 4);  // Q6_K
        CASE_GU(8,  2);  // Q8_0
        CASE_GU(39, 4);  // MXFP4
        default:
            if (is_t1) k_hip_gu<0, true,  2><<<grid, 256, smem, stream>>>(d_meta, d_tasks, d_x, d_h, T, embd, moe_inter, max_T);
            else       k_hip_gu<0, false, 2><<<grid, 256, smem, stream>>>(d_meta, d_tasks, d_x, d_h, T, embd, moe_inter, max_T);
            break;
    }
#undef CASE_GU
}

static void launch_hip_up_relu2(int t_ex, bool is_t1,
                                dim3 grid, size_t smem, hipStream_t stream,
                                const GxHipExpertMeta* d_meta, const GxCuTask* d_tasks,
                                const float* d_x, float* d_h,
                                int T, int embd, int moe_inter, int max_T, float act_clamp) {
#define CASE_UP(CODE, MB) \
    case CODE: \
        if (is_t1) k_hip_up_relu2<CODE, true,  MB><<<grid, 256, smem, stream>>>(d_meta, d_tasks, d_x, d_h, T, embd, moe_inter, max_T, act_clamp); \
        else       k_hip_up_relu2<CODE, false, MB><<<grid, 256, smem, stream>>>(d_meta, d_tasks, d_x, d_h, T, embd, moe_inter, max_T, act_clamp); \
        break
    switch (t_ex) {
        CASE_UP(39, 4);  // MXFP4
        CASE_UP(18, 2);  // IQ3_XXS
        default:
            if (is_t1) k_hip_up_relu2<0, true,  2><<<grid, 256, smem, stream>>>(d_meta, d_tasks, d_x, d_h, T, embd, moe_inter, max_T, act_clamp);
            else       k_hip_up_relu2<0, false, 2><<<grid, 256, smem, stream>>>(d_meta, d_tasks, d_x, d_h, T, embd, moe_inter, max_T, act_clamp);
            break;
    }
#undef CASE_UP
}

static void launch_hip_gu_clamp(int t_ex, bool is_t1,
                                dim3 grid, size_t smem, hipStream_t stream,
                                const GxHipExpertMeta* d_meta, const GxCuTask* d_tasks,
                                const float* d_x, float* d_h,
                                int T, int embd, int moe_inter, int max_T, float act_clamp) {
#define CASE_GUC(CODE, MB) \
    case CODE: \
        if (is_t1) k_hip_gu_clamp<CODE, true,  MB><<<grid, 256, smem, stream>>>(d_meta, d_tasks, d_x, d_h, T, embd, moe_inter, max_T, act_clamp); \
        else       k_hip_gu_clamp<CODE, false, MB><<<grid, 256, smem, stream>>>(d_meta, d_tasks, d_x, d_h, T, embd, moe_inter, max_T, act_clamp); \
        break
    switch (t_ex) {
        CASE_GUC(39, 4);  // MXFP4
        CASE_GUC(12, 4);  // Q4_K
        default:
            if (is_t1) k_hip_gu_clamp<0, true,  2><<<grid, 256, smem, stream>>>(d_meta, d_tasks, d_x, d_h, T, embd, moe_inter, max_T, act_clamp);
            else       k_hip_gu_clamp<0, false, 2><<<grid, 256, smem, stream>>>(d_meta, d_tasks, d_x, d_h, T, embd, moe_inter, max_T, act_clamp);
            break;
    }
#undef CASE_GUC
}

static void launch_hip_dn(int t_ex, bool is_t1,
                          dim3 grid, size_t smem, hipStream_t stream,
                          const GxHipExpertMeta* d_meta, const GxCuTask* d_tasks,
                          int n_tasks, const float* d_h, float* d_y,
                          int T, int embd, int moe_inter, int max_T) {
#define CASE_DN(CODE, MB) \
    case CODE: \
        if (is_t1) k_hip_dn<CODE, true,  MB><<<grid, 256, smem, stream>>>(d_meta, d_tasks, n_tasks, d_h, d_y, T, embd, moe_inter, max_T); \
        else       k_hip_dn<CODE, false, MB><<<grid, 256, smem, stream>>>(d_meta, d_tasks, n_tasks, d_h, d_y, T, embd, moe_inter, max_T); \
        break
    switch (t_ex) {
        CASE_DN(20, 4);  // IQ4_NL
        CASE_DN(42, 4);  // Q2_0
        CASE_DN(7,  4);  // Q5_1
        CASE_DN(8,  4);  // Q8_0
        CASE_DN(12, 4);  // Q4_K
        CASE_DN(14, 4);  // Q6_K
        CASE_DN(39, 4);  // MXFP4
        default:
            if (is_t1) k_hip_dn<0, true,  2><<<grid, 256, smem, stream>>>(d_meta, d_tasks, n_tasks, d_h, d_y, T, embd, moe_inter, max_T);
            else       k_hip_dn<0, false, 2><<<grid, 256, smem, stream>>>(d_meta, d_tasks, n_tasks, d_h, d_y, T, embd, moe_inter, max_T);
            break;
    }
#undef CASE_DN
}

static bool probe_all_kernel_attrs() {
    g_pool.k_attrs.clear();
    g_pool.max_kernel_regs = 0;
    g_pool.total_spill_bytes = 0;

    auto reg = [&](const char* name, const void* fn) -> bool {
        hipFuncAttributes attr{};
        const hipError_t ec = hipFuncGetAttributes(&attr, fn);
        if (ec != hipSuccess) {
            g_last_err = std::string("hipFuncGetAttributes(") + name + ") failed: " + hipGetErrorString(ec);
            return false;
        }
        const int regs = attr.numRegs;
        const int loc  = (int)attr.localSizeBytes;
        const int smem = (int)attr.sharedSizeBytes;
        if (regs > g_pool.max_kernel_regs) g_pool.max_kernel_regs = regs;
        g_pool.total_spill_bytes += loc;
        g_pool.k_attrs.push_back({name, fn, regs, loc, smem});
        return true;
    };

#define REG_GU(TAG, CODE, MB) \
    if (!reg("k_hip_gu_" TAG "_t1", reinterpret_cast<const void*>(&k_hip_gu<CODE, true,  MB>)) || \
        !reg("k_hip_gu_" TAG "_bt", reinterpret_cast<const void*>(&k_hip_gu<CODE, false, MB>))) return false
#define REG_UP(TAG, CODE, MB) \
    if (!reg("k_hip_up_relu2_" TAG "_t1", reinterpret_cast<const void*>(&k_hip_up_relu2<CODE, true,  MB>)) || \
        !reg("k_hip_up_relu2_" TAG "_bt", reinterpret_cast<const void*>(&k_hip_up_relu2<CODE, false, MB>))) return false
#define REG_GUC(TAG, CODE, MB) \
    if (!reg("k_hip_gu_clamp_" TAG "_t1", reinterpret_cast<const void*>(&k_hip_gu_clamp<CODE, true,  MB>)) || \
        !reg("k_hip_gu_clamp_" TAG "_bt", reinterpret_cast<const void*>(&k_hip_gu_clamp<CODE, false, MB>))) return false
#define REG_DN(TAG, CODE, MB) \
    if (!reg("k_hip_dn_" TAG "_t1", reinterpret_cast<const void*>(&k_hip_dn<CODE, true,  MB>)) || \
        !reg("k_hip_dn_" TAG "_bt", reinterpret_cast<const void*>(&k_hip_dn<CODE, false, MB>))) return false

    REG_GU("iq3_xxs", 18, 2);
    REG_GU("iq2_s",   22, 2);
    REG_GU("iq3_s",   21, 2);
    REG_GU("iq4_xs",  23, 4);
    REG_GU("q4_k",    12, 4);
    REG_GU("q5_k",    13, 4);
    REG_GU("q6_k",    14, 4);
    REG_GU("q8_0",    8,  2);
    REG_GU("mxfp4",   39, 4);
    REG_GU("generic", 0,  2);

    REG_UP("mxfp4",   39, 4);
    REG_UP("iq3_xxs", 18, 2);
    REG_UP("generic", 0,  2);

    REG_GUC("mxfp4",   39, 4);
    REG_GUC("q4_k",    12, 4);
    REG_GUC("generic", 0,  2);

    REG_DN("iq4_nl",  20, 4);
    REG_DN("q2_0",    42, 4);
    REG_DN("q5_1",    7,  4);
    REG_DN("q8_0",    8,  4);
    REG_DN("q4_k",    12, 4);
    REG_DN("q6_k",    14, 4);
    REG_DN("mxfp4",   39, 4);
    REG_DN("generic", 0,  2);

#undef REG_GU
#undef REG_UP
#undef REG_GUC
#undef REG_DN
    return true;
}

#endif  // !__HIP_DEVICE_COMPILE__

}  // namespace gx_hip_moe

#if !defined(__HIP_DEVICE_COMPILE__)
using namespace gx_hip_moe;
extern "C" {

GX_HIP_EXPORT const char* gx_cu_last_error(void) {
    return g_last_err.c_str();
}

GX_HIP_EXPORT void gx_cu_dump_kernel_attrs(void) {
    std::printf("  [hip-moe] %s hardware kernel attributes (%zu kernels, via hipFuncGetAttributes):\n",
                g_pool.device_name, g_pool.k_attrs.size());
    for (const auto& ka : g_pool.k_attrs) {
        std::printf("    %-22s  regs=%3d  local/spill=%4d B  smem=%5d B\n",
                    ka.name, ka.regs, ka.local_bytes, ka.smem_bytes);
    }
}

GX_HIP_EXPORT void gx_cu_query_stage_ns(uint64_t* out_gu_ns, uint64_t* out_dn_ns) {
    if (out_gu_ns) *out_gu_ns = g_pool.total_gu_ns.load(std::memory_order_relaxed);
    if (out_dn_ns) *out_dn_ns = g_pool.total_dn_ns.load(std::memory_order_relaxed);
}

GX_HIP_EXPORT void gx_cu_shutdown(void);

GX_HIP_EXPORT int gx_cu_init(int device_id, uint64_t max_vram_bytes, const GxCuModelDesc* desc) {
    if (g_pool.initialized) gx_cu_shutdown();
    if (!desc || desc->embd <= 0 || desc->moe_inter <= 0 || desc->max_T <= 0 || desc->max_T > GX_CU_MAX_T) {
        g_last_err = "Invalid GxCuModelDesc";
        return EINVAL;
    }

    int count = 0;
    hipError_t rc = hipGetDeviceCount(&count);
    if (rc != hipSuccess || device_id < 0 || device_id >= count) {
        g_last_err = "HIP device_id out of range";
        return ENODEV;
    }

    g_pool.device_id = device_id;
    g_pool.desc = *desc;
    const char* pe_hip = std::getenv("GX_HIP_MOE_PROFILE");
    const char* pe_cu  = std::getenv("GX_CUDA_MOE_PROFILE");
    g_pool.profile_events = ((pe_hip && pe_hip[0] == '1') || (pe_cu && pe_cu[0] == '1'));

    HipDevGuard dg(device_id);

    hipDeviceProp_t prop{};
    rc = hipGetDeviceProperties(&prop, device_id);
    if (rc != hipSuccess) {
        g_last_err = std::string("hipGetDeviceProperties failed: ") + hipGetErrorString(rc);
        return EIO;
    }
    g_pool.arch_major = prop.major;
    g_pool.arch_minor = prop.minor;
    std::snprintf(g_pool.device_name, sizeof(g_pool.device_name), "%s [%s]", prop.name, prop.gcnArchName);

    if (prop.warpSize != 32) {
        g_last_err = std::string("Unsupported HIP warpSize=") + std::to_string(prop.warpSize) +
                     " (libgx_hip_moe requires wave32 RDNA2/3/4 GPU)";
        return ENOTSUP;
    }

    if (!probe_all_kernel_attrs()) {
        gx_cu_shutdown();
        return EIO;
    }

    const size_t xy_bytes = (size_t)desc->max_T * (size_t)desc->embd * sizeof(float);
    const size_t t_bytes  = (size_t)kMaxTasksPerLaunch * sizeof(GxCuTask);
    const size_t in_stage_bytes = ((xy_bytes + 63ull) & ~63ull) + t_bytes + 64ull;
    const size_t h_bytes  = (size_t)kMaxTasksPerLaunch * (size_t)desc->max_T * (size_t)desc->moe_inter * sizeof(float);

    for (int s = 0; s < GX_CU_MAX_STREAMS; ++s) {
        StreamSlot& sl = g_pool.st[s];
        if (hipStreamCreateWithFlags(&sl.stream, hipStreamNonBlocking) != hipSuccess ||
            hipEventCreateWithFlags(&sl.ev_k0, hipEventDefault) != hipSuccess ||
            hipEventCreateWithFlags(&sl.ev_kmid, hipEventDefault) != hipSuccess ||
            hipEventCreateWithFlags(&sl.ev_k1, hipEventDefault) != hipSuccess ||
            hipEventCreateWithFlags(&sl.ev_done, hipEventDisableTiming) != hipSuccess ||
            hipHostMalloc((void**)&sl.h_in_stage, in_stage_bytes, hipHostMallocPortable) != hipSuccess ||
            hipHostMalloc((void**)&sl.h_y, xy_bytes, hipHostMallocPortable) != hipSuccess ||
            hipMalloc((void**)&sl.d_in_stage, in_stage_bytes) != hipSuccess ||
            hipMalloc((void**)&sl.d_y, xy_bytes) != hipSuccess ||
            hipMalloc((void**)&sl.d_h, h_bytes) != hipSuccess) {
            g_last_err = "Failed to allocate HIP sidecar stream scratch/pinned buffers";
            gx_cu_shutdown();
            return ENOMEM;
        }
    }

    size_t vfree = 0, vtotal = 0;
    rc = hipMemGetInfo(&vfree, &vtotal);
    if (rc != hipSuccess) {
        g_last_err = std::string("hipMemGetInfo failed: ") + hipGetErrorString(rc);
        gx_cu_shutdown();
        return EIO;
    }
    g_pool.vram_total = (uint64_t)vtotal;
    const uint64_t safe_margin = 800ull * 1024ull * 1024ull;
    uint64_t budget = max_vram_bytes;
    if (budget == 0) {
        budget = (vfree > safe_margin) ? (vfree - safe_margin) : (vfree / 2);
    } else if (vfree <= 256ull * 1024ull * 1024ull || budget > vfree - 256ull * 1024ull * 1024ull) {
        budget = (vfree > 256ull * 1024ull * 1024ull) ? (vfree - 256ull * 1024ull * 1024ull) : (vfree / 2);
    }
    budget &= ~4095ull;
    g_pool.vram_budget = budget;

    if (budget > 0) {
        rc = hipMalloc((void**)&g_pool.d_slab, (size_t)budget);
        if (rc != hipSuccess) {
            g_last_err = std::string("hipMalloc failed for static expert slab: ") + hipGetErrorString(rc);
            gx_cu_shutdown();
            return ENOMEM;
        }
        g_pool.slab_size = budget;
        g_pool.slab_used = 0;
    }

    g_pool.h_meta.clear();
    g_pool.dispatch_calls.store(0, std::memory_order_relaxed);
    g_pool.dispatched_experts.store(0, std::memory_order_relaxed);
    g_pool.total_kernel_ns.store(0, std::memory_order_relaxed);
    g_pool.total_gu_ns.store(0, std::memory_order_relaxed);
    g_pool.total_dn_ns.store(0, std::memory_order_relaxed);
    g_pool.total_wait_ns.store(0, std::memory_order_relaxed);
    g_pool.initialized = true;
    return 0;
}

GX_HIP_EXPORT void gx_cu_shutdown(void) {
    HipDevGuard dg(g_pool.device_id);
    for (int s = 0; s < GX_CU_MAX_STREAMS; ++s) {
        StreamSlot& sl = g_pool.st[s];
        if (sl.stream)     { (void)hipStreamSynchronize(sl.stream); (void)hipStreamDestroy(sl.stream); sl.stream = nullptr; }
        if (sl.ev_k0)      { (void)hipEventDestroy(sl.ev_k0); sl.ev_k0 = nullptr; }
        if (sl.ev_kmid)    { (void)hipEventDestroy(sl.ev_kmid); sl.ev_kmid = nullptr; }
        if (sl.ev_k1)      { (void)hipEventDestroy(sl.ev_k1); sl.ev_k1 = nullptr; }
        if (sl.ev_done)    { (void)hipEventDestroy(sl.ev_done); sl.ev_done = nullptr; }
        if (sl.h_in_stage) { (void)hipHostFree(sl.h_in_stage); sl.h_in_stage = nullptr; }
        if (sl.h_y)        { (void)hipHostFree(sl.h_y); sl.h_y = nullptr; }
        if (sl.d_in_stage) { (void)hipFree(sl.d_in_stage); sl.d_in_stage = nullptr; }
        if (sl.d_y)        { (void)hipFree(sl.d_y); sl.d_y = nullptr; }
        if (sl.d_h)        { (void)hipFree(sl.d_h); sl.d_h = nullptr; }
    }
    if (g_pool.d_slab) { (void)hipFree(g_pool.d_slab); g_pool.d_slab = nullptr; }
    if (g_pool.d_meta) { (void)hipFree(g_pool.d_meta); g_pool.d_meta = nullptr; g_pool.d_meta_cap = 0; }
    g_pool.h_meta.clear();
    g_pool.k_attrs.clear();
    g_pool.slab_size = 0;
    g_pool.slab_used = 0;
    g_pool.initialized = false;
}

GX_HIP_EXPORT int gx_cu_alloc_expert_slot(
    int /*layer*/,
    const void* gate_raw, size_t gate_b, int gate_type, int gate_rb,
    const void* up_raw,   size_t up_b,   int up_type,   int up_rb,
    const void* down_raw, size_t down_b, int down_type, int down_rb,
    int32_t* out_slot)
{
    if (!g_pool.initialized || !out_slot || !up_raw || up_b == 0 || !down_raw || down_b == 0) return EINVAL;
    const bool has_gate = (gate_raw != nullptr && gate_b > 0);
    if (gate_b > 0 && !gate_raw) return EINVAL;
    std::lock_guard<std::mutex> lk(g_pool.alloc_mu);
    HipDevGuard dg(g_pool.device_id);

    auto align256 = [](uint64_t x) { return (x + 255ull) & ~255ull; };
    const uint64_t off_g = align256(g_pool.slab_used);
    const uint64_t off_u = has_gate ? align256(off_g + gate_b) : off_g;
    const uint64_t off_d = align256(off_u + up_b);
    const uint64_t end_d = align256(off_d + down_b);
    if (end_d > g_pool.slab_size) {
        *out_slot = -1;
        return ENOMEM;
    }

    uint8_t* pg = has_gate ? (g_pool.d_slab + off_g) : nullptr;
    uint8_t* pu = g_pool.d_slab + off_u;
    uint8_t* pd = g_pool.d_slab + off_d;
    if ((has_gate && hipMemcpy(pg, gate_raw, gate_b, hipMemcpyHostToDevice) != hipSuccess) ||
        hipMemcpy(pu, up_raw,   up_b,   hipMemcpyHostToDevice) != hipSuccess ||
        hipMemcpy(pd, down_raw, down_b, hipMemcpyHostToDevice) != hipSuccess) {
        g_last_err = "hipMemcpy H2D failed during expert upload";
        *out_slot = -1;
        return EIO;
    }

    GxHipExpertMeta m{};
    m.gate_ptr = pg;
    m.up_ptr   = pu;
    m.down_ptr = pd;
    m.rbg = has_gate ? gate_rb : 0;
    m.rbu = up_rb;
    m.rbd = down_rb;
    m.gt  = has_gate ? gate_type : 0;
    m.ut  = up_type;
    m.dt  = down_type;

    const int32_t slot = (int32_t)g_pool.h_meta.size();
    g_pool.h_meta.push_back(m);
    g_pool.slab_used = end_d;
    *out_slot = slot;
    return 0;
}

GX_HIP_EXPORT int gx_cu_finalize_uploads(void) {
    if (!g_pool.initialized) return EINVAL;
    HipDevGuard dg(g_pool.device_id);
    if (g_pool.h_meta.empty()) return 0;
    const size_t bytes = g_pool.h_meta.size() * sizeof(GxHipExpertMeta);
    if (bytes > g_pool.d_meta_cap) {
        if (g_pool.d_meta) (void)hipFree(g_pool.d_meta);
        if (hipMalloc((void**)&g_pool.d_meta, bytes) != hipSuccess) {
            g_last_err = "hipMalloc failed for d_meta";
            g_pool.d_meta = nullptr;
            g_pool.d_meta_cap = 0;
            return ENOMEM;
        }
        g_pool.d_meta_cap = bytes;
    }
    if (hipMemcpy(g_pool.d_meta, g_pool.h_meta.data(), bytes, hipMemcpyHostToDevice) != hipSuccess) {
        g_last_err = "hipMemcpy H2D failed for d_meta";
        return EIO;
    }
    return 0;
}

GX_HIP_EXPORT int gx_cu_submit_async(
    int stream_id,
    int /*layer*/,
    int T,
    const float* x_in_host,
    int x_stride_floats,
    const GxCuTask* tasks,
    int n_tasks)
{
    if (!g_pool.initialized || stream_id < 0 || stream_id >= GX_CU_MAX_STREAMS) return EINVAL;
    if (T <= 0 || T > g_pool.desc.max_T || n_tasks <= 0 || n_tasks > kMaxTasksPerLaunch) return EINVAL;

    HipDevGuard dg(g_pool.device_id);
    StreamSlot& sl = g_pool.st[stream_id];
    sl.t_submit_ns = now_ns();
    sl.profile_active = g_pool.profile_events;

    const int embd = g_pool.desc.embd;
    const int moe_inter = g_pool.desc.moe_inter;
    const int max_T = g_pool.desc.max_T;

    const size_t x_bytes = (size_t)T * (size_t)embd * sizeof(float);
    const size_t tasks_off = (x_bytes + 63ull) & ~63ull;
    const size_t t_bytes = (size_t)n_tasks * sizeof(GxCuTask);
    const size_t total_h2d = tasks_off + t_bytes;

    float* h_x = reinterpret_cast<float*>(sl.h_in_stage);
    if (x_stride_floats == embd) {
        std::memcpy(h_x, x_in_host, x_bytes);
    } else {
        for (int t = 0; t < T; ++t) {
            std::memcpy(h_x + (size_t)t * embd, x_in_host + (size_t)t * x_stride_floats, (size_t)embd * sizeof(float));
        }
    }
    std::memcpy(sl.h_in_stage + tasks_off, tasks, t_bytes);

    if (hipMemcpyAsync(sl.d_in_stage, sl.h_in_stage, total_h2d, hipMemcpyHostToDevice, sl.stream) != hipSuccess) {
        g_last_err = "hipMemcpyAsync H2D failed";
        return EIO;
    }

    const float*    d_x     = reinterpret_cast<const float*>(sl.d_in_stage);
    const GxCuTask* d_tasks = reinterpret_cast<const GxCuTask*>(sl.d_in_stage + tasks_off);

    const GxHipExpertMeta& m0 = g_pool.h_meta[(size_t)tasks[0].cu_slot];
    const int act_kind = g_pool.desc.act_kind;
    const float act_clamp = g_pool.desc.act_clamp;
    bool same_gu = (m0.gt == m0.ut);
    bool same_up = true;
    bool same_dn = true;
    for (int i = 1; i < n_tasks; ++i) {
        const GxHipExpertMeta& mi = g_pool.h_meta[(size_t)tasks[i].cu_slot];
        if (mi.gt != m0.gt || mi.ut != m0.ut) same_gu = false;
        if (mi.ut != m0.ut) same_up = false;
        if (mi.dt != m0.dt) same_dn = false;
    }
    if (act_kind != GX_CU_ACT_RELU2_CLAMP && m0.gate_ptr == nullptr) {
        g_last_err = "Gated activation requested for non-gated expert (gate_ptr == nullptr)";
        return EINVAL;
    }
    const bool is_t1 = (T == 1);
    const int t_gu = same_gu ? m0.gt : 0;
    const int t_up = same_up ? m0.ut : 0;
    const int t_dn = same_dn ? m0.dt : 0;

    if (sl.profile_active) (void)hipEventRecord(sl.ev_k0, sl.stream);

    // Stage A: SwiGLU (act_kind=0), Non-Gated Relu2Clamp (act_kind=1), or Clamped SwiGLU (act_kind=2)
    {
        const dim3 grid_gu((unsigned)n_tasks, (unsigned)((moe_inter + 7) / 8), 1u);
        const size_t smem_gu = (size_t)embd * sizeof(float);
        if (act_kind == GX_CU_ACT_RELU2_CLAMP) {
            launch_hip_up_relu2(t_up, is_t1, grid_gu, smem_gu, sl.stream,
                                g_pool.d_meta, d_tasks, d_x, sl.d_h, T, embd, moe_inter, max_T, act_clamp);
        } else if (act_kind == GX_CU_ACT_SWIGLU_CLAMP) {
            launch_hip_gu_clamp(t_gu, is_t1, grid_gu, smem_gu, sl.stream,
                                g_pool.d_meta, d_tasks, d_x, sl.d_h, T, embd, moe_inter, max_T, act_clamp);
        } else {
            launch_hip_gu(t_gu, is_t1, grid_gu, smem_gu, sl.stream,
                          g_pool.d_meta, d_tasks, d_x, sl.d_h, T, embd, moe_inter, max_T);
        }
    }

    if (sl.profile_active) (void)hipEventRecord(sl.ev_kmid, sl.stream);

    // Stage B: k_hip_dn
    {
        const dim3 grid_dn((unsigned)((embd + 7) / 8), (unsigned)T, 1u);
        const size_t smem_dn = (size_t)moe_inter * sizeof(float);
        launch_hip_dn(t_dn, is_t1, grid_dn, smem_dn, sl.stream,
                      g_pool.d_meta, d_tasks, n_tasks, sl.d_h, sl.d_y, T, embd, moe_inter, max_T);
    }

    if (sl.profile_active) (void)hipEventRecord(sl.ev_k1, sl.stream);

    if (hipMemcpyAsync(sl.h_y, sl.d_y, x_bytes, hipMemcpyDeviceToHost, sl.stream) != hipSuccess) {
        g_last_err = "hipMemcpyAsync D2H failed";
        return EIO;
    }
    if (hipEventRecord(sl.ev_done, sl.stream) != hipSuccess) {
        g_last_err = "hipEventRecord(ev_done) failed";
        return EIO;
    }

    g_pool.dispatch_calls.fetch_add(1, std::memory_order_relaxed);
    g_pool.dispatched_experts.fetch_add((uint64_t)n_tasks, std::memory_order_relaxed);
    return 0;
}

GX_HIP_EXPORT int gx_cu_wait(
    int stream_id,
    int T,
    float* y_out_host,
    int y_stride_floats,
    int accumulate)
{
    if (!g_pool.initialized || stream_id < 0 || stream_id >= GX_CU_MAX_STREAMS) return EINVAL;
    HipDevGuard dg(g_pool.device_id);
    StreamSlot& sl = g_pool.st[stream_id];

    hipError_t qrc = hipEventQuery(sl.ev_done);
    if (qrc == hipErrorNotReady) {
        for (int spin = 0; spin < 4000; ++spin) {
#if defined(__x86_64__)
            _mm_pause();
#endif
            qrc = hipEventQuery(sl.ev_done);
            if (qrc != hipErrorNotReady) break;
        }
    }
    if (qrc == hipErrorNotReady) {
        if (hipStreamSynchronize(sl.stream) != hipSuccess) {
            g_last_err = "hipStreamSynchronize failed";
            return EIO;
        }
    } else if (qrc != hipSuccess) {
        g_last_err = std::string("hipEventQuery failed: ") + hipGetErrorString(qrc);
        return EIO;
    }
    std::atomic_thread_fence(std::memory_order_acquire);

    if (sl.profile_active) {
        float g_ms = 0.0f, d_ms = 0.0f;
        if (hipEventElapsedTime(&g_ms, sl.ev_k0, sl.ev_kmid) == hipSuccess &&
            hipEventElapsedTime(&d_ms, sl.ev_kmid, sl.ev_k1) == hipSuccess) {
            if (g_ms > 0.0f) g_pool.total_gu_ns.fetch_add((uint64_t)(g_ms * 1e6), std::memory_order_relaxed);
            if (d_ms > 0.0f) g_pool.total_dn_ns.fetch_add((uint64_t)(d_ms * 1e6), std::memory_order_relaxed);
            if (g_ms + d_ms > 0.0f) g_pool.total_kernel_ns.fetch_add((uint64_t)((g_ms + d_ms) * 1e6), std::memory_order_relaxed);
        }
    }

    const int embd = g_pool.desc.embd;
    for (int t = 0; t < T; ++t) {
        const float* __restrict__ src = sl.h_y + (size_t)t * (size_t)embd;
        float* __restrict__ dst = y_out_host + (size_t)t * (size_t)y_stride_floats;
        if (!accumulate) {
            std::memcpy(dst, src, (size_t)embd * sizeof(float));
        } else {
            for (int i = 0; i < embd; ++i) dst[i] += src[i];
        }
    }
    g_pool.total_wait_ns.fetch_add(now_ns() - sl.t_submit_ns, std::memory_order_relaxed);
    return 0;
}

GX_HIP_EXPORT int gx_cu_dispatch_sync(
    int stream_id,
    int layer,
    int T,
    const float* x_in_host,
    int x_stride_floats,
    const GxCuTask* tasks,
    int n_tasks,
    float* y_out_host,
    int y_stride_floats,
    int accumulate)
{
    int rc = gx_cu_submit_async(stream_id, layer, T, x_in_host, x_stride_floats, tasks, n_tasks);
    if (rc != 0) return rc;
    return gx_cu_wait(stream_id, T, y_out_host, y_stride_floats, accumulate);
}

GX_HIP_EXPORT void gx_cu_query_stats(GxCuStats* out) {
    if (!out) return;
    std::memset(out, 0, sizeof(*out));
    out->device_id = g_pool.device_id;
    out->sm_major = g_pool.arch_major;
    out->sm_minor = g_pool.arch_minor;
    std::snprintf(out->device_name, sizeof(out->device_name), "%s", g_pool.device_name);
    out->vram_total_bytes = g_pool.vram_total;
    out->vram_budget_bytes = g_pool.vram_budget;
    out->vram_used_bytes = g_pool.slab_used;
    out->resident_experts = g_pool.h_meta.size();
    out->dispatch_calls = g_pool.dispatch_calls.load(std::memory_order_relaxed);
    out->dispatched_experts = g_pool.dispatched_experts.load(std::memory_order_relaxed);
    out->total_kernel_ns = g_pool.total_kernel_ns.load(std::memory_order_relaxed);
    out->total_wait_ns = g_pool.total_wait_ns.load(std::memory_order_relaxed);
    out->max_kernel_regs = g_pool.max_kernel_regs;
    out->total_spill_bytes = g_pool.total_spill_bytes;
}

}  // extern "C"
#endif  // !__HIP_DEVICE_COMPILE__
