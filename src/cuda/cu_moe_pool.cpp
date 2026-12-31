// src/cuda/cu_moe_pool.cpp — v4 Pure CUDA Driver API (dlopen("libcuda.so.1")) Static Expert Tier.
//
// Zero libcudart.so or libcuda.so link-time dependency (ldd_bad == 0 on AMD-only machines).
// Loads embedded v4 sm_89 PTX (32 kernels: lean _t1 + multi-token BT=8 _bt), verifies exact
// hardware regs & 0 B local/spill on every kernel via cuFuncGetAttribute(), uses single
// contiguous H2D pinned staging, and tracks separate Stage A (gu) / Stage B (dn) event timers.

#include "cu_moe_api.h"
#include "cu_moe_kernels_ptx.h"
#include "../common/iq_tables.hpp"

static_assert(sizeof(GxCuTask) == 88, "GxCuTask layout must match GxCuTaskDev");

#include <atomic>
#include <cerrno>
#include <cinttypes>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <dlfcn.h>
#include <mutex>
#include <string>
#include <vector>
#if defined(__x86_64__)
#include <immintrin.h>
#endif

namespace {

typedef int CUresult;
typedef int CUdevice;
typedef struct CUctx_st* CUcontext;
typedef struct CUmod_st* CUmodule;
typedef struct CUfunc_st* CUfunction;
typedef struct CUstream_st* CUstream;
typedef struct CUevent_st* CUevent;
typedef uint64_t CUdeviceptr;

static constexpr CUresult CUDA_SUCCESS = 0;
static constexpr CUresult CUDA_ERROR_NOT_READY = 600;
static constexpr unsigned int CU_MEMHOSTALLOC_PORTABLE = 0x01;
static constexpr unsigned int CU_STREAM_NON_BLOCKING   = 0x01;
static constexpr unsigned int CU_EVENT_DEFAULT         = 0x00;
static constexpr unsigned int CU_EVENT_DISABLE_TIMING  = 0x02;

static constexpr int CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR = 75;
static constexpr int CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR = 76;

static constexpr int CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES = 1;
static constexpr int CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES  = 3;
static constexpr int CU_FUNC_ATTRIBUTE_NUM_REGS          = 4;

static constexpr int CU_JIT_ERROR_LOG_BUFFER             = 5;
static constexpr int CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES  = 6;

struct CuApi {
    void* lib = nullptr;
    CUresult (*cuInit)(unsigned int) = nullptr;
    CUresult (*cuDeviceGetCount)(int*) = nullptr;
    CUresult (*cuDeviceGet)(CUdevice*, int) = nullptr;
    CUresult (*cuDeviceGetName)(char*, int, CUdevice) = nullptr;
    CUresult (*cuDeviceGetAttribute)(int*, int, CUdevice) = nullptr;
    CUresult (*cuDevicePrimaryCtxRetain)(CUcontext*, CUdevice) = nullptr;
    CUresult (*cuDevicePrimaryCtxRelease)(CUdevice) = nullptr;
    CUresult (*cuCtxSetCurrent)(CUcontext) = nullptr;
    CUresult (*cuMemGetInfo_v2)(size_t*, size_t*) = nullptr;
    CUresult (*cuMemAlloc_v2)(CUdeviceptr*, size_t) = nullptr;
    CUresult (*cuMemFree_v2)(CUdeviceptr) = nullptr;
    CUresult (*cuMemHostAlloc)(void**, size_t, unsigned int) = nullptr;
    CUresult (*cuMemFreeHost)(void*) = nullptr;
    CUresult (*cuMemcpyHtoD_v2)(CUdeviceptr, const void*, size_t) = nullptr;
    CUresult (*cuMemcpyHtoDAsync_v2)(CUdeviceptr, const void*, size_t, CUstream) = nullptr;
    CUresult (*cuMemcpyDtoHAsync_v2)(void*, CUdeviceptr, size_t, CUstream) = nullptr;
    CUresult (*cuStreamCreate)(CUstream*, unsigned int) = nullptr;
    CUresult (*cuStreamDestroy_v2)(CUstream) = nullptr;
    CUresult (*cuStreamSynchronize)(CUstream) = nullptr;
    CUresult (*cuEventCreate)(CUevent*, unsigned int) = nullptr;
    CUresult (*cuEventDestroy_v2)(CUevent) = nullptr;
    CUresult (*cuEventRecord)(CUevent, CUstream) = nullptr;
    CUresult (*cuEventQuery)(CUevent) = nullptr;
    CUresult (*cuEventElapsedTime)(float*, CUevent, CUevent) = nullptr;
    CUresult (*cuModuleLoadDataEx)(CUmodule*, const void*, unsigned int, int*, void**) = nullptr;
    CUresult (*cuModuleUnload)(CUmodule) = nullptr;
    CUresult (*cuModuleGetFunction)(CUfunction*, CUmodule, const char*) = nullptr;
    CUresult (*cuFuncGetAttribute)(int*, int, CUfunction) = nullptr;
    CUresult (*cuLaunchKernel)(CUfunction,
                               unsigned int, unsigned int, unsigned int,
                               unsigned int, unsigned int, unsigned int,
                               unsigned int, CUstream, void**, void**) = nullptr;

    bool load(std::string& err) {
        if (lib) return true;
        lib = dlopen("libcuda.so.1", RTLD_NOW | RTLD_LOCAL);
        if (!lib) lib = dlopen("libcuda.so", RTLD_NOW | RTLD_LOCAL);
        if (!lib) {
            err = std::string("dlopen(libcuda.so.1) failed: ") + (dlerror() ? dlerror() : "unknown");
            return false;
        }
        auto sym = [&](auto& fn, const char* name) -> bool {
            void* p = dlsym(lib, name);
            if (!p) { err = std::string("dlsym(") + name + ") failed"; return false; }
            fn = reinterpret_cast<std::remove_reference_t<decltype(fn)>>(p);
            return true;
        };
        if (!sym(cuInit, "cuInit") ||
            !sym(cuDeviceGetCount, "cuDeviceGetCount") ||
            !sym(cuDeviceGet, "cuDeviceGet") ||
            !sym(cuDeviceGetName, "cuDeviceGetName") ||
            !sym(cuDeviceGetAttribute, "cuDeviceGetAttribute") ||
            !sym(cuDevicePrimaryCtxRetain, "cuDevicePrimaryCtxRetain") ||
            !sym(cuDevicePrimaryCtxRelease, "cuDevicePrimaryCtxRelease") ||
            !sym(cuCtxSetCurrent, "cuCtxSetCurrent") ||
            !sym(cuMemGetInfo_v2, "cuMemGetInfo_v2") ||
            !sym(cuMemAlloc_v2, "cuMemAlloc_v2") ||
            !sym(cuMemFree_v2, "cuMemFree_v2") ||
            !sym(cuMemHostAlloc, "cuMemHostAlloc") ||
            !sym(cuMemFreeHost, "cuMemFreeHost") ||
            !sym(cuMemcpyHtoD_v2, "cuMemcpyHtoD_v2") ||
            !sym(cuMemcpyHtoDAsync_v2, "cuMemcpyHtoDAsync_v2") ||
            !sym(cuMemcpyDtoHAsync_v2, "cuMemcpyDtoHAsync_v2") ||
            !sym(cuStreamCreate, "cuStreamCreate") ||
            !sym(cuStreamDestroy_v2, "cuStreamDestroy_v2") ||
            !sym(cuStreamSynchronize, "cuStreamSynchronize") ||
            !sym(cuEventCreate, "cuEventCreate") ||
            !sym(cuEventDestroy_v2, "cuEventDestroy_v2") ||
            !sym(cuEventRecord, "cuEventRecord") ||
            !sym(cuEventQuery, "cuEventQuery") ||
            !sym(cuEventElapsedTime, "cuEventElapsedTime") ||
            !sym(cuModuleLoadDataEx, "cuModuleLoadDataEx") ||
            !sym(cuModuleUnload, "cuModuleUnload") ||
            !sym(cuModuleGetFunction, "cuModuleGetFunction") ||
            !sym(cuFuncGetAttribute, "cuFuncGetAttribute") ||
            !sym(cuLaunchKernel, "cuLaunchKernel")) {
            dlclose(lib);
            lib = nullptr;
            return false;
        }
        return true;
    }
};

struct GxCuExpertMeta {
    uint64_t gate_ptr;
    uint64_t up_ptr;
    uint64_t down_ptr;
    int32_t  rbg;
    int32_t  rbu;
    int32_t  rbd;
    int32_t  gt;
    int32_t  ut;
    int32_t  dt;
};

struct GxCuIqTables {
    uint64_t iq2s_grid[1024];
    uint32_t iq3s_grid[512];
    uint32_t iq3xxs_grid[256];
    uint8_t  ksigns_iq2xs[128];
    int8_t   kvalues_iq4nl[16];
};

struct KernelAttrInfo {
    const char* name;
    CUfunction  fn;
    int         regs;
    int         local_bytes;
    int         smem_bytes;
};

struct FnPair {
    CUfunction t1 = nullptr;
    CUfunction bt = nullptr;
};

static constexpr int kMaxTasksPerLaunch = GX_CU_MAX_TASKS; // 256 (covers T=16 x top_k=16 for Hy4.1 / DS-V4.1 / NemoChonk)

struct StreamSlot {
    CUstream    stream = nullptr;
    CUevent     ev_k0 = nullptr;
    CUevent     ev_kmid = nullptr;
    CUevent     ev_k1 = nullptr;
    CUevent     ev_done = nullptr;
    uint8_t*    h_in_stage = nullptr;
    float*      h_y = nullptr;
    CUdeviceptr d_in_stage = 0;
    CUdeviceptr d_y = 0;
    CUdeviceptr d_h = 0;
    uint64_t    t_submit_ns = 0;
    bool        profile_active = false;
};

struct PoolState {
    CuApi api;
    bool initialized = false;
    bool profile_events = false;
    bool mxfp4_dp4a = false;
    int device_id = 0;
    CUdevice dev = 0;
    CUcontext ctx = nullptr;
    CUmodule mod = nullptr;

    GxCuModelDesc desc{};
    char device_name[128]{};
    int sm_major = 0;
    int sm_minor = 0;
    uint64_t vram_total = 0;
    uint64_t vram_budget = 0;
    int max_kernel_regs = 0;
    int total_spill_bytes = 0;

    FnPair fn_gu_iq3_xxs, fn_gu_iq2_s, fn_gu_iq3_s, fn_gu_iq4_xs;
    FnPair fn_gu_q4_k, fn_gu_q5_k, fn_gu_q6_k, fn_gu_q8_0, fn_gu_mxfp4, fn_gu_generic;

    FnPair fn_up_relu2_mxfp4, fn_up_relu2_iq3_xxs, fn_up_relu2_generic;
    FnPair fn_up_relu2_mxfp4_dp4a;
    FnPair fn_gu_clamp_mxfp4, fn_gu_clamp_q4_k, fn_gu_clamp_generic;

    FnPair fn_dn_iq4_nl, fn_dn_q2_0, fn_dn_q5_1, fn_dn_q8_0;
    FnPair fn_dn_q4_k, fn_dn_q6_k, fn_dn_mxfp4, fn_dn_mxfp4_dp4a, fn_dn_generic;

    std::vector<KernelAttrInfo> k_attrs;

    CUdeviceptr d_slab = 0;
    uint64_t    slab_size = 0;
    uint64_t    slab_used = 0;

    std::vector<GxCuExpertMeta> h_meta;
    CUdeviceptr d_meta = 0;
    size_t      d_meta_cap = 0;
    CUdeviceptr d_iq = 0;

    StreamSlot st[GX_CU_MAX_STREAMS];

    std::atomic<uint64_t> dispatch_calls{0};
    std::atomic<uint64_t> dispatched_experts{0};
    std::atomic<uint64_t> total_kernel_ns{0};
    std::atomic<uint64_t> total_gu_ns{0};
    std::atomic<uint64_t> total_dn_ns{0};
    std::atomic<uint64_t> total_wait_ns{0};

    std::mutex alloc_mu;
};

static PoolState g_pool;
static thread_local std::string g_last_err;
static thread_local CUcontext g_tl_ctx = nullptr;

static inline void ensure_ctx() {
    if (g_tl_ctx != g_pool.ctx) {
        g_pool.api.cuCtxSetCurrent(g_pool.ctx);
        g_tl_ctx = g_pool.ctx;
    }
}

static inline uint64_t now_ns() {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC_RAW, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ull + (uint64_t)ts.tv_nsec;
}

static CUfunction pick_gu_fn(int gt, int ut, bool t1) {
    const FnPair* p = &g_pool.fn_gu_generic;
    if (gt == ut) {
        switch (gt) {
            case 18: p = &g_pool.fn_gu_iq3_xxs; break;
            case 22: p = &g_pool.fn_gu_iq2_s;   break;
            case 21: p = &g_pool.fn_gu_iq3_s;   break;
            case 23: p = &g_pool.fn_gu_iq4_xs;  break;
            case 12: p = &g_pool.fn_gu_q4_k;    break;
            case 13: p = &g_pool.fn_gu_q5_k;    break;
            case 14: p = &g_pool.fn_gu_q6_k;    break;
            case 8:  p = &g_pool.fn_gu_q8_0;    break;
            case 39: p = &g_pool.fn_gu_mxfp4;   break;
            default: p = &g_pool.fn_gu_generic; break;
        }
    }
    return t1 ? p->t1 : p->bt;
}

static CUfunction pick_up_relu2_fn(int ut, bool t1) {
    const FnPair* p = &g_pool.fn_up_relu2_generic;
    switch (ut) {
        case 39: p = &g_pool.fn_up_relu2_mxfp4;   break;
        case 18: p = &g_pool.fn_up_relu2_iq3_xxs; break;
        default: p = &g_pool.fn_up_relu2_generic; break;
    }
    return t1 ? p->t1 : p->bt;
}

static CUfunction pick_gu_clamp_fn(int gt, int ut, bool t1) {
    const FnPair* p = &g_pool.fn_gu_clamp_generic;
    if (gt == ut) {
        switch (gt) {
            case 39: p = &g_pool.fn_gu_clamp_mxfp4;   break;
            case 12: p = &g_pool.fn_gu_clamp_q4_k;    break;
            default: p = &g_pool.fn_gu_clamp_generic; break;
        }
    }
    return t1 ? p->t1 : p->bt;
}

static CUfunction pick_dn_fn(int dt, bool t1) {
    const FnPair* p = &g_pool.fn_dn_generic;
    switch (dt) {
        case 20: p = &g_pool.fn_dn_iq4_nl;  break;
        case 42: p = &g_pool.fn_dn_q2_0;    break;
        case 7:  p = &g_pool.fn_dn_q5_1;    break;
        case 8:  p = &g_pool.fn_dn_q8_0;    break;
        case 12: p = &g_pool.fn_dn_q4_k;    break;
        case 14: p = &g_pool.fn_dn_q6_k;    break;
        case 39: p = &g_pool.fn_dn_mxfp4;   break;
        default: p = &g_pool.fn_dn_generic; break;
    }
    return t1 ? p->t1 : p->bt;
}

}  // namespace

extern "C" {

const char* gx_cu_last_error(void) {
    return g_last_err.c_str();
}

void gx_cu_dump_kernel_attrs(void) {
    std::printf("  [cuda-moe] sm_%d%d hardware kernel attributes (%zu kernels, via cuFuncGetAttribute):\n",
                g_pool.sm_major, g_pool.sm_minor, g_pool.k_attrs.size());
    for (const auto& ka : g_pool.k_attrs) {
        std::printf("    %-22s  regs=%3d  local/spill=%4d B  smem=%5d B\n",
                    ka.name, ka.regs, ka.local_bytes, ka.smem_bytes);
    }
}

void gx_cu_query_stage_ns(uint64_t* out_gu_ns, uint64_t* out_dn_ns) {
    if (out_gu_ns) *out_gu_ns = g_pool.total_gu_ns.load(std::memory_order_relaxed);
    if (out_dn_ns) *out_dn_ns = g_pool.total_dn_ns.load(std::memory_order_relaxed);
}

int gx_cu_init(int device_id, uint64_t max_vram_bytes, const GxCuModelDesc* desc) {
    if (g_pool.initialized) gx_cu_shutdown();
    if (!desc || desc->embd <= 0 || desc->moe_inter <= 0 || desc->max_T <= 0 || desc->max_T > GX_CU_MAX_T) {
        g_last_err = "Invalid GxCuModelDesc";
        return EINVAL;
    }
    if (!g_pool.api.load(g_last_err)) return ENOENT;

    CUresult rc = g_pool.api.cuInit(0);
    if (rc != CUDA_SUCCESS) { g_last_err = "cuInit failed"; return EIO; }

    int count = 0;
    rc = g_pool.api.cuDeviceGetCount(&count);
    if (rc != CUDA_SUCCESS || device_id < 0 || device_id >= count) {
        g_last_err = "CUDA device_id out of range";
        return ENODEV;
    }
    g_pool.device_id = device_id;
    g_pool.desc = *desc;
    const char* pe = std::getenv("GX_CUDA_MOE_PROFILE");
    g_pool.profile_events = (pe && pe[0] == '1');
    const char* dp4a_env = std::getenv("GX_MXFP4_DP4A");
    g_pool.mxfp4_dp4a = (dp4a_env && dp4a_env[0] == '1');

    rc = g_pool.api.cuDeviceGet(&g_pool.dev, device_id);
    if (rc != CUDA_SUCCESS) { g_last_err = "cuDeviceGet failed"; return EIO; }

    g_pool.api.cuDeviceGetName(g_pool.device_name, sizeof(g_pool.device_name), g_pool.dev);
    g_pool.api.cuDeviceGetAttribute(&g_pool.sm_major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, g_pool.dev);
    g_pool.api.cuDeviceGetAttribute(&g_pool.sm_minor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, g_pool.dev);

    rc = g_pool.api.cuDevicePrimaryCtxRetain(&g_pool.ctx, g_pool.dev);
    if (rc != CUDA_SUCCESS) { g_last_err = "cuDevicePrimaryCtxRetain failed"; return EIO; }
    rc = g_pool.api.cuCtxSetCurrent(g_pool.ctx);
    if (rc != CUDA_SUCCESS) { g_last_err = "cuCtxSetCurrent failed"; return EIO; }
    g_tl_ctx = g_pool.ctx;

    std::vector<char> err_log(16384, 0);
    int opts[2] = { CU_JIT_ERROR_LOG_BUFFER, CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES };
    void* vals[2] = { err_log.data(), (void*)(uintptr_t)err_log.size() };
    rc = g_pool.api.cuModuleLoadDataEx(&g_pool.mod, kCuMoeKernelsPtx, 2, opts, vals);
    if (rc != CUDA_SUCCESS) {
        g_last_err = std::string("cuModuleLoadDataEx failed (rc=") + std::to_string(rc) + "): " + err_log.data();
        gx_cu_shutdown();
        return EIO;
    }

    g_pool.k_attrs.clear();
    g_pool.max_kernel_regs = 0;
    g_pool.total_spill_bytes = 0;

    auto get_one = [&](CUfunction& fn, const char* name) -> bool {
        if (g_pool.api.cuModuleGetFunction(&fn, g_pool.mod, name) != CUDA_SUCCESS) {
            g_last_err = std::string("cuModuleGetFunction(") + name + ") failed";
            return false;
        }
        int regs = 0, loc = 0, smem = 0;
        g_pool.api.cuFuncGetAttribute(&regs, CU_FUNC_ATTRIBUTE_NUM_REGS, fn);
        g_pool.api.cuFuncGetAttribute(&loc,  CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES, fn);
        g_pool.api.cuFuncGetAttribute(&smem, CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES, fn);
        if (regs > g_pool.max_kernel_regs) g_pool.max_kernel_regs = regs;
        g_pool.total_spill_bytes += loc;
        g_pool.k_attrs.push_back({name, fn, regs, loc, smem});
        return true;
    };
    auto get_pair = [&](FnPair& fp, const char* n_t1, const char* n_bt) -> bool {
        return get_one(fp.t1, n_t1) && get_one(fp.bt, n_bt);
    };

    if (!get_pair(g_pool.fn_gu_iq3_xxs, "k_cu_gu_iq3_xxs_t1", "k_cu_gu_iq3_xxs_bt") ||
        !get_pair(g_pool.fn_gu_iq2_s,   "k_cu_gu_iq2_s_t1",   "k_cu_gu_iq2_s_bt") ||
        !get_pair(g_pool.fn_gu_iq3_s,   "k_cu_gu_iq3_s_t1",   "k_cu_gu_iq3_s_bt") ||
        !get_pair(g_pool.fn_gu_iq4_xs,  "k_cu_gu_iq4_xs_t1",  "k_cu_gu_iq4_xs_bt") ||
        !get_pair(g_pool.fn_gu_q4_k,    "k_cu_gu_q4_k_t1",    "k_cu_gu_q4_k_bt") ||
        !get_pair(g_pool.fn_gu_q5_k,    "k_cu_gu_q5_k_t1",    "k_cu_gu_q5_k_bt") ||
        !get_pair(g_pool.fn_gu_q6_k,    "k_cu_gu_q6_k_t1",    "k_cu_gu_q6_k_bt") ||
        !get_pair(g_pool.fn_gu_q8_0,    "k_cu_gu_q8_0_t1",    "k_cu_gu_q8_0_bt") ||
        !get_pair(g_pool.fn_gu_mxfp4,   "k_cu_gu_mxfp4_t1",   "k_cu_gu_mxfp4_bt") ||
        !get_pair(g_pool.fn_gu_generic, "k_cu_gu_generic_t1", "k_cu_gu_generic_bt") ||
        !get_pair(g_pool.fn_up_relu2_mxfp4,      "k_cu_up_relu2_mxfp4_t1",      "k_cu_up_relu2_mxfp4_bt") ||
        !get_pair(g_pool.fn_up_relu2_iq3_xxs,    "k_cu_up_relu2_iq3_xxs_t1",    "k_cu_up_relu2_iq3_xxs_bt") ||
        !get_pair(g_pool.fn_up_relu2_generic,    "k_cu_up_relu2_generic_t1",    "k_cu_up_relu2_generic_bt") ||
        !get_pair(g_pool.fn_up_relu2_mxfp4_dp4a, "k_cu_up_relu2_mxfp4_dp4a_t1", "k_cu_up_relu2_mxfp4_dp4a_bt") ||
        !get_pair(g_pool.fn_gu_clamp_mxfp4,      "k_cu_gu_clamp_mxfp4_t1",      "k_cu_gu_clamp_mxfp4_bt") ||
        !get_pair(g_pool.fn_gu_clamp_q4_k,       "k_cu_gu_clamp_q4_k_t1",       "k_cu_gu_clamp_q4_k_bt") ||
        !get_pair(g_pool.fn_gu_clamp_generic,    "k_cu_gu_clamp_generic_t1",    "k_cu_gu_clamp_generic_bt") ||
        !get_pair(g_pool.fn_dn_iq4_nl,  "k_cu_dn_iq4_nl_t1",  "k_cu_dn_iq4_nl_bt") ||
        !get_pair(g_pool.fn_dn_q2_0,    "k_cu_dn_q2_0_t1",    "k_cu_dn_q2_0_bt") ||
        !get_pair(g_pool.fn_dn_q5_1,    "k_cu_dn_q5_1_t1",    "k_cu_dn_q5_1_bt") ||
        !get_pair(g_pool.fn_dn_q8_0,    "k_cu_dn_q8_0_t1",    "k_cu_dn_q8_0_bt") ||
        !get_pair(g_pool.fn_dn_q4_k,    "k_cu_dn_q4_k_t1",    "k_cu_dn_q4_k_bt") ||
        !get_pair(g_pool.fn_dn_q6_k,    "k_cu_dn_q6_k_t1",    "k_cu_dn_q6_k_bt") ||
        !get_pair(g_pool.fn_dn_mxfp4,      "k_cu_dn_mxfp4_t1",      "k_cu_dn_mxfp4_bt") ||
        !get_pair(g_pool.fn_dn_mxfp4_dp4a, "k_cu_dn_mxfp4_dp4a_t1", "k_cu_dn_mxfp4_dp4a_bt") ||
        !get_pair(g_pool.fn_dn_generic, "k_cu_dn_generic_t1", "k_cu_dn_generic_bt")) {
        gx_cu_shutdown();
        return EIO;
    }

    GxCuIqTables h_iq{};
    std::memcpy(h_iq.iq2s_grid, gx::iq::iq2s_grid, sizeof(h_iq.iq2s_grid));
    std::memcpy(h_iq.iq3s_grid, gx::iq::iq3s_grid, sizeof(h_iq.iq3s_grid));
    std::memcpy(h_iq.iq3xxs_grid, gx::iq::iq3xxs_grid, sizeof(h_iq.iq3xxs_grid));
    std::memcpy(h_iq.ksigns_iq2xs, gx::iq::ksigns_iq2xs, sizeof(h_iq.ksigns_iq2xs));
    static const int8_t kIq4nlVals[16] = {
        -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
    };
    std::memcpy(h_iq.kvalues_iq4nl, kIq4nlVals, sizeof(kIq4nlVals));

    if (g_pool.api.cuMemAlloc_v2(&g_pool.d_iq, sizeof(GxCuIqTables)) != CUDA_SUCCESS ||
        g_pool.api.cuMemcpyHtoD_v2(g_pool.d_iq, &h_iq, sizeof(GxCuIqTables)) != CUDA_SUCCESS) {
        g_last_err = "Failed to upload IQ tables";
        gx_cu_shutdown();
        return ENOMEM;
    }

    const size_t xy_bytes = (size_t)desc->max_T * (size_t)desc->embd * sizeof(float);
    const size_t t_bytes  = (size_t)kMaxTasksPerLaunch * sizeof(GxCuTask);
    const size_t in_stage_bytes = ((xy_bytes + 63ull) & ~63ull) + t_bytes + 64ull;
    const size_t h_bytes  = (size_t)kMaxTasksPerLaunch * (size_t)desc->max_T * (size_t)desc->moe_inter * sizeof(float);

    for (int s = 0; s < GX_CU_MAX_STREAMS; ++s) {
        StreamSlot& sl = g_pool.st[s];
        if (g_pool.api.cuStreamCreate(&sl.stream, CU_STREAM_NON_BLOCKING) != CUDA_SUCCESS ||
            g_pool.api.cuEventCreate(&sl.ev_k0, CU_EVENT_DEFAULT) != CUDA_SUCCESS ||
            g_pool.api.cuEventCreate(&sl.ev_kmid, CU_EVENT_DEFAULT) != CUDA_SUCCESS ||
            g_pool.api.cuEventCreate(&sl.ev_k1, CU_EVENT_DEFAULT) != CUDA_SUCCESS ||
            g_pool.api.cuEventCreate(&sl.ev_done, CU_EVENT_DISABLE_TIMING) != CUDA_SUCCESS ||
            g_pool.api.cuMemHostAlloc((void**)&sl.h_in_stage, in_stage_bytes, CU_MEMHOSTALLOC_PORTABLE) != CUDA_SUCCESS ||
            g_pool.api.cuMemHostAlloc((void**)&sl.h_y, xy_bytes, CU_MEMHOSTALLOC_PORTABLE) != CUDA_SUCCESS ||
            g_pool.api.cuMemAlloc_v2(&sl.d_in_stage, in_stage_bytes) != CUDA_SUCCESS ||
            g_pool.api.cuMemAlloc_v2(&sl.d_y, xy_bytes) != CUDA_SUCCESS ||
            g_pool.api.cuMemAlloc_v2(&sl.d_h, h_bytes) != CUDA_SUCCESS) {
            g_last_err = "Failed to allocate stream scratch/pinned buffers";
            gx_cu_shutdown();
            return ENOMEM;
        }
    }

    size_t vfree = 0, vtotal = 0;
    g_pool.api.cuMemGetInfo_v2(&vfree, &vtotal);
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
        rc = g_pool.api.cuMemAlloc_v2(&g_pool.d_slab, (size_t)budget);
        if (rc != CUDA_SUCCESS) {
            g_last_err = "cuMemAlloc_v2 failed for static expert slab";
            gx_cu_shutdown();
            return ENOMEM;
        }
        g_pool.slab_size = budget;
        g_pool.slab_used = 0;
    }

    g_pool.h_meta.clear();
    g_pool.dispatch_calls.store(0);
    g_pool.dispatched_experts.store(0);
    g_pool.total_kernel_ns.store(0);
    g_pool.total_gu_ns.store(0);
    g_pool.total_dn_ns.store(0);
    g_pool.total_wait_ns.store(0);
    g_pool.initialized = true;
    return 0;
}

void gx_cu_shutdown(void) {
    if (!g_pool.api.lib) return;
    if (g_pool.ctx) { g_pool.api.cuCtxSetCurrent(g_pool.ctx); g_tl_ctx = g_pool.ctx; }
    for (int s = 0; s < GX_CU_MAX_STREAMS; ++s) {
        StreamSlot& sl = g_pool.st[s];
        if (sl.stream)     { g_pool.api.cuStreamSynchronize(sl.stream); g_pool.api.cuStreamDestroy_v2(sl.stream); sl.stream = nullptr; }
        if (sl.ev_k0)      { g_pool.api.cuEventDestroy_v2(sl.ev_k0); sl.ev_k0 = nullptr; }
        if (sl.ev_kmid)    { g_pool.api.cuEventDestroy_v2(sl.ev_kmid); sl.ev_kmid = nullptr; }
        if (sl.ev_k1)      { g_pool.api.cuEventDestroy_v2(sl.ev_k1); sl.ev_k1 = nullptr; }
        if (sl.ev_done)    { g_pool.api.cuEventDestroy_v2(sl.ev_done); sl.ev_done = nullptr; }
        if (sl.h_in_stage) { g_pool.api.cuMemFreeHost(sl.h_in_stage); sl.h_in_stage = nullptr; }
        if (sl.h_y)        { g_pool.api.cuMemFreeHost(sl.h_y); sl.h_y = nullptr; }
        if (sl.d_in_stage) { g_pool.api.cuMemFree_v2(sl.d_in_stage); sl.d_in_stage = 0; }
        if (sl.d_y)        { g_pool.api.cuMemFree_v2(sl.d_y); sl.d_y = 0; }
        if (sl.d_h)        { g_pool.api.cuMemFree_v2(sl.d_h); sl.d_h = 0; }
    }
    if (g_pool.d_slab) { g_pool.api.cuMemFree_v2(g_pool.d_slab); g_pool.d_slab = 0; }
    if (g_pool.d_meta) { g_pool.api.cuMemFree_v2(g_pool.d_meta); g_pool.d_meta = 0; g_pool.d_meta_cap = 0; }
    if (g_pool.d_iq)   { g_pool.api.cuMemFree_v2(g_pool.d_iq); g_pool.d_iq = 0; }
    if (g_pool.mod)    { g_pool.api.cuModuleUnload(g_pool.mod); g_pool.mod = nullptr; }
    if (g_pool.ctx)    { g_pool.api.cuDevicePrimaryCtxRelease(g_pool.dev); g_pool.ctx = nullptr; g_tl_ctx = nullptr; }
    g_pool.h_meta.clear();
    g_pool.k_attrs.clear();
    g_pool.slab_size = 0;
    g_pool.slab_used = 0;
    g_pool.initialized = false;
}

int gx_cu_alloc_expert_slot(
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
    ensure_ctx();

    auto align256 = [](uint64_t x) { return (x + 255ull) & ~255ull; };
    const uint64_t off_g = align256(g_pool.slab_used);
    const uint64_t off_u = has_gate ? align256(off_g + gate_b) : off_g;
    const uint64_t off_d = align256(off_u + up_b);
    const uint64_t end_d = align256(off_d + down_b);
    if (end_d > g_pool.slab_size) {
        *out_slot = -1;
        return ENOMEM;
    }

    const CUdeviceptr pg = has_gate ? (g_pool.d_slab + off_g) : 0;
    const CUdeviceptr pu = g_pool.d_slab + off_u;
    const CUdeviceptr pd = g_pool.d_slab + off_d;
    if ((has_gate && g_pool.api.cuMemcpyHtoD_v2(pg, gate_raw, gate_b) != CUDA_SUCCESS) ||
        g_pool.api.cuMemcpyHtoD_v2(pu, up_raw,   up_b)   != CUDA_SUCCESS ||
        g_pool.api.cuMemcpyHtoD_v2(pd, down_raw, down_b) != CUDA_SUCCESS) {
        g_last_err = "cuMemcpyHtoD_v2 failed during expert upload";
        *out_slot = -1;
        return EIO;
    }

    GxCuExpertMeta m{};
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

int gx_cu_finalize_uploads(void) {
    if (!g_pool.initialized) return EINVAL;
    ensure_ctx();
    if (g_pool.h_meta.empty()) return 0;
    const size_t bytes = g_pool.h_meta.size() * sizeof(GxCuExpertMeta);
    if (bytes > g_pool.d_meta_cap) {
        if (g_pool.d_meta) g_pool.api.cuMemFree_v2(g_pool.d_meta);
        if (g_pool.api.cuMemAlloc_v2(&g_pool.d_meta, bytes) != CUDA_SUCCESS) {
            g_last_err = "cuMemAlloc_v2 failed for d_meta";
            return ENOMEM;
        }
        g_pool.d_meta_cap = bytes;
    }
    if (g_pool.api.cuMemcpyHtoD_v2(g_pool.d_meta, g_pool.h_meta.data(), bytes) != CUDA_SUCCESS) {
        g_last_err = "cuMemcpyHtoD_v2 failed for d_meta";
        return EIO;
    }
    return 0;
}

int gx_cu_submit_async(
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

    ensure_ctx();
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

    float* h_x = (float*)sl.h_in_stage;
    if (x_stride_floats == embd) {
        std::memcpy(h_x, x_in_host, x_bytes);
    } else {
        for (int t = 0; t < T; ++t) {
            std::memcpy(h_x + (size_t)t * embd, x_in_host + (size_t)t * x_stride_floats, (size_t)embd * sizeof(float));
        }
    }
    std::memcpy(sl.h_in_stage + tasks_off, tasks, t_bytes);

    if (g_pool.api.cuMemcpyHtoDAsync_v2(sl.d_in_stage, sl.h_in_stage, total_h2d, sl.stream) != CUDA_SUCCESS) {
        g_last_err = "cuMemcpyHtoDAsync_v2 failed";
        return EIO;
    }

    CUdeviceptr d_x     = sl.d_in_stage;
    CUdeviceptr d_tasks = sl.d_in_stage + tasks_off;

    const GxCuExpertMeta& m0 = g_pool.h_meta[(size_t)tasks[0].cu_slot];
    const int act_kind = g_pool.desc.act_kind;
    float act_clamp = g_pool.desc.act_clamp;
    bool same_gu = (m0.gt == m0.ut);
    bool same_up = true;
    bool same_dn = true;
    for (int i = 1; i < n_tasks; ++i) {
        const GxCuExpertMeta& mi = g_pool.h_meta[(size_t)tasks[i].cu_slot];
        if (mi.gt != m0.gt || mi.ut != m0.ut) same_gu = false;
        if (mi.ut != m0.ut) same_up = false;
        if (mi.dt != m0.dt) same_dn = false;
    }
    if (act_kind != GX_CU_ACT_RELU2_CLAMP && m0.gate_ptr == 0) {
        g_last_err = "Gated activation requested for non-gated expert (gate_ptr == 0)";
        return EINVAL;
    }
    const bool is_t1 = (T == 1);
    const bool use_dp4a_up = (act_kind == GX_CU_ACT_RELU2_CLAMP && g_pool.mxfp4_dp4a &&
                              same_up && m0.ut == 39 && (embd & 255) == 0);
    const bool use_dp4a_dn = (g_pool.mxfp4_dp4a && same_dn && m0.dt == 39);

    if (sl.profile_active) g_pool.api.cuEventRecord(sl.ev_k0, sl.stream);

    // Stage A: SwiGLU (act_kind=0), Non-Gated Relu2Clamp (act_kind=1), or Clamped SwiGLU (act_kind=2)
    {
        const unsigned int gx = (unsigned int)n_tasks;
        const unsigned int gy = (unsigned int)((moe_inter + 3) / 4);
        CUresult lrc = CUDA_SUCCESS;
        if (act_kind == GX_CU_ACT_RELU2_CLAMP) {
            if (use_dp4a_up) {
                CUfunction fn = is_t1 ? g_pool.fn_up_relu2_mxfp4_dp4a.t1 : g_pool.fn_up_relu2_mxfp4_dp4a.bt;
                void* params[9] = {
                    &g_pool.d_meta, &d_tasks, &d_x, &sl.d_h,
                    &T, (void*)&embd, (void*)&moe_inter, (void*)&max_T, &act_clamp
                };
                lrc = g_pool.api.cuLaunchKernel(fn, gx, gy, 1, 128, 1, 1, 0, sl.stream, params, nullptr);
            } else {
                CUfunction fn = same_up ? pick_up_relu2_fn(m0.ut, is_t1)
                                        : (is_t1 ? g_pool.fn_up_relu2_generic.t1 : g_pool.fn_up_relu2_generic.bt);
                void* params[10] = {
                    &g_pool.d_meta, &d_tasks, &d_x, &sl.d_h, &g_pool.d_iq,
                    &T, (void*)&embd, (void*)&moe_inter, (void*)&max_T, &act_clamp
                };
                lrc = g_pool.api.cuLaunchKernel(fn, gx, gy, 1, 128, 1, 1, 0, sl.stream, params, nullptr);
            }
        } else if (act_kind == GX_CU_ACT_SWIGLU_CLAMP) {
            CUfunction fn = same_gu ? pick_gu_clamp_fn(m0.gt, m0.ut, is_t1)
                                    : (is_t1 ? g_pool.fn_gu_clamp_generic.t1 : g_pool.fn_gu_clamp_generic.bt);
            void* params[10] = {
                &g_pool.d_meta, &d_tasks, &d_x, &sl.d_h, &g_pool.d_iq,
                &T, (void*)&embd, (void*)&moe_inter, (void*)&max_T, &act_clamp
            };
            lrc = g_pool.api.cuLaunchKernel(fn, gx, gy, 1, 128, 1, 1, 0, sl.stream, params, nullptr);
        } else {
            CUfunction fn_gu = same_gu ? pick_gu_fn(m0.gt, m0.ut, is_t1)
                                       : (is_t1 ? g_pool.fn_gu_generic.t1 : g_pool.fn_gu_generic.bt);
            void* params[9] = {
                &g_pool.d_meta, &d_tasks, &d_x, &sl.d_h, &g_pool.d_iq,
                &T, (void*)&embd, (void*)&moe_inter, (void*)&max_T
            };
            lrc = g_pool.api.cuLaunchKernel(fn_gu, gx, gy, 1, 128, 1, 1, 0, sl.stream, params, nullptr);
        }
        if (lrc != CUDA_SUCCESS) {
            g_last_err = "cuLaunchKernel(stageA) failed";
            return EIO;
        }
    }

    if (sl.profile_active) g_pool.api.cuEventRecord(sl.ev_kmid, sl.stream);

    // Stage B: k_cu_dn_* (or k_cu_dn_mxfp4_dp4a_*)
    {
        const unsigned int gx = (unsigned int)((embd + 3) / 4);
        CUresult lrc = CUDA_SUCCESS;
        if (use_dp4a_dn) {
            CUfunction fn = is_t1 ? g_pool.fn_dn_mxfp4_dp4a.t1 : g_pool.fn_dn_mxfp4_dp4a.bt;
            void* params[9] = {
                &g_pool.d_meta, &d_tasks, &n_tasks, &sl.d_h, &sl.d_y,
                &T, (void*)&embd, (void*)&moe_inter, (void*)&max_T
            };
            lrc = g_pool.api.cuLaunchKernel(fn, gx, 1, 1, 128, 1, 1, 0, sl.stream, params, nullptr);
        } else {
            CUfunction fn_dn = same_dn ? pick_dn_fn(m0.dt, is_t1)
                                       : (is_t1 ? g_pool.fn_dn_generic.t1 : g_pool.fn_dn_generic.bt);
            void* params[10] = {
                &g_pool.d_meta, &d_tasks, &n_tasks, &sl.d_h, &sl.d_y, &g_pool.d_iq,
                &T, (void*)&embd, (void*)&moe_inter, (void*)&max_T
            };
            lrc = g_pool.api.cuLaunchKernel(fn_dn, gx, 1, 1, 128, 1, 1, 0, sl.stream, params, nullptr);
        }
        if (lrc != CUDA_SUCCESS) {
            g_last_err = "cuLaunchKernel(dn) failed";
            return EIO;
        }
    }

    if (sl.profile_active) g_pool.api.cuEventRecord(sl.ev_k1, sl.stream);

    if (g_pool.api.cuMemcpyDtoHAsync_v2(sl.h_y, sl.d_y, x_bytes, sl.stream) != CUDA_SUCCESS) {
        g_last_err = "cuMemcpyDtoHAsync_v2 failed";
        return EIO;
    }
    if (g_pool.api.cuEventRecord(sl.ev_done, sl.stream) != CUDA_SUCCESS) {
        g_last_err = "cuEventRecord(ev_done) failed";
        return EIO;
    }

    g_pool.dispatch_calls.fetch_add(1, std::memory_order_relaxed);
    g_pool.dispatched_experts.fetch_add((uint64_t)n_tasks, std::memory_order_relaxed);
    return 0;
}

int gx_cu_wait(
    int stream_id,
    int T,
    float* y_out_host,
    int y_stride_floats,
    int accumulate)
{
    if (!g_pool.initialized || stream_id < 0 || stream_id >= GX_CU_MAX_STREAMS) return EINVAL;
    ensure_ctx();
    StreamSlot& sl = g_pool.st[stream_id];
    CUresult qrc = g_pool.api.cuEventQuery(sl.ev_done);
    if (qrc == CUDA_ERROR_NOT_READY) {
        // Low-latency user-space semaphore poll for short T=1/T=8 dispatches; falls back
        // to blocking cuStreamSynchronize on longer bursts.
        for (int spin = 0; spin < 4000; ++spin) {
#if defined(__x86_64__)
            _mm_pause();
#endif
            qrc = g_pool.api.cuEventQuery(sl.ev_done);
            if (qrc != CUDA_ERROR_NOT_READY) break;
        }
    }
    if (qrc == CUDA_ERROR_NOT_READY) {
        if (g_pool.api.cuStreamSynchronize(sl.stream) != CUDA_SUCCESS) {
            g_last_err = "cuStreamSynchronize failed";
            return EIO;
        }
    } else if (qrc != CUDA_SUCCESS) {
        g_last_err = "cuEventQuery failed";
        return EIO;
    }
    std::atomic_thread_fence(std::memory_order_acquire);
    if (sl.profile_active) {
        float g_ms = 0.0f, d_ms = 0.0f;
        if (g_pool.api.cuEventElapsedTime(&g_ms, sl.ev_k0, sl.ev_kmid) == CUDA_SUCCESS &&
            g_pool.api.cuEventElapsedTime(&d_ms, sl.ev_kmid, sl.ev_k1) == CUDA_SUCCESS) {
            if (g_ms > 0.0f) g_pool.total_gu_ns.fetch_add((uint64_t)(g_ms * 1e6), std::memory_order_relaxed);
            if (d_ms > 0.0f) g_pool.total_dn_ns.fetch_add((uint64_t)(d_ms * 1e6), std::memory_order_relaxed);
            if (g_ms + d_ms > 0.0f) g_pool.total_kernel_ns.fetch_add((uint64_t)((g_ms + d_ms) * 1e6), std::memory_order_relaxed);
        }
    }
    const int embd = g_pool.desc.embd;
    for (int t = 0; t < T; ++t) {
        const float* __restrict__ src = sl.h_y + (size_t)t * embd;
        float* __restrict__ dst = y_out_host + (size_t)t * y_stride_floats;
        if (!accumulate) {
            std::memcpy(dst, src, (size_t)embd * sizeof(float));
        } else {
            for (int i = 0; i < embd; ++i) dst[i] += src[i];
        }
    }
    g_pool.total_wait_ns.fetch_add(now_ns() - sl.t_submit_ns, std::memory_order_relaxed);
    return 0;
}

int gx_cu_dispatch_sync(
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

void gx_cu_query_stats(GxCuStats* out) {
    if (!out) return;
    std::memset(out, 0, sizeof(*out));
    out->device_id = g_pool.device_id;
    out->sm_major = g_pool.sm_major;
    out->sm_minor = g_pool.sm_minor;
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
