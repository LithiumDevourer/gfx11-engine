// src/kernels/cu_moe_bridge.hpp — Runtime dlopen() bridge to Tier-2 static GPU expert sidecars
// (build/libgx_cuda_moe.so for --cuda-moe or build/libgx_hip_moe.so for --hip-moe).
//
// Zero HIP/CUDA header collision, zero libcudart/libcuda/sidecar link dependency (ldd_bad == 0),
// and zero runtime overhead when --cuda-moe / --hip-moe is OFF.
#pragma once

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

#if !defined(__HIP_DEVICE_COMPILE__) && defined(__linux__)
#include <dlfcn.h>
#include <unistd.h>
#endif

#include "cuda/cu_moe_api.h"

namespace gx {
namespace cumoe {

struct CuMoeBridge {
    void* lib = nullptr;
    bool  ready = false;
    bool  is_hip = false;
    mutable bool stats_printed = false;
    const std::atomic<uint64_t>* cpu_fallback_ptr = nullptr;

    int         (*fn_init)(int, uint64_t, const GxCuModelDesc*) = nullptr;
    void        (*fn_shutdown)(void) = nullptr;
    int         (*fn_alloc_slot)(int, const void*, size_t, int, int,
                                 const void*, size_t, int, int,
                                 const void*, size_t, int, int, int32_t*) = nullptr;
    int         (*fn_finalize)(void) = nullptr;
    int         (*fn_submit_async)(int, int, int, const float*, int, const GxCuTask*, int) = nullptr;
    int         (*fn_wait)(int, int, float*, int, int) = nullptr;
    int         (*fn_dispatch_sync)(int, int, int, const float*, int, const GxCuTask*, int, float*, int, int) = nullptr;
    void        (*fn_query_stats)(GxCuStats*) = nullptr;
    const char* (*fn_last_error)(void) = nullptr;

    bool enabled() const { return ready; }

    bool load_and_init(int device_id, uint64_t max_vram_bytes, const GxCuModelDesc& desc,
                       std::string& err_out, bool use_hip = false) {
#if !defined(__HIP_DEVICE_COMPILE__) && defined(__linux__)
        if (ready) return true;
        if (lib && is_hip != use_hip) {
            if (!is_hip) { dlclose(lib); }
            lib = nullptr;
        }
        is_hip = use_hip;
        const char* env_var = use_hip ? "GX_HIP_MOE_LIB" : "GX_CUDA_MOE_LIB";
        const char* so_rel  = use_hip ? "./build/libgx_hip_moe.so" : "./build/libgx_cuda_moe.so";
        const char* so_name = use_hip ? "libgx_hip_moe.so" : "libgx_cuda_moe.so";
        const char* build_sh = use_hip ? "./tools/build_hip_moe.sh" : "./tools/build_cuda_moe.sh";
        if (!lib) {
            const char* candidates[4] = {
                std::getenv(env_var),
                so_rel,
                so_name,
                nullptr
            };
            std::string exe_rel;
            {
                char buf[512];
                ssize_t n = readlink("/proc/self/exe", buf, sizeof(buf) - 1);
                if (n > 0) {
                    buf[n] = '\0';
                    std::string p(buf);
                    size_t sl = p.find_last_of('/');
                    if (sl != std::string::npos) {
                        exe_rel = p.substr(0, sl + 1) + so_name;
                        candidates[3] = exe_rel.c_str();
                    }
                }
            }
            for (const char* path : candidates) {
                if (!path || !path[0]) continue;
                lib = dlopen(path, RTLD_NOW | RTLD_LOCAL);
                if (lib) break;
            }
            if (!lib) {
                err_out = std::string("Could not dlopen ") + so_name + " (run " + build_sh + " first or set " + env_var + ")";
                return false;
            }
        }
        auto sym = [&](auto& fn, const char* name) -> bool {
            void* p = dlsym(lib, name);
            if (!p) { err_out = std::string("Missing symbol ") + name + " in " + so_name; return false; }
            fn = reinterpret_cast<std::remove_reference_t<decltype(fn)>>(p);
            return true;
        };
        if (!sym(fn_init, "gx_cu_init") ||
            !sym(fn_shutdown, "gx_cu_shutdown") ||
            !sym(fn_alloc_slot, "gx_cu_alloc_expert_slot") ||
            !sym(fn_finalize, "gx_cu_finalize_uploads") ||
            !sym(fn_submit_async, "gx_cu_submit_async") ||
            !sym(fn_wait, "gx_cu_wait") ||
            !sym(fn_dispatch_sync, "gx_cu_dispatch_sync") ||
            !sym(fn_query_stats, "gx_cu_query_stats") ||
            !sym(fn_last_error, "gx_cu_last_error")) {
            dlclose(lib);
            lib = nullptr;
            return false;
        }
        int rc = fn_init(device_id, max_vram_bytes, &desc);
        if (rc != 0) {
            err_out = std::string("gx_cu_init failed: ") + (fn_last_error ? fn_last_error() : "unknown");
            dlclose(lib);
            lib = nullptr;
            return false;
        }
        ready = true;
        stats_printed = false;
        return true;
#else
        (void)device_id; (void)max_vram_bytes; (void)desc;
        err_out = "CUDA MoE bridge requires Linux host";
        return false;
#endif
    }

    void shutdown() {
#if !defined(__HIP_DEVICE_COMPILE__) && defined(__linux__)
        if (ready && fn_query_stats) {
            GxCuStats st{};
            fn_query_stats(&st);
            if (!stats_printed && st.dispatch_calls > 0) {
                const uint64_t fb = cpu_fallback_ptr ? cpu_fallback_ptr->load(std::memory_order_relaxed) : 0ull;
                print_stats("shutdown", fb);
            }
        }
        if (ready && fn_shutdown) fn_shutdown();
        ready = false;
        stats_printed = false;
        // Keep HIP DSO loaded until process exit so ROCm's global fat-binary teardown stays
        // race-free when primary HIP contexts are still active; dlclose CUDA DSO as before.
        if (lib && !is_hip) { dlclose(lib); lib = nullptr; }
#endif
    }

    int alloc_expert_slot(int layer,
                          const void* gate_raw, size_t gate_b, int gate_type, int gate_rb,
                          const void* up_raw,   size_t up_b,   int up_type,   int up_rb,
                          const void* down_raw, size_t down_b, int down_type, int down_rb,
                          int32_t* out_slot) const {
        if (!ready) return -1;
        return fn_alloc_slot(layer, gate_raw, gate_b, gate_type, gate_rb,
                             up_raw, up_b, up_type, up_rb,
                             down_raw, down_b, down_type, down_rb, out_slot);
    }

    int finalize_uploads() const {
        if (!ready) return -1;
        return fn_finalize();
    }

    int submit_async(int stream_id, int layer, int T,
                     const float* x_in_host, int x_stride_floats,
                     const GxCuTask* tasks, int n_tasks) const {
        if (!ready) return -1;
        return fn_submit_async(stream_id, layer, T, x_in_host, x_stride_floats, tasks, n_tasks);
    }

    int wait(int stream_id, int T, float* y_out_host, int y_stride_floats, int accumulate) const {
        if (!ready) return -1;
        return fn_wait(stream_id, T, y_out_host, y_stride_floats, accumulate);
    }

    void print_stats(const char* tag, uint64_t cpu_fallback_exps = 0) const {
        if (!ready || !fn_query_stats) return;
        GxCuStats st{};
        fn_query_stats(&st);
        const double avg_us = st.dispatch_calls ? (double)st.total_wait_ns / (1000.0 * (double)st.dispatch_calls) : 0.0;
        if (is_hip) {
            std::printf("  [hip-moe] %-12s %s (gcn_%d.%d) resident=%llu experts (%.2f/%.2f GiB) "
                        "calls=%llu hits=%llu cpu_fallback=%llu avg_us=%.1f spills=%d\n",
                        tag, st.device_name, st.sm_major, st.sm_minor,
                        (unsigned long long)st.resident_experts,
                        (double)st.vram_used_bytes / 1073741824.0,
                        (double)st.vram_budget_bytes / 1073741824.0,
                        (unsigned long long)st.dispatch_calls,
                        (unsigned long long)st.dispatched_experts,
                        (unsigned long long)cpu_fallback_exps,
                        avg_us, st.total_spill_bytes);
        } else {
            std::printf("  [cuda-moe] %-12s %s (sm_%d%d) resident=%llu experts (%.2f/%.2f GiB) "
                        "calls=%llu hits=%llu cpu_fallback=%llu avg_us=%.1f spills=%d\n",
                        tag, st.device_name, st.sm_major, st.sm_minor,
                        (unsigned long long)st.resident_experts,
                        (double)st.vram_used_bytes / 1073741824.0,
                        (double)st.vram_budget_bytes / 1073741824.0,
                        (unsigned long long)st.dispatch_calls,
                        (unsigned long long)st.dispatched_experts,
                        (unsigned long long)cpu_fallback_exps,
                        avg_us, st.total_spill_bytes);
        }
        if (st.dispatch_calls > 0) stats_printed = true;
    }

    ~CuMoeBridge() { shutdown(); }
};

}  // namespace cumoe
}  // namespace gx
