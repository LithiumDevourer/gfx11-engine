// src/core/own_dispatch_s50.hpp — Stage §50.2 Rev4: Own-Packet AQL Graph Replay for gfx1100 (ROCm 10.2)
//
// Strictly Neon-authored, adapted from Strata-rdna3 `include/strata/core/own_dispatch.hpp` with:
//   - Pure HIP runtime types (no cuda_runtime.h dependency) and zero link-time libhsa dependency
//     (`dlopen("libhsa-runtime64.so.1", RTLD_NOW | RTLD_NOLOAD)`).
//   - Strict multi-GPU deadlock freedom: `hipMalloc`/`hipMemcpy` tape building is deferred to `prepare()`
//     or the idle entry of the next launch (never runs while a 2-card peer-AR graph is in flight!).
//   - Pinned staging for all `hsa_memory_copy` device reads (GUARDRAILS §1.9: zero pageable KFD SVM maps)
//     and `mincore()` hole guards on multi-pool kernarg ranges.
//   - Order-independent 4-instruction gfx1100 prologue verification (`buffer_gl1_inv`, `buffer_gl0_inv`,
//     `s_gl1_inv`, `s_dcache_inv`) so any kernel without `GX_KACQ()` automatically retains CP AGENT acquire.
//
// Runtime switches:
//   GX_OWN_DISPATCH=0      Disable own-packet replay (stay on hipGraphLaunch).
//   GX_OWN_DISPATCH_LOG=1  Log queue discovery, captured tapes, and any packets retaining CP acquire.
#pragma once

#if defined(GX_KACQ_ENABLE) && defined(__linux__) && !defined(_WIN32)

#include <hip/hip_runtime.h>
#include <hsa/hsa.h>
#include <hsa/hsa_ext_amd.h>
#include <hsa/amd_hsa_signal.h>
#include <hsa/hsa_ven_amd_loader.h>
#include "kernels/kacq_s50.cuh"

#include <dlfcn.h>
#include <sys/mman.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <unordered_map>
#include <vector>

namespace gx {

__global__ void __launch_bounds__(32, 1)
k_own_dispatch_probe_s50(unsigned long long* __restrict__ out) {
    if (threadIdx.x != 0) return;
    out[0] = (unsigned long long)(uintptr_t)__builtin_amdgcn_queue_ptr();
    out[1] = (unsigned long long)(uintptr_t)__builtin_amdgcn_dispatch_ptr();
    __threadfence_system();
    __hip_atomic_store(&out[2], 1ull, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
}

inline bool own_dispatch_enabled() {
#if defined(GX_KACQ_ENABLE)
    static const bool on = []() {
        const char* v = std::getenv("GX_OWN_DISPATCH");
        if (v != nullptr && v[0] == '0') return false;
        const char* prof = std::getenv("ROCP_TOOL_LIBRARIES");
        if (prof != nullptr && prof[0] != '\0') return false;
        return true;
    }();
    return on;
#else
    return false;
#endif
}

inline bool own_dispatch_log() {
    static const bool on = []() {
        const char* v = std::getenv("GX_OWN_DISPATCH_LOG");
        return v != nullptr && v[0] == '1';
    }();
    return on;
}

struct OwnDispatchHsa {
    uint64_t (*add_write_index)(const hsa_queue_t*, uint64_t) = nullptr;
    uint64_t (*load_write_index)(const hsa_queue_t*) = nullptr;
    uint64_t (*load_read_index)(const hsa_queue_t*) = nullptr;
    void (*store_doorbell)(hsa_signal_t, hsa_signal_value_t) = nullptr;
    hsa_status_t (*memory_copy)(void*, const void*, size_t) = nullptr;
    hsa_status_t (*ext_table)(uint16_t, uint16_t, size_t, void*) = nullptr;
    bool ok = false;

    static const OwnDispatchHsa& get() {
        static const OwnDispatchHsa h = []() {
            OwnDispatchHsa r;
            void* lib = dlopen("libhsa-runtime64.so.1", RTLD_NOW | RTLD_NOLOAD);
            if (lib == nullptr) return r;
            r.add_write_index = (uint64_t (*)(const hsa_queue_t*, uint64_t))
                dlsym(lib, "hsa_queue_add_write_index_scacq_screl");
            r.load_write_index = (uint64_t (*)(const hsa_queue_t*))
                dlsym(lib, "hsa_queue_load_write_index_scacquire");
            r.load_read_index = (uint64_t (*)(const hsa_queue_t*))
                dlsym(lib, "hsa_queue_load_read_index_scacquire");
            r.store_doorbell = (void (*)(hsa_signal_t, hsa_signal_value_t))
                dlsym(lib, "hsa_signal_store_screlease");
            r.memory_copy = (hsa_status_t (*)(void*, const void*, size_t))
                dlsym(lib, "hsa_memory_copy");
            r.ext_table = (hsa_status_t (*)(uint16_t, uint16_t, size_t, void*))
                dlsym(lib, "hsa_system_get_major_extension_table");
            r.ok = r.add_write_index && r.load_write_index && r.load_read_index &&
                   r.store_doorbell && r.memory_copy;
            return r;
        }();
        return h;
    }
};

class OwnDispatch {
public:
    OwnDispatch(int device, hipStream_t stream) : device_(device), stream_(stream) {}
    OwnDispatch(const OwnDispatch&) = delete;
    OwnDispatch& operator=(const OwnDispatch&) = delete;

    ~OwnDispatch() {
        (void)hipSetDevice(device_);
        if (stream_ != nullptr) (void)hipStreamSynchronize(stream_);
        for (auto& kv : tapes_) {
            if (kv.second.karg != nullptr) (void)hipFree(kv.second.karg);
        }
        for (char* p : retired_) (void)hipFree(p);
        if (probe_exec_ != nullptr) (void)hipGraphExecDestroy(probe_exec_);
        if (sig_ != nullptr) (void)hipFree(sig_);
        if (probe_ != nullptr) (void)hipHostFree(probe_);
        for (void* p : stages_) (void)hipHostFree(p);
    }

    void note(hipGraphExec_t graph, size_t nodes) {
        forget(graph);
        nodes_[graph] = nodes;
    }

    size_t noted(hipGraphExec_t graph) const {
        auto it = nodes_.find(graph);
        return it == nodes_.end() ? 0 : it->second;
    }

    void forget(hipGraphExec_t graph) {
        if (!graph) return;
        nodes_.erase(graph);
        auto it = tapes_.find(graph);
        if (it == tapes_.end()) return;
        retire(it->second.karg);
        tapes_.erase(it);
    }

    bool is_ready(hipGraphExec_t graph) const {
        if (broken_ || !graph || !own_dispatch_enabled()) return false;
        auto it = tapes_.find(graph);
        return it != tapes_.end() && it->second.ready && !it->second.dead;
    }

    // Call while both GPUs are idle to finalize any deferred tape build (and probe/sig setup)
    // before launching coupled 2-card peer graphs.
    void prepare(hipGraphExec_t graph) {
        if (broken_ || !graph || !own_dispatch_enabled()) return;
        if (need_reprobe_ && reprobe_tries_ < 6) {
            (void)hipSetDevice(device_);
            probe_graph_sync();
        }
        auto it = tapes_.find(graph);
        if (it == tapes_.end() || it->second.dead) return;
        Tape& t = it->second;
        if (t.pending_build) {
            (void)hipSetDevice(device_);
            build(graph, t, noted(graph));
        }
    }

    // Launches `graph` on `stream_`. Returns false when caller should run `hipGraphLaunch` itself;
    // returns true when launched here (own AQL replay, or capturing `hipGraphLaunch`) with `err`.
    bool launch(hipGraphExec_t graph, size_t nodes, hipError_t& err) {
        if (!own_dispatch_enabled() || broken_ || !graph) return false;
        if (nodes == 0) nodes = noted(graph);
        if (nodes == 0) return false;
        Tape& t = tapes_[graph];
        if (t.dead) return false;
        if (t.pending_build) {
            (void)hipSetDevice(device_);
            build(graph, t, nodes);
        }
        if (t.ready) return replay(t, err);
        ++t.launches;
        if (!setup() || t.launches < kFirstCapture) return false;
        return capture(graph, t, nodes, err);
    }

private:
    static constexpr int kFirstCapture = 2;
    static constexpr size_t kKargAlign = 256;

    struct Tape {
        int launches = 0;
        bool dead = false;
        bool pending_build = false;
        bool ready = false;
        hsa_queue_t* q = nullptr;
        std::vector<hsa_kernel_dispatch_packet_t> cap;
        std::vector<std::vector<uint8_t>> cap_args;
        std::vector<hsa_kernel_dispatch_packet_t> pk;
        std::vector<uint32_t> hdr;
        char* karg = nullptr;
    };

    bool add_queue(hsa_queue_t* q, uint64_t pkt) {
        if (q == nullptr || q->base_address == nullptr || q->size == 0 || (q->size & (q->size - 1)) != 0 ||
            pkt < (uint64_t)(uintptr_t)q->base_address ||
            pkt >= (uint64_t)(uintptr_t)q->base_address + 64ull * q->size) {
            return false;
        }
        for (hsa_queue_t* e : queues_) {
            if (e == q) return true;
        }
        if (queues_.size() < 8) {
            queues_.push_back(q);
            if (own_dispatch_log()) {
                std::fprintf(stderr, "gx own-dispatch: card %d: HSA queue[%zu] %p (%u packets)\n",
                             device_, queues_.size() - 1, (void*)q, q->size);
            }
        }
        if (q_ == nullptr) q_ = q;
        return true;
    }

    bool ensure_sig() {
        if (sig_ != nullptr) return true;
        if (hipMalloc((void**)&sig_, sizeof(amd_signal_t)) != hipSuccess) {
            sig_ = nullptr;
            return fail("signal alloc");
        }
        amd_signal_t s;
        std::memset(&s, 0, sizeof s);
        s.kind = AMD_SIGNAL_KIND_USER;
        s.value = sig_next_ = (int64_t)1 << 60;
        if (hipMemcpy(sig_, &s, sizeof s, hipMemcpyHostToDevice) != hipSuccess) {
            return fail("signal init");
        }
        return true;
    }

    // Idle-only 1-node hipGraphLaunch probe: discovers the exact HSA queue ROCm CLR uses for
    // hipGraphLaunch on `stream_` (even if CLR rotated HW queues across streams).
    void probe_graph_sync() {
        need_reprobe_ = false;
        ++reprobe_tries_;
        const OwnDispatchHsa& h = OwnDispatchHsa::get();
        if (!h.ok || probe_ == nullptr || probe_dev_ == nullptr) return;
        if (probe_exec_ == nullptr) {
            hipGraph_t pg = nullptr;
            if (hipStreamBeginCapture(stream_, hipStreamCaptureModeRelaxed) == hipSuccess) {
                k_own_dispatch_probe_s50<<<1, 32, 0, stream_>>>(probe_dev_);
                if (hipStreamEndCapture(stream_, &pg) == hipSuccess && pg != nullptr) {
                    if (hipGraphInstantiate(&probe_exec_, pg, nullptr, nullptr, 0) != hipSuccess) {
                        probe_exec_ = nullptr;
                        (void)hipGetLastError();
                    }
                    (void)hipGraphDestroy(pg);
                } else {
                    (void)hipGetLastError();
                }
            } else {
                (void)hipGetLastError();
            }
        }
        if (probe_exec_ == nullptr) return;
        probe_[0] = 0ull; probe_[1] = 0ull;
        __atomic_store_n(&probe_[2], 0ull, __ATOMIC_RELEASE);
        if (hipGraphLaunch(probe_exec_, stream_) == hipSuccess &&
            hipStreamSynchronize(stream_) == hipSuccess &&
            __atomic_load_n(&probe_[2], __ATOMIC_ACQUIRE) == 1ull) {
            (void)add_queue((hsa_queue_t*)(uintptr_t)probe_[0], probe_[1]);
            (void)ensure_sig();
        } else {
            (void)hipGetLastError();
        }
    }

    bool setup() {
        if (q_ != nullptr) return true;
        const OwnDispatchHsa& h = OwnDispatchHsa::get();
        if (!h.ok) return fail("ROCr queue functions not found");
        (void)hipSetDevice(device_);
        if (probe_ == nullptr) {
            if (hipHostMalloc((void**)&probe_, 64,
                              hipHostMallocMapped | hipHostMallocCoherent | hipHostMallocPortable) != hipSuccess) {
                probe_ = nullptr;
                return fail("probe buffer");
            }
            std::memset(probe_, 0, 64);
            if (hipHostGetDevicePointer((void**)&probe_dev_, probe_, 0) != hipSuccess || probe_dev_ == nullptr) {
                return fail("probe device pointer");
            }
            k_own_dispatch_probe_s50<<<1, 32, 0, stream_>>>(probe_dev_);
            if (hipGetLastError() != hipSuccess) return fail("probe kernel launch");
            return false;
        }
        if (__atomic_load_n(&probe_[2], __ATOMIC_ACQUIRE) != 1ull) return false;
        auto* q = (hsa_queue_t*)(uintptr_t)probe_[0];
        if (!add_queue(q, probe_[1])) return fail("stream HSA queue not identified");
        return ensure_sig();
    }

    bool fail(const char* why) {
        broken_ = true;
        (void)hipGetLastError();
        std::fprintf(stderr, "gx own-dispatch: card %d: %s — staying on hipGraphLaunch\n", device_, why);
        return false;
    }

    // Pinned staging for all hsa_memory_copy device reads (GUARDRAILS §1.9: zero pageable KFD SVM maps).
    bool dev_read(void* dst, const void* src, size_t n) {
        if (n == 0) return true;
        if (n > stage_cap_) {
            size_t cap = (size_t)64 << 10;
            while (cap < n) cap <<= 1;
            void* p = nullptr;
            if (hipHostMalloc(&p, cap, hipHostMallocPortable) != hipSuccess) {
                (void)hipGetLastError();
                return false;
            }
            stages_.push_back(p);
            stage_ = p;
            stage_cap_ = cap;
        }
        if (OwnDispatchHsa::get().memory_copy(stage_, src, n) != HSA_STATUS_SUCCESS) return false;
        std::memcpy(dst, stage_, n);
        return true;
    }

    void retire(char* p) {
        if (p != nullptr) retired_.push_back(p);
    }

    struct KInfo {
        uint32_t karg = 0;
        bool pro = false;
        bool ok = false;
    };

    const KInfo& kinfo(uint64_t kobj) {
        auto it = kinfo_.find(kobj);
        if (it != kinfo_.end()) return it->second;
        KInfo k;
        uint8_t kd[64];
        if (dev_read(kd, (const void*)(uintptr_t)kobj, sizeof kd)) {
            uint32_t ka = 0;
            int64_t entry = 0;
            std::memcpy(&ka, kd + 8, 4);
            std::memcpy(&entry, kd + 16, 8);
            k.karg = ka;
            k.ok = true;
            uint32_t code[128];
            if (entry > -((int64_t)1 << 32) && entry < ((int64_t)1 << 32) &&
                dev_read(code, (const void*)(uintptr_t)(kobj + (uint64_t)entry), sizeof code)) {
                // gfx1100 encodings: buffer_gl1_inv (0xE0B00000,0), buffer_gl0_inv (0xE0AC0000,0),
                // s_gl1_inv (0xF4800000,0), s_dcache_inv (0xF4840000,0).
                static const uint32_t want[4] = {0xE0B00000u, 0xE0AC0000u, 0xF4800000u, 0xF4840000u};
                unsigned seen = 0u;
                for (int i = 0; i + 1 < 128; ++i) {
                    if (code[i + 1] != 0u) continue;
                    for (int m = 0; m < 4; ++m) {
                        if (code[i] == want[m]) {
                            seen |= (1u << m);
                            ++i;
                            break;
                        }
                    }
                }
                k.pro = (seen == 0xFu) && (ka >= 256u + 8u);
            }
        }
        return kinfo_.emplace(kobj, k).first->second;
    }

    std::string kname(uint64_t kobj) {
        if (names_.empty()) {
            const OwnDispatchHsa& h = OwnDispatchHsa::get();
            hsa_ven_amd_loader_1_03_pfn_t ld;
            std::memset(&ld, 0, sizeof ld);
            if (h.ext_table != nullptr &&
                h.ext_table(HSA_EXTENSION_AMD_LOADER, 1, sizeof ld, &ld) == HSA_STATUS_SUCCESS &&
                ld.hsa_ven_amd_loader_iterate_executables != nullptr) {
                void* lib = dlopen("libhsa-runtime64.so.1", RTLD_NOW | RTLD_NOLOAD);
                using SymFn = hsa_status_t (*)(hsa_executable_t,
                    hsa_status_t (*)(hsa_executable_t, hsa_executable_symbol_t, void*), void*);
                using InfoFn = hsa_status_t (*)(hsa_executable_symbol_t, hsa_executable_symbol_info_t, void*);
                static SymFn iter = lib ? (SymFn)dlsym(lib, "hsa_executable_iterate_symbols") : nullptr;
                static InfoFn info = lib ? (InfoFn)dlsym(lib, "hsa_executable_symbol_get_info") : nullptr;
                if (iter != nullptr && info != nullptr) {
                    struct Ctx { std::map<uint64_t, std::string>* names; } ctx{&names_};
                    ld.hsa_ven_amd_loader_iterate_executables(
                        [](hsa_executable_t ex, void* d) -> hsa_status_t {
                            iter(ex, [](hsa_executable_t, hsa_executable_symbol_t s, void* d2) -> hsa_status_t {
                                hsa_symbol_kind_t k;
                                if (info(s, HSA_EXECUTABLE_SYMBOL_INFO_TYPE, &k) != HSA_STATUS_SUCCESS ||
                                    k != HSA_SYMBOL_KIND_KERNEL) return HSA_STATUS_SUCCESS;
                                uint32_t len = 0;
                                info(s, HSA_EXECUTABLE_SYMBOL_INFO_NAME_LENGTH, &len);
                                std::string n(len, '\0');
                                info(s, HSA_EXECUTABLE_SYMBOL_INFO_NAME, &n[0]);
                                uint64_t obj = 0;
                                info(s, HSA_EXECUTABLE_SYMBOL_INFO_KERNEL_OBJECT, &obj);
                                (*((Ctx*)d2)->names)[obj] = n;
                                return HSA_STATUS_SUCCESS;
                            }, d);
                            return HSA_STATUS_SUCCESS;
                        },
                        &ctx);
                }
            }
            names_[0] = "?";
        }
        auto it = names_.find(kobj);
        return it == names_.end() ? std::string("?") : it->second;
    }

    bool snap(hipGraphExec_t graph, std::vector<hsa_kernel_dispatch_packet_t>& out,
              hsa_queue_t*& hit_q, hipError_t& err) {
        const OwnDispatchHsa& h = OwnDispatchHsa::get();
        hit_q = nullptr;
        out.clear();
        const size_t nq = queues_.size();
        if (nq == 0) return false;
        uint64_t w0[8];
        for (size_t i = 0; i < nq; ++i) w0[i] = h.load_write_index(queues_[i]);
        err = hipGraphLaunch(graph, stream_);
        if (err != hipSuccess) return false;
        auto try_pick = [&]() -> bool {
            for (size_t i = 0; i < nq; ++i) {
                hsa_queue_t* q = queues_[i];
                const uint64_t w1 = h.load_write_index(q);
                if (w1 > w0[i] && w1 - w0[i] <= q->size) {
                    const auto* ring = (const hsa_kernel_dispatch_packet_t*)q->base_address;
                    out.reserve(w1 - w0[i]);
                    for (uint64_t k = w0[i]; k < w1; ++k) out.push_back(ring[k & (q->size - 1)]);
                    hit_q = q;
                    return true;
                }
            }
            return false;
        };
        if (try_pick()) return true;
        // Flush any CLR-buffered command queue entry without blocking (safe under 2-card peer AR).
        (void)hipStreamQuery(stream_);
        if (try_pick()) return true;
        if (reprobe_tries_ < 6) need_reprobe_ = true;
        return false;
    }

    static bool host_mapped(uint64_t lo, uint64_t hi) {
        if (hi <= lo) return true;
        const uint64_t pg = (uint64_t)sysconf(_SC_PAGESIZE);
        const uint64_t a = lo & ~(pg - 1);
        const uint64_t n = (hi - a + pg - 1) / pg;
        unsigned char vec[256];
        for (uint64_t i = 0; i < n; i += sizeof vec) {
            const uint64_t m = std::min<uint64_t>(sizeof vec, n - i);
            if (mincore((void*)(uintptr_t)(a + i * pg), (size_t)(m * pg), vec) != 0) return false;
        }
        return true;
    }

    bool snap_args(const std::vector<hsa_kernel_dispatch_packet_t>& p,
                   std::vector<std::vector<uint8_t>>& args) {
        args.assign(p.size(), {});
        struct R { uint64_t a, b; size_t i; };
        std::vector<R> r;
        r.reserve(p.size());
        for (size_t i = 0; i < p.size(); ++i) {
            const KInfo& k = kinfo(p[i].kernel_object);
            if (!k.ok) return false;
            args[i].resize(k.karg);
            if (k.karg == 0) continue;
            if (p[i].kernarg_address == nullptr) return false;
            const uint64_t a = (uint64_t)(uintptr_t)p[i].kernarg_address;
            r.push_back({a, a + k.karg, i});
        }
        if (r.empty()) return true;
        std::sort(r.begin(), r.end(), [](const R& x, const R& y) { return x.a < y.a; });
        const uint64_t pg = (uint64_t)sysconf(_SC_PAGESIZE);
        std::vector<uint8_t> buf;
        for (size_t s = 0; s < r.size();) {
            uint64_t lo = r[s].a, hi = r[s].b;
            size_t e = s + 1;
            while (e < r.size() && (r[e].a <= hi || r[e].a - hi < pg) && r[e].b - lo <= ((uint64_t)16 << 20)) {
                hi = std::max(hi, r[e].b);
                ++e;
            }
            if (!host_mapped(lo, hi)) {
                if (own_dispatch_log()) {
                    std::fprintf(stderr, "gx own-dispatch: card %d: kernargs [%#llx, %#llx) unmapped\n",
                                 device_, (unsigned long long)lo, (unsigned long long)hi);
                }
                return false;
            }
            buf.resize(hi - lo);
            if (!dev_read(buf.data(), (const void*)(uintptr_t)lo, buf.size())) return false;
            for (size_t j = s; j < e; ++j) {
                std::memcpy(args[r[j].i].data(), buf.data() + (r[j].a - lo), r[j].b - r[j].a);
            }
            s = e;
        }
        return true;
    }

    static bool is_kernel(const hsa_kernel_dispatch_packet_t& p) {
        return p.kernel_object != 0 && p.workgroup_size_x != 0;
    }

    // §50.4 Rev2: Skip up to 8 leading non-kernel stream-sync / SDMA-wait barriers before
    // matching the exact contiguous `nk` kernel packets + 0..4 trailing non-kernel barrier/nop
    // packets (replay() supplies its own packet-0 SYSTEM acquire and packet-(nk-1) SYSTEM release
    // + completion signal).
    static int kernel_span(const std::vector<hsa_kernel_dispatch_packet_t>& p, size_t& start_out) {
        size_t s = 0;
        while (s < p.size() && s < 8 && !is_kernel(p[s])) ++s;
        size_t nk = 0;
        while (s + nk < p.size() && is_kernel(p[s + nk])) ++nk;
        if (nk == 0 || p.size() - (s + nk) > 4) return -1;
        for (size_t i = s + nk; i < p.size(); ++i) {
            if (is_kernel(p[i])) return -1;
        }
        start_out = s;
        return (int)nk;
    }

    bool capture(hipGraphExec_t graph, Tape& t, size_t nodes, hipError_t& err) {
        std::vector<hsa_kernel_dispatch_packet_t> p;
        hsa_queue_t* hit_q = nullptr;
        const bool got = snap(graph, p, hit_q, err);
        if (err != hipSuccess) return true;
        if (!got && need_reprobe_ && reprobe_tries_ < 6) {
            if (t.launches > 0) --t.launches;
            return true;
        }
        size_t kstart = 0;
        const int nk = got ? kernel_span(p, kstart) : -1;
        auto give_up = [&](const char* why) {
            t.dead = true;
            t.cap.clear();
            t.cap_args.clear();
            if (own_dispatch_log()) {
                const uint32_t h0 = p.empty() ? 0u : (uint32_t)p.front().header;
                const uint32_t hN = p.empty() ? 0u : (uint32_t)p.back().header;
                size_t tot_k = 0;
                for (size_t i = 0; i < p.size(); ++i) tot_k += is_kernel(p[i]) ? 1u : 0u;
                std::fprintf(stderr,
                             "gx own-dispatch: card %d: exec %p (%zu nodes) stays on hipGraphLaunch: %s "
                             "[got=%d npkt=%zu tot_k=%zu kstart=%zu nk=%d nq=%zu h0=0x%x hN=0x%x]\n",
                             device_, (void*)graph, nodes, why, (int)got, p.size(), tot_k, kstart,
                             nk, queues_.size(), h0, hN);
            }
            return true;
        };
        if (nk < 0 || (size_t)nk != nodes) {
            if (t.launches < kFirstCapture + 3) return true;
            return give_up("packets do not map 1 kernel packet per node");
        }
        if (kstart > 0) p.erase(p.begin(), p.begin() + (ptrdiff_t)kstart);
        p.resize((size_t)nk);
        std::vector<std::vector<uint8_t>> args;
        if (!snap_args(p, args)) return give_up("kernargs not readable");
        if (t.cap.empty()) {
            t.q = hit_q;
            t.cap = std::move(p);
            t.cap_args = std::move(args);
            return true;
        }
        t.q = hit_q;
        bool same = (t.cap.size() == p.size());
        for (size_t i = 0; same && i < p.size(); ++i) {
            const auto& a = t.cap[i];
            const auto& b = p[i];
            same = (a.setup == b.setup || a.setup == 0 || b.setup == 0) &&
                   a.workgroup_size_x == b.workgroup_size_x &&
                   a.workgroup_size_y == b.workgroup_size_y &&
                   a.workgroup_size_z == b.workgroup_size_z &&
                   a.grid_size_x == b.grid_size_x &&
                   a.grid_size_y == b.grid_size_y &&
                   a.grid_size_z == b.grid_size_z &&
                   a.private_segment_size == b.private_segment_size &&
                   a.group_segment_size == b.group_segment_size &&
                   a.kernel_object == b.kernel_object &&
                   t.cap_args[i] == args[i];
        }
        for (size_t i = 0; same && i < p.size(); ++i) {
            if (t.cap[i].setup == 0) t.cap[i].setup = (p[i].setup != 0) ? p[i].setup : 3;
        }
        if (!same) {
            t.cap = std::move(p);
            t.cap_args = std::move(args);
            if (t.launches < kFirstCapture + 4) return true;
            return give_up("two launches did not submit identical packets");
        }
        // Defer VRAM allocation/H2D copy to idle entry of next launch (0 deadlock risk on 2-card peer AR!).
        t.pending_build = true;
        return true;
    }

    void build(hipGraphExec_t graph, Tape& t, size_t nodes) {
        t.pending_build = false;
        const size_t n = t.cap.size();
        if (n == 0) { t.dead = true; return; }
        std::vector<size_t> off(n);
        size_t total = 0;
        for (size_t i = 0; i < n; ++i) {
            off[i] = total;
            total += (t.cap_args[i].size() + kKargAlign - 1) / kKargAlign * kKargAlign;
        }
        std::vector<uint8_t> host(total ? total : kKargAlign, 0);
        for (size_t i = 0; i < n; ++i) {
            if (!t.cap_args[i].empty()) {
                std::memcpy(host.data() + off[i], t.cap_args[i].data(), t.cap_args[i].size());
            }
        }
        for (size_t i = 0; i < n; ++i) {
            if (kinfo(t.cap[i].kernel_object).pro) {
                const uint64_t m = GX_KACQ_MAGIC;
                std::memcpy(host.data() + off[i] + t.cap_args[i].size() - 256 + GX_KACQ_MAGIC_OFFSET,
                            &m, sizeof m);
            }
        }
        if (hipMalloc((void**)&t.karg, host.size()) != hipSuccess) {
            t.karg = nullptr;
            (void)hipGetLastError();
            t.dead = true;
            t.cap.clear();
            t.cap_args.clear();
            return;
        }
        if (hipMemcpy(t.karg, host.data(), host.size(), hipMemcpyHostToDevice) != hipSuccess) {
            (void)hipGetLastError();
            retire(t.karg);
            t.karg = nullptr;
            t.dead = true;
            t.cap.clear();
            t.cap_args.clear();
            return;
        }
        t.pk = t.cap;
        t.hdr.resize(n);
        int keep = 0;
        std::map<std::string, int> kept;
        for (size_t i = 0; i < n; ++i) {
            auto& p = t.pk[i];
            p.kernarg_address = t.karg + off[i];
            p.reserved2 = 0;
            const bool first = (i == 0);
            const bool last = (i + 1 == n);
            p.completion_signal.handle = last ? (uint64_t)(uintptr_t)sig_ : 0ull;
            const bool pro = kinfo(p.kernel_object).pro;
            const int acq = first ? HSA_FENCE_SCOPE_SYSTEM : (pro ? HSA_FENCE_SCOPE_NONE : HSA_FENCE_SCOPE_AGENT);
            const int rel = last ? HSA_FENCE_SCOPE_SYSTEM : HSA_FENCE_SCOPE_AGENT;
            if (!pro) {
                ++keep;
                if (own_dispatch_log()) ++kept[kname(p.kernel_object)];
            }
            const uint16_t h = (uint16_t)((HSA_PACKET_TYPE_KERNEL_DISPATCH << HSA_PACKET_HEADER_TYPE) |
                                          (1u << HSA_PACKET_HEADER_BARRIER) |
                                          (acq << HSA_PACKET_HEADER_ACQUIRE_FENCE_SCOPE) |
                                          (rel << HSA_PACKET_HEADER_RELEASE_FENCE_SCOPE));
            t.hdr[i] = (uint32_t)h | ((uint32_t)t.cap[i].setup << 16);
        }
        t.cap.clear();
        t.cap_args.clear();
        t.ready = true;
        if (own_dispatch_log()) {
            std::fprintf(stderr, "gx own-dispatch: card %d: exec %p (%zu nodes) READY: %zu pkts, %d keep acquire\n",
                         device_, (void*)graph, nodes, n, keep);
            for (const auto& kv : kept) {
                std::fprintf(stderr, "gx own-dispatch:   keeps acquire x%d %s\n", kv.second, kv.first.c_str());
            }
        }
    }

    bool replay(Tape& t, hipError_t& err) {
        const OwnDispatchHsa& h = OwnDispatchHsa::get();
        hsa_queue_t* q = t.q ? t.q : q_;
        const uint64_t n = t.pk.size();
        if (h.load_write_index(q) + n + 64 > h.load_read_index(q) + q->size) return false;
        const uint64_t w = h.add_write_index(q, n);
        while (w + n > h.load_read_index(q) + q->size) {
#if defined(__x86_64__)
            __builtin_ia32_pause();
#endif
        }
        auto* ring = (hsa_kernel_dispatch_packet_t*)q->base_address;
        const uint64_t mask = q->size - 1;
        for (uint64_t i = 0; i < n; ++i) {
            hsa_kernel_dispatch_packet_t* p = &ring[(w + i) & mask];
            std::memcpy(((char*)p) + 4, ((const char*)&t.pk[i]) + 4, sizeof(*p) - 4);
            __atomic_store_n((uint32_t*)p, t.hdr[i], __ATOMIC_RELEASE);
        }
        h.store_doorbell(q->doorbell_signal, (hsa_signal_value_t)(w + n - 1));
        --sig_next_;
        err = hipStreamWaitValue64(stream_, (void*)&sig_->value, (uint64_t)sig_next_,
                                   hipStreamWaitValueEq, ~0ull);
        return true;
    }

    int device_;
    hipStream_t stream_;
    bool broken_ = false;
    bool need_reprobe_ = false;
    int reprobe_tries_ = 0;
    hsa_queue_t* q_ = nullptr;
    std::vector<hsa_queue_t*> queues_;
    hipGraphExec_t probe_exec_ = nullptr;
    amd_signal_t* sig_ = nullptr;
    int64_t sig_next_ = 0;
    unsigned long long* probe_ = nullptr;
    unsigned long long* probe_dev_ = nullptr;
    std::unordered_map<hipGraphExec_t, Tape> tapes_;
    std::unordered_map<uint64_t, KInfo> kinfo_;
    std::map<uint64_t, std::string> names_;
    std::vector<char*> retired_;
    std::vector<void*> stages_;
    void* stage_ = nullptr;
    size_t stage_cap_ = 0;
    std::unordered_map<hipGraphExec_t, size_t> nodes_;
};

}  // namespace gx

#else

#include <hip/hip_runtime.h>
#include <cstddef>

namespace gx {
inline bool own_dispatch_enabled() { return false; }
inline bool own_dispatch_log() { return false; }
class OwnDispatch {
public:
    OwnDispatch(int, hipStream_t) {}
    void note(hipGraphExec_t, size_t) {}
    size_t noted(hipGraphExec_t) const { return 0; }
    void forget(hipGraphExec_t) {}
    void prepare(hipGraphExec_t) {}
    bool is_ready(hipGraphExec_t) const { return false; }
    bool launch(hipGraphExec_t, size_t, hipError_t&) { return false; }
};
}  // namespace gx

#endif  // GX_KACQ_ENABLE && __linux__ && !_WIN32
