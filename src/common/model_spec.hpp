// src/common/model_spec.hpp — Compile-time ModelSpec contract for family-portable Phase 4+ kernels
//
// Keeps Qwen3.8-Flash-Next (QfnSpec, default) 100% bit-identical in ISA while making every new
// Phase 4 persistent mini-megakernel, AR epilogue, LDS-staged lm_head, and 8-bit GDN state buffer
// parameterized against `Spec::*` (ready for Qwen4-35B-A3B TP1/TP2, Qwen4-Flash Day 0, and
// Qwen4-27B dense with zero hardcoded dimension literals).
//
// Select at compile time via `-DGX_MODEL_SPEC=QfnSpec` (default) or
// `-DGX_MODEL_SPEC=Qwen4_35B_Spec -DGX_MODEL_TP=1` (or `Qwen4_35B_TP1_Spec` / `Qwen4_35B_TP2_Spec`).
#pragma once

#include <cstddef>
#include <cstdint>
#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <thread>
#include <vector>
#if defined(__linux__) || defined(__unix__)
#include <unistd.h>
#if !defined(__HIP_DEVICE_COMPILE__)
#include <pthread.h>
#include <sched.h>
#endif
#endif
#if defined(__HIPCC__)
#include <hip/hip_runtime.h>
#endif

namespace gx {

// ---------------------------------------------------------------------------
// Qwen3.8-Flash-Next (QFN) — Default active TP=2 spec (exact 1-to-1 QFN match)
// ---------------------------------------------------------------------------
struct QfnSpec {
    // Layer stack
    static constexpr int kLayers        = 48;
    static constexpr int kGdnLayers     = 36;
    static constexpr int kQsaLayers     = 12;
    static constexpr int kQsaInterval   = 4;     // QSA on (L % kQsaInterval) == (kQsaInterval - 1)

    // Residual / Hyper-Connections
    static constexpr int kEmbd          = 2560;
    static constexpr int kHc            = 4;
    static constexpr int kD             = kEmbd * kHc;  // 10240
    static constexpr int kLR            = 320;

    // MoE / FFN
    static constexpr bool kIsMoe        = true;
    static constexpr int kFfn           = 640;
    static constexpr int kNExperts      = 512;
    static constexpr int kTopK          = 10;

    // Gated DeltaNet (GDN)
    static constexpr int kGdnVHeads     = 48;
    static constexpr int kGdnQkHeads    = 16;
    static constexpr int kGdnHeadDim    = 128;

    // QSA Sparse Attention + Block-4 Indexer
    static constexpr int kQsaQHeads     = 24;
    static constexpr int kQsaKvHeads    = 2;
    static constexpr int kQsaHeadDim    = 256;
    static constexpr int kIdxHeads      = 4;
    static constexpr int kIdxDim        = 128;
    static constexpr int kIdxWidth      = 2051;

    // PLE n-gram memory injection
    static constexpr int kPleLayer      = 1;
    static constexpr int kPleHeads      = 16;
    static constexpr int kPleHeadDim    = 160;

    // Vocabulary & Parallelism
    static constexpr int kVocab         = 248320;
    static constexpr int kTP            = 2;

    // ---- Derived per-rank / kernel tiling geometry ----
    static constexpr int kLocExp        = kIsMoe ? (kNExperts / kTP) : 0;              // 256
    static constexpr int kLocVHeads     = kGdnVHeads / kTP;                            // 24
    static constexpr int kLocQkHeads    = kGdnQkHeads / kTP;                           // 8
    static constexpr int kLocQHeads     = kQsaQHeads / kTP;                            // 12
    static constexpr int kLocKvHeads    = kQsaKvHeads / kTP;                           // 1
    static constexpr int kGqaRatio      = kQsaQHeads / kQsaKvHeads;                    // 12
    static constexpr int kGdnVPerQk     = kGdnVHeads / kGdnQkHeads;                    // 3
    static constexpr int kGdnQkvLoc     = (2 * kLocQkHeads + kLocVHeads) * kGdnHeadDim;// 5120
    static constexpr int kGdnGateLoc    = kLocVHeads * kGdnHeadDim;                    // 3072
    static constexpr int kQsaQLoc       = kLocQHeads * (2 * kQsaHeadDim);              // 6144
    static constexpr int kQsaOutKLoc    = kLocQHeads * kQsaHeadDim;                    // 3072
    static constexpr int kShLoc         = kFfn / kTP;                                  // 320
    static constexpr int kHeadRowsLoc   = kVocab / kTP;                                // 124160

    static constexpr int kArBlocks          = kEmbd / 8;                               // 320
    static constexpr int kArGroups          = 4;
    static constexpr int kArBlocksPerGroup  = kArBlocks / kArGroups;                   // 80
    static constexpr int kArF4PerGroup      = (kEmbd / 4) / kArGroups;                 // 160
    static constexpr int kFfnSubBlocks      = kFfn / 32;                               // 20
    static constexpr int kEmbdSubBlocks     = kEmbd / 32;                              // 80
    static constexpr int kDSubBlocks        = kD / 32;                                 // 320
    static constexpr int kLrSubBlocks       = kLR / 32;                                // 10
    static constexpr int kHcDownBlocksPerW  = kDSubBlocks / 8;                         // 40
    static constexpr int kHcDownIters       = kHcDownBlocksPerW / 8;                   // 5
    static constexpr int kHcRmsIters        = kEmbd / 256;                             // 10
    static constexpr int kGdnAbIters4       = kEmbd / 512;                             // 5
    static constexpr int kGdnStateSplits    = kGdnHeadDim / 32;                        // 4
    static constexpr int kExpertMatBytesQ2  = kFfn * (kEmbd / 4 + (kEmbd / 64) * 2);   // 460800
    static constexpr int kExpertBytesQ2     = 3 * kExpertMatBytesQ2;                   // 1382400

    static_assert(kLayers == kGdnLayers + kQsaLayers, "QfnSpec layer count mismatch");
    static_assert(kEmbd % 512 == 0 && kD % 256 == 0 && kLR % 32 == 0, "QfnSpec alignment");
    static_assert(kLrSubBlocks <= 16, "QfnSpec kLrSubBlocks must fit 16-lane half-warp");
    static_assert(kFfn % 32 == 0 && kVocab % kTP == 0, "QfnSpec FFN/vocab alignment");
    static_assert(kGdnVHeads % kTP == 0 && kGdnQkHeads % kTP == 0, "QfnSpec GDN TP split");
    static_assert(kQsaQHeads % kTP == 0 && kQsaKvHeads % kTP == 0, "QfnSpec QSA TP split");
    static_assert(kArBlocks % kArGroups == 0, "QfnSpec AR group split");
};

// ---------------------------------------------------------------------------
// Qwen4-35B-A3B (Documented / Inactive — supports both TP=1 and TP=2)
// ---------------------------------------------------------------------------
template <int TP = 2>
struct Qwen4_35B_SpecT {
    static_assert(TP == 1 || TP == 2, "Qwen4_35B_SpecT supports TP=1 or TP=2");

    // Layer stack
    static constexpr int kLayers        = 40;
    static constexpr int kGdnLayers     = 30;
    static constexpr int kQsaLayers     = 10;
    static constexpr int kQsaInterval   = 4;

    // Residual / Hyper-Connections
    static constexpr int kEmbd          = 2048;
    static constexpr int kHc            = 4;
    static constexpr int kD             = kEmbd * kHc;  // 8192
    static constexpr int kLR            = 256;

    // MoE / FFN
    static constexpr bool kIsMoe        = true;
    static constexpr int kFfn           = 512;
    static constexpr int kNExperts      = 256;
    static constexpr int kTopK          = 8;

    // Gated DeltaNet (GDN)
    static constexpr int kGdnVHeads     = 32;
    static constexpr int kGdnQkHeads    = 16;
    static constexpr int kGdnHeadDim    = 128;

    // QSA Sparse Attention + Block-4 Indexer
    static constexpr int kQsaQHeads     = 16;
    static constexpr int kQsaKvHeads    = 2;
    static constexpr int kQsaHeadDim    = 256;
    static constexpr int kIdxHeads      = 4;
    static constexpr int kIdxDim        = 128;
    static constexpr int kIdxWidth      = 2051;

    // PLE n-gram memory injection
    static constexpr int kPleLayer      = 1;
    static constexpr int kPleHeads      = 16;
    static constexpr int kPleHeadDim    = 128;

    // Vocabulary & Parallelism
    static constexpr int kVocab         = 248320;
    static constexpr int kTP            = TP;

    // ---- Derived per-rank / kernel tiling geometry ----
    static constexpr int kLocExp        = kIsMoe ? (kNExperts / kTP) : 0;              // 128 (TP2) / 256 (TP1)
    static constexpr int kLocVHeads     = kGdnVHeads / kTP;                            // 16  (TP2) / 32  (TP1)
    static constexpr int kLocQkHeads    = kGdnQkHeads / kTP;                           // 8   (TP2) / 16  (TP1)
    static constexpr int kLocQHeads     = kQsaQHeads / kTP;                            // 8   (TP2) / 16  (TP1)
    static constexpr int kLocKvHeads    = kQsaKvHeads / kTP;                           // 1   (TP2) / 2   (TP1)
    static constexpr int kGqaRatio      = kQsaQHeads / kQsaKvHeads;                    // 8
    static constexpr int kGdnVPerQk     = kGdnVHeads / kGdnQkHeads;                    // 2
    static constexpr int kGdnQkvLoc     = (2 * kLocQkHeads + kLocVHeads) * kGdnHeadDim;// 4096 / 8192
    static constexpr int kGdnGateLoc    = kLocVHeads * kGdnHeadDim;                    // 2048 / 4096
    static constexpr int kQsaQLoc       = kLocQHeads * (2 * kQsaHeadDim);              // 4096 / 8192
    static constexpr int kQsaOutKLoc    = kLocQHeads * kQsaHeadDim;                    // 2048 / 4096
    static constexpr int kShLoc         = kFfn / kTP;                                  // 256  / 512
    static constexpr int kHeadRowsLoc   = kVocab / kTP;                                // 124160 / 248320

    static constexpr int kArBlocks          = kEmbd / 8;                               // 256
    static constexpr int kArGroups          = 16;  // §50.1: 16 groups x 16 blks x 32 float4 (1 warp/grp)
    static constexpr int kArBlocksPerGroup  = kArBlocks / kArGroups;                   // 16
    static constexpr int kArF4PerGroup      = (kEmbd / 4) / kArGroups;                 // 32
    static constexpr int kFfnSubBlocks      = kFfn / 32;                               // 16
    static constexpr int kEmbdSubBlocks     = kEmbd / 32;                              // 64
    static constexpr int kDSubBlocks        = kD / 32;                                 // 256
    static constexpr int kLrSubBlocks       = kLR / 32;                                // 8
    static constexpr int kHcDownBlocksPerW  = kDSubBlocks / 8;                         // 32
    static constexpr int kHcDownIters       = kHcDownBlocksPerW / 8;                   // 4
    static constexpr int kHcRmsIters        = kEmbd / 256;                             // 8
    static constexpr int kGdnAbIters4       = kEmbd / 512;                             // 4
    static constexpr int kGdnStateSplits    = kGdnHeadDim / 32;                        // 4
    static constexpr int kExpertMatBytesQ2  = kFfn * (kEmbd / 4 + (kEmbd / 64) * 2);
    static constexpr int kExpertBytesQ2     = 3 * kExpertMatBytesQ2;

    static_assert(kLayers == kGdnLayers + kQsaLayers, "Qwen4_35B layer count mismatch");
    static_assert(kEmbd % 512 == 0 && kD % 256 == 0 && kLR % 32 == 0, "Qwen4_35B alignment");
    static_assert(kLrSubBlocks <= 16, "Qwen4_35B kLrSubBlocks must fit 16-lane half-warp");
    static_assert(kFfn % 32 == 0 && kVocab % kTP == 0, "Qwen4_35B FFN/vocab alignment");
    static_assert(kGdnVHeads % kTP == 0 && kGdnQkHeads % kTP == 0, "Qwen4_35B GDN TP split");
    static_assert(kQsaQHeads % kTP == 0 && kQsaKvHeads % kTP == 0, "Qwen4_35B QSA TP split");
    static_assert(kArBlocks % kArGroups == 0, "Qwen4_35B AR group split");
};

#ifndef GX_MODEL_TP
#define GX_MODEL_TP 2
#endif

using Qwen4_35B_TP1_Spec = Qwen4_35B_SpecT<1>;
using Qwen4_35B_TP2_Spec = Qwen4_35B_SpecT<2>;
using Qwen4_35B_Spec     = Qwen4_35B_SpecT<GX_MODEL_TP>;

#ifndef GX_MODEL_SPEC
#define GX_MODEL_SPEC QfnSpec
#endif

using ActiveSpec = GX_MODEL_SPEC;

// Compile-time upper bounds for device-global per-head completion counters so templated
// kernels can be instantiated for any Spec (including TP=1 35B/Flash) with static_assert checks.
static constexpr int kMaxLocVHeads = 64;
static constexpr int kMaxLocQHeads = 64;

// Portable host CPU topology & CLI --threads override (Wave 7D §52).
inline std::atomic<int>& cli_threads_storage() {
    static std::atomic<int> v{0};
    return v;
}

inline void set_cli_threads(int n) {
    cli_threads_storage().store(n > 0 ? n : 0, std::memory_order_relaxed);
}

inline int cli_threads() {
    return cli_threads_storage().load(std::memory_order_relaxed);
}

inline int host_logical_cpus() {
    static const int n = []() {
        int c = 0;
#if defined(_SC_NPROCESSORS_ONLN)
        long sc = ::sysconf(_SC_NPROCESSORS_ONLN);
        if (sc > 0 && sc <= 4096) c = (int)sc;
#endif
        if (c <= 0) c = (int)std::thread::hardware_concurrency();
        return (c > 0) ? c : 4;
    }();
    return n;
}

inline const std::vector<int>& host_phys_core_cpus() {
    static const std::vector<int> cpus = []() {
        std::vector<int> c_out;
#if defined(__linux__)
        for (int c = 0; c < 4096; ++c) {
            char path[160];
            std::snprintf(path, sizeof(path),
                          "/sys/devices/system/cpu/cpu%d/topology/thread_siblings_list", c);
            FILE* f = std::fopen(path, "r");
            if (!f) {
                if (c > 0) break;
                continue;
            }
            char buf[256] = {0};
            if (!std::fgets(buf, sizeof(buf), f)) buf[0] = 0;
            std::fclose(f);
            int mn = 1 << 30;
            for (char* p = buf; *p;) {
                while (*p && (*p < '0' || *p > '9')) ++p;
                if (!*p) break;
                const int v = std::atoi(p);
                if (v < mn) mn = v;
                while (*p >= '0' && *p <= '9') ++p;
            }
            if (mn != c) continue;
            c_out.push_back(c);
            if (c_out.size() >= 256) break;
        }
#endif
        if (c_out.empty()) {
            const int hc = host_logical_cpus();
            const int np = (hc >= 2) ? (hc / 2) : hc;
            for (int c = 0; c < np; ++c) c_out.push_back(c);
        }
        return c_out;
    }();
    return cpus;
}

inline int host_physical_cores() {
    const int n = (int)host_phys_core_cpus().size();
    return (n > 0) ? n : 1;
}

inline int default_host_threads() {
    const int ov = cli_threads();
    if (ov > 0) return ov;
    int nt = host_physical_cores();
    if (nt < 1) nt = 1;
    if (nt > 64) nt = 64;
    return nt;
}

// §52.2 (v0.1.2 Item 3a): Zero-sudo CPU Core-0 isolation & pinning helpers.
inline std::atomic<int>& cli_cpu_moe_skip_core0_storage() {
    static std::atomic<int> v{-1};  // -1 = unset, 0 = false, 1 = true
    return v;
}

inline void set_cli_cpu_moe_skip_core0(bool enable) {
    cli_cpu_moe_skip_core0_storage().store(enable ? 1 : 0, std::memory_order_relaxed);
}

inline bool cpu_moe_skip_core0_enabled() {
    const int cv = cli_cpu_moe_skip_core0_storage().load(std::memory_order_relaxed);
    if (cv >= 0) return cv != 0;
    const char* e = std::getenv("GX_CPU_MOE_SKIP_CORE0");
    if (e && *e) return std::atoi(e) != 0;
    return false;
}

inline std::vector<int> parse_cpu_list_spec(const char* spec, int max_cpus) {
    std::vector<int> out;
    if (!spec || !*spec || max_cpus <= 0) return out;
    auto push_unique = [&](int c) {
        if (c < 0 || c >= max_cpus) return;
        if (std::find(out.begin(), out.end(), c) == out.end()) out.push_back(c);
    };
    const char* p = spec;
    while (*p) {
        while (*p == ' ' || *p == ',' || *p == '\t') ++p;
        if (!*p) break;
        if (*p < '0' || *p > '9') {
            while (*p && *p != ',') ++p;
            continue;
        }
        char* end1 = nullptr;
        const long a = std::strtol(p, &end1, 10);
        p = end1;
        while (*p == ' ' || *p == '\t') ++p;
        if (*p == '-') {
            ++p;
            while (*p == ' ' || *p == '\t') ++p;
            if (*p >= '0' && *p <= '9') {
                char* end2 = nullptr;
                const long b = std::strtol(p, &end2, 10);
                p = end2;
                if (a <= b) {
                    for (long c = a; c <= b && out.size() < 256; ++c) push_unique((int)c);
                } else {
                    for (long c = a; c >= b && out.size() < 256; --c) push_unique((int)c);
                }
            }
        } else {
            push_unique((int)a);
        }
        while (*p && *p != ',') ++p;
    }
    return out;
}

inline std::vector<int> host_cpu_moe_cores() {
    const int max_cpus = host_logical_cpus();
    if (const char* ev = std::getenv("GX_CPU_MOE_CORES")) {
        if (*ev) {
            std::vector<int> custom = parse_cpu_list_spec(ev, max_cpus);
            if (!custom.empty()) return custom;
        }
    }
    const std::vector<int>& phys = host_phys_core_cpus();
    if (cpu_moe_skip_core0_enabled() && phys.size() >= 4) {
        std::vector<int> sub;
        sub.reserve(phys.size() - 1);
        for (size_t i = 1; i < phys.size(); ++i) sub.push_back(phys[i]);
        if (!sub.empty()) return sub;
    }
    return phys;
}

inline int host_core0_cpu() {
    const std::vector<int>& phys = host_phys_core_cpus();
    return phys.empty() ? 0 : phys[0];
}

inline bool cpu_moe_core0_is_isolated() {
    const std::vector<int>& phys = host_phys_core_cpus();
    if (phys.size() < 4) return false;
    const int c0 = phys[0];
    const std::vector<int> moe_cores = host_cpu_moe_cores();
    return std::find(moe_cores.begin(), moe_cores.end(), c0) == moe_cores.end();
}

inline int host_aux_service_cpu() {
    const int c0 = host_core0_cpu();
    if (cpu_moe_core0_is_isolated()) return c0;
#if defined(__linux__) && !defined(__HIP_DEVICE_COMPILE__)
    // When all physical cores are active for cpu_moe, prefer an SMT sibling of Core 0
    // that is not in host_cpu_moe_cores(), else Core 0.
    char path[160];
    std::snprintf(path, sizeof(path),
                  "/sys/devices/system/cpu/cpu%d/topology/thread_siblings_list", c0);
    if (FILE* f = std::fopen(path, "r")) {
        char buf[256] = {0};
        if (std::fgets(buf, sizeof(buf), f)) {
            const std::vector<int> sibs = parse_cpu_list_spec(buf, host_logical_cpus());
            const std::vector<int> moe_cores = host_cpu_moe_cores();
            for (int sc : sibs) {
                if (sc != c0 &&
                    std::find(moe_cores.begin(), moe_cores.end(), sc) == moe_cores.end()) {
                    std::fclose(f);
                    return sc;
                }
            }
        }
        std::fclose(f);
    }
#endif
    return c0;
}

inline void pin_thread_to_cpu(int cpu_id) {
#if defined(__linux__) && !defined(__HIP_DEVICE_COMPILE__)
    const char* np = std::getenv("GX_CPU_NO_PIN");
    if (np && np[0] == '1') return;
    if (cpu_id < 0 || cpu_id >= CPU_SETSIZE) return;
    cpu_set_t cs;
    CPU_ZERO(&cs);
    CPU_SET(cpu_id, &cs);
    (void)pthread_setaffinity_np(pthread_self(), sizeof(cs), &cs);
#else
    (void)cpu_id;
#endif
}

inline void pin_aux_thread_if_isolated() {
    if (cpu_moe_core0_is_isolated()) pin_thread_to_cpu(host_core0_cpu());
}

inline void pin_session_writer_thread() {
    pin_thread_to_cpu(host_aux_service_cpu());
}

#if defined(__HIPCC__)
// Dynamic RDNA3 CU count query (gfx1100/gfx1101/gfx1102): HIP reports WGP count (16..48 <= 64);
// 1 WGP = 2 CUs (96 on RX 7900 XTX, 84 on 7900 XT, 60 on 7800 XT, 54 on 7700 XT, 32 on 7600).
inline int rdna3_cu_count(int dev = -1) {
    static std::atomic<int> cache[16] = {};
    if (dev < 0) {
        if (hipGetDevice(&dev) != hipSuccess || dev < 0) dev = 0;
    }
    if (dev >= 0 && dev < 16) {
        const int c = cache[dev].load(std::memory_order_relaxed);
        if (c > 0) return c;
    }
    int mp = 0;
    if (hipDeviceGetAttribute(&mp, hipDeviceAttributeMultiprocessorCount, dev) != hipSuccess ||
        mp <= 0) {
        mp = 48;
    }
    int cu = (mp <= 64) ? (mp * 2) : mp;
    if (cu < 16) cu = 16;
    if (dev >= 0 && dev < 16) cache[dev].store(cu, std::memory_order_relaxed);
    return cu;
}
#endif

}  // namespace gx
