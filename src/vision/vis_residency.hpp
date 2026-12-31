// src/vision/vis_residency.hpp — Dynamic Zero-hipMalloc Vision Residency Engine (v0.3.5)
//
// Implements all 5 --mmproj-residency modes for Qwen4-35B-A3B & Qwen3.8-Flash-Next:
//   - auto : (1) lazy sticky vram lease if !nvme_moe_active && min_free_vram >= 2.0 GiB
//                (0 B at init(), evicted to dram),
//            (2) dram (normal host RAM / page-cache, 0 B permanent VRAM) whenever VRAM is
//                declined (--nvme-moe or tight post-pool VRAM) and
//                MemAvailable >= (4 GiB) + mmproj_bytes (isolating Vision on DDR5 -> PCIe 4.0 x8
//                away from NVMe P2P queues during B >= 2 continuous batching),
//            (3) nvme fallback ONLY when MemAvailable < (4 GiB) + mmproj_bytes (and O_DIRECT ok),
//                otherwise dram.
//   - dram : 0 hipMalloc/hipFree per turn; double-buffered layer pipeline into borrowed PfRun VRAM
//            overlapped on copy_st (R.dma_st ? R.dma_st : R.ar_st, 0 new Card-0 streams).
//   - nvme : 0 B host page cache (map_file=false); 4 KiB-aligned O_DIRECT coalesced stage plans
//            (handles both contiguous ponzles/QFN and scattered unsloth/ggml-org GGUFs + non-4K EOF)
//            via HipFile P2P into MTYPE_UC -> D2D cached PfRun VRAM (GUARDRAILS §1.17, calls
//            on_uc_used BEFORE writing shared_uc_vram & brackets with shared_nvme_arbiter()),
//            with clean IoUringBounceTransport fallback (n_posix_rd == 0).
//   - vram : permanent pre-unpacked F16 weights in dedicated cached VRAM + borrowed PfRun scratch.
//   - cpu  : exact FP32 reference fallback (encode_vit_cpu_fp32).
//
// Hard invariants:
//   - 0 pageable D2H (GUARDRAILS §1.9): all D2H copies stage through pinned h_out_pin_.
//   - 0 new HIP streams in encode_batch() (<= 4 Card-0 HW queues).
//   - Device + stream sync before destroying any HIP event/buffer (GUARDRAILS §1.12).
//   - Never run ViT WMMA directly on MTYPE_UC (GUARDRAILS §1.17).
#pragma once

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#if defined(__HIPCC__) || defined(__HIP_PLATFORM_AMD__)
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#endif

#include "serve/nvme_transport.hpp"
#include "vision/vis_types.hpp"

#ifndef GX_VIS_LOADER_STUBBED
#include "vision/mmproj_loader.hpp"
#include "vision/qwen4_vit_cpu.hpp"
#endif

#if defined(__HIPCC__) || defined(__HIP_PLATFORM_AMD__)
#include "vision/qwen4_vit_hip.hip"
#endif

#if !defined(__HIP_DEVICE_COMPILE__) && defined(__linux__)
#include <errno.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <sys/statfs.h>
#include <unistd.h>
#endif

namespace gx {
namespace vis {

// ============================================================================
// v0.5.5 Track P4 (M27): RAII Transient 2 x 16 MiB Pinned H2D Upload Ring
// ============================================================================
// Clean-room MIT adaptation of Carnelian PinnedUploadRing + UploadRingScope:
//   - Transient 2 x 16 MiB = 32 MiB pinned host bounce ring created ONLY inside
//     upload_vram_lease() and destroyed unconditionally BEFORE decode / OwnDispatch
//     capture begins -> 0 B permanent pinned RAM, 0 B permanent VRAM.
//   - Stream hygiene (GUARDRAILS §3.16): reuses caller's borrowed stream when
//     supplied (0 new streams), or destroys its transient stream on scope exit.
//   - Default ON (GX_V055_VIS_PIN_RING=1; opt-out via GX_V055_VIS_PIN_RING=0) — v0.5.5 silicon-certified
//     bit-identical win (-7.7..-12.4 ms on --mmproj-selftest, 0 B permanent pinned RAM/VRAM).

static inline bool vis_pin_ring_env_enabled() noexcept {
    const char* v = std::getenv("GX_V055_VIS_PIN_RING");
    if (v == nullptr || *v == '\0') return true;
    return std::atoi(v) != 0;
}

struct PinnedUploadRingOps {
    std::function<void*(size_t)>                               alloc_pin;
    std::function<void(void*)>                                 free_pin;
    std::function<void*()>                                     create_stream;
    std::function<void(void*)>                                 destroy_stream;
    std::function<void*()>                                     create_event;
    std::function<void(void*)>                                 destroy_event;
    std::function<bool(void*)>                                 sync_event;
    std::function<bool(void*, void*)>                          record_event;
    std::function<bool(void*, const void*, size_t, void*)>     h2d_async;
    std::function<bool(void*)>                                 sync_stream;
};

struct PinnedUploadRingStats {
    size_t   live_pinned_bytes    = 0;
    size_t   peak_pinned_bytes    = 0;
    int      live_owned_streams   = 0;
    int      live_events          = 0;
    uint64_t chunks_submitted     = 0;
    uint64_t bytes_uploaded       = 0;
    bool     used_borrowed_stream = false;
};

class PinnedUploadRingCore {
public:
    static constexpr size_t kSlotBytes = 16ull * 1024ull * 1024ull;  // 2 x 16 MiB = 32 MiB transient
    static constexpr int    kNumSlots  = 2;

    PinnedUploadRingCore(const PinnedUploadRingOps& ops,
                         void* borrowed_stream = nullptr,
                         size_t slot_bytes = kSlotBytes)
        : ops_(ops), slot_bytes_(slot_bytes) {
        if (slot_bytes_ == 0u || !ops_.alloc_pin || !ops_.free_pin ||
            !ops_.create_event || !ops_.destroy_event ||
            !ops_.sync_event || !ops_.record_event ||
            !ops_.h2d_async || !ops_.sync_stream) {
            return;
        }
        for (int s = 0; s < kNumSlots; ++s) {
            void* p = ops_.alloc_pin(slot_bytes_);
            if (!p) {
                destroy_noexcept();
                return;
            }
            slot_buf_[s] = static_cast<uint8_t*>(p);
            stats_.live_pinned_bytes += slot_bytes_;
            if (stats_.live_pinned_bytes > stats_.peak_pinned_bytes) {
                stats_.peak_pinned_bytes = stats_.live_pinned_bytes;
            }
        }
        if (borrowed_stream != nullptr) {
            stream_ = borrowed_stream;
            owns_stream_ = false;
            stats_.used_borrowed_stream = true;
        } else {
            if (!ops_.create_stream || !ops_.destroy_stream) {
                destroy_noexcept();
                return;
            }
            stream_ = ops_.create_stream();
            if (!stream_) {
                destroy_noexcept();
                return;
            }
            owns_stream_ = true;
            stats_.live_owned_streams = 1;
        }
        for (int s = 0; s < kNumSlots; ++s) {
            slot_ev_[s] = ops_.create_event();
            if (!slot_ev_[s]) {
                destroy_noexcept();
                return;
            }
            ++stats_.live_events;
        }
        active_ = true;
    }

    ~PinnedUploadRingCore() noexcept { destroy_noexcept(); }

    PinnedUploadRingCore(const PinnedUploadRingCore&) = delete;
    PinnedUploadRingCore& operator=(const PinnedUploadRingCore&) = delete;

    bool active() const noexcept { return active_; }
    const PinnedUploadRingStats& stats() const noexcept { return stats_; }

    // Upload arbitrary host bytes to device destination using alternating 16 MiB pinned slots.
    bool upload_bytes(void* d_dst, const void* h_src, size_t nbytes) {
        if (!active_) return false;
        if (nbytes == 0u) return true;
        if (!d_dst || !h_src) return false;

        uint8_t* dst = static_cast<uint8_t*>(d_dst);
        const uint8_t* src = static_cast<const uint8_t*>(h_src);
        size_t off = 0u;
        while (off < nbytes) {
            const size_t chunk = std::min(nbytes - off, slot_bytes_);
            const int s = cur_slot_;
            cur_slot_ ^= 1;
            if (slot_busy_[s]) {
                if (!ops_.sync_event(slot_ev_[s])) return false;
                slot_busy_[s] = false;
            }
            std::memcpy(slot_buf_[s], src + off, chunk);
            if (!ops_.h2d_async(dst + off, slot_buf_[s], chunk, stream_) ||
                !ops_.record_event(slot_ev_[s], stream_)) {
                return false;
            }
            slot_busy_[s] = true;
            ++stats_.chunks_submitted;
            stats_.bytes_uploaded += chunk;
            off += chunk;
        }
        return true;
    }

    // Drain all in-flight copies and release transient pinned buffers + transient stream.
    bool finish() {
        bool ok = true;
        if (active_ && stream_) {
            ok = ops_.sync_stream(stream_);
        }
        destroy_noexcept();
        return ok;
    }

    void destroy_noexcept() noexcept {
        if (stream_ && ops_.sync_stream) {
            (void)ops_.sync_stream(stream_);
        }
        for (int s = 0; s < kNumSlots; ++s) {
            slot_busy_[s] = false;
            if (slot_ev_[s] && ops_.destroy_event) {
                ops_.destroy_event(slot_ev_[s]);
                slot_ev_[s] = nullptr;
                --stats_.live_events;
            }
        }
        if (owns_stream_ && stream_ && ops_.destroy_stream) {
            ops_.destroy_stream(stream_);
            stream_ = nullptr;
            owns_stream_ = false;
            stats_.live_owned_streams = 0;
        } else {
            stream_ = nullptr;
        }
        for (int s = 0; s < kNumSlots; ++s) {
            if (slot_buf_[s] && ops_.free_pin) {
                ops_.free_pin(slot_buf_[s]);
                slot_buf_[s] = nullptr;
                stats_.live_pinned_bytes -= slot_bytes_;
            }
        }
        active_ = false;
    }

private:
    PinnedUploadRingOps   ops_;
    size_t                slot_bytes_  = kSlotBytes;
    bool                  active_      = false;
    bool                  owns_stream_ = false;
    void*                 stream_      = nullptr;
    uint8_t*              slot_buf_[kNumSlots]  = {nullptr, nullptr};
    void*                 slot_ev_[kNumSlots]   = {nullptr, nullptr};
    bool                  slot_busy_[kNumSlots] = {false, false};
    int                   cur_slot_    = 0;
    PinnedUploadRingStats stats_;
};

#if defined(__HIPCC__) || defined(__HIP_PLATFORM_AMD__)
inline PinnedUploadRingOps make_hip_upload_ring_ops(int dev) {
    PinnedUploadRingOps ops;
    ops.alloc_pin = [](size_t n) -> void* {
        void* p = nullptr;
        if (hipHostMalloc(&p, n, hipHostMallocPortable) != hipSuccess || !p) {
            (void)hipGetLastError();
            return nullptr;
        }
        return p;
    };
    ops.free_pin = [](void* p) {
        if (p) (void)hipHostFree(p);
    };
    ops.create_stream = [dev]() -> void* {
        if (hipSetDevice(dev) != hipSuccess) return nullptr;
        hipStream_t st = nullptr;
        if (hipStreamCreateWithFlags(&st, hipStreamNonBlocking) != hipSuccess) {
            (void)hipGetLastError();
            return nullptr;
        }
        return static_cast<void*>(st);
    };
    ops.destroy_stream = [dev](void* p) {
        if (!p) return;
        (void)hipSetDevice(dev);
        (void)hipStreamDestroy(static_cast<hipStream_t>(p));
    };
    ops.create_event = [dev]() -> void* {
        if (hipSetDevice(dev) != hipSuccess) return nullptr;
        hipEvent_t ev = nullptr;
        if (hipEventCreateWithFlags(&ev, hipEventDisableTiming) != hipSuccess) {
            (void)hipGetLastError();
            return nullptr;
        }
        return static_cast<void*>(ev);
    };
    ops.destroy_event = [dev](void* p) {
        if (!p) return;
        (void)hipSetDevice(dev);
        (void)hipEventDestroy(static_cast<hipEvent_t>(p));
    };
    ops.sync_event = [dev](void* p) -> bool {
        if (!p) return false;
        (void)hipSetDevice(dev);
        return hipEventSynchronize(static_cast<hipEvent_t>(p)) == hipSuccess;
    };
    ops.record_event = [dev](void* ev, void* st) -> bool {
        (void)hipSetDevice(dev);
        return hipEventRecord(static_cast<hipEvent_t>(ev), static_cast<hipStream_t>(st)) == hipSuccess;
    };
    ops.h2d_async = [dev](void* dst, const void* src, size_t n, void* st) -> bool {
        (void)hipSetDevice(dev);
        return hipMemcpyAsync(dst, src, n, hipMemcpyHostToDevice, static_cast<hipStream_t>(st)) == hipSuccess;
    };
    ops.sync_stream = [dev](void* st) -> bool {
        if (!st) return true;
        (void)hipSetDevice(dev);
        return hipStreamSynchronize(static_cast<hipStream_t>(st)) == hipSuccess;
    };
    return ops;
}
#endif

// ============================================================================
// 1. Pure-C++ Contracts & Planners (Unit-Tested Directly by Host Oracle)
// ============================================================================

static constexpr uint64_t kVisAlign256              = 256ull;
static constexpr uint64_t kVisAlign4K               = 4096ull;
static constexpr uint64_t kAutoMinDramHeadroomBytes = 4ULL << 30;     // 4.0 GiB (+ mmproj_bytes)
static constexpr uint64_t kAutoMinHostMemBytes      = kAutoMinDramHeadroomBytes;  // compat alias
static constexpr uint64_t kAutoMinFreeVramBytes     = 2048ULL << 20;  // 2.0 GiB
static constexpr uint64_t kAutoMemAvailProbe        = std::numeric_limits<uint64_t>::max();
static constexpr size_t   kVisOutPinChunkBytes      = 16ULL << 20;    // 16 MiB pinned D2H staging
static constexpr size_t   kVisMinPinSlotBytes       = 44ULL << 20;    // 44 MiB per H2D bounce slot

static inline constexpr size_t vis_align_up(size_t v, size_t a) noexcept {
    return (v + (a - 1u)) & ~(a - 1u);
}

static inline constexpr uint64_t vis_align_up_u64(uint64_t v, uint64_t a) noexcept {
    return (v + (a - 1u)) & ~(a - 1u);
}

// ----------------------------------------------------------------------------
// 1A. K-tail WMMA tile boundary proof helper (matches k_vit_wmma_gemm verbatim)
// ----------------------------------------------------------------------------
struct VisWmmaKBounds {
    int k_u4    = 0;  // K >> 3 (exact 16B uint4s per row)
    int n_tiles = 0;  // ceil(K / 32)
    int tail_u4 = 0;  // valid uint4s in final tile (1..4)
    bool valid  = false;
};

static inline VisWmmaKBounds vit_wmma_k_tile_bounds(int K) noexcept {
    VisWmmaKBounds b{};
    if (K <= 0 || (K & 7) != 0) return b;
    b.valid   = true;
    b.k_u4    = K >> 3;
    b.n_tiles = (K + 31) / 32;
    const int rem = b.k_u4 & 3;
    b.tail_u4 = (rem == 0) ? 4 : rem;
    return b;
}

static inline bool vit_wmma_k_load_ok(int k0, int c4, int K, int& out_kc) noexcept {
    const int k_u4 = K >> 3;
    out_kc = (k0 >> 3) + c4;
    return out_kc < k_u4;
}

// ----------------------------------------------------------------------------
// 1B. Linux Host Memory & File Size Probes + Auto Residency Decision Matrix
// ----------------------------------------------------------------------------
#if !defined(__HIP_DEVICE_COMPILE__) && defined(__linux__)

static inline bool vis_query_mem_available_bytes(uint64_t& out_bytes) noexcept {
    out_bytes = 0;
    if (const char* sim = std::getenv("GX_PREFLIGHT_SIM_MEMAVAIL_MIB")) {
        if (sim[0]) {
            char* endp = nullptr;
            const unsigned long long mib = std::strtoull(sim, &endp, 10);
            if (endp && endp != sim) {
                out_bytes = static_cast<uint64_t>(mib) << 20;
                return true;
            }
        }
    }
    FILE* f = std::fopen("/proc/meminfo", "r");
    if (!f) return false;
    char line[256];
    bool found = false;
    while (std::fgets(line, sizeof(line), f)) {
        unsigned long long kb = 0;
        if (std::sscanf(line, "MemAvailable: %llu kB", &kb) == 1) {
            out_bytes = static_cast<uint64_t>(kb) * 1024ULL;
            found = true;
            break;
        }
    }
    std::fclose(f);
    return found;
}

static inline uint64_t vis_query_file_size_bytes(const std::string& path) noexcept {
    if (path.empty()) return 0ull;
    struct stat st{};
    if (::stat(path.c_str(), &st) != 0 || st.st_size <= 0) return 0ull;
    return static_cast<uint64_t>(st.st_size);
}

#else

static inline bool vis_query_mem_available_bytes(uint64_t& out_bytes) noexcept {
    out_bytes = 0;
    return false;
}

static inline uint64_t vis_query_file_size_bytes(const std::string&) noexcept {
    return 0ull;
}

#endif

struct AutoResidencyInputs {
    ResidencyMode requested       = ResidencyMode::kAuto;
    bool          nvme_moe_active = false;
    uint64_t      mem_avail_bytes = kAutoMemAvailProbe;  // UINT64_MAX -> probe /proc/meminfo
    uint64_t      min_free_vram   = 0;
    bool          odirect_ok      = false;
    uint64_t      mmproj_bytes    = 0;  // mmproj file size; DRAM threshold = (4 GiB) + mmproj_bytes
};

struct AutoResidencyDecision {
    ResidencyMode effective_mode  = ResidencyMode::kDram;
    bool          lazy_vram_lease = false;
};

static inline AutoResidencyDecision select_auto_residency(const AutoResidencyInputs& in) noexcept {
    AutoResidencyDecision d{};
    if (in.requested != ResidencyMode::kAuto) {
        d.effective_mode  = in.requested;
        d.lazy_vram_lease = false;
        return d;
    }
    // 1. Lazy sticky VRAM lease when NVMe-MoE is inactive and >= 2.0 GiB VRAM is free.
    if (!in.nvme_moe_active && in.min_free_vram >= kAutoMinFreeVramBytes) {
        d.effective_mode  = ResidencyMode::kVram;
        d.lazy_vram_lease = true;  // 0 B VRAM allocated at init(); allocated lazily on first batch
        return d;
    }
    // 2. v0.5.5 S3a DRAM-Over-NVMe rule (when VRAM residency is declined):
    //    If MemAvailable >= (4 GiB) + mmproj_bytes, select kDram (normal host RAM / page-cache,
    //    0 B permanent VRAM, 0 B GPU-pinned cold pool) to keep Vision traffic off NVMe P2P queues.
    //    Fall back to kNvme ONLY when MemAvailable < (4 GiB) + mmproj_bytes (and O_DIRECT is ok).
    uint64_t mem_avail = in.mem_avail_bytes;
    if (mem_avail == kAutoMemAvailProbe) {
        uint64_t probed = 0;
        mem_avail = vis_query_mem_available_bytes(probed) ? probed : 0ull;
    }
    const uint64_t dram_thresh =
        (in.mmproj_bytes <= (std::numeric_limits<uint64_t>::max() - kAutoMinDramHeadroomBytes))
            ? (kAutoMinDramHeadroomBytes + in.mmproj_bytes)
            : std::numeric_limits<uint64_t>::max();
    if (mem_avail >= dram_thresh) {
        d.effective_mode  = ResidencyMode::kDram;
        d.lazy_vram_lease = false;
        return d;
    }
    if (in.odirect_ok) {
        d.effective_mode  = ResidencyMode::kNvme;
        d.lazy_vram_lease = false;
        return d;
    }
    d.effective_mode  = ResidencyMode::kDram;
    d.lazy_vram_lease = false;
    return d;
}

// ----------------------------------------------------------------------------
// 1C. 4 KiB-Aligned O_DIRECT Stage I/O Planner (Contiguous & Scattered GGUFs)
// ----------------------------------------------------------------------------
// Stock HuggingFace unsloth / ggml-org / paulccg mmproj GGUFs store a single ViT block's
// 12 tensors across non-contiguous multi-shard offsets (min..max span up to 795 MiB even
// though the 12 tensors sum to 29.1 MiB!), AND file_size is often not a multiple of 4 KiB.
// plan_stage_io() sorts a stage's tensors by abs_off, rounds each to 4 KiB pages, merges
// runs separated by <= gap_merge_bytes (giving 1 run on contiguous ponzles/QFN GGUFs and
// ~4-6 compact runs on scattered unsloth/ggml-org GGUFs), and isolates any partial <= 4095 B
// EOF tail page so O_DIRECT / HipFile never hit EINVAL or short-read EIO.
struct DiskIoRun {
    uint64_t file_off         = 0;  // 4 KiB-aligned offset in file
    uint64_t aligned_len      = 0;  // 4 KiB-aligned byte span (strictly <= odirect_safe_end if !is_eof_tail)
    uint64_t buf_off          = 0;  // 4 KiB-aligned destination byte offset inside stage slab
    uint32_t tail_valid_bytes = 0;  // valid bytes in [file_off .. file_size) iff is_eof_tail
    bool     is_eof_tail      = false;
};

static constexpr int kMaxStageTensors = 12;

struct StageIoPlan {
    int                    n_tensors       = 0;
    std::vector<DiskIoRun> runs;
    uint64_t               tensor_buf_off[kMaxStageTensors] = {};
    uint64_t               total_buf_bytes = 0;  // 4 KiB-aligned total slab bytes
    uint64_t               odirect_bytes   = 0;  // total non-EOF 4 KiB bytes transferred via O_DIRECT
    bool                   ok              = false;
};

static inline StageIoPlan plan_stage_io(const MmprojTensorInfo* const* tensors,
                                        int n_tensors,
                                        uint64_t file_size,
                                        uint64_t gap_merge_bytes = (64ULL << 10),
                                        uint64_t max_run_bytes   = (32ULL << 20)) {
    StageIoPlan plan{};
    if (!tensors || n_tensors <= 0 || n_tensors > kMaxStageTensors || file_size == 0) {
        return plan;
    }
    plan.n_tensors = n_tensors;

    struct TensorRef {
        int      orig_idx;
        uint64_t abs_off;
        uint64_t nbytes;
        uint64_t p_beg;
        uint64_t p_end;
    };
    TensorRef refs[kMaxStageTensors];
    for (int i = 0; i < n_tensors; ++i) {
        if (!tensors[i] || tensors[i]->nbytes == 0 ||
            tensors[i]->abs_off + tensors[i]->nbytes > file_size) {
            return plan;
        }
        const uint64_t off = tensors[i]->abs_off;
        const uint64_t end = off + tensors[i]->nbytes;
        refs[i].orig_idx = i;
        refs[i].abs_off  = off;
        refs[i].nbytes   = tensors[i]->nbytes;
        refs[i].p_beg    = off & ~(kVisAlign4K - 1ull);
        refs[i].p_end    = vis_align_up_u64(end, kVisAlign4K);
    }

    std::sort(refs, refs + n_tensors, [](const TensorRef& a, const TensorRef& b) {
        if (a.abs_off != b.abs_off) return a.abs_off < b.abs_off;
        return a.orig_idx < b.orig_idx;
    });

    const uint64_t safe_end = file_size & ~(kVisAlign4K - 1ull);
    const uint64_t eff_max_run =
        std::max<uint64_t>(kVisAlign4K, max_run_bytes & ~(kVisAlign4K - 1ull));

    uint64_t cur_buf_off = 0;
    int i = 0;
    while (i < n_tensors) {
        const uint64_t grp_beg = refs[i].p_beg;
        uint64_t grp_end = refs[i].p_end;
        int j = i + 1;
        while (j < n_tensors) {
            if (refs[j].p_beg <= grp_end + gap_merge_bytes) {
                if (refs[j].p_end > grp_end) grp_end = refs[j].p_end;
                ++j;
            } else {
                break;
            }
        }

        const uint64_t grp_buf_base = cur_buf_off;
        for (int k = i; k < j; ++k) {
            plan.tensor_buf_off[refs[k].orig_idx] = grp_buf_base + (refs[k].abs_off - grp_beg);
        }

        // Emit 4 KiB-aligned O_DIRECT runs covering [grp_beg .. min(grp_end, safe_end))
        const uint64_t od_end = std::min(grp_end, safe_end);
        uint64_t pos = grp_beg;
        while (pos < od_end) {
            const uint64_t len = std::min(eff_max_run, od_end - pos);
            DiskIoRun r{};
            r.file_off         = pos;
            r.aligned_len      = len;
            r.buf_off          = grp_buf_base + (pos - grp_beg);
            r.tail_valid_bytes = 0;
            r.is_eof_tail      = false;
            plan.runs.push_back(r);
            plan.odirect_bytes += len;
            pos += len;
        }

        // Emit isolated partial EOF tail page [safe_end .. file_size) if touched
        if (grp_end > safe_end) {
            const uint64_t tail_off = std::max(grp_beg, safe_end);
            DiskIoRun tr{};
            tr.file_off         = tail_off;
            tr.aligned_len      = kVisAlign4K;
            tr.buf_off          = grp_buf_base + (tail_off - grp_beg);
            tr.tail_valid_bytes = static_cast<uint32_t>(file_size - tail_off);
            tr.is_eof_tail      = true;
            plan.runs.push_back(tr);
        }

        cur_buf_off += (grp_end - grp_beg);
        i = j;
    }

    plan.total_buf_bytes = vis_align_up_u64(cur_buf_off, kVisAlign4K);
    plan.ok = true;
    return plan;
}

// ----------------------------------------------------------------------------
// 1D. Zero-hipMalloc PfRun Borrowed-VRAM Arena Partitioner
// ----------------------------------------------------------------------------
struct VisArenaReq {
    size_t  meta_bytes     = 0;   // W_still + patch_b + pos_embd + post_ln + index arrays
    size_t  slot_raw_bytes = 0;   // per-slot raw weight staging (0 in vram mode)
    size_t  slot_f16_bytes = 0;   // per-slot unpacked F16 weights (0 in vram or F16/BF16 in-place)
    int32_t max_img_raw    = 0;   // largest single image raw patch count
    int32_t total_raw      = 0;   // total raw patches in batch
    int32_t hidden         = 1152;
    int32_t ffn_hidden     = 4304;
    int32_t out_dim        = 2048;
};

struct VisArenaSlice {
    void*  ptr   = nullptr;
    size_t bytes = 0;
};

struct VisArenaPlan {
    bool          ok              = false;
    int32_t       cap_raw         = 0;  // max raw patches per micro-batch fitting with 0 hipMalloc
    VisArenaSlice slot_raw[2]     = {};
    VisArenaSlice slot_f16[2]     = {};
    VisArenaSlice meta            = {};
    VisArenaSlice x_f32           = {}; // [cap_raw, hidden] F32 (also holds final [cap_llm, out_dim] F32)
    VisArenaSlice x_f16           = {}; // [cap_raw, hidden] F16 (ln1, attn_out, ln2, post_ln -> [cap_llm, 4608])
    VisArenaSlice work            = {}; // aliased: patches_f16 / qkv_f32 / mlp_f16 / mm0_f16
    size_t        total_allocated = 0;
};

static inline void compute_vis_act_bytes(int32_t cap_raw, int32_t hidden,
                                         int32_t ffn_hidden, int32_t out_dim,
                                         size_t& out_x_f32, size_t& out_x_f16,
                                         size_t& out_work) noexcept {
    const size_t nr = static_cast<size_t>(cap_raw);
    const size_t nl = nr >> 2;
    const size_t h  = static_cast<size_t>(hidden);
    const size_t ff = static_cast<size_t>(ffn_hidden);
    const size_t od = static_cast<size_t>(out_dim);

    const size_t x_f32_need = std::max(nr * h * sizeof(float), nl * od * sizeof(float));
    const size_t x_f16_need = nr * h * sizeof(uint16_t);
    const size_t w_patches  = nr * 768u * sizeof(uint16_t);
    const size_t w_qkv      = nr * (3u * h) * sizeof(float);
    const size_t w_mlp      = nr * ff * sizeof(uint16_t);
    const size_t w_mm0      = nl * (4u * h) * sizeof(uint16_t);
    const size_t work_need  = std::max({w_patches, w_qkv, w_mlp, w_mm0});

    out_x_f32 = vis_align_up(x_f32_need, kVisAlign256);
    out_x_f16 = vis_align_up(x_f16_need, kVisAlign256);
    out_work  = vis_align_up(work_need, kVisAlign256);
}

static inline VisArenaPlan plan_vis_arena(const PfBorrowInfo& borrow, const VisArenaReq& req) {
    VisArenaPlan plan{};
    if (borrow.n_segs <= 0 || req.total_raw <= 0 || req.max_img_raw <= 0 ||
        req.max_img_raw > req.total_raw || req.hidden <= 0) {
        return plan;
    }

    struct SegCursor {
        uintptr_t base = 0;
        size_t    len  = 0;
        size_t    cur  = 0;
    };
    const int n_segs = std::min(borrow.n_segs, kMaxVisBorrowSegs);
    SegCursor base_segs[kMaxVisBorrowSegs];
    int n_valid = 0;
    for (int i = 0; i < n_segs; ++i) {
        if (!borrow.seg_ptr[i] || borrow.seg_bytes[i] < kVisAlign256) continue;
        const uintptr_t raw = reinterpret_cast<uintptr_t>(borrow.seg_ptr[i]);
        const uintptr_t al  = (raw + (kVisAlign256 - 1u)) & ~(uintptr_t)(kVisAlign256 - 1u);
        const size_t pad    = static_cast<size_t>(al - raw);
        if (borrow.seg_bytes[i] <= pad) continue;
        base_segs[n_valid].base = al;
        base_segs[n_valid].len  = (borrow.seg_bytes[i] - pad) & ~(size_t)(kVisAlign256 - 1u);
        base_segs[n_valid].cur  = 0;
        if (base_segs[n_valid].len >= kVisAlign256) ++n_valid;
    }
    if (n_valid == 0) return plan;

    // Best-fit allocator preserves the largest segment (C.arena) for the big work/qkv buffer.
    auto best_fit_alloc = [](SegCursor* segs, int n, size_t sz, VisArenaSlice& out) -> bool {
        out = VisArenaSlice{};
        if (sz == 0) return true;
        const size_t need = vis_align_up(sz, kVisAlign256);
        int best = -1;
        size_t best_rem = std::numeric_limits<size_t>::max();
        for (int i = 0; i < n; ++i) {
            const size_t rem = segs[i].len - segs[i].cur;
            if (rem >= need && rem < best_rem) {
                best_rem = rem;
                best = i;
            }
        }
        if (best < 0) return false;
        out.ptr   = reinterpret_cast<void*>(segs[best].base + segs[best].cur);
        out.bytes = need;
        segs[best].cur += need;
        return true;
    };

    // Place fixed buffers first (weight slots + constants/meta).
    if (!best_fit_alloc(base_segs, n_valid, req.slot_raw_bytes, plan.slot_raw[0]) ||
        !best_fit_alloc(base_segs, n_valid, req.slot_raw_bytes, plan.slot_raw[1]) ||
        !best_fit_alloc(base_segs, n_valid, req.slot_f16_bytes, plan.slot_f16[0]) ||
        !best_fit_alloc(base_segs, n_valid, req.slot_f16_bytes, plan.slot_f16[1]) ||
        !best_fit_alloc(base_segs, n_valid, req.meta_bytes, plan.meta)) {
        return VisArenaPlan{};
    }

    auto try_cap = [&](int32_t cap_raw, VisArenaSlice& s_work,
                       VisArenaSlice& s_x32, VisArenaSlice& s_x16) -> bool {
        SegCursor tmp[kMaxVisBorrowSegs];
        for (int i = 0; i < n_valid; ++i) tmp[i] = base_segs[i];
        size_t bx32 = 0, bx16 = 0, bwork = 0;
        compute_vis_act_bytes(cap_raw, req.hidden, req.ffn_hidden, req.out_dim, bx32, bx16, bwork);
        // Allocate largest activation first (work -> x_f32 -> x_f16).
        return best_fit_alloc(tmp, n_valid, bwork, s_work) &&
               best_fit_alloc(tmp, n_valid, bx32, s_x32) &&
               best_fit_alloc(tmp, n_valid, bx16, s_x16);
    };

    VisArenaSlice sw{}, sx32{}, sx16{};
    if (try_cap(req.total_raw, sw, sx32, sx16)) {
        plan.cap_raw = req.total_raw;
    } else {
        // Must at least fit the single largest image.
        if (!try_cap(req.max_img_raw, sw, sx32, sx16)) {
            return VisArenaPlan{};
        }
        // Binary search maximum cap_raw in [max_img_raw .. total_raw] (4-aligned).
        int32_t lo = req.max_img_raw;
        int32_t hi = req.total_raw;
        int32_t best_cap = lo;
        while (lo <= hi) {
            int32_t mid = lo + ((hi - lo) >> 1);
            mid = std::max(req.max_img_raw, mid & ~3);
            VisArenaSlice tw{}, tx32{}, tx16{};
            if (try_cap(mid, tw, tx32, tx16)) {
                best_cap = mid;
                sw = tw; sx32 = tx32; sx16 = tx16;
                if (mid + 4 > hi) break;
                lo = mid + 4;
            } else {
                if (mid <= lo) break;
                hi = mid - 4;
            }
        }
        plan.cap_raw = best_cap;
    }

    plan.work  = sw;
    plan.x_f32 = sx32;
    plan.x_f16 = sx16;
    plan.total_allocated =
        plan.slot_raw[0].bytes + plan.slot_raw[1].bytes +
        plan.slot_f16[0].bytes + plan.slot_f16[1].bytes +
        plan.meta.bytes + plan.work.bytes + plan.x_f32.bytes + plan.x_f16.bytes;
    plan.ok = true;
    return plan;
}

// Groups consecutive images into contiguous micro-batches each with sum_raw <= cap_raw.
// Never splits inside an image; preserves exact image order.
static inline std::vector<std::pair<int32_t, int32_t>>
plan_image_microbatches(const PackedImageBatch& batch, int32_t cap_raw) {
    std::vector<std::pair<int32_t, int32_t>> out;
    if (batch.cu_seqlens.size() < 2 || cap_raw <= 0) return out;
    const int32_t n_imgs = static_cast<int32_t>(batch.cu_seqlens.size()) - 1;
    int32_t i = 0;
    while (i < n_imgs) {
        int32_t j = i;
        int32_t acc = 0;
        while (j < n_imgs) {
            const int32_t nr = batch.cu_seqlens[static_cast<size_t>(j + 1)] -
                               batch.cu_seqlens[static_cast<size_t>(j)];
            if (j > i && acc + nr > cap_raw) break;
            acc += nr;
            ++j;
        }
        out.emplace_back(i, j);
        i = j;
    }
    return out;
}

// ----------------------------------------------------------------------------
// 1E. Linux Read-Only O_DIRECT Probing
// ----------------------------------------------------------------------------
#if !defined(__HIP_DEVICE_COMPILE__) && defined(__linux__)

static inline bool vis_probe_file_odirect_ro(const std::string& path, std::string& err_out) {
    if (path.empty()) {
        err_out = "empty mmproj path";
        return false;
    }
    struct statfs sf{};
    if (::statfs(path.c_str(), &sf) == 0) {
        const unsigned long ft = static_cast<unsigned long>(sf.f_type);
        // Reject TMPFS / RAMFS (Linux 7.0 allows O_DIRECT on tmpfs; GUARDRAILS §3.16).
        if (ft == 0x01021994UL || ft == 0x858458f6UL) {
            err_out = "mmproj resides on tmpfs/ramfs";
            return false;
        }
    }
    const int fd = ::open(path.c_str(), O_RDONLY | O_DIRECT | O_CLOEXEC);
    if (fd < 0) {
        err_out = std::string("O_DIRECT open failed: ") + std::strerror(errno);
        return false;
    }
    struct stat st{};
    if (::fstat(fd, &st) != 0 || st.st_size <= 0) {
        err_out = "fstat failed on mmproj";
        ::close(fd);
        return false;
    }
    void* buf = nullptr;
    if (::posix_memalign(&buf, kVisAlign4K, kVisAlign4K) != 0 || !buf) {
        err_out = "posix_memalign(4096) failed";
        ::close(fd);
        return false;
    }
    const ssize_t nr = ::pread(fd, buf, kVisAlign4K, 0);
    const int rerr = errno;
    std::free(buf);
    ::close(fd);
    if (nr <= 0) {
        err_out = std::string("O_DIRECT pread failed: ") + std::strerror(rerr ? rerr : EIO);
        return false;
    }
    return true;
}

#else

static inline bool vis_probe_file_odirect_ro(const std::string&, std::string& err_out) {
    err_out = "O_DIRECT unsupported on non-Linux platform";
    return false;
}

#endif  // !defined(__HIP_DEVICE_COMPILE__) && defined(__linux__)

// ============================================================================
// 2. GPU Dynamic Residency Engine (gx::vis::VisEngine)
// ============================================================================
#if defined(__HIPCC__) || defined(__HIP_PLATFORM_AMD__)

struct VisEngine {
public:
    VisEngine() = default;
    ~VisEngine() { shutdown(); }

    VisEngine(const VisEngine&) = delete;
    VisEngine& operator=(const VisEngine&) = delete;

    bool is_loaded() const { return loaded_; }
    const MmprojMeta& meta() const { return model_.meta; }
    ResidencyMode active_mode() const { return active_mode_; }

    bool init(const VisRuntimeConfig& cfg,
              int expected_out_dim,
              int primary_dev,
              int n_tp,
              const int* devs,
              bool nvme_moe_active,
              std::string& err) {
        shutdown();
        if (cfg.mmproj_path.empty()) {
            err = "VisEngine::init: empty mmproj_path";
            return false;
        }
        cfg_         = cfg;
        primary_dev_ = (primary_dev >= 0) ? primary_dev : 0;
        tp_devs_.clear();
        if (n_tp > 0 && devs) {
            for (int i = 0; i < n_tp; ++i) tp_devs_.push_back(devs[i]);
        } else {
            tp_devs_.push_back(primary_dev_);
        }

        // Probe O_DIRECT, mmproj file size (0 B page cache), and min free VRAM across TP ranks.
        // Host /proc/meminfo MemAvailable is probed on demand inside select_auto_residency()
        // whenever requested == kAuto and VRAM residency is declined.
        std::string od_err;
        const bool od_ok = vis_probe_file_odirect_ro(cfg.mmproj_path, od_err);
        const uint64_t min_free_vram = query_min_free_vram();
        const uint64_t mmproj_bytes  = vis_query_file_size_bytes(cfg.mmproj_path);

        AutoResidencyInputs ain{};
        ain.requested       = cfg.residency;
        ain.nvme_moe_active = nvme_moe_active;
        ain.mem_avail_bytes = kAutoMemAvailProbe;
        ain.min_free_vram   = min_free_vram;
        ain.odirect_ok      = od_ok;
        ain.mmproj_bytes    = mmproj_bytes;

        const AutoResidencyDecision dec = select_auto_residency(ain);
        active_mode_     = dec.effective_mode;
        lazy_vram_lease_ = dec.lazy_vram_lease;

        // map_file = false in nvme mode (0 B host page cache) AND during lazy auto-vram init!
        const bool map_file =
            (active_mode_ == ResidencyMode::kDram) ||
            (active_mode_ == ResidencyMode::kCpu) ||
            (active_mode_ == ResidencyMode::kVram && !lazy_vram_lease_);

        if (!model_.load(cfg.mmproj_path, expected_out_dim, map_file, err)) {
            shutdown();
            return false;
        }
        if (model_.meta.depth <= 0 ||
            static_cast<int>(model_.layers.size()) < model_.meta.depth) {
            err = "VisEngine::init: invalid model layer count";
            shutdown();
            return false;
        }
        if ((model_.meta.ffn_hidden & 15) != 0 ||
            model_.meta.head_dim <= 0 || model_.meta.head_dim > 128 ||
            (model_.meta.head_dim & 1) != 0) {
            err = "VisEngine::init: unsupported ViT geometry (require even head_dim<=128, ffn_hidden%16==0)";
            shutdown();
            return false;
        }

        if (!build_stage_plans(err)) {
            shutdown();
            return false;
        }

        // Initialize NVMe O_DIRECT transport if active_mode_ == kNvme.
        if (active_mode_ == ResidencyMode::kNvme) {
            if (!init_nvme_transport(err)) {
                shutdown();
                return false;
            }
        }

        // Create lightweight synchronization events on primary_dev_ (0 new HIP streams!).
        if (active_mode_ != ResidencyMode::kCpu) {
            if (hipSetDevice(primary_dev_) != hipSuccess) {
                err = "VisEngine::init: hipSetDevice failed";
                shutdown();
                return false;
            }
            for (int s = 0; s < 2; ++s) {
                if (hipEventCreateWithFlags(&ev_h2d_done_[s], hipEventDisableTiming) != hipSuccess ||
                    hipEventCreateWithFlags(&ev_comp_done_[s], hipEventDisableTiming) != hipSuccess) {
                    err = "VisEngine::init: hipEventCreateWithFlags failed";
                    shutdown();
                    return false;
                }
            }
            if (hipEventCreateWithFlags(&ev_uc_d2d_done_, hipEventDisableTiming) != hipSuccess) {
                err = "VisEngine::init: hipEventCreateWithFlags(uc) failed";
                shutdown();
                return false;
            }
            events_ready_ = true;
        }

        // Explicit --mmproj-residency vram uploads weights eagerly at init().
        // Auto-selected lazy sticky vram allocates 0 B here and uploads on first encode_batch().
        if (active_mode_ == ResidencyMode::kVram && !lazy_vram_lease_) {
            if (!upload_vram_lease(err)) {
                shutdown();
                return false;
            }
        }

        loaded_ = true;
        return true;
    }

    void evict_vram_lease() {
        if (d_vram_weights_) {
            (void)hipSetDevice(primary_dev_);
            (void)hipDeviceSynchronize();
            (void)hipFree(d_vram_weights_);
            d_vram_weights_     = nullptr;
            vram_weights_bytes_ = 0;
        }
        vram_resident_   = false;
        lazy_vram_lease_ = false;
        vram_layers_.clear();
        if (loaded_ && active_mode_ == ResidencyMode::kVram) {
            active_mode_ = ResidencyMode::kDram;
        }
    }

    void shutdown() {
        // GUARDRAILS §1.12: bind device + sync before destroying HIP objects.
        if (events_ready_ || d_vram_weights_ || d_own_uc_ || h_own_pin_[0] || h_own_pin_[1] || h_out_pin_) {
            (void)hipSetDevice(primary_dev_);
            (void)hipDeviceSynchronize();
        }
        evict_vram_lease();
        shutdown_nvme_transport();

        if (events_ready_) {
            for (int s = 0; s < 2; ++s) {
                if (ev_h2d_done_[s])  { (void)hipEventDestroy(ev_h2d_done_[s]);  ev_h2d_done_[s]  = nullptr; }
                if (ev_comp_done_[s]) { (void)hipEventDestroy(ev_comp_done_[s]); ev_comp_done_[s] = nullptr; }
            }
            if (ev_uc_d2d_done_) {
                (void)hipEventDestroy(ev_uc_d2d_done_);
                ev_uc_d2d_done_ = nullptr;
            }
            events_ready_ = false;
        }

        for (int s = 0; s < 2; ++s) {
            if (h_own_pin_[s]) {
                (void)hipHostFree(h_own_pin_[s]);
                h_own_pin_[s] = nullptr;
            }
        }
        h_own_pin_bytes_ = 0;

        if (h_out_pin_) {
            (void)hipHostFree(h_out_pin_);
            h_out_pin_ = nullptr;
        }
        h_out_pin_bytes_ = 0;

        stage_plans_.clear();
        stage_gpu_native_.clear();
        model_.close();
        loaded_          = false;
        active_mode_     = ResidencyMode::kAuto;
        lazy_vram_lease_ = false;
    }

    bool encode_batch(const PackedImageBatch& batch,
                      const PfBorrowInfo& borrow,
                      hipStream_t compute_st,
                      hipStream_t copy_st,
                      void* shared_uc_vram,
                      size_t shared_uc_bytes,
                      void (*on_uc_used)(void*),
                      void* on_uc_ctx,
                      std::vector<float>& out_emb_f32,
                      VisEncodeStats* stats,
                      std::string& err) {
        const auto t0 = std::chrono::steady_clock::now();
        VisEncodeStats st_local{};
        st_local.used_mode = active_mode_;
        st_local.total_raw = batch.total_raw;
        st_local.total_llm = batch.total_llm;

        if (!loaded_) {
            err = "VisEngine::encode_batch: engine not initialized";
            return false;
        }
        if (batch.total_raw == 0) {
            out_emb_f32.clear();
            st_local.n_images = 0;
            if (stats) *stats = st_local;
            return true;
        }
        if (!validate_batch(batch, err)) return false;
        st_local.n_images = static_cast<int32_t>(batch.cu_seqlens.size()) - 1;

        // CPU fallback mode
        if (active_mode_ == ResidencyMode::kCpu) {
            if (!encode_vit_cpu_fp32(model_, batch, out_emb_f32, err)) return false;
            st_local.encode_ms = elapsed_ms(t0);
            if (stats) *stats = st_local;
            return true;
        }

        if (hipSetDevice(primary_dev_) != hipSuccess) {
            err = "VisEngine::encode_batch: hipSetDevice failed";
            return false;
        }
        if (!copy_st) copy_st = compute_st;

        // Lazy sticky VRAM lease activation on first image arrival under --mmproj-residency auto.
        if (active_mode_ == ResidencyMode::kVram && lazy_vram_lease_ && !vram_resident_) {
            const uint64_t min_free = query_min_free_vram();
            bool lease_ok = false;
            if (min_free >= kAutoMinFreeVramBytes) {
                std::string lease_err;
                if (model_.ensure_mapped(lease_err) && upload_vram_lease(lease_err)) {
                    lease_ok = true;
                    st_local.n_hip_malloc += 1;
                }
            }
            if (!lease_ok) {
                // Clean fallback to dram -> borrowed PfRun VRAM
                lazy_vram_lease_ = false;
                active_mode_     = ResidencyMode::kDram;
                st_local.used_mode = ResidencyMode::kDram;
                if (!model_.ensure_mapped(err)) return false;
            }
        }
        if (active_mode_ == ResidencyMode::kDram && !model_.mmap_base) {
            if (!model_.ensure_mapped(err)) return false;
        }

        // Ensure pinned D2H output staging buffer exists once (GUARDRAILS §1.9).
        if (!ensure_out_pin(err)) return false;

        // Compute arena requirements and partition borrowed PfRun VRAM (0 hipMalloc!).
        const bool is_vram = (active_mode_ == ResidencyMode::kVram && vram_resident_);
        int32_t max_img_raw = 0;
        for (int32_t m = 0; m < st_local.n_images; ++m) {
            const int32_t nr = batch.cu_seqlens[static_cast<size_t>(m + 1)] -
                               batch.cu_seqlens[static_cast<size_t>(m)];
            if (nr > max_img_raw) max_img_raw = nr;
        }

        VisArenaReq areq{};
        areq.meta_bytes     = compute_meta_bytes(batch.total_raw, st_local.n_images, is_vram);
        areq.slot_raw_bytes = is_vram ? 0u : max_slot_raw_bytes_;
        areq.slot_f16_bytes = (is_vram || !needs_separate_unpack_) ? 0u : max_slot_f16_bytes_;
        areq.max_img_raw    = max_img_raw;
        areq.total_raw      = batch.total_raw;
        areq.hidden         = model_.meta.hidden;
        areq.ffn_hidden     = model_.meta.ffn_hidden;
        areq.out_dim        = model_.meta.out_dim;

        void* temp_vram = nullptr;
        PfBorrowInfo eff_borrow = borrow;
        VisArenaPlan arena = plan_vis_arena(eff_borrow, areq);
        if (!arena.ok) {
            if (borrow.n_segs == 0) {
                // Standalone fallback (e.g. --mmproj-selftest before LLM PfRun exists).
                size_t bx32 = 0, bx16 = 0, bwork = 0;
                compute_vis_act_bytes(batch.total_raw, areq.hidden, areq.ffn_hidden, areq.out_dim,
                                      bx32, bx16, bwork);
                const size_t need =
                    2u * vis_align_up(areq.slot_raw_bytes, kVisAlign256) +
                    2u * vis_align_up(areq.slot_f16_bytes, kVisAlign256) +
                    vis_align_up(areq.meta_bytes, kVisAlign256) +
                    bx32 + bx16 + bwork + 4096u;
                if (hipMalloc(&temp_vram, need) != hipSuccess || !temp_vram) {
                    err = "VisEngine::encode_batch: standalone hipMalloc failed";
                    return false;
                }
                st_local.n_hip_malloc += 1;
                eff_borrow.n_segs       = 1;
                eff_borrow.seg_ptr[0]   = temp_vram;
                eff_borrow.seg_bytes[0] = need;
                arena = plan_vis_arena(eff_borrow, areq);
            }
            if (!arena.ok) {
                if (temp_vram) {
                    (void)hipFree(temp_vram);
                    st_local.n_hip_free += 1;
                }
                err = "VisEngine::encode_batch: borrowed PfRun VRAM insufficient for ViT batch";
                return false;
            }
        }

        // Select host pinned bounce buffers (reuse borrow.dma_pin when large enough).
        uint8_t* h_pin[2] = {nullptr, nullptr};
        size_t   h_pin_cap = 0;
        if (!acquire_host_pin(borrow, is_vram, h_pin, h_pin_cap, err)) {
            if (temp_vram) { (void)hipFree(temp_vram); st_local.n_hip_free += 1; }
            return false;
        }

        // Prepare HipFile MTYPE_UC staging pointer for nvme mode (if HipFile active).
        uint8_t* uc_vram = nullptr;
        size_t   uc_cap  = 0;
        bool     uc_is_shared = false;
        uint64_t hf_nvfs_before = 0, hf_posix_before = 0;
        (void)hf_nvfs_before;
        (void)hf_posix_before;
        if (active_mode_ == ResidencyMode::kNvme && hf_active_) {
            if (shared_uc_vram && shared_uc_bytes >= (4ULL << 20)) {
                uc_vram      = static_cast<uint8_t*>(shared_uc_vram);
                uc_cap       = shared_uc_bytes & ~(size_t)(kVisAlign4K - 1u);
                uc_is_shared = true;
            } else {
                if (!ensure_own_uc_staging(err, st_local)) {
                    if (temp_vram) { (void)hipFree(temp_vram); st_local.n_hip_free += 1; }
                    return false;
                }
                uc_vram      = d_own_uc_;
                uc_cap       = d_own_uc_bytes_;
                uc_is_shared = false;
            }
#if !defined(__HIP_DEVICE_COMPILE__) && defined(__linux__)
            (void)gx::nvme::shared_hipfile_driver().get_l3_read_stats(hf_nvfs_before, hf_posix_before);
#endif
        }

        // Output buffer sized to [total_llm, out_dim]
        out_emb_f32.resize(static_cast<size_t>(batch.total_llm) *
                           static_cast<size_t>(model_.meta.out_dim));

        // Micro-batch over images automatically if total_raw > arena.cap_raw (e.g. 16x 1080p on 35B TP=1).
        const auto mbs = plan_image_microbatches(batch, arena.cap_raw);
        bool ok = true;
        for (const auto& range : mbs) {
            ok = run_microbatch(batch, range.first, range.second, is_vram, arena,
                                compute_st, copy_st, h_pin, h_pin_cap,
                                uc_vram, uc_cap, uc_is_shared, on_uc_used, on_uc_ctx,
                                out_emb_f32, st_local, err);
            if (!ok) break;
        }

        // Quiesce streams before returning borrowed PfRun VRAM to caller.
        (void)hipStreamSynchronize(copy_st);
        if (compute_st != copy_st) (void)hipStreamSynchronize(compute_st);

#if !defined(__HIP_DEVICE_COMPILE__) && defined(__linux__)
        if (active_mode_ == ResidencyMode::kNvme && hf_active_) {
            uint64_t hf_nvfs_after = 0, hf_posix_after = 0;
            if (gx::nvme::shared_hipfile_driver().get_l3_read_stats(hf_nvfs_after, hf_posix_after)) {
                if (hf_posix_after >= hf_posix_before) {
                    st_local.n_posix_rd += (hf_posix_after - hf_posix_before);
                }
            }
        }
#endif

        if (temp_vram) {
            (void)hipFree(temp_vram);
            st_local.n_hip_free += 1;
        }

        st_local.encode_ms = elapsed_ms(t0);
        if (stats) *stats = st_local;
        return ok;
    }

    // Standalone numerical oracle (--mmproj-selftest):
    // Builds a deterministic 2-image heterogeneous batch (128x160 + 192x128 -> N_raw=176, N_llm=44),
    // exercising non-square cu_seqlens, 2D RoPE, 48x48 bilinear pos_embed, 4304/4352 FFN tail WMMA,
    // gelu_pytorch_tanh MLP, and cancellation-safe erff/erfcf PatchMerger.
    // Verifies GPU WMMA + FlashAttention vs encode_vit_cpu_fp32: cos >= 0.99995, max_abs <= 2e-3.
    bool run_selftest(int dev, std::string& report) {
        if (!loaded_) {
            report = "FAIL: VisEngine not loaded";
            return false;
        }
        const PackedImageBatch batch = make_selftest_batch();

        std::vector<float> cpu_emb;
        std::string err;
        if (!encode_vit_cpu_fp32(model_, batch, cpu_emb, err)) {
            report = "FAIL: encode_vit_cpu_fp32 failed: " + err;
            return false;
        }

        const int target_dev = (dev >= 0) ? dev : primary_dev_;
        if (hipSetDevice(target_dev) != hipSuccess) {
            report = "FAIL: hipSetDevice failed in run_selftest";
            return false;
        }
        hipStream_t st = nullptr;
        if (hipStreamCreateWithFlags(&st, hipStreamNonBlocking) != hipSuccess) {
            report = "FAIL: hipStreamCreateWithFlags failed in run_selftest";
            return false;
        }

        // If configured as cpu-only, temporarily force dram GPU path to verify GPU kernels.
        const ResidencyMode saved_mode = active_mode_;
        const int saved_dev = primary_dev_;
        bool created_tmp_events = false;
        primary_dev_ = target_dev;
        if (active_mode_ == ResidencyMode::kCpu) {
            active_mode_ = ResidencyMode::kDram;
        }
        if (!events_ready_) {
            for (int s = 0; s < 2; ++s) {
                (void)hipEventCreateWithFlags(&ev_h2d_done_[s], hipEventDisableTiming);
                (void)hipEventCreateWithFlags(&ev_comp_done_[s], hipEventDisableTiming);
            }
            (void)hipEventCreateWithFlags(&ev_uc_d2d_done_, hipEventDisableTiming);
            events_ready_ = true;
            created_tmp_events = true;
        }

        std::vector<float> gpu_emb;
        VisEncodeStats stats{};
        const bool ok = encode_batch(batch, PfBorrowInfo{}, st, st,
                                     nullptr, 0, nullptr, nullptr,
                                     gpu_emb, &stats, err);

        (void)hipStreamSynchronize(st);
        (void)hipStreamDestroy(st);
        if (created_tmp_events) {
            for (int s = 0; s < 2; ++s) {
                if (ev_h2d_done_[s])  { (void)hipEventDestroy(ev_h2d_done_[s]);  ev_h2d_done_[s]  = nullptr; }
                if (ev_comp_done_[s]) { (void)hipEventDestroy(ev_comp_done_[s]); ev_comp_done_[s] = nullptr; }
            }
            if (ev_uc_d2d_done_) { (void)hipEventDestroy(ev_uc_d2d_done_); ev_uc_d2d_done_ = nullptr; }
            events_ready_ = false;
        }
        active_mode_ = saved_mode;
        primary_dev_ = saved_dev;

        if (!ok) {
            report = "FAIL: GPU encode_batch failed: " + err;
            return false;
        }
        if (cpu_emb.size() != gpu_emb.size() || cpu_emb.empty()) {
            report = "FAIL: output size mismatch";
            return false;
        }

        double dot = 0.0, na = 0.0, nb = 0.0, max_abs = 0.0;
        bool has_nan = false;
        for (size_t i = 0; i < cpu_emb.size(); ++i) {
            const double a = static_cast<double>(cpu_emb[i]);
            const double b = static_cast<double>(gpu_emb[i]);
            if (!std::isfinite(a) || !std::isfinite(b)) { has_nan = true; break; }
            dot += a * b;
            na  += a * a;
            nb  += b * b;
            const double d = std::fabs(a - b);
            if (d > max_abs) max_abs = d;
        }
        const double cos_sim = (na > 0.0 && nb > 0.0) ? (dot / (std::sqrt(na) * std::sqrt(nb))) : 0.0;
        const bool pass = (!has_nan) && (cos_sim >= 0.99995) && (max_abs <= 2e-3);

        char buf[512];
        std::snprintf(buf, sizeof(buf),
                      "mmproj-selftest %s: mode=%s depth=%d ffn=%d out_dim=%d "
                      "imgs=2 raw=176 llm=44 cos=%.8f max_abs=%.6f ms=%.2f",
                      pass ? "PASS" : "FAIL",
                      residency_mode_name(stats.used_mode),
                      model_.meta.depth, model_.meta.ffn_hidden, model_.meta.out_dim,
                      cos_sim, max_abs, stats.encode_ms);
        report = buf;
        return pass;
    }

private:
    struct StageMeta {
        // For DRAM packed layout (256B-aligned tightly packed tensors)
        uint64_t dram_off[kMaxStageTensors] = {};
        uint32_t dram_type[kMaxStageTensors] = {};
        size_t   dram_total_bytes = 0;
        // For unpacked F16 buffers inside d_slot_f16 (only weight matrices: up to 4 per block, 1 per mm)
        size_t   f16_off[4] = {};
        size_t   f16_total_bytes = 0;
    };

    struct VramLayerPtrs {
        const float*  ln1_w = nullptr;
        const float*  ln1_b = nullptr;
        const __half* qkv_w = nullptr;
        const float*  qkv_b = nullptr;
        const __half* out_w = nullptr;
        const float*  out_b = nullptr;
        const float*  ln2_w = nullptr;
        const float*  ln2_b = nullptr;
        const __half* up_w  = nullptr;
        const float*  up_b  = nullptr;
        const __half* down_w = nullptr;
        const float*  down_b = nullptr;
    };

    struct VramMergerPtrs {
        const __half* w_still   = nullptr;
        const float*  patch_b   = nullptr;
        const float*  pos_embd  = nullptr;
        const float*  post_ln_w = nullptr;
        const float*  post_ln_b = nullptr;
        const __half* mm0_w     = nullptr;
        const float*  mm0_b     = nullptr;
        const __half* mm2_w     = nullptr;
        const float*  mm2_b     = nullptr;
    };

    static double elapsed_ms(std::chrono::steady_clock::time_point t0) {
        const auto dt = std::chrono::steady_clock::now() - t0;
        return std::chrono::duration<double, std::milli>(dt).count();
    }

    static bool is_gpu_native_weight_type(uint32_t t) noexcept {
        return t == kGgmlTypeF16 || t == kGgmlTypeBF16 || t == kGgmlTypeF32 ||
               t == kGgmlTypeQ8_0 || t == kGgmlTypeMXFP4;
    }

    static int64_t tensor_nelems(const MmprojTensorInfo& ti) noexcept {
        int64_t n = 1;
        const uint32_t nd = (ti.ndims > 0 && ti.ndims <= 4) ? ti.ndims : 1u;
        for (uint32_t i = 0; i < nd; ++i) n *= std::max<int64_t>(1, ti.ne[i]);
        return n;
    }

    static bool validate_batch(const PackedImageBatch& batch, std::string& err) {
        if (batch.cu_seqlens.size() < 2) {
            err = "VisEngine: cu_seqlens must have >= 2 entries";
            return false;
        }
        const size_t n_imgs = batch.cu_seqlens.size() - 1;
        if (batch.cu_seqlens.front() != 0 || batch.cu_seqlens.back() != batch.total_raw) {
            err = "VisEngine: cu_seqlens endpoints mismatch total_raw";
            return false;
        }
        if ((batch.total_raw & 3) != 0 || batch.total_llm != (batch.total_raw >> 2)) {
            err = "VisEngine: total_raw must be 4 * total_llm";
            return false;
        }
        if (batch.img_h_grid.size() != n_imgs || batch.img_w_grid.size() != n_imgs ||
            batch.grid_h.size() != static_cast<size_t>(batch.total_raw) ||
            batch.grid_w.size() != static_cast<size_t>(batch.total_raw) ||
            batch.patches_chw.size() != static_cast<size_t>(batch.total_raw) * 768u) {
            err = "VisEngine: PackedImageBatch array size mismatch";
            return false;
        }
        for (size_t m = 0; m < n_imgs; ++m) {
            const int32_t len = batch.cu_seqlens[m + 1] - batch.cu_seqlens[m];
            if (len <= 0 || (len & 3) != 0) {
                err = "VisEngine: invalid per-image patch count in cu_seqlens";
                return false;
            }
        }
        return true;
    }

    static PackedImageBatch make_selftest_batch() {
        PackedImageBatch b{};
        const int32_t dims[2][2] = {{8, 10}, {12, 8}};  // 128x160 (80 raw) + 192x128 (96 raw) = 176 raw
        b.cu_seqlens.push_back(0);
        for (int m = 0; m < 2; ++m) {
            const int32_t hg = dims[m][0];
            const int32_t wg = dims[m][1];
            const int32_t hm = hg >> 1;
            const int32_t wm = wg >> 1;
            b.img_h_grid.push_back(hg);
            b.img_w_grid.push_back(wg);
            for (int32_t mr = 0; mr < hm; ++mr) {
                for (int32_t mc = 0; mc < wm; ++mc) {
                    for (int32_t sr = 0; sr < 2; ++sr) {
                        for (int32_t sc = 0; sc < 2; ++sc) {
                            const int32_t gh = mr * 2 + sr;
                            const int32_t gw = mc * 2 + sc;
                            b.grid_h.push_back(gh);
                            b.grid_w.push_back(gw);
                            for (int c = 0; c < 3; ++c) {
                                for (int py = 0; py < 16; ++py) {
                                    for (int px = 0; px < 16; ++px) {
                                        const float v =
                                            0.55f * std::sin(0.17f * (gh * 16 + py) + 0.31f * (m + 1)) +
                                            0.35f * std::cos(0.23f * (gw * 16 + px) + 0.73f * (c + 1));
                                        b.patches_chw.push_back(v);
                                    }
                                }
                            }
                        }
                    }
                }
            }
            b.total_raw += hg * wg;
            b.total_llm += hm * wm;
            b.cu_seqlens.push_back(b.total_raw);
        }
        return b;
    }

    uint64_t query_min_free_vram() const {
        uint64_t min_free = std::numeric_limits<uint64_t>::max();
        int cur_dev = 0;
        (void)hipGetDevice(&cur_dev);
        for (int d : tp_devs_) {
            if (hipSetDevice(d) != hipSuccess) continue;
            size_t fr = 0, tot = 0;
            if (hipMemGetInfo(&fr, &tot) == hipSuccess) {
                if (static_cast<uint64_t>(fr) < min_free) min_free = static_cast<uint64_t>(fr);
            }
        }
        (void)hipSetDevice(cur_dev);
        return (min_free == std::numeric_limits<uint64_t>::max()) ? 0ull : min_free;
    }

    int num_stages() const noexcept { return model_.meta.depth + 2; }

    void get_stage_tensors(int stage, const MmprojTensorInfo* out[kMaxStageTensors], int& n_out) const {
        if (stage < model_.meta.depth) {
            const MmprojLayer& L = model_.layers[static_cast<size_t>(stage)];
            out[0]  = &L.ln1_w;  out[1]  = &L.ln1_b;
            out[2]  = &L.qkv_w;  out[3]  = &L.qkv_b;
            out[4]  = &L.out_w;  out[5]  = &L.out_b;
            out[6]  = &L.ln2_w;  out[7]  = &L.ln2_b;
            out[8]  = &L.up_w;   out[9]  = &L.up_b;
            out[10] = &L.down_w; out[11] = &L.down_b;
            n_out = 12;
        } else if (stage == model_.meta.depth) {
            out[0] = &model_.merger.mm0_w;
            out[1] = &model_.merger.mm0_b;
            n_out = 2;
        } else {
            out[0] = &model_.merger.mm2_w;
            out[1] = &model_.merger.mm2_b;
            n_out = 2;
        }
    }

    static bool is_stage_weight_idx(int stage, int depth, int k) noexcept {
        if (stage < depth) return (k == 2 || k == 4 || k == 8 || k == 10);
        return (k == 0);
    }

    static int weight_slot_idx(int stage, int depth, int k) noexcept {
        if (stage < depth) {
            if (k == 2) return 0;
            if (k == 4) return 1;
            if (k == 8) return 2;
            if (k == 10) return 3;
            return -1;
        }
        return (k == 0) ? 0 : -1;
    }

    bool build_stage_plans(std::string& err) {
        const int nst = num_stages();
        stage_plans_.assign(static_cast<size_t>(nst), StageIoPlan{});
        stage_meta_.assign(static_cast<size_t>(nst), StageMeta{});
        stage_gpu_native_.assign(static_cast<size_t>(nst), 1u);

        max_slot_raw_bytes_    = 0;
        max_slot_f16_bytes_    = 0;
        max_dram_stage_bytes_  = 0;
        needs_separate_unpack_ = false;

        for (int s = 0; s < nst; ++s) {
            const MmprojTensorInfo* ts[kMaxStageTensors] = {};
            int nt = 0;
            get_stage_tensors(s, ts, nt);

            StageIoPlan p = plan_stage_io(ts, nt, model_.file_size);
            if (!p.ok) {
                err = "VisEngine::build_stage_plans: invalid tensor offset in stage " + std::to_string(s);
                return false;
            }
            stage_plans_[static_cast<size_t>(s)] = p;

            StageMeta sm{};
            size_t dcur = 0;
            size_t fcur = 0;
            for (int k = 0; k < nt; ++k) {
                const MmprojTensorInfo& ti = *ts[k];
                const bool is_w = is_stage_weight_idx(s, model_.meta.depth, k);
                const int64_t nel = tensor_nelems(ti);

                if (is_w) {
                    if (!is_gpu_native_weight_type(ti.type)) {
                        stage_gpu_native_[static_cast<size_t>(s)] = 0u;
                        if (active_mode_ == ResidencyMode::kNvme) {
                            err = "VisEngine: nvme mode requires F16/BF16/F32/Q8_0/MXFP4 weight tensor (" +
                                  ti.name + ")";
                            return false;
                        }
                    }
                    // Tightly packed DRAM representation (exotic types pre-dequanted to F16 on host)
                    sm.dram_off[k]  = dcur;
                    sm.dram_type[k] = is_gpu_native_weight_type(ti.type) ? ti.type : kGgmlTypeF16;
                    const size_t db = is_gpu_native_weight_type(ti.type)
                                          ? static_cast<size_t>(ti.nbytes)
                                          : static_cast<size_t>(nel) * sizeof(__half);
                    dcur += vis_align_up(db, kVisAlign256);

                    // Unpacked F16 slice needed whenever not F16/BF16 in-place (or unaligned in nvme)
                    const bool align16_ok = ((p.tensor_buf_off[k] & 15u) == 0u);
                    const bool inplace_ok = (ti.type == kGgmlTypeF16 || ti.type == kGgmlTypeBF16) && align16_ok;
                    if (!inplace_ok && is_gpu_native_weight_type(ti.type)) {
                        needs_separate_unpack_ = true;
                        const int wi = weight_slot_idx(s, model_.meta.depth, k);
                        sm.f16_off[wi] = fcur;
                        fcur += vis_align_up(static_cast<size_t>(nel) * sizeof(__half), kVisAlign256);
                    }
                } else {
                    // Norms & biases -> F32 (nvme mode reads directly from raw GGUF slab as float*)
                    if (active_mode_ == ResidencyMode::kNvme && ti.type != kGgmlTypeF32) {
                        err = "VisEngine: nvme mode requires F32 norm/bias tensor (" + ti.name + ")";
                        return false;
                    }
                    sm.dram_off[k]  = dcur;
                    sm.dram_type[k] = kGgmlTypeF32;
                    dcur += vis_align_up(static_cast<size_t>(nel) * sizeof(float), kVisAlign256);
                }
            }
            sm.dram_total_bytes = vis_align_up(dcur, kVisAlign256);
            sm.f16_total_bytes  = vis_align_up(fcur, kVisAlign256);
            stage_meta_[static_cast<size_t>(s)] = sm;

            const size_t raw_need = (active_mode_ == ResidencyMode::kNvme)
                                        ? static_cast<size_t>(p.total_buf_bytes)
                                        : sm.dram_total_bytes;
            if (raw_need > max_slot_raw_bytes_) max_slot_raw_bytes_ = raw_need;
            if (sm.f16_total_bytes > max_slot_f16_bytes_) max_slot_f16_bytes_ = sm.f16_total_bytes;
            if (sm.dram_total_bytes > max_dram_stage_bytes_) max_dram_stage_bytes_ = sm.dram_total_bytes;
        }
        return true;
    }

    size_t compute_meta_bytes(int32_t total_raw, int32_t n_imgs, bool is_vram) const noexcept {
        size_t sz = 0;
        if (!is_vram) {
            sz += vis_align_up(static_cast<size_t>(model_.meta.hidden) * 768u * sizeof(__half), kVisAlign256);
            sz += vis_align_up(static_cast<size_t>(model_.meta.hidden) * sizeof(float), kVisAlign256);
            sz += vis_align_up(static_cast<size_t>(model_.meta.num_pos) *
                               static_cast<size_t>(model_.meta.hidden) * sizeof(float), kVisAlign256);
            sz += vis_align_up(static_cast<size_t>(model_.meta.hidden) * sizeof(float), kVisAlign256);
            sz += vis_align_up(static_cast<size_t>(model_.meta.hidden) * sizeof(float), kVisAlign256);
        }
        sz += vis_align_up(static_cast<size_t>(n_imgs + 1) * sizeof(int32_t), kVisAlign256);
        sz += vis_align_up(static_cast<size_t>(total_raw) * sizeof(int32_t), kVisAlign256);  // grid_h
        sz += vis_align_up(static_cast<size_t>(total_raw) * sizeof(int32_t), kVisAlign256);  // grid_w
        sz += vis_align_up(static_cast<size_t>(total_raw) * sizeof(int32_t), kVisAlign256);  // img_id
        sz += vis_align_up(static_cast<size_t>(n_imgs) * sizeof(int32_t), kVisAlign256);     // img_h_grid
        sz += vis_align_up(static_cast<size_t>(n_imgs) * sizeof(int32_t), kVisAlign256);     // img_w_grid
        return vis_align_up(sz, kVisAlign256);
    }

    bool init_nvme_transport(std::string& err) {
#if !defined(__HIP_DEVICE_COMPILE__) && defined(__linux__)
        odirect_fd_ = ::open(model_.path.c_str(), O_RDONLY | O_DIRECT | O_CLOEXEC);
        if (odirect_fd_ < 0) {
            err = std::string("VisEngine: O_DIRECT open failed on ") + model_.path + ": " +
                  std::strerror(errno);
            return false;
        }
        // Cache single partial <= 4095 B EOF tail page once (0 page-cache bloat, 0 O_DIRECT short-read EIO).
        const uint64_t safe_end = model_.file_size & ~(kVisAlign4K - 1ull);
        if (model_.file_size > safe_end) {
            void* p = nullptr;
            if (::posix_memalign(&p, kVisAlign4K, kVisAlign4K) != 0 || !p) {
                err = "VisEngine: posix_memalign(4096) for EOF tail failed";
                return false;
            }
            std::memset(p, 0, kVisAlign4K);
            const ssize_t nr = ::pread(odirect_fd_, p, kVisAlign4K, static_cast<off_t>(safe_end));
            const uint64_t expect = model_.file_size - safe_end;
            if (nr < static_cast<ssize_t>(expect)) {
                std::free(p);
                err = "VisEngine: O_DIRECT pread of EOF tail page failed";
                return false;
            }
            eof_tail_page_  = static_cast<uint8_t*>(p);
            eof_tail_valid_ = static_cast<uint32_t>(expect);
        }

        // Prefer HipFile AIS P2P driver (GUARDRAILS §1.17 MTYPE_UC -> D2D).
        std::string herr;
        auto& drv = gx::nvme::shared_hipfile_driver();
        if (drv.acquire(herr)) {
            hf_acquired_ = true;
            if (drv.register_fd(odirect_fd_, hf_fh_, herr)) {
                (void)drv.create_batch(32u, hf_bh_);
                hf_active_ = true;
                return true;
            }
            drv.release();
            hf_acquired_ = false;
        }

        // Clean fallback to IoUringBounceTransport (O_DIRECT -> anon bounce -> pinned H2D, n_posix_rd == 0).
        if (safe_end > 0) {
            gx::nvme::IoUringBounceConfig ucfg{};
            ucfg.num_slots            = 2u;
            ucfg.slot_bytes           = 32ULL << 20;  // matches StageIoPlan default max_run_bytes (32 MiB)
            ucfg.chunk_bytes          = 512u * 1024u;
            ucfg.sq_entries           = 256u;
            ucfg.enable_sqpoll        = false;
            ucfg.register_buffers     = true;
            ucfg.allow_pread_fallback = true;
            uring_ = std::make_unique<gx::nvme::IoUringBounceTransport>(ucfg);
            if (!uring_->open_store(odirect_fd_, static_cast<size_t>(safe_end), err)) {
                uring_.reset();
                return false;
            }
        }
        return true;
#else
        err = "VisEngine: nvme mode requires Linux";
        return false;
#endif
    }

    void shutdown_nvme_transport() {
#if !defined(__HIP_DEVICE_COMPILE__) && defined(__linux__)
        if (hf_acquired_) {
            auto& drv = gx::nvme::shared_hipfile_driver();
            if (d_own_uc_) {
                drv.deregister_vram(d_own_uc_);
                (void)hipSetDevice(primary_dev_);
                (void)hipFree(d_own_uc_);
                d_own_uc_       = nullptr;
                d_own_uc_bytes_ = 0;
            }
            if (hf_bh_) { drv.destroy_batch(hf_bh_); hf_bh_ = nullptr; }
            if (hf_fh_) { drv.deregister_fd(hf_fh_); hf_fh_ = nullptr; }
            drv.release();
            hf_acquired_ = false;
        }
        hf_active_ = false;
        if (uring_) {
            uring_->shutdown();
            uring_.reset();
        }
        if (eof_tail_page_) {
            std::free(eof_tail_page_);
            eof_tail_page_  = nullptr;
            eof_tail_valid_ = 0;
        }
        if (odirect_fd_ >= 0) {
            ::close(odirect_fd_);
            odirect_fd_ = -1;
        }
#endif
    }

    bool ensure_own_uc_staging(std::string& err, VisEncodeStats& st_local) {
#if !defined(__HIP_DEVICE_COMPILE__) && defined(__linux__)
        if (d_own_uc_) return true;
        const size_t want = vis_align_up(
            std::min<size_t>(std::max<size_t>(max_slot_raw_bytes_, 4ULL << 20), 48ULL << 20),
            kVisAlign4K);
        void* p = nullptr;
        if (hipExtMallocWithFlags(&p, want, hipDeviceMallocUncached) != hipSuccess || !p) {
            err = "VisEngine: hipExtMallocWithFlags(hipDeviceMallocUncached) failed";
            return false;
        }
        std::string herr;
        if (!gx::nvme::shared_hipfile_driver().register_vram(p, want, herr)) {
            (void)hipFree(p);
            err = "VisEngine: HipFile register_vram(MTYPE_UC) failed: " + herr;
            return false;
        }
        d_own_uc_       = static_cast<uint8_t*>(p);
        d_own_uc_bytes_ = want;
        st_local.n_hip_malloc += 1;
        return true;
#else
        (void)st_local;
        err = "VisEngine: MTYPE_UC HipFile staging requires Linux";
        return false;
#endif
    }

    bool ensure_out_pin(std::string& err) {
        if (h_out_pin_) return true;
        void* p = nullptr;
        if (hipHostMalloc(&p, kVisOutPinChunkBytes,
                          hipHostMallocPortable | hipHostMallocMapped) != hipSuccess || !p) {
            err = "VisEngine: hipHostMalloc(h_out_pin_) failed";
            return false;
        }
        h_out_pin_       = static_cast<uint8_t*>(p);
        h_out_pin_bytes_ = kVisOutPinChunkBytes;
        return true;
    }

    bool acquire_host_pin(const PfBorrowInfo& borrow, bool is_vram,
                          uint8_t* out_pin[2], size_t& out_cap, std::string& err) {
        const size_t min_need = is_vram
            ? (16ULL << 20)
            : std::max<size_t>(kVisMinPinSlotBytes,
                               std::max(max_dram_stage_bytes_, max_slot_raw_bytes_));
        if (borrow.dma_pin[0] && borrow.dma_pin[1] && borrow.dma_pin_bytes >= min_need) {
            out_pin[0] = static_cast<uint8_t*>(borrow.dma_pin[0]);
            out_pin[1] = static_cast<uint8_t*>(borrow.dma_pin[1]);
            out_cap    = borrow.dma_pin_bytes;
            return true;
        }
        if (h_own_pin_[0] && h_own_pin_[1] && h_own_pin_bytes_ >= min_need) {
            out_pin[0] = h_own_pin_[0];
            out_pin[1] = h_own_pin_[1];
            out_cap    = h_own_pin_bytes_;
            return true;
        }
        // Lazily allocate 2 pinned host bounce slots once (0 B VRAM, 0 per-turn allocs).
        for (int s = 0; s < 2; ++s) {
            if (h_own_pin_[s]) { (void)hipHostFree(h_own_pin_[s]); h_own_pin_[s] = nullptr; }
        }
        const size_t alloc_sz = vis_align_up(min_need, kVisAlign4K);
        for (int s = 0; s < 2; ++s) {
            void* p = nullptr;
            if (hipHostMalloc(&p, alloc_sz, hipHostMallocPortable) != hipSuccess || !p) {
                if (s == 1 && h_own_pin_[0]) { (void)hipHostFree(h_own_pin_[0]); h_own_pin_[0] = nullptr; }
                err = "VisEngine: hipHostMalloc(h_own_pin_) failed";
                return false;
            }
            h_own_pin_[s] = static_cast<uint8_t*>(p);
        }
        h_own_pin_bytes_ = alloc_sz;
        out_pin[0] = h_own_pin_[0];
        out_pin[1] = h_own_pin_[1];
        out_cap    = h_own_pin_bytes_;
        return true;
    }

    // Upload all 27 blocks + PatchMerger + constants once into dedicated cached VRAM (vram mode).
    bool upload_vram_lease(std::string& err) {
        if (vram_resident_) return true;
        if (!model_.mmap_base) {
            if (!model_.ensure_mapped(err)) return false;
        }
        if (hipSetDevice(primary_dev_) != hipSuccess) {
            err = "VisEngine::upload_vram_lease: hipSetDevice failed";
            return false;
        }

        const int depth   = model_.meta.depth;
        const int hidden  = model_.meta.hidden;
        const int ff      = model_.meta.ffn_hidden;
        const int out_dim = model_.meta.out_dim;
        const int npos    = model_.meta.num_pos;

        // Compute exact 256B-aligned contiguous slab size (all linear weights stored pre-unpacked F16).
        size_t total = 0;
        auto add_sz = [&](size_t b) {
            const size_t off = total;
            total += vis_align_up(b, kVisAlign256);
            return off;
        };
        const size_t off_wstill  = add_sz(static_cast<size_t>(hidden) * 768u * sizeof(__half));
        const size_t off_pb      = add_sz(static_cast<size_t>(hidden) * sizeof(float));
        const size_t off_posemb  = add_sz(static_cast<size_t>(npos) * static_cast<size_t>(hidden) * sizeof(float));
        const size_t off_postw   = add_sz(static_cast<size_t>(hidden) * sizeof(float));
        const size_t off_postb   = add_sz(static_cast<size_t>(hidden) * sizeof(float));
        const size_t off_mm0_w   = add_sz(static_cast<size_t>(4 * hidden) * static_cast<size_t>(4 * hidden) * sizeof(__half));
        const size_t off_mm0_b   = add_sz(static_cast<size_t>(4 * hidden) * sizeof(float));
        const size_t off_mm2_w   = add_sz(static_cast<size_t>(out_dim) * static_cast<size_t>(4 * hidden) * sizeof(__half));
        const size_t off_mm2_b   = add_sz(static_cast<size_t>(out_dim) * sizeof(float));

        struct LayerOffs {
            size_t ln1_w, ln1_b, qkv_w, qkv_b, out_w, out_b;
            size_t ln2_w, ln2_b, up_w, up_b, down_w, down_b;
        };
        std::vector<LayerOffs> loffs(static_cast<size_t>(depth));
        for (int l = 0; l < depth; ++l) {
            auto& o = loffs[static_cast<size_t>(l)];
            o.ln1_w  = add_sz(static_cast<size_t>(hidden) * sizeof(float));
            o.ln1_b  = add_sz(static_cast<size_t>(hidden) * sizeof(float));
            o.qkv_w  = add_sz(static_cast<size_t>(3 * hidden) * static_cast<size_t>(hidden) * sizeof(__half));
            o.qkv_b  = add_sz(static_cast<size_t>(3 * hidden) * sizeof(float));
            o.out_w  = add_sz(static_cast<size_t>(hidden) * static_cast<size_t>(hidden) * sizeof(__half));
            o.out_b  = add_sz(static_cast<size_t>(hidden) * sizeof(float));
            o.ln2_w  = add_sz(static_cast<size_t>(hidden) * sizeof(float));
            o.ln2_b  = add_sz(static_cast<size_t>(hidden) * sizeof(float));
            o.up_w   = add_sz(static_cast<size_t>(ff) * static_cast<size_t>(hidden) * sizeof(__half));
            o.up_b   = add_sz(static_cast<size_t>(ff) * sizeof(float));
            o.down_w = add_sz(static_cast<size_t>(hidden) * static_cast<size_t>(ff) * sizeof(__half));
            o.down_b = add_sz(static_cast<size_t>(hidden) * sizeof(float));
        }

        void* d_buf = nullptr;
        if (hipMalloc(&d_buf, total) != hipSuccess || !d_buf) {
            err = "VisEngine::upload_vram_lease: hipMalloc failed (" +
                  std::to_string(total >> 20) + " MiB)";
            return false;
        }
        uint8_t* base = static_cast<uint8_t*>(d_buf);

        // Temporary staging buffer on host (F16/F32 conversion done cleanly once at lease start).
        // v0.5.5 P4: Optional RAII transient 2 x 16 MiB pinned upload ring (GX_V055_VIS_PIN_RING=1;
        // destroyed unconditionally before upload_vram_lease returns -> 0 B retained RAM/VRAM,
        // <= 4 live streams/card before decode / OwnDispatch capture per GUARDRAILS §3.16).
        std::unique_ptr<PinnedUploadRingCore> pin_ring;
        if (vis_pin_ring_env_enabled()) {
            auto cand = std::make_unique<PinnedUploadRingCore>(
                make_hip_upload_ring_ops(primary_dev_), nullptr, PinnedUploadRingCore::kSlotBytes);
            if (cand->active()) pin_ring = std::move(cand);
        }
        auto h2d_upload = [&](size_t off, const void* src, size_t nbytes) -> bool {
            if (pin_ring && pin_ring->active()) {
                return pin_ring->upload_bytes(base + off, src, nbytes);
            }
            return hipMemcpy(base + off, src, nbytes, hipMemcpyHostToDevice) == hipSuccess;
        };
        std::vector<float> tmp_f32;
        std::vector<__half> tmp_f16;
        auto upload_f32_vec = [&](size_t off, const float* src, size_t n) -> bool {
            return h2d_upload(off, src, n * sizeof(float));
        };
        auto upload_f32_as_f16 = [&](size_t off, const float* src, size_t n) -> bool {
            tmp_f16.resize(n);
            for (size_t i = 0; i < n; ++i) tmp_f16[i] = __float2half_rn(src[i]);
            return h2d_upload(off, tmp_f16.data(), n * sizeof(__half));
        };
        auto upload_tensor_f32 = [&](size_t off, const MmprojTensorInfo& ti) -> bool {
            const uint8_t* raw = model_.tensor_ptr(ti);
            if (!raw) return false;
            const size_t n = static_cast<size_t>(tensor_nelems(ti));
            if (ti.type == kGgmlTypeF32) {
                return h2d_upload(off, raw, n * sizeof(float));
            }
            tmp_f32.resize(n);
            if (!MmprojModel::dequant_tensor_f32(ti, raw, tmp_f32.data())) return false;
            return h2d_upload(off, tmp_f32.data(), n * sizeof(float));
        };
        auto upload_tensor_f16 = [&](size_t off, const MmprojTensorInfo& ti) -> bool {
            const uint8_t* raw = model_.tensor_ptr(ti);
            if (!raw) return false;
            const size_t n = static_cast<size_t>(tensor_nelems(ti));
            if (ti.type == kGgmlTypeF16) {
                return h2d_upload(off, raw, n * sizeof(__half));
            }
            tmp_f32.resize(n);
            if (!MmprojModel::dequant_tensor_f32(ti, raw, tmp_f32.data())) return false;
            return upload_f32_as_f16(off, tmp_f32.data(), n);
        };

        bool ok =
            upload_f32_as_f16(off_wstill, model_.patch_w_still.data(), model_.patch_w_still.size()) &&
            upload_f32_vec(off_pb, model_.patch_b.data(), model_.patch_b.size()) &&
            upload_f32_vec(off_posemb, model_.pos_embd.data(), model_.pos_embd.size()) &&
            upload_f32_vec(off_postw, model_.post_ln_w.data(), model_.post_ln_w.size()) &&
            upload_f32_vec(off_postb, model_.post_ln_b.data(), model_.post_ln_b.size()) &&
            upload_tensor_f16(off_mm0_w, model_.merger.mm0_w) &&
            upload_tensor_f32(off_mm0_b, model_.merger.mm0_b) &&
            upload_tensor_f16(off_mm2_w, model_.merger.mm2_w) &&
            upload_tensor_f32(off_mm2_b, model_.merger.mm2_b);

        vram_layers_.resize(static_cast<size_t>(depth));
        for (int l = 0; ok && l < depth; ++l) {
            const MmprojLayer& L = model_.layers[static_cast<size_t>(l)];
            const auto& o = loffs[static_cast<size_t>(l)];
            ok = upload_tensor_f32(o.ln1_w, L.ln1_w) && upload_tensor_f32(o.ln1_b, L.ln1_b) &&
                 upload_tensor_f16(o.qkv_w, L.qkv_w) && upload_tensor_f32(o.qkv_b, L.qkv_b) &&
                 upload_tensor_f16(o.out_w, L.out_w) && upload_tensor_f32(o.out_b, L.out_b) &&
                 upload_tensor_f32(o.ln2_w, L.ln2_w) && upload_tensor_f32(o.ln2_b, L.ln2_b) &&
                 upload_tensor_f16(o.up_w,  L.up_w)  && upload_tensor_f32(o.up_b,  L.up_b)  &&
                 upload_tensor_f16(o.down_w, L.down_w) && upload_tensor_f32(o.down_b, L.down_b);
            auto& p = vram_layers_[static_cast<size_t>(l)];
            p.ln1_w  = reinterpret_cast<const float*>(base + o.ln1_w);
            p.ln1_b  = reinterpret_cast<const float*>(base + o.ln1_b);
            p.qkv_w  = reinterpret_cast<const __half*>(base + o.qkv_w);
            p.qkv_b  = reinterpret_cast<const float*>(base + o.qkv_b);
            p.out_w  = reinterpret_cast<const __half*>(base + o.out_w);
            p.out_b  = reinterpret_cast<const float*>(base + o.out_b);
            p.ln2_w  = reinterpret_cast<const float*>(base + o.ln2_w);
            p.ln2_b  = reinterpret_cast<const float*>(base + o.ln2_b);
            p.up_w   = reinterpret_cast<const __half*>(base + o.up_w);
            p.up_b   = reinterpret_cast<const float*>(base + o.up_b);
            p.down_w = reinterpret_cast<const __half*>(base + o.down_w);
            p.down_b = reinterpret_cast<const float*>(base + o.down_b);
        }

        if (ok && pin_ring && pin_ring->active()) {
            ok = pin_ring->finish();
        }
        pin_ring.reset();
        if (!ok) {
            (void)hipFree(d_buf);
            vram_layers_.clear();
            err = "VisEngine::upload_vram_lease: weight upload failed";
            return false;
        }

        vram_merger_.w_still   = reinterpret_cast<const __half*>(base + off_wstill);
        vram_merger_.patch_b   = reinterpret_cast<const float*>(base + off_pb);
        vram_merger_.pos_embd  = reinterpret_cast<const float*>(base + off_posemb);
        vram_merger_.post_ln_w = reinterpret_cast<const float*>(base + off_postw);
        vram_merger_.post_ln_b = reinterpret_cast<const float*>(base + off_postb);
        vram_merger_.mm0_w     = reinterpret_cast<const __half*>(base + off_mm0_w);
        vram_merger_.mm0_b     = reinterpret_cast<const float*>(base + off_mm0_b);
        vram_merger_.mm2_w     = reinterpret_cast<const __half*>(base + off_mm2_w);
        vram_merger_.mm2_b     = reinterpret_cast<const float*>(base + off_mm2_b);

        d_vram_weights_     = base;
        vram_weights_bytes_ = total;
        vram_resident_      = true;
        return true;
    }

    // Stage a single block (0..depth-1) or merger linear (depth=mm.0, depth+1=mm.2) into d_slot_raw[slot]
    // on copy_st, recording ev_h2d_done_[slot] on completion.
    bool prefetch_stage_async(int stage, int slot,
                              const VisArenaPlan& arena,
                              hipStream_t copy_st,
                              uint8_t* h_pin[2], size_t h_pin_cap,
                              uint8_t* uc_vram, size_t uc_cap, bool uc_is_shared,
                              void (*on_uc_used)(void*), void* on_uc_ctx,
                              bool ev_h2d_rec[2], bool ev_comp_rec[2], bool& ev_uc_rec,
                              VisEncodeStats& st_local, std::string& err) {
        uint8_t* d_dst = static_cast<uint8_t*>(arena.slot_raw[slot].ptr);

        if (active_mode_ == ResidencyMode::kDram) {
            if (ev_h2d_rec[slot]) {
                if (hipEventSynchronize(ev_h2d_done_[slot]) != hipSuccess) {
                    err = "VisEngine: hipEventSynchronize(h2d) failed";
                    return false;
                }
            }
            const StageMeta& sm = stage_meta_[static_cast<size_t>(stage)];
            if (sm.dram_total_bytes > h_pin_cap || sm.dram_total_bytes > arena.slot_raw[slot].bytes) {
                err = "VisEngine: DRAM stage exceeds pinned/VRAM slot capacity";
                return false;
            }
            const MmprojTensorInfo* ts[kMaxStageTensors] = {};
            int nt = 0;
            get_stage_tensors(stage, ts, nt);
            uint8_t* hp = h_pin[slot];
            std::vector<float> tmp_f32;
            for (int k = 0; k < nt; ++k) {
                const MmprojTensorInfo& ti = *ts[k];
                const uint8_t* raw = model_.tensor_ptr(ti);
                if (!raw) { err = "VisEngine: null tensor_ptr for " + ti.name; return false; }
                uint8_t* dst_k = hp + sm.dram_off[k];
                const bool is_w = is_stage_weight_idx(stage, model_.meta.depth, k);
                if (is_w && is_gpu_native_weight_type(ti.type)) {
                    std::memcpy(dst_k, raw, static_cast<size_t>(ti.nbytes));
                } else if (is_w) {
                    const size_t n = static_cast<size_t>(tensor_nelems(ti));
                    tmp_f32.resize(n);
                    if (!MmprojModel::dequant_tensor_f32(ti, raw, tmp_f32.data())) {
                        err = "VisEngine: host dequant fallback failed for " + ti.name;
                        return false;
                    }
                    __half* dst16 = reinterpret_cast<__half*>(dst_k);
                    for (size_t i = 0; i < n; ++i) dst16[i] = __float2half_rn(tmp_f32[i]);
                } else {
                    const size_t n = static_cast<size_t>(tensor_nelems(ti));
                    if (ti.type == kGgmlTypeF32) {
                        std::memcpy(dst_k, raw, n * sizeof(float));
                    } else if (!MmprojModel::dequant_tensor_f32(ti, raw, reinterpret_cast<float*>(dst_k))) {
                        err = "VisEngine: host norm/bias dequant failed for " + ti.name;
                        return false;
                    }
                }
            }
            if (ev_comp_rec[slot]) {
                (void)hipStreamWaitEvent(copy_st, ev_comp_done_[slot], 0);
            }
            if (hipMemcpyAsync(d_dst, hp, sm.dram_total_bytes, hipMemcpyHostToDevice, copy_st) != hipSuccess ||
                hipEventRecord(ev_h2d_done_[slot], copy_st) != hipSuccess) {
                err = "VisEngine: DRAM async H2D failed";
                return false;
            }
            ev_h2d_rec[slot] = true;
            return true;
        }

        // NVMe O_DIRECT mode (Path 1: HipFile P2P into MTYPE_UC -> D2D cached VRAM; Path 2: io_uring)
        const StageIoPlan& plan = stage_plans_[static_cast<size_t>(stage)];
        if (plan.total_buf_bytes > arena.slot_raw[slot].bytes) {
            err = "VisEngine: NVMe stage slab exceeds borrowed slot";
            return false;
        }

#if !defined(__HIP_DEVICE_COMPILE__) && defined(__linux__)
        if (hf_active_ && uc_vram && uc_cap >= kVisAlign4K) {
            if (ev_comp_rec[slot]) {
                (void)hipStreamWaitEvent(copy_st, ev_comp_done_[slot], 0);
            }
            auto& drv = gx::nvme::shared_hipfile_driver();
            auto& arb = gx::nvme::shared_nvme_arbiter();

            // Slice runs into <= uc_cap P2P batches -> MTYPE_UC -> D2D into cached borrowed VRAM.
            size_t ridx = 0;
            while (ridx < plan.runs.size()) {
                if (plan.runs[ridx].is_eof_tail) {
                    // Copy tiny <= 4095 B EOF tail page via pinned host buffer (0 page cache, 0 posix_rd).
                    const auto& tr = plan.runs[ridx];
                    if (ev_h2d_rec[slot]) (void)hipEventSynchronize(ev_h2d_done_[slot]);
                    std::memcpy(h_pin[slot], eof_tail_page_, tr.tail_valid_bytes);
                    if (hipMemcpyAsync(d_dst + tr.buf_off, h_pin[slot], tr.tail_valid_bytes,
                                       hipMemcpyHostToDevice, copy_st) != hipSuccess) {
                        err = "VisEngine: EOF tail H2D failed";
                        return false;
                    }
                    ++ridx;
                    continue;
                }

                // Pack consecutive non-EOF runs (splitting any run > uc_cap) into one UC batch.
                gx::nvme::CoalescedRun cr[32];
                int64_t dev_offs[32];
                uint64_t dst_offs[32];
                uint64_t sub_lens[32];
                size_t n_sub = 0;
                uint64_t uc_cur = 0;

                // Ensure prior D2D read out of MTYPE_UC finished before HipFile overwrites uc_vram.
                if (ev_uc_rec) {
                    if (hipEventSynchronize(ev_uc_d2d_done_) != hipSuccess) {
                        err = "VisEngine: hipEventSynchronize(uc_d2d) failed";
                        return false;
                    }
                    ev_uc_rec = false;
                }

                uint64_t run_sub_off = 0;
                while (ridx < plan.runs.size() && !plan.runs[ridx].is_eof_tail && n_sub < 32u) {
                    const auto& r = plan.runs[ridx];
                    const uint64_t rem = r.aligned_len - run_sub_off;
                    const uint64_t space = uc_cap - uc_cur;
                    if (space < kVisAlign4K) break;
                    const uint64_t take = std::min<uint64_t>(rem, space & ~(kVisAlign4K - 1ull));
                    cr[n_sub]             = gx::nvme::CoalescedRun{};
                    cr[n_sub].start_page  = static_cast<uint32_t>((r.file_off + run_sub_off) / kVisAlign4K);
                    cr[n_sub].num_pages   = static_cast<uint32_t>(take / kVisAlign4K);
                    cr[n_sub].valid_pages = cr[n_sub].num_pages;
                    dev_offs[n_sub]       = static_cast<int64_t>(uc_cur);
                    dst_offs[n_sub]       = r.buf_off + run_sub_off;
                    sub_lens[n_sub]       = take;
                    uc_cur += take;
                    ++n_sub;
                    run_sub_off += take;
                    if (run_sub_off >= r.aligned_len) {
                        run_sub_off = 0;
                        ++ridx;
                    } else {
                        break;  // UC full; execute this slice and continue same run!
                    }
                }

                // If a single run was split, track remainder via an inner loop.
                // (Common case: uc_cap >= 32 MiB, so run_sub_off == 0 and every run finishes in 1 shot!)
                if (uc_is_shared && on_uc_used) {
                    on_uc_used(on_uc_ctx);  // MUST fire BEFORE writing shared MTYPE_UC!
                }
                arb.begin_moe(static_cast<uint32_t>(n_sub));
                int io_err = 0;
                const bool p2p_ok = drv.batch_read_runs(
                    hf_bh_, 32u, hf_fh_, 0ull, cr, n_sub, kVisAlign4K, uc_vram, dev_offs, io_err);
                arb.end_moe(static_cast<uint32_t>(n_sub), uc_cur);
                if (!p2p_ok) {
                    err = "VisEngine: HipFile P2P batch_read_runs failed (err=" +
                          std::to_string(io_err) + ")";
                    return false;
                }
                st_local.n_nvme_bytes += uc_cur;

                // GUARDRAILS §1.17: D2D from MTYPE_UC -> cached borrowed PfRun VRAM before WMMA!
                for (size_t k = 0; k < n_sub; ++k) {
                    if (hipMemcpyAsync(d_dst + dst_offs[k], uc_vram + dev_offs[k],
                                       static_cast<size_t>(sub_lens[k]),
                                       hipMemcpyDeviceToDevice, copy_st) != hipSuccess) {
                        err = "VisEngine: MTYPE_UC -> cached VRAM D2D failed";
                        return false;
                    }
                }
                if (hipEventRecord(ev_uc_d2d_done_, copy_st) != hipSuccess) {
                    err = "VisEngine: hipEventRecord(uc_d2d) failed";
                    return false;
                }
                ev_uc_rec = true;

                // Handle remaining tail of a split run if uc_cap < r.aligned_len.
                while (run_sub_off > 0 && ridx < plan.runs.size()) {
                    const auto& r = plan.runs[ridx];
                    if (hipEventSynchronize(ev_uc_d2d_done_) != hipSuccess) {
                        err = "VisEngine: hipEventSynchronize(uc_d2d split) failed";
                        return false;
                    }
                    ev_uc_rec = false;
                    const uint64_t rem = r.aligned_len - run_sub_off;
                    const uint64_t take = std::min<uint64_t>(rem, uc_cap & ~(kVisAlign4K - 1ull));
                    gx::nvme::CoalescedRun sr{};
                    sr.start_page  = static_cast<uint32_t>((r.file_off + run_sub_off) / kVisAlign4K);
                    sr.num_pages   = static_cast<uint32_t>(take / kVisAlign4K);
                    sr.valid_pages = sr.num_pages;
                    const int64_t doff = 0;
                    if (uc_is_shared && on_uc_used) on_uc_used(on_uc_ctx);
                    arb.begin_moe(1u);
                    const bool sok = drv.batch_read_runs(
                        hf_bh_, 32u, hf_fh_, 0ull, &sr, 1u, kVisAlign4K, uc_vram, &doff, io_err);
                    arb.end_moe(1u, take);
                    if (!sok) {
                        err = "VisEngine: HipFile split read failed";
                        return false;
                    }
                    st_local.n_nvme_bytes += take;
                    if (hipMemcpyAsync(d_dst + r.buf_off + run_sub_off, uc_vram,
                                       static_cast<size_t>(take), hipMemcpyDeviceToDevice, copy_st) != hipSuccess ||
                        hipEventRecord(ev_uc_d2d_done_, copy_st) != hipSuccess) {
                        err = "VisEngine: split MTYPE_UC -> cached VRAM D2D failed";
                        return false;
                    }
                    ev_uc_rec = true;
                    run_sub_off += take;
                    if (run_sub_off >= r.aligned_len) {
                        run_sub_off = 0;
                        ++ridx;
                    }
                }
            }
            if (hipEventRecord(ev_h2d_done_[slot], copy_st) != hipSuccess) {
                err = "VisEngine: hipEventRecord(h2d_done) failed";
                return false;
            }
            ev_h2d_rec[slot] = true;
            return true;
        }

        // Path 2: IoUringBounceTransport (O_DIRECT -> anon bounce -> pinned h_pin -> async H2D)
        if (ev_h2d_rec[slot]) {
            if (hipEventSynchronize(ev_h2d_done_[slot]) != hipSuccess) {
                err = "VisEngine: hipEventSynchronize(uring h2d) failed";
                return false;
            }
        }
        if (plan.total_buf_bytes > h_pin_cap) {
            err = "VisEngine: NVMe io_uring stage exceeds pinned host slot";
            return false;
        }
        uint8_t* hp = h_pin[slot];
        auto& arb = gx::nvme::shared_nvme_arbiter();
        for (const auto& r : plan.runs) {
            if (r.is_eof_tail) {
                std::memcpy(hp + r.buf_off, eof_tail_page_, r.tail_valid_bytes);
                continue;
            }
            if (!uring_) {
                err = "VisEngine: io_uring transport unavailable";
                return false;
            }
            const size_t max_slot = uring_->caps().slot_bytes;
            uint64_t off = 0;
            while (off < r.aligned_len) {
                const uint32_t take = static_cast<uint32_t>(
                    std::min<uint64_t>(r.aligned_len - off, max_slot));
                gx::nvme::NvmeReadReq req{};
                req.req_id        = static_cast<uint64_t>(stage);
                req.file_off      = r.file_off + off;
                req.aligned_bytes = take;
                req.payload_bytes = take;
                int io_err = 0;
                arb.begin_moe(1u);
                const int sub = uring_->submit_batch(&req, 1, io_err);
                if (sub != 1) {
                    arb.end_moe(1u, 0);
                    err = "VisEngine: io_uring submit_batch failed (err=" + std::to_string(io_err) + ")";
                    return false;
                }
                gx::nvme::NvmeReadCompletion comp{};
                const int got = uring_->poll_completions(&comp, 1, 1, io_err);
                arb.end_moe(1u, (got == 1 && comp.err_no == 0) ? take : 0);
                if (got != 1 || comp.err_no != 0 || !comp.host_ptr) {
                    if (got == 1) uring_->release_slot(comp.slot_idx);
                    err = "VisEngine: io_uring completion failed (err=" +
                          std::to_string(comp.err_no ? comp.err_no : io_err) + ")";
                    return false;
                }
                std::memcpy(hp + r.buf_off + off, comp.host_ptr, take);
                uring_->release_slot(comp.slot_idx);
                st_local.n_nvme_bytes += take;
                off += take;
            }
        }
        if (ev_comp_rec[slot]) {
            (void)hipStreamWaitEvent(copy_st, ev_comp_done_[slot], 0);
        }
        if (hipMemcpyAsync(d_dst, hp, static_cast<size_t>(plan.total_buf_bytes),
                           hipMemcpyHostToDevice, copy_st) != hipSuccess ||
            hipEventRecord(ev_h2d_done_[slot], copy_st) != hipSuccess) {
            err = "VisEngine: io_uring async H2D failed";
            return false;
        }
        ev_h2d_rec[slot] = true;
        return true;
#else
        (void)d_dst; (void)uc_vram; (void)uc_cap; (void)uc_is_shared;
        (void)on_uc_used; (void)on_uc_ctx; (void)ev_uc_rec; (void)st_local;
        err = "VisEngine: NVMe transport requires Linux";
        return false;
#endif
    }

    // Resolve and (if needed) GPU-unpack one stage's tensors in d_slot_raw[slot] -> d_slot_f16[slot].
    bool resolve_stage_weights(int stage, int slot, const VisArenaPlan& arena, hipStream_t compute_st,
                               const void* out_ptrs[kMaxStageTensors], std::string& err) {
        const MmprojTensorInfo* ts[kMaxStageTensors] = {};
        int nt = 0;
        get_stage_tensors(stage, ts, nt);

        uint8_t* raw_base = static_cast<uint8_t*>(arena.slot_raw[slot].ptr);
        uint8_t* f16_base = static_cast<uint8_t*>(arena.slot_f16[slot].ptr);
        const StageMeta& sm   = stage_meta_[static_cast<size_t>(stage)];
        const StageIoPlan& sp = stage_plans_[static_cast<size_t>(stage)];
        const bool is_nvme    = (active_mode_ == ResidencyMode::kNvme);

        for (int k = 0; k < nt; ++k) {
            const MmprojTensorInfo& ti = *ts[k];
            const uint64_t boff = is_nvme ? sp.tensor_buf_off[k] : sm.dram_off[k];
            uint8_t* rptr = raw_base + boff;
            const bool is_w = is_stage_weight_idx(stage, model_.meta.depth, k);
            if (!is_w) {
                out_ptrs[k] = rptr;
                continue;
            }
            const uint32_t eff_type = is_nvme ? ti.type : sm.dram_type[k];
            const int64_t nel = tensor_nelems(ti);
            const bool align16_ok = ((reinterpret_cast<uintptr_t>(rptr) & 15u) == 0u);
            if (eff_type == kGgmlTypeF16 && align16_ok) {
                out_ptrs[k] = rptr;
            } else if (eff_type == kGgmlTypeBF16 && align16_ok) {
                __half* dst16 = reinterpret_cast<__half*>(rptr);
                if (!launch_vit_unpack_to_f16(kGgmlTypeBF16, rptr, dst16, nel, compute_st)) {
                    err = "VisEngine: k_vit_unpack_bf16_to_f16 failed";
                    return false;
                }
                out_ptrs[k] = dst16;
            } else {
                const int wi = weight_slot_idx(stage, model_.meta.depth, k);
                __half* dst16 = reinterpret_cast<__half*>(f16_base + sm.f16_off[wi]);
                if (!launch_vit_unpack_to_f16(eff_type, rptr, dst16, nel, compute_st)) {
                    err = "VisEngine: GPU weight unpack failed for " + ti.name;
                    return false;
                }
                out_ptrs[k] = dst16;
            }
        }
        return true;
    }

    bool run_microbatch(const PackedImageBatch& batch, int32_t img_beg, int32_t img_end,
                        bool is_vram, const VisArenaPlan& arena,
                        hipStream_t compute_st, hipStream_t copy_st,
                        uint8_t* h_pin[2], size_t h_pin_cap,
                        uint8_t* uc_vram, size_t uc_cap, bool uc_is_shared,
                        void (*on_uc_used)(void*), void* on_uc_ctx,
                        std::vector<float>& out_emb_f32,
                        VisEncodeStats& st_local, std::string& err) {
        const int32_t n_imgs   = img_end - img_beg;
        const int32_t raw_beg  = batch.cu_seqlens[static_cast<size_t>(img_beg)];
        const int32_t raw_end  = batch.cu_seqlens[static_cast<size_t>(img_end)];
        const int32_t n_raw    = raw_end - raw_beg;
        const int32_t n_llm    = n_raw >> 2;
        const int32_t llm_beg  = raw_beg >> 2;
        const int32_t hidden   = model_.meta.hidden;
        const int32_t ff       = model_.meta.ffn_hidden;
        const int32_t out_dim  = model_.meta.out_dim;
        const int32_t depth    = model_.meta.depth;

        // Carve d_meta pointers
        uint8_t* mbase = static_cast<uint8_t*>(arena.meta.ptr);
        size_t mcur = 0;
        auto mcarve = [&](size_t bytes) -> uint8_t* {
            uint8_t* p = mbase + mcur;
            mcur += vis_align_up(bytes, kVisAlign256);
            return p;
        };

        const __half* d_wstill   = nullptr;
        const float*  d_patch_b  = nullptr;
        const float*  d_pos_embd = nullptr;
        const float*  d_post_w   = nullptr;
        const float*  d_post_b   = nullptr;

        uint8_t* dm_wstill   = nullptr;
        uint8_t* dm_patch_b  = nullptr;
        uint8_t* dm_pos_embd = nullptr;
        uint8_t* dm_post_w   = nullptr;
        uint8_t* dm_post_b   = nullptr;
        if (is_vram) {
            d_wstill   = vram_merger_.w_still;
            d_patch_b  = vram_merger_.patch_b;
            d_pos_embd = vram_merger_.pos_embd;
            d_post_w   = vram_merger_.post_ln_w;
            d_post_b   = vram_merger_.post_ln_b;
        } else {
            dm_wstill   = mcarve(static_cast<size_t>(hidden) * 768u * sizeof(__half));
            dm_patch_b  = mcarve(static_cast<size_t>(hidden) * sizeof(float));
            dm_pos_embd = mcarve(static_cast<size_t>(model_.meta.num_pos) *
                                 static_cast<size_t>(hidden) * sizeof(float));
            dm_post_w   = mcarve(static_cast<size_t>(hidden) * sizeof(float));
            dm_post_b   = mcarve(static_cast<size_t>(hidden) * sizeof(float));
            d_wstill    = reinterpret_cast<const __half*>(dm_wstill);
            d_patch_b   = reinterpret_cast<const float*>(dm_patch_b);
            d_pos_embd  = reinterpret_cast<const float*>(dm_pos_embd);
            d_post_w    = reinterpret_cast<const float*>(dm_post_w);
            d_post_b    = reinterpret_cast<const float*>(dm_post_b);
        }

        int32_t* d_cu     = reinterpret_cast<int32_t*>(mcarve(static_cast<size_t>(n_imgs + 1) * sizeof(int32_t)));
        int32_t* d_gh     = reinterpret_cast<int32_t*>(mcarve(static_cast<size_t>(n_raw) * sizeof(int32_t)));
        int32_t* d_gw     = reinterpret_cast<int32_t*>(mcarve(static_cast<size_t>(n_raw) * sizeof(int32_t)));
        int32_t* d_img_id = reinterpret_cast<int32_t*>(mcarve(static_cast<size_t>(n_raw) * sizeof(int32_t)));
        int32_t* d_ihg    = reinterpret_cast<int32_t*>(mcarve(static_cast<size_t>(n_imgs) * sizeof(int32_t)));
        int32_t* d_iwg    = reinterpret_cast<int32_t*>(mcarve(static_cast<size_t>(n_imgs) * sizeof(int32_t)));

        float*  d_x_f32 = static_cast<float*>(arena.x_f32.ptr);
        __half* d_x_f16 = static_cast<__half*>(arena.x_f16.ptr);
        void*   d_work  = arena.work.ptr;
        __half* d_patches_f16 = static_cast<__half*>(d_work);
        float*  d_qkv_f32     = static_cast<float*>(d_work);
        __half* d_mlp_f16     = static_cast<__half*>(d_work);
        __half* d_mm0_f16     = static_cast<__half*>(d_work);

        bool ev_h2d_rec[2]  = {false, false};
        bool ev_comp_rec[2] = {false, false};
        bool ev_uc_rec      = false;

        // Pack metadata + constants through pinned h_pin[0] and patches_f16 through h_pin[1]
        // (0 pageable H2D, 0 redundant hipStreamSynchronize for batches <= h_pin_cap!).
        {
            uint8_t* hp = h_pin[0];
            if (mcur > h_pin_cap) {
                err = "VisEngine: metadata staging exceeds h_pin[0]";
                return false;
            }
            if (!is_vram) {
                __half* hw = reinterpret_cast<__half*>(hp + (dm_wstill - mbase));
                for (size_t i = 0; i < model_.patch_w_still.size(); ++i) {
                    hw[i] = __float2half_rn(model_.patch_w_still[i]);
                }
                std::memcpy(hp + (dm_patch_b - mbase), model_.patch_b.data(),
                            model_.patch_b.size() * sizeof(float));
                std::memcpy(hp + (dm_pos_embd - mbase), model_.pos_embd.data(),
                            model_.pos_embd.size() * sizeof(float));
                std::memcpy(hp + (dm_post_w - mbase), model_.post_ln_w.data(),
                            model_.post_ln_w.size() * sizeof(float));
                std::memcpy(hp + (dm_post_b - mbase), model_.post_ln_b.data(),
                            model_.post_ln_b.size() * sizeof(float));
            }
            int32_t* h_cu = reinterpret_cast<int32_t*>(hp + (reinterpret_cast<uint8_t*>(d_cu) - mbase));
            for (int32_t m = 0; m <= n_imgs; ++m) {
                h_cu[m] = batch.cu_seqlens[static_cast<size_t>(img_beg + m)] - raw_beg;
            }
            std::memcpy(hp + (reinterpret_cast<uint8_t*>(d_gh) - mbase),
                        batch.grid_h.data() + raw_beg, static_cast<size_t>(n_raw) * sizeof(int32_t));
            std::memcpy(hp + (reinterpret_cast<uint8_t*>(d_gw) - mbase),
                        batch.grid_w.data() + raw_beg, static_cast<size_t>(n_raw) * sizeof(int32_t));
            int32_t* h_id = reinterpret_cast<int32_t*>(hp + (reinterpret_cast<uint8_t*>(d_img_id) - mbase));
            for (int32_t m = 0; m < n_imgs; ++m) {
                for (int32_t s = h_cu[m]; s < h_cu[m + 1]; ++s) h_id[s] = m;
            }
            std::memcpy(hp + (reinterpret_cast<uint8_t*>(d_ihg) - mbase),
                        batch.img_h_grid.data() + img_beg, static_cast<size_t>(n_imgs) * sizeof(int32_t));
            std::memcpy(hp + (reinterpret_cast<uint8_t*>(d_iwg) - mbase),
                        batch.img_w_grid.data() + img_beg, static_cast<size_t>(n_imgs) * sizeof(int32_t));

            if (hipMemcpyAsync(mbase, hp, mcur, hipMemcpyHostToDevice, compute_st) != hipSuccess) {
                err = "VisEngine: metadata H2D failed";
                return false;
            }
            if (!is_vram) {
                if (hipEventRecord(ev_h2d_done_[0], compute_st) != hipSuccess) {
                    err = "VisEngine: hipEventRecord(meta h2d) failed";
                    return false;
                }
                ev_h2d_rec[0] = true;
            }
        }

        // Convert & upload patches_chw -> d_patches_f16 through pinned h_pin[1] (pipelined after
        // metadata H2D in h_pin[0]; sync compute_st only when > 1 chunk reuses h_pin[1]).
        {
            const size_t total_elems = static_cast<size_t>(n_raw) * 768u;
            const float* src_p = batch.patches_chw.data() + static_cast<size_t>(raw_beg) * 768u;
            const size_t chunk_elems = h_pin_cap / sizeof(__half);
            size_t off = 0;
            while (off < total_elems) {
                if (off > 0u) {
                    if (hipStreamSynchronize(compute_st) != hipSuccess) {
                        err = "VisEngine: patches H2D chunk sync failed";
                        return false;
                    }
                }
                const size_t cnt = std::min(chunk_elems, total_elems - off);
                __half* hp16 = reinterpret_cast<__half*>(h_pin[1]);
                for (size_t i = 0; i < cnt; ++i) hp16[i] = __float2half_rn(src_p[off + i]);
                if (hipMemcpyAsync(d_patches_f16 + off, hp16, cnt * sizeof(__half),
                                   hipMemcpyHostToDevice, compute_st) != hipSuccess) {
                    err = "VisEngine: patches H2D failed";
                    return false;
                }
                off += cnt;
            }
            if (!is_vram) {
                if (hipEventRecord(ev_h2d_done_[1], compute_st) != hipSuccess) {
                    err = "VisEngine: hipEventRecord(patches h2d) failed";
                    return false;
                }
                ev_h2d_rec[1] = true;
            }
        }

        // Step 0: Patch projection (W_still @ patches + patch_b) + 48x48 bilinear pos_embed
        if (!launch_vit_wmma_gemm<0, false>(d_wstill, d_patches_f16, d_patch_b, nullptr,
                                            d_x_f32, nullptr, hidden, n_raw, 768, compute_st) ||
            !launch_vit_add_pos_embed(d_x_f32, d_pos_embd, d_gh, d_gw, d_img_id, d_ihg, d_iwg,
                                      n_raw, hidden, model_.meta.pos_grid, compute_st)) {
            err = "VisEngine: patch projection / pos_embed launch failed";
            return false;
        }

        // Pre-fetch stage 0 overlapped with patch projection
        if (!is_vram) {
            if (!prefetch_stage_async(0, 0, arena, copy_st, h_pin, h_pin_cap,
                                      uc_vram, uc_cap, uc_is_shared, on_uc_used, on_uc_ctx,
                                      ev_h2d_rec, ev_comp_rec, ev_uc_rec, st_local, err)) {
                return false;
            }
        }

        // 27 ViT Transformer Blocks
        for (int L = 0; L < depth; ++L) {
            const int cur = L & 1;
            const int nxt = cur ^ 1;

            const float*  ln1_w = nullptr; const float*  ln1_b = nullptr;
            const __half* qkv_w = nullptr; const float*  qkv_b = nullptr;
            const __half* out_w = nullptr; const float*  out_b = nullptr;
            const float*  ln2_w = nullptr; const float*  ln2_b = nullptr;
            const __half* up_w  = nullptr; const float*  up_b  = nullptr;
            const __half* down_w = nullptr; const float* down_b = nullptr;

            if (is_vram) {
                const auto& vp = vram_layers_[static_cast<size_t>(L)];
                ln1_w = vp.ln1_w; ln1_b = vp.ln1_b;
                qkv_w = vp.qkv_w; qkv_b = vp.qkv_b;
                out_w = vp.out_w; out_b = vp.out_b;
                ln2_w = vp.ln2_w; ln2_b = vp.ln2_b;
                up_w  = vp.up_w;  up_b  = vp.up_b;
                down_w = vp.down_w; down_b = vp.down_b;
            } else {
                (void)hipStreamWaitEvent(compute_st, ev_h2d_done_[cur], 0);

                // Overlap prefetch of stage L+1 (block L+1, or mm.0 when L == depth-1) into nxt slot!
                if (!prefetch_stage_async(L + 1, nxt, arena, copy_st, h_pin, h_pin_cap,
                                          uc_vram, uc_cap, uc_is_shared, on_uc_used, on_uc_ctx,
                                          ev_h2d_rec, ev_comp_rec, ev_uc_rec, st_local, err)) {
                    return false;
                }

                const void* ptrs[kMaxStageTensors] = {};
                if (!resolve_stage_weights(L, cur, arena, compute_st, ptrs, err)) return false;
                ln1_w  = static_cast<const float*>(ptrs[0]);
                ln1_b  = static_cast<const float*>(ptrs[1]);
                qkv_w  = static_cast<const __half*>(ptrs[2]);
                qkv_b  = static_cast<const float*>(ptrs[3]);
                out_w  = static_cast<const __half*>(ptrs[4]);
                out_b  = static_cast<const float*>(ptrs[5]);
                ln2_w  = static_cast<const float*>(ptrs[6]);
                ln2_b  = static_cast<const float*>(ptrs[7]);
                up_w   = static_cast<const __half*>(ptrs[8]);
                up_b   = static_cast<const float*>(ptrs[9]);
                down_w = static_cast<const __half*>(ptrs[10]);
                down_b = static_cast<const float*>(ptrs[11]);
            }

            if (!launch_vit_layernorm(d_x_f32, ln1_w, ln1_b, d_x_f16, nullptr,
                                      n_raw, hidden, model_.meta.ln_eps, compute_st) ||
                !launch_vit_wmma_gemm<0, false>(qkv_w, d_x_f16, qkv_b, nullptr,
                                                d_qkv_f32, nullptr, 3 * hidden, n_raw, hidden, compute_st) ||
                !launch_vit_rope_2d_qkv(d_qkv_f32, d_gh, d_gw, n_raw,
                                        model_.meta.heads, model_.meta.head_dim,
                                        model_.meta.rope_theta, compute_st) ||
                !launch_vit_flash_attn_v055(d_qkv_f32, d_cu, d_img_id, d_x_f16, nullptr,
                                            n_raw, model_.meta.heads, model_.meta.head_dim, compute_st) ||
                !launch_vit_wmma_gemm<1, false>(out_w, d_x_f16, out_b, d_x_f32,
                                                d_x_f32, nullptr, hidden, n_raw, hidden, compute_st) ||
                !launch_vit_layernorm(d_x_f32, ln2_w, ln2_b, d_x_f16, nullptr,
                                      n_raw, hidden, model_.meta.ln_eps, compute_st) ||
                !launch_vit_wmma_gemm<2, true>(up_w, d_x_f16, up_b, nullptr,
                                               nullptr, d_mlp_f16, ff, n_raw, hidden, compute_st) ||
                !launch_vit_wmma_gemm<1, false>(down_w, d_mlp_f16, down_b, d_x_f32,
                                                d_x_f32, nullptr, hidden, n_raw, ff, compute_st)) {
                err = "VisEngine: ViT block " + std::to_string(L) + " kernel launch failed";
                return false;
            }

            if (!is_vram) {
                (void)hipEventRecord(ev_comp_done_[cur], compute_st);
                ev_comp_rec[cur] = true;
            }
        }

        // PatchMerger: v.post_ln -> zero-copy [n_llm, 4608] -> mm.0 (exact erff/erfcf GELU) -> mm.2
        if (!launch_vit_layernorm(d_x_f32, d_post_w, d_post_b, d_x_f16, nullptr,
                                  n_raw, hidden, model_.meta.ln_eps, compute_st)) {
            err = "VisEngine: post_ln launch failed";
            return false;
        }

        const __half* mm0_w = nullptr; const float* mm0_b = nullptr;
        const __half* mm2_w = nullptr; const float* mm2_b = nullptr;
        const int s_mm0 = depth;
        const int s_mm2 = depth + 1;
        const int sl_mm0 = s_mm0 & 1;
        const int sl_mm2 = s_mm2 & 1;

        if (is_vram) {
            mm0_w = vram_merger_.mm0_w; mm0_b = vram_merger_.mm0_b;
            mm2_w = vram_merger_.mm2_w; mm2_b = vram_merger_.mm2_b;
        } else {
            (void)hipStreamWaitEvent(compute_st, ev_h2d_done_[sl_mm0], 0);
            if (!prefetch_stage_async(s_mm2, sl_mm2, arena, copy_st, h_pin, h_pin_cap,
                                      uc_vram, uc_cap, uc_is_shared, on_uc_used, on_uc_ctx,
                                      ev_h2d_rec, ev_comp_rec, ev_uc_rec, st_local, err)) {
                return false;
            }
            const void* p0[kMaxStageTensors] = {};
            if (!resolve_stage_weights(s_mm0, sl_mm0, arena, compute_st, p0, err)) return false;
            mm0_w = static_cast<const __half*>(p0[0]);
            mm0_b = static_cast<const float*>(p0[1]);
        }

        const int merge_dim = 4 * hidden;  // 4608
        if (!launch_vit_wmma_gemm<3, true>(mm0_w, d_x_f16, mm0_b, nullptr,
                                           nullptr, d_mm0_f16, merge_dim, n_llm, merge_dim, compute_st)) {
            err = "VisEngine: PatchMerger mm.0 launch failed";
            return false;
        }

        if (!is_vram) {
            (void)hipEventRecord(ev_comp_done_[sl_mm0], compute_st);
            ev_comp_rec[sl_mm0] = true;
            (void)hipStreamWaitEvent(compute_st, ev_h2d_done_[sl_mm2], 0);
            const void* p2[kMaxStageTensors] = {};
            if (!resolve_stage_weights(s_mm2, sl_mm2, arena, compute_st, p2, err)) return false;
            mm2_w = static_cast<const __half*>(p2[0]);
            mm2_b = static_cast<const float*>(p2[1]);
        }

        // Write [n_llm, out_dim] FP32 into d_x_f32 (x_f32 is dead after post_ln!)
        if (!launch_vit_wmma_gemm<0, false>(mm2_w, d_mm0_f16, mm2_b, nullptr,
                                            d_x_f32, nullptr, out_dim, n_llm, merge_dim, compute_st)) {
            err = "VisEngine: PatchMerger mm.2 launch failed";
            return false;
        }

        // GUARDRAILS §1.9: Zero pageable D2H — stage strictly through pinned h_out_pin_!
        const size_t out_bytes = static_cast<size_t>(n_llm) * static_cast<size_t>(out_dim) * sizeof(float);
        uint8_t* dst_host = reinterpret_cast<uint8_t*>(
            out_emb_f32.data() + static_cast<size_t>(llm_beg) * static_cast<size_t>(out_dim));
        const uint8_t* src_dev = reinterpret_cast<const uint8_t*>(d_x_f32);
        size_t off = 0;
        while (off < out_bytes) {
            const size_t chunk = std::min(h_out_pin_bytes_, out_bytes - off);
            if (hipMemcpyAsync(h_out_pin_, src_dev + off, chunk,
                               hipMemcpyDeviceToHost, compute_st) != hipSuccess ||
                hipStreamSynchronize(compute_st) != hipSuccess) {
                err = "VisEngine: pinned D2H output copy failed";
                return false;
            }
            std::memcpy(dst_host + off, h_out_pin_, chunk);
            off += chunk;
        }
        return true;
    }

    VisRuntimeConfig      cfg_{};
    MmprojModel           model_{};
    int                   primary_dev_     = 0;
    std::vector<int>      tp_devs_;
    bool                  loaded_          = false;
    ResidencyMode         active_mode_     = ResidencyMode::kAuto;
    bool                  lazy_vram_lease_ = false;

    // Stage layouts
    std::vector<StageIoPlan> stage_plans_;
    std::vector<StageMeta>   stage_meta_;
    std::vector<uint8_t>     stage_gpu_native_;
    size_t                   max_slot_raw_bytes_    = 0;
    size_t                   max_slot_f16_bytes_    = 0;
    size_t                   max_dram_stage_bytes_  = 0;
    bool                     needs_separate_unpack_ = false;

    // Permanent VRAM lease state (vram mode / lazy sticky auto-vram)
    uint8_t*                   d_vram_weights_     = nullptr;
    size_t                     vram_weights_bytes_ = 0;
    bool                       vram_resident_      = false;
    std::vector<VramLayerPtrs> vram_layers_;
    VramMergerPtrs             vram_merger_{};

    // Double-buffered sync events (0 new HIP streams)
    bool        events_ready_    = false;
    hipEvent_t  ev_h2d_done_[2]  = {nullptr, nullptr};
    hipEvent_t  ev_comp_done_[2] = {nullptr, nullptr};
    hipEvent_t  ev_uc_d2d_done_  = nullptr;

    // Pinned host staging (allocated lazily once; 0 B VRAM)
    uint8_t* h_own_pin_[2]    = {nullptr, nullptr};
    size_t   h_own_pin_bytes_ = 0;
    uint8_t* h_out_pin_       = nullptr;
    size_t   h_out_pin_bytes_ = 0;

    // NVMe O_DIRECT / HipFile P2P / IoUringBounce state
    bool                                         hf_active_      = false;
#if !defined(__HIP_DEVICE_COMPILE__) && defined(__linux__)
    int                                          odirect_fd_     = -1;
    uint8_t*                                     eof_tail_page_  = nullptr;
    uint32_t                                     eof_tail_valid_ = 0;
    bool                                         hf_acquired_    = false;
    gx::nvme::hipfile_abi::Handle                hf_fh_          = nullptr;
    gx::nvme::hipfile_abi::BatchHandle           hf_bh_          = nullptr;
    std::unique_ptr<gx::nvme::IoUringBounceTransport> uring_;
#endif
    uint8_t*                                     d_own_uc_       = nullptr;
    size_t                                       d_own_uc_bytes_ = 0;
};

#endif  // defined(__HIPCC__) || defined(__HIP_PLATFORM_AMD__)

}  // namespace vis
}  // namespace gx
