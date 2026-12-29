// src/prefill/prefill_t4_stream_v03.hpp — NV-W4 Tideway [N2] Phase-Aware Scan-Resistant
// Streaming Prefill for Tier-3/Tier-4 NVMe MoE Checkpoints (arXiv:2611.14848).
//
// Strictly 0-ULP lossless (DIFF == 0), gated behind GX_V03_NVW4=1 (default 0):
//   (a) Anchor Tier-3 DDR5 Experts: serve Tier-3 DDR5-resident experts (nvme_slot < 0) via
//       zero-copy mmap std::memcpy (ML.*_ptr) so their OS page-cache pages stay hot and
//       anchored across all 2048-token prefill chunks and enter decode warm.
//   (b) Bypass OS Page Cache on Tier-4 Experts: serve Tier-4 experts (nvme_slot >= 0) directly
//       from the contiguous 4 KiB-aligned O_DIRECT .gxnvme store — via HipFile AIS P2P into
//       the already-registered MTYPE_UC (hipDeviceMallocUncached, GUARDRAILS §1.17) slab
//       bridge->card[r].d_vram_uc followed by GL2-coherent D2D hipMemcpyAsync into R.dma_buf[r],
//       OR via IoUringBounceTransport O_DIRECT into R.dma_pin[r][sl] followed by H2D
//       hipMemcpyAsync on R.dma_st[r] (1 contiguous O_DIRECT read/expert, 0 B page-cache
//       pollution, 0 B extra GPU-pinned RAM, 0 new streams, 0 new GPU kernels).
//   (c) Active-Expert Prefill Filtering: after k_pfc_bucket_count computes Mo.ecnt[0..kLocExp-1],
//       skip unrouted Tier-4 experts (ecnt[li] == 0) completely (0 B NVMe I/O, 0 B PCIe copy,
//       0-ULP identical since every prefill MoE kernel exits immediately on cnt == 0).
//
// Self-contained leaf header: pure-CPU core compiles standalone (-march=x86-64-v3, zero HIP
// headers) for tests/host_unit_nvw4_pf_stream.cpp; HIP runtime glue activates only on host
// pass under #if defined(__HIPCC__) && !defined(__HIP_DEVICE_COMPILE__) && defined(__linux__).
#pragma once

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#if !defined(__HIP_DEVICE_COMPILE__) && defined(__linux__)
#include <unistd.h>
#include "serve/nvme_transport.hpp"
#endif

namespace gx {
namespace nvw4_pf {

#if !defined(__HIP_DEVICE_COMPILE__) && defined(__linux__)

enum class Nvw4Mode : uint8_t {
    kAuto  = 0,  // HipFile P2P (MTYPE_UC -> D2D) when p2p_active, else IoUring O_DIRECT -> dma_pin
    kP2p   = 1,  // Prefer HipFile P2P (MTYPE_UC -> D2D), fallback to IoUring O_DIRECT if unavailable
    kUring = 2,  // Force IoUring O_DIRECT -> dma_pin -> H2D
};

enum class Nvw4Gate : uint8_t {
    kAuto     = 0,  // Default (unset or "auto"): enable iff t4_frac >= min_t4_frac (default 0.30)
    kForceOff = 1,  // "0" / "off": always disabled
    kForceOn  = 2,  // "1" / "on": always enabled whenever total_t4_exps > 0
};

static constexpr double kNvw4DefaultMinT4Frac = 0.30;

static inline Nvw4Gate decode_nvw4_gate(const char* env) noexcept {
    if (!env || !*env || std::strcmp(env, "auto") == 0) return Nvw4Gate::kAuto;
    if (std::strcmp(env, "0") == 0 || std::strcmp(env, "off") == 0) return Nvw4Gate::kForceOff;
    if (std::strcmp(env, "1") == 0 || std::strcmp(env, "on") == 0) return Nvw4Gate::kForceOn;
    char* end = nullptr;
    const long v = std::strtol(env, &end, 10);
    if (end && end != env && *end == '\0') {
        return (v != 0l) ? Nvw4Gate::kForceOn : Nvw4Gate::kForceOff;
    }
    return Nvw4Gate::kAuto;
}

static inline double decode_nvw4_min_t4_frac(const char* env) noexcept {
    if (!env || !*env) return kNvw4DefaultMinT4Frac;
    char* end = nullptr;
    const double v = std::strtod(env, &end);
    if (!end || end == env || *end != '\0' || !std::isfinite(v)) {
        return kNvw4DefaultMinT4Frac;
    }
    if (v < 0.0) return 0.0;
    if (v > 1.0) return 1.0;
    return v;
}

static inline bool nvw4_should_activate(Nvw4Gate gate, uint64_t total_t4_exps,
                                        uint64_t total_host_exps,
                                        double min_t4_frac) noexcept {
    if (gate == Nvw4Gate::kForceOff || total_t4_exps == 0u || total_host_exps == 0u) {
        return false;
    }
    if (gate == Nvw4Gate::kForceOn) {
        return true;
    }
    const double frac = static_cast<double>(total_t4_exps) /
                        static_cast<double>(total_host_exps);
    return frac >= min_t4_frac;
}

static inline Nvw4Gate nvw4_gate() noexcept {
    static const Nvw4Gate g = decode_nvw4_gate(std::getenv("GX_V03_NVW4"));
    return g;
}

static inline double nvw4_min_t4_frac() noexcept {
    static const double f = decode_nvw4_min_t4_frac(std::getenv("GX_V03_NVW4_MIN_T4_FRAC"));
    return f;
}

static inline bool nvw4_gate_may_activate() noexcept {
    return nvw4_gate() != Nvw4Gate::kForceOff;
}

static inline Nvw4Mode nvw4_mode() noexcept {
    static const Nvw4Mode v = []() {
        const char* e = std::getenv("GX_V03_NVW4_MODE");
        if (!e || !*e) return Nvw4Mode::kAuto;
        if (std::strcmp(e, "uring") == 0 || std::strcmp(e, "odirect") == 0) return Nvw4Mode::kUring;
        if (std::strcmp(e, "p2p") == 0 || std::strcmp(e, "hipfile") == 0) return Nvw4Mode::kP2p;
        return Nvw4Mode::kAuto;
    }();
    return v;
}

static inline bool nvw4_filter_enabled() noexcept {
    static const bool v = []() {
        const char* e = std::getenv("GX_V03_NVW4_FILTER");
        if (!e || !*e) return true;  // default ON when GX_V03_NVW4=1
        return std::atoi(e) != 0;
    }();
    return v;
}

// --------------------------------------------------------------------------------------------
// Pure-CPU Core: Partitioning, Active-Expert Filtering, Run Coalescing, Anchor & O_DIRECT I/O
// --------------------------------------------------------------------------------------------

struct T4SlotItem {
    int16_t  hs            = -1;
    int16_t  li            = -1;
    int32_t  nvme_slot     = -1;
    uint64_t file_off      = 0u;
    uint32_t aligned_bytes = 0u;
};

struct ContiguousHsRun {
    int hs_start      = 0;
    int compact_start = 0;
    int count         = 0;
};

struct P2pBatchExpert {
    int16_t  hs         = -1;
    int32_t  nvme_slot  = -1;
    uint64_t uc_off     = 0u;
    uint32_t gate_off   = 0u;
    uint32_t up_off     = 0u;
    uint32_t down_off   = 0u;
    uint32_t gate_bytes = 0u;
    uint32_t up_bytes   = 0u;
    uint32_t down_bytes = 0u;
};

struct P2pBatchPlan {
    std::vector<gx::nvme::CoalescedRun> runs;
    std::vector<int64_t>                dev_offs;
    std::vector<P2pBatchExpert>         experts;
    uint64_t                            total_bytes = 0u;
};

struct LayerTierMap {
    int                     nhl = 0;
    std::vector<int32_t>    hs_to_nvme;  // [nhl]: < 0 => Tier-3 DDR5; >= 0 => Tier-4 desc slot
    std::vector<int16_t>    hs_to_li;    // [nhl]: rank-local expert id [0..kLocExp-1]
    std::vector<int16_t>    t3_hs;       // ascending host slots of Tier-3 DDR5 experts
    std::vector<T4SlotItem> t4_items;    // Tier-4 experts in this layer

    void clear() {
        nhl = 0;
        hs_to_nvme.clear();
        hs_to_li.clear();
        t3_hs.clear();
        t4_items.clear();
    }
};

struct MmapSliceView {
    const uint8_t* g_ptr = nullptr;
    const uint8_t* u_ptr = nullptr;
    const uint8_t* d_ptr = nullptr;
    int            g_fd  = -1;
    int            u_fd  = -1;
    int            d_fd  = -1;
    int64_t        g_off = 0;
    int64_t        u_off = 0;
    int64_t        d_off = 0;
};

struct HybridSliceStats {
    uint64_t t3_exps         = 0u;
    uint64_t t4_active_exps  = 0u;
    uint64_t t4_skipped_exps = 0u;
    uint64_t t3_bytes        = 0u;
    uint64_t t4_disk_bytes   = 0u;
    uint64_t mmap_copies     = 0u;
    uint64_t pread_fallbacks = 0u;
    uint64_t odirect_reads   = 0u;
};

static inline void pread_all_fallback(int fd, void* dst, size_t nb, int64_t off) {
    size_t got = 0u;
    while (got < nb) {
        const ssize_t n = ::pread(fd, static_cast<uint8_t*>(dst) + got, nb - got,
                                  static_cast<off_t>(off + static_cast<int64_t>(got)));
        if (n < 0) {
            if (errno == EINTR) continue;
            break;
        }
        if (n == 0) break;
        got += static_cast<size_t>(n);
    }
}

// Build per-(rank, layer) Tier-3 vs Tier-4 host-slot classification from device-mirrored
// ex_loc[0..n_loc_exp-1] (`lv < 0 => hs = ~lv`) and the read-only NvmeExpertStore index.
static inline void build_layer_tier_map(const int* ex_loc, int n_loc_exp, int nhl, int layer,
                                        int64_t gb, int64_t ub, int64_t db,
                                        const gx::nvme::NvmeExpertStore& store,
                                        LayerTierMap& out) {
    out.clear();
    if (nhl <= 0 || n_loc_exp <= 0) return;
    out.nhl = nhl;
    out.hs_to_nvme.assign(static_cast<size_t>(nhl), -1);
    out.hs_to_li.assign(static_cast<size_t>(nhl), static_cast<int16_t>(-1));
    out.t3_hs.reserve(static_cast<size_t>(nhl));
    out.t4_items.reserve(static_cast<size_t>(nhl));

    if (ex_loc && store.is_open()) {
        for (int li = 0; li < n_loc_exp; ++li) {
            const int lv = ex_loc[li];
            if (lv >= 0) continue;
            const int hs = ~lv;
            if (hs < 0 || hs >= nhl) continue;
            out.hs_to_li[static_cast<size_t>(hs)] = static_cast<int16_t>(li);
            const int32_t nsl = store.find_slot(static_cast<uint32_t>(layer),
                                                static_cast<uint32_t>(li));
            if (nsl >= 0) {
                const gx::nvme::NvmeExpertDesc* d = store.desc_at(nsl);
                if (d &&
                    static_cast<int64_t>(d->gate_bytes) == gb &&
                    static_cast<int64_t>(d->up_bytes) == ub &&
                    static_cast<int64_t>(d->down_bytes) == db &&
                    (d->file_off % gx::nvme::kAlignBytes) == 0u &&
                    (d->aligned_bytes % gx::nvme::kAlignBytes) == 0u &&
                    d->down_off + d->down_bytes <= d->aligned_bytes) {
                    out.hs_to_nvme[static_cast<size_t>(hs)] = nsl;
                }
            }
        }
    }

    for (int hs = 0; hs < nhl; ++hs) {
        const int32_t nsl = out.hs_to_nvme[static_cast<size_t>(hs)];
        if (nsl < 0) {
            out.t3_hs.push_back(static_cast<int16_t>(hs));
        } else {
            const gx::nvme::NvmeExpertDesc* d = store.desc_at(nsl);
            T4SlotItem item{};
            item.hs            = static_cast<int16_t>(hs);
            item.li            = out.hs_to_li[static_cast<size_t>(hs)];
            item.nvme_slot     = nsl;
            item.file_off      = d->file_off;
            item.aligned_bytes = d->aligned_bytes;
            out.t4_items.push_back(item);
        }
    }
}

// Active-expert prefill filter (Mechanism c): retain strictly Tier-4 experts with ecnt[li] > 0.
// When ecnt == nullptr, retains all Tier-4 experts (unfiltered mode).
static inline void filter_active_t4(const LayerTierMap& map, const int* ecnt, int n_loc_exp,
                                    std::vector<T4SlotItem>& out_active, int& out_skipped) {
    out_active.clear();
    out_skipped = 0;
    out_active.reserve(map.t4_items.size());
    for (const T4SlotItem& item : map.t4_items) {
        if (ecnt != nullptr) {
            const int li = static_cast<int>(item.li);
            if (li >= 0 && li < n_loc_exp && ecnt[li] <= 0) {
                ++out_skipped;
                continue;
            }
        }
        out_active.push_back(item);
    }
}

// Coalesce ascending host-slot indices into contiguous [hs_start, hs_start + count) runs
// so H2D hipMemcpyAsync never transfers garbage bytes over skipped Tier-4 slots.
static inline void coalesce_hs_runs(const int16_t* hs_sorted, int count,
                                    std::vector<ContiguousHsRun>& out_runs) {
    out_runs.clear();
    if (!hs_sorted || count <= 0) return;
    int i = 0;
    while (i < count) {
        int j = i + 1;
        while (j < count && static_cast<int>(hs_sorted[j]) == static_cast<int>(hs_sorted[j - 1]) + 1) {
            ++j;
        }
        ContiguousHsRun run{};
        run.hs_start      = static_cast<int>(hs_sorted[i]);
        run.compact_start = i;
        run.count         = j - i;
        out_runs.push_back(run);
        i = j;
    }
}

// Plan 4 KiB-aligned HipFile P2P batches targeting an MTYPE_UC VRAM staging slab of size
// `vram_uc_bytes` (GUARDRAILS §1.17). Sorts by ascending disk file_off and coalesces adjacent
// experts up to `max_coalesce_bytes` while strictly respecting `vram_uc_bytes` and `max_batch_runs`.
static inline bool plan_p2p_batches(const std::vector<T4SlotItem>& active_t4,
                                    const gx::nvme::NvmeExpertStore& store,
                                    size_t vram_uc_bytes, size_t max_batch_runs,
                                    size_t max_coalesce_bytes,
                                    std::vector<P2pBatchPlan>& out_batches) {
    out_batches.clear();
    if (active_t4.empty()) return true;
    if (vram_uc_bytes < gx::nvme::kAlignBytes || max_batch_runs == 0u) return false;

    std::vector<T4SlotItem> sorted = active_t4;
    std::sort(sorted.begin(), sorted.end(), [](const T4SlotItem& a, const T4SlotItem& b) {
        if (a.file_off != b.file_off) return a.file_off < b.file_off;
        return a.hs < b.hs;
    });

    const size_t coal_cap = std::max<size_t>(gx::nvme::kAlignBytes, max_coalesce_bytes);
    size_t idx = 0u;
    while (idx < sorted.size()) {
        P2pBatchPlan bp{};
        uint64_t uc_cursor = 0u;

        while (idx < sorted.size()) {
            const T4SlotItem& item = sorted[idx];
            const gx::nvme::NvmeExpertDesc* d = store.desc_at(item.nvme_slot);
            if (!d || d->aligned_bytes == 0u ||
                (d->file_off % gx::nvme::kAlignBytes) != 0u ||
                (d->aligned_bytes % gx::nvme::kAlignBytes) != 0u ||
                (d->file_off / gx::nvme::kAlignBytes) > 0xFFFFFFFFull) {
                return false;
            }
            if (static_cast<size_t>(d->aligned_bytes) > vram_uc_bytes) {
                return false;
            }
            if (uc_cursor + d->aligned_bytes > vram_uc_bytes) {
                break;  // start a new batch
            }

            const uint32_t start_pg = static_cast<uint32_t>(d->file_off / gx::nvme::kAlignBytes);
            const uint32_t num_pg   = static_cast<uint32_t>(d->aligned_bytes / gx::nvme::kAlignBytes);
            bool merged = false;
            if (!bp.runs.empty()) {
                gx::nvme::CoalescedRun& last = bp.runs.back();
                const uint64_t last_end_pg = static_cast<uint64_t>(last.start_page) + last.num_pages;
                const uint64_t new_bytes   = static_cast<uint64_t>(last.num_pages + num_pg) *
                                             gx::nvme::kAlignBytes;
                if (last_end_pg == static_cast<uint64_t>(start_pg) &&
                    new_bytes <= static_cast<uint64_t>(coal_cap)) {
                    last.num_pages   += num_pg;
                    last.valid_pages += num_pg;
                    merged = true;
                }
            }
            if (!merged) {
                if (bp.runs.size() >= max_batch_runs) break;
                gx::nvme::CoalescedRun r{};
                r.start_page  = start_pg;
                r.num_pages   = num_pg;
                r.valid_pages = num_pg;
                bp.runs.push_back(r);
                bp.dev_offs.push_back(static_cast<int64_t>(uc_cursor));
            }

            P2pBatchExpert pe{};
            pe.hs         = item.hs;
            pe.nvme_slot  = item.nvme_slot;
            pe.uc_off     = uc_cursor;
            pe.gate_off   = d->gate_off;
            pe.up_off     = d->up_off;
            pe.down_off   = d->down_off;
            pe.gate_bytes = d->gate_bytes;
            pe.up_bytes   = d->up_bytes;
            pe.down_bytes = d->down_bytes;
            bp.experts.push_back(pe);

            uc_cursor      += d->aligned_bytes;
            bp.total_bytes += d->aligned_bytes;
            ++idx;
        }
        if (bp.experts.empty()) return false;
        out_batches.push_back(std::move(bp));
    }
    return true;
}

// Unpack one 4 KiB-aligned .gxnvme record (64 B sub-aligned gate/up/down) into the tightly
// packed [gate | up | down] stride layout expected by prefill MoE kernels (R.dma_buf[r]).
static inline void unpack_gxnvme_record_to_dense(uint8_t* dst, const uint8_t* src,
                                                 const gx::nvme::NvmeExpertDesc& d,
                                                 size_t gb, size_t ub, size_t db) noexcept {
    if (d.gate_off == 0u &&
        static_cast<size_t>(d.up_off) == gb &&
        static_cast<size_t>(d.down_off) == gb + ub) {
        std::memcpy(dst, src, gb + ub + db);
    } else {
        std::memcpy(dst, src + d.gate_off, gb);
        std::memcpy(dst + gb, src + d.up_off, ub);
        std::memcpy(dst + gb + ub, src + d.down_off, db);
    }
}

// Mechanism (a): Anchor Tier-3 DDR5-resident experts via zero-copy mmap std::memcpy (ML.*_ptr)
// so their OS page-cache pages stay hot and pinned in DDR5 across all 2048-token prefill chunks.
// Never uses buffered pread() unless mmap pointers are unavailable.
static inline void pack_t3_mmap_experts(const MmapSliceView& ml, const uint16_t* sge,
                                        const int16_t* hs_list, int count,
                                        int64_t gb, int64_t ub, int64_t db,
                                        uint8_t* dst, bool compact_dst, int hs0_base,
                                        int max_threads,
                                        uint64_t* out_mmap_copies = nullptr,
                                        uint64_t* out_pread_fallbacks = nullptr) {
    if (!dst || !sge || !hs_list || count <= 0) return;
    const int64_t st = gb + ub + db;
    struct GeItem {
        uint16_t ge;
        int      dst_slot;
    };
    std::vector<GeItem> ord(static_cast<size_t>(count));
    for (int i = 0; i < count; ++i) {
        const int hs = static_cast<int>(hs_list[i]);
        ord[static_cast<size_t>(i)] = {sge[hs], compact_dst ? i : (hs - hs0_base)};
    }
    std::sort(ord.begin(), ord.end(), [](const GeItem& a, const GeItem& b) {
        return a.ge < b.ge;
    });

    const bool have_mmap_ptrs = (ml.g_ptr != nullptr && ml.u_ptr != nullptr && ml.d_ptr != nullptr);
    const bool can_pread = (!have_mmap_ptrs && ml.g_fd >= 0 && ml.u_fd >= 0 && ml.d_fd >= 0);
    if (!have_mmap_ptrs && !can_pread) return;

    const int total = 3 * count;
    std::atomic<int> next_task{0};
    auto worker = [&]() {
        while (true) {
            const int t = next_task.fetch_add(1, std::memory_order_relaxed);
            if (t >= total) break;
            const int m = t / count;
            const int i = t - m * count;
            const int64_t ge = static_cast<int64_t>(ord[static_cast<size_t>(i)].ge);
            uint8_t* base_out = dst + static_cast<size_t>(ord[static_cast<size_t>(i)].dst_slot) *
                                          static_cast<size_t>(st);
            if (m == 0) {
                if (have_mmap_ptrs)
                    std::memcpy(base_out, ml.g_ptr + static_cast<size_t>(ge) * static_cast<size_t>(gb),
                                static_cast<size_t>(gb));
                else
                    pread_all_fallback(ml.g_fd, base_out, static_cast<size_t>(gb), ml.g_off + ge * gb);
            } else if (m == 1) {
                if (have_mmap_ptrs)
                    std::memcpy(base_out + static_cast<size_t>(gb),
                                ml.u_ptr + static_cast<size_t>(ge) * static_cast<size_t>(ub),
                                static_cast<size_t>(ub));
                else
                    pread_all_fallback(ml.u_fd, base_out + static_cast<size_t>(gb),
                                       static_cast<size_t>(ub), ml.u_off + ge * ub);
            } else {
                if (have_mmap_ptrs)
                    std::memcpy(base_out + static_cast<size_t>(gb + ub),
                                ml.d_ptr + static_cast<size_t>(ge) * static_cast<size_t>(db),
                                static_cast<size_t>(db));
                else
                    pread_all_fallback(ml.d_fd, base_out + static_cast<size_t>(gb + ub),
                                       static_cast<size_t>(db), ml.d_off + ge * db);
            }
        }
    };

    const int req = std::clamp(max_threads, 1, 8);
    const int nth = (count >= 8 && req > 1) ? std::min(req, total) : 1;
    if (nth <= 1) {
        worker();
    } else {
        std::thread ths[7];
        for (int ti = 0; ti < nth - 1; ++ti) ths[ti] = std::thread(worker);
        worker();
        for (int ti = 0; ti < nth - 1; ++ti) ths[ti].join();
    }

    if (have_mmap_ptrs) {
        if (out_mmap_copies) *out_mmap_copies += static_cast<uint64_t>(count);
    } else {
        if (out_pread_fallbacks) *out_pread_fallbacks += static_cast<uint64_t>(count);
    }
}

// Mechanism (b) Branch A: Rolling-window O_DIRECT io_uring reader over .gxnvme (0 B GPU-pinned
// RAM, 0 B OS page-cache pollution, 1 contiguous O_DIRECT read per expert instead of 3 buffered
// pread()s). Used both when HipFile P2P is disabled/unavailable and as a standalone CPU oracle.
class OdirectStoreReader {
public:
    OdirectStoreReader() = default;
    ~OdirectStoreReader() { shutdown(); }
    OdirectStoreReader(const OdirectStoreReader&) = delete;
    OdirectStoreReader& operator=(const OdirectStoreReader&) = delete;

    bool ensure_bound(const gx::nvme::NvmeExpertStore& store, uint32_t num_slots = 16u) {
        if (!store.is_open()) return false;
        const int fd = store.fd();
        const size_t fsz = store.file_size();
        const size_t sbytes = std::max<size_t>(static_cast<size_t>(store.max_aligned_bytes()),
                                               gx::nvme::kAlignBytes);
        if (tr_ && bound_fd_ == fd && bound_fsize_ == fsz && bound_slot_bytes_ >= sbytes) {
            return true;
        }
        shutdown();
        gx::nvme::IoUringBounceConfig cfg{};
        cfg.sq_entries           = 256u;
        cfg.num_slots            = std::clamp<uint32_t>(num_slots, 2u, 32u);
        cfg.slot_bytes           = gx::nvme::align_up(sbytes, gx::nvme::kAlignBytes);
        cfg.chunk_bytes          = 512u * 1024u;
        cfg.enable_sqpoll        = false;
        cfg.register_buffers     = true;
        cfg.allow_pread_fallback = true;
        auto tr = std::make_unique<gx::nvme::IoUringBounceTransport>(cfg);
        std::string err;
        if (!tr->open_store(fd, fsz, err)) {
            return false;
        }
        tr_               = std::move(tr);
        bound_fd_         = fd;
        bound_fsize_      = fsz;
        bound_slot_bytes_ = cfg.slot_bytes;
        return true;
    }

    // Read `count` Tier-4 experts from `.gxnvme` in ascending file_off order using a rolling
    // io_uring window and unpack each into `dst_base + dst_slot_indices[i] * (gb + ub + db)`.
    bool read_experts_into(const gx::nvme::NvmeExpertStore& store,
                           const T4SlotItem* items, int count,
                           int64_t gb, int64_t ub, int64_t db,
                           uint8_t* dst_base, const int* dst_slot_indices, int rank,
                           uint64_t* out_disk_bytes = nullptr) {
        if (count <= 0) return true;
        if (!items || !dst_base || !dst_slot_indices || !ensure_bound(store)) return false;

        std::vector<int> order(static_cast<size_t>(count));
        for (int i = 0; i < count; ++i) order[static_cast<size_t>(i)] = i;
        std::sort(order.begin(), order.end(), [&](int a, int b) {
            if (items[a].file_off != items[b].file_off) return items[a].file_off < items[b].file_off;
            return items[a].hs < items[b].hs;
        });

        std::vector<gx::nvme::NvmeReadReq> reqs(static_cast<size_t>(count));
        for (int k = 0; k < count; ++k) {
            const int orig = order[static_cast<size_t>(k)];
            reqs[static_cast<size_t>(k)] = store.make_read_req(
                items[orig].nvme_slot, static_cast<uint64_t>(k + 1),
                static_cast<uint64_t>(orig), rank);
        }

        const size_t st = static_cast<size_t>(gb + ub + db);
        auto& arb = gx::nvme::shared_nvme_arbiter();
        arb.begin_moe(static_cast<uint32_t>(count));

        gx::nvme::NvmeReadCompletion comps[32];
        int next_sub = 0;
        int done = 0;
        bool ok = true;
        uint64_t total_bytes = 0u;
        int err = 0;

        while (done < count) {
            if (ok && next_sub < count) {
                const int s = tr_->submit_batch(reqs.data() + next_sub, count - next_sub, err);
                if (s < 0) {
                    ok = false;
                } else {
                    next_sub += s;
                }
            }
            if (done >= next_sub) {
                if (!ok) break;
                // Defensive: neither inflight nor able to submit more.
                ok = false;
                break;
            }
            const int n = tr_->poll_completions(comps, 32, 1, err);
            if (n < 0) {
                ok = false;
                break;
            }
            for (int c = 0; c < n; ++c) {
                const auto& cm = comps[c];
                const int orig = static_cast<int>(cm.user_tag);
                if (cm.err_no == 0 && cm.host_ptr && orig >= 0 && orig < count) {
                    const gx::nvme::NvmeExpertDesc* d = store.desc_at(items[orig].nvme_slot);
                    if (d) {
                        uint8_t* dst = dst_base + static_cast<size_t>(dst_slot_indices[orig]) * st;
                        unpack_gxnvme_record_to_dense(
                            dst, static_cast<const uint8_t*>(cm.host_ptr), *d,
                            static_cast<size_t>(gb), static_cast<size_t>(ub),
                            static_cast<size_t>(db));
                        total_bytes += cm.bytes_read;
                    } else {
                        ok = false;
                    }
                } else {
                    ok = false;
                }
                if (cm.slot_idx >= 0) tr_->release_slot(cm.slot_idx);
                ++done;
            }
        }

        // Drain any remaining inflight entries on error so bounce slots never leak.
        while (tr_->inflight_count() > 0) {
            int derr = 0;
            const int n = tr_->poll_completions(comps, 32, 1, derr);
            if (n <= 0) break;
            for (int c = 0; c < n; ++c) {
                if (comps[c].slot_idx >= 0) tr_->release_slot(comps[c].slot_idx);
            }
        }

        arb.end_moe(static_cast<uint32_t>(count), ok ? total_bytes : 0ull);
        if (ok && out_disk_bytes) *out_disk_bytes += total_bytes;
        return ok;
    }

    void shutdown() {
        if (tr_) {
            tr_->shutdown();
            tr_.reset();
        }
        bound_fd_ = -1;
        bound_fsize_ = 0u;
        bound_slot_bytes_ = 0u;
    }

private:
    std::unique_ptr<gx::nvme::IoUringBounceTransport> tr_;
    int    bound_fd_         = -1;
    size_t bound_fsize_      = 0u;
    size_t bound_slot_bytes_ = 0u;
};

// Pure-CPU end-to-end hybrid slice packer (used both by pf_pack_mmap_slice fallback/unfiltered
// mode and by tests/host_unit_nvw4_pf_stream.cpp):
//   - Tier-3 slots in [hs0, hs0 + count) -> zero-copy mmap std::memcpy (anchored in DDR5)
//   - Active Tier-4 slots in [hs0, hs0 + count) -> 1 contiguous O_DIRECT read from .gxnvme
//   - Unrouted Tier-4 slots (ecnt != nullptr && ecnt[li] <= 0) -> skipped completely!
static inline bool stream_hybrid_slice_cpu(const LayerTierMap& map,
                                           const MmapSliceView& ml, const uint16_t* sge,
                                           const gx::nvme::NvmeExpertStore& store,
                                           OdirectStoreReader& reader,
                                           int hs0, int count,
                                           int64_t gb, int64_t ub, int64_t db,
                                           uint8_t* dst, int rank, int max_threads,
                                           const int* ecnt = nullptr, int n_loc_exp = 0,
                                           HybridSliceStats* stats = nullptr) {
    if (!dst || count <= 0 || hs0 < 0 || hs0 >= map.nhl) return true;
    const int n = std::min(count, map.nhl - hs0);
    std::vector<int16_t> t3_slice;
    std::vector<T4SlotItem> t4_slice;
    std::vector<int> t4_dst_slots;
    t3_slice.reserve(static_cast<size_t>(n));
    t4_slice.reserve(static_cast<size_t>(n));
    t4_dst_slots.reserve(static_cast<size_t>(n));

    uint64_t skipped = 0u;
    for (int i = 0; i < n; ++i) {
        const int hs = hs0 + i;
        const int32_t nsl = map.hs_to_nvme[static_cast<size_t>(hs)];
        if (nsl < 0) {
            t3_slice.push_back(static_cast<int16_t>(hs));
        } else {
            const int li = static_cast<int>(map.hs_to_li[static_cast<size_t>(hs)]);
            if (ecnt != nullptr && li >= 0 && li < n_loc_exp && ecnt[li] <= 0) {
                ++skipped;
                continue;
            }
            const gx::nvme::NvmeExpertDesc* d = store.desc_at(nsl);
            if (!d) return false;
            T4SlotItem item{};
            item.hs            = static_cast<int16_t>(hs);
            item.li            = static_cast<int16_t>(li);
            item.nvme_slot     = nsl;
            item.file_off      = d->file_off;
            item.aligned_bytes = d->aligned_bytes;
            t4_slice.push_back(item);
            t4_dst_slots.push_back(i);
        }
    }

    uint64_t mc = 0u, pf = 0u, db_read = 0u;
    if (!t3_slice.empty()) {
        pack_t3_mmap_experts(ml, sge, t3_slice.data(), static_cast<int>(t3_slice.size()),
                             gb, ub, db, dst, /*compact_dst=*/false, hs0, max_threads, &mc, &pf);
    }
    if (!t4_slice.empty()) {
        if (!reader.read_experts_into(store, t4_slice.data(), static_cast<int>(t4_slice.size()),
                                      gb, ub, db, dst, t4_dst_slots.data(), rank, &db_read)) {
            return false;
        }
    }
    if (stats) {
        stats->t3_exps         += static_cast<uint64_t>(t3_slice.size());
        stats->t4_active_exps  += static_cast<uint64_t>(t4_slice.size());
        stats->t4_skipped_exps += skipped;
        stats->t3_bytes        += static_cast<uint64_t>(t3_slice.size()) *
                                  static_cast<uint64_t>(gb + ub + db);
        stats->t4_disk_bytes   += db_read;
        stats->mmap_copies     += mc;
        stats->pread_fallbacks += pf;
        stats->odirect_reads   += static_cast<uint64_t>(t4_slice.size());
    }
    return true;
}

#endif  // !defined(__HIP_DEVICE_COMPILE__) && defined(__linux__)

// ============================================================================================
// HIP RUNTIME INTEGRATION (Host pass only — zero GPU kernels, zero Args changes, <= 4 streams)
// ============================================================================================
#if defined(__HIPCC__) && !defined(__HIP_DEVICE_COMPILE__) && defined(__linux__)

struct PfT4HostResources {
    static constexpr int kMaxL = 64;
    int*               ex_loc_pin[2]  = {nullptr, nullptr};  // [kMaxL * kLocExp] pinned D2H
    int*               ecnt_pin[2]    = {nullptr, nullptr};  // [kLocExp] pinned D2H
    hipEvent_t         ecnt_ev[2]     = {nullptr, nullptr};
    hipEvent_t         uc_done_ev[2]  = {nullptr, nullptr};
    int                ev_dev[2]      = {-1, -1};
    bool               uc_busy[2]     = {false, false};
    OdirectStoreReader uring[2];
    std::mutex         uring_mu[2];
    LayerTierMap       cached_map[2][kMaxL];
    bool               cached_valid[2][kMaxL] = {{false}};

    static PfT4HostResources& instance() {
        static PfT4HostResources inst;
        return inst;
    }

    bool ensure_rank(int r, int dev) {
        if (r < 0 || r >= 2) return false;
        if (!ex_loc_pin[r]) {
            const size_t bytes = static_cast<size_t>(kMaxL) *
                                 static_cast<size_t>(gx::ActiveSpec::kLocExp) * sizeof(int);
            if (hipHostMalloc(reinterpret_cast<void**>(&ex_loc_pin[r]), bytes,
                              hipHostMallocPortable) != hipSuccess) {
                (void)hipGetLastError();
                ex_loc_pin[r] = nullptr;
                return false;
            }
        }
        if (!ecnt_pin[r]) {
            const size_t bytes = static_cast<size_t>(gx::ActiveSpec::kLocExp) * sizeof(int);
            if (hipHostMalloc(reinterpret_cast<void**>(&ecnt_pin[r]), bytes,
                              hipHostMallocPortable) != hipSuccess) {
                (void)hipGetLastError();
                ecnt_pin[r] = nullptr;
                return false;
            }
        }
        if (ev_dev[r] != dev || !ecnt_ev[r] || !uc_done_ev[r]) {
            (void)hipSetDevice(dev);
            if (ecnt_ev[r])    { (void)hipEventDestroy(ecnt_ev[r]);    ecnt_ev[r] = nullptr; }
            if (uc_done_ev[r]) { (void)hipEventDestroy(uc_done_ev[r]); uc_done_ev[r] = nullptr; }
            if (hipEventCreateWithFlags(&ecnt_ev[r], hipEventDisableTiming) != hipSuccess ||
                hipEventCreateWithFlags(&uc_done_ev[r], hipEventDisableTiming) != hipSuccess) {
                (void)hipGetLastError();
                if (ecnt_ev[r])    { (void)hipEventDestroy(ecnt_ev[r]);    ecnt_ev[r] = nullptr; }
                if (uc_done_ev[r]) { (void)hipEventDestroy(uc_done_ev[r]); uc_done_ev[r] = nullptr; }
                return false;
            }
            ev_dev[r] = dev;
            uc_busy[r] = false;
        }
        return true;
    }

    void sync_uc_idle(int r, int dev) {
        if (r < 0 || r >= 2 || !uc_busy[r] || !uc_done_ev[r]) return;
        (void)hipSetDevice(dev);
        (void)hipEventSynchronize(uc_done_ev[r]);
        uc_busy[r] = false;
    }
};

// Shared tri-state activation check across all active TP ranks.
// Runs strictly BEFORE any HIP call, pinned allocation, ex_loc D2H copy, or stream sync!
static inline bool nvw4_bridge_should_activate(const gx::nvmemoe::NvmeMoeBridge* bridge,
                                               const int nhost_l[2][64], int NL) noexcept {
    const Nvw4Gate gate = nvw4_gate();
    if (gate == Nvw4Gate::kForceOff || !bridge || NL <= 0 || NL > 64) return false;
    uint64_t total_t4_exps = 0u;
    uint64_t total_host_exps = 0u;
    for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
        const auto* cs = bridge->card_ro(r);
        if (cs && cs->store.is_open() && cs->n_experts > 0u) {
            total_t4_exps += static_cast<uint64_t>(cs->n_experts);
        }
        for (int L = 0; L < NL; ++L) {
            if (nhost_l[r][L] > 0) {
                total_host_exps += static_cast<uint64_t>(nhost_l[r][L]);
            }
        }
    }
    return nvw4_should_activate(gate, total_t4_exps, total_host_exps, nvw4_min_t4_frac());
}

// Direct hook for pf_pack_mmap_slice() (tp2_prefill.hip:2440-2500).
// Works both inside and outside PfT4StreamSession: anchors Tier-3 via mmap memcpy and streams
// Tier-4 via O_DIRECT io_uring from .gxnvme (0 B OS page-cache pollution).
template <typename EngineT, typename MmapLayerT>
static inline bool try_pack_hybrid_slice(const EngineT& E, int c, int L, void* dst,
                                         int hs0, int count, const int nhost_l[2][64], int NL,
                                         const MmapLayerT& ML, const uint16_t* sge,
                                         int max_threads) {
    if (!nvw4_gate_may_activate() || c < 0 || c >= 2 || L < 0 || L >= 64 ||
        NL <= 0 || NL > 64 || !dst || count <= 0 || !sge) {
        return false;
    }
    auto* bridge = gx::nvmemoe::NvmeMoeBridge::active_bridge();
    if (!nvw4_bridge_should_activate(bridge, nhost_l, NL)) return false;
    const auto* cs = bridge->card_ro(c);
    if (!cs || cs->n_experts == 0u || !cs->store.is_open()) return false;
    const int nhl = nhost_l[c][L];

    const auto& LH = E.c[c].lay_h[static_cast<size_t>(L)];
    const int64_t gb = LH.ex_gb, ub = LH.ex_ub, db = LH.ex_db;
    if (gb <= 0 || ub <= 0 || db <= 0 || nhl <= 0) return false;

    auto& res = PfT4HostResources::instance();
    LayerTierMap local_map;
    const LayerTierMap* map_ptr = nullptr;
    if (res.cached_valid[c][L] && res.cached_map[c][L].nhl == nhl) {
        map_ptr = &res.cached_map[c][L];
    } else {
        if (!LH.ex_loc || !res.ensure_rank(c, E.c[c].dev)) return false;
        int* lp = res.ex_loc_pin[c] + static_cast<size_t>(L) * gx::ActiveSpec::kLocExp;
        (void)hipSetDevice(E.c[c].dev);
        if (hipMemcpy(lp, LH.ex_loc,
                      static_cast<size_t>(gx::ActiveSpec::kLocExp) * sizeof(int),
                      hipMemcpyDeviceToHost) != hipSuccess) {
            (void)hipGetLastError();
            return false;
        }
        build_layer_tier_map(lp, gx::ActiveSpec::kLocExp, nhl, L, gb, ub, db,
                             cs->store, local_map);
        map_ptr = &local_map;
    }

    MmapSliceView mv{ML.g_ptr, ML.u_ptr, ML.d_ptr,
                     ML.g_fd,  ML.u_fd,  ML.d_fd,
                     ML.g_off, ML.u_off, ML.d_off};
    std::lock_guard<std::mutex> lk(res.uring_mu[c]);
    return stream_hybrid_slice_cpu(*map_ptr, mv, sge, cs->store, res.uring[c],
                                   hs0, count, gb, ub, db, static_cast<uint8_t*>(dst),
                                   c, max_threads);
}

// Per-chunk / per-window RAII session coordinating Tideway [N2] Tier-3 DDR5 anchoring,
// active-expert (ecnt > 0) Tier-4 filtering, and MTYPE_UC HipFile P2P / IoUring O_DIRECT.
class PfT4StreamSession {
public:
    static constexpr int kMaxL = 64;

    PfT4StreamSession() = default;
    ~PfT4StreamSession() { finish(); }
    PfT4StreamSession(const PfT4StreamSession&) = delete;
    PfT4StreamSession& operator=(const PfT4StreamSession&) = delete;

    template <typename EngineT, typename PfRunT>
    void init(const EngineT& E, const PfRunT& R, int NL,
              const int nhost_l[2][64], const bool mmap_on[2], const void* const cpu_host[2],
              bool dma_check_on, int pos0, int ntok) {
        active_ = false;
        if (!nvw4_gate_may_activate() || NL <= 0 || NL > kMaxL) return;
        bridge_ = gx::nvmemoe::NvmeMoeBridge::active_bridge();
        if (!nvw4_bridge_should_activate(bridge_, nhost_l, NL)) {
            bridge_ = nullptr;
            return;
        }

        nlayers_ = NL;
        pos0_    = pos0;
        ntok_    = ntok;
        mode_    = nvw4_mode();
        filter_  = nvw4_filter_enabled() && !dma_check_on;
        auto& res = PfT4HostResources::instance();

        bool any_rank_t4 = false;
        for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
            dev_[r] = E.c[r].dev;
            rank_active_[r] = false;
            use_p2p_[r] = false;
            const auto* cs = bridge_->card_ro(r);
            if (!cs || cs->n_experts == 0u || !cs->store.is_open()) continue;
            if (!R.dma_buf[r] || (!mmap_on[r] && !cpu_host[r])) continue;
            if (!res.ensure_rank(r, E.c[r].dev)) continue;

            // Snapshot ex_loc[0..NL-1] into pinned host memory once per chunk/window (<30 us).
            (void)hipSetDevice(E.c[r].dev);
            bool copy_ok = true;
            for (int L = 0; L < NL; ++L) {
                const auto& LH = E.c[r].lay_h[static_cast<size_t>(L)];
                if (nhost_l[r][L] <= 0 || !LH.ex_loc) continue;
                int* lp = res.ex_loc_pin[r] + static_cast<size_t>(L) * gx::ActiveSpec::kLocExp;
                if (hipMemcpyAsync(lp, LH.ex_loc,
                                   static_cast<size_t>(gx::ActiveSpec::kLocExp) * sizeof(int),
                                   hipMemcpyDeviceToHost, E.st[r]) != hipSuccess) {
                    (void)hipGetLastError();
                    copy_ok = false;
                    break;
                }
            }
            if (!copy_ok || hipStreamSynchronize(E.st[r]) != hipSuccess) {
                (void)hipGetLastError();
                continue;
            }

            const bool pin_ok = (R.dma_pin[r][0] != nullptr && R.dma_pin[r][1] != nullptr &&
                                 R.dma_pin_bytes[r] > 0u);
            // Strict GUARDRAILS §1.17 check: HipFile P2P targets ONLY hipDeviceMallocUncached
            // (cs->d_vram_uc), NEVER cached R.dma_buf[r]!
            const bool p2p_ready = (mode_ != Nvw4Mode::kUring) &&
                                   cs->p2p_active &&
                                   cs->d_vram_uc != nullptr &&
                                   cs->vram_bytes >= cs->slot_stride &&
                                   cs->slot_cap > 0u &&
                                   cs->fh != nullptr &&
                                   cs->bh != nullptr;
            use_p2p_[r] = p2p_ready;

            bool this_rank_has_t4 = false;
            for (int L = 0; L < NL; ++L) {
                const auto& LH = E.c[r].lay_h[static_cast<size_t>(L)];
                const int nhl = nhost_l[r][L];
                const int64_t gb = LH.ex_gb, ub = LH.ex_ub, db = LH.ex_db;
                dma_free_waited_[r][L] = false;
                defer_t4_[r][L] = false;
                if (nhl > 0 && LH.ex_loc && gb > 0 && ub > 0 && db > 0) {
                    const size_t nb = static_cast<size_t>(nhl) * static_cast<size_t>(gb + ub + db);
                    const int* lp = res.ex_loc_pin[r] +
                                    static_cast<size_t>(L) * gx::ActiveSpec::kLocExp;
                    build_layer_tier_map(lp, gx::ActiveSpec::kLocExp, nhl, L, gb, ub, db,
                                         cs->store, res.cached_map[r][L]);
                    res.cached_valid[r][L] = true;
                    const bool has_t4 = !res.cached_map[r][L].t4_items.empty();
                    if (has_t4) {
                        this_rank_has_t4 = true;
                        // Defer Tier-4 out of PfPinDmaPipe when active-expert filtering OR
                        // direct HipFile P2P (MTYPE_UC -> D2D) is active (requires pin_ok &
                        // nb <= R.dma_bytes[r] so Tier-3 staging + IoUring fallback stay aligned).
                        if (pin_ok && nb <= R.dma_bytes[r] && (filter_ || p2p_ready) && !dma_check_on) {
                            defer_t4_[r][L] = true;
                        }
                    }
                } else {
                    res.cached_map[r][L].clear();
                    res.cached_valid[r][L] = false;
                }
            }
            if (this_rank_has_t4) {
                rank_active_[r] = true;
                any_rank_t4 = true;
            }
        }
        active_ = any_rank_t4;
    }

    inline bool active() const noexcept { return active_; }
    inline bool filter_active() const noexcept { return active_ && filter_; }
    inline bool use_p2p(int r) const noexcept {
        return active_ && r >= 0 && r < 2 && use_p2p_[r];
    }
    inline bool layer_defers_t4(int r, int L) const noexcept {
        return active_ && r >= 0 && r < 2 && L >= 0 && L < nlayers_ && defer_t4_[r][L];
    }
    inline bool layer_defers_t4_any(int L) const noexcept {
        if (!active_ || L < 0 || L >= nlayers_) return false;
        for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
            if (defer_t4_[r][L]) return true;
        }
        return false;
    }
    inline int t3_count(int r, int L) const noexcept {
        if (!layer_defers_t4(r, L)) return 0;
        return static_cast<int>(PfT4HostResources::instance().cached_map[r][L].t3_hs.size());
    }
    inline void set_dma_free_waited(int r, int L) noexcept {
        if (r >= 0 && r < 2 && L >= 0 && L < kMaxL) dma_free_waited_[r][L] = true;
    }
    inline int* ecnt_pin_ptr(int r) const noexcept {
        if (!active_ || r < 0 || r >= 2) return nullptr;
        return PfT4HostResources::instance().ecnt_pin[r];
    }
    inline hipEvent_t ecnt_ev(int r) const noexcept {
        if (!active_ || r < 0 || r >= 2) return nullptr;
        return PfT4HostResources::instance().ecnt_ev[r];
    }

    // Called from PfPinDmaPipe worker thread: pack compact Tier-3 slice [t3_pos .. t3_pos + cnt)
    // densely into `dst` (R.dma_pin[c][sl]) via zero-copy mmap std::memcpy (anchored DDR5).
    template <typename EngineT, typename MmapLayerT>
    void pack_t3_compact_slice(const EngineT& E, int c, int L, void* dst,
                               int t3_pos, int cnt,
                               bool mmap_on, const MmapLayerT& ML, const uint16_t* sge,
                               const void* cpu_host, const int64_t* host_off,
                               int max_threads) {
        if (!dst || cnt <= 0 || !layer_defers_t4(c, L)) return;
        const auto& map = PfT4HostResources::instance().cached_map[c][L];
        if (t3_pos < 0 || t3_pos + cnt > static_cast<int>(map.t3_hs.size())) return;
        const auto& LH = E.c[c].lay_h[static_cast<size_t>(L)];
        const int64_t gb = LH.ex_gb, ub = LH.ex_ub, db = LH.ex_db;
        const int64_t st = gb + ub + db;
        uint8_t* out = static_cast<uint8_t*>(dst);
        const int16_t* hs_ptr = map.t3_hs.data() + t3_pos;

        if (mmap_on && sge) {
            MmapSliceView mv{ML.g_ptr, ML.u_ptr, ML.d_ptr,
                             ML.g_fd,  ML.u_fd,  ML.d_fd,
                             ML.g_off, ML.u_off, ML.d_off};
            uint64_t mc = 0u, pf = 0u;
            pack_t3_mmap_experts(mv, sge, hs_ptr, cnt, gb, ub, db, out,
                                 /*compact_dst=*/true, 0, max_threads, &mc, &pf);
            stat_t3_exps_.fetch_add(static_cast<uint64_t>(cnt), std::memory_order_relaxed);
            stat_t3_bytes_.fetch_add(static_cast<uint64_t>(cnt) * static_cast<uint64_t>(st),
                                     std::memory_order_relaxed);
            stat_mmap_copies_.fetch_add(mc, std::memory_order_relaxed);
            stat_pread_fb_.fetch_add(pf, std::memory_order_relaxed);
        } else if (cpu_host) {
            const uint8_t* base = static_cast<const uint8_t*>(cpu_host) +
                                  (host_off ? host_off[L] : 0);
            for (int i = 0; i < cnt; ++i) {
                const int hs = static_cast<int>(hs_ptr[i]);
                std::memcpy(out + static_cast<size_t>(i) * static_cast<size_t>(st),
                            base + static_cast<size_t>(hs) * static_cast<size_t>(st),
                            static_cast<size_t>(st));
            }
            stat_t3_exps_.fetch_add(static_cast<uint64_t>(cnt), std::memory_order_relaxed);
            stat_t3_bytes_.fetch_add(static_cast<uint64_t>(cnt) * static_cast<uint64_t>(st),
                                     std::memory_order_relaxed);
        }
    }

    // Called from PfPinDmaPipe::emit_next_tile on main thread: emit coalesced H2D hipMemcpyAsync
    // runs for contiguous Tier-3 hs spans (0 garbage bytes copied over Tier-4 slots!).
    bool emit_t3_runs_h2d(int c, int L, int t3_pos, int cnt, int64_t st, size_t dchk,
                          const void* pin_src, void* dma_buf, hipStream_t dma_st) {
        if (!pin_src || !dma_buf || cnt <= 0 || !layer_defers_t4(c, L)) return true;
        const auto& map = PfT4HostResources::instance().cached_map[c][L];
        if (t3_pos < 0 || t3_pos + cnt > static_cast<int>(map.t3_hs.size())) return false;

        std::vector<ContiguousHsRun> runs;
        coalesce_hs_runs(map.t3_hs.data() + t3_pos, cnt, runs);
        const uint8_t* src_base = static_cast<const uint8_t*>(pin_src);
        uint8_t* dst_base = static_cast<uint8_t*>(dma_buf);

        for (const ContiguousHsRun& run : runs) {
            const uint8_t* sp = src_base + static_cast<size_t>(run.compact_start) * static_cast<size_t>(st);
            uint8_t* dp = dst_base + static_cast<size_t>(run.hs_start) * static_cast<size_t>(st);
            const size_t len = static_cast<size_t>(run.count) * static_cast<size_t>(st);
            if (dchk > 0u && len > dchk) {
                for (size_t off = 0u; off < len; off += dchk) {
                    const size_t lb = (len - off < dchk) ? (len - off) : dchk;
                    if (hipMemcpyAsync(dp + off, sp + off, lb, hipMemcpyHostToDevice, dma_st) != hipSuccess)
                        return false;
                }
            } else {
                if (hipMemcpyAsync(dp, sp, len, hipMemcpyHostToDevice, dma_st) != hipSuccess)
                    return false;
            }
        }
        return true;
    }

    // Stream active Tier-4 experts for BOTH cards on layer L, then record R.dma_ready[r].
    //   - Path 1 (HipFile P2P): reads into MTYPE_UC C.d_vram_uc (GUARDRAILS §1.17) in parallel
    //     across TP=2 cards, then copies D2D into cached R.dma_buf[r] on R.dma_st[r].
    //   - Path 2 (IoUring O_DIRECT): reads via O_DIRECT io_uring into double-buffered
    //     R.dma_pin[r][sl] (in parallel across TP=2 cards), then copies coalesced H2D runs into
    //     R.dma_buf[r] on R.dma_st[r].
    // Zero cross-thread HIP stream calls (all hipMemcpyAsync / hipEvent* run on main thread).
    template <typename EngineT, typename PfRunT, typename PinPipeT>
    bool stream_t4_both(const EngineT& E, PfRunT& R, PinPipeT& pin_pipe, int L,
                        bool use_ecnt_filter, size_t dchk = 0u) {
        if (!layer_defers_t4_any(L)) return true;
        auto& res = PfT4HostResources::instance();

        // 1) Synchronize 1 KB pinned ecnt D2H (only for ranks deferring Tier-4 on this layer).
        if (use_ecnt_filter) {
            for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
                if (!defer_t4_[r][L]) continue;
                (void)hipSetDevice(E.c[r].dev);
                if (hipEventSynchronize(res.ecnt_ev[r]) != hipSuccess) {
                    (void)hipGetLastError();
                    return false;
                }
            }
        }

        // 2) Filter Tier-4 experts to active set (ecnt[li] > 0) per rank.
        std::vector<T4SlotItem> active_t4[2];
        bool need_p2p[2]   = {false, false};
        bool need_uring[2] = {false, false};
        for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
            if (!defer_t4_[r][L]) continue;
            int skipped = 0;
            filter_active_t4(res.cached_map[r][L],
                             use_ecnt_filter ? res.ecnt_pin[r] : nullptr,
                             gx::ActiveSpec::kLocExp, active_t4[r], skipped);
            stat_t4_active_.fetch_add(static_cast<uint64_t>(active_t4[r].size()),
                                      std::memory_order_relaxed);
            stat_t4_skipped_.fetch_add(static_cast<uint64_t>(skipped),
                                       std::memory_order_relaxed);
            if (!active_t4[r].empty()) {
                if (use_p2p_[r]) need_p2p[r] = true;
                else             need_uring[r] = true;
            }
        }

        // 3) Path 1: Parallel dual-rank HipFile AIS P2P into MTYPE_UC C.d_vram_uc -> D2D dma_buf.
        if (need_p2p[0] || need_p2p[1]) {
            std::vector<P2pBatchPlan> batches[2];
            size_t max_nb = 0u;
            for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
                if (!need_p2p[r]) continue;
                const auto* cs = bridge_->card_ro(r);
                constexpr size_t kMaxCoalesceBytes = 8u << 20;  // 8 MiB sweet spot on Gen5 NVMe
                if (!cs || !plan_p2p_batches(active_t4[r], cs->store, cs->vram_bytes,
                                             64u, kMaxCoalesceBytes, batches[r])) {
                    need_p2p[r] = false;
                    need_uring[r] = true;
                    continue;
                }
                if (batches[r].size() > max_nb) max_nb = batches[r].size();
            }

            std::vector<T4SlotItem> p2p_fb_items[2];
            for (size_t bi = 0u; bi < max_nb; ++bi) {
                bool has_b[2] = {false, false};
                for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
                    has_b[r] = need_p2p[r] && (bi < batches[r].size());
                    if (has_b[r]) {
                        // Ensure prior D2D read of MTYPE_UC d_vram_uc finished before overwrite.
                        res.sync_uc_idle(r, E.c[r].dev);
                    }
                }

                // Parallel HipFile AIS P2P batch read across both GPUs (lock-free per-rank bh/fh).
                bool b_ok[2] = {true, true};
                auto do_p2p_batch = [&](int r) {
                    const auto* cs = bridge_->card_ro(r);
                    const P2pBatchPlan& bp = batches[r][bi];
                    auto& arb = gx::nvme::shared_nvme_arbiter();
                    arb.begin_moe(static_cast<uint32_t>(bp.experts.size()));
                    (void)hipSetDevice(cs->dev);
                    int io_err = 0;
                    const bool ok = gx::nvme::shared_hipfile_driver().batch_read_runs(
                        cs->bh, 64u, cs->fh, 0ull, bp.runs.data(), bp.runs.size(),
                        gx::nvme::kAlignBytes, cs->d_vram_uc, bp.dev_offs.data(), io_err);
                    arb.end_moe(static_cast<uint32_t>(bp.experts.size()), ok ? bp.total_bytes : 0ull);
                    b_ok[r] = ok;
                    if (ok) {
                        stat_p2p_exps_.fetch_add(static_cast<uint64_t>(bp.experts.size()),
                                                 std::memory_order_relaxed);
                        stat_t4_bytes_.fetch_add(bp.total_bytes, std::memory_order_relaxed);
                    }
                };

                if constexpr (gx::ActiveSpec::kTP > 1) {
                    if (has_b[0] && has_b[1]) {
                        std::thread th1([&]() { do_p2p_batch(1); });
                        do_p2p_batch(0);
                        th1.join();
                    } else if (has_b[0]) {
                        do_p2p_batch(0);
                    } else if (has_b[1]) {
                        do_p2p_batch(1);
                    }
                } else {
                    if (has_b[0]) do_p2p_batch(0);
                }

                // Main thread: D2D unpack from MTYPE_UC d_vram_uc -> cached R.dma_buf[r].
                for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
                    if (!has_b[r]) continue;
                    if (!b_ok[r]) {
                        // Emergency fallback to IoUring O_DIRECT for this and remaining batches.
                        for (size_t bj = bi; bj < batches[r].size(); ++bj) {
                            for (const auto& pe : batches[r][bj].experts) {
                                const auto* cs = bridge_->card_ro(r);
                                const auto* d = cs ? cs->store.desc_at(pe.nvme_slot) : nullptr;
                                if (d) {
                                    T4SlotItem it{};
                                    it.hs            = pe.hs;
                                    it.li            = static_cast<int16_t>(d->local_exp);
                                    it.nvme_slot     = pe.nvme_slot;
                                    it.file_off      = d->file_off;
                                    it.aligned_bytes = d->aligned_bytes;
                                    p2p_fb_items[r].push_back(it);
                                }
                            }
                        }
                        need_p2p[r] = false;
                        continue;
                    }
                    const auto* cs = bridge_->card_ro(r);
                    const auto& LH = E.c[r].lay_h[static_cast<size_t>(L)];
                    const int64_t gb = LH.ex_gb, ub = LH.ex_ub, db = LH.ex_db;
                    const int64_t st = gb + ub + db;
                    (void)hipSetDevice(E.c[r].dev);
                    bridge_->notify_uc_staging_used(r);
                    if (!dma_free_waited_[r][L] && R.dma_free[r]) {
                        if (hipStreamWaitEvent(R.dma_st[r], R.dma_free[r], 0) != hipSuccess)
                            return false;
                        dma_free_waited_[r][L] = true;
                    }
                    uint8_t* dst_buf = static_cast<uint8_t*>(R.dma_buf[r]);
                    const uint8_t* uc_base = cs->d_vram_uc;
                    for (const P2pBatchExpert& pe : batches[r][bi].experts) {
                        uint8_t* dst_ex = dst_buf + static_cast<size_t>(pe.hs) * static_cast<size_t>(st);
                        const uint8_t* src_ex = uc_base + pe.uc_off;
                        if (pe.gate_off == 0u &&
                            static_cast<int64_t>(pe.up_off) == gb &&
                            static_cast<int64_t>(pe.down_off) == gb + ub) {
                            if (hipMemcpyAsync(dst_ex, src_ex, static_cast<size_t>(st),
                                               hipMemcpyDeviceToDevice, R.dma_st[r]) != hipSuccess)
                                return false;
                        } else {
                            if (hipMemcpyAsync(dst_ex, src_ex + pe.gate_off, static_cast<size_t>(gb),
                                               hipMemcpyDeviceToDevice, R.dma_st[r]) != hipSuccess ||
                                hipMemcpyAsync(dst_ex + gb, src_ex + pe.up_off, static_cast<size_t>(ub),
                                               hipMemcpyDeviceToDevice, R.dma_st[r]) != hipSuccess ||
                                hipMemcpyAsync(dst_ex + gb + ub, src_ex + pe.down_off, static_cast<size_t>(db),
                                               hipMemcpyDeviceToDevice, R.dma_st[r]) != hipSuccess)
                                return false;
                        }
                    }
                    if (hipEventRecord(res.uc_done_ev[r], R.dma_st[r]) != hipSuccess) return false;
                    res.uc_busy[r] = true;
                }
            }

            for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
                if (!p2p_fb_items[r].empty()) {
                    active_t4[r] = std::move(p2p_fb_items[r]);
                    need_uring[r] = true;
                }
            }
        }

        // 4) Path 2 (or emergency fallback): Parallel dual-rank IoUring O_DIRECT -> dma_pin -> H2D.
        if (need_uring[0] || need_uring[1]) {
            size_t pos[2] = {0u, 0u};
            int max_e[2]  = {1, 1};
            for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
                if (!need_uring[r]) continue;
                // Ensure PfPinDmaPipe worker is strictly idle before borrowing R.dma_pin[r][0..1].
                pin_pipe.drain_worker_for_borrow(r);
                const auto& LH = E.c[r].lay_h[static_cast<size_t>(L)];
                const int64_t st = LH.ex_gb + LH.ex_ub + LH.ex_db;
                max_e[r] = std::max(1, static_cast<int>(R.dma_pin_bytes[r] / static_cast<size_t>(st)));
                // Sort by ascending hs so H2D coalesces contiguous host-slot runs cleanly.
                std::sort(active_t4[r].begin(), active_t4[r].end(),
                          [](const T4SlotItem& a, const T4SlotItem& b) { return a.hs < b.hs; });
            }

            while ((need_uring[0] && pos[0] < active_t4[0].size()) ||
                   (gx::ActiveSpec::kTP > 1 && need_uring[1] && pos[1] < active_t4[1].size())) {
                bool has_t[2] = {false, false};
                int  sl[2]    = {0, 0};
                int  cnt[2]   = {0, 0};
                std::vector<int> dst_slots[2];
                for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
                    if (!need_uring[r] || pos[r] >= active_t4[r].size()) continue;
                    has_t[r] = true;
                    cnt[r] = static_cast<int>(
                        std::min<size_t>(active_t4[r].size() - pos[r], static_cast<size_t>(max_e[r])));
                    sl[r] = pin_pipe.acquire_pin_slot(r);
                    dst_slots[r].resize(static_cast<size_t>(cnt[r]));
                    for (int i = 0; i < cnt[r]; ++i) dst_slots[r][static_cast<size_t>(i)] = i;
                }

                bool u_ok[2] = {true, true};
                auto do_uring_tile = [&](int r) {
                    const auto* cs = bridge_->card_ro(r);
                    const auto& LH = E.c[r].lay_h[static_cast<size_t>(L)];
                    uint64_t b = 0u;
                    std::lock_guard<std::mutex> lk(res.uring_mu[r]);
                    u_ok[r] = res.uring[r].read_experts_into(
                        cs->store, active_t4[r].data() + pos[r], cnt[r],
                        LH.ex_gb, LH.ex_ub, LH.ex_db,
                        static_cast<uint8_t*>(R.dma_pin[r][sl[r]]),
                        dst_slots[r].data(), r, &b);
                    if (u_ok[r]) {
                        stat_uring_exps_.fetch_add(static_cast<uint64_t>(cnt[r]),
                                                   std::memory_order_relaxed);
                        stat_t4_bytes_.fetch_add(b, std::memory_order_relaxed);
                    } else {
                        stat_io_err_.fetch_add(1u, std::memory_order_relaxed);
                    }
                };

                if constexpr (gx::ActiveSpec::kTP > 1) {
                    if (has_t[0] && has_t[1]) {
                        std::thread th1([&]() { do_uring_tile(1); });
                        do_uring_tile(0);
                        th1.join();
                    } else if (has_t[0]) {
                        do_uring_tile(0);
                    } else if (has_t[1]) {
                        do_uring_tile(1);
                    }
                } else {
                    if (has_t[0]) do_uring_tile(0);
                }

                // Main thread: emit coalesced contiguous-hs H2D copies from R.dma_pin[r][sl].
                for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
                    if (!has_t[r]) continue;
                    if (!u_ok[r]) return false;
                    const auto& LH = E.c[r].lay_h[static_cast<size_t>(L)];
                    const int64_t st = LH.ex_gb + LH.ex_ub + LH.ex_db;
                    (void)hipSetDevice(E.c[r].dev);
                    if (!dma_free_waited_[r][L] && R.dma_free[r]) {
                        if (hipStreamWaitEvent(R.dma_st[r], R.dma_free[r], 0) != hipSuccess)
                            return false;
                        dma_free_waited_[r][L] = true;
                    }
                    std::vector<int16_t> hs_vec(static_cast<size_t>(cnt[r]));
                    for (int i = 0; i < cnt[r]; ++i) {
                        hs_vec[static_cast<size_t>(i)] = active_t4[r][pos[r] + static_cast<size_t>(i)].hs;
                    }
                    std::vector<ContiguousHsRun> runs;
                    coalesce_hs_runs(hs_vec.data(), cnt[r], runs);
                    const uint8_t* sp_base = static_cast<const uint8_t*>(R.dma_pin[r][sl[r]]);
                    uint8_t* dp_base = static_cast<uint8_t*>(R.dma_buf[r]);
                    for (const ContiguousHsRun& run : runs) {
                        const uint8_t* sp = sp_base + static_cast<size_t>(run.compact_start) * static_cast<size_t>(st);
                        uint8_t* dp = dp_base + static_cast<size_t>(run.hs_start) * static_cast<size_t>(st);
                        const size_t len = static_cast<size_t>(run.count) * static_cast<size_t>(st);
                        if (dchk > 0u && len > dchk) {
                            for (size_t off = 0u; off < len; off += dchk) {
                                const size_t lb = (len - off < dchk) ? (len - off) : dchk;
                                if (hipMemcpyAsync(dp + off, sp + off, lb, hipMemcpyHostToDevice,
                                                   R.dma_st[r]) != hipSuccess)
                                    return false;
                            }
                        } else {
                            if (hipMemcpyAsync(dp, sp, len, hipMemcpyHostToDevice, R.dma_st[r]) != hipSuccess)
                                return false;
                        }
                    }
                    pin_pipe.release_pin_slot_on_stream(r, sl[r]);
                    pos[r] += static_cast<size_t>(cnt[r]);
                }
            }
        }

        // 5) Record R.dma_ready[r] and kick Layer L+1 Tier-3 pack if held or borrowed for IoUring.
        for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
            if (!defer_t4_[r][L]) continue;
            (void)hipSetDevice(E.c[r].dev);
            if (hipEventRecord(R.dma_ready[r], R.dma_st[r]) != hipSuccess) return false;
            if ((!use_p2p_[r] || need_uring[r]) && L + 1 < nlayers_) {
                pin_pipe.kick_layer(r, L + 1);
            }
        }
        return true;
    }

    void finish() {
        if (!active_) return;
        auto& res = PfT4HostResources::instance();
        for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
            if (dev_[r] >= 0) res.sync_uc_idle(r, dev_[r]);
            for (int L = 0; L < nlayers_ && L < kMaxL; ++L) {
                res.cached_valid[r][L] = false;
            }
        }
        const uint64_t t3e   = stat_t3_exps_.load(std::memory_order_relaxed);
        const uint64_t t3b   = stat_t3_bytes_.load(std::memory_order_relaxed);
        const uint64_t t4a   = stat_t4_active_.load(std::memory_order_relaxed);
        const uint64_t t4s   = stat_t4_skipped_.load(std::memory_order_relaxed);
        const uint64_t t4tot = t4a + t4s;
        const uint64_t p2pe  = stat_p2p_exps_.load(std::memory_order_relaxed);
        const uint64_t ure   = stat_uring_exps_.load(std::memory_order_relaxed);
        const uint64_t t4b   = stat_t4_bytes_.load(std::memory_order_relaxed);
        const uint64_t ioe   = stat_io_err_.load(std::memory_order_relaxed);
        const double skip_pct = t4tot ? (100.0 * static_cast<double>(t4s) / static_cast<double>(t4tot)) : 0.0;
        const char* mstr = (p2pe > 0u && ure == 0u) ? "HipFile-P2P(MTYPE_UC)"
                         : (p2pe == 0u && ure > 0u) ? "io_uring-ODirect"
                         : (p2pe > 0u && ure > 0u)  ? "HipFile-P2P+io_uring"
                                                    : (use_p2p_[0] ? "HipFile-P2P(MTYPE_UC)" : "io_uring-ODirect");
        std::printf("[nvw4-pf] pos=%d nt=%d mode=%s filter=%d  t3_anchor=%llu (%.2f GiB, mmap=%llu, pread_fb=%llu)  "
                    "t4_active=%llu/%llu (skipped=%llu %.1f%%, %.2f GiB, p2p=%llu, uring=%llu, io_err=%llu)\n",
                    pos0_, ntok_, mstr, filter_ ? 1 : 0,
                    static_cast<unsigned long long>(t3e), static_cast<double>(t3b) / 1073741824.0,
                    static_cast<unsigned long long>(stat_mmap_copies_.load(std::memory_order_relaxed)),
                    static_cast<unsigned long long>(stat_pread_fb_.load(std::memory_order_relaxed)),
                    static_cast<unsigned long long>(t4a), static_cast<unsigned long long>(t4tot),
                    static_cast<unsigned long long>(t4s), skip_pct,
                    static_cast<double>(t4b) / 1073741824.0,
                    static_cast<unsigned long long>(p2pe), static_cast<unsigned long long>(ure),
                    static_cast<unsigned long long>(ioe));
        active_ = false;
    }

private:
    gx::nvmemoe::NvmeMoeBridge* bridge_ = nullptr;
    bool     active_ = false;
    bool     filter_ = true;
    Nvw4Mode mode_   = Nvw4Mode::kAuto;
    int      nlayers_ = 0;
    int      pos0_ = 0;
    int      ntok_ = 0;
    int      dev_[2] = {-1, -1};
    bool     rank_active_[2] = {false, false};
    bool     use_p2p_[2] = {false, false};
    bool     defer_t4_[2][kMaxL] = {{false}};
    bool     dma_free_waited_[2][kMaxL] = {{false}};

    std::atomic<uint64_t> stat_t3_exps_{0};
    std::atomic<uint64_t> stat_t3_bytes_{0};
    std::atomic<uint64_t> stat_mmap_copies_{0};
    std::atomic<uint64_t> stat_pread_fb_{0};
    std::atomic<uint64_t> stat_t4_active_{0};
    std::atomic<uint64_t> stat_t4_skipped_{0};
    std::atomic<uint64_t> stat_p2p_exps_{0};
    std::atomic<uint64_t> stat_uring_exps_{0};
    std::atomic<uint64_t> stat_t4_bytes_{0};
    std::atomic<uint64_t> stat_io_err_{0};
};

#elif defined(__HIPCC__)  // __HIP_DEVICE_COMPILE__ or non-Linux HIP pass: zero-footprint stubs

static inline bool nvw4_gate_may_activate() noexcept { return false; }

template <typename EngineT, typename MmapLayerT>
static inline bool try_pack_hybrid_slice(const EngineT&, int, int, void*, int, int,
                                         const int[2][64], int,
                                         const MmapLayerT&, const uint16_t*, int) noexcept {
    return false;
}

class PfT4StreamSession {
public:
    template <typename EngineT, typename PfRunT>
    void init(const EngineT&, const PfRunT&, int, const int[2][64], const bool[2],
              const void* const[2], bool, int, int) noexcept {}
    inline bool active() const noexcept { return false; }
    inline bool filter_active() const noexcept { return false; }
    inline bool use_p2p(int) const noexcept { return false; }
    inline bool layer_defers_t4(int, int) const noexcept { return false; }
    inline bool layer_defers_t4_any(int) const noexcept { return false; }
    inline int  t3_count(int, int) const noexcept { return 0; }
    inline void set_dma_free_waited(int, int) noexcept {}
    inline int* ecnt_pin_ptr(int) const noexcept { return nullptr; }
    inline hipEvent_t ecnt_ev(int) const noexcept { return nullptr; }
    template <typename EngineT, typename MmapLayerT>
    void pack_t3_compact_slice(const EngineT&, int, int, void*, int, int,
                               bool, const MmapLayerT&, const uint16_t*,
                               const void*, const int64_t*, int) noexcept {}
    inline bool emit_t3_runs_h2d(int, int, int, int, int64_t, size_t,
                                 const void*, void*, hipStream_t) noexcept { return false; }
    template <typename EngineT, typename PfRunT, typename PinPipeT>
    bool stream_t4_both(const EngineT&, PfRunT&, PinPipeT&, int, bool, size_t = 0u) noexcept {
        return true;
    }
    void finish() noexcept {}
};

#endif  // defined(__HIPCC__) && !defined(__HIP_DEVICE_COMPILE__) && defined(__linux__)

}  // namespace nvw4_pf
}  // namespace gx
