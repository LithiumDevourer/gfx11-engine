// src/serve/nvme_transport.hpp — v0.2.0 Stage 6 Unified NVMe Transport & Tier-4 Expert Store
// & Async Transport Layer (Crucial T710 Gen5x4 -> Dual RX 7900 XTX / Ryzen 7 7800X3D).
//
// Design invariants:
//   - Self-contained C++20 header; zero mandatory HIP/CUDA/liburing/libhipfile link deps
//     (ldd_bad == 0). HIP dual-pass safe: all Linux syscalls and dlopen() live under
//     `#if !defined(__HIP_DEVICE_COMPILE__) && defined(__linux__)`.
//   - Plugs cleanly into `gx::cpumoe::LayerMeta::tier == 4` and `gx::cpumoe::CpuMoePool`
//     without altering Tiers 1-3 (`XTX VRAM`, `4070 Ti CUDA`, `DDR5 AVX-512`).
//   - Whole-disk OS-drive safety guard (`nvme_dir_is_safe`) mirrors `gxt3::kv_dir_is_safe()`
//     (`src/serve/kv_tier3_pager.hpp`) + `TMPFS_MAGIC`/`RAMFS_MAGIC` + `O_DIRECT` 4 KiB probe.
//   - Backend A (`IoUringBounceTransport`): full working raw-syscall `io_uring` `O_DIRECT`
//     engine with optional `IORING_SETUP_SQPOLL`, 512 KiB sub-chunk fanout matching
//     `nvme0n1/queue/max_sectors_kb`, and a plain anonymous-RAM 4 KiB-aligned bounce ring
//     (NEVER `hipHostMalloc`, honoring GUARDRAILS §1.9 & §2.6).
//   - Backend B (`HipFileP2pTransport`): clean runtime `dlopen("libhipfile.so.0")` AMD Infinity
//     Storage (AIS) P2P-DMA transport matching ROCm 10.2 `libhipfile.so.0.6.0` ABI with strict
//     non-compat verification (`AllowCompatMode = false` + `n_nvfs_reads > 0`).
//   - Backend C (`SpdkRebarTransportStub`): documented stub for dedicated raw NVMe VFIO/SPDK.
#pragma once

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

#if !defined(__HIP_DEVICE_COMPILE__) && defined(__linux__)
#include <dirent.h>
#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <linux/io_uring.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/statfs.h>
#include <sys/statvfs.h>
#include <sys/syscall.h>
#include <sys/sysmacros.h>
#include <sys/uio.h>
#include <time.h>
#include <unistd.h>
#endif

namespace gx {
namespace nvme {

static constexpr size_t   kAlignBytes    = 4096u;
static constexpr size_t   kSubAlignBytes = 64u;     // AVX-512 / GPU cacheline sub-alignment
static constexpr uint64_t kStoreMagic    = 0x3130454D564E5847ULL;  // "GXNVME01" LE
static constexpr uint32_t kStoreVersion  = 1u;

static inline constexpr size_t align_up(size_t v, size_t a) noexcept {
    return (v + (a - 1u)) & ~(a - 1u);
}

static inline constexpr uint64_t align_up_u64(uint64_t v, uint64_t a) noexcept {
    return (v + (a - 1u)) & ~(a - 1u);
}

// ============================================================================================
// IEEE CRC32 (tableless-init C++11 magic-static 256-entry LUT for optional store verification)
// ============================================================================================
static inline uint32_t crc32_ieee(const void* data, size_t len, uint32_t seed = 0u) noexcept {
    static const uint32_t* tbl = []() -> const uint32_t* {
        static uint32_t t[256];
        for (uint32_t i = 0; i < 256u; ++i) {
            uint32_t c = i;
            for (int k = 0; k < 8; ++k) {
                c = (c & 1u) ? (0xEDB88320u ^ (c >> 1)) : (c >> 1);
            }
            t[i] = c;
        }
        return t;
    }();
    const uint8_t* p = static_cast<const uint8_t*>(data);
    uint32_t c = ~seed;
    for (size_t i = 0; i < len; ++i) {
        c = tbl[(c ^ p[i]) & 0xFFu] ^ (c >> 8);
    }
    return ~c;
}

// ============================================================================================
// 4 KiB-Aligned O_DIRECT Cold-Expert Flat Store On-Disk Format
// ============================================================================================
// File layout:
//   [0 .. 4095]                           NvmeStoreHeader (exact 4096 B)
//   [table_offset .. payload_offset - 1]  NvmeExpertDesc[n_experts] (zero-padded to 4 KiB)
//   [payload_offset .. total_file_bytes]  4 KiB-aligned expert records:
//       each record holds [gate (64B-aligned) | up (64B-aligned) | down (64B-aligned)]
//       zero-padded to a 4 KiB multiple so every expert is a single O_DIRECT read.

enum NvmeExpertFlags : uint32_t {
    kExpFlagCrcValid = 1u << 0,
    kExpFlagPadded64 = 1u << 1,
};

struct NvmeExpertDesc {
    uint32_t layer;          // Transformer MoE layer index [0..n_layers-1]
    uint32_t local_exp;      // Rank-local expert index [0..n_loc_exp-1]
    uint64_t file_off;       // 4 KiB-aligned byte offset in flat store
    uint32_t aligned_bytes;  // 4 KiB-aligned byte span to read via O_DIRECT
    uint32_t payload_bytes;  // Valid byte span covering gate+up+down (<= aligned_bytes)
    uint32_t gate_off;       // Offset from expert buffer base (0)
    uint32_t gate_bytes;     // Matches LayerMeta::ex_gb
    uint32_t gate_type;      // Matches LayerMeta::ex_gt (gx::kT_*)
    uint32_t gate_rb;        // Matches LayerMeta::ex_rbg (row bytes)
    uint32_t up_off;         // 64 B-aligned offset from expert buffer base
    uint32_t up_bytes;       // Matches LayerMeta::ex_ub
    uint32_t up_type;        // Matches LayerMeta::ex_ut (gx::kT_*)
    uint32_t up_rb;          // Matches LayerMeta::ex_rbu
    uint32_t down_off;       // 64 B-aligned offset from expert buffer base
    uint32_t down_bytes;     // Matches LayerMeta::ex_db
    uint32_t down_type;      // Matches LayerMeta::ex_dt (gx::kT_*)
    uint32_t down_rb;        // Matches LayerMeta::ex_rbd
    uint32_t crc32;          // IEEE CRC32 over [0..payload_bytes) when kExpFlagCrcValid set
    uint32_t flags;          // NvmeExpertFlags bitmask
    uint32_t reserved[4];    // Zero padding to exact 96 B (zero implicit tail pad)
};
static_assert(sizeof(NvmeExpertDesc) == 96u, "NvmeExpertDesc must be exactly 96 bytes");

struct alignas(4096) NvmeStoreHeader {
    uint64_t magic;
    uint32_t version;
    uint32_t flags;
    uint32_t rank;
    uint32_t n_layers;
    uint32_t n_loc_exp;
    uint32_t embd;
    uint32_t moe_inter;
    uint32_t top_k;
    uint32_t n_experts;
    uint32_t max_expert_aligned_bytes;
    uint64_t table_offset;
    uint64_t table_bytes;
    uint64_t payload_offset;
    uint64_t total_file_bytes;
    uint32_t header_crc32;   // CRC32 over bytes [0..offsetof(header_crc32))
    uint32_t reserved0;
    char     model_tag[64];
    uint8_t  pad[4096u - 152u];
};
static_assert(sizeof(NvmeStoreHeader) == 4096u, "NvmeStoreHeader must be exactly 4096 bytes");

// Direct zero-copy view of a completed expert in host bounce RAM (for CpuMoePool AVX-512 Path 2).
struct NvmeExpertView {
    const uint8_t*        base = nullptr;
    const NvmeExpertDesc* desc = nullptr;
    int32_t               slot_idx = -1;

    inline const uint8_t* gate_ptr() const noexcept { return base + desc->gate_off; }
    inline const uint8_t* up_ptr()   const noexcept { return base + desc->up_off;   }
    inline const uint8_t* down_ptr() const noexcept { return base + desc->down_off; }
};

// Drop-in sidecar table plugged alongside `gx::cpumoe::LayerMeta` when `LayerMeta::tier[hs] == 4`.
struct NvmeLayerTable {
    std::vector<int32_t> nvme_slot;         // indexed by host_slot; >= 0 => Tier-4 desc index
    std::vector<int32_t> nvme_slot_by_exp;  // indexed by local_exp; >= 0 => Tier-4 desc index

    void reset(size_t n_host_slots, size_t n_loc_exp) {
        nvme_slot.assign(n_host_slots, -1);
        nvme_slot_by_exp.assign(n_loc_exp, -1);
    }

    inline int32_t slot_for_host_slot(int32_t hs) const noexcept {
        if (hs < 0 || static_cast<size_t>(hs) >= nvme_slot.size()) return -1;
        return nvme_slot[static_cast<size_t>(hs)];
    }
};

// ============================================================================================
// Transport Interfaces (Shared by Backend A io_uring Bounce, Backend B hipFile P2P, Backend C)
// ============================================================================================
enum class TransportKind : uint8_t {
    kIoUringBounce = 1,
    kHipFileP2p    = 2,
    kSpdkRebarStub = 3,
};

struct TransportCaps {
    TransportKind kind                 = TransportKind::kIoUringBounce;
    const char*   name                 = "unknown";
    bool          supports_direct_vram = false;
    bool          zero_ddr5_bounce     = false;
    bool          uses_sqpoll          = false;
    bool          uses_registered_bufs = false;
    uint32_t      alignment_bytes      = static_cast<uint32_t>(kAlignBytes);
    uint32_t      chunk_bytes          = 512u * 1024u;
    uint32_t      max_inflight_experts = 32u;
    uint32_t      slot_count           = 32u;
    size_t        slot_bytes           = 8ULL << 20;
};

struct NvmeReadReq {
    uint64_t req_id        = 0;        // Caller-assigned correlation ID
    uint64_t user_tag      = 0;        // Opaque tag (e.g. cold task index u)
    uint64_t file_off      = 0;        // Must be 4 KiB aligned
    uint32_t aligned_bytes = 0;        // Must be 4 KiB aligned (> 0)
    uint32_t payload_bytes = 0;        // Valid payload bytes (<= aligned_bytes)
    uint32_t layer         = 0;
    uint32_t local_exp     = 0;
    int32_t  gpu_rank      = 0;        // Target GPU rank (0 or 1)
    void*    dst_vram      = nullptr;  // Non-null only for direct-VRAM P2P (Backend B)
    int64_t  dst_vram_off  = 0;        // Byte offset inside registered dst_vram base
};

struct NvmeReadCompletion {
    uint64_t req_id     = 0;
    uint64_t user_tag   = 0;
    int32_t  slot_idx   = -1;       // >= 0 if bounce slot held; caller MUST call release_slot()
    void*    host_ptr   = nullptr;  // Valid in Backend A (plain anon RAM, 4 KiB aligned)
    void*    dev_ptr    = nullptr;  // Valid in Backend B (VRAM target pointer)
    uint32_t bytes_read = 0;
    uint64_t latency_ns = 0;
    int32_t  err_no     = 0;        // 0 = OK, positive POSIX errno or hipFileOpError
    bool     used_p2p   = false;
};

struct TransportStats {
    uint64_t submitted_reqs      = 0;
    uint64_t completed_reqs      = 0;
    uint64_t failed_reqs         = 0;
    uint64_t total_bytes_read    = 0;
    uint64_t total_chunks_issued = 0;
    uint64_t p2p_reads           = 0;
    uint64_t bounce_reads        = 0;
    uint64_t sqpoll_wakeups      = 0;
    uint64_t sum_latency_ns      = 0;
    uint64_t max_latency_ns      = 0;

    double avg_latency_us() const noexcept {
        return completed_reqs ? static_cast<double>(sum_latency_ns) / (1000.0 * static_cast<double>(completed_reqs)) : 0.0;
    }
};


// ============================================================================================
// Stage 6 Wave 6.2/6.3: Lossless Sparse Run Merging (HKV-inspired) & Shared T710 Queue Arbiter
// ============================================================================================
struct SparsePageReq {
    uint32_t page_id  = 0;  // 4 KiB-aligned logical page/block index in backing file
    uint32_t dst_slot = 0;  // Caller destination slot index (VRAM slot or gather scratch slot)
};

struct CoalescedRun {
    uint32_t start_page  = 0;  // First page_id read/written in this contiguous NVMe I/O
    uint32_t num_pages   = 0;  // Total pages transferred (includes bridged gap pages)
    uint32_t valid_pages = 0;  // Actual requested pages inside this run
    uint32_t gap_pages   = 0;  // Bridged non-requested pages (<= max_gap_pages per gap)
    uint32_t req_begin   = 0;  // Start index into sorted_reqs[]
    uint32_t req_count   = 0;  // Number of entries in sorted_reqs[] covered by this run
};

// Sorts `reqs` ascending by page_id, deduplicates identical (page_id, dst_slot) pairs, and merges
// adjacent pages — optionally bridging gaps <= `max_gap_pages` (default 1 page) while keeping each
// run <= `max_run_bytes` (default 512 KiB matching Crucial T710 max_sectors_kb). When
// `persisted_layer_mask` is non-null (length `persisted_len`), only gap pages with mask[p] != 0
// are bridged (preventing ext4 sparse-hole reads under strict HipFile P2P). 100% lossless.
static inline void coalesce_page_runs_into(
    std::vector<SparsePageReq>& sorted_reqs,
    std::vector<CoalescedRun>& runs,
    size_t page_bytes,
    uint32_t max_gap_pages = 1u,
    size_t max_run_bytes = 512u * 1024u,
    const uint8_t* persisted_layer_mask = nullptr,
    size_t persisted_len = 0u) {
    runs.clear();
    if (sorted_reqs.empty() || page_bytes == 0u) return;

    std::sort(sorted_reqs.begin(), sorted_reqs.end(), [](const SparsePageReq& a, const SparsePageReq& b) {
        if (a.page_id != b.page_id) return a.page_id < b.page_id;
        return a.dst_slot < b.dst_slot;
    });
    const uint32_t max_pages = static_cast<uint32_t>(std::max<size_t>(1u, max_run_bytes / page_bytes));
    const uint32_t n = static_cast<uint32_t>(sorted_reqs.size());

    uint32_t i = 0u;
    while (i < n) {
        CoalescedRun run{};
        run.start_page  = sorted_reqs[i].page_id;
        run.req_begin   = i;
        run.valid_pages = 1u;
        uint32_t end_page = run.start_page + 1u;  // exclusive
        uint32_t prev_page = run.start_page;
        uint32_t j = i + 1u;
        while (j < n) {
            const uint32_t pid = sorted_reqs[j].page_id;
            if (pid == prev_page) {
                ++j;
                continue;
            }
            const uint32_t gap = pid - end_page;
            const uint32_t new_span = (pid + 1u) - run.start_page;
            bool gap_ok = (gap <= max_gap_pages && new_span <= max_pages);
            if (gap_ok && gap > 0u && persisted_layer_mask != nullptr) {
                for (uint32_t gp = end_page; gp < pid; ++gp) {
                    if (static_cast<size_t>(gp) >= persisted_len || persisted_layer_mask[gp] == 0u) {
                        gap_ok = false;
                        break;
                    }
                }
            }
            if (gap_ok) {
                run.gap_pages += gap;
                run.valid_pages += 1u;
                end_page = pid + 1u;
                prev_page = pid;
                ++j;
            } else {
                break;
            }
        }
        run.num_pages = end_page - run.start_page;
        run.req_count = j - i;
        runs.push_back(run);
        i = j;
    }
}

static inline std::vector<CoalescedRun> coalesce_page_runs(
    std::vector<SparsePageReq>& sorted_reqs,
    size_t page_bytes,
    uint32_t max_gap_pages = 1u,
    size_t max_run_bytes = 512u * 1024u,
    const uint8_t* persisted_layer_mask = nullptr,
    size_t persisted_len = 0u) {
    std::vector<CoalescedRun> runs;
    coalesce_page_runs_into(sorted_reqs, runs, page_bytes, max_gap_pages, max_run_bytes,
                            persisted_layer_mask, persisted_len);
    return runs;
}

// ============================================================================================
// v0.3.0 NV-W1 ([N3] SSD-LLaMA + [N6] DualPath): Ascending LBA Sort & <= 2 MiB Run Merging
// ============================================================================================
static constexpr uint64_t kT4MaxMergeBytes = 2ULL << 20;  // 2 MiB max contiguous expert DMA merge

struct T4DmaItem {
    uint32_t orig_k        = 0u;  // Index into T4Ring::slot[orig_k] (preserved across LBA sort)
    int32_t  nvme_slot     = -1;
    uint64_t file_off      = 0u;  // 4 KiB-aligned offset in .gxnvme store
    uint32_t aligned_bytes = 0u;  // 4 KiB-aligned byte span of this expert
    uint64_t vram_off      = 0u;  // Target byte offset in MTYPE_UC VRAM buffer
};

struct T4LbaPlanStats {
    uint32_t n_runs          = 0u;
    uint32_t n_merged        = 0u;  // Number of expert-to-expert merges performed
    uint64_t total_bytes     = 0u;
};

// Zero-heap LBA-sorted DMA planner for Tier-4 experts:
//   1. Sorts `items[0..n_items-1]` ascending by `(file_off, orig_k)`.
//   2. If `pack_vram_contiguous` is true, assigns tightly packed 4 KiB-aligned `vram_off` starting
//      at 0 in sorted order (so disk-adjacent experts are also VRAM-adjacent). Otherwise uses each
//      item's pre-bound `vram_off` (e.g. NV-W2 retained cache / ephemeral scratch slots).
//   3. Writes `out_slot_vram_offs[item.orig_k] = item.vram_off` (when `out_slot_vram_offs != nullptr`
//      and `item.orig_k < slot_vram_cap`) so `T4Ring::slot[orig_k]` mapping is strictly preserved.
//   4. Merges consecutive items into a single contiguous `CoalescedRun` iff disk offsets are
//      contiguous (`file_off == run_foff + run_bytes`), VRAM offsets are contiguous
//      (`vram_off == run_voff + run_bytes`), and `run_bytes + aligned_bytes <= max_merge_bytes`.
static inline T4LbaPlanStats plan_t4_lba_runs(
    T4DmaItem* items, uint32_t n_items,
    bool pack_vram_contiguous, uint64_t max_merge_bytes,
    CoalescedRun* out_runs, int64_t* out_dev_offs, uint32_t max_runs,
    uint64_t* out_slot_vram_offs = nullptr, uint32_t slot_vram_cap = 0u) noexcept {
    T4LbaPlanStats st{};
    if (!items || n_items == 0u || !out_runs || !out_dev_offs || max_runs == 0u) return st;

    std::sort(items, items + n_items, [](const T4DmaItem& a, const T4DmaItem& b) {
        if (a.file_off != b.file_off) return a.file_off < b.file_off;
        return a.orig_k < b.orig_k;
    });

    if (pack_vram_contiguous) {
        uint64_t cur_voff = 0u;
        for (uint32_t i = 0u; i < n_items; ++i) {
            items[i].vram_off = cur_voff;
            cur_voff += static_cast<uint64_t>(items[i].aligned_bytes);
        }
    }

    if (out_slot_vram_offs) {
        for (uint32_t i = 0u; i < n_items; ++i) {
            if (items[i].orig_k < slot_vram_cap) {
                out_slot_vram_offs[items[i].orig_k] = items[i].vram_off;
            }
        }
    }

    uint32_t i = 0u;
    while (i < n_items && st.n_runs < max_runs) {
        const uint64_t run_foff = items[i].file_off;
        const uint64_t run_voff = items[i].vram_off;
        uint64_t run_bytes = static_cast<uint64_t>(items[i].aligned_bytes);
        const uint32_t req_begin = i;
        uint32_t req_count = 1u;
        while (i + 1u < n_items) {
            const T4DmaItem& nxt = items[i + 1u];
            const uint64_t nxt_bytes = static_cast<uint64_t>(nxt.aligned_bytes);
            if (nxt.file_off == run_foff + run_bytes &&
                nxt.vram_off == run_voff + run_bytes &&
                run_bytes + nxt_bytes <= max_merge_bytes) {
                run_bytes += nxt_bytes;
                ++req_count;
                ++st.n_merged;
                ++i;
            } else {
                break;
            }
        }
        CoalescedRun r{};
        r.start_page  = static_cast<uint32_t>(run_foff / kAlignBytes);
        r.num_pages   = static_cast<uint32_t>(run_bytes / kAlignBytes);
        r.valid_pages = r.num_pages;
        r.gap_pages   = 0u;
        r.req_begin   = req_begin;
        r.req_count   = req_count;
        out_runs[st.n_runs]     = r;
        out_dev_offs[st.n_runs] = static_cast<int64_t>(run_voff);
        st.total_bytes += run_bytes;
        ++st.n_runs;
        ++i;
    }
    return st;
}

// Thread-safe shared Crucial T710 queue-credit arbiter coordinating Tier-3 NVMe KV & Tier-4 MoE.
struct NvmeIoArbiter {
    std::atomic<uint32_t> kv_inflight{0};
    std::atomic<uint32_t> moe_inflight{0};
    std::atomic<uint64_t> kv_bytes_total{0};
    std::atomic<uint64_t> moe_bytes_total{0};
    std::atomic<uint32_t> kv_pressure_milli{0};  // 0..850 (0.000 .. 0.850)

    void begin_kv(uint32_t ops) noexcept {
        const uint32_t k = kv_inflight.fetch_add(ops, std::memory_order_acq_rel) + ops;
        const uint32_t m = moe_inflight.load(std::memory_order_acquire);
        update_pressure(k, m);
    }
    void end_kv(uint32_t ops, uint64_t bytes) noexcept {
        kv_bytes_total.fetch_add(bytes, std::memory_order_relaxed);
        const uint32_t prev = kv_inflight.fetch_sub(ops, std::memory_order_acq_rel);
        const uint32_t k = (prev >= ops) ? (prev - ops) : 0u;
        const uint32_t m = moe_inflight.load(std::memory_order_acquire);
        update_pressure(k, m);
    }
    void begin_moe(uint32_t ops) noexcept {
        const uint32_t m = moe_inflight.fetch_add(ops, std::memory_order_acq_rel) + ops;
        const uint32_t k = kv_inflight.load(std::memory_order_acquire);
        update_pressure(k, m);
    }
    void end_moe(uint32_t ops, uint64_t bytes) noexcept {
        moe_bytes_total.fetch_add(bytes, std::memory_order_relaxed);
        const uint32_t prev = moe_inflight.fetch_sub(ops, std::memory_order_acq_rel);
        const uint32_t m = (prev >= ops) ? (prev - ops) : 0u;
        const uint32_t k = kv_inflight.load(std::memory_order_acquire);
        update_pressure(k, m);
    }
    double kv_bw_share() const noexcept {
        return static_cast<double>(kv_pressure_milli.load(std::memory_order_acquire)) * 0.001;
    }

private:
    void update_pressure(uint32_t k, uint32_t m) noexcept {
        uint32_t share = 0u;
        if (k > 0u) {
            const uint32_t denom = k + m + 4u;
            share = std::min<uint32_t>(850u, (k * 1000u) / denom);
        }
        kv_pressure_milli.store(share, std::memory_order_release);
    }
};

static inline NvmeIoArbiter& shared_nvme_arbiter() {
    static NvmeIoArbiter inst;
    return inst;
}

class INvmeExpertTransport {
public:
    virtual ~INvmeExpertTransport() = default;

    // Bind an already-opened O_DIRECT file descriptor (caller retains fd ownership).
    virtual bool open_store(int fd, size_t file_size, std::string& err_out) = 0;

    // Submit up to n_reqs asynchronous reads. Returns count submitted [0..n_reqs], or -1 on fatal error.
    // Returning < n_reqs indicates ring/slot backpressure (caller should poll_completions and retry).
    virtual int submit_batch(const NvmeReadReq* reqs, int n_reqs, int& err_out) = 0;

    // Harvest completed expert reads.
    // min_wait == 0: non-blocking poll; min_wait > 0: waits until >= min_wait experts finish or error.
    // Returns number of completions written to out[0..max_out-1], or -1 on fatal error.
    virtual int poll_completions(NvmeReadCompletion* out, int max_out, int min_wait, int& err_out) = 0;

    // Release a bounce slot returned in NvmeReadCompletion::slot_idx (no-op for slot_idx < 0).
    virtual void release_slot(int slot_idx) = 0;

    virtual int            inflight_count() const = 0;
    virtual TransportCaps  caps() const = 0;
    virtual TransportStats stats() const = 0;
    virtual void           shutdown() = 0;
};

#if !defined(__HIP_DEVICE_COMPILE__) && defined(__linux__)

static inline uint64_t mono_now_ns() noexcept {
    struct timespec ts{};
    ::clock_gettime(CLOCK_MONOTONIC_RAW, &ts);
    return static_cast<uint64_t>(ts.tv_sec) * 1000000000ULL + static_cast<uint64_t>(ts.tv_nsec);
}

// ============================================================================================
// Dynamic Whole-Disk OS-Drive & O_DIRECT Guard (Mirrors gxt3::kv_dir_is_safe in kv_tier3_pager.hpp)
// ============================================================================================
static inline std::string resolve_block_node(dev_t dev) {
    const unsigned maj = major(dev);
    const unsigned min = minor(dev);
    if (maj == 0u) return "";
    char sys_path[128];
    std::snprintf(sys_path, sizeof(sys_path), "/sys/dev/block/%u:%u", maj, min);
    char resolved[PATH_MAX];
    if (::realpath(sys_path, resolved) != nullptr) return std::string(resolved);
    return "";
}

static inline std::string resolve_block_disk_sys(const std::string& sys_node, int depth = 0) {
    if (sys_node.empty() || depth > 8) return sys_node;
    char resolved[PATH_MAX];
    std::string cur = sys_node;
    if (::realpath(cur.c_str(), resolved) != nullptr) cur = resolved;
    struct stat st{};
    const std::string part_file = cur + "/partition";
    if (::stat(part_file.c_str(), &st) == 0) {
        const std::string parent = cur + "/..";
        if (::realpath(parent.c_str(), resolved) != nullptr) cur = resolved;
    }
    const std::string slaves_dir = cur + "/slaves";
    if (DIR* dp = ::opendir(slaves_dir.c_str())) {
        std::string first_slave;
        int nslaves = 0;
        while (struct dirent* de = ::readdir(dp)) {
            if (de->d_name[0] == '.') continue;
            ++nslaves;
            if (nslaves == 1) first_slave = slaves_dir + "/" + de->d_name;
        }
        ::closedir(dp);
        if (nslaves == 1 && !first_slave.empty()) {
            if (::realpath(first_slave.c_str(), resolved) != nullptr) {
                return resolve_block_disk_sys(resolved, depth + 1);
            }
        }
    }
    return cur;
}

static inline std::string resolve_block_disk(dev_t dev) {
    const unsigned maj = major(dev);
    const unsigned min = minor(dev);
    if (maj == 0u) return "";
    char sys_path[128];
    std::snprintf(sys_path, sizeof(sys_path), "/sys/dev/block/%u:%u", maj, min);
    return resolve_block_disk_sys(sys_path, 0);
}

static inline bool is_forbidden_fs_magic(unsigned long ft, bool allow_tmp_selftest,
                                         std::string& fs_name) {
    if (ft == 0x5346544eUL) { fs_name = "NTFS"; return true; }
    if (ft == 0x7366746eUL) { fs_name = "NTFS3"; return true; }
    if (ft == 0x65735546UL) { fs_name = "FUSE/NTFS"; return true; }
    if (ft == 0x4d44UL)     { fs_name = "VFAT/FAT32"; return true; }
    if (!allow_tmp_selftest) {
        // Linux 7.0 allows O_TMPFILE|O_DIRECT on tmpfs; reject explicitly (GUARDRAILS §3.16).
        if (ft == 0x01021994UL) { fs_name = "TMPFS"; return true; }
        if (ft == 0x858458f6UL) { fs_name = "RAMFS"; return true; }
    }
    return false;
}

static inline bool has_dotdot_segment(const std::string& p) {
    size_t i = 0;
    while (i < p.size()) {
        while (i < p.size() && p[i] == '/') ++i;
        size_t j = i;
        while (j < p.size() && p[j] != '/') ++j;
        if (j - i == 2u && p[i] == '.' && p[i + 1u] == '.') return true;
        i = j;
    }
    return false;
}

static inline bool nvme_dev_policy_check(
    dev_t cur_dev, const std::string& cur_node, const std::string& cur_disk,
    dev_t root_dev, const std::string& root_node, const std::string& root_disk,
    bool has_boot, dev_t boot_dev, const std::string& boot_node, const std::string& boot_disk,
    bool has_efi, dev_t efi_dev, const std::string& efi_node, const std::string& efi_disk,
    bool is_tmp_test, const std::string& label, std::string& err) {
    if (has_efi && (cur_dev == efi_dev ||
                    (!efi_node.empty() && !cur_node.empty() && cur_node == efi_node) ||
                    (!efi_disk.empty() && !cur_disk.empty() && cur_disk == efi_disk))) {
        err = "refusing to place NVMe expert store on /boot/efi OS drive (" +
              (!cur_disk.empty() ? cur_disk : label) + ")";
        return false;
    }
    if (!is_tmp_test) {
        if (cur_dev == root_dev ||
            (!root_node.empty() && !cur_node.empty() && cur_node == root_node) ||
            (!root_disk.empty() && !cur_disk.empty() && cur_disk == root_disk)) {
            err = "refusing to place NVMe expert store on OS root whole-disk (" +
                  (!cur_disk.empty() ? cur_disk : label) + ")";
            return false;
        }
        if (has_boot && (cur_dev == boot_dev ||
                         (!boot_node.empty() && !cur_node.empty() && cur_node == boot_node) ||
                         (!boot_disk.empty() && !cur_disk.empty() && cur_disk == boot_disk))) {
            err = "refusing to place NVMe expert store on /boot whole-disk (" +
                  (!cur_disk.empty() ? cur_disk : label) + ")";
            return false;
        }
    }
    return true;
}

static inline std::string find_existing_ancestor(const std::string& dir) {
    std::string cur = dir;
    if (!cur.empty() && cur[0] != '/') {
        char cwd[PATH_MAX];
        if (::getcwd(cwd, sizeof(cwd)) != nullptr) cur = std::string(cwd) + "/" + cur;
    }
    while (cur.size() > 1u && cur.back() == '/') cur.pop_back();
    struct stat st{};
    while (!cur.empty() && ::stat(cur.c_str(), &st) != 0) {
        const size_t sl = cur.rfind('/');
        if (sl == std::string::npos) { cur = "."; break; }
        if (sl == 0u) { cur = "/"; break; }
        cur.resize(sl);
    }
    return cur.empty() ? std::string("/") : cur;
}

static inline bool mkdir_p(const std::string& dir) {
    if (dir.empty()) return false;
    std::string cur;
    size_t i = 0;
    if (dir[0] == '/') { cur = "/"; i = 1; }
    while (i < dir.size()) {
        size_t j = dir.find('/', i);
        if (j == std::string::npos) j = dir.size();
        if (j > i) {
            if (!cur.empty() && cur.back() != '/') cur.push_back('/');
            cur.append(dir, i, j - i);
            if (::mkdir(cur.c_str(), 0755) != 0 && errno != EEXIST) return false;
        }
        i = j + 1u;
    }
    struct stat st{};
    return ::stat(dir.c_str(), &st) == 0 && S_ISDIR(st.st_mode);
}

static inline bool probe_odirect_dir(const std::string& dir, std::string& err_out) {
    void* buf = nullptr;
    if (::posix_memalign(&buf, kAlignBytes, kAlignBytes) != 0 || !buf) {
        err_out = "posix_memalign(4096) failed during O_DIRECT probe";
        return false;
    }
    std::memset(buf, 0xA5, kAlignBytes);
    int fd = -1;
    std::string tmp_path;
#ifdef O_TMPFILE
    fd = ::open(dir.c_str(), O_TMPFILE | O_RDWR | O_DIRECT | O_CLOEXEC, 0600);
#endif
    if (fd < 0 && (errno == EOPNOTSUPP || errno == EINVAL || errno == EISDIR)) {
        tmp_path = dir + "/.gx_odirect_probe_" + std::to_string(::getpid());
        fd = ::open(tmp_path.c_str(), O_RDWR | O_CREAT | O_EXCL | O_DIRECT | O_CLOEXEC, 0600);
    }
    if (fd < 0) {
        err_out = "O_DIRECT open failed on " + dir + ": " + std::strerror(errno);
        std::free(buf);
        return false;
    }
    const ssize_t nw = ::pwrite(fd, buf, kAlignBytes, 0);
    const int werr = errno;
    ::close(fd);
    if (!tmp_path.empty()) ::unlink(tmp_path.c_str());
    std::free(buf);
    if (nw != static_cast<ssize_t>(kAlignBytes)) {
        err_out = "O_DIRECT 4 KiB pwrite failed on " + dir + ": " +
                  std::strerror(nw < 0 ? werr : EIO);
        return false;
    }
    return true;
}

// Mirrors gxt3::kv_dir_is_safe() with whole-disk OS-drive guard + tmpfs/NTFS rejection + O_DIRECT check.
static inline bool nvme_dir_is_safe(const std::string& dir, bool allow_tmp_selftest,
                                    std::string& err, bool create_dir = true,
                                    bool verify_odirect = true,
                                    uint64_t min_free_bytes = (4ULL << 30)) {
    if (dir.empty()) { err = "empty directory"; return false; }
    if (has_dotdot_segment(dir)) {
        err = "refusing to place NVMe expert store on path containing '..' (" + dir + ")";
        return false;
    }
    const bool is_tmp_test =
        allow_tmp_selftest &&
        (dir.rfind("/tmp/gxnvme_selftest", 0) == 0 || dir.rfind("/tmp/cg_", 0) == 0);

    struct stat st_root{};
    if (::stat("/", &st_root) != 0) { err = "stat('/') failed"; return false; }
    const std::string root_node = resolve_block_node(st_root.st_dev);
    const std::string root_disk = resolve_block_disk(st_root.st_dev);

    struct stat st_boot{};
    const bool has_boot = (::stat("/boot", &st_boot) == 0 && major(st_boot.st_dev) != 0u);
    const std::string boot_node = has_boot ? resolve_block_node(st_boot.st_dev) : std::string();
    const std::string boot_disk = has_boot ? resolve_block_disk(st_boot.st_dev) : std::string();

    struct stat st_efi{};
    const bool has_efi = (::stat("/boot/efi", &st_efi) == 0 && major(st_efi.st_dev) != 0u);
    const std::string efi_node = has_efi ? resolve_block_node(st_efi.st_dev) : std::string();
    const std::string efi_disk = has_efi ? resolve_block_disk(st_efi.st_dev) : std::string();

    auto check_dev = [&](const struct stat& st_cur, const std::string& label) -> bool {
        struct statfs sf{};
        if (::statfs(label.c_str(), &sf) == 0) {
            std::string bad_fs;
            if (is_forbidden_fs_magic(static_cast<unsigned long>(sf.f_type), is_tmp_test, bad_fs)) {
                err = "refusing to place NVMe expert store on " + bad_fs + " filesystem (" + label + ")";
                return false;
            }
        }
        const std::string cur_disk = resolve_block_disk(st_cur.st_dev);
        const std::string cur_node = resolve_block_node(st_cur.st_dev);
        return nvme_dev_policy_check(st_cur.st_dev, cur_node, cur_disk,
                                     st_root.st_dev, root_node, root_disk,
                                     has_boot, st_boot.st_dev, boot_node, boot_disk,
                                     has_efi, st_efi.st_dev, efi_node, efi_disk,
                                     is_tmp_test, label, err);
    };

    const std::string anc = find_existing_ancestor(dir);
    struct stat st_anc{};
    if (::stat(anc.c_str(), &st_anc) != 0) {
        err = "stat('" + anc + "') failed";
        return false;
    }
    if (!check_dev(st_anc, anc)) return false;

    const std::string* vfs_path = &anc;
    if (create_dir) {
        if (!mkdir_p(dir)) {
            err = "mkdir_p failed: " + std::string(std::strerror(errno));
            return false;
        }
        struct stat st_dir{};
        if (::stat(dir.c_str(), &st_dir) != 0) {
            err = "stat('" + dir + "') failed";
            return false;
        }
        if (!check_dev(st_dir, dir)) return false;
        vfs_path = &dir;
    }

    struct statvfs sv{};
    if (::statvfs(vfs_path->c_str(), &sv) != 0) { err = "statvfs failed"; return false; }
    const uint64_t free_bytes = static_cast<uint64_t>(sv.f_bavail) * static_cast<uint64_t>(sv.f_frsize);
    const uint64_t req_bytes = is_tmp_test ? std::min<uint64_t>(min_free_bytes, 64ULL << 20) : min_free_bytes;
    if (free_bytes < req_bytes) {
        err = "insufficient free space on " + dir + " (" +
              std::to_string(free_bytes >> 20) + " MiB free < " +
              std::to_string(req_bytes >> 20) + " MiB required)";
        return false;
    }
    if (verify_odirect && !is_tmp_test) {
        if (!probe_odirect_dir(*vfs_path, err)) return false;
    }
    return true;
}

static inline bool pwrite_all(int fd, const void* buf, size_t n, uint64_t off, int& err_out) {
    const uint8_t* p = static_cast<const uint8_t*>(buf);
    size_t done = 0;
    while (done < n) {
        const ssize_t w = ::pwrite(fd, p + done, n - done, static_cast<off_t>(off + done));
        if (w < 0) {
            if (errno == EINTR) continue;
            err_out = errno ? errno : EIO;
            return false;
        }
        if (w == 0) { err_out = ENOSPC; return false; }
        done += static_cast<size_t>(w);
    }
    return true;
}

static inline bool pread_all(int fd, void* buf, size_t n, uint64_t off, int& err_out) {
    uint8_t* p = static_cast<uint8_t*>(buf);
    size_t done = 0;
    while (done < n) {
        const ssize_t r = ::pread(fd, p + done, n - done, static_cast<off_t>(off + done));
        if (r < 0) {
            if (errno == EINTR) continue;
            err_out = errno ? errno : EIO;
            return false;
        }
        if (r == 0) { err_out = EIO; return false; }
        done += static_cast<size_t>(r);
    }
    return true;
}

// ============================================================================================
// Store Builder (Offline/Startup Packing) & Read-Only Flat Store Index
// ============================================================================================
struct ExpertWriteSpec {
    uint32_t    layer     = 0;
    uint32_t    local_exp = 0;
    const void* gate_raw  = nullptr;
    uint32_t    gate_bytes = 0;
    uint32_t    gate_type  = 0;
    uint32_t    gate_rb    = 0;
    const void* up_raw    = nullptr;
    uint32_t    up_bytes   = 0;
    uint32_t    up_type    = 0;
    uint32_t    up_rb      = 0;
    const void* down_raw  = nullptr;
    uint32_t    down_bytes = 0;
    uint32_t    down_type  = 0;
    uint32_t    down_rb    = 0;
};

struct NvmeStoreModelMeta {
    uint32_t    rank      = 0;
    uint32_t    n_layers  = 0;
    uint32_t    n_loc_exp = 0;
    uint32_t    embd      = 0;
    uint32_t    moe_inter = 0;
    uint32_t    top_k     = 0;
    std::string model_tag;
};

class NvmeExpertStoreWriter {
public:
    static bool write_store(const std::string& dir, const std::string& filename,
                            const NvmeStoreModelMeta& meta,
                            const std::vector<ExpertWriteSpec>& experts,
                            bool compute_crc, bool allow_tmp_selftest,
                            std::string& err_out,
                            std::vector<NvmeExpertDesc>* out_descs = nullptr) {
        if (!nvme_dir_is_safe(dir, allow_tmp_selftest, err_out, /*create_dir=*/true,
                              /*verify_odirect=*/!allow_tmp_selftest)) {
            return false;
        }
        if (filename.empty() || filename.find('/') != std::string::npos || has_dotdot_segment(filename)) {
            err_out = "invalid store filename: " + filename;
            return false;
        }
        const size_t n_exp = experts.size();
        const uint64_t table_offset = kAlignBytes;
        const uint64_t table_bytes = static_cast<uint64_t>(n_exp) * sizeof(NvmeExpertDesc);
        const uint64_t payload_offset = align_up_u64(table_offset + table_bytes, kAlignBytes);

        std::vector<NvmeExpertDesc> descs(n_exp);
        uint64_t cur_off = payload_offset;
        uint32_t max_aligned = 0u;
        for (size_t i = 0; i < n_exp; ++i) {
            const ExpertWriteSpec& s = experts[i];
            if (!s.gate_raw || !s.up_raw || !s.down_raw ||
                s.gate_bytes == 0u || s.up_bytes == 0u || s.down_bytes == 0u) {
                err_out = "invalid null/empty expert payload at index " + std::to_string(i);
                return false;
            }
            NvmeExpertDesc d{};
            d.layer      = s.layer;
            d.local_exp  = s.local_exp;
            d.file_off   = cur_off;
            d.gate_off   = 0u;
            d.gate_bytes = s.gate_bytes;
            d.gate_type  = s.gate_type;
            d.gate_rb    = s.gate_rb;
            d.up_off     = static_cast<uint32_t>(align_up(d.gate_off + d.gate_bytes, kSubAlignBytes));
            d.up_bytes   = s.up_bytes;
            d.up_type    = s.up_type;
            d.up_rb      = s.up_rb;
            d.down_off   = static_cast<uint32_t>(align_up(d.up_off + d.up_bytes, kSubAlignBytes));
            d.down_bytes = s.down_bytes;
            d.down_type  = s.down_type;
            d.down_rb    = s.down_rb;
            d.payload_bytes = d.down_off + d.down_bytes;
            d.aligned_bytes = static_cast<uint32_t>(align_up(d.payload_bytes, kAlignBytes));
            d.flags = kExpFlagPadded64 | (compute_crc ? kExpFlagCrcValid : 0u);
            cur_off += d.aligned_bytes;
            if (d.aligned_bytes > max_aligned) max_aligned = d.aligned_bytes;
            descs[i] = d;
        }

        const std::string final_path = dir + "/" + filename;
        const std::string tmp_path = final_path + ".tmp." + std::to_string(::getpid());
        int fd = ::open(tmp_path.c_str(), O_RDWR | O_CREAT | O_TRUNC | O_CLOEXEC, 0644);
        if (fd < 0) {
            err_out = "open(" + tmp_path + ") failed: " + std::strerror(errno);
            return false;
        }

        std::vector<uint8_t> rec_buf(max_aligned > 0u ? max_aligned : kAlignBytes, 0u);
        int io_err = 0;
        for (size_t i = 0; i < n_exp; ++i) {
            const ExpertWriteSpec& s = experts[i];
            NvmeExpertDesc& d = descs[i];
            std::memset(rec_buf.data(), 0, d.aligned_bytes);
            std::memcpy(rec_buf.data() + d.gate_off, s.gate_raw, s.gate_bytes);
            std::memcpy(rec_buf.data() + d.up_off,   s.up_raw,   s.up_bytes);
            std::memcpy(rec_buf.data() + d.down_off, s.down_raw, s.down_bytes);
            if (compute_crc) {
                d.crc32 = crc32_ieee(rec_buf.data(), d.payload_bytes);
            }
            if (!pwrite_all(fd, rec_buf.data(), d.aligned_bytes, d.file_off, io_err)) {
                ::close(fd);
                ::unlink(tmp_path.c_str());
                err_out = "pwrite expert payload failed: " + std::string(std::strerror(io_err));
                return false;
            }
        }

        // Write descriptor table (padded to payload_offset).
        const size_t padded_table_bytes = static_cast<size_t>(payload_offset - table_offset);
        if (padded_table_bytes > 0u) {
            std::vector<uint8_t> tbuf(padded_table_bytes, 0u);
            if (table_bytes > 0u) std::memcpy(tbuf.data(), descs.data(), static_cast<size_t>(table_bytes));
            if (!pwrite_all(fd, tbuf.data(), padded_table_bytes, table_offset, io_err)) {
                ::close(fd);
                ::unlink(tmp_path.c_str());
                err_out = "pwrite descriptor table failed: " + std::string(std::strerror(io_err));
                return false;
            }
        }

        NvmeStoreHeader hdr{};
        hdr.magic                    = kStoreMagic;
        hdr.version                  = kStoreVersion;
        hdr.flags                    = compute_crc ? kExpFlagCrcValid : 0u;
        hdr.rank                     = meta.rank;
        hdr.n_layers                 = meta.n_layers;
        hdr.n_loc_exp                = meta.n_loc_exp;
        hdr.embd                     = meta.embd;
        hdr.moe_inter                = meta.moe_inter;
        hdr.top_k                    = meta.top_k;
        hdr.n_experts                = static_cast<uint32_t>(n_exp);
        hdr.max_expert_aligned_bytes = max_aligned;
        hdr.table_offset             = table_offset;
        hdr.table_bytes              = table_bytes;
        hdr.payload_offset           = payload_offset;
        hdr.total_file_bytes         = cur_off;
        std::snprintf(hdr.model_tag, sizeof(hdr.model_tag), "%s", meta.model_tag.c_str());
        hdr.header_crc32 = crc32_ieee(&hdr, offsetof(NvmeStoreHeader, header_crc32));

        if (!pwrite_all(fd, &hdr, sizeof(hdr), 0u, io_err) || ::fsync(fd) != 0) {
            const int e = io_err ? io_err : errno;
            ::close(fd);
            ::unlink(tmp_path.c_str());
            err_out = "header write/fsync failed: " + std::string(std::strerror(e));
            return false;
        }
        (void)::posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
        ::close(fd);
        if (::rename(tmp_path.c_str(), final_path.c_str()) != 0) {
            err_out = "atomic rename failed: " + std::string(std::strerror(errno));
            ::unlink(tmp_path.c_str());
            return false;
        }
        if (out_descs) *out_descs = std::move(descs);
        return true;
    }
};

class NvmeExpertStore {
public:
    NvmeExpertStore() = default;
    ~NvmeExpertStore() { close(); }

    NvmeExpertStore(const NvmeExpertStore&) = delete;
    NvmeExpertStore& operator=(const NvmeExpertStore&) = delete;

    bool open(const std::string& path, bool require_odirect, std::string& err_out) {
        close();
        int flags = O_RDONLY | O_CLOEXEC | O_DIRECT;
        fd_ = ::open(path.c_str(), flags);
        odirect_ = (fd_ >= 0);
        if (fd_ < 0 && !require_odirect) {
            fd_ = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
            odirect_ = false;
        }
        if (fd_ < 0) {
            err_out = "open(" + path + ") failed: " + std::strerror(errno);
            return false;
        }

        struct stat st{};
        if (::fstat(fd_, &st) != 0 || st.st_size < static_cast<off_t>(kAlignBytes)) {
            err_out = "invalid/truncated NVMe expert store file: " + path;
            close();
            return false;
        }
        file_size_ = static_cast<size_t>(st.st_size);

        // Aligned header read (O_DIRECT safe).
        void* hbuf = nullptr;
        if (::posix_memalign(&hbuf, kAlignBytes, kAlignBytes) != 0 || !hbuf) {
            err_out = "posix_memalign failed for header read";
            close();
            return false;
        }
        int io_err = 0;
        const bool ok_hdr = pread_all(fd_, hbuf, kAlignBytes, 0u, io_err);
        if (ok_hdr) std::memcpy(&hdr_, hbuf, sizeof(hdr_));
        std::free(hbuf);
        if (!ok_hdr) {
            err_out = "failed reading store header: " + std::string(std::strerror(io_err));
            close();
            return false;
        }
        if (hdr_.magic != kStoreMagic || hdr_.version != kStoreVersion) {
            err_out = "NVMe expert store magic/version mismatch";
            close();
            return false;
        }
        const uint32_t calc_crc = crc32_ieee(&hdr_, offsetof(NvmeStoreHeader, header_crc32));
        if (calc_crc != hdr_.header_crc32) {
            err_out = "NVMe expert store header CRC32 mismatch";
            close();
            return false;
        }
        if (hdr_.total_file_bytes > file_size_ ||
            (hdr_.table_offset % kAlignBytes) != 0u ||
            (hdr_.payload_offset % kAlignBytes) != 0u ||
            hdr_.payload_offset < hdr_.table_offset + hdr_.table_bytes) {
            err_out = "NVMe expert store layout bounds invalid";
            close();
            return false;
        }

        const size_t t_aligned = static_cast<size_t>(hdr_.payload_offset - hdr_.table_offset);
        descs_.resize(hdr_.n_experts);
        if (hdr_.n_experts > 0u) {
            void* tbuf = nullptr;
            if (::posix_memalign(&tbuf, kAlignBytes, t_aligned) != 0 || !tbuf) {
                err_out = "posix_memalign failed for descriptor table";
                close();
                return false;
            }
            const bool ok_tbl = pread_all(fd_, tbuf, t_aligned, hdr_.table_offset, io_err);
            if (ok_tbl) {
                std::memcpy(descs_.data(), tbuf, static_cast<size_t>(hdr_.table_bytes));
            }
            std::free(tbuf);
            if (!ok_tbl) {
                err_out = "failed reading descriptor table: " + std::string(std::strerror(io_err));
                close();
                return false;
            }
        }

        const size_t lut_sz = static_cast<size_t>(hdr_.n_layers) * static_cast<size_t>(hdr_.n_loc_exp);
        lut_.assign(lut_sz, -1);
        for (size_t i = 0; i < descs_.size(); ++i) {
            const NvmeExpertDesc& d = descs_[i];
            if ((d.file_off % kAlignBytes) != 0u || (d.aligned_bytes % kAlignBytes) != 0u ||
                d.file_off + d.aligned_bytes > file_size_ ||
                d.layer >= hdr_.n_layers || d.local_exp >= hdr_.n_loc_exp) {
                err_out = "corrupt NvmeExpertDesc at index " + std::to_string(i);
                close();
                return false;
            }
            lut_[static_cast<size_t>(d.layer) * hdr_.n_loc_exp + d.local_exp] = static_cast<int32_t>(i);
        }
        path_ = path;
        return true;
    }

    void close() {
        if (fd_ >= 0) { ::close(fd_); fd_ = -1; }
        descs_.clear();
        lut_.clear();
        file_size_ = 0;
        odirect_ = false;
        std::memset(&hdr_, 0, sizeof(hdr_));
    }

    inline int  fd() const noexcept { return fd_; }
    inline bool is_open() const noexcept { return fd_ >= 0; }
    inline bool is_odirect() const noexcept { return odirect_; }
    inline size_t file_size() const noexcept { return file_size_; }
    inline const NvmeStoreHeader& header() const noexcept { return hdr_; }
    inline uint32_t max_aligned_bytes() const noexcept { return hdr_.max_expert_aligned_bytes; }
    inline size_t num_experts() const noexcept { return descs_.size(); }

    inline int32_t find_slot(uint32_t layer, uint32_t local_exp) const noexcept {
        if (layer >= hdr_.n_layers || local_exp >= hdr_.n_loc_exp) return -1;
        return lut_[static_cast<size_t>(layer) * hdr_.n_loc_exp + local_exp];
    }

    inline const NvmeExpertDesc* desc_at(int32_t slot) const noexcept {
        if (slot < 0 || static_cast<size_t>(slot) >= descs_.size()) return nullptr;
        return &descs_[static_cast<size_t>(slot)];
    }

    inline const NvmeExpertDesc* find(uint32_t layer, uint32_t local_exp) const noexcept {
        return desc_at(find_slot(layer, local_exp));
    }

    inline NvmeReadReq make_read_req(int32_t desc_slot, uint64_t req_id, uint64_t user_tag,
                                     int32_t gpu_rank = 0, void* dst_vram = nullptr,
                                     int64_t dst_vram_off = 0) const noexcept {
        NvmeReadReq r{};
        const NvmeExpertDesc* d = desc_at(desc_slot);
        if (!d) return r;
        r.req_id        = req_id;
        r.user_tag      = user_tag;
        r.file_off      = d->file_off;
        r.aligned_bytes = d->aligned_bytes;
        r.payload_bytes = d->payload_bytes;
        r.layer         = d->layer;
        r.local_exp     = d->local_exp;
        r.gpu_rank      = gpu_rank;
        r.dst_vram      = dst_vram;
        r.dst_vram_off  = dst_vram_off;
        return r;
    }

private:
    int                         fd_ = -1;
    bool                        odirect_ = false;
    size_t                      file_size_ = 0;
    std::string                 path_;
    NvmeStoreHeader             hdr_{};
    std::vector<NvmeExpertDesc> descs_;
    std::vector<int32_t>        lut_;
};

// ============================================================================================
// Backend A: IoUringBounceTransport (Full Working Production Baseline)
// ============================================================================================
// - Raw-syscall Linux io_uring (zero liburing link dep).
// - Plain anonymous-RAM 4 KiB-aligned bounce ring via mmap(MAP_PRIVATE|MAP_ANONYMOUS)
//   (NEVER hipHostMalloc per GUARDRAILS §1.9; 0 TTM pin budget consumed).
// - Registers 1 iovec per slot with IORING_REGISTER_BUFFERS (stays well under Linux's 1 GiB
//   per-iovec ceiling even for multi-GiB rings) -> IORING_OP_READ_FIXED.
// - Optional IORING_SETUP_SQPOLL with graceful fallback on EPERM + IORING_SQ_NEED_WAKEUP.
// - Splits multi-MB expert reads into `chunk_bytes` (default 512 KiB matching Crucial T710
//   `nvme0n1/queue/max_sectors_kb = 512`) so multiple experts saturate NVMe QD=16..32 while
//   completing individually the instant their last chunk lands.

struct IoUringBounceConfig {
    uint32_t sq_entries           = 256u;              // Power of 2 (>= 32)
    uint32_t num_slots            = 32u;               // Bounce slots (<= 1024 iovecs)
    size_t   slot_bytes           = 8ULL << 20;        // 4 KiB-aligned bytes per slot (e.g. 8-32 MiB)
    uint32_t chunk_bytes          = 512u * 1024u;      // Matches nvme0n1 max_sectors_kb=512
    bool     enable_sqpoll        = false;             // Opt-in IORING_SETUP_SQPOLL
    uint32_t sqpoll_idle_ms       = 2000u;
    bool     sqpoll_pin_cpu       = false;
    uint32_t sqpoll_cpu           = 0u;                // Pin SQPOLL thread to Core 0 w/ nohz_full=1-7
    bool     use_madv_hugepage    = true;
    bool     register_buffers     = true;
    bool     allow_pread_fallback = true;
};

class IoUringBounceTransport final : public INvmeExpertTransport {
public:
    explicit IoUringBounceTransport(const IoUringBounceConfig& cfg = IoUringBounceConfig{})
        : cfg_(cfg) {}

    ~IoUringBounceTransport() override { shutdown(); }

    IoUringBounceTransport(const IoUringBounceTransport&) = delete;
    IoUringBounceTransport& operator=(const IoUringBounceTransport&) = delete;

    bool open_store(int fd, size_t file_size, std::string& err_out) override {
        shutdown();
        if (fd < 0 || file_size == 0u) {
            err_out = "IoUringBounceTransport::open_store invalid fd/file_size";
            return false;
        }
        fd_ = fd;
        file_size_ = file_size;

        // Sanitize config alignment & bounds.
        slot_bytes_ = align_up(std::max<size_t>(cfg_.slot_bytes, kAlignBytes), kAlignBytes);
        num_slots_  = std::clamp<uint32_t>(cfg_.num_slots, 2u, 512u);
        chunk_bytes_ = static_cast<uint32_t>(align_up(std::max<uint32_t>(cfg_.chunk_bytes, 4096u), kAlignBytes));
        if (chunk_bytes_ > slot_bytes_) chunk_bytes_ = static_cast<uint32_t>(slot_bytes_);

        // Allocate plain anonymous-RAM 4 KiB-aligned bounce ring (NEVER hipHostMalloc!).
        ring_total_bytes_ = static_cast<size_t>(num_slots_) * slot_bytes_;
        void* mem = ::mmap(nullptr, ring_total_bytes_, PROT_READ | PROT_WRITE,
                           MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (mem == MAP_FAILED) {
            err_out = "mmap anonymous bounce ring failed: " + std::string(std::strerror(errno));
            shutdown();
            return false;
        }
        bounce_base_ = static_cast<uint8_t*>(mem);
#ifdef MADV_HUGEPAGE
        if (cfg_.use_madv_hugepage) {
            (void)::madvise(bounce_base_, ring_total_bytes_, MADV_HUGEPAGE);
        }
#endif
        // Pre-fault pages once at startup to eliminate first-read minor faults.
        for (size_t off = 0; off < ring_total_bytes_; off += kAlignBytes) {
            bounce_base_[off] = 0u;
        }

        slot_in_use_.assign(num_slots_, 0u);
        trackers_.assign(num_slots_, InFlightTracker{});
        ready_queue_.clear();
        ready_head_ = 0u;
        inflight_count_ = 0;
        stats_ = TransportStats{};

        // Setup raw Linux io_uring (with optional SQPOLL + graceful fallback).
        if (!init_uring(err_out)) {
            if (!cfg_.allow_pread_fallback) {
                shutdown();
                return false;
            }
            uring_active_ = false;
            err_out.clear();
        }
        opened_ = true;
        return true;
    }

    int submit_batch(const NvmeReadReq* reqs, int n_reqs, int& err_out) override {
        err_out = 0;
        if (!opened_ || !reqs || n_reqs <= 0) return 0;

        if (!uring_active_) {
            return submit_batch_pread_fallback(reqs, n_reqs, err_out);
        }

        int submitted_experts = 0;
        uint32_t queued_sqes = 0u;

        for (int i = 0; i < n_reqs; ++i) {
            const NvmeReadReq& req = reqs[i];
            if ((req.file_off % kAlignBytes) != 0u ||
                (req.aligned_bytes % kAlignBytes) != 0u ||
                req.aligned_bytes == 0u ||
                req.aligned_bytes > slot_bytes_ ||
                req.file_off + req.aligned_bytes > file_size_) {
                err_out = EINVAL;
                if (queued_sqes > 0u) (void)flush_sq(queued_sqes, err_out);
                return (submitted_experts > 0) ? submitted_experts : -1;
            }

            const uint32_t n_chunks = (req.aligned_bytes + chunk_bytes_ - 1u) / chunk_bytes_;
            if (n_chunks > sq_entries_) {
                err_out = EMSGSIZE;
                if (queued_sqes > 0u) (void)flush_sq(queued_sqes, err_out);
                return (submitted_experts > 0) ? submitted_experts : -1;
            }

            // Ensure SQ has space for all chunks of this expert before reserving a bounce slot.
            uint32_t sq_head_v = __atomic_load_n(sq_head_, __ATOMIC_ACQUIRE);
            uint32_t sq_tail_v = __atomic_load_n(sq_tail_, __ATOMIC_RELAXED);
            uint32_t sq_used = sq_tail_v - sq_head_v;
            if (sq_entries_ - sq_used < n_chunks) {
                if (queued_sqes > 0u) {
                    if (!flush_sq(queued_sqes, err_out)) return -1;
                    queued_sqes = 0u;
                    sq_head_v = __atomic_load_n(sq_head_, __ATOMIC_ACQUIRE);
                    sq_tail_v = __atomic_load_n(sq_tail_, __ATOMIC_RELAXED);
                    sq_used = sq_tail_v - sq_head_v;
                }
                if (sq_entries_ - sq_used < n_chunks) {
                    break;  // SQ full: return partial submitted count for caller to poll
                }
            }

            const int slot_idx = alloc_slot();
            if (slot_idx < 0) break;  // Bounce ring full: return partial submitted count

            InFlightTracker& tr = trackers_[static_cast<size_t>(slot_idx)];
            tr.active       = true;
            tr.req          = req;
            tr.slot_idx     = slot_idx;
            tr.submit_ns    = mono_now_ns();
            tr.chunks_total = n_chunks;
            tr.chunks_done  = 0u;
            tr.bytes_done   = 0u;
            tr.first_err    = 0;

            uint8_t* slot_ptr = bounce_base_ + static_cast<size_t>(slot_idx) * slot_bytes_;
            const uint32_t mask = *sq_mask_;
            uint32_t tail = __atomic_load_n(sq_tail_, __ATOMIC_RELAXED);
            for (uint32_t c = 0u; c < n_chunks; ++c) {
                const uint32_t off_in_slot = c * chunk_bytes_;
                const uint32_t len = std::min<uint32_t>(chunk_bytes_, req.aligned_bytes - off_in_slot);
                const uint32_t sq_idx = tail & mask;
                struct io_uring_sqe& sqe = sqes_[sq_idx];
                std::memset(&sqe, 0, sizeof(sqe));
                sqe.opcode    = buf_registered_ ? IORING_OP_READ_FIXED : IORING_OP_READ;
                sqe.fd        = fd_;
                sqe.off       = req.file_off + static_cast<uint64_t>(off_in_slot);
                sqe.addr      = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(slot_ptr + off_in_slot));
                sqe.len       = len;
                sqe.buf_index = static_cast<uint16_t>(slot_idx);
                // Pack (slot_idx << 32) | expected_len so CQE verification is O(1).
                sqe.user_data = (static_cast<uint64_t>(static_cast<uint32_t>(slot_idx)) << 32) |
                                static_cast<uint64_t>(len);
                sq_array_[sq_idx] = sq_idx;
                ++tail;
            }
            __atomic_store_n(sq_tail_, tail, __ATOMIC_RELEASE);

            queued_sqes += n_chunks;
            ++inflight_count_;
            ++submitted_experts;
            ++stats_.submitted_reqs;
            stats_.total_chunks_issued += n_chunks;
        }

        if (queued_sqes > 0u) {
            if (!flush_sq(queued_sqes, err_out)) return -1;
        }
        return submitted_experts;
    }

    int poll_completions(NvmeReadCompletion* out, int max_out, int min_wait, int& err_out) override {
        err_out = 0;
        if (!opened_ || !out || max_out <= 0) return 0;

        int emitted = drain_ready_queue(out, max_out);
        if (!uring_active_) return emitted;

        const int target = std::min(max_out, std::min(min_wait, emitted + inflight_count_));
        while (true) {
            harvest_cqes();
            emitted += drain_ready_queue(out + emitted, max_out - emitted);
            if (emitted >= target || inflight_count_ <= 0 || emitted >= max_out) break;

            // Block for at least 1 CQE so we make progress toward completing the next expert.
            long ret = 0;
            do {
                unsigned flags = IORING_ENTER_GETEVENTS;
                if (sqpoll_active_ &&
                    (__atomic_load_n(sq_flags_, __ATOMIC_ACQUIRE) & IORING_SQ_NEED_WAKEUP)) {
                    flags |= IORING_ENTER_SQ_WAKEUP;
                    ++stats_.sqpoll_wakeups;
                }
                ret = ::syscall(__NR_io_uring_enter, ring_fd_, 0u, 1u, flags, nullptr, 0);
            } while (ret < 0 && errno == EINTR);
            if (ret < 0) {
                err_out = errno ? errno : EIO;
                return (emitted > 0) ? emitted : -1;
            }
        }
        return emitted;
    }

    void release_slot(int slot_idx) override {
        if (slot_idx < 0 || static_cast<uint32_t>(slot_idx) >= num_slots_) return;
        slot_in_use_[static_cast<size_t>(slot_idx)] = 0u;
    }

    int inflight_count() const override { return inflight_count_; }

    TransportCaps caps() const override {
        TransportCaps c{};
        c.kind                 = TransportKind::kIoUringBounce;
        c.name                 = uring_active_ ? (sqpoll_active_ ? "io_uring_sqpoll_bounce" : "io_uring_bounce")
                                               : "pread_bounce_fallback";
        c.supports_direct_vram = false;
        c.zero_ddr5_bounce     = false;
        c.uses_sqpoll          = sqpoll_active_;
        c.uses_registered_bufs = buf_registered_;
        c.alignment_bytes      = static_cast<uint32_t>(kAlignBytes);
        c.chunk_bytes          = chunk_bytes_;
        c.max_inflight_experts = num_slots_;
        c.slot_count           = num_slots_;
        c.slot_bytes           = slot_bytes_;
        return c;
    }

    TransportStats stats() const override { return stats_; }

    // Exposes raw bounce ring base/length for optional Phase 5 hipHostRegister probe (never hipHostMalloc).
    void*  bounce_ring_base() const noexcept { return bounce_base_; }
    size_t bounce_ring_bytes() const noexcept { return ring_total_bytes_; }

    void shutdown() override {
        close_uring();
        if (bounce_base_) {
            ::munmap(bounce_base_, ring_total_bytes_);
            bounce_base_ = nullptr;
        }
        ring_total_bytes_ = 0;
        slot_in_use_.clear();
        trackers_.clear();
        ready_queue_.clear();
        ready_head_ = 0;
        inflight_count_ = 0;
        fd_ = -1;
        file_size_ = 0;
        opened_ = false;
    }

private:
    struct InFlightTracker {
        bool        active       = false;
        NvmeReadReq req{};
        int         slot_idx     = -1;
        uint64_t    submit_ns    = 0;
        uint32_t    chunks_total = 0;
        uint32_t    chunks_done  = 0;
        uint32_t    bytes_done   = 0;
        int32_t     first_err    = 0;
    };

    bool init_uring(std::string& err_out) {
        close_uring();
        uint32_t entries = std::max<uint32_t>(cfg_.sq_entries, 32u);
        // Round up to power of 2.
        uint32_t pow2 = 32u;
        while (pow2 < entries && pow2 < 4096u) pow2 <<= 1;
        entries = pow2;

        struct io_uring_params p{};
        sqpoll_active_ = false;
        if (cfg_.enable_sqpoll) {
            p.flags = IORING_SETUP_SQPOLL;
            p.sq_thread_idle = cfg_.sqpoll_idle_ms;
            if (cfg_.sqpoll_pin_cpu) {
                p.flags |= IORING_SETUP_SQ_AFF;
                p.sq_thread_cpu = cfg_.sqpoll_cpu;
            }
            ring_fd_ = static_cast<int>(::syscall(__NR_io_uring_setup, entries, &p));
            if (ring_fd_ >= 0) {
                sqpoll_active_ = true;
            } else {
                // Unprivileged user or kernel policy blocked SQPOLL: retry plain io_uring.
                std::memset(&p, 0, sizeof(p));
                ring_fd_ = static_cast<int>(::syscall(__NR_io_uring_setup, entries, &p));
            }
        } else {
            ring_fd_ = static_cast<int>(::syscall(__NR_io_uring_setup, entries, &p));
        }

        if (ring_fd_ < 0) {
            err_out = "io_uring_setup failed: " + std::string(std::strerror(errno));
            return false;
        }

        sq_entries_ = p.sq_entries;
        cq_entries_ = p.cq_entries;
        sq_ring_sz_ = p.sq_off.array + static_cast<size_t>(p.sq_entries) * sizeof(uint32_t);
        cq_ring_sz_ = p.cq_off.cqes + static_cast<size_t>(p.cq_entries) * sizeof(struct io_uring_cqe);
        if (p.features & IORING_FEAT_SINGLE_MMAP) {
            if (cq_ring_sz_ > sq_ring_sz_) sq_ring_sz_ = cq_ring_sz_;
            cq_ring_sz_ = sq_ring_sz_;
        }

        sq_ring_ptr_ = ::mmap(nullptr, sq_ring_sz_, PROT_READ | PROT_WRITE,
                              MAP_SHARED | MAP_POPULATE, ring_fd_, IORING_OFF_SQ_RING);
        if (sq_ring_ptr_ == MAP_FAILED) {
            sq_ring_ptr_ = nullptr;
            err_out = "mmap SQ ring failed";
            close_uring();
            return false;
        }
        if (p.features & IORING_FEAT_SINGLE_MMAP) {
            cq_ring_ptr_ = sq_ring_ptr_;
        } else {
            cq_ring_ptr_ = ::mmap(nullptr, cq_ring_sz_, PROT_READ | PROT_WRITE,
                                  MAP_SHARED | MAP_POPULATE, ring_fd_, IORING_OFF_CQ_RING);
            if (cq_ring_ptr_ == MAP_FAILED) {
                cq_ring_ptr_ = nullptr;
                err_out = "mmap CQ ring failed";
                close_uring();
                return false;
            }
        }

        sqes_sz_ = static_cast<size_t>(p.sq_entries) * sizeof(struct io_uring_sqe);
        sqes_ = static_cast<struct io_uring_sqe*>(
            ::mmap(nullptr, sqes_sz_, PROT_READ | PROT_WRITE,
                   MAP_SHARED | MAP_POPULATE, ring_fd_, IORING_OFF_SQES));
        if (sqes_ == MAP_FAILED) {
            sqes_ = nullptr;
            err_out = "mmap SQEs failed";
            close_uring();
            return false;
        }

        uint8_t* sb = static_cast<uint8_t*>(sq_ring_ptr_);
        uint8_t* cb = static_cast<uint8_t*>(cq_ring_ptr_);
        sq_head_  = reinterpret_cast<uint32_t*>(sb + p.sq_off.head);
        sq_tail_  = reinterpret_cast<uint32_t*>(sb + p.sq_off.tail);
        sq_mask_  = reinterpret_cast<uint32_t*>(sb + p.sq_off.ring_mask);
        sq_flags_ = reinterpret_cast<uint32_t*>(sb + p.sq_off.flags);
        sq_array_ = reinterpret_cast<uint32_t*>(sb + p.sq_off.array);

        cq_head_  = reinterpret_cast<uint32_t*>(cb + p.cq_off.head);
        cq_tail_  = reinterpret_cast<uint32_t*>(cb + p.cq_off.tail);
        cq_mask_  = reinterpret_cast<uint32_t*>(cb + p.cq_off.ring_mask);
        cqes_     = reinterpret_cast<struct io_uring_cqe*>(cb + p.cq_off.cqes);

        // Register 1 iovec per bounce slot (keeps each iovec << Linux's 1 GiB limit).
        buf_registered_ = false;
        if (cfg_.register_buffers && bounce_base_ && num_slots_ <= 1024u) {
            std::vector<struct iovec> iovs(num_slots_);
            for (uint32_t s = 0u; s < num_slots_; ++s) {
                iovs[s].iov_base = bounce_base_ + static_cast<size_t>(s) * slot_bytes_;
                iovs[s].iov_len  = slot_bytes_;
            }
            if (::syscall(__NR_io_uring_register, ring_fd_, IORING_REGISTER_BUFFERS,
                          iovs.data(), num_slots_) == 0) {
                buf_registered_ = true;
            }
        }
        uring_active_ = true;
        return true;
    }

    void close_uring() {
        if (sqes_) { ::munmap(sqes_, sqes_sz_); sqes_ = nullptr; }
        if (cq_ring_ptr_ && cq_ring_ptr_ != sq_ring_ptr_) { ::munmap(cq_ring_ptr_, cq_ring_sz_); }
        if (sq_ring_ptr_) { ::munmap(sq_ring_ptr_, sq_ring_sz_); }
        sq_ring_ptr_ = cq_ring_ptr_ = nullptr;
        if (ring_fd_ >= 0) { ::close(ring_fd_); ring_fd_ = -1; }
        uring_active_ = false;
        sqpoll_active_ = false;
        buf_registered_ = false;
    }

    bool flush_sq(uint32_t to_submit, int& err_out) {
        if (sqpoll_active_) {
            // Memory barrier already issued by release store to sq_tail_; wake kernel poller only if asleep.
            if (__atomic_load_n(sq_flags_, __ATOMIC_ACQUIRE) & IORING_SQ_NEED_WAKEUP) {
                long r = 0;
                do {
                    r = ::syscall(__NR_io_uring_enter, ring_fd_, 0u, 0u,
                                  IORING_ENTER_SQ_WAKEUP, nullptr, 0);
                } while (r < 0 && errno == EINTR);
                ++stats_.sqpoll_wakeups;
                if (r < 0) { err_out = errno ? errno : EIO; return false; }
            }
            return true;
        }
        uint32_t left = to_submit;
        while (left > 0u) {
            long r = ::syscall(__NR_io_uring_enter, ring_fd_, left, 0u, 0u, nullptr, 0);
            if (r < 0) {
                if (errno == EINTR) continue;
                err_out = errno ? errno : EIO;
                return false;
            }
            if (r == 0) break;
            left = (static_cast<uint32_t>(r) >= left) ? 0u : (left - static_cast<uint32_t>(r));
        }
        return true;
    }

    int alloc_slot() noexcept {
        for (uint32_t k = 0u; k < num_slots_; ++k) {
            const uint32_t idx = (slot_cursor_ + k) % num_slots_;
            if (!slot_in_use_[idx]) {
                slot_in_use_[idx] = 1u;
                slot_cursor_ = (idx + 1u) % num_slots_;
                return static_cast<int>(idx);
            }
        }
        return -1;
    }

    void harvest_cqes() {
        const uint32_t cmask = *cq_mask_;
        uint32_t head = __atomic_load_n(cq_head_, __ATOMIC_RELAXED);
        const uint32_t tail = __atomic_load_n(cq_tail_, __ATOMIC_ACQUIRE);
        if (head == tail) return;

        while (head != tail) {
            const struct io_uring_cqe& cqe = cqes_[head & cmask];
            const uint32_t slot_idx = static_cast<uint32_t>(cqe.user_data >> 32);
            const uint32_t exp_len  = static_cast<uint32_t>(cqe.user_data & 0xFFFFFFFFULL);
            ++head;

            if (slot_idx >= num_slots_) continue;
            InFlightTracker& tr = trackers_[slot_idx];
            if (!tr.active) continue;

            if (cqe.res < 0) {
                if (tr.first_err == 0) tr.first_err = -cqe.res;
            } else if (static_cast<uint32_t>(cqe.res) != exp_len) {
                if (tr.first_err == 0) tr.first_err = EIO;
                tr.bytes_done += static_cast<uint32_t>(cqe.res);
            } else {
                tr.bytes_done += static_cast<uint32_t>(cqe.res);
            }
            ++tr.chunks_done;

            if (tr.chunks_done >= tr.chunks_total) {
                const uint64_t lat = mono_now_ns() - tr.submit_ns;
                NvmeReadCompletion comp{};
                comp.req_id     = tr.req.req_id;
                comp.user_tag   = tr.req.user_tag;
                comp.slot_idx   = tr.slot_idx;
                comp.host_ptr   = bounce_base_ + static_cast<size_t>(tr.slot_idx) * slot_bytes_;
                comp.dev_ptr    = nullptr;
                comp.bytes_read = tr.bytes_done;
                comp.latency_ns = lat;
                comp.err_no     = tr.first_err;
                comp.used_p2p   = false;

                tr.active = false;
                --inflight_count_;
                ++stats_.completed_reqs;
                ++stats_.bounce_reads;
                if (comp.err_no != 0) {
                    ++stats_.failed_reqs;
                } else {
                    stats_.total_bytes_read += comp.bytes_read;
                }
                stats_.sum_latency_ns += lat;
                if (lat > stats_.max_latency_ns) stats_.max_latency_ns = lat;
                ready_queue_.push_back(comp);
            }
        }
        __atomic_store_n(cq_head_, head, __ATOMIC_RELEASE);
    }

    int drain_ready_queue(NvmeReadCompletion* out, int max_out) {
        int n = 0;
        while (n < max_out && ready_head_ < ready_queue_.size()) {
            out[n++] = ready_queue_[ready_head_++];
        }
        if (ready_head_ >= ready_queue_.size()) {
            ready_queue_.clear();
            ready_head_ = 0u;
        }
        return n;
    }

    int submit_batch_pread_fallback(const NvmeReadReq* reqs, int n_reqs, int& err_out) {
        int submitted = 0;
        for (int i = 0; i < n_reqs; ++i) {
            const NvmeReadReq& req = reqs[i];
            if ((req.file_off % kAlignBytes) != 0u || (req.aligned_bytes % kAlignBytes) != 0u ||
                req.aligned_bytes == 0u || req.aligned_bytes > slot_bytes_ ||
                req.file_off + req.aligned_bytes > file_size_) {
                err_out = EINVAL;
                return submitted > 0 ? submitted : -1;
            }
            const int slot_idx = alloc_slot();
            if (slot_idx < 0) break;
            uint8_t* dst = bounce_base_ + static_cast<size_t>(slot_idx) * slot_bytes_;
            const uint64_t t0 = mono_now_ns();
            int perr = 0;
            const bool ok = pread_all(fd_, dst, req.aligned_bytes, req.file_off, perr);
            const uint64_t lat = mono_now_ns() - t0;

            NvmeReadCompletion comp{};
            comp.req_id     = req.req_id;
            comp.user_tag   = req.user_tag;
            comp.slot_idx   = slot_idx;
            comp.host_ptr   = dst;
            comp.bytes_read = ok ? req.aligned_bytes : 0u;
            comp.latency_ns = lat;
            comp.err_no     = ok ? 0 : perr;
            comp.used_p2p   = false;
            ready_queue_.push_back(comp);

            ++submitted;
            ++stats_.submitted_reqs;
            ++stats_.completed_reqs;
            ++stats_.bounce_reads;
            if (!ok) ++stats_.failed_reqs;
            else stats_.total_bytes_read += req.aligned_bytes;
            stats_.sum_latency_ns += lat;
            if (lat > stats_.max_latency_ns) stats_.max_latency_ns = lat;
        }
        return submitted;
    }

    IoUringBounceConfig cfg_;
    int                 fd_               = -1;
    size_t              file_size_        = 0;
    bool                opened_           = false;
    bool                uring_active_     = false;
    bool                sqpoll_active_    = false;
    bool                buf_registered_   = false;

    uint32_t            num_slots_        = 32u;
    size_t              slot_bytes_       = 8ULL << 20;
    uint32_t            chunk_bytes_      = 512u * 1024u;
    size_t              ring_total_bytes_ = 0;
    uint8_t*            bounce_base_      = nullptr;
    uint32_t            slot_cursor_      = 0u;
    std::vector<uint8_t> slot_in_use_;
    std::vector<InFlightTracker> trackers_;
    std::vector<NvmeReadCompletion> ready_queue_;
    size_t              ready_head_       = 0u;
    int                 inflight_count_   = 0;
    TransportStats      stats_{};

    // Raw io_uring mmap state
    int                  ring_fd_     = -1;
    uint32_t             sq_entries_  = 0;
    uint32_t             cq_entries_  = 0;
    size_t               sq_ring_sz_  = 0;
    size_t               cq_ring_sz_  = 0;
    size_t               sqes_sz_     = 0;
    void*                sq_ring_ptr_ = nullptr;
    void*                cq_ring_ptr_ = nullptr;
    struct io_uring_sqe* sqes_        = nullptr;
    uint32_t*            sq_head_     = nullptr;
    uint32_t*            sq_tail_     = nullptr;
    uint32_t*            sq_mask_     = nullptr;
    uint32_t*            sq_flags_    = nullptr;
    uint32_t*            sq_array_    = nullptr;
    uint32_t*            cq_head_     = nullptr;
    uint32_t*            cq_tail_     = nullptr;
    uint32_t*            cq_mask_     = nullptr;
    struct io_uring_cqe* cqes_        = nullptr;
};

// ============================================================================================
// Backend B: HipFileP2pTransport (ROCm 10.2 AMD Infinity Storage / kfd_ais_rw_file via dlopen)
// ============================================================================================
// Matches `/opt/rocm/core-10.1/include/hipfile.h` & `/opt/rocm/core-10.2/lib/libhipfile.so.0.6.0`
// ABI verbatim with zero compile-time/link-time dependency (`ldd_bad == 0`).
// Requires Phase 5: `amdgpu-dkms >= 31.40` (kfd_ais_rw_file + KFD cap 0x40), `nvme_core.multipath=N`,
// and empirical confirmation that AM5 Raphael `1022:14d8` passes `PCI_P2PDMA_MAP_THRU_HOST_BRIDGE`
// with `AllowCompatMode = false` and `n_nvfs_reads > 0 && n_posix_reads == 0`.


// ============================================================================================
// Stage 6 Wave 6.2: Zero-Allocation Striped O_DIRECT io_uring Bulk Reader/Writer
// ============================================================================================
// Accelerates multi-MB O_DIRECT transfers (SessionStore .kvdat 16 MiB chunks, Wave 6.3 append
// drains) to Crucial T710 hardware wire speed (~14.36 GB/s RD, ~12.8+ GB/s WR) with 0 B extra
// bounce RAM and automatic pread/pwrite fallback when bytes < chunk_bytes or io_uring unavailable.
class IoUringBulkDirect {
public:
    IoUringBulkDirect() = default;
    ~IoUringBulkDirect() { shutdown(); }
    IoUringBulkDirect(const IoUringBulkDirect&) = delete;
    IoUringBulkDirect& operator=(const IoUringBulkDirect&) = delete;

    bool init(bool try_sqpoll = true, uint32_t chunk_bytes = 512u * 1024u, uint32_t max_qd = 16u) {
        if (initialized_) return uring_ok_;
        initialized_ = true;
        chunk_bytes_ = static_cast<uint32_t>(align_up(std::max<uint32_t>(chunk_bytes, 4096u), kAlignBytes));
        max_qd_ = std::clamp<uint32_t>(max_qd, 2u, 32u);

        const uint32_t entries = 64u;
        struct io_uring_params p{};
        sqpoll_ = false;
        if (try_sqpoll) {
            p.flags = IORING_SETUP_SQPOLL;
            p.sq_thread_idle = 1000u;
            ring_fd_ = static_cast<int>(::syscall(__NR_io_uring_setup, entries, &p));
            if (ring_fd_ >= 0) {
                sqpoll_ = true;
            } else {
                std::memset(&p, 0, sizeof(p));
                ring_fd_ = static_cast<int>(::syscall(__NR_io_uring_setup, entries, &p));
            }
        } else {
            ring_fd_ = static_cast<int>(::syscall(__NR_io_uring_setup, entries, &p));
        }
        if (ring_fd_ < 0) {
            uring_ok_ = false;
            return false;
        }
        sq_ring_sz_ = p.sq_off.array + static_cast<size_t>(p.sq_entries) * sizeof(uint32_t);
        cq_ring_sz_ = p.cq_off.cqes + static_cast<size_t>(p.cq_entries) * sizeof(struct io_uring_cqe);
        single_mmap_ = (p.features & IORING_FEAT_SINGLE_MMAP) != 0u;
        if (single_mmap_) {
            if (cq_ring_sz_ > sq_ring_sz_) sq_ring_sz_ = cq_ring_sz_;
            cq_ring_sz_ = sq_ring_sz_;
        }
        sq_ring_ptr_ = ::mmap(nullptr, sq_ring_sz_, PROT_READ | PROT_WRITE,
                              MAP_SHARED | MAP_POPULATE, ring_fd_, IORING_OFF_SQ_RING);
        if (sq_ring_ptr_ == MAP_FAILED) { sq_ring_ptr_ = nullptr; shutdown(); return false; }
        if (single_mmap_) {
            cq_ring_ptr_ = sq_ring_ptr_;
        } else {
            cq_ring_ptr_ = ::mmap(nullptr, cq_ring_sz_, PROT_READ | PROT_WRITE,
                                  MAP_SHARED | MAP_POPULATE, ring_fd_, IORING_OFF_CQ_RING);
            if (cq_ring_ptr_ == MAP_FAILED) { cq_ring_ptr_ = nullptr; shutdown(); return false; }
        }
        sqes_sz_ = static_cast<size_t>(p.sq_entries) * sizeof(struct io_uring_sqe);
        sqes_ = static_cast<struct io_uring_sqe*>(
            ::mmap(nullptr, sqes_sz_, PROT_READ | PROT_WRITE,
                   MAP_SHARED | MAP_POPULATE, ring_fd_, IORING_OFF_SQES));
        if (sqes_ == MAP_FAILED) { sqes_ = nullptr; shutdown(); return false; }

        uint8_t* sb = static_cast<uint8_t*>(sq_ring_ptr_);
        uint8_t* cb = static_cast<uint8_t*>(cq_ring_ptr_);
        sq_head_  = reinterpret_cast<uint32_t*>(sb + p.sq_off.head);
        sq_tail_  = reinterpret_cast<uint32_t*>(sb + p.sq_off.tail);
        sq_mask_  = reinterpret_cast<uint32_t*>(sb + p.sq_off.ring_mask);
        sq_flags_ = reinterpret_cast<uint32_t*>(sb + p.sq_off.flags);
        sq_array_ = reinterpret_cast<uint32_t*>(sb + p.sq_off.array);
        cq_head_  = reinterpret_cast<uint32_t*>(cb + p.cq_off.head);
        cq_tail_  = reinterpret_cast<uint32_t*>(cb + p.cq_off.tail);
        cq_mask_  = reinterpret_cast<uint32_t*>(cb + p.cq_off.ring_mask);
        cqes_     = reinterpret_cast<struct io_uring_cqe*>(cb + p.cq_off.cqes);
        uring_ok_ = true;
        return true;
    }

    bool active() const noexcept { return uring_ok_; }
    bool sqpoll_active() const noexcept { return sqpoll_; }

    bool read_all(int fd, void* buf, size_t bytes, uint64_t file_off, bool is_direct = true) {
        return xfer_all(fd, buf, bytes, file_off, /*is_write=*/false, is_direct);
    }

    bool write_all(int fd, const void* buf, size_t bytes, uint64_t file_off, bool is_direct = true) {
        return xfer_all(fd, const_cast<void*>(buf), bytes, file_off, /*is_write=*/true, is_direct);
    }

    // Pillar 1: Checked multi-run parallel O_DIRECT io_uring write batch (NV-8 full-byte verified).
    // Marks `run_ok[i] = 1` ONLY for runs whose full byte count completed with zero error.
    bool write_runs(int fd, const uint64_t* offsets, const void* const* srcs, const uint32_t* lens,
                    int count, uint8_t* run_ok, int& err_out, bool is_direct = true) {
        err_out = 0;
        if (count <= 0) return true;
        if (run_ok) std::memset(run_ok, 0, (size_t)count);
        if (!initialized_) (void)init();
        bool can_uring = uring_ok_ && is_direct && count >= 2;
        if (can_uring) {
            for (int i = 0; i < count; ++i) {
                if (lens[i] == 0u || (reinterpret_cast<uintptr_t>(srcs[i]) % kAlignBytes) != 0u ||
                    (offsets[i] % kAlignBytes) != 0u || (lens[i] % kAlignBytes) != 0u) {
                    can_uring = false;
                    break;
                }
            }
        }
        if (!can_uring) {
            for (int i = 0; i < count; ++i) {
                if (!pwrite_all(fd, srcs[i], (size_t)lens[i], offsets[i], err_out)) return false;
                if (run_ok) run_ok[i] = 1;
            }
            return true;
        }
        int next_idx = 0;
        uint32_t inflight = 0u;
        bool had_err = false;
        const uint32_t smask = *sq_mask_;
        const uint32_t cmask = *cq_mask_;
        while ((!had_err && next_idx < count) || inflight > 0u) {
            uint32_t queued = 0u;
            uint32_t tail = __atomic_load_n(sq_tail_, __ATOMIC_RELAXED);
            while (!had_err && next_idx < count && inflight < max_qd_) {
                const uint32_t sq_idx = tail & smask;
                struct io_uring_sqe& sqe = sqes_[sq_idx];
                std::memset(&sqe, 0, sizeof(sqe));
                sqe.opcode    = IORING_OP_WRITE;
                sqe.fd        = fd;
                sqe.off       = offsets[next_idx];
                sqe.addr      = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(srcs[next_idx]));
                sqe.len       = lens[next_idx];
                sqe.user_data = static_cast<uint64_t>(static_cast<uint32_t>(next_idx));
                sq_array_[sq_idx] = sq_idx;
                ++tail;
                ++queued;
                ++inflight;
                ++next_idx;
            }
            if (queued > 0u) {
                __atomic_store_n(sq_tail_, tail, __ATOMIC_RELEASE);
                if (sqpoll_) std::atomic_thread_fence(std::memory_order_seq_cst);
            }

            uint32_t chead = __atomic_load_n(cq_head_, __ATOMIC_RELAXED);
            const uint32_t ctail = __atomic_load_n(cq_tail_, __ATOMIC_ACQUIRE);
            uint32_t reaped = 0u;
            while (chead != ctail) {
                const struct io_uring_cqe& cqe = cqes_[chead & cmask];
                const int ridx = static_cast<int>(cqe.user_data);
                if (ridx >= 0 && ridx < count && cqe.res == static_cast<int32_t>(lens[ridx])) {
                    if (run_ok) run_ok[ridx] = 1;
                } else {
                    had_err = true;
                    if (err_out == 0) err_out = (cqe.res < 0) ? -cqe.res : EIO;
                }
                ++chead;
                ++reaped;
                if (inflight > 0u) --inflight;
            }
            if (reaped > 0u) __atomic_store_n(cq_head_, chead, __ATOMIC_RELEASE);

            const bool need_wait = (inflight >= max_qd_) ||
                                   ((had_err || next_idx >= count) && inflight > 0u);
            if (queued > 0u || need_wait) {
                unsigned flags = need_wait ? IORING_ENTER_GETEVENTS : 0u;
                unsigned to_submit = sqpoll_ ? 0u : queued;
                if (sqpoll_ &&
                    (__atomic_load_n(sq_flags_, __ATOMIC_ACQUIRE) & IORING_SQ_NEED_WAKEUP)) {
                    flags |= IORING_ENTER_SQ_WAKEUP;
                }
                if (to_submit > 0u || flags != 0u) {
                    long rc = 0;
                    do {
                        rc = ::syscall(__NR_io_uring_enter, ring_fd_, to_submit,
                                       need_wait ? 1u : 0u, flags, nullptr, 0);
                    } while (rc < 0 && errno == EINTR);
                    if (rc < 0) {
                        had_err = true;
                        if (err_out == 0) err_out = errno ? errno : EIO;
                        // Avoid leaking unreaped CQEs into subsequent calls on broken ring.
                        shutdown();
                        break;
                    }
                }
            }
        }
        return !had_err;
    }

    void shutdown() {
        if (sqes_) { ::munmap(sqes_, sqes_sz_); sqes_ = nullptr; }
        if (cq_ring_ptr_ && cq_ring_ptr_ != sq_ring_ptr_) {
            ::munmap(cq_ring_ptr_, cq_ring_sz_);
        }
        cq_ring_ptr_ = nullptr;
        if (sq_ring_ptr_) { ::munmap(sq_ring_ptr_, sq_ring_sz_); sq_ring_ptr_ = nullptr; }
        if (ring_fd_ >= 0) { ::close(ring_fd_); ring_fd_ = -1; }
        uring_ok_ = false;
        sqpoll_ = false;
        initialized_ = false;
    }

private:
    static bool posix_fallback(int fd, void* buf, size_t bytes, uint64_t off, bool is_write) {
        uint8_t* p = static_cast<uint8_t*>(buf);
        size_t done = 0;
        while (done < bytes) {
            const ssize_t n = is_write
                ? ::pwrite(fd, p + done, bytes - done, static_cast<off_t>(off + done))
                : ::pread(fd, p + done, bytes - done, static_cast<off_t>(off + done));
            if (n < 0) {
                if (errno == EINTR) continue;
                return false;
            }
            if (n == 0) return false;
            done += static_cast<size_t>(n);
        }
        return true;
    }

    bool xfer_all(int fd, void* buf, size_t bytes, uint64_t file_off, bool is_write, bool is_direct) {
        if (bytes == 0u) return true;
        if (!initialized_) (void)init();
        // Use POSIX directly for small transfers (< 2 chunks), unaligned buffers, or non-direct fallback.
        if (!uring_ok_ || !is_direct || bytes < static_cast<size_t>(chunk_bytes_) * 2u ||
            (reinterpret_cast<uintptr_t>(buf) % kAlignBytes) != 0u ||
            (file_off % kAlignBytes) != 0u || (bytes % kAlignBytes) != 0u) {
            return posix_fallback(fd, buf, bytes, file_off, is_write);
        }

        uint8_t* base = static_cast<uint8_t*>(buf);
        size_t next_off = 0u;
        uint32_t inflight = 0u;
        bool had_err = false;
        const uint32_t smask = *sq_mask_;
        const uint32_t cmask = *cq_mask_;

        while ((!had_err && next_off < bytes) || inflight > 0u) {
            uint32_t queued = 0u;
            uint32_t tail = __atomic_load_n(sq_tail_, __ATOMIC_RELAXED);
            while (!had_err && next_off < bytes && inflight < max_qd_) {
                const uint32_t len = static_cast<uint32_t>(
                    std::min<size_t>(static_cast<size_t>(chunk_bytes_), bytes - next_off));
                const uint32_t sq_idx = tail & smask;
                struct io_uring_sqe& sqe = sqes_[sq_idx];
                std::memset(&sqe, 0, sizeof(sqe));
                sqe.opcode    = is_write ? IORING_OP_WRITE : IORING_OP_READ;
                sqe.fd        = fd;
                sqe.off       = file_off + static_cast<uint64_t>(next_off);
                sqe.addr      = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(base + next_off));
                sqe.len       = len;
                sqe.user_data = static_cast<uint64_t>(len);
                sq_array_[sq_idx] = sq_idx;
                ++tail;
                ++queued;
                ++inflight;
                next_off += len;
            }
            if (queued > 0u) {
                __atomic_store_n(sq_tail_, tail, __ATOMIC_RELEASE);
                if (sqpoll_) std::atomic_thread_fence(std::memory_order_seq_cst);
            }

            // Reap any already-completed CQEs before entering kernel.
            uint32_t chead = __atomic_load_n(cq_head_, __ATOMIC_RELAXED);
            const uint32_t ctail = __atomic_load_n(cq_tail_, __ATOMIC_ACQUIRE);
            uint32_t reaped = 0u;
            while (chead != ctail) {
                const struct io_uring_cqe& cqe = cqes_[chead & cmask];
                if (cqe.res != static_cast<int32_t>(cqe.user_data)) had_err = true;
                ++chead;
                ++reaped;
                if (inflight > 0u) --inflight;
            }
            if (reaped > 0u) __atomic_store_n(cq_head_, chead, __ATOMIC_RELEASE);

            const bool need_wait = (inflight >= max_qd_) || ((had_err || next_off >= bytes) && inflight > 0u);
            if (queued > 0u || need_wait) {
                unsigned flags = need_wait ? IORING_ENTER_GETEVENTS : 0u;
                unsigned to_submit = sqpoll_ ? 0u : queued;
                if (sqpoll_ &&
                    (__atomic_load_n(sq_flags_, __ATOMIC_ACQUIRE) & IORING_SQ_NEED_WAKEUP)) {
                    flags |= IORING_ENTER_SQ_WAKEUP;
                }
                if (to_submit > 0u || flags != 0u) {
                    long rc = 0;
                    do {
                        rc = ::syscall(__NR_io_uring_enter, ring_fd_, to_submit,
                                       need_wait ? 1u : 0u, flags, nullptr, 0);
                    } while (rc < 0 && errno == EINTR);
                    if (rc < 0) {
                        had_err = true;
                        break;
                    }
                }
            }
        }
        return !had_err;
    }

    bool     initialized_ = false;
    bool     uring_ok_    = false;
    bool     sqpoll_      = false;
    bool     single_mmap_ = false;
    int      ring_fd_     = -1;
    uint32_t chunk_bytes_ = 512u * 1024u;
    uint32_t max_qd_      = 16u;

    void*    sq_ring_ptr_ = nullptr;
    void*    cq_ring_ptr_ = nullptr;
    size_t   sq_ring_sz_  = 0;
    size_t   cq_ring_sz_  = 0;
    struct io_uring_sqe* sqes_ = nullptr;
    size_t   sqes_sz_     = 0;

    uint32_t* sq_head_  = nullptr;
    uint32_t* sq_tail_  = nullptr;
    uint32_t* sq_mask_  = nullptr;
    uint32_t* sq_flags_ = nullptr;
    uint32_t* sq_array_ = nullptr;
    uint32_t* cq_head_  = nullptr;
    uint32_t* cq_tail_  = nullptr;
    uint32_t* cq_mask_  = nullptr;
    struct io_uring_cqe* cqes_ = nullptr;
};

namespace hipfile_abi {
static constexpr int kMaxBatchNr = 128;  // hipfile.h:746 ceiling
static constexpr int kMaxGpus    = 16;

enum OpError : int {
    kSuccess              = 0,
    kBaseErr              = 5000,
    kPlatformNotSupported = 5007,
    kIONotSupported       = 5008,
    kDeviceNotSupported   = 5009,
    kDriverError          = 5010,
    kHipDriverError       = 5011,
    kAsyncNotSupported    = 5038,
};

struct Error {
    int err;
    int hip_drv_err;
};

enum FileHandleType : int { kOpaqueFD = 1 };

struct Descr {
    FileHandleType type;
    union {
        int   fd;
        void* hFile;
    } handle;
    const void* fs_ops;
};

using Handle      = void*;
using BatchHandle = void*;

enum Opcode    : int { kBatchRead = 0, kBatchWrite = 1 };
enum BatchMode : int { kBatch = 1 };
enum Status    : int {
    kWaiting  = 1 << 0,
    kPending  = 1 << 1,
    kInvalid  = 1 << 2,
    kCanceled = 1 << 3,
    kComplete = 1 << 4,
    kTimeout  = 1 << 5,
    kFailed   = 1 << 6,
};

struct IOParams {
    BatchMode mode;
    union {
        struct {
            void*   devPtr_base;
            int64_t file_offset;
            int64_t devPtr_offset;
            size_t  size;
        } batch;
    } u;
    Handle  fh;
    Opcode  opcode;
    void*   cookie;
};

struct IOEvents {
    void*  cookie;
    Status status;
    size_t ret;
};

enum BoolParam : int {
    kParamUsePollMode        = 0,
    kParamAllowCompatMode    = 1,
    kParamForceCompatMode    = 2,
    kParamFsMiscCheckAggr    = 3,
    kParamExecutionParallel  = 4,
    kParamProfileNvtx        = 5,
    kParamAllowSystemMemory  = 6,
    kParamUsePcip2pdma       = 7,
    kParamPreferIOUring      = 8,
    kParamForceOdirectMode   = 9,
};

struct OpCounter { uint64_t ok; uint64_t err; };

struct StatsLevel1 {
    OpCounter read_ops, write_ops, hdl_reg, hdl_dereg, buf_reg, buf_dereg;
    uint64_t  read_bytes, write_bytes, read_bw, write_bw, read_lat_avg, write_lat_avg;
    uint64_t  read_iops, write_iops, read_lat_sum, write_lat_sum;
    OpCounter batch_ops[15];
    uint64_t  batch_metrics[12];
};

struct StatsLevel2 {
    StatsLevel1 basic;
    uint64_t    read_size_kb_hist[32];
    uint64_t    write_size_kb_hist[32];
};

struct PerGpuStats {
    char     uuid[16];
    uint64_t read_bytes, read_bw, read_util, read_dur_us;
    uint64_t n_total_reads, n_p2p_reads, n_nvfs_reads, n_posix_reads, n_unaligned_reads;
    uint64_t n_dr_reads, n_sparse_regions, n_inline_regions, n_reads_err;
    uint64_t write_bytes, write_bw, write_util, write_dur_us;
    uint64_t n_total_writes, n_p2p_writes, n_nvfs_writes, n_posix_writes, n_unaligned_writes;
    uint64_t n_dr_writes, n_writes_err;
    uint64_t n_mmap, n_mmap_ok, n_mmap_err, n_mmap_free, reg_bytes;
};

struct StatsLevel3 {
    StatsLevel2 detailed;
    uint32_t    num_gpus;
    PerGpuStats per_gpu_stats[kMaxGpus];
};
}  // namespace hipfile_abi

struct HipFileP2pConfig {
    bool     strict_p2p       = true;   // Sets AllowCompatMode=false to forbid silent POSIX bounce
    bool     prefer_batch_api = true;   // Use hipFileBatchIOSubmit when supported, else hipFileRead
    uint32_t max_batch_nr     = 64u;    // <= 128
};

class HipFileP2pTransport final : public INvmeExpertTransport {
public:
    explicit HipFileP2pTransport(const HipFileP2pConfig& cfg = HipFileP2pConfig{}) : cfg_(cfg) {}
    ~HipFileP2pTransport() override { shutdown(); }

    HipFileP2pTransport(const HipFileP2pTransport&) = delete;
    HipFileP2pTransport& operator=(const HipFileP2pTransport&) = delete;

    // Fast read-only sysfs preflight (zero GPU allocation, safe to run anytime).
    static bool kernel_ais_ready(std::string& reason) {
        // Check KFD topology capability & 0x40 (same rule as /opt/rocm/core-10.2/bin/ais-check).
        bool any_gpu_ais = false;
        if (DIR* dp = ::opendir("/sys/class/kfd/kfd/topology/nodes")) {
            while (struct dirent* de = ::readdir(dp)) {
                if (de->d_name[0] == '.') continue;
                std::string p = std::string("/sys/class/kfd/kfd/topology/nodes/") + de->d_name + "/properties";
                FILE* f = std::fopen(p.c_str(), "r");
                if (!f) continue;
                uint64_t simd = 0, cap = 0;
                char key[64];
                unsigned long long val = 0;
                while (std::fscanf(f, "%63s %llu", key, &val) == 2) {
                    if (std::strcmp(key, "simd_count") == 0) simd = val;
                    else if (std::strcmp(key, "capability") == 0) cap = val;
                }
                std::fclose(f);
                if (simd > 0 && (cap & 0x40ULL)) any_gpu_ais = true;
            }
            ::closedir(dp);
        }
        if (any_gpu_ais) {
            reason = "KFD topology reports KFD_CAPABILITY_AIS (0x40)";
            return true;
        }
        // Fallback: check /proc/kallsyms for kfd_ais_rw_file.
        if (FILE* f = std::fopen("/proc/kallsyms", "r")) {
            char line[256];
            while (std::fgets(line, sizeof(line), f)) {
                if (std::strstr(line, "kfd_ais_rw_file") != nullptr) {
                    std::fclose(f);
                    reason = "kfd_ais_rw_file present in /proc/kallsyms";
                    return true;
                }
            }
            std::fclose(f);
        }
        reason = "in-tree amdgpu lacks kfd_ais_rw_file / KFD_CAPABILITY_AIS (0x40); install amdgpu-dkms >= 31.40 in Phase 5";
        return false;
    }

    bool load_library(std::string& err_out) {
        if (lib_) return true;
        const char* candidates[] = {
            std::getenv("GX_HIPFILE_LIB"),
            "/opt/rocm/core-10.2/lib/libhipfile.so.0",
            "/opt/rocm/lib/libhipfile.so.0",
            "libhipfile.so.0",
        };
        for (const char* p : candidates) {
            if (!p || !p[0]) continue;
            lib_ = ::dlopen(p, RTLD_NOW | RTLD_LOCAL);
            if (lib_) break;
        }
        if (!lib_) {
            err_out = "dlopen(libhipfile.so.0) failed (install amdrocm-hipfile10.2 or set GX_HIPFILE_LIB)";
            return false;
        }
        auto sym = [&](auto& fn, const char* name) -> bool {
            void* s = ::dlsym(lib_, name);
            if (!s) { err_out = std::string("missing symbol ") + name + " in libhipfile.so.0"; return false; }
            fn = reinterpret_cast<std::remove_reference_t<decltype(fn)>>(s);
            return true;
        };
        if (!sym(fn_open_, "hipFileDriverOpen") ||
            !sym(fn_close_, "hipFileDriverClose") ||
            !sym(fn_hreg_, "hipFileHandleRegister") ||
            !sym(fn_hdereg_, "hipFileHandleDeregister") ||
            !sym(fn_breg_, "hipFileBufRegister") ||
            !sym(fn_bdereg_, "hipFileBufDeregister") ||
            !sym(fn_read_, "hipFileRead") ||
            !sym(fn_set_bool_, "hipFileSetParameterBool") ||
            !sym(fn_get_ver_, "hipFileGetVersion") ||
            !sym(fn_stats_l3_, "hipFileGetStatsL3") ||
            !sym(fn_errstr_, "hipFileGetOpErrorString")) {
            ::dlclose(lib_);
            lib_ = nullptr;
            return false;
        }
        // Optional write + batch symbols.
        fn_write_   = reinterpret_cast<decltype(fn_write_)>(::dlsym(lib_, "hipFileWrite"));
        fn_bsetup_  = reinterpret_cast<decltype(fn_bsetup_)>(::dlsym(lib_, "hipFileBatchIOSetUp"));
        fn_bsubmit_ = reinterpret_cast<decltype(fn_bsubmit_)>(::dlsym(lib_, "hipFileBatchIOSubmit"));
        fn_bstatus_ = reinterpret_cast<decltype(fn_bstatus_)>(::dlsym(lib_, "hipFileBatchIOGetStatus"));
        fn_bdestr_  = reinterpret_cast<decltype(fn_bdestr_)>(::dlsym(lib_, "hipFileBatchIODestroy"));
        return true;
    }

    bool open_driver(std::string& err_out) {
        if (driver_open_) return true;
        if (cfg_.strict_p2p) {
            std::string kreason;
            if (!kernel_ais_ready(kreason)) {
                err_out = "strict P2P preflight blocked: " + kreason;
                return false;
            }
        }
        if (!load_library(err_out)) return false;

        // Configure parameters BEFORE hipFileDriverOpen() (Stage 6 ceiling-verified 14.05/13.70 GB/s flags!).
        (void)fn_set_bool_(hipfile_abi::kParamAllowCompatMode, !cfg_.strict_p2p);
        (void)fn_set_bool_(hipfile_abi::kParamUsePcip2pdma, true);
        (void)fn_set_bool_(hipfile_abi::kParamForceOdirectMode, true);
        (void)fn_set_bool_(hipfile_abi::kParamExecutionParallel, true);
        (void)fn_set_bool_(hipfile_abi::kParamPreferIOUring, true);

        auto e = fn_open_();
        if (e.err != hipfile_abi::kSuccess) {
            err_out = std::string("hipFileDriverOpen failed: ") + fn_errstr_(e.err);
            shutdown();
            return false;
        }
        driver_open_ = true;

        if (cfg_.prefer_batch_api && fn_bsetup_ && fn_bsubmit_ && fn_bstatus_ && fn_bdestr_ && !batch_active_) {
            const unsigned max_nr = std::clamp<unsigned>(cfg_.max_batch_nr, 1u, hipfile_abi::kMaxBatchNr);
            auto be = fn_bsetup_(&batch_hdl_, max_nr);
            if (be.err == hipfile_abi::kSuccess) {
                batch_active_ = true;
                batch_cap_ = max_nr;
                batch_events_.resize(max_nr);
                batch_meta_.resize(max_nr);
            }
        }
        return true;
    }

    bool register_fd(int fd, hipfile_abi::Handle& out_fh, std::string& err_out) {
        out_fh = nullptr;
        if (!driver_open_ || !fn_hreg_ || fd < 0) {
            err_out = "hipFile driver not open or invalid fd";
            return false;
        }
        hipfile_abi::Descr desc{};
        desc.type = hipfile_abi::kOpaqueFD;
        desc.handle.fd = fd;
        desc.fs_ops = nullptr;
        auto e = fn_hreg_(&out_fh, &desc);
        if (e.err != hipfile_abi::kSuccess) {
            err_out = std::string("hipFileHandleRegister failed: ") + fn_errstr_(e.err);
            return false;
        }
        extra_fhs_.push_back(out_fh);
        return true;
    }

    void deregister_fd(hipfile_abi::Handle fh) {
        if (!fh || !fn_hdereg_) return;
        auto it = std::find(extra_fhs_.begin(), extra_fhs_.end(), fh);
        if (it != extra_fhs_.end()) {
            extra_fhs_.erase(it);
            fn_hdereg_(fh);
        }
    }

    bool register_vram_buffer(const void* dev_base, size_t len, std::string& err_out) {
        if (!driver_open_ || !fn_breg_) { err_out = "hipFile driver not open"; return false; }
        auto e = fn_breg_(dev_base, len, 0);
        if (e.err != hipfile_abi::kSuccess) {
            err_out = std::string("hipFileBufRegister failed: ") + fn_errstr_(e.err);
            return false;
        }
        reg_bufs_.push_back(dev_base);
        return true;
    }

    void deregister_vram_buffer(const void* dev_base) {
        if (!dev_base || !fn_bdereg_) return;
        auto it = std::find(reg_bufs_.begin(), reg_bufs_.end(), dev_base);
        if (it != reg_bufs_.end()) {
            reg_bufs_.erase(it);
            (void)fn_bdereg_(dev_base);
        }
    }

    bool verify_strict_p2p_rw_stats(uint64_t& out_nvfs_rd, uint64_t& out_posix_rd,
                                    uint64_t& out_nvfs_wr, uint64_t& out_posix_wr) const {
        out_nvfs_rd = out_posix_rd = out_nvfs_wr = out_posix_wr = 0;
        if (!driver_open_ || !fn_stats_l3_) return false;
        hipfile_abi::StatsLevel3 s3{};
        auto e = fn_stats_l3_(&s3);
        if (e.err != hipfile_abi::kSuccess) return false;
        for (int g = 0; g < hipfile_abi::kMaxGpus; ++g) {
            out_nvfs_rd  += s3.per_gpu_stats[g].n_nvfs_reads;
            out_posix_rd += s3.per_gpu_stats[g].n_posix_reads;
            out_nvfs_wr  += s3.per_gpu_stats[g].n_nvfs_writes;
            out_posix_wr += s3.per_gpu_stats[g].n_posix_writes;
        }
        return (out_posix_rd == 0u && out_posix_wr == 0u && (out_nvfs_rd > 0u || out_nvfs_wr > 0u));
    }

    // Striped multi-MB direct NVMe <-> VRAM transfer (QD=16 x 4 MiB hits 13.7-14.05 GB/s on T710).
    // Requires `dev_base` registered via register_vram_buffer() and 4 KiB-aligned offsets/sizes.
    bool p2p_xfer_vram_striped(hipfile_abi::Handle fh, void* dev_base, int64_t dev_off,
                               uint64_t file_off, size_t bytes, bool is_write,
                               size_t stripe_bytes, uint32_t max_qd, int& err_out) {
        err_out = 0;
        if (!driver_open_ || !fh || !dev_base || bytes == 0u) {
            err_out = EINVAL;
            return false;
        }
        if ((file_off % kAlignBytes) != 0u || (bytes % kAlignBytes) != 0u ||
            (static_cast<uint64_t>(dev_off) % kAlignBytes) != 0u) {
            err_out = EINVAL;
            return false;
        }
        const size_t stripe = align_up(std::max<size_t>(stripe_bytes, kAlignBytes), kAlignBytes);
        const uint32_t qd = std::clamp<uint32_t>(max_qd, 1u, batch_active_ ? batch_cap_ : 1u);

        if (batch_active_ && inflight_ == 0) {
            std::vector<hipfile_abi::IOParams> params;
            params.reserve(qd);
            std::vector<hipfile_abi::IOEvents> evs(qd);
            size_t pos = 0u;
            while (pos < bytes) {
                params.clear();
                for (uint32_t q = 0u; q < qd && pos < bytes; ++q) {
                    const size_t len = std::min(stripe, bytes - pos);
                    hipfile_abi::IOParams p{};
                    p.mode                  = hipfile_abi::kBatch;
                    p.u.batch.devPtr_base   = dev_base;
                    p.u.batch.file_offset   = static_cast<int64_t>(file_off + pos);
                    p.u.batch.devPtr_offset = dev_off + static_cast<int64_t>(pos);
                    p.u.batch.size          = len;
                    p.fh                    = fh;
                    p.opcode                = is_write ? hipfile_abi::kBatchWrite : hipfile_abi::kBatchRead;
                    p.cookie                = reinterpret_cast<void*>(static_cast<uintptr_t>(len));
                    params.push_back(p);
                    pos += len;
                }
                const unsigned nsub = static_cast<unsigned>(params.size());
                auto se = fn_bsubmit_(batch_hdl_, nsub, params.data(), 0u);
                if (se.err != hipfile_abi::kSuccess) { err_out = se.err; return false; }
                unsigned done = 0u;
                while (done < nsub) {
                    unsigned nr = nsub - done;
                    auto ge = fn_bstatus_(batch_hdl_, 1u, &nr, evs.data(), nullptr);
                    if (ge.err != hipfile_abi::kSuccess) { err_out = ge.err; return false; }
                    for (unsigned i = 0u; i < nr; ++i) {
                        const size_t expect = static_cast<size_t>(reinterpret_cast<uintptr_t>(evs[i].cookie));
                        if (evs[i].status != hipfile_abi::kComplete || evs[i].ret != expect) {
                            err_out = EIO;
                            return false;
                        }
                    }
                    done += nr;
                }
            }
            stats_.p2p_reads += is_write ? 0u : 1u;
            if (!is_write) stats_.total_bytes_read += bytes;
            return true;
        }

        // Synchronous hipFileRead/hipFileWrite fallback
        if (is_write && !fn_write_) { err_out = ENOTSUP; return false; }
        size_t pos = 0u;
        while (pos < bytes) {
            const size_t len = std::min(stripe, bytes - pos);
            const ssize_t nb = is_write
                ? fn_write_(fh, dev_base, len, static_cast<off_t>(file_off + pos),
                            static_cast<off_t>(dev_off + static_cast<int64_t>(pos)))
                : fn_read_(fh, dev_base, len, static_cast<off_t>(file_off + pos),
                           static_cast<off_t>(dev_off + static_cast<int64_t>(pos)));
            if (nb != static_cast<ssize_t>(len)) {
                err_out = (nb == -1) ? (errno ? errno : EIO) : static_cast<int>(-nb);
                return false;
            }
            pos += len;
        }
        return true;
    }

    // Batched coalesced sparse run P2P read/write directly into registered VRAM (`dev_base + dev_offs[i]`).
    bool p2p_batch_runs(hipfile_abi::Handle fh, const CoalescedRun* runs, size_t n_runs,
                        size_t page_bytes, void* dev_base, const int64_t* dev_offs,
                        bool is_write, int& err_out) {
        err_out = 0;
        if (!driver_open_ || !fh || !dev_base || !runs || !dev_offs || n_runs == 0u) return true;
        const size_t max_sub = batch_active_ ? static_cast<size_t>(batch_cap_) : 1u;
        std::vector<hipfile_abi::IOParams> params;
        std::vector<hipfile_abi::IOEvents> evs(max_sub);

        size_t idx = 0u;
        while (idx < n_runs) {
            if (batch_active_ && inflight_ == 0) {
                params.clear();
                const size_t cnt = std::min(max_sub, n_runs - idx);
                params.reserve(cnt);
                for (size_t k = 0u; k < cnt; ++k) {
                    const CoalescedRun& r = runs[idx + k];
                    const size_t sz = static_cast<size_t>(r.num_pages) * page_bytes;
                    hipfile_abi::IOParams p{};
                    p.mode                  = hipfile_abi::kBatch;
                    p.u.batch.devPtr_base   = dev_base;
                    p.u.batch.file_offset   = static_cast<int64_t>(static_cast<uint64_t>(r.start_page) * page_bytes);
                    p.u.batch.devPtr_offset = dev_offs[idx + k];
                    p.u.batch.size          = sz;
                    p.fh                    = fh;
                    p.opcode                = is_write ? hipfile_abi::kBatchWrite : hipfile_abi::kBatchRead;
                    p.cookie                = reinterpret_cast<void*>(static_cast<uintptr_t>(sz));
                    params.push_back(p);
                }
                const unsigned nsub = static_cast<unsigned>(params.size());
                auto se = fn_bsubmit_(batch_hdl_, nsub, params.data(), 0u);
                if (se.err != hipfile_abi::kSuccess) { err_out = se.err; return false; }
                unsigned done = 0u;
                while (done < nsub) {
                    unsigned nr = nsub - done;
                    auto ge = fn_bstatus_(batch_hdl_, 1u, &nr, evs.data(), nullptr);
                    if (ge.err != hipfile_abi::kSuccess) { err_out = ge.err; return false; }
                    for (unsigned i = 0u; i < nr; ++i) {
                        const size_t expect = static_cast<size_t>(reinterpret_cast<uintptr_t>(evs[i].cookie));
                        if (evs[i].status != hipfile_abi::kComplete || evs[i].ret != expect) {
                            err_out = EIO;
                            return false;
                        }
                    }
                    done += nr;
                }
                idx += cnt;
            } else {
                const CoalescedRun& r = runs[idx];
                const size_t sz = static_cast<size_t>(r.num_pages) * page_bytes;
                const uint64_t foff = static_cast<uint64_t>(r.start_page) * page_bytes;
                if (!p2p_xfer_vram_striped(fh, dev_base, dev_offs[idx], foff, sz, is_write, sz, 1u, err_out))
                    return false;
                ++idx;
            }
        }
        return true;
    }

    bool verify_strict_p2p_stats(uint64_t& out_nvfs_reads, uint64_t& out_posix_reads) const {
        out_nvfs_reads = 0;
        out_posix_reads = 0;
        if (!driver_open_ || !fn_stats_l3_) return false;
        hipfile_abi::StatsLevel3 s3{};
        auto e = fn_stats_l3_(&s3);
        if (e.err != hipfile_abi::kSuccess) return false;
        for (int g = 0; g < hipfile_abi::kMaxGpus; ++g) {
            out_nvfs_reads  += s3.per_gpu_stats[g].n_nvfs_reads;
            out_posix_reads += s3.per_gpu_stats[g].n_posix_reads;
        }
        return (out_nvfs_reads > 0u && out_posix_reads == 0u);
    }

    bool open_store(int fd, size_t file_size, std::string& err_out) override {
        shutdown();
        if (fd < 0 || file_size == 0u) { err_out = "invalid fd/file_size"; return false; }
        if (!open_driver(err_out)) return false;

        hipfile_abi::Descr desc{};
        desc.type = hipfile_abi::kOpaqueFD;
        desc.handle.fd = fd;
        desc.fs_ops = nullptr;
        auto e = fn_hreg_(&fh_, &desc);
        if (e.err != hipfile_abi::kSuccess) {
            err_out = std::string("hipFileHandleRegister failed: ") + fn_errstr_(e.err);
            shutdown();
            return false;
        }
        file_size_ = file_size;
        opened_ = true;
        return true;
    }

    int submit_batch(const NvmeReadReq* reqs, int n_reqs, int& err_out) override {
        err_out = 0;
        if (!opened_ || !reqs || n_reqs <= 0) return 0;
        int submitted = 0;

        if (batch_active_) {
            const int avail = static_cast<int>(batch_cap_) - inflight_;
            const int count = std::min(n_reqs, std::max(0, avail));
            if (count <= 0) return 0;
            std::vector<hipfile_abi::IOParams> params;
            params.reserve(static_cast<size_t>(count));
            for (int i = 0; i < count; ++i) {
                const NvmeReadReq& r = reqs[i];
                if (!r.dst_vram || (r.file_off % kAlignBytes) != 0u ||
                    (r.aligned_bytes % kAlignBytes) != 0u || r.file_off + r.aligned_bytes > file_size_) {
                    err_out = EINVAL;
                    return -1;
                }
                const int slot = alloc_batch_meta();
                if (slot < 0) break;
                batch_meta_[static_cast<size_t>(slot)] = {true, r, mono_now_ns()};

                hipfile_abi::IOParams p{};
                p.mode                  = hipfile_abi::kBatch;
                p.u.batch.devPtr_base   = r.dst_vram;
                p.u.batch.file_offset   = static_cast<int64_t>(r.file_off);
                p.u.batch.devPtr_offset = r.dst_vram_off;
                p.u.batch.size          = r.aligned_bytes;
                p.fh                    = fh_;
                p.opcode                = hipfile_abi::kBatchRead;
                p.cookie                = reinterpret_cast<void*>(static_cast<uintptr_t>(slot + 1));
                params.push_back(p);
            }
            if (params.empty()) return 0;
            auto e = fn_bsubmit_(batch_hdl_, static_cast<unsigned>(params.size()), params.data(), 0u);
            if (e.err != hipfile_abi::kSuccess) {
                for (const auto& p : params) {
                    const size_t idx = static_cast<size_t>(reinterpret_cast<uintptr_t>(p.cookie) - 1u);
                    batch_meta_[idx].active = false;
                }
                err_out = e.err;
                return -1;
            }
            submitted = static_cast<int>(params.size());
            inflight_ += submitted;
            stats_.submitted_reqs += static_cast<uint64_t>(submitted);
            return submitted;
        }

        // Synchronous hipFileRead fallback when batch API is unavailable.
        for (int i = 0; i < n_reqs; ++i) {
            const NvmeReadReq& r = reqs[i];
            if (!r.dst_vram || (r.file_off % kAlignBytes) != 0u ||
                (r.aligned_bytes % kAlignBytes) != 0u || r.file_off + r.aligned_bytes > file_size_) {
                err_out = EINVAL;
                return submitted > 0 ? submitted : -1;
            }
            const uint64_t t0 = mono_now_ns();
            const ssize_t nb = fn_read_(fh_, r.dst_vram, r.aligned_bytes,
                                        static_cast<off_t>(r.file_off),
                                        static_cast<off_t>(r.dst_vram_off));
            const uint64_t lat = mono_now_ns() - t0;
            NvmeReadCompletion comp{};
            comp.req_id     = r.req_id;
            comp.user_tag   = r.user_tag;
            comp.slot_idx   = -1;
            comp.dev_ptr    = static_cast<uint8_t*>(r.dst_vram) + r.dst_vram_off;
            comp.bytes_read = (nb > 0) ? static_cast<uint32_t>(nb) : 0u;
            comp.latency_ns = lat;
            comp.err_no     = (nb == static_cast<ssize_t>(r.aligned_bytes))
                                  ? 0
                                  : (nb == -1 ? (errno ? errno : EIO) : static_cast<int32_t>(-nb));
            comp.used_p2p   = cfg_.strict_p2p && (comp.err_no == 0);
            ready_.push_back(comp);

            ++submitted;
            ++stats_.submitted_reqs;
            ++stats_.completed_reqs;
            ++stats_.p2p_reads;
            if (comp.err_no != 0) ++stats_.failed_reqs;
            else stats_.total_bytes_read += comp.bytes_read;
            stats_.sum_latency_ns += lat;
            if (lat > stats_.max_latency_ns) stats_.max_latency_ns = lat;
        }
        return submitted;
    }

    int poll_completions(NvmeReadCompletion* out, int max_out, int min_wait, int& err_out) override {
        err_out = 0;
        if (!opened_ || !out || max_out <= 0) return 0;
        int emitted = 0;
        while (emitted < max_out && ready_head_ < ready_.size()) {
            out[emitted++] = ready_[ready_head_++];
        }
        if (ready_head_ >= ready_.size()) { ready_.clear(); ready_head_ = 0u; }
        if (!batch_active_ || inflight_ <= 0 || emitted >= max_out) return emitted;

        unsigned nr = static_cast<unsigned>(std::min<int>(max_out - emitted, static_cast<int>(batch_cap_)));
        const unsigned min_nr = static_cast<unsigned>(std::clamp<int>(min_wait - emitted, 0, static_cast<int>(nr)));
        struct timespec ts{0, min_nr > 0u ? 10000000L : 0L};
        auto e = fn_bstatus_(batch_hdl_, min_nr, &nr, batch_events_.data(), min_nr > 0u ? nullptr : &ts);
        if (e.err != hipfile_abi::kSuccess) {
            err_out = e.err;
            return emitted > 0 ? emitted : -1;
        }
        const uint64_t now = mono_now_ns();
        for (unsigned i = 0u; i < nr; ++i) {
            const auto& ev = batch_events_[i];
            const size_t idx = static_cast<size_t>(reinterpret_cast<uintptr_t>(ev.cookie) - 1u);
            if (idx >= batch_meta_.size() || !batch_meta_[idx].active) continue;
            const auto meta = batch_meta_[idx];
            batch_meta_[idx].active = false;
            --inflight_;

            const ssize_t sret = static_cast<ssize_t>(ev.ret);
            const uint64_t lat = now - meta.submit_ns;
            NvmeReadCompletion comp{};
            comp.req_id     = meta.req.req_id;
            comp.user_tag   = meta.req.user_tag;
            comp.slot_idx   = -1;
            comp.dev_ptr    = static_cast<uint8_t*>(meta.req.dst_vram) + meta.req.dst_vram_off;
            comp.bytes_read = (ev.status == hipfile_abi::kComplete && sret > 0) ? static_cast<uint32_t>(sret) : 0u;
            comp.latency_ns = lat;
            comp.err_no     = (ev.status == hipfile_abi::kComplete && sret == static_cast<ssize_t>(meta.req.aligned_bytes))
                                  ? 0
                                  : (sret < 0 ? static_cast<int32_t>(-sret) : EIO);
            comp.used_p2p   = cfg_.strict_p2p && (comp.err_no == 0);
            out[emitted++] = comp;

            ++stats_.completed_reqs;
            ++stats_.p2p_reads;
            if (comp.err_no != 0) ++stats_.failed_reqs;
            else stats_.total_bytes_read += comp.bytes_read;
            stats_.sum_latency_ns += lat;
            if (lat > stats_.max_latency_ns) stats_.max_latency_ns = lat;
        }
        return emitted;
    }

    void release_slot(int) override {}
    int  inflight_count() const override { return inflight_; }

    TransportCaps caps() const override {
        TransportCaps c{};
        c.kind                 = TransportKind::kHipFileP2p;
        c.name                 = cfg_.strict_p2p ? "hipfile_ais_p2p_strict" : "hipfile_ais_compat";
        c.supports_direct_vram = true;
        c.zero_ddr5_bounce     = cfg_.strict_p2p;
        c.uses_sqpoll          = false;
        c.uses_registered_bufs = true;
        c.alignment_bytes      = static_cast<uint32_t>(kAlignBytes);
        c.chunk_bytes          = 4u * 1024u * 1024u;
        c.max_inflight_experts = batch_active_ ? batch_cap_ : 1u;
        c.slot_count           = 0u;
        c.slot_bytes           = 0u;
        return c;
    }

    TransportStats stats() const override { return stats_; }

    void shutdown() override {
        if (batch_active_ && fn_bdestr_ && batch_hdl_) {
            fn_bdestr_(batch_hdl_);
            batch_hdl_ = nullptr;
            batch_active_ = false;
        }
        for (const void* p : reg_bufs_) {
            if (fn_bdereg_) (void)fn_bdereg_(p);
        }
        reg_bufs_.clear();
        for (auto efh : extra_fhs_) {
            if (efh && fn_hdereg_) fn_hdereg_(efh);
        }
        extra_fhs_.clear();
        if (fh_ && fn_hdereg_) { fn_hdereg_(fh_); fh_ = nullptr; }
        if (driver_open_ && fn_close_) { (void)fn_close_(); driver_open_ = false; }
        if (lib_) { ::dlclose(lib_); lib_ = nullptr; }
        opened_ = false;
        inflight_ = 0;
        ready_.clear();
        ready_head_ = 0;
    }

private:
    struct BatchMeta {
        bool        active = false;
        NvmeReadReq req{};
        uint64_t    submit_ns = 0;
    };

    int alloc_batch_meta() noexcept {
        for (size_t i = 0; i < batch_meta_.size(); ++i) {
            if (!batch_meta_[i].active) return static_cast<int>(i);
        }
        return -1;
    }

    HipFileP2pConfig cfg_;
    void*            lib_         = nullptr;
    bool             driver_open_ = false;
    bool             opened_      = false;
    bool             batch_active_ = false;
    uint32_t         batch_cap_   = 0;
    int              inflight_    = 0;
    size_t           file_size_   = 0;
    hipfile_abi::Handle      fh_        = nullptr;
    hipfile_abi::BatchHandle batch_hdl_ = nullptr;
    std::vector<const void*>            reg_bufs_;
    std::vector<hipfile_abi::Handle>    extra_fhs_;
    std::vector<hipfile_abi::IOEvents>  batch_events_;
    std::vector<BatchMeta>              batch_meta_;
    std::vector<NvmeReadCompletion>     ready_;
    size_t                              ready_head_ = 0;
    TransportStats                      stats_{};

    hipfile_abi::Error (*fn_open_)(void) = nullptr;
    hipfile_abi::Error (*fn_close_)(void) = nullptr;
    hipfile_abi::Error (*fn_hreg_)(hipfile_abi::Handle*, hipfile_abi::Descr*) = nullptr;
    void               (*fn_hdereg_)(hipfile_abi::Handle) = nullptr;
    hipfile_abi::Error (*fn_breg_)(const void*, size_t, int) = nullptr;
    hipfile_abi::Error (*fn_bdereg_)(const void*) = nullptr;
    ssize_t            (*fn_read_)(hipfile_abi::Handle, void*, size_t, off_t, off_t) = nullptr;
    ssize_t            (*fn_write_)(hipfile_abi::Handle, const void*, size_t, off_t, off_t) = nullptr;
    hipfile_abi::Error (*fn_set_bool_)(hipfile_abi::BoolParam, bool) = nullptr;
    hipfile_abi::Error (*fn_get_ver_)(unsigned*, unsigned*, unsigned*) = nullptr;
    hipfile_abi::Error (*fn_stats_l3_)(hipfile_abi::StatsLevel3*) = nullptr;
    const char*        (*fn_errstr_)(int) = nullptr;
    hipfile_abi::Error (*fn_bsetup_)(hipfile_abi::BatchHandle*, unsigned) = nullptr;
    hipfile_abi::Error (*fn_bsubmit_)(hipfile_abi::BatchHandle, unsigned, hipfile_abi::IOParams*, unsigned) = nullptr;
    hipfile_abi::Error (*fn_bstatus_)(hipfile_abi::BatchHandle, unsigned, unsigned*, hipfile_abi::IOEvents*, struct timespec*) = nullptr;
    void               (*fn_bdestr_)(hipfile_abi::BatchHandle) = nullptr;
};

// ============================================================================================
// Backend C Stub: SpdkRebarTransportStub (Dedicated Raw NVMe VFIO -> ReBAR BAR0 Only)
// ============================================================================================
// Not viable on a shared OS/data NVMe controller (binding the controller to vfio-pci unmounts all
// partitions on that device). Provided as a clean drop-in placeholder if a dedicated raw NVMe
// drive is bound to vfio-pci.
class SpdkRebarTransportStub final : public INvmeExpertTransport {
public:
    bool open_store(int, size_t, std::string& err_out) override {
        err_out = "SpdkRebarTransportStub: unimplemented; requires a dedicated raw NVMe PCIe function bound to vfio-pci";
        return false;
    }
    int  submit_batch(const NvmeReadReq*, int, int& err_out) override { err_out = ENOTSUP; return -1; }
    int  poll_completions(NvmeReadCompletion*, int, int, int& err_out) override { err_out = ENOTSUP; return -1; }
    void release_slot(int) override {}
    int  inflight_count() const override { return 0; }
    TransportCaps caps() const override {
        TransportCaps c{};
        c.kind = TransportKind::kSpdkRebarStub;
        c.name = "spdk_vfio_rebar_stub";
        c.supports_direct_vram = true;
        c.zero_ddr5_bounce = true;
        return c;
    }
    TransportStats stats() const override { return TransportStats{}; }
    void shutdown() override {}
};

// ============================================================================================
// Stage 6 Wave 6.3: Process-Wide Refcounted HipFile Driver for Multi-Rank Parallel CardPager P2P
// ============================================================================================
// Shares one process-wide hipFileDriverOpen() across TP=2 CardPager instances while giving each
// rank its own lock-free hipfile_abi::BatchHandle, registered fd handle, and VRAM gather buffer.
class HipFileSharedDriver {
public:
    HipFileSharedDriver() = default;
    ~HipFileSharedDriver() { force_close(); }
    HipFileSharedDriver(const HipFileSharedDriver&) = delete;
    HipFileSharedDriver& operator=(const HipFileSharedDriver&) = delete;

    bool acquire(std::string& err_out) {
        std::lock_guard<std::mutex> lk(mu_);
        if (refcnt_ > 0) {
            ++refcnt_;
            return true;
        }
        std::string kreason;
        if (!HipFileP2pTransport::kernel_ais_ready(kreason)) {
            err_out = kreason;
            return false;
        }
        const char* candidates[] = {
            std::getenv("GX_HIPFILE_LIB"),
            "/opt/rocm/core-10.2/lib/libhipfile.so.0",
            "/opt/rocm/lib/libhipfile.so.0",
            "libhipfile.so.0",
        };
        for (const char* p : candidates) {
            if (!p || !p[0]) continue;
            lib_ = ::dlopen(p, RTLD_NOW | RTLD_LOCAL);
            if (lib_) break;
        }
        if (!lib_) {
            err_out = "dlopen(libhipfile.so.0) failed";
            return false;
        }
        auto sym = [&](auto& fn, const char* name) -> bool {
            void* s = ::dlsym(lib_, name);
            if (!s) { err_out = std::string("missing symbol ") + name; return false; }
            fn = reinterpret_cast<std::remove_reference_t<decltype(fn)>>(s);
            return true;
        };
        if (!sym(fn_open_, "hipFileDriverOpen") ||
            !sym(fn_close_, "hipFileDriverClose") ||
            !sym(fn_hreg_, "hipFileHandleRegister") ||
            !sym(fn_hdereg_, "hipFileHandleDeregister") ||
            !sym(fn_breg_, "hipFileBufRegister") ||
            !sym(fn_bdereg_, "hipFileBufDeregister") ||
            !sym(fn_read_, "hipFileRead") ||
            !sym(fn_set_bool_, "hipFileSetParameterBool") ||
            !sym(fn_stats_l3_, "hipFileGetStatsL3") ||
            !sym(fn_errstr_, "hipFileGetOpErrorString")) {
            ::dlclose(lib_);
            lib_ = nullptr;
            return false;
        }
        fn_bsetup_  = reinterpret_cast<decltype(fn_bsetup_)>(::dlsym(lib_, "hipFileBatchIOSetUp"));
        fn_bsubmit_ = reinterpret_cast<decltype(fn_bsubmit_)>(::dlsym(lib_, "hipFileBatchIOSubmit"));
        fn_bstatus_ = reinterpret_cast<decltype(fn_bstatus_)>(::dlsym(lib_, "hipFileBatchIOGetStatus"));
        fn_bdestr_  = reinterpret_cast<decltype(fn_bdestr_)>(::dlsym(lib_, "hipFileBatchIODestroy"));

        (void)fn_set_bool_(hipfile_abi::kParamAllowCompatMode, false);
        (void)fn_set_bool_(hipfile_abi::kParamUsePcip2pdma, true);
        (void)fn_set_bool_(hipfile_abi::kParamForceOdirectMode, true);
        (void)fn_set_bool_(hipfile_abi::kParamExecutionParallel, true);
        (void)fn_set_bool_(hipfile_abi::kParamPreferIOUring, true);

        auto e = fn_open_();
        if (e.err != hipfile_abi::kSuccess) {
            err_out = std::string("hipFileDriverOpen failed: ") + fn_errstr_(e.err);
            ::dlclose(lib_);
            lib_ = nullptr;
            return false;
        }
        refcnt_ = 1;
        return true;
    }

    void release() {
        std::lock_guard<std::mutex> lk(mu_);
        if (refcnt_ <= 0) return;
        --refcnt_;
        if (refcnt_ == 0) {
            if (fn_close_) (void)fn_close_();
            if (lib_) { ::dlclose(lib_); lib_ = nullptr; }
        }
    }

    bool register_fd(int fd, hipfile_abi::Handle& out_fh, std::string& err_out) {
        std::lock_guard<std::mutex> lk(mu_);
        out_fh = nullptr;
        if (refcnt_ <= 0 || !fn_hreg_ || fd < 0) return false;
        hipfile_abi::Descr desc{};
        desc.type = hipfile_abi::kOpaqueFD;
        desc.handle.fd = fd;
        auto e = fn_hreg_(&out_fh, &desc);
        if (e.err != hipfile_abi::kSuccess) {
            err_out = fn_errstr_(e.err);
            return false;
        }
        return true;
    }

    void deregister_fd(hipfile_abi::Handle fh) {
        std::lock_guard<std::mutex> lk(mu_);
        if (refcnt_ > 0 && fh && fn_hdereg_) fn_hdereg_(fh);
    }

    bool register_vram(const void* dev_base, size_t len, std::string& err_out) {
        std::lock_guard<std::mutex> lk(mu_);
        if (refcnt_ <= 0 || !fn_breg_ || !dev_base || len == 0u) return false;
        auto e = fn_breg_(dev_base, len, 0);
        if (e.err != hipfile_abi::kSuccess) {
            err_out = fn_errstr_(e.err);
            return false;
        }
        return true;
    }

    void deregister_vram(const void* dev_base) {
        std::lock_guard<std::mutex> lk(mu_);
        if (refcnt_ > 0 && dev_base && fn_bdereg_) (void)fn_bdereg_(dev_base);
    }

    bool create_batch(unsigned max_nr, hipfile_abi::BatchHandle& out_bh) {
        std::lock_guard<std::mutex> lk(mu_);
        out_bh = nullptr;
        if (refcnt_ <= 0 || !fn_bsetup_ || !fn_bsubmit_ || !fn_bstatus_ || !fn_bdestr_) return false;
        const unsigned cap = std::clamp<unsigned>(max_nr, 1u, hipfile_abi::kMaxBatchNr);
        auto e = fn_bsetup_(&out_bh, cap);
        return (e.err == hipfile_abi::kSuccess);
    }

    void destroy_batch(hipfile_abi::BatchHandle bh) {
        std::lock_guard<std::mutex> lk(mu_);
        if (refcnt_ > 0 && bh && fn_bdestr_) fn_bdestr_(bh);
    }

    // Lock-free per-rank coalesced P2P batch read into registered VRAM `dev_base`.
    bool batch_read_runs(hipfile_abi::BatchHandle bh, unsigned batch_cap, hipfile_abi::Handle fh,
                         uint64_t layer_file_base, const CoalescedRun* runs, size_t n_runs,
                         size_t page_bytes, void* dev_base, const int64_t* dev_offs, int& err_out) {
        err_out = 0;
        if (!fh || !dev_base || !runs || !dev_offs || n_runs == 0u) return true;
        if (bh && fn_bsubmit_ && fn_bstatus_ && batch_cap > 0u) {
            const size_t max_sub = std::min<size_t>(static_cast<size_t>(batch_cap),
                                                    static_cast<size_t>(hipfile_abi::kMaxBatchNr));
            hipfile_abi::IOParams params[hipfile_abi::kMaxBatchNr];
            hipfile_abi::IOEvents evs[hipfile_abi::kMaxBatchNr];
            size_t idx = 0u;
            while (idx < n_runs) {
                const size_t cnt = std::min(max_sub, n_runs - idx);
                for (size_t k = 0u; k < cnt; ++k) {
                    const CoalescedRun& r = runs[idx + k];
                    const size_t sz = static_cast<size_t>(r.num_pages) * page_bytes;
                    hipfile_abi::IOParams& p = params[k];
                    p = hipfile_abi::IOParams{};
                    p.mode                  = hipfile_abi::kBatch;
                    p.u.batch.devPtr_base   = dev_base;
                    p.u.batch.file_offset   = static_cast<int64_t>(layer_file_base + static_cast<uint64_t>(r.start_page) * page_bytes);
                    p.u.batch.devPtr_offset = dev_offs[idx + k];
                    p.u.batch.size          = sz;
                    p.fh                    = fh;
                    p.opcode                = hipfile_abi::kBatchRead;
                    p.cookie                = reinterpret_cast<void*>(static_cast<uintptr_t>(sz));
                }
                const unsigned nsub = static_cast<unsigned>(cnt);
                auto se = fn_bsubmit_(bh, nsub, params, 0u);
                if (se.err != hipfile_abi::kSuccess) { err_out = se.err; return false; }
                unsigned done = 0u;
                while (done < nsub) {
                    unsigned nr = nsub - done;
                    auto ge = fn_bstatus_(bh, 1u, &nr, evs, nullptr);
                    if (ge.err != hipfile_abi::kSuccess) { err_out = ge.err; return false; }
                    for (unsigned i = 0u; i < nr; ++i) {
                        const size_t expect = static_cast<size_t>(reinterpret_cast<uintptr_t>(evs[i].cookie));
                        if (evs[i].status != hipfile_abi::kComplete || evs[i].ret != expect) {
                            err_out = EIO;
                            return false;
                        }
                    }
                    done += nr;
                }
                idx += cnt;
            }
            return true;
        }
        for (size_t i = 0u; i < n_runs; ++i) {
            const CoalescedRun& r = runs[i];
            const size_t sz = static_cast<size_t>(r.num_pages) * page_bytes;
            const off_t foff = static_cast<off_t>(layer_file_base + static_cast<uint64_t>(r.start_page) * page_bytes);
            const ssize_t nb = fn_read_(fh, dev_base, sz, foff, static_cast<off_t>(dev_offs[i]));
            if (nb != static_cast<ssize_t>(sz)) {
                err_out = (nb == -1) ? (errno ? errno : EIO) : static_cast<int>(-nb);
                return false;
            }
        }
        return true;
    }

    // NV-W1 ([N6] DualPath): Non-blocking async HipFile batch submit + wait split so CPU worker
    // threads reclaim AVX-512 compute cores during NVMe P2P DMA and strictly complete DMA before
    // TP=2 peer BAR all-reduce windows.
    struct AsyncBatchState {
        hipfile_abi::BatchHandle bh        = nullptr;
        unsigned                 submitted = 0u;
        bool                     active    = false;
        bool                     sync_done = false;
        int                      sync_err  = 0;
    };

    bool batch_submit_runs_async(hipfile_abi::BatchHandle bh, unsigned batch_cap,
                                 hipfile_abi::Handle fh, uint64_t layer_file_base,
                                 const CoalescedRun* runs, size_t n_runs,
                                 size_t page_bytes, void* dev_base,
                                 const int64_t* dev_offs, AsyncBatchState& state_out,
                                 int& err_out) {
        err_out = 0;
        state_out = AsyncBatchState{};
        if (!fh || !dev_base || !runs || !dev_offs || n_runs == 0u) return true;
        const size_t max_sub = std::min<size_t>(static_cast<size_t>(batch_cap),
                                                static_cast<size_t>(hipfile_abi::kMaxBatchNr));
        if (bh && fn_bsubmit_ && fn_bstatus_ && max_sub > 0u && n_runs <= max_sub) {
            hipfile_abi::IOParams params[hipfile_abi::kMaxBatchNr];
            for (size_t k = 0u; k < n_runs; ++k) {
                const CoalescedRun& r = runs[k];
                const size_t sz = static_cast<size_t>(r.num_pages) * page_bytes;
                hipfile_abi::IOParams& p = params[k];
                p = hipfile_abi::IOParams{};
                p.mode                  = hipfile_abi::kBatch;
                p.u.batch.devPtr_base   = dev_base;
                p.u.batch.file_offset   = static_cast<int64_t>(
                    layer_file_base + static_cast<uint64_t>(r.start_page) * page_bytes);
                p.u.batch.devPtr_offset = dev_offs[k];
                p.u.batch.size          = sz;
                p.fh                    = fh;
                p.opcode                = hipfile_abi::kBatchRead;
                p.cookie                = reinterpret_cast<void*>(static_cast<uintptr_t>(sz));
            }
            const unsigned nsub = static_cast<unsigned>(n_runs);
            auto se = fn_bsubmit_(bh, nsub, params, 0u);
            if (se.err != hipfile_abi::kSuccess) {
                err_out = se.err;
                return false;
            }
            state_out.bh        = bh;
            state_out.submitted = nsub;
            state_out.active    = true;
            state_out.sync_done = false;
            state_out.sync_err  = 0;
            return true;
        }
        // Fallback when n_runs > batch_cap or batch API unavailable: execute synchronously now.
        const bool ok = batch_read_runs(bh, batch_cap, fh, layer_file_base, runs, n_runs,
                                        page_bytes, dev_base, dev_offs, err_out);
        state_out.active    = true;
        state_out.sync_done = true;
        state_out.sync_err  = ok ? 0 : (err_out ? err_out : EIO);
        return ok;
    }

    bool batch_wait_async(AsyncBatchState& st, int& err_out) {
        err_out = 0;
        if (!st.active) return true;
        if (st.sync_done) {
            err_out = st.sync_err;
            st = AsyncBatchState{};
            return (err_out == 0);
        }
        if (!st.bh || !fn_bstatus_ || st.submitted == 0u) {
            st = AsyncBatchState{};
            return true;
        }
        hipfile_abi::IOEvents evs[hipfile_abi::kMaxBatchNr];
        unsigned done = 0u;
        int first_err = 0;
        while (done < st.submitted) {
            unsigned nr = st.submitted - done;
            auto ge = fn_bstatus_(st.bh, 1u, &nr, evs, nullptr);
            if (ge.err != hipfile_abi::kSuccess) {
                first_err = ge.err;
                break;
            }
            for (unsigned i = 0u; i < nr; ++i) {
                const size_t expect = static_cast<size_t>(reinterpret_cast<uintptr_t>(evs[i].cookie));
                if (evs[i].status != hipfile_abi::kComplete || evs[i].ret != expect) {
                    if (first_err == 0) first_err = EIO;
                }
            }
            done += nr;
        }
        st = AsyncBatchState{};
        err_out = first_err;
        return (first_err == 0);
    }

    bool get_l3_read_stats(uint64_t& out_nvfs_rd, uint64_t& out_posix_rd) {
        std::lock_guard<std::mutex> lk(mu_);
        out_nvfs_rd = out_posix_rd = 0u;
        if (refcnt_ <= 0 || !fn_stats_l3_) return false;
        hipfile_abi::StatsLevel3 s3{};
        if (fn_stats_l3_(&s3).err != hipfile_abi::kSuccess) return false;
        for (int g = 0; g < hipfile_abi::kMaxGpus; ++g) {
            out_nvfs_rd  += s3.per_gpu_stats[g].n_nvfs_reads;
            out_posix_rd += s3.per_gpu_stats[g].n_posix_reads;
        }
        return true;
    }

private:
    void force_close() {
        std::lock_guard<std::mutex> lk(mu_);
        if (refcnt_ > 0 && fn_close_) (void)fn_close_();
        if (lib_) { ::dlclose(lib_); lib_ = nullptr; }
        refcnt_ = 0;
    }

    std::mutex mu_;
    int        refcnt_ = 0;
    void*      lib_    = nullptr;
    hipfile_abi::Error (*fn_open_)(void) = nullptr;
    hipfile_abi::Error (*fn_close_)(void) = nullptr;
    hipfile_abi::Error (*fn_hreg_)(hipfile_abi::Handle*, hipfile_abi::Descr*) = nullptr;
    void               (*fn_hdereg_)(hipfile_abi::Handle) = nullptr;
    hipfile_abi::Error (*fn_breg_)(const void*, size_t, int) = nullptr;
    hipfile_abi::Error (*fn_bdereg_)(const void*) = nullptr;
    ssize_t            (*fn_read_)(hipfile_abi::Handle, void*, size_t, off_t, off_t) = nullptr;
    hipfile_abi::Error (*fn_set_bool_)(hipfile_abi::BoolParam, bool) = nullptr;
    hipfile_abi::Error (*fn_stats_l3_)(hipfile_abi::StatsLevel3*) = nullptr;
    const char*        (*fn_errstr_)(int) = nullptr;
    hipfile_abi::Error (*fn_bsetup_)(hipfile_abi::BatchHandle*, unsigned) = nullptr;
    hipfile_abi::Error (*fn_bsubmit_)(hipfile_abi::BatchHandle, unsigned, hipfile_abi::IOParams*, unsigned) = nullptr;
    hipfile_abi::Error (*fn_bstatus_)(hipfile_abi::BatchHandle, unsigned, unsigned*, hipfile_abi::IOEvents*, struct timespec*) = nullptr;
    void               (*fn_bdestr_)(hipfile_abi::BatchHandle) = nullptr;
};

static inline HipFileSharedDriver& shared_hipfile_driver() {
    static HipFileSharedDriver inst;
    return inst;
}

#endif  // !defined(__HIP_DEVICE_COMPILE__) && defined(__linux__)

}  // namespace nvme
}  // namespace gx
