// kv_tier3_pager.hpp - Phase 4B 3-Tier NVMe KV Pager + Shared Coherent Doorbell Ring (§44.57, §48.4f)
//
// Write-safety invariants (§48.4f NVMe KV Write-Safety Fixup):
//   - NV-1 / NV-2: Per-page `persisted` bitmap (device + host) guarantees every committed page is
//     written to NVMe at most once. Reloaded or already-persisted victims drop clean (0 B written).
//   - NV-3: Speculative draft isolation. `tp2_batch.hip` passes `is_spec=1`, gating dirty writeback
//     strictly on `(old_pg + 1) * 8 <= committed_pos`. Draft pages stay in VRAM scratch until
//     accepted & committed; stale rejected draft pages (`old_pg > cur_pg`) drop clean (0 B written).
//   - NV-4: Resident-tier silence. No eager write-through flush on decode; pure VRAM-resident steps
//     trigger zero evictions, zero doorbells, and 0 B written to NVMe.
//   - NV-5: >= 4 KiB aligned O_DIRECT writes, batched to >= 64 KiB (16+ contiguous pages, up to 1 MiB)
//     via proactive contiguous dirty-victim sweep; zero per-token fsync().
//   - NV-7: Dynamic OS-drive guard via stat(existing_ancestor).st_dev -> /sys/dev/block/<maj>:<min>
//     rejecting root '/' and any partition of the physical OS root disk BEFORE mkdir_p, plus statvfs.
//   - NV-8: Checked I/O ordering — host never acks GPU / GPU never overwrites source VRAM slot before
//     full-byte checked pwrite completes; any short write, ENOSPC, or pread failure latches sticky
//     `io_error` -> GPU `*errflag = 1` (zero silent corruption, zero hangs, 0 gcvm).
//
// All host & device symbols live in namespace gxt3 so tp2_fast_decode.hip / tp2_forward.hip /
// tp2_batch.hip / tp2_prefill.hip can include it once cleanly without namespace collisions.
#pragma once

#include <dirent.h>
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
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#include <hip/hip_runtime.h>

#include "serve/kv_tier3_v03_batch.hpp"

namespace gxt3 {

static constexpr int kPageToks = 8;
static constexpr size_t kAlignBytes = 4096;
static constexpr size_t kPageBytes = kAlignBytes;  // alias for 4 KiB O_DIRECT alignment unit
static constexpr int kQsaLayers = ::gx::ActiveSpec::kQsaLayers;    // 12 (QFN), 10 (35B)
static constexpr int kLocKvHeads = ::gx::ActiveSpec::kLocKvHeads;  // 1 (TP=2), 2 (TP=1)
static constexpr size_t kHeadDim = (size_t)::gx::ActiveSpec::kQsaHeadDim;  // 256
// Max on-disk/staging bytes per 8-token page (4 KiB TP=2; 8 KiB TP=1 int8; 4 KiB TP=1 nvfp4/HD=128).
static constexpr size_t kRawPageBytes =
    (size_t)kPageToks * (size_t)kLocKvHeads * kHeadDim * 2u;
static constexpr size_t kMaxPageBytes =
    ((kRawPageBytes + kAlignBytes - 1u) / kAlignBytes) * kAlignBytes;
static_assert((kMaxPageBytes % kAlignBytes) == 0, "kMaxPageBytes must be 4 KiB aligned");
static constexpr int kMaxTokPages = 520;   // > 512 top-blocks + cur_pg (single-token probe / chunk cap)
static constexpr int kMaxMissPages = 4096; // §52.1: 8x batched prefill doorbell capacity (~32-64 MiB/card)
static constexpr int kMinVramPages = 528;  // >= 4,224 tok (> 513 worst-case sparse pages/step)
static constexpr int kFlushBatchMin = 16;   // 16 pages = 64 KiB (4K) / 128 KiB (8K) min batch target
static constexpr int kMaxWriteRun = 512;    // Stage 6 Wave 6.3: 512 pages = 2 MiB (4K) / 4 MiB (8K) max run
static constexpr int kGatherVramBytes = 4 * 1024 * 1024; // Stage 6 Wave 6.3: 4 MiB/card transient VRAM gather scratchpad (1024x4K or 512x8K)

enum DoorbellOp : uint32_t {
    kOpNone = 0,
    kOpKvFetch = 1,
    kOpKvEvictFlush = 2,
    kOpShutdown = 3,
    kOpReservedCpuMoeCold = 4,  // Reserved for §45 7800X3D AVX-512 cold-expert branch
    kOpKvEvictAndFetch = 5
};

// Shared coherent GPU<->CPU doorbell & staging ring (one per card).
struct alignas(4096) CoherentDoorbell {
    alignas(64) uint32_t req_epoch;
    alignas(64) uint32_t ack_epoch;
    alignas(64) uint32_t req_op;
    uint32_t req_layer;
    uint32_t req_count;
    uint32_t evict_count;
    alignas(64) uint32_t committed_pos;      // Monotonic committed token count (gates dirty writeback)
    alignas(64) uint32_t io_error;           // Sticky errno on any pwrite/pread failure
    alignas(64) uint32_t spec_dropped_pages; // Stale rejected draft pages dropped cleanly (0 B)
    uint32_t miss_page_ids[kMaxMissPages];
    uint32_t target_slots[kMaxMissPages];
    uint32_t evict_page_ids[kMaxMissPages];
    uint32_t evict_slots[kMaxMissPages];
    uint8_t evict_drop[kMaxMissPages];
    alignas(64) int8_t* gather_vram;             // Stage 6 Wave 6.3: GPU VRAM gather scratchpad (0 B added to Args!)
    int32_t stage_vram_idx[kMaxMissPages];       // >=0: page index inside gather_vram (HipFile P2P); <0: stage_kv[k]
    alignas(64) uint32_t pending_cur_cnt;        // v0.3.0 P1: pending cur_pgs waiting on dirty victim flush (0 B added to Args!)
    int32_t pending_cur_pgs[gxt3_v03::kP1MaxPendingCur];
    int32_t pending_cur_slots[gxt3_v03::kP1MaxPendingCur];
    alignas(64) uint32_t delta_sel_pages;        // v0.3.0 P2A: unique selected non-cur_pg pages in doorbell window
    uint32_t delta_vram_hits;                    // v0.3.0 P2A: Tier-1 VRAM hits in doorbell window
    uint32_t last_cur_pg_hint;                   // v0.3.0 P2A: cur_hi page hint for DramLru hot-zone protection
    uint32_t delta_pad0;
    uint64_t zero_db_sel_pages;                  // v0.3.0 P2A: cumulative 0-doorbell selected pages
    uint64_t zero_db_vram_hits;                  // v0.3.0 P2A: cumulative 0-doorbell VRAM hits
    alignas(4096) int8_t stage_kv[kMaxMissPages][kMaxPageBytes];  // pre-registered read staging
    alignas(4096) int8_t evict_kv[kMaxMissPages][kMaxPageBytes];  // dirty writeback staging
};

static_assert((offsetof(CoherentDoorbell, stage_kv) % 4096) == 0, "stage_kv must be 4 KiB aligned");
static_assert((offsetof(CoherentDoorbell, evict_kv) % 4096) == 0, "evict_kv must be 4 KiB aligned");

// Per-card GPU-side Tier-1 page table & clock-eviction metadata (passed inside Args).
struct KvPagerDev {
    CoherentDoorbell* ring;      // Device alias of CoherentDoorbell (nullptr = pager disabled)
    int32_t* page_slot;          // [12][max_pages]: page -> Tier-1 slot, -1 cold, -2 claim in-flight
    int32_t* slot_owner;         // [12][vram_pages]: Tier-1 slot -> page, or -1 if empty
    uint32_t* slot_stamp;        // [12][vram_pages]: last-use step stamp (protects active pages)
    uint8_t* page_persisted;     // [12][max_pages]: 0=dirty, 1=persisted on NVMe, 2=flush in-flight
    uint32_t* victim_cur;        // [12]: circular clock hand per QSA layer
    uint32_t* step_ctr;          // [12]: monotonic step stamp per QSA layer
    uint32_t* epoch_ctr;         // [1]: monotonic doorbell epoch counter (never reset while running)
    int32_t* last_miss_cnt;      // [12]: saved miss count from probe for wait_install
    int32_t* last_evict_cnt;     // [12]: saved dirty-evict count from probe for wait_install
    int32_t* last_cur_slot;      // [12]: pending slot for cur_pg (-1 if already bound)
    int32_t* last_cur_pg;        // [12]: cur_pg waiting on dirty victim eviction
    uint32_t* last_req_ep;       // [12]: saved epoch from probe for wait_install
    int32_t vram_pages;          // Tier-1 capacity per QSA layer (kv_res / 8, >= 528)
    int32_t max_pages;           // (kv_max + 7) / 8
    int32_t timeout_us;          // Watchdog limit (default 10000000 us = 10 s, env GX_KV_T3_TIMEOUT_US)
    uint32_t half_page_bytes;    // K-only (or V-only) bytes per 8-tok page (1024/2048/4096)
    uint32_t page_bytes;         // 4 KiB-aligned backing/LRU bytes per page (4096 or 8192)
};

// ---------------------------------------------------------------- Dynamic OS-drive & FS safety guard
static inline std::string resolve_block_node(dev_t dev) {
    const unsigned maj = major(dev);
    const unsigned min = minor(dev);
    if (maj == 0) return "";  // virtual/anonymous filesystem (e.g. tmpfs)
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
    // Unwrap single-slave device-mapper / LUKS / LVM containers to the underlying whole disk.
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
    if (maj == 0) return "";  // virtual/anonymous filesystem (e.g. tmpfs)
    char sys_path[128];
    std::snprintf(sys_path, sizeof(sys_path), "/sys/dev/block/%u:%u", maj, min);
    return resolve_block_disk_sys(sys_path, 0);
}

static inline bool is_forbidden_fs_magic(unsigned long ft, std::string& fs_name) {
    if (ft == 0x5346544eUL) { fs_name = "NTFS"; return true; }
    if (ft == 0x7366746eUL) { fs_name = "NTFS3"; return true; }
    if (ft == 0x65735546UL) { fs_name = "FUSE/NTFS"; return true; }
    if (ft == 0x4d44UL)     { fs_name = "VFAT/FAT32"; return true; }
    return false;
}

static inline bool is_forbidden_fs_type(const std::string& path, std::string& fs_name) {
    struct statfs sf{};
    if (::statfs(path.c_str(), &sf) != 0) return false;
    return is_forbidden_fs_magic((unsigned long)sf.f_type, fs_name);
}

// Pure whole-disk OS-drive policy check (also directly unit-testable in --kv-guard-selftest).
static inline bool kv_dev_policy_check(
    dev_t cur_dev, const std::string& cur_node, const std::string& cur_disk,
    dev_t root_dev, const std::string& root_node, const std::string& root_disk,
    bool has_boot, dev_t boot_dev, const std::string& boot_node, const std::string& boot_disk,
    bool has_efi, dev_t efi_dev, const std::string& efi_node, const std::string& efi_disk,
    bool is_tmp_test, const std::string& label, std::string& err) {
    if (has_efi && (cur_dev == efi_dev ||
                    (!efi_node.empty() && !cur_node.empty() && cur_node == efi_node) ||
                    (!efi_disk.empty() && !cur_disk.empty() && cur_disk == efi_disk))) {
        err = "refusing to place NVMe KV storage on /boot/efi OS drive (" +
              (!cur_disk.empty() ? cur_disk : label) + ")";
        return false;
    }
    if (!is_tmp_test) {
        if (cur_dev == root_dev ||
            (!root_node.empty() && !cur_node.empty() && cur_node == root_node) ||
            (!root_disk.empty() && !cur_disk.empty() && cur_disk == root_disk)) {
            err = "refusing to place NVMe KV storage on OS root whole-disk (" +
                  (!cur_disk.empty() ? cur_disk : label) + ")";
            return false;
        }
        if (has_boot && (cur_dev == boot_dev ||
                         (!boot_node.empty() && !cur_node.empty() && cur_node == boot_node) ||
                         (!boot_disk.empty() && !cur_disk.empty() && cur_disk == boot_disk))) {
            err = "refusing to place NVMe KV storage on /boot whole-disk (" +
                  (!cur_disk.empty() ? cur_disk : label) + ")";
            return false;
        }
    }
    return true;
}

static inline bool mkdir_p(const std::string& dir) {
    if (dir.empty()) return false;
    std::string cur;
    size_t i = 0;
    if (dir[0] == '/') {
        cur = "/";
        i = 1;
    }
    while (i < dir.size()) {
        size_t j = dir.find('/', i);
        if (j == std::string::npos) j = dir.size();
        if (j > i) {
            if (!cur.empty() && cur.back() != '/') cur.push_back('/');
            cur.append(dir, i, j - i);
            if (::mkdir(cur.c_str(), 0755) != 0 && errno != EEXIST) return false;
        }
        i = j + 1;
    }
    struct stat st{};
    return ::stat(dir.c_str(), &st) == 0 && S_ISDIR(st.st_mode);
}

static inline std::string find_existing_ancestor(const std::string& dir) {
    std::string cur = dir;
    if (!cur.empty() && cur[0] != '/') {
        char cwd[PATH_MAX];
        if (::getcwd(cwd, sizeof(cwd)) != nullptr) {
            cur = std::string(cwd) + "/" + cur;
        }
    }
    while (cur.size() > 1 && cur.back() == '/') cur.pop_back();
    struct stat st{};
    while (!cur.empty() && ::stat(cur.c_str(), &st) != 0) {
        const size_t sl = cur.rfind('/');
        if (sl == std::string::npos) {
            cur = ".";
            break;
        }
        if (sl == 0) {
            cur = "/";
            break;
        }
        cur.resize(sl);
    }
    return cur.empty() ? std::string("/") : cur;
}

static inline bool kv_dir_is_safe(const std::string& dir, bool allow_tmp_selftest,
                                  std::string& err, bool create_dir = true) {
    if (dir.empty()) {
        err = "empty directory";
        return false;
    }
    auto has_dotdot_segment = [](const std::string& p) -> bool {
        size_t i = 0;
        while (i < p.size()) {
            while (i < p.size() && p[i] == '/') ++i;
            size_t j = i;
            while (j < p.size() && p[j] != '/') ++j;
            if (j - i == 2 && p[i] == '.' && p[i + 1] == '.') return true;
            i = j;
        }
        return false;
    };
    if (has_dotdot_segment(dir)) {
        err = "refusing to place NVMe KV storage on path containing '..' (" + dir + ")";
        return false;
    }
    const bool is_tmp_test =
        allow_tmp_selftest &&
        (dir.rfind("/tmp/gxkv_selftest", 0) == 0 || dir.rfind("/tmp/cg_", 0) == 0);
    struct stat st_root{};
    if (::stat("/", &st_root) != 0) {
        err = "stat('/') failed";
        return false;
    }
    const std::string root_node = resolve_block_node(st_root.st_dev);
    const std::string root_disk = resolve_block_disk(st_root.st_dev);
    struct stat st_boot{};
    const bool has_boot = (::stat("/boot", &st_boot) == 0 && major(st_boot.st_dev) != 0);
    const std::string boot_node = has_boot ? resolve_block_node(st_boot.st_dev) : std::string();
    const std::string boot_disk = has_boot ? resolve_block_disk(st_boot.st_dev) : std::string();
    struct stat st_efi{};
    const bool has_efi = (::stat("/boot/efi", &st_efi) == 0 && major(st_efi.st_dev) != 0);
    const std::string efi_node = has_efi ? resolve_block_node(st_efi.st_dev) : std::string();
    const std::string efi_disk = has_efi ? resolve_block_disk(st_efi.st_dev) : std::string();

    auto check_dev = [&](const struct stat& st_cur, const std::string& label) -> bool {
        const std::string cur_disk = resolve_block_disk(st_cur.st_dev);
        const std::string cur_node = resolve_block_node(st_cur.st_dev);
        std::string bad_fs;
        if (is_forbidden_fs_type(label, bad_fs)) {
            err = "refusing to place NVMe KV storage on " + bad_fs + " filesystem (" + label + ")";
            return false;
        }
        return kv_dev_policy_check(st_cur.st_dev, cur_node, cur_disk,
                                   st_root.st_dev, root_node, root_disk,
                                   has_boot, st_boot.st_dev, boot_node, boot_disk,
                                   has_efi, st_efi.st_dev, efi_node, efi_disk,
                                   is_tmp_test, label, err);
    };

    // Check longest existing ancestor BEFORE creating any directory so an unsafe path
    // never touches the OS root mount or any sibling partition on the OS whole-disk.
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
    if (::statvfs(vfs_path->c_str(), &sv) != 0) {
        err = "statvfs failed";
        return false;
    }
    const uint64_t free_bytes = (uint64_t)sv.f_bavail * (uint64_t)sv.f_frsize;
    const char* small_env = std::getenv("GX_KV_ALLOW_SMALL_FS");
    const bool allow_small = (small_env != nullptr && std::atoi(small_env) != 0);
    const uint64_t min_bytes = is_tmp_test ? (256ULL << 20)
                                           : (allow_small ? (1ULL << 20) : (4ULL << 30));
    if (free_bytes < min_bytes) {
        err = "insufficient free space on " + dir + " (" +
              std::to_string(free_bytes >> 20) + " MiB free < " +
              std::to_string(min_bytes >> 20) + " MiB required)";
        return false;
    }
    return true;
}

static inline bool pwrite_all_checked(int fd, const void* buf, size_t n, uint64_t off,
                                      int& err_out) {
    const uint8_t* p = (const uint8_t*)buf;
    size_t done = 0;
    while (done < n) {
        const ssize_t w = ::pwrite(fd, p + done, n - done, (off_t)(off + done));
        if (w < 0) {
            if (errno == EINTR) continue;
            err_out = errno ? errno : EIO;
            return false;
        }
        if (w == 0) {
            err_out = ENOSPC;
            return false;
        }
        done += (size_t)w;
    }
    return true;
}

static inline bool pread_all_checked(int fd, void* buf, size_t n, uint64_t off, int& err_out) {
    uint8_t* p = (uint8_t*)buf;
    size_t done = 0;
    while (done < n) {
        const ssize_t r = ::pread(fd, p + done, n - done, (off_t)(off + done));
        if (r < 0) {
            if (errno == EINTR) continue;
            err_out = errno ? errno : EIO;
            return false;
        }
        if (r == 0) {
            err_out = EIO;
            return false;
        }
        done += (size_t)r;
    }
    return true;
}

// ---------------------------------------------------------------- raw-syscall io_uring wrapper
struct RawIoUring {
    int ring_fd = -1;
    bool active = false;
    bool buf_registered = false;
    uint32_t sq_entries = 0;
    uint32_t cq_entries = 0;
    size_t sq_ring_sz = 0;
    size_t cq_ring_sz = 0;
    size_t sqes_sz = 0;
    void* sq_ring_ptr = nullptr;
    void* cq_ring_ptr = nullptr;
    struct io_uring_sqe* sqes = nullptr;

    uint32_t* sq_head = nullptr;
    uint32_t* sq_tail = nullptr;
    uint32_t* sq_mask = nullptr;
    uint32_t* sq_array = nullptr;

    uint32_t* cq_head = nullptr;
    uint32_t* cq_tail = nullptr;
    uint32_t* cq_mask = nullptr;
    struct io_uring_cqe* cqes = nullptr;

    bool init(uint32_t entries, void* reg_buf, size_t reg_len) {
        close_ring();
        struct io_uring_params p{};
        ring_fd = (int)syscall(__NR_io_uring_setup, entries, &p);
        if (ring_fd < 0) return false;

        sq_entries = p.sq_entries;
        cq_entries = p.cq_entries;
        sq_ring_sz = p.sq_off.array + p.sq_entries * sizeof(uint32_t);
        cq_ring_sz = p.cq_off.cqes + p.cq_entries * sizeof(struct io_uring_cqe);
        if (p.features & IORING_FEAT_SINGLE_MMAP) {
            if (cq_ring_sz > sq_ring_sz) sq_ring_sz = cq_ring_sz;
            cq_ring_sz = sq_ring_sz;
        }
        sq_ring_ptr = ::mmap(nullptr, sq_ring_sz, PROT_READ | PROT_WRITE,
                             MAP_SHARED | MAP_POPULATE, ring_fd, IORING_OFF_SQ_RING);
        if (sq_ring_ptr == MAP_FAILED) {
            sq_ring_ptr = nullptr;
            close_ring();
            return false;
        }
        if (p.features & IORING_FEAT_SINGLE_MMAP) {
            cq_ring_ptr = sq_ring_ptr;
        } else {
            cq_ring_ptr = ::mmap(nullptr, cq_ring_sz, PROT_READ | PROT_WRITE,
                                 MAP_SHARED | MAP_POPULATE, ring_fd, IORING_OFF_CQ_RING);
            if (cq_ring_ptr == MAP_FAILED) {
                cq_ring_ptr = nullptr;
                close_ring();
                return false;
            }
        }
        sqes_sz = p.sq_entries * sizeof(struct io_uring_sqe);
        sqes = (struct io_uring_sqe*)::mmap(nullptr, sqes_sz, PROT_READ | PROT_WRITE,
                                            MAP_SHARED | MAP_POPULATE, ring_fd, IORING_OFF_SQES);
        if (sqes == MAP_FAILED) {
            sqes = nullptr;
            close_ring();
            return false;
        }

        uint8_t* sb = (uint8_t*)sq_ring_ptr;
        uint8_t* cb = (uint8_t*)cq_ring_ptr;
        sq_head = (uint32_t*)(sb + p.sq_off.head);
        sq_tail = (uint32_t*)(sb + p.sq_off.tail);
        sq_mask = (uint32_t*)(sb + p.sq_off.ring_mask);
        sq_array = (uint32_t*)(sb + p.sq_off.array);
        cq_head = (uint32_t*)(cb + p.cq_off.head);
        cq_tail = (uint32_t*)(cb + p.cq_off.tail);
        cq_mask = (uint32_t*)(cb + p.cq_off.ring_mask);
        cqes = (struct io_uring_cqe*)(cb + p.cq_off.cqes);

        if (reg_buf && reg_len > 0) {
            struct iovec iov{};
            iov.iov_base = reg_buf;
            iov.iov_len = reg_len;
            if (syscall(__NR_io_uring_register, ring_fd, IORING_REGISTER_BUFFERS, &iov, 1) == 0) {
                buf_registered = true;
            }
        }
        active = true;
        return true;
    }

    void close_ring() {
        if (sqes) { ::munmap(sqes, sqes_sz); sqes = nullptr; }
        if (cq_ring_ptr && cq_ring_ptr != sq_ring_ptr) { ::munmap(cq_ring_ptr, cq_ring_sz); }
        if (sq_ring_ptr) { ::munmap(sq_ring_ptr, sq_ring_sz); }
        sq_ring_ptr = cq_ring_ptr = nullptr;
        if (ring_fd >= 0) { ::close(ring_fd); ring_fd = -1; }
        active = false;
        buf_registered = false;
    }

    ~RawIoUring() { close_ring(); }

    // Submit a batch of aligned `pg_bytes` (4 or 8 KiB) reads into pre-registered nvme_bounce slots.
    bool read_batch(int fd, size_t pg_bytes, const uint64_t* offsets, void* const* dsts, int count,
                    int& err_out) {
        if (count <= 0) return true;
        if (!active) {
            for (int i = 0; i < count; ++i) {
                if (!pread_all_checked(fd, dsts[i], pg_bytes, offsets[i], err_out)) return false;
            }
            return true;
        }
        int done = 0;
        const int max_sub = (int)std::min<uint32_t>(sq_entries, 128u);
        while (done < count) {
            const int batch = std::min(count - done, max_sub);
            uint32_t tail = __atomic_load_n(sq_tail, __ATOMIC_RELAXED);
            const uint32_t mask = *sq_mask;
            for (int i = 0; i < batch; ++i) {
                const uint32_t idx = tail & mask;
                struct io_uring_sqe& sqe = sqes[idx];
                std::memset(&sqe, 0, sizeof(sqe));
                sqe.opcode = buf_registered ? IORING_OP_READ_FIXED : IORING_OP_READ;
                sqe.fd = fd;
                sqe.off = offsets[done + i];
                sqe.addr = (uint64_t)(uintptr_t)dsts[done + i];
                sqe.len = (uint32_t)pg_bytes;
                sqe.buf_index = 0;
                sqe.user_data = (uint64_t)(done + i);
                sq_array[idx] = idx;
                ++tail;
            }
            __atomic_store_n(sq_tail, tail, __ATOMIC_RELEASE);
            long ret = 0;
            do {
                ret = syscall(__NR_io_uring_enter, ring_fd, (unsigned)batch, (unsigned)batch,
                              IORING_ENTER_GETEVENTS, nullptr, 0);
            } while (ret < 0 && errno == EINTR);
            if (ret < 0) {
                err_out = errno ? errno : EIO;
                return false;
            }

            int reaped = 0;
            bool ok = true;
            const uint32_t cmask = *cq_mask;
            while (reaped < batch) {
                uint32_t head = __atomic_load_n(cq_head, __ATOMIC_RELAXED);
                uint32_t ctail = __atomic_load_n(cq_tail, __ATOMIC_ACQUIRE);
                if (head == ctail) {
                    long r2 = syscall(__NR_io_uring_enter, ring_fd, 0, (unsigned)(batch - reaped),
                                      IORING_ENTER_GETEVENTS, nullptr, 0);
                    if (r2 < 0 && errno != EINTR) {
                        err_out = errno ? errno : EIO;
                        return false;
                    }
                    continue;
                }
                while (head != ctail && reaped < batch) {
                    const struct io_uring_cqe& cqe = cqes[head & cmask];
                    if (cqe.res != (int32_t)pg_bytes) {
                        ok = false;
                        err_out = (cqe.res < 0) ? -cqe.res : EIO;
                    }
                    ++head;
                    ++reaped;
                }
                __atomic_store_n(cq_head, head, __ATOMIC_RELEASE);
            }
            if (!ok) return false;
            done += batch;
        }
        return true;
    }

    // Stage 6 Wave 6.3: Variable-length coalesced O_DIRECT run reads (HKV-inspired sparse run merging).
    bool read_runs(int fd, const uint64_t* offsets, void* const* dsts, const uint32_t* lens, int count,
                   int& err_out, bool use_reg = true) {
        if (count <= 0) return true;
        if (!active) {
            for (int i = 0; i < count; ++i) {
                if (!pread_all_checked(fd, dsts[i], (size_t)lens[i], offsets[i], err_out)) return false;
            }
            return true;
        }
        int done = 0;
        const int max_sub = (int)std::min<uint32_t>(sq_entries, 128u);
        while (done < count) {
            const int batch = std::min(count - done, max_sub);
            uint32_t tail = __atomic_load_n(sq_tail, __ATOMIC_RELAXED);
            const uint32_t mask = *sq_mask;
            for (int i = 0; i < batch; ++i) {
                const uint32_t idx = tail & mask;
                struct io_uring_sqe& sqe = sqes[idx];
                std::memset(&sqe, 0, sizeof(sqe));
                sqe.opcode = (buf_registered && use_reg) ? IORING_OP_READ_FIXED : IORING_OP_READ;
                sqe.fd = fd;
                sqe.off = offsets[done + i];
                sqe.addr = (uint64_t)(uintptr_t)dsts[done + i];
                sqe.len = lens[done + i];
                sqe.buf_index = 0;
                sqe.user_data = (uint64_t)lens[done + i];
                sq_array[idx] = idx;
                ++tail;
            }
            __atomic_store_n(sq_tail, tail, __ATOMIC_RELEASE);
            long ret = 0;
            do {
                ret = syscall(__NR_io_uring_enter, ring_fd, (unsigned)batch, (unsigned)batch,
                              IORING_ENTER_GETEVENTS, nullptr, 0);
            } while (ret < 0 && errno == EINTR);
            if (ret < 0) {
                err_out = errno ? errno : EIO;
                return false;
            }
            int reaped = 0;
            bool ok = true;
            const uint32_t cmask = *cq_mask;
            while (reaped < batch) {
                uint32_t head = __atomic_load_n(cq_head, __ATOMIC_RELAXED);
                uint32_t ctail = __atomic_load_n(cq_tail, __ATOMIC_ACQUIRE);
                if (head == ctail) {
                    long r2 = syscall(__NR_io_uring_enter, ring_fd, 0, (unsigned)(batch - reaped),
                                      IORING_ENTER_GETEVENTS, nullptr, 0);
                    if (r2 < 0 && errno != EINTR) {
                        err_out = errno ? errno : EIO;
                        return false;
                    }
                    continue;
                }
                while (head != ctail && reaped < batch) {
                    const struct io_uring_cqe& cqe = cqes[head & cmask];
                    if (cqe.res != (int32_t)cqe.user_data) {
                        ok = false;
                        err_out = (cqe.res < 0) ? -cqe.res : EIO;
                    }
                    ++head;
                    ++reaped;
                }
                __atomic_store_n(cq_head, head, __ATOMIC_RELEASE);
            }
            if (!ok) return false;
            done += batch;
        }
        return true;
    }
};

// ---------------------------------------------------------------- Tier-2 Host DRAM LRU
// §52.1: Flat O(1) slot_lut (zero unordered_map hashing/heap nodes) + active_bytes (2*half_page_bytes)
// storage so NVFP4 (2 KiB active KV) gets 2x DRAM-LRU capacity and 2x less stage_kv memcpy traffic.
struct DramLru {
    struct Node {
        int32_t flat_id = -1;  // sl * max_pgs + pg, or -1 if invalid
        int prev = -1;
        int next = -1;
        uint8_t on_nvme = 0;      // §52.2 write-back: 1 = clean copy on NVMe (free drop); 0 = dirty in DRAM only
        uint8_t wb_inflight = 0;  // v0.3.0 P1: 1 = async watermark O_DIRECT write currently in flight (NV-8: on_nvme stays 0 until verified!)
    };
    uint8_t* pool = nullptr;
    size_t entry_bytes = kAlignBytes;
    int max_pgs = 0;
    int cap_pages = 0;
    int used_pages = 0;
    int dirty_pages = 0;    // v0.3.0 P1: exact count of valid nodes with on_nvme == 0
    int head = -1;  // MRU
    int tail = -1;  // LRU
    bool no_evict = false;  // §52.2: true in --kv-dram-only (never silently evict flat_id >= 0)
    std::vector<Node> nodes;
    std::vector<int32_t> slot_lut;

    bool init(int npages, size_t active_sz, int max_pages_per_layer,
              bool no_evict_committed = false) {
        reset();
        entry_bytes = (active_sz >= 64u) ? active_sz : kAlignBytes;
        max_pgs = std::max(1, max_pages_per_layer);
        cap_pages = std::max(64, npages);
        no_evict = no_evict_committed;
        void* p = nullptr;
        if (::posix_memalign(&p, kAlignBytes, (size_t)cap_pages * entry_bytes) != 0 || !p)
            return false;
        pool = (uint8_t*)p;
        nodes.assign((size_t)cap_pages, Node{});
        slot_lut.assign((size_t)kQsaLayers * (size_t)max_pgs, -1);
        return true;
    }

    void clear() {
        std::fill(slot_lut.begin(), slot_lut.end(), -1);
        for (auto& n : nodes) n = Node{};
        used_pages = 0;
        dirty_pages = 0;
        head = tail = -1;
    }

    void reset() {
        clear();
        if (pool) { std::free(pool); pool = nullptr; }
        nodes.clear();
        slot_lut.clear();
        max_pgs = 0;
        cap_pages = 0;
    }

    ~DramLru() { reset(); }

    inline void touch(int idx) {
        if (idx == head) return;
        Node& n = nodes[(size_t)idx];
        if (n.prev >= 0) nodes[(size_t)n.prev].next = n.next;
        if (n.next >= 0) nodes[(size_t)n.next].prev = n.prev;
        if (idx == tail) tail = n.prev;
        n.prev = -1;
        n.next = head;
        if (head >= 0) nodes[(size_t)head].prev = idx;
        head = idx;
        if (tail < 0) tail = idx;
    }

    inline void prefetch(uint32_t sl, uint32_t pg) const {
        if (sl >= (uint32_t)kQsaLayers || pg >= (uint32_t)max_pgs) return;
        const int idx = slot_lut[(size_t)sl * (size_t)max_pgs + (size_t)pg];
        if (idx >= 0) __builtin_prefetch(pool + (size_t)idx * entry_bytes, 0, 1);
    }

    inline bool lookup_copy(uint32_t sl, uint32_t pg, void* dst) {
        if (sl >= (uint32_t)kQsaLayers || pg >= (uint32_t)max_pgs) return false;
        const int idx = slot_lut[(size_t)sl * (size_t)max_pgs + (size_t)pg];
        if (idx < 0) return false;
        std::memcpy(dst, pool + (size_t)idx * entry_bytes, entry_bytes);
        touch(idx);
        return true;
    }

    inline bool lookup_copy_const(uint32_t sl, uint32_t pg, void* dst) const {
        if (sl >= (uint32_t)kQsaLayers || pg >= (uint32_t)max_pgs) return false;
        const int idx = slot_lut[(size_t)sl * (size_t)max_pgs + (size_t)pg];
        if (idx < 0) return false;
        std::memcpy(dst, pool + (size_t)idx * entry_bytes, entry_bytes);
        return true;
    }

    inline bool contains(uint32_t sl, uint32_t pg) const {
        if (sl >= (uint32_t)kQsaLayers || pg >= (uint32_t)max_pgs) return false;
        return slot_lut[(size_t)sl * (size_t)max_pgs + (size_t)pg] >= 0;
    }

    inline bool tail_needs_nvme_flush() const {
        return used_pages >= cap_pages && tail >= 0 && nodes[(size_t)tail].flat_id >= 0 &&
               nodes[(size_t)tail].on_nvme == 0;
    }

    inline bool tail_is_wb_inflight() const {
        return used_pages >= cap_pages && tail >= 0 && nodes[(size_t)tail].flat_id >= 0 &&
               nodes[(size_t)tail].wb_inflight != 0;
    }

    inline bool is_wb_inflight(uint32_t sl, uint32_t pg) const {
        if (sl >= (uint32_t)kQsaLayers || pg >= (uint32_t)max_pgs) return false;
        const int idx = slot_lut[(size_t)sl * (size_t)max_pgs + (size_t)pg];
        return idx >= 0 && nodes[(size_t)idx].wb_inflight != 0;
    }

    inline void mark_on_nvme(int idx) {
        if (idx >= 0 && idx < cap_pages && nodes[(size_t)idx].flat_id >= 0 &&
            nodes[(size_t)idx].on_nvme == 0) {
            nodes[(size_t)idx].on_nvme = 1;
            if (dirty_pages > 0) --dirty_pages;
        }
    }

    // Phase 2A (Tideway Hot-KV Ring Protection): detect sinks [0..3] & local sliding tail
    // [cur_pg_hint - 8 .. cur_pg_hint] in DramLru and rotate them off LRU tail before eviction.
    inline bool is_hot_node(int idx, int cur_pg_hint) const {
        if (idx < 0 || idx >= cap_pages || max_pgs <= 0 || cur_pg_hint < 0) return false;
        const int32_t fid = nodes[(size_t)idx].flat_id;
        if (fid < 0) return false;
        const int pg = (int)(fid % max_pgs);
        return gxt3_v03::p1_is_hot_zone_page(pg, cur_pg_hint, cur_pg_hint);
    }

    inline void protect_hot_tail(int cur_pg_hint) {
        if (used_pages < cap_pages || tail < 0 || max_pgs <= 0 || cur_pg_hint < 0) return;
        const int max_rot = std::min(128, cap_pages - 1);
        for (int r = 0; r < max_rot && tail >= 0; ++r) {
            if (!is_hot_node(tail, cur_pg_hint)) break;
            touch(tail);
        }
    }

    inline bool insert(uint32_t sl, uint32_t pg, const void* src, uint8_t on_nvme_flag = 0) {
        if (sl >= (uint32_t)kQsaLayers || pg >= (uint32_t)max_pgs) return false;
        const size_t fid = (size_t)sl * (size_t)max_pgs + (size_t)pg;
        int idx = slot_lut[fid];
        if (idx < 0) {
            if (used_pages < cap_pages) {
                idx = used_pages++;
                nodes[(size_t)idx].flat_id = (int32_t)fid;
                nodes[(size_t)idx].on_nvme = on_nvme_flag;
                nodes[(size_t)idx].wb_inflight = 0;
                nodes[(size_t)idx].prev = -1;
                nodes[(size_t)idx].next = head;
                if (head >= 0) nodes[(size_t)head].prev = idx;
                head = idx;
                if (tail < 0) tail = idx;
                slot_lut[fid] = idx;
                if (on_nvme_flag == 0) ++dirty_pages;
            } else {
                idx = tail;
                if (idx < 0) return false;
                const int32_t old_fid = nodes[(size_t)idx].flat_id;
                if (old_fid >= 0) {
                    if (no_evict) return false;  // Hard capacity safety: never silently lose committed KV
                    if (nodes[(size_t)idx].on_nvme == 0 || nodes[(size_t)idx].wb_inflight != 0)
                        return false;  // Must flush dirty tail to NVMe first
                    if ((size_t)old_fid < slot_lut.size()) slot_lut[(size_t)old_fid] = -1;
                }
                nodes[(size_t)idx].flat_id = (int32_t)fid;
                nodes[(size_t)idx].on_nvme = on_nvme_flag;
                nodes[(size_t)idx].wb_inflight = 0;
                slot_lut[fid] = idx;
                if (on_nvme_flag == 0) ++dirty_pages;
            }
        } else {
            const uint8_t prev_nv = nodes[(size_t)idx].on_nvme;
            nodes[(size_t)idx].on_nvme = on_nvme_flag;
            if (prev_nv == 0 && on_nvme_flag != 0) {
                if (dirty_pages > 0) --dirty_pages;
            } else if (prev_nv != 0 && on_nvme_flag == 0) {
                ++dirty_pages;
            }
        }
        std::memcpy(pool + (size_t)idx * entry_bytes, src, entry_bytes);
        touch(idx);
        return true;
    }

    void demote_to_tail(int idx) {
        if (idx == tail) return;
        Node& n = nodes[(size_t)idx];
        if (n.prev >= 0) nodes[(size_t)n.prev].next = n.next;
        if (n.next >= 0) nodes[(size_t)n.next].prev = n.prev;
        if (idx == head) head = n.next;
        n.next = -1;
        n.prev = tail;
        if (tail >= 0) nodes[(size_t)tail].next = idx;
        tail = idx;
        if (head < 0) head = idx;
    }

    void invalidate_from(uint32_t pg_dead) {
        if (max_pgs <= 0 || pg_dead >= (uint32_t)max_pgs) return;
        for (int sl = 0; sl < kQsaLayers; ++sl) {
            int32_t* row = slot_lut.data() + (size_t)sl * (size_t)max_pgs;
            for (uint32_t pg = pg_dead; pg < (uint32_t)max_pgs; ++pg) {
                const int idx = row[pg];
                if (idx >= 0) {
                    if (nodes[(size_t)idx].flat_id >= 0 && nodes[(size_t)idx].on_nvme == 0 &&
                        dirty_pages > 0) {
                        --dirty_pages;
                    }
                    row[pg] = -1;
                    nodes[(size_t)idx].flat_id = -1;
                    nodes[(size_t)idx].on_nvme = 0;
                    nodes[(size_t)idx].wb_inflight = 0;
                    demote_to_tail(idx);
                }
            }
        }
    }
};

struct PagerStats {
    std::atomic<uint64_t> doorbell_calls{0};
    std::atomic<uint64_t> pages_requested{0};
    std::atomic<uint64_t> t2_dram_hits{0};
    std::atomic<uint64_t> t3_nvme_reads{0};
    std::atomic<uint64_t> t3_flushes{0};       // §52.2 write-back: actual NVMe flushes ONLY
    std::atomic<uint64_t> t2_dram_flushes{0};  // §52.2 write-back: Tier-1 -> Tier-2 DRAM evictions (t2_evicts)
    std::atomic<uint64_t> t3_flushes_nvme{0};  // Alias of t3_flushes (actual NVMe flushes)
    std::atomic<uint64_t> pwrite_calls{0};
    std::atomic<uint64_t> pwrite_bytes{0};
    std::atomic<uint64_t> duplicate_page_writes{0};
    std::atomic<uint64_t> nvme_total_ns{0};
    std::atomic<uint64_t> t3_p2p_reads{0};
    std::atomic<uint64_t> t3_coalesced_runs{0};
    std::atomic<uint64_t> t3_gap_pages_bridged{0};
    std::atomic<uint64_t> t3_lazy_kvdat_reads{0};
    std::atomic<uint64_t> t3_async_wb_flushes{0};
    // v0.3.0 Phase 2A (Tideway Delta-Fetch Telemetry): host-side counters (0 GPU hot-path tax).
    std::atomic<uint64_t> delta_sel_pages{0};
    std::atomic<uint64_t> delta_vram_hits{0};
    std::atomic<uint64_t> delta_dram_hits{0};
    std::atomic<uint64_t> delta_nvme_misses{0};
    bool using_uring = false;
    bool using_direct = false;
    bool using_hipfile = false;
};

__global__ void k_kv_pager_rewind_unmap(KvPagerDev M, int pg_dead);

// Per-card host pager controller + spinning helper thread.
struct CardPager {
    int rank = 0;
    int dev = 0;
    int fd = -1;
    std::string backing_path;
    CoherentDoorbell* h_ring = nullptr;
    CoherentDoorbell* d_ring = nullptr;
    KvPagerDev dev_meta{};
    RawIoUring uring;
    DramLru lru;
    PagerStats stats;
    std::thread worker;
    std::atomic<bool> stop_flag{false};
    std::atomic<uint32_t> sticky_io_err{0};
    std::atomic<bool> spilled_after_rewind{false};
    std::atomic<bool> identity_broken{false};
    std::atomic<uint64_t> session_t2_evicts{0};
    std::atomic<uint64_t> session_t3_flushes{0};
    std::mutex host_mu;
    uint32_t last_seen_ep = 0;
    std::vector<uint8_t> h_host_backed;  // [kQsaLayers * max_pages] 1 iff evicted from Tier-1 to DRAM/NVMe
    std::vector<uint8_t> h_persisted;    // [kQsaLayers * max_pages] 1 iff actually pwrite'd to NVMe
    uint8_t* write_bounce = nullptr;     // Plain anon-RAM 4 KiB-aligned O_DIRECT write bounce
    uint8_t* nvme_bounce = nullptr;      // Plain anon-RAM 4 KiB-aligned io_uring read bounce
    uint8_t* async_write_bounce = nullptr; // v0.3.0 P1: dedicated anon-RAM 4 KiB-aligned async watermark write bounce
    std::thread wb_worker;
    std::condition_variable wb_cv;
    std::condition_variable wb_done_cv;
    gxt3_v03::DramWatermarkPolicy wb_policy;
    int wb_active_ops = 0;
    bool fg_io_busy = false;  // True during run_loop doorbells -> wb_worker NEVER touches fd concurrently w/ HipFile!
    bool wb_enabled = false;
    size_t half_page_bytes = 2048;       // K-only (or V-only) bytes per 8-tok page (1024/2048/4096)
    size_t page_bytes = kAlignBytes;     // 4 KiB-aligned backing/LRU page stride (4096 or 8192)
    int kv_mode = 1;                     // 1=int8, 2=nvfp4
    bool dram_only = false;              // §52.2: --kv-dram-only (0 NVMe files, 0 io_uring, 0 SSD wear)

    // Stage 6 Wave 6.3 + v0.3.0 P1: Branch B HipFile P2P transient MTYPE_UC VRAM gather scratchpad.
    int8_t* d_gather_vram = nullptr;
    int gather_vram_pages = 0;
    bool hf_acquired = false;
    bool hf_p2p_err_logged = false;
#if !defined(__HIP_DEVICE_COMPILE__) && defined(__linux__)
    ::gx::nvme::hipfile_abi::Handle hf_fh = nullptr;
    ::gx::nvme::hipfile_abi::BatchHandle hf_bh = nullptr;
    unsigned hf_batch_cap = 0u;
    ::gx::nvme::IoUringBulkDirect write_uring;
    ::gx::nvme::IoUringBulkDirect async_write_uring;
#endif
    // Stage 6 Wave 6.3: HKV-approved lazy on-demand cold-session .kvdat backing (0 B T3 rewrite on restore).
    int lazy_kvdat_fd = -1;
    int lazy_n_spill = 0;
    size_t lazy_frame_bytes = 0;
    size_t lazy_kv_off = 0;
    size_t lazy_kv_slot_bytes = 0;
    size_t lazy_kv_half_bytes = 0;
    int lazy_qsa_slots = 0;
    std::vector<uint32_t> lazy_page_map;

    void detach_lazy_kvdat_locked() {
        if (lazy_kvdat_fd >= 0) {
            ::close(lazy_kvdat_fd);
            lazy_kvdat_fd = -1;
        }
        lazy_n_spill = 0;
        lazy_frame_bytes = 0;
        lazy_kv_off = 0;
        lazy_kv_slot_bytes = 0;
        lazy_kv_half_bytes = 0;
        lazy_qsa_slots = 0;
        lazy_page_map.clear();
    }

    void detach_lazy_kvdat() {
        std::lock_guard<std::mutex> lk(host_mu);
        detach_lazy_kvdat_locked();
    }

    // Read a single lazy-mounted cold page from immutable .kvdat (4 KiB O_DIRECT aligned; handles 2 KiB nvfp4 slice).
    bool read_lazy_page_locked(uint32_t sl, uint32_t pg, void* out_active, int& io_err) {
        if (lazy_kvdat_fd < 0 || (int)pg >= lazy_n_spill || pg >= lazy_page_map.size() || !nvme_bounce) {
            io_err = EBADF;
            return false;
        }
        const uint64_t fid = (uint64_t)lazy_page_map[pg];
        const size_t card_sl = (size_t)rank * (size_t)lazy_qsa_slots + (size_t)sl;
        const uint64_t slot_off = fid * (uint64_t)lazy_frame_bytes + (uint64_t)lazy_kv_off +
                                  (uint64_t)card_sl * (uint64_t)lazy_kv_slot_bytes;
        const uint64_t aligned_off = slot_off & ~(uint64_t)(kAlignBytes - 1u);
        const size_t in_off = (size_t)(slot_off - aligned_off);
        const size_t rd_bytes = ((in_off + lazy_kv_slot_bytes) + kAlignBytes - 1u) & ~(kAlignBytes - 1u);
        if (!pread_all_checked(lazy_kvdat_fd, nvme_bounce, rd_bytes, aligned_off, io_err)) {
            return false;
        }
        std::memcpy(out_active, nvme_bounce + in_off, lazy_kv_half_bytes * 2u);
        return true;
    }

    // Mount immutable .kvdat read-only on CardPager for cold prefix pages [0..n_spill): 0 B T3 rewrites, 0 B host RAM.
    bool attach_lazy_kvdat(const std::string& kpath, const uint32_t* pmap, int n_spill,
                           size_t frame_bytes, size_t kv_off, size_t kv_slot_bytes,
                           size_t kv_half_bytes, int qsa_slots) {
        std::lock_guard<std::mutex> lk(host_mu);
        detach_lazy_kvdat_locked();
        if (dram_only || n_spill <= 0 || !pmap || !dev_meta.page_persisted) return false;
        if (n_spill > dev_meta.max_pages || qsa_slots != kQsaLayers) return false;
        int lfd = ::open(kpath.c_str(), O_RDONLY | O_DIRECT);
        if (lfd < 0 && (errno == EINVAL || errno == EOPNOTSUPP)) {
            lfd = ::open(kpath.c_str(), O_RDONLY);
        }
        if (lfd < 0) return false;
        lazy_kvdat_fd = lfd;
        lazy_n_spill = n_spill;
        lazy_frame_bytes = frame_bytes;
        lazy_kv_off = kv_off;
        lazy_kv_slot_bytes = kv_slot_bytes;
        lazy_kv_half_bytes = kv_half_bytes;
        lazy_qsa_slots = qsa_slots;
        lazy_page_map.assign(pmap, pmap + n_spill);

        (void)hipSetDevice(dev);
        for (int sl = 0; sl < kQsaLayers; ++sl) {
            const size_t base = (size_t)sl * (size_t)dev_meta.max_pages;
            std::memset(h_host_backed.data() + base, 1, (size_t)n_spill);
            (void)hipMemset(dev_meta.page_persisted + base, 1, (size_t)n_spill);
        }
        return true;
    }

    inline uint64_t page_file_off(uint32_t sl, uint32_t pg) const {
        return ((uint64_t)sl * (uint64_t)dev_meta.max_pages + (uint64_t)pg) * (uint64_t)page_bytes;
    }

    inline bool has_io_error() const {
        return sticky_io_err.load(std::memory_order_acquire) != 0 ||
               (h_ring != nullptr && __atomic_load_n(&h_ring->io_error, __ATOMIC_ACQUIRE) != 0);
    }

    inline bool has_spilled() const {
        return identity_broken.load(std::memory_order_acquire) ||
               spilled_after_rewind.load(std::memory_order_acquire) ||
               session_t2_evicts.load(std::memory_order_relaxed) > 0 ||
               session_t3_flushes.load(std::memory_order_relaxed) > 0;
    }

    inline bool can_use_identity() const {
        return !identity_broken.load(std::memory_order_acquire) &&
               !spilled_after_rewind.load(std::memory_order_acquire) &&
               session_t2_evicts.load(std::memory_order_relaxed) == 0 &&
               session_t3_flushes.load(std::memory_order_relaxed) == 0;
    }

    inline void mark_identity_broken() {
        identity_broken.store(true, std::memory_order_release);
    }

    inline void latch_io_error(int err, const char* where, uint32_t sl, uint32_t pg) {
        const uint32_t code = (err > 0) ? (uint32_t)err : (uint32_t)EIO;
        uint32_t expected = 0;
        if (sticky_io_err.compare_exchange_strong(expected, code, std::memory_order_acq_rel)) {
            std::printf("!! [kv-t3] rank %d %s I/O error errno=%u (%s) at sl=%u pg=%u\n",
                        rank, where, code, std::strerror((int)code), sl, pg);
            std::fflush(stdout);
        }
        if (h_ring) {
            __atomic_store_n(&h_ring->io_error, code, __ATOMIC_RELEASE);
        }
    }

    inline void set_committed_pos(int cpos) {
        if (!h_ring || cpos < 0) return;
        const uint32_t cur = __atomic_load_n(&h_ring->committed_pos, __ATOMIC_ACQUIRE);
        if ((uint32_t)cpos > cur) {
            __atomic_store_n(&h_ring->committed_pos, (uint32_t)cpos, __ATOMIC_RELEASE);
        }
    }

    void drain_async_wb_locked(std::unique_lock<std::mutex>& lk) {
        if (wb_active_ops > 0) {
            wb_done_cv.wait(lk, [&]() { return wb_active_ops == 0; });
        }
    }

    inline int cur_pg_hint_locked() const {
        if (!h_ring) return -1;
        const int cpg = (int)(__atomic_load_n(&h_ring->committed_pos, __ATOMIC_ACQUIRE) >> 3);
        const int hpg = (int)h_ring->last_cur_pg_hint;
        return (hpg > cpg) ? hpg : cpg;
    }

    // Phase 2B (MoE-First RAM Partition Guard): shrink an empty auto-sized DramLru down to
    // `cap_bytes` immediately after `expert_pool_both()` discovers `nhost_total > 0`.
    bool apply_auto_dram_cap(uint64_t cap_bytes) {
        if (dram_only || cap_bytes == 0ULL) return false;
        std::unique_lock<std::mutex> lk(host_mu);
        drain_async_wb_locked(lk);
        if (lru.used_pages != 0 || lru.cap_pages <= 0) return false;
        const size_t active_bytes = half_page_bytes * 2u;
        if (active_bytes == 0u) return false;
        const int new_pages = std::max(64, (int)(cap_bytes / (uint64_t)active_bytes));
        if (new_pages >= lru.cap_pages) return false;
        if (!lru.init(new_pages, active_bytes, dev_meta.max_pages, /*no_evict_committed=*/false)) {
            return false;
        }
        wb_policy.configure(new_pages, gxt3_v03::kP1WatermarkHighPct,
                            gxt3_v03::kP1WatermarkLowPct);
        return true;
    }

    // Rewind committed_pos (e.g. if a prefix-restore jumps backward): clears persisted bits
    // for pages >= (new_pos >> 3), invalidates dead pages >= ((new_pos + 7) >> 3) from Tier-2
    // DramLru and Tier-1 VRAM slots, and preserves all persisted prefix pages < (new_pos >> 3).
    void rewind_committed_pos(int new_pos) {
        if (!h_ring || !dev_meta.page_persisted) return;
        const uint32_t u = (new_pos > 0) ? (uint32_t)new_pos : 0u;
        std::unique_lock<std::mutex> lk(host_mu);
        drain_async_wb_locked(lk);
        const uint32_t cur = __atomic_load_n(&h_ring->committed_pos, __ATOMIC_ACQUIRE);
        if (cur > (uint32_t)(dev_meta.vram_pages * kPageToks) ||
            session_t2_evicts.load(std::memory_order_relaxed) > 0 ||
            session_t3_flushes.load(std::memory_order_relaxed) > 0) {
            spilled_after_rewind.store(true, std::memory_order_release);
        }
        if (u < cur) {
            identity_broken.store(true, std::memory_order_release);
            const int pg0 = (int)(u >> 3);
            const int pg_dead = (int)((u + 7u) >> 3);
            if (pg0 < dev_meta.max_pages) {
                if (pg0 < lazy_n_spill) lazy_n_spill = pg0;
                const size_t nclr = (size_t)(dev_meta.max_pages - pg0);
                (void)hipSetDevice(dev);
                for (int sl = 0; sl < kQsaLayers; ++sl) {
                    const size_t base = (size_t)sl * (size_t)dev_meta.max_pages + (size_t)pg0;
                    if (!h_host_backed.empty()) std::memset(h_host_backed.data() + base, 0, nclr);
                    std::memset(h_persisted.data() + base, 0, nclr);
                    (void)hipMemset(dev_meta.page_persisted + base, 0, nclr);
                }
                if (pg_dead < dev_meta.max_pages) {
                    lru.invalidate_from((uint32_t)pg_dead);
                    k_kv_pager_rewind_unmap<<<kQsaLayers, 256>>>(dev_meta, pg_dead);
                    (void)hipStreamSynchronize(0);
                }
            }
            wb_policy.update_after_drain(lru.dirty_pages);
        }
        __atomic_store_n(&h_ring->committed_pos, u, __ATOMIC_RELEASE);
    }

    bool init(int r, int device, const std::string& dir, int kv_max, int kv_res, int dram_mib_card,
              int kv_i8 = 1, bool is_dram_only = false, bool dram_mib_explicit = false,
              uint64_t auto_dram_cap_bytes = 0) {
        shutdown();
        rank = r;
        dev = device;
        dram_only = is_dram_only;
        const bool use_nvfp4 = ::gx::ActiveSpec::kAllowNvfp4Kv && (kv_i8 == 2);
        kv_mode = use_nvfp4 ? 2 : 1;
        const size_t code_stride = use_nvfp4 ? (kHeadDim >> 1) : kHeadDim;
        half_page_bytes = (size_t)kPageToks * (size_t)kLocKvHeads * code_stride;
        page_bytes = ((half_page_bytes * 2u) + kAlignBytes - 1u) & ~(kAlignBytes - 1u);
        if (page_bytes == 0 || page_bytes > kMaxPageBytes || (half_page_bytes & 15u) != 0) return false;
        const int max_pages = (kv_max + kPageToks - 1) / kPageToks;
        const int vram_pages = std::max(kMinVramPages, kv_res / kPageToks);

        if (!dram_only) {
            // NV-7: Dynamic OS-drive guard BEFORE creating directories or opening files.
            std::string safe_err;
            if (!kv_dir_is_safe(dir, /*allow_tmp_selftest=*/false, safe_err)) {
                std::printf("!! [kv-t3] rank %d unsafe dir '%s': %s\n", r, dir.c_str(),
                            safe_err.c_str());
                std::fflush(stdout);
                return false;
            }
        }

        // Allocate coherent mapped doorbell ring
        const unsigned hmflags = hipHostMallocPortable | hipHostMallocMapped | hipHostMallocCoherent;
        void* hr = nullptr;
        void* dr = nullptr;
        if (hipSetDevice(dev) != hipSuccess) return false;
        if (hipHostMalloc(&hr, sizeof(CoherentDoorbell), hmflags) != hipSuccess || !hr) return false;
        std::memset(hr, 0, sizeof(CoherentDoorbell));
        if (hipHostGetDevicePointer(&dr, hr, 0) != hipSuccess || !dr) {
            (void)hipHostFree(hr);
            return false;
        }
        h_ring = (CoherentDoorbell*)hr;
        d_ring = (CoherentDoorbell*)dr;
        h_ring->gather_vram = nullptr;
        for (int i = 0; i < kMaxMissPages; ++i) h_ring->stage_vram_idx[i] = -1;

        if (!dram_only) {
            // Open O_DIRECT scratch backing file (O_TRUNC once at init only; NV-1)
            backing_path = dir + "/kv_t3_r" + std::to_string(r) + ".bin";
            fd = ::open(backing_path.c_str(), O_CREAT | O_TRUNC | O_RDWR | O_DIRECT, 0644);
            if (fd >= 0) {
                stats.using_direct = true;
            } else if (errno == EINVAL || errno == EOPNOTSUPP) {
                fd = ::open(backing_path.c_str(), O_CREAT | O_TRUNC | O_RDWR, 0644);
                stats.using_direct = false;
            }
            if (fd < 0) {
                shutdown();
                return false;
            }

            // Plain anonymous-RAM bounce buffers for O_DIRECT / io_uring (never hipHostMalloc!).
            const size_t bounce_bytes = (size_t)kMaxMissPages * page_bytes;
            void* nb = nullptr;
            if (::posix_memalign(&nb, kAlignBytes, bounce_bytes) != 0 || !nb) {
                shutdown();
                return false;
            }
            std::memset(nb, 0, bounce_bytes);
            nvme_bounce = (uint8_t*)nb;

            void* wb = nullptr;
            if (::posix_memalign(&wb, kAlignBytes, bounce_bytes) != 0 || !wb) {
                shutdown();
                return false;
            }
            std::memset(wb, 0, bounce_bytes);
            write_bounce = (uint8_t*)wb;

            if (gxt3_v03::p1_gather_wb_enabled()) {
#if !defined(__HIP_DEVICE_COMPILE__) && defined(__linux__)
                (void)write_uring.init(/*try_sqpoll=*/false, 512u * 1024u, 32u);
#endif
            }
            if (gxt3_v03::p1_async_wb_enabled()) {
                const size_t awb_bytes = (size_t)kMaxWriteRun * page_bytes;
                void* awb = nullptr;
                if (::posix_memalign(&awb, kAlignBytes, awb_bytes) == 0 && awb != nullptr) {
                    std::memset(awb, 0, awb_bytes);
                    async_write_bounce = (uint8_t*)awb;
                }
#if !defined(__HIP_DEVICE_COMPILE__) && defined(__linux__)
                (void)async_write_uring.init(/*try_sqpoll=*/false, 512u * 1024u, 32u);
#endif
            }

            stats.using_uring = uring.init(128, nvme_bounce, bounce_bytes);
            stats.using_hipfile = false;
#if !defined(__HIP_DEVICE_COMPILE__) && defined(__linux__)
            const char* hf_env = std::getenv("GX_KV_T3_HIPFILE");
            const bool want_hf = !(hf_env && hf_env[0] == '0');
            if (want_hf && stats.using_direct) {
                std::string herr;
                if (::gx::nvme::shared_hipfile_driver().acquire(herr)) {
                    hf_acquired = true;
                    const bool p1_g = gxt3_v03::p1_gather_wb_enabled();
                    int want_pgs = gxt3_v03::compute_gather_vram_pages(
                        page_bytes, kMaxMissPages, p1_g, gxt3_v03::p1_gather_env_mib());
                    (void)hipSetDevice(dev);
                    // GUARDRAILS §1.17: On RDNA3 gfx1100, hipFile AIS PCIe P2P DMA writes bypass
                    // GPU GL2/MALL coherence; hipDeviceMallocUncached (MTYPE_UC) is mandatory so
                    // back-to-back per-token/per-layer overwrites never hit stale GL2/MALL lines!
                    while (want_pgs >= 512) {
                        if (hipExtMallocWithFlags((void**)&d_gather_vram,
                                                  (size_t)want_pgs * page_bytes,
                                                  hipDeviceMallocUncached) == hipSuccess &&
                            d_gather_vram != nullptr) {
                            break;
                        }
                        d_gather_vram = nullptr;
                        if (want_pgs == 512) break;
                        want_pgs = std::max(512, want_pgs >> 1);
                    }
                    const size_t gbytes = (size_t)want_pgs * page_bytes;
                    if (d_gather_vram != nullptr) {
                        if (::gx::nvme::shared_hipfile_driver().register_vram(d_gather_vram, gbytes, herr) &&
                            ::gx::nvme::shared_hipfile_driver().register_fd(fd, hf_fh, herr)) {
                            const unsigned want_cap = p1_g ? gxt3_v03::p1_hf_batch_cap() : 64u;
                            if (::gx::nvme::shared_hipfile_driver().create_batch(want_cap, hf_bh)) {
                                hf_batch_cap = want_cap;
                            } else if (want_cap > 64u &&
                                       ::gx::nvme::shared_hipfile_driver().create_batch(64u, hf_bh)) {
                                hf_batch_cap = 64u;
                            }
                            gather_vram_pages = want_pgs;
                            h_ring->gather_vram = d_gather_vram;
                            stats.using_hipfile = true;
                        } else {
                            if (hf_fh) { ::gx::nvme::shared_hipfile_driver().deregister_fd(hf_fh); hf_fh = nullptr; }
                            ::gx::nvme::shared_hipfile_driver().deregister_vram(d_gather_vram);
                            (void)hipFree(d_gather_vram);
                            d_gather_vram = nullptr;
                            gather_vram_pages = 0;
                            ::gx::nvme::shared_hipfile_driver().release();
                            hf_acquired = false;
                        }
                    } else {
                        gather_vram_pages = 0;
                        ::gx::nvme::shared_hipfile_driver().release();
                        hf_acquired = false;
                    }
                }
            }
#endif
        } else {
            fd = -1;
            backing_path.clear();
            stats.using_direct = false;
            stats.using_uring = false;
            stats.using_hipfile = false;
        }

        // Tier-2 DRAM LRU (sized by active_bytes = 2*half_page_bytes for 2x NVFP4 capacity)
        const size_t active_bytes = half_page_bytes * 2u;
        const int full_pages = std::max(64, kQsaLayers * max_pages);
        int dram_pages = 64;
        if (dram_only) {
            if (dram_mib_explicit) {
                dram_pages =
                    std::max(64, (int)(((uint64_t)std::max(1, dram_mib_card) << 20) / active_bytes));
                if (dram_pages < full_pages) {
                    std::printf("  [kv-dram] rank %d warning: --kv-dram-mib %d (%d pages) < "
                                "full max_context (%d pages); will abort with ENOMEM if spilled "
                                "pages exceed capacity\n",
                                rank, dram_mib_card, dram_pages, full_pages);
                }
            } else {
                dram_pages = full_pages;
            }
        } else if (dram_mib_explicit) {
            dram_pages =
                std::max(64, (int)(((uint64_t)std::max(1, dram_mib_card) << 20) / active_bytes));
        } else {
            // §52.2 write-back auto-sizing: fit full max_context in DRAM whenever MemAvailable permits,
            // capped safely at auto_dram_cap_bytes so large contexts spill smoothly to NVMe on overflow.
            const int cap_pg = (auto_dram_cap_bytes > 0)
                                   ? std::max(64, (int)(auto_dram_cap_bytes / active_bytes))
                                   : full_pages;
            dram_pages = std::min(full_pages, cap_pg);
        }
        if (!lru.init(dram_pages, active_bytes, max_pages, /*no_evict_committed=*/dram_only)) {
            shutdown();
            return false;
        }
        h_host_backed.assign((size_t)kQsaLayers * (size_t)max_pages, 0);
        h_persisted.assign((size_t)kQsaLayers * (size_t)max_pages, 0);

        // Allocate GPU-side Tier-1 page table & persisted bitmap
        dev_meta.ring = d_ring;
        dev_meta.vram_pages = vram_pages;
        dev_meta.max_pages = max_pages;
        dev_meta.half_page_bytes = (uint32_t)half_page_bytes;
        dev_meta.page_bytes = (uint32_t)page_bytes;
        const char* tenv = std::getenv("GX_KV_T3_TIMEOUT_US");
        dev_meta.timeout_us = tenv ? std::max(10000, std::atoi(tenv)) : 10000000;

        auto gpu_alloc = [&](auto*& ptr, size_t count) -> bool {
            return hipMalloc(&ptr, count * sizeof(*ptr)) == hipSuccess;
        };
        if (!gpu_alloc(dev_meta.page_slot, (size_t)kQsaLayers * max_pages) ||
            !gpu_alloc(dev_meta.slot_owner, (size_t)kQsaLayers * vram_pages) ||
            !gpu_alloc(dev_meta.slot_stamp, (size_t)kQsaLayers * vram_pages) ||
            !gpu_alloc(dev_meta.page_persisted, (size_t)kQsaLayers * max_pages) ||
            !gpu_alloc(dev_meta.victim_cur, (size_t)kQsaLayers) ||
            !gpu_alloc(dev_meta.step_ctr, (size_t)kQsaLayers) ||
            !gpu_alloc(dev_meta.epoch_ctr, 1) ||
            !gpu_alloc(dev_meta.last_miss_cnt, (size_t)kQsaLayers) ||
            !gpu_alloc(dev_meta.last_evict_cnt, (size_t)kQsaLayers) ||
            !gpu_alloc(dev_meta.last_cur_slot, (size_t)kQsaLayers) ||
            !gpu_alloc(dev_meta.last_cur_pg, (size_t)kQsaLayers) ||
            !gpu_alloc(dev_meta.last_req_ep, (size_t)kQsaLayers)) {
            shutdown();
            return false;
        }
        (void)hipMemset(dev_meta.epoch_ctr, 0, sizeof(uint32_t));
        reset_device_tables();

        wb_policy.configure(dram_pages, gxt3_v03::kP1WatermarkHighPct,
                            gxt3_v03::kP1WatermarkLowPct);
        wb_enabled = (!dram_only && gxt3_v03::p1_async_wb_enabled() &&
                      async_write_bounce != nullptr && dram_pages >= 64);

        stop_flag.store(false, std::memory_order_release);
        last_seen_ep = 0;
        worker = std::thread([this]() { run_loop(); });
        if (wb_enabled) {
            wb_worker = std::thread([this]() { wb_run_loop(); });
        }
        const double dram_mib_actual =
            ((double)dram_pages * (double)active_bytes) / (1024.0 * 1024.0);
        if (dram_only) {
            std::printf("  rank %d kv dram-only pager: kv=%s active_bytes=%zu half=%zu "
                        "vram_pages=%d (%d tok) dram_pages=%d (%.1f MiB, no_evict=1) max_pages=%d\n",
                        rank, (kv_mode == 2) ? "nvfp4" : "int8", active_bytes, half_page_bytes,
                        vram_pages, vram_pages * kPageToks, dram_pages, dram_mib_actual, max_pages);
        } else {
            std::printf("  rank %d kv write-back pager: kv=%s page_bytes=%zu active=%zu half=%zu "
                        "vram_pages=%d (%d tok) dram_pages=%d (%.1f MiB) max_pages=%d uring=%d "
                        "direct=%d hipfile=%d gather_pgs=%d async_wb=%d file=%s\n",
                        rank, (kv_mode == 2) ? "nvfp4" : "int8", page_bytes, active_bytes,
                        half_page_bytes, vram_pages, vram_pages * kPageToks, dram_pages,
                        dram_mib_actual, max_pages, (int)stats.using_uring, (int)stats.using_direct,
                        (int)stats.using_hipfile, gather_vram_pages, (int)wb_enabled,
                        backing_path.c_str());
        }
        return true;
    }

    void reset_device_tables(bool clear_stats = true) {
        if (!dev_meta.page_slot) return;
        std::unique_lock<std::mutex> lk(host_mu);
        drain_async_wb_locked(lk);
        (void)hipSetDevice(dev);
        (void)hipMemset(dev_meta.page_slot, 0xFF,
                        (size_t)kQsaLayers * dev_meta.max_pages * sizeof(int32_t));
        (void)hipMemset(dev_meta.slot_owner, 0xFF,
                        (size_t)kQsaLayers * dev_meta.vram_pages * sizeof(int32_t));
        (void)hipMemset(dev_meta.slot_stamp, 0,
                        (size_t)kQsaLayers * dev_meta.vram_pages * sizeof(uint32_t));
        (void)hipMemset(dev_meta.page_persisted, 0,
                        (size_t)kQsaLayers * dev_meta.max_pages * sizeof(uint8_t));
        (void)hipMemset(dev_meta.victim_cur, 0, (size_t)kQsaLayers * sizeof(uint32_t));
        uint32_t ones[kQsaLayers];
        for (int i = 0; i < kQsaLayers; ++i) ones[i] = 2u;
        (void)hipMemcpy(dev_meta.step_ctr, ones, sizeof(ones), hipMemcpyHostToDevice);
        (void)hipMemset(dev_meta.last_miss_cnt, 0, (size_t)kQsaLayers * sizeof(int32_t));
        (void)hipMemset(dev_meta.last_evict_cnt, 0, (size_t)kQsaLayers * sizeof(int32_t));
        (void)hipMemset(dev_meta.last_cur_slot, 0xFF, (size_t)kQsaLayers * sizeof(int32_t));
        (void)hipMemset(dev_meta.last_cur_pg, 0, (size_t)kQsaLayers * sizeof(int32_t));
        (void)hipMemset(dev_meta.last_req_ep, 0, (size_t)kQsaLayers * sizeof(uint32_t));
        if (!h_host_backed.empty()) std::memset(h_host_backed.data(), 0, h_host_backed.size());
        if (!h_persisted.empty()) std::memset(h_persisted.data(), 0, h_persisted.size());
        if (h_ring) {
            __atomic_store_n(&h_ring->committed_pos, 0u, __ATOMIC_RELEASE);
            __atomic_store_n(&h_ring->io_error, 0u, __ATOMIC_RELEASE);
            __atomic_store_n(&h_ring->spec_dropped_pages, 0u, __ATOMIC_RELEASE);
            h_ring->pending_cur_cnt = 0u;
            h_ring->delta_sel_pages = 0u;
            h_ring->delta_vram_hits = 0u;
            h_ring->last_cur_pg_hint = 0u;
            h_ring->zero_db_sel_pages = 0ULL;
            h_ring->zero_db_vram_hits = 0ULL;
        }
        sticky_io_err.store(0u, std::memory_order_release);
        spilled_after_rewind.store(false, std::memory_order_release);
        identity_broken.store(false, std::memory_order_release);
        session_t2_evicts.store(0, std::memory_order_release);
        session_t3_flushes.store(0, std::memory_order_release);
        detach_lazy_kvdat_locked();
        lru.clear();
        wb_policy.draining = false;
        if (clear_stats) {
            stats.doorbell_calls.store(0, std::memory_order_relaxed);
            stats.pages_requested.store(0, std::memory_order_relaxed);
            stats.t2_dram_hits.store(0, std::memory_order_relaxed);
            stats.t3_nvme_reads.store(0, std::memory_order_relaxed);
            stats.t3_flushes.store(0, std::memory_order_relaxed);
            stats.t2_dram_flushes.store(0, std::memory_order_relaxed);
            stats.t3_flushes_nvme.store(0, std::memory_order_relaxed);
            stats.t3_async_wb_flushes.store(0, std::memory_order_relaxed);
            stats.delta_sel_pages.store(0, std::memory_order_relaxed);
            stats.delta_vram_hits.store(0, std::memory_order_relaxed);
            stats.delta_dram_hits.store(0, std::memory_order_relaxed);
            stats.delta_nvme_misses.store(0, std::memory_order_relaxed);
            stats.pwrite_calls.store(0, std::memory_order_relaxed);
            stats.pwrite_bytes.store(0, std::memory_order_relaxed);
            stats.duplicate_page_writes.store(0, std::memory_order_relaxed);
            stats.nvme_total_ns.store(0, std::memory_order_relaxed);
            stats.t3_p2p_reads.store(0, std::memory_order_relaxed);
            stats.t3_coalesced_runs.store(0, std::memory_order_relaxed);
            stats.t3_gap_pages_bridged.store(0, std::memory_order_relaxed);
            stats.t3_lazy_kvdat_reads.store(0, std::memory_order_relaxed);
        }
    }

    // §52.2 + v0.3.0 P1 Write-Back Automatic NVMe Spill: flush oldest dirty DramLru tail nodes
    // (on_nvme == 0 && wb_inflight == 0) in sorted contiguous O_DIRECT runs before reusing their
    // DRAM slots. Preserves dup_writes == 0, NV-8 checked persistence, and 4 KiB zero-padding.
    bool flush_dram_tail_to_nvme_locked(std::unique_lock<std::mutex>& lk, int min_dirty) {
        if (dram_only) {
            latch_io_error(ENOMEM, "dram_only_capacity_full", 0, 0);
            return false;
        }
        if (fd < 0 || !write_bounce) {
            latch_io_error(EBADF, "nvme_spill_no_fd", 0, 0);
            return false;
        }
        if (lru.tail_is_wb_inflight()) {
            wb_done_cv.wait(lk, [&]() { return !lru.tail_is_wb_inflight() || wb_active_ops == 0; });
            if (has_io_error()) return false;
            if (!lru.tail_needs_nvme_flush()) return true;
        }
        const int want = gxt3_v03::p1_gather_wb_enabled()
                             ? std::min(lru.cap_pages, kMaxWriteRun)
                             : std::min(std::max(min_dirty, 64), std::min(lru.cap_pages, kMaxWriteRun));
        struct SpillItem {
            uint32_t fid;
            int node_idx;
        };
        SpillItem items[kMaxWriteRun];
        int nvalid = 0;
        const bool skip_hot = gxt3_v03::p1_nvme_kv_enabled();
        const int hot_hint = skip_hot ? cur_pg_hint_locked() : -1;
        const int max_scan = std::min(lru.cap_pages, want * 4);
        for (int pass = 0; pass < (skip_hot ? 2 : 1) && nvalid == 0; ++pass) {
            const bool spare_hot = (skip_hot && pass == 0);
            int scanned = 0;
            for (int cur = lru.tail; cur >= 0 && nvalid < want && scanned < max_scan;
                 cur = lru.nodes[(size_t)cur].prev, ++scanned) {
                auto& nd = lru.nodes[(size_t)cur];
                if (nd.flat_id < 0 || nd.on_nvme != 0 || nd.wb_inflight != 0) continue;
                if (spare_hot && cur != lru.tail && lru.is_hot_node(cur, hot_hint)) continue;
                const uint32_t fid = (uint32_t)nd.flat_id;
                if ((size_t)fid >= h_persisted.size()) continue;
                if (h_persisted[(size_t)fid] != 0) {
                    // NV-2 defense-in-depth: never rewrite an already-persisted NVMe page.
                    lru.mark_on_nvme(cur);
                    stats.duplicate_page_writes.fetch_add(1, std::memory_order_relaxed);
                    continue;
                }
                items[nvalid++] = SpillItem{fid, cur};
            }
        }
        if (nvalid == 0) {
            wb_policy.update_after_drain(lru.dirty_pages);
            return true;
        }

        std::sort(items, items + nvalid,
                  [](const SpillItem& a, const SpillItem& b) { return a.fid < b.fid; });

        const size_t active_bytes = half_page_bytes * 2u;
        uint64_t run_offs[kMaxWriteRun];
        const void* run_bufs[kMaxWriteRun];
        uint32_t run_lens[kMaxWriteRun];
        int run_start[kMaxWriteRun];
        int run_cnt[kMaxWriteRun];
        uint8_t run_ok[kMaxWriteRun];
        int nr = 0;
        int out_pg = 0;
        int i = 0;
        while (i < nvalid) {
            const uint32_t fid0 = items[i].fid;
            const int r_out0 = out_pg;
            int run = 0;
            int j = i;
            while (j < nvalid && run < kMaxWriteRun) {
                if (run > 0 && items[j].fid != fid0 + (uint32_t)run) break;
                uint8_t* dst_p = write_bounce + (size_t)out_pg * page_bytes;
                std::memcpy(dst_p, lru.pool + (size_t)items[j].node_idx * lru.entry_bytes,
                            active_bytes);
                if (active_bytes < page_bytes)
                    std::memset(dst_p + active_bytes, 0, page_bytes - active_bytes);
                ++run;
                ++out_pg;
                ++j;
            }
            run_offs[nr]  = (uint64_t)fid0 * (uint64_t)page_bytes;
            run_bufs[nr]  = write_bounce + (size_t)r_out0 * page_bytes;
            run_lens[nr]  = (uint32_t)((size_t)run * page_bytes);
            run_start[nr] = i;
            run_cnt[nr]   = run;
            run_ok[nr]    = 0u;
            ++nr;
            i = j;
        }

        const size_t total_bytes = (size_t)out_pg * page_bytes;
        int io_err = 0;
        bool all_ok = true;
#if !defined(__HIP_DEVICE_COMPILE__) && defined(__linux__)
        const char* uw_env = std::getenv("GX_KV_T3_URING_WRITE");
        const bool uw_on = !(uw_env && uw_env[0] == '0') && stats.using_direct;
        if (gxt3_v03::p1_gather_wb_enabled() && uw_on && nr >= 2) {
            all_ok = write_uring.write_runs(fd, run_offs, run_bufs, run_lens, nr,
                                            run_ok, io_err, stats.using_direct);
        } else if (uw_on && nr == 1 && total_bytes >= (1024u * 1024u)) {
            const bool w_ok = write_uring.write_all(fd, run_bufs[0], run_lens[0], run_offs[0],
                                                    stats.using_direct);
            run_ok[0] = w_ok ? 1u : 0u;
            all_ok = w_ok;
            if (!w_ok) io_err = errno ? errno : EIO;
        } else {
            for (int r = 0; r < nr; ++r) {
                int rerr = 0;
                if (pwrite_all_checked(fd, run_bufs[r], run_lens[r], run_offs[r], rerr)) {
                    run_ok[r] = 1u;
                } else {
                    all_ok = false;
                    io_err = rerr;
                    break;
                }
            }
        }
#else
        (void)total_bytes;
        for (int r = 0; r < nr; ++r) {
            int rerr = 0;
            if (pwrite_all_checked(fd, run_bufs[r], run_lens[r], run_offs[r], rerr)) {
                run_ok[r] = 1u;
            } else {
                all_ok = false;
                io_err = rerr;
                break;
            }
        }
#endif

        uint64_t ok_pages = 0;
        uint64_t ok_calls = 0;
        uint64_t ok_bytes = 0;
        bool failed = false;
        uint32_t fail_fid = 0u;
        // NV-8 checked I/O ordering: ONLY AFTER full-byte checked write succeeds do we mark
        // on_nvme & h_persisted for each run.
        for (int r = 0; r < nr; ++r) {
            if (run_ok[r] != 0u) {
                for (int m = 0; m < run_cnt[r]; ++m) {
                    const auto& it = items[run_start[r] + m];
                    lru.mark_on_nvme(it.node_idx);
                    h_persisted[(size_t)it.fid] = 1;
                }
                ok_pages += (uint64_t)run_cnt[r];
                ok_calls += 1u;
                ok_bytes += (uint64_t)run_lens[r];
            } else if (!failed) {
                failed = true;
                fail_fid = items[run_start[r]].fid;
            }
        }
        if (ok_pages > 0) {
            session_t3_flushes.fetch_add(ok_pages, std::memory_order_relaxed);
            stats.t3_flushes.fetch_add(ok_pages, std::memory_order_relaxed);
            stats.t3_flushes_nvme.fetch_add(ok_pages, std::memory_order_relaxed);
            stats.pwrite_calls.fetch_add(ok_calls, std::memory_order_relaxed);
            stats.pwrite_bytes.fetch_add(ok_bytes, std::memory_order_relaxed);
        }
        wb_policy.update_after_drain(lru.dirty_pages);
        if (!all_ok || failed) {
            const uint32_t sl0 = fail_fid / (uint32_t)dev_meta.max_pages;
            const uint32_t pg0 = fail_fid % (uint32_t)dev_meta.max_pages;
            latch_io_error(io_err ? io_err : EIO, "pwrite_dram_spill", sl0, pg0);
            return false;
        }
        return true;
    }

    // v0.3.0 P1: Asynchronous High/Low-Watermark (`85% -> 70%`) background dirty `DramLru`
    // writeback thread. Runs strictly between doorbells (yielding when `kv_inflight > 0` unless
    // `dirty_pages >= 95%` emergency), uses dedicated `async_write_bounce` + `async_write_uring`,
    // interlocks via `DramLru::Node::wb_inflight`, and strictly enforces NV-8 checked persistence.
    void wb_run_loop() {
        struct SpillItem {
            uint32_t fid;
            int node_idx;
        };
        SpillItem items[kMaxWriteRun];
        uint64_t run_offs[kMaxWriteRun];
        const void* run_bufs[kMaxWriteRun];
        uint32_t run_lens[kMaxWriteRun];
        int run_start[kMaxWriteRun];
        int run_cnt[kMaxWriteRun];
        uint8_t run_ok[kMaxWriteRun];

        while (!stop_flag.load(std::memory_order_acquire)) {
            std::unique_lock<std::mutex> lk(host_mu);
            wb_cv.wait_for(lk, std::chrono::milliseconds(5), [&]() {
                return stop_flag.load(std::memory_order_acquire) ||
                       (!fg_io_busy && !has_io_error() && wb_policy.should_drain(lru.dirty_pages));
            });
            if (stop_flag.load(std::memory_order_acquire)) break;
            if (fg_io_busy || has_io_error() || dram_only || fd < 0 || !async_write_bounce) continue;
            if (!wb_policy.should_drain(lru.dirty_pages)) continue;

            // Strict DualPath [N6] & HipFile O_DIRECT fd isolation: ALWAYS yield whenever any
            // foreground KV or MoE NVMe I/O is active (run_loop sync flush handles full-LRU emergencies).
            const auto& arb = ::gx::nvme::shared_nvme_arbiter();
            if (arb.kv_inflight.load(std::memory_order_acquire) > 0u ||
                arb.moe_inflight.load(std::memory_order_acquire) > 0u) {
                lk.unlock();
                std::this_thread::sleep_for(std::chrono::microseconds(200));
                continue;
            }

            const int want = wb_policy.slice_pages(lru.dirty_pages, kMaxWriteRun, 64);
            if (want <= 0) {
                wb_policy.update_after_drain(lru.dirty_pages);
                continue;
            }

            int nvalid = 0;
            const int hot_hint = cur_pg_hint_locked();
            const int max_scan = std::min(lru.cap_pages, want * 4);
            for (int pass = 0; pass < 2 && nvalid == 0; ++pass) {
                const bool spare_hot = (pass == 0);
                int scanned = 0;
                for (int cur = lru.tail; cur >= 0 && nvalid < want && scanned < max_scan;
                     cur = lru.nodes[(size_t)cur].prev, ++scanned) {
                    auto& nd = lru.nodes[(size_t)cur];
                    if (nd.flat_id < 0 || nd.on_nvme != 0 || nd.wb_inflight != 0) continue;
                    if (spare_hot && cur != lru.tail && lru.is_hot_node(cur, hot_hint)) continue;
                    const uint32_t fid = (uint32_t)nd.flat_id;
                    if ((size_t)fid >= h_persisted.size()) continue;
                    if (h_persisted[(size_t)fid] != 0) {
                        lru.mark_on_nvme(cur);
                        stats.duplicate_page_writes.fetch_add(1, std::memory_order_relaxed);
                        continue;
                    }
                    items[nvalid++] = SpillItem{fid, cur};
                }
            }
            if (nvalid == 0) {
                wb_policy.update_after_drain(lru.dirty_pages);
                continue;
            }

            std::sort(items, items + nvalid,
                      [](const SpillItem& a, const SpillItem& b) { return a.fid < b.fid; });

            const size_t active_bytes = half_page_bytes * 2u;
            int nr = 0;
            int out_pg = 0;
            int i = 0;
            while (i < nvalid) {
                const uint32_t fid0 = items[i].fid;
                const int r_out0 = out_pg;
                int run = 0;
                int j = i;
                while (j < nvalid && run < kMaxWriteRun) {
                    if (run > 0 && items[j].fid != fid0 + (uint32_t)run) break;
                    uint8_t* dst_p = async_write_bounce + (size_t)out_pg * page_bytes;
                    std::memcpy(dst_p, lru.pool + (size_t)items[j].node_idx * lru.entry_bytes,
                                active_bytes);
                    if (active_bytes < page_bytes)
                        std::memset(dst_p + active_bytes, 0, page_bytes - active_bytes);
                    lru.nodes[(size_t)items[j].node_idx].wb_inflight = 1;
                    ++run;
                    ++out_pg;
                    ++j;
                }
                run_offs[nr]  = (uint64_t)fid0 * (uint64_t)page_bytes;
                run_bufs[nr]  = async_write_bounce + (size_t)r_out0 * page_bytes;
                run_lens[nr]  = (uint32_t)((size_t)run * page_bytes);
                run_start[nr] = i;
                run_cnt[nr]   = run;
                run_ok[nr]    = 0u;
                ++nr;
                i = j;
            }
            const int my_fd = fd;
            const bool my_direct = stats.using_direct;
            const size_t total_bytes = (size_t)out_pg * page_bytes;
            ++wb_active_ops;
            lk.unlock();

            int io_err = 0;
            bool all_ok = true;
#if !defined(__HIP_DEVICE_COMPILE__) && defined(__linux__)
            const char* uw_env = std::getenv("GX_KV_T3_URING_WRITE");
            const bool uw_on = !(uw_env && uw_env[0] == '0') && my_direct;
            if (uw_on && nr >= 2) {
                all_ok = async_write_uring.write_runs(my_fd, run_offs, run_bufs, run_lens, nr,
                                                      run_ok, io_err, my_direct);
            } else if (uw_on && nr == 1 && total_bytes >= (1024u * 1024u)) {
                const bool w_ok = async_write_uring.write_all(my_fd, run_bufs[0], run_lens[0],
                                                              run_offs[0], my_direct);
                run_ok[0] = w_ok ? 1u : 0u;
                all_ok = w_ok;
                if (!w_ok) io_err = errno ? errno : EIO;
            } else {
                for (int r = 0; r < nr; ++r) {
                    int rerr = 0;
                    if (pwrite_all_checked(my_fd, run_bufs[r], run_lens[r], run_offs[r], rerr)) {
                        run_ok[r] = 1u;
                    } else {
                        all_ok = false;
                        io_err = rerr;
                        break;
                    }
                }
            }
#else
            (void)my_direct;
            (void)total_bytes;
            for (int r = 0; r < nr; ++r) {
                int rerr = 0;
                if (pwrite_all_checked(my_fd, run_bufs[r], run_lens[r], run_offs[r], rerr)) {
                    run_ok[r] = 1u;
                } else {
                    all_ok = false;
                    io_err = rerr;
                    break;
                }
            }
#endif

            lk.lock();
            uint64_t ok_pages = 0;
            uint64_t ok_calls = 0;
            uint64_t ok_bytes = 0;
            bool failed = false;
            uint32_t fail_fid = 0u;
            for (int r = 0; r < nr; ++r) {
                const bool rok = (run_ok[r] != 0u);
                for (int m = 0; m < run_cnt[r]; ++m) {
                    const auto& it = items[run_start[r] + m];
                    auto& nd = lru.nodes[(size_t)it.node_idx];
                    if (nd.flat_id == (int64_t)it.fid) {
                        nd.wb_inflight = 0;
                        // NV-8: mark persisted ONLY after full-byte checked write succeeded!
                        if (rok) {
                            lru.mark_on_nvme(it.node_idx);
                            if ((size_t)it.fid < h_persisted.size()) h_persisted[(size_t)it.fid] = 1;
                        }
                    }
                }
                if (rok) {
                    ok_pages += (uint64_t)run_cnt[r];
                    ok_calls += 1u;
                    ok_bytes += (uint64_t)run_lens[r];
                } else if (!failed) {
                    failed = true;
                    fail_fid = items[run_start[r]].fid;
                }
            }
            if (ok_pages > 0) {
                session_t3_flushes.fetch_add(ok_pages, std::memory_order_relaxed);
                stats.t3_flushes.fetch_add(ok_pages, std::memory_order_relaxed);
                stats.t3_flushes_nvme.fetch_add(ok_pages, std::memory_order_relaxed);
                stats.t3_async_wb_flushes.fetch_add(ok_pages, std::memory_order_relaxed);
                stats.pwrite_calls.fetch_add(ok_calls, std::memory_order_relaxed);
                stats.pwrite_bytes.fetch_add(ok_bytes, std::memory_order_relaxed);
            }
            if (!all_ok || failed) {
                const uint32_t sl0 = fail_fid / (uint32_t)dev_meta.max_pages;
                const uint32_t pg0 = fail_fid % (uint32_t)dev_meta.max_pages;
                latch_io_error(io_err ? io_err : EIO, "async_wb_pwrite_dram_spill", sl0, pg0);
            }
            wb_policy.update_after_drain(lru.dirty_pages);
            --wb_active_ops;
            lk.unlock();
            wb_done_cv.notify_all();
        }
    }

    bool dram_insert_wb_locked(std::unique_lock<std::mutex>& lk, uint32_t sl, uint32_t pg,
                               const void* src, uint8_t on_nvme_flag, int spill_hint = 64) {
        if (!lru.contains(sl, pg)) {
            if (gxt3_v03::p1_nvme_kv_enabled()) {
                lru.protect_hot_tail(cur_pg_hint_locked());
            }
            if (lru.tail_is_wb_inflight()) {
                wb_done_cv.wait(lk, [&]() { return !lru.tail_is_wb_inflight() || wb_active_ops == 0; });
                if (has_io_error()) return false;
            }
            if (lru.tail_needs_nvme_flush()) {
                if (dram_only) {
                    latch_io_error(ENOMEM, "dram_only_capacity_full", sl, pg);
                    return false;
                }
                if (!flush_dram_tail_to_nvme_locked(lk, spill_hint)) return false;
            }
        }
        if (!lru.insert(sl, pg, src, on_nvme_flag)) {
            latch_io_error(dram_only ? ENOMEM : EIO,
                           dram_only ? "dram_only_capacity_full" : "dram_lru_insert_failed", sl, pg);
            return false;
        }
        return true;
    }

    // Bulk write a completed page from host (used by synthetic jump fill / SessionStore restore).
    bool host_put_page(uint32_t sl, uint32_t pg, const void* page_4k, bool also_lru = true) {
        (void)also_lru;
        bool kick_wb = false;
        {
            std::unique_lock<std::mutex> lk(host_mu);
            if (has_io_error()) return false;
            if (!dram_only && (fd < 0 || !write_bounce)) return false;
            if (sl >= (uint32_t)kQsaLayers || pg >= (uint32_t)dev_meta.max_pages) return false;
            const size_t pidx = (size_t)sl * (size_t)dev_meta.max_pages + (size_t)pg;
            if (h_host_backed[pidx] != 0) {
                stats.duplicate_page_writes.fetch_add(1, std::memory_order_relaxed);
                return true;
            }
            if (!dram_insert_wb_locked(lk, sl, pg, page_4k, /*on_nvme=*/0, 64)) return false;
            h_host_backed[pidx] = 1;
            if (dev_meta.page_persisted) {
                const uint8_t one = 1;
                (void)hipSetDevice(dev);
                (void)hipMemcpy(dev_meta.page_persisted + pidx, &one, 1, hipMemcpyHostToDevice);
            }
            session_t2_evicts.fetch_add(1, std::memory_order_relaxed);
            stats.t2_dram_flushes.fetch_add(1, std::memory_order_relaxed);
            kick_wb = wb_enabled && wb_policy.should_drain(lru.dirty_pages);
        }
        if (kick_wb) wb_cv.notify_one();
        return true;
    }

    // Batched contiguous host write of `npg` pages starting at `pg0` (synthetic jump / SessionStore restore).
    bool host_put_pages_batch(uint32_t sl, uint32_t pg0, const void* pages_buf, int npg,
                              bool also_lru = true) {
        (void)also_lru;
        bool kick_wb = false;
        {
            std::unique_lock<std::mutex> lk(host_mu);
            if (has_io_error() || npg <= 0) return false;
            if (!dram_only && (fd < 0 || !write_bounce)) return false;
            if (sl >= (uint32_t)kQsaLayers || (uint64_t)pg0 + (uint64_t)npg > (uint64_t)dev_meta.max_pages)
                return false;
            const uint8_t* src = (const uint8_t*)pages_buf;
            for (int k = 0; k < npg; ++k) {
                const uint32_t pg = pg0 + (uint32_t)k;
                if (!dram_insert_wb_locked(lk, sl, pg, src + (size_t)k * page_bytes, /*on_nvme=*/0,
                                           std::max(64, npg - k)))
                    return false;
            }
            const size_t base = (size_t)sl * (size_t)dev_meta.max_pages + (size_t)pg0;
            std::memset(h_host_backed.data() + base, 1, (size_t)npg);
            if (dev_meta.page_persisted) {
                (void)hipSetDevice(dev);
                (void)hipMemset(dev_meta.page_persisted + base, 1, (size_t)npg);
            }
            session_t2_evicts.fetch_add((uint64_t)npg, std::memory_order_relaxed);
            stats.t2_dram_flushes.fetch_add((uint64_t)npg, std::memory_order_relaxed);
            kick_wb = wb_enabled && wb_policy.should_drain(lru.dirty_pages);
        }
        if (kick_wb) wb_cv.notify_one();
        return true;
    }

    // §52.2: Read an evicted page from Tier-2 DramLru or Tier-3 NVMe backing file (for SessionStore save).
    bool host_read_page(uint32_t sl, uint32_t pg, void* out_active_bytes) {
        std::lock_guard<std::mutex> lk(host_mu);
        if (has_io_error() || !out_active_bytes) return false;
        if (sl >= (uint32_t)kQsaLayers || pg >= (uint32_t)dev_meta.max_pages) return false;
        if (lru.lookup_copy_const(sl, pg, out_active_bytes)) return true;
        if (dram_only) {
            latch_io_error(ENOMEM, "host_read_page_dram_miss", sl, pg);
            return false;
        }
        if (fd < 0 || !nvme_bounce) return false;
        const size_t fid = (size_t)sl * (size_t)dev_meta.max_pages + (size_t)pg;
        int io_err = 0;
        if (lazy_kvdat_fd >= 0 && (int)pg < lazy_n_spill &&
            (fid >= h_persisted.size() || h_persisted[fid] == 0)) {
            if (!read_lazy_page_locked(sl, pg, out_active_bytes, io_err)) {
                latch_io_error(io_err, "host_read_page_lazy_kvdat", sl, pg);
                return false;
            }
            stats.t3_lazy_kvdat_reads.fetch_add(1, std::memory_order_relaxed);
            return true;
        }
        if (!pread_all_checked(fd, nvme_bounce, page_bytes, page_file_off(sl, pg), io_err)) {
            latch_io_error(io_err, "host_read_page_nvme", sl, pg);
            return false;
        }
        std::memcpy(out_active_bytes, nvme_bounce, half_page_bytes * 2u);
        return true;
    }

    // §52.2: Bind an unspilled prefix [0 .. npages) 1:1 into Tier-1 page tables after SessionStore restore
    // so unspilled sessions (<= kv_resident) immediately use v0.1.1's zero-tax unspilled fast path.
    bool host_bind_identity_prefix(int ntok, void* pin_buf_ptr, size_t pin_buf_bytes) {
        std::lock_guard<std::mutex> lk(host_mu);
        if (!dev_meta.page_slot || ntok < 0) return false;
        const int npages = (ntok + kPageToks - 1) / kPageToks;
        if (npages > dev_meta.vram_pages || npages > dev_meta.max_pages) return false;
        if (npages > 0 && (!pin_buf_ptr || pin_buf_bytes < (size_t)npages * sizeof(uint32_t)))
            return false;
        (void)hipSetDevice(dev);
        if (npages > 0) {
            int32_t* ids_pin = (int32_t*)pin_buf_ptr;
            for (int p = 0; p < npages; ++p) ids_pin[p] = p;
            const size_t ib = (size_t)npages * sizeof(int32_t);
            for (int sl = 0; sl < kQsaLayers; ++sl) {
                if (hipMemcpy(dev_meta.page_slot + (size_t)sl * dev_meta.max_pages, ids_pin, ib,
                              hipMemcpyHostToDevice) != hipSuccess)
                    return false;
                if (hipMemcpy(dev_meta.slot_owner + (size_t)sl * dev_meta.vram_pages, ids_pin, ib,
                              hipMemcpyHostToDevice) != hipSuccess)
                    return false;
            }
            uint32_t* st_pin = (uint32_t*)pin_buf_ptr;
            for (int p = 0; p < npages; ++p) st_pin[p] = 2u;
            for (int sl = 0; sl < kQsaLayers; ++sl) {
                if (hipMemcpy(dev_meta.slot_stamp + (size_t)sl * dev_meta.vram_pages, st_pin, ib,
                              hipMemcpyHostToDevice) != hipSuccess)
                    return false;
            }
        }
        uint32_t vc[kQsaLayers];
        const uint32_t vc0 = (npages < dev_meta.vram_pages) ? (uint32_t)npages : 0u;
        for (int sl = 0; sl < kQsaLayers; ++sl) vc[sl] = vc0;
        if (hipMemcpy(dev_meta.victim_cur, vc, sizeof(vc), hipMemcpyHostToDevice) != hipSuccess)
            return false;
        identity_broken.store(false, std::memory_order_release);
        spilled_after_rewind.store(false, std::memory_order_release);
        session_t2_evicts.store(0, std::memory_order_release);
        session_t3_flushes.store(0, std::memory_order_release);
        if (h_ring) __atomic_store_n(&h_ring->committed_pos, (uint32_t)ntok, __ATOMIC_RELEASE);
        return true;
    }

    // §52.2: Bind resident tail pages [n_spill .. npages) into Tier-1 slots [0 .. npages - n_spill)
    // after SessionStore restores pages [0 .. n_spill) into Tier-2/Tier-3 backing store.
    bool host_bind_spilled_tail(int n_spill, int npages, int ntok, void* pin_buf_ptr,
                                size_t pin_buf_bytes) {
        std::lock_guard<std::mutex> lk(host_mu);
        if (!dev_meta.page_slot || n_spill < 0 || npages < n_spill || npages > dev_meta.max_pages)
            return false;
        const int nres = npages - n_spill;
        if (nres > dev_meta.vram_pages) return false;
        if (nres > 0 && (!pin_buf_ptr || pin_buf_bytes < (size_t)nres * sizeof(uint32_t)))
            return false;
        (void)hipSetDevice(dev);
        if (nres > 0) {
            const size_t ib = (size_t)nres * sizeof(int32_t);
            int32_t* pin = (int32_t*)pin_buf_ptr;
            // page_slot[sl][n_spill + s] = s
            for (int s = 0; s < nres; ++s) pin[s] = s;
            for (int sl = 0; sl < kQsaLayers; ++sl) {
                if (hipMemcpy(dev_meta.page_slot + (size_t)sl * dev_meta.max_pages + (size_t)n_spill,
                              pin, ib, hipMemcpyHostToDevice) != hipSuccess)
                    return false;
            }
            // slot_owner[sl][s] = n_spill + s
            for (int s = 0; s < nres; ++s) pin[s] = n_spill + s;
            for (int sl = 0; sl < kQsaLayers; ++sl) {
                if (hipMemcpy(dev_meta.slot_owner + (size_t)sl * dev_meta.vram_pages, pin, ib,
                              hipMemcpyHostToDevice) != hipSuccess)
                    return false;
            }
            // slot_stamp[sl][s] = 2u
            uint32_t* st_pin = (uint32_t*)pin_buf_ptr;
            for (int s = 0; s < nres; ++s) st_pin[s] = 2u;
            for (int sl = 0; sl < kQsaLayers; ++sl) {
                if (hipMemcpy(dev_meta.slot_stamp + (size_t)sl * dev_meta.vram_pages, st_pin, ib,
                              hipMemcpyHostToDevice) != hipSuccess)
                    return false;
            }
        }
        uint32_t vc[kQsaLayers];
        const uint32_t vc0 = (nres < dev_meta.vram_pages) ? (uint32_t)nres : 0u;
        for (int sl = 0; sl < kQsaLayers; ++sl) vc[sl] = vc0;
        if (hipMemcpy(dev_meta.victim_cur, vc, sizeof(vc), hipMemcpyHostToDevice) != hipSuccess)
            return false;
        identity_broken.store(true, std::memory_order_release);
        spilled_after_rewind.store(true, std::memory_order_release);
        if (h_ring) __atomic_store_n(&h_ring->committed_pos, (uint32_t)ntok, __ATOMIC_RELEASE);
        return true;
    }

    void print_stats(const char* tag) const {
        const uint64_t dc = stats.doorbell_calls.load(std::memory_order_relaxed);
        const uint64_t pr = stats.pages_requested.load(std::memory_order_relaxed);
        const uint64_t t2 = stats.t2_dram_hits.load(std::memory_order_relaxed);
        const uint64_t t3 = stats.t3_nvme_reads.load(std::memory_order_relaxed);
        const uint64_t fl = stats.t3_flushes.load(std::memory_order_relaxed);
        const uint64_t dfl = stats.t2_dram_flushes.load(std::memory_order_relaxed);
        const uint64_t nfl = stats.t3_flushes_nvme.load(std::memory_order_relaxed);
        const uint64_t awb = stats.t3_async_wb_flushes.load(std::memory_order_relaxed);
        const uint64_t wc = stats.pwrite_calls.load(std::memory_order_relaxed);
        const uint64_t wb = stats.pwrite_bytes.load(std::memory_order_relaxed);
        const uint64_t dw = stats.duplicate_page_writes.load(std::memory_order_relaxed);
        const uint64_t ns = stats.nvme_total_ns.load(std::memory_order_relaxed);
        const uint64_t p2p_rd = stats.t3_p2p_reads.load(std::memory_order_relaxed);
        const uint64_t cruns = stats.t3_coalesced_runs.load(std::memory_order_relaxed);
        const uint64_t gbrid = stats.t3_gap_pages_bridged.load(std::memory_order_relaxed);
        const uint64_t lrd = stats.t3_lazy_kvdat_reads.load(std::memory_order_relaxed);
        const uint32_t sb = h_ring ? __atomic_load_n(&h_ring->spec_dropped_pages, __ATOMIC_RELAXED) : 0u;
        const uint32_t rie = h_ring ? __atomic_load_n(&h_ring->io_error, __ATOMIC_RELAXED) : 0u;
        const uint32_t ie = std::max(sticky_io_err.load(std::memory_order_relaxed), rie);
        const double avg_us = t3 ? ((double)ns / 1000.0) / (double)t3 : 0.0;
        std::printf("  [kv-t3 %s] rank %d: dram_only=%d doorbells=%llu req_pages=%llu t2_dram_hits=%llu "
                    "t3_nvme_reads=%llu (p2p=%llu runs=%llu gap=%llu lazy=%llu) flushes=%llu t3_flushes=%llu "
                    "(async_wb=%llu) t2_dram_flushes=%llu pwrite_calls=%llu pwrite_bytes=%llu dup_writes=%llu "
                    "spec_dropped=%u io_err=%u avg_nvme=%.1f us/pg (uring=%d direct=%d hipfile=%d)\n",
                    tag ? tag : "", rank, (int)dram_only, (unsigned long long)dc,
                    (unsigned long long)pr, (unsigned long long)t2, (unsigned long long)t3,
                    (unsigned long long)p2p_rd, (unsigned long long)cruns, (unsigned long long)gbrid,
                    (unsigned long long)lrd, (unsigned long long)fl, (unsigned long long)nfl,
                    (unsigned long long)awb, (unsigned long long)dfl, (unsigned long long)wc,
                    (unsigned long long)wb, (unsigned long long)dw, sb, ie, avg_us,
                    (int)stats.using_uring, (int)stats.using_direct, (int)stats.using_hipfile);
#if !defined(__HIP_DEVICE_COMPILE__) && defined(__linux__)
        if (rank == 0 && stats.using_hipfile && p2p_rd > 0u) {
            uint64_t l3_nvfs = 0u, l3_posix = 0u;
            if (::gx::nvme::shared_hipfile_driver().get_l3_read_stats(l3_nvfs, l3_posix)) {
                std::printf("  [kv-t3 %s] hipfile_l3: n_nvfs_reads=%llu n_posix_reads=%llu\n",
                            tag ? tag : "", (unsigned long long)l3_nvfs, (unsigned long long)l3_posix);
            }
        }
#endif
        const uint64_t d_sel = stats.delta_sel_pages.load(std::memory_order_relaxed) +
                               (h_ring ? h_ring->zero_db_sel_pages : 0ULL);
        const uint64_t d_vram = stats.delta_vram_hits.load(std::memory_order_relaxed) +
                                (h_ring ? h_ring->zero_db_vram_hits : 0ULL);
        const uint64_t d_dram = stats.delta_dram_hits.load(std::memory_order_relaxed);
        const uint64_t d_nvme = stats.delta_nvme_misses.load(std::memory_order_relaxed);
        if (d_sel > 0ULL || d_dram > 0ULL || d_nvme > 0ULL) {
            const double vhit_pct  = gxt3_v03::compute_delta_vram_hit_pct(d_sel, d_vram);
            const double reuse_pct = gxt3_v03::compute_delta_reuse_pct(d_sel, d_vram, d_dram);
            std::printf("  [kv-p2 %s] rank %d delta: sel=%llu vram_hits=%llu (%.1f%%) "
                        "dram_hits=%llu nvme_misses=%llu reuse=%.1f%%\n",
                        tag ? tag : "", rank, (unsigned long long)d_sel,
                        (unsigned long long)d_vram, vhit_pct, (unsigned long long)d_dram,
                        (unsigned long long)d_nvme, reuse_pct);
        }
    }

    // §52.2 Write-Back Tier-1 -> Tier-2 DRAM eviction handler:
    // Inserts dirty VRAM victims directly into DramLru with on_nvme = 0 and acks immediately
    // (0 live SSD writes while DRAM has room). Automatically batch-flushes sorted dirty tail runs
    // via O_DIRECT to NVMe ONLY when DramLru overflows (or latches ENOMEM in --kv-dram-only).
    bool flush_dirty_batch_locked(std::unique_lock<std::mutex>& lk, uint32_t sl, uint32_t n_evict) {
        if (n_evict == 0) return true;
        if (sl >= (uint32_t)kQsaLayers) {
            latch_io_error(EINVAL, "flush_dirty_batch_sl", sl, 0);
            return false;
        }
        const uint32_t cnt = std::min<uint32_t>(n_evict, (uint32_t)kMaxMissPages);
        uint64_t evicted = 0;
        for (uint32_t i = 0; i < cnt; ++i) {
            const uint32_t pg = h_ring->evict_page_ids[i];
            if (pg >= (uint32_t)dev_meta.max_pages) continue;
            const size_t pidx = (size_t)sl * (size_t)dev_meta.max_pages + (size_t)pg;
            if (h_host_backed[pidx] != 0) {
                // NV-2 defense-in-depth: never double-ingest an already-evicted page.
                stats.duplicate_page_writes.fetch_add(1, std::memory_order_relaxed);
                continue;
            }
            if (!dram_insert_wb_locked(lk, sl, pg, h_ring->evict_kv[i], /*on_nvme=*/0,
                                       std::max<int>(64, (int)(cnt - i)))) {
                return false;
            }
            h_host_backed[pidx] = 1;
            ++evicted;
        }
        if (evicted > 0) {
            session_t2_evicts.fetch_add(evicted, std::memory_order_relaxed);
            stats.t2_dram_flushes.fetch_add(evicted, std::memory_order_relaxed);
        }
        return true;
    }

    void run_loop() {
        (void)hipSetDevice(dev);
        const bool inject_hang = (std::getenv("GX_KV_T3_INJECT_HANG") != nullptr &&
                                  std::atoi(std::getenv("GX_KV_T3_INJECT_HANG")) != 0);
        uint64_t idle_spins = 0;
        uint64_t nvme_offs[kMaxMissPages];
        void* nvme_dsts[kMaxMissPages];
        std::vector<::gx::nvme::SparsePageReq> t3_reqs;
        std::vector<::gx::nvme::CoalescedRun> runs;
        std::vector<int64_t> dev_offs;
        t3_reqs.reserve((size_t)kMaxMissPages);
        runs.reserve((size_t)kMaxMissPages);
        dev_offs.reserve((size_t)kMaxMissPages);

        while (!stop_flag.load(std::memory_order_acquire)) {
            const uint32_t ep = __atomic_load_n(&h_ring->req_epoch, __ATOMIC_ACQUIRE);
            if (ep == last_seen_ep) {
                ++idle_spins;
                if (idle_spins < 40000) {
#if defined(__x86_64__)
                    __builtin_ia32_pause();
#endif
                } else {
                    std::this_thread::sleep_for(std::chrono::microseconds(50));
                }
                continue;
            }
            idle_spins = 0;
            last_seen_ep = ep;

            const uint32_t op = h_ring->req_op;
            if (op == kOpShutdown) {
                __atomic_store_n(&h_ring->ack_epoch, ep, __ATOMIC_RELEASE);
                break;
            }
            if (inject_hang && (op == kOpKvFetch || op == kOpKvEvictAndFetch)) {
                continue;
            }

            bool kick_wb = false;
            {
                std::unique_lock<std::mutex> lk(host_mu);
                // Strictly serialize wb_worker away from HipFile / O_DIRECT fd during doorbells.
                struct FgIoGuard {
                    bool& flag;
                    explicit FgIoGuard(bool& f) : flag(f) { flag = true; }
                    ~FgIoGuard() { flag = false; }
                } fg_guard(fg_io_busy);
                if (wb_active_ops > 0) drain_async_wb_locked(lk);
                if (has_io_error()) {
                    // Sticky I/O error: fail fast immediately so GPU sets errflag cleanly.
                    __atomic_store_n(&h_ring->ack_epoch, ep, __ATOMIC_RELEASE);
                    continue;
                }

                if (op == kOpKvFetch || op == kOpKvEvictFlush || op == kOpKvEvictAndFetch) {
                    stats.doorbell_calls.fetch_add(1, std::memory_order_relaxed);
                    const uint32_t sl = h_ring->req_layer;
                    const uint32_t ev_cnt =
                        (op == kOpKvEvictFlush || op == kOpKvEvictAndFetch)
                            ? std::min<uint32_t>(h_ring->evict_count, (uint32_t)kMaxMissPages)
                            : 0u;
                    const uint32_t rd_cnt =
                        (op == kOpKvFetch || op == kOpKvEvictAndFetch)
                            ? std::min<uint32_t>(h_ring->req_count, (uint32_t)kMaxMissPages)
                            : 0u;
                    const uint32_t d_sel = h_ring->delta_sel_pages;
                    const uint32_t d_vhit = h_ring->delta_vram_hits;
                    h_ring->delta_sel_pages = 0u;
                    h_ring->delta_vram_hits = 0u;
                    if (d_sel > 0u || d_vhit > 0u) {
                        stats.delta_sel_pages.fetch_add((uint64_t)d_sel, std::memory_order_relaxed);
                        stats.delta_vram_hits.fetch_add((uint64_t)d_vhit, std::memory_order_relaxed);
                    }

                    // Phase 1: Checked dirty-victim writeback BEFORE any fetch or GPU ack.
                    if (ev_cnt > 0 && !flush_dirty_batch_locked(lk, sl, ev_cnt)) {
                        __atomic_store_n(&h_ring->ack_epoch, ep, __ATOMIC_RELEASE);
                        continue;
                    }

                    // Phase 2: Checked cold-page fetch (Tier-2 DRAM LRU -> Lazy .kvdat / Coalesced HipFile P2P / io_uring).
                    if (rd_cnt > 0) {
                        stats.pages_requested.fetch_add(rd_cnt, std::memory_order_relaxed);
                        int n_t3 = 0;
                        int n_lazy = 0;
                        uint64_t t2_hits = 0;
                        bool dram_miss = false;
                        t3_reqs.clear();
                        uint32_t lazy_pgs[kMaxMissPages];
                        uint32_t lazy_slots[kMaxMissPages];

                        for (uint32_t i = 0; i < rd_cnt; ++i) {
                            h_ring->stage_vram_idx[i] = -1;
                            if (i + 1u < rd_cnt) lru.prefetch(sl, h_ring->miss_page_ids[i + 1u]);
                            const uint32_t pg = h_ring->miss_page_ids[i];
                            if (lru.lookup_copy(sl, pg, h_ring->stage_kv[i])) {
                                ++t2_hits;
                            } else if (dram_only) {
                                // §52.2 Hard Capacity Safety: never return zeroed/corrupt KV on DRAM miss!
                                latch_io_error(ENOMEM, "dram_only_lookup_miss", sl, pg);
                                dram_miss = true;
                                break;
                            } else {
                                const size_t fid = (size_t)sl * (size_t)dev_meta.max_pages + (size_t)pg;
                                if (lazy_kvdat_fd >= 0 && (int)pg < lazy_n_spill &&
                                    (fid >= h_persisted.size() || h_persisted[fid] == 0)) {
                                    lazy_pgs[n_lazy] = pg;
                                    lazy_slots[n_lazy] = i;
                                    ++n_lazy;
                                } else {
                                    t3_reqs.push_back(::gx::nvme::SparsePageReq{pg, i});
                                    ++n_t3;
                                }
                            }
                        }
                        if (t2_hits > 0) {
                            stats.t2_dram_hits.fetch_add(t2_hits, std::memory_order_relaxed);
                            if (d_sel > 0u)
                                stats.delta_dram_hits.fetch_add(t2_hits, std::memory_order_relaxed);
                        }
                        if (dram_miss) {
                            __atomic_store_n(&h_ring->ack_epoch, ep, __ATOMIC_RELEASE);
                            continue;
                        }

                        const size_t active_bytes = half_page_bytes * 2u;

                        // 2a. Serve any lazy-mounted cold .kvdat prefix pages directly (0 B T3 rewrites).
                        if (n_lazy > 0) {
                            const auto t0 = std::chrono::steady_clock::now();
                            ::gx::nvme::shared_nvme_arbiter().begin_kv((uint32_t)n_lazy);
                            bool ok = true;
                            int io_err = 0;
                            for (int k = 0; k < n_lazy; ++k) {
                                if (!read_lazy_page_locked(sl, lazy_pgs[k], h_ring->stage_kv[lazy_slots[k]], io_err)) {
                                    latch_io_error(io_err, "pread_lazy_kvdat", sl, lazy_pgs[k]);
                                    ok = false;
                                    break;
                                }
                                if (!dram_insert_wb_locked(lk, sl, lazy_pgs[k], h_ring->stage_kv[lazy_slots[k]],
                                                           /*on_nvme=*/1, std::max(64, n_lazy - k))) {
                                    ok = false;
                                    break;
                                }
                            }
                            ::gx::nvme::shared_nvme_arbiter().end_kv((uint32_t)n_lazy, (uint64_t)n_lazy * page_bytes);
                            const uint64_t ns = (uint64_t)std::chrono::duration_cast<std::chrono::nanoseconds>(
                                                    std::chrono::steady_clock::now() - t0).count();
                            if (!ok) {
                                __atomic_store_n(&h_ring->ack_epoch, ep, __ATOMIC_RELEASE);
                                continue;
                            }
                            stats.t3_nvme_reads.fetch_add((uint64_t)n_lazy, std::memory_order_relaxed);
                            stats.t3_lazy_kvdat_reads.fetch_add((uint64_t)n_lazy, std::memory_order_relaxed);
                            if (d_sel > 0u)
                                stats.delta_nvme_misses.fetch_add((uint64_t)n_lazy, std::memory_order_relaxed);
                            stats.nvme_total_ns.fetch_add(ns, std::memory_order_relaxed);
                        }

                        // 2b. Serve persisted Tier-3 NVMe misses via HKV coalesced runs -> Branch B HipFile P2P or Branch A io_uring.
                        if (n_t3 > 0) {
                            const auto t0 = std::chrono::steady_clock::now();
                            const uint8_t* pers_layer = h_persisted.data() + (size_t)sl * (size_t)dev_meta.max_pages;
                            ::gx::nvme::coalesce_page_runs_into(
                                t3_reqs, runs, page_bytes, /*max_gap_pages=*/1u, /*max_run_bytes=*/512u * 1024u,
                                pers_layer, (size_t)dev_meta.max_pages);
                            uint32_t total_run_pages = 0u;
                            uint32_t total_gaps = 0u;
                            for (const auto& r : runs) {
                                total_run_pages += r.num_pages;
                                total_gaps += r.gap_pages;
                            }
                            const bool drop_gaps_for_p2p =
                                (stats.using_hipfile && d_gather_vram != nullptr && gather_vram_pages > 0 &&
                                 total_gaps > 0u && total_run_pages > (uint32_t)gather_vram_pages &&
                                 (uint32_t)n_t3 <= (uint32_t)gather_vram_pages);
                            if (total_run_pages > (uint32_t)kMaxMissPages || drop_gaps_for_p2p) {
                                // Drop gap bridging to fit VRAM gather scratchpad (keeping strict P2P) or bounce cap.
                                ::gx::nvme::coalesce_page_runs_into(
                                    t3_reqs, runs, page_bytes, /*max_gap_pages=*/0u, /*max_run_bytes=*/512u * 1024u,
                                    pers_layer, (size_t)dev_meta.max_pages);
                                total_run_pages = 0u;
                                total_gaps = 0u;
                                for (const auto& r : runs) total_run_pages += r.num_pages;
                            }

                            ::gx::nvme::shared_nvme_arbiter().begin_kv((uint32_t)runs.size());
                            bool p2p_done = false;
                            bool ok = true;
                            int io_err = 0;

#if !defined(__HIP_DEVICE_COMPILE__) && defined(__linux__)
                            if (stats.using_hipfile && d_gather_vram != nullptr && hf_fh != nullptr &&
                                gather_vram_pages > 0 && total_run_pages <= (uint32_t)gather_vram_pages) {
                                dev_offs.resize(runs.size());
                                uint32_t vcur = 0u;
                                for (size_t ri = 0; ri < runs.size(); ++ri) {
                                    dev_offs[ri] = (int64_t)((size_t)vcur * page_bytes);
                                    vcur += runs[ri].num_pages;
                                }
                                const uint64_t layer_base = page_file_off(sl, 0u);
                                int herr = 0;
                                if (::gx::nvme::shared_hipfile_driver().batch_read_runs(
                                        hf_bh, hf_batch_cap, hf_fh, layer_base, runs.data(), runs.size(),
                                        page_bytes, d_gather_vram, dev_offs.data(), herr)) {
                                    // Map each requested miss directly to its VRAM page slot in d_gather_vram (0x DDR5 bounce!).
                                    vcur = 0u;
                                    for (size_t ri = 0; ri < runs.size(); ++ri) {
                                        const auto& r = runs[ri];
                                        for (uint32_t q = 0; q < r.req_count; ++q) {
                                            const auto& rq = t3_reqs[r.req_begin + q];
                                            h_ring->stage_vram_idx[rq.dst_slot] = (int32_t)(vcur + (rq.page_id - r.start_page));
                                        }
                                        vcur += r.num_pages;
                                    }
                                    p2p_done = true;
                                    stats.t3_p2p_reads.fetch_add((uint64_t)n_t3, std::memory_order_relaxed);
                                } else if (!hf_p2p_err_logged) {
                                    hf_p2p_err_logged = true;
                                    std::printf("  [kv-t3] rank %d hipFile batch fallback to io_uring (err=%d)\n",
                                                rank, herr);
                                    std::fflush(stdout);
                                }
                            }
#endif

                            if (!p2p_done) {
                                // Branch A: Coalesced io_uring O_DIRECT run reads into nvme_bounce + DramLru warm.
                                const int n_runs = (int)runs.size();
                                uint32_t run_lens[kMaxMissPages];
                                uint32_t bcur = 0u;
                                for (int ri = 0; ri < n_runs; ++ri) {
                                    nvme_offs[ri] = page_file_off(sl, runs[ri].start_page);
                                    nvme_dsts[ri] = nvme_bounce + (size_t)bcur * page_bytes;
                                    run_lens[ri]  = runs[ri].num_pages * (uint32_t)page_bytes;
                                    bcur += runs[ri].num_pages;
                                }
                                ok = uring.read_runs(fd, nvme_offs, nvme_dsts, run_lens, n_runs, io_err);
                                if (!ok) {
                                    ok = true;
                                    for (int ri = 0; ri < n_runs; ++ri) {
                                        if (!pread_all_checked(fd, nvme_dsts[ri], (size_t)run_lens[ri],
                                                               nvme_offs[ri], io_err)) {
                                            latch_io_error(io_err, "pread_cold_run", sl, runs[ri].start_page);
                                            ok = false;
                                            break;
                                        }
                                    }
                                }
                                if (ok) {
                                    for (int ri = 0; ri < n_runs; ++ri) {
                                        const auto& r = runs[ri];
                                        const uint8_t* rbase = (const uint8_t*)nvme_dsts[ri];
                                        uint32_t last_pg = UINT32_MAX;
                                        for (uint32_t q = 0; q < r.req_count; ++q) {
                                            const auto& rq = t3_reqs[r.req_begin + q];
                                            const uint8_t* src = rbase + (size_t)(rq.page_id - r.start_page) * page_bytes;
                                            std::memcpy(h_ring->stage_kv[rq.dst_slot], src, active_bytes);
                                            h_ring->stage_vram_idx[rq.dst_slot] = -1;
                                            if (rq.page_id != last_pg) {
                                                last_pg = rq.page_id;
                                                if (!dram_insert_wb_locked(lk, sl, rq.page_id, src, /*on_nvme=*/1,
                                                                           std::max(64, n_t3))) {
                                                    ok = false;
                                                    break;
                                                }
                                            }
                                        }
                                        if (!ok) break;
                                    }
                                }
                            }

                            ::gx::nvme::shared_nvme_arbiter().end_kv((uint32_t)runs.size(),
                                                                     (uint64_t)total_run_pages * page_bytes);
                            if (!ok) {
                                __atomic_store_n(&h_ring->ack_epoch, ep, __ATOMIC_RELEASE);
                                continue;
                            }
                            const uint64_t ns = (uint64_t)std::chrono::duration_cast<std::chrono::nanoseconds>(
                                                    std::chrono::steady_clock::now() - t0).count();
                            stats.t3_nvme_reads.fetch_add((uint64_t)n_t3, std::memory_order_relaxed);
                            if (d_sel > 0u)
                                stats.delta_nvme_misses.fetch_add((uint64_t)n_t3, std::memory_order_relaxed);
                            stats.t3_coalesced_runs.fetch_add((uint64_t)runs.size(), std::memory_order_relaxed);
                            stats.t3_gap_pages_bridged.fetch_add((uint64_t)total_gaps, std::memory_order_relaxed);
                            stats.nvme_total_ns.fetch_add(ns, std::memory_order_relaxed);
                        }
                    }
                    // Phase 3: Ack GPU ONLY after all pwrite + pread ops completed cleanly.
                    __atomic_store_n(&h_ring->ack_epoch, ep, __ATOMIC_RELEASE);
                    kick_wb = wb_enabled && wb_policy.should_drain(lru.dirty_pages);
                } else {
                    __atomic_store_n(&h_ring->ack_epoch, ep, __ATOMIC_RELEASE);
                }
            }
            if (kick_wb) wb_cv.notify_one();
        }
    }

    void shutdown() {
        stop_flag.store(true, std::memory_order_release);
        wb_cv.notify_all();
        if (worker.joinable()) worker.join();
        wb_cv.notify_all();
        if (wb_worker.joinable()) wb_worker.join();
        wb_enabled = false;
        wb_active_ops = 0;
        detach_lazy_kvdat_locked();
#if !defined(__HIP_DEVICE_COMPILE__) && defined(__linux__)
        write_uring.shutdown();
        async_write_uring.shutdown();
        if (hf_acquired) {
            if (hf_bh) { ::gx::nvme::shared_hipfile_driver().destroy_batch(hf_bh); hf_bh = nullptr; hf_batch_cap = 0u; }
            if (hf_fh) { ::gx::nvme::shared_hipfile_driver().deregister_fd(hf_fh); hf_fh = nullptr; }
            if (d_gather_vram) { ::gx::nvme::shared_hipfile_driver().deregister_vram(d_gather_vram); }
            ::gx::nvme::shared_hipfile_driver().release();
            hf_acquired = false;
        }
#endif
        if (d_gather_vram) {
            (void)hipSetDevice(dev);
            (void)hipFree(d_gather_vram);
            d_gather_vram = nullptr;
        }
        gather_vram_pages = 0;
        if (h_ring) h_ring->gather_vram = nullptr;
        stats.using_hipfile = false;
        uring.close_ring();
        lru.reset();
        h_host_backed.clear();
        h_persisted.clear();
        if (nvme_bounce) { std::free(nvme_bounce); nvme_bounce = nullptr; }
        if (write_bounce) { std::free(write_bounce); write_bounce = nullptr; }
        if (async_write_bounce) { std::free(async_write_bounce); async_write_bounce = nullptr; }
        if (fd >= 0) { ::close(fd); fd = -1; }
        if (!backing_path.empty()) { ::unlink(backing_path.c_str()); backing_path.clear(); }
        if (dev_meta.page_slot) {
            (void)hipSetDevice(dev);
            (void)hipFree(dev_meta.page_slot);
            (void)hipFree(dev_meta.slot_owner);
            (void)hipFree(dev_meta.slot_stamp);
            (void)hipFree(dev_meta.page_persisted);
            (void)hipFree(dev_meta.victim_cur);
            (void)hipFree(dev_meta.step_ctr);
            (void)hipFree(dev_meta.epoch_ctr);
            (void)hipFree(dev_meta.last_miss_cnt);
            (void)hipFree(dev_meta.last_evict_cnt);
            (void)hipFree(dev_meta.last_cur_slot);
            (void)hipFree(dev_meta.last_cur_pg);
            (void)hipFree(dev_meta.last_req_ep);
            dev_meta = KvPagerDev{};
        }
        if (h_ring) {
            (void)hipHostFree(h_ring);
            h_ring = d_ring = nullptr;
        }
        dram_only = false;
    }

    ~CardPager() { shutdown(); }
};

// ---------------------------------------------------------------- GPU Device Helpers & Kernels
// RDNA3 (gfx1100) multi-wave system coherence fences:
// __syncthreads() (s_barrier) does NOT drain per-wave global store queues (VSCNT) or invalidate
// per-CU L0/GL1 caches on non-polling waves 1..7. Every wave writing evict_kv MUST drain its
// system stores BEFORE __syncthreads() + tid==0 doorbell release, and every wave reading
// stage_kv MUST invalidate GL0/GL1/scalar caches AFTER tid==0 observes ack_epoch + __syncthreads().
__device__ static inline void d_sys_rel_fence() {
    __threadfence_system();
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX11__)
    asm volatile("s_waitcnt vmcnt(0) lgkmcnt(0)\n\ts_waitcnt_vscnt null, 0" ::: "memory");
#endif
}
__device__ static inline void d_sys_acq_fence() {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX11__)
    asm volatile("s_waitcnt vmcnt(0) lgkmcnt(0)\n\tbuffer_gl1_inv\n\tbuffer_gl0_inv\n\ts_gl1_inv\n\ts_dcache_inv" ::: "memory");
#else
    __threadfence_system();
#endif
}

// Pick one victim slot from the Tier-1 clock ring:
//   Pass 0: empty / stale rejected draft (`old_pg > protect_hi`) / clean (`pers == 1`) untouched in cur_st & prev_st
//   Pass 1: empty / stale / clean untouched in cur_st
//   Pass 2: dirty committed (`old_pg < cpg_done && pers == 0`) untouched in cur_st & prev_st
//   Pass 3: dirty committed untouched in cur_st
// Never evicts any page in `[protect_lo, protect_hi]` (active partial or current window/chunk pages).
__device__ static inline int32_t d_pick_victim_slot(
    uint32_t& vc, int& min_pass, uint32_t vp, const int32_t* __restrict__ owner,
    const uint32_t* __restrict__ stamp, const uint8_t* __restrict__ pers,
    uint32_t cur_st, uint32_t prev_st, int cpg_done, int protect_lo, int protect_hi) {
    for (int pass = min_pass; pass < 4; ++pass) {
        min_pass = pass;
        const bool clean_only = (pass < 2);
        const bool skip_prev = ((pass & 1) == 0);
        for (uint32_t tries = 0; tries < vp; ++tries) {
            const uint32_t s_v = stamp[vc];
            if (s_v != cur_st && (!skip_prev || s_v != prev_st)) {
                const int32_t old_pg = owner[vc];
                if (old_pg < 0) {
                    const int32_t chosen = (int32_t)vc;
                    vc = (vc + 1u < vp) ? (vc + 1u) : 0u;
                    return chosen;
                }
                const bool protected_pg = (old_pg >= protect_lo && old_pg <= protect_hi);
                if (!protected_pg) {
                    const bool is_stale_draft = (old_pg > protect_hi);
                    const bool is_committed = (old_pg < cpg_done);
                    const uint8_t pstate = pers[old_pg];
                    if (clean_only) {
                        if (is_stale_draft || (is_committed && pstate == 1)) {
                            const int32_t chosen = (int32_t)vc;
                            vc = (vc + 1u < vp) ? (vc + 1u) : 0u;
                            return chosen;
                        }
                    } else {
                        if (is_stale_draft || (is_committed && pstate != 2)) {
                            const int32_t chosen = (int32_t)vc;
                            vc = (vc + 1u < vp) ? (vc + 1u) : 0u;
                            return chosen;
                        }
                    }
                }
            }
            vc = (vc + 1u < vp) ? (vc + 1u) : 0u;
        }
    }
    min_pass = 4;
    return -1;
}

// Piggyback additional contiguous dirty committed pages (without evicting them from VRAM) so
// every NVMe write batch reaches >= kFlushBatchMin (16 pages = 64 KiB) whenever available.
__device__ static inline void d_pad_dirty_batch(
    uint32_t& ndirty, uint32_t* sh_ev_pg, uint32_t* sh_ev_slot, uint8_t* sh_ev_drop,
    const int32_t* __restrict__ pslot, uint8_t* __restrict__ pers,
    int cpg_done, int protect_lo, int protect_hi) {
    if (ndirty == 0 || ndirty >= (uint32_t)kFlushBatchMin) return;
    const int base_pg = (int)sh_ev_pg[0];
    // 1. Scan forward contiguously from base_pg + 1 (produces 1 single contiguous 64 KiB pwrite!)
    for (int pg = base_pg + 1; pg < cpg_done && ndirty < (uint32_t)kFlushBatchMin; ++pg) {
        if (pg >= protect_lo && pg <= protect_hi) continue;
        if (pers[pg] != 0) continue;
        const int32_t sl = pslot[pg];
        if (sl < 0) continue;
        pers[pg] = 2;
        sh_ev_pg[ndirty] = (uint32_t)pg;
        sh_ev_slot[ndirty] = (uint32_t)sl;
        sh_ev_drop[ndirty] = 0;
        ++ndirty;
    }
    // 2. If still < 16, scan backward contiguously from base_pg - 1
    for (int pg = base_pg - 1; pg >= 0 && ndirty < (uint32_t)kFlushBatchMin; --pg) {
        if (pg >= protect_lo && pg <= protect_hi) continue;
        if (pers[pg] != 0) continue;
        const int32_t sl = pslot[pg];
        if (sl < 0) continue;
        pers[pg] = 2;
        sh_ev_pg[ndirty] = (uint32_t)pg;
        sh_ev_slot[ndirty] = (uint32_t)sl;
        sh_ev_drop[ndirty] = 0;
        ++ndirty;
    }
}

__device__ static inline bool d_alloc_probe_slot(
    bool for_cur_pg, int cur_pg, uint32_t& vc, int& min_pass, uint32_t vp, int32_t* __restrict__ pslot,
    int32_t* __restrict__ owner, uint32_t* __restrict__ stamp, uint8_t* __restrict__ pers,
    uint32_t cur_st, uint32_t prev_st, int cpg_done, int protect_lo, int protect_hi,
    CoherentDoorbell* ring, uint32_t& ndirty, uint32_t* sh_ev_pg, uint32_t* sh_ev_slot,
    uint8_t* sh_ev_drop, int32_t& pending_cur_slot, int32_t& out_slot,
    uint32_t max_evict = (uint32_t)kMaxTokPages) {
    const int32_t chosen = d_pick_victim_slot(vc, min_pass, vp, owner, stamp, pers, cur_st, prev_st,
                                              cpg_done, protect_lo, protect_hi);
    if (chosen < 0) return false;
    stamp[chosen] = cur_st;
    const int32_t old_pg = owner[chosen];
    if (old_pg < 0) {
        if (for_cur_pg) {
            pslot[cur_pg] = chosen;
            owner[chosen] = cur_pg;
            pers[cur_pg] = 0;
        }
        out_slot = chosen;
        return true;
    }
    const bool is_stale = (old_pg > protect_hi);
    const bool is_clean = (!is_stale && old_pg < cpg_done && pers[old_pg] == 1);
    if (is_stale || is_clean) {
        if (is_stale) {
            __hip_atomic_fetch_add((unsigned*)&ring->spec_dropped_pages, 1u,
                                   __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
        }
        pslot[old_pg] = -1;
        if (for_cur_pg) {
            pslot[cur_pg] = chosen;
            owner[chosen] = cur_pg;
            pers[cur_pg] = 0;
        } else {
            owner[chosen] = -1;
        }
        out_slot = chosen;
        return true;
    }
    // Dirty committed victim (pers == 0, old_pg < cpg_done): MUST persist BEFORE reusing slot!
    if (ndirty >= max_evict) return false;
    pers[old_pg] = 2;  // mark flush in-flight
    sh_ev_pg[ndirty] = (uint32_t)old_pg;
    sh_ev_slot[ndirty] = (uint32_t)chosen;
    sh_ev_drop[ndirty] = 1;
    ++ndirty;
    if (for_cur_pg) pending_cur_slot = chosen;
    out_slot = chosen;
    return true;
}

// Shared core implementation for decode/batch probe (cur_pos pointer) and prefill-token probe.
__device__ static inline void d_kv_pager_probe_impl(
    KvPagerDev M, int pos, const int* __restrict__ idx_sel, const int* __restrict__ idx_nsel,
    const int8_t* __restrict__ k8_layer, const int8_t* __restrict__ v8_layer,
    int* __restrict__ errflag, int sl, int is_spec, int pf_protect_lo, int pf_protect_hi,
    int dc_box_on = 0) {
    if (!M.ring) return;
    __shared__ uint32_t sh_nmiss;
    __shared__ uint32_t sh_ndirty;
    __shared__ uint32_t sh_step;
    __shared__ int32_t sh_abort;
    __shared__ uint32_t sh_miss_pg[kMaxTokPages];
    __shared__ uint32_t sh_miss_slot[kMaxTokPages];
    __shared__ uint32_t sh_ev_pg[kMaxTokPages];
    __shared__ uint32_t sh_ev_slot[kMaxTokPages];
    __shared__ uint8_t sh_ev_drop[kMaxTokPages];
    const int tid = (int)threadIdx.x;
    GX_KACQ();

    int32_t* pslot = M.page_slot + (size_t)sl * M.max_pages;
    int32_t* owner = M.slot_owner + (size_t)sl * M.vram_pages;
    uint32_t* stamp = M.slot_stamp + (size_t)sl * M.vram_pages;
    uint8_t* pers = M.page_persisted + (size_t)sl * M.max_pages;

    const int cur_pg = pos >> 3;
    if (tid == 0) {
        sh_nmiss = 0;
        sh_ndirty = 0;
        sh_abort = 0;
        M.last_miss_cnt[sl] = 0;
        M.last_evict_cnt[sl] = 0;
        M.last_cur_slot[sl] = -1;
        if (cur_pg < 0 || cur_pg >= M.max_pages) {
            sh_abort = 1;
        } else if (__hip_atomic_load((unsigned*)&M.ring->io_error, __ATOMIC_ACQUIRE,
                                     __HIP_MEMORY_SCOPE_SYSTEM) != 0u) {
            if (errflag) *errflag = 1;
            sh_abort = 1;
        } else {
            const uint32_t st = ++M.step_ctr[sl];
            sh_step = st;
            const int32_t cs = pslot[cur_pg];
            if (cs >= 0) stamp[cs] = st;
        }
    }
    __syncthreads();
    if (sh_abort) return;

    const uint32_t cur_st = sh_step;
    const int nsel = (idx_nsel != nullptr) ? *idx_nsel : -1;
    const int sparse = (nsel > 0) ? 1 : 0;
    const int n = sparse ? nsel : (pos + 1);

    // Dense non-indexer attention beyond vram_pages cannot fit in Tier-1 simultaneously.
    // Pillar 3 (--kv-dc-box): lift this hard abort ONLY when DC-Box is enabled and supplying idx_sel/idx_nsel.
    const bool dc_box_supplying = (dc_box_on != 0 && idx_sel != nullptr && idx_nsel != nullptr);
    if (!sparse && cur_pg >= M.vram_pages && !dc_box_supplying) {
        if (tid == 0 && errflag) *errflag = 1;
        return;
    }

    // Parallel scan over selected cells: deduplicate missing cold pages via CAS(-1 -> -2).
    for (int i = tid; i < n; i += 256) {
        const int cell = sparse ? idx_sel[i] : i;
        const int pg = cell >> 3;
        if (pg < 0 || pg >= M.max_pages || pg == cur_pg) continue;
        if (i > 0) {
            const int prev_cell = sparse ? idx_sel[i - 1] : (i - 1);
            if ((prev_cell >> 3) == pg) continue;
        }
        const int32_t s = pslot[pg];
        if (s >= 0) {
            stamp[s] = cur_st;
        } else if (s == -1 && atomicCAS((int*)&pslot[pg], -1, -2) == -1) {
            const uint32_t k = atomicAdd(&sh_nmiss, 1u);
            if (k < (uint32_t)kMaxTokPages) sh_miss_pg[k] = (uint32_t)pg;
        }
    }
    __syncthreads();

    if (tid == 0) {
        const uint32_t nmiss =
            (sh_nmiss <= (uint32_t)kMaxTokPages) ? sh_nmiss : (uint32_t)kMaxTokPages;
        if (nmiss > 1u) {
            for (uint32_t gap = nmiss >> 1; gap > 0u; gap >>= 1) {
                for (uint32_t ii = gap; ii < nmiss; ++ii) {
                    const uint32_t key = sh_miss_pg[ii];
                    uint32_t jj = ii;
                    while (jj >= gap && sh_miss_pg[jj - gap] > key) {
                        sh_miss_pg[jj] = sh_miss_pg[jj - gap];
                        jj -= gap;
                    }
                    sh_miss_pg[jj] = key;
                }
            }
        }
        const bool need_cur = (pslot[cur_pg] < 0);
        if (need_cur || nmiss > 0) {
            // Determine committed token watermark (NV-3).
            uint32_t cpos = __hip_atomic_load((unsigned*)&M.ring->committed_pos, __ATOMIC_ACQUIRE,
                                              __HIP_MEMORY_SCOPE_SYSTEM);
            if (!is_spec && pf_protect_lo < 0 && (uint32_t)pos > cpos) {
                cpos = (uint32_t)pos;
                __hip_atomic_store((unsigned*)&M.ring->committed_pos, cpos, __ATOMIC_RELEASE,
                                   __HIP_MEMORY_SCOPE_SYSTEM);
            }
            int cpg_done = (int)(cpos >> 3);
            int protect_lo = cpg_done;
            int protect_hi = cur_pg;
            if (pf_protect_lo >= 0) {
                // Spilled prefill token probe: all pages < pf_protect_lo are committed; protect chunk [lo..hi].
                cpg_done = pf_protect_lo;
                protect_lo = pf_protect_lo;
                protect_hi = pf_protect_hi;
            }

            uint32_t vc = M.victim_cur[sl];
            int min_pass = 0;
            const uint32_t vp = (uint32_t)M.vram_pages;
            const uint32_t prev_st = cur_st - 1u;
            uint32_t ndirty = 0;
            int32_t pending_cur_slot = -1;

            bool ok = true;
            if (need_cur) {
                int32_t cs = -1;
                if (!d_alloc_probe_slot(true, cur_pg, vc, min_pass, vp, pslot, owner, stamp, pers, cur_st,
                                        prev_st, cpg_done, protect_lo, protect_hi, M.ring, ndirty,
                                        sh_ev_pg, sh_ev_slot, sh_ev_drop, pending_cur_slot, cs))
                    ok = false;
            }
            for (uint32_t k = 0; ok && k < nmiss; ++k) {
                int32_t slot = -1;
                if (!d_alloc_probe_slot(false, cur_pg, vc, min_pass, vp, pslot, owner, stamp, pers, cur_st,
                                        prev_st, cpg_done, protect_lo, protect_hi, M.ring, ndirty,
                                        sh_ev_pg, sh_ev_slot, sh_ev_drop, pending_cur_slot, slot)) {
                    ok = false;
                    break;
                }
                sh_miss_slot[k] = (uint32_t)slot;
            }
            M.victim_cur[sl] = vc;

            if (!ok) {
                // Roll back any -2 claims / in-flight marks cleanly and signal errflag.
                for (uint32_t k = 0; k < nmiss; ++k) {
                    if (pslot[sh_miss_pg[k]] == -2) pslot[sh_miss_pg[k]] = -1;
                }
                for (uint32_t e = 0; e < ndirty; ++e) {
                    if (pers[sh_ev_pg[e]] == 2) pers[sh_ev_pg[e]] = 0;
                }
                if (errflag) *errflag = 1;
                sh_abort = 1;
            } else {
                // Pad small dirty eviction batches up to kFlushBatchMin (16 pages = 64 KiB) contiguously.
                if (ndirty > 0) {
                    d_pad_dirty_batch(ndirty, sh_ev_pg, sh_ev_slot, sh_ev_drop, pslot, pers, cpg_done,
                                      protect_lo, protect_hi);
                }
                sh_ndirty = ndirty;
                M.last_miss_cnt[sl] = (int32_t)nmiss;
                M.last_evict_cnt[sl] = (int32_t)ndirty;
                M.last_cur_slot[sl] = pending_cur_slot;
                M.last_cur_pg[sl] = cur_pg;
            }
        }
    }
    __syncthreads();
    if (sh_abort) return;

    const uint32_t nmiss = (uint32_t)M.last_miss_cnt[sl];
    const uint32_t ndirty = sh_ndirty;
    if (nmiss == 0 && ndirty == 0) return;  // All allocations were empty/clean drops!

    // Parallel 256-thread 128-bit copy of all dirty victim pages from VRAM into coherent evict_kv.
    const uint32_t hu4 = M.half_page_bytes >> 4;
    const uint32_t pu4 = M.page_bytes >> 4;
    for (uint32_t e = 0; e < ndirty; ++e) {
        const uint32_t slot = sh_ev_slot[e];
        uint4* dst4 = (uint4*)M.ring->evict_kv[e];
        const uint4* srck = (const uint4*)(k8_layer + (size_t)slot * (size_t)M.half_page_bytes);
        const uint4* srcv = (const uint4*)(v8_layer + (size_t)slot * (size_t)M.half_page_bytes);
        for (uint32_t u = (uint32_t)tid; u < hu4; u += 256u) {
            dst4[u] = srck[u];
            dst4[hu4 + u] = srcv[u];
        }
        for (uint32_t u = 2u * hu4 + (uint32_t)tid; u < pu4; u += 256u) {
            dst4[u] = make_uint4(0u, 0u, 0u, 0u);
        }
    }
    if (ndirty > 0u) d_sys_rel_fence();
    __syncthreads();

    if (tid == 0) {
        for (uint32_t e = 0; e < ndirty; ++e) {
            M.ring->evict_page_ids[e] = sh_ev_pg[e];
            M.ring->evict_slots[e] = sh_ev_slot[e];
            M.ring->evict_drop[e] = sh_ev_drop[e];
        }
        for (uint32_t k = 0; k < nmiss; ++k) {
            M.ring->miss_page_ids[k] = sh_miss_pg[k];
            M.ring->target_slots[k] = sh_miss_slot[k];
        }
        M.ring->req_op = (ndirty > 0 && nmiss > 0) ? kOpKvEvictAndFetch
                                                   : (ndirty > 0 ? kOpKvEvictFlush : kOpKvFetch);
        M.ring->req_layer = (uint32_t)sl;
        M.ring->req_count = nmiss;
        M.ring->evict_count = ndirty;
        const uint32_t ep = ++(*M.epoch_ctr);
        M.last_req_ep[sl] = ep;
        d_sys_rel_fence();
        __hip_atomic_store((unsigned*)&M.ring->req_epoch, ep, __ATOMIC_RELEASE,
                           __HIP_MEMORY_SCOPE_SYSTEM);
        d_sys_rel_fence();
    }
}

// Step 1 (decode / batch): runs right after tp2_idx_step, BEFORE k_qsa_qkv_fused / k_qsa_prep_fused.
__global__ void k_kv_pager_probe(KvPagerDev M, const int* __restrict__ cur_pos,
                                 const int* __restrict__ idx_sel, const int* __restrict__ idx_nsel,
                                 const int8_t* __restrict__ k8_layer,
                                 const int8_t* __restrict__ v8_layer,
                                 int* __restrict__ errflag, int sl, int is_spec,
                                 int dc_box_on = 0) {
    if (!M.ring) return;
    d_kv_pager_probe_impl(M, *cur_pos, idx_sel, idx_nsel, k8_layer, v8_layer, errflag, sl, is_spec,
                          -1, -1, dc_box_on);
}

// Prefill per-token cold-page probe (used in pfc_qsa_sub_attn only once pos0 + nt > kv_res).
__global__ void k_kv_pager_probe_pf_tok(KvPagerDev M, int pos, const int* __restrict__ idx_sel,
                                        const int* __restrict__ idx_nsel,
                                        const int8_t* __restrict__ k8_layer,
                                        const int8_t* __restrict__ v8_layer,
                                        int* __restrict__ errflag, int sl, int chunk_pg0,
                                        int chunk_pg1, int dc_box_on = 0) {
    if (!M.ring) return;
    d_kv_pager_probe_impl(M, pos, idx_sel, idx_nsel, k8_layer, v8_layer, errflag, sl, 0,
                          chunk_pg0, chunk_pg1, dc_box_on);
}

// Step 2 (runs AFTER k_qsa_qkv_fused, BEFORE k_qsa_prep_fused / k_qsa_attn_*):
// Waits for checked pwrite + pread ack_epoch, verifies io_error == 0, commits persisted bits &
// victim drops, binds pending cur_pg slot, and installs fetched 4 KiB pages into Tier-1 VRAM.
__global__ void k_kv_pager_wait_install(KvPagerDev M, int8_t* __restrict__ k8_layer,
                                        int8_t* __restrict__ v8_layer, int* __restrict__ errflag,
                                        int sl) {
    GX_KACQ();
    if (!M.ring) return;
    const int nmiss = M.last_miss_cnt[sl];
    const int ndirty = M.last_evict_cnt[sl];
    if (nmiss <= 0 && ndirty <= 0) return;  // Zero-miss, zero-evict fast path!

    __shared__ int sh_ok;
    const int tid = (int)threadIdx.x;
    if (tid == 0) {
        const uint32_t want = M.last_req_ep[sl];
        const long long t0 = wall_clock64();
        const long long lim = (long long)M.timeout_us * 100ll;  // 100 MHz steady clock on gfx1100
        int ok = 1;
        int iter = 0;
        while (__hip_atomic_load((unsigned*)&M.ring->ack_epoch, __ATOMIC_RELAXED,
                                 __HIP_MEMORY_SCOPE_SYSTEM) < want) {
            __builtin_amdgcn_s_sleep(1);
            if ((++iter & 63) == 0) {
                if ((long long)(wall_clock64() - t0) > lim) {
                    unsigned exp_io = 0u;
                    __hip_atomic_compare_exchange_strong((unsigned*)&M.ring->io_error, &exp_io,
                                                         110u, __ATOMIC_ACQ_REL, __ATOMIC_RELAXED,
                                                         __HIP_MEMORY_SCOPE_SYSTEM);
                    if (errflag) *errflag = 1;
                    ok = 0;
                    break;
                }
            }
        }
        if (ok && __hip_atomic_load((unsigned*)&M.ring->io_error, __ATOMIC_ACQUIRE,
                                    __HIP_MEMORY_SCOPE_SYSTEM) != 0u) {
            if (errflag) *errflag = 1;
            ok = 0;
        }
        sh_ok = ok;
    }
    __syncthreads();
    d_sys_acq_fence();

    int32_t* pslot = M.page_slot + (size_t)sl * M.max_pages;
    int32_t* owner = M.slot_owner + (size_t)sl * M.vram_pages;
    uint8_t* pers = M.page_persisted + (size_t)sl * M.max_pages;
    uint32_t* stamp = M.slot_stamp + (size_t)sl * M.vram_pages;

    if (!sh_ok) {
        // Watchdog timeout or checked I/O error: release claims & revert flush-in-flight marks
        // cleanly without overwriting victim VRAM slots.
        if (tid == 0) {
            for (int k = 0; k < nmiss; ++k) {
                const uint32_t pg = M.ring->miss_page_ids[k];
                if ((int32_t)pg < M.max_pages && pslot[pg] == -2) pslot[pg] = -1;
            }
            for (int e = 0; e < ndirty; ++e) {
                const uint32_t pg = M.ring->evict_page_ids[e];
                if ((int32_t)pg < M.max_pages && pers[pg] == 2) pers[pg] = 0;
            }
            M.last_miss_cnt[sl] = 0;
            M.last_evict_cnt[sl] = 0;
            M.last_cur_slot[sl] = -1;
            M.ring->pending_cur_cnt = 0u;
        }
        return;
    }
    __threadfence_system();

    // Commit persisted marks, release evicted victim slots, and bind pending cur_pg slot(s).
    if (tid == 0) {
        for (int e = 0; e < ndirty; ++e) {
            const uint32_t pg = M.ring->evict_page_ids[e];
            const uint32_t slot = M.ring->evict_slots[e];
            if ((int32_t)pg < M.max_pages) pers[pg] = 1;
            if (M.ring->evict_drop[e] != 0) {
                if ((int32_t)pg < M.max_pages && pslot[pg] == (int32_t)slot) pslot[pg] = -1;
                if ((int32_t)slot < M.vram_pages && owner[slot] == (int32_t)pg) owner[slot] = -1;
            }
        }
        const int32_t cur_slot = M.last_cur_slot[sl];
        const int32_t cur_pg = M.last_cur_pg[sl];
        if (cur_slot == -2) {
            const uint32_t pcnt = M.ring->pending_cur_cnt;
            const uint32_t lim = (pcnt <= (uint32_t)gxt3_v03::kP1MaxPendingCur)
                                     ? pcnt
                                     : (uint32_t)gxt3_v03::kP1MaxPendingCur;
            const uint32_t cur_st = M.step_ctr[sl];
            for (uint32_t i = 0u; i < lim; ++i) {
                const int32_t cpg = M.ring->pending_cur_pgs[i];
                const int32_t csl = M.ring->pending_cur_slots[i];
                if (csl >= 0 && csl < M.vram_pages && cpg >= 0 && cpg < M.max_pages) {
                    pslot[cpg] = csl;
                    owner[csl] = cpg;
                    pers[cpg] = 0;
                    stamp[csl] = cur_st;
                }
            }
            M.ring->pending_cur_cnt = 0u;
        } else if (cur_slot >= 0 && cur_slot < M.vram_pages && cur_pg >= 0 && cur_pg < M.max_pages) {
            pslot[cur_pg] = cur_slot;
            owner[cur_slot] = cur_pg;
            pers[cur_pg] = 0;
            stamp[cur_slot] = M.step_ctr[sl];
        }
    }
    __syncthreads();
    if (nmiss > 0) d_sys_acq_fence();

    // Install fetched cold pages into Tier-1 VRAM via 256-thread 128-bit uint4 vectorized copies.
    const uint32_t hu4 = M.half_page_bytes >> 4;
    const uint32_t active_u4 = 2u * hu4;
    for (int k = 0; k < nmiss; ++k) {
        const uint32_t pg = M.ring->miss_page_ids[k];
        const uint32_t slot = M.ring->target_slots[k];
        if (slot >= (uint32_t)M.vram_pages || pg >= (uint32_t)M.max_pages) continue;
        const int32_t vidx = M.ring->stage_vram_idx[k];
        const uint4* src4 = (vidx >= 0 && M.ring->gather_vram != nullptr)
                                ? (const uint4*)(M.ring->gather_vram + (size_t)vidx * (size_t)M.page_bytes)
                                : (const uint4*)M.ring->stage_kv[k];
        uint4* dstk = (uint4*)(k8_layer + (size_t)slot * (size_t)M.half_page_bytes);
        uint4* dstv = (uint4*)(v8_layer + (size_t)slot * (size_t)M.half_page_bytes);
        for (uint32_t u = (uint32_t)tid; u < active_u4; u += 256u) {
            if (u < hu4) dstk[u] = src4[u];
            else dstv[u - hu4] = src4[u];
        }
        if (tid == 0) {
            pslot[pg] = (int32_t)slot;
            owner[slot] = (int32_t)pg;
            pers[pg] = 1;  // Loaded from Tier-2/Tier-3 -> already persisted (future drop = 0 B!)
        }
    }
    __threadfence();
    __syncthreads();
}

// Prefill chunk prep (runs right before k_pfc_kv_append32 when A.kv_page_slot != nullptr):
// Ensures all pages [pg0 .. pg1] of the incoming prefill chunk have Tier-1 VRAM slots, flushing
// any dirty committed victims (< pg0) in a single batched checked O_DIRECT write (64 KiB..1 MiB)
// and waiting for verified ack BEFORE binding the new chunk pages into those slots.
__global__ void k_kv_pager_prefill_prep(KvPagerDev M, int pg0, int pg1,
                                        int8_t* __restrict__ k8_layer,
                                        int8_t* __restrict__ v8_layer,
                                        int* __restrict__ errflag, int sl,
                                        int fetch_pg0 = 0) {
    if (!M.ring || pg1 < pg0) return;
    __shared__ uint32_t sh_ndirty;
    __shared__ uint32_t sh_step;
    __shared__ int32_t sh_ok;
    __shared__ int32_t sh_fetch_pg0;
    __shared__ int32_t sh_fetch_slot;
    __shared__ uint32_t sh_ev_pg[kMaxTokPages];
    __shared__ uint32_t sh_ev_slot[kMaxTokPages];
    __shared__ uint8_t sh_ev_drop[kMaxTokPages];
    __shared__ int32_t sh_new_pg[kMaxTokPages];
    const int tid = (int)threadIdx.x;
    GX_KACQ();

    int32_t* pslot = M.page_slot + (size_t)sl * M.max_pages;
    int32_t* owner = M.slot_owner + (size_t)sl * M.vram_pages;
    uint32_t* stamp = M.slot_stamp + (size_t)sl * M.vram_pages;
    uint8_t* pers = M.page_persisted + (size_t)sl * M.max_pages;

    if (tid == 0) {
        sh_ndirty = 0;
        sh_ok = 1;
        sh_fetch_pg0 = 0;
        sh_fetch_slot = -1;
        if (pg0 < 0 || pg1 >= M.max_pages || (pg1 - pg0 + 1) > kMaxTokPages) {
            if (errflag) *errflag = 1;
            sh_ok = 0;
        } else if (__hip_atomic_load((unsigned*)&M.ring->io_error, __ATOMIC_ACQUIRE,
                                     __HIP_MEMORY_SCOPE_SYSTEM) != 0u) {
            if (errflag) *errflag = 1;
            sh_ok = 0;
        } else {
            const uint32_t st = ++M.step_ctr[sl];
            sh_step = st;
            const uint32_t prev_st = st - 1u;
            uint32_t vc = M.victim_cur[sl];
            const uint32_t vp = (uint32_t)M.vram_pages;

            // Pin any pages in [pg0 .. pg1] that are already resident.
            for (int pg = pg0; pg <= pg1; ++pg) {
                const int32_t s = pslot[pg];
                if (s >= 0) stamp[s] = st;
            }
            const bool need_fetch_pg0 = (fetch_pg0 != 0 && pslot[pg0] < 0);

            uint32_t ndirty = 0;
            int min_pass = 0;
            for (int pg = pg0; pg <= pg1; ++pg) {
                if (pslot[pg] >= 0) continue;
                const int32_t chosen = d_pick_victim_slot(vc, min_pass, vp, owner, stamp, pers, st, prev_st,
                                                          pg0, pg0, pg1);
                if (chosen < 0) {
                    sh_ok = 0;
                    break;
                }
                stamp[chosen] = st;
                const int32_t old_pg = owner[chosen];
                if (old_pg < 0) {
                    pslot[pg] = chosen;
                    owner[chosen] = pg;
                    pers[pg] = 0;
                } else if (old_pg > pg1 || (old_pg < pg0 && pers[old_pg] == 1)) {
                    pslot[old_pg] = -1;
                    pslot[pg] = chosen;
                    owner[chosen] = pg;
                    pers[pg] = 0;
                } else {
                    if (ndirty >= (uint32_t)kMaxTokPages) {
                        sh_ok = 0;
                        break;
                    }
                    pers[old_pg] = 2;
                    sh_ev_pg[ndirty] = (uint32_t)old_pg;
                    sh_ev_slot[ndirty] = (uint32_t)chosen;
                    sh_ev_drop[ndirty] = 1;
                    sh_new_pg[ndirty] = pg;
                    ++ndirty;
                }
                if (need_fetch_pg0 && pg == pg0) {
                    sh_fetch_pg0 = 1;
                    sh_fetch_slot = chosen;
                }
            }
            M.victim_cur[sl] = vc;

            if (!sh_ok) {
                for (uint32_t e = 0; e < ndirty; ++e) {
                    if (pers[sh_ev_pg[e]] == 2) pers[sh_ev_pg[e]] = 0;
                }
                sh_fetch_pg0 = 0;
                if (errflag) *errflag = 1;
            } else if (ndirty > 0) {
                const uint32_t orig_nd = ndirty;
                d_pad_dirty_batch(ndirty, sh_ev_pg, sh_ev_slot, sh_ev_drop, pslot, pers, pg0, pg0,
                                  pg1);
                for (uint32_t e = orig_nd; e < ndirty; ++e) sh_new_pg[e] = -1;
                sh_ndirty = ndirty;
            }
        }
    }
    __syncthreads();
    if (!sh_ok || (sh_ndirty == 0 && sh_fetch_pg0 == 0)) return;

    const uint32_t ndirty = sh_ndirty;
    const uint32_t hu4 = M.half_page_bytes >> 4;
    const uint32_t pu4 = M.page_bytes >> 4;
    for (uint32_t e = 0; e < ndirty; ++e) {
        const uint32_t slot = sh_ev_slot[e];
        uint4* dst4 = (uint4*)M.ring->evict_kv[e];
        const uint4* srck = (const uint4*)(k8_layer + (size_t)slot * (size_t)M.half_page_bytes);
        const uint4* srcv = (const uint4*)(v8_layer + (size_t)slot * (size_t)M.half_page_bytes);
        for (uint32_t u = (uint32_t)tid; u < hu4; u += 256u) {
            dst4[u] = srck[u];
            dst4[hu4 + u] = srcv[u];
        }
        for (uint32_t u = 2u * hu4 + (uint32_t)tid; u < pu4; u += 256u) {
            dst4[u] = make_uint4(0u, 0u, 0u, 0u);
        }
    }
    if (ndirty > 0u) d_sys_rel_fence();
    __syncthreads();

    if (tid == 0) {
        for (uint32_t e = 0; e < ndirty; ++e) {
            M.ring->evict_page_ids[e] = sh_ev_pg[e];
            M.ring->evict_slots[e] = sh_ev_slot[e];
            M.ring->evict_drop[e] = sh_ev_drop[e];
        }
        if (sh_fetch_pg0) {
            M.ring->miss_page_ids[0] = (uint32_t)pg0;
            M.ring->target_slots[0] = (uint32_t)sh_fetch_slot;
        }
        M.ring->req_op = (ndirty > 0 && sh_fetch_pg0)
                             ? kOpKvEvictAndFetch
                             : (ndirty > 0 ? kOpKvEvictFlush : kOpKvFetch);
        M.ring->req_layer = (uint32_t)sl;
        M.ring->req_count = sh_fetch_pg0 ? 1u : 0u;
        M.ring->evict_count = ndirty;
        const uint32_t ep = ++(*M.epoch_ctr);
        d_sys_rel_fence();
        __hip_atomic_store((unsigned*)&M.ring->req_epoch, ep, __ATOMIC_RELEASE,
                           __HIP_MEMORY_SCOPE_SYSTEM);
        d_sys_rel_fence();

        // Wait for checked pwrite/pread ack BEFORE releasing/binding any victim VRAM slot!
        const long long t0 = wall_clock64();
        const long long lim = (long long)M.timeout_us * 100ll;
        int ok = 1;
        int iter = 0;
        while (__hip_atomic_load((unsigned*)&M.ring->ack_epoch, __ATOMIC_RELAXED,
                                 __HIP_MEMORY_SCOPE_SYSTEM) < ep) {
            __builtin_amdgcn_s_sleep(1);
            if ((++iter & 63) == 0 && ((long long)(wall_clock64() - t0) > lim)) {
                unsigned exp_io = 0u;
                __hip_atomic_compare_exchange_strong((unsigned*)&M.ring->io_error, &exp_io,
                                                     110u, __ATOMIC_ACQ_REL, __ATOMIC_RELAXED,
                                                     __HIP_MEMORY_SCOPE_SYSTEM);
                if (errflag) *errflag = 1;
                ok = 0;
                break;
            }
        }
        if (ok && __hip_atomic_load((unsigned*)&M.ring->io_error, __ATOMIC_ACQUIRE,
                                    __HIP_MEMORY_SCOPE_SYSTEM) != 0u) {
            if (errflag) *errflag = 1;
            ok = 0;
        }
        sh_ok = ok;
        if (!ok) {
            for (uint32_t e = 0; e < ndirty; ++e) {
                if (pers[sh_ev_pg[e]] == 2) pers[sh_ev_pg[e]] = 0;
            }
        } else {
            __threadfence_system();
            for (uint32_t e = 0; e < ndirty; ++e) {
                const uint32_t old_pg = sh_ev_pg[e];
                const uint32_t slot = sh_ev_slot[e];
                pers[old_pg] = 1;
                if (sh_ev_drop[e] != 0) {
                    if (pslot[old_pg] == (int32_t)slot) pslot[old_pg] = -1;
                    const int32_t npg = sh_new_pg[e];
                    if (npg >= 0 && npg < M.max_pages) {
                        pslot[npg] = (int32_t)slot;
                        owner[slot] = npg;
                        pers[npg] = 0;
                        stamp[slot] = sh_step;
                    } else {
                        owner[slot] = -1;
                    }
                }
            }
        }
    }
    __syncthreads();
    if (!sh_ok) return;
    if (sh_fetch_pg0 && sh_fetch_slot >= 0 && sh_fetch_slot < M.vram_pages) {
        d_sys_acq_fence();
        const int32_t vidx0 = M.ring->stage_vram_idx[0];
        const uint4* src4 = (vidx0 >= 0 && M.ring->gather_vram != nullptr)
                                ? (const uint4*)(M.ring->gather_vram + (size_t)vidx0 * (size_t)M.page_bytes)
                                : (const uint4*)M.ring->stage_kv[0];
        uint4* dstk = (uint4*)(k8_layer + (size_t)sh_fetch_slot * (size_t)M.half_page_bytes);
        uint4* dstv = (uint4*)(v8_layer + (size_t)sh_fetch_slot * (size_t)M.half_page_bytes);
        for (uint32_t u = (uint32_t)tid; u < hu4; u += 256u) {
            dstk[u] = src4[u];
            dstv[u] = src4[hu4 + u];
        }
        if (tid == 0) {
            pslot[pg0] = sh_fetch_slot;
            owner[sh_fetch_slot] = pg0;
            pers[pg0] = 0;  // Partial leading page will be overwritten by k_pfc_kv_append32
            stamp[sh_fetch_slot] = sh_step;
        }
        __threadfence();
        __syncthreads();
    }
}

// Rewind helper: unmaps dead VRAM slots whose owning logical page >= pg_dead so a branch rewind
// immediately reclaims those slots cleanly without touching live prefix pages < pg_dead.
__global__ void k_kv_pager_rewind_unmap(KvPagerDev M, int pg_dead) {
    GX_KACQ();
    const int sl = (int)blockIdx.x;
    if (sl < 0 || sl >= kQsaLayers || !M.page_slot || !M.slot_owner) return;
    int32_t* pslot = M.page_slot + (size_t)sl * M.max_pages;
    int32_t* owner = M.slot_owner + (size_t)sl * M.vram_pages;
    uint32_t* stamp = M.slot_stamp + (size_t)sl * M.vram_pages;
    for (int s = (int)threadIdx.x; s < M.vram_pages; s += (int)blockDim.x) {
        const int32_t pg = owner[s];
        if (pg >= pg_dead && pg < M.max_pages) {
            if (pslot[pg] == s) pslot[pg] = -1;
            owner[s] = -1;
            stamp[s] = 0u;
        }
    }
}


// §52.1 Fix 1: Lightweight 1-warp identity binder for unspilled decode (pos + T <= vram_pages * 8).
// Keeps page_slot[pg] == pg, slot_owner[pg] == pg, page_persisted[pg] == 0, slot_stamp[pg] == step,
// and victim_cur[sl] synchronized across all kQsaLayers in a single ~1 us launch so any subsequent
// unspilled -> spilled transition mid-generation sees a 100% consistent Tier-1 page table.
__global__ void k_kv_pager_bind_identity(KvPagerDev M, const int* __restrict__ pos_ptr, int T) {
    GX_KACQ();
    const int sl = (int)threadIdx.x;
    if (!M.ring || sl >= kQsaLayers || !pos_ptr || T <= 0) return;
    int32_t* pslot = M.page_slot + (size_t)sl * M.max_pages;
    int32_t* owner = M.slot_owner + (size_t)sl * M.vram_pages;
    uint32_t* stamp = M.slot_stamp + (size_t)sl * M.vram_pages;
    uint8_t* pers = M.page_persisted + (size_t)sl * M.max_pages;
    const uint32_t st = M.step_ctr[sl];
    uint32_t vc = M.victim_cur[sl];
    const uint32_t vp = (uint32_t)M.vram_pages;
    for (int t = 0; t < T; ++t) {
        const int pos = pos_ptr[t];
        const int pg = pos >> 3;
        if (pg >= 0 && pg < M.vram_pages) {
            if (pslot[pg] < 0) {
                pslot[pg] = pg;
                owner[pg] = pg;
                pers[pg] = 0;
            }
            stamp[pg] = st;
            const uint32_t nxt = (uint32_t)(pg + 1);
            if (nxt > vc && nxt <= vp) vc = (nxt < vp) ? nxt : 0u;
        }
    }
    M.victim_cur[sl] = vc;
}

// §52.1 Fix 2 (L8) Stage 1: Fully-parallel 256-thread adaptive chunk-batched spilled prefill planner.
// Packs t = 0 .. nb-1 tokens up to full Tier-1 budget and kMaxMissPages (4096) with zero-contention
// read-before-atomic pinning, 256-thread LDS bitonic sort, 256-thread coalesced circular Pass 0..3
// victim harvesting (exact deterministic clock order), and parallel eviction/ring publish.
// Actual VRAM <-> PCIe copies run across 64 CUs in Stages 2 & 4.
__global__ void k_kv_pager_pf_batch_plan(KvPagerDev M, int pos0, int rem, int max_batch,
                                         int cpg0, int cpg1,
                                         const int* __restrict__ isel,
                                         const int* __restrict__ insel, int kIdxW,
                                         int* __restrict__ errflag, int sl,
                                         int* __restrict__ out_nb,
                                         int dc_box_on = 0) {
    GX_KACQ();
    if (!M.ring || rem <= 0 || max_batch <= 0) {
        if (threadIdx.x == 0) {
            if (M.last_miss_cnt) M.last_miss_cnt[sl] = 0;
            if (M.last_evict_cnt) M.last_evict_cnt[sl] = 0;
            if (out_nb) {
                d_sys_rel_fence();
                __hip_atomic_store(out_nb, 0, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
                d_sys_rel_fence();
            }
        }
        return;
    }
    __shared__ uint32_t sh_nmiss;
    __shared__ uint32_t sh_ndirty;
    __shared__ uint32_t sh_step;
    __shared__ uint32_t sh_pinned;
    __shared__ uint32_t sh_got;
    __shared__ uint32_t sh_chunk_tot;
    __shared__ uint32_t sh_last_slot;
    __shared__ int32_t sh_ok;
    __shared__ uint32_t sh_wsum[8];
    __shared__ uint32_t sh_miss_pg[kMaxMissPages];
    __shared__ uint32_t sh_miss_slot[kMaxMissPages];
    const int tid = (int)threadIdx.x;

    int32_t* pslot = M.page_slot + (size_t)sl * M.max_pages;
    int32_t* owner = M.slot_owner + (size_t)sl * M.vram_pages;
    uint32_t* stamp = M.slot_stamp + (size_t)sl * M.vram_pages;
    uint8_t* pers = M.page_persisted + (size_t)sl * M.max_pages;

    const int lim_b = (rem < max_batch) ? rem : max_batch;
    const int chunk_pgs = (cpg1 >= cpg0) ? (cpg1 - cpg0 + 1) : 0;
    const int safety = (M.vram_pages >= 1024) ? 16 : 2;
    const int pin_cap = M.vram_pages - chunk_pgs - safety;

    if (tid == 0) {
        sh_nmiss = 0u;
        sh_ndirty = 0u;
        sh_pinned = 0u;
        sh_got = 0u;
        sh_ok = 1;
        M.last_miss_cnt[sl] = 0;
        M.last_evict_cnt[sl] = 0;
        if (__hip_atomic_load((unsigned*)&M.ring->io_error, __ATOMIC_ACQUIRE,
                              __HIP_MEMORY_SCOPE_SYSTEM) != 0u) {
            if (errflag) *errflag = 1;
            sh_ok = 0;
        } else {
            sh_step = ++M.step_ctr[sl];
            sh_last_slot = M.victim_cur[sl];
        }
    }
    __syncthreads();
    if (!sh_ok) {
        if (tid == 0 && out_nb) {
            d_sys_rel_fence();
            __hip_atomic_store(out_nb, -1, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
            d_sys_rel_fence();
        }
        return;
    }

    const uint32_t cur_st = sh_step;
    const uint32_t prev_st = cur_st - 1u;
    const uint32_t vp = (uint32_t)M.vram_pages;
    const uint32_t vc_start = (sh_last_slot < vp) ? sh_last_slot : 0u;

    int t = 0;
    while (t < lim_b) {
        if (t > 0 && (((int)sh_pinned + 513 > pin_cap) ||
                      ((int)sh_nmiss + 513 > kMaxMissPages))) {
            break;
        }
        const int nsel = (insel != nullptr) ? insel[t] : -1;
        const int sparse = (isel != nullptr && nsel > 0) ? 1 : 0;
        const bool dc_box_supplying = (dc_box_on != 0 && isel != nullptr && insel != nullptr);
        if (!sparse && ((pos0 + t) >> 3) >= M.vram_pages && !dc_box_supplying) {
            if (tid == 0) {
                if (errflag) *errflag = 1;
                sh_ok = 0;
            }
            __syncthreads();
            break;
        }
        const int cnt = sparse ? nsel : (pos0 + t + 1);
        const int* sel_row = sparse ? (isel + (size_t)t * (size_t)kIdxW) : nullptr;
        for (int i = tid; i < cnt; i += 256) {
            const int cell = sparse ? sel_row[i] : i;
            const int pg = cell >> 3;
            if (pg < 0 || pg >= M.max_pages) continue;
            if (i > 0) {
                const int prev_cell = sparse ? sel_row[i - 1] : (i - 1);
                if ((prev_cell >> 3) == pg) continue;
            }
            const int32_t s = pslot[pg];
            if (s >= 0) {
                if (stamp[s] != cur_st) {
                    const uint32_t prev = atomicExch(&stamp[s], cur_st);
                    if (prev != cur_st && (pg < cpg0 || pg > cpg1)) {
                        atomicAdd(&sh_pinned, 1u);
                    }
                }
            } else if (s == -1) {
                if (atomicCAS((int*)&pslot[pg], -1, -2) == -1) {
                    const uint32_t k = atomicAdd(&sh_nmiss, 1u);
                    if (k < (uint32_t)kMaxMissPages) {
                        sh_miss_pg[k] = (uint32_t)pg;
                        if (pg < cpg0 || pg > cpg1) atomicAdd(&sh_pinned, 1u);
                    } else {
                        atomicExch((int*)&pslot[pg], -1);
                        sh_ok = 0;
                    }
                }
            }
        }
        __syncthreads();
        if (!sh_ok) break;
        ++t;
    }

    if (!sh_ok) {
        const uint32_t nclean =
            (sh_nmiss <= (uint32_t)kMaxMissPages) ? sh_nmiss : (uint32_t)kMaxMissPages;
        for (uint32_t k = (uint32_t)tid; k < nclean; k += 256u) {
            if (pslot[sh_miss_pg[k]] == -2) pslot[sh_miss_pg[k]] = -1;
        }
        __syncthreads();
        if (tid == 0) {
            if (errflag) *errflag = 1;
            if (out_nb) {
                d_sys_rel_fence();
                __hip_atomic_store(out_nb, -1, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
                d_sys_rel_fence();
            }
        }
        return;
    }

    const uint32_t nmiss =
        (sh_nmiss <= (uint32_t)kMaxMissPages) ? sh_nmiss : (uint32_t)kMaxMissPages;
    if (nmiss == 0u) {
        if (tid == 0 && out_nb) {
            d_sys_rel_fence();
            __hip_atomic_store(out_nb, t, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
            d_sys_rel_fence();
        }
        return;
    }

    // Step A: 256-thread parallel LDS bitonic sort of sh_miss_pg[0 .. nmiss-1] ascending.
    if (nmiss > 1u) {
        uint32_t n2 = 1u;
        while (n2 < nmiss) n2 <<= 1;
        for (uint32_t idx = nmiss + (uint32_t)tid; idx < n2; idx += 256u) {
            sh_miss_pg[idx] = 0xFFFFFFFFu;
        }
        __syncthreads();
        for (uint32_t k = 2u; k <= n2; k <<= 1) {
            for (uint32_t j = k >> 1; j > 0u; j >>= 1) {
                for (uint32_t i = (uint32_t)tid; i < n2; i += 256u) {
                    const uint32_t ixj = i ^ j;
                    if (ixj > i) {
                        const uint32_t a = sh_miss_pg[i];
                        const uint32_t b = sh_miss_pg[ixj];
                        const bool asc = ((i & k) == 0u);
                        if ((asc && a > b) || (!asc && a < b)) {
                            sh_miss_pg[i] = b;
                            sh_miss_pg[ixj] = a;
                        }
                    }
                }
                __syncthreads();
            }
        }
    }

    // Step B: 256-thread parallel coalesced circular victim harvesting (Pass 0..3 exact priority).
    const int lane = tid & (warpSize - 1);
    const int wid = tid / warpSize;
    const int nw = 256 / warpSize;
    for (int pass = 0; pass < 4 && sh_got < nmiss; ++pass) {
        const bool clean_only = (pass < 2);
        const bool skip_prev = ((pass & 1) == 0);
        for (uint32_t off = 0u; off < vp && sh_got < nmiss; off += 256u) {
            const uint32_t g = off + (uint32_t)tid;
            bool elig = false;
            uint32_t s = 0u;
            if (g < vp) {
                s = vc_start + g;
                if (s >= vp) s -= vp;
                const uint32_t sv = stamp[s];
                if (sv != cur_st && (!skip_prev || sv != prev_st)) {
                    const int32_t old_pg = owner[s];
                    if (old_pg < 0) {
                        elig = true;
                    } else if (old_pg < cpg0 || old_pg > cpg1) {
                        const bool is_stale = (old_pg > cpg1);
                        const bool is_comm = (old_pg < cpg0);
                        const uint8_t ps = pers[old_pg];
                        if (clean_only) elig = is_stale || (is_comm && ps == 1);
                        else elig = is_stale || (is_comm && ps != 2);
                    }
                }
            }
            const uint64_t mask = __ballot(elig);
            const uint64_t low_mask = (1ULL << lane) - 1ULL;
            const uint32_t w_rank = (uint32_t)__popcll(mask & low_mask);
            const uint32_t w_cnt = (uint32_t)__popcll(mask);
            if (lane == 0) sh_wsum[wid] = w_cnt;
            __syncthreads();
            if (tid == 0) {
                uint32_t acc = 0u;
                for (int w = 0; w < nw; ++w) {
                    const uint32_t c = sh_wsum[w];
                    sh_wsum[w] = acc;
                    acc += c;
                }
                sh_chunk_tot = acc;
            }
            __syncthreads();
            const uint32_t base_got = sh_got;
            if (elig) {
                const uint32_t out_idx = base_got + sh_wsum[wid] + w_rank;
                if (out_idx < nmiss) {
                    sh_miss_slot[out_idx] = s;
                    stamp[s] = cur_st;
                    if (out_idx + 1u == nmiss) sh_last_slot = s;
                }
            }
            __syncthreads();
            if (tid == 0) {
                const uint32_t nxt = base_got + sh_chunk_tot;
                sh_got = (nxt < nmiss) ? nxt : nmiss;
            }
            __syncthreads();
        }
    }

    if (sh_got < nmiss) {
        for (uint32_t k = (uint32_t)tid; k < nmiss; k += 256u) {
            if (pslot[sh_miss_pg[k]] == -2) pslot[sh_miss_pg[k]] = -1;
        }
        __syncthreads();
        if (tid == 0) {
            if (errflag) *errflag = 1;
            if (out_nb) {
                d_sys_rel_fence();
                __hip_atomic_store(out_nb, -1, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
                d_sys_rel_fence();
            }
        }
        return;
    }

    // Step C: 256-thread parallel eviction commit & coherent ring metadata publish.
    for (uint32_t k = (uint32_t)tid; k < nmiss; k += 256u) {
        const uint32_t pg = sh_miss_pg[k];
        const uint32_t slot = sh_miss_slot[k];
        M.ring->miss_page_ids[k] = pg;
        M.ring->target_slots[k] = slot;
        const int32_t old_pg = owner[slot];
        if (old_pg < 0) continue;
        const bool is_stale = (old_pg > cpg1);
        const bool is_clean = (!is_stale && old_pg < cpg0 && pers[old_pg] == 1);
        if (is_stale || is_clean) {
            if (is_stale) {
                __hip_atomic_fetch_add((unsigned*)&M.ring->spec_dropped_pages, 1u,
                                       __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
            }
            pslot[old_pg] = -1;
            owner[slot] = -1;
        } else {
            pers[old_pg] = 2;
            const uint32_t e = atomicAdd(&sh_ndirty, 1u);
            if (e < (uint32_t)kMaxMissPages) {
                M.ring->evict_page_ids[e] = (uint32_t)old_pg;
                M.ring->evict_slots[e] = slot;
                M.ring->evict_drop[e] = 1;
            }
        }
    }
    d_sys_rel_fence();
    __syncthreads();
    if (tid == 0) {
        uint32_t ndirty =
            (sh_ndirty <= (uint32_t)kMaxMissPages) ? sh_ndirty : (uint32_t)kMaxMissPages;
        if (ndirty > 0u && ndirty < (uint32_t)kFlushBatchMin) {
            d_sys_acq_fence();
            // Keep base_pg deterministic before contiguous dirty-batch padding.
            uint32_t min_i = 0u;
            uint32_t min_pg = M.ring->evict_page_ids[0];
            for (uint32_t e = 1u; e < ndirty; ++e) {
                const uint32_t ep = M.ring->evict_page_ids[e];
                if (ep < min_pg) { min_pg = ep; min_i = e; }
            }
            if (min_i != 0u) {
                const uint32_t tp = M.ring->evict_page_ids[0];
                const uint32_t ts = M.ring->evict_slots[0];
                const uint8_t td = M.ring->evict_drop[0];
                M.ring->evict_page_ids[0] = min_pg;
                M.ring->evict_slots[0] = M.ring->evict_slots[min_i];
                M.ring->evict_drop[0] = M.ring->evict_drop[min_i];
                M.ring->evict_page_ids[min_i] = tp;
                M.ring->evict_slots[min_i] = ts;
                M.ring->evict_drop[min_i] = td;
            }
            d_pad_dirty_batch(ndirty, M.ring->evict_page_ids, M.ring->evict_slots,
                              M.ring->evict_drop, pslot, pers, cpg0, cpg0, cpg1);
        }
        const uint32_t nv = sh_last_slot + 1u;
        M.victim_cur[sl] = (nv < vp) ? nv : 0u;
        M.last_miss_cnt[sl] = (int32_t)nmiss;
        M.last_evict_cnt[sl] = (int32_t)ndirty;
        M.ring->req_op = (ndirty > 0u) ? kOpKvEvictAndFetch : kOpKvFetch;
        M.ring->req_layer = (uint32_t)sl;
        M.ring->req_count = nmiss;
        M.ring->evict_count = ndirty;
        d_sys_rel_fence();
        if (out_nb) {
            __hip_atomic_store(out_nb, t, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
            d_sys_rel_fence();
        }
    }
}

// §52.1 Fix 2 (L8) Stage 2: 64-CU parallel VRAM -> evict_kv PCIe writeback copy.
__global__ void k_kv_pager_pf_evict_copy(KvPagerDev M, const int8_t* __restrict__ k8_layer,
                                         const int8_t* __restrict__ v8_layer, int sl) {
    if (!M.ring) return;
    const uint32_t ndirty = (uint32_t)M.last_evict_cnt[sl];
    if (ndirty == 0u) return;
    d_sys_acq_fence();
    const uint32_t hu4 = M.half_page_bytes >> 4;
    const uint32_t hshift = (hu4 == 64u) ? 6u : ((hu4 == 128u) ? 7u : 8u);
    const uint32_t hmask = hu4 - 1u;
    const uint32_t total = ndirty * hu4;
    const uint32_t stride = (uint32_t)gridDim.x * 256u;
    for (uint32_t idx = (uint32_t)blockIdx.x * 256u + (uint32_t)threadIdx.x;
         idx < total; idx += stride) {
        const uint32_t e = idx >> hshift;
        const uint32_t u = idx & hmask;
        const uint32_t slot = M.ring->evict_slots[e];
        uint4* dst4 = (uint4*)M.ring->evict_kv[e];
        const uint4* srck = (const uint4*)(k8_layer + (size_t)slot * (size_t)M.half_page_bytes);
        const uint4* srcv = (const uint4*)(v8_layer + (size_t)slot * (size_t)M.half_page_bytes);
        dst4[u] = srck[u];
        dst4[hu4 + u] = srcv[u];
    }
    d_sys_rel_fence();
}

// §52.1 Fix 2 (L8) Stage 3: Ring doorbell, wait for verified ack_epoch, commit victim drops.
__global__ void k_kv_pager_pf_ring_wait(KvPagerDev M, int* __restrict__ errflag, int sl,
                                        int* __restrict__ out_nb) {
    if (!M.ring) return;
    const int nmiss = M.last_miss_cnt[sl];
    const int ndirty = M.last_evict_cnt[sl];
    if (nmiss <= 0 && ndirty <= 0) return;
    __shared__ int sh_ok;
    const int tid = (int)threadIdx.x;
    if (tid == 0) {
        const uint32_t ep = ++(*M.epoch_ctr);
        d_sys_rel_fence();
        __hip_atomic_store((unsigned*)&M.ring->req_epoch, ep, __ATOMIC_RELEASE,
                           __HIP_MEMORY_SCOPE_SYSTEM);
        d_sys_rel_fence();
        const long long t0 = wall_clock64();
        const long long lim = (long long)M.timeout_us * 100ll;
        int ok = 1;
        int iter = 0;
        while (__hip_atomic_load((unsigned*)&M.ring->ack_epoch, __ATOMIC_RELAXED,
                                 __HIP_MEMORY_SCOPE_SYSTEM) < ep) {
            __builtin_amdgcn_s_sleep(1);
            if ((++iter & 63) == 0 && ((long long)(wall_clock64() - t0) > lim)) {
                unsigned exp_io = 0u;
                __hip_atomic_compare_exchange_strong((unsigned*)&M.ring->io_error, &exp_io,
                                                     110u, __ATOMIC_ACQ_REL, __ATOMIC_RELAXED,
                                                     __HIP_MEMORY_SCOPE_SYSTEM);
                if (errflag) *errflag = 1;
                ok = 0;
                break;
            }
        }
        if (ok && __hip_atomic_load((unsigned*)&M.ring->io_error, __ATOMIC_ACQUIRE,
                                    __HIP_MEMORY_SCOPE_SYSTEM) != 0u) {
            if (errflag) *errflag = 1;
            ok = 0;
        }
        sh_ok = ok;
    }
    __syncthreads();

    int32_t* pslot = M.page_slot + (size_t)sl * M.max_pages;
    int32_t* owner = M.slot_owner + (size_t)sl * M.vram_pages;
    uint8_t* pers = M.page_persisted + (size_t)sl * M.max_pages;
    d_sys_acq_fence();

    if (!sh_ok) {
        for (int k = tid; k < nmiss; k += 256) {
            const uint32_t pg = M.ring->miss_page_ids[k];
            if ((int32_t)pg < M.max_pages && pslot[pg] == -2) pslot[pg] = -1;
        }
        for (int e = tid; e < ndirty; e += 256) {
            const uint32_t pg = M.ring->evict_page_ids[e];
            if ((int32_t)pg < M.max_pages && pers[pg] == 2) pers[pg] = 0;
        }
        __syncthreads();
        if (tid == 0) {
            M.last_miss_cnt[sl] = 0;
            M.last_evict_cnt[sl] = 0;
            if (out_nb) {
                *out_nb = -1;
                d_sys_rel_fence();
            }
        }
        return;
    }
    __threadfence_system();
    for (int e = tid; e < ndirty; e += 256) {
        const uint32_t pg = M.ring->evict_page_ids[e];
        const uint32_t slot = M.ring->evict_slots[e];
        if ((int32_t)pg < M.max_pages) pers[pg] = 1;
        if (M.ring->evict_drop[e] != 0) {
            if ((int32_t)pg < M.max_pages && pslot[pg] == (int32_t)slot) pslot[pg] = -1;
            if ((int32_t)slot < M.vram_pages && owner[slot] == (int32_t)pg) owner[slot] = -1;
        }
    }
    __threadfence();
}

// §52.1 Fix 2 (L8) Stage 4: 64-CU parallel stage_kv -> VRAM PCIe install + page-table bind.
__global__ void k_kv_pager_pf_install_vram(KvPagerDev M, int8_t* __restrict__ k8_layer,
                                           int8_t* __restrict__ v8_layer, int sl) {
    if (!M.ring) return;
    const uint32_t nmiss = (uint32_t)M.last_miss_cnt[sl];
    if (nmiss == 0u) return;
    d_sys_acq_fence();
    int32_t* pslot = M.page_slot + (size_t)sl * M.max_pages;
    int32_t* owner = M.slot_owner + (size_t)sl * M.vram_pages;
    uint8_t* pers = M.page_persisted + (size_t)sl * M.max_pages;
    const uint32_t vp = (uint32_t)M.vram_pages;
    const uint32_t hu4 = M.half_page_bytes >> 4;
    const uint32_t hshift = (hu4 == 64u) ? 6u : ((hu4 == 128u) ? 7u : 8u);
    const uint32_t hmask = hu4 - 1u;
    const uint32_t total = nmiss * hu4;
    const uint32_t stride = (uint32_t)gridDim.x * 256u;
    for (uint32_t idx = (uint32_t)blockIdx.x * 256u + (uint32_t)threadIdx.x;
         idx < total; idx += stride) {
        const uint32_t k = idx >> hshift;
        const uint32_t u = idx & hmask;
        const uint32_t pg = M.ring->miss_page_ids[k];
        const uint32_t slot = M.ring->target_slots[k];
        if (slot >= vp || pg >= (uint32_t)M.max_pages) continue;
        const int32_t vidx = M.ring->stage_vram_idx[k];
        const uint4* src4 = (vidx >= 0 && M.ring->gather_vram != nullptr)
                                ? (const uint4*)(M.ring->gather_vram + (size_t)vidx * (size_t)M.page_bytes)
                                : (const uint4*)M.ring->stage_kv[k];
        uint4* dstk = (uint4*)(k8_layer + (size_t)slot * (size_t)M.half_page_bytes);
        uint4* dstv = (uint4*)(v8_layer + (size_t)slot * (size_t)M.half_page_bytes);
        dstk[u] = src4[u];
        dstv[u] = src4[hu4 + u];
        if (u == 0u) {
            pslot[pg] = (int32_t)slot;
            owner[slot] = (int32_t)pg;
            pers[pg] = 1;
        }
    }
}

}  // namespace gxt3

#define GXT3_PAGER_DEV_DEFINED 1
#include "serve/kv_tier3_v03_batch.hpp"
