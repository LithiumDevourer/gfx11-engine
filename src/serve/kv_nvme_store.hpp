// kv_nvme_store.hpp - Phase 4A NVMe Multi-Session Checkpoint Store (§44.56, §48.4f, §49.4)
//
// Append-only, branch-safe, 4 KiB-aligned O_DIRECT checkpoint format (.gxkv v3 + .kvdat) for --kv int8|nvfp4:
//   - Per-lineage append-only `kvdat_<lineage_id>.kvdat` (NEVER O_TRUNC'd, NEVER rewrites prefix):
//       Stores immutable 8-token logical frames sized dynamically by `FrameLayout::make(kv_mode)`
//       for the active model spec, TP rank count, and KV quant mode (4 KiB-aligned):
//         * QFN TP=2 int8:  112 KiB/frame (24 slots x [4096 B KV + 128 B scales + 512 B idx_pool] + pad)
//         * 35B TP=2 int8:   96 KiB/frame | 35B TP=2 nvfp4: 56 KiB/frame (20 slots)
//         * 35B TP=1 int8:   92 KiB/frame | 35B TP=1 nvfp4: 52 KiB/frame (10 slots x 2 local KV heads)
//   - Atomic per-checkpoint `sess_<hash>_<ntok>_<seq>.gxkv` (written via .tmp -> fsync -> rename):
//       Page 0: KvHeader v3 ("GXKV0003", lineage_id, kv_mode, FrameLayout dims, section offsets, FNV-1a hashes)
//       tokens_off:  int64_t[ntokens] (4 KiB-padded)
//       pagemap_off: uint32_t[npages] frame map into kvdat_<lineage_id>.kvdat (4 KiB-padded)
//       state_off:   all TP cards' recurrent tip state (dynamic kGdnLayers ssm_base + conv_base,
//                    ple_hist, P.R, idx_tail, idx_dead, plus optional 1 tail idx_pool block if idx_nb > 2*npages)
//
// Write-safety invariants (§48.4f):
//   - NV-1 / NV-2 / NV-6: Extending or branching an existing session appends ONLY new delta frames
//     to kvdat_<lineage_id>.kvdat (zero O_TRUNC, zero prefix rewrites); older .gxkv headers remain
//     100% uncorrupted and independently restorable.
//   - GUARDRAILS §1.9: All GPU <-> Host transfers stage through a reusable 16 MiB hipHostMallocPortable
//     pinned bounce buffer (zero pageable D2H/H2D hipMemcpy). All O_DIRECT disk I/O uses plain anon-RAM
//     posix_memalign io_buf (never hipHostMalloc, avoiding KFD MMU-notifier GCVM invalidation).
//   - NV-7: Dynamic OS-drive guard via stat(existing_ancestor).st_dev -> /sys/dev/block/<maj>:<min>
//     rejecting '/' and any partition of the physical OS root disk BEFORE mkdir_p, plus max_bytes cap.
//   - NV-8: scan_existing() unlinks orphaned *.tmp and unreferenced *.kvdat files after SIGKILL.
//
// Included by src/serve/http_server.hpp inside the tests/test_tp2_fast.hip TU.
#pragma once

#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <sys/stat.h>
#include <sys/statfs.h>
#include <sys/statvfs.h>
#include <sys/sysmacros.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "nvme_transport.hpp"

namespace gxnvme {

static constexpr uint32_t kFormatVersion =
    (gx::ActiveSpec::kFamily == gx::ModelFamily::kNemoChonk95B ||
     gx::ActiveSpec::kFamily == gx::ModelFamily::kDeepSeekV41Flash) ? 4u : 3u;
static constexpr const char* kKvMagic =
    (gx::ActiveSpec::kFamily == gx::ModelFamily::kNemoChonk95B ||
     gx::ActiveSpec::kFamily == gx::ModelFamily::kDeepSeekV41Flash) ? "GXKV0004" : "GXKV0003";
static constexpr size_t kPageBytes = 4096;
static constexpr int kToksPerPage = 8;
static constexpr size_t kChunkBytes = 16u * 1024u * 1024u;  // 16 MiB bounded host staging
static constexpr uint64_t kDefaultDiskBudgetBytes = 128ULL << 30;  // 128 GiB default cap (0 = disabled)
static constexpr int kDefaultTtlDays = 30;                         // 30-day default TTL (0 = disabled)

static inline uint64_t round_up_4k(uint64_t n) {
    return (n + kPageBytes - 1ULL) & ~(uint64_t)(kPageBytes - 1ULL);
}

// Runtime per-frame layout in append-only kvdat_<lineage_id>.kvdat (exact multiple of 4 KiB),
// parameterized by ActiveSpec::{kTP, kQsaLayers, kLocKvHeads, kIdxDim} and kv_mode (1=int8, 2=nvfp4).
struct FrameLayout {
    int kv_mode = 1;
    size_t code_stride = 256;    // bytes per (tok, kvh): 256 (int8) or 128 (nvfp4)
    size_t sc_halves = 4;        // __half count per (tok, kvh): 4 (8 B int8) or 10 (20 B nvfp4)
    size_t row_kv = 256;         // kLocKvHeads * code_stride
    size_t row_sc = 4;           // kLocKvHeads * sc_halves (__half units)
    size_t kv_half_bytes = 2048; // 8 * row_kv (K only; V is same)
    size_t kv_slot_bytes = 4096; // 2 * kv_half_bytes
    size_t sc_half_bytes = 64;   // 8 * row_sc * sizeof(__half) (KS only; VS is same)
    size_t sc_slot_bytes = 128;  // 2 * sc_half_bytes
    size_t idx_slot_bytes = 512; // 2 * kIdxDim * sizeof(__half)
    size_t kv_off = 0;
    size_t kv_bytes = 0;
    size_t sc_off = 0;
    size_t sc_bytes = 0;
    size_t idx_off = 0;
    size_t idx_bytes = 0;
    size_t frame_bytes = 0;      // rounded up to 4 KiB
    int frames_per_chunk = 0;

    static FrameLayout make(int mode) {
        FrameLayout L{};
        L.kv_mode = (gx::tp2::kAllowNvfp4Kv && mode == 2) ? 2 : 1;
        L.code_stride = gx::tp2::kv_code_stride(L.kv_mode);
        L.sc_halves = gx::tp2::kv_sc_halves(L.kv_mode);
        L.row_kv = (size_t)gx::tp2::kLocKvHeads * L.code_stride;
        L.row_sc = (size_t)gx::tp2::kLocKvHeads * L.sc_halves;
        L.kv_half_bytes = (size_t)kToksPerPage * L.row_kv;
        L.kv_slot_bytes = 2u * L.kv_half_bytes;
        L.sc_half_bytes = (size_t)kToksPerPage * L.row_sc * sizeof(__half);
        L.sc_slot_bytes = 2u * L.sc_half_bytes;
        L.idx_slot_bytes = 2u * (size_t)gx::ActiveSpec::kIdxDim * sizeof(__half);
        const size_t ncs = (size_t)gx::ActiveSpec::kTP * (size_t)gx::tp2::kQsaSlots;
        L.kv_off = 0;
        L.kv_bytes = ncs * L.kv_slot_bytes;
        L.sc_off = L.kv_off + L.kv_bytes;
        L.sc_bytes = ncs * L.sc_slot_bytes;
        L.idx_off = L.sc_off + L.sc_bytes;
        L.idx_bytes = ncs * L.idx_slot_bytes;
        L.frame_bytes = (size_t)round_up_4k(L.idx_off + L.idx_bytes);
        L.frames_per_chunk = (int)(kChunkBytes / L.frame_bytes);
        return L;
    }
};

static inline uint64_t fnv1a_64(const void* data, size_t n, uint64_t h = 14695981039346656037ULL) {
    const uint8_t* p = (const uint8_t*)data;
    for (size_t i = 0; i < n; ++i) {
        h ^= (uint64_t)p[i];
        h *= 1099511628211ULL;
    }
    return h;
}

static inline uint64_t now_ns() {
    return (uint64_t)std::chrono::duration_cast<std::chrono::nanoseconds>(
               std::chrono::steady_clock::now().time_since_epoch())
        .count();
}

static inline int64_t now_epoch_sec() {
    return (int64_t)std::chrono::duration_cast<std::chrono::seconds>(
               std::chrono::system_clock::now().time_since_epoch())
        .count();
}

struct AlignedBuf {
    uint8_t* ptr = nullptr;
    size_t cap = 0;

    AlignedBuf() = default;
    ~AlignedBuf() { reset(); }
    AlignedBuf(const AlignedBuf&) = delete;
    AlignedBuf& operator=(const AlignedBuf&) = delete;

    void reset() {
        if (ptr) {
            std::free(ptr);
            ptr = nullptr;
            cap = 0;
        }
    }

    bool ensure(size_t need) {
        const size_t want = (size_t)round_up_4k(need > 0 ? need : kPageBytes);
        if (ptr && cap >= want) return true;
        reset();
        void* p = nullptr;
        if (::posix_memalign(&p, kPageBytes, want) != 0 || !p) return false;
        ptr = (uint8_t*)p;
        cap = want;
        return true;
    }
};

struct PinnedBuf {
    uint8_t* ptr = nullptr;
    size_t cap = 0;

    PinnedBuf() = default;
    ~PinnedBuf() { reset(); }
    PinnedBuf(const PinnedBuf&) = delete;
    PinnedBuf& operator=(const PinnedBuf&) = delete;

    void reset() {
        if (ptr) {
            (void)hipHostFree(ptr);
            ptr = nullptr;
            cap = 0;
        }
    }

    bool ensure(size_t need) {
        const size_t want = (size_t)round_up_4k(need > 0 ? need : kPageBytes);
        if (ptr && cap >= want) return true;
        reset();
        void* p = nullptr;
        if (hipHostMalloc(&p, want, hipHostMallocPortable) != hipSuccess || !p) return false;
        ptr = (uint8_t*)p;
        cap = want;
        return true;
    }
};

struct KvHeader {
    char magic[8];           // "GXKV0003"
    uint32_t version;        // kFormatVersion (3)
    uint32_t flags;          // bit 0 = quant KV, bit 1 = idx_on, bits 2..3 = kv_mode (1=int8, 2=nvfp4)
    char pack[32];           // model pack tag (must match current server)
    int32_t ntokens;         // exact tokens covered (positions 0 .. ntokens-1)
    int32_t npages;          // (ntokens + 7) / 8
    int32_t idx_nb;          // idx_on ? (ntokens / 4 + 1) : 0
    int32_t qsa_slots;       // 12 (QFN) / 10 (35B)
    uint16_t kv_mode;        // 1=int8, 2=nvfp4
    uint16_t tp;             // ActiveSpec::kTP (1 or 2)
    uint16_t loc_kv_heads;   // ActiveSpec::kLocKvHeads (1 or 2)
    uint16_t embd;           // ActiveSpec::kEmbd (2560 or 2048)
    uint32_t frame_bytes;    // FrameLayout::frame_bytes (4 KiB multiple)
    uint32_t gdn_layers;     // number of GDN layers packed in state (36 QFN / 30 35B)
    uint64_t lineage_id;     // references kvdat_<lineage_id>.kvdat
    uint32_t max_frame_used; // highest frame index referenced in pagemap
    uint32_t reserved0;
    uint64_t tokens_off;
    uint64_t tokens_bytes;
    uint64_t pagemap_off;
    uint64_t pagemap_bytes;
    uint64_t state_off;
    uint64_t state_bytes;
    uint64_t token_hash;
    uint64_t last_used_ns;
    uint64_t header_hash;    // FNV-1a over bytes [0, offsetof(KvHeader, header_hash))
};

static_assert(sizeof(KvHeader) <= kPageBytes, "KvHeader must fit in one 4 KiB page");

static inline uint64_t compute_header_hash(const KvHeader& h) {
    return fnv1a_64(&h, offsetof(KvHeader, header_hash));
}

static inline bool open_file_direct(const std::string& path, int flags, mode_t mode, int& fd_out,
                                    bool& direct_out) {
    direct_out = false;
    fd_out = ::open(path.c_str(), flags | O_DIRECT, mode);
    if (fd_out >= 0) {
        direct_out = true;
        return true;
    }
    if (errno == EINVAL || errno == EOPNOTSUPP) {
        fd_out = ::open(path.c_str(), flags, mode);
        if (fd_out >= 0) return true;
    }
    return false;
}

static inline bool pwrite_all(int fd, const void* buf, size_t n, uint64_t off) {
    const uint8_t* p = (const uint8_t*)buf;
    size_t done = 0;
    while (done < n) {
        const ssize_t w = ::pwrite(fd, p + done, n - done, (off_t)(off + done));
        if (w < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (w == 0) return false;
        done += (size_t)w;
    }
    return true;
}

static inline bool pread_all(int fd, void* buf, size_t n, uint64_t off) {
    uint8_t* p = (uint8_t*)buf;
    size_t done = 0;
    while (done < n) {
        const ssize_t r = ::pread(fd, p + done, n - done, (off_t)(off + done));
        if (r < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (r == 0) return false;
        done += (size_t)r;
    }
    return true;
}

static inline std::string resolve_block_node(dev_t dev) {
    const unsigned maj = major(dev);
    const unsigned min = minor(dev);
    if (maj == 0) return "";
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
    if (maj == 0) return "";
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

static inline bool kv_dev_policy_check(
    dev_t cur_dev, const std::string& cur_node, const std::string& cur_disk,
    dev_t root_dev, const std::string& root_node, const std::string& root_disk,
    bool has_boot, dev_t boot_dev, const std::string& boot_node, const std::string& boot_disk,
    bool has_efi, dev_t efi_dev, const std::string& efi_node, const std::string& efi_disk,
    bool is_tmp_test, const std::string& label, std::string& err) {
    if (has_efi && (cur_dev == efi_dev ||
                    (!efi_node.empty() && !cur_node.empty() && cur_node == efi_node) ||
                    (!efi_disk.empty() && !cur_disk.empty() && cur_disk == efi_disk))) {
        err = "refusing to store NVMe KV cache on /boot/efi OS drive (" +
              (!cur_disk.empty() ? cur_disk : label) + ")";
        return false;
    }
    if (!is_tmp_test) {
        if (cur_dev == root_dev ||
            (!root_node.empty() && !cur_node.empty() && cur_node == root_node) ||
            (!root_disk.empty() && !cur_disk.empty() && cur_disk == root_disk)) {
            err = "refusing to store NVMe KV cache on OS root whole-disk (" +
                  (!cur_disk.empty() ? cur_disk : label) + ")";
            return false;
        }
        if (has_boot && (cur_dev == boot_dev ||
                         (!boot_node.empty() && !cur_node.empty() && cur_node == boot_node) ||
                         (!boot_disk.empty() && !cur_disk.empty() && cur_disk == boot_disk))) {
            err = "refusing to store NVMe KV cache on /boot whole-disk (" +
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

// Dynamic OS-drive guard: checks existing ancestor BEFORE mkdir_p so an unsafe path
// can never touch the root filesystem or any partition of the physical OS root drive.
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
        err = "refusing to store NVMe KV cache on path containing '..' (" + dir + ")";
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
            err = "refusing to store NVMe KV cache on " + bad_fs + " filesystem (" + label + ")";
            return false;
        }
        return kv_dev_policy_check(st_cur.st_dev, cur_node, cur_disk,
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
            err = "mkdir failed: " + std::string(std::strerror(errno));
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
        err = "insufficient free space on " + dir;
        return false;
    }
    return true;
}

static inline size_t lcp_ids(const std::vector<int64_t>& a, const std::vector<int64_t>& b) {
    const size_t n = std::min(a.size(), b.size());
    size_t i = 0;
    while (i < n && a[i] == b[i]) ++i;
    return i;
}

struct AlignedBlock {
    uint8_t* ptr = nullptr;
    size_t bytes = 0;        // 4 KiB-aligned backing size (also valid O_DIRECT length)
    size_t valid_bytes = 0;  // logical payload bytes (<= bytes)

    AlignedBlock() = default;
    ~AlignedBlock() {
        if (ptr) {
            std::free(ptr);
            ptr = nullptr;
        }
    }
    AlignedBlock(const AlignedBlock&) = delete;
    AlignedBlock& operator=(const AlignedBlock&) = delete;

    static std::shared_ptr<AlignedBlock> alloc(size_t logical_bytes) {
        const size_t aligned = (size_t)round_up_4k(logical_bytes > 0 ? logical_bytes : kPageBytes);
        void* p = nullptr;
        if (::posix_memalign(&p, kPageBytes, aligned) != 0 || !p) return nullptr;
        std::memset(p, 0, aligned);
        auto b = std::make_shared<AlignedBlock>();
        b->ptr = (uint8_t*)p;
        b->bytes = aligned;
        b->valid_bytes = logical_bytes;
        return b;
    }
};

struct RamFrameRef {
    std::shared_ptr<AlignedBlock> blk;
    size_t off = 0;
};

struct RamLineage {
    std::vector<RamFrameRef> frames;
    std::vector<std::shared_ptr<AlignedBlock>> owned_blocks;
    uint64_t bytes = 0;
};

struct DiskWriteJob {
    uint64_t seq_id = 0;
    KvHeader hdr{};
    std::string final_path;
    std::string kpath;
    uint64_t lineage_id = 0;
    bool is_new_lineage = false;
    uint32_t start_frame = 0;
    uint64_t meta_bytes = 0;
    std::vector<int64_t> ids;
    std::vector<uint32_t> page_map;
    std::vector<std::shared_ptr<AlignedBlock>> new_frame_blocks;
    std::vector<uint32_t> new_frame_counts;
    std::shared_ptr<AlignedBlock> state_block;
};

struct SessionSlot {
    std::string path;
    int32_t ntokens = 0;
    int32_t npages = 0;
    int32_t idx_nb = 0;
    uint32_t flags = 0;
    uint64_t lineage_id = 0;
    uint64_t token_hash = 0;
    uint64_t last_used_ns = 0;
    int64_t last_access_sec = 0;  // wall-clock epoch sec (persisted via file mtime)
    uint32_t in_use = 0;          // in-memory active refcount (never pruned while > 0)
    uint64_t meta_bytes = 0;
    uint64_t seq_id = 0;
    bool has_disk_file = false;
    bool disk_queued = false;
    std::vector<int64_t> ids;
    std::vector<uint32_t> page_map;
    std::shared_ptr<AlignedBlock> ram_state;
};

struct StoreStats {
    uint64_t saves = 0;
    uint64_t loads = 0;
    uint64_t hits = 0;
    uint64_t switches = 0;
    uint64_t ram_hits = 0;
    uint64_t disk_hits = 0;
    uint64_t disk_reads = 0;
    uint64_t ram_evictions = 0;
    uint64_t kvdat_bytes_written = 0;
    uint64_t meta_bytes_written = 0;
    uint64_t pages_written = 0;
    uint64_t pages_reused = 0;
    uint64_t last_kvdat_bytes = 0;
    double last_save_ms = 0.0;
    double last_load_ms = 0.0;
    bool last_load_from_ram = false;
    bool direct_io = false;
    uint64_t uring_bulk_reads = 0;
    uint64_t uring_bulk_writes = 0;
    bool uring_sqpoll = false;
    uint64_t lazy_cold_opens = 0;
    uint64_t pruned_sessions = 0;
    uint64_t pruned_bytes = 0;
};

struct SessionStore {
    std::string dir;
    std::string pack;
    int max_slots = 8;
    uint64_t disk_budget_bytes = kDefaultDiskBudgetBytes;  // 128 GiB default cap (0 = disabled)
    int ttl_days = kDefaultTtlDays;                        // 30-day default TTL (0 = disabled)
    uint64_t ram_budget_bytes = 0;     // §52.2: 0 = disk-only; >0 = in-RAM hot LRU budget
    uint64_t ram_used_bytes = 0;
    bool has_disk = false;
    int kv_mode = 1;                   // 1=int8, 2=nvfp4
    FrameLayout fl = FrameLayout::make(1);
    bool ready = false;
    uint64_t next_seq = 1;
    uint64_t next_lineage_id = 1;
    std::vector<SessionSlot> slots;
    std::unordered_map<uint64_t, uint32_t> lineage_next_frame;
    std::unordered_map<uint64_t, RamLineage> ram_lineages;
    // Active live-engine lineage tracking: guarantees prefix frame reuse is 100% 0-ULP exact
    // (only reuses frames when live engine KV genuinely originated from this lineage, never
    // splicing mismatched WMMA chunk-size KV from an unrelated cold prefill).
    uint64_t active_lineage_id = 0;
    uint64_t lazy_mounted_lineage_id = 0;  // Stage 6 Wave 6.3/6.5: lineage mounted on CardPager lazy_kvdat_fd
    uint32_t active_flags = 0;
    int active_valid_pages = 0;
    std::vector<int64_t> active_ids;
    std::vector<uint32_t> active_page_map;
    StoreStats stats;
    AlignedBuf io_buf;    // Plain anon-RAM 4 KiB-aligned O_DIRECT staging (never hipHostMalloc!)
    PinnedBuf pin_buf;    // Reusable 16 MiB hipHostMallocPortable bounce buffer (GUARDRAILS §1.9)
#if !defined(__HIP_DEVICE_COMPILE__) && defined(__linux__)
    gx::nvme::IoUringBulkDirect main_uring;  // Stage 6 Wave 6.2: 512 KiB x QD=16 O_DIRECT .kvdat I/O
#endif
    static inline bool kvdat_uring_enabled() {
        const char* e = std::getenv("GX_KVDAT_IOURING");
        return !(e && e[0] == '0');
    }
    static inline bool lazy_open_enabled() {
        const char* e = std::getenv("GX_KV_LAZY_OPEN");
        return !(e && e[0] == '0');
    }

    // §52.2: Single dedicated background disk persistence thread (when has_disk && ram_budget_bytes > 0).
    mutable std::mutex writer_mu;
    std::condition_variable writer_cv;
    std::condition_variable flush_cv;
    std::deque<DiskWriteJob> write_q;
    bool writer_busy = false;
    bool writer_stop = false;
    std::unordered_set<uint64_t> persisted_seqs;
    std::atomic<uint32_t> disk_io_err{0};
    std::atomic<uint64_t> async_jobs_done{0};
    std::atomic<uint64_t> async_kvdat_bytes{0};
    std::atomic<uint64_t> async_meta_bytes{0};
    std::atomic<bool> async_direct_io{false};
    std::thread writer_thread;

    SessionStore() = default;
    ~SessionStore() { shutdown(); }
    SessionStore(const SessionStore&) = delete;
    SessionStore& operator=(const SessionStore&) = delete;

    void on_reset() {
        active_lineage_id = 0;
        lazy_mounted_lineage_id = 0;
        active_flags = 0;
        active_valid_pages = 0;
        active_ids.clear();
        active_page_map.clear();
    }

    uint64_t acquire_slot(int idx) {
        if (idx < 0 || idx >= (int)slots.size()) return 0;
        auto& sl = slots[(size_t)idx];
        ++sl.in_use;
        return sl.seq_id;
    }

    void release_slot(int idx) {
        if (idx < 0 || idx >= (int)slots.size()) return;
        auto& sl = slots[(size_t)idx];
        if (sl.in_use > 0) --sl.in_use;
    }

    void release_slot_by_seq(uint64_t seq_id) {
        if (seq_id == 0) return;
        for (auto& sl : slots) {
            if (sl.seq_id == seq_id) {
                if (sl.in_use > 0) --sl.in_use;
                return;
            }
        }
    }

    bool is_slot_in_use(size_t idx) const {
        if (idx >= slots.size()) return false;
        const auto& s = slots[idx];
        if (s.in_use > 0) return true;
        if (active_lineage_id != 0 && s.lineage_id == active_lineage_id) return true;
        if (lazy_mounted_lineage_id != 0 && s.lineage_id == lazy_mounted_lineage_id) return true;
        return false;
    }

    bool is_lineage_in_use(uint64_t lid) const {
        if (lid == 0) return false;
        if (active_lineage_id == lid || lazy_mounted_lineage_id == lid) return true;
        for (const auto& s : slots) {
            if (s.lineage_id == lid && s.in_use > 0) return true;
        }
        return false;
    }

    static inline bool is_hex16_lower(const std::string& s, size_t pos) {
        if (pos + 16 > s.size()) return false;
        for (size_t i = 0; i < 16; ++i) {
            const char c = s[pos + i];
            if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'))) return false;
        }
        return true;
    }

    static inline bool is_canonical_gxkv_name(const std::string& name) {
        return name.size() > 10 && name.rfind("sess_", 0) == 0 &&
               name.rfind(".gxkv") == name.size() - 5;
    }

    static inline bool is_canonical_gxkv_tmp_name(const std::string& name) {
        return name.size() > 14 && name.rfind("sess_", 0) == 0 &&
               name.rfind(".gxkv.tmp") == name.size() - 9;
    }

    static inline bool is_canonical_kvdat_name(const std::string& name) {
        return name.size() == 28 && name.rfind("kvdat_", 0) == 0 &&
               name.rfind(".kvdat") == 22 && is_hex16_lower(name, 6);
    }

    // Strict ownership guard: only unlink regular files directly inside validated `dir`
    // matching canonical engine-owned filenames (and verified "GXKV0003" magic for .gxkv).
    bool safe_unlink_owned_file(const std::string& path, bool is_kvdat,
                                uint64_t* bytes_freed = nullptr) const {
        if (!has_disk || dir.empty() || path.size() <= dir.size() + 1) return false;
        if (path.compare(0, dir.size(), dir) != 0 || path[dir.size()] != '/') return false;
        const std::string base = path.substr(dir.size() + 1);
        if (base.empty() || base == "." || base == ".." || base.find('/') != std::string::npos)
            return false;
        if (is_kvdat) {
            if (!is_canonical_kvdat_name(base)) return false;
        } else {
            if (!is_canonical_gxkv_name(base)) return false;
        }
        struct stat st{};
        if (::lstat(path.c_str(), &st) != 0 || !S_ISREG(st.st_mode)) return false;
        if (!is_kvdat) {
            const int fd = ::open(path.c_str(), O_RDONLY | O_NOFOLLOW);
            if (fd < 0) return false;
            char magic[8] = {};
            const ssize_t rd = ::pread(fd, magic, 8, 0);
            ::close(fd);
            if (rd != 8 || (std::memcmp(magic, "GXKV0003", 8) != 0 && std::memcmp(magic, "GXKV0004", 8) != 0))
                return false;
        }
        if (::unlink(path.c_str()) != 0) return false;
        if (bytes_freed && st.st_size > 0) *bytes_freed += (uint64_t)st.st_size;
        return true;
    }

    void touch_slot_access(SessionSlot& sl) const {
        sl.last_used_ns = now_ns();
        sl.last_access_sec = now_epoch_sec();
        if (has_disk && sl.has_disk_file && !sl.path.empty()) {
            (void)::utimensat(AT_FDCWD, sl.path.c_str(), nullptr, 0);
        }
    }

    void on_rewind(int new_pos) {
        if (active_lineage_id == 0) return;
        const int np = (new_pos > 0) ? (new_pos / kToksPerPage) : 0;
        if (np < active_valid_pages) active_valid_pages = np;
    }

    bool enabled() const { return ready; }
    bool ram_cache_enabled() const { return ready && ram_budget_bytes > 0; }
    bool is_direct_io() const {
        return stats.direct_io || async_direct_io.load(std::memory_order_acquire);
    }
    uint32_t io_error() const { return disk_io_err.load(std::memory_order_acquire); }

    uint64_t async_pending_jobs() const {
        std::lock_guard<std::mutex> lk(writer_mu);
        return (uint64_t)write_q.size() + (writer_busy ? 1ULL : 0ULL);
    }

    uint64_t async_flushed_jobs() const {
        return async_jobs_done.load(std::memory_order_acquire);
    }

    bool has_pending_disk_jobs() const {
        std::lock_guard<std::mutex> lk(writer_mu);
        return !write_q.empty() || writer_busy;
    }

    bool is_seq_persisted(uint64_t seq_id) const {
        std::lock_guard<std::mutex> lk(writer_mu);
        return persisted_seqs.find(seq_id) != persisted_seqs.end();
    }

    void latch_disk_io_err(int err, const char* where, const std::string& path) {
        const uint32_t code = (err > 0) ? (uint32_t)err : (uint32_t)EIO;
        uint32_t exp = 0;
        if (disk_io_err.compare_exchange_strong(exp, code, std::memory_order_acq_rel)) {
            std::printf("!! [kv-nvme] async disk error in %s (%s): errno=%u (%s)\n",
                        where, path.c_str(), code, std::strerror((int)code));
            std::fflush(stdout);
        }
    }

    void flush_sync() {
        if (!writer_thread.joinable()) return;
        std::unique_lock<std::mutex> lk(writer_mu);
        flush_cv.wait(lk, [&]() { return write_q.empty() && !writer_busy; });
    }

    void shutdown() {
        flush_sync();
        if (writer_thread.joinable()) {
            {
                std::lock_guard<std::mutex> lk(writer_mu);
                writer_stop = true;
            }
            writer_cv.notify_all();
            writer_thread.join();
        }
        {
            std::lock_guard<std::mutex> lk(writer_mu);
            write_q.clear();
            writer_busy = false;
            writer_stop = false;
            persisted_seqs.clear();
        }
        ram_lineages.clear();
        for (auto& s : slots) s.ram_state.reset();
        ram_used_bytes = 0;
#if !defined(__HIP_DEVICE_COMPILE__) && defined(__linux__)
        main_uring.shutdown();
#endif
        ready = false;
    }

    void start_writer_thread() {
        if (writer_thread.joinable() || !has_disk || ram_budget_bytes == 0) return;
        {
            std::lock_guard<std::mutex> lk(writer_mu);
            writer_stop = false;
            writer_busy = false;
            write_q.clear();
        }
        writer_thread = std::thread([this]() { writer_loop(); });
    }

    void writer_loop() {
        gx::pin_session_writer_thread();
        AlignedBuf wbuf;
        (void)wbuf.ensure(kPageBytes);
#if !defined(__HIP_DEVICE_COMPILE__) && defined(__linux__)
        gx::nvme::IoUringBulkDirect writer_uring;
#endif
        while (true) {
            DiskWriteJob job;
            {
                std::unique_lock<std::mutex> lk(writer_mu);
                writer_cv.wait(lk, [&]() { return writer_stop || !write_q.empty(); });
                if (writer_stop && write_q.empty()) break;
                job = std::move(write_q.front());
                write_q.pop_front();
                writer_busy = true;
            }

            bool ok = true;
            uint64_t kbytes_written = 0;
            if (disk_io_err.load(std::memory_order_acquire) != 0) {
                ok = false;
            }

            // 1. Append immutable delta frames to kvdat_<lid>.kvdat (NEVER O_TRUNC).
            if (ok && !job.new_frame_blocks.empty()) {
                int kfd = -1;
                bool kdirect = false;
                const int oflags = job.is_new_lineage ? (O_CREAT | O_EXCL | O_RDWR) : O_RDWR;
                if (!open_file_direct(job.kpath, oflags, 0644, kfd, kdirect)) {
                    latch_disk_io_err(errno, "async_open_kvdat", job.kpath);
                    ok = false;
                } else {
                    if (kdirect) async_direct_io.store(true, std::memory_order_release);
                    uint32_t f_off = 0;
                    for (size_t bi = 0; bi < job.new_frame_blocks.size(); ++bi) {
                        const auto& blk = job.new_frame_blocks[bi];
                        const uint64_t foff =
                            (uint64_t)(job.start_frame + f_off) * (uint64_t)fl.frame_bytes;
                        bool w_ok = false;
#if !defined(__HIP_DEVICE_COMPILE__) && defined(__linux__)
                        if (kvdat_uring_enabled()) {
                            w_ok = writer_uring.write_all(kfd, blk->ptr, blk->bytes, foff, kdirect);
                        } else {
                            w_ok = pwrite_all(kfd, blk->ptr, blk->bytes, foff);
                        }
#else
                        w_ok = pwrite_all(kfd, blk->ptr, blk->bytes, foff);
#endif
                        if (!w_ok) {
                            latch_disk_io_err(errno, "async_pwrite_kvdat", job.kpath);
                            ok = false;
                            break;
                        }
                        kbytes_written += blk->bytes;
                        f_off += job.new_frame_counts[bi];
                    }
                    if (ok && ::fsync(kfd) != 0) {
                        latch_disk_io_err(errno, "async_fsync_kvdat", job.kpath);
                        ok = false;
                    }
                    ::close(kfd);
                    if (!ok && job.is_new_lineage) ::unlink(job.kpath.c_str());
                }
            }

            // 2. Write atomic .gxkv metadata + recurrent tip state via .tmp -> fsync -> rename.
            if (ok) {
                const std::string tmp_path = job.final_path + ".tmp";
                int fd = -1;
                bool direct = false;
                if (!open_file_direct(tmp_path, O_CREAT | O_TRUNC | O_WRONLY, 0644, fd, direct)) {
                    latch_disk_io_err(errno, "async_open_gxkv", tmp_path);
                    if (job.is_new_lineage) ::unlink(job.kpath.c_str());
                    ok = false;
                } else {
                    if (direct) async_direct_io.store(true, std::memory_order_release);
                    auto write_padded = [&](const void* src, uint64_t nbytes,
                                            uint64_t base_off) -> bool {
                        uint64_t off = base_off;
                        size_t pos = 0;
                        while (pos < (size_t)nbytes) {
                            const size_t take = std::min((size_t)nbytes - pos, kChunkBytes);
                            const size_t wr = (size_t)round_up_4k(take);
                            if (!wbuf.ensure(wr)) return false;
                            if (wr > take) std::memset(wbuf.ptr + take, 0, wr - take);
                            std::memcpy(wbuf.ptr, (const uint8_t*)src + pos, take);
                            if (!pwrite_all(fd, wbuf.ptr, wr, off)) return false;
                            off += wr;
                            pos += take;
                        }
                        return true;
                    };

                    if (!wbuf.ensure(kPageBytes)) {
                        ok = false;
                    } else {
                        std::memset(wbuf.ptr, 0, kPageBytes);
                        std::memcpy(wbuf.ptr, &job.hdr, sizeof(KvHeader));
                        if (!pwrite_all(fd, wbuf.ptr, kPageBytes, 0)) ok = false;
                    }
                    if (ok && !write_padded(job.ids.data(), job.hdr.tokens_bytes, job.hdr.tokens_off))
                        ok = false;
                    if (ok && !write_padded(job.page_map.data(), job.hdr.pagemap_bytes,
                                            job.hdr.pagemap_off))
                        ok = false;
                    if (ok && job.state_block && job.state_block->bytes > 0) {
                        if (!pwrite_all(fd, job.state_block->ptr, job.state_block->bytes,
                                        job.hdr.state_off))
                            ok = false;
                    }
                    if (ok && ::fsync(fd) != 0) ok = false;
                    ::close(fd);
                    if (ok && ::rename(tmp_path.c_str(), job.final_path.c_str()) != 0) ok = false;
                    if (!ok) {
                        latch_disk_io_err(errno, "async_write_gxkv", job.final_path);
                        ::unlink(tmp_path.c_str());
                        if (job.is_new_lineage) ::unlink(job.kpath.c_str());
                    }
                }
            }

            {
                std::lock_guard<std::mutex> lk(writer_mu);
                if (ok) {
                    persisted_seqs.insert(job.seq_id);
                    async_jobs_done.fetch_add(1, std::memory_order_release);
                    async_kvdat_bytes.fetch_add(kbytes_written, std::memory_order_relaxed);
                    async_meta_bytes.fetch_add(job.meta_bytes, std::memory_order_relaxed);
                }
                writer_busy = false;
            }
            flush_cv.notify_all();
        }
    }

    std::string kvdat_path(uint64_t lid) const {
        char buf[64];
        std::snprintf(buf, sizeof(buf), "kvdat_%016llx.kvdat", (unsigned long long)lid);
        return dir + "/" + buf;
    }

    static int count_gdn_layers() {
        int n = 0;
        for (int L = 0; L < gx::tp2::kLayers; ++L) {
            if (gx::ActiveSpec::recurrent_slot(L) >= 0) ++n;
        }
        return n;
    }

    static size_t per_card_state_bytes(bool idx_on, bool has_tail_idx_blk) {
        const size_t ngdn = (size_t)count_gdn_layers();
        const size_t ssm_b = ngdn * gx::tp2::kLocVHeads * 128 * 128 * sizeof(float);
        const size_t conv_b = ngdn * gx::tp2::kGdnQkvLoc * 4 * sizeof(float);
        const size_t ple_b = (size_t)kD * gx::tp2::kPleHist * sizeof(float);
        const size_t r_b = (size_t)kD * sizeof(float);
        const size_t it_b = idx_on ? (size_t)gx::tp2::kQsaSlots * 3 * 128 * sizeof(float) : 0;
        const size_t id_b = idx_on ? (size_t)gx::tp2::kQsaSlots * 128 * sizeof(float) : 0;
        const size_t ex_b = (idx_on && has_tail_idx_blk)
                                ? (size_t)gx::tp2::kQsaSlots * 128 * sizeof(__half)
                                : 0;
        return ssm_b + conv_b + ple_b + r_b + it_b + id_b + ex_b;
    }

    uint64_t total_disk_bytes() const {
        if (!has_disk) return 0;
        uint64_t tot = 0;
        std::unordered_set<uint64_t> seen_lin;
        for (const auto& s : slots) {
            if (!s.has_disk_file) continue;
            tot += s.meta_bytes;
            if (seen_lin.insert(s.lineage_id).second) {
                auto it = lineage_next_frame.find(s.lineage_id);
                if (it != lineage_next_frame.end()) {
                    tot += (uint64_t)it->second * (uint64_t)fl.frame_bytes;
                }
            }
        }
        return tot;
    }

    bool slot_is_ram_hot(const SessionSlot& sl) const {
        if (!sl.ram_state) return false;
        auto it = ram_lineages.find(sl.lineage_id);
        if (it == ram_lineages.end()) return false;
        const auto& rf = it->second.frames;
        for (uint32_t f : sl.page_map) {
            if ((size_t)f >= rf.size() || !rf[(size_t)f].blk) return false;
        }
        return true;
    }

    void gc_ram_lineage(uint64_t lid) {
        auto it = ram_lineages.find(lid);
        if (it == ram_lineages.end()) return;
        std::unordered_set<uint32_t> live_frames;
        for (const auto& s : slots) {
            if (s.lineage_id != lid || !s.ram_state) continue;
            for (uint32_t f : s.page_map) live_frames.insert(f);
        }
        if (live_frames.empty()) {
            ram_used_bytes = (ram_used_bytes >= it->second.bytes) ? (ram_used_bytes - it->second.bytes) : 0;
            ram_lineages.erase(it);
            return;
        }
        auto& rl = it->second;
        std::unordered_set<const AlignedBlock*> keep_ptrs;
        for (size_t f = 0; f < rl.frames.size(); ++f) {
            if (live_frames.find((uint32_t)f) == live_frames.end()) {
                rl.frames[f].blk.reset();
                rl.frames[f].off = 0;
            } else if (rl.frames[f].blk) {
                keep_ptrs.insert(rl.frames[f].blk.get());
            }
        }
        std::vector<std::shared_ptr<AlignedBlock>> kept;
        uint64_t new_bytes = 0;
        for (auto& b : rl.owned_blocks) {
            if (b && keep_ptrs.find(b.get()) != keep_ptrs.end()) {
                new_bytes += b->bytes;
                kept.push_back(std::move(b));
            }
        }
        if (rl.bytes >= new_bytes) {
            const uint64_t freed = rl.bytes - new_bytes;
            ram_used_bytes = (ram_used_bytes >= freed) ? (ram_used_bytes - freed) : 0;
        }
        rl.bytes = new_bytes;
        rl.owned_blocks = std::move(kept);
    }

    void demote_slot_from_ram(size_t idx) {
        if (idx >= slots.size()) return;
        SessionSlot& sl = slots[idx];
        if (!sl.ram_state) return;
        if (has_disk && sl.disk_queued && !is_seq_persisted(sl.seq_id)) {
            flush_sync();
            if (disk_io_err.load(std::memory_order_acquire) != 0 && !is_seq_persisted(sl.seq_id)) {
                sl.has_disk_file = false;
            }
        }
        const uint64_t sb = sl.ram_state->bytes;
        sl.ram_state.reset();
        ram_used_bytes = (ram_used_bytes >= sb) ? (ram_used_bytes - sb) : 0;
        gc_ram_lineage(sl.lineage_id);
        stats.ram_evictions++;
    }

    void evict_slot_at(size_t idx, uint64_t* bytes_freed = nullptr) {
        if (bytes_freed) *bytes_freed = 0;
        if (idx >= slots.size()) return;
        if (has_disk && has_pending_disk_jobs()) flush_sync();
        const uint64_t lid = slots[idx].lineage_id;
        if (slots[idx].ram_state) {
            const uint64_t sb = slots[idx].ram_state->bytes;
            slots[idx].ram_state.reset();
            ram_used_bytes = (ram_used_bytes >= sb) ? (ram_used_bytes - sb) : 0;
        }
        uint64_t freed = 0;
        if (has_disk && slots[idx].has_disk_file && !slots[idx].path.empty()) {
            (void)safe_unlink_owned_file(slots[idx].path, /*is_kvdat=*/false, &freed);
        }
        slots.erase(slots.begin() + (ptrdiff_t)idx);
        bool still_used = false;
        for (const auto& s : slots) {
            if (s.lineage_id == lid) {
                still_used = true;
                break;
            }
        }
        if (!still_used) {
            if (has_disk && !is_lineage_in_use(lid)) {
                (void)safe_unlink_owned_file(kvdat_path(lid), /*is_kvdat=*/true, &freed);
            }
            lineage_next_frame.erase(lid);
            if (active_lineage_id == lid) on_reset();
        }
        gc_ram_lineage(lid);
        if (bytes_freed) *bytes_freed = freed;
    }

    // Stage 6 Wave 6.5: Lazy host-only NVMe KV auto-pruning (zero background threads).
    // Evicts expired TTL entries first, then oldest-accessed inactive entries until
    // total_disk_bytes() + reserve_bytes <= disk_budget_bytes. Never evicts an active (in_use) session.
    size_t prune_inactive(uint64_t reserve_bytes = 0, int64_t now_override_sec = 0) {
        if (!has_disk) return 0;
        if (disk_budget_bytes == 0 && ttl_days == 0) return 0;
        size_t pruned_now = 0;
        const int64_t now_s = (now_override_sec > 0) ? now_override_sec : now_epoch_sec();

        // Phase 1: Prune expired inactive sessions (older than ttl_days), oldest first.
        if (ttl_days > 0) {
            const int64_t ttl_sec = (int64_t)ttl_days * 86400LL;
            while (true) {
                int victim = -1;
                int64_t oldest_sec = INT64_MAX;
                uint64_t oldest_ns = UINT64_MAX;
                for (int i = 0; i < (int)slots.size(); ++i) {
                    const auto& s = slots[(size_t)i];
                    if (!s.has_disk_file || is_slot_in_use((size_t)i)) continue;
                    if (s.last_access_sec <= 0 || (now_s - s.last_access_sec) <= ttl_sec) continue;
                    if (s.last_access_sec < oldest_sec ||
                        (s.last_access_sec == oldest_sec && s.last_used_ns < oldest_ns)) {
                        oldest_sec = s.last_access_sec;
                        oldest_ns = s.last_used_ns;
                        victim = i;
                    }
                }
                if (victim < 0) break;
                uint64_t freed = 0;
                evict_slot_at((size_t)victim, &freed);
                stats.pruned_sessions++;
                stats.pruned_bytes += freed;
                pruned_now++;
            }
        }

        // Phase 2: Prune oldest-accessed inactive sessions until total_disk_bytes() + reserve_bytes <= disk_budget_bytes.
        if (disk_budget_bytes > 0) {
            while (true) {
                const uint64_t used = total_disk_bytes();
                const bool over = (reserve_bytes >= disk_budget_bytes)
                                      ? (used > 0)
                                      : (used > disk_budget_bytes - reserve_bytes);
                if (!over) break;
                int victim = -1;
                int64_t oldest_sec = INT64_MAX;
                uint64_t oldest_ns = UINT64_MAX;
                for (int i = 0; i < (int)slots.size(); ++i) {
                    const auto& s = slots[(size_t)i];
                    if (!s.has_disk_file || is_slot_in_use((size_t)i)) continue;
                    const int64_t acc = s.last_access_sec;
                    if (acc < oldest_sec || (acc == oldest_sec && s.last_used_ns < oldest_ns)) {
                        oldest_sec = acc;
                        oldest_ns = s.last_used_ns;
                        victim = i;
                    }
                }
                if (victim < 0) break;  // All remaining on-disk slots are active (in_use); spare them.
                uint64_t freed = 0;
                evict_slot_at((size_t)victim, &freed);
                stats.pruned_sessions++;
                stats.pruned_bytes += freed;
                pruned_now++;
            }
        }
        return pruned_now;
    }

    void enforce_ram_budget(int& protect_slot_idx) {
        if (ram_budget_bytes == 0) return;
        while (ram_used_bytes > ram_budget_bytes) {
            int evict = -1;
            const bool has_prot = (protect_slot_idx >= 0 && protect_slot_idx < (int)slots.size());
            if (has_prot) {
                const auto& prot = slots[(size_t)protect_slot_idx];
                uint64_t oldest_anc = UINT64_MAX;
                for (int i = 0; i < (int)slots.size(); ++i) {
                    if (i == protect_slot_idx || !slots[(size_t)i].ram_state) continue;
                    const auto& s = slots[(size_t)i];
                    if (s.ntokens < prot.ntokens &&
                        std::memcmp(s.ids.data(), prot.ids.data(), (size_t)s.ntokens * sizeof(int64_t)) == 0 &&
                        s.last_used_ns < oldest_anc) {
                        oldest_anc = s.last_used_ns;
                        evict = i;
                    }
                }
            }
            if (evict < 0) {
                uint64_t oldest = UINT64_MAX;
                for (int i = 0; i < (int)slots.size(); ++i) {
                    if (i == protect_slot_idx || !slots[(size_t)i].ram_state) continue;
                    if (slots[(size_t)i].last_used_ns < oldest) {
                        oldest = slots[(size_t)i].last_used_ns;
                        evict = i;
                    }
                }
            }
            if (evict < 0) {
                // Even the single protected session exceeds ram_budget_bytes: demote/drop cleanly.
                if (has_prot && slots[(size_t)protect_slot_idx].ram_state) {
                    if (has_disk && slots[(size_t)protect_slot_idx].has_disk_file) {
                        demote_slot_from_ram((size_t)protect_slot_idx);
                    } else {
                        evict_slot_at((size_t)protect_slot_idx);
                        stats.ram_evictions++;
                        protect_slot_idx = -1;
                    }
                }
                break;
            }
            if (has_disk && slots[(size_t)evict].has_disk_file) {
                demote_slot_from_ram((size_t)evict);
            } else {
                evict_slot_at((size_t)evict);
                stats.ram_evictions++;
                if (evict < protect_slot_idx) --protect_slot_idx;
            }
        }
    }

    void purge_all() {
        flush_sync();
        if (has_disk) {
            for (const auto& s : slots)
                if (!s.path.empty()) (void)safe_unlink_owned_file(s.path, /*is_kvdat=*/false);
            for (const auto& kv : lineage_next_frame)
                (void)safe_unlink_owned_file(kvdat_path(kv.first), /*is_kvdat=*/true);
        }
        slots.clear();
        lineage_next_frame.clear();
        ram_lineages.clear();
        ram_used_bytes = 0;
        {
            std::lock_guard<std::mutex> lk(writer_mu);
            persisted_seqs.clear();
        }
        disk_io_err.store(0, std::memory_order_release);
        async_jobs_done.store(0, std::memory_order_release);
        async_kvdat_bytes.store(0, std::memory_order_release);
        async_meta_bytes.store(0, std::memory_order_release);
        async_direct_io.store(false, std::memory_order_release);
        on_reset();
    }

    bool init(const std::string& cache_dir, int nslots, const std::string& pack_name,
              bool allow_tmp_selftest = false, uint64_t disk_budget_cap = kDefaultDiskBudgetBytes,
              int mode = 1, uint64_t ram_budget_cap = 0, int ttl_days_cap = kDefaultTtlDays) {
        shutdown();
        ready = false;
        has_disk = !cache_dir.empty();
        ram_budget_bytes = ram_budget_cap;
        ram_used_bytes = 0;
        slots.clear();
        lineage_next_frame.clear();
        ram_lineages.clear();
        on_reset();
        stats = StoreStats{};
        disk_io_err.store(0, std::memory_order_release);
        async_jobs_done.store(0, std::memory_order_release);
        async_kvdat_bytes.store(0, std::memory_order_release);
        async_meta_bytes.store(0, std::memory_order_release);
        async_direct_io.store(false, std::memory_order_release);
        if (!has_disk && ram_budget_bytes == 0) return false;
        if (mode == 2 && !gx::tp2::kAllowNvfp4Kv) {
            std::printf("[kv-nvme] disabled: --kv nvfp4 unsupported on this model spec\n");
            return false;
        }
        kv_mode = (mode == 2) ? 2 : 1;
        fl = FrameLayout::make(kv_mode);
        if (fl.frame_bytes == 0 || (fl.frame_bytes % kPageBytes) != 0 || fl.frames_per_chunk < 16) {
            std::printf("[kv-nvme] disabled: invalid frame layout (%zu B)\n", fl.frame_bytes);
            return false;
        }
        if (has_disk) {
            std::string err;
            if (!kv_dir_is_safe(cache_dir, allow_tmp_selftest, err)) {
                std::printf("[kv-nvme] disabled: %s\n", err.c_str());
                std::fflush(stdout);
                return false;
            }
            dir = cache_dir;
            while (dir.size() > 1 && dir.back() == '/') dir.pop_back();
            disk_budget_bytes = disk_budget_cap;
            ttl_days = (ttl_days_cap > 0) ? ttl_days_cap : 0;
            if (!io_buf.ensure(kChunkBytes)) {
                std::printf("[kv-nvme] disabled: failed to allocate 16 MiB aligned staging buffer\n");
                return false;
            }
        } else {
            dir.clear();
            disk_budget_bytes = 0;
            ttl_days = 0;
        }
        pack = pack_name;
        max_slots = std::max(1, nslots);
        if (!pin_buf.ensure(kChunkBytes)) {
            std::printf("[kv-nvme] disabled: failed to allocate 16 MiB pinned bounce buffer\n");
            return false;
        }
        if (has_disk) scan_existing();
        if (has_disk && ram_budget_bytes > 0) start_writer_thread();
        ready = true;
        std::printf("[kv-nvme] ready mode=%s dir=%s pack=%s kv=%s tp=%d frame=%zu B max_slots=%d "
                    "disk_budget_gib=%.1f ttl_days=%d ram_mib=%.1f loaded=%zu pruned=%llu\n",
                    has_disk ? (ram_budget_bytes > 0 ? "hybrid-ram+async-nvme" : "disk-only")
                             : "ram-only-ephemeral",
                    has_disk ? dir.c_str() : "(none)", pack.c_str(),
                    (kv_mode == 2) ? "nvfp4" : "int8", gx::ActiveSpec::kTP, fl.frame_bytes,
                    max_slots, (double)disk_budget_bytes / (1024.0 * 1024.0 * 1024.0),
                    ttl_days, (double)ram_budget_bytes / (1024.0 * 1024.0), slots.size(),
                    (unsigned long long)stats.pruned_sessions);
        std::fflush(stdout);
        return true;
    }

    static inline bool pack_matches(const char h_pack[32], const std::string& p) {
        return h_pack[31] == '\0' && std::strncmp(h_pack, p.c_str(), 31) == 0;
    }

    void scan_existing() {
        DIR* dp = ::opendir(dir.c_str());
        if (!dp) return;
        struct dirent* de = nullptr;
        AlignedBuf hdr_buf;
        if (!hdr_buf.ensure(kPageBytes)) {
            ::closedir(dp);
            return;
        }
        std::vector<std::string> kvdat_files;
        std::unordered_set<uint64_t> foreign_lineages;
        while ((de = ::readdir(dp)) != nullptr) {
            const std::string name = de->d_name;
            if (name == "." || name == "..") continue;
            const std::string full = dir + "/" + name;
            // NV-8: unlink only canonical engine-owned sess_*.gxkv.tmp orphans left by SIGKILL.
            if (is_canonical_gxkv_tmp_name(name)) {
                struct stat tst{};
                if (::lstat(full.c_str(), &tst) == 0 && S_ISREG(tst.st_mode)) {
                    ::unlink(full.c_str());
                }
                continue;
            }
            if (is_canonical_kvdat_name(name)) {
                kvdat_files.push_back(name);
                continue;
            }
            if (!is_canonical_gxkv_name(name)) continue;

            int fd = -1;
            bool direct = false;
            if (!open_file_direct(full, O_RDONLY, 0, fd, direct)) continue;
            KvHeader h{};
            bool ok = pread_all(fd, hdr_buf.ptr, kPageBytes, 0);
            if (ok) {
                std::memcpy(&h, hdr_buf.ptr, sizeof(KvHeader));
                const bool hdr_valid = (std::memcmp(h.magic, kKvMagic, 8) == 0) &&
                                       (h.version == kFormatVersion) &&
                                       (compute_header_hash(h) == h.header_hash);
                if (hdr_valid && h.lineage_id >= next_lineage_id) {
                    next_lineage_id = h.lineage_id + 1;
                }
                const bool mode_match =
                    hdr_valid &&
                    pack_matches(h.pack, pack) &&
                    (h.kv_mode == (uint16_t)kv_mode) &&
                    (h.tp == (uint16_t)gx::ActiveSpec::kTP) &&
                    (h.loc_kv_heads == (uint16_t)gx::tp2::kLocKvHeads) &&
                    (h.embd == (uint16_t)gx::ActiveSpec::kEmbd) &&
                    (h.frame_bytes == (uint32_t)fl.frame_bytes) &&
                    (h.qsa_slots == gx::tp2::kQsaSlots) &&
                    (h.gdn_layers == (uint32_t)count_gdn_layers());
                if (hdr_valid && !mode_match) {
                    foreign_lineages.insert(h.lineage_id);
                    ::close(fd);
                    continue;
                }
                ok = mode_match &&
                     (h.ntokens > 0) &&
                     (h.npages == (h.ntokens + kToksPerPage - 1) / kToksPerPage) &&
                     (h.tokens_bytes == (uint64_t)h.ntokens * sizeof(int64_t)) &&
                     (h.pagemap_bytes == (uint64_t)h.npages * sizeof(uint32_t));
            }
            SessionSlot sl;
            if (ok) {
                // Verify backing kvdat file exists and covers max_frame_used.
                struct stat kst{};
                const std::string kpath = kvdat_path(h.lineage_id);
                const uint64_t need_kbytes = ((uint64_t)h.max_frame_used + 1ULL) * (uint64_t)fl.frame_bytes;
                if (::stat(kpath.c_str(), &kst) != 0 || (uint64_t)kst.st_size < need_kbytes) {
                    ok = false;
                }
            }
            if (ok) {
                const size_t t_rd = (size_t)round_up_4k(h.tokens_bytes);
                const size_t p_rd = (size_t)round_up_4k(h.pagemap_bytes);
                AlignedBuf tbuf, pbuf;
                if (tbuf.ensure(t_rd) && pbuf.ensure(p_rd) &&
                    pread_all(fd, tbuf.ptr, t_rd, h.tokens_off) &&
                    pread_all(fd, pbuf.ptr, p_rd, h.pagemap_off)) {
                    sl.ids.resize((size_t)h.ntokens);
                    std::memcpy(sl.ids.data(), tbuf.ptr, (size_t)h.tokens_bytes);
                    sl.page_map.resize((size_t)h.npages);
                    std::memcpy(sl.page_map.data(), pbuf.ptr, (size_t)h.pagemap_bytes);
                    if (fnv1a_64(sl.ids.data(), (size_t)h.tokens_bytes) == h.token_hash) {
                        uint32_t mf = 0;
                        for (uint32_t f : sl.page_map) mf = std::max(mf, f);
                        if (mf <= h.max_frame_used) {
                            struct stat st{};
                            ::fstat(fd, &st);
                            sl.path = full;
                            sl.ntokens = h.ntokens;
                            sl.npages = h.npages;
                            sl.idx_nb = h.idx_nb;
                            sl.flags = h.flags;
                            sl.lineage_id = h.lineage_id;
                            sl.token_hash = h.token_hash;
                            sl.last_used_ns = h.last_used_ns ? h.last_used_ns : now_ns();
                            sl.last_access_sec = (st.st_mtime > 0) ? (int64_t)st.st_mtime : now_epoch_sec();
                            sl.in_use = 0;
                            sl.seq_id = next_seq++;
                            sl.meta_bytes = (uint64_t)st.st_size;
                            sl.has_disk_file = true;
                            sl.disk_queued = false;
                            slots.push_back(std::move(sl));
                            if (h.lineage_id >= next_lineage_id) next_lineage_id = h.lineage_id + 1;
                            auto& nf = lineage_next_frame[h.lineage_id];
                            nf = std::max(nf, h.max_frame_used + 1u);
                        }
                    }
                }
            }
            ::close(fd);
        }
        ::closedir(dp);

        // Sweep unreferenced .kvdat orphans & advance next_frame past any partial SIGKILL tail.
        for (const auto& kname : kvdat_files) {
            unsigned long long lid = 0;
            bool parsed = (std::sscanf(kname.c_str(), "kvdat_%llx.kvdat", &lid) == 1);
            const std::string full = dir + "/" + kname;
            if (parsed && foreign_lineages.find((uint64_t)lid) != foreign_lineages.end()) {
                continue;
            }
            if (!parsed || lineage_next_frame.find((uint64_t)lid) == lineage_next_frame.end()) {
                (void)safe_unlink_owned_file(full, /*is_kvdat=*/true);
                continue;
            }
            struct stat kst{};
            if (::stat(full.c_str(), &kst) == 0 && kst.st_size > 0) {
                const uint32_t file_frames =
                    (uint32_t)(((uint64_t)kst.st_size + (uint64_t)fl.frame_bytes - 1ULL) /
                               (uint64_t)fl.frame_bytes);
                auto& nf = lineage_next_frame[(uint64_t)lid];
                if (file_frames > nf) nf = file_frames;
            }
        }

        // Stage 6 Wave 6.5: Lazy startup sweep (TTL first, then LRU budget; skips when both 0).
        (void)prune_inactive();

        // Enforce max_slots on startup ONLY when auto-pruning is enabled (budget > 0 or ttl > 0).
        if (disk_budget_bytes > 0 || ttl_days > 0) {
            while ((int)slots.size() > max_slots) {
                int victim = -1;
                int64_t oldest_sec = INT64_MAX;
                uint64_t oldest_ns = UINT64_MAX;
                for (int i = 0; i < (int)slots.size(); ++i) {
                    if (is_slot_in_use((size_t)i)) continue;
                    const auto& s = slots[(size_t)i];
                    if (s.last_access_sec < oldest_sec ||
                        (s.last_access_sec == oldest_sec && s.last_used_ns < oldest_ns)) {
                        oldest_sec = s.last_access_sec;
                        oldest_ns = s.last_used_ns;
                        victim = i;
                    }
                }
                if (victim < 0) break;
                uint64_t freed = 0;
                evict_slot_at((size_t)victim, &freed);
                stats.pruned_sessions++;
                stats.pruned_bytes += freed;
            }
        }
    }

    // Find slot with longest exact prefix match (slot.ids is a strict prefix of ids[0..upto)).
    int find_best_prefix(const std::vector<int64_t>& ids, int upto, int min_tokens = 64) const {
        if (!ready) return -1;
        int best = -1;
        int best_len = min_tokens - 1;
        for (int i = 0; i < (int)slots.size(); ++i) {
            const auto& s = slots[(size_t)i];
            if (s.ntokens <= best_len || s.ntokens >= upto) continue;
            if (std::memcmp(s.ids.data(), ids.data(), (size_t)s.ntokens * sizeof(int64_t)) == 0) {
                best = i;
                best_len = s.ntokens;
            }
        }
        return best;
    }

    int find_exact(const std::vector<int64_t>& ids) const {
        if (!ready || ids.empty()) return -1;
        const uint64_t th = fnv1a_64(ids.data(), ids.size() * sizeof(int64_t));
        for (int i = 0; i < (int)slots.size(); ++i) {
            const auto& s = slots[(size_t)i];
            if (s.ntokens == (int32_t)ids.size() && s.token_hash == th &&
                std::memcmp(s.ids.data(), ids.data(), ids.size() * sizeof(int64_t)) == 0)
                return i;
        }
        return -1;
    }

    // Helper: write a contiguous GPU buffer via pinned bounce -> O_DIRECT io_buf (GUARDRAILS §1.9).
    bool write_gpu_stream(int fd, int dev, const void* dptr, size_t nbytes, uint64_t& off,
                          std::vector<uint8_t>& tail_buf) {
        GXH(hipSetDevice(dev));
        size_t pos = 0;
        while (pos < nbytes) {
            const size_t take = std::min(nbytes - pos, kChunkBytes - tail_buf.size());
            GXH(hipMemcpy(pin_buf.ptr, (const uint8_t*)dptr + pos, take, hipMemcpyDeviceToHost));
            if (tail_buf.empty() && take == kChunkBytes) {
                std::memcpy(io_buf.ptr, pin_buf.ptr, take);
                if (!pwrite_all(fd, io_buf.ptr, take, off)) return false;
                off += take;
            } else {
                const size_t prev = tail_buf.size();
                if (prev > 0) std::memcpy(io_buf.ptr, tail_buf.data(), prev);
                std::memcpy(io_buf.ptr + prev, pin_buf.ptr, take);
                const size_t total = prev + take;
                const size_t aligned_n = total & ~(kPageBytes - 1ULL);
                if (aligned_n > 0) {
                    if (!pwrite_all(fd, io_buf.ptr, aligned_n, off)) return false;
                    off += aligned_n;
                }
                const size_t rem = total - aligned_n;
                tail_buf.resize(rem);
                if (rem > 0) std::memcpy(tail_buf.data(), io_buf.ptr + aligned_n, rem);
            }
            pos += take;
        }
        return true;
    }

    bool flush_tail_4k(int fd, uint64_t& off, std::vector<uint8_t>& tail_buf) {
        if (tail_buf.empty()) return true;
        const size_t sz = (size_t)round_up_4k(tail_buf.size());
        std::memset(io_buf.ptr, 0, sz);
        std::memcpy(io_buf.ptr, tail_buf.data(), tail_buf.size());
        if (!pwrite_all(fd, io_buf.ptr, sz, off)) return false;
        off += sz;
        tail_buf.clear();
        return true;
    }

    // Helper: read a contiguous GPU buffer via O_DIRECT io_buf -> pinned bounce -> GPU.
    bool read_gpu_stream(int fd, int dev, void* dptr, size_t nbytes, uint64_t& file_off,
                         std::vector<uint8_t>& carry) {
        GXH(hipSetDevice(dev));
        size_t done = 0;
        if (!carry.empty()) {
            const size_t take = std::min(carry.size(), nbytes);
            std::memcpy(pin_buf.ptr, carry.data(), take);
            GXH(hipMemcpy(dptr, pin_buf.ptr, take, hipMemcpyHostToDevice));
            carry.erase(carry.begin(), carry.begin() + (ptrdiff_t)take);
            done += take;
        }
        while (done < nbytes) {
            const size_t need = nbytes - done;
            const size_t rd = std::min(kChunkBytes, (size_t)round_up_4k(need));
            if (!pread_all(fd, io_buf.ptr, rd, file_off)) return false;
            file_off += rd;
            const size_t copy_n = std::min(need, rd);
            std::memcpy(pin_buf.ptr, io_buf.ptr, copy_n);
            GXH(hipMemcpy((uint8_t*)dptr + done, pin_buf.ptr, copy_n, hipMemcpyHostToDevice));
            done += copy_n;
            if (rd > copy_n) {
                carry.assign(io_buf.ptr + copy_n, io_buf.ptr + rd);
            }
        }
        return true;
    }

    // §52.2 + Stage 6 Wave 6.2: Unified dual-GPU parallel single-sync frame extraction
    // (partitions 16 MiB pin_buf across all kTP * kQsaSlots slices to cut 24 serial syncs -> 1).
    template <typename EngineT>
    bool extract_frames_chunk(EngineT& E, const std::vector<int32_t> h_pslot[2], int p0, int nf,
                              int32_t ntok, bool idx_on, int32_t idx_nb, uint8_t* dst_frames) {
        const size_t wr_bytes = (size_t)nf * fl.frame_bytes;
        std::memset(dst_frames, 0, wr_bytes);

        const size_t max_t_chunk = (size_t)fl.frames_per_chunk * (size_t)kToksPerPage;
        const size_t row_kv = fl.row_kv;
        const size_t row_sc = fl.row_sc;
        const size_t row_sc_b = row_sc * sizeof(__half);
        const size_t k_sl_b = max_t_chunk * row_kv;
        const size_t sc_sl_b = max_t_chunk * row_sc_b;
        const size_t idx_sl_b = (size_t)fl.frames_per_chunk * fl.idx_slot_bytes;
        const size_t slot_pin_bytes = 2u * k_sl_b + 2u * sc_sl_b + idx_sl_b;
        const size_t ncs = (size_t)gx::ActiveSpec::kTP * (size_t)gx::tp2::kQsaSlots;
        if (!pin_buf.ensure(ncs * slot_pin_bytes)) return false;

        auto slice_ptrs = [&](size_t card_sl, int8_t*& kpin, int8_t*& vpin, __half*& kspin,
                              __half*& vspin, __half*& ipin) {
            uint8_t* base = pin_buf.ptr + card_sl * slot_pin_bytes;
            kpin = (int8_t*)base;
            vpin = (int8_t*)(base + k_sl_b);
            kspin = (__half*)(base + 2u * k_sl_b);
            vspin = (__half*)(base + 2u * k_sl_b + sc_sl_b);
            ipin = (__half*)(base + 2u * k_sl_b + 2u * sc_sl_b);
        };

        const int tok0 = p0 * kToksPerPage;
        const int tok1 = std::min((int)ntok, tok0 + nf * kToksPerPage);
        const int cnt = tok1 - tok0;
        int nb_copy = 0;
        if (idx_on && 2 * p0 < idx_nb) {
            nb_copy = std::min(2 * nf, idx_nb - 2 * p0);
        }
        uint8_t pg_tmp[gxt3::kMaxPageBytes];

        // Pass 1: Enqueue all async D2H copies across both TP ranks and all QSA layers in parallel.
        for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
            GXH(hipSetDevice(E.c[r].dev));
            const auto& P = E.c[r].P;
            const bool is_paged = (P.kv_pager.ring != nullptr);
            const size_t idx_stride = (size_t)(P.idx_blocks + 1) * 128;

            for (int sl = 0; sl < gx::tp2::kQsaSlots; ++sl) {
                const size_t card_sl = (size_t)r * (size_t)gx::tp2::kQsaSlots + (size_t)sl;
                int8_t *kpin = nullptr, *vpin = nullptr;
                __half *kspin = nullptr, *vspin = nullptr, *ipin = nullptr;
                slice_ptrs(card_sl, kpin, vpin, kspin, vspin, ipin);

                if (idx_on && nb_copy > 0) {
                    const __half* src_idx =
                        P.idx_pool + (size_t)sl * idx_stride + (size_t)p0 * 2u * 128u;
                    GXH(hipMemcpyAsync(ipin, src_idx, (size_t)nb_copy * 128 * sizeof(__half),
                                       hipMemcpyDeviceToHost, E.st[r]));
                }

                if (!is_paged) {
                    const int8_t* dk_base = P.k8 + (size_t)sl * P.kv_res * row_kv;
                    const int8_t* dv_base = P.v8 + (size_t)sl * P.kv_res * row_kv;
                    const __half* dks_base = P.ks + (size_t)sl * P.kv_res * row_sc;
                    const __half* dvs_base = P.vs + (size_t)sl * P.kv_res * row_sc;

                    const int v_end = std::min(tok1, P.kv_res);
                    if (tok0 < v_end) {
                        const int n_vr = v_end - tok0;
                        GXH(hipMemcpyAsync(kpin, dk_base + (size_t)tok0 * row_kv,
                                           (size_t)n_vr * row_kv, hipMemcpyDeviceToHost, E.st[r]));
                        GXH(hipMemcpyAsync(vpin, dv_base + (size_t)tok0 * row_kv,
                                           (size_t)n_vr * row_kv, hipMemcpyDeviceToHost, E.st[r]));
                        GXH(hipMemcpyAsync(kspin, dks_base + (size_t)tok0 * row_sc,
                                           (size_t)n_vr * row_sc_b, hipMemcpyDeviceToHost, E.st[r]));
                        GXH(hipMemcpyAsync(vspin, dvs_base + (size_t)tok0 * row_sc,
                                           (size_t)n_vr * row_sc_b, hipMemcpyDeviceToHost, E.st[r]));
                    }
                } else {
                    const int vram_pages = P.kv_pager.vram_pages;
                    const int max_pages = P.kv_pager.max_pages;
                    const __half* dks_base = P.ks + (size_t)sl * (size_t)P.kv_max * row_sc;
                    const __half* dvs_base = P.vs + (size_t)sl * (size_t)P.kv_max * row_sc;
                    if (cnt > 0) {
                        GXH(hipMemcpyAsync(kspin, dks_base + (size_t)tok0 * row_sc,
                                           (size_t)cnt * row_sc_b, hipMemcpyDeviceToHost, E.st[r]));
                        GXH(hipMemcpyAsync(vspin, dvs_base + (size_t)tok0 * row_sc,
                                           (size_t)cnt * row_sc_b, hipMemcpyDeviceToHost, E.st[r]));
                    }
                    const int32_t* ps_row = h_pslot[r].data() + (size_t)sl * (size_t)max_pages;
                    int fi = 0;
                    while (fi < nf) {
                        const int pg = p0 + fi;
                        const int32_t vslot = (pg < max_pages) ? ps_row[pg] : -1;
                        if (vslot >= 0) {
                            int run = 1;
                            while (fi + run < nf && (p0 + fi + run) < max_pages &&
                                   ps_row[p0 + fi + run] == vslot + run) {
                                ++run;
                            }
                            const size_t nbytes = (size_t)run * fl.kv_half_bytes;
                            const size_t voff =
                                ((size_t)sl * (size_t)vram_pages + (size_t)vslot) * fl.kv_half_bytes;
                            GXH(hipMemcpyAsync(kpin + (size_t)fi * fl.kv_half_bytes,
                                               P.k8_pool + voff, nbytes, hipMemcpyDeviceToHost,
                                               E.st[r]));
                            GXH(hipMemcpyAsync(vpin + (size_t)fi * fl.kv_half_bytes,
                                               P.v8_pool + voff, nbytes, hipMemcpyDeviceToHost,
                                               E.st[r]));
                            fi += run;
                        } else {
                            if (!g_kv_pager[r] ||
                                !g_kv_pager[r]->host_read_page((uint32_t)sl, (uint32_t)pg, pg_tmp)) {
                                for (int rr = 0; rr <= r; ++rr) {
                                    (void)hipSetDevice(E.c[rr].dev);
                                    (void)hipStreamSynchronize(E.st[rr]);
                                }
                                return false;
                            }
                            std::memcpy(kpin + (size_t)fi * fl.kv_half_bytes, pg_tmp,
                                        fl.kv_half_bytes);
                            std::memcpy(vpin + (size_t)fi * fl.kv_half_bytes,
                                        pg_tmp + fl.kv_half_bytes, fl.kv_half_bytes);
                            ++fi;
                        }
                    }
                }
            }
        }

        // Pass 2: Single dual-GPU sync per 16 MiB chunk.
        for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
            GXH(hipSetDevice(E.c[r].dev));
            GXH(hipStreamSynchronize(E.st[r]));
        }

        // Pass 3: Merge any unpaged host-tier tail + pack all (r, sl) slices into dst_frames.
        for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
            const auto& P = E.c[r].P;
            const bool is_paged = (P.kv_pager.ring != nullptr);
            const size_t hst_kv_stride = (size_t)(P.kv_max - P.kv_res) * row_kv;
            const size_t hst_sc_stride = (size_t)(P.kv_max - P.kv_res) * row_sc;
            const int8_t* hk_base = (const int8_t*)g_kv_host[r][0];
            const int8_t* hv_base = (const int8_t*)g_kv_host[r][1];
            const __half* hks_base = (const __half*)g_kv_host[r][2];
            const __half* hvs_base = (const __half*)g_kv_host[r][3];

            for (int sl = 0; sl < gx::tp2::kQsaSlots; ++sl) {
                const size_t card_sl = (size_t)r * (size_t)gx::tp2::kQsaSlots + (size_t)sl;
                int8_t *kpin = nullptr, *vpin = nullptr;
                __half *kspin = nullptr, *vspin = nullptr, *ipin = nullptr;
                slice_ptrs(card_sl, kpin, vpin, kspin, vspin, ipin);

                if (!is_paged && tok1 > P.kv_res && hk_base && hv_base && hks_base && hvs_base) {
                    const int h_beg = std::max(tok0, P.kv_res);
                    const int n_hs = tok1 - h_beg;
                    const int dst_off = h_beg - tok0;
                    std::memcpy(kpin + (size_t)dst_off * row_kv,
                                hk_base + (size_t)sl * hst_kv_stride +
                                    (size_t)(h_beg - P.kv_res) * row_kv,
                                (size_t)n_hs * row_kv);
                    std::memcpy(vpin + (size_t)dst_off * row_kv,
                                hv_base + (size_t)sl * hst_kv_stride +
                                    (size_t)(h_beg - P.kv_res) * row_kv,
                                (size_t)n_hs * row_kv);
                    std::memcpy(kspin + (size_t)dst_off * row_sc,
                                hks_base + (size_t)sl * hst_sc_stride +
                                    (size_t)(h_beg - P.kv_res) * row_sc,
                                (size_t)n_hs * row_sc_b);
                    std::memcpy(vspin + (size_t)dst_off * row_sc,
                                hvs_base + (size_t)sl * hst_sc_stride +
                                    (size_t)(h_beg - P.kv_res) * row_sc,
                                (size_t)n_hs * row_sc_b);
                }

                for (int fi = 0; fi < nf; ++fi) {
                    uint8_t* fbase = dst_frames + (size_t)fi * fl.frame_bytes;
                    const int lt0 = fi * kToksPerPage;
                    const int avail = std::max(0, std::min(kToksPerPage, cnt - lt0));
                    if (avail > 0) {
                        uint8_t* kv_dst = fbase + fl.kv_off + card_sl * fl.kv_slot_bytes;
                        const size_t kb = (size_t)avail * row_kv;
                        std::memcpy(kv_dst, kpin + (size_t)lt0 * row_kv, kb);
                        std::memcpy(kv_dst + fl.kv_half_bytes, vpin + (size_t)lt0 * row_kv, kb);

                        uint8_t* sc_dst = fbase + fl.sc_off + card_sl * fl.sc_slot_bytes;
                        const size_t sb = (size_t)avail * row_sc_b;
                        std::memcpy(sc_dst, kspin + (size_t)lt0 * row_sc, sb);
                        std::memcpy(sc_dst + fl.sc_half_bytes, vspin + (size_t)lt0 * row_sc, sb);
                    }
                    if (idx_on && 2 * fi < nb_copy) {
                        const int bn = std::min(2, nb_copy - 2 * fi);
                        uint8_t* idx_dst = fbase + fl.idx_off + card_sl * fl.idx_slot_bytes;
                        std::memcpy(idx_dst, ipin + (size_t)(2 * fi) * 128,
                                    (size_t)bn * 128 * sizeof(__half));
                    }
                }
            }
        }
        return true;
    }

    // §52.2: Batched pinned D2H of recurrent tip state into an immutable 4 KiB-aligned AlignedBlock.
    template <typename EngineT>
    bool extract_state_to_block(EngineT& E, bool idx_on, bool has_tail_idx_blk, int32_t npages,
                                std::shared_ptr<AlignedBlock>& out_blk) {
        const size_t state_bytes =
            (size_t)gx::ActiveSpec::kTP * per_card_state_bytes(idx_on, has_tail_idx_blk);
        out_blk = AlignedBlock::alloc(state_bytes);
        if (!out_blk) return false;

        const size_t ssm_l_b = (size_t)gx::tp2::kLocVHeads * 128 * 128 * sizeof(float);
        const size_t conv_l_b = (size_t)gx::tp2::kGdnQkvLoc * 4 * sizeof(float);
        const size_t ple_b = (size_t)kD * gx::tp2::kPleHist * sizeof(float);
        const size_t r_b = (size_t)kD * sizeof(float);
        const size_t it_b = (size_t)gx::tp2::kQsaSlots * 3 * 128 * sizeof(float);
        const size_t id_b = (size_t)gx::tp2::kQsaSlots * 128 * sizeof(float);

        size_t dst_off = 0;
        for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
            GXH(hipSetDevice(E.c[r].dev));
            size_t pin_off = 0;
            auto flush_pin = [&]() {
                if (pin_off == 0) return;
                GXH(hipStreamSynchronize(E.st[r]));
                std::memcpy(out_blk->ptr + dst_off, pin_buf.ptr, pin_off);
                dst_off += pin_off;
                pin_off = 0;
            };
            auto pull_gpu = [&](const void* dptr, size_t nbytes) {
                size_t pos = 0;
                while (pos < nbytes) {
                    if (pin_off == kChunkBytes) flush_pin();
                    const size_t take = std::min(nbytes - pos, kChunkBytes - pin_off);
                    GXH(hipMemcpyAsync(pin_buf.ptr + pin_off, (const uint8_t*)dptr + pos, take,
                                       hipMemcpyDeviceToHost, E.st[r]));
                    pin_off += take;
                    pos += take;
                }
            };
            for (int L = 0; L < gx::tp2::kLayers; ++L) {
                if ((L % 4) == 3) continue;
                const float* ssm_p = E.c[r].ssm_base + (size_t)L * gx::tp2::kLocVHeads * 128 * 128;
                pull_gpu(ssm_p, ssm_l_b);
            }
            for (int L = 0; L < gx::tp2::kLayers; ++L) {
                if ((L % 4) == 3) continue;
                const float* conv_p = E.c[r].conv_base + (size_t)L * gx::tp2::kGdnQkvLoc * 4;
                pull_gpu(conv_p, conv_l_b);
            }
            pull_gpu(E.c[r].P.ple_hist, ple_b);
            pull_gpu(E.c[r].P.R, r_b);
            if (idx_on) {
                pull_gpu(E.c[r].P.idx_tail, it_b);
                pull_gpu(E.c[r].P.idx_dead, id_b);
                if (has_tail_idx_blk) {
                    const auto& P = E.c[r].P;
                    const size_t stride_elems = (size_t)(P.idx_blocks + 1) * 128;
                    for (int sl = 0; sl < gx::tp2::kQsaSlots; ++sl) {
                        const __half* src =
                            P.idx_pool + (size_t)sl * stride_elems + (size_t)(2 * npages) * 128;
                        pull_gpu(src, 128 * sizeof(__half));
                    }
                }
            }
            flush_pin();
        }
        return dst_off == state_bytes;
    }

    // §52.2: Batched pinned H2D of recurrent tip state from an in-RAM host buffer.
    template <typename EngineT>
    bool install_state_from_buf(EngineT& E, const uint8_t* src, size_t state_bytes, bool file_idx,
                                bool has_tail_idx_blk, int32_t npages) {
        const size_t ssm_l_b = (size_t)gx::tp2::kLocVHeads * 128 * 128 * sizeof(float);
        const size_t conv_l_b = (size_t)gx::tp2::kGdnQkvLoc * 4 * sizeof(float);
        const size_t ple_b = (size_t)kD * gx::tp2::kPleHist * sizeof(float);
        const size_t r_b = (size_t)kD * sizeof(float);
        const size_t it_b = (size_t)gx::tp2::kQsaSlots * 3 * 128 * sizeof(float);
        const size_t id_b = (size_t)gx::tp2::kQsaSlots * 128 * sizeof(float);

        size_t src_off = 0;
        for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
            GXH(hipSetDevice(E.c[r].dev));
            size_t pin_off = 0;
            auto flush_pin = [&]() {
                if (pin_off == 0) return;
                GXH(hipStreamSynchronize(E.st[r]));
                pin_off = 0;
            };
            auto push_gpu = [&](void* dptr, size_t nbytes) -> bool {
                if (src_off + nbytes > state_bytes) return false;
                size_t pos = 0;
                while (pos < nbytes) {
                    if (pin_off == kChunkBytes) flush_pin();
                    const size_t take = std::min(nbytes - pos, kChunkBytes - pin_off);
                    std::memcpy(pin_buf.ptr + pin_off, src + src_off, take);
                    GXH(hipMemcpyAsync((uint8_t*)dptr + pos, pin_buf.ptr + pin_off, take,
                                       hipMemcpyHostToDevice, E.st[r]));
                    pin_off += take;
                    src_off += take;
                    pos += take;
                }
                return true;
            };
            for (int L = 0; L < gx::tp2::kLayers; ++L) {
                if ((L % 4) == 3) continue;
                float* ssm_p = E.c[r].ssm_base + (size_t)L * gx::tp2::kLocVHeads * 128 * 128;
                if (!push_gpu(ssm_p, ssm_l_b)) return false;
            }
            for (int L = 0; L < gx::tp2::kLayers; ++L) {
                if ((L % 4) == 3) continue;
                float* conv_p = E.c[r].conv_base + (size_t)L * gx::tp2::kGdnQkvLoc * 4;
                if (!push_gpu(conv_p, conv_l_b)) return false;
            }
            if (!push_gpu(E.c[r].P.ple_hist, ple_b)) return false;
            if (!push_gpu(E.c[r].P.R, r_b)) return false;
            if (file_idx) {
                if (!push_gpu(E.c[r].P.idx_tail, it_b)) return false;
                if (!push_gpu(E.c[r].P.idx_dead, id_b)) return false;
                if (has_tail_idx_blk) {
                    const auto& P = E.c[r].P;
                    const size_t stride_elems = (size_t)(P.idx_blocks + 1) * 128;
                    for (int sl_i = 0; sl_i < gx::tp2::kQsaSlots; ++sl_i) {
                        __half* dst = P.idx_pool + (size_t)sl_i * stride_elems +
                                      (size_t)(2 * npages) * 128;
                        if (!push_gpu(dst, 128 * sizeof(__half))) return false;
                    }
                }
            }
            flush_pin();
        }
        return src_off == state_bytes;
    }

    // §52.2 + Stage 6 Wave 6.2/6.3: Unified dual-GPU parallel single-sync frame installation
    // (partitions 16 MiB pin_buf across all kTP * kQsaSlots slices to cut 24 serial syncs -> 1;
    // when skip_spill_put=true on cold lazy-mounted paged sessions, skips K8/V8 spill unpack & T3 rewrites).
    template <typename EngineT>
    bool install_frames_chunk(EngineT& E, int p0, int nf, int32_t ntok, bool file_idx,
                              int32_t idx_nb, const uint8_t* const* frame_ptrs, int n_spill,
                              bool skip_spill_put = false) {
        const size_t max_t_chunk = (size_t)fl.frames_per_chunk * (size_t)kToksPerPage;
        const size_t row_kv = fl.row_kv;
        const size_t row_sc = fl.row_sc;
        const size_t row_sc_b = row_sc * sizeof(__half);
        const size_t k_sl_b = max_t_chunk * row_kv;
        const size_t sc_sl_b = max_t_chunk * row_sc_b;
        const size_t idx_sl_b = (size_t)fl.frames_per_chunk * fl.idx_slot_bytes;
        const size_t slot_pin_bytes = 2u * k_sl_b + 2u * sc_sl_b + idx_sl_b;
        const size_t ncs = (size_t)gx::ActiveSpec::kTP * (size_t)gx::tp2::kQsaSlots;
        if (!pin_buf.ensure(ncs * slot_pin_bytes)) return false;

        auto slice_ptrs = [&](size_t card_sl, int8_t*& kpin, int8_t*& vpin, __half*& kspin,
                              __half*& vspin, __half*& ipin) {
            uint8_t* base = pin_buf.ptr + card_sl * slot_pin_bytes;
            kpin = (int8_t*)base;
            vpin = (int8_t*)(base + k_sl_b);
            kspin = (__half*)(base + 2u * k_sl_b);
            vspin = (__half*)(base + 2u * k_sl_b + sc_sl_b);
            ipin = (__half*)(base + 2u * k_sl_b + 2u * sc_sl_b);
        };

        const int tok0 = p0 * kToksPerPage;
        const int tok1 = std::min((int)ntok, tok0 + nf * kToksPerPage);
        const int cnt = tok1 - tok0;
        int nb_copy = 0;
        if (file_idx && 2 * p0 < idx_nb) {
            nb_copy = std::min(2 * nf, idx_nb - 2 * p0);
        }

        // Pass 1 (CPU): Unpack all (r, sl_i) slices into pin_buf + copy any unpaged host-tier tail.
        for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
            const auto& P = E.c[r].P;
            const bool is_paged = (P.kv_pager.ring != nullptr);
            const size_t hst_kv_stride = (size_t)(P.kv_max - P.kv_res) * row_kv;
            const size_t hst_sc_stride = (size_t)(P.kv_max - P.kv_res) * row_sc;
            int8_t* hk_base = (int8_t*)g_kv_host[r][0];
            int8_t* hv_base = (int8_t*)g_kv_host[r][1];
            __half* hks_base = (__half*)g_kv_host[r][2];
            __half* hvs_base = (__half*)g_kv_host[r][3];
            if (!is_paged && tok1 > P.kv_res && (!hk_base || !hv_base || !hks_base || !hvs_base)) {
                return false;
            }

            for (int sl_i = 0; sl_i < gx::tp2::kQsaSlots; ++sl_i) {
                const size_t card_sl = (size_t)r * (size_t)gx::tp2::kQsaSlots + (size_t)sl_i;
                int8_t *kpin = nullptr, *vpin = nullptr;
                __half *kspin = nullptr, *vspin = nullptr, *ipin = nullptr;
                slice_ptrs(card_sl, kpin, vpin, kspin, vspin, ipin);

                for (int fi = 0; fi < nf; ++fi) {
                    const uint8_t* fbase = frame_ptrs[fi];
                    const int lt0 = fi * kToksPerPage;
                    const int avail = std::max(0, std::min(kToksPerPage, cnt - lt0));
                    const bool skip_kv_unpack = (is_paged && skip_spill_put && (p0 + fi) < n_spill);
                    if (avail > 0) {
                        if (!skip_kv_unpack) {
                            const uint8_t* kv_src = fbase + fl.kv_off + card_sl * fl.kv_slot_bytes;
                            const size_t kb = (size_t)avail * row_kv;
                            std::memcpy(kpin + (size_t)lt0 * row_kv, kv_src, kb);
                            std::memcpy(vpin + (size_t)lt0 * row_kv, kv_src + fl.kv_half_bytes, kb);
                        }

                        const uint8_t* sc_src = fbase + fl.sc_off + card_sl * fl.sc_slot_bytes;
                        const size_t sb = (size_t)avail * row_sc_b;
                        std::memcpy(kspin + (size_t)lt0 * row_sc, sc_src, sb);
                        std::memcpy(vspin + (size_t)lt0 * row_sc, sc_src + fl.sc_half_bytes, sb);
                    }
                    if (is_paged && !skip_kv_unpack && avail < kToksPerPage) {
                        const size_t pad_off = (size_t)(lt0 + avail) * row_kv;
                        const size_t pad_b = (size_t)(kToksPerPage - avail) * row_kv;
                        std::memset(kpin + pad_off, 0, pad_b);
                        std::memset(vpin + pad_off, 0, pad_b);
                    }
                    if (file_idx && 2 * fi < nb_copy) {
                        const int bn = std::min(2, nb_copy - 2 * fi);
                        const uint8_t* idx_src = fbase + fl.idx_off + card_sl * fl.idx_slot_bytes;
                        std::memcpy(ipin + (size_t)(2 * fi) * 128, idx_src,
                                    (size_t)bn * 128 * sizeof(__half));
                    }
                }

                if (!is_paged && tok1 > P.kv_res) {
                    const int h_beg = std::max(tok0, P.kv_res);
                    const int n_hs = tok1 - h_beg;
                    const int src_off = h_beg - tok0;
                    std::memcpy(hk_base + (size_t)sl_i * hst_kv_stride +
                                    (size_t)(h_beg - P.kv_res) * row_kv,
                                kpin + (size_t)src_off * row_kv, (size_t)n_hs * row_kv);
                    std::memcpy(hv_base + (size_t)sl_i * hst_kv_stride +
                                    (size_t)(h_beg - P.kv_res) * row_kv,
                                vpin + (size_t)src_off * row_kv, (size_t)n_hs * row_kv);
                    std::memcpy(hks_base + (size_t)sl_i * hst_sc_stride +
                                    (size_t)(h_beg - P.kv_res) * row_sc,
                                kspin + (size_t)src_off * row_sc, (size_t)n_hs * row_sc_b);
                    std::memcpy(hvs_base + (size_t)sl_i * hst_sc_stride +
                                    (size_t)(h_beg - P.kv_res) * row_sc,
                                vspin + (size_t)src_off * row_sc, (size_t)n_hs * row_sc_b);
                }
            }
        }

        // Pass 2 (Dual-GPU Async H2D): Enqueue all layers on both GPUs back-to-back without inner sync.
        for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
            GXH(hipSetDevice(E.c[r].dev));
            const auto& P = E.c[r].P;
            const bool is_paged = (P.kv_pager.ring != nullptr);
            const size_t idx_stride = (size_t)(P.idx_blocks + 1) * 128;

            for (int sl_i = 0; sl_i < gx::tp2::kQsaSlots; ++sl_i) {
                const size_t card_sl = (size_t)r * (size_t)gx::tp2::kQsaSlots + (size_t)sl_i;
                int8_t *kpin = nullptr, *vpin = nullptr;
                __half *kspin = nullptr, *vspin = nullptr, *ipin = nullptr;
                slice_ptrs(card_sl, kpin, vpin, kspin, vspin, ipin);

                if (!is_paged) {
                    int8_t* dk_base = P.k8 + (size_t)sl_i * P.kv_res * row_kv;
                    int8_t* dv_base = P.v8 + (size_t)sl_i * P.kv_res * row_kv;
                    __half* dks_base = P.ks + (size_t)sl_i * P.kv_res * row_sc;
                    __half* dvs_base = P.vs + (size_t)sl_i * P.kv_res * row_sc;

                    const int v_end = std::min(tok1, P.kv_res);
                    if (tok0 < v_end) {
                        const int n_vr = v_end - tok0;
                        GXH(hipMemcpyAsync(dk_base + (size_t)tok0 * row_kv, kpin,
                                           (size_t)n_vr * row_kv, hipMemcpyHostToDevice, E.st[r]));
                        GXH(hipMemcpyAsync(dv_base + (size_t)tok0 * row_kv, vpin,
                                           (size_t)n_vr * row_kv, hipMemcpyHostToDevice, E.st[r]));
                        GXH(hipMemcpyAsync(dks_base + (size_t)tok0 * row_sc, kspin,
                                           (size_t)n_vr * row_sc_b, hipMemcpyHostToDevice, E.st[r]));
                        GXH(hipMemcpyAsync(dvs_base + (size_t)tok0 * row_sc, vspin,
                                           (size_t)n_vr * row_sc_b, hipMemcpyHostToDevice, E.st[r]));
                    }
                    if (file_idx && nb_copy > 0) {
                        __half* dst_idx =
                            P.idx_pool + (size_t)sl_i * idx_stride + (size_t)p0 * 2u * 128u;
                        GXH(hipMemcpyAsync(dst_idx, ipin, (size_t)nb_copy * 128 * sizeof(__half),
                                           hipMemcpyHostToDevice, E.st[r]));
                    }
                } else {
                    const int vram_pages = P.kv_pager.vram_pages;
                    __half* dks_base = P.ks + (size_t)sl_i * (size_t)P.kv_max * row_sc;
                    __half* dvs_base = P.vs + (size_t)sl_i * (size_t)P.kv_max * row_sc;
                    if (cnt > 0) {
                        GXH(hipMemcpyAsync(dks_base + (size_t)tok0 * row_sc, kspin,
                                           (size_t)cnt * row_sc_b, hipMemcpyHostToDevice, E.st[r]));
                        GXH(hipMemcpyAsync(dvs_base + (size_t)tok0 * row_sc, vspin,
                                           (size_t)cnt * row_sc_b, hipMemcpyHostToDevice, E.st[r]));
                    }
                    if (file_idx && nb_copy > 0) {
                        __half* dst_idx =
                            P.idx_pool + (size_t)sl_i * idx_stride + (size_t)p0 * 2u * 128u;
                        GXH(hipMemcpyAsync(dst_idx, ipin, (size_t)nb_copy * 128 * sizeof(__half),
                                           hipMemcpyHostToDevice, E.st[r]));
                    }
                    const int vr_beg = std::max(p0, n_spill);
                    if (vr_beg < p0 + nf) {
                        const int n_vr_pg = (p0 + nf) - vr_beg;
                        const int fi_beg = vr_beg - p0;
                        const int slot0 = vr_beg - n_spill;
                        const size_t voff =
                            ((size_t)sl_i * (size_t)vram_pages + (size_t)slot0) * fl.kv_half_bytes;
                        GXH(hipMemcpyAsync(P.k8_pool + voff,
                                           kpin + (size_t)fi_beg * fl.kv_half_bytes,
                                           (size_t)n_vr_pg * fl.kv_half_bytes,
                                           hipMemcpyHostToDevice, E.st[r]));
                        GXH(hipMemcpyAsync(P.v8_pool + voff,
                                           vpin + (size_t)fi_beg * fl.kv_half_bytes,
                                           (size_t)n_vr_pg * fl.kv_half_bytes,
                                           hipMemcpyHostToDevice, E.st[r]));
                    }
                }
            }
        }

        // Pass 3: Single dual-GPU sync + commit spilled pages to Tier-2/3 pager if paged.
        std::vector<uint8_t> spill_buf;
        for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
            GXH(hipSetDevice(E.c[r].dev));
            GXH(hipStreamSynchronize(E.st[r]));
            const auto& P = E.c[r].P;
            const bool is_paged = (P.kv_pager.ring != nullptr);
            const int sp_end = std::min(p0 + nf, n_spill);
            if (is_paged && !skip_spill_put && p0 < sp_end) {
                if (!g_kv_pager[r]) return false;
                const int n_sp = sp_end - p0;
                const size_t pgb = g_kv_pager[r]->page_bytes;
                const size_t hpb = g_kv_pager[r]->half_page_bytes;
                spill_buf.assign((size_t)n_sp * pgb, 0u);
                for (int sl_i = 0; sl_i < gx::tp2::kQsaSlots; ++sl_i) {
                    const size_t card_sl = (size_t)r * (size_t)gx::tp2::kQsaSlots + (size_t)sl_i;
                    int8_t *kpin = nullptr, *vpin = nullptr;
                    __half *kspin = nullptr, *vspin = nullptr, *ipin = nullptr;
                    slice_ptrs(card_sl, kpin, vpin, kspin, vspin, ipin);
                    for (int k = 0; k < n_sp; ++k) {
                        uint8_t* dst = spill_buf.data() + (size_t)k * pgb;
                        std::memcpy(dst, kpin + (size_t)k * hpb, hpb);
                        std::memcpy(dst + hpb, vpin + (size_t)k * hpb, hpb);
                    }
                    if (!g_kv_pager[r]->host_put_pages_batch((uint32_t)sl_i, (uint32_t)p0,
                                                             spill_buf.data(), n_sp, true))
                        return false;
                }
            }
        }
        return true;
    }

    template <typename EngineT>
    bool save_session(EngineT& E, const std::vector<int64_t>& ids, double* ms_out = nullptr,
                      uint64_t* bytes_out = nullptr) {
        if (!ready || ids.empty()) return false;
        if (!E.c[0].P.kv_i8 || E.c[0].P.kv_i8 != kv_mode) return false;
        const int32_t ntok = (int32_t)ids.size();
        if (ntok > E.c[0].P.kv_max) return false;

        // Already stored identically? Just refresh LRU/mtime timestamp (0 B written!).
        const int existing = find_exact(ids);
        if (existing >= 0) {
            touch_slot_access(slots[(size_t)existing]);
            if (has_disk && (disk_budget_bytes > 0 || ttl_days > 0)) {
                const uint64_t lseq = acquire_slot(existing);
                (void)prune_inactive(0);
                release_slot_by_seq(lseq);
            }
            stats.last_kvdat_bytes = 0;
            if (ms_out) *ms_out = 0.0;
            if (bytes_out) *bytes_out = 0;
            return true;
        }

        const auto t0 = std::chrono::steady_clock::now();
        for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
            GXH(hipSetDevice(E.c[r].dev));
            GXH(hipDeviceSynchronize());
        }

        const bool idx_on = (E.c[0].P.idx_pool != nullptr && E.c[0].P.idx_on != 0);
        const uint32_t flags = 1u | (idx_on ? 2u : 0u) | (((uint32_t)kv_mode & 3u) << 2);
        const int32_t npages = (ntok + kToksPerPage - 1) / kToksPerPage;
        const int32_t idx_nb = idx_on ? std::min(ntok / 4 + 1, E.c[0].P.idx_blocks + 1) : 0;
        const bool has_tail_idx_blk = (idx_on && idx_nb > 2 * npages);

        // Reuse prefix frames ONLY from the active live lineage (guaranteed 100% bit-exact KV).
        int reuse_pages = 0;
        uint64_t lid = 0;
        bool is_new_lineage = true;
        if (active_lineage_id != 0 && active_flags == flags && active_valid_pages >= 8 &&
            lineage_next_frame.find(active_lineage_id) != lineage_next_frame.end()) {
            const size_t lcp = lcp_ids(active_ids, ids);
            const int full_pg = std::min(active_valid_pages, (int)(lcp / (size_t)kToksPerPage));
            if (full_pg >= 8 && full_pg <= (int)active_page_map.size() && full_pg <= npages) {
                reuse_pages = full_pg;
                lid = active_lineage_id;
                is_new_lineage = false;
            }
        }
        if (is_new_lineage) {
            lid = next_lineage_id++;
            reuse_pages = 0;
        }
        const uint32_t start_frame = is_new_lineage ? 0u : lineage_next_frame[lid];
        const int new_pages = npages - reuse_pages;

        std::vector<uint32_t> page_map((size_t)npages, 0u);
        for (int p = 0; p < reuse_pages; ++p) page_map[(size_t)p] = active_page_map[(size_t)p];
        for (int p = reuse_pages; p < npages; ++p)
            page_map[(size_t)p] = start_frame + (uint32_t)(p - reuse_pages);
        uint32_t max_frame_used = 0;
        for (uint32_t f : page_map) max_frame_used = std::max(max_frame_used, f);

        // If paged KV is active, pull GPU page_slot tables once via pinned bounce (GUARDRAILS §1.9).
        std::vector<int32_t> h_pslot[2];
        if (new_pages > 0 && E.c[0].P.kv_pager.ring != nullptr) {
            for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
                GXH(hipSetDevice(E.c[r].dev));
                const size_t n_ent =
                    (size_t)gx::tp2::kQsaSlots * (size_t)E.c[r].P.kv_pager.max_pages;
                h_pslot[r].resize(n_ent);
                const size_t tot_b = n_ent * sizeof(int32_t);
                size_t done = 0;
                while (done < tot_b) {
                    const size_t take = std::min(tot_b - done, kChunkBytes);
                    GXH(hipMemcpy(pin_buf.ptr,
                                  (const uint8_t*)E.c[r].P.kv_pager.page_slot + done, take,
                                  hipMemcpyDeviceToHost));
                    std::memcpy((uint8_t*)h_pslot[r].data() + done, pin_buf.ptr, take);
                    done += take;
                }
            }
        }

        // Build header metadata (identical format for RAM+Async-Disk and Sync Disk-Only).
        KvHeader h{};
        std::memcpy(h.magic, kKvMagic, 8);
        h.version = kFormatVersion;
        h.flags = flags;
        std::snprintf(h.pack, sizeof(h.pack), "%s", pack.c_str());
        h.ntokens = ntok;
        h.npages = npages;
        h.idx_nb = idx_nb;
        h.qsa_slots = gx::tp2::kQsaSlots;
        h.kv_mode = (uint16_t)kv_mode;
        h.tp = (uint16_t)gx::ActiveSpec::kTP;
        h.loc_kv_heads = (uint16_t)gx::tp2::kLocKvHeads;
        h.embd = (uint16_t)gx::ActiveSpec::kEmbd;
        h.frame_bytes = (uint32_t)fl.frame_bytes;
        h.gdn_layers = (uint32_t)count_gdn_layers();
        h.lineage_id = lid;
        h.max_frame_used = max_frame_used;

        uint64_t cur = kPageBytes;
        h.tokens_off = cur;
        h.tokens_bytes = (uint64_t)ntok * sizeof(int64_t);
        cur += round_up_4k(h.tokens_bytes);

        h.pagemap_off = cur;
        h.pagemap_bytes = (uint64_t)npages * sizeof(uint32_t);
        cur += round_up_4k(h.pagemap_bytes);

        h.state_off = cur;
        h.state_bytes = (uint64_t)gx::ActiveSpec::kTP *
                        (uint64_t)per_card_state_bytes(idx_on, has_tail_idx_blk);
        cur += round_up_4k(h.state_bytes);

        h.token_hash = fnv1a_64(ids.data(), (size_t)h.tokens_bytes);
        h.last_used_ns = now_ns();
        h.header_hash = compute_header_hash(h);

        // Stage 6 Wave 6.5: Lazy pre-save auto-pruning (TTL first, then oldest inactive until within budget).
        if (has_disk) {
            const uint64_t est_new_bytes = cur + (uint64_t)new_pages * (uint64_t)fl.frame_bytes;
            (void)prune_inactive(est_new_bytes);
        }

        const uint64_t seq_id = next_seq++;
        char fname[96];
        std::snprintf(fname, sizeof(fname), "sess_%016llx_%d_%llu.gxkv",
                      (unsigned long long)h.token_hash, (int)ntok, (unsigned long long)seq_id);
        const std::string final_path = has_disk ? (dir + "/" + fname) : std::string();
        const std::string kpath = has_disk ? kvdat_path(lid) : std::string();

        uint64_t kvdat_written_now = 0;
        std::shared_ptr<AlignedBlock> state_blk;
        bool queued_async = false;
        bool has_disk_file = false;

        if (ram_budget_bytes > 0) {
            // §52.2 RAM-Hot Path (ephemeral RAM-only OR hybrid RAM-hot + async NVMe writer).
            std::vector<std::shared_ptr<AlignedBlock>> new_blocks;
            std::vector<uint32_t> new_counts;
            for (int p0 = reuse_pages; p0 < npages; p0 += fl.frames_per_chunk) {
                const int nf = std::min(fl.frames_per_chunk, npages - p0);
                auto blk = AlignedBlock::alloc((size_t)nf * fl.frame_bytes);
                if (!blk) return false;
                if (!extract_frames_chunk(E, h_pslot, p0, nf, ntok, idx_on, idx_nb, blk->ptr))
                    return false;
                kvdat_written_now += blk->bytes;
                new_blocks.push_back(std::move(blk));
                new_counts.push_back((uint32_t)nf);
            }
            if (!extract_state_to_block(E, idx_on, has_tail_idx_blk, npages, state_blk))
                return false;

            // Attach new immutable frame blocks to RamLineage[lid].
            if (!new_blocks.empty()) {
                auto& rl = ram_lineages[lid];
                const uint32_t need_frames = start_frame + (uint32_t)new_pages;
                if (rl.frames.size() < need_frames) rl.frames.resize(need_frames);
                uint32_t f_cur = start_frame;
                for (size_t bi = 0; bi < new_blocks.size(); ++bi) {
                    const auto& blk = new_blocks[bi];
                    const uint32_t nf = new_counts[bi];
                    for (uint32_t fi = 0; fi < nf; ++fi) {
                        rl.frames[(size_t)(f_cur + fi)] =
                            RamFrameRef{blk, (size_t)fi * fl.frame_bytes};
                    }
                    rl.owned_blocks.push_back(blk);
                    rl.bytes += blk->bytes;
                    ram_used_bytes += blk->bytes;
                    f_cur += nf;
                }
            }
            ram_used_bytes += state_blk->bytes;

            // Enqueue immutable job on dedicated background writer thread when --kv-cache-dir is set.
            if (has_disk && disk_io_err.load(std::memory_order_acquire) == 0) {
                DiskWriteJob job;
                job.seq_id = seq_id;
                job.hdr = h;
                job.final_path = final_path;
                job.kpath = kpath;
                job.lineage_id = lid;
                job.is_new_lineage = is_new_lineage;
                job.start_frame = start_frame;
                job.meta_bytes = cur;
                job.ids = ids;
                job.page_map = page_map;
                job.new_frame_blocks = std::move(new_blocks);
                job.new_frame_counts = std::move(new_counts);
                job.state_block = state_blk;
                {
                    std::lock_guard<std::mutex> lk(writer_mu);
                    write_q.push_back(std::move(job));
                }
                writer_cv.notify_one();
                queued_async = true;
                has_disk_file = true;
            }
        } else {
            // Legacy Synchronous Disk-Only Path (ram_budget_bytes == 0: 16 MiB bounded RAM).
            if (new_pages > 0) {
                int kfd = -1;
                bool kdirect = false;
                const int oflags = is_new_lineage ? (O_CREAT | O_EXCL | O_RDWR) : O_RDWR;
                if (!open_file_direct(kpath, oflags, 0644, kfd, kdirect)) return false;
                stats.direct_io = kdirect;
                auto abort_kdat = [&]() -> bool {
                    if (kfd >= 0) ::close(kfd);
                    if (is_new_lineage) ::unlink(kpath.c_str());
                    return false;
                };
                for (int p0 = reuse_pages; p0 < npages; p0 += fl.frames_per_chunk) {
                    const int nf = std::min(fl.frames_per_chunk, npages - p0);
                    const size_t wr_bytes = (size_t)nf * fl.frame_bytes;
                    if (!extract_frames_chunk(E, h_pslot, p0, nf, ntok, idx_on, idx_nb, io_buf.ptr))
                        return abort_kdat();
                    const uint64_t foff =
                        (uint64_t)(start_frame + (uint32_t)(p0 - reuse_pages)) *
                        (uint64_t)fl.frame_bytes;
                    bool w_ok = false;
#if !defined(__HIP_DEVICE_COMPILE__) && defined(__linux__)
                    if (kvdat_uring_enabled()) {
                        w_ok = main_uring.write_all(kfd, io_buf.ptr, wr_bytes, foff, kdirect);
                        if (w_ok && main_uring.active()) {
                            stats.uring_bulk_writes++;
                            stats.uring_sqpoll = main_uring.sqpoll_active();
                        }
                    } else {
                        w_ok = pwrite_all(kfd, io_buf.ptr, wr_bytes, foff);
                    }
#else
                    w_ok = pwrite_all(kfd, io_buf.ptr, wr_bytes, foff);
#endif
                    if (!w_ok) return abort_kdat();
                    kvdat_written_now += wr_bytes;
                }
                if (::fsync(kfd) != 0) return abort_kdat();
                ::close(kfd);
                kfd = -1;
            }

            const std::string tmp_path = final_path + ".tmp";
            int fd = -1;
            bool direct = false;
            if (!open_file_direct(tmp_path, O_CREAT | O_TRUNC | O_WRONLY, 0644, fd, direct)) {
                if (is_new_lineage) ::unlink(kpath.c_str());
                return false;
            }
            stats.direct_io = direct;

            auto abort_tmp = [&]() -> bool {
                if (fd >= 0) ::close(fd);
                ::unlink(tmp_path.c_str());
                if (is_new_lineage) ::unlink(kpath.c_str());
                return false;
            };

            std::memset(io_buf.ptr, 0, kPageBytes);
            std::memcpy(io_buf.ptr, &h, sizeof(KvHeader));
            if (!pwrite_all(fd, io_buf.ptr, kPageBytes, 0)) return abort_tmp();

            auto write_host_padded = [&](const void* src, uint64_t nbytes,
                                         uint64_t base_off) -> bool {
                uint64_t off = base_off;
                size_t pos = 0;
                while (pos < (size_t)nbytes) {
                    const size_t take = std::min((size_t)nbytes - pos, kChunkBytes);
                    const size_t wr = (size_t)round_up_4k(take);
                    if (wr > take) std::memset(io_buf.ptr + take, 0, wr - take);
                    std::memcpy(io_buf.ptr, (const uint8_t*)src + pos, take);
                    if (!pwrite_all(fd, io_buf.ptr, wr, off)) return false;
                    off += wr;
                    pos += take;
                }
                return true;
            };
            if (!write_host_padded(ids.data(), h.tokens_bytes, h.tokens_off)) return abort_tmp();
            if (!write_host_padded(page_map.data(), h.pagemap_bytes, h.pagemap_off))
                return abort_tmp();

            {
                uint64_t off = h.state_off;
                std::vector<uint8_t> tail;
                const size_t ssm_l_b = (size_t)gx::tp2::kLocVHeads * 128 * 128 * sizeof(float);
                const size_t conv_l_b = (size_t)gx::tp2::kGdnQkvLoc * 4 * sizeof(float);
                const size_t ple_b = (size_t)kD * gx::tp2::kPleHist * sizeof(float);
                const size_t r_b = (size_t)kD * sizeof(float);
                const size_t it_b = (size_t)gx::tp2::kQsaSlots * 3 * 128 * sizeof(float);
                const size_t id_b = (size_t)gx::tp2::kQsaSlots * 128 * sizeof(float);
                for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
                    const int dev = E.c[r].dev;
                    for (int L = 0; L < gx::tp2::kLayers; ++L) {
                        if ((L % 4) == 3) continue;
                        const float* ssm_p =
                            E.c[r].ssm_base + (size_t)L * gx::tp2::kLocVHeads * 128 * 128;
                        if (!write_gpu_stream(fd, dev, ssm_p, ssm_l_b, off, tail))
                            return abort_tmp();
                    }
                    for (int L = 0; L < gx::tp2::kLayers; ++L) {
                        if ((L % 4) == 3) continue;
                        const float* conv_p =
                            E.c[r].conv_base + (size_t)L * gx::tp2::kGdnQkvLoc * 4;
                        if (!write_gpu_stream(fd, dev, conv_p, conv_l_b, off, tail))
                            return abort_tmp();
                    }
                    if (!write_gpu_stream(fd, dev, E.c[r].P.ple_hist, ple_b, off, tail))
                        return abort_tmp();
                    if (!write_gpu_stream(fd, dev, E.c[r].P.R, r_b, off, tail)) return abort_tmp();
                    if (idx_on) {
                        if (!write_gpu_stream(fd, dev, E.c[r].P.idx_tail, it_b, off, tail))
                            return abort_tmp();
                        if (!write_gpu_stream(fd, dev, E.c[r].P.idx_dead, id_b, off, tail))
                            return abort_tmp();
                        if (has_tail_idx_blk) {
                            const auto& P = E.c[r].P;
                            const size_t stride_elems = (size_t)(P.idx_blocks + 1) * 128;
                            for (int sl = 0; sl < gx::tp2::kQsaSlots; ++sl) {
                                const __half* src = P.idx_pool + (size_t)sl * stride_elems +
                                                    (size_t)(2 * npages) * 128;
                                if (!write_gpu_stream(fd, dev, src, 128 * sizeof(__half), off, tail))
                                    return abort_tmp();
                            }
                        }
                    }
                }
                if (!flush_tail_4k(fd, off, tail)) return abort_tmp();
            }

            if (::fsync(fd) != 0) return abort_tmp();
            ::close(fd);
            fd = -1;
            if (::rename(tmp_path.c_str(), final_path.c_str()) != 0) {
                ::unlink(tmp_path.c_str());
                if (is_new_lineage) ::unlink(kpath.c_str());
                return false;
            }
            has_disk_file = true;
        }

        // Commit lineage frame cursor, update active live lineage & register new slot.
        lineage_next_frame[lid] = start_frame + (uint32_t)new_pages;
        active_lineage_id = lid;
        active_flags = flags;
        active_valid_pages = ntok / kToksPerPage;
        active_ids = ids;
        active_page_map = page_map;

        SessionSlot sl;
        sl.path = final_path;
        sl.ntokens = ntok;
        sl.npages = npages;
        sl.idx_nb = idx_nb;
        sl.flags = flags;
        sl.lineage_id = lid;
        sl.token_hash = h.token_hash;
        sl.last_used_ns = h.last_used_ns;
        sl.last_access_sec = now_epoch_sec();
        sl.in_use = 0;
        sl.meta_bytes = has_disk ? cur : 0ULL;
        sl.seq_id = seq_id;
        sl.has_disk_file = has_disk_file;
        sl.disk_queued = queued_async;
        sl.ids = ids;
        sl.page_map = std::move(page_map);
        sl.ram_state = std::move(state_blk);
        slots.push_back(std::move(sl));
        int prot_idx = (int)slots.size() - 1;

        // Enforce RAM byte budget first (demoting oldest RAM entries cleanly after flush_sync).
        if (ram_budget_bytes > 0) enforce_ram_budget(prot_idx);

        // Enforce LRU max_slots (inactive slots only; skipped on disk when budget=0 && ttl=0).
        const bool prune_enabled = !has_disk || (disk_budget_bytes > 0 || ttl_days > 0);
        while (prune_enabled && (int)slots.size() > max_slots) {
            int evict = -1;
            uint64_t oldest_anc = UINT64_MAX;
            for (int i = 0; i < (int)slots.size(); ++i) {
                if (i == prot_idx || is_slot_in_use((size_t)i)) continue;
                const auto& s = slots[(size_t)i];
                if (s.ntokens < ntok &&
                    std::memcmp(s.ids.data(), ids.data(), (size_t)s.ntokens * sizeof(int64_t)) == 0 &&
                    s.last_used_ns < oldest_anc) {
                    oldest_anc = s.last_used_ns;
                    evict = i;
                }
            }
            if (evict < 0) {
                int64_t oldest_sec = INT64_MAX;
                uint64_t oldest_ns = UINT64_MAX;
                for (int i = 0; i < (int)slots.size(); ++i) {
                    if (i == prot_idx || is_slot_in_use((size_t)i)) continue;
                    const auto& s = slots[(size_t)i];
                    if (s.last_access_sec < oldest_sec ||
                        (s.last_access_sec == oldest_sec && s.last_used_ns < oldest_ns)) {
                        oldest_sec = s.last_access_sec;
                        oldest_ns = s.last_used_ns;
                        evict = i;
                    }
                }
            }
            if (evict < 0) break;
            uint64_t freed = 0;
            evict_slot_at((size_t)evict, &freed);
            if (has_disk) {
                stats.pruned_sessions++;
                stats.pruned_bytes += freed;
            }
            if (evict < prot_idx) --prot_idx;
        }

        const double ms = std::chrono::duration<double, std::milli>(
                              std::chrono::steady_clock::now() - t0)
                              .count();
        stats.saves++;
        if (has_disk) {
            stats.kvdat_bytes_written += kvdat_written_now;
            stats.meta_bytes_written += cur;
        }
        stats.pages_written += (uint64_t)new_pages;
        stats.pages_reused += (uint64_t)reuse_pages;
        stats.last_kvdat_bytes = has_disk ? kvdat_written_now : 0ULL;
        stats.last_save_ms = ms;
        if (ms_out) *ms_out = ms;
        if (bytes_out) *bytes_out = kvdat_written_now + (has_disk ? cur : (uint64_t)h.state_bytes);
        return true;
    }

    template <typename EngineT>
    bool load_session(EngineT& E, int slot_idx, double* ms_out = nullptr,
                      uint64_t* bytes_out = nullptr) {
        if (!ready || slot_idx < 0 || slot_idx >= (int)slots.size()) return false;
        if (!E.c[0].P.kv_i8 || E.c[0].P.kv_i8 != kv_mode) return false;
        SessionSlot& sl = slots[(size_t)slot_idx];
        if (sl.ntokens > E.c[0].P.kv_max) return false;

        const bool file_idx = (sl.flags & 2u) != 0;
        const bool eng_idx = (E.c[0].P.idx_pool != nullptr && E.c[0].P.idx_on != 0);
        if (file_idx != eng_idx) return false;

        const auto t0 = std::chrono::steady_clock::now();
        const bool is_paged = (E.c[0].P.kv_pager.ring != nullptr);
        const int vram_pages = is_paged ? E.c[0].P.kv_pager.vram_pages : 0;
        const bool spilled = is_paged && (sl.npages > vram_pages);
        const int n_spill = spilled ? (sl.npages - vram_pages) : 0;

        for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
            GXH(hipSetDevice(E.c[r].dev));
            GXH(hipDeviceSynchronize());
        }

        // Prepare paged Tier-1/Tier-2/Tier-3 tables cleanly BEFORE restoring frames.
        auto prepare_pager = [&]() -> bool {
            lazy_mounted_lineage_id = 0;
            if (!is_paged) return true;
            for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
                if (!g_kv_pager[r]) return false;
                g_kv_pager[r]->reset_device_tables(/*clear_stats=*/false);
                E.c[r].P.kv_pager_unspilled = 0;
                if (spilled) {
                    g_kv_pager[r]->mark_identity_broken();
                    g_kv_pager[r]->spilled_after_rewind.store(true, std::memory_order_release);
                }
            }
            return true;
        };
        auto finalize_pager = [&]() -> bool {
            if (!is_paged) return true;
            for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
                if (!g_kv_pager[r]) return false;
                if (!spilled) {
                    if (!g_kv_pager[r]->host_bind_identity_prefix(sl.ntokens, pin_buf.ptr,
                                                                  pin_buf.cap))
                        return false;
                } else {
                    if (!g_kv_pager[r]->host_bind_spilled_tail(n_spill, sl.npages, sl.ntokens,
                                                               pin_buf.ptr, pin_buf.cap))
                        return false;
                }
            }
            return true;
        };

        const bool ram_hit = (ram_budget_bytes > 0) && slot_is_ram_hot(sl);
        uint64_t total_loaded_bytes = 0;

        if (ram_hit) {
            // §52.2 Fast Switch Path: 100% RAM-hot PCIe H2D restore (0 disk reads!).
            const bool has_tail_idx_blk = (file_idx && sl.idx_nb > 2 * sl.npages);
            const size_t state_bytes =
                (size_t)gx::ActiveSpec::kTP * per_card_state_bytes(file_idx, has_tail_idx_blk);
            if (!sl.ram_state || sl.ram_state->valid_bytes < state_bytes) return false;
            if (!prepare_pager()) return false;
            if (!install_state_from_buf(E, sl.ram_state->ptr, state_bytes, file_idx,
                                        has_tail_idx_blk, sl.npages))
                return false;

            const auto& rf = ram_lineages[sl.lineage_id].frames;
            std::vector<const uint8_t*> fptrs((size_t)fl.frames_per_chunk);
            for (int p0 = 0; p0 < sl.npages; p0 += fl.frames_per_chunk) {
                const int nf = std::min(fl.frames_per_chunk, sl.npages - p0);
                for (int fi = 0; fi < nf; ++fi) {
                    const uint32_t f = sl.page_map[(size_t)(p0 + fi)];
                    if ((size_t)f >= rf.size() || !rf[(size_t)f].blk) return false;
                    fptrs[(size_t)fi] = rf[(size_t)f].blk->ptr + rf[(size_t)f].off;
                }
                if (!install_frames_chunk(E, p0, nf, sl.ntokens, file_idx, sl.idx_nb, fptrs.data(),
                                          n_spill))
                    return false;
            }
            if (!finalize_pager()) return false;
            total_loaded_bytes =
                (uint64_t)state_bytes + (uint64_t)sl.npages * (uint64_t)fl.frame_bytes;
            stats.ram_hits++;
            stats.last_load_from_ram = true;
        } else {
            // NVMe-Cold Disk Fallback Path.
            if (!has_disk || !sl.has_disk_file || sl.path.empty()) return false;
            if (has_pending_disk_jobs()) flush_sync();

            int fd = -1;
            int kfd = -1;
            bool direct = false, kdirect = false;
            if (!open_file_direct(sl.path, O_RDONLY, 0, fd, direct)) return false;
            stats.direct_io = direct;

            auto fail = [&]() -> bool {
                if (is_paged) {
                    for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
                        if (g_kv_pager[r]) g_kv_pager[r]->detach_lazy_kvdat();
                    }
                }
                if (kfd >= 0) ::close(kfd);
                if (fd >= 0) ::close(fd);
                gc_ram_lineage(sl.lineage_id);
                return false;
            };

            KvHeader h{};
            if (!pread_all(fd, io_buf.ptr, kPageBytes, 0)) return fail();
            std::memcpy(&h, io_buf.ptr, sizeof(KvHeader));
            if (std::memcmp(h.magic, kKvMagic, 8) != 0 || h.version != kFormatVersion ||
                compute_header_hash(h) != h.header_hash || h.ntokens != sl.ntokens ||
                h.npages != sl.npages || h.lineage_id != sl.lineage_id ||
                h.token_hash != sl.token_hash ||
                !pack_matches(h.pack, pack) ||
                h.kv_mode != (uint16_t)kv_mode || h.tp != (uint16_t)gx::ActiveSpec::kTP ||
                h.loc_kv_heads != (uint16_t)gx::tp2::kLocKvHeads ||
                h.embd != (uint16_t)gx::ActiveSpec::kEmbd ||
                h.frame_bytes != (uint32_t)fl.frame_bytes)
                return fail();

            const bool h_idx = (h.flags & 2u) != 0;
            if (h_idx != eng_idx) return fail();
            const bool has_tail_idx_blk = (h_idx && h.idx_nb > 2 * h.npages);
            sl.idx_nb = h.idx_nb;

            if (!open_file_direct(kvdat_path(h.lineage_id), O_RDONLY, 0, kfd, kdirect))
                return fail();
            if (!prepare_pager()) return fail();

            // Decide whether to warm the RAM cache from this disk load.
            const uint64_t approx_ram =
                round_up_4k(h.state_bytes) + (uint64_t)h.npages * (uint64_t)fl.frame_bytes;
            const bool warm_ram = (ram_budget_bytes > 0) && (approx_ram <= ram_budget_bytes);

            // Stage 6 Wave 6.3 (HKV): Lazy on-demand cold-session open for spilled paged sessions.
            // Mounts immutable .kvdat directly on each CardPager for [0..n_spill) so cold restore incurs
            // 0 B Tier-3 scratch rewrites and 0 B permanent host RAM while preserving DIFF == 0.
            bool lazy_ok = false;
            if (is_paged && n_spill > 0 && !warm_ram && lazy_open_enabled() &&
                g_kv_pager[0] && !g_kv_pager[0]->dram_only) {
                lazy_ok = true;
                const std::string kp = kvdat_path(h.lineage_id);
                for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
                    if (!g_kv_pager[r] ||
                        !g_kv_pager[r]->attach_lazy_kvdat(
                            kp, sl.page_map.data(), n_spill, fl.frame_bytes, fl.kv_off,
                            fl.kv_slot_bytes, fl.kv_half_bytes, (int)gx::tp2::kQsaSlots)) {
                        lazy_ok = false;
                        break;
                    }
                }
                if (!lazy_ok) {
                    if (!prepare_pager()) return fail();
                }
            }

            std::shared_ptr<AlignedBlock> loaded_state_blk;
            if (warm_ram) {
                loaded_state_blk = AlignedBlock::alloc((size_t)h.state_bytes);
                if (loaded_state_blk &&
                    pread_all(fd, loaded_state_blk->ptr, loaded_state_blk->bytes, h.state_off)) {
                    if (!install_state_from_buf(E, loaded_state_blk->ptr, (size_t)h.state_bytes,
                                                h_idx, has_tail_idx_blk, h.npages))
                        return fail();
                } else {
                    return fail();
                }
            } else {
                uint64_t off = h.state_off;
                std::vector<uint8_t> carry;
                const size_t ssm_l_b = (size_t)gx::tp2::kLocVHeads * 128 * 128 * sizeof(float);
                const size_t conv_l_b = (size_t)gx::tp2::kGdnQkvLoc * 4 * sizeof(float);
                const size_t ple_b = (size_t)kD * gx::tp2::kPleHist * sizeof(float);
                const size_t r_b = (size_t)kD * sizeof(float);
                const size_t it_b = (size_t)gx::tp2::kQsaSlots * 3 * 128 * sizeof(float);
                const size_t id_b = (size_t)gx::tp2::kQsaSlots * 128 * sizeof(float);
                for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
                    const int dev = E.c[r].dev;
                    for (int L = 0; L < gx::tp2::kLayers; ++L) {
                        if ((L % 4) == 3) continue;
                        float* ssm_p =
                            E.c[r].ssm_base + (size_t)L * gx::tp2::kLocVHeads * 128 * 128;
                        if (!read_gpu_stream(fd, dev, ssm_p, ssm_l_b, off, carry)) return fail();
                    }
                    for (int L = 0; L < gx::tp2::kLayers; ++L) {
                        if ((L % 4) == 3) continue;
                        float* conv_p = E.c[r].conv_base + (size_t)L * gx::tp2::kGdnQkvLoc * 4;
                        if (!read_gpu_stream(fd, dev, conv_p, conv_l_b, off, carry)) return fail();
                    }
                    if (!read_gpu_stream(fd, dev, E.c[r].P.ple_hist, ple_b, off, carry))
                        return fail();
                    if (!read_gpu_stream(fd, dev, E.c[r].P.R, r_b, off, carry)) return fail();
                    if (h_idx) {
                        if (!read_gpu_stream(fd, dev, E.c[r].P.idx_tail, it_b, off, carry))
                            return fail();
                        if (!read_gpu_stream(fd, dev, E.c[r].P.idx_dead, id_b, off, carry))
                            return fail();
                        if (has_tail_idx_blk) {
                            const auto& P = E.c[r].P;
                            const size_t stride_elems = (size_t)(P.idx_blocks + 1) * 128;
                            for (int sl_i = 0; sl_i < gx::tp2::kQsaSlots; ++sl_i) {
                                __half* dst = P.idx_pool + (size_t)sl_i * stride_elems +
                                              (size_t)(2 * h.npages) * 128;
                                if (!read_gpu_stream(fd, dev, dst, 128 * sizeof(__half), off, carry))
                                    return fail();
                            }
                        }
                    }
                }
            }
            ::close(fd);
            fd = -1;

            std::vector<const uint8_t*> fptrs((size_t)fl.frames_per_chunk);
            int p0 = 0;
            while (p0 < h.npages) {
                const uint32_t f0 = sl.page_map[(size_t)p0];
                int nf = 1;
                while (p0 + nf < h.npages && nf < fl.frames_per_chunk &&
                       sl.page_map[(size_t)(p0 + nf)] == f0 + (uint32_t)nf) {
                    ++nf;
                }
                const size_t rd_bytes = (size_t)nf * fl.frame_bytes;
                const uint64_t foff = (uint64_t)f0 * (uint64_t)fl.frame_bytes;
                uint8_t* chunk_base = io_buf.ptr;
                std::shared_ptr<AlignedBlock> chunk_blk;
                if (warm_ram) {
                    chunk_blk = AlignedBlock::alloc(rd_bytes);
                    if (chunk_blk) chunk_base = chunk_blk->ptr;
                }
                bool r_ok = false;
#if !defined(__HIP_DEVICE_COMPILE__) && defined(__linux__)
                if (kvdat_uring_enabled()) {
                    r_ok = main_uring.read_all(kfd, chunk_base, rd_bytes, foff, kdirect);
                    if (r_ok && main_uring.active()) {
                        stats.uring_bulk_reads++;
                        stats.uring_sqpoll = main_uring.sqpoll_active();
                    }
                } else {
                    r_ok = pread_all(kfd, chunk_base, rd_bytes, foff);
                }
#else
                r_ok = pread_all(kfd, chunk_base, rd_bytes, foff);
#endif
                if (!r_ok) return fail();
                for (int fi = 0; fi < nf; ++fi)
                    fptrs[(size_t)fi] = chunk_base + (size_t)fi * fl.frame_bytes;
                if (!install_frames_chunk(E, p0, nf, h.ntokens, h_idx, h.idx_nb, fptrs.data(),
                                          n_spill, /*skip_spill_put=*/lazy_ok))
                    return fail();
                if (chunk_blk) {
                    auto& rl = ram_lineages[sl.lineage_id];
                    const uint32_t need_f = f0 + (uint32_t)nf;
                    if (rl.frames.size() < need_f) rl.frames.resize(need_f);
                    bool any_new = false;
                    for (int fi = 0; fi < nf; ++fi) {
                        if (!rl.frames[(size_t)(f0 + (uint32_t)fi)].blk) {
                            rl.frames[(size_t)(f0 + (uint32_t)fi)] =
                                RamFrameRef{chunk_blk, (size_t)fi * fl.frame_bytes};
                            any_new = true;
                        }
                    }
                    if (any_new) {
                        rl.owned_blocks.push_back(chunk_blk);
                        rl.bytes += chunk_blk->bytes;
                        ram_used_bytes += chunk_blk->bytes;
                    }
                }
                p0 += nf;
            }
            ::close(kfd);
            kfd = -1;
            if (!finalize_pager()) return false;
            if (lazy_ok) {
                lazy_mounted_lineage_id = sl.lineage_id;
                stats.lazy_cold_opens++;
            }

            if (loaded_state_blk && !sl.ram_state) {
                ram_used_bytes += loaded_state_blk->bytes;
                sl.ram_state = std::move(loaded_state_blk);
                int prot_idx = slot_idx;
                enforce_ram_budget(prot_idx);
            }
            total_loaded_bytes = sl.meta_bytes + (uint64_t)h.npages * (uint64_t)fl.frame_bytes;
            stats.disk_hits++;
            stats.disk_reads++;
            stats.last_load_from_ram = false;
        }

        for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
            GXH(hipSetDevice(E.c[r].dev));
            if (E.c[r].P.idx_nsel) {
                GXH(hipMemset(E.c[r].P.idx_nsel, 0, (size_t)gx::tp2::kQsaSlots * sizeof(int)));
            }
            GXH(hipDeviceSynchronize());
        }
        E.hist = sl.ids;
        set_pos(E, sl.ntokens);
        touch_slot_access(sl);
        active_lineage_id = sl.lineage_id;
        active_flags = sl.flags;
        active_valid_pages = sl.ntokens / kToksPerPage;
        active_ids = sl.ids;
        active_page_map = sl.page_map;

        const double ms = std::chrono::duration<double, std::milli>(
                              std::chrono::steady_clock::now() - t0)
                              .count();
        stats.loads++;
        stats.last_load_ms = ms;
        if (ms_out) *ms_out = ms;
        if (bytes_out) *bytes_out = total_loaded_bytes;
        return true;
    }
};

}  // namespace gxnvme
