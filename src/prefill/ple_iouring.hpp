// plans/ple_iouring.hpp — Phase 5A.3/5B.1 Zero-Dependency Linux io_uring Async PLE Reader
//
// Replaces synchronous 16-thread mmap page-fault reads (which serialize on mmap_lock and stall
// 4K prefill 2948 -> 101 tok/s on cold 28.8 GB PLE pages) with persistent multi-ring io_uring
// batched IORING_OP_READ (default 4 rings x QD=128 = 512 concurrent NVMe reads in flight) with
// zero liburing link dependency (pure Linux <linux/io_uring.h> syscalls) and automatic fallback
// to pread if io_uring_setup is unavailable.
//
// Strictly opt-in via GX_PF_PLE_IOURING (0 = default OFF, >=1 = ON; value > 1 sets ring count,
// default 4 rings; GX_PF_PLE_QD overrides queue depth per ring, default 128, max 256).
// Bit-exact against mmap/pread: reads the exact same row bytes and runs identical dequant_row.
#pragma once

#if !defined(__HIP_DEVICE_COMPILE__) && defined(__linux__)

#include <linux/io_uring.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <unistd.h>
#include <algorithm>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <vector>

namespace gx {
namespace ple_uring {

static inline int ple_iouring_mode(int default_mode = 0) {
    static const char* e = std::getenv("GX_PF_PLE_IOURING");
    return e ? std::atoi(e) : default_mode;
}

static inline int ple_iouring_qd() {
    static int v = []() {
        const char* e = std::getenv("GX_PF_PLE_QD");
        int q = e ? std::atoi(e) : 128;
        if (q < 16) q = 16;
        if (q > 256) q = 256;
        // Round up to power of two
        int p = 16;
        while (p < q && p < 256) p <<= 1;
        return p;
    }();
    return v;
}

struct Ring {
    Ring() = default;
    Ring(const Ring&) = delete;
    Ring& operator=(const Ring&) = delete;
    Ring(Ring&&) = delete;
    Ring& operator=(Ring&&) = delete;

    int fd = -1;
    void* sq_ptr = nullptr;
    void* cq_ptr = nullptr;
    size_t sring_sz = 0;
    size_t cring_sz = 0;
    bool single_mmap = false;
    struct io_uring_sqe* sqes = nullptr;
    size_t sqes_sz = 0;
    uint32_t* sq_head = nullptr;
    uint32_t* sq_tail = nullptr;
    uint32_t sq_mask = 0;
    uint32_t sq_entries = 0;
    uint32_t* sq_array = nullptr;
    uint32_t* cq_head = nullptr;
    uint32_t* cq_tail = nullptr;
    uint32_t cq_mask = 0;
    struct io_uring_cqe* cqes = nullptr;
    int qd = 0;
    std::vector<uint8_t> buf;
    bool init_tried = false;
    bool ok = false;

    bool init(int want_qd, size_t row_bytes) {
        if (init_tried) return ok;
        init_tried = true;
        struct io_uring_params p;
        std::memset(&p, 0, sizeof(p));
        int rfd = (int)syscall(__NR_io_uring_setup, (unsigned)want_qd, &p);
        if (rfd < 0) {
            ok = false;
            return false;
        }
        size_t ssz = (size_t)p.sq_off.array + (size_t)p.sq_entries * sizeof(uint32_t);
        size_t csz = (size_t)p.cq_off.cqes  + (size_t)p.cq_entries * sizeof(struct io_uring_cqe);
        bool smap = (p.features & IORING_FEAT_SINGLE_MMAP) != 0;
        if (smap) {
            if (csz > ssz) ssz = csz;
            csz = ssz;
        }
        void* sp = mmap(nullptr, ssz, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE,
                        rfd, IORING_OFF_SQ_RING);
        if (sp == MAP_FAILED) {
            close(rfd);
            ok = false;
            return false;
        }
        void* cp = smap ? sp
                        : mmap(nullptr, csz, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE,
                               rfd, IORING_OFF_CQ_RING);
        if (cp == MAP_FAILED) {
            munmap(sp, ssz);
            close(rfd);
            ok = false;
            return false;
        }
        size_t qsz = (size_t)p.sq_entries * sizeof(struct io_uring_sqe);
        void* ep = mmap(nullptr, qsz, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE,
                        rfd, IORING_OFF_SQES);
        if (ep == MAP_FAILED) {
            if (!smap) munmap(cp, csz);
            munmap(sp, ssz);
            close(rfd);
            ok = false;
            return false;
        }
        fd = rfd;
        sq_ptr = sp;
        cq_ptr = cp;
        sring_sz = ssz;
        cring_sz = csz;
        single_mmap = smap;
        sqes = (struct io_uring_sqe*)ep;
        sqes_sz = qsz;
        sq_head = (uint32_t*)((char*)sp + p.sq_off.head);
        sq_tail = (uint32_t*)((char*)sp + p.sq_off.tail);
        sq_mask = *(uint32_t*)((char*)sp + p.sq_off.ring_mask);
        sq_entries = p.sq_entries;
        sq_array = (uint32_t*)((char*)sp + p.sq_off.array);
        cq_head = (uint32_t*)((char*)cp + p.cq_off.head);
        cq_tail = (uint32_t*)((char*)cp + p.cq_off.tail);
        cq_mask = *(uint32_t*)((char*)cp + p.cq_off.ring_mask);
        cqes = (struct io_uring_cqe*)((char*)cp + p.cq_off.cqes);
        qd = std::min<int>(want_qd, (int)p.sq_entries);
        buf.resize((size_t)qd * row_bytes);
        ok = true;
        return true;
    }

    ~Ring() {
        if (sqes) munmap(sqes, sqes_sz);
        if (cq_ptr && !single_mmap) munmap(cq_ptr, cring_sz);
        if (sq_ptr) munmap(sq_ptr, sring_sz);
        if (fd >= 0) close(fd);
    }

    template <typename Fn>
    bool read_range(int ple_fd, uint64_t ple_off, size_t row_bytes,
                    const int64_t* urow, int u0, int u1, Fn&& on_row) {
        if (!ok) return false;
        if (u0 >= u1) return true;
        if (buf.size() < (size_t)qd * row_bytes) buf.resize((size_t)qd * row_bytes);

        std::vector<int> free_slots((size_t)qd);
        std::vector<int> slot_u((size_t)qd, -1);
        for (int i = 0; i < qd; ++i) free_slots[(size_t)i] = qd - 1 - i;
        int free_top = qd;
        int next_u = u0;
        int inflight = 0;
        const int batch_reap = std::max(1, qd / 4);

        while (next_u < u1 || inflight > 0) {
            uint32_t tail = *sq_tail;
            uint32_t head = __atomic_load_n(sq_head, __ATOMIC_ACQUIRE);
            uint32_t sq_space = sq_entries - (tail - head);
            uint32_t queued = 0;

            while (next_u < u1 && free_top > 0 && queued < sq_space) {
                const int s = free_slots[(size_t)(--free_top)];
                slot_u[(size_t)s] = next_u;
                const uint32_t idx = tail & sq_mask;
                struct io_uring_sqe& sqe = sqes[idx];
                std::memset(&sqe, 0, sizeof(sqe));
                sqe.opcode    = IORING_OP_READ;
                sqe.fd        = ple_fd;
                sqe.off       = ple_off + (uint64_t)urow[next_u] * (uint64_t)row_bytes;
                sqe.addr      = (uint64_t)(buf.data() + (size_t)s * row_bytes);
                sqe.len       = (uint32_t)row_bytes;
                sqe.user_data = (uint64_t)s;
                sq_array[idx] = idx;
                ++tail;
                ++queued;
                ++next_u;
                ++inflight;
            }
            if (queued > 0) {
                __atomic_store_n(sq_tail, tail, __ATOMIC_RELEASE);
            }

            uint32_t min_comp = 0;
            if (next_u >= u1) {
                min_comp = (uint32_t)std::min(inflight, batch_reap);
            } else if (free_top == 0 || inflight >= (qd >> 1)) {
                min_comp = (uint32_t)std::min(inflight, batch_reap);
            }

            // Submit all queued SQEs and wait for min_comp completions
            uint32_t to_sub = queued;
            while (to_sub > 0 || min_comp > 0) {
                unsigned flags = (min_comp > 0) ? IORING_ENTER_GETEVENTS : 0u;
                int rc = (int)syscall(__NR_io_uring_enter, fd, to_sub, min_comp, flags, nullptr, 0);
                if (rc < 0) {
                    if (errno == EINTR) {
                        uint32_t cur_head = __atomic_load_n(sq_head, __ATOMIC_ACQUIRE);
                        to_sub = tail - cur_head;
                        continue;
                    }
                    ok = false;
                    return false;
                }
                if ((uint32_t)rc >= to_sub) to_sub = 0;
                else to_sub -= (uint32_t)rc;
                if (to_sub == 0) {
                    // Check if enough CQEs arrived
                    uint32_t ch = *cq_head;
                    uint32_t ct = __atomic_load_n(cq_tail, __ATOMIC_ACQUIRE);
                    if ((ct - ch) >= min_comp) break;
                }
            }

            // Reap all ready CQEs and immediately dequant+scatter
            uint32_t ch = *cq_head;
            uint32_t ct = __atomic_load_n(cq_tail, __ATOMIC_ACQUIRE);
            while (ch != ct) {
                const struct io_uring_cqe& cqe = cqes[ch & cq_mask];
                const int s = (int)cqe.user_data;
                const int u = slot_u[(size_t)s];
                uint8_t* dst = buf.data() + (size_t)s * row_bytes;
                if (cqe.res != (int32_t)row_bytes) {
                    // Short read or transient error: fall back cleanly to synchronous pread for this row
                    const off_t o = (off_t)(ple_off + (uint64_t)urow[u] * (uint64_t)row_bytes);
                    const ssize_t got = pread(ple_fd, dst, row_bytes, o);
                    if (got != (ssize_t)row_bytes) {
                        __atomic_store_n(cq_head, ch + 1, __ATOMIC_RELEASE);
                        ok = false;
                        return false;
                    }
                }
                on_row(u, dst);
                free_slots[(size_t)(free_top++)] = s;
                --inflight;
                ++ch;
            }
            __atomic_store_n(cq_head, ch, __ATOMIC_RELEASE);
        }
        return true;
    }
};

// Persistent ring pool (reused across all chunks in a process; mutex-guarded against concurrent callers).
struct Pool {
    static constexpr int kMaxRings = 16;
    Ring rings[kMaxRings];
    std::mutex mu;
    bool announced = false;
};

static inline Pool& pool() {
    static Pool p;
    return p;
}

}  // namespace ple_uring
}  // namespace gx

#endif  // !__HIP_DEVICE_COMPILE__ && __linux__
