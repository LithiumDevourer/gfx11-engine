// §44.3 Part 4 — hot-vocab-cached + async overlapped PLE gather.
//
// Strata spends 0.312 ms every token blocked in wait_flag_ge_kernel waiting for
// 16 random 90-byte rows out of the 26.82 GiB PLE table (§43.6.7).  This header
// implements the two layers that remove that stall:
//
//   Layer 1  a 64 MiB direct-mapped hot-row cache in RAM, holding 745,654 rows
//            (745654 * 90 B = 67,108,860 B = 64.0 MiB).  A cache hit costs a
//            memcpy from RAM; a miss costs one pread of 90 B.
//   Layer 0  a background gather thread that walks the pending row list with
//            pread() into a caller-supplied pinned buffer (the bench passes a
//            hipHostMallocMapped buffer, so the GPU can read the finished rows
//            with no extra host copy), overlapping with the previous token's
//            GPU work.
//
// The hash is the exact 2-gram / 3-gram XOR hash from docs/MODEL_SPEC.md §4.8:
//   ctx[0] = token, ctx[s] = the s-th predecessor, EOS-clipped forward
//   mixed_n = ctx[0]*M[0] ^ ctx[1]*M[1] [^ ctx[2]*M[2]]
//   head h <  8 -> the 2-gram hash, row = mixed_2 % vocab[h] + off[h]
//   head h >= 8 -> the 3-gram hash, row = mixed_3 % vocab[h] + off[h]
// head_offsets / head_vocab_sizes are the real GGUF metadata arrays (16 each,
// sums to 320,001,446 rows of the 320,001,536-row tensor).

#pragma once

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include <fcntl.h>
#include <unistd.h>

#include "common/model_spec.hpp"
#if !defined(__HIP_DEVICE_COMPILE__)
#include "loader/gguf_pack.hpp"
#endif

namespace ple {

template <typename S>
consteval int ple_head_dim_of() {
    if constexpr (S::kHasPle && requires { S::kPleHeadDim; }) return S::kPleHeadDim;
    else return 160;
}
template <typename S>
consteval int ple_heads_of() {
    if constexpr (S::kHasPle && requires { S::kPleHeads; }) return S::kPleHeads;
    else return 16;
}

// §49.1 Wave 7A.1: PLE geometry is now per-model (QFN 160-dim, Qwen4-35B 128-dim)
// instead of hardcoded 2560/16/160.
static constexpr int kHeadDim = ple_head_dim_of<gx::ActiveSpec>();  // 160 QFN / 128 Qwen4-35B
static constexpr int kHeads   = ple_heads_of<gx::ActiveSpec>();     // 16
static constexpr int kRowBytes = (kHeadDim / 32) * 18;        // one IQ4_NL row
static constexpr int kNgram = 3;
static constexpr int kHeadsPerNgram = 8;
static constexpr uint64_t kM[3] = {23703573157769ull, 20109073645365ull, 8052911324071ull};
static constexpr int64_t kPleEos = 248044;

// 64 MiB of rows, plus a tag array (4 B per row) for the direct-mapped lookup.
static constexpr uint32_t kRows = 745654u;   // * 90 B == 64.0 MiB exactly

struct HeadTable {
    int64_t off[kHeads];
    int64_t vocab[kHeads];
};

// The real arrays, transcribed from the GGUF metadata (evidence/ple_heads.txt).
inline HeadTable default_heads() {
    HeadTable t{};
    const int64_t o[kHeads] = {0,       20000003, 40000026, 60000059, 80000106, 100000165,
                               120000228, 140000297, 160000374, 180000455, 200000548, 220000655,
                               240000802, 260000955, 280001114, 300001275};
    const int64_t v[kHeads] = {20000003, 20000023, 20000033, 20000047, 20000059, 20000063,
                               20000069, 20000077, 20000081, 20000093, 20000107, 20000147,
                               20000153, 20000159, 20000161, 20000171};
    for (int i = 0; i < kHeads; ++i) { t.off[i] = o[i]; t.vocab[i] = v[i]; }
    return t;
}

// §49.1 Wave 7A.1: read the PLE hash metadata from a GGUF header.  Declared in
// every pass; the host-only definition below needs the GGUF reader.
inline bool load_heads_from_gguf(const std::string& gguf_path, HeadTable& out);
#if !defined(__HIP_DEVICE_COMPILE__)
inline bool load_heads_from_gguf(const std::string& gguf_path, HeadTable& out) {
    if (gguf_path.empty()) return false;
    gx::GgufFile g;
    g.path = gguf_path;
    std::string err;
    if (!g.parse(err)) return false;
    const gx::GgufValue* vo = g.find("qwen4exp.ple.head_offsets");
    const gx::GgufValue* vv = g.find("qwen4exp.ple.head_vocab_sizes");
    if (vo == nullptr || vv == nullptr) return false;
    if (vo->kind != gx::GgufValue::kArray || vv->kind != gx::GgufValue::kArray) return false;
    if ((int)vo->arr.size() != kHeads || (int)vv->arr.size() != kHeads) return false;
    const gx::GgufValue* vm = g.find("qwen4exp.ple.layer_multipliers");
    if (vm != nullptr) {
        if (vm->kind != gx::GgufValue::kArray || vm->arr.size() != 3) return false;
        for (int i = 0; i < 3; ++i)
            if (vm->arr[(size_t)i].u != kM[i]) return false;
    }
    const gx::GgufValue* vn = g.find("qwen4exp.ple.ngram_size");
    if (vn != nullptr && vn->u != (uint64_t)kNgram) return false;
    const gx::GgufValue* vh = g.find("qwen4exp.ple.heads_per_ngram");
    if (vh != nullptr && vh->u != (uint64_t)kHeadsPerNgram) return false;
    const gx::GgufValue* ve = g.find("qwen4exp.ple.eos_token_id");
    if (ve != nullptr && (int64_t)ve->u != kPleEos) return false;
    HeadTable t{};
    for (int i = 0; i < kHeads; ++i) {
        t.off[i] = (int64_t)vo->arr[(size_t)i].u;
        t.vocab[i] = (int64_t)vv->arr[(size_t)i].u;
        if (t.vocab[i] <= 0) return false;
    }
    out = t;
    return true;
}
#endif

// Token context with the forward-propagating EOS cut.
struct Ctx {
    int64_t c[3];
    explicit Ctx(int64_t tok) {
        c[0] = tok;
        c[1] = kPleEos;
        c[2] = kPleEos;
    }
    void push(int64_t tok) {
        const bool cut = (tok < 0) || (tok == kPleEos) || (c[1] == kPleEos);
        c[2] = c[1];
        c[1] = cut ? kPleEos : tok;
    }
};

inline uint64_t mix2(const Ctx& x) {
    return (uint64_t)x.c[0] * kM[0] ^ (uint64_t)x.c[1] * kM[1];
}
inline uint64_t mix3(const Ctx& x) {
    return (uint64_t)x.c[0] * kM[0] ^ (uint64_t)x.c[1] * kM[1] ^ (uint64_t)x.c[2] * kM[2];
}

// Rows for one token: heads 0..7 use the 2-gram hash, 8..15 the 3-gram hash.
inline void rows_for(const Ctx& x, const HeadTable& h, int64_t out[kHeads]) {
    const uint64_t m2 = mix2(x), m3 = mix3(x);
    for (int i = 0; i < kHeads; ++i) {
        const uint64_t m = (i < kHeadsPerNgram) ? m2 : m3;
        out[i] = (int64_t)(m % (uint64_t)h.vocab[i]) + h.off[i];
    }
}

struct Stats {
    uint64_t lookups = 0;
    uint64_t hits = 0;
    uint64_t misses = 0;
    uint64_t prefetched = 0;
    double cold_us = 0.0;      // total wall time spent in blocking pread
    double warm_us = 0.0;      // total wall time spent serving hits from RAM
};

class Cache {
public:
    Cache(int fd, uint64_t tensor_off, const HeadTable& h, uint8_t* pinned_out, int nslots)
        : fd_(fd), toff_(tensor_off), heads_(h), out_(pinned_out), slots_(nslots) {
        rows_ = (uint8_t*)std::aligned_alloc(64, (size_t)kRows * kRowBytes);
        tags_ = (uint32_t*)std::calloc(kRows, sizeof(uint32_t));
        std::memset(rows_, 0, (size_t)kRows * kRowBytes);
        std::memset(tags_, 0xFF, kRows * sizeof(uint32_t));   // 0xFFFFFFFF = empty
    }
    ~Cache() { stop(); std::free(rows_); std::free(tags_); }

    // Blocking read of one row straight from the mmap'd/pread'd tensor.
    // Returns false on a short read.  Updates st.cold_us.
    bool read_row(int64_t row, uint8_t* dst, Stats& st) {
        const uint64_t t0 = now_us();
        const off_t off = (off_t)(toff_ + (uint64_t)row * kRowBytes);
        ssize_t got = pread(fd_, dst, kRowBytes, off);
        st.cold_us += now_us() - t0;
        return got == kRowBytes;
    }

    // Layer 1 lookup.  On a hit the bytes are copied from the 64 MiB RAM table;
    // on a miss the caller fills dst from the tensor and the row is cached.
    bool get(int64_t row, uint8_t* dst, Stats& st) {
        const uint32_t i = (uint32_t)((uint64_t)row % kRows);
        const uint64_t t0 = now_us();
        if (tags_[i] == (uint32_t)row && valid_[i]) {
            std::memcpy(dst, rows_ + (size_t)i * kRowBytes, kRowBytes);
            st.warm_us += now_us() - t0;
            ++st.lookups; ++st.hits;
            return true;
        }
        ++st.lookups; ++st.misses;
        return false;
    }

    void insert(int64_t row, const uint8_t* src) {
        const uint32_t i = (uint32_t)((uint64_t)row % kRows);
        std::memcpy(rows_ + (size_t)i * kRowBytes, src, kRowBytes);
        tags_[i] = (uint32_t)row;
        valid_[i] = 1;
    }

    // ---- Layer 0: background gather ----------------------------------------
    // start_batch(row[]) queues 16 rows; the worker preads them into the pinned
    // buffer slot by slot so the GPU can consume them as they land.
    void start_batch(const int64_t* rows, int n) {
        {
            std::lock_guard<std::mutex> lk(mu_);
            pending_.assign(rows, rows + n);
            slot_of_batch_ = (slot_of_batch_ + 1) % slots_;
            batch_slot_ = slot_of_batch_;
            done_ = 0;
            busy_ = true;
            cv_.notify_one();
        }
    }
    // Marks the batch finished; returns the pinned slot holding the rows.
    uint8_t* wait_batch(Stats& st) {
        std::unique_lock<std::mutex> lk(mu_);
        cv_done_.wait(lk, [&] { return !busy_; });
        st.prefetched += pending_.size();
        return out_ + (size_t)batch_slot_ * (size_t)pending_.size() * kRowBytes;
    }
    int last_batch_rows() const { return (int)pending_.size(); }

    void stop() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            quit_ = true;
            cv_.notify_one();
        }
        if (worker_.joinable()) worker_.join();
    }

    void start() {
        worker_ = std::thread([this] {
            for (;;) {
                std::vector<int64_t> rows;
                int slot = 0;
                {
                    std::unique_lock<std::mutex> lk(mu_);
                    cv_.wait(lk, [&] { return quit_ || !pending_.empty(); });
                    if (quit_) return;
                    rows = pending_;
                    slot = batch_slot_;
                }
                for (size_t k = 0; k < rows.size(); ++k) {
                    uint8_t* dst = out_ + (size_t)slot * rows.size() * kRowBytes + k * kRowBytes;
                    const off_t off = (off_t)(toff_ + (uint64_t)rows[k] * kRowBytes);
                    ssize_t got = pread(fd_, dst, kRowBytes, off);
                    if (got != kRowBytes) std::memset(dst, 0, kRowBytes);
                    insert(rows[k], dst);
                }
                {
                    std::lock_guard<std::mutex> lk(mu_);
                    pending_.clear();
                    busy_ = false;
                    cv_done_.notify_all();
                }
            }
        });
    }

    static double now_us() {
        struct timespec ts;
        clock_gettime(CLOCK_MONOTONIC, &ts);
        return (double)ts.tv_sec * 1e6 + (double)ts.tv_nsec * 1e-3;
    }

    size_t cache_bytes() const { return (size_t)kRows * kRowBytes; }

private:
    int fd_;
    uint64_t toff_;
    HeadTable heads_;
    uint8_t* out_;
    int slots_;
    uint8_t* rows_ = nullptr;
    uint32_t* tags_ = nullptr;
    std::vector<uint8_t> valid_ = std::vector<uint8_t>(kRows, 0);
    std::mutex mu_;
    std::condition_variable cv_, cv_done_;
    std::thread worker_;
    std::vector<int64_t> pending_;
    int batch_slot_ = 0;
    int slot_of_batch_ = -1;
    size_t done_ = 0;
    bool busy_ = false;
    bool quit_ = false;
};

}  // namespace ple
