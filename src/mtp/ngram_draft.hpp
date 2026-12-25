// src/mtp/ngram_draft.hpp — Zero-latency CPU exact N-gram context drafter (Wave 2B / §46.4)
//
// Inspired by LogitSpec's context-suffix drafting (longest recent exact match over prompt +
// generated history), implemented as a generation-stamped, open-addressed multi-length hash
// table (L in {8, 6, 5, 4, 3}) with exact token verification and cyclic continuation.
//
// Properties:
//   - O(1) prompt reset (++gen, zero memset per prompt).
//   - O(1) incremental extend (~25 ns/token), < 0.5 us query.
//   - ~5 MiB total footprint (fits cleanly inside Zen 4 7800X3D 96 MiB 3D V-Cache).
//   - Always selects the MOST RECENT exact match (cand < pos), verifies every token in the
//     matched suffix (0 hash-collision false positives), measures exact backward match length
//     `mlen >= L`, and supports cyclic continuation when `cand + 1 + j > pos` (catches tight
//     repeating patterns such as digits, delimiters, JSON/code boilerplate).
#pragma once

#include <cstdint>
#include <cstring>
#include <vector>

namespace mtp {

class NgramDrafter {
public:
    static constexpr int kNumLens = 5;
    static constexpr int kLens[kNumLens] = {8, 6, 5, 4, 3};   // checked longest-first
    static constexpr uint32_t kBuckets = 1u << 16;             // 65,536 slots per length (~5 MiB total)
    static constexpr uint32_t kMask = kBuckets - 1u;
    static constexpr int kProbe = 4;                           // 4-slot associative probe window

    struct Slot {
        uint64_t h = 0;
        int32_t pos = -1;
        uint32_t gen = 0;
    };

    NgramDrafter() {
        for (int li = 0; li < kNumLens; ++li) tab_[li].resize(kBuckets);
        hist_.reserve(16384);
        gen_ = 1u;
    }

    void reset() {
        hist_.clear();
        indexed_up_to_ = 0;
        ++gen_;
        if (gen_ == 0u) {
            for (int li = 0; li < kNumLens; ++li)
                std::memset(tab_[li].data(), 0, tab_[li].size() * sizeof(Slot));
            gen_ = 1u;
        }
    }

    // Append one committed token to history; indexing stays strictly behind the latest position
    // via sync_index() so query() at `pos` only ever matches positions `cand < pos`.
    void push(int32_t tok) { hist_.push_back(tok); }

    // Truncate/sync history if needed (e.g., defensive reset).
    size_t size() const { return hist_.size(); }

    // Index all tokens up to exclusive index `end_excl` (typically `hist_.size() - 1` so the
    // current window head `pos = hist_.size() - 1` never self-matches).
    void index_before(int end_excl) {
        const int lim = (end_excl < (int)hist_.size()) ? end_excl : (int)hist_.size();
        for (int p = indexed_up_to_; p < lim; ++p) {
            for (int li = 0; li < kNumLens; ++li) {
                const int L = kLens[li];
                if (p + 1 < L) continue;
                const uint64_t h = hash_suffix(p, L);
                insert_slot(li, h, p);
            }
        }
        if (lim > indexed_up_to_) indexed_up_to_ = lim;
    }

    // Query longest exact recent suffix match ending at `pos = hist_.size() - 1` (which must hold
    // `tok_prev`). Returns match length `mlen` (0 if no match >= 3) and writes up to `max_d`
    // continuation tokens into `out[0..*out_n - 1]`.
    int query(int max_d, int32_t* out, int* out_n) {
        if (out_n) *out_n = 0;
        if (max_d <= 0 || hist_.size() < 4) return 0;
        const int pos = (int)hist_.size() - 1;
        // Index everything strictly before `pos` so `cand <= pos - 1` is guaranteed.
        index_before(pos);

        int best_cand = -1;
        int best_mlen = 0;
        for (int li = 0; li < kNumLens; ++li) {
            const int L = kLens[li];
            if (pos + 1 < L) continue;
            const uint64_t h = hash_suffix(pos, L);
            const uint32_t base = (uint32_t)(h & kMask);
            int cand_best = -1;
            for (int pr = 0; pr < kProbe; ++pr) {
                const Slot& s = tab_[li][(base + (uint32_t)pr) & kMask];
                if (s.gen != gen_) continue;
                if (s.h != h) continue;
                const int c = s.pos;
                if (c < L - 1 || c >= pos) continue;
                if (c > cand_best && exact_eq(c, pos, L)) cand_best = c;
            }
            if (cand_best >= 0) {
                // Measure exact backward match length (capped at 32 for O(1) cost).
                int mlen = L;
                const int max_back = (cand_best + 1 < 32) ? (cand_best + 1) : 32;
                while (mlen < max_back && hist_[(size_t)(cand_best - mlen)] == hist_[(size_t)(pos - mlen)])
                    ++mlen;
                best_cand = cand_best;
                best_mlen = mlen;
                break;   // longest L table hit wins (within that L, most recent cand_best wins)
            }
        }
        if (best_cand < 0 || best_mlen < 3) return 0;

        // Emit continuation starting at best_cand + 1. If the continuation reaches `pos`,
        // wrap cyclically over `period = pos - best_cand` (exact continuation of periodic loops).
        const int period = pos - best_cand;   // >= 1
        for (int j = 0; j < max_d; ++j) {
            const int src = (best_cand + 1 + j <= pos)
                                ? (best_cand + 1 + j)
                                : (best_cand + 1 + (j % period));
            out[j] = hist_[(size_t)src];
        }
        if (out_n) *out_n = max_d;
        return best_mlen;
    }

    int query_with_extra(const int32_t* extra, int n_extra, int max_d, int32_t* out, int* out_n) {
        if (out_n) *out_n = 0;
        if (!extra || n_extra <= 0 || max_d <= 0) return 0;
        const int base_pos = (int)hist_.size() - 1;
        if (base_pos < 3) return 0;
        index_before(base_pos);
        const size_t saved_sz = hist_.size();
        hist_.insert(hist_.end(), extra, extra + n_extra);
        const int pos = (int)hist_.size() - 1;
        int best_cand = -1;
        int best_mlen = 0;
        for (int li = 0; li < kNumLens; ++li) {
            const int L = kLens[li];
            if (pos + 1 < L) continue;
            const uint64_t h = hash_suffix(pos, L);
            const uint32_t base = (uint32_t)(h & kMask);
            int cand_best = -1;
            for (int pr = 0; pr < kProbe; ++pr) {
                const Slot& s = tab_[li][(base + (uint32_t)pr) & kMask];
                if (s.gen != gen_ || s.h != h) continue;
                const int c = s.pos;
                if (c < L - 1 || c >= base_pos) continue;
                if (c > cand_best && exact_eq(c, pos, L)) cand_best = c;
            }
            if (cand_best >= 0) {
                int mlen = L;
                const int max_back = (cand_best + 1 < 32) ? (cand_best + 1) : 32;
                while (mlen < max_back && hist_[(size_t)(cand_best - mlen)] == hist_[(size_t)(pos - mlen)])
                    ++mlen;
                best_cand = cand_best;
                best_mlen = mlen;
                break;
            }
        }
        int n_emit = 0;
        if (best_cand >= 0 && best_mlen >= 4) {
            const int period = pos - best_cand;
            for (int j = 0; j < max_d; ++j) {
                const int src = (best_cand + 1 + j <= pos)
                                    ? (best_cand + 1 + j)
                                    : (best_cand + 1 + (j % period));
                out[j] = hist_[(size_t)src];
            }
            n_emit = max_d;
        }
        hist_.resize(saved_sz);
        if (out_n) *out_n = n_emit;
        return best_mlen;
    }

private:
    static inline uint64_t splitmix64(uint64_t x) {
        x += 0x9e3779b97f4a7c15ull;
        x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull;
        x = (x ^ (x >> 27)) * 0x94d049bb133111ebull;
        return x ^ (x >> 31);
    }

    inline uint64_t hash_suffix(int end_pos, int L) const {
        uint64_t h = (uint64_t)L * 0xd6e8feb86659fd93ull;
        for (int k = L - 1; k >= 0; --k) {
            h = splitmix64(h ^ (uint64_t)(uint32_t)hist_[(size_t)(end_pos - k)]);
        }
        return h ? h : 1ull;
    }

    inline bool exact_eq(int c, int p, int L) const {
        for (int k = 0; k < L; ++k) {
            if (hist_[(size_t)(c - k)] != hist_[(size_t)(p - k)]) return false;
        }
        return true;
    }

    inline void insert_slot(int li, uint64_t h, int32_t pos) {
        const uint32_t base = (uint32_t)(h & kMask);
        int victim = 0;
        int32_t oldest_pos = 0x7fffffff;
        for (int pr = 0; pr < kProbe; ++pr) {
            Slot& s = tab_[li][(base + (uint32_t)pr) & kMask];
            if (s.gen != gen_) {
                s.h = h;
                s.pos = pos;
                s.gen = gen_;
                return;
            }
            if (s.h == h) {
                // Update existing entry with more recent position (recency always wins).
                if (pos > s.pos) s.pos = pos;
                return;
            }
            if (s.pos < oldest_pos) {
                oldest_pos = s.pos;
                victim = pr;
            }
        }
        // All 4 probe slots occupied by distinct hashes: evict the oldest (least recent) entry.
        Slot& v = tab_[li][(base + (uint32_t)victim) & kMask];
        v.h = h;
        v.pos = pos;
        v.gen = gen_;
    }

    std::vector<Slot> tab_[kNumLens];
    std::vector<int32_t> hist_;
    int indexed_up_to_ = 0;
    uint32_t gen_ = 1u;
};

}  // namespace mtp
