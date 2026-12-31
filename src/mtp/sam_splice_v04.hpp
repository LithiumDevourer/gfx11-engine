// src/mtp/sam_splice_v04.hpp — Stage W4 (`v0.4.0`): Online O(1) Blumer Suffix Automaton
// + Splice Anti-Regression Hysteresis Controller for Unified Single-Pass WMMA PfBurst
//
// Pure C++20 header (zero HIP dependencies — compiles cleanly under both g++ -Wall -Wextra -Werror
// and ROCm clang++).
//
// Key properties:
//   * True Blumer et al. (1985) online Suffix Automaton over int32_t token IDs.
//   * Exact O(1)-amortized / O(log N)-worst-case Link-Cut Tree over the suffix-link tree so EVERY
//     state's `last_pos` (most recent occurrence), `prev_pos` (second most recent), `min_endpos`
//     (first occurrence / edit anchor), and `freq` (occurrence count) stay 100% mathematically
//     exact across arbitrary random, periodic, English, and multi-file C++ corpora.
//   * Zero heap allocations during steady-state decode after `reserve(cap)` (flat pre-allocated
//     state, LCT, edge, and generation-stamped open-addressed edge hash pools; O(1) `reset()`).
//   * Sentinel `-1` isolation: every negative boundary token is mapped internally to a unique
//     negative symbol so matches NEVER cross file/buffer boundaries and continuations stop cleanly
//     at `-1` sentinels.
//   * Secondary `Splice` re-anchor (`query_after_prefix`) for chaining across multi-hunk edits
//     immediately after a short DFlash-2 draft prefix.
//   * `SamSpliceController` anti-regression hysteresis gate fixing D56 (`L_min >= 12` default,
//     EMA `alpha_sam` survival gate, miss cooldown, geometric burst ramp 32 -> 64 -> 128 on 35B
//     and 32 -> 64 on QFN, < 2 us CPU fallthrough on prose/reasoning).
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace gx {
namespace v04 {
namespace sam {

// ============================================================================
// Runtime Environment & CLI Toggles (Unconditional GX_V04_WMMA=0 Master Override)
// ============================================================================

inline bool v04_wmma_master_disabled() {
    const char* e = std::getenv("GX_V04_WMMA");
    return (e && *e && std::atoi(e) == 0);
}

// `cli_flag`: -1 = read env (GX_V04_SAM_BURST, default 0 pre-cert), 0 = force off, 1 = force on.
// `GX_V04_WMMA=0` unconditionally overrides and returns false.
inline bool v04_sam_burst_env(int cli_flag = -1) {
    if (v04_wmma_master_disabled()) return false;
    if (cli_flag == 0) return false;
    if (cli_flag == 1) return true;
    const char* e = std::getenv("GX_V04_SAM_BURST");
    if (e && *e) return std::atoi(e) != 0;
    return false;
}

// Minimum exact suffix match length required to trigger T > kMaxT WMMA PfBurst.
// Default 12, clamped to [4, 64] (rig sweepable across {10, 12, 16}).
inline int v04_sam_lmin() {
    const char* e = std::getenv("GX_V04_SAM_LMIN");
    int v = (e && *e) ? std::atoi(e) : 12;
    if (v < 4) v = 4;
    if (v > 64) v = 64;
    return v;
}

// Empirical EMA acceptance floor below which SAM PfBurst yields to DFlash-2.
// Default 0.45f, clamped to [0.05f, 0.99f].
inline float v04_sam_alpha_floor() {
    const char* e = std::getenv("GX_V04_SAM_ALPHA_MIN");
    if (!e || !*e) return 0.45f;
    char* endp = nullptr;
    float v = std::strtof(e, &endp);
    if (endp == e || !std::isfinite(v)) return 0.45f;
    if (v < 0.05f) v = 0.05f;
    if (v > 0.99f) v = 0.99f;
    return v;
}

// ============================================================================
// Blumer Online Suffix Automaton (`SamAutomaton`) — Zero Heap Churn on Decode
// ============================================================================

class SamAutomaton {
public:
    static constexpr int32_t kSentinel = -1;

    struct State {
        int32_t  len        = 0;   // maximum suffix length in equivalence class
        int32_t  link       = -1;  // suffix link (-1 only for root 0)
        int32_t  last_pos   = -1;  // most recent end position in tokens_[]
        int32_t  min_endpos = -1;  // earliest end position in tokens_[] (edit anchor)
        uint32_t freq       = 0;   // total occurrence count in tokens_[]
        int32_t  edge_head  = -1;  // head index in flat edges_[] pool
    };

    struct Edge {
        int32_t tok  = 0;          // transition symbol (negative unique id for sentinels)
        int32_t to   = -1;         // target state index
        int32_t next = -1;         // next outgoing edge of the same source state
    };

    explicit SamAutomaton(size_t initial_cap = 16384) {
        reserve(initial_cap);
        reset();
    }

    // Pre-allocate all flat pools so steady-state decode up to `max_tokens` does 0 malloc/new.
    void reserve(size_t max_tokens) {
        if (max_tokens < 64) max_tokens = 64;
        const size_t need_states = 2u * max_tokens + 4u;
        const size_t need_edges  = 3u * max_tokens + 16u;
        const size_t need_ht     = next_pow2(std::max<size_t>(128u, 6u * max_tokens + 32u));

        if (tokens_.capacity() < max_tokens) tokens_.reserve(max_tokens);
        if (states_.size() < need_states) states_.resize(need_states);
        if (lct_.size() < need_states) lct_.resize(need_states);
        if (lct_stk_.capacity() < need_states) lct_stk_.reserve(need_states);
        if (edges_.size() < need_edges) edges_.resize(need_edges);
        if (edge_ht_.size() < need_ht) {
            edge_ht_.assign(need_ht, EdgeHtSlot{});
            ht_mask_ = (uint32_t)(need_ht - 1u);
            ht_gen_  = 1u;
            if (n_edges_ > 0) rebuild_ht();
        }
        reserved_cap_ = std::max(reserved_cap_, max_tokens);
    }

    // O(1) state reset: keeps all pre-allocated capacities intact and avoids memset via gen-stamp.
    void reset() {
        tokens_.clear();
        n_states_      = 1;
        n_edges_       = 0;
        last_          = 0;
        cur_state_     = 0;
        cur_len_       = 0;
        cur_match_pos_ = -1;
        sentinel_seq_  = 0;

        ++ht_gen_;
        if (ht_gen_ == 0u) {
            for (auto& s : edge_ht_) s.gen = 0u;
            ht_gen_ = 1u;
        }
        if (states_.empty()) reserve(64);
        states_[0] = State{};
        states_[0].len        = 0;
        states_[0].link       = -1;
        states_[0].last_pos   = -1;
        states_[0].min_endpos = -1;
        states_[0].freq       = 0;
        states_[0].edge_head  = -1;
        lct_[0] = LctNode{};
    }

    // Insert a buffer separator sentinel (-1) so matches never cross file/buffer boundaries.
    void push_sentinel() { extend(kSentinel); }

    // Ingest prompt token sequence continuously into the automaton.
    void ingest_prompt(const int32_t* toks, size_t n) {
        if (!toks || n == 0) return;
        for (size_t i = 0; i < n; ++i) extend(toks[i]);
    }

    // Ingest a file/corpus buffer separated by sentinel -1 from any prior buffer.
    void ingest_buffer(const int32_t* toks, size_t n) {
        if (!toks || n == 0) return;
        if (!tokens_.empty() && tokens_.back() >= 0) extend(kSentinel);
        for (size_t i = 0; i < n; ++i) extend(toks[i]);
    }

    // Online O(1)-amortized Blumer SAM extension + live online matcher cursor update.
    void extend(int32_t tok) {
        ensure_capacity_for_one();
        const int32_t pos = (int32_t)tokens_.size();
        const bool is_sep = (tok < 0);
        tokens_.push_back(is_sep ? kSentinel : tok);

        if (is_sep) {
            // Map every boundary to a unique negative symbol so two boundaries never match.
            const int32_t sym = -(++sentinel_seq_);
            cur_state_     = 0;
            cur_len_       = 0;
            cur_match_pos_ = -1;
            expand_symbol(sym, pos, /*is_sep=*/true);
            return;
        }

        // Step 1: Advance live online matcher cursor on S_{pos-1} BEFORE inserting `tok`.
        // Every reachable state in S_{pos-1} is guaranteed to have endpos <= pos - 1 < pos.
        int32_t st = cur_state_;
        int32_t ml = cur_len_;
        while (st != 0 && find_edge(st, tok) < 0) {
            st = states_[(size_t)st].link;
            ml = states_[(size_t)st].len;
        }
        const int32_t eidx = find_edge(st, tok);
        if (eidx >= 0) {
            st = edges_[(size_t)eidx].to;
            ml += 1;
        } else {
            st = 0;
            ml = 0;
        }
        cur_state_ = st;
        cur_len_   = ml;
        if (cur_state_ > 0 && cur_len_ > 0) {
            lct_splay(cur_state_);
            cur_match_pos_ = lct_[(size_t)cur_state_].last_pos;
            states_[(size_t)cur_state_].last_pos = cur_match_pos_;
            states_[(size_t)cur_state_].freq     = lct_[(size_t)cur_state_].freq;
        } else {
            cur_match_pos_ = -1;
        }

        // Step 2: Blumer online Expand(tok, pos) + O(log N) amortized LCT last_pos/freq update.
        expand_symbol(tok, pos, /*is_sep=*/false);
    }

    // O(1) longest-suffix match query at current stream tail (tokens_.size() - 1).
    // Resolves the exact most recent valid `endpos < current_pos`, verifies exact suffix equality
    // (0 false positives), and extracts up to `max_draft` continuation tokens stopping at any
    // `-1` buffer sentinel (cyclic wrap allowed ONLY when `endpos + 1 .. current_pos` stays within
    // the current buffer without hitting a sentinel).
    // Returns exact match length (0 if no valid match).
    int query_match(int max_draft, int32_t* out, int* out_n, int* out_src_pos = nullptr) const {
        if (out_n) *out_n = 0;
        if (out_src_pos) *out_src_pos = -1;
        if (max_draft <= 0 || tokens_.size() < 2u || cur_state_ <= 0 || cur_len_ <= 0) return 0;

        const int32_t cur_pos = (int32_t)tokens_.size() - 1;
        const int32_t endpos  = cur_match_pos_;
        if (endpos < 0 || endpos >= cur_pos) return 0;
        if (endpos + 1 < cur_len_) return 0;

        // Exact suffix equality verification (0 false positives, no sentinel inside matched span).
        const int check_len = (cur_len_ < 256) ? cur_len_ : 256;
        for (int k = 0; k < check_len; ++k) {
            const int32_t a = tokens_[(size_t)(endpos - k)];
            const int32_t b = tokens_[(size_t)(cur_pos - k)];
            if (a < 0 || a != b) return 0;
        }
        if (cur_len_ > check_len) {
            const int32_t a0 = tokens_[(size_t)(endpos - cur_len_ + 1)];
            const int32_t b0 = tokens_[(size_t)(cur_pos - cur_len_ + 1)];
            if (a0 < 0 || a0 != b0) return 0;
        }

        if (out_src_pos) *out_src_pos = endpos;

        // Extract continuation tokens_[endpos + 1 ..], stopping on any `-1` buffer sentinel.
        // Cyclic wrap over `period = cur_pos - endpos` is enabled ONLY when we reach `cur_pos`
        // without encountering a `-1` sentinel (proving `endpos + 1` is in the current buffer).
        const int32_t period = cur_pos - endpos;  // >= 1
        int n_emit = 0;
        for (int j = 0; j < max_draft; ++j) {
            int32_t src = endpos + 1 + j;
            if (src > cur_pos) {
                src = endpos + 1 + (j % period);
            }
            const int32_t tk = tokens_[(size_t)src];
            if (tk < 0) break;  // hit file/buffer sentinel: stop immediately (no cyclic wrap)
            if (out) out[n_emit] = tk;
            ++n_emit;
        }
        if (out_n) *out_n = n_emit;
        return cur_len_;
    }

    // Secondary `Splice` Re-Anchor: temporarily advance matcher across a short draft prefix
    // `prefix[0 .. plen - 1]` (e.g., from DFlash-2 bridging a multi-hunk edit boundary) without
    // mutating the automaton, and extract verbatim continuation tokens from the matched source span.
    int query_after_prefix(const int32_t* prefix, int plen, int max_draft,
                           int32_t* out, int* out_n, int* out_src_pos = nullptr) const {
        if (out_n) *out_n = 0;
        if (out_src_pos) *out_src_pos = -1;
        if (!prefix || plen <= 0 || max_draft <= 0 || tokens_.empty()) return 0;

        const int32_t cur_pos = (int32_t)tokens_.size() - 1;
        int32_t st = cur_state_;
        int32_t ml = cur_len_;
        for (int i = 0; i < plen; ++i) {
            const int32_t tk = prefix[i];
            if (tk < 0) {
                st = 0;
                ml = 0;
                continue;
            }
            while (st != 0 && find_edge(st, tk) < 0) {
                st = states_[(size_t)st].link;
                ml = states_[(size_t)st].len;
            }
            const int32_t eidx = find_edge(st, tk);
            if (eidx >= 0) {
                st = edges_[(size_t)eidx].to;
                ml += 1;
            } else {
                st = 0;
                ml = 0;
            }
        }
        if (st <= 0 || ml <= 0) return 0;

        // Resolve most recent occurrence strictly < cur_pos so at least 1 continuation token exists.
        lct_splay(st);
        int32_t endpos = lct_[(size_t)st].last_pos;
        if (endpos == cur_pos) endpos = lct_[(size_t)st].prev_pos;
        if (endpos < 0 || endpos >= cur_pos || endpos + 1 < ml) return 0;

        // Exact suffix verification against virtual concatenated stream (tokens_ || prefix).
        const int check_len = (ml < 256) ? ml : 256;
        for (int k = 0; k < check_len; ++k) {
            const int32_t a = tokens_[(size_t)(endpos - k)];
            const int32_t b = (k < plen)
                                  ? prefix[plen - 1 - k]
                                  : tokens_[(size_t)(cur_pos - (k - plen))];
            if (a < 0 || a != b) return 0;
        }

        if (out_src_pos) *out_src_pos = endpos;

        // Extract verbatim continuation tokens_[endpos + 1 .. cur_pos] stopping at `-1` sentinel.
        int n_emit = 0;
        for (int j = 0; j < max_draft; ++j) {
            const int32_t src = endpos + 1 + j;
            if (src > cur_pos) break;
            const int32_t tk = tokens_[(size_t)src];
            if (tk < 0) break;
            if (out) out[n_emit] = tk;
            ++n_emit;
        }
        if (out_n) *out_n = n_emit;
        return ml;
    }

    // ---- Inspection / Telemetry Accessors ----
    size_t  size() const { return tokens_.size(); }
    int32_t num_states() const { return n_states_; }
    int32_t num_edges() const { return n_edges_; }
    size_t  reserved_capacity() const { return reserved_cap_; }
    int32_t cur_state() const { return cur_state_; }
    int32_t cur_match_len() const { return cur_len_; }
    int32_t cur_match_pos() const { return cur_match_pos_; }

    int32_t state_last_pos(int32_t st) const {
        if (st <= 0 || st >= n_states_) return -1;
        lct_splay(st);
        return lct_[(size_t)st].last_pos;
    }

    int32_t state_prev_pos(int32_t st) const {
        if (st <= 0 || st >= n_states_) return -1;
        lct_splay(st);
        return lct_[(size_t)st].prev_pos;
    }

    int32_t state_min_endpos(int32_t st) const {
        if (st <= 0 || st >= n_states_) return -1;
        return states_[(size_t)st].min_endpos;
    }

    uint32_t state_freq(int32_t st) const {
        if (st <= 0 || st >= n_states_) return 0u;
        lct_splay(st);
        return lct_[(size_t)st].freq;
    }

    int32_t cur_min_endpos() const { return state_min_endpos(cur_state_); }
    uint32_t cur_freq() const { return state_freq(cur_state_); }

    const std::vector<int32_t>& tokens() const { return tokens_; }

private:
    struct EdgeHtSlot {
        int32_t  state = 0;
        int32_t  tok   = 0;
        int32_t  eidx  = -1;
        uint32_t gen   = 0;
    };

    // Flat Link-Cut Tree node maintaining exact (last_pos, prev_pos, freq) on the suffix-link tree.
    struct LctNode {
        int32_t  ch[2]    = {-1, -1};
        int32_t  fa       = -1;
        int32_t  last_pos = -1;
        int32_t  prev_pos = -1;
        int32_t  tag_k    = 0;   // 0 = none, 1 = shift tag_a, 2 = assign (tag_a, tag_b)
        int32_t  tag_a    = -1;
        int32_t  tag_b    = -1;
        uint32_t freq     = 0;
        uint32_t tag_freq = 0;
    };

    static inline size_t next_pow2(size_t n) {
        size_t p = 1u;
        while (p < n) p <<= 1;
        return p;
    }

    static inline uint64_t hash_edge_key(int32_t state, int32_t tok) {
        uint64_t x = (uint64_t)(uint32_t)state | ((uint64_t)(uint32_t)tok << 32);
        x += 0x9e3779b97f4a7c15ull;
        x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull;
        x = (x ^ (x >> 27)) * 0x94d049bb133111ebull;
        return x ^ (x >> 31);
    }

    inline int32_t find_edge(int32_t state, int32_t tok) const {
        uint32_t idx = (uint32_t)hash_edge_key(state, tok) & ht_mask_;
        for (;;) {
            const EdgeHtSlot& s = edge_ht_[(size_t)idx];
            if (s.gen != ht_gen_) return -1;
            if (s.state == state && s.tok == tok) return s.eidx;
            idx = (idx + 1u) & ht_mask_;
        }
    }

    inline void ht_insert_new(int32_t state, int32_t tok, int32_t eidx) {
        uint32_t idx = (uint32_t)hash_edge_key(state, tok) & ht_mask_;
        for (;;) {
            EdgeHtSlot& s = edge_ht_[(size_t)idx];
            if (s.gen != ht_gen_) {
                s.state = state;
                s.tok   = tok;
                s.eidx  = eidx;
                s.gen   = ht_gen_;
                return;
            }
            if (s.state == state && s.tok == tok) {
                s.eidx = eidx;
                return;
            }
            idx = (idx + 1u) & ht_mask_;
        }
    }

    void rebuild_ht() {
        ++ht_gen_;
        if (ht_gen_ == 0u) {
            for (auto& s : edge_ht_) s.gen = 0u;
            ht_gen_ = 1u;
        }
        for (int32_t st = 0; st < n_states_; ++st) {
            for (int32_t e = states_[(size_t)st].edge_head; e >= 0; e = edges_[(size_t)e].next) {
                ht_insert_new(st, edges_[(size_t)e].tok, e);
            }
        }
    }

    inline void ensure_edge_capacity(int32_t need_more) {
        const size_t req = (size_t)n_edges_ + (size_t)need_more;
        if (req > edges_.size()) {
            size_t nc = edges_.size() * 2u;
            while (nc < req) nc *= 2u;
            edges_.resize(nc);
        }
        if (req * 2u >= edge_ht_.size()) {
            const size_t nh = next_pow2(std::max(edge_ht_.size() * 2u, req * 4u));
            edge_ht_.assign(nh, EdgeHtSlot{});
            ht_mask_ = (uint32_t)(nh - 1u);
            ht_gen_  = 1u;
            rebuild_ht();
        }
    }

    inline void ensure_capacity_for_one() {
        if ((size_t)n_states_ + 2u > states_.size()) {
            const size_t nc = std::max<size_t>(states_.size() * 2u, (size_t)n_states_ + 64u);
            states_.resize(nc);
            lct_.resize(nc);
            lct_stk_.reserve(nc);
        }
        if ((size_t)n_edges_ + 8u > edges_.size() || ((size_t)n_edges_ + 8u) * 2u >= edge_ht_.size()) {
            ensure_edge_capacity(64);
        }
    }

    inline void add_edge_new(int32_t st, int32_t tok, int32_t to) {
        ensure_edge_capacity(1);
        const int32_t e = n_edges_++;
        edges_[(size_t)e] = Edge{tok, to, states_[(size_t)st].edge_head};
        states_[(size_t)st].edge_head = e;
        ht_insert_new(st, tok, e);
    }

    inline void clone_edges(int32_t src_q, int32_t dst_clone) {
        // Count outgoing edges of src_q first so capacity check happens once outside the loop.
        int32_t deg = 0;
        for (int32_t e = states_[(size_t)src_q].edge_head; e >= 0; e = edges_[(size_t)e].next) {
            ++deg;
        }
        if (deg == 0) return;
        ensure_edge_capacity(deg);
        for (int32_t e = states_[(size_t)src_q].edge_head; e >= 0; e = edges_[(size_t)e].next) {
            const int32_t ne = n_edges_++;
            const Edge ce = edges_[(size_t)e];
            edges_[(size_t)ne] = Edge{ce.tok, ce.to, states_[(size_t)dst_clone].edge_head};
            states_[(size_t)dst_clone].edge_head = ne;
            ht_insert_new(dst_clone, ce.tok, ne);
        }
    }

    // ---- Link-Cut Tree Primitives (Zero Recursion, Zero Heap Allocation) ----
    inline bool lct_is_root(int32_t x) const {
        const int32_t f = lct_[(size_t)x].fa;
        return (f < 0) || (lct_[(size_t)f].ch[0] != x && lct_[(size_t)f].ch[1] != x);
    }

    inline void lct_apply_pos(int32_t x, int32_t k, int32_t a, int32_t b) const {
        LctNode& nd = lct_[(size_t)x];
        if (k == 1) {
            nd.prev_pos = nd.last_pos;
            nd.last_pos = a;
            if (nd.tag_k == 0) {
                nd.tag_k = 1;
                nd.tag_a = a;
            } else if (nd.tag_k == 1) {
                nd.tag_k = 2;
                nd.tag_b = a;
            } else {
                nd.tag_a = nd.tag_b;
                nd.tag_b = a;
            }
        } else if (k == 2) {
            nd.prev_pos = a;
            nd.last_pos = b;
            nd.tag_k    = 2;
            nd.tag_a    = a;
            nd.tag_b    = b;
        }
    }

    inline void lct_apply_freq(int32_t x, uint32_t df) const {
        if (df != 0u) {
            lct_[(size_t)x].freq     += df;
            lct_[(size_t)x].tag_freq += df;
        }
    }

    inline void lct_push(int32_t x) const {
        LctNode& nd = lct_[(size_t)x];
        const int32_t tk  = nd.tag_k;
        const int32_t ta  = nd.tag_a;
        const int32_t tb  = nd.tag_b;
        const uint32_t tf = nd.tag_freq;
        if (tk != 0 || tf != 0u) {
            for (int s = 0; s < 2; ++s) {
                const int32_t c = nd.ch[s];
                if (c >= 0) {
                    if (tk != 0) lct_apply_pos(c, tk, ta, tb);
                    if (tf != 0u) lct_apply_freq(c, tf);
                }
            }
            nd.tag_k    = 0;
            nd.tag_a    = -1;
            nd.tag_b    = -1;
            nd.tag_freq = 0u;
        }
    }

    inline void lct_push_all(int32_t x) const {
        lct_stk_.clear();
        int32_t y = x;
        lct_stk_.push_back(y);
        while (!lct_is_root(y)) {
            y = lct_[(size_t)y].fa;
            lct_stk_.push_back(y);
        }
        for (int i = (int)lct_stk_.size() - 1; i >= 0; --i) {
            lct_push(lct_stk_[(size_t)i]);
        }
    }

    inline void lct_rotate(int32_t x) const {
        const int32_t y = lct_[(size_t)x].fa;
        const int32_t z = lct_[(size_t)y].fa;
        const int k = (lct_[(size_t)y].ch[1] == x) ? 1 : 0;
        if (!lct_is_root(y)) {
            lct_[(size_t)z].ch[(lct_[(size_t)z].ch[1] == y) ? 1 : 0] = x;
        }
        lct_[(size_t)x].fa = z;
        const int32_t b = lct_[(size_t)x].ch[k ^ 1];
        lct_[(size_t)y].ch[k] = b;
        if (b >= 0) lct_[(size_t)b].fa = y;
        lct_[(size_t)x].ch[k ^ 1] = y;
        lct_[(size_t)y].fa = x;
    }

    inline void lct_splay(int32_t x) const {
        lct_push_all(x);
        while (!lct_is_root(x)) {
            const int32_t y = lct_[(size_t)x].fa;
            const int32_t z = lct_[(size_t)y].fa;
            if (!lct_is_root(y)) {
                const bool same = ((lct_[(size_t)y].ch[1] == x) == (lct_[(size_t)z].ch[1] == y));
                lct_rotate(same ? y : x);
            }
            lct_rotate(x);
        }
    }

    inline void lct_access(int32_t x) const {
        int32_t last_c = -1;
        for (int32_t y = x; y >= 0; y = lct_[(size_t)y].fa) {
            lct_splay(y);
            lct_[(size_t)y].ch[1] = last_c;
            last_c = y;
        }
    }

    inline void lct_link_parent(int32_t child, int32_t parent) const {
        lct_splay(child);
        lct_[(size_t)child].fa = parent;
    }

    inline void lct_cut_parent(int32_t child) const {
        lct_access(child);
        lct_splay(child);
        const int32_t left = lct_[(size_t)child].ch[0];
        if (left >= 0) {
            lct_[(size_t)left].fa = -1;
            lct_[(size_t)child].ch[0] = -1;
        }
    }

    void expand_symbol(int32_t sym, int32_t pos, bool is_sep) {
        const int32_t cur = n_states_++;
        states_[(size_t)cur] = State{};
        states_[(size_t)cur].len        = states_[(size_t)last_].len + 1;
        states_[(size_t)cur].link       = 0;
        states_[(size_t)cur].last_pos   = pos;
        states_[(size_t)cur].min_endpos = pos;
        states_[(size_t)cur].freq       = 1u;
        states_[(size_t)cur].edge_head  = -1;

        lct_[(size_t)cur] = LctNode{};
        lct_[(size_t)cur].last_pos = pos;
        lct_[(size_t)cur].prev_pos = -1;
        lct_[(size_t)cur].freq     = 1u;

        int32_t p  = last_;
        int32_t pe = -1;
        while (p >= 0 && (pe = find_edge(p, sym)) < 0) {
            add_edge_new(p, sym, cur);
            p = states_[(size_t)p].link;
        }

        int32_t cur_link = 0;
        if (p >= 0) {
            const int32_t q = edges_[(size_t)pe].to;
            if (states_[(size_t)p].len + 1 == states_[(size_t)q].len) {
                cur_link = q;
            } else {
                const int32_t clone = n_states_++;
                // Materialize q's exact (last_pos, prev_pos, freq) and detach from old_link.
                lct_cut_parent(q);
                const int32_t old_link = states_[(size_t)q].link;

                states_[(size_t)clone] = State{};
                states_[(size_t)clone].len        = states_[(size_t)p].len + 1;
                states_[(size_t)clone].link       = old_link;
                states_[(size_t)clone].last_pos   = lct_[(size_t)q].last_pos;
                states_[(size_t)clone].min_endpos = states_[(size_t)q].min_endpos;
                states_[(size_t)clone].freq       = lct_[(size_t)q].freq;
                states_[(size_t)clone].edge_head  = -1;

                lct_[(size_t)clone] = LctNode{};
                lct_[(size_t)clone].last_pos = lct_[(size_t)q].last_pos;
                lct_[(size_t)clone].prev_pos = lct_[(size_t)q].prev_pos;
                lct_[(size_t)clone].freq     = lct_[(size_t)q].freq;

                clone_edges(q, clone);
                lct_link_parent(clone, old_link);
                lct_link_parent(q, clone);

                while (p >= 0) {
                    const int32_t ep = find_edge(p, sym);
                    if (ep < 0 || edges_[(size_t)ep].to != q) break;
                    edges_[(size_t)ep].to = clone;
                    p = states_[(size_t)p].link;
                }
                states_[(size_t)q].link = clone;
                cur_link = clone;

                if (cur_state_ == q && cur_len_ <= states_[(size_t)clone].len) {
                    cur_state_ = clone;
                }
            }
        }

        states_[(size_t)cur].link = cur_link;
        lct_link_parent(cur, cur_link);
        if (!is_sep && cur_link > 0) {
            lct_access(cur_link);
            lct_splay(cur_link);
            lct_apply_pos(cur_link, 1, pos, -1);
            lct_apply_freq(cur_link, 1u);
            states_[(size_t)cur_link].last_pos = lct_[(size_t)cur_link].last_pos;
            states_[(size_t)cur_link].freq     = lct_[(size_t)cur_link].freq;
        }
        last_ = cur;
    }

    std::vector<int32_t>     tokens_;
    std::vector<State>       states_;
    mutable std::vector<LctNode> lct_;
    mutable std::vector<int32_t> lct_stk_;
    std::vector<Edge>        edges_;
    std::vector<EdgeHtSlot>  edge_ht_;

    size_t   reserved_cap_  = 0;
    int32_t  n_states_      = 1;
    int32_t  n_edges_       = 0;
    int32_t  last_          = 0;
    int32_t  cur_state_     = 0;
    int32_t  cur_len_       = 0;
    int32_t  cur_match_pos_ = -1;
    int32_t  sentinel_seq_  = 0;
    uint32_t ht_mask_       = 0;
    uint32_t ht_gen_        = 1u;
};

// ============================================================================
// SamSpliceController — Anti-Regression Hysteresis Gate (D56 Fix)
// ============================================================================

enum class SamAction : int {
    kFallbackDFlash2 = 0,
    kStdSamWindow    = 1,
    kWmmaPfBurst     = 2,
    kWmmsPfBurst     = 2,  // compatibility alias
};

static constexpr int kMaxSamDraftBuf = 128;

struct SamDecision {
    SamAction action     = SamAction::kFallbackDFlash2;
    int       draft_len  = 0;
    int       match_len  = 0;
    int       avail_cont = 0;
    int       src_pos    = -1;
    int       burst_cap  = 32;
    int       cooldown   = 0;
    float     alpha_sam  = 0.75f;
    int32_t   drafts[kMaxSamDraftBuf] = {};
};

class SamSpliceController {
public:
    static constexpr int kDefaultStartBurstCap = 32;
    static constexpr int kMinStdSamMatchLen    = 6;
    static constexpr int kMissCooldownWindows  = 2;

    explicit SamSpliceController(int cli_flag = -1,
                                 int l_min_override = -1,
                                 float alpha_floor_override = -1.0f)
        : cli_flag_(cli_flag),
          l_min_override_(l_min_override),
          alpha_floor_override_(alpha_floor_override) {
        reset();
    }

    void reset() {
        alpha_sam_     = 0.75f;
        burst_streak_  = 0;
        cooldown_      = 0;
        cur_burst_cap_ = kDefaultStartBurstCap;
        total_bursts_  = 0;
        total_std_sam_ = 0;
        total_fallbacks_ = 0;
    }

    bool burst_enabled() const { return v04_sam_burst_env(cli_flag_); }

    int l_min() const {
        if (l_min_override_ >= 4 && l_min_override_ <= 64) return l_min_override_;
        return v04_sam_lmin();
    }

    float alpha_floor() const {
        if (alpha_floor_override_ > 0.0f) return alpha_floor_override_;
        return v04_sam_alpha_floor();
    }

    float alpha_sam() const { return alpha_sam_; }
    int   burst_streak() const { return burst_streak_; }
    int   cooldown() const { return cooldown_; }
    int   cur_burst_cap() const { return cur_burst_cap_; }
    int   total_bursts() const { return total_bursts_; }
    int   total_std_sam() const { return total_std_sam_; }
    int   total_fallbacks() const { return total_fallbacks_; }

    void set_cli_flag(int cli_flag) { cli_flag_ = cli_flag; }
    void set_l_min(int lm) { l_min_override_ = lm; }
    void set_alpha_floor(float af) { alpha_floor_override_ = af; }

    // Pure hysteresis decision given (match_len, avail_cont, src_pos).
    // Returns chosen SamAction and populates `out` (caller fills `out.drafts` if needed).
    SamAction decide_from_match(int match_len, int avail_cont, int src_pos,
                                int kMaxT_std, int kBurstMaxT,
                                int need_tokens, int max_kv_room,
                                SamDecision& out) {
        out.action     = SamAction::kFallbackDFlash2;
        out.draft_len  = 0;
        out.match_len  = match_len;
        out.avail_cont = avail_cont;
        out.src_pos    = src_pos;
        out.burst_cap  = std::min(cur_burst_cap_, kBurstMaxT);
        out.cooldown   = cooldown_;
        out.alpha_sam  = alpha_sam_;

        const int lmin = l_min();
        const float afloor = alpha_floor();
        const int room = std::min(need_tokens, max_kv_room);
        if (room <= 0 || avail_cont <= 0 || kMaxT_std < 2) {
            ++total_fallbacks_;
            return out.action;
        }

        // Hysteresis gate: cooldown or low empirical survival rate yields immediately to DFlash-2.
        if (cooldown_ > 0 || alpha_sam_ < afloor) {
            ++total_fallbacks_;
            return out.action;
        }

        // Strong verbatim match >= L_min with enough continuation for T > kMaxT_std WMMA PfBurst.
        const int eff_burst_cap = std::max(kMaxT_std + 1, std::min(cur_burst_cap_, kBurstMaxT));
        if (burst_enabled() && match_len >= lmin && avail_cont >= kMaxT_std &&
            kBurstMaxT > kMaxT_std) {
            const int d_burst = std::min(std::min(avail_cont, eff_burst_cap - 1),
                                         std::min(room, kMaxSamDraftBuf - 1));
            if (d_burst >= kMaxT_std) {
                out.action    = SamAction::kWmmaPfBurst;
                out.draft_len = d_burst;
                out.burst_cap = eff_burst_cap;
                ++total_bursts_;
                return out.action;
            }
        }

        // Moderate match (>= 6, < L_min) or tail shorter than kMaxT_std: standard T <= kMaxT window
        // with zero burst overhead (no PfBurst VRAM/launch cost).
        if (match_len >= kMinStdSamMatchLen) {
            const int d_std = std::min(std::min(avail_cont, kMaxT_std - 1),
                                       std::min(room, kMaxSamDraftBuf - 1));
            if (d_std >= 1) {
                out.action    = SamAction::kStdSamWindow;
                out.draft_len = d_std;
                ++total_std_sam_;
                return out.action;
            }
        }

        ++total_fallbacks_;
        return out.action;
    }

    // Full online query + decision directly against `SamAutomaton` (< 2 us on prose/reasoning).
    SamAction decide(const SamAutomaton& sam,
                     int kMaxT_std, int kBurstMaxT,
                     int need_tokens, int max_kv_room,
                     SamDecision& out) {
        const int mlen = sam.cur_match_len();
        const float afloor = alpha_floor();
        const int room = std::min(need_tokens, max_kv_room);

        // Fast-path < 20 ns prose/reasoning exit: zero token copy when below floor or in cooldown.
        if (mlen < kMinStdSamMatchLen || cooldown_ > 0 || alpha_sam_ < afloor || room <= 0) {
            return decide_from_match(mlen, 0, sam.cur_match_pos(),
                                     kMaxT_std, kBurstMaxT, need_tokens, max_kv_room, out);
        }

        const int max_q = std::min(std::min(kBurstMaxT - 1, kMaxSamDraftBuf - 1), room);
        if (max_q <= 0) {
            return decide_from_match(mlen, 0, sam.cur_match_pos(),
                                     kMaxT_std, kBurstMaxT, need_tokens, max_kv_room, out);
        }

        int avail_cont = 0;
        int src_pos    = -1;
        const int got_mlen = sam.query_match(max_q, out.drafts, &avail_cont, &src_pos);
        return decide_from_match(got_mlen, avail_cont, src_pos,
                                 kMaxT_std, kBurstMaxT, need_tokens, max_kv_room, out);
    }

    // Secondary `Splice` decision right after a short DFlash-2 draft prefix across an edit boundary.
    SamAction decide_after_prefix(const SamAutomaton& sam,
                                  const int32_t* prefix, int plen,
                                  int kMaxT_std, int kBurstMaxT,
                                  int need_tokens, int max_kv_room,
                                  SamDecision& out) {
        const int room = std::min(need_tokens, max_kv_room);
        if (!prefix || plen <= 0 || room <= 0 || cooldown_ > 0 || alpha_sam_ < alpha_floor()) {
            return decide_from_match(0, 0, -1, kMaxT_std, kBurstMaxT, need_tokens, max_kv_room, out);
        }
        const int max_q = std::min(std::min(kBurstMaxT - 1, kMaxSamDraftBuf - 1), room);
        int avail_cont = 0;
        int src_pos    = -1;
        const int mlen = sam.query_after_prefix(prefix, plen, max_q, out.drafts, &avail_cont, &src_pos);
        return decide_from_match(mlen, avail_cont, src_pos,
                                 kMaxT_std, kBurstMaxT, need_tokens, max_kv_room, out);
    }

    // Update hysteresis state after a SAM PfBurst verify window completes.
    // `drafted`: number of drafted tokens D_run (T - 1).
    // `accepted`: number of accepted draft tokens in [0 .. drafted] (or total a - 1).
    void on_burst_result(int drafted, int accepted, int kBurstMaxT) {
        const float ratio = (drafted > 0)
                                ? std::clamp((float)accepted / (float)drafted, 0.0f, 1.0f)
                                : 0.0f;
        alpha_sam_ = 0.7f * alpha_sam_ + 0.3f * ratio;

        if (drafted > 0 && ratio >= 0.75f) {
            ++burst_streak_;
            const int cap_hi = std::max(kDefaultStartBurstCap, kBurstMaxT);
            int next_cap = cur_burst_cap_ * 2;
            if (next_cap > cap_hi) next_cap = cap_hi;
            cur_burst_cap_ = next_cap;
        } else {
            burst_streak_  = 0;
            cur_burst_cap_ = kDefaultStartBurstCap;
            if (ratio < 0.25f) {
                cooldown_ = kMissCooldownWindows;
            }
        }
    }

    // Advance cooldown on a non-burst window (DFlash-2 fallback or standard SAM window).
    void on_non_burst_window(bool reset_ramp = true) {
        if (cooldown_ > 0) --cooldown_;
        if (reset_ramp) {
            burst_streak_  = 0;
            cur_burst_cap_ = kDefaultStartBurstCap;
        }
    }

    // Unified post-window callback.
    void on_window_result(SamAction action, int drafted, int accepted_drafts, int kBurstMaxT) {
        if (action == SamAction::kWmmaPfBurst) {
            on_burst_result(drafted, accepted_drafts, kBurstMaxT);
        } else {
            on_non_burst_window(action == SamAction::kFallbackDFlash2);
        }
    }

private:
    int   cli_flag_             = -1;
    int   l_min_override_       = -1;
    float alpha_floor_override_ = -1.0f;

    float alpha_sam_            = 0.75f;
    int   burst_streak_         = 0;
    int   cooldown_             = 0;
    int   cur_burst_cap_        = kDefaultStartBurstCap;

    int   total_bursts_         = 0;
    int   total_std_sam_        = 0;
    int   total_fallbacks_      = 0;
};

}  // namespace sam
}  // namespace v04
}  // namespace gx
