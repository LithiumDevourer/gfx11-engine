// src/mtp/df2_ddtree_v045.hpp — gfx11-engine v0.4.5 Stage T1:
// Fork-Calibrated Pairwise DDTree, Exact TP=2/TP=1 Shard LSE Merge, Zero-File Online Session PMI,
// Isolated Host AVX-512 BF16 Bilinear Scorer, Stack-Allocated 64-Entry Max-Heap, 2-Spine Caterpillar
// Canonicalizer & Validator, SAM Prefix Grafting, Draft-Free 23-bit DICE Walk, & QFN VRAM Guard.
//
// Clean-room implementation distilling permissive MIT / Apache-2.0 literature:
//   - DDTree (arXiv:2604.12989, MIT): O(B log B) best-first prefix-closed tree construction
//   - DForkTree (arXiv:2611.12356, Apache-2.0): §4.2 Eq. 4 & §5.5 tail-mass-retaining fork score
//   - Inco AI DFlash-2 (Apache-2.0): low-rank bilinear adjacent-pair selector S_t(a, b)
//   - DICE (arXiv:2611.27891): position-keyed 23-bit SplitMix64 Gumbel-max verification (DIFF == 0)
//
// Guardrails enforced:
//   - GUARDRAILS.md §3.18 (Wave 7D): AVX-512 strictly isolated in standalone `noinline`
//     `target("avx512f,avx512bw,avx512vl,fma,f16c")` functions with `avx512` in symbol name,
//     NO AVX-512DQ intrinsics (uses `_mm512_extractf64x4_pd`), NEVER inside lambdas, runtime
//     CPUID dispatch with 0-ULP bit-identical portable x86-64-v3 scalar fallback.
//   - 0 bytes added to `gx::tp2::Args`, pure C++20 host + HIP compatible (works with or without
//     `__HIPCC__`), 0 heap allocations inside `build_ddtree_host`.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <type_traits>
#include <vector>

#if !defined(__HIP_DEVICE_COMPILE__) && defined(__x86_64__)
#include <immintrin.h>
#endif

// ============================================================================
// Exact Shared ABI (`namespace gx::v045`) — Bit-Identical Across T1, T2, T3
// ============================================================================
#ifndef GX_V045_DYNTREE_TYPES_DEFINED
#define GX_V045_DYNTREE_TYPES_DEFINED
namespace gx { namespace v045 {
static constexpr int kMaxTreeNodes = 32;
static constexpr int kMaxTreeDepth = 15;
static constexpr int kMaxTopK      = 16;
static constexpr int kHeapCap      = 64;

struct alignas(16) DynTreeMeta {
    int32_t  B;                // total nodes in [1..32] (root 0 + B-1 draft nodes)
    int32_t  max_depth;        // max depth[u] in [0..15]
    int32_t  n_spines;         // 1 or 2 for GDN 2-spine caterpillar (or >=1 when unrestricted)
    int32_t  pos0;             // anchor logical position (pos_t[u] = pos0 + depth[u])
    int16_t  par[32];          // parent index in [-1..B-2], par[0] = -1, par[u] < u
    int16_t  depth[32];        // logical depth in [0..15], depth[0] = 0
    uint32_t anc_mask[32];     // bit k is 1 iff k <= u is ancestor of u (incl. k == u)
    int8_t   gdn_src[32];      // 0 = read reg sr[], 1 = read scratch spine1_ssm[]
    int8_t   gdn_dst[32];      // -1 = leaf (no mutate), 0 = update sr[], 1 = write spine1_ssm[]
    int8_t   anc_slot[32][16]; // anc_slot[u][d] = unique ancestor node k of u at depth d, else -1
    int8_t   blk_node[32][5];  // for in-tree block off = b - (pos0>>2) in 0..4, completing node w, else -1
    int32_t  tok[32];          // drafted token id at node u (tok[0] = anchor)
    float    score[32];        // cumulative log-survival sigma(u) (score[0] = 0.0f)
};

struct alignas(16) PathDesc32 {
    int32_t a;                 // accepted length in [1..32]
    int32_t bonus_node;        // final accepted node cur = idx[a - 1]
    int8_t  idx[32];           // strictly ascending topological node indices (idx[0] == 0)
};
}}  // namespace gx::v045
#endif

namespace gx {
namespace v045 {

static_assert(alignof(DynTreeMeta) == 16 && (sizeof(DynTreeMeta) % 16u) == 0u,
              "DynTreeMeta must remain 16-byte aligned");
static_assert(std::is_trivially_copyable_v<DynTreeMeta>,
              "DynTreeMeta must be trivially copyable for mapped H2D upload");
static_assert(alignof(PathDesc32) == 16 && (sizeof(PathDesc32) % 16u) == 0u,
              "PathDesc32 must remain 16-byte aligned");
static_assert(std::is_trivially_copyable_v<PathDesc32>,
              "PathDesc32 must be trivially copyable for mapped H2D upload");

// ============================================================================
// 1. Exact TP=2 / TP=1 Shard LSE Merge
// ============================================================================
// Merges two shard (max_logit, sum_exp) pairs into full-vocabulary log-sum-exp in double.
// Handles TP=1 / empty shard (s1 <= 0 or s0 <= 0) and extreme scales without overflow/underflow.
static inline double merge_shard_lse(float m0, float s0,
                                     float m1 = -INFINITY, float s1 = 0.0f) noexcept {
    const bool has0 = (s0 > 0.0f) && std::isfinite(m0) && std::isfinite(s0);
    const bool has1 = (s1 > 0.0f) && std::isfinite(m1) && std::isfinite(s1);
    if (!has0 && !has1) return -static_cast<double>(INFINITY);
    if (!has1) return static_cast<double>(m0) + std::log(static_cast<double>(s0));
    if (!has0) return static_cast<double>(m1) + std::log(static_cast<double>(s1));
    const double dm0 = static_cast<double>(m0);
    const double dm1 = static_cast<double>(m1);
    const double m = (dm0 >= dm1) ? dm0 : dm1;
    const double sum = static_cast<double>(s0) * std::exp(dm0 - m) +
                       static_cast<double>(s1) * std::exp(dm1 - m);
    return m + std::log(sum);
}

static inline double merge_shard_lse_pair(const float* c0_lse,
                                          const float* c1_lse = nullptr) noexcept {
    const float m0 = c0_lse ? c0_lse[0] : -INFINITY;
    const float s0 = c0_lse ? c0_lse[1] : 0.0f;
    const float m1 = c1_lse ? c1_lse[0] : -INFINITY;
    const float s1 = c1_lse ? c1_lse[1] : 0.0f;
    return merge_shard_lse(m0, s0, m1, s1);
}

// ============================================================================
// 2. Zero-File Online Session Bigram & Trigram-Increment PMI Table
// ============================================================================
struct PmiCfg {
    float lambda_pmi       = 0.15f; // bigram PMI weight when session_len >= min_session_len
    float lambda_tri_spine = 0.15f; // DForkTree §5.5 trigram increment weight on spine
    float lambda_tri_fork  = 0.35f; // DForkTree §5.5 trigram increment weight off-spine
    float clip             = 6.0f;  // symmetric PMI / trigram-increment clip [-6, 6]
    float beta2            = 4.0f;  // bigram backoff smoothing pseudocount
    float beta3            = 4.0f;  // trigram backoff smoothing pseudocount
    int   min_session_len  = 512;   // 0 weight when total_tokens < min_session_len
};

class SessionPmiTable {
public:
    static constexpr uint32_t kCap1  = 1u << 15;       // 32,768 unigram slots (~384 KiB)
    static constexpr uint32_t kMask1 = kCap1 - 1u;
    static constexpr uint32_t kCap2  = 1u << 16;       // 65,536 bigram slots (~1.0 MiB)
    static constexpr uint32_t kMask2 = kCap2 - 1u;
    static constexpr uint32_t kCap3  = 1u << 16;       // 65,536 trigram slots (~1.5 MiB)
    static constexpr uint32_t kMask3 = kCap3 - 1u;
    static constexpr int      kProbe = 8;

    struct Slot1 {
        int32_t  tok   = -1;
        uint32_t count = 0u;
        uint32_t gen   = 0u;
    };

    struct Slot2 {
        uint64_t key   = 0ull;  // ((uint64_t)(uint32_t)a << 32) | (uint32_t)b
        uint32_t count = 0u;
        uint32_t gen   = 0u;
    };

    struct Slot3 {
        uint64_t key_ga = 0ull; // ((uint64_t)(uint32_t)g << 32) | (uint32_t)a
        int32_t  b      = -1;
        uint32_t count  = 0u;
        uint32_t gen    = 0u;
        uint32_t pad    = 0u;
    };

    SessionPmiTable()
        : t1_(kCap1), t2_(kCap2), t3_(kCap3),
          gen_(1u), total_tokens_(0ull), unique_c1_(0u), prev1_(-1), prev2_(-1) {}

    // O(1) generation-stamped reset (zero memset / zero allocations on normal resets).
    void reset() noexcept {
        total_tokens_ = 0ull;
        unique_c1_ = 0u;
        prev1_ = -1;
        prev2_ = -1;
        ++gen_;
        if (gen_ == 0u) {
            std::fill(t1_.begin(), t1_.end(), Slot1{});
            std::fill(t2_.begin(), t2_.end(), Slot2{});
            std::fill(t3_.begin(), t3_.end(), Slot3{});
            gen_ = 1u;
        }
    }

    void push(int32_t tok) noexcept {
        if (tok < 0) return;
        inc1(tok);
        if (prev1_ >= 0) {
            inc2(prev1_, tok);
            if (prev2_ >= 0) {
                inc3(prev2_, prev1_, tok);
            }
        }
        prev2_ = prev1_;
        prev1_ = tok;
        ++total_tokens_;
    }

    void push_span(const int32_t* toks, int n) noexcept {
        if (!toks || n <= 0) return;
        for (int i = 0; i < n; ++i) push(toks[i]);
    }

    uint64_t total_tokens() const noexcept { return total_tokens_; }
    uint32_t unique_unigrams() const noexcept { return unique_c1_; }
    int32_t  last_token() const noexcept { return prev1_; }
    int32_t  prev_last_token() const noexcept { return prev2_; }

    uint32_t count1(int32_t a) const noexcept {
        if (a < 0) return 0u;
        const uint32_t base = static_cast<uint32_t>(mix64(static_cast<uint32_t>(a))) & kMask1;
        for (int pr = 0; pr < kProbe; ++pr) {
            const Slot1& s = t1_[(base + static_cast<uint32_t>(pr)) & kMask1];
            if (s.gen == gen_ && s.tok == a) return s.count;
        }
        return 0u;
    }

    uint32_t count2(int32_t a, int32_t b) const noexcept {
        if (a < 0 || b < 0) return 0u;
        const uint64_t key = pack2(a, b);
        const uint32_t base = static_cast<uint32_t>(mix64(key)) & kMask2;
        for (int pr = 0; pr < kProbe; ++pr) {
            const Slot2& s = t2_[(base + static_cast<uint32_t>(pr)) & kMask2];
            if (s.gen == gen_ && s.key == key) return s.count;
        }
        return 0u;
    }

    uint32_t count3(int32_t g, int32_t a, int32_t b) const noexcept {
        if (g < 0 || a < 0 || b < 0) return 0u;
        const uint64_t kga = pack2(g, a);
        const uint64_t h = mix64(kga ^ mix64(static_cast<uint64_t>(static_cast<uint32_t>(b)) + 0x9e3779b97f4a7c15ull));
        const uint32_t base = static_cast<uint32_t>(h) & kMask3;
        for (int pr = 0; pr < kProbe; ++pr) {
            const Slot3& s = t3_[(base + static_cast<uint32_t>(pr)) & kMask3];
            if (s.gen == gen_ && s.key_ga == kga && s.b == b) return s.count;
        }
        return 0u;
    }

    // Smoothed online bigram PMI: clip(log(P(b | a) / P(b)), -clip, clip).
    // Returns exact 0.0f when `a` has not been seen in session (c1(a) == 0).
    float bigram_pmi(int32_t a, int32_t b,
                     float clip = 6.0f, float beta2 = 4.0f) const noexcept {
        if (total_tokens_ == 0ull || a < 0 || b < 0) return 0.0f;
        const double ca = static_cast<double>(count1(a));
        if (ca <= 0.0) return 0.0f;
        const double cb = static_cast<double>(count1(b));
        const double cab = static_cast<double>(count2(a, b));
        const double p1 = unigram_prob_f64(cb);
        const double b2 = (beta2 > 0.0f) ? static_cast<double>(beta2) : 4.0;
        const double p2 = (cab + b2 * p1) / (ca + b2);
        const double val = std::log(p2 / p1);
        return clamp_f(static_cast<float>(val), -clip, clip);
    }

    // Smoothed online trigram increment: clip(log(P(b | g, a) / P(b | a)), -clip, clip).
    // Returns exact 0.0f when `(g, a)` has not been seen in session (c2(g, a) == 0).
    float trigram_increment(int32_t g, int32_t a, int32_t b,
                            float clip = 6.0f, float beta2 = 4.0f,
                            float beta3 = 4.0f) const noexcept {
        if (total_tokens_ == 0ull || g < 0 || a < 0 || b < 0) return 0.0f;
        const double cga = static_cast<double>(count2(g, a));
        if (cga <= 0.0) return 0.0f;
        const double ca = static_cast<double>(count1(a));
        const double cb = static_cast<double>(count1(b));
        const double cab = static_cast<double>(count2(a, b));
        const double cgab = static_cast<double>(count3(g, a, b));
        const double p1 = unigram_prob_f64(cb);
        const double b2 = (beta2 > 0.0f) ? static_cast<double>(beta2) : 4.0;
        const double b3 = (beta3 > 0.0f) ? static_cast<double>(beta3) : 4.0;
        const double p2 = (cab + b2 * p1) / (ca + b2);
        const double p3 = (cgab + b3 * p2) / (cga + b3);
        const double val = std::log(p3 / p2);
        return clamp_f(static_cast<float>(val), -clip, clip);
    }

    // Combined online session edge bonus for transition (g, a) -> b.
    // Automatically returns 0.0f when session length < cfg.min_session_len (default 512).
    float edge_bonus(int32_t g, int32_t a, int32_t b, bool on_spine,
                     const PmiCfg& cfg = PmiCfg{}) const noexcept {
        if (total_tokens_ < static_cast<uint64_t>(cfg.min_session_len)) return 0.0f;
        float out = 0.0f;
        if (cfg.lambda_pmi != 0.0f && a >= 0 && b >= 0) {
            out += cfg.lambda_pmi * bigram_pmi(a, b, cfg.clip, cfg.beta2);
        }
        const float w_tri = on_spine ? cfg.lambda_tri_spine : cfg.lambda_tri_fork;
        if (w_tri != 0.0f && g >= 0 && a >= 0 && b >= 0) {
            out += w_tri * trigram_increment(g, a, b, cfg.clip, cfg.beta2, cfg.beta3);
        }
        return out;
    }

private:
    static inline uint64_t mix64(uint64_t x) noexcept {
        x += 0x9e3779b97f4a7c15ull;
        x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull;
        x = (x ^ (x >> 27)) * 0x94d049bb133111ebull;
        return x ^ (x >> 31);
    }

    static inline uint64_t pack2(int32_t a, int32_t b) noexcept {
        return (static_cast<uint64_t>(static_cast<uint32_t>(a)) << 32) |
               static_cast<uint64_t>(static_cast<uint32_t>(b));
    }

    static inline float clamp_f(float x, float lo, float hi) noexcept {
        return (x < lo) ? lo : ((x > hi) ? hi : x);
    }

    inline double unigram_prob_f64(double cb) const noexcept {
        const double v_eff = static_cast<double>(unique_c1_ > 64u ? unique_c1_ : 64u);
        return (cb + 0.5) / (static_cast<double>(total_tokens_) + 0.5 * v_eff);
    }

    inline void inc1(int32_t tok) noexcept {
        const uint32_t base = static_cast<uint32_t>(mix64(static_cast<uint32_t>(tok))) & kMask1;
        int victim = 0;
        uint32_t min_cnt = 0xFFFFFFFFu;
        for (int pr = 0; pr < kProbe; ++pr) {
            Slot1& s = t1_[(base + static_cast<uint32_t>(pr)) & kMask1];
            if (s.gen != gen_) {
                s.tok = tok;
                s.count = 1u;
                s.gen = gen_;
                ++unique_c1_;
                return;
            }
            if (s.tok == tok) {
                ++s.count;
                return;
            }
            if (s.count < min_cnt) {
                min_cnt = s.count;
                victim = pr;
            }
        }
        Slot1& v = t1_[(base + static_cast<uint32_t>(victim)) & kMask1];
        v.tok = tok;
        v.count = 1u;
        v.gen = gen_;
    }

    inline void inc2(int32_t a, int32_t b) noexcept {
        const uint64_t key = pack2(a, b);
        const uint32_t base = static_cast<uint32_t>(mix64(key)) & kMask2;
        int victim = 0;
        uint32_t min_cnt = 0xFFFFFFFFu;
        for (int pr = 0; pr < kProbe; ++pr) {
            Slot2& s = t2_[(base + static_cast<uint32_t>(pr)) & kMask2];
            if (s.gen != gen_) {
                s.key = key;
                s.count = 1u;
                s.gen = gen_;
                return;
            }
            if (s.key == key) {
                ++s.count;
                return;
            }
            if (s.count < min_cnt) {
                min_cnt = s.count;
                victim = pr;
            }
        }
        Slot2& v = t2_[(base + static_cast<uint32_t>(victim)) & kMask2];
        v.key = key;
        v.count = 1u;
        v.gen = gen_;
    }

    inline void inc3(int32_t g, int32_t a, int32_t b) noexcept {
        const uint64_t kga = pack2(g, a);
        const uint64_t h = mix64(kga ^ mix64(static_cast<uint64_t>(static_cast<uint32_t>(b)) + 0x9e3779b97f4a7c15ull));
        const uint32_t base = static_cast<uint32_t>(h) & kMask3;
        int victim = 0;
        uint32_t min_cnt = 0xFFFFFFFFu;
        for (int pr = 0; pr < kProbe; ++pr) {
            Slot3& s = t3_[(base + static_cast<uint32_t>(pr)) & kMask3];
            if (s.gen != gen_) {
                s.key_ga = kga;
                s.b = b;
                s.count = 1u;
                s.gen = gen_;
                return;
            }
            if (s.key_ga == kga && s.b == b) {
                ++s.count;
                return;
            }
            if (s.count < min_cnt) {
                min_cnt = s.count;
                victim = pr;
            }
        }
        Slot3& v = t3_[(base + static_cast<uint32_t>(victim)) & kMask3];
        v.key_ga = kga;
        v.b = b;
        v.count = 1u;
        v.gen = gen_;
    }

    std::vector<Slot1> t1_;
    std::vector<Slot2> t2_;
    std::vector<Slot3> t3_;
    uint32_t gen_;
    uint64_t total_tokens_;
    uint32_t unique_c1_;
    int32_t  prev1_;
    int32_t  prev2_;
};

// ============================================================================
// 3. Host AVX-512 Bilinear Selector Scorer (GUARDRAILS §3.18 Wave 7D)
// ============================================================================
// Strictly isolated in standalone `noinline` `target("avx512f,avx512bw,avx512vl,fma,f16c")`
// functions with `avx512` in their symbol name (ZERO AVX-512DQ intrinsics, ZERO lambdas),
// runtime-dispatched via `__builtin_cpu_supports` with a 0-ULP bit-identical portable
// x86-64-v3 scalar fallback (`STRAY_NON_AVX512_SYMS == 0`).

static inline float bf16_to_f32_bits(uint16_t b) noexcept {
    const uint32_t u = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

static inline bool ddtree_cpu_has_avx512() noexcept {
#if !defined(__HIP_DEVICE_COMPILE__) && defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    static const bool has = []() {
        const char* e = std::getenv("GX_DDTREE_NO_AVX512");
        if (e && e[0] == '1') return false;
        return __builtin_cpu_supports("avx512f") &&
               __builtin_cpu_supports("avx512bw") &&
               __builtin_cpu_supports("avx512vl") &&
               __builtin_cpu_supports("fma") &&
               __builtin_cpu_supports("f16c");
    }();
    return has;
#else
    return false;
#endif
}

// 0-ULP bit-identical portable x86-64-v3 scalar implementation (exact 16-lane FMA +
// 16 -> 8 -> 4 -> 2 -> 1 tree reduction matching `ddtree_bilinear_bf16_avx512`).
static inline void ddtree_bilinear_bf16_scalar(const uint16_t* pred_cb,
                                               const uint16_t* succ_cb,
                                               int vocab, int R,
                                               int32_t pred_id, const float* hp,
                                               const int32_t* cand_ids, int K,
                                               float* out_delta) noexcept {
    if (!out_delta || K <= 0) return;
    if (!pred_cb || !succ_cb || !hp || !cand_ids || R <= 0 || R > 512 ||
        pred_id < 0 || pred_id >= vocab) {
        for (int j = 0; j < K; ++j) out_delta[j] = 0.0f;
        return;
    }
    alignas(64) float ah[512];
    const uint16_t* pr = pred_cb + static_cast<size_t>(pred_id) * static_cast<size_t>(R);
    for (int r = 0; r < R; ++r) {
        ah[r] = bf16_to_f32_bits(pr[r]) * hp[r];
    }
    const int r16 = R & ~15;
    for (int j = 0; j < K; ++j) {
        const int32_t cid = cand_ids[j];
        if (cid < 0 || cid >= vocab) {
            out_delta[j] = 0.0f;
            continue;
        }
        const uint16_t* sr = succ_cb + static_cast<size_t>(cid) * static_cast<size_t>(R);
        float acc[16] = {};
        for (int r = 0; r < r16; r += 16) {
            for (int l = 0; l < 16; ++l) {
                acc[l] = std::fmaf(bf16_to_f32_bits(sr[r + l]), ah[r + l], acc[l]);
            }
        }
        float s8[8];
        for (int l = 0; l < 8; ++l) s8[l] = acc[l] + acc[l + 8];
        float s4[4];
        for (int l = 0; l < 4; ++l) s4[l] = s8[l] + s8[l + 4];
        const float s2_0 = s4[0] + s4[2];
        const float s2_1 = s4[1] + s4[3];
        float dot = s2_0 + s2_1;
        for (int r = r16; r < R; ++r) {
            dot = std::fmaf(bf16_to_f32_bits(sr[r]), ah[r], dot);
        }
        out_delta[j] = dot;
    }
}

#if !defined(__HIP_DEVICE_COMPILE__) && defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
__attribute__((noinline, target("avx512f,avx512bw,avx512vl,fma,f16c")))
static void ddtree_bilinear_bf16_avx512(const uint16_t* pred_cb,
                                        const uint16_t* succ_cb,
                                        int vocab, int R,
                                        int32_t pred_id, const float* hp,
                                        const int32_t* cand_ids, int K,
                                        float* out_delta) noexcept {
    if (!out_delta || K <= 0) return;
    if (!pred_cb || !succ_cb || !hp || !cand_ids || R <= 0 || R > 512 ||
        pred_id < 0 || pred_id >= vocab) {
        for (int j = 0; j < K; ++j) out_delta[j] = 0.0f;
        return;
    }
    alignas(64) float ah[512];
    const uint16_t* pr = pred_cb + static_cast<size_t>(pred_id) * static_cast<size_t>(R);
    int r = 0;
    for (; r + 16 <= R; r += 16) {
        __m256i u16 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(pr + r));
        __m512 pf = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(u16), 16));
        __m512 hf = _mm512_loadu_ps(hp + r);
        _mm512_store_ps(ah + r, _mm512_mul_ps(pf, hf));
    }
    for (; r < R; ++r) {
        const uint32_t u = static_cast<uint32_t>(pr[r]) << 16;
        float pf = 0.0f;
        std::memcpy(&pf, &u, sizeof(pf));
        ah[r] = pf * hp[r];
    }

    for (int j = 0; j < K; ++j) {
        const int32_t cid = cand_ids[j];
        if (cid < 0 || cid >= vocab) {
            out_delta[j] = 0.0f;
            continue;
        }
        const uint16_t* sr = succ_cb + static_cast<size_t>(cid) * static_cast<size_t>(R);
        __m512 acc = _mm512_setzero_ps();
        int k = 0;
        for (; k + 16 <= R; k += 16) {
            __m256i u16 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sr + k));
            __m512 sf = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(u16), 16));
            acc = _mm512_fmadd_ps(sf, _mm512_load_ps(ah + k), acc);
        }
        // Strictly NO AVX-512DQ intrinsics (GUARDRAILS §3.1): use `_mm512_extractf64x4_pd`.
        __m256 lo = _mm512_castps512_ps256(acc);
        __m256 hi = _mm256_castpd_ps(_mm512_extractf64x4_pd(_mm512_castps_pd(acc), 1));
        __m256 s8 = _mm256_add_ps(lo, hi);
        __m128 s4 = _mm_add_ps(_mm256_castps256_ps128(s8), _mm256_extractf128_ps(s8, 1));
        s4 = _mm_add_ps(s4, _mm_movehl_ps(s4, s4));
        s4 = _mm_add_ss(s4, _mm_shuffle_ps(s4, s4, 1));
        float dot = _mm_cvtss_f32(s4);
        for (; k < R; ++k) {
            const uint32_t u = static_cast<uint32_t>(sr[k]) << 16;
            float sf = 0.0f;
            std::memcpy(&sf, &u, sizeof(sf));
            dot = std::fmaf(sf, ah[k], dot);
        }
        out_delta[j] = dot;
    }
}
#endif

static inline void ddtree_bilinear_bf16(const uint16_t* pred_cb,
                                        const uint16_t* succ_cb,
                                        int vocab, int R,
                                        int32_t pred_id, const float* hp,
                                        const int32_t* cand_ids, int K,
                                        float* out_delta) noexcept {
#if !defined(__HIP_DEVICE_COMPILE__) && defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    if (ddtree_cpu_has_avx512()) {
        ddtree_bilinear_bf16_avx512(pred_cb, succ_cb, vocab, R, pred_id, hp, cand_ids, K, out_delta);
        return;
    }
#endif
    ddtree_bilinear_bf16_scalar(pred_cb, succ_cb, vocab, R, pred_id, hp, cand_ids, K, out_delta);
}

// Generic bilinear codebook handle supporting BOTH fast BF16 (AVX-512 / scalar)
// AND arbitrary quantized host codebooks via a user-supplied `DequantRowFn` callback.
struct BilinearCodebook {
    using DequantRowFn = void (*)(const uint8_t* row_ptr, uint32_t type, int R,
                                  float* dst, void* ctx);

    const uint16_t* pred_bf16      = nullptr;
    const uint16_t* succ_bf16      = nullptr;
    const uint8_t*  pred_raw       = nullptr;
    const uint8_t*  succ_raw       = nullptr;
    uint32_t        pred_type      = 0u;
    uint32_t        succ_type      = 0u;
    size_t          pred_row_bytes = 0u;
    size_t          succ_row_bytes = 0u;
    DequantRowFn    dequant_fn     = nullptr;
    void*           dequant_ctx    = nullptr;
    int             vocab          = 0;
    int             rank           = 0;

    inline bool valid() const noexcept {
        if (vocab <= 0 || rank <= 0 || rank > 512) return false;
        if (pred_bf16 && succ_bf16) return true;
        return (pred_raw != nullptr && succ_raw != nullptr && dequant_fn != nullptr &&
                pred_row_bytes > 0u && succ_row_bytes > 0u);
    }

    inline void score_candidates(int32_t pred_id, const float* hp,
                                 const int32_t* cand_ids, int K,
                                 float* out_delta) const noexcept {
        if (!out_delta || K <= 0) return;
        if (!valid() || !hp || !cand_ids || pred_id < 0 || pred_id >= vocab) {
            for (int j = 0; j < K; ++j) out_delta[j] = 0.0f;
            return;
        }
        if (pred_bf16 && succ_bf16) {
            ddtree_bilinear_bf16(pred_bf16, succ_bf16, vocab, rank,
                                 pred_id, hp, cand_ids, K, out_delta);
            return;
        }
        float a_row[512];
        float b_row[512];
        float ah[512];
        dequant_fn(pred_raw + static_cast<size_t>(pred_id) * pred_row_bytes,
                   pred_type, rank, a_row, dequant_ctx);
        for (int r = 0; r < rank; ++r) ah[r] = a_row[r] * hp[r];
        const int r16 = rank & ~15;
        for (int j = 0; j < K; ++j) {
            const int32_t cid = cand_ids[j];
            if (cid < 0 || cid >= vocab) {
                out_delta[j] = 0.0f;
                continue;
            }
            dequant_fn(succ_raw + static_cast<size_t>(cid) * succ_row_bytes,
                       succ_type, rank, b_row, dequant_ctx);
            float acc[16] = {};
            for (int r = 0; r < r16; r += 16) {
                for (int l = 0; l < 16; ++l) {
                    acc[l] = std::fmaf(b_row[r + l], ah[r + l], acc[l]);
                }
            }
            float s8[8];
            for (int l = 0; l < 8; ++l) s8[l] = acc[l] + acc[l + 8];
            float s4[4];
            for (int l = 0; l < 4; ++l) s4[l] = s8[l] + s8[l + 4];
            float dot = (s4[0] + s4[2]) + (s4[1] + s4[3]);
            for (int r = r16; r < rank; ++r) dot = std::fmaf(b_row[r], ah[r], dot);
            out_delta[j] = dot;
        }
    }
};

// ============================================================================
// 4. Fork-Calibrated Pairwise Edge Score (DForkTree §4.2 Eq. 4 & §5.5)
// ============================================================================
// Exact unnormalized unary log-marginal:  log_q[j] = U[j] - row_lse <= 0
// Retained tail mass:                     rho = max(0, 1 - sum_j exp(log_q[j]))
// Centered & damped bilinear bonus:       Z_delta = log(sum_j (q_j / Q_topK) * exp(delta_j))
//                                         b_j = lambda_sel * (delta_j - Z_delta) + pmi_bonus[j]
// Tail-mass-retaining log-normalizer:
//     edge_logp[j] = log_q[j] + b_j - log(rho + sum_k q_k * exp(b_k)) <= 0.
static inline void compute_fork_calibrated_edge_logp(const float* unary_u,
                                                     double row_lse,
                                                     const float* delta,
                                                     const float* pmi_bonus,
                                                     int K,
                                                     float lambda_sel,
                                                     float* out_edge_logp) noexcept {
    if (!out_edge_logp || K <= 0) return;
    if (!unary_u || !std::isfinite(row_lse)) {
        for (int j = 0; j < K; ++j) out_edge_logp[j] = -1e30f;
        return;
    }
    const int n = (K <= kMaxTopK) ? K : kMaxTopK;

    double log_q[kMaxTopK];
    double lq_max = -1e300;
    for (int j = 0; j < n; ++j) {
        double lq = static_cast<double>(unary_u[j]) - row_lse;
        if (lq > 0.0) lq = 0.0; // guard tiny FP32 GPU LSE rounding overshoot
        log_q[j] = lq;
        if (lq > lq_max) lq_max = lq;
    }

    double sum_q_shift = 0.0;
    for (int j = 0; j < n; ++j) sum_q_shift += std::exp(log_q[j] - lq_max);
    if (!(sum_q_shift > 0.0) || !std::isfinite(sum_q_shift)) {
        for (int j = 0; j < n; ++j) out_edge_logp[j] = -1e30f;
        return;
    }
    const double log_Q_topK = lq_max + std::log(sum_q_shift);
    // Exact retained tail mass: rho = max(0, 1 - Q_topK), using -expm1 for full precision near 1.
    const double rho = (log_Q_topK < 0.0) ? (-std::expm1(log_Q_topK)) : 0.0;

    // Centered conditional log-expectation of bilinear delta under q_j / Q_topK.
    double z_delta = 0.0;
    const bool use_sel = (delta != nullptr && lambda_sel != 0.0f);
    if (use_sel) {
        double t_max = -1e300;
        double t_val[kMaxTopK];
        for (int j = 0; j < n; ++j) {
            const double tv = log_q[j] + static_cast<double>(delta[j]);
            t_val[j] = tv;
            if (tv > t_max) t_max = tv;
        }
        double sum_t = 0.0;
        for (int j = 0; j < n; ++j) sum_t += std::exp(t_val[j] - t_max);
        z_delta = (t_max + std::log(sum_t)) - log_Q_topK;
    }

    double u_val[kMaxTopK];
    double u_max = -1e300;
    for (int j = 0; j < n; ++j) {
        double bj = 0.0;
        if (use_sel) bj += static_cast<double>(lambda_sel) * (static_cast<double>(delta[j]) - z_delta);
        if (pmi_bonus) bj += static_cast<double>(pmi_bonus[j]);
        const double uv = log_q[j] + bj;
        u_val[j] = uv;
        if (uv > u_max) u_max = uv;
    }

    // Tail-mass-retaining log-normalizer: log(rho + sum_k exp(log_q[k] + b_k)).
    double log_Z = 0.0;
    if (rho > 0.0) {
        const double log_rho = std::log(rho);
        const double m = (u_max >= log_rho) ? u_max : log_rho;
        double sum_e = std::exp(log_rho - m);
        for (int j = 0; j < n; ++j) sum_e += std::exp(u_val[j] - m);
        log_Z = m + std::log(sum_e);
    } else {
        double sum_e = 0.0;
        for (int j = 0; j < n; ++j) sum_e += std::exp(u_val[j] - u_max);
        log_Z = u_max + std::log(sum_e);
    }

    for (int j = 0; j < n; ++j) {
        float lp = static_cast<float>(u_val[j] - log_Z);
        if (lp > 0.0f) lp = 0.0f; // guarantee monotonic non-increasing sigma(u)
        out_edge_logp[j] = lp;
    }
}

// ============================================================================
// 5. Canonical 2-Spine Topological Ordering & Formal Validator
// ============================================================================
static inline void fill_dyntree_anc_and_blk(DynTreeMeta& meta) noexcept {
    const int B = meta.B;
    int max_d = 0;
    for (int u = 0; u < B; ++u) {
        meta.depth[u] = (u == 0) ? 0 : static_cast<int16_t>(meta.depth[meta.par[u]] + 1);
        if (meta.depth[u] > max_d) max_d = meta.depth[u];
        meta.anc_mask[u] = ((u == 0) ? 0u : meta.anc_mask[meta.par[u]]) | (1u << u);
        for (int d = 0; d < 16; ++d) meta.anc_slot[u][d] = static_cast<int8_t>(-1);
        for (int o = 0; o < 5; ++o) meta.blk_node[u][o] = static_cast<int8_t>(-1);
        const int b0 = meta.pos0 >> 2;
        for (int k = u; k >= 0; k = meta.par[k]) {
            const int dk = meta.depth[k];
            if (dk >= 0 && dk < 16) meta.anc_slot[u][dk] = static_cast<int8_t>(k);
            const int pos_k = meta.pos0 + dk;
            if (pos_k == 0 || (pos_k & 3) == 3) {
                const int off = (pos_k >> 2) - b0;
                if (off >= 0 && off < 5) meta.blk_node[u][off] = static_cast<int8_t>(k);
            }
        }
    }
    meta.max_depth = max_d;
    for (int u = B; u < kMaxTreeNodes; ++u) {
        meta.par[u] = static_cast<int16_t>(-1);
        meta.depth[u] = 0;
        meta.anc_mask[u] = 0u;
        meta.gdn_src[u] = 0;
        meta.gdn_dst[u] = static_cast<int8_t>(-1);
        meta.tok[u] = -1;
        meta.score[u] = -INFINITY;
        for (int d = 0; d < 16; ++d) meta.anc_slot[u][d] = static_cast<int8_t>(-1);
        for (int o = 0; o < 5; ++o) meta.blk_node[u][o] = static_cast<int8_t>(-1);
    }
}

// Reorders any valid rooted tree in `meta` into canonical 2-spine topological order (when
// `n_int_leaves <= 2`) so Spine 0 steps emit `(s0[i], leaves(s0[i]), s1[0] if forking at s0[i],
// s0[i+1])`, followed by Spine 1 steps `(leaves(s1[j]), s1[j+1])`, and populates `par[]`,
// `depth[]`, `anc_mask[]`, `gdn_src[]`, `gdn_dst[]`, `anc_slot[][]`, `blk_node[][]`.
// Returns false if the tree is malformed or if `require_2spine && n_spines > 2`.
static inline bool canonicalize_dyntree_meta(DynTreeMeta& meta,
                                             bool require_2spine = true) noexcept {
    const int B = meta.B;
    if (B < 1 || B > kMaxTreeNodes || meta.pos0 < 0 || meta.par[0] != -1) return false;

    // 1. Validate parent pointers & acyclicity, compute raw depths and internal-node tree T_int.
    int raw_depth[kMaxTreeNodes];
    bool has_child[kMaxTreeNodes] = {};
    for (int u = 0; u < B; ++u) {
        if (u > 0 && (meta.par[u] < 0 || meta.par[u] >= B || meta.par[u] == u)) return false;
        if (u > 0) has_child[meta.par[u]] = true;
    }
    for (int u = 0; u < B; ++u) {
        int cur = u;
        int d = 0;
        while (cur > 0) {
            cur = meta.par[cur];
            ++d;
            if (d > kMaxTreeDepth || cur < 0 || cur >= B) return false;
        }
        if (cur != 0) return false;
        raw_depth[u] = d;
    }

    bool in_int[kMaxTreeNodes] = {};
    int int_child_cnt[kMaxTreeNodes] = {};
    in_int[0] = true;
    for (int u = 1; u < B; ++u) {
        if (has_child[u]) {
            in_int[u] = true;
            ++int_child_cnt[meta.par[u]];
        }
    }

    int int_leaves[kMaxTreeNodes];
    int n_int_leaves = 0;
    for (int u = 0; u < B; ++u) {
        if (in_int[u] && int_child_cnt[u] == 0) int_leaves[n_int_leaves++] = u;
    }
    if (n_int_leaves < 1) return false;
    meta.n_spines = n_int_leaves;

    if (n_int_leaves > 2) {
        if (require_2spine) return false;
        // Unrestricted non-GDN mode: ensure topological order (depth-major stable sort).
        int old_of_new[kMaxTreeNodes];
        int new_of_old[kMaxTreeNodes];
        int emit = 0;
        for (int d = 0; d <= kMaxTreeDepth; ++d) {
            for (int u = 0; u < B; ++u) {
                if (raw_depth[u] == d) {
                    old_of_new[emit] = u;
                    new_of_old[u] = emit;
                    ++emit;
                }
            }
        }
        if (emit != B) return false;
        int16_t orig_par[kMaxTreeNodes];
        int32_t orig_tok[kMaxTreeNodes];
        float   orig_sc[kMaxTreeNodes];
        for (int u = 0; u < B; ++u) {
            orig_par[u] = meta.par[u];
            orig_tok[u] = meta.tok[u];
            orig_sc[u]  = meta.score[u];
        }
        for (int nu = 0; nu < B; ++nu) {
            const int ou = old_of_new[nu];
            meta.par[nu] = (ou == 0) ? static_cast<int16_t>(-1)
                                     : static_cast<int16_t>(new_of_old[orig_par[ou]]);
            meta.tok[nu] = orig_tok[ou];
            meta.score[nu] = orig_sc[ou];
            meta.gdn_src[nu] = 0;
            meta.gdn_dst[nu] = static_cast<int8_t>(-1);
        }
        fill_dyntree_anc_and_blk(meta);
        return true;
    }

    // 2. Extract Spine 0 (s0[0..L0]) and optional Spine 1 (s1[0..L1]).
    int s0[kMaxTreeNodes];
    int L0 = 0;
    int s1[kMaxTreeNodes];
    int L1 = -1;
    bool on_s0[kMaxTreeNodes] = {};

    int e0 = int_leaves[0];
    int e1 = (n_int_leaves == 2) ? int_leaves[1] : -1;
    if (n_int_leaves == 2) {
        // Prefer the deeper (or higher-scoring / lower-index) spine as primary register Spine 0.
        if (raw_depth[e1] > raw_depth[e0] ||
            (raw_depth[e1] == raw_depth[e0] && meta.score[e1] > meta.score[e0])) {
            const int tmp = e0;
            e0 = e1;
            e1 = tmp;
        }
    }

    {
        int rev[kMaxTreeNodes];
        int cnt = 0;
        for (int cur = e0; cur >= 0; cur = meta.par[cur]) rev[cnt++] = cur;
        L0 = cnt - 1;
        for (int i = 0; i < cnt; ++i) {
            s0[i] = rev[cnt - 1 - i];
            on_s0[s0[i]] = true;
        }
    }
    if (e1 >= 0) {
        int rev[kMaxTreeNodes];
        int cnt = 0;
        for (int cur = e1; cur >= 0 && !on_s0[cur]; cur = meta.par[cur]) rev[cnt++] = cur;
        if (cnt <= 0) return false;
        L1 = cnt - 1;
        for (int j = 0; j < cnt; ++j) s1[j] = rev[cnt - 1 - j];
    }

    // 3. Emit canonical 2-spine permutation & exact GDN register/scratch state transitions.
    int old_of_new[kMaxTreeNodes];
    int new_of_old[kMaxTreeNodes];
    int8_t new_src[kMaxTreeNodes];
    int8_t new_dst[kMaxTreeNodes];
    int emit = 0;

    auto emit_node = [&](int old_u, int8_t src, int8_t dst) {
        old_of_new[emit] = old_u;
        new_of_old[old_u] = emit;
        new_src[emit] = src;
        new_dst[emit] = dst;
        ++emit;
    };

    // Spine 0 pass: s0[i], then all leaves of s0[i], then s1[0] if Spine 1 forks at s0[i].
    for (int i = 0; i <= L0; ++i) {
        const int u = s0[i];
        emit_node(u, static_cast<int8_t>(0), static_cast<int8_t>(0));
        // Emit leaf children of u in descending score (tie-break ascending token ID) order.
        int leaves[kMaxTreeNodes];
        int nl = 0;
        for (int v = 1; v < B; ++v) {
            if (meta.par[v] == u && !in_int[v]) leaves[nl++] = v;
        }
        for (int a = 1; a < nl; ++a) {
            const int key = leaves[a];
            int b = a - 1;
            while (b >= 0 && (meta.score[leaves[b]] < meta.score[key] ||
                              (meta.score[leaves[b]] == meta.score[key] &&
                               meta.tok[leaves[b]] > meta.tok[key]))) {
                leaves[b + 1] = leaves[b];
                --b;
            }
            leaves[b + 1] = key;
        }
        for (int k = 0; k < nl; ++k) {
            emit_node(leaves[k], static_cast<int8_t>(0), static_cast<int8_t>(-1));
        }
        if (L1 >= 0 && meta.par[s1[0]] == u) {
            emit_node(s1[0], static_cast<int8_t>(0), static_cast<int8_t>(1));
        }
    }

    // Spine 1 pass: for each j = 0..L1, emit leaves of s1[j], then advance to s1[j+1].
    for (int j = 0; j <= L1; ++j) {
        const int u = s1[j];
        int leaves[kMaxTreeNodes];
        int nl = 0;
        for (int v = 1; v < B; ++v) {
            if (meta.par[v] == u && !in_int[v]) leaves[nl++] = v;
        }
        for (int a = 1; a < nl; ++a) {
            const int key = leaves[a];
            int b = a - 1;
            while (b >= 0 && (meta.score[leaves[b]] < meta.score[key] ||
                              (meta.score[leaves[b]] == meta.score[key] &&
                               meta.tok[leaves[b]] > meta.tok[key]))) {
                leaves[b + 1] = leaves[b];
                --b;
            }
            leaves[b + 1] = key;
        }
        for (int k = 0; k < nl; ++k) {
            emit_node(leaves[k], static_cast<int8_t>(1), static_cast<int8_t>(-1));
        }
        if (j + 1 <= L1) {
            emit_node(s1[j + 1], static_cast<int8_t>(1), static_cast<int8_t>(1));
        }
    }

    if (emit != B) return false;

    int16_t orig_par[kMaxTreeNodes];
    int32_t orig_tok[kMaxTreeNodes];
    float   orig_sc[kMaxTreeNodes];
    for (int u = 0; u < B; ++u) {
        orig_par[u] = meta.par[u];
        orig_tok[u] = meta.tok[u];
        orig_sc[u]  = meta.score[u];
    }
    for (int nu = 0; nu < B; ++nu) {
        const int ou = old_of_new[nu];
        meta.par[nu] = (ou == 0) ? static_cast<int16_t>(-1)
                                 : static_cast<int16_t>(new_of_old[orig_par[ou]]);
        meta.tok[nu] = orig_tok[ou];
        meta.score[nu] = orig_sc[ou];
        meta.gdn_src[nu] = new_src[nu];
        meta.gdn_dst[nu] = new_dst[nu];
    }
    fill_dyntree_anc_and_blk(meta);
    return true;
}

// Formally verifies topological ordering, exact `anc_mask`, `anc_slot`, `blk_node`,
// sibling token uniqueness, and (when `require_2spine`) exact live `(s0_owner, s1_owner)`
// GDN state-machine correctness for every `u = 0..B-1`.
static inline bool validate_dyntree_meta(const DynTreeMeta& meta,
                                         bool require_2spine = true) noexcept {
    if (meta.B < 1 || meta.B > kMaxTreeNodes) return false;
    if (meta.max_depth < 0 || meta.max_depth > kMaxTreeDepth) return false;
    if (meta.pos0 < 0) return false;
    if (meta.par[0] != -1 || meta.depth[0] != 0 || meta.anc_mask[0] != 1u) return false;

    int max_d = 0;
    const int b0 = meta.pos0 >> 2;
    for (int u = 0; u < meta.B; ++u) {
        if (u > 0) {
            if (meta.par[u] < 0 || meta.par[u] >= u) return false;
            if (meta.depth[u] != meta.depth[meta.par[u]] + 1) return false;
            // Sibling token uniqueness guarantees deterministic unique-child walk.
            for (int v = 1; v < u; ++v) {
                if (meta.par[v] == meta.par[u] && meta.tok[v] == meta.tok[u]) return false;
            }
        }
        if (meta.depth[u] < 0 || meta.depth[u] > meta.max_depth) return false;
        if (meta.depth[u] > max_d) max_d = meta.depth[u];

        uint32_t exp_mask = 0u;
        int8_t exp_anc[16];
        int8_t exp_blk[5];
        for (int d = 0; d < 16; ++d) exp_anc[d] = static_cast<int8_t>(-1);
        for (int o = 0; o < 5; ++o) exp_blk[o] = static_cast<int8_t>(-1);

        int steps = 0;
        for (int k = u; k >= 0; k = meta.par[k]) {
            if (++steps > meta.B) return false;
            exp_mask |= (1u << k);
            const int dk = meta.depth[k];
            if (dk < 0 || dk >= 16) return false;
            exp_anc[dk] = static_cast<int8_t>(k);
            const int pos_k = meta.pos0 + dk;
            if (pos_k == 0 || (pos_k & 3) == 3) {
                const int off = (pos_k >> 2) - b0;
                if (off < 0 || off >= 5) return false;
                exp_blk[off] = static_cast<int8_t>(k);
            }
        }
        if (meta.anc_mask[u] != exp_mask) return false;
        for (int d = 0; d < 16; ++d) {
            if (meta.anc_slot[u][d] != exp_anc[d]) return false;
        }
        for (int o = 0; o < 5; ++o) {
            if (meta.blk_node[u][o] != exp_blk[o]) return false;
        }
    }
    if (max_d != meta.max_depth) return false;

    if (require_2spine) {
        if (meta.n_spines < 1 || meta.n_spines > 2) return false;
        int owner[2] = {-1, -2};
        for (int u = 0; u < meta.B; ++u) {
            const int src = static_cast<int>(meta.gdn_src[u]);
            const int dst = static_cast<int>(meta.gdn_dst[u]);
            if (src != 0 && src != 1) return false;
            if (dst != -1 && dst != 0 && dst != 1) return false;
            if (meta.n_spines == 1 && (src == 1 || dst == 1)) return false;
            if (owner[src] != static_cast<int>(meta.par[u])) return false;
            if (dst == 0 || dst == 1) owner[dst] = u;
        }
    }
    return true;
}

// ============================================================================
// 6. Stack-Allocated 64-Entry Max-Heap `build_ddtree_host` & SAM Grafting
// ============================================================================
using AdmitFn = bool (*)(float sigma, int cur_B, int depth, void* ctx);

struct DDTreeCfg {
    int    budget_B            = 16;      // target node count in [1..32]
    int    max_spines          = 2;       // 2 for GDN models (Spec::kGdnLayers > 0), 32 unrestricted
    float  lambda_sel          = 0.50f;   // bilinear selector damping weight
    bool   enable_pmi          = true;    // online session bigram + trigram increment bonus
    PmiCfg pmi_cfg             = {};      // online session PMI parameters
    bool   enable_sam_graft    = true;    // graft medium-confidence SAM chain as spine 1..sam_n
    int    sam_min_mlen        = 6;       // minimum SAM backward match length to graft
    int    sam_min_len         = 3;       // minimum SAM prefix length to graft
    int    sam_max_len         = 8;       // maximum SAM prefix length to graft
    float  sam_step_floor_logp = -0.10536051565782628f; // log(0.90) floor per grafted SAM step
    bool   canonicalize        = true;    // canonicalize into 2-spine GDN order & fill all tables
};

struct DDTreeInput {
    int32_t                 anchor      = 0;
    int32_t                 prev_anchor = -1; // grandparent token x_{pos0 - 1} for depth-1 trigram
    int32_t                 pos0        = 0;
    int                     n_draft     = 0;  // draft layers available in [0..15]
    int                     top_k       = 16; // candidates per draft layer in [1..16]
    const float*            unary16     = nullptr; // [n_draft][16] raw unary logits
    const int32_t*          cand16      = nullptr; // [n_draft][16] global token IDs (<0 invalid)
    const double*           row_lse     = nullptr; // [n_draft] exact full-vocab LSE (f64)
    const float*            row_lse_f32 = nullptr; // [n_draft] optional f32 fallback if row_lse==null
    const float*            hp_host     = nullptr; // [n_draft][codebook->rank]
    const BilinearCodebook* codebook    = nullptr; // optional bilinear codebook
    const SessionPmiTable*  pmi         = nullptr; // optional zero-file online PMI table
    const int32_t*          sam_toks    = nullptr; // optional SAM suffix continuation tokens
    int                     sam_n       = 0;
    int                     sam_mlen    = 0;
    AdmitFn                 admit_fn    = nullptr; // optional cold-tier pruning admission gate
    void*                   admit_ctx   = nullptr;
};

namespace detail {

struct HeapNode {
    float   score;
    int16_t parent;
    int16_t depth;
    int16_t rank;
    int32_t tok;
};

// Deterministic total order: highest score -> smaller depth -> lower parent -> lower rank -> smaller tok.
static inline bool heap_better(const HeapNode& a, const HeapNode& b) noexcept {
    if (a.score != b.score) return a.score > b.score;
    if (a.depth != b.depth) return a.depth < b.depth;
    if (a.parent != b.parent) return a.parent < b.parent;
    if (a.rank != b.rank) return a.rank < b.rank;
    return a.tok < b.tok;
}

struct StackMaxHeap64 {
    HeapNode data[kHeapCap];
    int      sz = 0;

    inline bool empty() const noexcept { return sz <= 0; }

    inline bool push(const HeapNode& x) noexcept {
        if (sz >= kHeapCap) return false;
        int i = sz++;
        data[i] = x;
        while (i > 0) {
            const int p = (i - 1) >> 1;
            if (!heap_better(data[i], data[p])) break;
            const HeapNode tmp = data[p];
            data[p] = data[i];
            data[i] = tmp;
            i = p;
        }
        return true;
    }

    inline HeapNode pop() noexcept {
        const HeapNode top = data[0];
        --sz;
        if (sz > 0) {
            data[0] = data[sz];
            int i = 0;
            while (true) {
                const int l = (i << 1) + 1;
                const int r = l + 1;
                int best = i;
                if (l < sz && heap_better(data[l], data[best])) best = l;
                if (r < sz && heap_better(data[r], data[best])) best = r;
                if (best == i) break;
                const HeapNode tmp = data[i];
                data[i] = data[best];
                data[best] = tmp;
                i = best;
            }
        }
        return top;
    }
};

// Scores & sorts valid unique candidates at draft layer `d_idx = depth - 1` for parent node `p`,
// optionally excluding `skip_tok` (e.g., an already-grafted SAM child) and returning the
// calibrated log-prob of `skip_tok` via `*out_skip_logp` if present.
static inline int expand_parent_children(const DDTreeInput& in, const DDTreeCfg& cfg,
                                         int d_idx, int32_t grand_tok, int32_t parent_tok,
                                         bool parent_on_spine, int32_t skip_tok,
                                         int32_t* out_tok, float* out_logp,
                                         float* out_skip_logp) noexcept {
    if (out_skip_logp) *out_skip_logp = -INFINITY;
    if (d_idx < 0 || d_idx >= in.n_draft || !in.unary16 || !in.cand16) return 0;

    const int K_lim = (in.top_k < kMaxTopK) ? in.top_k : kMaxTopK;
    const float* u_row = in.unary16 + static_cast<size_t>(d_idx) * kMaxTopK;
    const int32_t* c_row = in.cand16 + static_cast<size_t>(d_idx) * kMaxTopK;

    float   u_clean[kMaxTopK];
    int32_t c_clean[kMaxTopK];
    int K = 0;
    for (int j = 0; j < K_lim; ++j) {
        const int32_t cid = c_row[j];
        if (cid < 0) continue;
        bool dup = false;
        for (int q = 0; q < K; ++q) {
            if (c_clean[q] == cid) { dup = true; break; }
        }
        if (dup) continue;
        u_clean[K] = u_row[j];
        c_clean[K] = cid;
        ++K;
    }
    if (K <= 0) return 0;

    double lse = -static_cast<double>(INFINITY);
    if (in.row_lse) {
        lse = in.row_lse[d_idx];
    } else if (in.row_lse_f32) {
        lse = static_cast<double>(in.row_lse_f32[d_idx]);
    } else {
        // Fallback when caller provides no external full-vocab LSE: log-sum-exp over candidates.
        double mx = static_cast<double>(u_clean[0]);
        for (int j = 1; j < K; ++j) {
            if (static_cast<double>(u_clean[j]) > mx) mx = static_cast<double>(u_clean[j]);
        }
        double sm = 0.0;
        for (int j = 0; j < K; ++j) sm += std::exp(static_cast<double>(u_clean[j]) - mx);
        lse = mx + std::log(sm);
    }

    float delta_buf[kMaxTopK];
    const float* delta_ptr = nullptr;
    if (cfg.lambda_sel != 0.0f && in.codebook && in.codebook->valid() && in.hp_host) {
        const float* hp = in.hp_host + static_cast<size_t>(d_idx) * static_cast<size_t>(in.codebook->rank);
        in.codebook->score_candidates(parent_tok, hp, c_clean, K, delta_buf);
        delta_ptr = delta_buf;
    }

    float pmi_buf[kMaxTopK];
    const float* pmi_ptr = nullptr;
    if (cfg.enable_pmi && in.pmi &&
        in.pmi->total_tokens() >= static_cast<uint64_t>(cfg.pmi_cfg.min_session_len)) {
        for (int j = 0; j < K; ++j) {
            pmi_buf[j] = in.pmi->edge_bonus(grand_tok, parent_tok, c_clean[j],
                                            parent_on_spine, cfg.pmi_cfg);
        }
        pmi_ptr = pmi_buf;
    }

    float edge_lp[kMaxTopK];
    compute_fork_calibrated_edge_logp(u_clean, lse, delta_ptr, pmi_ptr, K, cfg.lambda_sel, edge_lp);

    // Filter out `skip_tok` (if grafted via SAM) and sort descending by (edge_lp DESC, tok ASC).
    int out_n = 0;
    for (int j = 0; j < K; ++j) {
        if (skip_tok >= 0 && c_clean[j] == skip_tok) {
            if (out_skip_logp) *out_skip_logp = edge_lp[j];
            continue;
        }
        out_tok[out_n] = c_clean[j];
        out_logp[out_n] = edge_lp[j];
        ++out_n;
    }
    for (int a = 1; a < out_n; ++a) {
        const int32_t kt = out_tok[a];
        const float   kl = out_logp[a];
        int b = a - 1;
        while (b >= 0 && (out_logp[b] < kl || (out_logp[b] == kl && out_tok[b] > kt))) {
            out_tok[b + 1] = out_tok[b];
            out_logp[b + 1] = out_logp[b];
            --b;
        }
        out_tok[b + 1] = kt;
        out_logp[b + 1] = kl;
    }
    return out_n;
}

}  // namespace detail

// Computes the effective SAM prefix graft length (0 if criteria are not met).
static inline int compute_sam_graft_len(const DDTreeInput& in, const DDTreeCfg& cfg,
                                        int budget_B, int n_draft) noexcept {
    if (!cfg.enable_sam_graft || !in.sam_toks) return 0;
    if (in.sam_mlen < cfg.sam_min_mlen) return 0;
    if (in.sam_n < cfg.sam_min_len) return 0;
    int g = in.sam_n;
    if (g > cfg.sam_max_len) g = cfg.sam_max_len;
    if (g > budget_B - 1) g = budget_B - 1;
    if (g > kMaxTreeDepth) g = kMaxTreeDepth;
    // Allow grafting even when n_draft < g (0 ms draft mode), but cap at kMaxTreeDepth.
    (void)n_draft;
    // Reject invalid negative token IDs in the prefix.
    int valid_g = 0;
    while (valid_g < g && in.sam_toks[valid_g] >= 0) ++valid_g;
    return (valid_g >= cfg.sam_min_len) ? valid_g : 0;
}

// Standalone SAM prefix grafting helper: places `sam_toks[0..g-1]` as spine nodes `1..g`
// in `meta` (after root `0 = anchor`) and returns the grafted count `g`.
static inline int graft_sam_prefix(int32_t anchor, int32_t pos0,
                                   const int32_t* sam_toks, int sam_n, int sam_mlen,
                                   int budget_B, const DDTreeCfg& cfg,
                                   DynTreeMeta& meta) noexcept {
    DDTreeInput tmp{};
    tmp.anchor = anchor;
    tmp.pos0 = pos0;
    tmp.sam_toks = sam_toks;
    tmp.sam_n = sam_n;
    tmp.sam_mlen = sam_mlen;
    const int g = compute_sam_graft_len(tmp, cfg, budget_B, kMaxTreeDepth);
    meta.pos0 = pos0;
    meta.B = 1 + g;
    meta.par[0] = static_cast<int16_t>(-1);
    meta.tok[0] = anchor;
    meta.score[0] = 0.0f;
    float sc = 0.0f;
    for (int i = 0; i < g; ++i) {
        const float step_lp = (cfg.sam_step_floor_logp <= 0.0f) ? cfg.sam_step_floor_logp : 0.0f;
        sc += step_lp;
        meta.par[i + 1] = static_cast<int16_t>(i);
        meta.tok[i + 1] = sam_toks[i];
        meta.score[i + 1] = sc;
    }
    if (cfg.canonicalize) {
        (void)canonicalize_dyntree_meta(meta, cfg.max_spines <= 2);
    } else {
        meta.n_spines = 1;
        for (int u = 0; u < meta.B; ++u) {
            meta.gdn_src[u] = 0;
            meta.gdn_dst[u] = (u + 1 < meta.B || u == 0) ? static_cast<int8_t>(0)
                                                         : static_cast<int8_t>(-1);
        }
        fill_dyntree_anc_and_blk(meta);
    }
    return g;
}

#ifndef GX_V045_DDTREE_BUILDER_DEFINED
#define GX_V045_DDTREE_BUILDER_DEFINED 1
#endif

// Builds an optimal prefix-closed Fork-Calibrated DDTree of size <= cfg.budget_B using a
// stack-allocated 64-entry binary max-heap (ZERO heap allocations!), enforcing the exact
// 2-spine caterpillar invariant when `cfg.max_spines == 2` and canonicalizing `out_meta`.
static inline bool build_ddtree_host(const DDTreeInput& in, const DDTreeCfg& cfg,
                                     DynTreeMeta& out_meta) noexcept {
    int budget_B = cfg.budget_B;
    if (budget_B < 1) budget_B = 1;
    if (budget_B > kMaxTreeNodes) budget_B = kMaxTreeNodes;

    int n_draft = in.n_draft;
    if (n_draft < 0) n_draft = 0;
    if (n_draft > kMaxTreeDepth) n_draft = kMaxTreeDepth;

    const int max_spines = (cfg.max_spines < 1) ? 1 : cfg.max_spines;
    const bool enforce_2spine = (max_spines <= 2);

    // Stack-only state (0 heap allocations).
    int16_t par[kMaxTreeNodes];
    int16_t depth[kMaxTreeNodes];
    int32_t tok[kMaxTreeNodes];
    float   score[kMaxTreeNodes];
    bool    is_on_spine[kMaxTreeNodes] = {};
    bool    in_int[kMaxTreeNodes] = {};
    int     int_deg[kMaxTreeNodes] = {};
    int32_t child_tok[kMaxTreeNodes][kMaxTopK];
    float   child_logp[kMaxTreeNodes][kMaxTopK];
    int     child_cnt[kMaxTreeNodes] = {};
    bool    children_expanded[kMaxTreeNodes] = {};

    // Root node 0 = verified anchor token.
    int cur_B = 1;
    par[0] = static_cast<int16_t>(-1);
    depth[0] = 0;
    tok[0] = in.anchor;
    score[0] = 0.0f;
    is_on_spine[0] = true;
    in_int[0] = true;
    int n_spines = 1;

    detail::StackMaxHeap64 heap;

    // Optional SAM prefix grafting: places SAM chain at nodes 1..sam_g and seeds slack heap.
    const int sam_g = compute_sam_graft_len(in, cfg, budget_B, n_draft);
    const float sam_floor = (cfg.sam_step_floor_logp <= 0.0f) ? cfg.sam_step_floor_logp : 0.0f;

    if (sam_g > 0) {
        for (int s = 0; s < sam_g; ++s) {
            const int p = s; // parent node index (0..sam_g-1)
            const int u = s + 1;
            const int32_t grand = (p == 0) ? in.prev_anchor : tok[par[p]];
            float grafted_lp = -INFINITY;
            if (p < n_draft) {
                child_cnt[p] = detail::expand_parent_children(
                    in, cfg, p, grand, tok[p], true, in.sam_toks[s],
                    child_tok[p], child_logp[p], &grafted_lp);
                children_expanded[p] = true;
            }
            const float step_lp = (std::isfinite(grafted_lp) && grafted_lp > sam_floor)
                                      ? grafted_lp
                                      : sam_floor;
            par[u] = static_cast<int16_t>(p);
            depth[u] = static_cast<int16_t>(u);
            tok[u] = in.sam_toks[s];
            score[u] = score[p] + step_lp;
            is_on_spine[u] = true;
            ++cur_B;

            // Update T_int incrementally as each SAM node gains a child.
            if (!in_int[p]) {
                in_int[p] = true;
                ++int_deg[par[p]];
            }
            // Push best non-SAM fork child of p onto heap so slack lanes explore spine forks.
            if (child_cnt[p] > 0) {
                detail::HeapNode hn{};
                hn.score = score[p] + child_logp[p][0];
                hn.parent = static_cast<int16_t>(p);
                hn.depth = static_cast<int16_t>(depth[p] + 1);
                hn.rank = 0;
                hn.tok = child_tok[p][0];
                (void)heap.push(hn);
            }
        }
        // Expand SAM tip (u = sam_g) if within draft depth.
        if (sam_g < n_draft) {
            const int u = sam_g;
            const int32_t grand = tok[par[u]];
            child_cnt[u] = detail::expand_parent_children(
                in, cfg, u, grand, tok[u], true, -1,
                child_tok[u], child_logp[u], nullptr);
            children_expanded[u] = true;
            if (child_cnt[u] > 0) {
                detail::HeapNode hn{};
                hn.score = score[u] + child_logp[u][0];
                hn.parent = static_cast<int16_t>(u);
                hn.depth = static_cast<int16_t>(depth[u] + 1);
                hn.rank = 0;
                hn.tok = child_tok[u][0];
                (void)heap.push(hn);
            }
        }
    } else if (n_draft > 0 && budget_B > 1) {
        // Standard DDTree start: expand root 0 children at depth 1 (d_idx = 0).
        child_cnt[0] = detail::expand_parent_children(
            in, cfg, 0, in.prev_anchor, in.anchor, true, -1,
            child_tok[0], child_logp[0], nullptr);
        children_expanded[0] = true;
        if (child_cnt[0] > 0) {
            detail::HeapNode hn{};
            hn.score = child_logp[0][0];
            hn.parent = 0;
            hn.depth = 1;
            hn.rank = 0;
            hn.tok = child_tok[0][0];
            (void)heap.push(hn);
        }
    }

    // Best-first O(B log B) max-heap expansion.
    while (!heap.empty() && cur_B < budget_B) {
        const detail::HeapNode top = heap.pop();
        const int p = static_cast<int>(top.parent);

        // Optional cold-tier admission gate (T3).
        if (in.admit_fn && !in.admit_fn(top.score, cur_B, static_cast<int>(top.depth), in.admit_ctx)) {
            continue;
        }

        // Exact dynamic 2-spine caterpillar guard:
        // Adding a first child to leaf p promotes p into T_int; if gp = par[p] already has
        // int_deg[gp] >= 1, this opens a new spine (+1 leaf of T_int).
        if (!in_int[p]) {
            const int gp = static_cast<int>(par[p]);
            if (int_deg[gp] >= 1 && n_spines >= max_spines) {
                // p must remain a leaf (leaf_only); do not push siblings under p either.
                continue;
            }
            in_int[p] = true;
            if (int_deg[gp] >= 1) ++n_spines;
            ++int_deg[gp];
        }

        // Admit candidate as node u = cur_B.
        const int u = cur_B++;
        par[u] = static_cast<int16_t>(p);
        depth[u] = top.depth;
        tok[u] = top.tok;
        score[u] = top.score;
        is_on_spine[u] = is_on_spine[p] && (top.rank == 0) && (sam_g == 0 || p >= sam_g);

        // Push next sibling of u under parent p (always valid since in_int[p] is now true).
        const int next_r = static_cast<int>(top.rank) + 1;
        if (next_r < child_cnt[p]) {
            detail::HeapNode sib{};
            sib.score = score[p] + child_logp[p][next_r];
            sib.parent = static_cast<int16_t>(p);
            sib.depth = top.depth;
            sib.rank = static_cast<int16_t>(next_r);
            sib.tok = child_tok[p][next_r];
            (void)heap.push(sib);
        }

        // Push best child of u if depth < n_draft AND u can still legally become an internal node.
        if (static_cast<int>(depth[u]) < n_draft) {
            const bool can_branch = (int_deg[p] == 0) || (n_spines < max_spines);
            if (can_branch && !children_expanded[u]) {
                const int32_t grand = tok[p];
                child_cnt[u] = detail::expand_parent_children(
                    in, cfg, static_cast<int>(depth[u]), grand, tok[u],
                    is_on_spine[u], -1, child_tok[u], child_logp[u], nullptr);
                children_expanded[u] = true;
                if (child_cnt[u] > 0) {
                    detail::HeapNode ch{};
                    ch.score = score[u] + child_logp[u][0];
                    ch.parent = static_cast<int16_t>(u);
                    ch.depth = static_cast<int16_t>(depth[u] + 1);
                    ch.rank = 0;
                    ch.tok = child_tok[u][0];
                    (void)heap.push(ch);
                }
            }
        }
    }

    // Write raw built tree into out_meta, then canonicalize & populate all lookup tables.
    out_meta.B = cur_B;
    out_meta.pos0 = in.pos0;
    out_meta.n_spines = n_spines;
    out_meta.max_depth = 0;
    for (int u = 0; u < cur_B; ++u) {
        out_meta.par[u] = par[u];
        out_meta.depth[u] = depth[u];
        out_meta.tok[u] = tok[u];
        out_meta.score[u] = score[u];
        out_meta.gdn_src[u] = 0;
        out_meta.gdn_dst[u] = static_cast<int8_t>(-1);
    }

    if (cfg.canonicalize) {
        return canonicalize_dyntree_meta(out_meta, enforce_2spine);
    }
    fill_dyntree_anc_and_blk(out_meta);
    return true;
}

// ============================================================================
// 7. Draft-Free 23-bit DICE Tree Walk & Host-Portable 23-bit DICE Helpers
// ============================================================================
// Bit-exact match to `gx_dice::sm64` / `dice_u23_to_float` / `dice_gumbel` (`src/mtp/dice_prng.hpp`),
// usable in pure C++20 host translation units without requiring `__HIPCC__`.
static inline uint64_t dice_sm64(uint64_t x) noexcept {
    x += 0x9e3779b97f4a7c15ull;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebull;
    return x ^ (x >> 31);
}

static constexpr float dice_u23_to_float(uint32_t x23) noexcept {
    return (static_cast<float>(x23) + 0.5f) * (1.0f / 8388608.0f);
}

static_assert(dice_u23_to_float(0u) > 0.0f && dice_u23_to_float(0x7FFFFFu) < 1.0f,
              "v045 dice_gumbel u must be strictly in IEEE-754 float32 (0, 1)");

static inline float dice_gumbel(uint64_t seed, int abs_pos, int32_t vocab_id) noexcept {
    uint64_t h = dice_sm64(seed ^ 0x517cc1b727220a95ull);
    h = dice_sm64(h ^ (static_cast<uint64_t>(static_cast<uint32_t>(abs_pos)) * 0x9e3779b97f4a7c15ull));
    h = dice_sm64(h ^ (static_cast<uint64_t>(static_cast<uint32_t>(vocab_id)) * 0xbf58476d1ce4e5b9ull));
    const float u = dice_u23_to_float(static_cast<uint32_t>(h >> 41));
    return -std::log(-std::log(u));
}

// Host reference 23-bit DICE target draw matching `gx_dice::dice_select_topk` & greedy argmax:
//   - temp <= 1e-5f: pure greedy argmax (smaller token ID breaks exact ties)
//   - temp > 1e-5f: exact top_k -> min_p -> top_p filtered Gumbel-max at `abs_pos`.
static inline int32_t dice_draw_logits_host(const float* logits, int V,
                                            float temp, float top_p, float min_p, int top_k,
                                            uint64_t seed, int abs_pos) {
    if (!logits || V <= 0) return 0;
    if (!(temp > 1e-5f)) {
        int best_id = 0;
        float best_v = logits[0];
        for (int i = 1; i < V; ++i) {
            if (logits[i] > best_v) {
                best_v = logits[i];
                best_id = i;
            }
        }
        return static_cast<int32_t>(best_id);
    }

    const float inv_t = 1.0f / temp;
    if (top_k <= 0 && top_p >= 1.0f && min_p <= 0.0f) {
        int best_id = 0;
        float best_sc = -INFINITY;
        for (int i = 0; i < V; ++i) {
            const float sc = logits[i] * inv_t + dice_gumbel(seed, abs_pos, static_cast<int32_t>(i));
            if (sc > best_sc || (sc == best_sc && i < best_id)) {
                best_sc = sc;
                best_id = i;
            }
        }
        return static_cast<int32_t>(best_id);
    }

    // Filtered top_k / min_p / top_p support matching `gx_dice::dice_select_topk`.
    std::vector<int> ord(static_cast<size_t>(V));
    for (int i = 0; i < V; ++i) ord[static_cast<size_t>(i)] = i;
    std::sort(ord.begin(), ord.end(), [&](int a, int b) {
        if (logits[a] != logits[b]) return logits[a] > logits[b];
        return a < b;
    });

    double mx = static_cast<double>(logits[ord[0]]) * static_cast<double>(inv_t);
    double sum = 0.0;
    for (int i = 0; i < V; ++i) {
        sum += std::exp(static_cast<double>(logits[ord[static_cast<size_t>(i)]]) *
                        static_cast<double>(inv_t) - mx);
    }
    const size_t want = (top_k > 0 && top_k < V) ? static_cast<size_t>(top_k) : static_cast<size_t>(V);
    ord.resize(want);

    const double pmax = std::exp(static_cast<double>(logits[ord[0]]) *
                                 static_cast<double>(inv_t) - mx) / sum;
    double acc = 0.0;
    int best_id = ord[0];
    float best_sc = -INFINITY;
    for (size_t k = 0; k < ord.size(); ++k) {
        const int gid = ord[k];
        const double pk = std::exp(static_cast<double>(logits[gid]) *
                                   static_cast<double>(inv_t) - mx) / sum;
        if (k > 0 && min_p > 0.0f && pk < static_cast<double>(min_p) * pmax) break;
        const float sc = logits[gid] * inv_t + dice_gumbel(seed, abs_pos, static_cast<int32_t>(gid));
        if (sc > best_sc || (sc == best_sc && gid < best_id)) {
            best_sc = sc;
            best_id = gid;
        }
        acc += pk;
        if (top_p < 1.0f && acc >= static_cast<double>(top_p)) break;
    }
    return static_cast<int32_t>(best_id);
}

// Draft-free target-draw tree walk (`DIFF == 0` for both greedy and 23-bit DICE):
// Walks from root `cur = 0`, matching unique child `c` with `par[c] == cur && tok[c] == vg[cur]`,
// populating `path` (`idx[0] == 0`, strictly ascending topological indices, `bonus_node = cur`)
// and returning `tok_new = vg[cur]` (the exact next-round anchor/bonus token).
static inline int32_t verify_dyntree_walk(const DynTreeMeta& meta,
                                          const int32_t* vg,
                                          PathDesc32& path) noexcept {
    path.a = 0;
    path.bonus_node = 0;
    for (int i = 0; i < kMaxTreeNodes; ++i) path.idx[i] = 0;
    if (meta.B <= 0 || meta.B > kMaxTreeNodes || !vg) return -1;

    int cur = 0;
    path.idx[0] = 0;
    path.a = 1;
    while (path.a < kMaxTreeNodes) {
        const int32_t want = vg[cur];
        int match = -1;
        for (int c = cur + 1; c < meta.B; ++c) {
            if (meta.par[c] == cur && meta.tok[c] == want) {
                match = c;
                break;
            }
        }
        if (match < 0) break;
        cur = match;
        path.idx[path.a++] = static_cast<int8_t>(cur);
    }
    path.bonus_node = cur;
    return vg[cur];
}

// ============================================================================
// 8. QFN kMaxT VRAM Safety Helper
// ============================================================================
static constexpr uint64_t kBatchMaxT16MinFreeVram = 128ULL << 20; // 128 MiB

static inline int select_batch_maxt_for_vram(size_t free_bytes, int embd) noexcept {
    return (embd <= 2048 || static_cast<uint64_t>(free_bytes) >= kBatchMaxT16MinFreeVram) ? 16 : 8;
}

}  // namespace v045
}  // namespace gx
