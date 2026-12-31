// draft_interface.hpp — Unified Phase 7 Drafter Seam (DFlash2 / DFly2 / DFly2.1 / DSpark),
// Composable SAM Prefix Matcher, Ostinato K* Throttling Adapter, & Lossless DICE Verification.
//
// Strictly local Phase 7 prep header (zero rig mutations). Aligns 1:1 with:
//   - ../shared/src/model_spec_v2.hpp (relative: ../../src/model_spec_v2.hpp)
//   - ../shared/src/swa_indexcache_attn.cuh (relative: ../../src/swa_indexcache_attn.cuh)
//   - ../../../../nvme_stream_draft/src/ostinato_makespan_router.hpp
//   - src/mtp/dice_prng.hpp  (exact 23-bit SplitMix64 Gumbel-max parity)
//   - src/mtp/ngram_draft.hpp (generation-stamped exact SAM/ngram matcher)
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

#include "common/model_spec.hpp"
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunknown-pragmas"
#endif
#include "kernels/swa_indexcache_attn.cuh"
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic pop
#endif
#include "serve/ostinato_makespan_router.hpp"

// ============================================================================
// 1. Exact DICE (arXiv:2611.27891) Counter-Based Gumbel-Max Compatibility Seam
// ============================================================================
// When compiled inside gfx11-engine alongside `src/mtp/dice_prng.hpp`, define
// GX_DICE_EXTERNAL_INCLUDED before including this header to reuse gx_dice directly.
// Otherwise this block provides the bit-identical CPU/HIP-compatible definitions
// verbatim from `src/mtp/dice_prng.hpp` (SplitMix64 + 23-bit u in [2^-24, 1-2^-24]).
#if !defined(GX_DICE_EXTERNAL_INCLUDED)
namespace gx_dice {

#if defined(__HIPCC__) || defined(GX_DRAFT_HIP_STUB)
#define GX_DICE_HD __host__ __device__ __forceinline__
#define GX_DICE_CE __host__ __device__ constexpr
#else
#define GX_DICE_HD static inline
#define GX_DICE_CE constexpr
#endif

struct alignas(16) DiceParam {
    uint64_t seed = 42ull;
    int abs_pos = 0;        // absolute token position being predicted (= pos + 1 + j)
    float temp = 0.0f;      // <= 0.0f => pure greedy (0-ULP identical to legacy path)
    float alpha = 1.0f;     // DICE Eq. 3 draft-logit weight
    float inv_sigma = 1.0f; // 1.0f / sigma for DICE Eq. 3 r_hat confidence
    int use_dice = 1;       // 1 = DICE conditioned drafting, 0 = naive greedy draft A/B control
    int pad = 0;
};

struct DiceSampleCfg {
    float temp = 0.0f;
    float top_p = 1.0f;
    float min_p = 0.0f;
    int top_k = 0;
    uint64_t seed = 42ull;

    inline bool is_stochastic() const noexcept { return temp > 1e-5f; }
    inline bool is_filtered() const noexcept {
        return is_stochastic() && (top_k > 0 || top_p < 1.0f || min_p > 0.0f);
    }
};

GX_DICE_HD uint64_t sm64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ull;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebull;
    return x ^ (x >> 31);
}

GX_DICE_CE float dice_u23_to_float(uint32_t x23) {
    return (static_cast<float>(x23) + 0.5f) * (1.0f / 8388608.0f);
}
static_assert(dice_u23_to_float(0u) > 0.0f && dice_u23_to_float(0x7FFFFFu) < 1.0f,
              "dice_gumbel u must be strictly in IEEE-754 float32 (0, 1)");

GX_DICE_HD float dice_gumbel_from_u23(uint32_t x23) {
    const float u = dice_u23_to_float(x23);
    return -logf(-logf(u));
}

static inline bool dice_gumbel_bounds_ok() {
    const float u0 = dice_u23_to_float(0u);
    const float u1 = dice_u23_to_float(0x7FFFFFu);
    const float g0 = dice_gumbel_from_u23(0u);
    const float g1 = dice_gumbel_from_u23(0x7FFFFFu);
    return (u0 > 0.0f) && (u1 < 1.0f) && std::isfinite(g0) && std::isfinite(g1) && (g0 < 0.0f) && (g1 > 0.0f);
}

static inline void dice_assert_bounds_once() {
    static const bool ok = []() {
        if (!dice_gumbel_bounds_ok()) std::abort();
        return true;
    }();
    (void)ok;
}

GX_DICE_HD float dice_gumbel(uint64_t seed, int abs_pos, int32_t vocab_id) {
    uint64_t h = sm64(seed ^ 0x517cc1b727220a95ull);
    h = sm64(h ^ (static_cast<uint64_t>(static_cast<uint32_t>(abs_pos)) * 0x9e3779b97f4a7c15ull));
    h = sm64(h ^ (static_cast<uint64_t>(static_cast<uint32_t>(vocab_id)) * 0xbf58476d1ce4e5b9ull));
    return dice_gumbel_from_u23(static_cast<uint32_t>(h >> 41));
}

static inline int dice_select_topk(const float* val, const int* idx, int nc, double mx, double sum,
                                   const DiceSampleCfg& cfg, int abs_pos) {
    dice_assert_bounds_once();
    if (nc <= 0 || !(sum > 0.0)) return 0;
    const float inv_t = 1.0f / cfg.temp;
    std::vector<int> ord(static_cast<size_t>(nc));
    for (int i = 0; i < nc; ++i) ord[static_cast<size_t>(i)] = i;
    std::sort(ord.begin(), ord.end(), [&](int a, int b) {
        if (val[a] != val[b]) return val[a] > val[b];
        return idx[a] < idx[b];
    });
    const size_t want = (cfg.top_k > 0 && cfg.top_k < nc) ? static_cast<size_t>(cfg.top_k)
                                                          : static_cast<size_t>(nc);
    ord.resize(want);

    std::vector<double> pv(ord.size());
    for (size_t k = 0; k < ord.size(); ++k) {
        pv[k] = std::exp(static_cast<double>(val[static_cast<size_t>(ord[k])]) * static_cast<double>(inv_t) - mx) / sum;
    }

    const double pmax = pv[0];
    double acc = 0.0;
    int best_id = idx[static_cast<size_t>(ord[0])];
    float best_sc = -std::numeric_limits<float>::infinity();
    for (size_t k = 0; k < ord.size(); ++k) {
        if (k > 0 && cfg.min_p > 0.0f && pv[k] < static_cast<double>(cfg.min_p) * pmax) break;
        const int gid = idx[static_cast<size_t>(ord[k])];
        const float sc = val[static_cast<size_t>(ord[k])] * inv_t + dice_gumbel(cfg.seed, abs_pos, gid);
        if (sc > best_sc || (sc == best_sc && gid < best_id)) {
            best_sc = sc;
            best_id = gid;
        }
        acc += pv[k];
        if (cfg.top_p < 1.0f && acc >= static_cast<double>(cfg.top_p)) break;
    }
    return best_id;
}

}  // namespace gx_dice
#endif  // !GX_DICE_EXTERNAL_INCLUDED

namespace gx {
namespace draft {

static constexpr int kMaxDraftTokens    = 16;
static constexpr int kMaxSharedKvLayers = 8;

// ============================================================================
// 2. Lossless Target & Drafter DICE Sampling / Verification Helpers
// ============================================================================
// Exact target token selection for a single position `abs_pos` (matches both
// `--spec 0` T=1 decode and `--spec K` verify row-by-row with 0 token diffs).
static inline int32_t dice_pick_target_token(const float* logits, int vocab,
                                             const gx_dice::DiceSampleCfg& cfg, int abs_pos) {
    if (!logits || vocab <= 0) return 0;
    if (!cfg.is_stochastic()) {
        int32_t bi = 0;
        float bv = -std::numeric_limits<float>::infinity();
        for (int32_t v = 0; v < vocab; ++v) {
            const float x = logits[v];
            if (x > bv || (x == bv && v < bi)) {
                bv = x;
                bi = v;
            }
        }
        return bi;
    }
    gx_dice::dice_assert_bounds_once();
    const float inv_t = 1.0f / cfg.temp;
    if (!cfg.is_filtered()) {
        int32_t bi = 0;
        float bv = -std::numeric_limits<float>::infinity();
        for (int32_t v = 0; v < vocab; ++v) {
            const float sc = logits[v] * inv_t + gx_dice::dice_gumbel(cfg.seed, abs_pos, v);
            if (sc > bv || (sc == bv && v < bi)) {
                bv = sc;
                bi = v;
            }
        }
        return bi;
    }
    // Filtered DICE (top_k -> min_p -> top_p support, identical to gx_dice::dice_select_topk)
    std::vector<int> idx(static_cast<size_t>(vocab));
    double mx = -std::numeric_limits<double>::infinity();
    for (int v = 0; v < vocab; ++v) {
        idx[static_cast<size_t>(v)] = v;
        const double sv = static_cast<double>(logits[v]) * static_cast<double>(inv_t);
        if (sv > mx) mx = sv;
    }
    double sum = 0.0;
    for (int v = 0; v < vocab; ++v) {
        sum += std::exp(static_cast<double>(logits[v]) * static_cast<double>(inv_t) - mx);
    }
    return static_cast<int32_t>(gx_dice::dice_select_topk(logits, idx.data(), vocab, mx, sum, cfg, abs_pos));
}

// DICE Eq. 3 drafter proposal draw:
//   - T == 0 (greedy): argmax_v d(v), conf = softmax(d)[best]
//   - T >  0 (DICE):   argmax_v { alpha * d(v) + T * g(seed, abs_pos, v) },
//                      conf = softmax(score / sigma)[best] (for EVICT / confidence throttling)
static inline int32_t dice_pick_draft_token(const float* draft_logits, int vocab,
                                            const gx_dice::DiceSampleCfg& cfg, int abs_pos,
                                            float alpha, float sigma, bool use_dice,
                                            float* out_conf = nullptr) {
    if (!draft_logits || vocab <= 0) {
        if (out_conf) *out_conf = 0.0f;
        return 0;
    }
    const bool stoch = cfg.is_stochastic() && use_dice;
    const float inv_sigma = (sigma > 1e-5f) ? (1.0f / sigma) : 1.0f;
    if (stoch) gx_dice::dice_assert_bounds_once();

    int32_t bi = 0;
    float bv = -std::numeric_limits<float>::infinity();
    for (int32_t v = 0; v < vocab; ++v) {
        const float sc = stoch
                             ? (alpha * draft_logits[v] + cfg.temp * gx_dice::dice_gumbel(cfg.seed, abs_pos, v))
                             : draft_logits[v];
        if (sc > bv || (sc == bv && v < bi)) {
            bv = sc;
            bi = v;
        }
    }
    if (out_conf) {
        double sum = 0.0;
        const double bvs = static_cast<double>(bv) * (stoch ? static_cast<double>(inv_sigma) : 1.0);
        for (int32_t v = 0; v < vocab; ++v) {
            const float sc = stoch
                                 ? (alpha * draft_logits[v] + cfg.temp * gx_dice::dice_gumbel(cfg.seed, abs_pos, v))
                                 : draft_logits[v];
            const double scaled = static_cast<double>(sc) * (stoch ? static_cast<double>(inv_sigma) : 1.0);
            sum += std::exp(scaled - bvs);
        }
        *out_conf = (sum > 0.0) ? static_cast<float>(1.0 / sum) : 0.0f;
    }
    return bi;
}

struct VerifyBlockResult {
    int32_t emitted[kMaxDraftTokens + 1]{};
    int     n_emitted   = 0;  // 1 .. k_draft + 1 (accepted drafts + 1 correction/bonus token)
    int     n_accepted  = 0;  // 0 .. k_draft accepted draft tokens
    int     n_rolled_back = 0; // k_draft - n_accepted rejected draft tokens
    int     last_accepted_row = 0; // Target verify row index [0 .. k_draft] corresponding to final accepted pos
};

// Lossless DICE speculative block verification:
// Target verified `[anchor, draft[0], ..., draft[k_draft-1]]` at positions `[anchor_pos .. anchor_pos + k_draft]`,
// producing logits rows `target_logits_rows[0 .. k_draft]` predicting positions `anchor_pos + 1 .. anchor_pos + 1 + k_draft`.
// Emits 100% bit-exact identical trajectory to `--spec 0` greedy or DICE target decoding!
static inline VerifyBlockResult verify_speculative_block(
    const int32_t* draft_tokens, int k_draft,
    const float* target_logits_rows, int vocab,
    const gx_dice::DiceSampleCfg& cfg, int anchor_pos)
{
    VerifyBlockResult r{};
    const int kd = std::clamp(k_draft, 0, kMaxDraftTokens);
    for (int j = 0; j < kd; ++j) {
        const float* row = target_logits_rows + static_cast<size_t>(j) * static_cast<size_t>(vocab);
        const int32_t y_star = dice_pick_target_token(row, vocab, cfg, anchor_pos + 1 + j);
        r.emitted[r.n_emitted++] = y_star;
        if (draft_tokens[j] == y_star) {
            ++r.n_accepted;
            r.last_accepted_row = j + 1;
        } else {
            r.n_rolled_back = kd - r.n_accepted;
            r.last_accepted_row = j;
            return r;
        }
    }
    // All `kd` draft tokens accepted -> emit bonus token from row `kd`!
    const float* bonus_row = target_logits_rows + static_cast<size_t>(kd) * static_cast<size_t>(vocab);
    r.emitted[r.n_emitted++] = dice_pick_target_token(bonus_row, vocab, cfg, anchor_pos + 1 + kd);
    r.n_rolled_back = 0;
    r.last_accepted_row = kd;
    return r;
}

// ============================================================================
// 3. Target-to-Drafter Zero-Copy Export Contract (`DraftContextExport`)
// ============================================================================
// Read-only view of one target sparse layer's cached latent KV (owned by the target).
// Supports both unified MLA latent `[max_pos][kv_lora_rank + qk_rope_dim]` (k_pe interleaved
// after c_kv in the same cell, matching `swa_indexcache_attn.cuh`) and split `c_kv` + `k_pe`
// or optional near-window SWA ring (`near_swa_ring`, e.g. DeepSeek-V4.1 `N = 128`).
struct SharedKvLayerView {
    int   target_layer   = -1;   // Target backbone layer ID L_i (e.g. 33, 37, 41)
    int   global_kv_slot = -1;   // Dense global KV slot from Spec::global_kv_slot(L_i)
    int   idx_cache_slot = -1;   // IndexCache slot from Spec::layer_desc(L_i).idx_cache_slot
    int   max_pos        = 0;    // Allocated token stride of target global KV buffer
    int   kv_lora_rank   = 0;    // Compressed latent dimension (e.g. 512)
    int   qk_rope_dim    = 0;    // RoPE key dim appended to latent (64 Hy4.1/DS-V4.1, 0 GLM-5.3 NoPE)
    int   cell_dim       = 0;    // Total dims per token cell (>= kv_lora_rank + qk_rope_dim)
    const float* kv_latent = nullptr; // [max_pos][cell_dim]: c_kv[0..kv_lora_rank-1] + k_pe[..]
    // Optional separate near-window SWA ring (DeepSeek-V4.1: N = 128 stored apart from global CSA2 KV)
    const gx::swa_ic::SwaRingKvDesc* near_swa_ring = nullptr;
    int   near_swa_slot  = -1;
};

// Frozen target embedding & output head shared read-only with zero VRAM duplication.
struct SharedTargetWeights {
    int          vocab_size  = 0;
    int          hidden_size = 0;
    const float* embed_f32   = nullptr;  // [vocab_size][hidden_size] (host/dev FP32 view or callback)
    const float* lm_head_f32 = nullptr;  // [vocab_size][hidden_size] (row-major [V, H], dot(h, row))
    // Optional quantized target callbacks (zero duplication for Q4_K/Q6_K/Q8_0/BF16 engine weights):
    //   embed_lookup_fn(user, token_id, out_f32[hidden_size])
    //   lm_head_gemv_fn(user, hidden_f32[hidden_size], out_logits[vocab_size])
    void* user = nullptr;
    void (*embed_lookup_fn)(void* user, int32_t token_id, float* out_f32) = nullptr;
    void (*lm_head_gemv_fn)(void* user, const float* hidden_f32, float* out_logits) = nullptr;

    inline bool lookup_embed(int32_t tok, float* out) const {
        if (!out || tok < 0 || tok >= vocab_size) return false;
        if (embed_lookup_fn) {
            embed_lookup_fn(user, tok, out);
            return true;
        }
        if (!embed_f32) return false;
        std::memcpy(out, embed_f32 + static_cast<size_t>(tok) * static_cast<size_t>(hidden_size),
                    static_cast<size_t>(hidden_size) * sizeof(float));
        return true;
    }

    inline bool project_lm_head(const float* h, float* logits) const {
        if (!h || !logits || vocab_size <= 0 || hidden_size <= 0) return false;
        if (lm_head_gemv_fn) {
            lm_head_gemv_fn(user, h, logits);
            return true;
        }
        if (!lm_head_f32) return false;
        for (int v = 0; v < vocab_size; ++v) {
            const float* w = lm_head_f32 + static_cast<size_t>(v) * static_cast<size_t>(hidden_size);
            double acc = 0.0;
            for (int d = 0; d < hidden_size; ++d) acc += static_cast<double>(h[d]) * static_cast<double>(w[d]);
            logits[v] = static_cast<float>(acc);
        }
        return true;
    }
};

// Minimal zero-prefill-overhead export handed from target verify/prefill to ANY IDrafter.
struct DraftContextExport {
    int32_t  anchor_token   = 0;       // Newly emitted token y_0 to be verified at `anchor_pos`
    int32_t  anchor_pos     = 0;       // Position A; target KV currently holds [0 .. A - 1]
    int32_t  verify_row_idx = 0;       // Row inside IndexCacheTable holding selection at q_pos = A - 1
    uint32_t step_stamp     = 0;       // Freshness stamp matching IndexCacheEntry::step_stamp
    const float* last_hidden = nullptr; // [hidden_size]: single last-layer hidden state from row A - 1
    const gx::swa_ic::IndexCacheTable* index_cache = nullptr;
    int      n_kv_views     = 0;
    SharedKvLayerView kv_views[kMaxSharedKvLayers]{};
    SharedTargetWeights target_weights{};

    // Optional family-specific auxiliary taps (unused / nullptr for DFly2 & DFly2.1):
    const float* dflash2_taps = nullptr;        // Qwen4 DFlash-2 5-layer HC-mean taps
    const float* dspark_hiddens[3] = {nullptr, nullptr, nullptr}; // DS-V4.1-1214 DSpark taps [37,38,39]

    inline const SharedKvLayerView* find_kv_view(int target_layer) const noexcept {
        for (int i = 0; i < n_kv_views; ++i) {
            if (kv_views[i].target_layer == target_layer) return &kv_views[i];
        }
        return nullptr;
    }
};

struct DraftRequest {
    DraftContextExport     ctx{};
    int                    k_active       = 5;     // Dynamic draft length (1 <= k_active <= B - 1)
    gx_dice::DiceSampleCfg sample_cfg{};
    float                  dice_alpha     = 1.0f;  // DICE Eq. 3 draft-logit weight
    float                  dice_sigma     = 1.0f;  // DICE Eq. 3 confidence temperature
    bool                   use_dice_draft = true;
    float                  conf_thresh    = 0.0f;  // Optional early-stop confidence floor (0 = off)
};

struct DraftProposal {
    int32_t     tokens[kMaxDraftTokens]{};
    float       confs[kMaxDraftTokens]{};
    int         count          = 0;
    DrafterKind source         = DrafterKind::kNone;
    bool        from_sam       = false;
    int         sam_chain_added = 0;
};

// ============================================================================
// 4. Unified IDrafter Control-Plane Boundary
// ============================================================================
class IDrafter {
public:
    virtual ~IDrafter() = default;
    virtual DrafterKind kind() const noexcept = 0;
    virtual const char* name() const noexcept = 0;
    virtual int         block_size() const noexcept = 0;
    virtual int         max_draft_tokens() const noexcept = 0;
    virtual size_t      kv_cache_bytes() const noexcept = 0;
    virtual bool        requires_prefill_ingest() const noexcept = 0;
    virtual void        reset() = 0;
    virtual void        on_commit(const int32_t* committed_tokens, int n_committed, int new_pos) = 0;
    virtual void        on_rollback(int committed_pos) = 0;
    virtual bool        propose(const DraftRequest& req, DraftProposal& out) = 0;
};

// ============================================================================
// 5. Composable SAM / Exact N-Gram Context Matcher (Ahead of DFly2 / DSpark)
// ============================================================================
// Mirrors `src/mtp/ngram_draft.hpp`: O(1) generation-stamped reset, 4-way associative
// multi-length suffix lookup (L in {8, 6, 5, 4, 3}), exact token verification (0 false
// positives), cyclic continuation, and `query_with_extra` tail chaining.
class SamContextMatcher {
public:
    static constexpr int      kNumLens = 5;
    static constexpr int      kLens[kNumLens] = {8, 6, 5, 4, 3};
    static constexpr uint32_t kBuckets = 1u << 16;
    static constexpr uint32_t kMask    = kBuckets - 1u;
    static constexpr int      kProbe   = 4;

    struct Slot {
        uint64_t h   = 0;
        int32_t  pos = -1;
        uint32_t gen = 0;
    };

    SamContextMatcher() {
        for (int li = 0; li < kNumLens; ++li) tab_[li].resize(kBuckets);
        hist_.reserve(4096);
    }

    void reset() {
        hist_.clear();
        indexed_up_to_ = 0;
        ++gen_;
        if (gen_ == 0u) {
            for (int li = 0; li < kNumLens; ++li) {
                std::fill(tab_[li].begin(), tab_[li].end(), Slot{});
            }
            gen_ = 1u;
        }
    }

    void push(int32_t tok) { hist_.push_back(tok); }
    void push_batch(const int32_t* toks, int n) {
        if (!toks || n <= 0) return;
        hist_.insert(hist_.end(), toks, toks + n);
    }
    size_t size() const noexcept { return hist_.size(); }

    int query(int max_d, int32_t* out, int* out_n) {
        if (out_n) *out_n = 0;
        if (max_d <= 0 || hist_.size() < 4u) return 0;
        const int pos = static_cast<int>(hist_.size()) - 1;
        index_before(pos);

        int best_cand = -1;
        int best_mlen = 0;
        for (int li = 0; li < kNumLens; ++li) {
            const int L = kLens[li];
            if (pos + 1 < L) continue;
            const uint64_t h = hash_suffix(pos, L);
            const uint32_t base = static_cast<uint32_t>(h & kMask);
            int cand_best = -1;
            for (int pr = 0; pr < kProbe; ++pr) {
                const Slot& s = tab_[li][(base + static_cast<uint32_t>(pr)) & kMask];
                if (s.gen != gen_ || s.h != h) continue;
                const int c = s.pos;
                if (c < L - 1 || c >= pos) continue;
                if (c > cand_best && exact_eq(c, pos, L)) cand_best = c;
            }
            if (cand_best >= 0) {
                int mlen = L;
                const int max_back = (cand_best + 1 < 32) ? (cand_best + 1) : 32;
                while (mlen < max_back &&
                       hist_[static_cast<size_t>(cand_best - mlen)] == hist_[static_cast<size_t>(pos - mlen)]) {
                    ++mlen;
                }
                best_cand = cand_best;
                best_mlen = mlen;
                break;
            }
        }
        if (best_cand < 0 || best_mlen < 3) return 0;
        const int period = pos - best_cand;
        for (int j = 0; j < max_d; ++j) {
            const int src = (best_cand + 1 + j <= pos)
                                ? (best_cand + 1 + j)
                                : (best_cand + 1 + (j % period));
            out[j] = hist_[static_cast<size_t>(src)];
        }
        if (out_n) *out_n = max_d;
        return best_mlen;
    }

    int query_with_extra(const int32_t* extra, int n_extra, int max_d, int32_t* out, int* out_n) {
        if (out_n) *out_n = 0;
        if (!extra || n_extra <= 0 || max_d <= 0) return 0;
        const int base_pos = static_cast<int>(hist_.size()) - 1;
        if (base_pos < 3) return 0;
        index_before(base_pos);
        const size_t saved_sz = hist_.size();
        hist_.insert(hist_.end(), extra, extra + n_extra);
        const int pos = static_cast<int>(hist_.size()) - 1;

        int best_cand = -1;
        int best_mlen = 0;
        for (int li = 0; li < kNumLens; ++li) {
            const int L = kLens[li];
            if (pos + 1 < L) continue;
            const uint64_t h = hash_suffix(pos, L);
            const uint32_t base = static_cast<uint32_t>(h & kMask);
            int cand_best = -1;
            for (int pr = 0; pr < kProbe; ++pr) {
                const Slot& s = tab_[li][(base + static_cast<uint32_t>(pr)) & kMask];
                if (s.gen != gen_ || s.h != h) continue;
                const int c = s.pos;
                if (c < L - 1 || c >= base_pos) continue;
                if (c > cand_best && exact_eq(c, pos, L)) cand_best = c;
            }
            if (cand_best >= 0) {
                int mlen = L;
                const int max_back = (cand_best + 1 < 32) ? (cand_best + 1) : 32;
                while (mlen < max_back &&
                       hist_[static_cast<size_t>(cand_best - mlen)] == hist_[static_cast<size_t>(pos - mlen)]) {
                    ++mlen;
                }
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
                out[j] = hist_[static_cast<size_t>(src)];
            }
            n_emit = max_d;
        }
        hist_.resize(saved_sz);
        if (out_n) *out_n = n_emit;
        return best_mlen;
    }

private:
    static inline uint64_t splitmix64(uint64_t x) noexcept {
        x += 0x9e3779b97f4a7c15ull;
        x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull;
        x = (x ^ (x >> 27)) * 0x94d049bb133111ebull;
        return x ^ (x >> 31);
    }

    inline uint64_t hash_suffix(int end_pos, int L) const noexcept {
        uint64_t h = static_cast<uint64_t>(L) * 0xd6e8feb86659fd93ull;
        for (int k = L - 1; k >= 0; --k) {
            h = splitmix64(h ^ static_cast<uint64_t>(static_cast<uint32_t>(hist_[static_cast<size_t>(end_pos - k)])));
        }
        return h ? h : 1ull;
    }

    inline bool exact_eq(int c, int p, int L) const noexcept {
        for (int k = 0; k < L; ++k) {
            if (hist_[static_cast<size_t>(c - k)] != hist_[static_cast<size_t>(p - k)]) return false;
        }
        return true;
    }

    inline void index_before(int end_excl) {
        const int lim = std::min(end_excl, static_cast<int>(hist_.size()));
        for (int p = indexed_up_to_; p < lim; ++p) {
            for (int li = 0; li < kNumLens; ++li) {
                const int L = kLens[li];
                if (p + 1 < L) continue;
                insert_slot(li, hash_suffix(p, L), p);
            }
        }
        if (lim > indexed_up_to_) indexed_up_to_ = lim;
    }

    inline void insert_slot(int li, uint64_t h, int32_t pos) {
        const uint32_t base = static_cast<uint32_t>(h & kMask);
        int victim = 0;
        int32_t oldest_pos = 0x7fffffff;
        for (int pr = 0; pr < kProbe; ++pr) {
            Slot& s = tab_[li][(base + static_cast<uint32_t>(pr)) & kMask];
            if (s.gen != gen_) {
                s.h = h;
                s.pos = pos;
                s.gen = gen_;
                return;
            }
            if (s.h == h) {
                if (pos > s.pos) s.pos = pos;
                return;
            }
            if (s.pos < oldest_pos) {
                oldest_pos = s.pos;
                victim = pr;
            }
        }
        Slot& v = tab_[li][(base + static_cast<uint32_t>(victim)) & kMask];
        v.h = h;
        v.pos = pos;
        v.gen = gen_;
    }

    std::vector<Slot>    tab_[kNumLens];
    std::vector<int32_t> hist_;
    int                  indexed_up_to_ = 0;
    uint32_t             gen_           = 1u;
};

// Composes SAM strictly ahead of any neural IDrafter (DFly2 / DFly2.1 / DFlash2 / DSpark).
// Lossless code/file-edit spans fire immediately at < 0.5 us without invoking GPU drafting,
// while still honoring `req.k_active` (K* cap) and optional SAM tail chaining.
class SamComposableDrafter final : public IDrafter {
public:
    struct Policy {
        bool  enable_sam       = true;
        bool  enable_chain     = true;
        int   min_strong_mlen  = 6;    // Matches dflash2_forward.hip:1402
        int   min_strong_len   = 3;
        int   alt_mlen         = 5;
        int   alt_len          = 4;
        float chain_min_conf   = 0.45f;
        int   sam_burst_cap    = kMaxDraftTokens; // Optional higher burst ceiling on VRAM-resident rigs
    };

    SamComposableDrafter(IDrafter* neural, Policy policy)
        : neural_(neural), policy_(policy) {}
    explicit SamComposableDrafter(IDrafter* neural)
        : neural_(neural), policy_(Policy{}) {}

    DrafterKind kind() const noexcept override {
        return neural_ ? neural_->kind() : DrafterKind::kNone;
    }
    const char* name() const noexcept override {
        return neural_ ? neural_->name() : "SAM-Only";
    }
    int block_size() const noexcept override {
        return neural_ ? neural_->block_size() : (policy_.sam_burst_cap + 1);
    }
    int max_draft_tokens() const noexcept override {
        return neural_ ? neural_->max_draft_tokens() : policy_.sam_burst_cap;
    }
    size_t kv_cache_bytes() const noexcept override {
        return neural_ ? neural_->kv_cache_bytes() : 0u;
    }
    bool requires_prefill_ingest() const noexcept override {
        return neural_ ? neural_->requires_prefill_ingest() : false;
    }

    void reset() override {
        sam_.reset();
        if (neural_) neural_->reset();
        sam_hits_ = 0;
        neural_calls_ = 0;
        chain_hits_ = 0;
    }

    void ingest_prompt(const int32_t* prompt_tokens, int n_prompt) {
        sam_.push_batch(prompt_tokens, n_prompt);
    }

    void on_commit(const int32_t* committed_tokens, int n_committed, int new_pos) override {
        sam_.push_batch(committed_tokens, n_committed);
        if (neural_) neural_->on_commit(committed_tokens, n_committed, new_pos);
    }

    void on_rollback(int committed_pos) override {
        // SAM history only ever receives committed tokens via `on_commit` -> 0 rollback needed!
        if (neural_) neural_->on_rollback(committed_pos);
    }

    bool propose(const DraftRequest& req, DraftProposal& out) override {
        out = DraftProposal{};
        const int k_cap = std::clamp(req.k_active, 0, kMaxDraftTokens);
        if (k_cap <= 0) return true;

        if (policy_.enable_sam) {
            int32_t sam_d[kMaxDraftTokens]{};
            int sam_n = 0;
            const int sam_lim = std::min(k_cap, policy_.sam_burst_cap);
            const int mlen = sam_.query(sam_lim, sam_d, &sam_n);
            const bool strong = (mlen >= policy_.min_strong_mlen && sam_n >= policy_.min_strong_len) ||
                                (mlen >= policy_.alt_mlen && sam_n >= policy_.alt_len);
            if (strong) {
                out.count = sam_n;
                out.from_sam = true;
                out.source = kind();
                const float p_est = (mlen >= 8) ? 0.97f : ((mlen >= 6) ? 0.92f : 0.85f);
                for (int i = 0; i < sam_n; ++i) {
                    out.tokens[i] = sam_d[i];
                    out.confs[i]  = p_est;
                }
                ++sam_hits_;
                return true;
            }
        }

        if (!neural_) return true;
        DraftRequest nreq = req;
        nreq.k_active = std::min(k_cap, neural_->max_draft_tokens());
        if (nreq.k_active <= 0) return true;
        ++neural_calls_;
        if (!neural_->propose(nreq, out)) return false;

        if (policy_.enable_sam && policy_.enable_chain && out.count >= 1 && out.count < k_cap &&
            out.confs[out.count - 1] >= policy_.chain_min_conf) {
            int32_t chain_d[kMaxDraftTokens]{};
            int chain_n = 0;
            const int cmlen = sam_.query_with_extra(out.tokens, out.count, k_cap - out.count, chain_d, &chain_n);
            if (cmlen >= 6 && chain_n >= 2) {
                const int add = (cmlen >= 8) ? chain_n : ((cmlen >= 7) ? std::min(chain_n, 6) : std::min(chain_n, 3));
                const int clamped = std::min(add, k_cap - out.count);
                for (int i = 0; i < clamped; ++i) {
                    out.tokens[out.count + i] = chain_d[i];
                    out.confs[out.count + i]  = 0.90f;
                }
                out.count += clamped;
                out.sam_chain_added = clamped;
                ++chain_hits_;
            }
        }
        return true;
    }

    uint64_t sam_hits() const noexcept { return sam_hits_; }
    uint64_t neural_calls() const noexcept { return neural_calls_; }
    uint64_t chain_hits() const noexcept { return chain_hits_; }

private:
    IDrafter*         neural_       = nullptr;
    Policy            policy_{};
    SamContextMatcher sam_{};
    uint64_t          sam_hits_     = 0;
    uint64_t          neural_calls_ = 0;
    uint64_t          chain_hits_   = 0;
};

// ============================================================================
// 6. Ostinato K* Dynamic Speculative-Width Controller Bridge
// ============================================================================
struct KStarSelection {
    int                                  k_active = 0; // Clamped to [0 .. drafter.max_draft_tokens()]
    gx::nvme_router::SpecWidthDecision   decision{};
};

template <typename Spec>
static inline gx::nvme_router::SpecWidthQuery make_spec_width_query_for(
    int max_drafter_k, int cur_k, double alpha_accept,
    uint64_t expert_bytes, uint32_t quant_type,
    double p_t1, double p_t2, double p_t3, double p_t4,
    double draft_base_us = 320.0, double draft_per_k_us = 110.0)
{
    gx::nvme_router::SpecWidthQuery q{};
    q.alpha_accept   = alpha_accept;
    q.max_K          = std::clamp(max_drafter_k, 0, Spec::kMaxVerifyT - 1);
    q.cur_K          = std::clamp(cur_k, 0, q.max_K);
    q.n_layers       = Spec::kMoeLayers;
    q.n_experts      = Spec::kNExperts;
    q.top_k          = Spec::kTopK;
    q.expert_bytes   = expert_bytes;
    q.quant_type     = quant_type;
    q.draft_base_us  = draft_base_us;
    q.draft_per_k_us = draft_per_k_us;
    q.p_t1           = p_t1;
    q.p_t2           = p_t2;
    q.p_t3           = p_t3;
    q.p_t4           = p_t4;
    return q;
}

static inline KStarSelection select_k_active(
    gx::nvme_router::OstinatoMakespanRouter& router,
    const gx::nvme_router::SpecWidthQuery& query,
    int max_drafter_k)
{
    KStarSelection sel{};
    sel.decision = router.recommend_spec_width(query);
    sel.k_active = std::clamp(sel.decision.recommended_K, 0, std::max(0, max_drafter_k));
    return sel;
}

// Exact target logit transform used by Muse-Glimmer-1.5-30B (and inherited by its DFlash-2 drafter
// because upstream Unsloth/Meta DFlash-2 GGUFs omit `dflash.logit_scale` & `final_logit_softcapping`):
//   logits[v] = softcap * tanh((logits[v] * output_mult) / softcap)   (when softcap > 0)
static inline void apply_target_logit_transform(float* logits, int vocab,
                                                float output_mult, float softcap) noexcept {
    if (!logits || vocab <= 0) return;
    if (softcap > 0.0f) {
        const float scale = output_mult / softcap;
        for (int v = 0; v < vocab; ++v) {
            logits[v] = softcap * std::tanh(logits[v] * scale);
        }
    } else if (output_mult != 1.0f) {
        for (int v = 0; v < vocab; ++v) {
            logits[v] *= output_mult;
        }
    }
}

// ============================================================================
// 7. DSpark Ground-Truth Spec & Markov/Confidence Head (DeepSeek-V4.1-Flash-1214)
// ============================================================================
// Exact ground-truth config verified from `gguf_header_dspark_q8_0.json` & `llama_cpp/dspark.cpp`:
//   - GGUF `general.architecture = "dflash"` (78 tensors, 7.43 GiB Q8_0 + native MXFP4 routed experts)
//   - 3 full DeepSeek-V4.1 SWA-128 layers (`blk.0..2`, `128` routed MXFP4 experts `top-3` + `1` shared,
//     `moe_inter=2304`, `sqrtsoftplus`, `scale=1.5`, `swiglu_limit=10.0`, `rms_norm_eps=1e-20`, Single-Pass mHC)
//   - Bounded `sliding_window = 128` (`effective_swa_window = 129` for single-pass block anchor, `ring_cap = 256`, 0 B SSD)
//   - `block_size = 5` (1 anchor + 4 draft slots), `noise_token_id = 128799`, `target_layers = [37, 38, 39]`
//   - Sequential rank-256 Markov head (`markov_w1/w2 [256, 129280]`) + `conf_proj [5376, 1]` (`5120 + 256`)
struct DSparkConfig {
    const char*   gguf_arch               = "dflash";
    ModelFamily   family                  = ModelFamily::kDeepSeekV41Flash;
    int           num_layers              = 3;
    int           hidden_size             = DeepSeekV41FlashSpecT<2>::kEmbd;  // 5120
    int           vocab_size              = DeepSeekV41FlashSpecT<2>::kVocab; // 129280
    int           block_size              = 5;                                // 1 anchor + 4 draft slots
    int           noise_token_id          = 128799;
    int           sliding_window          = 128;
    int           effective_swa_window    = 129;                              // dspark.cpp:42 (+1 for single-pass)
    int           swa_ring_cap            = 256;                              // Power-of-2 >= 129 + 16 rollback slack
    int           num_heads               = 64;
    int           kv_heads                = 1;
    int           kv_cell_dim             = 512;
    int           q_lora_rank             = 1280;
    int           o_group_count           = 8;
    int           o_lora_rank             = 1024;
    int           rope_dim                = 64;
    float         rope_theta              = 10000.0f;
    float         rms_norm_eps            = 1e-20f;
    int           hc_mult                 = 4;
    int           hc_sinkhorn_iters       = 20;
    float         hc_eps                  = 1e-6f;
    bool          hc_single_pass          = true;
    int           elem_bytes              = 2;                                // FP16/BF16 bounded SWA ring
    int           markov_rank             = 256;
    int           conf_input_dim          = 5376;                             // hidden_size (5120) + markov_rank (256)
    int           n_routed_experts        = 128;
    int           num_experts_per_tok     = 3;
    int           n_shared_experts        = 1;
    int           moe_inter               = 2304;
    float         routed_scaling_factor   = 1.5f;
    float         swiglu_limit            = 10.0f;
    RouterActKind router_act              = RouterActKind::kSqrtSoftplusBiasTopK;
    bool          uses_native_mxfp4_experts = true;
    int           target_layer_ids[3]     = {37, 38, 39};
    bool          sample_from_anchor      = true;
    bool          has_confidence_head     = true;

    constexpr bool valid_geometry() const noexcept {
        return num_layers == 3 && block_size == 5 &&
               conf_input_dim == (hidden_size + markov_rank) &&
               swa_ring_cap >= effective_swa_window + 16;
    }
};

// Exact FP32 reference for one DSpark sequential Markov + Confidence step (dspark.cpp:383-450):
//   m = markov_w1[prev_tok]   (dim R)
//   out_logits[v] = base_logits[v] + dot(markov_w2[v], m) + (markov_w2_b ? markov_w2_b[v] : 0)
//   *out_conf     = sigmoid(dot(conf_proj[0..H-1], hidden_i) + dot(conf_proj[H..H+R-1], m) + conf_b)
static inline void dspark_markov_step_f32(
    const float* base_logits,   // [V]
    const float* hidden_i,      // [H]
    int32_t      prev_tok,
    int          vocab,
    int          hidden,
    int          rank,
    const float* markov_w1,     // [V, R] row-major (token embedding row of length R)
    const float* markov_w2,     // [V, R] row-major (vocab projection row of length R)
    const float* markov_w2_b,   // Optional [V]
    const float* conf_proj,     // Optional [H + R]
    float        conf_b,
    float*       out_logits,    // [V]
    float*       out_conf = nullptr)
{
    if (!base_logits || !out_logits || !markov_w1 || !markov_w2 || vocab <= 0 || rank <= 0) return;
    if (prev_tok < 0 || prev_tok >= vocab) return;
    const float* m = markov_w1 + static_cast<size_t>(prev_tok) * static_cast<size_t>(rank);
    for (int v = 0; v < vocab; ++v) {
        const float* w2v = markov_w2 + static_cast<size_t>(v) * static_cast<size_t>(rank);
        float acc = markov_w2_b ? markov_w2_b[v] : 0.0f;
        for (int r = 0; r < rank; ++r) acc = std::fma(w2v[r], m[r], acc);
        out_logits[v] = base_logits[v] + acc;
    }
    if (out_conf) {
        if (conf_proj && hidden_i && hidden > 0) {
            float acc = conf_b;
            for (int d = 0; d < hidden; ++d) acc = std::fma(conf_proj[d], hidden_i[d], acc);
            for (int r = 0; r < rank; ++r)   acc = std::fma(conf_proj[hidden + r], m[r], acc);
            *out_conf = 1.0f / (1.0f + std::exp(-acc));
        } else {
            *out_conf = 1.0f;
        }
    }
}

class DSparkDrafterStub final : public IDrafter {
public:
    explicit DSparkDrafterStub(const DSparkConfig& cfg = DSparkConfig{})
        : cfg_(cfg) {
        swa_desc_.n_swa_layers = cfg_.num_layers;
        swa_desc_.window       = cfg_.sliding_window;
        swa_desc_.ring_cap     = cfg_.swa_ring_cap;
        swa_desc_.ring_mask    = cfg_.swa_ring_cap - 1;
        swa_desc_.kv_heads     = cfg_.kv_heads;
        swa_desc_.k_dim        = cfg_.kv_cell_dim;
        swa_desc_.v_dim        = 0;
        swa_desc_.k_ring       = nullptr;
        swa_desc_.v_ring       = nullptr;
    }

    DrafterKind kind() const noexcept override { return DrafterKind::kDSpark; }
    const char* name() const noexcept override { return "DSpark-1214-SWA128"; }
    int         block_size() const noexcept override { return cfg_.block_size; }
    int         max_draft_tokens() const noexcept override { return std::max(0, cfg_.block_size - 1); }

    size_t kv_cache_bytes() const noexcept override {
        return static_cast<size_t>(cfg_.num_layers) *
               static_cast<size_t>(cfg_.kv_heads) *
               static_cast<size_t>(cfg_.swa_ring_cap) *
               static_cast<size_t>(cfg_.kv_cell_dim) *
               static_cast<size_t>(cfg_.elem_bytes);
    }

    // Bounded SWA replay only needs the last <= 128 tokens upon session restore (0 B on SSD).
    bool requires_prefill_ingest() const noexcept override { return true; }

    gx::swa_ic::SwaBoundedReplayPlan plan_restore(int committed_len) const noexcept {
        return gx::swa_ic::plan_swa_bounded_replay(committed_len, cfg_.sliding_window);
    }

    void reset() override {
        committed_pos_ = 0;
        propose_calls_ = 0;
    }

    void on_commit(const int32_t*, int n_committed, int new_pos) override {
        if (n_committed > 0) committed_pos_ = new_pos;
    }

    void on_rollback(int committed_pos) override {
        // O(1) cursor reset: ring_cap (256) >= effective_swa_window (129) + kMaxVerifyT (16).
        committed_pos_ = committed_pos;
    }

    void set_stub_proposal_hook(bool (*fn)(void*, const DraftRequest&, DraftProposal&), void* user) noexcept {
        hook_fn_ = fn;
        hook_user_ = user;
    }

    bool propose(const DraftRequest& req, DraftProposal& out) override {
        out = DraftProposal{};
        out.source = DrafterKind::kDSpark;
        ++propose_calls_;
        if (req.k_active <= 0) return true;
        if (hook_fn_) {
            DraftRequest clamped = req;
            clamped.k_active = std::min(req.k_active, max_draft_tokens());
            return hook_fn_(hook_user_, clamped, out);
        }
        out.count = 0;
        return true;
    }

    const DSparkConfig&               config() const noexcept { return cfg_; }
    const gx::swa_ic::SwaRingKvDesc&  swa_desc() const noexcept { return swa_desc_; }
    int                               committed_pos() const noexcept { return committed_pos_; }
    uint64_t                          propose_calls() const noexcept { return propose_calls_; }

private:
    DSparkConfig              cfg_{};
    gx::swa_ic::SwaRingKvDesc swa_desc_{};
    int                       committed_pos_ = 0;
    uint64_t                  propose_calls_ = 0;
    bool (*hook_fn_)(void*, const DraftRequest&, DraftProposal&) = nullptr;
    void*                     hook_user_     = nullptr;
};

// ============================================================================
// 8. DFlash-2 Config & Adapter Seam (Qwen4 & Muse-Glimmer-1.5-30B)
// ============================================================================
// Verified against `gguf_unsloth_dflash_q4km_header.json`, `llamacpp_dflash.cpp`,
// `llamacpp_dflash2.cpp`, and `V035_REFRESH_AUDIT.md §3`:
//   - Muse-Glimmer-1.5 DFlash-2 uses NEOX RoPE even while the target backbone uses NORM RoPE!
//   - Stock Muse-Glimmer-1.5 DFlash-2 GGUFs omit `logit_scale` & `final_logit_softcapping`, so
//     the engine MUST inherit `output_multiplier=0.19611613513818404` & `softcap=20.0` from target!
struct DFlash2Config {
    const char* gguf_arch                       = "dflash";
    ModelFamily family                          = ModelFamily::kQwen4;
    int         num_layers                      = 5;
    int         hidden_size                     = QfnSpec::kEmbd;
    int         ffn_size                        = 0;
    int         vocab_size                      = QfnSpec::kVocab;
    int         num_heads                       = 24;
    int         num_kv_heads                    = 2;
    int         head_dim                        = 256;
    int         sliding_window                  = 2048;
    int         block_size                      = 8;
    int         mask_token_id                   = 0;
    float       rms_norm_eps                    = 1e-6f;
    float       rope_theta                      = 1e7f;
    RopeKind    rope_kind                       = RopeKind::kNeox;
    int         conv_kernel_size                = 0;
    int         conv_group_size                 = 0;
    int         selector_rank                   = 0;
    int         selector_top_k                  = 0;
    int         n_target_layers                 = 5;
    int         target_layers[8]                = {0, 0, 0, 0, 0, -1, -1, -1};
    bool        causal_block                    = false;
    bool        inherit_target_logit_transform  = false;
    float       output_multiplier               = 1.0f;
    float       final_logit_softcap             = 0.0f;
    bool        softcap_after_correction        = false; // false = pre-selector softcap (llamacpp_dflash2.cpp:176)

    inline bool rope_is_neox() const noexcept { return rope_kind == RopeKind::kNeox; }
    inline bool vocab_matches(int target_n_vocab) const noexcept {
        return vocab_size > 0 && target_n_vocab == vocab_size;
    }
};

static inline DFlash2Config make_muse_glimmer15_dflash2_config() {
    DFlash2Config c{};
    c.gguf_arch                      = "dflash";
    c.family                         = ModelFamily::kMuseGlimmer15;
    c.num_layers                     = MuseGlimmer15SpecT<2>::kDrafterLayers;       // 5
    c.hidden_size                    = MuseGlimmer15SpecT<2>::kEmbd;                // 6656
    c.ffn_size                       = MuseGlimmer15SpecT<2>::kDenseFfn;            // 19968
    c.vocab_size                     = MuseGlimmer15SpecT<2>::kVocab;               // 202048
    c.num_heads                      = 32;
    c.num_kv_heads                   = 8;
    c.head_dim                       = 128;
    c.sliding_window                 = 2048;
    c.block_size                     = MuseGlimmer15SpecT<2>::kDrafterBlockSize;    // 16
    c.mask_token_id                  = MuseGlimmer15SpecT<2>::kDrafterMaskTokenId;  // 201818
    c.rms_norm_eps                   = 1e-5f;
    c.rope_theta                     = 500000.0f;
    c.rope_kind                      = MuseGlimmer15SpecT<2>::kDrafterRopeKind;     // kNeox (target is kNorm!)
    c.conv_kernel_size               = MuseGlimmer15SpecT<2>::kDrafterConvKernel;   // 2
    c.conv_group_size                = MuseGlimmer15SpecT<2>::kDrafterConvGroup;    // 16
    c.selector_rank                  = MuseGlimmer15SpecT<2>::kDrafterSelectorRank; // 256
    c.selector_top_k                 = MuseGlimmer15SpecT<2>::kDrafterSelectorTopK; // 16
    c.n_target_layers                = 5;
    const int tl[5]                  = {2, 14, 26, 38, 50};
    for (int i = 0; i < 5; ++i) c.target_layers[i] = tl[i];
    c.causal_block                   = false;
    c.inherit_target_logit_transform = true;
    c.output_multiplier              = MuseGlimmer15SpecT<2>::kOutputMultiplier;    // 0.19611613513818404
    c.final_logit_softcap            = MuseGlimmer15SpecT<2>::kFinalLogitSoftcap;   // 20.0
    c.softcap_after_correction       = false;
    return c;
}

class DFlash2DrafterAdapter final : public IDrafter {
public:
    using ProposeFn = bool (*)(void* ctx, const DraftRequest& req, DraftProposal& out);
    using ResetFn   = void (*)(void* ctx);

    DFlash2DrafterAdapter(int block_size, int swa_window, size_t kv_bytes,
                          void* ctx = nullptr, ProposeFn propose_fn = nullptr, ResetFn reset_fn = nullptr)
        : kv_bytes_(kv_bytes), ctx_(ctx), propose_fn_(propose_fn), reset_fn_(reset_fn) {
        cfg_.block_size     = block_size;
        cfg_.sliding_window = swa_window;
    }

    DFlash2DrafterAdapter(const DFlash2Config& cfg, size_t kv_bytes,
                          void* ctx = nullptr, ProposeFn propose_fn = nullptr, ResetFn reset_fn = nullptr)
        : cfg_(cfg), kv_bytes_(kv_bytes), ctx_(ctx), propose_fn_(propose_fn), reset_fn_(reset_fn) {}

    DrafterKind kind() const noexcept override { return DrafterKind::kDFlash2; }
    const char* name() const noexcept override {
        return (cfg_.family == ModelFamily::kMuseGlimmer15) ? "DFlash2-MuseGlimmer15" : "DFlash2-Qwen4";
    }
    int         block_size() const noexcept override { return cfg_.block_size; }
    int         max_draft_tokens() const noexcept override { return std::max(0, cfg_.block_size - 1); }
    size_t      kv_cache_bytes() const noexcept override { return kv_bytes_; }
    bool        requires_prefill_ingest() const noexcept override { return true; }
    int         window() const noexcept { return cfg_.sliding_window; }
    RopeKind    rope_kind() const noexcept { return cfg_.rope_kind; }
    const DFlash2Config& config() const noexcept { return cfg_; }

    template <typename Spec>
    void inherit_target_logit_transform() noexcept {
        if (cfg_.inherit_target_logit_transform) {
            cfg_.output_multiplier   = Spec::kOutputMultiplier;
            cfg_.final_logit_softcap = Spec::kFinalLogitSoftcap;
        }
    }

    bool validate_vocab_match(int target_n_vocab) const noexcept {
        return cfg_.vocab_matches(target_n_vocab);
    }

    void reset() override {
        if (reset_fn_) reset_fn_(ctx_);
    }
    void on_commit(const int32_t*, int, int) override {}
    void on_rollback(int) override {}
    bool propose(const DraftRequest& req, DraftProposal& out) override {
        out = DraftProposal{};
        out.source = DrafterKind::kDFlash2;
        if (!propose_fn_) return true;
        return propose_fn_(ctx_, req, out);
    }

private:
    DFlash2Config cfg_{};
    size_t        kv_bytes_   = 0;
    void*         ctx_        = nullptr;
    ProposeFn     propose_fn_ = nullptr;
    ResetFn       reset_fn_   = nullptr;
};

// ============================================================================
// 9. Built-In Single-Layer NextN MTP Spec & Seam (NemoChonk blk.40 & GLM-5.3 blk.45)
// ============================================================================
struct MtpSingleLayerConfig {
    ModelFamily   family                  = ModelFamily::kNemoChonk95B;
    const char*   gguf_arch               = "nemochonk";
    int           mtp_block_id            = 40;   // blk.40 (NemoChonk) or blk.45 (GLM-5.3)
    int           depth                   = 3;    // max autoregressive MTP draft depth (3 NemoChonk, 1 GLM-5.3)
    int           hidden_size             = 3072;
    int           vocab_size              = 262144;
    AttnKind      attn_kind               = AttnKind::kNoPeDsaMqa;
    FfnKind       ffn_kind                = FfnKind::kLatentMoERelu2Clamp;
    int           num_heads               = 16;
    int           num_kv_heads            = 1;
    int           head_dim                = 256;
    int           idx_heads               = 4;
    int           idx_dim                 = 128;
    int           idx_topk                = 2048;
    int           idx_pool_stride         = 1;
    int           n_experts               = 512;
    int           top_k                   = 10;
    int           latent_dim              = 768;
    int           moe_inter               = 4096;
    bool          shortcut_moe_pos1       = true;
    bool          uses_native_mxfp4       = true;
    float         routed_scaling_factor   = 3.16f;
    float         swiglu_limit            = 0.0f;
    float         relu2_clamp_limit       = 16.0f;
    bool          index_share_for_iter    = false;
};

static inline MtpSingleLayerConfig make_nemochonk95b_mtp_config() {
    MtpSingleLayerConfig c{};
    c.family                = ModelFamily::kNemoChonk95B;
    c.gguf_arch             = "nemochonk";
    c.mtp_block_id          = 40;
    c.depth                 = 3;
    c.hidden_size           = NemoChonk95BSpecT<2>::kEmbd;                // 3072
    c.vocab_size            = NemoChonk95BSpecT<2>::kVocab;               // 262144
    c.attn_kind             = AttnKind::kNoPeDsaMqa;
    c.ffn_kind              = FfnKind::kLatentMoERelu2Clamp;
    c.num_heads             = 16;
    c.num_kv_heads          = 1;
    c.head_dim              = 256;
    c.idx_heads             = 4;
    c.idx_dim               = 128;
    c.idx_topk              = 2048;
    c.idx_pool_stride       = 1;
    c.n_experts             = 512;
    c.top_k                 = 10;
    c.latent_dim            = 768;
    c.moe_inter             = 4096;
    c.shortcut_moe_pos1     = true;
    c.uses_native_mxfp4     = true;
    c.routed_scaling_factor = 3.16f;
    c.swiglu_limit          = 0.0f;
    c.relu2_clamp_limit     = 16.0f;
    c.index_share_for_iter  = false;
    return c;
}

static inline MtpSingleLayerConfig make_glm53_mtp_config() {
    MtpSingleLayerConfig c{};
    c.family                = ModelFamily::kGlm53Flash;
    c.gguf_arch             = "glm5-next";
    c.mtp_block_id          = 45;
    c.depth                 = 1;
    c.hidden_size           = Glm53FlashSpecT<2>::kEmbd;                  // 4096
    c.vocab_size            = Glm53FlashSpecT<2>::kVocab;                 // 154880
    c.attn_kind             = AttnKind::kMlaSparse;
    c.ffn_kind              = FfnKind::kStandardMoE;
    c.num_heads             = 64;
    c.num_kv_heads          = 1;
    c.head_dim              = 256;
    c.idx_heads             = 32;
    c.idx_dim               = 128;
    c.idx_topk              = 2048;
    c.idx_pool_stride       = 4;
    c.n_experts             = 288;
    c.top_k                 = 8;
    c.latent_dim            = 0;
    c.moe_inter             = 2048;
    c.shortcut_moe_pos1     = false;
    c.uses_native_mxfp4     = false;
    c.routed_scaling_factor = 2.5f;
    c.swiglu_limit          = 10.0f;
    c.relu2_clamp_limit     = 0.0f;
    c.index_share_for_iter  = true;
    return c;
}

class MtpDrafterAdapter final : public IDrafter {
public:
    using ProposeFn = bool (*)(void* ctx, const DraftRequest& req, DraftProposal& out);

    explicit MtpDrafterAdapter(const MtpSingleLayerConfig& cfg, size_t kv_bytes = 0,
                               void* ctx = nullptr, ProposeFn propose_fn = nullptr)
        : cfg_(cfg), kv_bytes_(kv_bytes), ctx_(ctx), propose_fn_(propose_fn) {}

    DrafterKind kind() const noexcept override { return DrafterKind::kMtp; }
    const char* name() const noexcept override {
        return (cfg_.family == ModelFamily::kNemoChonk95B) ? "MTP-NemoChonk-blk40" : "MTP-GLM53-blk45";
    }
    int         block_size() const noexcept override { return cfg_.depth + 1; }
    int         max_draft_tokens() const noexcept override { return cfg_.depth; }
    size_t      kv_cache_bytes() const noexcept override { return kv_bytes_; }
    bool        requires_prefill_ingest() const noexcept override { return true; }
    const MtpSingleLayerConfig& config() const noexcept { return cfg_; }

    void reset() override { committed_pos_ = 0; }
    void on_commit(const int32_t*, int n_committed, int new_pos) override {
        if (n_committed > 0) committed_pos_ = new_pos;
    }
    void on_rollback(int committed_pos) override { committed_pos_ = committed_pos; }
    bool propose(const DraftRequest& req, DraftProposal& out) override {
        out = DraftProposal{};
        out.source = DrafterKind::kMtp;
        if (req.k_active <= 0 || !propose_fn_) return true;
        DraftRequest clamped = req;
        clamped.k_active = std::min(req.k_active, max_draft_tokens());
        return propose_fn_(ctx_, clamped, out);
    }

private:
    MtpSingleLayerConfig cfg_{};
    size_t               kv_bytes_      = 0;
    int                  committed_pos_ = 0;
    void*                ctx_           = nullptr;
    ProposeFn            propose_fn_    = nullptr;
};

}  // namespace draft
}  // namespace gx
