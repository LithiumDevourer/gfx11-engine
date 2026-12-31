// src/mtp/ragged_spec_v05.hpp — gfx11-engine v0.5.0 Track S3:
// B=1 Full DICE Spec + Solo-Return Re-Prime + ForeSpark/DScale/TableTune/D-cut/CurveK
// Ragged Multi-Slot Speculative Decode Planner, Packer & Exact DICE Verifier
//
// Clean-room MIT/Apache-2.0 distilled implementation:
//   - ForeSpark (arXiv:2611.13442v2): work-conserving marginal-utility draft/verify allocation
//   - DScale (arXiv:2609.37532v1): zero-padding contiguous ragged packing (slot_t, pos_t, par_t)
//   - TableTune (arXiv:2610.38968v2): self-correcting online step-time model
//   - D-cut (arXiv:2607.14647v1): confidence-based verification depth pruning + sibling lane donation
//   - CurveK (arXiv:2612.05252v1): position-specific empirical acceptance-curve tracking P(accept >= k)
//   - sglang ragged_verify.py / online_acceptance_estimator.py (Apache-2.0)
//   - Strata batch_window_planner.hpp (MIT) fail-closed mode parsing
//
// Strictly outside gx::tp2::Args (0 bytes added to Args). Pure C++20 host + HIP compatible.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <vector>

#include "common/model_spec.hpp"

#if defined(__HIPCC__)
#include "mtp/dice_prng.hpp"
#else
// Pure C++20 host compatibility mirror of src/mtp/dice_prng.hpp (0-ULP identical arithmetic).
// Used only when compiling standalone CPU unit tests without HIP device extensions.
namespace gx_dice {

struct DiceSampleCfg {
    float temp = 0.0f;
    float top_p = 1.0f;
    float min_p = 0.0f;
    int top_k = 0;
    uint64_t seed = 42ull;

    inline bool is_stochastic() const { return temp > 1e-5f; }
    inline bool is_filtered() const {
        return is_stochastic() && (top_k > 0 || top_p < 1.0f || min_p > 0.0f);
    }
};

static inline uint64_t sm64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ull;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebull;
    return x ^ (x >> 31);
}

static constexpr float dice_u23_to_float(uint32_t x23) {
    return ((float)x23 + 0.5f) * (1.0f / 8388608.0f);
}
static_assert(dice_u23_to_float(0u) > 0.0f && dice_u23_to_float(0x7FFFFFu) < 1.0f,
              "dice_gumbel u must be strictly in IEEE-754 float32 (0, 1)");

static inline float dice_gumbel_from_u23(uint32_t x23) {
    const float u = dice_u23_to_float(x23);
    return -std::log(-std::log(u));
}

static inline float dice_gumbel(uint64_t seed, int abs_pos, int32_t vocab_id) {
    uint64_t h = sm64(seed ^ 0x517cc1b727220a95ull);
    h = sm64(h ^ ((uint64_t)(uint32_t)abs_pos * 0x9e3779b97f4a7c15ull));
    h = sm64(h ^ ((uint64_t)(uint32_t)vocab_id * 0xbf58476d1ce4e5b9ull));
    return dice_gumbel_from_u23((uint32_t)(h >> 41));
}

static inline int dice_select_topk(const float* val, const int* idx, int nc, double mx, double sum,
                                   const DiceSampleCfg& cfg, int abs_pos) {
    if (nc <= 0 || !(sum > 0.0)) return 0;
    const float inv_t = 1.0f / cfg.temp;
    std::vector<int> ord((size_t)nc);
    for (int i = 0; i < nc; ++i) ord[(size_t)i] = i;
    std::sort(ord.begin(), ord.end(), [&](int a, int b) {
        if (val[a] != val[b]) return val[a] > val[b];
        return idx[a] < idx[b];
    });
    const size_t want = (cfg.top_k > 0 && cfg.top_k < nc) ? (size_t)cfg.top_k : (size_t)nc;
    ord.resize(want);

    std::vector<double> pv(ord.size());
    for (size_t k = 0; k < ord.size(); ++k)
        pv[k] = std::exp((double)val[(size_t)ord[k]] * (double)inv_t - mx) / sum;

    const double pmax = pv[0];
    double acc = 0.0;
    int best_id = idx[(size_t)ord[0]];
    float best_sc = -std::numeric_limits<float>::infinity();
    for (size_t k = 0; k < ord.size(); ++k) {
        if (k > 0 && cfg.min_p > 0.0f && pv[k] < (double)cfg.min_p * pmax) break;
        const int gid = idx[(size_t)ord[k]];
        const float sc = val[(size_t)ord[k]] * inv_t + dice_gumbel(cfg.seed, abs_pos, gid);
        if (sc > best_sc || (sc == best_sc && gid < best_id)) {
            best_sc = sc;
            best_id = gid;
        }
        acc += pv[k];
        if (cfg.top_p < 1.0f && acc >= (double)cfg.top_p) break;
    }
    return best_id;
}

}  // namespace gx_dice
#endif

namespace gx {
namespace v05 {

// ============================================================================
// Constants & Runtime Fail-Closed Serving Spec Toggle (`GX_V05_SERVE_SPEC`)
// ============================================================================
static constexpr int kMaxRaggedSpecSlots = 16;  // B=1..16 ragged multi-slot spec ceiling
static constexpr int kMaxRaggedPackSlots = 32;  // supports B=17..32 clean non-spec packing
static constexpr int kMaxRaggedTokens    = 32;  // max verify budget T_cap (32 with v0.4.0 WMMA)
static constexpr int kCurveKMaxDepth     = 16;  // position-specific acceptance depths 1..16
static constexpr int kDf2TapRingMaxWin   = 64;  // max tap ring slots per request
static constexpr int kDf2DefaultTapWin   = 16;  // default 16 tokens <= 320 KiB/slot on 35B
static constexpr int kDf2DefaultNTaps    = 5;   // 5 tapped target layers (35B & QFN)
static constexpr int kSamPriorityMinLen  = 8;   // SAM exact-suffix match length for Tier-1 priority

enum ServeSpecMode : int {
    kServeSpecLegacySlot0Greedy = 0,  // legacy v0.3.5 greedy Slot-0 only
    kServeSpecB1FullDiceReprime = 1,  // B=1 full DICE + penalties + schema + solo-return re-prime
    kServeSpecRaggedMultiSlot   = 2,  // default: B=1..16 ragged multi-slot spec + B=1 full DICE
};

// Fail-closed env parser for GX_V05_SERVE_SPEC:
//   nullptr / "" -> 2 (default ragged multi-slot spec)
//   "0"          -> 0 (legacy greedy Slot 0)
//   "1"          -> 1 (B=1 full DICE + penalties + re-prime)
//   "2"          -> 2 (B=1..16 ragged multi-slot spec)
//   anything else -> 0 (fail-closed)
static constexpr int parse_serve_spec_mode(const char* raw) noexcept {
    if (raw == nullptr || raw[0] == '\0') return kServeSpecRaggedMultiSlot;
    if (raw[0] == '0' && raw[1] == '\0') return kServeSpecLegacySlot0Greedy;
    if (raw[0] == '1' && raw[1] == '\0') return kServeSpecB1FullDiceReprime;
    if (raw[0] == '2' && raw[1] == '\0') return kServeSpecRaggedMultiSlot;
    return kServeSpecLegacySlot0Greedy;
}

static inline int v05_serve_spec_mode() noexcept {
    static const int mode = []() -> int {
        const char* kill = std::getenv("GX_SERVE_NO_SPEC");
        if (kill != nullptr && kill[0] != '\0' && !(kill[0] == '0' && kill[1] == '\0')) {
            return kServeSpecLegacySlot0Greedy;
        }
        return parse_serve_spec_mode(std::getenv("GX_V05_SERVE_SPEC"));
    }();
    return mode;
}

static inline bool v05_b1_dice_spec_enabled() noexcept {
    return v05_serve_spec_mode() >= kServeSpecB1FullDiceReprime;
}

static inline bool v05_ragged_ms_spec_enabled() noexcept {
    return v05_serve_spec_mode() >= kServeSpecRaggedMultiSlot;
}

// Verify tile budget T_cap matching roadmap §1.3 & §4.3:
//   - 32 when v0.4.0 Wave32 WMMA (BN=16/32) is active
//   - 16 on 35B (kEmbd <= 2048) and 8 on QFN (kEmbd > 2048) under v0.3.5 VALU/sdot4
static constexpr int default_verify_t_cap(int embd, bool wmma_active) noexcept {
    if (wmma_active) return 32;
    return (embd <= 2048) ? 16 : 8;
}

// ============================================================================
// Part 3A — Per-Slot DFlash-2 Tap Ring, CurveK Table, TableTune & Re-Prime
// ============================================================================

// Lightweight per-slot FP16 HC-mean tap ring descriptor.
// On Qwen4-35B (n_taps=5, H=2048, win=16): 16 * 5 * 2048 * 2 B = 327,680 B = 320 KiB/slot.
struct Df2TapRing {
    int win = kDf2DefaultTapWin;
    int n_taps = kDf2DefaultNTaps;
    int hidden_dim = 2048;
    int head = 0;               // next write index in [0 .. win-1]
    int count = 0;              // valid contiguous taps currently stored [0 .. win]
    int last_pos = -1;          // logical pos of most recently recorded tap
    int last_ingested_pos = -1; // highest pos ingested into Card-0 DFlash-2 KV ring
    uint16_t* dev_f16 = nullptr;
    std::vector<uint16_t> host_f16;
    int32_t pos_ring[kDf2TapRingMaxWin] = {};

    inline size_t elems_per_token() const noexcept {
        return (size_t)((n_taps > 0) ? n_taps : 0) * (size_t)((hidden_dim > 0) ? hidden_dim : 0);
    }
    inline size_t bytes_per_token() const noexcept { return elems_per_token() * sizeof(uint16_t); }
    inline size_t total_bytes() const noexcept {
        return (size_t)((win > 0) ? win : 0) * bytes_per_token();
    }

    inline void reset(int new_win = kDf2DefaultTapWin, int new_n_taps = kDf2DefaultNTaps,
                      int new_hidden = 2048) {
        win = std::clamp(new_win, 1, kDf2TapRingMaxWin);
        n_taps = std::max(1, new_n_taps);
        hidden_dim = std::max(1, new_hidden);
        head = 0;
        count = 0;
        last_pos = -1;
        last_ingested_pos = -1;
        std::memset(pos_ring, 0, sizeof(pos_ring));
    }

    inline void allocate_host() {
        const size_t need = (size_t)win * elems_per_token();
        host_f16.assign(need, 0u);
    }

    // Record one committed token's FP16 HC-mean tap at logical position `pos`.
    // Enforces strict contiguity: a non-adjacent pos resets the ring so stale taps never mix.
    inline void record_tap(int pos, const uint16_t* f16_data = nullptr) {
        if (pos < 0 || win <= 0) return;
        if (count > 0 && pos != last_pos + 1) {
            head = 0;
            count = 0;
            last_ingested_pos = -1;
        }
        const int idx = head;
        pos_ring[idx] = pos;
        if (f16_data != nullptr && !host_f16.empty()) {
            const size_t ept = elems_per_token();
            if (((size_t)idx + 1u) * ept <= host_f16.size()) {
                std::memcpy(host_f16.data() + (size_t)idx * ept, f16_data, ept * sizeof(uint16_t));
            }
        }
        head = (head + 1) % win;
        if (count < win) ++count;
        last_pos = pos;
    }

    inline void record_tap_span(int pos0, int n_acc, const uint16_t* f16_span = nullptr) {
        const size_t ept = elems_per_token();
        for (int j = 0; j < n_acc; ++j) {
            const uint16_t* p = (f16_span != nullptr) ? (f16_span + (size_t)j * ept) : nullptr;
            record_tap(pos0 + j, p);
        }
    }

    // Roll back ring state to `new_last_pos` (e.g., if truncated/rewound).
    inline void rollback_to_pos(int new_last_pos) {
        if (count <= 0) return;
        if (new_last_pos < last_pos - count + 1) {
            head = 0;
            count = 0;
            last_pos = -1;
            last_ingested_pos = -1;
            return;
        }
        while (count > 0 && last_pos > new_last_pos) {
            head = (head + win - 1) % win;
            --count;
            --last_pos;
        }
        if (count == 0) last_pos = -1;
        if (last_ingested_pos > last_pos) last_ingested_pos = last_pos;
    }

    // Oldest ring index when count > 0.
    inline int oldest_index() const noexcept {
        return (count < win) ? 0 : head;
    }

    // Extract chronological (oldest -> newest) logical positions and optional FP16 payload
    // for solo DFlash-2 re-prime ingestion.
    inline int extract_chronological(std::vector<int>& out_pos,
                                     std::vector<uint16_t>* out_f16 = nullptr) const {
        out_pos.clear();
        if (out_f16) out_f16->clear();
        if (count <= 0 || win <= 0) return 0;
        const int start = oldest_index();
        const size_t ept = elems_per_token();
        const bool copy_data = (out_f16 != nullptr && host_f16.size() >= (size_t)win * ept);
        out_pos.reserve((size_t)count);
        if (copy_data) out_f16->resize((size_t)count * ept);
        for (int k = 0; k < count; ++k) {
            const int idx = (start + k) % win;
            out_pos.push_back(pos_ring[idx]);
            if (copy_data) {
                std::memcpy(out_f16->data() + (size_t)k * ept,
                            host_f16.data() + (size_t)idx * ept, ept * sizeof(uint16_t));
            }
        }
        return count;
    }

    inline bool has_contiguous_tail_at(int expected_last_pos) const noexcept {
        return count > 0 && last_pos == expected_last_pos;
    }
};

// CurveK (arXiv:2612.05252v1) position-specific empirical acceptance table.
// Tracks P(accepted_drafts >= k) at each 1-indexed draft depth k in [1..kCurveKMaxDepth].
// Note: marginal gain of adding the k-th draft token is exactly P(accepted_drafts >= k)
// because E[accepted_drafts | K] = sum_{k=1..K} P(accepted_drafts >= k).
struct CurveKTable {
    static constexpr float kDefaultDecay = 0.92f;
    static constexpr float kPriorWeight  = 2.0f;

    float trials[kCurveKMaxDepth]        = {};
    float hits[kCurveKMaxDepth]          = {};
    float accept_at_pos[kCurveKMaxDepth] = {};  // smoothed empirical P(accept >= k) for k = j + 1
    uint64_t obs_count = 0;

    inline void reset(float init_alpha = 0.55f) {
        const float a = std::clamp(init_alpha, 0.05f, 0.98f);
        float p = a;
        for (int j = 0; j < kCurveKMaxDepth; ++j) {
            trials[j] = 0.0f;
            hits[j] = 0.0f;
            accept_at_pos[j] = p;
            p *= a;
        }
        obs_count = 0;
    }

    // Observe one verified speculative window with `drafted_k` draft tokens and
    // `accepted_drafts in [0 .. drafted_k]` accepted draft tokens (excluding the mandatory bonus).
    inline void observe(int drafted_k, int accepted_drafts, float decay = kDefaultDecay) {
        if (drafted_k <= 0) return;
        const int lim = std::min(drafted_k, kCurveKMaxDepth);
        const int acc = std::clamp(accepted_drafts, 0, lim);
        for (int j = 0; j < lim; ++j) {
            trials[j] = trials[j] * decay + 1.0f;
            hits[j]   = hits[j]   * decay + ((acc >= (j + 1)) ? 1.0f : 0.0f);
            accept_at_pos[j] = (trials[j] > 1e-6f) ? (hits[j] / trials[j]) : 0.0f;
        }
        ++obs_count;
    }

    // Empirical-Bayes monotone survival probability P(accepted_drafts >= k_1based),
    // smoothly blending observed CurveK counts with geometric prior alpha_ema^k.
    inline float prob_accept_ge(int k_1based, float alpha_ema) const noexcept {
        if (k_1based <= 0) return 1.0f;
        const float a = std::clamp(alpha_ema, 0.05f, 0.98f);
        if (k_1based > kCurveKMaxDepth) {
            const float p_end = prob_accept_ge(kCurveKMaxDepth, a);
            return p_end * std::pow(a, (float)(k_1based - kCurveKMaxDepth));
        }
        float prev = 1.0f;
        float prior = 1.0f;
        for (int j = 0; j < k_1based; ++j) {
            prior *= a;
            const float raw = (hits[j] + kPriorWeight * prior) / (trials[j] + kPriorWeight);
            prev = std::min(prev, std::clamp(raw, 0.0f, 1.0f));
        }
        return prev;
    }

    // Expected total committed tokens (1 mandatory anchor/bonus + sum_{k=1..K} P(accept >= k)).
    inline float expected_committed(int K, float alpha_ema) const noexcept {
        float e = 1.0f;
        for (int k = 1; k <= K; ++k) e += prob_accept_ge(k, alpha_ema);
        return e;
    }
};

// TableTune (arXiv:2610.38968v2) online self-correcting step-time table indexed by total packed
// verify tokens T_tot in [1 .. kMaxRaggedTokens].
struct TableTuneStepModel {
    float step_ms[kMaxRaggedTokens + 1] = {};
    uint32_t samples[kMaxRaggedTokens + 1] = {};
    float ema_lr = 0.20f;

    inline void init_roofline(float base_t1_ms = 5.5f, float slope_lo_ms = 0.10f,
                              float slope_hi_ms = 0.35f, int knee_t = 16) {
        step_ms[0] = base_t1_ms;
        samples[0] = 0;
        for (int t = 1; t <= kMaxRaggedTokens; ++t) {
            const int lo = std::min(t - 1, std::max(0, knee_t - 1));
            const int hi = std::max(0, t - knee_t);
            step_ms[t] = base_t1_ms + slope_lo_ms * (float)lo + slope_hi_ms * (float)hi;
            samples[t] = 0;
        }
    }

    inline void observe(int T_tot, float measured_ms) {
        if (T_tot < 1 || T_tot > kMaxRaggedTokens || !(measured_ms > 0.0f)) return;
        if (samples[T_tot] == 0) {
            step_ms[T_tot] = measured_ms;
        } else {
            step_ms[T_tot] = (1.0f - ema_lr) * step_ms[T_tot] + ema_lr * measured_ms;
        }
        ++samples[T_tot];
    }

    inline float predict_ms(int T_tot) const noexcept {
        const int t = std::clamp(T_tot, 1, kMaxRaggedTokens);
        return (step_ms[t] > 1e-4f) ? step_ms[t] : 5.5f;
    }

    // CurveK + TableTune peak-throughput draft depth k* for a single slot at base batch T_base.
    inline int optimal_k(const CurveKTable& ck, float alpha_ema, int T_base, int K_max) const noexcept {
        int best_k = 0;
        float best_tps = 1.0f / predict_ms(T_base);
        for (int k = 1; k <= K_max && (T_base + k) <= kMaxRaggedTokens; ++k) {
            const float tps = ck.expected_committed(k, alpha_ema) / predict_ms(T_base + k);
            if (tps > best_tps) {
                best_tps = tps;
                best_k = k;
            }
        }
        return best_k;
    }
};

// Per-slot speculative state (Part 3A).
// Removes the legacy greedy-only restriction: works uniformly across greedy, T>0 DICE,
// sparse GPU penalties, and json_schema bitmask constraints.
struct SlotSpecState {
    int slot_id = -1;
    bool active = false;
    bool allow_spec = true;
    bool has_penalties = false;
    bool has_json_schema = false;
    bool df2_primed = false;
    int64_t df2_owner_gen = 0;

    int pos = 0;
    int rem_tokens = 0;
    int slot_kv_max = 0;
    int32_t anchor_tok = 0;

    gx_dice::DiceSampleCfg dice_cfg{};
    Df2TapRing tap_ring{};
    float alpha_ema = 0.55f;
    CurveKTable curvek{};

    int last_sam_match_len = 0;
    int consecutive_zero_accept = 0;

    // Telemetry (GUARDRAILS §3.6: true draft_acc = total_accepted_drafts / total_drafted)
    uint64_t total_windows = 0;
    uint64_t total_drafted = 0;
    uint64_t total_accepted_drafts = 0;
    uint64_t total_committed = 0;
    uint64_t reprime_count = 0;

    inline void init(int sid, int kv_max, int max_toks, const gx_dice::DiceSampleCfg& cfg,
                     bool spec_allowed = true, bool penalties_on = false, bool schema_on = false,
                     int tap_win = kDf2DefaultTapWin, int n_taps = kDf2DefaultNTaps,
                     int hidden_dim = 2048) {
        slot_id = sid;
        active = true;
        allow_spec = spec_allowed;
        has_penalties = penalties_on;
        has_json_schema = schema_on;
        df2_primed = false;
        df2_owner_gen = 0;
        pos = 0;
        rem_tokens = max_toks;
        slot_kv_max = kv_max;
        anchor_tok = 0;
        dice_cfg = cfg;
        tap_ring.reset(tap_win, n_taps, hidden_dim);
        alpha_ema = 0.55f;
        curvek.reset(alpha_ema);
        last_sam_match_len = 0;
        consecutive_zero_accept = 0;
        total_windows = 0;
        total_drafted = 0;
        total_accepted_drafts = 0;
        total_committed = 0;
        reprime_count = 0;
    }

    inline void retire() {
        active = false;
        df2_primed = false;
        tap_ring.reset(tap_ring.win, tap_ring.n_taps, tap_ring.hidden_dim);
    }

    inline float draft_acceptance_rate() const noexcept {
        return (total_drafted > 0) ? ((float)total_accepted_drafts / (float)total_drafted) : 0.0f;
    }

    // Update EMA & CurveK from one verified speculative step.
    inline void observe_verify(int drafted_k, int accepted_drafts, float ema_lr = 0.20f) {
        const int acc_d = std::clamp(accepted_drafts, 0, std::max(0, drafted_k));
        const int a_tot = acc_d + 1;
        ++total_windows;
        total_committed += (uint64_t)a_tot;
        if (drafted_k > 0) {
            total_drafted += (uint64_t)drafted_k;
            total_accepted_drafts += (uint64_t)acc_d;
            curvek.observe(drafted_k, acc_d);
            // Truncated-geometric MLE per-token acceptance rate: drafts up to & including first
            // rejection carry unbiased labels (matching sglang online_acceptance_estimator.py).
            const int graded = std::min(drafted_k, acc_d + 1);
            const float step_rate = (float)acc_d / (float)graded;
            alpha_ema = std::clamp((1.0f - ema_lr) * alpha_ema + ema_lr * step_rate, 0.05f, 0.98f);
            if (acc_d == 0) {
                ++consecutive_zero_accept;
            } else {
                consecutive_zero_accept = 0;
            }
        }
    }
};

// Trigger check for solo-return auto-reprime on ANY slot `s` (not just Slot 0!).
// Works for greedy, T>0 DICE, penalties, and json_schema whenever serve spec mode >= 1.
static inline bool can_reprime_solo(const SlotSpecState& slot, int n_dec, int n_pf_rem,
                                    bool queue_empty, bool df2_ready,
                                    int spec_mode = v05_serve_spec_mode()) noexcept {
    if (spec_mode < kServeSpecB1FullDiceReprime) return false;
    if (!df2_ready || !slot.active || !slot.allow_spec) return false;
    if (n_dec != 1 || n_pf_rem != 0 || !queue_empty) return false;
    if (slot.df2_primed) return false;
    if (slot.rem_tokens < 2) return false;
    if (slot.pos + 2 >= slot.slot_kv_max) return false;
    // After advancing to `slot.pos`, the most recent completed forward-pass tap lives at `pos - 1`.
    return slot.tap_ring.has_contiguous_tail_at(slot.pos - 1);
}

struct SoloReprimePlan {
    bool should_reprime = false;
    int slot_id = -1;
    int n_taps = 0;
    int first_pos = -1;
    int last_pos = -1;
    std::vector<int> tap_positions;
    std::vector<uint16_t> tap_f16;
};

// Coordinates Card-0 solo DFlash-2 ownership across slot arrivals/retirements so that
// transitioning Slot 0 -> B>=2 -> Slot k (for ANY slot k) automatically re-primes Slot k
// from its Df2TapRing + per-slot SAM history without dropping back to non-spec decode.
struct SoloReprimeController {
    int owner_slot = -1;
    int64_t owner_gen = 0;

    inline void reset() noexcept {
        owner_slot = -1;
        owner_gen = 0;
    }

    // Called when batch concurrency rises (n_dec >= 2 or another slot arrives/prefills).
    inline void on_concurrency_join(SlotSpecState* slots, int n_slots) noexcept {
        if (owner_slot >= 0 && owner_slot < n_slots) {
            slots[owner_slot].df2_primed = false;
        }
        owner_slot = -1;
    }

    // Called when a slot retires.
    inline void on_slot_retire(int sid, SlotSpecState* slots, int n_slots) noexcept {
        if (sid >= 0 && sid < n_slots) {
            slots[sid].retire();
        }
        if (owner_slot == sid) {
            owner_slot = -1;
        }
    }

    // Evaluates whether solo slot `slot` should re-prime Card-0 DFlash-2 + SAM now.
    // If triggered, extracts chronological taps from `slot.tap_ring`, transfers ownership,
    // and marks `slot.df2_primed = true`.
    inline SoloReprimePlan maybe_reprime_solo(SlotSpecState& slot, int n_dec, int n_pf_rem,
                                              bool queue_empty, bool df2_ready,
                                              int spec_mode = v05_serve_spec_mode()) {
        SoloReprimePlan plan{};
        if (!can_reprime_solo(slot, n_dec, n_pf_rem, queue_empty, df2_ready, spec_mode)) {
            return plan;
        }
        const int cnt = slot.tap_ring.extract_chronological(plan.tap_positions, &plan.tap_f16);
        if (cnt <= 0) return plan;
        plan.should_reprime = true;
        plan.slot_id = slot.slot_id;
        plan.n_taps = cnt;
        plan.first_pos = plan.tap_positions.front();
        plan.last_pos = plan.tap_positions.back();

        ++owner_gen;
        owner_slot = slot.slot_id;
        slot.df2_primed = true;
        slot.df2_owner_gen = owner_gen;
        slot.tap_ring.last_ingested_pos = plan.last_pos;
        ++slot.reprime_count;
        return plan;
    }
};

// ============================================================================
// Part 3B — ForeSpark + DScale + TableTune + D-cut + CurveK Ragged Planner
// ============================================================================

struct RaggedSlotInput {
    int slot_id = -1;
    int pos = 0;                 // logical KV position of anchor token
    int slot_kv_max = 0;         // maximum KV depth for this slot
    int rem_tokens = 0;          // remaining generation budget (max_tokens - emitted)
    int32_t anchor_tok = 0;      // current anchor token (sc.next_tok)
    bool allow_spec = true;
    int sam_match_len = 0;       // exact SAM/n-gram suffix match length L
    int sam_avail_drafts = 0;    // available SAM draft tokens
    float alpha_ema = 0.55f;     // per-slot rolling draft acceptance EMA
    const CurveKTable* curvek = nullptr;
    int max_draft_k = 0;         // 0 => planner default ceiling
    bool is_constrained = false; // true if json_schema bitmask active
    gx_dice::DiceSampleCfg dice_cfg{};
};

struct RaggedPlan {
    int n_dec = 0;
    int T_cap = 0;
    int T_tot = 0;
    bool spec_active = false;
    int slot_ids[kMaxRaggedPackSlots] = {};
    int draft_k[kMaxRaggedPackSlots] = {};
    int span_len[kMaxRaggedPackSlots] = {};
    float expected_accept[kMaxRaggedPackSlots] = {};
    float total_expected_accept = 0.0f;
    int sam_priority_slots = 0;
};

// D-cut (arXiv:2607.14647v1) concurrency-adaptive default confidence threshold.
// At B=1 matches http_server.hpp:3518 (0.38 on 35B, 0.48 on QFN); tightens with n_dec.
static inline float dcut_default_threshold(int n_dec, int embd = 2048) noexcept {
    const float base = (embd > 2048) ? 0.48f : 0.38f;
    if (n_dec <= 1) return base;
    if (n_dec == 2) return std::min(0.85f, base + 0.06f);
    if (n_dec <= 4) return std::min(0.88f, base + 0.12f);
    if (n_dec <= 8) return std::min(0.90f, base + 0.18f);
    return std::min(0.92f, base + 0.24f);
}

// Single-slot D-cut prefix confidence truncation.
// Returns longest prefix `keep in [0..K_s]` whose draft confidence stays >= threshold.
static inline int truncate_draft_dcut(const float* probs, int K_s, int n_dec,
                                      float custom_thr = -1.0f, int embd = 2048) noexcept {
    if (probs == nullptr || K_s <= 0) return 0;
    const float thr = (custom_thr >= 0.0f) ? custom_thr : dcut_default_threshold(n_dec, embd);
    int keep = 0;
    for (int j = 0; j < K_s; ++j) {
        if (probs[j] < thr) break;
        ++keep;
    }
    return keep;
}

// Cross-slot D-cut confidence truncation WITH lane donation to higher-confidence siblings:
//   1. Truncates every slot's planned draft prefix `planned_k[i]` at threshold `thr`.
//   2. Pools all pruned lanes (plus any spare T_cap headroom) and greedily donates them to
//      sibling slots that have additional candidate drafts (`kept[s] < max_avail_k[s]`) with
//      highest next-token draft confidence `>= thr`, respecting `sum(1 + kept[i]) <= T_cap`.
static inline int truncate_draft_dcut_batch(int n_dec, int T_cap, const int* planned_k,
                                            const int* max_avail_k,
                                            const float* const* draft_probs, int* out_kept_k,
                                            float custom_thr = -1.0f, int embd = 2048) noexcept {
    if (n_dec <= 0 || out_kept_k == nullptr) return 0;
    const int n = std::min(n_dec, kMaxRaggedPackSlots);
    const float thr = (custom_thr >= 0.0f) ? custom_thr : dcut_default_threshold(n, embd);

    int total_tokens = n;  // 1 mandatory anchor token per slot
    for (int i = 0; i < n; ++i) {
        const int pk = (planned_k != nullptr && planned_k[i] > 0) ? planned_k[i] : 0;
        const int mk = (max_avail_k != nullptr && max_avail_k[i] >= 0) ? max_avail_k[i] : pk;
        const int lim = std::min(pk, mk);
        const float* pr = (draft_probs != nullptr) ? draft_probs[i] : nullptr;
        const int kept = (pr != nullptr) ? truncate_draft_dcut(pr, lim, n, thr, embd) : lim;
        out_kept_k[i] = kept;
        total_tokens += kept;
    }

    // Clamp defensively if caller passed an over-budget planned_k
    while (total_tokens > T_cap) {
        int worst_i = -1;
        float worst_p = 2.0f;
        for (int i = 0; i < n; ++i) {
            if (out_kept_k[i] <= 0) continue;
            const float p = (draft_probs != nullptr && draft_probs[i] != nullptr)
                                ? draft_probs[i][out_kept_k[i] - 1]
                                : 0.0f;
            if (p < worst_p) {
                worst_p = p;
                worst_i = i;
            }
        }
        if (worst_i < 0) break;
        --out_kept_k[worst_i];
        --total_tokens;
    }

    // Donate freed lanes to sibling slots with highest next-token confidence >= thr
    int donated_lanes = 0;
    while (total_tokens < T_cap) {
        int best_i = -1;
        float best_p = thr;
        for (int i = 0; i < n; ++i) {
            const int mk = (max_avail_k != nullptr) ? max_avail_k[i] : 0;
            if (out_kept_k[i] >= mk) continue;
            if (draft_probs == nullptr || draft_probs[i] == nullptr) continue;
            const float p = draft_probs[i][out_kept_k[i]];
            if (p >= thr && (best_i < 0 || p > best_p)) {
                best_p = p;
                best_i = i;
            }
        }
        if (best_i < 0) break;
        ++out_kept_k[best_i];
        ++total_tokens;
        ++donated_lanes;
    }
    return donated_lanes;
}

class RaggedSpecPlanner {
public:
    static constexpr float kMinMarginalUtility = 0.05f;

    // ForeSpark + CurveK + TableTune ragged speculative budget allocator.
    // Guarantees:
    //   - Cleanly switches to T = n_dec non-spec when n_dec > T_cap / 2 or n_dec > 16.
    //   - Reserves 1 mandatory target/bonus token per slot (n_dec lanes).
    //   - Distributes remaining T_cap - n_dec lanes prioritizing SAM (L >= 8) first,
    //     then greedy marginal expected-accepted-token utility (CurveK P(accept >= k) or alpha^k),
    //     clamped by slot_kv_max - pos - 2 and rem_tokens - 1.
    //   - Strictly enforces sum(span_len[i]) == T_tot <= T_cap.
    static inline RaggedPlan plan_step(const RaggedSlotInput* slots, int n_dec, int T_cap,
                                       int max_spec_per_slot = 15,
                                       const TableTuneStepModel* step_model = nullptr,
                                       int spec_mode = kServeSpecRaggedMultiSlot) noexcept {
        RaggedPlan plan{};
        if (slots == nullptr || n_dec <= 0) return plan;

        const int n = std::min(n_dec, kMaxRaggedPackSlots);
        const int eff_cap = std::clamp(T_cap, n, kMaxRaggedTokens);
        plan.n_dec = n;
        plan.T_cap = eff_cap;
        plan.T_tot = n;
        plan.spec_active = false;
        plan.total_expected_accept = (float)n;

        for (int i = 0; i < n; ++i) {
            plan.slot_ids[i] = slots[i].slot_id;
            plan.draft_k[i] = 0;
            plan.span_len[i] = 1;
            plan.expected_accept[i] = 1.0f;
        }

        // Fail-closed / high-concurrency clean non-spec switch:
        //   - mode == 0 or (mode == 1 && n > 1)
        //   - n_dec > 16 or n_dec > T_cap / 2 or T_cap <= n_dec
        if (spec_mode <= kServeSpecLegacySlot0Greedy) return plan;
        if (spec_mode == kServeSpecB1FullDiceReprime && n > 1) return plan;
        if (n > kMaxRaggedSpecSlots || n > (eff_cap / 2) || eff_cap <= n ||
            max_spec_per_slot <= 0) {
            return plan;
        }

        int budget = eff_cap - n;
        int cap_i[kMaxRaggedSpecSlots] = {};
        int sam_cap[kMaxRaggedSpecSlots] = {};

        for (int i = 0; i < n; ++i) {
            const RaggedSlotInput& s = slots[i];
            if (!s.allow_spec) {
                cap_i[i] = 0;
                sam_cap[i] = 0;
                continue;
            }
            // KV safety ceiling: pos + (1 + K) + 1 <= slot_kv_max  <=>  K <= slot_kv_max - pos - 2
            const int kv_room = std::max(0, s.slot_kv_max - s.pos - 2);
            // Output length ceiling: anchor already produces 1 token, so max useful drafts = rem - 1
            const int rem_room = std::max(0, s.rem_tokens - 1);
            const int slot_max =
                (s.max_draft_k > 0) ? std::min(s.max_draft_k, max_spec_per_slot) : max_spec_per_slot;
            cap_i[i] = std::min({slot_max, kv_room, rem_room, budget});
            if (s.sam_match_len >= kSamPriorityMinLen && s.sam_avail_drafts > 0 && cap_i[i] > 0) {
                sam_cap[i] = std::min(cap_i[i], s.sam_avail_drafts);
                ++plan.sam_priority_slots;
            } else {
                sam_cap[i] = 0;
            }
        }

        auto marginal_util = [&](int i, int k_1based, bool sam_phase) -> float {
            const RaggedSlotInput& s = slots[i];
            const float a = std::clamp(s.alpha_ema, 0.05f, 0.98f);
            float u = (s.curvek != nullptr) ? s.curvek->prob_accept_ge(k_1based, a)
                                            : std::pow(a, (float)k_1based);
            if (sam_phase) {
                const float sam_base =
                    0.92f + 0.005f * (float)std::min(s.sam_match_len - kSamPriorityMinLen, 12);
                const float sam_u = sam_base * std::pow(0.97f, (float)(k_1based - 1));
                u = std::max(u, sam_u);
            } else if (s.sam_match_len >= 6 && k_1based <= s.sam_avail_drafts) {
                const float sam_u = 0.80f * std::pow(0.95f, (float)(k_1based - 1));
                u = std::max(u, sam_u);
            }
            return u;
        };

        auto improves_goodput = [&](float add_u) -> bool {
            if (step_model == nullptr) return true;
            const float cur_tps = plan.total_expected_accept / step_model->predict_ms(plan.T_tot);
            const float nxt_tps =
                (plan.total_expected_accept + add_u) / step_model->predict_ms(plan.T_tot + 1);
            return nxt_tps >= cur_tps;
        };

        // Phase 1: Priority lanes for SAM (L >= 8) exact-suffix matches (zero drafter cost!)
        while (budget > 0) {
            int best_i = -1;
            float best_u = -1.0f;
            for (int i = 0; i < n; ++i) {
                if (plan.draft_k[i] >= sam_cap[i]) continue;
                const int nxt_k = plan.draft_k[i] + 1;
                const float u = marginal_util(i, nxt_k, true);
                if (best_i < 0 || u > best_u + 1e-6f ||
                    (std::fabs(u - best_u) <= 1e-6f &&
                     (slots[i].sam_match_len > slots[best_i].sam_match_len ||
                      (slots[i].sam_match_len == slots[best_i].sam_match_len &&
                       plan.draft_k[i] < plan.draft_k[best_i])))) {
                    best_u = u;
                    best_i = i;
                }
            }
            if (best_i < 0 || best_u < kMinMarginalUtility) break;
            if (!improves_goodput(best_u)) break;
            ++plan.draft_k[best_i];
            ++plan.span_len[best_i];
            ++plan.T_tot;
            --budget;
            plan.expected_accept[best_i] += best_u;
            plan.total_expected_accept += best_u;
        }

        // Phase 2: ForeSpark + CurveK greedy marginal expected-accepted-token utility
        while (budget > 0) {
            int best_i = -1;
            float best_u = -1.0f;
            for (int i = 0; i < n; ++i) {
                if (plan.draft_k[i] >= cap_i[i]) continue;
                const int nxt_k = plan.draft_k[i] + 1;
                const float u = marginal_util(i, nxt_k, false);
                if (best_i < 0 || u > best_u + 1e-6f ||
                    (std::fabs(u - best_u) <= 1e-6f &&
                     (plan.draft_k[i] < plan.draft_k[best_i] ||
                      (plan.draft_k[i] == plan.draft_k[best_i] &&
                       slots[i].slot_id < slots[best_i].slot_id)))) {
                    best_u = u;
                    best_i = i;
                }
            }
            if (best_i < 0 || best_u < kMinMarginalUtility) break;
            if (!improves_goodput(best_u)) break;
            ++plan.draft_k[best_i];
            ++plan.span_len[best_i];
            ++plan.T_tot;
            --budget;
            plan.expected_accept[best_i] += best_u;
            plan.total_expected_accept += best_u;
        }

        plan.spec_active = (plan.T_tot > n);
        return plan;
    }
};

// ============================================================================
// DScale Zero-Padding Contiguous Ragged Packing Descriptor
// ============================================================================
struct RaggedPackDesc {
    int n_dec = 0;
    int T_tot = 0;
    int T_cap = 0;
    int slot_ids[kMaxRaggedPackSlots] = {};
    int span_off[kMaxRaggedPackSlots] = {};
    int span_len[kMaxRaggedPackSlots] = {};
    int pos0[kMaxRaggedPackSlots]     = {};
    int slot_t[kMaxRaggedTokens]      = {};
    int pos_t[kMaxRaggedTokens]       = {};
    int par_t[kMaxRaggedTokens]       = {};  // -1 for slot anchor root, t-1 for draft chain
    int abs_pos_t[kMaxRaggedTokens]   = {};  // pos_t[t] + 1 (token position predicted by row t)
    int64_t tok_t[kMaxRaggedTokens]   = {};

    inline bool validate() const noexcept {
        if (n_dec < 0 || n_dec > kMaxRaggedPackSlots) return false;
        if (T_tot < n_dec || T_tot > T_cap || T_tot > kMaxRaggedTokens) return false;
        int cur = 0;
        for (int i = 0; i < n_dec; ++i) {
            if (span_off[i] != cur) return false;
            if (span_len[i] < 1) return false;
            if (cur + span_len[i] > T_tot) return false;
            for (int j = 0; j < span_len[i]; ++j) {
                const int t = cur + j;
                if (slot_t[t] != slot_ids[i]) return false;
                if (pos_t[t] != pos0[i] + j) return false;
                if (abs_pos_t[t] != pos_t[t] + 1) return false;
                const int expected_par = (j == 0) ? -1 : (t - 1);
                if (par_t[t] != expected_par) return false;
            }
            cur += span_len[i];
        }
        return cur == T_tot;
    }
};

// Zero-padding contiguous packer (`DScale`).
// `drafts_per_slot[i]` supplies at least `kept_draft_k[i]` drafted token IDs when `kept_draft_k[i] > 0`.
static inline bool pack_ragged_batch(int n_dec, int T_cap, const RaggedSlotInput* slots,
                                     const int* kept_draft_k,
                                     const int32_t* const* drafts_per_slot,
                                     RaggedPackDesc& out) noexcept {
    out = RaggedPackDesc{};
    if (slots == nullptr || n_dec <= 0 || n_dec > kMaxRaggedPackSlots) return false;
    const int eff_cap = std::min(T_cap, kMaxRaggedTokens);
    if (eff_cap < n_dec) return false;

    out.n_dec = n_dec;
    out.T_cap = eff_cap;
    int cursor = 0;
    for (int i = 0; i < n_dec; ++i) {
        const int k_i = (kept_draft_k != nullptr && kept_draft_k[i] > 0) ? kept_draft_k[i] : 0;
        const int slen = 1 + k_i;
        if (cursor + slen > eff_cap) return false;

        out.slot_ids[i] = slots[i].slot_id;
        out.span_off[i] = cursor;
        out.span_len[i] = slen;
        out.pos0[i] = slots[i].pos;

        for (int j = 0; j < slen; ++j) {
            const int t = cursor + j;
            out.slot_t[t] = slots[i].slot_id;
            out.pos_t[t] = slots[i].pos + j;
            out.par_t[t] = (j == 0) ? -1 : (t - 1);
            out.abs_pos_t[t] = slots[i].pos + j + 1;
            if (j == 0) {
                out.tok_t[t] = (int64_t)slots[i].anchor_tok;
            } else {
                if (drafts_per_slot == nullptr || drafts_per_slot[i] == nullptr) return false;
                out.tok_t[t] = (int64_t)drafts_per_slot[i][j - 1];
            }
        }
        cursor += slen;
    }
    out.T_tot = cursor;
    return out.validate();
}

static inline bool pack_ragged_batch(const RaggedPlan& plan, const RaggedSlotInput* slots,
                                     const int32_t* const* drafts_per_slot,
                                     RaggedPackDesc& out) noexcept {
    return pack_ragged_batch(plan.n_dec, plan.T_cap, slots, plan.draft_k, drafts_per_slot, out);
}

// Graph-tier round-up helper (distilled from sglang/ragged_verify.py round_up_grid).
static inline int round_up_verify_tier(int T_tot, const int* tiers, int n_tiers) noexcept {
    if (tiers == nullptr || n_tiers <= 0 || T_tot <= 0) return -1;
    for (int i = 0; i < n_tiers; ++i) {
        if (tiers[i] >= T_tot) return tiers[i];
    }
    return -1;
}

// ============================================================================
// Exact Multi-Slot DICE Sampling & Ragged Verification (DIFF == 0 vs B=1 --spec 0)
// ============================================================================

// Exact reference DICE sampler for one logit row (greedy, pure T>0 Gumbel-max, or filtered
// top_k / min_p / top_p Gumbel-max matching src/mtp/dice_prng.hpp verbatim).
static inline int32_t dice_sample_logits_exact(const float* logits, int vocab,
                                               const gx_dice::DiceSampleCfg& cfg, int abs_pos) {
    if (logits == nullptr || vocab <= 0) return 0;

    if (!cfg.is_stochastic()) {
        int best_id = 0;
        float best_v = -std::numeric_limits<float>::infinity();
        for (int v = 0; v < vocab; ++v) {
            const float x = logits[v];
            if (x > best_v || (x == best_v && v < best_id)) {
                best_v = x;
                best_id = v;
            }
        }
        return (int32_t)best_id;
    }

    const float inv_t = 1.0f / cfg.temp;
    if (!cfg.is_filtered()) {
        int best_id = 0;
        float best_sc = -std::numeric_limits<float>::infinity();
        for (int v = 0; v < vocab; ++v) {
            const float x = logits[v];
            const float sc =
                std::isfinite(x) ? (x * inv_t + gx_dice::dice_gumbel(cfg.seed, abs_pos, v)) : x;
            if (sc > best_sc || (sc == best_sc && v < best_id)) {
                best_sc = sc;
                best_id = v;
            }
        }
        return (int32_t)best_id;
    }

    // Filtered top_k / min_p / top_p support V_keep + deterministic Gumbel-max argmax
    double mx = -std::numeric_limits<double>::infinity();
    for (int v = 0; v < vocab; ++v) {
        if (std::isfinite(logits[v])) {
            const double s = (double)logits[v] * (double)inv_t;
            if (s > mx) mx = s;
        }
    }
    if (!std::isfinite(mx)) return 0;

    double sum = 0.0;
    std::vector<int> idx;
    idx.reserve((size_t)vocab);
    for (int v = 0; v < vocab; ++v) {
        if (std::isfinite(logits[v])) {
            sum += std::exp((double)logits[v] * (double)inv_t - mx);
            idx.push_back(v);
        }
    }
    if (idx.empty() || !(sum > 0.0)) return 0;

    std::vector<float> vals(idx.size());
    for (size_t k = 0; k < idx.size(); ++k) vals[k] = logits[idx[k]];
    return (int32_t)gx_dice::dice_select_topk(vals.data(), idx.data(), (int)idx.size(), mx, sum,
                                              cfg, abs_pos);
}

struct RaggedVerifyResult {
    int n_dec = 0;
    int accept_len[kMaxRaggedPackSlots]      = {};  // a_s[i] in [1 .. span_len[i]]
    int accepted_drafts[kMaxRaggedPackSlots] = {};  // a_s[i] - 1 in [0 .. span_len[i] - 1]
    int rollback_k[kMaxRaggedPackSlots]      = {};  // span_len[i] - a_s[i] for S2 grammar rollback
    int32_t bonus_tok[kMaxRaggedPackSlots]   = {};  // target_tok[span_off[i] + a_s[i] - 1]
    int total_committed = 0;
    int total_drafted = 0;
    int total_accepted_drafts = 0;
};

// Exact multi-slot DICE verification over a packed ragged batch:
//   - For each slot i, checks draft[i][j] == target_tok[span_off[i] + j] for j = 0 .. K_i - 1.
//   - First mismatch j gives a_s[i] = j + 1 and bonus_tok[i] = target_tok[span_off[i] + j].
//   - All K_i drafts matching gives a_s[i] = K_i + 1 = span_len[i] and
//     bonus_tok[i] = target_tok[span_off[i] + K_i].
//   - Updates per-slot EMA + CurveK table when `slot_states != nullptr`.
//   - Computes exact S2 grammar rollback count `rollback_k[i] = span_len[i] - a_s[i]`.
static inline RaggedVerifyResult verify_ragged_dice_batch(
    const RaggedPackDesc& pack, const int32_t* const* drafts_per_slot, const int32_t* target_tok,
    SlotSpecState* const* slot_states = nullptr) noexcept {
    RaggedVerifyResult res{};
    if (target_tok == nullptr || !pack.validate()) return res;
    res.n_dec = pack.n_dec;

    for (int i = 0; i < pack.n_dec; ++i) {
        const int off = pack.span_off[i];
        const int slen = pack.span_len[i];
        const int K_i = slen - 1;
        const int32_t* dr = (drafts_per_slot != nullptr) ? drafts_per_slot[i] : nullptr;

        int j = K_i;
        for (int d = 0; d < K_i; ++d) {
            const int32_t dtok = (dr != nullptr) ? dr[d] : (int32_t)pack.tok_t[off + 1 + d];
            if (target_tok[off + d] != dtok) {
                j = d;
                break;
            }
        }
        const int a_s = j + 1;
        const int rb_k = slen - a_s;
        const int32_t bonus = target_tok[off + a_s - 1];

        res.accept_len[i] = a_s;
        res.accepted_drafts[i] = j;
        res.rollback_k[i] = rb_k;
        res.bonus_tok[i] = bonus;
        res.total_committed += a_s;
        res.total_drafted += K_i;
        res.total_accepted_drafts += j;

        if (slot_states != nullptr && slot_states[i] != nullptr) {
            slot_states[i]->observe_verify(K_i, j);
        }
    }
    return res;
}

}  // namespace v05
}  // namespace gx
