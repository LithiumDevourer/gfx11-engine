// tests/host_unit_v05_ragged_spec.cpp — gfx11-engine v0.5.0 Track S3 Host Unit Oracle
//
// Compile & run:
//   g++ -O3 -std=c++20 -march=x86-64-v3 -Wall -Wextra -Werror -I src tests/host_unit_v05_ragged_spec.cpp -o /tmp/hu_v05_s3 && /tmp/hu_v05_s3
//
// Verifies:
//   (a) Fail-closed GX_V05_SERVE_SPEC mode parsing + ForeSpark / CurveK / TableTune / D-cut
//       budget conservation across n_dec in {1, 2, 4, 8, 16, 24} & T_cap in {8, 16, 32},
//       SAM (L>=8) priority, D-cut sibling lane donation, KV & rem_tokens clamps.
//   (b) DScale zero-padding contiguous packing invariants (slot_t, pos_t, par_t, abs_pos_t).
//   (c) Multi-slot DICE verification invariance (DIFF == 0 vs isolated B=1 --spec 0 across
//       greedy + T=0.7/1.0 + filtered top_k/top_p/min_p + penalties + json_schema mask &
//       rollback_k across 8 concurrent slots x 64 steps = 512 tokens).
//   (d) Solo-return Df2TapRing auto-reprime state transitions (Slot 0 -> B=2 -> Slot 1 solo
//       re-prime, <= 320 KiB/slot on 35B, chronological FP16 tap extraction).
//   (e) ReplaySSM zero-snapshot locked 4-tap conv FMA + lazy verify (0 bytes mutated on live
//       ssm/conv) + multi-slot all-layer GDN commit + PLE ring push (a < 9, a == 9, a > 9) +
//       M-RoPE QSA-indexer commit (non-zero mrope_delta & active mrope_open, both MropeDevState*
//       and logical sid >= 8) -> exact 0 bit diffs (0.0f) vs sequential T=1 reference.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <numeric>
#include <vector>

#include "common/model_spec.hpp"
#include "kernels/decode_v05_ms_rollback.hip"
#include "mtp/ragged_spec_v05.hpp"
#include "vision/vis_types.hpp"

namespace {

static int g_checks = 0;
static int g_fails  = 0;

#define CHECK(cond, msg)                                                                  \
    do {                                                                                  \
        ++g_checks;                                                                       \
        if (!(cond)) {                                                                    \
            ++g_fails;                                                                    \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, (msg));        \
        }                                                                                 \
    } while (0)

// Deterministic PRNG for reproducible synthetic tensors & trajectories.
struct SplitMixRng {
    uint64_t state;
    explicit SplitMixRng(uint64_t s) : state(s) {}
    uint64_t next_u64() {
        uint64_t z = (state += 0x9e3779b97f4a7c15ull);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
        return z ^ (z >> 31);
    }
    float next_f32(float lo = -1.0f, float hi = 1.0f) {
        const float u = (float)(next_u64() >> 40) * (1.0f / 16777216.0f);
        return lo + u * (hi - lo);
    }
    uint16_t next_bf16(float lo = -0.5f, float hi = 0.5f) {
        const float f = next_f32(lo, hi);
        uint32_t u = 0;
        std::memcpy(&u, &f, 4);
        return (uint16_t)(u >> 16);
    }
};

static inline uint32_t f32_bits(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    return u;
}

static size_t count_f32_bit_diffs(const std::vector<float>& a, const std::vector<float>& b) {
    if (a.size() != b.size()) return std::max(a.size(), b.size());
    size_t diffs = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        if (f32_bits(a[i]) != f32_bits(b[i])) ++diffs;
    }
    return diffs;
}

static size_t count_u16_diffs(const std::vector<uint16_t>& a, const std::vector<uint16_t>& b) {
    if (a.size() != b.size()) return std::max(a.size(), b.size());
    size_t diffs = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        if (a[i] != b[i]) ++diffs;
    }
    return diffs;
}

// Compact Spec with exact production head dims (HD=128, kIdxDim=128, kQsaInterval=4, splits=4)
// for fast exhaustive CPU bit-exact verification alongside compile-time checks on all real Specs.
struct CompactTestSpec {
    static constexpr int kLayers         = 8;
    static constexpr int kGdnLayers      = 6;
    static constexpr int kQsaLayers      = 2;
    static constexpr int kQsaInterval    = 4;
    static constexpr int kEmbd           = 512;
    static constexpr int kHc             = 4;
    static constexpr int kD              = kEmbd * kHc;  // 2048
    static constexpr int kGdnHeadDim     = 128;
    static constexpr int kLocQkHeads     = 2;
    static constexpr int kLocVHeads      = 4;
    static constexpr int kGdnVPerQk      = 2;
    static constexpr int kGdnQkvLoc      = (2 * kLocQkHeads + kLocVHeads) * kGdnHeadDim;  // 1024
    static constexpr int kGdnGateLoc     = kLocVHeads * kGdnHeadDim;                      // 512
    static constexpr int kGdnAbIters4    = kEmbd / 512;                                   // 1
    static constexpr int kGdnStateSplits = kGdnHeadDim / 32;                              // 4
    static constexpr int kIdxDim         = 128;
};

// ============================================================================
// Test A: Mode Parser + ForeSpark / CurveK / TableTune / D-cut Budget & Donation
// ============================================================================
static void test_planner_and_dcut() {
    using namespace gx::v05;

    // 1. Fail-closed mode parsing
    CHECK(parse_serve_spec_mode(nullptr) == kServeSpecRaggedMultiSlot, "default nullptr -> mode 2");
    CHECK(parse_serve_spec_mode("")      == kServeSpecRaggedMultiSlot, "default empty -> mode 2");
    CHECK(parse_serve_spec_mode("0")     == kServeSpecLegacySlot0Greedy, "mode 0");
    CHECK(parse_serve_spec_mode("1")     == kServeSpecB1FullDiceReprime, "mode 1");
    CHECK(parse_serve_spec_mode("2")     == kServeSpecRaggedMultiSlot, "mode 2");
    CHECK(parse_serve_spec_mode("3")     == kServeSpecLegacySlot0Greedy, "invalid 3 fail-closed -> 0");
    CHECK(parse_serve_spec_mode("-1")    == kServeSpecLegacySlot0Greedy, "invalid -1 fail-closed -> 0");
    CHECK(parse_serve_spec_mode("abc")   == kServeSpecLegacySlot0Greedy, "invalid abc fail-closed -> 0");
    CHECK(parse_serve_spec_mode("2x")    == kServeSpecLegacySlot0Greedy, "trailing junk fail-closed -> 0");

    // 2. Default verify T_cap
    CHECK(default_verify_t_cap(gx::Qwen4_35B_TP2_Spec::kEmbd, false) == 16, "35B pre-WMMA T_cap == 16");
    CHECK(default_verify_t_cap(gx::Qwen4_35B_TP2_Spec::kEmbd, true)  == 32, "35B WMMA T_cap == 32");
    CHECK(default_verify_t_cap(gx::QfnSpec::kEmbd, false)            == 8,  "QFN pre-WMMA T_cap == 8");
    CHECK(default_verify_t_cap(gx::QfnSpec::kEmbd, true)             == 32, "QFN WMMA T_cap == 32");

    // 3. Exhaustive sweep over n_dec in {1, 2, 4, 8, 16, 24} and T_cap in {8, 16, 32}
    const int n_dec_list[] = {1, 2, 4, 8, 16, 24};
    const int t_cap_list[] = {8, 16, 32};
    for (int T_cap : t_cap_list) {
        for (int n_dec : n_dec_list) {
            if (n_dec > T_cap) continue;
            std::vector<RaggedSlotInput> slots((size_t)n_dec);
            for (int i = 0; i < n_dec; ++i) {
                slots[(size_t)i].slot_id = i * 2;
                slots[(size_t)i].pos = 128 + i * 17;
                slots[(size_t)i].slot_kv_max = 4096;
                slots[(size_t)i].rem_tokens = 256;
                slots[(size_t)i].anchor_tok = 100 + i;
                slots[(size_t)i].allow_spec = true;
                slots[(size_t)i].alpha_ema = 0.40f + 0.03f * (float)(i % 10);
                slots[(size_t)i].sam_match_len = 0;
                slots[(size_t)i].sam_avail_drafts = 0;
            }
            const RaggedPlan plan = RaggedSpecPlanner::plan_step(slots.data(), n_dec, T_cap);
            int sum_span = 0;
            for (int i = 0; i < plan.n_dec; ++i) {
                CHECK(plan.span_len[i] == 1 + plan.draft_k[i], "span_len == 1 + draft_k");
                CHECK(plan.span_len[i] >= 1, "mandatory anchor reserved");
                sum_span += plan.span_len[i];
            }
            CHECK(sum_span == plan.T_tot, "sum(span_len) == T_tot");
            CHECK(plan.T_tot <= T_cap, "T_tot <= T_cap budget conserved");

            const bool expect_nonspec = (n_dec > 16) || (n_dec > T_cap / 2);
            if (expect_nonspec) {
                CHECK(!plan.spec_active && plan.T_tot == n_dec,
                      "n_dec > T_cap/2 or n_dec > 16 cleanly switches to non-spec T=n_dec");
            } else {
                CHECK(plan.spec_active && plan.T_tot > n_dec && plan.T_tot <= T_cap,
                      "n_dec <= T_cap/2 activates ragged spec within budget");
                // Also verify high-alpha slots with uncapped per-slot spec fill exact T_cap
                std::vector<RaggedSlotInput> hi = slots;
                for (auto& s : hi) s.alpha_ema = 0.92f;
                const RaggedPlan p_full =
                    RaggedSpecPlanner::plan_step(hi.data(), n_dec, T_cap, T_cap - 1);
                CHECK(p_full.spec_active && p_full.T_tot == T_cap,
                      "high-alpha slots saturate full T_cap verify budget");
            }
        }
    }

    // 4. SAM (L >= 8) priority test: Slot 1 (alpha=0.50, SAM L=10, 6 drafts) beats Slot 0 (alpha=0.80, no SAM)
    {
        RaggedSlotInput slots[4];
        for (int i = 0; i < 4; ++i) {
            slots[i].slot_id = i;
            slots[i].pos = 64;
            slots[i].slot_kv_max = 2048;
            slots[i].rem_tokens = 128;
            slots[i].anchor_tok = 50 + i;
            slots[i].allow_spec = true;
            slots[i].alpha_ema = (i == 0) ? 0.80f : 0.45f;
        }
        slots[1].sam_match_len = 10;
        slots[1].sam_avail_drafts = 6;
        const RaggedPlan p = RaggedSpecPlanner::plan_step(slots, 4, 16);
        CHECK(p.sam_priority_slots == 1, "SAM priority slot counted");
        CHECK(p.draft_k[1] >= 6, "SAM (L>=8) slot prioritized for its full 6-token continuation");
        CHECK(p.draft_k[0] > p.draft_k[2], "high-alpha slot gets more remaining lanes than low-alpha");
        CHECK(p.T_tot == 16, "budget filled to T_cap=16");
    }

    // 5. CurveK empirical acceptance override test
    {
        CurveKTable ck_cliff{}, ck_steady{};
        ck_cliff.reset(0.70f);
        ck_steady.reset(0.70f);
        // Slot 0 always accepts exactly 1 draft and rejects depth 2+
        for (int r = 0; r < 30; ++r) ck_cliff.observe(5, 1);
        // Slot 1 consistently accepts 4 drafts
        for (int r = 0; r < 30; ++r) ck_steady.observe(5, 4);

        CHECK(ck_cliff.prob_accept_ge(1, 0.70f) > 0.90f, "CurveK cliff depth 1 high");
        CHECK(ck_cliff.prob_accept_ge(2, 0.70f) < 0.20f, "CurveK cliff depth 2 low");
        CHECK(ck_steady.prob_accept_ge(4, 0.70f) > 0.85f, "CurveK steady depth 4 high");

        RaggedSlotInput slots[2];
        slots[0] = {0, 100, 2048, 100, 10, true, 0, 0, 0.70f, &ck_cliff, 8, false, {}};
        slots[1] = {1, 100, 2048, 100, 11, true, 0, 0, 0.70f, &ck_steady, 8, false, {}};
        const RaggedPlan p = RaggedSpecPlanner::plan_step(slots, 2, 8);
        CHECK(p.draft_k[0] >= 1 && p.draft_k[1] >= 4 && p.draft_k[1] > p.draft_k[0],
              "CurveK directs deep lanes to steady slot and caps cliff slot");
        CHECK(p.T_tot == 8, "CurveK plan conserves T_cap=8");
    }

    // 6. KV ceiling clamp, rem_tokens clamp, allow_spec=false, and TableTune step cost cutoff
    {
        RaggedSlotInput slots[4];
        // Slot 0: only 2 KV tokens of room left (kv_max - pos - 2 == 2)
        slots[0] = {0, 2044, 2048, 100, 1, true, 0, 0, 0.90f, nullptr, 15, false, {}};
        // Slot 1: rem_tokens == 1 (anchor finishes request -> 0 drafts)
        slots[1] = {1, 100, 2048, 1, 2, true, 0, 0, 0.95f, nullptr, 15, false, {}};
        // Slot 2: allow_spec == false -> 0 drafts
        slots[2] = {2, 100, 2048, 100, 3, false, 0, 0, 0.95f, nullptr, 15, false, {}};
        // Slot 3: rem_tokens == 4 -> max 3 drafts
        slots[3] = {3, 100, 2048, 4, 4, true, 0, 0, 0.85f, nullptr, 15, false, {}};
        const RaggedPlan p = RaggedSpecPlanner::plan_step(slots, 4, 16);
        CHECK(p.draft_k[0] == 2, "KV ceiling clamps slot 0 to kv_max - pos - 2 == 2");
        CHECK(p.draft_k[1] == 0, "rem_tokens==1 clamps slot 1 to 0 drafts");
        CHECK(p.draft_k[2] == 0, "allow_spec==false clamps slot 2 to 0 drafts");
        CHECK(p.draft_k[3] == 3, "rem_tokens==4 clamps slot 3 to 3 drafts");
        CHECK(p.T_tot == 4 + 2 + 3, "exact clamped T_tot == 9");

        // TableTune steep latency cliff beyond T=6 cuts off marginal low-alpha drafts
        TableTuneStepModel tt{};
        tt.init_roofline(5.0f, 0.05f, 4.0f, 6);
        tt.observe(7, 12.0f);
        RaggedSlotInput s_tt[2];
        s_tt[0] = {0, 10, 2048, 100, 1, true, 0, 0, 0.35f, nullptr, 8, false, {}};
        s_tt[1] = {1, 10, 2048, 100, 2, true, 0, 0, 0.35f, nullptr, 8, false, {}};
        const RaggedPlan p_tt = RaggedSpecPlanner::plan_step(s_tt, 2, 16, 15, &tt);
        CHECK(p_tt.T_tot <= 6, "TableTune cuts off speculation past negative-goodput latency knee");
    }

    // 7. D-cut confidence truncation + sibling lane donation
    {
        const float p0[8] = {0.82f, 0.25f, 0.10f, 0.05f, 0.05f, 0.05f, 0.05f, 0.05f};  // cuts at 1
        const float p1[8] = {0.95f, 0.91f, 0.88f, 0.84f, 0.81f, 0.78f, 0.74f, 0.20f};  // 7 strong
        const float p2[8] = {0.92f, 0.87f, 0.80f, 0.72f, 0.30f, 0.20f, 0.10f, 0.05f};  // 4 strong
        const float* probs[3] = {p0, p1, p2};
        const int planned[3] = {5, 4, 4};  // 3 + 13 = 16
        const int max_av[3]  = {8, 8, 8};
        int kept[3] = {0, 0, 0};

        CHECK(truncate_draft_dcut(p0, 5, 3, 0.50f) == 1, "single-slot D-cut truncates at 1");
        CHECK(truncate_draft_dcut(p1, 8, 3, 0.50f) == 7, "single-slot D-cut keeps 7");

        const int donated = truncate_draft_dcut_batch(3, 16, planned, max_av, probs, kept, 0.50f);
        CHECK(kept[0] == 1, "low-confidence slot 0 pruned to 1");
        CHECK(kept[1] == 7, "high-confidence sibling slot 1 inherits 3 donated lanes -> 7");
        CHECK(kept[2] == 4, "sibling slot 2 keeps all 4 high-confidence lanes");
        CHECK(donated == 3, "exact 3 lanes donated to sibling slot 1");
        CHECK(3 + kept[0] + kept[1] + kept[2] == 15 && 15 <= 16, "post-donation total <= T_cap");
    }
}

// ============================================================================
// Test B: DScale Zero-Padding Packing Invariants
// ============================================================================
static void test_dscale_packing() {
    using namespace gx::v05;

    const int n_dec = 5;
    RaggedSlotInput slots[5];
    int32_t d_buf[5][8];
    const int32_t* d_ptrs[5];
    const int kept_k[5] = {0, 4, 1, 3, 2};  // spans: [1, 5, 2, 4, 3], T_tot = 15 <= 16
    for (int i = 0; i < n_dec; ++i) {
        slots[i].slot_id = 10 + i * 3;
        slots[i].pos = 200 + i * 50;
        slots[i].slot_kv_max = 4096;
        slots[i].rem_tokens = 128;
        slots[i].anchor_tok = 1000 + i;
        for (int j = 0; j < 8; ++j) d_buf[i][j] = 5000 + i * 100 + j;
        d_ptrs[i] = d_buf[i];
    }

    RaggedPackDesc pack{};
    const bool ok = pack_ragged_batch(n_dec, 16, slots, kept_k, d_ptrs, pack);
    CHECK(ok && pack.validate(), "DScale pack_ragged_batch succeeds and validates");
    CHECK(pack.T_tot == 15, "zero padding: T_tot == sum(1 + K_i) == 15");

    int expected_off = 0;
    for (int i = 0; i < n_dec; ++i) {
        CHECK(pack.span_off[i] == expected_off, "contiguous span_off");
        CHECK(pack.span_len[i] == 1 + kept_k[i], "exact span_len");
        for (int j = 0; j < pack.span_len[i]; ++j) {
            const int t = expected_off + j;
            CHECK(pack.slot_t[t] == slots[i].slot_id, "slot_t matches slot_id");
            CHECK(pack.pos_t[t] == slots[i].pos + j, "pos_t monotonic within span");
            CHECK(pack.abs_pos_t[t] == slots[i].pos + j + 1, "abs_pos_t == pos_t + 1");
            CHECK(pack.par_t[t] == ((j == 0) ? -1 : (t - 1)), "par_t root=-1, chain=t-1");
            const int64_t exp_tok = (j == 0) ? slots[i].anchor_tok : d_buf[i][j - 1];
            CHECK(pack.tok_t[t] == exp_tok, "tok_t carries anchor then drafts");
        }
        expected_off += pack.span_len[i];
    }

    // Verify tier round-up helper (sglang ragged_verify.py pattern)
    const int tiers[4] = {4, 8, 16, 32};
    CHECK(round_up_verify_tier(1, tiers, 4)  == 4,  "tier(1) == 4");
    CHECK(round_up_verify_tier(15, tiers, 4) == 16, "tier(15) == 16");
    CHECK(round_up_verify_tier(16, tiers, 4) == 16, "tier(16) == 16");
    CHECK(round_up_verify_tier(17, tiers, 4) == 32, "tier(17) == 32");
    CHECK(round_up_verify_tier(33, tiers, 4) == -1, "tier(33) rejected");
}

// ============================================================================
// Test C: Multi-Slot DICE Verification Invariance (8 Concurrent Slots x 64 Steps)
//         DIFF == 0 vs Isolated B=1 --spec 0 across greedy, T=0.7/1.0, filtered
//         top_k/top_p/min_p, sparse penalties, and json_schema mask + rollback_k!
// ============================================================================
struct ToySlotProfile {
    int slot_id;
    uint64_t prompt_hash;
    gx_dice::DiceSampleCfg dice_cfg;
    float rep_pen;
    float pres_pen;
    float freq_pen;
    bool use_schema_mask;
    float draft_match_prob;  // controls how often synthetic drafter matches target
};

// Deterministic history-dependent synthetic target logits over small vocab V=256.
// Applies exact OpenAI penalties + optional stateful schema bitmask before DICE draw.
static void synth_target_logits(uint64_t prompt_hash, const std::vector<int32_t>& hist,
                                const ToySlotProfile& prof, int schema_state,
                                std::vector<float>& logits_out) {
    static constexpr int V = 256;
    logits_out.resize(V);

    // Hash full prefix history so any divergence immediately perturbs every subsequent logit!
    uint64_t ctx = gx_dice::sm64(prompt_hash ^ ((uint64_t)hist.size() * 0x9e3779b97f4a7c15ull));
    for (int32_t tok : hist) {
        ctx = gx_dice::sm64(ctx ^ (uint64_t)(uint32_t)tok);
    }

    // Raw logits
    for (int v = 0; v < V; ++v) {
        const uint64_t h = gx_dice::sm64(ctx ^ ((uint64_t)(uint32_t)v * 0xbf58476d1ce4e5b9ull));
        const float u = (float)(h >> 40) * (1.0f / 16777216.0f);
        logits_out[(size_t)v] = (u - 0.5f) * 6.0f;
    }
    // Boost 3 sharp modes so top-k/top-p/drafting are realistic
    const int m0 = (int)(ctx & 255u);
    const int m1 = (int)((ctx >> 8) & 255u);
    const int m2 = (int)((ctx >> 16) & 255u);
    logits_out[(size_t)m0] += 3.2f;
    logits_out[(size_t)m1] += 2.4f;
    logits_out[(size_t)m2] += 1.6f;

    // 1. OpenAI sparse penalties (matching src/serve/sampler.hpp:118-132)
    if (prof.rep_pen != 1.0f || prof.pres_pen != 0.0f || prof.freq_pen != 0.0f) {
        int counts[V] = {};
        for (int32_t tok : hist) {
            if (tok >= 0 && tok < V) ++counts[tok];
        }
        for (int v = 0; v < V; ++v) {
            if (counts[v] == 0) continue;
            float& lg = logits_out[(size_t)v];
            if (prof.rep_pen != 1.0f) {
                lg = (lg > 0.0f) ? (lg / prof.rep_pen) : (lg * prof.rep_pen);
            }
            lg -= prof.pres_pen + prof.freq_pen * (float)counts[v];
        }
    }

    // 2. Simulated json_schema PDA bitmask (disallowed tokens set to -INFINITY)
    if (prof.use_schema_mask) {
        const int parity = schema_state & 1;
        for (int v = 0; v < V; ++v) {
            // Even state allows even tokens; odd state allows odd tokens
            if ((v & 1) != parity) {
                logits_out[(size_t)v] = -std::numeric_limits<float>::infinity();
            }
        }
    }
}

static void test_multislot_dice_invariance() {
    using namespace gx::v05;
    static constexpr int kSlots = 8;
    static constexpr int kGenSteps = 64;
    static constexpr int V = 256;

    const ToySlotProfile profs[kSlots] = {
        {0, 0x1111ull, {0.0f, 1.00f, 0.00f,  0, 1000ull}, 1.00f, 0.00f, 0.00f, false, 0.85f},  // greedy
        {1, 0x2222ull, {0.7f, 1.00f, 0.00f,  0, 2001ull}, 1.00f, 0.00f, 0.00f, false, 0.70f},  // T=0.7 DICE
        {2, 0x3333ull, {1.0f, 1.00f, 0.00f,  0, 3002ull}, 1.00f, 0.00f, 0.00f, false, 0.55f},  // T=1.0 DICE
        {3, 0x4444ull, {0.7f, 0.90f, 0.00f, 20, 4003ull}, 1.00f, 0.00f, 0.00f, false, 0.80f},  // filtered top_k+top_p
        {4, 0x5555ull, {1.0f, 0.95f, 0.05f, 20, 5004ull}, 1.00f, 0.20f, 0.10f, false, 0.65f},  // Think ON + pen
        {5, 0x6666ull, {0.8f, 0.85f, 0.00f,  0, 6005ull}, 1.15f, 0.00f, 0.00f, false, 0.45f},  // nucleus-only + rep_pen
        {6, 0x7777ull, {0.7f, 0.92f, 0.00f, 16, 7006ull}, 1.00f, 0.15f, 0.00f, true,  0.75f},  // json_schema + DICE
        {7, 0x8888ull, {0.0f, 1.00f, 0.00f,  0, 8007ull}, 1.00f, 0.30f, 0.05f, false, 0.92f},  // greedy + pen + SAM
    };

    // 1. Compute isolated B=1 --spec 0 golden trajectories
    std::vector<int32_t> golden[kSlots];
    for (int s = 0; s < kSlots; ++s) {
        std::vector<int32_t> hist = {10 + s, 20 + s, 30 + s, 40 + s};  // 4-token prompt
        int schema_st = 0;
        std::vector<float> lg;
        for (int step = 0; step < kGenSteps; ++step) {
            const int abs_pos = (int)hist.size();  // predicts token at index hist.size()
            synth_target_logits(profs[s].prompt_hash, hist, profs[s], schema_st, lg);
            const int32_t tok = dice_sample_logits_exact(lg.data(), V, profs[s].dice_cfg, abs_pos);
            golden[s].push_back(tok);
            hist.push_back(tok);
            if (profs[s].use_schema_mask) {
                CHECK((tok & 1) == (schema_st & 1), "golden schema token valid");
                ++schema_st;
            }
        }
    }

    // 2. Run all 8 slots concurrently via ragged multi-slot speculative decode (T_cap = 32)
    SlotSpecState states[kSlots];
    std::vector<int32_t> hist[kSlots];
    std::vector<int32_t> emitted[kSlots];
    std::vector<int> schema_stack[kSlots];

    for (int s = 0; s < kSlots; ++s) {
        states[s].init(s, 4096, kGenSteps, profs[s].dice_cfg, true,
                       profs[s].rep_pen != 1.0f || profs[s].pres_pen != 0.0f || profs[s].freq_pen != 0.0f,
                       profs[s].use_schema_mask);
        hist[s] = {10 + s, 20 + s, 30 + s, 40 + s};
        states[s].pos = (int)hist[s].size() - 1;       // anchor is last token already in hist
        states[s].anchor_tok = hist[s].back();
        schema_stack[s].push_back(0);
    }

    SplitMixRng draft_rng(0xD1CECAFE12345678ull);
    int total_steps = 0;
    while (total_steps < 1000) {
        std::vector<int> act_idx;
        for (int s = 0; s < kSlots; ++s) {
            if ((int)emitted[s].size() < kGenSteps) act_idx.push_back(s);
        }
        if (act_idx.empty()) break;
        ++total_steps;

        const int n_dec = (int)act_idx.size();
        std::vector<RaggedSlotInput> in((size_t)n_dec);
        for (int i = 0; i < n_dec; ++i) {
            const int s = act_idx[(size_t)i];
            in[(size_t)i].slot_id = s;
            in[(size_t)i].pos = states[s].pos;
            in[(size_t)i].slot_kv_max = states[s].slot_kv_max;
            in[(size_t)i].rem_tokens = kGenSteps - (int)emitted[s].size();
            in[(size_t)i].anchor_tok = states[s].anchor_tok;
            in[(size_t)i].allow_spec = true;
            in[(size_t)i].sam_match_len = (s == 7) ? 10 : 0;
            in[(size_t)i].sam_avail_drafts = (s == 7) ? 5 : 0;
            in[(size_t)i].alpha_ema = states[s].alpha_ema;
            in[(size_t)i].curvek = &states[s].curvek;
            in[(size_t)i].max_draft_k = 6;
            in[(size_t)i].is_constrained = profs[s].use_schema_mask;
            in[(size_t)i].dice_cfg = profs[s].dice_cfg;
        }

        const RaggedPlan plan = RaggedSpecPlanner::plan_step(in.data(), n_dec, 32, 6);
        CHECK(plan.T_tot <= 32, "concurrent DICE loop respects T_cap=32");

        // Synthetic drafter proposes up to 6 draft tokens per slot (partially matching golden
        // with probability prof.draft_match_prob, and sometimes emitting wrong tokens to force
        // rejections and grammar rollbacks!)
        int32_t drafts_buf[kSlots][8] = {};
        float probs_buf[kSlots][8] = {};
        const int32_t* drafts_ptr[kSlots] = {};
        const float* probs_ptr[kSlots] = {};
        int max_av[kSlots] = {};
        for (int i = 0; i < n_dec; ++i) {
            const int s = act_idx[(size_t)i];
            const int avail = std::min(6, std::max(0, kGenSteps - (int)emitted[s].size() - 1));
            max_av[i] = avail;
            bool still_matching = true;
            for (int d = 0; d < avail; ++d) {
                const int gidx = (int)emitted[s].size() + d;
                const bool hit = still_matching && (draft_rng.next_f32(0.0f, 1.0f) < profs[s].draft_match_prob);
                if (hit) {
                    drafts_buf[i][d] = golden[s][(size_t)gidx];
                    probs_buf[i][d] = 0.72f + 0.25f * draft_rng.next_f32(0.0f, 1.0f);
                } else {
                    still_matching = false;
                    drafts_buf[i][d] = (golden[s][(size_t)gidx] + 7 + d) % V;
                    probs_buf[i][d] = 0.20f + 0.65f * draft_rng.next_f32(0.0f, 1.0f);
                }
            }
            drafts_ptr[i] = drafts_buf[i];
            probs_ptr[i] = probs_buf[i];
        }

        int kept_k[kSlots] = {};
        truncate_draft_dcut_batch(n_dec, 32, plan.draft_k, max_av, probs_ptr, kept_k, 0.40f);

        RaggedPackDesc pack{};
        CHECK(pack_ragged_batch(n_dec, 32, in.data(), kept_k, drafts_ptr, pack),
              "concurrent DICE pack valid");

        // Evaluate target model across all packed spans (also simulating speculative PDA advance
        // + exact rollback_k restoration for schema-constrained Slot 6!)
        std::vector<int32_t> target_tok((size_t)pack.T_tot, 0);
        std::vector<float> lg;
        for (int i = 0; i < n_dec; ++i) {
            const int s = act_idx[(size_t)i];
            const int off = pack.span_off[i];
            const int slen = pack.span_len[i];
            std::vector<int32_t> spec_hist = hist[s];
            int spec_schema_st = schema_stack[s].back();
            for (int j = 0; j < slen; ++j) {
                if (j > 0) {
                    spec_hist.push_back(drafts_buf[i][j - 1]);
                    if (profs[s].use_schema_mask) {
                        ++spec_schema_st;
                        schema_stack[s].push_back(spec_schema_st);
                    }
                }
                const int abs_pos = pack.abs_pos_t[off + j];
                CHECK(abs_pos == (int)spec_hist.size(), "abs_pos matches speculative prefix len");
                synth_target_logits(profs[s].prompt_hash, spec_hist, profs[s], spec_schema_st, lg);
                target_tok[(size_t)(off + j)] =
                    dice_sample_logits_exact(lg.data(), V, profs[s].dice_cfg, abs_pos);
            }
        }

        SlotSpecState* st_ptrs[kSlots] = {};
        for (int i = 0; i < n_dec; ++i) st_ptrs[i] = &states[act_idx[(size_t)i]];

        const RaggedVerifyResult vr =
            verify_ragged_dice_batch(pack, drafts_ptr, target_tok.data(), st_ptrs);

        for (int i = 0; i < n_dec; ++i) {
            const int s = act_idx[(size_t)i];
            const int a_s = vr.accept_len[i];
            const int rb_k = vr.rollback_k[i];
            CHECK(a_s >= 1 && a_s <= pack.span_len[i], "accept_len in [1..span_len]");
            CHECK(rb_k == pack.span_len[i] - a_s, "exact rollback_k == span_len - a_s");

            // Roll back S2 simulated grammar PDA by exact rollback_k, then advance 1 for bonus token!
            if (profs[s].use_schema_mask) {
                CHECK((int)schema_stack[s].size() > rb_k, "schema stack supports rollback_k");
                for (int r = 0; r < rb_k; ++r) schema_stack[s].pop_back();
                const int post_rb = schema_stack[s].back();
                CHECK((vr.bonus_tok[i] & 1) == (post_rb & 1), "bonus token matches rolled-back schema");
                schema_stack[s].push_back(post_rb + 1);
            }

            // Emit accepted drafts + bonus token
            for (int d = 0; d < a_s - 1; ++d) {
                emitted[s].push_back(drafts_buf[i][d]);
                hist[s].push_back(drafts_buf[i][d]);
            }
            emitted[s].push_back(vr.bonus_tok[i]);
            hist[s].push_back(vr.bonus_tok[i]);
            states[s].pos = (int)hist[s].size() - 1;
            states[s].anchor_tok = hist[s].back();
        }
    }

    int total_token_diffs = 0;
    for (int s = 0; s < kSlots; ++s) {
        CHECK((int)emitted[s].size() == kGenSteps, "slot generated all 64 tokens");
        for (int t = 0; t < kGenSteps; ++t) {
            if (emitted[s][(size_t)t] != golden[s][(size_t)t]) ++total_token_diffs;
        }
    }
    CHECK(total_token_diffs == 0, "multi-slot ragged DICE DIFF == 0 vs B=1 --spec 0 across 8x64=512 toks");
    CHECK(states[7].alpha_ema > states[5].alpha_ema, "EMA distinguishes high-accept vs low-accept slot");
    CHECK(states[0].total_accepted_drafts > 0 && states[6].total_accepted_drafts > 0,
          "speculative drafts actually accepted on greedy and schema+DICE slots");
}

// ============================================================================
// Test D: Solo-Return Df2TapRing Auto-Reprime (Slot 0 -> B=2 -> Slot 1 Solo!)
// ============================================================================
static void test_solo_return_reprime() {
    using namespace gx::v05;

    // Memory footprint gate on 35B: win=16, n_taps=5, H=2048, FP16 => 320 KiB <= 320 KiB
    Df2TapRing size_chk{};
    size_chk.reset(16, 5, gx::Qwen4_35B_TP2_Spec::kEmbd);
    CHECK(size_chk.total_bytes() == 327680u && size_chk.total_bytes() <= 320u * 1024u,
          "Df2TapRing <= 320 KiB/slot on Qwen4-35B");

    // Simulate Slot 0 solo -> Slot 1 arrives (B=2) -> Slot 0 retires -> Slot 1 solo re-prime!
    // Use tiny hidden_dim=8 for fast full-payload byte verification.
    SlotSpecState slots[4];
    SoloReprimeController ctrl{};
    const gx_dice::DiceSampleCfg stoch_cfg{1.0f, 0.95f, 0.0f, 20, 777ull};

    // 1. Slot 0 starts solo with T=1.0 DICE + penalties + json_schema (non-greedy!)
    slots[0].init(0, 4096, 128, stoch_cfg, true, true, true, 16, 5, 8);
    slots[0].tap_ring.allocate_host();
    const size_t ept = slots[0].tap_ring.elems_per_token();
    std::vector<uint16_t> tap_payload(ept, 0u);
    for (int p = 0; p < 10; ++p) {
        std::fill(tap_payload.begin(), tap_payload.end(), (uint16_t)(0x1000u + p));
        slots[0].tap_ring.record_tap(p, tap_payload.data());
    }
    slots[0].pos = 10;  // last completed tap at pos - 1 == 9

    // Fail-closed check in mode 0
    CHECK(!can_reprime_solo(slots[0], 1, 0, true, true, kServeSpecLegacySlot0Greedy),
          "mode 0 blocks solo re-prime");
    // Mode 1 & 2 allow solo re-prime even for T>0 DICE + penalties + json_schema
    CHECK(can_reprime_solo(slots[0], 1, 0, true, true, kServeSpecB1FullDiceReprime),
          "mode 1 allows non-greedy DICE+pen+schema solo re-prime");
    SoloReprimePlan p0 = ctrl.maybe_reprime_solo(slots[0], 1, 0, true, true, kServeSpecRaggedMultiSlot);
    CHECK(p0.should_reprime && p0.slot_id == 0 && p0.n_taps == 10 && p0.first_pos == 0 && p0.last_pos == 9,
          "Slot 0 initial solo re-prime succeeds");
    CHECK(slots[0].df2_primed && ctrl.owner_slot == 0, "Slot 0 owns DFlash-2");
    CHECK(!can_reprime_solo(slots[0], 1, 0, true, true, kServeSpecRaggedMultiSlot),
          "already-primed Slot 0 does not re-trigger");

    // 2. Slot 1 arrives -> concurrency B=2; Slot 0 pauses solo priming while BOTH record taps
    slots[1].init(1, 4096, 128, stoch_cfg, true, true, false, 16, 5, 8);
    slots[1].tap_ring.allocate_host();
    ctrl.on_concurrency_join(slots, 4);
    CHECK(!slots[0].df2_primed && ctrl.owner_slot == -1, "concurrency join pauses Slot 0 solo priming");

    // Simulate 25 tokens recorded on Slot 1 (wraps ring of win=16 -> holds pos 9..24!)
    for (int p = 0; p < 25; ++p) {
        std::fill(tap_payload.begin(), tap_payload.end(), (uint16_t)(0x2000u + p));
        slots[1].tap_ring.record_tap(p, tap_payload.data());
    }
    slots[1].pos = 25;
    // While n_dec == 2, neither slot triggers solo re-prime
    CHECK(!can_reprime_solo(slots[1], 2, 0, true, true, kServeSpecRaggedMultiSlot),
          "no solo re-prime while n_dec == 2");
    // While prefill pending or queue non-empty, no solo re-prime
    CHECK(!can_reprime_solo(slots[1], 1, 1, true, true, kServeSpecRaggedMultiSlot),
          "no solo re-prime while n_pf_rem > 0");
    CHECK(!can_reprime_solo(slots[1], 1, 0, false, true, kServeSpecRaggedMultiSlot),
          "no solo re-prime while queue non-empty");

    // 3. Slot 0 retires -> n_dec returns from 2 -> 1 on Slot 1 (NOT Slot 0!)
    ctrl.on_slot_retire(0, slots, 4);
    CHECK(can_reprime_solo(slots[1], 1, 0, true, true, kServeSpecRaggedMultiSlot),
          "Slot 1 eligible for solo-return auto-reprime!");
    SoloReprimePlan p1 = ctrl.maybe_reprime_solo(slots[1], 1, 0, true, true, kServeSpecRaggedMultiSlot);
    CHECK(p1.should_reprime && p1.slot_id == 1 && p1.n_taps == 16,
          "Slot 1 solo-return re-prime extracts full 16-tap window");
    CHECK(p1.first_pos == 9 && p1.last_pos == 24, "wrapped ring preserves chronological [9..24]");
    CHECK(slots[1].df2_primed && ctrl.owner_slot == 1 && slots[1].reprime_count == 1,
          "Slot 1 acquires DFlash-2 ownership");
    for (int k = 0; k < 16; ++k) {
        CHECK(p1.tap_positions[(size_t)k] == 9 + k, "chronological position order");
        CHECK(p1.tap_f16[(size_t)k * ept] == (uint16_t)(0x2000u + 9 + k), "chronological FP16 tap data");
    }

    // 4. Verify rollback_to_pos & contiguity reset
    slots[1].tap_ring.rollback_to_pos(22);
    CHECK(slots[1].tap_ring.count == 14 && slots[1].tap_ring.last_pos == 22,
          "tap ring rollback trims tail cleanly");
    std::fill(tap_payload.begin(), tap_payload.end(), 0x3333u);
    slots[1].tap_ring.record_tap(50, tap_payload.data());  // discontinuous jump resets ring cleanly
    CHECK(slots[1].tap_ring.count == 1 && slots[1].tap_ring.last_pos == 50,
          "discontinuous pos resets ring safely");
}

// ============================================================================
// Test E: ReplaySSM Zero-Snapshot Exactness (0 Bit Diffs vs Sequential T=1)
// ============================================================================
static void test_replayssm_zero_snapshot_exact() {
    using namespace gx::v05;
    using Spec = CompactTestSpec;

    // 1. Locked 4-tap conv FMA order test (GUARDRAILS §3.10)
    // Construct cancellation where w0*h0 and w1*h1 have near-canceling magnitudes so
    // rounding w1*h1 first vs rounding w0*h0 first produces distinct IEEE-754 bits!
    {
        const float w0 = 1.0000001f, h0 =  1.0000002f;
        const float w1 = 1.0000003f, h1 = -1.0000001f;
        const float w2 = 0.25f,      h2 =  0.125f;
        const float w3 = 0.5f,       x  = -0.375f;
        const float locked = gdn_conv4_dot_v05(w0, w1, w2, w3, h0, h1, h2, x);
        float expected = w1 * h1;
        expected = std::fmaf(w0, h0, expected);
        expected = std::fmaf(w2, h2, expected);
        expected = std::fmaf(w3, x, expected);
        CHECK(f32_bits(locked) == f32_bits(expected), "locked gdn_conv4_dot_v05 bit-exact to GUARDRAILS §3.10");
    }

    // Allocate 12 logical slots (testing sid >= 8 too!) with full conv, ssm, ple, idx buffers
    static constexpr int kNumSlots  = 12;
    static constexpr int kMaxT      = 16;
    static constexpr int kIdxBlocks = 32;
    static constexpr int HD         = Spec::kGdnHeadDim;

    SplitMixRng rng(0x53A1E050BEEFCAFEull);

    // Build synthetic layer weights across all kLayers
    std::vector<std::vector<float>>    w_conv(Spec::kLayers);
    std::vector<std::vector<uint16_t>> w_alpha(Spec::kLayers);
    std::vector<std::vector<uint16_t>> w_beta(Spec::kLayers);
    std::vector<std::vector<float>>    w_ssma(Spec::kLayers);
    std::vector<std::vector<float>>    w_dt(Spec::kLayers);
    std::vector<std::vector<float>>    w_snorm(Spec::kLayers);
    std::vector<std::vector<float>>    w_idxkn(Spec::kLayers);
    std::vector<LayerPtrsV05>          layers(Spec::kLayers);

    for (int L = 0; L < Spec::kLayers; ++L) {
        w_conv[(size_t)L].resize((size_t)Spec::kGdnQkvLoc * 4u);
        w_alpha[(size_t)L].resize((size_t)Spec::kLocVHeads * (size_t)Spec::kEmbd);
        w_beta[(size_t)L].resize((size_t)Spec::kLocVHeads * (size_t)Spec::kEmbd);
        w_ssma[(size_t)L].resize((size_t)Spec::kLocVHeads);
        w_dt[(size_t)L].resize((size_t)Spec::kLocVHeads);
        w_snorm[(size_t)L].resize((size_t)HD);
        w_idxkn[(size_t)L].resize((size_t)Spec::kIdxDim);

        for (float& v : w_conv[(size_t)L])  v = rng.next_f32(-0.5f, 0.5f);
        for (uint16_t& v : w_alpha[(size_t)L]) v = rng.next_bf16(-0.15f, 0.15f);
        for (uint16_t& v : w_beta[(size_t)L])  v = rng.next_bf16(-0.15f, 0.15f);
        for (float& v : w_ssma[(size_t)L])  v = rng.next_f32(-1.2f, -0.05f);
        for (float& v : w_dt[(size_t)L])    v = rng.next_f32(-1.0f, 1.0f);
        for (float& v : w_snorm[(size_t)L]) v = rng.next_f32(0.5f, 1.5f);
        for (float& v : w_idxkn[(size_t)L]) v = rng.next_f32(0.5f, 1.5f);

        layers[(size_t)L].conv     = w_conv[(size_t)L].data();
        layers[(size_t)L].alpha    = w_alpha[(size_t)L].data();
        layers[(size_t)L].beta     = w_beta[(size_t)L].data();
        layers[(size_t)L].ssm_a    = w_ssma[(size_t)L].data();
        layers[(size_t)L].dt       = w_dt[(size_t)L].data();
        layers[(size_t)L].ssm_norm = w_snorm[(size_t)L].data();
        layers[(size_t)L].idx_kn   = w_idxkn[(size_t)L].data();
        layers[(size_t)L].idx_on   = 1;
    }

    struct SlotBufs {
        std::vector<float>    conv;
        std::vector<float>    ssm;
        std::vector<float>    ple;
        std::vector<uint16_t> idx_pool;
        std::vector<float>    idx_dead;
        std::vector<float>    idx_tail;
    };

    std::vector<SlotBufs> live(kNumSlots), ref(kNumSlots);
    std::vector<SlotStatePtrsV05> slot_ptrs(kNumSlots);

    const size_t conv_sz = (size_t)Spec::kLayers * (size_t)Spec::kGdnQkvLoc * 4u;
    const size_t ssm_sz  = (size_t)Spec::kLayers * (size_t)Spec::kLocVHeads * (size_t)HD * (size_t)HD;
    const size_t ple_sz  = (size_t)Spec::kD * (size_t)kPleHistV05;
    const size_t pool_sz = (size_t)Spec::kQsaLayers * (size_t)(kIdxBlocks + 1) * (size_t)Spec::kIdxDim;
    const size_t dead_sz = (size_t)Spec::kQsaLayers * (size_t)Spec::kIdxDim;
    const size_t tail_sz = (size_t)Spec::kQsaLayers * 3u * (size_t)Spec::kIdxDim;

    for (int s = 0; s < kNumSlots; ++s) {
        live[(size_t)s].conv.resize(conv_sz);
        live[(size_t)s].ssm.resize(ssm_sz);
        live[(size_t)s].ple.resize(ple_sz);
        live[(size_t)s].idx_pool.assign(pool_sz, 0u);
        live[(size_t)s].idx_dead.resize(dead_sz);
        live[(size_t)s].idx_tail.resize(tail_sz);

        for (float& v : live[(size_t)s].conv)     v = rng.next_f32(-0.8f, 0.8f);
        for (float& v : live[(size_t)s].ssm)      v = rng.next_f32(-0.5f, 0.5f);
        for (float& v : live[(size_t)s].ple)      v = rng.next_f32(-1.0f, 1.0f);
        for (float& v : live[(size_t)s].idx_dead) v = rng.next_f32(-0.5f, 0.5f);
        for (float& v : live[(size_t)s].idx_tail) v = rng.next_f32(-0.5f, 0.5f);

        ref[(size_t)s] = live[(size_t)s];
        slot_ptrs[(size_t)s].conv_base = live[(size_t)s].conv.data();
        slot_ptrs[(size_t)s].ssm_base  = live[(size_t)s].ssm.data();
        slot_ptrs[(size_t)s].ple_hist  = live[(size_t)s].ple.data();
        slot_ptrs[(size_t)s].idx_pool  = live[(size_t)s].idx_pool.data();
        slot_ptrs[(size_t)s].idx_dead  = live[(size_t)s].idx_dead.data();
        slot_ptrs[(size_t)s].idx_tail  = live[(size_t)s].idx_tail.data();
    }

    // Batch inputs for T_tot = 15 across 4 non-contiguous active slots:
    //   active 0 -> sid=0: span_off=0,  span_len=4, accept_len=3, pos0=0  (tests pos==0 dead init)
    //   active 1 -> sid=3: span_off=4,  span_len=6, accept_len=5, pos0=13 (tests active mrope_open + delta)
    //   active 2 -> sid=1: span_off=10, span_len=2, accept_len=2, pos0=27 (tests pb==3 immediate block)
    //   active 3 -> sid=11: span_off=12, span_len=3, accept_len=1, pos0=33 (tests sid >= 8 + desc mrope)
    RaggedCommitDesc desc = make_empty_commit_desc();
    desc.n_dec = 4;
    desc.use_mrope_dev = 1;
    const int sids[4]   = {0, 3, 1, 11};
    const int offs[4]   = {0, 4, 10, 12};
    const int slens[4]  = {4, 6, 2, 3};
    const int accs[4]   = {3, 5, 2, 1};
    const int pos0s[4]  = {0, 13, 27, 33};
    const int32_t deltas[4] = {0, -240, 18, -64};
    const gx::vis::MropeOpenGrp opens[4] = {
        gx::vis::kInactiveOpenGrp,
        {3, 7, 9, 11},    // active open group at blk=3 (pos 13..15 completes blk=3, then pos 16..17 enters blk=4!)
        {6, 40, 41, 42},  // active open group at blk=6 (pos 27 completes blk=6!)
        {8, 10, 12, 14},  // active open group on logical sid=11 >= kMaxMropeSlots!
    };

    gx::vis::MropeDevState mrope_dev = gx::vis::make_default_mrope_dev_state();
    for (int i = 0; i < 4; ++i) {
        desc.slot_ids[i]   = sids[i];
        desc.span_off[i]   = offs[i];
        desc.span_len[i]   = slens[i];
        desc.accept_len[i] = accs[i];
        desc.pos0[i]       = pos0s[i];
        desc.slot_delta[i] = deltas[i];
        desc.slot_open[i]  = opens[i];
        if (sids[i] < gx::vis::kMaxMropeSlots) {
            mrope_dev.slot_delta[sids[i]] = deltas[i];
            mrope_dev.slot_open[sids[i]]  = opens[i];
        }
    }

    std::vector<float> qkv_t((size_t)Spec::kLayers * kMaxT * (size_t)Spec::kGdnQkvLoc);
    std::vector<float> mixed0((size_t)Spec::kLayers * kMaxT * (size_t)Spec::kEmbd);
    std::vector<float> z_L((size_t)kMaxT * (size_t)Spec::kGdnGateLoc);
    std::vector<float> xn_t((size_t)kMaxT * (size_t)Spec::kD);
    std::vector<float> idx_ktmp_t((size_t)Spec::kQsaLayers * kMaxT * (size_t)Spec::kIdxDim);

    for (float& v : qkv_t)      v = rng.next_f32(-1.0f, 1.0f);
    for (float& v : mixed0)     v = rng.next_f32(-0.8f, 0.8f);
    for (float& v : z_L)        v = rng.next_f32(-1.5f, 1.5f);
    for (float& v : xn_t)       v = rng.next_f32(-1.0f, 1.0f);
    for (float& v : idx_ktmp_t) v = rng.next_f32(-1.2f, 1.2f);

    // 2. Test cpu_gdn_lazy_verify_ms_v05 on layer L=2 (must NOT mutate live conv/ssm AND must
    //    match sequential T=1 outputs with 0 bit diffs across all 15 verify tokens!)
    {
        const int L = 2;
        const float* qkv_L   = qkv_t.data() + (size_t)L * kMaxT * (size_t)Spec::kGdnQkvLoc;
        const float* mixed_L = mixed0.data() + (size_t)L * kMaxT * (size_t)Spec::kEmbd;
        std::vector<float> ssm_o_ms((size_t)kMaxT * (size_t)Spec::kGdnGateLoc, 0.0f);
        std::vector<float> bo_ms((size_t)kMaxT * (size_t)Spec::kEmbd, 0.0f);

        cpu_ref::cpu_gdn_lazy_verify_ms_v05<Spec>(
            layers.data(), L, desc, slot_ptrs.data(), qkv_L, mixed_L, z_L.data(),
            ssm_o_ms.data(), bo_ms.data());

        // Prove ZERO bytes mutated on live slots (zero-snapshot invariant!)
        for (int s = 0; s < kNumSlots; ++s) {
            CHECK(count_f32_bit_diffs(live[(size_t)s].conv, ref[(size_t)s].conv) == 0,
                  "lazy verify did not mutate live conv_base");
            CHECK(count_f32_bit_diffs(live[(size_t)s].ssm, ref[(size_t)s].ssm) == 0,
                  "lazy verify did not mutate live ssm_base");
        }

        // Compute sequential T=1 outputs on scratch clones and prove 0 bit diffs!
        std::vector<float> ssm_o_ref((size_t)kMaxT * (size_t)Spec::kGdnGateLoc, 0.0f);
        std::vector<float> bo_ref((size_t)kMaxT * (size_t)Spec::kEmbd, 0.0f);
        for (int i = 0; i < desc.n_dec; ++i) {
            const int sid = desc.slot_ids[i];
            std::vector<float> conv_tmp = ref[(size_t)sid].conv;
            std::vector<float> ssm_tmp  = ref[(size_t)sid].ssm;
            float* cL = conv_tmp.data() + (size_t)L * (size_t)Spec::kGdnQkvLoc * 4u;
            float* sL = ssm_tmp.data() + (size_t)L * (size_t)Spec::kLocVHeads * (size_t)HD * (size_t)HD;
            for (int step = 0; step < desc.span_len[i]; ++step) {
                const int t = desc.span_off[i] + step;
                cpu_ref::cpu_gdn_step_t1_ref<Spec>(
                    layers[(size_t)L], cL, sL,
                    qkv_L + (size_t)t * (size_t)Spec::kGdnQkvLoc,
                    mixed_L + (size_t)t * (size_t)Spec::kEmbd,
                    z_L.data() + (size_t)t * (size_t)Spec::kGdnGateLoc,
                    ssm_o_ref.data() + (size_t)t * (size_t)Spec::kGdnGateLoc,
                    bo_ref.data() + (size_t)t * (size_t)Spec::kEmbd);
            }
        }
        CHECK(count_f32_bit_diffs(ssm_o_ms, ssm_o_ref) == 0,
              "ReplaySSM lazy verify ssm_o_t: 0 bit diffs vs sequential T=1");
        CHECK(count_f32_bit_diffs(bo_ms, bo_ref) == 0,
              "ReplaySSM lazy verify bo_t: 0 bit diffs vs sequential T=1");
    }

    // 3. Test cpu_gdn_commit_multislot_v05 across ALL 6 GDN layers (in-place, 0 snapshots)
    {
        cpu_ref::cpu_gdn_commit_multislot_v05<Spec>(
            layers.data(), kMaxT, desc, slot_ptrs.data(), qkv_t.data(), mixed0.data());

        // Advance ref sequentially across accept_len[i] tokens on all 6 GDN layers
        static constexpr int kGdnPerBlock = Spec::kQsaInterval - 1;
        for (int i = 0; i < desc.n_dec; ++i) {
            const int sid = desc.slot_ids[i];
            for (int g = 0; g < Spec::kGdnLayers; ++g) {
                const int L = g + (g / kGdnPerBlock);
                float* cL = ref[(size_t)sid].conv.data() + (size_t)L * (size_t)Spec::kGdnQkvLoc * 4u;
                float* sL = ref[(size_t)sid].ssm.data() +
                            (size_t)L * (size_t)Spec::kLocVHeads * (size_t)HD * (size_t)HD;
                const float* qkv_L = qkv_t.data() + (size_t)L * kMaxT * (size_t)Spec::kGdnQkvLoc;
                const float* mix_L = mixed0.data() + (size_t)L * kMaxT * (size_t)Spec::kEmbd;
                for (int step = 0; step < desc.accept_len[i]; ++step) {
                    const int t = desc.span_off[i] + step;
                    cpu_ref::cpu_gdn_step_t1_ref<Spec>(
                        layers[(size_t)L], cL, sL,
                        qkv_L + (size_t)t * (size_t)Spec::kGdnQkvLoc,
                        mix_L + (size_t)t * (size_t)Spec::kEmbd,
                        nullptr, nullptr, nullptr);
                }
            }
        }
        for (int s = 0; s < kNumSlots; ++s) {
            CHECK(count_f32_bit_diffs(live[(size_t)s].conv, ref[(size_t)s].conv) == 0,
                  "multi-slot GDN commit conv_base: 0 bit diffs vs sequential T=1");
            CHECK(count_f32_bit_diffs(live[(size_t)s].ssm, ref[(size_t)s].ssm) == 0,
                  "multi-slot GDN commit ssm_base: 0 bit diffs vs sequential T=1");
        }
    }

    // 4. Test cpu_ple_ring_push_ms_v05 across a < 9, a == 9, and a > 9 (in-place, 0 snapshots)
    {
        RaggedCommitDesc ple_desc = make_empty_commit_desc();
        ple_desc.n_dec = 4;
        const int p_sids[4] = {0, 2, 5, 9};
        const int p_offs[4] = {0, 1, 5, 14};
        const int p_accs[4] = {1, 4, 9, 12};  // exercises a=1, a=4 (<9), a=9 (==9), a=12 (>9)!
        std::vector<float> ple_xn((size_t)26 * (size_t)Spec::kD);
        for (float& v : ple_xn) v = rng.next_f32(-2.0f, 2.0f);
        for (int i = 0; i < 4; ++i) {
            ple_desc.slot_ids[i]   = p_sids[i];
            ple_desc.span_off[i]   = p_offs[i];
            ple_desc.accept_len[i] = p_accs[i];
        }

        cpu_ref::cpu_ple_ring_push_ms_v05<Spec>(ple_desc, slot_ptrs.data(), ple_xn.data());
        for (int i = 0; i < 4; ++i) {
            const int sid = p_sids[i];
            for (int step = 0; step < p_accs[i]; ++step) {
                cpu_ref::cpu_ple_ring_push_t1_ref<Spec>(
                    ref[(size_t)sid].ple.data(),
                    ple_xn.data() + (size_t)(p_offs[i] + step) * (size_t)Spec::kD);
            }
        }
        for (int s = 0; s < kNumSlots; ++s) {
            CHECK(count_f32_bit_diffs(live[(size_t)s].ple, ref[(size_t)s].ple) == 0,
                  "multi-slot PLE ring push: 0 bit diffs vs sequential T=1 (a=1,4,9,12)");
        }
    }

    // 5. Test cpu_idx_k_append_ms_v05 with non-zero mrope_delta & active mrope_open
    {
        // Also run a zero-M-RoPE control on Slot 3 (sid=3) to prove M-RoPE genuinely affects output!
        std::vector<uint16_t> pool_nomrope = ref[3].idx_pool;
        std::vector<float>    tail_nomrope = ref[3].idx_tail;
        std::vector<float>    dead_nomrope = ref[3].idx_dead;
        for (int step = 0; step < desc.accept_len[1]; ++step) {
            const int pos = desc.pos0[1] + step;
            const int t   = desc.span_off[1] + step;
            const int L   = 0 * Spec::kQsaInterval + (Spec::kQsaInterval - 1);
            cpu_ref::cpu_idx_k_append_t1_ref<Spec>(
                pos, idx_ktmp_t.data() + (size_t)t * (size_t)Spec::kIdxDim,
                (const float*)layers[(size_t)L].idx_kn,
                pool_nomrope.data(), tail_nomrope.data(), dead_nomrope.data(),
                0, gx::vis::kInactiveOpenGrp);
        }

        // Run multi-slot commit honoring mrope_dev (for sid < 8) AND desc.slot_delta/open (for sid = 11)
        cpu_ref::cpu_idx_k_append_ms_v05<Spec>(
            layers.data(), kMaxT, kIdxBlocks, desc, slot_ptrs.data(), idx_ktmp_t.data(),
            &mrope_dev);

        // Sequential T=1 reference across all 4 active slots & all QSA layers
        for (int i = 0; i < desc.n_dec; ++i) {
            const int sid = desc.slot_ids[i];
            for (int isl = 0; isl < Spec::kQsaLayers; ++isl) {
                const int L = isl * Spec::kQsaInterval + (Spec::kQsaInterval - 1);
                uint16_t* pool_L = ref[(size_t)sid].idx_pool.data() +
                                   (size_t)isl * (size_t)(kIdxBlocks + 1) * (size_t)Spec::kIdxDim;
                float* tail_L = ref[(size_t)sid].idx_tail.data() + (size_t)isl * 3u * (size_t)Spec::kIdxDim;
                float* dead_L = ref[(size_t)sid].idx_dead.data() + (size_t)isl * (size_t)Spec::kIdxDim;
                for (int step = 0; step < desc.accept_len[i]; ++step) {
                    const int pos = desc.pos0[i] + step;
                    const int t   = desc.span_off[i] + step;
                    cpu_ref::cpu_idx_k_append_t1_ref<Spec>(
                        pos,
                        idx_ktmp_t.data() + ((size_t)isl * kMaxT + (size_t)t) * (size_t)Spec::kIdxDim,
                        (const float*)layers[(size_t)L].idx_kn,
                        pool_L, tail_L, dead_L, deltas[i], opens[i]);
                }
            }
        }

        for (int s = 0; s < kNumSlots; ++s) {
            CHECK(count_u16_diffs(live[(size_t)s].idx_pool, ref[(size_t)s].idx_pool) == 0,
                  "multi-slot QSA indexer idx_pool: 0 bit diffs vs sequential T=1 + M-RoPE");
            CHECK(count_f32_bit_diffs(live[(size_t)s].idx_tail, ref[(size_t)s].idx_tail) == 0,
                  "multi-slot QSA indexer idx_tail: 0 bit diffs vs sequential T=1 + M-RoPE");
            CHECK(count_f32_bit_diffs(live[(size_t)s].idx_dead, ref[(size_t)s].idx_dead) == 0,
                  "multi-slot QSA indexer idx_dead: 0 bit diffs vs sequential T=1 + M-RoPE");
        }
        CHECK(count_u16_diffs(live[3].idx_pool, pool_nomrope) > 0,
              "M-RoPE delta + open_grp genuinely applied to Slot 3 idx_pool");
    }

    // 6. Compile-time spec parameter sanity across all real production Specs
    static_assert(gx::QfnSpec::kGdnHeadDim == 128 && gx::QfnSpec::kGdnStateSplits == 4, "QfnSpec GDN");
    static_assert(gx::Qwen4_35B_TP2_Spec::kGdnHeadDim == 128 && gx::Qwen4_35B_TP2_Spec::kGdnStateSplits == 4, "35B TP2 GDN");
    static_assert(gx::Qwen4_35B_TP1_Spec::kGdnHeadDim == 128 && gx::Qwen4_35B_TP1_Spec::kGdnStateSplits == 4, "35B TP1 GDN");
}

}  // namespace

int main() {
    test_planner_and_dcut();
    test_dscale_packing();
    test_multislot_dice_invariance();
    test_solo_return_reprime();
    test_replayssm_zero_snapshot_exact();

    std::printf("host_unit_v05_ragged_spec: %d/%d checks passed (%d failed)\n",
                g_checks - g_fails, g_checks, g_fails);
    return (g_fails == 0) ? 0 : 1;
}
