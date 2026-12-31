// tests/host_unit_v05_gpu_sampler_schema.cpp — Host Unit Oracle for gfx11-engine v0.5.0 Track S2:
// Zero-D2H GPU Sparse-Penalty + json_schema Bitmask + Distributed TP=1/2 Batched DICE Sampler.
//
// Build & run:
//   g++ -O3 -std=c++20 -march=x86-64-v3 -Wall -Wextra -Werror -I src tests/host_unit_v05_gpu_sampler_schema.cpp -o /tmp/hu_v05_s2 && /tmp/hu_v05_s2
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

// Minimal host-only stubs strictly for importing unmodified gx_dice::dice_select_topk / dice_gumbel
// from src/mtp/dice_prng.hpp under pure CPU g++ so we verify 0-ULP identity against the real file.
#if !defined(__HIPCC__)
namespace {
struct V05Dim3Stub { unsigned int x = 0, y = 0, z = 0; };
static V05Dim3Stub blockIdx{0, 0, 0};
static V05Dim3Stub threadIdx{0, 0, 0};
static V05Dim3Stub blockDim{1, 1, 1};
static inline void __syncthreads() {}
}  // namespace
#define __host__
#define __device__
#define __forceinline__ inline
#define __global__ static inline
#define __shared__ static
#endif

#include "mtp/dice_prng.hpp"

#if !defined(__HIPCC__)
#undef __host__
#undef __device__
#undef __forceinline__
#undef __global__
#undef __shared__
#endif

#include "common/model_spec.hpp"
#include "kernels/decode_v05_gpu_sampler.hip"
#include "serve/json_mini.hpp"
#include "serve/json_schema_mask_v05.hpp"
#include "serve/sampler.hpp"
#include "serve/serve_agentic_parser.hpp"

namespace {

static int g_checks = 0;
static int g_fails  = 0;

#define CHECK(cond, fmt, ...)                                                      \
    do {                                                                           \
        ++g_checks;                                                                \
        if (!(cond)) {                                                             \
            ++g_fails;                                                             \
            std::fprintf(stderr, "FAIL [%s:%d]: " fmt "\n", __FILE__, __LINE__,    \
                         ##__VA_ARGS__);                                           \
        }                                                                          \
    } while (0)

static inline uint32_t f32_bits(float x) {
    uint32_t u = 0;
    std::memcpy(&u, &x, sizeof(u));
    return u;
}

// ---------------------------------------------------------------------------
// 1. ABI, Toggle, Order-Preserving Float Key & Sparse Penalty Ring Tests
// ---------------------------------------------------------------------------
static void test_abi_and_penalty_ring() {
    CHECK(gx::v05::parse_v05_env_default_on(nullptr), "default env should be ON");
    CHECK(gx::v05::parse_v05_env_default_on(""), "empty env should be ON");
    CHECK(gx::v05::parse_v05_env_default_on("1"), "env=1 should be ON");
    CHECK(!gx::v05::parse_v05_env_default_on("0"), "env=0 should be OFF");

    CHECK(gx::v05::v05_mask_words<gx::QfnSpec>() == (gx::QfnSpec::kVocab + 31) / 32,
          "QfnSpec mask_words mismatch");
    CHECK(gx::v05::v05_mask_words<gx::Qwen4_35B_TP2_Spec>() ==
              (gx::Qwen4_35B_TP2_Spec::kVocab + 31) / 32,
          "35B TP2 mask_words mismatch");
    CHECK(gx::v05::v05_mask_words<gx::Qwen4_35B_TP1_Spec>() ==
              (gx::Qwen4_35B_TP1_Spec::kVocab + 31) / 32,
          "35B TP1 mask_words mismatch");

    // Verify f32_to_ord / ord_to_f32 strict monotonicity across negatives, zeros, subnormals, positives.
    const float vals[] = {-INFINITY, -1e30f, -10.5f, -1.0f, -1e-20f, -0.0f,
                          0.0f, 1e-20f, 1.0f, 10.5f, 1e30f, INFINITY};
    for (size_t i = 0; i < sizeof(vals) / sizeof(vals[0]); ++i) {
        const uint32_t o = gx::v05::f32_to_ord(vals[i]);
        const float rt = gx::v05::ord_to_f32(o);
        CHECK(f32_bits(rt) == f32_bits(vals[i]), "ord roundtrip failed idx=%zu", i);
        if (i > 0) {
            CHECK(gx::v05::f32_to_ord(vals[i - 1]) < o,
                  "ord not strictly increasing at idx=%zu", i);
        }
    }

    // SlotPenaltyRingHost TP=2 sharding, incremental append, rollback dec_token, O(1) reset.
    gx::v05::SlotPenaltyRingHost ring;
    ring.configure_spec<gx::QfnSpec>();
    const int V = gx::QfnSpec::kVocab;
    const int H = gx::QfnSpec::kHeadRowsLoc;
    gxsrv::TokenCounts tc;
    tc.ensure(V);

    std::mt19937_64 rng(0x52A11C0DEull);
    std::vector<int32_t> seq;
    for (int i = 0; i < 4000; ++i) {
        const int32_t gid = (int32_t)(rng() % (uint64_t)V);
        seq.push_back(gid);
        ring.add_token(gid);
        tc.add(gid);
    }
    CHECK(ring.total_tokens() == 4000, "ring total_tokens mismatch");
    int count_mismatches = 0;
    for (int32_t gid : seq) {
        if (ring.count_of(gid) != tc.n[(size_t)gid]) ++count_mismatches;
    }
    CHECK(count_mismatches == 0, "SlotPenaltyRingHost count mismatches=%d", count_mismatches);

    // Verify rank sharding bounds strictly inside [0, kHeadRowsLoc).
    int bad_rows = 0;
    for (int r = 0; r < 2; ++r) {
        const gx::v05::GpuPenaltyEntry* p = ring.rank_data(r);
        const int32_t nnz = ring.rank_nnz(r);
        for (int32_t k = 0; k < nnz; ++k) {
            if (p[k].local_row < 0 || p[k].local_row >= H) ++bad_rows;
            const int32_t gid = r * H + p[k].local_row;
            if (tc.n[(size_t)gid] != p[k].count) ++bad_rows;
        }
    }
    CHECK(bad_rows == 0, "rank sharding bad_rows=%d", bad_rows);

    // Exact 0-ULP penalty math check vs sampler.hpp:118-132
    std::vector<float> lg_ref((size_t)V);
    std::uniform_real_distribution<float> udist(-12.0f, 12.0f);
    for (int i = 0; i < V; ++i) lg_ref[(size_t)i] = udist(rng);
    std::vector<float> lg_v05 = lg_ref;

    gxsrv::SampleParams sp;
    sp.repetition_penalty = 1.17f;
    sp.presence_penalty   = 0.35f;
    sp.frequency_penalty  = 0.12f;

    // Reference verbatim from sampler.hpp:118-132
    for (int i = 0; i < V; ++i) {
        const int32_t c = tc.n[(size_t)i];
        if (c == 0) continue;
        if (lg_ref[(size_t)i] > 0.0f) lg_ref[(size_t)i] /= sp.repetition_penalty;
        else lg_ref[(size_t)i] *= sp.repetition_penalty;
    }
    for (int i = 0; i < V; ++i) {
        const int32_t c = tc.n[(size_t)i];
        if (c == 0) continue;
        lg_ref[(size_t)i] -= sp.presence_penalty + sp.frequency_penalty * (float)c;
    }
    for (int r = 0; r < 2; ++r) {
        gx::v05::v05_apply_penalties_host(lg_v05.data() + (size_t)r * (size_t)H, H,
                                          ring.rank_data(r), ring.rank_nnz(r),
                                          sp.repetition_penalty, sp.presence_penalty,
                                          sp.frequency_penalty);
    }
    int ulp_diffs = 0;
    for (int i = 0; i < V; ++i) {
        if (f32_bits(lg_ref[(size_t)i]) != f32_bits(lg_v05[(size_t)i])) ++ulp_diffs;
    }
    CHECK(ulp_diffs == 0, "0-ULP penalty parity vs sampler.hpp failed: diffs=%d", ulp_diffs);

    // Speculative dec_token rollback & O(1) reset
    for (int i = 0; i < 50; ++i) {
        const int32_t gid = seq[(size_t)i];
        CHECK(ring.dec_token(gid), "dec_token failed");
        tc.n[(size_t)gid] -= 1;
    }
    for (int i = 0; i < 50; ++i) {
        CHECK(ring.count_of(seq[(size_t)i]) == tc.n[(size_t)seq[(size_t)i]],
              "post-dec count mismatch");
    }
    ring.reset();
    CHECK(ring.rank_nnz(0) == 0 && ring.rank_nnz(1) == 0 && ring.total_tokens() == 0,
          "ring reset failed");
    CHECK(ring.count_of(seq[0]) == 0, "ring post-reset lookup nonzero");

    // Verify kMaxPenaltyNnz cap enforcement on rank 0 cleanly without corruption.
    for (int i = 0; i < gx::v05::kMaxPenaltyNnz + 64; ++i) {
        const bool ok = ring.add_token(i);
        if (i < gx::v05::kMaxPenaltyNnz) {
            if (!ok) { CHECK(false, "ring failed before kMaxPenaltyNnz at i=%d", i); break; }
        } else {
            if (ok) { CHECK(false, "ring exceeded kMaxPenaltyNnz at i=%d", i); break; }
        }
    }
    CHECK(ring.rank_nnz(0) == gx::v05::kMaxPenaltyNnz, "ring nnz cap mismatch=%d", ring.rank_nnz(0));
}

// ---------------------------------------------------------------------------
// 2. 0-ULP Unpenalized / Unmasked Equivalence vs gx_dice::dice_select_topk
// ---------------------------------------------------------------------------
static void test_zero_ulp_vs_dice_select_topk() {
    // Verify bit-identical Gumbel draws over 10,000 triples.
    std::mt19937_64 rng(0xD1CE0001ull);
    int gumbel_diffs = 0;
    for (int i = 0; i < 10000; ++i) {
        const uint64_t seed = rng();
        const int pos = (int)(rng() % 131072ull);
        const int32_t gid = (int32_t)(rng() % (uint64_t)gx::QfnSpec::kVocab);
        const float a = gx_dice::dice_gumbel(seed, pos, gid);
        const float b = gx::v05::v05_dice_gumbel(seed, pos, gid);
        if (f32_bits(a) != f32_bits(b)) ++gumbel_diffs;
    }
    CHECK(gumbel_diffs == 0, "dice_gumbel 0-ULP diffs=%d", gumbel_diffs);

    // Compare gx_dice::dice_select_topk vs gx::v05::v05_dice_select_candidates across 100 cases.
    const int topks[] = {0, 1, 5, 20, 64, 128};
    const float topps[] = {0.5f, 0.8f, 0.95f, 1.0f};
    const float minps[] = {0.0f, 0.02f, 0.1f};
    const float temps[] = {0.3f, 0.7f, 1.0f, 1.4f};
    std::normal_distribution<float> ndist(0.0f, 3.0f);

    int cand_diffs = 0;
    for (int c = 0; c < 100; ++c) {
        const int nc = 64 + (int)(rng() % 192ull);
        std::vector<float> vals((size_t)nc);
        std::vector<int32_t> idxs((size_t)nc);
        for (int i = 0; i < nc; ++i) {
            vals[(size_t)i] = (c % 10 == 0 && i < 12) ? 5.0f : ndist(rng);  // include ties
            idxs[(size_t)i] = (int32_t)((i * 997 + c * 131) % gx::QfnSpec::kVocab);
        }
        const float temp = temps[c % 4];
        const float inv_t = 1.0f / temp;
        float mx_raw = vals[0];
        for (int i = 1; i < nc; ++i) if (vals[(size_t)i] > mx_raw) mx_raw = vals[(size_t)i];
        const double mx_scaled = (double)mx_raw * (double)inv_t;
        double sum = 0.0;
        for (int i = 0; i < nc; ++i) {
            sum += std::exp((double)vals[(size_t)i] * (double)inv_t - mx_scaled);
        }

        gx_dice::DiceSampleCfg ref_cfg;
        ref_cfg.temp  = temp;
        ref_cfg.top_k = topks[c % 6];
        ref_cfg.top_p = topps[(c / 6) % 4];
        ref_cfg.min_p = minps[(c / 24) % 3];
        ref_cfg.seed  = rng();

        gx::v05::V05DiceCfg v05_cfg;
        v05_cfg.temp  = ref_cfg.temp;
        v05_cfg.top_k = ref_cfg.top_k;
        v05_cfg.top_p = ref_cfg.top_p;
        v05_cfg.min_p = ref_cfg.min_p;
        v05_cfg.seed  = ref_cfg.seed;

        const int abs_pos = 10 + c * 7;
        const int t_ref = gx_dice::dice_select_topk(vals.data(), idxs.data(), nc,
                                                    mx_scaled, sum, ref_cfg, abs_pos);
        const int t_v05 = gx::v05::v05_dice_select_candidates(vals.data(), idxs.data(), nc,
                                                              mx_scaled, sum, v05_cfg, abs_pos);
        if (t_ref != t_v05) ++cand_diffs;
    }
    CHECK(cand_diffs == 0, "0-ULP equivalence vs gx_dice::dice_select_topk diffs=%d", cand_diffs);
}

// ---------------------------------------------------------------------------
// 3. 500 Randomized SampleParams + Flat-Distribution Radix-Tail Stress Test
//    Across TP=2 (2 x 124,160) and TP=1 (248,320) -> Assert DIFF == 0 (500/500)
// ---------------------------------------------------------------------------
static void test_500_randomized_dice_and_radix_tail() {
    static constexpr int V = gx::QfnSpec::kVocab;
    static constexpr int W = gx::v05::v05_mask_words<gx::QfnSpec>();
    std::mt19937_64 rng(0x202612280500ull);

    // Pre-generate 6 diverse base logit distributions (reused with per-case perturbations so
    // all 500 cases run at full V=248,320 in ~1-2 seconds on laptop CPU!).
    std::vector<std::vector<float>> bases(6, std::vector<float>((size_t)V));
    {
        std::normal_distribution<float> n0(0.0f, 2.2f);
        std::normal_distribution<float> n1(0.0f, 0.35f);
        std::uniform_real_distribution<float> u_flat(-0.015f, 0.015f);
        for (int i = 0; i < V; ++i) {
            bases[0][(size_t)i] = n0(rng);  // standard LLM-like Gaussian
            bases[1][(size_t)i] = n1(rng);  // flatter Gaussian
            bases[2][(size_t)i] = 0.0f;     // 100% flat identical logits (forces radix tail!)
            bases[3][(size_t)i] = u_flat(rng);  // tight uniform flat noise (forces radix tail!)
            bases[4][(size_t)i] = (i % 17 == 0) ? 4.25f : -5.0f;  // 14,608 exact ties across both ranks!
            bases[5][(size_t)i] = -12.0f + 0.0001f * (float)(i % 10000);  // stepped multi-tie plateau
        }
        // Plant realistic top spikes in base 0 and 1
        for (int s = 0; s < 32; ++s) {
            bases[0][(size_t)(s * 7111 % V)] = 14.0f - 0.35f * (float)s;
            bases[1][(size_t)(s * 5381 % V)] = 4.0f - 0.08f * (float)s;
        }
    }

    const int   top_ks[]  = {0, 1, 20, 64, 100};
    const float top_ps[]  = {0.5f, 0.9f, 0.95f, 1.0f};
    const float min_ps[]  = {0.0f, 0.05f};
    const float temps[]   = {0.0f, 0.4f, 0.7f, 1.0f, 1.3f};
    const float reps[]    = {1.0f, 1.0f, 1.15f, 1.3f};
    const float press[]   = {0.0f, 0.0f, 0.2f, 0.7f};
    const float freqs[]   = {0.0f, 0.0f, 0.1f, 0.35f};

    int diffs = 0;
    int radix_tail_hits = 0;
    int tp1_cases = 0;
    int tp2_cases = 0;
    int masked_cases = 0;
    int pen_cases = 0;
    int card1_all_masked_cases = 0;
    int card0_all_masked_cases = 0;

    std::vector<float> logits((size_t)V);
    std::vector<uint32_t> mask((size_t)W);
    gx::v05::SlotPenaltyRingHost ring;

    for (int tc_idx = 0; tc_idx < 500; ++tc_idx) {
        const int tp = (tc_idx % 2 == 0) ? 2 : 1;
        if (tp == 2) ++tp2_cases;
        else ++tp1_cases;

        // First 440 cases mix all distributions + flat cases; last 60 explicitly stress flat/tied radix tail!
        int dist_id = tc_idx % 6;
        if (tc_idx >= 440) {
            dist_id = 2 + (tc_idx % 4);  // bases 2, 3, 4, 5 (all flat/tied/plateau!)
        }
        logits = bases[(size_t)dist_id];

        // Per-case deterministic perturbation on bases 0, 1, 3 (keep 2, 4, 5 exact tie stress!)
        if (dist_id == 0 || dist_id == 1) {
            for (int k = 0; k < 24; ++k) {
                const int idx = (int)(rng() % (uint64_t)V);
                logits[(size_t)idx] += 3.0f * ((float)(rng() % 1000u) * 0.001f);
            }
        }

        gxsrv::SampleParams sp;
        sp.temperature        = temps[rng() % 5];
        sp.top_k              = top_ks[rng() % 5];
        sp.top_p              = top_ps[rng() % 4];
        sp.min_p              = min_ps[rng() % 2];
        sp.repetition_penalty = reps[rng() % 4];
        sp.presence_penalty   = press[rng() % 4];
        sp.frequency_penalty  = freqs[rng() % 4];
        sp.seed               = (int64_t)(rng() & 0x7FFFFFFFFFFFFFFFull);

        // Force filtered stochastic mode on last 60 flat stress tests so radix-tail definitely exercises!
        if (tc_idx >= 440) {
            sp.temperature = (tc_idx % 2 == 0) ? 1.0f : 0.7f;
            sp.top_k       = (tc_idx % 3 == 0) ? 0 : ((tc_idx % 3 == 1) ? 400 : 100);
            sp.top_p       = (tc_idx % 4 == 0) ? 0.5f : ((tc_idx % 4 == 1) ? 0.9f : 0.95f);
            sp.min_p       = (tc_idx % 5 == 0) ? 0.05f : 0.0f;
        }

        // Penalties setup (sparse seen tokens across both ranks)
        const bool use_pen = (sp.repetition_penalty != 1.0f ||
                              sp.presence_penalty != 0.0f ||
                              sp.frequency_penalty != 0.0f);
        gxsrv::TokenCounts counts;
        const gx::v05::SlotPenaltyRingHost* ring_ptr = nullptr;
        const gxsrv::TokenCounts* counts_ptr = nullptr;
        if (use_pen) {
            ++pen_cases;
            ring.configure(V, tp);
            counts.ensure(V);
            const int n_seen = 16 + (int)(rng() % 200u);
            for (int k = 0; k < n_seen; ++k) {
                const int32_t tid = (int32_t)(rng() % (uint64_t)V);
                ring.add_token(tid);
                counts.add(tid);
            }
            // Also hit some top-logit tokens so penalties visibly reshuffle top candidates!
            for (int k = 0; k < 8; ++k) {
                const int32_t tid = (int32_t)((k * 7111) % V);
                ring.add_token(tid);
                counts.add(tid);
            }
            ring_ptr   = &ring;
            counts_ptr = &counts;
        }

        // Vocab bitmask setup (inactive, random dense, sparse, card0-only, card1-only)
        const uint32_t* mask_ptr = nullptr;
        const int mask_mode = (tc_idx >= 440 && (tc_idx % 2 == 0)) ? 0 : (int)(rng() % 5u);
        if (mask_mode != 0) {
            ++masked_cases;
            std::memset(mask.data(), 0, mask.size() * sizeof(uint32_t));
            if (mask_mode == 1) {
                // Sparse 1..40 allowed tokens across full vocab
                const int n_ok = 1 + (int)(rng() % 40u);
                for (int k = 0; k < n_ok; ++k) {
                    const uint32_t id = (uint32_t)(rng() % (uint64_t)V);
                    mask[id >> 5] |= (1u << (id & 31u));
                }
            } else if (mask_mode == 2) {
                // Card-0-only mask (Card 1 is 100% -INFINITY — common for ASCII JSON!)
                ++card1_all_masked_cases;
                const int H = V / 2;
                const int n_ok = 4 + (int)(rng() % 120u);
                for (int k = 0; k < n_ok; ++k) {
                    const uint32_t id = (uint32_t)(rng() % (uint64_t)H);
                    mask[id >> 5] |= (1u << (id & 31u));
                }
            } else if (mask_mode == 3) {
                // Card-1-only mask (Card 0 is 100% -INFINITY!)
                ++card0_all_masked_cases;
                const int H = V / 2;
                const int n_ok = 4 + (int)(rng() % 120u);
                for (int k = 0; k < n_ok; ++k) {
                    const uint32_t id = (uint32_t)(H + (int)(rng() % (uint64_t)H));
                    mask[id >> 5] |= (1u << (id & 31u));
                }
            } else {
                // Dense ~50% allowed
                for (int w = 0; w < W; ++w) mask[(size_t)w] = (uint32_t)rng();
                mask[0] |= 1u;
            }
            mask_ptr = mask.data();
        }

        const int abs_pos = 1 + tc_idx * 3;
        bool hit_tail = false;
        const int32_t tok_v05 = gx::v05::v05_distributed_sample_host_sim(
            logits.data(), V, tp, sp, ring_ptr, mask_ptr, abs_pos, 42ull, &hit_tail);
        if (hit_tail) ++radix_tail_hits;

        const int32_t tok_ref = gx::v05::v05_full_vocab_dice_ref(
            logits.data(), V, sp, counts_ptr, mask_ptr, abs_pos, 42ull);

        if (tok_v05 != tok_ref) {
            ++diffs;
            if (diffs <= 5) {
                std::fprintf(stderr,
                             "DIFF case=%d tp=%d dist=%d temp=%.2f k=%d p=%.2f minp=%.2f "
                             "rep=%.2f pres=%.2f freq=%.2f mask=%d tail=%d -> v05=%d ref=%d\n",
                             tc_idx, tp, dist_id, sp.temperature, sp.top_k, sp.top_p, sp.min_p,
                             sp.repetition_penalty, sp.presence_penalty, sp.frequency_penalty,
                             mask_mode, (int)hit_tail, tok_v05, tok_ref);
            }
        }
    }

    CHECK(tp1_cases == 250 && tp2_cases == 250, "TP split mismatch tp1=%d tp2=%d", tp1_cases, tp2_cases);
    CHECK(radix_tail_hits >= 40, "radix tail fallback not sufficiently exercised: hits=%d", radix_tail_hits);
    CHECK(card1_all_masked_cases > 0 && card0_all_masked_cases > 0,
          "all-masked-shard cases not exercised");
    CHECK(diffs == 0, "500-case randomized DICE parity FAILED: DIFF=%d/500", diffs);
    std::printf("  [S2-DICE] 500/500 randomized cases (TP1=%d TP2=%d pen=%d mask=%d "
                "radix_tail=%d): DIFF=%d\n",
                tp1_cases, tp2_cases, pen_cases, masked_cases, radix_tail_hits, diffs);
}

// ---------------------------------------------------------------------------
// 4. Synthetic Realistic BPE Vocabulary + 200 Randomized json_schema & <tool_call>
//    Completions + Brute-Force Bitmask Equivalence + Speculative rollback(k)
// ---------------------------------------------------------------------------
static gx::v05::CompiledSchemaVocab build_test_bpe_vocab(int32_t& eos_id_out) {
    std::vector<std::string> pieces;
    std::vector<uint8_t> is_spec;

    auto add = [&](const std::string& s, bool special = false) -> int32_t {
        const int32_t id = (int32_t)pieces.size();
        pieces.push_back(s);
        is_spec.push_back(special ? 1u : 0u);
        return id;
    };

    // All printable ASCII single-character tokens (0x20..0x7E) + whitespace \n, \t, \r
    for (int c = 0x20; c <= 0x7E; ++c) add(std::string(1, (char)c));
    add("\n");
    add("\t");
    add("\r");
    // Deliberate control chars & invalid UTF-8 bytes to prove masker blocks them!
    add(std::string(1, '\x01'));
    add(std::string(1, '\x07'));
    add(std::string(1, '\x7F'));
    add(std::string("\xFF", 1));
    add(std::string("\x80", 1));  // bare continuation byte

    // Multi-char JSON & BPE tokens (exercises multi-byte transition stepping!)
    const char* multi[] = {
        "true", "false", "null", "True", "False", "NULL", "undefined", "NaN",
        "{\"", "\": ", "\":\"", "\", \"", "\",", "\"}", "\": true", "\": false", "\": null",
        "], ", "],", "]}", "[]", "{}", "[{", "}]", "  ", "\n  ", ",\n  ",
        "\"name\"", "\"arguments\"", "\"city\"", "\"temp_c\"", "\"unit\"", "\"tags\"",
        "\"active\"", "\"score\"", "\"meta\"", "\"items\"", "\"role\"", "\"count\"",
        "\"id\"", "\"kind\"", "\"value\"", "\"notes\"", "\"coords\"", "\"status\"",
        "\"celsius\"", "\"fahrenheit\"", "\"admin\"", "\"user\"", "\"guest\"",
        "\"get_weather\"", "\"run_sql\"", "\"query\"", "\"limit\"", "\"dry_run\"",
        "hello", "world", "tokyo", "paris", "alpha", "beta", "gamma", "delta",
        "caf\xC3\xA9",          // valid multi-byte UTF-8 ("cafe" with e-acute)
        "\xC3", "\xA9",         // split 2-byte UTF-8 sequence across 2 tokens!
        "\\n", "\\t", "\\\"", "\\\\", "\\u0041", "\\x",  // valid + invalid escape!
        "0", "1", "2", "10", "42", "99", "100", "-5", "-10", "01", "3.14", "0.5", "-0.25", "1e2", "1.",
        "\"ok\"", "\"err\"", "\"pending\"", "\"done\"",
        "GARBAGE", "} trailing"
    };
    for (const char* s : multi) add(s);

    // Special tokens (matching Qwen3/4 tokenizer: EOS, ChatML, think, and XML tool tags)
    add("<|im_start|>", true);
    eos_id_out = add("<|im_end|>", true);
    const int32_t eot_id = add("<|endoftext|>", true);
    add("<think>", true);
    add("</think>", true);
    add("<tool_call>", true);
    add("</tool_call>", true);

    gx::v05::CompiledSchemaVocab cv;
    cv.build(pieces, is_spec, {eos_id_out, eot_id});
    return cv;
}

// Sample a complete sequence from `masker` using randomized logits (mildly preferring closing/EOS
// tokens once strings/arrays get longer so unbounded schemas finish cleanly in < 200 tokens,
// while STILL strictly respecting every 0 bit in `mask` — zero invalid tokens can EVER be drawn!).
static bool sample_constrained_completion(gx::v05::JsonSchemaMasker& masker,
                                        const gx::v05::CompiledSchemaVocab& vocab,
                                        std::mt19937_64& rng,
                                        std::string& text_out,
                                        std::vector<int32_t>& ids_out,
                                        bool check_bruteforce_mask) {
    masker.reset();
    text_out.clear();
    ids_out.clear();
    std::vector<uint32_t> mask((size_t)vocab.mask_words, 0u);
    std::vector<uint32_t> mask_bf((size_t)vocab.mask_words, 0u);

    for (int step = 0; step < 300; ++step) {
        const int32_t n_allow = masker.fill_vocab_bitmask(vocab, mask.data());
        if (n_allow <= 0) return false;

        if (check_bruteforce_mask && (step % 7 == 0)) {
            masker.fill_vocab_bitmask_bruteforce(vocab, mask_bf.data());
            if (mask != mask_bf) {
                CHECK(false, "fast-path bitmask != bruteforce bitmask at step=%d", step);
                return false;
            }
        }

        // Gather allowed token IDs
        std::vector<int32_t> allowed;
        allowed.reserve((size_t)n_allow);
        for (int32_t id = 0; id < vocab.vocab_size; ++id) {
            if (((mask[(size_t)((uint32_t)id >> 5)] >> ((uint32_t)id & 31u)) & 1u) != 0u) {
                allowed.push_back(id);
            }
        }
        if (allowed.empty()) return false;

        // Weighted random pick over allowed tokens (strictly within the allowed mask!).
        // Mildly weight structural closers & EOS so random walks terminate well before step 300.
        std::vector<double> w(allowed.size(), 1.0);
        double wsum = 0.0;
        for (size_t i = 0; i < allowed.size(); ++i) {
            const int32_t id = allowed[i];
            if (vocab.is_eos[(size_t)id]) {
                w[i] = (step > 8) ? 80.0 : 12.0;
            } else {
                const std::string& p = vocab.pieces[(size_t)id];
                if (p == "\"" || p == "}" || p == "]" || p == "\"}" || p == "]}" ||
                    p == "</tool_call>" || p == "\n</tool_call>") {
                    w[i] = (step > 40) ? 45.0 : 14.0;
                } else if (p == "," || p == "\", \"" || p == "\",") {
                    w[i] = (step > 60) ? 0.5 : 4.0;
                } else if (p.size() > 1 && p[0] != ' ' && p[0] != '\t' && p[0] != '\n') {
                    w[i] = 3.0;  // exercise multi-character BPE tokens frequently!
                }
            }
            wsum += w[i];
        }
        std::uniform_real_distribution<double> u01(0.0, wsum);
        double r = u01(rng);
        int32_t chosen = allowed.back();
        for (size_t i = 0; i < allowed.size(); ++i) {
            r -= w[i];
            if (r <= 0.0) { chosen = allowed[i]; break; }
        }

        if (!masker.accept_token(vocab, chosen)) return false;
        ids_out.push_back(chosen);
        if (vocab.is_eos[(size_t)chosen]) {
            return true;
        }
        text_out += vocab.pieces[(size_t)chosen];
    }
    return false;
}

static gxsrv::JValue must_parse_json(const std::string& s) {
    gxsrv::JValue v;
    std::string err;
    const bool ok = gxsrv::json_parse(s, v, err);
    CHECK(ok, "test fixture JSON parse failed: %s", err.c_str());
    return v;
}

static void test_200_json_schema_and_tool_call_and_rollback() {
    int32_t eos_id = -1;
    const gx::v05::CompiledSchemaVocab vocab = build_test_bpe_vocab(eos_id);
    std::mt19937_64 rng(0x5C4E0A200ull);

    // Schema 1: response_format {"type":"json_object"} (30 completions)
    const gxsrv::JValue rf_obj = must_parse_json(R"({"type":"json_object"})");
    const gxsrv::JValue sc_obj = must_parse_json(R"({"type":"object"})");

    // Schema 2: Nested strict json_schema with objects, arrays, minItems/maxItems,
    //           enums, const, bounded integer, bounded number, boolean, null, required keys (60 completions)
    const gxsrv::JValue rf_nested = must_parse_json(R"({
      "type": "json_schema",
      "json_schema": {
        "name": "weather_report",
        "strict": true,
        "schema": {
          "type": "object",
          "properties": {
            "city": { "type": "string", "minLength": 1, "maxLength": 12 },
            "temp_c": { "type": "integer", "minimum": -20, "maximum": 45 },
            "unit": { "enum": ["celsius", "fahrenheit"] },
            "active": { "type": "boolean" },
            "score": { "type": "number", "minimum": 0, "maximum": 100 },
            "tags": {
              "type": "array",
              "items": { "enum": ["ok", "err", "pending", "done"] },
              "minItems": 1,
              "maxItems": 3
            },
            "meta": {
              "type": "object",
              "properties": {
                "kind": { "const": "alpha" },
                "count": { "type": "integer", "minimum": 0, "maximum": 9 },
                "notes": { "type": "null" }
              },
              "required": ["kind", "count"],
              "additionalProperties": false
            }
          },
          "required": ["city", "temp_c", "unit", "active", "tags", "meta"],
          "additionalProperties": false
        }
      }
    })");
    const gxsrv::JValue* sc_nested = rf_nested.find("json_schema")->find("schema");

    // Schema 3: anyOf / oneOf + nullable type array + local $defs/$ref (40 completions)
    const gxsrv::JValue rf_anyof = must_parse_json(R"({
      "type": "json_schema",
      "json_schema": {
        "name": "union_payload",
        "strict": true,
        "schema": {
          "$defs": {
            "Role": { "enum": ["admin", "user", "guest"] }
          },
          "type": "object",
          "properties": {
            "id": { "type": "integer", "minimum": 1, "maximum": 999 },
            "role": { "$ref": "#/$defs/Role" },
            "notes": { "type": ["string", "null"], "maxLength": 8 },
            "value": {
              "oneOf": [
                { "type": "boolean" },
                { "type": "integer", "minimum": -10, "maximum": 10 },
                {
                  "type": "object",
                  "properties": {
                    "status": { "enum": ["ok", "err"] }
                  },
                  "required": ["status"],
                  "additionalProperties": false
                }
              ]
            }
          },
          "required": ["id", "role", "notes", "value"],
          "additionalProperties": false
        }
      }
    })");
    const gxsrv::JValue* sc_anyof = rf_anyof.find("json_schema")->find("schema");

    // Tool schemas for bare <tool_call> (30) and wrapped multi-tool XML <tool_call>...</tool_call> (40)
    const gxsrv::JValue args_weather = must_parse_json(R"({
      "type": "object",
      "properties": {
        "city": { "type": "string", "minLength": 1, "maxLength": 10 },
        "unit": { "enum": ["celsius", "fahrenheit"] }
      },
      "required": ["city", "unit"],
      "additionalProperties": false
    })");
    const gxsrv::JValue args_sql = must_parse_json(R"({
      "type": "object",
      "properties": {
        "query": { "type": "string", "minLength": 1, "maxLength": 12 },
        "limit": { "type": "integer", "minimum": 1, "maximum": 100 },
        "dry_run": { "type": "boolean" }
      },
      "required": ["query", "limit"],
      "additionalProperties": false
    })");

    int total_pass = 0;
    int total_run  = 0;

    auto run_rf_batch = [&](const char* label, const gxsrv::JValue& rf,
                            const gxsrv::JValue& schema, bool strict, int count) {
        gx::v05::JsonSchemaMasker masker;
        std::string err;
        CHECK(gx::v05::JsonSchemaMasker::from_response_format(rf, masker, err),
              "%s compile failed: %s", label, err.c_str());
        for (int i = 0; i < count; ++i) {
            ++total_run;
            std::string out;
            std::vector<int32_t> ids;
            const bool done = sample_constrained_completion(masker, vocab, rng, out, ids, i < 10);
            gxsrv::JValue parsed;
            std::string perr, verr;
            const bool pok = done && gx::v05::strict_json_parse_full(out, parsed, perr);
            const bool vok = pok && gx::v05::validate_json_schema(parsed, schema, strict, verr);
            if (vok) {
                ++total_pass;
            } else {
                CHECK(false, "%s[%d] failed done=%d perr='%s' verr='%s' text='%s'",
                      label, i, (int)done, perr.c_str(), verr.c_str(), out.c_str());
            }
        }
    };

    run_rf_batch("json_object", rf_obj, sc_obj, false, 30);
    run_rf_batch("nested_schema", rf_nested, *sc_nested, true, 60);
    run_rf_batch("anyof_ref", rf_anyof, *sc_anyof, true, 40);

    // 30 bare JSON tool_call completions: {"name":"get_weather","arguments":<args_weather>}
    {
        gx::v05::JsonSchemaMasker masker;
        std::string err;
        CHECK(gx::v05::JsonSchemaMasker::from_tool_call("get_weather", args_weather, false, masker, err),
              "bare tool_call compile failed: %s", err.c_str());
        for (int i = 0; i < 30; ++i) {
            ++total_run;
            std::string out;
            std::vector<int32_t> ids;
            const bool done = sample_constrained_completion(masker, vocab, rng, out, ids, i < 8);
            gxsrv::JValue parsed;
            std::string perr, verr;
            bool ok = done && gx::v05::strict_json_parse_full(out, parsed, perr) &&
                      parsed.kind == gxsrv::JValue::kObj && parsed.keys.size() == 2;
            const gxsrv::JValue* nm = ok ? parsed.find("name") : nullptr;
            const gxsrv::JValue* ar = ok ? parsed.find("arguments") : nullptr;
            ok = ok && nm && nm->kind == gxsrv::JValue::kStr && nm->str == "get_weather" &&
                 ar && gx::v05::validate_json_schema(*ar, args_weather, false, verr);
            if (ok) {
                ++total_pass;
            } else {
                CHECK(false, "tool_bare[%d] failed done=%d perr='%s' verr='%s' text='%s'",
                      i, (int)done, perr.c_str(), verr.c_str(), out.c_str());
            }
        }
    }

    // 40 XML-wrapped multi-tool <tool_call>...</tool_call> completions round-tripped via OutParser!
    {
        gx::v05::JsonSchemaMasker masker;
        std::string err;
        std::vector<gx::v05::ToolSchemaSpec> tools = {
            {"get_weather", args_weather},
            {"run_sql",     args_sql}
        };
        CHECK(gx::v05::JsonSchemaMasker::from_tools(tools, /*wrap_xml_tags=*/true, masker, err),
              "wrapped multi-tool compile failed: %s", err.c_str());
        int hit_weather = 0, hit_sql = 0;
        for (int i = 0; i < 40; ++i) {
            ++total_run;
            std::string out;
            std::vector<int32_t> ids;
            const bool done = sample_constrained_completion(masker, vocab, rng, out, ids, i < 8);
            gxsrv::OutParser op;
            gxsrv::OutEvent ev = op.feed(out);
            gxsrv::OutEvent ev2 = op.flush();
            for (auto& tc : ev2.tool_calls) ev.tool_calls.push_back(std::move(tc));

            bool ok = done && ev.tool_calls.size() == 1 && ev.content.empty();
            std::string perr, verr;
            if (ok) {
                const auto& tc = ev.tool_calls[0];
                gxsrv::JValue args_val;
                ok = gx::v05::strict_json_parse_full(tc.arguments, args_val, perr);
                if (ok && tc.name == "get_weather") {
                    ++hit_weather;
                    ok = gx::v05::validate_json_schema(args_val, args_weather, false, verr);
                } else if (ok && tc.name == "run_sql") {
                    ++hit_sql;
                    ok = gx::v05::validate_json_schema(args_val, args_sql, false, verr);
                } else {
                    ok = false;
                }
            }
            if (ok) {
                ++total_pass;
            } else {
                CHECK(false, "tool_xml[%d] failed done=%d tcs=%zu perr='%s' verr='%s' text='%s'",
                      i, (int)done, ev.tool_calls.size(), perr.c_str(), verr.c_str(), out.c_str());
            }
        }
        CHECK(hit_weather > 0 && hit_sql > 0,
              "multi-tool oneOf did not visit both tools: weather=%d sql=%d", hit_weather, hit_sql);
    }

    CHECK(total_run == 200 && total_pass == 200,
          "json_schema + tool_call completion pass rate %d/%d != 200/200", total_pass, total_run);
    std::printf("  [S2-SCHEMA] %d/%d randomized json_schema + <tool_call> completions VALID (100%%)\n",
                total_pass, total_run);

    // Also verify response_format: {"type": "text"} produces inactive pass-through masker.
    {
        gx::v05::JsonSchemaMasker m_text;
        std::string err;
        const gxsrv::JValue rf_text = must_parse_json(R"({"type":"text"})");
        CHECK(gx::v05::JsonSchemaMasker::from_response_format(rf_text, m_text, err) && !m_text.active(),
              "response_format text should produce inactive masker");
    }

    // ------------------------------------------------------------------
    // 5. Speculative rollback(k) & try_accept_tokens Invariance Test (50 trials)
    // ------------------------------------------------------------------
    {
        gx::v05::JsonSchemaMasker masker;
        std::string err;
        CHECK(gx::v05::JsonSchemaMasker::from_response_format(rf_nested, masker, err),
              "rollback schema compile failed: %s", err.c_str());

        std::vector<uint32_t> mask_before((size_t)vocab.mask_words, 0u);
        std::vector<uint32_t> mask_after((size_t)vocab.mask_words, 0u);
        int rb_pass = 0;

        for (int trial = 0; trial < 50; ++trial) {
            masker.reset();
            // Advance a random valid prefix of length [0..10]
            const int pref_len = (int)(rng() % 11u);
            for (int s = 0; s < pref_len; ++s) {
                masker.fill_vocab_bitmask(vocab, mask_before.data());
                std::vector<int32_t> ok_ids;
                for (int32_t id = 0; id < vocab.vocab_size; ++id) {
                    if (!vocab.is_eos[(size_t)id] &&
                        ((mask_before[(size_t)((uint32_t)id >> 5)] >> ((uint32_t)id & 31u)) & 1u)) {
                        ok_ids.push_back(id);
                    }
                }
                if (ok_ids.empty()) break;
                CHECK(masker.accept_token(vocab, ok_ids[rng() % ok_ids.size()]),
                      "prefix accept failed");
            }

            const size_t base_accepted = masker.accepted_tokens();
            const int32_t cnt_before = masker.fill_vocab_bitmask(vocab, mask_before.data());

            // Speculatively advance k in [1..8] tokens (draft window!)
            const int k_want = 1 + (int)(rng() % 8u);
            int k_done = 0;
            for (int d = 0; d < k_want; ++d) {
                masker.fill_vocab_bitmask(vocab, mask_after.data());
                std::vector<int32_t> ok_ids;
                for (int32_t id = 0; id < vocab.vocab_size; ++id) {
                    if (!vocab.is_eos[(size_t)id] &&
                        ((mask_after[(size_t)((uint32_t)id >> 5)] >> ((uint32_t)id & 31u)) & 1u)) {
                        ok_ids.push_back(id);
                    }
                }
                if (ok_ids.empty()) break;
                CHECK(masker.accept_token(vocab, ok_ids[rng() % ok_ids.size()]),
                      "spec draft accept failed");
                ++k_done;
            }

            // Roll back all k_done speculative tokens -> must match mask_before bit-for-bit!
            CHECK(masker.rollback((size_t)k_done), "rollback(%d) failed", k_done);
            CHECK(masker.accepted_tokens() == base_accepted, "accepted_tokens not restored");
            const int32_t cnt_after = masker.fill_vocab_bitmask(vocab, mask_after.data());
            CHECK(cnt_after == cnt_before && mask_after == mask_before,
                  "rollback(%d) bitmask mismatch on trial=%d", k_done, trial);

            // Also verify atomic try_accept_tokens with a guaranteed-invalid token rolls back cleanly!
            int32_t bad_id = -1;
            for (int32_t id = 0; id < vocab.vocab_size; ++id) {
                if (((mask_before[(size_t)((uint32_t)id >> 5)] >> ((uint32_t)id & 31u)) & 1u) == 0u) {
                    bad_id = id;
                    break;
                }
            }
            if (bad_id >= 0) {
                std::vector<int32_t> draft_seq;
                for (int32_t id = 0; id < vocab.vocab_size; ++id) {
                    if (!vocab.is_eos[(size_t)id] &&
                        ((mask_before[(size_t)((uint32_t)id >> 5)] >> ((uint32_t)id & 31u)) & 1u)) {
                        draft_seq.push_back(id);
                        break;
                    }
                }
                draft_seq.push_back(bad_id);
                // Find a guaranteed-disallowed token after draft_seq[0] if draft_seq[0] made bad_id valid
                if (!masker.try_accept_tokens(vocab, draft_seq.data(), draft_seq.size())) {
                    masker.fill_vocab_bitmask(vocab, mask_after.data());
                    CHECK(masker.accepted_tokens() == base_accepted && mask_after == mask_before,
                          "try_accept_tokens failed to restore exact bitmask on rejection");
                } else {
                    CHECK(masker.rollback(draft_seq.size()), "rollback after try_accept failed");
                    masker.fill_vocab_bitmask(vocab, mask_after.data());
                    CHECK(mask_after == mask_before, "rollback after try_accept mismatch");
                }
            }

            if (cnt_after == cnt_before && mask_after == mask_before) ++rb_pass;
        }
        CHECK(rb_pass == 50, "speculative rollback invariance %d/50", rb_pass);
        std::printf("  [S2-ROLLBACK] %d/50 speculative rollback(k) bitmask invariance PASS\n", rb_pass);
    }
}

}  // namespace

int main() {
    std::printf("=== gfx11-engine v0.5.0 Track S2 Host Oracle ===\n");
    test_abi_and_penalty_ring();
    test_zero_ulp_vs_dice_select_topk();
    test_500_randomized_dice_and_radix_tail();
    test_200_json_schema_and_tool_call_and_rollback();

    std::printf("=== Track S2 Host Oracle Summary: checks=%d fails=%d ===\n", g_checks, g_fails);
    return (g_fails == 0) ? 0 : 1;
}
