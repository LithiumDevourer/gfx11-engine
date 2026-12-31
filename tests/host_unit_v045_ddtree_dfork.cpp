// tests/host_unit_v045_ddtree_dfork.cpp — Offline Host Unit Oracle for gfx11-engine v0.4.5 Stage T1
//
// Verifies:
//   1. Exact TP=2 & TP=1 shard LSE merge vs full-vocab double reference (extreme scales & edge cases)
//   2. DForkTree §5.5 anti-overconfidence fix (full-LSE tail-mass retention vs naive top-16 renorm)
//   3. 1,000 random trees (500 pure-unary + 500 pairwise bilinear+PMI) proving 64-entry stack max-heap
//      matches independent brute-force prefix-closed DP enumeration 100% (1000/1000 exact optimal)
//   4. 500 random 2-spine caterpillar trees (B in {4,8,12,16,24,32}, pos0%4 in {0..3}) proving
//      <=2 spines, par[u]<u, exact anc_mask, anc_slot, blk_node, & live (s0,s1) state-machine trace
//   5. SAM prefix grafting (sam_n in 3..8, mlen >= 6) + slack-lane DDTree fork expansion
//   6. 5,000 steps greedy + 5,000 steps filtered 23-bit DICE (T=1.0, top_p=0.95, top_k=20) tree walk
//      proving DIFF == 0/5000 each against sequential T=1 DICE oracle
//   7. Zero heap allocations (global operator new counter == 0) inside build_ddtree_host & PMI hot path
//   8. AVX-512 vs scalar ddtree_bilinear_bf16 parity (0 bit diffs) + quantized codebook callback
//   9. SessionPmiTable O(1) reset / 512-tok gate / spine vs fork weights & QFN kMaxT VRAM helper
//
// Compile & run:
//   g++ -O3 -std=c++20 -march=x86-64-v3 -Wall -Wextra -Werror -Isrc tests/host_unit_v045_ddtree_dfork.cpp -o /tmp/test_v045_t1 && /tmp/test_v045_t1

#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <new>
#include <random>
#include <vector>

#include "mtp/df2_ddtree_v045.hpp"

// ============================================================================
// Global Allocation Counter (Proves 0 Heap Allocations Inside Hot Path)
// ============================================================================
static std::atomic<bool>     g_count_allocs{false};
static std::atomic<uint64_t> g_alloc_calls{0ull};

__attribute__((noinline))
void* operator new(std::size_t sz) {
    if (g_count_allocs.load(std::memory_order_relaxed)) {
        g_alloc_calls.fetch_add(1ull, std::memory_order_relaxed);
    }
    void* p = std::malloc(sz ? sz : 1u);
    if (!p) throw std::bad_alloc();
    return p;
}

__attribute__((noinline))
void* operator new[](std::size_t sz) {
    if (g_count_allocs.load(std::memory_order_relaxed)) {
        g_alloc_calls.fetch_add(1ull, std::memory_order_relaxed);
    }
    void* p = std::malloc(sz ? sz : 1u);
    if (!p) throw std::bad_alloc();
    return p;
}

__attribute__((noinline))
void operator delete(void* p) noexcept { std::free(p); }
__attribute__((noinline))
void operator delete[](void* p) noexcept { std::free(p); }
__attribute__((noinline))
void operator delete(void* p, std::size_t) noexcept { ::operator delete(p); }
__attribute__((noinline))
void operator delete[](void* p, std::size_t) noexcept { ::operator delete[](p); }

namespace {

using namespace gx::v045;

static int g_fails = 0;

#define CHECK(cond, fmt, ...)                                                                \
    do {                                                                                     \
        if (!(cond)) {                                                                       \
            std::fprintf(stderr, "FAIL [%s:%d]: " fmt "\n", __FILE__, __LINE__, ##__VA_ARGS__); \
            ++g_fails;                                                                       \
        }                                                                                    \
    } while (0)

static inline uint16_t f32_to_bf16_rn(float f) noexcept {
    uint32_t u = 0u;
    std::memcpy(&u, &f, 4);
    const uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return static_cast<uint16_t>(u >> 16);
}

static inline uint32_t f32_bits(float f) noexcept {
    uint32_t u = 0u;
    std::memcpy(&u, &f, 4);
    return u;
}

// Simulates GPU k_df2_topk16_s1 + k_df2_topk16_s2 online LSE reduction on one shard.
static void sim_gpu_shard_lse(const float* logits, int rows_v, int nblk,
                              float& out_m, float& out_s) {
    auto merge_f32 = [](float& ma, float& sa, float mb, float sb) {
        if (sb <= 0.0f) return;
        if (sa <= 0.0f) { ma = mb; sa = sb; return; }
        if (mb > ma) {
            sa = sa * std::exp(ma - mb) + sb;
            ma = mb;
        } else {
            sa = sa + sb * std::exp(mb - ma);
        }
    };
    const int span = (rows_v + nblk - 1) / nblk;
    float rm = -INFINITY;
    float rs = 0.0f;
    for (int bi = 0; bi < nblk; ++bi) {
        const int i0 = bi * span;
        const int i1 = std::min(i0 + span, rows_v);
        float bm = -INFINITY;
        float bs = 0.0f;
        for (int i = i0; i < i1; ++i) {
            const float v = logits[i];
            if (v > -INFINITY) {
                if (bs <= 0.0f) { bm = v; bs = 1.0f; }
                else if (v > bm) { bs = bs * std::exp(bm - v) + 1.0f; bm = v; }
                else { bs += std::exp(v - bm); }
            }
        }
        merge_f32(rm, rs, bm, bs);
    }
    out_m = rm;
    out_s = rs;
}

static double ref_full_lse_f64(const float* logits, int V) {
    double mx = -1e300;
    bool any = false;
    for (int i = 0; i < V; ++i) {
        if (logits[i] > -INFINITY) {
            const double v = static_cast<double>(logits[i]);
            if (!any || v > mx) { mx = v; any = true; }
        }
    }
    if (!any) return -static_cast<double>(INFINITY);
    double sum = 0.0;
    for (int i = 0; i < V; ++i) {
        if (logits[i] > -INFINITY) sum += std::exp(static_cast<double>(logits[i]) - mx);
    }
    return mx + std::log(sum);
}

// ============================================================================
// Test 1: Exact TP=2 & TP=1 Shard LSE Merge
// ============================================================================
static void test_shard_lse_merge() {
    std::mt19937 rng(20260451u);

    // 1a. Extreme scales & analytical edge cases.
    {
        // TP=1 (s1 == 0)
        const double l1 = merge_shard_lse(12.5f, 3.0f, -INFINITY, 0.0f);
        CHECK(std::abs(l1 - (12.5 + std::log(3.0))) < 1e-12, "TP=1 merge mismatch: %.12f", l1);

        // Empty shard 0
        const double l2 = merge_shard_lse(-INFINITY, 0.0f, -42.0f, 7.5f);
        CHECK(std::abs(l2 - (-42.0 + std::log(7.5))) < 1e-12, "Empty s0 mismatch: %.12f", l2);

        // Both empty
        const double l3 = merge_shard_lse(-INFINITY, 0.0f, -INFINITY, 0.0f);
        CHECK(std::isinf(l3) && l3 < 0.0, "Both-empty must be -inf");

        // Extreme positive scale (+500)
        const double l4 = merge_shard_lse(500.0f, 2.0f, 500.0f, 6.0f);
        CHECK(std::abs(l4 - (500.0 + std::log(8.0))) < 1e-12, "+500 merge mismatch: %.12f", l4);

        // Extreme negative scale (-500)
        const double l5 = merge_shard_lse(-500.0f, 4.0f, -501.0f, 4.0f);
        const double ref5 = -500.0 + std::log(4.0 + 4.0 * std::exp(-1.0));
        CHECK(std::abs(l5 - ref5) < 1e-12, "-500 merge mismatch: %.12f vs %.12f", l5, ref5);

        // Huge separation (+300 vs -300): smaller shard contributes exact 0 without NaN
        const double l6 = merge_shard_lse(300.0f, 1.5f, -300.0f, 1e6f);
        CHECK(std::abs(l6 - (300.0 + std::log(1.5))) < 1e-12, "+300/-300 mismatch: %.12f", l6);

        // Pair helper
        const float p0[2] = {10.0f, 2.0f};
        const float p1[2] = {11.0f, 3.0f};
        const double lp = merge_shard_lse_pair(p0, p1);
        const double refp = 11.0 + std::log(3.0 + 2.0 * std::exp(-1.0));
        CHECK(std::abs(lp - refp) < 1e-12, "merge_shard_lse_pair mismatch");
        CHECK(std::abs(merge_shard_lse_pair(p0, nullptr) - (10.0 + std::log(2.0))) < 1e-12,
              "merge_shard_lse_pair TP=1 mismatch");
    }

    // 1b. Realistic full-vocab 248,320 split into TP=2 (124,160 + 124,160) & TP=1 across 12 regimes.
    const int V = 248320;
    const int H = V / 2;
    std::vector<float> logits(static_cast<size_t>(V));
    const float shifts[4] = {0.0f, 120.0f, -120.0f, 40.0f};
    const float scales[3] = {1.0f, 5.0f, 0.1f};
    for (int si = 0; si < 4; ++si) {
        for (int ki = 0; ki < 3; ++ki) {
            std::normal_distribution<float> nd(shifts[si], scales[ki]);
            for (int i = 0; i < V; ++i) logits[static_cast<size_t>(i)] = nd(rng);
            // Inject a few -INFINITY masked entries and a sharp peak in shard 1.
            logits[17] = -INFINITY;
            logits[static_cast<size_t>(H + 99)] = shifts[si] + 12.0f * scales[ki];
            const double ref = ref_full_lse_f64(logits.data(), V);

            float m0 = 0.0f, s0 = 0.0f, m1 = 0.0f, s1 = 0.0f;
            sim_gpu_shard_lse(logits.data(), H, 64, m0, s0);
            sim_gpu_shard_lse(logits.data() + H, H, 64, m1, s1);
            const double got_tp2 = merge_shard_lse(m0, s0, m1, s1);
            CHECK(std::abs(got_tp2 - ref) < 1e-4,
                  "TP=2 248K LSE diff=%.6g (got=%.6f ref=%.6f)", std::abs(got_tp2 - ref), got_tp2, ref);

            float mt1 = 0.0f, st1 = 0.0f;
            sim_gpu_shard_lse(logits.data(), V, 64, mt1, st1);
            const double got_tp1 = merge_shard_lse(mt1, st1);
            CHECK(std::abs(got_tp1 - ref) < 1e-4,
                  "TP=1 248K LSE diff=%.6g (got=%.6f ref=%.6f)", std::abs(got_tp1 - ref), got_tp1, ref);
        }
    }
    std::printf("[PASS] Test 1: TP=2 & TP=1 shard LSE merge (extreme scales + 12x 248K regimes)\n");
}

// ============================================================================
// Test 2: DForkTree §5.5 Anti-Overconfidence Test
// ============================================================================
static void test_dforktree_anti_overconfidence() {
    // Construct a 2-depth scenario:
    //   Depth 1 (high confidence): top-2 tokens hold p0=0.50, p1=0.40, remaining 14 hold 0.05 (rho=0.05).
    //   Depth 2 (diffuse / low confidence): top-16 hold only Q_topK = 0.04 total (rho = 0.96 tail mass!),
    //   with rank-0 having p=0.005 and bilinear delta boosting one candidate by +2.0.
    // Under naive top-16 renormalization (row_lse = LSE(top16) -> rho = 0), depth 2 appears to have
    // conditional prob ~0.5+, making (d1=rank0, d2=boosted) score ~0.50*0.5+ = 0.25..0.45 and
    // potentially beating shallow depth-1 siblings (or severely over-weighting deep forks).
    // Under exact full-LSE tail-mass retention, depth 2 stays suppressed (p < 0.03), so shallow
    // depth-1 sibling (p=0.40) beats depth-2 forks decisively!
    float u_d1[16], u_d2[16], delta_d2[16];
    int32_t c_d1[16], c_d2[16];
    for (int j = 0; j < 16; ++j) {
        c_d1[j] = 100 + j;
        c_d2[j] = 200 + j;
        delta_d2[j] = 0.0f;
    }
    // Depth 1: exact log_q with lse = 0.0
    u_d1[0] = std::log(0.50f);
    u_d1[1] = std::log(0.40f);
    for (int j = 2; j < 16; ++j) u_d1[j] = std::log(0.05f / 14.0f);
    const double lse_d1_full = 0.0;

    // Depth 2: each of top-16 has q = 0.04 / 16 = 0.0025 (total Q_topK = 0.04, rho = 0.96)
    for (int j = 0; j < 16; ++j) u_d2[j] = std::log(0.0025f);
    delta_d2[3] = 2.0f; // strong bilinear boost on one candidate at low-confidence depth 2
    const double lse_d2_full = 0.0;
    const double lse_d2_naive_top16 = std::log(0.04); // naive top-16 renorm!

    float lp_d1[16], lp_d2_full[16], lp_d2_naive[16];
    compute_fork_calibrated_edge_logp(u_d1, lse_d1_full, nullptr, nullptr, 16, 0.5f, lp_d1);
    compute_fork_calibrated_edge_logp(u_d2, lse_d2_full, delta_d2, nullptr, 16, 0.5f, lp_d2_full);
    compute_fork_calibrated_edge_logp(u_d2, lse_d2_naive_top16, delta_d2, nullptr, 16, 0.5f, lp_d2_naive);

    // Check monotonicity & probability conservation on both.
    double sum_full = 0.0, sum_naive = 0.0;
    for (int j = 0; j < 16; ++j) {
        CHECK(lp_d1[j] <= 0.0f, "d1 edge_logp > 0");
        CHECK(lp_d2_full[j] <= 0.0f, "d2 full edge_logp > 0");
        CHECK(lp_d2_naive[j] <= 0.0f, "d2 naive edge_logp > 0");
        CHECK(std::abs(lp_d1[j] - u_d1[j]) < 1e-6f, "b==0 must reduce identically to log_q");
        sum_full += std::exp(static_cast<double>(lp_d2_full[j]));
        sum_naive += std::exp(static_cast<double>(lp_d2_naive[j]));
    }
    CHECK(sum_full < 0.08, "full-LSE tail mass must keep sum(exp(edge_logp)) small, got %.4f", sum_full);
    CHECK(std::abs(sum_naive - 1.0) < 1e-5, "naive renorm sums to 1.0, got %.4f", sum_naive);

    // Compare cumulative score of (d1=0 -> d2=3) vs shallow sibling (d1=1):
    const float sc_shallow_sib = lp_d1[1];                 // log(0.40) = -0.916
    const float sc_deep_full   = lp_d1[0] + lp_d2_full[3]; // ~ log(0.50 * 0.0067) = -5.69
    const float sc_deep_naive  = lp_d1[0] + lp_d2_naive[3];// ~ log(0.50 * 0.145)  = -2.62
    CHECK(sc_deep_full < sc_deep_naive - 2.5f,
          "full-LSE must strongly suppress low-confidence fork (full=%.3f vs naive=%.3f)",
          sc_deep_full, sc_deep_naive);
    CHECK(sc_shallow_sib > sc_deep_full + 4.0f,
          "shallow sibling must dominate low-confidence deep fork");

    // Verify end-to-end tree builder: with B=3 (root + 2 draft nodes), a sharper naive renorm
    // (say top-1 at depth 2 with Q_topK = 0.04, q0 = 0.039 -> naive p = 0.975!) WOULD pick
    // depth-2 child (0.50 * 0.975 = 0.4875 > 0.40) whereas full-LSE picks shallow sibling (0.40 > 0.0195)!
    float u16[2 * 16];
    int32_t c16[2 * 16];
    for (int j = 0; j < 16; ++j) {
        u16[0 * 16 + j] = u_d1[j];
        c16[0 * 16 + j] = c_d1[j];
        u16[1 * 16 + j] = (j == 0) ? std::log(0.039f) : std::log(0.001f / 15.0f);
        c16[1 * 16 + j] = c_d2[j];
    }
    const double lse_full[2] = {0.0, 0.0};
    const double lse_naive[2] = {std::log(0.95), std::log(0.04)};

    DDTreeCfg cfg{};
    cfg.budget_B = 3;
    cfg.max_spines = 2;
    cfg.lambda_sel = 0.0f;
    cfg.enable_pmi = false;

    DDTreeInput in_full{};
    in_full.anchor = 1;
    in_full.pos0 = 10;
    in_full.n_draft = 2;
    in_full.top_k = 16;
    in_full.unary16 = u16;
    in_full.cand16 = c16;
    in_full.row_lse = lse_full;

    DDTreeInput in_naive = in_full;
    in_naive.row_lse = lse_naive;

    DynTreeMeta m_full{}, m_naive{};
    CHECK(build_ddtree_host(in_full, cfg, m_full), "build full-LSE failed");
    CHECK(build_ddtree_host(in_naive, cfg, m_naive), "build naive failed");
    CHECK(m_full.max_depth == 1, "full-LSE must pick both depth-1 siblings (max_depth=%d)", m_full.max_depth);
    CHECK(m_naive.max_depth == 2, "naive top-16 renorm overconfidently goes to depth 2 (max_depth=%d)", m_naive.max_depth);

    std::printf("[PASS] Test 2: DForkTree §5.5 anti-overconfidence (full_d=%d vs naive_d=%d, sum_full=%.4f)\n",
                m_full.max_depth, m_naive.max_depth, sum_full);
}

// ============================================================================
// Test 3: 1,000 Random Trees — Stack Max-Heap vs Independent Brute-Force Prefix-Closed DP
// ============================================================================
// Computes the EXACT global maximum of sum_{u in T \ {0}} exp(sigma(u)) over ALL prefix-closed
// trees of size <= B using independent bottom-up tree-knapsack DP over the complete K^L tree.
struct FullNode {
    int32_t tok;
    int     depth;
    double  sigma;
    std::vector<int> children;
};

static double brute_force_optimal_prefix_tree(const DDTreeInput& in, const DDTreeCfg& cfg, int B_lim) {
    std::vector<FullNode> nodes;
    nodes.push_back(FullNode{in.anchor, 0, 0.0, {}});

    // Expand complete K^L tree via BFS.
    for (size_t idx = 0; idx < nodes.size(); ++idx) {
        const int d = nodes[idx].depth;
        if (d >= in.n_draft) continue;
        // Track parent & spine status for exact edge scoring parity.
        // Note: reconstruct parent_tok & grand_tok via a parallel parent array below.
        break;
    }
    // Clean recursive expansion tracking (grand_tok, parent_tok, on_spine).
    nodes.clear();
    auto build_rec = [&](auto&& self, int32_t grand, int32_t tok, int d, double sigma, bool on_spine) -> int {
        const int me = static_cast<int>(nodes.size());
        nodes.push_back(FullNode{tok, d, sigma, {}});
        if (d >= in.n_draft) return me;
        int32_t ctok[kMaxTopK];
        float clp[kMaxTopK];
        const int cnt = gx::v045::detail::expand_parent_children(
            in, cfg, d, grand, tok, on_spine, -1, ctok, clp, nullptr);
        for (int j = 0; j < cnt; ++j) {
            const int ch = self(self, tok, ctok[j], d + 1,
                                sigma + static_cast<double>(clp[j]),
                                on_spine && (j == 0));
            nodes[static_cast<size_t>(me)].children.push_back(ch);
        }
        return me;
    };
    build_rec(build_rec, in.prev_anchor, in.anchor, 0, 0.0, true);

    const double kNegInf = -1e300;
    const int N = static_cast<int>(nodes.size());
    std::vector<std::vector<double>> dp(static_cast<size_t>(N),
                                        std::vector<double>(static_cast<size_t>(B_lim + 1), kNegInf));
    std::vector<int> sub_sz(static_cast<size_t>(N), 1);

    // Post-order DP (children always have index > parent in preorder build_rec!).
    for (int u = N - 1; u >= 0; --u) {
        auto& du = dp[static_cast<size_t>(u)];
        du[1] = (u == 0) ? 0.0 : std::exp(nodes[static_cast<size_t>(u)].sigma);
        int cur_sz = 1;
        for (int c : nodes[static_cast<size_t>(u)].children) {
            const auto& dc = dp[static_cast<size_t>(c)];
            const int cs = sub_sz[static_cast<size_t>(c)];
            const int nxt_sz = std::min(B_lim, cur_sz + cs);
            std::vector<double> ndp(static_cast<size_t>(nxt_sz + 1), kNegInf);
            for (int i = 1; i <= cur_sz; ++i) {
                if (du[static_cast<size_t>(i)] <= kNegInf * 0.5) continue;
                ndp[static_cast<size_t>(i)] = std::max(ndp[static_cast<size_t>(i)], du[static_cast<size_t>(i)]);
                const int jmax = std::min(cs, nxt_sz - i);
                for (int j = 1; j <= jmax; ++j) {
                    if (dc[static_cast<size_t>(j)] <= kNegInf * 0.5) continue;
                    const double cand = du[static_cast<size_t>(i)] + dc[static_cast<size_t>(j)];
                    if (cand > ndp[static_cast<size_t>(i + j)]) ndp[static_cast<size_t>(i + j)] = cand;
                }
            }
            for (int i = 1; i <= nxt_sz; ++i) du[static_cast<size_t>(i)] = ndp[static_cast<size_t>(i)];
            cur_sz = nxt_sz;
        }
        sub_sz[static_cast<size_t>(u)] = cur_sz;
    }

    double best = 0.0;
    for (int sz = 1; sz <= B_lim; ++sz) {
        if (dp[0][static_cast<size_t>(sz)] > best) best = dp[0][static_cast<size_t>(sz)];
    }
    return best;
}

static void test_1000_random_trees_optimality() {
    std::mt19937 rng(20260453u);
    std::normal_distribution<float> lg_dist(0.0f, 2.0f);
    std::uniform_real_distribution<float> tail_dist(0.0f, 3.0f);
    std::normal_distribution<float> cb_dist(0.0f, 0.25f);

    // Prepare a small BF16 codebook + populated SessionPmiTable (>= 512 tokens) for pairwise half.
    const int kVocab = 128;
    const int kRank = 32;
    std::vector<uint16_t> pred_cb(static_cast<size_t>(kVocab * kRank));
    std::vector<uint16_t> succ_cb(static_cast<size_t>(kVocab * kRank));
    for (size_t i = 0; i < pred_cb.size(); ++i) {
        pred_cb[i] = f32_to_bf16_rn(cb_dist(rng));
        succ_cb[i] = f32_to_bf16_rn(cb_dist(rng));
    }
    BilinearCodebook cb{};
    cb.pred_bf16 = pred_cb.data();
    cb.succ_bf16 = succ_cb.data();
    cb.vocab = kVocab;
    cb.rank = kRank;

    SessionPmiTable pmi;
    for (int i = 0; i < 640; ++i) {
        pmi.push(static_cast<int32_t>((i * 7 + (i % 5)) % kVocab));
    }

    int exact_matches = 0;
    for (int trial = 0; trial < 1000; ++trial) {
        const bool pairwise = (trial >= 500);
        const int L = 3 + (trial % 3);        // 3, 4, 5
        const int K = (L == 5) ? 3 : 4;       // 3^5=364, 4^4=341 -> fast exact DP
        const int B = 4 + (trial % 13);       // 4..16

        float u16[kMaxTreeDepth * kMaxTopK];
        int32_t c16[kMaxTreeDepth * kMaxTopK];
        double lse[kMaxTreeDepth];
        float hp[kMaxTreeDepth * 32];
        for (int i = 0; i < kMaxTreeDepth * kMaxTopK; ++i) { u16[i] = -1e30f; c16[i] = -1; }

        for (int d = 0; d < L; ++d) {
            double mx = -1e300;
            for (int j = 0; j < K; ++j) {
                const float v = lg_dist(rng);
                u16[d * 16 + j] = v;
                c16[d * 16 + j] = static_cast<int32_t>((d * 17 + j * 13 + trial) % kVocab);
                if (static_cast<double>(v) > mx) mx = static_cast<double>(v);
            }
            double sm = 0.0;
            for (int j = 0; j < K; ++j) sm += std::exp(static_cast<double>(u16[d * 16 + j]) - mx);
            // Add realistic tail mass outside top-K.
            lse[d] = mx + std::log(sm + static_cast<double>(tail_dist(rng)));
            for (int r = 0; r < kRank; ++r) hp[d * kRank + r] = cb_dist(rng);
        }

        DDTreeCfg cfg{};
        cfg.budget_B = B;
        cfg.max_spines = kMaxTreeNodes; // unrestricted exact DDTree optimality check
        cfg.lambda_sel = pairwise ? 0.50f : 0.0f;
        cfg.enable_pmi = pairwise;
        cfg.enable_sam_graft = false;
        cfg.canonicalize = true;

        DDTreeInput in{};
        in.anchor = static_cast<int32_t>(trial % kVocab);
        in.prev_anchor = static_cast<int32_t>((trial + 3) % kVocab);
        in.pos0 = 100 + (trial % 4);
        in.n_draft = L;
        in.top_k = K;
        in.unary16 = u16;
        in.cand16 = c16;
        in.row_lse = lse;
        in.hp_host = pairwise ? hp : nullptr;
        in.codebook = pairwise ? &cb : nullptr;
        in.pmi = pairwise ? &pmi : nullptr;

        DynTreeMeta meta{};
        const bool ok = build_ddtree_host(in, cfg, meta);
        CHECK(ok, "trial %d build_ddtree_host failed", trial);
        CHECK(validate_dyntree_meta(meta, /*require_2spine=*/false),
              "trial %d validate_dyntree_meta(unrestricted) failed", trial);

        double heap_exp_acc = 0.0;
        for (int u = 1; u < meta.B; ++u) {
            heap_exp_acc += std::exp(static_cast<double>(meta.score[u]));
        }
        const double dp_opt = brute_force_optimal_prefix_tree(in, cfg, B);
        if (std::abs(heap_exp_acc - dp_opt) <= 1e-5 * std::max(1.0, dp_opt)) {
            ++exact_matches;
        } else {
            CHECK(false, "trial %d (pairwise=%d L=%d K=%d B=%d): heap=%.8f vs dp_opt=%.8f",
                  trial, (int)pairwise, L, K, B, heap_exp_acc, dp_opt);
        }
    }
    CHECK(exact_matches == 1000, "Expected 1000/1000 optimal matches, got %d/1000", exact_matches);
    std::printf("[PASS] Test 3: Stack 64-entry max-heap == brute-force DP (%d/1000 exact optimal: 500 unary + 500 pairwise+PMI)\n",
                exact_matches);
}

// ============================================================================
// Test 4: 500 Random 2-Spine Caterpillar Trees + Canonicalizer + Validator + AdmitFn
// ============================================================================
static void test_500_random_2spine_trees() {
    std::mt19937 rng(20260454u);
    std::normal_distribution<float> lg_dist(0.0f, 1.5f);
    std::uniform_real_distribution<float> tail_dist(0.0f, 1.0f);

    const int budgets[6] = {4, 8, 12, 16, 24, 32};
    int valid_cnt = 0;
    int two_spine_seen = 0;
    int one_spine_seen = 0;

    for (int trial = 0; trial < 500; ++trial) {
        const int B = budgets[trial % 6];
        const int L = 1 + (trial % kMaxTreeDepth); // 1..15
        const int K = 2 + (trial % 15);            // 2..16
        const int pos0 = 4096 + (trial % 4);       // covers pos0 % 4 in {0,1,2,3}

        float u16[kMaxTreeDepth * kMaxTopK];
        int32_t c16[kMaxTreeDepth * kMaxTopK];
        double lse[kMaxTreeDepth];
        for (int i = 0; i < kMaxTreeDepth * kMaxTopK; ++i) { u16[i] = -1e30f; c16[i] = -1; }
        for (int d = 0; d < L; ++d) {
            double mx = -1e300;
            for (int j = 0; j < K; ++j) {
                // Mix flat and peaked distributions so both 1-spine and 2-spine trees appear.
                const float spread = (trial % 3 == 0) ? 0.35f : 1.8f;
                const float v = lg_dist(rng) * spread;
                u16[d * 16 + j] = v;
                c16[d * 16 + j] = 1000 + d * 32 + j;
                if (static_cast<double>(v) > mx) mx = static_cast<double>(v);
            }
            double sm = 0.0;
            for (int j = 0; j < K; ++j) sm += std::exp(static_cast<double>(u16[d * 16 + j]) - mx);
            lse[d] = mx + std::log(sm + static_cast<double>(tail_dist(rng)));
        }

        DDTreeCfg cfg{};
        cfg.budget_B = B;
        cfg.max_spines = 2;
        cfg.lambda_sel = 0.0f;
        cfg.enable_pmi = false;
        cfg.enable_sam_graft = false;
        cfg.canonicalize = true;

        DDTreeInput in{};
        in.anchor = 7;
        in.pos0 = pos0;
        in.n_draft = L;
        in.top_k = K;
        in.unary16 = u16;
        in.cand16 = c16;
        in.row_lse = lse;

        DynTreeMeta meta{};
        const bool ok = build_ddtree_host(in, cfg, meta);
        CHECK(ok, "2-spine trial %d failed build", trial);
        const bool v = validate_dyntree_meta(meta, /*require_2spine=*/true);
        CHECK(v, "2-spine trial %d failed validate (B=%d L=%d K=%d pos0=%d)", trial, B, L, K, pos0);
        if (v) ++valid_cnt;
        if (meta.n_spines == 2) ++two_spine_seen;
        if (meta.n_spines == 1) ++one_spine_seen;
    }
    CHECK(valid_cnt == 500, "Expected 500/500 valid 2-spine trees, got %d", valid_cnt);
    CHECK(two_spine_seen > 50 && one_spine_seen > 10,
          "Expected diverse 1-spine (%d) & 2-spine (%d) trees", one_spine_seen, two_spine_seen);

    // Test cold-tier admission callback `admit_fn` pruning.
    {
        float u16[kMaxTreeDepth * kMaxTopK];
        int32_t c16[kMaxTreeDepth * kMaxTopK];
        double lse[kMaxTreeDepth];
        for (int i = 0; i < kMaxTreeDepth * kMaxTopK; ++i) { u16[i] = -1e30f; c16[i] = -1; }
        for (int d = 0; d < 8; ++d) {
            u16[d * 16 + 0] = std::log(0.70f); c16[d * 16 + 0] = 10 + d;
            u16[d * 16 + 1] = std::log(0.20f); c16[d * 16 + 1] = 100 + d;
            u16[d * 16 + 2] = std::log(0.05f); c16[d * 16 + 2] = 200 + d;
            lse[d] = 0.0;
        }
        struct ColdGate { float min_logp; int max_nodes; };
        ColdGate gate{std::log(0.25f), 10};
        auto admit = [](float sigma, int cur_B, int /*depth*/, void* ctx) -> bool {
            const auto* g = static_cast<const ColdGate*>(ctx);
            return (cur_B < g->max_nodes) && (sigma >= g->min_logp);
        };
        DDTreeCfg cfg{};
        cfg.budget_B = 16;
        cfg.max_spines = 2;
        cfg.lambda_sel = 0.0f;
        DDTreeInput in{};
        in.anchor = 1;
        in.pos0 = 2051;
        in.n_draft = 8;
        in.top_k = 3;
        in.unary16 = u16;
        in.cand16 = c16;
        in.row_lse = lse;
        in.admit_fn = admit;
        in.admit_ctx = &gate;
        DynTreeMeta meta{};
        CHECK(build_ddtree_host(in, cfg, meta), "admit_fn build failed");
        CHECK(validate_dyntree_meta(meta, true), "admit_fn validate failed");
        CHECK(meta.B <= 10 && meta.B >= 2, "admit_fn expected 2 <= B <= 10, got %d", meta.B);
        for (int u = 1; u < meta.B; ++u) {
            CHECK(meta.score[u] >= gate.min_logp - 1e-6f,
                  "admitted node %d violated tau_cold (%.4f < %.4f)", u, meta.score[u], gate.min_logp);
        }
    }

    // Negative validation checks (corrupted metadata must be rejected!).
    {
        DynTreeMeta bad{};
        bad.B = 7;
        bad.pos0 = 3;
        // Build a 3-spine tree: 0 -> {1, 2, 3}, 1->4, 2->5, 3->6.
        const int16_t pars[7] = {-1, 0, 0, 0, 1, 2, 3};
        for (int u = 0; u < 7; ++u) {
            bad.par[u] = pars[u];
            bad.tok[u] = 10 + u;
            bad.score[u] = -0.1f * static_cast<float>(u);
        }
        CHECK(!canonicalize_dyntree_meta(bad, /*require_2spine=*/true),
              "3-spine tree MUST be rejected when require_2spine=true");
        CHECK(canonicalize_dyntree_meta(bad, /*require_2spine=*/false),
              "3-spine tree MUST succeed when require_2spine=false");
        CHECK(bad.n_spines == 3, "Expected n_spines==3, got %d", bad.n_spines);
        CHECK(validate_dyntree_meta(bad, false), "Unrestricted validate failed on 3-spine");
        CHECK(!validate_dyntree_meta(bad, true), "2-spine validate MUST reject 3-spine");

        // Corrupt anc_mask & verify rejection.
        bad.anc_mask[4] ^= 1u;
        CHECK(!validate_dyntree_meta(bad, false), "Corrupted anc_mask must fail validation");
    }

    std::printf("[PASS] Test 4: 500/500 2-spine caterpillar trees (1-spine=%d, 2-spine=%d) + cold-gate + negative checks\n",
                one_spine_seen, two_spine_seen);
}

// ============================================================================
// Test 5: SAM Prefix Grafting + Slack-Lane DDTree Fork Expansion
// ============================================================================
static void test_sam_prefix_grafting() {
    float u16[kMaxTreeDepth * kMaxTopK];
    int32_t c16[kMaxTreeDepth * kMaxTopK];
    double lse[kMaxTreeDepth];
    for (int i = 0; i < kMaxTreeDepth * kMaxTopK; ++i) { u16[i] = -1e30f; c16[i] = -1; }
    for (int d = 0; d < 12; ++d) {
        double mx = 0.0;
        for (int j = 0; j < 8; ++j) {
            const float v = -0.4f * static_cast<float>(j);
            u16[d * 16 + j] = v;
            c16[d * 16 + j] = 500 + d * 16 + j;
            if (j == 0) mx = static_cast<double>(v);
        }
        double sm = 0.0;
        for (int j = 0; j < 8; ++j) sm += std::exp(static_cast<double>(u16[d * 16 + j]) - mx);
        lse[d] = mx + std::log(sm + 0.1);
    }

    for (int sam_n = 3; sam_n <= 8; ++sam_n) {
        int32_t sam_toks[8];
        for (int i = 0; i < sam_n; ++i) {
            // Mix: even steps match top-16 candidate[1], odd steps are novel SAM tokens outside top-16.
            sam_toks[i] = (i % 2 == 0) ? c16[i * 16 + 1] : (9000 + i);
        }

        DDTreeCfg cfg{};
        cfg.budget_B = 16;
        cfg.max_spines = 2;
        cfg.lambda_sel = 0.0f;
        cfg.enable_sam_graft = true;
        cfg.sam_min_mlen = 6;
        cfg.canonicalize = true;

        DDTreeInput in{};
        in.anchor = 42;
        in.pos0 = 2050 + (sam_n % 4);
        in.n_draft = 12;
        in.top_k = 8;
        in.unary16 = u16;
        in.cand16 = c16;
        in.row_lse = lse;
        in.sam_toks = sam_toks;
        in.sam_n = sam_n;
        in.sam_mlen = 8; // >= 6

        DynTreeMeta meta{};
        CHECK(build_ddtree_host(in, cfg, meta), "SAM graft sam_n=%d build failed", sam_n);
        CHECK(validate_dyntree_meta(meta, true), "SAM graft sam_n=%d validate failed", sam_n);
        CHECK(meta.B == 16, "SAM graft sam_n=%d expected B=16, got %d", sam_n, meta.B);

        // Verify the entire SAM chain exists from root 0 along valid parent links!
        int cur = 0;
        for (int i = 0; i < sam_n; ++i) {
            int found = -1;
            for (int c = cur + 1; c < meta.B; ++c) {
                if (meta.par[c] == cur && meta.tok[c] == sam_toks[i]) {
                    found = c;
                    break;
                }
            }
            CHECK(found > cur, "SAM token %d (sam_n=%d) missing from grafted tree!", i, sam_n);
            cur = found;
        }
        // Verify remaining slack lanes expanded forks beyond the SAM chain!
        CHECK(meta.B - (1 + sam_n) == 15 - sam_n, "Expected %d slack fork nodes", 15 - sam_n);

        // Also test standalone graft_sam_prefix helper.
        DynTreeMeta solo{};
        const int g = graft_sam_prefix(42, 100, sam_toks, sam_n, 8, 16, cfg, solo);
        CHECK(g == sam_n && solo.B == 1 + sam_n && validate_dyntree_meta(solo, true),
              "Standalone graft_sam_prefix failed for sam_n=%d", sam_n);
    }

    // Verify mlen < 6 does NOT graft.
    {
        const int32_t sam_toks[4] = {9001, 9002, 9003, 9004};
        DDTreeCfg cfg{};
        cfg.budget_B = 16;
        cfg.max_spines = 2;
        DDTreeInput in{};
        in.anchor = 42;
        in.pos0 = 100;
        in.n_draft = 8;
        in.top_k = 8;
        in.unary16 = u16;
        in.cand16 = c16;
        in.row_lse = lse;
        in.sam_toks = sam_toks;
        in.sam_n = 4;
        in.sam_mlen = 5; // < 6 -> must NOT graft
        DynTreeMeta meta{};
        CHECK(build_ddtree_host(in, cfg, meta), "no-graft build failed");
        for (int u = 1; u < meta.B; ++u) {
            CHECK(meta.tok[u] != 9001, "mlen=5 must NOT graft SAM tokens");
        }
    }
    std::printf("[PASS] Test 5: SAM prefix grafting (sam_n=3..8 + mlen<6 guard + slack forks)\n");
}

// ============================================================================
// Test 6: 5,000 Steps Greedy + 5,000 Steps Filtered 23-bit DICE Tree Walk (DIFF == 0)
// ============================================================================
// Deterministic synthetic autoregressive target model whose logits at `(history, pos)` depend
// on the exact last-8 token context hash + `pos`.
static void synth_target_logits(const int32_t* ctx, int ctx_len, int pos, int V, float* out_logits) {
    uint64_t h = 0x123456789abcdef0ull ^ (static_cast<uint64_t>(pos) * 0x9e3779b97f4a7c15ull);
    const int k0 = std::max(0, ctx_len - 8);
    for (int i = k0; i < ctx_len; ++i) {
        h = dice_sm64(h ^ (static_cast<uint64_t>(static_cast<uint32_t>(ctx[i])) +
                           static_cast<uint64_t>(i - k0) * 0xbf58476d1ce4e5b9ull));
    }
    for (int v = 0; v < V; ++v) {
        const uint64_t hv = dice_sm64(h ^ (static_cast<uint64_t>(v) * 0x94d049bb133111ebull));
        // Produce peaked realistic logits in [-4, +6] so tree branches accept multi-token spans.
        const float u = static_cast<float>((hv >> 40) & 0xFFFFFFu) * (1.0f / 16777216.0f);
        out_logits[v] = (u - 0.5f) * 6.0f;
    }
    // Boost 4 context-correlated tokens so draft trees achieve realistic acceptance lengths (2..6).
    const int b0 = static_cast<int>(h % static_cast<uint64_t>(V));
    const int b1 = static_cast<int>((h >> 12) % static_cast<uint64_t>(V));
    const int b2 = static_cast<int>((h >> 24) % static_cast<uint64_t>(V));
    out_logits[b0] += 5.5f;
    out_logits[b1] += 4.3f;
    out_logits[b2] += 3.5f;
}

static void run_5000_step_dice_walk_check(bool stochastic) {
    const int kSteps = 5000;
    const int kV = 64;
    const float temp  = stochastic ? 1.0f  : 0.0f;
    const float top_p = stochastic ? 0.95f : 1.0f;
    const float min_p = 0.0f;
    const int   top_k = stochastic ? 20    : 0;
    const uint64_t seed = stochastic ? 20260456ull : 42ull;

    // 1. Sequential T=1 reference oracle: generates kSteps tokens from prompt [1, 2, 3, 4].
    std::vector<int32_t> seq_hist = {1, 2, 3, 4};
    seq_hist.reserve(static_cast<size_t>(4 + kSteps + 32));
    std::vector<float> lg(static_cast<size_t>(kV));
    for (int step = 0; step < kSteps; ++step) {
        const int pos = static_cast<int>(seq_hist.size()) - 1;
        synth_target_logits(seq_hist.data(), static_cast<int>(seq_hist.size()), pos, kV, lg.data());
        const int32_t nxt = dice_draw_logits_host(lg.data(), kV, temp, top_p, min_p, top_k, seed, pos + 1);
        seq_hist.push_back(nxt);
    }

    // 2. DDTree speculative walk using varying B in {8, 16, 32}, 2-spine canonicalized trees,
    //    noisy drafter marginals (imperfect drafter!), and verify_dyntree_walk.
    std::vector<int32_t> tree_hist = {1, 2, 3, 4};
    tree_hist.reserve(static_cast<size_t>(4 + kSteps + 64));
    std::mt19937 drng(stochastic ? 999001u : 888001u);
    std::normal_distribution<float> noise(0.0f, 1.2f);
    SessionPmiTable pmi;
    pmi.push_span(tree_hist.data(), static_cast<int>(tree_hist.size()));

    int rounds = 0;
    int total_acc = 0;
    int max_acc_seen = 0;
    int fork_wins = 0;
    while (static_cast<int>(tree_hist.size()) - 4 < kSteps) {
        const int pos0 = static_cast<int>(tree_hist.size()) - 1;
        const int L = 7;
        const int B_budget = (rounds % 5 == 0) ? 32 : ((rounds % 3 == 0) ? 8 : 16);

        // Simulate noisy parallel DFlash-2 unary top-16 from a greedy rollout approximation.
        std::vector<int32_t> roll = tree_hist;
        float u16[kMaxTreeDepth * kMaxTopK];
        int32_t c16[kMaxTreeDepth * kMaxTopK];
        double lse[kMaxTreeDepth];
        for (int i = 0; i < kMaxTreeDepth * kMaxTopK; ++i) { u16[i] = -1e30f; c16[i] = -1; }
        for (int d = 0; d < L; ++d) {
            synth_target_logits(roll.data(), static_cast<int>(roll.size()), pos0 + d, kV, lg.data());
            std::vector<std::pair<float, int32_t>> sc(static_cast<size_t>(kV));
            double mx = -1e300;
            for (int v = 0; v < kV; ++v) {
                const float noisy = lg[static_cast<size_t>(v)] + noise(drng);
                sc[static_cast<size_t>(v)] = {noisy, static_cast<int32_t>(v)};
                if (static_cast<double>(noisy) > mx) mx = static_cast<double>(noisy);
            }
            double sm = 0.0;
            for (int v = 0; v < kV; ++v) sm += std::exp(static_cast<double>(sc[static_cast<size_t>(v)].first) - mx);
            lse[d] = mx + std::log(sm);
            std::sort(sc.begin(), sc.end(), [](const auto& a, const auto& b) {
                if (a.first != b.first) return a.first > b.first;
                return a.second < b.second;
            });
            for (int j = 0; j < 16; ++j) {
                u16[d * 16 + j] = sc[static_cast<size_t>(j)].first;
                c16[d * 16 + j] = sc[static_cast<size_t>(j)].second;
            }
            roll.push_back(sc[0].second);
        }

        DDTreeCfg cfg{};
        cfg.budget_B = B_budget;
        cfg.max_spines = 2;
        cfg.lambda_sel = 0.0f;
        cfg.enable_pmi = true;
        cfg.enable_sam_graft = false;
        cfg.canonicalize = true;

        DDTreeInput in{};
        in.anchor = tree_hist.back();
        in.prev_anchor = tree_hist[tree_hist.size() - 2];
        in.pos0 = pos0;
        in.n_draft = L;
        in.top_k = 16;
        in.unary16 = u16;
        in.cand16 = c16;
        in.row_lse = lse;
        in.pmi = &pmi;

        DynTreeMeta meta{};
        CHECK(build_ddtree_host(in, cfg, meta), "walk round %d build failed", rounds);
        CHECK(validate_dyntree_meta(meta, true), "walk round %d validate failed", rounds);

        // Verify all B tree nodes with exact ancestor prefix + position-keyed 23-bit DICE!
        int32_t vg[kMaxTreeNodes];
        std::vector<int32_t> node_ctx;
        node_ctx.reserve(tree_hist.size() + 16);
        for (int u = 0; u < meta.B; ++u) {
            node_ctx.assign(tree_hist.begin(), tree_hist.end());
            // Append ancestors at depth 1..depth[u] using anc_slot[u][d]!
            for (int d = 1; d <= meta.depth[u]; ++d) {
                const int k = static_cast<int>(meta.anc_slot[u][d]);
                CHECK(k > 0 && k <= u, "invalid anc_slot[%d][%d]=%d", u, d, k);
                node_ctx.push_back(meta.tok[k]);
            }
            const int node_pos = pos0 + static_cast<int>(meta.depth[u]);
            synth_target_logits(node_ctx.data(), static_cast<int>(node_ctx.size()), node_pos, kV, lg.data());
            vg[u] = dice_draw_logits_host(lg.data(), kV, temp, top_p, min_p, top_k, seed, node_pos + 1);
        }

        PathDesc32 path{};
        const int32_t tok_new = verify_dyntree_walk(meta, vg, path);
        CHECK(path.a >= 1 && path.a <= meta.B && path.idx[0] == 0,
              "invalid path.a=%d B=%d idx0=%d", path.a, meta.B, (int)path.idx[0]);
        CHECK(path.bonus_node == static_cast<int>(path.idx[path.a - 1]), "bonus_node mismatch");
        for (int m = 1; m < path.a; ++m) {
            CHECK(path.idx[m] > path.idx[m - 1], "path.idx not strictly ascending");
            if (meta.gdn_src[path.idx[m]] == 1 || meta.gdn_dst[path.idx[m]] == -1) ++fork_wins;
            tree_hist.push_back(meta.tok[path.idx[m]]);
            pmi.push(meta.tok[path.idx[m]]);
        }
        tree_hist.push_back(tok_new);
        pmi.push(tok_new);
        total_acc += path.a;
        if (path.a > max_acc_seen) max_acc_seen = path.a;
        ++rounds;
    }

    int diffs = 0;
    for (int i = 0; i < kSteps; ++i) {
        if (tree_hist[static_cast<size_t>(4 + i)] != seq_hist[static_cast<size_t>(4 + i)]) {
            if (diffs < 5) {
                std::fprintf(stderr, "DICE walk diff (stoch=%d) at step %d: tree=%d seq=%d\n",
                             (int)stochastic, i,
                             tree_hist[static_cast<size_t>(4 + i)],
                             seq_hist[static_cast<size_t>(4 + i)]);
            }
            ++diffs;
        }
    }
    CHECK(diffs == 0, "Expected DIFF == 0/5000 (stoch=%d), got %d", (int)stochastic, diffs);
    CHECK(max_acc_seen >= 3, "Expected multi-token acceptances, max_acc=%d", max_acc_seen);
    std::printf("[PASS] Test 6 (%s): DIFF == %d/%d (rounds=%d, mean_tau=%.2f, max_a=%d, fork_accepts=%d)\n",
                stochastic ? "23-bit DICE T=1.0 p=0.95 k=20" : "Greedy T=0.0",
                diffs, kSteps, rounds, static_cast<double>(total_acc) / static_cast<double>(rounds),
                max_acc_seen, fork_wins);
}

// ============================================================================
// Test 7: Zero Heap Allocations Inside Hot Path
// ============================================================================
static void test_zero_heap_allocs() {
    const int kV = 64;
    const int kR = 256;
    std::vector<uint16_t> pred_cb(static_cast<size_t>(kV * kR), f32_to_bf16_rn(0.125f));
    std::vector<uint16_t> succ_cb(static_cast<size_t>(kV * kR), f32_to_bf16_rn(-0.25f));
    std::vector<float> hp(static_cast<size_t>(kMaxTreeDepth * kR), 0.5f);

    BilinearCodebook cb{};
    cb.pred_bf16 = pred_cb.data();
    cb.succ_bf16 = succ_cb.data();
    cb.vocab = kV;
    cb.rank = kR;

    SessionPmiTable pmi;
    for (int i = 0; i < 600; ++i) pmi.push(i % kV);

    float u16[kMaxTreeDepth * kMaxTopK];
    int32_t c16[kMaxTreeDepth * kMaxTopK];
    double lse[kMaxTreeDepth];
    for (int d = 0; d < 15; ++d) {
        double sm = 0.0;
        for (int j = 0; j < 16; ++j) {
            u16[d * 16 + j] = -0.3f * static_cast<float>(j);
            c16[d * 16 + j] = (d * 3 + j) % kV;
            sm += std::exp(static_cast<double>(u16[d * 16 + j]));
        }
        lse[d] = std::log(sm + 0.25);
    }
    const int32_t sam[5] = {1, 2, 3, 4, 5};

    DDTreeCfg cfg{};
    cfg.budget_B = 32;
    cfg.max_spines = 2;
    cfg.lambda_sel = 0.50f;
    cfg.enable_pmi = true;
    cfg.enable_sam_graft = true;
    cfg.canonicalize = true;

    DDTreeInput in{};
    in.anchor = 0;
    in.prev_anchor = 1;
    in.pos0 = 2055;
    in.n_draft = 15;
    in.top_k = 16;
    in.unary16 = u16;
    in.cand16 = c16;
    in.row_lse = lse;
    in.hp_host = hp.data();
    in.codebook = &cb;
    in.pmi = &pmi;
    in.sam_toks = sam;
    in.sam_n = 5;
    in.sam_mlen = 7;

    DynTreeMeta meta{};
    PathDesc32 path{};
    int32_t vg[32] = {};

    // Warm one-time static init (`ddtree_cpu_has_avx512`) before measuring steady-state zero allocs.
    (void)ddtree_cpu_has_avx512();

    g_alloc_calls.store(0ull, std::memory_order_relaxed);
    g_count_allocs.store(true, std::memory_order_seq_cst);
    for (int it = 0; it < 50; ++it) {
        const bool ok = build_ddtree_host(in, cfg, meta);
        (void)validate_dyntree_meta(meta, true);
        (void)verify_dyntree_walk(meta, vg, path);
        pmi.push(it % kV);
        if (!ok) break;
    }
    pmi.reset();
    g_count_allocs.store(false, std::memory_order_seq_cst);

    const uint64_t allocs = g_alloc_calls.load(std::memory_order_relaxed);
    CHECK(allocs == 0ull, "Expected 0 heap allocations in hot path, observed %llu",
          static_cast<unsigned long long>(allocs));
    std::printf("[PASS] Test 7: Zero heap allocations during 50x build_ddtree_host + walk + PMI reset (allocs=%llu)\n",
                static_cast<unsigned long long>(allocs));
}

// ============================================================================
// Test 8: AVX-512 vs Scalar Bilinear Parity + Quantized Codebook Callback
// ============================================================================
static void test_bilinear_avx512_and_quant_parity() {
    std::mt19937 rng(20260458u);
    std::uniform_real_distribution<float> fd(-1.5f, 1.5f);

    const int ranks[5] = {16, 128, 256, 270, 512}; // includes non-multiple-of-16 tail 270!
    const int kV = 40;
    const int kK = 16;
    uint64_t total_bit_diffs = 0ull;
    double max_f64_err = 0.0;

    for (int ri = 0; ri < 5; ++ri) {
        const int R = ranks[ri];
        std::vector<uint16_t> pred(static_cast<size_t>(kV * R));
        std::vector<uint16_t> succ(static_cast<size_t>(kV * R));
        std::vector<float> hp(static_cast<size_t>(R));
        for (size_t i = 0; i < pred.size(); ++i) {
            pred[i] = f32_to_bf16_rn(fd(rng));
            succ[i] = f32_to_bf16_rn(fd(rng));
        }
        for (int r = 0; r < R; ++r) hp[static_cast<size_t>(r)] = fd(rng);

        int32_t cands[kK];
        for (int j = 0; j < kK; ++j) cands[j] = (j == 15) ? -1 : ((j * 3 + ri) % kV);
        const int32_t pred_id = (ri * 7) % kV;

        float out_sc[kK], out_disp[kK];
        ddtree_bilinear_bf16_scalar(pred.data(), succ.data(), kV, R, pred_id, hp.data(), cands, kK, out_sc);
        ddtree_bilinear_bf16(pred.data(), succ.data(), kV, R, pred_id, hp.data(), cands, kK, out_disp);

        for (int j = 0; j < kK; ++j) {
            if (f32_bits(out_sc[j]) != f32_bits(out_disp[j])) ++total_bit_diffs;
            // Independent double reference
            double ref = 0.0;
            if (cands[j] >= 0 && cands[j] < kV) {
                for (int r = 0; r < R; ++r) {
                    const double a = static_cast<double>(bf16_to_f32_bits(pred[static_cast<size_t>(pred_id * R + r)]));
                    const double b = static_cast<double>(bf16_to_f32_bits(succ[static_cast<size_t>(cands[j] * R + r)]));
                    ref += (a * static_cast<double>(hp[static_cast<size_t>(r)])) * b;
                }
            }
            const double err = std::abs(static_cast<double>(out_sc[j]) - ref);
            if (err > max_f64_err) max_f64_err = err;
        }

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
        if (ddtree_cpu_has_avx512()) {
            float out_512[kK];
            ddtree_bilinear_bf16_avx512(pred.data(), succ.data(), kV, R, pred_id, hp.data(), cands, kK, out_512);
            for (int j = 0; j < kK; ++j) {
                if (f32_bits(out_sc[j]) != f32_bits(out_512[j])) ++total_bit_diffs;
            }
        }
#endif

        // Test generic quantized row-dequant callback path (using BF16 bytes via callback -> exact 0 bit diffs!).
        auto deq_bf16 = [](const uint8_t* row_ptr, uint32_t /*type*/, int len, float* dst, void* /*ctx*/) {
            const uint16_t* p16 = reinterpret_cast<const uint16_t*>(row_ptr);
            for (int r = 0; r < len; ++r) dst[r] = bf16_to_f32_bits(p16[r]);
        };
        BilinearCodebook qcb{};
        qcb.pred_raw = reinterpret_cast<const uint8_t*>(pred.data());
        qcb.succ_raw = reinterpret_cast<const uint8_t*>(succ.data());
        qcb.pred_type = 30u;
        qcb.succ_type = 30u;
        qcb.pred_row_bytes = static_cast<size_t>(R) * sizeof(uint16_t);
        qcb.succ_row_bytes = static_cast<size_t>(R) * sizeof(uint16_t);
        qcb.dequant_fn = deq_bf16;
        qcb.vocab = kV;
        qcb.rank = R;
        float out_qcb[kK];
        qcb.score_candidates(pred_id, hp.data(), cands, kK, out_qcb);
        for (int j = 0; j < kK; ++j) {
            if (f32_bits(out_sc[j]) != f32_bits(out_qcb[j])) ++total_bit_diffs;
        }
    }

    CHECK(total_bit_diffs == 0ull, "Expected 0 bit diffs in bilinear parity, got %llu",
          static_cast<unsigned long long>(total_bit_diffs));
    CHECK(max_f64_err < 1e-4, "Expected max_f64_err < 1e-4, got %.6g", max_f64_err);
    std::printf("[PASS] Test 8: Bilinear BF16 + quantized callback parity (avx512_host=%d, bit_diffs=%llu, max_f64_err=%.2e)\n",
                (int)ddtree_cpu_has_avx512(),
                static_cast<unsigned long long>(total_bit_diffs), max_f64_err);
}

// ============================================================================
// Test 9: SessionPmiTable Properties & QFN kMaxT VRAM Safety Helper
// ============================================================================
static void test_pmi_and_vram_helper() {
    SessionPmiTable pmi;
    PmiCfg cfg{}; // default min_session_len = 512, lambda_pmi = 0.15, tri_spine = 0.15, tri_fork = 0.35

    // Under 512 tokens -> edge_bonus MUST be 0.0f.
    for (int i = 0; i < 100; ++i) {
        pmi.push(10); pmi.push(20); pmi.push(30);
    }
    CHECK(pmi.total_tokens() == 300ull, "Expected 300 tokens");
    CHECK(pmi.count1(10) == 100u && pmi.count2(10, 20) == 100u && pmi.count3(10, 20, 30) == 100u,
          "Exact count1/2/3 mismatch");
    CHECK(pmi.edge_bonus(10, 20, 30, false, cfg) == 0.0f,
          "edge_bonus must be 0 when total_tokens < 512");

    // Push filler tokens with (99, 20, 40) so bigram (20->30) is ambiguous, while trigram (10,20->30) is strong!
    for (int i = 0; i < 100; ++i) {
        pmi.push(99); pmi.push(20); pmi.push(40);
    }
    CHECK(pmi.total_tokens() == 600ull, "Expected 600 tokens");
    const float p2 = pmi.bigram_pmi(10, 20);
    const float t3 = pmi.trigram_increment(10, 20, 30);
    const float t3_neg = pmi.trigram_increment(10, 20, 40);
    CHECK(p2 > 0.5f && p2 <= 6.0f, "Expected positive clipped bigram PMI, got %.4f", p2);
    CHECK(t3 > 0.3f && t3 <= 6.0f, "Expected positive trigram increment for (10,20->30), got %.4f", t3);
    CHECK(t3_neg < -0.3f && t3_neg >= -6.0f, "Expected negative trigram increment for (10,20->40), got %.4f", t3_neg);
    CHECK(pmi.trigram_increment(777, 888, 30) == 0.0f, "Unseen (g,a) must return exact 0.0f");
    CHECK(pmi.bigram_pmi(777, 30) == 0.0f, "Unseen a must return exact 0.0f");

    const float b_spine = pmi.edge_bonus(10, 20, 30, /*on_spine=*/true, cfg);
    const float b_fork  = pmi.edge_bonus(10, 20, 30, /*on_spine=*/false, cfg);
    CHECK(b_fork > b_spine, "Off-spine trigram bonus (%.4f) must exceed on-spine (%.4f)", b_fork, b_spine);

    // O(1) generation reset clears all counts.
    pmi.reset();
    CHECK(pmi.total_tokens() == 0ull && pmi.count1(10) == 0u &&
          pmi.count2(10, 20) == 0u && pmi.count3(10, 20, 30) == 0u,
          "O(1) reset failed to invalidate prior generation");

    // QFN kMaxT VRAM safety helper.
    CHECK(select_batch_maxt_for_vram(0u, 2048) == 16, "35B (embd=2048) must return 16");
    CHECK(select_batch_maxt_for_vram(64ULL << 20, 2048) == 16, "35B 64 MiB must return 16");
    CHECK(select_batch_maxt_for_vram(128ULL << 20, 2560) == 16, "QFN 128 MiB must return 16");
    CHECK(select_batch_maxt_for_vram(330ULL << 20, 2560) == 16, "QFN 330 MiB must return 16");
    CHECK(select_batch_maxt_for_vram((128ULL << 20) - 1ULL, 2560) == 8, "QFN <128 MiB must drop to 8");
    CHECK(select_batch_maxt_for_vram(64ULL << 20, 2560) == 8, "QFN 64 MiB must drop to 8");

    std::printf("[PASS] Test 9: SessionPmiTable (pmi2=%.3f, tri+=%.3f, tri-=%.3f, O(1) reset) & QFN VRAM helper\n",
                p2, t3, t3_neg);
}

}  // namespace

int main() {
    test_shard_lse_merge();
    test_dforktree_anti_overconfidence();
    test_1000_random_trees_optimality();
    test_500_random_2spine_trees();
    test_sam_prefix_grafting();
    run_5000_step_dice_walk_check(/*stochastic=*/false);
    run_5000_step_dice_walk_check(/*stochastic=*/true);
    test_zero_heap_allocs();
    test_bilinear_avx512_and_quant_parity();
    test_pmi_and_vram_helper();

    if (g_fails != 0) {
        std::fprintf(stderr, "TOTAL FAILURES: %d\n", g_fails);
        return 1;
    }
    std::printf("ALL v0.4.5 Stage T1 HOST UNIT TESTS PASSED (0 failures)\n");
    return 0;
}
