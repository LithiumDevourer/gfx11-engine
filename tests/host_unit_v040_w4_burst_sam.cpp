// tests/host_unit_v040_w4_burst_sam.cpp — Standalone Host Unit Oracle for `v0.4.0` Stage W4:
// Online O(1) Blumer Suffix Automaton (`SamAutomaton`), `SamSpliceController` Anti-Regression
// Hysteresis Gate (D56 Fix), Multi-Hunk File-Edit Splice Chaining, Early-Exit `lm_head` Slicing,
// Partial-Rejection State Rollback, Lazy Zero-Idle-VRAM `V04BurstArena`, and Toggle Precedence.
//
// Build & run:
//   g++ -O3 -std=c++20 -march=x86-64-v3 -Wall -Wextra -Werror -I src tests/host_unit_v040_w4_burst_sam.cpp -o /tmp/host_unit_v040_w4 && /tmp/host_unit_v040_w4

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <new>
#include <vector>

// Global operator new hook to prove literal ZERO heap allocations during steady-state SAM decode!
namespace {
std::atomic<bool>     g_track_allocs{false};
std::atomic<uint64_t> g_alloc_calls{0};
}  // namespace

[[gnu::noinline]] void* operator new(std::size_t sz) {
    if (g_track_allocs.load(std::memory_order_relaxed)) {
        g_alloc_calls.fetch_add(1, std::memory_order_relaxed);
    }
    if (sz == 0) sz = 1;
    void* p = std::malloc(sz);
    if (!p) throw std::bad_alloc();
    return p;
}

[[gnu::noinline]] void* operator new[](std::size_t sz) {
    if (g_track_allocs.load(std::memory_order_relaxed)) {
        g_alloc_calls.fetch_add(1, std::memory_order_relaxed);
    }
    if (sz == 0) sz = 1;
    void* p = std::malloc(sz);
    if (!p) throw std::bad_alloc();
    return p;
}

[[gnu::noinline]] void operator delete(void* p) noexcept { std::free(p); }
[[gnu::noinline]] void operator delete[](void* p) noexcept { std::free(p); }
[[gnu::noinline]] void operator delete(void* p, std::size_t) noexcept { std::free(p); }
[[gnu::noinline]] void operator delete[](void* p, std::size_t) noexcept { std::free(p); }

#include "mtp/sam_splice_v04.hpp"
#include "kernels/burst_v04_wmma.hip"

namespace {

int g_checks = 0;
int g_fails  = 0;

#define CHECK(cond, fmt, ...)                                                                      \
    do {                                                                                           \
        ++g_checks;                                                                                \
        if (!(cond)) {                                                                             \
            ++g_fails;                                                                             \
            std::fprintf(stderr, "FAIL [%s:%d]: " fmt "\n", __FILE__, __LINE__, ##__VA_ARGS__);    \
        }                                                                                          \
    } while (0)

struct SplitMix64 {
    uint64_t s;
    explicit SplitMix64(uint64_t seed) : s(seed) {}
    uint64_t next() {
        uint64_t z = (s += 0x9e3779b97f4a7c15ull);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
        return z ^ (z >> 31);
    }
    int32_t next_range(int32_t hi) { return (int32_t)(next() % (uint64_t)hi); }
};

struct BruteMatch {
    int32_t mlen      = 0;
    int32_t last_pos  = -1;
    int32_t min_pos   = -1;
    uint32_t freq     = 0;
};

// O(N^2) exact reference oracle for longest non-sentinel suffix ending at `cur_pos` occurring
// strictly before `cur_pos`, returning maximal `mlen` and most recent `last_pos < cur_pos`.
BruteMatch brute_longest_suffix(const std::vector<int32_t>& seq) {
    BruteMatch best{};
    if (seq.size() < 2u) return best;
    const int32_t cur = (int32_t)seq.size() - 1;
    if (seq[(size_t)cur] < 0) return best;

    for (int32_t j = cur - 1; j >= 0; --j) {
        if (seq[(size_t)j] < 0) continue;
        int32_t l = 0;
        while (j - l >= 0 && cur - l >= 0) {
            const int32_t a = seq[(size_t)(j - l)];
            const int32_t b = seq[(size_t)(cur - l)];
            if (a < 0 || b < 0 || a != b) break;
            ++l;
        }
        if (l > best.mlen) {
            best.mlen     = l;
            best.last_pos = j;  // iterating descending => first hit for this l is most recent!
        }
    }
    if (best.mlen > 0) {
        // Compute exact min_pos and freq of the matched substring across [0 .. cur].
        for (int32_t j = best.mlen - 1; j <= cur; ++j) {
            bool eq = true;
            for (int32_t k = 0; k < best.mlen; ++k) {
                if (seq[(size_t)(j - k)] != seq[(size_t)(cur - k)]) {
                    eq = false;
                    break;
                }
            }
            if (eq) {
                if (best.min_pos < 0) best.min_pos = j;
                ++best.freq;
            }
        }
    }
    return best;
}

void verify_corpus_against_brute(const char* name, const std::vector<int32_t>& corpus,
                                 bool check_zero_alloc) {
    gx::v04::sam::SamAutomaton sam;
    sam.reserve(corpus.size() + 64u);
    sam.reset();

    std::vector<int32_t> prefix;
    prefix.reserve(corpus.size());
    int32_t draft_buf[32] = {};

    g_alloc_calls.store(0, std::memory_order_relaxed);
    if (check_zero_alloc) g_track_allocs.store(true, std::memory_order_relaxed);

    for (size_t i = 0; i < corpus.size(); ++i) {
        const int32_t tok = corpus[i];
        sam.extend(tok);
        if (check_zero_alloc) g_track_allocs.store(false, std::memory_order_relaxed);
        prefix.push_back(tok < 0 ? -1 : tok);
        if (check_zero_alloc) g_track_allocs.store(true, std::memory_order_relaxed);

        int out_n = -1;
        int out_pos = -999;
        const int got_mlen = sam.query_match(16, draft_buf, &out_n, &out_pos);

        if (check_zero_alloc) g_track_allocs.store(false, std::memory_order_relaxed);
        const BruteMatch ref = brute_longest_suffix(prefix);

        CHECK(got_mlen == ref.mlen,
              "[%s i=%zu] mlen mismatch: got %d != ref %d", name, i, got_mlen, ref.mlen);
        CHECK(out_pos == ref.last_pos,
              "[%s i=%zu] endpos mismatch: got %d != ref %d (mlen=%d)",
              name, i, out_pos, ref.last_pos, ref.mlen);

        if (ref.mlen > 0) {
            CHECK(sam.cur_min_endpos() == ref.min_pos,
                  "[%s i=%zu] min_endpos mismatch: got %d != ref %d",
                  name, i, sam.cur_min_endpos(), ref.min_pos);
            CHECK(sam.cur_freq() == ref.freq,
                  "[%s i=%zu] freq mismatch: got %u != ref %u",
                  name, i, sam.cur_freq(), ref.freq);
            // Verify zero false positives on extracted continuation and sentinel isolation!
            const int32_t cur = (int32_t)prefix.size() - 1;
            const int32_t period = cur - out_pos;
            int expected_n = 0;
            for (int j = 0; j < 16; ++j) {
                int32_t src = out_pos + 1 + j;
                if (src > cur) src = out_pos + 1 + (j % period);
                if (prefix[(size_t)src] < 0) break;
                CHECK(draft_buf[expected_n] == prefix[(size_t)src],
                      "[%s i=%zu j=%d] continuation mismatch: got %d != ref %d",
                      name, i, j, draft_buf[expected_n], prefix[(size_t)src]);
                CHECK(draft_buf[expected_n] >= 0,
                      "[%s i=%zu j=%d] emitted sentinel in continuation!", name, i, j);
                ++expected_n;
            }
            CHECK(out_n == expected_n,
                  "[%s i=%zu] out_n mismatch: got %d != ref %d", name, i, out_n, expected_n);
        } else {
            CHECK(out_n == 0, "[%s i=%zu] expected out_n==0 when mlen==0, got %d", name, i, out_n);
        }
        if (check_zero_alloc) g_track_allocs.store(true, std::memory_order_relaxed);
    }

    // Also verify O(1) reset() does 0 heap allocations.
    sam.reset();
    g_track_allocs.store(false, std::memory_order_relaxed);
    if (check_zero_alloc) {
        const uint64_t allocs = g_alloc_calls.load(std::memory_order_relaxed);
        CHECK(allocs == 0u, "[%s] expected 0 heap allocations after reserve(), got %llu",
              name, (unsigned long long)allocs);
    }
    CHECK(sam.size() == 0u && sam.cur_match_len() == 0 && sam.cur_state() == 0,
          "[%s] post-reset state not clean", name);
}

// ---------------------------------------------------------------------------
// Test 1: Blumer SAM Exactness across random, periodic, English-like, and multi-file C++ corpora
// ---------------------------------------------------------------------------
void test_blumer_sam_exactness() {
    SplitMix64 rng(0xB103E55A11ull);

    // 1a. Random small alphabet (high collision / heavy state cloning)
    {
        std::vector<int32_t> s(320);
        for (auto& x : s) x = rng.next_range(4);
        verify_corpus_against_brute("random_alpha4", s, true);
    }

    // 1b. Random large vocab with planted repetitions
    {
        std::vector<int32_t> s;
        s.reserve(400);
        for (int i = 0; i < 200; ++i) s.push_back(rng.next_range(248320));
        // Plant two copies of a 25-token span + a shorter 10-token span
        for (int k = 0; k < 25; ++k) s.push_back(s[(size_t)(40 + k)]);
        for (int i = 0; i < 30; ++i) s.push_back(rng.next_range(248320));
        for (int k = 0; k < 25; ++k) s.push_back(s[(size_t)(40 + k)]);
        for (int k = 0; k < 10; ++k) s.push_back(s[(size_t)(120 + k)]);
        verify_corpus_against_brute("random_vocab248k", s, true);
    }

    // 1c. Periodic & unary strings (worst-case suffix-link depth!)
    {
        std::vector<int32_t> unary(150, 42);
        verify_corpus_against_brute("unary_a150", unary, true);

        std::vector<int32_t> per2(200);
        for (int i = 0; i < 200; ++i) per2[(size_t)i] = (i & 1) ? 7 : 13;
        verify_corpus_against_brute("periodic_ab200", per2, true);

        std::vector<int32_t> per5(220);
        for (int i = 0; i < 220; ++i) per5[(size_t)i] = 100 + (i % 5);
        per5[110] = 999;  // break periodicity mid-stream
        verify_corpus_against_brute("periodic5_break", per5, true);

        // Fibonacci word: classic worst-case automaton clone stress test
        std::vector<int32_t> fa{0}, fb{0, 1};
        while (fb.size() < 233u) {
            std::vector<int32_t> fc = fb;
            fc.insert(fc.end(), fa.begin(), fa.end());
            fa = std::move(fb);
            fb = std::move(fc);
        }
        verify_corpus_against_brute("fibonacci_word", fb, true);
    }

    // 1d. English-like Zipf distribution
    {
        std::vector<int32_t> eng;
        eng.reserve(350);
        for (int i = 0; i < 350; ++i) {
            const uint64_t r = rng.next() % 100u;
            if (r < 35u) eng.push_back(rng.next_range(12));         // stopwords
            else if (r < 70u) eng.push_back(12 + rng.next_range(80));
            else eng.push_back(100 + rng.next_range(2000));
        }
        verify_corpus_against_brute("english_zipf", eng, true);
    }

    // 1e. Multi-file C++ code corpus with `-1` sentinels separating files
    {
        std::vector<int32_t> f1 = {10, 11, 12, 13, 14, 15, 20, 21, 22, 23, 24, 25, 99, 100};
        std::vector<int32_t> f2 = {99, 100, 10, 11, 12, 13, 14, 15, 30, 31, 32, 33, 99, 100};
        std::vector<int32_t> f3 = {99, 100, 10, 11, 12, 13, 14, 15, 20, 21, 22, 23, 24, 25, 30, 31};
        std::vector<int32_t> multi;
        multi.insert(multi.end(), f1.begin(), f1.end());
        multi.push_back(-1);
        multi.insert(multi.end(), f2.begin(), f2.end());
        multi.push_back(-1);
        multi.insert(multi.end(), f3.begin(), f3.end());
        verify_corpus_against_brute("multi_file_cpp_sentinels", multi, true);

        // Also test ingest_buffer API explicitly ensures sentinel separation & zero cross-buffer leak
        gx::v04::sam::SamAutomaton sam(256);
        std::vector<int32_t> b1 = {10, 11, 12, 13, 777, 778};
        std::vector<int32_t> b2 = {20, 21, 22, 23, 777, 778};
        sam.ingest_buffer(b1.data(), b1.size());
        sam.ingest_buffer(b2.data(), b2.size());
        // Last two tokens of b2 are {777, 778} which occurred ONLY at b1's end right before `-1`!
        // Match length must be 2 (at b1's end), NOT cross `-1`, and continuation MUST be 0!
        int32_t out[16] = {};
        int n = -1, sp = -1;
        const int ml = sam.query_match(16, out, &n, &sp);
        CHECK(ml == 2, "ingest_buffer sentinel isolation: expected mlen=2, got %d", ml);
        CHECK(sp == (int)b1.size() - 1, "expected endpos=%zu, got %d", b1.size() - 1, sp);
        CHECK(n == 0, "expected 0 continuation right before file sentinel, got %d", n);
    }

    // 1f. Stress large unary string (5,000 identical tokens) to confirm O(log N) LCT speed!
    {
        gx::v04::sam::SamAutomaton sam(5120);
        const auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < 5000; ++i) sam.extend(7);
        const auto t1 = std::chrono::steady_clock::now();
        const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        int32_t out[16] = {};
        int n = 0, sp = -1;
        const int ml = sam.query_match(16, out, &n, &sp);
        CHECK(ml == 4999 && sp == 4998 && n == 16,
              "unary5k: ml=%d sp=%d n=%d", ml, sp, n);
        CHECK(ms < 100.0, "unary5k took %.2f ms (LCT should be O(N log N) < 100 ms)", ms);
    }
}

// ---------------------------------------------------------------------------
// Test 2: Multi-Hunk File-Edit & Splice Re-Anchor (3 verbatim hunks + 2 edits)
// ---------------------------------------------------------------------------
void test_multi_hunk_file_edit_and_splice() {
    // Enable SAM burst via CLI flag override (ensure GX_V04_WMMA is not forced to 0)
    ::unsetenv("GX_V04_WMMA");
    ::setenv("GX_V04_SAM_BURST", "1", 1);
    ::setenv("GX_V04_SAM_LMIN", "12", 1);
    ::setenv("GX_V04_SAM_ALPHA_MIN", "0.45", 1);

    // Build original file: Hunk1 (80) + OldEdit1 (6) + Hunk2 (70) + OldEdit2 (4) + Hunk3 (90)
    std::vector<int32_t> orig_file;
    std::vector<int32_t> hunk1(80), old_e1(6), hunk2(70), old_e2(4), hunk3(90);
    for (int i = 0; i < 80; ++i) hunk1[(size_t)i]  = 1000 + i;
    for (int i = 0; i <  6; ++i) old_e1[(size_t)i] = 2000 + i;
    for (int i = 0; i < 70; ++i) hunk2[(size_t)i]  = 3000 + i;
    for (int i = 0; i <  4; ++i) old_e2[(size_t)i] = 4000 + i;
    for (int i = 0; i < 90; ++i) hunk3[(size_t)i]  = 5000 + i;

    orig_file.insert(orig_file.end(), hunk1.begin(), hunk1.end());
    orig_file.insert(orig_file.end(), old_e1.begin(), old_e1.end());
    orig_file.insert(orig_file.end(), hunk2.begin(), hunk2.end());
    orig_file.insert(orig_file.end(), old_e2.begin(), old_e2.end());
    orig_file.insert(orig_file.end(), hunk3.begin(), hunk3.end());

    // Target edited file: Hunk1 (80) + NewEdit1 (6) + Hunk2 (70) + NewEdit2 (4) + Hunk3 (90)
    std::vector<int32_t> new_e1 = {6001, 6002, 6003, 6004, 6005, 6006};
    std::vector<int32_t> new_e2 = {7001, 7002, 7003, 7004};
    std::vector<int32_t> target;
    target.insert(target.end(), hunk1.begin(), hunk1.end());
    target.insert(target.end(), new_e1.begin(), new_e1.end());
    target.insert(target.end(), hunk2.begin(), hunk2.end());
    target.insert(target.end(), new_e2.begin(), new_e2.end());
    target.insert(target.end(), hunk3.begin(), hunk3.end());

    gx::v04::sam::SamAutomaton sam(2048);
    sam.ingest_buffer(orig_file.data(), orig_file.size());
    sam.push_sentinel();  // begin assistant rewrite buffer

    gx::v04::sam::SamSpliceController ctrl(/*cli_flag=*/1);
    const int kMaxT_std   = 16;
    const int kBurstMaxT  = 128;

    // Simulate decoding `target` token-by-token / burst-by-burst
    std::vector<int32_t> generated;
    generated.reserve(target.size());

    // Emit first token (anchor)
    generated.push_back(target[0]);
    sam.extend(target[0]);

    int bursts_in_hunk[3] = {0, 0, 0};
    bool saw_cap_32 = false, saw_cap_64 = false;
    bool tested_splice_hunk2 = false;

    while (generated.size() < target.size()) {
        const int cur_idx = (int)generated.size();
        const int need    = (int)target.size() - cur_idx;

        gx::v04::sam::SamDecision dec{};
        const auto act = ctrl.decide(sam, kMaxT_std, kBurstMaxT, need, 4096, dec);

        if (act == gx::v04::sam::SamAction::kWmmaPfBurst) {
            if (dec.burst_cap == 32) saw_cap_32 = true;
            if (dec.burst_cap == 64) saw_cap_64 = true;
            if (cur_idx < 80) ++bursts_in_hunk[0];
            else if (cur_idx >= 86 && cur_idx < 156) ++bursts_in_hunk[1];
            else if (cur_idx >= 160) ++bursts_in_hunk[2];

            // Verify drafted tokens against `target`
            int accepted_drafts = 0;
            while (accepted_drafts < dec.draft_len &&
                   cur_idx + accepted_drafts < (int)target.size() &&
                   dec.drafts[accepted_drafts] == target[(size_t)(cur_idx + accepted_drafts)]) {
                ++accepted_drafts;
            }
            // Commit accepted drafts + 1 bonus/correction token (if remaining)
            const int commit_n = std::min(accepted_drafts + 1, need);
            for (int i = 0; i < commit_n; ++i) {
                const int32_t tk = target[(size_t)(cur_idx + i)];
                generated.push_back(tk);
                sam.extend(tk);
            }
            ctrl.on_window_result(act, dec.draft_len, accepted_drafts, kBurstMaxT);
        } else {
            // Test secondary Splice re-anchor right when NewEdit1 finishes and DFlash-2 proposes
            // a short 14-token prefix entering Hunk2 (2 edit tokens + 12 verbatim Hunk2 tokens)!
            if (!tested_splice_hunk2 && cur_idx == 84) {
                tested_splice_hunk2 = true;
                int32_t df2_prefix[14];
                for (int i = 0; i < 14; ++i) df2_prefix[i] = target[(size_t)(cur_idx + i)];
                gx::v04::sam::SamDecision sdec{};
                const auto sact = ctrl.decide_after_prefix(
                    sam, df2_prefix, 14, kMaxT_std, kBurstMaxT, need - 14, 4096, sdec);
                CHECK(sact == gx::v04::sam::SamAction::kWmmaPfBurst,
                      "Splice after DFlash-2 prefix into Hunk2 expected kWmmaPfBurst, got %d (mlen=%d avail=%d)",
                      (int)sact, sdec.match_len, sdec.avail_cont);
                CHECK(sdec.match_len == 12, "Splice match_len expected 12, got %d", sdec.match_len);
                CHECK(sdec.src_pos == 80 + 6 + 11,
                      "Splice src_pos expected %d, got %d", 80 + 6 + 11, sdec.src_pos);
                CHECK(sdec.draft_len >= 16 && sdec.drafts[0] == hunk2[12],
                      "Splice continuation mismatch: got %d != %d", sdec.drafts[0], hunk2[12]);
                // Undo telemetry increment from the hypothetical splice probe so main loop stays exact
                ctrl.reset();
            }

            // Simulate standard DFlash-2 / std-SAM step advancing 1..4 tokens cleanly
            const int step = std::min(1, need);
            for (int i = 0; i < step; ++i) {
                const int32_t tk = target[(size_t)(cur_idx + i)];
                generated.push_back(tk);
                sam.extend(tk);
            }
            ctrl.on_window_result(act, dec.draft_len, 0, kBurstMaxT);
        }
    }

    CHECK(generated == target, "multi-hunk reconstructed output differs from target");
    CHECK(bursts_in_hunk[0] >= 1 && bursts_in_hunk[1] >= 1 && bursts_in_hunk[2] >= 1,
          "expected WMMA PfBurst in all 3 verbatim hunks, got [%d, %d, %d]",
          bursts_in_hunk[0], bursts_in_hunk[1], bursts_in_hunk[2]);
    CHECK(saw_cap_32 && saw_cap_64, "expected geometric ramp 32 -> 64 during hunk verbatim copy");
    CHECK(tested_splice_hunk2, "did not exercise splice re-anchor across hunk boundary");

    // Verify full 32 -> 64 -> 128 geometric ramp on 35B and 32 -> 64 cap on QFN!
    {
        gx::v04::sam::SamSpliceController c35(/*cli_flag=*/1);
        CHECK(c35.cur_burst_cap() == 32, "initial cap must be 32");
        c35.on_burst_result(31, 30, 128);  // 96.8% >= 75% -> 64
        CHECK(c35.cur_burst_cap() == 64 && c35.burst_streak() == 1,
              "35B ramp step 1 failed: cap=%d streak=%d", c35.cur_burst_cap(), c35.burst_streak());
        c35.on_burst_result(63, 55, 128);  // 87.3% >= 75% -> 128
        CHECK(c35.cur_burst_cap() == 128 && c35.burst_streak() == 2,
              "35B ramp step 2 failed: cap=%d streak=%d", c35.cur_burst_cap(), c35.burst_streak());
        c35.on_burst_result(127, 120, 128);  // stays capped at 128
        CHECK(c35.cur_burst_cap() == 128 && c35.burst_streak() == 3,
              "35B cap clamp failed: cap=%d", c35.cur_burst_cap());
        c35.on_burst_result(127, 40, 128);   // 31.5% < 75% -> resets to 32, no cooldown (>= 25%)
        CHECK(c35.cur_burst_cap() == 32 && c35.burst_streak() == 0 && c35.cooldown() == 0,
              "35B moderate miss reset failed: cap=%d streak=%d cd=%d",
              c35.cur_burst_cap(), c35.burst_streak(), c35.cooldown());

        gx::v04::sam::SamSpliceController cqfn(/*cli_flag=*/1);
        cqfn.on_burst_result(31, 31, 64);  // -> 64
        CHECK(cqfn.cur_burst_cap() == 64, "QFN ramp step 1 failed: cap=%d", cqfn.cur_burst_cap());
        cqfn.on_burst_result(63, 63, 64);  // stays capped at 64
        CHECK(cqfn.cur_burst_cap() == 64, "QFN cap clamp failed: cap=%d", cqfn.cur_burst_cap());
    }
}

// ---------------------------------------------------------------------------
// Test 3: Prose Anti-Regression Gate (D56 Fix) + < 2 us Query Latency + Cooldown/EMA Backoff
// ---------------------------------------------------------------------------
void test_prose_anti_regression_and_backoff() {
    ::unsetenv("GX_V04_WMMA");
    ::setenv("GX_V04_SAM_BURST", "1", 1);
    ::setenv("GX_V04_SAM_LMIN", "12", 1);
    ::setenv("GX_V04_SAM_ALPHA_MIN", "0.45", 1);

    gx::v04::sam::SamAutomaton sam(4096);
    gx::v04::sam::SamSpliceController ctrl(/*cli_flag=*/1);

    // Seed a 400-token prose prompt with distinct vocabulary
    std::vector<int32_t> prompt(400);
    for (int i = 0; i < 400; ++i) prompt[(size_t)i] = 10000 + i;
    sam.ingest_prompt(prompt.data(), prompt.size());

    // Generate 500 tokens of ordinary prose/chat containing occasional 3..9-token common phrases
    // copied from the prompt, plus one 11-token phrase (still strictly < L_min = 12!).
    std::vector<int32_t> prose;
    prose.reserve(500);
    int next_fresh = 50000;
    for (int i = 0; i < 500; ) {
        if (i == 50) {
            for (int k = 0; k < 5 && i < 500; ++k, ++i) prose.push_back(prompt[(size_t)(20 + k)]);
        } else if (i == 140) {
            for (int k = 0; k < 8 && i < 500; ++k, ++i) prose.push_back(prompt[(size_t)(100 + k)]);
        } else if (i == 260) {
            for (int k = 0; k < 9 && i < 500; ++k, ++i) prose.push_back(prompt[(size_t)(200 + k)]);
        } else if (i == 380) {
            for (int k = 0; k < 11 && i < 500; ++k, ++i) prose.push_back(prompt[(size_t)(300 + k)]);
        } else {
            prose.push_back(next_fresh++);
            ++i;
        }
    }

    int false_bursts = 0;
    const auto t0 = std::chrono::steady_clock::now();
    for (size_t i = 0; i < prose.size(); ++i) {
        sam.extend(prose[i]);
        gx::v04::sam::SamDecision dec{};
        const auto act = ctrl.decide(sam, 16, 128, (int)(prose.size() - i), 4096, dec);
        if (act == gx::v04::sam::SamAction::kWmmaPfBurst) ++false_bursts;
    }
    const auto t1 = std::chrono::steady_clock::now();
    const double us_per_q =
        std::chrono::duration<double, std::micro>(t1 - t0).count() / (double)prose.size();

    CHECK(false_bursts == 0, "expected 0 false PfBurst triggers on prose, got %d", false_bursts);
    CHECK(us_per_q < 2.0, "expected < 2.0 us/query on prose, measured %.3f us", us_per_q);

    // Adversarial low-accept prompt: verify cooldown (2 windows) + EMA backoff (< 0.45)
    gx::v04::sam::SamSpliceController adv(/*cli_flag=*/1);
    gx::v04::sam::SamDecision dec{};
    // Trigger burst 1 (match_len=20, avail_cont=64)
    auto act = adv.decide_from_match(20, 64, 100, 16, 128, 256, 4096, dec);
    CHECK(act == gx::v04::sam::SamAction::kWmmaPfBurst && dec.draft_len == 31,
          "adv burst 1 expected kWmmaPfBurst draft=31, got act=%d d=%d", (int)act, dec.draft_len);

    // Low-accept miss: 2 / 31 = 6.45% (< 25%) -> cooldown=2, alpha = 0.7*0.75 + 0.3*(2/31) = 0.54435
    adv.on_burst_result(31, 2, 128);
    const float exp_a1 = 0.7f * 0.75f + 0.3f * (2.0f / 31.0f);
    CHECK(std::fabs(adv.alpha_sam() - exp_a1) < 1e-5f,
          "alpha_sam mismatch: got %.6f != %.6f", adv.alpha_sam(), exp_a1);
    CHECK(adv.cooldown() == 2 && adv.cur_burst_cap() == 32 && adv.burst_streak() == 0,
          "miss cooldown failed: cd=%d cap=%d streak=%d",
          adv.cooldown(), adv.cur_burst_cap(), adv.burst_streak());

    // Next 2 windows MUST fall back to DFlash-2 despite match_len=20!
    for (int w = 0; w < 2; ++w) {
        act = adv.decide_from_match(20, 64, 100, 16, 128, 256, 4096, dec);
        CHECK(act == gx::v04::sam::SamAction::kFallbackDFlash2,
              "cooldown window %d expected kFallbackDFlash2, got %d", w, (int)act);
        adv.on_non_burst_window();
    }
    CHECK(adv.cooldown() == 0, "cooldown should reach 0 after 2 fallback windows, got %d", adv.cooldown());

    // Window 3: cooldown cleared, alpha still 0.544 >= 0.45 -> allows 1 retry burst
    act = adv.decide_from_match(20, 64, 100, 16, 128, 256, 4096, dec);
    CHECK(act == gx::v04::sam::SamAction::kWmmaPfBurst, "expected retry burst after cooldown");

    // Second miss: 1 / 31 -> alpha drops to 0.7*0.54435 + 0.3*(1/31) = 0.3907 < 0.45!
    adv.on_burst_result(31, 1, 128);
    CHECK(adv.alpha_sam() < 0.45f, "expected alpha_sam < 0.45 after 2nd miss, got %.4f", adv.alpha_sam());
    // Clear cooldown windows
    adv.on_non_burst_window();
    adv.on_non_burst_window();
    CHECK(adv.cooldown() == 0, "cooldown should be 0");
    // Now even with cooldown == 0 and match_len == 40, EMA floor MUST permanently gate to DFlash-2!
    act = adv.decide_from_match(40, 100, 100, 16, 128, 256, 4096, dec);
    CHECK(act == gx::v04::sam::SamAction::kFallbackDFlash2,
          "expected EMA floor backoff to kFallbackDFlash2, got %d", (int)act);
}

// ---------------------------------------------------------------------------
// Test 4: Partial-Rejection State Rollback, Early-Exit lm_head Slicing,
//         Lazy V04BurstArena 0-B Idle Invariant, and GX_V04_WMMA=0 Override
// ---------------------------------------------------------------------------
void test_burst_slicing_rollback_arena_and_toggles() {
    using namespace gx::v04::w4;

    // 4a. Tile BN selection
    for (int T = 1; T <= 128; ++T) {
        const int bn = v04_burst_pick_tile_bn(T);
        const int want = (T <= 16) ? 16 : ((T <= 32) ? 32 : 64);
        CHECK(bn == want, "pick_tile_bn(%d): got %d != %d", T, bn, want);
    }

    // 4b. Early-exit lm_head slicing invariants
    const int test_Ts[] = {17, 31, 32, 33, 50, 64, 95, 128};
    const int test_Cs[] = {8, 16, 32};
    for (int T : test_Ts) {
        for (int cs : test_Cs) {
            const auto chunks = v04_burst_early_exit_chunks(T, cs);
            int covered = 0;
            for (const auto& c : chunks) {
                CHECK(c.off == covered, "chunk off %d != %d", c.off, covered);
                CHECK(c.len >= 1 && c.len <= cs, "chunk len %d out of [1..%d]", c.len, cs);
                covered += c.len;
            }
            CHECK(covered == T, "chunks covered %d != T=%d (cs=%d)", covered, T, cs);
        }
    }

    // 4c. Early-exit mismatch & rollback count computation (greedy + simulated DICE patterns)
    auto run_verify_sim = [&](int T, int chunk_sz, int inject_mismatch_at) {
        const int D = T - 1;
        std::vector<int32_t> drafts((size_t)D);
        std::vector<int32_t> verified((size_t)T);
        for (int i = 0; i < D; ++i) {
            drafts[(size_t)i]   = 100 + i;
            verified[(size_t)i] = 100 + i;
        }
        verified[(size_t)D] = 9999;  // bonus token
        if (inject_mismatch_at >= 0 && inject_mismatch_at < D) {
            verified[(size_t)inject_mismatch_at] = 7777 + inject_mismatch_at;
        }

        const auto chunks = v04_burst_early_exit_chunks(T, chunk_sz);
        int first_mm = D;
        int chunks_run = 0;
        for (const auto& ch : chunks) {
            ++chunks_run;
            int mm = -1;
            if (v04_burst_eval_chunk(ch.off, ch.len, D, drafts.data(),
                                     verified.data() + ch.off, mm)) {
                first_mm = mm;
                break;
            }
        }
        const auto out = v04_burst_finalize_outcome(
            T, D, first_mm, chunks_run, (int)chunks.size(), verified[(size_t)first_mm]);

        const int want_mm = (inject_mismatch_at >= 0 && inject_mismatch_at < D) ? inject_mismatch_at : D;
        const int want_a  = want_mm + 1;
        CHECK(out.first_mismatch == want_mm, "T=%d mm=%d: got %d", T, want_mm, out.first_mismatch);
        CHECK(out.accepted == want_a && out.accepted >= 1 && out.accepted <= T,
              "T=%d a=%d != %d", T, out.accepted, want_a);
        CHECK(out.bonus_tok == verified[(size_t)want_mm], "bonus_tok mismatch");
        CHECK(out.all_accepted == (want_mm == D), "all_accepted flag mismatch");
        CHECK(out.partial_reject == (want_a < T), "partial_reject flag mismatch");
        if (want_mm < chunk_sz) {
            CHECK(out.chunks_run == 1, "early exit failed: expected 1 chunk, ran %d", out.chunks_run);
        }

        // Simulate stateful GDN 4-tap conv + scalar state rollback vs sequential T=1 replay!
        const float cw[4] = {0.25f, -0.5f, 0.75f, 1.125f};
        auto conv4_exact_host = [&](float h0, float h1, float h2, float x) -> float {
            float s = cw[1] * h1;
            s = std::fma(cw[0], h0, s);
            s = std::fma(cw[2], h2, s);
            s = std::fma(cw[3], x, s);
            return s;
        };
        float snap_h[3] = {0.1f, -0.2f, 0.3f};
        float snap_s    = 1.25f;

        // Forward speculative pass over all T tokens (saving qkv_t)
        std::vector<float> qkv_t((size_t)T);
        float spec_h[3] = {snap_h[0], snap_h[1], snap_h[2]};
        float spec_s    = snap_s;
        for (int t = 0; t < T; ++t) {
            qkv_t[(size_t)t] = 0.05f * (float)(t + 1);
            const float y = conv4_exact_host(spec_h[0], spec_h[1], spec_h[2], qkv_t[(size_t)t]);
            spec_h[0] = spec_h[1]; spec_h[1] = spec_h[2]; spec_h[2] = qkv_t[(size_t)t];
            spec_s = std::fma(0.95f, spec_s, y);
        }
        // Rollback from snap using exact accepted count `a = out.accepted`
        float rb_h[3] = {snap_h[0], snap_h[1], snap_h[2]};
        float rb_s    = snap_s;
        for (int t = 0; t < out.accepted; ++t) {
            const float y = conv4_exact_host(rb_h[0], rb_h[1], rb_h[2], qkv_t[(size_t)t]);
            rb_h[0] = rb_h[1]; rb_h[1] = rb_h[2]; rb_h[2] = qkv_t[(size_t)t];
            rb_s = std::fma(0.95f, rb_s, y);
        }
        // Reference sequential T=1 replay of only `a` committed tokens
        float seq_h[3] = {snap_h[0], snap_h[1], snap_h[2]};
        float seq_s    = snap_s;
        for (int t = 0; t < want_a; ++t) {
            const float x = 0.05f * (float)(t + 1);
            const float y = conv4_exact_host(seq_h[0], seq_h[1], seq_h[2], x);
            seq_h[0] = seq_h[1]; seq_h[1] = seq_h[2]; seq_h[2] = x;
            seq_s = std::fma(0.95f, seq_s, y);
        }
        CHECK(std::memcmp(&rb_s, &seq_s, sizeof(float)) == 0 &&
              std::memcmp(rb_h, seq_h, sizeof(rb_h)) == 0,
              "T=%d a=%d rollback state not 0-ULP bit-exact to sequential T=1!", T, out.accepted);
    };

    run_verify_sim(64, 16, 0);    // immediate mismatch -> a=1, 1 chunk run
    run_verify_sim(64, 16, 19);   // mid-burst mismatch -> a=20, 2 chunks run (skip 3 & 4)
    run_verify_sim(64, 16, 62);   // last draft mismatch -> a=63
    run_verify_sim(64, 16, -1);   // 100% accept -> a=64
    run_verify_sim(128, 16, 47);  // 35B T=128 DICE partial accept -> a=48, 3 chunks run (skip 4..8)
    run_verify_sim(32, 8, 11);    // QFN chunk_sz=8 -> a=12, 2 chunks run

    // 4d. V04BurstPlan across all 3 Specs
    {
        const auto p35_tp2 = make_v04_burst_plan<gx::Qwen4_35B_TP2_Spec>(64);
        CHECK(p35_tp2.T == 64 && p35_tp2.tile_bn == 64 && p35_tp2.is_tp2 &&
              p35_tp2.ar_blocks == 16 && p35_tp2.head_num_chunks == 4 && p35_tp2.single_pass,
              "35B TP2 plan mismatch");

        const auto p35_tp1 = make_v04_burst_plan<gx::Qwen4_35B_TP1_Spec>(24);
        CHECK(p35_tp1.T == 24 && p35_tp1.tile_bn == 32 && !p35_tp1.is_tp2 &&
              p35_tp1.ar_blocks == 0 && p35_tp1.head_num_chunks == 2 && p35_tp1.single_pass,
              "35B TP1 plan mismatch");

        const auto pqfn = make_v04_burst_plan<gx::QfnSpec>(128);  // clamped to 64 on QFN!
        CHECK(pqfn.T == 64 && pqfn.k_burst_max_t == 64 && pqfn.k_max_t_std == 8 &&
              pqfn.tile_bn == 64 && pqfn.is_tp2 && pqfn.head_num_chunks == 8,
              "QFN plan mismatch: T=%d chunks=%d", pqfn.T, pqfn.head_num_chunks);

        const auto pqfn1 = make_v04_burst_plan<gx::Qfn_TP1_Spec>(128);  // clamped to 64 on QFN TP1!
        CHECK(pqfn1.T == 64 && pqfn1.k_burst_max_t == 64 && pqfn1.k_max_t_std == 8 &&
              pqfn1.tile_bn == 64 && !pqfn1.is_tp2 && pqfn1.ar_blocks == 0 &&
              pqfn1.head_num_chunks == 8 && pqfn1.single_pass,
              "QFN TP1 plan mismatch: T=%d chunks=%d", pqfn1.T, pqfn1.head_num_chunks);
    }

    // 4e. Lazy V04BurstArena 0-B idle invariant across all 4 Specs
    {
        V04BurstArena<gx::Qwen4_35B_TP2_Spec> a35_2;
        CHECK(a35_2.is_idle() && a35_2.vram_bytes() == 0u && a35_2.host_bytes() == 0u,
              "35B TP2 arena must be 0 B when idle");
        CHECK(a35_2.ensure_ready(0, 128, true, 5, false), "35B TP2 ensure_ready failed");
        const size_t v0 = a35_2.vram_bytes();
        const size_t h0 = a35_2.host_bytes();
        CHECK(v0 > 0u && h0 > 0u && !a35_2.is_idle(), "35B TP2 active arena bytes must be > 0");
        // Dedicated TP=2 AR ring is accounted in host_bytes
        const auto fp = v04_compute_arena_footprint<gx::Qwen4_35B_TP2_Spec>(128, true, 5, false);
        CHECK(fp.ar_host_bytes == 2u * 4u * 128u * 2048u * 4u + 2u * 4u * 256u * 4u,
              "unexpected TP2 AR ring byte count: %zu", fp.ar_host_bytes);
        CHECK(a35_2.ensure_ready(0, 128, true, 5, false) &&
              a35_2.vram_bytes() == v0 && a35_2.host_bytes() == h0,
              "idempotent ensure_ready altered byte counts");
        a35_2.free_arena();
        CHECK(a35_2.is_idle() && a35_2.vram_bytes() == 0u && a35_2.host_bytes() == 0u,
              "35B TP2 arena must return to 0 B after free_arena()");

        V04BurstArena<gx::Qwen4_35B_TP1_Spec> a35_1;
        CHECK(a35_1.is_idle(), "35B TP1 idle check");
        CHECK(a35_1.ensure_ready(0, 128, true, 5, false), "35B TP1 ensure_ready failed");
        const auto fp1 = v04_compute_arena_footprint<gx::Qwen4_35B_TP1_Spec>(128, true, 5, false);
        CHECK(fp1.ar_host_bytes == 0u && fp1.ar_vram_bytes == 0u,
              "TP1 must allocate 0 B for AR bounce ring");
        a35_1.free_arena();
        CHECK(a35_1.is_idle(), "35B TP1 post-free idle check");

        V04BurstArena<gx::QfnSpec> aqfn;
        CHECK(aqfn.is_idle(), "QFN idle check");
        CHECK(aqfn.ensure_ready(0, 64, true, 0, false), "QFN ensure_ready failed");
        CHECK(aqfn.vram_bytes() > 0u && aqfn.host_bytes() > 0u, "QFN active bytes > 0");
        aqfn.free_arena();
        CHECK(aqfn.is_idle(), "QFN post-free idle check");

        V04BurstArena<gx::Qfn_TP1_Spec> aqfn1;
        CHECK(aqfn1.is_idle(), "QFN TP1 idle check");
        CHECK(aqfn1.ensure_ready(0, 64, true, 0, false), "QFN TP1 ensure_ready failed");
        const auto fp_qfn1 = v04_compute_arena_footprint<gx::Qfn_TP1_Spec>(64, true, 0, false);
        CHECK(fp_qfn1.ar_host_bytes == 0u && fp_qfn1.ar_vram_bytes == 0u,
              "QFN TP1 must allocate 0 B for AR bounce ring");
        CHECK(aqfn1.vram_bytes() > 0u && aqfn1.host_bytes() > 0u, "QFN TP1 active bytes > 0");
        aqfn1.free_arena();
        CHECK(aqfn1.is_idle(), "QFN TP1 post-free idle check");
    }

    // 4f. Toggle precedence & GX_V04_WMMA=0 master kill-switch
    {
        using namespace gx::v04::sam;
        ::unsetenv("GX_V04_WMMA");
        ::unsetenv("GX_V04_SAM_BURST");
        ::unsetenv("GX_V04_SAM_LMIN");
        ::unsetenv("GX_V04_SAM_ALPHA_MIN");

        CHECK(!v04_sam_burst_env(), "default pre-cert GX_V04_SAM_BURST must be false");
        CHECK(v04_sam_burst_env(1), "cli_flag=1 must enable when GX_V04_WMMA unset");
        CHECK(!v04_sam_burst_env(0), "cli_flag=0 must disable");
        CHECK(v04_sam_lmin() == 12, "default L_min must be 12");
        CHECK(std::fabs(v04_sam_alpha_floor() - 0.45f) < 1e-6f, "default alpha floor must be 0.45");

        ::setenv("GX_V04_SAM_BURST", "1", 1);
        CHECK(v04_sam_burst_env(), "GX_V04_SAM_BURST=1 must enable");
        CHECK(!v04_sam_burst_env(0), "cli_flag=0 overrides env=1");

        // Master kill-switch GX_V04_WMMA=0 MUST override BOTH env=1 AND cli_flag=1!
        ::setenv("GX_V04_WMMA", "0", 1);
        CHECK(!v04_sam_burst_env(), "GX_V04_WMMA=0 must override GX_V04_SAM_BURST=1");
        CHECK(!v04_sam_burst_env(1), "GX_V04_WMMA=0 must override cli_flag=1");

        // Verify controller respects GX_V04_WMMA=0 at runtime
        SamSpliceController ctl(/*cli_flag=*/1);
        SamDecision d{};
        const auto act = ctl.decide_from_match(24, 64, 100, 16, 128, 256, 4096, d);
        CHECK(act != SamAction::kWmmaPfBurst,
              "GX_V04_WMMA=0 must prevent kWmmaPfBurst even with match_len=24");

        // Clamping checks
        ::setenv("GX_V04_SAM_LMIN", "1", 1);
        CHECK(v04_sam_lmin() == 4, "L_min lower clamp failed");
        ::setenv("GX_V04_SAM_LMIN", "999", 1);
        CHECK(v04_sam_lmin() == 64, "L_min upper clamp failed");
        ::setenv("GX_V04_SAM_ALPHA_MIN", "0.001", 1);
        CHECK(std::fabs(v04_sam_alpha_floor() - 0.05f) < 1e-6f, "alpha lower clamp failed");
        ::setenv("GX_V04_SAM_ALPHA_MIN", "5.0", 1);
        CHECK(std::fabs(v04_sam_alpha_floor() - 0.99f) < 1e-6f, "alpha upper clamp failed");

        ::unsetenv("GX_V04_WMMA");
        ::unsetenv("GX_V04_SAM_BURST");
        ::unsetenv("GX_V04_SAM_LMIN");
        ::unsetenv("GX_V04_SAM_ALPHA_MIN");
    }
}

}  // namespace

int main() {
    test_blumer_sam_exactness();
    test_multi_hunk_file_edit_and_splice();
    test_prose_anti_regression_and_backoff();
    test_burst_slicing_rollback_arena_and_toggles();

    std::printf("host_unit_v040_w4_burst_sam: %d/%d checks passed (%d failed)\n",
                g_checks - g_fails, g_checks, g_fails);
    return (g_fails == 0) ? 0 : 1;
}
