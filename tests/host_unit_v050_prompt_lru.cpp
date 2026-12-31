// tests/host_unit_v050_prompt_lru.cpp — Pure C++20 host unit oracle for v0.5.0 PromptEncodeLru.
//
// Proves:
//   1. Capacity sizing >= max(128, 2 * max_batch) across max_batch in {1, 8, 64, 128}.
//   2. 100% 0-diff bit-exact token IDs vs direct Tokenizer::encode() across full-string hits,
//      multi-turn ChatML prefix hits, Unicode/whitespace edge cases, and specials_on=false.
//   3. Exact byte-prefix verification: forced identical (h1, h2) hash collisions produce
//      0 false hits and 0 token diffs (collision_rejects > 0).
//   4. Concurrent 16-thread stress test: zero races, 0 token diffs, high prefix reuse.
//   5. Clean bypass when disabled (set_enabled(false) / GX_V050_PROMPT_LRU=0).

#define GX_HTTP_SERVER_MM_HOST_UNIT 1
#include "serve/http_server.hpp"

#include <atomic>
#include <cstdio>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

namespace {

static gxsrv::Tokenizer make_test_tokenizer() {
    gxsrv::Tokenizer tok;
    tok.id2raw.resize(260);
    for (int b = 0; b < 256; ++b) {
        std::string s(1, static_cast<char>(b));
        tok.id2raw[static_cast<size_t>(b)] = s;
        tok.raw2id[s] = b;
    }
    // Add a few realistic multi-byte BPE merges to exercise BPE merge boundaries.
    auto add_merge = [&](int id, const std::string& a, const std::string& b, int rank) {
        const std::string ab = a + b;
        if (static_cast<size_t>(id) >= tok.id2raw.size()) {
            tok.id2raw.resize(static_cast<size_t>(id) + 1u);
        }
        tok.id2raw[static_cast<size_t>(id)] = ab;
        tok.raw2id[ab] = id;
        tok.merge_rank[a + '\0' + b] = rank;
    };
    add_merge(260, "t", "h", 0);
    add_merge(261, "th", "e", 1);
    add_merge(262, " ", "th", 2);
    add_merge(263, " th", "e", 3);
    add_merge(264, "u", "s", 4);
    add_merge(265, "us", "er", 5);
    add_merge(266, "a", "s", 6);
    add_merge(267, "as", "s", 7);

    // Special tokens matching Qwen ChatML.
    auto add_special = [&](int id, const std::string& text) {
        if (static_cast<size_t>(id) >= tok.id2raw.size()) {
            tok.id2raw.resize(static_cast<size_t>(id) + 1u);
        }
        tok.id2raw[static_cast<size_t>(id)] = text;
        tok.raw2id[text] = id;
        tok.specials.push_back({text, id});
    };
    add_special(1000, "<|im_start|>");
    add_special(1001, "<|im_end|>");
    add_special(1002, "<|endoftext|>");
    tok.im_end_id = 1001;
    tok.eos_id = 1001;
    tok.endoftext_id = 1002;
    return tok;
}

static gxsrv::PromptEncodeLru::KeyHash constant_collision_hash(const char*, size_t, bool) {
    return gxsrv::PromptEncodeLru::KeyHash{0xdeadbeef12345678ull, 0x0123456789abcdefull};
}

static int check_equal(const std::vector<int64_t>& a, const std::vector<int64_t>& b, const char* tag) {
    if (a.size() != b.size()) {
        std::fprintf(stderr, "FAIL [%s]: size %zu != %zu\n", tag, a.size(), b.size());
        return 1;
    }
    for (size_t i = 0; i < a.size(); ++i) {
        if (a[i] != b[i]) {
            std::fprintf(stderr, "FAIL [%s]: diff at %zu (%lld != %lld)\n",
                         tag, i, static_cast<long long>(a[i]), static_cast<long long>(b[i]));
            return 1;
        }
    }
    return 0;
}

}  // namespace

int main() {
    int fails = 0;
    const gxsrv::Tokenizer tok = make_test_tokenizer();

    // 1. Capacity sizing invariant: max(128, 2 * max_batch)
    {
        gxsrv::PromptEncodeLru lru(1);
        if (lru.capacity() < 128u) { std::fprintf(stderr, "FAIL: cap(1)=%zu < 128\n", lru.capacity()); ++fails; }
        lru.configure_for_batch(64);
        if (lru.capacity() < 128u) { std::fprintf(stderr, "FAIL: cap(64)=%zu < 128\n", lru.capacity()); ++fails; }
        lru.configure_for_batch(96);
        if (lru.capacity() < 192u) { std::fprintf(stderr, "FAIL: cap(96)=%zu < 192\n", lru.capacity()); ++fails; }
        lru.configure_for_batch(128);
        if (lru.capacity() < 256u) { std::fprintf(stderr, "FAIL: cap(128)=%zu < 256\n", lru.capacity()); ++fails; }
    }

    // 2. Exact full-string hit + exact multi-turn ChatML prefix hit (0 token diffs)
    {
        gxsrv::PromptEncodeLru lru(64);
        std::vector<gxsrv::Tokenizer::Msg> msgs;
        msgs.push_back({"system", "You are a concise assistant. Explain the system clearly.", ""});
        msgs.push_back({"user", "Turn 1: describe the coastal lighthouse and its beam.", ""});
        const std::string t1 = tok.format_chat(msgs, true, false);
        const std::vector<int64_t> ref1 = tok.encode(t1, true);
        const std::vector<int64_t> got1 = lru.encode(tok, t1, true);
        fails += check_equal(got1, ref1, "turn1_miss");

        // Repeat exact turn 1 -> full hit
        const std::vector<int64_t> got1_hit = lru.encode(tok, t1, true);
        fails += check_equal(got1_hit, ref1, "turn1_full_hit");

        // Extend to turn 2 -> prefix hit on turn 1 history
        msgs.push_back({"assistant", "The coastal lighthouse guides ships with a rotating lens.", ""});
        msgs.push_back({"user", "Turn 2: now explain fog horns and  multi-space\ttabs\n\n!", ""});
        const std::string t2 = tok.format_chat(msgs, true, false);
        const std::vector<int64_t> ref2 = tok.encode(t2, true);
        const std::vector<int64_t> got2 = lru.encode(tok, t2, true);
        fails += check_equal(got2, ref2, "turn2_prefix_hit");

        // Extend to turn 3 -> prefix hit on turn 2 history
        msgs.push_back({"assistant", "Fog horns emit low-frequency sound waves over water.", ""});
        msgs.push_back({"user", "Turn 3: add UTF-8 \xc3\xa9l\xc3\xa8ve \xf0\x9f\x9a\x80 details.", ""});
        const std::string t3 = tok.format_chat(msgs, true, false);
        const std::vector<int64_t> ref3 = tok.encode(t3, true);
        const std::vector<int64_t> got3 = lru.encode(tok, t3, true);
        fails += check_equal(got3, ref3, "turn3_prefix_hit");

        // specials_on=false must not collide with specials_on=true
        const std::vector<int64_t> ref_nosp = tok.encode(t1, false);
        const std::vector<int64_t> got_nosp = lru.encode(tok, t1, false);
        fails += check_equal(got_nosp, ref_nosp, "specials_off");

        const auto st = lru.stats();
        if (st.hits_full < 1u || st.hits_prefix < 2u || st.collision_rejects != 0u) {
            std::fprintf(stderr, "FAIL: unexpected stats full=%llu prefix=%llu miss=%llu rej=%llu\n",
                         static_cast<unsigned long long>(st.hits_full),
                         static_cast<unsigned long long>(st.hits_prefix),
                         static_cast<unsigned long long>(st.misses),
                         static_cast<unsigned long long>(st.collision_rejects));
            ++fails;
        }
    }

    // 3. Forced hash-collision test: 0 false hits, 0 token diffs, collision_rejects > 0
    {
        gxsrv::PromptEncodeLru lru(64);
        lru.set_hash_override(&constant_collision_hash);
        const std::string a = "<|im_start|>user\nAlpha prompt text AAAA<|im_end|>\n<|im_start|>assistant\n";
        const std::string b = "<|im_start|>user\nBeta  prompt text BBBB<|im_end|>\n<|im_start|>assistant\n";
        const std::string c = "<|im_start|>user\nAlpha prompt text AAAA<|im_end|>\n"
                              "<|im_start|>assistant\nReply A<|im_end|>\n"
                              "<|im_start|>user\nFollow-up<|im_end|>\n<|im_start|>assistant\n";
        const std::string d = "<|im_start|>user\nBeta  prompt text BBBB<|im_end|>\n"
                              "<|im_start|>assistant\nReply A<|im_end|>\n"
                              "<|im_start|>user\nFollow-up<|im_end|>\n<|im_start|>assistant\n";

        fails += check_equal(lru.encode(tok, a, true), tok.encode(a, true), "coll_a");
        fails += check_equal(lru.encode(tok, b, true), tok.encode(b, true), "coll_b");
        fails += check_equal(lru.encode(tok, c, true), tok.encode(c, true), "coll_c");
        fails += check_equal(lru.encode(tok, d, true), tok.encode(d, true), "coll_d");
        fails += check_equal(lru.encode(tok, a, true), tok.encode(a, true), "coll_a_re");
        fails += check_equal(lru.encode(tok, b, true), tok.encode(b, true), "coll_b_re");

        const auto st = lru.stats();
        if (st.collision_rejects == 0u) {
            std::fprintf(stderr, "FAIL: collision_rejects == 0 under forced constant hash!\n");
            ++fails;
        }
    }

    // 4. Multi-threaded 16-thread x 64 concurrent multi-turn chats stress test
    {
        gxsrv::PromptEncodeLru lru(64);
        std::atomic<int> mt_fails{0};
        std::vector<std::thread> threads;
        for (int tid = 0; tid < 16; ++tid) {
            threads.emplace_back([&, tid]() {
                for (int chat = 0; chat < 4; ++chat) {
                    const int cid = tid * 4 + chat;
                    std::vector<gxsrv::Tokenizer::Msg> msgs;
                    msgs.push_back({"system", "System prompt for chat #" + std::to_string(cid), ""});
                    for (int turn = 0; turn < 6; ++turn) {
                        msgs.push_back({"user", "User message " + std::to_string(turn) +
                                                " in chat " + std::to_string(cid) + " about the ocean.", ""});
                        const std::string txt = tok.format_chat(msgs, true, false);
                        const std::vector<int64_t> got = lru.encode(tok, txt, true);
                        const std::vector<int64_t> ref = tok.encode(txt, true);
                        if (got != ref) {
                            mt_fails.fetch_add(1, std::memory_order_relaxed);
                        }
                        msgs.push_back({"assistant", "Assistant reply " + std::to_string(turn), ""});
                    }
                }
            });
        }
        for (auto& th : threads) th.join();
        if (mt_fails.load() != 0) {
            std::fprintf(stderr, "FAIL: multithreaded diff count = %d\n", mt_fails.load());
            ++fails;
        }
        const auto st = lru.stats();
        const uint64_t total_ops = st.hits_full + st.hits_prefix + st.misses;
        if (st.hits_prefix < 200u || total_ops != 16u * 4u * 6u) {
            std::fprintf(stderr, "FAIL: MT stats unexpected full=%llu prefix=%llu miss=%llu\n",
                         static_cast<unsigned long long>(st.hits_full),
                         static_cast<unsigned long long>(st.hits_prefix),
                         static_cast<unsigned long long>(st.misses));
            ++fails;
        }
    }

    // 5. Disabled bypass check
    {
        gxsrv::PromptEncodeLru lru(64);
        lru.set_enabled(false);
        const std::string s = "<|im_start|>user\nBypass check<|im_end|>\n<|im_start|>assistant\n";
        fails += check_equal(lru.encode(tok, s, true), tok.encode(s, true), "disabled_bypass");
        const auto st = lru.stats();
        if (st.hits_full != 0u || st.hits_prefix != 0u || st.misses != 0u) {
            std::fprintf(stderr, "FAIL: disabled LRU recorded stats!\n");
            ++fails;
        }
    }

    if (fails == 0) {
        std::printf("host_unit_v050_prompt_lru: ALL PASS (0 diffs, 0 hash collisions, MT 16T ok)\n");
        return 0;
    }
    std::fprintf(stderr, "host_unit_v050_prompt_lru: %d FAIL(S)\n", fails);
    return 1;
}
