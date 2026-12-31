// http_server.hpp - OpenAI-compatible HTTP/1.1 + SSE server with multi-turn prefix reuse
// (§44.29 Phase 4C).  Included by tests/test_tp2_fast.hip, so it drives the already-loaded engine
// through that translation unit's own helpers (run_token_graph / run_batch_fast / pick_tok /
// read_logits / reset_state / set_pos / batch_snap_copy / mtp::spec_decode).
#pragma once

#include <arpa/inet.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <signal.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <random>
#include <string>
#include <thread>
#include <vector>

#include "json_mini.hpp"
#include "tokenizer.hpp"
#include "serve_agentic_parser.hpp"
#include "json_schema_mask_v05.hpp"
#include "../vision/vis_types.hpp"
#if !defined(GX_HTTP_SERVER_MM_HOST_UNIT)
#include "sampler.hpp"
#include "kv_nvme_store.hpp"
#endif

namespace gxsrv {

// ============================================================================
// v0.5.0 Host Fold-In: Sharded Lock-Free-Encode PromptEncodeLru
// ============================================================================
// Sized to max(128, 2 * max_batch) across 16 shards so concurrent HTTP worker
// threads keep Tokenizer::encode() 100% lock-free while avoiding repeated BPE
// re-encoding on multi-turn chats. Every lookup verifies exact byte-prefix
// equality (zero hash-only collisions, 0 token diffs vs direct tok.encode()).
// Enabled by default; set GX_V050_PROMPT_LRU=0 to bypass for A/B checks.

static inline bool prompt_lru_env_enabled() {
    const char* v = std::getenv("GX_V050_PROMPT_LRU");
    if (!v || !*v) return true;
    return std::atoi(v) != 0;
}

class PromptEncodeLru {
public:
    static constexpr size_t kNumShards     = 16u;
    static constexpr size_t kMinCapacity   = 128u;
    static constexpr size_t kMaxEntryBytes = 4u * 1024u * 1024u;
    static constexpr size_t kMaxProbeCuts  = 8u;

    struct Stats {
        uint64_t hits_full         = 0;
        uint64_t hits_prefix       = 0;
        uint64_t misses            = 0;
        uint64_t evictions         = 0;
        uint64_t collision_rejects = 0;
    };

    struct KeyHash {
        uint64_t h1 = 0;
        uint64_t h2 = 0;
    };

    using HashOverrideFn = KeyHash (*)(const char* data, size_t len, bool specials_on);

    explicit PromptEncodeLru(size_t max_batch = 1u) {
        enabled_.store(prompt_lru_env_enabled(), std::memory_order_relaxed);
        configure_for_batch(max_batch);
    }

    static size_t compute_capacity(size_t max_batch) noexcept {
        const size_t mb = (max_batch > 0u) ? max_batch : 1u;
        return std::max<size_t>(kMinCapacity, 2u * mb);
    }

    void configure_for_batch(size_t max_batch) {
        const size_t total_cap = compute_capacity(max_batch);
        const size_t per_shard = std::max<size_t>(
            8u, (total_cap + kNumShards - 1u) / kNumShards);
        for (size_t s = 0; s < kNumShards; ++s) {
            std::lock_guard<std::mutex> lk(shards_[s].mu);
            shards_[s].cap = per_shard;
            trim_locked(shards_[s]);
        }
        capacity_.store(per_shard * kNumShards, std::memory_order_relaxed);
    }

    size_t capacity() const noexcept {
        return capacity_.load(std::memory_order_relaxed);
    }

    void set_enabled(bool on) noexcept {
        enabled_.store(on, std::memory_order_relaxed);
    }

    bool enabled() const noexcept {
        return enabled_.load(std::memory_order_relaxed);
    }

    // Test-only hook to force deliberate hash collisions and prove exact byte verification.
    void set_hash_override(HashOverrideFn fn) noexcept {
        hash_override_.store(fn, std::memory_order_release);
    }

    void clear() {
        for (size_t s = 0; s < kNumShards; ++s) {
            std::lock_guard<std::mutex> lk(shards_[s].mu);
            shards_[s].entries.clear();
            shards_[s].clock = 0;
        }
        hits_full_.store(0, std::memory_order_relaxed);
        hits_prefix_.store(0, std::memory_order_relaxed);
        misses_.store(0, std::memory_order_relaxed);
        evictions_.store(0, std::memory_order_relaxed);
        collision_rejects_.store(0, std::memory_order_relaxed);
    }

    Stats stats() const noexcept {
        Stats st;
        st.hits_full         = hits_full_.load(std::memory_order_relaxed);
        st.hits_prefix       = hits_prefix_.load(std::memory_order_relaxed);
        st.misses            = misses_.load(std::memory_order_relaxed);
        st.evictions         = evictions_.load(std::memory_order_relaxed);
        st.collision_rejects = collision_rejects_.load(std::memory_order_relaxed);
        return st;
    }

    // Safe ChatML split check: <|im_end|>\n followed by <|im_start|> is a 0-diff
    // exact tokenization boundary whenever both special tokens exist and no special
    // token spans across the boundary.
    static bool has_safe_chatml_specials(const Tokenizer& tok) {
        if (tok.specials.empty()) return false;
        bool has_start = false;
        bool has_end   = false;
        for (const auto& sp : tok.specials) {
            if (sp.first == "<|im_start|>") has_start = true;
            else if (sp.first == "<|im_end|>") has_end = true;
            else {
                if (!sp.first.empty() && sp.first[0] == '\n') return false;
                if (sp.first.size() > 10u && sp.first.compare(0, 10u, "<|im_end|>") == 0)
                    return false;
            }
        }
        return has_start && has_end;
    }

    static std::vector<size_t> find_chatml_cuts(const std::string& text) {
        static constexpr const char kDelim[] = "<|im_end|>\n<|im_start|>";
        static constexpr size_t kEndLen      = 11u;  // strlen("<|im_end|>\n")
        static constexpr size_t kDelimLen    = 23u;  // strlen("<|im_end|>\n<|im_start|>")
        std::vector<size_t> cuts;
        if (text.size() < kDelimLen) return cuts;
        size_t pos = 0;
        while ((pos = text.find(kDelim, pos, kDelimLen)) != std::string::npos) {
            cuts.push_back(pos + kEndLen);
            pos += kEndLen;
        }
        return cuts;
    }

    std::vector<int64_t> encode(const Tokenizer& tok,
                                const std::string& text,
                                bool specials_on = true) {
        if (!enabled_.load(std::memory_order_relaxed) ||
            text.empty() || text.size() > kMaxEntryBytes) {
            return tok.encode(text, specials_on);
        }

        const uint64_t tok_tag = make_tok_tag(tok);
        const KeyHash full_kh  = hash_bytes(text.data(), text.size(), specials_on, tok_tag);

        // 1. Exact full-string hit check (strict byte equality).
        std::vector<int64_t> hit_ids;
        if (lookup_exact(full_kh, tok_tag, specials_on, text.data(), text.size(), hit_ids)) {
            hits_full_.fetch_add(1, std::memory_order_relaxed);
            return hit_ids;
        }

        // 2. Exact ChatML turn-boundary prefix hit check (strict byte-prefix equality).
        const bool can_prefix = specials_on && has_safe_chatml_specials(tok);
        std::vector<size_t> cuts;
        if (can_prefix) {
            cuts = find_chatml_cuts(text);
            const size_t n_cuts = cuts.size();
            const size_t min_idx = (n_cuts > kMaxProbeCuts) ? (n_cuts - kMaxProbeCuts) : 0u;
            for (size_t idx = n_cuts; idx > min_idx; --idx) {
                const size_t cut = cuts[idx - 1u];
                const KeyHash pkh = hash_bytes(text.data(), cut, true, tok_tag);
                std::vector<int64_t> prefix_ids;
                if (lookup_exact(pkh, tok_tag, true, text.data(), cut, prefix_ids)) {
                    // Shard lock is already released; encode only the new suffix lock-free.
                    const size_t last_cut = cuts.back();
                    std::vector<int64_t> full_ids;
                    if (last_cut > cut && last_cut < text.size()) {
                        const std::vector<int64_t> mid_ids =
                            tok.encode(text.substr(cut, last_cut - cut), true);
                        const std::vector<int64_t> end_ids =
                            tok.encode(text.substr(last_cut), true);
                        std::vector<int64_t> last_prefix_ids;
                        last_prefix_ids.reserve(prefix_ids.size() + mid_ids.size());
                        last_prefix_ids.insert(last_prefix_ids.end(), prefix_ids.begin(), prefix_ids.end());
                        last_prefix_ids.insert(last_prefix_ids.end(), mid_ids.begin(), mid_ids.end());
                        const KeyHash lkh = hash_bytes(text.data(), last_cut, true, tok_tag);
                        insert_entry(lkh, tok_tag, true, text.substr(0, last_cut), last_prefix_ids);
                        full_ids = std::move(last_prefix_ids);
                        full_ids.reserve(full_ids.size() + end_ids.size());
                        full_ids.insert(full_ids.end(), end_ids.begin(), end_ids.end());
                    } else {
                        const std::vector<int64_t> tail_ids = tok.encode(text.substr(cut), true);
                        full_ids = std::move(prefix_ids);
                        full_ids.reserve(full_ids.size() + tail_ids.size());
                        full_ids.insert(full_ids.end(), tail_ids.begin(), tail_ids.end());
                    }
                    insert_entry(full_kh, tok_tag, true, text, full_ids);
                    hits_prefix_.fetch_add(1, std::memory_order_relaxed);
                    return full_ids;
                }
            }
        }

        // 3. Miss: encode lock-free outside all shard mutexes.
        misses_.fetch_add(1, std::memory_order_relaxed);
        std::vector<int64_t> out;
        if (can_prefix && !cuts.empty()) {
            const size_t last_cut = cuts.back();
            if (last_cut > 0u && last_cut < text.size()) {
                std::vector<int64_t> p_ids = tok.encode(text.substr(0, last_cut), true);
                const std::vector<int64_t> t_ids = tok.encode(text.substr(last_cut), true);
                const KeyHash lkh = hash_bytes(text.data(), last_cut, true, tok_tag);
                insert_entry(lkh, tok_tag, true, text.substr(0, last_cut), p_ids);
                out = std::move(p_ids);
                out.reserve(out.size() + t_ids.size());
                out.insert(out.end(), t_ids.begin(), t_ids.end());
                insert_entry(full_kh, tok_tag, true, text, out);
                return out;
            }
        }
        out = tok.encode(text, specials_on);
        insert_entry(full_kh, tok_tag, specials_on, text, out);
        return out;
    }

private:
    struct Entry {
        uint64_t h1          = 0;
        uint64_t h2          = 0;
        uint64_t tok_tag     = 0;
        uint64_t stamp       = 0;
        bool     specials_on = true;
        std::string text;
        std::vector<int64_t> ids;
    };

    struct Shard {
        std::mutex mu;
        size_t cap     = 8u;
        uint64_t clock = 0u;
        std::vector<Entry> entries;
    };

    static inline uint64_t splitmix64(uint64_t x) noexcept {
        x += 0x9e3779b97f4a7c15ull;
        x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull;
        x = (x ^ (x >> 27)) * 0x94d049bb133111ebull;
        return x ^ (x >> 31);
    }

    static inline uint64_t make_tok_tag(const Tokenizer& tok) noexcept {
        uint64_t tag = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(&tok));
        tag ^= splitmix64(static_cast<uint64_t>(tok.id2raw.size()) + 0x1001ull);
        tag ^= splitmix64(static_cast<uint64_t>(tok.specials.size()) + 0x2003ull);
        return splitmix64(tag);
    }

    KeyHash hash_bytes(const char* data, size_t len, bool specials_on, uint64_t tok_tag) const noexcept {
        HashOverrideFn ov = hash_override_.load(std::memory_order_acquire);
        if (ov) return ov(data, len, specials_on);
        uint64_t h1 = 14695981039346656037ull ^ tok_tag ^ (specials_on ? 0x9e3779b97f4a7c15ull : 0ull);
        uint64_t h2 = 0xcbf29ce484222325ull ^ splitmix64(static_cast<uint64_t>(len));
        const unsigned char* p = reinterpret_cast<const unsigned char*>(data);
        for (size_t i = 0; i < len; ++i) {
            h1 ^= static_cast<uint64_t>(p[i]);
            h1 *= 1099511628211ull;
            h2 = (h2 * 1315423911ull) ^ (static_cast<uint64_t>(p[i]) + (i & 255u));
        }
        return KeyHash{splitmix64(h1), splitmix64(h2)};
    }

    bool lookup_exact(KeyHash kh, uint64_t tok_tag, bool specials_on,
                      const char* data, size_t len, std::vector<int64_t>& out_ids) {
        Shard& sh = shards_[static_cast<size_t>(kh.h1) & (kNumShards - 1u)];
        std::lock_guard<std::mutex> lk(sh.mu);
        for (auto& e : sh.entries) {
            if (e.h1 == kh.h1 && e.h2 == kh.h2 &&
                e.tok_tag == tok_tag && e.specials_on == specials_on) {
                if (e.text.size() == len &&
                    (len == 0u || std::memcmp(e.text.data(), data, len) == 0)) {
                    e.stamp = ++sh.clock;
                    out_ids = e.ids;
                    return true;
                }
                collision_rejects_.fetch_add(1, std::memory_order_relaxed);
            }
        }
        return false;
    }

    void trim_locked(Shard& sh) {
        while (sh.entries.size() > sh.cap) {
            size_t vic = 0u;
            uint64_t min_st = sh.entries[0].stamp;
            for (size_t i = 1u; i < sh.entries.size(); ++i) {
                if (sh.entries[i].stamp < min_st) {
                    min_st = sh.entries[i].stamp;
                    vic = i;
                }
            }
            sh.entries.erase(sh.entries.begin() + static_cast<std::ptrdiff_t>(vic));
            evictions_.fetch_add(1, std::memory_order_relaxed);
        }
    }

    void insert_entry(KeyHash kh, uint64_t tok_tag, bool specials_on,
                      std::string text, const std::vector<int64_t>& ids) {
        Shard& sh = shards_[static_cast<size_t>(kh.h1) & (kNumShards - 1u)];
        std::lock_guard<std::mutex> lk(sh.mu);
        for (auto& e : sh.entries) {
            if (e.h1 == kh.h1 && e.h2 == kh.h2 &&
                e.tok_tag == tok_tag && e.specials_on == specials_on &&
                e.text.size() == text.size() &&
                (text.empty() || std::memcmp(e.text.data(), text.data(), text.size()) == 0)) {
                e.stamp = ++sh.clock;
                e.ids = ids;
                return;
            }
        }
        if (sh.entries.size() >= sh.cap && sh.cap > 0u) {
            size_t vic = 0u;
            uint64_t min_st = sh.entries[0].stamp;
            for (size_t i = 1u; i < sh.entries.size(); ++i) {
                if (sh.entries[i].stamp < min_st) {
                    min_st = sh.entries[i].stamp;
                    vic = i;
                }
            }
            Entry& slot = sh.entries[vic];
            slot.h1 = kh.h1;
            slot.h2 = kh.h2;
            slot.tok_tag = tok_tag;
            slot.stamp = ++sh.clock;
            slot.specials_on = specials_on;
            slot.text = std::move(text);
            slot.ids = ids;
            evictions_.fetch_add(1, std::memory_order_relaxed);
            return;
        }
        Entry e;
        e.h1 = kh.h1;
        e.h2 = kh.h2;
        e.tok_tag = tok_tag;
        e.stamp = ++sh.clock;
        e.specials_on = specials_on;
        e.text = std::move(text);
        e.ids = ids;
        sh.entries.push_back(std::move(e));
    }

    Shard shards_[kNumShards];
    std::atomic<bool> enabled_{true};
    std::atomic<size_t> capacity_{kMinCapacity};
    std::atomic<HashOverrideFn> hash_override_{nullptr};
    std::atomic<uint64_t> hits_full_{0};
    std::atomic<uint64_t> hits_prefix_{0};
    std::atomic<uint64_t> misses_{0};
    std::atomic<uint64_t> evictions_{0};
    std::atomic<uint64_t> collision_rejects_{0};
};

static PromptEncodeLru g_prompt_lru;

// ============================================================================
// v0.3.5 Pure-C++ Multimodal Parsing, Expansion, Span-Key, & Slot-M-RoPE Helpers
// (Shared verbatim with tests/host_unit_v035_http_mm.cpp under GX_HTTP_SERVER_MM_HOST_UNIT)
// ============================================================================

struct MmContentPart {
    enum Kind { kText = 0, kImageUrl = 1 };
    Kind kind = kText;
    std::string text;
    std::string url;
};

enum class ImageUrlKind : int {
    kInvalid    = 0,
    kDataBase64 = 1,
    kLocalFile  = 2,
    kRemoteHttp = 3,
};

inline bool ascii_starts_with_ci(const std::string& s, const char* prefix) {
    const size_t n = std::strlen(prefix);
    if (s.size() < n) return false;
    for (size_t i = 0; i < n; ++i) {
        if (std::tolower((unsigned char)s[i]) != std::tolower((unsigned char)prefix[i]))
            return false;
    }
    return true;
}

inline bool classify_image_url(const std::string& url,
                               ImageUrlKind& out_kind,
                               std::string& out_payload_or_path,
                               std::string& err) {
    out_kind = ImageUrlKind::kInvalid;
    out_payload_or_path.clear();
    if (url.empty()) {
        err = "empty image_url";
        return false;
    }
    if (ascii_starts_with_ci(url, "http://") || ascii_starts_with_ci(url, "https://")) {
        out_kind = ImageUrlKind::kRemoteHttp;
        err = "remote http/https image_url fetch is disabled; provide data:image/...;base64,... or a local file path";
        return false;
    }
    if (ascii_starts_with_ci(url, "data:")) {
        const size_t comma = url.find(',');
        if (comma == std::string::npos) {
            err = "malformed data: image_url (missing comma)";
            return false;
        }
        const std::string meta = url.substr(5, comma - 5);
        std::string meta_lo;
        meta_lo.reserve(meta.size());
        for (char c : meta) meta_lo.push_back((char)std::tolower((unsigned char)c));
        if (meta_lo.compare(0, 6, "image/") != 0) {
            err = "unsupported data: MIME type (expected data:image/<fmt>;base64,...)";
            return false;
        }
        if (meta_lo.find(";base64") == std::string::npos) {
            err = "data:image URI must be base64-encoded (;base64,)";
            return false;
        }
        const std::string payload = url.substr(comma + 1);
        if (payload.empty()) {
            err = "empty base64 payload in data:image URI";
            return false;
        }
        out_kind = ImageUrlKind::kDataBase64;
        out_payload_or_path = payload;
        return true;
    }
    if (ascii_starts_with_ci(url, "file://")) {
        std::string p = url.substr(7);
        if (ascii_starts_with_ci(p, "localhost/")) p = p.substr(9);
        if (p.empty() || p[0] != '/') {
            err = "file:// image_url must resolve to an absolute local path";
            return false;
        }
        out_kind = ImageUrlKind::kLocalFile;
        out_payload_or_path = std::move(p);
        return true;
    }
    if (url[0] == '/') {
        out_kind = ImageUrlKind::kLocalFile;
        out_payload_or_path = url;
        return true;
    }
    err = "unsupported image_url scheme (expected data:image/...;base64,..., file://..., or absolute path)";
    return false;
}

inline bool parse_openai_mm_content_parts(const JValue* msg,
                                          std::vector<MmContentPart>& out,
                                          std::string& err) {
    out.clear();
    if (msg == nullptr) return true;
    const JValue* c = msg->find("content");
    if (c == nullptr || c->kind == JValue::kNull) return true;
    if (c->kind == JValue::kStr) {
        if (!c->str.empty()) {
            MmContentPart p;
            p.kind = MmContentPart::kText;
            p.text = c->str;
            out.push_back(std::move(p));
        }
        return true;
    }
    if (c->kind == JValue::kArr) {
        for (const JValue& part : c->arr) {
            if (part.kind == JValue::kStr) {
                if (!part.str.empty()) {
                    MmContentPart p;
                    p.kind = MmContentPart::kText;
                    p.text = part.str;
                    out.push_back(std::move(p));
                }
                continue;
            }
            if (part.kind != JValue::kObj) continue;
            const JValue* ty = part.find("type");
            const std::string tstr = (ty && ty->kind == JValue::kStr) ? ty->str : std::string();
            const JValue* iu = part.find("image_url");
            if (tstr == "image_url" || tstr == "input_image" || (tstr.empty() && iu != nullptr)) {
                if (iu == nullptr) {
                    err = "image_url content part missing image_url field";
                    return false;
                }
                std::string url;
                if (iu->kind == JValue::kObj) {
                    const JValue* u = iu->find("url");
                    if (u && u->kind == JValue::kStr) url = u->str;
                } else if (iu->kind == JValue::kStr) {
                    url = iu->str;
                }
                if (url.empty()) {
                    err = "image_url content part missing non-empty url";
                    return false;
                }
                MmContentPart p;
                p.kind = MmContentPart::kImageUrl;
                p.url = std::move(url);
                out.push_back(std::move(p));
                continue;
            }
            const JValue* t = part.find("text");
            if (t != nullptr && t->kind == JValue::kStr) {
                MmContentPart p;
                p.kind = MmContentPart::kText;
                p.text = t->str;
                out.push_back(std::move(p));
            }
        }
        return true;
    }
    return true;
}

inline std::vector<gx::vis::VisSpanKey> vis_spans_for_prefix(
    const std::vector<gx::vis::VisSpanKey>& spans, size_t prefix_len) {
    std::vector<gx::vis::VisSpanKey> out;
    for (const auto& sp : spans) {
        if ((size_t)sp.tok_start + (size_t)sp.tok_len > prefix_len) break;
        out.push_back(sp);
    }
    return out;
}

inline bool vis_spans_equal(const std::vector<gx::vis::VisSpanKey>& a,
                            const std::vector<gx::vis::VisSpanKey>& b) {
    if (a.size() != b.size()) return false;
    for (size_t i = 0; i < a.size(); ++i) {
        if (!a[i].same_span_and_content(b[i])) return false;
    }
    return true;
}

inline bool vis_pos_is_mid_image(const std::vector<gx::vis::VisSpanKey>& spans, int pos) {
    for (const auto& sp : spans) {
        if (pos <= sp.tok_start) break;
        if (pos < sp.tok_start + sp.tok_len) return true;
    }
    return false;
}

// Select ONLY uncached images whose tok_start falls within [from .. upto) and rebase emb_row0
// starting from 0 so Phase-0 GPU vision encoding completely skips already-cached images!
inline void select_uncached_vis_spans(const std::vector<gx::vis::PreprocImage>& all_imgs,
                                      const std::vector<gx::vis::VisSpanKey>& all_spans,
                                      int from, int upto,
                                      std::vector<gx::vis::PreprocImage>& out_imgs,
                                      std::vector<gx::vis::VisSpanKey>& out_spans,
                                      int32_t& out_total_llm) {
    out_imgs.clear();
    out_spans.clear();
    out_total_llm = 0;
    const size_t n = std::min(all_imgs.size(), all_spans.size());
    for (size_t i = 0; i < n; ++i) {
        const auto& sp = all_spans[i];
        if (sp.tok_start >= from && sp.tok_start < upto) {
            gx::vis::VisSpanKey rebased = sp;
            rebased.emb_row0 = out_total_llm;
            out_total_llm += sp.tok_len;
            out_imgs.push_back(all_imgs[i]);
            out_spans.push_back(rebased);
        }
    }
}

using ImageResolveFn = std::function<bool(const std::string& url,
                                          gx::vis::PreprocImage& out_img,
                                          std::string& err)>;

// Expand an OpenAI /v1/chat/completions JSON body into token IDs + PreprocImages + VisSpanKeys,
// preserving exact interleaved order of text and image_url parts without emitting literal
// "<|image_pad|>" strings into BPE tokenization.
// v0.6.0 NemoChonk `reasoning_effort` (`low`|`high`|`max`, default `"high"`) parser.
static inline std::string parse_reasoning_effort_json(const JValue& root) {
    std::string raw = "high";
    if (const JValue* kw = root.find("chat_template_kwargs")) {
        if (const JValue* re = kw->find("reasoning_effort")) {
            raw = re->as_str(raw);
        }
    }
    if (const JValue* re = root.find("reasoning_effort")) {
        raw = re->as_str(raw);
    }
    return Tokenizer::normalize_reasoning_effort(raw);
}

inline bool expand_multimodal_prompt(const Tokenizer& tok,
                                     const JValue& root,
                                     bool mmproj_loaded,
                                     const ImageResolveFn& resolve_image,
                                     std::vector<int64_t>& out_ids,
                                     std::vector<gx::vis::PreprocImage>& out_imgs,
                                     std::vector<gx::vis::VisSpanKey>& out_spans,
                                     int& out_snap_skip_tail,
                                     bool& out_enable_thinking,
                                     std::string& err,
                                     int* out_sys_prefix_end = nullptr) {
    out_ids.clear();
    out_imgs.clear();
    out_spans.clear();
    out_snap_skip_tail = 0;
    out_enable_thinking = false;
    if (out_sys_prefix_end) *out_sys_prefix_end = 0;

    const JValue* msgs = root.find("messages");
    if (msgs == nullptr || msgs->kind != JValue::kArr) {
        err = "messages[] is required";
        return false;
    }

    struct ParsedMsg {
        std::string role;
        std::vector<MmContentPart> parts;
        std::string tool_calls_text;
    };
    std::vector<ParsedMsg> pmsgs;
    pmsgs.reserve(msgs->arr.size());
    size_t total_images = 0;
    for (const JValue& m : msgs->arr) {
        ParsedMsg pm;
        const JValue* role = m.find("role");
        pm.role = (role != nullptr) ? role->as_str("user") : std::string("user");
        if (!parse_openai_mm_content_parts(&m, pm.parts, err)) return false;
        for (const auto& pt : pm.parts) {
            if (pt.kind == MmContentPart::kImageUrl) ++total_images;
        }
        pm.tool_calls_text = format_history_tool_calls(&m);
        pmsgs.push_back(std::move(pm));
    }

    bool thinking = false;
    if (const JValue* kw = root.find("chat_template_kwargs")) {
        if (const JValue* et = kw->find("enable_thinking")) thinking = et->as_bool(false);
    }
    if (const JValue* et = root.find("enable_thinking")) thinking = et->as_bool(thinking);
    out_enable_thinking = thinking;
    const std::string tools_block =
        build_tools_system_block(root.find("tools"), root.find("tool_choice"));

    // Text-only fast path: 100% identical to v0.3.0 chat_tokens()!
    if (total_images == 0) {
        std::vector<Tokenizer::Msg> tmsgs;
        tmsgs.reserve(pmsgs.size());
        for (const auto& pm : pmsgs) {
            Tokenizer::Msg tm;
            tm.role = pm.role;
            for (const auto& pt : pm.parts) tm.content += pt.text;
            tm.tool_calls_text = pm.tool_calls_text;
            tmsgs.push_back(std::move(tm));
        }
        const std::string text = tok.is_tekken_num3
            ? tok.format_chat_nemochonk(tmsgs, true, parse_reasoning_effort_json(root), tools_block)
            : tok.format_chat(tmsgs, true, thinking, tools_block);
        if (tok.is_tekken_num3) {
            out_enable_thinking = (parse_reasoning_effort_json(root) != "low");
        }
        out_ids = g_prompt_lru.encode(tok, text, true);
        if (out_sys_prefix_end && !tmsgs.empty() && tmsgs[0].role == "system") {
            std::vector<Tokenizer::Msg> sys_only;
            sys_only.push_back(tmsgs[0]);
            const std::string sys_text = tok.format_chat(sys_only, false, thinking, tools_block);
            const std::vector<int64_t> sys_ids = g_prompt_lru.encode(tok, sys_text, true);
            size_t lcp = 0;
            while (lcp < sys_ids.size() && lcp < out_ids.size() && sys_ids[lcp] == out_ids[lcp]) ++lcp;
            *out_sys_prefix_end = (int)lcp;
        }
        const std::vector<int64_t> trailer =
            tok.encode(tok.format_chat({}, true, thinking, std::string()), true);
        out_snap_skip_tail = (int)trailer.size();
        if ((size_t)out_snap_skip_tail >= out_ids.size()) out_snap_skip_tail = 0;
        return true;
    }

    if (!mmproj_loaded) {
        err = "image_url provided but vision projector (--mmproj) is not loaded";
        return false;
    }
    if (!resolve_image) {
        err = "internal error: no image resolver configured";
        return false;
    }

    std::string text_acc;
    int32_t emb_row_cursor = 0;
    auto flush_text = [&]() {
        if (text_acc.empty()) return;
        const std::vector<int64_t> seg = tok.encode(text_acc, true);
        out_ids.insert(out_ids.end(), seg.begin(), seg.end());
        text_acc.clear();
    };
    auto emit_parts = [&](const std::vector<MmContentPart>& parts) -> bool {
        for (const auto& pt : parts) {
            if (pt.kind == MmContentPart::kText) {
                text_acc += pt.text;
            } else {
                flush_text();
                ImageUrlKind kind = ImageUrlKind::kInvalid;
                std::string payload;
                if (!classify_image_url(pt.url, kind, payload, err)) return false;
                gx::vis::PreprocImage pimg;
                if (!resolve_image(pt.url, pimg, err)) return false;
                if (pimg.h_m <= 0 || pimg.w_m <= 0 || pimg.n_llm != pimg.h_m * pimg.w_m) {
                    err = "preprocessed image produced invalid merged grid dimensions";
                    return false;
                }
                tok.append_image_span(out_ids, pimg.h_m, pimg.w_m,
                                      pimg.hash_lo, pimg.hash_hi,
                                      emb_row_cursor, out_spans);
                emb_row_cursor += pimg.n_llm;
                out_imgs.push_back(std::move(pimg));
            }
        }
        return true;
    };

    bool tools_pending = !tools_block.empty();
    bool sys_recorded = false;
    for (const auto& pm : pmsgs) {
        if (tools_pending && pm.role == "system") {
            text_acc += "<|im_start|>system\n";
            if (!emit_parts(pm.parts)) return false;
            text_acc += "\n\n" + tools_block + "<|im_end|>\n";
            tools_pending = false;
            if (out_sys_prefix_end && !sys_recorded) {
                flush_text();
                *out_sys_prefix_end = (int)out_ids.size();
                sys_recorded = true;
            }
            continue;
        }
        if (pm.role == "tool") {
            text_acc += "<|im_start|>user\n<tool_response>\n";
            if (!emit_parts(pm.parts)) return false;
            text_acc += "\n</tool_response><|im_end|>\n";
            continue;
        }
        text_acc += "<|im_start|>";
        text_acc += pm.role;
        text_acc += "\n";
        if (!thinking && pm.role == "assistant") text_acc += "<think>\n\n</think>\n";
        const bool had_content = !pm.parts.empty();
        if (!emit_parts(pm.parts)) return false;
        if (!pm.tool_calls_text.empty()) {
            if (had_content) text_acc += "\n";
            text_acc += pm.tool_calls_text;
        }
        text_acc += "<|im_end|>\n";
        if (out_sys_prefix_end && !sys_recorded && pm.role == "system") {
            flush_text();
            *out_sys_prefix_end = (int)out_ids.size();
            sys_recorded = true;
        }
    }
    if (tools_pending) {
        text_acc += "<|im_start|>system\n" + tools_block + "<|im_end|>\n";
    }
    text_acc += "<|im_start|>assistant\n";
    if (!thinking) text_acc += "<think>\n\n</think>\n";
    flush_text();

    const std::vector<int64_t> trailer =
        tok.encode(tok.format_chat({}, true, thinking, std::string()), true);
    out_snap_skip_tail = (int)trailer.size();
    if ((size_t)out_snap_skip_tail >= out_ids.size()) out_snap_skip_tail = 0;
    return true;
}

// Expand CLI `--prompt <text>` + `--image <path>` (repeatable) into ChatML token IDs + VisSpanKeys.
// Explicit `<image>` tags in `prompt` are replaced in order; any unreferenced images are prepended
// cleanly at the start of the user message.
inline void expand_cli_multimodal_prompt(const Tokenizer& tok,
                                         const std::string& prompt,
                                         const std::vector<gx::vis::PreprocImage>& imgs,
                                         bool enable_thinking,
                                         std::vector<int64_t>& out_ids,
                                         std::vector<gx::vis::VisSpanKey>& out_spans) {
    out_ids.clear();
    out_spans.clear();
    if (imgs.empty()) {
        const std::string txt = tok.format_chat({{"user", prompt, ""}}, true, enable_thinking);
        out_ids = tok.encode(txt, true);
        return;
    }
    const std::string kTag = "<image>";
    std::vector<size_t> tag_pos;
    size_t scan = 0;
    while (tag_pos.size() < imgs.size()) {
        const size_t f = prompt.find(kTag, scan);
        if (f == std::string::npos) break;
        tag_pos.push_back(f);
        scan = f + kTag.size();
    }
    const size_t n_prepend = imgs.size() - tag_pos.size();

    std::string text_acc = "<|im_start|>user\n";
    int32_t emb_row_cursor = 0;
    auto flush_text = [&]() {
        if (text_acc.empty()) return;
        const std::vector<int64_t> seg = tok.encode(text_acc, true);
        out_ids.insert(out_ids.end(), seg.begin(), seg.end());
        text_acc.clear();
    };
    auto emit_img = [&](size_t idx) {
        flush_text();
        const auto& im = imgs[idx];
        tok.append_image_span(out_ids, im.h_m, im.w_m, im.hash_lo, im.hash_hi,
                              emb_row_cursor, out_spans);
        emb_row_cursor += im.n_llm;
    };

    for (size_t i = 0; i < n_prepend; ++i) emit_img(i);
    size_t cursor = 0;
    for (size_t ti = 0; ti < tag_pos.size(); ++ti) {
        if (tag_pos[ti] > cursor) text_acc.append(prompt, cursor, tag_pos[ti] - cursor);
        emit_img(n_prepend + ti);
        cursor = tag_pos[ti] + kTag.size();
    }
    if (cursor < prompt.size()) text_acc.append(prompt, cursor, prompt.size() - cursor);
    text_acc += "<|im_end|>\n<|im_start|>assistant\n";
    if (!enable_thinking) text_acc += "<think>\n\n</think>\n";
    flush_text();
}

// Pure-C++ per-slot M-RoPE state tracker for ContBatchScheduler (tested directly in host_unit_v035_http_mm.cpp).
struct ContBatchMropeTracker {
    gx::vis::MropeDevState state = gx::vis::make_default_mrope_dev_state();

    void reset_all() {
        state = gx::vis::make_default_mrope_dev_state();
    }
    void on_slot_admit(int slot) {
        if (slot < 0 || slot >= gx::vis::kMaxMropeSlots) return;
        state.slot_delta[slot] = 0;
        state.slot_open[slot]  = gx::vis::kInactiveOpenGrp;
    }
    void on_slot_mrope_update(int slot, int32_t delta, const gx::vis::MropeOpenGrp& og) {
        if (slot < 0 || slot >= gx::vis::kMaxMropeSlots) return;
        state.slot_delta[slot] = delta;
        state.slot_open[slot]  = og;
    }
    void bind_single_slot(int slot) {
        if (slot < 0 || slot >= gx::vis::kMaxMropeSlots) return;
        state.delta    = state.slot_delta[slot];
        state.open_grp = state.slot_open[slot];
    }
    void on_slot_decode_advance(int slot, int new_pos) {
        if (slot < 0 || slot >= gx::vis::kMaxMropeSlots) return;
        if (state.slot_open[slot].blk >= 0 && (new_pos >> 2) > state.slot_open[slot].blk) {
            state.slot_open[slot] = gx::vis::kInactiveOpenGrp;
        }
    }
    void on_slot_retire(int slot) {
        if (slot < 0 || slot >= gx::vis::kMaxMropeSlots) return;
        state.slot_delta[slot] = 0;
        state.slot_open[slot]  = gx::vis::kInactiveOpenGrp;
        if (slot == 0) {
            state.delta    = 0;
            state.open_grp = gx::vis::kInactiveOpenGrp;
        }
    }
};

// Pure-C++ multi-chunk 3D M-RoPE planner for ContBatchScheduler:
// Precomputes full [0 .. pf_body) 3D M-RoPE coordinates once per multimodal slot so images
// spanning arbitrary g_prefill_batch_chunk boundaries (e.g., 1024-tok image across 512-tok
// chunks) and straddling 4-token QSAIndexer groups resolve bit-identically to single-chunk prefill.
struct ContBatchVisPrefillPlan {
    std::vector<gx::vis::MropePos3D> pos3d_body;
    int32_t body_end_delta = 0;
    gx::vis::MropeOpenGrp body_end_open = gx::vis::kInactiveOpenGrp;
    int32_t pf_body = 0;
    bool built = false;

    void clear() {
        pos3d_body.clear();
        pos3d_body.shrink_to_fit();
        body_end_delta = 0;
        body_end_open = gx::vis::kInactiveOpenGrp;
        pf_body = 0;
        built = false;
    }

    void init(int32_t body_len, const std::vector<gx::vis::VisSpanKey>& spans) {
        clear();
        pf_body = body_len;
        if (body_len > 0 && !spans.empty()) {
            gx::vis::build_mrope_positions(0, body_len, spans, 0, gx::vis::kInactiveOpenGrp,
                                           pos3d_body, body_end_delta, body_end_open);
        }
        built = true;
    }

    gx::vis::VisPrefillView make_chunk_view(int32_t chunk_pos0, int32_t take,
                                            const std::vector<float>& vis_emb,
                                            int32_t emb_dim,
                                            const std::vector<gx::vis::VisSpanKey>& spans,
                                            bool& out_chunk_has_imgs) const {
        out_chunk_has_imgs = false;
        for (const auto& sp : spans) {
            if (sp.tok_start < chunk_pos0 + take && sp.tok_start + sp.tok_len > chunk_pos0) {
                out_chunk_has_imgs = true;
                break;
            }
        }
        gx::vis::VisPrefillView view{};
        view.emb_f32    = vis_emb.empty() ? nullptr : vis_emb.data();
        view.total_llm  = (emb_dim > 0) ? (int32_t)(vis_emb.size() / (size_t)emb_dim) : 0;
        view.emb_dim    = emb_dim;
        view.spans      = spans.empty() ? nullptr : spans.data();
        view.n_spans    = (int32_t)spans.size();
        if (!pos3d_body.empty() && take > 0 && chunk_pos0 >= 0) {
            // Align base down to 4-token QSAIndexer group boundary so any completing block 4*blk
            // inside [chunk_pos0 .. chunk_pos0 + take) finds its exact 3D start coordinate.
            const int32_t base_al = chunk_pos0 & ~3;
            const int32_t end_pos = std::min<int32_t>(chunk_pos0 + take, (int32_t)pos3d_body.size());
            if (end_pos > base_al) {
                view.pos3d      = pos3d_body.data() + base_al;
                view.pos3d_base = base_al;
                view.n_pos3d    = end_pos - base_al;
            }
        }
        view.prev_delta = 0;
        view.prev_open  = gx::vis::kInactiveOpenGrp;
        return view;
    }
};

// v0.6.0-rc2 (F3: Bugs 3B & 3C): Shared pure-host schema/tool_choice wiring and OutParser bypass
// helpers (used verbatim by parse_common() / handle_completion* and tested directly by host unit
// tests under GX_HTTP_SERVER_MM_HOST_UNIT).
static inline bool configure_request_schema_masker(const JValue& root,
                                                   gx::v05::JsonSchemaMasker& out_masker,
                                                   bool& out_is_json_response_format,
                                                   std::string& err) {
    out_masker.clear();
    out_is_json_response_format = false;
    if (const JValue* rf = root.find("response_format")) {
        if (!gx::v05::JsonSchemaMasker::from_response_format(*rf, out_masker, err)) {
            return false;
        }
        if (const JValue* ty = rf->find("type");
            ty && ty->kind == JValue::kStr &&
            (ty->str == "json_schema" || ty->str == "json_object")) {
            out_is_json_response_format = true;
        }
    }
    if (!out_masker.active()) {
        if (const JValue* tools_j = root.find("tools");
            tools_j && tools_j->kind == JValue::kArr && !tools_j->arr.empty()) {
            const JValue* tc_j = root.find("tool_choice");
            if (!gx::v05::JsonSchemaMasker::from_tools(*tools_j, tc_j, out_masker, err)) {
                return false;
            }
        }
    }
    return true;
}

static inline OutEvent feed_chat_delta(OutParser& parser, const std::string& delta,
                                       bool bypass_out_parser) {
    if (bypass_out_parser) {
        OutEvent ev;
        ev.content = delta;
        return ev;
    }
    return parser.feed(delta);
}

static inline OutEvent flush_chat_parser(OutParser& parser, bool bypass_out_parser) {
    if (bypass_out_parser) return OutEvent{};
    return parser.flush();
}

#if !defined(GX_HTTP_SERVER_MM_HOST_UNIT)

// 44.56 + §52.2 + Stage 6 Wave 6.5: multi-session RAM/NVMe checkpoint store (off unless --kv-cache-dir or --kv-ram-cache-* is given)
static gxnvme::SessionStore g_nvme_store;
static std::string g_kv_cache_dir;
static int g_kv_cache_slots = 8;
static uint64_t g_kv_disk_budget_bytes = gxnvme::kDefaultDiskBudgetBytes;
static int g_kv_ttl_days = gxnvme::kDefaultTtlDays;
static uint64_t g_kv_ram_cache_bytes = 0;
static inline void serve_set_kv_cache(const std::string& dir, int slots,
                                      uint64_t disk_budget_bytes = gxnvme::kDefaultDiskBudgetBytes,
                                      uint64_t ram_cache_bytes = 0,
                                      int ttl_days = gxnvme::kDefaultTtlDays) {
    g_kv_cache_dir = dir;
    g_kv_cache_slots = slots;
    g_kv_disk_budget_bytes = disk_budget_bytes;
    g_kv_ram_cache_bytes = ram_cache_bytes;
    g_kv_ttl_days = ttl_days;
}

static int* g_prime_io = nullptr;   // 44.55: set while a prefill call wants drafter priming

// 44.55 + §47.1 Wave D0: zero-copy D2D MTP priming from PfC::R (eliminates pageable D2H).
static void serve_chunk_prime(Engine& E, const int64_t* toks, int T, int pos, int64_t next_last) {
    if (!g_prime_io || *g_prime_io != pos) return;
    const float* dR0 = prefill::pfch::pf_chunk_residual_card(E, 0);
    const float* dR1 = (gx::ActiveSpec::kTP > 1)
                           ? prefill::pfch::pf_chunk_residual_card(E, 1)
                           : nullptr;
    if (!dR0 || (gx::ActiveSpec::kTP > 1 && !dR1)) return;
    int t = 0;
    for (; t < T; ++t) {
        const int64_t nxt = (t + 1 < T) ? toks[t + 1] : next_last;
        if (nxt < 0) break;
        if (!mtp::mtp_front_d2d(E, g_mtp, dR0 + (int64_t)t * kD, dR1 + (int64_t)t * kD,
                                (int32_t)nxt, pos + t)) break;
    }
    for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
        GXH(hipSetDevice(E.c[r].dev));
        GXH(hipStreamSynchronize(E.st[r]));
    }
    g_mtp.pin_inflight = 0;
    if (t == T) *g_prime_io = pos + T;
}

// ------------------------------------------------------------------ host-side state
struct PrefixCache {
    std::vector<int64_t> live;   // tokens whose forward pass has run (logits are for live.size())
    std::vector<int64_t> snap;   // prompt covered by the pre-reply snapshot
    std::vector<gx::vis::VisSpanKey> live_vis;   // v0.3.5: image spans inside `live` (collision-proof)
    std::vector<gx::vis::VisSpanKey> snap_vis;   // v0.3.5: image spans inside `snap` (collision-proof)
    bool snap_ok = false;
    // 44.55: how many MTP KV cells (0 .. mtp_primed-1) hold main-model residuals.  Append-only, so
    // a snapshot restore can only shorten the valid prefix.
    int mtp_primed = 0;
    int df2_primed = 0;
};

// ------------------------------------------------------------------ §48.4b Tail-Replay cache
// Exact FP32 recurrent prefix checkpoints kept in host RAM (zero VRAM).  A checkpoint stores the
// GDN SSM/conv/PLE/indexer state for every device right after a stride boundary while prefilling.
// Restore happens only when the live QSA KV cache is 100% byte-identical to the checkpoint prefix, so
// a restore can never expose stale attention cells; the remaining tail is replayed through the
// normal prefill path to materialise fresh logits.
struct TailReplayStats {
    uint64_t captures = 0;
    uint64_t hits = 0;
    uint64_t tokens_saved = 0;
};

struct TailReplaySlot {
    std::vector<int64_t> ids;
    std::vector<gx::vis::VisSpanKey> vis;   // v0.3.5: image spans inside `ids`
    std::vector<uint8_t> blob[2];
    uint64_t seq = 0;
};

static size_t lcp_len(const std::vector<int64_t>& a, const std::vector<int64_t>& b);

class TailReplayCache {
public:
    static TailReplayCache& inst() { static TailReplayCache c; return c; }
    void release_pin() {
        if (pin_buf) {
            (void)hipHostFree(pin_buf);
            pin_buf = nullptr;
            pin_cap = 0;
        }
    }
    ~TailReplayCache() { release_pin(); }
    void refresh_env() {
        const char* s = std::getenv("GX_SERVE_TAIL_SLOTS");
        const char* d = std::getenv("GX_SERVE_TAIL_STRIDE");
        max_slots = (s && *s) ? std::atoi(s) : 8;
        if (max_slots < 0) max_slots = 0;
        stride = override_stride >= 0 ? override_stride : ((d && *d) ? std::atoi(d) : 8192);
        if (stride < 0) stride = 0;
    }
    void set_stride(int v) { override_stride = v; refresh_env(); }
    int saved_stride() const { return override_stride >= 0 ? override_stride : stride; }

    // Capture one exact checkpoint for the prefix ids[0 .. ntokens).  State on both devices must
    // already be consistent at this prefix and streams synchronised (the chunk hook path satisfies
    // that; the T<=8 loop synchronises via the same rule).
    bool capture(Engine& E, const std::vector<int64_t>& ids, int ntokens,
                 const std::vector<gx::vis::VisSpanKey>* vis = nullptr) {
        refresh_env();
        if (max_slots <= 0 || stride <= 0 || ntokens <= 0 || ntokens > (int)ids.size()) return false;
        if (E.c[0].P.gdn_i8 != 0) return false;   // FP32 state only; int8 quantised SSM is out of scope
        if (vis && vis_pos_is_mid_image(*vis, ntokens)) return false;  // never split mid-image
        const size_t total = payload_bytes(E);
        if (total == 0) return false;
        if (!ensure_pin(total)) return false;
        std::vector<int64_t> key(ids.begin(), ids.begin() + ntokens);
        TailReplaySlot tmp;
        tmp.ids = std::move(key);
        if (vis && !vis->empty()) tmp.vis = vis_spans_for_prefix(*vis, (size_t)ntokens);
        for (int r = 0; r < gx::ActiveSpec::kTP; ++r) tmp.blob[r].assign(total, 0);
        if (!copy_out(E, tmp, total)) return false;
        tmp.seq = ++next_seq;
        TailReplaySlot* slot = nullptr;
        for (auto& s : slots) {
            if (s.ids == tmp.ids && vis_spans_equal(s.vis, tmp.vis)) { slot = &s; break; }
        }
        if (!slot) {
            if ((int)slots.size() < max_slots) {
                slots.push_back(std::move(tmp));
                slot = &slots.back();
            } else {
                size_t oldest = 0;
                for (size_t i = 1; i < slots.size(); ++i)
                    if (slots[i].seq < slots[oldest].seq) oldest = i;
                slots[oldest] = std::move(tmp);
                slot = &slots[oldest];
            }
        } else {
            *slot = std::move(tmp);
        }
        stats.captures++;
        if (std::getenv("GX_SERVE_TRACE"))
            std::printf("[serve] tail capture pos %d (%.1f MiB/card, slots %zu)\n", ntokens,
                        (double)total / (1024.0 * 1024.0), slots.size());
        return true;
    }

    // Longest valid checkpoint strictly shorter than `upto` whose ids AND vision spans are an exact
    // prefix of `wanted` AND of `live` (the QSA KV exactness + collision-immunity invariant).
    TailReplaySlot* find_best(const std::vector<int64_t>& live,
                              const std::vector<gx::vis::VisSpanKey>& live_vis,
                              const std::vector<int64_t>& wanted,
                              const std::vector<gx::vis::VisSpanKey>& wanted_vis,
                              int upto) {
        refresh_env();
        TailReplaySlot* best = nullptr;
        for (auto& s : slots) {
            const int nt = (int)s.ids.size();
            if (nt <= 0 || nt >= upto) continue;
            if (gx::vis::lcp_len_vis(s.ids, s.vis, wanted, wanted_vis) != (size_t)nt) continue;
            if (gx::vis::lcp_len_vis(live, live_vis, s.ids, s.vis) != (size_t)nt) continue;
            if (!best || nt > (int)best->ids.size()) best = &s;
        }
        return best;
    }

    TailReplaySlot* find_best(const std::vector<int64_t>& live, const std::vector<int64_t>& wanted,
                              int upto) {
        static const std::vector<gx::vis::VisSpanKey> kEmptyVis;
        return find_best(live, kEmptyVis, wanted, kEmptyVis, upto);
    }

    bool restore(Engine& E, TailReplaySlot& slot) {
        if (slot.blob[0].empty() || (gx::ActiveSpec::kTP > 1 && slot.blob[0].size() != slot.blob[1].size())) return false;
        const size_t total = slot.blob[0].size();
        if (!ensure_pin(total)) return false;
        if (payload_bytes(E) != total) return false;
        if (E.c[0].P.gdn_i8 != 0) return false;
        for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
            std::memcpy(pin_buf, slot.blob[r].data(), total);
            GXH(hipSetDevice(E.c[r].dev));
            const size_t ssm_b = ssm_bytes();
            const size_t conv_b = conv_bytes();
            const size_t ple_b = ple_bytes();
            const size_t it_b = idx_tail_bytes(E);
            size_t off = 0;
            GXH(hipMemcpy(E.c[r].ssm_base, (uint8_t*)pin_buf + off, ssm_b, hipMemcpyHostToDevice));
            off += ssm_b;
            GXH(hipMemcpy(E.c[r].conv_base, (uint8_t*)pin_buf + off, conv_b, hipMemcpyHostToDevice));
            off += conv_b;
            GXH(hipMemcpy(E.c[r].P.ple_hist, (uint8_t*)pin_buf + off, ple_b, hipMemcpyHostToDevice));
            off += ple_b;
            if (it_b > 0 && E.c[r].P.idx_tail) {
                GXH(hipMemcpy(E.c[r].P.idx_tail, (uint8_t*)pin_buf + off, it_b,
                              hipMemcpyHostToDevice));
                off += it_b;
                const size_t id_b = idx_dead_bytes(E);
                if (id_b > 0 && E.c[r].P.idx_dead)
                    GXH(hipMemcpy(E.c[r].P.idx_dead, (uint8_t*)pin_buf + off, id_b,
                                  hipMemcpyHostToDevice));
            }
            if (E.c[r].P.idx_nsel)
                GXH(hipMemsetAsync(E.c[r].P.idx_nsel, 0,
                                   (size_t)tp2::kQsaSlots * sizeof(int), E.st[r]));
            GXH(hipStreamSynchronize(E.st[r]));
        }
        return true;
    }

    TailReplayStats stats;
    size_t slot_count() const { return slots.size(); }
    int max_slots_val() const { return max_slots; }
    int stride_val() const { return stride; }
    int stride_override_raw() const { return override_stride; }
    void restore_stride_raw(int saved) { override_stride = saved; refresh_env(); }

private:
    TailReplayCache() { refresh_env(); }
    static size_t ssm_bytes() {
        return (size_t)gx::ActiveSpec::kLayers * gx::ActiveSpec::kLocVHeads *
               gx::ActiveSpec::kGdnHeadDim * gx::ActiveSpec::kGdnHeadDim * sizeof(float);
    }
    static size_t conv_bytes() {
        return (size_t)gx::ActiveSpec::kLayers * gx::ActiveSpec::kGdnQkvLoc * 4 * sizeof(float);
    }
    static size_t ple_bytes() {
        return (size_t)gx::ActiveSpec::kD * (size_t)gx::tp2::kPleHist * sizeof(float);
    }
    static size_t idx_tail_bytes(const Engine& E) {
        return E.c[0].P.idx_tail ? (size_t)tp2::kQsaSlots * 3 * gx::ActiveSpec::kIdxDim * sizeof(float) : 0;
    }
    static size_t idx_dead_bytes(const Engine& E) {
        return E.c[0].P.idx_dead ? (size_t)tp2::kQsaSlots * gx::ActiveSpec::kIdxDim * sizeof(float) : 0;
    }
    size_t payload_bytes(const Engine& E) const {
        return ssm_bytes() + conv_bytes() + ple_bytes() + idx_tail_bytes(E) + idx_dead_bytes(E);
    }
    bool ensure_pin(size_t total) {
        if (pin_buf && pin_cap >= total) return true;
        if (pin_buf) {
            (void)hipHostFree(pin_buf);
            pin_buf = nullptr;
            pin_cap = 0;
        }
        void* p = nullptr;
        const hipError_t e = hipHostMalloc(&p, total, hipHostMallocPortable);
        if (e != hipSuccess || !p) {
            std::printf("[serve] tail: hipHostMalloc(%zu) failed: %s\n", total, hipGetErrorString(e));
            return false;
        }
        pin_buf = p;
        pin_cap = total;
        return true;
    }
    bool copy_out(Engine& E, TailReplaySlot& slot, size_t total) {
        const size_t ssm_b = ssm_bytes();
        const size_t conv_b = conv_bytes();
        const size_t ple_b = ple_bytes();
        const size_t it_b = idx_tail_bytes(E);
        const size_t id_b = idx_dead_bytes(E);
        if (ssm_b + conv_b + ple_b + it_b + id_b != total) return false;
        for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
            GXH(hipSetDevice(E.c[r].dev));
            GXH(hipStreamSynchronize(E.st[r]));
            size_t off = 0;
            GXH(hipMemcpy(pin_buf, E.c[r].ssm_base, ssm_b, hipMemcpyDeviceToHost));
            std::memcpy(slot.blob[r].data(), pin_buf, ssm_b);
            off += ssm_b;
            GXH(hipMemcpy((uint8_t*)pin_buf + off, E.c[r].conv_base, conv_b, hipMemcpyDeviceToHost));
            std::memcpy(slot.blob[r].data() + off, (uint8_t*)pin_buf + off, conv_b);
            off += conv_b;
            GXH(hipMemcpy((uint8_t*)pin_buf + off, E.c[r].P.ple_hist, ple_b, hipMemcpyDeviceToHost));
            std::memcpy(slot.blob[r].data() + off, (uint8_t*)pin_buf + off, ple_b);
            off += ple_b;
            if (it_b > 0 && E.c[r].P.idx_tail) {
                GXH(hipMemcpy((uint8_t*)pin_buf + off, E.c[r].P.idx_tail, it_b, hipMemcpyDeviceToHost));
                std::memcpy(slot.blob[r].data() + off, (uint8_t*)pin_buf + off, it_b);
                off += it_b;
                if (id_b > 0 && E.c[r].P.idx_dead) {
                    GXH(hipMemcpy((uint8_t*)pin_buf + off, E.c[r].P.idx_dead, id_b,
                                  hipMemcpyDeviceToHost));
                    std::memcpy(slot.blob[r].data() + off, (uint8_t*)pin_buf + off, id_b);
                }
            }
        }
        return true;
    }
    std::vector<TailReplaySlot> slots;
    void* pin_buf = nullptr;
    size_t pin_cap = 0;
    int max_slots = 8;
    int stride = 8192;
    int override_stride = -1;
    uint64_t next_seq = 0;
};

// Scoped pointer to the full prompt ids (+ optional vision spans) for the chunk hook (the chunk
// hook receives only the per-chunk slice, and pipelined host fill pre-pushes E.hist ahead of GPU).
static const std::vector<int64_t>* g_tail_prompt_ids = nullptr;
static const std::vector<gx::vis::VisSpanKey>* g_tail_prompt_vis = nullptr;
static int g_tail_prompt_from = 0;

struct TailPromptScope {
    const std::vector<int64_t>* prev_ids;
    const std::vector<gx::vis::VisSpanKey>* prev_vis;
    int prev_from;
    TailPromptScope(const std::vector<int64_t>& ids, int from,
                    const std::vector<gx::vis::VisSpanKey>* vis = nullptr)
        : prev_ids(g_tail_prompt_ids), prev_vis(g_tail_prompt_vis), prev_from(g_tail_prompt_from) {
        g_tail_prompt_ids = &ids;
        g_tail_prompt_vis = vis;
        g_tail_prompt_from = from;
    }
    ~TailPromptScope() {
        g_tail_prompt_ids = prev_ids;
        g_tail_prompt_vis = prev_vis;
        g_tail_prompt_from = prev_from;
    }
};

static bool tail_boundary_hit(int prev_pos, int new_pos, int stride) {
    if (stride <= 0 || new_pos <= prev_pos) return false;
    return ((new_pos % stride) == 0) || ((new_pos / stride) > (prev_pos / stride));
}

static void serve_chunk_prime_and_tail(Engine& E, const int64_t* toks, int T, int pos,
                                       int64_t next_last) {
    serve_chunk_prime(E, toks, T, pos, next_last);
    if (!g_tail_prompt_ids) return;
    TailReplayCache& tc = TailReplayCache::inst();
    tc.refresh_env();
    const int new_pos = pos + T;
    const int stride = tc.stride_val();
    if (tail_boundary_hit(pos, new_pos, stride) && new_pos <= (int)g_tail_prompt_ids->size())
        (void)tc.capture(E, *g_tail_prompt_ids, new_pos, g_tail_prompt_vis);
}

struct ServeCfg {
    std::string host = "127.0.0.1";
    int port = 8090;
    std::string pack = "Q2_0";
    bool kv_i8 = false;
    int max_ctx = 0;
    int idx_on = 0;
    int spec = 0;
    bool mtp = false;
    bool df2 = false;
    int max_batch = 1;
    bool snap_enabled = false;
    size_t pre_reused = 0;
    size_t pre_total = 0;
};

static ServeCfg g_cfg;

// 44.55: PrefixCache case B keeps its own snapshot pair.  Until now serve reused MTP's g_snap[2],
// so a prefix-cache restore and a speculative window rollback could never coexist - that is the
// structural reason --serve could not run speculative decoding.  MTP gets g_snap, serve gets this.
static BatchSnap g_serve_snap[2];
static bool g_serve_snap_ready = false;

static void serve_snap_free(Engine& E) {
    for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
        if (g_serve_snap[r].ssm || g_serve_snap[r].ssm_q8 || g_serve_snap[r].conv ||
            g_serve_snap[r].ple || g_serve_snap[r].idx_tail || g_serve_snap[r].idx_dead) {
            (void)hipSetDevice(E.c[r].dev);
            batch_snap_free(g_serve_snap[r]);
        }
    }
    g_serve_snap_ready = false;
}

static bool serve_snap_ensure(Engine& E) {
    if (g_serve_snap_ready) return true;
    for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
        size_t fr = 0, tot = 0;
        GXH(hipSetDevice(E.c[r].dev));
        GXH(hipMemGetInfo(&fr, &tot));
        if (fr < (size_t)512 * 1024 * 1024) {
            if (g_vis_engine.is_loaded() &&
                g_vis_engine.active_mode() == gx::vis::ResidencyMode::kVram) {
                g_vis_engine.evict_vram_lease();
                GXH(hipSetDevice(E.c[r].dev));
                GXH(hipMemGetInfo(&fr, &tot));
            }
            if (fr < (size_t)512 * 1024 * 1024) return false;
        }
    }
    for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
        GXH(hipSetDevice(E.c[r].dev));
        if (!batch_snap_alloc(g_serve_snap[r])) {
            serve_snap_free(E);
            return false;
        }
    }
    g_serve_snap_ready = true;
    return true;
}

static float* g_serve_R_pin = nullptr;
static size_t g_serve_R_pin_cap = 0;

static float* serve_R_pin(size_t nfloats) {
    if (g_serve_R_pin && g_serve_R_pin_cap >= nfloats) return g_serve_R_pin;
    if (g_serve_R_pin) {
        (void)hipHostFree(g_serve_R_pin);
        g_serve_R_pin = nullptr;
        g_serve_R_pin_cap = 0;
    }
    void* p = nullptr;
    if (hipHostMalloc(&p, nfloats * sizeof(float), hipHostMallocPortable) != hipSuccess || !p)
        return nullptr;
    g_serve_R_pin = (float*)p;
    g_serve_R_pin_cap = nfloats;
    return g_serve_R_pin;
}

static void serve_R_pin_free() {
    if (g_serve_R_pin) {
        (void)hipHostFree(g_serve_R_pin);
        g_serve_R_pin = nullptr;
        g_serve_R_pin_cap = 0;
    }
}
static std::mutex g_engine_mu;   // one request at a time: the engine is a single GPU state machine

// ------------------------------------------------------------------ prefill / snapshot plumbing
// Serve mode always prefills through the verified T<=8 batched path so that a request that starts at
// pos0 > 0 (prefix reuse) is bit-identical to one that starts at 0.  --prefill-chunk >= 32 (the WMMA
// pipeline) only accepts pos0 == 0, so it is not used here; kMaxT-wide windows reach the same
// weights-once-per-8-tokens amortisation and are the path §44.18 proved exact.
static bool serve_prefill(Engine& E, const std::vector<int64_t>& ids, int from, int upto,
                          int pos0, int* fed_out, int* mtp_primed_io = nullptr,
                          const std::vector<gx::vis::PreprocImage>* req_imgs = nullptr,
                          const std::vector<gx::vis::VisSpanKey>* req_spans = nullptr,
                          int df2_tail_start = -1, int* df2_primed_io = nullptr) {
    // 44.52: `upto` is the exclusive end of the tokens this call must materialise.
    if (upto > (int)ids.size()) upto = (int)ids.size();
    const int n = (upto > from ? upto : from) - from;
    if (n <= 0) return true;

    // v0.3.5: Select ONLY uncached images in [from .. upto) (skips already-cached Turn-1 images!).
    std::vector<gx::vis::PreprocImage> slice_imgs;
    std::vector<gx::vis::VisSpanKey> slice_spans;
    int32_t slice_total_llm = 0;
    if (req_imgs && req_spans && !req_spans->empty()) {
        select_uncached_vis_spans(*req_imgs, *req_spans, from, upto,
                                  slice_imgs, slice_spans, slice_total_llm);
    }
    std::vector<float> vis_emb_f32;
    if (!slice_imgs.empty()) {
        gx::vis::VisEncodeStats vstats{};
        std::string verr;
        if (!run_vision_phase0(E, slice_imgs, vis_emb_f32, &vstats, verr)) {
            std::fprintf(stderr, "[serve] Phase-0 vision encode failed: %s\n", verr.c_str());
            return false;
        }
        if (std::getenv("GX_SERVE_TRACE")) {
            std::printf("[serve] vision phase0 %d img (%d raw -> %d llm) in %.2f ms (mode=%s, malloc=%llu)\n",
                        vstats.n_images, vstats.total_raw, vstats.total_llm, vstats.encode_ms,
                        gx::vis::residency_mode_name(vstats.used_mode),
                        (unsigned long long)vstats.n_hip_malloc);
            std::fflush(stdout);
        }
    }

    const int32_t prev_delta = E.mrope_host.delta;
    const gx::vis::MropeOpenGrp prev_open = E.mrope_host.open_grp;
    const bool has_slice_imgs = !slice_spans.empty();
    const bool mrope_active = has_slice_imgs || (prev_delta != 0) || (prev_open.blk >= 0);

    std::vector<gx::vis::MropePos3D> pos3d_body;
    int32_t body_delta = prev_delta;
    gx::vis::MropeOpenGrp body_open = prev_open;
    int32_t end_delta = prev_delta;
    gx::vis::MropeOpenGrp end_open = prev_open;
    gx::vis::VisPrefillView vis_view{};
    const gx::vis::VisPrefillView* vis_view_ptr = nullptr;
    if (mrope_active) {
        if (n > 1) {
            gx::vis::build_mrope_positions(pos0, n - 1, slice_spans, prev_delta, prev_open,
                                           pos3d_body, body_delta, body_open);
        }
        std::vector<gx::vis::MropePos3D> pos3d_tail;
        gx::vis::build_mrope_positions(pos0 + n - 1, 1, slice_spans, body_delta, body_open,
                                       pos3d_tail, end_delta, end_open);
        vis_view.emb_f32    = vis_emb_f32.empty() ? nullptr : vis_emb_f32.data();
        vis_view.total_llm  = slice_total_llm;
        vis_view.emb_dim    = gx::ActiveSpec::kEmbd;
        vis_view.spans      = slice_spans.empty() ? nullptr : slice_spans.data();
        vis_view.n_spans    = (int32_t)slice_spans.size();
        vis_view.pos3d      = pos3d_body.empty() ? nullptr : pos3d_body.data();
        vis_view.pos3d_base = pos0;
        vis_view.n_pos3d    = (int32_t)pos3d_body.size();
        vis_view.prev_delta = prev_delta;
        vis_view.prev_open  = prev_open;
        vis_view_ptr = &vis_view;
    }

    const int srv_max_pos = E.c[0].P.kv_i8 ? E.c[0].P.kv_max : tp2::kMaxPos;
    const bool want_mtp = (mtp_primed_io != nullptr) && (g_spec > 0) && mtp::mtp_ready(g_mtp) &&
                          (std::getenv("GX_SERVE_NO_SPEC") == nullptr) &&
                          (pos0 + n < srv_max_pos - 16);
    if (want_mtp && pos0 == 0) mtp::mtp_set_start(E, g_mtp, 0);
    std::vector<float> hR((size_t)kD);
    if (want_mtp && pos0 > 0 && *mtp_primed_io == pos0 - 1 && from > 0) {
        read_R(E, hR.data());
        if (mtp::mtp_front(E, g_mtp, hR.data(), (int32_t)ids[(size_t)from], pos0 - 1))
            *mtp_primed_io = pos0;
    }
    struct PrimeIoGuard {
        int* prev;
        explicit PrimeIoGuard(int* cur) : prev(g_prime_io) { g_prime_io = cur; }
        ~PrimeIoGuard() { g_prime_io = prev; }
    } prime_io_guard(want_mtp ? mtp_primed_io : nullptr);
    TailPromptScope tail_scope(ids, from, req_spans);
    const bool want_wmma = has_slice_imgs
                               ? (n >= 2)
                               : (g_prefill_chunk >= 32 && n >= 64 &&
                                  std::getenv("GX_SERVE_NO_WMMA_PF") == nullptr);
    const bool want_df2 = (df2_primed_io != nullptr) && (df2_tail_start >= 0) &&
                          df2::df2_ready(g_df2) && (g_spec > 0) &&
                          (std::getenv("GX_SERVE_NO_SPEC") == nullptr) &&
                          (pos0 + n < srv_max_pos - 16);
    if (want_wmma) {
        const auto tw0 = std::chrono::steady_clock::now();
        const int pf_chunk = (g_prefill_chunk >= 32) ? g_prefill_chunk : 2048;
        const int body_n = n - 1;
        const int ov_a = want_df2 ? std::max(pos0, df2_tail_start) : pos0;
        const int ov_b = pos0 + body_n;
        const int ov_n = want_df2 ? std::max(0, ov_b - ov_a) : 0;
        const int fk = want_df2 ? (g_df2.mod.cfg.n_taps * g_df2.mod.cfg.H) : 0;
        __half* h_df2_tap = nullptr;
        __half* d_df2_tap = nullptr;
        if (want_df2 && ov_n > 0) {
            GXH(hipSetDevice(E.c[0].dev));
            GXH(hipHostMalloc((void**)&h_df2_tap, (size_t)ov_n * (size_t)fk * sizeof(__half),
                              hipHostMallocPortable | hipHostMallocMapped));
            GXH(hipHostGetDevicePointer((void**)&d_df2_tap, h_df2_tap, 0));
            prefill::pfch::pf_df2_tap_set(
                d_df2_tap, ov_a, ov_n, g_df2.mod.cfg.n_taps,
                E.c[0].P.df2_tap_entry, E.c[0].P.df2_tap_block_input != 0);
        }
        const int prc = prefill::pfch::pf_chunk_run_at(E, ids.data() + from, body_n, pf_chunk,
                                                       pos0, nullptr, vis_view_ptr);
        if (want_df2 && ov_n > 0) prefill::pfch::pf_df2_tap_clear();
        if (prc == 0) {
            if (want_df2 && ov_n > 0) {
                GXH(hipSetDevice(E.c[0].dev));
                for (int off = 0; off < ov_n; off += gx_df2::kMaxBlock) {
                    const int B = std::min(gx_df2::kMaxBlock, ov_n - off);
                    const int64_t nel = (int64_t)B * (int64_t)fk;
                    df2::k_df2_f16_to_f32<<<tp2::grd(nel, 256), 256, 0, E.st[0]>>>(
                        d_df2_tap + (size_t)off * (size_t)fk, g_df2.d_pf_batch_f32, nel);
                    g_df2.mod.ingest_context(g_df2.d_pf_batch_f32, B, ov_a + off, E.st[0]);
                }
                GXH(hipStreamSynchronize(E.st[0]));
            }
            if (h_df2_tap) { (void)hipHostFree(h_df2_tap); h_df2_tap = nullptr; }
            pool_after_prefill(E);
            if (mrope_active) {
                E.mrope_host.delta    = body_delta;
                E.mrope_host.open_grp = body_open;
                sync_mrope_dev(E);
            }
            if (!run_token_graph(E, ids[(size_t)(from + n - 1)], pos0 + n - 1, nullptr))
                return false;
            if (want_df2) {
                if (pos0 + n - 1 >= df2_tail_start) {
                    GXH(hipSetDevice(E.c[0].dev));
                    g_df2.mod.ingest_context(g_df2.d_tap_t1, 1, pos0 + n - 1, E.st[0]);
                }
                *df2_primed_io = pos0 + n;
            }
            if (mrope_active) {
                E.mrope_host.delta    = end_delta;
                E.mrope_host.open_grp = end_open;
                sync_mrope_dev(E);
            }
            // End-of-prefill checkpoint when the full prompt lands exactly on a stride boundary.
            TailReplayCache& tc = TailReplayCache::inst();
            tc.refresh_env();
            if (tc.stride_val() > 0 && (pos0 + n) % tc.stride_val() == 0)
                (void)tc.capture(E, ids, pos0 + n, req_spans);
            if (std::getenv("GX_SERVE_TRACE")) {
                const double wms = std::chrono::duration<double, std::milli>(
                                       std::chrono::steady_clock::now() - tw0).count();
                std::printf("[serve] wmma prefill %d tok from %d in %.1f ms (%.1f tok/s)\n", n,
                            pos0, wms, wms > 0 ? 1000.0 * n / wms : 0.0);
                std::fflush(stdout);
            }
            if (fed_out) *fed_out = n;
            g_prime_io = nullptr;
            return true;
        }
        if (h_df2_tap) { (void)hipHostFree(h_df2_tap); h_df2_tap = nullptr; }
        if (has_slice_imgs || prc == 5 || kv_pager_has_io_error()) {
            if (has_slice_imgs) {
                std::fprintf(stderr, "[serve] multimodal WMMA prefill failed (rc=%d)\n", prc);
            }
            g_prime_io = nullptr;
            return false;
        }
        std::printf("[serve] wmma prefill unavailable (rc %d), using the T<=8 loop\n", prc);
        std::fflush(stdout);
    }
    if (has_slice_imgs) {
        std::fprintf(stderr, "[serve] multimodal prompt requires >= 2 tokens for Phase-1 prefill\n");
        g_prime_io = nullptr;
        return false;
    }
    if (mrope_active) sync_mrope_dev(E);
    int done = 0;
    const int m = n - 1;   // the last token always goes through the T=1 path (logits ready)
    int prev_capture_pos = pos0;
    while (done < m) {
        int T = m - done;
        if (T > (int)kMaxT) T = (int)kMaxT;
        if (T < 2) {
            if (!run_token_graph(E, ids[(size_t)(from + done)], pos0 + done, nullptr)) return false;
            if (want_df2 && (pos0 + done) >= df2_tail_start) {
                GXH(hipSetDevice(E.c[0].dev));
                g_df2.mod.ingest_context(g_df2.d_tap_t1, 1, pos0 + done, E.st[0]);
            }
            done += 1;
            continue;
        }
        if (!run_batch_fast(E, ids.data() + from + done, T, pos0 + done, true, true)) return false;
        if (want_df2 && (pos0 + done + T) > df2_tail_start) {
            const int ov_a = std::max(pos0 + done, df2_tail_start);
            const int off = ov_a - (pos0 + done);
            const int ov_n = (pos0 + done + T) - ov_a;
            const int fk = g_df2.mod.cfg.n_taps * g_df2.mod.cfg.H;
            GXH(hipSetDevice(E.c[0].dev));
            g_df2.mod.ingest_context(g_df2.d_tap_bt + (size_t)off * (size_t)fk, ov_n, ov_a, E.st[0]);
        }
        kv_pager_commit_pos(E, pos0 + done + T);
        if (want_mtp && *mtp_primed_io == pos0 + done) {
            float* rb = serve_R_pin((size_t)kMaxT * (size_t)kD);
            if (!rb) return false;
            GXH(hipSetDevice(E.c[0].dev));
            GXH(hipMemcpy(rb, E.c[0].bs.R, (size_t)T * kD * sizeof(float),
                          hipMemcpyDeviceToHost));
            int t = 0;
            for (; t < T; ++t) {
                const int64_t nxt = ids[(size_t)(from + done + t + 1)];
                if (!mtp::mtp_front(E, g_mtp, rb + (size_t)t * kD, (int32_t)nxt, pos0 + done + t))
                    break;
            }
            *mtp_primed_io = pos0 + done + t;
        }
        done += T;
        TailReplayCache& tc = TailReplayCache::inst();
        tc.refresh_env();
        const int new_pos = pos0 + done;
        if (tail_boundary_hit(prev_capture_pos, new_pos, tc.stride_val()))
            (void)tc.capture(E, ids, new_pos, req_spans);
        prev_capture_pos = new_pos;
    }
    if (mrope_active) {
        E.mrope_host.delta    = body_delta;
        E.mrope_host.open_grp = body_open;
        sync_mrope_dev(E);
    }
    if (!run_token_graph(E, ids[(size_t)(from + n - 1)], pos0 + n - 1, nullptr)) return false;
    if (want_df2) {
        if (pos0 + n - 1 >= df2_tail_start) {
            GXH(hipSetDevice(E.c[0].dev));
            g_df2.mod.ingest_context(g_df2.d_tap_t1, 1, pos0 + n - 1, E.st[0]);
        }
        *df2_primed_io = pos0 + n;
    }
    if (mrope_active) {
        E.mrope_host.delta    = end_delta;
        E.mrope_host.open_grp = end_open;
        sync_mrope_dev(E);
    }
    TailReplayCache& tc_end = TailReplayCache::inst();
    tc_end.refresh_env();
    if (tc_end.stride_val() > 0 && (pos0 + n) % tc_end.stride_val() == 0)
        (void)tc_end.capture(E, ids, pos0 + n, req_spans);
    if (want_mtp && *mtp_primed_io == pos0 + n - 2) *mtp_primed_io = pos0 + n - 1;
    if (fed_out) *fed_out = n;
    g_prime_io = nullptr;
    return true;
}

static bool serve_snap_take(Engine& E, const std::vector<int64_t>& ids, int upto) {
    (void)ids;
    (void)upto;
    if (!g_cfg.snap_enabled) return false;
    if (!serve_snap_ensure(E)) return false;
    for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
        GXH(hipSetDevice(E.c[r].dev));
        batch_snap_copy(g_serve_snap[r], E.c[r].ssm_base, E.c[r].conv_base, E.c[r].P.ple_hist, true,
                        E.st[r], E.c[r].P.idx_tail, E.c[r].P.idx_dead);
        GXH(hipStreamSynchronize(E.st[r]));
    }
    return true;
}

static bool serve_snap_restore(Engine& E, int ntokens, const std::vector<int64_t>& snap_ids) {
    for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
        GXH(hipSetDevice(E.c[r].dev));
        batch_snap_copy(g_serve_snap[r], E.c[r].ssm_base, E.c[r].conv_base, E.c[r].P.ple_hist, false,
                        E.st[r], E.c[r].P.idx_tail, E.c[r].P.idx_dead);
        if (E.c[r].P.idx_nsel) {
            // 44.57: zero every QSA slot (the async copy above only cleared slot 0 and DMA'd from a
            // stack variable, which is what faulted intermittently in the selftest).
            GXH(hipMemsetAsync(E.c[r].P.idx_nsel, 0, (size_t)tp2::kQsaSlots * sizeof(int), E.st[r]));
        }
        GXH(hipStreamSynchronize(E.st[r]));
    }
    // 44.57: the PLE history must be the snapshot's exact token list; resize() left stale ids.
    E.hist = snap_ids;
    set_pos(E, ntokens);
    return true;
}

static size_t lcp_len(const std::vector<int64_t>& a, const std::vector<int64_t>& b);

static bool tail_boundary_hit(int prev_pos, int new_pos, int stride);

static void serve_chunk_prime_and_tail(Engine& E, const int64_t* toks, int T, int pos,
                                       int64_t next_last);

static size_t lcp_len(const std::vector<int64_t>& a, const std::vector<int64_t>& b) {
    const size_t n = std::min(a.size(), b.size());
    size_t i = 0;
    while (i < n && a[i] == b[i]) ++i;
    return i;
}

// Returns the number of prompt tokens reused (skipped).  Only the first `upto` tokens of `ids` are
// materialised: serve mode snapshots at the user/assistant boundary so that a following turn - with
// or without our <think></think> wrapper - still finds an exact state to restore.
static int serve_prepare(Engine& E, const std::vector<int64_t>& ids, int upto, PrefixCache& pc,
                         const std::vector<gx::vis::PreprocImage>* req_imgs = nullptr,
                         const std::vector<gx::vis::VisSpanKey>* req_spans = nullptr,
                         int df2_tail_start = -1) {
    static const std::vector<gx::vis::VisSpanKey> kEmptyVis;
    const std::vector<gx::vis::VisSpanKey>& rvis = req_spans ? *req_spans : kEmptyVis;
    if (upto > (int)ids.size()) upto = (int)ids.size();
    if (upto <= 0) return -1;
    // A: exact live continuation (collision-proof across same-resolution distinct images!)
    if (!pc.live.empty() && (int)pc.live.size() < upto &&
        gx::vis::lcp_len_vis(pc.live, pc.live_vis, ids, rvis) == pc.live.size()) {
        const int from = (int)pc.live.size();
        gx::vis::mrope_state_at_prefix((size_t)from, pc.live_vis,
                                       E.mrope_host.delta, E.mrope_host.open_grp);
        sync_mrope_dev(E);
        const int dts = (df2_tail_start >= 0 && pc.df2_primed == from) ? df2_tail_start : -1;
        if (!serve_prefill(E, ids, from, upto, from, nullptr, &pc.mtp_primed, req_imgs, req_spans,
                           dts, dts >= 0 ? &pc.df2_primed : nullptr))
            return -1;
        if (dts < 0) pc.df2_primed = 0;
        return from;
    }
    // B: snapshot-restored continuation (a client that rewrote the assistant turn)
    if (pc.snap_ok && !pc.snap.empty() && (int)pc.snap.size() < upto &&
        gx::vis::lcp_len_vis(pc.snap, pc.snap_vis, ids, rvis) == pc.snap.size()) {
        if (!serve_snap_restore(E, (int)pc.snap.size(), pc.snap)) return -1;
        const int from = (int)pc.snap.size();
        gx::vis::mrope_state_at_prefix((size_t)from, pc.snap_vis,
                                       E.mrope_host.delta, E.mrope_host.open_grp);
        sync_mrope_dev(E);
        kv_pager_rewind_pos(E, from);
        g_nvme_store.on_rewind(from);
        // 44.55: MTP KV cells are append-only, so a restore can only shorten the primed prefix.
        pc.mtp_primed = std::min(pc.mtp_primed, std::max(0, from - 1));
        pc.df2_primed = 0;
        if (!serve_prefill(E, ids, from, upto, from, nullptr, &pc.mtp_primed, req_imgs, req_spans))
            return -1;
        return from;
    }
    // B-tail (§48.4b Tail-Replay): exact FP32 recurrent checkpoints in host RAM.  Requires the live
    // QSA KV prefix + vision spans to be byte-identical to the checkpoint; otherwise a restore could
    // expose stale attention cells.  The short tail is replayed through serve_prefill.
    {
        TailReplayCache& tc = TailReplayCache::inst();
        TailReplaySlot* ts = tc.find_best(pc.live, pc.live_vis, ids, rvis, upto);
        if (ts) {
            const int nt = (int)ts->ids.size();
            const std::vector<int64_t> ck_ids = ts->ids;
            const std::vector<gx::vis::VisSpanKey> ck_vis = ts->vis;
            if (tc.restore(E, *ts)) {
                E.hist = ck_ids;
                set_pos(E, nt);
                gx::vis::mrope_state_at_prefix((size_t)nt, ck_vis,
                                               E.mrope_host.delta, E.mrope_host.open_grp);
                sync_mrope_dev(E);
                kv_pager_rewind_pos(E, nt);
                g_nvme_store.on_rewind(nt);
                pc.snap_ok = false;
                pc.snap.clear();
                pc.snap_vis.clear();
                pc.mtp_primed = std::min(pc.mtp_primed, std::max(0, nt - 1));
                pc.df2_primed = 0;
                pc.live = ck_ids;
                pc.live_vis = ck_vis;
                if (!serve_prefill(E, ids, nt, upto, nt, nullptr, &pc.mtp_primed, req_imgs, req_spans))
                    return -1;
                pc.live.assign(ids.begin(), ids.begin() + upto);
                pc.live_vis = vis_spans_for_prefix(rvis, (size_t)upto);
                tc.stats.hits++;
                tc.stats.tokens_saved += (uint64_t)nt;
                if (std::getenv("GX_SERVE_TRACE")) {
                    std::printf("[serve] tail hit restore %d, replay %d -> %d (hits=%llu)\n", nt,
                                upto - nt, upto, (unsigned long long)tc.stats.hits);
                    std::fflush(stdout);
                }
                return nt;
            }
        }
    }
    // B2 (44.56 + §52.2): multi-session RAM/NVMe switch - cleanly bypassed when multimodal spans
    // are active in either the incoming request or outgoing live session (preserves GXKV0003 wire
    // format 100% untouched and prevents disk false-hits between same-size screenshots).
    const bool has_vis = !rvis.empty() || !pc.live_vis.empty();
    if (!has_vis && g_nvme_store.enabled() && upto >= 64) {
        if ((int)pc.live.size() >= 64) (void)g_nvme_store.save_session(E, pc.live);
        const int slot = g_nvme_store.find_best_prefix(ids, upto, 64);
        if (slot >= 0) {
            const int from = (int)g_nvme_store.slots[(size_t)slot].ntokens;
            const std::vector<int64_t> restored_ids = g_nvme_store.slots[(size_t)slot].ids;
            const uint64_t lease_seq = g_nvme_store.acquire_slot(slot);
            double load_ms = 0.0;
            const bool loaded = g_nvme_store.load_session(E, slot, &load_ms);
            g_nvme_store.release_slot_by_seq(lease_seq);
            if (loaded) {
                g_nvme_store.stats.hits++;
                g_nvme_store.stats.switches++;
                pc.snap_ok = false;
                pc.snap.clear();
                pc.snap_vis.clear();
                pc.mtp_primed = 0;
                pc.df2_primed = 0;
                pc.live = restored_ids;
                pc.live_vis.clear();
                E.mrope_host.delta = 0;
                E.mrope_host.open_grp = gx::vis::kInactiveOpenGrp;
                sync_mrope_dev(E);
                if (std::getenv("GX_SERVE_TRACE")) {
                    std::printf("[serve] kv_cache switch restore %d tok from %s in %.2f ms "
                                "(ram_hits=%llu disk_reads=%llu)\n",
                                from, g_nvme_store.stats.last_load_from_ram ? "ram" : "disk",
                                load_ms, (unsigned long long)g_nvme_store.stats.ram_hits,
                                (unsigned long long)g_nvme_store.stats.disk_reads);
                    std::fflush(stdout);
                }
                if (!serve_prefill(E, ids, from, upto, from, nullptr, &pc.mtp_primed)) return -1;
                return from;
            }
        }
    }
    // C: nothing usable - full reset
    reset_state(E);
    pc.snap_ok = false;
    pc.snap.clear();
    pc.snap_vis.clear();
    pc.live.clear();
    pc.live_vis.clear();
    pc.mtp_primed = 0;
    pc.df2_primed = 0;
    if (df2_tail_start >= 0 && df2::df2_ready(g_df2)) {
        g_df2.mod.reset_context();
        g_df2.ngram.reset();
        g_df2.high_pos[0] = -1000000;
        g_df2.high_pos[1] = -1000000;
        g_df2.high_pos[2] = -1000000;
    }
    if (!serve_prefill(E, ids, 0, upto, 0, nullptr, &pc.mtp_primed, req_imgs, req_spans,
                       df2_tail_start, df2_tail_start >= 0 ? &pc.df2_primed : nullptr))
        return -1;
    return 0;
}

// ------------------------------------------------------------------ generation
struct GenResult {
    std::vector<int32_t> ids;
    std::string text;
    int prompt_tokens = 0;
    int reused = 0;
    int finish = 0;   // 0 length, 1 stop id, 2 stop string
    double prefill_ms = 0, decode_ms = 0;
    int spec_win = 0, spec_acc = 0;   // 44.55: speculative windows and accepted tokens
};

struct GenReq {
    std::vector<int64_t> ids;
    std::vector<gx::vis::PreprocImage> vis_imgs;   // v0.3.5: preprocessed images in prompt order
    std::vector<gx::vis::VisSpanKey> vis_spans;    // v0.3.5: sorted non-overlapping <|image_pad|> spans
    int max_tokens = 128;
    SampleParams sp;
    std::vector<std::string> stop_strings;
    bool stream = false;
    bool allow_spec = true;
    bool enable_thinking = false;   // 44.53: the handler parses <think> only when this is set
    int snap_skip_tail = 0;   // trailing prompt tokens that are the generation prompt (assistant header)
    int sys_prefix_end = 0;   // v0.5.0 S1: token boundary right after system/tools block for radix ckpt
    bool is_json_response_format = false;     // v0.6.0-rc2 Bug 3C: bypass OutParser for json_schema/json_object
    gx::v05::JsonSchemaMasker schema_masker;  // v0.5.0 S2: optional response_format / tool_choice PDA
};

using DeltaFn = std::function<bool(const std::string& delta)>;   // return false = client gone

struct DiceCfgGuard {
    gx_dice::DiceSampleCfg prev;
    explicit DiceCfgGuard(const gx_dice::DiceSampleCfg& cur) : prev(g_dice_cfg) { g_dice_cfg = cur; }
    ~DiceCfgGuard() { g_dice_cfg = prev; }
};

static gx::v05::CompiledSchemaVocab g_solo_schema_vocab;
static bool g_solo_schema_vocab_ready = false;

static inline void ensure_solo_schema_vocab() {
    if (!g_solo_schema_vocab_ready && g_tok.n_vocab > 0) {
        g_solo_schema_vocab.build_from_tokenizer(g_tok);
        g_solo_schema_vocab_ready = true;
    }
}

static bool serve_generate(Engine& E, PrefixCache& pc, const GenReq& req, GenResult& out,
                           const DeltaFn& on_delta) {
    const auto t0 = std::chrono::steady_clock::now();
    const int nids = (int)req.ids.size();
    int snaptok = nids - req.snap_skip_tail;
    if (snaptok < 1) snaptok = nids;
    const bool greedy = is_pure_greedy(req.sp);
    const bool want_df2_solo =
        (g_spec > 0 && df2::df2_ready(g_df2) && req.allow_spec &&
         (greedy || gx::v05::v05_b1_dice_spec_enabled()) &&
         std::getenv("GX_SERVE_NO_SPEC") == nullptr);
    const int df2_tail_start = want_df2_solo ? std::max(0, nids - g_df2.mod.cfg.win) : -1;
    prefill::pfch::pf_set_chunk_hook(serve_chunk_prime_and_tail);   // 44.55 + §48.4b: MTP + tail capture
    const int reused = serve_prepare(E, req.ids, snaptok, pc, &req.vis_imgs, &req.vis_spans, df2_tail_start);
    if (reused < 0) return false;
    out.reused = reused;
    out.prompt_tokens = nids;
    // snapshot at the user/assistant boundary (before generation changes anything)
    if (g_cfg.snap_enabled) {
        if (serve_snap_take(E, req.ids, snaptok)) {
            pc.snap.assign(req.ids.begin(), req.ids.begin() + snaptok);
            pc.snap_vis = vis_spans_for_prefix(req.vis_spans, (size_t)snaptok);
            pc.snap_ok = true;
        } else {
            pc.snap_ok = false;
            pc.snap_vis.clear();
        }
    }
    if (snaptok < nids) {
        const int dts2 = (want_df2_solo && pc.df2_primed == snaptok) ? df2_tail_start : -1;
        if (!serve_prefill(E, req.ids, snaptok, nids, snaptok, nullptr, &pc.mtp_primed,
                           &req.vis_imgs, &req.vis_spans,
                           dts2, dts2 >= 0 ? &pc.df2_primed : nullptr))
            return false;
        if (dts2 < 0) pc.df2_primed = 0;
    }
    pc.live = req.ids;
    pc.live_vis = req.vis_spans;
    const auto t1 = std::chrono::steady_clock::now();
    int pos = nids;

    const std::vector<int64_t> stop_ids = g_tok.stop_ids();
    size_t max_stop = 0;
    for (const auto& s : req.stop_strings) max_stop = std::max(max_stop, s.size());
    Tokenizer::Stream dec;
    std::string pend;
    std::vector<float> logits;
    TokenCounts counts;
    counts.add_all(req.ids);
    Sampler samp(req.sp.seed);
    gx_dice::DiceSampleCfg solo_dcfg{};
    solo_dcfg.temp  = (req.sp.temperature > 1e-5f) ? req.sp.temperature : 0.0f;
    solo_dcfg.top_p = req.sp.top_p;
    solo_dcfg.min_p = req.sp.min_p;
    solo_dcfg.top_k = req.sp.top_k;
    if (req.sp.seed >= 0) {
        solo_dcfg.seed = (uint64_t)req.sp.seed;
    } else {
        std::random_device rd;
        solo_dcfg.seed = ((uint64_t)rd() << 32) ^ (uint64_t)rd();
    }
    gx::v05::SlotPenaltyRingHost pen_ring;
    pen_ring.configure_spec<gx::ActiveSpec>();
    pen_ring.add_all(req.ids);
    gx::v05::JsonSchemaMasker schema_masker = req.schema_masker;
    std::vector<uint32_t> schema_mask_buf;
    const bool solo_no_pen = (req.sp.presence_penalty == 0.0f &&
                              req.sp.frequency_penalty == 0.0f &&
                              req.sp.repetition_penalty == 1.0f);
    size_t emitted_chars = 0;
    (void)0;

    auto sample_solo_t1 = [&](int abs_pos) -> int {
        const bool need_schema = schema_masker.active();
        if (greedy && !need_schema && solo_no_pen) return pick_tok(E);
        if (gx::v05::v05_gpu_sampler_enabled()) {
            const gx::v05::V05DiceCfg vcfg =
                gx::v05::V05DiceCfg::from_sample_params(req.sp, solo_dcfg.seed);
            const gx::v05::SlotPenaltyRingHost* pr_ptr = &pen_ring;
            const uint32_t* mask_ptr = nullptr;
            if (need_schema) {
                ensure_solo_schema_vocab();
                schema_mask_buf.resize((size_t)g_solo_schema_vocab.mask_words, 0u);
                (void)schema_masker.fill_vocab_bitmask(g_solo_schema_vocab, schema_mask_buf.data());
                mask_ptr = schema_mask_buf.data();
            }
            const int32_t ap = (int32_t)abs_pos;
            int tok = 0;
            if (v05_gpu_sample_multislot(E, 1, /*from_batch=*/false, &vcfg, &req.sp, &ap,
                                         &pr_ptr, &mask_ptr, &tok)) {
                return tok;
            }
        }
        if (greedy) return pick_tok(E);
        if (topk_fast_ok(req.sp)) {
            const float it = 1.0f / (req.sp.temperature > 1e-5f ? req.sp.temperature : 1.0f);
            float cv[2 * kHeadTopkOut];
            int ci[2 * kHeadTopkOut];
            int nc = 0;
            double tmx = 0.0, tsum = 0.0;
            read_topk64(E, it, cv, ci, nc, tmx, tsum);
            return samp.sample_topk(cv, ci, nc, tmx, tsum, req.sp);
        }
        read_logits(E, logits);
        return samp.sample(logits, req.sp, counts);
    };

    // 44.55: one place for the stop-id check, the text holdback and the accounting.  The T=1 loop
    // feeds with run_token_graph; a speculative window feeds the same tokens through
    // run_batch_fast, so only the emit half is shared and the caller owns the feed.
    enum { EMIT_FEED = 0, EMIT_STOP = 1, EMIT_GONE = 2, EMIT_FULL = 3 };
    auto emit_tok = [&](int tok) -> int {
        bool is_stop = false;
        for (int64_t s : stop_ids)
            if (s == (int64_t)tok) is_stop = true;
        if (!is_stop) {
            const std::string chunk = dec.push(g_tok, tok);
            if (!chunk.empty()) {
                pend += chunk;
                if (max_stop > 0) {
                    bool cut = false;
                    size_t at = std::string::npos;
                    for (const auto& s : req.stop_strings) {
                        const size_t f = pend.find(s);
                        if (f != std::string::npos && f < at) { at = f; cut = true; }
                    }
                    if (cut) {
                        const std::string emit = pend.substr(0, at);
                        if (!emit.empty()) {
                            out.text += emit;
                            if (on_delta && !on_delta(emit)) return EMIT_GONE;
                        }
                        pend.clear();
                        out.finish = 2;
                        return EMIT_STOP;
                    }
                    if (pend.size() > max_stop - 1) {
                        const std::string emit = pend.substr(0, pend.size() - (max_stop - 1));
                        pend.erase(0, emit.size());
                        out.text += emit;
                        if (on_delta && !on_delta(emit)) return EMIT_GONE;
                    }
                } else {
                    out.text += pend;
                    if (on_delta && !on_delta(pend)) { pend.clear(); return EMIT_GONE; }
                    pend.clear();
                }
            }
        }
        if (is_stop) { out.finish = 1; return EMIT_STOP; }
        out.ids.push_back(tok);
        counts.add(tok);
        pen_ring.add_token(tok);
        if (schema_masker.active()) {
            ensure_solo_schema_vocab();
            (void)schema_masker.accept_token(g_solo_schema_vocab, tok);
        }
        if ((int)out.ids.size() >= req.max_tokens) { out.finish = 0; return EMIT_FULL; }
        return EMIT_FEED;
    };

    // v0.5.0 S2+S3: Unified solo B==1 DFlash-2 + SAM speculative decode (greedy, DICE, penalties, schema).
    auto run_df2_solo = [&]() -> bool {
        const int srv_max_pos = E.c[0].P.kv_i8 ? E.c[0].P.kv_max : tp2::kMaxPos;
        const bool lazy = (std::getenv("GX_SPEC_NOLAZY") == nullptr);
        if (!(want_df2_solo && pc.df2_primed == nids &&
              pos + tp2::kMaxT < srv_max_pos && snap_ensure(E, !lazy)))
            return false;
        df2::DFlash2Ctx& D = g_df2;
        for (int i = reused; i < nids; ++i) {
            const int32_t pt = (int32_t)req.ids[(size_t)i];
            D.ngram.push(pt);
            df2::df2_note_tok(D, pt, i);
        }
        int32_t tok = (int32_t)sample_solo_t1(pos);
        D.ngram.push(tok);
        df2::df2_note_tok(D, tok, pos);
        if (emit_tok(tok) != EMIT_FEED) return true;
        bool pending = true;
        const int max_sam = std::min(g_spec, tp2::kMaxT - 1);
        const int df2_cap = df2::df2_extrap_enabled()
                                ? (gx_df2::kMaxBlock - 1)
                                : std::min(gx_df2::kMaxBlock - 1, D.mod.cfg.block_size - 1);
        while (true) {
            const int rem = req.max_tokens - (int)out.ids.size();
            const int K_sam = std::min(max_sam, std::min(rem, srv_max_pos - pos - 2));
            const int K_df2 = std::min(std::min(max_sam, df2_cap), std::min(rem, srv_max_pos - pos - 2));
            if (rem <= 0 || K_sam < 1 || K_df2 < 1) break;
            int32_t drafts[tp2::kMaxT] = {0};
            float probs[tp2::kMaxT] = {0.0f};
            int D_run = 0;
            const bool use_sam = df2::df2_sam_enabled();
            const bool use_chain = use_sam && df2::df2_sam_chain_enabled();
            int32_t sam_d[tp2::kMaxT] = {0};
            int sam_n = 0;
            const int mlen = use_sam ? D.ngram.query(K_sam, sam_d, &sam_n) : 0;
            if ((mlen >= 6 && sam_n >= 3) || (mlen >= 5 && sam_n >= 4)) {
                D_run = sam_n;
                for (int i = 0; i < D_run; ++i) drafts[i] = sam_d[i];
            } else {
                DiceCfgGuard dguard(solo_dcfg);
                if (!df2::df2_draft_block(E, D, tok, pos, K_df2, drafts, probs)) break;
                const char* e_conf = std::getenv("GX_DF2_CONF");
                const float conf_thr = (e_conf && *e_conf)
                    ? (float)std::atof(e_conf)
                    : (gx::ActiveSpec::kUseS50Fast35BPath ? gx::ActiveSpec::kDefaultDf2ConfThresh : (pool_is_high_res() ? gx::ActiveSpec::kDefaultDf2ConfThresh : 0.52f));
                int keep = 0;
                for (int d = 0; d < K_df2; ++d) {
                    if (probs[d] < conf_thr) break;
                    ++keep;
                }
                D_run = keep;
                if (use_chain && D_run >= 1 && D_run < K_sam && probs[D_run - 1] >= 0.45f) {
                    int32_t chain_d[tp2::kMaxT] = {0};
                    int chain_n = 0;
                    const int cmlen = D.ngram.query_with_extra(drafts, D_run, K_sam - D_run, chain_d, &chain_n);
                    if (cmlen >= 6 && chain_n >= 2) {
                        const int add = (cmlen >= 8) ? chain_n
                                                     : ((cmlen >= 7) ? std::min(chain_n, 6) : std::min(chain_n, 3));
                        for (int i = 0; i < add; ++i) drafts[D_run + i] = chain_d[i];
                        D_run += add;
                    }
                }
            }
            if (D_run <= 0) {
                if (!run_token_graph(E, tok, pos, nullptr)) break;
                const int32_t tok_new = (int32_t)sample_solo_t1(pos + 1);
                GXH(hipSetDevice(E.c[0].dev));
                D.mod.ingest_context(D.d_tap_t1, 1, pos, E.st[0], true, E.od[0].get());
                pc.live.push_back(tok);
                pos += 1;
                pc.df2_primed = pos;
                out.spec_win += 1;
                out.spec_acc += 1;
                D.ngram.push(tok_new);
                df2::df2_note_tok(D, tok_new, pos);
                pending = false;
                if (emit_tok(tok_new) != EMIT_FEED) return true;
                tok = tok_new;
                pending = true;
                continue;
            }
            const int T = D_run + 1;
            int64_t toks[tp2::kMaxT];
            toks[0] = tok;
            for (int i = 0; i < D_run; ++i) toks[i + 1] = drafts[i];
            for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
                GXH(hipSetDevice(E.c[r].dev));
                batch_snap_copy(g_snap[r], E.c[r].ssm_base, E.c[r].conv_base, E.c[r].P.ple_hist,
                                true, E.st[r], E.c[r].P.idx_tail, E.c[r].P.idx_dead,
                                E.c[r].ssm_q8_base, E.c[r].ssm_sc_base);
            }
            if (!run_batch_fast(E, toks, T, pos, true, true, lazy)) break;
            int vg[tp2::kMaxT] = {0};
            const bool v05_non_greedy = !greedy || schema_masker.active() || !solo_no_pen;
            if (v05_non_greedy && gx::v05::v05_gpu_sampler_enabled()) {
                gx::v05::V05DiceCfg cfgs_t[tp2::kMaxT];
                gxsrv::SampleParams sps_t[tp2::kMaxT];
                int32_t ap_t[tp2::kMaxT];
                const uint32_t* mask_t[tp2::kMaxT];
                std::vector<uint32_t> row_masks[tp2::kMaxT];
                const bool use_schema = schema_masker.active();
                if (use_schema) ensure_solo_schema_vocab();
                const auto schema_snap = schema_masker.snapshot();
                for (int t = 0; t < T; ++t) {
                    cfgs_t[t] = gx::v05::V05DiceCfg::from_sample_params(req.sp, solo_dcfg.seed);
                    sps_t[t]  = req.sp;
                    ap_t[t]   = pos + 1 + t;
                    mask_t[t] = nullptr;
                    if (use_schema) {
                        row_masks[t].resize((size_t)g_solo_schema_vocab.mask_words, 0u);
                        (void)schema_masker.fill_vocab_bitmask(g_solo_schema_vocab, row_masks[t].data());
                        mask_t[t] = row_masks[t].data();
                        if (t < D_run) (void)schema_masker.accept_token(g_solo_schema_vocab, drafts[t]);
                    }
                }
                if (use_schema) schema_masker.restore(schema_snap);
                if (!v05_gpu_sample_spec_window(E, T, drafts, cfgs_t, sps_t, ap_t, pen_ring, mask_t, vg))
                    break;
            } else {
                for (int t = 0; t < T; ++t) {
                    const int i0 = (int)g_bvfold_pin[0][t * 2 + 1];
                    if constexpr (gx::ActiveSpec::kTP > 1) {
                        const float v0 = g_bvfold_pin[0][t * 2 + 0];
                        const float v1 = g_bvfold_pin[1][t * 2 + 0];
                        const int i1 = (int)g_bvfold_pin[1][t * 2 + 1];
                        vg[t] = (v1 > v0) ? (tp2::kHeadRowsLoc + i1) : i0;
                    } else {
                        vg[t] = i0;
                    }
                }
            }
            int j = D_run;
            for (int t = 0; t < D_run; ++t) {
                if (vg[t] != (int)drafts[t]) { j = t; break; }
            }
            const int a = j + 1;
            const int32_t tok_new = (int32_t)vg[j];
            const bool ovl_ctx = (D.ctx_st != nullptr);
            if (ovl_ctx) {
                GXH(hipSetDevice(E.c[0].dev));
                D.mod.ingest_context(D.d_tap_bt, a, pos, D.ctx_st, true, nullptr);
            }
            if (lazy || a < T) {
                if (!run_rollback_fast(E, a, true)) break;
            }
            E.hist.resize((size_t)(pos + a));
            set_pos(E, pos + a);
            GXH(hipSetDevice(E.c[0].dev));
            if (ovl_ctx) {
                GXH(hipStreamSynchronize(D.ctx_st));
            } else {
                D.mod.ingest_context(D.d_tap_bt, a, pos, E.st[0], true, E.od[0].get());
            }
            pc.live.push_back(tok);
            for (int m = 1; m < a; ++m) pc.live.push_back(toks[m]);
            pos += a;
            pc.df2_primed = pos;
            kv_pager_commit_pos(E, pos);
            out.spec_win += 1;
            out.spec_acc += a;
            pending = false;
            if (g_adapt_every > 0) pool_adapt(E, out.spec_win);
            for (int m = 1; m < a; ++m) {
                const int32_t acc_t = (int32_t)toks[m];
                D.ngram.push(acc_t);
                df2::df2_note_tok(D, acc_t, pos - a + m);
                const int e2 = emit_tok(acc_t);
                if (e2 == EMIT_FEED) continue;
                if (e2 == EMIT_GONE) return true;
                pc.live.clear();
                pc.live_vis.clear();
                pc.df2_primed = 0;
                return true;
            }
            D.ngram.push(tok_new);
            df2::df2_note_tok(D, tok_new, pos);
            if (emit_tok(tok_new) != EMIT_FEED) return true;
            tok = tok_new;
            pending = true;
        }
        if (pending) {
            if (!run_token_graph(E, tok, pos, nullptr)) return true;
            GXH(hipSetDevice(E.c[0].dev));
            D.mod.ingest_context(D.d_tap_t1, 1, pos, E.st[0], true, E.od[0].get());
            pos += 1;
            pc.live.push_back(tok);
            pc.df2_primed = pos;
            if (g_adapt_every > 0) pool_adapt(E, out.spec_win);
        }
        return false;
    };

    // 44.55: live greedy MTP, an exact port of spec_decode()'s window (src/mtp/mtp_forward.hip).
    // serve_prefill primed the drafter, so hR/cell pos-1 feed the first draft; each window drafts D
    // tokens, verifies D+1 in one batched pass, rolls the KV/GDN state back to the accepted prefix,
    // re-primes the drafter from the verified rows and emits the accepted tokens.
    auto run_spec = [&]() -> bool {   // true = generation finished here, false = continue with T=1
        const int srv_max_pos = E.c[0].P.kv_i8 ? E.c[0].P.kv_max : tp2::kMaxPos;
        if (!(g_spec > 0 && mtp::mtp_ready(g_mtp) && req.allow_spec && greedy &&
              std::getenv("GX_SERVE_NO_SPEC") == nullptr && pc.mtp_primed == nids - 1 &&
              g_spec <= 7 && pos + 8 < srv_max_pos &&
              snap_ensure(E) && g_snap[0].ple != nullptr &&
              (gx::ActiveSpec::kTP == 1 || g_snap[1].ple != nullptr) &&
              serve_snap_ensure(E)))
            return false;
        std::vector<float> hR((size_t)kD), Rrows((size_t)(g_spec + 1) * (size_t)kD, 0.0f);
        GXH(hipSetDevice(E.c[0].dev));
        read_R(E, hR.data());
        int32_t tok = (int32_t)pick_tok(E);
        if (emit_tok(tok) != EMIT_FEED) return true;
        std::vector<int64_t> toks;
        int32_t vg[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0};
        bool pending = true;
        while (true) {
            if (pos + 8 >= srv_max_pos) break;
            const int rem = req.max_tokens - (int)out.ids.size();
            if (rem <= 0) break;
            const int K = std::min(g_spec, rem);
            int32_t drafts[8] = {0, 0, 0, 0, 0, 0, 0, 0};
            int D = 0;
            bool derec = true;
            for (int j = 0; j < K; ++j) {
                const float* h = (j == 0) ? hR.data() : nullptr;
                const int32_t tt = (j == 0) ? tok : drafts[j - 1];
                float pr = 0.0f;
                if (!mtp::mtp_step(E, g_mtp, h, tt, pos - 1 + j, &drafts[j], &pr)) { derec = false; break; }
                D = j + 1;
                if (pr < g_spec_min_p) break;
            }
            if (!derec || D <= 0) break;
            const int T = D + 1;
            toks.assign((size_t)T, 0);
            toks[0] = (int64_t)tok;
            for (int j = 0; j < D; ++j) toks[(size_t)j + 1] = (int64_t)drafts[j];
            for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
                GXH(hipSetDevice(E.c[r].dev));
                batch_snap_copy(g_snap[r], E.c[r].ssm_base, E.c[r].conv_base, E.c[r].P.ple_hist, true,
                                E.st[r], E.c[r].P.idx_tail, E.c[r].P.idx_dead);
            }
            if (!run_batch_fast(E, toks.data(), T, pos, true, false)) break;
            for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
                GXH(hipSetDevice(E.c[r].dev));
                mtp::k_mtp_row_argmax<<<T, 256, 0, E.st[r]>>>(E.c[r].bs.logits_loc, tp2::kHeadRowsLoc,
                                                             g_mtp.c[r].hscan);
                GXH(hipMemcpyAsync(g_mtp.c[r].hfold, g_mtp.c[r].hscan, (size_t)T * 2 * sizeof(float),
                                   hipMemcpyDeviceToHost, E.st[r]));
            }
            int* ep = g_err_pin();
            ep[0] = ep[1] = 0;
            bool okwin = true;
            for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
                GXH(hipSetDevice(E.c[r].dev));
                if (hipStreamSynchronize(E.st[r]) != hipSuccess) { okwin = false; break; }
                if (hipMemcpy(ep + r, E.c[r].P.errflag, 4, hipMemcpyDeviceToHost) != hipSuccess) {
                    okwin = false;
                    break;
                }
            }
            if (!okwin || ep[0] != 0 || (gx::ActiveSpec::kTP > 1 && ep[1] != 0)) break;
            set_pos(E, pos + T);
            for (int t = 0; t < T; ++t) {
                const int i0 = (int)g_mtp.c[0].hfold[(size_t)(t * 2) + 1];
                if constexpr (gx::ActiveSpec::kTP > 1) {
                    const float v0 = g_mtp.c[0].hfold[(size_t)(t * 2) + 0];
                    const float v1 = g_mtp.c[1].hfold[(size_t)(t * 2) + 0];
                    const int i1 = (int)g_mtp.c[1].hfold[(size_t)(t * 2) + 1];
                    vg[t] = (v1 > v0) ? (tp2::kHeadRowsLoc + i1) : i0;
                } else {
                    vg[t] = i0;
                }
            }
            int jm = D;
            for (int t = 0; t < D; ++t)
                if (vg[t] != drafts[t]) { jm = t; break; }
            const int a = jm + 1;
            const int32_t tok_new = (int32_t)vg[jm];
            float* rpin = serve_R_pin((size_t)(g_spec + 1) * (size_t)kD);
            if (!rpin) break;
            GXH(hipSetDevice(E.c[0].dev));
            GXH(hipMemcpy(rpin, E.c[0].bs.R, (size_t)a * (size_t)kD * sizeof(float),
                          hipMemcpyDeviceToHost));
            std::memcpy(Rrows.data(), rpin, (size_t)a * (size_t)kD * sizeof(float));
            if (a < T) {
                if (!run_rollback_fast(E, a, true)) break;
                set_pos(E, pos + a);
                E.hist.resize((size_t)(pos + a));
            }
            for (int i = 0; i <= a; ++i) {
                const int32_t tt = (i == 0) ? tok : (i < a ? (int32_t)toks[(size_t)i] : tok_new);
                const float* h = (i == 0) ? hR.data() : &Rrows[(size_t)(i - 1) * (size_t)kD];
                if (!mtp::mtp_front(E, g_mtp, h, tt, pos - 1 + i)) break;
            }
            pc.live.push_back(tok);
            for (int j = 0; j + 1 < a; ++j) pc.live.push_back(drafts[j]);
            hR.assign(Rrows.begin() + (size_t)(a - 1) * kD, Rrows.begin() + (size_t)a * kD);
            pos += a;
            kv_pager_commit_pos(E, pos);
            pc.mtp_primed = pos - 1;
            out.spec_win += 1;
            out.spec_acc += a;
            pending = false;
            if (g_adapt_every > 0) pool_adapt(E, out.spec_win);
            for (int m = 0; m + 1 < a; ++m) {
                const int e2 = emit_tok(drafts[m]);
                if (e2 == EMIT_FEED) continue;
                if (e2 == EMIT_GONE) return true;
                pc.live.clear();   // a stop mid-window: the later drafts were already fed
                pc.live_vis.clear();
                pc.mtp_primed = 0;
                return true;
            }
            if (emit_tok(tok_new) != EMIT_FEED) return true;
            tok = tok_new;
            pending = true;
        }
        if (!hR.empty()) {   // keep E.c[0].P.R exact for a turn-2 live continuation
            GXH(hipSetDevice(E.c[0].dev));
            GXH(hipMemcpy(E.c[0].P.R, hR.data(), (size_t)kD * sizeof(float), hipMemcpyHostToDevice));
        }
        if (pending) {
            if (!run_token_graph(E, tok, pos, nullptr)) return true;
            pos += 1;
            pc.live.push_back(tok);
            if (pc.mtp_primed < pos - 1) pc.mtp_primed = pos - 1;
            if (g_adapt_every > 0) pool_adapt(E, out.spec_win);
        }
        return false;
    };
    const auto g0 = std::chrono::steady_clock::now();
    auto bank = [&]() {   // 44.55: every early exit must still report prefill/decode timings
        const auto g1 = std::chrono::steady_clock::now();
        out.prefill_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        out.decode_ms = std::chrono::duration<double, std::milli>(g1 - g0).count();
        g_cfg.pre_reused += (size_t)reused;
        g_cfg.pre_total += req.ids.size();
    };
    if (run_df2_solo() || run_spec()) {   // 44.55 + v0.5.0: speculative path returns here, bank timings + holdback
        if (!pend.empty()) {
            out.text += pend;
            if (on_delta) on_delta(pend);
        }
        bank();
        return true;
    }
    for (int k = 0; k < req.max_tokens; ++k) {
        const int tok = sample_solo_t1(pos);
        if (tok < 0) break;
        const int erc = emit_tok(tok);
        if (erc == EMIT_STOP || erc == EMIT_GONE) {
            bank();
            return true;
        }
        if (erc == EMIT_FULL) break;
        if (!run_token_graph(E, tok, pos, nullptr)) return false;
        pos += 1;
        pc.live.push_back(tok);
        if (g_adapt_every > 0) pool_adapt(E, pos);
    }
    if (!pend.empty()) {
        out.text += pend;
        if (on_delta) on_delta(pend);
    }
    (void)0;
    if (std::getenv("GX_SERVE_TRACE"))
        std::printf("[serve] gen %zu tok, live %zu, pos %d, reuse %d\n", out.ids.size(), pc.live.size(),
                    pos, reused);
    bank();
    emitted_chars = 0;
    (void)emitted_chars;
    return true;
}

// ------------------------------------------------------------------ selftests
static int serve_selftest(Engine& E) {
    int bad = 0;
    if (!g_gexec[0]) p2p_capture(E);   // the T=1 arms launch the captured graph
    const int adapt_saved = g_adapt_every;
    g_adapt_every = 0;   // the swapper must not move experts between the two runs we compare
    // ---- 1. sampler unit checks on a synthetic logit vector
    {
        std::vector<float> lg(64, 0.f);
        lg[3] = 10.f; lg[7] = 9.f; lg[11] = 8.f;
        SampleParams p;
        p.temperature = 1.0f;
        p.top_k = 2;
        TokenCounts c;
        Sampler s(42);
        bool only_top2 = true;
        for (int i = 0; i < 64; ++i) {
            std::vector<float> t = lg;
            const int id = s.sample(t, p, c);
            if (id != 3 && id != 7) only_top2 = false;
        }
        gate(only_top2, "sampler top_k", "only the two most likely ids are ever drawn");
        SampleParams pm;
        pm.temperature = 1.0f;
        pm.min_p = 0.9f;
        int minp_ok = 1;
        for (int i = 0; i < 32; ++i) {
            std::vector<float> t = lg;
            const int id = s.sample(t, pm, c);
            if (id != 3) minp_ok = 0;   // 10 vs 9 logits: min_p 0.9 keeps only the top
        }
        gate(minp_ok == 1, "sampler min_p", "min_p 0.9 leaves the argmax only");
        SampleParams pp;
        pp.temperature = 1.0f;
        pp.presence_penalty = 5.0f;
        TokenCounts c2;
        c2.add(3);
        c2.add(3);
        c2.add(3);
        int not3 = 0;
        for (int i = 0; i < 32; ++i) {
            std::vector<float> t = lg;
            if (s.sample(t, pp, c2) != 3) not3++;
        }
        gate(not3 > 0, "sampler presence_penalty", "a heavily repeated token gets pushed off the top");
    }
    // ---- 2. greedy == GPU argmax over 64 steps
    {
        reset_state(E);
        std::vector<int64_t> ids = g_tok.encode("The capital of France is", true);
        if (!serve_prefill(E, ids, 0, (int)ids.size(), 0, nullptr)) return 5;
        std::vector<float> lg;
        int diffs = 0;
        for (int k = 0; k < 64; ++k) {
            read_logits(E, lg);
            const int host = argmax(lg.data(), (int64_t)lg.size());
            const int gpu = pick_tok(E);
            if (host != gpu) diffs++;
            if (!run_token_graph(E, gpu, (int)ids.size() + k, nullptr)) return 5;
        }
        char b[128];
        std::snprintf(b, sizeof b, "%d/64", diffs);
        gate(diffs == 0, "sampler temperature=0 == GPU argmax", b);
        bad += diffs != 0;
    }
    // ---- 3. seeded sampling reproducibility
    {
        auto run = [&](int64_t seed, std::vector<int32_t>& got) -> bool {
            reset_state(E);
            std::vector<int64_t> ids = g_tok.encode("Write a haiku about the sea.", true);
            if (!serve_prefill(E, ids, 0, (int)ids.size(), 0, nullptr)) return false;
            SampleParams p;
            p.temperature = 0.7f;
            p.top_p = 0.9f;
            p.min_p = 0.05f;
            p.presence_penalty = 0.5f;
            p.seed = seed;
            Sampler s(seed);
            TokenCounts c;
            c.add_all(ids);
            std::vector<float> lg;
            int pos = (int)ids.size();
            for (int k = 0; k < 64; ++k) {
                read_logits(E, lg);
                const int tok = s.sample(lg, p, c);
                got.push_back(tok);
                c.add(tok);
                if (k + 1 >= 64) break;
                if (!run_token_graph(E, tok, pos, nullptr)) return false;
                pos++;
            }
            return true;
        };
        std::vector<int32_t> a, b2, c3;
        if (!run(42, a) || !run(42, b2) || !run(43, c3)) return 5;
        int d1 = 0, d2 = 0;
        for (size_t i = 0; i < a.size(); ++i) {
            if (a[i] != b2[i]) d1++;
            if (a[i] != c3[i]) d2++;
        }
        char b[160];
        std::snprintf(b, sizeof b, "seed42 vs seed42 %d/64, seed42 vs seed43 %d/64", d1, d2);
        gate(d1 == 0 && d2 > 0, "sampler seeded reproducibility", b);
        bad += !(d1 == 0 && d2 > 0);
    }
    // ---- 3b. §45.3 distributed top-k sampling == full-logit sampling, token for token
    {
        reset_state(E);
        std::vector<int64_t> ids = g_tok.encode("Write a haiku about the sea.", true);
        if (!serve_prefill(E, ids, 0, (int)ids.size(), 0, nullptr)) return 5;
        struct TkCase { float t, tp, mp; int k; };
        const TkCase cs[2] = {{0.7f, 0.95f, 0.05f, 20}, {1.0f, 0.9f, 0.0f, 64}};
        int diffs = 0, ntok = 0;
        double us_full = 0.0, us_fast = 0.0;
        for (const TkCase& c : cs) {
            SampleParams p;
            p.temperature = c.t;
            p.top_p = c.tp;
            p.min_p = c.mp;
            p.top_k = c.k;
            p.seed = 7;
            Sampler sA(7), sB(7);
            TokenCounts cc;
            cc.add_all(ids);
            std::vector<float> lg;
            const float it = 1.0f / (p.temperature > 1e-5f ? p.temperature : 1.0f);
            for (int k = 0; k < 16; ++k) {
                float cv[2 * kHeadTopkOut];
                int ci[2 * kHeadTopkOut];
                int nc = 0;
                double mx = 0.0, su = 0.0;
                auto w0 = std::chrono::steady_clock::now();
                read_logits(E, lg);
                const int ta = sA.sample(lg, p, cc);
                auto w1 = std::chrono::steady_clock::now();
                read_topk64(E, it, cv, ci, nc, mx, su);
                const int tb = sB.sample_topk(cv, ci, nc, mx, su, p);
                auto w2 = std::chrono::steady_clock::now();
                us_full += (double)std::chrono::duration_cast<std::chrono::nanoseconds>(w1 - w0).count() / 1000.0;
                us_fast += (double)std::chrono::duration_cast<std::chrono::nanoseconds>(w2 - w1).count() / 1000.0;
                ntok++;
                if (ta != tb) diffs++;
                cc.add(ta);
                if (!run_token_graph(E, ta, (int)ids.size() + k, nullptr)) return 5;
            }
        }
        char b[220];
        std::snprintf(b, sizeof b,
                      "%d/%d tokens differ | full %.1f us/tok vs topk %.1f us/tok (%d B/card)",
                      diffs, ntok, us_full / (double)ntok, us_fast / (double)ntok,
                      (int)sizeof(TkPin));
        gate(diffs == 0, "§45.3 top-k sampling parity", b);
        bad += diffs != 0;
    }
    // ---- 4. multi-turn prefix reuse == fresh full prefill (bit-exact), both cases
    {
        const std::string suffix =
            "<|im_end|>\n<|im_start|>user\nAnd three secondary ones?<|im_end|>\n"
            "<|im_start|>assistant\n<think>\n\n</think>\n";
        const std::string suffix2 =
            "<|im_end|>\n<|im_start|>user\nWhat is 2 + 2?<|im_end|>\n"
            "<|im_start|>assistant\n<think>\n\n</think>\n";
        // greedy decode n tokens from the current logits, feeding every token but the last
        auto greedy_from = [&](const std::vector<int64_t>& ids, int n,
                               std::vector<int32_t>& out) -> bool {
            out.clear();
            const int base = (int)ids.size();
            for (int k = 0; k < n; ++k) {
                const int tok = pick_tok(E);
                out.push_back(tok);
                if (k + 1 >= n) break;
                if (!run_token_graph(E, tok, base + k, nullptr)) return false;
            }
            return true;
        };
        // full-prefill reference: reset, prefill everything, then decode
        auto ref_gen = [&](const std::vector<int64_t>& ids, int n, std::vector<int32_t>& out,
                           std::vector<float>* lg) -> bool {
            reset_state(E);
            if (!serve_prefill(E, ids, 0, (int)ids.size(), 0, nullptr)) return false;
            if (lg) read_logits(E, *lg);
            return greedy_from(ids, n, out);
        };
        auto top2 = [](const std::vector<float>& lg, int& i0, int& i1, float& v0, float& v1) {
            i0 = -1; i1 = -1; v0 = -1e30f; v1 = -1e30f;
            for (int i = 0; i < (int)lg.size(); ++i) {
                if (lg[i] > v0) { v1 = v0; i1 = i0; v0 = lg[i]; i0 = i; }
                else if (lg[i] > v1) { v1 = lg[i]; i1 = i; }
            }
        };
        // --- turn 1 (with the snapshot enabled so Case B has one)
        PrefixCache pc;
        GenReq r1;
        r1.ids = g_tok.encode(
            g_tok.format_chat({{"user", "Name three primary colours."}}, true, false), true);
        r1.max_tokens = 16;
        r1.sp.temperature = 0.0f;
        // 44.55: MTP's rollback pair always wins the VRAM; the prefix cache takes what is left.
        const bool mtp_owns = (g_spec > 0) && mtp::mtp_ready(g_mtp);
        // 44.57: only allocate MTP's rollback pair when MTP is actually live - the selftest used to
        // reserve 148 MiB/card of g_snap it never touched and then fail on headroom.
        bool ok_snap = serve_snap_ensure(E);
        if (mtp_owns) ok_snap = ok_snap && snap_ensure(E);
        g_cfg.snap_enabled = ok_snap;
        if (!g_cfg.snap_enabled) std::printf("  (snapshot disabled: no VRAM headroom)\n");
        GenResult g1;
        if (!serve_generate(E, pc, r1, g1, nullptr)) return 5;
        g_cfg.snap_enabled = false;   // turn 1's snapshot stays authoritative
        const std::vector<int64_t> live0 = pc.live;
        // --- Case A: exact live continuation
        {
            std::vector<int64_t> idsA = live0;
            const std::vector<int64_t> tail = g_tok.encode(suffix, true);
            idsA.insert(idsA.end(), tail.begin(), tail.end());
            PrefixCache pca;
            pca.live = live0;
            const int reused = serve_prepare(E, idsA, (int)idsA.size(), pca);
            std::vector<float> lgA;
            read_logits(E, lgA);
            std::vector<int32_t> a;
            if (!greedy_from(idsA, 16, a)) return 5;
            std::vector<int32_t> ref;
            std::vector<float> lgR;
            if (!ref_gen(idsA, 16, ref, &lgR)) return 5;
            int d = 0, first = -1;
            for (size_t i = 0; i < ref.size(); ++i)
                if (i >= a.size() || a[i] != ref[i]) { d++; if (first < 0) first = (int)i; }
            int r0, r1i, a0, a1i; float rv0, rv1, av0, av1;
            top2(lgR, r0, r1i, rv0, rv1);
            top2(lgA, a0, a1i, av0, av1);
            float mab = 0.f;
            for (size_t i = 0; i < lgA.size() && i < lgR.size(); ++i) mab = std::max(mab, std::fabs(lgA[i] - lgR[i]));
            std::printf("  reuseA: reused %d/%d, %d/16 diffs (first %d)\n", reused, (int)idsA.size(), d, first);
            std::printf("  reuseA logits: ref top %d(%.4f)/%d(%.4f) reuse top %d(%.4f)/%d(%.4f) maxabs %.6f\n",
                        r0, rv0, r1i, rv1, a0, av0, a1i, av1, mab);
            char b[256];
            std::snprintf(b, sizeof b, "reused %d/%d, %d/16 diffs, logits maxabs %.6g", reused,
                          (int)idsA.size(), d, mab);
            gate(d == 0 && reused == (int)live0.size(), "prefix reuse A (live continuation) == fresh prefill", b);
            bad += !(d == 0 && reused > 0);
        }
        // --- Case B: client rewrote the assistant turn -> snapshot restore
        {
            std::vector<int64_t> idsB = r1.ids;
            const std::vector<int64_t> tail = g_tok.encode(suffix2, true);
            idsB.insert(idsB.end(), tail.begin(), tail.end());
            PrefixCache pcb = pc;   // keeps turn 1's snapshot; live no longer matches
            const int reused = serve_prepare(E, idsB, (int)idsB.size(), pcb);
            std::vector<float> lgB;
            read_logits(E, lgB);
            std::vector<int32_t> a;
            if (!greedy_from(idsB, 16, a)) return 5;
            std::vector<int32_t> ref;
            std::vector<float> lgR;
            if (!ref_gen(idsB, 16, ref, &lgR)) return 5;
            int d = 0, first = -1;
            for (size_t i = 0; i < ref.size(); ++i)
                if (i >= a.size() || a[i] != ref[i]) { d++; if (first < 0) first = (int)i; }
            int r0, r1i, a0, a1i; float rv0, rv1, av0, av1;
            top2(lgR, r0, r1i, rv0, rv1);
            top2(lgB, a0, a1i, av0, av1);
            float mab = 0.f;
            for (size_t i = 0; i < lgB.size() && i < lgR.size(); ++i) mab = std::max(mab, std::fabs(lgB[i] - lgR[i]));
            std::printf("  reuseB: reused %d/%d, %d/16 diffs (first %d)\n", reused, (int)idsB.size(), d, first);
            std::printf("  reuseB logits: ref top %d(%.4f)/%d(%.4f) reuse top %d(%.4f)/%d(%.4f) maxabs %.6f\n",
                        r0, rv0, r1i, rv1, a0, av0, a1i, av1, mab);
            char b[256];
            std::snprintf(b, sizeof b, "reused %d/%d, %d/16 diffs, logits maxabs %.6g", reused,
                          (int)idsB.size(), d, mab);
            gate(d == 0 && reused == (int)r1.ids.size(), "prefix reuse B (snapshot restore) == fresh prefill", b);
            bad += !(d == 0 && reused > 0);
        }
        // --- Case D (§48.4b Tail-Replay): branched prompt after 64 shared tokens -> Case B-tail
        {
            TailReplayCache& tc = TailReplayCache::inst();
            const int saved_stride_raw = tc.stride_override_raw();
            tc.set_stride(32);
            struct StrideGuard {
                TailReplayCache& c;
                int saved;
                ~StrideGuard() { c.restore_stride_raw(saved); }
            } stride_guard{tc, saved_stride_raw};
            std::vector<int64_t> common;
            {
                const std::vector<int64_t> c1 = g_tok.encode(
                    "The quick brown fox jumps over the lazy dog, and then the patient teacher "
                    "reads a careful chapter about forests, rivers, mountains, and the long "
                    "history of coastal towns.", true);
                const std::vector<int64_t> c2 = g_tok.encode(
                    "Later the class discusses weather, ships, harbours, stone bridges, quiet "
                    "villages, winter markets, and the changing colours of the evening sky.",
                    true);
                common.insert(common.end(), c1.begin(), c1.end());
                common.insert(common.end(), c1.begin(), c1.end());
                common.insert(common.end(), c2.begin(), c2.end());
            }
            if (common.size() < 70) return 5;
            const std::vector<int64_t> branchA =
                g_tok.encode("Alpha question: describe the southern coastline and its small ports.",
                             false);
            const std::vector<int64_t> branchB =
                g_tok.encode("Beta question: explain why mountain rivers carry cold sediment.",
                             false);
            std::vector<int64_t> idsP1(common.begin(), common.begin() + 70);
            idsP1.insert(idsP1.end(), branchA.begin(), branchA.end());
            while (idsP1.size() < 96) idsP1.push_back(common[idsP1.size() % 70]);
            std::vector<int64_t> idsP2(common.begin(), common.begin() + 70);
            idsP2.insert(idsP2.end(), branchB.begin(), branchB.end());
            while (idsP2.size() < 94) idsP2.push_back(common[idsP2.size() % 70]);
            PrefixCache pcD;
            GenReq rD;
            rD.ids = idsP1;
            rD.max_tokens = 16;
            rD.sp.temperature = 0.0f;
            GenResult gD;
            reset_state(E);
            if (!serve_generate(E, pcD, rD, gD, nullptr)) return 5;
            const int shared = (int)lcp_len(idsP1, idsP2);
            PrefixCache pcD2 = pcD;
            const size_t hits0 = tc.stats.hits;
            const int reused = serve_prepare(E, idsP2, (int)idsP2.size(), pcD2);
            std::vector<float> lgD;
            read_logits(E, lgD);
            std::vector<int32_t> got;
            if (!greedy_from(idsP2, 16, got)) return 5;
            // Cold reference: disable Tail-Replay capture during the reference prefill so its
            // reused slots cannot interfere with any later check.
            const int save_stride_env = tc.stride_override_raw();
            tc.restore_stride_raw(0);
            reset_state(E);
            if (!serve_prefill(E, idsP2, 0, (int)idsP2.size(), 0, nullptr)) return 5;
            tc.restore_stride_raw(save_stride_env);
            (void)0;
            std::vector<float> lgR;
            read_logits(E, lgR);
            std::vector<int32_t> ref;
            if (!greedy_from(idsP2, 16, ref)) return 5;
            int d = 0, first = -1;
            for (size_t i = 0; i < ref.size(); ++i)
                if (i >= got.size() || got[i] != ref[i]) { d++; if (first < 0) first = (int)i; }
            float mab = 0.f;
            for (size_t i = 0; i < lgD.size() && i < lgR.size(); ++i)
                mab = std::max(mab, std::fabs(lgD[i] - lgR[i]));
            const size_t hits = tc.stats.hits - hits0;
            std::printf("  reuseTail: reused %d/%d, %d/16 diffs (first %d), maxabs %.6f (hits=%zu)\n",
                        reused, (int)idsP2.size(), d, first, mab, hits);
            char b[256];
            std::snprintf(b, sizeof b, "reused %d/%d, %d/16 diffs, logits maxabs %.6g, shared %d",
                          reused, (int)idsP2.size(), d, mab, shared);
            gate(reused == 64 && d == 0 && mab == 0.f, "prefix reuse D (Tail-Replay) == fresh prefill", b);
            bad += !(reused == 64 && d == 0 && mab == 0.f);
        }
    }
    g_adapt_every = adapt_saved;
    std::printf("serve selftest: %s (%d bad)\n", bad == 0 ? "PASS" : "FAIL", bad);
    return bad == 0 ? 0 : 5;
}

// ------------------------------------------------------------------ HTTP plumbing
struct HttpReq {
    std::string method, path, body;
    std::vector<std::pair<std::string, std::string>> headers;
    std::string hdr(const char* k) const {
        for (const auto& h : headers)
            if (strcasecmp(h.first.c_str(), k) == 0) return h.second;
        return std::string();
    }
};

static bool recv_all(int fd, char* buf, size_t n) {
    size_t got = 0;
    while (got < n) {
        const ssize_t r = ::recv(fd, buf + got, n - got, 0);
        if (r <= 0) return false;
        got += (size_t)r;
    }
    return true;
}

static bool read_request(int fd, HttpReq& req) {
    std::string buf;
    char tmp[4096];
    size_t header_end = std::string::npos;
    while (header_end == std::string::npos) {
        const ssize_t r = ::recv(fd, tmp, sizeof tmp, 0);
        if (r <= 0) return false;
        buf.append(tmp, (size_t)r);
        header_end = buf.find("\r\n\r\n");
        if (buf.size() > 1u << 20) return false;
    }
    const size_t head_len = header_end + 4;
    std::string head = buf.substr(0, header_end);
    size_t line_end = head.find("\r\n");
    const std::string first = head.substr(0, line_end == std::string::npos ? head.size() : line_end);
    {
        const size_t s1 = first.find(' ');
        const size_t s2 = first.find(' ', s1 + 1);
        if (s1 == std::string::npos || s2 == std::string::npos) return false;
        req.method = first.substr(0, s1);
        req.path = first.substr(s1 + 1, s2 - s1 - 1);
    }
    size_t at = (line_end == std::string::npos) ? head.size() : line_end + 2;
    while (at < head.size()) {
        size_t e = head.find("\r\n", at);
        if (e == std::string::npos) e = head.size();
        const std::string line = head.substr(at, e - at);
        at = e + 2;
        const size_t c = line.find(':');
        if (c == std::string::npos) continue;
        std::string v = line.substr(c + 1);
        while (!v.empty() && (v[0] == ' ' || v[0] == '\t')) v.erase(v.begin());
        while (!v.empty() && (v.back() == ' ' || v.back() == '\t')) v.pop_back();
        req.headers.emplace_back(line.substr(0, c), v);
    }
    size_t clen = 0;
    const std::string cl = req.hdr("Content-Length");
    if (!cl.empty()) clen = (size_t)std::strtoull(cl.c_str(), nullptr, 10);
    if (clen > (size_t)128 * 1024 * 1024) return false;
    req.body = buf.substr(head_len);
    if (req.body.size() < clen) {
        const size_t need = clen - req.body.size();
        std::string rest(need, '\0');
        if (!recv_all(fd, &rest[0], need)) return false;
        req.body += rest;
    } else if (req.body.size() > clen) {
        req.body.resize(clen);
    }
    // query string kept out of the routing key
    const size_t q = req.path.find('?');
    if (q != std::string::npos) req.path = req.path.substr(0, q);
    return true;
}

static bool send_all(int fd, const char* p, size_t n) {
    size_t off = 0;
    while (off < n) {
        const ssize_t w = ::send(fd, p + off, n - off, MSG_NOSIGNAL);
        if (w <= 0) return false;
        off += (size_t)w;
    }
    return true;
}

static bool send_json(int fd, int code, const std::string& body) {
    char head[256];
    const int n = std::snprintf(head, sizeof head,
                                "HTTP/1.1 %d %s\r\nContent-Type: application/json\r\n"
                                "Content-Length: %zu\r\nConnection: close\r\n"
                                "Access-Control-Allow-Origin: *\r\n"
                                "Access-Control-Allow-Headers: content-type, authorization\r\n"
                                "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n\r\n",
                                code, code == 200 ? "OK" : (code == 400 ? "Bad Request" : "Internal Server Error"),
                                body.size());
    return send_all(fd, head, (size_t)n) && send_all(fd, body.data(), body.size());
}

static bool send_text_plain(int fd, int code, const std::string& body) {
    char head[256];
    const int n = std::snprintf(head, sizeof head,
                                "HTTP/1.1 %d %s\r\nContent-Type: text/plain; version=0.0.4; charset=utf-8\r\n"
                                "Content-Length: %zu\r\nConnection: close\r\n"
                                "Access-Control-Allow-Origin: *\r\n\r\n",
                                code, code == 200 ? "OK" : "Internal Server Error",
                                body.size());
    return send_all(fd, head, (size_t)n) && send_all(fd, body.data(), body.size());
}

static bool send_sse_head(int fd) {
    static const char* h = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\n"
                           "Connection: close\r\nX-Accel-Buffering: no\r\n"
                           "Access-Control-Allow-Origin: *\r\n\r\n";
    return send_all(fd, h, std::strlen(h));
}

static bool sse_data(int fd, const std::string& payload) {
    const std::string s = "data: " + payload + "\n\n";
    return send_all(fd, s.data(), s.size());
}

// ------------------------------------------------------------------ request handling
static std::string content_of(const JValue* msg) {
    if (msg == nullptr) return std::string();
    const JValue* c = msg->find("content");
    if (c == nullptr) return std::string();
    if (c->kind == JValue::kStr) return c->str;
    if (c->kind == JValue::kArr) {
        std::string s;
        for (const JValue& part : c->arr) {
            const JValue* t = part.find("text");
            if (t != nullptr && t->kind == JValue::kStr) s += t->str;
            else if (part.kind == JValue::kStr) s += part.str;
        }
        return s;
    }
    return std::string();
}

static std::string now_id() {
    static std::atomic<unsigned long long> n{1};
    char b[64];
    std::snprintf(b, sizeof b, "cmpl-%llu-%llu", (unsigned long long)::getpid(), n++);
    return b;
}

struct ChatTurn {
    std::vector<Tokenizer::Msg> msgs;
    bool gen_prompt = true;
    bool thinking = false;
};

static bool parse_common(const JValue& root, GenReq& req, std::string& err) {
    if constexpr (gx::ActiveSpec::kFamily == gx::ModelFamily::kNemoChonk95B) {
        // NemoChonk official defaults (`temp=1.0, top_p=1.0, min_p=0.005`); Qwen4 untouched!
        req.sp.temperature = 1.0f;
        req.sp.top_p       = 1.0f;
        req.sp.min_p       = 0.005f;
    }
    if (const JValue* v = root.find("max_tokens")) req.max_tokens = (int)v->as_int(128);
    if (const JValue* v = root.find("max_completion_tokens")) req.max_tokens = (int)v->as_int(128);
    if (req.max_tokens < 1) req.max_tokens = 1;
    if (const JValue* v = root.find("temperature")) req.sp.temperature = (float)v->as_num(0.0);
    if (const JValue* v = root.find("top_p")) req.sp.top_p = (float)v->as_num(1.0);
    if (const JValue* v = root.find("top_k")) req.sp.top_k = (int)v->as_int(0);
    if (const JValue* v = root.find("min_p")) req.sp.min_p = (float)v->as_num(0.0);
    if (const JValue* v = root.find("presence_penalty")) req.sp.presence_penalty = (float)v->as_num(0.0);
    if (const JValue* v = root.find("frequency_penalty")) req.sp.frequency_penalty = (float)v->as_num(0.0);
    if (const JValue* v = root.find("repetition_penalty")) req.sp.repetition_penalty = (float)v->as_num(1.0);
    if (const JValue* v = root.find("seed")) req.sp.seed = v->as_int(-1);
    if (const JValue* v = root.find("stream")) req.stream = v->as_bool(false);
    if (const JValue* v = root.find("stop")) {
        if (v->kind == JValue::kStr) req.stop_strings.push_back(v->str);
        else if (v->kind == JValue::kArr)
            for (const JValue& s : v->arr)
                if (s.kind == JValue::kStr) req.stop_strings.push_back(s.str);
    }
    if (!configure_request_schema_masker(root, req.schema_masker, req.is_json_response_format, err)) {
        return false;
    }
    if (req.max_tokens > 32768) { err = "max_tokens too large"; return false; }
    return true;
}

static bool decode_image_url_part(const std::string& url,
                                  gx::vis::PreprocImage& out_img,
                                  std::string& err) {
    if (!g_vis_engine.is_loaded()) {
        err = "image_url provided but vision projector (--mmproj) is not loaded";
        return false;
    }
    ImageUrlKind kind = ImageUrlKind::kInvalid;
    std::string payload;
    if (!classify_image_url(url, kind, payload, err)) return false;

    gx::vis::DecodedImage dec;
    if (kind == ImageUrlKind::kDataBase64) {
        std::vector<uint8_t> raw;
        if (!gx::vis::base64_decode(payload, raw, err)) return false;
        if (!gx::vis::load_image_memory(raw.data(), raw.size(), dec, err)) return false;
    } else if (kind == ImageUrlKind::kLocalFile) {
        if (!gx::vis::load_image_file(payload, dec, err)) return false;
    } else {
        err = "unsupported image_url kind";
        return false;
    }
    return gx::vis::preprocess_image(dec, g_vis_engine.meta(),
                                     g_mmproj_min_pixels, g_mmproj_max_pixels,
                                     out_img, err);
}

static bool chat_tokens(const JValue& root, GenReq& req, std::string& err) {
    return expand_multimodal_prompt(
        g_tok, root, g_vis_engine.is_loaded(), decode_image_url_part,
        req.ids, req.vis_imgs, req.vis_spans, req.snap_skip_tail, req.enable_thinking, err,
        &req.sys_prefix_end);
}

static void handle_completion(Engine& E, PrefixCache& pc, int fd, const HttpReq& hr, bool chat) {
    JValue root;
    std::string err;
    if (!json_parse(hr.body, root, err)) {
        send_json(fd, 400, std::string("{\"error\":") + jstr("bad JSON: " + err) + "}");
        return;
    }
    GenReq req;
    if (!parse_common(root, req, err)) {
        send_json(fd, 400, std::string("{\"error\":") + jstr(err) + "}");
        return;
    }
    if (chat) {
        if (!chat_tokens(root, req, err)) {
            send_json(fd, 400, std::string("{\"error\":") +
                                   jstr(err.empty() ? std::string("messages[] is required") : err) +
                                   "}");
            return;
        }
    } else {
        const JValue* p = root.find("prompt");
        std::string text;
        if (p != nullptr && p->kind == JValue::kStr) text = p->str;
        else if (p != nullptr && p->kind == JValue::kArr) {
            for (const JValue& s : p->arr)
                if (s.kind == JValue::kStr) text += s.str;
        }
        req.ids = g_prompt_lru.encode(g_tok, text, true);
    }
    if (req.ids.empty()) {
        send_json(fd, 400, "{\"error\":\"empty prompt\"}");
        return;
    }
    if (!kv_fits_or_die(E, req.ids.size() + (size_t)req.max_tokens + 8, "serve request")) {
        send_json(fd, 400, "{\"error\":\"prompt+max_tokens exceeds the KV capacity (raise --max-context)\"}");
        return;
    }
    const std::string id = now_id();
    const std::string model = g_cfg.pack;
    GenResult res;
    if (req.stream) {
        if (!send_sse_head(fd)) return;
        auto t_start = std::chrono::steady_clock::now();
        bool first = true;
        OutParser sparser;                       // 44.53: split <think>/<tool_call> out of the stream
        std::vector<ParsedToolCall> s_tcs;
        // 44.54: one emitter for both the live deltas and the end-of-stream flush, so a trailing
        // partial-tag holdback or a final <tool_call> can never be dropped at EOS.
        auto emit_ev = [&](const OutEvent& ev) -> bool {
            for (const ParsedToolCall& tc : ev.tool_calls) s_tcs.push_back(tc);
            bool alive = true;
            if (!ev.reasoning.empty())
                alive = sse_data(fd, "{\"id\":" + jstr(id) +
                                         ",\"object\":\"chat.completion.chunk\",\"created\":0,\"model\":" +
                                         jstr(model) + ",\"choices\":[{\"index\":0,\"delta\":{\"reasoning_content\":" +
                                         jstr(ev.reasoning) + "},\"finish_reason\":null}]}");
            if (alive && !ev.content.empty())
                alive = sse_data(fd, "{\"id\":" + jstr(id) +
                                         ",\"object\":\"chat.completion.chunk\",\"created\":0,\"model\":" +
                                         jstr(model) + ",\"choices\":[{\"index\":0,\"delta\":{\"content\":" +
                                         jstr(ev.content) + "},\"finish_reason\":null}]}");
            if (alive && !ev.tool_calls.empty())
                alive = sse_data(fd, "{\"id\":" + jstr(id) +
                                         ",\"object\":\"chat.completion.chunk\",\"created\":0,\"model\":" +
                                         jstr(model) + ",\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":" +
                                         tool_calls_json(ev.tool_calls, true) + "},\"finish_reason\":null}]}");
            return alive;
        };
        DeltaFn on_delta = [&](const std::string& d) -> bool {
            (void)t_start;
            (void)first;
            if (!chat) {
                return sse_data(fd, "{\"id\":" + jstr(id) +
                                        ",\"object\":\"text_completion\",\"created\":0,\"model\":" +
                                        jstr(model) + ",\"choices\":[{\"index\":0,\"text\":" + jstr(d) +
                                        ",\"finish_reason\":null}]}");
            }
            return emit_ev(feed_chat_delta(sparser, d, req.is_json_response_format));
        };
        const bool ok = serve_generate(E, pc, req, res, on_delta);
        if (ok && chat) (void)emit_ev(flush_chat_parser(sparser, req.is_json_response_format));   // 44.54: never drop the EOS tail
        if (!ok) {
            sse_data(fd, "{\"error\":\"generation failed\"}");
        } else {
            char tb[320], sb[64];
            sb[0] = 0;
            if (res.spec_win > 0)
                std::snprintf(sb, sizeof sb, ",\"spec_acc_per_win\":%.2f",
                              (double)res.spec_acc / (double)res.spec_win);
            std::snprintf(tb, sizeof tb,
                          ",\"usage\":{\"prompt_tokens\":%d,\"completion_tokens\":%d,\"total_tokens\":%d,"
                          "\"prompt_tokens_cached\":%d},\"timings\":{\"prefill_ms\":%.3f,\"decode_ms\":%.3f,"
                          "\"tok_per_s\":%.3f%s}",
                          res.prompt_tokens, (int)res.ids.size(), res.prompt_tokens + (int)res.ids.size(),
                          res.reused, res.prefill_ms, res.decode_ms,
                          res.decode_ms > 0 ? (1000.0 * (double)res.ids.size() / res.decode_ms) : 0.0, sb);
            std::string fin;
            if (chat) {
                fin = "{\"id\":" + jstr(id) + ",\"object\":\"chat.completion.chunk\",\"created\":0,\"model\":" +
                      jstr(model) + ",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":" +
                      jstr(!s_tcs.empty() ? "tool_calls" : (res.finish == 0 ? "length" : "stop")) + "}]" +
                      tb + "}";
            } else {
                fin = "{\"id\":" + jstr(id) + ",\"object\":\"text_completion\",\"created\":0,\"model\":" +
                      jstr(model) + ",\"choices\":[{\"index\":0,\"text\":\"\",\"finish_reason\":" +
                      jstr(res.finish == 0 ? "length" : "stop") + "}]" +
                      tb + "}";
            }
            sse_data(fd, fin);
        }
        sse_data(fd, "[DONE]");
        return;
    }
    if (!serve_generate(E, pc, req, res, nullptr)) {
        send_json(fd, 500, "{\"error\":\"generation failed\"}");
        return;
    }
    char tb[320], sb[64];
    sb[0] = 0;
    if (res.spec_win > 0)
        std::snprintf(sb, sizeof sb, ",\"spec_acc_per_win\":%.2f",
                      (double)res.spec_acc / (double)res.spec_win);
    std::snprintf(tb, sizeof tb,
                  "\"usage\":{\"prompt_tokens\":%d,\"completion_tokens\":%d,\"total_tokens\":%d,"
                  "\"prompt_tokens_cached\":%d},\"timings\":{\"prefill_ms\":%.3f,\"decode_ms\":%.3f,"
                  "\"tok_per_s\":%.3f%s}",
                  res.prompt_tokens, (int)res.ids.size(), res.prompt_tokens + (int)res.ids.size(), res.reused,
                  res.prefill_ms, res.decode_ms,
                  res.decode_ms > 0 ? (1000.0 * (double)res.ids.size() / res.decode_ms) : 0.0, sb);
    std::string body;
    if (chat) {
        OutParser nparser;                       // 44.53: same split as the stream, one shot
        OutEvent ev = feed_chat_delta(nparser, res.text, req.is_json_response_format);
        const OutEvent tl = flush_chat_parser(nparser, req.is_json_response_format);
        ev.content += tl.content;
        ev.reasoning += tl.reasoning;
        for (const ParsedToolCall& tc : tl.tool_calls) ev.tool_calls.push_back(tc);
        std::string msg = "{\"role\":\"assistant\",\"content\":" +
                          (ev.content.empty() && !ev.tool_calls.empty() ? std::string("null")
                                                                       : jstr(ev.content));
        if (!ev.reasoning.empty()) msg += ",\"reasoning_content\":" + jstr(ev.reasoning);
        if (!ev.tool_calls.empty()) {
            msg += ",\"tool_calls\":[";
            for (size_t i = 0; i < ev.tool_calls.size(); ++i) {
                if (i) msg += ",";
                msg += "{\"id\":" + jstr(ev.tool_calls[i].id) + ",\"type\":\"function\",\"function\":{\"name\":" +
                       jstr(ev.tool_calls[i].name) + ",\"arguments\":" + jstr(ev.tool_calls[i].arguments) + "}}";
            }
            msg += "]";
        }
        msg += "}";
        body = "{\"id\":" + jstr(id) + ",\"object\":\"chat.completion\",\"created\":0,\"model\":" + jstr(model) +
               ",\"choices\":[{\"index\":0,\"message\":" + msg + ",\"finish_reason\":" +
               jstr(!ev.tool_calls.empty() ? "tool_calls" : (res.finish == 0 ? "length" : "stop")) + "}]," + tb + "}";
    } else {
        body = "{\"id\":" + jstr(id) + ",\"object\":\"text_completion\",\"created\":0,\"model\":" + jstr(model) +
               ",\"choices\":[{\"index\":0,\"text\":" + jstr(res.text) + ",\"finish_reason\":" +
               jstr(res.finish == 0 ? "length" : "stop") + "}]," + tb + "}";
    }
    send_json(fd, 200, body);
}

// ---------------------------------------------------------------- NVMe multi-session selftest (44.56)
// Proves the on-disk .gxkv format round-trips exactly: A <-> B session switching, a KV tier-straddling
// checkpoint, restart persistence, and reports real O_DIRECT save/load wall time.
static int serve_nvme_selftest(Engine& E, const std::string& cache_dir) {
    if (!g_gexec[0]) p2p_capture(E);
    const int adapt_saved = g_adapt_every;
    g_adapt_every = 0;
    int bad = 0;
    int checks = 0;

    std::string err;
    if (!gxnvme::kv_dir_is_safe(cache_dir, true, err)) {
        std::printf("!! kv nvme selftest: unsafe cache dir %s (%s)\n", cache_dir.c_str(), err.c_str());
        g_adapt_every = adapt_saved;
        return 2;
    }
    gxnvme::mkdir_p(cache_dir);
    g_nvme_store.dir = cache_dir;
    g_nvme_store.pack = "selftest";
    if (!g_nvme_store.init(cache_dir, 16, "selftest", true, gxnvme::kDefaultDiskBudgetBytes,
                           E.c[0].P.kv_i8, g_kv_ram_cache_bytes, gxnvme::kDefaultTtlDays)) {
        std::printf("!! kv nvme selftest: store init failed\n");
        g_adapt_every = adapt_saved;
        return 2;
    }
    // start from a clean slate in this directory
    g_nvme_on_reset_cb = []() { g_nvme_store.on_reset(); };
    g_nvme_store.purge_all();
    g_nvme_store.stats = gxnvme::StoreStats{};

    std::printf("kv nvme selftest: dir=%s kv_i8=%d kv_max=%d kv_res=%d slots=%d frame=%zu\n", cache_dir.c_str(),
                E.c[0].P.kv_i8, E.c[0].P.kv_max, E.c[0].P.kv_res, g_nvme_store.max_slots,
                g_nvme_store.fl.frame_bytes);

    // Greedy continuation from an explicit prefill window: prefill ids[from..upto) at pos0=from, then
    // emit `n` tokens; returns the ids and the logits seen before the first emitted token.
    auto continue_from = [&](const std::vector<int64_t>& ids, int from, int n, std::vector<int32_t>& out,
                             std::vector<float>* lg_first) -> bool {
        out.clear();
        if (from < (int)ids.size()) {
            if (!serve_prefill(E, ids, from, (int)ids.size(), from, nullptr)) return false;
        }
        std::vector<float> lg;
        int pos = (int)ids.size();
        for (int k = 0; k < n; ++k) {
            read_logits(E, lg);
            if (k == 0 && lg_first) *lg_first = lg;
            const int tok = pick_tok(E);
            out.push_back(tok);
            if (k + 1 < n) {
                if (!run_token_graph(E, tok, pos, nullptr)) return false;
                ++pos;
            }
        }
        return true;
    };
    auto maxabs = [](const std::vector<float>& a, const std::vector<float>& b) -> double {
        if (a.size() != b.size()) return 1e9;
        double m = 0.0;
        for (size_t i = 0; i < a.size(); ++i) m = std::max(m, (double)std::fabs(a[i] - b[i]));
        return m;
    };
    auto cmp_tokens = [](const std::vector<int32_t>& a, const std::vector<int32_t>& b) -> int {
        if (a.size() != b.size()) return 1000;
        int d = 0;
        for (size_t i = 0; i < a.size(); ++i) d += (a[i] != b[i]);
        return d;
    };

    // ---- 1. two-session bit-exact switch (A <-> B <-> A)
    {
        std::string pa = "Explain in detail how a database engine keeps a write-ahead log durable.";
        std::string pb = "Describe the water cycle on a planet with two moons and a thicker atmosphere.";
        for (int i = 0; i < 24; ++i) {
            pa += " Give one more engineering consideration about crash recovery and checkpointing.";
            pb += " Add one more observation about evaporation, condensation and precipitation.";
        }
        const std::string suffix =
            "<|im_end|>\n<|im_start|>user\nAnd what follows from that?<|im_end|>\n"
            "<|im_start|>assistant\n<think>\n\n</think>\n";
        std::vector<int64_t> a = g_tok.encode(pa, true), b2 = g_tok.encode(pb, true);
        std::vector<int64_t> sfx = g_tok.encode(suffix, false);
        if (a.size() < 128 || b2.size() < 128) {
            std::printf("!! kv nvme selftest: prompt too short (a=%zu b=%zu)\n", a.size(), b2.size());
            g_adapt_every = adapt_saved;
            return 2;
        }
        std::vector<int32_t> t1, na, nb, ra2, rb2;
        std::vector<float> lg_a1, lg_b1, lstub;
        // Turn 1 of both sessions (also the ground truth for their own turn-1 tokens).
        reset_state(E);
        if (!continue_from(a, 0, 16, na, &lg_a1)) return 5;
        for (int i = 0; i < 16; ++i) a.push_back((int64_t)na[(size_t)i]);
        reset_state(E);
        if (!continue_from(b2, 0, 16, nb, &lg_b1)) return 5;
        for (int i = 0; i < 16; ++i) b2.push_back((int64_t)nb[(size_t)i]);
        // The .gxkv page granularity is 8 tokens (kToksPerPage), so a saved prefix is aligned to it:
        // a non-aligned tail page is padded, which would perturb the last partial page's attention.
        a.resize((a.size() / 8) * 8);
        b2.resize((b2.size() / 8) * 8);
        // Reference turn 2 for each session, computed uninterrupted from scratch.
        std::vector<int64_t> a2 = a, b22 = b2;
        a2.insert(a2.end(), sfx.begin(), sfx.end());
        b22.insert(b22.end(), sfx.begin(), sfx.end());
        std::vector<float> lg_a2_ref, lg_b2_ref;
        // The reference uses the SAME prefill split as the restore arm (prefix, then suffix).
        reset_state(E);
        if (!serve_prefill(E, a2, 0, (int)a.size(), 0, nullptr)) return 5;
        if (!continue_from(a2, (int)a.size(), 16, ra2, &lg_a2_ref)) return 5;
        reset_state(E);
        if (!serve_prefill(E, b22, 0, (int)b2.size(), 0, nullptr)) return 5;
        if (!continue_from(b22, (int)b2.size(), 16, rb2, &lg_b2_ref)) return 5;
        // Now the switch: A saved, B saved, A restored, B restored.
        double ms_save = 0.0, ms_load = 0.0;
        uint64_t bytes = 0;
        reset_state(E);
        if (!continue_from(a, 0, 1, t1, &lstub)) return 5;   // materialise A (1 token emitted only)
        if (!g_nvme_store.save_session(E, a, &ms_save, &bytes)) return 6;
        const int sa = g_nvme_store.find_exact(a);
        reset_state(E);
        if (!continue_from(b2, 0, 1, t1, &lstub)) return 5;
        if (!g_nvme_store.save_session(E, b2, &ms_save, &bytes)) return 6;
        const int sb = g_nvme_store.find_exact(b2);
        if (sa < 0 || sb < 0) {
            std::printf("!! kv nvme selftest: save did not register slots (sa=%d sb=%d)\n", sa, sb);
            g_adapt_every = adapt_saved;
            return 6;
        }
        double ms_load_a = 0.0;
        if (!g_nvme_store.load_session(E, g_nvme_store.find_exact(a), &ms_load_a)) return 7;
        std::vector<int32_t> got_a;
        std::vector<float> lg_got;
        if (!continue_from(a2, (int)a.size(), 16, got_a, &lg_got)) return 5;
        int da = cmp_tokens(got_a, ra2);
        const double la = maxabs(lg_got, lg_a2_ref);
        char buf[200];
        std::snprintf(buf, sizeof buf, "A restore: tokens %d/16 diffs, logits maxabs %.6f", da, la);
        std::printf("kv nvme selftest: %s\n", buf);
        bad += (da != 0) + (la != 0.0);
        checks += 2;
        std::vector<int32_t> got_b;
        if (!g_nvme_store.load_session(E, g_nvme_store.find_exact(b2), &ms_load)) return 7;
        if (!continue_from(b22, (int)b2.size(), 16, got_b, &lg_got)) return 5;
        int db = cmp_tokens(got_b, rb2);
        const double lb = maxabs(lg_got, lg_b2_ref);
        std::snprintf(buf, sizeof buf, "B restore: tokens %d/16 diffs, logits maxabs %.6f", db, lb);
        std::printf("kv nvme selftest: %s\n", buf);
        bad += (db != 0) + (lb != 0.0);
        checks += 2;
        std::snprintf(buf, sizeof buf, "save %.1f ms (%.2f MB), load %.1f ms", ms_save,
                      (double)bytes / 1e6, ms_load_a);
        std::printf("kv nvme selftest: %s\n", buf);

        // ---- 2. restart persistence: a brand new store over the same directory
        {
            g_nvme_store.flush_sync();
            gxnvme::SessionStore fresh;
            if (!fresh.init(cache_dir, 8, "selftest", true, gxnvme::kDefaultDiskBudgetBytes,
                            E.c[0].P.kv_i8, 0, gxnvme::kDefaultTtlDays)) {
                std::printf("kv nvme selftest: restart store init FAILED\n");
                bad++;
            } else {
                const int s2a = fresh.find_exact(a);
                double ms2 = 0.0;
                int d2 = 1000;
                if (s2a >= 0 && fresh.load_session(E, s2a, &ms2)) {
                    std::vector<int32_t> got2;
                    std::vector<float> lg2;
                    if (!continue_from(a2, (int)a.size(), 16, got2, &lg2)) return 5;
                    d2 = cmp_tokens(got2, ra2);
                    const double l2 = maxabs(lg2, lg_a2_ref);
                    bad += (d2 != 0) + (l2 != 0.0);
                    checks += 2;
                    std::snprintf(buf, sizeof buf,
                                  "restart: scanned %zu slots, restored A in %.1f ms -> %d/16 diffs, maxabs %.6f",
                                  fresh.slots.size(), ms2, d2, l2);
                } else {
                    std::snprintf(buf, sizeof buf, "restart: A not found after scan_existing (%zu slots)",
                                  fresh.slots.size());
                    bad++;
                }
                std::printf("kv nvme selftest: %s\n", buf);
            }
        }

        // ---- 3. tier-straddling checkpoint (VRAM cells 0..kv_res-1 plus mapped host beyond)
        {
            std::vector<int64_t> longp = g_tok.encode(pa, true);
            while ((int)longp.size() < 2600) {
                std::vector<int64_t> more = g_tok.encode(" One further paragraph about durability.", false);
                longp.insert(longp.end(), more.begin(), more.end());
            }
            longp.resize(2592);   // 8-token page multiple
            std::vector<int64_t> longp2 = longp;
            longp2.insert(longp2.end(), sfx.begin(), sfx.end());
            std::vector<int32_t> rref;
            std::vector<float> lref;
            // same split as the restore arm: prefill the prefix, then the suffix
            reset_state(E);
            if (!serve_prefill(E, longp2, 0, (int)longp.size(), 0, nullptr)) return 5;
            if (!continue_from(longp2, (int)longp.size(), 16, rref, &lref)) return 5;
            double msS = 0.0, msL = 0.0;
            reset_state(E);
            if (!continue_from(longp, 0, 1, t1, &lstub)) return 5;
            if (!g_nvme_store.save_session(E, longp, &msS, &bytes)) return 6;
            reset_state(E);
            const int sl = g_nvme_store.find_exact(longp);
            if (sl < 0 || !g_nvme_store.load_session(E, sl, &msL)) return 7;
            std::vector<int32_t> got;
            std::vector<float> lg3;
            if (!continue_from(longp2, (int)longp.size(), 16, got, &lg3)) return 5;
            const int d3 = cmp_tokens(got, rref);
            const double l3 = maxabs(lg3, lref);
            bad += (d3 != 0) + (l3 != 0.0);
            checks += 2;
            std::snprintf(buf, sizeof buf,
                          "tier straddle (kv_res %d, 2600 tok): %d/16 diffs, maxabs %.6f, save %.1f ms load %.1f ms",
                          E.c[0].P.kv_res, d3, l3, msS, msL);
            std::printf("kv nvme selftest: %s\n", buf);
        }

        // ---- 3b. append-only extension + branched edit safety (§49.4 NV-1/NV-2)
        {
            const size_t split = (a.size() >= 128) ? ((a.size() - 64) / 8) * 8 : 64;
            std::vector<int64_t> a_base(a.begin(), a.begin() + (ptrdiff_t)split);
            std::vector<int64_t> a_b1 = a_base;
            std::vector<int64_t> b1_toks = g_tok.encode(
                " First branch covering write-ahead logging, sequential IO, and checksum verification.",
                false);
            while (a_b1.size() < split + 64) a_b1.insert(a_b1.end(), b1_toks.begin(), b1_toks.end());
            a_b1.resize(split + 64);
            std::vector<int64_t> a_b2 = a_base;
            std::vector<int64_t> br_toks = g_tok.encode(
                " Completely different branch about orbital mechanics, tidal locking, and lunar eclipses.",
                false);
            while (a_b2.size() < split + 64) a_b2.insert(a_b2.end(), br_toks.begin(), br_toks.end());
            a_b2.resize(split + 64);

            std::vector<int64_t> a_b1_ext = a_b1;
            std::vector<int64_t> ext_toks = g_tok.encode(
                " Adding extra tokens about durability, append-only page logs, crash recovery, and safe branching.",
                false);
            while (a_b1_ext.size() < a_b1.size() + 64)
                a_b1_ext.insert(a_b1_ext.end(), ext_toks.begin(), ext_toks.end());
            a_b1_ext.resize(a_b1.size() + 64);

            auto make_with_sfx = [&](const std::vector<int64_t>& v) {
                std::vector<int64_t> r = v;
                r.insert(r.end(), sfx.begin(), sfx.end());
                return r;
            };
            std::vector<int64_t> base_q = make_with_sfx(a_base);
            std::vector<int64_t> b1_q = make_with_sfx(a_b1);
            std::vector<int64_t> b2_q = make_with_sfx(a_b2);
            std::vector<int64_t> ext_q = make_with_sfx(a_b1_ext);

            std::vector<int32_t> r_base, r_b1, r_b2, r_ext;
            std::vector<float> l_base, l_b1, l_b2, l_ext;

            reset_state(E);
            if (!serve_prefill(E, base_q, 0, (int)a_base.size(), 0, nullptr)) return 5;
            if (!continue_from(base_q, (int)a_base.size(), 16, r_base, &l_base)) return 5;

            reset_state(E);
            if (!serve_prefill(E, b1_q, 0, (int)a_base.size(), 0, nullptr)) return 5;
            if (!serve_prefill(E, b1_q, (int)a_base.size(), (int)a_b1.size(), (int)a_base.size(), nullptr)) return 5;
            if (!continue_from(b1_q, (int)a_b1.size(), 16, r_b1, &l_b1)) return 5;

            reset_state(E);
            if (!serve_prefill(E, b2_q, 0, (int)a_base.size(), 0, nullptr)) return 5;
            if (!serve_prefill(E, b2_q, (int)a_base.size(), (int)a_b2.size(), (int)a_base.size(), nullptr)) return 5;
            if (!continue_from(b2_q, (int)a_b2.size(), 16, r_b2, &l_b2)) return 5;

            reset_state(E);
            if (!serve_prefill(E, ext_q, 0, (int)a_base.size(), 0, nullptr)) return 5;
            if (!serve_prefill(E, ext_q, (int)a_base.size(), (int)a_b1.size(), (int)a_base.size(), nullptr)) return 5;
            if (!serve_prefill(E, ext_q, (int)a_b1.size(), (int)a_b1_ext.size(), (int)a_b1.size(), nullptr)) return 5;
            if (!continue_from(ext_q, (int)a_b1_ext.size(), 16, r_ext, &l_ext)) return 5;

            reset_state(E);
            if (!serve_prefill(E, a_base, 0, (int)a_base.size(), 0, nullptr)) return 5;
            if (!g_nvme_store.save_session(E, a_base, &ms_save, &bytes)) return 6;
            const int s_base0 = g_nvme_store.find_exact(a_base);
            if (s_base0 < 0) return 6;

            const uint64_t r0 = g_nvme_store.stats.pages_reused;
            if (!g_nvme_store.load_session(E, s_base0)) return 7;
            if (!serve_prefill(E, a_b1, (int)a_base.size(), (int)a_b1.size(), (int)a_base.size(), nullptr)) return 5;
            if (!g_nvme_store.save_session(E, a_b1, &ms_save, &bytes)) return 6;
            const uint64_t b1_kvdat = g_nvme_store.stats.last_kvdat_bytes;
            const uint64_t b1_reused = g_nvme_store.stats.pages_reused - r0;

            const uint64_t r1 = g_nvme_store.stats.pages_reused;
            if (!g_nvme_store.load_session(E, g_nvme_store.find_exact(a_base))) return 7;
            if (!serve_prefill(E, a_b2, (int)a_base.size(), (int)a_b2.size(), (int)a_base.size(), nullptr)) return 5;
            if (!g_nvme_store.save_session(E, a_b2, &ms_save, &bytes)) return 6;
            const uint64_t b2_kvdat = g_nvme_store.stats.last_kvdat_bytes;
            const uint64_t b2_reused = g_nvme_store.stats.pages_reused - r1;

            const uint64_t r2 = g_nvme_store.stats.pages_reused;
            if (!g_nvme_store.load_session(E, g_nvme_store.find_exact(a_b1))) return 7;
            if (!serve_prefill(E, a_b1_ext, (int)a_b1.size(), (int)a_b1_ext.size(), (int)a_b1.size(), nullptr)) return 5;
            if (!g_nvme_store.save_session(E, a_b1_ext, &ms_save, &bytes)) return 6;
            const uint64_t ext_kvdat = g_nvme_store.stats.last_kvdat_bytes;
            const uint64_t ext_reused = g_nvme_store.stats.pages_reused - r2;

            const int sb0 = g_nvme_store.find_exact(a_base);
            const int sb1 = g_nvme_store.find_exact(a_b1);
            const int sb2 = g_nvme_store.find_exact(a_b2);
            const int sext = g_nvme_store.find_exact(a_b1_ext);
            if (sb0 < 0 || sb1 < 0 || sb2 < 0 || sext < 0) return 6;
            std::vector<int32_t> g0, g1, g2, g3;
            std::vector<float> f0, f1, f2, f3;
            if (!g_nvme_store.load_session(E, sb0) || !continue_from(base_q, (int)a_base.size(), 16, g0, &f0)) return 7;
            if (!g_nvme_store.load_session(E, sb1) || !continue_from(b1_q, (int)a_b1.size(), 16, g1, &f1)) return 7;
            if (!g_nvme_store.load_session(E, sb2) || !continue_from(b2_q, (int)a_b2.size(), 16, g2, &f2)) return 7;
            if (!g_nvme_store.load_session(E, sext) || !continue_from(ext_q, (int)a_b1_ext.size(), 16, g3, &f3)) return 7;

            const int d0 = cmp_tokens(g0, r_base), d1 = cmp_tokens(g1, r_b1), d2 = cmp_tokens(g2, r_b2), d3 = cmp_tokens(g3, r_ext);
            const double m0 = maxabs(f0, l_base), m1 = maxabs(f1, l_b1), m2 = maxabs(f2, l_b2), m3 = maxabs(f3, l_ext);
            const uint64_t want8 = 8ULL * (uint64_t)g_nvme_store.fl.frame_bytes;
            const bool delta_ok = (b1_kvdat == want8) && (b2_kvdat == want8) && (ext_kvdat == want8) &&
                                  (b1_reused == split / 8) && (b2_reused == split / 8) && (ext_reused == a_b1.size() / 8);
            bad += (!delta_ok) + (d0 != 0) + (d1 != 0) + (d2 != 0) + (d3 != 0) +
                   (m0 != 0.0) + (m1 != 0.0) + (m2 != 0.0) + (m3 != 0.0);
            checks += 9;
            std::printf("kv nvme selftest: delta+branch: b1=%llu b2=%llu ext=%llu (want %llu, reused %llu/%llu/%llu pg) "
                        "| diffs %d/%d/%d/%d maxabs %.6f/%.6f/%.6f/%.6f\n",
                        (unsigned long long)b1_kvdat, (unsigned long long)b2_kvdat, (unsigned long long)ext_kvdat,
                        (unsigned long long)want8, (unsigned long long)b1_reused, (unsigned long long)b2_reused,
                        (unsigned long long)ext_reused, d0, d1, d2, d3, m0, m1, m2, m3);
        }

        // ---- 4. checkpoint timing at 4K and 32K context
        {
            for (int want : {4096, 32768}) {
                if (want > E.c[0].P.kv_max) {
                    std::printf("kv nvme selftest: skip %d-token timing (kv_max %d)\n", want, E.c[0].P.kv_max);
                    continue;
                }
                std::vector<int64_t> big = g_tok.encode(pa, true);
                while ((int)big.size() < want) {
                    std::vector<int64_t> more = g_tok.encode(" Padding sentence for the long checkpoint.", false);
                    big.insert(big.end(), more.begin(), more.end());
                }
                big.resize((size_t)want);
                reset_state(E);
                std::vector<float> stub;
                if (!serve_prefill(E, big, 0, want, 0, nullptr)) {
                    std::printf("kv nvme selftest: %d-token prefill failed\n", want);
                    bad++;
                    continue;
                }
                double msS = 0.0, msLL = 0.0;
                uint64_t nb = 0;
                if (!g_nvme_store.save_session(E, big, &msS, &nb)) {
                    std::printf("kv nvme selftest: %d-token save failed\n", want);
                    bad++;
                    continue;
                }
                const int sl = g_nvme_store.find_exact(big);
                if (sl < 0 || !g_nvme_store.load_session(E, sl, &msLL)) {
                    std::printf("kv nvme selftest: %d-token load failed\n", want);
                    bad++;
                    continue;
                }
                std::printf("kv nvme selftest: %5d tok checkpoint %.1f MB | save %8.1f ms (%5.2f GB/s) | load %8.1f ms (%5.2f GB/s)\n",
                            want, (double)nb / 1e6, msS,
                            (msS > 0.0 && nb > 0) ? ((double)nb / 1e9) / (msS / 1000.0) : 0.0, msLL,
                            (msLL > 0.0 && nb > 0) ? ((double)nb / 1e9) / (msLL / 1000.0) : 0.0);
            }
        }

        // ---- 5. §52.2 In-RAM hot LRU + async disk + RAM eviction fallback + ephemeral RAM-only
        {
            // Build a non-8-aligned session (ntok % 8 == 3) to verify arbitrary token count parity.
            std::vector<int64_t> a_odd = a;
            if (sfx.size() >= 3) {
                a_odd.push_back(sfx[0]);
                a_odd.push_back(sfx[1]);
                a_odd.push_back(sfx[2]);
            }
            std::vector<int64_t> a_odd2 = a_odd;
            a_odd2.insert(a_odd2.end(), sfx.begin(), sfx.end());
            std::vector<int32_t> r_odd;
            std::vector<float> l_odd;
            reset_state(E);
            if (!serve_prefill(E, a_odd2, 0, (int)a_odd.size(), 0, nullptr)) return 5;
            if (!continue_from(a_odd2, (int)a_odd.size(), 16, r_odd, &l_odd)) return 5;

            const std::string ram_dir = cache_dir + "_ram";
            // 5a: Hybrid RAM-hot + async disk (512 MiB budget fits both a_odd and b2 comfortably)
            {
                gxnvme::SessionStore hs;
                if (!hs.init(ram_dir, 8, "selftest", true, gxnvme::kDefaultDiskBudgetBytes,
                             E.c[0].P.kv_i8, 512ULL << 20, gxnvme::kDefaultTtlDays)) {
                    std::printf("kv nvme selftest: hybrid RAM+async init FAILED\n");
                    bad++;
                } else {
                    hs.purge_all();
                    double ms_sa = 0, ms_sb = 0, ms_la = 0, ms_lb = 0;
                    reset_state(E);
                    if (!serve_prefill(E, a_odd, 0, (int)a_odd.size(), 0, nullptr)) return 5;
                    if (!hs.save_session(E, a_odd, &ms_sa)) { bad++; }
                    reset_state(E);
                    if (!serve_prefill(E, b2, 0, (int)b2.size(), 0, nullptr)) return 5;
                    if (!hs.save_session(E, b2, &ms_sb)) { bad++; }

                    const uint64_t dr0 = hs.stats.disk_reads;
                    std::vector<int32_t> ga, gb;
                    std::vector<float> lga, lgb;
                    const bool ok_a = hs.load_session(E, hs.find_exact(a_odd), &ms_la) &&
                                      continue_from(a_odd2, (int)a_odd.size(), 16, ga, &lga);
                    const bool ok_b = hs.load_session(E, hs.find_exact(b2), &ms_lb) &&
                                      continue_from(b22, (int)b2.size(), 16, gb, &lgb);
                    hs.flush_sync();
                    const int da5 = ok_a ? cmp_tokens(ga, r_odd) : 1000;
                    const double la5 = ok_a ? maxabs(lga, l_odd) : 1e9;
                    const int db5 = ok_b ? cmp_tokens(gb, rb2) : 1000;
                    const double lb5 = ok_b ? maxabs(lgb, lg_b2_ref) : 1e9;
                    const bool ram_ok = (hs.stats.ram_hits == 2) && (hs.stats.disk_reads == dr0) &&
                                        (hs.io_error() == 0) && (hs.async_flushed_jobs() >= 2);
                    bad += (!ram_ok) + (da5 != 0) + (la5 != 0.0) + (db5 != 0) + (lb5 != 0.0);
                    checks += 5;
                    std::printf("kv nvme selftest: hybrid RAM+async (odd=%zu): diffs %d/%d maxabs %.6f/%.6f "
                                "| ram_hits=%llu disk_reads=%llu flushed=%llu io_err=%u | load %.1f/%.1f ms\n",
                                a_odd.size(), da5, db5, la5, lb5,
                                (unsigned long long)hs.stats.ram_hits,
                                (unsigned long long)hs.stats.disk_reads,
                                (unsigned long long)hs.async_flushed_jobs(), hs.io_error(),
                                ms_la, ms_lb);

                    // 5a-evict: Tight RAM budget forces a_odd demotion to disk after flush_sync, then disk fallback.
                    int prot = hs.find_exact(b2);
                    uint64_t b2_bytes = 0;
                    if (prot >= 0) {
                        const auto& bs = hs.slots[(size_t)prot];
                        if (bs.ram_state) b2_bytes += bs.ram_state->bytes;
                        auto rit = hs.ram_lineages.find(bs.lineage_id);
                        if (rit != hs.ram_lineages.end()) b2_bytes += rit->second.bytes;
                    }
                    const uint64_t one_sess_b =
                        (b2_bytes > 0 && b2_bytes + (4ULL << 20) < hs.ram_used_bytes)
                            ? (b2_bytes + (4ULL << 20))
                            : (hs.ram_used_bytes / 2ULL + (4ULL << 20));
                    hs.ram_budget_bytes = one_sess_b;
                    hs.enforce_ram_budget(prot);
                    double ms_cold = 0.0;
                    std::vector<int32_t> gc;
                    std::vector<float> lgc;
                    const uint64_t dr_before = hs.stats.disk_reads;
                    const bool ok_cold = hs.load_session(E, hs.find_exact(a_odd), &ms_cold) &&
                                         continue_from(a_odd2, (int)a_odd.size(), 16, gc, &lgc);
                    const int dc5 = ok_cold ? cmp_tokens(gc, r_odd) : 1000;
                    const double lc5 = ok_cold ? maxabs(lgc, l_odd) : 1e9;
                    const bool ev_ok = (hs.stats.ram_evictions >= 1) &&
                                       (hs.stats.disk_reads > dr_before) && (hs.io_error() == 0);
                    bad += (!ev_ok) + (dc5 != 0) + (lc5 != 0.0);
                    checks += 3;
                    std::printf("kv nvme selftest: RAM-evict->NVMe-cold: diffs %d maxabs %.6f "
                                "| evictions=%llu disk_reads=%llu cold_load=%.1f ms\n",
                                dc5, lc5, (unsigned long long)hs.stats.ram_evictions,
                                (unsigned long long)hs.stats.disk_reads, ms_cold);
                    hs.purge_all();
                    hs.shutdown();
                    ::rmdir(ram_dir.c_str());
                }
            }

            // 5b: Ephemeral RAM-only mode (dir="", 0 B SSD wear)
            {
                gxnvme::SessionStore rs;
                if (!rs.init("", 8, "selftest", true, 0, E.c[0].P.kv_i8, 512ULL << 20, 0)) {
                    std::printf("kv nvme selftest: ephemeral RAM-only init FAILED\n");
                    bad++;
                } else {
                    double ms_ra = 0.0, ms_rb = 0.0;
                    reset_state(E);
                    if (!serve_prefill(E, a_odd, 0, (int)a_odd.size(), 0, nullptr)) return 5;
                    if (!rs.save_session(E, a_odd)) { bad++; }
                    reset_state(E);
                    if (!serve_prefill(E, b2, 0, (int)b2.size(), 0, nullptr)) return 5;
                    if (!rs.save_session(E, b2)) { bad++; }

                    std::vector<int32_t> ga, gb;
                    std::vector<float> lga, lgb;
                    const bool ok_a = rs.load_session(E, rs.find_exact(a_odd), &ms_ra) &&
                                      continue_from(a_odd2, (int)a_odd.size(), 16, ga, &lga);
                    const bool ok_b = rs.load_session(E, rs.find_exact(b2), &ms_rb) &&
                                      continue_from(b22, (int)b2.size(), 16, gb, &lgb);
                    const int da = ok_a ? cmp_tokens(ga, r_odd) : 1000;
                    const double la = ok_a ? maxabs(lga, l_odd) : 1e9;
                    const int db = ok_b ? cmp_tokens(gb, rb2) : 1000;
                    const double lb = ok_b ? maxabs(lgb, lg_b2_ref) : 1e9;
                    const bool eph_ok = (rs.stats.ram_hits == 2) && (rs.stats.disk_reads == 0) &&
                                        (rs.stats.kvdat_bytes_written == 0);
                    bad += (!eph_ok) + (da != 0) + (la != 0.0) + (db != 0) + (lb != 0.0);
                    checks += 5;
                    std::printf("kv nvme selftest: ephemeral RAM-only: diffs %d/%d maxabs %.6f/%.6f "
                                "| ram_hits=%llu disk_reads=%llu kvdat_B=%llu | load %.1f/%.1f ms\n",
                                da, db, la, lb, (unsigned long long)rs.stats.ram_hits,
                                (unsigned long long)rs.stats.disk_reads,
                                (unsigned long long)rs.stats.kvdat_bytes_written, ms_ra, ms_rb);
                    rs.shutdown();
                }
            }

            // 5c: Paged-engine spilled <-> unspilled restore check (when --kv-dram-only / --kv-nvme-tier active)
            if (E.c[0].P.kv_pager.ring != nullptr) {
                const int vcap = E.c[0].P.kv_pager.vram_pages * gxt3::kPageToks;
                const int sp_tok = vcap + 131;  // Spilled AND non-8-aligned!
                if (E.c[0].P.kv_max >= sp_tok + (int)sfx.size() + 32) {
                    std::vector<int64_t> sp_ids = g_tok.encode(pa, true);
                    while ((int)sp_ids.size() < sp_tok) {
                        std::vector<int64_t> more =
                            g_tok.encode(" Additional paged overflow paragraph for hybrid verification.", false);
                        sp_ids.insert(sp_ids.end(), more.begin(), more.end());
                    }
                    sp_ids.resize((size_t)sp_tok);
                    std::vector<int64_t> sp_q = sp_ids;
                    sp_q.insert(sp_q.end(), sfx.begin(), sfx.end());
                    std::vector<int32_t> sp_ref, sp_got, b_got;
                    std::vector<float> sp_lref, sp_lgot, b_lgot;
                    reset_state(E);
                    if (!serve_prefill(E, sp_q, 0, sp_tok, 0, nullptr)) return 5;
                    if (!continue_from(sp_q, sp_tok, 16, sp_ref, &sp_lref)) return 5;

                    if (g_nvme_store.find_exact(b2) < 0) {
                        reset_state(E);
                        if (!serve_prefill(E, b2, 0, (int)b2.size(), 0, nullptr)) return 5;
                        if (!g_nvme_store.save_session(E, b2)) return 6;
                    }
                    reset_state(E);
                    if (!serve_prefill(E, sp_ids, 0, sp_tok, 0, nullptr)) return 5;
                    double ms_sp_s = 0, ms_sp_l = 0, ms_un_l = 0;
                    const bool ok_sv = g_nvme_store.save_session(E, sp_ids, &ms_sp_s);
                    // Switch to short unspilled session B -> verify identity fast path restored!
                    const int s_b = g_nvme_store.find_exact(b2);
                    const bool ok_un = ok_sv && (s_b >= 0) && g_nvme_store.load_session(E, s_b, &ms_un_l);
                    const bool id_restored = ok_un && kv_pager_can_identity(0);
                    const bool ok_un_gen = ok_un && continue_from(b22, (int)b2.size(), 16, b_got, &b_lgot);
                    // Switch back to spilled session -> verify DIFF=0 & maxabs=0!
                    const int s_sp = g_nvme_store.find_exact(sp_ids);
                    const bool ok_sp = ok_un_gen && (s_sp >= 0) && g_nvme_store.load_session(E, s_sp, &ms_sp_l) &&
                                       continue_from(sp_q, sp_tok, 16, sp_got, &sp_lgot);
                    const int d_sp = ok_sp ? cmp_tokens(sp_got, sp_ref) : 1000;
                    const double l_sp = ok_sp ? maxabs(sp_lgot, sp_lref) : 1e9;
                    const int d_un = ok_un_gen ? cmp_tokens(b_got, rb2) : 1000;
                    const double l_un = ok_un_gen ? maxabs(b_lgot, lg_b2_ref) : 1e9;
                    bad += (!id_restored) + (d_sp != 0) + (l_sp != 0.0) + (d_un != 0) + (l_un != 0.0);
                    checks += 5;
                    std::printf("kv nvme selftest: paged spilled(%d>vcap=%d)<->unspilled: "
                                "id_restored=%d sp_diff=%d maxabs=%.6f un_diff=%d maxabs=%.6f "
                                "| save %.1f ms load_sp %.1f ms load_un %.1f ms\n",
                                sp_tok, vcap, (int)id_restored, d_sp, l_sp, d_un, l_un,
                                ms_sp_s, ms_sp_l, ms_un_l);
                }
            }

            // ---- 6. Stage 6 Wave 6.5: Configurable NVMe KV auto-pruning gate
            // Verifies: (6A) budget=0 & ttl=0 disables auto-pruning completely;
            //           (6B) startup lazy TTL sweep unlinks >30d inactive session & preserves unrelated files;
            //           (6C) tight disk budget evicts oldest inactive session while sparing active (in_use)
            //                session with DIFF==0 / maxabs 0.000000 restore;
            //           (6D) pre-save lazy prune_inactive() evicts released inactive session on next save.
            {
                const std::string prune_dir = cache_dir + "_autoprune";
                const std::string bystander = prune_dir + "/user_notes.txt";
                const std::string bystander_tmp = prune_dir + "/notes.tmp";
                auto fexists = [](const std::string& p) -> bool {
                    struct stat st{};
                    return ::stat(p.c_str(), &st) == 0;
                };
                auto set_mtime = [](const std::string& p, int64_t sec) -> bool {
                    struct timespec ts[2];
                    ts[0].tv_sec = (time_t)sec;
                    ts[0].tv_nsec = 0;
                    ts[1].tv_sec = (time_t)sec;
                    ts[1].tv_nsec = 0;
                    return ::utimensat(AT_FDCWD, p.c_str(), ts, 0) == 0;
                };

                gxnvme::SessionStore ps0;
                if (!ps0.init(prune_dir, 16, "selftest", true, 0ULL, E.c[0].P.kv_i8, 0ULL, 0)) {
                    std::printf("kv nvme selftest: autoprune seed init FAILED\n");
                    bad++;
                    checks++;
                } else {
                    ps0.purge_all();
                    bool seed_ok = true;
                    reset_state(E);
                    ps0.on_reset();
                    seed_ok = seed_ok && serve_prefill(E, a, 0, (int)a.size(), 0, nullptr) &&
                              ps0.save_session(E, a);
                    reset_state(E);
                    ps0.on_reset();
                    seed_ok = seed_ok && serve_prefill(E, b2, 0, (int)b2.size(), 0, nullptr) &&
                              ps0.save_session(E, b2);
                    reset_state(E);
                    ps0.on_reset();
                    seed_ok = seed_ok && serve_prefill(E, a_odd, 0, (int)a_odd.size(), 0, nullptr) &&
                              ps0.save_session(E, a_odd);

                    const int i_exp = ps0.find_exact(a);
                    const int i_old = ps0.find_exact(b2);
                    const int i_act = ps0.find_exact(a_odd);
                    std::string p_exp_gx, p_exp_kd, p_old_gx, p_old_kd, p_act_gx, p_act_kd;
                    if (seed_ok && i_exp >= 0 && i_old >= 0 && i_act >= 0) {
                        p_exp_gx = ps0.slots[(size_t)i_exp].path;
                        p_exp_kd = ps0.kvdat_path(ps0.slots[(size_t)i_exp].lineage_id);
                        p_old_gx = ps0.slots[(size_t)i_old].path;
                        p_old_kd = ps0.kvdat_path(ps0.slots[(size_t)i_old].lineage_id);
                        p_act_gx = ps0.slots[(size_t)i_act].path;
                        p_act_kd = ps0.kvdat_path(ps0.slots[(size_t)i_act].lineage_id);
                    } else {
                        seed_ok = false;
                    }
                    ps0.shutdown();

                    // Drop unrelated bystander files to verify strict ownership guard.
                    if (FILE* f = std::fopen(bystander.c_str(), "wb")) {
                        std::fputs("keep-me\n", f);
                        std::fclose(f);
                    }
                    if (FILE* f = std::fopen(bystander_tmp.c_str(), "wb")) {
                        std::fputs("keep-tmp\n", f);
                        std::fclose(f);
                    }

                    const int64_t now_s = gxnvme::now_epoch_sec();
                    seed_ok = seed_ok &&
                              set_mtime(p_exp_gx, now_s - 35LL * 86400LL) &&
                              set_mtime(p_old_gx, now_s - 2LL * 86400LL) &&
                              set_mtime(p_act_gx, now_s - 1LL * 86400LL);

                    // 6A: --kv-disk-budget-gib 0 --kv-ttl-days 0 leaves all sessions untouched.
                    bool ok_6a = false;
                    if (seed_ok) {
                        gxnvme::SessionStore ps_off;
                        ok_6a = ps_off.init(prune_dir, 16, "selftest", true, 0ULL,
                                            E.c[0].P.kv_i8, 0ULL, 0) &&
                                ps_off.disk_budget_bytes == 0ULL &&
                                ps_off.ttl_days == 0 &&
                                ps_off.slots.size() == 3 &&
                                ps_off.stats.pruned_sessions == 0 &&
                                ps_off.stats.pruned_bytes == 0 &&
                                fexists(p_exp_gx) && fexists(p_old_gx) && fexists(p_act_gx) &&
                                fexists(bystander) && fexists(bystander_tmp);
                        ps_off.shutdown();
                    }

                    // 6B + 6C + 6D: Startup TTL sweep, over-budget + in_use protection, and pre-save prune.
                    bool ok_6b = false, ok_6c = false, ok_6d = false;
                    int d_act = 1000;
                    double l_act = 1e9;
                    uint64_t p_sess_final = 0, p_bytes_final = 0;
                    if (ok_6a) {
                        gxnvme::SessionStore ps_on;
                        if (ps_on.init(prune_dir, 16, "selftest", true,
                                       gxnvme::kDefaultDiskBudgetBytes, E.c[0].P.kv_i8, 0ULL,
                                       gxnvme::kDefaultTtlDays)) {
                            // 6B: 35-day-old S_expired must be pruned on startup; bystanders intact.
                            ok_6b = (ps_on.disk_budget_bytes == gxnvme::kDefaultDiskBudgetBytes) &&
                                    (ps_on.ttl_days == gxnvme::kDefaultTtlDays) &&
                                    (ps_on.slots.size() == 2) &&
                                    (ps_on.find_exact(a) < 0) &&
                                    (ps_on.find_exact(b2) >= 0) &&
                                    (ps_on.find_exact(a_odd) >= 0) &&
                                    !fexists(p_exp_gx) && !fexists(p_exp_kd) &&
                                    (ps_on.stats.pruned_sessions == 1) &&
                                    (ps_on.stats.pruned_bytes > 0) &&
                                    fexists(bystander) && fexists(bystander_tmp);

                            // 6C: Mark S_active (a_odd) in_use=1 AND make it 40d old + set 1 KiB budget.
                            // S_old_inactive (b2) must be pruned; S_active must be spared & DIFF==0!
                            const int idx_act = ps_on.find_exact(a_odd);
                            uint64_t act_seq = 0;
                            if (ok_6b && idx_act >= 0) {
                                ps_on.slots[(size_t)idx_act].last_access_sec = now_s - 40LL * 86400LL;
                                act_seq = ps_on.acquire_slot(idx_act);
                                ps_on.disk_budget_bytes = 1024ULL;
                                const uint64_t pb_before = ps_on.stats.pruned_bytes;
                                const size_t n_pr = ps_on.prune_inactive();
                                const int idx_after = ps_on.find_exact(a_odd);
                                bool load_ok = false;
                                if (idx_after >= 0) {
                                    reset_state(E);
                                    std::vector<int32_t> g_act;
                                    std::vector<float> lg_act;
                                    load_ok = ps_on.load_session(E, idx_after) &&
                                              continue_from(a_odd2, (int)a_odd.size(), 16, g_act, &lg_act);
                                    if (load_ok) {
                                        d_act = cmp_tokens(g_act, r_odd);
                                        l_act = maxabs(lg_act, l_odd);
                                    }
                                }
                                ok_6c = (n_pr == 1) &&
                                        (ps_on.slots.size() == 1) &&
                                        (ps_on.find_exact(b2) < 0) &&
                                        !fexists(p_old_gx) && !fexists(p_old_kd) &&
                                        (idx_after >= 0) &&
                                        fexists(p_act_gx) && fexists(p_act_kd) &&
                                        (ps_on.stats.pruned_sessions == 2) &&
                                        (ps_on.stats.pruned_bytes > pb_before) &&
                                        load_ok && (d_act == 0) && (l_act == 0.0) &&
                                        fexists(bystander) && fexists(bystander_tmp);
                            }

                            // 6D: Release S_active, reset active lineage, save new session -> pre-save lazy prune!
                            if (ok_6c) {
                                ps_on.release_slot_by_seq(act_seq);
                                reset_state(E);
                                ps_on.on_reset();
                                const uint64_t pb_before = ps_on.stats.pruned_bytes;
                                const bool sv_ok = serve_prefill(E, a, 0, (int)a.size(), 0, nullptr) &&
                                                   ps_on.save_session(E, a);
                                ok_6d = sv_ok &&
                                        (ps_on.find_exact(a_odd) < 0) &&
                                        !fexists(p_act_gx) && !fexists(p_act_kd) &&
                                        (ps_on.find_exact(a) >= 0) &&
                                        (ps_on.stats.pruned_sessions == 3) &&
                                        (ps_on.stats.pruned_bytes > pb_before) &&
                                        fexists(bystander) && fexists(bystander_tmp);
                            }
                            p_sess_final = ps_on.stats.pruned_sessions;
                            p_bytes_final = ps_on.stats.pruned_bytes;
                            ps_on.purge_all();
                            ps_on.shutdown();
                        }
                    }

                    ::unlink(bystander.c_str());
                    ::unlink(bystander_tmp.c_str());
                    ::rmdir(prune_dir.c_str());
                    bad += (!seed_ok) + (!ok_6a) + (!ok_6b) + (!ok_6c) + (!ok_6d);
                    checks += 5;
                    std::printf("kv nvme selftest: auto-pruning: off=%d ttl=%d budget+in_use=%d "
                                "presave=%d | spared_diff=%d maxabs=%.6f | pruned=%llu (%.2f MB)\n",
                                (int)ok_6a, (int)ok_6b, (int)ok_6c, (int)ok_6d, d_act, l_act,
                                (unsigned long long)p_sess_final, (double)p_bytes_final / 1e6);
                }
            }
        }
    }

    // ---- cleanup: the selftest must not leave .gxkv / .kvdat files behind
    const bool was_direct = g_nvme_store.is_direct_io();
    g_nvme_store.purge_all();
    g_nvme_store.shutdown();
    ::rmdir(cache_dir.c_str());
    std::printf("kv nvme selftest: direct_io=%d stats saves=%llu loads=%llu\n",
                (int)was_direct, (unsigned long long)g_nvme_store.stats.saves,
                (unsigned long long)g_nvme_store.stats.loads);
    if (bad == 0)
        std::printf("kv nvme selftest: PASS (0 bad)\n");
    else
        std::printf("kv nvme selftest: FAIL (%d bad of %d checks)\n", bad, checks);
    std::fflush(stdout);
    g_adapt_every = adapt_saved;
    return bad == 0 ? 0 : 1;
}

// ============================================================================
// §54 (v0.2.1): Continuous-Batching HTTP Scheduler (`--max-batch B`, 2 <= B <= 8)
//   - Dedicated single engine-loop thread owns ALL GPU work (0 cross-thread HIP races).
//   - Concurrent HTTP connection threads enqueue `BatchJob`s and stream SSE deltas live.
//   - Two-tier execution:
//       * B == 1 solo in Slot 0: untouched `g_gexec` (+ `DFlash-2` / `SAM` spec if loaded).
//       * B >= 2 active slots: non-speculative `run_batch_multislot` (`T = B`, 1 tok/slot/step)
//         with per-slot GDN/KV/PLE/idx isolation, per-slot DICE/Sampler RNG, and chunked-prefill
//         interleaving (`g_prefill_batch_chunk` = 512..1024 tok chunks between decode steps).
//   - Client disconnect cancellation frees the slot immediately without leaking GDN/KV state.
// ============================================================================
static bool sock_peer_closed(int fd) {
    struct pollfd pfd{};
    pfd.fd = fd;
    pfd.events = POLLIN | POLLRDHUP | POLLHUP | POLLERR;
    const int rc = ::poll(&pfd, 1, 0);
    if (rc < 0) return (errno != EINTR);
    if (rc == 0) return false;
    if (pfd.revents & (POLLRDHUP | POLLHUP | POLLERR | POLLNVAL)) return true;
    if (pfd.revents & POLLIN) {
        char peek = 0;
        const ssize_t n = ::recv(fd, &peek, 1, MSG_PEEK | MSG_DONTWAIT);
        if (n == 0) return true;
        if (n < 0 && errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR) return true;
    }
    return false;
}

struct BatchJob {
    GenReq req;
    std::mutex mu;
    std::condition_variable cv;
    std::deque<std::string> deltas;
    GenResult res;
    bool done = false;
    bool ok = true;
    std::atomic<bool> cancelled{false};

    explicit BatchJob(const GenReq& r) : req(r) {}

    void push_delta(const std::string& s) {
        if (s.empty()) return;
        {
            std::lock_guard<std::mutex> lk(mu);
            deltas.push_back(s);
        }
        cv.notify_one();
    }
    void finish(bool success) {
        {
            std::lock_guard<std::mutex> lk(mu);
            ok = success;
            done = true;
        }
        cv.notify_all();
    }
};

struct ContBatchStats {
    int max_batch = 1;
    int active_slots = 0;
    int prefilling_slots = 0;
    int decoding_slots = 0;
    int queued_requests = 0;
    uint64_t total_t1_steps = 0;
    uint64_t total_batch_steps = 0;
    uint64_t total_prefill_chunks = 0;
    uint64_t total_cancelled = 0;
};

class ContBatchScheduler {
public:
    explicit ContBatchScheduler(Engine& eng) : E_(eng), max_batch_(eng.max_batch) {
        const int slot_kv_max = E_.c[0].P.kv_i8 ? E_.c[0].P.kv_max : tp2::kMaxPos;
        const uint32_t max_pps = std::max<uint32_t>(64u, (uint32_t)((slot_kv_max + 63) / 64));
        const uint32_t tot_pages =
            std::max<uint32_t>(max_pps * 2u, std::min<uint32_t>((uint32_t)max_batch_ * max_pps, 65536u));
        (void)v05_pool_.init(tot_pages, max_batch_, max_pps, E_.c[0].P.kv_i8,
                             E_.c[0].P.idx_pool != nullptr);
        gx::v05::HybridRadixConfig rcfg = gx::v05::HybridRadixConfig::for_spec<gx::ActiveSpec>(
            E_.c[0].P.kv_i8, E_.c[0].P.idx_pool != nullptr, false, E_.c[0].P.idx_pool != nullptr);
        rcfg.tier1_vram_bytes = 0ull;
        rcfg.tier2_ddr5_bytes = 2048ull << 20;
        rcfg.rss_anon_hard_cap_bytes = 2048ull << 20;
        rcfg.tier3_nvme_enabled = false;
        rcfg.allow_promote_to_vram = false;
        (void)v05_radix_.init(rcfg);
    }
    ~ContBatchScheduler() {
        stop();
        clear_ckpt_store();
    }

    void start() {
        stop_flag_.store(false, std::memory_order_release);
        th_ = std::thread([this]() { run_loop(); });
    }

    void stop() {
        stop_flag_.store(true, std::memory_order_seq_cst);
        {
            std::lock_guard<std::mutex> lk(qmu_);
            while (!queue_.empty()) {
                auto j = queue_.front();
                queue_.pop_front();
                j->finish(false);
            }
        }
        qcv_.notify_all();
        if (th_.joinable()) th_.join();
    }

    void enqueue(const std::shared_ptr<BatchJob>& job) {
        {
            std::lock_guard<std::mutex> lk(qmu_);
            if (stop_flag_.load(std::memory_order_acquire)) {
                job->finish(false);
                return;
            }
            queue_.push_back(job);
            stat_queued_.store((int)queue_.size(), std::memory_order_relaxed);
        }
        qcv_.notify_one();
    }

    void notify() { qcv_.notify_one(); }

    ContBatchStats stats() const {
        ContBatchStats s;
        s.max_batch            = max_batch_;
        s.active_slots         = stat_active_.load(std::memory_order_relaxed);
        s.prefilling_slots     = stat_prefilling_.load(std::memory_order_relaxed);
        s.decoding_slots       = stat_decoding_.load(std::memory_order_relaxed);
        s.queued_requests      = stat_queued_.load(std::memory_order_relaxed);
        s.total_t1_steps       = stat_t1_steps_.load(std::memory_order_relaxed);
        s.total_batch_steps    = stat_batch_steps_.load(std::memory_order_relaxed);
        s.total_prefill_chunks = stat_pf_chunks_.load(std::memory_order_relaxed);
        s.total_cancelled      = stat_cancelled_.load(std::memory_order_relaxed);
        return s;
    }

    std::string prometheus_metrics() {
        std::lock_guard<std::mutex> lk(v05_metrics_mu_);
        std::string out = v05_radix_.format_prometheus_metrics(&v05_pool_);
        const ContBatchStats cs = stats();
        char buf[512];
        std::snprintf(buf, sizeof(buf),
                      "gx_contbatch_max_batch %d\n"
                      "gx_contbatch_active_slots %d\n"
                      "gx_contbatch_prefilling_slots %d\n"
                      "gx_contbatch_decoding_slots %d\n"
                      "gx_contbatch_queued_requests %d\n"
                      "gx_contbatch_t1_steps_total %llu\n"
                      "gx_contbatch_batch_steps_total %llu\n"
                      "gx_contbatch_prefill_chunks_total %llu\n",
                      cs.max_batch, cs.active_slots, cs.prefilling_slots, cs.decoding_slots,
                      cs.queued_requests,
                      (unsigned long long)cs.total_t1_steps,
                      (unsigned long long)cs.total_batch_steps,
                      (unsigned long long)cs.total_prefill_chunks);
        out += buf;
        return out;
    }

private:
    enum SlotPhase { SLOT_FREE = 0, SLOT_PREFILL = 1, SLOT_DECODE = 2 };
    enum EmitRc { EMIT_FEED = 0, EMIT_STOP = 1, EMIT_GONE = 2, EMIT_FULL = 3 };

    struct SlotCtx {
        SlotPhase phase = SLOT_FREE;
        std::shared_ptr<BatchJob> job;
        std::vector<int64_t> hist;
        // v0.3.5: per-slot multimodal state
        std::vector<gx::vis::PreprocImage> vis_imgs;
        std::vector<gx::vis::VisSpanKey> vis_spans;
        std::vector<float> vis_emb;
        ContBatchVisPrefillPlan vis_pf_plan;
        bool vis_encoded = false;
        int32_t mrope_delta = 0;
        gx::vis::MropeOpenGrp mrope_open = gx::vis::kInactiveOpenGrp;
        int pos = 0;
        int pf_done = 0;
        int next_tok = 0;
        bool use_dice = true;
        gx_dice::DiceSampleCfg dice_cfg{};
        Sampler samp{-1};
        TokenCounts counts;
        gx::v05::SlotPenaltyRingHost pen_ring;     // v0.5.0 S2: device sparse penalty ring
        gx::v05::JsonSchemaMasker schema_masker;   // v0.5.0 S2: active json_schema PDA
        std::vector<uint32_t> schema_mask_buf;     // v0.5.0 S2: 31 KiB vocab bitmask staging
        gx::v05::SlotSpecState v05_spec;           // v0.5.0 S3: EMA / CurveK / tap-ring state
        Tokenizer::Stream dec;
        std::string pend;
        size_t max_stop = 0;
        bool df2_primed = false;
        std::vector<int> ckpt_targets;
        size_t ckpt_next_idx = 0;
        std::chrono::steady_clock::time_point t_start;
        std::chrono::steady_clock::time_point t_pf_done;
    };

    Engine& E_;
    int max_batch_ = 1;
    std::mutex qmu_;
    std::condition_variable qcv_;
    std::deque<std::shared_ptr<BatchJob>> queue_;
    std::atomic<bool> stop_flag_{false};
    std::thread th_;
    SlotCtx slots_[gx::tp2::kMaxBatchSlots];
    ContBatchMropeTracker mrope_trk_;
    gx::v05::CompiledSchemaVocab v05_schema_vocab_;
    bool v05_schema_vocab_ready_ = false;
    std::mutex v05_metrics_mu_;
    gx::v05::PagedSlotPool v05_pool_;
    gx::v05::HybridRadixCache v05_radix_;
    struct CkptEntry {
        uint32_t node_id = gx::v05::kInvalidRadixNode;
        V05SlotCkpt ckpt;
    };
    std::unordered_map<uint64_t, CkptEntry> ckpt_store_;
    std::deque<uint64_t> ckpt_lru_;
    size_t ckpt_bytes_total_ = 0;
    static constexpr size_t kCkptBudgetBytes = 1536ull << 20;
    int pf_rr_ = 0;

    void clear_ckpt_store() {
        std::lock_guard<std::mutex> lk(v05_metrics_mu_);
        ckpt_store_.clear();
        ckpt_lru_.clear();
        ckpt_bytes_total_ = 0;
    }

    void touch_ckpt_lru_locked(uint64_t cid) {
        auto it = std::find(ckpt_lru_.begin(), ckpt_lru_.end(), cid);
        if (it != ckpt_lru_.end()) {
            ckpt_lru_.erase(it);
            ckpt_lru_.push_back(cid);
        }
    }

    void store_ckpt_lru_locked(uint64_t cid, uint32_t nid, V05SlotCkpt&& ck) {
        if (cid == 0ull || ck.total_bytes == 0u || ck.total_bytes > kCkptBudgetBytes) {
            ck.free_all();
            return;
        }
        auto existing = ckpt_store_.find(cid);
        if (existing != ckpt_store_.end()) {
            ckpt_bytes_total_ -= existing->second.ckpt.total_bytes;
            existing->second.node_id = nid;
            existing->second.ckpt = std::move(ck);
            ckpt_bytes_total_ += existing->second.ckpt.total_bytes;
            touch_ckpt_lru_locked(cid);
            return;
        }
        while (ckpt_bytes_total_ + ck.total_bytes > kCkptBudgetBytes && !ckpt_lru_.empty()) {
            const uint64_t old_id = ckpt_lru_.front();
            ckpt_lru_.pop_front();
            auto it = ckpt_store_.find(old_id);
            if (it != ckpt_store_.end()) {
                v05_radix_.drop_checkpoint_node(it->second.node_id);
                ckpt_bytes_total_ -= it->second.ckpt.total_bytes;
                ckpt_store_.erase(it);
            }
        }
        ckpt_bytes_total_ += ck.total_bytes;
        ckpt_lru_.push_back(cid);
        CkptEntry ent{};
        ent.node_id = nid;
        ent.ckpt = std::move(ck);
        ckpt_store_.emplace(cid, std::move(ent));
    }
    std::vector<int64_t> stop_ids_;
    std::vector<float> scratch_logits_;

    std::atomic<int>      stat_active_{0};
    std::atomic<int>      stat_prefilling_{0};
    std::atomic<int>      stat_decoding_{0};
    std::atomic<int>      stat_queued_{0};
    std::atomic<uint64_t> stat_t1_steps_{0};
    std::atomic<uint64_t> stat_batch_steps_{0};
    std::atomic<uint64_t> stat_pf_chunks_{0};
    std::atomic<uint64_t> stat_cancelled_{0};

    static gx_dice::DiceSampleCfg make_dice_cfg(const SampleParams& sp) {
        gx_dice::DiceSampleCfg c;
        c.temp  = (sp.temperature > 1e-5f) ? sp.temperature : 0.0f;
        c.top_p = sp.top_p;
        c.min_p = sp.min_p;
        c.top_k = sp.top_k;
        if (sp.seed >= 0) {
            c.seed = (uint64_t)sp.seed;
        } else {
            std::random_device rd;
            c.seed = ((uint64_t)rd() << 32) ^ (uint64_t)rd();
        }
        return c;
    }

    static bool no_penalties(const SampleParams& sp) {
        return sp.presence_penalty == 0.0f && sp.frequency_penalty == 0.0f &&
               sp.repetition_penalty == 1.0f;
    }

    bool queue_nonempty() {
        std::lock_guard<std::mutex> lk(qmu_);
        return !queue_.empty();
    }

    void update_slot_gauges() {
        int act = 0, pf = 0, dec = 0;
        for (int s = 0; s < max_batch_; ++s) {
            if (slots_[s].phase != SLOT_FREE) ++act;
            if (slots_[s].phase == SLOT_PREFILL) ++pf;
            if (slots_[s].phase == SLOT_DECODE) ++dec;
        }
        stat_active_.store(act, std::memory_order_relaxed);
        stat_prefilling_.store(pf, std::memory_order_relaxed);
        stat_decoding_.store(dec, std::memory_order_relaxed);
    }

    EmitRc emit_slot_tok(SlotCtx& sc, int tok) {
        if (sc.job->cancelled.load(std::memory_order_acquire)) return EMIT_GONE;
        bool is_stop = false;
        for (int64_t sid : stop_ids_) {
            if (sid == (int64_t)tok) { is_stop = true; break; }
        }
        if (!is_stop) {
            const std::string chunk = sc.dec.push(g_tok, tok);
            if (!chunk.empty()) {
                sc.pend += chunk;
                if (sc.max_stop > 0) {
                    bool cut = false;
                    size_t at = std::string::npos;
                    for (const auto& s : sc.job->req.stop_strings) {
                        const size_t f = sc.pend.find(s);
                        if (f != std::string::npos && f < at) { at = f; cut = true; }
                    }
                    if (cut) {
                        const std::string emit = sc.pend.substr(0, at);
                        if (!emit.empty()) {
                            sc.job->res.text += emit;
                            if (sc.job->req.stream) sc.job->push_delta(emit);
                        }
                        sc.pend.clear();
                        sc.job->res.finish = 2;
                        return EMIT_STOP;
                    }
                    if (sc.pend.size() > sc.max_stop - 1) {
                        const std::string emit = sc.pend.substr(0, sc.pend.size() - (sc.max_stop - 1));
                        sc.pend.erase(0, emit.size());
                        sc.job->res.text += emit;
                        if (sc.job->req.stream) sc.job->push_delta(emit);
                    }
                } else {
                    sc.job->res.text += sc.pend;
                    if (sc.job->req.stream) sc.job->push_delta(sc.pend);
                    sc.pend.clear();
                }
            }
        }
        if (is_stop) {
            sc.job->res.finish = 1;
            return EMIT_STOP;
        }
        sc.job->res.ids.push_back(tok);
        sc.counts.add(tok);
        sc.pen_ring.add_token(tok);
        if (sc.schema_masker.active() && v05_schema_vocab_ready_) {
            (void)sc.schema_masker.accept_token(v05_schema_vocab_, tok);
        }
        if ((int)sc.job->res.ids.size() >= sc.job->req.max_tokens) {
            sc.job->res.finish = 0;
            return EMIT_FULL;
        }
        return EMIT_FEED;
    }

    void retire_slot(int s, bool ok) {
        SlotCtx& sc = slots_[s];
        if (sc.phase == SLOT_FREE) return;
        const auto now = std::chrono::steady_clock::now();
        if (sc.job) {
            const bool gone = sc.job->cancelled.load(std::memory_order_acquire);
            if (gone) stat_cancelled_.fetch_add(1, std::memory_order_relaxed);
            if (ok && !gone && !sc.pend.empty()) {
                sc.job->res.text += sc.pend;
                if (sc.job->req.stream) sc.job->push_delta(sc.pend);
                sc.pend.clear();
            }
            if (sc.phase == SLOT_PREFILL) {
                sc.job->res.prefill_ms =
                    std::chrono::duration<double, std::milli>(now - sc.t_start).count();
                sc.job->res.decode_ms = 0.0;
            } else {
                sc.job->res.prefill_ms =
                    std::chrono::duration<double, std::milli>(sc.t_pf_done - sc.t_start).count();
                sc.job->res.decode_ms =
                    std::chrono::duration<double, std::milli>(now - sc.t_pf_done).count();
            }
            sc.job->finish(ok && !gone);
        }
        sc.phase = SLOT_FREE;
        sc.job.reset();
        sc.hist.clear();
        sc.vis_imgs.clear();
        sc.vis_spans.clear();
        sc.vis_emb.clear();
        sc.vis_pf_plan.clear();
        sc.vis_encoded = false;
        sc.mrope_delta = 0;
        sc.mrope_open = gx::vis::kInactiveOpenGrp;
        sc.pos = 0;
        sc.pf_done = 0;
        sc.next_tok = 0;
        sc.pend.clear();
        sc.dec = Tokenizer::Stream{};
        sc.counts.n.clear();
        sc.pen_ring.reset();
        sc.schema_masker.clear();
        sc.schema_mask_buf.clear();
        sc.v05_spec.retire();
        sc.df2_primed = false;
        sc.ckpt_targets.clear();
        sc.ckpt_next_idx = 0;
        {
            std::lock_guard<std::mutex> lk(v05_metrics_mu_);
            v05_pool_.release_slot(s);
        }
        mrope_trk_.on_slot_retire(s);
        E_.mrope_host = mrope_trk_.state;
        sync_mrope_dev(E_);
    }

    void ensure_schema_vocab() {
        if (!v05_schema_vocab_ready_ && g_tok.n_vocab > 0) {
            v05_schema_vocab_.build_from_tokenizer(g_tok);
            v05_schema_vocab_ready_ = true;
        }
    }

    int sample_t1_slot(SlotCtx& sc, int abs_pos) {
        const bool need_schema = sc.schema_masker.active();
        if (is_pure_greedy(sc.job->req.sp) && sc.use_dice && !need_schema) return pick_tok(E_);
        if (gx::v05::v05_gpu_sampler_enabled()) {
            const gx::v05::V05DiceCfg vcfg =
                gx::v05::V05DiceCfg::from_sample_params(sc.job->req.sp, sc.dice_cfg.seed);
            const gx::v05::SlotPenaltyRingHost* pr_ptr = &sc.pen_ring;
            const uint32_t* mask_ptr = nullptr;
            if (need_schema) {
                ensure_schema_vocab();
                sc.schema_mask_buf.resize((size_t)v05_schema_vocab_.mask_words, 0u);
                (void)sc.schema_masker.fill_vocab_bitmask(v05_schema_vocab_, sc.schema_mask_buf.data());
                mask_ptr = sc.schema_mask_buf.data();
            }
            const int32_t ap = (int32_t)abs_pos;
            int tok = 0;
            if (v05_gpu_sample_multislot(E_, 1, /*from_batch=*/false, &vcfg, &sc.job->req.sp, &ap,
                                         &pr_ptr, &mask_ptr, &tok)) {
                return tok;
            }
        }
        if (sc.use_dice && !need_schema) return pick_tok_eval_cfg(E_, abs_pos, sc.dice_cfg);
        read_logits(E_, scratch_logits_);
        return sc.samp.sample(scratch_logits_, sc.job->req.sp, sc.counts);
    }

    // Solo B==1 Slot-0 DFlash-2 + SAM speculative decode window (checks queue after every window
    // so arriving concurrent requests interrupt within <= 15 ms with zero leaked state).
    bool run_df2_window_slot0(SlotCtx& sc, int slot_kv_max) {
        df2::DFlash2Ctx& D = g_df2;
        const bool lazy = (std::getenv("GX_SPEC_NOLAZY") == nullptr);
        if (!snap_ensure(E_, !lazy)) { sc.df2_primed = false; return true; }
        const int rem = sc.job->req.max_tokens - (int)sc.job->res.ids.size();
        const int max_sam = std::min(g_spec, tp2::kMaxT - 1);
        const int df2_cap = df2::df2_extrap_enabled()
                                ? (gx_df2::kMaxBlock - 1)
                                : std::min(gx_df2::kMaxBlock - 1, D.mod.cfg.block_size - 1);
        const int K_sam = std::min(max_sam, std::min(rem, slot_kv_max - sc.pos - 2));
        const int K_df2 = std::min(std::min(max_sam, df2_cap), std::min(rem, slot_kv_max - sc.pos - 2));
        if (K_sam < 1 || K_df2 < 1) {
            sc.df2_primed = false;
            return true;
        }
        int32_t drafts[tp2::kMaxT] = {0};
        float probs[tp2::kMaxT] = {0.0f};
        int D_run = 0;
        const bool use_sam = df2::df2_sam_enabled();
        const bool use_chain = use_sam && df2::df2_sam_chain_enabled();
        int32_t sam_d[tp2::kMaxT] = {0};
        int sam_n = 0;
        const int mlen = use_sam ? D.ngram.query(K_sam, sam_d, &sam_n) : 0;
        if ((mlen >= 6 && sam_n >= 3) || (mlen >= 5 && sam_n >= 4)) {
            D_run = sam_n;
            for (int i = 0; i < D_run; ++i) drafts[i] = sam_d[i];
        } else {
            DiceCfgGuard dguard(sc.dice_cfg);
            if (!df2::df2_draft_block(E_, D, (int32_t)sc.next_tok, sc.pos, K_df2, drafts, probs)) {
                sc.df2_primed = false;
                return true;
            }
            const char* e_conf = std::getenv("GX_DF2_CONF");
            const float conf_thr = (e_conf && *e_conf)
                ? (float)std::atof(e_conf)
                : (gx::ActiveSpec::kUseS50Fast35BPath ? gx::ActiveSpec::kDefaultDf2ConfThresh : (pool_is_high_res() ? gx::ActiveSpec::kDefaultDf2ConfThresh : 0.52f));
            int keep = 0;
            for (int d = 0; d < K_df2; ++d) {
                if (probs[d] < conf_thr) break;
                ++keep;
            }
            D_run = keep;
            if (use_chain && D_run >= 1 && D_run < K_sam && probs[D_run - 1] >= 0.45f) {
                int32_t chain_d[tp2::kMaxT] = {0};
                int chain_n = 0;
                const int cmlen = D.ngram.query_with_extra(drafts, D_run, K_sam - D_run, chain_d, &chain_n);
                if (cmlen >= 6 && chain_n >= 2) {
                    const int add = (cmlen >= 8) ? chain_n
                                                 : ((cmlen >= 7) ? std::min(chain_n, 6) : std::min(chain_n, 3));
                    for (int i = 0; i < add; ++i) drafts[D_run + i] = chain_d[i];
                    D_run += add;
                }
            }
        }
        if (D_run <= 0) {
            if (!run_token_slot_graph(E_, 0, sc.next_tok, sc.pos, sc.hist)) return false;
            const int tok_new = sample_t1_slot(sc, sc.pos + 1);
            GXH(hipSetDevice(E_.c[0].dev));
            D.mod.ingest_context(D.d_tap_t1, 1, sc.pos, E_.st[0], true, E_.od[0].get());
            sc.pos += 1;
            stat_t1_steps_.fetch_add(1, std::memory_order_relaxed);
            sc.job->res.spec_win += 1;
            sc.job->res.spec_acc += 1;
            D.ngram.push((int32_t)tok_new);
            df2::df2_note_tok(D, (int32_t)tok_new, sc.pos);
            const EmitRc erc = emit_slot_tok(sc, tok_new);
            if (erc != EMIT_FEED || sc.pos + 2 >= slot_kv_max) {
                retire_slot(0, erc != EMIT_GONE);
                return true;
            }
            sc.next_tok = tok_new;
            return true;
        }
        const int T = D_run + 1;
        int64_t toks[tp2::kMaxT];
        toks[0] = sc.next_tok;
        for (int i = 0; i < D_run; ++i) toks[i + 1] = drafts[i];
        if (E_.bound_slot != 0) slot_bind(E_, 0);
        for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
            GXH(hipSetDevice(E_.c[r].dev));
            batch_snap_copy(g_snap[r], E_.c[r].ssm_base, E_.c[r].conv_base, E_.c[r].P.ple_hist,
                            true, E_.st[r], E_.c[r].P.idx_tail, E_.c[r].P.idx_dead,
                            E_.c[r].ssm_q8_base, E_.c[r].ssm_sc_base);
        }
        int vg[tp2::kMaxT] = {0};
        int a = 1;
        int32_t tok_new = 0;
        {
            HistSwapGuard hguard(E_.hist, sc.hist);
            if (!run_batch_fast(E_, toks, T, sc.pos, true, true, lazy)) return false;
            const bool v05_non_greedy =
                !is_pure_greedy(sc.job->req.sp) || sc.schema_masker.active() || !sc.use_dice;
            if (v05_non_greedy && gx::v05::v05_gpu_sampler_enabled()) {
                gx::v05::V05DiceCfg cfgs_t[tp2::kMaxT];
                gxsrv::SampleParams sps_t[tp2::kMaxT];
                int32_t ap_t[tp2::kMaxT];
                const uint32_t* mask_t[tp2::kMaxT];
                std::vector<uint32_t> row_masks[tp2::kMaxT];
                const bool use_schema = sc.schema_masker.active();
                if (use_schema) ensure_schema_vocab();
                const auto schema_snap = sc.schema_masker.snapshot();
                for (int t = 0; t < T; ++t) {
                    cfgs_t[t] = gx::v05::V05DiceCfg::from_sample_params(sc.job->req.sp, sc.dice_cfg.seed);
                    sps_t[t]  = sc.job->req.sp;
                    ap_t[t]   = sc.pos + 1 + t;
                    mask_t[t] = nullptr;
                    if (use_schema) {
                        row_masks[t].resize((size_t)v05_schema_vocab_.mask_words, 0u);
                        (void)sc.schema_masker.fill_vocab_bitmask(v05_schema_vocab_, row_masks[t].data());
                        mask_t[t] = row_masks[t].data();
                        if (t < D_run) (void)sc.schema_masker.accept_token(v05_schema_vocab_, drafts[t]);
                    }
                }
                if (use_schema) sc.schema_masker.restore(schema_snap);
                if (!v05_gpu_sample_spec_window(E_, T, drafts, cfgs_t, sps_t, ap_t, sc.pen_ring, mask_t, vg)) {
                    return false;
                }
            } else {
                for (int t = 0; t < T; ++t) {
                    const int i0 = (int)g_bvfold_pin[0][t * 2 + 1];
                    if constexpr (gx::ActiveSpec::kTP > 1) {
                        const float v0 = g_bvfold_pin[0][t * 2 + 0];
                        const float v1 = g_bvfold_pin[1][t * 2 + 0];
                        const int i1 = (int)g_bvfold_pin[1][t * 2 + 1];
                        vg[t] = (v1 > v0) ? (tp2::kHeadRowsLoc + i1) : i0;
                    } else {
                        vg[t] = i0;
                    }
                }
            }
            int j = D_run;
            for (int t = 0; t < D_run; ++t) {
                if (vg[t] != (int)drafts[t]) { j = t; break; }
            }
            a = j + 1;
            tok_new = (int32_t)vg[j];
            const bool ovl_ctx = (D.ctx_st != nullptr);
            if (ovl_ctx) {
                GXH(hipSetDevice(E_.c[0].dev));
                D.mod.ingest_context(D.d_tap_bt, a, sc.pos, D.ctx_st, true, nullptr);
            }
            if (lazy || a < T) {
                if (!run_rollback_fast(E_, a, true)) return false;
            }
            E_.hist.resize((size_t)(sc.pos + a));
            set_pos(E_, sc.pos + a);
            GXH(hipSetDevice(E_.c[0].dev));
            if (ovl_ctx) {
                GXH(hipStreamSynchronize(D.ctx_st));
            } else {
                D.mod.ingest_context(D.d_tap_bt, a, sc.pos, E_.st[0], true, E_.od[0].get());
            }
        }
        sc.job->res.spec_win += 1;
        sc.job->res.spec_acc += a;
        stat_t1_steps_.fetch_add((uint64_t)a, std::memory_order_relaxed);
        for (int m = 1; m < a; ++m) {
            const int32_t acc_t = (int32_t)toks[m];
            D.ngram.push(acc_t);
            df2::df2_note_tok(D, acc_t, sc.pos + m);
            const EmitRc erc = emit_slot_tok(sc, acc_t);
            if (erc != EMIT_FEED) {
                sc.pos += a;
                retire_slot(0, erc != EMIT_GONE);
                return true;
            }
        }
        sc.pos += a;
        D.ngram.push(tok_new);
        df2::df2_note_tok(D, tok_new, sc.pos);
        const EmitRc erc = emit_slot_tok(sc, tok_new);
        if (erc != EMIT_FEED || sc.pos + 2 >= slot_kv_max) {
            retire_slot(0, erc != EMIT_GONE);
            return true;
        }
        sc.next_tok = tok_new;
        return true;
    }

    void run_loop() {
        stop_ids_ = g_tok.stop_ids();
        const int slot_kv_max = E_.c[0].P.kv_i8 ? E_.c[0].P.kv_max : tp2::kMaxPos;

        while (!stop_flag_.load(std::memory_order_acquire)) {
            // 1. Cancel sweep on all active slots (frees disconnected clients immediately).
            for (int s = 0; s < max_batch_; ++s) {
                if (slots_[s].phase != SLOT_FREE &&
                    slots_[s].job->cancelled.load(std::memory_order_acquire)) {
                    retire_slot(s, false);
                }
            }

            // 2. Admit queued requests into lowest available free slots (prefers Slot 0).
            {
                std::unique_lock<std::mutex> lk(qmu_);
                while (!queue_.empty()) {
                    int free_s = -1;
                    for (int s = 0; s < max_batch_; ++s) {
                        if (slots_[s].phase == SLOT_FREE) { free_s = s; break; }
                    }
                    if (free_s < 0) break;
                    auto job = queue_.front();
                    queue_.pop_front();
                    stat_queued_.store((int)queue_.size(), std::memory_order_relaxed);
                    if (job->cancelled.load(std::memory_order_acquire)) {
                        stat_cancelled_.fetch_add(1, std::memory_order_relaxed);
                        job->finish(false);
                        continue;
                    }
                    const bool q_empty_now = queue_.empty();
                    lk.unlock();

                    bool any_other = false;
                    for (int s = 0; s < max_batch_; ++s) {
                        if (s != free_s && slots_[s].phase != SLOT_FREE) { any_other = true; break; }
                    }
                    SlotCtx& sc = slots_[free_s];
                    sc.phase = SLOT_PREFILL;
                    sc.job = job;
                    sc.hist.clear();
                    sc.vis_imgs = job->req.vis_imgs;
                    sc.vis_spans = job->req.vis_spans;
                    sc.vis_emb.clear();
                    sc.vis_pf_plan.clear();
                    sc.vis_encoded = sc.vis_imgs.empty();
                    sc.mrope_delta = 0;
                    sc.mrope_open = gx::vis::kInactiveOpenGrp;
                    sc.pos = 0;
                    sc.pf_done = 0;
                    sc.next_tok = 0;
                    sc.ckpt_targets.clear();
                    sc.ckpt_next_idx = 0;

                    // Track S1: Live HybridRadixCache lookup + 0-ULP pinned DDR5 checkpoint restore.
                    const int pf_body_adm = (int)job->req.ids.size() - 1;
                    bool restored_pfx = false;
                    if (gx::v05::v05_prefix_cache_enabled() && E_.c[0].P.kv_page_slot == nullptr &&
                        pf_body_adm >= 64) {
                        std::vector<int64_t> pf_ids(job->req.ids.begin(), job->req.ids.begin() + pf_body_adm);
                        const auto pf_vis = vis_spans_for_prefix(job->req.vis_spans, (size_t)pf_body_adm);
                        gx::v05::PrefixMatchResult mr{};
                        const V05SlotCkpt* ck_ptr = nullptr;
                        {
                            std::lock_guard<std::mutex> mlk(v05_metrics_mu_);
                            mr = v05_radix_.match_prefix(pf_ids, pf_vis, /*promote_on_hit=*/false);
                            if (mr.restorable_tokens >= 64u && (int)mr.restorable_tokens <= pf_body_adm) {
                                auto it = ckpt_store_.find(mr.ckpt_id);
                                if (it != ckpt_store_.end() && it->second.ckpt.ntok == (int)mr.restorable_tokens) {
                                    touch_ckpt_lru_locked(mr.ckpt_id);
                                    ck_ptr = &it->second.ckpt;
                                }
                            }
                        }
                        if (ck_ptr != nullptr && slot_restore_ckpt(E_, free_s, *ck_ptr)) {
                            restored_pfx = true;
                            sc.pf_done = (int)mr.restorable_tokens;
                            sc.hist.assign(job->req.ids.begin(), job->req.ids.begin() + sc.pf_done);
                            sc.mrope_delta = mr.mrope_delta;
                            sc.mrope_open  = mr.mrope_open;
                            mrope_trk_.on_slot_admit(free_s);
                            mrope_trk_.on_slot_mrope_update(free_s, sc.mrope_delta, sc.mrope_open);
                            E_.mrope_host = mrope_trk_.state;
                            sync_mrope_dev(E_);
                            if (!sc.vis_imgs.empty()) {
                                bool any_tail_img = false;
                                for (const auto& sp : sc.vis_spans) {
                                    if (sp.tok_start >= sc.pf_done) { any_tail_img = true; break; }
                                }
                                if (!any_tail_img) sc.vis_encoded = true;
                            }
                        }
                    }
                    if (!restored_pfx) {
                        slot_reset(E_, free_s);
                        mrope_trk_.on_slot_admit(free_s);
                        E_.mrope_host = mrope_trk_.state;
                        sync_mrope_dev(E_);
                    }
                    if (gx::v05::v05_prefix_cache_enabled() && E_.c[0].P.kv_page_slot == nullptr &&
                        pf_body_adm >= 64) {
                        auto push_ck = [&](uint32_t raw_pos) {
                            const int p = (int)gx::v05::align_page_safe_vis(raw_pos, job->req.vis_spans);
                            if (p >= 64 && p > sc.pf_done && p <= pf_body_adm && (p & 63) == 0) {
                                sc.ckpt_targets.push_back(p);
                            }
                        };
                        if (job->req.sys_prefix_end >= 64 && job->req.sys_prefix_end <= pf_body_adm) {
                            push_ck((uint32_t)job->req.sys_prefix_end);
                        } else if (pf_body_adm >= 2048) {
                            push_ck((uint32_t)((pf_body_adm / 1024) * 1024));
                        }
                        std::sort(sc.ckpt_targets.begin(), sc.ckpt_targets.end());
                        sc.ckpt_targets.erase(std::unique(sc.ckpt_targets.begin(), sc.ckpt_targets.end()),
                                              sc.ckpt_targets.end());
                    }
                    sc.use_dice = no_penalties(job->req.sp);
                    sc.dice_cfg = make_dice_cfg(job->req.sp);
                    sc.samp.reseed(job->req.sp.seed);
                    sc.counts.n.clear();
                    sc.counts.add_all(job->req.ids);
                    sc.pen_ring.configure_spec<gx::ActiveSpec>();
                    sc.pen_ring.add_all(job->req.ids);
                    sc.schema_masker = job->req.schema_masker;
                    sc.v05_spec.init(free_s, slot_kv_max, job->req.max_tokens, sc.dice_cfg,
                                     job->req.allow_spec, !sc.use_dice, sc.schema_masker.active(),
                                     gx::v05::kDf2DefaultTapWin, gx::v05::kDf2DefaultNTaps,
                                     gx::ActiveSpec::kEmbd);
                    sc.dec = Tokenizer::Stream{};
                    sc.pend.clear();
                    sc.max_stop = 0;
                    for (const auto& ss : job->req.stop_strings)
                        sc.max_stop = std::max(sc.max_stop, ss.size());
                    sc.t_start = std::chrono::steady_clock::now();
                    sc.job->res.prompt_tokens = (int)job->req.ids.size();
                    sc.job->res.reused = sc.pf_done;
                    g_cfg.pre_reused += (size_t)sc.pf_done;
                    g_cfg.pre_total += job->req.ids.size();
                    const bool spec_sp_ok =
                        is_pure_greedy(job->req.sp) || gx::v05::v05_b1_dice_spec_enabled();
                    sc.df2_primed = (!restored_pfx && free_s == 0 && !any_other && q_empty_now &&
                                     g_spec > 0 && df2::df2_ready(g_df2) &&
                                     job->req.allow_spec && spec_sp_ok &&
                                     std::getenv("GX_SERVE_NO_SPEC") == nullptr);
                    if (sc.df2_primed) {
                        g_df2.mod.reset_context();
                        g_df2.ngram.reset();
                        g_df2.high_pos[0] = -1000000;
                        g_df2.high_pos[1] = -1000000;
                        g_df2.high_pos[2] = -1000000;
                    }
                    // If a second slot just joined, invalidate solo DFlash-2 priming on Slot 0.
                    if (free_s != 0 && slots_[0].phase != SLOT_FREE) {
                        slots_[0].df2_primed = false;
                    }

                    lk.lock();
                }

                // Wait cleanly if all slots are idle and queue is empty.
                bool any_active = false;
                for (int s = 0; s < max_batch_; ++s) {
                    if (slots_[s].phase != SLOT_FREE) { any_active = true; break; }
                }
                update_slot_gauges();
                if (!any_active && queue_.empty() && !stop_flag_.load(std::memory_order_acquire)) {
                    qcv_.wait(lk, [&]() {
                        return !queue_.empty() || stop_flag_.load(std::memory_order_acquire);
                    });
                    continue;
                }
            }

            // 3. Chunked-prefill interleaving: advance at most ONE prefilling slot by at most
            //    `g_prefill_batch_chunk` (512..1024) tokens before running active decode steps.
            int pf_slot = -1;
            for (int k = 0; k < max_batch_; ++k) {
                const int s = (pf_rr_ + k) % max_batch_;
                if (slots_[s].phase == SLOT_PREFILL) {
                    pf_slot = s;
                    pf_rr_ = (s + 1) % max_batch_;
                    break;
                }
            }
            if (pf_slot >= 0) {
                SlotCtx& sc = slots_[pf_slot];
                if (sc.job->cancelled.load(std::memory_order_acquire)) {
                    retire_slot(pf_slot, false);
                } else {
                    const auto& ids = sc.job->req.ids;
                    const int nids = (int)ids.size();
                    const int pf_body = nids - 1;
                    // Drop solo DFlash-2 priming if another slot or queued job appeared.
                    if (sc.df2_primed) {
                        bool solo = !queue_nonempty();
                        for (int s = 0; s < max_batch_; ++s)
                            if (s != pf_slot && slots_[s].phase != SLOT_FREE) solo = false;
                        if (!solo) sc.df2_primed = false;
                    }
                    bool pf_ok = true;
                    // v0.3.5: Run Phase-0 vision encoding once before slot prefill begins.
                    if (!sc.vis_encoded) {
                        gx::vis::VisEncodeStats vstats{};
                        std::string verr;
                        if (!run_vision_phase0(E_, sc.vis_imgs, sc.vis_emb, &vstats, verr)) {
                            std::fprintf(stderr, "[serve/batch] slot %d vision Phase-0 failed: %s\n",
                                         pf_slot, verr.c_str());
                            pf_ok = false;
                        } else {
                            sc.vis_encoded = true;
                        }
                    }
                    if (pf_ok && sc.pf_done < pf_body) {
                        bool any_dec = false;
                        for (int s = 0; s < max_batch_; ++s) {
                            if (slots_[s].phase == SLOT_DECODE) { any_dec = true; break; }
                        }
                        int chunk_lim = std::max(g_prefill_batch_chunk, g_prefill_chunk);
                        const int tau = gx::v05::v05_sarathi_tau<gx::ActiveSpec>();
                        if (any_dec && tau > 0) chunk_lim = std::min(chunk_lim, tau);
                        int take = std::min(chunk_lim, pf_body - sc.pf_done);
                        if (sc.ckpt_next_idx < sc.ckpt_targets.size()) {
                            const int next_ck = sc.ckpt_targets[sc.ckpt_next_idx];
                            if (next_ck > sc.pf_done && sc.pf_done + take > next_ck) {
                                take = next_ck - sc.pf_done;
                            }
                        }
                        const bool has_slot_vis = !sc.vis_spans.empty();
                        if (has_slot_vis && !sc.vis_pf_plan.built) {
                            sc.vis_pf_plan.init(pf_body, sc.vis_spans);
                        }
                        const bool mrope_active = has_slot_vis || (sc.mrope_delta != 0) ||
                                                  (sc.mrope_open.blk >= 0);
                        gx::vis::VisPrefillView vis_view{};
                        const gx::vis::VisPrefillView* vis_view_ptr = nullptr;
                        bool chunk_has_imgs = false;
                        if (mrope_active) {
                            vis_view = sc.vis_pf_plan.make_chunk_view(
                                sc.pf_done, take, sc.vis_emb, gx::ActiveSpec::kEmbd,
                                sc.vis_spans, chunk_has_imgs);
                            vis_view_ptr = &vis_view;
                            if (!chunk_has_imgs && !vis_pos_is_mid_image(sc.vis_spans, sc.pf_done)) {
                                gx::vis::mrope_state_at_prefix((size_t)sc.pf_done, sc.vis_spans,
                                                               sc.mrope_delta, sc.mrope_open);
                                mrope_trk_.on_slot_mrope_update(pf_slot, sc.mrope_delta, sc.mrope_open);
                            }
                        }
                        if (sc.df2_primed) {
                            const int win = g_df2.mod.cfg.win;
                            const int fk  = g_df2.mod.cfg.n_taps * g_df2.mod.cfg.H;
                            const int tail_start = std::max(0, pf_body - win);
                            const int ov_a = std::max(sc.pf_done, tail_start);
                            const int ov_b = sc.pf_done + take;
                            const int ov_n = std::max(0, ov_b - ov_a);
                            const bool try_wmma = chunk_has_imgs ||
                                                  (g_prefill_chunk >= 32 && take >= 64 &&
                                                   std::getenv("GX_SERVE_NO_WMMA_PF") == nullptr);
                            bool did_wmma_df2 = false;
                            if (try_wmma && ov_n > 0) {
                                __half* h_tap = nullptr;
                                __half* d_tap = nullptr;
                                GXH(hipSetDevice(E_.c[0].dev));
                                GXH(hipHostMalloc((void**)&h_tap, (size_t)ov_n * (size_t)fk * sizeof(__half),
                                                  hipHostMallocPortable | hipHostMallocMapped));
                                GXH(hipHostGetDevicePointer((void**)&d_tap, h_tap, 0));
                                prefill::pfch::pf_df2_tap_set(
                                    d_tap, ov_a, ov_n, g_df2.mod.cfg.n_taps,
                                    E_.c[0].P.df2_tap_entry, E_.c[0].P.df2_tap_block_input != 0);
                                int prc = 4;
                                {
                                    HistSwapGuard hg(E_.hist, sc.hist);
                                    SlotBindGuard bg(E_, 0);
                                    const int pfc = std::max(32, std::min(take, g_prefill_chunk >= 32 ? g_prefill_chunk : 2048));
                                    prc = prefill::pfch::pf_chunk_run_at(
                                        E_, ids.data() + sc.pf_done, take,
                                        pfc, sc.pf_done, nullptr, vis_view_ptr);
                                }
                                prefill::pfch::pf_df2_tap_clear();
                                if (prc == 0) {
                                    E_.dev_cur_pos = -1;
                                    GXH(hipSetDevice(E_.c[0].dev));
                                    for (int off = 0; off < ov_n; off += gx_df2::kMaxBlock) {
                                        const int B = std::min(gx_df2::kMaxBlock, ov_n - off);
                                        const int64_t nel = (int64_t)B * (int64_t)fk;
                                        df2::k_df2_f16_to_f32<<<tp2::grd(nel, 256), 256, 0, E_.st[0]>>>(
                                            d_tap + (size_t)off * (size_t)fk, g_df2.d_pf_batch_f32, nel);
                                        g_df2.mod.ingest_context(g_df2.d_pf_batch_f32, B, ov_a + off, E_.st[0]);
                                    }
                                    GXH(hipStreamSynchronize(E_.st[0]));
                                    did_wmma_df2 = true;
                                } else {
                                    sc.hist.resize((size_t)sc.pf_done);
                                    if (chunk_has_imgs || prc == 5 || kv_pager_has_io_error()) pf_ok = false;
                                }
                                (void)hipHostFree(h_tap);
                            }
                            if (pf_ok && !did_wmma_df2) {
                                if (ov_n == 0) {
                                    if (mrope_active && !chunk_has_imgs) {
                                        mrope_trk_.bind_single_slot(0);
                                        E_.mrope_host = mrope_trk_.state;
                                        sync_mrope_dev(E_);
                                    }
                                    pf_ok = slot_prefill_chunk(E_, 0, ids.data() + sc.pf_done, take,
                                                               sc.pf_done, sc.hist, true, vis_view_ptr);
                                } else {
                                    // Short text-only prompt or WMMA fallback: ingest DFlash-2 context via T=1 taps.
                                    if (mrope_active) {
                                        mrope_trk_.bind_single_slot(0);
                                        E_.mrope_host = mrope_trk_.state;
                                        sync_mrope_dev(E_);
                                    }
                                    for (int p = sc.pf_done; p < sc.pf_done + take; ++p) {
                                        if (!run_token_slot_graph(E_, 0, ids[(size_t)p], p, sc.hist)) {
                                            pf_ok = false;
                                            break;
                                        }
                                        if (p >= tail_start) {
                                            GXH(hipSetDevice(E_.c[0].dev));
                                            g_df2.mod.ingest_context(g_df2.d_tap_t1, 1, p, E_.st[0]);
                                        }
                                    }
                                }
                            }
                        } else {
                            if (mrope_active && !chunk_has_imgs) {
                                mrope_trk_.bind_single_slot(pf_slot);
                                E_.mrope_host = mrope_trk_.state;
                                sync_mrope_dev(E_);
                            }
                            pf_ok = slot_prefill_chunk(E_, pf_slot, ids.data() + sc.pf_done, take,
                                                       sc.pf_done, sc.hist, true, vis_view_ptr);
                        }
                        if (pf_ok) {
                            sc.pf_done += take;
                            if (mrope_active) {
                                if (sc.pf_done == pf_body) {
                                    sc.mrope_delta = sc.vis_pf_plan.body_end_delta;
                                    sc.mrope_open  = sc.vis_pf_plan.body_end_open;
                                    mrope_trk_.on_slot_mrope_update(pf_slot, sc.mrope_delta, sc.mrope_open);
                                } else if (!vis_pos_is_mid_image(sc.vis_spans, sc.pf_done)) {
                                    gx::vis::mrope_state_at_prefix((size_t)sc.pf_done, sc.vis_spans,
                                                                   sc.mrope_delta, sc.mrope_open);
                                    mrope_trk_.on_slot_mrope_update(pf_slot, sc.mrope_delta, sc.mrope_open);
                                }
                            }
                            while (sc.ckpt_next_idx < sc.ckpt_targets.size() &&
                                   sc.ckpt_targets[sc.ckpt_next_idx] < sc.pf_done) {
                                ++sc.ckpt_next_idx;
                            }
                            if (sc.ckpt_next_idx < sc.ckpt_targets.size() &&
                                sc.pf_done == sc.ckpt_targets[sc.ckpt_next_idx]) {
                                ++sc.ckpt_next_idx;
                                V05SlotCkpt ck;
                                if (slot_capture_ckpt(E_, pf_slot, sc.pf_done, ck)) {
                                    std::lock_guard<std::mutex> mlk(v05_metrics_mu_);
                                    const uint32_t np = (uint32_t)(sc.pf_done >> gx::v05::kPageShift);
                                    if (!v05_pool_.ensure_tokens(pf_slot, (uint32_t)sc.pf_done)) {
                                        (void)v05_radix_.evict_kv_pages(np, v05_pool_);
                                        (void)v05_pool_.ensure_tokens(pf_slot, (uint32_t)sc.pf_done);
                                    }
                                    if (v05_pool_.slot_num_pages(pf_slot) >= np) {
                                        std::vector<uint32_t> pages(np);
                                        for (uint32_t pi = 0u; pi < np; ++pi) {
                                            pages[pi] = v05_pool_.page_at(pf_slot, pi);
                                        }
                                        std::vector<int64_t> pfx_ids(ids.begin(), ids.begin() + sc.pf_done);
                                        const auto pfx_vis = vis_spans_for_prefix(sc.vis_spans, (size_t)sc.pf_done);
                                        const auto ins = v05_radix_.insert_prefix(pfx_ids, pfx_vis, pages, v05_pool_);
                                        const uint32_t nid =
                                            v05_radix_.ensure_node_at_pos(ins.leaf_node_id, (uint32_t)sc.pf_done);
                                        if (nid != gx::v05::kInvalidRadixNode) {
                                            const auto* nd = v05_radix_.get_node(nid);
                                            if (nd && !nd->has_gdn_ckpt) {
                                                std::vector<gx::v05::TierTransferOp> ops;
                                                if (v05_radix_.attach_gdn_checkpoint(
                                                        nid, gx::v05::CheckpointReason::kPromptBoundary, ops)) {
                                                    const auto* nd2 = v05_radix_.get_node(nid);
                                                    if (nd2 && nd2->ckpt_id != 0ull) {
                                                        store_ckpt_lru_locked(nd2->ckpt_id, nid, std::move(ck));
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                            stat_pf_chunks_.fetch_add(1, std::memory_order_relaxed);
                        }
                    }
                    if (!pf_ok) {
                        retire_slot(pf_slot, false);
                    } else if (sc.pf_done == pf_body) {
                        const bool mrope_active = !sc.vis_spans.empty() || (sc.mrope_delta != 0) ||
                                                  (sc.mrope_open.blk >= 0);
                        mrope_trk_.on_slot_mrope_update(pf_slot, sc.mrope_delta, sc.mrope_open);
                        mrope_trk_.bind_single_slot(pf_slot);
                        E_.mrope_host = mrope_trk_.state;
                        sync_mrope_dev(E_);
                        if (!run_token_slot_graph(E_, pf_slot, ids[(size_t)pf_body], pf_body, sc.hist)) {
                            retire_slot(pf_slot, false);
                        } else {
                            if (mrope_active) {
                                std::vector<gx::vis::MropePos3D> tmp_pos;
                                int32_t end_delta = sc.mrope_delta;
                                gx::vis::MropeOpenGrp end_open = sc.mrope_open;
                                gx::vis::build_mrope_positions(pf_body, 1, sc.vis_spans,
                                                               sc.mrope_delta, sc.mrope_open,
                                                               tmp_pos, end_delta, end_open);
                                sc.mrope_delta = end_delta;
                                sc.mrope_open  = end_open;
                                mrope_trk_.on_slot_mrope_update(pf_slot, sc.mrope_delta, sc.mrope_open);
                                mrope_trk_.bind_single_slot(pf_slot);
                                E_.mrope_host = mrope_trk_.state;
                                sync_mrope_dev(E_);
                            }
                            // Embeddings & per-body M-RoPE coords are consumed; release host buffers immediately.
                            sc.vis_emb.clear();
                            sc.vis_emb.shrink_to_fit();
                            sc.vis_imgs.clear();
                            sc.vis_imgs.shrink_to_fit();
                            sc.vis_pf_plan.clear();
                            if (sc.df2_primed) {
                                GXH(hipSetDevice(E_.c[0].dev));
                                g_df2.mod.ingest_context(g_df2.d_tap_t1, 1, pf_body, E_.st[0]);
                                for (int i = 0; i < nids; ++i) {
                                    const int32_t pt = (int32_t)ids[(size_t)i];
                                    g_df2.ngram.push(pt);
                                    df2::df2_note_tok(g_df2, pt, i);
                                }
                            }
                            sc.t_pf_done = std::chrono::steady_clock::now();
                            sc.pos = nids;
                            const int tok0 = sample_t1_slot(sc, sc.pos);
                            if (sc.df2_primed) {
                                g_df2.ngram.push((int32_t)tok0);
                                df2::df2_note_tok(g_df2, (int32_t)tok0, sc.pos);
                            }
                            const EmitRc erc = emit_slot_tok(sc, tok0);
                            if (erc != EMIT_FEED || sc.pos + 2 >= slot_kv_max) {
                                retire_slot(pf_slot, erc != EMIT_GONE);
                            } else {
                                sc.next_tok = tok0;
                                sc.phase = SLOT_DECODE;
                            }
                        }
                    }
                }
            }

            // 4. Decode step for all currently DECODING slots (runs every tick between prefill chunks!).
            int dec_slots[gx::tp2::kMaxBatchSlots];
            int n_dec = 0;
            int n_pf_rem = 0;
            for (int s = 0; s < max_batch_; ++s) {
                if (slots_[s].phase == SLOT_PREFILL) ++n_pf_rem;
                if (slots_[s].phase == SLOT_DECODE) {
                    if (slots_[s].job->cancelled.load(std::memory_order_acquire)) {
                        retire_slot(s, false);
                        continue;
                    }
                    dec_slots[n_dec++] = s;
                }
            }
            update_slot_gauges();
            if (n_dec == 0) continue;

            if (n_dec == 1) {
                // Tier-1 B==1 Zero-Regression Fast Path
                const int s = dec_slots[0];
                SlotCtx& sc = slots_[s];
                mrope_trk_.bind_single_slot(s);
                E_.mrope_host = mrope_trk_.state;
                sync_mrope_dev(E_);
                if (s == 0 && sc.df2_primed && n_pf_rem == 0 && !queue_nonempty() &&
                    sc.pos + tp2::kMaxT < slot_kv_max) {
                    if (!run_df2_window_slot0(sc, slot_kv_max)) {
                        retire_slot(0, false);
                    } else if (sc.phase == SLOT_DECODE) {
                        mrope_trk_.on_slot_decode_advance(0, sc.pos);
                        sc.mrope_open = mrope_trk_.state.slot_open[0];
                    }
                    continue;
                }
                sc.df2_primed = false;
                if (!run_token_slot_graph(E_, s, sc.next_tok, sc.pos, sc.hist)) {
                    retire_slot(s, false);
                    continue;
                }
                sc.pos += 1;
                mrope_trk_.on_slot_decode_advance(s, sc.pos);
                sc.mrope_open = mrope_trk_.state.slot_open[s];
                stat_t1_steps_.fetch_add(1, std::memory_order_relaxed);
                const int tok = sample_t1_slot(sc, sc.pos);
                const EmitRc erc = emit_slot_tok(sc, tok);
                if (erc != EMIT_FEED || sc.pos + 2 >= slot_kv_max) {
                    retire_slot(s, erc != EMIT_GONE);
                } else {
                    sc.next_tok = tok;
                }
            } else {
                // Tier-2 B>=2 Continuous-Batching Decode (v0.6.0-rc2 Bug 3D: single-pass up to B=32
                // MultiSlotDesc; leaves g_active_maxt untouched for DFlash-2 / DDTree spec verify).
                const int step_cap = std::max(
                    1, std::min(max_batch_,
                                std::min(g_ms_maxt,
                                         std::min(E_.c[0].bs.maxt, gx::v05::kMaxActiveDecodeBatch))));
                for (int off = 0; off < n_dec; off += step_cap) {
                    const int sub_n = std::min(step_cap, n_dec - off);
                    if (sub_n == 1) {
                        const int s = dec_slots[off];
                        SlotCtx& sc = slots_[s];
                        sc.df2_primed = false;
                        mrope_trk_.bind_single_slot(s);
                        E_.mrope_host = mrope_trk_.state;
                        sync_mrope_dev(E_);
                        if (!run_token_slot_graph(E_, s, sc.next_tok, sc.pos, sc.hist)) {
                            retire_slot(s, false);
                            continue;
                        }
                        sc.pos += 1;
                        mrope_trk_.on_slot_decode_advance(s, sc.pos);
                        sc.mrope_open = mrope_trk_.state.slot_open[s];
                        stat_t1_steps_.fetch_add(1, std::memory_order_relaxed);
                        const int tok = sample_t1_slot(sc, sc.pos);
                        const EmitRc erc = emit_slot_tok(sc, tok);
                        if (erc != EMIT_FEED || sc.pos + 2 >= slot_kv_max) {
                            retire_slot(s, erc != EMIT_GONE);
                        } else {
                            sc.next_tok = tok;
                        }
                        continue;
                    }
                    E_.mrope_host = mrope_trk_.state;
                    sync_mrope_dev(E_);
                    int64_t toks[gx::tp2::kMaxBatchSlots];
                    int pos_arr[gx::tp2::kMaxBatchSlots];
                    int abs_pos[gx::tp2::kMaxBatchSlots];
                    std::vector<int64_t>* hists[gx::tp2::kMaxBatchSlots];
                    gx_dice::DiceSampleCfg cfgs[gx::tp2::kMaxBatchSlots];
                    for (int i = 0; i < sub_n; ++i) {
                        SlotCtx& sc = slots_[dec_slots[off + i]];
                        sc.df2_primed = false;
                        toks[i]    = sc.next_tok;
                        pos_arr[i] = sc.pos;
                        abs_pos[i] = sc.pos + 1;
                        hists[i]   = &sc.hist;
                        cfgs[i]    = sc.use_dice ? sc.dice_cfg : gx_dice::DiceSampleCfg{};
                    }
                    if (!run_batch_multislot(E_, dec_slots + off, toks, pos_arr, hists, sub_n, true)) {
                        for (int i = 0; i < sub_n; ++i) retire_slot(dec_slots[off + i], false);
                        continue;
                    }
                    stat_batch_steps_.fetch_add(1, std::memory_order_relaxed);
                    int sampled[gx::tp2::kMaxBatchSlots] = {0};
                    bool any_v05_samp = false;
                    for (int i = 0; i < sub_n; ++i) {
                        const SlotCtx& sc = slots_[dec_slots[off + i]];
                        if (!is_pure_greedy(sc.job->req.sp) || !sc.use_dice || sc.schema_masker.active())
                            any_v05_samp = true;
                    }
                    if (any_v05_samp && gx::v05::v05_gpu_sampler_enabled()) {
                        gx::v05::V05DiceCfg vcfgs[gx::tp2::kMaxBatchSlots];
                        gxsrv::SampleParams vsps[gx::tp2::kMaxBatchSlots];
                        int32_t ap32[gx::tp2::kMaxBatchSlots];
                        const gx::v05::SlotPenaltyRingHost* pr_ptrs[gx::tp2::kMaxBatchSlots];
                        const uint32_t* mask_ptrs[gx::tp2::kMaxBatchSlots];
                        for (int i = 0; i < sub_n; ++i) {
                            SlotCtx& sc = slots_[dec_slots[off + i]];
                            vcfgs[i]   = gx::v05::V05DiceCfg::from_sample_params(sc.job->req.sp, sc.dice_cfg.seed);
                            vsps[i]    = sc.job->req.sp;
                            ap32[i]    = (int32_t)abs_pos[i];
                            pr_ptrs[i] = &sc.pen_ring;
                            mask_ptrs[i] = nullptr;
                            if (sc.schema_masker.active()) {
                                ensure_schema_vocab();
                                sc.schema_mask_buf.resize((size_t)v05_schema_vocab_.mask_words, 0u);
                                (void)sc.schema_masker.fill_vocab_bitmask(v05_schema_vocab_, sc.schema_mask_buf.data());
                                mask_ptrs[i] = sc.schema_mask_buf.data();
                            }
                        }
                        if (!v05_gpu_sample_multislot(E_, sub_n, /*from_batch=*/true,
                                                      vcfgs, vsps, ap32, pr_ptrs, mask_ptrs, sampled)) {
                            for (int i = 0; i < sub_n; ++i) retire_slot(dec_slots[off + i], false);
                            continue;
                        }
                    } else {
                        pick_toks_multislot_dice(E_, sub_n, abs_pos, cfgs, sampled, true);
                        for (int i = 0; i < sub_n; ++i) {
                            SlotCtx& sc = slots_[dec_slots[off + i]];
                            if (!sc.use_dice) {
                                read_logits_batch_row(E_, i, scratch_logits_);
                                sampled[i] = sc.samp.sample(scratch_logits_, sc.job->req.sp, sc.counts);
                            }
                        }
                    }
                    for (int i = 0; i < sub_n; ++i) {
                        SlotCtx& sc = slots_[dec_slots[off + i]];
                        sc.pos += 1;
                        mrope_trk_.on_slot_decode_advance(dec_slots[off + i], sc.pos);
                        sc.mrope_open = mrope_trk_.state.slot_open[dec_slots[off + i]];
                        const EmitRc erc = emit_slot_tok(sc, sampled[i]);
                        if (erc != EMIT_FEED || sc.pos + 2 >= slot_kv_max) {
                            retire_slot(dec_slots[off + i], erc != EMIT_GONE);
                        } else {
                            sc.next_tok = sampled[i];
                        }
                    }
                }
            }
        }

        // Shutdown: cleanly finish any remaining active slots.
        for (int s = 0; s < max_batch_; ++s) {
            if (slots_[s].phase != SLOT_FREE) retire_slot(s, false);
        }
        update_slot_gauges();
    }
};

static void handle_completion_batch(Engine& E, ContBatchScheduler& sched, int fd,
                                    const HttpReq& hr, bool chat) {
    JValue root;
    std::string err;
    if (!json_parse(hr.body, root, err)) {
        send_json(fd, 400, std::string("{\"error\":") + jstr("bad JSON: " + err) + "}");
        return;
    }
    GenReq req;
    if (!parse_common(root, req, err)) {
        send_json(fd, 400, std::string("{\"error\":") + jstr(err) + "}");
        return;
    }
    if (chat) {
        if (!chat_tokens(root, req, err)) {
            send_json(fd, 400, std::string("{\"error\":") +
                                   jstr(err.empty() ? std::string("messages[] is required") : err) +
                                   "}");
            return;
        }
    } else {
        const JValue* p = root.find("prompt");
        std::string text;
        if (p != nullptr && p->kind == JValue::kStr) text = p->str;
        else if (p != nullptr && p->kind == JValue::kArr) {
            for (const JValue& s : p->arr)
                if (s.kind == JValue::kStr) text += s.str;
        }
        req.ids = g_prompt_lru.encode(g_tok, text, true);
    }
    if (req.ids.empty()) {
        send_json(fd, 400, "{\"error\":\"empty prompt\"}");
        return;
    }
    if (!kv_fits_or_die(E, req.ids.size() + (size_t)req.max_tokens + 8, "serve batch request")) {
        send_json(fd, 400, "{\"error\":\"prompt+max_tokens exceeds per-slot KV capacity (raise --max-context)\"}");
        return;
    }
    const std::string id = now_id();
    const std::string model = g_cfg.pack;
    auto job = std::make_shared<BatchJob>(req);
    sched.enqueue(job);

    if (req.stream) {
        if (!send_sse_head(fd)) {
            job->cancelled.store(true, std::memory_order_release);
            sched.notify();
            return;
        }
        OutParser sparser;
        std::vector<ParsedToolCall> s_tcs;
        auto emit_ev = [&](const OutEvent& ev) -> bool {
            for (const ParsedToolCall& tc : ev.tool_calls) s_tcs.push_back(tc);
            bool alive = true;
            if (!ev.reasoning.empty())
                alive = sse_data(fd, "{\"id\":" + jstr(id) +
                                         ",\"object\":\"chat.completion.chunk\",\"created\":0,\"model\":" +
                                         jstr(model) + ",\"choices\":[{\"index\":0,\"delta\":{\"reasoning_content\":" +
                                         jstr(ev.reasoning) + "},\"finish_reason\":null}]}");
            if (alive && !ev.content.empty())
                alive = sse_data(fd, "{\"id\":" + jstr(id) +
                                         ",\"object\":\"chat.completion.chunk\",\"created\":0,\"model\":" +
                                         jstr(model) + ",\"choices\":[{\"index\":0,\"delta\":{\"content\":" +
                                         jstr(ev.content) + "},\"finish_reason\":null}]}");
            if (alive && !ev.tool_calls.empty())
                alive = sse_data(fd, "{\"id\":" + jstr(id) +
                                         ",\"object\":\"chat.completion.chunk\",\"created\":0,\"model\":" +
                                         jstr(model) + ",\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":" +
                                         tool_calls_json(ev.tool_calls, true) + "},\"finish_reason\":null}]}");
            return alive;
        };
        bool client_alive = true;
        while (client_alive) {
            std::deque<std::string> batch_deltas;
            bool is_done = false;
            {
                std::unique_lock<std::mutex> lk(job->mu);
                job->cv.wait_for(lk, std::chrono::milliseconds(200), [&]() {
                    return !job->deltas.empty() || job->done;
                });
                batch_deltas.swap(job->deltas);
                is_done = job->done;
            }
            for (const std::string& d : batch_deltas) {
                if (!chat) {
                    client_alive = sse_data(fd, "{\"id\":" + jstr(id) +
                                                    ",\"object\":\"text_completion\",\"created\":0,\"model\":" +
                                                    jstr(model) + ",\"choices\":[{\"index\":0,\"text\":" + jstr(d) +
                                                    ",\"finish_reason\":null}]}");
                } else {
                    client_alive = emit_ev(feed_chat_delta(sparser, d, req.is_json_response_format));
                }
                if (!client_alive) break;
            }
            if (!client_alive) {
                job->cancelled.store(true, std::memory_order_release);
                sched.notify();
                return;
            }
            if (is_done) break;
            if (batch_deltas.empty() && sock_peer_closed(fd)) {
                job->cancelled.store(true, std::memory_order_release);
                sched.notify();
                return;
            }
        }
        bool ok = false;
        GenResult res;
        {
            std::lock_guard<std::mutex> lk(job->mu);
            ok = job->ok;
            res = job->res;
        }
        if (ok && chat) (void)emit_ev(flush_chat_parser(sparser, req.is_json_response_format));
        if (!ok) {
            sse_data(fd, "{\"error\":\"generation failed\"}");
        } else {
            char tb[320], sb[64];
            sb[0] = 0;
            if (res.spec_win > 0)
                std::snprintf(sb, sizeof sb, ",\"spec_acc_per_win\":%.2f",
                              (double)res.spec_acc / (double)res.spec_win);
            std::snprintf(tb, sizeof tb,
                          ",\"usage\":{\"prompt_tokens\":%d,\"completion_tokens\":%d,\"total_tokens\":%d,"
                          "\"prompt_tokens_cached\":%d},\"timings\":{\"prefill_ms\":%.3f,\"decode_ms\":%.3f,"
                          "\"tok_per_s\":%.3f%s}",
                          res.prompt_tokens, (int)res.ids.size(), res.prompt_tokens + (int)res.ids.size(),
                          res.reused, res.prefill_ms, res.decode_ms,
                          res.decode_ms > 0 ? (1000.0 * (double)res.ids.size() / res.decode_ms) : 0.0, sb);
            std::string fin;
            if (chat) {
                fin = "{\"id\":" + jstr(id) + ",\"object\":\"chat.completion.chunk\",\"created\":0,\"model\":" +
                      jstr(model) + ",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":" +
                      jstr(!s_tcs.empty() ? "tool_calls" : (res.finish == 0 ? "length" : "stop")) + "}]" +
                      tb + "}";
            } else {
                fin = "{\"id\":" + jstr(id) + ",\"object\":\"text_completion\",\"created\":0,\"model\":" +
                      jstr(model) + ",\"choices\":[{\"index\":0,\"text\":\"\",\"finish_reason\":" +
                      jstr(res.finish == 0 ? "length" : "stop") + "}]" + tb + "}";
            }
            sse_data(fd, fin);
        }
        sse_data(fd, "[DONE]");
        return;
    }

    // Non-streaming wait with periodic client disconnect polling.
    while (true) {
        bool is_done = false;
        {
            std::unique_lock<std::mutex> lk(job->mu);
            job->cv.wait_for(lk, std::chrono::milliseconds(200), [&]() { return job->done; });
            is_done = job->done;
        }
        if (is_done) break;
        if (sock_peer_closed(fd)) {
            job->cancelled.store(true, std::memory_order_release);
            sched.notify();
            return;
        }
    }
    bool ok = false;
    GenResult res;
    {
        std::lock_guard<std::mutex> lk(job->mu);
        ok = job->ok;
        res = job->res;
    }
    if (!ok) {
        send_json(fd, 500, "{\"error\":\"generation failed\"}");
        return;
    }
    char tb[320], sb[64];
    sb[0] = 0;
    if (res.spec_win > 0)
        std::snprintf(sb, sizeof sb, ",\"spec_acc_per_win\":%.2f",
                      (double)res.spec_acc / (double)res.spec_win);
    std::snprintf(tb, sizeof tb,
                  "\"usage\":{\"prompt_tokens\":%d,\"completion_tokens\":%d,\"total_tokens\":%d,"
                  "\"prompt_tokens_cached\":%d},\"timings\":{\"prefill_ms\":%.3f,\"decode_ms\":%.3f,"
                  "\"tok_per_s\":%.3f%s}",
                  res.prompt_tokens, (int)res.ids.size(), res.prompt_tokens + (int)res.ids.size(), res.reused,
                  res.prefill_ms, res.decode_ms,
                  res.decode_ms > 0 ? (1000.0 * (double)res.ids.size() / res.decode_ms) : 0.0, sb);
    std::string body;
    if (chat) {
        OutParser nparser;
        OutEvent ev = feed_chat_delta(nparser, res.text, req.is_json_response_format);
        const OutEvent tl = flush_chat_parser(nparser, req.is_json_response_format);
        ev.content += tl.content;
        ev.reasoning += tl.reasoning;
        for (const ParsedToolCall& tc : tl.tool_calls) ev.tool_calls.push_back(tc);
        std::string msg = "{\"role\":\"assistant\",\"content\":" +
                          (ev.content.empty() && !ev.tool_calls.empty() ? std::string("null")
                                                                       : jstr(ev.content));
        if (!ev.reasoning.empty()) msg += ",\"reasoning_content\":" + jstr(ev.reasoning);
        if (!ev.tool_calls.empty()) {
            msg += ",\"tool_calls\":[";
            for (size_t i = 0; i < ev.tool_calls.size(); ++i) {
                if (i) msg += ",";
                msg += "{\"id\":" + jstr(ev.tool_calls[i].id) + ",\"type\":\"function\",\"function\":{\"name\":" +
                       jstr(ev.tool_calls[i].name) + ",\"arguments\":" + jstr(ev.tool_calls[i].arguments) + "}}";
            }
            msg += "]";
        }
        msg += "}";
        body = "{\"id\":" + jstr(id) + ",\"object\":\"chat.completion\",\"created\":0,\"model\":" + jstr(model) +
               ",\"choices\":[{\"index\":0,\"message\":" + msg + ",\"finish_reason\":" +
               jstr(!ev.tool_calls.empty() ? "tool_calls" : (res.finish == 0 ? "length" : "stop")) + "}]," + tb + "}";
    } else {
        body = "{\"id\":" + jstr(id) + ",\"object\":\"text_completion\",\"created\":0,\"model\":" + jstr(model) +
               ",\"choices\":[{\"index\":0,\"text\":" + jstr(res.text) + ",\"finish_reason\":" +
               jstr(res.finish == 0 ? "length" : "stop") + "}]," + tb + "}";
    }
    send_json(fd, 200, body);
}

static int serve_main(Engine& E, const std::string& host, int port) {
    PrefixCache pc;
    // snapshot: only when there is VRAM headroom for the ~148 MB/card BatchSnap
    {
        size_t fr = 0, tot = 0;
        int ok = 1;
        for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
            GXH(hipSetDevice(E.c[r].dev));
            GXH(hipMemGetInfo(&fr, &tot));
            if (fr < (size_t)1024 * 1024 * 1024) ok = 0;
        }
        g_cfg.snap_enabled = (ok != 0);
    }
    g_cfg.kv_i8 = E.c[0].P.kv_i8 != 0;
    g_cfg.max_ctx = E.c[0].P.kv_max;
    g_cfg.idx_on = E.c[0].P.idx_on;
    g_cfg.spec = g_spec;
    g_cfg.mtp = mtp::mtp_ready(g_mtp);
    g_cfg.df2 = df2::df2_ready(g_df2);
    g_cfg.max_batch = E.max_batch;
    g_prompt_lru.configure_for_batch(static_cast<size_t>(E.max_batch > 0 ? E.max_batch : 1));
    g_cfg.port = port;
    const char* kv_label = (E.c[0].P.kv_i8 == 2) ? "nvfp4" : (E.c[0].P.kv_i8 ? "int8" : "fp16");
    if (!g_kv_cache_dir.empty() || g_kv_ram_cache_bytes > 0) {
        if (E.c[0].P.kv_i8 == 0) {
            std::printf("serve: --kv-cache-dir/--kv-ram-cache-* ignored (needs --kv int8 or nvfp4)\n");
        } else if (!g_nvme_store.init(g_kv_cache_dir, g_kv_cache_slots, g_cfg.pack, false,
                                      g_kv_disk_budget_bytes, E.c[0].P.kv_i8,
                                      g_kv_ram_cache_bytes, g_kv_ttl_days)) {
            g_nvme_on_reset_cb = nullptr;
            std::printf("serve: kv cache disabled (%s)\n",
                        g_kv_cache_dir.empty() ? "ram-only" : g_kv_cache_dir.c_str());
        } else {
            g_nvme_on_reset_cb = []() { g_nvme_store.on_reset(); };
        }
    }
    if (!g_gexec[0]) p2p_capture(E);
    std::printf("serve: %s:%d pack %s kv %s max_context %d indexer %d mtp %d df2 %d spec %d max_batch %d snap %d\n",
                host.c_str(), port, g_cfg.pack.c_str(), kv_label, g_cfg.max_ctx,
                g_cfg.idx_on, (int)g_cfg.mtp, (int)g_cfg.df2, g_cfg.spec, g_cfg.max_batch,
                (int)g_cfg.snap_enabled);
    std::fflush(stdout);

    ::signal(SIGPIPE, SIG_IGN);
    const int srv = ::socket(AF_INET, SOCK_STREAM, 0);
    if (srv < 0) { std::printf("!! socket: %s\n", std::strerror(errno)); return 4; }
    int one = 1;
    ::setsockopt(srv, SOL_SOCKET, SO_REUSEADDR, &one, sizeof one);
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons((uint16_t)port);
    addr.sin_addr.s_addr = (host == "0.0.0.0") ? INADDR_ANY : ::inet_addr(host.c_str());
    if (::bind(srv, (sockaddr*)&addr, sizeof addr) != 0) {
        std::printf("!! bind %s:%d: %s\n", host.c_str(), port, std::strerror(errno));
        ::close(srv);
        return 4;
    }
    if (::listen(srv, 16) != 0) {
        std::printf("!! listen: %s\n", std::strerror(errno));
        ::close(srv);
        return 4;
    }
    std::printf("serve: listening on http://%s:%d (ready)\n", host.c_str(), port);
    std::fflush(stdout);
    static std::atomic<bool> stop{false};
    static int srv_fd = -1;
    stop.store(false);
    srv_fd = srv;
    auto on_sig = [](int) {
        stop.store(true);
        ::shutdown(srv_fd, SHUT_RDWR);
        ::close(srv_fd);
    };
    ::signal(SIGINT, on_sig);
    ::signal(SIGTERM, on_sig);

    std::unique_ptr<ContBatchScheduler> sched;
    if (E.max_batch > 1) {
        sched = std::make_unique<ContBatchScheduler>(E);
        sched->start();
    }
    auto build_health = [&]() -> std::string {
        std::string b = "{\"status\":\"ok\",\"pack\":" + jstr(g_cfg.pack) +
                        ",\"kv_mode\":" + jstr(kv_label) +
                        ",\"max_context\":" + jnum((double)g_cfg.max_ctx) +
                        ",\"qsa_indexer\":" + jnum((double)g_cfg.idx_on) +
                        ",\"mtp\":" + jbool(g_cfg.mtp) + ",\"df2\":" + jbool(g_cfg.df2) +
                        ",\"spec\":" + jnum((double)g_cfg.spec) +
                        ",\"max_batch\":" + jnum((double)g_cfg.max_batch) +
                        ",\"prefix_cache\":{\"live\":" + jnum((double)g_cfg.pre_total) +
                        ",\"reused\":" + jnum((double)g_cfg.pre_reused) + "}" +
                        ",\"kv_cache\":{\"enabled\":" + jbool(g_nvme_store.enabled()) +
                        ",\"dir\":" + jstr(g_nvme_store.dir) +
                        ",\"sessions\":" + jnum((double)g_nvme_store.slots.size()) +
                        ",\"saves\":" + jnum((double)g_nvme_store.stats.saves) +
                        ",\"loads\":" + jnum((double)g_nvme_store.stats.loads) +
                        ",\"hits\":" + jnum((double)g_nvme_store.stats.hits) +
                        ",\"switches\":" + jnum((double)g_nvme_store.stats.switches) +
                        ",\"ram_cache_enabled\":" + jbool(g_nvme_store.ram_cache_enabled()) +
                        ",\"ram_budget_bytes\":" + jnum((double)g_nvme_store.ram_budget_bytes) +
                        ",\"ram_used_bytes\":" + jnum((double)g_nvme_store.ram_used_bytes) +
                        ",\"ram_hits\":" + jnum((double)g_nvme_store.stats.ram_hits) +
                        ",\"disk_hits\":" + jnum((double)g_nvme_store.stats.disk_hits) +
                        ",\"disk_reads\":" + jnum((double)g_nvme_store.stats.disk_reads) +
                        ",\"ram_evictions\":" + jnum((double)g_nvme_store.stats.ram_evictions) +
                        ",\"async_pending\":" + jnum((double)g_nvme_store.async_pending_jobs()) +
                        ",\"async_flushed\":" + jnum((double)g_nvme_store.async_flushed_jobs()) +
                        ",\"io_err\":" + jnum((double)g_nvme_store.io_error()) +
                        ",\"direct_io\":" + jbool(g_nvme_store.is_direct_io()) +
                        ",\"kvdat_bytes_written\":" + jnum((double)g_nvme_store.stats.kvdat_bytes_written) +
                        ",\"meta_bytes_written\":" + jnum((double)g_nvme_store.stats.meta_bytes_written) +
                        ",\"disk_bytes\":" + jnum((double)g_nvme_store.total_disk_bytes()) +
                        ",\"disk_budget_bytes\":" + std::to_string((unsigned long long)g_nvme_store.disk_budget_bytes) +
                        ",\"ttl_days\":" + std::to_string(g_nvme_store.ttl_days) +
                        ",\"pruned_sessions\":" + std::to_string((unsigned long long)g_nvme_store.stats.pruned_sessions) +
                        ",\"pruned_bytes\":" + std::to_string((unsigned long long)g_nvme_store.stats.pruned_bytes) +
                        ",\"pages_reused\":" + jnum((double)g_nvme_store.stats.pages_reused) +
                        ",\"pages_written\":" + jnum((double)g_nvme_store.stats.pages_written) +
                        ",\"last_save_ms\":" + jnum(g_nvme_store.stats.last_save_ms) +
                        ",\"last_load_ms\":" + jnum(g_nvme_store.stats.last_load_ms) +
                        ",\"last_load_source\":" + jstr(g_nvme_store.stats.last_load_from_ram ? "ram" : "disk") + "}" +
                        ",\"prefill\":" + jstr(g_prefill_chunk >= 32 && std::getenv("GX_SERVE_NO_WMMA_PF") == nullptr
                                                    ? ("wmma chunked (C=" + std::to_string(g_prefill_chunk) + ")")
                                                    : std::string("batched T<=8 (bit-exact)")) +
                        ",\"tail_replay\":{\"slots\":" + jnum((double)TailReplayCache::inst().slot_count()) +
                        ",\"max_slots\":" + jnum((double)TailReplayCache::inst().max_slots_val()) +
                        ",\"stride\":" + jnum((double)TailReplayCache::inst().stride_val()) +
                        ",\"captures\":" + jnum((double)TailReplayCache::inst().stats.captures) +
                        ",\"hits\":" + jnum((double)TailReplayCache::inst().stats.hits) +
                        ",\"tokens_saved\":" + jnum((double)TailReplayCache::inst().stats.tokens_saved) +
                        "}";
        if (sched) {
            const ContBatchStats cs = sched->stats();
            b += ",\"continuous_batching\":{\"enabled\":true,\"max_batch\":" + jnum((double)cs.max_batch) +
                 ",\"active_slots\":" + jnum((double)cs.active_slots) +
                 ",\"prefilling_slots\":" + jnum((double)cs.prefilling_slots) +
                 ",\"decoding_slots\":" + jnum((double)cs.decoding_slots) +
                 ",\"queued_requests\":" + jnum((double)cs.queued_requests) +
                 ",\"total_t1_steps\":" + jnum((double)cs.total_t1_steps) +
                 ",\"total_batch_steps\":" + jnum((double)cs.total_batch_steps) +
                 ",\"total_prefill_chunks\":" + jnum((double)cs.total_prefill_chunks) +
                 ",\"total_cancelled\":" + jnum((double)cs.total_cancelled) + "}";
        } else {
            b += ",\"continuous_batching\":{\"enabled\":false,\"max_batch\":1}";
        }
        {
            uint64_t t3_rd = 0, t2_hit = 0, t3_fl = 0, t2_dfl = 0, t3_nfl = 0;
            uint64_t t3_wc = 0, t3_wb = 0, t3_dw = 0;
            uint32_t t3_ie = 0;
            bool t3_on = false;
            bool t3_dram_only = false;
            for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
                if (!g_kv_pager[r]) continue;
                t3_on = true;
                if (g_kv_pager[r]->dram_only) t3_dram_only = true;
                t3_rd += g_kv_pager[r]->stats.t3_nvme_reads.load(std::memory_order_relaxed);
                t2_hit += g_kv_pager[r]->stats.t2_dram_hits.load(std::memory_order_relaxed);
                t3_fl += g_kv_pager[r]->stats.t3_flushes.load(std::memory_order_relaxed);
                t2_dfl += g_kv_pager[r]->stats.t2_dram_flushes.load(std::memory_order_relaxed);
                t3_nfl += g_kv_pager[r]->stats.t3_flushes_nvme.load(std::memory_order_relaxed);
                t3_wc += g_kv_pager[r]->stats.pwrite_calls.load(std::memory_order_relaxed);
                t3_wb += g_kv_pager[r]->stats.pwrite_bytes.load(std::memory_order_relaxed);
                t3_dw += g_kv_pager[r]->stats.duplicate_page_writes.load(std::memory_order_relaxed);
                if (g_kv_pager[r]->has_io_error()) t3_ie = 1;
            }
            b += ",\"kv_tier3\":{\"enabled\":" + jbool(t3_on) +
                 ",\"dram_only\":" + jbool(t3_dram_only) +
                 ",\"t2_dram_hits\":" + jnum((double)t2_hit) +
                 ",\"t3_nvme_reads\":" + jnum((double)t3_rd) +
                 ",\"flushes\":" + jnum((double)t3_fl) +
                 ",\"t3_flushes\":" + jnum((double)t3_fl) +
                 ",\"t2_dram_flushes\":" + jnum((double)t2_dfl) +
                 ",\"t3_flushes_nvme\":" + jnum((double)t3_nfl) +
                 ",\"pwrite_calls\":" + jnum((double)t3_wc) +
                 ",\"pwrite_bytes\":" + jnum((double)t3_wb) +
                 ",\"dup_writes\":" + jnum((double)t3_dw) +
                 ",\"io_err\":" + jnum((double)t3_ie) + "}" +
                 ",\"vision\":{\"enabled\":" + jbool(g_vis_engine.is_loaded()) +
                 ",\"residency\":" + jstr(gx::vis::residency_mode_name(g_vis_engine.active_mode())) +
                 ",\"out_dim\":" + jnum((double)(g_vis_engine.is_loaded() ? g_vis_engine.meta().out_dim : 0)) + "}" +
                 ",\"v050\":{\"prefix_cache\":" + jbool(gx::v05::v05_prefix_cache_enabled()) +
                 ",\"prefix_ssm_bf16\":" + jbool(gx::v05::v05_prefix_ssm_bf16_enabled()) +
                 ",\"gpu_sampler\":" + jbool(gx::v05::v05_gpu_sampler_enabled()) +
                 ",\"serve_spec_mode\":" + jnum((double)gx::v05::v05_serve_spec_mode()) +
                 ",\"sarathi_tau\":" + jnum((double)gx::v05::v05_sarathi_tau<gx::ActiveSpec>()) +
                 ",\"hetero_moe\":" + jbool(gx::v05::v05_hetero_moe_enabled()) +
                 ",\"dual_nvme_ro\":" + jbool(g_v05_dual_nvme_striper.secondary_active()) +
                 ",\"max_logical_slots\":" + jnum((double)gx::v05::kMaxLogicalSlots) + "}}";
        }
        return b;
    };

    std::mutex conn_mu;
    std::condition_variable conn_cv;
    int active_conns = 0;

    while (!stop.load()) {
        sockaddr_in cli{};
        socklen_t cl = sizeof cli;
        const int fd = ::accept(srv, (sockaddr*)&cli, &cl);
        if (fd < 0) {
            if (stop.load()) break;
            continue;
        }
        int nd = 1;
        ::setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &nd, sizeof nd);
        timeval tv{600, 0};
        ::setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof tv);
        if (sched) {
            {
                std::lock_guard<std::mutex> lk(conn_mu);
                ++active_conns;
            }
            std::thread([&, fd]() {
                HttpReq hr;
                if (read_request(fd, hr)) {
                    if (hr.method == "OPTIONS") {
                        send_json(fd, 200, "{}");
                    } else if (hr.method == "GET" && (hr.path == "/health" || hr.path == "/v1/health")) {
                        send_json(fd, 200, build_health());
                    } else if (hr.method == "GET" && hr.path == "/metrics") {
                        send_text_plain(fd, 200, sched->prometheus_metrics());
                    } else if (hr.method == "GET" && hr.path == "/v1/models") {
                        send_json(fd, 200, "{\"object\":\"list\",\"data\":[{\"id\":" + jstr(g_cfg.pack) +
                                               ",\"object\":\"model\",\"owned_by\":\"gfx11-engine\",\"context_length\":" +
                                               jnum((double)g_cfg.max_ctx) + "}]}");
                    } else if (hr.method == "POST" && hr.path == "/v1/chat/completions") {
                        handle_completion_batch(E, *sched, fd, hr, true);
                    } else if (hr.method == "POST" && hr.path == "/v1/completions") {
                        handle_completion_batch(E, *sched, fd, hr, false);
                    } else {
                        send_json(fd, 400, "{\"error\":\"unknown path\"}");
                    }
                }
                ::shutdown(fd, SHUT_RDWR);
                ::close(fd);
                {
                    std::lock_guard<std::mutex> lk(conn_mu);
                    --active_conns;
                }
                conn_cv.notify_all();
            }).detach();
            continue;
        }
        HttpReq hr;
        if (read_request(fd, hr)) {
            if (hr.method == "OPTIONS") {
                send_json(fd, 200, "{}");
            } else if (hr.method == "GET" && (hr.path == "/health" || hr.path == "/v1/health")) {
                send_json(fd, 200, build_health());
            } else if (hr.method == "GET" && hr.path == "/metrics") {
                gx::v05::HybridRadixCache solo_rc;
                send_text_plain(fd, 200, solo_rc.format_prometheus_metrics(nullptr));
            } else if (hr.method == "GET" && hr.path == "/v1/models") {
                send_json(fd, 200, "{\"object\":\"list\",\"data\":[{\"id\":" + jstr(g_cfg.pack) +
                                       ",\"object\":\"model\",\"owned_by\":\"gfx11-engine\",\"context_length\":" +
                                       jnum((double)g_cfg.max_ctx) + "}]}");
            } else if (hr.method == "POST" && hr.path == "/v1/chat/completions") {
                std::lock_guard<std::mutex> lk(g_engine_mu);
                handle_completion(E, pc, fd, hr, true);
            } else if (hr.method == "POST" && hr.path == "/v1/completions") {
                std::lock_guard<std::mutex> lk(g_engine_mu);
                handle_completion(E, pc, fd, hr, false);
            } else {
                send_json(fd, 400, "{\"error\":\"unknown path\"}");
            }
        }
        ::shutdown(fd, SHUT_RDWR);
        ::close(fd);
    }
    if (sched) {
        sched->stop();
        std::unique_lock<std::mutex> lk(conn_mu);
        conn_cv.wait(lk, [&]() { return active_conns == 0; });
    }
    if (g_nvme_store.enabled() && pc.live.size() >= 64 && pc.live_vis.empty()) {
        double ms = 0.0;
        if (g_nvme_store.save_session(E, pc.live, &ms))
            std::printf("serve: shutdown save %zu tokens in %.1f ms\n", pc.live.size(), ms);
    }
    g_nvme_store.shutdown();
    g_v05_samp_arena.free_all(E);
    g_v05_dual_nvme_striper.close_secondary();
    serve_snap_free(E);
    serve_R_pin_free();
    std::printf("serve: shutting down\n");
    return 0;
}

#endif  // !defined(GX_HTTP_SERVER_MM_HOST_UNIT)

}  // namespace gxsrv
