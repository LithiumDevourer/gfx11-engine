// tokenizer.hpp - native GGUF byte-level BPE tokenizer + Qwen ChatML formatter (§44.29 Phase 4C).
//
// Everything here is parsed straight from the checkpoint's own GGUF metadata (shard 1): the vocab
// array, the merge ranks, the per-token types and the special-token ids.  No HF, no python, no
// external C++ libraries - the engine has to be able to serve a prompt with nothing but the pack.
//
// The model family is Qwen3.8-Flash (GPT-2 style byte-level BPE with a Qwen2 pre-tokenizer).  The
// byte<->unicode table below is the canonical GPT-2 one: each of the 256 bytes maps to a printable
// codepoint so that a "word" is a valid UTF-8 string, and the vocab's strings are those codepoints.
#pragma once

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "../loader/gguf_pack.hpp"
#include "../vision/vis_types.hpp"

namespace gxsrv {

// ------------------------------------------------------------------ GPT-2 byte <-> unicode table
struct ByteMap {
    std::string b2u[256];      // byte -> utf-8 encoding of its mapped codepoint
    int         u2b[65536];    // mapped codepoint -> byte (-1 = not mapped)

    ByteMap() {
        for (int i = 0; i < 65536; ++i) u2b[i] = -1;
        int n = 0;
        for (int b = 0; b < 256; ++b) {
            const bool printable = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255);
            const int cp = printable ? b : (256 + n++);
            b2u[b] = utf8_of(cp);
            u2b[cp] = b;
        }
    }
    static std::string utf8_of(int cp) {
        std::string s;
        if (cp < 0x80) {
            s.push_back((char)cp);
        } else if (cp < 0x800) {
            s.push_back((char)(0xC0 | (cp >> 6)));
            s.push_back((char)(0x80 | (cp & 0x3F)));
        } else {
            s.push_back((char)(0xE0 | (cp >> 12)));
            s.push_back((char)(0x80 | ((cp >> 6) & 0x3F)));
            s.push_back((char)(0x80 | (cp & 0x3F)));
        }
        return s;
    }
};

inline const ByteMap& byte_map() {
    static ByteMap m;
    return m;
}

// Decode one UTF-8 codepoint at s[i]; advances i.  Returns -1 for a malformed byte and consumes 1.
inline int utf8_next(const std::string& s, size_t& i) {
    const unsigned char c = (unsigned char)s[i];
    if (c < 0x80) { ++i; return (int)c; }
    int need = 0, cp = 0;
    if ((c & 0xE0) == 0xC0) { need = 1; cp = c & 0x1F; }
    else if ((c & 0xF0) == 0xE0) { need = 2; cp = c & 0x0F; }
    else if ((c & 0xF8) == 0xF0) { need = 3; cp = c & 0x07; }
    else { ++i; return -1; }
    if (i + (size_t)need >= s.size() + 0) {
        // truncated tail
    }
    for (int k = 1; k <= need; ++k) {
        if (i + (size_t)k >= s.size()) { i = s.size(); return -1; }
        const unsigned char cc = (unsigned char)s[i + (size_t)k];
        if ((cc & 0xC0) != 0x80) { ++i; return -1; }
        cp = (cp << 6) | (cc & 0x3F);
    }
    i += (size_t)need + 1;
    return cp;
}

// Mapped-codepoint string -> raw bytes (the inverse of the vocab encoding).
inline std::string unmap_to_bytes(const std::string& mapped) {
    const ByteMap& m = byte_map();
    std::string out;
    out.reserve(mapped.size());
    size_t i = 0;
    while (i < mapped.size()) {
        const size_t at = i;
        const int cp = utf8_next(mapped, i);
        if (cp >= 0 && cp < 65536 && m.u2b[cp] >= 0) out.push_back((char)m.u2b[cp]);
        else out.append(mapped, at, i - at);   // not a mapped codepoint: keep the bytes verbatim
    }
    return out;
}

// ------------------------------------------------------------------ character classes
inline bool is_space_cp(int cp) {
    return cp == ' ' || cp == '\t' || cp == '\n' || cp == '\r' || cp == 0x0B || cp == 0x0C ||
           cp == 0xA0 || cp == 0x1680 || (cp >= 0x2000 && cp <= 0x200A) || cp == 0x2028 ||
           cp == 0x2029 || cp == 0x202F || cp == 0x205F || cp == 0x3000;
}
inline bool is_digit_cp(int cp) { return cp >= '0' && cp <= '9'; }
inline bool is_symbol_cp(int cp) {
    if (cp < 0x80) return false;
    if (cp >= 0x1F000 && cp <= 0x1FAFF) return true;   // emoji / pictographs
    if (cp >= 0x2600 && cp <= 0x27BF) return true;     // misc symbols / dingbats
    if (cp >= 0x2190 && cp <= 0x2BFF) return true;     // arrows, math, misc symbols
    if (cp >= 0x2000 && cp <= 0x206F) return true;     // general punctuation
    if (cp == 0xFE0E || cp == 0xFE0F || cp == 0x200D) return true;
    return false;
}
inline bool is_letter_cp(int cp) {
    if (cp < 0x80) return (cp >= 'a' && cp <= 'z') || (cp >= 'A' && cp <= 'Z');
    if (is_space_cp(cp) || is_symbol_cp(cp)) return false;
    return true;   // accents, Greek/Cyrillic, CJK, Hangul, ...
}

// ------------------------------------------------------------------ tokenizer
struct Tokenizer {
    std::vector<std::string> id2raw;                     // id -> raw bytes (specials kept literal)
    std::unordered_map<std::string, int> raw2id;         // raw bytes -> id
    std::unordered_map<std::string, int> merge_rank;     // "a\0b" -> rank
    std::vector<uint8_t> id_is_special;                  // 1 = control / user-defined
    std::vector<std::pair<std::string, int>> specials;   // longest-first (raw bytes, id)
    int eos_id = -1, bos_id = -1, im_end_id = -1, im_start_id = -1, endoftext_id = -1;
    int vision_start_id = gx::vis::kTokVisionStart;
    int vision_end_id   = gx::vis::kTokVisionEnd;
    int image_pad_id    = gx::vis::kTokImagePad;
    int video_pad_id    = gx::vis::kTokVideoPad;
    int n_vocab = 0;
    std::string pre_type;                                // GGUF tokenizer.ggml.pre
    bool is_tekken_num3 = false;                         // v0.6.0 NemoChonk tekken-num3 (3-digit split)

    // ---- loading
    bool load_from_meta(const std::string& path, std::string& err) {
        gx::GgufFile f;
        f.path = path;
        if (!f.parse(err)) return false;
        const gx::GgufValue* toks = f.find("tokenizer.ggml.tokens");
        if (toks == nullptr || toks->kind != gx::GgufValue::kArray) {
            err = "no tokenizer.ggml.tokens array in " + path;
            return false;
        }
        const gx::GgufValue* types = f.find("tokenizer.ggml.token_type");
        const gx::GgufValue* merges = f.find("tokenizer.ggml.merges");
        n_vocab = (int)toks->arr.size();
        id2raw.resize((size_t)n_vocab);
        id_is_special.assign((size_t)n_vocab, 0);
        for (int i = 0; i < n_vocab; ++i) {
            const int ty = (types && types->kind == gx::GgufValue::kArray && (int)types->arr.size() > i)
                               ? (int)types->arr[(size_t)i].u
                               : 1;
            const bool special = (ty == 3 || ty == 4);
            id_is_special[(size_t)i] = (uint8_t)(special ? 1 : 0);
            id2raw[(size_t)i] = special ? toks->arr[(size_t)i].s : unmap_to_bytes(toks->arr[(size_t)i].s);
            raw2id.emplace(id2raw[(size_t)i], i);   // first wins (specials are unique in practice)
        }
        if (merges && merges->kind == gx::GgufValue::kArray) {
            for (size_t r = 0; r < merges->arr.size(); ++r) {
                const std::string& s = merges->arr[r].s;
                const size_t sp = s.find(' ');
                if (sp == std::string::npos) continue;
                std::string a = unmap_to_bytes(s.substr(0, sp));
                std::string b = unmap_to_bytes(s.substr(sp + 1));
                merge_rank.emplace(a + '\0' + b, (int)r);
            }
        }
        eos_id = (int)f.get_i64("tokenizer.ggml.eos_token_id", -1);
        bos_id = (int)f.get_i64("tokenizer.ggml.bos_token_id", -1);
        pre_type = f.get_str("tokenizer.ggml.pre", "");
        is_tekken_num3 = (pre_type == "tekken-num3" || pre_type == "tekken");
        auto want = [&](const char* lit) {
            auto it = raw2id.find(lit);
            return it == raw2id.end() ? -1 : it->second;
        };
        endoftext_id = want("<|endoftext|>");
        im_start_id = want("<|im_start|>");
        im_end_id = want("<|im_end|>");
        {
            const int vs = want("<|vision_start|>");
            const int ve = want("<|vision_end|>");
            const int ip = want("<|image_pad|>");
            const int vp = want("<|video_pad|>");
            vision_start_id = (vs >= 0) ? vs : gx::vis::kTokVisionStart;
            vision_end_id   = (ve >= 0) ? ve : gx::vis::kTokVisionEnd;
            image_pad_id    = (ip >= 0) ? ip : gx::vis::kTokImagePad;
            video_pad_id    = (vp >= 0) ? vp : gx::vis::kTokVideoPad;
        }
        // Longest-first special list: every control/user-defined token plus explicit ChatML & vision literals.
        for (int i = 0; i < n_vocab; ++i)
            if (id_is_special[(size_t)i] && !id2raw[(size_t)i].empty())
                specials.emplace_back(id2raw[(size_t)i], i);
        for (const char* lit : {"<|im_start|>", "<|im_end|>", "<|endoftext|>", "<think>", "</think>",
                                "<|vision_start|>", "<|vision_end|>", "<|image_pad|>", "<|video_pad|>",
                                "[BOS]", "[EOS]", "[THINK]", "[/THINK]", "[INST]", "[/INST]",
                                "[TOOL_CALLS]", "[SYSTEM_PROMPT]", "[/SYSTEM_PROMPT]",
                                "[TOOL_RESULTS]", "[/TOOL_RESULTS]"}) {
            auto it = raw2id.find(lit);
            if (it != raw2id.end() && !id_is_special[(size_t)it->second])
                specials.emplace_back(lit, it->second);
        }
        std::sort(specials.begin(), specials.end(),
                  [](const std::pair<std::string, int>& a, const std::pair<std::string, int>& b) {
                      return a.first.size() > b.first.size();
                  });
        if (eos_id < 0 && endoftext_id >= 0) eos_id = endoftext_id;
        return true;
    }

    // ---- BPE over one pre-token chunk (raw bytes)
    void bpe(const std::string& chunk, std::vector<int64_t>& out) const {
        if (chunk.empty()) return;
        // symbols are byte strings; merge the adjacent pair with the lowest rank until none left
        std::vector<std::string> sym;
        sym.reserve(chunk.size());
        for (char c : chunk) sym.emplace_back(1, c);
        while (sym.size() > 1) {
            int best = -1;
            size_t best_at = 0;
            for (size_t i = 0; i + 1 < sym.size(); ++i) {
                auto it = merge_rank.find(sym[i] + '\0' + sym[i + 1]);
                if (it != merge_rank.end() && (best < 0 || it->second < best)) {
                    best = it->second;
                    best_at = i;
                }
            }
            if (best < 0) break;
            sym[best_at] += sym[best_at + 1];
            sym.erase(sym.begin() + (long)best_at + 1);
        }
        for (const std::string& s : sym) {
            auto it = raw2id.find(s);
            if (it != raw2id.end()) {
                out.push_back(it->second);
                continue;
            }
            for (char c : s) {   // last resort: byte-by-byte
                auto bt = raw2id.find(std::string(1, c));
                if (bt != raw2id.end()) out.push_back(bt->second);
            }
        }
    }

    // ---- v0.6.0 tekken-num3 3-digit pre-tokenizer (`\p{N}{1,3}` digit chunks)
    static std::vector<std::string> split_pre_tokens_tekken_num3(const std::string& text) {
        std::vector<std::string> chunks;
        size_t i = 0;
        const size_t n = text.size();
        while (i < n) {
            // 1) contractions
            if (text[i] == '\'' && i + 1 < n) {
                const char c1 = (char)std::tolower((unsigned char)text[i + 1]);
                size_t len = 0;
                if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') len = 2;
                else if (c1 == 'r' || c1 == 'v' || c1 == 'l') {
                    if (i + 2 < n && std::tolower((unsigned char)text[i + 2]) == (c1 == 'r' ? 'e' : (c1 == 'v' ? 'e' : 'l')))
                        len = 3;
                }
                if (len != 0) {
                    chunks.push_back(text.substr(i, len));
                    i += len;
                    continue;
                }
            }
            // 2) optional single space + letters
            {
                size_t j = i;
                if (text[j] == ' ') ++j;
                if (j < n) {
                    size_t jj = j;
                    const int cp = utf8_next(text, jj);
                    if (cp >= 0 && is_letter_cp(cp)) {
                        size_t k = jj;
                        while (k < n) {
                            size_t kk = k;
                            const int c2 = utf8_next(text, kk);
                            if (c2 < 0 || !is_letter_cp(c2)) break;
                            k = kk;
                        }
                        chunks.push_back(text.substr(i, k - i));
                        i = k;
                        continue;
                    }
                }
            }
            // 3) tekken-num3: group 1..3 consecutive ASCII digits (`\p{N}{1,3}`)
            if (is_digit_cp((int)(unsigned char)text[i])) {
                size_t len = 1;
                while (len < 3 && (i + len) < n && is_digit_cp((int)(unsigned char)text[i + len])) {
                    ++len;
                }
                chunks.push_back(text.substr(i, len));
                i += len;
                continue;
            }
            // 4) optional space + run of symbols
            {
                size_t j = i;
                if (text[j] == ' ') ++j;
                if (j < n) {
                    size_t k = j;
                    bool any = false;
                    while (k < n) {
                        size_t kk = k;
                        const int c2 = utf8_next(text, kk);
                        if (c2 < 0 || is_space_cp(c2) || is_letter_cp(c2) || is_digit_cp(c2)) break;
                        k = kk;
                        any = true;
                    }
                    if (any) {
                        chunks.push_back(text.substr(i, k - i));
                        i = k;
                        continue;
                    }
                }
            }
            // 5) whitespace run
            {
                size_t k = i;
                while (k < n) {
                    size_t kk = k;
                    const int c2 = utf8_next(text, kk);
                    if (c2 < 0 || !is_space_cp(c2)) break;
                    k = kk;
                }
                if (k > i) {
                    size_t take = k - i;
                    if (k < n && take > 1) --take;
                    chunks.push_back(text.substr(i, take));
                    i += take;
                    continue;
                }
            }
            // 6) fallback: one byte
            chunks.push_back(text.substr(i, 1));
            ++i;
        }
        return chunks;
    }

    void pre_tokenize_tekken_num3(const std::string& text, std::vector<int64_t>& out) const {
        for (const std::string& ch : split_pre_tokens_tekken_num3(text)) {
            bpe(ch, out);
        }
    }

    // ---- pre-tokenizer (Qwen2 / GPT-4 semantics, hand-rolled over UTF-8 codepoints)
    void pre_tokenize(const std::string& text, std::vector<int64_t>& out) const {
        if (is_tekken_num3) {
            pre_tokenize_tekken_num3(text, out);
            return;
        }
        size_t i = 0;
        const size_t n = text.size();
        while (i < n) {
            // 1) contractions
            if (text[i] == '\'' && i + 1 < n) {
                const char c1 = (char)std::tolower((unsigned char)text[i + 1]);
                size_t len = 0;
                if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') len = 2;
                else if (c1 == 'r' || c1 == 'v' || c1 == 'l') {
                    if (i + 2 < n && std::tolower((unsigned char)text[i + 2]) == (c1 == 'r' ? 'e' : (c1 == 'v' ? 'e' : 'l')))
                        len = 3;
                }
                if (len != 0) {
                    bpe(text.substr(i, len), out);
                    i += len;
                    continue;
                }
            }
            // 2) optional single space + letters
            {
                size_t j = i;
                if (text[j] == ' ') ++j;
                if (j < n) {
                    size_t k = j;
                    int cp = 0;
                    size_t jj = j;
                    cp = utf8_next(text, jj);
                    if (cp >= 0 && is_letter_cp(cp)) {
                        k = jj;
                        while (k < n) {
                            size_t kk = k;
                            const int c2 = utf8_next(text, kk);
                            if (c2 < 0 || !is_letter_cp(c2)) break;
                            k = kk;
                        }
                        bpe(text.substr(i, k - i), out);
                        i = k;
                        continue;
                    }
                }
            }
            // 3) single digit
            if (is_digit_cp((int)(unsigned char)text[i])) {
                bpe(text.substr(i, 1), out);
                ++i;
                continue;
            }
            // 4) optional space + run of symbols (non-space, non-letter, non-digit)
            {
                size_t j = i;
                if (text[j] == ' ') ++j;
                if (j < n) {
                    size_t k = j;
                    bool any = false;
                    while (k < n) {
                        size_t kk = k;
                        const int c2 = utf8_next(text, kk);
                        if (c2 < 0 || is_space_cp(c2) || is_letter_cp(c2) || is_digit_cp(c2)) break;
                        k = kk;
                        any = true;
                    }
                    if (any) {
                        bpe(text.substr(i, k - i), out);
                        i = k;
                        continue;
                    }
                }
            }
            // 5) whitespace run: at end of input take all of it, otherwise leave the last space to
            //    lead the next chunk (that is what `\s+(?!\S)` + ` ?word` does in the real regex).
            {
                size_t k = i;
                while (k < n) {
                    size_t kk = k;
                    const int c2 = utf8_next(text, kk);
                    if (c2 < 0 || !is_space_cp(c2)) break;
                    k = kk;
                }
                if (k > i) {
                    size_t take = k - i;
                    if (k < n && take > 1) --take;   // leave the final space for the next chunk
                    bpe(text.substr(i, take), out);
                    i += take;
                    continue;
                }
            }
            // 6) fallback: one byte
            bpe(text.substr(i, 1), out);
            ++i;
        }
    }

    // ---- public encode / decode
    std::vector<int64_t> encode(const std::string& text, bool specials_on = true) const {
        std::vector<int64_t> out;
        if (!specials_on || specials.empty()) {
            pre_tokenize(text, out);
            return out;
        }
        size_t i = 0;
        std::string plain;
        while (i < text.size()) {
            bool hit = false;
            for (const auto& sp : specials) {
                if (text.compare(i, sp.first.size(), sp.first) == 0) {
                    if (!plain.empty()) { pre_tokenize(plain, out); plain.clear(); }
                    out.push_back(sp.second);
                    i += sp.first.size();
                    hit = true;
                    break;
                }
            }
            if (!hit) plain.push_back(text[i++]);
        }
        if (!plain.empty()) pre_tokenize(plain, out);
        return out;
    }

    // Fast direct vision-span expansion: pushes <|vision_start|>, h_m * w_m copies of
    // <|image_pad|>, and <|vision_end|>, and records exact VisSpanKey without scanning
    // thousands of literal "<|image_pad|>" substrings in string tokenization.
    template <typename IntT>
    void append_image_span(std::vector<IntT>& ids,
                           int32_t h_m, int32_t w_m,
                           uint64_t hash_lo, uint64_t hash_hi,
                           int32_t emb_row0,
                           std::vector<gx::vis::VisSpanKey>& spans) const {
        const int32_t n_llm = (h_m > 0 && w_m > 0) ? (h_m * w_m) : 0;
        ids.reserve(ids.size() + (size_t)n_llm + 2u);
        ids.push_back(static_cast<IntT>(vision_start_id));
        const int32_t tok_start = static_cast<int32_t>(ids.size());
        if (n_llm > 0) {
            ids.insert(ids.end(), (size_t)n_llm, static_cast<IntT>(image_pad_id));
        }
        ids.push_back(static_cast<IntT>(vision_end_id));
        gx::vis::VisSpanKey sp{};
        sp.tok_start = tok_start;
        sp.tok_len   = n_llm;
        sp.h_m       = h_m;
        sp.w_m       = w_m;
        sp.emb_row0  = emb_row0;
        sp.hash_lo   = hash_lo;
        sp.hash_hi   = hash_hi;
        spans.push_back(sp);
    }

    std::string decode(const std::vector<int64_t>& ids) const {
        std::string out;
        for (int64_t id : ids)
            if (id >= 0 && id < (int64_t)id2raw.size()) out += id2raw[(size_t)id];
        return out;
    }

    // Incremental decoder: holds back a trailing incomplete UTF-8 sequence so a multi-byte
    // character never splits across two SSE chunks.
    struct Stream {
        std::string held;
        std::string push(const Tokenizer& t, int64_t id) {
            if (id < 0 || id >= (int64_t)t.id2raw.size()) return std::string();
            const std::string& raw = t.id2raw[(size_t)id];
            std::string all = held + raw;
            size_t cut = all.size();
            // walk backwards over continuation bytes to find a sequence start
            size_t i = all.size();
            int need = 0;
            while (i > 0) {
                const unsigned char c = (unsigned char)all[i - 1];
                if ((c & 0xC0) == 0x80) { --i; ++need; continue; }
                int total = 1;
                if ((c & 0xE0) == 0xC0) total = 2;
                else if ((c & 0xF0) == 0xE0) total = 3;
                else if ((c & 0xF8) == 0xF0) total = 4;
                if (total > 1 && need + 1 < total) cut = i - 1;   // incomplete: hold it back
                break;
            }
            held = (cut < all.size()) ? all.substr(cut) : std::string();
            if (cut == 0 && !all.empty()) { held = all; return std::string(); }
            return all.substr(0, cut);
        }
        std::string flush() {
            std::string s = held;
            held.clear();
            return s;
        }
    };

    // ---- Qwen ChatML
    struct Msg {
        std::string role;
        std::string content;
        std::string tool_calls_text;   // 44.53: pre-formatted <tool_call> blocks for assistant history
    };
    std::string format_chat(const std::vector<Msg>& msgs, bool add_generation_prompt,
                            bool enable_thinking,
                            const std::string& tools_block = std::string()) const {
        std::string s;
        // 44.53: the Qwen3 tool schema rides in the leading system turn (a fresh one if absent)
        bool tools_pending = !tools_block.empty();
        for (const Msg& m : msgs) {
            if (tools_pending && m.role == "system") {
                s += "<|im_start|>system\n" + m.content + "\n\n" + tools_block + "<|im_end|>\n";
                tools_pending = false;
                continue;
            }
            if (m.role == "tool") {   // Qwen3 tool result turn
                s += "<|im_start|>user\n<tool_response>\n" + m.content + "\n</tool_response><|im_end|>\n";
                continue;
            }
            s += "<|im_start|>";
            s += m.role;
            s += "\n";
            // §44.29: with thinking disabled the generation prompt opens with the empty think
            // block, so every ASSISTANT history turn must carry the same block or a client's
            // second turn stops being an exact prefix continuation of the first (this is what
            // makes multi-turn prefix reuse bit-exact without a VRAM-hungry BatchSnap).
            if (!enable_thinking && m.role == "assistant") s += "<think>\n\n</think>\n";
            s += m.content;
            if (!m.tool_calls_text.empty())
                s += (m.content.empty() ? m.tool_calls_text : "\n" + m.tool_calls_text);
            s += "<|im_end|>\n";
        }
        if (tools_pending) s += "<|im_start|>system\n" + tools_block + "<|im_end|>\n";
        if (add_generation_prompt) {
            s += "<|im_start|>assistant\n";
            if (!enable_thinking) s += "<think>\n\n</think>\n";
        }
        return s;
    }

    // ---- v0.6.0 Mistral 5 Nano (NemoChonk) Chat Formatter with `reasoning_effort` (`low`|`high`|`max`)
    // Strictly separate from Qwen4 `format_chat()` so Qwen4 serving stays 100% untouched.
    static std::string normalize_reasoning_effort(const std::string& raw) {
        if (raw == "low" || raw == "LOW") return "low";
        if (raw == "max" || raw == "MAX") return "max";
        return "high";  // NemoChonk canonical default
    }

    std::string format_chat_nemochonk(const std::vector<Msg>& msgs, bool add_generation_prompt,
                                      const std::string& reasoning_effort = "high",
                                      const std::string& tools_block = std::string()) const {
        const std::string eff = normalize_reasoning_effort(reasoning_effort);
        std::string s = "[BOS]";
        std::string sys_body;
        for (const Msg& m : msgs) {
            if (m.role == "system") {
                if (!sys_body.empty()) sys_body += "\n";
                sys_body += m.content;
            }
        }
        if (!tools_block.empty()) {
            if (!sys_body.empty()) sys_body += "\n\n";
            sys_body += tools_block;
        }
        if (!sys_body.empty()) sys_body += "\n";
        sys_body += "Reasoning effort: " + eff;
        s += "[SYSTEM_PROMPT]" + sys_body + "[/SYSTEM_PROMPT]";

        for (const Msg& m : msgs) {
            if (m.role == "system") continue;
            if (m.role == "user") {
                s += "[INST]" + m.content + "[/INST]";
            } else if (m.role == "tool") {
                s += "[TOOL_RESULTS]" + m.content + "[/TOOL_RESULTS]";
            } else if (m.role == "assistant") {
                if (eff == "low") s += "[THINK][/THINK]";
                s += m.content;
                if (!m.tool_calls_text.empty()) s += "[TOOL_CALLS]" + m.tool_calls_text;
                s += "[EOS]";
            }
        }
        if (add_generation_prompt) {
            s += (eff == "low") ? "[THINK][/THINK]" : "[THINK]";
        }
        return s;
    }
    std::vector<int64_t> stop_ids() const {
        std::vector<int64_t> v;
        if (eos_id >= 0) v.push_back(eos_id);
        if (im_end_id >= 0) v.push_back(im_end_id);
        if (endoftext_id >= 0 && endoftext_id != eos_id) v.push_back(endoftext_id);
        return v;
    }
};

// ---------------------------------------------------------------- §44.29 tokenizer selftest
// Appended by the §44.29 wiring patch; lives in gxsrv so it can use Tokenizer directly.
// the single process-wide tokenizer (loaded from the metadata shard)
static Tokenizer g_tok;

static inline int tok_selftest() {
    int bad = 0;
    // 1. the canonical short prompt must give the exact llama.cpp/Qwen2 ids
    {
        const std::vector<int64_t> want = {760, 6511, 314, 9338, 369};
        const std::vector<int64_t> got = g_tok.encode("The capital of France is", true);
        bool ok = got.size() == want.size();
        if (ok)
            for (size_t i = 0; i < want.size(); ++i)
                if (got[i] != want[i]) ok = false;
        std::printf("tok: \"The capital of France is\" -> ");
        for (size_t i = 0; i < got.size(); ++i) std::printf("%lld ", (long long)got[i]);
        std::printf(": %s\n", ok ? "PASS" : "FAIL");
        bad += ok ? 0 : 1;
    }
    // 2. round-trips
    {
        const char* cases[] = {
            "The quick brown fox jumps over the lazy dog.",
            "def f(x):\n    return {\"k\": [1, 2, 3]}  # comment\n",
            "{\"a\": [true, false, null], \"b\": 1.5e-3, \"c\": \"\\u00e9\"}",
            "\xc3\xa9l\xc3\xa8ve na\xc3\xafve r\xc3\xa9sum\xc3\xa9 \xe4\xb8\xad\xe6\x96\x87\xe6\xb5\x8b\xe8\xaf\x95 \xf0\x9f\x98\x80\xf0\x9f\x9a\x80",
            "<|im_start|>user\nhi<|im_end|>\n<think>\n\n</think>\n",
            "multi  spaces\tand\ttabs\n\nand newlines   ",
        };
        for (const char* c : cases) {
            const std::string s(c);
            const std::vector<int64_t> ids = g_tok.encode(s, true);
            const std::string back = g_tok.decode(ids);
            const bool ok = (back == s);
            std::printf("tok: roundtrip %-28s ~%zu ids: %s\n",
                        s.size() > 28 ? (s.substr(0, 25) + "...").c_str() : s.c_str(), ids.size(),
                        ok ? "PASS" : "FAIL");
            if (!ok) {
                std::printf("     want %s\n     got  %s\n", s.c_str(), back.c_str());
                bad += 1;
            }
        }
    }
    // 3. ChatML formatting + stop ids
    {
        const std::string txt = g_tok.format_chat({{"user", "hi", ""}}, true, false);
        const bool ok = txt ==
                        "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n";
        std::printf("tok: chatml format: %s\n", ok ? "PASS" : "FAIL");
        if (!ok) {
            std::printf("     got |%s|\n", txt.c_str());
            bad += 1;
        }
        const std::vector<int64_t> st = g_tok.stop_ids();
        bool has_end = false;
        for (int64_t s : st)
            if (s == 248046) has_end = true;
        std::printf("tok: stop ids (%zu) include <|im_end|> 248046: %s\n", st.size(),
                    has_end ? "PASS" : "FAIL");
        bad += has_end ? 0 : 1;
    }
    std::printf("tok selftest: %s (%d bad)\n", bad == 0 ? "PASS" : "FAIL", bad);
    return bad == 0 ? 0 : 5;
}


}  // namespace gxsrv
