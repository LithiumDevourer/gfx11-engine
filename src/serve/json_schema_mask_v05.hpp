// src/serve/json_schema_mask_v05.hpp — gfx11-engine v0.5.0 Track S2:
// Zero-Dependency JSON-Schema & <tool_call> Deterministic Pushdown Automaton (PDA)
// Vocab Bitmask Generator with Speculative rollback(k) Support.
//
// Dependencies: C++20 STL + src/serve/json_mini.hpp ONLY (zero external libraries).
//
// Features:
//   - Parses OpenAI `response_format`:
//       * {"type": "json_object"}
//       * {"type": "json_schema", "json_schema": {"name": ..., "schema": {...}, "strict": true}}
//       * {"type": "text"} (inactive pass-through)
//   - Parses `<tool_call>` JSON argument schema mode:
//       * {"name": ..., "arguments": <schema>} (bare JSON or wrapped in <tool_call>...</tool_call>)
//       * Multi-tool oneOf binding each tool's exact "name" to its own "arguments" schema.
//   - Supports nested `object` (`properties`, `required`, `additionalProperties`),
//     `array` (`items`, `minItems`, `maxItems`), `string` (`enum`, `const`, `minLength`, `maxLength`),
//     `integer` (`minimum`, `maximum`), `number` (`minimum`, `maximum`), `boolean`, `null`,
//     `anyOf` / `oneOf`, nullable `type: [...]` arrays, and local `$ref` (`#/$defs/...`, `#/definitions/...`).
//   - Character/UTF-8 byte-level PDA stepping across multi-byte BPE vocabulary pieces producing
//     `uint32_t mask[ceil(V/32)]`, with EOS/terminal-state safety, empty-mask fallback guard,
//     fast first-byte + safe-string-body acceleration (bit-exact to brute-force token checking),
//     and exact `rollback(k)` / state-stack snapshotting for speculative verification.
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <functional>
#include <limits>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "json_mini.hpp"

namespace gx::v05 {

// ---------------------------------------------------------------------------
// Pre-indexed vocabulary for fast bitmask generation (shared read-only across slots)
// ---------------------------------------------------------------------------
struct CompiledSchemaVocab {
    int32_t vocab_size = 0;
    int32_t mask_words = 0;
    std::vector<std::string> pieces;       // [V] raw UTF-8 byte sequence per token
    std::vector<uint8_t>     is_special;   // [V] 1 = control / special token
    std::vector<int32_t>     eos_ids;      // terminal / stop token IDs allowed in accepting states
    std::vector<uint8_t>     is_eos;       // [V] 1 = in eos_ids

    // Fast-path indices (100% bit-identical to scanning 0..V-1):
    // 1. Tokens grouped by first byte for O(|allowed_first_bytes|) scanning.
    std::array<std::vector<int32_t>, 256> by_first_byte;
    // 2. Precomputed mask of non-special tokens that are complete valid UTF-8 with all bytes
    //    >= 0x20, != '"', != '\\', != 0x7F (instantly allowed inside unbounded JSON strings
    //    when utf8_rem == 0).
    std::vector<uint32_t> safe_str_mask;
    std::vector<uint8_t>  is_safe_str;
    std::vector<int32_t>  non_safe_str_ids;
    // 3. Special tokens whose literal text starts with '<' (e.g. <tool_call>, </tool_call>)
    //    so XML tag literals can still match even if registered as special tokens.
    //    v0.6.0-rc2 (Bug 3C): exclude <think> / </think> so reasoning tags never enter JSON/tool masks.
    std::vector<int32_t>  special_tag_ids;

    static inline bool is_allowed_special_tag(const std::string& p) {
        return !p.empty() && p[0] == '<' && p != "<think>" && p != "</think>";
    }

    static inline bool is_valid_safe_json_str_piece(const std::string& s) {
        if (s.empty()) return false;
        size_t i = 0;
        const size_t n = s.size();
        while (i < n) {
            const uint8_t c = (uint8_t)s[i];
            if (c < 0x20u || c == 0x7Fu || c == (uint8_t)'"' || c == (uint8_t)'\\') return false;
            if (c < 0x80u) {
                ++i;
            } else if ((c & 0xE0u) == 0xC0u) {
                if (c < 0xC2u || i + 1 >= n) return false;
                if (((uint8_t)s[i + 1] & 0xC0u) != 0x80u) return false;
                i += 2;
            } else if ((c & 0xF0u) == 0xE0u) {
                if (i + 2 >= n) return false;
                const uint8_t c1 = (uint8_t)s[i + 1], c2 = (uint8_t)s[i + 2];
                if ((c1 & 0xC0u) != 0x80u || (c2 & 0xC0u) != 0x80u) return false;
                if (c == 0xE0u && c1 < 0xA0u) return false;
                if (c == 0xEDu && c1 >= 0xA0u) return false;  // UTF-16 surrogate
                i += 3;
            } else if ((c & 0xF8u) == 0xF0u) {
                if (c > 0xF4u || i + 3 >= n) return false;
                const uint8_t c1 = (uint8_t)s[i + 1], c2 = (uint8_t)s[i + 2], c3 = (uint8_t)s[i + 3];
                if ((c1 & 0xC0u) != 0x80u || (c2 & 0xC0u) != 0x80u || (c3 & 0xC0u) != 0x80u) return false;
                if (c == 0xF0u && c1 < 0x90u) return false;
                if (c == 0xF4u && c1 >= 0x90u) return false;
                i += 4;
            } else {
                return false;
            }
        }
        return true;
    }

    void build(const std::vector<std::string>& id2raw,
               const std::vector<uint8_t>& id_is_special_in,
               const std::vector<int32_t>& eos_token_ids) {
        vocab_size = (int32_t)id2raw.size();
        mask_words = (vocab_size + 31) / 32;
        pieces = id2raw;
        is_special = id_is_special_in;
        if ((int32_t)is_special.size() < vocab_size) {
            is_special.resize((size_t)vocab_size, 0u);
        }
        eos_ids.clear();
        is_eos.assign((size_t)vocab_size, 0u);
        for (int32_t id : eos_token_ids) {
            if (id >= 0 && id < vocab_size && !is_eos[(size_t)id]) {
                is_eos[(size_t)id] = 1u;
                eos_ids.push_back(id);
            }
        }

        for (auto& v : by_first_byte) v.clear();
        safe_str_mask.assign((size_t)mask_words, 0u);
        is_safe_str.assign((size_t)vocab_size, 0u);
        non_safe_str_ids.clear();
        special_tag_ids.clear();

        for (int32_t id = 0; id < vocab_size; ++id) {
            const std::string& p = pieces[(size_t)id];
            if (p.empty()) continue;
            if (is_special[(size_t)id]) {
                if (is_allowed_special_tag(p) && !is_eos[(size_t)id]) {
                    special_tag_ids.push_back(id);
                }
                continue;
            }
            const uint8_t b0 = (uint8_t)p[0];
            by_first_byte[b0].push_back(id);
            if (is_valid_safe_json_str_piece(p)) {
                is_safe_str[(size_t)id] = 1u;
                safe_str_mask[(size_t)((uint32_t)id >> 5)] |= (1u << ((uint32_t)id & 31u));
            } else {
                non_safe_str_ids.push_back(id);
            }
        }
    }

    // Duck-typed helper for gxsrv::Tokenizer (src/serve/tokenizer.hpp) without header coupling.
    template <typename TokenizerT>
    void build_from_tokenizer(const TokenizerT& tok) {
        std::vector<int32_t> stops;
        for (int sid : tok.stop_ids()) stops.push_back((int32_t)sid);
        if (stops.empty() && tok.eos_id >= 0) stops.push_back((int32_t)tok.eos_id);
        build(tok.id2raw, tok.id_is_special, stops);
    }
};

// ---------------------------------------------------------------------------
// Schema IR
// ---------------------------------------------------------------------------
struct ToolSchemaSpec {
    std::string   name;
    gxsrv::JValue parameters_schema;  // JSON Schema object for "arguments"
};

enum class SchemaNodeKind : uint8_t {
    kAnyJson = 0,
    kNull,
    kBool,
    kString,
    kInteger,
    kNumber,
    kObject,
    kArray,
    kLiteral,
    kEnum,
    kAnyOf,
    kSeq
};

struct ObjectPropSpec {
    std::string name;
    std::string json_key;  // canonical quoted key via gxsrv::jstr(name)
    int32_t     val_node = -1;
    bool        required = false;
};

struct SchemaNode {
    SchemaNodeKind kind = SchemaNodeKind::kAnyJson;

    // kLiteral
    std::string literal;
    bool        allow_leading_ws = true;

    // kString
    int32_t min_length = 0;
    int32_t max_length = std::numeric_limits<int32_t>::max();

    // kInteger / kNumber
    bool    has_min  = false;
    bool    has_max  = false;
    int64_t min_int  = std::numeric_limits<int64_t>::min();
    int64_t max_int  = std::numeric_limits<int64_t>::max();
    double  min_num  = -std::numeric_limits<double>::infinity();
    double  max_num  =  std::numeric_limits<double>::infinity();

    // kObject
    std::vector<ObjectPropSpec> props;
    uint64_t required_mask = 0ull;
    uint64_t all_props_mask = 0ull;
    bool     additional_properties = true;
    int32_t  additional_node = -1;

    // kArray
    int32_t item_node = -1;
    int32_t min_items = 0;
    int32_t max_items = std::numeric_limits<int32_t>::max();

    // kEnum (up to 64 canonical JSON literals)
    std::vector<std::string> enum_lits;

    // kAnyOf / kSeq
    std::vector<int32_t> children;
};

// ---------------------------------------------------------------------------
// Deterministic Pushdown Automaton (PDA) State & Frame
// ---------------------------------------------------------------------------
struct PdaFrame {
    int32_t  node_id     = -1;
    uint8_t  sub         = 0;
    uint8_t  aux8        = 0;     // ws count, utf8 rem, hex rem, digit count
    uint8_t  flags8      = 0;     // sign bit / frac flag
    uint8_t  pad8        = 0;
    int16_t  active_idx  = -1;    // object active prop index, or seq child index
    uint16_t pos16       = 0;     // byte offset in literal / key / enum
    uint16_t count16     = 0;     // array element count / string codepoint/byte count
    uint16_t extra16     = 0;     // fractional digits count for number
    uint64_t mask64      = 0ull;  // object seen_mask
    uint64_t cand64      = 0ull;  // object key / enum candidate bitmask
    uint64_t val64       = 0ull;  // integer/number integral abs_val accumulator
    uint64_t frac64      = 0ull;  // number fractional digits accumulator (when bounded)

    bool operator==(const PdaFrame& o) const {
        return node_id == o.node_id && sub == o.sub && aux8 == o.aux8 && flags8 == o.flags8 &&
               active_idx == o.active_idx && pos16 == o.pos16 && count16 == o.count16 &&
               extra16 == o.extra16 && mask64 == o.mask64 && cand64 == o.cand64 &&
               val64 == o.val64 && frac64 == o.frac64;
    }
    bool operator<(const PdaFrame& o) const {
        if (node_id != o.node_id) return node_id < o.node_id;
        if (sub != o.sub) return sub < o.sub;
        if (aux8 != o.aux8) return aux8 < o.aux8;
        if (flags8 != o.flags8) return flags8 < o.flags8;
        if (active_idx != o.active_idx) return active_idx < o.active_idx;
        if (pos16 != o.pos16) return pos16 < o.pos16;
        if (count16 != o.count16) return count16 < o.count16;
        if (extra16 != o.extra16) return extra16 < o.extra16;
        if (mask64 != o.mask64) return mask64 < o.mask64;
        if (cand64 != o.cand64) return cand64 < o.cand64;
        if (val64 != o.val64) return val64 < o.val64;
        return frac64 < o.frac64;
    }
};

struct PdaState {
    std::vector<PdaFrame> stack;
    bool    done     = false;
    uint8_t trail_ws = 0;

    bool operator==(const PdaState& o) const {
        return done == o.done && trail_ws == o.trail_ws && stack == o.stack;
    }
    bool operator<(const PdaState& o) const {
        if (done != o.done) return done < o.done;
        if (trail_ws != o.trail_ws) return trail_ws < o.trail_ws;
        return stack < o.stack;
    }
};

struct PdaStateSet {
    std::vector<PdaState> states;
    bool operator==(const PdaStateSet& o) const { return states == o.states; }
};

// ---------------------------------------------------------------------------
// JsonSchemaMasker: schema compiler + stateful PDA matcher + bitmask generator
// ---------------------------------------------------------------------------
class JsonSchemaMasker {
  public:
    static constexpr int     kMaxPdaDepth     = 24;
    static constexpr size_t  kMaxActiveStates = 64;
    static constexpr uint8_t kMaxWsRun        = 16;
    static constexpr int     kMaxIntDigits    = 18;
    static constexpr int     kMaxFracDigits   = 16;
    static constexpr int     kMaxExpDigits    = 3;

    JsonSchemaMasker() = default;

    bool active() const { return active_; }
    bool is_terminated() const { return active_ && is_accepting_set(cur_) && !has_non_done_non_ws(cur_); }
    bool is_accepting() const { return !active_ || is_accepting_set(cur_); }
    size_t accepted_tokens() const { return accepted_count_; }

    // ------------------------------------------------------------------ Builders
    static bool from_response_format(const gxsrv::JValue& rf, JsonSchemaMasker& out, std::string& err) {
        out.clear();
        if (rf.kind != gxsrv::JValue::kObj) {
            err = "response_format must be a JSON object";
            return false;
        }
        const gxsrv::JValue* ty = rf.find("type");
        if (!ty || ty->kind != gxsrv::JValue::kStr) {
            err = "response_format.type must be a string";
            return false;
        }
        if (ty->str == "text") {
            out.active_ = false;
            return true;
        }
        if (ty->str == "json_object") {
            gxsrv::JValue obj_schema;
            obj_schema.kind = gxsrv::JValue::kObj;
            gxsrv::JValue t;
            t.kind = gxsrv::JValue::kStr;
            t.str = "object";
            obj_schema.set("type", t);
            return from_schema(obj_schema, /*strict=*/false, out, err);
        }
        if (ty->str == "json_schema") {
            const gxsrv::JValue* js = rf.find("json_schema");
            if (!js || js->kind != gxsrv::JValue::kObj) {
                err = "response_format.json_schema must be an object";
                return false;
            }
            const gxsrv::JValue* sc = js->find("schema");
            if (!sc || sc->kind != gxsrv::JValue::kObj) {
                err = "response_format.json_schema.schema must be an object";
                return false;
            }
            bool strict = false;
            if (const gxsrv::JValue* st = js->find("strict")) strict = st->as_bool(false);
            return from_schema(*sc, strict, out, err);
        }
        err = "unsupported response_format.type: " + ty->str;
        return false;
    }

    static bool from_schema(const gxsrv::JValue& schema, bool strict,
                            JsonSchemaMasker& out, std::string& err) {
        out.clear();
        out.ensure_builtins();
        std::unordered_map<std::string, int32_t> ref_cache;
        const int32_t root = out.compile_node(schema, schema, strict, ref_cache, 0, err);
        if (root < 0) return false;
        out.root_node_ = root;
        out.active_ = true;
        out.reset();
        return true;
    }

    static bool from_tool_call(const std::string& tool_name, const gxsrv::JValue& args_schema,
                               bool wrap_xml_tags, JsonSchemaMasker& out, std::string& err) {
        ToolSchemaSpec spec;
        spec.name = tool_name;
        spec.parameters_schema = args_schema;
        return from_tools(std::vector<ToolSchemaSpec>{spec}, wrap_xml_tags, out, err);
    }

    static bool from_tools(const std::vector<ToolSchemaSpec>& tools, bool wrap_xml_tags,
                           JsonSchemaMasker& out, std::string& err) {
        out.clear();
        if (tools.empty()) {
            err = "from_tools requires at least one tool";
            return false;
        }
        out.ensure_builtins();

        std::vector<int32_t> tool_nodes;
        tool_nodes.reserve(tools.size());
        for (const ToolSchemaSpec& ts : tools) {
            if (ts.name.empty()) {
                err = "tool name must be non-empty";
                return false;
            }
            std::unordered_map<std::string, int32_t> ref_cache;
            int32_t arg_node = out.any_json_node_;
            if (ts.parameters_schema.kind == gxsrv::JValue::kObj) {
                arg_node = out.compile_node(ts.parameters_schema, ts.parameters_schema,
                                            /*strict=*/false, ref_cache, 0, err);
                if (arg_node < 0) return false;
            }
            SchemaNode name_lit;
            name_lit.kind = SchemaNodeKind::kLiteral;
            name_lit.literal = gxsrv::jstr(ts.name);
            name_lit.allow_leading_ws = true;
            const int32_t name_id = out.add_node(std::move(name_lit));

            SchemaNode obj;
            obj.kind = SchemaNodeKind::kObject;
            obj.additional_properties = false;
            obj.props.push_back(ObjectPropSpec{"name", gxsrv::jstr("name"), name_id, true});
            obj.props.push_back(ObjectPropSpec{"arguments", gxsrv::jstr("arguments"), arg_node, true});
            obj.required_mask  = 0x3ull;
            obj.all_props_mask = 0x3ull;
            tool_nodes.push_back(out.add_node(std::move(obj)));
        }

        int32_t body_node = tool_nodes[0];
        if (tool_nodes.size() > 1) {
            SchemaNode alt;
            alt.kind = SchemaNodeKind::kAnyOf;
            alt.children = std::move(tool_nodes);
            body_node = out.add_node(std::move(alt));
        }

        if (wrap_xml_tags) {
            SchemaNode open_tag;
            open_tag.kind = SchemaNodeKind::kLiteral;
            open_tag.literal = "<tool_call>";
            open_tag.allow_leading_ws = false;
            const int32_t open_id = out.add_node(std::move(open_tag));

            SchemaNode close_tag;
            close_tag.kind = SchemaNodeKind::kLiteral;
            close_tag.literal = "</tool_call>";
            close_tag.allow_leading_ws = true;
            const int32_t close_id = out.add_node(std::move(close_tag));

            SchemaNode seq;
            seq.kind = SchemaNodeKind::kSeq;
            seq.children = {open_id, body_node, close_id};
            out.root_node_ = out.add_node(std::move(seq));
            out.allow_trailing_ws_ = false;
        } else {
            out.root_node_ = body_node;
            out.allow_trailing_ws_ = true;
        }

        out.active_ = true;
        out.reset();
        return true;
    }

    // OpenAI chat/completions `tools` + `tool_choice` JSON adapter (v0.6.0-rc2 Bug 3B).
    // Activates `<tool_call>{"name": ..., "arguments": ...}</tool_call>` masking ONLY when
    // `tool_choice` is `"required"` or an object selecting a specific function
    // (`{"type": "function", "function": {"name": "..."}}`). When `tool_choice` is null/omitted,
    // `"auto"`, or `"none"`, leaves `out` inactive and returns true.
    static bool from_tools(const gxsrv::JValue& tools_j, const gxsrv::JValue* tool_choice_j,
                           JsonSchemaMasker& out, std::string& err, bool wrap_xml_tags = true) {
        out.clear();
        if (tools_j.kind != gxsrv::JValue::kArr || tools_j.arr.empty()) {
            return true;
        }
        std::string forced_name;
        bool force_tool = false;
        if (!tool_choice_j || tool_choice_j->kind == gxsrv::JValue::kNull) {
            return true;
        } else if (tool_choice_j->kind == gxsrv::JValue::kStr) {
            if (tool_choice_j->str == "none" || tool_choice_j->str == "auto") {
                return true;
            }
            if (tool_choice_j->str == "required") {
                force_tool = true;
            } else {
                err = "unsupported tool_choice: " + tool_choice_j->str;
                return false;
            }
        } else if (tool_choice_j->kind == gxsrv::JValue::kObj) {
            const gxsrv::JValue* fn = tool_choice_j->find("function");
            const gxsrv::JValue* nm = fn ? fn->find("name") : tool_choice_j->find("name");
            if (!nm || nm->kind != gxsrv::JValue::kStr || nm->str.empty()) {
                err = "tool_choice object missing function.name";
                return false;
            }
            forced_name = nm->str;
            force_tool = true;
        } else {
            err = "tool_choice must be a string or object";
            return false;
        }
        if (!force_tool) return true;

        std::vector<ToolSchemaSpec> specs;
        specs.reserve(tools_j.arr.size());
        for (const gxsrv::JValue& tj : tools_j.arr) {
            if (tj.kind != gxsrv::JValue::kObj) continue;
            const gxsrv::JValue* fn = tj.find("function");
            const gxsrv::JValue& fobj = (fn && fn->kind == gxsrv::JValue::kObj) ? *fn : tj;
            const gxsrv::JValue* nm = fobj.find("name");
            if (!nm || nm->kind != gxsrv::JValue::kStr || nm->str.empty()) continue;
            if (!forced_name.empty() && nm->str != forced_name) continue;
            ToolSchemaSpec sp;
            sp.name = nm->str;
            if (const gxsrv::JValue* pr = fobj.find("parameters");
                pr && pr->kind == gxsrv::JValue::kObj) {
                sp.parameters_schema = *pr;
            } else {
                sp.parameters_schema.kind = gxsrv::JValue::kObj;
                gxsrv::JValue t;
                t.kind = gxsrv::JValue::kStr;
                t.str = "object";
                sp.parameters_schema.set("type", t);
            }
            specs.push_back(std::move(sp));
        }
        if (specs.empty()) {
            err = !forced_name.empty()
                      ? ("tool_choice function not found in tools: " + forced_name)
                      : "tools array contains no valid function definitions";
            return false;
        }
        return from_tools(specs, wrap_xml_tags, out, err);
    }

    // ------------------------------------------------------------------ Lifecycle & Rollback
    void clear() {
        nodes_.clear();
        root_node_ = -1;
        any_json_node_ = -1;
        any_obj_node_ = -1;
        any_arr_node_ = -1;
        any_str_node_ = -1;
        any_num_node_ = -1;
        any_bool_node_ = -1;
        any_null_node_ = -1;
        active_ = false;
        allow_trailing_ws_ = true;
        cur_.states.clear();
        history_.clear();
        accepted_count_ = 0;
    }

    void reset() {
        cur_.states.clear();
        history_.clear();
        accepted_count_ = 0;
        if (!active_ || root_node_ < 0) return;
        PdaState init;
        init.stack.push_back(make_entry_frame(root_node_));
        cur_.states.push_back(std::move(init));
        normalize_states(cur_);
        history_.push_back(cur_);
    }

    // Snapshot / restore for speculative verification & branching.
    PdaStateSet snapshot() const { return cur_; }

    void restore(const PdaStateSet& snap) {
        cur_ = snap;
        history_.clear();
        history_.push_back(cur_);
        accepted_count_ = 0;
    }

    // Roll back the last `k` accepted tokens (sglang/xgrammar_backend.py contract).
    bool rollback(size_t k) {
        if (!active_ || k == 0) return true;
        if (k > accepted_count_ || history_.size() <= k) return false;
        history_.resize(history_.size() - k);
        accepted_count_ -= k;
        cur_ = history_.back();
        return true;
    }

    // Test whether raw byte string is accepted from current state without mutating state.
    bool can_accept_bytes(const char* data, size_t len, bool literal_only = false) const {
        if (!active_) return true;
        PdaStateSet tmp = cur_;
        for (size_t i = 0; i < len; ++i) {
            PdaStateSet nxt;
            step_byte(tmp, (uint8_t)data[i], nxt, literal_only);
            if (nxt.states.empty()) return false;
            tmp.states.swap(nxt.states);
        }
        return !tmp.states.empty();
    }

    bool can_accept_token(const CompiledSchemaVocab& vocab, int32_t tok_id) const {
        if (!active_) return true;
        if (tok_id < 0 || tok_id >= vocab.vocab_size) return false;
        if (vocab.is_eos[(size_t)tok_id]) {
            return is_accepting_set(cur_);
        }
        const std::string& p = vocab.pieces[(size_t)tok_id];
        if (p.empty()) return false;
        const bool is_spec = (vocab.is_special[(size_t)tok_id] != 0u);
        if (is_spec && !CompiledSchemaVocab::is_allowed_special_tag(p)) return false;
        return can_accept_bytes(p.data(), p.size(), is_spec);
    }

    // Advance PDA by one token ID (recording state snapshot for rollback(k)).
    bool accept_token(const CompiledSchemaVocab& vocab, int32_t tok_id) {
        if (!active_) return true;
        if (tok_id < 0 || tok_id >= vocab.vocab_size) return false;
        if (vocab.is_eos[(size_t)tok_id]) {
            if (!is_accepting_set(cur_)) return false;
            PdaStateSet done_set;
            PdaState ds;
            ds.done = true;
            done_set.states.push_back(std::move(ds));
            cur_.states.swap(done_set.states);
            history_.push_back(cur_);
            ++accepted_count_;
            return true;
        }
        const std::string& p = vocab.pieces[(size_t)tok_id];
        if (p.empty()) return false;
        const bool is_spec = (vocab.is_special[(size_t)tok_id] != 0u);
        if (is_spec && !CompiledSchemaVocab::is_allowed_special_tag(p)) return false;

        PdaStateSet tmp = cur_;
        for (size_t i = 0; i < p.size(); ++i) {
            PdaStateSet nxt;
            step_byte(tmp, (uint8_t)p[i], nxt, is_spec);
            if (nxt.states.empty()) return false;
            tmp.states.swap(nxt.states);
        }
        cur_.states.swap(tmp.states);
        history_.push_back(cur_);
        ++accepted_count_;
        return true;
    }

    // Atomic all-or-nothing multi-token advance (rolls back automatically on rejection).
    bool try_accept_tokens(const CompiledSchemaVocab& vocab, const int32_t* toks, size_t n) {
        if (!active_) return true;
        size_t done = 0;
        for (size_t i = 0; i < n; ++i) {
            if (!accept_token(vocab, toks[i])) {
                if (done > 0) rollback(done);
                return false;
            }
            ++done;
        }
        return true;
    }

    // ------------------------------------------------------------------ Bitmask Generation
    // Writes exact uint32_t mask[ceil(vocab_size / 32)] with EOS/terminal safety
    // and empty-mask fallback guard. Returns number of allowed tokens.
    int32_t fill_vocab_bitmask(const CompiledSchemaVocab& vocab, uint32_t* mask_out) const {
        if (!mask_out || vocab.vocab_size <= 0) return 0;
        const int32_t nwords = vocab.mask_words;
        if (!active_) {
            std::memset(mask_out, 0xFF, (size_t)nwords * sizeof(uint32_t));
            const int rem = vocab.vocab_size & 31;
            if (rem != 0) mask_out[nwords - 1] = (1u << rem) - 1u;
            return vocab.vocab_size;
        }

        std::memset(mask_out, 0, (size_t)nwords * sizeof(uint32_t));
        int32_t allowed_cnt = 0;

        auto allow_id = [&](int32_t id) {
            const uint32_t w = (uint32_t)id >> 5;
            const uint32_t bit = 1u << ((uint32_t)id & 31u);
            if ((mask_out[w] & bit) == 0u) {
                mask_out[w] |= bit;
                ++allowed_cnt;
            }
        };

        // 1. Compute exact 256-bit allowed first-byte mask in O(|states|).
        uint64_t bmask[4] = {0ull, 0ull, 0ull, 0ull};
        bool fast_safe_str = false;
        compute_first_byte_mask(cur_, bmask, fast_safe_str);

        // 2. Fast path when an unbounded string body (utf8_rem == 0) is active:
        //    OR in precomputed safe_str_mask in O(V/32) (~3 us) and only step non-safe pieces!
        if (fast_safe_str) {
            for (int32_t w = 0; w < nwords; ++w) {
                const uint32_t m = vocab.safe_str_mask[(size_t)w];
                mask_out[w] = m;
                allowed_cnt += __builtin_popcount(m);
            }
            for (int32_t id : vocab.non_safe_str_ids) {
                const std::string& p = vocab.pieces[(size_t)id];
                const uint8_t b0 = (uint8_t)p[0];
                if ((bmask[b0 >> 6] & (1ull << (b0 & 63u))) == 0ull) continue;
                if (can_accept_bytes(p.data(), p.size())) allow_id(id);
            }
        } else {
            // Only visit buckets whose first byte is allowed!
            for (int word = 0; word < 4; ++word) {
                uint64_t m = bmask[word];
                while (m != 0ull) {
                    const int bit = __builtin_ctzll(m);
                    m &= (m - 1ull);
                    const int b = (word << 6) | bit;
                    for (int32_t id : vocab.by_first_byte[(size_t)b]) {
                        const std::string& p = vocab.pieces[(size_t)id];
                        if (can_accept_bytes(p.data(), p.size())) allow_id(id);
                    }
                }
            }
        }

        // 3. Check XML special tag tokens (e.g. <tool_call>, </tool_call>) ONLY against kLiteral.
        if ((bmask[(uint8_t)'<' >> 6] & (1ull << ((uint8_t)'<' & 63u))) != 0ull) {
            for (int32_t id : vocab.special_tag_ids) {
                const std::string& p = vocab.pieces[(size_t)id];
                if (can_accept_bytes(p.data(), p.size(), /*literal_only=*/true)) allow_id(id);
            }
        }

        // 4. EOS / terminal-state safety.
        if (is_accepting_set(cur_)) {
            for (int32_t eid : vocab.eos_ids) allow_id(eid);
        }

        // 5. Empty-mask safety fallback: NEVER leave all logits masked to -INFINITY.
        if (allowed_cnt == 0) {
            if (!vocab.eos_ids.empty()) {
                for (int32_t eid : vocab.eos_ids) allow_id(eid);
            } else {
                allow_id(0);
            }
        }
        return allowed_cnt;
    }

    // Brute-force reference mask (for oracle self-verification of fast-path bit-identity).
    int32_t fill_vocab_bitmask_bruteforce(const CompiledSchemaVocab& vocab, uint32_t* mask_out) const {
        if (!mask_out || vocab.vocab_size <= 0) return 0;
        std::memset(mask_out, 0, (size_t)vocab.mask_words * sizeof(uint32_t));
        int32_t cnt = 0;
        for (int32_t id = 0; id < vocab.vocab_size; ++id) {
            if (can_accept_token(vocab, id)) {
                mask_out[(uint32_t)id >> 5] |= (1u << ((uint32_t)id & 31u));
                ++cnt;
            }
        }
        if (cnt == 0) {
            if (!vocab.eos_ids.empty()) {
                for (int32_t eid : vocab.eos_ids) {
                    mask_out[(uint32_t)eid >> 5] |= (1u << ((uint32_t)eid & 31u));
                    ++cnt;
                }
            } else {
                mask_out[0] |= 1u;
                cnt = 1;
            }
        }
        return cnt;
    }

  private:
    // Sub-state constants per SchemaNodeKind
    // kLiteral / kNull: sub=0 ws/start, sub=1 matching bytes at pos16
    // kBool:            sub=0 ws/start, sub=1 matching "true" at pos16, sub=2 matching "false" at pos16
    // kString:          sub=0 ws/open '"', sub=1 body (aux8=utf8_rem), sub=2 after '\', sub=3 \u hex (aux8=hex_rem)
    // kInteger:         sub=0 ws/start, sub=1 after '-', sub=2 after '0' (accept), sub=3 int digits (accept)
    // kNumber:          sub=0 ws/start, sub=1 after '-', sub=2 after '0' (accept), sub=3 int digits (accept),
    //                   sub=4 after '.', sub=5 frac digits (accept), sub=6 after e/E, sub=7 after e+/-, sub=8 exp digits (accept)
    // kObject:          sub=0 ws/open '{', sub=1 first key or '}', sub=2 matching declared key (cand64, pos16),
    //                   sub=3 matching additional key string (sub-frame pushed!), sub=4 wait ':', sub=5 wait val,
    //                   sub=6 after val (',' or '}'), sub=7 need key (after ',')
    // kArray:           sub=0 ws/open '[', sub=1 first item or ']', sub=2 after item (',' or ']'), sub=3 need item
    // kEnum:            sub=0 ws/start, sub=1 matching literals (cand64, pos16)
    // kSeq:             sub=0 advancing active_idx
    // kAnyOf / kAnyJson: expanded in normalize_states

    static constexpr uint8_t kSubStart       = 0;
    static constexpr uint8_t kStrBody        = 1;
    static constexpr uint8_t kStrEsc         = 2;
    static constexpr uint8_t kStrHex         = 3;

    static constexpr uint8_t kNumAfterSign   = 1;
    static constexpr uint8_t kNumAfterZero   = 2;
    static constexpr uint8_t kNumIntDigits   = 3;
    static constexpr uint8_t kNumDot         = 4;
    static constexpr uint8_t kNumFracDigits  = 5;
    static constexpr uint8_t kNumExp         = 6;
    static constexpr uint8_t kNumExpSign     = 7;
    static constexpr uint8_t kNumExpDigits   = 8;

    static constexpr uint8_t kObjFirstOrClose = 1;
    static constexpr uint8_t kObjMatchKey     = 2;
    static constexpr uint8_t kObjWaitColon    = 3;
    static constexpr uint8_t kObjWaitVal      = 4;
    static constexpr uint8_t kObjAfterVal     = 5;
    static constexpr uint8_t kObjNeedKey      = 6;

    static constexpr uint8_t kArrFirstOrClose = 1;
    static constexpr uint8_t kArrAfterItem    = 2;
    static constexpr uint8_t kArrNeedItem     = 3;

    static inline bool is_json_ws(uint8_t c) {
        return c == ' ' || c == '\t' || c == '\n' || c == '\r';
    }
    static inline bool is_hex(uint8_t c) {
        return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F');
    }

    static inline void set_byte(uint64_t bmask[4], uint8_t b) {
        bmask[b >> 6] |= (1ull << (b & 63u));
    }
    static inline void set_ws_bytes(uint64_t bmask[4]) {
        set_byte(bmask, (uint8_t)' ');
        set_byte(bmask, (uint8_t)'\t');
        set_byte(bmask, (uint8_t)'\n');
        set_byte(bmask, (uint8_t)'\r');
    }

    static std::string canonical_jval_literal(const gxsrv::JValue& v) {
        switch (v.kind) {
            case gxsrv::JValue::kNull: return "null";
            case gxsrv::JValue::kBool: return gxsrv::jbool(v.b);
            case gxsrv::JValue::kNum:  return gxsrv::jnum(v.num);
            case gxsrv::JValue::kStr:  return gxsrv::jstr(v.str);
            case gxsrv::JValue::kArr: {
                std::string s = "[";
                for (size_t i = 0; i < v.arr.size(); ++i) {
                    if (i) s.push_back(',');
                    s += canonical_jval_literal(v.arr[i]);
                }
                s.push_back(']');
                return s;
            }
            case gxsrv::JValue::kObj: {
                std::string s = "{";
                const size_t n = std::min(v.keys.size(), v.vals.size());
                for (size_t i = 0; i < n; ++i) {
                    if (i) s.push_back(',');
                    s += gxsrv::jstr(v.keys[i]);
                    s.push_back(':');
                    s += canonical_jval_literal(v.vals[i]);
                }
                s.push_back('}');
                return s;
            }
        }
        return "null";
    }

    // Exact integer prefix reachability in [lo, hi] using 128-bit arithmetic (zero overflow).
    static inline bool can_reach_int_range(bool neg, uint64_t abs_val, int digits,
                                           int max_digits, int64_t lo, int64_t hi) {
        if (lo > hi) return false;
        if (digits == 1 && abs_val == 0ull) {
            return (!neg) && (0 >= lo && 0 <= hi);
        }
        __int128 p10 = 1;
        const int rem = max_digits - digits;
        for (int k = 0; k <= rem; ++k) {
            const __int128 a = (__int128)abs_val * p10;
            const __int128 b = a + (p10 - 1);
            if (!neg) {
                if (a <= (__int128)hi && b >= (__int128)lo) return true;
                if (a > (__int128)hi) break;
            } else {
                if (-b <= (__int128)hi && -a >= (__int128)lo) return true;
                if (-a < (__int128)lo) break;
            }
            if (k < rem) p10 *= 10;
        }
        return false;
    }

    static inline bool int_value_in_range(bool neg, uint64_t abs_val, const SchemaNode& nd) {
        if (!nd.has_min && !nd.has_max) return true;
        const __int128 v = neg ? -(__int128)abs_val : (__int128)abs_val;
        if (nd.has_min && v < (__int128)nd.min_int) return false;
        if (nd.has_max && v > (__int128)nd.max_int) return false;
        return true;
    }

    static inline double pow10_small(int e) {
        double p = 1.0;
        for (int i = 0; i < e; ++i) p *= 10.0;
        return p;
    }

    static inline double num_frame_val(bool neg, uint64_t ipart, uint64_t fpart, int fdigs) {
        double mag = (double)ipart;
        if (fdigs > 0) mag += (double)fpart / pow10_small(fdigs);
        return neg ? -mag : mag;
    }

    // Exact closed attainable bounds for bounded kNumber with up to max_fdig = 9 fractional digits
    // (v0.6.0-rc2 Bug 3A: replaces exclusive upper-bound `mag1 = mag0 + step` to eliminate deadlock).
    static constexpr uint64_t kFracScale9 = 1000000000ull;  // 10^9

    static inline double num_val9(bool neg, uint64_t ipart, uint64_t f9) {
        const double mag = (double)ipart + (double)f9 / (double)kFracScale9;
        return neg ? -mag : mag;
    }

    static inline bool num_value_in_range(bool neg, uint64_t ipart, uint64_t fpart, int fdigs,
                                          const SchemaNode& nd) {
        if (!nd.has_min && !nd.has_max) return true;
        const double v = num_frame_val(neg, ipart, fpart, fdigs);
        if (nd.has_min && v < nd.min_num) return false;
        if (nd.has_max && v > nd.max_num) return false;
        return true;
    }

    static inline bool can_reach_num_frac(bool neg, uint64_t ipart, uint64_t fpart, int fdigs,
                                          const SchemaNode& nd) {
        if (!nd.has_min && !nd.has_max) return true;
        if (fdigs < 0 || fdigs > 9) return false;
        const double lo = nd.has_min ? nd.min_num : -std::numeric_limits<double>::infinity();
        const double hi = nd.has_max ? nd.max_num :  std::numeric_limits<double>::infinity();
        if (lo > hi) return false;
        if (fdigs > 0 && num_value_in_range(neg, ipart, fpart, fdigs, nd)) return true;

        uint64_t rem_p10 = 1ull;
        for (int i = 0; i < 9 - fdigs; ++i) rem_p10 *= 10ull;
        const uint64_t f_min9 = fpart * rem_p10;
        const uint64_t f_max9 = f_min9 + (rem_p10 - 1ull);
        const double v_min = num_val9(neg, ipart, f_min9);
        const double v_max = num_val9(neg, ipart, f_max9);
        if (!neg) {
            if (v_min > hi || v_max < lo) return false;
            if ((v_min >= lo && v_min <= hi) || (v_max >= lo && v_max <= hi)) return true;
            // Strict interior containment (v_min < lo <= hi < v_max): locate smallest valid 9-digit f.
            uint64_t l = f_min9, r = f_max9;
            while (l < r) {
                const uint64_t mid = l + ((r - l) >> 1);
                if (num_val9(false, ipart, mid) < lo) l = mid + 1ull;
                else r = mid;
            }
            const double vc = num_val9(false, ipart, l);
            return vc >= lo && vc <= hi;
        } else {
            if (v_max > hi || v_min < lo) return false;
            if ((v_min >= lo && v_min <= hi) || (v_max >= lo && v_max <= hi)) return true;
            // Strict interior containment (v_max < lo <= hi < v_min): locate smallest valid 9-digit f.
            uint64_t l = f_min9, r = f_max9;
            while (l < r) {
                const uint64_t mid = l + ((r - l) >> 1);
                if (num_val9(true, ipart, mid) > hi) l = mid + 1ull;
                else r = mid;
            }
            const double vc = num_val9(true, ipart, l);
            return vc >= lo && vc <= hi;
        }
    }

    static inline bool can_reach_num_int(bool neg, uint64_t abs_val, int digits, bool allow_more_int,
                                         const SchemaNode& nd, bool allow_frac = true) {
        if (!nd.has_min && !nd.has_max) return true;
        const double lo = nd.has_min ? nd.min_num : -std::numeric_limits<double>::infinity();
        const double hi = nd.has_max ? nd.max_num :  std::numeric_limits<double>::infinity();
        if (lo > hi) return false;
        const bool use_frac = allow_frac && (nd.kind == SchemaNodeKind::kNumber);
        const int rem = allow_more_int ? std::max(0, 12 - digits) : 0;
        __uint128_t p10 = 1u;
        for (int k = 0; k <= rem; ++k) {
            const __uint128_t i_lo128 = (__uint128_t)abs_val * p10;
            const __uint128_t i_hi128 = i_lo128 + (p10 - 1u);
            if (i_lo128 > (__uint128_t)UINT64_MAX) break;
            const uint64_t i_lo = (uint64_t)i_lo128;
            const uint64_t i_hi = (i_hi128 <= (__uint128_t)UINT64_MAX) ? (uint64_t)i_hi128 : UINT64_MAX;
            if (!use_frac) {
                const double min_mag = (double)i_lo;
                const double max_mag = (double)i_hi;
                if (!neg) {
                    if (min_mag > hi) break;
                    if (max_mag >= lo) {
                        if ((min_mag >= lo && min_mag <= hi) || (max_mag >= lo && max_mag <= hi)) return true;
                        const double c = std::ceil(lo);
                        if (c <= hi && c >= min_mag && c <= max_mag) return true;
                    }
                } else {
                    if (-min_mag < lo) break;
                    if (-max_mag <= hi) {
                        if ((-min_mag >= lo && -min_mag <= hi) || (-max_mag >= lo && -max_mag <= hi)) return true;
                        const double c = std::ceil(-hi);
                        if (c <= -lo && c >= min_mag && c <= max_mag) return true;
                    }
                }
            } else if (i_lo == i_hi) {
                if (can_reach_num_frac(neg, i_lo, 0ull, 0, nd)) return true;
                if (!neg && (double)i_lo > hi) break;
                if (neg && -(double)i_lo < lo) break;
            } else {
                const double min_mag = (double)i_lo;
                const double max_mag = (double)i_hi + (double)(kFracScale9 - 1ull) / (double)kFracScale9;
                if (!neg) {
                    if (min_mag > hi) break;
                    if (max_mag >= lo) {
                        if ((min_mag >= lo && min_mag <= hi) || (max_mag >= lo && max_mag <= hi)) return true;
                        const double fl = std::floor(lo);
                        const uint64_t ic =
                            (fl <= min_mag) ? i_lo : (fl >= (double)i_hi ? i_hi : (uint64_t)fl);
                        if (can_reach_num_frac(false, ic, 0ull, 0, nd)) return true;
                        if (ic < i_hi && can_reach_num_frac(false, ic + 1ull, 0ull, 0, nd)) return true;
                    }
                } else {
                    if (-min_mag < lo) break;
                    if (-max_mag <= hi) {
                        if ((-min_mag >= lo && -min_mag <= hi) || (-max_mag >= lo && -max_mag <= hi)) return true;
                        const double fl = std::floor(-hi);
                        const uint64_t ic =
                            (fl <= min_mag) ? i_lo : (fl >= (double)i_hi ? i_hi : (uint64_t)fl);
                        if (can_reach_num_frac(true, ic, 0ull, 0, nd)) return true;
                        if (ic < i_hi && can_reach_num_frac(true, ic + 1ull, 0ull, 0, nd)) return true;
                    }
                }
            }
            if (k < rem) p10 *= 10u;
        }
        return false;
    }

    int32_t add_node(SchemaNode&& n) {
        const int32_t id = (int32_t)nodes_.size();
        nodes_.push_back(std::move(n));
        return id;
    }

    void ensure_builtins() {
        if (any_json_node_ >= 0) return;
        SchemaNode n_any;  n_any.kind  = SchemaNodeKind::kAnyJson;
        SchemaNode n_null; n_null.kind = SchemaNodeKind::kNull;
        SchemaNode n_bool; n_bool.kind = SchemaNodeKind::kBool;
        SchemaNode n_str;  n_str.kind  = SchemaNodeKind::kString;
        SchemaNode n_num;  n_num.kind  = SchemaNodeKind::kNumber;
        SchemaNode n_obj;  n_obj.kind  = SchemaNodeKind::kObject;
        SchemaNode n_arr;  n_arr.kind  = SchemaNodeKind::kArray;

        any_json_node_ = add_node(std::move(n_any));
        any_null_node_ = add_node(std::move(n_null));
        any_bool_node_ = add_node(std::move(n_bool));
        any_str_node_  = add_node(std::move(n_str));
        any_num_node_  = add_node(std::move(n_num));

        n_obj.additional_properties = true;
        n_obj.additional_node = any_json_node_;
        any_obj_node_ = add_node(std::move(n_obj));

        n_arr.item_node = any_json_node_;
        any_arr_node_ = add_node(std::move(n_arr));
    }

    static const gxsrv::JValue* resolve_local_ref(const gxsrv::JValue& root, const std::string& ref) {
        const char* p = nullptr;
        const gxsrv::JValue* defs = nullptr;
        if (ref.rfind("#/$defs/", 0) == 0) {
            defs = root.find("$defs");
            p = ref.c_str() + 8;
        } else if (ref.rfind("#/definitions/", 0) == 0) {
            defs = root.find("definitions");
            p = ref.c_str() + 14;
        }
        if (!defs || defs->kind != gxsrv::JValue::kObj || !p || !*p) return nullptr;
        return defs->find(p);
    }

    int32_t compile_node(const gxsrv::JValue& sc, const gxsrv::JValue& root, bool strict,
                         std::unordered_map<std::string, int32_t>& ref_cache, int depth,
                         std::string& err) {
        if (depth > 20) {
            err = "schema nesting too deep";
            return -1;
        }
        if (sc.kind != gxsrv::JValue::kObj) {
            return any_json_node_;
        }

        // Local $ref resolution (#/$defs/X or #/definitions/X)
        if (const gxsrv::JValue* r = sc.find("$ref")) {
            if (r->kind == gxsrv::JValue::kStr) {
                auto it = ref_cache.find(r->str);
                if (it != ref_cache.end()) return it->second;
                const gxsrv::JValue* target = resolve_local_ref(root, r->str);
                if (!target) {
                    err = "unresolved $ref: " + r->str;
                    return -1;
                }
                const int32_t id = compile_node(*target, root, strict, ref_cache, depth + 1, err);
                if (id >= 0) ref_cache[r->str] = id;
                return id;
            }
        }

        // const
        if (const gxsrv::JValue* cv = sc.find("const")) {
            SchemaNode nd;
            nd.kind = SchemaNodeKind::kLiteral;
            nd.literal = canonical_jval_literal(*cv);
            nd.allow_leading_ws = true;
            return add_node(std::move(nd));
        }

        // enum
        if (const gxsrv::JValue* ev = sc.find("enum")) {
            if (ev->kind != gxsrv::JValue::kArr || ev->arr.empty()) {
                err = "schema enum must be a non-empty array";
                return -1;
            }
            if (ev->arr.size() <= 64) {
                SchemaNode nd;
                nd.kind = SchemaNodeKind::kEnum;
                nd.enum_lits.reserve(ev->arr.size());
                for (const gxsrv::JValue& item : ev->arr) {
                    nd.enum_lits.push_back(canonical_jval_literal(item));
                }
                return add_node(std::move(nd));
            }
            SchemaNode alt;
            alt.kind = SchemaNodeKind::kAnyOf;
            for (const gxsrv::JValue& item : ev->arr) {
                SchemaNode lit;
                lit.kind = SchemaNodeKind::kLiteral;
                lit.literal = canonical_jval_literal(item);
                lit.allow_leading_ws = true;
                alt.children.push_back(add_node(std::move(lit)));
            }
            return add_node(std::move(alt));
        }

        // anyOf / oneOf
        const gxsrv::JValue* alts = sc.find("anyOf");
        if (!alts) alts = sc.find("oneOf");
        if (alts) {
            if (alts->kind != gxsrv::JValue::kArr || alts->arr.empty()) {
                err = "anyOf/oneOf must be a non-empty array";
                return -1;
            }
            SchemaNode nd;
            nd.kind = SchemaNodeKind::kAnyOf;
            nd.children.reserve(alts->arr.size());
            for (const gxsrv::JValue& sub : alts->arr) {
                const int32_t cid = compile_node(sub, root, strict, ref_cache, depth + 1, err);
                if (cid < 0) return -1;
                nd.children.push_back(cid);
            }
            return add_node(std::move(nd));
        }

        // Determine type (string, array of strings, or inferred from properties/items)
        const gxsrv::JValue* ty = sc.find("type");
        if (ty && ty->kind == gxsrv::JValue::kArr) {
            if (ty->arr.empty()) {
                err = "schema type array cannot be empty";
                return -1;
            }
            SchemaNode nd;
            nd.kind = SchemaNodeKind::kAnyOf;
            for (const gxsrv::JValue& t : ty->arr) {
                if (t.kind != gxsrv::JValue::kStr) continue;
                gxsrv::JValue sub = sc;
                for (size_t i = 0; i < sub.keys.size(); ++i) {
                    if (sub.keys[i] == "type") { sub.vals[i] = t; break; }
                }
                const int32_t cid = compile_node(sub, root, strict, ref_cache, depth + 1, err);
                if (cid < 0) return -1;
                nd.children.push_back(cid);
            }
            if (nd.children.empty()) return any_json_node_;
            if (nd.children.size() == 1) return nd.children[0];
            return add_node(std::move(nd));
        }

        std::string tname;
        if (ty && ty->kind == gxsrv::JValue::kStr) {
            tname = ty->str;
        } else if (sc.find("properties") != nullptr) {
            tname = "object";
        } else if (sc.find("items") != nullptr) {
            tname = "array";
        } else {
            return any_json_node_;
        }

        if (tname == "null")    return any_null_node_;
        if (tname == "boolean") return any_bool_node_;

        if (tname == "string") {
            SchemaNode nd;
            nd.kind = SchemaNodeKind::kString;
            if (const gxsrv::JValue* mn = sc.find("minLength")) {
                nd.min_length = std::max(0, (int32_t)mn->as_int(0));
            }
            if (const gxsrv::JValue* mx = sc.find("maxLength")) {
                nd.max_length = std::max(nd.min_length, (int32_t)mx->as_int(std::numeric_limits<int32_t>::max()));
            }
            return add_node(std::move(nd));
        }

        if (tname == "integer") {
            SchemaNode nd;
            nd.kind = SchemaNodeKind::kInteger;
            if (const gxsrv::JValue* mn = sc.find("minimum")) {
                nd.has_min = true;
                nd.min_int = (int64_t)std::ceil(mn->as_num(0.0));
            }
            if (const gxsrv::JValue* emn = sc.find("exclusiveMinimum")) {
                nd.has_min = true;
                const int64_t v = (int64_t)std::floor(emn->as_num(0.0)) + 1;
                if (v > nd.min_int) nd.min_int = v;
            }
            if (const gxsrv::JValue* mx = sc.find("maximum")) {
                nd.has_max = true;
                nd.max_int = (int64_t)std::floor(mx->as_num(0.0));
            }
            if (const gxsrv::JValue* emx = sc.find("exclusiveMaximum")) {
                nd.has_max = true;
                const int64_t v = (int64_t)std::ceil(emx->as_num(0.0)) - 1;
                if (v < nd.max_int) nd.max_int = v;
            }
            if (nd.has_min && nd.has_max && nd.min_int > nd.max_int) {
                err = "integer minimum > maximum";
                return -1;
            }
            return add_node(std::move(nd));
        }

        if (tname == "number") {
            SchemaNode nd;
            nd.kind = SchemaNodeKind::kNumber;
            if (const gxsrv::JValue* mn = sc.find("minimum")) {
                nd.has_min = true;
                nd.min_num = mn->as_num(-std::numeric_limits<double>::infinity());
            }
            if (const gxsrv::JValue* mx = sc.find("maximum")) {
                nd.has_max = true;
                nd.max_num = mx->as_num(std::numeric_limits<double>::infinity());
            }
            if (nd.has_min && nd.has_max && nd.min_num > nd.max_num) {
                err = "number minimum > maximum";
                return -1;
            }
            return add_node(std::move(nd));
        }

        if (tname == "array") {
            SchemaNode nd;
            nd.kind = SchemaNodeKind::kArray;
            nd.item_node = any_json_node_;
            if (const gxsrv::JValue* it = sc.find("items")) {
                const int32_t cid = compile_node(*it, root, strict, ref_cache, depth + 1, err);
                if (cid < 0) return -1;
                nd.item_node = cid;
            }
            if (const gxsrv::JValue* mn = sc.find("minItems")) {
                nd.min_items = std::max(0, (int32_t)mn->as_int(0));
            }
            if (const gxsrv::JValue* mx = sc.find("maxItems")) {
                nd.max_items = std::max(nd.min_items, (int32_t)mx->as_int(std::numeric_limits<int32_t>::max()));
            }
            return add_node(std::move(nd));
        }

        if (tname == "object") {
            SchemaNode nd;
            nd.kind = SchemaNodeKind::kObject;
            nd.additional_properties = true;
            nd.additional_node = any_json_node_;

            std::unordered_map<std::string, bool> req_set;
            if (const gxsrv::JValue* req = sc.find("required")) {
                if (req->kind == gxsrv::JValue::kArr) {
                    for (const gxsrv::JValue& rk : req->arr) {
                        if (rk.kind == gxsrv::JValue::kStr) req_set[rk.str] = true;
                    }
                }
            }

            if (const gxsrv::JValue* props = sc.find("properties")) {
                if (props->kind == gxsrv::JValue::kObj) {
                    if (strict) nd.additional_properties = false;
                    const size_t np = std::min(props->keys.size(), props->vals.size());
                    if (np > 64) {
                        err = "object schema exceeds 64 declared properties";
                        return -1;
                    }
                    nd.props.reserve(np);
                    for (size_t i = 0; i < np; ++i) {
                        const int32_t vid = compile_node(props->vals[i], root, strict, ref_cache, depth + 1, err);
                        if (vid < 0) return -1;
                        ObjectPropSpec ps;
                        ps.name     = props->keys[i];
                        ps.json_key = gxsrv::jstr(ps.name);
                        ps.val_node = vid;
                        ps.required = (req_set.find(ps.name) != req_set.end());
                        if (ps.required) nd.required_mask |= (1ull << i);
                        nd.all_props_mask |= (1ull << i);
                        nd.props.push_back(std::move(ps));
                    }
                }
            }

            if (const gxsrv::JValue* ap = sc.find("additionalProperties")) {
                if (ap->kind == gxsrv::JValue::kBool) {
                    nd.additional_properties = ap->b;
                } else if (ap->kind == gxsrv::JValue::kObj) {
                    nd.additional_properties = true;
                    const int32_t aid = compile_node(*ap, root, strict, ref_cache, depth + 1, err);
                    if (aid < 0) return -1;
                    nd.additional_node = aid;
                }
            }

            // If required includes keys not in properties and additionalProperties is false,
            // keep schema consistent by allowing those required keys as AnyJson.
            if (!nd.additional_properties) {
                for (const auto& kv : req_set) {
                    bool found = false;
                    for (const auto& p : nd.props) {
                        if (p.name == kv.first) { found = true; break; }
                    }
                    if (!found && nd.props.size() < 64) {
                        const size_t idx = nd.props.size();
                        nd.props.push_back(ObjectPropSpec{kv.first, gxsrv::jstr(kv.first), any_json_node_, true});
                        nd.required_mask  |= (1ull << idx);
                        nd.all_props_mask |= (1ull << idx);
                    }
                }
            }

            return add_node(std::move(nd));
        }

        err = "unsupported schema type: " + tname;
        return -1;
    }

    // ------------------------------------------------------------------ PDA Engine
    PdaFrame make_entry_frame(int32_t node_id) const {
        PdaFrame f;
        f.node_id = node_id;
        f.sub = kSubStart;
        f.aux8 = 0;
        f.active_idx = 0;
        return f;
    }

    static bool is_accepting_set(const PdaStateSet& ss) {
        for (const PdaState& s : ss.states) {
            if (s.done) return true;
        }
        return false;
    }

    static bool has_non_done_non_ws(const PdaStateSet& ss) {
        for (const PdaState& s : ss.states) {
            if (!s.done) return true;
        }
        return false;
    }

    // Pop the completed top frame and advance its parent frame (or mark root done).
    void pop_and_advance(PdaState& s) const {
        if (s.stack.empty()) {
            s.done = true;
            return;
        }
        s.stack.pop_back();
        if (s.stack.empty()) {
            s.done = true;
            s.trail_ws = 0;
            return;
        }
        PdaFrame& par = s.stack.back();
        const SchemaNode& pn = nodes_[(size_t)par.node_id];
        if (pn.kind == SchemaNodeKind::kObject) {
            if (par.sub == kObjMatchKey && par.active_idx == -2) {
                // Finished parsing an arbitrary additionalProperties key string.
                par.sub = kObjWaitColon;
                par.aux8 = 0;
            } else if (par.sub == kObjWaitVal) {
                par.sub = kObjAfterVal;
                par.aux8 = 0;
            }
        } else if (pn.kind == SchemaNodeKind::kArray) {
            par.sub = kArrAfterItem;
            par.aux8 = 0;
        } else if (pn.kind == SchemaNodeKind::kSeq) {
            par.active_idx += 1;
            par.sub = kSubStart;
        }
    }

    // Expand all unconditional epsilon transitions and fork optional epsilon-pops
    // (e.g. completed integers/numbers/enums) so every state in `ss` is ready to consume 1 byte.
    void normalize_states(PdaStateSet& ss) const {
        std::vector<PdaState> work = std::move(ss.states);
        ss.states.clear();
        std::vector<PdaState> ready;
        ready.reserve(work.size() * 2 + 4);

        size_t head = 0;
        while (head < work.size() && ready.size() < kMaxActiveStates * 2) {
            PdaState st = std::move(work[head++]);
            if (st.done) {
                ready.push_back(std::move(st));
                continue;
            }
            if (st.stack.empty()) {
                st.done = true;
                ready.push_back(std::move(st));
                continue;
            }
            const PdaFrame& top = st.stack.back();
            const SchemaNode& nd = nodes_[(size_t)top.node_id];

            // Unconditional expansions:
            if (nd.kind == SchemaNodeKind::kAnyOf) {
                for (int32_t cid : nd.children) {
                    if (work.size() >= kMaxActiveStates * 4) break;
                    PdaState br = st;
                    br.stack.back() = make_entry_frame(cid);
                    work.push_back(std::move(br));
                }
                continue;
            }
            if (nd.kind == SchemaNodeKind::kAnyJson) {
                const bool allow_compound = ((int)st.stack.size() < kMaxPdaDepth - 2);
                const int32_t choices[6] = {
                    any_str_node_, any_num_node_, any_bool_node_, any_null_node_,
                    any_obj_node_, any_arr_node_
                };
                const int nch = allow_compound ? 6 : 4;
                for (int i = 0; i < nch; ++i) {
                    if (work.size() >= kMaxActiveStates * 4) break;
                    PdaState br = st;
                    br.stack.back() = make_entry_frame(choices[i]);
                    work.push_back(std::move(br));
                }
                continue;
            }
            if (nd.kind == SchemaNodeKind::kSeq) {
                if (top.active_idx >= (int16_t)nd.children.size()) {
                    pop_and_advance(st);
                    work.push_back(std::move(st));
                } else if ((int)st.stack.size() < kMaxPdaDepth) {
                    const int32_t cid = nd.children[(size_t)top.active_idx];
                    st.stack.push_back(make_entry_frame(cid));
                    work.push_back(std::move(st));
                }
                continue;
            }
            if (nd.kind == SchemaNodeKind::kLiteral && nd.literal.empty()) {
                pop_and_advance(st);
                work.push_back(std::move(st));
                continue;
            }

            // Optional epsilon-pop (state can BOTH keep consuming bytes OR terminate here):
            bool can_pop_now = false;
            if (nd.kind == SchemaNodeKind::kInteger) {
                if (top.sub == kNumAfterZero || top.sub == kNumIntDigits) {
                    const bool neg = (top.flags8 & 1u) != 0u;
                    can_pop_now = int_value_in_range(neg, top.val64, nd);
                }
            } else if (nd.kind == SchemaNodeKind::kNumber) {
                if (top.sub == kNumAfterZero || top.sub == kNumIntDigits ||
                    top.sub == kNumFracDigits || top.sub == kNumExpDigits) {
                    const bool neg = (top.flags8 & 1u) != 0u;
                    const int fdigs = (top.sub == kNumFracDigits) ? (int)top.extra16 : 0;
                    can_pop_now = num_value_in_range(neg, top.val64, top.frac64, fdigs, nd);
                }
            } else if (nd.kind == SchemaNodeKind::kEnum && top.sub == 1) {
                uint64_t m = top.cand64;
                while (m != 0ull) {
                    const int idx = __builtin_ctzll(m);
                    m &= (m - 1ull);
                    if (top.pos16 == (uint16_t)nd.enum_lits[(size_t)idx].size()) {
                        can_pop_now = true;
                        break;
                    }
                }
            }

            if (can_pop_now && work.size() < kMaxActiveStates * 4) {
                PdaState popped = st;
                pop_and_advance(popped);
                work.push_back(std::move(popped));
            }

            // Keep the byte-consuming state if it still has valid transitions:
            ready.push_back(std::move(st));
        }

        std::sort(ready.begin(), ready.end());
        ready.erase(std::unique(ready.begin(), ready.end()), ready.end());
        if (ready.size() > kMaxActiveStates) ready.resize(kMaxActiveStates);
        ss.states = std::move(ready);
    }

    // Consume 1 byte `c` from a single normalized state `st`, pushing resulting state(s) into `out`.
    void step_one_state(const PdaState& st, uint8_t c, std::vector<PdaState>& out,
                        bool literal_only = false) const {
        if (st.done) {
            if (!literal_only && allow_trailing_ws_ && is_json_ws(c) && st.trail_ws < kMaxWsRun) {
                PdaState nxt = st;
                nxt.trail_ws += 1;
                out.push_back(std::move(nxt));
            }
            return;
        }
        if (st.stack.empty()) return;

        const PdaFrame& top = st.stack.back();
        const SchemaNode& nd = nodes_[(size_t)top.node_id];
        if (literal_only && nd.kind != SchemaNodeKind::kLiteral) return;

        switch (nd.kind) {
            case SchemaNodeKind::kNull: {
                static constexpr char kLit[4] = {'n', 'u', 'l', 'l'};
                if (top.sub == kSubStart) {
                    if (is_json_ws(c) && top.aux8 < kMaxWsRun) {
                        PdaState nxt = st;
                        nxt.stack.back().aux8 += 1;
                        out.push_back(std::move(nxt));
                    } else if (c == (uint8_t)'n') {
                        PdaState nxt = st;
                        nxt.stack.back().sub = 1;
                        nxt.stack.back().pos16 = 1;
                        out.push_back(std::move(nxt));
                    }
                } else if (top.pos16 < 4u && c == (uint8_t)kLit[top.pos16]) {
                    PdaState nxt = st;
                    nxt.stack.back().pos16 += 1;
                    if (nxt.stack.back().pos16 == 4u) pop_and_advance(nxt);
                    out.push_back(std::move(nxt));
                }
                return;
            }

            case SchemaNodeKind::kBool: {
                static constexpr char kTrue[4]  = {'t', 'r', 'u', 'e'};
                static constexpr char kFalse[5] = {'f', 'a', 'l', 's', 'e'};
                if (top.sub == kSubStart) {
                    if (is_json_ws(c) && top.aux8 < kMaxWsRun) {
                        PdaState nxt = st;
                        nxt.stack.back().aux8 += 1;
                        out.push_back(std::move(nxt));
                    } else if (c == (uint8_t)'t') {
                        PdaState nxt = st;
                        nxt.stack.back().sub = 1;
                        nxt.stack.back().pos16 = 1;
                        out.push_back(std::move(nxt));
                    } else if (c == (uint8_t)'f') {
                        PdaState nxt = st;
                        nxt.stack.back().sub = 2;
                        nxt.stack.back().pos16 = 1;
                        out.push_back(std::move(nxt));
                    }
                } else if (top.sub == 1 && top.pos16 < 4u && c == (uint8_t)kTrue[top.pos16]) {
                    PdaState nxt = st;
                    nxt.stack.back().pos16 += 1;
                    if (nxt.stack.back().pos16 == 4u) pop_and_advance(nxt);
                    out.push_back(std::move(nxt));
                } else if (top.sub == 2 && top.pos16 < 5u && c == (uint8_t)kFalse[top.pos16]) {
                    PdaState nxt = st;
                    nxt.stack.back().pos16 += 1;
                    if (nxt.stack.back().pos16 == 5u) pop_and_advance(nxt);
                    out.push_back(std::move(nxt));
                }
                return;
            }

            case SchemaNodeKind::kLiteral: {
                if (top.sub == kSubStart) {
                    if (nd.allow_leading_ws && is_json_ws(c) && top.aux8 < kMaxWsRun) {
                        PdaState nxt = st;
                        nxt.stack.back().aux8 += 1;
                        out.push_back(std::move(nxt));
                    } else if (!nd.literal.empty() && c == (uint8_t)nd.literal[0]) {
                        PdaState nxt = st;
                        nxt.stack.back().sub = 1;
                        nxt.stack.back().pos16 = 1;
                        if (nxt.stack.back().pos16 == (uint16_t)nd.literal.size()) pop_and_advance(nxt);
                        out.push_back(std::move(nxt));
                    }
                } else if (top.pos16 < (uint16_t)nd.literal.size() && c == (uint8_t)nd.literal[top.pos16]) {
                    PdaState nxt = st;
                    nxt.stack.back().pos16 += 1;
                    if (nxt.stack.back().pos16 == (uint16_t)nd.literal.size()) pop_and_advance(nxt);
                    out.push_back(std::move(nxt));
                }
                return;
            }

            case SchemaNodeKind::kEnum: {
                if (top.sub == kSubStart) {
                    if (is_json_ws(c) && top.aux8 < kMaxWsRun) {
                        PdaState nxt = st;
                        nxt.stack.back().aux8 += 1;
                        out.push_back(std::move(nxt));
                        return;
                    }
                    uint64_t next_cand = 0ull;
                    bool any_done = false;
                    bool any_cont = false;
                    for (size_t i = 0; i < nd.enum_lits.size() && i < 64; ++i) {
                        if (!nd.enum_lits[i].empty() && (uint8_t)nd.enum_lits[i][0] == c) {
                            next_cand |= (1ull << i);
                            if (nd.enum_lits[i].size() == 1) any_done = true;
                            else any_cont = true;
                        }
                    }
                    if (next_cand == 0ull) return;
                    if (any_cont) {
                        PdaState nxt = st;
                        nxt.stack.back().sub = 1;
                        nxt.stack.back().pos16 = 1;
                        nxt.stack.back().cand64 = next_cand;
                        out.push_back(std::move(nxt));
                    } else if (any_done) {
                        PdaState nxt = st;
                        pop_and_advance(nxt);
                        out.push_back(std::move(nxt));
                    }
                    return;
                }
                // sub == 1: advance matching enum literals
                uint64_t next_cand = 0ull;
                bool any_done = false;
                bool any_cont = false;
                uint64_t m = top.cand64;
                while (m != 0ull) {
                    const int i = __builtin_ctzll(m);
                    m &= (m - 1ull);
                    const std::string& lit = nd.enum_lits[(size_t)i];
                    if (top.pos16 < (uint16_t)lit.size() && (uint8_t)lit[top.pos16] == c) {
                        next_cand |= (1ull << i);
                        if ((size_t)top.pos16 + 1u == lit.size()) any_done = true;
                        else any_cont = true;
                    }
                }
                if (next_cand == 0ull) return;
                if (any_cont) {
                    PdaState nxt = st;
                    nxt.stack.back().pos16 = (uint16_t)(top.pos16 + 1u);
                    nxt.stack.back().cand64 = next_cand;
                    out.push_back(std::move(nxt));
                } else if (any_done) {
                    PdaState nxt = st;
                    pop_and_advance(nxt);
                    out.push_back(std::move(nxt));
                }
                return;
            }

            case SchemaNodeKind::kString: {
                if (top.sub == kSubStart) {
                    if (is_json_ws(c) && top.aux8 < kMaxWsRun) {
                        PdaState nxt = st;
                        nxt.stack.back().aux8 += 1;
                        out.push_back(std::move(nxt));
                    } else if (c == (uint8_t)'"') {
                        PdaState nxt = st;
                        nxt.stack.back().sub = kStrBody;
                        nxt.stack.back().aux8 = 0;  // utf8_rem = 0
                        nxt.stack.back().count16 = 0;
                        out.push_back(std::move(nxt));
                    }
                    return;
                }
                if (top.sub == kStrBody) {
                    const uint8_t urem = top.aux8;
                    if (urem > 0u) {
                        if ((c & 0xC0u) == 0x80u) {
                            PdaState nxt = st;
                            nxt.stack.back().aux8 = (uint8_t)(urem - 1u);
                            out.push_back(std::move(nxt));
                        }
                        return;
                    }
                    if (c == (uint8_t)'"') {
                        if ((int32_t)top.count16 >= nd.min_length) {
                            PdaState nxt = st;
                            pop_and_advance(nxt);
                            out.push_back(std::move(nxt));
                        }
                        return;
                    }
                    if ((int32_t)top.count16 >= nd.max_length) return;
                    if (c == (uint8_t)'\\') {
                        PdaState nxt = st;
                        nxt.stack.back().sub = kStrEsc;
                        nxt.stack.back().count16 = (uint16_t)std::min<uint32_t>(65535u, (uint32_t)top.count16 + 1u);
                        out.push_back(std::move(nxt));
                        return;
                    }
                    if (c >= 0x20u && c <= 0x7Eu) {
                        PdaState nxt = st;
                        nxt.stack.back().count16 = (uint16_t)std::min<uint32_t>(65535u, (uint32_t)top.count16 + 1u);
                        out.push_back(std::move(nxt));
                        return;
                    }
                    if ((c & 0xE0u) == 0xC0u && c >= 0xC2u) {
                        PdaState nxt = st;
                        nxt.stack.back().aux8 = 1u;
                        nxt.stack.back().count16 = (uint16_t)std::min<uint32_t>(65535u, (uint32_t)top.count16 + 1u);
                        out.push_back(std::move(nxt));
                        return;
                    }
                    if ((c & 0xF0u) == 0xE0u) {
                        PdaState nxt = st;
                        nxt.stack.back().aux8 = 2u;
                        nxt.stack.back().count16 = (uint16_t)std::min<uint32_t>(65535u, (uint32_t)top.count16 + 1u);
                        out.push_back(std::move(nxt));
                        return;
                    }
                    if ((c & 0xF8u) == 0xF0u && c <= 0xF4u) {
                        PdaState nxt = st;
                        nxt.stack.back().aux8 = 3u;
                        nxt.stack.back().count16 = (uint16_t)std::min<uint32_t>(65535u, (uint32_t)top.count16 + 1u);
                        out.push_back(std::move(nxt));
                        return;
                    }
                    return;
                }
                if (top.sub == kStrEsc) {
                    if (c == '"' || c == '\\' || c == '/' || c == 'b' || c == 'f' ||
                        c == 'n' || c == 'r' || c == 't') {
                        PdaState nxt = st;
                        nxt.stack.back().sub = kStrBody;
                        nxt.stack.back().aux8 = 0u;
                        out.push_back(std::move(nxt));
                    } else if (c == 'u') {
                        PdaState nxt = st;
                        nxt.stack.back().sub = kStrHex;
                        nxt.stack.back().aux8 = 4u;
                        out.push_back(std::move(nxt));
                    }
                    return;
                }
                if (top.sub == kStrHex) {
                    if (is_hex(c)) {
                        PdaState nxt = st;
                        nxt.stack.back().aux8 = (uint8_t)(top.aux8 - 1u);
                        if (nxt.stack.back().aux8 == 0u) nxt.stack.back().sub = kStrBody;
                        out.push_back(std::move(nxt));
                    }
                    return;
                }
                return;
            }

            case SchemaNodeKind::kInteger: {
                const int64_t lo = nd.has_min ? nd.min_int : std::numeric_limits<int64_t>::min();
                const int64_t hi = nd.has_max ? nd.max_int : std::numeric_limits<int64_t>::max();
                if (top.sub == kSubStart) {
                    if (is_json_ws(c) && top.aux8 < kMaxWsRun) {
                        PdaState nxt = st;
                        nxt.stack.back().aux8 += 1;
                        out.push_back(std::move(nxt));
                        return;
                    }
                    if (c == (uint8_t)'-') {
                        bool ok_neg = (!nd.has_min || lo < 0);
                        if (ok_neg && (nd.has_min || nd.has_max)) {
                            ok_neg = false;
                            for (uint64_t d = 1; d <= 9; ++d) {
                                if (can_reach_int_range(true, d, 1, kMaxIntDigits, lo, hi)) {
                                    ok_neg = true;
                                    break;
                                }
                            }
                        }
                        if (ok_neg) {
                            PdaState nxt = st;
                            nxt.stack.back().sub = kNumAfterSign;
                            nxt.stack.back().flags8 = 1u;  // neg = true
                            nxt.stack.back().aux8 = 0u;
                            nxt.stack.back().val64 = 0ull;
                            out.push_back(std::move(nxt));
                        }
                        return;
                    }
                    if (c == (uint8_t)'0') {
                        if (can_reach_int_range(false, 0ull, 1, kMaxIntDigits, lo, hi)) {
                            PdaState nxt = st;
                            nxt.stack.back().sub = kNumAfterZero;
                            nxt.stack.back().flags8 = 0u;
                            nxt.stack.back().aux8 = 1u;
                            nxt.stack.back().val64 = 0ull;
                            out.push_back(std::move(nxt));
                        }
                        return;
                    }
                    if (c >= (uint8_t)'1' && c <= (uint8_t)'9') {
                        const uint64_t d = (uint64_t)(c - (uint8_t)'0');
                        if (can_reach_int_range(false, d, 1, kMaxIntDigits, lo, hi)) {
                            PdaState nxt = st;
                            nxt.stack.back().sub = kNumIntDigits;
                            nxt.stack.back().flags8 = 0u;
                            nxt.stack.back().aux8 = 1u;
                            nxt.stack.back().val64 = d;
                            out.push_back(std::move(nxt));
                        }
                    }
                    return;
                }
                if (top.sub == kNumAfterSign) {
                    if (c >= (uint8_t)'1' && c <= (uint8_t)'9') {
                        const uint64_t d = (uint64_t)(c - (uint8_t)'0');
                        if (can_reach_int_range(true, d, 1, kMaxIntDigits, lo, hi)) {
                            PdaState nxt = st;
                            nxt.stack.back().sub = kNumIntDigits;
                            nxt.stack.back().aux8 = 1u;
                            nxt.stack.back().val64 = d;
                            out.push_back(std::move(nxt));
                        }
                    }
                    return;
                }
                if (top.sub == kNumIntDigits) {
                    if (c >= (uint8_t)'0' && c <= (uint8_t)'9' && top.aux8 < kMaxIntDigits) {
                        const bool neg = (top.flags8 & 1u) != 0u;
                        const uint64_t nv = top.val64 * 10ull + (uint64_t)(c - (uint8_t)'0');
                        if (can_reach_int_range(neg, nv, (int)top.aux8 + 1, kMaxIntDigits, lo, hi)) {
                            PdaState nxt = st;
                            nxt.stack.back().aux8 = (uint8_t)(top.aux8 + 1u);
                            nxt.stack.back().val64 = nv;
                            out.push_back(std::move(nxt));
                        }
                    }
                    return;
                }
                // kNumAfterZero cannot consume more digits (handled via epsilon-pop).
                return;
            }

            case SchemaNodeKind::kNumber: {
                const bool bounded = (nd.has_min || nd.has_max);
                const int max_idig = bounded ? 12 : kMaxIntDigits;
                const int max_fdig = bounded ? 9  : kMaxFracDigits;
                if (top.sub == kSubStart) {
                    if (is_json_ws(c) && top.aux8 < kMaxWsRun) {
                        PdaState nxt = st;
                        nxt.stack.back().aux8 += 1;
                        out.push_back(std::move(nxt));
                        return;
                    }
                    if (c == (uint8_t)'-') {
                        bool ok_neg = (!nd.has_min || nd.min_num < 0.0);
                        if (ok_neg && bounded) {
                            ok_neg = can_reach_num_int(true, 0ull, 1, false, nd);
                            for (uint64_t d = 1; !ok_neg && d <= 9; ++d) {
                                if (can_reach_num_int(true, d, 1, true, nd)) ok_neg = true;
                            }
                        }
                        if (ok_neg) {
                            PdaState nxt = st;
                            nxt.stack.back().sub = kNumAfterSign;
                            nxt.stack.back().flags8 = 1u;
                            nxt.stack.back().aux8 = 0u;
                            nxt.stack.back().val64 = 0ull;
                            nxt.stack.back().frac64 = 0ull;
                            out.push_back(std::move(nxt));
                        }
                        return;
                    }
                    if (nd.has_max && nd.max_num < 0.0) return;  // must start with '-'
                    if (c == (uint8_t)'0') {
                        if (!bounded || can_reach_num_int(false, 0ull, 1, false, nd)) {
                            PdaState nxt = st;
                            nxt.stack.back().sub = kNumAfterZero;
                            nxt.stack.back().flags8 = 0u;
                            nxt.stack.back().aux8 = 1u;
                            nxt.stack.back().val64 = 0ull;
                            nxt.stack.back().frac64 = 0ull;
                            out.push_back(std::move(nxt));
                        }
                    } else if (c >= (uint8_t)'1' && c <= (uint8_t)'9') {
                        const uint64_t d = (uint64_t)(c - (uint8_t)'0');
                        if (!bounded || can_reach_num_int(false, d, 1, true, nd)) {
                            PdaState nxt = st;
                            nxt.stack.back().sub = kNumIntDigits;
                            nxt.stack.back().flags8 = 0u;
                            nxt.stack.back().aux8 = 1u;
                            nxt.stack.back().val64 = d;
                            nxt.stack.back().frac64 = 0ull;
                            out.push_back(std::move(nxt));
                        }
                    }
                    return;
                }
                if (top.sub == kNumAfterSign) {
                    if (c == (uint8_t)'0') {
                        if (!bounded || can_reach_num_int(true, 0ull, 1, false, nd)) {
                            PdaState nxt = st;
                            nxt.stack.back().sub = kNumAfterZero;
                            nxt.stack.back().aux8 = 1u;
                            nxt.stack.back().val64 = 0ull;
                            nxt.stack.back().frac64 = 0ull;
                            out.push_back(std::move(nxt));
                        }
                    } else if (c >= (uint8_t)'1' && c <= (uint8_t)'9') {
                        const uint64_t d = (uint64_t)(c - (uint8_t)'0');
                        if (!bounded || can_reach_num_int(true, d, 1, true, nd)) {
                            PdaState nxt = st;
                            nxt.stack.back().sub = kNumIntDigits;
                            nxt.stack.back().aux8 = 1u;
                            nxt.stack.back().val64 = d;
                            nxt.stack.back().frac64 = 0ull;
                            out.push_back(std::move(nxt));
                        }
                    }
                    return;
                }
                if (top.sub == kNumAfterZero || top.sub == kNumIntDigits) {
                    const bool neg = (top.flags8 & 1u) != 0u;
                    if (top.sub == kNumIntDigits && c >= (uint8_t)'0' && c <= (uint8_t)'9' &&
                        (int)top.aux8 < max_idig) {
                        const uint64_t nv = top.val64 * 10ull + (uint64_t)(c - (uint8_t)'0');
                        if (!bounded || can_reach_num_int(neg, nv, (int)top.aux8 + 1, true, nd)) {
                            PdaState nxt = st;
                            nxt.stack.back().aux8 = (uint8_t)(top.aux8 + 1u);
                            nxt.stack.back().val64 = nv;
                            out.push_back(std::move(nxt));
                        }
                    } else if (c == (uint8_t)'.') {
                        bool ok_dot = !bounded;
                        if (bounded) {
                            for (uint64_t fd = 0; fd <= 9; ++fd) {
                                if (can_reach_num_frac(neg, top.val64, fd, 1, nd)) {
                                    ok_dot = true;
                                    break;
                                }
                            }
                        }
                        if (ok_dot) {
                            PdaState nxt = st;
                            nxt.stack.back().sub = kNumDot;
                            nxt.stack.back().extra16 = 0u;
                            nxt.stack.back().frac64 = 0ull;
                            out.push_back(std::move(nxt));
                        }
                    } else if ((c == (uint8_t)'e' || c == (uint8_t)'E') && !bounded) {
                        PdaState nxt = st;
                        nxt.stack.back().sub = kNumExp;
                        nxt.stack.back().extra16 = 0u;
                        out.push_back(std::move(nxt));
                    }
                    return;
                }
                if (top.sub == kNumDot) {
                    if (c >= (uint8_t)'0' && c <= (uint8_t)'9') {
                        const bool neg = (top.flags8 & 1u) != 0u;
                        const uint64_t fd = (uint64_t)(c - (uint8_t)'0');
                        if (!bounded || can_reach_num_frac(neg, top.val64, fd, 1, nd)) {
                            PdaState nxt = st;
                            nxt.stack.back().sub = kNumFracDigits;
                            nxt.stack.back().extra16 = 1u;
                            nxt.stack.back().frac64 = fd;
                            out.push_back(std::move(nxt));
                        }
                    }
                    return;
                }
                if (top.sub == kNumFracDigits) {
                    const bool neg = (top.flags8 & 1u) != 0u;
                    if (c >= (uint8_t)'0' && c <= (uint8_t)'9' && (int)top.extra16 < max_fdig) {
                        const uint64_t nf = top.frac64 * 10ull + (uint64_t)(c - (uint8_t)'0');
                        if (!bounded || can_reach_num_frac(neg, top.val64, nf, (int)top.extra16 + 1, nd)) {
                            PdaState nxt = st;
                            nxt.stack.back().extra16 = (uint16_t)(top.extra16 + 1u);
                            nxt.stack.back().frac64 = nf;
                            out.push_back(std::move(nxt));
                        }
                    } else if ((c == (uint8_t)'e' || c == (uint8_t)'E') && !bounded) {
                        PdaState nxt = st;
                        nxt.stack.back().sub = kNumExp;
                        nxt.stack.back().extra16 = 0u;
                        out.push_back(std::move(nxt));
                    }
                    return;
                }
                if (top.sub == kNumExp) {
                    if (c == (uint8_t)'+' || c == (uint8_t)'-') {
                        PdaState nxt = st;
                        nxt.stack.back().sub = kNumExpSign;
                        out.push_back(std::move(nxt));
                    } else if (c >= (uint8_t)'0' && c <= (uint8_t)'9') {
                        PdaState nxt = st;
                        nxt.stack.back().sub = kNumExpDigits;
                        nxt.stack.back().extra16 = 1u;
                        out.push_back(std::move(nxt));
                    }
                    return;
                }
                if (top.sub == kNumExpSign) {
                    if (c >= (uint8_t)'0' && c <= (uint8_t)'9') {
                        PdaState nxt = st;
                        nxt.stack.back().sub = kNumExpDigits;
                        nxt.stack.back().extra16 = 1u;
                        out.push_back(std::move(nxt));
                    }
                    return;
                }
                if (top.sub == kNumExpDigits) {
                    if (c >= (uint8_t)'0' && c <= (uint8_t)'9' && top.extra16 < kMaxExpDigits) {
                        PdaState nxt = st;
                        nxt.stack.back().extra16 = (uint16_t)(top.extra16 + 1u);
                        out.push_back(std::move(nxt));
                    }
                    return;
                }
                return;
            }

            case SchemaNodeKind::kArray: {
                if (top.sub == kSubStart) {
                    if (is_json_ws(c) && top.aux8 < kMaxWsRun) {
                        PdaState nxt = st;
                        nxt.stack.back().aux8 += 1;
                        out.push_back(std::move(nxt));
                    } else if (c == (uint8_t)'[') {
                        PdaState nxt = st;
                        nxt.stack.back().sub = kArrFirstOrClose;
                        nxt.stack.back().aux8 = 0u;
                        nxt.stack.back().count16 = 0u;
                        out.push_back(std::move(nxt));
                    }
                    return;
                }
                if (top.sub == kArrFirstOrClose) {
                    if (is_json_ws(c) && top.aux8 < kMaxWsRun) {
                        PdaState nxt = st;
                        nxt.stack.back().aux8 += 1;
                        out.push_back(std::move(nxt));
                        return;
                    }
                    if (c == (uint8_t)']' && (int32_t)top.count16 >= nd.min_items) {
                        PdaState nxt = st;
                        pop_and_advance(nxt);
                        out.push_back(std::move(nxt));
                        return;
                    }
                    if ((int32_t)top.count16 < nd.max_items && (int)st.stack.size() < kMaxPdaDepth) {
                        // Push item_node and feed `c` directly into it via a temporary expansion!
                        PdaState pushed = st;
                        pushed.stack.back().count16 = (uint16_t)std::min<uint32_t>(65535u, (uint32_t)top.count16 + 1u);
                        pushed.stack.back().sub = kArrAfterItem;
                        pushed.stack.push_back(make_entry_frame(nd.item_node));
                        PdaStateSet sub_in;
                        sub_in.states.push_back(std::move(pushed));
                        normalize_states(sub_in);
                        for (const PdaState& s2 : sub_in.states) step_one_state(s2, c, out);
                    }
                    return;
                }
                if (top.sub == kArrAfterItem) {
                    if (is_json_ws(c) && top.aux8 < kMaxWsRun) {
                        PdaState nxt = st;
                        nxt.stack.back().aux8 += 1;
                        out.push_back(std::move(nxt));
                    } else if (c == (uint8_t)']' && (int32_t)top.count16 >= nd.min_items) {
                        PdaState nxt = st;
                        pop_and_advance(nxt);
                        out.push_back(std::move(nxt));
                    } else if (c == (uint8_t)',' && (int32_t)top.count16 < nd.max_items) {
                        PdaState nxt = st;
                        nxt.stack.back().sub = kArrNeedItem;
                        nxt.stack.back().aux8 = 0u;
                        out.push_back(std::move(nxt));
                    }
                    return;
                }
                if (top.sub == kArrNeedItem) {
                    if (is_json_ws(c) && top.aux8 < kMaxWsRun) {
                        PdaState nxt = st;
                        nxt.stack.back().aux8 += 1;
                        out.push_back(std::move(nxt));
                        return;
                    }
                    if ((int)st.stack.size() < kMaxPdaDepth) {
                        PdaState pushed = st;
                        pushed.stack.back().count16 = (uint16_t)std::min<uint32_t>(65535u, (uint32_t)top.count16 + 1u);
                        pushed.stack.back().sub = kArrAfterItem;
                        pushed.stack.push_back(make_entry_frame(nd.item_node));
                        PdaStateSet sub_in;
                        sub_in.states.push_back(std::move(pushed));
                        normalize_states(sub_in);
                        for (const PdaState& s2 : sub_in.states) step_one_state(s2, c, out);
                    }
                    return;
                }
                return;
            }

            case SchemaNodeKind::kObject: {
                if (top.sub == kSubStart) {
                    if (is_json_ws(c) && top.aux8 < kMaxWsRun) {
                        PdaState nxt = st;
                        nxt.stack.back().aux8 += 1;
                        out.push_back(std::move(nxt));
                    } else if (c == (uint8_t)'{') {
                        PdaState nxt = st;
                        nxt.stack.back().sub = kObjFirstOrClose;
                        nxt.stack.back().aux8 = 0u;
                        nxt.stack.back().mask64 = 0ull;
                        nxt.stack.back().cand64 = 0ull;
                        nxt.stack.back().active_idx = -1;
                        out.push_back(std::move(nxt));
                    }
                    return;
                }
                if (top.sub == kObjFirstOrClose || top.sub == kObjNeedKey) {
                    if (is_json_ws(c) && top.aux8 < kMaxWsRun) {
                        PdaState nxt = st;
                        nxt.stack.back().aux8 += 1;
                        out.push_back(std::move(nxt));
                        return;
                    }
                    if (top.sub == kObjFirstOrClose && c == (uint8_t)'}' &&
                        (top.mask64 & nd.required_mask) == nd.required_mask) {
                        PdaState nxt = st;
                        pop_and_advance(nxt);
                        out.push_back(std::move(nxt));
                        return;
                    }
                    if (c == (uint8_t)'"') {
                        const uint64_t rem_props = (~top.mask64) & nd.all_props_mask;
                        if (rem_props != 0ull) {
                            PdaState nxt = st;
                            nxt.stack.back().sub = kObjMatchKey;
                            nxt.stack.back().cand64 = rem_props;
                            nxt.stack.back().pos16 = 1u;  // matched opening '"'
                            nxt.stack.back().active_idx = -1;
                            out.push_back(std::move(nxt));
                        }
                        if (nd.additional_properties && (int)st.stack.size() < kMaxPdaDepth) {
                            // Push kString frame already past opening '"' for arbitrary extra key.
                            PdaState nxt = st;
                            nxt.stack.back().sub = kObjMatchKey;
                            nxt.stack.back().active_idx = -2;  // marks additionalProperties key
                            PdaFrame kf = make_entry_frame(any_str_node_);
                            kf.sub = kStrBody;
                            kf.aux8 = 0u;
                            nxt.stack.push_back(kf);
                            out.push_back(std::move(nxt));
                        }
                    }
                    return;
                }
                if (top.sub == kObjMatchKey) {
                    uint64_t next_cand = 0ull;
                    int matched_prop = -1;
                    uint64_t m = top.cand64;
                    while (m != 0ull) {
                        const int p = __builtin_ctzll(m);
                        m &= (m - 1ull);
                        const std::string& jk = nd.props[(size_t)p].json_key;
                        if (top.pos16 < (uint16_t)jk.size() && (uint8_t)jk[top.pos16] == c) {
                            if ((size_t)top.pos16 + 1u == jk.size()) {
                                matched_prop = p;
                            } else {
                                next_cand |= (1ull << p);
                            }
                        }
                    }
                    if (matched_prop >= 0) {
                        PdaState nxt = st;
                        nxt.stack.back().sub = kObjWaitColon;
                        nxt.stack.back().aux8 = 0u;
                        nxt.stack.back().active_idx = (int16_t)matched_prop;
                        nxt.stack.back().mask64 |= (1ull << matched_prop);
                        nxt.stack.back().cand64 = 0ull;
                        out.push_back(std::move(nxt));
                    }
                    if (next_cand != 0ull) {
                        PdaState nxt = st;
                        nxt.stack.back().pos16 = (uint16_t)(top.pos16 + 1u);
                        nxt.stack.back().cand64 = next_cand;
                        out.push_back(std::move(nxt));
                    }
                    return;
                }
                if (top.sub == kObjWaitColon) {
                    if (is_json_ws(c) && top.aux8 < kMaxWsRun) {
                        PdaState nxt = st;
                        nxt.stack.back().aux8 += 1;
                        out.push_back(std::move(nxt));
                    } else if (c == (uint8_t)':') {
                        const int32_t val_nd = (top.active_idx >= 0)
                                                   ? nd.props[(size_t)top.active_idx].val_node
                                                   : nd.additional_node;
                        if ((int)st.stack.size() < kMaxPdaDepth) {
                            PdaState nxt = st;
                            nxt.stack.back().sub = kObjWaitVal;
                            nxt.stack.back().aux8 = 0u;
                            nxt.stack.push_back(make_entry_frame(val_nd));
                            out.push_back(std::move(nxt));
                        }
                    }
                    return;
                }
                if (top.sub == kObjAfterVal) {
                    if (is_json_ws(c) && top.aux8 < kMaxWsRun) {
                        PdaState nxt = st;
                        nxt.stack.back().aux8 += 1;
                        out.push_back(std::move(nxt));
                        return;
                    }
                    if (c == (uint8_t)'}' && (top.mask64 & nd.required_mask) == nd.required_mask) {
                        PdaState nxt = st;
                        pop_and_advance(nxt);
                        out.push_back(std::move(nxt));
                        return;
                    }
                    const bool can_more = nd.additional_properties || ((top.mask64 & nd.all_props_mask) != nd.all_props_mask);
                    if (c == (uint8_t)',' && can_more) {
                        PdaState nxt = st;
                        nxt.stack.back().sub = kObjNeedKey;
                        nxt.stack.back().aux8 = 0u;
                        out.push_back(std::move(nxt));
                    }
                    return;
                }
                return;
            }

            default:
                return;
        }
    }

    void step_byte(const PdaStateSet& in, uint8_t c, PdaStateSet& out,
                   bool literal_only = false) const {
        out.states.clear();
        out.states.reserve(in.states.size() * 2 + 2);
        for (const PdaState& s : in.states) {
            step_one_state(s, c, out.states, literal_only);
        }
        if (!out.states.empty()) normalize_states(out);
    }

    // Exact 256-bit allowed first-byte mask (exact superset/equal to bytes accepted by step_byte).
    void compute_first_byte_mask(const PdaStateSet& ss, uint64_t bmask[4],
                                 bool& fast_safe_str) const {
        fast_safe_str = false;
        for (const PdaState& st : ss.states) {
            if (st.done) {
                if (allow_trailing_ws_ && st.trail_ws < kMaxWsRun) set_ws_bytes(bmask);
                continue;
            }
            if (st.stack.empty()) continue;
            const PdaFrame& top = st.stack.back();
            const SchemaNode& nd = nodes_[(size_t)top.node_id];
            switch (nd.kind) {
                case SchemaNodeKind::kNull:
                    if (top.sub == kSubStart) {
                        if (top.aux8 < kMaxWsRun) set_ws_bytes(bmask);
                        set_byte(bmask, (uint8_t)'n');
                    } else if (top.pos16 < 4u) {
                        static constexpr char kLit[4] = {'n', 'u', 'l', 'l'};
                        set_byte(bmask, (uint8_t)kLit[top.pos16]);
                    }
                    break;
                case SchemaNodeKind::kBool:
                    if (top.sub == kSubStart) {
                        if (top.aux8 < kMaxWsRun) set_ws_bytes(bmask);
                        set_byte(bmask, (uint8_t)'t');
                        set_byte(bmask, (uint8_t)'f');
                    } else if (top.sub == 1 && top.pos16 < 4u) {
                        static constexpr char kT[4] = {'t', 'r', 'u', 'e'};
                        set_byte(bmask, (uint8_t)kT[top.pos16]);
                    } else if (top.sub == 2 && top.pos16 < 5u) {
                        static constexpr char kF[5] = {'f', 'a', 'l', 's', 'e'};
                        set_byte(bmask, (uint8_t)kF[top.pos16]);
                    }
                    break;
                case SchemaNodeKind::kLiteral:
                    if (top.sub == kSubStart) {
                        if (nd.allow_leading_ws && top.aux8 < kMaxWsRun) set_ws_bytes(bmask);
                        if (!nd.literal.empty()) set_byte(bmask, (uint8_t)nd.literal[0]);
                    } else if (top.pos16 < (uint16_t)nd.literal.size()) {
                        set_byte(bmask, (uint8_t)nd.literal[top.pos16]);
                    }
                    break;
                case SchemaNodeKind::kEnum:
                    if (top.sub == kSubStart) {
                        if (top.aux8 < kMaxWsRun) set_ws_bytes(bmask);
                        for (size_t i = 0; i < nd.enum_lits.size() && i < 64; ++i) {
                            if (!nd.enum_lits[i].empty()) set_byte(bmask, (uint8_t)nd.enum_lits[i][0]);
                        }
                    } else {
                        uint64_t m = top.cand64;
                        while (m != 0ull) {
                            const int i = __builtin_ctzll(m);
                            m &= (m - 1ull);
                            if (top.pos16 < (uint16_t)nd.enum_lits[(size_t)i].size()) {
                                set_byte(bmask, (uint8_t)nd.enum_lits[(size_t)i][top.pos16]);
                            }
                        }
                    }
                    break;
                case SchemaNodeKind::kString:
                    if (top.sub == kSubStart) {
                        if (top.aux8 < kMaxWsRun) set_ws_bytes(bmask);
                        set_byte(bmask, (uint8_t)'"');
                    } else if (top.sub == kStrBody) {
                        if (top.aux8 > 0u) {
                            for (int b = 0x80; b <= 0xBF; ++b) set_byte(bmask, (uint8_t)b);
                        } else {
                            if ((int32_t)top.count16 >= nd.min_length) set_byte(bmask, (uint8_t)'"');
                            if ((int32_t)top.count16 < nd.max_length) {
                                for (int b = 0x20; b <= 0x7E; ++b) set_byte(bmask, (uint8_t)b);
                                for (int b = 0xC2; b <= 0xF4; ++b) set_byte(bmask, (uint8_t)b);
                                if (nd.max_length == std::numeric_limits<int32_t>::max()) {
                                    fast_safe_str = true;
                                }
                            }
                        }
                    } else if (top.sub == kStrEsc) {
                        for (char ec : {'"', '\\', '/', 'b', 'f', 'n', 'r', 't', 'u'}) {
                            set_byte(bmask, (uint8_t)ec);
                        }
                    } else if (top.sub == kStrHex) {
                        for (int b = '0'; b <= '9'; ++b) set_byte(bmask, (uint8_t)b);
                        for (int b = 'a'; b <= 'f'; ++b) set_byte(bmask, (uint8_t)b);
                        for (int b = 'A'; b <= 'F'; ++b) set_byte(bmask, (uint8_t)b);
                    }
                    break;
                case SchemaNodeKind::kInteger:
                case SchemaNodeKind::kNumber:
                    if (top.sub == kSubStart) {
                        if (top.aux8 < kMaxWsRun) set_ws_bytes(bmask);
                        set_byte(bmask, (uint8_t)'-');
                        for (int b = '0'; b <= '9'; ++b) set_byte(bmask, (uint8_t)b);
                    } else if (top.sub == kNumAfterSign) {
                        for (int b = '0'; b <= '9'; ++b) set_byte(bmask, (uint8_t)b);
                    } else if (top.sub == kNumAfterZero) {
                        if (nd.kind == SchemaNodeKind::kNumber) {
                            set_byte(bmask, (uint8_t)'.');
                            set_byte(bmask, (uint8_t)'e');
                            set_byte(bmask, (uint8_t)'E');
                        }
                    } else if (top.sub == kNumIntDigits) {
                        for (int b = '0'; b <= '9'; ++b) set_byte(bmask, (uint8_t)b);
                        if (nd.kind == SchemaNodeKind::kNumber) {
                            set_byte(bmask, (uint8_t)'.');
                            set_byte(bmask, (uint8_t)'e');
                            set_byte(bmask, (uint8_t)'E');
                        }
                    } else if (top.sub == kNumDot || top.sub == kNumExpSign) {
                        for (int b = '0'; b <= '9'; ++b) set_byte(bmask, (uint8_t)b);
                    } else if (top.sub == kNumFracDigits) {
                        for (int b = '0'; b <= '9'; ++b) set_byte(bmask, (uint8_t)b);
                        set_byte(bmask, (uint8_t)'e');
                        set_byte(bmask, (uint8_t)'E');
                    } else if (top.sub == kNumExp) {
                        set_byte(bmask, (uint8_t)'+');
                        set_byte(bmask, (uint8_t)'-');
                        for (int b = '0'; b <= '9'; ++b) set_byte(bmask, (uint8_t)b);
                    } else if (top.sub == kNumExpDigits) {
                        for (int b = '0'; b <= '9'; ++b) set_byte(bmask, (uint8_t)b);
                    }
                    break;
                case SchemaNodeKind::kArray:
                    if (top.sub == kSubStart) {
                        if (top.aux8 < kMaxWsRun) set_ws_bytes(bmask);
                        set_byte(bmask, (uint8_t)'[');
                    } else if (top.sub == kArrAfterItem) {
                        if (top.aux8 < kMaxWsRun) set_ws_bytes(bmask);
                        if ((int32_t)top.count16 >= nd.min_items) set_byte(bmask, (uint8_t)']');
                        if ((int32_t)top.count16 < nd.max_items) set_byte(bmask, (uint8_t)',');
                    } else {
                        // kArrFirstOrClose or kArrNeedItem: collect item_node first bytes too!
                        if (top.aux8 < kMaxWsRun) set_ws_bytes(bmask);
                        if (top.sub == kArrFirstOrClose && (int32_t)top.count16 >= nd.min_items) {
                            set_byte(bmask, (uint8_t)']');
                        }
                        if ((int32_t)top.count16 < nd.max_items && (int)st.stack.size() < kMaxPdaDepth) {
                            PdaState pushed = st;
                            pushed.stack.push_back(make_entry_frame(nd.item_node));
                            PdaStateSet sub_in;
                            sub_in.states.push_back(std::move(pushed));
                            normalize_states(sub_in);
                            bool sub_fast = false;
                            compute_first_byte_mask(sub_in, bmask, sub_fast);
                        }
                    }
                    break;
                case SchemaNodeKind::kObject:
                    if (top.sub == kSubStart) {
                        if (top.aux8 < kMaxWsRun) set_ws_bytes(bmask);
                        set_byte(bmask, (uint8_t)'{');
                    } else if (top.sub == kObjFirstOrClose || top.sub == kObjNeedKey) {
                        if (top.aux8 < kMaxWsRun) set_ws_bytes(bmask);
                        if (top.sub == kObjFirstOrClose &&
                            (top.mask64 & nd.required_mask) == nd.required_mask) {
                            set_byte(bmask, (uint8_t)'}');
                        }
                        if (nd.additional_properties || ((top.mask64 & nd.all_props_mask) != nd.all_props_mask)) {
                            set_byte(bmask, (uint8_t)'"');
                        }
                    } else if (top.sub == kObjMatchKey) {
                        uint64_t m = top.cand64;
                        while (m != 0ull) {
                            const int p = __builtin_ctzll(m);
                            m &= (m - 1ull);
                            if (top.pos16 < (uint16_t)nd.props[(size_t)p].json_key.size()) {
                                set_byte(bmask, (uint8_t)nd.props[(size_t)p].json_key[top.pos16]);
                            }
                        }
                    } else if (top.sub == kObjWaitColon) {
                        if (top.aux8 < kMaxWsRun) set_ws_bytes(bmask);
                        set_byte(bmask, (uint8_t)':');
                    } else if (top.sub == kObjAfterVal) {
                        if (top.aux8 < kMaxWsRun) set_ws_bytes(bmask);
                        if ((top.mask64 & nd.required_mask) == nd.required_mask) set_byte(bmask, (uint8_t)'}');
                        if (nd.additional_properties || ((top.mask64 & nd.all_props_mask) != nd.all_props_mask)) {
                            set_byte(bmask, (uint8_t)',');
                        }
                    }
                    break;
                default:
                    break;
            }
        }
    }

    std::vector<SchemaNode>  nodes_;
    int32_t root_node_     = -1;
    int32_t any_json_node_ = -1;
    int32_t any_obj_node_  = -1;
    int32_t any_arr_node_  = -1;
    int32_t any_str_node_  = -1;
    int32_t any_num_node_  = -1;
    int32_t any_bool_node_ = -1;
    int32_t any_null_node_ = -1;
    bool    active_            = false;
    bool    allow_trailing_ws_ = true;

    PdaStateSet              cur_;
    std::vector<PdaStateSet> history_;
    size_t                   accepted_count_ = 0;
};

// ---------------------------------------------------------------------------
// Standalone Strict JSON-Schema Validator (zero external deps, for self-test & oracles)
// ---------------------------------------------------------------------------
inline bool strict_json_parse_full(const std::string& text, gxsrv::JValue& out, std::string& err) {
    if (!gxsrv::json_parse(text, out, err)) return false;
    // Also verify zero non-whitespace trailing garbage beyond the parsed root value.
    size_t i = 0;
    const size_t n = text.size();
    auto skip_ws = [&]() {
        while (i < n && (text[i] == ' ' || text[i] == '\t' || text[i] == '\r' || text[i] == '\n')) ++i;
    };
    std::function<bool()> scan_val = [&]() -> bool {
        skip_ws();
        if (i >= n) return false;
        const char c = text[i];
        if (c == '{') {
            ++i;
            skip_ws();
            if (i < n && text[i] == '}') { ++i; return true; }
            for (;;) {
                skip_ws();
                if (i >= n || text[i] != '"') return false;
                ++i;
                while (i < n && text[i] != '"') {
                    if (text[i] == '\\') {
                        ++i;
                        if (i >= n) return false;
                        if (text[i] == 'u') { if (i + 4 >= n) return false; i += 4; }
                    }
                    ++i;
                }
                if (i >= n || text[i] != '"') return false;
                ++i;
                skip_ws();
                if (i >= n || text[i] != ':') return false;
                ++i;
                if (!scan_val()) return false;
                skip_ws();
                if (i < n && text[i] == ',') { ++i; continue; }
                if (i < n && text[i] == '}') { ++i; return true; }
                return false;
            }
        }
        if (c == '[') {
            ++i;
            skip_ws();
            if (i < n && text[i] == ']') { ++i; return true; }
            for (;;) {
                if (!scan_val()) return false;
                skip_ws();
                if (i < n && text[i] == ',') { ++i; continue; }
                if (i < n && text[i] == ']') { ++i; return true; }
                return false;
            }
        }
        if (c == '"') {
            ++i;
            while (i < n && text[i] != '"') {
                if ((unsigned char)text[i] < 0x20u) return false;
                if (text[i] == '\\') {
                    ++i;
                    if (i >= n) return false;
                    if (text[i] == 'u') { if (i + 4 >= n) return false; i += 4; }
                }
                ++i;
            }
            if (i >= n || text[i] != '"') return false;
            ++i;
            return true;
        }
        if (c == 't' && i + 4 <= n && text.compare(i, 4, "true") == 0)  { i += 4; return true; }
        if (c == 'f' && i + 5 <= n && text.compare(i, 5, "false") == 0) { i += 5; return true; }
        if (c == 'n' && i + 4 <= n && text.compare(i, 4, "null") == 0)  { i += 4; return true; }
        // RFC-8259 number syntax check
        if (c == '-') ++i;
        if (i >= n) return false;
        if (text[i] == '0') {
            ++i;
        } else if (text[i] >= '1' && text[i] <= '9') {
            while (i < n && text[i] >= '0' && text[i] <= '9') ++i;
        } else {
            return false;
        }
        if (i < n && text[i] == '.') {
            ++i;
            if (i >= n || text[i] < '0' || text[i] > '9') return false;
            while (i < n && text[i] >= '0' && text[i] <= '9') ++i;
        }
        if (i < n && (text[i] == 'e' || text[i] == 'E')) {
            ++i;
            if (i < n && (text[i] == '+' || text[i] == '-')) ++i;
            if (i >= n || text[i] < '0' || text[i] > '9') return false;
            while (i < n && text[i] >= '0' && text[i] <= '9') ++i;
        }
        return true;
    };
    if (!scan_val()) {
        err = "RFC-8259 syntax violation";
        return false;
    }
    skip_ws();
    if (i != n) {
        err = "trailing non-whitespace characters after JSON root";
        return false;
    }
    return true;
}

inline bool jval_equal(const gxsrv::JValue& a, const gxsrv::JValue& b) {
    if (a.kind != b.kind) return false;
    switch (a.kind) {
        case gxsrv::JValue::kNull: return true;
        case gxsrv::JValue::kBool: return a.b == b.b;
        case gxsrv::JValue::kNum:  return a.num == b.num;
        case gxsrv::JValue::kStr:  return a.str == b.str;
        case gxsrv::JValue::kArr:
            if (a.arr.size() != b.arr.size()) return false;
            for (size_t i = 0; i < a.arr.size(); ++i)
                if (!jval_equal(a.arr[i], b.arr[i])) return false;
            return true;
        case gxsrv::JValue::kObj:
            if (a.keys.size() != b.keys.size()) return false;
            for (size_t i = 0; i < a.keys.size(); ++i) {
                const gxsrv::JValue* bv = b.find(a.keys[i]);
                if (!bv || !jval_equal(a.vals[i], *bv)) return false;
            }
            return true;
    }
    return false;
}

inline bool validate_json_schema_impl(const gxsrv::JValue& val, const gxsrv::JValue& sc,
                                      const gxsrv::JValue& root, bool strict, std::string& err) {
    if (sc.kind != gxsrv::JValue::kObj) return true;
    if (const gxsrv::JValue* r = sc.find("$ref")) {
        if (r->kind == gxsrv::JValue::kStr) {
            const gxsrv::JValue* defs = nullptr;
            const char* p = nullptr;
            if (r->str.rfind("#/$defs/", 0) == 0) { defs = root.find("$defs"); p = r->str.c_str() + 8; }
            else if (r->str.rfind("#/definitions/", 0) == 0) { defs = root.find("definitions"); p = r->str.c_str() + 14; }
            if (defs && p) {
                if (const gxsrv::JValue* t = defs->find(p))
                    return validate_json_schema_impl(val, *t, root, strict, err);
            }
        }
    }
    if (const gxsrv::JValue* cv = sc.find("const")) {
        if (!jval_equal(val, *cv)) { err = "const mismatch"; return false; }
        return true;
    }
    if (const gxsrv::JValue* ev = sc.find("enum")) {
        if (ev->kind == gxsrv::JValue::kArr) {
            bool ok = false;
            for (const gxsrv::JValue& item : ev->arr) {
                if (jval_equal(val, item)) { ok = true; break; }
            }
            if (!ok) { err = "enum mismatch"; return false; }
            return true;
        }
    }
    const gxsrv::JValue* alts = sc.find("anyOf");
    if (!alts) alts = sc.find("oneOf");
    if (alts && alts->kind == gxsrv::JValue::kArr) {
        for (const gxsrv::JValue& sub : alts->arr) {
            std::string sub_err;
            if (validate_json_schema_impl(val, sub, root, strict, sub_err)) return true;
        }
        err = "value matched no anyOf/oneOf branch";
        return false;
    }
    if (const gxsrv::JValue* ty = sc.find("type")) {
        if (ty->kind == gxsrv::JValue::kArr) {
            for (const gxsrv::JValue& t : ty->arr) {
                gxsrv::JValue sub = sc;
                for (size_t i = 0; i < sub.keys.size(); ++i)
                    if (sub.keys[i] == "type") { sub.vals[i] = t; break; }
                std::string sub_err;
                if (validate_json_schema_impl(val, sub, root, strict, sub_err)) return true;
            }
            err = "value matched no type in type array";
            return false;
        }
        if (ty->kind == gxsrv::JValue::kStr) {
            const std::string& t = ty->str;
            if (t == "null") {
                if (val.kind != gxsrv::JValue::kNull) { err = "expected null"; return false; }
                return true;
            }
            if (t == "boolean") {
                if (val.kind != gxsrv::JValue::kBool) { err = "expected boolean"; return false; }
                return true;
            }
            if (t == "string") {
                if (val.kind != gxsrv::JValue::kStr) { err = "expected string"; return false; }
                return true;
            }
            if (t == "integer") {
                if (val.kind != gxsrv::JValue::kNum || std::floor(val.num) != val.num) {
                    err = "expected integer";
                    return false;
                }
                if (const gxsrv::JValue* mn = sc.find("minimum"))
                    if (val.num < mn->as_num()) { err = "integer < minimum"; return false; }
                if (const gxsrv::JValue* mx = sc.find("maximum"))
                    if (val.num > mx->as_num()) { err = "integer > maximum"; return false; }
                return true;
            }
            if (t == "number") {
                if (val.kind != gxsrv::JValue::kNum) { err = "expected number"; return false; }
                if (const gxsrv::JValue* mn = sc.find("minimum"))
                    if (val.num < mn->as_num()) { err = "number < minimum"; return false; }
                if (const gxsrv::JValue* mx = sc.find("maximum"))
                    if (val.num > mx->as_num()) { err = "number > maximum"; return false; }
                return true;
            }
            if (t == "array") {
                if (val.kind != gxsrv::JValue::kArr) { err = "expected array"; return false; }
                if (const gxsrv::JValue* mn = sc.find("minItems"))
                    if ((int64_t)val.arr.size() < mn->as_int(0)) { err = "array < minItems"; return false; }
                if (const gxsrv::JValue* mx = sc.find("maxItems"))
                    if ((int64_t)val.arr.size() > mx->as_int(0)) { err = "array > maxItems"; return false; }
                if (const gxsrv::JValue* it = sc.find("items")) {
                    for (const gxsrv::JValue& elem : val.arr) {
                        if (!validate_json_schema_impl(elem, *it, root, strict, err)) return false;
                    }
                }
                return true;
            }
            if (t == "object") {
                if (val.kind != gxsrv::JValue::kObj) { err = "expected object"; return false; }
                const gxsrv::JValue* props = sc.find("properties");
                // Enforce unique keys on typed property objects
                if (props && props->kind == gxsrv::JValue::kObj) {
                    for (size_t i = 0; i < val.keys.size(); ++i) {
                        for (size_t j = i + 1; j < val.keys.size(); ++j) {
                            if (val.keys[i] == val.keys[j]) { err = "duplicate key: " + val.keys[i]; return false; }
                        }
                    }
                }
                if (const gxsrv::JValue* req = sc.find("required")) {
                    if (req->kind == gxsrv::JValue::kArr) {
                        for (const gxsrv::JValue& rk : req->arr) {
                            if (rk.kind == gxsrv::JValue::kStr && !val.find(rk.str)) {
                                err = "missing required key: " + rk.str;
                                return false;
                            }
                        }
                    }
                }
                bool allow_add = (props && strict) ? false : true;
                const gxsrv::JValue* add_schema = nullptr;
                if (const gxsrv::JValue* ap = sc.find("additionalProperties")) {
                    if (ap->kind == gxsrv::JValue::kBool) allow_add = ap->b;
                    else if (ap->kind == gxsrv::JValue::kObj) { allow_add = true; add_schema = ap; }
                }
                for (size_t i = 0; i < val.keys.size(); ++i) {
                    const gxsrv::JValue* ps = (props && props->kind == gxsrv::JValue::kObj)
                                                  ? props->find(val.keys[i])
                                                  : nullptr;
                    if (ps) {
                        if (!validate_json_schema_impl(val.vals[i], *ps, root, strict, err)) return false;
                    } else if (!allow_add) {
                        err = "disallowed additionalProperty: " + val.keys[i];
                        return false;
                    } else if (add_schema) {
                        if (!validate_json_schema_impl(val.vals[i], *add_schema, root, strict, err)) return false;
                    }
                }
                return true;
            }
        }
    }
    return true;
}

inline bool validate_json_schema(const gxsrv::JValue& val, const gxsrv::JValue& sc,
                                 bool strict, std::string& err) {
    return validate_json_schema_impl(val, sc, sc, strict, err);
}

}  // namespace gx::v05
