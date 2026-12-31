// tests/host_unit_v060_rc2_serve.cpp — Offline Pure-CPU Host Unit Oracle for v0.6.0-rc2 Finding #3
// (Bugs 3A, 3B, 3C: Closed 10^9 Number Bounds, OpenAI tools/tool_choice Wiring, OutParser Bypass).
//
// Compile & run (strictly offline, pure host C++20, zero warnings):
//   g++ -O2 -std=c++20 -Wall -Wextra -Werror -Isrc tests/host_unit_v060_rc2_serve.cpp -o /tmp/hu_rc2_serve && /tmp/hu_rc2_serve

#define GX_HTTP_SERVER_MM_HOST_UNIT 1

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include "serve/http_server.hpp"

namespace {

static int g_checks = 0;
static int g_fails  = 0;

#define CHECK(cond, fmt, ...)                                                                   \
    do {                                                                                        \
        ++g_checks;                                                                             \
        if (!(cond)) {                                                                          \
            std::fprintf(stderr, "FAIL [%s:%d]: " fmt "\n", __FILE__, __LINE__, ##__VA_ARGS__); \
            ++g_fails;                                                                          \
        }                                                                                       \
    } while (0)

static gxsrv::JValue must_parse_json(const std::string& s) {
    gxsrv::JValue v;
    std::string err;
    const bool ok = gxsrv::json_parse(s, v, err);
    CHECK(ok, "fixture JSON parse failed: %s", err.c_str());
    return v;
}

static gx::v05::CompiledSchemaVocab build_test_vocab(int32_t& eos_id_out,
                                                     int32_t& think_open_out,
                                                     int32_t& think_close_out,
                                                     int32_t& tc_open_out,
                                                     int32_t& tc_close_out) {
    std::vector<std::string> pieces;
    std::vector<uint8_t> is_spec;
    auto add = [&](const std::string& s, bool spec = false) -> int32_t {
        const int32_t id = (int32_t)pieces.size();
        pieces.push_back(s);
        is_spec.push_back(spec ? 1u : 0u);
        return id;
    };

    // Full printable ASCII + JSON whitespace single-byte pieces
    add("\n");
    add("\t");
    for (int c = 0x20; c <= 0x7E; ++c) {
        add(std::string(1, (char)c));
    }

    // Realistic multi-byte BPE pieces exercising number prefixes, keys, strings, and XML boundaries
    const char* multi[] = {
        "{\"", "\": ", "\", \"", "\"}", "]}", "}, {", "true", "false", "null",
        "task_id", "priority", "status", "estimated_speedup", "zero_spill_verified", "edits",
        "file", "line_start", "action", "planned", "ready", "blocked", "add", "modify", "remove",
        "name", "arguments", "read_file", "apply_patch", "path", "start_line", "end_line",
        "summary", "risk_level", "low", "medium", "high",
        "0.", "0.4", "0.49", "0.5", "0.50", "0.99", "1.0", "100.", "100.0", "100.1", "99.99",
        "-0.", "-0.4", "-0.5", "-10.", "-10.5", "-10.6", "-100.", "-100.0",
        "000", "0000", "999", "9999", "src/serve/slot_1.hpp", "v050_task_4_2",
        "\n<tool_call>\n", "\n</tool_call>", "<think>", "</think>"
    };
    for (const char* s : multi) add(s, false);

    // Special tokens matching Qwen3/4 tokenizer
    add("<|im_start|>", true);
    eos_id_out      = add("<|im_end|>", true);
    const int32_t eot_id = add("<|endoftext|>", true);
    think_open_out  = add("<think>", true);
    think_close_out = add("</think>", true);
    tc_open_out     = add("<tool_call>", true);
    tc_close_out    = add("</tool_call>", true);

    gx::v05::CompiledSchemaVocab cv;
    cv.build(pieces, is_spec, {eos_id_out, eot_id});
    return cv;
}

static bool accepts_full_json(gx::v05::JsonSchemaMasker& masker, const std::string& text) {
    masker.reset();
    if (!masker.can_accept_bytes(text.data(), text.size())) return false;
    // Also advance byte-by-byte through single-byte pieces via a tiny ASCII vocab to check is_accepting()
    gx::v05::CompiledSchemaVocab ascii_v;
    std::vector<std::string> p(129);
    std::vector<uint8_t> sp(129, 0u);
    for (int i = 0; i < 128; ++i) p[(size_t)i] = std::string(1, (char)i);
    p[128] = "<|im_end|>";
    sp[128] = 1u;
    ascii_v.build(p, sp, {128});
    for (unsigned char ch : text) {
        if (ch >= 128u) return false;
        if (!masker.accept_token(ascii_v, (int32_t)ch)) return false;
    }
    return masker.is_accepting() && masker.can_accept_token(ascii_v, 128);
}

static bool accepts_prefix(gx::v05::JsonSchemaMasker& masker, const std::string& prefix) {
    masker.reset();
    return masker.can_accept_bytes(prefix.data(), prefix.size());
}

// Random walk sampler that STRICTLY verifies:
//   1. Never falls back to forced EOS while !masker.is_accepting() (zero empty-mask deadlocks!).
//   2. Fast-path fill_vocab_bitmask == fill_vocab_bitmask_bruteforce.
//   3. Terminates cleanly at EOS within max_steps.
static bool sample_no_deadlock_walk(gx::v05::JsonSchemaMasker& masker,
                                    const gx::v05::CompiledSchemaVocab& vocab,
                                    std::mt19937_64& rng,
                                    std::string& text_out,
                                    bool check_bf,
                                    bool adversarial_boundary_bias) {
    masker.reset();
    text_out.clear();
    std::vector<uint32_t> mask((size_t)vocab.mask_words, 0u);
    std::vector<uint32_t> mask_bf((size_t)vocab.mask_words, 0u);

    for (int step = 0; step < 300; ++step) {
        const int32_t n_allow = masker.fill_vocab_bitmask(vocab, mask.data());
        if (n_allow <= 0) {
            CHECK(false, "empty mask at step=%d text='%s'", step, text_out.c_str());
            return false;
        }
        if (check_bf && (step % 5 == 0)) {
            masker.fill_vocab_bitmask_bruteforce(vocab, mask_bf.data());
            if (mask != mask_bf) {
                CHECK(false, "bitmask fast!=bruteforce at step=%d text='%s'", step, text_out.c_str());
                return false;
            }
        }

        // Critical Bug-3A invariant: if !is_accepting(), NO EOS token may ever be allowed!
        if (!masker.is_accepting()) {
            for (int32_t eid : vocab.eos_ids) {
                const bool eos_allowed =
                    ((mask[(size_t)((uint32_t)eid >> 5)] >> ((uint32_t)eid & 31u)) & 1u) != 0u;
                if (eos_allowed) {
                    CHECK(false, "DEADLOCK: forced EOS while !is_accepting at step=%d text='%s'",
                          step, text_out.c_str());
                    return false;
                }
            }
        }

        std::vector<int32_t> allowed;
        allowed.reserve((size_t)n_allow);
        for (int32_t id = 0; id < vocab.vocab_size; ++id) {
            if (((mask[(size_t)((uint32_t)id >> 5)] >> ((uint32_t)id & 31u)) & 1u) != 0u) {
                allowed.push_back(id);
            }
        }
        if (allowed.empty()) return false;

        std::vector<double> w(allowed.size(), 1.0);
        double wsum = 0.0;
        for (size_t i = 0; i < allowed.size(); ++i) {
            const int32_t id = allowed[i];
            if (vocab.is_eos[(size_t)id]) {
                w[i] = (step > 6) ? 60.0 : 12.0;
            } else {
                const std::string& p = vocab.pieces[(size_t)id];
                if (p == "\"" || p == "}" || p == "]" || p == "\"}" || p == "]}" ||
                    p == "</tool_call>" || p == "\n</tool_call>") {
                    w[i] = (step > 32) ? 45.0 : 14.0;
                } else if (p == "," || p == "\", \"") {
                    w[i] = (step > 50) ? 0.5 : 4.0;
                } else if (adversarial_boundary_bias &&
                           (p == "0" || p == "0." || p == "." || p == "9" || p == "999" ||
                            p == "100." || p == "100.0" || p == "-0." || p == "-10." || p == "000")) {
                    // Strongly steer into boundary number prefixes to stress closed bounds!
                    w[i] = 18.0;
                } else if (p.size() > 1 && p[0] != ' ' && p[0] != '\t' && p[0] != '\n') {
                    w[i] = 2.5;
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
        if (!masker.accept_token(vocab, chosen)) {
            CHECK(false, "accept_token failed for allowed tok=%d ('%s') after '%s'",
                  chosen, vocab.pieces[(size_t)chosen].c_str(), text_out.c_str());
            return false;
        }
        if (vocab.is_eos[(size_t)chosen]) return true;
        text_out += vocab.pieces[(size_t)chosen];
    }
    return false;
}

static const char* kM2JsonSchemaStr = R"({
  "type": "object",
  "properties": {
    "task_id": {"type": "string", "minLength": 1},
    "priority": {"type": "integer", "minimum": 1, "maximum": 5},
    "status": {"type": "string", "enum": ["planned", "ready", "blocked"]},
    "estimated_speedup": {"type": "number", "minimum": 0.5, "maximum": 100.0},
    "zero_spill_verified": {"type": "boolean"},
    "edits": {
      "type": "array",
      "minItems": 1,
      "maxItems": 8,
      "items": {
        "type": "object",
        "properties": {
          "file": {"type": "string", "minLength": 1},
          "line_start": {"type": "integer", "minimum": 1},
          "action": {"type": "string", "enum": ["add", "modify", "remove"]}
        },
        "required": ["file", "line_start", "action"],
        "additionalProperties": false
      }
    }
  },
  "required": ["task_id", "priority", "status", "estimated_speedup", "zero_spill_verified", "edits"],
  "additionalProperties": false
})";

static const char* kM1ToolsJsonStr = R"([
  {
    "type": "function",
    "function": {
      "name": "read_file",
      "description": "Read a line range from a repository file.",
      "parameters": {
        "type": "object",
        "properties": {
          "path": {"type": "string"},
          "start_line": {"type": "integer", "minimum": 1},
          "end_line": {"type": "integer", "minimum": 1}
        },
        "required": ["path", "start_line", "end_line"],
        "additionalProperties": false
      }
    }
  },
  {
    "type": "function",
    "function": {
      "name": "apply_patch",
      "description": "Apply a targeted unified diff patch to a source file.",
      "parameters": {
        "type": "object",
        "properties": {
          "path": {"type": "string"},
          "summary": {"type": "string"},
          "risk_level": {"type": "string", "enum": ["low", "medium", "high"]}
        },
        "required": ["path", "summary", "risk_level"],
        "additionalProperties": false
      }
    }
  }
])";

// ===========================================================================
// 1. Bug 3A: Exact Closed 10^9 Number Bounds + 1,200-Trajectory Fuzzing
// ===========================================================================
static void test_bug3a_closed_number_bounds(const gx::v05::CompiledSchemaVocab& vocab) {
    std::string err;

    // 1a. M2 estimated_speedup: {"type":"number","minimum":0.5,"maximum":100.0}
    {
        const gxsrv::JValue sc = must_parse_json(R"({"type":"number","minimum":0.5,"maximum":100.0})");
        gx::v05::JsonSchemaMasker m;
        CHECK(gx::v05::JsonSchemaMasker::from_schema(sc, true, m, err), "compile [0.5,100]: %s", err.c_str());

        // Bug 3A exact reproducer: "0.4" MUST be rejected at prefix level (no 0.49999 deadlock!)
        CHECK(!accepts_prefix(m, "0.4"), "0.4 MUST be rejected for [0.5, 100.0]");
        CHECK(!accepts_prefix(m, "0.0"), "0.0 MUST be rejected for [0.5, 100.0]");
        CHECK(!accepts_prefix(m, "0.499999999"), "0.499999999 MUST be rejected for [0.5, 100.0]");
        CHECK(!accepts_full_json(m, "0"), "0 MUST NOT be accepted as complete for [0.5, 100.0]");

        // "0." MUST be allowed, followed by 5..9 (and NOT 0..4)
        CHECK(accepts_prefix(m, "0."), "0. MUST be accepted as prefix for [0.5, 100.0]");
        for (char d = '0'; d <= '4'; ++d) {
            CHECK(!accepts_prefix(m, std::string("0.") + d), "0.%c MUST be rejected", d);
        }
        for (char d = '5'; d <= '9'; ++d) {
            CHECK(accepts_full_json(m, std::string("0.") + d), "0.%c MUST be accepted", d);
        }

        // Exact closed lower/upper endpoints up to max_fdig = 9
        CHECK(accepts_full_json(m, "0.5"), "0.5 accepted");
        CHECK(accepts_full_json(m, "0.500000000"), "0.500000000 accepted");
        CHECK(accepts_full_json(m, "99.999999999"), "99.999999999 accepted");
        CHECK(accepts_full_json(m, "100"), "100 accepted");
        CHECK(accepts_prefix(m, "100."), "100. accepted as prefix");
        CHECK(accepts_full_json(m, "100.0"), "100.0 accepted");
        CHECK(accepts_full_json(m, "100.000000000"), "100.000000000 accepted");
        CHECK(!accepts_prefix(m, "100.1"), "100.1 rejected");
        CHECK(!accepts_prefix(m, "100.000000001"), "100.000000001 rejected");
        CHECK(!accepts_prefix(m, "101"), "101 rejected");
        CHECK(!accepts_prefix(m, "-"), "'-' rejected for positive [0.5, 100.0]");
    }

    // 1b. Number minimum=1.0: '0' MUST be rejected (0.999999999 < 1.0!)
    {
        const gxsrv::JValue sc = must_parse_json(R"({"type":"number","minimum":1.0,"maximum":100.0})");
        gx::v05::JsonSchemaMasker m;
        CHECK(gx::v05::JsonSchemaMasker::from_schema(sc, true, m, err), "compile [1.0,100]: %s", err.c_str());
        CHECK(!accepts_prefix(m, "0"), "'0' MUST be rejected for number minimum=1.0");
        CHECK(!accepts_prefix(m, "0."), "'0.' MUST be rejected for number minimum=1.0");
        CHECK(accepts_full_json(m, "1"), "'1' accepted");
        CHECK(accepts_full_json(m, "1.0"), "'1.0' accepted");
    }

    // 1c. Integer minimum=1: '0' MUST be rejected (allow_frac=false -> 0.0, NOT 0.999999999)
    {
        const gxsrv::JValue sc = must_parse_json(R"({"type":"integer","minimum":1})");
        gx::v05::JsonSchemaMasker m;
        CHECK(gx::v05::JsonSchemaMasker::from_schema(sc, true, m, err), "compile int>=1: %s", err.c_str());
        CHECK(!accepts_prefix(m, "0"), "'0' MUST be rejected for integer minimum=1");
        CHECK(!accepts_prefix(m, "-"), "'-' MUST be rejected for integer minimum=1");
        CHECK(!accepts_prefix(m, "1."), "'.' MUST be rejected for integer");
        CHECK(accepts_full_json(m, "1"), "'1' accepted");
        CHECK(accepts_full_json(m, "42"), "'42' accepted");
    }

    // 1d. Negative ranges [-10.5, -0.5] and [-100.0, -0.5]
    {
        const gxsrv::JValue sc = must_parse_json(R"({"type":"number","minimum":-10.5,"maximum":-0.5})");
        gx::v05::JsonSchemaMasker m;
        CHECK(gx::v05::JsonSchemaMasker::from_schema(sc, true, m, err), "compile [-10.5,-0.5]: %s", err.c_str());
        CHECK(!accepts_prefix(m, "0"), "positive digit rejected for [-10.5, -0.5]");
        CHECK(accepts_prefix(m, "-"), "'-' accepted for [-10.5, -0.5]");
        CHECK(accepts_prefix(m, "-0."), "'-0.' accepted for [-10.5, -0.5]");
        CHECK(!accepts_prefix(m, "-0.4"), "'-0.4' rejected for [-10.5, -0.5]");
        CHECK(!accepts_prefix(m, "-0.499999999"), "'-0.499999999' rejected for [-10.5, -0.5]");
        CHECK(accepts_full_json(m, "-0.5"), "'-0.5' accepted");
        CHECK(accepts_full_json(m, "-0.500000000"), "'-0.500000000' accepted");
        CHECK(accepts_full_json(m, "-10"), "'-10' accepted");
        CHECK(accepts_full_json(m, "-10.5"), "'-10.5' accepted");
        CHECK(accepts_full_json(m, "-10.500000000"), "'-10.500000000' accepted");
        CHECK(!accepts_prefix(m, "-10.500000001"), "'-10.500000001' rejected");
        CHECK(!accepts_prefix(m, "-10.6"), "'-10.6' rejected");
        CHECK(!accepts_prefix(m, "-11"), "'-11' rejected");
    }
    {
        const gxsrv::JValue sc = must_parse_json(R"({"type":"number","minimum":-100.0,"maximum":-1.0})");
        gx::v05::JsonSchemaMasker m;
        CHECK(gx::v05::JsonSchemaMasker::from_schema(sc, true, m, err), "compile [-100,-1]: %s", err.c_str());
        CHECK(!accepts_prefix(m, "-0"), "'-0' rejected for [-100.0, -1.0]");
        CHECK(accepts_prefix(m, "-100."), "'-100.' accepted");
        CHECK(accepts_full_json(m, "-100.0"), "'-100.0' accepted");
        CHECK(!accepts_prefix(m, "-100.1"), "'-100.1' rejected");
    }

    // 1e. Exact point intervals & 12-digit uint64 overflow safety
    {
        const gxsrv::JValue sc = must_parse_json(R"({"type":"number","minimum":0.5,"maximum":0.5})");
        gx::v05::JsonSchemaMasker m;
        CHECK(gx::v05::JsonSchemaMasker::from_schema(sc, true, m, err), "compile [0.5,0.5]: %s", err.c_str());
        CHECK(accepts_full_json(m, "0.5"), "[0.5,0.5] accepts 0.5");
        CHECK(accepts_full_json(m, "0.500000000"), "[0.5,0.5] accepts 0.500000000");
        CHECK(!accepts_prefix(m, "0.4"), "[0.5,0.5] rejects 0.4");
        CHECK(!accepts_prefix(m, "0.51"), "[0.5,0.5] rejects 0.51");
        CHECK(!accepts_prefix(m, "0.6"), "[0.5,0.5] rejects 0.6");
    }
    {
        const gxsrv::JValue sc = must_parse_json(
            R"({"type":"number","minimum":100000000000.0,"maximum":999999999999.0})");
        gx::v05::JsonSchemaMasker m;
        CHECK(gx::v05::JsonSchemaMasker::from_schema(sc, true, m, err), "compile 12-digit: %s", err.c_str());
        CHECK(accepts_full_json(m, "100000000000"), "1e11 accepted");
        CHECK(accepts_full_json(m, "999999999999.0"), "999999999999.0 accepted");
        CHECK(!accepts_prefix(m, "999999999999.1"), "999999999999.1 rejected");
        CHECK(!accepts_full_json(m, "99999999999"), "99999999999 rejected");
    }

    // 1f. 1,200-trajectory randomized + boundary-adversarial fuzzing (ZERO deadlocks!)
    std::mt19937_64 rng(0x60C23A01ull);
    const gxsrv::JValue m2_sc = must_parse_json(kM2JsonSchemaStr);
    const gxsrv::JValue neg_obj_sc = must_parse_json(R"({
      "type": "object",
      "properties": {
        "a": {"type": "number", "minimum": -10.5, "maximum": -0.5},
        "b": {"type": "number", "minimum": 0.5, "maximum": 100.0},
        "c": {"type": "number", "minimum": 1.0, "maximum": 1.5},
        "d": {"type": "integer", "minimum": 1, "maximum": 5}
      },
      "required": ["a", "b", "c", "d"],
      "additionalProperties": false
    })");

    auto fuzz_schema = [&](const char* label, const gxsrv::JValue& sc, int n_runs) {
        gx::v05::JsonSchemaMasker masker;
        CHECK(gx::v05::JsonSchemaMasker::from_schema(sc, true, masker, err),
              "%s compile failed: %s", label, err.c_str());
        int ok_cnt = 0;
        for (int i = 0; i < n_runs; ++i) {
            std::string out;
            const bool done = sample_no_deadlock_walk(
                masker, vocab, rng, out, /*check_bf=*/(i < 25), /*adversarial=*/(i % 2 == 0));
            gxsrv::JValue parsed;
            std::string perr, verr;
            const bool valid = done && gx::v05::strict_json_parse_full(out, parsed, perr) &&
                               gx::v05::validate_json_schema(parsed, sc, true, verr);
            if (valid) {
                ++ok_cnt;
            } else {
                CHECK(false, "%s[%d] failed done=%d perr='%s' verr='%s' out='%s'",
                      label, i, (int)done, perr.c_str(), verr.c_str(), out.c_str());
                break;
            }
        }
        CHECK(ok_cnt == n_runs, "%s: %d/%d valid", label, ok_cnt, n_runs);
    };

    fuzz_schema("M2_JSON_SCHEMA", m2_sc, 600);
    fuzz_schema("NEG_AND_TIGHT_NUMBERS", neg_obj_sc, 600);
}

// ===========================================================================
// 2. Bug 3B: OpenAI `tools` + `tool_choice` Wiring & OutParser Round-Trip
// ===========================================================================
static void test_bug3b_tools_wiring(const gx::v05::CompiledSchemaVocab& vocab) {
    const gxsrv::JValue tools_j = must_parse_json(kM1ToolsJsonStr);
    const gxsrv::JValue read_file_schema =
        tools_j.arr[0].find("function")->find("parameters")[0];
    const gxsrv::JValue apply_patch_schema =
        tools_j.arr[1].find("function")->find("parameters")[0];

    // 2a. tool_choice omitted / "auto" / "none" -> masker stays inactive
    for (const std::string& tc_body : {
             std::string(R"({"tools": )") + kM1ToolsJsonStr + R"(})",
             std::string(R"({"tools": )") + kM1ToolsJsonStr + R"(, "tool_choice": "auto"})",
             std::string(R"({"tools": )") + kM1ToolsJsonStr + R"(, "tool_choice": "none"})"
         }) {
        const gxsrv::JValue req = must_parse_json(tc_body);
        gx::v05::JsonSchemaMasker m;
        bool is_json_rf = true;
        std::string err;
        CHECK(gxsrv::configure_request_schema_masker(req, m, is_json_rf, err),
              "auto/none failed: %s", err.c_str());
        CHECK(!m.active(), "auto/none must leave masker inactive");
        CHECK(!is_json_rf, "auto/none must keep is_json_response_format=false");
    }

    // 2b. tool_choice = "required" -> masker active, is_json_response_format=false, round-trips OutParser
    {
        const gxsrv::JValue req = must_parse_json(
            std::string(R"({"tools": )") + kM1ToolsJsonStr + R"(, "tool_choice": "required"})");
        gx::v05::JsonSchemaMasker m;
        bool is_json_rf = true;
        std::string err;
        CHECK(gxsrv::configure_request_schema_masker(req, m, is_json_rf, err),
              "required failed: %s", err.c_str());
        CHECK(m.active(), "tool_choice=required must activate masker");
        CHECK(!is_json_rf, "tool_choice=required must NOT set is_json_response_format");

        std::mt19937_64 rng(0x60C23B01ull);
        int hit_read = 0, hit_patch = 0, ok_cnt = 0;
        for (int i = 0; i < 120; ++i) {
            std::string out;
            const bool done = sample_no_deadlock_walk(m, vocab, rng, out, (i < 15), false);
            gxsrv::OutParser op;
            // Feed in small chunks to simulate SSE streaming!
            gxsrv::OutEvent acc;
            for (size_t pos = 0; pos < out.size(); pos += 3) {
                const gxsrv::OutEvent ev = gxsrv::feed_chat_delta(op, out.substr(pos, 3), is_json_rf);
                acc.content += ev.content;
                acc.reasoning += ev.reasoning;
                for (const auto& tc : ev.tool_calls) acc.tool_calls.push_back(tc);
            }
            const gxsrv::OutEvent fl = gxsrv::flush_chat_parser(op, is_json_rf);
            acc.content += fl.content;
            acc.reasoning += fl.reasoning;
            for (const auto& tc : fl.tool_calls) acc.tool_calls.push_back(tc);

            std::string perr, verr;
            bool ok = done && acc.tool_calls.size() == 1 && acc.content.empty() && acc.reasoning.empty();
            if (ok) {
                const auto& tc = acc.tool_calls[0];
                gxsrv::JValue args_val;
                ok = gx::v05::strict_json_parse_full(tc.arguments, args_val, perr);
                if (ok && tc.name == "read_file") {
                    ++hit_read;
                    ok = gx::v05::validate_json_schema(args_val, read_file_schema, false, verr);
                } else if (ok && tc.name == "apply_patch") {
                    ++hit_patch;
                    ok = gx::v05::validate_json_schema(args_val, apply_patch_schema, false, verr);
                } else {
                    ok = false;
                }
            }
            if (ok) {
                ++ok_cnt;
            } else {
                CHECK(false, "M2 tool_choice=required[%d] failed done=%d tcs=%zu content='%s' out='%s' perr='%s' verr='%s'",
                      i, (int)done, acc.tool_calls.size(), acc.content.c_str(), out.c_str(),
                      perr.c_str(), verr.c_str());
                break;
            }
        }
        CHECK(ok_cnt == 120, "M2 tool_choice=required: %d/120 valid", ok_cnt);
        CHECK(hit_read > 0 && hit_patch > 0, "both tools exercised (read=%d patch=%d)", hit_read, hit_patch);
    }

    // 2c. tool_choice object forcing a specific function ("apply_patch")
    {
        const gxsrv::JValue req = must_parse_json(
            std::string(R"({"tools": )") + kM1ToolsJsonStr +
            R"(, "tool_choice": {"type": "function", "function": {"name": "apply_patch"}}})");
        gx::v05::JsonSchemaMasker m;
        bool is_json_rf = true;
        std::string err;
        CHECK(gxsrv::configure_request_schema_masker(req, m, is_json_rf, err),
              "forced apply_patch failed: %s", err.c_str());
        CHECK(m.active() && !is_json_rf, "forced function activates masker without json_rf bypass");

        std::mt19937_64 rng(0x60C23B02ull);
        for (int i = 0; i < 40; ++i) {
            std::string out;
            const bool done = sample_no_deadlock_walk(m, vocab, rng, out, (i < 5), false);
            gxsrv::OutParser op;
            gxsrv::OutEvent ev = op.feed(out);
            gxsrv::OutEvent fl = op.flush();
            for (const auto& tc : fl.tool_calls) ev.tool_calls.push_back(tc);
            CHECK(done && ev.tool_calls.size() == 1 && ev.tool_calls[0].name == "apply_patch",
                  "forced function[%d] got name='%s' out='%s'",
                  i, ev.tool_calls.empty() ? "<none>" : ev.tool_calls[0].name.c_str(), out.c_str());
        }
    }

    // 2d. Unknown function in tool_choice object -> returns false cleanly (HTTP 400)
    {
        const gxsrv::JValue req = must_parse_json(
            std::string(R"({"tools": )") + kM1ToolsJsonStr +
            R"(, "tool_choice": {"type": "function", "function": {"name": "does_not_exist"}}})");
        gx::v05::JsonSchemaMasker m;
        bool is_json_rf = false;
        std::string err;
        CHECK(!gxsrv::configure_request_schema_masker(req, m, is_json_rf, err),
              "unknown tool_choice function must fail");
        CHECK(!err.empty(), "error message must be populated");
    }
}

// ===========================================================================
// 3. Bug 3C: special_tag_ids Cleanup & OutParser Bypass for json_schema/json_object
// ===========================================================================
static void test_bug3c_special_tags_and_outparser_bypass(const gx::v05::CompiledSchemaVocab& vocab,
                                                         int32_t think_open,
                                                         int32_t think_close,
                                                         int32_t tc_open,
                                                         int32_t tc_close) {
    // 3a. CompiledSchemaVocab::special_tag_ids excludes <think> & </think>, retains <tool_call> & </tool_call>
    auto in_special_tags = [&](int32_t id) {
        return std::find(vocab.special_tag_ids.begin(), vocab.special_tag_ids.end(), id) !=
               vocab.special_tag_ids.end();
    };
    CHECK(!in_special_tags(think_open), "<think> MUST be excluded from special_tag_ids");
    CHECK(!in_special_tags(think_close), "</think> MUST be excluded from special_tag_ids");
    CHECK(in_special_tags(tc_open), "<tool_call> MUST remain in special_tag_ids");
    CHECK(in_special_tags(tc_close), "</tool_call> MUST remain in special_tag_ids");

    // 3b. configure_request_schema_masker sets is_json_response_format properly
    {
        const gxsrv::JValue req_schema = must_parse_json(
            std::string(R"({"response_format":{"type":"json_schema","json_schema":{"name":"m2","strict":true,"schema":)") +
            kM2JsonSchemaStr + R"(}}})");
        gx::v05::JsonSchemaMasker m;
        bool is_json_rf = false;
        std::string err;
        CHECK(gxsrv::configure_request_schema_masker(req_schema, m, is_json_rf, err), "%s", err.c_str());
        CHECK(m.active() && is_json_rf, "json_schema must set is_json_response_format=true");
    }
    {
        const gxsrv::JValue req_obj = must_parse_json(R"({"response_format":{"type":"json_object"}})");
        gx::v05::JsonSchemaMasker m;
        bool is_json_rf = false;
        std::string err;
        CHECK(gxsrv::configure_request_schema_masker(req_obj, m, is_json_rf, err), "%s", err.c_str());
        CHECK(m.active() && is_json_rf, "json_object must set is_json_response_format=true");
    }
    {
        const gxsrv::JValue req_text = must_parse_json(R"({"response_format":{"type":"text"}})");
        gx::v05::JsonSchemaMasker m;
        bool is_json_rf = true;
        std::string err;
        CHECK(gxsrv::configure_request_schema_masker(req_text, m, is_json_rf, err), "%s", err.c_str());
        CHECK(!m.active() && !is_json_rf, "text response_format must keep is_json_response_format=false");
    }

    // 3c. JSON string containing <think> and <tool_call> tags is NOT corrupted when bypassing OutParser
    const std::string tricky_json =
        R"({"task_id":"keep <think>internal</think> and <tool_call>{\"name\":\"x\"}</tool_call> literal","ok":true})";
    {
        // With bypass (json_schema / json_object): 100% verbatim in content, 0 reasoning, 0 tool_calls
        gxsrv::OutParser sp;
        std::string got_content, got_reason;
        std::vector<gxsrv::ParsedToolCall> got_tcs;
        for (size_t pos = 0; pos < tricky_json.size(); pos += 5) {
            const gxsrv::OutEvent ev = gxsrv::feed_chat_delta(sp, tricky_json.substr(pos, 5), /*bypass=*/true);
            got_content += ev.content;
            got_reason += ev.reasoning;
            for (const auto& tc : ev.tool_calls) got_tcs.push_back(tc);
        }
        const gxsrv::OutEvent fl = gxsrv::flush_chat_parser(sp, /*bypass=*/true);
        got_content += fl.content;
        got_reason += fl.reasoning;
        for (const auto& tc : fl.tool_calls) got_tcs.push_back(tc);

        CHECK(got_content == tricky_json, "bypassed json content corrupted: '%s'", got_content.c_str());
        CHECK(got_reason.empty(), "bypassed json must not emit reasoning_content");
        CHECK(got_tcs.empty(), "bypassed json must not emit tool_calls");
        gxsrv::JValue parsed;
        std::string perr;
        CHECK(gx::v05::strict_json_parse_full(got_content, parsed, perr),
              "bypassed json failed strict parse: %s", perr.c_str());
    }
    {
        // Contrast: without bypass (normal chat), OutParser DOES intercept <think> and <tool_call>
        gxsrv::OutParser sp;
        const std::string chat_msg =
            "<think>plan</think>\n<tool_call>\n{\"name\":\"apply_patch\",\"arguments\":{\"path\":\"a.hpp\",\"summary\":\"s\",\"risk_level\":\"low\"}}\n</tool_call>";
        gxsrv::OutEvent ev = gxsrv::feed_chat_delta(sp, chat_msg, /*bypass=*/false);
        const gxsrv::OutEvent fl = gxsrv::flush_chat_parser(sp, /*bypass=*/false);
        ev.content += fl.content;
        ev.reasoning += fl.reasoning;
        for (const auto& tc : fl.tool_calls) ev.tool_calls.push_back(tc);
        CHECK(ev.reasoning == "plan", "normal chat reasoning extracted");
        CHECK(ev.tool_calls.size() == 1 && ev.tool_calls[0].name == "apply_patch",
              "normal chat tool_call extracted");
        CHECK(ev.content.empty(), "normal chat content empty after think+tool_call");
    }
}

}  // namespace

int main() {
    int32_t eos_id = -1, think_open = -1, think_close = -1, tc_open = -1, tc_close = -1;
    const gx::v05::CompiledSchemaVocab vocab =
        build_test_vocab(eos_id, think_open, think_close, tc_open, tc_close);

    test_bug3a_closed_number_bounds(vocab);
    test_bug3b_tools_wiring(vocab);
    test_bug3c_special_tags_and_outparser_bypass(vocab, think_open, think_close, tc_open, tc_close);

    if (g_fails != 0) {
        std::fprintf(stderr, "[host_unit_v060_rc2_serve] FAILED (%d/%d checks failed)\n",
                     g_fails, g_checks);
        return 1;
    }
    std::printf("[host_unit_v060_rc2_serve] ALL %d CHECKS PASSED\n", g_checks);
    return 0;
}
