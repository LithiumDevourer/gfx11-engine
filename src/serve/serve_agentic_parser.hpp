// plans/serve_agentic_parser.hpp — OpenAI Agentic Tools, Thinking, and Streaming Parser (§44.53)
//
// Included inside namespace gxsrv (right after json_mini.hpp and tokenizer.hpp in http_server.hpp).
// Provides:
//   1. jserialize(const JValue&)          — exact JSON serialization for tools & arguments
//   2. build_tools_system_block(...)      — canonical Qwen3 <tools>...</tools> system prompt
//   3. OutParser                          — incremental streaming/non-streaming parser splitting:
//        * <think>...</think>         -> reasoning_content
//        * <tool_call>...</tool_call> -> ToolCall{id, name, arguments}
//        * everything else            -> content
//      Uses exact partial-tag suffix holdback so split tokens NEVER leak raw tags into content!
#pragma once

#include <algorithm>
#include <cstdio>
#include <string>
#include <vector>

namespace gxsrv {

// ------------------------------------------------------------------ JSON serializer
inline std::string jserialize(const JValue& v) {
    switch (v.kind) {
        case JValue::kNull: return "null";
        case JValue::kBool: return jbool(v.b);
        case JValue::kNum:  return jnum(v.num);
        case JValue::kStr:  return jstr(v.str);
        case JValue::kArr: {
            std::string s = "[";
            for (size_t i = 0; i < v.arr.size(); ++i) {
                if (i) s.push_back(',');
                s += jserialize(v.arr[i]);
            }
            s.push_back(']');
            return s;
        }
        case JValue::kObj: {
            std::string s = "{";
            const size_t n = std::min(v.keys.size(), v.vals.size());
            for (size_t i = 0; i < n; ++i) {
                if (i) s.push_back(',');
                s += jstr(v.keys[i]);
                s.push_back(':');
                s += jserialize(v.vals[i]);
            }
            s.push_back('}');
            return s;
        }
    }
    return "null";
}

// ------------------------------------------------------------------ Qwen3 ChatML tools block
inline std::string build_tools_system_block(const JValue* tools, const JValue* tool_choice) {
    if (!tools || tools->kind != JValue::kArr || tools->arr.empty()) return std::string();
    std::string forced_name;
    if (tool_choice) {
        if (tool_choice->kind == JValue::kStr && tool_choice->str == "none") return std::string();
        if (tool_choice->kind == JValue::kObj) {
            if (const JValue* fn = tool_choice->find("function")) {
                if (const JValue* nm = fn->find("name")) forced_name = nm->as_str();
            }
        }
    }
    std::string s;
    s += "# Tools\n\n";
    s += "You may call one or more functions to assist with the user query.\n\n";
    s += "You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n";
    for (const JValue& t : tools->arr) {
        s += jserialize(t);
        s.push_back('\n');
    }
    s += "</tools>\n\n";
    s += "For each function call, return a json object with function name and arguments within "
         "<tool_call></tool_call> XML tags:\n"
         "<tool_call>\n"
         "{\"name\": <function-name>, \"arguments\": <args-json-object>}\n"
         "</tool_call>";
    if (!forced_name.empty()) {
        s += "\nYou MUST call the function \"" + forced_name + "\".";
    } else if (tool_choice && tool_choice->kind == JValue::kStr && tool_choice->str == "required") {
        s += "\nYou MUST call at least one function from <tools>.";
    }
    return s;
}

// Format an incoming assistant message's tool_calls[] array back into Qwen3 <tool_call> blocks
inline std::string format_history_tool_calls(const JValue* msg) {
    if (!msg) return std::string();
    const JValue* tcs = msg->find("tool_calls");
    if (!tcs || tcs->kind != JValue::kArr || tcs->arr.empty()) return std::string();
    std::string out;
    for (const JValue& tc : tcs->arr) {
        const JValue* fn = tc.find("function");
        if (!fn) continue;
        const JValue* nm = fn->find("name");
        const JValue* ar = fn->find("arguments");
        if (!nm) continue;
        std::string arg_raw = "{}";
        if (ar) {
            if (ar->kind == JValue::kStr && !ar->str.empty()) arg_raw = ar->str;
            else if (ar->kind == JValue::kObj) arg_raw = jserialize(*ar);
        }
        if (!out.empty()) out.push_back('\n');
        out += "<tool_call>\n{\"name\": " + jstr(nm->as_str()) + ", \"arguments\": " + arg_raw +
               "}\n</tool_call>";
    }
    return out;
}

// ------------------------------------------------------------------ Incremental Output Parser
struct ParsedToolCall {
    int index = 0;
    std::string id;
    std::string name;
    std::string arguments;  // JSON string per OpenAI spec
};

struct OutEvent {
    std::string content;
    std::string reasoning;
    std::vector<ParsedToolCall> tool_calls;
};

struct OutParser {
    enum Mode { kNormal, kThink, kToolCall };
    Mode mode = kNormal;
    std::string buf;
    std::string tc_buf;
    int next_tc_idx = 0;

    static size_t partial_tag_tail(const std::string& s, const char* const* tags, int ntags) {
        size_t keep = 0;
        for (int t = 0; t < ntags; ++t) {
            const size_t tlen = std::strlen(tags[t]);
            const size_t maxk = std::min(s.size(), tlen - 1);
            for (size_t k = maxk; k > keep; --k) {
                if (s.compare(s.size() - k, k, tags[t], k) == 0) {
                    keep = k;
                    break;
                }
            }
        }
        return keep;
    }

    static std::string trim_ws(const std::string& s) {
        size_t a = 0, b = s.size();
        while (a < b && (s[a] == ' ' || s[a] == '\t' || s[a] == '\r' || s[a] == '\n')) ++a;
        while (b > a && (s[b - 1] == ' ' || s[b - 1] == '\t' || s[b - 1] == '\r' || s[b - 1] == '\n')) --b;
        return s.substr(a, b - a);
    }

    void parse_tool_json(const std::string& raw, OutEvent& ev) {
        const std::string body = trim_ws(raw);
        if (body.empty()) return;
        JValue obj;
        std::string err;
        if (json_parse(body, obj, err) && obj.kind == JValue::kObj) {
            if (const JValue* nm = obj.find("name")) {
                ParsedToolCall tc;
                tc.index = next_tc_idx++;
                char idb[32];
                std::snprintf(idb, sizeof idb, "call_%d", tc.index);
                tc.id = idb;
                tc.name = nm->as_str();
                if (const JValue* ar = obj.find("arguments")) {
                    if (ar->kind == JValue::kStr) tc.arguments = ar->str;
                    else tc.arguments = jserialize(*ar);
                } else {
                    tc.arguments = "{}";
                }
                ev.tool_calls.push_back(std::move(tc));
                return;
            }
        }
        // Fallback: if malformed JSON inside <tool_call>, preserve as normal content rather than dropping
        ev.content += "<tool_call>" + raw + "</tool_call>";
    }

    void step(OutEvent& ev, bool final_flush) {
        static const char* const kNormalTags[] = {"<think>", "</think>", "<tool_call>"};
        static const char* const kThinkTags[]  = {"</think>"};
        static const char* const kToolTags[]   = {"</tool_call>"};

        for (;;) {
            if (mode == kNormal) {
                const size_t p_th = buf.find("<think>");
                const size_t p_ct = buf.find("</think>");
                const size_t p_tc = buf.find("<tool_call>");
                size_t best = std::string::npos;
                int which = -1;
                if (p_th != std::string::npos && p_th < best) { best = p_th; which = 0; }
                if (p_ct != std::string::npos && p_ct < best) { best = p_ct; which = 1; }
                if (p_tc != std::string::npos && p_tc < best) { best = p_tc; which = 2; }
                if (which >= 0) {
                    if (best > 0) ev.content.append(buf, 0, best);
                    if (which == 0) {
                        buf.erase(0, best + 7);
                        mode = kThink;
                    } else if (which == 1) {
                        // Stray </think> when thinking prompt opened externally: strip tag cleanly
                        buf.erase(0, best + 8);
                    } else {
                        buf.erase(0, best + 11);
                        tc_buf.clear();
                        mode = kToolCall;
                    }
                    continue;
                }
                const size_t hold = final_flush ? 0 : partial_tag_tail(buf, kNormalTags, 3);
                if (buf.size() > hold) {
                    ev.content.append(buf, 0, buf.size() - hold);
                    buf.erase(0, buf.size() - hold);
                }
                break;
            } else if (mode == kThink) {
                const size_t p_end = buf.find("</think>");
                if (p_end != std::string::npos) {
                    if (p_end > 0) ev.reasoning.append(buf, 0, p_end);
                    buf.erase(0, p_end + 8);
                    // Trim a single leading newline immediately after </think>
                    if (!buf.empty() && buf[0] == '\n') buf.erase(0, 1);
                    mode = kNormal;
                    continue;
                }
                const size_t hold = final_flush ? 0 : partial_tag_tail(buf, kThinkTags, 1);
                if (buf.size() > hold) {
                    ev.reasoning.append(buf, 0, buf.size() - hold);
                    buf.erase(0, buf.size() - hold);
                }
                break;
            } else {  // kToolCall
                const size_t p_end = buf.find("</tool_call>");
                if (p_end != std::string::npos) {
                    tc_buf.append(buf, 0, p_end);
                    buf.erase(0, p_end + 12);
                    parse_tool_json(tc_buf, ev);
                    tc_buf.clear();
                    mode = kNormal;
                    continue;
                }
                const size_t hold = final_flush ? 0 : partial_tag_tail(buf, kToolTags, 1);
                if (buf.size() > hold) {
                    tc_buf.append(buf, 0, buf.size() - hold);
                    buf.erase(0, buf.size() - hold);
                }
                if (final_flush && !tc_buf.empty()) {
                    // Unclosed tool call at EOS/length: try parsing or fall back to content
                    parse_tool_json(tc_buf, ev);
                    tc_buf.clear();
                }
                break;
            }
        }
    }

    OutEvent feed(const std::string& delta) {
        OutEvent ev;
        if (delta.empty()) return ev;
        buf += delta;
        step(ev, false);
        return ev;
    }

    OutEvent flush() {
        OutEvent ev;
        step(ev, true);
        return ev;
    }
};

inline std::string tool_calls_json(const std::vector<ParsedToolCall>& tcs, bool for_delta) {
    std::string s = "[";
    for (size_t i = 0; i < tcs.size(); ++i) {
        if (i) s.push_back(',');
        s += "{";
        if (for_delta) {
            char ib[32];
            std::snprintf(ib, sizeof ib, "\"index\":%d,", tcs[i].index);
            s += ib;
        }
        s += "\"id\":" + jstr(tcs[i].id) + ",\"type\":\"function\",\"function\":{\"name\":" +
             jstr(tcs[i].name) + ",\"arguments\":" + jstr(tcs[i].arguments) + "}}";
    }
    s.push_back(']');
    return s;
}

}  // namespace gxsrv
