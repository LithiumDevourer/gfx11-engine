// json_mini.hpp - minimal self-contained JSON value / parser / escaper (§44.29 Phase 4C).
// No external dependencies: standard C++17 only.
#pragma once

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

namespace gxsrv {

struct JValue {
    enum Kind { kNull, kBool, kNum, kStr, kArr, kObj };
    Kind kind = kNull;
    bool b = false;
    double num = 0.0;
    std::string str;
    std::vector<JValue> arr;      // kArr
    std::vector<std::string> keys;  // kObj (parallel arrays: std::pair with an incomplete type is
    std::vector<JValue> vals;       //  not usable inside the class body, so keys/vals are separate)

    const JValue* find(const std::string& k) const {
        if (kind != kObj) return nullptr;
        for (size_t i = 0; i < keys.size() && i < vals.size(); ++i)
            if (keys[i] == k) return &vals[i];
        return nullptr;
    }
    void set(const std::string& k, const JValue& v) {
        kind = kObj;
        keys.push_back(k);
        vals.push_back(v);
    }
    double as_num(double dflt = 0.0) const {
        if (kind == kNum) return num;
        if (kind == kBool) return b ? 1.0 : 0.0;
        if (kind == kStr) return std::atof(str.c_str());
        return dflt;
    }
    int64_t as_int(int64_t dflt = 0) const {
        if (kind == kNum) return (int64_t)num;
        if (kind == kBool) return b ? 1 : 0;
        if (kind == kStr) return (int64_t)std::strtoll(str.c_str(), nullptr, 10);
        return dflt;
    }
    bool as_bool(bool dflt = false) const {
        if (kind == kBool) return b;
        if (kind == kNum) return num != 0.0;
        if (kind == kStr) return str == "true" || str == "1";
        return dflt;
    }
    std::string as_str(const std::string& dflt = std::string()) const {
        if (kind == kStr) return str;
        if (kind == kNum) {
            char b2[64];
            std::snprintf(b2, sizeof b2, "%.17g", num);
            return std::string(b2);
        }
        return dflt;
    }
};

class JParser {
  public:
    JParser(const char* p, size_t n) : p_(p), n_(n) {}
    bool parse(JValue& v, std::string& err) {
        skip();
        if (!value(v, err)) return false;
        skip();
        return true;
    }

  private:
    const char* p_;
    size_t n_;
    size_t i_ = 0;

    void skip() {
        while (i_ < n_) {
            const char c = p_[i_];
            if (c == ' ' || c == '\t' || c == '\r' || c == '\n') ++i_;
            else break;
        }
    }
    bool eof() const { return i_ >= n_; }
    char peek() const { return i_ < n_ ? p_[i_] : '\0'; }

    static void append_utf8(std::string& s, unsigned cp) {
        if (cp < 0x80) {
            s.push_back((char)cp);
        } else if (cp < 0x800) {
            s.push_back((char)(0xC0 | (cp >> 6)));
            s.push_back((char)(0x80 | (cp & 0x3F)));
        } else if (cp < 0x10000) {
            s.push_back((char)(0xE0 | (cp >> 12)));
            s.push_back((char)(0x80 | ((cp >> 6) & 0x3F)));
            s.push_back((char)(0x80 | (cp & 0x3F)));
        } else {
            s.push_back((char)(0xF0 | (cp >> 18)));
            s.push_back((char)(0x80 | ((cp >> 12) & 0x3F)));
            s.push_back((char)(0x80 | ((cp >> 6) & 0x3F)));
            s.push_back((char)(0x80 | (cp & 0x3F)));
        }
    }

    bool hex4(unsigned& out) {
        if (i_ + 4 > n_) return false;
        out = 0;
        for (int k = 0; k < 4; ++k) {
            const char c = p_[i_ + k];
            unsigned d;
            if (c >= '0' && c <= '9') d = (unsigned)(c - '0');
            else if (c >= 'a' && c <= 'f') d = (unsigned)(c - 'a' + 10);
            else if (c >= 'A' && c <= 'F') d = (unsigned)(c - 'A' + 10);
            else return false;
            out = out * 16 + d;
        }
        i_ += 4;
        return true;
    }

    bool string(std::string& out) {
        if (peek() != '"') return false;
        ++i_;
        out.clear();
        while (i_ < n_) {
            const char c = p_[i_++];
            if (c == '"') return true;
            if (c != '\\') {
                out.push_back(c);
                continue;
            }
            if (eof()) return false;
            const char e = p_[i_++];
            switch (e) {
                case '"': out.push_back('"'); break;
                case '\\': out.push_back('\\'); break;
                case '/': out.push_back('/'); break;
                case 'b': out.push_back('\b'); break;
                case 'f': out.push_back('\f'); break;
                case 'n': out.push_back('\n'); break;
                case 'r': out.push_back('\r'); break;
                case 't': out.push_back('\t'); break;
                case 'u': {
                    unsigned cp = 0;
                    if (!hex4(cp)) return false;
                    if (cp >= 0xD800 && cp <= 0xDBFF && i_ + 1 < n_ && p_[i_] == '\\' && p_[i_ + 1] == 'u') {
                        i_ += 2;
                        unsigned lo = 0;
                        if (!hex4(lo)) return false;
                        if (lo >= 0xDC00 && lo <= 0xDFFF)
                            cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
                        else
                            cp = 0xFFFD;
                    }
                    append_utf8(out, cp);
                    break;
                }
                default: return false;
            }
        }
        return false;
    }

    bool value(JValue& v, std::string& err) {
        skip();
        if (eof()) {
            err = "unexpected end of JSON";
            return false;
        }
        const char c = peek();
        if (c == '{') {
            ++i_;
            v.kind = JValue::kObj;
            skip();
            if (peek() == '}') {
                ++i_;
                return true;
            }
            for (;;) {
                skip();
                std::string k;
                if (!string(k)) {
                    err = "expected object key";
                    return false;
                }
                skip();
                if (peek() != ':') {
                    err = "expected ':'";
                    return false;
                }
                ++i_;
                JValue sub;
                if (!value(sub, err)) return false;
                v.keys.push_back(k);
                v.vals.push_back(sub);
                skip();
                if (peek() == ',') {
                    ++i_;
                    continue;
                }
                if (peek() == '}') {
                    ++i_;
                    return true;
                }
                err = "expected ',' or '}'";
                return false;
            }
        }
        if (c == '[') {
            ++i_;
            v.kind = JValue::kArr;
            skip();
            if (peek() == ']') {
                ++i_;
                return true;
            }
            for (;;) {
                JValue sub;
                if (!value(sub, err)) return false;
                v.arr.push_back(sub);
                skip();
                if (peek() == ',') {
                    ++i_;
                    continue;
                }
                if (peek() == ']') {
                    ++i_;
                    return true;
                }
                err = "expected ',' or ']'";
                return false;
            }
        }
        if (c == '"') {
            v.kind = JValue::kStr;
            if (!string(v.str)) {
                err = "bad string";
                return false;
            }
            return true;
        }
        if (c == 't' && i_ + 4 <= n_ && std::strncmp(p_ + i_, "true", 4) == 0) {
            i_ += 4;
            v.kind = JValue::kBool;
            v.b = true;
            return true;
        }
        if (c == 'f' && i_ + 5 <= n_ && std::strncmp(p_ + i_, "false", 5) == 0) {
            i_ += 5;
            v.kind = JValue::kBool;
            v.b = false;
            return true;
        }
        if (c == 'n' && i_ + 4 <= n_ && std::strncmp(p_ + i_, "null", 4) == 0) {
            i_ += 4;
            v.kind = JValue::kNull;
            return true;
        }
        // number
        {
            const char* start = p_ + i_;
            char* end = nullptr;
            const double d = std::strtod(start, &end);
            if (end == start) {
                err = "bad value";
                return false;
            }
            i_ += (size_t)(end - start);
            v.kind = JValue::kNum;
            v.num = d;
            return true;
        }
    }
};

inline bool json_parse(const std::string& text, JValue& out, std::string& err) {
    JParser p(text.data(), text.size());
    return p.parse(out, err);
}

inline std::string json_escape(const std::string& s) {
    std::string o;
    o.reserve(s.size() + 8);
    for (unsigned char c : s) {
        switch (c) {
            case '"': o += "\\\""; break;
            case '\\': o += "\\\\"; break;
            case '\n': o += "\\n"; break;
            case '\r': o += "\\r"; break;
            case '\t': o += "\\t"; break;
            case '\b': o += "\\b"; break;
            case '\f': o += "\\f"; break;
            default:
                if (c < 0x20) {
                    char b[8];
                    std::snprintf(b, sizeof b, "\\u%04x", c);
                    o += b;
                } else {
                    o.push_back((char)c);
                }
        }
    }
    return o;
}

inline std::string jstr(const std::string& s) { return std::string("\"") + json_escape(s) + "\""; }
inline std::string jnum(double v) {
    char b[64];
    if (v == (double)(int64_t)v && std::fabs(v) < 1e15)
        std::snprintf(b, sizeof b, "%lld", (long long)v);
    else
        std::snprintf(b, sizeof b, "%.10g", v);
    return std::string(b);
}
inline std::string jbool(bool v) { return v ? std::string("true") : std::string("false"); }

}  // namespace gxsrv
