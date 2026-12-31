// tests/host_unit_v05_kl_metrics.cpp — Pure-CPU Host C++20 Oracle for Track S6
// Cross-checks C++ FP64 KLD / sym_KLD / pruned-KLD / delta-NLL / KLD_excess / top-1 / top-5
// against tools/kl_cross_engine_eval.py to < 1e-10 relative error.
//
// Build & run:
//   g++ -O3 -std=c++20 -march=x86-64-v3 -Wall -Wextra -Werror tests/host_unit_v05_kl_metrics.cpp -o /tmp/hu_v05_s6 && /tmp/hu_v05_s6

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <map>
#include <numeric>
#include <sstream>
#include <string>
#include <sys/wait.h>
#include <unistd.h>
#include <vector>

namespace fs = std::filesystem;

#define CHECK(cond, msg)                                                                   \
    do {                                                                                   \
        if (!(cond)) {                                                                     \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, (msg));         \
            return 1;                                                                      \
        }                                                                                  \
    } while (0)

#define CHECK_CLOSE(got, exp, tol, label)                                                  \
    do {                                                                                   \
        const double _g = (got);                                                           \
        const double _e = (exp);                                                           \
        const double _diff = std::fabs(_g - _e);                                           \
        const double _scale = std::max(1.0, std::fabs(_e));                                \
        if (!std::isfinite(_g) || !std::isfinite(_e) || _diff > (tol) * _scale) {          \
            std::fprintf(stderr,                                                           \
                         "FAIL [%s:%d]: %s mismatch: got=%.15g exp=%.15g diff=%.3e tol=%.3e\n", \
                         __FILE__, __LINE__, (label), _g, _e, _diff, (tol));               \
            return 1;                                                                      \
        }                                                                                  \
    } while (0)

// ---------------------------------------------------------------------------
// Minimal Recursive-Descent JSON Parser (for reading Python --json-out)
// ---------------------------------------------------------------------------

struct JsonVal {
    enum Kind { kNull, kBool, kNum, kStr, kArr, kObj } kind = kNull;
    bool b = false;
    double num = 0.0;
    std::string str;
    std::vector<JsonVal> arr;
    std::map<std::string, JsonVal> obj;

    const JsonVal* get(const std::string& key) const {
        if (kind != kObj) return nullptr;
        auto it = obj.find(key);
        return (it == obj.end()) ? nullptr : &it->second;
    }
};

class JsonParser {
  public:
    explicit JsonParser(const std::string& src) : s_(src), pos_(0) {}

    bool parse(JsonVal& out) {
        skip_ws();
        if (!parse_value(out)) return false;
        skip_ws();
        return pos_ == s_.size();
    }

  private:
    const std::string& s_;
    size_t pos_;

    void skip_ws() {
        while (pos_ < s_.size() &&
               (s_[pos_] == ' ' || s_[pos_] == '\t' || s_[pos_] == '\n' || s_[pos_] == '\r')) {
            ++pos_;
        }
    }

    bool parse_value(JsonVal& out) {
        skip_ws();
        if (pos_ >= s_.size()) return false;
        const char c = s_[pos_];
        if (c == '{') return parse_obj(out);
        if (c == '[') return parse_arr(out);
        if (c == '"') {
            out = JsonVal{};
            out.kind = JsonVal::kStr;
            return parse_str(out.str);
        }
        if (c == 't' && s_.compare(pos_, 4, "true") == 0) {
            pos_ += 4;
            out = JsonVal{};
            out.kind = JsonVal::kBool;
            out.b = true;
            return true;
        }
        if (c == 'f' && s_.compare(pos_, 5, "false") == 0) {
            pos_ += 5;
            out = JsonVal{};
            out.kind = JsonVal::kBool;
            out.b = false;
            return true;
        }
        if (c == 'n' && s_.compare(pos_, 4, "null") == 0) {
            pos_ += 4;
            out = JsonVal{};
            out.kind = JsonVal::kNull;
            return true;
        }
        return parse_num(out);
    }

    bool parse_str(std::string& out) {
        if (pos_ >= s_.size() || s_[pos_] != '"') return false;
        ++pos_;
        out.clear();
        while (pos_ < s_.size()) {
            const char c = s_[pos_++];
            if (c == '"') return true;
            if (c == '\\') {
                if (pos_ >= s_.size()) return false;
                const char e = s_[pos_++];
                switch (e) {
                    case '"': out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/': out.push_back('/'); break;
                    case 'b': out.push_back('\b'); break;
                    case 'f': out.push_back('\f'); break;
                    case 'n': out.push_back('\n'); break;
                    case 'r': out.push_back('\r'); break;
                    case 't': out.push_back('\t'); break;
                    case 'u':
                        if (pos_ + 4 > s_.size()) return false;
                        pos_ += 4;
                        out.push_back('?');
                        break;
                    default: return false;
                }
            } else {
                out.push_back(c);
            }
        }
        return false;
    }

    bool parse_num(JsonVal& out) {
        const char* start = s_.c_str() + pos_;
        char* end = nullptr;
        const double val = std::strtod(start, &end);
        if (end == start) return false;
        pos_ = static_cast<size_t>(end - s_.c_str());
        out = JsonVal{};
        out.kind = JsonVal::kNum;
        out.num = val;
        return true;
    }

    bool parse_arr(JsonVal& out) {
        ++pos_;  // '['
        out = JsonVal{};
        out.kind = JsonVal::kArr;
        skip_ws();
        if (pos_ < s_.size() && s_[pos_] == ']') {
            ++pos_;
            return true;
        }
        while (pos_ < s_.size()) {
            JsonVal elem;
            if (!parse_value(elem)) return false;
            out.arr.push_back(std::move(elem));
            skip_ws();
            if (pos_ >= s_.size()) return false;
            if (s_[pos_] == ']') {
                ++pos_;
                return true;
            }
            if (s_[pos_] != ',') return false;
            ++pos_;
        }
        return false;
    }

    bool parse_obj(JsonVal& out) {
        ++pos_;  // '{'
        out = JsonVal{};
        out.kind = JsonVal::kObj;
        skip_ws();
        if (pos_ < s_.size() && s_[pos_] == '}') {
            ++pos_;
            return true;
        }
        while (pos_ < s_.size()) {
            skip_ws();
            std::string key;
            if (!parse_str(key)) return false;
            skip_ws();
            if (pos_ >= s_.size() || s_[pos_] != ':') return false;
            ++pos_;
            JsonVal val;
            if (!parse_value(val)) return false;
            out.obj.emplace(std::move(key), std::move(val));
            skip_ws();
            if (pos_ >= s_.size()) return false;
            if (s_[pos_] == '}') {
                ++pos_;
                return true;
            }
            if (s_[pos_] != ',') return false;
            ++pos_;
        }
        return false;
    }
};

// ---------------------------------------------------------------------------
// RAII Temp Directory Guard (guarantees zero /tmp leftovers on any exit path)
// ---------------------------------------------------------------------------

struct TempDirGuard {
    fs::path dir;
    explicit TempDirGuard(const std::string& prefix) {
        dir = fs::temp_directory_path() / (prefix + std::to_string(static_cast<long long>(::getpid())));
        std::error_code ec;
        fs::remove_all(dir, ec);
        fs::create_directories(dir, ec);
    }
    ~TempDirGuard() {
        std::error_code ec;
        fs::remove_all(dir, ec);
    }
};

// ---------------------------------------------------------------------------
// Exact C++20 FP64 Reference Math
// ---------------------------------------------------------------------------

struct CppMetrics {
    double kl_fwd_mean = 0.0;
    double kl_fwd_median = 0.0;
    double kl_fwd_p95 = 0.0;
    double kl_fwd_p99 = 0.0;
    double kl_rev_mean = 0.0;
    double sym_kld_mean = 0.0;
    double kl_fwd_pruned_m16_mean = 0.0;
    double top1_pct = 0.0;
    double top5_overlap_pct = 0.0;
    double max_abs_dlogit = 0.0;
    double p99_abs_dlogit = 0.0;
    double cosine_mean = 0.0;
    double nll_ref = 0.0;
    double nll_test = 0.0;
    double delta_nll = 0.0;
    double abs_delta_nll = 0.0;
    double ppl_ratio = 1.0;
};

static double quantile_linear(std::vector<double> vals, double q) {
    if (vals.empty()) return 0.0;
    std::sort(vals.begin(), vals.end());
    if (vals.size() == 1) return vals[0];
    const double pos = q * static_cast<double>(vals.size() - 1);
    const size_t lo = static_cast<size_t>(std::floor(pos));
    const size_t hi = static_cast<size_t>(std::ceil(pos));
    if (lo == hi) return vals[lo];
    const double frac = pos - static_cast<double>(lo);
    return vals[lo] * (1.0 - frac) + vals[hi] * frac;
}

static std::vector<int> top5_indices(const float* row, int V) {
    std::vector<int> idx(static_cast<size_t>(V));
    std::iota(idx.begin(), idx.end(), 0);
    const int k = std::min(5, V);
    std::partial_sort(idx.begin(), idx.begin() + k, idx.end(), [row](int a, int b) {
        if (row[a] != row[b]) return row[a] > row[b];
        return a < b;
    });
    idx.resize(static_cast<size_t>(k));
    return idx;
}

static CppMetrics compute_cpp_metrics_raw_f32(const std::vector<float>& ref,
                                              const std::vector<float>& test,
                                              int N,
                                              int V,
                                              const std::vector<int64_t>& ids) {
    CppMetrics M{};
    std::vector<double> kl_fwd_v(static_cast<size_t>(N));
    std::vector<double> kl_rev_v(static_cast<size_t>(N));
    std::vector<double> sym_v(static_cast<size_t>(N));
    std::vector<double> kl_pruned_v(static_cast<size_t>(N));
    std::vector<double> all_abs_diff;
    all_abs_diff.reserve(static_cast<size_t>(N) * static_cast<size_t>(V));

    int top1_hits = 0;
    double top5_sum = 0.0;
    double cos_sum = 0.0;
    double max_abs = 0.0;
    double nll_ref_sum = 0.0;
    double nll_test_sum = 0.0;
    int nll_cnt = 0;

    std::vector<double> lp_r(static_cast<size_t>(V));
    std::vector<double> lp_t(static_cast<size_t>(V));
    std::vector<double> p_r(static_cast<size_t>(V));
    std::vector<double> p_t(static_cast<size_t>(V));

    for (int r = 0; r < N; ++r) {
        const float* rr = ref.data() + static_cast<size_t>(r) * static_cast<size_t>(V);
        const float* tt = test.data() + static_cast<size_t>(r) * static_cast<size_t>(V);

        double mr = static_cast<double>(rr[0]);
        double mt = static_cast<double>(tt[0]);
        int imr = 0, imt = 0;
        for (int i = 1; i < V; ++i) {
            if (static_cast<double>(rr[i]) > mr) {
                mr = static_cast<double>(rr[i]);
                imr = i;
            }
            if (static_cast<double>(tt[i]) > mt) {
                mt = static_cast<double>(tt[i]);
                imt = i;
            }
        }
        if (imr == imt) ++top1_hits;

        double sr = 0.0, st = 0.0;
        for (int i = 0; i < V; ++i) {
            sr += std::exp(static_cast<double>(rr[i]) - mr);
            st += std::exp(static_cast<double>(tt[i]) - mt);
        }
        const double lse_r = mr + std::log(sr);
        const double lse_t = mt + std::log(st);

        double kf = 0.0, kr = 0.0, kp = 0.0;
        double dot = 0.0, nr2 = 0.0, nt2 = 0.0;
        for (int i = 0; i < V; ++i) {
            const double vr = static_cast<double>(rr[i]);
            const double vt = static_cast<double>(tt[i]);
            lp_r[static_cast<size_t>(i)] = vr - lse_r;
            lp_t[static_cast<size_t>(i)] = vt - lse_t;
            p_r[static_cast<size_t>(i)] = std::exp(vr - mr) / sr;
            p_t[static_cast<size_t>(i)] = std::exp(vt - mt) / st;

            kf += p_r[static_cast<size_t>(i)] * (lp_r[static_cast<size_t>(i)] - lp_t[static_cast<size_t>(i)]);
            kr += p_t[static_cast<size_t>(i)] * (lp_t[static_cast<size_t>(i)] - lp_r[static_cast<size_t>(i)]);
            if (lp_r[static_cast<size_t>(i)] > -16.0) {
                kp += p_r[static_cast<size_t>(i)] * (lp_r[static_cast<size_t>(i)] - lp_t[static_cast<size_t>(i)]);
            }

            const double ad = std::fabs(vr - vt);
            if (ad > max_abs) max_abs = ad;
            all_abs_diff.push_back(ad);

            dot += vr * vt;
            nr2 += vr * vr;
            nt2 += vt * vt;
        }
        kl_fwd_v[static_cast<size_t>(r)] = kf;
        kl_rev_v[static_cast<size_t>(r)] = kr;
        sym_v[static_cast<size_t>(r)] = 0.5 * (kf + kr);
        kl_pruned_v[static_cast<size_t>(r)] = kp;

        if (nr2 == 0.0 && nt2 == 0.0) {
            cos_sum += 1.0;
        } else if (nr2 > 0.0 && nt2 > 0.0) {
            cos_sum += dot / (std::sqrt(nr2) * std::sqrt(nt2));
        }

        const auto t5r = top5_indices(rr, V);
        const auto t5t = top5_indices(tt, V);
        int ov = 0;
        for (int a : t5r) {
            if (std::find(t5t.begin(), t5t.end(), a) != t5t.end()) ++ov;
        }
        top5_sum += 100.0 * static_cast<double>(ov) / static_cast<double>(std::min(5, V));

        if (r + 1 < static_cast<int>(ids.size())) {
            const int64_t tgt = ids[static_cast<size_t>(r + 1)];
            if (tgt >= 0 && tgt < V) {
                nll_ref_sum += -lp_r[static_cast<size_t>(tgt)];
                nll_test_sum += -lp_t[static_cast<size_t>(tgt)];
                ++nll_cnt;
            }
        }
    }

    auto mean_of = [](const std::vector<double>& v) -> double {
        double s = 0.0;
        for (double x : v) s += x;
        return v.empty() ? 0.0 : s / static_cast<double>(v.size());
    };

    M.kl_fwd_mean = mean_of(kl_fwd_v);
    M.kl_fwd_median = quantile_linear(kl_fwd_v, 0.50);
    M.kl_fwd_p95 = quantile_linear(kl_fwd_v, 0.95);
    M.kl_fwd_p99 = quantile_linear(kl_fwd_v, 0.99);
    M.kl_rev_mean = mean_of(kl_rev_v);
    M.sym_kld_mean = mean_of(sym_v);
    M.kl_fwd_pruned_m16_mean = mean_of(kl_pruned_v);
    M.top1_pct = 100.0 * static_cast<double>(top1_hits) / static_cast<double>(N);
    M.top5_overlap_pct = top5_sum / static_cast<double>(N);
    M.max_abs_dlogit = max_abs;
    M.p99_abs_dlogit = quantile_linear(all_abs_diff, 0.99);
    M.cosine_mean = cos_sum / static_cast<double>(N);

    if (nll_cnt > 0) {
        M.nll_ref = nll_ref_sum / static_cast<double>(nll_cnt);
        M.nll_test = nll_test_sum / static_cast<double>(nll_cnt);
        M.delta_nll = M.nll_test - M.nll_ref;
        M.abs_delta_nll = std::fabs(M.delta_nll);
        M.ppl_ratio = std::exp(M.delta_nll);
    }
    return M;
}

// ---------------------------------------------------------------------------
// File Helpers & Subprocess Runner
// ---------------------------------------------------------------------------

static bool write_f32_bin(const fs::path& path, const std::vector<float>& data) {
    std::ofstream f(path, std::ios::binary);
    if (!f) return false;
    f.write(reinterpret_cast<const char*>(data.data()),
            static_cast<std::streamsize>(data.size() * sizeof(float)));
    return f.good();
}

static bool write_ids_file(const fs::path& path, const std::vector<int64_t>& ids) {
    std::ofstream f(path);
    if (!f) return false;
    for (int64_t v : ids) f << v << "\n";
    return f.good();
}

static bool read_file_str(const fs::path& path, std::string& out) {
    std::ifstream f(path);
    if (!f) return false;
    std::ostringstream ss;
    ss << f.rdbuf();
    out = ss.str();
    return true;
}

static int run_cmd_capture(const std::string& cmd, std::string& output) {
    output.clear();
    FILE* pipe = ::popen(cmd.c_str(), "r");
    if (!pipe) return -1;
    char buf[4096];
    while (std::fgets(buf, sizeof(buf), pipe) != nullptr) {
        output.append(buf);
    }
    const int status = ::pclose(pipe);
    if (status == -1) return -1;
    if (WIFEXITED(status)) return WEXITSTATUS(status);
    return -2;
}

static fs::path locate_eval_script() {
    fs::path rel("tools/kl_cross_engine_eval.py");
    if (fs::exists(rel)) return fs::canonical(rel);
    fs::path from_src = fs::path(__FILE__).parent_path().parent_path() / "tools" / "kl_cross_engine_eval.py";
    if (fs::exists(from_src)) return fs::canonical(from_src);
    return rel;
}

static double json_num_path(const JsonVal& root, const std::string& k1, const std::string& k2) {
    const JsonVal* p1 = root.get(k1);
    if (!p1) return std::nan("");
    const JsonVal* p2 = p1->get(k2);
    if (!p2 || p2->kind != JsonVal::kNum) return std::nan("");
    return p2->num;
}

// Deterministic SplitMix64 PRNG for reproducible synthetic logits
struct SplitMix64 {
    uint64_t state;
    explicit SplitMix64(uint64_t s) : state(s) {}
    uint64_t next_u64() {
        uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31);
    }
    double uniform(double lo, double hi) {
        const double u = static_cast<double>(next_u64() >> 11) * (1.0 / 9007199254740992.0);
        return lo + u * (hi - lo);
    }
};

// Write llama.cpp '_logits_' uint16_t format (perplexity.cpp:79-107, 466-526 [MIT])
static bool write_llama_base_cpp(const fs::path& path,
                                 const std::vector<float>& logits_eval,
                                 const std::vector<int32_t>& tokens,
                                 uint32_t n_ctx,
                                 int32_t n_vocab,
                                 int32_t n_chunk,
                                 double& out_oracle_pruned_kld_mean,
                                 const std::vector<float>& test_eval) {
    const int32_t first = static_cast<int32_t>(n_ctx / 2);
    const int32_t n_eval = static_cast<int32_t>(n_ctx) - 1 - first;
    const int32_t nv = 2 * ((n_vocab + 1) / 2) + 4;
    const int32_t total_rows = n_chunk * n_eval;

    std::ofstream f(path, std::ios::binary);
    if (!f) return false;
    f.write("_logits_", 8);
    f.write(reinterpret_cast<const char*>(&n_ctx), sizeof(n_ctx));
    f.write(reinterpret_cast<const char*>(&n_vocab), sizeof(n_vocab));
    f.write(reinterpret_cast<const char*>(&n_chunk), sizeof(n_chunk));
    f.write(reinterpret_cast<const char*>(tokens.data()),
            static_cast<std::streamsize>(tokens.size() * sizeof(int32_t)));

    double kld_sum = 0.0;
    std::vector<uint16_t> row_buf(static_cast<size_t>(nv), 0);

    for (int32_t r = 0; r < total_rows; ++r) {
        const float* lg = logits_eval.data() + static_cast<size_t>(r) * static_cast<size_t>(n_vocab);
        float max_l = lg[0];
        float min_l = lg[0];
        for (int32_t i = 1; i < n_vocab; ++i) {
            if (lg[i] > max_l) max_l = lg[i];
            if (lg[i] < min_l) min_l = lg[i];
        }
        min_l = std::max(min_l, max_l - 16.0f);
        double se = 0.0;
        for (int32_t i = 0; i < n_vocab; ++i) se += std::exp(static_cast<double>(lg[i]) - static_cast<double>(max_l));
        const float lse = static_cast<float>(std::log(se));
        const float min_lp = min_l - max_l - lse;
        const float scale = (max_l - min_l) / 65535.0f;

        std::fill(row_buf.begin(), row_buf.end(), 0);
        std::memcpy(row_buf.data(), &scale, sizeof(float));
        std::memcpy(row_buf.data() + 2, &min_lp, sizeof(float));
        if (scale > 0.0f) {
            const float inv_s = 1.0f / scale;
            for (int32_t i = 0; i < n_vocab; ++i) {
                if (lg[i] > min_l) {
                    const int q = static_cast<int>(std::lround(static_cast<double>(inv_s) *
                                                               static_cast<double>(lg[i] - min_l)));
                    row_buf[static_cast<size_t>(4 + i)] =
                        static_cast<uint16_t>(std::clamp(q, 0, 65535));
                }
            }
        }
        f.write(reinterpret_cast<const char*>(row_buf.data()),
                static_cast<std::streamsize>(row_buf.size() * sizeof(uint16_t)));

        // Compute exact perplexity.cpp:191-235 FP64 pruned KLD against test_eval[r]
        const float* tg = test_eval.data() + static_cast<size_t>(r) * static_cast<size_t>(n_vocab);
        double tm = static_cast<double>(tg[0]);
        for (int32_t i = 1; i < n_vocab; ++i) {
            if (static_cast<double>(tg[i]) > tm) tm = static_cast<double>(tg[i]);
        }
        double tse = 0.0;
        for (int32_t i = 0; i < n_vocab; ++i) tse += std::exp(static_cast<double>(tg[i]) - tm);
        const double tlse = tm + std::log(tse);

        double rk = 0.0;
        for (int32_t i = 0; i < n_vocab; ++i) {
            const double plb = static_cast<double>(scale) * static_cast<double>(row_buf[static_cast<size_t>(4 + i)]) +
                               static_cast<double>(min_lp);
            if (plb > -16.0) {
                rk += std::exp(plb) * (plb - static_cast<double>(tg[i]) + tlse);
            }
        }
        kld_sum += rk;
    }

    out_oracle_pruned_kld_mean = kld_sum / static_cast<double>(total_rows);
    return f.good();
}

int main() {
    const fs::path py_script = locate_eval_script();
    CHECK(fs::exists(py_script), "tools/kl_cross_engine_eval.py not found");

    TempDirGuard tmp("hu_v05_s6_");
    SplitMix64 rng(0x563035305336ULL);

    // -----------------------------------------------------------------------
    // Case 1: Non-trivial synthetic [N=24, V=512] FP32 dumps + .ids + KLD_excess
    // -----------------------------------------------------------------------
    constexpr int N = 24;
    constexpr int V = 512;
    std::vector<float> ref_logits(static_cast<size_t>(N) * V);
    std::vector<float> test_logits(static_cast<size_t>(N) * V);
    std::vector<float> floor_b_logits(static_cast<size_t>(N) * V);
    std::vector<int64_t> ids(static_cast<size_t>(N));

    for (int r = 0; r < N; ++r) {
        ids[static_cast<size_t>(r)] = static_cast<int64_t>(rng.next_u64() % static_cast<uint64_t>(V));
        const int peak_tok = static_cast<int>(rng.next_u64() % static_cast<uint64_t>(V));
        const int second_tok = (peak_tok + 7) % V;
        const float shift = static_cast<float>(rng.uniform(-2.0, 2.0));
        for (int i = 0; i < V; ++i) {
            float base = static_cast<float>(rng.uniform(-6.0, 1.5));
            if (i == peak_tok) base += 6.5f;
            if (i == second_tok) base += 5.2f;
            const size_t idx = static_cast<size_t>(r) * V + static_cast<size_t>(i);
            ref_logits[idx] = base;
            // Controlled perturbation + per-row shift
            const float eps = static_cast<float>(rng.uniform(-0.18, 0.18));
            test_logits[idx] = base + shift + eps;
            // Smaller pure-FP32 reassociation noise pair for --noise-floor-ref
            const float f_eps = static_cast<float>(rng.uniform(-0.04, 0.04));
            floor_b_logits[idx] = base + f_eps;
        }
    }

    const fs::path p_ref = tmp.dir / "ref.bin";
    const fs::path p_test = tmp.dir / "test.bin";
    const fs::path p_floor_b = tmp.dir / "floor_b.bin";
    const fs::path p_ids = tmp.dir / "ref.bin.ids";
    const fs::path p_json1 = tmp.dir / "out1.json";

    CHECK(write_f32_bin(p_ref, ref_logits), "write ref.bin");
    CHECK(write_f32_bin(p_test, test_logits), "write test.bin");
    CHECK(write_f32_bin(p_floor_b, floor_b_logits), "write floor_b.bin");
    CHECK(write_ids_file(p_ids, ids), "write ref.bin.ids");

    const CppMetrics cpp_m = compute_cpp_metrics_raw_f32(ref_logits, test_logits, N, V, ids);
    const CppMetrics cpp_floor = compute_cpp_metrics_raw_f32(ref_logits, floor_b_logits, N, V, ids);
    const double exp_excess_fwd = std::max(0.0, cpp_m.kl_fwd_mean - cpp_floor.kl_fwd_mean);
    const double exp_excess_sym = std::max(0.0, cpp_m.sym_kld_mean - cpp_floor.sym_kld_mean);

    {
        std::ostringstream cmd;
        cmd << "python3 " << py_script.string()
            << " --ref " << p_ref.string()
            << " --test " << p_test.string()
            << " --regime 2 --kv-ref fp16 --kv-test fp16"
            << " --vocab " << V
            << " --noise-floor-ref " << p_ref.string() << " " << p_floor_b.string()
            << " --bootstrap-iters 100 --quiet"
            << " --json-out " << p_json1.string() << " 2>&1";
        std::string out;
        const int rc = run_cmd_capture(cmd.str(), out);
        if (rc != 0) {
            std::fprintf(stderr, "Python cmd failed (rc=%d): %s\n", rc, out.c_str());
            return 1;
        }
    }

    std::string jstr1;
    CHECK(read_file_str(p_json1, jstr1), "read out1.json");
    JsonVal j1;
    CHECK(JsonParser(jstr1).parse(j1), "parse out1.json");

    constexpr double kTol = 1e-10;
    CHECK_CLOSE(json_num_path(j1, "kl_fwd", "mean"), cpp_m.kl_fwd_mean, kTol, "kl_fwd.mean");
    CHECK_CLOSE(json_num_path(j1, "kl_fwd", "median"), cpp_m.kl_fwd_median, kTol, "kl_fwd.median");
    CHECK_CLOSE(json_num_path(j1, "kl_fwd", "p95"), cpp_m.kl_fwd_p95, kTol, "kl_fwd.p95");
    CHECK_CLOSE(json_num_path(j1, "kl_fwd", "p99"), cpp_m.kl_fwd_p99, kTol, "kl_fwd.p99");
    CHECK_CLOSE(json_num_path(j1, "kl_rev", "mean"), cpp_m.kl_rev_mean, kTol, "kl_rev.mean");
    CHECK_CLOSE(json_num_path(j1, "sym_kld", "mean"), cpp_m.sym_kld_mean, kTol, "sym_kld.mean");
    CHECK_CLOSE(json_num_path(j1, "kl_fwd_pruned_m16", "mean"),
                cpp_m.kl_fwd_pruned_m16_mean, kTol, "kl_fwd_pruned_m16.mean");
    CHECK_CLOSE(json_num_path(j1, "agreement", "top1_pct"), cpp_m.top1_pct, kTol, "agreement.top1_pct");
    CHECK_CLOSE(json_num_path(j1, "agreement", "top5_overlap_pct"),
                cpp_m.top5_overlap_pct, kTol, "agreement.top5_overlap_pct");
    CHECK_CLOSE(json_num_path(j1, "logit_geometry", "max_abs_dlogit"),
                cpp_m.max_abs_dlogit, kTol, "logit_geometry.max_abs_dlogit");
    CHECK_CLOSE(json_num_path(j1, "logit_geometry", "p99_abs_dlogit"),
                cpp_m.p99_abs_dlogit, kTol, "logit_geometry.p99_abs_dlogit");
    CHECK_CLOSE(json_num_path(j1, "logit_geometry", "cosine_similarity_mean"),
                cpp_m.cosine_mean, kTol, "logit_geometry.cosine_similarity_mean");
    CHECK_CLOSE(json_num_path(j1, "nll", "nll_ref"), cpp_m.nll_ref, kTol, "nll.nll_ref");
    CHECK_CLOSE(json_num_path(j1, "nll", "nll_test"), cpp_m.nll_test, kTol, "nll.nll_test");
    CHECK_CLOSE(json_num_path(j1, "nll", "delta_nll"), cpp_m.delta_nll, kTol, "nll.delta_nll");
    CHECK_CLOSE(json_num_path(j1, "nll", "abs_delta_nll"), cpp_m.abs_delta_nll, kTol, "nll.abs_delta_nll");
    CHECK_CLOSE(json_num_path(j1, "nll", "ppl_ratio"), cpp_m.ppl_ratio, kTol, "nll.ppl_ratio");
    CHECK_CLOSE(json_num_path(j1, "noise_floor", "kld_excess_fwd"),
                exp_excess_fwd, kTol, "noise_floor.kld_excess_fwd");
    CHECK_CLOSE(json_num_path(j1, "noise_floor", "kld_excess_sym"),
                exp_excess_sym, kTol, "noise_floor.kld_excess_sym");
    std::printf("  PASS 1/3: C++ vs Python raw-f32 FP64 metrics + KLD_excess match < 1e-10 "
                "(sym_KLD=%.6e, KLD_excess=%.6e, dNLL=%+.6e)\n",
                cpp_m.sym_kld_mean, exp_excess_sym, cpp_m.delta_nll);

    // -----------------------------------------------------------------------
    // Case 2: C++ llama.cpp '_logits_' uint16_t base file vs Python cross-check
    // -----------------------------------------------------------------------
    constexpr uint32_t kCtx = 12;
    constexpr int32_t kVocabL = 63;  // intentionally odd to verify 4-byte row padding!
    constexpr int32_t kChunks = 2;
    constexpr int32_t kEvalRows = kChunks * (static_cast<int32_t>(kCtx) - 1 - static_cast<int32_t>(kCtx / 2));

    std::vector<int32_t> l_toks(static_cast<size_t>(kChunks) * kCtx);
    for (auto& t : l_toks) t = static_cast<int32_t>(rng.next_u64() % static_cast<uint64_t>(kVocabL));
    std::vector<float> l_ref(static_cast<size_t>(kEvalRows) * static_cast<size_t>(kVocabL));
    std::vector<float> l_test(static_cast<size_t>(kEvalRows) * static_cast<size_t>(kVocabL));
    for (size_t i = 0; i < l_ref.size(); ++i) {
        l_ref[i] = static_cast<float>(rng.uniform(-5.0, 5.0));
        l_test[i] = l_ref[i] + static_cast<float>(rng.uniform(-0.12, 0.12));
    }

    const fs::path p_llama_ref = tmp.dir / "llama_ref.bin";
    const fs::path p_llama_test = tmp.dir / "llama_test.bin";
    const fs::path p_json2 = tmp.dir / "out2.json";
    double oracle_pruned_mean = 0.0;
    CHECK(write_llama_base_cpp(p_llama_ref, l_ref, l_toks, kCtx, kVocabL, kChunks,
                               oracle_pruned_mean, l_test),
          "write llama_ref.bin");
    CHECK(write_f32_bin(p_llama_test, l_test), "write llama_test.bin");

    {
        std::ostringstream cmd;
        cmd << "python3 " << py_script.string()
            << " --ref " << p_llama_ref.string()
            << " --test " << p_llama_test.string()
            << " --regime 2 --kv-ref q8_0 --kv-test int8"
            << " --bootstrap-iters 50 --quiet"
            << " --json-out " << p_json2.string() << " 2>&1";
        std::string out;
        const int rc = run_cmd_capture(cmd.str(), out);
        if (rc != 0) {
            std::fprintf(stderr, "Python llama-base cmd failed (rc=%d): %s\n", rc, out.c_str());
            return 1;
        }
    }

    std::string jstr2;
    CHECK(read_file_str(p_json2, jstr2), "read out2.json");
    JsonVal j2;
    CHECK(JsonParser(jstr2).parse(j2), "parse out2.json");
    CHECK_CLOSE(json_num_path(j2, "kl_fwd_pruned_m16", "mean"),
                oracle_pruned_mean, kTol, "llama-base kl_fwd_pruned_m16.mean");
    std::printf("  PASS 2/3: C++ vs Python llama.cpp '_logits_' uint16 pruned KLD match < 1e-10 "
                "(kl_pruned=%.6e)\n",
                oracle_pruned_mean);

    // -----------------------------------------------------------------------
    // Case 3: Verify CLI rejects mismatched KV modes with non-zero exit code
    // -----------------------------------------------------------------------
    {
        std::ostringstream cmd;
        cmd << "python3 " << py_script.string()
            << " --ref " << p_ref.string()
            << " --test " << p_test.string()
            << " --regime 2 --kv-ref fp16 --kv-test nvfp4"
            << " --vocab " << V << " --quiet 2>&1";
        std::string out;
        const int rc = run_cmd_capture(cmd.str(), out);
        CHECK(rc != 0, "expected non-zero exit code on mismatched KV modes");
        CHECK(out.find("REFUSED") != std::string::npos, "expected REFUSED diagnostic on KV mismatch");
    }
    std::printf("  PASS 3/3: CLI KV-mismatch guardrail rejection verified\n");

    std::printf("host_unit_v05_kl_metrics: ALL 3/3 PASS\n");
    return 0;
}
