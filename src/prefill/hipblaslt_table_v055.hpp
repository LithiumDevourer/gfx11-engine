// src/prefill/hipblaslt_table_v055.hpp — v0.5.5 Track P1: Version-Guarded Static hipBLASLt Table
//
// Clean-room MIT adaptation of Strata-rdna3 hipblaslt_tuning.hpp:
//   - Parses STRATA_HIPBLASLT_TUNING_V1 tables (tools/hip/gfx1100-hipblaslt-rocm102.txt).
//   - Strictly requires BOTH RDNA3 architecture-family match (gfx1100/gfx1101/gfx1102) AND
//     EXACT hipblasLtGetVersion() integer match (e.g., 100202 vs 100500 are NOT interchangeable:
//     100202 IDs 540-542/1147 vs 100500 IDs 1034-1036/2106!).
//   - Zero wall-clock runtime autotune (GUARDRAILS §3.15 -> deterministic Gate 7 hash).
//   - Deterministic fallback to prefill_dense_w7a.hip / static_lt_heur_idx / rocblas_gemm_ex
//     on any mismatch, unsupported algo, or when GX_V055_LT_TABLE=0 (default OFF).
#pragma once

#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <limits>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#if defined(__HIPCC__) || defined(__HIP_PLATFORM_AMD__)
#include <hipblaslt/hipblaslt.h>
#endif

namespace gx {
namespace v055 {
namespace lt {

static constexpr const char* kDefaultTablePath = "tools/hip/gfx1100-hipblaslt-rocm102.txt";

enum class InputType : uint8_t { f16 = 0, bf16 = 1 };

struct TuningRow {
    InputType type        = InputType::bf16;
    int       n           = 0;
    int       k           = 0;
    int       ldy         = 0;
    int       t_bucket    = 0;
    int       solution_id = -1;
};

static inline bool lt_table_env_enabled() noexcept {
    const char* v = std::getenv("GX_V055_LT_TABLE");
    return (v != nullptr && *v != '\0' && std::atoi(v) != 0);
}

static inline std::string lt_table_env_path() {
    const char* v = std::getenv("GX_V055_LT_TABLE_PATH");
    if (v != nullptr && *v != '\0') return std::string(v);
    return std::string(kDefaultTablePath);
}

static inline std::string lt_table_env_path_for_ver(int runtime_ver) {
    const char* v = std::getenv("GX_V055_LT_TABLE_PATH");
    if (v != nullptr && *v != '\0') return std::string(v);
    if (runtime_ver > 0) {
        const std::string ver_path =
            "tools/hip/gfx1100-hipblaslt-" + std::to_string(runtime_ver) + ".txt";
        std::ifstream f(ver_path);
        if (f.good()) return ver_path;
    }
    return std::string(kDefaultTablePath);
}

static inline std::string strip_gcn_arch_features(const std::string& raw) {
    const size_t colon = raw.find(':');
    return (colon == std::string::npos) ? raw : raw.substr(0, colon);
}

static inline bool is_rdna3_arch(const std::string& arch) noexcept {
    return arch == "gfx1100" || arch == "gfx1101" || arch == "gfx1102";
}

class TuningTable {
public:
    bool load_from_stream(std::istream& input,
                          const std::string& expected_arch_raw,
                          int expected_version,
                          std::string& err) {
        clear();
        const std::string expected_arch = strip_gcn_arch_features(expected_arch_raw);
        if (!is_rdna3_arch(expected_arch)) {
            err = "unsupported non-RDNA3 runtime architecture: " + expected_arch;
            return false;
        }
        if (expected_version <= 0) {
            err = "invalid runtime hipBLASLt version: " + std::to_string(expected_version);
            return false;
        }

        bool saw_header = false;
        std::string line;
        size_t line_number = 0;
        std::vector<TuningRow> parsed_rows;
        std::string parsed_arch;
        int parsed_version = 0;

        while (std::getline(input, line)) {
            ++line_number;
            const size_t first = line.find_first_not_of(" \t\r\n");
            if (first == std::string::npos || line[first] == '#') continue;

            std::istringstream row(line.substr(first));
            if (!saw_header) {
                std::string magic;
                std::string arch;
                int version = 0;
                std::string extra;
                if (!(row >> magic >> arch >> version) || (row >> extra) ||
                    magic != "STRATA_HIPBLASLT_TUNING_V1") {
                    err = "invalid tuning header at line " + std::to_string(line_number);
                    return false;
                }
                const std::string clean_arch = strip_gcn_arch_features(arch);
                if (!is_rdna3_arch(clean_arch)) {
                    err = "tuning architecture mismatch: file=" + clean_arch +
                          " runtime=" + expected_arch;
                    return false;
                }
                // Strict exact hipBLASLt version guard (100202 != 100500!).
                if (version != expected_version) {
                    err = "hipBLASLt version mismatch: file=" + std::to_string(version) +
                          " runtime=" + std::to_string(expected_version);
                    return false;
                }
                parsed_arch = clean_arch;
                parsed_version = version;
                saw_header = true;
                continue;
            }

            std::string type_name;
            int n = 0, k = 0, ldy = 0, t_bucket = 0, solution_id = -1;
            std::string extra;
            if (!(row >> type_name >> n >> k >> ldy >> t_bucket >> solution_id) ||
                (row >> extra) ||
                (type_name != "f16" && type_name != "bf16") ||
                n <= 0 || k <= 0 || ldy < n || t_bucket <= 0 || solution_id < 0) {
                err = "invalid tuning row at line " + std::to_string(line_number);
                return false;
            }
            TuningRow tr;
            tr.type        = (type_name == "f16") ? InputType::f16 : InputType::bf16;
            tr.n           = n;
            tr.k           = k;
            tr.ldy         = ldy;
            tr.t_bucket    = t_bucket;
            tr.solution_id = solution_id;
            for (const auto& existing : parsed_rows) {
                if (existing.type == tr.type && existing.n == tr.n &&
                    existing.k == tr.k && existing.ldy == tr.ldy &&
                    existing.t_bucket == tr.t_bucket) {
                    err = "duplicate tuning key at line " + std::to_string(line_number);
                    return false;
                }
            }
            parsed_rows.push_back(tr);
        }

        if (!saw_header) {
            err = "tuning file has no header";
            return false;
        }
        arch_    = std::move(parsed_arch);
        version_ = parsed_version;
        rows_    = std::move(parsed_rows);
        loaded_  = true;
        return true;
    }

    bool load(const std::string& path,
              const std::string& expected_arch,
              int expected_version,
              std::string& err) {
        std::ifstream input(path);
        if (!input) {
            clear();
            err = "cannot open tuning file: " + path;
            return false;
        }
        return load_from_stream(input, expected_arch, expected_version, err);
    }

    // Deterministic closest-t_bucket lookup (ties break strictly to smaller t_bucket).
    const TuningRow* closest(InputType type, int n, int k, int ldy, int t) const noexcept {
        if (!loaded_ || rows_.empty()) return nullptr;
        const TuningRow* best = nullptr;
        int64_t best_dist = std::numeric_limits<int64_t>::max();
        for (const auto& row : rows_) {
            if (row.type != type || row.n != n || row.k != k || row.ldy != ldy) continue;
            const int64_t dist = (row.t_bucket >= t)
                                     ? (static_cast<int64_t>(row.t_bucket) - static_cast<int64_t>(t))
                                     : (static_cast<int64_t>(t) - static_cast<int64_t>(row.t_bucket));
            if (dist < best_dist ||
                (dist == best_dist && (best == nullptr || row.t_bucket < best->t_bucket))) {
                best = &row;
                best_dist = dist;
            }
        }
        return best;
    }

    void clear() noexcept {
        loaded_ = false;
        version_ = 0;
        arch_.clear();
        rows_.clear();
    }

    bool loaded() const noexcept { return loaded_; }
    const std::string& arch() const noexcept { return arch_; }
    int version() const noexcept { return version_; }
    const std::vector<TuningRow>& rows() const noexcept { return rows_; }

private:
    bool loaded_ = false;
    std::string arch_;
    int version_ = 0;
    std::vector<TuningRow> rows_;
};

#if defined(__HIPCC__) || defined(__HIP_PLATFORM_AMD__)
inline bool query_runtime_hipblaslt_version(hipblasLtHandle_t h, int& out_version) noexcept {
    out_version = 0;
    if (!h) return false;
    return hipblasLtGetVersion(h, &out_version) == HIPBLAS_STATUS_SUCCESS && out_version > 0;
}
#endif

}  // namespace lt
}  // namespace v055
}  // namespace gx
