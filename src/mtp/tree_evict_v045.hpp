// src/mtp/tree_evict_v045.hpp — gfx11-engine v0.4.5 Stage T3:
// CLI/Env Control Contract + Tier-Biased Cold-Expert Branch Governor (Ostinato Makespan +
// arXiv:2612.32635 Routing the Speculation Footprint Model + 5-Sample Median TreeEvictTracker)
// + Forward-Compatible v0.5.0 Track S3 Multi-Slot DDTree Bridge.
//
// Strictly outside gx::tp2::Args (0 bytes added to Args).
// Pure C++20 host + HIP compatible, 0 heap allocations on hot path, STRAY_NON_AVX512_SYMS == 0.
#pragma once

#include <algorithm>
#include <bit>
#include <cerrno>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <sys/stat.h>
#include <unistd.h>

#if defined(__has_include)
#if __has_include("mtp/df2_ddtree_v045.hpp")
#include "mtp/df2_ddtree_v045.hpp"
#endif
#endif

#ifndef GX_V045_DYNTREE_TYPES_DEFINED
#define GX_V045_DYNTREE_TYPES_DEFINED
namespace gx { namespace v045 {
static constexpr int kMaxTreeNodes = 32;
static constexpr int kMaxTreeDepth = 15;
static constexpr int kMaxTopK      = 16;
static constexpr int kHeapCap      = 64;

struct alignas(16) DynTreeMeta {
    int32_t  B;                // total nodes in [1..32] (root 0 + B-1 draft nodes)
    int32_t  max_depth;        // max depth[u] in [0..15]
    int32_t  n_spines;         // 1 or 2 for GDN 2-spine caterpillar
    int32_t  pos0;             // anchor logical position (pos_t[u] = pos0 + depth[u])
    int16_t  par[32];          // parent index in [-1..B-2], par[0] = -1, par[u] < u
    int16_t  depth[32];        // logical depth in [0..15], depth[0] = 0
    uint32_t anc_mask[32];     // bit k is 1 iff k <= u is ancestor of u (incl. k == u)
    int8_t   gdn_src[32];      // 0 = read reg sr[], 1 = read scratch spine1_ssm[]
    int8_t   gdn_dst[32];      // -1 = leaf (no mutate), 0 = update sr[], 1 = write spine1_ssm[]
    int8_t   anc_slot[32][16]; // anc_slot[u][d] = unique ancestor node k of u at depth d, else -1
    int8_t   blk_node[32][5];  // for in-tree block off = b - (pos0>>2) in 0..4, completing node w, else -1
    int32_t  tok[32];          // drafted token id at node u (tok[0] = anchor)
    float    score[32];        // cumulative log-survival sigma(u) (score[0] = 0.0f)
};

struct alignas(16) PathDesc32 {
    int32_t a;                 // accepted length in [1..32]
    int32_t bonus_node;        // final accepted node cur = idx[a - 1]
    int8_t  idx[32];           // strictly ascending topological node indices (idx[0] == 0)
};
}}
#endif

namespace gx {
namespace v045 {

// ============================================================================
// 1. CLI & Environment Control Contract (Fail-Closed, v0.3.0 Default-Invariant)
// ============================================================================

static constexpr int kCliNotHandled = 0;
static constexpr int kCliHandledOk  = 1;
static constexpr int kCliParseError = -1;

struct DdTreeCliCfg {
    bool  enabled          = false;  // default 0 -> v0.3.0 linear chain 100% invariant
    int   env_ddtree       = -1;     // -1 unset, 0 GX_V045_DDTREE=0 kill-switch, 1 GX_V045_DDTREE=1
    int   cli_ddtree       = -1;     // -1 unset, 0 --no-ddtree, 1 --ddtree
    bool  dyn_treewy       = false;  // default 1 when enabled, unless GX_V045_DYN_TREEWY=0
    int   env_dyn_treewy   = -1;     // -1 unset, 0/1 from GX_V045_DYN_TREEWY
    int   budget           = 0;      // 0 = auto by tier profile, else explicit [2..32]
    bool  budget_explicit  = false;  // true if explicitly set in [2..32]
    bool  selftest         = false;  // --ddtree-selftest
    float lambda_sel       = 0.50f;  // GX_V045_LAMBDA_SEL
    float lambda_pmi       = 0.15f;  // GX_V045_LAMBDA_PMI
    float lambda_tri_spine = 0.15f;  // GX_V045_LAMBDA_TRI_SPINE
    float lambda_tri_fork  = 0.35f;  // GX_V045_LAMBDA_TRI_FORK
    float tau_ddr5         = 0.18f;  // GX_V045_TAU_DDR5
    float tau_nvme         = 0.28f;  // GX_V045_TAU_NVME
    bool  env_valid        = true;   // false if any GX_V045_* env var failed validation

    inline void reconcile_flags() noexcept {
        if (!env_valid || env_ddtree == 0 || cli_ddtree == 0) {
            enabled = false;
        } else if (cli_ddtree == 1 || env_ddtree == 1) {
            enabled = true;
        } else {
            enabled = false;
        }
        dyn_treewy = enabled && (env_dyn_treewy != 0);
    }

    inline void fail_closed() noexcept {
        enabled         = false;
        dyn_treewy      = false;
        budget          = 0;
        budget_explicit = false;
    }
};

namespace detail {

static inline bool parse_strict_int(const char* raw, int& out) noexcept {
    if (raw == nullptr || raw[0] == '\0') return false;
    // Reject leading whitespace so values like " 16" or " " fail closed.
    if (raw[0] == ' ' || raw[0] == '\t' || raw[0] == '\n' || raw[0] == '\r') return false;
    errno = 0;
    char* end = nullptr;
    const long v = std::strtol(raw, &end, 10);
    if (errno != 0 || end == raw || end == nullptr || *end != '\0') return false;
    if (v < static_cast<long>(std::numeric_limits<int>::min()) ||
        v > static_cast<long>(std::numeric_limits<int>::max())) {
        return false;
    }
    out = static_cast<int>(v);
    return true;
}

static inline bool parse_strict_bool01(const char* raw, int& out) noexcept {
    if (raw == nullptr || raw[0] == '\0') return false;
    if (raw[0] == '0' && raw[1] == '\0') { out = 0; return true; }
    if (raw[0] == '1' && raw[1] == '\0') { out = 1; return true; }
    return false;
}

static inline bool parse_strict_float(const char* raw, float lo, float hi, float& out) noexcept {
    if (raw == nullptr || raw[0] == '\0') return false;
    if (raw[0] == ' ' || raw[0] == '\t' || raw[0] == '\n' || raw[0] == '\r') return false;
    errno = 0;
    char* end = nullptr;
    const double v = std::strtod(raw, &end);
    if (errno != 0 || end == raw || end == nullptr || *end != '\0') return false;
    if (!std::isfinite(v)) return false;
    if (v < static_cast<double>(lo) || v > static_cast<double>(hi)) return false;
    out = static_cast<float>(v);
    return true;
}

static inline int parse_ddtree_cli_arg_impl(int& i, int argc, const char* const* argv,
                                            DdTreeCliCfg& cfg, std::string* err) {
    if (argv == nullptr || i < 0 || i >= argc || argv[i] == nullptr) {
        return kCliNotHandled;
    }
    const char* arg = argv[i];

    if (std::strcmp(arg, "--ddtree") == 0) {
        cfg.cli_ddtree = 1;
        cfg.reconcile_flags();
        return kCliHandledOk;
    }
    if (std::strcmp(arg, "--no-ddtree") == 0) {
        cfg.cli_ddtree = 0;
        cfg.reconcile_flags();
        return kCliHandledOk;
    }
    if (std::strcmp(arg, "--ddtree-selftest") == 0) {
        cfg.selftest = true;
        return kCliHandledOk;
    }

    const bool exact_budget = (std::strcmp(arg, "--ddtree-budget") == 0);
    const bool eq_budget    = (!exact_budget && std::strncmp(arg, "--ddtree-budget=", 16) == 0);
    if (exact_budget || eq_budget) {
        const char* val_str = nullptr;
        if (eq_budget) {
            val_str = arg + 16;
        } else {
            if (i + 1 >= argc || argv[i + 1] == nullptr) {
                cfg.fail_closed();
                if (err != nullptr) {
                    *err = "--ddtree-budget requires an integer in [2..32]";
                }
                return kCliParseError;
            }
            val_str = argv[++i];
        }

        int parsed = 0;
        if (!parse_strict_int(val_str, parsed) || parsed < 2 || parsed > kMaxTreeNodes) {
            cfg.fail_closed();
            if (err != nullptr) {
                *err = std::string("invalid --ddtree-budget '") + val_str +
                       "': must be an integer in [2..32]";
            }
            return kCliParseError;
        }
        cfg.budget          = parsed;
        cfg.budget_explicit = true;
        return kCliHandledOk;
    }

    return kCliNotHandled;
}

}  // namespace detail

using EnvGetterFn = const char* (*)(const char*);

static inline DdTreeCliCfg ddtree_cfg_from_getter(EnvGetterFn getter, std::string* err = nullptr) {
    DdTreeCliCfg cfg{};
    if (getter == nullptr) return cfg;

    auto note_err = [&](const std::string& msg) {
        cfg.env_valid = false;
        if (err != nullptr && err->empty()) {
            *err = msg;
        }
    };

    if (const char* raw = getter("GX_V045_DDTREE"); raw != nullptr && raw[0] != '\0') {
        int b = 0;
        if (detail::parse_strict_bool01(raw, b)) {
            cfg.env_ddtree = b;
        } else {
            cfg.env_ddtree = 0;
            note_err(std::string("invalid GX_V045_DDTREE='") + raw + "' (expected 0 or 1)");
        }
    }

    if (const char* raw = getter("GX_V045_DDTREE_BUDGET"); raw != nullptr && raw[0] != '\0') {
        int v = 0;
        if (detail::parse_strict_int(raw, v) && (v == 0 || (v >= 2 && v <= kMaxTreeNodes))) {
            cfg.budget          = v;
            cfg.budget_explicit = (v >= 2);
        } else {
            cfg.budget          = 0;
            cfg.budget_explicit = false;
            note_err(std::string("invalid GX_V045_DDTREE_BUDGET='") + raw +
                     "' (expected 0 for auto or [2..32])");
        }
    }

    if (const char* raw = getter("GX_V045_DYN_TREEWY"); raw != nullptr && raw[0] != '\0') {
        int b = 0;
        if (detail::parse_strict_bool01(raw, b)) {
            cfg.env_dyn_treewy = b;
        } else {
            cfg.env_dyn_treewy = 0;
            note_err(std::string("invalid GX_V045_DYN_TREEWY='") + raw + "' (expected 0 or 1)");
        }
    }

    auto load_f = [&](const char* name, float lo, float hi, float& dst) {
        if (const char* raw = getter(name); raw != nullptr && raw[0] != '\0') {
            float v = 0.0f;
            if (detail::parse_strict_float(raw, lo, hi, v)) {
                dst = v;
            } else {
                note_err(std::string("invalid ") + name + "='" + raw + "'");
            }
        }
    };

    load_f("GX_V045_LAMBDA_SEL",       0.0f, 4.0f, cfg.lambda_sel);
    load_f("GX_V045_LAMBDA_PMI",       0.0f, 4.0f, cfg.lambda_pmi);
    load_f("GX_V045_LAMBDA_TRI_SPINE", 0.0f, 4.0f, cfg.lambda_tri_spine);
    load_f("GX_V045_LAMBDA_TRI_FORK",  0.0f, 4.0f, cfg.lambda_tri_fork);
    load_f("GX_V045_TAU_DDR5",         0.0f, 1.0f, cfg.tau_ddr5);
    load_f("GX_V045_TAU_NVME",         0.0f, 1.0f, cfg.tau_nvme);

    cfg.reconcile_flags();
    return cfg;
}

static inline DdTreeCliCfg ddtree_cfg_from_env(std::string* err = nullptr) {
    return ddtree_cfg_from_getter([](const char* k) -> const char* { return std::getenv(k); }, err);
}

static inline int parse_ddtree_cli_arg(int& i, int argc, char** argv,
                                       DdTreeCliCfg& cfg, std::string* err = nullptr) {
    return detail::parse_ddtree_cli_arg_impl(i, argc, const_cast<const char* const*>(argv), cfg, err);
}

static inline int parse_ddtree_cli_arg(int& i, int argc, const char* const* argv,
                                       DdTreeCliCfg& cfg, std::string* err = nullptr) {
    return detail::parse_ddtree_cli_arg_impl(i, argc, argv, cfg, err);
}

// ============================================================================
// 1B. v0.5.1 Track R5.1 & R5.5 Helpers: DFlash-2 Auto-Discovery & DDTree Policy
// ============================================================================

// Track R5.1: Resolve default DFlash-2 checkpoint path with Inco AI priority for
// Qwen4-35B-A3B (`is_35b == true`, TP=2 & TP=1), falling back cleanly to RadixArk
// if absent. Checks ALL `incoai` candidates across all `search_roots` before any
// `RadixArk` fallback so `incoai` always wins regardless of directory root order.
using PathExistsFn = bool (*)(const char*);

namespace detail {

static inline bool default_regular_file_readable(const char* path) noexcept {
    if (path == nullptr || path[0] == '\0') return false;
    struct stat st {};
    if (::stat(path, &st) != 0) return false;
    if (!S_ISREG(st.st_mode)) return false;
    return ::access(path, R_OK) == 0;
}

}  // namespace detail

static inline std::string resolve_default_dflash2_path(
    bool is_35b,
    const char* const* search_roots,
    int n_roots,
    PathExistsFn exists_fn = nullptr) {
    if (search_roots == nullptr || n_roots <= 0) return {};
    const PathExistsFn check = (exists_fn != nullptr)
                                   ? exists_fn
                                   : &detail::default_regular_file_readable;

    auto scan_list = [&](const char* const* rels, int n_rels) -> std::string {
        for (int r = 0; r < n_roots; ++r) {
            if (search_roots[r] == nullptr || search_roots[r][0] == '\0') continue;
            std::string base(search_roots[r]);
            while (!base.empty() && base.back() == '/') base.pop_back();
            for (int k = 0; k < n_rels; ++k) {
                std::string cand = base + "/" + rels[k];
                if (check(cand.c_str())) return cand;
            }
        }
        return {};
    };

    if (is_35b) {
        // Pass 1: Inco AI Apache-2.0 65K+ long-context checkpoints (strictly preferred).
        static constexpr const char* kInco35b[] = {
            "incoai/Qwen4-35B-A3B-DFlash2/Qwen4-35B-A3B-DFlash2-Q8_0.gguf",
            "incoai/Qwen4-35B-A3B-DFlash2/Qwen4-35B-A3B-DFlash2.gguf",
            "incoai/Qwen4-35B-A3B-DFlash2/model.safetensors",
            "dflash2_incoai/qwen4-35b/Qwen4-35B-A3B-DFlash2-Q8_0.gguf",
            "dflash2_incoai/qwen4-35b/Qwen4-35B-A3B-DFlash2.gguf",
            "dflash2_incoai/qwen4-35b/model.safetensors",
            "dflash2_incoai/Qwen4-35B-A3B-DFlash2/Qwen4-35B-A3B-DFlash2-Q8_0.gguf",
            "dflash2_incoai/Qwen4-35B-A3B-DFlash2/Qwen4-35B-A3B-DFlash2.gguf",
            "dflash2_incoai/Qwen4-35B-A3B-DFlash2/model.safetensors",
            "dflash2_incoai/Qwen4-35B-A3B-DFlash2-Q8_0.gguf",
            "dflash2_incoai/Qwen4-35B-A3B-DFlash2.gguf",
            "dflash2_incoai/model.safetensors",
            "Qwen4-35B-A3B-DFlash2-incoai.gguf",
            "Qwen4-35B-A3B-DFlash2/Qwen4-35B-A3B-DFlash2-Q8_0.gguf",
            "Qwen4-35B-A3B-DFlash2/Qwen4-35B-A3B-DFlash2.gguf",
            "Qwen4-35B-A3B-DFlash2/model.safetensors",
        };
        std::string hit = scan_list(kInco35b, static_cast<int>(sizeof(kInco35b) / sizeof(kInco35b[0])));
        if (!hit.empty()) return hit;

        // Pass 2: RadixArk fallback checkpoints if Inco AI checkpoint is absent.
        static constexpr const char* kRadix35b[] = {
            "RadixArk/Qwen4-35B-A3B-Dflash2/Qwen4-35B-A3B-Dflash2.gguf",
            "RadixArk/Qwen4-35B-A3B-Dflash2/model.safetensors",
            "Qwen4-35B-A3B-Dflash2/Qwen4-35B-A3B-Dflash2.gguf",
            "Qwen4-35B-A3B-Dflash2/model.safetensors",
            "dflash2/qwen4-35b/Qwen4-35B-A3B-Dflash2.gguf",
            "dflash2/qwen4-35b/model.safetensors",
            "Qwen4-35B-A3B-Dflash2.gguf",
        };
        return scan_list(kRadix35b, static_cast<int>(sizeof(kRadix35b) / sizeof(kRadix35b[0])));
    }

    // QFN 125B Inco AI DFlash-2 checkpoints (prefer Q8_0 over Q4_K_M when present).
    static constexpr const char* kIncoQfn[] = {
        "incoai/Qwen3.8-Flash-Next-DFlash2-GGUF/Qwen3.8-Flash-Next-DFlash2-Q8_0.gguf",
        "incoai/Qwen3.8-Flash-Next-DFlash2-GGUF/Qwen3.8-Flash-Next-DFlash2-Q4_K_M.gguf",
        "incoai/Qwen3.8-Flash-Next-DFlash2/model.safetensors",
        "dflash2_incoai/Qwen3.8-Flash-Next-DFlash2-Q8_0.gguf",
        "dflash2_incoai/Qwen3.8-Flash-Next-DFlash2-Q4_K_M.gguf",
        "Qwen3.8-Flash-Next-DFlash2-Q8_0.gguf",
        "Qwen3.8-Flash-Next-DFlash2-Q4_K_M.gguf",
        "dflash2/qfn/Qwen3.8-Flash-Next-DFlash2-Q8_0.gguf",
        "dflash2/qfn/Qwen3.8-Flash-Next-DFlash2-Q4_K_M.gguf",
    };
    return scan_list(kIncoQfn, static_cast<int>(sizeof(kIncoQfn) / sizeof(kIncoQfn[0])));
}

namespace detail {
static inline std::vector<std::string> build_dflash2_search_roots(const char* model_path) {
    std::vector<std::string> roots;
    auto push_unique = [&](std::string s) {
        while (s.size() > 1u && s.back() == '/') s.pop_back();
        if (s.empty()) return;
        for (const auto& existing : roots) {
            if (existing == s) return;
        }
        roots.push_back(std::move(s));
    };
    if (const char* e = std::getenv("GX_DFLASH2_DIR"); e && e[0] != '\0') push_unique(e);
    if (const char* e = std::getenv("GX_MODEL_DIR");   e && e[0] != '\0') push_unique(e);
    if (model_path && model_path[0] != '\0') {
        std::string cur(model_path);
        for (int depth = 0; depth < 4; ++depth) {
            const size_t sl = cur.find_last_of('/');
            if (sl == std::string::npos || sl == 0u) break;
            cur.resize(sl);
            push_unique(cur);
            if (depth >= 2) push_unique(cur + "/models");
        }
    }
    push_unique("./models");
    return roots;
}
}  // namespace detail

static inline std::string resolve_default_dflash2_path(bool is_35b, const char* model_path = nullptr) {
    const std::vector<std::string> roots = detail::build_dflash2_search_roots(model_path);
    std::vector<const char*> ptrs;
    ptrs.reserve(roots.size());
    for (const auto& r : roots) ptrs.push_back(r.c_str());
    return resolve_default_dflash2_path(is_35b, ptrs.data(), static_cast<int>(ptrs.size()), nullptr);
}

static inline std::string resolve_default_dflash2_path_glimmer15(
    const char* const* search_roots, int n_roots, PathExistsFn exists_fn = nullptr) {
    if (search_roots == nullptr || n_roots <= 0) return {};
    const PathExistsFn check = (exists_fn != nullptr)
                                   ? exists_fn
                                   : &detail::default_regular_file_readable;
    static constexpr const char* kGlimmer15Cands[] = {
        "muse-glimmer-1.5-30b/Muse-Glimmer-1.5-30B-dflash-Q8_0.gguf",
        "muse-glimmer-1.5-30b/Muse-Glimmer-1.5-30B-dflash-Q4_K_M.gguf",
        "muse-glimmer-1.5-30b/Muse-Glimmer-1.5-30B-dflash.gguf",
        "muse-glimmer-1.5-30b/Muse-Glimmer-1.5-30B-assistant/model.safetensors",
        "Muse-Glimmer-1.5-30B-dflash-Q4_K_M.gguf",
        "Muse-Glimmer-1.5-30B-assistant/model.safetensors",
    };
    for (int r = 0; r < n_roots; ++r) {
        if (search_roots[r] == nullptr || search_roots[r][0] == '\0') continue;
        std::string base(search_roots[r]);
        while (!base.empty() && base.back() == '/') base.pop_back();
        for (const char* rel : kGlimmer15Cands) {
            std::string cand = base + "/" + rel;
            if (check(cand.c_str())) return cand;
        }
    }
    return {};
}

static inline std::string resolve_default_dflash2_path_glimmer15(const char* model_path = nullptr) {
    const std::vector<std::string> roots = detail::build_dflash2_search_roots(model_path);
    std::vector<const char*> ptrs;
    ptrs.reserve(roots.size());
    for (const auto& r : roots) ptrs.push_back(r.c_str());
    return resolve_default_dflash2_path_glimmer15(ptrs.data(), static_cast<int>(ptrs.size()), nullptr);
}

// ============================================================================
// 2. Tier-Biased Cold-Expert Branch Governor + Ostinato / arXiv:2612.32635 Cost Model
// ============================================================================

enum class TreeTierKind : uint8_t {
    kPureVramDense = 0,  // Dense target (!is_moe), e.g. Muse Glimmer 1.5 30B (default B=32)
    kPureVramMoe   = 1,  // 100% VRAM MoE (35B TP=2/TP=1, QFN IQ3_S TP=2; default B=16, opt-in 32)
    kDdr5ColdSpill = 2,  // Tier-3 DDR5 cold MoE spill (cpu_mask != 0, t4_mask == 0; B <= 12..14)
    kNvmeT4Spill   = 3,  // Tier-4 NVMe P2P MoE spill (t4_mask != 0; B <= 10 heavy / 12 light)
};

// Track R5.2: Minimum log-survival floor for pure-VRAM MoE first-tile (B <= 16) packing:
// ln(0.01f) = -4.60517019f (admits all real branches while rejecting < 1% noise tokens).
static constexpr float kPureVramMinLogProb = -4.60517019f;
static constexpr int   kPureVramFirstTileB = 16;

// Track R5.5 + v0.6.0-rc2 (F1): Auto-enable policy for `--ddtree` under `--dflash2`:
//   - explicit_off (`--no-ddtree` / `GX_V045_DDTREE=0`) -> always false
//   - explicit_on  (`--ddtree`    / `GX_V045_DDTREE=1`) -> true
//   - kDdr5ColdSpill  -> gated by GX_V051_DDTREE_DDR5      (default 0; GUARDRAILS §3.11 cold-expert fan-out)
//   - kNvmeT4Spill    -> gated by GX_V051_DDTREE_NVME      (default 0; --spec 15 linear wins on warm NVMe)
//   - kPureVramMoe    -> gated by GX_V051_DDTREE_PURE_VRAM (default 0; D68)
//   - kPureVramDense  -> gated by GX_V051_DDTREE_DENSE     (default 0; explicit --ddtree until Wave 3 gate)
static inline bool ddtree_auto_enable_for_tier(TreeTierKind kind,
                                               bool explicit_on,
                                               bool explicit_off,
                                               EnvGetterFn env_getter) noexcept {
    if (explicit_off) return false;
    if (explicit_on)  return true;
    const char* env_key = nullptr;
    switch (kind) {
        case TreeTierKind::kDdr5ColdSpill: env_key = "GX_V051_DDTREE_DDR5";      break;
        case TreeTierKind::kNvmeT4Spill:   env_key = "GX_V051_DDTREE_NVME";      break;
        case TreeTierKind::kPureVramMoe:   env_key = "GX_V051_DDTREE_PURE_VRAM"; break;
        case TreeTierKind::kPureVramDense: env_key = "GX_V051_DDTREE_DENSE";     break;
        default: return false;
    }
    const char* raw = (env_getter != nullptr && env_key != nullptr) ? env_getter(env_key) : nullptr;
    int v = 0;
    return (raw != nullptr && detail::parse_strict_bool01(raw, v) && v == 1);
}

static inline bool ddtree_auto_enable_for_tier(TreeTierKind kind,
                                               bool explicit_on,
                                               bool explicit_off) noexcept {
    return ddtree_auto_enable_for_tier(
        kind, explicit_on, explicit_off,
        [](const char* k) -> const char* { return std::getenv(k); });
}

// Track R5.4: Exact host/GPU shared reference for merging two shard top-16 candidate lists
// (`c0_v/c0_id` + optional `c1_v/c1_id`) and normalizing by exact double-precision full-vocab
// shard LSE (`norm_logp[k] = float(min(0.0, double(u16[k]) - row_lse))`, `-1e30f` if invalid).
// Bit-exact (0-ULP) match to `gx_df2::k_df2_ddtree_top16_logp_v051`.
static inline void extract_ddtree_top16_logp_row_v051(
    const float* c0_v, const int32_t* c0_id, const float* c0_lse,
    const float* c1_v, const int32_t* c1_id, const float* c1_lse,
    bool has_c1,
    int32_t out_cand16[kMaxTopK],
    float   out_norm_logp16[kMaxTopK]) noexcept {
    float   bv[32];
    int32_t bi[32];
    for (int lane = 0; lane < 32; ++lane) {
        int32_t id = -1;
        float   v  = -std::numeric_limits<float>::infinity();
        if (lane < 16) {
            if (c0_id != nullptr && c0_v != nullptr) {
                id = c0_id[lane];
                if (id >= 0) v = c0_v[lane];
            }
        } else if (has_c1 && c1_id != nullptr && c1_v != nullptr) {
            id = c1_id[lane - 16];
            if (id >= 0) v = c1_v[lane - 16];
        }
        bi[lane] = id;
        bv[lane] = (id >= 0) ? v : -std::numeric_limits<float>::infinity();
    }

    const float m0 = (c0_lse != nullptr) ? c0_lse[0] : -std::numeric_limits<float>::infinity();
    const float s0 = (c0_lse != nullptr) ? c0_lse[1] : 0.0f;
    const float m1 = (has_c1 && c1_lse != nullptr) ? c1_lse[0] : -std::numeric_limits<float>::infinity();
    const float s1 = (has_c1 && c1_lse != nullptr) ? c1_lse[1] : 0.0f;
    const bool h0 = (s0 > 0.0f) && std::isfinite(m0) && std::isfinite(s0);
    const bool h1 = (s1 > 0.0f) && std::isfinite(m1) && std::isfinite(s1);
    double row_lse = -std::numeric_limits<double>::infinity();
    if (h0 && h1) {
        const double dm0 = static_cast<double>(m0);
        const double dm1 = static_cast<double>(m1);
        const double m   = (dm0 >= dm1) ? dm0 : dm1;
        const double sum = static_cast<double>(s0) * std::exp(dm0 - m) +
                           static_cast<double>(s1) * std::exp(dm1 - m);
        row_lse = m + std::log(sum);
    } else if (h0) {
        row_lse = static_cast<double>(m0) + std::log(static_cast<double>(s0));
    } else if (h1) {
        row_lse = static_cast<double>(m1) + std::log(static_cast<double>(s1));
    }
    const bool lse_ok = std::isfinite(row_lse);

    for (int lane = 0; lane < 32; ++lane) {
        const float   v  = bv[lane];
        const int32_t id = bi[lane];
        int rk = 0;
        for (int j = 0; j < 32; ++j) {
            const float   vj  = bv[j];
            const int32_t idj = bi[j];
            const bool better = (idj >= 0 && id < 0) ||
                                ((idj >= 0) == (id >= 0) &&
                                 (vj > v || (vj == v && (idj < id || (idj == id && j < lane)))));
            rk += better ? 1 : 0;
        }
        if (rk < kMaxTopK) {
            out_cand16[rk] = id;
            out_norm_logp16[rk] = (id >= 0 && lse_ok)
                                      ? static_cast<float>(std::fmin(0.0, static_cast<double>(v) - row_lse))
                                      : -1e30f;
        }
    }
}

struct TreeTierProfile {
    TreeTierKind kind             = TreeTierKind::kPureVramMoe;
    int          default_budget   = 16;
    int          max_budget       = 16;
    int          max_spines       = 2;
    float        tau_base         = 0.0f;
    float        f_cpu            = 0.0f;
    float        f_t4             = 0.0f;
    int          n_layers         = 48;
    int          gdn_layers       = 36;
    int          max_batch_vram_t = 16;
    bool         is_moe           = true;
    bool         has_cuda_sidecar = false;
    bool         heavy_t4_spill   = false;

    inline bool is_spilled() const noexcept {
        return kind == TreeTierKind::kDdr5ColdSpill || kind == TreeTierKind::kNvmeT4Spill;
    }
    inline bool is_pure_vram() const noexcept {
        return !is_spilled();
    }
};

static inline TreeTierProfile classify_tier_profile(
    uint64_t cpu_moe_layer_mask,
    uint64_t t4_layer_mask,
    int n_layers,
    bool is_moe,
    int gdn_layers,
    bool has_cuda_sidecar,
    int max_batch_vram_t,
    float tau_ddr5 = 0.18f,
    float tau_nvme = 0.28f) noexcept {
    TreeTierProfile p{};
    const int nl = (n_layers > 0) ? n_layers : 1;
    const uint64_t valid_mask = (nl >= 64) ? ~0ull : ((1ull << nl) - 1ull);
    const uint64_t cpu_m = cpu_moe_layer_mask & valid_mask;
    const uint64_t t4_m  = t4_layer_mask & valid_mask;

    const int n_cpu = std::popcount(cpu_m);
    const int n_t4  = std::popcount(t4_m);
    const int vram_cap = (max_batch_vram_t <= 0)
                             ? (is_moe ? 16 : kMaxTreeNodes)
                             : std::clamp(max_batch_vram_t, 2, kMaxTreeNodes);

    p.n_layers         = nl;
    p.gdn_layers       = std::max(0, gdn_layers);
    p.max_batch_vram_t = vram_cap;
    p.is_moe           = is_moe;
    p.has_cuda_sidecar = has_cuda_sidecar;
    p.f_cpu            = static_cast<float>(n_cpu) / static_cast<float>(nl);
    p.f_t4             = static_cast<float>(n_t4)  / static_cast<float>(nl);
    p.max_spines       = (p.gdn_layers > 0) ? 2 : kMaxTreeNodes;

    if (!is_moe) {
        p.kind           = TreeTierKind::kPureVramDense;
        p.default_budget = std::min(kMaxTreeNodes, vram_cap);
        p.max_budget     = std::min(kMaxTreeNodes, vram_cap);
        p.tau_base       = 0.0f;
        p.heavy_t4_spill = false;
        return p;
    }

    if (t4_m != 0ull) {
        p.kind           = TreeTierKind::kNvmeT4Spill;
        p.heavy_t4_spill = (p.f_t4 >= 0.30f);
        const int cap    = p.heavy_t4_spill ? 10 : 12;
        p.default_budget = std::min(cap, vram_cap);
        p.max_budget     = std::min(cap, vram_cap);
        p.tau_base       = std::clamp(tau_nvme, 0.0f, 0.99f);
        return p;
    }

    if (cpu_m != 0ull) {
        p.kind           = TreeTierKind::kDdr5ColdSpill;
        const int cap    = has_cuda_sidecar ? 14 : 12;
        p.default_budget = std::min(cap, vram_cap);
        p.max_budget     = std::min(cap, vram_cap);
        p.tau_base       = std::clamp(tau_ddr5, 0.0f, 0.99f);
        p.heavy_t4_spill = false;
        return p;
    }

    p.kind           = TreeTierKind::kPureVramMoe;
    p.default_budget = std::min(16, vram_cap);
    p.max_budget     = vram_cap;  // supports opt-in --ddtree-budget 32 when vram_cap == 32
    p.tau_base       = 0.0f;
    p.heavy_t4_spill = false;
    return p;
}

using TierProfile = TreeTierProfile;

// v0.6.0-rc2 (F1 addendum): Default budget for long-context MoE dynamic DDTree (`min_pos > 0` / `kv_paged`).
static constexpr int ddtree_longctx_default_budget() noexcept {
    return 10;
}

// v0.6.0-rc2 (F1 addendum): Dynamic per-window `min_pos` resolver for DDTree.
// Returns `min_pos >= 0` if DDTree should arm dynamically for `pos >= min_pos`, or `-1` if OFF.
//   cli_mode:    -1 = --no-ddtree, 0 = auto, +1 = explicit --ddtree
//   cli_min_pos: >= 0 if --ddtree-min-pos <N> was passed, -1 otherwise
//   kv_paged:    true when KV tiering/paging is active (reserved for post-128K A/B promotion)
static inline int ddtree_resolve_min_pos(TreeTierKind kind,
                                         int cli_mode,
                                         int cli_min_pos,
                                         bool kv_paged,
                                         EnvGetterFn env_getter) noexcept {
    (void)kv_paged;
    if (cli_mode < 0) return -1;
    if (cli_mode > 0) return (cli_min_pos >= 0) ? cli_min_pos : 0;
    if (cli_min_pos >= 0) return cli_min_pos;
    const char* e = (env_getter != nullptr) ? env_getter("GX_V051_DDTREE_MIN_POS") : nullptr;
    if (e != nullptr && e[0] != '\0') {
        const int v = std::atoi(e);
        return (v < 0) ? -1 : v;
    }
    if (ddtree_auto_enable_for_tier(kind, /*explicit_on=*/false, /*explicit_off=*/false, env_getter)) {
        return 0;
    }
    // Default OFF until the 3-point 128K / NV-KV+ silicon A/B gate passes >= +5% with DIFF == 0.
    return -1;
}

static inline int ddtree_resolve_min_pos(TreeTierKind kind,
                                         int cli_mode,
                                         int cli_min_pos,
                                         bool kv_paged) noexcept {
    return ddtree_resolve_min_pos(
        kind, cli_mode, cli_min_pos, kv_paged,
        [](const char* k) -> const char* { return std::getenv(k); });
}

static inline int ddtree_resolve_min_pos(const TreeTierProfile& tp,
                                         int cli_mode,
                                         int cli_min_pos,
                                         bool kv_paged,
                                         EnvGetterFn env_getter) noexcept {
    return ddtree_resolve_min_pos(tp.kind, cli_mode, cli_min_pos, kv_paged, env_getter);
}

static inline int ddtree_resolve_min_pos(const TreeTierProfile& tp,
                                         int cli_mode,
                                         int cli_min_pos,
                                         bool kv_paged) noexcept {
    return ddtree_resolve_min_pos(tp.kind, cli_mode, cli_min_pos, kv_paged);
}

// ----------------------------------------------------------------------------
// 5-Sample Sliding-Median TreeEvictTracker (Matches mtp::evict_med5 Jitter Immunity)
// ----------------------------------------------------------------------------
struct TreeEvictTracker {
    double   ver_ring[kMaxTreeNodes + 1][5] = {};
    int      ver_cnt[kMaxTreeNodes + 1]     = {};
    double   verify_ms[kMaxTreeNodes + 1]   = {};
    double   seeded_verify_ms[kMaxTreeNodes + 1] = {};

    double   t1_ring[5]                     = {};
    int      t1_cnt                         = 0;
    double   t1_ms                          = 0.0;

    double   draft_ring[5]                  = {};
    int      draft_cnt                      = 0;
    double   draft_ms                       = 0.0;

    double   commit_ring[5]                 = {};
    int      commit_cnt                     = 0;
    double   commit_ms                      = 0.0;

    // Live EWMA of observed distinct cold/Tier-4 experts per layer at tree size B in [1..32]
    double   u_cold_ewma[kMaxTreeNodes + 1] = {};
    uint64_t u_cold_cnt[kMaxTreeNodes + 1]  = {};
    double   u_t4_ewma[kMaxTreeNodes + 1]   = {};
    uint64_t u_t4_cnt[kMaxTreeNodes + 1]    = {};

    bool     seeded                         = false;

    static inline double med5(const double* buf, int n) noexcept {
        if (buf == nullptr || n <= 0) return 0.0;
        double a[5] = {};
        const int k = (n < 5) ? n : 5;
        for (int i = 0; i < k; ++i) a[i] = buf[i];
        // Tiny insertion sort for k <= 5 (faster than std::sort & zero -Warray-bounds on GCC 16).
        for (int i = 1; i < k; ++i) {
            const double key = a[i];
            int j = i - 1;
            while (j >= 0 && a[j] > key) {
                a[j + 1] = a[j];
                --j;
            }
            a[j + 1] = key;
        }
        return a[k / 2];
    }

    inline void reset() noexcept {
        *this = TreeEvictTracker{};
    }

    inline void seed(double init_t1_ms, double init_draft_ms, double init_commit_ms,
                     const double* init_verify_ms = nullptr, int max_B = kMaxTreeNodes) noexcept {
        reset();
        t1_ms     = std::max(0.0, init_t1_ms);
        draft_ms  = std::max(0.0, init_draft_ms);
        commit_ms = std::max(0.0, init_commit_ms);
        verify_ms[1] = t1_ms;
        seeded_verify_ms[1] = t1_ms;
        if (init_verify_ms != nullptr) {
            const int lim = std::clamp(max_B, 1, kMaxTreeNodes);
            for (int b = 1; b <= lim; ++b) {
                if (init_verify_ms[b] > 0.0 && std::isfinite(init_verify_ms[b])) {
                    verify_ms[b] = init_verify_ms[b];
                    seeded_verify_ms[b] = init_verify_ms[b];
                }
            }
        }
        seeded = true;
    }

    inline void observe_t1(double ms) noexcept {
        if (!(ms > 0.0) || !std::isfinite(ms)) return;
        t1_ring[t1_cnt % 5] = ms;
        ++t1_cnt;
        if (t1_cnt >= 3 || t1_ms <= 0.0) {
            t1_ms = med5(t1_ring, (t1_cnt < 5) ? t1_cnt : 5);
            if (ver_cnt[1] < 3) verify_ms[1] = t1_ms;
        }
    }

    inline void observe_draft(double ms) noexcept {
        if (!(ms >= 0.0) || !std::isfinite(ms)) return;
        draft_ring[draft_cnt % 5] = ms;
        ++draft_cnt;
        if (draft_cnt >= 3 || draft_ms <= 0.0) {
            draft_ms = med5(draft_ring, (draft_cnt < 5) ? draft_cnt : 5);
        }
    }

    inline void observe_commit(double ms) noexcept {
        if (!(ms >= 0.0) || !std::isfinite(ms)) return;
        commit_ring[commit_cnt % 5] = ms;
        ++commit_cnt;
        if (commit_cnt >= 3 || commit_ms <= 0.0) {
            commit_ms = med5(commit_ring, (commit_cnt < 5) ? commit_cnt : 5);
        }
    }

    inline void observe_verify(int B, double ms) noexcept {
        if (B < 1 || B > kMaxTreeNodes || !(ms > 0.0) || !std::isfinite(ms)) return;
        ver_ring[B][ver_cnt[B] % 5] = ms;
        ++ver_cnt[B];
        if (ver_cnt[B] >= 3 || verify_ms[B] <= 0.0) {
            verify_ms[B] = med5(ver_ring[B], (ver_cnt[B] < 5) ? ver_cnt[B] : 5);
            // Enforce non-decreasing verify_ms across observed/seeded B (matching dflash2_forward.hip).
            for (int q = B + 1; q <= kMaxTreeNodes; ++q) {
                if (verify_ms[q] > 0.0 && verify_ms[q] < verify_ms[q - 1]) {
                    verify_ms[q] = verify_ms[q - 1];
                }
            }
            for (int q = B - 1; q >= 1; --q) {
                if (verify_ms[q] > 0.0 && verify_ms[q + 1] > 0.0 && verify_ms[q] > verify_ms[q + 1]) {
                    verify_ms[q] = verify_ms[q + 1];
                }
            }
        }
    }

    inline void observe_unique_cold(int B, double unique_cold_per_layer) noexcept {
        if (B < 1 || B > kMaxTreeNodes || !(unique_cold_per_layer >= 0.0) ||
            !std::isfinite(unique_cold_per_layer)) {
            return;
        }
        const uint64_t c = ++u_cold_cnt[B];
        const double a = std::max(0.10, 1.0 / static_cast<double>(c));
        u_cold_ewma[B] = (c == 1ull) ? unique_cold_per_layer
                                     : ((1.0 - a) * u_cold_ewma[B] + a * unique_cold_per_layer);
    }

    inline void observe_u_t4(int B, double unique_t4_per_layer) noexcept {
        if (B < 1 || B > kMaxTreeNodes || !(unique_t4_per_layer >= 0.0) ||
            !std::isfinite(unique_t4_per_layer)) {
            return;
        }
        const uint64_t c = ++u_t4_cnt[B];
        const double a = std::max(0.10, 1.0 / static_cast<double>(c));
        u_t4_ewma[B] = (c == 1ull) ? unique_t4_per_layer
                                   : ((1.0 - a) * u_t4_ewma[B] + a * unique_t4_per_layer);
    }

    inline bool has_verify(int B, int min_samples = 3) const noexcept {
        return B >= 1 && B <= kMaxTreeNodes && ver_cnt[B] >= min_samples && verify_ms[B] > 0.0;
    }
    inline bool has_u_cold(int B, uint64_t min_samples = 3ull) const noexcept {
        return B >= 1 && B <= kMaxTreeNodes && u_cold_cnt[B] >= min_samples && u_cold_ewma[B] > 0.0;
    }
    inline bool has_u_t4(int B, uint64_t min_samples = 3ull) const noexcept {
        return B >= 1 && B <= kMaxTreeNodes && u_t4_cnt[B] >= min_samples && u_t4_ewma[B] > 0.0;
    }
};

// ----------------------------------------------------------------------------
// Ostinato Makespan + arXiv:2612.32635 ("Routing the Speculation") Cost Parameters
//   T_step(B, D) = C0 + Cd * D + Cw * W + Ce * E(B)
//   E[E(B)]      = sum_{e} (1 - (1 - p_e)^B)   (Prop. 1 Eq. 6 coupon-collector)
// ----------------------------------------------------------------------------
struct FootprintCostParams {
    double C0_ms        = 6.0;    // fixed base step latency (ms)
    double Cd_ms        = 0.06;   // per-depth sequential GDN/QSA latency (ms)
    double Cw_ms        = 0.03;   // per-node width cost after footprint E(B) factored out (ms)
    double Ce_ms        = 0.0;    // L_cold * gamma_ms: per-unique-cold-expert latency (ms)
    int    n_experts    = 512;    // total routed experts per layer
    int    top_k        = 10;     // active experts per token
    double zipf_skew    = 1.05;   // Zipf exponent matching OstinatoMakespanRouter
    double cold_frac    = 0.0;    // fraction of experts residing in cold/spilled tail
    double expert_bytes = 4.0 * 1024.0 * 1024.0;  // bytes per expert (gate + up + down)
    double bw_ddr5_gbs  = 64.0;   // 7800X3D sustained DDR5-6000 BW
    double bw_nvme_gbs  = 14.0;   // Crucial T710 Gen5x4 O_DIRECT sustained BW
    double quant_mult   = 1.33;   // Ostinato cpu_quant_compute_multiplier (Q4_K=1.33, Q6_K=1.22)
    double draft_ms     = 1.10;   // 1-pass DFlash-2 draft latency (ms)
    double rb_ms        = 0.35;   // commit/rollback latency (ms)

    static inline FootprintCostParams defaults_for_tier(const TreeTierProfile& tier,
                                                        int n_experts = 512,
                                                        int top_k = 10,
                                                        double expert_bytes = 4.0 * 1024.0 * 1024.0,
                                                        double quant_mult = 1.33) noexcept {
        FootprintCostParams c{};
        c.n_experts    = std::max(std::max(1, top_k), n_experts);
        c.top_k        = std::max(1, top_k);
        c.expert_bytes = std::max(65536.0, expert_bytes);
        c.quant_mult   = std::clamp(quant_mult, 0.5, 5.0);

        if (tier.kind == TreeTierKind::kPureVramDense) {
            c.C0_ms     = 6.0;
            c.Cd_ms     = 0.04;
            c.Cw_ms     = 0.02;
            c.Ce_ms     = 0.0;
            c.cold_frac = 0.0;
            c.draft_ms  = 1.10;
            c.rb_ms     = 0.25;
        } else if (tier.kind == TreeTierKind::kPureVramMoe) {
            c.C0_ms     = (tier.n_layers <= 40) ? 5.5 : 8.0;
            c.Cd_ms     = 0.05;
            c.Cw_ms     = 0.02;
            c.Ce_ms     = 0.0;
            c.cold_frac = 0.0;
            c.draft_ms  = 1.10;
            c.rb_ms     = 0.30;
        } else if (tier.kind == TreeTierKind::kDdr5ColdSpill) {
            const double n_cold_layers = std::max(1.0, static_cast<double>(tier.n_layers) *
                                                           static_cast<double>(tier.f_cpu));
            // 7800X3D AVX-512 + DDR5 streaming per-expert latency (ms), eased by CUDA sidecar.
            const double gamma_ddr5_ms =
                (c.expert_bytes / (c.bw_ddr5_gbs * 1e6)) * c.quant_mult *
                (tier.has_cuda_sidecar ? 0.62 : 1.0);
            c.C0_ms     = 8.5;
            c.Cd_ms     = 0.06;
            c.Cw_ms     = 0.04;
            c.Ce_ms     = n_cold_layers * gamma_ddr5_ms;
            c.cold_frac = std::clamp(tier.has_cuda_sidecar ? 0.35 : 0.55, 0.10, 0.95);
            c.draft_ms  = 1.25;
            c.rb_ms     = 0.40;
        } else {
            // kNvmeT4Spill: Crucial T710 Gen5x4 NVMe P2P + Ostinato makespan overlap.
            const double n_t4_layers = std::max(1.0, static_cast<double>(tier.n_layers) *
                                                         static_cast<double>(tier.f_t4));
            const double gamma_nvme_ms =
                (c.expert_bytes / (c.bw_nvme_gbs * 1e6)) * (tier.has_cuda_sidecar ? 0.78 : 0.90);
            c.C0_ms     = 9.0;
            c.Cd_ms     = 0.08;
            c.Cw_ms     = 0.05;
            c.Ce_ms     = n_t4_layers * gamma_nvme_ms;
            c.cold_frac = std::clamp(static_cast<double>(tier.f_t4) * 0.70 + 0.15, 0.15, 0.95);
            c.draft_ms  = 1.30;
            c.rb_ms     = 0.45;
        }
        return c;
    }
};

struct ColdTierGovernor;

struct ColdAdmitSession {
    const ColdTierGovernor* gov       = nullptr;
    int                     max_B     = 16;
    double                  e_acc_cur = 1.0;  // root 0 contributes 1.0 mandatory bonus token
    int                     max_depth = 0;
    int                     admitted  = 0;
    int                     pruned    = 0;

    inline void reset(const ColdTierGovernor* g, int budget_limit,
                      double init_e_acc = 1.0, int init_max_depth = 0) noexcept {
        gov       = g;
        max_B     = std::clamp(budget_limit, 1, kMaxTreeNodes);
        e_acc_cur = std::max(1.0, init_e_acc);
        max_depth = std::max(0, init_max_depth);
        admitted  = 0;
        pruned    = 0;
    }

    // Exact signature matching Stage T1 build_ddtree_host admit_fn callback:
    //   bool (*admit_fn)(float sigma, int cur_B, int depth, void* ctx)
    static inline bool callback(float sigma, int cur_B, int depth, void* ctx) noexcept;
};

struct ColdTierGovernor {
    static constexpr float kPureVramMinLogProb = gx::v045::kPureVramMinLogProb;
    static constexpr int   kPureVramFirstTileB = gx::v045::kPureVramFirstTileB;

    TreeTierProfile     tier{};
    FootprintCostParams cost{};
    TreeEvictTracker    tracker{};
    int                 max_budget = 16;  // effective budget cap for current config
    // Precomputed Zipfian coupon-collector curves E[U(B)] = sum_e (1 - (1 - p_e)^B) for B in 0..32
    double              zipf_u_tot[kMaxTreeNodes + 1]  = {};
    double              zipf_u_cold[kMaxTreeNodes + 1] = {};

    inline void configure(const TreeTierProfile& tp, int budget_override = 0,
                          const FootprintCostParams* custom_cost = nullptr) noexcept {
        tier = tp;
        if (custom_cost != nullptr) {
            cost = *custom_cost;
        } else {
            cost = FootprintCostParams::defaults_for_tier(tp);
        }
        if (budget_override >= 2) {
            max_budget = std::clamp(budget_override, 2, tp.max_budget);
        } else {
            max_budget = std::clamp(tp.default_budget, 2, tp.max_budget);
        }
        precompute_zipf_footprint();
    }

    inline bool is_spilled() const noexcept { return tier.is_spilled(); }
    inline bool is_pure_vram() const noexcept { return tier.is_pure_vram(); }

    // Precomputes exact arXiv:2612.32635 Prop. 1 Eq. 6 coupon-collector expectation:
    //   E[E(B)] = sum_{e=0..N-1} (1 - (1 - p_e)^B)
    // and cold-tail subset E_cold(B) = sum_{e=hot_cut..N-1} (1 - (1 - p_e)^B) with 0 heap allocs.
    inline void precompute_zipf_footprint() noexcept {
        for (int b = 0; b <= kMaxTreeNodes; ++b) {
            zipf_u_tot[b]  = 0.0;
            zipf_u_cold[b] = 0.0;
        }
        if (!tier.is_moe || cost.n_experts <= 0) return;

        const int E  = std::max(cost.top_k, cost.n_experts);
        const int tk = std::max(1, cost.top_k);
        const double sk = std::clamp(cost.zipf_skew, 0.1, 3.0);

        double sum_w = 0.0;
        for (int e = 0; e < E; ++e) {
            sum_w += 1.0 / std::pow(static_cast<double>(e + 1), sk);
        }
        if (!(sum_w > 0.0)) return;

        const int cold_cnt = std::clamp(
            static_cast<int>(std::llround(static_cast<double>(E) * std::clamp(cost.cold_frac, 0.0, 1.0))),
            0, E);
        const int hot_cut = E - cold_cnt;

        for (int e = 0; e < E; ++e) {
            const double w  = (1.0 / std::pow(static_cast<double>(e + 1), sk)) / sum_w;
            const double pe = std::min(0.999, static_cast<double>(tk) * w);
            const double q  = 1.0 - pe;
            double q_pow = 1.0;
            const bool is_cold = (e >= hot_cut);
            for (int b = 1; b <= kMaxTreeNodes; ++b) {
                q_pow *= q;
                const double act = 1.0 - q_pow;
                zipf_u_tot[b] += act;
                if (is_cold) zipf_u_cold[b] += act;
            }
        }
    }

    // Import live U_T4(T) EWMA arrays from DraftExpertController (moe_t4_p2p.hip:1112).
    inline void sync_live_u_t4(const double* ewma, const uint64_t* cnt, int max_t) noexcept {
        if (ewma == nullptr || cnt == nullptr || max_t < 1) return;
        const int lim = std::min(max_t, kMaxTreeNodes);
        for (int t = 1; t <= lim; ++t) {
            if (cnt[t] > 0ull && ewma[t] > 0.0 && std::isfinite(ewma[t])) {
                tracker.u_t4_ewma[t] = ewma[t];
                tracker.u_t4_cnt[t]  = cnt[t];
            }
        }
    }

    inline void sync_live_u_cold(const double* ewma, const uint64_t* cnt, int max_t) noexcept {
        if (ewma == nullptr || cnt == nullptr || max_t < 1) return;
        const int lim = std::min(max_t, kMaxTreeNodes);
        for (int t = 1; t <= lim; ++t) {
            if (cnt[t] > 0ull && ewma[t] > 0.0 && std::isfinite(ewma[t])) {
                tracker.u_cold_ewma[t] = ewma[t];
                tracker.u_cold_cnt[t]  = cnt[t];
            }
        }
    }

    // Expected or live-observed unique cold/Tier-4 expert union E(B) per layer.
    inline double expected_footprint_E(int B) const noexcept {
        if (B <= 0 || !tier.is_moe) return 0.0;
        const int b = std::clamp(B, 1, kMaxTreeNodes);
        const bool use_t4 = (tier.kind == TreeTierKind::kNvmeT4Spill);
        const double*   obs_ewma = use_t4 ? tracker.u_t4_ewma : tracker.u_cold_ewma;
        const uint64_t* obs_cnt  = use_t4 ? tracker.u_t4_cnt  : tracker.u_cold_cnt;

        // 1. Direct live EWMA observation at exact B (min 3 samples for jitter stability).
        if (obs_cnt[b] >= 3ull && obs_ewma[b] > 0.0) {
            return obs_ewma[b];
        }

        // 2. Interpolate between nearest lower & higher live-observed points, or anchor-scale Zipf.
        int lo = 0, hi = 0;
        for (int t = b - 1; t >= 1; --t) {
            if (obs_cnt[t] >= 3ull && obs_ewma[t] > 0.0) { lo = t; break; }
        }
        for (int t = b + 1; t <= kMaxTreeNodes; ++t) {
            if (obs_cnt[t] >= 3ull && obs_ewma[t] > 0.0) { hi = t; break; }
        }
        if (lo > 0 && hi > 0) {
            const double frac = static_cast<double>(b - lo) / static_cast<double>(hi - lo);
            return obs_ewma[lo] + frac * (obs_ewma[hi] - obs_ewma[lo]);
        }
        if (lo > 0) {
            const double base_ref = std::max(1e-6, zipf_u_cold[lo]);
            const double ratio    = std::max(1.0, zipf_u_cold[b] / base_ref);
            return obs_ewma[lo] * ratio;
        }
        if (hi > 0) {
            const double base_ref = std::max(1e-6, zipf_u_cold[hi]);
            const double ratio    = std::clamp(zipf_u_cold[b] / base_ref, 0.05, 1.0);
            return obs_ewma[hi] * ratio;
        }

        // 3. Analytic Zipfian coupon-collector fallback (arXiv:2612.32635 Prop. 1 Eq. 6).
        return (tier.is_spilled()) ? zipf_u_cold[b] : zipf_u_tot[b];
    }

    // Analytic footprint step-cost equation: T_step(B, D) = C0 + Cd * D + Cw * W + Ce * E(B)
    inline double model_verify_ms(int B, int depth) const noexcept {
        const int b = std::clamp(B, 1, kMaxTreeNodes);
        const int d = std::clamp(depth, 0, kMaxTreeDepth);
        const double E_b = tier.is_spilled() ? expected_footprint_E(b) : 0.0;
        return cost.C0_ms + cost.Cd_ms * static_cast<double>(d) +
               cost.Cw_ms * static_cast<double>(b) + cost.Ce_ms * E_b;
    }

    inline double effective_draft_ms() const noexcept {
        return (tracker.draft_cnt >= 3) ? tracker.draft_ms
                                        : ((tracker.draft_ms > 0.0) ? tracker.draft_ms : cost.draft_ms);
    }

    inline double effective_commit_ms() const noexcept {
        return (tracker.commit_cnt >= 3) ? tracker.commit_ms
                                         : ((tracker.commit_ms > 0.0) ? tracker.commit_ms : cost.rb_ms);
    }

    // Predicts verify_ms(B, depth): blends live 5-sample median TreeEvictTracker observations
    // with smooth footprint-model marginal extrapolation when B hasn't been sampled >= 3 times yet.
    inline double predict_verify_ms(int B, int depth) const noexcept {
        const int b = std::clamp(B, 1, kMaxTreeNodes);
        const int d = std::clamp(depth, 0, kMaxTreeDepth);
        if (tracker.has_verify(b, 3)) {
            return tracker.verify_ms[b];
        }
        int lo = 0, hi = 0;
        for (int t = b - 1; t >= 1; --t) {
            if (tracker.has_verify(t, 3)) { lo = t; break; }
        }
        for (int t = b + 1; t <= kMaxTreeNodes; ++t) {
            if (tracker.has_verify(t, 3)) { hi = t; break; }
        }
        if (lo > 0 && hi > 0) {
            double frac = 0.0;
            if (tracker.seeded && tracker.seeded_verify_ms[b] > 0.0 &&
                tracker.seeded_verify_ms[lo] > 0.0 &&
                tracker.seeded_verify_ms[hi] > tracker.seeded_verify_ms[lo] + 1e-9) {
                frac = std::clamp((tracker.seeded_verify_ms[b] - tracker.seeded_verify_ms[lo]) /
                                      (tracker.seeded_verify_ms[hi] - tracker.seeded_verify_ms[lo]),
                                  0.0, 1.0);
            } else {
                const double m_lo = model_verify_ms(lo, d);
                const double m_hi = model_verify_ms(hi, d);
                const double m_b  = model_verify_ms(b, d);
                frac = (m_hi > m_lo + 1e-9)
                           ? std::clamp((m_b - m_lo) / (m_hi - m_lo), 0.0, 1.0)
                           : (static_cast<double>(b - lo) / static_cast<double>(hi - lo));
            }
            return tracker.verify_ms[lo] + frac * (tracker.verify_ms[hi] - tracker.verify_ms[lo]);
        }
        if (lo > 0) {
            const double dm =
                (tracker.seeded && tracker.seeded_verify_ms[b] > 0.0 &&
                 tracker.seeded_verify_ms[lo] > 0.0)
                    ? std::max(0.0, tracker.seeded_verify_ms[b] - tracker.seeded_verify_ms[lo])
                    : std::max(0.0, model_verify_ms(b, d) - model_verify_ms(lo, d));
            return tracker.verify_ms[lo] + dm;
        }
        if (hi > 0 && tracker.seeded && tracker.seeded_verify_ms[b] > 0.0 &&
            tracker.seeded_verify_ms[hi] > 0.0) {
            const double dm = std::max(0.0, tracker.seeded_verify_ms[hi] - tracker.seeded_verify_ms[b]);
            return std::max(tracker.t1_ms, tracker.verify_ms[hi] - dm);
        }
        if (tracker.seeded && tracker.verify_ms[b] > 0.0) {
            return tracker.verify_ms[b];
        }
        return model_verify_ms(b, d);
    }

    inline double predict_window_ms(int B, int depth) const noexcept {
        return effective_draft_ms() + predict_verify_ms(B, depth) + effective_commit_ms();
    }

    // Dynamic cold-tier survival probability admission floor tau_cold(B_cur):
    //   - Pure-VRAM (dense / MoE): 0.0f (pack full WMMA tile, 0 wasted lanes!)
    //   - DDR5 cold spill: >= tau_ddr5 (0.18f), gently escalates with B_cur and f_cpu
    //   - NVMe Tier-4 spill: >= tau_nvme (0.28f), escalates with B_cur and f_t4
    inline float tau_cold(int B_cur) const noexcept {
        if (tier.is_pure_vram()) return 0.0f;
        const int bc = std::max(1, B_cur);
        if (tier.kind == TreeTierKind::kDdr5ColdSpill) {
            const float excess = static_cast<float>(std::max(0, bc - 4));
            const float slope  = 0.015f * (0.5f + 0.5f * tier.f_cpu) *
                                 (tier.has_cuda_sidecar ? 0.70f : 1.0f);
            return std::clamp(tier.tau_base + slope * excess, tier.tau_base, 0.85f);
        }
        // kNvmeT4Spill
        const float excess = static_cast<float>(std::max(0, bc - 3));
        const float slope  = 0.025f * (0.6f + 0.8f * tier.f_t4);
        return std::clamp(tier.tau_base + slope * excess, tier.tau_base, 0.90f);
    }

    // Core admission gate for candidate node with cumulative log-survival sigma(u) at cur_B:
    //   - kPureVramDense: always admits up to sess.max_B (flat dense WMMA tile, rejecting < ln(0.01) noise).
    //   - kPureVramMoe (v0.5.1 hardware-verified D68):
    //       * Always rejects noise tokens (`sigma < kPureVramMinLogProb`).
    //       * Unseeded (`!tracker.seeded`): admits up to `sess.max_B` (cold warmup / unit tests).
    //       * Live-seeded (`tracker.seeded == true`): strictly enforces EVICT marginal throughput
    //         monotonicity `(E_acc + p_u) / t(B + 1) > E_acc / t(B)` so sloped MoE verify curves
    //         (`+0.76 ms/tok` on 35B TP=2) prune cleanly to optimal `B` instead of collapsing at `B=16`.
    //   - Spilled tiers (`kDdr5ColdSpill`, `kNvmeT4Spill`): strictly enforces BOTH
    //     (a) `p_u >= tau_cold(cur_B)` AND (b) EVICT marginal throughput monotonicity.
    inline bool try_admit_node(float sigma, int cur_B, int depth,
                               ColdAdmitSession& sess) const noexcept {
        if (cur_B >= sess.max_B || !std::isfinite(sigma)) {
            ++sess.pruned;
            return false;
        }
        const double p_u = std::exp(static_cast<double>(std::min(sigma, 0.0f)));
        if (tier.kind == TreeTierKind::kPureVramDense) {
            // v0.6.0-rc2: NEVER prune cur_B == 1 (depth-1 / primary spine) on kPureVramMinLogProb
            // so dense compressed-logit models (e.g. Muse-Glimmer-1.5 kOutputMultiplier=0.196)
            // never collapse to dd_meta.B == 1 (0 drafted / T=1). For cur_B >= 2 inside the free
            // first dense WMMA tile (cur_B < kPureVramFirstTileB) with flat verify latency, relax
            // the noise floor to 2*kPureVramMinLogProb (ln(1e-4)); enforce kPureVramMinLogProb on
            // sloped curves or 2nd-tile expansion (cur_B >= kPureVramFirstTileB).
            if (tracker.seeded && cur_B >= 2) {
                const double v_cur = predict_verify_ms(cur_B, sess.max_depth);
                const double v_nxt = predict_verify_ms(cur_B + 1, std::max(sess.max_depth, depth));
                const bool flat_first_tile = (cur_B < kPureVramFirstTileB) &&
                                             (v_nxt <= v_cur * 1.05);
                const float dense_floor = flat_first_tile
                                              ? (2.0f * kPureVramMinLogProb)
                                              : kPureVramMinLogProb;
                if (sigma < dense_floor) {
                    ++sess.pruned;
                    return false;
                }
            }
            sess.e_acc_cur += p_u;
            if (depth > sess.max_depth) sess.max_depth = depth;
            ++sess.admitted;
            return true;
        }
        if (tier.kind == TreeTierKind::kPureVramMoe) {
            if (cur_B < kPureVramFirstTileB && sigma < kPureVramMinLogProb) {
                ++sess.pruned;
                return false;
            }
            if (!tracker.seeded) {
                sess.e_acc_cur += p_u;
                if (depth > sess.max_depth) sess.max_depth = depth;
                ++sess.admitted;
                return true;
            }
            if (sigma < kPureVramMinLogProb) {
                ++sess.pruned;
                return false;
            }
            // Live-seeded pure-VRAM MoE: fall through to EVICT marginal throughput monotonicity.
        }

        // (a) Survival probability floor tau_cold(cur_B)
        if (p_u < static_cast<double>(tau_cold(cur_B))) {
            ++sess.pruned;
            return false;
        }

        // (b) Marginal expected throughput monotonicity check
        const double d_ms = effective_draft_ms();
        const double r_ms = effective_commit_ms();
        const double v_cur = predict_verify_ms(cur_B, sess.max_depth);
        const double v_nxt = predict_verify_ms(cur_B + 1, std::max(sess.max_depth, depth));
        const double t_cur = std::max(1e-6, d_ms + v_cur + r_ms);
        const double t_nxt = std::max(1e-6, d_ms + v_nxt + r_ms);

        const double tps_cur = sess.e_acc_cur / t_cur;
        const double tps_nxt = (sess.e_acc_cur + p_u) / t_nxt;
        if (!(tps_nxt > tps_cur)) {
            ++sess.pruned;
            return false;
        }

        sess.e_acc_cur += p_u;
        if (depth > sess.max_depth) sess.max_depth = depth;
        ++sess.admitted;
        return true;
    }

    inline double evaluate_tree_expected_tps(const DynTreeMeta& meta) const noexcept {
        if (meta.B <= 0) return 0.0;
        double e_acc = 1.0;  // root 0
        for (int u = 1; u < meta.B && u < kMaxTreeNodes; ++u) {
            e_acc += std::exp(static_cast<double>(std::min(meta.score[u], 0.0f)));
        }
        const double win_ms = predict_window_ms(meta.B, meta.max_depth);
        return (win_ms > 1e-6) ? (e_acc * 1000.0 / win_ms) : 0.0;
    }
};

inline bool ColdAdmitSession::callback(float sigma, int cur_B, int depth, void* ctx) noexcept {
    if (ctx == nullptr) return true;
    auto* self = static_cast<ColdAdmitSession*>(ctx);
    if (self->gov == nullptr) return cur_B < self->max_B;
    return self->gov->try_admit_node(sigma, cur_B, depth, *self);
}

// ============================================================================
// 3. Forward-Compatible v0.5.0 Track S3 Multi-Slot DDTree Bridge
// ============================================================================

enum class SlotSpecMode : uint8_t {
    kDisabled    = 0,  // non-spec decode (1-node anchor root only)
    kFullDDTree  = 1,  // n_dec == 1: full DDTree (B=16 pure-VRAM, 32 opt-in/dense, 10..12 spill)
    kMiniDDTree  = 2,  // n_dec == 2: 2 x 8 mini-DDTrees packing into 1 BN=16 WMMA tile
    kRaggedChain = 3,  // n_dec >= 3: ForeSpark-compatible 1-spine linear chain on same anc_mask ABI
};

using BilinearScoreFn = void (*)(int depth_1based, int32_t parent_tok,
                                 const int32_t* cand_toks, int n_cand,
                                 float* out_delta, void* user_ctx);

struct SlotTreeCtx {
    int32_t         slot_id               = 0;
    int32_t         n_active_decode_slots = 1;
    int32_t         anchor_tok            = 0;
    int32_t         pos_anchor            = 0;
    int32_t         max_depth             = 7;
    int32_t         tree_budget_override  = 0;  // 0 = auto, else explicit budget cap
    int32_t         batch_offset          = 0;  // starting lane in packed verify batch
    TreeTierProfile tier{};
    float           unary_top16[kMaxTreeDepth * kMaxTopK] = {};
    int32_t         cand_top16[kMaxTreeDepth * kMaxTopK]  = {};
    float           lse_rows[kMaxTreeDepth]               = {};
    int32_t         n_cand_per_row        = kMaxTopK;
    float           lambda_sel            = 0.50f;
    BilinearScoreFn bilinear_fn           = nullptr;
    void*           bilinear_ctx          = nullptr;
    const int32_t*  sam_toks              = nullptr;
    int32_t         sam_n                 = 0;
    int32_t         sam_mlen              = 0;
    bool            allow_spec            = true;
};

struct DynTreeMetaSlice {
    int32_t      slot_id      = 0;
    int32_t      batch_offset = 0;
    int32_t      B_out        = 0;
    SlotSpecMode mode         = SlotSpecMode::kDisabled;
    DynTreeMeta  meta{};
};

static inline SlotSpecMode select_slot_spec_mode(int n_active_decode_slots,
                                                 int B_slot_budget,
                                                 int max_depth,
                                                 bool allow_spec = true) noexcept {
    if (!allow_spec || B_slot_budget <= 1 || max_depth <= 0) {
        return SlotSpecMode::kDisabled;
    }
    if (n_active_decode_slots <= 1) return SlotSpecMode::kFullDDTree;
    if (n_active_decode_slots == 2) return SlotSpecMode::kMiniDDTree;
    return SlotSpecMode::kRaggedChain;
}

// Populates anc_mask, anc_slot, blk_node, and max_depth deterministically from (B, pos0, par, depth).
static inline void populate_dyntree_derived_tables(DynTreeMeta& meta) noexcept {
    const int B = std::clamp(meta.B, 1, kMaxTreeNodes);
    meta.B = B;
    int md = 0;
    const int blk0 = meta.pos0 >> 2;

    for (int u = 0; u < kMaxTreeNodes; ++u) {
        for (int d = 0; d < 16; ++d) meta.anc_slot[u][d] = -1;
        for (int o = 0; o < 5; ++o)  meta.blk_node[u][o] = -1;
    }

    for (int u = 0; u < B; ++u) {
        if (u == 0) {
            meta.par[0]      = -1;
            meta.depth[0]    = 0;
            meta.anc_mask[0] = 1u;
            meta.score[0]    = 0.0f;
        } else {
            const int p = meta.par[u];
            meta.depth[u]    = static_cast<int16_t>(meta.depth[p] + 1);
            meta.anc_mask[u] = meta.anc_mask[p] | (1u << static_cast<uint32_t>(u));
            if (meta.depth[u] > md) md = meta.depth[u];
        }

        // Fill anc_slot[u][d] and blk_node[u][off] by walking ancestors up to root 0.
        int cur = u;
        while (cur >= 0) {
            const int d = meta.depth[cur];
            if (d >= 0 && d < 16) {
                meta.anc_slot[u][d] = static_cast<int8_t>(cur);
            }
            const int abs_p = meta.pos0 + d;
            if ((abs_p & 3) == 3) {
                const int off = (abs_p >> 2) - blk0;
                if (off >= 0 && off < 5) {
                    meta.blk_node[u][off] = static_cast<int8_t>(cur);
                }
            }
            cur = meta.par[cur];
        }
    }
    meta.max_depth = md;
}

// Canonical 2-spine caterpillar reordering (roadmap §1.3) + derived table fill.
// Guarantees par[u] < u and exact live (s0_owner, s1_owner) GDN register/scratch state ownership!
static inline void canonicalize_dyntree_meta_v045(const DynTreeMeta& raw,
                                                  bool enforce_2spine,
                                                  DynTreeMeta& out) noexcept {
    out = DynTreeMeta{};
    const int B = std::clamp(raw.B, 1, kMaxTreeNodes);
    out.B    = B;
    out.pos0 = raw.pos0;

    if (B == 1) {
        out.n_spines   = 1;
        out.par[0]     = -1;
        out.depth[0]   = 0;
        out.tok[0]     = raw.tok[0];
        out.score[0]   = 0.0f;
        out.gdn_src[0] = 0;
        out.gdn_dst[0] = -1;
        populate_dyntree_derived_tables(out);
        return;
    }

    int child_cnt[kMaxTreeNodes] = {};
    for (int u = 1; u < B; ++u) {
        const int p = raw.par[u];
        if (p >= 0 && p < B) ++child_cnt[p];
    }

    if (!enforce_2spine) {
        // Dense / non-GDN unrestricted tree: preserve topological order (par[u] < u).
        int leaf_count = 0;
        for (int u = 0; u < B; ++u) {
            out.par[u]     = raw.par[u];
            out.depth[u]   = raw.depth[u];
            out.tok[u]     = raw.tok[u];
            out.score[u]   = (u == 0) ? 0.0f : raw.score[u];
            out.gdn_src[u] = 0;
            out.gdn_dst[u] = (child_cnt[u] > 0) ? 0 : -1;
            if (child_cnt[u] == 0) ++leaf_count;
        }
        out.n_spines = std::max(1, leaf_count);
        populate_dyntree_derived_tables(out);
        return;
    }

    // 2-Spine Caterpillar Identification:
    // Collect all internal nodes (nodes with >= 1 child) and find the deepest path from root -> Spine 0,
    // plus at most one secondary internal path -> Spine 1.
    bool is_internal[kMaxTreeNodes] = {};
    for (int u = 0; u < B; ++u) is_internal[u] = (child_cnt[u] > 0);

    // Choose Spine 0 as the deepest internal chain (breaking ties by highest leaf depth, then lowest id).
    int deepest_s0 = 0;
    for (int u = 1; u < B; ++u) {
        if (is_internal[u]) {
            if (!is_internal[deepest_s0] || raw.depth[u] > raw.depth[deepest_s0]) {
                deepest_s0 = u;
            }
        }
    }
    // If only root 0 is internal (pure star of depth 1), pick highest-scoring child as s0[1] (leaf).
    int s0_nodes[kMaxTreeNodes] = {};
    int s0_len = 0;
    bool on_s0[kMaxTreeNodes] = {};
    if (deepest_s0 == 0) {
        s0_nodes[s0_len++] = 0;
        on_s0[0] = true;
    } else {
        int tmp[kMaxTreeNodes] = {};
        int k = 0;
        for (int cur = deepest_s0; cur >= 0; cur = raw.par[cur]) {
            tmp[k++] = cur;
        }
        for (int i = k - 1; i >= 0; --i) {
            s0_nodes[s0_len++] = tmp[i];
            on_s0[tmp[i]] = true;
        }
    }

    // Find optional Spine 1: deepest internal node NOT on Spine 0.
    int deepest_s1 = -1;
    for (int u = 1; u < B; ++u) {
        if (is_internal[u] && !on_s0[u]) {
            if (deepest_s1 < 0 || raw.depth[u] > raw.depth[deepest_s1]) {
                deepest_s1 = u;
            }
        }
    }
    int s1_nodes[kMaxTreeNodes] = {};
    int s1_len = 0;
    bool on_s1[kMaxTreeNodes] = {};
    int s1_fork_parent_old = -1;
    if (deepest_s1 >= 0) {
        int tmp[kMaxTreeNodes] = {};
        int k = 0;
        int cur = deepest_s1;
        while (cur >= 0 && !on_s0[cur]) {
            tmp[k++] = cur;
            cur = raw.par[cur];
        }
        s1_fork_parent_old = cur;  // guaranteed on Spine 0
        for (int i = k - 1; i >= 0; --i) {
            s1_nodes[s1_len++] = tmp[i];
            on_s1[tmp[i]] = true;
        }
    }

    int old_to_new[kMaxTreeNodes];
    for (int u = 0; u < kMaxTreeNodes; ++u) old_to_new[u] = -1;
    int emit_n = 0;

    auto emit_node = [&](int old_u, int8_t gsrc, int8_t gdst) {
        const int nu = emit_n++;
        old_to_new[old_u] = nu;
        out.par[nu]     = (old_u == 0) ? -1 : static_cast<int16_t>(old_to_new[raw.par[old_u]]);
        out.depth[nu]   = raw.depth[old_u];
        out.tok[nu]     = raw.tok[old_u];
        out.score[nu]   = (old_u == 0) ? 0.0f : raw.score[old_u];
        out.gdn_src[nu] = gsrc;
        out.gdn_dst[nu] = gdst;
    };

    // Phase 1: Emit Spine 0 step-by-step:
    //   s0[i] -> all leaf children of s0[i] -> s1[0] (if forking at s0[i]) -> s0[i+1]
    for (int i = 0; i < s0_len; ++i) {
        const int u = s0_nodes[i];
        const int8_t gdst = (child_cnt[u] > 0) ? 0 : -1;
        emit_node(u, 0, gdst);

        // Leaf children of s0[i] (not on s0 and not s1[0])
        for (int v = 1; v < B; ++v) {
            if (raw.par[v] == u && !on_s0[v] && !on_s1[v]) {
                emit_node(v, 0, -1);
            }
        }
        // If Spine 1 forks at u, emit s1[0] right now while sr[] holds u's state!
        if (s1_len > 0 && s1_fork_parent_old == u) {
            const int s1_head = s1_nodes[0];
            const int8_t s1_gdst = (child_cnt[s1_head] > 0) ? 1 : -1;
            emit_node(s1_head, 0, s1_gdst);
        }
    }

    // Phase 2: Emit Spine 1 step-by-step:
    //   leaves of s1[0] -> s1[1] -> leaves of s1[1] -> ...
    if (s1_len > 0) {
        for (int j = 0; j < s1_len; ++j) {
            const int u = s1_nodes[j];
            if (j > 0) {
                const int8_t gdst = (child_cnt[u] > 0) ? 1 : -1;
                emit_node(u, 1, gdst);
            }
            for (int v = 1; v < B; ++v) {
                if (raw.par[v] == u && !on_s1[v]) {
                    emit_node(v, 1, -1);
                }
            }
        }
    }

    out.B        = emit_n;
    out.n_spines = (s1_len > 0) ? 2 : 1;
    populate_dyntree_derived_tables(out);
}

// Formal verifier for DynTreeMeta invariants (topological order, anc_mask, anc_slot, blk_node,
// unique sibling tokens, monotone scores, and exact 2-spine GDN register/scratch state trace).
static inline bool validate_dyntree_meta_v045(const DynTreeMeta& meta,
                                              bool check_2spine_gdn = true,
                                              std::string* err = nullptr) {
    auto fail = [&](const std::string& msg) -> bool {
        if (err != nullptr) *err = msg;
        return false;
    };
    if (meta.B < 1 || meta.B > kMaxTreeNodes) return fail("B out of [1..32]");
    if (meta.max_depth < 0 || meta.max_depth > kMaxTreeDepth) return fail("max_depth out of [0..15]");
    if (meta.pos0 < 0) return fail("pos0 < 0");
    if (meta.par[0] != -1 || meta.depth[0] != 0 || meta.anc_mask[0] != 1u) {
        return fail("invalid root 0 metadata");
    }
    if (std::fabs(meta.score[0]) > 1e-5f) return fail("root score[0] != 0");

    int max_d = 0;
    const int blk0 = meta.pos0 >> 2;
    for (int u = 0; u < meta.B; ++u) {
        if (u > 0) {
            const int p = meta.par[u];
            if (p < 0 || p >= u) return fail("non-topological par[u] >= u");
            if (meta.depth[u] != meta.depth[p] + 1) return fail("depth[u] != depth[par] + 1");
            if (meta.depth[u] > kMaxTreeDepth) return fail("depth[u] > 15");
            const uint32_t exp_mask = meta.anc_mask[p] | (1u << static_cast<uint32_t>(u));
            if (meta.anc_mask[u] != exp_mask) return fail("anc_mask mismatch");
            if (meta.score[u] > meta.score[p] + 1e-5f) return fail("score not non-increasing");
            if (meta.depth[u] > max_d) max_d = meta.depth[u];
            for (int prev = 1; prev < u; ++prev) {
                if (meta.par[prev] == p && meta.tok[prev] == meta.tok[u]) {
                    return fail("duplicate child token under same parent");
                }
            }
        }

        // Verify anc_slot[u][0..15]
        int8_t exp_slot[16];
        for (int d = 0; d < 16; ++d) exp_slot[d] = -1;
        int8_t exp_blk[5];
        for (int o = 0; o < 5; ++o) exp_blk[o] = -1;
        for (int cur = u; cur >= 0; cur = meta.par[cur]) {
            const int d = meta.depth[cur];
            exp_slot[d] = static_cast<int8_t>(cur);
            const int abs_p = meta.pos0 + d;
            if ((abs_p & 3) == 3) {
                const int off = (abs_p >> 2) - blk0;
                if (off >= 0 && off < 5) exp_blk[off] = static_cast<int8_t>(cur);
            }
        }
        for (int d = 0; d < 16; ++d) {
            if (meta.anc_slot[u][d] != exp_slot[d]) return fail("anc_slot mismatch");
            if (exp_slot[d] >= 0 && (((meta.anc_mask[u] >> static_cast<uint32_t>(exp_slot[d])) & 1u) == 0u)) {
                return fail("anc_slot not in anc_mask");
            }
        }
        for (int o = 0; o < 5; ++o) {
            if (meta.blk_node[u][o] != exp_blk[o]) return fail("blk_node mismatch");
        }
    }

    if (max_d != meta.max_depth) return fail("max_depth field does not match max depth[u]");

    if (check_2spine_gdn) {
        if (meta.n_spines < 1 || meta.n_spines > 2) return fail("2-spine check: n_spines not in [1..2]");
        int s0_owner = -1;  // pre-tree committed state S_0
        int s1_owner = -2;  // uninitialized scratch spine1_ssm
        for (int u = 0; u < meta.B; ++u) {
            const int8_t src = meta.gdn_src[u];
            const int8_t dst = meta.gdn_dst[u];
            if (src != 0 && src != 1) return fail("gdn_src out of {0,1}");
            if (dst != -1 && dst != 0 && dst != 1) return fail("gdn_dst out of {-1,0,1}");
            const int cur_owner = (src == 0) ? s0_owner : s1_owner;
            if (cur_owner != meta.par[u]) {
                return fail("GDN 2-spine state machine mismatch: owner[gdn_src[u]] != par[u]");
            }
            if (dst == 0) s0_owner = u;
            else if (dst == 1) s1_owner = u;
        }
    }
    return true;
}

namespace detail {

// Computes tail-mass-retaining fork-calibrated sorted child candidates for a parent node
// (DForkTree §4.2 Eq. 4 & §5.5 + DDTree Prop. 3; guarantees edge_logp <= 0.0f).
static inline int score_sorted_children_v045(
    int depth_1based, int32_t parent_tok,
    const float* unary_row, const int32_t* cand_row, float lse_row, int n_cand,
    float lambda_sel, BilinearScoreFn bilinear_fn, void* bilinear_ctx,
    int32_t skip_tok,
    int32_t out_tok[kMaxTopK], float out_logp[kMaxTopK]) noexcept {
    const int K = std::clamp(n_cand, 0, kMaxTopK);
    if (K <= 0 || unary_row == nullptr || cand_row == nullptr) return 0;

    int32_t raw_tok[kMaxTopK];
    double  log_q[kMaxTopK];
    double  q_val[kMaxTopK];
    int     valid = 0;
    double  q_sum = 0.0;

    for (int j = 0; j < K; ++j) {
        const int32_t tid = cand_row[j];
        const float   u   = unary_row[j];
        if (tid < 0 || !std::isfinite(u) || !std::isfinite(lse_row)) continue;
        // Deduplicate token IDs inside row (keep first/highest)
        bool dup = false;
        for (int p = 0; p < valid; ++p) {
            if (raw_tok[p] == tid) { dup = true; break; }
        }
        if (dup) continue;
        const double lq = std::min(0.0, static_cast<double>(u) - static_cast<double>(lse_row));
        const double qv = std::exp(lq);
        raw_tok[valid] = tid;
        log_q[valid]   = lq;
        q_val[valid]   = qv;
        q_sum += qv;
        ++valid;
    }
    if (valid == 0) return 0;

    double edge_lp[kMaxTopK];
    if (bilinear_fn != nullptr && lambda_sel > 0.0f && q_sum > 1e-12) {
        float delta[kMaxTopK] = {};
        bilinear_fn(depth_1based, parent_tok, raw_tok, valid, delta, bilinear_ctx);

        // Centered log-expectation Z_delta = log(sum (q_j / Q_topK) * exp(delta_j))
        double max_d = -std::numeric_limits<double>::infinity();
        for (int j = 0; j < valid; ++j) {
            const double dj = std::isfinite(delta[j]) ? static_cast<double>(delta[j]) : 0.0;
            if (dj > max_d) max_d = dj;
        }
        double z_acc = 0.0;
        for (int j = 0; j < valid; ++j) {
            const double dj = std::isfinite(delta[j]) ? static_cast<double>(delta[j]) : 0.0;
            z_acc += (q_val[j] / q_sum) * std::exp(dj - max_d);
        }
        const double z_delta = max_d + std::log(std::max(1e-300, z_acc));

        double b_val[kMaxTopK];
        double max_b = 0.0;  // tail mass rho has neutral evidence b = 0
        for (int j = 0; j < valid; ++j) {
            const double dj = std::isfinite(delta[j]) ? static_cast<double>(delta[j]) : 0.0;
            b_val[j] = static_cast<double>(lambda_sel) * (dj - z_delta);
            if (b_val[j] > max_b) max_b = b_val[j];
        }
        const double rho = std::max(0.0, 1.0 - q_sum);
        double denom_shifted = rho * std::exp(-max_b);
        for (int j = 0; j < valid; ++j) {
            denom_shifted += q_val[j] * std::exp(b_val[j] - max_b);
        }
        const double log_denom = max_b + std::log(std::max(1e-300, denom_shifted));
        for (int j = 0; j < valid; ++j) {
            edge_lp[j] = std::min(0.0, log_q[j] + b_val[j] - log_denom);
        }
    } else {
        for (int j = 0; j < valid; ++j) {
            edge_lp[j] = log_q[j];
        }
    }

    // Filter out skip_tok (e.g. already-grafted SAM child) and sort descending by edge_lp,
    // breaking exact ties deterministically by smaller token ID.
    int m = 0;
    for (int j = 0; j < valid; ++j) {
        if (skip_tok >= 0 && raw_tok[j] == skip_tok) continue;
        out_tok[m]  = raw_tok[j];
        out_logp[m] = static_cast<float>(edge_lp[j]);
        ++m;
    }
    for (int a = 0; a < m; ++a) {
        int best = a;
        for (int b = a + 1; b < m; ++b) {
            if (out_logp[b] > out_logp[best] ||
                (out_logp[b] == out_logp[best] && out_tok[b] < out_tok[best])) {
                best = b;
            }
        }
        if (best != a) {
            std::swap(out_tok[a], out_tok[best]);
            std::swap(out_logp[a], out_logp[best]);
        }
    }
    return m;
}

using AdmitFn = bool (*)(float sigma, int cur_B, int depth, void* ctx);

// Lightweight, zero-allocation stack-allocated self-contained DDTree builder fallback
// (used standalone in wt-v045-t3 or when df2_ddtree_v045.hpp is not linked).
static inline void build_ddtree_standalone_v045(
    int32_t anchor_tok, int32_t pos0, int budget, int max_depth, int max_spines,
    bool allow_forks,
    const float* unary_top16, const int32_t* cand_top16, const float* lse_rows,
    int n_cand_per_row, float lambda_sel,
    BilinearScoreFn bilinear_fn, void* bilinear_ctx,
    const int32_t* sam_toks, int sam_n, int sam_mlen,
    AdmitFn admit_fn, void* admit_ctx,
    DynTreeMeta& out_meta) noexcept {
    const int eff_B = std::clamp(budget, 1, kMaxTreeNodes);
    const int eff_L = std::clamp(max_depth, 0, kMaxTreeDepth);
    const int eff_S = std::clamp(max_spines, 1, kMaxTreeNodes);
    const bool enforce_2spine = (eff_S <= 2);

    DynTreeMeta raw{};
    raw.B        = 1;
    raw.pos0     = pos0;
    raw.par[0]   = -1;
    raw.depth[0] = 0;
    raw.tok[0]   = anchor_tok;
    raw.score[0] = 0.0f;

    if (eff_B == 1 || eff_L == 0) {
        canonicalize_dyntree_meta_v045(raw, enforce_2spine, out_meta);
        return;
    }

    // Pure linear chain mode (kRaggedChain: max_spines == 1, allow_forks == false)
    if (!allow_forks || eff_S == 1) {
        const bool use_sam = (sam_toks != nullptr && sam_n >= 3 && sam_mlen >= 6);
        const double sam_p0 = (sam_mlen >= 8) ? 0.97 : 0.92;
        const double sam_qc = (sam_mlen >= 8) ? 0.97 : 0.94;
        const int max_steps = std::min(eff_L, eff_B - 1);

        for (int d = 1; d <= max_steps; ++d) {
            int32_t next_tok = -1;
            float   next_sig = -1e30f;
            if (use_sam && d <= sam_n) {
                next_tok = sam_toks[d - 1];
                const double edge = std::log((d == 1) ? sam_p0 : sam_qc);
                next_sig = raw.score[d - 1] + static_cast<float>(edge);
            } else {
                int32_t ctok[kMaxTopK];
                float   clp[kMaxTopK];
                const int m = score_sorted_children_v045(
                    d, raw.tok[d - 1],
                    unary_top16 + static_cast<size_t>(d - 1) * kMaxTopK,
                    cand_top16  + static_cast<size_t>(d - 1) * kMaxTopK,
                    lse_rows[d - 1], n_cand_per_row,
                    lambda_sel, bilinear_fn, bilinear_ctx, -1, ctok, clp);
                if (m <= 0) break;
                next_tok = ctok[0];
                next_sig = raw.score[d - 1] + clp[0];
            }
            if (admit_fn != nullptr && !admit_fn(next_sig, raw.B, d, admit_ctx)) {
                break;
            }
            const int u = raw.B++;
            raw.par[u]   = static_cast<int16_t>(u - 1);
            raw.depth[u] = static_cast<int16_t>(d);
            raw.tok[u]   = next_tok;
            raw.score[u] = next_sig;
        }
        canonicalize_dyntree_meta_v045(raw, /*enforce_2spine=*/true, out_meta);
        return;
    }

    // Best-first O(B log B) 64-entry stack binary max-heap (0 heap allocations!)
    struct HeapItem {
        float   sigma;
        int16_t par;
        int16_t depth;
        int8_t  rank;
        int32_t tok;
    };
    auto item_better = [](const HeapItem& a, const HeapItem& b) noexcept -> bool {
        if (a.sigma != b.sigma) return a.sigma > b.sigma;
        if (a.depth != b.depth) return a.depth < b.depth;
        if (a.par   != b.par)   return a.par   < b.par;
        if (a.rank  != b.rank)  return a.rank  < b.rank;
        return a.tok < b.tok;
    };

    HeapItem heap[kHeapCap];
    int heap_sz = 0;

    auto heap_push = [&](const HeapItem& it) noexcept {
        if (heap_sz < kHeapCap) {
            int pos = heap_sz++;
            heap[pos] = it;
            while (pos > 0) {
                const int p = (pos - 1) >> 1;
                if (!item_better(heap[pos], heap[p])) break;
                std::swap(heap[pos], heap[p]);
                pos = p;
            }
        } else {
            // Replace worst leaf if new item is strictly better
            int worst = kHeapCap >> 1;
            for (int k = worst + 1; k < kHeapCap; ++k) {
                if (item_better(heap[worst], heap[k])) worst = k;
            }
            if (item_better(it, heap[worst])) {
                heap[worst] = it;
                int pos = worst;
                while (pos > 0) {
                    const int p = (pos - 1) >> 1;
                    if (!item_better(heap[pos], heap[p])) break;
                    std::swap(heap[pos], heap[p]);
                    pos = p;
                }
            }
        }
    };

    auto heap_pop = [&]() noexcept -> HeapItem {
        const HeapItem top = heap[0];
        heap[0] = heap[--heap_sz];
        int pos = 0;
        for (;;) {
            const int l = (pos << 1) + 1;
            const int r = l + 1;
            int best = pos;
            if (l < heap_sz && item_better(heap[l], heap[best])) best = l;
            if (r < heap_sz && item_better(heap[r], heap[best])) best = r;
            if (best == pos) break;
            std::swap(heap[pos], heap[best]);
            pos = best;
        }
        return top;
    };

    int32_t ch_tok[kMaxTreeNodes][kMaxTopK]  = {};
    float   ch_logp[kMaxTreeNodes][kMaxTopK] = {};
    int8_t  ch_cnt[kMaxTreeNodes]            = {};

    // 2-spine lazy caterpillar tracking (used when eff_S <= 2)
    int8_t spine_id[kMaxTreeNodes];
    for (int u = 0; u < kMaxTreeNodes; ++u) spine_id[u] = -1;
    spine_id[0] = 0;
    int spine_tip[2] = {0, -1};
    int cur_spines   = 1;

    auto expand_node = [&](int u, int32_t skip_tok) noexcept {
        const int next_d = raw.depth[u] + 1;
        if (next_d > eff_L) return;
        const int m = score_sorted_children_v045(
            next_d, raw.tok[u],
            unary_top16 + static_cast<size_t>(next_d - 1) * kMaxTopK,
            cand_top16  + static_cast<size_t>(next_d - 1) * kMaxTopK,
            lse_rows[next_d - 1], n_cand_per_row,
            lambda_sel, bilinear_fn, bilinear_ctx, skip_tok,
            ch_tok[u], ch_logp[u]);
        ch_cnt[u] = static_cast<int8_t>(m);
        if (m > 0) {
            HeapItem hi{};
            hi.sigma = raw.score[u] + ch_logp[u][0];
            hi.par   = static_cast<int16_t>(u);
            hi.depth = static_cast<int16_t>(next_d);
            hi.rank  = 0;
            hi.tok   = ch_tok[u][0];
            heap_push(hi);
        }
    };

    // Optional SAM prefix grafting (mlen >= 6, sam_n >= 3): place SAM tokens along Spine 0,
    // then expand DDTree forks in remaining slack lanes of the verify tile!
    int grafted = 0;
    if (sam_toks != nullptr && sam_n >= 3 && sam_mlen >= 6) {
        const int max_graft = std::min({sam_n, eff_L, eff_B - 1});
        const double sam_p0 = (sam_mlen >= 8) ? 0.97 : 0.92;
        const double sam_qc = (sam_mlen >= 8) ? 0.97 : 0.94;
        for (int d = 1; d <= max_graft; ++d) {
            const float sig = raw.score[d - 1] +
                              static_cast<float>(std::log((d == 1) ? sam_p0 : sam_qc));
            if (admit_fn != nullptr && !admit_fn(sig, raw.B, d, admit_ctx)) break;
            const int u = raw.B++;
            raw.par[u]   = static_cast<int16_t>(u - 1);
            raw.depth[u] = static_cast<int16_t>(d);
            raw.tok[u]   = sam_toks[d - 1];
            raw.score[u] = sig;
            spine_id[u]  = 0;
            spine_tip[0] = u;
            ++grafted;
        }
        // Push fork alternatives off each grafted spine node (excluding its SAM child) + tip
        for (int u = 0; u < grafted; ++u) {
            expand_node(u, raw.tok[u + 1]);
        }
        expand_node(grafted, -1);
    } else {
        expand_node(0, -1);
    }

    while (raw.B < eff_B && heap_sz > 0) {
        const HeapItem it = heap_pop();
        const int p = it.par;

        // Enforce 2-spine caterpillar constraint lazily on pop
        if (enforce_2spine) {
            if (spine_id[p] == -1 && cur_spines >= eff_S) {
                continue;  // parent p is leaf-only once Spine 1 is already claimed
            }
        }

        if (admit_fn != nullptr && !admit_fn(it.sigma, raw.B, it.depth, admit_ctx)) {
            continue;
        }

        const int u = raw.B++;
        raw.par[u]   = static_cast<int16_t>(p);
        raw.depth[u] = it.depth;
        raw.tok[u]   = it.tok;
        raw.score[u] = it.sigma;

        if (enforce_2spine) {
            if (p == spine_tip[0]) {
                spine_id[u]  = 0;
                spine_tip[0] = u;
            } else if (cur_spines >= 2 && p == spine_tip[1]) {
                spine_id[u]  = 1;
                spine_tip[1] = u;
            } else if (spine_id[p] == -1 && cur_spines < eff_S) {
                // Lazily claim Spine 1 for the highest-scoring grandchild branch off Spine 0!
                spine_id[p]  = 1;
                spine_id[u]  = 1;
                spine_tip[1] = u;
                cur_spines   = 2;
            } else {
                spine_id[u]  = -1;
            }
        }

        // Push next sibling under parent p
        const int next_r = static_cast<int>(it.rank) + 1;
        if (next_r < static_cast<int>(ch_cnt[p])) {
            HeapItem sib{};
            sib.sigma = raw.score[p] + ch_logp[p][next_r];
            sib.par   = static_cast<int16_t>(p);
            sib.depth = it.depth;
            sib.rank  = static_cast<int8_t>(next_r);
            sib.tok   = ch_tok[p][next_r];
            heap_push(sib);
        }

        // Expand children of u if allowed by depth & spine ceiling
        const bool can_expand = (it.depth < eff_L) &&
                                (!enforce_2spine ||
                                 spine_id[u] >= 0 ||
                                 (spine_id[u] == -1 && cur_spines < eff_S && spine_id[p] == 0));
        if (can_expand) {
            expand_node(u, -1);
        }
    }

    canonicalize_dyntree_meta_v045(raw, enforce_2spine, out_meta);
}

#if defined(GX_V045_DDTREE_BUILDER_DEFINED)
// Dependent C++20 requires-guarded adapter so df2_ddtree_v045.hpp delegation activates
// cleanly whenever its build_ddtree_host signature matches, with zero-breakage fallback.
template <typename MetaT>
static inline void dispatch_ddtree_builder_v045(
    const SlotTreeCtx& ctx, int eff_budget, int eff_depth, int eff_spines, bool allow_forks,
    AdmitFn admit_fn, void* admit_ctx, MetaT& out_meta) noexcept {
    if constexpr (requires(MetaT& m) {
        build_ddtree_host(
            ctx.anchor_tok, ctx.pos_anchor, eff_budget, eff_depth, eff_spines,
            ctx.unary_top16, ctx.cand_top16, ctx.lse_rows,
            ctx.n_cand_per_row, ctx.lambda_sel,
            ctx.bilinear_fn, ctx.bilinear_ctx,
            ctx.sam_toks, ctx.sam_n, ctx.sam_mlen,
            admit_fn, admit_ctx, m);
    }) {
        if (allow_forks && eff_spines > 1) {
            build_ddtree_host(
                ctx.anchor_tok, ctx.pos_anchor, eff_budget, eff_depth, eff_spines,
                ctx.unary_top16, ctx.cand_top16, ctx.lse_rows,
                ctx.n_cand_per_row, ctx.lambda_sel,
                ctx.bilinear_fn, ctx.bilinear_ctx,
                ctx.sam_toks, ctx.sam_n, ctx.sam_mlen,
                admit_fn, admit_ctx, out_meta);
            return;
        }
    }
    build_ddtree_standalone_v045(
        ctx.anchor_tok, ctx.pos_anchor, eff_budget, eff_depth, eff_spines, allow_forks,
        ctx.unary_top16, ctx.cand_top16, ctx.lse_rows,
        ctx.n_cand_per_row, ctx.lambda_sel,
        ctx.bilinear_fn, ctx.bilinear_ctx,
        ctx.sam_toks, ctx.sam_n, ctx.sam_mlen,
        admit_fn, admit_ctx, out_meta);
}
#endif

}  // namespace detail

// Forward-compatible v0.5.0 Track S3 slot builder:
//   - n_dec == 1: kFullDDTree (B = min(B_slot_budget, gov->max_budget), max_spines = tier.max_spines)
//   - n_dec == 2: kMiniDDTree (B <= 8, max_spines <= 2 -> 2x8 fits 1 BN=16 WMMA tile)
//   - n_dec >= 3: kRaggedChain (ForeSpark 1-spine linear chain, par[u]=u-1, exact anc_mask)
static inline void build_ddtree_for_slot(const SlotTreeCtx& slot_ctx,
                                         int B_slot_budget,
                                         DynTreeMetaSlice& out,
                                         const ColdTierGovernor* gov = nullptr) noexcept {
    out = DynTreeMetaSlice{};
    out.slot_id      = slot_ctx.slot_id;
    out.batch_offset = slot_ctx.batch_offset;

    const TreeTierProfile& tp = (gov != nullptr) ? gov->tier : slot_ctx.tier;
    const int eff_depth = std::clamp(slot_ctx.max_depth, 0, kMaxTreeDepth);
    const SlotSpecMode mode = select_slot_spec_mode(
        slot_ctx.n_active_decode_slots, B_slot_budget, eff_depth, slot_ctx.allow_spec);
    out.mode = mode;

    if (mode == SlotSpecMode::kDisabled) {
        DynTreeMeta root_only{};
        root_only.B      = 1;
        root_only.pos0   = slot_ctx.pos_anchor;
        root_only.tok[0] = slot_ctx.anchor_tok;
        canonicalize_dyntree_meta_v045(root_only, /*enforce_2spine=*/true, out.meta);
        out.B_out = out.meta.B;
        return;
    }

    int eff_budget = std::clamp(B_slot_budget, 1, kMaxTreeNodes);
    int eff_spines = std::clamp(tp.max_spines, 1, kMaxTreeNodes);
    bool allow_forks = true;

    if (mode == SlotSpecMode::kFullDDTree) {
        if (gov != nullptr) {
            if (slot_ctx.tree_budget_override >= 2 && gov->is_pure_vram()) {
                eff_budget = std::min(eff_budget,
                                      std::min(slot_ctx.tree_budget_override, tp.max_budget));
            } else {
                eff_budget = std::min(eff_budget, gov->max_budget);
                if (slot_ctx.tree_budget_override >= 2) {
                    eff_budget = std::min(eff_budget, slot_ctx.tree_budget_override);
                }
            }
        } else {
            eff_budget = std::min(eff_budget, tp.max_budget);
            if (slot_ctx.tree_budget_override >= 2) {
                eff_budget = std::min(eff_budget, slot_ctx.tree_budget_override);
            }
        }
        eff_spines = std::clamp(tp.max_spines, 1, kMaxTreeNodes);
    } else if (mode == SlotSpecMode::kMiniDDTree) {
        // 2 x 8 mini-trees packing cleanly into 1 BN=16 WMMA tile
        eff_budget = std::min(eff_budget, 8);
        if (slot_ctx.tree_budget_override >= 2) {
            eff_budget = std::min(eff_budget, slot_ctx.tree_budget_override);
        }
        if (gov != nullptr) {
            eff_budget = std::min(eff_budget, gov->max_budget);
        } else {
            eff_budget = std::min(eff_budget, tp.max_budget);
        }
        eff_spines = std::min(eff_spines, 2);
    } else {
        // kRaggedChain (n_active_decode_slots >= 3): pure 1-spine ForeSpark linear chain
        eff_budget = std::min(eff_budget, eff_depth + 1);
        if (slot_ctx.tree_budget_override >= 2) {
            eff_budget = std::min(eff_budget, slot_ctx.tree_budget_override);
        }
        if (gov != nullptr) {
            eff_budget = std::min(eff_budget, gov->max_budget);
        } else {
            eff_budget = std::min(eff_budget, tp.max_budget);
        }
        eff_spines  = 1;
        allow_forks = false;
    }

    ColdAdmitSession admit_sess{};
    detail::AdmitFn admit_fn  = nullptr;
    void*           admit_ctx = nullptr;
    if (gov != nullptr) {
        admit_sess.reset(gov, eff_budget);
        admit_fn  = &ColdAdmitSession::callback;
        admit_ctx = &admit_sess;
    }

#if defined(GX_V045_DDTREE_BUILDER_DEFINED)
    detail::dispatch_ddtree_builder_v045(
        slot_ctx, eff_budget, eff_depth, eff_spines, allow_forks,
        admit_fn, admit_ctx, out.meta);
#else
    detail::build_ddtree_standalone_v045(
        slot_ctx.anchor_tok, slot_ctx.pos_anchor, eff_budget, eff_depth, eff_spines, allow_forks,
        slot_ctx.unary_top16, slot_ctx.cand_top16, slot_ctx.lse_rows,
        slot_ctx.n_cand_per_row, slot_ctx.lambda_sel,
        slot_ctx.bilinear_fn, slot_ctx.bilinear_ctx,
        slot_ctx.sam_toks, slot_ctx.sam_n, slot_ctx.sam_mlen,
        admit_fn, admit_ctx, out.meta);
#endif

    out.B_out = out.meta.B;
}

// Multi-slot contiguous ragged slice packer (assigns non-overlapping batch_offset strictly
// <= total_tile_cap so 2 x 8 mini-trees pack into 0..7 + 8..15 == 16 and ForeSpark chains pack tightly).
static inline int pack_ddtree_slices(const SlotTreeCtx* slot_ctxs,
                                     const int* slot_budgets,
                                     int n_slots,
                                     int total_tile_cap,
                                     DynTreeMetaSlice* out_slices,
                                     const ColdTierGovernor* gov = nullptr) noexcept {
    if (slot_ctxs == nullptr || out_slices == nullptr || n_slots <= 0) return 0;
    const int cap = std::clamp(total_tile_cap, n_slots, kMaxTreeNodes);
    int offset = 0;

    for (int s = 0; s < n_slots; ++s) {
        const int rem_slots_after = n_slots - 1 - s;
        const int max_for_this = std::max(1, cap - offset - rem_slots_after);
        const int req_budget = (slot_budgets != nullptr) ? slot_budgets[s] : max_for_this;
        const int eff_slot_b = std::min(std::max(1, req_budget), max_for_this);

        build_ddtree_for_slot(slot_ctxs[s], eff_slot_b, out_slices[s], gov);
        out_slices[s].batch_offset = offset;
        offset += out_slices[s].B_out;
    }
    return offset;
}

}  // namespace v045
}  // namespace gx
