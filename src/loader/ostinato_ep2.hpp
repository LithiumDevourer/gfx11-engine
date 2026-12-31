// plans/ostinato_ep2.hpp — §45.1 Ostinato global cross-layer hotness pool + Balanced 2-Way Max-Cut EP2.
//
// Self-contained host-only header (no HIP device code):
//   1. Calibration capture (`CalStats`, file magic "ECL1") recording per-layer expert touch counts
//      `hits[48][512]` and symmetric top-10 co-activation counts `coact[48][512][512]`.
//   2. Balanced 2-way Max-Cut EP2 solver (`solve_ep2_maxcut`): per-layer 256/256 partition via
//      hit-ordered greedy init + Kernighan-Lin 2-swap local search maximizing cross-card co-activation
//      cut weight (= minimizing sum_t (n0(t) - n1(t))^2 -> lowering busier-card E[max(n0, n1)]).
//      Produces `ex_map[L][512]` where `ex_map[L][e] = (local_slot << 1) | owner_rank` (bijection).
//   3. Ostinato global cross-layer VRAM pool allocator (`solve_ostinato_pool`): ranks all 48x256
//      local experts per card globally by `hits / stride_bytes` to compute optimal variable
//      `nres_l[L]` and `vram_off[L]` / `host_off[L]` with hot-first initial VRAM residency.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>
#include "common/model_spec.hpp"
#include "loader/nv1_spill_planner.hpp"

namespace gx {
namespace ost {

static constexpr uint32_t kCalMagic   = 0x314C4345u;  // "ECL1"
static constexpr uint32_t kStrpMagic  = 0x50525453u;  // "STRP" (Stage 3C offline expert-ranking profile)
static constexpr uint32_t kCalFpMagic = 0x31305046u;  // "FP01" (optional backwards-compatible GGUF fingerprint footer)
static constexpr uint32_t kCalVersion = 1u;
static constexpr int      kMaxLayers  = gx::ActiveSpec::kIsMoe ? gx::ActiveSpec::kLayers : 1;
static constexpr int      kNExperts   = gx::ActiveSpec::kNExperts;
static constexpr int      kLocExp     = gx::ActiveSpec::kLocExp;
static constexpr int      kTopK       = gx::ActiveSpec::kTopK;

struct CalFpFooter {
    uint32_t magic;         // kCalFpMagic ("FP01")
    uint32_t version;       // 1
    uint64_t gguf_fp;       // 64-bit FNV-1a fingerprint over TP-independent model/quant/shard metadata
    uint64_t shard0_bytes;  // exact byte size of primary GGUF shard 0 (0 if unavailable)
    uint32_t spec_nlayers;  // nlayers recorded
    uint32_t spec_nexperts; // kNExperts recorded
};
static_assert(sizeof(CalFpFooter) == 32, "CalFpFooter must be 32 bytes");

enum class CalFpStatus {
    kMatch = 0,
    kMismatch = 1,
    kLegacyMissing = 2,
};

static inline uint64_t cal_fnv1a_init() { return 14695981039346656037ULL; }

static inline uint64_t cal_fnv1a_bytes(uint64_t h, const void* data, size_t n) {
    const uint8_t* p = (const uint8_t*)data;
    for (size_t i = 0; i < n; ++i) {
        h ^= (uint64_t)p[i];
        h *= 1099511628211ULL;
    }
    return h;
}

static inline uint64_t cal_fnv1a_u64(uint64_t h, uint64_t v) {
    uint8_t b[8];
    for (int i = 0; i < 8; ++i) b[i] = (uint8_t)((v >> (8 * i)) & 0xFFu);
    return cal_fnv1a_bytes(h, b, 8);
}

// C17: Backwards-compatible multi-family "FP01" GGUF fingerprint header seed.
//   - Qwen4 (`kFamily == ModelFamily::kQwen4`, all 4 Qfn/35B TP1/TP2 specs): preserves the EXACT
//     legacy v0.3.x..v0.5.5 hash stream ("GXCALFP1" + kLayers..nlayers) so 100% of existing rig
//     `.cal` files (`35b_udq4kxl_corpus.cal`, `35b_q8_corpus.cal`, QFN `.cal`) match bit-for-bit!
//   - Non-Qwen4 families (`Hy41Flash`, `NemoChonk95B`, `Glm53Flash`, `DeepSeekV41Flash`, etc.):
//     uses domain tag `"GXCALFP2"` and folds `(uint32_t)Spec::kFamily`, `Spec::kMoeInputDim`,
//     and `Spec::kMoeLayers` (still 100% TP-independent!) so 512-expert `.cal` files across
//     QFN (`2560`), Hy4.1 (`1536`), and NemoChonk (`768`) can NEVER cross-validate or collide.
template <typename Spec = gx::ActiveSpec>
static inline uint64_t cal_fnv1a_spec_header(int nlayers) {
    uint64_t h = cal_fnv1a_init();
    if constexpr (Spec::kFamily == gx::ModelFamily::kQwen4) {
        h = cal_fnv1a_bytes(h, "GXCALFP1", 8);
    } else {
        h = cal_fnv1a_bytes(h, "GXCALFP2", 8);
        h = cal_fnv1a_u64(h, (uint64_t)static_cast<uint32_t>(Spec::kFamily));
        h = cal_fnv1a_u64(h, (uint64_t)Spec::kMoeInputDim);
        h = cal_fnv1a_u64(h, (uint64_t)Spec::kMoeLayers);
    }
    h = cal_fnv1a_u64(h, (uint64_t)Spec::kLayers);
    h = cal_fnv1a_u64(h, (uint64_t)Spec::kEmbd);
    h = cal_fnv1a_u64(h, (uint64_t)Spec::kFfn);
    h = cal_fnv1a_u64(h, (uint64_t)Spec::kNExperts);
    h = cal_fnv1a_u64(h, (uint64_t)Spec::kTopK);
    h = cal_fnv1a_u64(h, (uint64_t)Spec::kVocab);
    h = cal_fnv1a_u64(h, (uint64_t)nlayers);
    return h;
}

struct CalStats {
    int nlayers = kMaxLayers;
    int tokens_layer = -1;
    uint64_t tokens = 0;
    std::vector<uint64_t> hits;   // [nlayers * kNExperts]
    std::vector<uint32_t> coact;  // [nlayers * kNExperts * kNExperts]
    bool has_gguf_fp = false;
    uint64_t gguf_fp = 0ull;
    uint64_t shard0_bytes = 0ull;

    void init(int nl = kMaxLayers) {
        nlayers = nl;
        tokens_layer = -1;
        tokens = 0;
        hits.assign((size_t)nlayers * kNExperts, 0ull);
        coact.assign((size_t)nlayers * kNExperts * kNExperts, 0u);
        has_gguf_fp = false;
        gguf_fp = 0ull;
        shard0_bytes = 0ull;
    }

    bool valid() const {
        return nlayers > 0 && nlayers <= kMaxLayers &&
               hits.size() == (size_t)nlayers * kNExperts &&
               (coact.empty() || coact.size() == (size_t)nlayers * kNExperts * kNExperts);
    }

    bool has_coact() const {
        return nlayers > 0 && coact.size() == (size_t)nlayers * kNExperts * kNExperts;
    }

    // Record `nt` tokens of top-10 global expert IDs (`ids[t*10 + k]`) for layer `L`.
    void record_layer_batch(int L, const int* ids, int nt) {
        if (L < 0 || L >= nlayers || nt <= 0 || !ids) return;
        uint64_t* hl = hits.data() + (size_t)L * kNExperts;
        uint32_t* cl = coact.data() + (size_t)L * kNExperts * kNExperts;
        for (int t = 0; t < nt; ++t) {
            const int* row = ids + (size_t)t * kTopK;
            for (int i = 0; i < kTopK; ++i) {
                const int a = row[i];
                if ((unsigned)a >= (unsigned)kNExperts) continue;
                hl[a] += 1ull;
                uint32_t* ca = cl + (size_t)a * kNExperts;
                for (int j = i + 1; j < kTopK; ++j) {
                    const int b = row[j];
                    if ((unsigned)b >= (unsigned)kNExperts || b == a) continue;
                    ca[b] += 1u;
                    cl[(size_t)b * kNExperts + a] += 1u;
                }
            }
        }
        if (tokens_layer < 0) tokens_layer = L;
        if (L == tokens_layer) tokens += (uint64_t)nt;
    }

    bool save(const std::string& path) const {
        if (!valid()) return false;
        FILE* f = std::fopen(path.c_str(), "wb");
        if (!f) return false;
        uint32_t hdr[4] = {kCalMagic, kCalVersion, (uint32_t)nlayers, (uint32_t)kNExperts};
        const size_t n_co = (size_t)nlayers * kNExperts * kNExperts;
        bool ok = (std::fwrite(hdr, sizeof(uint32_t), 4, f) == 4) &&
                  (std::fwrite(&tokens, sizeof(uint64_t), 1, f) == 1) &&
                  (std::fwrite(hits.data(), sizeof(uint64_t), hits.size(), f) == hits.size());
        if (ok) {
            if (coact.size() == n_co) {
                ok = (std::fwrite(coact.data(), sizeof(uint32_t), n_co, f) == n_co);
            } else {
                // Zero-fill coact section when saving a hits-only/post-release/STRP profile as ECL1.
                std::vector<uint32_t> z((size_t)kNExperts * kNExperts, 0u);
                for (int L = 0; L < nlayers && ok; ++L)
                    ok = (std::fwrite(z.data(), sizeof(uint32_t), z.size(), f) == z.size());
            }
        }
        if (ok && has_gguf_fp) {
            CalFpFooter ft{};
            ft.magic = kCalFpMagic;
            ft.version = 1u;
            ft.gguf_fp = gguf_fp;
            ft.shard0_bytes = shard0_bytes;
            ft.spec_nlayers = (uint32_t)nlayers;
            ft.spec_nexperts = (uint32_t)kNExperts;
            ok = (std::fwrite(&ft, sizeof(CalFpFooter), 1, f) == 1);
        }
        std::fclose(f);
        return ok;
    }

    // Stage 3C: Auto-detect ECL1 (.cal) and STRP (ranked (layer, expert) offline profile) formats.
    bool load(const std::string& path, bool* is_strp_out = nullptr) {
        if (is_strp_out) *is_strp_out = false;
        FILE* f = std::fopen(path.c_str(), "rb");
        if (!f) return false;
        uint32_t magic = 0;
        if (std::fread(&magic, sizeof(uint32_t), 1, f) != 1) {
            std::fclose(f);
            return false;
        }
        if (magic == kCalMagic) {
            uint32_t hdr[3] = {0, 0, 0};
            uint64_t tok = 0;
            if (std::fread(hdr, sizeof(uint32_t), 3, f) != 3 ||
                std::fread(&tok, sizeof(uint64_t), 1, f) != 1 ||
                hdr[0] != kCalVersion ||
                hdr[1] == 0 || hdr[1] > (uint32_t)kMaxLayers ||
                hdr[2] != (uint32_t)kNExperts) {
                std::fclose(f);
                return false;
            }
            init((int)hdr[1]);
            tokens = tok;
            const bool ok =
                (std::fread(hits.data(), sizeof(uint64_t), hits.size(), f) == hits.size()) &&
                (std::fread(coact.data(), sizeof(uint32_t), coact.size(), f) == coact.size());
            if (ok) {
                CalFpFooter ft{};
                if (std::fread(&ft, sizeof(CalFpFooter), 1, f) == 1 &&
                    ft.magic == kCalFpMagic && ft.version == 1u &&
                    ft.spec_nlayers == (uint32_t)nlayers &&
                    ft.spec_nexperts == (uint32_t)kNExperts) {
                    has_gguf_fp = true;
                    gguf_fp = ft.gguf_fp;
                    shard0_bytes = ft.shard0_bytes;
                }
            }
            std::fclose(f);
            return ok;
        }
        if (magic == kStrpMagic) {
            uint32_t shdr[5] = {0, 0, 0, 0, 0};  // ver, nl, ne, want, n_ranked
            if (std::fread(shdr, sizeof(uint32_t), 5, f) != 5 ||
                shdr[0] != 1u ||
                shdr[1] == 0 || shdr[1] > (uint32_t)kMaxLayers ||
                shdr[2] != (uint32_t)kNExperts ||
                shdr[4] == 0 || shdr[4] > (uint32_t)shdr[1] * (uint32_t)kNExperts * 4u) {
                std::fclose(f);
                return false;
            }
            const int nl = (int)shdr[1];
            const uint32_t n_ranked = shdr[4];
            std::vector<uint16_t> pairs((size_t)n_ranked * 2u);
            if (std::fread(pairs.data(), sizeof(uint16_t), pairs.size(), f) != pairs.size()) {
                std::fclose(f);
                return false;
            }
            CalFpFooter ft{};
            const bool got_ft = (std::fread(&ft, sizeof(CalFpFooter), 1, f) == 1 &&
                                 ft.magic == kCalFpMagic && ft.version == 1u &&
                                 ft.spec_nlayers == (uint32_t)nl &&
                                 ft.spec_nexperts == (uint32_t)kNExperts);
            std::fclose(f);
            nlayers = nl;
            tokens = (uint64_t)n_ranked;
            has_gguf_fp = got_ft;
            gguf_fp = got_ft ? ft.gguf_fp : 0ull;
            shard0_bytes = got_ft ? ft.shard0_bytes : 0ull;
            hits.assign((size_t)nl * kNExperts, 0ull);
            coact.clear();
            coact.shrink_to_fit();
            for (uint32_t rk = 0; rk < n_ranked; ++rk) {
                const uint16_t L = pairs[(size_t)rk * 2u];
                const uint16_t e = pairs[(size_t)rk * 2u + 1u];
                if ((int)L < nl && (int)e < kNExperts) {
                    uint64_t& dst = hits[(size_t)L * kNExperts + (size_t)e];
                    if (dst == 0ull) dst = (uint64_t)(n_ranked - rk);
                }
            }
            if (is_strp_out) *is_strp_out = true;
            return true;
        }
        std::fclose(f);
        return false;
    }

    // Stage 3C: Blend another CalStats (ECL1 or STRP) into this profile, normalizing total hit mass
    // so STRP rank-weights and ECL1 hit counts combine cleanly under `weight` (default 1.0).
    bool merge_from(const CalStats& other, double weight = 1.0) {
        if (!valid() || !other.valid() || nlayers != other.nlayers || weight <= 0.0) return false;
        double sum_a = 0.0, sum_b = 0.0;
        for (uint64_t v : hits) sum_a += (double)v;
        for (uint64_t v : other.hits) sum_b += (double)v;
        if (sum_b <= 0.0) return true;
        const double scale = (sum_a > 0.0) ? (weight * (sum_a / sum_b)) : weight;
        for (size_t i = 0; i < hits.size(); ++i) {
            const uint64_t add = (uint64_t)std::llround((double)other.hits[i] * scale);
            hits[i] += add;
        }
        if (has_coact() && other.has_coact()) {
            for (size_t i = 0; i < coact.size(); ++i) {
                const uint64_t add = (uint64_t)std::llround((double)other.coact[i] * scale);
                const uint64_t tot = (uint64_t)coact[i] + add;
                coact[i] = (tot > 0xFFFFFFFFull) ? 0xFFFFFFFFu : (uint32_t)tot;
            }
        }
        tokens += other.tokens;
        return true;
    }
};

static inline CalFpStatus check_cal_gguf_fp(const CalStats& cal, uint64_t expected_fp,
                                            uint64_t expected_shard0_bytes) {
    if (!cal.has_gguf_fp) return CalFpStatus::kLegacyMissing;
    if (cal.gguf_fp != expected_fp) return CalFpStatus::kMismatch;
    if (cal.shard0_bytes != 0ull && expected_shard0_bytes != 0ull &&
        cal.shard0_bytes != expected_shard0_bytes) {
        return CalFpStatus::kMismatch;
    }
    return CalFpStatus::kMatch;
}

struct Ep2Plan {
    int nlayers = 0;
    bool use_maxcut = false;
    // Forward map: ex_map[L * 512 + global_e] = (uint16_t)((local_slot << 1) | owner_rank)
    std::vector<uint16_t> ex_map;
    // Inverse map: inv_map[rank][L * 256 + local_slot] = global_e
    std::vector<int> inv_map[2];
    // Diagnostics
    double parity_cut_frac = 0.0;
    double maxcut_cut_frac = 0.0;
    double parity_rms_imbal = 0.0;   // sqrt(E[(n0 - n1)^2])
    double maxcut_rms_imbal = 0.0;
    double max_hit_skew_pct = 0.0;   // worst per-layer |sum_r0 - sum_r1| / sum_all * 100
};

// Build identity plan:
//   TP == 2: global e -> rank (e & 1), local_slot (e >> 1)
//   TP == 1: global e -> rank 0, local_slot e (kLocExp == kNExperts)
static inline Ep2Plan make_identity_ep2(int nlayers) {
    Ep2Plan P;
    P.nlayers = nlayers;
    P.use_maxcut = false;
    P.ex_map.resize((size_t)nlayers * kNExperts);
    P.inv_map[0].resize((size_t)nlayers * kLocExp);
    P.inv_map[1].resize((size_t)nlayers * kLocExp);
    for (int L = 0; L < nlayers; ++L) {
        for (int e = 0; e < kNExperts; ++e) {
            P.ex_map[(size_t)L * kNExperts + e] = (uint16_t)e;
            if constexpr (gx::ActiveSpec::kTP == 1) {
                P.inv_map[0][(size_t)L * kLocExp + e] = e;
                P.inv_map[1][(size_t)L * kLocExp + e] = e;
            } else {
                P.inv_map[e & 1][(size_t)L * kLocExp + (e >> 1)] = e;
            }
        }
    }
    return P;
}

// Balanced 2-way Max-Cut per layer via greedy init + Kernighan-Lin 2-swap local search.
// On TP == 1 (single card, kLocExp == kNExperts), returns the identity single-card plan directly.
// `sort_hot_first`: if true, within each (L, rank) assign local_slot 0..kLocExp-1 in descending `hits`
// order; if false, preserve ascending global ID order.
static inline Ep2Plan solve_ep2_maxcut(const CalStats& cal, bool sort_hot_first = true) {
    Ep2Plan P = make_identity_ep2(cal.nlayers);
    if constexpr (gx::ActiveSpec::kTP == 1) {
        (void)sort_hot_first;
        return P;
    } else {
    if (!cal.valid() || !cal.has_coact()) return P;
    P.use_maxcut = true;

    double total_edges_all = 0.0;
    double parity_cut_all = 0.0;
    double maxcut_cut_all = 0.0;
    double max_skew = 0.0;

    for (int L = 0; L < cal.nlayers; ++L) {
        const uint64_t* hl = cal.hits.data() + (size_t)L * kNExperts;
        const uint32_t* cl = cal.coact.data() + (size_t)L * kNExperts * kNExperts;

        // Baseline parity cut weight
        double l_tot = 0.0, l_par = 0.0;
        for (int a = 0; a < kNExperts; ++a) {
            const uint32_t* ca = cl + (size_t)a * kNExperts;
            for (int b = a + 1; b < kNExperts; ++b) {
                const uint32_t w = ca[b];
                if (!w) continue;
                l_tot += (double)w;
                if ((a & 1) != (b & 1)) l_par += (double)w;
            }
        }
        total_edges_all += l_tot;
        parity_cut_all += l_par;

        // Sort experts by descending hits (break ties by id)
        int order[kNExperts];
        for (int i = 0; i < kNExperts; ++i) order[i] = i;
        std::sort(order, order + kNExperts, [&](int a, int b) {
            if (hl[a] != hl[b]) return hl[a] > hl[b];
            return a < b;
        });

        // 1. Greedy balanced Max-Cut initialization
        int side[kNExperts];
        for (int i = 0; i < kNExperts; ++i) side[i] = -1;
        int cnt[2] = {0, 0};
        uint64_t hsum[2] = {0, 0};
        for (int idx = 0; idx < kNExperts; ++idx) {
            const int u = order[idx];
            int chosen = 0;
            if (cnt[0] >= kLocExp) {
                chosen = 1;
            } else if (cnt[1] >= kLocExp) {
                chosen = 0;
            } else {
                const uint32_t* cu = cl + (size_t)u * kNExperts;
                int64_t w0 = 0, w1 = 0;
                for (int v = 0; v < kNExperts; ++v) {
                    const int sv = side[v];
                    if (sv == 0) w0 += (int64_t)cu[v];
                    else if (sv == 1) w1 += (int64_t)cu[v];
                }
                // Place u on side with SMALLER internal co-activation weight (larger cut)
                if (w0 != w1) {
                    chosen = (w0 < w1) ? 0 : 1;
                } else if (hsum[0] != hsum[1]) {
                    chosen = (hsum[0] < hsum[1]) ? 0 : 1;
                } else {
                    chosen = (cnt[0] <= cnt[1]) ? 0 : 1;
                }
            }
            side[u] = chosen;
            cnt[chosen]++;
            hsum[chosen] += hl[u];
        }

        // 2. Exact incremental 2-swap local search (maximizes cut weight under |R0|=|R1|=256)
        // Maintain D[u] = int_w[u] - ext_w[u]; swapping u in R0, v in R1 gives:
        //   delta_cut = D[u] + D[v] + 2 * W[u][v].
        int64_t D[kNExperts];
        for (int u = 0; u < kNExperts; ++u) {
            const uint32_t* cu = cl + (size_t)u * kNExperts;
            int64_t iw = 0, ew = 0;
            for (int v = 0; v < kNExperts; ++v) {
                if (v == u) continue;
                const uint32_t w = cu[v];
                if (!w) continue;
                if (side[v] == side[u]) iw += (int64_t)w;
                else ew += (int64_t)w;
            }
            D[u] = iw - ew;
        }

        int r0[kLocExp], r1[kLocExp];
        {
            int n0 = 0, n1 = 0;
            for (int u = 0; u < kNExperts; ++u) {
                if (side[u] == 0) r0[n0++] = u;
                else r1[n1++] = u;
            }
        }

        // Cap hit-skew drift: allow swap if resulting hit imbalance <= max(8%, current_imbal)
        const double l_hits_tot = (double)(hsum[0] + hsum[1]);
        const int kMaxSwaps = 512;
        for (int iter = 0; iter < kMaxSwaps; ++iter) {
            int64_t best_delta = 0;
            int best_i = -1, best_j = -1;
            for (int i = 0; i < kLocExp; ++i) {
                const int u = r0[i];
                const int64_t du = D[u];
                const uint32_t* cu = cl + (size_t)u * kNExperts;
                for (int j = 0; j < kLocExp; ++j) {
                    const int v = r1[j];
                    const int64_t delta = du + D[v] + 2ll * (int64_t)cu[v];
                    if (delta > best_delta) {
                        if (l_hits_tot > 0.0) {
                            const double cur_sk = std::fabs((double)hsum[0] - (double)hsum[1]) / l_hits_tot;
                            const int64_t nh0 = (int64_t)hsum[0] - (int64_t)hl[u] + (int64_t)hl[v];
                            const int64_t nh1 = (int64_t)hsum[1] - (int64_t)hl[v] + (int64_t)hl[u];
                            const double new_sk = std::fabs((double)nh0 - (double)nh1) / l_hits_tot;
                            if (new_sk > 0.08 && new_sk > cur_sk) continue;
                        }
                        best_delta = delta;
                        best_i = i;
                        best_j = j;
                    }
                }
            }
            if (best_delta <= 0 || best_i < 0) break;
            const int u = r0[best_i];
            const int v = r1[best_j];
            side[u] = 1;
            side[v] = 0;
            r0[best_i] = v;
            r1[best_j] = u;
            hsum[0] = hsum[0] - hl[u] + hl[v];
            hsum[1] = hsum[1] - hl[v] + hl[u];

            // O(N) incremental update of D[]
            const uint32_t* cu = cl + (size_t)u * kNExperts;
            const uint32_t* cv = cl + (size_t)v * kNExperts;
            for (int x = 0; x < kNExperts; ++x) {
                if (x == u || x == v) continue;
                const int64_t wxu = (int64_t)cu[x];
                const int64_t wxv = (int64_t)cv[x];
                if (side[x] == 0) {
                    // u moved 0->1 (internal->external: -2*wxu), v moved 1->0 (external->internal: +2*wxv)
                    D[x] += 2ll * (wxv - wxu);
                } else {
                    // u moved 0->1 (external->internal: +2*wxu), v moved 1->0 (internal->external: -2*wxv)
                    D[x] += 2ll * (wxu - wxv);
                }
            }
            // Recompute D[u], D[v] exactly
            int64_t iwu = 0, ewu = 0, iwv = 0, ewv = 0;
            for (int x = 0; x < kNExperts; ++x) {
                if (x != u) {
                    if (side[x] == side[u]) iwu += (int64_t)cu[x];
                    else ewu += (int64_t)cu[x];
                }
                if (x != v) {
                    if (side[x] == side[v]) iwv += (int64_t)cv[x];
                    else ewv += (int64_t)cv[x];
                }
            }
            D[u] = iwu - ewu;
            D[v] = iwv - ewv;
        }

        // Measure achieved cut weight
        double l_mc = 0.0;
        for (int a = 0; a < kNExperts; ++a) {
            const uint32_t* ca = cl + (size_t)a * kNExperts;
            for (int b = a + 1; b < kNExperts; ++b) {
                const uint32_t w = ca[b];
                if (w && side[a] != side[b]) l_mc += (double)w;
            }
        }
        maxcut_cut_all += l_mc;

        // If Max-Cut did not improve on parity (e.g., zero-edge layer), fall back to parity
        if (l_mc <= l_par) {
            int n0 = 0, n1 = 0;
            for (int e = 0; e < kNExperts; ++e) {
                side[e] = e & 1;
                if ((e & 1) == 0) r0[n0++] = e;
                else r1[n1++] = e;
            }
            maxcut_cut_all += (l_par - l_mc);
            hsum[0] = hsum[1] = 0;
            for (int i = 0; i < kLocExp; ++i) {
                hsum[0] += hl[r0[i]];
                hsum[1] += hl[r1[i]];
            }
        }

        if (l_hits_tot > 0.0) {
            const double sk = 100.0 * std::fabs((double)hsum[0] - (double)hsum[1]) / l_hits_tot;
            if (sk > max_skew) max_skew = sk;
        }

        // Order local slots 0..255 on each rank (hot-first or ascending global id)
        auto cmp_slot = [&](int a, int b) {
            if (sort_hot_first && hl[a] != hl[b]) return hl[a] > hl[b];
            return a < b;
        };
        std::sort(r0, r0 + kLocExp, cmp_slot);
        std::sort(r1, r1 + kLocExp, cmp_slot);

        for (int j = 0; j < kLocExp; ++j) {
            const int e0 = r0[j];
            const int e1 = r1[j];
            P.inv_map[0][(size_t)L * kLocExp + j] = e0;
            P.inv_map[1][(size_t)L * kLocExp + j] = e1;
            P.ex_map[(size_t)L * kNExperts + e0] = (uint16_t)((j << 1) | 0);
            P.ex_map[(size_t)L * kNExperts + e1] = (uint16_t)((j << 1) | 1);
        }
    }

    P.parity_cut_frac = (total_edges_all > 0.0) ? (parity_cut_all / total_edges_all) : 0.0;
    P.maxcut_cut_frac = (total_edges_all > 0.0) ? (maxcut_cut_all / total_edges_all) : 0.0;
    // Exact identity: E[(n0 - n1)^2] = K^2 - 4 * E[cut_edges_per_token]
    // Since each token has K*(K-1)/2 total pairs, 4 * E[cut_edges] = 2 * K * (K - 1) * cut_frac.
    const double k2  = (double)kTopK * (double)kTopK;
    const double k2e = 2.0 * (double)kTopK * (double)(kTopK - 1);
    const double par_v = std::max(0.0, k2 - k2e * P.parity_cut_frac);
    const double mc_v  = std::max(0.0, k2 - k2e * P.maxcut_cut_frac);
    P.parity_rms_imbal = std::sqrt(par_v);
    P.maxcut_rms_imbal = std::sqrt(mc_v);
    P.max_hit_skew_pct = max_skew;
    return P;
    }
}

struct OstinatoPoolPlan {
    int nlayers = 0;
    int nres_l[kMaxLayers] = {0};
    int nhost_l[kMaxLayers] = {0};
    int64_t vram_off[kMaxLayers] = {0};
    int64_t host_off[kMaxLayers] = {0};
    int64_t vram_bytes = 0;
    int64_t host_bytes = 0;
    int nres_total = 0;
    int nhost_total = 0;
    int nres_min = kLocExp;
    int nres_max = 0;
    // Initial ex_loc[L * 256 + li]: >= 0 resident slot in layer L, else ~host_slot in layer L.
    std::vector<int> init_loc;
    // Calibration hit-rate diagnostics on this card
    double uniform_cal_hit_pct = 0.0;
    double ostinato_cal_hit_pct = 0.0;
};

// Solve global cross-layer Ostinato VRAM placement for one card `rank` given:
//   - `lstride[L]`: byte size of one expert in layer L
//   - `budget_bytes`: available VRAM bytes on this card
//   - `ep2`: EP2 assignment (identity or Max-Cut)
//   - `cal`: calibration statistics
//   - `min_per_layer`: minimum resident slots kept per layer for online adaptivity (clamped to uniform nres)
static inline OstinatoPoolPlan solve_ostinato_pool(int rank, int nlayers,
                                                   const std::vector<int64_t>& lstride,
                                                   int64_t budget_bytes, const Ep2Plan& ep2,
                                                   const CalStats& cal, int min_per_layer = 8,
                                                   double makespan_alpha_override = -1.0) {
    OstinatoPoolPlan O;
    O.nlayers = nlayers;
    O.init_loc.assign((size_t)nlayers * kLocExp, 0);

    int64_t stride_sum = 0;
    for (int L = 0; L < nlayers; ++L) stride_sum += lstride[(size_t)L];
    int unif_nres = (stride_sum > 0) ? (int)(budget_bytes / stride_sum) : 0;
    if (unif_nres > kLocExp) unif_nres = kLocExp;
    if (unif_nres < 0) unif_nres = 0;

    // Gather per-local-expert hits on this card
    std::vector<uint64_t> loc_hits((size_t)nlayers * kLocExp, 0ull);
    uint64_t total_hits = 0;
    for (int L = 0; L < nlayers; ++L) {
        const uint64_t* hl = cal.hits.data() + (size_t)L * kNExperts;
        for (int li = 0; li < kLocExp; ++li) {
            const int ge = ep2.inv_map[rank][(size_t)L * kLocExp + li];
            const uint64_t h = hl[ge];
            loc_hits[(size_t)L * kLocExp + li] = h;
            total_hits += h;
        }
    }

    // Uniform-nres baseline calibration hit rate (assuming optimal per-layer hot selection)
    uint64_t unif_hits = 0;
    for (int L = 0; L < nlayers; ++L) {
        std::vector<uint64_t> tmp(kLocExp);
        for (int li = 0; li < kLocExp; ++li) tmp[(size_t)li] = loc_hits[(size_t)L * kLocExp + li];
        std::sort(tmp.begin(), tmp.end(), std::greater<uint64_t>());
        for (int i = 0; i < unif_nres; ++i) unif_hits += tmp[(size_t)i];
    }

    std::vector<uint8_t> is_res((size_t)nlayers * kLocExp, 0u);
    int64_t rem = budget_bytes;

    // 1. Reserve `floor_k` hottest slots per layer so pool_adapt always has headroom on every layer
    const int floor_k = std::min(min_per_layer, unif_nres);
    if (floor_k > 0) {
        for (int L = 0; L < nlayers; ++L) {
            if (lstride[(size_t)L] <= 0) continue;
            int ord[kLocExp];
            for (int li = 0; li < kLocExp; ++li) ord[li] = li;
            std::sort(ord, ord + kLocExp, [&](int a, int b) {
                const uint64_t ha = loc_hits[(size_t)L * kLocExp + a];
                const uint64_t hb = loc_hits[(size_t)L * kLocExp + b];
                return ha != hb ? ha > hb : a < b;
            });
            for (int k = 0; k < floor_k && lstride[(size_t)L] <= rem; ++k) {
                is_res[(size_t)L * kLocExp + ord[k]] = 1u;
                rem -= lstride[(size_t)L];
            }
        }
    }

    // 2. Global cross-layer VRAM placement:
    //    - alpha == 0.0 (default when GX_V03_NV1_ALLOC=0): exact legacy hit-density `hits / lstride[L]` knapsack.
    //    - alpha > 0.0 (v0.3.0-NV1 1B, default 0.35 when GX_V03_NV1_ALLOC=1 or GX_OST_MAKESPAN_ALPHA):
    //      straggler-aware iterative greedy makespan solver weighting each layer by rem_host_mass[L]^alpha
    //      to prevent VRAM starvation on Q8_0-promoted heavy layers (L2, L4, L30, L46, L47).
    const double alpha = (makespan_alpha_override >= 0.0)
                             ? std::clamp(makespan_alpha_override, 0.0, 2.0)
                             : gx::nv1::ost_makespan_alpha();
    if (alpha > 0.0) {
        std::vector<std::vector<int>> stk((size_t)nlayers);
        std::vector<size_t> ptr((size_t)nlayers, 0u);
        std::vector<double> rem_host_mass((size_t)nlayers, 0.0);
        std::vector<double> mass_pow((size_t)nlayers, 1.0);
        for (int L = 0; L < nlayers; ++L) {
            if (lstride[(size_t)L] <= 0) continue;
            auto& v = stk[(size_t)L];
            v.reserve((size_t)kLocExp);
            double rm = 0.0;
            const double st = (double)lstride[(size_t)L];
            for (int li = 0; li < kLocExp; ++li) {
                if (is_res[(size_t)L * kLocExp + li]) continue;
                v.push_back(li);
                rm += ((double)loc_hits[(size_t)L * kLocExp + li] + 0.5) * st;
            }
            std::sort(v.begin(), v.end(), [&](int a, int b) {
                const uint64_t ha = loc_hits[(size_t)L * kLocExp + a];
                const uint64_t hb = loc_hits[(size_t)L * kLocExp + b];
                return ha != hb ? ha > hb : a < b;
            });
            rem_host_mass[(size_t)L] = rm;
            mass_pow[(size_t)L] = std::pow(std::max(1.0, rm), alpha);
        }
        while (true) {
            int best_L = -1;
            int best_li = -1;
            uint64_t best_h = 0ull;
            double best_sc = -1.0;
            for (int L = 0; L < nlayers; ++L) {
                if (ptr[(size_t)L] >= stk[(size_t)L].size()) continue;
                const int64_t st = lstride[(size_t)L];
                if (st <= 0 || st > rem) continue;
                const int li = stk[(size_t)L][ptr[(size_t)L]];
                const uint64_t h = loc_hits[(size_t)L * kLocExp + li];
                const double sc = ((double)h / (double)st) * mass_pow[(size_t)L];
                if (best_L < 0 ||
                    sc > best_sc ||
                    (sc == best_sc && (h > best_h ||
                                       (h == best_h && (L < best_L ||
                                                        (L == best_L && li < best_li)))))) {
                    best_L = L;
                    best_li = li;
                    best_h = h;
                    best_sc = sc;
                }
            }
            if (best_L < 0) break;
            const int64_t st = lstride[(size_t)best_L];
            is_res[(size_t)best_L * kLocExp + best_li] = 1u;
            rem -= st;
            rem_host_mass[(size_t)best_L] = std::max(
                0.0, rem_host_mass[(size_t)best_L] - ((double)best_h + 0.5) * (double)st);
            mass_pow[(size_t)best_L] = std::pow(std::max(1.0, rem_host_mass[(size_t)best_L]), alpha);
            ++ptr[(size_t)best_L];
        }
    } else {
        struct Item {
            double density;
            uint64_t hits;
            int L;
            int li;
        };
        std::vector<Item> items;
        items.reserve((size_t)nlayers * kLocExp);
        for (int L = 0; L < nlayers; ++L) {
            if (lstride[(size_t)L] <= 0) continue;
            const double inv_sz = 1.0 / (double)lstride[(size_t)L];
            for (int li = 0; li < kLocExp; ++li) {
                if (is_res[(size_t)L * kLocExp + li]) continue;
                const uint64_t h = loc_hits[(size_t)L * kLocExp + li];
                items.push_back({(double)h * inv_sz, h, L, li});
            }
        }
        std::sort(items.begin(), items.end(), [](const Item& a, const Item& b) {
            if (a.density != b.density) return a.density > b.density;
            if (a.hits != b.hits) return a.hits > b.hits;
            if (a.L != b.L) return a.L < b.L;
            return a.li < b.li;
        });
        for (const Item& it : items) {
            const int64_t st = lstride[(size_t)it.L];
            if (st <= rem) {
                is_res[(size_t)it.L * kLocExp + it.li] = 1u;
                rem -= st;
            }
        }
    }

    // 3. Assign dense per-layer resident and host slots + running byte offsets
    uint64_t ost_hits = 0;
    int64_t v_off = 0, h_off = 0;
    O.nres_min = kLocExp;
    O.nres_max = 0;
    O.nres_total = 0;
    O.nhost_total = 0;
    bool any_moe = false;
    for (int L = 0; L < nlayers; ++L) {
        O.vram_off[L] = v_off;
        O.host_off[L] = h_off;
        if (lstride[(size_t)L] <= 0) {
            O.nres_l[L] = 0;
            O.nhost_l[L] = 0;
            for (int li = 0; li < kLocExp; ++li) O.init_loc[(size_t)L * kLocExp + li] = li;
            continue;
        }
        any_moe = true;
        int nr = 0, nh = 0;
        for (int li = 0; li < kLocExp; ++li) {
            const size_t idx = (size_t)L * kLocExp + li;
            if (is_res[idx]) {
                O.init_loc[idx] = nr++;
                ost_hits += loc_hits[idx];
            } else {
                O.init_loc[idx] = ~(nh++);
            }
        }
        O.nres_l[L] = nr;
        O.nhost_l[L] = nh;
        v_off += (int64_t)nr * lstride[(size_t)L];
        h_off += (int64_t)nh * lstride[(size_t)L];
        O.nres_total += nr;
        O.nhost_total += nh;
        if (nr < O.nres_min) O.nres_min = nr;
        if (nr > O.nres_max) O.nres_max = nr;
    }
    if (!any_moe) O.nres_min = 0;
    O.vram_bytes = v_off;
    O.host_bytes = h_off;
    O.uniform_cal_hit_pct = total_hits ? (100.0 * (double)unif_hits / (double)total_hits) : 100.0;
    O.ostinato_cal_hit_pct = total_hits ? (100.0 * (double)ost_hits / (double)total_hits) : 100.0;
    return O;
}

}  // namespace ost
}  // namespace gx
