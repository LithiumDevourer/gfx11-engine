// tests/host_unit_v055_p2_qsa_bound.cpp — Offline Host Oracle for v0.5.5 Track P2:
// Proves 0 block-ID diffs (0-ULP) across:
//   1. Synthetic 1M-ctx (nb = 262,144) B=16 and B=32 DDTree trees (QSA_QUAD + QSA_DPF + QSA_PREFILTER)
//   2. Dead-key tail loop fix for qi >= 8 (qi in [0..31]) + tree-tip override blocks
//   3. Adversarial exact ties (massive score plateaus -> exact two-run ascending [>thr, ==thr])
//   4. Adversarial NaN / Inf / FP16 norm overflow (>= 65000 -> +inf) & safe -inf lower-edge inversion
//   5. `ctl[kDpfCtlW]` watermark increment, rewind reset (`ctl[kDpfCtlW] = 0`), and epoch bump
//
// Build & run (offline laptop, 0 GPU required):
//   g++ -O3 -std=c++20 -march=x86-64-v3 -Wall -Wextra -Werror -Isrc
//       tests/host_unit_v055_p2_qsa_bound.cpp -o /tmp/host_unit_v055_p2_qsa_bound
#include "kernels/qsa_exact_prefilter_v055.hip"
#include "kernels/decode_v045_treewy_dyn.hip"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <vector>

namespace {

using namespace gx::v055_qsa;

struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed) : s(seed) {}
    uint32_t next_u32() {
        s = s * 6364136223846793005ull + 1442695040888963407ull;
        return (uint32_t)(s >> 32);
    }
    float next_f(float scale = 1.0f) {
        const float u = ((float)(int32_t)(next_u32() >> 8) * (1.0f / 8388608.0f)) - 1.0f;
        return u * scale;
    }
};

// Pure IEEE-754 binary16 round-to-nearest-even (exact match to GPU __float2half_rn / __half2float)
static inline uint16_t f32_to_f16_rn(float f) {
    const uint32_t u = v055_f32_to_u32(f);
    const uint32_t sign = (u >> 16) & 0x8000u;
    const uint32_t exp = (u >> 23) & 0xffu;
    const uint32_t mant = u & 0x7fffffu;
    if (exp == 0xffu) {
        if (mant == 0u) return (uint16_t)(sign | 0x7c00u);
        return (uint16_t)(sign | 0x7e00u | (mant >> 13));
    }
    int e = (int)exp - 127 + 15;
    if (e >= 31) return (uint16_t)(sign | 0x7c00u);
    if (e <= 0) {
        if (e < -10) return (uint16_t)sign;
        const uint32_t m = mant | 0x800000u;
        const int shift = 14 - e;
        const uint32_t round_bit = 1u << (shift - 1);
        const uint32_t sticky = m & (round_bit - 1u);
        uint32_t out = m >> shift;
        if ((m & round_bit) && (sticky || (out & 1u))) ++out;
        return (uint16_t)(sign | out);
    }
    uint32_t out = ((uint32_t)e << 10) | (mant >> 13);
    const uint32_t rem = mant & 0x1fffu;
    if (rem > 0x1000u || (rem == 0x1000u && (out & 1u))) ++out;
    return (uint16_t)(sign | out);
}

static inline float f16_to_f32(uint16_t h) {
    const uint32_t sign = ((uint32_t)h & 0x8000u) << 16;
    const uint32_t exp = (h >> 10) & 0x1fu;
    const uint32_t mant = h & 0x3ffu;
    if (exp == 0u) {
        if (mant == 0u) return v055_u32_to_f32(sign);
        float v = (float)mant * (1.0f / 16777216.0f);  // 2^-24
        return sign ? -v : v;
    }
    if (exp == 31u) {
        if (mant == 0u) return v055_u32_to_f32(sign | 0x7f800000u);
        return v055_u32_to_f32(sign | 0x7fc00000u | (mant << 13));
    }
    return v055_u32_to_f32(sign | ((exp + 112u) << 23) | (mant << 13));
}

static inline float round_f16(float f) {
    return f16_to_f32(f32_to_f16_rn(f));
}

// Exact production two-run selector reference (`[>thr ascending b]` then `[==thr ascending b]`)
static std::vector<int> exact_select_from_scores(const std::vector<float>& sc, int nkv, int nbmax, int width) {
    std::vector<int> out;
    if (nkv <= width || width <= 0) return out;
    const int nfull = nkv >> 2;
    const int tailw = nkv & 3;
    const int bend = std::min(nfull, nbmax);
    const bool has_tail = (tailw != 0 && nfull < nbmax);
    const int nb = bend + (has_tail ? 1 : 0);

    std::vector<uint32_t> keys(nb);
    for (int b = 0; b < nb; ++b) keys[b] = v055_ordkey(sc[b]);

    uint32_t thr = 0u;
    for (int bit = 31; bit >= 0; --bit) {
        const uint32_t cand = thr | (1u << bit);
        int cnt = 0;
        for (int b = 0; b < nb; ++b) {
            if (keys[b] >= cand) cnt += (b < bend) ? kIdxR : tailw;
        }
        if (cnt >= width) thr = cand;
    }

    out.reserve(width);
    for (int b = 0; b < nb; ++b) {
        if (keys[b] > thr) {
            const int w = (b < bend) ? kIdxR : tailw;
            for (int c = 0; c < w && (int)out.size() < width; ++c) out.push_back(b * kIdxR + c);
        }
    }
    for (int b = 0; b < nb && (int)out.size() < width; ++b) {
        if (keys[b] == thr) {
            const int w = (b < bend) ? kIdxR : tailw;
            for (int c = 0; c < w && (int)out.size() < width; ++c) out.push_back(b * kIdxR + c);
        }
    }
    return out;
}

// Exact mirror of `k_dpf_select_gvr_v055` on a strictly ascending survivor list + tree tips + tail
static std::vector<int> dpf_select_from_list(const std::vector<float>& sc,
                                             const std::vector<int>& surv_list,
                                             int b_tree0, bool is_tree,
                                             int nkv, int nbmax, int width) {
    std::vector<int> out;
    if (nkv <= width || width <= 0) return out;
    const int nfull = nkv >> 2;
    const int tailw = nkv & 3;
    const bool has_tail = (tailw != 0 && nfull < nbmax);
    const int shared_end = is_tree ? std::min(std::min(b_tree0, nfull), nbmax) : std::min(nfull, nbmax);

    std::vector<int> cand_b;
    cand_b.reserve(surv_list.size() + 6);
    for (int b : surv_list) {
        if (b < shared_end) cand_b.push_back(b);
    }
    if (is_tree && nfull > b_tree0) {
        const int tip_end = std::min(nfull, nbmax);
        for (int b = b_tree0; b < tip_end; ++b) cand_b.push_back(b);
    }
    if (has_tail) cand_b.push_back(nfull);

    // 16-bit histogram boundary B (exact mirror of `dpf_hist_boundary_256`)
    std::vector<int> hist(kDpfHb, 0);
    for (int b : cand_b) {
        const int w = (b < nfull) ? kIdxR : tailw;
        hist[v055_ordkey(sc[b]) >> 16] += w;
    }
    int B = -1;
    int above16 = 0;
    for (int bin = kDpfHb - 1; bin >= 0; --bin) {
        if (above16 + hist[bin] >= width) { B = bin; break; }
        above16 += hist[bin];
    }
    const uint32_t bmin = (B < 0) ? 0u : (uint32_t)B;

    // 2x 8-bit radix refinement
    uint32_t prefix = bmin << 16;
    int above = above16;
    for (int shift = 8; shift >= 0; shift -= 8) {
        int h8[256] = {};
        const uint32_t hi_mask = 0xffffffffu << (shift + 8);
        for (int b : cand_b) {
            const uint32_t kk = v055_ordkey(sc[b]);
            if ((kk & hi_mask) == (prefix & hi_mask)) {
                h8[(kk >> shift) & 255u] += (b < nfull) ? kIdxR : tailw;
            }
        }
        int chosen = 0;
        for (int d = 255; d >= 0; --d) {
            if (above + h8[d] >= width) { chosen = d; break; }
            above += h8[d];
        }
        prefix |= (uint32_t)chosen << shift;
    }
    const uint32_t thr = prefix;

    out.reserve(width);
    for (int b : cand_b) {
        if (v055_ordkey(sc[b]) > thr) {
            const int w = (b < nfull) ? kIdxR : tailw;
            for (int c = 0; c < w && (int)out.size() < width; ++c) out.push_back(b * kIdxR + c);
        }
    }
    for (int b : cand_b) {
        if ((int)out.size() >= width) break;
        if (v055_ordkey(sc[b]) == thr) {
            const int w = (b < nfull) ? kIdxR : tailw;
            for (int c = 0; c < w && (int)out.size() < width; ++c) out.push_back(b * kIdxR + c);
        }
    }
    return out;
}

// Host simulation of `QSA_DPF` state machine (exact mirror of all 6 GPU kernels)
struct HostDpfSim {
    int nbmax = 0;
    std::vector<uint8_t> shadow;
    int32_t ctl[kDpfCtlWords] = {0, 0, 0, 0};
    int32_t epoch = 1;
    std::vector<int> list;
    int last_converted = 0;

    explicit HostDpfSim(int nb) : nbmax(nb), shadow((size_t)nb * kDpfSrow, 0u) {}

    void reset_ctl_and_bump_epoch() {
        ctl[kDpfCtlW] = 0;
        ctl[kDpfCtlCnt] = 0;
        ctl[kDpfCtlSeen] = 0;
        ++epoch;
    }

    // Run one window of `nq` queries (`is_tree` or linear), returning selected cell IDs per query
    std::vector<std::vector<int>> run_window(
        const std::vector<float>& pool_f,  // [nbmax * 128] (already f16-rounded)
        const std::vector<float>& dead,    // [128]
        const std::vector<float>& q_t,     // [nq * 512]
        int nq, int width,
        bool is_tree,
        const gx::v045::DynTreeMeta* meta,
        const std::vector<float>* tree_pool,
        const std::vector<int>* pos_lin) {
        int nb_min = nbmax;
        int nb_max = 0;
        if (is_tree) {
            nb_min = meta->pos0 >> 2;
            nb_max = nb_min;
        } else {
            for (int qi = 0; qi < nq; ++qi) {
                const int nf = ((*pos_lin)[qi] + 1) >> 2;
                nb_min = std::min(nb_min, nf);
                nb_max = std::max(nb_max, nf);
            }
        }
        nb_max = std::min(nb_max, nbmax);

        // Step 0: convert_rows
        int lo = nb_min - 1;
        const int wv = (ctl[kDpfCtlSeen] == epoch) ? ctl[kDpfCtlW] : 0;
        if (wv < lo) lo = wv;
        if (lo < 0) lo = 0;
        last_converted = (nb_max > lo) ? (nb_max - lo) : 0;
        for (int b = lo; b < nb_max; ++b) {
            v055_dpf_quantize_row_host(&pool_f[(size_t)b * kIdxD], &shadow[(size_t)b * kDpfSrow]);
        }

        // Step 1 + 2: rescore1 on previous `list` (empty on epoch mismatch) -> L[qi] + quantize Q
        const int n_prev = (ctl[kDpfCtlSeen] == epoch) ? ctl[kDpfCtlCnt] : 0;
        const int b_tree0 = is_tree ? (meta->pos0 >> 2) : nb_max;

        std::vector<float> L_val(nq, -std::numeric_limits<float>::infinity());
        std::vector<int8_t> qd((size_t)nq * kIdxH * kIdxD, 0);
        std::vector<float> sA(nq * kIdxH), sB(nq * kIdxH), sS(nq * kIdxH), sQ2(nq * kIdxH), sET(nq * kIdxH);
        bool any_qbad = false;

        for (int qi = 0; qi < nq; ++qi) {
            const float* qp = &q_t[(size_t)qi * kIdxH * kIdxD];
            for (int h = 0; h < kIdxH; ++h) {
                bool bad = false;
                const int rh = qi * kIdxH + h;
                v055_dpf_quantize_qhead_host(qp + h * kIdxD, &qd[(size_t)rh * kIdxD],
                                             sA[rh], sB[rh], sS[rh], sQ2[rh], sET[rh], bad);
                if (bad) any_qbad = true;
            }
            const int nkv = is_tree ? (meta->pos0 + (int)meta->depth[qi] + 1) : ((*pos_lin)[qi] + 1);
            if (nkv <= width) continue;
            const int nfull = nkv >> 2;
            const int tailw = nkv & 3;
            const int shared_end = is_tree ? std::min(std::min(b_tree0, nfull), nbmax) : std::min(nfull, nbmax);

            std::vector<int> hist(kDpfHb, 0);
            for (int i = 0; i < n_prev; ++i) {
                const int b = list[i];
                if (b >= 0 && b < shared_end) {
                    const float sc = v055_quad_score_host(&pool_f[(size_t)b * kIdxD], qp);
                    hist[v055_ordkey(sc) >> 16] += kIdxR;
                }
            }
            if (is_tree && nfull > b_tree0) {
                const int tip_end = std::min(nfull, nbmax);
                for (int b = b_tree0; b < tip_end; ++b) {
                    const int off = b - b_tree0;
                    const int wn = (off >= 0 && off < 5) ? (int)meta->blk_node[qi][off] : -1;
                    const float* kp = (wn >= 0 && tree_pool) ? &(*tree_pool)[(size_t)wn * kIdxD]
                                                             : &pool_f[(size_t)b * kIdxD];
                    const float sc = v055_quad_score_host(kp, qp);
                    hist[v055_ordkey(sc) >> 16] += kIdxR;
                }
            }
            if (tailw != 0 && nfull < nbmax) {
                const float sc = v055_quad_score_host(dead.data(), qp) + 1e9f;
                hist[v055_ordkey(sc) >> 16] += tailw;
            }
            int B = -1;
            int cum = 0;
            for (int bin = kDpfHb - 1; bin >= 0; --bin) {
                if (cum + hist[bin] >= width) { B = bin; break; }
                cum += hist[bin];
            }
            L_val[qi] = (B <= 0) ? -std::numeric_limits<float>::infinity()
                                 : v055_safe_lower_edge_from_key((uint32_t)B << 16);
        }

        // Step 3 + 4: mark + list_mc (update ctl[kCtlW] and ctl[kCtlSeen])
        ctl[kDpfCtlW] = nb_max;
        ctl[kDpfCtlSeen] = epoch;
        list.clear();
        for (int b = 0; b < nb_max; ++b) {
            bool cand = any_qbad;
            if (!cand) {
                const uint8_t* rp = &shadow[(size_t)b * kDpfSrow];
                const int8_t* codes = reinterpret_cast<const int8_t*>(rp);
                float mt[2], mt2[2];
                std::memcpy(mt, rp + kIdxD, sizeof(mt));
                std::memcpy(mt2, rp + kIdxD + 8, sizeof(mt2));
                const float sb = mt[0], l1 = mt[1], r2b = mt2[0], c2b = mt2[1];
                for (int qi = 0; qi < nq && !cand; ++qi) {
                    const int nkv = is_tree ? (meta->pos0 + (int)meta->depth[qi] + 1) : ((*pos_lin)[qi] + 1);
                    if (nkv <= width || b >= (nkv >> 2)) continue;
                    float sapx = 0.0f;
                    float e = 0.0f;
                    for (int h = 0; h < kIdxH; ++h) {
                        const int rh = qi * kIdxH + h;
                        const int8_t* qdh = &qd[(size_t)rh * kIdxD];
                        int acc = 0;
                        for (int k = 0; k < kIdxD; ++k) acc += (int)codes[k] * (int)qdh[k];
                        const float a = sb * sS[rh] * (float)acc;
                        sapx += (a > 0.0f) ? a : 0.0f;
                        e += v055_dpf_head_ebound(sb, l1, r2b, c2b, sA[rh], sB[rh], sQ2[rh], sET[rh], a);
                    }
                    const float hi = v055_dpf_hi(sapx, e);
                    if (v055_dpf_is_survivor(hi, L_val[qi])) cand = true;
                }
            }
            if (cand) list.push_back(b);
        }
        ctl[kDpfCtlCnt] = (int32_t)list.size();

        // Step 5 + 6: exact FP32 rescore of survivors + GVR-order selector
        std::vector<std::vector<int>> res(nq);
        for (int qi = 0; qi < nq; ++qi) {
            const float* qp = &q_t[(size_t)qi * kIdxH * kIdxD];
            const int nkv = is_tree ? (meta->pos0 + (int)meta->depth[qi] + 1) : ((*pos_lin)[qi] + 1);
            if (nkv <= width) continue;
            const int nfull = nkv >> 2;
            const int tailw = nkv & 3;
            const int shared_end = is_tree ? std::min(std::min(b_tree0, nfull), nbmax) : std::min(nfull, nbmax);

            // Sparse score map into full array for exact `dpf_select_from_list`
            std::vector<float> sc(nbmax, 0.0f);
            for (int b : list) {
                if (b < shared_end) sc[b] = v055_quad_score_host(&pool_f[(size_t)b * kIdxD], qp);
            }
            if (is_tree && nfull > b_tree0) {
                const int tip_end = std::min(nfull, nbmax);
                for (int b = b_tree0; b < tip_end; ++b) {
                    const int off = b - b_tree0;
                    const int wn = (off >= 0 && off < 5) ? (int)meta->blk_node[qi][off] : -1;
                    const float* kp = (wn >= 0 && tree_pool) ? &(*tree_pool)[(size_t)wn * kIdxD]
                                                             : &pool_f[(size_t)b * kIdxD];
                    sc[b] = v055_quad_score_host(kp, qp);
                }
            }
            if (tailw != 0 && nfull < nbmax) {
                sc[nfull] = v055_quad_score_host(dead.data(), qp) + 1e9f;
            }
            res[qi] = dpf_select_from_list(sc, list, b_tree0, is_tree, nkv, nbmax, width);
        }
        return res;
    }
};

static gx::v045::DynTreeMeta make_synthetic_tree(int B, int pos0) {
    gx::v045::DynTreeMeta m{};
    m.B = B;
    m.pos0 = pos0;
    m.n_spines = 2;
    m.par[0] = -1;
    m.depth[0] = 0;
    m.anc_mask[0] = 1u;
    int max_d = 0;
    for (int u = 0; u < 32; ++u) {
        for (int d = 0; d < 16; ++d) m.anc_slot[u][d] = -1;
        for (int o = 0; o < 5; ++o) m.blk_node[u][o] = -1;
    }
    m.anc_slot[0][0] = 0;
    // Build a realistic 2-spine branching tree of depth up to 15 with B=16 or B=32 nodes
    for (int u = 1; u < B; ++u) {
        const int p = (u <= 15) ? (u - 1) : ((u == 16) ? 3 : (u - 1));
        const int dp = m.depth[p] + 1;
        const int clamped_p = (dp <= 15) ? p : (u % 7);
        m.par[u] = (int16_t)clamped_p;
        m.depth[u] = (int16_t)(m.depth[clamped_p] + 1);
        m.anc_mask[u] = m.anc_mask[clamped_p] | (1u << (unsigned)u);
        if (m.depth[u] > max_d) max_d = m.depth[u];
        for (int d = 0; d < m.depth[u]; ++d) m.anc_slot[u][d] = m.anc_slot[clamped_p][d];
        m.anc_slot[u][m.depth[u]] = (int8_t)u;
        // Record in-tree completed blocks `b >= pos0 >> 2`
        const int b0 = pos0 >> 2;
        for (int d = 0; d <= m.depth[u]; ++d) {
            const int lp = pos0 + d;
            if ((lp & 3) == 3) {
                const int off = (lp >> 2) - b0;
                if (off >= 0 && off < 5) m.blk_node[u][off] = m.anc_slot[u][d];
            }
        }
    }
    m.max_depth = max_d;
    return m;
}

static int test_safe_lower_edge_boundaries() {
    int fail = 0;
    // Critical edge: `-inf` key = 0x007fffff -> truncated 16-bit bin 0x007f0000 MUST NOT return NaN!
    const float e16 = v055_safe_lower_edge_from_key(0x007f0000u);
    const float e24 = v055_safe_lower_edge_from_key(0x007fff00u);
    const float e0  = v055_safe_lower_edge_from_key(0x00000000u);
    const float enan = v055_safe_lower_edge_from_key(0xffc00000u);
    if (!std::isinf(e16) || !(e16 < 0.0f)) { std::printf("FAIL: e16=%g\n", e16); ++fail; }
    if (!std::isinf(e24) || !(e24 < 0.0f)) { std::printf("FAIL: e24=%g\n", e24); ++fail; }
    if (!std::isinf(e0)  || !(e0 < 0.0f))  { std::printf("FAIL: e0=%g\n", e0);   ++fail; }
    if (!std::isinf(enan)|| !(enan < 0.0f)){ std::printf("FAIL: enan=%g\n", enan); ++fail; }
    // NaN lo key MUST map to -inf (0x007fffff), NEVER top bin!
    const uint32_t k_nan = v055_lo_ordkey(std::numeric_limits<float>::quiet_NaN());
    if (k_nan != v055_ordkey(-std::numeric_limits<float>::infinity())) {
        std::printf("FAIL: v055_lo_ordkey(NaN)=0x%08x\n", k_nan);
        ++fail;
    }
    // Check monotonicity across finite floats
    const float vals[] = {-1e6f, -1.0f, -1e-6f, 0.0f, 1e-6f, 1.0f, 42.5f, 1e6f};
    for (float v : vals) {
        const uint32_t k = v055_ordkey(v);
        const float lo16 = v055_safe_lower_edge_from_key(k & 0xffff0000u);
        const float lo24 = v055_safe_lower_edge_from_key(k & 0xffffff00u);
        if (!(lo16 <= v) || !(lo24 <= v)) {
            std::printf("FAIL: monotonicity v=%g lo16=%g lo24=%g\n", v, lo16, lo24);
            ++fail;
        }
    }
    std::printf("[PASS=%s] Test 1: Safe IEEE-754 order-key & -inf/NaN boundary invariants (fail=%d)\n",
                fail == 0 ? "YES" : "NO", fail);
    return fail;
}

static int test_1m_ctx_dpf_and_quad_trees() {
    int fail = 0;
    // Full 1M-ctx block count: nb = 262,144 (1,048,576 tokens!)
    constexpr int kNb1M = 262144;
    constexpr int kWidth = kIdxDefaultWidth;  // 2051

    // Compactly synthesize a realistic 1M-ctx key pool (with rare high-affinity sink/needle blocks
    // plus varied Gaussian-like background) so host test runs in ~1-2 seconds on laptop!
    Rng rng(0x20261229ull);
    std::vector<float> pool_f((size_t)kNb1M * kIdxD);
    // Use 256 basis patterns modulated by per-block scale + per-block spike to get rich full-1M dynamics fast
    float basis[256][kIdxD];
    for (int p = 0; p < 256; ++p) {
        for (int d = 0; d < kIdxD; ++d) basis[p][d] = round_f16(rng.next_f(0.35f));
    }
    for (int b = 0; b < kNb1M; ++b) {
        const int p = b & 255;
        const float scale = ((b % 997) == 0) ? 2.5f : ((b % 131) == 0 ? 1.4f : 0.6f);
        float* dst = &pool_f[(size_t)b * kIdxD];
        for (int d = 0; d < kIdxD; ++d) {
            dst[d] = round_f16(basis[p][d] * scale + ((d == (b & 127)) ? 0.125f : 0.0f));
        }
    }
    std::vector<float> dead(kIdxD);
    for (int d = 0; d < kIdxD; ++d) dead[d] = rng.next_f(0.3f);

    std::vector<float> tree_pool((size_t)32 * kIdxD);
    for (int w = 0; w < 32; ++w) {
        for (int d = 0; d < kIdxD; ++d) tree_pool[(size_t)w * kIdxD + d] = round_f16(rng.next_f(1.2f));
    }

    for (int B : {16, 32}) {
        const int pos0 = (kNb1M - 8) * 4 + 1;  // exercises partial tail & tree-tip blocks near 1M!
        const gx::v045::DynTreeMeta meta = make_synthetic_tree(B, pos0);
        std::vector<float> q_t((size_t)B * kIdxH * kIdxD);
        for (size_t i = 0; i < q_t.size(); ++i) q_t[i] = rng.next_f(0.8f);

        // Compute exact reference scores & exact top-2051 IDs for ALL B queries (incl. qi >= 8!)
        const int b_tree0 = pos0 >> 2;
        std::vector<std::vector<int>> ref_ids(B);
        std::vector<float> sc_buf(kNb1M, 0.0f);
        for (int qi = 0; qi < B; ++qi) {
            const float* qp = &q_t[(size_t)qi * kIdxH * kIdxD];
            const int nkv = pos0 + (int)meta.depth[qi] + 1;
            const int nfull = nkv >> 2;
            const int tailw = nkv & 3;
            for (int b = 0; b < b_tree0; ++b) {
                sc_buf[b] = v055_quad_score_host(&pool_f[(size_t)b * kIdxD], qp);
            }
            for (int b = b_tree0; b < nfull; ++b) {
                const int off = b - b_tree0;
                const int wn = (off >= 0 && off < 5) ? (int)meta.blk_node[qi][off] : -1;
                const float* kp = (wn >= 0) ? &tree_pool[(size_t)wn * kIdxD] : &pool_f[(size_t)b * kIdxD];
                sc_buf[b] = v055_quad_score_host(kp, qp);
            }
            if (tailw != 0) {
                sc_buf[nfull] = v055_quad_score_host(dead.data(), qp) + 1e9f;
            }
            ref_ids[qi] = exact_select_from_scores(sc_buf, nkv, kNb1M, kWidth);
        }

        // Verify QSA_QUAD dead-key tail loop (`for (qi = slot; qi < nq; qi += 8)`) covers qi >= 8!
        int tail_checked = 0;
        for (int slot = 0; slot < 8; ++slot) {
            for (int qi = slot; qi < B; qi += 8) {
                const int nkv = pos0 + (int)meta.depth[qi] + 1;
                if ((nkv & 3) != 0) {
                    const int nfull = nkv >> 2;
                    // Tail block (+1e9) MUST appear in exact selected IDs for every qi (incl. qi >= 8)!
                    const bool found_tail = std::find(ref_ids[qi].begin(), ref_ids[qi].end(), nfull * 4) != ref_ids[qi].end();
                    if (!found_tail) ++fail;
                    ++tail_checked;
                }
            }
        }

        // Run 2 consecutive windows of QSA_DPF at full 1M ctx (`nb = 262,144`)!
        HostDpfSim dpf(kNb1M);
        // Window 1 (cold epoch -> converts all b_tree0 rows, populates list)
        auto ids_w1 = dpf.run_window(pool_f, dead, q_t, B, kWidth, true, &meta, &tree_pool, nullptr);
        const int conv_w1 = dpf.last_converted;
        // Window 2 (warm epoch -> converts <= 1 delta row, filters with tight L(q)!)
        auto ids_w2 = dpf.run_window(pool_f, dead, q_t, B, kWidth, true, &meta, &tree_pool, nullptr);
        const int conv_w2 = dpf.last_converted;
        // Window 3 (warm survivor list from Window 2 -> tight steady-state filtering!)
        auto ids_w3 = dpf.run_window(pool_f, dead, q_t, B, kWidth, true, &meta, &tree_pool, nullptr);

        int diff_w1 = 0, diff_w2 = 0, diff_w3 = 0;
        for (int qi = 0; qi < B; ++qi) {
            if (ids_w1[qi] != ref_ids[qi]) ++diff_w1;
            if (ids_w2[qi] != ref_ids[qi]) ++diff_w2;
            if (ids_w3[qi] != ref_ids[qi]) ++diff_w3;
        }
        const double surv_pct = 100.0 * (double)dpf.list.size() / (double)b_tree0;
        if (diff_w1 != 0 || diff_w2 != 0 || diff_w3 != 0 || conv_w1 != b_tree0 || conv_w2 > 2 || tail_checked < B / 2) {
            ++fail;
        }
        std::printf("[PASS=%s] Test 2 (1M ctx nb=%d, DDTree B=%d): diffs(w1=%d,w2=%d,w3=%d), conv(w1=%d,w2=%d), surv=%zu (%.2f%%), tails=%d\n",
                    (diff_w1 == 0 && diff_w2 == 0 && diff_w3 == 0) ? "YES" : "NO",
                    kNb1M, B, diff_w1, diff_w2, diff_w3, conv_w1, conv_w2, dpf.list.size(), surv_pct, tail_checked);
    }
    return fail;
}

static int test_adversarial_ties_nan_overflow_and_prefilter() {
    int fail = 0;
    constexpr int kNb = 8192;
    constexpr int kWidth = 515;
    constexpr int kNq = 32;  // exercises qi = 0..31 (4 groups of 8 + 2 groups of 16)
    Rng rng(0xdeadbeef1234ull);

    std::vector<float> pool_f((size_t)kNb * kIdxD, 0.0f);
    std::vector<float> dead(kIdxD, 0.25f);
    std::vector<float> q_t((size_t)kNq * kIdxH * kIdxD, 0.0f);

    // Fill blocks with:
    // - Massive exact tie plateau on blocks [1000..2500) (all identical vector -> exact score tie!)
    // - Adversarial NaN block at b = 4000
    // - Adversarial FP16 overflow (>= 65000 norm) block at b = 4001 (large values)
    // - Zero-key block at b = 4002
    // - High-score blocks at b = 17, 7777
    for (int b = 0; b < kNb; ++b) {
        float* dst = &pool_f[(size_t)b * kIdxD];
        if (b >= 1000 && b < 2500) {
            for (int d = 0; d < kIdxD; ++d) dst[d] = round_f16(0.5f);
        } else if (b == 4000) {
            for (int d = 0; d < kIdxD; ++d) dst[d] = (d == 7) ? std::numeric_limits<float>::quiet_NaN() : 0.1f;
        } else if (b == 4001) {
            // norm = sqrt(128) * 6000 = 67882.25 >= 65000 -> forces QSA_PREFILTER ebound = +inf!
            for (int d = 0; d < kIdxD; ++d) dst[d] = round_f16(6000.0f);
        } else if (b == 4002) {
            // all zeros (s == 0 branch)
        } else {
            for (int d = 0; d < kIdxD; ++d) dst[d] = round_f16(rng.next_f(0.4f));
        }
    }
    for (int qi = 0; qi < kNq; ++qi) {
        float* qp = &q_t[(size_t)qi * kIdxH * kIdxD];
        for (int i = 0; i < kIdxH * kIdxD; ++i) {
            // Include one query (qi = 29) with norm >= 65000 to exercise query overflow -> ebound = +inf
            const float sc = (qi == 29) ? 6200.0f : 0.6f;
            qp[i] = (qi == 29) ? sc : rng.next_f(sc);
        }
        // Make qi = 19 have an exact NaN coordinate to exercise s_bad = 1 full-mark path
        if (qi == 19) qp[33] = std::numeric_limits<float>::quiet_NaN();
    }

    // Build linear positions exercising all 4 mod-4 remainders & qi >= 8
    std::vector<int> pos_lin(kNq);
    for (int qi = 0; qi < kNq; ++qi) pos_lin[qi] = (kNb - 64) * 4 + qi;

    // Exact references
    std::vector<std::vector<int>> ref_ids(kNq);
    std::vector<std::vector<float>> ref_sc(kNq, std::vector<float>(kNb, 0.0f));
    for (int qi = 0; qi < kNq; ++qi) {
        const float* qp = &q_t[(size_t)qi * kIdxH * kIdxD];
        const int nkv = pos_lin[qi] + 1;
        const int nfull = nkv >> 2;
        const int tailw = nkv & 3;
        for (int b = 0; b < nfull; ++b) ref_sc[qi][b] = v055_quad_score_host(&pool_f[(size_t)b * kIdxD], qp);
        if (tailw != 0) ref_sc[qi][nfull] = v055_quad_score_host(dead.data(), qp) + 1e9f;
        ref_ids[qi] = exact_select_from_scores(ref_sc[qi], nkv, kNb, kWidth);
    }

    // A) Test QSA_DPF on adversarial ties + NaN + overflow + qi=0..31 (2 windows + rewind reset)
    HostDpfSim dpf(kNb);
    auto dpf_w1 = dpf.run_window(pool_f, dead, q_t, kNq, kWidth, false, nullptr, nullptr, &pos_lin);
    auto dpf_w2 = dpf.run_window(pool_f, dead, q_t, kNq, kWidth, false, nullptr, nullptr, &pos_lin);
    int dpf_diffs = 0;
    for (int qi = 0; qi < kNq; ++qi) {
        if (dpf_w1[qi] != ref_ids[qi]) ++dpf_diffs;
        if (dpf_w2[qi] != ref_ids[qi]) ++dpf_diffs;
    }

    // B) Test `ctl[kDpfCtlW]` rewind reset: mutate pool[500] (below watermark!), reset ctl, verify re-conversion & 0 diffs!
    for (int d = 0; d < kIdxD; ++d) pool_f[(size_t)500 * kIdxD + d] = round_f16(12.0f);
    // Recompute reference after pool mutation
    std::vector<std::vector<int>> ref_after(kNq);
    for (int qi = 0; qi < kNq; ++qi) {
        const float* qp = &q_t[(size_t)qi * kIdxH * kIdxD];
        const int nkv = pos_lin[qi] + 1;
        ref_sc[qi][500] = v055_quad_score_host(&pool_f[(size_t)500 * kIdxD], qp);
        ref_after[qi] = exact_select_from_scores(ref_sc[qi], nkv, kNb, kWidth);
    }
    dpf.reset_ctl_and_bump_epoch();
    if (dpf.ctl[kDpfCtlW] != 0 || dpf.ctl[kDpfCtlCnt] != 0 || dpf.ctl[kDpfCtlSeen] != 0) ++fail;
    auto dpf_rw1 = dpf.run_window(pool_f, dead, q_t, kNq, kWidth, false, nullptr, nullptr, &pos_lin);
    const int conv_after_reset = dpf.last_converted;
    auto dpf_rw2 = dpf.run_window(pool_f, dead, q_t, kNq, kWidth, false, nullptr, nullptr, &pos_lin);
    int rw_diffs = 0;
    for (int qi = 0; qi < kNq; ++qi) {
        if (dpf_rw1[qi] != ref_after[qi]) ++rw_diffs;
        if (dpf_rw2[qi] != ref_after[qi]) ++rw_diffs;
    }
    if (conv_after_reset < kNb - 64) ++fail;

    // C) Test QSA_PREFILTER (FP16 approx + Cauchy-Schwarz ebound + >=65000 -> +inf + 2x12-bit L(q) + exact rescore)
    // Remove NaN from qi=19? NO — keep NaN in qi=19 AND b=4000 AND >=65000 in qi=29 & b=4001!
    std::vector<float> kn(kNb, 0.0f);
    for (int b = 0; b < kNb; ++b) {
        float ss = 0.0f;
        for (int d = 0; d < kIdxD; ++d) ss = std::fma(pool_f[(size_t)b * kIdxD + d], pool_f[(size_t)b * kIdxD + d], ss);
        kn[b] = std::sqrt(ss);
    }
    std::vector<float> qn(kNq * kIdxH, 0.0f);
    for (int qi = 0; qi < kNq; ++qi) {
        for (int h = 0; h < kIdxH; ++h) {
            const float* qp = &q_t[(size_t)qi * kIdxH * kIdxD + h * kIdxD];
            float ss = 0.0f;
            for (int d = 0; d < kIdxD; ++d) ss = std::fma(qp[d], qp[d], ss);
            qn[qi * kIdxH + h] = std::sqrt(ss);
        }
    }
    // Check explicit >=65000 overflow triggers +inf bound
    const float eb_ovf_k = v055_pf_ebound(qn[0], qn[1], qn[2], qn[3], kn[4001]);
    const float eb_ovf_q = v055_pf_ebound(qn[29 * 4 + 0], qn[29 * 4 + 1], qn[29 * 4 + 2], qn[29 * 4 + 3], kn[10]);
    if (!std::isinf(eb_ovf_k) || !(eb_ovf_k > 0.0f)) ++fail;
    if (!std::isinf(eb_ovf_q) || !(eb_ovf_q > 0.0f)) ++fail;

    // Simulate 1-WMMA FP16 approx + 2x12-bit radix L(q) + per-16-query mark + exact rescore + topk
    int pf_diffs = 0;
    for (int g = 0; g < kNq / 16; ++g) {
        const int q0 = g * 16;
        std::vector<std::vector<float>> sapx(16, std::vector<float>(kNb, 0.0f));
        std::vector<float> L_q(16, -std::numeric_limits<float>::infinity());
        for (int j = 0; j < 16; ++j) {
            const int qi = q0 + j;
            const float* qp = &q_t[(size_t)qi * kIdxH * kIdxD];
            const int nkv = pos_lin[qi] + 1;
            const int nfull = nkv >> 2;
            const int tailw = nkv & 3;
            float q16[kIdxH * kIdxD];
            for (int i = 0; i < kIdxH * kIdxD; ++i) q16[i] = round_f16(qp[i]);
            for (int b = 0; b < nfull; ++b) {
                float s = 0.0f;
                for (int h = 0; h < kIdxH; ++h) {
                    float d_acc = 0.0f;
                    for (int k = 0; k < kIdxD; ++k) {
                        d_acc = std::fma(q16[h * kIdxD + k], pool_f[(size_t)b * kIdxD + k], d_acc);
                    }
                    s += (d_acc > 0.0f) ? d_acc : 0.0f;
                }
                sapx[j][b] = s;
            }
            if (tailw != 0) sapx[j][nfull] = ref_sc[qi][nfull];

            // 2x 12-bit radix lower bound L(q)
            uint32_t prefix = 0u;
            int above = 0;
            for (int pass = 0; pass < 2; ++pass) {
                const int shift = (pass == 0) ? 20 : 8;
                int hist[4096] = {};
                const int total_b = nfull + (tailw ? 1 : 0);
                for (int b = 0; b < total_b; ++b) {
                    const bool is_tail = (b == nfull);
                    const int w = is_tail ? tailw : kIdxR;
                    const uint32_t kk = is_tail
                        ? v055_lo_ordkey(sapx[j][b])
                        : v055_lo_ordkey(sapx[j][b] - v055_pf_ebound(qn[qi*4+0], qn[qi*4+1], qn[qi*4+2], qn[qi*4+3], kn[b]));
                    if (pass == 0 || (kk >> 20) == (prefix >> 20)) hist[(kk >> shift) & 4095u] += w;
                }
                int chosen = 0;
                for (int d = 4095; d >= 0; --d) {
                    if (above + hist[d] >= kWidth) { chosen = d; break; }
                    above += hist[d];
                }
                prefix |= (uint32_t)chosen << shift;
            }
            L_q[j] = v055_safe_lower_edge_from_key(prefix);
        }

        std::vector<int> grp_list;
        for (int b = 0; b < kNb; ++b) {
            bool cand = false;
            for (int j = 0; j < 16 && !cand; ++j) {
                const int qi = q0 + j;
                const int nfull = (pos_lin[qi] + 1) >> 2;
                if (b >= nfull) continue;
                const float hi = sapx[j][b] + v055_pf_ebound(qn[qi*4+0], qn[qi*4+1], qn[qi*4+2], qn[qi*4+3], kn[b]);
                if (!(hi < L_q[j])) cand = true;
            }
            if (cand) grp_list.push_back(b);
        }

        // Exact rescore of grp_list + exact topk vs ref_after
        for (int j = 0; j < 16; ++j) {
            const int qi = q0 + j;
            const int nkv = pos_lin[qi] + 1;
            auto pf_ids = dpf_select_from_list(ref_sc[qi], grp_list, kNb, false, nkv, kNb, kWidth);
            if (pf_ids != ref_after[qi]) ++pf_diffs;
        }
    }

    if (dpf_diffs != 0 || rw_diffs != 0 || pf_diffs != 0) ++fail;
    std::printf("[PASS=%s] Test 3 (Adversarial ties/NaN/overflow>=65000/rewind/prefilter, B=%d): dpf_diffs=%d rw_diffs=%d pf_diffs=%d conv_reset=%d\n",
                (dpf_diffs == 0 && rw_diffs == 0 && pf_diffs == 0 && fail == 0) ? "YES" : "NO",
                kNq, dpf_diffs, rw_diffs, pf_diffs, conv_after_reset);
    return fail;
}

}  // namespace

int main() {
    int fail = 0;
    fail += test_safe_lower_edge_boundaries();
    fail += test_1m_ctx_dpf_and_quad_trees();
    fail += test_adversarial_ties_nan_overflow_and_prefilter();
    std::printf("\nHOST_UNIT_V055_P2_QSA_BOUND: %s (fail=%d)\n", fail == 0 ? "PASS" : "FAIL", fail);
    return (fail == 0) ? 0 : 1;
}
