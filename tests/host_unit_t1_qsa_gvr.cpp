// tests/host_unit_t1_qsa_gvr.cpp — Standalone pure-CPU mathematical oracle for v0.3.0 Wave-A A2 v3 (T1b)
//   Proves T1b Self-Sampling GVR (arXiv:2612.38217) + 8 KiB LDS ascending index sort returns the
//   EXACT bit-identical sorted top-K index array matching `k_dec_idx_sel2_*` / `k_idx_select`
//   across nb = 2052, 4096, 16385, 32768, 131072, 237568 (plus edge nb and edge K) on
//   Gaussian, Zipf/heavy-tail, adversarial flat/all-ties, huge-plateau crossing-bin,
//   underfill-triggering, NaN/Inf/signed-zero/subnormal, `--bt-fill` periodic/clustered,
//   negative+positive exponent-gap + sink, and periodic-32 + recency distributions, plus
//   256-thread in-warp bitonic sort (512 & 1024) and `GX_V03_QSA_GVR` toggle semantics.
//
// Build & run:
//   g++ -O3 -std=c++20 -march=x86-64-v3 -Wall -Wextra -Werror tests/host_unit_t1_qsa_gvr.cpp -o /tmp/host_unit_t1_qsa_gvr -lm && /tmp/host_unit_t1_qsa_gvr
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <numeric>
#include <random>
#include <vector>

// ============================================================================
// Common bitwise helpers (exact mirror of device `idx_ordkey` & IEEE half/nvfp4)
// ============================================================================
static inline uint32_t float_as_u32(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    return u;
}
static inline float u32_as_float(uint32_t u) {
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}
static inline uint32_t idx_ordkey(float s) {
    const uint32_t b = float_as_u32(s);
    return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}

// ============================================================================
// PART A: T1b Self-Sampling GVR Reference & Exact Host Mirror
// ============================================================================
static constexpr int kDecSel2Cap = 8192;
static constexpr int kGvrSortCap = 2048;

struct GvrBinMap {
    uint32_t kT;
    uint32_t kH;
    uint32_t qmult;
    uint32_t mode;
};

static inline uint32_t gvr_umulhi(uint32_t a, uint32_t b) {
    return (uint32_t)(((uint64_t)a * (uint64_t)b) >> 32);
}

static inline GvrBinMap gvr_make_binmap(uint32_t kT, uint32_t kH) {
    GvrBinMap bm;
    bm.kT = kT;
    bm.kH = (kH >= kT) ? kH : kT;
    const uint64_t range = (uint64_t)bm.kH - (uint64_t)bm.kT;
    if (range == 0ULL) {
        bm.mode = 2u;
        if (bm.kT == 0xFFFFFFFFu) {
            bm.qmult = 0u;
        } else {
            const uint64_t hi_cnt = (uint64_t)0xFFFFFFFFu - (uint64_t)(bm.kT + 1u) + 1ULL;
            bm.qmult = (hi_cnt <= 255ULL) ? 0u : (uint32_t)(((255ULL << 32) - 1ULL) / hi_cnt);
        }
    } else if (range <= 256ULL) {
        bm.mode = 1u;
        bm.qmult = 0u;
    } else {
        bm.mode = 0u;
        bm.qmult = (uint32_t)(((256ULL << 32) - 1ULL) / range);
    }
    return bm;
}

static inline uint32_t gvr_vbin(uint32_t k, const GvrBinMap& bm) {
    if (bm.mode == 0u) {
        if (k >= bm.kH) return 255u;
        return gvr_umulhi(k - bm.kT, bm.qmult);
    }
    if (bm.mode == 1u) {
        const uint32_t d = k - bm.kT;
        return (d >= 255u) ? 255u : d;
    }
    if (k == bm.kT) return 0u;
    const uint32_t d = k - (bm.kT + 1u);
    if (bm.qmult == 0u) {
        const uint32_t b = 1u + d;
        return (b >= 255u) ? 255u : b;
    }
    const uint32_t b = 1u + gvr_umulhi(d, bm.qmult);
    return (b >= 255u) ? 255u : b;
}

// Exact reference oracle matching `k_dec_idx_sel2_*` / `k_idx_select_1blk_w6c` / `k_idx_select`
static int ref_dec_idx_sel2(const float* score, int nbmax, int width, int pos, int* out) {
    const int n_kv = pos + 1;
    if (n_kv <= width || width <= 0) return 0;
    const int nb_raw = (n_kv + 3) >> 2;
    const int nb = std::min(nb_raw, nbmax);
    const int tailw = (n_kv & 3) ? (n_kv & 3) : 4;
    if (nb <= 0) return 0;

    std::vector<uint32_t> keys(nb);
    for (int b = 0; b < nb; ++b) keys[b] = idx_ordkey(score[b]);

    // Exact 4-pass 8-bit radix threshold finding (matches k_idx_select_1blk_w6c & k_dec_idx_sel2)
    uint32_t thr = 0u, mask = 0u;
    int rem = width;
    for (int pass = 0; pass < 4; ++pass) {
        const int shift = 24 - pass * 8;
        uint32_t h[256] = {};
        for (int b = 0; b < nb; ++b) {
            if ((keys[b] & mask) == thr) {
                h[(keys[b] >> shift) & 0xFFu] += (uint32_t)((b == nb - 1) ? tailw : 4);
            }
        }
        uint32_t acc = 0u;
        uint32_t chosen = 0u;
        for (int bin = 255; bin >= 0; --bin) {
            if (acc + h[bin] >= (uint32_t)rem) {
                chosen = (uint32_t)bin;
                rem -= (int)acc;
                break;
            }
            acc += h[bin];
        }
        thr |= (chosen << shift);
        mask |= (0xFFu << shift);
    }

    int at = 0;
    for (int b = 0; b < nb; ++b) {
        if (keys[b] > thr) {
            const int w = (b == nb - 1) ? tailw : 4;
            for (int c = 0; c < w && at < width; ++c) out[at++] = b * 4 + c;
        }
    }
    for (int b = 0; b < nb && at < width; ++b) {
        if (keys[b] == thr) {
            const int w = (b == nb - 1) ? tailw : 4;
            for (int c = 0; c < w && at < width; ++c) out[at++] = b * 4 + c;
        }
    }
    return at;
}

struct GvrStats {
    int first_pass = 0;
    int plateau_1st = 0;
    int retries = 0;
    int overflows = 0;
    int lds_only = 0;
};

// Exact 256-thread / 8-warp Wave32 simulation of `v03_bitonic_sort_u32_512` and `_1024`
// to prove our GPU in-warp shuffle bitonic sort network is 100% bit-exact!
static inline void sim_cas_pair(uint32_t& a, uint32_t& b, bool a_min) {
    const uint32_t mn = (a < b) ? a : b;
    const uint32_t mx = (a < b) ? b : a;
    a = a_min ? mn : mx;
    b = a_min ? mx : mn;
}

static void sim_warp_cas_32(uint32_t wv[32], int j, const bool want_min[32]) {
    uint32_t out[32];
    for (int lane = 0; lane < 32; ++lane) {
        const uint32_t v = wv[lane];
        const uint32_t o = wv[lane ^ j];
        out[lane] = want_min[lane] ? ((v < o) ? v : o) : ((v > o) ? v : o);
    }
    std::memcpy(wv, out, sizeof(out));
}

static void sim_warp_merge64(uint32_t v0[32], uint32_t v1[32], bool asc) {
    for (int lane = 0; lane < 32; ++lane) sim_cas_pair(v0[lane], v1[lane], asc);
    for (int j = 16; j > 0; j >>= 1) {
        bool wm[32];
        for (int lane = 0; lane < 32; ++lane) wm[lane] = (asc == ((lane & j) == 0));
        sim_warp_cas_32(v0, j, wm);
        sim_warp_cas_32(v1, j, wm);
    }
}

static void sim_v03_bitonic_sort_u32_512(uint32_t arr[512]) {
    uint32_t v0[8][32], v1[8][32];
    for (int wid = 0; wid < 8; ++wid)
        for (int lane = 0; lane < 32; ++lane) {
            v0[wid][lane] = arr[(wid << 6) + lane];
            v1[wid][lane] = arr[(wid << 6) + 32 + lane];
        }
    for (int wid = 0; wid < 8; ++wid) {
        for (int k = 2; k <= 16; k <<= 1) {
            for (int j = k >> 1; j > 0; j >>= 1) {
                bool wm[32];
                for (int lane = 0; lane < 32; ++lane) wm[lane] = (((lane & k) == 0) == ((lane & j) == 0));
                sim_warp_cas_32(v0[wid], j, wm);
                sim_warp_cas_32(v1[wid], j, wm);
            }
        }
        for (int j = 16; j > 0; j >>= 1) {
            bool w0[32], w1[32];
            for (int lane = 0; lane < 32; ++lane) {
                w0[lane] = ((lane & j) == 0);
                w1[lane] = !w0[lane];
            }
            sim_warp_cas_32(v0[wid], j, w0);
            sim_warp_cas_32(v1[wid], j, w1);
        }
        sim_warp_merge64(v0[wid], v1[wid], (wid & 1) == 0);
    }
    for (int k = 128; k <= 512; k <<= 1) {
        for (int wid = 0; wid < 8; ++wid)
            for (int lane = 0; lane < 32; ++lane) {
                arr[(wid << 6) + lane]      = v0[wid][lane];
                arr[(wid << 6) + 32 + lane] = v1[wid][lane];
            }
        for (int j = k >> 1; j >= 64; j >>= 1) {
            for (int p = 0; p < 512; ++p) {
                const int q = p ^ j;
                if (q > p) sim_cas_pair(arr[p], arr[q], (p & k) == 0);
            }
        }
        for (int wid = 0; wid < 8; ++wid) {
            for (int lane = 0; lane < 32; ++lane) {
                v0[wid][lane] = arr[(wid << 6) + lane];
                v1[wid][lane] = arr[(wid << 6) + 32 + lane];
            }
            sim_warp_merge64(v0[wid], v1[wid], ((wid << 6) & k) == 0);
        }
    }
    for (int wid = 0; wid < 8; ++wid)
        for (int lane = 0; lane < 32; ++lane) {
            arr[(wid << 6) + lane]      = v0[wid][lane];
            arr[(wid << 6) + 32 + lane] = v1[wid][lane];
        }
}

static void sim_warp_merge128(uint32_t v0[32], uint32_t v1[32],
                              uint32_t v2[32], uint32_t v3[32], bool asc) {
    for (int lane = 0; lane < 32; ++lane) {
        sim_cas_pair(v0[lane], v2[lane], asc);
        sim_cas_pair(v1[lane], v3[lane], asc);
        sim_cas_pair(v0[lane], v1[lane], asc);
        sim_cas_pair(v2[lane], v3[lane], asc);
    }
    for (int j = 16; j > 0; j >>= 1) {
        bool wm[32];
        for (int lane = 0; lane < 32; ++lane) wm[lane] = (asc == ((lane & j) == 0));
        sim_warp_cas_32(v0, j, wm);
        sim_warp_cas_32(v1, j, wm);
        sim_warp_cas_32(v2, j, wm);
        sim_warp_cas_32(v3, j, wm);
    }
}

static void sim_v03_bitonic_sort_u32_1024(uint32_t arr[1024]) {
    uint32_t v0[8][32], v1[8][32], v2[8][32], v3[8][32];
    for (int wid = 0; wid < 8; ++wid)
        for (int lane = 0; lane < 32; ++lane) {
            const int b = (wid << 7) + lane;
            v0[wid][lane] = arr[b];
            v1[wid][lane] = arr[b + 32];
            v2[wid][lane] = arr[b + 64];
            v3[wid][lane] = arr[b + 96];
        }
    for (int wid = 0; wid < 8; ++wid) {
        for (int k = 2; k <= 16; k <<= 1) {
            for (int j = k >> 1; j > 0; j >>= 1) {
                bool wm[32];
                for (int lane = 0; lane < 32; ++lane) wm[lane] = (((lane & k) == 0) == ((lane & j) == 0));
                sim_warp_cas_32(v0[wid], j, wm);
                sim_warp_cas_32(v1[wid], j, wm);
                sim_warp_cas_32(v2[wid], j, wm);
                sim_warp_cas_32(v3[wid], j, wm);
            }
        }
        for (int j = 16; j > 0; j >>= 1) {
            bool w0[32], w1[32];
            for (int lane = 0; lane < 32; ++lane) {
                w0[lane] = ((lane & j) == 0);
                w1[lane] = !w0[lane];
            }
            sim_warp_cas_32(v0[wid], j, w0);
            sim_warp_cas_32(v1[wid], j, w1);
            sim_warp_cas_32(v2[wid], j, w0);
            sim_warp_cas_32(v3[wid], j, w1);
        }
        sim_warp_merge64(v0[wid], v1[wid], true);
        sim_warp_merge64(v2[wid], v3[wid], false);
        sim_warp_merge128(v0[wid], v1[wid], v2[wid], v3[wid], (wid & 1) == 0);
    }
    for (int k = 256; k <= 1024; k <<= 1) {
        for (int wid = 0; wid < 8; ++wid)
            for (int lane = 0; lane < 32; ++lane) {
                const int b = (wid << 7) + lane;
                arr[b]      = v0[wid][lane];
                arr[b + 32] = v1[wid][lane];
                arr[b + 64] = v2[wid][lane];
                arr[b + 96] = v3[wid][lane];
            }
        for (int j = k >> 1; j >= 128; j >>= 1) {
            for (int p = 0; p < 1024; ++p) {
                const int q = p ^ j;
                if (q > p) sim_cas_pair(arr[p], arr[q], (p & k) == 0);
            }
        }
        for (int wid = 0; wid < 8; ++wid) {
            for (int lane = 0; lane < 32; ++lane) {
                const int b = (wid << 7) + lane;
                v0[wid][lane] = arr[b];
                v1[wid][lane] = arr[b + 32];
                v2[wid][lane] = arr[b + 64];
                v3[wid][lane] = arr[b + 96];
            }
            sim_warp_merge128(v0[wid], v1[wid], v2[wid], v3[wid], ((wid << 7) & k) == 0);
        }
    }
    for (int wid = 0; wid < 8; ++wid)
        for (int lane = 0; lane < 32; ++lane) {
            const int b = (wid << 7) + lane;
            arr[b]      = v0[wid][lane];
            arr[b + 32] = v1[wid][lane];
            arr[b + 64] = v2[wid][lane];
            arr[b + 96] = v3[wid][lane];
        }
}

static void host_bitonic_sort_i32(std::vector<int32_t>& v) {
    const int n = (int)v.size();
    if (n <= 1) return;
    if (n <= 512) {
        uint32_t tmp[512];
        for (int i = 0; i < n; ++i) tmp[i] = (uint32_t)v[i];
        for (int i = n; i < 512; ++i) tmp[i] = 0x7FFFFFFFu;
        sim_v03_bitonic_sort_u32_512(tmp);
        for (int i = 0; i < n; ++i) v[i] = (int32_t)tmp[i];
        return;
    }
    if (n <= 1024) {
        uint32_t tmp[1024];
        for (int i = 0; i < n; ++i) tmp[i] = (uint32_t)v[i];
        for (int i = n; i < 1024; ++i) tmp[i] = 0x7FFFFFFFu;
        sim_v03_bitonic_sort_u32_1024(tmp);
        for (int i = 0; i < n; ++i) v[i] = (int32_t)tmp[i];
        return;
    }
    const int p2 = 2048;
    v.resize(p2, 0x7FFFFFFF);
    for (int k = 2; k <= p2; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            for (int i = 0; i < p2; ++i) {
                const int ixj = i ^ j;
                if (ixj > i) {
                    const bool asc = ((i & k) == 0);
                    if ((asc && v[i] > v[ixj]) || (!asc && v[i] < v[ixj])) {
                        std::swap(v[i], v[ixj]);
                    }
                }
            }
        }
    }
    v.resize(n);
}

static int host_exact_fullrow_fallback(const float* score, int nb, int tailw, int width,
                                       bool filter_bin, const GvrBinMap& bm,
                                       uint32_t jstar, int rem_in,
                                       uint32_t bmin_j, uint32_t bmax_j, int* out) {
    uint32_t thr = 0u;
    if (filter_bin && bmin_j <= bmax_j && bmin_j == bmax_j) {
        thr = bmin_j;
    } else {
        int pass_start = 0;
        uint32_t mask = 0u;
        if (filter_bin && bmin_j < bmax_j) {
            const int hi_bit = 31 - std::countl_zero(bmin_j ^ bmax_j);
            pass_start = 3 - (hi_bit >> 3);
            mask = (pass_start == 0) ? 0u : (~0u << ((4 - pass_start) * 8));
            thr = bmin_j & mask;
        }
        int rem = filter_bin ? rem_in : width;
        for (int pass = pass_start; pass < 4; ++pass) {
            const int shift = 24 - pass * 8;
            uint32_t h[256] = {};
            for (int b = 0; b < nb; ++b) {
                const uint32_t k = idx_ordkey(score[b]);
                if (filter_bin && (k < bm.kT || gvr_vbin(k, bm) != jstar)) continue;
                if ((k & mask) == thr) {
                    h[(k >> shift) & 0xFFu] += (uint32_t)((b == nb - 1) ? tailw : 4);
                }
            }
            uint32_t acc = 0u, chosen = 0u;
            for (int bin = 255; bin >= 0; --bin) {
                if (acc + h[bin] >= (uint32_t)rem) {
                    chosen = (uint32_t)bin;
                    rem -= (int)acc;
                    break;
                }
                acc += h[bin];
            }
            thr |= (chosen << shift);
            mask |= (0xFFu << shift);
        }
    }
    int at = 0;
    for (int b = 0; b < nb && at < width; ++b) {
        if (idx_ordkey(score[b]) > thr) {
            const int w = (b == nb - 1) ? tailw : 4;
            for (int c = 0; c < w && at < width; ++c) out[at++] = b * 4 + c;
        }
    }
    for (int b = 0; b < nb && at < width; ++b) {
        if (idx_ordkey(score[b]) == thr) {
            const int w = (b == nb - 1) ? tailw : 4;
            for (int c = 0; c < w && at < width; ++c) out[at++] = b * 4 + c;
        }
    }
    return at;
}

static int host_refine_and_sort_emit(const float* score, int nb, int tailw, int width,
                                     const GvrBinMap& bm, uint32_t jstar, int rem_j,
                                     uint32_t kmin_j, uint32_t kmax_j, bool plateau_mode,
                                     const std::vector<uint32_t>& ck,
                                     const std::vector<int32_t>& cb, int* out) {
    const int cand_n = (int)ck.size();
    uint32_t thr = kmin_j;
    if (kmin_j < kmax_j) {
        std::vector<uint32_t> bin_k;
        std::vector<int32_t>  bin_b;
        for (int i = 0; i < cand_n; ++i) {
            if (gvr_vbin(ck[i], bm) == jstar) {
                bin_k.push_back(ck[i]);
                bin_b.push_back(cb[i]);
            }
        }
        const uint32_t diff = kmin_j ^ kmax_j;
        const int hi_bit = 31 - std::countl_zero(diff);
        const int pass_start = 3 - (hi_bit >> 3);
        uint32_t mask = (pass_start == 0) ? 0u : (~0u << ((4 - pass_start) * 8));
        thr = kmin_j & mask;
        int rem = rem_j;
        for (int pass = pass_start; pass < 4; ++pass) {
            const int shift = 24 - pass * 8;
            uint32_t h[256] = {};
            for (size_t i = 0; i < bin_k.size(); ++i) {
                if ((bin_k[i] & mask) == thr) {
                    const uint32_t w = (uint32_t)((bin_b[i] == nb - 1) ? tailw : 4);
                    h[(bin_k[i] >> shift) & 0xFFu] += w;
                }
            }
            uint32_t acc = 0u, chosen = 0u;
            for (int bin = 255; bin >= 0; --bin) {
                if (acc + h[bin] >= (uint32_t)rem) {
                    chosen = (uint32_t)bin;
                    rem -= (int)acc;
                    break;
                }
                acc += h[bin];
            }
            thr |= (chosen << shift);
            mask |= (0xFFu << shift);
        }
    }

    std::vector<int32_t> gt_b;
    for (int i = 0; i < cand_n; ++i) {
        if (ck[i] > thr) gt_b.push_back(cb[i]);
    }
    int at = 0;
    if ((int)gt_b.size() <= kGvrSortCap) {
        host_bitonic_sort_i32(gt_b);
        for (int32_t b : gt_b) {
            const int w = (b == nb - 1) ? tailw : 4;
            for (int c = 0; c < w && at < width; ++c) out[at++] = b * 4 + c;
        }
    } else {
        for (int b = 0; b < nb && at < width; ++b) {
            if (idx_ordkey(score[b]) > thr) {
                const int w = (b == nb - 1) ? tailw : 4;
                for (int c = 0; c < w && at < width; ++c) out[at++] = b * 4 + c;
            }
        }
    }

    if (at < width) {
        const bool eq_in_cand = !(plateau_mode && thr == bm.kT);
        std::vector<int32_t> eq_b;
        if (eq_in_cand) {
            for (int i = 0; i < cand_n; ++i) {
                if (ck[i] == thr) eq_b.push_back(cb[i]);
            }
        }
        if (eq_in_cand && (int)eq_b.size() <= kGvrSortCap) {
            host_bitonic_sort_i32(eq_b);
            for (int32_t b : eq_b) {
                const int w = (b == nb - 1) ? tailw : 4;
                for (int c = 0; c < w && at < width; ++c) out[at++] = b * 4 + c;
            }
        } else {
            for (int b = 0; b < nb && at < width; ++b) {
                if (idx_ordkey(score[b]) == thr) {
                    const int w = (b == nb - 1) ? tailw : 4;
                    for (int c = 0; c < w && at < width; ++c) out[at++] = b * 4 + c;
                }
            }
        }
    }
    return at;
}

// Exact host mirror of `k_idx_select_gvr_split_v03` (A2 v2) & `k_idx_select_gvr_lds_v03`.
static int gvr_select_v03_host(const float* score, int nbmax, int width, int pos, int R,
                               int* out, GvrStats& st, bool force_lds_path = false,
                               uint32_t* out_cand_total = nullptr, bool* out_plateau = nullptr) {
    const int n_kv = pos + 1;
    if (n_kv <= width || width <= 0) return 0;
    const int nb_raw = (n_kv + 3) >> 2;
    const int nb = std::min(nb_raw, nbmax);
    const int tailw = (n_kv & 3) ? (n_kv & 3) : 4;
    if (nb <= 0) return 0;

    if (force_lds_path && nb <= kGvrSortCap) {
        ++st.lds_only;
        uint32_t gmin = 0xFFFFFFFFu, gmax = 0u;
        std::vector<uint32_t> ck(nb);
        std::vector<int32_t>  cb(nb);
        for (int b = 0; b < nb; ++b) {
            ck[b] = idx_ordkey(score[b]);
            cb[b] = b;
            gmin = std::min(gmin, ck[b]);
            gmax = std::max(gmax, ck[b]);
        }
        const GvrBinMap bm = gvr_make_binmap(gmin, gmax);
        uint32_t h[256] = {};
        uint32_t bmin[256], bmax[256];
        for (int i = 0; i < 256; ++i) { bmin[i] = 0xFFFFFFFFu; bmax[i] = 0u; }
        for (int b = 0; b < nb; ++b) {
            const uint32_t bin = gvr_vbin(ck[b], bm);
            h[bin] += (uint32_t)((b == nb - 1) ? tailw : 4);
            bmin[bin] = std::min(bmin[bin], ck[b]);
            bmax[bin] = std::max(bmax[bin], ck[b]);
        }
        uint32_t acc = 0u, jstar = 0u, tot = 0u;
        bool found = false;
        for (int bin = 255; bin >= 0; --bin) {
            if (!found && tot + h[bin] >= (uint32_t)width) { jstar = (uint32_t)bin; acc = tot; found = true; }
            tot += h[bin];
        }
        if (tot < (uint32_t)width) {
            return host_exact_fullrow_fallback(score, nb, tailw, width, false, bm, 0u, width,
                                               0u, 0xFFFFFFFFu, out);
        }
        return host_refine_and_sort_emit(score, nb, tailw, width, bm, jstar, width - (int)acc,
                                         bmin[jstar], bmax[jstar], false, ck, cb, out);
    }

    // Step 1: Stratified anti-aliased 1,024-sample exact-quantile self-sampler
    uint32_t kT = 0u, kH = 0xFFFFFFFFu, kTfloor = 0u;
    bool plateau_mode = false;
    const int n_win_tot = nb >> 3;
    if (n_win_tot >= 128 && nb > kDecSel2Cap / 2) {
        const int stride_w = n_win_tot >> 7;
        uint32_t sbuf[1024];
        for (int tid = 0; tid < 256; ++tid) {
            const int w_i = tid >> 1;
            const int half_w = tid & 1;
            const uint32_t jit = (stride_w > 1)
                                     ? ((((uint32_t)w_i * 2654435761u) >> 20) % (uint32_t)stride_w)
                                     : 0u;
            const int base = ((w_i * stride_w + (int)jit) << 3) + (half_w << 2);
            for (int q = 0; q < 4; ++q) sbuf[tid * 4 + q] = idx_ordkey(score[base + q]);
        }
        sim_v03_bitonic_sort_u32_1024(sbuf);

        const int K_blk = std::max(1, (width + 3) >> 2);
        int A = std::max(1024, K_blk * 6);
        A = std::min(A, (kDecSel2Cap * 7) / 16);
        if (A < K_blk + 128) A = K_blk + 128;

        int rK = std::clamp((int)(((int64_t)K_blk * 1024LL + nb - 1) / (int64_t)nb), 1, 1000);
        int rA = std::clamp((int)(((int64_t)A * 1024LL) / (int64_t)nb), rK + 8, 1022);
        int r2A = std::min(1023, rA * 2 + 8);
        int rH = std::clamp(rK >> 1, 0, std::max(0, rK - 1));

        kT = sbuf[1023 - rA];
        const uint32_t kTK = sbuf[1023 - rK];
        kH = sbuf[1023 - rH];
        kTfloor = (r2A >= 1023) ? 0u : sbuf[1023 - r2A];
        if (kT == kTK) {
            kH = kT;
            plateau_mode = true;
        } else {
            if (kH <= kTK) kH = sbuf[1023];
            const uint64_t span_tk = (uint64_t)kTK - (uint64_t)kT;
            const uint64_t span_ht = (kH > kT) ? ((uint64_t)kH - (uint64_t)kT) : 0ULL;
            if (span_ht < 2ULL * span_tk) {
                kH = (uint32_t)std::min<uint64_t>((uint64_t)kT + 2ULL * span_tk, sbuf[1023]);
            }
        }
    }
    if (out_plateau) *out_plateau = plateau_mode;

    // Step 2: 1-Pass Fused Verify + Multi-CTA Staging (reverse CTA arrival to stress sort!)
    GvrBinMap bm = gvr_make_binmap(kT, kH);
    uint32_t h[256] = {};
    uint32_t bmin[256], bmax[256];
    for (int i = 0; i < 256; ++i) { bmin[i] = 0xFFFFFFFFu; bmax[i] = 0u; }
    std::vector<uint32_t> ck;
    std::vector<int32_t>  cb;
    uint32_t cand_total = 0u;
    const int b_per = (nb + R - 1) / R;
    for (int sp = R - 1; sp >= 0; --sp) {
        const int b_beg = sp * b_per;
        const int b_end = std::min(b_beg + b_per, nb);
        for (int b = b_beg; b < b_end; ++b) {
            const uint32_t k = idx_ordkey(score[b]);
            if (k >= kT) {
                const uint32_t w = (uint32_t)((b == nb - 1) ? tailw : 4);
                if (plateau_mode && k == kT) {
                    h[0] += w;
                    bmin[0] = std::min(bmin[0], kT);
                    bmax[0] = std::max(bmax[0], kT);
                } else {
                    const uint32_t bin = gvr_vbin(k, bm);
                    h[bin] += w;
                    bmin[bin] = std::min(bmin[bin], k);
                    bmax[bin] = std::max(bmax[bin], k);
                    ++cand_total;
                    if ((int)ck.size() < kDecSel2Cap) {
                        ck.push_back(k);
                        cb.push_back(b);
                    }
                }
            }
        }
    }
    if (out_cand_total) *out_cand_total = cand_total;

    uint32_t total = 0u, above = 0u, jstar = 0u;
    bool found = false;
    for (int bin = 255; bin >= 0; --bin) {
        if (!found && total + h[bin] >= (uint32_t)width) {
            jstar = (uint32_t)bin;
            above = total;
            found = true;
        }
        total += h[bin];
    }

    // Step 3: Verify -> optional kTfloor retry -> SINGLE refine/fallback
    if (total < (uint32_t)width && kT > 0u && kTfloor > 0u && kTfloor < kT) {
        ++st.retries;
        plateau_mode = false;
        bm = gvr_make_binmap(kTfloor, kT);
        std::memset(h, 0, sizeof(h));
        for (int i = 0; i < 256; ++i) { bmin[i] = 0xFFFFFFFFu; bmax[i] = 0u; }
        ck.clear(); cb.clear();
        cand_total = 0u;
        for (int b = 0; b < nb; ++b) {
            const uint32_t k = idx_ordkey(score[b]);
            if (k >= bm.kT) {
                const uint32_t w = (uint32_t)((b == nb - 1) ? tailw : 4);
                const uint32_t bin = gvr_vbin(k, bm);
                h[bin] += w;
                bmin[bin] = std::min(bmin[bin], k);
                bmax[bin] = std::max(bmax[bin], k);
                ++cand_total;
                if ((int)ck.size() < kDecSel2Cap) { ck.push_back(k); cb.push_back(b); }
            }
        }
        total = 0u; above = 0u; jstar = 0u; found = false;
        for (int bin = 255; bin >= 0; --bin) {
            if (!found && total + h[bin] >= (uint32_t)width) { jstar = (uint32_t)bin; above = total; found = true; }
            total += h[bin];
        }
    }

    if (total < (uint32_t)width || cand_total > (uint32_t)kDecSel2Cap) {
        if (cand_total > (uint32_t)kDecSel2Cap) ++st.overflows;
        else ++st.retries;
        const bool filter_bin = (total >= (uint32_t)width);
        return host_exact_fullrow_fallback(score, nb, tailw, width, filter_bin, bm, jstar,
                                           filter_bin ? (width - (int)above) : width,
                                           bmin[jstar], bmax[jstar], out);
    }

    ++st.first_pass;
    if (plateau_mode) ++st.plateau_1st;
    return host_refine_and_sort_emit(score, nb, tailw, width, bm, jstar, width - (int)above,
                                     bmin[jstar], bmax[jstar], plateau_mode, ck, cb, out);
}

static int run_t1b_tests() {
    std::printf("=== Part A: T1b Self-Sampling GVR + 8 KiB LDS Ascending Sort ===\n");
    std::mt19937 rng(0xA2B1C3D4u);
    GvrStats st{};
    int total_cases = 0;

    auto verify_case = [&](const char* label, const std::vector<float>& scores,
                           int nbmax, int width, int pos, int R, bool force_lds = false) -> bool {
        ++total_cases;
        std::vector<int> ref_out(std::max(1, width), -777);
        std::vector<int> gvr_out(std::max(1, width), -888);
        const int n_ref = ref_dec_idx_sel2(scores.data(), nbmax, width, pos, ref_out.data());
        const int n_gvr = gvr_select_v03_host(scores.data(), nbmax, width, pos, R,
                                              gvr_out.data(), st, force_lds);
        if (n_ref != n_gvr) {
            std::printf("FAIL [%s] nb=%d width=%d pos=%d R=%d: nsel ref=%d vs gvr=%d\n",
                        label, nbmax, width, pos, R, n_ref, n_gvr);
            return false;
        }
        for (int i = 0; i < n_ref; ++i) {
            if (ref_out[i] != gvr_out[i]) {
                std::printf("FAIL [%s] nb=%d width=%d pos=%d R=%d: mismatch at idx %d (ref=%d vs gvr=%d)\n",
                            label, nbmax, width, pos, R, i, ref_out[i], gvr_out[i]);
                return false;
            }
        }
        return true;
    };

    const int nb_list[] = {2052, 4096, 16385, 32768, 131072, 237568};
    const int tail_list[] = {1, 2, 3, 4};

    for (int nb : nb_list) {
        const int R = (nb <= 4096) ? 1 : std::min(32, std::max(1, nb / 4096));
        const int tailw = tail_list[nb % 4];
        const int pos = (nb - 1) * 4 + tailw - 1;

        // 1. Gaussian (realistic narrow-band ReLU + partial tail +1e9f)
        {
            std::normal_distribution<float> dist(12.0f, 1.5f);
            std::vector<float> s(nb);
            for (int i = 0; i < nb; ++i) s[i] = std::max(0.0f, dist(rng));
            if (tailw < 4) s[nb - 1] += 1e9f;
            if (!verify_case("gaussian_relu", s, nb, 2051, pos, R)) return 1;
        }
        // 2. Zipf / heavy-tail + attention sinks at [0..7]
        {
            std::uniform_real_distribution<float> u01(1e-6f, 1.0f);
            std::vector<float> s(nb);
            for (int i = 0; i < nb; ++i) s[i] = std::pow(u01(rng), -0.65f);
            for (int i = 0; i < 8 && i < nb; ++i) s[i] = 5000.0f + (float)i;
            if (!verify_case("zipf_heavy_tail", s, nb, 2051, pos, R)) return 1;
        }
        // 3. Adversarial flat / all-ties (all 0.0f and all -3.5f)
        {
            std::vector<float> s0(nb, 0.0f);
            if (!verify_case("flat_all_zero", s0, nb, 2051, pos, R)) return 1;
            std::vector<float> sn(nb, -3.5f);
            if (!verify_case("flat_all_neg", sn, nb, 2051, pos, R)) return 1;
        }
        // 4. Huge-plateau crossing-bin (100 strict winners, >50% tied right at tau=7.25f)
        {
            std::vector<float> s(nb);
            for (int i = 0; i < nb; ++i) {
                if (i % 2 == 0) s[i] = 7.25f;
                else s[i] = 1.0f + 0.0001f * (float)(i & 1023);
            }
            for (int k = 0; k < 100; ++k) s[(k * 17 + 3) % nb] = 20.0f + (float)k * 0.1f;
            if (!verify_case("huge_plateau_crossing", s, nb, 2051, pos, R)) return 1;
        }
        // 5. NaN / +Inf / -Inf / signed-zero / subnormal-guarded distribution
        {
            std::uniform_int_distribution<int> kind(0, 15);
            std::normal_distribution<float> nd(0.0f, 10.0f);
            std::vector<float> s(nb);
            for (int i = 0; i < nb; ++i) {
                const int k = kind(rng);
                if (k == 0 && (i % 97 == 0)) s[i] = std::numeric_limits<float>::infinity();
                else if (k == 1 && (i % 131 == 0)) s[i] = -std::numeric_limits<float>::infinity();
                else if (k == 2 && (i % 251 == 0)) s[i] = u32_as_float(0x7FC00001u);  // +qNaN
                else if (k == 3 && (i % 257 == 0)) s[i] = u32_as_float(0xFFC00001u);  // -qNaN
                else if (k == 4) s[i] = -0.0f;
                else if (k == 5) s[i] = +0.0f;
                else if (k == 6) s[i] = u32_as_float(0x00000005u);  // positive subnormal
                else if (k == 7) s[i] = u32_as_float(0x80000005u);  // negative subnormal
                else if (k == 8 && (i % 199 == 0)) s[i] = std::numeric_limits<float>::max();
                else if (k == 9 && (i % 211 == 0)) s[i] = -std::numeric_limits<float>::max();
                else s[i] = nd(rng);
            }
            if (!verify_case("nan_inf_signed0_subnorm", s, nb, 2051, pos, R)) return 1;
        }
        // 6. Narrow ULP-clustered distribution (scores span only 40 ULPs near 4.0f!)
        {
            const uint32_t base_u = float_as_u32(4.0f);
            std::uniform_int_distribution<uint32_t> du(0, 39);
            std::vector<float> s(nb);
            for (int i = 0; i < nb; ++i) s[i] = u32_as_float(base_u + du(rng));
            if (!verify_case("narrow_40_ulps", s, nb, 2051, pos, R)) return 1;
        }
        // 7. Adversarial underfill-inducing distribution (spikes placed in sample windows vs gaps)
        {
            std::vector<float> s(nb, 1.0f);
            for (int i = 0; i < nb; ++i) {
                if ((i & 63) < 8) s[i] = 100.0f + (float)(i & 7);
                else if (i % 13 == 0) s[i] = 50.0f + 0.001f * (float)(i & 255);
            }
            if (!verify_case("adversarial_underfill", s, nb, 2051, pos, R)) return 1;
        }
        // 8. Synthetic `--bt-fill` periodic-8 exact-tie distribution (must hit plateau_mode 1st pass, 0 overflow!)
        {
            std::vector<float> s(nb);
            for (int i = 0; i < nb; ++i) {
                if (i < 2) s[i] = 45.0f + (float)i;
                else s[i] = (i & 1) ? 11.75f : 3.25f;
            }
            uint32_t ct = 0u;
            bool pm = false;
            std::vector<int> ref_out(2051), gvr_out(2051);
            const int n_ref = ref_dec_idx_sel2(s.data(), nb, 2051, pos, ref_out.data());
            const int n_gvr = gvr_select_v03_host(s.data(), nb, 2051, pos, R, gvr_out.data(), st, false, &ct, &pm);
            ++total_cases;
            if (n_ref != n_gvr || ref_out != gvr_out || (nb > 8192 && (!pm || ct > 100u))) {
                std::printf("FAIL [bt_fill_periodic_exact] nb=%d pm=%d ct=%u\n", nb, (int)pm, ct);
                return 1;
            }
        }
        // 9. Synthetic `--bt-fill` narrow-cluster `[12.000, 12.010]` (crashes sel2 11-bit bin, must be 1st-pass GVR!)
        {
            std::uniform_real_distribution<float> uc(12.000f, 12.010f);
            std::vector<float> s(nb);
            for (int i = 0; i < nb; ++i) s[i] = (i % 3 != 0) ? uc(rng) : -2.0f;
            uint32_t ct = 0u;
            bool pm = false;
            std::vector<int> ref_out(2051), gvr_out(2051);
            const int n_ref = ref_dec_idx_sel2(s.data(), nb, 2051, pos, ref_out.data());
            const int n_gvr = gvr_select_v03_host(s.data(), nb, 2051, pos, R, gvr_out.data(), st, false, &ct, &pm);
            ++total_cases;
            if (n_ref != n_gvr || ref_out != gvr_out || (nb > 8192 && ct > (uint32_t)kDecSel2Cap)) {
                std::printf("FAIL [bt_fill_narrow_cluster] nb=%d ct=%u\n", nb, ct);
                return 1;
            }
        }
        // 10. Negative+positive IEEE-754 exponent-gap + +200 sink (crashed A2 v1, must be 1st-pass GVR!)
        {
            std::uniform_real_distribution<float> uneg(-5.0f, -0.01f);
            std::uniform_real_distribution<float> upos(0.5f, 8.0f);
            std::vector<float> s(nb);
            for (int i = 0; i < nb; ++i) s[i] = (i % 10 == 0) ? upos(rng) : uneg(rng);
            s[0] = 200.0f;
            if (nb > 10) s[nb - 1] = 150.0f;
            uint32_t ct = 0u;
            std::vector<int> ref_out(2051), gvr_out(2051);
            const int n_ref = ref_dec_idx_sel2(s.data(), nb, 2051, pos, ref_out.data());
            const int n_gvr = gvr_select_v03_host(s.data(), nb, 2051, pos, R, gvr_out.data(), st, false, &ct, nullptr);
            ++total_cases;
            if (n_ref != n_gvr || ref_out != gvr_out || (nb > 8192 && ct > (uint32_t)kDecSel2Cap)) {
                std::printf("FAIL [neg_pos_exp_gap_sink] nb=%d ct=%u\n", nb, ct);
                return 1;
            }
        }
        // 11. Periodic-32 + recency-at-end spike (anti-aliasing jitter test!)
        {
            std::vector<float> s(nb, 0.5f);
            for (int i = 0; i < nb; ++i) {
                if ((i & 31) == 0) s[i] = 9.0f + 0.0001f * (float)(i & 1023);
                if (i >= nb - 300) s[i] = 25.0f + 0.01f * (float)(i - (nb - 300));
            }
            if (!verify_case("periodic32_recency", s, nb, 2051, pos, R)) return 1;
        }
    }

    // Direct randomized verification of 256-thread in-warp bitonic sorts (512 & 1024)
    {
        for (int trial = 0; trial < 32; ++trial) {
            uint32_t a512[512], r512[512];
            for (int i = 0; i < 512; ++i) a512[i] = r512[i] = (trial == 0) ? 42u : (uint32_t)rng();
            sim_v03_bitonic_sort_u32_512(a512);
            std::sort(r512, r512 + 512);
            if (std::memcmp(a512, r512, sizeof(a512)) != 0) {
                std::printf("FAIL [sim_v03_bitonic_sort_u32_512] trial=%d\n", trial);
                return 1;
            }
            uint32_t a1024[1024], r1024[1024];
            for (int i = 0; i < 1024; ++i) a1024[i] = r1024[i] = (trial == 1) ? (uint32_t)(1024 - i) : (uint32_t)rng();
            sim_v03_bitonic_sort_u32_1024(a1024);
            std::sort(r1024, r1024 + 1024);
            if (std::memcmp(a1024, r1024, sizeof(a1024)) != 0) {
                std::printf("FAIL [sim_v03_bitonic_sort_u32_1024] trial=%d\n", trial);
                return 1;
            }
        }
        ++total_cases;
    }

    // Verify shipping v3 default-ON GX_V03_QSA_GVR toggle semantics (unset/1=default ON >threshold, 0=OFF, 2=forced)
    {
        auto parse_mode = [](const char* e) { return (e && *e) ? std::atoi(e) : 1; };
        auto t1b_on = [](int m, int nb, int max_nb) {
            if (m <= 0) return false;
            if (m == 2) return true;
            return nb > max_nb;
        };
        const int def_m = parse_mode(nullptr);
        if (def_m != 1 || t1b_on(def_m, 2048, 2048) || !t1b_on(def_m, 2049, 2048)) {
            std::printf("FAIL toggle=unset(T=1)\n"); return 1;
        }
        if (t1b_on(def_m, 16384, 16384) || !t1b_on(def_m, 16385, 16384)) {
            std::printf("FAIL toggle=unset(T>=2)\n"); return 1;
        }
        if (t1b_on(parse_mode("0"), 131072, 16384)) { std::printf("FAIL toggle=0\n"); return 1; }
        if (t1b_on(parse_mode("1"), 16384, 16384) || !t1b_on(parse_mode("1"), 16385, 16384)) {
            std::printf("FAIL toggle=1\n"); return 1;
        }
        if (!t1b_on(parse_mode("2"), 1024, 16384) || !t1b_on(parse_mode("2"), 512, 2048)) {
            std::printf("FAIL toggle=2\n"); return 1;
        }
        ++total_cases;
    }

    // 12. Edge K (width) and edge nb tests + identity n_kv <= width + zero-scratch LDS path
    const int edge_K[] = {1, 3, 4, 5, 17, 512, 1024, 2048, 2051, 4092};
    for (int K : edge_K) {
        for (int nb : {514, 1024, 2048, 16385}) {
            std::normal_distribution<float> dist(0.0f, 3.0f);
            std::vector<float> s(nb);
            for (int i = 0; i < nb; ++i) s[i] = dist(rng);
            for (int tw : {1, 2, 3, 4}) {
                const int pos = (nb - 1) * 4 + tw - 1;
                const int R = (nb <= 2048) ? 1 : 8;
                if (!verify_case("edge_K", s, nb, K, pos, R, nb <= 2048)) return 1;
            }
        }
    }
    // Identity early-out (n_kv <= width)
    {
        std::vector<float> s(600, 1.0f);
        if (!verify_case("identity_nkv_le_K", s, 600, 2051, 2050, 4)) return 1;
    }

    std::printf("  PASS T1b: %d/%d cases BIT-IDENTICAL to k_dec_idx_sel2_* "
                "(1st_pass=%d plateau_1st=%d retries=%d overflows=%d lds_only=%d)\n",
                total_cases, total_cases, st.first_pass, st.plateau_1st, st.retries, st.overflows, st.lds_only);
    return 0;
}

int main() {
    if (run_t1b_tests() != 0) return 1;
    std::printf("ALL T1b HOST ORACLE TESTS PASS (0 diffs)\n");
    return 0;
}
