// src/mtp/dice_prng.hpp — Roadmap v3 Wave D3B (§47.5):
// DICE (arXiv:2611.27891) Synchronized-PRNG Counter-Based Gumbel-Max & Speculative Verification
//
// Training-free, strictly distribution-exact non-greedy speculative decoding:
//   - Counter-based SplitMix64 Gumbel draw indexed by `(seed, abs_pos, vocab_id)` (zero stored RNG
//     buffers, bit-identical across GPUs, host, T=1 `--spec 0`, verify `--spec K`, and MTP drafting).
//   - Prop. 1 target reference: `y*_j = argmax_{v in V_keep} { z(v) / T + g(seed, j, v) }`
//     (~ exact softmax(z / T) restricted to top_k / min_p / top_p support `V_keep`).
//   - Eq. 3 DICE drafter score: `s(v) = alpha * d(v) + T * g(seed, j, v)` with Eq. 3 calibrated
//     confidence `r_hat = softmax(s / sigma)` fed directly into EVICT.
//   - Because target verification checks `draft[j] == y*_j` using the identical deterministic Gumbel
//     stream `g(seed, j, v)`, `--spec K` reproduces `--spec 0` with 0/N token diffs at ANY T > 0!
#pragma once
#ifndef GX_DICE_EXTERNAL_INCLUDED
#define GX_DICE_EXTERNAL_INCLUDED 1
#endif

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <vector>

namespace gx_dice {

struct alignas(16) DiceParam {
    uint64_t seed = 42ull;
    int abs_pos = 0;        // absolute token position being predicted (= pos + 1 + j = cell + 2)
    float temp = 0.0f;      // <= 0.0f => pure greedy (0-ULP identical to legacy path)
    float alpha = 1.0f;     // DICE Eq. 3 draft-logit weight
    float inv_sigma = 1.0f; // 1.0f / sigma for DICE Eq. 3 r_hat confidence
    int use_dice = 1;       // 1 = DICE conditioned drafting, 0 = naive greedy draft A/B control
    int pad = 0;
};

struct DiceSampleCfg {
    float temp = 0.0f;
    float top_p = 1.0f;
    float min_p = 0.0f;
    int top_k = 0;
    uint64_t seed = 42ull;

    inline bool is_stochastic() const { return temp > 1e-5f; }
    inline bool is_filtered() const {
        return is_stochastic() && (top_k > 0 || top_p < 1.0f || min_p > 0.0f);
    }
};

// Runtime A/B knobs (zero rebuild):
//   GX_DICE=0       : disable DICE conditioning on drafter (A/B naive greedy draft vs same Gumbel target)
//   GX_DICE_ALPHA=f : override Eq. 3 alpha (default 1.0)
//   GX_DICE_SIGMA=f : override Eq. 3 sigma (default max(temp, 1.0))
static inline bool dice_drafter_enabled() {
    static const bool on = []() {
        const char* e = std::getenv("GX_DICE");
        return !(e && e[0] == '0');
    }();
    return on;
}

static inline float dice_alpha_cfg() {
    static const float v = []() {
        const char* e = std::getenv("GX_DICE_ALPHA");
        float a = e ? std::strtof(e, nullptr) : 1.0f;
        return (a > 0.0f) ? a : 1.0f;
    }();
    return v;
}

static inline float dice_sigma_cfg(float temp) {
    static const float ov = []() {
        const char* e = std::getenv("GX_DICE_SIGMA");
        return e ? std::strtof(e, nullptr) : -1.0f;
    }();
    if (ov > 0.0f) return ov;
    return (temp > 1.0f) ? temp : 1.0f;
}

__host__ __device__ __forceinline__ uint64_t sm64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ull;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebull;
    return x ^ (x >> 31);
}

// Map 23-bit x23 in [0, 2^23 - 1] to u in [2^-24, 1 - 2^-24], strictly open on (0,1) in float32.
// (24-bit (0xFFFFFF + 0.5f)/2^24 rounds-to-even up to 1.0f -> +INFINITY; 23-bit 8388607.5f is exact.)
__host__ __device__ constexpr float dice_u23_to_float(uint32_t x23) {
    return ((float)x23 + 0.5f) * (1.0f / 8388608.0f);
}
static_assert(dice_u23_to_float(0u) > 0.0f && dice_u23_to_float(0x7FFFFFu) < 1.0f,
              "dice_gumbel u must be strictly in IEEE-754 float32 (0, 1)");

__host__ __device__ __forceinline__ float dice_gumbel_from_u23(uint32_t x23) {
    const float u = dice_u23_to_float(x23);
    return -logf(-logf(u));
}

// Host-side runtime boundary verification for x23 = 0 and x23 = 0x7FFFFF.
static inline bool dice_gumbel_bounds_ok() {
    const float u0 = dice_u23_to_float(0u);
    const float u1 = dice_u23_to_float(0x7FFFFFu);
    const float g0 = dice_gumbel_from_u23(0u);
    const float g1 = dice_gumbel_from_u23(0x7FFFFFu);
    return (u0 > 0.0f) && (u1 < 1.0f) && std::isfinite(g0) && std::isfinite(g1) && (g0 < 0.0f) && (g1 > 0.0f);
}

static inline void dice_assert_bounds_once() {
    static const bool ok = []() {
        if (!dice_gumbel_bounds_ok()) std::abort();
        return true;
    }();
    (void)ok;
}

// Deterministic standard Gumbel draw: -ln(-ln(u)), u in [2^-24, 1 - 2^-24] strictly open on (0,1).
// Identical arithmetic on CPU and GPU; stream tag separates target/drafter Gumbel stream cleanly.
__host__ __device__ __forceinline__ float dice_gumbel(uint64_t seed, int abs_pos, int32_t vocab_id) {
    uint64_t h = sm64(seed ^ 0x517cc1b727220a95ull);
    h = sm64(h ^ ((uint64_t)(uint32_t)abs_pos * 0x9e3779b97f4a7c15ull));
    h = sm64(h ^ ((uint64_t)(uint32_t)vocab_id * 0xbf58476d1ce4e5b9ull));
    return dice_gumbel_from_u23((uint32_t)(h >> 41));
}

// GPU per-row Gumbel-max argmax over a card's logit shard (`T` rows, `rows` vocab entries per row).
// Block `t` (`0..T-1`) evaluates `logits[t * rows + i] * inv_t + dice_gumbel(seed, abs_pos0 + t, rowbase + i)`.
// Writes 2 floats `(best_val, (float)best_local_idx)` per row into `out`, matching `k_mtp_row_argmax`.
__global__ void k_row_gumbel_argmax(const float* __restrict__ logits, int rows, int rowbase,
                                    uint64_t seed, int abs_pos0, float inv_t,
                                    float* __restrict__ out) {
    const int row = (int)blockIdx.x;
    const int abs_pos = abs_pos0 + row;
    const float* lg = logits + (size_t)row * (size_t)rows;
    int bi = 0;
    float bv = -INFINITY;
    for (int i = (int)threadIdx.x; i < rows; i += (int)blockDim.x) {
        const float v = lg[i] * inv_t + dice_gumbel(seed, abs_pos, rowbase + i);
        if (v > bv || (v == bv && i < bi)) {
            bv = v;
            bi = i;
        }
    }
    __shared__ float sv[256];
    __shared__ int si[256];
    sv[threadIdx.x] = bv;
    si[threadIdx.x] = bi;
    __syncthreads();
    for (int s = (int)(blockDim.x >> 1); s > 0; s >>= 1) {
        if ((int)threadIdx.x < s) {
            const int o = (int)threadIdx.x + s;
            if (sv[o] > sv[threadIdx.x] || (sv[o] == sv[threadIdx.x] && si[o] < si[threadIdx.x])) {
                sv[threadIdx.x] = sv[o];
                si[threadIdx.x] = si[o];
            }
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        out[(size_t)row * 2u + 0u] = sv[0];
        out[(size_t)row * 2u + 1u] = (float)si[0];
    }
}

// Wave D4A: per-row position-indexed Gumbel-max argmax for comb-tree nodes where
// node `row` predicts the token at `pos_arr[row] + 1` (0-ULP exact to `T=1` DICE!).
__global__ void k_row_gumbel_argmax_pos(const float* __restrict__ logits, int rows, int rowbase,
                                        uint64_t seed, const int* __restrict__ pos_arr, float inv_t,
                                        float* __restrict__ out) {
    const int row = (int)blockIdx.x;
    const int abs_pos = pos_arr[row] + 1;
    const float* lg = logits + (size_t)row * (size_t)rows;
    int bi = 0;
    float bv = -INFINITY;
    for (int i = (int)threadIdx.x; i < rows; i += (int)blockDim.x) {
        const float v = lg[i] * inv_t + dice_gumbel(seed, abs_pos, rowbase + i);
        if (v > bv || (v == bv && i < bi)) {
            bv = v;
            bi = i;
        }
    }
    __shared__ float sv[256];
    __shared__ int si[256];
    sv[threadIdx.x] = bv;
    si[threadIdx.x] = bi;
    __syncthreads();
    for (int s = (int)(blockDim.x >> 1); s > 0; s >>= 1) {
        if ((int)threadIdx.x < s) {
            const int o = (int)threadIdx.x + s;
            if (sv[o] > sv[threadIdx.x] || (sv[o] == sv[threadIdx.x] && si[o] < si[threadIdx.x])) {
                sv[threadIdx.x] = sv[o];
                si[threadIdx.x] = si[o];
            }
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        out[(size_t)row * 2u + 0u] = sv[0];
        out[(size_t)row * 2u + 1u] = (float)si[0];
    }
}

// Roadmap v6 Phase 4 (§54): multi-slot per-row Gumbel-max argmax for continuous batching.
// Block `row` (0..T-1) uses its own `(seeds[row], abs_pos_arr[row], inv_t_arr[row])`, falling back
// to pure greedy argmax when `inv_t_arr[row] <= 0.0f`. 0-ULP bit-identical to `k_row_gumbel_argmax`.
__global__ void k_row_gumbel_argmax_ms(const float* __restrict__ logits, int rows, int rowbase,
                                       const uint64_t* __restrict__ seeds,
                                       const int* __restrict__ abs_pos_arr,
                                       const float* __restrict__ inv_t_arr,
                                       float* __restrict__ out) {
    const int row = (int)blockIdx.x;
    const uint64_t seed = seeds[row];
    const int abs_pos = abs_pos_arr[row];
    const float inv_t = inv_t_arr[row];
    const bool stoch = (inv_t > 0.0f);
    const float* lg = logits + (size_t)row * (size_t)rows;
    int bi = 0;
    float bv = -INFINITY;
    for (int i = (int)threadIdx.x; i < rows; i += (int)blockDim.x) {
        const float v = stoch ? (lg[i] * inv_t + dice_gumbel(seed, abs_pos, rowbase + i)) : lg[i];
        if (v > bv || (v == bv && i < bi)) {
            bv = v;
            bi = i;
        }
    }
    __shared__ float sv[256];
    __shared__ int si[256];
    sv[threadIdx.x] = bv;
    si[threadIdx.x] = bi;
    __syncthreads();
    for (int s = (int)(blockDim.x >> 1); s > 0; s >>= 1) {
        if ((int)threadIdx.x < s) {
            const int o = (int)threadIdx.x + s;
            if (sv[o] > sv[threadIdx.x] || (sv[o] == sv[threadIdx.x] && si[o] < si[threadIdx.x])) {
                sv[threadIdx.x] = sv[o];
                si[threadIdx.x] = si[o];
            }
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        out[(size_t)row * 2u + 0u] = sv[0];
        out[(size_t)row * 2u + 1u] = (float)si[0];
    }
}

// Host-side filtered Gumbel-max over merged top-k candidates (exact top_k -> min_p -> top_p support
// matching Sampler::sample_topk, then deterministic argmax_{v in keep} { logit(v)/T + g(seed, pos, v) }).
static inline int dice_select_topk(const float* val, const int* idx, int nc, double mx, double sum,
                                   const DiceSampleCfg& cfg, int abs_pos) {
    dice_assert_bounds_once();
    if (nc <= 0 || !(sum > 0.0)) return 0;
    const float inv_t = 1.0f / cfg.temp;
    std::vector<int> ord((size_t)nc);
    for (int i = 0; i < nc; ++i) ord[(size_t)i] = i;
    std::sort(ord.begin(), ord.end(), [&](int a, int b) {
        if (val[a] != val[b]) return val[a] > val[b];
        return idx[a] < idx[b];
    });
    const size_t want = (cfg.top_k > 0 && cfg.top_k < nc) ? (size_t)cfg.top_k : (size_t)nc;
    ord.resize(want);

    std::vector<double> pv(ord.size());
    for (size_t k = 0; k < ord.size(); ++k)
        pv[k] = std::exp((double)val[(size_t)ord[k]] * (double)inv_t - mx) / sum;

    const double pmax = pv[0];
    double acc = 0.0;
    int best_id = idx[(size_t)ord[0]];
    float best_sc = -INFINITY;
    for (size_t k = 0; k < ord.size(); ++k) {
        if (k > 0 && cfg.min_p > 0.0f && pv[k] < (double)cfg.min_p * pmax) break;
        const int gid = idx[(size_t)ord[k]];
        const float sc = val[(size_t)ord[k]] * inv_t + dice_gumbel(cfg.seed, abs_pos, gid);
        if (sc > best_sc || (sc == best_sc && gid < best_id)) {
            best_sc = sc;
            best_id = gid;
        }
        acc += pv[k];
        if (cfg.top_p < 1.0f && acc >= (double)cfg.top_p) break;
    }
    return best_id;
}

}  // namespace gx_dice
