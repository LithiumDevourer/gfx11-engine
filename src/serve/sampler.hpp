// sampler.hpp - logit sampler for the serving loop (§44.29 Phase 4C).
//
// The engine's fast path is a GPU argmax (k_head_argmax writes the pinned am_val/am_idx pair), so a
// pure-greedy request never pulls 248,320 floats to the host.  Everything else (temperature, or any
// penalty) reads the full logit vector once per token and samples here.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstdint>
#include <random>
#include <string>
#include <vector>

namespace gxsrv {

struct SampleParams {
    float temperature = 0.0f;
    float top_p = 1.0f;
    float min_p = 0.0f;
    int top_k = 0;
    float presence_penalty = 0.0f;
    float frequency_penalty = 0.0f;
    float repetition_penalty = 1.0f;
    int64_t seed = -1;
};

// §45.3: the reduced head path is exact for penalties-off requests with top_k <= kHeadTopkOut, which
// is what its 64 candidates per card can represent.  GX_TOPK_OLD=1 falls back to the full vector.
inline bool topk_fast_ok(const SampleParams& p) {
    static const bool old = [] {
        const char* e = std::getenv("GX_TOPK_OLD");
        return e && e[0] == '1';
    }();
    if (old) return false;
    return p.presence_penalty == 0.0f && p.frequency_penalty == 0.0f &&
           p.repetition_penalty == 1.0f && p.top_k > 0 && p.top_k <= 64;
}

inline bool is_pure_greedy(const SampleParams& p) {
    return p.temperature <= 0.0f && p.presence_penalty == 0.0f && p.frequency_penalty == 0.0f &&
           p.repetition_penalty == 1.0f;
}

// Counts per token id, kept across the whole request (prompt + generated) for the penalties.
struct TokenCounts {
    std::vector<int32_t> n;
    void ensure(int vocab) {
        if ((int)n.size() < vocab) n.resize((size_t)vocab, 0);
    }
    void add(int id) {
        ensure(id + 1);
        n[(size_t)id] += 1;
    }
    void add_all(const std::vector<int64_t>& ids) {
        for (int64_t id : ids)
            if (id >= 0) add((int)id);
    }
};

class Sampler {
  public:
    explicit Sampler(int64_t seed = -1) { reseed(seed); }

    void reseed(int64_t seed) {
        if (seed < 0) {
            std::random_device rd;
            rng_.seed(((uint64_t)rd() << 32) ^ (uint64_t)rd());
        } else {
            rng_.seed((uint64_t)seed);
        }
    }

    // §45.3: sample from the distributed head top-k + exact log-sum-exp instead of the full
    // 248,320-float vector.  val/idx hold up to 2*kHeadTopkOut merged candidates from both cards,
    // mx/sum the combined exact max and sum-exp (already scaled by 1/temperature).  The order /
    // top_k / min_p / top_p / draw semantics mirror sample() exactly.
    int sample_topk(const float* val, const int* idx, int nc, double mx, double sum,
                    const SampleParams& p) {
        if (nc <= 0 || !(sum > 0.0)) return 0;
        const float T = p.temperature > 1e-5f ? p.temperature : 1.0f;
        std::vector<int> ord((size_t)nc);
        for (int i = 0; i < nc; ++i) ord[(size_t)i] = i;
        std::sort(ord.begin(), ord.end(), [&](int a, int b) { return val[a] > val[b]; });
        const size_t want = (p.top_k > 0 && p.top_k < nc) ? (size_t)p.top_k : (size_t)nc;
        ord.resize(want);
        std::vector<double> pv(ord.size());
        for (size_t k = 0; k < ord.size(); ++k)
            pv[k] = std::exp((double)val[(size_t)ord[k]] / (double)T - mx) / sum;
        std::vector<size_t> keep;
        keep.reserve(ord.size());
        const double pmax = pv[0];
        double acc = 0.0;
        for (size_t k = 0; k < ord.size(); ++k) {
            if (k > 0 && p.min_p > 0.0f && pv[k] < (double)p.min_p * pmax) break;
            keep.push_back(k);
            acc += pv[k];
            if (k > 0 && p.top_p < 1.0f && acc >= (double)p.top_p) break;
            if (k == 0 && p.top_p <= 0.0f) break;
        }
        double total = 0.0;
        for (size_t k : keep) total += pv[k];
        if (!(total > 0.0)) return idx[(size_t)ord[keep[0]]];
        std::uniform_real_distribution<double> dist(0.0, total);
        double r = dist(rng_);
        for (size_t k : keep) {
            r -= pv[k];
            if (r <= 0.0) return idx[(size_t)ord[k]];
        }
        return idx[(size_t)ord[keep.back()]];
    }

    // logits: full vocab (kNVocab).  Returns the chosen id.  Pure greedy is NOT handled here.
    int sample(std::vector<float>& logits, const SampleParams& p, const TokenCounts& counts) {
        const int n = (int)logits.size();
        // 1) penalties (OpenAI semantics: presence/-frequency act on the logit, repetition scales it)
        if (p.repetition_penalty != 1.0f) {
            for (int i = 0; i < n && i < (int)counts.n.size(); ++i) {
                const int32_t c = counts.n[(size_t)i];
                if (c == 0) continue;
                if (logits[(size_t)i] > 0) logits[(size_t)i] /= p.repetition_penalty;
                else logits[(size_t)i] *= p.repetition_penalty;
            }
        }
        if (p.presence_penalty != 0.0f || p.frequency_penalty != 0.0f) {
            for (int i = 0; i < n && i < (int)counts.n.size(); ++i) {
                const int32_t c = counts.n[(size_t)i];
                if (c == 0) continue;
                logits[(size_t)i] -= p.presence_penalty + p.frequency_penalty * (float)c;
            }
        }
        // 2) temperature
        const float temp = p.temperature > 1e-5f ? p.temperature : 1.0f;
        for (int i = 0; i < n; ++i) logits[(size_t)i] /= temp;
        // 3) softmax with max shift
        float mx = logits[0];
        for (int i = 1; i < n; ++i) mx = logits[(size_t)i] > mx ? logits[(size_t)i] : mx;
        double sum = 0.0;
        for (int i = 0; i < n; ++i) {
            const double e = std::exp((double)(logits[(size_t)i] - mx));
            logits[(size_t)i] = (float)e;
            sum += e;
        }
        if (!(sum > 0.0)) return 0;
        // 4) candidate list, ordered by probability
        std::vector<int> idx((size_t)n);
        for (int i = 0; i < n; ++i) idx[(size_t)i] = i;
        const size_t want = (p.top_k > 0 && p.top_k < n) ? (size_t)p.top_k : (size_t)n;
        if (want < (size_t)n) {
            std::partial_sort(idx.begin(), idx.begin() + (long)want, idx.end(),
                              [&](int a, int b) { return logits[(size_t)a] > logits[(size_t)b]; });
            idx.resize(want);
        } else {
            std::sort(idx.begin(), idx.end(),
                      [&](int a, int b) { return logits[(size_t)a] > logits[(size_t)b]; });
        }
        // 5) min_p then top_p, always keeping at least the top-1
        std::vector<int> keep;
        keep.reserve(idx.size());
        const double pmax = (double)logits[(size_t)idx[0]] / sum;
        double acc = 0.0;
        for (size_t k = 0; k < idx.size(); ++k) {
            const double pr = (double)logits[(size_t)idx[k]] / sum;
            if (k > 0 && p.min_p > 0.0f && pr < (double)p.min_p * pmax) break;
            keep.push_back(idx[k]);
            acc += pr;
            if (k > 0 && p.top_p < 1.0f && acc >= (double)p.top_p) break;
            if (k == 0 && p.top_p <= 0.0f) break;   // degenerate: top-1 only
        }
        // 6) draw
        double total = 0.0;
        for (int id : keep) total += (double)logits[(size_t)id];
        if (!(total > 0.0)) return keep[0];
        std::uniform_real_distribution<double> dist(0.0, total);
        double r = dist(rng_);
        for (int id : keep) {
            r -= (double)logits[(size_t)id];
            if (r <= 0.0) return id;
        }
        return keep.back();
    }

  private:
    std::mt19937_64 rng_;
};

}  // namespace gxsrv
