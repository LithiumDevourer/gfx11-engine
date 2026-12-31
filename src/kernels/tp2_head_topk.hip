// tp2_head_topk.hip -- §45.3 Part 3: distributed local top-k of the head logits with an exact
// global log-sum-exp, so the sampled serving path can move a few KB per card instead of 993,280 B.
//
// One block per card scans P.logits_loc[0 .. n) (kHeadRowsLoc = 124,160 floats for the shipped
// head) and:
//   pass A  card maximum M;
//   pass B  a 1024-bucket histogram of (M - x)/T plus the exact double log-sum-exp;
//   pass C  the bucket that contains the 128th largest value -> threshold thr;
//   pass D  collect every value >= thr (>= 128 of them, so the true top-64 is always inside).
// The (mx, sum, n, val[], idx[]) record goes into a pinned host buffer the device writes
// directly, so the sampled path moves no logits at all.  The consumer merges both cards,
// re-normalises exactly with exp(x0 - mx) + exp(x1 - mx), sorts the <= 2*kHeadTopkOut
// candidates and applies top_k / min_p / top_p / the RNG draw -- identical semantics to
// Sampler::sample() on the full 248,320-float vector.

#pragma once

constexpr int kHeadTopkOut = 512;      // candidates kept per card (>> 64, so the top-64 is exact)
constexpr int kHeadTopkHist = 256;     // histogram over the top 8 log units (1/32 resolution)
constexpr int kHeadTopkKeep = 128;     // how many of the largest values define the threshold

struct alignas(16) TkPin {
    float mx;                 // card max, already scaled by 1/temperature
    float sum;                // exact sum of exp((x - max) / T) over the whole card
    int n;                    // number of candidates stored below
    float val[kHeadTopkOut];  // raw logits (the consumer divides by T)
    int idx[kHeadTopkOut];    // row index within this card's head shard
};

// Block-wide max of v (every thread must call it).
__device__ __forceinline__ float tk_block_max(float* sh, int nt, int tid, float v) {
    sh[tid] = v;
    __syncthreads();
    for (int off = nt >> 1; off > 0; off >>= 1) {
        if (tid < off) sh[tid] = sh[tid] > sh[tid + off] ? sh[tid] : sh[tid + off];
        __syncthreads();
    }
    const float r = sh[0];
    __syncthreads();
    return r;
}

__global__ void k_head_topk(const float* __restrict__ lg, int n, TkPin* out, float inv_t) {
    GX_KACQ();
    const int row_id = (int)blockIdx.x;
    lg += (size_t)row_id * (size_t)n;
    out += row_id;
    extern __shared__ float sh[];   // [nt] reduction scratch, then [nt] candidate values
    __shared__ int hist[kHeadTopkHist];
    __shared__ int cand[kHeadTopkOut];   // candidate row indices (values live in sh+nt)
    __shared__ int sn;
    __shared__ int sb;
    __shared__ double sdsum;
    const int tid = threadIdx.x;
    const int nt = blockDim.x;
    float* red = sh;
    float* cval = sh + nt;

    if (tid < kHeadTopkHist) hist[tid] = 0;
    if (tid == 0) {
        sn = 0;
        sdsum = 0.0;
    }

    // Pass A: card max.
    float lmax = -3.0e38f;
    for (int i = tid; i < n; i += nt) {
        const float v = lg[i];
        if (v > lmax) lmax = v;
    }
    const float mx = tk_block_max(red, nt, tid, lmax);
    __syncthreads();

    // Pass B: histogram of the temperature-scaled distance below the max, plus the exact LSE.
    double s = 0.0;
    for (int i = tid; i < n; i += nt) {
        // float expf keeps this pass fast (gfx1100 runs FP64 at 1/16 rate); the double
        // accumulator keeps the 124,160-term sum accurate enough to be invisible.
        const float df = (lg[i] - mx) * inv_t;
        s += (double)expf(df);
        int b = (int)(-df * 32.0f);
        // Only values within 8 temperature-scaled log units of the max can be drawable
        // (e^-8 = 3.4e-4), and skipping the rest keeps the shared-atomic traffic tiny.
        if (b >= 0 && b < kHeadTopkHist) atomicAdd(&hist[b], 1);
    }
    atomicAdd(&sdsum, s);
    __syncthreads();

    // Pass C: bucket holding the kHeadTopkKeep-th largest value.
    if (tid == 0) {
        int cum = 0, b = 0;
        for (; b < kHeadTopkHist; ++b) {
            cum += hist[b];
            if (cum >= kHeadTopkKeep) break;
        }
        sb = (b >= kHeadTopkHist) ? kHeadTopkHist : b;
    }
    __syncthreads();

    // Pass D: collect everything at or above that bucket.
    const float thr = sb >= kHeadTopkHist ? -8.0f : -((float)sb) * (1.0f / 32.0f);
    for (int i = tid; i < n; i += nt) {
        const float d = (lg[i] - mx) * inv_t;
        if (d >= thr) {
            const int k = atomicAdd(&sn, 1);
            if (k < kHeadTopkOut) {
                cval[k] = lg[i];
                cand[k] = i;
            }
        }
    }
    __syncthreads();

    // Flush into the pinned record (tid 0 does the tail padding so the map is a single store).
    for (int k = tid; k < kHeadTopkOut; k += nt) {
        if (k < sn) {
            out->val[k] = cval[k];
            out->idx[k] = cand[k];
        } else {
            out->val[k] = -3.0e38f;
            out->idx[k] = -1;
        }
    }
    __syncthreads();
    if (tid == 0) {
        out->mx = mx * inv_t;
        out->sum = (float)sdsum;
        out->n = sn > kHeadTopkOut ? kHeadTopkOut : sn;
    }
    __threadfence_system();
}

// Roadmap v6 Phase 4 (§54): multi-slot per-row top-k + exact LSE where each active slot `row_id`
// carries its own `inv_t_arr[row_id]` (rows with `!(inv_t > 0.0f)` are skipped without work).
// Identical arithmetic to `k_head_topk` so filtered DICE / Sampler matches B==1 to 0 ULP.
__global__ void k_head_topk_ms(const float* __restrict__ lg, int n, TkPin* out,
                               const float* __restrict__ inv_t_arr) {
    GX_KACQ();
    const int row_id = (int)blockIdx.x;
    const float inv_t = inv_t_arr[row_id];
    if (!(inv_t > 0.0f)) return;
    lg += (size_t)row_id * (size_t)n;
    out += row_id;
    extern __shared__ float sh[];
    __shared__ int hist[kHeadTopkHist];
    __shared__ int cand[kHeadTopkOut];
    __shared__ int sn;
    __shared__ int sb;
    __shared__ double sdsum;
    const int tid = threadIdx.x;
    const int nt = blockDim.x;
    float* red = sh;
    float* cval = sh + nt;

    if (tid < kHeadTopkHist) hist[tid] = 0;
    if (tid == 0) {
        sn = 0;
        sdsum = 0.0;
    }

    float lmax = -3.0e38f;
    for (int i = tid; i < n; i += nt) {
        const float v = lg[i];
        if (v > lmax) lmax = v;
    }
    const float mx = tk_block_max(red, nt, tid, lmax);
    __syncthreads();

    double s = 0.0;
    for (int i = tid; i < n; i += nt) {
        const float df = (lg[i] - mx) * inv_t;
        s += (double)expf(df);
        int b = (int)(-df * 32.0f);
        if (b >= 0 && b < kHeadTopkHist) atomicAdd(&hist[b], 1);
    }
    atomicAdd(&sdsum, s);
    __syncthreads();

    if (tid == 0) {
        int cum = 0, b = 0;
        for (; b < kHeadTopkHist; ++b) {
            cum += hist[b];
            if (cum >= kHeadTopkKeep) break;
        }
        sb = (b >= kHeadTopkHist) ? kHeadTopkHist : b;
    }
    __syncthreads();

    const float thr = sb >= kHeadTopkHist ? -8.0f : -((float)sb) * (1.0f / 32.0f);
    for (int i = tid; i < n; i += nt) {
        const float d = (lg[i] - mx) * inv_t;
        if (d >= thr) {
            const int k = atomicAdd(&sn, 1);
            if (k < kHeadTopkOut) {
                cval[k] = lg[i];
                cand[k] = i;
            }
        }
    }
    __syncthreads();

    for (int k = tid; k < kHeadTopkOut; k += nt) {
        if (k < sn) {
            out->val[k] = cval[k];
            out->idx[k] = cand[k];
        } else {
            out->val[k] = -3.0e38f;
            out->idx[k] = -1;
        }
    }
    __syncthreads();
    if (tid == 0) {
        out->mx = mx * inv_t;
        out->sum = (float)sdsum;
        out->n = sn > kHeadTopkOut ? kHeadTopkOut : sn;
    }
    __threadfence_system();
}
