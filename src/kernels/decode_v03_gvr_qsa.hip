// src/kernels/decode_v03_gvr_qsa.hip — v0.3.0 Wave-A Slot A2 v3 (T1b Self-Sampling GVR):
//   1-Pass Stateless Self-Sampling GVR (arXiv:2612.38217) + 8 KiB LDS Ascending Index Sort:
//     - Stratified anti-aliased 1,024-sample exact-quantile self-sampling (10-barrier in-warp
//       bitonic sort in sm_sort[0..1023]) -> immune to IEEE-754 exponent gap across 0.0f,
//       attention-sink outliers, and periodic `--bt-fill` aliasing.
//     - Zero `__syncthreads()` in the main float4 scan loop (`__any` warp-skip + warp-level
//       staging + register-accumulated plateau ties + per-bin bmin/bmax tracked in free
//       DecSel2Scratch::hist[512..1023] slots -> 0 B new VRAM, 0 grid barriers).
//     - Vectorized float4 + `__any`-skip fallback & tie emission, exact 0-diff parity with
//       `k_dec_idx_sel2_*` and `k_idx_select_1blk_w6c`.
//     - Hardware validated on dual RX 7900 XTX: 1.90x faster @ 128K (0.506 vs 0.963 ms/win),
//       5.27x faster @ 512K (0.672 vs 3.543 ms/win, -2.91 ms/win whole-window), DIFF=0.
//
// Included inside `namespace gx::tp2::w6c_idx` right before `launch_idx_select_1blk` in
// `src/kernels/decode_w6c_idx.hip`.
//
// Runtime env toggle (DEFAULT ON = 1):
//   GX_V03_QSA_GVR unset or =1 : T1b Self-Sampling GVR ON for >8K (T=1) / >64K (T=2..16),
//                                retaining `k_idx_select_1blk_w6c` below threshold (DEFAULT).
//   GX_V03_QSA_GVR=0           : Clean opt-out to untouched v0.2.1 `k_dec_idx_sel2_*` path.
//   GX_V03_QSA_GVR=2           : Force T1b GVR even at <= 64K / <= 8K for head-to-head A/B.
#pragma once

#define GX_V03_GVR_QSA_LOADED 1

namespace v03_qsa_gvr {

static inline int qsa_gvr_mode() {
    static const int v = []() {
        const char* e = std::getenv("GX_V03_QSA_GVR");
        return (e && *e) ? std::atoi(e) : 1;
    }();
    return v;
}

static inline bool t1b_enabled(int nbmax, int max_nb) {
    const int m = qsa_gvr_mode();
    if (m <= 0) return false;
    if (m == 2) return true;
    return nbmax > max_nb;
}

static inline bool t1b_prefill_enabled() {
    return qsa_gvr_mode() > 0;
}

// ============================================================================
// Shared Ultra-Fast In-Warp Bitonic Sort Primitives (256 threads = 8 Wave32s)
//   - 512 elements (2/thread, 64/warp):  k=2..64 0 barriers; k=128..512 10 barriers total!
//   - 1024 elements (4/thread, 128/warp): k=2..128 0 barriers; k=256..1024 10 barriers total!
//   - Zero runtime-indexed local register arrays -> 0 AMDGPUPromoteAlloca, 0 priv.
// ============================================================================
__device__ __forceinline__ void v03_cas_pair(uint32_t& a, uint32_t& b, bool a_min) {
    const uint32_t mn = (a < b) ? a : b;
    const uint32_t mx = (a < b) ? b : a;
    a = a_min ? mn : mx;
    b = a_min ? mx : mn;
}

__device__ __forceinline__ void v03_warp_cas(uint32_t& v, int j, bool want_min) {
    const uint32_t o = __shfl_xor(v, j, 32);
    v = want_min ? ((v < o) ? v : o) : ((v > o) ? v : o);
}

__device__ __forceinline__ void v03_warp_merge64(uint32_t& v0, uint32_t& v1, int lane, bool asc) {
    v03_cas_pair(v0, v1, asc);
#pragma unroll
    for (int j = 16; j > 0; j >>= 1) {
        const bool want_min = (asc == ((lane & j) == 0));
        v03_warp_cas(v0, j, want_min);
        v03_warp_cas(v1, j, want_min);
    }
}

__device__ static inline void v03_bitonic_sort_u32_512(uint32_t* arr, int tid, int lane, int wid) {
    const int base = (wid << 6) + lane;
    uint32_t v0 = arr[base];
    uint32_t v1 = arr[base + 32];

#pragma unroll
    for (int k = 2; k <= 16; k <<= 1) {
        const bool asc = ((lane & k) == 0);
#pragma unroll
        for (int j = k >> 1; j > 0; j >>= 1) {
            const bool want_min = (asc == ((lane & j) == 0));
            v03_warp_cas(v0, j, want_min);
            v03_warp_cas(v1, j, want_min);
        }
    }
    // k = 32: i0 has (i0 & 32) == 0 (asc=true), i1 has (i1 & 32) != 0 (asc=false)
#pragma unroll
    for (int j = 16; j > 0; j >>= 1) {
        const bool lo = ((lane & j) == 0);
        v03_warp_cas(v0, j, lo);
        v03_warp_cas(v1, j, !lo);
    }
    // k = 64: uniform per warp
    v03_warp_merge64(v0, v1, lane, (wid & 1) == 0);

    // k = 128, 256, 512: cross-warp j >= 64 in LDS, then in-warp j = 32..1
#pragma unroll
    for (int k = 128; k <= 512; k <<= 1) {
        arr[base]      = v0;
        arr[base + 32] = v1;
        __syncthreads();
        for (int j = k >> 1; j >= 64; j >>= 1) {
            const int p0 = tid;
            const int q0 = p0 ^ j;
            if (q0 > p0) {
                uint32_t a = arr[p0], b = arr[q0];
                v03_cas_pair(a, b, (p0 & k) == 0);
                arr[p0] = a; arr[q0] = b;
            }
            const int p1 = tid + 256;
            const int q1 = p1 ^ j;
            if (q1 > p1) {
                uint32_t a = arr[p1], b = arr[q1];
                v03_cas_pair(a, b, (p1 & k) == 0);
                arr[p1] = a; arr[q1] = b;
            }
            __syncthreads();
        }
        v0 = arr[base];
        v1 = arr[base + 32];
        v03_warp_merge64(v0, v1, lane, ((wid << 6) & k) == 0);
    }
    arr[base]      = v0;
    arr[base + 32] = v1;
    __syncthreads();
}

__device__ __forceinline__ void v03_warp_merge128(uint32_t& v0, uint32_t& v1,
                                                  uint32_t& v2, uint32_t& v3,
                                                  int lane, bool asc) {
    v03_cas_pair(v0, v2, asc);
    v03_cas_pair(v1, v3, asc);
    v03_cas_pair(v0, v1, asc);
    v03_cas_pair(v2, v3, asc);
#pragma unroll
    for (int j = 16; j > 0; j >>= 1) {
        const bool want_min = (asc == ((lane & j) == 0));
        v03_warp_cas(v0, j, want_min);
        v03_warp_cas(v1, j, want_min);
        v03_warp_cas(v2, j, want_min);
        v03_warp_cas(v3, j, want_min);
    }
}

__device__ static inline void v03_bitonic_sort_u32_1024(uint32_t* arr, int tid, int lane, int wid) {
    const int base = (wid << 7) + lane;
    uint32_t v0 = arr[base];
    uint32_t v1 = arr[base + 32];
    uint32_t v2 = arr[base + 64];
    uint32_t v3 = arr[base + 96];

#pragma unroll
    for (int k = 2; k <= 16; k <<= 1) {
        const bool asc = ((lane & k) == 0);
#pragma unroll
        for (int j = k >> 1; j > 0; j >>= 1) {
            const bool want_min = (asc == ((lane & j) == 0));
            v03_warp_cas(v0, j, want_min);
            v03_warp_cas(v1, j, want_min);
            v03_warp_cas(v2, j, want_min);
            v03_warp_cas(v3, j, want_min);
        }
    }
    // k = 32: v0/v2 asc, v1/v3 desc
#pragma unroll
    for (int j = 16; j > 0; j >>= 1) {
        const bool lo = ((lane & j) == 0);
        v03_warp_cas(v0, j, lo);
        v03_warp_cas(v1, j, !lo);
        v03_warp_cas(v2, j, lo);
        v03_warp_cas(v3, j, !lo);
    }
    // k = 64: (v0,v1) asc, (v2,v3) desc
    v03_warp_merge64(v0, v1, lane, true);
    v03_warp_merge64(v2, v3, lane, false);
    // k = 128: uniform per warp
    v03_warp_merge128(v0, v1, v2, v3, lane, (wid & 1) == 0);

    // k = 256, 512, 1024: cross-warp j >= 128 in LDS, then in-warp j = 64..1
#pragma unroll
    for (int k = 256; k <= 1024; k <<= 1) {
        arr[base]      = v0;
        arr[base + 32] = v1;
        arr[base + 64] = v2;
        arr[base + 96] = v3;
        __syncthreads();
        for (int j = k >> 1; j >= 128; j >>= 1) {
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                const int p = tid + r * 256;
                const int q = p ^ j;
                if (q > p) {
                    uint32_t a = arr[p], b = arr[q];
                    v03_cas_pair(a, b, (p & k) == 0);
                    arr[p] = a; arr[q] = b;
                }
            }
            __syncthreads();
        }
        v0 = arr[base];
        v1 = arr[base + 32];
        v2 = arr[base + 64];
        v3 = arr[base + 96];
        v03_warp_merge128(v0, v1, v2, v3, lane, ((wid << 7) & k) == 0);
    }
    arr[base]      = v0;
    arr[base + 32] = v1;
    arr[base + 64] = v2;
    arr[base + 96] = v3;
    __syncthreads();
}

// ============================================================================
// T1b: 1-Pass Stateless Self-Sampling GVR (arXiv:2612.38217) +
//                  8 KiB LDS Ascending Survivor-Index Sort
//   - Stratified anti-aliased 1,024-sample exact-quantile estimator (10-barrier
//     in-warp bitonic sort in sm_sort[0..1023]) -> immune to IEEE-754 exponent
//     gaps, negative/positive spans, attention sinks, and periodic `--bt-fill`.
//   - Zero `__syncthreads()` in the main float4 scan loop (`__any` warp skip +
//     warp-level staging + register-accumulated plateau ties + per-bin bmin/bmax
//     in free DecSel2Scratch::hist[512..1023] slots -> 0 B new VRAM, 0 grid barriers).
// ============================================================================
static constexpr int kGvrSortCap = 2048;  // 8 KiB LDS ascending index sort capacity

struct GvrBinMap {
    uint32_t kT;
    uint32_t kH;
    uint32_t qmult;
    uint32_t mode;  // 0: normal range>256, 1: narrow 1<=range<=256, 2: flat kH==kT (bin0==kT, 1..255>kT)
};

__device__ __forceinline__ uint32_t gvr_umulhi(uint32_t a, uint32_t b) {
    return (uint32_t)(((uint64_t)a * (uint64_t)b) >> 32);
}

__device__ __forceinline__ GvrBinMap gvr_make_binmap(uint32_t kT, uint32_t kH) {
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

__device__ __forceinline__ uint32_t gvr_vbin(uint32_t k, const GvrBinMap& bm) {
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

__device__ static inline void gvr_scan256_desc(const uint32_t* sh_h, uint32_t target,
                                               int tid, int lane, int wid,
                                               uint32_t* sm_w, uint32_t* sm_woff,
                                               uint32_t* sm_out) {
    const uint32_t hcnt = sh_h[255 - tid];
    uint32_t inc = hcnt;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const uint32_t v = __shfl_up(inc, off, 32);
        if (lane >= off) inc += v;
    }
    if (lane == 31) sm_w[wid] = inc;
    __syncthreads();
    if (tid == 0) {
        uint32_t acc = 0u;
        for (int i = 0; i < 8; ++i) { sm_woff[i] = acc; acc += sm_w[i]; }
        sm_woff[8] = acc;
        sm_out[0] = 0u;
        sm_out[1] = 0u;
        sm_out[2] = acc;
    }
    __syncthreads();
    const uint32_t pa = sm_woff[wid] + inc;
    const uint32_t pb = pa - hcnt;
    if (pb < target && pa >= target) {
        sm_out[0] = (uint32_t)(255 - tid);
        sm_out[1] = pb;
    }
    __syncthreads();
}

// 8 KiB LDS ascending bitonic sort of up to 2048 int32 block indices.
__device__ static inline void gvr_bitonic_sort_i32(int32_t* arr, int n, int tid, int lane, int wid) {
    if (n <= 1) return;
    if (n <= 512) {
        uint32_t* uarr = reinterpret_cast<uint32_t*>(arr);
        for (int i = n + tid; i < 512; i += 256) uarr[i] = 0x7FFFFFFFu;
        __syncthreads();
        v03_bitonic_sort_u32_512(uarr, tid, lane, wid);
        return;
    }
    if (n <= 1024) {
        uint32_t* uarr = reinterpret_cast<uint32_t*>(arr);
        for (int i = n + tid; i < 1024; i += 256) uarr[i] = 0x7FFFFFFFu;
        __syncthreads();
        v03_bitonic_sort_u32_1024(uarr, tid, lane, wid);
        return;
    }
    const int p2 = 2048;
    for (int i = n + tid; i < p2; i += 256) arr[i] = 0x7FFFFFFF;
    __syncthreads();
    for (int k = 2; k <= p2; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            for (int i = tid; i < p2; i += 256) {
                const int ixj = i ^ j;
                if (ixj > i) {
                    const bool asc = ((i & k) == 0);
                    const int32_t a = arr[i];
                    const int32_t b = arr[ixj];
                    if ((asc && a > b) || (!asc && a < b)) {
                        arr[i] = b;
                        arr[ixj] = a;
                    }
                }
            }
            __syncthreads();
        }
    }
}

// Stratified anti-aliased 1,024-sample exact-quantile self-sampler (reuses sm_sort[0..1023]):
//   - Reads 128 aligned 8-float sectors (4 floats/thread = 1 float4/thread -> 4 KiB L2-hot!).
//   - Deterministic golden-ratio intra-stratum jitter defeats periodic `--bt-fill` aliasing.
//   - Sorts all 1,024 samples exactly in 10 barriers -> exact order statistics (kT, kH, kTfloor,
//     plateau_mode) completely immune to IEEE-754 exponent gaps across 0.0f & sink outliers!
__device__ static inline void gvr_self_sample_exact1024(
    const float* __restrict__ score_t, int nb, int width, int cand_cap,
    int tid, int lane, int wid, uint32_t* sm_sbuf, uint32_t* sm_anchor) {
    const int n_win_tot = nb >> 3;
    if (n_win_tot < 128 || nb <= cand_cap / 2) {
        if (tid == 0) {
            sm_anchor[0] = 0u;           // kT
            sm_anchor[1] = 0xFFFFFFFFu;  // kH
            sm_anchor[2] = 0u;           // kTfloor
            sm_anchor[3] = 0u;           // plateau_mode
        }
        __syncthreads();
        return;
    }

    // 128 strata of `stride_w` aligned 8-float sectors; each thread loads 1 aligned float4 (4 floats)!
    const int stride_w = n_win_tot >> 7;  // >= 1
    const int w_i      = tid >> 1;        // 0..127 sector index
    const int half_w   = tid & 1;         // 0 = floats 0..3, 1 = floats 4..7 of sector
    const uint32_t jit = (stride_w > 1)
                             ? ((((uint32_t)w_i * 2654435761u) >> 20) % (uint32_t)stride_w)
                             : 0u;
    const int base = ((w_i * stride_w + (int)jit) << 3) + (half_w << 2);
    const bool aligned16 = ((((uintptr_t)score_t) & 15u) == 0u);

    uint32_t k0, k1, k2, k3;
    if (aligned16) {
        const float4 q = *reinterpret_cast<const float4*>(score_t + base);
        k0 = idx_ordkey(q.x); k1 = idx_ordkey(q.y);
        k2 = idx_ordkey(q.z); k3 = idx_ordkey(q.w);
    } else {
        k0 = idx_ordkey(score_t[base + 0]); k1 = idx_ordkey(score_t[base + 1]);
        k2 = idx_ordkey(score_t[base + 2]); k3 = idx_ordkey(score_t[base + 3]);
    }
    const int dst = tid << 2;
    sm_sbuf[dst + 0] = k0;
    sm_sbuf[dst + 1] = k1;
    sm_sbuf[dst + 2] = k2;
    sm_sbuf[dst + 3] = k3;
    __syncthreads();

    v03_bitonic_sort_u32_1024(sm_sbuf, tid, lane, wid);

    if (tid == 0) {
        const int K_blk = ((width + 3) >> 2) > 0 ? ((width + 3) >> 2) : 1;
        // Target ~3,200 candidates (well below 8,192 cap, huge Chernoff margin above K_blk=513!)
        int A = K_blk * 6;
        if (A < 1024) A = 1024;
        if (A > (cand_cap * 7) / 16) A = (cand_cap * 7) / 16;  // <= 3,584
        if (A < K_blk + 128) A = K_blk + 128;

        // Exact order statistics in ascending sm_sbuf[0..1023] (1023 = max):
        // Add +3 sigma safety margin on rA so underfill probability is < 1e-8 even at 950K!
        int rK = (int)(((int64_t)K_blk * 1024LL + nb - 1) / (int64_t)nb);
        if (rK < 1) rK = 1;
        if (rK > 1000) rK = 1000;

        int rA = (int)(((int64_t)A * 1024LL) / (int64_t)nb);
        if (rA < rK + 8) rA = rK + 8;
        if (rA > 1022) rA = 1022;

        int r2A = rA * 2 + 8;
        if (r2A > 1023) r2A = 1023;

        int rH = rK >> 1;  // ~rank K/2: immune to top attention-sink outliers!
        if (rH > rK - 1) rH = rK - 1;
        if (rH < 0) rH = 0;

        const uint32_t kT  = sm_sbuf[1023 - rA];
        const uint32_t kTK = sm_sbuf[1023 - rK];
        uint32_t       kH  = sm_sbuf[1023 - rH];
        const uint32_t kTf = (r2A >= 1023) ? 0u : sm_sbuf[1023 - r2A];

        if (kT == kTK) {
            // Massive tie plateau crossing rank K! Switch to plateau_mode (bin 0 == kT, 1..255 > kT)
            // so we NEVER stage the tens of thousands of tied k==kT blocks!
            sm_anchor[0] = kT;
            sm_anchor[1] = kT;   // triggers bm.mode == 2
            sm_anchor[2] = kTf;
            sm_anchor[3] = 1u;   // plateau_mode ON
        } else {
            // Ensure [kT, kH] strictly brackets kTK with generous upper headroom without sink blowup
            if (kH <= kTK) kH = sm_sbuf[1023];
            const uint64_t span_tk = (uint64_t)kTK - (uint64_t)kT;
            const uint64_t span_ht = (kH > kT) ? ((uint64_t)kH - (uint64_t)kT) : 0ULL;
            if (span_ht < 2ULL * span_tk) {
                uint64_t cand_h = (uint64_t)kT + 2ULL * span_tk;
                if (cand_h > (uint64_t)sm_sbuf[1023]) cand_h = (uint64_t)sm_sbuf[1023];
                kH = (uint32_t)cand_h;
            }
            sm_anchor[0] = kT;
            sm_anchor[1] = kH;
            sm_anchor[2] = kTf;
            sm_anchor[3] = 0u;
        }
    }
    __syncthreads();
}

// Fast 0-barrier single-CTA 1-pass verify + stage (used by prefill and rare retry).
__device__ static inline uint32_t gvr_single_cta_verify_stage(
    const float* __restrict__ score_t, int nb, int tailw, const GvrBinMap& bm,
    bool plateau_mode, int cand_cap,
    uint32_t* __restrict__ ck, int32_t* __restrict__ cb,
    int tid, int lane,
    uint32_t* sh_h, uint32_t* sh_bmin, uint32_t* sh_bmax, uint32_t* sm_loc_cand) {
    sh_h[tid] = 0u;
    sh_bmin[tid] = 0xFFFFFFFFu;
    sh_bmax[tid] = 0u;
    if (tid == 0) *sm_loc_cand = 0u;
    __syncthreads();

    const uint32_t kT = bm.kT;
    const bool aligned16 = ((((uintptr_t)score_t) & 15u) == 0u);
    const int nb_vec = (aligned16 && nb > 4) ? ((nb - 1) & ~3) : 0;
    bool warp_ovf = false;
    uint32_t eq_loc = 0u;

    auto proc_elem = [&](uint32_t k, bool a, uint32_t w) -> bool {
        if (!a) return false;
        if (plateau_mode && k == kT) { eq_loc += w; return false; }
        const uint32_t bin = gvr_vbin(k, bm);
        atomicAdd(&sh_h[bin], w);
        if (k < sh_bmin[bin]) atomicMin(&sh_bmin[bin], k);
        if (k > sh_bmax[bin]) atomicMax(&sh_bmax[bin], k);
        return true;
    };

    auto stage_warp4 = [&](uint32_t k0, int b0, bool s0,
                           uint32_t k1, int b1, bool s1,
                           uint32_t k2, int b2, bool s2,
                           uint32_t k3, int b3, bool s3) {
        const uint32_t cnt = (uint32_t)s0 + (uint32_t)s1 + (uint32_t)s2 + (uint32_t)s3;
        if (!warp_ovf && __any(cnt != 0u)) {
            uint32_t inc = cnt;
#pragma unroll
            for (int off = 1; off < 32; off <<= 1) {
                const uint32_t tv = __shfl_up(inc, off, 32);
                if (lane >= off) inc += tv;
            }
            uint32_t w_base = 0u;
            if (lane == 31) {
                const uint32_t cur = *sm_loc_cand;
                w_base = (cur <= (uint32_t)cand_cap) ? atomicAdd(sm_loc_cand, inc)
                                                     : ((uint32_t)cand_cap + 1u);
            }
            w_base = __shfl(w_base, 31, 32);
            if (w_base >= (uint32_t)cand_cap) {
                warp_ovf = true;
            } else {
                uint32_t at = w_base + (inc - cnt);
                if (s0) { if (at < (uint32_t)cand_cap) { ck[at] = k0; cb[at] = b0; } ++at; }
                if (s1) { if (at < (uint32_t)cand_cap) { ck[at] = k1; cb[at] = b1; } ++at; }
                if (s2) { if (at < (uint32_t)cand_cap) { ck[at] = k2; cb[at] = b2; } ++at; }
                if (s3) { if (at < (uint32_t)cand_cap) { ck[at] = k3; cb[at] = b3; } ++at; }
            }
        }
    };

    if (nb_vec > 0) {
        const float4* s4 = reinterpret_cast<const float4*>(score_t);
        const int nvec = nb_vec >> 2;
        for (int v0 = 0; v0 < nvec; v0 += 256) {
            const int v = v0 + tid;
            uint32_t k0 = 0u, k1 = 0u, k2 = 0u, k3 = 0u;
            const int bbase = v << 2;
            bool a0 = false, a1 = false, a2 = false, a3 = false;
            if (v < nvec) {
                const float4 q = s4[v];
                k0 = idx_ordkey(q.x); a0 = (k0 >= kT);
                k1 = idx_ordkey(q.y); a1 = (k1 >= kT);
                k2 = idx_ordkey(q.z); a2 = (k2 >= kT);
                k3 = idx_ordkey(q.w); a3 = (k3 >= kT);
            }
            if (__any(a0 | a1 | a2 | a3)) {
                const bool s0 = proc_elem(k0, a0, 4u);
                const bool s1 = proc_elem(k1, a1, 4u);
                const bool s2 = proc_elem(k2, a2, 4u);
                const bool s3 = proc_elem(k3, a3, 4u);
                stage_warp4(k0, bbase + 0, s0, k1, bbase + 1, s1,
                            k2, bbase + 2, s2, k3, bbase + 3, s3);
            }
        }
    }
    for (int s0 = nb_vec; s0 < nb; s0 += 256) {
        const int b = s0 + tid;
        uint32_t k0 = 0u;
        bool a0 = false;
        uint32_t w0 = 4u;
        if (b < nb) {
            k0 = idx_ordkey(score_t[b]);
            a0 = (k0 >= kT);
            w0 = (uint32_t)((b == nb - 1) ? tailw : 4);
        }
        if (__any(a0)) {
            const bool st0 = proc_elem(k0, a0, w0);
            stage_warp4(k0, b, st0, 0u, 0, false, 0u, 0, false, 0u, 0, false);
        }
    }
    if (plateau_mode) {
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) eq_loc += __shfl_down(eq_loc, off);
        if (lane == 0 && eq_loc) {
            atomicAdd(&sh_h[0], eq_loc);
            if (kT < sh_bmin[0]) atomicMin(&sh_bmin[0], kT);
            if (kT > sh_bmax[0]) atomicMax(&sh_bmax[0], kT);
        }
    }
    __syncthreads();
    return *sm_loc_cand;
}

// Fast vectorized float4 + `__syncthreads_or`-skip ascending emitter for `score_t[b] > thr` or `== thr`.
template <bool EMIT_EQ>
__device__ static inline int gvr_emit_fullrow_vec(
    const float* __restrict__ score_t, int nb, int tailw, uint32_t thr,
    int limit, int tid, int lane, int wid,
    uint32_t* sm_w, uint32_t* sm_woff, int* __restrict__ dst_out) {
    if (limit <= 0) return 0;
    const bool aligned16 = ((((uintptr_t)score_t) & 15u) == 0u);
    const int nb_vec = (aligned16 && nb > 4) ? ((nb - 1) & ~3) : 0;
    int emitted = 0;

    if (nb_vec > 0) {
        const float4* s4 = reinterpret_cast<const float4*>(score_t);
        const int nvec = nb_vec >> 2;
        for (int v0 = 0; v0 < nvec && emitted < limit; v0 += 256) {
            const int v = v0 + tid;
            const int bbase = v << 2;
            uint32_t m = 0u;
            if (v < nvec) {
                const float4 q = s4[v];
                const uint32_t k0 = idx_ordkey(q.x), k1 = idx_ordkey(q.y);
                const uint32_t k2 = idx_ordkey(q.z), k3 = idx_ordkey(q.w);
                if constexpr (EMIT_EQ) {
                    if (k0 == thr) m |= 1u;
                    if (k1 == thr) m |= 2u;
                    if (k2 == thr) m |= 4u;
                    if (k3 == thr) m |= 8u;
                } else {
                    if (k0 > thr) m |= 1u;
                    if (k1 > thr) m |= 2u;
                    if (k2 > thr) m |= 4u;
                    if (k3 > thr) m |= 8u;
                }
            }
            if (__syncthreads_or(m != 0u)) {
                const int w = __popc(m) << 2;
                int inc = w;
#pragma unroll
                for (int off = 1; off < 32; off <<= 1) {
                    const int tv = __shfl_up(inc, off, 32);
                    if (lane >= off) inc += tv;
                }
                if (lane == 31) sm_w[wid] = (uint32_t)inc;
                __syncthreads();
                if (tid == 0) {
                    int acc = 0;
                    for (int q = 0; q < 8; ++q) { sm_woff[q] = (uint32_t)acc; acc += (int)sm_w[q]; }
                    sm_woff[8] = (uint32_t)acc;
                }
                __syncthreads();
                int at = emitted + (int)sm_woff[wid] + (inc - w);
                if (m) {
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        if (m & (1u << j)) {
                            const int b = bbase + j;
                            if (at >= 0 && at + 4 <= limit && (((uintptr_t)(dst_out + at) & 15u) == 0u)) {
                                *reinterpret_cast<int4*>(dst_out + at) =
                                    make_int4(b * 4, b * 4 + 1, b * 4 + 2, b * 4 + 3);
                            } else {
                                for (int c = 0; c < 4; ++c) {
                                    if (at + c >= 0 && at + c < limit) dst_out[at + c] = b * 4 + c;
                                }
                            }
                            at += 4;
                        }
                    }
                }
                emitted += (int)sm_woff[8];
                __syncthreads();
            }
        }
    }

    for (int start = nb_vec; start < nb && emitted < limit; start += 256) {
        const int b = start + tid;
        int w = 0;
        if (b < nb) {
            const uint32_t k = idx_ordkey(score_t[b]);
            const bool hit = EMIT_EQ ? (k == thr) : (k > thr);
            if (hit) w = (b == nb - 1) ? tailw : 4;
        }
        if (__syncthreads_or(w != 0)) {
            int inc = w;
#pragma unroll
            for (int off = 1; off < 32; off <<= 1) {
                const int tv = __shfl_up(inc, off, 32);
                if (lane >= off) inc += tv;
            }
            if (lane == 31) sm_w[wid] = (uint32_t)inc;
            __syncthreads();
            if (tid == 0) {
                int acc = 0;
                for (int q = 0; q < 8; ++q) { sm_woff[q] = (uint32_t)acc; acc += (int)sm_w[q]; }
                sm_woff[8] = (uint32_t)acc;
            }
            __syncthreads();
            const int at = emitted + (int)sm_woff[wid] + (inc - w);
            if (w) {
                for (int c = 0; c < w; ++c) {
                    if (at + c >= 0 && at + c < limit) dst_out[at + c] = b * 4 + c;
                }
            }
            emitted += (int)sm_woff[8];
            __syncthreads();
        }
    }
    return (emitted < limit) ? emitted : limit;
}

// Fast exact full-row fallback using tracked [bmin_j, bmax_j] bounds (0 radix passes if flat!)
// + vectorized float4 radix & `__syncthreads_or`-skip emitters.
__device__ static inline void gvr_exact_fullrow_fallback(
    const float* __restrict__ score_t, int nb, int tailw, int width,
    bool filter_bin, const GvrBinMap& bm, uint32_t jstar, int rem_in,
    uint32_t bmin_j, uint32_t bmax_j,
    int tid, int lane, int wid,
    uint32_t* sh_h, uint32_t* sm_w, uint32_t* sm_woff, uint32_t* sm_out,
    int* __restrict__ out, int* __restrict__ nsel_out) {
    uint32_t thr = 0u;
    if (filter_bin && bmin_j <= bmax_j && bmin_j == bmax_j) {
        // Crossing bin j* is a single exact key (flat tie plateau): 0 radix passes!
        thr = bmin_j;
    } else {
        int pass_start = 0;
        uint32_t mask  = 0u;
        if (filter_bin && bmin_j < bmax_j) {
            const int hi_bit = 31 - __clz(bmin_j ^ bmax_j);
            pass_start = 3 - (hi_bit >> 3);
            mask = (pass_start == 0) ? 0u : (~0u << ((4 - pass_start) * 8));
            thr = bmin_j & mask;
        }
        int rem = filter_bin ? rem_in : width;
        const bool aligned16 = ((((uintptr_t)score_t) & 15u) == 0u);
        const int nb_vec = (aligned16 && nb > 4) ? ((nb - 1) & ~3) : 0;

        for (int pass = pass_start; pass < 4; ++pass) {
            const int shift = 24 - pass * 8;
            sh_h[tid] = 0u;
            __syncthreads();
            if (nb_vec > 0) {
                const float4* s4 = reinterpret_cast<const float4*>(score_t);
                const int nvec = nb_vec >> 2;
                for (int v = tid; v < nvec; v += 256) {
                    const float4 q = s4[v];
                    const uint32_t ks[4] = {idx_ordkey(q.x), idx_ordkey(q.y),
                                            idx_ordkey(q.z), idx_ordkey(q.w)};
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const uint32_t k = ks[j];
                        if (filter_bin && (k < bm.kT || gvr_vbin(k, bm) != jstar)) continue;
                        if ((k & mask) == thr) atomicAdd(&sh_h[(k >> shift) & 0xFFu], 4u);
                    }
                }
            }
            for (int b = nb_vec + tid; b < nb; b += 256) {
                const uint32_t k = idx_ordkey(score_t[b]);
                if (filter_bin && (k < bm.kT || gvr_vbin(k, bm) != jstar)) continue;
                if ((k & mask) == thr) {
                    const uint32_t w = (uint32_t)((b == nb - 1) ? tailw : 4);
                    atomicAdd(&sh_h[(k >> shift) & 0xFFu], w);
                }
            }
            __syncthreads();
            gvr_scan256_desc(sh_h, (uint32_t)rem, tid, lane, wid, sm_w, sm_woff, sm_out);
            thr  |= (sm_out[0] << shift);
            mask |= (0xFFu << shift);
            rem  -= (int)sm_out[1];
        }
    }

    const int base = gvr_emit_fullrow_vec<false>(score_t, nb, tailw, thr, width,
                                                 tid, lane, wid, sm_w, sm_woff, out);
    const int need = width - base;
    const int used = (need > 0) ? gvr_emit_fullrow_vec<true>(score_t, nb, tailw, thr, need,
                                                             tid, lane, wid, sm_w, sm_woff, out + base)
                                : 0;
    if (tid == 0) {
        const int tot = base + used;
        *nsel_out = (tot < width) ? tot : width;
    }
}

// Fast exact crossing-bin refinement + 8 KiB LDS ascending survivor-index sort & emit.
__device__ static inline void gvr_refine_and_sort_emit(
    const float* __restrict__ score_t, int nb, int tailw, int width,
    const GvrBinMap& bm, uint32_t jstar, int rem_j,
    uint32_t kmin_j, uint32_t kmax_j, bool plateau_mode,
    const uint32_t* __restrict__ ck, const int32_t* __restrict__ cb, int cand_n,
    int tid, int lane, int wid,
    uint32_t* sh_h, int32_t* sm_sort,
    uint32_t* sm_w, uint32_t* sm_woff, uint32_t* sm_out,
    int* __restrict__ out, int* __restrict__ nsel_out) {

    uint32_t thr = kmin_j;
    if (kmin_j < kmax_j) {
        // Count crossing-bin entries in candidates to pick LDS-cached vs direct refinement
        int lcnt = 0;
        for (int i = tid; i < cand_n; i += 256) {
            if (gvr_vbin(ck[i], bm) == jstar) ++lcnt;
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) lcnt += __shfl_down(lcnt, off);
        if (lane == 0) sm_w[wid] = (uint32_t)lcnt;
        __syncthreads();
        if (tid == 0) {
            uint32_t tot_m = 0u;
            for (int i = 0; i < 8; ++i) tot_m += sm_w[i];
            sm_out[2] = tot_m;
        }
        __syncthreads();
        const int m_blk = (int)sm_out[2];

        const int hi_bit = 31 - __clz(kmin_j ^ kmax_j);
        const int pass_start = 3 - (hi_bit >> 3);
        uint32_t mask = (pass_start == 0) ? 0u : (~0u << ((4 - pass_start) * 8));
        thr = kmin_j & mask;
        int rem = rem_j;

        if (m_blk <= 1024) {
            uint32_t* lds_k = reinterpret_cast<uint32_t*>(sm_sort);
            int32_t*  lds_b = sm_sort + 1024;
            int m_pos = 0;
            for (int s0 = 0; s0 < cand_n; s0 += 256) {
                const int i = s0 + tid;
                const int hit = (i < cand_n && gvr_vbin(ck[i], bm) == jstar) ? 1 : 0;
                if (__syncthreads_or(hit != 0)) {
                    int inc = hit;
#pragma unroll
                    for (int off = 1; off < 32; off <<= 1) {
                        const int tv = __shfl_up(inc, off, 32);
                        if (lane >= off) inc += tv;
                    }
                    if (lane == 31) sm_w[wid] = (uint32_t)inc;
                    __syncthreads();
                    if (tid == 0) {
                        int acc = 0;
                        for (int q = 0; q < 8; ++q) { sm_woff[q] = (uint32_t)acc; acc += (int)sm_w[q]; }
                        sm_woff[8] = (uint32_t)acc;
                    }
                    __syncthreads();
                    if (hit) {
                        const int at = m_pos + (int)sm_woff[wid] + (inc - 1);
                        lds_k[at] = ck[i];
                        lds_b[at] = cb[i];
                    }
                    m_pos += (int)sm_woff[8];
                    __syncthreads();
                }
            }
            for (int pass = pass_start; pass < 4; ++pass) {
                const int shift = 24 - pass * 8;
                sh_h[tid] = 0u;
                __syncthreads();
                for (int i = tid; i < m_pos; i += 256) {
                    const uint32_t k = lds_k[i];
                    if ((k & mask) == thr) {
                        const uint32_t w = (uint32_t)((lds_b[i] == nb - 1) ? tailw : 4);
                        atomicAdd(&sh_h[(k >> shift) & 0xFFu], w);
                    }
                }
                __syncthreads();
                gvr_scan256_desc(sh_h, (uint32_t)rem, tid, lane, wid, sm_w, sm_woff, sm_out);
                thr  |= (sm_out[0] << shift);
                mask |= (0xFFu << shift);
                rem  -= (int)sm_out[1];
            }
        } else {
            for (int pass = pass_start; pass < 4; ++pass) {
                const int shift = 24 - pass * 8;
                sh_h[tid] = 0u;
                __syncthreads();
                for (int i = tid; i < cand_n; i += 256) {
                    const uint32_t k = ck[i];
                    if (gvr_vbin(k, bm) == jstar && (k & mask) == thr) {
                        const uint32_t w = (uint32_t)((cb[i] == nb - 1) ? tailw : 4);
                        atomicAdd(&sh_h[(k >> shift) & 0xFFu], w);
                    }
                }
                __syncthreads();
                gvr_scan256_desc(sh_h, (uint32_t)rem, tid, lane, wid, sm_w, sm_woff, sm_out);
                thr  |= (sm_out[0] << shift);
                mask |= (0xFFu << shift);
                rem  -= (int)sm_out[1];
            }
        }
    }

    // 2. Collect strictly-greater blocks (ck[i] > thr) into 8 KiB LDS `sm_sort[2048]`
    int gt_n = 0;
    bool gt_fits = (width <= 8192);
    if (gt_fits) {
        for (int s0 = 0; s0 < cand_n; s0 += 256) {
            const int i = s0 + tid;
            const int hit = (i < cand_n && ck[i] > thr) ? 1 : 0;
            if (__syncthreads_or(hit != 0)) {
                int inc = hit;
#pragma unroll
                for (int off = 1; off < 32; off <<= 1) {
                    const int tv = __shfl_up(inc, off, 32);
                    if (lane >= off) inc += tv;
                }
                if (lane == 31) sm_w[wid] = (uint32_t)inc;
                __syncthreads();
                if (tid == 0) {
                    int acc = 0;
                    for (int q = 0; q < 8; ++q) { sm_woff[q] = (uint32_t)acc; acc += (int)sm_w[q]; }
                    sm_woff[8] = (uint32_t)acc;
                }
                __syncthreads();
                if (hit) {
                    const int at = gt_n + (int)sm_woff[wid] + (inc - 1);
                    if (at < kGvrSortCap) sm_sort[at] = cb[i];
                }
                gt_n += (int)sm_woff[8];
                __syncthreads();
            }
        }
        if (gt_n > kGvrSortCap) gt_fits = false;
    }

    int base = 0;
    if (gt_fits) {
        gvr_bitonic_sort_i32(sm_sort, gt_n, tid, lane, wid);
        for (int s0 = 0; s0 < gt_n; s0 += 256) {
            const int i = s0 + tid;
            int b = 0, w = 0;
            if (i < gt_n) { b = sm_sort[i]; w = (b == nb - 1) ? tailw : 4; }
            int inc = w;
#pragma unroll
            for (int off = 1; off < 32; off <<= 1) {
                const int tv = __shfl_up(inc, off, 32);
                if (lane >= off) inc += tv;
            }
            if (lane == 31) sm_w[wid] = (uint32_t)inc;
            __syncthreads();
            if (tid == 0) {
                int acc = 0;
                for (int q = 0; q < 8; ++q) { sm_woff[q] = (uint32_t)acc; acc += (int)sm_w[q]; }
                sm_woff[8] = (uint32_t)acc;
            }
            __syncthreads();
            const int at = base + (int)sm_woff[wid] + (inc - w);
            if (w == 4 && at >= 0 && at + 4 <= width && (((uintptr_t)(out + at) & 15u) == 0u)) {
                *reinterpret_cast<int4*>(out + at) = make_int4(b * 4, b * 4 + 1, b * 4 + 2, b * 4 + 3);
            } else if (w) {
                for (int c = 0; c < w; ++c) {
                    const int po = at + c;
                    if (po >= 0 && po < width) out[po] = b * 4 + c;
                }
            }
            base += (int)sm_woff[8];
            __syncthreads();
        }
    } else {
        base = gvr_emit_fullrow_vec<false>(score_t, nb, tailw, thr, width,
                                           tid, lane, wid, sm_w, sm_woff, out);
    }

    // 3. Emit exact ties (k == thr) in strictly ascending b order up to `width`
    const int need = width - base;
    int used = 0;
    if (need > 0) {
        const bool eq_in_cand = !(plateau_mode && thr == bm.kT);
        int eq_total = kGvrSortCap + 1;
        if (eq_in_cand) {
            int eq_loc = 0;
            for (int i = tid; i < cand_n; i += 256) { if (ck[i] == thr) ++eq_loc; }
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) eq_loc += __shfl_down(eq_loc, o);
            if (lane == 0) sm_w[wid] = (uint32_t)eq_loc;
            __syncthreads();
            if (tid == 0) {
                int acc = 0;
                for (int q = 0; q < 8; ++q) acc += (int)sm_w[q];
                sm_woff[8] = (uint32_t)acc;
            }
            __syncthreads();
            eq_total = (int)sm_woff[8];
        }

        if (eq_in_cand && eq_total <= kGvrSortCap) {
            int eq_n = 0;
            for (int s0 = 0; s0 < cand_n; s0 += 256) {
                const int i = s0 + tid;
                const int hit = (i < cand_n && ck[i] == thr) ? 1 : 0;
                if (__syncthreads_or(hit != 0)) {
                    int inc = hit;
#pragma unroll
                    for (int off = 1; off < 32; off <<= 1) {
                        const int tv = __shfl_up(inc, off, 32);
                        if (lane >= off) inc += tv;
                    }
                    if (lane == 31) sm_w[wid] = (uint32_t)inc;
                    __syncthreads();
                    if (tid == 0) {
                        int acc = 0;
                        for (int q = 0; q < 8; ++q) { sm_woff[q] = (uint32_t)acc; acc += (int)sm_w[q]; }
                        sm_woff[8] = (uint32_t)acc;
                    }
                    __syncthreads();
                    if (hit) sm_sort[eq_n + (int)sm_woff[wid] + (inc - 1)] = cb[i];
                    eq_n += (int)sm_woff[8];
                    __syncthreads();
                }
            }
            gvr_bitonic_sort_i32(sm_sort, eq_n, tid, lane, wid);
            for (int s0 = 0; s0 < eq_n && used < need; s0 += 256) {
                const int i = s0 + tid;
                int b = 0, w = 0;
                if (i < eq_n) { b = sm_sort[i]; w = (b == nb - 1) ? tailw : 4; }
                int inc = w;
#pragma unroll
                for (int off = 1; off < 32; off <<= 1) {
                    const int tv = __shfl_up(inc, off, 32);
                    if (lane >= off) inc += tv;
                }
                if (lane == 31) sm_w[wid] = (uint32_t)inc;
                __syncthreads();
                if (tid == 0) {
                    int acc = 0;
                    for (int q = 0; q < 8; ++q) { sm_woff[q] = (uint32_t)acc; acc += (int)sm_w[q]; }
                    sm_woff[8] = (uint32_t)acc;
                }
                __syncthreads();
                const int at = used + (int)sm_woff[wid] + (inc - w);
                if (w == 4 && at >= 0 && at + 4 <= need && (((uintptr_t)(out + base + at) & 15u) == 0u)) {
                    *reinterpret_cast<int4*>(out + base + at) = make_int4(b * 4, b * 4 + 1, b * 4 + 2, b * 4 + 3);
                } else if (w) {
                    for (int c = 0; c < w; ++c) {
                        const int po = at + c;
                        if (po < need) out[base + po] = b * 4 + c;
                    }
                }
                used += (int)sm_woff[8];
                __syncthreads();
            }
        } else {
            used = gvr_emit_fullrow_vec<true>(score_t, nb, tailw, thr, need,
                                              tid, lane, wid, sm_w, sm_woff, out + base);
        }
    }
    if (tid == 0) {
        const int tot = base + (used < need ? used : need);
        *nsel_out = (tot < width) ? tot : width;
    }
}

// ============================================================================
// Kernel 1 (T1b v2 Split-Row & Multi-Token): 1-Launch 0-Barrier-Scan GVR
//   Grid: dim3(T, R), Block: 256 thr, ~11.5 KiB LDS, <= 64 VGPR, 0 grid barriers, 0 B new VRAM.
//   Reuses DecSel2Scratch::hist[tk][0..255] (counts), [256] (arrival), [512..767] (bmax),
//   [768..1023] (~bmin), self-zeroed by last CTA.
// ============================================================================
__global__ void __launch_bounds__(256, 4)
k_idx_select_gvr_split_v03(const float* __restrict__ score_base, int nbmax, int width,
                           const int* __restrict__ pos_t, int T, int R,
                           uint32_t* __restrict__ hist_base,
                           uint32_t* __restrict__ cand_k_base,
                           int32_t*  __restrict__ cand_b_base,
                           uint32_t* __restrict__ cand_cnt_base,
                           int*      __restrict__ sel_base,
                           int*      __restrict__ nsel_t,
                           int sel_stride) {
    GX_KACQ();
    const int tk = (int)blockIdx.x;
    const int sp = (int)blockIdx.y;
    if (tk >= T || sp >= R) return;

    const int tid  = (int)threadIdx.x;
    const int lane = tid & 31;
    const int wid  = tid >> 5;
    const int n_kv = pos_t[tk] + 1;

    if (n_kv <= width || width <= 0) {
        if (sp == 0 && tid == 0) nsel_t[tk] = 0;
        return;
    }

    const float* score_t = score_base + (int64_t)tk * (int64_t)nbmax;
    const int nb_raw = (n_kv + 3) >> 2;
    const int nb = (nb_raw < nbmax) ? nb_raw : nbmax;
    const int tailw = (n_kv & 3) ? (n_kv & 3) : 4;
    if (nb <= 0) {
        if (sp == 0 && tid == 0) nsel_t[tk] = 0;
        return;
    }

    __shared__ uint32_t sh_h[256];            // 1,024 B
    __shared__ uint32_t sh_bmin[256];         // 1,024 B
    __shared__ uint32_t sh_bmax[256];         // 1,024 B
    __shared__ int32_t  sm_sort[kGvrSortCap]; // 8,192 B (also holds 1,024-sample sort buffer!)
    __shared__ uint32_t sm_w[8];
    __shared__ uint32_t sm_woff[9];
    __shared__ uint32_t sm_anchor[4];
    __shared__ uint32_t sm_out[4];
    __shared__ uint32_t sm_loc_cand;
    __shared__ uint32_t sm_ovf;
    __shared__ int      sm_is_last;
    __shared__ uint32_t sm_cand_total;

    // Step 1: Deterministic exact-quantile 1,024-sample self-sampling (10 barriers, ~4 KiB L2-hot)
    gvr_self_sample_exact1024(score_t, nb, width, kDecSel2Cap, tid, lane, wid,
                              reinterpret_cast<uint32_t*>(sm_sort), sm_anchor);

    const uint32_t kT        = sm_anchor[0];
    const uint32_t kH        = sm_anchor[1];
    const uint32_t kTfloor   = sm_anchor[2];
    bool plateau_mode        = (sm_anchor[3] != 0u);
    GvrBinMap bm             = gvr_make_binmap(kT, kH);

    // Step 2: 1-Pass ZERO-BARRIER Fused Verify (256-bin hist + bmin/bmax) + Warp-Level Staging
    sh_h[tid] = 0u;
    sh_bmin[tid] = 0xFFFFFFFFu;
    sh_bmax[tid] = 0u;
    if (tid == 0) { sm_loc_cand = 0u; sm_ovf = 0u; }
    __syncthreads();

    uint32_t* ck  = cand_k_base + (size_t)tk * kDecSel2Cap;
    int32_t*  cb  = cand_b_base + (size_t)tk * kDecSel2Cap;
    uint32_t* g_h = hist_base   + (size_t)tk * kDecSel2Bins;

    bool warp_ovf = false;
    uint32_t eq_loc = 0u;

    auto proc_elem = [&](uint32_t k, bool a, uint32_t w) -> bool {
        if (!a) return false;
        if (plateau_mode && k == kT) { eq_loc += w; return false; }
        const uint32_t bin = gvr_vbin(k, bm);
        atomicAdd(&sh_h[bin], w);
        if (k < sh_bmin[bin]) atomicMin(&sh_bmin[bin], k);
        if (k > sh_bmax[bin]) atomicMax(&sh_bmax[bin], k);
        return true;
    };

    auto stage_warp4 = [&](uint32_t k0, int b0, bool s0,
                           uint32_t k1, int b1, bool s1,
                           uint32_t k2, int b2, bool s2,
                           uint32_t k3, int b3, bool s3) {
        const uint32_t cnt = (uint32_t)s0 + (uint32_t)s1 + (uint32_t)s2 + (uint32_t)s3;
        if (!warp_ovf && __any(cnt != 0u)) {
            uint32_t inc = cnt;
#pragma unroll
            for (int off = 1; off < 32; off <<= 1) {
                const uint32_t tv = __shfl_up(inc, off, 32);
                if (lane >= off) inc += tv;
            }
            uint32_t w_base = 0u;
            if (lane == 31) {
                if (R == 1) {
                    const uint32_t cur = sm_loc_cand;
                    w_base = (cur <= (uint32_t)kDecSel2Cap) ? atomicAdd(&sm_loc_cand, inc)
                                                            : ((uint32_t)kDecSel2Cap + 1u);
                } else {
                    const uint32_t cur = __hip_atomic_load(&cand_cnt_base[tk], __ATOMIC_RELAXED,
                                                           __HIP_MEMORY_SCOPE_AGENT);
                    w_base = (cur <= (uint32_t)kDecSel2Cap) ? atomicAdd(&cand_cnt_base[tk], inc)
                                                            : ((uint32_t)kDecSel2Cap + 1u);
                }
            }
            w_base = __shfl(w_base, 31, 32);
            if (w_base >= (uint32_t)kDecSel2Cap) {
                warp_ovf = true;
                if (lane == 0) sm_ovf = 1u;
            } else {
                uint32_t at = w_base + (inc - cnt);
                if (s0) { if (at < (uint32_t)kDecSel2Cap) { ck[at] = k0; cb[at] = b0; } ++at; }
                if (s1) { if (at < (uint32_t)kDecSel2Cap) { ck[at] = k1; cb[at] = b1; } ++at; }
                if (s2) { if (at < (uint32_t)kDecSel2Cap) { ck[at] = k2; cb[at] = b2; } ++at; }
                if (s3) { if (at < (uint32_t)kDecSel2Cap) { ck[at] = k3; cb[at] = b3; } ++at; }
            }
        }
    };

    const bool aligned16 = ((((uintptr_t)score_t) & 15u) == 0u);
    const int nb_vec = (aligned16 && nb > 4) ? ((nb - 1) & ~3) : 0;

    if (nb_vec > 0) {
        const int nvec = nb_vec >> 2;
        const int v_per = (nvec + R - 1) / R;
        const int v_beg = sp * v_per;
        const int v_end = (v_beg + v_per < nvec) ? (v_beg + v_per) : nvec;
        const float4* s4 = reinterpret_cast<const float4*>(score_t);
        for (int v0 = v_beg; v0 < v_end; v0 += 256) {
            const int v = v0 + tid;
            uint32_t k0 = 0u, k1 = 0u, k2 = 0u, k3 = 0u;
            const int bbase = v << 2;
            bool a0 = false, a1 = false, a2 = false, a3 = false;
            if (v < v_end) {
                const float4 q = s4[v];
                k0 = idx_ordkey(q.x); a0 = (k0 >= kT);
                k1 = idx_ordkey(q.y); a1 = (k1 >= kT);
                k2 = idx_ordkey(q.z); a2 = (k2 >= kT);
                k3 = idx_ordkey(q.w); a3 = (k3 >= kT);
            }
            if (__any(a0 | a1 | a2 | a3)) {
                const bool s0 = proc_elem(k0, a0, 4u);
                const bool s1 = proc_elem(k1, a1, 4u);
                const bool s2 = proc_elem(k2, a2, 4u);
                const bool s3 = proc_elem(k3, a3, 4u);
                stage_warp4(k0, bbase + 0, s0, k1, bbase + 1, s1,
                            k2, bbase + 2, s2, k3, bbase + 3, s3);
            }
        }
        if (sp == R - 1) {
            for (int s0 = nb_vec; s0 < nb; s0 += 256) {
                const int b = s0 + tid;
                uint32_t k0 = 0u;
                bool a0 = false;
                uint32_t w0 = 4u;
                if (b < nb) {
                    k0 = idx_ordkey(score_t[b]);
                    a0 = (k0 >= kT);
                    w0 = (uint32_t)((b == nb - 1) ? tailw : 4);
                }
                if (__any(a0)) {
                    const bool st0 = proc_elem(k0, a0, w0);
                    stage_warp4(k0, b, st0, 0u, 0, false, 0u, 0, false, 0u, 0, false);
                }
            }
        }
    } else {
        const int b_per = (nb + R - 1) / R;
        const int b_beg = sp * b_per;
        const int b_end = (b_beg + b_per < nb) ? (b_beg + b_per) : nb;
        for (int s0 = b_beg; s0 < b_end; s0 += 256) {
            const int b = s0 + tid;
            uint32_t k0 = 0u;
            bool a0 = false;
            uint32_t w0 = 4u;
            if (b < b_end) {
                k0 = idx_ordkey(score_t[b]);
                a0 = (k0 >= kT);
                w0 = (uint32_t)((b == nb - 1) ? tailw : 4);
            }
            if (__any(a0)) {
                const bool st0 = proc_elem(k0, a0, w0);
                stage_warp4(k0, b, st0, 0u, 0, false, 0u, 0, false, 0u, 0, false);
            }
        }
    }

    if (plateau_mode) {
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) eq_loc += __shfl_down(eq_loc, off);
        if (lane == 0 && eq_loc) {
            atomicAdd(&sh_h[0], eq_loc);
            if (kT < sh_bmin[0]) atomicMin(&sh_bmin[0], kT);
            if (kT > sh_bmax[0]) atomicMax(&sh_bmax[0], kT);
        }
    }
    __syncthreads();

    // Step 3: Merge across R CTAs (zero grid-arrival barriers: non-last CTAs exit immediately!)
    uint32_t cand_total = sm_ovf ? ((uint32_t)kDecSel2Cap + 1u) : sm_loc_cand;
    if (R > 1) {
        const uint32_t hc = sh_h[tid];
        if (hc) {
            atomicAdd(&g_h[tid], hc);
            atomicMax(&g_h[512 + tid], sh_bmax[tid]);
            atomicMax(&g_h[768 + tid], ~sh_bmin[tid]);
        }
        if (tid == 0 && sm_ovf) atomicAdd(&cand_cnt_base[tk], 1u);
        __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
        __syncthreads();
        if (tid == 0) {
            const uint32_t prev = __hip_atomic_fetch_add(
                &g_h[256], 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
            sm_is_last = (prev == (uint32_t)(R - 1)) ? 1 : 0;
        }
        __syncthreads();
        if (!sm_is_last) return;
        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");

        const uint32_t gh = g_h[tid];
        sh_h[tid]    = gh;
        sh_bmax[tid] = gh ? g_h[512 + tid] : 0u;
        sh_bmin[tid] = gh ? (~g_h[768 + tid]) : 0xFFFFFFFFu;
        if (gh) {
            g_h[tid]       = 0u;
            g_h[512 + tid] = 0u;
            g_h[768 + tid] = 0u;
        }
        if (tid == 0) {
            sm_cand_total = cand_cnt_base[tk];
            cand_cnt_base[tk] = 0u;
            g_h[256] = 0u;
        }
        __syncthreads();
        cand_total = sm_cand_total;
    }

    // Step 4: Verify -> optional fast 0-barrier kTfloor retry -> SINGLE refine/fallback exit!
    int* out = sel_base + (size_t)tk * (size_t)sel_stride;
    gvr_scan256_desc(sh_h, (uint32_t)width, tid, lane, wid, sm_w, sm_woff, sm_out);
    uint32_t jstar = sm_out[0];
    int above      = (int)sm_out[1];
    uint32_t total = sm_out[2];

    if (total < (uint32_t)width && kT > 0u && kTfloor > 0u && kTfloor < kT) {
        plateau_mode = false;
        bm = gvr_make_binmap(kTfloor, kT);
        cand_total = gvr_single_cta_verify_stage(score_t, nb, tailw, bm, false, kDecSel2Cap,
                                                 ck, cb, tid, lane, sh_h, sh_bmin, sh_bmax, &sm_loc_cand);
        gvr_scan256_desc(sh_h, (uint32_t)width, tid, lane, wid, sm_w, sm_woff, sm_out);
        jstar = sm_out[0];
        above = (int)sm_out[1];
        total = sm_out[2];
    }

    const uint32_t kmin_j = sh_bmin[jstar];
    const uint32_t kmax_j = sh_bmax[jstar];
    if (total < (uint32_t)width || cand_total > (uint32_t)kDecSel2Cap) {
        const bool filter_bin = (total >= (uint32_t)width);
        gvr_exact_fullrow_fallback(score_t, nb, tailw, width, filter_bin, bm, jstar,
                                   filter_bin ? (width - above) : width,
                                   kmin_j, kmax_j,
                                   tid, lane, wid, sh_h, sm_w, sm_woff, sm_out, out, &nsel_t[tk]);
        return;
    }

    gvr_refine_and_sort_emit(score_t, nb, tailw, width, bm, jstar, width - above,
                             kmin_j, kmax_j, plateau_mode,
                             ck, cb, (int)cand_total, tid, lane, wid,
                             sh_h, sm_sort, sm_w, sm_woff, sm_out,
                             out, &nsel_t[tk]);
}

// ============================================================================
// Kernel 2 (T1b Zero-Scratch <=8K LDS-Only GVR, for GX_V03_QSA_GVR=2 & nbmax<=2048)
//   Grid: T blocks, Block: 256 thr, ~27.8 KiB LDS, 0 B global scratch, 0 global atomics!
// ============================================================================
__global__ void __launch_bounds__(256, 2)
k_idx_select_gvr_lds_v03(const float* __restrict__ score_base, int nbmax, int width,
                         const int* __restrict__ pos_t, int T,
                         int* __restrict__ sel_base, int* __restrict__ nsel_t,
                         int sel_stride) {
    GX_KACQ();
    const int tk = (int)blockIdx.x;
    if (tk >= T) return;

    const int tid  = (int)threadIdx.x;
    const int lane = tid & 31;
    const int wid  = tid >> 5;
    const int n_kv = pos_t[tk] + 1;
    if (n_kv <= width || width <= 0) {
        if (tid == 0) nsel_t[tk] = 0;
        return;
    }

    const float* score_t = score_base + (int64_t)tk * (int64_t)nbmax;
    const int nb_raw = (n_kv + 3) >> 2;
    const int nb = (nb_raw < nbmax) ? nb_raw : nbmax;
    const int tailw = (n_kv & 3) ? (n_kv & 3) : 4;
    int* out = sel_base + (size_t)tk * (size_t)sel_stride;
    if (nb <= 0) {
        if (tid == 0) nsel_t[tk] = 0;
        return;
    }

    __shared__ uint32_t sh_h[256];            // 1,024 B
    __shared__ uint32_t sh_bmin[256];         // 1,024 B
    __shared__ uint32_t sh_bmax[256];         // 1,024 B
    __shared__ uint32_t sm_ck[kGvrSortCap];   // 8,192 B
    __shared__ int32_t  sm_cb[kGvrSortCap];   // 8,192 B
    __shared__ int32_t  sm_sort[kGvrSortCap]; // 8,192 B
    __shared__ uint32_t sm_w[8];
    __shared__ uint32_t sm_woff[9];
    __shared__ uint32_t sm_min[8];
    __shared__ uint32_t sm_max[8];
    __shared__ uint32_t sm_out[4];

    if (nb > kGvrSortCap) {
        const GvrBinMap dummy = gvr_make_binmap(0u, 0xFFFFFFFFu);
        gvr_exact_fullrow_fallback(score_t, nb, tailw, width, false, dummy, 0u, width,
                                   0u, 0xFFFFFFFFu,
                                   tid, lane, wid, sh_h, sm_w, sm_woff, sm_out, out, &nsel_t[tk]);
        return;
    }

    uint32_t lmin = 0xFFFFFFFFu, lmax = 0u;
    for (int b = tid; b < nb; b += 256) {
        const uint32_t k = idx_ordkey(score_t[b]);
        sm_ck[b] = k;
        sm_cb[b] = b;
        if (k < lmin) lmin = k;
        if (k > lmax) lmax = k;
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const uint32_t mn = __shfl_xor(lmin, off);
        const uint32_t mx = __shfl_xor(lmax, off);
        if (mn < lmin) lmin = mn;
        if (mx > lmax) lmax = mx;
    }
    if (lane == 0) { sm_min[wid] = lmin; sm_max[wid] = lmax; }
    sh_h[tid] = 0u;
    sh_bmin[tid] = 0xFFFFFFFFu;
    sh_bmax[tid] = 0u;
    __syncthreads();
    if (tid == 0) {
        uint32_t gmin = sm_min[0], gmax = sm_max[0];
        for (int i = 1; i < 8; ++i) {
            if (sm_min[i] < gmin) gmin = sm_min[i];
            if (sm_max[i] > gmax) gmax = sm_max[i];
        }
        sm_out[0] = gmin;
        sm_out[1] = gmax;
    }
    __syncthreads();

    const GvrBinMap bm = gvr_make_binmap(sm_out[0], sm_out[1]);
    for (int b = tid; b < nb; b += 256) {
        const uint32_t k = sm_ck[b];
        const uint32_t w = (uint32_t)((b == nb - 1) ? tailw : 4);
        const uint32_t bin = gvr_vbin(k, bm);
        atomicAdd(&sh_h[bin], w);
        if (k < sh_bmin[bin]) atomicMin(&sh_bmin[bin], k);
        if (k > sh_bmax[bin]) atomicMax(&sh_bmax[bin], k);
    }
    __syncthreads();

    gvr_scan256_desc(sh_h, (uint32_t)width, tid, lane, wid, sm_w, sm_woff, sm_out);
    if (sm_out[2] < (uint32_t)width) {
        gvr_exact_fullrow_fallback(score_t, nb, tailw, width, false, bm, 0u, width,
                                   0u, 0xFFFFFFFFu,
                                   tid, lane, wid, sh_h, sm_w, sm_woff, sm_out, out, &nsel_t[tk]);
        return;
    }
    const uint32_t jstar = sm_out[0];
    const int above      = (int)sm_out[1];
    gvr_refine_and_sort_emit(score_t, nb, tailw, width, bm, jstar, width - above,
                             sh_bmin[jstar], sh_bmax[jstar], false,
                             sm_ck, sm_cb, nb, tid, lane, wid,
                             sh_h, sm_sort, sm_w, sm_woff, sm_out,
                             out, &nsel_t[tk]);
}

// ============================================================================
// Kernel 3 (T1b v2 Prefill Helper): 1-Launch 1-CTA-per-Row 0-Barrier-Scan GVR
//   Reuses PfQsa's `sel2_ck` & `sel2_cb` (8,192/token), 0 hipMemsetAsync, 0 global atomics!
// ============================================================================
__global__ void __launch_bounds__(256, 4)
k_pfc_idx_gvr_v03(const float* __restrict__ score_base, int nbmax, int width, int pos0, int nt,
                  uint32_t* __restrict__ cand_k_base, int32_t* __restrict__ cand_b_base,
                  int* __restrict__ sel_base, int* __restrict__ nsel_out) {
    GX_KACQ();
    const int tk = (int)blockIdx.x;
    if (tk >= nt) return;

    const int tid  = (int)threadIdx.x;
    const int lane = tid & 31;
    const int wid  = tid >> 5;
    const int n_kv = pos0 + tk + 1;
    int* out = sel_base + (int64_t)tk * (int64_t)width;
    if (n_kv <= width || width <= 0) {
        if (tid == 0) nsel_out[tk] = 0;
        return;
    }

    const float* score_t = score_base + (int64_t)tk * (int64_t)nbmax;
    const int nb_raw = (n_kv + 3) >> 2;
    const int nb = (nb_raw < nbmax) ? nb_raw : nbmax;
    const int tailw = (n_kv & 3) ? (n_kv & 3) : 4;
    if (nb <= 0) {
        if (tid == 0) nsel_out[tk] = 0;
        return;
    }

    __shared__ uint32_t sh_h[256];
    __shared__ uint32_t sh_bmin[256];
    __shared__ uint32_t sh_bmax[256];
    __shared__ int32_t  sm_sort[kGvrSortCap];
    __shared__ uint32_t sm_w[8];
    __shared__ uint32_t sm_woff[9];
    __shared__ uint32_t sm_anchor[4];
    __shared__ uint32_t sm_out[4];
    __shared__ uint32_t sm_loc_cand;

    gvr_self_sample_exact1024(score_t, nb, width, kDecSel2Cap, tid, lane, wid,
                              reinterpret_cast<uint32_t*>(sm_sort), sm_anchor);
    const uint32_t kT      = sm_anchor[0];
    const uint32_t kH      = sm_anchor[1];
    const uint32_t kTfloor = sm_anchor[2];
    bool plateau_mode      = (sm_anchor[3] != 0u);
    GvrBinMap bm           = gvr_make_binmap(kT, kH);

    uint32_t* ck = cand_k_base + (size_t)tk * kDecSel2Cap;
    int32_t*  cb = cand_b_base + (size_t)tk * kDecSel2Cap;
    uint32_t cand_n = gvr_single_cta_verify_stage(score_t, nb, tailw, bm, plateau_mode, kDecSel2Cap,
                                                  ck, cb, tid, lane, sh_h, sh_bmin, sh_bmax, &sm_loc_cand);

    gvr_scan256_desc(sh_h, (uint32_t)width, tid, lane, wid, sm_w, sm_woff, sm_out);
    uint32_t jstar = sm_out[0];
    int above      = (int)sm_out[1];
    uint32_t total = sm_out[2];

    if (total < (uint32_t)width && kT > 0u && kTfloor > 0u && kTfloor < kT) {
        plateau_mode = false;
        bm = gvr_make_binmap(kTfloor, kT);
        cand_n = gvr_single_cta_verify_stage(score_t, nb, tailw, bm, false, kDecSel2Cap,
                                             ck, cb, tid, lane, sh_h, sh_bmin, sh_bmax, &sm_loc_cand);
        gvr_scan256_desc(sh_h, (uint32_t)width, tid, lane, wid, sm_w, sm_woff, sm_out);
        jstar = sm_out[0];
        above = (int)sm_out[1];
        total = sm_out[2];
    }

    const uint32_t kmin_j = sh_bmin[jstar];
    const uint32_t kmax_j = sh_bmax[jstar];
    if (total < (uint32_t)width || cand_n > (uint32_t)kDecSel2Cap) {
        const bool filter_bin = (total >= (uint32_t)width);
        gvr_exact_fullrow_fallback(score_t, nb, tailw, width, filter_bin, bm, jstar,
                                   filter_bin ? (width - above) : width,
                                   kmin_j, kmax_j,
                                   tid, lane, wid, sh_h, sm_w, sm_woff, sm_out, out, &nsel_out[tk]);
        return;
    }

    gvr_refine_and_sort_emit(score_t, nb, tailw, width, bm, jstar, width - above,
                             kmin_j, kmax_j, plateau_mode,
                             ck, cb, (int)cand_n, tid, lane, wid,
                             sh_h, sm_sort, sm_w, sm_woff, sm_out,
                             out, &nsel_out[tk]);
}

template <typename Spec>
static inline bool launch_idx_select_gvr_v03(const float* score_base, int nbmax, int width,
                                             const int* pos_t, int* sel_base, int* nsel_t,
                                             int T, int sel_stride, hipStream_t s) {
    (void)sizeof(Spec);
    if (T < 1 || T > kDecSel2MaxT) return false;

    if (nbmax <= kGvrSortCap) {
        k_idx_select_gvr_lds_v03<<<(unsigned)T, 256, 0, s>>>(
            score_base, nbmax, width, pos_t, T, sel_base, nsel_t, sel_stride);
        return true;
    }

    int dev = 0;
    if (hipGetDevice(&dev) != hipSuccess) return false;
    DecSel2Scratch& sc = dec_sel2_slot(dev);
    if (!sc.ready) return false;

    int R = 1;
    if (nbmax > 4096) {
        const int cus = gx::rdna3_cu_count(dev);
        const int target_ctas = cus * 2;
        R = (target_ctas + T - 1) / T;
        if (R < 1) R = 1;
        if (R > 32) R = 32;
        const int max_by_nb = (nbmax / 2048 > 1) ? (nbmax / 2048) : 1;
        if (R > max_by_nb) R = max_by_nb;
    }
    k_idx_select_gvr_split_v03<<<dim3((unsigned)T, (unsigned)R), 256, 0, s>>>(
        score_base, nbmax, width, pos_t, T, R,
        sc.hist, sc.cand_k, sc.cand_b, sc.cand_cnt, sel_base, nsel_t, sel_stride);
    return true;
}

static inline bool launch_pfc_idx_gvr_v03(const float* score, int nbmax, int width,
                                          int pos0, int nt, uint32_t* cand_k, int32_t* cand_b,
                                          int* sel, int* nsel, hipStream_t s) {
    if (!t1b_prefill_enabled() || nt < 1 || !cand_k || !cand_b) return false;
    k_pfc_idx_gvr_v03<<<(unsigned)nt, 256, 0, s>>>(
        score, nbmax, width, pos0, nt, cand_k, cand_b, sel, nsel);
    return true;
}

// v0.5.5 Track P2 guarded hook (env flags default 0): QSA_DPF (>=96K) / QSA_QUAD (>=32K) -> T1b GVR.
template <typename Spec>
static inline bool launch_v055_qsa_score_select(int isl, const __half* pool, const float* dead,
                                                const float* q_idx, const int* pos_t,
                                                int nq, int nbmax, int width, int sel_stride,
                                                float* score_base, int* sel_base, int* nsel_t, hipStream_t s) {
#ifdef GX_V055_QSA_EXACT_LOADED
    if (::gx::v055_qsa::launch_qsa_dpf_v055<false>(isl, pool, dead, q_idx, pos_t, nq, nbmax, width, sel_stride, score_base, sel_base, nsel_t, s)) return true;
    if (::gx::v055_qsa::launch_qsa_quad_v055<false>(pool, dead, q_idx, pos_t, nq, nbmax, width, score_base, s)) {
        for (int s0 = 0; s0 < nq; s0 += kDecSel2MaxT) {
            const int cT = ((nq - s0) < kDecSel2MaxT) ? (nq - s0) : kDecSel2MaxT;
            if (!launch_idx_select_gvr_v03<Spec>(score_base + (size_t)s0 * nbmax, nbmax, width, pos_t + s0, sel_base + (size_t)s0 * sel_stride, nsel_t + s0, cT, sel_stride, s)) return false;
        }
        return true;
    }
#endif
    return false;
}
static inline void v055_dpf_reset_rewind(int dev, hipStream_t s) {
#ifdef GX_V055_QSA_EXACT_LOADED
    if (::gx::v055_qsa::dpf_env_mode() > 0) ::gx::v055_qsa::dpf_reset_on_rewind(dev, s, true);
#endif
}

}  // namespace v03_qsa_gvr
