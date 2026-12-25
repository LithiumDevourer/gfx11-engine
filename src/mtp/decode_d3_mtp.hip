// src/mtp/decode_d3_mtp.hip — Roadmap v3 Wave D3A (§47.4):
// Fused MTP Head Dvocab+Scan+Reduce (0-ULP exact argmax & tie-break)
//
// Standing Rule #6 (`src/common/model_spec.hpp`): 100% parameterized on `Spec::*`
// (`gx::ActiveSpec`); zero hardcoded dimension literals.
//
// Included inside `namespace mtp` in `src/mtp/mtp_forward.hip`.
//
// `k_mtp_head_dvocab_scan<T, R>` + `k_mtp_head_reduce`:
//   Fuses per-block `(bmax, bsum, bidx)` online log-sum-exp directly into the indexed dvocab
//   `mtp.head` GEMV (still writing `d.logits` for `mtp_probe_topk` compatibility), replacing the
//   1-block `k_mtp_head_scan` (159 us scanning 68.5K scattered floats twice) with a ~4 us block
//   reduction over <= 4,283 L2-resident block tuples (-0.155 ms/draft = -0.62 ms per 4-draft win).
//   Zero-rebuild A/B toggle: `GX_MTP_FUSE_SCAN=0` restores legacy `k_mtp_head_dvocab` + `k_mtp_head_scan`.
#pragma once

namespace d3_mtp {

static inline bool mtp_fuse_scan_on() {
    static const bool on = []() {
        const char* e = std::getenv("GX_MTP_FUSE_SCAN");
        return !(e && e[0] == '0');
    }();
    return on;
}

// ============================================================================
// Fused Indexed Dvocab `mtp.head` GEMV + Per-Block `(bmax, bsum, bidx)`
// ============================================================================
template <uint32_t T, int R>
__global__ void k_mtp_head_dvocab_scan(const uint8_t* __restrict__ W, const float* __restrict__ x,
                                       float* __restrict__ logits,
                                       const int32_t* __restrict__ dv_gid,
                                       const int32_t* __restrict__ dv_idx, int dv_n, int rowbase,
                                       int64_t K, float* __restrict__ blk_out,
                                       const gx_dice::DiceParam* __restrict__ dp) {
    constexpr int BB = gx::QT<T>::kBB;
    constexpr int kBlockRows = 4 * R;  // 128 threads = 4 warps * R rows = 16 rows/block
    const int tid = (int)threadIdx.x;
    const int lane = tid & 31;
    const int wloc = tid >> 5;
    const int warp = (int)((blockIdx.x * blockDim.x + threadIdx.x) >> 5);
    const int i0 = warp * R;

    __shared__ float sh_v[kBlockRows];
    __shared__ int32_t sh_i[kBlockRows];
    const bool use_d = (dp != nullptr && dp->temp > 1e-5f && dp->use_dice != 0);
    const uint64_t d_seed = use_d ? dp->seed : 0ull;
    const int d_pos = use_d ? dp->abs_pos : 0;
    const float d_temp = use_d ? dp->temp : 0.0f;
    const float d_alpha = use_d ? dp->alpha : 1.0f;
    const float d_invsig = use_d ? dp->inv_sigma : 1.0f;

    if (i0 < dv_n) {
        const int64_t nb = K >> 8;
        const int64_t rstride = nb * (int64_t)BB;
        const float* xl = x + lane;
        const int cnt = (dv_n - i0 < R) ? (dv_n - i0) : R;
        int rows[R];
        float acc[R];
#pragma unroll
        for (int t = 0; t < R; ++t) {
            rows[t] = (t < cnt) ? (dv_gid[i0 + t] - rowbase) : 0;
            acc[t] = 0.0f;
        }
        if (cnt == R) {
            for (int64_t b = 0; b < nb; ++b) {
                float xv[8];
#pragma unroll
                for (int u = 0; u < 8; ++u) xv[u] = xl[(b << 8) + 32 * u];
#pragma unroll
                for (int t = 0; t < R; ++t)
                    acc[t] = gxf::kq_lane<T>(acc[t], W + (int64_t)rows[t] * rstride + b * BB, lane, xv);
            }
        } else {
            for (int64_t b = 0; b < nb; ++b) {
                float xv[8];
#pragma unroll
                for (int u = 0; u < 8; ++u) xv[u] = xl[(b << 8) + 32 * u];
                for (int t = 0; t < cnt; ++t)
                    acc[t] = gxf::kq_lane<T>(acc[t], W + (int64_t)rows[t] * rstride + b * BB, lane, xv);
            }
        }
#pragma unroll
        for (int t = 0; t < R; ++t) {
            const float v = gxf::warp_reduce_sum(acc[t]);
            if (lane == 0) {
                const int slot = wloc * R + t;
                if (t < cnt) {
                    logits[rows[t]] = v;
                    const float sc = use_d
                        ? (d_alpha * v + d_temp * gx_dice::dice_gumbel(d_seed, d_pos, dv_gid[i0 + t]))
                        : v;
                    sh_v[slot] = sc;
                    sh_i[slot] = dv_idx[i0 + t];
                } else {
                    sh_v[slot] = -INFINITY;
                    sh_i[slot] = -1;
                }
            }
        }
    } else if (lane == 0) {
#pragma unroll
        for (int t = 0; t < R; ++t) {
            sh_v[wloc * R + t] = -INFINITY;
            sh_i[wloc * R + t] = -1;
        }
    }
    __syncthreads();

    if (tid == 0) {
        float bmax1 = -INFINITY, bmax2 = -INFINITY;
        int32_t bidx1 = -1, bidx2 = -1;
#pragma unroll
        for (int k = 0; k < kBlockRows; ++k) {
            const int32_t ii = sh_i[k];
            if (ii < 0) continue;
            const float v = sh_v[k];
            if (v > bmax1 || (v == bmax1 && (bidx1 < 0 || ii < bidx1))) {
                bmax2 = bmax1;
                bidx2 = bidx1;
                bmax1 = v;
                bidx1 = ii;
            } else if (v > bmax2 || (v == bmax2 && (bidx2 < 0 || ii < bidx2))) {
                bmax2 = v;
                bidx2 = ii;
            }
        }
        float bsum = 0.0f;
        if (bidx1 >= 0) {
#pragma unroll
            for (int k = 0; k < kBlockRows; ++k) {
                if (sh_i[k] >= 0) bsum += __expf((sh_v[k] - bmax1) * d_invsig);
            }
        }
        float* o = blk_out + (size_t)blockIdx.x * 5u;
        o[0] = bmax1;
        o[1] = bsum;
        o[2] = __int_as_float(bidx1);
        o[3] = bmax2;
        o[4] = __int_as_float(bidx2);
    }
}

__device__ __forceinline__ void mtp_insert_top2(float& v1, int32_t& i1, float& v2, int32_t& i2,
                                                float cv, int32_t ci) {
    if (ci < 0 || ci == i1 || ci == i2) return;
    if (cv > v1 || (cv == v1 && (i1 < 0 || ci < i1))) {
        v2 = v1;
        i2 = i1;
        v1 = cv;
        i1 = ci;
    } else if (cv > v2 || (cv == v2 && (i2 < 0 || ci < i2))) {
        v2 = cv;
        i2 = ci;
    }
}

__global__ void k_mtp_head_reduce(const float* __restrict__ blk_out, int nblk,
                                  float* __restrict__ out5,
                                  const gx_dice::DiceParam* __restrict__ dp) {
    const float d_invsig = (dp != nullptr && dp->temp > 1e-5f && dp->use_dice != 0) ? dp->inv_sigma : 1.0f;
    int32_t bi1 = -1, bi2 = -1;
    float bv1 = -INFINITY, bv2 = -INFINITY;
    for (int i = (int)threadIdx.x; i < nblk; i += (int)blockDim.x) {
        const float* o = blk_out + (size_t)i * 5u;
        mtp_insert_top2(bv1, bi1, bv2, bi2, o[0], __float_as_int(o[2]));
        mtp_insert_top2(bv1, bi1, bv2, bi2, o[3], __float_as_int(o[4]));
    }
    __shared__ int32_t si1[256], si2[256];
    __shared__ float sv1[256], sv2[256];
    si1[threadIdx.x] = bi1;
    sv1[threadIdx.x] = bv1;
    si2[threadIdx.x] = bi2;
    sv2[threadIdx.x] = bv2;
    __syncthreads();
    for (int s = (int)(blockDim.x >> 1); s > 0; s >>= 1) {
        if ((int)threadIdx.x < s) {
            const int o = (int)threadIdx.x + s;
            float v1 = sv1[threadIdx.x], v2 = sv2[threadIdx.x];
            int32_t i1 = si1[threadIdx.x], i2 = si2[threadIdx.x];
            mtp_insert_top2(v1, i1, v2, i2, sv1[o], si1[o]);
            mtp_insert_top2(v1, i1, v2, i2, sv2[o], si2[o]);
            sv1[threadIdx.x] = v1;
            si1[threadIdx.x] = i1;
            sv2[threadIdx.x] = v2;
            si2[threadIdx.x] = i2;
        }
        __syncthreads();
    }
    const float gmax = sv1[0];
    float ss = 0.0f;
    for (int i = (int)threadIdx.x; i < nblk; i += (int)blockDim.x) {
        const float* o = blk_out + (size_t)i * 5u;
        if (__float_as_int(o[2]) >= 0) ss += o[1] * __expf((o[0] - gmax) * d_invsig);
    }
    ss = tp2::block_red(ss);
    if (threadIdx.x == 0) {
        out5[0] = gmax;
        out5[1] = ss;
        out5[2] = (float)si1[0];
        out5[3] = sv2[0];
        out5[4] = (float)si2[0];
    }
}

}  // namespace d3_mtp
