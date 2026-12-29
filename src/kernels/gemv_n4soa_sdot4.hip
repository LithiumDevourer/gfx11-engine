// §44.12 STEP 1 -- compact, 100%-lossless 4-bit "N4SoA" weight layout decoded with hardware
// v_dot4_i32_i8.  Same algebra as the §44.11 I8SoA form (see gemv_i8soa_sdot4.hip), but the codes
// are packed as 4-bit nibbles, so a 32-weight block costs 16 B of codes + 8 B of float2 (d,m) =
// 0.75 B/weight instead of 1.25 B/weight: 1.67x less cold DRAM traffic at identical precision.
//
// Only the two types whose 32-value group is a single (d, m) affine map with a fixed code origin
// qualify -- Q4_K (w = d*q - m, q in [0,15]) and Q4_0 (w = d*(q-8) -> w = d*q - 8d, q in [0,15]).
// Everything else stays on I8SoA (Q5_K/Q3_K/Q6_K/Q2_0 have non-nibble or per-16 structure; IQ4_XS
// is a 4-bit *index* into kvalues_iq4nl, which is not affine and would need a per-element LUT).
//
// Nibble order is GGML's: byte j carries code j in its low nibble and code j+16 in its high
// nibble, so dword k of the uint4 yields codes 4k..4k+3 (low) and 16+4k..16+4k+3 (high) -- both
// contiguous int8 lanes that feed one sdot4 each against the matching Q8_1 activation dword.
#pragma once

#include "kernels/kacq_s50.cuh"

namespace gxi {

// ---------------------------------------------------------------- geometry
inline size_t n4soa_codes_bytes(int64_t M, int64_t K) {
    const size_t raw = (size_t)(M * (K >> 1));       // K/2 bytes per row
    return (raw + 255u) & ~(size_t)255u;
}
inline size_t n4soa_bytes(int64_t M, int64_t K) {
    return n4soa_codes_bytes(M, K) + 8u * (size_t)M * (size_t)(K >> 5);
}
// Types with a 32-wide (d, m) affine group and a nibble-wide code range.
inline bool n4soa_type_ok(uint32_t type) { return type == gx::kT_Q4_0 || type == gx::kT_Q4_K; }
// The code origin: w = d*(n + cmin) - m with n = q - cmin in [0,15].
inline int n4soa_cmin(uint32_t type) { return (type == gx::kT_Q4_0) ? -8 : 0; }

// ------------------------------------------------------------------ the GEMV
template <int ROWS, int WPB>
__global__ void k_gemv_n4soa_sdot4(const uint8_t* __restrict__ Wq, const float2* __restrict__ Wdm,
                                   const float* __restrict__ x, float* __restrict__ y, int64_t M,
                                   int64_t K, int accum, int coop = 1) {
    GX_KACQ();
    extern __shared__ __align__(16) char bq_raw[];
    BlockQ8_1* bq = (BlockQ8_1*)bq_raw;
    const int64_t nb = K >> 5;
    ibq_make_block(x, bq, nb, coop);
    __syncthreads();

    const int lane = (int)(threadIdx.x & 31u);
    const int wid = (int)(threadIdx.x >> 5);
    const int sub = (ROWS == 2) ? (lane >> 4) : 0;
    const int nl = (ROWS == 2) ? 16 : 32;
    const int hlane = (ROWS == 2) ? (lane & 15) : lane;
    const int64_t row = (int64_t)(blockIdx.x * WPB + wid) * ROWS + sub;
    if (row >= M) return;

    const uint8_t* wrow = Wq + row * (K >> 1);
    const float2* drow = Wdm + row * (K >> 5);
    float acc = 0.0f;
    for (int64_t b = hlane; b < nb; b += nl) {
        const uint4 w = *(const uint4*)(wrow + (b << 4));
        const BlockQ8_1& bk = bq[b];
        const uint4 qx = *(const uint4*)(bk.qs);          // activation codes 0..15
        const uint4 qy = *(const uint4*)(bk.qs + 16);     // activation codes 16..31
        int a = sdot4((int)(w.x & 0x0F0F0F0Fu), (int)qx.x, 0);
        a = sdot4((int)(w.y & 0x0F0F0F0Fu), (int)qx.y, a);
        a = sdot4((int)(w.z & 0x0F0F0F0Fu), (int)qx.z, a);
        a = sdot4((int)(w.w & 0x0F0F0F0Fu), (int)qx.w, a);
        a = sdot4((int)((w.x >> 4) & 0x0F0F0F0Fu), (int)qy.x, a);
        a = sdot4((int)((w.y >> 4) & 0x0F0F0F0Fu), (int)qy.y, a);
        a = sdot4((int)((w.z >> 4) & 0x0F0F0F0Fu), (int)qy.z, a);
        a = sdot4((int)((w.w >> 4) & 0x0F0F0F0Fu), (int)qy.w, a);
        const float2 dm = drow[b];
        acc = fmaf(dm.x * bk.d, (float)a, acc) - dm.y * (bk.d * (bk.sy0 + bk.sy1));
    }
    if (ROWS == 2) {
#pragma unroll
        for (int o = 8; o > 0; o >>= 1) acc += __shfl_down(acc, o, 16);
        if (hlane == 0) {
            if (accum) y[row] += acc;
            else y[row] = acc;
        }
    } else {
        acc = warp_red(acc);
        if (lane == 0) {
            if (accum) y[row] += acc;
            else y[row] = acc;
        }
    }
}

// Same, but the Q8_1 activations come from a pre-quantised global buffer (shared-x_q8 callers).
template <int ROWS, int WPB>
__global__ void k_gemv_n4soa_sdot4_qx(const uint8_t* __restrict__ Wq,
                                      const float2* __restrict__ Wdm,
                                      const BlockQ8_1* __restrict__ xq, float* __restrict__ y,
                                      int64_t M, int64_t K, int accum) {
    GX_KACQ();
    extern __shared__ __align__(16) char bq_raw[];
    BlockQ8_1* bq = (BlockQ8_1*)bq_raw;
    const int64_t nb = K >> 5;
    for (int64_t b = (int64_t)threadIdx.x; b < nb; b += (int64_t)blockDim.x) bq[b] = xq[b];
    __syncthreads();

    const int lane = (int)(threadIdx.x & 31u);
    const int wid = (int)(threadIdx.x >> 5);
    const int sub = (ROWS == 2) ? (lane >> 4) : 0;
    const int nl = (ROWS == 2) ? 16 : 32;
    const int hlane = (ROWS == 2) ? (lane & 15) : lane;
    const int64_t row = (int64_t)(blockIdx.x * WPB + wid) * ROWS + sub;
    if (row >= M) return;

    const uint8_t* wrow = Wq + row * (K >> 1);
    const float2* drow = Wdm + row * (K >> 5);
    float acc = 0.0f;
    for (int64_t b = hlane; b < nb; b += nl) {
        const uint4 w = *(const uint4*)(wrow + (b << 4));
        const BlockQ8_1& bk = bq[b];
        const uint4 qx = *(const uint4*)(bk.qs);
        const uint4 qy = *(const uint4*)(bk.qs + 16);
        int a = sdot4((int)(w.x & 0x0F0F0F0Fu), (int)qx.x, 0);
        a = sdot4((int)(w.y & 0x0F0F0F0Fu), (int)qx.y, a);
        a = sdot4((int)(w.z & 0x0F0F0F0Fu), (int)qx.z, a);
        a = sdot4((int)(w.w & 0x0F0F0F0Fu), (int)qx.w, a);
        a = sdot4((int)((w.x >> 4) & 0x0F0F0F0Fu), (int)qy.x, a);
        a = sdot4((int)((w.y >> 4) & 0x0F0F0F0Fu), (int)qy.y, a);
        a = sdot4((int)((w.z >> 4) & 0x0F0F0F0Fu), (int)qy.z, a);
        a = sdot4((int)((w.w >> 4) & 0x0F0F0F0Fu), (int)qy.w, a);
        const float2 dm = drow[b];
        acc = fmaf(dm.x * bk.d, (float)a, acc) - dm.y * (bk.d * (bk.sy0 + bk.sy1));
    }
    if (ROWS == 2) {
#pragma unroll
        for (int o = 8; o > 0; o >>= 1) acc += __shfl_down(acc, o, 16);
        if (hlane == 0) {
            if (accum) y[row] += acc;
            else y[row] = acc;
        }
    } else {
        acc = warp_red(acc);
        if (lane == 0) {
            if (accum) y[row] += acc;
            else y[row] = acc;
        }
    }
}

// ------------------------------------------------------------------ host launch
static inline void gemv_n4soa(const void* blob, int rows_per_warp, const float* x, float* y,
                             int64_t M, int64_t K, int accum, hipStream_t s) {
    const uint8_t* Wq = (const uint8_t*)blob;
    const float2* Wdm = (const float2*)(Wq + n4soa_codes_bytes(M, K));
    const size_t smem = (size_t)(K >> 5) * sizeof(BlockQ8_1);
    const int coop = (gx::s1_mask() & 2) ? 1 : 0;
    if (rows_per_warp == 2) {
        const int wpb = 4;
        const int blocks = (int)((M + 2 * wpb - 1) / (2 * wpb));
        k_gemv_n4soa_sdot4<2, 4><<<blocks, 256, smem, s>>>(Wq, Wdm, x, y, M, K, accum, coop);
    } else {
        const int wpb = 8;
        const int blocks = (int)((M + wpb - 1) / wpb);
        k_gemv_n4soa_sdot4<1, 8><<<blocks, 256, smem, s>>>(Wq, Wdm, x, y, M, K, accum, coop);
    }
}

static inline void gemv_n4soa_qx(const void* blob, int rows_per_warp, const void* xq, float* y,
                                int64_t M, int64_t K, int accum, hipStream_t s) {
    const uint8_t* Wq = (const uint8_t*)blob;
    const float2* Wdm = (const float2*)(Wq + n4soa_codes_bytes(M, K));
    const BlockQ8_1* xq1 = (const BlockQ8_1*)xq;
    const size_t smem = (size_t)(K >> 5) * sizeof(BlockQ8_1);
    if (rows_per_warp == 2) {
        const int wpb = 4;
        const int blocks = (int)((M + 2 * wpb - 1) / (2 * wpb));
        k_gemv_n4soa_sdot4_qx<2, 4><<<blocks, 256, smem, s>>>(Wq, Wdm, xq1, y, M, K, accum);
    } else {
        const int wpb = 8;
        const int blocks = (int)((M + wpb - 1) / wpb);
        k_gemv_n4soa_sdot4_qx<1, 8><<<blocks, 256, smem, s>>>(Wq, Wdm, xq1, y, M, K, accum);
    }
}

// ------------------------------------------------------------------ weight repack (host)
// Exact by construction: the nibble is the native int8 code shifted by `cmin`, and the new min term
// absorbs the shift analytically (w = d*q - m == d*(n+cmin) - m == d*n - (m - d*cmin)).  For Q4_0
// (m = 0, cmin = -8) that is m' = 8d, an exact power-of-two scaling; for Q4_K cmin = 0 so m' = m.
inline bool n4soa_repack(const uint8_t* src, uint32_t type, int64_t ne0, int64_t nrows,
                         const int64_t* rowmap, std::vector<uint8_t>& out, std::string* err) {
    if (!src) { if (err) *err = "n4soa_repack: null source"; return false; }
    if (!n4soa_type_ok(type)) { if (err) *err = "n4soa_repack: type not nibble-affine"; return false; }
    if ((ne0 % 32) != 0) { if (err) *err = "n4soa_repack: ne0 % 32 != 0"; return false; }
    const int64_t rb = gx::row_bytes(type, ne0);
    if (rb <= 0) { if (err) *err = "n4soa_repack: bad row_bytes"; return false; }
    const int cmin = n4soa_cmin(type);
    const size_t cb = n4soa_codes_bytes(nrows, ne0);
    out.assign(cb + 8u * (size_t)nrows * (size_t)(ne0 >> 5), 0);
    uint8_t* codes = out.data();
    float2* dm = (float2*)(out.data() + cb);
    const int be = gx::q_elems(type);
    const int bb = gx::q_bytes(type);
    const int64_t ng = ne0 >> 5;                        // 32-value groups
    for (int64_t r = 0; r < nrows; ++r) {
        const int64_t gsrc = rowmap ? rowmap[r] : r;
        const uint8_t* row = src + (size_t)gsrc * (size_t)rb;
        uint8_t* crow = codes + (size_t)r * (size_t)(ne0 >> 1);
        float2* drow = dm + (size_t)r * (size_t)ng;
        for (int64_t gi = 0; gi < ng; ++gi) {
            const int64_t e0 = gi << 5;
            const uint8_t* blk = row + (size_t)(e0 / be) * (size_t)bb;
            const int jl = (int)(e0 % be);
            int8_t c[32];
            float d0 = 0.0f, m0 = 0.0f, d1 = 0.0f, m1 = 0.0f;
            if (!i8soa_group(type, blk, jl, c, &d0, &m0)) {
                if (err) *err = "n4soa_repack: group decode failed";
                return false;
            }
            if (!i8soa_group(type, blk, jl + 16, c + 16, &d1, &m1)) {
                if (err) *err = "n4soa_repack: group decode failed";
                return false;
            }
            // Both halves must share one affine (d, m) -- true for Q4_0 and Q4_K by construction.
            if (d0 != d1 || m0 != m1) { if (err) *err = "n4soa_repack: mixed group scale"; return false; }
            uint8_t* pb = crow + (size_t)gi * 16u;
            for (int j = 0; j < 16; ++j) {
                const int lo = (int)c[j] - cmin;
                const int hi = (int)c[j + 16] - cmin;
                if (lo < 0 || lo > 15 || hi < 0 || hi > 15) {
                    if (err) *err = "n4soa_repack: code outside nibble range";
                    return false;
                }
                pb[j] = (uint8_t)(lo | (hi << 4));
            }
            drow[gi].x = d0;
            drow[gi].y = m0 - d0 * (float)cmin;
        }
    }
    return true;
}

}  // namespace gxi
