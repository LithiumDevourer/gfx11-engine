// src/kernels/cpu_moe_avx2.hpp — Stage 3B Vectorized AVX2+FMA+F16C Cold-Expert Fallback.
//
// Provides full 13-format quantized row-dot coverage for x86-64 CPUs without AVX-512
// (Ryzen 1000-5000, Intel Core 12th-15th gen without AVX-512, etc.):
//   IQ4_NL, IQ4_XS, IQ2_S, IQ3_S, IQ3_XXS, Q4_K, Q5_K, Q6_K, Q4_0, Q5_0, Q5_1, Q8_0, Q2_0.
//
// Invariants:
//   - Strictly pure AVX2 + FMA + F16C (0 %zmm, 0 %k0-k7, 0 AVX-512 mnemonics ->
//     STRAY_NON_AVX512_SYMS == 0 under -march=x86-64-v3).
//   - Zero vpgatherdd / vpgatherdq (GUARDRAILS §2.1): reuses the 8 KB L1D iq3s_f32_lut()
//     and branchless bitwise 8-lane sign-mask generation.
//   - Single-source template<bool NTA, bool SINGLE> guarantees exact 0-ULP bit-identical
//     parity between dot_row_avx2_t1 (nact == 1) and dot_row_avx2_n (nact >= 2), so
//     speculative --spec K == --spec 0 achieves DIFF == 0 on AVX2-only CPUs.
//   - All weight loads are unaligned-safe for 32-byte-aligned read-only GGUF mmap rows
//     and odd-stride GGML blocks (18 B, 22 B, 34 B, 98 B, 110 B, 210 B).
#pragma once

#if !defined(__HIP_DEVICE_COMPILE__) && defined(__x86_64__)

#include <cstdint>
#include <cstdlib>
#include <immintrin.h>

#include "common/iq_decode.hpp"
#include "common/iq_tables.hpp"
#include "common/quant_all.hpp"
#include "kernels/mxfp4_rdna3.cuh"

namespace gx {
namespace cpumoe {

static inline bool cpu_moe_no_avx2() {
    const char* e = std::getenv("GX_CPU_MOE_NO_AVX2");
    return (e != nullptr && e[0] != '\0' && e[0] != '0');
}

static inline bool cpu_moe_force_avx2() {
    const char* e = std::getenv("GX_CPU_MOE_FORCE_AVX2");
    return (e != nullptr && e[0] != '\0' && e[0] != '0');
}

static inline bool cpu_moe_hw_avx2() {
    return __builtin_cpu_supports("avx2") &&
           __builtin_cpu_supports("fma") &&
           __builtin_cpu_supports("f16c");
}

static inline bool cpu_moe_avx2_supported() {
    if (cpu_moe_no_avx2()) return false;
    return cpu_moe_hw_avx2();
}

__attribute__((always_inline, target("avx2,fma,f16c")))
static inline float hsum256_ps_avx2(__m256 v) {
    const __m128 lo = _mm256_castps256_ps128(v);
    const __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s = _mm_add_ps(lo, hi);
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
    return _mm_cvtss_f32(s);
}

// Branchless 8-lane IEEE-754 sign flip from an 8-bit sign mask (zero LUT, zero AVX-512).
__attribute__((always_inline, target("avx2,fma,f16c")))
static inline __m256 sign8_avx2(__m256 w, uint8_t mask8, __m256i vbit) {
    const __m256i vs   = _mm256_and_si256(_mm256_set1_epi32((int)mask8), vbit);
    const __m256i vneg = _mm256_slli_epi32(_mm256_cmpeq_epi32(vs, vbit), 31);
    return _mm256_xor_ps(w, _mm256_castsi256_ps(vneg));
}

// Add 16 to each 32-bit lane whose corresponding bit in mask8 is 1 (pure AVX2 for Q5_0/Q5_1).
__attribute__((always_inline, target("avx2,fma,f16c")))
static inline __m256i add16_mask8_avx2(__m256i q4, uint8_t mask8, __m256i vbit, __m256i v16) {
    const __m256i vs   = _mm256_and_si256(_mm256_set1_epi32((int)mask8), vbit);
    const __m256i vadd = _mm256_and_si256(_mm256_cmpeq_epi32(vs, vbit), v16);
    return _mm256_add_epi32(q4, vadd);
}

__attribute__((always_inline, target("avx2,fma,f16c")))
static inline __m256 load_iq3s_f32_8_avx2(const float (*tbl)[4], uint32_t i0, uint32_t i1) {
    const __m128 lo = _mm_load_ps(tbl[i0]);
    const __m128 hi = _mm_load_ps(tbl[i1]);
    return _mm256_insertf128_ps(_mm256_castps128_ps256(lo), hi, 1);
}

__attribute__((always_inline, target("avx2,fma,f16c")))
static inline __m256 unpack8_q20_avx2(uint32_t q32, __m256i vsh, __m256i vm3, __m256i vm1) {
    const __m256i v = _mm256_srlv_epi32(_mm256_set1_epi32((int)q32), vsh);
    return _mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_and_si256(v, vm3), vm1));
}

// Shared 0-ULP 32-weight scaled fold:
//   sub_lo = w10 * xp[16..23] + w00 * xp[0..7]   -> acc0 = vsc * sub_lo + acc0
//   sub_hi = w11 * xp[24..31] + w01 * xp[8..15]  -> acc1 = vsc * sub_hi + acc1
template <bool SINGLE>
__attribute__((always_inline, target("avx2,fma,f16c")))
static inline void fold_quad32_avx2(__m256 vsc, __m256 w00, __m256 w01, __m256 w10, __m256 w11,
                                    int xoff, const float* __restrict__ x0,
                                    const float* const* ax, int nact,
                                    __m256* acc0, __m256* acc1) {
    if constexpr (SINGLE) {
        const float* xp = x0 + xoff;
        const __m256 slo = _mm256_fmadd_ps(w10, _mm256_loadu_ps(xp + 16),
                                           _mm256_mul_ps(w00, _mm256_loadu_ps(xp)));
        const __m256 shi = _mm256_fmadd_ps(w11, _mm256_loadu_ps(xp + 24),
                                           _mm256_mul_ps(w01, _mm256_loadu_ps(xp + 8)));
        acc0[0] = _mm256_fmadd_ps(vsc, slo, acc0[0]);
        acc1[0] = _mm256_fmadd_ps(vsc, shi, acc1[0]);
    } else {
        for (int a = 0; a < nact; ++a) {
            const float* xp = ax[a] + xoff;
            const __m256 slo = _mm256_fmadd_ps(w10, _mm256_loadu_ps(xp + 16),
                                               _mm256_mul_ps(w00, _mm256_loadu_ps(xp)));
            const __m256 shi = _mm256_fmadd_ps(w11, _mm256_loadu_ps(xp + 24),
                                               _mm256_mul_ps(w01, _mm256_loadu_ps(xp + 8)));
            acc0[a] = _mm256_fmadd_ps(vsc, slo, acc0[a]);
            acc1[a] = _mm256_fmadd_ps(vsc, shi, acc1[a]);
        }
    }
}

// Shared 0-ULP 32-weight pre-scaled fold (for Q4_K, Q5_K, Q6_K, Q5_1, IQ2_S):
//   acc0 = w00 * xp[0..7]   + acc0;  acc1 = w01 * xp[8..15]  + acc1;
//   acc0 = w10 * xp[16..23] + acc0;  acc1 = w11 * xp[24..31] + acc1;
template <bool SINGLE>
__attribute__((always_inline, target("avx2,fma,f16c")))
static inline void fold_raw32_avx2(__m256 w00, __m256 w01, __m256 w10, __m256 w11,
                                   int xoff, const float* __restrict__ x0,
                                   const float* const* ax, int nact,
                                   __m256* acc0, __m256* acc1) {
    if constexpr (SINGLE) {
        const float* xp = x0 + xoff;
        acc0[0] = _mm256_fmadd_ps(w00, _mm256_loadu_ps(xp), acc0[0]);
        acc1[0] = _mm256_fmadd_ps(w01, _mm256_loadu_ps(xp + 8), acc1[0]);
        acc0[0] = _mm256_fmadd_ps(w10, _mm256_loadu_ps(xp + 16), acc0[0]);
        acc1[0] = _mm256_fmadd_ps(w11, _mm256_loadu_ps(xp + 24), acc1[0]);
    } else {
        for (int a = 0; a < nact; ++a) {
            const float* xp = ax[a] + xoff;
            acc0[a] = _mm256_fmadd_ps(w00, _mm256_loadu_ps(xp), acc0[a]);
            acc1[a] = _mm256_fmadd_ps(w01, _mm256_loadu_ps(xp + 8), acc1[a]);
            acc0[a] = _mm256_fmadd_ps(w10, _mm256_loadu_ps(xp + 16), acc0[a]);
            acc1[a] = _mm256_fmadd_ps(w11, _mm256_loadu_ps(xp + 24), acc1[a]);
        }
    }
}

// Unified 13-format AVX2+FMA+F16C row dot core (always_inline into noinline t1/n wrappers).
template <bool NTA, bool SINGLE>
__attribute__((always_inline, target("avx2,fma,f16c")))
static inline void dot_row_avx2_core(const uint8_t* __restrict__ row, int K, uint32_t type,
                              const float* __restrict__ x0,
                              const float* const* ax, int nact, float* out) {
    constexpr int kArr = SINGLE ? 1 : kMaxT;
    __m256 acc0[kArr];
    __m256 acc1[kArr];
    if constexpr (SINGLE) {
        acc0[0] = _mm256_setzero_ps();
        acc1[0] = _mm256_setzero_ps();
    } else {
        for (int a = 0; a < nact; ++a) {
            acc0[a] = _mm256_setzero_ps();
            acc1[a] = _mm256_setzero_ps();
        }
    }

    if (type == gx::kT_IQ4_NL) {
        const __m128i lut = _mm_loadu_si128((const __m128i*)gx::iq::kvalues_iq4nl);
        const __m128i m0f = _mm_set1_epi8(0x0F);
        const int nsb = K >> 5;
        for (int sb = 0; sb < nsb; ++sb) {
            const uint8_t* blk = row + (size_t)sb * 18;
            if constexpr (NTA) {
                if (sb + 6 < nsb) _mm_prefetch((const char*)(blk + 6 * 18), _MM_HINT_NTA);
            }
            const __m256 vd = _mm256_set1_ps(_cvtsh_ss(gx::u16_load(blk)));
            const __m128i qb = _mm_loadu_si128((const __m128i*)(blk + 2));
            const __m128i b0 = _mm_shuffle_epi8(lut, _mm_and_si128(qb, m0f));
            const __m128i b1 = _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(qb, 4), m0f));
            const __m256 w00 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(b0));
            const __m256 w01 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(b0, 8)));
            const __m256 w10 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(b1));
            const __m256 w11 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(b1, 8)));
            fold_quad32_avx2<SINGLE>(vd, w00, w01, w10, w11, sb << 5, x0, ax, nact, acc0, acc1);
        }
    } else if (type == gx::kT_IQ4_XS) {
        const __m128i lut = _mm_loadu_si128((const __m128i*)gx::iq::kvalues_iq4nl);
        const __m128i m0f = _mm_set1_epi8(0x0F);
        const int nb = K >> 8;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* blk = row + (size_t)b * 136;
            if constexpr (NTA) {
                if (b + 2 < nb) {
                    const char* pf = (const char*)(blk + 2 * 136);
                    _mm_prefetch(pf, _MM_HINT_NTA);
                    _mm_prefetch(pf + 64, _MM_HINT_NTA);
                    _mm_prefetch(pf + 128, _MM_HINT_NTA);
                }
            }
            const float d = _cvtsh_ss(gx::u16_load(blk));
            const uint32_t sh = gx::u16_load(blk + 2);
            const uint8_t* sl = blk + 4;
            for (int ib = 0; ib < 8; ++ib) {
                const int ls = (int)((sl[ib >> 1] >> (4 * (ib & 1))) & 0xf) |
                               (int)(((sh >> (2 * ib)) & 3u) << 4);
                const __m256 vdl = _mm256_set1_ps(d * (float)(ls - 32));
                const __m128i qb = _mm_loadu_si128((const __m128i*)(blk + 8 + 16 * ib));
                const __m128i b0 = _mm_shuffle_epi8(lut, _mm_and_si128(qb, m0f));
                const __m128i b1 = _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(qb, 4), m0f));
                const __m256 w00 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(b0));
                const __m256 w01 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(b0, 8)));
                const __m256 w10 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(b1));
                const __m256 w11 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(b1, 8)));
                fold_quad32_avx2<SINGLE>(vdl, w00, w01, w10, w11, (b << 8) + (ib << 5),
                                         x0, ax, nact, acc0, acc1);
            }
        }
    } else if (type == gx::kT_IQ2_S) {
        const __m256i vbit = _mm256_setr_epi32(1, 2, 4, 8, 16, 32, 64, 128);
        const int nb = K >> 8;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* blk = row + (size_t)b * 82;
            if constexpr (NTA) {
                if (b + 2 < nb) {
                    const char* pf = (const char*)(blk + 2 * 82);
                    _mm_prefetch(pf, _MM_HINT_NTA);
                    _mm_prefetch(pf + 64, _MM_HINT_NTA);
                }
            }
            const float d = _cvtsh_ss(gx::u16_load(blk));
            const uint8_t* qs = blk + 2;
            const uint8_t* qh = blk + 66;
            const uint8_t* sc = blk + 74;
            for (int ib = 0; ib < 8; ++ib) {
                const __m256 vd0 = _mm256_set1_ps(d * (0.5f + (float)(sc[ib] & 0xf)) * 0.25f);
                const __m256 vd1 = _mm256_set1_ps(d * (0.5f + (float)(sc[ib] >> 4)) * 0.25f);
                const uint32_t qhi = qh[ib];
                const uint8_t* qib = qs + 4 * ib;
                const uint64_t g0 = gx::iq::iq2s_grid[(uint32_t)qib[0] | ((qhi << 8) & 0x300u)];
                const uint64_t g1 = gx::iq::iq2s_grid[(uint32_t)qib[1] | ((qhi << 6) & 0x300u)];
                const uint64_t g2 = gx::iq::iq2s_grid[(uint32_t)qib[2] | ((qhi << 4) & 0x300u)];
                const uint64_t g3 = gx::iq::iq2s_grid[(uint32_t)qib[3] | ((qhi << 2) & 0x300u)];
                const __m256 w00 = _mm256_mul_ps(
                    vd0, sign8_avx2(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_cvtsi64_si128((long long)g0))),
                                    qib[32], vbit));
                const __m256 w01 = _mm256_mul_ps(
                    vd0, sign8_avx2(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_cvtsi64_si128((long long)g1))),
                                    qib[33], vbit));
                const __m256 w10 = _mm256_mul_ps(
                    vd1, sign8_avx2(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_cvtsi64_si128((long long)g2))),
                                    qib[34], vbit));
                const __m256 w11 = _mm256_mul_ps(
                    vd1, sign8_avx2(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_cvtsi64_si128((long long)g3))),
                                    qib[35], vbit));
                fold_raw32_avx2<SINGLE>(w00, w01, w10, w11, (b << 8) + (ib << 5),
                                        x0, ax, nact, acc0, acc1);
            }
        }
    } else if (type == gx::kT_IQ3_S) {
        const float (*tbl)[4] = iq3s_f32_lut();
        const __m256i vbit = _mm256_setr_epi32(1, 2, 4, 8, 16, 32, 64, 128);
        const int nb = K >> 8;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* blk = row + (size_t)b * 110;
            if constexpr (NTA) {
                if (b + 2 < nb) {
                    const char* pf = (const char*)(blk + 2 * 110);
                    _mm_prefetch(pf, _MM_HINT_NTA);
                    _mm_prefetch(pf + 64, _MM_HINT_NTA);
                }
            }
            const float d = _cvtsh_ss(gx::u16_load(blk));
            const uint8_t* qh = blk + 66;
            const uint8_t* signs = blk + 74;
            const uint8_t* sc = blk + 106;
            for (int ib = 0; ib < 8; ++ib) {
                const int scb = sc[ib >> 1];
                const __m256 vdb =
                    _mm256_set1_ps(d * (1.0f + 2.0f * (float)((ib & 1) == 0 ? (scb & 0xf) : (scb >> 4))));
                const uint32_t qhb = qh[ib];
                const uint8_t* qs = blk + 2 + 8 * ib;
                const uint8_t* sgp = signs + 4 * ib;
                const __m256 w00 = sign8_avx2(
                    load_iq3s_f32_8_avx2(tbl,
                                         (uint32_t)qs[0] | ((qhb << 8) & 256u),
                                         (uint32_t)qs[1] | ((qhb << 7) & 256u)),
                    sgp[0], vbit);
                const __m256 w01 = sign8_avx2(
                    load_iq3s_f32_8_avx2(tbl,
                                         (uint32_t)qs[2] | ((qhb << 6) & 256u),
                                         (uint32_t)qs[3] | ((qhb << 5) & 256u)),
                    sgp[1], vbit);
                const __m256 w10 = sign8_avx2(
                    load_iq3s_f32_8_avx2(tbl,
                                         (uint32_t)qs[4] | ((qhb << 4) & 256u),
                                         (uint32_t)qs[5] | ((qhb << 3) & 256u)),
                    sgp[2], vbit);
                const __m256 w11 = sign8_avx2(
                    load_iq3s_f32_8_avx2(tbl,
                                         (uint32_t)qs[6] | ((qhb << 2) & 256u),
                                         (uint32_t)qs[7] | ((qhb << 1) & 256u)),
                    sgp[3], vbit);
                fold_quad32_avx2<SINGLE>(vdb, w00, w01, w10, w11, (b << 8) + (ib << 5),
                                         x0, ax, nact, acc0, acc1);
            }
        }
    } else if (type == gx::kT_IQ3_XXS) {
        const __m256i vbit = _mm256_setr_epi32(1, 2, 4, 8, 16, 32, 64, 128);
        const int nb = K >> 8;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* blk = row + (size_t)b * 98;
            if constexpr (NTA) {
                if (b + 2 < nb) {
                    const char* pf = (const char*)(blk + 2 * 98);
                    _mm_prefetch(pf, _MM_HINT_NTA);
                    _mm_prefetch(pf + 64, _MM_HINT_NTA);
                }
            }
            const float d = _cvtsh_ss(gx::u16_load(blk));
            const uint8_t* qs = blk + 2;
            for (int ib = 0; ib < 8; ++ib) {
                const uint32_t aux32 = gx::u32_load(blk + 66 + 4 * ib);
                const __m256 vdb = _mm256_set1_ps(d * (0.5f + (float)(aux32 >> 28)) * 0.5f);
                const uint8_t* qib = qs + 8 * ib;
                const uint64_t p0 = (uint64_t)gx::iq::iq3xxs_grid[qib[0]] |
                                    ((uint64_t)gx::iq::iq3xxs_grid[qib[1]] << 32);
                const uint64_t p1 = (uint64_t)gx::iq::iq3xxs_grid[qib[2]] |
                                    ((uint64_t)gx::iq::iq3xxs_grid[qib[3]] << 32);
                const uint64_t p2 = (uint64_t)gx::iq::iq3xxs_grid[qib[4]] |
                                    ((uint64_t)gx::iq::iq3xxs_grid[qib[5]] << 32);
                const uint64_t p3 = (uint64_t)gx::iq::iq3xxs_grid[qib[6]] |
                                    ((uint64_t)gx::iq::iq3xxs_grid[qib[7]] << 32);
                const __m256 w00 = sign8_avx2(
                    _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_cvtsi64_si128((long long)p0))),
                    gx::iq::ksigns_iq2xs[aux32 & 127u], vbit);
                const __m256 w01 = sign8_avx2(
                    _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_cvtsi64_si128((long long)p1))),
                    gx::iq::ksigns_iq2xs[(aux32 >> 7) & 127u], vbit);
                const __m256 w10 = sign8_avx2(
                    _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_cvtsi64_si128((long long)p2))),
                    gx::iq::ksigns_iq2xs[(aux32 >> 14) & 127u], vbit);
                const __m256 w11 = sign8_avx2(
                    _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_cvtsi64_si128((long long)p3))),
                    gx::iq::ksigns_iq2xs[(aux32 >> 21) & 127u], vbit);
                fold_quad32_avx2<SINGLE>(vdb, w00, w01, w10, w11, (b << 8) + (ib << 5),
                                         x0, ax, nact, acc0, acc1);
            }
        }
    } else if (type == gx::kT_Q4_K) {
        const __m128i m0f = _mm_set1_epi8(0x0F);
        const int nb = K >> 8;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* blk = row + (size_t)b * 144;
            if constexpr (NTA) {
                if (b + 2 < nb) {
                    const char* pf = (const char*)(blk + 2 * 144);
                    _mm_prefetch(pf, _MM_HINT_NTA);
                    _mm_prefetch(pf + 64, _MM_HINT_NTA);
                    _mm_prefetch(pf + 128, _MM_HINT_NTA);
                }
            }
            const float d = _cvtsh_ss(gx::u16_load(blk));
            const float dmin = _cvtsh_ss(gx::u16_load(blk + 2));
            for (int ib = 0; ib < 8; ++ib) {
                const int j64 = ib >> 1, sub = ib & 1;
                uint8_t sc, m;
                gx::get_scale_min_k4(ib, blk + 4, &sc, &m);
                const __m256 vd1 = _mm256_set1_ps(d * (float)sc);
                const __m256 vm1 = _mm256_set1_ps(dmin * (float)m);
                const uint8_t* q = blk + 16 + j64 * 32;
                const __m128i qb0 = _mm_loadu_si128((const __m128i*)q);
                const __m128i qb1 = _mm_loadu_si128((const __m128i*)(q + 16));
                const __m128i nib0 = sub ? _mm_and_si128(_mm_srli_epi16(qb0, 4), m0f) : _mm_and_si128(qb0, m0f);
                const __m128i nib1 = sub ? _mm_and_si128(_mm_srli_epi16(qb1, 4), m0f) : _mm_and_si128(qb1, m0f);
                const __m256 w00 = _mm256_fmsub_ps(vd1, _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(nib0)), vm1);
                const __m256 w01 = _mm256_fmsub_ps(vd1, _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(nib0, 8))), vm1);
                const __m256 w10 = _mm256_fmsub_ps(vd1, _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(nib1)), vm1);
                const __m256 w11 = _mm256_fmsub_ps(vd1, _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(nib1, 8))), vm1);
                fold_raw32_avx2<SINGLE>(w00, w01, w10, w11, (b << 8) + (ib << 5),
                                        x0, ax, nact, acc0, acc1);
            }
        }
    } else if (type == gx::kT_Q5_K) {
        const __m128i m0f = _mm_set1_epi8(0x0F);
        const __m256i v1  = _mm256_set1_epi32(1);
        const int nb = K >> 8;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* blk = row + (size_t)b * 176;
            if constexpr (NTA) {
                if (b + 2 < nb) {
                    const char* pf = (const char*)(blk + 2 * 176);
                    _mm_prefetch(pf, _MM_HINT_NTA);
                    _mm_prefetch(pf + 64, _MM_HINT_NTA);
                    _mm_prefetch(pf + 128, _MM_HINT_NTA);
                }
            }
            const float d = _cvtsh_ss(gx::u16_load(blk));
            const float dmin = _cvtsh_ss(gx::u16_load(blk + 2));
            const uint8_t* qh = blk + 16;
            const __m128i qh0 = _mm_loadu_si128((const __m128i*)qh);
            const __m128i qh1 = _mm_loadu_si128((const __m128i*)(qh + 16));
            const __m256i qh00 = _mm256_cvtepu8_epi32(qh0);
            const __m256i qh01 = _mm256_cvtepu8_epi32(_mm_srli_si128(qh0, 8));
            const __m256i qh10 = _mm256_cvtepu8_epi32(qh1);
            const __m256i qh11 = _mm256_cvtepu8_epi32(_mm_srli_si128(qh1, 8));
            for (int ib = 0; ib < 8; ++ib) {
                const int j64 = ib >> 1, sub = ib & 1;
                uint8_t sc, m;
                gx::get_scale_min_k4(ib, blk + 4, &sc, &m);
                const __m256 vd1 = _mm256_set1_ps(d * (float)sc);
                const __m256 vm1 = _mm256_set1_ps(dmin * (float)m);
                const uint8_t* ql = blk + 48 + j64 * 32;
                const __m128i qb0 = _mm_loadu_si128((const __m128i*)ql);
                const __m128i qb1 = _mm_loadu_si128((const __m128i*)(ql + 16));
                const __m128i nib0 = sub ? _mm_and_si128(_mm_srli_epi16(qb0, 4), m0f) : _mm_and_si128(qb0, m0f);
                const __m128i nib1 = sub ? _mm_and_si128(_mm_srli_epi16(qb1, 4), m0f) : _mm_and_si128(qb1, m0f);
                const __m128i v_ib = _mm_cvtsi32_si128(ib);
                const __m256i hb00 = _mm256_slli_epi32(_mm256_and_si256(_mm256_srl_epi32(qh00, v_ib), v1), 4);
                const __m256i hb01 = _mm256_slli_epi32(_mm256_and_si256(_mm256_srl_epi32(qh01, v_ib), v1), 4);
                const __m256i hb10 = _mm256_slli_epi32(_mm256_and_si256(_mm256_srl_epi32(qh10, v_ib), v1), 4);
                const __m256i hb11 = _mm256_slli_epi32(_mm256_and_si256(_mm256_srl_epi32(qh11, v_ib), v1), 4);
                const __m256 w00 = _mm256_fmsub_ps(vd1, _mm256_cvtepi32_ps(_mm256_or_si256(_mm256_cvtepu8_epi32(nib0), hb00)), vm1);
                const __m256 w01 = _mm256_fmsub_ps(vd1, _mm256_cvtepi32_ps(_mm256_or_si256(_mm256_cvtepu8_epi32(_mm_srli_si128(nib0, 8)), hb01)), vm1);
                const __m256 w10 = _mm256_fmsub_ps(vd1, _mm256_cvtepi32_ps(_mm256_or_si256(_mm256_cvtepu8_epi32(nib1), hb10)), vm1);
                const __m256 w11 = _mm256_fmsub_ps(vd1, _mm256_cvtepi32_ps(_mm256_or_si256(_mm256_cvtepu8_epi32(_mm_srli_si128(nib1, 8)), hb11)), vm1);
                fold_raw32_avx2<SINGLE>(w00, w01, w10, w11, (b << 8) + (ib << 5),
                                        x0, ax, nact, acc0, acc1);
            }
        }
    } else if (type == gx::kT_Q6_K) {
        const __m128i m0f = _mm_set1_epi8(0x0F);
        const __m128i m03 = _mm_set1_epi8(0x03);
        const __m128i v32 = _mm_set1_epi8(32);
        const int nb = K >> 8;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* blk = row + (size_t)b * 210;
            if constexpr (NTA) {
                if (b + 2 < nb) {
                    const char* pf = (const char*)(blk + 2 * 210);
                    _mm_prefetch(pf, _MM_HINT_NTA);
                    _mm_prefetch(pf + 64, _MM_HINT_NTA);
                    _mm_prefetch(pf + 128, _MM_HINT_NTA);
                }
            }
            const float d = _cvtsh_ss(gx::u16_load(blk + 208));
            for (int ib = 0; ib < 8; ++ib) {
                const int n = ib >> 2, qtr = ib & 3;
                const uint8_t* ql = blk + n * 64 + ((qtr & 1) ? 32 : 0);
                const uint8_t* qh = blk + 128 + n * 32;
                const int8_t* sc = (const int8_t*)(blk + 192 + n * 8 + 2 * qtr);
                const __m256 vd0 = _mm256_set1_ps(d * (float)sc[0]);
                const __m256 vd1 = _mm256_set1_ps(d * (float)sc[1]);
                const int qshift = 2 * qtr;

                const __m128i v_qsh = _mm_cvtsi32_si128(qshift);
                const __m128i ql0 = _mm_loadu_si128((const __m128i*)ql);
                const __m128i q4_0 = (qtr < 2) ? _mm_and_si128(ql0, m0f) : _mm_and_si128(_mm_srli_epi16(ql0, 4), m0f);
                const __m128i hi0 = _mm_and_si128(_mm_srl_epi16(_mm_loadu_si128((const __m128i*)qh), v_qsh), m03);
                const __m128i q6_0 = _mm_sub_epi8(_mm_or_si128(q4_0, _mm_slli_epi16(hi0, 4)), v32);

                const __m128i ql1 = _mm_loadu_si128((const __m128i*)(ql + 16));
                const __m128i q4_1 = (qtr < 2) ? _mm_and_si128(ql1, m0f) : _mm_and_si128(_mm_srli_epi16(ql1, 4), m0f);
                const __m128i hi1 = _mm_and_si128(_mm_srl_epi16(_mm_loadu_si128((const __m128i*)(qh + 16)), v_qsh), m03);
                const __m128i q6_1 = _mm_sub_epi8(_mm_or_si128(q4_1, _mm_slli_epi16(hi1, 4)), v32);

                const __m256 w00 = _mm256_mul_ps(vd0, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q6_0)));
                const __m256 w01 = _mm256_mul_ps(vd0, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q6_0, 8))));
                const __m256 w10 = _mm256_mul_ps(vd1, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q6_1)));
                const __m256 w11 = _mm256_mul_ps(vd1, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q6_1, 8))));
                fold_raw32_avx2<SINGLE>(w00, w01, w10, w11, (b << 8) + (ib << 5),
                                        x0, ax, nact, acc0, acc1);
            }
        }
    } else if (type == gx::kT_Q4_0) {
        const __m128i m0f = _mm_set1_epi8(0x0F);
        const __m128i v8  = _mm_set1_epi8(8);
        const int nsb = K >> 5;
        for (int sb = 0; sb < nsb; ++sb) {
            const uint8_t* blk = row + (size_t)sb * 18;
            if constexpr (NTA) {
                if (sb + 6 < nsb) _mm_prefetch((const char*)(blk + 6 * 18), _MM_HINT_NTA);
            }
            const __m256 vd = _mm256_set1_ps(_cvtsh_ss(gx::u16_load(blk)));
            const __m128i qb = _mm_loadu_si128((const __m128i*)(blk + 2));
            const __m128i b0 = _mm_sub_epi8(_mm_and_si128(qb, m0f), v8);
            const __m128i b1 = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(qb, 4), m0f), v8);
            const __m256 w00 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(b0));
            const __m256 w01 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(b0, 8)));
            const __m256 w10 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(b1));
            const __m256 w11 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(b1, 8)));
            fold_quad32_avx2<SINGLE>(vd, w00, w01, w10, w11, sb << 5, x0, ax, nact, acc0, acc1);
        }
    } else if (type == gx::kT_Q5_0) {
        const __m128i m0f  = _mm_set1_epi8(0x0F);
        const __m256i vbit = _mm256_setr_epi32(1, 2, 4, 8, 16, 32, 64, 128);
        const __m256i v16  = _mm256_set1_epi32(16);
        const int nsb = K >> 5;
        for (int sb = 0; sb < nsb; ++sb) {
            const uint8_t* blk = row + (size_t)sb * 22;
            if constexpr (NTA) {
                if (sb + 6 < nsb) _mm_prefetch((const char*)(blk + 6 * 22), _MM_HINT_NTA);
            }
            const __m256 vd = _mm256_set1_ps(_cvtsh_ss(gx::u16_load(blk)));
            const uint32_t qh = gx::u32_load(blk + 2);
            const __m128i qb = _mm_loadu_si128((const __m128i*)(blk + 6));
            const __m128i lo4 = _mm_and_si128(qb, m0f);
            const __m128i hi4 = _mm_and_si128(_mm_srli_epi16(qb, 4), m0f);
            const __m256i q00 = _mm256_sub_epi32(add16_mask8_avx2(_mm256_cvtepu8_epi32(lo4), (uint8_t)(qh & 0xFFu), vbit, v16), v16);
            const __m256i q01 = _mm256_sub_epi32(add16_mask8_avx2(_mm256_cvtepu8_epi32(_mm_srli_si128(lo4, 8)), (uint8_t)((qh >> 8) & 0xFFu), vbit, v16), v16);
            const __m256i q10 = _mm256_sub_epi32(add16_mask8_avx2(_mm256_cvtepu8_epi32(hi4), (uint8_t)((qh >> 16) & 0xFFu), vbit, v16), v16);
            const __m256i q11 = _mm256_sub_epi32(add16_mask8_avx2(_mm256_cvtepu8_epi32(_mm_srli_si128(hi4, 8)), (uint8_t)((qh >> 24) & 0xFFu), vbit, v16), v16);
            fold_quad32_avx2<SINGLE>(vd, _mm256_cvtepi32_ps(q00), _mm256_cvtepi32_ps(q01),
                                     _mm256_cvtepi32_ps(q10), _mm256_cvtepi32_ps(q11),
                                     sb << 5, x0, ax, nact, acc0, acc1);
        }
    } else if (type == gx::kT_Q5_1) {
        const __m128i m0f  = _mm_set1_epi8(0x0F);
        const __m256i vbit = _mm256_setr_epi32(1, 2, 4, 8, 16, 32, 64, 128);
        const __m256i v16  = _mm256_set1_epi32(16);
        const int nsb = K >> 5;
        for (int sb = 0; sb < nsb; ++sb) {
            const uint8_t* blk = row + (size_t)sb * 24;
            if constexpr (NTA) {
                if (sb + 6 < nsb) _mm_prefetch((const char*)(blk + 6 * 24), _MM_HINT_NTA);
            }
            const __m256 vd = _mm256_set1_ps(_cvtsh_ss(gx::u16_load(blk)));
            const __m256 vm = _mm256_set1_ps(_cvtsh_ss(gx::u16_load(blk + 2)));
            const uint32_t qh = gx::u32_load(blk + 4);
            const __m128i qb = _mm_loadu_si128((const __m128i*)(blk + 8));
            const __m128i lo4 = _mm_and_si128(qb, m0f);
            const __m128i hi4 = _mm_and_si128(_mm_srli_epi16(qb, 4), m0f);
            const __m256i q00 = add16_mask8_avx2(_mm256_cvtepu8_epi32(lo4), (uint8_t)(qh & 0xFFu), vbit, v16);
            const __m256i q01 = add16_mask8_avx2(_mm256_cvtepu8_epi32(_mm_srli_si128(lo4, 8)), (uint8_t)((qh >> 8) & 0xFFu), vbit, v16);
            const __m256i q10 = add16_mask8_avx2(_mm256_cvtepu8_epi32(hi4), (uint8_t)((qh >> 16) & 0xFFu), vbit, v16);
            const __m256i q11 = add16_mask8_avx2(_mm256_cvtepu8_epi32(_mm_srli_si128(hi4, 8)), (uint8_t)((qh >> 24) & 0xFFu), vbit, v16);
            const __m256 w00 = _mm256_fmadd_ps(vd, _mm256_cvtepi32_ps(q00), vm);
            const __m256 w01 = _mm256_fmadd_ps(vd, _mm256_cvtepi32_ps(q01), vm);
            const __m256 w10 = _mm256_fmadd_ps(vd, _mm256_cvtepi32_ps(q10), vm);
            const __m256 w11 = _mm256_fmadd_ps(vd, _mm256_cvtepi32_ps(q11), vm);
            fold_raw32_avx2<SINGLE>(w00, w01, w10, w11, sb << 5, x0, ax, nact, acc0, acc1);
        }
    } else if (type == gx::kT_Q8_0) {
        const int nsb = K >> 5;
        for (int sb = 0; sb < nsb; ++sb) {
            const uint8_t* blk = row + (size_t)sb * 34;
            if constexpr (NTA) {
                if (sb + 4 < nsb) _mm_prefetch((const char*)(blk + 4 * 34), _MM_HINT_NTA);
            }
            const __m256 vd = _mm256_set1_ps(_cvtsh_ss(gx::u16_load(blk)));
            const __m128i b0 = _mm_loadu_si128((const __m128i*)(blk + 2));
            const __m128i b1 = _mm_loadu_si128((const __m128i*)(blk + 18));
            const __m256 w00 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(b0));
            const __m256 w01 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(b0, 8)));
            const __m256 w10 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(b1));
            const __m256 w11 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(b1, 8)));
            fold_quad32_avx2<SINGLE>(vd, w00, w01, w10, w11, sb << 5, x0, ax, nact, acc0, acc1);
        }
    } else if (type == gx::kT_Q2_0) {
        const __m256i vsh_lo = _mm256_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14);
        const __m256i vsh_hi = _mm256_setr_epi32(16, 18, 20, 22, 24, 26, 28, 30);
        const __m256i vm3 = _mm256_set1_epi32(3);
        const __m256i vm1 = _mm256_set1_epi32(1);
        const int nb = K >> 6;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* blk = row + (size_t)b * 18;
            if constexpr (NTA) {
                if (b + 6 < nb) _mm_prefetch((const char*)(blk + 6 * 18), _MM_HINT_NTA);
            }
            const __m256 vd = _mm256_set1_ps(_cvtsh_ss(gx::u16_load(blk)));
            const uint8_t* qs = blk + 2;
            const uint32_t q0 = gx::u32_load(qs + 0);
            const uint32_t q1 = gx::u32_load(qs + 4);
            const uint32_t q2 = gx::u32_load(qs + 8);
            const uint32_t q3 = gx::u32_load(qs + 12);
            fold_quad32_avx2<SINGLE>(
                vd,
                unpack8_q20_avx2(q0, vsh_lo, vm3, vm1), unpack8_q20_avx2(q0, vsh_hi, vm3, vm1),
                unpack8_q20_avx2(q1, vsh_lo, vm3, vm1), unpack8_q20_avx2(q1, vsh_hi, vm3, vm1),
                (b << 6), x0, ax, nact, acc0, acc1);
            fold_quad32_avx2<SINGLE>(
                vd,
                unpack8_q20_avx2(q2, vsh_lo, vm3, vm1), unpack8_q20_avx2(q2, vsh_hi, vm3, vm1),
                unpack8_q20_avx2(q3, vsh_lo, vm3, vm1), unpack8_q20_avx2(q3, vsh_hi, vm3, vm1),
                (b << 6) + 32, x0, ax, nact, acc0, acc1);
        }
    } else if (type == gx::kT_MXFP4) {
        const __m128i vlut = _mm_setr_epi8(0, 1, 2, 3, 4, 6, 8, 12,
                                           0, -1, -2, -3, -4, -6, -8, -12);
        const __m128i m0f  = _mm_set1_epi8(0x0F);
        const int nsb = K >> 5;
        for (int sb = 0; sb < nsb; ++sb) {
            const uint8_t* blk = row + (size_t)sb * 17;
            if constexpr (NTA) {
                if (sb + 6 < nsb) _mm_prefetch((const char*)(blk + 6 * 17), _MM_HINT_NTA);
            }
            const __m256 vd  = _mm256_set1_ps(gx::mxfp4::e8m0_to_fp32_half(blk[0]));
            const __m128i qb = _mm_loadu_si128((const __m128i*)(blk + 1));
            const __m128i b0 = _mm_shuffle_epi8(vlut, _mm_and_si128(qb, m0f));
            const __m128i b1 = _mm_shuffle_epi8(vlut, _mm_and_si128(_mm_srli_epi16(qb, 4), m0f));
            const __m256 w00 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(b0));
            const __m256 w01 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(b0, 8)));
            const __m256 w10 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(b1));
            const __m256 w11 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(b1, 8)));
            fold_quad32_avx2<SINGLE>(vd, w00, w01, w10, w11, sb << 5, x0, ax, nact, acc0, acc1);
        }
    } else if (type == gx::kT_Q2_K) {
        const __m256i m3 = _mm256_set1_epi32(3);
        const int nb = K >> 8;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* blk = row + (size_t)b * 84;
            if constexpr (NTA) {
                if (b + 2 < nb) {
                    const char* pf = (const char*)(blk + 2 * 84);
                    _mm_prefetch(pf, _MM_HINT_NTA);
                    _mm_prefetch(pf + 64, _MM_HINT_NTA);
                }
            }
            const float d    = _cvtsh_ss(gx::u16_load(blk + 80));
            const float dmin = _cvtsh_ss(gx::u16_load(blk + 82));
            const uint8_t* scales = blk;
            const uint8_t* qs     = blk + 16;
            for (int n = 0; n < 2; ++n) {
                const __m128i q0_16 = _mm_loadu_si128((const __m128i*)(qs + n * 32));
                const __m128i q1_16 = _mm_loadu_si128((const __m128i*)(qs + n * 32 + 16));
                const __m256i q00_raw = _mm256_cvtepu8_epi32(q0_16);
                const __m256i q01_raw = _mm256_cvtepu8_epi32(_mm_srli_si128(q0_16, 8));
                const __m256i q10_raw = _mm256_cvtepu8_epi32(q1_16);
                const __m256i q11_raw = _mm256_cvtepu8_epi32(_mm_srli_si128(q1_16, 8));
                for (int jj = 0; jj < 4; ++jj) {
                    const int ib = 4 * n + jj;
                    const int sh = 2 * jj;
                    const uint8_t sc0 = scales[2 * ib];
                    const uint8_t sc1 = scales[2 * ib + 1];
                    const __m256 vdl0 = _mm256_set1_ps(d * (float)(sc0 & 0x0Fu));
                    const __m256 vml0 = _mm256_set1_ps(dmin * (float)(sc0 >> 4));
                    const __m256 vdl1 = _mm256_set1_ps(d * (float)(sc1 & 0x0Fu));
                    const __m256 vml1 = _mm256_set1_ps(dmin * (float)(sc1 >> 4));
                    const __m256 w00 = _mm256_fmsub_ps(vdl0, _mm256_cvtepi32_ps(_mm256_and_si256(_mm256_srli_epi32(q00_raw, sh), m3)), vml0);
                    const __m256 w01 = _mm256_fmsub_ps(vdl0, _mm256_cvtepi32_ps(_mm256_and_si256(_mm256_srli_epi32(q01_raw, sh), m3)), vml0);
                    const __m256 w10 = _mm256_fmsub_ps(vdl1, _mm256_cvtepi32_ps(_mm256_and_si256(_mm256_srli_epi32(q10_raw, sh), m3)), vml1);
                    const __m256 w11 = _mm256_fmsub_ps(vdl1, _mm256_cvtepi32_ps(_mm256_and_si256(_mm256_srli_epi32(q11_raw, sh), m3)), vml1);
                    fold_raw32_avx2<SINGLE>(w00, w01, w10, w11, (b << 8) + (ib << 5), x0, ax, nact, acc0, acc1);
                }
            }
        }
    } else if (type == gx::kT_IQ2_XXS) {
        const __m256i vbit = _mm256_setr_epi32(1, 2, 4, 8, 16, 32, 64, 128);
        const int nb = K >> 8;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* blk = row + (size_t)b * 66;
            if constexpr (NTA) {
                if (b + 2 < nb) _mm_prefetch((const char*)(blk + 2 * 66), _MM_HINT_NTA);
            }
            const float d = _cvtsh_ss(gx::u16_load(blk));
            for (int ib = 0; ib < 8; ++ib) {
                const uint32_t aux0 = gx::u32_load(blk + 2 + 8 * ib);
                const uint32_t aux1 = gx::u32_load(blk + 6 + 8 * ib);
                const __m256 vdb = _mm256_set1_ps(d * (0.5f + (float)(aux1 >> 28)) * 0.25f);
                const uint64_t g0 = gx::iq::iq2xxs_grid[aux0 & 0xFFu];
                const uint64_t g1 = gx::iq::iq2xxs_grid[(aux0 >> 8) & 0xFFu];
                const uint64_t g2 = gx::iq::iq2xxs_grid[(aux0 >> 16) & 0xFFu];
                const uint64_t g3 = gx::iq::iq2xxs_grid[aux0 >> 24];
                const __m256 w00 = _mm256_mul_ps(vdb, sign8_avx2(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_cvtsi64_si128((long long)g0))), gx::iq::ksigns_iq2xs[aux1 & 127u], vbit));
                const __m256 w01 = _mm256_mul_ps(vdb, sign8_avx2(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_cvtsi64_si128((long long)g1))), gx::iq::ksigns_iq2xs[(aux1 >> 7) & 127u], vbit));
                const __m256 w10 = _mm256_mul_ps(vdb, sign8_avx2(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_cvtsi64_si128((long long)g2))), gx::iq::ksigns_iq2xs[(aux1 >> 14) & 127u], vbit));
                const __m256 w11 = _mm256_mul_ps(vdb, sign8_avx2(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_cvtsi64_si128((long long)g3))), gx::iq::ksigns_iq2xs[(aux1 >> 21) & 127u], vbit));
                fold_raw32_avx2<SINGLE>(w00, w01, w10, w11, (b << 8) + (ib << 5), x0, ax, nact, acc0, acc1);
            }
        }
    } else if (type == gx::kT_IQ2_XS) {
        const __m256i vbit = _mm256_setr_epi32(1, 2, 4, 8, 16, 32, 64, 128);
        const int nb = K >> 8;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* blk = row + (size_t)b * 74;
            if constexpr (NTA) {
                if (b + 2 < nb) _mm_prefetch((const char*)(blk + 2 * 74), _MM_HINT_NTA);
            }
            const float d = _cvtsh_ss(gx::u16_load(blk));
            const uint8_t* sc = blk + 66;
            for (int ib = 0; ib < 8; ++ib) {
                const __m256 vd0 = _mm256_set1_ps(d * (0.5f + (float)(sc[ib] & 0x0Fu)) * 0.25f);
                const __m256 vd1 = _mm256_set1_ps(d * (0.5f + (float)(sc[ib] >> 4)) * 0.25f);
                const uint16_t q0 = gx::u16_load(blk + 2 + 2 * (4 * ib + 0));
                const uint16_t q1 = gx::u16_load(blk + 2 + 2 * (4 * ib + 1));
                const uint16_t q2 = gx::u16_load(blk + 2 + 2 * (4 * ib + 2));
                const uint16_t q3 = gx::u16_load(blk + 2 + 2 * (4 * ib + 3));
                const __m256 w00 = _mm256_mul_ps(vd0, sign8_avx2(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_cvtsi64_si128((long long)gx::iq::iq2xs_grid[q0 & 511u]))), gx::iq::ksigns_iq2xs[q0 >> 9], vbit));
                const __m256 w01 = _mm256_mul_ps(vd0, sign8_avx2(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_cvtsi64_si128((long long)gx::iq::iq2xs_grid[q1 & 511u]))), gx::iq::ksigns_iq2xs[q1 >> 9], vbit));
                const __m256 w10 = _mm256_mul_ps(vd1, sign8_avx2(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_cvtsi64_si128((long long)gx::iq::iq2xs_grid[q2 & 511u]))), gx::iq::ksigns_iq2xs[q2 >> 9], vbit));
                const __m256 w11 = _mm256_mul_ps(vd1, sign8_avx2(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_cvtsi64_si128((long long)gx::iq::iq2xs_grid[q3 & 511u]))), gx::iq::ksigns_iq2xs[q3 >> 9], vbit));
                fold_raw32_avx2<SINGLE>(w00, w01, w10, w11, (b << 8) + (ib << 5), x0, ax, nact, acc0, acc1);
            }
        }
    } else if (type == gx::kT_IQ1_S) {
        const __m256i vsh = _mm256_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14);
        const __m256i vm3 = _mm256_set1_epi32(3);
        const __m256i vm1 = _mm256_set1_epi32(1);
        const int nb = K >> 8;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* blk = row + (size_t)b * 50;
            if constexpr (NTA) {
                if (b + 2 < nb) _mm_prefetch((const char*)(blk + 2 * 50), _MM_HINT_NTA);
            }
            const float d = _cvtsh_ss(gx::u16_load(blk));
            const uint8_t* qs = blk + 2;
            const uint8_t* qh = blk + 34;
            for (int ib = 0; ib < 8; ++ib) {
                const uint16_t qhi = gx::u16_load(qh + 2 * ib);
                const __m256 vdl = _mm256_set1_ps(d * (float)(2u * ((qhi >> 12) & 7u) + 1u));
                const __m256 vdt = _mm256_set1_ps((qhi & 0x8000u) ? -0.125f : 0.125f);
                const uint32_t g0 = gx::iq::iq1s_grid16[(uint32_t)qs[4 * ib + 0] | (((uint32_t)(qhi >> 0) & 7u) << 8)];
                const uint32_t g1 = gx::iq::iq1s_grid16[(uint32_t)qs[4 * ib + 1] | (((uint32_t)(qhi >> 3) & 7u) << 8)];
                const uint32_t g2 = gx::iq::iq1s_grid16[(uint32_t)qs[4 * ib + 2] | (((uint32_t)(qhi >> 6) & 7u) << 8)];
                const uint32_t g3 = gx::iq::iq1s_grid16[(uint32_t)qs[4 * ib + 3] | (((uint32_t)(qhi >> 9) & 7u) << 8)];
                const __m256 w00 = _mm256_mul_ps(vdl, _mm256_add_ps(unpack8_q20_avx2(g0, vsh, vm3, vm1), vdt));
                const __m256 w01 = _mm256_mul_ps(vdl, _mm256_add_ps(unpack8_q20_avx2(g1, vsh, vm3, vm1), vdt));
                const __m256 w10 = _mm256_mul_ps(vdl, _mm256_add_ps(unpack8_q20_avx2(g2, vsh, vm3, vm1), vdt));
                const __m256 w11 = _mm256_mul_ps(vdl, _mm256_add_ps(unpack8_q20_avx2(g3, vsh, vm3, vm1), vdt));
                fold_raw32_avx2<SINGLE>(w00, w01, w10, w11, (b << 8) + (ib << 5), x0, ax, nact, acc0, acc1);
            }
        }
    } else {
        if constexpr (SINGLE) {
            const float* axp[1] = {x0};
            dot_row_scalar(row, K, type, axp, 1, out);
        } else {
            dot_row_scalar(row, K, type, ax, nact, out);
        }
        return;
    }

    if constexpr (SINGLE) {
        out[0] = hsum256_ps_avx2(_mm256_add_ps(acc0[0], acc1[0]));
    } else {
        for (int a = 0; a < nact; ++a)
            out[a] = hsum256_ps_avx2(_mm256_add_ps(acc0[a], acc1[a]));
    }
}

template <bool NTA>
__attribute__((noinline, target("avx2,fma,f16c")))
static float dot_row_avx2_t1(const uint8_t* __restrict__ row, int K, uint32_t type,
                             const float* __restrict__ x) {
    float out = 0.0f;
    dot_row_avx2_core<NTA, true>(row, K, type, x, nullptr, 1, &out);
    return out;
}

__attribute__((noinline, target("avx2,fma,f16c")))
static void dot_row_avx2_n(const uint8_t* __restrict__ row, int K, uint32_t type,
                           const float* const* ax, int nact, float* out) {
    dot_row_avx2_core<false, false>(row, K, type, nullptr, ax, nact, out);
}

static inline void dot_row_avx2(const uint8_t* __restrict__ row, int K, uint32_t type,
                                const float* const* ax, int nact, float* out) {
    if (nact == 1) {
        out[0] = cpu_moe_nta_enabled() ? dot_row_avx2_t1<true>(row, K, type, ax[0])
                                       : dot_row_avx2_t1<false>(row, K, type, ax[0]);
    } else {
        dot_row_avx2_n(row, K, type, ax, nact, out);
    }
}

}  // namespace cpumoe
}  // namespace gx

#endif  // !__HIP_DEVICE_COMPILE__ && __x86_64__
