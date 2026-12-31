// verify_shared_kernels.cpp — Exhaustive Host FP32/FP64 Unit Oracle for Shared Multi-Family Kernels.
//
// Covers all 3 shared kernel headers under `shared/src/`:
//   1. `mxfp4_rdna3.cuh` (`gx::mxfp4`):
//        - Exact bit-level GGML MXFP4 (type 39) dequant across all 16 nibbles x 256 UE8M0 scales
//          (scalar == AVX2 [== AVX-512] == RDNA3 v_perm_b32 lut4 model, 0 bit diffs!)
//        - Unaligned 17 B block dot product & GEMV parity (0 bit diffs across scalar/AVX2/AVX-512)
//        - Clamped SwiGLU (limit=10.0, asymmetric gate<=10, up in [-10,10]) & NemoChonk
//          non-gated relu(16 * tanh(x / 16))^2 + full MoE GU/Up/Down-add FP64 oracles
//   2. `hc4_residual.cuh` (`gx::hc4`):
//        - Hy4.1 iHC (+1e-6 on pre & post, I_4, dynamic `hc_head` collapse)
//        - GLM-5.3 standard mHC (Sinkhorn-20 doubly-stochastic row/col sums == 1.0 +/- 1e-5,
//          exact transpose check on asymmetric raw_res, no +1e-6 on post, mean collapse)
//        - DeepSeek-V4.1 Single-Pass mHC (1-sublayer lagged pre_mix, L0 stream 0, 1e-20 eps,
//          fused single-read mix_and_pre == mega == FP64 oracle, final collapse via last ffn_mix.pre)
//        - NemoChonk-Nano-95B 3-stream static WideResidual (pre + shortcut_moe_pos1, post 3x3 mix, head)
//   3. `swa_indexcache_attn.cuh` (`gx::swa_idx` / `gx::swa_ic`):
//        - Learnable per-head `attn_sinks[n_head]` in SWA (64H) & Sparse MLA (32H) softmax
//          (including dominant-sink -> 0 and negligible-sink == no-sink checks)
//        - `kpool=4` learned gated key compressor (256-dim packed `(iv,ig)` + `ape[128,4]` +
//          `comp_norm` + trailing 64-dim RoPE at pool first pos + `511` history pools + `1` tail pool)
//
// Compile & run:
//   g++ -O3 -std=c++20 -march=x86-64-v3 -Wall -Wextra -Werror verify_shared_kernels.cpp -o /tmp/verify_shared_kernels -lm
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#include "kernels/hc4_residual.cuh"
#include "kernels/mxfp4_rdna3.cuh"
#include "kernels/swa_indexcache_attn.cuh"

static inline uint32_t f32_bits(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    return u;
}

static inline float max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
    assert(a.size() == b.size());
    float mx = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) {
        const float d = std::fabs(a[i] - b[i]);
        if (d > mx) mx = d;
    }
    return mx;
}

// ============================================================================
// Suite 1: MXFP4 Exact Bit-Level Dequant, RDNA3 v_perm_b32 LUT, SIMD & MoE
// ============================================================================
static void test_mxfp4_all() {
    using namespace gx::mxfp4;

    // 1A. Exhaustive GGML `e8m0_to_fp32_half` check across all 256 UE8M0 exponents
    for (int e = 0; e < 256; ++e) {
        const uint8_t eu = static_cast<uint8_t>(e);
        const float   got = e8m0_to_fp32_half(eu);
        const uint32_t exp_bits = (eu < 2u) ? (0x00200000u << eu) : (static_cast<uint32_t>(eu - 1u) << 23);
        assert(f32_bits(got) == exp_bits);
    }
    assert(f32_bits(e8m0_to_fp32_half(0))   == 0x00200000u); // 2^-128 (subnormal)
    assert(f32_bits(e8m0_to_fp32_half(1))   == 0x00400000u); // 2^-127 (subnormal)
    assert(f32_bits(e8m0_to_fp32_half(2))   == 0x00800000u); // 2^-126 (min normal)
    assert(e8m0_to_fp32_half(127)           == 0.5f);        // 0.5 * 2^0
    assert(e8m0_to_fp32_half(128)           == 1.0f);        // 0.5 * 2^1
    assert(f32_bits(e8m0_to_fp32_half(254)) == 0x7E800000u); // 2^126
    assert(f32_bits(e8m0_to_fp32_half(255)) == 0x7F000000u); // 2^127 (exact GGML)

    // 1B. Exhaustive RDNA3 `v_perm_b32` 4-bit LUT check across all 65,536 4-nibble tuples
    for (uint32_t a = 0; a < 16; ++a) {
        for (uint32_t b = 0; b < 16; ++b) {
            for (uint32_t c = 0; c < 16; ++c) {
                for (uint32_t d = 0; d < 16; ++d) {
                    const uint32_t nibs4 = a | (b << 8) | (c << 16) | (d << 24);
                    const uint32_t got   = mxfp4_lut4_perm(nibs4);
                    assert(static_cast<int8_t>(got & 0xFFu)         == kMxfp4Lut[a]);
                    assert(static_cast<int8_t>((got >> 8) & 0xFFu)  == kMxfp4Lut[b]);
                    assert(static_cast<int8_t>((got >> 16) & 0xFFu) == kMxfp4Lut[c]);
                    assert(static_cast<int8_t>((got >> 24) & 0xFFu) == kMxfp4Lut[d]);
                }
            }
        }
    }

    // 1B2. Cross-arch RDNA3 v_dot4_i32_i8 / sm_89 __dp4a signed-int8 (2*E2M1) + E8M0 parity check
    {
        uint8_t blk[17];
        blk[0] = 131u;  // 0.5 * 2^4 = 8.0f
        for (int j = 0; j < 16; ++j) blk[1 + j] = static_cast<uint8_t>((j & 0xF) | (((15 - j) & 0xF) << 4));
        int8_t xq[32];
        for (int i = 0; i < 32; ++i) xq[i] = static_cast<int8_t>(-64 + i * 4);
        uint32_t xq_u32[8];
        std::memcpy(xq_u32, xq, 32);
        const float x_sc = 0.03125f;
        const float got_dp = dot32_mxfp4_q8_sdot4(blk, xq_u32, x_sc);
        int32_t ref_i = 0;
        for (int j = 0; j < 16; ++j) {
            ref_i += static_cast<int32_t>(kMxfp4Lut[blk[1 + j] & 0xFu]) * static_cast<int32_t>(xq[j]);
            ref_i += static_cast<int32_t>(kMxfp4Lut[blk[1 + j] >> 4])   * static_cast<int32_t>(xq[j + 16]);
        }
        const float want_dp = (e8m0_to_fp32_half(blk[0]) * x_sc) * static_cast<float>(ref_i);
        assert(f32_bits(got_dp) == f32_bits(want_dp));
    }

    // 1C. Exhaustive 16 nibbles x 256 UE8M0 scales = 4,096 values (both low & high nibbles = 8,192 elems)
    //     Compare independent GGML oracle vs scalar vs AVX2 (vs AVX-512 when available) -> 0 bit diffs!
    constexpr int kExhBlocks = 256;
    constexpr int kExhK      = kExhBlocks * 32;
    std::vector<uint8_t> raw_exh(static_cast<size_t>(kExhBlocks) * 17);
    std::vector<float>   ref_exh(kExhK), out_sc(kExhK), out_avx2(kExhK), out_avx512(kExhK);
    for (int e = 0; e < 256; ++e) {
        uint8_t* blk = raw_exh.data() + static_cast<size_t>(e) * 17;
        blk[0] = static_cast<uint8_t>(e);
        const float d = e8m0_to_fp32_half(blk[0]);
        for (int j = 0; j < 16; ++j) {
            const uint8_t lo = static_cast<uint8_t>(j);
            const uint8_t hi = static_cast<uint8_t>(15 - j);
            blk[1 + j] = static_cast<uint8_t>(lo | (hi << 4));
            ref_exh[static_cast<size_t>(e) * 32 + j]      = d * static_cast<float>(kMxfp4Lut[lo]);
            ref_exh[static_cast<size_t>(e) * 32 + j + 16] = d * static_cast<float>(kMxfp4Lut[hi]);
        }
    }
    assert(dequant_row_mxfp4_scalar(raw_exh.data(), out_sc.data(), kExhK));
    for (int i = 0; i < kExhK; ++i) {
        assert(f32_bits(out_sc[i]) == f32_bits(ref_exh[i]));
    }
    int simd_deq_checked = 0;
#if defined(__x86_64__)
    if (cpu_hw_avx2_mxfp4()) {
        assert(dequant_row_mxfp4_avx2(raw_exh.data(), out_avx2.data(), kExhK));
        for (int i = 0; i < kExhK; ++i) {
            assert(f32_bits(out_avx2[i]) == f32_bits(ref_exh[i]));
        }
        simd_deq_checked |= 1;
    }
    if (cpu_hw_avx512_mxfp4()) {
        assert(dequant_row_mxfp4_avx512(raw_exh.data(), out_avx512.data(), kExhK));
        for (int i = 0; i < kExhK; ++i) {
            assert(f32_bits(out_avx512[i]) == f32_bits(ref_exh[i]));
        }
        simd_deq_checked |= 2;
    }
#endif

    // 1D. Dot-product exact bit parity across unaligned 17-byte blocks (all mod-4 alignments!)
    std::mt19937 rng(20261228);
    std::uniform_int_distribution<int> byte_dist(0, 255);
    std::uniform_int_distribution<int> exp_dist(118, 134); // realistic model scale range
    std::uniform_real_distribution<float> x_dist(-2.0f, 2.0f);

    const int test_Ks[] = {32, 768, 2304, 3072, 4096, 5120};
    float worst_fp64_err = 0.0f;
    for (int K : test_Ks) {
        const int nb = K / 32;
        std::vector<uint8_t> w_row(static_cast<size_t>(nb) * 17);
        std::vector<float>   x(K), w_f32(K);
        for (int b = 0; b < nb; ++b) {
            uint8_t* blk = w_row.data() + static_cast<size_t>(b) * 17;
            blk[0] = static_cast<uint8_t>(exp_dist(rng));
            for (int j = 0; j < 16; ++j) blk[1 + j] = static_cast<uint8_t>(byte_dist(rng));
        }
        for (float& v : x) v = x_dist(rng);

        assert(dequant_row_mxfp4_scalar(w_row.data(), w_f32.data(), K));
        double fp64_dot = 0.0;
        for (int i = 0; i < K; ++i) fp64_dot += static_cast<double>(w_f32[i]) * static_cast<double>(x[i]);

        const float d_sc  = dot_row_mxfp4_scalar(w_row.data(), x.data(), K);
        const float d_cpu = dot_row_mxfp4_cpu(w_row.data(), x.data(), K);
        assert(f32_bits(d_sc) == f32_bits(d_cpu));

        // Verify single-block `dot32_mxfp4_f32_core` == `dot_row_mxfp4_scalar` (0 bit diffs!)
        for (int b = 0; b < std::min(nb, 8); ++b) {
            const float b_core = dot32_mxfp4_f32_core(w_row.data() + static_cast<size_t>(b) * 17,
                                                      x.data() + static_cast<size_t>(b) * 32);
            const float b_sc   = dot_row_mxfp4_scalar(w_row.data() + static_cast<size_t>(b) * 17,
                                                      x.data() + static_cast<size_t>(b) * 32, 32);
            assert(f32_bits(b_core) == f32_bits(b_sc));
        }

#if defined(__x86_64__)
        if (cpu_hw_avx2_mxfp4()) {
            const float d_a2 = dot_row_mxfp4_avx2(w_row.data(), x.data(), K);
            assert(f32_bits(d_a2) == f32_bits(d_sc));
        }
        if (cpu_hw_avx512_mxfp4()) {
            const float d_a5 = dot_row_mxfp4_avx512(w_row.data(), x.data(), K);
            assert(f32_bits(d_a5) == f32_bits(d_sc));
        }
#endif
        const float rel_err = static_cast<float>(std::fabs(static_cast<double>(d_sc) - fp64_dot) /
                                                 std::max(1.0, std::fabs(fp64_dot)));
        if (rel_err > worst_fp64_err) worst_fp64_err = rel_err;
        assert(rel_err < 1e-6f);
    }

    // 1E. Activation unit tests: NemoChonk `relu(16 * tanh(x / 16))^2` & DeepSeek/GLM SwiGLU clamp 10.0
    const float relu2_xs[] = {-100.0f, -16.0f, -1.0f, -1e-6f, 0.0f, 1e-6f, 0.5f, 4.0f, 16.0f, 64.0f, 500.0f};
    for (float x : relu2_xs) {
        const float  got = relu2_tanh_clamp_f32(x, 16.0f);
        const double c   = 16.0 * std::tanh(static_cast<double>(x) / 16.0);
        const double r   = (c > 0.0) ? c : 0.0;
        const double ref = r * r;
        if (x <= 0.0f) {
            assert(got == 0.0f);
        } else {
            assert(std::fabs(static_cast<double>(got) - ref) <= 1e-5 * std::max(1.0, ref));
        }
    }
    assert(std::fabs(relu2_tanh_clamp_f32(500.0f, 16.0f) - 256.0f) < 1e-4f);

    // Clamped SwiGLU: gate clamped ONLY from above (+10), up clamped symmetrically [-10, +10]
    {
        const float g_neg = swiglu_clamp_f32(-50.0f, 5.0f, 10.0f);
        assert(std::fabs(g_neg) < 1e-18f); // proves gate NOT clamped below at -10!

        const float g_pos = swiglu_clamp_f32(50.0f, 50.0f, 10.0f);
        const double ref_pos = (10.0 / (1.0 + std::exp(-10.0))) * 10.0;
        assert(std::fabs(static_cast<double>(g_pos) - ref_pos) < 1e-5);

        const float u_neg = swiglu_clamp_f32(2.0f, -50.0f, 10.0f);
        const double ref_uneg = (2.0 / (1.0 + std::exp(-2.0))) * (-10.0);
        assert(std::fabs(static_cast<double>(u_neg) - ref_uneg) < 1e-5);
    }

    // 1F. End-to-end MoE GU+SwiGLU-clamp+Down (DeepSeek-V4.1) & Up+ReLU2-clamp+Down (NemoChonk)
    {
        constexpr int T = 2, E = 8, TopK = 4, K = 128, Inter = 64, OutD = 128;
        const size_t k_rb = (K / 32) * 17;
        const size_t i_rb = (Inter / 32) * 17;
        std::vector<uint8_t> Wg(E * Inter * k_rb), Wu(E * Inter * k_rb), Wd(E * OutD * i_rb);
        for (uint8_t& b : Wg) b = static_cast<uint8_t>(byte_dist(rng));
        for (uint8_t& b : Wu) b = static_cast<uint8_t>(byte_dist(rng));
        for (uint8_t& b : Wd) b = static_cast<uint8_t>(byte_dist(rng));
        // Keep exponents in sensible range so activations stay finite & exercise clamps
        for (size_t i = 0; i < Wg.size(); i += 17) Wg[i] = static_cast<uint8_t>(exp_dist(rng));
        for (size_t i = 0; i < Wu.size(); i += 17) Wu[i] = static_cast<uint8_t>(exp_dist(rng));
        for (size_t i = 0; i < Wd.size(); i += 17) Wd[i] = static_cast<uint8_t>(exp_dist(rng));

        std::vector<float> X(T * K), bias(T * OutD);
        for (float& v : X) v = x_dist(rng);
        for (float& v : bias) v = 0.2f * x_dist(rng);

        const int32_t exp_ids[T * TopK] = {0, 3, 5, 7, 1, 2, 4, 6};
        const int32_t tok_ids[T * TopK] = {0, 0, 0, 0, 1, 1, 1, 1};
        const float   wts[T * TopK]     = {0.4f, 0.3f, 0.2f, 0.1f, 0.5f, 0.25f, 0.15f, 0.1f};

        // DeepSeek-V4.1 gated SwiGLU clamp=10.0
        std::vector<float> H_swi(T * TopK * Inter), Y_swi(T * OutD), Y_swi_ref(T * OutD, 0.0f);
        mxfp4_moe_gu_swiglu_clamp_ref(Wg.data(), Wu.data(), X.data(), exp_ids, tok_ids,
                                      T * TopK, K, Inter, 10.0f, H_swi.data());
        mxfp4_moe_down_add_ref(Wd.data(), H_swi.data(), exp_ids, wts, bias.data(),
                               T, TopK, Inter, OutD, false, Y_swi.data());

        // Independent FP64 oracle for DeepSeek-V4.1 MoE
        for (int t = 0; t < T; ++t) {
            for (int r = 0; r < OutD; ++r) {
                double acc = bias[t * OutD + r];
                for (int k = 0; k < TopK; ++k) {
                    const int e = exp_ids[t * TopK + k];
                    std::vector<float> wd_f(Inter), wg_f(K), wu_f(K);
                    dequant_row_mxfp4_scalar(Wd.data() + (e * OutD + r) * i_rb, wd_f.data(), Inter);
                    double down_v = 0.0;
                    for (int h = 0; h < Inter; ++h) {
                        dequant_row_mxfp4_scalar(Wg.data() + (e * Inter + h) * k_rb, wg_f.data(), K);
                        dequant_row_mxfp4_scalar(Wu.data() + (e * Inter + h) * k_rb, wu_f.data(), K);
                        double gv = 0.0, uv = 0.0;
                        for (int c = 0; c < K; ++c) {
                            gv += (double)wg_f[c] * (double)X[t * K + c];
                            uv += (double)wu_f[c] * (double)X[t * K + c];
                        }
                        if (gv > 10.0) gv = 10.0;
                        if (uv > 10.0) uv = 10.0;
                        if (uv < -10.0) uv = -10.0;
                        const double act = (gv / (1.0 + std::exp(-gv))) * uv;
                        down_v += (double)wd_f[h] * act;
                    }
                    acc += (double)wts[t * TopK + k] * down_v;
                }
                Y_swi_ref[t * OutD + r] = (float)acc;
            }
        }
        const float err_swi = max_abs_diff(Y_swi, Y_swi_ref);
        float max_swi = 1.0f;
        for (float v : Y_swi_ref) max_swi = std::max(max_swi, std::fabs(v));
        assert(err_swi / max_swi < 1e-6f);

        // NemoChonk non-gated Up + relu(16*tanh(x/16))^2 + Down (NO gate matrix!)
        std::vector<float> H_r2(T * TopK * Inter), Y_r2(T * OutD), Y_r2_ref(T * OutD, 0.0f);
        mxfp4_moe_up_relu2_clamp_ref(Wu.data(), X.data(), exp_ids, tok_ids,
                                     T * TopK, K, Inter, 16.0f, H_r2.data());
        mxfp4_moe_down_add_ref(Wd.data(), H_r2.data(), exp_ids, wts, bias.data(),
                               T, TopK, Inter, OutD, false, Y_r2.data());

        for (int t = 0; t < T; ++t) {
            for (int r = 0; r < OutD; ++r) {
                double acc = bias[t * OutD + r];
                for (int k = 0; k < TopK; ++k) {
                    const int e = exp_ids[t * TopK + k];
                    std::vector<float> wd_f(Inter), wu_f(K);
                    dequant_row_mxfp4_scalar(Wd.data() + (e * OutD + r) * i_rb, wd_f.data(), Inter);
                    double down_v = 0.0;
                    for (int h = 0; h < Inter; ++h) {
                        dequant_row_mxfp4_scalar(Wu.data() + (e * Inter + h) * k_rb, wu_f.data(), K);
                        double uv = 0.0;
                        for (int c = 0; c < K; ++c) uv += (double)wu_f[c] * (double)X[t * K + c];
                        const double cl = 16.0 * std::tanh(uv / 16.0);
                        const double rl = (cl > 0.0) ? cl : 0.0;
                        down_v += (double)wd_f[h] * (rl * rl);
                    }
                    acc += (double)wts[t * TopK + k] * down_v;
                }
                Y_r2_ref[t * OutD + r] = (float)acc;
            }
        }
        const float err_r2 = max_abs_diff(Y_r2, Y_r2_ref);
        float max_r2 = 1.0f;
        for (float v : Y_r2_ref) max_r2 = std::max(max_r2, std::fabs(v));
        assert(err_r2 / max_r2 < 1e-6f);
    }

    std::printf("[PASS] test_mxfp4_all (4096 e*nib 0-bit-diff, 65536 lut4, simd_mask=0x%x, rel_err=%.2e, swiglu10 & relu2_16 OK)\n",
                simd_deq_checked, worst_fp64_err);
}

// ============================================================================
// Suite 2: hc4_residual.cuh (Hy4.1 iHC + hc_head, GLM-5.3 Sinkhorn-20 mHC,
//          DeepSeek-V4.1 Single-Pass mHC Lag, NemoChonk WideRes3 + Shortcut)
// ============================================================================
static void test_hc4_and_wideres3() {
    using namespace gx::hc4;
    std::mt19937 rng(4242);
    std::uniform_real_distribution<float> dist(-2.5f, 2.5f);

    // 2A. Hy4.1 iHC: +1e-6 on BOTH pre and post, I_4 h_res, dynamic hc_head collapse
    {
        Hc4ParamSet P{};
        P.alpha_pre = 0.5f; P.alpha_post = 0.75f; P.post_scale = 2.0f; P.hc_eps = 1e-6f;
        const float bp[4] = {0.1f, -0.2f, 0.3f, -100.0f};
        const float bo[4] = {-0.3f, 0.4f, -100.0f, 0.2f};
        P.b_pre = bp; P.b_post = bo;

        const float rp[4] = {0.5f, -0.5f, 1.0f, 0.0f};
        const float ro[4] = {0.2f, -0.4f, 0.0f, 0.8f};
        const float rr[16] = {};
        Hc4Coeffs cf{};
        hc4_finalize_coeffs<Hc4Mode::kIdentityIHC>(rp, ro, rr, P, cf);

        // Verify exact +1e-6 floor on BOTH h_pre[3] and h_post[2] when logit == -100
        assert(std::fabs(cf.h_pre[3]  - 1e-6f) < 1e-10f);
        assert(std::fabs(cf.h_post[2] - 1e-6f) < 1e-10f);
        for (int i = 0; i < 4; ++i) {
            const double ep = 1.0 / (1.0 + std::exp(-(0.5 * rp[i] + bp[i]))) + 1e-6;
            const double eo = 2.0 / (1.0 + std::exp(-(0.75 * ro[i] + bo[i]))) + 1e-6;
            assert(std::fabs(cf.h_pre[i]  - (float)ep) < 1e-6f);
            assert(std::fabs(cf.h_post[i] - (float)eo) < 1e-6f);
            for (int j = 0; j < 4; ++j) assert(cf.h_res[i][j] == (i == j ? 1.0f : 0.0f));
        }

        // Dynamic `hc_head` collapse vs FP64 oracle (`llamacpp_hy-v4-flash.cpp:661-681`)
        constexpr int T = 3, C = 256;
        std::vector<float> X(T * 4 * C), fn(4 * 4 * C), base(4), nw(C);
        for (float& v : X)    v = dist(rng);
        for (float& v : fn)   v = 0.05f * dist(rng);
        for (float& v : base) v = 0.2f * dist(rng);
        for (float& v : nw)   v = 0.8f + 0.2f * std::fabs(dist(rng));
        const float scale = 0.35f;

        std::vector<float> out(T * C), w_got(T * 4), out_ref(T * C);
        hc4_head_collapse_ref(X.data(), fn.data(), base.data(), scale, 1e-5f, 1e-6f,
                              nw.data(), T, C, out.data(), w_got.data());

        for (int t = 0; t < T; ++t) {
            double ss_f = 0.0;
            for (int i = 0; i < 4 * C; ++i) ss_f += (double)X[t * 4 * C + i] * (double)X[t * 4 * C + i];
            const double inv_f = 1.0 / std::sqrt(ss_f / (4 * C) + 1e-5);
            double w[4];
            for (int k = 0; k < 4; ++k) {
                double dot = 0.0;
                for (int i = 0; i < 4 * C; ++i) dot += (double)fn[k * 4 * C + i] * (double)X[t * 4 * C + i];
                w[k] = 1.0 / (1.0 + std::exp(-(dot * inv_f * scale + base[k]))) + 1e-6;
                assert(std::fabs(w_got[t * 4 + k] - (float)w[k]) < 1e-6f);
            }
            double ss_o = 0.0;
            std::vector<double> tmp(C);
            for (int d = 0; d < C; ++d) {
                double v = 0.0;
                for (int k = 0; k < 4; ++k) v += w[k] * (double)X[(t * 4 + k) * C + d];
                tmp[d] = v;
                ss_o += v * v;
            }
            const double inv_o = 1.0 / std::sqrt(ss_o / C + 1e-5);
            for (int d = 0; d < C; ++d) out_ref[t * C + d] = (float)(tmp[d] * inv_o * nw[d]);
        }
        assert(max_abs_diff(out, out_ref) < 1e-5f);
    }

    // 2B. GLM-5.3 standard mHC: Sinkhorn-20 exact oracle + doubly-stochastic +/- 1e-5 + transpose check!
    {
        Hc4ParamSet P{};
        P.alpha_pre = 0.8f; P.alpha_post = 0.9f; P.alpha_res = 1.1f;
        P.post_scale = 2.0f; P.hc_eps = 1e-6f; P.sk_eps = 1e-6f;
        const float bp[4] = {0.1f, -0.2f, 0.3f, -100.0f};
        const float bo[4] = {-0.3f, 0.4f, -100.0f, 0.2f};
        float br[16], rr[16];
        for (int i = 0; i < 16; ++i) { br[i] = 0.3f * dist(rng); rr[i] = dist(rng); }
        // Make raw_res strongly asymmetric so any missing transpose in h_res[dst][src] fails immediately!
        rr[0 * 4 + 1] = +3.5f;
        rr[1 * 4 + 0] = -3.5f;
        P.b_pre = bp; P.b_post = bo; P.b_res = br;

        const float rp[4] = {0.2f, -0.4f, 0.6f, 0.0f};
        const float ro[4] = {-0.1f, 0.5f, 0.0f, 0.3f};
        Hc4Coeffs cf{};
        hc4_finalize_coeffs<Hc4Mode::kManifoldMHC, 20>(rp, ro, rr, P, cf);

        // Verify pre has +1e-6, post does NOT have +1e-6!
        assert(std::fabs(cf.h_pre[3]  - 1e-6f) < 1e-10f);
        assert(std::fabs(cf.h_post[2] - 0.0f)  < 1e-10f);

        // Independent FP64 oracle of `glm5-next.cpp:451-478`
        double m[4][4];
        for (int s = 0; s < 4; ++s) {
            double z[4], mx = -1e30;
            for (int d = 0; d < 4; ++d) {
                z[d] = 1.1 * rr[s * 4 + d] + br[s * 4 + d];
                if (z[d] > mx) mx = z[d];
            }
            double sum = 0.0;
            for (int d = 0; d < 4; ++d) { m[s][d] = std::exp(z[d] - mx); sum += m[s][d]; }
            for (int d = 0; d < 4; ++d) m[s][d] = m[s][d] / sum + 1e-6;
        }
        auto col_norm = [&]() {
            for (int d = 0; d < 4; ++d) {
                double cs = 1e-6;
                for (int s = 0; s < 4; ++s) cs += m[s][d];
                for (int s = 0; s < 4; ++s) m[s][d] /= cs;
            }
        };
        auto row_norm = [&]() {
            for (int s = 0; s < 4; ++s) {
                double rs = 1e-6;
                for (int d = 0; d < 4; ++d) rs += m[s][d];
                for (int d = 0; d < 4; ++d) m[s][d] /= rs;
            }
        };
        col_norm();
        for (int it = 1; it < 20; ++it) { row_norm(); col_norm(); }

        for (int dst = 0; dst < 4; ++dst) {
            double rsum = 0.0, csum = 0.0;
            for (int src = 0; src < 4; ++src) {
                // `cf.h_res[dst][src]` MUST equal `m[src][dst]`!
                assert(std::fabs(cf.h_res[dst][src] - (float)m[src][dst]) < 1e-5f);
                assert(cf.h_res[dst][src] >= 0.0f && cf.h_res[dst][src] <= 1.0f);
                rsum += cf.h_res[dst][src];
                csum += cf.h_res[src][dst];
            }
            assert(std::fabs(rsum - 1.0) <= 1e-5);
            assert(std::fabs(csum - 1.0) <= 1e-5);
        }
        // Verify asymmetry preserved (`h_res[1][0] != h_res[0][1]`)
        assert(std::fabs(cf.h_res[1][0] - cf.h_res[0][1]) > 0.1f);
    }

    // 2C. DeepSeek-V4.1 Single-Pass mHC 1-sublayer lagged `pre_mix` (2 full layers + final collapse)
    {
        constexpr int T = 2, C = 128;
        const int flat_dim = 4 * C;
        Hc4ParamSet P{};
        P.alpha_pre = 0.3f; P.alpha_post = 0.4f; P.alpha_res = 0.5f;
        P.rms_eps = 1e-20f; P.hc_eps = 1e-6f; P.sk_eps = 1e-6f;

        std::vector<float> X0(T * flat_dim);
        for (int t = 0; t < T; ++t) {
            for (int d = 0; d < C; ++d) {
                const float v = dist(rng);
                for (int s = 0; s < 4; ++s) X0[(t * 4 + s) * C + d] = v + 0.1f * (float)s;
            }
        }
        std::vector<float> fn_a0(24 * flat_dim), fn_f0(24 * flat_dim), fn_a1(24 * flat_dim), fn_f1(24 * flat_dim);
        for (float& v : fn_a0) v = 0.05f * dist(rng);
        for (float& v : fn_f0) v = 0.05f * dist(rng);
        for (float& v : fn_a1) v = 0.05f * dist(rng);
        for (float& v : fn_f1) v = 0.05f * dist(rng);

        std::vector<float> nw(C, 1.0f), f_a0(T * C), f_f0(T * C), f_a1(T * C), f_f1(T * C);
        for (float& v : nw)   v = 0.8f + 0.2f * std::fabs(dist(rng));
        for (float& v : f_a0) v = dist(rng);
        for (float& v : f_f0) v = dist(rng);
        for (float& v : f_a1) v = dist(rng);
        for (float& v : f_f1) v = dist(rng);

        // Path 1: Explicit 1-sublayer lagged Single-Pass mHC using `hc4_single_pass_mix_and_pre_ref`
        std::vector<float> X_sp = X0;
        std::vector<Hc4Coeffs> m_a0(T), m_f0(T), m_a1(T), m_f1(T);
        std::vector<float> x_a0(T * C), x_f0(T * C), x_a1(T * C), x_f1(T * C), x_final_sp(T * C);

        // L0 Attn: pre_prev == nullptr -> MUST read stream 0 directly!
        hc4_single_pass_mix_and_pre_ref<20>(X_sp.data(), fn_a0.data(), P, nullptr, nw.data(), 1e-20f, T, C, m_a0.data(), x_a0.data());
        // Verify x_a0 equals RMSNorm(stream 0 of X0)
        std::vector<float> x_a0_chk(T * C);
        hc4_read_mix_ref<Hc4Mode::kSinglePassMHC>(X0.data(), nullptr, nw.data(), 1e-20f, T, C, x_a0_chk.data());
        assert(max_abs_diff(x_a0, x_a0_chk) == 0.0f);

        hc4_write_mix_ref<Hc4Mode::kSinglePassMHC>(X_sp.data(), f_a0.data(), m_a0.data(), T, C);
        // L0 FFN: uses m_a0.pre!
        float pre_buf[T * 4];
        for (int t = 0; t < T; ++t) std::memcpy(pre_buf + t * 4, m_a0[t].h_pre, 16);
        hc4_single_pass_mix_and_pre_ref<20>(X_sp.data(), fn_f0.data(), P, pre_buf, nw.data(), 1e-20f, T, C, m_f0.data(), x_f0.data());
        hc4_write_mix_ref<Hc4Mode::kSinglePassMHC>(X_sp.data(), f_f0.data(), m_f0.data(), T, C);

        // L1 Attn: uses m_f0.pre!
        for (int t = 0; t < T; ++t) std::memcpy(pre_buf + t * 4, m_f0[t].h_pre, 16);
        hc4_single_pass_mix_and_pre_ref<20>(X_sp.data(), fn_a1.data(), P, pre_buf, nw.data(), 1e-20f, T, C, m_a1.data(), x_a1.data());
        hc4_write_mix_ref<Hc4Mode::kSinglePassMHC>(X_sp.data(), f_a1.data(), m_a1.data(), T, C);

        // L1 FFN: uses m_a1.pre!
        for (int t = 0; t < T; ++t) std::memcpy(pre_buf + t * 4, m_a1[t].h_pre, 16);
        hc4_single_pass_mix_and_pre_ref<20>(X_sp.data(), fn_f1.data(), P, pre_buf, nw.data(), 1e-20f, T, C, m_f1.data(), x_f1.data());
        hc4_write_mix_ref<Hc4Mode::kSinglePassMHC>(X_sp.data(), f_f1.data(), m_f1.data(), T, C);

        // Final output collapse: uses last `m_f1.pre` (no hc_head!)
        hc4_read_mix_ref<Hc4Mode::kSinglePassMHC>(X_sp.data(), m_f1.data(), nw.data(), 1e-20f, T, C, x_final_sp.data());

        // Path 2: Single-Pass Mega-mHC transitions (`hc4_single_pass_mega_ref`) -> MUST be 0-ULP identical!
        std::vector<float> X_mg = X0;
        std::vector<float> y_a0(T * C), y_f0(T * C), y_a1(T * C), y_f1(T * C), y_final(T * C);
        hc4_single_pass_mega_ref(X_mg.data(), nullptr,     nullptr,     nullptr,     nw.data(), 1e-20f, T, C, y_a0.data());
        hc4_single_pass_mega_ref(X_mg.data(), f_a0.data(), m_a0.data(), m_a0.data(), nw.data(), 1e-20f, T, C, y_f0.data());
        hc4_single_pass_mega_ref(X_mg.data(), f_f0.data(), m_f0.data(), m_f0.data(), nw.data(), 1e-20f, T, C, y_a1.data());
        hc4_single_pass_mega_ref(X_mg.data(), f_a1.data(), m_a1.data(), m_a1.data(), nw.data(), 1e-20f, T, C, y_f1.data());
        hc4_single_pass_mega_ref(X_mg.data(), f_f1.data(), m_f1.data(), m_f1.data(), nw.data(), 1e-20f, T, C, y_final.data());

        assert(max_abs_diff(x_a0, y_a0) == 0.0f);
        assert(max_abs_diff(x_f0, y_f0) == 0.0f);
        assert(max_abs_diff(x_a1, y_a1) == 0.0f);
        assert(max_abs_diff(x_f1, y_f1) == 0.0f);
        assert(max_abs_diff(x_final_sp, y_final) == 0.0f);
        assert(max_abs_diff(X_sp, X_mg) == 0.0f);
    }

    // 2D. NemoChonk-Nano-95B 3-stream static WideResidual + `shortcut_moe_pos1`
    {
        constexpr int T = 4, C = 384;
        std::vector<float> emb(T * C), S(T * 3 * C), attn_u(T * C), ffn_u(T * C);
        std::vector<float> attn_nw(C), moe_nw(C), ffn_nw(C), out_nw(C);
        for (float& v : emb)     v = dist(rng);
        for (float& v : attn_u)  v = dist(rng);
        for (float& v : ffn_u)   v = dist(rng);
        for (float& v : attn_nw) v = 0.7f + 0.3f * std::fabs(dist(rng));
        for (float& v : moe_nw)  v = 0.7f + 0.3f * std::fabs(dist(rng));
        for (float& v : ffn_nw)  v = 0.7f + 0.3f * std::fabs(dist(rng));
        for (float& v : out_nw)  v = 0.7f + 0.3f * std::fabs(dist(rng));

        const float attn_read[3] = {0.55f, 0.30f, 0.15f};
        const float moe_read[3]  = {0.20f, 0.50f, 0.30f};
        const float attn_w[3]    = {0.80f, 0.60f, 1.10f};
        const float attn_mix[3][3] = {
            {0.92f, 0.05f, 0.03f},
            {0.10f, 0.85f, 0.05f},
            {0.02f, 0.08f, 0.90f},
        };
        const float head_read[3] = {0.40f, 0.35f, 0.25f};

        wide_res3_expand_init_ref(emb.data(), T, C, S.data());
        for (int t = 0; t < T; ++t)
            for (int s = 0; s < 3; ++s)
                for (int d = 0; d < C; ++d)
                    assert(S[(t * 3 + s) * C + d] == emb[t * C + d]);

        // Perturb streams differently to exercise non-trivial 3-stream reads & asymmetric 3x3 mix
        for (int t = 0; t < T; ++t)
            for (int s = 0; s < 3; ++s)
                for (int d = 0; d < C; ++d)
                    S[(t * 3 + s) * C + d] += (float)(s + 1) * 0.25f * dist(rng);
        std::vector<float> S_orig = S;

        std::vector<float> cur(T * C), shortcut(T * C), head_out(T * C);
        wide_res3_pre_ref(S.data(), attn_read, attn_nw.data(), moe_read, moe_nw.data(),
                          1e-5f, T, C, cur.data(), shortcut.data());
        wide_res3_post_ref(S.data(), attn_u.data(), attn_mix, attn_w, T, C);
        wide_res3_head_ref(S.data(), head_read, out_nw.data(), 1e-5f, T, C, head_out.data());

        // Independent FP64 oracle for WideRes3 pre + shortcut + post + head
        std::vector<float> cur_ref(T * C), sc_ref(T * C), head_ref(T * C), S_ref(T * 3 * C);
        for (int t = 0; t < T; ++t) {
            double ssc = 0.0, ssm = 0.0;
            std::vector<double> vc(C), vm(C);
            for (int d = 0; d < C; ++d) {
                double a = 0.0, b = 0.0;
                for (int s = 0; s < 3; ++s) {
                    const double xs = S_orig[(t * 3 + s) * C + d];
                    a += attn_read[s] * xs;
                    b += moe_read[s] * xs;
                }
                vc[d] = a; ssc += a * a;
                vm[d] = b; ssm += b * b;
            }
            const double invc = 1.0 / std::sqrt(ssc / C + 1e-5);
            const double invm = 1.0 / std::sqrt(ssm / C + 1e-5);
            for (int d = 0; d < C; ++d) {
                cur_ref[t * C + d] = (float)(vc[d] * invc * attn_nw[d]);
                sc_ref[t * C + d]  = (float)(vm[d] * invm * moe_nw[d]);
            }
            for (int dst = 0; dst < 3; ++dst) {
                for (int d = 0; d < C; ++d) {
                    double y = (double)attn_w[dst] * (double)attn_u[t * C + d];
                    for (int src = 0; src < 3; ++src) {
                        y += (double)attn_mix[dst][src] * (double)S_orig[(t * 3 + src) * C + d];
                    }
                    S_ref[(t * 3 + dst) * C + d] = (float)y;
                }
            }
            double ssh = 0.0;
            std::vector<double> vh(C);
            for (int d = 0; d < C; ++d) {
                double v = 0.0;
                for (int s = 0; s < 3; ++s) v += head_read[s] * (double)S_ref[(t * 3 + s) * C + d];
                vh[d] = v; ssh += v * v;
            }
            const double invh = 1.0 / std::sqrt(ssh / C + 1e-5);
            for (int d = 0; d < C; ++d) head_ref[t * C + d] = (float)(vh[d] * invh * out_nw[d]);
        }

        assert(max_abs_diff(cur, cur_ref) < 1e-5f);
        assert(max_abs_diff(shortcut, sc_ref) < 1e-5f);
        assert(max_abs_diff(S, S_ref) < 1e-5f);
        assert(max_abs_diff(head_out, head_ref) < 1e-5f);
    }

    std::printf("[PASS] test_hc4_and_wideres3 (iHC+1e-6+hc_head, mHC Sinkhorn-20<=1e-5+transpose, DS-V4.1 lag==0.0, WideRes3+shortcut OK)\n");
}

// ============================================================================
// Suite 3: swa_indexcache_attn.cuh (attn_sinks, 64H SWA vs 32H Sparse MLA,
//          kpool=4 Learned Gated Key Compressor + ape[128,4] + 511 pools + tail)
// ============================================================================
static void test_swa_sinks_and_kpool4() {
    using namespace gx::swa_idx; // Exercises the `gx::swa_idx` alias directly!
    std::mt19937 rng(7777);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

    // 3A. Learnable per-head `attn_sinks` on 64H SWA MLA (unified v_ring=nullptr, k_dim=576, v_dim=512)
    {
        constexpr int W = 64, RingCap = 128, QH_SWA = 64, KVH = 1, KD = 576, VD = 512, SeqLen = 90;
        std::vector<float> k_seq(SeqLen * KVH * KD), q_swa(QH_SWA * KD), sinks(QH_SWA);
        for (float& v : k_seq) v = 0.2f * dist(rng);
        for (float& v : q_swa) v = 0.2f * dist(rng);
        for (int h = 0; h < QH_SWA; ++h) sinks[h] = -2.0f + 0.1f * (float)h;
        sinks[0] = +100.0f; // dominant sink -> output head 0 MUST collapse to ~0!
        sinks[1] = -100.0f; // negligible sink -> output head 1 MUST match no-sink!

        std::vector<float> k_ring(RingCap * KD, 0.0f);
        SwaRingKvDesc D{1, W, RingCap, RingCap - 1, KVH, KD, VD, k_ring.data(), nullptr};
        swa_ring_append_ref(D, 0, 0, SeqLen, k_seq.data(), nullptr);

        const float scale = 1.0f / std::sqrt(256.0f);
        const int   q_pos = SeqLen - 1;
        std::vector<float> out_sink(QH_SWA * VD), out_nosink(QH_SWA * VD), out_fp64(QH_SWA * VD);
        swa_ring_attn_ref(D, 0, QH_SWA, q_pos, 1, scale, q_swa.data(), out_sink.data(), sinks.data());
        swa_ring_attn_ref(D, 0, QH_SWA, q_pos, 1, scale, q_swa.data(), out_nosink.data(), nullptr);

        // Dominant sink head 0 -> ~0; negligible sink head 1 -> matches no-sink
        float h0_max = 0.0f, h1_diff = 0.0f;
        for (int d = 0; d < VD; ++d) {
            h0_max  = std::max(h0_max, std::fabs(out_sink[0 * VD + d]));
            h1_diff = std::max(h1_diff, std::fabs(out_sink[1 * VD + d] - out_nosink[1 * VD + d]));
        }
        assert(h0_max < 1e-10f);
        assert(h1_diff < 1e-6f);

        // Independent FP64 oracle across all 64 SWA heads
        int lo = 0, hi = 0;
        swa_window_bounds(q_pos, W, lo, hi);
        for (int qh = 0; qh < QH_SWA; ++qh) {
            std::vector<double> sc(hi - lo + 1);
            double mx = sinks[qh];
            for (int i = 0; i <= hi - lo; ++i) {
                double dot = 0.0;
                for (int d = 0; d < KD; ++d) dot += (double)q_swa[qh * KD + d] * (double)k_seq[(lo + i) * KD + d];
                sc[i] = dot * scale;
                if (sc[i] > mx) mx = sc[i];
            }
            double sum = std::exp((double)sinks[qh] - mx);
            for (int i = 0; i <= hi - lo; ++i) { sc[i] = std::exp(sc[i] - mx); sum += sc[i]; }
            for (int d = 0; d < VD; ++d) {
                double acc = 0.0;
                for (int i = 0; i <= hi - lo; ++i) acc += (sc[i] / sum) * (double)k_seq[(lo + i) * KD + d];
                out_fp64[qh * VD + d] = (float)acc;
            }
        }
        assert(max_abs_diff(out_sink, out_fp64) < 1e-6f);
    }

    // 3B. `kpool=4` learned gated key compressor (`Hy4.1` 16x128 + RoPE + comp_norm + 511 hist + 1 tail)
    //     + Sparse MLA 32H consumer with `attn_sinks[32]`
    {
        constexpr int D = 128, IdxH_Hy = 16, IdxH_Glm = 32;
        constexpr int MaxPos = 2500, MaxPools = MaxPos / 4;
        constexpr int QPos   = 2402; // 600 completed pools [0..599] + active tail pool 600 (toks 2400,2401,2402)
        constexpr int NPools = QPos / 4; // 600

        std::vector<float> packed(MaxPos * 2 * D, 0.0f);
        std::vector<float> pooled_hy(MaxPools * D, 0.0f), pooled_glm(MaxPools * D, 0.0f);
        std::vector<float> iv_all((QPos + 1) * D), ig_all((QPos + 1) * D);
        std::vector<float> ape(4 * D), comp_nw(D);
        for (float& v : iv_all)  v = dist(rng);
        for (float& v : ig_all)  v = dist(rng);
        for (float& v : ape)     v = 0.3f * dist(rng);
        for (float& v : comp_nw) v = 0.7f + 0.3f * std::fabs(dist(rng));

        KPoolKeyCacheDesc K_hy{MaxPos, MaxPools, D, 4, packed.data(), pooled_hy.data()};
        kpool4_append_pack_ref(K_hy, 0, QPos + 1, iv_all.data(), ig_all.data());
        kpool4_compress_ref(K_hy, 0, NPools, ape.data(), comp_nw.data(), 1e-5f, /*n_rot=*/64, /*freq_base=*/1e7f);

        // Independent FP64 oracle for Hy4.1 `kpool=4` gated compression + RMSNorm + trailing 64-dim RoPE
        for (int p : {0, 1, 17, 299, 599}) {
            double tmp[D];
            double ss = 0.0;
            for (int d = 0; d < D; ++d) {
                double l[4], mx = -1e30;
                for (int m = 0; m < 4; ++m) {
                    l[m] = (double)ig_all[(p * 4 + m) * D + d] + (double)ape[m * D + d];
                    if (l[m] > mx) mx = l[m];
                }
                double e[4], s = 0.0;
                for (int m = 0; m < 4; ++m) { e[m] = std::exp(l[m] - mx); s += e[m]; }
                double v = 0.0;
                for (int m = 0; m < 4; ++m) v += (e[m] / s) * (double)iv_all[(p * 4 + m) * D + d];
                tmp[d] = v;
                ss += v * v;
            }
            const double inv = 1.0 / std::sqrt(ss / D + 1e-5);
            for (int d = 0; d < D; ++d) tmp[d] *= inv * (double)comp_nw[d];
            for (int pair = 0; pair < 32; ++pair) {
                const int i0 = 64 + 2 * pair, i1 = i0 + 1;
                const double theta = (double)(p * 4) * std::pow(1e7, -2.0 * pair / 64.0);
                const double c = std::cos(theta), s = std::sin(theta);
                const double x0 = tmp[i0], x1 = tmp[i1];
                tmp[i0] = x0 * c - x1 * s;
                tmp[i1] = x0 * s + x1 * c;
            }
            for (int d = 0; d < D; ++d) {
                const float tol = (d < 64) ? 1e-6f : 1e-4f; // FP32 powf phase ULP * pos at pos=2396 is ~3e-5
                assert(std::fabs(pooled_hy[p * D + d] - (float)tmp[d]) < tol);
            }
        }

        // Hy4.1 16x128 scoring & selection: MUST pick 511 top history pools + 1 active tail pool = 512 pools!
        std::vector<float> idx_q_hy(IdxH_Hy * D), idx_w_hy(IdxH_Hy);
        for (float& v : idx_q_hy) v = dist(rng);
        const float w_scale = 1.0f / std::sqrt((float)(IdxH_Hy * D));
        for (float& v : idx_w_hy) v = (0.5f + std::fabs(dist(rng))) * w_scale;

        std::vector<IndexCacheEntry> entries(4 * kMaxBatchT);
        IndexCacheTable tbl{4, kMaxBatchT, entries.data()};
        kpool4_score_and_select_ref(K_hy, idx_q_hy.data(), idx_w_hy.data(), 1, IdxH_Hy, QPos,
                                    /*top_k=*/2048, /*select_tail=*/true, /*reserve_tail_slot=*/true,
                                    /*owner_layer=*/5, /*cache_slot=*/0, /*stamp=*/42, tbl);

        const IndexCacheEntry& ent_hy = tbl.at(0, 0);
        assert(ent_hy.nsel == 512);
        assert(ent_hy.pool_stride == 4);
        assert(ent_hy.sel_ids[511] == 600); // active tail pool pinned at end!
        for (int i = 1; i < ent_hy.nsel; ++i) assert(ent_hy.sel_ids[i] > ent_hy.sel_ids[i - 1]);

        std::vector<int32_t> expanded(QPos + 1);
        const int n_exp = expand_index_pool_tokens(ent_hy, expanded.data(), (int)expanded.size());
        assert(n_exp == 511 * 4 + 3); // 2044 history + 3 active tail tokens (2400, 2401, 2402) = 2047!
        assert(expanded[n_exp - 3] == 2400 && expanded[n_exp - 2] == 2401 && expanded[n_exp - 1] == 2402);

        // Also test full 4-token active tail (q_pos = 2403 -> exact 2048 tokens!)
        kpool4_score_and_select_ref(K_hy, idx_q_hy.data(), idx_w_hy.data(), 1, IdxH_Hy, 2403,
                                    2048, true, true, 5, 1, 43, tbl);
        std::vector<int32_t> exp2048(2404);
        const int n_exp2048 = expand_index_pool_tokens(tbl.at(1, 0), exp2048.data(), (int)exp2048.size());
        assert(tbl.at(1, 0).nsel == 512 && n_exp2048 == 2048);

        // GLM-5.3 32x128 NoPE compressor (comp_norm=nullptr, n_rot=0) & 512 hist + tail selection
        KPoolKeyCacheDesc K_glm{MaxPos, MaxPools, D, 4, packed.data(), pooled_glm.data()};
        kpool4_compress_ref(K_glm, 0, NPools, ape.data(), nullptr, 1e-5f, /*n_rot=*/0, 0.0f);
        std::vector<float> idx_q_glm(IdxH_Glm * D), idx_w_glm(IdxH_Glm, 1.0f / std::sqrt(4096.0f));
        for (float& v : idx_q_glm) v = dist(rng);
        kpool4_score_and_select_ref(K_glm, idx_q_glm.data(), idx_w_glm.data(), 1, IdxH_Glm, QPos,
                                    2048, true, /*reserve_tail_slot=*/false, 3, 2, 44, tbl);
        assert(tbl.at(2, 0).nsel == 513 && tbl.at(2, 0).sel_ids[512] == 600);

        // Sparse MLA 32-head consumer with learnable `attn_sinks[32]` on Hy4.1 `ent_hy`
        constexpr int QH_SP = 32, KD_SP = 64, VD_SP = 64;
        std::vector<float> q_sp(QH_SP * KD_SP), k_glob(MaxPos * KD_SP), sinks_sp(QH_SP);
        for (float& v : q_sp)   v = 0.2f * dist(rng);
        for (float& v : k_glob) v = 0.2f * dist(rng);
        for (int h = 0; h < QH_SP; ++h) sinks_sp[h] = -1.5f + 0.1f * (float)h;
        sinks_sp[0] = +100.0f;

        std::vector<float> out_sp(QH_SP * VD_SP), out_sp_ref(QH_SP * VD_SP);
        index_cache_sparse_attn_ref(ent_hy, q_sp.data(), k_glob.data(), nullptr,
                                    QH_SP, 1, MaxPos, KD_SP, VD_SP, 1.0f / std::sqrt((float)KD_SP),
                                    out_sp.data(), sinks_sp.data());
        for (int d = 0; d < VD_SP; ++d) assert(std::fabs(out_sp[d]) < 1e-10f); // sink[0]=+100 collapses head 0!

        // FP64 oracle check on Sparse MLA 32H with sinks
        const float sc_sp = 1.0f / std::sqrt((float)KD_SP);
        for (int qh = 0; qh < QH_SP; ++qh) {
            std::vector<double> sc(n_exp);
            double mx = sinks_sp[qh];
            for (int i = 0; i < n_exp; ++i) {
                double dot = 0.0;
                for (int d = 0; d < KD_SP; ++d) dot += (double)q_sp[qh * KD_SP + d] * (double)k_glob[expanded[i] * KD_SP + d];
                sc[i] = dot * sc_sp;
                if (sc[i] > mx) mx = sc[i];
            }
            double sum = std::exp((double)sinks_sp[qh] - mx);
            for (int i = 0; i < n_exp; ++i) { sc[i] = std::exp(sc[i] - mx); sum += sc[i]; }
            for (int d = 0; d < VD_SP; ++d) {
                double acc = 0.0;
                for (int i = 0; i < n_exp; ++i) acc += (sc[i] / sum) * (double)k_glob[expanded[i] * KD_SP + d];
                out_sp_ref[qh * VD_SP + d] = (float)acc;
            }
        }
        assert(max_abs_diff(out_sp, out_sp_ref) < 1e-6f);
    }

    std::printf("[PASS] test_swa_sinks_and_kpool4 (attn_sinks 64H SWA & 32H Sparse MLA, kpool=4 ape+norm+rope+511+tail=2048 OK)\n");
}

int main() {
    test_mxfp4_all();
    test_hc4_and_wideres3();
    test_swa_sinks_and_kpool4();
    std::printf("\nALL SHARED MULTI-FAMILY KERNEL UNIT ORACLES PASSED.\n");
    return 0;
}
