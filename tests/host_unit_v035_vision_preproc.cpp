// tests/host_unit_v035_vision_preproc.cpp — Exhaustive host unit oracle for v0.3.5 vision loader,
// preprocessing, and FP32 CPU ViT reference (Wave 1 Slot 1: vis-loader).
//
// Compile & run:
//   g++ -O3 -std=c++20 -march=x86-64-v3 -Wall -Wextra -Werror -I src tests/host_unit_v035_vision_preproc.cpp -o /tmp/host_unit_v035_vision_preproc && /tmp/host_unit_v035_vision_preproc

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <unistd.h>
#include <vector>

#include "vision/image_preproc.hpp"
#include "vision/mmproj_loader.hpp"
#include "vision/qwen4_vit_cpu.hpp"
#include "vision/vis_types.hpp"

using namespace gx::vis;

static int g_fails = 0;

#define CHECK(cond, msg, ...)                                                               \
    do {                                                                                    \
        if (!(cond)) {                                                                      \
            std::fprintf(stderr, "FAIL [%s:%d]: " msg "\n", __FILE__, __LINE__, ##__VA_ARGS__); \
            ++g_fails;                                                                      \
        }                                                                                   \
    } while (0)

// ---------------------------------------------------------------------------
// 1. smart_resize tests (nearbyint ties, min/max scaling, extreme aspects)
// ---------------------------------------------------------------------------
static void test_smart_resize() {
    int h = 0, w = 0;

    // .5 round-half-to-even ties (nearbyint vs llround)
    // 272 / 32 = 8.5 -> even 8 -> 256 (llround would give 288)
    smart_resize(272, 272, kDefaultMinPixels, kDefaultMaxPixels, h, w);
    CHECK(h == 256 && w == 256, "272x272 tie expected 256x256, got %dx%d", h, w);

    // 304 / 32 = 9.5 -> even 10 -> 320
    smart_resize(304, 304, kDefaultMinPixels, kDefaultMaxPixels, h, w);
    CHECK(h == 320 && w == 320, "304x304 tie expected 320x320, got %dx%d", h, w);

    // 336 / 32 = 10.5 -> even 10 -> 320 (llround would give 352)
    smart_resize(336, 336, kDefaultMinPixels, kDefaultMaxPixels, h, w);
    CHECK(h == 320 && w == 320, "336x336 tie expected 320x320, got %dx%d", h, w);

    // 368 / 32 = 11.5 -> even 12 -> 384
    smart_resize(368, 368, kDefaultMinPixels, kDefaultMaxPixels, h, w);
    CHECK(h == 384 && w == 384, "368x368 tie expected 384x384, got %dx%d", h, w);

    // min_pixels upscale (64x64 -> 256x256, 10x10 -> 256x256)
    smart_resize(64, 64, kDefaultMinPixels, kDefaultMaxPixels, h, w);
    CHECK(h == 256 && w == 256, "64x64 min_pixels expected 256x256, got %dx%d", h, w);

    smart_resize(10, 10, kDefaultMinPixels, kDefaultMaxPixels, h, w);
    CHECK(h == 256 && w == 256, "10x10 min_pixels expected 256x256, got %dx%d", h, w);

    // max_pixels downscale (4K 2160x3840 under 2M pixels)
    smart_resize(2160, 3840, kDefaultMinPixels, kDefaultMaxPixels, h, w);
    CHECK(h % 32 == 0 && w % 32 == 0 && h >= 32 && w >= 32,
          "4K resize not 32-aligned: %dx%d", h, w);
    CHECK((int64_t)h * (int64_t)w <= kDefaultMaxPixels,
          "4K resize exceeded max_pixels: %dx%d=%lld", h, w, (long long)h * w);
    // Analytical: beta = sqrt(2160*3840/2097152) = 1.98878 -> floor(2160/beta/32)*32 = 1056, floor(3840/beta/32)*32 = 1920
    CHECK(h == 1056 && w == 1920, "4K expected 1056x1920, got %dx%d", h, w);

    // Extreme aspect ratios
    smart_resize(10, 4096, kDefaultMinPixels, kDefaultMaxPixels, h, w);
    CHECK(h >= 32 && w >= 32 && h % 32 == 0 && w % 32 == 0,
          "10x4096 extreme aspect invalid: %dx%d", h, w);

    smart_resize(4096, 10, kDefaultMinPixels, kDefaultMaxPixels, h, w);
    CHECK(h >= 32 && w >= 32 && h % 32 == 0 && w % 32 == 0,
          "4096x10 extreme aspect invalid: %dx%d", h, w);

    std::printf("PASS: test_smart_resize\n");
}

// ---------------------------------------------------------------------------
// 2. resize_bicubic_rgb tests (Catmull-Rom a = -0.5, constant, ramp, antialias)
// ---------------------------------------------------------------------------
static void test_resize_bicubic() {
    // 2a. Identity copy
    {
        std::vector<uint8_t> src(32 * 24 * 3);
        for (size_t i = 0; i < src.size(); ++i) src[i] = (uint8_t)((i * 37 + 13) & 0xFFu);
        std::vector<uint8_t> dst(src.size(), 0);
        resize_bicubic_rgb(src.data(), 32, 24, dst.data(), 32, 24);
        CHECK(dst == src, "identity bicubic resize mismatch");
    }

    // 2b. Constant image invariance across upscale & downscale
    for (int mode = 0; mode < 2; ++mode) {
        const int sw = mode == 0 ? 19 : 97;
        const int sh = mode == 0 ? 13 : 65;
        const int dw = mode == 0 ? 64 : 32;
        const int dh = mode == 0 ? 32 : 32;
        std::vector<uint8_t> src((size_t)sw * (size_t)sh * 3u);
        for (int i = 0; i < sw * sh; ++i) {
            src[(size_t)i * 3 + 0] = 42;
            src[(size_t)i * 3 + 1] = 137;
            src[(size_t)i * 3 + 2] = 251;
        }
        std::vector<uint8_t> dst((size_t)dw * (size_t)dh * 3u, 0);
        resize_bicubic_rgb(src.data(), sw, sh, dst.data(), dw, dh);
        int bad = 0;
        for (int i = 0; i < dw * dh; ++i) {
            if (dst[(size_t)i * 3 + 0] != 42 ||
                dst[(size_t)i * 3 + 1] != 137 ||
                dst[(size_t)i * 3 + 2] != 251) {
                ++bad;
            }
        }
        CHECK(bad == 0, "constant image invariance failed (mode=%d, bad=%d)", mode, bad);
    }

    // 2c. Linear horizontal + vertical ramp accuracy (interior pixels)
    {
        const int sw = 64, sh = 64, dw = 32, dh = 32;
        std::vector<uint8_t> src((size_t)sw * (size_t)sh * 3u);
        for (int y = 0; y < sh; ++y) {
            for (int x = 0; x < sw; ++x) {
                const size_t idx = ((size_t)y * (size_t)sw + (size_t)x) * 3u;
                src[idx + 0] = (uint8_t)(x * 4);
                src[idx + 1] = (uint8_t)(y * 4);
                src[idx + 2] = (uint8_t)((x + y) * 2);
            }
        }
        std::vector<uint8_t> dst((size_t)dw * (size_t)dh * 3u);
        resize_bicubic_rgb(src.data(), sw, sh, dst.data(), dw, dh);
        int max_err = 0;
        for (int y = 2; y < dh - 2; ++y) {
            for (int x = 2; x < dw - 2; ++x) {
                const double cx = (x + 0.5) * (double)sw / (double)dw - 0.5;
                const double cy = (y + 0.5) * (double)sh / (double)dh - 0.5;
                const int er = (int)std::llround(cx * 4.0);
                const int eg = (int)std::llround(cy * 4.0);
                const int eb = (int)std::llround((cx + cy) * 2.0);
                const size_t idx = ((size_t)y * (size_t)dw + (size_t)x) * 3u;
                max_err = std::max(max_err, std::abs((int)dst[idx + 0] - er));
                max_err = std::max(max_err, std::abs((int)dst[idx + 1] - eg));
                max_err = std::max(max_err, std::abs((int)dst[idx + 2] - eb));
            }
        }
        CHECK(max_err <= 1, "linear ramp bicubic max_err=%d > 1", max_err);
    }

    // 2d. Downscale antialias check: 1-px checkerboard 0/255 downscaled 2x -> ~128 (NOT aliased 0/255)
    {
        const int sw = 64, sh = 64, dw = 32, dh = 32;
        std::vector<uint8_t> src((size_t)sw * (size_t)sh * 3u);
        for (int y = 0; y < sh; ++y) {
            for (int x = 0; x < sw; ++x) {
                const uint8_t v = ((x + y) & 1) ? 255 : 0;
                const size_t idx = ((size_t)y * (size_t)sw + (size_t)x) * 3u;
                src[idx + 0] = v; src[idx + 1] = v; src[idx + 2] = v;
            }
        }
        std::vector<uint8_t> dst((size_t)dw * (size_t)dh * 3u);
        resize_bicubic_rgb(src.data(), sw, sh, dst.data(), dw, dh);
        int max_dev = 0;
        for (int y = 4; y < dh - 4; ++y) {
            for (int x = 4; x < dw - 4; ++x) {
                const size_t idx = ((size_t)y * (size_t)dw + (size_t)x) * 3u;
                max_dev = std::max(max_dev, std::abs((int)dst[idx] - 128));
            }
        }
        CHECK(max_dev <= 2, "checkerboard 2x antialias downscale max_dev=%d > 2", max_dev);
    }

    std::printf("PASS: test_resize_bicubic\n");
}

// ---------------------------------------------------------------------------
// 3. Pre-ViT 2x2 spatial-merge permutation & [C=3, H=16, W=16] channel-planar check
// ---------------------------------------------------------------------------
static void test_preproc_2x2_merge_and_planar() {
    DecodedImage img;
    img.h = 64; // H_grid = 4, H_m = 2
    img.w = 96; // W_grid = 6, W_m = 3
    img.rgb.resize((size_t)img.h * (size_t)img.w * 3u);
    for (int y = 0; y < img.h; ++y) {
        for (int x = 0; x < img.w; ++x) {
            const size_t idx = ((size_t)y * (size_t)img.w + (size_t)x) * 3u;
            img.rgb[idx + 0] = (uint8_t)((y * 3 + 1) & 0xFF);
            img.rgb[idx + 1] = (uint8_t)((x * 2 + 5) & 0xFF);
            img.rgb[idx + 2] = (uint8_t)(((y / 16) * 20 + (x / 16) * 3 + 7) & 0xFF);
        }
    }

    MmprojMeta meta{};
    PreprocImage pp;
    std::string err;
    CHECK(preprocess_image(img, meta, 1024, 1000000, pp, err), "preprocess_image failed: %s", err.c_str());
    CHECK(pp.h_px == 64 && pp.w_px == 96, "expected 64x96, got %dx%d", pp.h_px, pp.w_px);
    CHECK(pp.h_grid == 4 && pp.w_grid == 6, "expected grid 4x6, got %dx%d", pp.h_grid, pp.w_grid);
    CHECK(pp.h_m == 2 && pp.w_m == 3, "expected merged 2x3, got %dx%d", pp.h_m, pp.w_m);
    CHECK(pp.n_raw == 24 && pp.n_llm == 6, "expected n_raw=24 n_llm=6");

    float max_diff = 0.0f;
    for (int mr = 0; mr < 2; ++mr) {
        for (int mc = 0; mc < 3; ++mc) {
            const int m = mr * 3 + mc;
            for (int sr = 0; sr < 2; ++sr) {
                for (int sc = 0; sc < 2; ++sc) {
                    const int s = m * 4 + (sr * 2 + sc);
                    const int exp_gh = mr * 2 + sr;
                    const int exp_gw = mc * 2 + sc;
                    CHECK(pp.grid_h[(size_t)s] == exp_gh && pp.grid_w[(size_t)s] == exp_gw,
                          "slot %d coord (%d,%d) != (%d,%d)",
                          s, pp.grid_h[(size_t)s], pp.grid_w[(size_t)s], exp_gh, exp_gw);
                    const float* p = pp.patches_chw.data() + (size_t)s * 768u;
                    for (int c = 0; c < 3; ++c) {
                        for (int py = 0; py < 16; ++py) {
                            for (int px = 0; px < 16; ++px) {
                                const int gy = exp_gh * 16 + py;
                                const int gx_ = exp_gw * 16 + px;
                                const uint8_t u = img.rgb[((size_t)gy * (size_t)img.w + (size_t)gx_) * 3u + (size_t)c];
                                const float exp_v = ((float)u / 255.0f - 0.5f) / 0.5f;
                                const float got_v = p[c * 256 + py * 16 + px];
                                max_diff = std::max(max_diff, std::fabs(got_v - exp_v));
                            }
                        }
                    }
                }
            }
        }
    }
    CHECK(max_diff < 1e-6f, "channel-planar patch value max_diff=%g", max_diff);
    std::printf("PASS: test_preproc_2x2_merge_and_planar (max_diff=%.2e)\n", max_diff);
}

// ---------------------------------------------------------------------------
// 4. 48x48 bilinear pos_embed interpolation
// ---------------------------------------------------------------------------
static void test_pos_embed_bilinear() {
    const int G = 48;
    const int D = 16;
    std::vector<float> table((size_t)(G * G) * (size_t)D);
    // Exact bilinear function: f(y, x, d) = 0.1*(d+1)*y + 0.07*(d+2)*x + 0.002*(d+1)*y*x + (float)d
    auto ref_fn = [](float fy, float fx, int d) -> float {
        return 0.1f * (float)(d + 1) * fy + 0.07f * (float)(d + 2) * fx +
               0.002f * (float)(d + 1) * fy * fx + (float)d;
    };
    for (int y = 0; y < G; ++y) {
        for (int x = 0; x < G; ++x) {
            for (int d = 0; d < D; ++d) {
                table[(size_t)(y * G + x) * (size_t)D + (size_t)d] = ref_fn((float)y, (float)x, d);
            }
        }
    }

    // Non-square 6x10 grid in 2x2 merged order
    const int H_grid = 6, W_grid = 10, N = H_grid * W_grid;
    std::vector<int32_t> gh(N), gw(N);
    int idx = 0;
    for (int mr = 0; mr < H_grid / 2; ++mr) {
        for (int mc = 0; mc < W_grid / 2; ++mc) {
            for (int sr = 0; sr < 2; ++sr) {
                for (int sc = 0; sc < 2; ++sc) {
                    gh[(size_t)idx] = mr * 2 + sr;
                    gw[(size_t)idx] = mc * 2 + sc;
                    ++idx;
                }
            }
        }
    }
    std::vector<float> out((size_t)N * (size_t)D, 0.0f);
    interp_pos_embed_48x48(table.data(), G, D, H_grid, W_grid, gh.data(), gw.data(), N, out.data(), false);

    float max_corner = 0.0f, max_all = 0.0f;
    for (int s = 0; s < N; ++s) {
        const float fy = (float)gh[(size_t)s] * 47.0f / (float)(H_grid - 1);
        const float fx = (float)gw[(size_t)s] * 47.0f / (float)(W_grid - 1);
        const bool is_corner = (gh[(size_t)s] == 0 || gh[(size_t)s] == H_grid - 1) &&
                               (gw[(size_t)s] == 0 || gw[(size_t)s] == W_grid - 1);
        const int cy = (gh[(size_t)s] == 0) ? 0 : (G - 1);
        const int cx = (gw[(size_t)s] == 0) ? 0 : (G - 1);
        for (int d = 0; d < D; ++d) {
            const float got = out[(size_t)s * (size_t)D + (size_t)d];
            if (is_corner) {
                const float exact_corner = table[(size_t)(cy * G + cx) * (size_t)D + (size_t)d];
                max_corner = std::max(max_corner, std::fabs(got - exact_corner));
            }
            const double ref_d = 0.1 * (double)(d + 1) * (double)fy +
                                 0.07 * (double)(d + 2) * (double)fx +
                                 0.002 * (double)(d + 1) * (double)fy * (double)fx + (double)d;
            max_all = std::max(max_all, (float)std::fabs((double)got - ref_d));
        }
    }
    CHECK(max_corner == 0.0f, "pos_embed corner diff=%g (expected exact 0.0)", max_corner);
    CHECK(max_all < 5e-5f, "pos_embed interior diff=%g", max_all);

    // 1x1 safety check
    int32_t g0 = 0;
    std::vector<float> out1((size_t)D, 0.0f);
    interp_pos_embed_48x48(table.data(), G, D, 1, 1, &g0, &g0, 1, out1.data(), false);
    for (int d = 0; d < D; ++d) {
        CHECK(std::fabs(out1[(size_t)d] - table[(size_t)d]) < 1e-6f, "1x1 pos_embed mismatch at d=%d", d);
    }
    std::printf("PASS: test_pos_embed_bilinear (corner=%.2e all=%.2e)\n", max_corner, max_all);
}

// ---------------------------------------------------------------------------
// 5. 2D ViT rotate_half RoPE (head_dim=72, rot_dim=36, theta=10000)
// ---------------------------------------------------------------------------
static void test_vit_2d_rope() {
    const int Dh = 72;
    const int rot = 36;
    const std::vector<int32_t> gh = {0, 3, 7, 15};
    const std::vector<int32_t> gw = {0, 5, 2, 11};
    std::vector<float> cos_t, sin_t;
    build_vit_2d_rope_cos_sin(gh.data(), gw.data(), (int)gh.size(), Dh, 10000.0f, cos_t, sin_t);

    std::vector<float> base((size_t)Dh);
    for (int j = 0; j < Dh; ++j) base[(size_t)j] = std::sin(0.31f * (float)(j + 1)) * 1.7f - 0.2f;

    // (0, 0) exact identity
    {
        std::vector<float> v = base;
        apply_vit_2d_rope_vec(v.data(), cos_t.data(), sin_t.data(), Dh);
        float diff0 = 0.0f;
        for (int j = 0; j < Dh; ++j) diff0 = std::max(diff0, std::fabs(v[(size_t)j] - base[(size_t)j]));
        CHECK(diff0 == 0.0f, "RoPE (0,0) not exact identity: diff=%g", diff0);
    }

    // Norm preservation and direct formula match for all positions
    double base_norm2 = 0.0;
    for (float x : base) base_norm2 += (double)x * (double)x;
    for (size_t s = 0; s < gh.size(); ++s) {
        std::vector<float> v = base;
        apply_vit_2d_rope_vec(v.data(), cos_t.data() + s * rot, sin_t.data() + s * rot, Dh);
        double norm2 = 0.0;
        for (float x : v) norm2 += (double)x * (double)x;
        CHECK(std::fabs(norm2 - base_norm2) < 1e-4,
              "RoPE norm drift at s=%zu: %g vs %g", s, norm2, base_norm2);
        for (int j = 0; j < rot; ++j) {
            const int k = j % 18;
            const double freq = std::pow(10000.0, -2.0 * (double)k / 36.0);
            const double ang = (double)(j < 18 ? gh[s] : gw[s]) * freq;
            const double c = std::cos(ang), sn = std::sin(ang);
            const double e0 = (double)base[(size_t)j] * c - (double)base[(size_t)(j + rot)] * sn;
            const double e1 = (double)base[(size_t)(j + rot)] * c + (double)base[(size_t)j] * sn;
            CHECK(std::fabs(v[(size_t)j] - (float)e0) < 1e-5f, "RoPE j=%d mismatch", j);
            CHECK(std::fabs(v[(size_t)(j + rot)] - (float)e1) < 1e-5f, "RoPE j+36=%d mismatch", j + rot);
        }
    }
    std::printf("PASS: test_vit_2d_rope\n");
}

// ---------------------------------------------------------------------------
// 6. Dual GELU (gelu_pytorch_tanh vs cancellation-safe exact erf/erfc GELU)
// ---------------------------------------------------------------------------
static void test_dual_gelu() {
    const float xs[] = {-12.0f, -10.0f, -8.0f, -5.6f, -5.4f, -2.0f, -1.0f, 0.0f, 0.5f, 1.0f, 3.0f, 10.0f};
    for (float x : xs) {
        const double xd = (double)x;
        const double ref_tanh = 0.5 * xd * (1.0 + std::tanh(0.7978845608028654 * xd * (1.0 + 0.044715 * xd * xd)));
        const double ref_erf  = 0.5 * xd * std::erfc(-xd * 0.7071067811865475244);
        const float gt = gelu_pytorch_tanh(x);
        const float ge = gelu_exact_erf(x);
        CHECK(std::fabs((double)gt - ref_tanh) <= 1e-6 * (1.0 + std::fabs(ref_tanh)),
              "gelu_pytorch_tanh(%g) got %g ref %g", x, gt, ref_tanh);
        CHECK(std::fabs((double)ge - ref_erf) <= 1e-6 * (1.0 + std::fabs(ref_erf)),
              "gelu_exact_erf(%g) got %.9e ref %.9e", x, ge, ref_erf);
    }
    // Cancellation check at x = -10.0f: naive (1.0f + erff(-7.071f)) is exact 0.0f, erfcf keeps true ~-3.81e-23
    const float ge_neg10 = gelu_exact_erf(-10.0f);
    CHECK(ge_neg10 < 0.0f && std::isfinite(ge_neg10), "gelu_exact_erf(-10.0f) cancelled to %g", ge_neg10);
    // Tanh vs erf must genuinely differ around x = 1.0f (~1.5e-4)
    CHECK(std::fabs(gelu_pytorch_tanh(1.0f) - gelu_exact_erf(1.0f)) > 1e-4f,
          "tanh and erf GELU unexpectedly identical at x=1.0");
    std::printf("PASS: test_dual_gelu (erf(-10)=%.3e)\n", ge_neg10);
}

// ---------------------------------------------------------------------------
// 7. MXFP4 direct unit check + Synthetic 334-tensor GGUF mmproj + CPU ViT oracle
// ---------------------------------------------------------------------------
static uint16_t f32_to_bf16(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}

static void quantize_q8_0_row(const float* src, uint8_t* dst, int n) {
    for (int b = 0; b < n / 32; ++b) {
        const float* x = src + b * 32;
        float amax = 0.0f;
        for (int j = 0; j < 32; ++j) amax = std::max(amax, std::fabs(x[j]));
        const float d = amax / 127.0f;
        const float id = (d > 0.0f) ? (1.0f / d) : 0.0f;
        const uint16_t dh = gx::float_to_half_bits(d);
        uint8_t* blk = dst + (size_t)b * 34u;
        blk[0] = (uint8_t)(dh & 0xFFu);
        blk[1] = (uint8_t)(dh >> 8);
        for (int j = 0; j < 32; ++j) {
            int q = (int)std::llround(x[j] * id);
            if (q < -127) q = -127;
            if (q > 127) q = 127;
            blk[2 + j] = (uint8_t)(int8_t)q;
        }
    }
}

static void quantize_mxfp4_row(const float* src, uint8_t* dst, int n) {
    static constexpr int8_t kLut[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};
    for (int b = 0; b < n / 32; ++b) {
        const float* x = src + b * 32;
        float amax = 0.0f;
        for (int j = 0; j < 32; ++j) amax = std::max(amax, std::fabs(x[j]));
        uint8_t e = 0;
        if (amax > 0.0f) {
            int exp_i = (int)std::floor(std::log2(amax)) - 2 + 127;
            if (exp_i < 0) exp_i = 0;
            if (exp_i > 254) exp_i = 254;
            e = (uint8_t)exp_i;
        }
        const float d = mxfp4_e8m0_to_fp32_half(e);
        uint8_t* blk = dst + (size_t)b * 17u;
        blk[0] = e;
        uint8_t codes[32];
        for (int j = 0; j < 32; ++j) {
            int best = 0;
            float best_err = std::numeric_limits<float>::infinity();
            for (int c = 0; c < 16; ++c) {
                const float err = std::fabs(d * (float)kLut[c] - x[j]);
                if (err < best_err) { best_err = err; best = c; }
            }
            codes[j] = (uint8_t)best;
        }
        for (int j = 0; j < 16; ++j) {
            blk[1 + j] = (uint8_t)((codes[j] & 0x0Fu) | ((codes[j + 16] & 0x0Fu) << 4));
        }
    }
}

static void test_mxfp4_exact_dequant() {
    // Verify GGML type_info(39)
    const gx::TypeInfo* ti = gx::type_info(gx::GGML_TYPE_MXFP4);
    CHECK(ti != nullptr && std::strcmp(ti->name, "MXFP4") == 0 &&
          ti->block_elems == 32 && ti->block_bytes == 17,
          "gguf_pack type_info(39) mismatch");

    static constexpr float kE2M1[16] = {
        0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
        0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
    };
    const uint8_t exps[] = {0, 1, 2, 126, 127, 128, 130};
    for (uint8_t e : exps) {
        uint8_t blk[17];
        blk[0] = e;
        // Pack low nibble = j (0..15), high nibble = (15 - j) (15..0)
        for (int j = 0; j < 16; ++j) {
            blk[1 + j] = (uint8_t)((j & 0x0F) | (((15 - j) & 0x0F) << 4));
        }
        float out[32];
        CHECK(dequant_mxfp4_row(blk, out, 32), "dequant_mxfp4_row failed");
        const double scale = std::ldexp(1.0, (int)e - 127);
        for (int j = 0; j < 16; ++j) {
            const float e_lo = (float)(scale * (double)kE2M1[j]);
            const float e_hi = (float)(scale * (double)kE2M1[15 - j]);
            CHECK(out[j] == e_lo, "MXFP4 e=%u lo[%d] got %g exp %g", e, j, out[j], e_lo);
            CHECK(out[j + 16] == e_hi, "MXFP4 e=%u hi[%d] got %g exp %g", e, j, out[j + 16], e_hi);
        }
    }
    std::printf("PASS: test_mxfp4_exact_dequant\n");
}

static void test_quant_tensor_dequant_types() {
    // Verify Q5_0, Q5_1, Q4_K through MmprojModel::dequant_tensor_f32 vs gx::dequant_row
    const uint32_t types[] = {kGgmlTypeQ5_0, kGgmlTypeQ5_1, kGgmlTypeQ4_K};
    for (uint32_t t : types) {
        const int cols = 256;
        const int rows = 2;
        const int64_t rb = gx::row_bytes(t, cols);
        CHECK(rb > 0, "row_bytes failed for type %u", t);
        std::vector<uint8_t> raw((size_t)rows * (size_t)rb);
        // Deterministic well-formed block bytes (keep fp16 scale headers finite, e.g. 0x3C00 = 1.0)
        for (size_t i = 0; i < raw.size(); ++i) raw[i] = (uint8_t)((i * 73 + 11) & 0xFFu);
        for (int r = 0; r < rows; ++r) {
            uint8_t* rowp = raw.data() + (size_t)r * (size_t)rb;
            const int be = gx::q_elems(t), bb = gx::q_bytes(t);
            for (int b = 0; b < cols / be; ++b) {
                uint8_t* bp = rowp + (size_t)b * (size_t)bb;
                bp[0] = 0x00; bp[1] = 0x3C; // d = 1.0 in f16
                if (t == kGgmlTypeQ5_1 || t == kGgmlTypeQ4_K) {
                    bp[2] = 0x00; bp[3] = 0x38; // m / dmin = 0.5 in f16
                }
            }
        }
        MmprojTensorInfo ti;
        ti.name = "test";
        ti.type = t;
        ti.ndims = 2;
        ti.ne[0] = cols; ti.ne[1] = rows; ti.ne[2] = 1; ti.ne[3] = 1;
        ti.nbytes = (uint64_t)raw.size();

        std::vector<float> got((size_t)rows * (size_t)cols, 0.0f);
        std::vector<float> ref((size_t)rows * (size_t)cols, 0.0f);
        CHECK(MmprojModel::dequant_tensor_f32(ti, raw.data(), got.data()),
              "dequant_tensor_f32 failed for type %u", t);
        for (int r = 0; r < rows; ++r) {
            CHECK(gx::dequant_row(t, raw.data() + (size_t)r * (size_t)rb,
                                  ref.data() + (size_t)r * (size_t)cols, cols),
                  "gx::dequant_row failed for type %u", t);
        }
        CHECK(got == ref, "dequant_tensor_f32 mismatch vs gx::dequant_row for type %u", t);
    }
    std::printf("PASS: test_quant_tensor_dequant_types (Q5_0/Q5_1/Q4_K)\n");
}

// Minimal GGUF v3 writer for synthetic 334-tensor mmproj tests
struct SynthGguf {
    struct KvEntry {
        std::string key;
        uint32_t vtype;
        std::vector<uint8_t> payload;
    };
    struct TensorEntry {
        std::string name;
        std::vector<uint64_t> dims;
        uint32_t type;
        uint64_t rel_off;
    };
    std::vector<KvEntry> kvs;
    std::vector<TensorEntry> tensors;
    std::vector<uint8_t> data;

    static void append_u32(std::vector<uint8_t>& b, uint32_t v) {
        const uint8_t* p = (const uint8_t*)&v;
        b.insert(b.end(), p, p + 4);
    }
    static void append_u64(std::vector<uint8_t>& b, uint64_t v) {
        const uint8_t* p = (const uint8_t*)&v;
        b.insert(b.end(), p, p + 8);
    }
    static void append_f32(std::vector<uint8_t>& b, float v) {
        const uint8_t* p = (const uint8_t*)&v;
        b.insert(b.end(), p, p + 4);
    }
    static void append_str(std::vector<uint8_t>& b, const std::string& s) {
        append_u64(b, (uint64_t)s.size());
        b.insert(b.end(), s.begin(), s.end());
    }

    void add_kv_str(const std::string& k, const std::string& v) {
        KvEntry e{k, 8u, {}};
        append_str(e.payload, v);
        kvs.push_back(std::move(e));
    }
    void add_kv_u32(const std::string& k, uint32_t v) {
        KvEntry e{k, 4u, {}};
        append_u32(e.payload, v);
        kvs.push_back(std::move(e));
    }
    void add_kv_f32(const std::string& k, float v) {
        KvEntry e{k, 6u, {}};
        append_f32(e.payload, v);
        kvs.push_back(std::move(e));
    }
    void add_kv_bool_arr(const std::string& k, const std::vector<bool>& arr) {
        KvEntry e{k, 9u, {}};
        append_u32(e.payload, 7u); // elem_kind = bool
        append_u64(e.payload, (uint64_t)arr.size());
        for (bool b : arr) e.payload.push_back(b ? 1u : 0u);
        kvs.push_back(std::move(e));
    }
    void add_kv_f32_arr(const std::string& k, const std::vector<float>& arr) {
        KvEntry e{k, 9u, {}};
        append_u32(e.payload, 6u); // elem_kind = f32
        append_u64(e.payload, (uint64_t)arr.size());
        for (float f : arr) append_f32(e.payload, f);
        kvs.push_back(std::move(e));
    }

    uint64_t append_blob(const void* bytes, size_t nbytes) {
        while ((data.size() & 31u) != 0u) data.push_back(0);
        const uint64_t off = (uint64_t)data.size();
        const uint8_t* p = static_cast<const uint8_t*>(bytes);
        data.insert(data.end(), p, p + nbytes);
        return off;
    }

    void add_tensor(const std::string& name, std::vector<uint64_t> dims, uint32_t type, uint64_t rel_off) {
        tensors.push_back(TensorEntry{name, std::move(dims), type, rel_off});
    }

    bool write_file(const std::string& path) const {
        std::vector<uint8_t> hdr;
        hdr.reserve(32768);
        append_u32(hdr, 0x46554747u); // "GGUF"
        append_u32(hdr, 3u);          // version 3
        append_u64(hdr, (uint64_t)tensors.size());
        append_u64(hdr, (uint64_t)kvs.size());
        for (const auto& kv : kvs) {
            append_str(hdr, kv.key);
            append_u32(hdr, kv.vtype);
            hdr.insert(hdr.end(), kv.payload.begin(), kv.payload.end());
        }
        for (const auto& t : tensors) {
            append_str(hdr, t.name);
            append_u32(hdr, (uint32_t)t.dims.size());
            for (uint64_t d : t.dims) append_u64(hdr, d);
            append_u32(hdr, t.type);
            append_u64(hdr, t.rel_off);
        }
        while ((hdr.size() & 31u) != 0u) hdr.push_back(0);

        std::FILE* f = std::fopen(path.c_str(), "wb");
        if (!f) return false;
        const bool ok1 = std::fwrite(hdr.data(), 1, hdr.size(), f) == hdr.size();
        const bool ok2 = data.empty() || (std::fwrite(data.data(), 1, data.size(), f) == data.size());
        std::fclose(f);
        return ok1 && ok2;
    }
};

static std::vector<float> make_det_vec(size_t n, uint32_t seed, float scale) {
    std::vector<float> v(n);
    uint64_t st = seed * 0x9E3779B97F4A7C15ull + 1ull;
    for (size_t i = 0; i < n; ++i) {
        st ^= st >> 12; st ^= st << 25; st ^= st >> 27;
        const uint32_t r = (uint32_t)((st * 0x2545F4914F6CDD1Dull) >> 32);
        const float u = (float)(r & 0xFFFFu) / 32768.0f - 1.0f;
        v[i] = u * scale;
    }
    return v;
}

static uint64_t encode_and_append(SynthGguf& g, const std::vector<float>& f32,
                                  int rows, int cols, uint32_t type) {
    if (type == kGgmlTypeF32) {
        return g.append_blob(f32.data(), f32.size() * sizeof(float));
    }
    if (type == kGgmlTypeF16) {
        std::vector<uint16_t> buf(f32.size());
        for (size_t i = 0; i < f32.size(); ++i) buf[i] = gx::float_to_half_bits(f32[i]);
        return g.append_blob(buf.data(), buf.size() * sizeof(uint16_t));
    }
    if (type == kGgmlTypeBF16) {
        std::vector<uint16_t> buf(f32.size());
        for (size_t i = 0; i < f32.size(); ++i) buf[i] = f32_to_bf16(f32[i]);
        return g.append_blob(buf.data(), buf.size() * sizeof(uint16_t));
    }
    if (type == kGgmlTypeQ8_0) {
        const size_t rb = (size_t)(cols / 32) * 34u;
        std::vector<uint8_t> buf((size_t)rows * rb);
        for (int r = 0; r < rows; ++r) {
            quantize_q8_0_row(f32.data() + (size_t)r * (size_t)cols, buf.data() + (size_t)r * rb, cols);
        }
        return g.append_blob(buf.data(), buf.size());
    }
    if (type == kGgmlTypeMXFP4) {
        const size_t rb = (size_t)(cols / 32) * 17u;
        std::vector<uint8_t> buf((size_t)rows * rb);
        for (int r = 0; r < rows; ++r) {
            quantize_mxfp4_row(f32.data() + (size_t)r * (size_t)cols, buf.data() + (size_t)r * rb, cols);
        }
        return g.append_blob(buf.data(), buf.size());
    }
    return 0;
}

static std::string build_synth_mmproj(const std::string& path,
                                      int ffn_hidden,
                                      int out_dim,
                                      bool deepstack_bad,
                                      bool pad_4d_dims,
                                      bool omit_last_tensor) {
    const int D = 1152;
    SynthGguf g;
    g.add_kv_str("general.architecture", "clip");
    g.add_kv_str("clip.projector_type", "qwen3vl_merger");
    g.add_kv_u32("clip.vision.block_count", 27);
    g.add_kv_u32("clip.vision.embedding_length", (uint32_t)D);
    g.add_kv_u32("clip.vision.feed_forward_length", (uint32_t)ffn_hidden);
    g.add_kv_u32("clip.vision.attention.head_count", 16);
    g.add_kv_u32("clip.vision.patch_size", 16);
    g.add_kv_u32("clip.vision.spatial_merge_size", 2);
    g.add_kv_u32("clip.vision.projection_dim", (uint32_t)out_dim);
    g.add_kv_f32("clip.vision.attention.layer_norm_epsilon", 1e-6f);
    g.add_kv_f32_arr("clip.vision.image_mean", {0.5f, 0.5f, 0.5f});
    g.add_kv_f32_arr("clip.vision.image_std",  {0.5f, 0.5f, 0.5f});
    std::vector<bool> ds(27, false);
    if (deepstack_bad) ds[13] = true;
    g.add_kv_bool_arr("clip.vision.is_deepstack_layers", ds);

    auto dims1 = [&](uint64_t a) -> std::vector<uint64_t> {
        return pad_4d_dims ? std::vector<uint64_t>{a, 1, 1, 1} : std::vector<uint64_t>{a};
    };
    auto dims2 = [&](uint64_t a, uint64_t b) -> std::vector<uint64_t> {
        return pad_4d_dims ? std::vector<uint64_t>{a, b, 1, 1} : std::vector<uint64_t>{a, b};
    };

    // Front-end: test mixed F32 (w0) + BF16 (w1) patch_embd folding (Discrepancy #1!)
    const auto pw0 = make_det_vec((size_t)D * 768u, 11, 0.03f);
    const auto pw1 = make_det_vec((size_t)D * 768u, 12, 0.03f);
    const auto pb  = make_det_vec((size_t)D, 13, 0.05f);
    const auto pos = make_det_vec((size_t)2304u * (size_t)D, 14, 0.05f);
    g.add_tensor("v.patch_embd.weight",   {16, 16, 3, (uint64_t)D}, kGgmlTypeF32,  encode_and_append(g, pw0, D * 48, 16, kGgmlTypeF32));
    g.add_tensor("v.patch_embd.weight.1", {16, 16, 3, (uint64_t)D}, kGgmlTypeBF16, encode_and_append(g, pw1, D * 48, 16, kGgmlTypeBF16));
    g.add_tensor("v.patch_embd.bias",     dims1((uint64_t)D),       kGgmlTypeF32,  encode_and_append(g, pb,  1, D, kGgmlTypeF32));
    g.add_tensor("v.position_embd.weight",dims2((uint64_t)D, 2304), kGgmlTypeF32,  encode_and_append(g, pos, 2304, D, kGgmlTypeF32));

    // Create 2 distinct layer prototypes exercising F16, BF16, Q8_0, MXFP4, F32
    struct LayerOffs {
        uint64_t ln1_w, ln1_b, qkv_w, qkv_b, out_w, out_b, ln2_w, ln2_b, up_w, up_b, down_w, down_b;
        uint32_t qkv_t, out_t, up_t, down_t;
    };
    LayerOffs proto[2];
    const uint32_t p_qkv_t[2]  = {kGgmlTypeQ8_0,  kGgmlTypeMXFP4};
    const uint32_t p_out_t[2]  = {kGgmlTypeBF16,  kGgmlTypeF16};
    const uint32_t p_up_t[2]   = {kGgmlTypeMXFP4, kGgmlTypeQ8_0};
    const uint32_t p_down_t[2] = {
        (ffn_hidden % 32 == 0) ? kGgmlTypeQ8_0 : kGgmlTypeF16,
        kGgmlTypeF16
    };

    for (int p = 0; p < 2; ++p) {
        auto ln1_w = make_det_vec(D, 100 + p * 20, 0.1f);
        for (float& v : ln1_w) v += 1.0f;
        auto ln1_b = make_det_vec(D, 101 + p * 20, 0.02f);
        auto qkv_w = make_det_vec((size_t)(3 * D) * (size_t)D, 102 + p * 20, 0.02f);
        auto qkv_b = make_det_vec(3 * D, 103 + p * 20, 0.01f);
        auto out_w = make_det_vec((size_t)D * (size_t)D, 104 + p * 20, 0.02f);
        auto out_b = make_det_vec(D, 105 + p * 20, 0.01f);
        auto ln2_w = make_det_vec(D, 106 + p * 20, 0.1f);
        for (float& v : ln2_w) v += 1.0f;
        auto ln2_b = make_det_vec(D, 107 + p * 20, 0.02f);
        auto up_w  = make_det_vec((size_t)ffn_hidden * (size_t)D, 108 + p * 20, 0.02f);
        auto up_b  = make_det_vec(ffn_hidden, 109 + p * 20, 0.01f);
        auto dn_w  = make_det_vec((size_t)D * (size_t)ffn_hidden, 110 + p * 20, 0.02f);
        auto dn_b  = make_det_vec(D, 111 + p * 20, 0.01f);

        proto[p].qkv_t  = p_qkv_t[p];
        proto[p].out_t  = p_out_t[p];
        proto[p].up_t   = p_up_t[p];
        proto[p].down_t = p_down_t[p];
        proto[p].ln1_w  = encode_and_append(g, ln1_w, 1, D, kGgmlTypeF32);
        proto[p].ln1_b  = encode_and_append(g, ln1_b, 1, D, kGgmlTypeF32);
        proto[p].qkv_w  = encode_and_append(g, qkv_w, 3 * D, D, proto[p].qkv_t);
        proto[p].qkv_b  = encode_and_append(g, qkv_b, 1, 3 * D, kGgmlTypeF32);
        proto[p].out_w  = encode_and_append(g, out_w, D, D, proto[p].out_t);
        proto[p].out_b  = encode_and_append(g, out_b, 1, D, kGgmlTypeF32);
        proto[p].ln2_w  = encode_and_append(g, ln2_w, 1, D, kGgmlTypeF32);
        proto[p].ln2_b  = encode_and_append(g, ln2_b, 1, D, kGgmlTypeF32);
        proto[p].up_w   = encode_and_append(g, up_w, ffn_hidden, D, proto[p].up_t);
        proto[p].up_b   = encode_and_append(g, up_b, 1, ffn_hidden, kGgmlTypeF32);
        proto[p].down_w = encode_and_append(g, dn_w, D, ffn_hidden, proto[p].down_t);
        proto[p].down_b = encode_and_append(g, dn_b, 1, D, kGgmlTypeF32);
    }

    for (int l = 0; l < 27; ++l) {
        const LayerOffs& P = proto[l & 1];
        const std::string pre = "v.blk." + std::to_string(l) + ".";
        g.add_tensor(pre + "ln1.weight",      dims1(D),                 kGgmlTypeF32, P.ln1_w);
        g.add_tensor(pre + "ln1.bias",        dims1(D),                 kGgmlTypeF32, P.ln1_b);
        g.add_tensor(pre + "attn_qkv.weight", dims2(D, 3 * D),          P.qkv_t,      P.qkv_w);
        g.add_tensor(pre + "attn_qkv.bias",   dims1(3 * D),             kGgmlTypeF32, P.qkv_b);
        g.add_tensor(pre + "attn_out.weight", dims2(D, D),              P.out_t,      P.out_w);
        g.add_tensor(pre + "attn_out.bias",   dims1(D),                 kGgmlTypeF32, P.out_b);
        g.add_tensor(pre + "ln2.weight",      dims1(D),                 kGgmlTypeF32, P.ln2_w);
        g.add_tensor(pre + "ln2.bias",        dims1(D),                 kGgmlTypeF32, P.ln2_b);
        g.add_tensor(pre + "ffn_up.weight",   dims2(D, ffn_hidden),     P.up_t,       P.up_w);
        g.add_tensor(pre + "ffn_up.bias",     dims1(ffn_hidden),        kGgmlTypeF32, P.up_b);
        g.add_tensor(pre + "ffn_down.weight", dims2(ffn_hidden, D),     P.down_t,     P.down_w);
        g.add_tensor(pre + "ffn_down.bias",   dims1(D),                 kGgmlTypeF32, P.down_b);
    }

    auto pln_w = make_det_vec(D, 300, 0.1f);
    for (float& v : pln_w) v += 1.0f;
    auto pln_b = make_det_vec(D, 301, 0.02f);
    auto mm0_w = make_det_vec((size_t)4608u * 4608u, 302, 0.015f);
    auto mm0_b = make_det_vec(4608, 303, 0.01f);
    auto mm2_w = make_det_vec((size_t)out_dim * 4608u, 304, 0.015f);
    auto mm2_b = make_det_vec(out_dim, 305, 0.01f);

    g.add_tensor("v.post_ln.weight", dims1(D),              kGgmlTypeF32,   encode_and_append(g, pln_w, 1, D, kGgmlTypeF32));
    g.add_tensor("v.post_ln.bias",   dims1(D),              kGgmlTypeF32,   encode_and_append(g, pln_b, 1, D, kGgmlTypeF32));
    g.add_tensor("mm.0.weight",      dims2(4608, 4608),     kGgmlTypeMXFP4, encode_and_append(g, mm0_w, 4608, 4608, kGgmlTypeMXFP4));
    g.add_tensor("mm.0.bias",        dims1(4608),           kGgmlTypeF32,   encode_and_append(g, mm0_b, 1, 4608, kGgmlTypeF32));
    g.add_tensor("mm.2.weight",      dims2(4608, out_dim),  kGgmlTypeQ8_0,  encode_and_append(g, mm2_w, out_dim, 4608, kGgmlTypeQ8_0));
    if (!omit_last_tensor) {
        g.add_tensor("mm.2.bias",    dims1(out_dim),        kGgmlTypeF32,   encode_and_append(g, mm2_b, 1, out_dim, kGgmlTypeF32));
    }

    CHECK(g.write_file(path), "failed to write synthetic GGUF %s", path.c_str());
    return path;
}

// Independent brute-force FP64/FP32 reference ViT forward for verifying encode_vit_cpu_fp32
static std::vector<float> brute_force_vit_ref(const MmprojModel& m, const PackedImageBatch& b) {
    const int D = m.meta.hidden;
    const int H = m.meta.heads;
    const int Dh = m.meta.head_dim;
    const int F = m.meta.ffn_hidden;
    const int T = b.total_raw;

    auto dq = [&](const MmprojTensorInfo& ti) -> std::vector<float> {
        std::vector<float> out;
        std::string err;
        CHECK(MmprojModel::read_tensor_f32_pread(m.fd, ti, out, err), "ref pread failed: %s", err.c_str());
        return out;
    };
    auto matmul_add = [](const std::vector<float>& X, const std::vector<float>& W,
                         const std::vector<float>& bias, int M, int N, int K) {
        std::vector<float> Y((size_t)M * (size_t)N, 0.0f);
        for (int i = 0; i < M; ++i) {
            for (int n = 0; n < N; ++n) {
                double acc = (double)bias[(size_t)n];
                for (int k = 0; k < K; ++k) {
                    acc += (double)X[(size_t)i * (size_t)K + (size_t)k] *
                           (double)W[(size_t)n * (size_t)K + (size_t)k];
                }
                Y[(size_t)i * (size_t)N + (size_t)n] = (float)acc;
            }
        }
        return Y;
    };
    auto ln = [&](const std::vector<float>& X, const std::vector<float>& w, const std::vector<float>& bb, int rows) {
        std::vector<float> Y((size_t)rows * (size_t)D);
        for (int r = 0; r < rows; ++r) {
            double mu = 0.0;
            for (int j = 0; j < D; ++j) mu += (double)X[(size_t)r * D + j];
            mu /= (double)D;
            double var = 0.0;
            for (int j = 0; j < D; ++j) {
                double d = (double)X[(size_t)r * D + j] - mu;
                var += d * d;
            }
            double inv = 1.0 / std::sqrt(var / (double)D + (double)m.meta.ln_eps);
            for (int j = 0; j < D; ++j) {
                Y[(size_t)r * D + j] = (float)(((double)X[(size_t)r * D + j] - mu) * inv * (double)w[j] + (double)bb[j]);
            }
        }
        return Y;
    };

    std::vector<float> x = matmul_add(b.patches_chw, m.patch_w_still, m.patch_b, T, D, 768);
    // Pos embed
    for (size_t im = 0; im + 1 < b.cu_seqlens.size(); ++im) {
        const int s0 = b.cu_seqlens[im], s1 = b.cu_seqlens[im + 1];
        const int hg = b.img_h_grid[im], wg = b.img_w_grid[im];
        for (int s = s0; s < s1; ++s) {
            const double fy = (hg > 1) ? ((double)b.grid_h[(size_t)s] * 47.0 / (double)(hg - 1)) : 0.0;
            const double fx = (wg > 1) ? ((double)b.grid_w[(size_t)s] * 47.0 / (double)(wg - 1)) : 0.0;
            const int y0 = (int)std::floor(fy), y1 = std::min(47, y0 + 1);
            const int x0 = (int)std::floor(fx), x1 = std::min(47, x0 + 1);
            const double dy = fy - y0, dx = fx - x0;
            for (int d = 0; d < D; ++d) {
                const double pe = (1.0 - dy) * (1.0 - dx) * m.pos_embd[(size_t)(y0 * 48 + x0) * D + d] +
                                  (1.0 - dy) * dx         * m.pos_embd[(size_t)(y0 * 48 + x1) * D + d] +
                                  dy         * (1.0 - dx) * m.pos_embd[(size_t)(y1 * 48 + x0) * D + d] +
                                  dy         * dx         * m.pos_embd[(size_t)(y1 * 48 + x1) * D + d];
                x[(size_t)s * D + d] += (float)pe;
            }
        }
    }

    // 27 layers
    for (int l = 0; l < 27; ++l) {
        const auto& L = m.layers[(size_t)l];
        auto n1 = ln(x, dq(L.ln1_w), dq(L.ln1_b), T);
        auto qkv = matmul_add(n1, dq(L.qkv_w), dq(L.qkv_b), T, 3 * D, D);
        for (int s = 0; s < T; ++s) {
            for (int h = 0; h < H; ++h) {
                for (int qk = 0; qk < 2; ++qk) {
                    float* v = qkv.data() + (size_t)s * (3 * D) + (size_t)(qk * D + h * Dh);
                    for (int j = 0; j < 36; ++j) {
                        const int k = j % 18;
                        const double ang = (double)(j < 18 ? b.grid_h[(size_t)s] : b.grid_w[(size_t)s]) *
                                           std::pow(10000.0, -2.0 * (double)k / 36.0);
                        const double c = std::cos(ang), sn = std::sin(ang);
                        const double v0 = v[j], v1 = v[j + 36];
                        v[j]      = (float)(v0 * c - v1 * sn);
                        v[j + 36] = (float)(v1 * c + v0 * sn);
                    }
                }
            }
        }
        std::vector<float> ctx((size_t)T * D, 0.0f);
        const double sc = 1.0 / std::sqrt((double)Dh);
        for (size_t im = 0; im + 1 < b.cu_seqlens.size(); ++im) {
            const int s0 = b.cu_seqlens[im], s1 = b.cu_seqlens[im + 1], seq = s1 - s0;
            for (int h = 0; h < H; ++h) {
                for (int i = 0; i < seq; ++i) {
                    std::vector<double> w((size_t)seq);
                    double mx = -1e300;
                    for (int j = 0; j < seq; ++j) {
                        double dot = 0.0;
                        for (int d = 0; d < Dh; ++d) {
                            dot += (double)qkv[(size_t)(s0 + i) * (3 * D) + h * Dh + d] *
                                   (double)qkv[(size_t)(s0 + j) * (3 * D) + D + h * Dh + d];
                        }
                        w[(size_t)j] = dot * sc;
                        mx = std::max(mx, w[(size_t)j]);
                    }
                    double sum = 0.0;
                    for (int j = 0; j < seq; ++j) { w[(size_t)j] = std::exp(w[(size_t)j] - mx); sum += w[(size_t)j]; }
                    for (int d = 0; d < Dh; ++d) {
                        double acc = 0.0;
                        for (int j = 0; j < seq; ++j) {
                            acc += (w[(size_t)j] / sum) * (double)qkv[(size_t)(s0 + j) * (3 * D) + 2 * D + h * Dh + d];
                        }
                        ctx[(size_t)(s0 + i) * D + h * Dh + d] = (float)acc;
                    }
                }
            }
        }
        auto ao = matmul_add(ctx, dq(L.out_w), dq(L.out_b), T, D, D);
        for (size_t i = 0; i < x.size(); ++i) x[i] += ao[i];
        auto n2 = ln(x, dq(L.ln2_w), dq(L.ln2_b), T);
        auto up = matmul_add(n2, dq(L.up_w), dq(L.up_b), T, F, D);
        for (float& v : up) {
            double xd = (double)v;
            v = (float)(0.5 * xd * (1.0 + std::tanh(0.7978845608028654 * xd * (1.0 + 0.044715 * xd * xd))));
        }
        auto dn = matmul_add(up, dq(L.down_w), dq(L.down_b), T, D, F);
        for (size_t i = 0; i < x.size(); ++i) x[i] += dn[i];
    }

    auto pn = ln(x, m.post_ln_w, m.post_ln_b, T);
    auto m0 = matmul_add(pn, dq(m.merger.mm0_w), dq(m.merger.mm0_b), b.total_llm, 4608, 4608);
    for (float& v : m0) {
        double xd = (double)v;
        v = (float)(0.5 * xd * std::erfc(-xd * 0.7071067811865475244));
    }
    return matmul_add(m0, dq(m.merger.mm2_w), dq(m.merger.mm2_b), b.total_llm, m.meta.out_dim, 4608);
}

static void test_synth_gguf_and_vit_cpu() {
    const std::string p_canon = "/tmp/host_unit_v035_canon_4304.gguf";
    const std::string p_pad   = "/tmp/host_unit_v035_pad_4352.gguf";
    const std::string p_ds    = "/tmp/host_unit_v035_deepstack.gguf";
    const std::string p_miss  = "/tmp/host_unit_v035_missing.gguf";

    build_synth_mmproj(p_canon, 4304, 2048, false, false, false);
    build_synth_mmproj(p_pad,   4352, 2560, false, true,  false);
    build_synth_mmproj(p_ds,    4304, 2048, true,  false, false);
    build_synth_mmproj(p_miss,  4304, 2048, false, false, true);

    std::string err;

    // Negative rejections
    {
        MmprojModel bad;
        CHECK(!bad.load(p_ds, 2048, false, err), "DeepStack=true GGUF should have been rejected");
        CHECK(!bad.load(p_canon, 2560, false, err), "out_dim mismatch should have been rejected");
        CHECK(!bad.load(p_miss, 2048, false, err), "333-tensor missing GGUF should have been rejected");
    }

    // Padded 4352 + QFN out_dim=2560 + 4D dims (paulccg style)
    {
        MmprojModel m_pad;
        CHECK(m_pad.load(p_pad, 2560, false, err), "padded 4352 QFN load failed: %s", err.c_str());
        CHECK(m_pad.meta.ffn_hidden == 4352 && m_pad.meta.out_dim == 2560,
              "padded meta mismatch: ffn=%d out=%d", m_pad.meta.ffn_hidden, m_pad.meta.out_dim);
        CHECK(m_pad.mmap_base == nullptr && m_pad.fd >= 0, "map_file=false should leave mmap_base==nullptr");
    }

    // Canonical 4304 + 2048: both map_file=true and map_file=false
    MmprojModel m_map, m_pread;
    CHECK(m_map.load(p_canon, 2048, true, err), "canon map_file=true load failed: %s", err.c_str());
    CHECK(m_pread.load(p_canon, 2048, false, err), "canon map_file=false load failed: %s", err.c_str());
    CHECK(m_map.mmap_base != nullptr && m_pread.mmap_base == nullptr, "mmap_base state mismatch");
    CHECK(m_map.meta.ffn_hidden == 4304 && m_map.meta.out_dim == 2048, "canon meta mismatch");
    CHECK(m_map.patch_w_still == m_pread.patch_w_still, "folded patch_w_still mismatch");

    // Verify 4 KiB alignment on all 27 block spans + merger span
    for (int l = 0; l < 27; ++l) {
        const MmprojBlockSpan& sp = m_map.layers[(size_t)l].disk_span;
        CHECK(sp.blk == l, "layer %d span blk=%d", l, sp.blk);
        CHECK((sp.aligned_off & 4095ull) == 0 && (sp.aligned_len & 4095ull) == 0,
              "layer %d span not 4KiB aligned", l);
        CHECK(sp.aligned_off <= sp.min_off && sp.aligned_off + sp.aligned_len >= sp.max_end,
              "layer %d span does not cover [min_off, max_end)", l);
    }
    {
        const MmprojBlockSpan& sp = m_map.merger.disk_span;
        CHECK(sp.blk == -2 && (sp.aligned_off & 4095ull) == 0 && (sp.aligned_len & 4095ull) == 0 &&
              sp.aligned_off <= sp.min_off && sp.aligned_off + sp.aligned_len >= sp.max_end,
              "merger disk_span invalid");
    }

    // Verify ensure_mapped transitions pread-only model cleanly
    CHECK(m_pread.ensure_mapped(err) && m_pread.mmap_base != nullptr, "ensure_mapped failed: %s", err.c_str());
    // Re-load m_pread unmapped so we actually test pread path in encode_vit_cpu_fp32!
    CHECK(m_pread.load(p_canon, 2048, false, err) && m_pread.mmap_base == nullptr, "reload unmapped failed");

    // 2-image heterogeneous cu_seqlens batch: img0 (32x32 -> 4 raw / 1 llm), img1 (32x64 -> 8 raw / 2 llm)
    DecodedImage d0, d1;
    d0.h = 32; d0.w = 32; d0.rgb.resize(32 * 32 * 3);
    d1.h = 32; d1.w = 64; d1.rgb.resize(32 * 64 * 3);
    for (size_t i = 0; i < d0.rgb.size(); ++i) d0.rgb[i] = (uint8_t)((i * 29 + 7) & 0xFFu);
    for (size_t i = 0; i < d1.rgb.size(); ++i) d1.rgb[i] = (uint8_t)((i * 53 + 19) & 0xFFu);

    PreprocImage pp0, pp1;
    CHECK(preprocess_image(d0, m_map.meta, 1024, 1000000, pp0, err), "pp0 failed");
    CHECK(preprocess_image(d1, m_map.meta, 1024, 1000000, pp1, err), "pp1 failed");
    const PackedImageBatch batch = pack_image_batch({pp0, pp1});
    CHECK(batch.total_raw == 12 && batch.total_llm == 3 &&
          batch.cu_seqlens.size() == 3 && batch.cu_seqlens[0] == 0 &&
          batch.cu_seqlens[1] == 4 && batch.cu_seqlens[2] == 12,
          "pack_image_batch geometry mismatch");

    std::vector<float> emb_map, emb_pread, emb_img0_solo, emb_img1_solo;
    CHECK(encode_vit_cpu_fp32(m_map, batch, emb_map, err), "encode_vit_cpu_fp32(mmap) failed: %s", err.c_str());
    CHECK(encode_vit_cpu_fp32(m_pread, batch, emb_pread, err), "encode_vit_cpu_fp32(pread) failed: %s", err.c_str());
    CHECK(emb_map.size() == (size_t)(3 * 2048) && emb_map == emb_pread,
          "mmap vs pread encode_vit_cpu_fp32 not bit-identical");

    // Verify cu_seqlens isolation: solo encodes match batched slices
    CHECK(encode_vit_cpu_fp32(m_map, pack_image_batch({pp0}), emb_img0_solo, err), "solo0 failed");
    CHECK(encode_vit_cpu_fp32(m_map, pack_image_batch({pp1}), emb_img1_solo, err), "solo1 failed");
    float iso_max = 0.0f;
    for (size_t i = 0; i < 2048; ++i) {
        iso_max = std::max(iso_max, std::fabs(emb_map[i] - emb_img0_solo[i]));
    }
    for (size_t i = 0; i < 2 * 2048; ++i) {
        iso_max = std::max(iso_max, std::fabs(emb_map[2048 + i] - emb_img1_solo[i]));
    }
    CHECK(iso_max < 1e-5f, "cu_seqlens cross-image leakage detected: max_diff=%g", iso_max);

    // Compare against independent brute-force FP64-accumulated reference
    const std::vector<float> ref = brute_force_vit_ref(m_map, batch);
    double dot = 0.0, na = 0.0, nb = 0.0;
    float max_abs = 0.0f;
    for (size_t i = 0; i < emb_map.size(); ++i) {
        const float a = emb_map[i], r = ref[i];
        max_abs = std::max(max_abs, std::fabs(a - r));
        dot += (double)a * (double)r;
        na += (double)a * (double)a;
        nb += (double)r * (double)r;
    }
    const double cos_sim = dot / std::sqrt(na * nb);
    CHECK(max_abs < 1e-4f && cos_sim > 0.999999,
          "encode_vit_cpu_fp32 vs brute-force ref failed: max_abs=%g cos=%.9f", max_abs, cos_sim);

    // Cleanup temp files
    m_map.close();
    m_pread.close();
    ::unlink(p_canon.c_str());
    ::unlink(p_pad.c_str());
    ::unlink(p_ds.c_str());
    ::unlink(p_miss.c_str());

    std::printf("PASS: test_synth_gguf_and_vit_cpu (iso=%.2e ref_max_abs=%.2e cos=%.9f)\n",
                iso_max, max_abs, cos_sim);
}

// ---------------------------------------------------------------------------
// 8. base64_decode + BMP/PNG in-memory & file decode + hash_image_128 collision immunity
// ---------------------------------------------------------------------------
static std::string base64_encode_ref(const uint8_t* data, size_t len) {
    static constexpr char kEnc[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string out;
    out.reserve(((len + 2) / 3) * 4);
    for (size_t i = 0; i < len; i += 3) {
        const uint32_t b0 = data[i];
        const uint32_t b1 = (i + 1 < len) ? data[i + 1] : 0;
        const uint32_t b2 = (i + 2 < len) ? data[i + 2] : 0;
        const uint32_t v = (b0 << 16) | (b1 << 8) | b2;
        out.push_back(kEnc[(v >> 18) & 63]);
        out.push_back(kEnc[(v >> 12) & 63]);
        out.push_back((i + 1 < len) ? kEnc[(v >> 6) & 63] : '=');
        out.push_back((i + 2 < len) ? kEnc[v & 63] : '=');
    }
    return out;
}

static std::vector<uint8_t> make_bmp24(int w, int h, const std::vector<uint8_t>& rgb) {
    const int stride = (w * 3 + 3) & ~3;
    const uint32_t img_bytes = (uint32_t)(stride * h);
    const uint32_t file_size = 54u + img_bytes;
    std::vector<uint8_t> bmp(file_size, 0);
    auto put16 = [&](size_t o, uint16_t v) { bmp[o] = (uint8_t)(v & 0xFF); bmp[o + 1] = (uint8_t)(v >> 8); };
    auto put32 = [&](size_t o, uint32_t v) {
        bmp[o] = (uint8_t)(v & 0xFF); bmp[o + 1] = (uint8_t)((v >> 8) & 0xFF);
        bmp[o + 2] = (uint8_t)((v >> 16) & 0xFF); bmp[o + 3] = (uint8_t)((v >> 24) & 0xFF);
    };
    bmp[0] = 'B'; bmp[1] = 'M';
    put32(2, file_size);
    put32(10, 54);
    put32(14, 40);
    put32(18, (uint32_t)w);
    put32(22, (uint32_t)h); // bottom-up
    put16(26, 1);
    put16(28, 24);
    put32(34, img_bytes);
    for (int y = 0; y < h; ++y) {
        const int dst_row = h - 1 - y;
        for (int x = 0; x < w; ++x) {
            const size_t si = ((size_t)y * (size_t)w + (size_t)x) * 3u;
            const size_t di = 54u + (size_t)dst_row * (size_t)stride + (size_t)x * 3u;
            bmp[di + 0] = rgb[si + 2]; // B
            bmp[di + 1] = rgb[si + 1]; // G
            bmp[di + 2] = rgb[si + 0]; // R
        }
    }
    return bmp;
}

static uint32_t crc32_png(const uint8_t* p, size_t n) {
    uint32_t c = 0xFFFFFFFFu;
    for (size_t i = 0; i < n; ++i) {
        c ^= p[i];
        for (int b = 0; b < 8; ++b) c = (c & 1u) ? (0xEDB88320u ^ (c >> 1)) : (c >> 1);
    }
    return c ^ 0xFFFFFFFFu;
}

static std::vector<uint8_t> make_png24(int w, int h, const std::vector<uint8_t>& rgb) {
    auto put_be32 = [](std::vector<uint8_t>& v, uint32_t x) {
        v.push_back((uint8_t)(x >> 24)); v.push_back((uint8_t)(x >> 16));
        v.push_back((uint8_t)(x >> 8));  v.push_back((uint8_t)(x));
    };
    auto add_chunk = [&](std::vector<uint8_t>& png, const char tag[4], const std::vector<uint8_t>& body) {
        put_be32(png, (uint32_t)body.size());
        const size_t start = png.size();
        png.insert(png.end(), tag, tag + 4);
        png.insert(png.end(), body.begin(), body.end());
        put_be32(png, crc32_png(png.data() + start, png.size() - start));
    };

    std::vector<uint8_t> png = {137, 80, 78, 71, 13, 10, 26, 10};
    std::vector<uint8_t> ihdr;
    put_be32(ihdr, (uint32_t)w);
    put_be32(ihdr, (uint32_t)h);
    ihdr.push_back(8); // bit depth
    ihdr.push_back(2); // RGB
    ihdr.push_back(0); ihdr.push_back(0); ihdr.push_back(0);
    add_chunk(png, "IHDR", ihdr);

    // Raw scanlines (filter byte 0 + RGB)
    std::vector<uint8_t> raw;
    raw.reserve((size_t)h * (size_t)(1 + w * 3));
    for (int y = 0; y < h; ++y) {
        raw.push_back(0);
        raw.insert(raw.end(), rgb.begin() + (size_t)y * w * 3, rgb.begin() + (size_t)(y + 1) * w * 3);
    }
    // Minimal zlib stored-block wrapper (len < 65535)
    std::vector<uint8_t> zlib;
    zlib.push_back(0x78); zlib.push_back(0x01);
    zlib.push_back(0x01); // BFINAL=1, BTYPE=00 (stored)
    const uint16_t len = (uint16_t)raw.size();
    const uint16_t nlen = (uint16_t)(~len);
    zlib.push_back((uint8_t)(len & 0xFF));  zlib.push_back((uint8_t)(len >> 8));
    zlib.push_back((uint8_t)(nlen & 0xFF)); zlib.push_back((uint8_t)(nlen >> 8));
    zlib.insert(zlib.end(), raw.begin(), raw.end());
    uint32_t s1 = 1, s2 = 0;
    for (uint8_t b : raw) { s1 = (s1 + b) % 65521u; s2 = (s2 + s1) % 65521u; }
    put_be32(zlib, (s2 << 16) | s1);
    add_chunk(png, "IDAT", zlib);
    add_chunk(png, "IEND", {});
    return png;
}

static void test_base64_image_decode_and_hash() {
    std::vector<uint8_t> dec;
    std::string err;

    // Basic base64 + whitespace + newlines
    CHECK(base64_decode("SGVs\r\nbG8s\n IFdv\tcmxkIQ==", dec, err), "base64 valid failed: %s", err.c_str());
    CHECK(std::string(dec.begin(), dec.end()) == "Hello, World!", "base64 payload mismatch");
    CHECK(base64_decode("   \n\t ", dec, err) && dec.empty(), "base64 empty/ws failed");

    // Strict invalid-char & bad padding rejections
    CHECK(!base64_decode("SGVsbG8!", dec, err), "invalid char '!' should fail");
    CHECK(!base64_decode("A", dec, err), "len mod 4 == 1 should fail");
    CHECK(!base64_decode("=AAA", dec, err), "leading '=' should fail");
    CHECK(!base64_decode("AA=A", dec, err), "data after '=' should fail");
    CHECK(!base64_decode("AA==AA==", dec, err), "data after '==' should fail");

    // Synthesize 8x6 RGB image -> BMP & PNG -> base64 -> decode -> stbi round-trip
    const int W = 8, H = 6;
    std::vector<uint8_t> rgb((size_t)W * (size_t)H * 3u);
    for (size_t i = 0; i < rgb.size(); ++i) rgb[i] = (uint8_t)((i * 41 + 9) & 0xFFu);

    // BMP via base64 + memory + file
    {
        const auto bmp = make_bmp24(W, H, rgb);
        const std::string b64 = base64_encode_ref(bmp.data(), bmp.size());
        std::vector<uint8_t> raw;
        CHECK(base64_decode(b64, raw, err) && raw == bmp, "BMP base64 round-trip failed");
        DecodedImage img;
        CHECK(load_image_memory(raw.data(), raw.size(), img, err), "BMP memory decode failed: %s", err.c_str());
        CHECK(img.w == W && img.h == H && img.rgb == rgb, "BMP RGB pixel mismatch");

        const std::string p_bmp = "/tmp/host_unit_v035_test.bmp";
        std::FILE* f = std::fopen(p_bmp.c_str(), "wb");
        CHECK(f && std::fwrite(bmp.data(), 1, bmp.size(), f) == bmp.size(), "write temp BMP failed");
        if (f) std::fclose(f);
        DecodedImage img_f;
        CHECK(load_image_file(p_bmp, img_f, err) && img_f.rgb == rgb, "BMP file decode failed: %s", err.c_str());
        ::unlink(p_bmp.c_str());
    }

    // PNG via data URI -> strip -> base64 -> memory decode
    {
        const auto png = make_png24(W, H, rgb);
        const std::string uri = "data:image/png;base64," + base64_encode_ref(png.data(), png.size());
        std::string mime;
        const std::string payload = strip_data_uri_prefix(uri, &mime);
        CHECK(mime == "image/png", "data URI mime expected image/png, got %s", mime.c_str());
        std::vector<uint8_t> raw;
        CHECK(base64_decode(payload, raw, err) && raw == png, "PNG base64 round-trip failed");
        DecodedImage img;
        CHECK(load_image_memory(raw.data(), raw.size(), img, err), "PNG memory decode failed: %s", err.c_str());
        CHECK(img.w == W && img.h == H && img.rgb == rgb, "PNG RGB pixel mismatch");
    }

    // hash_image_128 collision immunity on two same-size distinct images (1-bit diff!) & shape diff
    {
        std::vector<uint8_t> a(64 * 64 * 3, 120);
        std::vector<uint8_t> b = a;
        b[64 * 32 * 3 + 1] ^= 1u; // flip 1 LSB of 1 pixel

        uint64_t a_lo = 0, a_hi = 0, a2_lo = 0, a2_hi = 0, b_lo = 0, b_hi = 0, c_lo = 0, c_hi = 0;
        hash_image_128(a.data(), a.size(), 2, 2, a_lo, a_hi);
        hash_image_128(a.data(), a.size(), 2, 2, a2_lo, a2_hi);
        hash_image_128(b.data(), b.size(), 2, 2, b_lo, b_hi);
        hash_image_128(a.data(), a.size(), 1, 4, c_lo, c_hi);

        CHECK(a_lo == a2_lo && a_hi == a2_hi, "hash_image_128 not deterministic");
        CHECK(a_lo != b_lo || a_hi != b_hi, "hash_image_128 collided on 1-bit distinct same-size images");
        CHECK(a_lo != c_lo || a_hi != c_hi, "hash_image_128 collided on distinct (h_m, w_m)");
    }

    std::printf("PASS: test_base64_image_decode_and_hash\n");
}

int main() {
    test_smart_resize();
    test_resize_bicubic();
    test_preproc_2x2_merge_and_planar();
    test_pos_embed_bilinear();
    test_vit_2d_rope();
    test_dual_gelu();
    test_mxfp4_exact_dequant();
    test_quant_tensor_dequant_types();
    test_synth_gguf_and_vit_cpu();
    test_base64_image_decode_and_hash();

    if (g_fails != 0) {
        std::fprintf(stderr, "FAILED: %d check(s) failed\n", g_fails);
        return 1;
    }
    std::printf("ALL v0.3.5 vision preproc/loader/cpu-vit tests PASSED (0 failures)\n");
    return 0;
}
