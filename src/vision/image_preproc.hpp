// src/vision/image_preproc.hpp — Image decode, smart_resize, Catmull-Rom bicubic antialias,
// 128-bit content hashing, and Qwen4 / QFN pre-ViT 2x2 spatial-merge patch packing (v0.3.5).
#pragma once

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

#include "vision/vis_types.hpp"

#if !defined(__HIP_DEVICE_COMPILE__)
#  if defined(__GNUC__) || defined(__clang__)
#    pragma GCC diagnostic push
#    pragma GCC diagnostic ignored "-Wunused-function"
#    pragma GCC diagnostic ignored "-Wunused-but-set-variable"
#    pragma GCC diagnostic ignored "-Wmissing-field-initializers"
#    pragma GCC diagnostic ignored "-Wsign-compare"
#    pragma GCC diagnostic ignored "-Wtype-limits"
#    pragma GCC diagnostic ignored "-Wimplicit-fallthrough"
#    pragma GCC diagnostic ignored "-Wunused-parameter"
#    pragma GCC diagnostic ignored "-Wcast-qual"
#  endif
#  ifndef STB_IMAGE_STATIC
#    define STB_IMAGE_STATIC
#  endif
#  ifndef STB_IMAGE_IMPLEMENTATION
#    define STB_IMAGE_IMPLEMENTATION
#  endif
#  include "vision/stb_image.h"
#  if defined(__GNUC__) || defined(__clang__)
#    pragma GCC diagnostic pop
#  endif
#endif

namespace gx {
namespace vis {

// Optional helper for OpenAI data-URI payloads ("data:image/png;base64,....").
// Returns the raw base64 payload (or the original string if no "data:...;base64," prefix is present).
inline std::string strip_data_uri_prefix(const std::string& s, std::string* out_mime = nullptr) {
    if (s.rfind("data:", 0) == 0) {
        const size_t comma = s.find(',');
        if (comma != std::string::npos) {
            const std::string header = s.substr(5, comma - 5);
            const size_t semi = header.find(';');
            if (out_mime) {
                *out_mime = (semi == std::string::npos) ? header : header.substr(0, semi);
            }
            return s.substr(comma + 1);
        }
    }
    return s;
}

// Strict RFC 4648 base64 decoder: ignores ASCII whitespace/newlines, rejects any invalid character
// or malformed padding.
inline bool base64_decode(const std::string& b64, std::vector<uint8_t>& out, std::string& err) {
    out.clear();
    static constexpr int8_t kDec[256] = {
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,62,-1,-1,-1,63,
        52,53,54,55,56,57,58,59,60,61,-1,-1,-1,-1,-1,-1,
        -1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9,10,11,12,13,14,
        15,16,17,18,19,20,21,22,23,24,25,-1,-1,-1,-1,-1,
        -1,26,27,28,29,30,31,32,33,34,35,36,37,38,39,40,
        41,42,43,44,45,46,47,48,49,50,51,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
    };

    out.reserve((b64.size() / 4) * 3 + 3);
    uint32_t q[4] = {0, 0, 0, 0};
    int qi = 0;
    int pad = 0;
    bool seen_pad = false;

    for (size_t i = 0; i < b64.size(); ++i) {
        const unsigned char ch = static_cast<unsigned char>(b64[i]);
        if (ch == ' ' || ch == '\t' || ch == '\r' || ch == '\n') continue;
        if (ch == '=') {
            if (qi < 2) {
                err = "base64_decode: unexpected '=' padding at quartet offset " + std::to_string(qi);
                out.clear();
                return false;
            }
            seen_pad = true;
            q[qi++] = 0;
            ++pad;
            if (qi == 4) {
                const uint32_t v = (q[0] << 18) | (q[1] << 12) | (q[2] << 6) | q[3];
                out.push_back(static_cast<uint8_t>((v >> 16) & 0xFFu));
                if (pad == 1) {
                    out.push_back(static_cast<uint8_t>((v >> 8) & 0xFFu));
                }
                qi = 0;
                pad = 0;
            }
            continue;
        }
        if (seen_pad) {
            err = "base64_decode: non-whitespace character after '=' padding";
            out.clear();
            return false;
        }
        const int8_t val = kDec[ch];
        if (val < 0) {
            err = "base64_decode: invalid character at byte offset " + std::to_string(i);
            out.clear();
            return false;
        }
        q[qi++] = static_cast<uint32_t>(val);
        if (qi == 4) {
            const uint32_t v = (q[0] << 18) | (q[1] << 12) | (q[2] << 6) | q[3];
            out.push_back(static_cast<uint8_t>((v >> 16) & 0xFFu));
            out.push_back(static_cast<uint8_t>((v >> 8) & 0xFFu));
            out.push_back(static_cast<uint8_t>(v & 0xFFu));
            qi = 0;
        }
    }

    if (qi == 1) {
        err = "base64_decode: truncated trailing single base64 character";
        out.clear();
        return false;
    }
    if (seen_pad && qi != 0) {
        err = "base64_decode: incomplete padded trailing quartet";
        out.clear();
        return false;
    }
    if (qi == 2) {
        const uint32_t v = (q[0] << 18) | (q[1] << 12);
        out.push_back(static_cast<uint8_t>((v >> 16) & 0xFFu));
    } else if (qi == 3) {
        const uint32_t v = (q[0] << 18) | (q[1] << 12) | (q[2] << 6);
        out.push_back(static_cast<uint8_t>((v >> 16) & 0xFFu));
        out.push_back(static_cast<uint8_t>((v >> 8) & 0xFFu));
    }
    return true;
}

inline bool load_image_file(const std::string& path, DecodedImage& out, std::string& err) {
#if defined(__HIP_DEVICE_COMPILE__)
    (void)path; (void)out;
    err = "load_image_file unavailable on device";
    return false;
#else
    int w = 0, h = 0, comp = 0;
    unsigned char* pix = stbi_load(path.c_str(), &w, &h, &comp, 3);
    if (!pix || w <= 0 || h <= 0) {
        if (pix) stbi_image_free(pix);
        const char* why = stbi_failure_reason();
        err = "load_image_file failed for " + path + ": " + (why ? why : "unknown error");
        return false;
    }
    const size_t nbytes = (size_t)w * (size_t)h * 3u;
    out.w = w;
    out.h = h;
    out.rgb.assign(pix, pix + nbytes);
    stbi_image_free(pix);
    return true;
#endif
}

inline bool load_image_memory(const uint8_t* data, size_t len, DecodedImage& out, std::string& err) {
#if defined(__HIP_DEVICE_COMPILE__)
    (void)data; (void)len; (void)out;
    err = "load_image_memory unavailable on device";
    return false;
#else
    if (!data || len == 0 || len > (size_t)INT_MAX) {
        err = "load_image_memory: empty or oversized image buffer";
        return false;
    }
    int w = 0, h = 0, comp = 0;
    unsigned char* pix = stbi_load_from_memory(data, (int)len, &w, &h, &comp, 3);
    if (!pix || w <= 0 || h <= 0) {
        if (pix) stbi_image_free(pix);
        const char* why = stbi_failure_reason();
        err = std::string("load_image_memory failed: ") + (why ? why : "unknown error");
        return false;
    }
    const size_t nbytes = (size_t)w * (size_t)h * 3u;
    out.w = w;
    out.h = h;
    out.rgb.assign(pix, pix + nbytes);
    stbi_image_free(pix);
    return true;
#endif
}

// Exact Qwen3-VL / Qwen4 smart_resize (factor = 32 = patch 16 * merge 2).
// Uses std::nearbyint (round-half-to-even in double precision) to match Python round() and
// llama.cpp mtmd-image.cpp:948-960 identically at .5 ties.
inline void smart_resize(int H, int W, int64_t min_pixels, int64_t max_pixels,
                         int& h_bar, int& w_bar) {
    constexpr int kFactor = 32;
    const double h = static_cast<double>(H > 0 ? H : 1);
    const double w = static_cast<double>(W > 0 ? W : 1);

    int64_t hb = static_cast<int64_t>(std::nearbyint(h / static_cast<double>(kFactor))) * kFactor;
    int64_t wb = static_cast<int64_t>(std::nearbyint(w / static_cast<double>(kFactor))) * kFactor;

    if (max_pixels > 0 && hb * wb > max_pixels) {
        const double beta = std::sqrt((h * w) / static_cast<double>(max_pixels));
        hb = static_cast<int64_t>(std::floor(h / beta / static_cast<double>(kFactor))) * kFactor;
        wb = static_cast<int64_t>(std::floor(w / beta / static_cast<double>(kFactor))) * kFactor;
    } else if (min_pixels > 0 && hb * wb < min_pixels) {
        const double beta = std::sqrt(static_cast<double>(min_pixels) / (h * w));
        hb = static_cast<int64_t>(std::ceil(h * beta / static_cast<double>(kFactor))) * kFactor;
        wb = static_cast<int64_t>(std::ceil(w * beta / static_cast<double>(kFactor))) * kFactor;
    }

    h_bar = static_cast<int>(std::max<int64_t>(kFactor, hb));
    w_bar = static_cast<int>(std::max<int64_t>(kFactor, wb));
}

// Separable Catmull-Rom (a = -0.5) bicubic antialias RGB8 resizer matching Pillow and
// llama.cpp mtmd-image.cpp:290-582 (fixed-point PRECISION_BITS = 22, horizontal then vertical).
inline void resize_bicubic_rgb(const uint8_t* src, int src_w, int src_h,
                               uint8_t* dst, int dst_w, int dst_h) {
    if (!src || !dst || src_w <= 0 || src_h <= 0 || dst_w <= 0 || dst_h <= 0) return;
    if (src_w == dst_w && src_h == dst_h) {
        std::memcpy(dst, src, (size_t)src_w * (size_t)src_h * 3u);
        return;
    }

    constexpr int kPrecisionBits = 32 - 8 - 2; // 22
    constexpr double kFilterSupport = 2.0;

    auto bicubic_filter = [](double x) -> double {
        if (x < 0.0) x = -x;
        constexpr double a = -0.5;
        if (x < 1.0) return ((a + 2.0) * x - (a + 3.0)) * x * x + 1.0;
        if (x < 2.0) return (((x - 5.0) * x + 8.0) * x - 4.0) * a;
        return 0.0;
    };

    auto clip8 = [](int64_t val) -> uint8_t {
        if (val < 0) return 0;
        if (val > 255) return 255;
        return static_cast<uint8_t>(val);
    };

    auto precompute_weights = [&](int in_size, int out_size,
                                  std::vector<int>& bounds,
                                  std::vector<int32_t>& weights) -> int {
        const double scale = static_cast<double>(in_size) / static_cast<double>(out_size);
        const double filterscale = (scale < 1.0) ? 1.0 : scale;
        const double support = kFilterSupport * filterscale;
        const int ksize = static_cast<int>(std::ceil(support)) * 2 + 1;
        const double ss = 1.0 / filterscale;

        std::vector<double> pre_w((size_t)out_size * (size_t)ksize, 0.0);
        bounds.resize((size_t)out_size * 2u);

        for (int xx = 0; xx < out_size; ++xx) {
            const double center = (static_cast<double>(xx) + 0.5) * scale;
            int xmin = static_cast<int>(center - support + 0.5);
            if (xmin < 0) xmin = 0;
            int xmax = static_cast<int>(center + support + 0.5);
            if (xmax > in_size) xmax = in_size;
            const int xcnt = xmax - xmin;

            double ww = 0.0;
            for (int x = 0; x < xcnt; ++x) {
                const double w = bicubic_filter((static_cast<double>(x + xmin) - center + 0.5) * ss);
                pre_w[(size_t)xx * (size_t)ksize + (size_t)x] = w;
                ww += w;
            }
            if (ww != 0.0) {
                const double inv_ww = 1.0 / ww;
                for (int x = 0; x < xcnt; ++x) {
                    pre_w[(size_t)xx * (size_t)ksize + (size_t)x] *= inv_ww;
                }
            }
            bounds[(size_t)xx * 2u + 0u] = xmin;
            bounds[(size_t)xx * 2u + 1u] = xcnt;
        }

        const double fxp_scale = std::ldexp(1.0, kPrecisionBits);
        weights.resize((size_t)out_size * (size_t)ksize);
        for (size_t i = 0; i < weights.size(); ++i) {
            const double rounded = pre_w[i] * fxp_scale + (pre_w[i] < 0.0 ? -0.5 : 0.5);
            weights[i] = static_cast<int32_t>(rounded);
        }
        return ksize;
    };

    auto resample_horizontal = [&](const uint8_t* in, int in_w, int in_h,
                                   uint8_t* out, int out_w,
                                   int ksize, const std::vector<int>& bounds,
                                   const std::vector<int32_t>& weights) {
        const int64_t half_bias = 1LL << (kPrecisionBits - 1);
        for (int yy = 0; yy < in_h; ++yy) {
            const uint8_t* srow = in + (size_t)yy * (size_t)in_w * 3u;
            uint8_t* drow = out + (size_t)yy * (size_t)out_w * 3u;
            for (int xx = 0; xx < out_w; ++xx) {
                const int xmin = bounds[(size_t)xx * 2u + 0u];
                const int xcnt = bounds[(size_t)xx * 2u + 1u];
                const int32_t* kw = &weights[(size_t)xx * (size_t)ksize];
                const uint8_t* p = srow + (size_t)xmin * 3u;
                int64_t s0 = half_bias, s1 = half_bias, s2 = half_bias;
                for (int x = 0; x < xcnt; ++x) {
                    const int64_t w = kw[x];
                    s0 += static_cast<int64_t>(p[0]) * w;
                    s1 += static_cast<int64_t>(p[1]) * w;
                    s2 += static_cast<int64_t>(p[2]) * w;
                    p += 3;
                }
                drow[(size_t)xx * 3u + 0u] = clip8(s0 >> kPrecisionBits);
                drow[(size_t)xx * 3u + 1u] = clip8(s1 >> kPrecisionBits);
                drow[(size_t)xx * 3u + 2u] = clip8(s2 >> kPrecisionBits);
            }
        }
    };

    auto resample_vertical = [&](const uint8_t* in, int width,
                                 uint8_t* out, int out_h,
                                 int ksize, const std::vector<int>& bounds,
                                 const std::vector<int32_t>& weights) {
        const size_t row_elems = (size_t)width * 3u;
        const int64_t half_bias = 1LL << (kPrecisionBits - 1);
        std::vector<int64_t> acc(row_elems);
        for (int yy = 0; yy < out_h; ++yy) {
            const int ymin = bounds[(size_t)yy * 2u + 0u];
            const int ycnt = bounds[(size_t)yy * 2u + 1u];
            const int32_t* kw = &weights[(size_t)yy * (size_t)ksize];
            std::fill(acc.begin(), acc.end(), half_bias);
            for (int y = 0; y < ycnt; ++y) {
                const uint8_t* srow = in + (size_t)(ymin + y) * row_elems;
                const int64_t w = kw[y];
                for (size_t i = 0; i < row_elems; ++i) {
                    acc[i] += static_cast<int64_t>(srow[i]) * w;
                }
            }
            uint8_t* drow = out + (size_t)yy * row_elems;
            for (size_t i = 0; i < row_elems; ++i) {
                drow[i] = clip8(acc[i] >> kPrecisionBits);
            }
        }
    };

    const bool need_h = (dst_w != src_w);
    const bool need_v = (dst_h != src_h);
    std::vector<int> bounds_h, bounds_v;
    std::vector<int32_t> weights_h, weights_v;
    int ksize_h = 0, ksize_v = 0;
    if (need_h) ksize_h = precompute_weights(src_w, dst_w, bounds_h, weights_h);
    if (need_v) ksize_v = precompute_weights(src_h, dst_h, bounds_v, weights_v);

    if (need_h && need_v) {
        std::vector<uint8_t> tmp((size_t)dst_w * (size_t)src_h * 3u);
        resample_horizontal(src, src_w, src_h, tmp.data(), dst_w, ksize_h, bounds_h, weights_h);
        resample_vertical(tmp.data(), dst_w, dst, dst_h, ksize_v, bounds_v, weights_v);
    } else if (need_h) {
        resample_horizontal(src, src_w, src_h, dst, dst_w, ksize_h, bounds_h, weights_h);
    } else {
        resample_vertical(src, src_w, dst, dst_h, ksize_v, bounds_v, weights_v);
    }
}

// Deterministic 128-bit SipHash-2-4-128 content hash over resized RGB8 bytes + (h_m, w_m).
inline void hash_image_128(const uint8_t* rgb, size_t nbytes,
                           int32_t h_m, int32_t w_m,
                           uint64_t& out_lo, uint64_t& out_hi) {
    auto rotl64 = [](uint64_t x, int b) -> uint64_t {
        return (x << b) | (x >> (64 - b));
    };
    uint64_t v0 = 0x736f6d6570736575ull ^ 0x6778313176303335ull;
    uint64_t v1 = 0x646f72616e646f6dull ^ 0x766973696f6e6861ull ^ 0xeeull;
    uint64_t v2 = 0x6c7967656e657261ull ^ 0x6778313176303335ull;
    uint64_t v3 = 0x7465646279746573ull ^ 0x766973696f6e6861ull;

    auto sipround = [&]() {
        v0 += v1; v1 = rotl64(v1, 13); v1 ^= v0; v0 = rotl64(v0, 32);
        v2 += v3; v3 = rotl64(v3, 16); v3 ^= v2;
        v0 += v3; v3 = rotl64(v3, 21); v3 ^= v0;
        v2 += v1; v1 = rotl64(v1, 17); v1 ^= v2; v2 = rotl64(v2, 32);
    };
    auto absorb = [&](uint64_t m) {
        v3 ^= m;
        sipround();
        sipround();
        v0 ^= m;
    };

    // Mix domain-separated dimensions and byte length first.
    const uint64_t dim_word = (static_cast<uint64_t>(static_cast<uint32_t>(h_m))) |
                              (static_cast<uint64_t>(static_cast<uint32_t>(w_m)) << 32);
    absorb(dim_word);
    absorb(static_cast<uint64_t>(nbytes));

    const size_t nblocks = (rgb != nullptr) ? (nbytes / 8u) : 0u;
    for (size_t i = 0; i < nblocks; ++i) {
        uint64_t m = 0;
        std::memcpy(&m, rgb + i * 8u, 8u);
        absorb(m);
    }

    uint64_t tail = static_cast<uint64_t>(nbytes & 0xFFu) << 56;
    const size_t rem = (rgb != nullptr) ? (nbytes & 7u) : 0u;
    const uint8_t* tp = (rgb != nullptr) ? (rgb + nblocks * 8u) : nullptr;
    for (size_t j = 0; j < rem; ++j) {
        tail |= static_cast<uint64_t>(tp[j]) << (8u * j);
    }
    absorb(tail);

    v2 ^= 0xeeull;
    sipround(); sipround(); sipround(); sipround();
    out_lo = v0 ^ v1 ^ v2 ^ v3;

    v1 ^= 0xddull;
    sipround(); sipround(); sipround(); sipround();
    out_hi = v0 ^ v1 ^ v2 ^ v3;
}

// Preprocess decoded RGB8 image into exact Qwen4 / QFN pre-ViT 2x2 spatial-merge patch sequence:
//   - smart_resize (nearbyint, factor = 32)
//   - Catmull-Rom bicubic antialias RGB8 resize
//   - 128-bit content hash over resized RGB8 + (h_m, w_m)
//   - normalize: (rgb_u8 / 255.0f - mean[c]) / std[c]
//   - pre-ViT 2x2 merge permutation: s = (mr * W_m + mc) * 4 + (sr * 2 + sc),
//     gh = mr * 2 + sr, gw = mc * 2 + sc, channel-planar [C=3, H=16, W=16] (W contiguous).
inline bool preprocess_image(const DecodedImage& img,
                             const MmprojMeta& meta,
                             int64_t min_pixels,
                             int64_t max_pixels,
                             PreprocImage& out,
                             std::string& err) {
    if (img.w <= 0 || img.h <= 0 ||
        img.rgb.size() != (size_t)img.w * (size_t)img.h * 3u) {
        err = "preprocess_image: invalid DecodedImage dimensions or buffer size";
        return false;
    }
    if (meta.patch_size != 16 || meta.spatial_merge != 2) {
        err = "preprocess_image: only patch_size=16 and spatial_merge=2 are supported";
        return false;
    }
    for (int c = 0; c < 3; ++c) {
        if (!(meta.img_std[c] > 0.0f)) {
            err = "preprocess_image: img_std must be > 0";
            return false;
        }
    }

    int h_bar = 0, w_bar = 0;
    smart_resize(img.h, img.w, min_pixels, max_pixels, h_bar, w_bar);

    std::vector<uint8_t> resized((size_t)h_bar * (size_t)w_bar * 3u);
    resize_bicubic_rgb(img.rgb.data(), img.w, img.h, resized.data(), w_bar, h_bar);

    const int32_t h_grid = h_bar / 16;
    const int32_t w_grid = w_bar / 16;
    const int32_t h_m    = h_grid / 2;
    const int32_t w_m    = w_grid / 2;
    const int32_t n_raw  = h_grid * w_grid;
    const int32_t n_llm  = h_m * w_m;

    out = PreprocImage{};
    out.orig_w = img.w;
    out.orig_h = img.h;
    out.h_px   = h_bar;
    out.w_px   = w_bar;
    out.h_grid = h_grid;
    out.w_grid = w_grid;
    out.h_m    = h_m;
    out.w_m    = w_m;
    out.n_raw  = n_raw;
    out.n_llm  = n_llm;
    hash_image_128(resized.data(), resized.size(), h_m, w_m, out.hash_lo, out.hash_hi);

    float norm_lut[3][256];
    for (int c = 0; c < 3; ++c) {
        const float mean = meta.img_mean[c];
        const float inv_std = 1.0f / meta.img_std[c];
        for (int v = 0; v < 256; ++v) {
            norm_lut[c][v] = (static_cast<float>(v) / 255.0f - mean) * inv_std;
        }
    }

    out.patches_chw.resize((size_t)n_raw * 768u);
    out.grid_h.resize((size_t)n_raw);
    out.grid_w.resize((size_t)n_raw);

    for (int32_t mr = 0; mr < h_m; ++mr) {
        for (int32_t mc = 0; mc < w_m; ++mc) {
            const int32_t m = mr * w_m + mc;
            for (int32_t sr = 0; sr < 2; ++sr) {
                for (int32_t sc = 0; sc < 2; ++sc) {
                    const int32_t s  = m * 4 + (sr * 2 + sc);
                    const int32_t gh = mr * 2 + sr;
                    const int32_t gw = mc * 2 + sc;
                    out.grid_h[(size_t)s] = gh;
                    out.grid_w[(size_t)s] = gw;

                    float* dst_p = out.patches_chw.data() + (size_t)s * 768u;
                    const int32_t py0 = gh * 16;
                    const int32_t px0 = gw * 16;
                    for (int32_t py = 0; py < 16; ++py) {
                        const uint8_t* row = resized.data() +
                            ((size_t)(py0 + py) * (size_t)w_bar + (size_t)px0) * 3u;
                        float* r_dst = dst_p + (size_t)(0 * 256 + py * 16);
                        float* g_dst = dst_p + (size_t)(1 * 256 + py * 16);
                        float* b_dst = dst_p + (size_t)(2 * 256 + py * 16);
                        for (int32_t px = 0; px < 16; ++px) {
                            r_dst[px] = norm_lut[0][row[(size_t)px * 3u + 0u]];
                            g_dst[px] = norm_lut[1][row[(size_t)px * 3u + 1u]];
                            b_dst[px] = norm_lut[2][row[(size_t)px * 3u + 2u]];
                        }
                    }
                }
            }
        }
    }
    return true;
}

inline PackedImageBatch pack_image_batch(const std::vector<PreprocImage>& imgs) {
    PackedImageBatch b{};
    b.cu_seqlens.reserve(imgs.size() + 1u);
    b.cu_seqlens.push_back(0);
    b.img_h_grid.reserve(imgs.size());
    b.img_w_grid.reserve(imgs.size());

    int32_t total_raw = 0;
    int32_t total_llm = 0;
    for (const auto& im : imgs) {
        total_raw += im.n_raw;
        total_llm += im.n_llm;
    }
    b.total_raw = total_raw;
    b.total_llm = total_llm;
    b.grid_h.reserve((size_t)total_raw);
    b.grid_w.reserve((size_t)total_raw);
    b.patches_chw.reserve((size_t)total_raw * 768u);

    int32_t acc = 0;
    for (const auto& im : imgs) {
        acc += im.n_raw;
        b.cu_seqlens.push_back(acc);
        b.img_h_grid.push_back(im.h_grid);
        b.img_w_grid.push_back(im.w_grid);
        b.grid_h.insert(b.grid_h.end(), im.grid_h.begin(), im.grid_h.end());
        b.grid_w.insert(b.grid_w.end(), im.grid_w.begin(), im.grid_w.end());
        b.patches_chw.insert(b.patches_chw.end(), im.patches_chw.begin(), im.patches_chw.end());
    }
    return b;
}

}  // namespace vis
}  // namespace gx
