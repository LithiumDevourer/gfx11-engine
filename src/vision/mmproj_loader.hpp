// src/vision/mmproj_loader.hpp — Lossless Qwen4 / QFN mmproj GGUF loader (v0.3.5)
//
// Supports stock unmodified mmproj GGUF checkpoints across F32, F16, BF16, Q8_0, MXFP4 (type 39),
// and mixed Q5_0/Q5_1/Q4_K builds, plus both canonical intermediate_size=4304 and padded 4352.
// Pre-folds W_still = v.patch_embd.weight + v.patch_embd.weight.1 in FP32 via pread so
// map_file == false ("nvme" mode) leaves 0 B of host mmap page cache.
#pragma once

#include <algorithm>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#if !defined(__HIP_DEVICE_COMPILE__)
#  include <fcntl.h>
#  include <sys/mman.h>
#  include <sys/stat.h>
#  include <unistd.h>
#endif

#include "common/quant_all.hpp"
#include "loader/gguf_pack.hpp"
#include "vision/vis_types.hpp"

namespace gx {
namespace vis {

struct MmprojLayer {
    MmprojTensorInfo ln1_w, ln1_b;
    MmprojTensorInfo qkv_w, qkv_b;
    MmprojTensorInfo out_w, out_b;
    MmprojTensorInfo ln2_w, ln2_b;
    MmprojTensorInfo up_w, up_b;
    MmprojTensorInfo down_w, down_b;
    MmprojBlockSpan  disk_span;
};

struct MmprojMerger {
    MmprojTensorInfo post_ln_w, post_ln_b;
    MmprojTensorInfo mm0_w, mm0_b;
    MmprojTensorInfo mm2_w, mm2_b;
    MmprojBlockSpan  disk_span;
};

// GGML MXFP4 (type 39) helper: UE8M0 -> 0.5 * 2^(e - 127) matching ggml_e8m0_to_fp32_half.
inline float mxfp4_e8m0_to_fp32_half(uint8_t x) {
    const uint32_t bits = (x < 2u) ? (0x00200000u << x) : ((uint32_t)(x - 1u) << 23);
    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

// GGML MXFP4 (type 39) row dequantizer: 32 elems / 17 bytes (1B UE8M0 + 16B packed E2M1 nibbles,
// low nibble first [0..15], high nibble second [16..31]).
inline bool dequant_mxfp4_row(const uint8_t* src, float* dst, int64_t n) {
    if (!src || !dst || n <= 0 || (n % 32) != 0) return false;
    static constexpr int8_t kMxfp4Lut[16] = {
        0, 1, 2, 3, 4, 6, 8, 12,
        0, -1, -2, -3, -4, -6, -8, -12,
    };
    const int64_t nb = n / 32;
    for (int64_t b = 0; b < nb; ++b) {
        const uint8_t* blk = src + (size_t)b * 17;
        const float d = mxfp4_e8m0_to_fp32_half(blk[0]);
        const uint8_t* qs = blk + 1;
        float* out = dst + (size_t)b * 32;
        for (int j = 0; j < 16; ++j) {
            const uint8_t byte = qs[j];
            out[j]      = d * (float)kMxfp4Lut[byte & 0x0Fu];
            out[j + 16] = d * (float)kMxfp4Lut[byte >> 4];
        }
    }
    return true;
}

inline bool is_supported_mmproj_type(uint32_t type) {
    switch (type) {
        case kGgmlTypeF32:
        case kGgmlTypeF16:
        case kGgmlTypeBF16:
        case kGgmlTypeQ8_0:
        case kGgmlTypeMXFP4:
        case kGgmlTypeQ4_0:
        case gx::kT_Q4_1:
        case kGgmlTypeQ5_0:
        case kGgmlTypeQ5_1:
        case kGgmlTypeQ4_K:
        case gx::kT_Q3_K:
        case gx::kT_Q5_K:
        case gx::kT_Q6_K:
        case gx::kT_IQ4_NL:
        case gx::kT_IQ4_XS:
            return true;
        default:
            return false;
    }
}

struct MmprojModel {
    std::string              path;
    MmprojMeta               meta;
    int                      fd = -1;
    uint64_t                 file_size = 0;
    const uint8_t*           mmap_base = nullptr;
    std::vector<MmprojLayer> layers;
    MmprojMerger             merger;
    std::vector<float>       patch_w_still; // [1152 * 768], W_0 + W_1 pre-folded in FP32
    std::vector<float>       patch_b;       // [1152]
    std::vector<float>       pos_embd;      // [2304 * 1152]
    std::vector<float>       post_ln_w;     // [1152]
    std::vector<float>       post_ln_b;     // [1152]
    uint64_t                 total_weight_bytes = 0;

    MmprojModel() = default;
    ~MmprojModel() { close(); }

    MmprojModel(const MmprojModel&) = delete;
    MmprojModel& operator=(const MmprojModel&) = delete;

    MmprojModel(MmprojModel&& o) noexcept
        : path(std::move(o.path)),
          meta(o.meta),
          fd(o.fd),
          file_size(o.file_size),
          mmap_base(o.mmap_base),
          layers(std::move(o.layers)),
          merger(std::move(o.merger)),
          patch_w_still(std::move(o.patch_w_still)),
          patch_b(std::move(o.patch_b)),
          pos_embd(std::move(o.pos_embd)),
          post_ln_w(std::move(o.post_ln_w)),
          post_ln_b(std::move(o.post_ln_b)),
          total_weight_bytes(o.total_weight_bytes) {
        o.fd = -1;
        o.file_size = 0;
        o.mmap_base = nullptr;
        o.total_weight_bytes = 0;
    }

    MmprojModel& operator=(MmprojModel&& o) noexcept {
        if (this != &o) {
            close();
            path = std::move(o.path);
            meta = o.meta;
            fd = o.fd;
            file_size = o.file_size;
            mmap_base = o.mmap_base;
            layers = std::move(o.layers);
            merger = std::move(o.merger);
            patch_w_still = std::move(o.patch_w_still);
            patch_b = std::move(o.patch_b);
            pos_embd = std::move(o.pos_embd);
            post_ln_w = std::move(o.post_ln_w);
            post_ln_b = std::move(o.post_ln_b);
            total_weight_bytes = o.total_weight_bytes;
            o.fd = -1;
            o.file_size = 0;
            o.mmap_base = nullptr;
            o.total_weight_bytes = 0;
        }
        return *this;
    }

    static inline uint64_t round_up_4k(uint64_t n) {
        return (n + 4095ull) & ~4095ull;
    }

    static inline MmprojBlockSpan compute_disk_span(int32_t blk,
                                                    const MmprojTensorInfo* const* list,
                                                    size_t count) {
        MmprojBlockSpan sp{};
        sp.blk = blk;
        if (count == 0) return sp;
        uint64_t min_off = UINT64_MAX;
        uint64_t max_end = 0;
        for (size_t i = 0; i < count; ++i) {
            const MmprojTensorInfo* ti = list[i];
            if (!ti) continue;
            if (ti->abs_off < min_off) min_off = ti->abs_off;
            const uint64_t end = ti->abs_off + ti->nbytes;
            if (end > max_end) max_end = end;
        }
        if (min_off == UINT64_MAX || max_end <= min_off) return sp;
        sp.min_off     = min_off;
        sp.max_end     = max_end;
        sp.aligned_off = min_off & ~4095ull;
        sp.aligned_len = round_up_4k(max_end - sp.aligned_off);
        return sp;
    }

    static inline bool dequant_tensor_f32(const MmprojTensorInfo& ti,
                                          const void* raw,
                                          float* out) {
        if (!raw || !out) return false;
        const int64_t cols = ti.ne[0];
        const int64_t rows = ti.ne[1] * ti.ne[2] * ti.ne[3];
        if (cols <= 0 || rows <= 0) return false;

        const uint8_t* src = static_cast<const uint8_t*>(raw);
        if (ti.type == kGgmlTypeF32) {
            const uint64_t need = (uint64_t)rows * (uint64_t)cols * sizeof(float);
            if (ti.nbytes > 0 && ti.nbytes < need) return false;
            std::memcpy(out, src, (size_t)need);
            return true;
        }
        if (ti.type == kGgmlTypeMXFP4) {
            if ((cols % 32) != 0) return false;
            const int64_t rb = (cols / 32) * 17;
            if (ti.nbytes > 0 && ti.nbytes < (uint64_t)rows * (uint64_t)rb) return false;
            for (int64_t r = 0; r < rows; ++r) {
                if (!dequant_mxfp4_row(src + (size_t)r * (size_t)rb,
                                       out + (size_t)r * (size_t)cols,
                                       cols)) {
                    return false;
                }
            }
            return true;
        }

        const int64_t rb = gx::row_bytes(ti.type, cols);
        if (rb <= 0) return false;
        if (ti.nbytes > 0 && ti.nbytes < (uint64_t)rows * (uint64_t)rb) return false;
        for (int64_t r = 0; r < rows; ++r) {
            if (!gx::dequant_row(ti.type,
                                 src + (size_t)r * (size_t)rb,
                                 out + (size_t)r * (size_t)cols,
                                 cols)) {
                return false;
            }
        }
        return true;
    }

    static inline bool read_tensor_f32_pread(int fd_in,
                                             const MmprojTensorInfo& ti,
                                             std::vector<float>& out,
                                             std::string& err) {
#if defined(__HIP_DEVICE_COMPILE__)
        (void)fd_in; (void)ti; (void)out;
        err = "read_tensor_f32_pread unavailable on device";
        return false;
#else
        if (fd_in < 0) {
            err = "mmproj pread: invalid file descriptor";
            return false;
        }
        if (ti.nbytes == 0) {
            err = "mmproj pread: zero-byte tensor " + ti.name;
            return false;
        }
        const int64_t total_elems = ti.ne[0] * ti.ne[1] * ti.ne[2] * ti.ne[3];
        if (total_elems <= 0) {
            err = "mmproj pread: invalid tensor shape for " + ti.name;
            return false;
        }
        std::vector<uint8_t> raw((size_t)ti.nbytes);
        uint64_t got = 0;
        while (got < ti.nbytes) {
            const ssize_t n = ::pread(fd_in,
                                      raw.data() + got,
                                      (size_t)(ti.nbytes - got),
                                      (off_t)(ti.abs_off + got));
            if (n < 0) {
                if (errno == EINTR) continue;
                err = "mmproj pread failed on " + ti.name + ": " + std::strerror(errno);
                return false;
            }
            if (n == 0) {
                err = "mmproj pread unexpected EOF on " + ti.name;
                return false;
            }
            got += (uint64_t)n;
        }
        out.resize((size_t)total_elems);
        if (!dequant_tensor_f32(ti, raw.data(), out.data())) {
            err = "mmproj dequant_tensor_f32 failed on " + ti.name +
                  " (type=" + std::to_string(ti.type) + ")";
            return false;
        }
        return true;
#endif
    }

    const uint8_t* tensor_ptr(const MmprojTensorInfo& ti) const {
        if (!mmap_base) return nullptr;
        if (ti.abs_off > file_size || ti.nbytes > file_size - ti.abs_off) return nullptr;
        return mmap_base + ti.abs_off;
    }

    bool ensure_mapped(std::string& err) {
#if defined(__HIP_DEVICE_COMPILE__)
        err = "ensure_mapped unavailable on device";
        return false;
#else
        if (mmap_base != nullptr) return true;
        if (fd < 0 || file_size == 0) {
            err = "mmproj ensure_mapped: file not open";
            return false;
        }
        void* p = ::mmap(nullptr, (size_t)file_size, PROT_READ, MAP_PRIVATE, fd, 0);
        if (p == MAP_FAILED) {
            err = "mmproj mmap failed for " + path + ": " + std::strerror(errno);
            return false;
        }
        mmap_base = static_cast<const uint8_t*>(p);
        return true;
#endif
    }

    void close() {
#if !defined(__HIP_DEVICE_COMPILE__)
        if (mmap_base != nullptr && file_size > 0) {
            ::munmap(const_cast<uint8_t*>(mmap_base), (size_t)file_size);
        }
        if (fd >= 0) {
            ::close(fd);
        }
#endif
        mmap_base = nullptr;
        fd = -1;
        file_size = 0;
        total_weight_bytes = 0;
        path.clear();
        layers.clear();
        merger = MmprojMerger{};
        patch_w_still.clear();
        patch_b.clear();
        pos_embd.clear();
        post_ln_w.clear();
        post_ln_b.clear();
    }

    bool load(const std::string& gguf_path,
              int expected_out_dim,
              bool map_file,
              std::string& err) {
#if defined(__HIP_DEVICE_COMPILE__)
        (void)gguf_path; (void)expected_out_dim; (void)map_file;
        err = "MmprojModel::load unavailable on device";
        return false;
#else
        close();
        path = gguf_path;

        gx::GgufFile gf;
        gf.path = gguf_path;
        if (!gf.parse(err)) {
            close();
            return false;
        }

        // 1. Validate core GGUF KV metadata.
        const gx::GgufValue* arch_v = gf.find("general.architecture");
        if (!arch_v || arch_v->kind != gx::GgufValue::kString || arch_v->s != "clip") {
            err = "mmproj: general.architecture must be \"clip\"";
            close();
            return false;
        }
        const gx::GgufValue* proj_v = gf.find("clip.projector_type");
        if (!proj_v || proj_v->kind != gx::GgufValue::kString || proj_v->s != "qwen3vl_merger") {
            err = "mmproj: clip.projector_type must be \"qwen3vl_merger\"";
            close();
            return false;
        }

        // DeepStack check: must be absent or all-false.
        if (const gx::GgufValue* ds_v = gf.find("clip.vision.is_deepstack_layers")) {
            if (ds_v->kind != gx::GgufValue::kArray) {
                err = "mmproj: clip.vision.is_deepstack_layers is not an array";
                close();
                return false;
            }
            for (const auto& elem : ds_v->arr) {
                if (elem.u != 0) {
                    err = "mmproj: DeepStack layers are unsupported (clip.vision.is_deepstack_layers contains true)";
                    close();
                    return false;
                }
            }
        }

        meta = MmprojMeta{};
        meta.depth               = (int32_t)gf.get_i64("clip.vision.block_count", 27);
        meta.hidden              = (int32_t)gf.get_i64("clip.vision.embedding_length", 1152);
        meta.heads               = (int32_t)gf.get_i64("clip.vision.attention.head_count", 16);
        meta.patch_size          = (int32_t)gf.get_i64("clip.vision.patch_size", 16);
        meta.spatial_merge       = (int32_t)gf.get_i64("clip.vision.spatial_merge_size", 2);
        meta.temporal_patch_size = 2;
        meta.num_pos             = 2304;
        meta.pos_grid            = 48;
        meta.rope_theta          = 10000.0f;
        meta.has_deepstack       = false;

        const double eps_kv = gf.get_f64("clip.vision.attention.layer_norm_epsilon", 1e-6);
        meta.ln_eps = (eps_kv > 0.0) ? (float)eps_kv : 1e-6f;

        if (meta.depth != 27 || meta.hidden != 1152 || meta.heads != 16 ||
            meta.patch_size != 16 || meta.spatial_merge != 2) {
            err = "mmproj: unsupported ViT geometry (expected depth=27 hidden=1152 heads=16 patch=16 merge=2)";
            close();
            return false;
        }
        meta.head_dim = meta.hidden / meta.heads;
        meta.rot_dim  = meta.head_dim / 2;

        auto read_rgb_triplet = [&](const char* key, float dst[3], bool require_positive) -> bool {
            const gx::GgufValue* v = gf.find(key);
            if (!v) return true;
            if (v->kind != gx::GgufValue::kArray || v->arr.size() != 3) {
                err = std::string("mmproj: ") + key + " must be a 3-element array";
                return false;
            }
            for (int c = 0; c < 3; ++c) {
                const auto& e = v->arr[(size_t)c];
                const double val = (e.kind == gx::GgufValue::kF32 || e.kind == gx::GgufValue::kF64)
                                       ? e.f
                                       : (double)e.u;
                if (require_positive && !(val > 0.0)) {
                    err = std::string("mmproj: ") + key + " entries must be > 0";
                    return false;
                }
                dst[c] = (float)val;
            }
            return true;
        };
        if (!read_rgb_triplet("clip.vision.image_mean", meta.img_mean, false) ||
            !read_rgb_triplet("clip.vision.image_std", meta.img_std, true)) {
            close();
            return false;
        }

        // Open file descriptor and verify actual size.
        fd = ::open(gguf_path.c_str(), O_RDONLY);
        if (fd < 0) {
            err = "mmproj: cannot open " + gguf_path + ": " + std::strerror(errno);
            close();
            return false;
        }
        struct stat st{};
        if (::fstat(fd, &st) != 0 || st.st_size <= 0) {
            err = "mmproj: fstat failed for " + gguf_path;
            close();
            return false;
        }
        file_size = (uint64_t)st.st_size;

        // 2. Index all tensors in the GGUF header and reject any DeepStack tensors.
        std::unordered_map<std::string, MmprojTensorInfo> tmap;
        tmap.reserve(gf.tensors.size() * 2 + 16);
        for (const auto& t : gf.tensors) {
            if (t.name.rfind("v.deepstack", 0) == 0) {
                err = "mmproj: unexpected DeepStack tensor " + t.name;
                close();
                return false;
            }
            if (!is_supported_mmproj_type(t.type)) {
                err = "mmproj: unsupported tensor type " + std::to_string(t.type) + " on " + t.name;
                close();
                return false;
            }
            MmprojTensorInfo ti;
            ti.name    = t.name;
            ti.abs_off = gf.data_offset + t.offset;
            ti.nbytes  = t.bytes;
            ti.type    = t.type;
            ti.ndims   = (uint32_t)t.dims.size();
            for (size_t d = 0; d < 4; ++d) {
                ti.ne[d] = (d < t.dims.size()) ? (int64_t)t.dims[d] : 1;
            }
            if (ti.nbytes == 0 || ti.abs_off > file_size || ti.nbytes > file_size - ti.abs_off) {
                err = "mmproj: tensor out of file bounds or invalid size: " + t.name;
                close();
                return false;
            }
            tmap.emplace(ti.name, std::move(ti));
        }

        // Helper to fetch & strictly validate tensor shape (trailing 1s permitted, e.g. paulccg 4D).
        auto require_tensor = [&](const std::string& name,
                                  int64_t e0, int64_t e1, int64_t e2, int64_t e3,
                                  MmprojTensorInfo& out_ti) -> bool {
            auto it = tmap.find(name);
            if (it == tmap.end()) {
                err = "mmproj: missing required tensor " + name;
                return false;
            }
            const MmprojTensorInfo& ti = it->second;
            if (ti.ne[0] != e0 || ti.ne[1] != e1 || ti.ne[2] != e2 || ti.ne[3] != e3) {
                err = "mmproj: shape mismatch for " + name +
                      " got [" + std::to_string(ti.ne[0]) + "," + std::to_string(ti.ne[1]) +
                      "," + std::to_string(ti.ne[2]) + "," + std::to_string(ti.ne[3]) +
                      "] expected [" + std::to_string(e0) + "," + std::to_string(e1) +
                      "," + std::to_string(e2) + "," + std::to_string(e3) + "]";
                return false;
            }
            out_ti = ti;
            return true;
        };

        // Read ffn_hidden dynamically from v.blk.0.ffn_up.weight ne[1] (4304 or 4352; % 16 == 0).
        {
            auto it_up0 = tmap.find("v.blk.0.ffn_up.weight");
            if (it_up0 == tmap.end()) {
                err = "mmproj: missing required tensor v.blk.0.ffn_up.weight";
                close();
                return false;
            }
            const MmprojTensorInfo& up0 = it_up0->second;
            if (up0.ne[0] != meta.hidden || up0.ne[1] <= 0 || (up0.ne[1] % 16) != 0 ||
                up0.ne[2] != 1 || up0.ne[3] != 1) {
                err = "mmproj: invalid v.blk.0.ffn_up.weight shape (ne[1] must be positive multiple of 16)";
                close();
                return false;
            }
            meta.ffn_hidden = (int32_t)up0.ne[1];
        }

        // Resolve and validate projection_dim (out_dim).
        meta.out_dim = (int32_t)gf.get_i64("clip.vision.projection_dim", 0);
        if (meta.out_dim <= 0) {
            auto it_mm2 = tmap.find("mm.2.weight");
            if (it_mm2 != tmap.end()) {
                meta.out_dim = (int32_t)it_mm2->second.ne[1];
            }
        }
        if (meta.out_dim <= 0) {
            err = "mmproj: missing valid clip.vision.projection_dim / mm.2.weight out_dim";
            close();
            return false;
        }
        if (expected_out_dim > 0 && meta.out_dim != expected_out_dim) {
            err = "mmproj: out_dim mismatch (file=" + std::to_string(meta.out_dim) +
                  ", expected=" + std::to_string(expected_out_dim) + ")";
            close();
            return false;
        }

        // 3. Validate all 334 expected tensors (4 front-end + 27 * 12 blocks + 6 merger).
        MmprojTensorInfo patch_w0_ti, patch_w1_ti, patch_b_ti, pos_ti;
        if (!require_tensor("v.patch_embd.weight", 16, 16, 3, meta.hidden, patch_w0_ti) ||
            !require_tensor("v.patch_embd.weight.1", 16, 16, 3, meta.hidden, patch_w1_ti) ||
            !require_tensor("v.patch_embd.bias", meta.hidden, 1, 1, 1, patch_b_ti) ||
            !require_tensor("v.position_embd.weight", meta.hidden, meta.num_pos, 1, 1, pos_ti)) {
            close();
            return false;
        }
        auto is_patch_dtype = [](uint32_t t) {
            return t == kGgmlTypeF32 || t == kGgmlTypeF16 || t == kGgmlTypeBF16;
        };
        if (!is_patch_dtype(patch_w0_ti.type) || !is_patch_dtype(patch_w1_ti.type)) {
            err = "mmproj: v.patch_embd.weight/.1 must be F32, F16, or BF16";
            close();
            return false;
        }

        uint64_t sum_bytes = patch_w0_ti.nbytes + patch_w1_ti.nbytes +
                             patch_b_ti.nbytes + pos_ti.nbytes;

        layers.resize((size_t)meta.depth);
        for (int l = 0; l < meta.depth; ++l) {
            const std::string p = "v.blk." + std::to_string(l) + ".";
            MmprojLayer& L = layers[(size_t)l];
            if (!require_tensor(p + "ln1.weight",      meta.hidden,     1,               1, 1, L.ln1_w) ||
                !require_tensor(p + "ln1.bias",        meta.hidden,     1,               1, 1, L.ln1_b) ||
                !require_tensor(p + "attn_qkv.weight", meta.hidden,     meta.hidden * 3, 1, 1, L.qkv_w) ||
                !require_tensor(p + "attn_qkv.bias",   meta.hidden * 3, 1,               1, 1, L.qkv_b) ||
                !require_tensor(p + "attn_out.weight", meta.hidden,     meta.hidden,     1, 1, L.out_w) ||
                !require_tensor(p + "attn_out.bias",   meta.hidden,     1,               1, 1, L.out_b) ||
                !require_tensor(p + "ln2.weight",      meta.hidden,     1,               1, 1, L.ln2_w) ||
                !require_tensor(p + "ln2.bias",        meta.hidden,     1,               1, 1, L.ln2_b) ||
                !require_tensor(p + "ffn_up.weight",   meta.hidden,     meta.ffn_hidden, 1, 1, L.up_w)  ||
                !require_tensor(p + "ffn_up.bias",     meta.ffn_hidden, 1,               1, 1, L.up_b)  ||
                !require_tensor(p + "ffn_down.weight", meta.ffn_hidden, meta.hidden,     1, 1, L.down_w)||
                !require_tensor(p + "ffn_down.bias",   meta.hidden,     1,               1, 1, L.down_b)) {
                close();
                return false;
            }
            const MmprojTensorInfo* blk_list[12] = {
                &L.ln1_w, &L.ln1_b, &L.qkv_w, &L.qkv_b, &L.out_w, &L.out_b,
                &L.ln2_w, &L.ln2_b, &L.up_w,  &L.up_b,  &L.down_w, &L.down_b,
            };
            L.disk_span = compute_disk_span(l, blk_list, 12);
            for (const MmprojTensorInfo* ti : blk_list) sum_bytes += ti->nbytes;
        }

        const int64_t merged_dim = (int64_t)meta.hidden * (int64_t)(meta.spatial_merge * meta.spatial_merge);
        if (!require_tensor("v.post_ln.weight", meta.hidden, 1,            1, 1, merger.post_ln_w) ||
            !require_tensor("v.post_ln.bias",   meta.hidden, 1,            1, 1, merger.post_ln_b) ||
            !require_tensor("mm.0.weight",      merged_dim,  merged_dim,   1, 1, merger.mm0_w)     ||
            !require_tensor("mm.0.bias",        merged_dim,  1,            1, 1, merger.mm0_b)     ||
            !require_tensor("mm.2.weight",      merged_dim,  meta.out_dim, 1, 1, merger.mm2_w)     ||
            !require_tensor("mm.2.bias",        meta.out_dim, 1,           1, 1, merger.mm2_b)) {
            close();
            return false;
        }
        const MmprojTensorInfo* mm_list[4] = {
            &merger.mm0_w, &merger.mm0_b, &merger.mm2_w, &merger.mm2_b,
        };
        merger.disk_span = compute_disk_span(-2, mm_list, 4);
        sum_bytes += merger.post_ln_w.nbytes + merger.post_ln_b.nbytes +
                     merger.mm0_w.nbytes + merger.mm0_b.nbytes +
                     merger.mm2_w.nbytes + merger.mm2_b.nbytes;
        total_weight_bytes = sum_bytes;

        // 4. Pre-read small resident FP32 tensors via pread (0 B mmap page cache when map_file == false).
        std::vector<float> patch_w0, patch_w1;
        if (!read_tensor_f32_pread(fd, patch_w0_ti, patch_w0, err) ||
            !read_tensor_f32_pread(fd, patch_w1_ti, patch_w1, err) ||
            !read_tensor_f32_pread(fd, patch_b_ti, patch_b, err) ||
            !read_tensor_f32_pread(fd, pos_ti, pos_embd, err) ||
            !read_tensor_f32_pread(fd, merger.post_ln_w, post_ln_w, err) ||
            !read_tensor_f32_pread(fd, merger.post_ln_b, post_ln_b, err)) {
            close();
            return false;
        }

        const size_t n_patch = patch_w0.size();
        if (n_patch != (size_t)meta.hidden * 768u || patch_w1.size() != n_patch) {
            err = "mmproj: unexpected patch_embd element count";
            close();
            return false;
        }
        patch_w_still.resize(n_patch);
        for (size_t i = 0; i < n_patch; ++i) {
            patch_w_still[i] = patch_w0[i] + patch_w1[i];
        }

        if (map_file) {
            if (!ensure_mapped(err)) {
                close();
                return false;
            }
        } else {
#  if defined(__linux__)
            (void)::posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
#  endif
        }
        return true;
#endif
    }
};

}  // namespace vis
}  // namespace gx
