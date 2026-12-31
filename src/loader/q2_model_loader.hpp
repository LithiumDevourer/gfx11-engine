// §44.4 Phase 2A — real-weight Q2_0 loader with a plain 2-GPU layer split.
//
// The 35.03 GiB of non-PLE weights all live in shard 1 and are mmap'ed read-only; the 26.82 GiB
// PLE table lives in shard 2 and is *never* mapped whole — `ple_cache.hpp` pread()s 90 B rows out
// of it on demand, so this loader only has to hand that class the tensor's file offset.
//
// Placement (deliberately dumb, no TP2, no expert pool):
//   GPU0: token_embd, the layer-1 PLE projections, layers 0..23 (dense + HC + 512 experts/layer)
//   GPU1: layers 24..47 (dense + HC + 512 experts/layer), output_hc_*, output.weight
// Every byte offset below is int64_t/uint64_t: a single layer's expert stack is 235,929,600 B and
// the PLE table is 28.8 GB, both well past what a 32-bit count survives.
#pragma once

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

// HIP is only needed by the device upload helpers at the bottom of this header.
// A plain host build (g++, no ROCm) still gets Shard / HostTensor / model_host_load,
// which is what the host-side shard/repack self-tests need.
#if defined(__HIPCC__) || defined(GX_WITH_HIP)
#include <hip/hip_runtime.h>
#define GX_HIP_AVAILABLE 1
#else
#define GX_HIP_AVAILABLE 0
#endif

#include "common/quant_all.hpp"
#include "common/ple_cache.hpp"
#include "kernels/nemochonk_spec.hpp"
#include "loader/gguf_pack.hpp"

namespace gx {

// ---------------------------------------------------------------- one mapped GGUF shard
/// mmap()s a shard and parses its header; `data_offset` is where the tensor bodies start.
class Shard {
public:
    Shard() = default;
    ~Shard() { close(); }
    Shard(const Shard&) = delete;
    Shard& operator=(const Shard&) = delete;

    bool open(const std::string& path, std::string& err) {
        path_ = path;
        fd_ = ::open(path.c_str(), O_RDONLY);
        if (fd_ < 0) {
            err = "open failed: " + path + ": " + std::strerror(errno);
            return false;
        }
        struct stat st {};
        if (fstat(fd_, &st) != 0) {
            err = "fstat failed: " + path;
            return false;
        }
        bytes_ = (uint64_t)st.st_size;
        base_ = (const uint8_t*)mmap(nullptr, (size_t)bytes_, PROT_READ, MAP_PRIVATE, fd_, 0);
        if (base_ == MAP_FAILED) {
            err = "mmap failed: " + path + ": " + std::strerror(errno);
            base_ = nullptr;
            return false;
        }
        gguf_.path = path;   // GgufFile::parse re-opens by name
        if (!gguf_.parse(err)) return false;
        data_off_ = gguf_.data_offset;
        // §44.17: llama.cpp's split writer emits a leading shard that carries metadata only (the
        // v3.1 UD-Q3_K_XL release has 0 tensors in -00001), and such a shard has no body at all,
        // so an aligned data_offset past its 11 MB is normal.  Real shards must still hold every
        // tensor body they declare.
        if (gguf_.tensors.empty()) {
            data_off_ = bytes_;
        } else {
            if (data_off_ > bytes_) {
                err = "data_offset past end of file: " + path;
                return false;
            }
            skipped_vision_tensors_ = 0;
            for (const GgufTensor& t : gguf_.tensors) {
                if (gx::nemochonk::is_vision_or_skip_tensor(t.name)) {
                    ++skipped_vision_tensors_;
                    continue;
                }
                if (data_off_ + t.offset + t.bytes > bytes_) {
                    err = "tensor past end of file: " + t.name + " in " + path;
                    return false;
                }
            }
        }
        return true;
    }
    void close() {
        if (base_) ::munmap((void*)base_, (size_t)bytes_);
        base_ = nullptr;
        if (fd_ >= 0) ::close(fd_);
        fd_ = -1;
        bytes_ = 0;
    }

    const GgufFile& gguf() const { return gguf_; }
    uint64_t data_offset() const { return data_off_; }
    uint64_t file_bytes() const { return bytes_; }
    const uint8_t* base() const { return base_; }
    int fd() const { return fd_; }
    const std::string& path() const { return path_; }
    size_t skipped_vision_tensors() const { return skipped_vision_tensors_; }

    /// Tensor body pointer (nullptr when the tensor is absent).
    const uint8_t* data(const char* name) const {
        const GgufTensor* t = find(name);
        return t ? base_ + data_off_ + t->offset : nullptr;
    }
    const GgufTensor* find(const char* name) const {
        for (const auto& t : gguf_.tensors)
            if (t.name == name) return &t;
        return nullptr;
    }

private:
    std::string path_;
    int fd_ = -1;
    uint64_t bytes_ = 0;
    uint64_t data_off_ = 0;
    const uint8_t* base_ = nullptr;
    size_t skipped_vision_tensors_ = 0;
    GgufFile gguf_;
};

// ---------------------------------------------------------------- a host-side view of a tensor
struct HostTensor {
    const uint8_t* ptr = nullptr;
    uint32_t type = 0;
    int64_t ne[3] = {1, 1, 1};   // GGUF order: ne[0] is the fastest (K) dimension
    uint64_t bytes = 0;

    bool ok() const { return ptr != nullptr; }
    int64_t rows() const { return ne[1] * ne[2]; }          ///< 2-D rows, expert stacks included
    int64_t row_bytes() const { return gx::row_bytes(type, ne[0]); }
    /// Byte offset of expert `e` inside a [K, M, E] stack (e is the slowest dimension).
    int64_t expert_off(int64_t e) const { return e * row_bytes() * ne[1]; }
};

struct DevTensor {
    void* p = nullptr;
    uint32_t type = 0;
    int64_t ne0 = 0, ne1 = 0, ne2 = 0;
    int64_t rb = 0;   ///< bytes of one row
    bool ok() const { return p != nullptr; }
    /// Byte offset of expert `e` inside a [K, M, E] stack (e is the slowest dimension).
    int64_t expert_off(int64_t e) const { return e * rb * ne1; }
};

#define GX_LAYER_TENSORS(X)                                                          \
    X(hc_attn_norm) X(hc_attn_down) X(hc_attn_up) X(hc_attn_inject)                  \
    X(hc_ffn_norm) X(hc_ffn_down) X(hc_ffn_up) X(hc_ffn_inject)                      \
    X(ffn_gate_inp) X(ffn_gate_inp_shexp)                                            \
    X(ffn_gate_shexp) X(ffn_up_shexp) X(ffn_down_shexp)                              \
    X(ffn_gate_exps) X(ffn_up_exps) X(ffn_down_exps)                                 \
    X(attn_qkv) X(attn_gate) X(ssm_out) X(ssm_conv1d) X(ssm_alpha) X(ssm_beta)       \
    X(ssm_a) X(ssm_dt) X(ssm_norm)                                                   \
    X(attn_q) X(attn_k) X(attn_v) X(attn_q_norm) X(attn_k_norm) X(attn_output)       \
    X(ple_key) X(ple_value) X(ple_conv1d) X(ple_norm_key) X(ple_norm_query)          \
    X(ple_norm_conv)

struct LayerHost {
#define GX_DECL_H(x) HostTensor x;
    GX_LAYER_TENSORS(GX_DECL_H)
#undef GX_DECL_H
    bool is_qsa = false;

    /// Space-separated list of the tensors this layer did not find (empty when complete).
    std::string missing() const {
        std::string s;
#define GX_MISS(x) if (!x.ok()) { s += #x; s += " "; }
        GX_LAYER_TENSORS(GX_MISS)
#undef GX_MISS
        return s;
    }
};

struct LayerDev {
#define GX_DECL_D(x) DevTensor x;
    GX_LAYER_TENSORS(GX_DECL_D)
#undef GX_DECL_D
    bool is_qsa = false;

    std::string missing() const {
        std::string s;
#define GX_MISSD(x) if (!x.ok()) { s += #x; s += " "; }
        GX_LAYER_TENSORS(GX_MISSD)
#undef GX_MISSD
        return s;
    }
};

struct ModelHost {
    HostTensor token_embd, output;
    HostTensor o_hc_norm, o_hc_down, o_hc_up;
    std::vector<LayerHost> layers;
    // PLE table (shard 2): IQ4_NL rows of 16 * 160 elements, looked up by ple_cache.hpp.
    int ple_fd = -1;
    uint64_t ple_tensor_off = 0;
    bool ple_ok() const { return ple_fd >= 0 && ple_tensor_off != 0; }
};

// ---------------------------------------------------------------- loader
struct LoadStats {
    uint64_t gpu0_bytes = 0, gpu1_bytes = 0;
    int gpu0_tensors = 0, gpu1_tensors = 0;
    int gpu0_layers = 0, gpu1_layers = 0;
};

/// Maps both shards and indexes every tensor this engine consumes. No device traffic yet, so the
/// tensor inventory can be dumped and checked before a single byte is uploaded.
inline bool model_host_load(const std::string& shard1, const std::string& shard2, ModelHost& m,
                            std::string& err) {
    static Shard s1, s2;
    s1.close();
    s2.close();
    if (!s1.open(shard1, err)) return false;
    if (!shard2.empty() && !s2.open(shard2, err)) return false;

    auto grab = [&](const std::string& name, HostTensor& out, bool required) -> bool {
        const GgufTensor* t = s1.find(name.c_str());
        if (!t) {
            if (required) err = "missing tensor: " + name;
            return !required;
        }
        out.ptr = s1.base() + s1.data_offset() + t->offset;
        out.type = t->type;
        out.ne[0] = t->dims.size() > 0 ? (int64_t)t->dims[0] : 1;
        out.ne[1] = t->dims.size() > 1 ? (int64_t)t->dims[1] : 1;
        out.ne[2] = t->dims.size() > 2 ? (int64_t)t->dims[2] : 1;
        out.bytes = t->bytes;
        const int64_t rb = out.row_bytes();
        if (rb <= 0 || rb * out.rows() != (int64_t)t->bytes) {
            char buf[256];
            std::snprintf(buf, sizeof buf,
                          "byte count mismatch for %s: type %s ne0 %lld rows %lld -> %lld B, "
                          "header says %llu B",
                          name.c_str(), gx::type_name(t->type), (long long)out.ne[0],
                          (long long)out.rows(), (long long)(rb * out.rows()),
                          (unsigned long long)t->bytes);
            err = buf;
            return false;
        }
        return true;
    };

    if (!grab("token_embd.weight", m.token_embd, true)) return false;
    if (!grab("output.weight", m.output, true)) return false;
    if (!grab("output_hc_norm.weight", m.o_hc_norm, true)) return false;
    if (!grab("output_hc_down.weight", m.o_hc_down, true)) return false;
    if (!grab("output_hc_up.weight", m.o_hc_up, true)) return false;

    m.layers.assign(48, LayerHost{});
    static const char* kSuffix[] = {
#define GX_NAME(x) #x,
        GX_LAYER_TENSORS(GX_NAME)
#undef GX_NAME
    };
    static const bool kRequired[] = {
#define GX_REQ(x) false,
        GX_LAYER_TENSORS(GX_REQ)
#undef GX_REQ
    };
    constexpr int kNumNames = (int)(sizeof(kSuffix) / sizeof(kSuffix[0]));
    for (int L = 0; L < 48; ++L) {
        LayerHost& lh = m.layers[L];
        lh.is_qsa = ((L % 4) == 3);
        for (int i = 0; i < kNumNames; ++i) {
            char name[128];
            const char* sfx = kSuffix[i];
            // ssm_dt's tensor is "ssm_dt.bias", ssm_a's is "ssm_a" (no suffix),
            // every other one is ".weight".
            const char* tail = (std::strcmp(sfx, "ssm_dt") == 0) ? ".bias"
                             : (std::strcmp(sfx, "ssm_a") == 0) ? ""
                                                                 : ".weight";
            std::snprintf(name, sizeof name, "blk.%d.%s%s", L, sfx, tail);
            HostTensor* slot = nullptr;
#define GX_SLOT(x) if (std::strcmp(sfx, #x) == 0) slot = &lh.x;
            GX_LAYER_TENSORS(GX_SLOT)
#undef GX_SLOT
            if (!slot) {
                err = "internal: no slot for suffix";
                return false;
            }
            if (!grab(name, *slot, kRequired[i])) return false;
        }
    }

    if (!s2.path().empty()) {
        const GgufTensor* t = s2.find("per_layer_token_embd.weight");
        if (!t) {
            err = "shard 2 has no per_layer_token_embd.weight";
            return false;
        }
        m.ple_fd = s2.fd();   // Cache keeps its own descriptor below
        m.ple_tensor_off = s2.data_offset() + t->offset;
        if ((int64_t)t->dims.size() < 2 || (int64_t)t->dims[0] != ple::kHeadDim) {
            err = "PLE table row is not 160 values wide";
            return false;
        }
        if (gx::row_bytes(t->type, (int64_t)t->dims[0]) != ple::kRowBytes) {
            err = "PLE table row is not 90 bytes (IQ4_NL 5 x 18)";
            return false;
        }
    }
    return true;
}

#if GX_HIP_AVAILABLE
// ---------------------------------------------------------------- upload
struct Uploader {
    int dev = -1;
    uint64_t bytes = 0;
    int tensors = 0;

    bool init(int device, std::string& err) {
        dev = device;
        hipError_t e = hipSetDevice(dev);
        if (e != hipSuccess) {
            err = std::string("hipSetDevice: ") + hipGetErrorString(e);
            return false;
        }
        return true;
    }
    bool up(const HostTensor& h, DevTensor& d, std::string& err) {
        d = DevTensor{};
        if (!h.ok()) return true;
        d.type = h.type;
        d.ne0 = h.ne[0];
        d.ne1 = h.ne[1];
        d.ne2 = h.ne[2];
        d.rb = h.row_bytes();
        if (hipSetDevice(dev) != hipSuccess) {
            err = "hipSetDevice failed";
            return false;
        }
        if (hipMalloc(&d.p, (size_t)h.bytes) != hipSuccess) {
            char buf[160];
            std::snprintf(buf, sizeof buf, "hipMalloc %llu B failed on gpu%d",
                          (unsigned long long)h.bytes, dev);
            err = buf;
            return false;
        }
        if (hipMemcpy(d.p, h.ptr, (size_t)h.bytes, hipMemcpyHostToDevice) != hipSuccess) {
            err = "hipMemcpy H2D failed";
            return false;
        }
        bytes += h.bytes;
        ++tensors;
        return true;
    }
};

/// Uploads every consumed tensor to the device that owns its layer (0..23 -> dev0, 24..47 -> dev1).
inline bool model_upload(const ModelHost& m, int dev0, int dev1, std::vector<LayerDev>& dl,
                         DevTensor& token_embd, DevTensor& output, DevTensor& o_hc_norm,
                         DevTensor& o_hc_down, DevTensor& o_hc_up, LoadStats& st,
                         std::string& err) {
    Uploader a, b;
    if (!a.init(dev0, err) || !b.init(dev1, err)) return false;
    if (!a.up(m.token_embd, token_embd, err)) return false;
    // The final head runs on dev1, so output_hc_* all belong there.
    if (!b.up(m.o_hc_norm, o_hc_norm, err)) return false;
    if (!b.up(m.o_hc_down, o_hc_down, err)) return false;
    if (!b.up(m.o_hc_up, o_hc_up, err)) return false;
    if (!b.up(m.output, output, err)) return false;

    dl.assign(48, LayerDev{});
    for (int L = 0; L < 48; ++L) {
        Uploader& u = (L < 24) ? a : b;
        const LayerHost& lh = m.layers[L];
        LayerDev& ld = dl[L];
        ld.is_qsa = lh.is_qsa;
#define GX_UP(x) if (!u.up(lh.x, ld.x, err)) return false;
        GX_LAYER_TENSORS(GX_UP)
#undef GX_UP
        if (L < 24) ++st.gpu0_layers; else ++st.gpu1_layers;
    }
    st.gpu0_bytes = a.bytes;
    st.gpu1_bytes = b.bytes;
    st.gpu0_tensors = a.tensors;
    st.gpu1_tensors = b.tensors;
    return true;
}

inline void model_free(std::vector<LayerDev>& dl, std::vector<DevTensor*> top) {
    for (auto* t : top)
        if (t->p) { hipFree(t->p); t->p = nullptr; }
    for (auto& ld : dl) {
#define GX_FREE(x) if (ld.x.p) { hipFree(ld.x.p); ld.x.p = nullptr; }
        GX_LAYER_TENSORS(GX_FREE)
#undef GX_FREE
    }
}

inline void report_free_vram(const char* tag, int dev) {
    hipSetDevice(dev);
    size_t fr = 0, tot = 0;
    hipMemGetInfo(&fr, &tot);
    std::printf("  %s gpu%d free %.2f GiB / %.2f GiB\n", tag, dev, fr / 1073741824.0,
                tot / 1073741824.0);
}

#endif  // GX_HIP_AVAILABLE

}  // namespace gx
