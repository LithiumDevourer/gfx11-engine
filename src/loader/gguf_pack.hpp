// gguf_pack.hpp - zero-copy metadata readers for the two on-disk formats this engine serves from:
//   1. GGUF (the quantized checkpoint shards), and
//   2. the Strata ".pack" directory (index.txt + dense.bin), which carries the unquantized tensors
//      and the arena layout for them.
//
// Both readers are header-only, allocation-light, and never mmap the tensor data: they read exactly the
// bytes a loader needs to plan its residency and then stop.  The engine's device side opens the tensor
// bodies itself (mmap for dense.bin, positioned pread for the expert blobs).
//
// Layout facts encoded here are the authoritative ones from the Strata sources:
//   - index.txt header: "# align <A> pool <P> tensors <T>"      (core/weights.cpp:106, :190)
//   - index.txt row:    19 space-separated fields                (core/weights.cpp:198-207)
//   - GGUF header:      magic "GGUF", version, n_kv, n_tensors, then KV pairs, then tensor infos.
#pragma once

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <map>
#include <string>
#include <vector>

namespace gx {

// ---------------------------------------------------------------------------- ggml block geometry
// The block geometry of every type this model's packs use.  Verified against the on-disk headers:
// Q2_0 (121,056,133,120 elements) is exactly 34,047,037,440 bytes at 72 B / 256 elements.
struct TypeInfo {
    const char* name;
    uint32_t    block_elems;
    uint32_t    block_bytes;
};

static constexpr uint32_t GGML_TYPE_MXFP4 = 39;

inline const TypeInfo* type_info(uint32_t t) {
    static const TypeInfo k[] = {
        // id, name, elems per block, bytes per block
        {nullptr, 0, 0},                 // 0 F32 handled below
    };
    (void)k;
    static const TypeInfo table[] = {
        {"F32",     1,   4},   {"F16",     1,   2},   {"Q4_0",    32,  18},  {"Q4_1",    32,  20},
        {"?",       0,   0},   {"?",       0,   0},   {"Q5_0",    32,  22},  {"Q5_1",    32,  24},
        {"Q8_0",    32,  34},  {"Q8_1",    32,  40},  {"Q2_K",   256,  84},  {"Q3_K",   256, 110},
        {"Q4_K",   256, 144},  {"Q5_K",   256, 176},  {"Q6_K",   256, 210},  {"Q8_K",   256, 292},
        {"IQ2_XXS",256,  66},  {"IQ2_XS", 256,  74},  {"IQ3_XXS",256,  98},  {"IQ1_S",  256,  50},
        {"IQ4_NL",  32,  18},  {"IQ3_S",  256, 110},  {"IQ2_S",  256,  82},  {"IQ4_XS", 256, 136},
        {"I8",       1,   1},  {"I16",      1,   2},  {"I32",      1,   4},  {"I64",      1,   8},
        {"F64",      1,   8},  {"IQ1_M",  256,  56},  {"BF16",     1,   2},  {"Q4_0_4_4",32,  18},
        {"Q4_0_4_8",32,   18}, {"Q4_0_8_8",32,  18},  {"TQ1_0",  256,  54},  {"TQ2_0",  256,  66},
    };
    if (t == 0) return &table[0];
    if (t < sizeof(table) / sizeof(table[0])) {
        const TypeInfo& v = table[t];
        return (v.name != nullptr && v.block_elems != 0) ? &v : nullptr;
    }
    // MXFP4 is GGML type id 39 (32 elements / 17 bytes: 1B UE8M0 exponent + 16B packed E2M1 nibbles).
    static const TypeInfo mxfp4 = {"MXFP4", 32, 17};
    if (t == GGML_TYPE_MXFP4) return &mxfp4;
    // Q2_0 is non-standard (this checkpoint family's own 2.25 bpw type) and sits at id 42.
    static const TypeInfo q2_0 = {"Q2_0", 256, 72};
    if (t == 42) return &q2_0;
    return nullptr;
}

inline uint64_t tensor_bytes(uint32_t type, const std::vector<uint64_t>& dims) {
    const TypeInfo* ti = type_info(type);
    if (ti == nullptr) return 0;
    uint64_t elems = 1;
    for (uint64_t d : dims) elems *= d;
    return (elems / ti->block_elems) * ti->block_bytes;
}

// ---------------------------------------------------------------------------- GGUF
struct GgufTensor {
    std::string          name;
    std::vector<uint64_t> dims;    // GGUF order: fastest-varying first
    uint32_t             type = 0;
    uint64_t             offset = 0;   // relative to the first tensor body
    uint64_t             bytes = 0;    // computed
};

// A metadata value, kept in the few shapes this model's header uses.
struct GgufValue {
    enum Kind { kU8, kI8, kU16, kI16, kU32, kI32, kU64, kI64, kF32, kF64, kBool, kString, kArray } kind = kU64;
    uint64_t                 u = 0;
    double                   f = 0;
    std::string              s;
    uint32_t                 elem_kind = 0;   // for kArray
    std::vector<GgufValue>   arr;
};

class GgufFile {
  public:
    std::string                path;
    uint64_t                   file_bytes = 0;
    uint64_t                   data_offset = 0;   // absolute file offset of the first tensor body
    uint32_t                   version = 0;
    std::vector<GgufTensor>    tensors;
    std::map<std::string, GgufValue> kv;

    const GgufValue* find(const std::string& k) const {
        auto it = kv.find(k);
        return it == kv.end() ? nullptr : &it->second;
    }
    int64_t get_i64(const std::string& k, int64_t dflt = 0) const {
        const GgufValue* v = find(k);
        return v == nullptr ? dflt : (int64_t)(v->kind == GgufValue::kF32 || v->kind == GgufValue::kF64
                                                   ? (int64_t)v->f
                                                   : (int64_t)v->u);
    }
    double get_f64(const std::string& k, double dflt = 0) const {
        const GgufValue* v = find(k);
        return v == nullptr ? dflt : (v->kind == GgufValue::kF32 || v->kind == GgufValue::kF64 ? v->f : (double)v->u);
    }
    std::string get_str(const std::string& k, const std::string& dflt = "") const {
        const GgufValue* v = find(k);
        return (v != nullptr && v->kind == GgufValue::kString) ? v->s : dflt;
    }
    bool get_i64_array(const std::string& k, std::vector<int64_t>& out) const {
        const GgufValue* v = find(k);
        if (v == nullptr || v->kind != GgufValue::kArray) return false;
        out.clear();
        out.reserve(v->arr.size());
        for (const auto& elem : v->arr) {
            out.push_back((elem.kind == GgufValue::kF32 || elem.kind == GgufValue::kF64)
                              ? (int64_t)elem.f
                              : (int64_t)elem.u);
        }
        return true;
    }
    size_t get_array_len(const std::string& k) const {
        const GgufValue* v = find(k);
        return (v != nullptr && v->kind == GgufValue::kArray) ? v->arr.size() : 0u;
    }

    bool parse(std::string& err) {
        std::FILE* f = std::fopen(path.c_str(), "rb");
        if (f == nullptr) { err = "cannot open " + path; return false; }
        std::fseek(f, 0, SEEK_END);
        file_bytes = (uint64_t)std::ftell(f);
        std::fseek(f, 0, SEEK_SET);

        uint32_t magic = 0;
        uint64_t n_kv = 0, n_tensors = 0;
        if (!read(f, &magic) || magic != 0x46554747u /* "GGUF" little-endian */) {
            err = "bad GGUF magic in " + path; std::fclose(f); return false;
        }
        if (!read(f, &version) || !read(f, &n_tensors) || !read(f, &n_kv)) {
            err = "short GGUF header in " + path; std::fclose(f); return false;
        }
        for (uint32_t i = 0; i < n_kv; ++i) {
            std::string k;
            uint32_t vtype = 0;
            if (!read_str(f, k) || !read(f, &vtype)) { err = "bad GGUF KV header"; std::fclose(f); return false; }
            GgufValue v;
            if (!read_value(f, vtype, v, err)) { std::fclose(f); return false; }
            kv.emplace(std::move(k), std::move(v));
        }
        tensors.reserve((size_t)n_tensors);
        for (uint64_t i = 0; i < n_tensors; ++i) {
            GgufTensor t;
            uint32_t n_dims = 0;
            if (!read_str(f, t.name) || !read(f, &n_dims)) { err = "bad tensor info"; std::fclose(f); return false; }
            t.dims.resize(n_dims);
            for (uint32_t d = 0; d < n_dims; ++d)
                if (!read(f, &t.dims[d])) { err = "bad tensor dims"; std::fclose(f); return false; }
            if (!read(f, &t.type) || !read(f, &t.offset)) { err = "bad tensor tail"; std::fclose(f); return false; }
            t.bytes = tensor_bytes(t.type, t.dims);
            tensors.push_back(std::move(t));
        }
        {
            // The tensor bodies start at the header end, padded to general.alignment.
            uint64_t a = (uint64_t)get_i64("general.alignment", 32);
            if (a == 0) a = 32;
            const long pos = std::ftell(f);
            data_offset = pos < 0 ? 0 : (((uint64_t)pos + a - 1) / a) * a;
        }
        std::fclose(f);
        return true;
    }

    uint64_t tensor_total_bytes() const {
        uint64_t n = 0;
        for (const auto& t : tensors) n += t.bytes;
        return n;
    }
    uint64_t tensor_elements() const {
        uint64_t n = 0;
        for (const auto& t : tensors) {
            uint64_t e = 1;
            for (uint64_t d : t.dims) e *= d;
            n += e;
        }
        return n;
    }
    // data_offset: where the first tensor body starts (the header is padded to general.alignment).
    static uint64_t alignment() { return 32; }

  private:
    template <typename T>
    static bool read(std::FILE* f, T* v) { return std::fread(v, sizeof(T), 1, f) == 1; }
    static bool read_str(std::FILE* f, std::string& s) {
        uint64_t n = 0;
        if (!read(f, &n)) return false;
        if (n > (1u << 20)) return false;   // a metadata string, not a blob
        s.resize((size_t)n);
        return n == 0 || std::fread(&s[0], 1, (size_t)n, f) == n;
    }
    static bool read_value(std::FILE* f, uint32_t vtype, GgufValue& v, std::string& err) {
        switch (vtype) {
            case 0: v.kind = GgufValue::kU8;  { uint8_t x;  if (!read(f, &x)) return bad(err); v.u = x; return true; }
            case 1: v.kind = GgufValue::kI8;  { int8_t x;   if (!read(f, &x)) return bad(err); v.u = (uint64_t)(int64_t)x; return true; }
            case 2: v.kind = GgufValue::kU16; { uint16_t x; if (!read(f, &x)) return bad(err); v.u = x; return true; }
            case 3: v.kind = GgufValue::kI16; { int16_t x;  if (!read(f, &x)) return bad(err); v.u = (uint64_t)(int64_t)x; return true; }
            case 4: v.kind = GgufValue::kU32; { uint32_t x; if (!read(f, &x)) return bad(err); v.u = x; return true; }
            case 5: v.kind = GgufValue::kI32; { int32_t x;  if (!read(f, &x)) return bad(err); v.u = (uint64_t)(int64_t)x; return true; }
            case 6: v.kind = GgufValue::kF32; { float x;    if (!read(f, &x)) return bad(err); v.f = x; return true; }
            case 7: v.kind = GgufValue::kBool; { uint8_t x; if (!read(f, &x)) return bad(err); v.u = x; return true; }
            case 8: v.kind = GgufValue::kString; return read_str(f, v.s) || bad(err);
            case 9: v.kind = GgufValue::kArray; {
                if (!read(f, &v.elem_kind)) return bad(err);
                uint64_t n = 0;
                if (!read(f, &n)) return bad(err);
                if (n > (1u << 24)) return bad(err);
                v.arr.resize((size_t)n);
                for (uint64_t i = 0; i < n; ++i)
                    if (!read_value(f, v.elem_kind, v.arr[(size_t)i], err)) return false;
                return true;
            }
            case 10: v.kind = GgufValue::kU64; { uint64_t x; if (!read(f, &x)) return bad(err); v.u = x; return true; }
            case 11: v.kind = GgufValue::kI64; { int64_t x;  if (!read(f, &x)) return bad(err); v.u = (uint64_t)x; return true; }
            case 12: v.kind = GgufValue::kF64; { double x;   if (!read(f, &x)) return bad(err); v.f = x; return true; }
            default: err = "unknown GGUF value type"; return false;
        }
    }
    static bool bad(std::string& err) { err = "truncated GGUF metadata"; return false; }
};

// Parsed Mistral 5 Nano (`general.architecture == "nemochonk"`) GGUF metadata summary.
struct NemoChonkGgufMeta {
    std::string arch;
    std::string tokenizer_pre;
    std::string router_bias_space = "score";
    int64_t     block_count       = 0;
    int64_t     embedding_length  = 0;
    int64_t     expert_count      = 0;
    int64_t     moe_latent_size   = 0;
    int64_t     vocab_size        = 0;
    double      expert_weights_scale = 3.16;
    double      rms_eps           = 1e-5;
    double      layer_norm_eps    = 1e-6;
    std::vector<int64_t> head_count_kv;
    std::vector<int64_t> feed_forward_length;
    std::vector<int64_t> expert_feed_forward_length;
};

inline bool parse_nemochonk_gguf_meta(const GgufFile& g, NemoChonkGgufMeta& out, std::string& err) {
    out = NemoChonkGgufMeta{};
    out.arch = g.get_str("general.architecture", "");
    if (out.arch != "nemochonk") {
        err = "expected general.architecture=nemochonk, got '" + out.arch + "'";
        return false;
    }
    out.tokenizer_pre        = g.get_str("tokenizer.ggml.pre", "tekken-num3");
    out.router_bias_space    = g.get_str("nemochonk.router_bias_space", "score");
    out.block_count          = g.get_i64("nemochonk.block_count", 40);
    out.embedding_length     = g.get_i64("nemochonk.embedding_length", 3072);
    out.expert_count         = g.get_i64("nemochonk.expert_count", 512);
    out.moe_latent_size      = g.get_i64("nemochonk.moe_latent_size", 768);
    out.expert_weights_scale = g.get_f64("nemochonk.expert_weights_scale", 3.16);
    out.rms_eps              = g.get_f64("nemochonk.attention.layer_norm_rms_epsilon", 1e-5);
    out.layer_norm_eps       = g.get_f64("nemochonk.attention.layer_norm_epsilon", 1e-6);
    out.vocab_size           = (int64_t)g.get_array_len("tokenizer.ggml.tokens");
    if (out.vocab_size <= 0) {
        for (const auto& t : g.tensors) {
            if ((t.name == "output.weight" || t.name == "token_embd.weight") && t.dims.size() >= 2) {
                out.vocab_size = (int64_t)t.dims[1];
                break;
            }
        }
    }
    (void)g.get_i64_array("nemochonk.attention.head_count_kv", out.head_count_kv);
    (void)g.get_i64_array("nemochonk.feed_forward_length", out.feed_forward_length);
    (void)g.get_i64_array("nemochonk.expert_feed_forward_length", out.expert_feed_forward_length);
    return true;
}

// Parsed DeepSeek-V4.1-Flash-1214 (`general.architecture == "deepseek41"`) GGUF metadata summary.
struct Dsv41GgufMeta {
    std::string arch;
    std::string tokenizer_pre;
    int64_t     block_count                = 40;
    int64_t     embedding_length           = 5120;
    int64_t     expert_count               = 384;
    int64_t     expert_used_count          = 6;
    int64_t     expert_ffn_length          = 2304;
    int64_t     shared_ffn_length          = 2304;
    int64_t     head_count                 = 64;
    int64_t     head_count_kv              = 1;
    int64_t     q_lora_rank                = 1280;
    int64_t     o_groups                   = 8;
    int64_t     o_lora_rank                = 1024;
    int64_t     sliding_window             = 128;
    int64_t     cand_source_layer          = 20;
    int64_t     cand_topk_blocks           = 2048;
    int64_t     cand_block_size            = 8;
    int64_t     vocab_size                 = 129280;
    double      expert_weights_scale       = 1.5;
    double      rms_eps                    = 1e-20;
    double      swiglu_limit               = 10.0;
    double      rope_freq_base             = 10000.0;
    double      compress_rope_freq_base    = 160000.0;
    double      yarn_factor                = 16.0;
    int64_t     yarn_orig_ctx              = 65536;
    std::vector<int64_t> kv_source_layers;
    std::vector<int64_t> idx_source_layers;
    std::vector<int64_t> compress_ratios;
    std::vector<int64_t> engram_layers;
};

inline bool parse_dsv41_gguf_meta(const GgufFile& g, Dsv41GgufMeta& out, std::string& err) {
    out = Dsv41GgufMeta{};
    out.arch = g.get_str("general.architecture", "");
    if (out.arch != "deepseek41") {
        err = "expected general.architecture=deepseek41, got '" + out.arch + "'";
        return false;
    }
    out.tokenizer_pre           = g.get_str("tokenizer.ggml.pre", "deepseek-v3");
    out.block_count             = g.get_i64("deepseek41.block_count", 40);
    out.embedding_length        = g.get_i64("deepseek41.embedding_length", 5120);
    out.expert_count            = g.get_i64("deepseek41.expert_count", 384);
    out.expert_used_count       = g.get_i64("deepseek41.expert_used_count", 6);
    out.expert_ffn_length       = g.get_i64("deepseek41.expert_feed_forward_length", 2304);
    out.shared_ffn_length       = g.get_i64("deepseek41.expert_shared_feed_forward_length", 2304);
    out.head_count              = g.get_i64("deepseek41.attention.head_count", 64);
    out.head_count_kv           = g.get_i64("deepseek41.attention.head_count_kv", 1);
    out.q_lora_rank             = g.get_i64("deepseek41.attention.q_lora_rank", 1280);
    out.o_groups                = g.get_i64("deepseek41.attention.o_groups", 8);
    out.o_lora_rank             = g.get_i64("deepseek41.attention.o_lora_rank", 1024);
    out.sliding_window          = g.get_i64("deepseek41.attention.sliding_window", 128);
    out.cand_source_layer       = g.get_i64("deepseek41.indexer.candidate_source_layer", 20);
    out.cand_topk_blocks        = g.get_i64("deepseek41.indexer.candidate_top_k_blocks", 2048);
    out.cand_block_size         = g.get_i64("deepseek41.indexer.candidate_block_size", 8);
    out.expert_weights_scale    = g.get_f64("deepseek41.expert_weights_scale", 1.5);
    out.rms_eps                 = g.get_f64("deepseek41.attention.layer_norm_rms_epsilon", 1e-20);
    out.swiglu_limit            = g.get_f64("deepseek41.swiglu_clamp_limit", 10.0);
    out.rope_freq_base          = g.get_f64("deepseek41.rope.freq_base", 10000.0);
    out.compress_rope_freq_base = g.get_f64("deepseek41.compress_rope_freq_base", 160000.0);
    out.yarn_factor             = g.get_f64("deepseek41.rope.scaling.factor", 16.0);
    out.yarn_orig_ctx           = g.get_i64("deepseek41.rope.scaling.original_context_length", 65536);
    out.vocab_size              = (int64_t)g.get_array_len("tokenizer.ggml.tokens");
    if (out.vocab_size <= 0) {
        for (const auto& t : g.tensors) {
            if ((t.name == "output.weight" || t.name == "token_embd.weight") && t.dims.size() >= 2) {
                out.vocab_size = (int64_t)t.dims[1];
                break;
            }
        }
    }
    if (out.vocab_size <= 0) out.vocab_size = 129280;
    (void)g.get_i64_array("deepseek41.kv_source_layers", out.kv_source_layers);
    (void)g.get_i64_array("deepseek41.indexer.source_layers", out.idx_source_layers);
    (void)g.get_i64_array("deepseek41.compress_ratios", out.compress_ratios);
    (void)g.get_i64_array("deepseek41.engram.layer_ids", out.engram_layers);
    return true;
}

// ---------------------------------------------------------------------------- Strata .pack index
struct PackRow {
    std::string name;
    int         file = 0;        // 0 = dense.bin, 1 = experts.bin
    int         kind = 0;        // 0 quantized/native, 2 F32, 4 BF16 (raw16), 5 F16
    uint64_t    src_off = 0, src_bytes = 0, dst_off = 0, dst_bytes = 0;
    uint64_t    ne0 = 0, ne1 = 0;
    int         code_bits = 0, code_bias = 0, group_elems = 0, codebook = 0, has_offset = 0;
    uint64_t    codes_bytes = 0, scales_bytes = 0, offset_bytes = 0, scales_fp16 = 0;
    int         act_kind = 0;
};

struct PackIndex {
    uint64_t             align = 0, pool = 0, tensors = 0;
    std::vector<PackRow> rows;

    bool parse(const std::string& path, std::string& err) {
        std::FILE* f = std::fopen(path.c_str(), "rb");
        if (f == nullptr) { err = "cannot open " + path; return false; }
        char line[4096];
        // The file opens with free-form comment lines; the header is the "# align <A> pool <P> tensors <T>"
        // line among them (core/weights.cpp:106 skips to it the same way).
        bool have_header = false;
        while (std::fgets(line, sizeof line, f) != nullptr) {
            if (std::sscanf(line, "# align %llu pool %llu tensors %llu", (unsigned long long*)&align,
                            (unsigned long long*)&pool, (unsigned long long*)&tensors) == 3) {
                have_header = true;
                break;
            }
        }
        if (!have_header) { err = "index.txt: no '# align ... pool ... tensors ...' header"; std::fclose(f); return false; }
        while (std::fgets(line, sizeof line, f) != nullptr) {
            if (line[0] == '#' || line[0] == '\n') continue;
            PackRow r;
            char nm[256];
            const int n = std::sscanf(line,
                "%255s %d %d %llu %llu %llu %llu %llu %llu %d %d %d %d %d %llu %llu %llu %llu %d",
                nm, &r.file, &r.kind, (unsigned long long*)&r.src_off, (unsigned long long*)&r.src_bytes,
                (unsigned long long*)&r.dst_off, (unsigned long long*)&r.dst_bytes, (unsigned long long*)&r.ne0,
                (unsigned long long*)&r.ne1, &r.code_bits, &r.code_bias, &r.group_elems, &r.codebook,
                &r.has_offset, (unsigned long long*)&r.codes_bytes, (unsigned long long*)&r.scales_bytes,
                (unsigned long long*)&r.offset_bytes, (unsigned long long*)&r.scales_fp16, &r.act_kind);
            if (n != 19) {
                err = "index.txt: a row did not parse as 19 fields";
                std::fclose(f);
                return false;
            }
            r.name = nm;
            rows.push_back(std::move(r));
        }
        std::fclose(f);
        return true;
    }
    // The arena the rows actually need: dst extents aligned up, i.e. what pool_bytes() recomputes.
    uint64_t used_bytes() const {
        uint64_t hi = 0;
        for (const auto& r : rows) {
            if (r.file != 0) continue;
            uint64_t end = r.dst_off + r.dst_bytes;
            if (end > hi) hi = end;
        }
        return hi;
    }
    uint64_t sum_dst_bytes(int file) const {
        uint64_t n = 0;
        for (const auto& r : rows) if (r.file == file) n += r.dst_bytes;
        return n;
    }
};

}  // namespace gx
