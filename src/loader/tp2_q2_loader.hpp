// TP2 sharded real-weight loader for the Qwen3.8-Flash-Next Q2_0 pack (§44.5).
//
// Pure host code: it turns the mmapped GGUF into per-card, device-ready byte blobs
// with exactly the layouts the fast decode kernels read.  No HIP calls in here, so
// tests/test_tp2_shard.cpp can link it with plain g++ and validate every shard map
// and every repack in seconds instead of a 20-minute weight upload.
//
// SHARDING (both ranks keep identical copies of everything that must stay
// bit-identical; only matmul K/M dims are split):
//
//   GDN (36 layers)   q/k heads 8 per rank, v heads {h : (h%16)/8 == rank}
//                     -> local qkv 5120 rows, gate 3072 rows, ssm_out K 3072,
//                        alpha/beta/a/dt 24 rows, conv 5120 channels
//   QSA (12 layers)   kv head = rank; q heads [12r, 12r+12) -> qg 6144 rows,
//                     k/v 256 rows, attn_output K 3072
//   MoE (48 layers)   experts e%2 == rank (256 local), shared expert ff half
//   head              output.weight rows [r*124160, +124160)
//
// Everything else (HC projections + norms + inject, routers, 1-D norms, PLE
// projections, final HC mixer) is replicated on both cards.
//
// TARGET LAYOUTS
//   q4soa  Q4_0 as structure-of-arrays: codes[rows][cols/2] (16 B per 32 values,
//          low nibble = even element) followed by scales[rows][cols/32] (f16).
//          Matches the §44.3 wave-32 uint4 pattern: 128-bit aligned code loads.
//   q2soa  Q2_0 SoA: codes[rows][cols/4] (16 B per 64 values, 4 codes/byte)
//          followed by scales[rows][cols/64] (f16).  LOSSLESS permutation of the
//          on-disk 18-byte blocks - no requantisation of any expert.
//   native rows are copied verbatim (Q5_K head, BF16, F32, F16 transposed conv).
#pragma once

#include <cstdint>
#include <cstring>
#include <cstdio>
#include <cmath>
#include <string>
#include <vector>
#include <thread>
#include <algorithm>

#include "loader/q2_model_loader.hpp"   // gx::Shard, gx::GgufTensor
#include "common/quant_all.hpp"
#include "common/quant_q2_0.hpp"        // gx::float_to_half_bits
#include "common/iq_decode.hpp"
#include "common/model_spec.hpp"

namespace gx {
namespace tp2 {

// ---------------------------------------------------------------- geometry (aliased to gx::ActiveSpec)
static constexpr int kLayers = gx::ActiveSpec::kLayers;
static constexpr int kEmbd = gx::ActiveSpec::kEmbd;
static constexpr int kHc = gx::ActiveSpec::kHc;
static constexpr int kD = gx::ActiveSpec::kD;                    // 10240 (concatenated HC width)
static constexpr int kLR = gx::ActiveSpec::kLR;                  // HC low rank
static constexpr int kQHeads = gx::ActiveSpec::kQsaQHeads;
static constexpr int kKvHeads = gx::ActiveSpec::kQsaKvHeads;
static constexpr int kHeadDim = gx::ActiveSpec::kQsaHeadDim;
static constexpr int kQkHeads = gx::ActiveSpec::kGdnQkHeads;     // GDN q/k heads
static constexpr int kVHeads = gx::ActiveSpec::kGdnVHeads;       // GDN v heads
static constexpr int kSsmState = gx::ActiveSpec::kGdnHeadDim;
static constexpr int kExperts = gx::ActiveSpec::kNExperts;
static constexpr int kLocExp = gx::ActiveSpec::kLocExp;          // experts per rank
static constexpr int kTopK = gx::ActiveSpec::kTopK;
static constexpr int kFfn = gx::ActiveSpec::kFfn;
static constexpr int kShLoc = gx::ActiveSpec::kShLoc;            // shared-expert ff half width
static constexpr int kNVocab = gx::ActiveSpec::kVocab;
static constexpr int kHeadRowsLoc = gx::ActiveSpec::kHeadRowsLoc;// 124160
static constexpr int kGdnQkvLoc = gx::ActiveSpec::kGdnQkvLoc;    // 1024 q + 1024 k + 3072 v
static constexpr int kGdnGateLoc = gx::ActiveSpec::kGdnGateLoc;  // 24 v heads x 128
static constexpr int kQsaQLoc = gx::ActiveSpec::kQsaQLoc;        // 12 q heads x 512
static constexpr int kQsaOutKLoc = gx::ActiveSpec::kQsaOutKLoc;  // 12 q heads x 256
static constexpr int kExpertMatBytes = gx::ActiveSpec::kExpertMatBytesQ2;
static constexpr int kExpertBytes = gx::ActiveSpec::kExpertBytesQ2;

// ---------------------------------------------------------------- byte sizes
inline size_t q4soa_bytes(int64_t rows, int64_t cols) {
    return (size_t)rows * (size_t)(cols / 2) + (size_t)rows * (size_t)(cols / 32) * 2u;
}
inline size_t q2soa_bytes(int64_t rows, int64_t cols) {
    return (size_t)rows * (size_t)(cols / 4) + (size_t)rows * (size_t)(cols / 64) * 2u;
}

// ---------------------------------------------------------------- tiny threads
template <class Fn>
inline void parallel_for(int64_t n, int nthreads, Fn fn) {
    if (nthreads < 1) nthreads = 1;
    if (nthreads > n) nthreads = (int)n;
    if (nthreads <= 1) { fn((int64_t)0, n); return; }
    std::vector<std::thread> th;
    th.reserve((size_t)nthreads);
    for (int t = 0; t < nthreads; ++t) {
        const int64_t b = (int64_t)((n * t) / nthreads), e = (int64_t)((n * (t + 1)) / nthreads);
        th.emplace_back([b, e, &fn]() { fn(b, e); });
    }
    for (auto& x : th) x.join();
}

// ---------------------------------------------------------------- index maps
// GDN local qkv row -> global attn_qkv row (of 10240).
//   local [0,1024)    q, head rank*8 + j
//   local [1024,2048) k, head rank*8 + j
//   local [2048,5120) v, local v index lv = g*8 + j  ->  global head 16*g + 8*rank + j
// local v index lv (0..kLocVHeads-1) -> global v head (0..kVHeads-1)
GX_HD inline int gdn_vhead(int rank, int lv) {
    if constexpr (gx::ActiveSpec::kTP == 1) return lv;
    constexpr int kLQ = gx::ActiveSpec::kLocQkHeads;
    return kQkHeads * (lv / kLQ) + kLQ * rank + (lv % kLQ);
}
inline int64_t gdn_qkv_row(int rank, int64_t lrow) {
    constexpr int64_t kQSpan = (int64_t)gx::ActiveSpec::kLocQkHeads * kSsmState;
    constexpr int64_t kGlobalQSpan = (int64_t)kQkHeads * kSsmState;
    if (lrow < kQSpan) {
        const int j = (int)(lrow / kSsmState);
        return (int64_t)(rank * gx::ActiveSpec::kLocQkHeads + j) * kSsmState + (lrow % kSsmState);
    }
    if (lrow < 2 * kQSpan) {
        const int64_t t = lrow - kQSpan;
        const int j = (int)(t / kSsmState);
        return kGlobalQSpan + (int64_t)(rank * gx::ActiveSpec::kLocQkHeads + j) * kSsmState + (t % kSsmState);
    }
    const int64_t t = lrow - 2 * kQSpan;
    const int lv = (int)(t / kSsmState);
    return 2 * kGlobalQSpan + (int64_t)gdn_vhead(rank, lv) * kSsmState + (t % kSsmState);
}

// ---------------------------------------------------------------- requantisers
// Q4_0 in the §44.3 SoA layout.  ggml convention: d = signed-extreme / -8, code =
// round(x/d + 8) clamped to [0,15], value = d*(code-8).
// §44.9 FIX: the nibble ORDER must be ggml's (byte i holds values i and i+16, low nibble =
// lower index) because that is what q4soa_gemv_kernel / k_gemv_q4soa_lds decode: part = lane&3
// picks the byte half (part&1)*8 .. and the nibble half (part&2)?4:0, and the value index is
// then 16*(part>>1) + 8*(part&1) + k.  The old interleaved packing (byte i = values 2i, 2i+1)
// scrambled every Q4_0 SoA blob, which is why §44.7 measured "8% weight error, r_all cos 0.779"
// and the dense projections were left in their native types.
inline void quant_q4_0_block(const float* x, uint8_t* codes16, uint16_t* scale) {
    float amax = 0.0f, ext = 0.0f;
    for (int i = 0; i < 32; ++i) {
        const float a = fabsf(x[i]);
        if (a > amax) { amax = a; ext = x[i]; }
    }
    float d = ext / -8.0f;
    if (!(d != 0.0f) || !std::isfinite(d)) d = -1.0f / 8192.0f;   // all-zero block
    const float id = 1.0f / d;
    *scale = gx::float_to_half_bits(d);
    for (int i = 0; i < 16; ++i) {
        int q0 = (int)lrintf(x[i] * id + 8.0f);
        int q1 = (int)lrintf(x[i + 16] * id + 8.0f);
        q0 = q0 < 0 ? 0 : (q0 > 15 ? 15 : q0);
        q1 = q1 < 0 ? 0 : (q1 > 15 ? 15 : q1);
        codes16[i] = (uint8_t)(q0 | (q1 << 4));
    }
}

// Pack rows of a row-major quantised tensor into Q4_0 SoA.  `rowmap` gives the
// global row of each local row (nullptr = identity); `nrows` rows are produced.
inline bool pack_q4soa(const uint8_t* src, uint32_t type, int64_t ne0,
                       const int64_t* rowmap, int64_t nrows,
                       std::vector<uint8_t>& out, std::string& err, int nthreads = 0) {
    if (nthreads <= 0) nthreads = gx::default_host_threads();
    const int64_t rb = gx::row_bytes(type, ne0);
    if (!src) { err = "pack_q4soa: null source"; return false; }
    if (rb < 0 || (ne0 % 32) != 0) {
        err = "pack_q4soa: unsupported row shape"; return false;
    }
    const size_t codes_per_row = (size_t)(ne0 / 2);
    const size_t nsc = (size_t)(ne0 / 32);
    out.assign(q4soa_bytes(nrows, ne0), 0);
    uint8_t* codes = out.data();
    uint16_t* scales = (uint16_t*)(out.data() + (size_t)nrows * codes_per_row);
    parallel_for(nrows, nthreads, [&](int64_t b, int64_t e) {
        std::vector<float> rowbuf((size_t)ne0);
        for (int64_t i = b; i < e; ++i) {
            const int64_t g = rowmap ? rowmap[i] : i;
            if (!gx::dequant_row(type, src + (size_t)g * (size_t)rb, rowbuf.data(), ne0)) return;
            uint8_t* c = codes + (size_t)i * codes_per_row;
            uint16_t* s = scales + (size_t)i * nsc;
            for (size_t blk = 0; blk < nsc; ++blk)
                quant_q4_0_block(rowbuf.data() + blk * 32, c + blk * 16, s + blk);
        }
    });
    return true;
}

// Same, but keeping only a contiguous COLUMN window [c0, c0+nc) of each row and
// all `nrows` rows (used for the K-split of ssm_out / attn_output, whose rows are
// the output dim: ne0 = 6144, ne1 = 2560).
inline bool pack_q4soa_cols(const uint8_t* src, uint32_t type, int64_t ne0,
                            int64_t c0, int64_t nc, int64_t nrows,
                            std::vector<uint8_t>& out, std::string& err, int nthreads = 0) {
    if (nthreads <= 0) nthreads = gx::default_host_threads();
    const int64_t rb = gx::row_bytes(type, ne0);
    if (!src) { err = "pack_q4soa_cols: null source"; return false; }
    if (rb < 0 || (nc % 32) != 0 || c0 < 0 || c0 + nc > ne0) {
        err = "pack_q4soa_cols: unsupported window"; return false;
    }
    const size_t codes_per_row = (size_t)(nc / 2);
    const size_t nsc = (size_t)(nc / 32);
    out.assign(q4soa_bytes(nrows, nc), 0);
    uint8_t* codes = out.data();
    uint16_t* scales = (uint16_t*)(out.data() + (size_t)nrows * codes_per_row);
    parallel_for(nrows, nthreads, [&](int64_t b, int64_t e) {
        std::vector<float> rowbuf((size_t)ne0);
        for (int64_t i = b; i < e; ++i) {
            if (!gx::dequant_row(type, src + (size_t)i * (size_t)rb, rowbuf.data(), ne0)) return;
            const float* x = rowbuf.data() + c0;
            uint8_t* c = codes + (size_t)i * codes_per_row;
            uint16_t* s = scales + (size_t)i * nsc;
            for (size_t blk = 0; blk < nsc; ++blk)
                quant_q4_0_block(x + blk * 32, c + blk * 16, s + blk);
        }
    });
    return true;
}

// Same, but the kept columns are given as a list of 32-wide source blocks, so a
// K-dimension can be split in a permuted order (the GDN v-head split is not a
// contiguous window: rank 0 owns v heads {0..7, 16..23, 32..39}).
inline bool pack_q4soa_blocks(const uint8_t* src, uint32_t type, int64_t ne0,
                              const int64_t* blkmap, int64_t nblk, int64_t nrows,
                              std::vector<uint8_t>& out, std::string& err, int nthreads = 0) {
    if (nthreads <= 0) nthreads = gx::default_host_threads();
    const int64_t rb = gx::row_bytes(type, ne0);
    if (!src) { err = "pack_q4soa_blocks: null source"; return false; }
    if (rb < 0 || nblk <= 0) { err = "pack_q4soa_blocks: bad args"; return false; }
    const int64_t nc = nblk * 32;
    const size_t codes_per_row = (size_t)(nc / 2);
    const size_t nsc = (size_t)nblk;
    out.assign(q4soa_bytes(nrows, nc), 0);
    uint8_t* codes = out.data();
    uint16_t* scales = (uint16_t*)(out.data() + (size_t)nrows * codes_per_row);
    parallel_for(nrows, nthreads, [&](int64_t b, int64_t e) {
        std::vector<float> rowbuf((size_t)ne0);
        for (int64_t i = b; i < e; ++i) {
            if (!gx::dequant_row(type, src + (size_t)i * (size_t)rb, rowbuf.data(), ne0)) return;
            uint8_t* c = codes + (size_t)i * codes_per_row;
            uint16_t* s = scales + (size_t)i * nsc;
            for (size_t blk = 0; blk < (size_t)nblk; ++blk) {
                const int64_t sc = blkmap[blk];
                if (sc < 0 || (sc + 1) * 32 > ne0) return;
                quant_q4_0_block(rowbuf.data() + sc * 32, c + blk * 16, s + blk);
            }
        }
    });
    return true;
}

// Lossless Q2_0 -> SoA (rows of ne0 values, 64-value blocks).
inline void q2soa_pack_rows(const uint8_t* src, int64_t ne0, int64_t nrows, uint8_t* dst) {
    const int64_t nb = ne0 / 64;
    const size_t rb = (size_t)nb * 18u;
    const size_t codes_per_row = (size_t)(ne0 / 4);
    uint8_t* codes = dst;
    uint16_t* scales = (uint16_t*)(dst + (size_t)nrows * codes_per_row);
    for (int64_t i = 0; i < nrows; ++i) {
        const uint8_t* r = src + (size_t)i * rb;
        uint8_t* c = codes + (size_t)i * codes_per_row;
        uint16_t* s = scales + (size_t)i * (size_t)nb;
        for (int64_t b = 0; b < nb; ++b) {
            std::memcpy(c + b * 16, r + b * 18 + 2, 16);
            std::memcpy(s + b, r + b * 18, 2);
        }
    }
}

// ---------------------------------------------------------------- tensor refs
struct Ref {
    const uint8_t* p = nullptr;
    uint32_t type = 0;
    int64_t ne0 = 0, ne1 = 0, ne2 = 0;
    uint64_t bytes = 0;
    bool ok() const { return p != nullptr; }
};

inline Ref ref(const gx::Shard& sh, const char* name, std::string* err) {
    Ref r;
    const gx::GgufTensor* t = sh.find(name);
    if (!t) { if (err) *err = std::string("missing tensor ") + name; return r; }
    r.p = sh.data(name);
    r.type = t->type;
    r.ne0 = (int64_t)t->dims[0];
    r.ne1 = t->dims.size() > 1 ? (int64_t)t->dims[1] : 1;
    r.ne2 = t->dims.size() > 2 ? (int64_t)t->dims[2] : 1;
    r.bytes = t->bytes;
    if (!r.p && err) *err = std::string("null data for ") + name;
    return r;
}

// §44.17: a checkpoint may be split over an arbitrary number of GGUF files and a whole layer
// stack can live in any one of them (v3.1 UD-Q3_K_XL puts blk.38..47 experts in shard 3 and the
// PLE table in shard 4, while shard 1 carries metadata only).  `ShardSet` is the ordered list of
// open shards a lookup falls through, so nothing below hardcodes a shard count.
struct ShardSet {
    const gx::Shard* s[8] = {nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr};
    int n = 0;
    const char* paths[8] = {nullptr};
    bool add(const gx::Shard* sh) {
        if (!sh || n >= 8) return false;
        s[n] = sh;
        paths[n] = sh->path().c_str();
        ++n;
        return true;
    }
    const gx::GgufTensor* find(const char* name) const {
        for (int i = 0; i < n; ++i) {
            const gx::GgufTensor* t = s[i]->find(name);
            if (t) return t;
        }
        return nullptr;
    }
    /// The shard that owns `name` (nullptr when absent from every file).
    const gx::Shard* owner(const char* name) const {
        for (int i = 0; i < n; ++i)
            if (s[i]->find(name)) return s[i];
        return nullptr;
    }
};

inline Ref ref(const ShardSet& ss, const char* name, std::string* err) {
    Ref r;
    const gx::Shard* sh = ss.owner(name);
    if (!sh) {
        // §49.1 Wave 7A.1: zero-copy virtual row-slice fallback for published llama.cpp-layout
        // Qwen4-35B-A3B GGUFs (`attn_qkv_gate`, `ssm_beta_alpha`, `hc_*_down_inject`).
        // Row order matches llama.cpp `qwen4exp.cpp` `create_merged` (verified against
        // Strata-rdna3 `tools/qwen4_split_gguf.py`): qkv then gate, beta then alpha, down then inject.
        if (std::strncmp(name, "blk.", 4) == 0) {
            const char* dot2 = std::strchr(name + 4, '.');
            if (dot2 != nullptr) {
                const std::string pfx(name, (size_t)(dot2 - name + 1));
                const char* suf = dot2 + 1;
                const char* merged_suf = nullptr;
                int64_t r0 = 0, r1 = 0;
                constexpr int64_t kQkvRows = (int64_t)(2 * kQkHeads + kVHeads) * kSsmState;
                constexpr int64_t kGateRows = (int64_t)kVHeads * kSsmState;
                if (std::strcmp(suf, "hc_attn_down.weight") == 0) {
                    merged_suf = "hc_attn_down_inject.weight"; r0 = 0; r1 = kLR;
                } else if (std::strcmp(suf, "hc_attn_inject.weight") == 0) {
                    merged_suf = "hc_attn_down_inject.weight"; r0 = kLR; r1 = kLR + kHc;
                } else if (std::strcmp(suf, "hc_ffn_down.weight") == 0) {
                    merged_suf = "hc_ffn_down_inject.weight"; r0 = 0; r1 = kLR;
                } else if (std::strcmp(suf, "hc_ffn_inject.weight") == 0) {
                    merged_suf = "hc_ffn_down_inject.weight"; r0 = kLR; r1 = kLR + kHc;
                } else if (std::strcmp(suf, "attn_qkv.weight") == 0) {
                    merged_suf = "attn_qkv_gate.weight"; r0 = 0; r1 = kQkvRows;
                } else if (std::strcmp(suf, "attn_gate.weight") == 0) {
                    merged_suf = "attn_qkv_gate.weight"; r0 = kQkvRows; r1 = kQkvRows + kGateRows;
                } else if (std::strcmp(suf, "ssm_beta.weight") == 0) {
                    merged_suf = "ssm_beta_alpha.weight"; r0 = 0; r1 = kVHeads;
                } else if (std::strcmp(suf, "ssm_alpha.weight") == 0) {
                    merged_suf = "ssm_beta_alpha.weight"; r0 = kVHeads; r1 = 2 * kVHeads;
                }
                if (merged_suf != nullptr) {
                    const std::string mname = pfx + merged_suf;
                    const gx::Shard* msh = ss.owner(mname.c_str());
                    if (msh != nullptr) {
                        const gx::GgufTensor* mt = msh->find(mname.c_str());
                        const uint8_t* mp = msh->data(mname.c_str());
                        const int64_t mne0 = (int64_t)mt->dims[0];
                        const int64_t mne1 = mt->dims.size() > 1 ? (int64_t)mt->dims[1] : 1;
                        const int64_t rb = gx::row_bytes(mt->type, mne0);
                        if (mp != nullptr && rb > 0 && r0 >= 0 && r1 > r0 && r1 <= mne1 &&
                            (uint64_t)rb * (uint64_t)mne1 <= mt->bytes) {
                            r.p = mp + (size_t)r0 * (size_t)rb;
                            r.type = mt->type;
                            r.ne0 = mne0;
                            r.ne1 = r1 - r0;
                            r.ne2 = 1;
                            r.bytes = (uint64_t)rb * (uint64_t)r.ne1;
                            return r;
                        }
                    }
                }
            }
        }
        if (err) {
            *err = std::string("missing tensor ") + name + " in";
            for (int i = 0; i < ss.n; ++i) *err += std::string(" ") + ss.s[i]->path();
        }
        return r;
    }
    r.p = sh->data(name);
    const gx::GgufTensor* t = sh->find(name);
    r.type = t->type;
    r.ne0 = (int64_t)t->dims[0];
    r.ne1 = t->dims.size() > 1 ? (int64_t)t->dims[1] : 1;
    r.ne2 = t->dims.size() > 2 ? (int64_t)t->dims[2] : 1;
    r.bytes = t->bytes;
    if (!r.p && err) *err = std::string("null data for ") + name;
    return r;
}

inline std::vector<uint8_t> copy_slice(const Ref& r, int64_t byte_off, int64_t len) {
    std::vector<uint8_t> v((size_t)len, 0);
    if (r.p && len > 0) std::memcpy(v.data(), r.p + byte_off, (size_t)len);
    return v;
}
inline std::vector<uint8_t> copy_f32_n(const Ref& r, int64_t off_elems, int64_t n) {
    std::vector<uint8_t> v((size_t)n * 4u, 0);
    if (r.p && n > 0) std::memcpy(v.data(), r.p + off_elems * 4, (size_t)n * 4u);
    return v;
}

// ------------------------------------------------------------ §44.15 type-generic dense rows
// f32 -> bf16, round to nearest even (the same rounding the Q2_0 checkpoint's stored bf16 rows
// came from, so the HC / router / gate numbers stay comparable across checkpoints).
inline std::vector<uint8_t> copy_bf16_rows(const Ref& r, const int64_t* rowmap, int64_t nrows);
inline std::vector<uint8_t> copy_f32_n(const Ref& r, int64_t off_elems, int64_t n);

inline uint16_t tp2_f32_to_bf16(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    u += 0x7fffu + ((u >> 16) & 1u);
    return (uint16_t)(u >> 16);
}

// The UD/IQ3 mixes store the HC pair as Q8_0 and the norm/inject/router tensors as F32, where the
// Q2_0 checkpoint used bf16.  These helpers decode ANY supported type into the exact bf16/f32
// layouts the HC, router, gate and ssm-alpha paths expect, so the same LayerBlob serves both.
inline bool ref_row_to_f32(const Ref& r, int64_t row, float* dst) {
    const int64_t ne0 = r.ne0;
    const uint8_t* p = r.p + row * gx::row_bytes(r.type, ne0);
    // 44.15 FIX: QT<T>::elem(block, j) expects the BLOCK pointer and an index WITHIN the block
    // (kBE elements), so it must never be called with a row pointer and a global index -- that
    // returned element 0 for every j on kT_F32 (kBE == 1), i.e. a constant row, which silently
    // corrupted every non-bf16 HC / router / inject / alpha / beta tensor of the IQ3 mixes.
    // gx::dequant_row walks the blocks exactly as tests/test_quant_all.hip verifies it.
    switch (r.type) {
        case gx::kT_F32:
        case gx::kT_BF16:
        case gx::kT_F16:
        case gx::kT_Q8_0:
        case gx::kT_Q6_K:
        case gx::kT_Q5_K:
        case gx::kT_Q4_K:
        case gx::kT_Q3_K:
        case gx::kT_IQ4_NL:
            return gx::dequant_row(r.type, p, dst, ne0);  // block-correct walk
        default: return false;
    }
}

// rows -> bf16 (HC down/up, inject, router, gate input, ssm alpha/beta)
inline std::vector<uint8_t> rows_bf16(const Ref& r, const int64_t* rowmap, int64_t nrows) {
    if (r.type == gx::kT_BF16) return copy_bf16_rows(r, rowmap, nrows);
    std::vector<uint8_t> v((size_t)nrows * (size_t)r.ne0 * 2u, 0);
    std::vector<float> tmp((size_t)r.ne0);
    for (int64_t i = 0; i < nrows; ++i) {
        const int64_t g = rowmap ? rowmap[i] : i;
        if (!ref_row_to_f32(r, g, tmp.data())) return {};
        uint16_t* d = (uint16_t*)(v.data() + (size_t)i * r.ne0 * 2u);
        for (int64_t j = 0; j < r.ne0; ++j) d[j] = tp2_f32_to_bf16(tmp[(size_t)j]);
    }
    return v;
}

// n f32 elements starting at element offset `off` (hc_norm / q_norm / k_norm / ssm_norm / dt / a)
inline std::vector<uint8_t> elems_f32(const Ref& r, int64_t off, int64_t n) {
    if (r.type == gx::kT_F32) return copy_f32_n(r, off, n);
    std::vector<uint8_t> v((size_t)n * 4u, 0);
    const int64_t row = off / r.ne0;
    const int64_t within = off % r.ne0;
    std::vector<float> tmp((size_t)r.ne0);
    if (!ref_row_to_f32(r, row, tmp.data())) return {};
    for (int64_t j = 0; j < n; ++j) ((float*)v.data())[j] = tmp[(size_t)(within + j)];
    return v;
}

inline std::vector<uint8_t> copy_bf16_rows(const Ref& r, const int64_t* rowmap, int64_t nrows) {
    std::vector<uint8_t> v((size_t)nrows * (size_t)r.ne0 * 2u, 0);
    const uint16_t* s = (const uint16_t*)r.p;
    uint16_t* d = (uint16_t*)v.data();
    if (!s) return v;
    for (int64_t i = 0; i < nrows; ++i) {
        const int64_t g = rowmap ? rowmap[i] : i;
        std::memcpy(d + (size_t)i * r.ne0, s + (size_t)g * r.ne0, (size_t)r.ne0 * 2u);
    }
    return v;
}

// NATIVE row gather: whole rows are copied verbatim, so the stored bytes stay byte-identical
// to the GGUF tensor and can be fed straight to gx::gemv_quant / dot_row_dev<T>. Quantising
// these to Q4_0 SoA instead costs ~8% weight error per projection, which cannot survive 48
// residual additions (measured: r_all cos 0.779), so the dense path keeps its native types.
inline std::vector<uint8_t> gather_rows_native(const Ref& r, const int64_t* rowmap, int64_t nrows,
                                               std::string* err) {
    const int64_t rb = gx::row_bytes(r.type, r.ne0);
    if (!r.p || rb <= 0) { if (err) *err = "gather_rows_native: bad ref"; return {}; }
    if ((uint64_t)rb * (uint64_t)r.ne1 != r.bytes) {
        if (err) *err = "gather_rows_native: row_bytes(type,ne0)*ne1 != tensor bytes";
        return {};
    }
    std::vector<uint8_t> v((size_t)nrows * (size_t)rb, 0);
    for (int64_t i = 0; i < nrows; ++i) {
        const int64_t g = rowmap ? rowmap[i] : i;
        std::memcpy(v.data() + (size_t)i * (size_t)rb, r.p + (size_t)g * (size_t)rb, (size_t)rb);
    }
    return v;
}

// NATIVE row gather with a K-window list: `nwin` windows of `wlen` elements are copied out of
// every selected row and concatenated. Every window start must be a multiple of the type's
// block size, which is exactly when gx::row_bytes(type, start) is the byte offset of `start`
// and gx::row_bytes(type, wlen) is the window's byte length (no block geometry needed here).
inline std::vector<uint8_t> gather_rows_wins(const Ref& r, const int64_t* rowmap, int64_t nrows,
                                             const int64_t* win, int64_t nwin, int64_t wlen,
                                             std::string* err) {
    const int64_t rb = gx::row_bytes(r.type, r.ne0);
    const int64_t wb = gx::row_bytes(r.type, wlen);
    if (!r.p || rb <= 0 || wb <= 0 || nwin <= 0) {
        if (err) *err = "gather_rows_wins: bad args";
        return {};
    }
    if ((uint64_t)rb * (uint64_t)r.ne1 != r.bytes) {
        if (err) *err = "gather_rows_wins: row_bytes(type,ne0)*ne1 != tensor bytes";
        return {};
    }
    std::vector<uint8_t> v((size_t)nrows * (size_t)nwin * (size_t)wb, 0);
    for (int64_t i = 0; i < nrows; ++i) {
        const int64_t g = rowmap ? rowmap[i] : i;
        const uint8_t* src = r.p + (size_t)g * (size_t)rb;
        uint8_t* dst = v.data() + (size_t)i * (size_t)nwin * (size_t)wb;
        for (int64_t k = 0; k < nwin; ++k) {
            const int64_t bo = gx::row_bytes(r.type, win[k]);
            std::memcpy(dst + (size_t)k * (size_t)wb, src + bo, (size_t)wb);
        }
    }
    return v;
}

// Gather per-channel conv taps into [nch][4] element-interleaved order.
// The GGUF tensor has dims [4, nch_src], i.e. element (k, c) lives at (k + 4*c) -
// which is ALREADY the w[c*4+k] order the kernels want, so only the channel rows
// are gathered (no transpose).
inline std::vector<uint8_t> gather_conv(const Ref& r, const int64_t* rowmap, int64_t nch,
                                        bool src_is_f16) {
    const size_t esz = src_is_f16 ? 2u : 4u;
    std::vector<uint8_t> v((size_t)nch * 4u * esz, 0);
    if (!r.p) return v;
    for (int64_t i = 0; i < nch; ++i) {
        const int64_t g = rowmap ? rowmap[i] : i;
        for (int k = 0; k < 4; ++k) {
            std::memcpy(v.data() + ((size_t)i * 4u + (size_t)k) * esz,
                        r.p + ((size_t)k + 4u * (size_t)g) * esz, esz);
        }
    }
    return v;
}

// ---------------------------------------------------------------- one layer

// ------------------------------------------------- §44.7 Step 2: HC SoA repack
// bf16 -> Q4_0 / Q8_0 SoA for the hyper-connection matrices only.  One blob = codes
// first, then f16 scales[rows][cols/32].  Q4_0 keeps the native nibble pairing (byte k
// of a 32-value block holds value k and value k+16) so the decoder is the dense one.
inline uint16_t gx_tp2_f32_to_f16(float f) {
    union { float f; uint32_t u; } cv;
    cv.f = f;
    const uint32_t sign = (cv.u >> 16) & 0x8000u;
    uint32_t mag = cv.u & 0x7FFFFFFFu;
    if (mag > 0x7F800000u) return (uint16_t)(sign | 0x7E00u);   // NaN
    if (mag >= 0x47800000u) return (uint16_t)(sign | 0x7C00u);  // overflow -> inf
    if (mag < 0x38800000u) return (uint16_t)sign;               // subnormal -> 0
    const uint32_t lsb = (mag >> 13) & 1u;
    mag += 0x0FFFu + lsb;                                       // round to nearest even
    uint32_t res = (mag >> 13) - (112u << 10);
    if (res >= 0x7C00u) res = 0x7C00u;
    return (uint16_t)(sign | res);
}

inline void pack_hcsoa_bf16(const std::vector<uint8_t>& src_bf, int64_t rows, int64_t cols,
                            int bits, std::vector<uint8_t>& out) {
    const int64_t nb = cols / 32;
    const size_t code_bytes = (bits == 4) ? (size_t)(rows * (cols / 2)) : (size_t)(rows * cols);
    out.assign(code_bytes + (size_t)rows * (size_t)nb * 2u, 0);
    uint8_t* codes = out.data();
    uint16_t* scales = (uint16_t*)(out.data() + code_bytes);
    const uint16_t* src = (const uint16_t*)src_bf.data();
    parallel_for(rows, 8, [&](int64_t r0, int64_t r1) {
        float v[32];
        for (int64_t r = r0; r < r1; ++r) {
            const uint16_t* row = src + (size_t)r * (size_t)cols;
            for (int64_t b = 0; b < nb; ++b) {
                float amax = 0.0f;
                for (int j = 0; j < 32; ++j) {
                    const float t = gx::bf16_to_f32(row[b * 32 + j]);
                    const float a = t < 0.0f ? -t : t;
                    v[j] = t;
                    if (a > amax) amax = a;
                }
                if (bits == 4) {
                    // 44.8: anchor d on the SIGNED extreme (ggml convention) so the largest
                    // element quantises exactly and only the opposite tail clips; using
                    // |max| always costs the negative tail ~12% and measured cos 0.992.
                    float smax = 0.0f;
                    for (int j = 0; j < 32; ++j) {
                        const float a = v[j] < 0.0f ? -v[j] : v[j];
                        if (a == amax) { smax = v[j]; break; }
                    }
                    const float d = smax / -8.0f;
                    const float inv = (d != 0.0f) ? 1.0f / d : 0.0f;
                    uint8_t* dst = codes + (size_t)r * (size_t)(cols / 2) + (size_t)b * 16u;
                    for (int k = 0; k < 16; ++k) {
                        int q0 = (int)(v[k] * inv + 8.5f);
                        int q1 = (int)(v[k + 16] * inv + 8.5f);
                        q0 = q0 < 0 ? 0 : (q0 > 15 ? 15 : q0);
                        q1 = q1 < 0 ? 0 : (q1 > 15 ? 15 : q1);
                        dst[k] = (uint8_t)(q0 | (q1 << 4));
                    }
                    scales[(size_t)r * (size_t)nb + (size_t)b] = gx_tp2_f32_to_f16(d);
                } else {
                    const float d = amax / 127.0f;
                    const float inv = (d != 0.0f) ? 1.0f / d : 0.0f;
                    int8_t* dst = (int8_t*)(codes + (size_t)r * (size_t)cols + (size_t)b * 32u);
                    for (int j = 0; j < 32; ++j) {
                        int q = (int)(v[j] * inv + (v[j] >= 0.0f ? 0.5f : -0.5f));
                        q = q < -127 ? -127 : (q > 127 ? 127 : q);
                        dst[j] = (int8_t)q;
                    }
                    scales[(size_t)r * (size_t)nb + (size_t)b] = gx_tp2_f32_to_f16(d);
                }
            }
        }
    });
}

struct LayerBlob {
    std::vector<uint8_t> hc_norm[2];   // f32 10240
    std::vector<uint8_t> hc_down[2];   // bf16 (NATIVE) 320x10240
    std::vector<uint8_t> hc_up[2];     // bf16 (NATIVE) 10240x320
    std::vector<uint8_t> hc_inj[2];    // bf16 4x10240
    std::vector<uint8_t> qkv;          // NATIVE rows 5120x2560
    std::vector<uint8_t> agate;        // NATIVE rows 3072x2560
    std::vector<uint8_t> ssm_out;      // NATIVE rows 2560x3072 (3 x 1024 K windows)
    std::vector<uint8_t> alpha, beta;  // bf16 24x2560
    std::vector<uint8_t> ssm_a, dt;    // f32 24
    std::vector<uint8_t> conv;         // f32 [5120][4]
    std::vector<uint8_t> ssm_norm;     // f32 128
    std::vector<uint8_t> qg;           // NATIVE rows 6144x2560
    std::vector<uint8_t> k, v;         // NATIVE rows 256x2560
    std::vector<uint8_t> aout;         // NATIVE rows 2560x3072 (K window [rank*3072,+3072))
    std::vector<uint8_t> q_norm, k_norm;  // f32 256
    std::vector<uint8_t> router;       // bf16 512x2560
    std::vector<uint8_t> sh_inp;       // bf16 2560
    std::vector<uint8_t> sh_gate, sh_up;  // NATIVE rows 640x2560 (replicated)
    std::vector<uint8_t> sh_down;      // NATIVE rows 2560x640 (replicated)
    std::vector<uint8_t> exps;         // 256 * 3 * 460800 Q2_0 SoA pool
    // §44.15: when the routed experts keep their NATIVE IQ blocks nothing is repacked here --
    // `exps` stays empty and the harness streams the blocks straight from the shards into a
    // resident VRAM prefix plus a mapped-host overflow (Design A).  ex_gb/ex_ub/ex_db are the
    // byte sizes of one local expert's gate/up/down matrices.
    int ex_native = 0;
    uint32_t ex_gt = 0, ex_ut = 0, ex_dt = 0;
    int64_t ex_rbg = 0, ex_rbu = 0, ex_rbd = 0;
    int64_t ex_gb = 0, ex_ub = 0, ex_db = 0;
    // §44.9: Q4_0 SoA copies of the dense half-width projections (fast mode). When present the
    // native blob above is released, so the net VRAM growth is only ~140 MiB/card.
    std::vector<uint8_t> qkv_q4, agate_q4, ssmout_q4;   // 5120x2560, 3072x2560, 2560x3072
    std::vector<uint8_t> qg_q4, aout_q4;                // 6144x2560, 2560x3072
    int gdn_q4 = 0, qsa_q4 = 0;
    int hc_quant = 0;   // 0 = native bf16 HC, 4 / 8 = Q4_0 / Q8_0 SoA repack (44.7)
    // 44.11 --mode sdot4: universal weight-lossless I8SoA copies of every dense + HC
    // projection.  The native blob is released after the repack, so this is the only form
    // of the tensor that reaches VRAM in sdot4 mode.
    std::vector<uint8_t> qkv8, agate8, ssmout8, qg8, k8, v8, aout8, shg8, shu8, shd8;
    std::vector<uint8_t> hcd8[2], hcu8[2];
    std::vector<uint8_t> router8;   // 44.12: ffn_gate_inp as lossless Q8_0 I8SoA
    // §44.22 Phase 4B-1: QSA indexer (4 heads x 128 dims, top-2051 block-4 ReLU selector).
    // Natives are bf16 512x2560 (q) / 128x2560 (k) plus the two f32 128-wide norms; the
    // two projections are repacked to the same lossless I8SoA form the router uses.
    std::vector<uint8_t> idxq, idxk;        // bf16 512x2560 / 128x2560
    std::vector<uint8_t> idx_qn, idx_kn;    // f32 128
    std::vector<uint8_t> idxq8, idxk8;      // I8SoA
    uint32_t t_idxq = 0, t_idxk = 0;
    int dm_idxq = 0, dm_idxk = 0;
    int dm_qkv = 0, dm_agate = 0, dm_ssmout = 0, dm_qg = 0, dm_k = 0, dm_v = 0;
    int dm_aout = 0, dm_shg = 0, dm_shu = 0, dm_shd = 0, dm_hcd = 0, dm_hcu = 0;
    int dm_router = 0;
    // native GGUF types of the dense tensors above (they differ per layer -> runtime dispatch)
    uint32_t t_qkv = 0, t_agate = 0, t_ssmout = 0, t_qg = 0, t_k = 0, t_v = 0, t_aout = 0,
             t_shg = 0, t_shu = 0, t_shd = 0;
    int is_qsa = 0;
    int ple = 0;

    uint64_t total_bytes() const {
        uint64_t n = 0;
        const std::vector<uint8_t>* vecs[] = {
            &hc_norm[0], &hc_norm[1], &hc_down[0], &hc_down[1], &hc_up[0], &hc_up[1],
            &hc_inj[0], &hc_inj[1], &qkv, &agate, &ssm_out, &alpha, &beta, &ssm_a, &dt, &conv,
            &ssm_norm, &qg, &k, &v, &aout, &q_norm, &k_norm, &router, &idxq, &idxk, &idx_qn, &idx_kn, &sh_inp, &sh_gate, &sh_up,
            &sh_down, &exps, &qkv_q4, &agate_q4, &ssmout_q4, &qg_q4, &aout_q4,
            &qkv8, &agate8, &ssmout8, &qg8, &k8, &v8, &aout8, &shg8, &shu8, &shd8,
            &hcd8[0], &hcd8[1], &hcu8[0], &hcu8[1], &router8, &idxq, &idxk, &idx_qn, &idx_kn, &idxq8, &idxk8};
        for (const auto* p : vecs) n += p->size();
        return n;
    }

    // §44.12 STEP 0: drop the host staging copies once BOTH cards hold their VRAM copy. The
    // harness held every LayerBlob of both cards for the whole run (~59 GB RSS on a 60 GB box),
    // which pushed Gate A into swap. Only the small scalars above survive.
    void release_host() {
        std::vector<uint8_t>* vecs[] = {
            &hc_norm[0], &hc_norm[1], &hc_down[0], &hc_down[1], &hc_up[0], &hc_up[1],
            &hc_inj[0], &hc_inj[1], &qkv, &agate, &ssm_out, &alpha, &beta, &ssm_a, &dt, &conv,
            &ssm_norm, &qg, &k, &v, &aout, &q_norm, &k_norm, &router, &idxq, &idxk, &idx_qn, &idx_kn, &sh_inp, &sh_gate, &sh_up,
            &sh_down, &exps, &qkv_q4, &agate_q4, &ssmout_q4, &qg_q4, &aout_q4,
            &qkv8, &agate8, &ssmout8, &qg8, &k8, &v8, &aout8, &shg8, &shu8, &shd8,
            &hcd8[0], &hcd8[1], &hcu8[0], &hcu8[1], &router8, &idxq, &idxk, &idx_qn, &idx_kn, &idxq8, &idxk8};
        for (auto* p : vecs) { std::vector<uint8_t>().swap(*p); }
    }
};

// PLE tensors live on layer 1 only and are replicated on both cards.
struct PleBlob {
    std::vector<uint8_t> key;    // q2soa 10240x2560, or I8SoA when key_dm >= 0
    int key_dm = -1;             // §44.15: >= 0 = I8SoA with that dm16 (Q8_0 mixes)
    uint32_t key_type = 0;       // native type of `key` when key_dm >= 0
    std::vector<uint8_t> value;  // bf16 2560x2560
    std::vector<uint8_t> conv;   // f16 [10240][4]
    std::vector<uint8_t> nk, nq, nc;  // f32 10240
    uint64_t total_bytes() const {
        return (uint64_t)key.size() + value.size() + conv.size() + nk.size() + nq.size() + nc.size();
    }
};

// Fills `b` with every tensor rank `rank` needs for layer `L`.
// `fast_q4` bit0 = repack the GDN dense projections (qkv/agate/ssm_out) to Q4_0 SoA,
//           bit1 = repack the QSA ones (attn_q / attn_output) to Q4_0 SoA.
inline bool load_layer(const ShardSet& ss, int L, int rank, LayerBlob& b, std::string& err,
                       int hc_quant = 0, int fast_q4 = 0) {
    char nm[96];
    auto A = [&](const char* suffix) -> Ref {
        std::snprintf(nm, sizeof nm, "blk.%d.%s", L, suffix);
        // §44.17: the ShardSet resolves the tensor in whichever file owns it, so a split
        // checkpoint needs no per-call alternate-shard bookkeeping (and no shard-count limit).
        return ref(ss, nm, &err);
    };
    b = LayerBlob{};
    b.is_qsa = ((L % 4) == 3) ? 1 : 0;
    std::vector<int64_t> map;

    // ---- hyper-connection, two sites (replicated, Q4_0 SoA + f32 norm + bf16 inject)
    const char* sites[2] = {"attn", "ffn"};
    for (int s = 0; s < 2; ++s) {
        char suf[64];
        std::snprintf(suf, sizeof suf, "hc_%s_norm.weight", sites[s]);
        Ref rn = A(suf);
        if (!rn.ok()) return false;
        b.hc_norm[s] = elems_f32(rn, 0, kD);
        // hc_down [320, 10240] and hc_up [10240, 320] are FULLY REPLICATED on both
        // cards: the HC read then needs ZERO peer exchanges (both cards hold the same
        // replicated R, norm and inject, so they compute bit-identical values).
        // Both stay at their NATIVE bf16 precision (GGUF type 30).  Re-quantising them
        // to Q4_0 put ~6% error on the up-projection gate, which the sigmoid plus the
        // high-|xn| elements amplified into a ~16% error in `gated` already at L0 and
        // destroyed 48-layer oracle parity.
        std::snprintf(suf, sizeof suf, "hc_%s_down.weight", sites[s]);
        Ref rd = A(suf);
        if (!rd.ok()) return false;
        if (gx::row_bytes(rd.type, (int64_t)rd.ne0) <= 0) {
            err = "hc_down: unsupported row type"; return false;
        }
        b.hc_down[s] = rows_bf16(rd, nullptr, kLR);
        std::snprintf(suf, sizeof suf, "hc_%s_up.weight", sites[s]);
        Ref ru = A(suf);
        if (!ru.ok()) return false;
        if (gx::row_bytes(ru.type, (int64_t)ru.ne0) <= 0) {
            err = "hc_up: unsupported row type"; return false;
        }
        b.hc_up[s] = rows_bf16(ru, nullptr, kD);
        std::snprintf(suf, sizeof suf, "hc_%s_inject.weight", sites[s]);
        Ref ri = A(suf);
        if (!ri.ok()) return false;
        b.hc_inj[s] = rows_bf16(ri, nullptr, kHc);
    }
    if (hc_quant == 4 || hc_quant == 8) {
        for (int s = 0; s < 2; ++s) {
            std::vector<uint8_t> dn, up;
            pack_hcsoa_bf16(b.hc_down[s], kLR, kD, hc_quant, dn);
            pack_hcsoa_bf16(b.hc_up[s], kD, kLR, hc_quant, up);
            b.hc_down[s].swap(dn);
            b.hc_up[s].swap(up);
        }
        b.hc_quant = hc_quant;
    }

    // ---- mixer
    if (!b.is_qsa) {
        Ref rq = A("attn_qkv.weight");
        if (!rq.ok()) return false;
        map.resize(kGdnQkvLoc);
        for (int64_t i = 0; i < kGdnQkvLoc; ++i) map[(size_t)i] = gdn_qkv_row(rank, i);
        b.qkv = gather_rows_native(rq, map.data(), kGdnQkvLoc, &err);
        if (b.qkv.empty()) { if (err.empty()) err = "attn_qkv gather failed"; return false; }
        b.t_qkv = rq.type;

        Ref rg = A("attn_gate.weight");
        if (!rg.ok()) return false;
        map.resize(kGdnGateLoc);
        for (int64_t i = 0; i < kGdnGateLoc; ++i)
            map[(size_t)i] = (int64_t)gdn_vhead(rank, (int)(i >> 7)) * 128 + (i & 127);
        b.agate = gather_rows_native(rg, map.data(), kGdnGateLoc, &err);
        if (b.agate.empty()) { if (err.empty()) err = "attn_gate gather failed"; return false; }
        b.t_agate = rg.type;

        Ref ro = A("ssm_out.weight");
        if (!ro.ok()) return false;
        // ssm_out is [in 6144, out 2560]: a card owns v heads gh = 16*(lv>>3) + 8*rank + (lv&7),
        // i.e. three contiguous 1024-element K windows whose concatenation is exactly the local
        // v-head order (lv>>3)*1024 + (lv&7)*128 that P.ssm_o already uses.
        {
            constexpr int kNWin = kGdnGateLoc / 256;
            int64_t win[kNWin];
            for (int s2 = 0; s2 < kNWin; ++s2)
                win[s2] = (int64_t)gdn_vhead(rank, s2 * 2) * kSsmState;
            b.ssm_out = gather_rows_wins(ro, nullptr, kEmbd, win, kNWin, 256, &err);
            if (b.ssm_out.empty()) {
                if (err.empty()) err = "ssm_out gather failed";
                return false;
            }
            b.t_ssmout = ro.type;
        }

        Ref ra = A("ssm_alpha.weight");
        Ref rb = A("ssm_beta.weight");
        Ref rA = A("ssm_a");
        Ref rD = A("ssm_dt.bias");
        if (!ra.ok() || !rb.ok() || !rA.ok() || !rD.ok()) return false;
        constexpr int kLV = gx::ActiveSpec::kLocVHeads;
        std::vector<int64_t> vmap((size_t)kLV);
        for (int lv = 0; lv < kLV; ++lv) vmap[(size_t)lv] = gdn_vhead(rank, lv);
        b.alpha = rows_bf16(ra, vmap.data(), kLV);
        b.beta = rows_bf16(rb, vmap.data(), kLV);
        b.ssm_a = copy_f32_n(rA, 0, kVHeads);
        b.dt = copy_f32_n(rD, 0, kVHeads);
        {
            std::vector<uint8_t> al((size_t)kLV * 4u), dl((size_t)kLV * 4u);
            for (int lv = 0; lv < kLV; ++lv) {
                std::memcpy(al.data() + (size_t)lv * 4u, b.ssm_a.data() + (size_t)vmap[(size_t)lv] * 4u, 4);
                std::memcpy(dl.data() + (size_t)lv * 4u, b.dt.data() + (size_t)vmap[(size_t)lv] * 4u, 4);
            }
            b.ssm_a = std::move(al);
            b.dt = std::move(dl);
        }
        Ref rc = A("ssm_conv1d.weight");
        if (!rc.ok()) return false;
        map.resize(kGdnQkvLoc);
        for (int64_t i = 0; i < kGdnQkvLoc; ++i) map[(size_t)i] = gdn_qkv_row(rank, i);
        b.conv = gather_conv(rc, map.data(), kGdnQkvLoc, false);
        Ref rn = A("ssm_norm.weight");
        if (!rn.ok()) return false;
        b.ssm_norm = copy_f32_n(rn, 0, kSsmState);
    } else {
        Ref rq = A("attn_q.weight");
        if (!rq.ok()) return false;
        const int64_t off = (int64_t)rank * kQsaQLoc;
        map.resize(kQsaQLoc);
        for (int64_t i = 0; i < kQsaQLoc; ++i) map[(size_t)i] = off + i;
        b.qg = gather_rows_native(rq, map.data(), kQsaQLoc, &err);
        if (b.qg.empty()) { if (err.empty()) err = "attn_q gather failed"; return false; }
        b.t_qg = rq.type;

        Ref rk = A("attn_k.weight");
        Ref rv = A("attn_v.weight");
        if (!rk.ok() || !rv.ok()) return false;
        constexpr int64_t kKvLocRows = (int64_t)gx::ActiveSpec::kLocKvHeads * kHeadDim;
        map.resize((size_t)kKvLocRows);
        for (int64_t i = 0; i < kKvLocRows; ++i) map[(size_t)i] = (int64_t)rank * kKvLocRows + i;
        b.k = gather_rows_native(rk, map.data(), kKvLocRows, &err);
        b.v = gather_rows_native(rv, map.data(), kKvLocRows, &err);
        if (b.k.empty() || b.v.empty()) { if (err.empty()) err = "attn_k/v gather failed"; return false; }
        b.t_k = rk.type;
        b.t_v = rv.type;

        Ref ro = A("attn_output.weight");
        if (!ro.ok()) return false;
        // attn_output is [in 6144, out 2560]: split the K dim, keep all 2560 output rows.
        // The card's window [rank*3072, +3072) is 256-aligned, so it is copied verbatim.
        {
            const int64_t win[1] = {(int64_t)rank * kQsaOutKLoc};
            b.aout = gather_rows_wins(ro, nullptr, kEmbd, win, 1, kQsaOutKLoc, &err);
            if (b.aout.empty()) { if (err.empty()) err = "attn_output gather failed"; return false; }
            b.t_aout = ro.type;
        }

        Ref rqn = A("attn_q_norm.weight");
        Ref rkn = A("attn_k_norm.weight");
        if (!rqn.ok() || !rkn.ok()) return false;
        b.q_norm = copy_f32_n(rqn, 0, kHeadDim);
        b.k_norm = copy_f32_n(rkn, 0, kHeadDim);
    }

    // ---- §44.9 fast mode: Q4_0 SoA repack of the dense half-width projections.
    // In their native K-quant types these run at 150-250 GB/s (gx::gemv_quant decodes to FP32 and
    // every row re-reads all of x); the SoA layout feeds q4soa_gemv_lds (x staged in LDS once per
    // 8-row block), which the §44.2 prototype measured at 866 GB/s/card.
    if (!b.is_qsa && (fast_q4 & 1)) {
        if (!pack_q4soa(b.qkv.data(), b.t_qkv, kEmbd, nullptr, kGdnQkvLoc, b.qkv_q4, err))
            return false;
        if (!pack_q4soa(b.agate.data(), b.t_agate, kEmbd, nullptr, kGdnGateLoc, b.agate_q4, err))
            return false;
        if (!pack_q4soa(b.ssm_out.data(), b.t_ssmout, kGdnGateLoc, nullptr, kEmbd, b.ssmout_q4,
                        err))
            return false;
        b.gdn_q4 = 1;
        b.qkv.clear();     b.qkv.shrink_to_fit();
        b.agate.clear();   b.agate.shrink_to_fit();
        b.ssm_out.clear(); b.ssm_out.shrink_to_fit();
    }
    if (b.is_qsa && (fast_q4 & 2)) {
        if (!pack_q4soa(b.qg.data(), b.t_qg, kEmbd, nullptr, kQsaQLoc, b.qg_q4, err)) return false;
        if (!pack_q4soa(b.aout.data(), b.t_aout, kQsaOutKLoc, nullptr, kEmbd, b.aout_q4, err))
            return false;
        b.qsa_q4 = 1;
        b.qg.clear();   b.qg.shrink_to_fit();
        b.aout.clear(); b.aout.shrink_to_fit();
    }

    // ---- router (replicated bf16), shared-expert sigmoid gate input, shared expert half
    Ref rr = A("ffn_gate_inp.weight");
    Ref ri = A("ffn_gate_inp_shexp.weight");
    if (!rr.ok() || !ri.ok()) return false;
    b.router = rows_bf16(rr, nullptr, kExperts);
    b.sh_inp = rows_bf16(ri, nullptr, 1);

    // ---- QSA indexer (§44.22 Phase 4B-1): 4 heads x 128 dims, present on QSA layers only.
    if (b.is_qsa) {
        Ref rq = A("indexer.q_proj.weight");
        Ref rk = A("indexer.k_proj.weight");
        Ref rqn = A("indexer.q_norm.weight");
        Ref rkn = A("indexer.k_norm.weight");
        if (!rq.ok() || !rk.ok() || !rqn.ok() || !rkn.ok()) {
            if (err.empty()) err = "indexer: missing tensors";
            return false;
        }
        if (rq.ne0 != kEmbd || rk.ne0 != kEmbd || rq.ne1 != 512 || rk.ne1 != 128) {
            err = "indexer: unexpected shape";
            return false;
        }
        b.idxq = rows_bf16(rq, nullptr, 512);
        b.idxk = rows_bf16(rk, nullptr, 128);
        b.idx_qn = elems_f32(rqn, 0, 128);
        b.idx_kn = elems_f32(rkn, 0, 128);
        if (b.idxq.empty() || b.idxk.empty() || b.idx_qn.empty() || b.idx_kn.empty()) {
            if (err.empty()) err = "indexer: gather failed";
            return false;
        }
        b.t_idxq = rq.type;
        b.t_idxk = rk.type;
    }

    Ref rsg = A("ffn_gate_shexp.weight");
    Ref rsu = A("ffn_up_shexp.weight");
    Ref rsd = A("ffn_down_shexp.weight");
    if (!rsg.ok() || !rsu.ok() || !rsd.ok()) return false;
    // The shared expert is REPLICATED whole on both cards: its output carries a 0.5 weight in
    // k_moe_combine, and 0.5*x is an exact binary scaling, so the pairwise AR sum reproduces it
    // bit-exactly. That also lets sh_down keep its full native K=640 row (no 320-wide split,
    // which no 256-block K-quant could represent anyway).
    b.sh_gate = gather_rows_native(rsg, nullptr, kFfn, &err);
    b.sh_up = gather_rows_native(rsu, nullptr, kFfn, &err);
    b.sh_down = gather_rows_native(rsd, nullptr, kEmbd, &err);
    if (b.sh_gate.empty() || b.sh_up.empty() || b.sh_down.empty()) {
        if (err.empty()) err = "shared expert gather failed";
        return false;
    }
    b.t_shg = rsg.type;
    b.t_shu = rsu.type;
    b.t_shd = rsd.type;

    // ---- routed experts: local j -> global e = 2j + rank, pool[j][gate|up|down]
    Ref rge = A("ffn_gate_exps.weight");
    Ref rue = A("ffn_up_exps.weight");
    Ref rde = A("ffn_down_exps.weight");
    if (!rge.ok() || !rue.ok() || !rde.ok()) return false;
    if (rge.type != gx::kT_Q2_0) {
        // §44.15: native IQ experts -- no repack and no host copy here.  The harness streams the
        // three matrices of every local expert from the mmapped shard into the resident VRAM
        // prefix and, when that does not fit, into mapped host memory.
        if (rge.ne1 != kFfn || rue.ne1 != kFfn || rde.ne1 != kEmbd) {
            err = "native experts: unexpected row counts";
            return false;
        }
        b.ex_native = 1;
        b.ex_gt = rge.type; b.ex_ut = rue.type; b.ex_dt = rde.type;
        b.ex_rbg = gx::iq_row_bytes(rge.type, kEmbd);
        b.ex_rbu = gx::iq_row_bytes(rue.type, kEmbd);
        b.ex_rbd = gx::iq_row_bytes(rde.type, kFfn);
        if (b.ex_rbg <= 0 || b.ex_rbu <= 0 || b.ex_rbd <= 0) {
            err = "native experts: unsupported quant type";
            return false;
        }
        b.ex_gb = (int64_t)kFfn * b.ex_rbg;
        b.ex_ub = (int64_t)kFfn * b.ex_rbu;
        b.ex_db = (int64_t)kEmbd * b.ex_rbd;
        return err.empty();
    }
    b.exps.assign((size_t)kLocExp * kExpertBytes, 0);
    const int nthreads = gx::default_host_threads();
    parallel_for(kLocExp, nthreads, [&](int64_t jb, int64_t je) {
        for (int64_t j = jb; j < je; ++j) {
            const int64_t e = (int64_t)gx::ActiveSpec::kTP * j + rank;
            uint8_t* dst = b.exps.data() + (size_t)j * kExpertBytes;
            q2soa_pack_rows(rge.p + (size_t)e * kExpertMatBytes, kEmbd, kFfn, dst);
            q2soa_pack_rows(rue.p + (size_t)e * kExpertMatBytes, kEmbd, kFfn, dst + kExpertMatBytes);
            q2soa_pack_rows(rde.p + (size_t)e * kExpertMatBytes, kFfn, kEmbd, dst + 2 * kExpertMatBytes);
        }
    });
    return err.empty();
}

// Layer-1 PLE projections (replicated on both cards).
inline bool load_ple(const ShardSet& ss, PleBlob& p, std::string& err) {
    auto A = [&](const char* suffix) -> Ref {
        char nm[96];
        std::snprintf(nm, sizeof nm, "blk.1.%s", suffix);
        return ref(ss, nm, &err);
    };
    Ref rk = A("ple_key.weight");
    Ref rv = A("ple_value.weight");
    Ref rc = A("ple_conv1d.weight");
    Ref rnk = A("ple_norm_key.weight");
    Ref rnq = A("ple_norm_query.weight");
    Ref rnc = A("ple_norm_conv.weight");
    if (!rk.ok() || !rv.ok() || !rc.ok() || !rnk.ok() || !rnq.ok() || !rnc.ok()) return false;
    // §44.15: the UD/IQ3 mixes store the PLE pair as Q8_0 where the Q2_0 pack had Q2_0/bf16.
    // Q8_0 is bit-lossless in I8SoA (its per-32 d is exactly the float2 scale), so the key
    // projection moves to the generic sdot4 GEMV and only the decode dispatch changes.
    if (rk.type == gx::kT_Q2_0) {
        p.key.assign(q2soa_bytes(kD, kEmbd), 0);
        q2soa_pack_rows(rk.p, kEmbd, kD, p.key.data());
        p.key_dm = -1;
    } else {
        // §44.15: keep the native rows here -- the I8SoA packer lives in the device library,
        // which this host-only loader must not include; the harness repacks before upload.
        p.key.assign(rk.p, rk.p + (size_t)rk.bytes);
        p.key_type = rk.type;
        p.key_dm = (rk.type == gx::kT_Q3_K || rk.type == gx::kT_Q6_K) ? 1 : 0;
    }
    p.value = rows_bf16(rv, nullptr, kEmbd);
    // 44.15 FIX: k_ple_conv reads the taps as __half, and Q2_0 stored ple_conv1d as F16 while the
    // UD/IQ3 mixes store it as F32.  gather_conv(..., true) assumes an f16 SOURCE and would copy
    // 2 of every 4 bytes out of an F32 tensor (measured: PLE injection 46x too large -> L1 garbage).
    if (rc.type == gx::kT_F16) {
        p.conv = gather_conv(rc, nullptr, kD, true);
    } else {
        std::vector<uint8_t> cv((size_t)kD * 4u * 2u, 0);
        std::vector<float> tmp(4);
        for (int64_t i = 0; i < kD; ++i) {
            if (!ref_row_to_f32(rc, i, tmp.data())) {
                err = "ple_conv1d: unsupported type";
                return false;
            }
            for (int k = 0; k < 4; ++k)
                ((uint16_t*)cv.data())[(size_t)i * 4u + (size_t)k] = gx_tp2_f32_to_f16(tmp[(size_t)k]);
        }
        p.conv = std::move(cv);
    }
    p.nk = copy_f32_n(rnk, 0, kD);
    p.nq = copy_f32_n(rnq, 0, kD);
    p.nc = copy_f32_n(rnc, 0, kD);
    return err.empty();
}

// ---------------------------------------------------------------- global tensors
struct GlobalBlob {
    std::vector<uint8_t> head_rows;   // Q5_K rows [rank*124160, +124160), native
    std::vector<uint8_t> o_hc_norm;   // f32 10240
    std::vector<uint8_t> o_hc_down;   // bf16 [10240,320]
    std::vector<uint8_t> o_hc_up;     // bf16 [320,10240]
    uint32_t head_type = gx::kT_Q5_K;  // 44.15: Q2_0 ships Q5_K, the UD/IQ3 mixes Q6_K
};

inline bool load_global(const ShardSet& ss, int rank, GlobalBlob& g, std::string& err) {
    Ref rh = ref(ss, "output.weight", &err);
    if (!rh.ok()) return false;
    const int64_t rb = gx::row_bytes(rh.type, rh.ne0);
    if (rb <= 0 || rh.ne0 != kEmbd) { err = "output.weight row shape"; return false; }
    g.head_type = rh.type;
    g.head_rows = copy_slice(rh, (int64_t)rank * kHeadRowsLoc * rb, kHeadRowsLoc * rb);
    Ref rn = ref(ss, "output_hc_norm.weight", &err);
    Ref rd = ref(ss, "output_hc_down.weight", &err);
    Ref ru = ref(ss, "output_hc_up.weight", &err);
    if (!rn.ok() || !rd.ok() || !ru.ok()) return false;
    g.o_hc_norm = copy_f32_n(rn, 0, kD);
    g.o_hc_down = rows_bf16(rd, nullptr, kLR);
    g.o_hc_up = rows_bf16(ru, nullptr, kD);
    return err.empty();
}

// ---------------------------------------------------------------- host self-check
struct CheckStats { int checks = 0, fails = 0; };

inline void chk(bool ok, const char* what, CheckStats& st) {
    ++st.checks;
    if (!ok) { ++st.fails; std::printf("  FAIL %s\n", what); }
}

inline bool map_partitions(const std::vector<int64_t>& a, const std::vector<int64_t>& b, int64_t n) {
    std::vector<uint8_t> seen((size_t)n, 0);
    for (int64_t v : a) { if (v < 0 || v >= n || seen[(size_t)v]) return false; seen[(size_t)v] = 1; }
    for (int64_t v : b) { if (v < 0 || v >= n || seen[(size_t)v]) return false; seen[(size_t)v] = 1; }
    for (int64_t v = 0; v < n; ++v) if (!seen[(size_t)v]) return false;
    return true;
}

// Decode one Q4_0 SoA row back to floats (mirrors the device kernel exactly).
inline void q4soa_dequant_row(const uint8_t* mat, int64_t rows, int64_t cols,
                              int64_t row, float* out) {
    const uint8_t* codes = mat + (size_t)row * (size_t)(cols / 2);
    const uint16_t* scales = (const uint16_t*)(mat + (size_t)rows * (size_t)(cols / 2))
                           + (size_t)row * (size_t)(cols / 32);
    for (int64_t b = 0; b < cols / 32; ++b) {
        const float d = gx::f16_to_f32(scales[b]);
        const uint8_t* blk = codes + b * 16;
        for (int i = 0; i < 16; ++i) {
            out[b * 32 + i * 2 + 0] = d * ((float)(blk[i] & 0x0F) - 8.0f);
            out[b * 32 + i * 2 + 1] = d * ((float)(blk[i] >> 4) - 8.0f);
        }
    }
}

// Decode one Q2_0 SoA row (must reproduce the on-disk dequant bit-exactly).
inline void q2soa_dequant_row(const uint8_t* mat, int64_t rows, int64_t cols,
                              int64_t row, float* out) {
    const uint8_t* codes = mat + (size_t)row * (size_t)(cols / 4);
    const uint16_t* scales = (const uint16_t*)(mat + (size_t)rows * (size_t)(cols / 4))
                           + (size_t)row * (size_t)(cols / 64);
    for (int64_t b = 0; b < cols / 64; ++b) {
        const float d = gx::f16_to_f32(scales[b]);
        const uint8_t* blk = codes + b * 16;
        for (int i = 0; i < 16; ++i) {
            const uint8_t q = blk[i];
            out[b * 64 + i * 4 + 0] = d * ((float)((q >> 0) & 3) - 1.0f);
            out[b * 64 + i * 4 + 1] = d * ((float)((q >> 2) & 3) - 1.0f);
            out[b * 64 + i * 4 + 2] = d * ((float)((q >> 4) & 3) - 1.0f);
            out[b * 64 + i * 4 + 3] = d * ((float)((q >> 6) & 3) - 1.0f);
        }
    }
}

}  // namespace tp2
}  // namespace gx
