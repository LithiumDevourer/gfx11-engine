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
#include "kernels/nemochonk_spec.hpp"
#include "kernels/glimmer15_spec.hpp"
#include "kernels/dsv41_spec.hpp"

namespace gx {
namespace tp2 {

namespace detail {
template <typename S> constexpr int opt_gdn_qk_heads() { if constexpr (requires { S::kGdnQkHeads; }) return S::kGdnQkHeads; else return 0; }
template <typename S> constexpr int opt_gdn_v_heads()  { if constexpr (requires { S::kGdnVHeads; }) return S::kGdnVHeads; else return 0; }
template <typename S> constexpr int opt_gdn_head_dim() { if constexpr (requires { S::kGdnHeadDim; }) return S::kGdnHeadDim; else return 0; }
template <typename S> constexpr int opt_loc_qk_heads() { if constexpr (requires { S::kLocQkHeads; }) return S::kLocQkHeads; else return 0; }
template <typename S> constexpr int opt_sh_loc()       { if constexpr (requires { S::kShLoc; }) return S::kShLoc; else return S::kSharedFfn / S::kTP; }
template <typename S> constexpr int opt_gdn_qkv_loc()  { if constexpr (requires { S::kGdnQkvLoc; }) return S::kGdnQkvLoc; else return 0; }
template <typename S> constexpr int opt_gdn_gate_loc() { if constexpr (requires { S::kGdnGateLoc; }) return S::kGdnGateLoc; else return 0; }
template <typename S> constexpr int opt_qsa_q_loc()    { if constexpr (requires { S::kQsaQLoc; }) return S::kQsaQLoc; else return S::kLocQHeads * S::kQsaHeadDim; }
template <typename S> constexpr int opt_qsa_out_kloc() { if constexpr (requires { S::kQsaOutKLoc; }) return S::kQsaOutKLoc; else return S::kLocQHeads * S::kQsaHeadDim; }
template <typename S> constexpr int opt_ex_mat_q2()    { if constexpr (requires { S::kExpertMatBytesQ2; }) return S::kExpertMatBytesQ2; else return 0; }
template <typename S> constexpr int opt_ex_bytes_q2()  { if constexpr (requires { S::kExpertBytesQ2; }) return S::kExpertBytesQ2; else return 0; }
}  // namespace detail

// ---------------------------------------------------------------- geometry (aliased to gx::ActiveSpec)
static constexpr int kLayers = gx::ActiveSpec::kLayers;
static constexpr int kEmbd = gx::ActiveSpec::kEmbd;
static constexpr int kHc = gx::ActiveSpec::kHc;
static constexpr int kD = gx::ActiveSpec::kD;                    // 10240 (QFN) / 9216 (NemoChonk)
static constexpr int kLR = gx::ActiveSpec::kLR;                  // HC low rank (0 on WideResidual3)
static constexpr int kQHeads = gx::ActiveSpec::kQsaQHeads;
static constexpr int kKvHeads = gx::ActiveSpec::kQsaKvHeads;
static constexpr int kHeadDim = gx::ActiveSpec::kQsaHeadDim;
static constexpr int kQkHeads = detail::opt_gdn_qk_heads<gx::ActiveSpec>();
static constexpr int kVHeads = detail::opt_gdn_v_heads<gx::ActiveSpec>();
static constexpr int kSsmState = detail::opt_gdn_head_dim<gx::ActiveSpec>();
static constexpr int kExperts = gx::ActiveSpec::kNExperts;
static constexpr int kLocExp = gx::ActiveSpec::kLocExp;          // experts per rank
static constexpr int kTopK = gx::ActiveSpec::kTopK;
static constexpr int kFfn = gx::ActiveSpec::kFfn;
static constexpr int kShLoc = detail::opt_sh_loc<gx::ActiveSpec>();
static constexpr int kNVocab = gx::ActiveSpec::kVocab;
static constexpr int kHeadRowsLoc = gx::ActiveSpec::kHeadRowsLoc;
static constexpr int kGdnQkvLoc = detail::opt_gdn_qkv_loc<gx::ActiveSpec>();
static constexpr int kGdnGateLoc = detail::opt_gdn_gate_loc<gx::ActiveSpec>();
static constexpr int kQsaQLoc = detail::opt_qsa_q_loc<gx::ActiveSpec>();
static constexpr int kQsaOutKLoc = detail::opt_qsa_out_kloc<gx::ActiveSpec>();
static constexpr int kExpertMatBytes = detail::opt_ex_mat_q2<gx::ActiveSpec>();
static constexpr int kExpertBytes = detail::opt_ex_bytes_q2<gx::ActiveSpec>();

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
    if constexpr (gx::ActiveSpec::kTP == 1 || !gx::ActiveSpec::kHasGdn) return lv;
    else {
        constexpr int kLQ = detail::opt_loc_qk_heads<gx::ActiveSpec>();
        return kQkHeads * (lv / kLQ) + kLQ * rank + (lv % kLQ);
    }
}
inline int64_t gdn_qkv_row(int rank, int64_t lrow) {
    if constexpr (!gx::ActiveSpec::kHasGdn) {
        (void)rank;
        return lrow;
    } else {
        constexpr int kLQ = detail::opt_loc_qk_heads<gx::ActiveSpec>();
        constexpr int64_t kQSpan = (int64_t)kLQ * kSsmState;
        constexpr int64_t kGlobalQSpan = (int64_t)kQkHeads * kSsmState;
        if (lrow < kQSpan) {
            const int j = (int)(lrow / kSsmState);
            return (int64_t)(rank * kLQ + j) * kSsmState + (lrow % kSsmState);
        }
        if (lrow < 2 * kQSpan) {
            const int64_t t = lrow - kQSpan;
            const int j = (int)(t / kSsmState);
            return kGlobalQSpan + (int64_t)(rank * kLQ + j) * kSsmState + (t % kSsmState);
        }
        const int64_t t = lrow - 2 * kQSpan;
        const int lv = (int)(t / kSsmState);
        return 2 * kGlobalQSpan + (int64_t)gdn_vhead(rank, lv) * kSsmState + (t % kSsmState);
    }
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
        case gx::kT_Q2_K:
        case gx::kT_IQ2_XXS:
        case gx::kT_IQ2_XS:
        case gx::kT_IQ1_S:
        case gx::kT_IQ4_NL:
        case gx::kT_IQ4_XS:
        case gx::kT_MXFP4:
        case gx::kT_NVFP4:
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
    // v0.6.0 Wave N1: Mistral 5 Nano (NemoChonk-Nano-95B) WideResidual3 / GDP / NoPE DSA MQA / LatentMoE / MTP
    std::vector<uint8_t> nc_attn_norm, nc_ffn_norm, nc_pre_exp_norm;             // f32 [3072]
    std::vector<uint8_t> nc_hc_attn_read, nc_hc_attn_write, nc_hc_attn_mix;      // f32 [3], [3], [9]
    std::vector<uint8_t> nc_hc_ffn_read,  nc_hc_ffn_write,  nc_hc_ffn_mix;       // f32 [3], [3], [9]
    std::vector<uint8_t> nc_hc_moe_read;                                         // f32 [3]
    std::vector<uint8_t> nc_gdp_q, nc_gdp_k, nc_gdp_v;                           // native rows (step-major k/v)
    std::vector<uint8_t> nc_idx_qb, nc_idx_kb, nc_idx_proj;                      // f32 [3072]/[128], bf16 [4x3072]
    std::vector<uint8_t> nc_dense_up, nc_dense_down;                             // native dense FFN (no gate)
    std::vector<uint8_t> nc_exp_probs_b;                                         // f32 [512]
    std::vector<uint8_t> nc_latent_down, nc_latent_up, nc_routed_norm;           // native [768,3072]/[3072,768] + f32 [768]
    std::vector<uint8_t> nc_mtp_eh_proj, nc_mtp_enorm, nc_mtp_hnorm, nc_mtp_sh_norm;
    std::vector<uint8_t> nc_gdp_q8, nc_gdp_k8, nc_gdp_v8;                        // repacked I8Mat staging
    std::vector<uint8_t> nc_alpha8, nc_beta8, nc_idx_proj8;
    std::vector<uint8_t> nc_dense_up8, nc_dense_down8;
    std::vector<uint8_t> nc_lat_dn8, nc_lat_up8, nc_mtp_eh8;
    uint32_t t_nc_gdp_q = 0, t_nc_gdp_k = 0, t_nc_gdp_v = 0;
    uint32_t t_nc_dense_up = 0, t_nc_dense_down = 0;
    uint32_t t_nc_lat_dn = 0, t_nc_lat_up = 0, t_nc_mtp_eh = 0;
    int dm_nc_gdp_q = 0, dm_nc_gdp_k = 0, dm_nc_gdp_v = 0;
    int dm_nc_alpha = 0, dm_nc_beta = 0, dm_nc_idx_proj = 0;
    int dm_nc_dense_up = 0, dm_nc_dense_down = 0;
    int dm_nc_lat_dn = 0, dm_nc_lat_up = 0, dm_nc_mtp_eh = 0;
    int nc_ffn_kind = 0;  // 0=none, 1=dense relu2_clamp, 2=latent_moe relu2_clamp
    int nc_is_mtp = 0;
    // v0.6.0 Wave G1 (Muse-Glimmer-1.5 dense 30B): post-sublayer norms (eps=1e-8), gated attn, NVFP4 scales.
    std::vector<uint8_t> post_attn_norm, post_ffn_norm;
    std::vector<uint8_t> attn_gate_g15, attn_gate8_g15;
    uint32_t t_attn_gate_g15 = 0;
    int dm_attn_gate_g15 = 0;
    int swa_slot = -1;
    float nvfp4_w_scale[8] = {1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f};
    // v0.6.0 Wave D1: DeepSeek-V4.1-Flash-1214 (40L CSA2 + Single-Pass mHC + Engram [1,14] + MoE 384/6+1)
    std::vector<uint8_t> ds_attn_norm, ds_attn_sinks, ds_q_a_norm, ds_kv_a_norm, ds_ffn_norm;
    std::vector<uint8_t> ds_q_a, ds_q_b, ds_kv, ds_out_a, ds_out_b;
    std::vector<uint8_t> ds_hc_attn_fn, ds_hc_attn_base, ds_hc_attn_scale;
    std::vector<uint8_t> ds_hc_ffn_fn,  ds_hc_ffn_base,  ds_hc_ffn_scale;
    std::vector<uint8_t> ds_exp_probs_b, ds_exp_probs_b_vl;
    std::vector<uint8_t> ds_comp_kv, ds_comp_gate, ds_comp_norm;
    std::vector<uint8_t> ds_idx_proj;
    std::vector<uint8_t> ds_engram_kv, ds_engram_gate;
    uint32_t t_ds_q_a = 0, t_ds_q_b = 0, t_ds_kv = 0, t_ds_out_a = 0, t_ds_out_b = 0;
    uint32_t t_ds_comp_kv = 0, t_ds_comp_gate = 0, t_ds_idx_proj = 0, t_ds_engram_kv = 0;
    int ds_compress_ratio = 0;
    int ds_is_kv_owner    = 0;
    int ds_is_idx_owner   = 0;
    int ds_is_engram      = 0;

    uint64_t total_bytes() const {
        uint64_t n = 0;
        const std::vector<uint8_t>* vecs[] = {
            &hc_norm[0], &hc_norm[1], &hc_down[0], &hc_down[1], &hc_up[0], &hc_up[1],
            &hc_inj[0], &hc_inj[1], &qkv, &agate, &ssm_out, &alpha, &beta, &ssm_a, &dt, &conv,
            &ssm_norm, &qg, &k, &v, &aout, &q_norm, &k_norm, &router, &idxq, &idxk, &idx_qn, &idx_kn, &sh_inp, &sh_gate, &sh_up,
            &sh_down, &exps, &qkv_q4, &agate_q4, &ssmout_q4, &qg_q4, &aout_q4,
            &qkv8, &agate8, &ssmout8, &qg8, &k8, &v8, &aout8, &shg8, &shu8, &shd8,
            &hcd8[0], &hcd8[1], &hcu8[0], &hcu8[1], &router8, &idxq, &idxk, &idx_qn, &idx_kn, &idxq8, &idxk8,
            &nc_attn_norm, &nc_ffn_norm, &nc_pre_exp_norm,
            &nc_hc_attn_read, &nc_hc_attn_write, &nc_hc_attn_mix,
            &nc_hc_ffn_read, &nc_hc_ffn_write, &nc_hc_ffn_mix, &nc_hc_moe_read,
            &nc_gdp_q, &nc_gdp_k, &nc_gdp_v, &nc_idx_qb, &nc_idx_kb, &nc_idx_proj,
            &nc_dense_up, &nc_dense_down, &nc_exp_probs_b,
            &nc_latent_down, &nc_latent_up, &nc_routed_norm,
            &nc_mtp_eh_proj, &nc_mtp_enorm, &nc_mtp_hnorm, &nc_mtp_sh_norm,
            &nc_gdp_q8, &nc_gdp_k8, &nc_gdp_v8, &nc_alpha8, &nc_beta8, &nc_idx_proj8,
            &nc_dense_up8, &nc_dense_down8, &nc_lat_dn8, &nc_lat_up8, &nc_mtp_eh8,
            &post_attn_norm, &post_ffn_norm, &attn_gate_g15, &attn_gate8_g15,
            &ds_attn_norm, &ds_attn_sinks, &ds_q_a_norm, &ds_kv_a_norm, &ds_ffn_norm,
            &ds_q_a, &ds_q_b, &ds_kv, &ds_out_a, &ds_out_b,
            &ds_hc_attn_fn, &ds_hc_attn_base, &ds_hc_attn_scale,
            &ds_hc_ffn_fn,  &ds_hc_ffn_base,  &ds_hc_ffn_scale,
            &ds_exp_probs_b, &ds_exp_probs_b_vl,
            &ds_comp_kv, &ds_comp_gate, &ds_comp_norm, &ds_idx_proj,
            &ds_engram_kv, &ds_engram_gate};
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
            &hcd8[0], &hcd8[1], &hcu8[0], &hcu8[1], &router8, &idxq, &idxk, &idx_qn, &idx_kn, &idxq8, &idxk8,
            &nc_attn_norm, &nc_ffn_norm, &nc_pre_exp_norm,
            &nc_hc_attn_read, &nc_hc_attn_write, &nc_hc_attn_mix,
            &nc_hc_ffn_read, &nc_hc_ffn_write, &nc_hc_ffn_mix, &nc_hc_moe_read,
            &nc_gdp_q, &nc_gdp_k, &nc_gdp_v, &nc_idx_qb, &nc_idx_kb, &nc_idx_proj,
            &nc_dense_up, &nc_dense_down, &nc_exp_probs_b,
            &nc_latent_down, &nc_latent_up, &nc_routed_norm,
            &nc_mtp_eh_proj, &nc_mtp_enorm, &nc_mtp_hnorm, &nc_mtp_sh_norm,
            &nc_gdp_q8, &nc_gdp_k8, &nc_gdp_v8, &nc_alpha8, &nc_beta8, &nc_idx_proj8,
            &nc_dense_up8, &nc_dense_down8, &nc_lat_dn8, &nc_lat_up8, &nc_mtp_eh8,
            &post_attn_norm, &post_ffn_norm, &attn_gate_g15, &attn_gate8_g15,
            &ds_attn_norm, &ds_attn_sinks, &ds_q_a_norm, &ds_kv_a_norm, &ds_ffn_norm,
            &ds_q_a, &ds_q_b, &ds_kv, &ds_out_a, &ds_out_b,
            &ds_hc_attn_fn, &ds_hc_attn_base, &ds_hc_attn_scale,
            &ds_hc_ffn_fn,  &ds_hc_ffn_base,  &ds_hc_ffn_scale,
            &ds_exp_probs_b, &ds_exp_probs_b_vl,
            &ds_comp_kv, &ds_comp_gate, &ds_comp_norm, &ds_idx_proj,
            &ds_engram_kv, &ds_engram_gate};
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

// v0.6.0 Wave N1: NemoChonk-Nano-95B layer & blk.40 MTP loader (supports TP=1 & TP=2).
inline bool load_nemochonk_layer(const ShardSet& ss, int L, int rank, LayerBlob& b,
                                 std::string& err, bool is_mtp = false) {
    constexpr int kTP = gx::ActiveSpec::kTP;
    constexpr int kH  = gx::nemochonk::SpecTP2::kEmbd;            // 3072
    constexpr int kS  = gx::nemochonk::SpecTP2::kHc;              // 3
    constexpr int kLD = gx::nemochonk::SpecTP2::kLatentDim;       // 768
    constexpr int kEF = gx::nemochonk::SpecTP2::kMoeFfn;          // 4096
    constexpr int kDF = gx::nemochonk::SpecTP2::kDenseFfn;        // 12288
    constexpr int kE  = gx::nemochonk::SpecTP2::kNExperts;        // 512
    constexpr int kGH = gx::nemochonk::SpecTP2::kGdpHeads;        // 24
    constexpr int kGR = gx::nemochonk::SpecTP2::kGdpHouseholder;  // 3
    constexpr int kGK = gx::nemochonk::SpecTP2::kGdpQkHeadDim;    // 128
    constexpr int kGV = gx::nemochonk::SpecTP2::kGdpVHeadDim;     // 64
    constexpr int kGHLoc = kGH / kTP;                             // 12 (TP2) / 24 (TP1)
    constexpr int kMQ = gx::nemochonk::SpecTP2::kQsaQHeads * gx::nemochonk::SpecTP2::kQsaHeadDim;  // 4096
    constexpr int kMQLoc = kMQ / kTP;                             // 2048 (TP2) / 4096 (TP1)
    constexpr int kMKV = gx::nemochonk::SpecTP2::kQsaKvHeads * gx::nemochonk::SpecTP2::kQsaHeadDim; // 256

    char nm[96];
    auto A = [&](const char* suffix) -> Ref {
        std::snprintf(nm, sizeof nm, "blk.%d.%s", L, suffix);
        return ref(ss, nm, &err);
    };
    auto A_opt = [&](const char* suffix) -> Ref {
        std::snprintf(nm, sizeof nm, "blk.%d.%s", L, suffix);
        return ref(ss, nm, nullptr);
    };

    b = LayerBlob{};
    b.nc_is_mtp = is_mtp ? 1 : 0;
    const bool mqa     = is_mtp || gx::nemochonk::is_mqa(L);
    const bool ffnless = !is_mtp && gx::nemochonk::is_ffnless(L);
    const bool dense   = !is_mtp && gx::nemochonk::is_dense(L);
    const bool is_moe  = is_mtp || gx::nemochonk::is_moe(L);
    b.is_qsa = mqa ? 1 : 0;
    b.nc_ffn_kind = ffnless ? 0 : (dense ? 1 : 2);

    if (is_mtp) {
        Ref reh = A("nextn.eh_proj.weight");
        Ref ren = A("nextn.enorm.weight");
        Ref rhn = A("nextn.hnorm.weight");
        Ref rsn = A("nextn.shared_head_norm.weight");
        if (!reh.ok() || !ren.ok() || !rhn.ok() || !rsn.ok()) return false;
        b.nc_mtp_eh_proj = gather_rows_native(reh, nullptr, kH, &err);
        if (b.nc_mtp_eh_proj.empty()) return false;
        b.t_nc_mtp_eh = reh.type;
        b.nc_mtp_enorm   = elems_f32(ren, 0, kH);
        b.nc_mtp_hnorm   = elems_f32(rhn, 0, kH);
        b.nc_mtp_sh_norm = elems_f32(rsn, 0, kH);
    }

    // 1. Pre-attention norm + WideResidual3 (single-stream on blk.40 MTP -> no hc_*!)
    {
        Ref ran = A("attn_norm.weight");
        if (!ran.ok()) return false;
        b.nc_attn_norm = elems_f32(ran, 0, kH);
        if (!is_mtp) {
            Ref hr = A("hc_attn_read.weight");
            Ref hw = A("hc_attn_write.weight");
            Ref hm = A("hc_attn_mix.weight");
            if (!hr.ok() || !hw.ok() || !hm.ok()) return false;
            b.nc_hc_attn_read  = elems_f32(hr, 0, kS);
            b.nc_hc_attn_write = elems_f32(hw, 0, kS);
            b.nc_hc_attn_mix   = elems_f32(hm, 0, kS * kS);
        }
    }

    std::vector<int64_t> map;
    if (!mqa) {
        // 2A. 3-Householder GDP (24H -> kGHLoc/card, step-major [R=3][H][D])
        const int64_t h0 = (int64_t)rank * kGHLoc;
        Ref rq = A("attn_q.weight");
        Ref rk = A("attn_k.weight");
        Ref rv = A("attn_v.weight");
        Ref rg = A("attn_gate.weight");
        Ref ro = A("attn_output.weight");
        if (!rq.ok() || !rk.ok() || !rv.ok() || !rg.ok() || !ro.ok()) return false;

        map.resize((size_t)kGHLoc * kGK);
        for (int64_t h = 0; h < kGHLoc; ++h)
            for (int64_t d = 0; d < kGK; ++d)
                map[(size_t)(h * kGK + d)] = (h0 + h) * kGK + d;
        b.nc_gdp_q = gather_rows_native(rq, map.data(), kGHLoc * kGK, &err);
        if (b.nc_gdp_q.empty()) return false;
        b.t_nc_gdp_q = rq.type;

        map.resize((size_t)kGR * kGHLoc * kGK);
        for (int64_t r = 0; r < kGR; ++r)
            for (int64_t h = 0; h < kGHLoc; ++h)
                for (int64_t d = 0; d < kGK; ++d)
                    map[(size_t)((r * kGHLoc + h) * kGK + d)] = (r * kGH + h0 + h) * kGK + d;
        b.nc_gdp_k = gather_rows_native(rk, map.data(), kGR * kGHLoc * kGK, &err);
        if (b.nc_gdp_k.empty()) return false;
        b.t_nc_gdp_k = rk.type;

        map.resize((size_t)kGR * kGHLoc * kGV);
        for (int64_t r = 0; r < kGR; ++r)
            for (int64_t h = 0; h < kGHLoc; ++h)
                for (int64_t d = 0; d < kGV; ++d)
                    map[(size_t)((r * kGHLoc + h) * kGV + d)] = (r * kGH + h0 + h) * kGV + d;
        b.nc_gdp_v = gather_rows_native(rv, map.data(), kGR * kGHLoc * kGV, &err);
        if (b.nc_gdp_v.empty()) return false;
        b.t_nc_gdp_v = rv.type;

        map.resize((size_t)kGHLoc * kGV);
        for (int64_t h = 0; h < kGHLoc; ++h)
            for (int64_t d = 0; d < kGV; ++d)
                map[(size_t)(h * kGV + d)] = (h0 + h) * kGV + d;
        b.agate = gather_rows_native(rg, map.data(), kGHLoc * kGV, &err);
        if (b.agate.empty()) return false;
        b.t_agate = rg.type;

        {
            const int64_t win[1] = {h0 * kGV};
            b.ssm_out = gather_rows_wins(ro, nullptr, kH, win, 1, kGHLoc * kGV, &err);
            if (b.ssm_out.empty()) return false;
            b.t_ssmout = ro.type;
        }

        // Step-major conv1d [4, C_conv]: local Q + local K[3][H_loc] + local V[3][H_loc]
        Ref rc = A("ssm_conv1d.weight");
        if (!rc.ok()) return false;
        const int64_t c_loc = (int64_t)kGHLoc * (kGK + kGR * (kGK + kGV));
        map.resize((size_t)c_loc);
        int64_t ci = 0;
        const int64_t g_koff = (int64_t)kGH * kGK;
        const int64_t g_voff = (int64_t)kGH * kGK * (1 + kGR);
        for (int64_t h = 0; h < kGHLoc; ++h)
            for (int64_t d = 0; d < kGK; ++d)
                map[(size_t)ci++] = (h0 + h) * kGK + d;
        for (int64_t r = 0; r < kGR; ++r)
            for (int64_t h = 0; h < kGHLoc; ++h)
                for (int64_t d = 0; d < kGK; ++d)
                    map[(size_t)ci++] = g_koff + (r * kGH + h0 + h) * kGK + d;
        for (int64_t r = 0; r < kGR; ++r)
            for (int64_t h = 0; h < kGHLoc; ++h)
                for (int64_t d = 0; d < kGV; ++d)
                    map[(size_t)ci++] = g_voff + (r * kGH + h0 + h) * kGV + d;
        b.conv = gather_conv(rc, map.data(), c_loc, false);

        Ref ra = A("ssm_alpha.weight");
        Ref rb = A("ssm_beta.weight");
        // NemoChonk GGUF stores `blk.%d.ssm_a.weight` (fallback to bare `ssm_a`).
        Ref rA = A_opt("ssm_a.weight");
        if (!rA.ok()) rA = A("ssm_a");
        Ref rD = A("ssm_dt.bias");
        Ref rn = A("ssm_norm.weight");
        if (!ra.ok() || !rb.ok() || !rA.ok() || !rD.ok() || !rn.ok()) return false;

        map.resize((size_t)kGHLoc);
        for (int64_t h = 0; h < kGHLoc; ++h) map[(size_t)h] = h0 + h;
        b.alpha = rows_bf16(ra, map.data(), kGHLoc);

        map.resize((size_t)kGR * kGHLoc);
        for (int64_t r = 0; r < kGR; ++r)
            for (int64_t h = 0; h < kGHLoc; ++h)
                map[(size_t)(r * kGHLoc + h)] = r * kGH + h0 + h;
        b.beta = rows_bf16(rb, map.data(), kGR * kGHLoc);

        b.ssm_a    = elems_f32(rA, h0, kGHLoc);
        b.dt       = elems_f32(rD, h0, kGHLoc);
        b.ssm_norm = elems_f32(rn, h0 * kGV, kGHLoc * kGV);
    } else {
        // 2B. NoPE DSA MQA (16Q/1KV -> kMQLoc/card, 1 KV head REPLICATED, 4x128 indexer)
        Ref rq = A("attn_q.weight");
        Ref rk = A("attn_k.weight");
        Ref rv = A("attn_v.weight");
        Ref ro = A("attn_output.weight");
        if (!rq.ok() || !rk.ok() || !rv.ok() || !ro.ok()) return false;

        map.resize((size_t)kMQLoc);
        for (int64_t i = 0; i < kMQLoc; ++i) map[(size_t)i] = (int64_t)rank * kMQLoc + i;
        b.qg = gather_rows_native(rq, map.data(), kMQLoc, &err);
        if (b.qg.empty()) return false;
        b.t_qg = rq.type;

        b.k = gather_rows_native(rk, nullptr, kMKV, &err);
        b.v = gather_rows_native(rv, nullptr, kMKV, &err);
        if (b.k.empty() || b.v.empty()) return false;
        b.t_k = rk.type;
        b.t_v = rv.type;

        {
            const int64_t win[1] = {(int64_t)rank * kMQLoc};
            b.aout = gather_rows_wins(ro, nullptr, kH, win, 1, kMQLoc, &err);
            if (b.aout.empty()) return false;
            b.t_aout = ro.type;
        }

        // Replicated DSA indexer (standard LayerNorm weight+bias on q_norm[3072] & k_norm[128])
        Ref riqn  = A("indexer.q_norm.weight");
        Ref riqb  = A("indexer.q_norm.bias");
        Ref rikn  = A("indexer.k_norm.weight");
        Ref rikb  = A("indexer.k_norm.bias");
        Ref riq   = A("indexer.attn_q_b.weight");
        Ref rik   = A("indexer.attn_k.weight");
        Ref riprj = A("indexer.proj.weight");
        if (!riqn.ok() || !riqb.ok() || !rikn.ok() || !rikb.ok() ||
            !riq.ok() || !rik.ok() || !riprj.ok()) return false;
        b.idx_qn      = elems_f32(riqn, 0, kH);
        b.nc_idx_qb   = elems_f32(riqb, 0, kH);
        b.idx_kn      = elems_f32(rikn, 0, 128);
        b.nc_idx_kb   = elems_f32(rikb, 0, 128);
        b.idxq        = gather_rows_native(riq, nullptr, 512, &err);
        b.idxk        = gather_rows_native(rik, nullptr, 128, &err);
        b.nc_idx_proj = rows_bf16(riprj, nullptr, 4);
        if (b.idxq.empty() || b.idxk.empty() || b.nc_idx_proj.empty()) return false;
        b.t_idxq = riq.type;
        b.t_idxk = rik.type;
    }

    if (ffnless) return err.empty();

    // 3. FFN norm + WideResidual3 (skip hc_ffn_* on blk.40 MTP)
    {
        Ref rfn = A("ffn_norm.weight");
        if (!rfn.ok()) return false;
        b.nc_ffn_norm = elems_f32(rfn, 0, kH);
        if (!is_mtp) {
            Ref hr = A("hc_ffn_read.weight");
            Ref hw = A("hc_ffn_write.weight");
            Ref hm = A("hc_ffn_mix.weight");
            if (!hr.ok() || !hw.ok() || !hm.ok()) return false;
            b.nc_hc_ffn_read  = elems_f32(hr, 0, kS);
            b.nc_hc_ffn_write = elems_f32(hw, 0, kS);
            b.nc_hc_ffn_mix   = elems_f32(hm, 0, kS * kS);
        }
    }

    if (dense) {
        // 3A. Non-gated Dense Clamped ReLU^2 FFN (blk.{0,1,38,39}, NO ffn_gate!)
        constexpr int64_t kDfLoc = kDF / kTP;
        Ref ru = A("ffn_up.weight");
        Ref rd = A("ffn_down.weight");
        if (!ru.ok() || !rd.ok()) return false;
        map.resize((size_t)kDfLoc);
        for (int64_t i = 0; i < kDfLoc; ++i) map[(size_t)i] = (int64_t)rank * kDfLoc + i;
        b.nc_dense_up = gather_rows_native(ru, map.data(), kDfLoc, &err);
        const int64_t win[1] = {(int64_t)rank * kDfLoc};
        b.nc_dense_down = gather_rows_wins(rd, nullptr, kH, win, 1, kDfLoc, &err);
        if (b.nc_dense_up.empty() || b.nc_dense_down.empty()) return false;
        b.t_nc_dense_up   = ru.type;
        b.t_nc_dense_down = rd.type;
        return err.empty();
    }

    if (is_moe) {
        // 3B. Latent Shortcut MoE (512/10+1, latent=768, inter=4096, NO ffn_gate_exps / NO ffn_gate_shexp!)
        if (!is_mtp) {
            Ref hmr = A("hc_moe_read.weight");
            if (!hmr.ok()) return false;
            b.nc_hc_moe_read = elems_f32(hmr, 0, kS);
        }
        Ref rpen = A("ffn_pre_exp_norm.weight");
        Ref rr   = A("ffn_gate_inp.weight");
        Ref rpb  = A("exp_probs_b.bias");
        Ref rld  = A("ffn_latent_down.weight");
        Ref rlu  = A("ffn_latent_up.weight");
        Ref rrn  = A("ffn_routed_norm.weight");
        if (!rpen.ok() || !rr.ok() || !rpb.ok() || !rld.ok() || !rlu.ok() || !rrn.ok()) return false;

        b.nc_pre_exp_norm = elems_f32(rpen, 0, kH);
        b.router          = rows_bf16(rr, nullptr, kE);
        b.nc_exp_probs_b  = elems_f32(rpb, 0, kE);
        b.nc_latent_down  = gather_rows_native(rld, nullptr, kLD, &err);
        b.nc_latent_up    = gather_rows_native(rlu, nullptr, kH, &err);
        b.nc_routed_norm  = elems_f32(rrn, 0, kLD);
        if (b.router.empty() || b.nc_latent_down.empty() || b.nc_latent_up.empty()) return false;
        b.t_nc_lat_dn = rld.type;
        b.t_nc_lat_up = rlu.type;

        // Shared expert (non-gated relu2_clamp, TP-split: 4096/TP rows up, K-window down)
        constexpr int64_t kShEfLoc = kEF / kTP;
        Ref rsu = A("ffn_up_shexp.weight");
        Ref rsd = A("ffn_down_shexp.weight");
        if (!rsu.ok() || !rsd.ok()) return false;
        map.resize((size_t)kShEfLoc);
        for (int64_t i = 0; i < kShEfLoc; ++i) map[(size_t)i] = (int64_t)rank * kShEfLoc + i;
        b.sh_up = gather_rows_native(rsu, map.data(), kShEfLoc, &err);
        const int64_t swin[1] = {(int64_t)rank * kShEfLoc};
        b.sh_down = gather_rows_wins(rsd, nullptr, kH, swin, 1, kShEfLoc, &err);
        if (b.sh_up.empty() || b.sh_down.empty()) return false;
        b.t_shu = rsu.type;
        b.t_shd = rsd.type;

        // Routed experts: native MXFP4 (or IQ3_XXS / Q3_K / etc.), strictly NO ffn_gate_exps!
        Ref rue = A("ffn_up_exps.weight");
        Ref rde = A("ffn_down_exps.weight");
        if (!rue.ok() || !rde.ok()) return false;
        if (rue.ne0 != kLD || rue.ne1 != kEF || rde.ne0 != kEF || rde.ne1 != kLD) {
            err = "nemochonk routed experts: unexpected shape";
            return false;
        }
        b.ex_native = 1;
        b.ex_gt  = 0;
        b.ex_ut  = rue.type;
        b.ex_dt  = rde.type;
        b.ex_rbg = 0;
        b.ex_rbu = gx::iq_row_bytes(rue.type, kLD);
        b.ex_rbd = gx::iq_row_bytes(rde.type, kEF);
        if (b.ex_rbu <= 0 || b.ex_rbd <= 0) {
            err = "nemochonk routed experts: unsupported quant type";
            return false;
        }
        b.ex_gb = 0;
        b.ex_ub = (int64_t)kEF * b.ex_rbu;
        b.ex_db = (int64_t)kLD * b.ex_rbd;
    }
    return err.empty();
}

// v0.6.0 Wave D1: DeepSeek-V4.1-Flash-1214 (`"deepseek41"`) 40L layer loader (TP=1 & TP=2).
// Skips all 298 vision tensors (`0 B` VRAM) and keeps `per_layer_token_embd.weight` 100% lazy on NVMe!
inline bool load_dsv41_layer(const ShardSet& ss, int L, int rank, LayerBlob& b, std::string& err) {
    using DSpec = gx::dsv41::Dsv41_TP2_Spec;
    constexpr int kTP    = gx::ActiveSpec::kTP;
    constexpr int64_t kH = DSpec::kEmbd;                          // 5120
    constexpr int64_t kD = DSpec::kD;                             // 20480
    constexpr int64_t kQ = DSpec::kQHeads;                        // 64
    constexpr int64_t kQLoc = kQ / kTP;                           // 32 (TP2) / 64 (TP1)
    constexpr int64_t kHD = DSpec::kHeadDim;                      // 512
    constexpr int64_t kQLo = DSpec::kQLoraRank;                   // 1280
    constexpr int64_t kOG = DSpec::kOGroupCount;                  // 8
    constexpr int64_t kOGLoc = kOG / kTP;                         // 4 (TP2) / 8 (TP1)
    constexpr int64_t kOR = DSpec::kOLoraRank;                    // 1024
    constexpr int64_t kE  = DSpec::kNExperts;                     // 384
    constexpr int64_t kEF = DSpec::kFfn;                          // 2304
    constexpr int64_t kShLoc = kEF / kTP;                         // 1152 (TP2) / 2304 (TP1)

    char nm[96];
    auto A = [&](const char* suffix) -> Ref {
        std::snprintf(nm, sizeof nm, "blk.%d.%s", L, suffix);
        return ref(ss, nm, &err);
    };

    b = LayerBlob{};
    b.ds_compress_ratio = DSpec::compress_ratio(L);
    b.ds_is_kv_owner    = DSpec::is_kv_owner(L) ? 1 : 0;
    b.ds_is_idx_owner   = DSpec::is_idx_owner(L) ? 1 : 0;
    b.ds_is_engram      = DSpec::is_engram_layer(L) ? 1 : 0;
    b.is_qsa            = (L >= 2) ? 1 : 0;

    // 1. Base CSA2 Attention (9 tensors on all 40 layers)
    {
        Ref ran  = A("attn_norm.weight");
        Ref rsnk = A("attn_sinks.weight");
        Ref rqa  = A("attn_q_a.weight");
        Ref rqan = A("attn_q_a_norm.weight");
        Ref rqb  = A("attn_q_b.weight");
        Ref rkv  = A("attn_kv.weight");
        Ref rkvn = A("attn_kv_a_norm.weight");
        Ref roa  = A("attn_output_a.weight");
        Ref rob  = A("attn_output_b.weight");
        if (!ran.ok() || !rsnk.ok() || !rqa.ok() || !rqan.ok() || !rqb.ok() ||
            !rkv.ok() || !rkvn.ok() || !roa.ok() || !rob.ok()) return false;

        b.ds_attn_norm  = elems_f32(ran, 0, kH);
        b.ds_attn_sinks = elems_f32(rsnk, (int64_t)rank * kQLoc, kQLoc);
        b.ds_q_a        = gather_rows_native(rqa, nullptr, kQLo, &err);
        b.ds_q_a_norm   = elems_f32(rqan, 0, kQLo);
        b.ds_kv         = gather_rows_native(rkv, nullptr, kHD, &err);
        b.ds_kv_a_norm  = elems_f32(rkvn, 0, kHD);

        std::vector<int64_t> map((size_t)(kQLoc * kHD));
        for (int64_t i = 0; i < kQLoc * kHD; ++i) map[(size_t)i] = (int64_t)rank * (kQLoc * kHD) + i;
        b.ds_q_b = gather_rows_native(rqb, map.data(), kQLoc * kHD, &err);

        // Grouped o_lora stage A: [o_groups, o_lora_rank, 4096] -> shard by o_groups across TP!
        const int64_t oa_rows_loc = kOGLoc * kOR;
        map.resize((size_t)oa_rows_loc);
        for (int64_t i = 0; i < oa_rows_loc; ++i) map[(size_t)i] = (int64_t)rank * oa_rows_loc + i;
        b.ds_out_a = gather_rows_native(roa, map.data(), oa_rows_loc, &err);

        // Stage B: [5120, 8192] -> column-slice [rank * 4096 .. +4096) for TP=2 AR
        const int64_t ob_win[1] = {(int64_t)rank * oa_rows_loc};
        b.ds_out_b = gather_rows_wins(rob, nullptr, kH, ob_win, 1, oa_rows_loc, &err);
        if (b.ds_q_a.empty() || b.ds_q_b.empty() || b.ds_kv.empty() ||
            b.ds_out_a.empty() || b.ds_out_b.empty()) return false;
        b.t_ds_q_a   = rqa.type;
        b.t_ds_q_b   = rqb.type;
        b.t_ds_kv    = rkv.type;
        b.t_ds_out_a = roa.type;
        b.t_ds_out_b = rob.type;
    }

    // 2. Single-Pass mHC (6 tensors on all 40 layers, replicated FP32)
    {
        Ref afn = A("hc_attn_fn.weight"), ab = A("hc_attn_base.weight"), asc = A("hc_attn_scale.weight");
        Ref ffn = A("hc_ffn_fn.weight"),  fb = A("hc_ffn_base.weight"),  fsc = A("hc_ffn_scale.weight");
        if (!afn.ok() || !ab.ok() || !asc.ok() || !ffn.ok() || !fb.ok() || !fsc.ok()) return false;
        b.ds_hc_attn_fn    = elems_f32(afn, 0, kD * DSpec::kHcMixDim);
        b.ds_hc_attn_base  = elems_f32(ab,  0, DSpec::kHcMixDim);
        b.ds_hc_attn_scale = elems_f32(asc, 0, 3);
        b.ds_hc_ffn_fn     = elems_f32(ffn, 0, kD * DSpec::kHcMixDim);
        b.ds_hc_ffn_base   = elems_f32(fb,  0, DSpec::kHcMixDim);
        b.ds_hc_ffn_scale  = elems_f32(fsc, 0, 3);
    }

    // 3. CSA2 Compressor & Indexer Owners
    if (b.ds_is_kv_owner) {
        Ref rckv = A("attn_compressor_kv.weight");
        Ref rcn  = A("attn_compressor_norm.weight");
        Ref rik  = A("indexer.attn_k.weight");
        Ref rikn = A("indexer.k_norm.weight");
        if (!rckv.ok() || !rcn.ok() || !rik.ok() || !rikn.ok()) return false;
        b.ds_comp_kv   = gather_rows_native(rckv, nullptr, kHD, &err);
        b.ds_comp_norm = elems_f32(rcn, 0, kHD);
        b.idxk         = gather_rows_native(rik, nullptr, DSpec::kIdxDim, &err);
        b.idx_kn       = elems_f32(rikn, 0, DSpec::kIdxDim);
        b.t_ds_comp_kv = rckv.type;
        b.t_idxk       = rik.type;
        if (b.ds_compress_ratio > 1) {
            Ref rcg = A("attn_compressor_gate.weight");
            if (!rcg.ok()) return false;
            b.ds_comp_gate   = gather_rows_native(rcg, nullptr, kHD, &err);
            b.t_ds_comp_gate = rcg.type;
        }
    }
    if (b.ds_is_idx_owner) {
        Ref riq  = A("indexer.attn_q_b.weight");
        Ref ripr = A("indexer.proj.weight");
        if (!riq.ok() || !ripr.ok()) return false;
        b.idxq          = gather_rows_native(riq, nullptr, (int64_t)DSpec::kIdxHeads * DSpec::kIdxDim, &err);
        b.ds_idx_proj   = gather_rows_native(ripr, nullptr, DSpec::kIdxHeads, &err);
        b.t_idxq        = riq.type;
        b.t_ds_idx_proj = ripr.type;
    }

    // 4. Engram projections on [1, 14] (196.6B table stays 100% lazy on NVMe!)
    if (b.ds_is_engram) {
        Ref rekv = A("engram_kv.weight");
        Ref reg  = A("engram_gate.weight");
        if (!rekv.ok() || !reg.ok()) return false;
        b.ds_engram_kv   = gather_rows_native(rekv, nullptr, DSpec::kEngramKvOutDim, &err);
        b.ds_engram_gate = elems_f32(reg, 0, kD);
        b.t_ds_engram_kv = rekv.type;
    }

    // 5. MoE Router (FP32 + dual text/VL bias), Shared Expert (TP-split), & Routed Experts (384, native MXFP4/Q2_K/IQ*)
    {
        Ref rfn  = A("ffn_norm.weight");
        Ref rr   = A("ffn_gate_inp.weight");
        Ref rpb  = A("exp_probs_b.bias");
        Ref rpbv = A("exp_probs_b_vl.bias");
        if (!rfn.ok() || !rr.ok() || !rpb.ok() || !rpbv.ok()) return false;
        b.ds_ffn_norm      = elems_f32(rfn, 0, kH);
        b.router           = rows_bf16(rr, nullptr, kE);
        b.ds_exp_probs_b   = elems_f32(rpb, 0, kE);
        b.ds_exp_probs_b_vl= elems_f32(rpbv, 0, kE);

        // Shared expert (gated clamped SwiGLU, TP-split across inter=2304 -> 1152/card)
        Ref rsg = A("ffn_gate_shexp.weight");
        Ref rsu = A("ffn_up_shexp.weight");
        Ref rsd = A("ffn_down_shexp.weight");
        if (!rsg.ok() || !rsu.ok() || !rsd.ok()) return false;
        std::vector<int64_t> smap((size_t)kShLoc);
        for (int64_t i = 0; i < kShLoc; ++i) smap[(size_t)i] = (int64_t)rank * kShLoc + i;
        b.sh_gate = gather_rows_native(rsg, smap.data(), kShLoc, &err);
        b.sh_up   = gather_rows_native(rsu, smap.data(), kShLoc, &err);
        const int64_t swin[1] = {(int64_t)rank * kShLoc};
        b.sh_down = gather_rows_wins(rsd, nullptr, kH, swin, 1, kShLoc, &err);
        if (b.sh_gate.empty() || b.sh_up.empty() || b.sh_down.empty()) return false;
        b.t_shg = rsg.type; b.t_shu = rsu.type; b.t_shd = rsd.type;

        // Routed experts: native MXFP4 / Q2_K / IQ2_XXS / IQ2_XS / IQ1_S / etc.
        Ref rge = A("ffn_gate_exps.weight");
        Ref rue = A("ffn_up_exps.weight");
        Ref rde = A("ffn_down_exps.weight");
        if (!rge.ok() || !rue.ok() || !rde.ok()) return false;
        if (rge.ne0 != kH || rge.ne1 != kEF || rue.ne0 != kH || rue.ne1 != kEF ||
            rde.ne0 != kEF || rde.ne1 != kH) {
            err = "dsv41 routed experts: unexpected shape";
            return false;
        }
        b.ex_native = 1;
        b.ex_gt  = rge.type; b.ex_ut = rue.type; b.ex_dt = rde.type;
        b.ex_rbg = gx::iq_row_bytes(rge.type, kH);
        b.ex_rbu = gx::iq_row_bytes(rue.type, kH);
        b.ex_rbd = gx::iq_row_bytes(rde.type, kEF);
        if (b.ex_rbg <= 0 || b.ex_rbu <= 0 || b.ex_rbd <= 0) {
            err = "dsv41 routed experts: unsupported quant type";
            return false;
        }
        b.ex_gb = (int64_t)kEF * b.ex_rbg;
        b.ex_ub = (int64_t)kEF * b.ex_rbu;
        b.ex_db = (int64_t)kH  * b.ex_rbd;
    }
    return err.empty();
}

// Fills `b` with every tensor rank `rank` needs for layer `L`.
// `fast_q4` bit0 = repack the GDN dense projections (qkv/agate/ssm_out) to Q4_0 SoA,
//           bit1 = repack the QSA ones (attn_q / attn_output) to Q4_0 SoA.
inline bool load_layer(const ShardSet& ss, int L, int rank, LayerBlob& b, std::string& err,
                       int hc_quant = 0, int fast_q4 = 0) {
    if constexpr (gx::ActiveSpec::kFamily == gx::ModelFamily::kNemoChonk95B) {
        (void)hc_quant;
        (void)fast_q4;
        return load_nemochonk_layer(ss, L, rank, b, err, L == gx::nemochonk::kMtpBlockIndex);
    } else if constexpr (gx::ActiveSpec::kFamily == gx::ModelFamily::kDeepSeekV41Flash) {
        (void)hc_quant;
        (void)fast_q4;
        return load_dsv41_layer(ss, L, rank, b, err);
    } else {
    char nm[96];
    auto A = [&](const char* suffix) -> Ref {
        std::snprintf(nm, sizeof nm, "blk.%d.%s", L, suffix);
        // §44.17: the ShardSet resolves the tensor in whichever file owns it, so a split
        // checkpoint needs no per-call alternate-shard bookkeeping (and no shard-count limit).
        return ref(ss, nm, &err);
    };
    b = LayerBlob{};
    b.is_qsa = (gx::ActiveSpec::global_kv_slot(L) >= 0) ? 1 : 0;
    b.swa_slot = gx::ActiveSpec::swa_kv_slot(L);
    std::vector<int64_t> map;

#if GX_ACTIVE_IS_GLIMMER15
    {
        (void)hc_quant;
        (void)fast_q4;
        // Phase 7A: skip any vision tensors cleanly (0 B VRAM), zero HC/GDN/PLE/Indexer/MoE allocations!
        auto read_opt_scale = [&](const char* suffix) -> float {
            std::snprintf(nm, sizeof nm, "blk.%d.%s.scale", L, suffix);
            std::string dummy;
            Ref rs = ref(ss, nm, &dummy);
            if (!rs.ok() || rs.bytes < 4) return 1.0f;
            float sc = 1.0f;
            if (rs.type == gx::kT_F32) std::memcpy(&sc, rs.p, 4);
            else if (rs.type == gx::kT_F16) sc = gx::f16_to_f32(gx::u16_load(rs.p));
            else if (rs.type == gx::kT_BF16) sc = gx::bf16_to_f32(gx::u16_load(rs.p));
            return (std::isfinite(sc) && sc != 0.0f) ? sc : 1.0f;
        };

        // 4 per-layer norms (GGUF already folds +1.0 -> norm_weight_shift(role, false) == 0.0f).
        Ref r_an  = A("attn_norm.weight");
        Ref r_pan = A("post_attention_norm.weight");
        Ref r_fn  = A("ffn_norm.weight");
        Ref r_pfn = A("post_ffw_norm.weight");
        if (!r_an.ok() || !r_pan.ok() || !r_fn.ok() || !r_pfn.ok()) return false;
        b.hc_norm[0]     = elems_f32(r_an,  0, kEmbd);
        b.post_attn_norm = elems_f32(r_pan, 0, kEmbd);
        b.hc_norm[1]     = elems_f32(r_fn,  0, kEmbd);
        b.post_ffn_norm  = elems_f32(r_pfn, 0, kEmbd);
        // Optional synthesized GGUF QK norms (runtime uses parameterless 3.87 / 1.0).
        {
            std::string d0, d1;
            Ref rqn = ref(ss, (std::string("blk.") + std::to_string(L) + ".attn_q_norm.weight").c_str(), &d0);
            Ref rkn = ref(ss, (std::string("blk.") + std::to_string(L) + ".attn_k_norm.weight").c_str(), &d1);
            if (rqn.ok()) b.q_norm = elems_f32(rqn, 0, kHeadDim);
            if (rkn.ok()) b.k_norm = elems_f32(rkn, 0, kHeadDim);
        }

        // Row-split attention projections: Q(2048/card), AttnGate(2048/card), K(128/card), V(128/card)
        constexpr int kLocQ  = gx::ActiveSpec::kLocQDim;
        constexpr int kLocKv = gx::ActiveSpec::kLocKvDim;
        constexpr int kLocF  = gx::ActiveSpec::kLocDenseFfn;

        Ref rq = A("attn_q.weight");
        Ref rk = A("attn_k.weight");
        Ref rv = A("attn_v.weight");
        Ref rg = A("attn_gate.weight");
        Ref ro = A("attn_output.weight");
        Ref rfg = A("ffn_gate.weight");
        Ref rfu = A("ffn_up.weight");
        Ref rfd = A("ffn_down.weight");
        if (!rq.ok() || !rk.ok() || !rv.ok() || !rg.ok() || !ro.ok() ||
            !rfg.ok() || !rfu.ok() || !rfd.ok()) return false;

        map.resize(kLocQ);
        for (int64_t i = 0; i < kLocQ; ++i) map[(size_t)i] = (int64_t)rank * kLocQ + i;
        b.qg = gather_rows_native(rq, map.data(), kLocQ, &err);
        if (b.qg.empty()) return false;
        b.t_qg = rq.type;
        b.attn_gate_g15 = gather_rows_native(rg, map.data(), kLocQ, &err);
        if (b.attn_gate_g15.empty()) return false;
        b.t_attn_gate_g15 = rg.type;

        map.resize(kLocKv);
        for (int64_t i = 0; i < kLocKv; ++i) map[(size_t)i] = (int64_t)rank * kLocKv + i;
        b.k = gather_rows_native(rk, map.data(), kLocKv, &err);
        if (b.k.empty()) return false;
        b.t_k = rk.type;
        b.v = gather_rows_native(rv, map.data(), kLocKv, &err);
        if (b.v.empty()) return false;
        b.t_v = rv.type;

        // Col-split attn_output: [kEmbd, kLocQ] window starting at rank * kLocQ
        {
            const int64_t win0 = (int64_t)rank * kLocQ;
            b.aout = gather_rows_wins(ro, nullptr, kEmbd, &win0, 1, kLocQ, &err);
            if (b.aout.empty()) return false;
            b.t_aout = ro.type;
        }

        // Row-split dense SwiGLU FFN: gate/up [kLocDenseFfn, kEmbd]
        map.resize(kLocF);
        for (int64_t i = 0; i < kLocF; ++i) map[(size_t)i] = (int64_t)rank * kLocF + i;
        b.sh_gate = gather_rows_native(rfg, map.data(), kLocF, &err);
        if (b.sh_gate.empty()) return false;
        b.t_shg = rfg.type;
        b.sh_up = gather_rows_native(rfu, map.data(), kLocF, &err);
        if (b.sh_up.empty()) return false;
        b.t_shu = rfu.type;

        // Col-split dense SwiGLU down: [kEmbd, kLocDenseFfn] window starting at rank * kLocF
        {
            const int64_t win0 = (int64_t)rank * kLocF;
            b.sh_down = gather_rows_wins(rfd, nullptr, kEmbd, &win0, 1, kLocF, &err);
            if (b.sh_down.empty()) return false;
            b.t_shd = rfd.type;
        }

        b.nvfp4_w_scale[0] = read_opt_scale("attn_q");
        b.nvfp4_w_scale[1] = read_opt_scale("attn_k");
        b.nvfp4_w_scale[2] = read_opt_scale("attn_v");
        b.nvfp4_w_scale[3] = read_opt_scale("attn_gate");
        b.nvfp4_w_scale[4] = read_opt_scale("attn_output");
        b.nvfp4_w_scale[5] = read_opt_scale("ffn_gate");
        b.nvfp4_w_scale[6] = read_opt_scale("ffn_up");
        b.nvfp4_w_scale[7] = read_opt_scale("ffn_down");
        return true;
    }
#else
    {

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
#endif
    }  // else (!kNemoChonk95B)
}

// Layer-1 PLE projections (replicated on both cards).
inline bool load_ple(const ShardSet& ss, PleBlob& p, std::string& err) {
    if constexpr (gx::ActiveSpec::kFamily == gx::ModelFamily::kHy41Flash) {
        (void)ss; (void)p; (void)err;
        return true; // Hy4.1-Flash uses lazy O_DIRECT io_uring EngramStore at [1,11,21,31], not Qwen4 PLE!
    }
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
    std::vector<uint8_t> head_rows;   // Q5_K/Q6_K/Q8_0/NVFP4 rows [row_off, +row_cnt), native
    std::vector<uint8_t> o_hc_norm;   // f32 10240 (Qwen4) or f32 6656 output_norm (Glimmer-1.5, shift 0.0!)
    std::vector<uint8_t> o_hc_down;   // bf16 [10240,320] (Qwen4)
    std::vector<uint8_t> o_hc_up;     // bf16 [320,10240] (Qwen4)
    std::vector<uint8_t> output_norm; // f32 [3072] (NemoChonk)
    std::vector<uint8_t> hc_head_read;// f32 [3] (NemoChonk WideResidual3 head collapse)
    uint32_t head_type = gx::kT_Q5_K; // 44.15: Q2_0 ships Q5_K, UD/IQ3 Q6_K, NemoChonk Q8_0
    int32_t  runtime_vocab = kNVocab; // Runtime-driven from output.weight ne1 (handles fine-tunes)
    int32_t  head_row_off  = 0;
    int32_t  head_row_cnt  = kHeadRowsLoc;
    int      head_rows_loc = kHeadRowsLoc;
    float    head_tensor_scale = 1.0f;
    gx::RuntimeVocabLayout vocab_layout{kNVocab, gx::ActiveSpec::kTP};
    std::string tokenizer_pre;
    std::string arch_name;
    // v0.6.0 Wave D1: DeepSeek-V4.1 lazy NVMe Engram shard binding (0 B VRAM, 0 B pinned DDR5!)
    std::string dsv41_engram_shard_path;
    uint64_t    dsv41_engram_file_off = 0;
    uint32_t    dsv41_engram_type     = 0;
};

inline bool load_nemochonk_global(const ShardSet& ss, int rank, GlobalBlob& g, std::string& err) {
    g = GlobalBlob{};
    if (ss.n > 0 && ss.s[0] != nullptr) {
        const auto& gf = ss.s[0]->gguf();
        const std::string arch = gf.get_str("general.architecture", "");
        if (!arch.empty()) {
            if (arch != "nemochonk") {
                err = "load_nemochonk_global: expected general.architecture=nemochonk, got '" + arch + "'";
                return false;
            }
            g.arch_name = arch;
        }
        g.tokenizer_pre = gf.get_str("tokenizer.ggml.pre", "tekken-num3");
    }
    Ref rh = ref(ss, "output.weight", &err);
    if (!rh.ok()) return false;
    const int64_t rb = gx::row_bytes(rh.type, rh.ne0);
    if (rb <= 0 || rh.ne0 != gx::nemochonk::SpecTP2::kEmbd || rh.ne1 <= 0) {
        err = "nemochonk output.weight row shape";
        return false;
    }
    const gx::RuntimeVocabLayout vlay{(int)rh.ne1, gx::ActiveSpec::kTP};
    const int64_t r0 = vlay.row_begin(rank);
    const int64_t rc = vlay.row_count(rank);
    g.head_type     = rh.type;
    g.runtime_vocab = (int32_t)rh.ne1;
    g.head_row_off  = (int32_t)r0;
    g.head_row_cnt  = (int32_t)rc;
    g.head_rows_loc = (int)rc;
    g.vocab_layout  = vlay;
    g.head_rows     = copy_slice(rh, r0 * rb, rc * rb);

    Ref ron = ref(ss, "output_norm.weight", &err);
    Ref rhr = ref(ss, "hc_head_read.weight", &err);
    if (!ron.ok() || !rhr.ok()) return false;
    g.output_norm  = elems_f32(ron, 0, gx::nemochonk::SpecTP2::kEmbd);
    g.hc_head_read = elems_f32(rhr, 0, gx::nemochonk::SpecTP2::kHc);
    return err.empty();
}

inline bool load_dsv41_global(const ShardSet& ss, int rank, GlobalBlob& g, std::string& err) {
    g = GlobalBlob{};
    if (ss.n > 0 && ss.s[0] != nullptr) {
        const auto& gf = ss.s[0]->gguf();
        const std::string arch = gf.get_str("general.architecture", "");
        if (!arch.empty()) {
            if (arch != "deepseek41") {
                err = "load_dsv41_global: expected general.architecture=deepseek41, got '" + arch + "'";
                return false;
            }
            g.arch_name = arch;
        }
        g.tokenizer_pre = gf.get_str("tokenizer.ggml.pre", "deepseek-v3");
    }
    Ref rh = ref(ss, "output.weight", &err);
    if (!rh.ok()) return false;
    const int64_t rb = gx::row_bytes(rh.type, rh.ne0);
    if (rb <= 0 || rh.ne0 != gx::dsv41::Dsv41_TP2_Spec::kEmbd || rh.ne1 <= 0) {
        err = "dsv41 output.weight row shape";
        return false;
    }
    const gx::RuntimeVocabLayout vlay{(int)rh.ne1, gx::ActiveSpec::kTP};
    const int64_t r0 = vlay.row_begin(rank);
    const int64_t rc = vlay.row_count(rank);
    g.head_type     = rh.type;
    g.runtime_vocab = (int32_t)rh.ne1;
    g.vocab_layout  = vlay;
    g.head_row_off  = (int32_t)r0;
    g.head_row_cnt  = (int32_t)rc;
    g.head_rows_loc = (int)rc;
    g.head_rows     = copy_slice(rh, r0 * rb, rc * rb);

    // Final output_norm [5120] (NO hc_head in DeepSeek-V4.1 Single-Pass mHC!)
    Ref ron = ref(ss, "output_norm.weight", &err);
    if (!ron.ok()) return false;
    g.output_norm = elems_f32(ron, 0, gx::dsv41::Dsv41_TP2_Spec::kEmbd);

    // Record lazy NVMe Engram shard path/offset without mapping/allocating 103-195 GiB!
    for (int si = 0; si < ss.n; ++si) {
        if (!ss.s[si]) continue;
        const auto& gf = ss.s[si]->gguf();
        for (const auto& t : gf.tensors) {
            if (t.name == "per_layer_token_embd.weight") {
                g.dsv41_engram_shard_path = gf.path;
                g.dsv41_engram_file_off   = gf.data_offset + t.offset;
                g.dsv41_engram_type       = t.type;
                break;
            }
        }
        if (!g.dsv41_engram_shard_path.empty()) break;
    }
    return err.empty();
}

inline bool load_global(const ShardSet& ss, int rank, GlobalBlob& g, std::string& err) {
    if constexpr (gx::ActiveSpec::kFamily == gx::ModelFamily::kNemoChonk95B) {
        return load_nemochonk_global(ss, rank, g, err);
    } else if constexpr (gx::ActiveSpec::kFamily == gx::ModelFamily::kDeepSeekV41Flash) {
        return load_dsv41_global(ss, rank, g, err);
    } else if constexpr (gx::ActiveSpec::kFamily == gx::ModelFamily::kHy41Flash) {
        // Validate general.architecture == "hy_v4_flash" when present in shard 0 GGUF KV
        if (ss.n > 0 && ss.s[0] != nullptr) {
            const gx::GgufValue* va = ss.s[0]->gguf().find("general.architecture");
            if (va != nullptr && va->kind == gx::GgufValue::kString && va->s != "hy_v4_flash") {
                err = "expected general.architecture=hy_v4_flash, got " + va->s;
                return false;
            }
        }
        Ref rh = ref(ss, "output.weight", &err);
        if (!rh.ok()) return false;
        const int64_t rb = gx::row_bytes(rh.type, rh.ne0);
        if (rb <= 0 || rh.ne0 != kEmbd) { err = "hy41 output.weight row shape"; return false; }
        const int64_t n_vocab = rh.ne1;
        const gx::RuntimeVocabLayout vlay{(int)n_vocab, gx::ActiveSpec::kTP};
        g.head_type     = rh.type;
        g.runtime_vocab = (int32_t)n_vocab;
        g.vocab_layout  = vlay;
        g.head_row_off  = (int32_t)vlay.row_begin(rank);
        g.head_row_cnt  = (int32_t)vlay.row_count(rank);
        g.head_rows_loc = (int)vlay.row_count(rank);
        g.head_rows     = copy_slice(rh, (int64_t)vlay.row_begin(rank) * rb, (int64_t)vlay.row_count(rank) * rb);
        return err.empty();
    } else {
    Ref rh = ref(ss, "output.weight", &err);
    if (!rh.ok()) return false;
    const int64_t rb = gx::row_bytes(rh.type, rh.ne0);
    if (rb <= 0 || rh.ne0 != kEmbd) { err = "output.weight row shape"; return false; }
    g.head_type = rh.type;
#if GX_ACTIVE_IS_GLIMMER15
    {
        g.runtime_vocab = (int32_t)rh.ne1;
        g.vocab_layout  = gx::RuntimeVocabLayout{g.runtime_vocab, gx::ActiveSpec::kTP};
        if (!g.vocab_layout.valid()) { err = "invalid RuntimeVocabLayout for output.weight"; return false; }
        const int64_t r_beg = g.vocab_layout.row_begin(rank);
        const int64_t r_cnt = g.vocab_layout.row_count(rank);
        g.head_row_off  = (int32_t)r_beg;
        g.head_row_cnt  = (int32_t)r_cnt;
        g.head_rows_loc = (int)r_cnt;
        g.head_rows = copy_slice(rh, r_beg * rb, r_cnt * rb);
        // CRITICAL Catch #2: output_norm.weight ALWAYS uses shift 0.0 (NEVER +1.0!).
        Ref rn = ref(ss, "output_norm.weight", &err);
        if (!rn.ok()) return false;
        g.o_hc_norm = elems_f32(rn, 0, kEmbd);
        g.o_hc_down.clear();
        g.o_hc_up.clear();
        // Optional NVFP4 output.scale (F32[1])
        std::string dummy;
        Ref rsc = ref(ss, "output.scale", &dummy);
        g.head_tensor_scale = 1.0f;
        if (rsc.ok() && rsc.bytes >= 4) {
            float sc = 1.0f;
            if (rsc.type == gx::kT_F32) std::memcpy(&sc, rsc.p, 4);
            else if (rsc.type == gx::kT_F16) sc = gx::f16_to_f32(gx::u16_load(rsc.p));
            else if (rsc.type == gx::kT_BF16) sc = gx::bf16_to_f32(gx::u16_load(rsc.p));
            if (std::isfinite(sc) && sc != 0.0f) g.head_tensor_scale = sc;
        }
        return err.empty();
    }
#else
    {
    g.runtime_vocab = (int32_t)rh.ne1;
    g.head_row_off = rank * kHeadRowsLoc;
    g.head_row_cnt = kHeadRowsLoc;
    g.head_rows_loc = kHeadRowsLoc;
    g.vocab_layout  = gx::RuntimeVocabLayout{kNVocab, gx::ActiveSpec::kTP};
    g.head_tensor_scale = 1.0f;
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
#endif
    }  // else (!kNemoChonk95B)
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

// ============================================================================
// Hy4.1-Flash ("hy_v4_flash") Per-Layer & Global Sharded Tensor Blobs
// ============================================================================
// Strictly additive for ModelFamily::kHy41Flash; zero impact on Qwen4 LayerBlob!
struct Hy41LayerBlob {
    int  layer        = 0;
    bool is_sparse    = false;
    bool is_moe       = false;
    int  n_q_heads    = 32;  // 32 Sparse / 64 SWA (from ActiveSpec::q_heads_of(L))
    int  loc_q_heads  = 16;  // 16 Sparse / 32 SWA on TP=2
    int  engram_slot  = -1;  // 0..3 at [1,11,21,31], else -1

    // iHC
    std::vector<uint8_t> hc_attn_fn, hc_attn_base, hc_attn_scale;
    std::vector<uint8_t> hc_ffn_fn, hc_ffn_base, hc_ffn_scale;
    uint32_t t_hc_attn_fn = 0, t_hc_ffn_fn = 0;

    // MLA
    std::vector<uint8_t> attn_norm, wq_a, wq_a_norm, wq_b, wkv_a, wkv_a_norm;
    std::vector<uint8_t> wk_b, wv_b, attn_gate, attn_sinks, wo, post_attn_norm;
    uint32_t t_wq_a = 0, t_wq_b = 0, t_wkv_a = 0, t_wk_b = 0, t_wv_b = 0, t_attn_gate = 0, t_wo = 0;

    // kpool=4 Indexer (12 Sparse layers only)
    std::vector<uint8_t> idx_wk, idx_k_norm, idx_wq_b, idx_proj;
    std::vector<uint8_t> comp_val, comp_gate, comp_ape, comp_norm;
    uint32_t t_idx_wk = 0, t_idx_wq_b = 0, t_idx_proj = 0, t_comp_val = 0, t_comp_gate = 0;

    // FFN (L0 Dense 13824 vs L1..41 LatentMoE)
    std::vector<uint8_t> ffn_norm, post_ffw_norm;
    std::vector<uint8_t> dense_gate, dense_up, dense_down;
    uint32_t t_dense_gate = 0, t_dense_up = 0, t_dense_down = 0;

    std::vector<uint8_t> router_w, exp_bias, routed_down, routed_up;
    std::vector<uint8_t> sh_gate, sh_up, sh_down;
    uint32_t t_router = 0, t_routed_down = 0, t_routed_up = 0;
    uint32_t t_sh_gate = 0, t_sh_up = 0, t_sh_down = 0;

    // 4x Engram fusion weights ([1, 11, 21, 31])
    std::vector<uint8_t> engram_lookup_norm, engram_kv, engram_kv_b;
    std::vector<uint8_t> engram_gate, engram_pre_gamma, engram_hc_scale;
    uint32_t t_engram_kv = 0;
};

struct Hy41GlobalBlob {
    std::vector<uint8_t> token_embd;
    std::vector<uint8_t> output_w;
    std::vector<uint8_t> output_norm;
    std::vector<uint8_t> output_hc_fn;
    std::vector<uint8_t> output_hc_base;
    float    output_hc_scale = 1.0f;
    uint32_t t_token_embd    = 0;
    uint32_t t_output_w      = 0;
    int      n_vocab         = 120832;
    // Shard-2 Engram backing file info (never GPU-pinned; passed to EngramStore::init_nvme_direct)
    std::string engram_shard_path;
    uint64_t    engram_table_file_off = 0;
    uint32_t    engram_ggml_type      = 20u; // GGML_TYPE_IQ4_NL default
};

inline bool load_hy41_global(const ShardSet& ss, int rank, Hy41GlobalBlob& g, std::string& err) {
    if (ss.n > 0 && ss.s[0] != nullptr) {
        const gx::GgufValue* va = ss.s[0]->gguf().find("general.architecture");
        if (va != nullptr && va->kind == gx::GgufValue::kString && va->s != "hy_v4_flash") {
            err = "load_hy41_global: expected general.architecture=hy_v4_flash, got " + va->s;
            return false;
        }
    }
    Ref re = ref(ss, "token_embd.weight", &err);
    Ref ro = ref(ss, "output.weight", &err);
    Ref rn = ref(ss, "output_norm.weight", &err);
    Ref hf = ref(ss, "output_hc_fn.weight", &err);
    Ref hb = ref(ss, "output_hc_base.weight", &err);
    Ref hs = ref(ss, "output_hc_scale.weight", &err);
    if (!re.ok() || !ro.ok() || !rn.ok() || !hf.ok() || !hb.ok() || !hs.ok()) return false;

    g.n_vocab      = (int)ro.ne1;
    g.t_token_embd = re.type;
    g.t_output_w   = ro.type;
    const gx::RuntimeVocabLayout vlay{g.n_vocab, gx::ActiveSpec::kTP};
    const int64_t rb_o = gx::row_bytes(ro.type, ro.ne0);
    if (rb_o <= 0) { err = "hy41 output.weight unsupported type"; return false; }

    g.token_embd.assign(re.p, re.p + (size_t)re.bytes);
    g.output_w      = copy_slice(ro, (int64_t)vlay.row_begin(rank) * rb_o, (int64_t)vlay.row_count(rank) * rb_o);
    g.output_norm   = copy_f32_n(rn, 0, kEmbd);
    g.output_hc_fn  = copy_f32_n(hf, 0, 4ll * kD);
    g.output_hc_base = copy_f32_n(hb, 0, 4);
    {
        std::vector<uint8_t> sc = copy_f32_n(hs, 0, 1);
        if (sc.size() == sizeof(float)) std::memcpy(&g.output_hc_scale, sc.data(), sizeof(float));
    }

    // Locate shard-2 `per_layer_token_embd.weight` without loading it into RAM/VRAM!
    for (int i = 0; i < ss.n; ++i) {
        const gx::Shard* sp = ss.s[i];
        if (!sp) continue;
        const gx::GgufTensor* pt = sp->find("per_layer_token_embd.weight");
        if (pt != nullptr) {
            g.engram_shard_path     = sp->path();
            g.engram_table_file_off = sp->data_offset() + pt->offset;
            g.engram_ggml_type      = pt->type;
#if defined(__linux__)
            if (sp->fd() >= 0) (void)::posix_fadvise(sp->fd(), 0, 0, POSIX_FADV_DONTNEED);
#endif
            break;
        }
    }
    return err.empty();
}

inline bool load_hy41_layer(const ShardSet& ss, int L, int rank, Hy41LayerBlob& b, std::string& err) {
    if (L < 0 || L >= gx::Hy41FlashSpecT<2>::kLayers) {
        err = "hy41 layer out of range (optional blk.42 MTP skipped)";
        return false;
    }
    auto A = [&](const char* suf) -> Ref {
        char nm[128];
        std::snprintf(nm, sizeof nm, "blk.%d.%s", L, suf);
        return ref(ss, nm, &err);
    };
    auto copy_all = [](const Ref& r, std::vector<uint8_t>& dst, uint32_t& ty) {
        ty = r.type;
        dst.assign(r.p, r.p + (size_t)r.bytes);
    };

    const bool sparse = gx::Hy41FlashSpecT<2>::is_sparse_layer(L);
    const int  nH     = gx::Hy41FlashSpecT<2>::q_heads_of(L); // 32 Sparse / 64 SWA!
    const int  tp     = gx::ActiveSpec::kTP;
    const int  nH_loc = nH / tp;
    b.layer       = L;
    b.is_sparse   = sparse;
    b.is_moe      = (L >= 1);
    b.n_q_heads   = nH;
    b.loc_q_heads = nH_loc;
    b.engram_slot = gx::Hy41FlashSpecT<2>::engram_slot_of(L);

    // iHC weights
    Ref haf = A("hc_attn_fn.weight"), hab = A("hc_attn_base.weight"), has = A("hc_attn_scale.weight");
    Ref hff = A("hc_ffn_fn.weight"),  hfb = A("hc_ffn_base.weight"),  hfs = A("hc_ffn_scale.weight");
    if (!haf.ok() || !hab.ok() || !has.ok() || !hff.ok() || !hfb.ok() || !hfs.ok()) return false;
    copy_all(haf, b.hc_attn_fn, b.t_hc_attn_fn);
    b.hc_attn_base  = copy_f32_n(hab, 0, 8);
    b.hc_attn_scale = copy_f32_n(has, 0, 2);
    copy_all(hff, b.hc_ffn_fn, b.t_hc_ffn_fn);
    b.hc_ffn_base   = copy_f32_n(hfb, 0, 8);
    b.hc_ffn_scale  = copy_f32_n(hfs, 0, 2);

    // MLA weights (32H Sparse -> 16H/card; 64H SWA -> 32H/card)
    Ref an = A("attn_norm.weight"), qa = A("attn_q_a.weight"), qan = A("attn_q_a_norm.weight");
    Ref qb = A("attn_q_b.weight"), kva = A("attn_kv_a_mqa.weight"), kvan = A("attn_kv_a_norm.weight");
    Ref kb = A("attn_k_b.weight"), vb = A("attn_v_b.weight"), ag = A("attn_gate.weight");
    Ref sk = A("attn_sinks.weight"), wo = A("attn_output.weight"), pan = A("post_attention_norm.weight");
    if (!an.ok() || !qa.ok() || !qan.ok() || !qb.ok() || !kva.ok() || !kvan.ok() ||
        !kb.ok() || !vb.ok() || !ag.ok() || !sk.ok() || !wo.ok() || !pan.ok()) return false;

    b.attn_norm      = copy_f32_n(an, 0, kEmbd);
    copy_all(qa, b.wq_a, b.t_wq_a);
    b.wq_a_norm      = copy_f32_n(qan, 0, 1024);
    copy_all(kva, b.wkv_a, b.t_wkv_a);
    b.wkv_a_norm     = copy_f32_n(kvan, 0, 512);
    b.post_attn_norm = copy_f32_n(pan, 0, kEmbd);

    const int64_t rb_qb = gx::row_bytes(qb.type, qb.ne0);
    const int64_t rb_ag = gx::row_bytes(ag.type, ag.ne0);
    const int64_t h_qb_rows = (int64_t)nH_loc * 256;
    b.t_wq_b      = qb.type;
    b.wq_b        = copy_slice(qb, (int64_t)rank * h_qb_rows * rb_qb, h_qb_rows * rb_qb);
    b.t_attn_gate = ag.type;
    b.attn_gate   = copy_slice(ag, (int64_t)rank * h_qb_rows * rb_ag, h_qb_rows * rb_ag);
    b.attn_sinks  = copy_f32_n(sk, (int64_t)rank * nH_loc, nH_loc);

    const int64_t kb_per_h = (int64_t)kb.bytes / nH;
    const int64_t vb_per_h = (int64_t)vb.bytes / nH;
    b.t_wk_b = kb.type;
    b.wk_b   = copy_slice(kb, (int64_t)rank * nH_loc * kb_per_h, (int64_t)nH_loc * kb_per_h);
    b.t_wv_b = vb.type;
    b.wv_b   = copy_slice(vb, (int64_t)rank * nH_loc * vb_per_h, (int64_t)nH_loc * vb_per_h);

    // attn_output K-split across TP ranks (1 FP32 AR -> post_attention_norm)
    b.t_wo = wo.type;
    if (tp == 1) {
        b.wo.assign(wo.p, wo.p + (size_t)wo.bytes);
    } else {
        const int64_t full_rb = gx::row_bytes(wo.type, wo.ne0);
        const int64_t half_rb = full_rb / 2;
        b.wo.resize((size_t)wo.ne1 * (size_t)half_rb);
        for (int64_t row = 0; row < wo.ne1; ++row) {
            std::memcpy(b.wo.data() + (size_t)row * (size_t)half_rb,
                        wo.p + (size_t)row * (size_t)full_rb + (size_t)rank * (size_t)half_rb,
                        (size_t)half_rb);
        }
    }

    // 12 Sparse MLA layers: replicated kpool=4 gated indexer
    if (sparse) {
        Ref ik = A("indexer.attn_k.weight"), ikn = A("indexer.k_norm.weight");
        Ref iq = A("indexer.attn_q_b.weight"), ip = A("indexer.proj.weight");
        Ref cv = A("indexer_compressor_value.weight"), cg = A("indexer_compressor_gate.weight");
        Ref ca = A("indexer_compressor_ape.weight"), cn = A("indexer_compressor_norm.weight");
        if (!ik.ok() || !ikn.ok() || !iq.ok() || !ip.ok() ||
            !cv.ok() || !cg.ok() || !ca.ok() || !cn.ok()) return false;
        copy_all(ik, b.idx_wk, b.t_idx_wk);
        b.idx_k_norm = copy_f32_n(ikn, 0, 128);
        copy_all(iq, b.idx_wq_b, b.t_idx_wq_b);
        copy_all(ip, b.idx_proj, b.t_idx_proj);
        copy_all(cv, b.comp_val, b.t_comp_val);
        copy_all(cg, b.comp_gate, b.t_comp_gate);
        b.comp_ape  = copy_f32_n(ca, 0, 4 * 128);
        b.comp_norm = copy_f32_n(cn, 0, 128);
    }

    // FFN norms
    Ref fn = A("ffn_norm.weight"), pfn = A("post_ffw_norm.weight");
    if (!fn.ok() || !pfn.ok()) return false;
    b.ffn_norm      = copy_f32_n(fn, 0, kEmbd);
    b.post_ffw_norm = copy_f32_n(pfn, 0, kEmbd);

    if (!b.is_moe) {
        // L=0 Dense 13824 (row-split gate/up, K-split down, UNCLAMPED SwiGLU)
        Ref dg = A("ffn_gate.weight"), du = A("ffn_up.weight"), dd = A("ffn_down.weight");
        if (!dg.ok() || !du.ok() || !dd.ok()) return false;
        const int64_t loc_d = 13824 / tp;
        const int64_t rbg = gx::row_bytes(dg.type, dg.ne0);
        const int64_t rbu = gx::row_bytes(du.type, du.ne0);
        b.t_dense_gate = dg.type;
        b.dense_gate   = copy_slice(dg, (int64_t)rank * loc_d * rbg, loc_d * rbg);
        b.t_dense_up   = du.type;
        b.dense_up     = copy_slice(du, (int64_t)rank * loc_d * rbu, loc_d * rbu);
        b.t_dense_down = dd.type;
        if (tp == 1) {
            b.dense_down.assign(dd.p, dd.p + (size_t)dd.bytes);
        } else {
            const int64_t full_rb = gx::row_bytes(dd.type, dd.ne0);
            const int64_t half_rb = full_rb / 2;
            b.dense_down.resize((size_t)dd.ne1 * (size_t)half_rb);
            for (int64_t row = 0; row < dd.ne1; ++row) {
                std::memcpy(b.dense_down.data() + (size_t)row * (size_t)half_rb,
                            dd.p + (size_t)row * (size_t)full_rb + (size_t)rank * (size_t)half_rb,
                            (size_t)half_rb);
            }
        }
    } else {
        // L=1..41 LatentMoE (routed experts loaded via expert_pool_both skipping L=0!)
        Ref rw = A("ffn_gate_inp.weight"), eb = A("exp_probs_b.bias");
        Ref rd = A("ffn_routed_down.weight"), ru = A("ffn_routed_up.weight");
        Ref sg = A("ffn_gate_shexp.weight"), su = A("ffn_up_shexp.weight"), sd = A("ffn_down_shexp.weight");
        if (!rw.ok() || !eb.ok() || !rd.ok() || !ru.ok() || !sg.ok() || !su.ok() || !sd.ok()) return false;
        copy_all(rw, b.router_w, b.t_router);
        b.exp_bias = copy_f32_n(eb, 0, 512);
        copy_all(rd, b.routed_down, b.t_routed_down);
        copy_all(ru, b.routed_up, b.t_routed_up);
        copy_all(sg, b.sh_gate, b.t_sh_gate);
        copy_all(su, b.sh_up, b.t_sh_up);
        copy_all(sd, b.sh_down, b.t_sh_down);
    }

    // 4x No-Conv Engram fusion weights at 0-based [1, 11, 21, 31]
    if (b.engram_slot >= 0) {
        Ref eln = A("engram_lookup_norm.weight"), ekv = A("engram_kv.weight"), ekvb = A("engram_kv_b.weight");
        Ref eg  = A("engram_gate.weight"), epg = A("engram_pre_gamma.weight"), ehcs = A("engram_hc_scale.weight");
        if (!eln.ok() || !ekv.ok() || !ekvb.ok() || !eg.ok() || !epg.ok() || !ehcs.ok()) return false;
        b.engram_lookup_norm = copy_f32_n(eln, 0, 16 * 96);
        copy_all(ekv, b.engram_kv, b.t_engram_kv);
        b.engram_kv_b        = copy_f32_n(ekvb, 0, 5ll * kEmbd);
        b.engram_gate        = copy_f32_n(eg, 0, 4ll * kEmbd);
        b.engram_pre_gamma   = copy_f32_n(epg, 0, kEmbd);
        b.engram_hc_scale    = copy_f32_n(ehcs, 0, 4ll * kEmbd);
    }
    return err.empty();
}

}  // namespace tp2
}  // namespace gx
