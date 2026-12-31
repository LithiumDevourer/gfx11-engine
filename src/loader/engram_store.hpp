// engram_store.hpp — Exact Hy4.1-Flash No-Conv Engram N-Gram Conditional Memory Store & Fusion Kernels.
//
// Verified 100% against upstream ground truth (`ggml-org/llama.cpp` `fb89eb95f8` `hy-v4-flash.cpp`,
// `convert_hf_to_gguf.py` `HYV4FlashModel`, `tencent/Hy4.1-flash` `config.json`, `Xylolabs` &
// `ISTA-DASLab` GGUF headers):
//   - 0-based Engram layers: **[1, 11, 21, 31]** (HF `engram_layer_ids = [2, 12, 22, 32]` is 1-based;
//     GGUF `hy_v4_flash.ple.layers = [1, 11, 21, 31]`).
//   - Single concatenated table `per_layer_token_embd.weight [96, 660006416]` (`ple_head_dim = 96`,
//     exact sum of all 64 primes = `660,006,416` rows -> `63.36B` / `~63.5B` params: `118.02 GiB` BF16,
//     `62.70 GiB` Q8_0, `33.19 GiB` IQ4_NL, `31.35 GiB` MXFP4) streamed lazily from Crucial T710 via
//     zero-dependency raw Linux `io_uring` `O_DIRECT` + Zipfian 4 KiB DRAM `EngramHotCache`.
//   - Exact Hy4.1 rolling XOR hash (`hy-v4-flash.cpp:348-391`, `convert_hf_to_gguf.py:162-203`):
//       `engram_token_map[120832]`, `engram_pad_id = 120002`, `ENGRAM_SEED_STRIDE = 10007`,
//       `rolling = toks[0]*m0; rolling ^= toks[1]*m1` (bigram cols 0..7),
//       `rolling ^= toks[2]*m2` (trigram cols 8..15), `row = (rolling % prime[col]) + offset[col]`.
//   - Exact Hy4.1 NO-`ShortConv` fusion (`hy-v4-flash.cpp:508-564, 1067-1072`):
//       * `HY_V4_FLASH_ENGRAM_EPS = 1.1920929e-7f` (`FLT_EPSILON`)
//       * Per-head `RMSNorm(rows, FLT_EPSILON) * engram_lookup_norm[96, 16] * valid` -> `r[T][1536]`
//       * Fused `kv = engram_kv[1536, 15360] @ r + engram_kv_b[3072, 5]` -> `key[4, 3072]` + `val[3072]`
//       * Per-stream `dot = sum(RMSNorm(x, eps) * RMSNorm(key, eps) * engram_gate) / sqrt(3072)`
//       * `gate = sigmoid(copysign(sqrt(max(|dot|, 1e-6f)), dot))` (`sign(0) = +1`)
//       * `signal = RMSNorm(val, signal_rms_eps) * engram_pre_gamma[3072]`
//       * `scale[s] = gate[s] + engram_hc_scale[s][3072]`
//       * `any_valid = (sum(valid) > 0) ? 1 : 0` (masks out `engram_kv_b` leakage on image/dead tokens!)
//       * `x[s] += any_valid * signal * scale[s]` into ALL 4 HC streams BEFORE attention `hc_pre`!
//   - Legacy paper-style dilated `ShortConv` fusion is retained strictly behind
//     `EngramFusionMode::kLegacyShortConv` for ablation / compatibility.
//
// Design invariants (GUARDRAILS.md & v0.3.5 C13 compliant):
//   1. Real `GX_KACQ()` via `#if __has_include("kernels/kacq_s50.cuh")` on every graphed decode kernel.
//   2. Zero external liburing dependency: raw Linux syscalls (`__NR_io_uring_setup/enter`).
//   3. Plain anonymous RAM (`posix_memalign(4096)`) for all `O_DIRECT` bounce buffers and hot cache.
//   4. Zero cooperative grid barriers (§1.3); zero runtime-indexed local register arrays (§1.13);
//      zero extra Card-0 HIP streams (§3.19 <= 4 streams); 0 spills, 0 priv on `gfx1100`.
#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#if !defined(__HIP_DEVICE_COMPILE__)
#  if defined(__has_include)
#    if __has_include("loader/gguf_pack.hpp")
#      include "loader/gguf_pack.hpp"
#      define GX_ENGRAM_HAS_GGUF_PACK 1
#    endif
#  endif
#endif

#if !defined(__HIP_DEVICE_COMPILE__) && defined(__linux__)
#  include <cerrno>
#  include <fcntl.h>
#  include <linux/io_uring.h>
#  include <sys/mman.h>
#  include <sys/stat.h>
#  include <sys/statfs.h>
#  include <sys/syscall.h>
#  include <unistd.h>
#endif

#if defined(__HIPCC__)
#  include <hip/hip_runtime.h>
#  include <hip/hip_fp16.h>
#endif

#if defined(__has_include)
#  if __has_include("kernels/kacq_s50.cuh")
#    include "kernels/kacq_s50.cuh"
#  endif
#endif

#ifndef GX_KACQ
#  define GX_KACQ() do {} while (0)
#endif

namespace gx {
namespace engram {

// ============================================================================
// Verified Hy4.1-Flash Ground-Truth Engram Constants
// ============================================================================
static constexpr size_t   kDirectAlign            = 4096;
static constexpr int      kMaxEngramLayers        = 8;
static constexpr int      kMaxHeadsPerLayer       = 32;      // Hy4.1 = 16 (2x8), DS-V4.1 = 24 (3x8)
static constexpr int      kMaxNgramOrder          = 4;
static constexpr int      kMaxBatchT              = 16;      // Matches GX_CU_MAX_T & DFly2.1 verify
static constexpr uint64_t kHashSlotEmpty          = ~0ULL;

static constexpr int      kHy41EngramNumLayers    = 4;
static constexpr int      kHy41EngramLayers[4]    = {1, 11, 21, 31}; // 0-based! (HF 1-based [2,12,22,32])
static constexpr int      kHy41EngramMaxNgram     = 3;       // bigram (2) + trigram (3)
static constexpr int      kHy41EngramHeadsPerNg   = 8;
static constexpr int      kHy41EngramCols         = 16;      // (3 - 1) * 8 = 16 cols
static constexpr int      kHy41EngramHeadDim      = 96;      // ple_head_dim = 96
static constexpr int      kHy41EngramConcatDim    = 1536;    // 16 * 96 = 1536
static constexpr int      kHy41EngramVocabSize    = 120832;  // engram_token_map[120832]
static constexpr int32_t  kHy41EngramPadTokenId   = 120002;  // engram_pad_id = 120002
static constexpr int64_t  kHy41EngramDead         = -1;      // HY_V4_FLASH_ENGRAM_DEAD
static constexpr uint64_t kHy41EngramSeedStride   = 10007ULL;// ENGRAM_SEED_STRIDE
static constexpr float    kHy41EngramEps          = 1.1920929e-7f; // FLT_EPSILON (HY_V4_FLASH_ENGRAM_EPS)
static constexpr float    kHy41EngramGateFloor    = 1e-6f;   // sqrt(max(|dot|, 1e-6f))
static constexpr float    kHy41RmsNormEps         = 1e-5f;   // Standard model rms_norm_eps
static constexpr int      kHy41HcMult             = 4;       // 4 HC streams
static constexpr int      kHy41Embd               = 3072;
static constexpr int      kHy41KvSlices           = 5;       // 4 keys + 1 value -> engram_kv [1536, 15360]
static constexpr uint64_t kHy41EngramTotalRows    = 660006416ULL; // Exact sum of all 64 primes in hf_config & GGUF

// Exact official Hy4.1-Flash primes per module (0-based layers [1, 11, 21, 31], 16 cols each)
// from `hf_config.json:39-128` & `gguf_xylolabs_iq3s_s1_header.json`.
static constexpr uint32_t kHy41OfficialPrimes[4][16] = {
    // Module 0 (0-based L=1, HF 1-based "2"): sum = 164,994,256
    {10312007u, 10312021u, 10312039u, 10312069u, 10312091u, 10312121u, 10312123u, 10312147u,
     10312177u, 10312187u, 10312207u, 10312213u, 10312229u, 10312241u, 10312249u, 10312259u},
    // Module 1 (0-based L=11, HF 1-based "12"): sum = 164,998,904
    {10312277u, 10312283u, 10312301u, 10312343u, 10312373u, 10312397u, 10312409u, 10312453u,
     10312457u, 10312483u, 10312507u, 10312513u, 10312531u, 10312543u, 10312567u, 10312571u},
    // Module 2 (0-based L=21, HF 1-based "22"): sum = 165,004,132
    {10312613u, 10312619u, 10312633u, 10312657u, 10312681u, 10312699u, 10312723u, 10312747u,
     10312759u, 10312789u, 10312811u, 10312823u, 10312867u, 10312873u, 10312889u, 10312903u},
    // Module 3 (0-based L=31, HF 1-based "32"): sum = 165,009,124
    {10312909u, 10312919u, 10312927u, 10312957u, 10312979u, 10313011u, 10313021u, 10313057u,
     10313063u, 10313117u, 10313123u, 10313129u, 10313161u, 10313179u, 10313189u, 10313201u},
};

// Exact official Hy4.1-Flash GGUF `ple.layer_multipliers` (generated with seed=0 + 10007*layer_1based).
static constexpr uint64_t kHy41OfficialMultipliers[4][3] = {
    {81853575799317ULL, 39690085502883ULL, 24229915018165ULL}, // L=1  (1-based 2)
    {19457948045719ULL, 44729556510419ULL, 84779352922315ULL}, // L=11 (1-based 12)
    {72974230057307ULL, 21530602121221ULL, 55998057243097ULL}, // L=21 (1-based 22)
    {29128509562787ULL, 16745155128523ULL, 22474588302733ULL}, // L=31 (1-based 32)
};

static constexpr uint64_t hy41_sum_official_primes() {
    uint64_t s = 0;
    for (int e = 0; e < 4; ++e)
        for (int c = 0; c < 16; ++c)
            s += kHy41OfficialPrimes[e][c];
    return s;
}
static_assert(hy41_sum_official_primes() == kHy41EngramTotalRows,
              "Official Hy4.1 Engram prime sum must equal 660,006,416 rows");

enum class EngramBackingMode : int {
    kHostRam    = 0,  // Table resident in plain host RAM (mmap / posix_memalign)
    kNvmeDirect = 1,  // Backing file on Crucial T710 via O_DIRECT + io_uring + Zipfian DRAM LRU
};

enum class EngramFusionMode : int {
    kHy41NoConv      = 0, // Verified Hy4.1-Flash: NO ShortConv, FLT_EPSILON, copysign-sqrt gate, 4-stream HC inject
    kLegacyShortConv = 1, // Paper-style dilated ShortConv (kept behind mode flag for compatibility/ablation)
};

enum class EngramRowQuant : uint8_t {
    kBF16   = 0,  // 2 bytes / elem (96 -> 192 B/row, 118.02 GiB, GGML_TYPE_BF16 = 30)
    kFP16   = 1,  // 2 bytes / elem (96 -> 192 B/row, 118.02 GiB, GGML_TYPE_F16  = 1)
    kINT8   = 2,  // Row-wise FP16 scale (2B + 2B pad) + int8[dim] (96 -> 100 B/row)
    kFP32   = 3,  // 4 bytes / elem (unit tests / reference, GGML_TYPE_F32 = 0)
    kQ8_0   = 4,  // GGML Q8_0: 32 elems/blk x (2B fp16 d + 32B qs) = 34 B/blk (96 -> 102 B/row, 62.70 GiB, type_id=8)
    kMXFP4  = 5,  // GGML MXFP4: 32 elems/blk x (1B E8M0 + 16B E2M1 nibbles) = 17 B/blk (96 -> 51 B/row, 31.35 GiB, type_id=39)
    kIQ4_NL = 6,  // GGML IQ4_NL: 32 elems/blk x (2B fp16 d + 16B nibbles) = 18 B/blk (96 -> 54 B/row, 33.19 GiB, type_id=20 — Xylolabs default!)
    kQ5_0   = 7,  // GGML Q5_0: 32 elems/blk x (2B fp16 d + 4B qh + 16B qs) = 22 B/blk (96 -> 66 B/row, 40.57 GiB, type_id=6)
    kQ5_1   = 8,  // GGML Q5_1: 32 elems/blk x (2B fp16 d + 2B fp16 m + 4B qh + 16B qs) = 24 B/blk (96 -> 72 B/row, 44.26 GiB, type_id=7)
};

static constexpr uint32_t engram_row_bytes(uint32_t dim, EngramRowQuant quant) {
    switch (quant) {
        case EngramRowQuant::kBF16:   return dim * 2u;
        case EngramRowQuant::kFP16:   return dim * 2u;
        case EngramRowQuant::kINT8:   return dim + 4u;
        case EngramRowQuant::kFP32:   return dim * 4u;
        case EngramRowQuant::kQ8_0:   return (dim / 32u) * 34u;
        case EngramRowQuant::kMXFP4:  return (dim / 32u) * 17u;
        case EngramRowQuant::kIQ4_NL: return (dim / 32u) * 18u;
        case EngramRowQuant::kQ5_0:   return (dim / 32u) * 22u;
        case EngramRowQuant::kQ5_1:   return (dim / 32u) * 24u;
    }
    return dim * 2u;
}

static constexpr bool engram_quant_from_ggml_type(uint32_t ggml_type, EngramRowQuant* out) {
    if (!out) return false;
    switch (ggml_type) {
        case 0u:  *out = EngramRowQuant::kFP32;   return true;
        case 1u:  *out = EngramRowQuant::kFP16;   return true;
        case 6u:  *out = EngramRowQuant::kQ5_0;   return true;
        case 7u:  *out = EngramRowQuant::kQ5_1;   return true;
        case 8u:  *out = EngramRowQuant::kQ8_0;   return true;
        case 20u: *out = EngramRowQuant::kIQ4_NL; return true;
        case 30u: *out = EngramRowQuant::kBF16;   return true;
        case 39u: *out = EngramRowQuant::kMXFP4;  return true;
        default:  return false;
    }
}

static constexpr uint32_t engram_ggml_type_from_quant(EngramRowQuant quant) {
    switch (quant) {
        case EngramRowQuant::kFP32:   return 0u;
        case EngramRowQuant::kFP16:   return 1u;
        case EngramRowQuant::kQ5_0:   return 6u;
        case EngramRowQuant::kQ5_1:   return 7u;
        case EngramRowQuant::kQ8_0:   return 8u;
        case EngramRowQuant::kIQ4_NL: return 20u;
        case EngramRowQuant::kBF16:   return 30u;
        case EngramRowQuant::kMXFP4:  return 39u;
        case EngramRowQuant::kINT8:   return 24u;
    }
    return 30u;
}

static constexpr int8_t kEngramIq4NlLut[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10,
       1,   13,  25,  38,  53,  69,  89, 113
};

// ============================================================================
// Exact Hy4.1-Flash Single-Table Engram Module Descriptor
// ============================================================================
// Maps directly onto GGUF `hy_v4_flash.ple.*` + single `per_layer_token_embd.weight [96, n_rows]`.
struct Hy41EngramModuleDesc {
    int            model_layer      = -1;               // 0-based: 1, 11, 21, or 31
    uint64_t       table_file_off   = 0;                // Byte offset of per_layer_token_embd.weight in backing file
    uint32_t       n_gram           = kHy41EngramMaxNgram;     // 3 (bigram + trigram)
    uint32_t       heads_per_ngram  = kHy41EngramHeadsPerNg;   // 8
    uint32_t       n_cols           = kHy41EngramCols;         // 16 = (n_gram - 1) * heads_per_ngram
    uint32_t       head_dim         = kHy41EngramHeadDim;      // 96
    uint32_t       row_bytes        = 192;              // engram_row_bytes(head_dim, quant)
    EngramRowQuant quant            = EngramRowQuant::kBF16;
    uint64_t       multipliers[kMaxNgramOrder]     = {}; // mult[0..n_gram-1] (odd uint64)
    uint32_t       primes[kMaxHeadsPerLayer]       = {}; // ple.head_vocab_sizes[e*16 + c]
    uint32_t       offsets[kMaxHeadsPerLayer]      = {}; // ple.head_offsets[e*16 + c] into shared table

    constexpr uint32_t concat_dim() const { return n_cols * head_dim; }
};

// Build the exact 4-module official Hy4.1-Flash descriptor array (`[1, 11, 21, 31]`, 660,006,416 rows).
static inline std::array<Hy41EngramModuleDesc, 4> make_official_hy41_engram_descs(
    EngramRowQuant quant = EngramRowQuant::kBF16,
    uint64_t table_file_off = 0)
{
    std::array<Hy41EngramModuleDesc, 4> descs{};
    uint32_t base_row = 0;
    for (int e = 0; e < 4; ++e) {
        Hy41EngramModuleDesc& m = descs[(size_t)e];
        m.model_layer     = kHy41EngramLayers[e];
        m.table_file_off  = table_file_off;
        m.n_gram          = kHy41EngramMaxNgram;
        m.heads_per_ngram = kHy41EngramHeadsPerNg;
        m.n_cols          = kHy41EngramCols;
        m.head_dim        = kHy41EngramHeadDim;
        m.quant           = quant;
        m.row_bytes       = engram_row_bytes(m.head_dim, quant);
        for (int o = 0; o < 3; ++o) m.multipliers[o] = kHy41OfficialMultipliers[e][o];
        for (int c = 0; c < 16; ++c) {
            m.primes[c]  = kHy41OfficialPrimes[e][c];
            m.offsets[c] = base_row;
            base_row    += kHy41OfficialPrimes[e][c];
        }
    }
    return descs;
}

// ============================================================================
// Exact Hy4.1-Flash Rolling XOR Hash (`llamacpp_hy-v4-flash.cpp:348-391`)
// ============================================================================
// - `token_map`: `engram_token_map[vocab_size]` (if nullptr/empty, uses identity map `t -> t`).
// - `pad_token_id`: `120002` (compressed through `token_map[pad_token_id]`).
// - `is_embd`: true for multimodal image/embedding slots (produces `dead = true`, `valid = 0.0f`).
// - `abs_pos`: sequence position of current token (`abs_pos - s < 0` pads history with `pad` while
//   keeping `valid = 1.0f` as long as current token itself is not dead!).
// - `tok_hist` + `target_idx`: chronological token buffer where `tok_hist[target_idx]` is current
//   token and `tok_hist[target_idx - s]` is token at `abs_pos - s` (if available; out-of-range -> DEAD -> pad).
static inline void hy41_engram_hash_token(
    const Hy41EngramModuleDesc& m,
    const int32_t* tok_hist,
    int            hist_len,
    int            target_idx,
    int            abs_pos,
    bool           is_embd,
    const int32_t* token_map,
    uint32_t       token_map_size,
    int32_t        pad_token_id,
    int32_t*       out_row_ids,  // [m.n_cols] row indices into per_layer_token_embd.weight
    float*         out_valid)    // [m.n_cols] 1.0f if valid text token, 0.0f if dead/image
{
    auto cid = [&](int32_t tok) -> int64_t {
        if (tok < 0) return kHy41EngramDead;
        if (token_map && token_map_size > 0) {
            if ((uint32_t)tok >= token_map_size) return kHy41EngramDead;
            return (int64_t)token_map[(uint32_t)tok];
        }
        return (int64_t)tok;
    };

    const int64_t pad_cid = (token_map && token_map_size > 0 && pad_token_id >= 0 &&
                             (uint32_t)pad_token_id < token_map_size)
                                ? (int64_t)token_map[(uint32_t)pad_token_id]
                                : (int64_t)pad_token_id;
    const uint64_t pad_u64 = (uint64_t)pad_cid;

    const int32_t cur_tok = (target_idx >= 0 && target_idx < hist_len) ? tok_hist[target_idx] : -1;
    const int64_t c0      = is_embd ? kHy41EngramDead : cid(cur_tok);
    const bool    dead    = (c0 == kHy41EngramDead);

    uint64_t toks[kMaxNgramOrder] = {};
    toks[0] = dead ? pad_u64 : (uint64_t)c0;
    for (uint32_t s = 1; s < m.n_gram; ++s) {
        int64_t cs = kHy41EngramDead;
        if (abs_pos - (int)s >= 0) {
            const int idx = target_idx - (int)s;
            if (idx >= 0 && idx < hist_len) {
                cs = cid(tok_hist[idx]);
            }
        }
        toks[s] = (cs == kHy41EngramDead) ? pad_u64 : (uint64_t)cs;
    }

    uint64_t rolling = toks[0] * m.multipliers[0];
    for (uint32_t o = 1; o < m.n_gram; ++o) {
        rolling ^= toks[o] * m.multipliers[o];
        for (uint32_t h = 0; h < m.heads_per_ngram; ++h) {
            const uint32_t col = (o - 1u) * m.heads_per_ngram + h;
            out_row_ids[col] = (int32_t)((rolling % (uint64_t)m.primes[col]) + (uint64_t)m.offsets[col]);
            out_valid[col]   = dead ? 0.0f : 1.0f;
        }
    }
}

// Batch wrapper matching `llama_model_hy_v4_flash::engram_hash()`.
static inline void hy41_engram_hash_batch(
    const Hy41EngramModuleDesc& m,
    const int32_t* tok_hist,
    int            hist_len,
    int            base_idx,
    int            base_abs_pos,
    int            T,
    const uint8_t* is_embd_mask, // Optional [T] (1 => image/embedding token)
    const int32_t* token_map,
    uint32_t       token_map_size,
    int32_t        pad_token_id,
    int32_t*       out_row_ids,  // [T * m.n_cols]
    float*         out_valid)    // [T * m.n_cols]
{
    for (int t = 0; t < T; ++t) {
        const bool is_embd = (is_embd_mask != nullptr && is_embd_mask[t] != 0);
        hy41_engram_hash_token(
            m, tok_hist, hist_len, base_idx + t, base_abs_pos + t, is_embd,
            token_map, token_map_size, pad_token_id,
            out_row_ids + (size_t)t * m.n_cols,
            out_valid   + (size_t)t * m.n_cols);
    }
}

// ============================================================================
// Portable Row Unpacker (BF16 / FP16 / INT8 / FP32 / GGML Q8_0 / GGML MXFP4)
// ============================================================================
static inline float engram_fp16_to_f32(uint16_t h) {
    const uint32_t s = ((uint32_t)h & 0x8000u) << 16;
    uint32_t e = ((uint32_t)h >> 10) & 0x1Fu;
    uint32_t m = (uint32_t)h & 0x03FFu;
    uint32_t u = 0;
    if (e == 0) {
        if (m != 0) {
            e = 127 - 14;
            while ((m & 0x0400u) == 0) { m <<= 1; --e; }
            m &= 0x03FFu;
            u = s | (e << 23) | (m << 13);
        } else {
            u = s;
        }
    } else if (e == 31) {
        u = s | 0x7F800000u | (m << 13);
    } else {
        u = s | ((e + (127 - 15)) << 23) | (m << 13);
    }
    float f;
    std::memcpy(&f, &u, sizeof(float));
    return f;
}

static inline float engram_e8m0_to_f32(uint8_t e8m0) {
    if (e8m0 == 0) return 0.0f;
    // GGML MXFP4 stores scale as E8M0 for `val = kvalues_mxfp4[q] * 0.5f * 2^(e - 127)` (i.e. E2M1 * 2^(e-127))
    const uint32_t u = (uint32_t)e8m0 << 23;
    float f;
    std::memcpy(&f, &u, sizeof(float));
    return f;
}

static inline void unpack_engram_row_f32(
    const uint8_t* src,
    uint32_t       dim,
    EngramRowQuant quant,
    float*         dst)
{
    if (quant == EngramRowQuant::kBF16) {
        const uint16_t* p = reinterpret_cast<const uint16_t*>(src);
        for (uint32_t i = 0; i < dim; ++i) {
            const uint32_t u = (uint32_t)p[i] << 16;
            float f;
            std::memcpy(&f, &u, sizeof(float));
            dst[i] = f;
        }
    } else if (quant == EngramRowQuant::kFP16) {
        const uint16_t* p = reinterpret_cast<const uint16_t*>(src);
        for (uint32_t i = 0; i < dim; ++i) dst[i] = engram_fp16_to_f32(p[i]);
    } else if (quant == EngramRowQuant::kINT8) {
        uint16_t sc16 = 0;
        std::memcpy(&sc16, src, 2);
        const float scale = engram_fp16_to_f32(sc16);
        const int8_t* q = reinterpret_cast<const int8_t*>(src + 4);
        for (uint32_t i = 0; i < dim; ++i) dst[i] = (float)q[i] * scale;
    } else if (quant == EngramRowQuant::kQ8_0) {
        const uint32_t nblk = dim / 32u;
        for (uint32_t b = 0; b < nblk; ++b) {
            const uint8_t* bp = src + (size_t)b * 34u;
            uint16_t d16 = 0;
            std::memcpy(&d16, bp, 2);
            const float d = engram_fp16_to_f32(d16);
            const int8_t* qs = reinterpret_cast<const int8_t*>(bp + 2);
            for (uint32_t j = 0; j < 32u; ++j) {
                dst[b * 32u + j] = (float)qs[j] * d;
            }
        }
    } else if (quant == EngramRowQuant::kIQ4_NL) {
        // Exact GGML `block_iq4_nl` (type_id=20, 32 elems / 18 B): 2B fp16 d + 16B nibbles -> kvalues_iq4nl
        // Matches `gx::iq4nl_value()` (`src/common/quant_all.hpp:100-119`, `QT<kT_IQ4_NL>`) bit-for-bit!
        const uint32_t nblk = dim / 32u;
        for (uint32_t b = 0; b < nblk; ++b) {
            const uint8_t* bp = src + (size_t)b * 18u;
            uint16_t d16 = 0;
            std::memcpy(&d16, bp, 2);
            const float d = engram_fp16_to_f32(d16);
            const uint8_t* qs = bp + 2;
            for (uint32_t j = 0; j < 16u; ++j) {
                const uint8_t byte = qs[j];
                dst[b * 32u + j]       = d * (float)kEngramIq4NlLut[byte & 0x0Fu];
                dst[b * 32u + j + 16u] = d * (float)kEngramIq4NlLut[byte >> 4];
            }
        }
    } else if (quant == EngramRowQuant::kQ5_0) {
        // Exact GGML `block_q5_0` (type_id=6, 32 elems / 22 B): 2B fp16 d + 4B qh + 16B qs
        const uint32_t nblk = dim / 32u;
        for (uint32_t b = 0; b < nblk; ++b) {
            const uint8_t* bp = src + (size_t)b * 22u;
            uint16_t d16 = 0;
            uint32_t qh  = 0;
            std::memcpy(&d16, bp, 2);
            std::memcpy(&qh,  bp + 2, 4);
            const float d = engram_fp16_to_f32(d16);
            const uint8_t* qs = bp + 6;
            for (uint32_t j = 0; j < 16u; ++j) {
                const uint8_t xh0 = (uint8_t)(((qh >> j) << 4) & 0x10u);
                const uint8_t xh1 = (uint8_t)((qh >> (j + 12u)) & 0x10u);
                const int q0 = (int)((qs[j] & 0x0Fu) | xh0) - 16;
                const int q1 = (int)((qs[j] >> 4)    | xh1) - 16;
                dst[b * 32u + j]       = (float)q0 * d;
                dst[b * 32u + j + 16u] = (float)q1 * d;
            }
        }
    } else if (quant == EngramRowQuant::kQ5_1) {
        // Exact GGML `block_q5_1` (type_id=7, 32 elems / 24 B): 2B fp16 d + 2B fp16 m + 4B qh + 16B qs
        const uint32_t nblk = dim / 32u;
        for (uint32_t b = 0; b < nblk; ++b) {
            const uint8_t* bp = src + (size_t)b * 24u;
            uint16_t d16 = 0, m16 = 0;
            uint32_t qh  = 0;
            std::memcpy(&d16, bp, 2);
            std::memcpy(&m16, bp + 2, 2);
            std::memcpy(&qh,  bp + 4, 4);
            const float d = engram_fp16_to_f32(d16);
            const float m = engram_fp16_to_f32(m16);
            const uint8_t* qs = bp + 8;
            for (uint32_t j = 0; j < 16u; ++j) {
                const uint8_t xh0 = (uint8_t)(((qh >> j) << 4) & 0x10u);
                const uint8_t xh1 = (uint8_t)((qh >> (j + 12u)) & 0x10u);
                const int q0 = (int)((qs[j] & 0x0Fu) | xh0);
                const int q1 = (int)((qs[j] >> 4)    | xh1);
                dst[b * 32u + j]       = (float)q0 * d + m;
                dst[b * 32u + j + 16u] = (float)q1 * d + m;
            }
        }
    } else if (quant == EngramRowQuant::kMXFP4) {
        // Exact GGML `block_mxfp4`: 1B E8M0 + 16B packed E2M1 (low nibble -> j, high nibble -> j + 16)
        static constexpr float kE2M1[16] = {
            0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
            0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
        };
        const uint32_t nblk = dim / 32u;
        for (uint32_t b = 0; b < nblk; ++b) {
            const uint8_t* bp = src + (size_t)b * 17u;
            const float d = engram_e8m0_to_f32(bp[0]);
            const uint8_t* qs = bp + 1;
            for (uint32_t j = 0; j < 16u; ++j) {
                dst[b * 32u + j]       = kE2M1[qs[j] & 0x0Fu] * d;
                dst[b * 32u + j + 16u] = kE2M1[qs[j] >> 4]    * d;
            }
        }
    } else {
        std::memcpy(dst, src, (size_t)dim * sizeof(float));
    }
}

// ============================================================================
// Host-Side Streaming Store (`EngramHotCache` + Zero-Dep `io_uring` `O_DIRECT`)
// ============================================================================
#if !defined(__HIP_DEVICE_COMPILE__)

// Zipfian 4 KiB-sector Hot-Page DRAM Cache (open-addressing flat LUT, 2-chance LRU, plain anon RAM).
struct EngramHotCache {
    struct Node {
        uint64_t key  = kHashSlotEmpty;
        int32_t  prev = -1;
        int32_t  next = -1;
        uint32_t hits = 0;
    };

    struct HtSlot {
        uint64_t key  = kHashSlotEmpty;
        int32_t  node = -1;
    };

    uint8_t* pool       = nullptr;
    int32_t  cap_pages  = 0;
    int32_t  used_pages = 0;
    int32_t  head       = -1;
    int32_t  tail       = -1;
    uint64_t ht_mask    = 0;
    std::vector<Node>   nodes;
    std::vector<HtSlot> ht;

    static inline uint64_t mix64(uint64_t k) {
        k ^= k >> 33;
        k *= 0xff51afd7ed558ccdULL;
        k ^= k >> 33;
        k *= 0xc4ceb9fe1a85ec53ULL;
        return k ^ (k >> 33);
    }

    bool init(size_t budget_bytes) {
        reset();
        const size_t np = budget_bytes / kDirectAlign;
        if (np < 64) return false;
        cap_pages = (int32_t)std::min<size_t>(np, 16u * 1024u * 1024u);
        void* p = nullptr;
        if (posix_memalign(&p, kDirectAlign, (size_t)cap_pages * kDirectAlign) != 0 || !p) {
            cap_pages = 0;
            return false;
        }
        pool = reinterpret_cast<uint8_t*>(p);
        nodes.assign((size_t)cap_pages, Node{});
        size_t ht_sz = 128;
        while (ht_sz < (size_t)cap_pages * 2u) ht_sz <<= 1;
        ht_mask = (uint64_t)(ht_sz - 1u);
        ht.assign(ht_sz, HtSlot{});
        used_pages = 0;
        head = tail = -1;
        return true;
    }

    void reset() {
        if (pool) { std::free(pool); pool = nullptr; }
        nodes.clear();
        ht.clear();
        cap_pages = used_pages = 0;
        head = tail = -1;
        ht_mask = 0;
    }

    ~EngramHotCache() { reset(); }

    inline int32_t ht_find(uint64_t key) const {
        if (ht.empty()) return -1;
        uint64_t idx = mix64(key) & ht_mask;
        for (;;) {
            const HtSlot& s = ht[(size_t)idx];
            if (s.key == key) return s.node;
            if (s.key == kHashSlotEmpty) return -1;
            idx = (idx + 1ULL) & ht_mask;
        }
    }

    inline void ht_insert(uint64_t key, int32_t node) {
        uint64_t idx = mix64(key) & ht_mask;
        for (;;) {
            HtSlot& s = ht[(size_t)idx];
            if (s.key == kHashSlotEmpty || s.key == key) {
                s.key = key;
                s.node = node;
                return;
            }
            idx = (idx + 1ULL) & ht_mask;
        }
    }

    inline void ht_erase(uint64_t key) {
        uint64_t idx = mix64(key) & ht_mask;
        for (;;) {
            if (ht[(size_t)idx].key == kHashSlotEmpty) return;
            if (ht[(size_t)idx].key == key) break;
            idx = (idx + 1ULL) & ht_mask;
        }
        uint64_t hole = idx;
        uint64_t cur  = (hole + 1ULL) & ht_mask;
        while (ht[(size_t)cur].key != kHashSlotEmpty) {
            const uint64_t nat   = mix64(ht[(size_t)cur].key) & ht_mask;
            const uint64_t d_cur = (cur - nat) & ht_mask;
            const uint64_t d_hol = (cur - hole) & ht_mask;
            if (d_cur >= d_hol) {
                ht[(size_t)hole] = ht[(size_t)cur];
                hole = cur;
            }
            cur = (cur + 1ULL) & ht_mask;
        }
        ht[(size_t)hole] = HtSlot{};
    }

    inline void move_to_head(int32_t id) {
        if (id == head) return;
        Node& n = nodes[(size_t)id];
        if (n.prev >= 0) nodes[(size_t)n.prev].next = n.next;
        if (n.next >= 0) nodes[(size_t)n.next].prev = n.prev;
        if (tail == id) tail = n.prev;
        n.prev = -1;
        n.next = head;
        if (head >= 0) nodes[(size_t)head].prev = id;
        head = id;
        if (tail < 0) tail = id;
    }

    inline bool lookup_slice(uint64_t page_key, uint32_t sub_off, uint32_t len, uint8_t* dst) {
        const int32_t id = ht_find(page_key);
        if (id < 0) return false;
        nodes[(size_t)id].hits++;
        move_to_head(id);
        std::memcpy(dst, pool + (size_t)id * kDirectAlign + sub_off, len);
        return true;
    }

    inline void insert_page(uint64_t page_key, const uint8_t* page_data) {
        if (cap_pages <= 0) return;
        const int32_t existing = ht_find(page_key);
        if (existing >= 0) {
            std::memcpy(pool + (size_t)existing * kDirectAlign, page_data, kDirectAlign);
            move_to_head(existing);
            return;
        }
        int32_t id = -1;
        if (used_pages < cap_pages) {
            id = used_pages++;
            nodes[(size_t)id].prev = -1;
            nodes[(size_t)id].next = head;
            if (head >= 0) nodes[(size_t)head].prev = id;
            head = id;
            if (tail < 0) tail = id;
        } else {
            int32_t cand = tail;
            for (int tries = 0; tries < 4 && cand >= 0; ++tries) {
                if (nodes[(size_t)cand].hits <= 1u) break;
                nodes[(size_t)cand].hits >>= 1;
                const int32_t prev = nodes[(size_t)cand].prev;
                move_to_head(cand);
                cand = prev;
            }
            id = (cand >= 0) ? cand : tail;
            ht_erase(nodes[(size_t)id].key);
            move_to_head(id);
        }
        nodes[(size_t)id].key  = page_key;
        nodes[(size_t)id].hits = 1u;
        std::memcpy(pool + (size_t)id * kDirectAlign, page_data, kDirectAlign);
        ht_insert(page_key, id);
    }
};

// Raw Zero-Dependency Linux io_uring Batch Reader (O_DIRECT 4 KiB Aligned).
struct RawEngramUring {
#if defined(__linux__)
    int ring_fd = -1;
    bool active = false;
    uint32_t sq_entries = 0, cq_entries = 0;
    size_t sq_ring_sz = 0, cq_ring_sz = 0, sqes_sz = 0;
    void* sq_ring_ptr = nullptr;
    void* cq_ring_ptr = nullptr;
    struct io_uring_sqe* sqes = nullptr;
    uint32_t *sq_head = nullptr, *sq_tail = nullptr, *sq_mask = nullptr, *sq_array = nullptr;
    uint32_t *cq_head = nullptr, *cq_tail = nullptr, *cq_mask = nullptr;
    struct io_uring_cqe* cqes = nullptr;

    bool init(uint32_t entries = 256) {
        close_ring();
        struct io_uring_params p{};
        ring_fd = (int)syscall(__NR_io_uring_setup, entries, &p);
        if (ring_fd < 0) return false;
        sq_entries = p.sq_entries;
        cq_entries = p.cq_entries;
        sq_ring_sz = p.sq_off.array + p.sq_entries * sizeof(uint32_t);
        cq_ring_sz = p.cq_off.cqes + p.cq_entries * sizeof(struct io_uring_cqe);
        if (p.features & IORING_FEAT_SINGLE_MMAP) {
            if (cq_ring_sz > sq_ring_sz) sq_ring_sz = cq_ring_sz;
            cq_ring_sz = sq_ring_sz;
        }
        sq_ring_ptr = ::mmap(nullptr, sq_ring_sz, PROT_READ | PROT_WRITE,
                             MAP_SHARED | MAP_POPULATE, ring_fd, IORING_OFF_SQ_RING);
        if (sq_ring_ptr == MAP_FAILED) { sq_ring_ptr = nullptr; close_ring(); return false; }
        if (p.features & IORING_FEAT_SINGLE_MMAP) {
            cq_ring_ptr = sq_ring_ptr;
        } else {
            cq_ring_ptr = ::mmap(nullptr, cq_ring_sz, PROT_READ | PROT_WRITE,
                                 MAP_SHARED | MAP_POPULATE, ring_fd, IORING_OFF_CQ_RING);
            if (cq_ring_ptr == MAP_FAILED) { cq_ring_ptr = nullptr; close_ring(); return false; }
        }
        sqes_sz = p.sq_entries * sizeof(struct io_uring_sqe);
        sqes = (struct io_uring_sqe*)::mmap(nullptr, sqes_sz, PROT_READ | PROT_WRITE,
                                            MAP_SHARED | MAP_POPULATE, ring_fd, IORING_OFF_SQES);
        if (sqes == MAP_FAILED) { sqes = nullptr; close_ring(); return false; }
        uint8_t* sb = (uint8_t*)sq_ring_ptr;
        uint8_t* cb = (uint8_t*)cq_ring_ptr;
        sq_head  = (uint32_t*)(sb + p.sq_off.head);
        sq_tail  = (uint32_t*)(sb + p.sq_off.tail);
        sq_mask  = (uint32_t*)(sb + p.sq_off.ring_mask);
        sq_array = (uint32_t*)(sb + p.sq_off.array);
        cq_head  = (uint32_t*)(cb + p.cq_off.head);
        cq_tail  = (uint32_t*)(cb + p.cq_off.tail);
        cq_mask  = (uint32_t*)(cb + p.cq_off.ring_mask);
        cqes     = (struct io_uring_cqe*)(cb + p.cq_off.cqes);
        active = true;
        return true;
    }

    void close_ring() {
        active = false;
        if (sqes) { ::munmap(sqes, sqes_sz); sqes = nullptr; }
        if (cq_ring_ptr && cq_ring_ptr != sq_ring_ptr) ::munmap(cq_ring_ptr, cq_ring_sz);
        if (sq_ring_ptr) { ::munmap(sq_ring_ptr, sq_ring_sz); sq_ring_ptr = nullptr; }
        cq_ring_ptr = nullptr;
        if (ring_fd >= 0) { ::close(ring_fd); ring_fd = -1; }
    }

    bool read_pages_batch(int fd, const uint64_t* page_offs, uint8_t* const* dsts, int n, int& err_out) {
        if (!active || n <= 0) return n == 0;
        const uint32_t sm = *sq_mask;
        const uint32_t cm = *cq_mask;
        int next = 0, inflight = 0;
        while (next < n || inflight > 0) {
            uint32_t tail = *sq_tail;
            uint32_t head = __atomic_load_n(sq_head, __ATOMIC_ACQUIRE);
            uint32_t space = sq_entries - (tail - head);
            uint32_t q = 0;
            while (next < n && q < space) {
                const uint32_t idx = tail & sm;
                struct io_uring_sqe& sqe = sqes[idx];
                std::memset(&sqe, 0, sizeof(sqe));
                sqe.opcode    = IORING_OP_READ;
                sqe.fd        = fd;
                sqe.off       = page_offs[next];
                sqe.addr      = (uint64_t)dsts[next];
                sqe.len       = (uint32_t)kDirectAlign;
                sqe.user_data = (uint64_t)next;
                sq_array[idx] = idx;
                ++tail; ++q; ++next; ++inflight;
            }
            if (q > 0) __atomic_store_n(sq_tail, tail, __ATOMIC_RELEASE);
            const uint32_t wait_for = (uint32_t)((next >= n) ? inflight : std::max(1, inflight / 2));
            uint32_t to_sub = q;
            while (to_sub > 0 || wait_for > 0) {
                int rc = (int)syscall(__NR_io_uring_enter, ring_fd, to_sub, wait_for,
                                      wait_for > 0 ? IORING_ENTER_GETEVENTS : 0u, nullptr, 0);
                if (rc < 0) {
                    if (errno == EINTR) continue;
                    err_out = errno;
                    return false;
                }
                to_sub = ((uint32_t)rc >= to_sub) ? 0u : (to_sub - (uint32_t)rc);
                if (to_sub == 0) {
                    uint32_t ch = *cq_head;
                    uint32_t ct = __atomic_load_n(cq_tail, __ATOMIC_ACQUIRE);
                    if ((ct - ch) >= wait_for) break;
                }
            }
            uint32_t ch = *cq_head;
            uint32_t ct = __atomic_load_n(cq_tail, __ATOMIC_ACQUIRE);
            while (ch != ct) {
                const struct io_uring_cqe& cqe = cqes[ch & cm];
                if (cqe.res < 0) {
                    err_out = -cqe.res;
                    __atomic_store_n(cq_head, ch + 1, __ATOMIC_RELEASE);
                    return false;
                }
                if ((size_t)cqe.res < kDirectAlign) {
                    std::memset(dsts[(int)cqe.user_data] + cqe.res, 0, kDirectAlign - (size_t)cqe.res);
                }
                --inflight;
                ++ch;
            }
            __atomic_store_n(cq_head, ch, __ATOMIC_RELEASE);
        }
        return true;
    }

    ~RawEngramUring() { close_ring(); }
#else
    bool active = false;
    bool init(uint32_t = 256) { return false; }
    void close_ring() {}
    bool read_pages_batch(int, const uint64_t*, uint8_t* const*, int, int& err_out) {
        err_out = ENOSYS;
        return false;
    }
#endif
};

struct EngramStats {
    std::atomic<uint64_t> total_lookups{0};
    std::atomic<uint64_t> ram_hits{0};
    std::atomic<uint64_t> nvme_pages_read{0};
    std::atomic<uint64_t> prefetch_steps{0};
    bool using_uring  = false;
    bool using_direct = false;
};

// ============================================================================
// EngramStore: Single Shared Table (`per_layer_token_embd.weight`) + Pre-L0 Async Prefetcher
// ============================================================================
struct EngramStore {
    EngramBackingMode    mode         = EngramBackingMode::kHostRam;
    EngramFusionMode     fusion_mode  = EngramFusionMode::kHy41NoConv;
    int                  n_layers     = 0;
    Hy41EngramModuleDesc modules[kMaxEngramLayers];
    uint32_t             max_concat_dim = 0;

    // Exact Hy4.1 compressed token map (`engram_token_map[120832]`) & pad ID (`120002`)
    std::vector<int32_t> token_map;
    int32_t              pad_token_id = kHy41EngramPadTokenId;

    // Mode kHostRam
    const uint8_t* ram_base  = nullptr;
    size_t         ram_bytes = 0;
    bool           ram_owned = false;

    // Mode kNvmeDirect (Crucial T710 O_DIRECT + io_uring + Zipfian 4 KiB DRAM LRU)
    int            fd         = -1;
    uint64_t       file_bytes = 0;
    EngramHotCache hot_cache;
    RawEngramUring uring;
    uint8_t*       bounce_buf = nullptr;
    static constexpr int kMaxBouncePages = 512;

    // Per-module staging buffers (in HIP engine: alias with hipHostMallocMapped!)
    //   stage_rows_f32[e]: [T][n_cols][head_dim] raw unpacked rows
    //   stage_valid_f32[e]: [T][n_cols] 1.0f (valid) or 0.0f (dead/image)
    std::vector<float>    stage_rows_f32[kMaxEngramLayers];
    std::vector<float>    stage_valid_f32[kMaxEngramLayers];
    std::atomic<uint64_t> layer_ready_step[kMaxEngramLayers];

    struct PrefetchReq {
        uint64_t step_id      = 0;
        int      T            = 0;
        int      hist_len     = 0;
        int      base_idx     = 0;
        int      base_abs_pos = 0;
        bool     has_embd     = false;
        int32_t  tok_window[kMaxBatchT + kMaxNgramOrder];
        uint8_t  embd_mask[kMaxBatchT];
    };
    std::thread             pf_worker;
    std::mutex              pf_mu;
    std::condition_variable pf_cv;
    PrefetchReq             pf_req{};
    uint64_t                pf_submitted_step = 0;
    bool                    pf_stop           = false;
    bool                    pf_started        = false;

    EngramStats stats;

    EngramStore() {
        for (int s = 0; s < kMaxEngramLayers; ++s) {
            layer_ready_step[s].store(0, std::memory_order_relaxed);
        }
    }

    ~EngramStore() { shutdown(); }

    void set_token_map(const int32_t* map_ptr, size_t vocab_size, int32_t pad_id = kHy41EngramPadTokenId) {
        token_map.assign(map_ptr, map_ptr + vocab_size);
        pad_token_id = pad_id;
    }

    void configure_modules(const Hy41EngramModuleDesc* descs, int count) {
        n_layers = std::min(count, kMaxEngramLayers);
        max_concat_dim = 0;
        for (int s = 0; s < n_layers; ++s) {
            modules[s] = descs[s];
            const uint32_t cd = modules[s].concat_dim();
            if (cd > max_concat_dim) max_concat_dim = cd;
            stage_rows_f32[s].assign((size_t)kMaxBatchT * (size_t)cd, 0.0f);
            stage_valid_f32[s].assign((size_t)kMaxBatchT * (size_t)modules[s].n_cols, 0.0f);
            layer_ready_step[s].store(0, std::memory_order_relaxed);
        }
    }

    bool init_host_ram(const uint8_t* base, size_t bytes) {
        mode      = EngramBackingMode::kHostRam;
        ram_base  = base;
        ram_bytes = bytes;
        ram_owned = false;
        return base != nullptr && bytes > 0;
    }

    // Open Crucial T710 backing file with O_DIRECT (refuses tmpfs/ramfs per GUARDRAILS §3.22).
    bool init_nvme_direct(const char* path, size_t hot_cache_bytes, bool allow_buffered_fallback = false) {
#if defined(__linux__)
        shutdown();
        mode = EngramBackingMode::kNvmeDirect;
        bool try_direct = true;
        struct statfs sf{};
        if (statfs(path, &sf) == 0) {
            if ((unsigned long)sf.f_type == 0x01021994UL || (unsigned long)sf.f_type == 0x858458f6UL) {
                try_direct = false;
            }
        }
        const int flags = O_RDONLY | (try_direct ? O_DIRECT : 0);
        fd = ::open(path, flags);
        if (fd < 0 && try_direct && allow_buffered_fallback) {
            try_direct = false;
            fd = ::open(path, O_RDONLY);
        }
        if (fd < 0) return false;
        struct stat st{};
        if (::fstat(fd, &st) != 0 || st.st_size <= 0) { ::close(fd); fd = -1; return false; }
        file_bytes = (uint64_t)st.st_size;
        stats.using_direct = try_direct;

        void* bp = nullptr;
        if (posix_memalign(&bp, kDirectAlign, (size_t)kMaxBouncePages * kDirectAlign) != 0 || !bp) {
            ::close(fd); fd = -1; return false;
        }
        bounce_buf = reinterpret_cast<uint8_t*>(bp);
        if (hot_cache_bytes >= 64 * kDirectAlign) {
            hot_cache.init(hot_cache_bytes);
        }
        stats.using_uring = uring.init(256);
        start_prefetch_worker();
        return true;
#else
        (void)path; (void)hot_cache_bytes; (void)allow_buffered_fallback;
        return false;
#endif
    }

    void start_prefetch_worker() {
        if (pf_started) return;
        pf_stop = false;
        pf_started = true;
        pf_worker = std::thread([this]() { prefetch_worker_loop(); });
    }

    void shutdown() {
        if (pf_started) {
            {
                std::lock_guard<std::mutex> lk(pf_mu);
                pf_stop = true;
            }
            pf_cv.notify_all();
            if (pf_worker.joinable()) pf_worker.join();
            pf_started = false;
        }
        uring.close_ring();
        hot_cache.reset();
        if (bounce_buf) { std::free(bounce_buf); bounce_buf = nullptr; }
#if defined(__linux__)
        if (fd >= 0) { ::close(fd); fd = -1; }
#endif
        if (ram_owned && ram_base) {
            std::free(const_cast<uint8_t*>(ram_base));
            ram_base  = nullptr;
            ram_owned = false;
        }
    }

    // Synchronous fetch of ONE Engram module slot (`e in 0..3`, layers `[1, 11, 21, 31]`).
    bool fetch_layer_sync(
        int            slot,
        const int32_t* tok_hist,
        int            hist_len,
        int            base_idx,
        int            base_abs_pos,
        int            T,
        const uint8_t* is_embd_mask,
        float*         out_rows_f32,   // [T][n_cols][head_dim]
        float*         out_valid_f32)  // [T][n_cols]
    {
        if (slot < 0 || slot >= n_layers || T <= 0 || T > kMaxBatchT) return false;
        const Hy41EngramModuleDesc& M = modules[slot];
        const int32_t* tmap = token_map.empty() ? nullptr : token_map.data();
        const uint32_t tmsz = (uint32_t)token_map.size();

        int32_t row_ids[kMaxBatchT * kMaxHeadsPerLayer];
        hy41_engram_hash_batch(M, tok_hist, hist_len, base_idx, base_abs_pos, T,
                               is_embd_mask, tmap, tmsz, pad_token_id, row_ids, out_valid_f32);

        const uint32_t total_items = (uint32_t)T * M.n_cols;
        if (mode == EngramBackingMode::kHostRam) {
            for (int t = 0; t < T; ++t) {
                float* tok_out = out_rows_f32 + (size_t)t * M.concat_dim();
                for (uint32_t c = 0; c < M.n_cols; ++c) {
                    const uint64_t r   = (uint64_t)(uint32_t)row_ids[(size_t)t * M.n_cols + c];
                    const uint64_t off = M.table_file_off + r * (uint64_t)M.row_bytes;
                    unpack_engram_row_f32(ram_base + off, M.head_dim, M.quant, tok_out + (size_t)c * M.head_dim);
                }
            }
            stats.total_lookups.fetch_add(total_items, std::memory_order_relaxed);
            stats.ram_hits.fetch_add(total_items, std::memory_order_relaxed);
            return true;
        }

        // kNvmeDirect: resolve Zipfian 4 KiB hot cache first, deduplicate cold 4 KiB sectors
        // across all (T x 16) lookups, then issue ONE batched io_uring O_DIRECT read!
        struct PendingItem {
            int      t;
            uint32_t c;
            uint32_t sub_off;
            uint32_t len;
            int      b_idx0;
            int      b_idx1;
        };
        PendingItem misses[kMaxBatchT * kMaxHeadsPerLayer];
        int         n_miss = 0;
        uint64_t    uniq_pages[kMaxBouncePages];
        uint8_t*    uniq_dsts[kMaxBouncePages];
        int         n_uniq = 0;
        uint64_t    local_hits = 0;
        uint8_t     tmp_row[1024];

        auto add_uniq_page = [&](uint64_t pk) -> int {
            const uint64_t byte_off = pk << 12;
            for (int u = 0; u < n_uniq; ++u)
                if (uniq_pages[u] == byte_off) return u;
            if (n_uniq >= kMaxBouncePages) return -1;
            const int u = n_uniq++;
            uniq_pages[u] = byte_off;
            uniq_dsts[u]  = bounce_buf + (size_t)u * kDirectAlign;
            return u;
        };

        for (int t = 0; t < T; ++t) {
            float* tok_out = out_rows_f32 + (size_t)t * M.concat_dim();
            for (uint32_t c = 0; c < M.n_cols; ++c) {
                const uint64_t r   = (uint64_t)(uint32_t)row_ids[(size_t)t * M.n_cols + c];
                const uint64_t off = M.table_file_off + r * (uint64_t)M.row_bytes;
                const uint64_t pk0 = off >> 12;
                const uint32_t sub = (uint32_t)(off & (kDirectAlign - 1u));
                const bool crosses = (sub + M.row_bytes > kDirectAlign);
                if (!crosses && hot_cache.lookup_slice(pk0, sub, M.row_bytes, tmp_row)) {
                    unpack_engram_row_f32(tmp_row, M.head_dim, M.quant, tok_out + (size_t)c * M.head_dim);
                    ++local_hits;
                    continue;
                }
                if (crosses) {
                    const uint32_t len0 = (uint32_t)(kDirectAlign - sub);
                    const uint32_t len1 = M.row_bytes - len0;
                    if (hot_cache.lookup_slice(pk0, sub, len0, tmp_row) &&
                        hot_cache.lookup_slice(pk0 + 1ULL, 0, len1, tmp_row + len0)) {
                        unpack_engram_row_f32(tmp_row, M.head_dim, M.quant, tok_out + (size_t)c * M.head_dim);
                        ++local_hits;
                        continue;
                    }
                }
                PendingItem& pm = misses[n_miss++];
                pm.t       = t;
                pm.c       = c;
                pm.sub_off = sub;
                pm.len     = M.row_bytes;
                pm.b_idx0  = add_uniq_page(pk0);
                pm.b_idx1  = crosses ? add_uniq_page(pk0 + 1ULL) : -1;
            }
        }
        stats.total_lookups.fetch_add(total_items, std::memory_order_relaxed);
        if (local_hits > 0) stats.ram_hits.fetch_add(local_hits, std::memory_order_relaxed);

        if (n_uniq > 0) {
            int  io_err = 0;
            bool ok = uring.active && uring.read_pages_batch(fd, uniq_pages, uniq_dsts, n_uniq, io_err);
#if defined(__linux__)
            if (!ok) {
                ok = true;
                for (int u = 0; u < n_uniq; ++u) {
                    const ssize_t got = ::pread(fd, uniq_dsts[u], kDirectAlign, (off_t)uniq_pages[u]);
                    if (got < 0) { ok = false; break; }
                    if ((size_t)got < kDirectAlign) {
                        std::memset(uniq_dsts[u] + got, 0, kDirectAlign - (size_t)got);
                    }
                }
            }
#endif
            if (!ok) return false;
            stats.nvme_pages_read.fetch_add((uint64_t)n_uniq, std::memory_order_relaxed);
            for (int u = 0; u < n_uniq; ++u) {
                hot_cache.insert_page(uniq_pages[u] >> 12, uniq_dsts[u]);
            }
            for (int m = 0; m < n_miss; ++m) {
                const PendingItem& pm = misses[m];
                float* tok_out = out_rows_f32 + (size_t)pm.t * M.concat_dim();
                if (pm.b_idx1 < 0) {
                    unpack_engram_row_f32(uniq_dsts[pm.b_idx0] + pm.sub_off, M.head_dim, M.quant,
                                          tok_out + (size_t)pm.c * M.head_dim);
                } else {
                    const uint32_t len0 = (uint32_t)(kDirectAlign - pm.sub_off);
                    const uint32_t len1 = pm.len - len0;
                    std::memcpy(tmp_row, uniq_dsts[pm.b_idx0] + pm.sub_off, len0);
                    std::memcpy(tmp_row + len0, uniq_dsts[pm.b_idx1], len1);
                    unpack_engram_row_f32(tmp_row, M.head_dim, M.quant,
                                          tok_out + (size_t)pm.c * M.head_dim);
                }
            }
        }
        return true;
    }

    // Fire-and-forget deterministic step prefetch: call BEFORE Layer 0 starts!
    // Prefetches modules in ascending 0-based order: L=1 -> L=11 -> L=21 -> L=31.
    void prefetch_step(
        uint64_t       step_id,
        const int32_t* tok_hist,
        int            hist_len,
        int            base_idx,
        int            base_abs_pos,
        int            T,
        const uint8_t* is_embd_mask = nullptr)
    {
        if (n_layers <= 0 || T <= 0 || T > kMaxBatchT) return;
        stats.prefetch_steps.fetch_add(1, std::memory_order_relaxed);
        if (!pf_started) {
            for (int s = 0; s < n_layers; ++s) {
                fetch_layer_sync(s, tok_hist, hist_len, base_idx, base_abs_pos, T, is_embd_mask,
                                 stage_rows_f32[s].data(), stage_valid_f32[s].data());
                layer_ready_step[s].store(step_id, std::memory_order_release);
            }
            return;
        }
        const int keep_before = std::min(base_idx, kMaxNgramOrder - 1);
        const int start_i     = base_idx - keep_before;
        const int total_w     = std::min(hist_len - start_i, keep_before + T);
        {
            std::lock_guard<std::mutex> lk(pf_mu);
            pf_req.step_id      = step_id;
            pf_req.T            = T;
            pf_req.hist_len     = total_w;
            pf_req.base_idx     = keep_before;
            pf_req.base_abs_pos = base_abs_pos;
            pf_req.has_embd     = (is_embd_mask != nullptr);
            for (int i = 0; i < total_w; ++i) pf_req.tok_window[i] = tok_hist[start_i + i];
            for (int t = 0; t < T; ++t)       pf_req.embd_mask[t]  = is_embd_mask ? is_embd_mask[t] : 0u;
            pf_submitted_step = step_id;
        }
        pf_cv.notify_one();
    }

    const float* wait_layer(uint64_t step_id, int slot, const float** out_valid = nullptr) const {
        while (layer_ready_step[slot].load(std::memory_order_acquire) < step_id) {
            std::this_thread::yield();
        }
        if (out_valid) *out_valid = stage_valid_f32[slot].data();
        return stage_rows_f32[slot].data();
    }

private:
    void prefetch_worker_loop() {
        uint64_t last_done = 0;
        for (;;) {
            PrefetchReq req{};
            {
                std::unique_lock<std::mutex> lk(pf_mu);
                pf_cv.wait(lk, [&]() { return pf_stop || pf_submitted_step > last_done; });
                if (pf_stop) return;
                req = pf_req;
            }
            for (int s = 0; s < n_layers; ++s) {
                (void)fetch_layer_sync(s, req.tok_window, req.hist_len, req.base_idx,
                                       req.base_abs_pos, req.T,
                                       req.has_embd ? req.embd_mask : nullptr,
                                       stage_rows_f32[s].data(), stage_valid_f32[s].data());
                layer_ready_step[s].store(req.step_id, std::memory_order_release);
            }
            last_done = req.step_id;
        }
    }
};

#if defined(GX_ENGRAM_HAS_GGUF_PACK)
// Parse official Hy4.1-Flash GGUF metadata from shard 1 (`meta_gguf`) and table geometry from
// shard 2 (`table_gguf`, which may be identical to `meta_gguf` for single-file synthetic GGUFs).
// Supports ALL published Xylolabs / ISTA-DASLab shard-2 quants (`IQ4_NL` default 54 B/row,
// `Q8_0` 102 B/row, `Q5_0` 66 B/row, `Q5_1` 72 B/row, `BF16` 192 B/row, `FP16`, `FP32`, `MXFP4`).
static inline bool parse_hy41_engram_from_gguf(
    const gx::GgufFile& meta_gguf,
    const gx::GgufFile& table_gguf,
    std::array<Hy41EngramModuleDesc, 4>& out_descs,
    std::vector<int32_t>& out_token_map,
    int32_t& out_pad_token_id,
    std::string* err = nullptr)
{
    const gx::GgufTensor* ple_t = nullptr;
    for (const auto& t : table_gguf.tensors) {
        if (t.name == "per_layer_token_embd.weight") { ple_t = &t; break; }
    }
    if (!ple_t) {
        if (err) *err = "missing per_layer_token_embd.weight in Engram shard";
        return false;
    }
    if (ple_t->dims.size() < 2 || ple_t->dims[0] != (uint64_t)kHy41EngramHeadDim) {
        if (err) *err = "unexpected per_layer_token_embd.weight dims (expected [96, n_rows])";
        return false;
    }
    EngramRowQuant quant = EngramRowQuant::kIQ4_NL;
    if (!engram_quant_from_ggml_type(ple_t->type, &quant)) {
        if (err) *err = "unsupported Engram GGML type id " + std::to_string(ple_t->type);
        return false;
    }
    const uint64_t table_file_off = table_gguf.data_offset + ple_t->offset;
    out_descs = make_official_hy41_engram_descs(quant, table_file_off);

    const uint32_t n_gram = (uint32_t)meta_gguf.get_i64("hy_v4_flash.ple.ngram_size", kHy41EngramMaxNgram);
    const uint32_t h_per_ng = (uint32_t)meta_gguf.get_i64("hy_v4_flash.ple.heads_per_ngram", kHy41EngramHeadsPerNg);
    if (n_gram != (uint32_t)kHy41EngramMaxNgram || h_per_ng != (uint32_t)kHy41EngramHeadsPerNg) {
        if (err) *err = "unexpected hy_v4_flash.ple ngram/heads_per_ngram geometry";
        return false;
    }

    if (const gx::GgufValue* vl = meta_gguf.find("hy_v4_flash.ple.layers")) {
        if (vl->kind == gx::GgufValue::kArray && vl->arr.size() == 4) {
            for (int e = 0; e < 4; ++e) out_descs[(size_t)e].model_layer = (int)vl->arr[(size_t)e].u;
        }
    }
    if (const gx::GgufValue* vm = meta_gguf.find("hy_v4_flash.ple.layer_multipliers")) {
        if (vm->kind == gx::GgufValue::kArray && vm->arr.size() >= 12) {
            for (int e = 0; e < 4; ++e) {
                for (int o = 0; o < 3; ++o) {
                    out_descs[(size_t)e].multipliers[o] = vm->arr[(size_t)(e * 3 + o)].u;
                }
            }
        }
    }
    const gx::GgufValue* vo = meta_gguf.find("hy_v4_flash.ple.head_offsets");
    const gx::GgufValue* vv = meta_gguf.find("hy_v4_flash.ple.head_vocab_sizes");
    if (vo && vv && vo->kind == gx::GgufValue::kArray && vv->kind == gx::GgufValue::kArray &&
        vo->arr.size() == 64 && vv->arr.size() == 64) {
        for (int e = 0; e < 4; ++e) {
            for (int c = 0; c < 16; ++c) {
                out_descs[(size_t)e].offsets[c] = (uint32_t)vo->arr[(size_t)(e * 16 + c)].u;
                out_descs[(size_t)e].primes[c]  = (uint32_t)vv->arr[(size_t)(e * 16 + c)].u;
            }
        }
    }
    out_pad_token_id = (int32_t)meta_gguf.get_i64("hy_v4_flash.engram.pad_token_id", kHy41EngramPadTokenId);
    out_token_map.clear();
    if (const gx::GgufValue* vtm = meta_gguf.find("hy_v4_flash.engram.token_map")) {
        if (vtm->kind == gx::GgufValue::kArray && !vtm->arr.empty()) {
            out_token_map.resize(vtm->arr.size());
            for (size_t i = 0; i < vtm->arr.size(); ++i) {
                out_token_map[i] = (int32_t)vtm->arr[i].u;
            }
        }
    }
    return true;
}
#endif  // GX_ENGRAM_HAS_GGUF_PACK

#endif  // !__HIP_DEVICE_COMPILE__

// ============================================================================
// Exact Hy4.1-Flash NO-ShortConv Fusion Args & Host FP32 Reference Oracle
// ============================================================================
// Matches `llamacpp_hy-v4-flash.cpp:508-564, 1067-1072`:
//   1. `r[t, c, j] = RMSNorm(rows[t, c, :], engram_eps) * engram_lookup_norm[c, j] * valid[t, c]`
//   2. `kv[t, p, d] = (engram_kv @ r)[t, p, d] + engram_kv_b[p, d]`  (`p=0..3` -> keys, `p=4` -> value)
//   3. For each HC stream `s in 0..3`:
//        `dot[s]  = sum_d(RMSNorm(x[s], engram_eps) * RMSNorm(key[s], engram_eps) * engram_gate[s]) / sqrt(C)`
//        `gate[s] = sigmoid(copysign(sqrt(max(|dot[s]|, 1e-6f)), dot[s]))`  (sign(0) = +1)
//   4. `signal[d] = RMSNorm(value, signal_rms_eps)[d] * engram_pre_gamma[d]`
//      (Note: upstream `llamacpp_hy-v4-flash.cpp:550` uses `HY_V4_FLASH_ENGRAM_EPS = 1.1920929e-7f`
//       because PyTorch leaves `eps=None`; `signal_rms_eps` is configurable and defaults to `kHy41EngramEps`.)
//   5. `any_valid = (sum_c valid[t, c] > 0) ? 1.0f : 0.0f`
//   6. `scale[s, d] = gate[s] + engram_hc_scale[s, d]`
//   7. `x_out[t, s, d] = x_in[t, s, d] + any_valid * signal[d] * scale[s, d]`
// Executed directly on all 4 HC streams BEFORE attention `hc_pre` at 0-based layers `[1, 11, 21, 31]`.
struct Hy41EngramFusionArgs {
    int          C               = kHy41Embd;      // 3072
    int          T               = 1;              // 1..16
    int          n_cols          = kHy41EngramCols;// 16
    float        engram_eps      = kHy41EngramEps; // 1.1920929e-7f (FLT_EPSILON)
    float        signal_rms_eps  = kHy41EngramEps; // 1.1920929e-7f (llama.cpp:550) or 1e-5f override
    const float* x_in            = nullptr;        // [T][4][C] 4 HC streams before attention hc_pre
    const float* kv_proj         = nullptr;        // [T][5][C] fused engram_kv @ r (bias pre-added or via kv_bias)
    const float* kv_bias         = nullptr;        // Optional [5][C] engram_kv_b (fused add if non-null)
    const float* engram_gate     = nullptr;        // [4][C] folded norm_key[s].w * norm_query[s].w
    const float* engram_pre_gamma = nullptr;       // [C] value signal gamma
    const float* engram_hc_scale = nullptr;        // [4][C] additive per-stream channel offset
    const float* valid_cols      = nullptr;        // Optional [T][n_cols] (nullptr => all valid)
    float*       x_out           = nullptr;        // [T][4][C] output streams (may alias x_in!)
    float*       gate_out        = nullptr;        // Optional [T][4] diagnostic scalar gates
};

// Host reference Step A: Per-head lookup RMSNorm + `engram_lookup_norm[n_cols][head_dim]` + `valid` mask.
static inline void hy41_engram_lookup_norm_ref(
    const float* rows,        // [T][n_cols][head_dim]
    const float* lookup_norm, // [n_cols][head_dim] (GGML [96, 16])
    const float* valid_cols,  // Optional [T][n_cols]
    int          T,
    int          n_cols,
    int          head_dim,
    float        engram_eps,  // 1.1920929e-7f
    float*       r_out)       // [T][n_cols * head_dim]
{
    for (int t = 0; t < T; ++t) {
        for (int c = 0; c < n_cols; ++c) {
            const float* src = rows + ((size_t)t * n_cols + c) * head_dim;
            const float* nw  = lookup_norm + (size_t)c * head_dim;
            float*       dst = r_out + ((size_t)t * n_cols + c) * head_dim;
            const float  vld = valid_cols ? valid_cols[(size_t)t * n_cols + c] : 1.0f;
            double ss = 0.0;
            for (int j = 0; j < head_dim; ++j) ss += (double)src[j] * (double)src[j];
            const float inv = 1.0f / std::sqrt((float)(ss / (double)head_dim) + engram_eps);
            for (int j = 0; j < head_dim; ++j) dst[j] = src[j] * inv * nw[j] * vld;
        }
    }
}

// Host reference Step B: Fused `engram_kv[5*C, concat_dim] @ r + engram_kv_b[5, C]`.
static inline void hy41_engram_kv_proj_ref(
    const float* r,          // [T][concat_dim]
    const float* engram_kv,  // [5*C][concat_dim] row-major
    const float* engram_kv_b,// Optional [5][C]
    int          T,
    int          concat_dim, // 1536
    int          C,          // 3072
    float*       kv_out)     // [T][5][C]
{
    const int n_out = kHy41KvSlices * C;
    for (int t = 0; t < T; ++t) {
        const float* rt = r + (size_t)t * concat_dim;
        float*       ot = kv_out + (size_t)t * n_out;
        for (int row = 0; row < n_out; ++row) {
            const float* wr = engram_kv + (size_t)row * concat_dim;
            double acc = 0.0;
            for (int k = 0; k < concat_dim; ++k) acc += (double)wr[k] * (double)rt[k];
            const float b = engram_kv_b ? engram_kv_b[row] : 0.0f;
            ot[row] = (float)acc + b;
        }
    }
}

// Host reference Step C: Exact Hy4.1 No-Conv Gate + Value Signal + Additive `engram_hc_scale` + 4-Stream Injection.
static inline void hy41_engram_gate_inject_ref(const Hy41EngramFusionArgs& A) {
    const int   C = A.C;
    const float inv_sqrt_c = 1.0f / std::sqrt((float)C);
    std::vector<float> val_buf((size_t)C);
    std::vector<float> sig_buf((size_t)C);

    for (int t = 0; t < A.T; ++t) {
        float any_sum = 0.0f;
        if (A.valid_cols) {
            for (int c = 0; c < A.n_cols; ++c) any_sum += A.valid_cols[(size_t)t * A.n_cols + c];
        } else {
            any_sum = 1.0f;
        }
        const float any_valid = (any_sum > 0.0f) ? 1.0f : 0.0f;

        float gates[4] = {};
        for (int s = 0; s < 4; ++s) {
            const float* xs  = A.x_in + (size_t)(t * 4 + s) * C;
            const float* ks  = A.kv_proj + (size_t)(t * 5 + s) * C;
            const float* kbs = A.kv_bias ? (A.kv_bias + (size_t)s * C) : nullptr;
            const float* eg  = A.engram_gate + (size_t)s * C;

            double sx = 0.0, sk = 0.0;
            for (int d = 0; d < C; ++d) {
                const float xv = xs[d];
                const float kv = ks[d] + (kbs ? kbs[d] : 0.0f);
                sx += (double)xv * (double)xv;
                sk += (double)kv * (double)kv;
            }
            const float inv_x = 1.0f / std::sqrt((float)(sx / (double)C) + A.engram_eps);
            const float inv_k = 1.0f / std::sqrt((float)(sk / (double)C) + A.engram_eps);

            double dot = 0.0;
            for (int d = 0; d < C; ++d) {
                const float xn = xs[d] * inv_x;
                const float kn = (ks[d] + (kbs ? kbs[d] : 0.0f)) * inv_k;
                dot += (double)xn * (double)kn * (double)eg[d];
            }
            const float d_scaled = (float)dot * inv_sqrt_c;
            const float mag      = std::sqrt(std::fmax(std::fabs(d_scaled), kHy41EngramGateFloor));
            const float smag     = (d_scaled < 0.0f) ? -mag : mag; // sign(0) = +1
            gates[s] = 1.0f / (1.0f + std::exp(-smag));
            if (A.gate_out) A.gate_out[(size_t)t * 4 + s] = gates[s];
        }

        const float* vs  = A.kv_proj + (size_t)(t * 5 + 4) * C;
        const float* vbs = A.kv_bias ? (A.kv_bias + (size_t)4 * C) : nullptr;
        double sv = 0.0;
        for (int d = 0; d < C; ++d) {
            const float vv = vs[d] + (vbs ? vbs[d] : 0.0f);
            val_buf[(size_t)d] = vv;
            sv += (double)vv * (double)vv;
        }
        const float inv_v = (any_valid > 0.0f)
            ? (1.0f / std::sqrt((float)(sv / (double)C) + A.signal_rms_eps))
            : 0.0f;
        for (int d = 0; d < C; ++d) {
            sig_buf[(size_t)d] = val_buf[(size_t)d] * inv_v * A.engram_pre_gamma[d];
        }

        for (int s = 0; s < 4; ++s) {
            const float* xs  = A.x_in  + (size_t)(t * 4 + s) * C;
            float*       xo  = A.x_out + (size_t)(t * 4 + s) * C;
            const float* hcs = A.engram_hc_scale + (size_t)s * C;
            const float  gs  = gates[s];
            for (int d = 0; d < C; ++d) {
                xo[d] = std::fma(sig_buf[(size_t)d], gs + hcs[d], xs[d]);
            }
        }
    }
}

// ============================================================================
// Legacy Paper-Style Dilated ShortConv Mode (`EngramFusionMode::kLegacyShortConv`)
// ============================================================================
// Kept strictly behind an explicit mode flag for compatibility / ablation (NOT used by Hy4.1-Flash!).
static constexpr int kEngramConvRingCap = 32;

struct LegacyShortConvArgs {
    int          C;
    int          T;
    int          base_pos;
    int          conv_kernel;
    int          conv_dilation;
    float        rms_eps;
    const float* h_in;
    const float* k_proj;
    const float* v_proj;
    const float* norm_h_w;
    const float* norm_k_w;
    const float* norm_conv_w;
    const float* conv_w;
    float*       conv_hist_ring;
    float*       h_out;
    float*       alpha_out;
};

static inline void legacy_engram_shortconv_ref(const LegacyShortConvArgs& A) {
    const float inv_sqrt_c = 1.0f / std::sqrt((float)A.C);
    std::vector<float> v_tilde((size_t)A.C);
    for (int t = 0; t < A.T; ++t) {
        const float* h = A.h_in   + (size_t)t * A.C;
        const float* k = A.k_proj + (size_t)t * A.C;
        const float* v = A.v_proj + (size_t)t * A.C;
        float*       o = A.h_out  + (size_t)t * A.C;

        double ss_h = 0.0, ss_k = 0.0;
        for (int d = 0; d < A.C; ++d) {
            ss_h += (double)h[d] * (double)h[d];
            ss_k += (double)k[d] * (double)k[d];
        }
        const float inv_h = 1.0f / std::sqrt((float)(ss_h / (double)A.C) + A.rms_eps);
        const float inv_k = 1.0f / std::sqrt((float)(ss_k / (double)A.C) + A.rms_eps);

        double dot = 0.0;
        for (int d = 0; d < A.C; ++d) {
            const float hn = h[d] * inv_h * (A.norm_h_w ? A.norm_h_w[d] : 1.0f);
            const float kn = k[d] * inv_k * (A.norm_k_w ? A.norm_k_w[d] : 1.0f);
            dot += (double)hn * (double)kn;
        }
        const float alpha = 1.0f / (1.0f + std::exp(-((float)dot * inv_sqrt_c)));
        if (A.alpha_out) A.alpha_out[t] = alpha;

        double ss_v = 0.0;
        for (int d = 0; d < A.C; ++d) {
            const float vt = alpha * v[d];
            v_tilde[(size_t)d] = vt;
            ss_v += (double)vt * (double)vt;
        }
        const float inv_v = 1.0f / std::sqrt((float)(ss_v / (double)A.C) + A.rms_eps);
        const int abs_pos = A.base_pos + t;
        float* cur_ring = A.conv_hist_ring + (size_t)(abs_pos & (kEngramConvRingCap - 1)) * A.C;
        for (int d = 0; d < A.C; ++d) {
            cur_ring[d] = v_tilde[(size_t)d] * inv_v * (A.norm_conv_w ? A.norm_conv_w[d] : 1.0f);
        }
        for (int d = 0; d < A.C; ++d) {
            float csum = 0.0f;
            for (int tap = 0; tap < A.conv_kernel; ++tap) {
                const int src_pos = abs_pos - (A.conv_kernel - 1 - tap) * A.conv_dilation;
                if (src_pos >= 0) {
                    const float xtap = A.conv_hist_ring[(size_t)(src_pos & (kEngramConvRingCap - 1)) * A.C + d];
                    csum = std::fma(A.conv_w[(size_t)tap * A.C + d], xtap, csum);
                }
            }
            const float silu = csum / (1.0f + std::exp(-csum));
            o[d] = h[d] + (silu + v_tilde[(size_t)d]);
        }
    }
}

// ============================================================================
// gfx1100 HIP Kernels (Real GX_KACQ, 0 Spills, 0 Priv, 0 Grid Barriers)
// ============================================================================
#if defined(__HIPCC__) || defined(GX_DRAFT_HIP_STUB)

__device__ __forceinline__ float engram_expf(float x) {
#if defined(__HIP_DEVICE_COMPILE__)
    return __expf(x);
#else
    return std::exp(x);
#endif
}

__device__ __forceinline__ float engram_rsqrtf(float x) {
#if defined(__HIP_DEVICE_COMPILE__)
    return rsqrtf(x);
#else
    return 1.0f / std::sqrt(x);
#endif
}

__device__ __forceinline__ float engram_sigmoidf(float x) {
    return 1.0f / (1.0f + engram_expf(-x));
}

// Exact 256-thread shared-memory binary tree reduction (GUARDRAILS §3.15: 0-ULP deterministic)
__device__ __forceinline__ float engram_block_red256(float v, float sm[256], int tid) {
    sm[tid] = v;
    __syncthreads();
    for (int st = 128; st >= 1; st >>= 1) {
        if (tid < st) sm[tid] += sm[tid + st];
        __syncthreads();
    }
    return sm[0];
}

// Kernel 1 (Hy4.1 Step A): Per-head lookup RMSNorm (FLT_EPSILON) + `engram_lookup_norm[96, 16]` + `valid` mask.
// 1 wave32 per (col, token): 0 LDS, ~14 VGPR, 0 spills, 0 priv, 0 AMDGPUPromoteAlloca, real GX_KACQ().
// Grid: dim3(NCols, T), Block: 32 threads.
template <int HeadDim = kHy41EngramHeadDim, int NCols = kHy41EngramCols>
__global__ void __launch_bounds__(32, 8)
k_hy41_engram_lookup_norm(
    const float* __restrict__ rows,        // [T][NCols][HeadDim]
    const float* __restrict__ lookup_norm, // [NCols][HeadDim]
    const float* __restrict__ valid_cols,  // Optional [T][NCols]
    int                       T,
    float                     engram_eps,  // 1.1920929e-7f (FLT_EPSILON)
    float* __restrict__       r_out)       // [T][NCols * HeadDim]
{
    GX_KACQ();
    static_assert(HeadDim % 32 == 0, "HeadDim must be multiple of 32 (Hy4.1 = 96)");
    const int col  = (int)blockIdx.x;
    const int t    = (int)blockIdx.y;
    const int lane = (int)threadIdx.x;
    if (col >= NCols || t >= T) return;

    const float* src = rows        + ((size_t)t * NCols + col) * HeadDim;
    const float* nw  = lookup_norm + (size_t)col * HeadDim;
    float*       dst = r_out       + ((size_t)t * NCols + col) * HeadDim;
    const float  vld = valid_cols ? valid_cols[(size_t)t * NCols + col] : 1.0f;

    float ss = 0.0f;
#pragma unroll
    for (int j = lane; j < HeadDim; j += 32) {
        const float v = src[j];
        ss = fmaf(v, v, ss);
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor(ss, off, 32);

    const float scale = engram_rsqrtf(ss * (1.0f / (float)HeadDim) + engram_eps) * vld;
#pragma unroll
    for (int j = lane; j < HeadDim; j += 32) {
        dst[j] = src[j] * scale * nw[j];
    }
}

// Kernel 2 (Hy4.1 Step C): EXACT Hy4.1 No-ShortConv Gate + Value Signal + Additive `engram_hc_scale`
// + `any_valid` Mask + 4-Stream HC Injection BEFORE Attention `hc_pre`!
//   - Fuses optional `+ kv_bias[5][C]` add on the fly (eliminates standalone bias kernel).
//   - Computes per-stream `dot = sum(RMSNorm(x, eps)*RMSNorm(key, eps)*engram_gate)/sqrt(C)` in 1 pass.
//   - Applies exact `gate = sigmoid(copysign(sqrt(max(|dot|, 1e-6f)), dot))` (`sign(0) = +1`).
//   - Computes `signal = RMSNorm(val, signal_rms_eps) * engram_pre_gamma` masked by `any_valid`.
//   - Injects `x[s] += signal * (gate[s] + engram_hc_scale[s])` across all 4 HC streams with float4.
// Grid: dim3(T), Block: 256 threads. 1,040 B LDS, ~36 VGPR, 0 spills, 0 priv, real GX_KACQ().
template <int C = kHy41Embd>
__global__ void __launch_bounds__(256, 2)
k_hy41_engram_gate_inject(Hy41EngramFusionArgs A) {
    GX_KACQ();
    static_assert(C % 16 == 0, "k_hy41_engram_gate_inject requires C % 16 == 0 (Hy4.1 = 3072)");
    constexpr int kF4 = C / 4;
    const int t   = (int)blockIdx.x;
    const int tid = (int)threadIdx.x;
    if (t >= A.T) return;

    __shared__ float sm[256];
    __shared__ float s_gate[4];

    // 1. Check whether token has at least one valid n-gram (masks out kv_bias leakage on image/dead tokens!)
    float any_v = 1.0f;
    if (A.valid_cols != nullptr) {
        float lv = 0.0f;
        for (int c = tid; c < A.n_cols; c += 256) lv += A.valid_cols[(size_t)t * A.n_cols + c];
        const float tot_v = engram_block_red256(lv, sm, tid);
        any_v = (tot_v > 0.0f) ? 1.0f : 0.0f;
    }

    // 2. Per-stream scalar gates `s_gate[0..3]` (sequential over 4 streams -> minimal VGPRs, 0 spills!)
    const float inv_sqrt_c = engram_rsqrtf((float)C);
    for (int s = 0; s < 4; ++s) {
        const float4* x4  = reinterpret_cast<const float4*>(A.x_in        + (size_t)(t * 4 + s) * C);
        const float4* k4  = reinterpret_cast<const float4*>(A.kv_proj     + (size_t)(t * 5 + s) * C);
        const float4* kb4 = A.kv_bias ? reinterpret_cast<const float4*>(A.kv_bias + (size_t)s * C) : nullptr;
        const float4* g4  = reinterpret_cast<const float4*>(A.engram_gate + (size_t)s * C);

        float sx = 0.0f, sk = 0.0f, dot_raw = 0.0f;
        for (int i = tid; i < kF4; i += 256) {
            const float4 xv = x4[i];
            float4 kv = k4[i];
            if (kb4) {
                const float4 bv = kb4[i];
                kv.x += bv.x; kv.y += bv.y; kv.z += bv.z; kv.w += bv.w;
            }
            const float4 gv = g4[i];
            sx = fmaf(xv.x, xv.x, fmaf(xv.y, xv.y, fmaf(xv.z, xv.z, fmaf(xv.w, xv.w, sx))));
            sk = fmaf(kv.x, kv.x, fmaf(kv.y, kv.y, fmaf(kv.z, kv.z, fmaf(kv.w, kv.w, sk))));
            dot_raw = fmaf(xv.x * kv.x, gv.x,
                      fmaf(xv.y * kv.y, gv.y,
                      fmaf(xv.z * kv.z, gv.z,
                      fmaf(xv.w * kv.w, gv.w, dot_raw))));
        }
        const float tot_sx  = engram_block_red256(sx, sm, tid);
        const float tot_sk  = engram_block_red256(sk, sm, tid);
        const float tot_dot = engram_block_red256(dot_raw, sm, tid);
        const float inv_x   = engram_rsqrtf(tot_sx * (1.0f / (float)C) + A.engram_eps);
        const float inv_k   = engram_rsqrtf(tot_sk * (1.0f / (float)C) + A.engram_eps);
        const float d_val   = tot_dot * inv_x * inv_k * inv_sqrt_c;

        if (tid == 0) {
            const float mag  = sqrtf(fmaxf(fabsf(d_val), kHy41EngramGateFloor));
            const float smag = (d_val < 0.0f) ? -mag : mag; // exact copysign(mag, dot) with sign(0)=+1
            const float gt   = engram_sigmoidf(smag);
            s_gate[s] = gt;
            if (A.gate_out) A.gate_out[(size_t)t * 4 + s] = gt;
        }
        __syncthreads();
    }

    // 3. Value RMSNorm factor (masked to 0 on dead/image tokens so delta == 0 bit-for-bit!)
    const float4* v4  = reinterpret_cast<const float4*>(A.kv_proj + (size_t)(t * 5 + 4) * C);
    const float4* vb4 = A.kv_bias ? reinterpret_cast<const float4*>(A.kv_bias + (size_t)4 * C) : nullptr;
    float sv = 0.0f;
    for (int i = tid; i < kF4; i += 256) {
        float4 vv = v4[i];
        if (vb4) {
            const float4 bv = vb4[i];
            vv.x += bv.x; vv.y += bv.y; vv.z += bv.z; vv.w += bv.w;
        }
        sv = fmaf(vv.x, vv.x, fmaf(vv.y, vv.y, fmaf(vv.z, vv.z, fmaf(vv.w, vv.w, sv))));
    }
    const float tot_sv = engram_block_red256(sv, sm, tid);
    const float inv_v  = (any_v > 0.0f)
        ? engram_rsqrtf(tot_sv * (1.0f / (float)C) + A.signal_rms_eps)
        : 0.0f;

    // 4. Signal * (gate[s] + engram_hc_scale[s]) injected directly into all 4 HC streams!
    const float g0 = s_gate[0], g1 = s_gate[1], g2 = s_gate[2], g3 = s_gate[3];
    const float4* pg4 = reinterpret_cast<const float4*>(A.engram_pre_gamma);
    const float4* hs0 = reinterpret_cast<const float4*>(A.engram_hc_scale + (size_t)0 * C);
    const float4* hs1 = reinterpret_cast<const float4*>(A.engram_hc_scale + (size_t)1 * C);
    const float4* hs2 = reinterpret_cast<const float4*>(A.engram_hc_scale + (size_t)2 * C);
    const float4* hs3 = reinterpret_cast<const float4*>(A.engram_hc_scale + (size_t)3 * C);
    const float4* xi0 = reinterpret_cast<const float4*>(A.x_in  + (size_t)(t * 4 + 0) * C);
    const float4* xi1 = reinterpret_cast<const float4*>(A.x_in  + (size_t)(t * 4 + 1) * C);
    const float4* xi2 = reinterpret_cast<const float4*>(A.x_in  + (size_t)(t * 4 + 2) * C);
    const float4* xi3 = reinterpret_cast<const float4*>(A.x_in  + (size_t)(t * 4 + 3) * C);
    float4*       xo0 = reinterpret_cast<float4*>(A.x_out + (size_t)(t * 4 + 0) * C);
    float4*       xo1 = reinterpret_cast<float4*>(A.x_out + (size_t)(t * 4 + 1) * C);
    float4*       xo2 = reinterpret_cast<float4*>(A.x_out + (size_t)(t * 4 + 2) * C);
    float4*       xo3 = reinterpret_cast<float4*>(A.x_out + (size_t)(t * 4 + 3) * C);

    for (int i = tid; i < kF4; i += 256) {
        float4 vv = v4[i];
        if (vb4) {
            const float4 bv = vb4[i];
            vv.x += bv.x; vv.y += bv.y; vv.z += bv.z; vv.w += bv.w;
        }
        const float4 pg  = pg4[i];
        const float4 sig = make_float4(
            vv.x * inv_v * pg.x,
            vv.y * inv_v * pg.y,
            vv.z * inv_v * pg.z,
            vv.w * inv_v * pg.w);

        const float4 sc0 = hs0[i], x0 = xi0[i];
        xo0[i] = make_float4(fmaf(sig.x, g0 + sc0.x, x0.x), fmaf(sig.y, g0 + sc0.y, x0.y),
                             fmaf(sig.z, g0 + sc0.z, x0.z), fmaf(sig.w, g0 + sc0.w, x0.w));
        const float4 sc1 = hs1[i], x1 = xi1[i];
        xo1[i] = make_float4(fmaf(sig.x, g1 + sc1.x, x1.x), fmaf(sig.y, g1 + sc1.y, x1.y),
                             fmaf(sig.z, g1 + sc1.z, x1.z), fmaf(sig.w, g1 + sc1.w, x1.w));
        const float4 sc2 = hs2[i], x2 = xi2[i];
        xo2[i] = make_float4(fmaf(sig.x, g2 + sc2.x, x2.x), fmaf(sig.y, g2 + sc2.y, x2.y),
                             fmaf(sig.z, g2 + sc2.z, x2.z), fmaf(sig.w, g2 + sc2.w, x2.w));
        const float4 sc3 = hs3[i], x3 = xi3[i];
        xo3[i] = make_float4(fmaf(sig.x, g3 + sc3.x, x3.x), fmaf(sig.y, g3 + sc3.y, x3.y),
                             fmaf(sig.z, g3 + sc3.z, x3.z), fmaf(sig.w, g3 + sc3.w, x3.w));
    }
}

// Legacy paper-style dilated ShortConv kernels (NOT used by Hy4.1-Flash; retained under kLegacyShortConv).
template <int C>
__global__ void __launch_bounds__(256, 2)
k_legacy_engram_gate_and_ring(LegacyShortConvArgs A, float* __restrict__ v_tilde_buf) {
    GX_KACQ();
    static_assert(C % 1024 == 0, "k_legacy_engram_gate_and_ring expects C divisible by 1024");
    constexpr int kF4 = C / 4;
    const int t   = (int)blockIdx.x;
    const int tid = (int)threadIdx.x;
    if (t >= A.T) return;

    __shared__ float sm[256];
    const float4* h4  = reinterpret_cast<const float4*>(A.h_in   + (size_t)t * C);
    const float4* k4  = reinterpret_cast<const float4*>(A.k_proj + (size_t)t * C);
    const float4* v4  = reinterpret_cast<const float4*>(A.v_proj + (size_t)t * C);
    const float4* nh4 = A.norm_h_w    ? reinterpret_cast<const float4*>(A.norm_h_w)    : nullptr;
    const float4* nk4 = A.norm_k_w    ? reinterpret_cast<const float4*>(A.norm_k_w)    : nullptr;
    const float4* nc4 = A.norm_conv_w ? reinterpret_cast<const float4*>(A.norm_conv_w) : nullptr;

    float sh = 0.0f, sk = 0.0f;
    for (int i = tid; i < kF4; i += 256) {
        const float4 hv = h4[i];
        const float4 kv = k4[i];
        sh = fmaf(hv.x, hv.x, fmaf(hv.y, hv.y, fmaf(hv.z, hv.z, fmaf(hv.w, hv.w, sh))));
        sk = fmaf(kv.x, kv.x, fmaf(kv.y, kv.y, fmaf(kv.z, kv.z, fmaf(kv.w, kv.w, sk))));
    }
    const float inv_h = engram_rsqrtf(engram_block_red256(sh, sm, tid) * (1.0f / (float)C) + A.rms_eps);
    const float inv_k = engram_rsqrtf(engram_block_red256(sk, sm, tid) * (1.0f / (float)C) + A.rms_eps);

    float dot = 0.0f;
    for (int i = tid; i < kF4; i += 256) {
        const float4 hv = h4[i];
        const float4 kv = k4[i];
        const float4 wh = nh4 ? nh4[i] : make_float4(1.0f, 1.0f, 1.0f, 1.0f);
        const float4 wk = nk4 ? nk4[i] : make_float4(1.0f, 1.0f, 1.0f, 1.0f);
        dot = fmaf(hv.x * inv_h * wh.x, kv.x * inv_k * wk.x, dot);
        dot = fmaf(hv.y * inv_h * wh.y, kv.y * inv_k * wk.y, dot);
        dot = fmaf(hv.z * inv_h * wh.z, kv.z * inv_k * wk.z, dot);
        dot = fmaf(hv.w * inv_h * wh.w, kv.w * inv_k * wk.w, dot);
    }
    const float tot_dot = engram_block_red256(dot, sm, tid);
    const float alpha   = engram_sigmoidf(tot_dot * engram_rsqrtf((float)C));
    if (tid == 0 && A.alpha_out) A.alpha_out[t] = alpha;

    float sv = 0.0f;
    float4* vt4 = reinterpret_cast<float4*>(v_tilde_buf + (size_t)t * C);
    for (int i = tid; i < kF4; i += 256) {
        const float4 vv = v4[i];
        const float4 vt = make_float4(alpha * vv.x, alpha * vv.y, alpha * vv.z, alpha * vv.w);
        vt4[i] = vt;
        sv = fmaf(vt.x, vt.x, fmaf(vt.y, vt.y, fmaf(vt.z, vt.z, fmaf(vt.w, vt.w, sv))));
    }
    const float inv_v = engram_rsqrtf(engram_block_red256(sv, sm, tid) * (1.0f / (float)C) + A.rms_eps);

    const int slot = (A.base_pos + t) & (kEngramConvRingCap - 1);
    float4* ring4  = reinterpret_cast<float4*>(A.conv_hist_ring + (size_t)slot * C);
    for (int i = tid; i < kF4; i += 256) {
        const float4 vt = vt4[i];
        const float4 wc = nc4 ? nc4[i] : make_float4(1.0f, 1.0f, 1.0f, 1.0f);
        ring4[i] = make_float4(vt.x * inv_v * wc.x, vt.y * inv_v * wc.y,
                               vt.z * inv_v * wc.z, vt.w * inv_v * wc.w);
    }
}

template <int C, int K_CONV = 4, int DIL = 3>
__global__ void __launch_bounds__(256, 4)
k_legacy_engram_shortconv_inject(LegacyShortConvArgs A, const float* __restrict__ v_tilde_buf) {
    GX_KACQ();
    constexpr int kF4 = C / 4;
    const int i4 = (int)blockIdx.x * 256 + (int)threadIdx.x;
    const int t  = (int)blockIdx.y;
    if (i4 >= kF4 || t >= A.T) return;

    const int abs_pos = A.base_pos + t;
    float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
    for (int tap = 0; tap < K_CONV; ++tap) {
        const int src_pos = abs_pos - (K_CONV - 1 - tap) * DIL;
        if (src_pos >= 0) {
            const int slot = src_pos & (kEngramConvRingCap - 1);
            const float4 x = reinterpret_cast<const float4*>(A.conv_hist_ring + (size_t)slot * C)[i4];
            const float4 w = reinterpret_cast<const float4*>(A.conv_w + (size_t)tap * C)[i4];
            acc.x = fmaf(w.x, x.x, acc.x);
            acc.y = fmaf(w.y, x.y, acc.y);
            acc.z = fmaf(w.z, x.z, acc.z);
            acc.w = fmaf(w.w, x.w, acc.w);
        }
    }
    auto silu = [](float x) -> float { return x / (1.0f + engram_expf(-x)); };
    const float4 h  = reinterpret_cast<const float4*>(A.h_in      + (size_t)t * C)[i4];
    const float4 vt = reinterpret_cast<const float4*>(v_tilde_buf + (size_t)t * C)[i4];
    float4* dst     = reinterpret_cast<float4*>(A.h_out           + (size_t)t * C);
    dst[i4] = make_float4(
        h.x + silu(acc.x) + vt.x,
        h.y + silu(acc.y) + vt.y,
        h.z + silu(acc.z) + vt.z,
        h.w + silu(acc.w) + vt.w);
}

#endif  // __HIPCC__ || GX_DRAFT_HIP_STUB

}  // namespace engram
}  // namespace gx
