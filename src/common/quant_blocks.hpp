// src/common/quant_blocks.hpp — exact on-disk block layouts for every type in the three packs.
//
// Sizes are asserted, not assumed: each static_assert below is the size our GGUF reader measured
// against the real tensor byte counts in tests/test_loader.cpp (see docs/MODEL_SPEC.md §3.1).
//
// RULE: no __align__(16) on these structs. The 18 B / 34 B / 36 B blocks are packed arrays in the
// file; forcing 16-byte alignment both inflates them and makes sizeof() disagree with the file
// stride, which silently shifts every row of every tensor after the first.
#pragma once

#include <cstddef>
#include <cstdint>

namespace gx {

using f16 = uint16_t;   // IEEE half, raw bits
using bf16 = uint16_t;  // bfloat16, raw bits

#pragma pack(push, 1)

// ---- legacy 32-element blocks -------------------------------------------------------------
struct BlockQ4_0 { f16 d; uint8_t qs[16]; };                              //  2 + 16  = 18
struct BlockQ4_1 { f16 d, m; uint8_t qs[16]; };                          //  2 + 2 + 16 = 20
struct BlockQ5_0 { f16 d; uint8_t qh[4]; uint8_t qs[16]; };              //  2 + 4 + 16 = 22
struct BlockQ5_1 { f16 d, m; uint8_t qh[4]; uint8_t qs[16]; };           //  2 + 2 + 4 + 16 = 24
struct BlockQ8_0 { f16 d; int8_t qs[32]; };                             //  2 + 32  = 34
struct BlockIQ4_NL { f16 d; uint8_t qs[16]; };                          //  2 + 16  = 18 (non-linear LUT)
struct BlockMxfp4  { uint8_t e; uint8_t qs[16]; };                      //  1 + 16  = 17 (UE8M0 + 32 E2M1 nibbles; 17 % 4 == 1)

// ---- 256-element K / IQ blocks -----------------------------------------------------------
struct BlockQ2_K { uint8_t scales[16]; uint8_t qs[64]; f16 d; f16 dmin; };               //  84 (strictly distinct from Q2_0 = 42, 72 B/256!)
struct BlockQ3_K { uint8_t hmask[32]; uint8_t qs[64]; uint8_t scales[12]; f16 d; };      // 110
struct BlockQ4_K { f16 d, dmin; uint8_t scales[12]; uint8_t qs[128]; };                   // 144
struct BlockQ5_K { f16 d, dmin; uint8_t scales[12]; uint8_t qh[32]; uint8_t qs[128]; };  // 176
struct BlockQ6_K { uint8_t ql[128]; uint8_t qh[64]; int8_t scales[16]; f16 d; };         // 210
struct BlockIQ2_XXS { f16 d; uint8_t qs[64]; };                                           //  66 (66 % 4 == 2, unaligned-safe!)
struct BlockIQ2_XS  { f16 d; uint8_t qs[64]; uint8_t scales[8]; };                        //  74 (74 % 4 == 2, unaligned-safe!)
struct BlockIQ1_S   { f16 d; uint8_t qs[32]; uint8_t qh[16]; };                           //  50 (50 % 4 == 2, unaligned-safe!)
struct BlockIQ2_S { f16 d; uint8_t qs[64]; uint8_t qh[8]; uint8_t scales[8]; };          //  82
struct BlockIQ3_XXS { f16 d; uint8_t qs[96]; };                                          //  98
struct BlockIQ3_S { f16 d; uint8_t qs[64]; uint8_t qh[8]; uint8_t signs[32]; uint8_t scales[4]; }; // 110
struct BlockIQ4_XS { f16 d; uint16_t scales_h; uint8_t scales_l[4]; uint8_t qs[128]; };  // 136
// ---- 64-element NVFP4 block (GGML_TYPE_NVFP4 = 40: 4 x UE4M3 scales + 32 B E2M1 nibbles) --
struct BlockNVFP4 { uint8_t d[4]; uint8_t qs[32]; };                                       //  36

// ---- Q2_0, this quantization family's own type (GGML id 42, NOT in upstream ggml) --------
// Defined in quant_q2_0.hpp (64 values / 18 bytes, the real decode), NOT here: a 72-byte opaque
// placeholder here would collide with it in every translation unit that includes both.

#pragma pack(pop)

static_assert(sizeof(BlockQ4_0) == 18, "Q4_0 block is 18 B");
static_assert(sizeof(BlockQ4_1) == 20, "Q4_1 block is 20 B");
static_assert(sizeof(BlockQ5_0) == 22, "Q5_0 block is 22 B");
static_assert(sizeof(BlockQ5_1) == 24, "Q5_1 block is 24 B");
static_assert(sizeof(BlockQ8_0) == 34, "Q8_0 block is 34 B");
static_assert(sizeof(BlockIQ4_NL) == 18, "IQ4_NL block is 18 B");
static_assert(sizeof(BlockQ2_K) == 84, "Q2_K block is 84 B (distinct from Q2_0)");
static_assert(sizeof(BlockQ3_K) == 110, "Q3_K block is 110 B");
static_assert(sizeof(BlockQ4_K) == 144, "Q4_K block is 144 B");
static_assert(sizeof(BlockQ5_K) == 176, "Q5_K block is 176 B");
static_assert(sizeof(BlockQ6_K) == 210, "Q6_K block is 210 B");
static_assert(sizeof(BlockIQ2_XXS) == 66, "IQ2_XXS block is 66 B");
static_assert(sizeof(BlockIQ2_XS) == 74, "IQ2_XS block is 74 B");
static_assert(sizeof(BlockIQ1_S) == 50, "IQ1_S block is 50 B");
static_assert(sizeof(BlockIQ2_S) == 82, "IQ2_S block is 82 B");
static_assert(alignof(BlockQ2_K) == 1 && alignof(BlockIQ2_XXS) == 1 &&
              alignof(BlockIQ2_XS) == 1 && alignof(BlockIQ1_S) == 1,
              "Q2_K/IQ2_XXS/IQ2_XS/IQ1_S must pack to 1 byte");
static_assert(sizeof(BlockIQ3_XXS) == 98, "IQ3_XXS block is 98 B");
static_assert(sizeof(BlockIQ3_S) == 110, "IQ3_S block is 110 B");
static_assert(sizeof(BlockIQ4_XS) == 136, "IQ4_XS block is 136 B");
static_assert(sizeof(BlockMxfp4) == 17, "MXFP4 block is 17 B");
static_assert(alignof(BlockMxfp4) == 1, "MXFP4 must pack to 1 byte (17 % 4 == 1)");
static_assert(sizeof(BlockNVFP4) == 36, "NVFP4 block is 36 B");

// The stride must stay the file's stride: alignment of 1 (raw) or 2 (f16 header) only.
static_assert(alignof(BlockQ4_0) == 1, "Q4_0 must pack to 1 byte (f16 field is 2-aligned in the file)");
static_assert(alignof(BlockQ8_0) == 1, "Q8_0 must pack to 1 byte");

/// Elements per block, indexed by GGML type id. -1 = not a blocked type, 0 = unsupported id.
constexpr int block_elems(int type) {
    switch (type) {
        case 0:  return 1;    // F32
        case 1:  return 1;    // F16
        case 30: return 1;    // BF16
        case 2:  return 32;   // Q4_0
        case 3:  return 32;   // Q4_1
        case 6:  return 32;   // Q5_0
        case 7:  return 32;   // Q5_1
        case 8:  return 32;   // Q8_0
        case 20: return 32;   // IQ4_NL
        case 39: return 32;   // MXFP4 (UE8M0 + 32 E2M1 nibbles)
        case 10: return 256;  // Q2_K (84 B / 256, distinct from Q2_0 = 42)
        case 11: return 256;  // Q3_K
        case 12: return 256;  // Q4_K
        case 13: return 256;  // Q5_K
        case 14: return 256;  // Q6_K
        case 16: return 256;  // IQ2_XXS (66 B / 256)
        case 17: return 256;  // IQ2_XS  (74 B / 256)
        case 18: return 256;  // IQ3_XXS
        case 19: return 256;  // IQ1_S   (50 B / 256)
        case 21: return 256;  // IQ3_S
        case 22: return 256;  // IQ2_S
        case 23: return 256;  // IQ4_XS
        case 40: return 64;   // NVFP4 (4 sub-blocks x 16 elems, 36 B/64)
        case 42: return 64;   // Q2_0 (64-value blocks; GGUF reports the equivalent 4x18 = 72 B / 256)
        default: return 0;
    }
}

/// Bytes per block, indexed by the same ids.
constexpr int block_bytes(int type) {
    switch (type) {
        case 0:  return 4;
        case 1:  return 2;
        case 30: return 2;
        case 2:  return 18;
        case 3:  return 20;
        case 6:  return 22;
        case 7:  return 24;
        case 8:  return 34;
        case 20: return 18;
        case 39: return 17;   // MXFP4 (17 B / 32 weights, 136 B / 256)
        case 10: return 84;   // Q2_K (84 B / 256)
        case 11: return 110;
        case 12: return 144;
        case 13: return 176;
        case 14: return 210;
        case 16: return 66;   // IQ2_XXS (66 B / 256)
        case 17: return 74;   // IQ2_XS  (74 B / 256)
        case 18: return 98;
        case 19: return 50;   // IQ1_S   (50 B / 256)
        case 21: return 110;
        case 22: return 82;
        case 23: return 136;
        case 40: return 36;
        case 42: return 18;
        default: return 0;
    }
}

}  // namespace gx
