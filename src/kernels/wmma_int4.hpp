// src/kernels/wmma_int4.hpp — RDNA3 INT4/INT8 WMMA prefill, on the SAME weight tiles decode reads.
//
// ISA: `v_wmma_i32_16x16x16_iu4` (A and B int4) and `v_wmma_i32_16x16x16_iu8` (A int8, B int4/int8),
// both wave32, 16x16x16, i32 accumulate. There is no f32 WMMA on gfx11 - every matrix op here is
// integer with per-k-group scales applied on the epilogue, which is exactly the shape our packs have.
//
// WHY THE INTEGER PATH IS FREE FOR US: Q2_0 stores 2-bit codes and IQ4_XS/IQ4_NL store 4-bit codes.
// A 2-bit code widens into int4 losslessly, so the iu4 instruction serves every one of our quant
// types, and no tensor is ever expanded to fp16 (34 GB of Q2_0 would become 68 GB at 4.5 bpw and
// would not fit in 47.87 GiB at all).
//
// THE SCALE-PER-TILE CONSTRAINT (the thing that decides whether this works):
// a 16x16x16 WMMA consumes 16 k-values per instruction, so all 16 must share one scale. Our types
// place their scale at a k-group boundary of >= 16 (Q2_0 32/64, IQ4_XS 32, Q4_K 32, Q5_K 32,
// Q8_0 32), so a k-tile never straddles a scale boundary. Confirm Q2_0's group size in §44.2
// before trusting the Q2_0 path; IQ4_XS/IQ4_NL are already safe.
#pragma once

#include <cstdint>

#include "common/quant_blocks.hpp"
#include "common/rdna3.hpp"

namespace gx {

/// M tile of the prefill GEMM. Decode uses M = 1 against the same N x K tiles.
constexpr int kPrefillM = 16;
constexpr int kPrefillN = 16;
constexpr int kPrefillK = 16;

/// Accumulators: i32 per lane, 8 per 16x16 output tile (one wave).
constexpr int kAccPerLaneInt4 = kAccPerLane;   // 8

/// Activation quantisation for the prefill path: int8 with one f32 scale per (row, k-group of 32).
struct alignas(16) ActQuant {
    int8_t q[32];
    float scale;
};
static_assert(sizeof(ActQuant) == 48, "32 int8 + f32 scale, 16-byte aligned");

/// Epilogue: one f32 combine per 16x16 tile, applied per k-group and summed in f32.
///   acc_f32 = sum over k-groups ( scale_weight_g * scale_act_g * (i32 partial) )
/// Implemented with the per-tile `WeightTile::scale` from `common/rdna3.hpp`.
constexpr int kGroupsPerTile = 1;   // 16 k-values = one group (see the constraint above)

/// Prefill work geometry for a decode-shaped model: N = out_features, K = in_features.
struct GemmPlan {
    int m, n, k;
    int tiles_n, tiles_k;
    int wavegroups;      ///< n-tiles / (waves per workgroup)
    int threads;
};

constexpr GemmPlan plan_prefill(int n, int k) {
    const int tn = (n + kPrefillN - 1) / kPrefillN;
    const int tk = (k + kPrefillK - 1) / kPrefillK;
    // 512 threads = 16 waves; each wave owns one 16x16 n-tile and steps the k axis.
    return GemmPlan{kPrefillM, n, k, tn, tk, (tn + 15) / 16, 512};
}

/// Decode reads the same tiles one wave per output row: 16 nibbles = 16 k-values per lane group,
/// so a 16-wide k tile is consumed by 32 lanes as 16 lanes x (16 nibbles) with a pair reduction.
constexpr int kDecodeRowsPerWorkgroup = kComputeUnits;

static_assert(kTileK % 16 == 0, "WMMA k-tile is 16");
static_assert(kInt4TileBytes == 128, "int4 A/B operand is 128 B per 16x16 tile");

}  // namespace gx
