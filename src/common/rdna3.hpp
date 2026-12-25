// src/common/rdna3.hpp — gfx1100 topology and the ONE tile layout prefill and decode share.
//
// Measured on this rig (tests/smoke_topo.hip, §44.1 Step 0); do not re-derive from folklore:
//
//   HIP hipGetDeviceProperties().multiProcessorCount = 48   <-- this is the WGP count, NOT the CU count
//   rocminfo  Compute Unit                         = 96     <-- 2 CUs per WGP
//   maxThreadsPerMultiProcessor = 2048, sharedMemPerBlock = 65536, sharedMemPerMultiprocessor = 131072
//   l2CacheSize = 6291456 (6 MiB), memoryClockRate = 1249000 kHz, memoryBusWidth = 384 bit
//   totalGlobalMem = 25753026560 B, free after context init = 25700597760 B
//
// Every occupancy / roofline computation in this engine takes `kComputeUnits = 96`. Using HIP's
// field as if it were CUs halves every estimate of achieved efficiency.
#pragma once

#include <cstddef>
#include <cstdint>

namespace gx {

// ---- device silhouette ---------------------------------------------------------------
constexpr int kComputeUnits = 96;
constexpr int kWorkgroupProcessors = 48;
constexpr int kCusPerWgp = kComputeUnits / kWorkgroupProcessors;   // == 2
constexpr int kWaveSize = 32;                                     // gfx11 is wave32-only for WMMA
constexpr int kThreadsPerWgp = 2048;                              // maxThreadsPerMultiProcessor
constexpr int kLdsPerBlock = 65536;
constexpr int kLdsPerWgp = 131072;
constexpr int kL2Bytes = 6291456;
constexpr int kBusBits = 384;
constexpr int kMemClockKHz = 1249000;

constexpr uint64_t kTotalVramPerGpu = 25753026560ull;   // 23.984 GiB
constexpr uint64_t kUsableVramPerGpu = 25700597760ull;  // 23.936 GiB after ROCm context init
constexpr uint64_t kLargestSingleAlloc = 25687015424ull; // 23.933 GiB (G0 bisection)
constexpr uint64_t kDualUsableVram = 2 * kUsableVramPerGpu;

// Peak bandwidth: GDDR6 at 20 Gbps per pin over 384 bits = 959.9 GB/s.
//
// DO NOT derive this from hipDeviceProp_t::memoryClockRate: that field reports the COMMAND clock
// (1,249,000 kHz), and the naive 2 x clock x bus formula then yields 120 GB/s - eight times low,
// because the data rate per pin is 16x the command clock on this memory. Measured achievable is
// ~0.9x of peak.
constexpr double kMemBandwidthGBs = 959.9;

// PCIe 4.0 x16 peer copies, measured both directions, 512 MiB and 1 GiB: 14.17 - 14.19 GB/s.
constexpr double kPeerCopyGBs = 14.18;

// ---- the shared tile ------------------------------------------------------------------
//
// ONE weight layout serves both engines:
//
//   * prefill feeds nibble tiles straight to  v_wmma_i32_16x16x16_iu4  (16x16x16, wave32, i32 acc)
//   * decode reads the SAME tiles with a wave-per-row GEMV (dot4/nibble unpack), so a tensor is
//     repacked once, at load, and never again.
//
// Constraint that makes this legal for our packs: an int4 operand of one WMMA tile spans exactly
// kTileK = 16 k-values, so all 16 must share one scale. Q2_0/IQ4_XS/IQ4_NL all place their scale
// at a k-group boundary of >= 16 elements, so a 16-wide k tile never straddles two scales.
// (Q2_0's exact group size is still to be confirmed in §44.2; if it is 16 or more this holds.)
//
// A 2-bit code widens to int4 losslessly, so Q2_0 can use iu4 without a 4x footprint blow-up -
// which matters, because repacking 34 GB of Q2_0 to 4.5 bpw would be 68 GB and not fit at all.
constexpr int kTileM = 16;
constexpr int kTileN = 16;
constexpr int kTileK = 16;

/// Bytes of codes for one 16x16 int4 A/B operand: 16 rows x 8 B (16 nibbles).
constexpr int kInt4TileBytes = kTileM * (kTileK / 2);       // 128
/// Bytes for an int8 operand (activation side of iu8, or a Q8 prompt tile).
constexpr int kInt8TileBytes = kTileM * kTileK;             // 256

/// i32 accumulators per wave for the 16x16 output: 256 values / 32 lanes = 8 per lane.
constexpr int kAccPerLane = (kTileM * kTileN) / kWaveSize;  // 8

struct alignas(256) WeightTile {
    uint8_t codes[kInt4TileBytes];   ///< 16 rows x 16 nibbles, row-major, low nibble = lower k
    uint16_t scale;                  ///< fp16 scale for this k-group (shared by all 16 k values)
    uint16_t zp;                     ///< fp16 zero-point / bias for asymmetric packs, 0 if unused
    uint8_t pad[256 - kInt4TileBytes - 4];
};

static_assert(sizeof(WeightTile) == 256, "one weight tile is exactly one 256 B L2 line");
static_assert(kCusPerWgp == 2, "gfx1100 has two CUs per WGP");

/// A 48-layer plan built at compile time so a wrong layer map cannot ship.
constexpr bool is_qsa_layer(int layer) { return layer >= 3 && (layer % 4) == 3; }

constexpr int count_qsa_layers() {
    int n = 0;
    for (int l = 0; l < 48; ++l) n += is_qsa_layer(l) ? 1 : 0;
    return n;
}
static_assert(count_qsa_layers() == 12, "12 QSA layers (3,7,...,47)");
constexpr int count_gdn_layers() { return 48 - count_qsa_layers(); }
static_assert(count_gdn_layers() == 36, "36 GDN layers");

}  // namespace gx
