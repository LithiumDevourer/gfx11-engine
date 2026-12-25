// src/kernels/pcie_allreduce.hpp — peer DMA between the two gfx1100s.
//
// Measured on this rig (§44.1 Step 0, tests/probe_vram.hip):
//   hipDeviceCanAccessPeer(0,1) = 1, (1,0) = 1        hipDevP2PAttrAccessSupported = 1
//   NativeAtomicSupported = 1     PerformanceRank = 2  isLargeBar = 1 (32 GiB BAR0)
//   hipMemcpyPeer 512 MiB / 1 GiB, both directions: 14.17 - 14.19 GB/s
// So there is no ACS/IOMMU block and no host bounce buffer is needed for anything.
//
// Two distinct uses, and they must not be confused:
//
//   LAYER SPLIT (decode, the default plan): nothing is exchanged per layer. GPU0 owns layers
//   0..split-1, GPU1 owns the rest; the boundary is one hidden-state row (4 x 2560 f32 = 40 KiB)
//   per token in each direction. That is ~4 us at 14 GB/s and it overlaps with the next layer's
//   HC read, which is why a pipeline of 2 windows pays for itself.
//
//   TENSOR PARALLEL (only if a pack must be split inside a layer): needs a real all-reduce. With
//   2 ranks the cheapest correct form is a ring of 2, which degenerates to: each rank copies its
//   partial to the peer, adds, and keeps the sum - one peer copy + one local add, no broadcast.
#pragma once

#include <cstdint>

namespace gx {

constexpr double kPeerBandwidthGBs = 14.18;
constexpr int kRanks = 2;

/// The hidden-state handoff at a layer-split boundary.
struct alignas(128) BoundaryPacket {
    float r[4 * 2560];   ///< the hc residual stack, hc_dim = 10240 f32 = 40 KiB
};
static_assert(sizeof(BoundaryPacket) == 40960, "one boundary handoff is 40 KiB");

/// bytes per token crossing the boundary, both directions, for a given split.
constexpr uint64_t boundary_bytes_per_token(int splits) { return (uint64_t)splits * sizeof(BoundaryPacket); }

/// Time to push n bytes to the peer at the measured rate (decimal GB/s).
constexpr double peer_micros(uint64_t bytes) { return (double)bytes / (kPeerBandwidthGBs * 1e3); }

/// 2-rank all-reduce cost for an n_embd-wide partial, one direction + local add.
constexpr double allreduce_micros(int n_embd) {
    return peer_micros((uint64_t)n_embd * sizeof(float));
}

}  // namespace gx
