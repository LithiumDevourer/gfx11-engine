// src/kernels/megakernel_decode.hpp — the T=1 persistent megakernel's phase plan.
//
// One launch per token, grid = one workgroup per CU (96), resident for the whole forward pass.
// Nothing between phases is allowed to become a host round-trip: the token is decoded entirely
// inside the kernel, and the only host work per step is (a) the head-of-queue token id and
// (b) the sampler.
//
// This header is the plan, not the kernel: it fixes the phase order and the per-phase buffer
// contract so the CUDA-shape of the code cannot drift while it is written.
#pragma once

#include <cstdint>

#include "common/rdna3.hpp"

namespace gx {

enum class Phase : uint8_t {
    kIdle = 0,
    kEmbed,        // token_embd row -> broadcast to all hc streams
    kPle,          // layer 1 only, applied before layer 1's own gr_read
    kHcRead,       // gr_read for the mixer half
    kGdnMixer,     // GDN: conv -> l2 -> gate/beta -> recurrence -> gated RMSNorm -> ssm_out
    kQsaMixer,     // QSA: indexer -> sparse attend -> gate -> attn_output
    kHcWrite,      // gr_write for the mixer half
    kHcReadFfn,    // gr_read for the FFN half
    kRouter,       // softmax over 512, stable top-10, renormalise
    kExperts,      // routed SwiGLU, 10 experts (misses streamed over PCIe)
    kSharedExpert, // silu(sh_gate x) * (sh_up x) -> sh_down, times sigmoid(sh_dot x)
    kHcWriteFfn,   // gr_write for the FFN half
    kFinalMix,     // output_hc_* (no inject)
    kNorm,         // output_norm
    kHead,         // output.weight @ h  -> 248320 logits
    kSample,
};

/// Workgroups: one per CU, each pinned to a CU for the token's lifetime so its LDS allocation and
/// its expert-cache shard stay warm.
constexpr int kDecodeWorkgroups = kComputeUnits;          // 96
constexpr int kDecodeThreads = 256;                       // 8 waves of 32
constexpr int kWavesPerWorkgroup = kDecodeThreads / kWaveSize;

/// The per-layer step list. GDN and QSA differ only in `kMixer`, which is why the megakernel can
/// carry both without a branch on the hot path: the phase function pointer table is built once.
struct LayerStep {
    Phase mixer;
    bool has_ple;   ///< true only for layer 1 (qwen4exp.ple.layers = [1])
};

constexpr LayerStep layer_step(int layer) {
    return LayerStep{is_qsa_layer(layer) ? Phase::kQsaMixer : Phase::kGdnMixer, layer == 1};
}

/// Phases per layer: hc_read, mixer, hc_write, hc_read_ffn, router, experts, shared, hc_write_ffn.
constexpr int kPhasesPerLayer = 8;
constexpr int kTotalPhases = 2 /*embed+ple*/ + 48 * kPhasesPerLayer + 4 /*final*/;

static_assert(kDecodeWorkgroups == 96, "one workgroup per CU");
static_assert(kWavesPerWorkgroup == 8, "256 threads = 8 wave32 waves");

}  // namespace gx
