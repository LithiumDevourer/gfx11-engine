// src/serve/hybrid_radix_cache_v05.hpp — Track S1 (v0.5.0): Multimodal-Safe Hybrid GDN+QSA
// Marconi + HiState 3-Tier Radix Prefix Cache
//
// Clean-room implementation for gfx11-engine v0.5.0:
//   - Runtime toggles:
//       * GX_V05_PREFIX_CACHE (default 1; 0 = legacy slot_reset)
//       * GX_V05_PREFIX_SSM_BF16 (default 0 = exact FP32 0-ULP checkpoints; 1 = opt-in BF16 SSM)
//   - v0.3.5 Multimodal Collision Immunity (MANDATORY):
//       * 128-bit rolling chunk keys fold tokens[0..63] + overlapping VisSpanKey
//         {tok_start, tok_len, h_m, w_m, hash_lo, hash_hi} (never colliding on identical 248056 pads).
//       * Lookup enforces exact gx::vis::lcp_len_vis() verification and snaps match length to
//         <= sp.tok_start rounded down to a 64-token boundary (never splits mid-image).
//       * Every safe node stores exact (mrope_delta, mrope_open) from gx::vis::mrope_state_at_prefix()
//         with mrope_open.blk < 0 verified at every 64-token boundary.
//   - Sparse Marconi GDN Checkpointing (ssm_base + conv_base + idx_dead, Spec-parameterized):
//       * Materialized ONLY at: (a) prompt/turn boundary rounded down to 64,
//         (b) radix branch points (children >= 2), (c) 1,024-token milestones on >= 4,096-token prompts.
//       * 0 B PLE snapshot storage via deterministic kPleHist=9 token-ID tail reconstruction.
//   - FLOP-Aware Marconi Eviction:
//       * utility(node) = (recompute_flops_saved(node) / max(1.0, snapshot_bytes(node))) * recency_factor
//       * Active / locked nodes are strictly protected from eviction and demotion.
//   - 3-Tier HiState Storage Hierarchy (kTier1Vram -> kTier2PinnedDdr5 -> kTier3Nvme):
//       * Explicit per-tier budgets honoring RssAnon / SwapDelta == 0 cap.
//       * Opt-in Tier 3 (e.g. /mnt/nvme_scratch/radix_ssm.bin) with MTYPE_UC HipFile bounce
//         metadata (GUARDRAILS §1.17) and dynamic OS-disk '/' safety guard (0 B on OS disk).
//   - Prometheus /metrics telemetry counters:
//       * gx_prefix_cache_hits_total, gx_prefix_tokens_saved_total,
//         gx_cow_pages_shared, gx_gdn_tier_restores_total[3].
#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#if defined(__linux__) && !defined(__HIP_DEVICE_COMPILE__)
#include <sys/stat.h>
#include <sys/vfs.h>
#include <unistd.h>
#endif

#include "common/model_spec.hpp"
#include "serve/paged_slot_pool_v05.hpp"
#include "vision/vis_types.hpp"

namespace gx {
namespace v05 {

// ---------------------------------------------------------------------------
// Runtime Toggles (`GX_V05_PREFIX_CACHE`, `GX_V05_PREFIX_SSM_BF16`)
// ---------------------------------------------------------------------------
inline std::atomic<int>& prefix_cache_override_storage() noexcept {
    static std::atomic<int> v{-1};  // -1 = env default, 0 = off, 1 = on
    return v;
}

inline std::atomic<int>& prefix_ssm_bf16_override_storage() noexcept {
    static std::atomic<int> v{-1};  // -1 = env default, 0 = FP32 0-ULP, 1 = BF16 opt-in
    return v;
}

inline void set_v05_prefix_cache_override(int mode) noexcept {
    prefix_cache_override_storage().store(mode < 0 ? -1 : (mode != 0 ? 1 : 0),
                                          std::memory_order_relaxed);
}

inline void set_v05_prefix_ssm_bf16_override(int mode) noexcept {
    prefix_ssm_bf16_override_storage().store(mode < 0 ? -1 : (mode != 0 ? 1 : 0),
                                             std::memory_order_relaxed);
}

// Default: 1 (enabled); set GX_V05_PREFIX_CACHE=0 for legacy slot_reset.
inline bool v05_prefix_cache_enabled() noexcept {
    const int ov = prefix_cache_override_storage().load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    const char* e = std::getenv("GX_V05_PREFIX_CACHE");
    if (e != nullptr && e[0] != '\0') return std::atoi(e) != 0;
    return true;
}

// Default: 0 (exact FP32 0-ULP GDN checkpoints); set GX_V05_PREFIX_SSM_BF16=1 for opt-in BF16 SSM.
inline bool v05_prefix_ssm_bf16_enabled() noexcept {
    const int ov = prefix_ssm_bf16_override_storage().load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    const char* e = std::getenv("GX_V05_PREFIX_SSM_BF16");
    if (e != nullptr && e[0] != '\0') return std::atoi(e) != 0;
    return false;
}

// ---------------------------------------------------------------------------
// Constants & Spec-Parameterized Checkpoint Geometry
// ---------------------------------------------------------------------------
static constexpr uint32_t kRadixRootNode         = 0u;
static constexpr uint32_t kInvalidRadixNode      = UINT32_MAX;
static constexpr uint32_t kMilestoneStrideTokens = 1024u;
static constexpr uint32_t kMilestoneMinPrompt    = 4096u;
static constexpr uint64_t kNvmeAlignBytes        = 4096ull;
static constexpr int      kPleHist               = 9;
static constexpr int64_t  kPleEmptyToken         = -1;

inline constexpr uint64_t round_up_4k(uint64_t n) noexcept {
    return (n + (kNvmeAlignBytes - 1ull)) & ~(kNvmeAlignBytes - 1ull);
}

// Exact GDN recurrent checkpoint byte sizes (ssm_base + conv_base + idx_dead, 0 B PLE, 0 B idx_tail).
struct GdnCheckpointLayout {
    uint64_t ssm_bytes_per_rank          = 0u;
    uint64_t conv_bytes_per_rank         = 0u;
    uint64_t idx_dead_bytes_per_rank     = 0u;
    uint64_t total_bytes_per_rank        = 0u;
    uint64_t total_bytes_all_ranks       = 0u;
    uint64_t nvme_aligned_bytes_per_rank = 0u;
    uint64_t nvme_aligned_bytes_all_ranks = 0u;
    int32_t  tp_ranks                    = 1;
    bool     ssm_bf16                    = false;
    bool     include_idx_dead            = true;
};

template <typename Spec>
inline constexpr GdnCheckpointLayout gdn_checkpoint_layout(bool ssm_bf16         = false,
                                                           bool include_idx_dead = true) noexcept {
    GdnCheckpointLayout L{};
    const uint64_t ssm_elem_b = ssm_bf16 ? 2ull : 4ull;
    if constexpr (Spec::kFamily == gx::ModelFamily::kNemoChonk95B) {
        // 32L GDP r=3: [32][kLocGdpHeads][64][128] FP32 (12.0 MiB/card TP2) +
        //              [32][3][kGdpConvDim/kTP] FP32 (3.09 MiB/card TP2) = 15.09 MiB/card!
        L.ssm_bytes_per_rank = (uint64_t)Spec::kGdpLayers * (uint64_t)Spec::kLocGdpHeads *
                               (uint64_t)Spec::kGdpVHeadDim * (uint64_t)Spec::kGdpQkHeadDim * ssm_elem_b;
        L.conv_bytes_per_rank = (uint64_t)Spec::kGdpLayers * 3ull *
                                (uint64_t)(Spec::kGdpConvDim / Spec::kTP) * 4ull;
        L.idx_dead_bytes_per_rank = 0ull;  // pool_stride=1 NoPE DSA MQA has no block-4 dead-key acc
    } else {
        // Active recurrent GDN state spans Spec::kGdnLayers (QSA layers have no GDN state).
        L.ssm_bytes_per_rank = (uint64_t)Spec::kGdnLayers * (uint64_t)Spec::kLocVHeads *
                               (uint64_t)Spec::kGdnHeadDim * (uint64_t)Spec::kGdnHeadDim * ssm_elem_b;
        // Conv1D window stays exact FP32 (4 taps per kGdnQkvLoc across kGdnLayers).
        L.conv_bytes_per_rank = (uint64_t)Spec::kGdnLayers * (uint64_t)Spec::kGdnQkvLoc * 4ull * 4ull;
        // QSAIndexer dead-key running accumulator (kIdxDim FP32 per QSA layer).
        // idx_tail is empty at every 64-token boundary (pos % 4 == 0) -> 0 B.
        // ple_hist is reconstructed deterministically from the last 9 token IDs -> 0 B.
        L.idx_dead_bytes_per_rank =
            include_idx_dead ? ((uint64_t)Spec::kQsaLayers * (uint64_t)Spec::kIdxDim * 4ull) : 0ull;
    }
    L.total_bytes_per_rank         = L.ssm_bytes_per_rank + L.conv_bytes_per_rank + L.idx_dead_bytes_per_rank;
    L.tp_ranks                     = Spec::kTP;
    L.total_bytes_all_ranks        = L.total_bytes_per_rank * (uint64_t)Spec::kTP;
    L.nvme_aligned_bytes_per_rank  = round_up_4k(L.total_bytes_per_rank);
    L.nvme_aligned_bytes_all_ranks = L.nvme_aligned_bytes_per_rank * (uint64_t)Spec::kTP;
    L.ssm_bf16                     = ssm_bf16;
    L.include_idx_dead             = include_idx_dead;
    return L;
}

// v0.6.0 `GXKV0004` 15.09 MiB/card NemoChonk GDP Prefix Checkpoint Codec (host-callable, FNV-1a verified).
struct GdpCheckpointV4Header {
    char     magic[8];          // "GXKV0004"
    uint32_t version;           // 4
    uint32_t family_id;         // (uint32_t)gx::ModelFamily::kNemoChonk95B (5)
    uint16_t tp;                // 1 or 2
    uint16_t rank;              // 0 or 1
    uint32_t gdp_layers;        // 32
    uint32_t loc_gdp_heads;     // 12 (TP2) or 24 (TP1)
    uint32_t conv_dim_loc;      // 8448 (TP2) or 16896 (TP1)
    uint32_t ntokens;
    uint64_t ssm_bytes;         // 12,582,912 (TP2)
    uint64_t conv_bytes;        //  3,244,032 (TP2)
    uint64_t payload_hash;      // FNV-1a 64 over [ssm_bytes + conv_bytes]
    uint64_t header_hash;       // FNV-1a 64 over [0, offsetof(header_hash))
};
static_assert(std::is_standard_layout_v<GdpCheckpointV4Header>, "GdpCheckpointV4Header standard-layout");
static_assert(std::is_trivially_copyable_v<GdpCheckpointV4Header>, "GdpCheckpointV4Header trivially copyable");

inline uint64_t gdp_ckpt_fnv1a(const void* data, size_t n) noexcept {
    uint64_t h = 14695981039346656037ull;
    const uint8_t* p = reinterpret_cast<const uint8_t*>(data);
    for (size_t i = 0; i < n; ++i) {
        h ^= (uint64_t)p[i];
        h *= 1099511628211ull;
    }
    return h;
}

template <typename Spec>
inline bool serialize_gdp_checkpoint_v4(int rank, uint32_t ntokens,
                                        const void* ssm_data, size_t ssm_bytes,
                                        const void* conv_data, size_t conv_bytes,
                                        std::vector<uint8_t>& out_blob) {
    constexpr auto lay = gdn_checkpoint_layout<Spec>(false, false);
    if (!ssm_data || !conv_data) return false;
    if (ssm_bytes != lay.ssm_bytes_per_rank || conv_bytes != lay.conv_bytes_per_rank) return false;
    GdpCheckpointV4Header h{};
    std::memcpy(h.magic, "GXKV0004", 8);
    h.version       = 4u;
    h.family_id     = static_cast<uint32_t>(Spec::kFamily);
    h.tp            = static_cast<uint16_t>(Spec::kTP);
    h.rank          = static_cast<uint16_t>(rank);
    h.gdp_layers    = static_cast<uint32_t>(Spec::kGdpLayers);
    h.loc_gdp_heads = static_cast<uint32_t>(Spec::kLocGdpHeads);
    h.conv_dim_loc  = static_cast<uint32_t>(Spec::kGdpConvDim / Spec::kTP);
    h.ntokens       = ntokens;
    h.ssm_bytes     = ssm_bytes;
    h.conv_bytes    = conv_bytes;
    out_blob.resize(sizeof(GdpCheckpointV4Header) + ssm_bytes + conv_bytes);
    uint8_t* payload = out_blob.data() + sizeof(GdpCheckpointV4Header);
    std::memcpy(payload, ssm_data, ssm_bytes);
    std::memcpy(payload + ssm_bytes, conv_data, conv_bytes);
    h.payload_hash = gdp_ckpt_fnv1a(payload, ssm_bytes + conv_bytes);
    h.header_hash  = gdp_ckpt_fnv1a(&h, offsetof(GdpCheckpointV4Header, header_hash));
    std::memcpy(out_blob.data(), &h, sizeof(GdpCheckpointV4Header));
    return true;
}

template <typename Spec>
inline bool restore_gdp_checkpoint_v4(const std::vector<uint8_t>& blob, int expected_rank,
                                      uint32_t& out_ntokens,
                                      void* ssm_dst, size_t ssm_bytes,
                                      void* conv_dst, size_t conv_bytes) {
    constexpr auto lay = gdn_checkpoint_layout<Spec>(false, false);
    if (!ssm_dst || !conv_dst) return false;
    if (blob.size() != sizeof(GdpCheckpointV4Header) + lay.ssm_bytes_per_rank + lay.conv_bytes_per_rank)
        return false;
    GdpCheckpointV4Header h{};
    std::memcpy(&h, blob.data(), sizeof(GdpCheckpointV4Header));
    if (std::memcmp(h.magic, "GXKV0004", 8) != 0 || h.version != 4u) return false;
    if (h.family_id != static_cast<uint32_t>(Spec::kFamily)) return false;
    if (h.tp != static_cast<uint16_t>(Spec::kTP) || h.rank != static_cast<uint16_t>(expected_rank))
        return false;
    if (h.ssm_bytes != ssm_bytes || h.conv_bytes != conv_bytes) return false;
    if (gdp_ckpt_fnv1a(&h, offsetof(GdpCheckpointV4Header, header_hash)) != h.header_hash)
        return false;
    const uint8_t* payload = blob.data() + sizeof(GdpCheckpointV4Header);
    if (gdp_ckpt_fnv1a(payload, ssm_bytes + conv_bytes) != h.payload_hash) return false;
    std::memcpy(ssm_dst, payload, ssm_bytes);
    std::memcpy(conv_dst, payload + ssm_bytes, conv_bytes);
    out_ntokens = h.ntokens;
    return true;
}

// Analytical per-token dense/MoE/GDN/QSA compute FLOPs parameterized on Spec::* (for Marconi utility).
template <typename Spec>
inline constexpr double spec_dense_flops_per_token() noexcept {
    // Active MoE routed (kTopK * 3 * E * FFN) + shared (3 * E * FFN), 2 FLOPs/MAC
    const double moe_macs =
        (double)Spec::kLayers * ((double)(Spec::kTopK + 1) * 3.0 * (double)Spec::kEmbd * (double)Spec::kFfn);
    // GDN linear projections (qkv + gate + ssm_out) + per-step state recurrence (2 * H_v * D^2)
    const double gdn_qkv_tot  = (double)(2 * Spec::kGdnQkHeads + Spec::kGdnVHeads) * (double)Spec::kGdnHeadDim;
    const double gdn_gate_tot = (double)Spec::kGdnVHeads * (double)Spec::kGdnHeadDim;
    const double gdn_macs =
        (double)Spec::kGdnLayers *
        ((double)Spec::kEmbd * (gdn_qkv_tot + 2.0 * gdn_gate_tot) +
         2.0 * (double)Spec::kGdnVHeads * (double)Spec::kGdnHeadDim * (double)Spec::kGdnHeadDim);
    // QSA linear projections (q+gate + k + v + o)
    const double qsa_q_tot  = (double)Spec::kQsaQHeads * 2.0 * (double)Spec::kQsaHeadDim;
    const double qsa_kv_tot = 2.0 * (double)Spec::kQsaKvHeads * (double)Spec::kQsaHeadDim;
    const double qsa_o_tot  = (double)Spec::kQsaQHeads * (double)Spec::kQsaHeadDim;
    const double qsa_macs =
        (double)Spec::kQsaLayers * ((double)Spec::kEmbd * (qsa_q_tot + qsa_kv_tot + qsa_o_tot));
    return 2.0 * (moe_macs + gdn_macs + qsa_macs);
}

template <typename Spec>
inline constexpr double spec_qsa_attn_flops_per_tok_ctx() noexcept {
    // 2 * QK^T + 2 * PV = 4 * kQsaLayers * kQsaQHeads * kQsaHeadDim per attended KV token
    return 4.0 * (double)Spec::kQsaLayers * (double)Spec::kQsaQHeads * (double)Spec::kQsaHeadDim;
}

// ---------------------------------------------------------------------------
// Deterministic PLE Ring Token-ID Tail Reconstruction (`kPleHist = 9`, 0 B snapshot)
// ---------------------------------------------------------------------------
struct PleTailTokens {
    std::array<int64_t, kPleHist> tok_ids = {
        kPleEmptyToken, kPleEmptyToken, kPleEmptyToken,
        kPleEmptyToken, kPleEmptyToken, kPleEmptyToken,
        kPleEmptyToken, kPleEmptyToken, kPleEmptyToken,
    };
    uint32_t valid_count = 0u;  // number of valid tokens in [0..9], right-aligned at [9 - valid_count .. 8]
    uint32_t pos0        = 0u;  // prefix length at which ring is evaluated
};

// Reconstruct exact chronological PLE ring token IDs ending at `pos0` (ring[8] = ids[pos0 - 1]).
template <typename IntT>
inline PleTailTokens reconstruct_ple_tail(const std::vector<IntT>& ids, uint32_t pos0) noexcept {
    PleTailTokens out{};
    const uint32_t clamped = std::min<uint32_t>(pos0, (uint32_t)ids.size());
    out.pos0 = clamped;
    const uint32_t n = std::min<uint32_t>(clamped, (uint32_t)kPleHist);
    out.valid_count = n;
    for (uint32_t i = 0u; i < n; ++i) {
        out.tok_ids[(size_t)(kPleHist - (int)n + (int)i)] = (int64_t)ids[(size_t)(clamped - n + i)];
    }
    return out;
}

// ---------------------------------------------------------------------------
// Multimodal Vision Boundary Helpers & 128-Bit Chunk Hashing
// ---------------------------------------------------------------------------
inline bool vis_pos_is_mid_image(uint32_t pos, const std::vector<gx::vis::VisSpanKey>& spans) noexcept {
    for (const auto& sp : spans) {
        if (sp.tok_len <= 0) continue;
        const uint32_t s0 = (sp.tok_start > 0) ? (uint32_t)sp.tok_start : 0u;
        const uint32_t s1 = s0 + (uint32_t)sp.tok_len;
        if (s0 < pos && pos < s1) return true;
        if (s0 >= pos) break;
    }
    return false;
}

// Round `len` down to a 64-token page boundary that NEVER falls strictly inside any VisSpanKey.
// Guarantees pos % 64 == 0 (hence pos % 4 == 0 and mrope_open.blk < 0) and zero mid-image splits.
inline uint32_t align_page_safe_vis(uint32_t len, const std::vector<gx::vis::VisSpanKey>& spans) noexcept {
    uint32_t L = len & ~kPageMask;
    if (spans.empty() || L == 0u) return L;
    bool adjusted = true;
    while (adjusted && L > 0u) {
        adjusted = false;
        for (const auto& sp : spans) {
            if (sp.tok_len <= 0) continue;
            const uint32_t s0 = (sp.tok_start > 0) ? (uint32_t)sp.tok_start : 0u;
            const uint32_t s1 = s0 + (uint32_t)sp.tok_len;
            if (s0 < L && L < s1) {
                L = s0 & ~kPageMask;
                adjusted = true;
                break;
            }
        }
    }
    return L;
}

inline std::vector<gx::vis::VisSpanKey> vis_spans_before(const std::vector<gx::vis::VisSpanKey>& spans,
                                                         uint32_t end_pos) {
    std::vector<gx::vis::VisSpanKey> out;
    for (const auto& sp : spans) {
        if (sp.tok_start < (int32_t)end_pos) {
            out.push_back(sp);
        } else {
            break;
        }
    }
    return out;
}

// 128-bit rolling chunk key over (parent_hash, tokens[0..63], overlapping VisSpanKey metadata).
struct ChunkKey128 {
    uint64_t lo = 0ull;
    uint64_t hi = 0ull;

    bool operator==(const ChunkKey128& o) const noexcept { return lo == o.lo && hi == o.hi; }
    bool operator!=(const ChunkKey128& o) const noexcept { return !(*this == o); }
};

struct ChunkKey128Hash {
    size_t operator()(const ChunkKey128& k) const noexcept {
        uint64_t x = k.lo ^ (k.hi * 0x9E3779B97F4A7C15ull);
        x ^= x >> 30u;
        x *= 0xBF58476D1CE4E5B9ull;
        x ^= x >> 27u;
        x *= 0x94D049BB133111EBull;
        x ^= x >> 31u;
        return (size_t)x;
    }
};

inline uint64_t splitmix64_step(uint64_t z) noexcept {
    z += 0x9E3779B97F4A7C15ull;
    z = (z ^ (z >> 30u)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27u)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31u);
}

inline void mix128(ChunkKey128& h, uint64_t v) noexcept {
    const uint64_t m0 = splitmix64_step(h.lo ^ v);
    const uint64_t m1 = splitmix64_step(h.hi ^ (v * 0xD6E8FEB86659FD93ull) ^ (m0 >> 17u));
    h.lo = m0 ^ (m1 << 13u) ^ (m1 >> 51u);
    h.hi = m1 ^ (m0 << 29u) ^ (m0 >> 35u);
}

inline ChunkKey128 root_chunk_key() noexcept {
    return ChunkKey128{0x5630353052414458ull, 0x47444E5153413634ull};  // "V050RADX" / "GDNQSA64"
}

// Hash a 64-token chunk `[chunk_start .. chunk_start + 64)` chained from `prev`, folding
// every overlapping VisSpanKey {tok_start, tok_len, h_m, w_m, hash_lo, hash_hi}.
inline ChunkKey128 hash_radix_chunk(const ChunkKey128&                       prev,
                                    const int64_t*                           chunk_toks,
                                    uint32_t                                 chunk_start,
                                    const std::vector<gx::vis::VisSpanKey>&  vis_spans) noexcept {
    ChunkKey128 h = prev;
    mix128(h, 0x544F4B4348554E4Bull ^ (uint64_t)chunk_start);  // "TOKCHUNK"
    for (uint32_t i = 0u; i < kPageTokens; ++i) {
        mix128(h, (uint64_t)chunk_toks[i]);
    }

    const int64_t c0 = (int64_t)chunk_start;
    const int64_t c1 = c0 + (int64_t)kPageTokens;
    uint64_t n_ov = 0ull;
    for (const auto& sp : vis_spans) {
        const int64_t s0 = (int64_t)sp.tok_start;
        const int64_t s1 = s0 + (int64_t)sp.tok_len;
        if (s1 <= c0) continue;
        if (s0 >= c1) break;
        ++n_ov;
        mix128(h, 0x5649535350414E31ull);  // "VISSPAN1"
        mix128(h, ((uint64_t)(uint32_t)sp.tok_start << 32u) | (uint64_t)(uint32_t)sp.tok_len);
        mix128(h, ((uint64_t)(uint32_t)sp.h_m << 32u) | (uint64_t)(uint32_t)sp.w_m);
        mix128(h, sp.hash_lo);
        mix128(h, sp.hash_hi);
    }
    mix128(h, 0x564953434E543030ull ^ n_ov);
    return h;
}

// ---------------------------------------------------------------------------
// 3-Tier HiState Storage Hierarchy & OS-Disk Safety Guard
// ---------------------------------------------------------------------------
enum class StorageTier : uint8_t {
    kNone           = 0,
    kTier1Vram      = 1,
    kTier2PinnedDdr5 = 2,
    kTier3Nvme      = 3,
};

inline const char* storage_tier_name(StorageTier t) noexcept {
    switch (t) {
        case StorageTier::kNone:            return "none";
        case StorageTier::kTier1Vram:       return "vram";
        case StorageTier::kTier2PinnedDdr5: return "ddr5";
        case StorageTier::kTier3Nvme:       return "nvme";
    }
    return "unknown";
}

enum class CheckpointReason : uint8_t {
    kNone           = 0,
    kPromptBoundary = 1,  // (a) prompt/turn boundary rounded down to 64
    kBranchPoint    = 2,  // (b) radix branch point (children >= 2)
    kMilestone1024  = 3,  // (c) coarse 1,024-token milestone on >= 4,096-token prompts
};

// Tier-3 NVMe extent descriptor carrying GUARDRAILS §1.17 MTYPE_UC HipFile bounce metadata.
struct Tier3NvmeExtent {
    uint32_t slot_idx              = UINT32_MAX;
    uint64_t file_offset           = 0ull;   // 4 KiB-aligned offset in radix_ssm.bin
    uint64_t payload_bytes         = 0ull;   // exact total checkpoint bytes
    uint64_t aligned_bytes         = 0ull;   // 4 KiB-aligned O_DIRECT / HipFile extent size
    uint64_t mtype_uc_bounce_bytes = 0ull;   // required hipDeviceMallocUncached bounce bytes/rank
    bool     requires_mtype_uc     = true;   // GUARDRAILS §1.17: MUST DMA to MTYPE_UC -> D2D cached VRAM
    bool     persisted             = false;  // NV-8: true ONLY after verified full-byte write
};

// Planned tier movement emitted on admission / promotion / demotion for engine execution.
struct TierTransferOp {
    uint32_t        node_id      = kInvalidRadixNode;
    uint64_t        ckpt_id      = 0ull;
    StorageTier     src_tier     = StorageTier::kNone;
    StorageTier     dst_tier     = StorageTier::kNone;
    uint64_t        bytes        = 0ull;
    Tier3NvmeExtent nvme_extent{};
    bool            use_mtype_uc = false;  // true whenever Tier 3 HipFile P2P DMA is involved
};

// Dynamic OS-disk safety guard (GUARDRAILS §2.3):
// Rejects empty/relative paths, ".." traversal, root "/", "/tmp", RAM-backed tmpfs/ramfs,
// and any path whose nearest existing ancestor resides on the same filesystem device (st_dev)
// as "/" (0 B written on OS disk "/").
inline bool verify_nvme_path_safe_non_os_disk(const std::string& path,
                                              bool               require_dedicated_mount = false) {
    (void)require_dedicated_mount;
    if (path.empty() || path[0] != '/') return false;
    if (path == "/" || path == "/tmp" || path.compare(0u, 5u, "/tmp/") == 0) return false;
    if (path.find("/../") != std::string::npos ||
        (path.size() >= 3u && path.compare(path.size() - 3u, 3u, "/..") == 0)) {
        return false;
    }
#if defined(__linux__) && !defined(__HIP_DEVICE_COMPILE__)
    struct stat st_root {};
    if (::stat("/", &st_root) != 0) return false;
    std::string probe = path;
    struct stat st_anc {};
    while (!probe.empty()) {
        if (::stat(probe.c_str(), &st_anc) == 0) {
            // Must reside on a different non-RAM-backed mount/device than OS root "/".
            if (st_anc.st_dev == st_root.st_dev) return false;
            struct statfs sfs {};
            if (::statfs(probe.c_str(), &sfs) == 0) {
                const unsigned long ft = static_cast<unsigned long>(sfs.f_type);
                if (ft == 0x01021994ul /* TMPFS_MAGIC */ || ft == 0x858458f6ul /* RAMFS_MAGIC */) {
                    return false;
                }
            }
            return true;
        }
        const size_t slash = probe.find_last_of('/');
        if (slash == std::string::npos || slash == 0u) {
            probe = "/";
            if (::stat(probe.c_str(), &st_anc) == 0) {
                return st_anc.st_dev != st_root.st_dev;
            }
            break;
        }
        probe.resize(slash);
    }
    return false;
#else
    return false;
#endif
}

struct HybridRadixConfig {
    // Model geometry (initialize via HybridRadixConfig::for_spec<Spec>())
    GdnCheckpointLayout ckpt_layout{};
    uint64_t            kv_page_bytes_all_ranks   = 0ull;
    double              dense_flops_per_token     = 0.0;
    double              qsa_attn_flops_per_tok_ctx = 0.0;
    uint32_t            qsa_idx_width             = 2051u;

    // 3-Tier HiState capacity budgets
    uint64_t    tier1_vram_bytes        = 256ull << 20;   // VRAM GDN checkpoint budget
    uint64_t    tier2_ddr5_bytes        = 2048ull << 20;  // Pinned DDR5 GDN checkpoint budget
    uint64_t    rss_anon_hard_cap_bytes = 4096ull << 20;  // Hard RssAnon / SwapDelta==0 cap
    uint64_t    tier3_nvme_bytes        = 0ull;           // Opt-in Tier 3 NVMe budget (0 = disabled)
    bool        tier3_nvme_enabled      = false;          // Opt-in OFF by default
    std::string tier3_nvme_path         = "";
    bool        tier3_bypass_mount_check = false;         // ONLY for offline unit tests (0 disk I/O)
    bool        allow_promote_to_vram   = true;

    // Marconi recency decay factor: recency_factor = exp(-recency_decay_lambda * age_ticks)
    double      recency_decay_lambda    = 0.005;

    template <typename Spec>
    static HybridRadixConfig for_spec(int32_t kv_mode          = 1,
                                      bool    with_idx_pool    = true,
                                      bool    ssm_bf16         = false,
                                      bool    include_idx_dead = true) {
        HybridRadixConfig c{};
        c.ckpt_layout                = gx::v05::gdn_checkpoint_layout<Spec>(ssm_bf16, include_idx_dead);
        c.kv_page_bytes_all_ranks    = (uint64_t)gx::v05::kv_page_bytes_all_ranks<Spec>(kv_mode, with_idx_pool);
        c.dense_flops_per_token      = gx::v05::spec_dense_flops_per_token<Spec>();
        c.qsa_attn_flops_per_tok_ctx = gx::v05::spec_qsa_attn_flops_per_tok_ctx<Spec>();
        c.qsa_idx_width              = (uint32_t)Spec::kIdxWidth;
        return c;
    }

    uint64_t effective_tier2_budget() const noexcept {
        return std::min(tier2_ddr5_bytes, rss_anon_hard_cap_bytes);
    }
};

// ---------------------------------------------------------------------------
// Prometheus /metrics Telemetry Counters
// ---------------------------------------------------------------------------
struct HybridRadixMetrics {
    uint64_t gx_prefix_cache_hits_total       = 0ull;
    uint64_t gx_prefix_tokens_saved_total     = 0ull;
    uint64_t gx_gdn_tier_restores_total[3]    = {0ull, 0ull, 0ull};  // [0]=VRAM, [1]=DDR5, [2]=NVMe
    uint64_t gx_prefix_cache_lookups_total    = 0ull;
    uint64_t gx_prefix_cache_evictions_total  = 0ull;
    uint64_t gx_gdn_tier_demotions_total      = 0ull;
    uint64_t gx_gdn_tier_promotions_total     = 0ull;
};

// ---------------------------------------------------------------------------
// Radix Node & Lookup / Insert Result Structs
// ---------------------------------------------------------------------------
struct RadixNode {
    uint32_t id        = kInvalidRadixNode;
    uint32_t parent    = kInvalidRadixNode;
    bool     alive     = false;
    uint32_t start_pos = 0u;   // multiple of kPageTokens
    uint32_t end_pos   = 0u;   // multiple of kPageTokens

    std::vector<int64_t>             edge_tokens;  // [end_pos - start_pos]
    std::vector<ChunkKey128>         chunk_keys;   // [(end_pos - start_pos) / 64]
    std::vector<uint32_t>            phys_pages;   // [(end_pos - start_pos) / 64], pinned in PagedSlotPool
    std::vector<gx::vis::VisSpanKey> prefix_vis;   // all VisSpanKeys starting before end_pos
    std::unordered_map<ChunkKey128, uint32_t, ChunkKey128Hash> children;

    // Exact v0.3.5 M-RoPE state at end_pos (when boundary_safe_for_ckpt == true, mrope_open.blk < 0)
    int32_t                 mrope_delta            = 0;
    gx::vis::MropeOpenGrp   mrope_open             = gx::vis::kInactiveOpenGrp;
    bool                    boundary_safe_for_ckpt = true;

    // Lock / recency tracking
    uint32_t lock_count       = 0u;
    uint64_t created_tick     = 0ull;
    uint64_t last_access_tick = 0ull;
    uint64_t hit_count        = 0ull;

    // Sparse Marconi GDN checkpoint state (decoupled from active slots)
    bool             has_gdn_ckpt     = false;
    bool             is_branch_target = false;
    CheckpointReason ckpt_reason      = CheckpointReason::kNone;
    StorageTier      ckpt_tier        = StorageTier::kNone;
    uint64_t         ckpt_id          = 0ull;
    uint64_t         ckpt_bytes       = 0ull;
    Tier3NvmeExtent  nvme_extent{};
    std::vector<uint8_t> tier2_host_blob;  // optional host backing payload in DDR5 tier
};

struct PrefixMatchResult {
    uint32_t              matched_kv_tokens  = 0u;  // longest non-mid-image 64-aligned KV match
    uint32_t              restorable_tokens  = 0u;  // deepest GDN checkpoint <= matched_kv_tokens
    uint32_t              kv_node_id         = kRadixRootNode;
    uint32_t              ckpt_node_id       = kInvalidRadixNode;
    StorageTier           ckpt_tier          = StorageTier::kNone;
    uint64_t              ckpt_id            = 0ull;
    Tier3NvmeExtent       nvme_extent{};
    int32_t               mrope_delta        = 0;
    gx::vis::MropeOpenGrp mrope_open         = gx::vis::kInactiveOpenGrp;
    PleTailTokens         ple_tail{};
    std::vector<uint32_t> phys_pages;        // restorable_tokens / 64 physical pages for CoW fork
    std::vector<uint32_t> all_kv_phys_pages; // matched_kv_tokens / 64 physical pages
    std::vector<TierTransferOp> tier_ops;    // any promotion/demotion emitted during lookup
    bool                  cache_disabled     = false;
};

struct CheckpointPlanEntry {
    uint32_t         pos    = 0u;
    CheckpointReason reason = CheckpointReason::kNone;
};

struct InsertPrefixResult {
    uint32_t                         leaf_node_id   = kRadixRootNode;
    uint32_t                         aligned_tokens = 0u;
    uint32_t                         pages_pinned   = 0u;
    std::vector<uint32_t>            branch_nodes;  // nodes that newly reached children >= 2
    std::vector<CheckpointPlanEntry> ckpt_plan;     // sparse Marconi checkpoint points
};

// ---------------------------------------------------------------------------
// HybridRadixCache (`gx::v05::HybridRadixCache`)
// ---------------------------------------------------------------------------
class HybridRadixCache {
public:
    HybridRadixCache() { init(HybridRadixConfig::for_spec<gx::ActiveSpec>()); }

    explicit HybridRadixCache(const HybridRadixConfig& cfg) { init(cfg); }

    bool init(const HybridRadixConfig& cfg) {
        cfg_ = cfg;
        // Enforce OS-disk safety guard before enabling Tier 3 NVMe.
        if (cfg_.tier3_nvme_enabled && !cfg_.tier3_bypass_mount_check) {
            if (!verify_nvme_path_safe_non_os_disk(cfg_.tier3_nvme_path)) {
                cfg_.tier3_nvme_enabled = false;
                cfg_.tier3_nvme_bytes   = 0ull;
            }
        }

        nodes_.clear();
        free_node_ids_.clear();
        tier3_free_slots_.clear();
        metrics_      = HybridRadixMetrics{};
        clock_tick_   = 0ull;
        next_ckpt_id_ = 1ull;
        tier_used_[0] = tier_used_[1] = tier_used_[2] = 0ull;

        // Allocate root node (id == 0)
        RadixNode root{};
        root.id                     = kRadixRootNode;
        root.parent                 = kInvalidRadixNode;
        root.alive                  = true;
        root.start_pos              = 0u;
        root.end_pos                = 0u;
        root.mrope_delta            = 0;
        root.mrope_open             = gx::vis::kInactiveOpenGrp;
        root.boundary_safe_for_ckpt = false;
        nodes_.push_back(std::move(root));

        // Pre-initialize O(1) fixed-stride 4 KiB-aligned Tier 3 NVMe extent free-list.
        const uint64_t slot_b = cfg_.ckpt_layout.nvme_aligned_bytes_all_ranks;
        if (cfg_.tier3_nvme_enabled && slot_b > 0ull && cfg_.tier3_nvme_bytes >= slot_b) {
            const uint64_t n_slots = cfg_.tier3_nvme_bytes / slot_b;
            const uint32_t capped  = (uint32_t)std::min<uint64_t>(n_slots, 65536ull);
            tier3_free_slots_.reserve(capped);
            for (uint32_t i = 0u; i < capped; ++i) {
                tier3_free_slots_.push_back(capped - 1u - i);
            }
        }
        return true;
    }

    const HybridRadixConfig&  config() const noexcept  { return cfg_; }
    const HybridRadixMetrics& metrics() const noexcept { return metrics_; }
    uint64_t                  clock_tick() const noexcept { return clock_tick_; }

    uint64_t tier_used_bytes(StorageTier t) const noexcept {
        if (t == StorageTier::kTier1Vram) return tier_used_[0];
        if (t == StorageTier::kTier2PinnedDdr5) return tier_used_[1];
        if (t == StorageTier::kTier3Nvme) return tier_used_[2];
        return 0ull;
    }

    uint64_t tier_budget_bytes(StorageTier t) const noexcept {
        if (t == StorageTier::kTier1Vram) return cfg_.tier1_vram_bytes;
        if (t == StorageTier::kTier2PinnedDdr5) return cfg_.effective_tier2_budget();
        if (t == StorageTier::kTier3Nvme) return cfg_.tier3_nvme_enabled ? cfg_.tier3_nvme_bytes : 0ull;
        return 0ull;
    }

    const RadixNode* get_node(uint32_t id) const noexcept {
        if (id >= nodes_.size() || !nodes_[id].alive) return nullptr;
        return &nodes_[id];
    }

    size_t live_node_count() const noexcept {
        size_t n = 0u;
        for (const auto& nd : nodes_) {
            if (nd.alive && nd.id != kRadixRootNode) ++n;
        }
        return n;
    }

    size_t checkpoint_count(StorageTier filter = StorageTier::kNone) const noexcept {
        size_t n = 0u;
        for (const auto& nd : nodes_) {
            if (!nd.alive || !nd.has_gdn_ckpt) continue;
            if (filter == StorageTier::kNone || nd.ckpt_tier == filter) ++n;
        }
        return n;
    }

    // -----------------------------------------------------------------------
    // Sparse Marconi Checkpoint Placement Planner:
    //   Materialize ONLY at:
    //     (a) prompt/turn boundary rounded down to 64 (and non-mid-image)
    //     (b) radix branch points (children >= 2, non-mid-image)
    //     (c) coarse 1,024-token milestones on >= 4,096-token prompts (non-mid-image)
    // -----------------------------------------------------------------------
    static std::vector<CheckpointPlanEntry> plan_sparse_checkpoints(
        uint32_t                                prompt_len,
        const std::vector<gx::vis::VisSpanKey>& vis_spans,
        const std::vector<uint32_t>&            branch_positions = {}) {
        std::vector<CheckpointPlanEntry> out;
        const uint32_t end_aligned = align_page_safe_vis(prompt_len, vis_spans);
        if (end_aligned == 0u) return out;

        auto add_unique = [&](uint32_t pos, CheckpointReason reason) {
            if (pos == 0u || pos > end_aligned || (pos & kPageMask) != 0u) return;
            if (vis_pos_is_mid_image(pos, vis_spans)) return;
            for (auto& e : out) {
                if (e.pos == pos) return;  // keep earlier highest-priority reason
            }
            out.push_back(CheckpointPlanEntry{pos, reason});
        };

        // (a) Prompt/turn boundary rounded down to 64
        add_unique(end_aligned, CheckpointReason::kPromptBoundary);

        // (b) Radix branch points
        for (uint32_t bp : branch_positions) {
            add_unique(bp, CheckpointReason::kBranchPoint);
        }

        // (c) Coarse 1,024-token milestones ONLY when prompt_len >= 4,096
        if (prompt_len >= kMilestoneMinPrompt) {
            for (uint32_t m = kMilestoneStrideTokens; m < end_aligned; m += kMilestoneStrideTokens) {
                const uint32_t safe_m = align_page_safe_vis(m, vis_spans);
                if (safe_m > 0u && safe_m < end_aligned) {
                    add_unique(safe_m, CheckpointReason::kMilestone1024);
                }
            }
        }

        std::sort(out.begin(), out.end(),
                  [](const CheckpointPlanEntry& a, const CheckpointPlanEntry& b) {
                      return a.pos < b.pos;
                  });
        return out;
    }

    // -----------------------------------------------------------------------
    // FLOP-Aware Marconi Eviction Scoring
    //   utility(node) = (recompute_flops_saved(node) / max(1.0, snapshot_bytes(node))) * recency_factor
    // -----------------------------------------------------------------------
    double recompute_flops_saved(uint32_t node_id) const noexcept {
        if (node_id >= nodes_.size() || !nodes_[node_id].alive || node_id == kRadixRootNode) return 0.0;
        const RadixNode& nd = nodes_[node_id];
        uint32_t span_start = nd.start_pos;
        if (nd.has_gdn_ckpt) {
            // Distance back to nearest checkpointed ancestor (exact tokens that would need
            // recomputation if this GDN checkpoint is dropped/demoted).
            span_start = nearest_ckpt_ancestor_pos(node_id);
        }
        const uint32_t span_end = nd.end_pos;
        if (span_end <= span_start) return 0.0;
        const double n_toks  = (double)(span_end - span_start);
        const double avg_ctx = std::min<double>(0.5 * (double)(span_start + span_end),
                                                (double)cfg_.qsa_idx_width);
        return n_toks * (cfg_.dense_flops_per_token + cfg_.qsa_attn_flops_per_tok_ctx * avg_ctx);
    }

    uint64_t snapshot_bytes(uint32_t node_id) const noexcept {
        if (node_id >= nodes_.size() || !nodes_[node_id].alive || node_id == kRadixRootNode) return 0ull;
        const RadixNode& nd = nodes_[node_id];
        const uint64_t kv_b  = (uint64_t)nd.phys_pages.size() * cfg_.kv_page_bytes_all_ranks;
        const uint64_t gdn_b = nd.has_gdn_ckpt ? nd.ckpt_bytes : 0ull;
        return kv_b + gdn_b;
    }

    double recency_factor(uint32_t node_id) const noexcept {
        if (node_id >= nodes_.size() || !nodes_[node_id].alive) return 0.0;
        const uint64_t last = nodes_[node_id].last_access_tick;
        const double age    = (clock_tick_ > last) ? (double)(clock_tick_ - last) : 0.0;
        return std::exp(-cfg_.recency_decay_lambda * age);
    }

    double node_utility(uint32_t node_id) const noexcept {
        const double flops = recompute_flops_saved(node_id);
        const double bytes = std::max<double>(1.0, (double)snapshot_bytes(node_id));
        return (flops / bytes) * recency_factor(node_id);
    }

    // Checkpoint-only utility (for comparing two GDN checkpoints competing for Tier 1/2/3 budget).
    double checkpoint_utility(uint32_t node_id) const noexcept {
        if (node_id >= nodes_.size() || !nodes_[node_id].alive || !nodes_[node_id].has_gdn_ckpt) {
            return 0.0;
        }
        const double flops = recompute_flops_saved(node_id);
        const double bytes = std::max<double>(1.0, (double)nodes_[node_id].ckpt_bytes);
        return (flops / bytes) * recency_factor(node_id);
    }

    // -----------------------------------------------------------------------
    // Deterministic PLE Ring Tail Reconstruction directly from Radix Path (0 B stored)
    // -----------------------------------------------------------------------
    PleTailTokens reconstruct_ple_tail_from_node(uint32_t node_id) const {
        PleTailTokens out{};
        if (node_id >= nodes_.size() || !nodes_[node_id].alive || node_id == kRadixRootNode) {
            return out;
        }
        out.pos0 = nodes_[node_id].end_pos;
        uint32_t need = std::min<uint32_t>(out.pos0, (uint32_t)kPleHist);
        out.valid_count = need;

        uint32_t write_idx = (uint32_t)kPleHist;
        uint32_t cur = node_id;
        while (need > 0u && cur != kRadixRootNode && cur != kInvalidRadixNode) {
            const RadixNode& nd = nodes_[cur];
            const size_t avail  = nd.edge_tokens.size();
            const size_t take   = std::min<size_t>((size_t)need, avail);
            for (size_t i = 0u; i < take; ++i) {
                --write_idx;
                out.tok_ids[write_idx] = nd.edge_tokens[avail - 1u - i];
            }
            need -= (uint32_t)take;
            cur = nd.parent;
        }
        return out;
    }

    // -----------------------------------------------------------------------
    // Locking / Pinning (prevents eviction & demotion while active slots use a path)
    // -----------------------------------------------------------------------
    void lock_path(uint32_t node_id) noexcept {
        uint32_t cur = node_id;
        while (cur != kInvalidRadixNode && cur < nodes_.size() && nodes_[cur].alive) {
            ++nodes_[cur].lock_count;
            if (cur == kRadixRootNode) break;
            cur = nodes_[cur].parent;
        }
    }

    void unlock_path(uint32_t node_id) noexcept {
        uint32_t cur = node_id;
        while (cur != kInvalidRadixNode && cur < nodes_.size() && nodes_[cur].alive) {
            if (nodes_[cur].lock_count > 0u) --nodes_[cur].lock_count;
            if (cur == kRadixRootNode) break;
            cur = nodes_[cur].parent;
        }
    }

    // -----------------------------------------------------------------------
    // Multimodal-Safe Prefix Lookup (`match_prefix`)
    //   - Respects GX_V05_PREFIX_CACHE=0 (returns empty miss).
    //   - Hashes 64-token chunks folding overlapping VisSpanKeys.
    //   - Verifies exact gx::vis::lcp_len_vis() against stored tokens & VisSpanKeys.
    //   - Clamps match length to <= sp.tok_start rounded down to 64-token boundary.
    //   - Restores exact (mrope_delta, mrope_open) with mrope_open.blk < 0 verified.
    //   - Reconstructs PLE kPleHist=9 tail token IDs (0 B snapshot).
    //   - Records telemetry & triggers HiState promotion if enabled.
    // -----------------------------------------------------------------------
    PrefixMatchResult match_prefix(const std::vector<int64_t>&             ids,
                                   const std::vector<gx::vis::VisSpanKey>& vis_spans,
                                   bool                                    promote_on_hit = true) {
        PrefixMatchResult res{};
        if (!v05_prefix_cache_enabled()) {
            res.cache_disabled = true;
            return res;
        }
        ++metrics_.gx_prefix_cache_lookups_total;
        ++clock_tick_;

        const uint32_t max_aligned = align_page_safe_vis((uint32_t)ids.size(), vis_spans);
        if (max_aligned < kPageTokens) return res;

        // Walk radix tree chunk-by-chunk using 128-bit rolling multimodal chunk keys.
        const uint32_t max_chunks = (uint32_t)(ids.size() >> kPageShift);
        ChunkKey128 h = root_chunk_key();
        uint32_t cur = kRadixRootNode;
        uint32_t pos_chunks = 0u;

        std::vector<uint32_t> visited_nodes;
        std::vector<uint32_t> path_pages;
        std::vector<int64_t>  stored_prefix_ids;
        std::vector<gx::vis::VisSpanKey> stored_prefix_vis;

        while (pos_chunks < max_chunks) {
            const ChunkKey128 first_key =
                hash_radix_chunk(h, ids.data() + (size_t)pos_chunks * kPageTokens,
                                 pos_chunks * kPageTokens, vis_spans);
            auto it = nodes_[cur].children.find(first_key);
            if (it == nodes_[cur].children.end()) break;

            const uint32_t child_id = it->second;
            const RadixNode& ch     = nodes_[child_id];
            const uint32_t edge_ch  = (uint32_t)ch.chunk_keys.size();

            // Match chunk-by-chunk along this compressed edge, verifying exact token equality.
            uint32_t matched_in_edge = 0u;
            ChunkKey128 h_step = h;
            for (uint32_t c = 0u; c < edge_ch && (pos_chunks + c) < max_chunks; ++c) {
                const uint32_t tok_off = (pos_chunks + c) * kPageTokens;
                const ChunkKey128 ck = (c == 0u)
                    ? first_key
                    : hash_radix_chunk(h_step, ids.data() + tok_off, tok_off, vis_spans);
                if (ck != ch.chunk_keys[c]) break;
                // Exact token check on this 64-token chunk (defends against any hash collision).
                bool eq = true;
                const int64_t* a = ids.data() + tok_off;
                const int64_t* b = ch.edge_tokens.data() + (size_t)c * kPageTokens;
                for (uint32_t t = 0u; t < kPageTokens; ++t) {
                    if (a[t] != b[t]) { eq = false; break; }
                }
                if (!eq) break;
                h_step = ck;
                ++matched_in_edge;
            }
            if (matched_in_edge == 0u) break;

            // Append matched edge tokens/pages for exact lcp_len_vis verification.
            const size_t tok_add = (size_t)matched_in_edge * kPageTokens;
            stored_prefix_ids.insert(stored_prefix_ids.end(),
                                     ch.edge_tokens.begin(),
                                     ch.edge_tokens.begin() + (ptrdiff_t)tok_add);
            for (uint32_t c = 0u; c < matched_in_edge; ++c) {
                path_pages.push_back(ch.phys_pages[c]);
            }
            stored_prefix_vis = ch.prefix_vis;
            visited_nodes.push_back(child_id);
            pos_chunks += matched_in_edge;
            h = h_step;

            if (matched_in_edge < edge_ch) {
                // Stopped strictly inside a compressed edge (no deeper nodes).
                break;
            }
            cur = child_id;
        }

        if (stored_prefix_ids.empty()) return res;

        // MANDATORY v0.3.5 multimodal exact verification via gx::vis::lcp_len_vis().
        // Trim stored_prefix_vis to spans starting before stored_prefix_ids.size().
        std::vector<gx::vis::VisSpanKey> clipped_stored_vis =
            vis_spans_before(stored_prefix_vis, (uint32_t)stored_prefix_ids.size());
        const size_t exact_lcp =
            gx::vis::lcp_len_vis(ids, vis_spans, stored_prefix_ids, clipped_stored_vis);

        // Clamp match length to <= sp.tok_start rounded down to a 64-token boundary
        // (guaranteed non-mid-image against BOTH query vis_spans and stored vis_spans).
        uint32_t safe_kv_tokens = align_page_safe_vis((uint32_t)exact_lcp, vis_spans);
        safe_kv_tokens          = align_page_safe_vis(safe_kv_tokens, clipped_stored_vis);
        const uint32_t safe_kv_pages = safe_kv_tokens >> kPageShift;

        if (safe_kv_pages == 0u) return res;

        res.matched_kv_tokens = safe_kv_tokens;
        res.all_kv_phys_pages.assign(path_pages.begin(), path_pages.begin() + (ptrdiff_t)safe_kv_pages);

        // Identify terminal KV node covering safe_kv_tokens and deepest materialized GDN checkpoint
        // at end_pos <= safe_kv_tokens (guaranteed non-mid-image & 64-token aligned).
        uint32_t best_kv_node   = kRadixRootNode;
        uint32_t best_ckpt_node = kInvalidRadixNode;
        for (uint32_t nid : visited_nodes) {
            RadixNode& nd = nodes_[nid];
            if (nd.start_pos < safe_kv_tokens) {
                nd.last_access_tick = clock_tick_;
                best_kv_node        = nid;
            }
            if (nd.end_pos <= safe_kv_tokens && nd.boundary_safe_for_ckpt && nd.has_gdn_ckpt) {
                best_ckpt_node = nid;
            }
        }
        res.kv_node_id = best_kv_node;

        if (best_ckpt_node != kInvalidRadixNode) {
            RadixNode& ck = nodes_[best_ckpt_node];
            const StorageTier hit_tier = ck.ckpt_tier;

            // Record tier restore counter BEFORE any promotion so Prometheus reflects source tier.
            if (hit_tier == StorageTier::kTier1Vram) {
                ++metrics_.gx_gdn_tier_restores_total[0];
            } else if (hit_tier == StorageTier::kTier2PinnedDdr5) {
                ++metrics_.gx_gdn_tier_restores_total[1];
            } else if (hit_tier == StorageTier::kTier3Nvme) {
                ++metrics_.gx_gdn_tier_restores_total[2];
            }
            ++metrics_.gx_prefix_cache_hits_total;
            metrics_.gx_prefix_tokens_saved_total += ck.end_pos;

            ck.last_access_tick = clock_tick_;
            ++ck.hit_count;

            res.restorable_tokens = ck.end_pos;
            res.ckpt_node_id      = best_ckpt_node;
            res.ckpt_tier         = hit_tier;
            res.ckpt_id           = ck.ckpt_id;
            res.nvme_extent       = ck.nvme_extent;
            res.mrope_delta       = ck.mrope_delta;
            res.mrope_open        = ck.mrope_open;  // verified blk < 0 at 64-tok boundary
            res.ple_tail          = reconstruct_ple_tail_from_node(best_ckpt_node);

            const uint32_t ck_pages = ck.end_pos >> kPageShift;
            res.phys_pages.assign(path_pages.begin(), path_pages.begin() + (ptrdiff_t)ck_pages);

            // Automatic HiState promotion on Tier 2 / Tier 3 hit if VRAM budget allows.
            if (promote_on_hit && hit_tier != StorageTier::kTier1Vram) {
                promote_checkpoint(best_ckpt_node, res.tier_ops);
            }
        } else {
            // Even without a GDN checkpoint, expose exact M-RoPE state for the safe KV boundary.
            gx::vis::mrope_state_at_prefix(safe_kv_tokens, vis_spans, res.mrope_delta, res.mrope_open);
            res.ple_tail = reconstruct_ple_tail(ids, safe_kv_tokens);
        }
        return res;
    }

    // -----------------------------------------------------------------------
    // Insert Prompt Prefix into Radix Tree & Pin Unshared Physical KV Pages
    //   - Inserts all full 64-token pages up to `align_page_safe_vis(n_tokens, vis_spans)`.
    //   - Splits compressed edges cleanly on divergence and marks branch points (`children >= 2`).
    //   - Computes exact (mrope_delta, mrope_open) on every boundary-safe node (mrope_open.blk < 0).
    //   - Returns sparse Marconi checkpoint plan for caller to materialize GDN checkpoints.
    // -----------------------------------------------------------------------
    InsertPrefixResult insert_prefix(const std::vector<int64_t>&             ids,
                                     const std::vector<gx::vis::VisSpanKey>& vis_spans,
                                     const std::vector<uint32_t>&            slot_phys_pages,
                                     PagedSlotPool&                          pool) {
        InsertPrefixResult out{};
        if (!v05_prefix_cache_enabled()) return out;
        ++clock_tick_;

        const uint32_t max_toks_from_pages = (uint32_t)slot_phys_pages.size() * kPageTokens;
        const uint32_t raw_limit = std::min<uint32_t>((uint32_t)ids.size(), max_toks_from_pages);
        const uint32_t aligned   = align_page_safe_vis(raw_limit, vis_spans);
        if (aligned < kPageTokens) return out;

        out.aligned_tokens = aligned;
        const uint32_t total_chunks = aligned >> kPageShift;

        // Precompute rolling 128-bit keys for every 64-token chunk.
        std::vector<ChunkKey128> keys(total_chunks);
        ChunkKey128 h = root_chunk_key();
        for (uint32_t c = 0u; c < total_chunks; ++c) {
            h = hash_radix_chunk(h, ids.data() + (size_t)c * kPageTokens,
                                 c * kPageTokens, vis_spans);
            keys[c] = h;
        }

        uint32_t cur = kRadixRootNode;
        uint32_t pos_chunks = 0u;
        std::vector<uint32_t> branch_positions;

        while (pos_chunks < total_chunks) {
            const ChunkKey128& first_key = keys[pos_chunks];
            auto it = nodes_[cur].children.find(first_key);
            if (it == nodes_[cur].children.end()) {
                // Create a new leaf edge covering remaining chunks [pos_chunks .. total_chunks).
                const uint32_t leaf = alloc_node();
                RadixNode& nd = nodes_[leaf];
                nd.parent           = cur;
                nd.start_pos        = pos_chunks * kPageTokens;
                nd.end_pos          = total_chunks * kPageTokens;
                nd.created_tick     = clock_tick_;
                nd.last_access_tick = clock_tick_;
                nd.edge_tokens.assign(ids.begin() + (ptrdiff_t)nd.start_pos,
                                      ids.begin() + (ptrdiff_t)nd.end_pos);
                nd.chunk_keys.assign(keys.begin() + (ptrdiff_t)pos_chunks, keys.end());
                nd.prefix_vis       = vis_spans_before(vis_spans, nd.end_pos);
                nd.phys_pages.reserve(total_chunks - pos_chunks);
                for (uint32_t c = pos_chunks; c < total_chunks; ++c) {
                    const uint32_t phys = slot_phys_pages[c];
                    if (pool.pin_page(phys)) {
                        nd.phys_pages.push_back(phys);
                        ++out.pages_pinned;
                    } else {
                        // Roll back any pins acquired for this failed leaf.
                        for (uint32_t p : nd.phys_pages) pool.unpin_page(p);
                        nd.phys_pages.clear();
                        free_node_slot(leaf);
                        out.leaf_node_id = cur;
                        return out;
                    }
                }
                update_node_mrope(nd);

                nodes_[cur].children[first_key] = leaf;
                if (cur != kRadixRootNode && nodes_[cur].children.size() >= 2u) {
                    nodes_[cur].is_branch_target = true;
                    out.branch_nodes.push_back(cur);
                    if (nodes_[cur].boundary_safe_for_ckpt) {
                        branch_positions.push_back(nodes_[cur].end_pos);
                    }
                }
                cur = leaf;
                pos_chunks = total_chunks;
                break;
            }

            const uint32_t child_id = it->second;
            const uint32_t edge_ch  = (uint32_t)nodes_[child_id].chunk_keys.size();

            // Count exact matching chunks along this edge.
            uint32_t m = 0u;
            while (m < edge_ch && (pos_chunks + m) < total_chunks) {
                if (nodes_[child_id].chunk_keys[m] != keys[pos_chunks + m]) break;
                const int64_t* a = ids.data() + (size_t)(pos_chunks + m) * kPageTokens;
                const int64_t* b = nodes_[child_id].edge_tokens.data() + (size_t)m * kPageTokens;
                bool eq = true;
                for (uint32_t t = 0u; t < kPageTokens; ++t) {
                    if (a[t] != b[t]) { eq = false; break; }
                }
                if (!eq) break;
                ++m;
            }

            // Also verify VisSpanKey exact match at the matched extent so a hash collision
            // could never merge distinct images onto the same node.
            if (m > 0u) {
                const uint32_t end_tok = (pos_chunks + m) * kPageTokens;
                const auto q_vis = vis_spans_before(vis_spans, end_tok);
                const auto s_vis = vis_spans_before(nodes_[child_id].prefix_vis, end_tok);
                if (!vis_span_vecs_equal(q_vis, s_vis)) {
                    // Find earliest differing span and clamp m before it.
                    uint32_t clamped_tok = end_tok;
                    const size_t mn = std::min(q_vis.size(), s_vis.size());
                    size_t idx = 0u;
                    while (idx < mn && q_vis[idx].same_span_and_content(s_vis[idx])) ++idx;
                    if (idx < q_vis.size() && idx < s_vis.size()) {
                        clamped_tok = (uint32_t)std::min(q_vis[idx].tok_start, s_vis[idx].tok_start);
                    } else if (idx < q_vis.size()) {
                        clamped_tok = (uint32_t)q_vis[idx].tok_start;
                    } else if (idx < s_vis.size()) {
                        clamped_tok = (uint32_t)s_vis[idx].tok_start;
                    }
                    const uint32_t safe_end = clamped_tok & ~kPageMask;
                    const uint32_t start_tok = pos_chunks * kPageTokens;
                    m = (safe_end > start_tok) ? ((safe_end - start_tok) >> kPageShift) : 0u;
                }
            }

            if (m == 0u) {
                // Exact collision avoidance fallback: cannot share this child edge.
                break;
            }

            if (m < edge_ch) {
                // Split `child_id` into [0..m) (mid) -> [m..edge_ch) (child_id).
                const uint32_t mid = split_edge(child_id, m);
                cur = mid;
                pos_chunks += m;
                if (nodes_[mid].boundary_safe_for_ckpt && pos_chunks < total_chunks) {
                    // Next iteration will attach a 2nd child onto `mid`, making it a branch point.
                }
            } else {
                nodes_[child_id].last_access_tick = clock_tick_;
                cur = child_id;
                pos_chunks += edge_ch;
            }
        }

        // Collect all branch points along the root->cur path for sparse Marconi planning.
        for (uint32_t p = cur; p != kRadixRootNode && p != kInvalidRadixNode; p = nodes_[p].parent) {
            if (nodes_[p].children.size() >= 2u && nodes_[p].boundary_safe_for_ckpt) {
                branch_positions.push_back(nodes_[p].end_pos);
            }
        }

        out.leaf_node_id = cur;
        out.ckpt_plan    = plan_sparse_checkpoints((uint32_t)ids.size(), vis_spans, branch_positions);
        return out;
    }

    // Find the exact node along `leaf_node_id`'s path ending at `target_pos` (splitting an edge if
    // `target_pos` is a 1,024-token milestone strictly inside a compressed edge!).
    uint32_t ensure_node_at_pos(uint32_t leaf_node_id, uint32_t target_pos) {
        if (leaf_node_id >= nodes_.size() || !nodes_[leaf_node_id].alive) return kInvalidRadixNode;
        if (target_pos == 0u || (target_pos & kPageMask) != 0u) return kInvalidRadixNode;

        uint32_t cur = leaf_node_id;
        while (cur != kRadixRootNode && cur != kInvalidRadixNode) {
            const RadixNode& nd = nodes_[cur];
            if (target_pos == nd.end_pos) return cur;
            if (target_pos > nd.start_pos && target_pos < nd.end_pos) {
                const uint32_t split_chunks = (target_pos - nd.start_pos) >> kPageShift;
                return split_edge(cur, split_chunks);
            }
            cur = nd.parent;
        }
        return kInvalidRadixNode;
    }

    // -----------------------------------------------------------------------
    // HiState 3-Tier GDN Checkpoint Admission, Demotion & Promotion
    // -----------------------------------------------------------------------
    bool attach_gdn_checkpoint(uint32_t                     node_id,
                               CheckpointReason             reason,
                               std::vector<TierTransferOp>& out_ops,
                               const std::vector<uint8_t>*  host_payload = nullptr) {
        if (node_id >= nodes_.size() || !nodes_[node_id].alive || node_id == kRadixRootNode) {
            return false;
        }
        RadixNode& nd = nodes_[node_id];
        if (!nd.boundary_safe_for_ckpt || (nd.end_pos & kPageMask) != 0u) return false;
        if (nd.has_gdn_ckpt) return true;  // already materialized

        const uint64_t ck_bytes   = cfg_.ckpt_layout.total_bytes_all_ranks;
        const uint64_t nvme_bytes = cfg_.ckpt_layout.nvme_aligned_bytes_all_ranks;
        if (ck_bytes == 0ull) return false;

        ++clock_tick_;
        nd.last_access_tick = clock_tick_;

        // Try Tier 1 VRAM first, then Tier 2 Pinned DDR5, then opt-in Tier 3 NVMe.
        if (cfg_.tier1_vram_bytes >= ck_bytes) {
            if (make_room_in_tier1(ck_bytes, node_id, out_ops)) {
                place_checkpoint_in_tier(node_id, StorageTier::kTier1Vram, reason, ck_bytes,
                                         out_ops, host_payload);
                return true;
            }
        }
        if (cfg_.effective_tier2_budget() >= ck_bytes) {
            if (make_room_in_tier2(ck_bytes, node_id, out_ops)) {
                place_checkpoint_in_tier(node_id, StorageTier::kTier2PinnedDdr5, reason, ck_bytes,
                                         out_ops, host_payload);
                return true;
            }
        }
        if (cfg_.tier3_nvme_enabled && cfg_.tier3_nvme_bytes >= nvme_bytes && nvme_bytes > 0ull) {
            if (make_room_in_tier3(nvme_bytes, node_id, out_ops)) {
                place_checkpoint_in_tier(node_id, StorageTier::kTier3Nvme, reason, ck_bytes,
                                         out_ops, host_payload);
                return true;
            }
        }
        return false;
    }

    // Drop a node's checkpoint metadata when external pinned-DDR5 storage evicts it (keeps
    // radix hit telemetry 100% synchronized with live checkpoint availability).
    void drop_checkpoint_node(uint32_t node_id) {
        if (node_id < nodes_.size() && nodes_[node_id].alive) {
            drop_checkpoint(node_id);
        }
    }

    // Explicitly demote a specific unlocked checkpoint down 1 tier (VRAM -> DDR5 -> NVMe).
    bool demote_checkpoint(uint32_t node_id, std::vector<TierTransferOp>& out_ops) {
        if (node_id >= nodes_.size() || !nodes_[node_id].alive) return false;
        RadixNode& nd = nodes_[node_id];
        if (!nd.has_gdn_ckpt || nd.lock_count > 0u) return false;

        const uint64_t ck_bytes   = nd.ckpt_bytes;
        const uint64_t nvme_bytes = cfg_.ckpt_layout.nvme_aligned_bytes_all_ranks;

        if (nd.ckpt_tier == StorageTier::kTier1Vram) {
            if (cfg_.effective_tier2_budget() >= ck_bytes &&
                make_room_in_tier2(ck_bytes, node_id, out_ops)) {
                move_checkpoint_tier(node_id, StorageTier::kTier2PinnedDdr5, out_ops);
                return true;
            }
            if (cfg_.tier3_nvme_enabled && cfg_.tier3_nvme_bytes >= nvme_bytes &&
                make_room_in_tier3(nvme_bytes, node_id, out_ops)) {
                move_checkpoint_tier(node_id, StorageTier::kTier3Nvme, out_ops);
                return true;
            }
            drop_checkpoint(node_id);
            return true;
        }
        if (nd.ckpt_tier == StorageTier::kTier2PinnedDdr5) {
            if (cfg_.tier3_nvme_enabled && cfg_.tier3_nvme_bytes >= nvme_bytes &&
                make_room_in_tier3(nvme_bytes, node_id, out_ops)) {
                move_checkpoint_tier(node_id, StorageTier::kTier3Nvme, out_ops);
                return true;
            }
            drop_checkpoint(node_id);
            return true;
        }
        if (nd.ckpt_tier == StorageTier::kTier3Nvme) {
            drop_checkpoint(node_id);
            return true;
        }
        return false;
    }

    // Promote a Tier 2 / Tier 3 checkpoint up to Tier 1 VRAM (or Tier 3 -> Tier 2 if VRAM disabled).
    bool promote_checkpoint(uint32_t node_id, std::vector<TierTransferOp>& out_ops) {
        if (node_id >= nodes_.size() || !nodes_[node_id].alive) return false;
        RadixNode& nd = nodes_[node_id];
        if (!nd.has_gdn_ckpt || nd.ckpt_tier == StorageTier::kTier1Vram) return false;

        const uint64_t ck_bytes = nd.ckpt_bytes;
        if (cfg_.allow_promote_to_vram && cfg_.tier1_vram_bytes >= ck_bytes) {
            if (make_room_in_tier1(ck_bytes, node_id, out_ops)) {
                move_checkpoint_tier(node_id, StorageTier::kTier1Vram, out_ops);
                return true;
            }
        }
        if (nd.ckpt_tier == StorageTier::kTier3Nvme && cfg_.effective_tier2_budget() >= ck_bytes) {
            if (make_room_in_tier2(ck_bytes, node_id, out_ops)) {
                move_checkpoint_tier(node_id, StorageTier::kTier2PinnedDdr5, out_ops);
                return true;
            }
        }
        return false;
    }

    // -----------------------------------------------------------------------
    // FLOP-Aware Marconi Leaf Eviction (reclaims KV pages + GDN checkpoints)
    //   - Evicts strictly unlocked leaf nodes in ascending `node_utility()` order.
    //   - Never evicts locked/pinned nodes (lock_count > 0) or root.
    // -----------------------------------------------------------------------
    uint32_t evict_kv_pages(uint32_t need_pages, PagedSlotPool& pool) {
        uint32_t freed_pages = 0u;
        while (freed_pages < need_pages) {
            uint32_t victim = pick_lowest_utility_evictable_leaf();
            if (victim == kInvalidRadixNode) break;
            freed_pages += evict_leaf_node(victim, pool);
        }
        return freed_pages;
    }

    // Evict one specific lowest-utility unlocked leaf (returns evicted node ID or kInvalidRadixNode).
    uint32_t evict_one_leaf(PagedSlotPool& pool, uint32_t* out_freed_pages = nullptr) {
        const uint32_t victim = pick_lowest_utility_evictable_leaf();
        if (victim == kInvalidRadixNode) {
            if (out_freed_pages) *out_freed_pages = 0u;
            return kInvalidRadixNode;
        }
        const uint32_t freed = evict_leaf_node(victim, pool);
        if (out_freed_pages) *out_freed_pages = freed;
        return victim;
    }

    // Evict all unlocked nodes cleanly (returns total KV pages unpinned).
    uint32_t evict_all_unlocked(PagedSlotPool& pool) {
        return evict_kv_pages(UINT32_MAX, pool);
    }

    // -----------------------------------------------------------------------
    // Prometheus /metrics Formatter
    // -----------------------------------------------------------------------
    std::string format_prometheus_metrics(const PagedSlotPool* pool = nullptr) const {
        const uint64_t cow_shared = pool ? pool->shared_pages() : 0ull;
        char buf[1536];
        std::snprintf(
            buf, sizeof(buf),
            "# HELP gx_prefix_cache_hits_total Total hybrid radix prefix cache hits\n"
            "# TYPE gx_prefix_cache_hits_total counter\n"
            "gx_prefix_cache_hits_total %llu\n"
            "# HELP gx_prefix_tokens_saved_total Total prompt tokens skipped via hybrid radix cache\n"
            "# TYPE gx_prefix_tokens_saved_total counter\n"
            "gx_prefix_tokens_saved_total %llu\n"
            "# HELP gx_cow_pages_shared Current number of CoW-shared 64-token KV pages (refcount > 1)\n"
            "# TYPE gx_cow_pages_shared gauge\n"
            "gx_cow_pages_shared %llu\n"
            "# HELP gx_gdn_tier_restores_total GDN recurrent checkpoint restores by storage tier\n"
            "# TYPE gx_gdn_tier_restores_total counter\n"
            "gx_gdn_tier_restores_total{tier=\"vram\"} %llu\n"
            "gx_gdn_tier_restores_total{tier=\"ddr5\"} %llu\n"
            "gx_gdn_tier_restores_total{tier=\"nvme\"} %llu\n",
            (unsigned long long)metrics_.gx_prefix_cache_hits_total,
            (unsigned long long)metrics_.gx_prefix_tokens_saved_total,
            (unsigned long long)cow_shared,
            (unsigned long long)metrics_.gx_gdn_tier_restores_total[0],
            (unsigned long long)metrics_.gx_gdn_tier_restores_total[1],
            (unsigned long long)metrics_.gx_gdn_tier_restores_total[2]);
        return std::string(buf);
    }

    // Self-audit verifying tier byte budgets, RssAnon cap, tree connectivity, and M-RoPE invariants.
    bool verify_invariants() const {
        if (tier_used_[0] > cfg_.tier1_vram_bytes) return false;
        if (tier_used_[1] > cfg_.effective_tier2_budget()) return false;
        if (cfg_.tier3_nvme_enabled) {
            if (tier_used_[2] > cfg_.tier3_nvme_bytes) return false;
        } else {
            if (tier_used_[2] != 0ull) return false;
        }

        uint64_t sum_t[3] = {0ull, 0ull, 0ull};
        for (const auto& nd : nodes_) {
            if (!nd.alive) continue;
            if (nd.id != kRadixRootNode) {
                if ((nd.start_pos & kPageMask) != 0u || (nd.end_pos & kPageMask) != 0u) return false;
                if (nd.end_pos <= nd.start_pos) return false;
                const size_t n_ch = (size_t)((nd.end_pos - nd.start_pos) >> kPageShift);
                if (nd.chunk_keys.size() != n_ch || nd.phys_pages.size() != n_ch) return false;
                if (nd.edge_tokens.size() != (size_t)(nd.end_pos - nd.start_pos)) return false;
                // Every boundary-safe 64-token node MUST have mrope_open.blk < 0!
                if (nd.boundary_safe_for_ckpt && nd.mrope_open.blk >= 0) return false;
                if (nd.has_gdn_ckpt && !nd.boundary_safe_for_ckpt) return false;
                if (nd.parent >= nodes_.size() || !nodes_[nd.parent].alive) return false;
                if (nodes_[nd.parent].lock_count < nd.lock_count) return false;
            }
            if (nd.has_gdn_ckpt) {
                if (nd.ckpt_tier == StorageTier::kTier1Vram) {
                    sum_t[0] += nd.ckpt_bytes;
                } else if (nd.ckpt_tier == StorageTier::kTier2PinnedDdr5) {
                    sum_t[1] += nd.ckpt_bytes;
                } else if (nd.ckpt_tier == StorageTier::kTier3Nvme) {
                    if (!nd.nvme_extent.requires_mtype_uc || !nd.nvme_extent.persisted) return false;
                    if ((nd.nvme_extent.file_offset & (kNvmeAlignBytes - 1ull)) != 0ull) return false;
                    sum_t[2] += nd.nvme_extent.aligned_bytes;
                } else {
                    return false;
                }
            }
        }
        return sum_t[0] == tier_used_[0] && sum_t[1] == tier_used_[1] && sum_t[2] == tier_used_[2];
    }

private:
    static bool vis_span_vecs_equal(const std::vector<gx::vis::VisSpanKey>& a,
                                    const std::vector<gx::vis::VisSpanKey>& b) noexcept {
        if (a.size() != b.size()) return false;
        for (size_t i = 0u; i < a.size(); ++i) {
            if (!a[i].same_span_and_content(b[i])) return false;
        }
        return true;
    }

    uint32_t alloc_node() {
        if (!free_node_ids_.empty()) {
            const uint32_t id = free_node_ids_.back();
            free_node_ids_.pop_back();
            nodes_[id]       = RadixNode{};
            nodes_[id].id    = id;
            nodes_[id].alive = true;
            return id;
        }
        const uint32_t id = (uint32_t)nodes_.size();
        RadixNode nd{};
        nd.id    = id;
        nd.alive = true;
        nodes_.push_back(std::move(nd));
        return id;
    }

    void free_node_slot(uint32_t id) {
        if (id == kRadixRootNode || id >= nodes_.size()) return;
        nodes_[id]       = RadixNode{};
        nodes_[id].id    = id;
        nodes_[id].alive = false;
        free_node_ids_.push_back(id);
    }

    static void update_node_mrope(RadixNode& nd) noexcept {
        nd.boundary_safe_for_ckpt = !vis_pos_is_mid_image(nd.end_pos, nd.prefix_vis);
        if (nd.boundary_safe_for_ckpt) {
            gx::vis::mrope_state_at_prefix(nd.end_pos, nd.prefix_vis, nd.mrope_delta, nd.mrope_open);
        } else {
            nd.mrope_delta = 0;
            nd.mrope_open  = gx::vis::kInactiveOpenGrp;
        }
    }

    // Split `child_id` after `split_chunks` (0 < split_chunks < edge_chunks).
    // Transfers ownership of the first `split_chunks` pinned KV pages to the new intermediate node
    // `mid` (0 extra page pins!) while keeping `child_id`'s checkpoint & children at its tail.
    uint32_t split_edge(uint32_t child_id, uint32_t split_chunks) {
        const uint32_t mid       = alloc_node();
        const uint32_t parent_id = nodes_[child_id].parent;
        const uint32_t split_tok = split_chunks * kPageTokens;

        // Re-fetch references after alloc_node() (vector may have reallocated).
        RadixNode& ch = nodes_[child_id];
        RadixNode& md = nodes_[mid];

        md.parent           = parent_id;
        md.start_pos        = ch.start_pos;
        md.end_pos          = ch.start_pos + split_tok;
        md.lock_count       = ch.lock_count;
        md.created_tick     = ch.created_tick;
        md.last_access_tick = ch.last_access_tick;

        md.edge_tokens.assign(ch.edge_tokens.begin(), ch.edge_tokens.begin() + (ptrdiff_t)split_tok);
        md.chunk_keys.assign(ch.chunk_keys.begin(), ch.chunk_keys.begin() + (ptrdiff_t)split_chunks);
        md.phys_pages.assign(ch.phys_pages.begin(), ch.phys_pages.begin() + (ptrdiff_t)split_chunks);
        md.prefix_vis = vis_spans_before(ch.prefix_vis, md.end_pos);
        update_node_mrope(md);

        ch.edge_tokens.erase(ch.edge_tokens.begin(), ch.edge_tokens.begin() + (ptrdiff_t)split_tok);
        ch.chunk_keys.erase(ch.chunk_keys.begin(), ch.chunk_keys.begin() + (ptrdiff_t)split_chunks);
        ch.phys_pages.erase(ch.phys_pages.begin(), ch.phys_pages.begin() + (ptrdiff_t)split_chunks);
        ch.start_pos = md.end_pos;
        ch.parent    = mid;

        nodes_[parent_id].children[md.chunk_keys[0]] = mid;
        md.children[ch.chunk_keys[0]]                = child_id;
        return mid;
    }

    uint32_t nearest_ckpt_ancestor_pos(uint32_t node_id) const noexcept {
        uint32_t cur = nodes_[node_id].parent;
        while (cur != kRadixRootNode && cur != kInvalidRadixNode) {
            if (nodes_[cur].has_gdn_ckpt) return nodes_[cur].end_pos;
            cur = nodes_[cur].parent;
        }
        return 0u;
    }

    bool is_ancestor_or_self(uint32_t cand, uint32_t target) const noexcept {
        uint32_t cur = target;
        while (cur != kInvalidRadixNode && cur < nodes_.size() && nodes_[cur].alive) {
            if (cur == cand) return true;
            if (cur == kRadixRootNode) break;
            cur = nodes_[cur].parent;
        }
        return false;
    }

    uint32_t pick_lowest_utility_in_tier(StorageTier tier, uint32_t exclude_subtree_target) const noexcept {
        uint32_t best = kInvalidRadixNode;
        double   best_u = std::numeric_limits<double>::infinity();
        uint64_t best_t = UINT64_MAX;
        for (const auto& nd : nodes_) {
            if (!nd.alive || nd.id == kRadixRootNode || !nd.has_gdn_ckpt) continue;
            if (nd.ckpt_tier != tier) continue;
            if (nd.lock_count > 0u) continue;
            if (exclude_subtree_target != kInvalidRadixNode &&
                is_ancestor_or_self(nd.id, exclude_subtree_target)) {
                continue;
            }
            const double u = checkpoint_utility(nd.id);
            if (u < best_u || (u == best_u && nd.last_access_tick < best_t)) {
                best_u = u;
                best_t = nd.last_access_tick;
                best   = nd.id;
            }
        }
        return best;
    }

    uint32_t pick_lowest_utility_evictable_leaf() const noexcept {
        uint32_t best   = kInvalidRadixNode;
        double   best_u = std::numeric_limits<double>::infinity();
        uint64_t best_t = UINT64_MAX;
        for (const auto& nd : nodes_) {
            if (!nd.alive || nd.id == kRadixRootNode) continue;
            if (!nd.children.empty() || nd.lock_count > 0u) continue;
            const double u = node_utility(nd.id);
            if (u < best_u || (u == best_u && nd.last_access_tick < best_t)) {
                best_u = u;
                best_t = nd.last_access_tick;
                best   = nd.id;
            }
        }
        return best;
    }

    bool make_room_in_tier1(uint64_t need_bytes, uint32_t protect_node,
                            std::vector<TierTransferOp>& out_ops) {
        if (need_bytes > cfg_.tier1_vram_bytes) return false;
        while (tier_used_[0] + need_bytes > cfg_.tier1_vram_bytes) {
            const uint32_t v = pick_lowest_utility_in_tier(StorageTier::kTier1Vram, protect_node);
            if (v == kInvalidRadixNode) return false;
            demote_checkpoint(v, out_ops);
        }
        return true;
    }

    bool make_room_in_tier2(uint64_t need_bytes, uint32_t protect_node,
                            std::vector<TierTransferOp>& out_ops) {
        const uint64_t cap = cfg_.effective_tier2_budget();
        if (need_bytes > cap) return false;
        while (tier_used_[1] + need_bytes > cap) {
            const uint32_t v = pick_lowest_utility_in_tier(StorageTier::kTier2PinnedDdr5, protect_node);
            if (v == kInvalidRadixNode) return false;
            demote_checkpoint(v, out_ops);
        }
        return true;
    }

    bool make_room_in_tier3(uint64_t need_aligned_bytes, uint32_t protect_node,
                            std::vector<TierTransferOp>& out_ops) {
        if (!cfg_.tier3_nvme_enabled || need_aligned_bytes > cfg_.tier3_nvme_bytes) return false;
        while (tier_used_[2] + need_aligned_bytes > cfg_.tier3_nvme_bytes || tier3_free_slots_.empty()) {
            const uint32_t v = pick_lowest_utility_in_tier(StorageTier::kTier3Nvme, protect_node);
            if (v == kInvalidRadixNode) return false;
            (void)out_ops;
            drop_checkpoint(v);
        }
        return !tier3_free_slots_.empty();
    }

    Tier3NvmeExtent alloc_tier3_extent(uint64_t payload_bytes) {
        Tier3NvmeExtent ext{};
        const uint32_t slot = tier3_free_slots_.back();
        tier3_free_slots_.pop_back();
        const uint64_t slot_b     = cfg_.ckpt_layout.nvme_aligned_bytes_all_ranks;
        ext.slot_idx              = slot;
        ext.file_offset           = (uint64_t)slot * slot_b;
        ext.payload_bytes         = payload_bytes;
        ext.aligned_bytes         = slot_b;
        ext.mtype_uc_bounce_bytes = cfg_.ckpt_layout.nvme_aligned_bytes_per_rank;
        ext.requires_mtype_uc     = true;   // GUARDRAILS §1.17
        ext.persisted             = true;   // caller commits NV-8 checked write before exposing
        return ext;
    }

    void free_tier3_extent(Tier3NvmeExtent& ext) {
        if (ext.slot_idx != UINT32_MAX) {
            tier3_free_slots_.push_back(ext.slot_idx);
        }
        ext = Tier3NvmeExtent{};
    }

    void place_checkpoint_in_tier(uint32_t                     node_id,
                                  StorageTier                  dst_tier,
                                  CheckpointReason             reason,
                                  uint64_t                     ck_bytes,
                                  std::vector<TierTransferOp>& out_ops,
                                  const std::vector<uint8_t>*  host_payload) {
        RadixNode& nd  = nodes_[node_id];
        nd.has_gdn_ckpt = true;
        nd.ckpt_reason  = reason;
        nd.ckpt_tier    = dst_tier;
        nd.ckpt_id      = next_ckpt_id_++;
        nd.ckpt_bytes   = ck_bytes;
        nd.nvme_extent  = Tier3NvmeExtent{};
        nd.tier2_host_blob.clear();

        if (dst_tier == StorageTier::kTier1Vram) {
            tier_used_[0] += ck_bytes;
        } else if (dst_tier == StorageTier::kTier2PinnedDdr5) {
            tier_used_[1] += ck_bytes;
            if (host_payload) nd.tier2_host_blob = *host_payload;
        } else if (dst_tier == StorageTier::kTier3Nvme) {
            nd.nvme_extent = alloc_tier3_extent(ck_bytes);
            tier_used_[2] += nd.nvme_extent.aligned_bytes;
        }

        TierTransferOp op{};
        op.node_id      = node_id;
        op.ckpt_id      = nd.ckpt_id;
        op.src_tier     = StorageTier::kNone;
        op.dst_tier     = dst_tier;
        op.bytes        = ck_bytes;
        op.nvme_extent  = nd.nvme_extent;
        op.use_mtype_uc = (dst_tier == StorageTier::kTier3Nvme);
        out_ops.push_back(op);
    }

    void move_checkpoint_tier(uint32_t                     node_id,
                              StorageTier                  dst_tier,
                              std::vector<TierTransferOp>& out_ops) {
        RadixNode& nd          = nodes_[node_id];
        const StorageTier prev = nd.ckpt_tier;
        if (prev == dst_tier) return;

        // Release accounting from source tier.
        if (prev == StorageTier::kTier1Vram) {
            tier_used_[0] -= nd.ckpt_bytes;
        } else if (prev == StorageTier::kTier2PinnedDdr5) {
            tier_used_[1] -= nd.ckpt_bytes;
            nd.tier2_host_blob.clear();
            nd.tier2_host_blob.shrink_to_fit();
        } else if (prev == StorageTier::kTier3Nvme) {
            tier_used_[2] -= nd.nvme_extent.aligned_bytes;
            free_tier3_extent(nd.nvme_extent);
        }

        // Acquire accounting in destination tier.
        nd.ckpt_tier = dst_tier;
        if (dst_tier == StorageTier::kTier1Vram) {
            tier_used_[0] += nd.ckpt_bytes;
        } else if (dst_tier == StorageTier::kTier2PinnedDdr5) {
            tier_used_[1] += nd.ckpt_bytes;
        } else if (dst_tier == StorageTier::kTier3Nvme) {
            nd.nvme_extent = alloc_tier3_extent(nd.ckpt_bytes);
            tier_used_[2] += nd.nvme_extent.aligned_bytes;
        }

        if ((uint8_t)dst_tier > (uint8_t)prev) {
            ++metrics_.gx_gdn_tier_demotions_total;
        } else {
            ++metrics_.gx_gdn_tier_promotions_total;
        }

        TierTransferOp op{};
        op.node_id      = node_id;
        op.ckpt_id      = nd.ckpt_id;
        op.src_tier     = prev;
        op.dst_tier     = dst_tier;
        op.bytes        = nd.ckpt_bytes;
        op.nvme_extent  = nd.nvme_extent;
        op.use_mtype_uc = (prev == StorageTier::kTier3Nvme || dst_tier == StorageTier::kTier3Nvme);
        out_ops.push_back(op);
    }

    void drop_checkpoint(uint32_t node_id) {
        RadixNode& nd = nodes_[node_id];
        if (!nd.has_gdn_ckpt) return;
        if (nd.ckpt_tier == StorageTier::kTier1Vram) {
            tier_used_[0] -= nd.ckpt_bytes;
        } else if (nd.ckpt_tier == StorageTier::kTier2PinnedDdr5) {
            tier_used_[1] -= nd.ckpt_bytes;
            nd.tier2_host_blob.clear();
            nd.tier2_host_blob.shrink_to_fit();
        } else if (nd.ckpt_tier == StorageTier::kTier3Nvme) {
            tier_used_[2] -= nd.nvme_extent.aligned_bytes;
            free_tier3_extent(nd.nvme_extent);
        }
        nd.has_gdn_ckpt = false;
        nd.ckpt_reason  = CheckpointReason::kNone;
        nd.ckpt_tier    = StorageTier::kNone;
        nd.ckpt_id      = 0ull;
        nd.ckpt_bytes   = 0ull;
    }

    uint32_t evict_leaf_node(uint32_t node_id, PagedSlotPool& pool) {
        RadixNode& nd = nodes_[node_id];
        const uint32_t parent_id = nd.parent;
        const ChunkKey128 edge_k = nd.chunk_keys[0];

        drop_checkpoint(node_id);

        const uint32_t free_before = pool.free_pages();
        for (uint32_t phys : nd.phys_pages) {
            (void)pool.unpin_page(phys);
        }
        nd.phys_pages.clear();
        const uint32_t free_after = pool.free_pages();
        const uint32_t freed = (free_after >= free_before) ? (free_after - free_before) : 0u;

        if (parent_id < nodes_.size() && nodes_[parent_id].alive) {
            nodes_[parent_id].children.erase(edge_k);
        }
        free_node_slot(node_id);
        ++metrics_.gx_prefix_cache_evictions_total;
        return freed;
    }

    HybridRadixConfig      cfg_{};
    HybridRadixMetrics     metrics_{};
    std::vector<RadixNode> nodes_;
    std::vector<uint32_t>  free_node_ids_;
    std::vector<uint32_t>  tier3_free_slots_;
    uint64_t               tier_used_[3] = {0ull, 0ull, 0ull};  // [0]=VRAM, [1]=DDR5, [2]=NVMe
    uint64_t               clock_tick_   = 0ull;
    uint64_t               next_ckpt_id_ = 1ull;
};

}  // namespace v05
}  // namespace gx
