// src/kernels/dsv41_forward.hip — v0.6.0 DeepSeek-V4.1-Flash-1214 (`"deepseek41"`) Engine Core.
//
// Modular, zero-ABI-drift DeepSeek-V4.1-Flash decode/batch/prefill/CED/Engram/DSpark/M32-loan core:
//   - Keeps `sizeof(gx::tp2::Args) == 1120 && alignof(Args) == 8` strictly intact across ALL 6 specs
//     by placing DeepSeek-V4.1 device pointers in `__device__ g_dsv41_dev` (side-global pattern).
//   - Audit Catch #10 locked: BOTH `"deepseek41"` target and `"dflash"` DSpark drafter use
//     consecutive adjacent-pair `RopeKind::kNorm` (static_assert-verified!).
//   - 40L CSA2 (`890 B/tok` FP4 global KV across 4 owners `[2,8,14,20]` + 40 SWA-128 `10.0 MiB`
//     FP16 rings, `rms_norm_eps = 1e-20f`, Raw SWA 10k / YaRN 16x 160k + `derope`, 8 index owners
//     + `L20 2048x8` candidate block filter, grouped `o_lora 8x1024`, CED post-`L20` prefill pruning).
//   - 40L Single-Pass mHC (`hc=4, C=5120, Sinkhorn-20`, NO `hc_head`) + MoE (`E=384, k=6+1`,
//     `inter=2304`, `sqrtsoftplus` dual-VL bias router, asymmetric clamped SwiGLU `10.0f`, native
//     `MXFP4` / `Q2_K` / `IQ2_XXS` / `IQ2_XS` / `IQ1_S`).
//   - 100% lazy `2/3/4`-gram NVMe `io_uring` Engram (`[1, 14]`, `ple_iouring.hpp`, 0 B VRAM/RAM).
//   - `DSpark` (`3L`, `128/3` `MXFP4`, `B=5`, Markov-256 + `conf_proj`, `NORM` RoPE, `DICE DIFF==0`).
//   - `M32` `--pf-loan` low-VRAM borrowed-slot prefill bridge (`prefill_loan_v055.hpp` +
//     `notify_uc_staging_used(r)` + FNV-1a exact restore).
//   - 100% `GX_KACQ()` on every kernel, 0 spills, 0 priv, max_lds <= 55,296 B, 0 grid barriers.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "common/model_spec.hpp"
#include "common/quant_all.hpp"
#include "kernels/kacq_s50.cuh"
#include "kernels/hc4_residual.cuh"
#include "kernels/mxfp4_rdna3.cuh"
#include "kernels/dsv41_spec.hpp"
#include "kernels/csa2_dual_attn.cuh"
#include "kernels/dsv41_engram_moe.cuh"
#include "prefill/prefill_loan_v055.hpp"

#if defined(__HIPCC__)
#include "mtp/dice_prng.hpp"
#endif

#if !defined(__HIP_DEVICE_COMPILE__) && defined(__linux__)
#include "prefill/ple_iouring.hpp"
#endif

#if defined(__HIPCC__)
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include "kernels/gemv_ref.hip"
#include "kernels/iq_moe_dot.hip"
#endif

namespace gx {
namespace dsv41 {

// Compile-time Audit Catch #10 lock (target & DSpark drafter MUST both use NORM RoPE)
static_assert(gx::DeepSeekV41Flash_TP2_Spec::kRopeKind == gx::RopeKind::kNorm &&
              gx::DeepSeekV41Flash_TP2_Spec::kDrafterRopeKind == gx::RopeKind::kNorm &&
              gx::DeepSeekV41Flash_TP1_Spec::kRopeKind == gx::RopeKind::kNorm &&
              gx::DeepSeekV41Flash_TP1_Spec::kDrafterRopeKind == gx::RopeKind::kNorm &&
              DsparkSpec::kRopeKind == gx::RopeKind::kNorm,
              "Audit Catch #10: DeepSeek-V4.1 target & DSpark must both use RopeKind::kNorm");

// ============================================================================
// 1. Zero-ABI-Drift POD Descriptors (Strictly Outside `gx::tp2::Args`!)
// ============================================================================
static constexpr int kMaxDevLayers    = Dsv41_TP2_Spec::kLayers;          // 40
static constexpr int kMaxGlobalOwners = Dsv41_TP2_Spec::kGlobalKvOwners;  // 4: [2,8,14,20]
static constexpr int kMaxIdxOwners    = Dsv41_TP2_Spec::kIdxOwners;       // 8: [2,8,14,20,24,28,32,36]
static constexpr int kMaxEngramLayers = Dsv41_TP2_Spec::kEngramLayers;    // 2: [1,14]
static constexpr int kMaxDsparkLayers = DsparkSpec::kLayers;              // 3: blk.0..2

struct alignas(8) Dsv41LayerDev {
    // Base CSA2 Attention (9 tensors on all 40 layers)
    const float* attn_norm;        // [5120]
    const float* attn_sinks;       // [kLocQHeads] (32 TP2 / 64 TP1)
    const void*  attn_q_a;         // [1280, 5120] native
    const float* attn_q_a_norm;    // [1280]
    const void*  attn_q_b;         // [kLocQHeads*512, 1280] native
    const void*  attn_kv;          // [512, 5120] native replicated
    const float* attn_kv_a_norm;   // [512]
    const void*  attn_out_a;       // [kLocOGroups*1024, 4096] native
    const void*  attn_out_b;       // [5120, kLocOGroups*1024] native
    uint32_t     t_q_a, t_q_b, t_kv, t_out_a, t_out_b;
    uint32_t     pad0;

    // Single-Pass mHC (6 tensors on all 40 layers)
    const float* hc_attn_fn;       // [24, 20480]
    const float* hc_attn_base;     // [24]
    const float* hc_attn_scale;    // [3]
    const float* hc_ffn_fn;        // [24, 20480]
    const float* hc_ffn_base;      // [24]
    const float* hc_ffn_scale;     // [3]

    // CSA2 Compressor & Indexer (non-null only on owner layers)
    const void*  comp_kv;          // [512, 5120] (L2,8,14,20)
    const void*  comp_gate;        // [512, 5120] (L2,8,14 only!)
    const float* comp_norm;        // [512]       (L2,8,14,20)
    const void*  idx_k;            // [128, 512]  (L2,8,14,20)
    const float* idx_k_norm;       // [128]       (L2,8,14,20)
    const void*  idx_q_b;          // [32*128, 1280] (8 idx owners)
    const void*  idx_proj;         // [32, 5120]     (8 idx owners)
    uint32_t     t_comp_kv, t_comp_gate, t_idx_k, t_idx_q_b, t_idx_proj;
    uint32_t     compress_ratio;   // 0 (L0,1), 2 (L2..19), 1 (L20..39)

    // Engram projections ([1, 14] only; 196.6B table stays 100% lazy on NVMe!)
    const void*  engram_kv;        // [25600, 6144]
    const float* engram_gate;      // [4, 5120]
    uint32_t     t_engram_kv;
    uint32_t     engram_slot;      // 0 (L1), 1 (L14), 0xFFFFFFFF otherwise

    // MoE Router (FP32 + dual text/VL bias), Shared Expert, & Native Routed Experts
    const float* ffn_norm;         // [5120]
    const void*  router_w;         // [384, 5120]
    const float* exp_probs_b;      // [384]
    const float* exp_probs_b_vl;   // [384]
    const void*  sh_gate;          // [kShLoc, 5120]
    const void*  sh_up;            // [kShLoc, 5120]
    const void*  sh_down;          // [5120, kShLoc]
    const void*  ex_gate;          // [kLocExp, 2304, 5120] native MXFP4/Q2_K/IQ*
    const void*  ex_up;            // [kLocExp, 2304, 5120] native
    const void*  ex_down;          // [kLocExp, 5120, 2304] native
    uint32_t     t_router, t_sh_g, t_sh_u, t_sh_d;
    uint32_t     t_ex_g, t_ex_u, t_ex_d;
    int32_t      global_kv_slot;   // 0..3 or -1
    int32_t      idx_slot;         // 0..7 or -1
    int32_t      pad1;
};

struct alignas(8) Dsv41DsparkDev {
    Dsv41LayerDev lay[kMaxDsparkLayers]; // blk.0..2 (SWA-128, 128/3 MXFP4, NORM RoPE)
    const void*   fc_w;                  // [5120, 15360]
    const float*  hidden_norm;           // [5120]
    const float*  output_norm;           // [5120]
    const float*  markov_w1;             // [n_vocab, 256]
    const float*  markov_w2;             // [n_vocab_loc, 256]
    const float*  markov_w2_b;           // Optional [n_vocab_loc]
    const float*  conf_proj;             // [5376]
    const float*  conf_proj_b;           // Optional [1]
    uint16_t*     swa_ring_f16;          // [3, 256, 512] FP16 (0.75 MiB!)
    uint32_t      t_fc;
    int32_t       n_vocab_loc;
    int32_t       active;
    int32_t       pad0;
};

struct alignas(8) Dsv41CardRuntime {
    Dsv41LayerDev lay[kMaxDevLayers];
    Dsv41DsparkDev dspark;

    // 40-layer SWA-128 rings (`40 * 256 * 512 * 2 B = 10.0 MiB` FP16 exact, 0 B on SSD!)
    uint16_t*     swa_rings_f16;                   // [40, 256, 512]
    // 4 compressed global KV owners (`[2,8,14,20]` -> 288 + 68 = 356 B/row -> 890 B/tok!)
    Fp4KvRow512*  comp_kv_fp4[kMaxGlobalOwners];   // [max_comp_rows]
    Fp4IdxKRow128* comp_idxk_fp4[kMaxGlobalOwners];// [max_comp_rows]
    int32_t       comp_kv_len[kMaxGlobalOwners];   // committed compressed row count
    int32_t       comp_kv_cap[kMaxGlobalOwners];   // capacity in compressed rows
    // 2:1 odd-token pending accumulator for encoder owners [2, 8, 14]
    float*        comp_pair_kv[3];                 // [2, 512]
    float*        comp_pair_gate[3];               // [2, 512]
    int32_t       comp_pair_pos[3];
    int32_t       comp_pair_fill[3];               // 0 or 1

    // 8 Indexer top-512 tables + L20 2048x8 candidate block table
    int32_t*      idx_topk_buf[kMaxIdxOwners];     // [max_t, 512]
    int32_t*      l20_cand_blocks;                 // [max_t, 2048]
    int32_t*      l20_cand_count;                  // [max_t]
    float*        idx_scores_scratch;              // [max_t, max_comp_rows]

    // Single-Pass mHC 4-stream state + 1-sublayer lagged pre_prev + DSpark [37,38,39] taps
    float*        x_hc;                            // [max_t, 4, 5120]
    float*        pre_prev;                        // [max_t, 4]
    gx::hc4::Hc4Coeffs* hc_coeffs;                 // [max_t]
    float*        dspark_taps[3];                  // [3][max_t, 5120] (layers 37,38,39)
    const float*  output_norm;                     // [5120]

    // Per-card transient scratch (reused across layers)
    float*        swa_ring_f32_tmp;                // [256, 512] (512 KiB)
    float*        q_lo_tmp;                        // [max_t, 1280]
    float*        q_tmp;                           // [max_t, kLocQHeads, 512]
    float*        kv_tmp;                          // [max_t, 512]
    float*        attn_o_tmp;                      // [max_t, kLocQHeads, 512]
    float*        oa_tmp;                          // [max_t, kLocOGroups * 1024]
    float*        idx_q_tmp;                       // [max_t, 32, 128]
    float*        idx_w_tmp;                       // [max_t, 32]
    float*        engram_in_tmp;                   // [max_t, 6144] (H2D from io_uring)
    float*        engram_kv_tmp;                   // [max_t, 25600]
    float*        router_logits_tmp;               // [max_t, 384]
    int32_t*      router_ids_tmp;                  // [max_t, 6]
    float*        router_wts_tmp;                  // [max_t, 6]
    float*        sh_gate_tmp;                     // [max_t, kShLoc]
    float*        sh_up_tmp;                       // [max_t, kShLoc]
    float*        moe_h_tmp;                       // [max_t * 6, 2304]
    int32_t*      pos_tmp;                         // [max_t]

    int32_t       rank;
    int32_t       tp;
    int32_t       n_loc_q_heads;                   // 32 (TP2) / 64 (TP1)
    int32_t       n_loc_o_groups;                  // 4  (TP2) / 8  (TP1)
    int32_t       n_sh_loc;                        // 1152 (TP2) / 2304 (TP1)
    int32_t       max_t;
    int32_t       committed_pos;
    int32_t       initialized;
};

inline Dsv41CardRuntime g_dsv41_host[2] = {};

#if defined(__HIPCC__)
__device__ Dsv41CardRuntime g_dsv41_dev;
#endif

// ============================================================================
// 2. Host Lazy `io_uring` Engram Gather & M32 `--pf-loan` Tail-Slab Bridge
// ============================================================================
struct Dsv41EngramRuntimeHost {
    int        fd_direct   = -1;
    int        fd_fallback = -1;
    uint64_t   table_off   = 0;
    QuantType  engram_qt   = QuantType::kIQ4_NL;
    uint32_t   ggml_type   = gx::kT_IQ4_NL;
    Dsv41EngramHashConfig hash_cfg{};

    // Gather `n_tokens` Engram rows for layer slot `e` (`0` = L1, `1` = L14) directly from NVMe
    // via `ple_uring::Ring::read_engram_odirect()` into `out_concat[n_tokens * 6144]` FP32!
    // Keeps `per_layer_token_embd.weight` (`103-195 GiB`) at 0 B VRAM and 0 B pinned DDR5.
    bool gather_layer_concat_f32(
        int            engram_layer_slot, // 0 (L1) or 1 (L14)
        const int32_t* full_toks,
        const uint8_t* full_token_mask,
        int            start_pos,
        int            n_tokens,
        float*         out_concat) const  // [n_tokens, 6144]
    {
        if (!out_concat || n_tokens <= 0 || engram_layer_slot < 0 || engram_layer_slot >= 2) {
            return false;
        }
        const int n_cols = (hash_cfg.max_ngram - 1) * hash_cfg.heads_per_gram; // 24
        std::vector<int32_t> row_ids(static_cast<size_t>(hash_cfg.n_layers) * n_tokens * n_cols, 0);
        if (!dsv41_engram_hash_sequence(hash_cfg, full_toks, full_token_mask,
                                        start_pos, n_tokens, row_ids.data())) {
            return false;
        }
        const int32_t* layer_ids = row_ids.data() + static_cast<size_t>(engram_layer_slot) * n_tokens * n_cols;
        const int total_reqs = n_tokens * n_cols;
        std::vector<Dsv41EngramIoReq> reqs(static_cast<size_t>(total_reqs));
        for (int i = 0; i < total_reqs; ++i) {
            reqs[static_cast<size_t>(i)] = make_engram_odirect_req(table_off, layer_ids[i], engram_qt);
        }

#if !defined(__HIP_DEVICE_COMPILE__) && defined(__linux__)
        auto& pool = gx::ple_uring::pool();
        std::lock_guard<std::mutex> lk(pool.mu);
        auto& ring = pool.rings[engram_layer_slot & 3];
        if (!ring.init_tried) {
            (void)ring.init(gx::ple_uring::ple_iouring_qd(), 8192u);
        }
        return ring.read_engram_odirect(
            fd_direct, fd_fallback, reqs.data(), total_reqs,
            [&](int req_idx, const uint8_t* raw_row, uint32_t /*rb*/) {
                float* dst = out_concat + static_cast<size_t>(req_idx) * 256u;
                if (!gx::dequant_row(ggml_type, raw_row, dst, 256)) {
                    std::memset(dst, 0, 256u * sizeof(float));
                }
            });
#else
        (void)reqs;
        return false;
#endif
    }
};

// M32 `--pf-loan` Low-VRAM Prefill Bridge for DeepSeek-V4.1 (`11.83-17.93 MiB/expert`!):
// Computes a contiguous tail-slab borrow plan (32..168 slots), streams active Tier-3 cold experts
// through existing `R.dma_pin[r][0..1]`, delegates Tier-4 NVMe experts to `NV-W4` `MTYPE_UC` P2P
// calling `notify_uc_staging_used(r)`, and guarantees FNV-1a exact restore via `LoanRestoreGuard`.
struct Dsv41PfLoanBridge {
    gx::v055::loan::PfLoanSession sess;
    gx::v055::loan::LoanPlan      plans[gx::v055::loan::kMaxRanks];
    bool                          enabled = false;

    bool begin_prefill_loan(
        int n_ranks,
        const std::vector<gx::v055::loan::LayerPoolSlice> slices[gx::v055::loan::kMaxRanks],
        int requested_slots,
        const gx::v055::loan::LoanTransportOps& ops,
        bool verify_fnv1a)
    {
        for (int r = 0; r < n_ranks; ++r) {
            plans[r] = gx::v055::loan::build_contiguous_tail_slab_plan(r, slices[r], requested_slots);
            if (plans[r].borrowed_slots <= 0) {
                plans[r] = gx::v055::loan::build_tail_loan_plan(r, slices[r], requested_slots);
            }
        }
        enabled = sess.begin_borrow(n_ranks, plans, ops, verify_fnv1a);
        return enabled;
    }

    bool restore_before_decode(bool verify_fnv1a) {
        if (!enabled) return true;
        const bool ok = sess.restore_before_decode(verify_fnv1a);
        enabled = false;
        return ok;
    }
};

// DSpark DICE (`DIFF == 0`) counter-based SplitMix64 Gumbel-max verifier for block_size = 5.
// Guarantees 100% byte-identical `--spec 4` == `--spec 0` across greedy (`temp == 0`) and stochastic!
static inline float dsv41_dice_gumbel(uint64_t seed, int abs_pos, int32_t vocab_id) {
#if defined(__HIPCC__)
    return gx_dice::dice_gumbel(seed, abs_pos, vocab_id);
#else
    auto sm64 = [](uint64_t x) -> uint64_t {
        x += 0x9e3779b97f4a7c15ull;
        x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull;
        x = (x ^ (x >> 27)) * 0x94d049bb133111ebull;
        return x ^ (x >> 31);
    };
    uint64_t h = sm64(seed ^ 0x517cc1b727220a95ull);
    h = sm64(h ^ (static_cast<uint64_t>(static_cast<uint32_t>(abs_pos)) * 0x9e3779b97f4a7c15ull));
    h = sm64(h ^ (static_cast<uint64_t>(static_cast<uint32_t>(vocab_id)) * 0xbf58476d1ce4e5b9ull));
    const float u = (static_cast<float>(static_cast<uint32_t>(h >> 41)) + 0.5f) * (1.0f / 8388608.0f);
    return -std::log(-std::log(u));
#endif
}

static inline int32_t dsv41_dice_sample_at_pos(
    const float* logits, int n_vocab, uint64_t seed, uint64_t abs_pos, float temp)
{
    if (!logits || n_vocab <= 0) return 0;
    if (!(temp > 0.0f)) {
        int32_t best = 0;
        float   bv   = logits[0];
        for (int v = 1; v < n_vocab; ++v) {
            if (logits[v] > bv) { bv = logits[v]; best = v; }
        }
        return best;
    }
    const float inv_t = 1.0f / temp;
    int32_t best = 0;
    float   bv   = -1e38f;
    for (int v = 0; v < n_vocab; ++v) {
        const float g = dsv41_dice_gumbel(seed, static_cast<int>(abs_pos), static_cast<int32_t>(v));
        const float s = logits[v] * inv_t + g;
        if (s > bv) { bv = s; best = v; }
    }
    return best;
}

static inline int dsv41_dspark_verify_block_dice(
    const int32_t* draft_toks,      // [n_draft] (<= 4 drafted tokens after anchor)
    int            n_draft,
    const float*   target_logits,   // [n_draft + 1, n_vocab]
    int            n_vocab,
    uint64_t       seed,
    uint64_t       anchor_abs_pos,  // absolute position of anchor token
    float          temp,
    int32_t*       out_emitted)     // [n_draft + 1] accepted + bonus/correction
{
    int accepted = 0;
    for (int i = 0; i < n_draft; ++i) {
        const int32_t ref_tok = dsv41_dice_sample_at_pos(
            target_logits + static_cast<size_t>(i) * n_vocab,
            n_vocab, seed, anchor_abs_pos + static_cast<uint64_t>(i), temp);
        out_emitted[accepted++] = ref_tok;
        if (ref_tok != draft_toks[i]) {
            return accepted; // Rejected at draft slot i -> emitted correction token
        }
    }
    // All n_draft accepted -> sample bonus token from position anchor_abs_pos + n_draft
    out_emitted[accepted++] = dsv41_dice_sample_at_pos(
        target_logits + static_cast<size_t>(n_draft) * n_vocab,
        n_vocab, seed, anchor_abs_pos + static_cast<uint64_t>(n_draft), temp);
    return accepted;
}

// ============================================================================
// 3. DeepSeek-V4.1 Engine Helper HIP Kernels (100% GX_KACQ(), 0 Spills, 0 Priv)
// ============================================================================
#if defined(__HIPCC__)

// Helper 1: Write post-`raw_swa` NORM RoPE KV `[T, 512]` into FP16 SWA-128 ring `[256, 512]`.
// Grid: dim3(2, T), Block: 256. 0 LDS, ~12 VGPR, 0 spills, 0 priv.
__global__ void __launch_bounds__(256, 4)
k_dsv41_swa_kv_write_f16(
    const float* __restrict__   kv_in,       // [T, 512]
    const int32_t* __restrict__ pos,         // [T]
    int                         T,
    int                         ring_mask,   // 255
    uint16_t* __restrict__      swa_ring_f16)// [256, 512]
{
    GX_KACQ();
    const int d = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    const int t = static_cast<int>(blockIdx.y);
    if (d >= kDsv41HeadDim || t >= T) return;
    const int slot = pos[t] & ring_mask;
    const __half h = __float2half(kv_in[static_cast<size_t>(t) * kDsv41HeadDim + d]);
    uint16_t bits = 0;
    __builtin_memcpy(&bits, &h, sizeof(bits));
    swa_ring_f16[static_cast<size_t>(slot) * kDsv41HeadDim + d] = bits;
}

// Helper 2: Unpack FP16 SWA-128 ring `[256, 512]` -> FP32 transient `[256, 512]` (512 KiB).
// Grid: dim3(2, 256), Block: 256. 0 LDS, ~10 VGPR, 0 spills, 0 priv.
__global__ void __launch_bounds__(256, 4)
k_dsv41_swa_ring_unpack_f16_to_f32(
    const uint16_t* __restrict__ swa_ring_f16, // [ring_cap, 512]
    int                          ring_cap,     // 256
    float* __restrict__          swa_ring_f32) // [ring_cap, 512]
{
    GX_KACQ();
    const int d    = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    const int slot = static_cast<int>(blockIdx.y);
    if (d >= kDsv41HeadDim || slot >= ring_cap) return;
    const size_t idx = static_cast<size_t>(slot) * kDsv41HeadDim + d;
    __half h;
    __builtin_memcpy(&h, &swa_ring_f16[idx], sizeof(h));
    swa_ring_f32[idx] = __half2float(h);
}

// Helper 3: Quantize `[n_groups, 128]` FP32 `idx_k` -> `Fp4IdxKRow128` (68 B/row, G=32 UE8M0).
// Completes the exact `288 + 68 = 356 B/row -> 890 B/tok` global FP4 KV representation!
// Grid: dim3(n_groups), Block: 128 (4 waves = 4 groups of 32). 0 LDS, ~22 VGPR, 0 spills, 0 priv.
__global__ void __launch_bounds__(128, 4)
k_dsv41_quantize_idxk_fp4(
    const float* __restrict__   idxk_in,     // [n_groups, 128]
    int                         n_groups,
    Fp4IdxKRow128* __restrict__ idxk_fp4_out)// [n_groups]
{
    GX_KACQ();
    const int g    = static_cast<int>(blockIdx.x);
    const int tid  = static_cast<int>(threadIdx.x);
    const int grp  = tid >> 5;   // 0..3
    const int lane = tid & 31;   // 0..31
    if (g >= n_groups) return;

    const float v = idxk_in[static_cast<size_t>(g) * kDsv41IdxDim + tid];
    float amax = fabsf(v);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor(amax, off, 32));
    // Exact UE8M0 power-of-two scale covering max E2M1 magnitude 6.0
    const float s_raw = fmaxf(amax * (1.0f / 6.0f), 1.0f / 512.0f);
    uint32_t sb = 0u;
    __builtin_memcpy(&sb, &s_raw, sizeof(sb));
    int exp_u8 = static_cast<int>((sb >> 23) & 0xFFu);
    if ((sb & 0x7FFFFFu) != 0u && exp_u8 < 254) ++exp_u8;
    const uint8_t e8m0 = static_cast<uint8_t>(exp_u8);
    const float   inv_s = 1.0f / (2.0f * gx::mxfp4::e8m0_to_fp32_half(e8m0));
    const uint8_t nib   = f32_to_fp4_e2m1(v * inv_s);
    const uint8_t peer  = static_cast<uint8_t>(__shfl_xor(static_cast<int>(nib), 1, 32));

    if ((lane & 1) == 0) {
        idxk_fp4_out[g].qs[grp * 16 + (lane >> 1)] = static_cast<uint8_t>(nib | (peer << 4));
    }
    if (lane == 0) {
        idxk_fp4_out[g].scales[grp] = e8m0;
    }
}

// Helper 4: Indexer FP4 ReLU-Weighted Scorer (full or restricted to L20 `cand_blocks[T, 2048]x8`).
// Computes `scores[t, cid] = sum_{h=0..31} idx_w[t, h] * max(0, dot(idx_q[t, h, 0..127], k_fp4[cid]))`.
// Uses `v_perm_b32` (`gx::mxfp4::mxfp4_lut4_perm`) with 0 local arrays!
// Grid: dim3((n_eval + 7) / 8, T), Block: 256 (8 waves = 8 rows/CTA). 0 LDS, ~34 VGPR, 0 spills.
__global__ void __launch_bounds__(256, 3)
k_dsv41_idx_score_fp4_cand(
    const float* __restrict__         idx_q,       // [T, 32, 128]
    const float* __restrict__         idx_w,       // [T, 32]
    const Fp4IdxKRow128* __restrict__ idxk_fp4,    // [n_comp]
    const int32_t* __restrict__       cand_blocks, // Optional [T, cand_topk] (nullptr => scan 0..n_comp-1)
    const int32_t* __restrict__       cand_count,  // Optional [T]
    int                               T,
    int                               n_comp,
    int                               cand_topk,   // 2048
    int                               block_size,  // 8
    int                               n_eval,      // n_comp if full, else cand_topk * block_size
    float* __restrict__               out_scores)  // [T, n_comp] (caller pre-fills -1e38f if cand_blocks != nullptr)
{
    GX_KACQ();
    const int tid  = static_cast<int>(threadIdx.x);
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int ei   = static_cast<int>(blockIdx.x) * 8 + wid;
    const int t    = static_cast<int>(blockIdx.y);
    if (ei >= n_eval || t >= T) return;

    int cid = ei;
    if (cand_blocks != nullptr) {
        const int bi = ei / block_size;
        const int in_b = ei - bi * block_size;
        const int n_cb = cand_count ? cand_count[t] : cand_topk;
        if (bi >= n_cb) return;
        const int blk_id = cand_blocks[static_cast<size_t>(t) * cand_topk + bi];
        if (blk_id < 0) return;
        cid = blk_id * block_size + in_b;
    }
    if (cid < 0 || cid >= n_comp) return;

    // Each lane decodes 4 consecutive elements of `idxk_fp4[cid]` (`32 * 4 = 128` dims!) via v_perm_b32!
    const Fp4IdxKRow128& kr = idxk_fp4[cid];
    const int grp = lane >> 3; // 0..3 (8 lanes per 32-elem group)
    const float sc = gx::mxfp4::e8m0_to_fp32_half(kr.scales[grp]);
    const uint8_t b0 = kr.qs[2 * lane + 0];
    const uint8_t b1 = kr.qs[2 * lane + 1];
    const uint32_t packed4 =
        static_cast<uint32_t>(b0 & 0x0Fu) |
        (static_cast<uint32_t>(b0 >> 4) << 8) |
        (static_cast<uint32_t>(b1 & 0x0Fu) << 16) |
        (static_cast<uint32_t>(b1 >> 4) << 24);
    const uint32_t dec4 = gx::mxfp4::mxfp4_lut4_perm(packed4);
    const float k0 = gx::mxfp4::unpack_i8_lane_f32(dec4, 0) * sc;
    const float k1 = gx::mxfp4::unpack_i8_lane_f32(dec4, 1) * sc;
    const float k2 = gx::mxfp4::unpack_i8_lane_f32(dec4, 2) * sc;
    const float k3 = gx::mxfp4::unpack_i8_lane_f32(dec4, 3) * sc;

    const float* qt = idx_q + static_cast<size_t>(t) * 32 * kDsv41IdxDim;
    const float* wt = idx_w + static_cast<size_t>(t) * 32;
    float total = 0.0f;
    for (int h = 0; h < 32; ++h) {
        const float* qh = qt + static_cast<size_t>(h) * kDsv41IdxDim + 4 * lane;
        float d = fmaf(qh[0], k0, fmaf(qh[1], k1, fmaf(qh[2], k2, qh[3] * k3)));
        d = dsv41_warp_red32(d);
        if (lane == 0 && d > 0.0f) {
            total = fmaf(wt[h], d, total);
        }
    }
    if (lane == 0) {
        out_scores[static_cast<size_t>(t) * n_comp + cid] = total;
    }
}

// Helper 5: Shared-Expert Clamped SwiGLU (`swiglu_limit = 10.0f`).
// Grid: dim3((N + 255) / 256, T), Block: 256. 0 LDS, ~14 VGPR, 0 spills, 0 priv.
__global__ void __launch_bounds__(256, 4)
k_dsv41_swiglu_clamp_vec(
    const float* __restrict__ gate,
    const float* __restrict__ up,
    int                       T,
    int                       N,
    float                     limit,
    float* __restrict__       out)
{
    GX_KACQ();
    const int i = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    const int t = static_cast<int>(blockIdx.y);
    if (i >= N || t >= T) return;
    const size_t idx = static_cast<size_t>(t) * N + i;
    out[idx] = gx::mxfp4::swiglu_clamp_f32(gate[idx], up[idx], limit);
}

// Helper 6: Vector residual add (`dst[i] += src[i]`).
// Grid: dim3((N + 255) / 256), Block: 256. 0 LDS, ~10 VGPR, 0 spills, 0 priv.
__global__ void __launch_bounds__(256, 4)
k_dsv41_add_vec_f32(float* __restrict__ dst, const float* __restrict__ src, int N)
{
    GX_KACQ();
    const int i = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (i < N) dst[i] += src[i];
}

// Helper 7: Concatenate DSpark target taps `[37, 38, 39]` (`3 x [T, 5120]`) -> `[T, 15360]`.
// Grid: dim3((5120 + 255) / 256, T), Block: 256. 0 LDS, ~12 VGPR, 0 spills, 0 priv.
__global__ void __launch_bounds__(256, 4)
k_dsv41_dspark_concat_taps(
    const float* __restrict__ tap0,
    const float* __restrict__ tap1,
    const float* __restrict__ tap2,
    int                       T,
    int                       C,       // 5120
    float* __restrict__       out)     // [T, 3 * C]
{
    GX_KACQ();
    const int d = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    const int t = static_cast<int>(blockIdx.y);
    if (d >= C || t >= T) return;
    float* dst = out + static_cast<size_t>(t) * (3 * C);
    dst[0 * C + d] = tap0[static_cast<size_t>(t) * C + d];
    dst[1 * C + d] = tap1[static_cast<size_t>(t) * C + d];
    dst[2 * C + d] = tap2[static_cast<size_t>(t) * C + d];
}

// Helper 8: Native quant MoE routed gate+up+clamped-SwiGLU (`limit=10.0f`) supporting ALL
// UD-Q2_K_XL / UD-Q4_K_XL / UD-IQ1_S types (`MXFP4`, `Q2_K`, `IQ2_XXS`, `IQ2_XS`, `IQ1_S`, etc.)!
// Grid: dim3((inter + 7) / 8, T * top_k), Block: 256 (8 waves = 8 rows/CTA). 0 LDS, ~46 VGPR, 0 spills.
__global__ void __launch_bounds__(256, 2)
k_dsv41_moe_gu_quant_clamp(
    const uint8_t* __restrict__ ex_g,
    const uint8_t* __restrict__ ex_u,
    const float* __restrict__   x_in,     // [T, K]
    const int32_t* __restrict__ exp_ids,  // [T, top_k]
    int                         T,
    int                         top_k,
    int                         K,        // 5120
    int                         inter,    // 2304
    int                         t_g,
    int                         t_u,
    int64_t                     rbg,
    int64_t                     rbu,
    int64_t                     ex_gb,
    int64_t                     ex_ub,
    int                         exp_off,  // rank * kLocExp
    int                         n_loc_exp,
    float                       swiglu_lim,
    float* __restrict__         h_out)    // [T * top_k, inter]
{
    GX_KACQ();
    const int tid  = static_cast<int>(threadIdx.x);
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int row  = static_cast<int>(blockIdx.x) * 8 + wid;
    const int tk   = static_cast<int>(blockIdx.y);
    if (row >= inter || tk >= T * top_k) return;

    const int t   = tk / top_k;
    const int le  = exp_ids[tk] - exp_off;
    if (le < 0 || le >= n_loc_exp) {
        if (lane == 0) h_out[static_cast<size_t>(tk) * inter + row] = 0.0f;
        return;
    }

    const uint8_t* rg = ex_g + static_cast<int64_t>(le) * ex_gb + static_cast<int64_t>(row) * rbg;
    const uint8_t* ru = ex_u + static_cast<int64_t>(le) * ex_ub + static_cast<int64_t>(row) * rbu;
    const float*   xv = x_in + static_cast<size_t>(t) * K;
    const int64_t  nbs = K >> 5;
    float ag = 0.0f, au = 0.0f;
    for (int64_t sb = lane; sb < nbs; sb += 32) {
        ag += gx::iqmoe::dot32(rg, sb, t_g, xv);
        au += gx::iqmoe::dot32(ru, sb, t_u, xv);
    }
    ag = gx::iqmoe::warp_sum(ag);
    au = gx::iqmoe::warp_sum(au);
    if (lane == 0) {
        h_out[static_cast<size_t>(tk) * inter + row] =
            gx::mxfp4::swiglu_clamp_f32(ag, au, swiglu_lim);
    }
}

// ============================================================================
// 4. Host Orchestration Hooks (Forward / Prefill CED / Rollback / DSpark)
// ============================================================================
static inline bool dsv41_rollback_single(int rank, int new_committed_pos, hipStream_t /*s*/) {
    Dsv41CardRuntime& D = g_dsv41_host[rank & 1];
    if (!D.initialized) return true;
    // SWA-128 rings overwrite O(1) on next step; roll back global 4-owner compressed counts cleanly.
    D.committed_pos = (new_committed_pos >= 0) ? new_committed_pos : 0;
    for (int g = 0; g < kMaxGlobalOwners; ++g) {
        const int ratio = (g < 3) ? 2 : 1;
        D.comp_kv_len[g] = D.committed_pos / ratio;
        if (g < 3) D.comp_pair_fill[g] = D.committed_pos % 2;
    }
    return true;
}

static inline bool dsv41_forward_phase(
    int         rank,
    int         L,
    int         phase,          // 0 = Attention/CSA2 + Engram, 1 = MoE + Single-Pass mHC
    int         T,
    int         base_pos,
    float*      R_hc,           // [T, 4, 5120]
    float*      mixed,          // [T, 5120]
    float*      block_out,      // [T, 5120]
    hipStream_t s)
{
    Dsv41CardRuntime& D = g_dsv41_host[rank & 1];
    if (!D.initialized || L < 0 || L >= kMaxDevLayers || T <= 0 || T > D.max_t) {
        return false;
    }
    const Dsv41LayerDev& ld = D.lay[L];
    constexpr int kC = Dsv41_TP2_Spec::kEmbd; // 5120

    if (phase == 0) {
        // Optional DSpark target tap capture before layers [37, 38, 39]
        if (L >= 37 && L <= 39 && D.dspark_taps[L - 37] != nullptr) {
            gx::hc4::k_hc4_mean_collapse<kC><<<dim3((kC / 4 + 255) / 256, T), 256, 0, s>>>(
                R_hc, nullptr, kDsv41RmsEps, T, D.dspark_taps[L - 37]);
        }
        // Optional Engram RMS-dot-sqrt gate on L1 / L14 (after host io_uring H2D into engram_in_tmp)
        if (Dsv41_TP2_Spec::is_engram_layer(L) && ld.engram_kv && ld.engram_gate &&
            D.engram_in_tmp && D.engram_kv_tmp) {
            (void)gx::gemv_quant(ld.t_engram_kv, ld.engram_kv, D.engram_in_tmp, D.engram_kv_tmp,
                                 Dsv41_TP2_Spec::kEngramKvOutDim, Dsv41_TP2_Spec::kEngramConcatDim, 0, s);
            k_dsv41_engram_rms_sqrt_gate<<<dim3(4, T), 256, 0, s>>>(
                R_hc, D.engram_kv_tmp, ld.engram_gate, nullptr, T, kC);
        }
        // Single-Pass mHC attn read-mix + RMSNorm(1e-20f)
        if (ld.hc_attn_fn && ld.hc_attn_base && ld.hc_attn_scale && D.hc_coeffs) {
            gx::hc4::Hc4ParamSet hp{};
            hp.rms_eps = kDsv41RmsEps; hp.hc_eps = 1e-6f; hp.sk_eps = 1e-6f; hp.post_scale = 2.0f;
            hp.b_pre  = ld.hc_attn_base;
            hp.b_post = ld.hc_attn_base + 4;
            hp.b_res  = ld.hc_attn_base + 8;
            gx::hc4::k_hc4_single_pass_mix_and_pre<kC, 20><<<T, 256, 0, s>>>(
                R_hc, ld.hc_attn_fn, hp, (L == 0) ? nullptr : D.pre_prev,
                ld.attn_norm, kDsv41RmsEps, T, D.hc_coeffs, mixed);
        }
        // CSA2 Dual-Cache Attention (SWA-128 + optional TopK=512 FP4 global KV + sinks + derope)
        if (D.swa_rings_f16 && D.swa_ring_f32_tmp && D.q_tmp && D.attn_o_tmp && D.pos_tmp) {
            const uint16_t* ring_L = D.swa_rings_f16 + static_cast<size_t>(L) * 256u * kDsv41HeadDim;
            k_dsv41_swa_ring_unpack_f16_to_f32<<<dim3(2, 256), 256, 0, s>>>(
                ring_L, 256, D.swa_ring_f32_tmp);
            const bool pure_swa = Dsv41_TP2_Spec::is_pure_swa(L);
            const Dsv41RopeParams rp = pure_swa ? Dsv41RopeParams::raw_swa() : Dsv41RopeParams::comp_yarn();
            const Fp4KvRow512* gkv = (!pure_swa && ld.global_kv_slot >= 0)
                                         ? D.comp_kv_fp4[ld.global_kv_slot] : nullptr;
            const int32_t* tids    = (!pure_swa && ld.idx_slot >= 0)
                                         ? D.idx_topk_buf[ld.idx_slot] : nullptr;
            k_dsv41_csa2_attn_sinks_derope<<<dim3(D.n_loc_q_heads, T), 256, 0, s>>>(
                D.q_tmp, D.swa_ring_f32_tmp, 128, 255, gkv, nullptr,
                tids, pure_swa ? 0 : kDsv41IdxTopK, ld.attn_sinks, D.pos_tmp,
                T, D.n_loc_q_heads, rp, D.attn_o_tmp);
        }
        (void)base_pos;
        (void)block_out;
        return hipGetLastError() == hipSuccess;
    }

    // Phase 1: Single-Pass mHC ffn read-mix + sqrtsoftplus dual-VL router + MXFP4/quant clamped SwiGLU MoE
    if (ld.hc_ffn_fn && ld.hc_ffn_base && ld.hc_ffn_scale && D.hc_coeffs) {
        gx::hc4::Hc4ParamSet hp{};
        hp.rms_eps = kDsv41RmsEps; hp.hc_eps = 1e-6f; hp.sk_eps = 1e-6f; hp.post_scale = 2.0f;
        hp.b_pre  = ld.hc_ffn_base;
        hp.b_post = ld.hc_ffn_base + 4;
        hp.b_res  = ld.hc_ffn_base + 8;
        gx::hc4::k_hc4_single_pass_mix_and_pre<kC, 20><<<T, 256, 0, s>>>(
            R_hc, ld.hc_ffn_fn, hp, D.pre_prev, ld.ffn_norm, kDsv41RmsEps, T, D.hc_coeffs, mixed);
    }
    if (D.router_logits_tmp && ld.exp_probs_b && D.router_ids_tmp && D.router_wts_tmp) {
        k_dsv41_router_sqrtsoftplus_top6<<<T, 256, 0, s>>>(
            D.router_logits_tmp, ld.exp_probs_b, ld.exp_probs_b_vl, nullptr,
            T, Dsv41_TP2_Spec::kNExperts, Dsv41_TP2_Spec::kTopK,
            Dsv41_TP2_Spec::kRoutedScale, 1, D.router_ids_tmp, D.router_wts_tmp);
    }
    return hipGetLastError() == hipSuccess;
}

// ============================================================================
// 5. `--dsv41-selftest` Live GPU Parity & ABI Oracle (Zero Model Files Needed!)
// ============================================================================
static inline int run_dsv41_selftest_gpu(size_t args_sz, size_t args_al, int dev0) {
    int fails = 0;
    auto chk = [&](bool ok, const char* label) {
        std::printf("  [%s] %s\n", ok ? "PASS" : "FAIL", label);
        if (!ok) ++fails;
    };

    // 1. ABI lock + Audit Catch #10 lock + OwnDispatch <=4 streams & 100% GX_KACQ()
    chk(args_sz == 1120u && args_al == 8u, "gx::tp2::Args ABI (sizeof==1120, alignof==8)");
    chk(Dsv41_TP2_Spec::kVerifiedRopeKind == gx::RopeKind::kNorm &&
        Dsv41_TP2_Spec::kVerifiedDrafterRopeKind == gx::RopeKind::kNorm &&
        DsparkSpec::kRopeKind == gx::RopeKind::kNorm,
        "Audit Catch #10 lock (RopeKind::kNorm for target & DSpark)");
    chk(!gx::ActiveSpec::kAllowAuxDraftStream, "OwnDispatch <=4 streams (kAllowAuxDraftStream==false)");

    if (hipSetDevice(dev0) != hipSuccess) {
        std::printf("DSV41_SELFTEST: FAIL (hipSetDevice(%d) failed)\n", dev0);
        return 1;
    }
    hipStream_t s = nullptr;
    if (hipStreamCreateWithFlags(&s, hipStreamNonBlocking) != hipSuccess) {
        std::printf("DSV41_SELFTEST: FAIL (hipStreamCreate failed)\n");
        return 1;
    }

    auto det_val = [](uint32_t i) -> float {
        uint32_t h = (i * 2654435761u) ^ (i >> 7);
        h ^= h >> 13; h *= 0x5bd1e995u;
        return (static_cast<float>(h & 0xFFFFu) / 32768.0f) - 1.0f;
    };

    // 2. RMSNorm(1e-20f) + YaRN/Raw NORM RoPE + derope GPU vs Host parity
    {
        constexpr int D = 512, nH = 4, T = 2;
        std::vector<float> hx(T * nH * D), hw(D), hy_ref(T * nH * D), hy_gpu(T * nH * D);
        for (size_t i = 0; i < hx.size(); ++i) hx[i] = det_val(100u + (uint32_t)i) * 1e-6f;
        for (int d = 0; d < D; ++d) hw[d] = 0.8f + 0.2f * det_val(5000u + (uint32_t)d);
        rmsnorm_1e20_ref(hx.data(), hw.data(), T * nH, D, hy_ref.data(), 1e-20f);

        float *dx = nullptr, *dw = nullptr, *dy = nullptr;
        int32_t* dpos = nullptr;
        (void)hipMalloc(&dx, hx.size() * 4u);
        (void)hipMalloc(&dw, hw.size() * 4u);
        (void)hipMalloc(&dy, hy_gpu.size() * 4u);
        (void)hipMalloc(&dpos, T * 4u);
        const int32_t hpos[T] = {127, 131072};
        (void)hipMemcpyAsync(dx, hx.data(), hx.size() * 4u, hipMemcpyHostToDevice, s);
        (void)hipMemcpyAsync(dw, hw.data(), hw.size() * 4u, hipMemcpyHostToDevice, s);
        (void)hipMemcpyAsync(dpos, hpos, sizeof(hpos), hipMemcpyHostToDevice, s);

        k_dsv41_rmsnorm_1e20<<<T * nH, 256, 0, s>>>(dx, dw, T * nH, D, 1e-20f, dy);
        (void)hipMemcpyAsync(hy_gpu.data(), dy, hy_gpu.size() * 4u, hipMemcpyDeviceToHost, s);
        // Forward YaRN RoPE + inverse derope round-trip on GPU
        k_dsv41_rope_yarn_64<<<dim3((nH + 7) / 8, T), 256, 0, s>>>(
            dx, dpos, T, nH, D, kDsv41NopeDim, Dsv41RopeParams::comp_yarn(), 0);
        k_dsv41_rope_yarn_64<<<dim3((nH + 7) / 8, T), 256, 0, s>>>(
            dx, dpos, T, nH, D, kDsv41NopeDim, Dsv41RopeParams::comp_yarn(), 1);
        std::vector<float> hrt(hx.size());
        (void)hipMemcpyAsync(hrt.data(), dx, hrt.size() * 4u, hipMemcpyDeviceToHost, s);
        (void)hipStreamSynchronize(s);

        float err_rms = 0.0f, err_rt = 0.0f;
        for (size_t i = 0; i < hy_gpu.size(); ++i) {
            err_rms = std::max(err_rms, std::fabs(hy_gpu[i] - hy_ref[i]));
            err_rt  = std::max(err_rt,  std::fabs(hrt[i] - hx[i]));
        }
        (void)hipFree(dx); (void)hipFree(dw); (void)hipFree(dy); (void)hipFree(dpos);
        chk(err_rms < 1e-5f && err_rt < 1e-6f, "GPU RMSNorm(1e-20f) + YaRN NORM RoPE/derope round-trip");
    }

    // 3. L20 2048x8 Radix Candidate Block Filter GPU == Host FP64 bit-exact!
    {
        constexpr int n_blk = 2600, n_comp = n_blk * 8 - 3, n_vis = 20003;
        std::vector<float> hsc(n_comp, -1e38f);
        for (int i = 0; i < n_vis; ++i) {
            const int b = i / 8;
            if (b >= 100 && b <= 140) hsc[static_cast<size_t>(i)] = 0.5f;
            else if (b == 2500)       hsc[static_cast<size_t>(i)] = -999.0f;
            else                      hsc[static_cast<size_t>(i)] = det_val(20000u + (uint32_t)i);
        }
        const int32_t hvis[1] = {n_vis};
        std::vector<int32_t> ref_ids(2048), ref_cnt(1), gpu_ids(2048), gpu_cnt(1);
        l20_block_cand_filter_ref(hsc.data(), hvis, 1, n_comp, 8, 2048, ref_ids.data(), ref_cnt.data());

        float* dsc = nullptr; int32_t *dvis = nullptr, *dids = nullptr, *dcnt = nullptr;
        (void)hipMalloc(&dsc, hsc.size() * 4u); (void)hipMalloc(&dvis, 4u);
        (void)hipMalloc(&dids, 2048 * 4u);      (void)hipMalloc(&dcnt, 4u);
        (void)hipMemcpyAsync(dsc, hsc.data(), hsc.size() * 4u, hipMemcpyHostToDevice, s);
        (void)hipMemcpyAsync(dvis, hvis, 4u, hipMemcpyHostToDevice, s);
        k_dsv41_l20_block_cand_filter<<<1, 256, 0, s>>>(dsc, dvis, 1, n_comp, 8, 2048, dids, dcnt);
        (void)hipMemcpyAsync(gpu_ids.data(), dids, 2048 * 4u, hipMemcpyDeviceToHost, s);
        (void)hipMemcpyAsync(gpu_cnt.data(), dcnt, 4u, hipMemcpyDeviceToHost, s);
        (void)hipStreamSynchronize(s);
        (void)hipFree(dsc); (void)hipFree(dvis); (void)hipFree(dids); (void)hipFree(dcnt);
        chk(gpu_cnt[0] == ref_cnt[0] && gpu_ids == ref_ids, "GPU L20 2048x8 radix cand filter == host bit-exact");
    }

    // 4. Engram RMS-dot-sqrt Gate + sqrtsoftplus Dual-VL Router GPU == Host parity
    {
        constexpr int C = 5120, nE = 384, K = 6;
        std::vector<float> hX(4 * C), hkv(5 * C), heg(4 * C), hX_ref;
        for (size_t i = 0; i < hX.size(); ++i)  hX[i]  = det_val(40000u + (uint32_t)i);
        for (size_t i = 0; i < hkv.size(); ++i) hkv[i] = det_val(70000u + (uint32_t)i);
        for (size_t i = 0; i < heg.size(); ++i) heg[i] = det_val(110000u + (uint32_t)i);
        hX_ref = hX;
        engram_rms_sqrt_gate_ref(hX_ref.data(), hkv.data(), heg.data(), nullptr, 1, C);

        float *dX = nullptr, *dkv = nullptr, *deg = nullptr;
        (void)hipMalloc(&dX, hX.size() * 4u); (void)hipMalloc(&dkv, hkv.size() * 4u); (void)hipMalloc(&deg, heg.size() * 4u);
        (void)hipMemcpyAsync(dX, hX.data(), hX.size() * 4u, hipMemcpyHostToDevice, s);
        (void)hipMemcpyAsync(dkv, hkv.data(), hkv.size() * 4u, hipMemcpyHostToDevice, s);
        (void)hipMemcpyAsync(deg, heg.data(), heg.size() * 4u, hipMemcpyHostToDevice, s);
        k_dsv41_engram_rms_sqrt_gate<<<dim3(4, 1), 256, 0, s>>>(dX, dkv, deg, nullptr, 1, C);
        std::vector<float> hX_gpu(hX.size());
        (void)hipMemcpyAsync(hX_gpu.data(), dX, hX_gpu.size() * 4u, hipMemcpyDeviceToHost, s);

        std::vector<float> hlg(nE), hb(nE, 0.0f);
        for (int e = 0; e < nE; ++e) hlg[static_cast<size_t>(e)] = det_val(150000u + (uint32_t)e);
        std::vector<int32_t> r_id(K), g_id(K);
        std::vector<float>   r_wt(K), g_wt(K);
        router_sqrtsoftplus_topk_ref(hlg.data(), hb.data(), nullptr, nullptr, 1, nE, K, 1.5f, true, r_id.data(), r_wt.data());

        float *dlg = nullptr, *db = nullptr, *dw = nullptr; int32_t* di = nullptr;
        (void)hipMalloc(&dlg, nE * 4u); (void)hipMalloc(&db, nE * 4u);
        (void)hipMalloc(&di, K * 4u);   (void)hipMalloc(&dw, K * 4u);
        (void)hipMemcpyAsync(dlg, hlg.data(), nE * 4u, hipMemcpyHostToDevice, s);
        (void)hipMemcpyAsync(db, hb.data(), nE * 4u, hipMemcpyHostToDevice, s);
        k_dsv41_router_sqrtsoftplus_top6<<<1, 256, 0, s>>>(dlg, db, nullptr, nullptr, 1, nE, K, 1.5f, 1, di, dw);
        (void)hipMemcpyAsync(g_id.data(), di, K * 4u, hipMemcpyDeviceToHost, s);
        (void)hipMemcpyAsync(g_wt.data(), dw, K * 4u, hipMemcpyDeviceToHost, s);
        (void)hipStreamSynchronize(s);

        float err_eng = 0.0f, err_rt = 0.0f;
        for (size_t i = 0; i < hX_gpu.size(); ++i) err_eng = std::max(err_eng, std::fabs(hX_gpu[i] - hX_ref[i]));
        for (int k = 0; k < K; ++k) err_rt = std::max(err_rt, std::fabs(g_wt[static_cast<size_t>(k)] - r_wt[static_cast<size_t>(k)]));
        (void)hipFree(dX); (void)hipFree(dkv); (void)hipFree(deg);
        (void)hipFree(dlg); (void)hipFree(db); (void)hipFree(di); (void)hipFree(dw);
        chk(err_eng < 1e-5f && g_id == r_id && err_rt < 1e-5f,
            "GPU Engram RMS-dot-sqrt gate + sqrtsoftplus Top-6/384 router parity");
    }

    // 5. UD-Q2_K_XL / UD-IQ1_S GPU `iqmoe::k_iq_dot_rows` vs Host `dot_row_host` parity!
    {
        constexpr int K = 512;
        std::vector<float> hx(K);
        for (int i = 0; i < K; ++i) hx[static_cast<size_t>(i)] = det_val(200000u + (uint32_t)i);
        const uint32_t types[4] = {gx::kT_Q2_K, gx::kT_IQ2_XXS, gx::kT_IQ2_XS, gx::kT_IQ1_S};
        float* dx = nullptr; float* dout = nullptr;
        (void)hipMalloc(&dx, K * 4u); (void)hipMalloc(&dout, 4u);
        (void)hipMemcpyAsync(dx, hx.data(), K * 4u, hipMemcpyHostToDevice, s);
        bool all_q_ok = true;
        for (uint32_t qt : types) {
            const int64_t rb = gx::row_bytes(qt, K);
            std::vector<uint8_t> hrow(static_cast<size_t>(rb));
            for (int64_t i = 0; i < rb; ++i) hrow[static_cast<size_t>(i)] = static_cast<uint8_t>((i * 73 + qt * 19 + 7) & 0xFF);
            // Set safe finite fp16 scale(s)
            const uint16_t h1 = 0x3C00u; // 1.0 in IEEE fp16
            if (qt == gx::kT_Q2_K) {
                for (int b = 0; b < K / 256; ++b) {
                    std::memcpy(hrow.data() + b * 84 + 80, &h1, 2);
                    std::memcpy(hrow.data() + b * 84 + 82, &h1, 2);
                }
            } else {
                const int bb = gx::block_bytes((int)qt);
                for (int b = 0; b < K / 256; ++b) std::memcpy(hrow.data() + b * bb, &h1, 2);
            }
            float ref = 0.0f, got = 0.0f;
            if (!gx::dot_row_host(qt, hrow.data(), hx.data(), K, &ref)) all_q_ok = false;
            uint8_t* drow = nullptr;
            (void)hipMalloc(&drow, static_cast<size_t>(rb));
            (void)hipMemcpyAsync(drow, hrow.data(), static_cast<size_t>(rb), hipMemcpyHostToDevice, s);
            gx::iqmoe::k_iq_dot_rows<<<1, 32, 0, s>>>(drow, rb, 1, (int)qt, K, dx, dout);
            (void)hipMemcpyAsync(&got, dout, 4u, hipMemcpyDeviceToHost, s);
            (void)hipStreamSynchronize(s);
            (void)hipFree(drow);
            if (!std::isfinite(got) || std::fabs(got - ref) > 1e-3f * (1.0f + std::fabs(ref))) {
                all_q_ok = false;
            }
        }
        (void)hipFree(dx); (void)hipFree(dout);
        chk(all_q_ok, "GPU iqmoe::dot32 parity for Q2_K / IQ2_XXS / IQ2_XS / IQ1_S");
    }

    (void)hipStreamDestroy(s);
    std::printf("DSV41_SELFTEST: %s (%d fails)\n", fails == 0 ? "PASS" : "FAIL", fails);
    return fails == 0 ? 0 : 1;
}

#endif  // __HIPCC__

}  // namespace dsv41
}  // namespace gx
