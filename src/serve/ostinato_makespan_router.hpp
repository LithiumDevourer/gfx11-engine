// src/serve/ostinato_makespan_router.hpp — v0.2.0 Stage 6 Online-Aware 4-Tier
// Makespan Dispatcher & Speculative-Width Controller.
//
// Tiers modeled (1:1 with `gx::cpumoe::LayerMeta::tier` + `CuMoePool` + `NvmeExpertStore`):
//   Tier 1: Dual RX 7900 XTX VRAM       (~1,720 GB/s GDDR6, hot Ostinato experts)
//   Tier 2: RTX 4070 Ti CUDA (CuMoePool)(~504 GB/s GDDR6X via PCIe Gen4x4 chipset hop)
//   Tier 3: Ryzen 7 7800X3D DDR5 AVX-512(~64 GB/s DDR5-6000 + 96 MiB 3D V-Cache)
//   Tier 4: Crucial T710 Gen5x4 NVMe    (~14 GB/s O_DIRECT)
//
// Core optimization:
//   For each layer's Tier-4 NVMe misses (N_t4), dynamically solves the exact global makespan split
//     n_p1 -> Path 1 (NVMe -> Gen5x4 -> CPU root -> Gen4x8 -> GPU0/1 VRAM staging + GPU GEMV)
//     n_p2 -> Path 2 (NVMe -> Gen5x4 -> DDR5 bounce -> 7800X3D AVX-512)
//   minimizing max(T_xtx_hot, T_cuda_t2, T_nvme_gpu, T_ddr5_cpu) under coupled DDR5 bandwidth
//   contention, prioritizing Path-2 reads FIRST on the NVMe queue to hide AVX-512 compute tails
//   behind remaining Path-1 reads, and assigning highest token-reuse misses (T>1) to Path 1 (GPU).
//
//   Includes:
//     - Startup micro-probe calibration (> 96 MiB buffer so 7800X3D 3D V-Cache is bypassed!)
//     - Outlier-clamped per-step EWMA telemetry (`bw_nvme_gbs`, `bw_ddr5_gbs`, `lat_p2p_us`, `lat_cpu_us`)
//     - Speculative-width (`K`) recommendation hook preventing MoE expert-union bloat on 400B+ models.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <numeric>
#include <vector>

#if !defined(__HIP_DEVICE_COMPILE__) && defined(__linux__)
#include <sys/mman.h>
#include <time.h>
#endif

namespace gx {
namespace nvme_router {

enum class ExpertTier : uint8_t {
    kTier1XtxVram   = 1,
    kTier2Cuda4070  = 2,
    kTier3Ddr5Cpu   = 3,
    kTier4Nvme      = 4,
};

enum class NvmeExecPath : uint8_t {
    kPath1NvmeToGpu = 1,  // NVMe -> Gen5x4 -> CPU root -> Gen4x8 -> XTX VRAM staging + GPU GEMV
    kPath2NvmeToCpu = 2,  // NVMe -> Gen5x4 -> DDR5 bounce -> 7800X3D AVX-512
};

// GGML quant IDs matching `src/common/quant_all.hpp` & `src/common/iq_decode.hpp`.
static inline double cpu_quant_compute_multiplier(uint32_t ggml_type) noexcept {
    // Grounded in GUARDRAILS §2.4 certified 7800X3D AVX-512 1-thread expert times:
    //   IQ4_XS 318.4 us (1.00x), Q6_K 387.6 (1.22x), Q5_K 400.7 (1.26x), Q4_K 423.6 (1.33x),
    //   IQ4_NL 616.8 (1.94x), IQ2_S 1025.8 (3.22x), IQ3_S 1171.7 (3.68x).
    switch (ggml_type) {
        case 23u: return 1.00;  // kT_IQ4_XS
        case 14u: return 1.22;  // kT_Q6_K
        case 13u: return 1.26;  // kT_Q5_K
        case 12u: return 1.33;  // kT_Q4_K
        case 7u:  return 1.20;  // kT_Q5_1
        case 8u:  return 1.05;  // kT_Q8_0
        case 20u: return 1.94;  // kT_IQ4_NL
        case 18u: return 2.65;  // kT_IQ3_XXS
        case 22u: return 3.22;  // kT_IQ2_S
        case 21u: return 3.68;  // kT_IQ3_S
        default:  return 1.35;
    }
}

// ============================================================================================
// Hardware Profile & Online EWMA Telemetry State
// ============================================================================================
struct HardwareProfile {
    double bw_xtx_gbs        = 1720.0;  // Dual RX 7900 XTX aggregate GDDR6 BW
    double bw_uc_gpu_gbs     = 280.0;   // Dual RX 7900 XTX MTYPE_UC uncached post-DMA GEMV BW (NV-W3)
    double bw_cuda_gbs       = 504.0;   // RTX 4070 Ti GDDR6X BW (Tier 2 CuMoePool)
    double bw_ddr5_gbs       = 64.0;    // 7800X3D sustained DDR5-6000 BW
    double bw_nvme_gbs       = 14.0;    // Crucial T710 Gen5x4 O_DIRECT sustained BW
    double bw_pcie_gpu_gbs   = 25.0;    // Dual XTX Gen4 x8/x8 aggregate H2D (~12.5/card)
    double bw_pcie_cuda_gbs  = 6.2;     // RTX 4070 Ti chipset Gen4 x4 activation/output link

    // Fixed per-layer dense trunk + GDN/QSA attention + TP2 all-reduce baseline (microseconds).
    // Calibrated to reference dual-RX 7900 XTX QFN TP=2 T=1 floor (~7.4 ms / 48L ~= 150 us/layer).
    double lat_xtx_base_us   = 150.0;   // Dense/attn/AR baseline per layer
    double lat_cuda_base_us  = 42.0;    // CuMoePool pinned hop + launch + D2H sync
    double lat_nvme_us       = 25.0;    // NVMe submission + first 512 KiB chunk arrival
    double lat_p2p_us        = 32.0;    // Path 1 staging + GPU GEMV launch/sync tail
    double lat_cpu_us        = 14.0;    // CpuMoePool doorbell wake + barrier overhead

    // 8-core 7800X3D AVX-512 base compute ceiling (GB/s weight-equivalent at quant_mult=1.0, T=1).
    // At IQ4_XS (~1.4 MB/card * 2 = 2.8 MB full expert, 318.4 us 1T -> ~42 us 8T => ~66 GB/s equiv).
    double cpu_compute_base_gbs = 66.0;
    // Marginal CPU compute cost per additional active token hitting the SAME expert (batch T>1).
    double cpu_extra_tok_factor = 0.28;
    // Marginal GPU compute cost per additional active token hitting the SAME expert (very small).
    double gpu_extra_tok_factor = 0.04;

    // Transport mode & DDR5 bandwidth amplification per byte read from NVMe:
    //   - Backend B strict hipFile P2P: p2p_direct_active = true  => ddr5_mult_p1 = 0.0
    //   - Backend A Mode A1 (registered anon bounce):             => ddr5_mult_p1 = 2.0 (1 write + 1 H2D read)
    //   - Backend A Mode A2 (2-slot pinned H2D staging memcpy):   => ddr5_mult_p1 = 3.0 (1 write + 1 cpu rd + 1 wr/dma)
    //   - Path 2 (NVMe -> DDR5 -> AVX-512):                       => ddr5_mult_p2 = 2.0 (1 write + 1 AVX-512 read)
    bool   p2p_direct_active = false;
    double ddr5_mult_p1      = 2.0;
    double ddr5_mult_p2      = 2.0;

    // Soft DDR5 saturation guard: discourage piling Path-2/bounce traffic past this fraction of BW.
    double ddr5_soft_cap_frac = 0.90;
    // Hard VRAM staging capacity per layer (max Path-1 experts that fit in GPU staging ring).
    int    max_p1_staging_experts = 64;

    // Optional policy override for A/B benchmarking (0 = online makespan, 1 = static Path 1, 2 = static Path 2).
    int    force_policy = 0;

    static HardwareProfile default_backend_a_bounce(bool mode_a2_pinned_copy = false) noexcept {
        HardwareProfile p{};
        p.p2p_direct_active = false;
        p.bw_nvme_gbs       = 13.5;
        p.lat_p2p_us        = mode_a2_pinned_copy ? 72.0 : 48.0;
        p.ddr5_mult_p1      = mode_a2_pinned_copy ? 3.0 : 2.0;
        p.ddr5_mult_p2      = 2.0;
        return p;
    }

    static HardwareProfile default_backend_b_p2p() noexcept {
        HardwareProfile p{};
        p.p2p_direct_active = true;
        p.bw_nvme_gbs       = 14.0;
        p.lat_p2p_us        = 24.0;
        p.ddr5_mult_p1      = 0.0;  // True P2P bypasses DDR5 completely!
        p.ddr5_mult_p2      = 2.0;
        return p;
    }
};

struct RouterEwmaTelemetry {
    double   bw_nvme_gbs      = 14.0;
    double   bw_ddr5_gbs      = 64.0;
    double   bw_p1_gbs        = 25.0;
    double   lat_p2p_us       = 32.0;
    double   lat_cpu_us       = 14.0;
    double   t_xtx_us         = 35.0;
    double   t_cuda_us        = 45.0;
    double   hit_t1           = 0.50;
    double   hit_t2           = 0.15;
    double   hit_t3           = 0.25;
    double   hit_t4           = 0.10;
    uint64_t samples          = 0;
    uint64_t p1_routed_total  = 0;
    uint64_t p2_routed_total  = 0;
    uint64_t ddr5_guard_trips = 0;
};

struct StepTelemetrySample {
    double   measured_bw_nvme_gbs = 0.0;  // > 0 to update
    double   measured_bw_ddr5_gbs = 0.0;
    double   measured_bw_p1_gbs   = 0.0;
    double   measured_lat_p2p_us  = 0.0;
    double   measured_lat_cpu_us  = 0.0;
    double   measured_t_xtx_us    = 0.0;
    double   measured_t_cuda_us   = 0.0;
    int      cnt_t1               = 0;
    int      cnt_t2               = 0;
    int      cnt_t3               = 0;
    int      cnt_t4               = 0;
};

// ============================================================================================
// Layer Demand & Dispatch Plan
// ============================================================================================
struct LayerDemand {
    int                   layer        = 0;
    int                   T            = 1;     // Active batch tokens (1..16)
    uint32_t              quant_type   = 12u;   // gx::kT_* (default Q4_K)
    uint64_t              expert_bytes = 0;     // Bytes per expert (gate + up + down)
    int                   n_t1         = 0;     // Tier-1 XTX VRAM experts active in layer
    int                   n_t2         = 0;     // Tier-2 4070 Ti CUDA experts active in layer
    int                   n_t3         = 0;     // Tier-3 DDR5 AVX-512 experts active in layer
    int                   n_t4         = 0;     // Tier-4 NVMe misses in layer
    double                avg_tok_t3   = 1.0;   // Mean active tokens per Tier-3 expert (1..T)
    // Optional per-Tier-4-miss active token counts (length == n_t4; defaults to 1 each if empty).
    std::vector<uint8_t>  t4_act_counts;
    // Optional per-Tier-4-miss nvme_slot IDs for deterministic tie-breaking when act counts match.
    std::vector<int32_t>  t4_nvme_slots;
    // Optional: 1 if all Tier-4 misses target a single card (caps Path-1 PCIe to 12.5 GB/s).
    bool                  single_gpu_target = false;
};

struct LayerPlan {
    int                       n_p1              = 0;
    int                       n_p2              = 0;
    std::vector<NvmeExecPath> assign;            // Length == demand.n_t4
    std::vector<int>          nvme_submit_order; // Path-2 indices FIRST, then Path-1 indices
    double                    t_xtx_hot_us      = 0.0;
    double                    t_cuda_t2_us      = 0.0;
    double                    t_nvme_io_us      = 0.0;
    double                    t_nvme_gpu_us     = 0.0;
    double                    t_ddr5_cpu_us     = 0.0;
    double                    t_ddr5_bus_us     = 0.0;
    double                    makespan_us       = 0.0;
    double                    ddr5_util_frac    = 0.0;
};

// ============================================================================================
// Speculative Width (K) Recommendation Input / Output (Prevents 400B+ Expert-Union Bloat)
// ============================================================================================
struct SpecWidthQuery {
    double   alpha_accept    = 0.65;        // Observed per-token draft acceptance probability
    int      max_K           = 7;           // Max draft length (e.g. 7 for QFN, 15 for 35B)
    int      cur_K           = 0;           // Currently active K (for hysteresis)
    int      n_layers        = 60;          // Number of MoE layers
    int      n_experts       = 512;         // Total routed experts per layer
    int      top_k           = 8;           // Active experts per token
    uint64_t expert_bytes    = 5ULL << 20;  // Bytes per expert
    uint32_t quant_type      = 12u;         // Primary quant type
    double   draft_base_us   = 350.0;       // Fixed drafter overhead per window
    double   draft_per_k_us  = 220.0;       // Marginal drafter cost per drafted token
    double   p_t1            = 0.25;        // Expected probability an active expert hits Tier 1
    double   p_t2            = 0.08;        // Tier 2 (4070 Ti)
    double   p_t3            = 0.32;        // Tier 3 (DDR5)
    double   p_t4            = 0.35;        // Tier 4 (NVMe)
    double   zipf_skew       = 1.05;        // Zipf exponent for union growth estimation
    double   hysteresis_frac = 0.04;        // Require +4% TPS gain to switch away from cur_K
    // Optional empirically measured union multiplier U(T)/top_k for T=1..16 (index T).
    // When empty or entry <= 0, analytic Zipfian coupon-collector curve is used.
    std::vector<double> measured_union_mult;
    // NV-W3 ([N5] DraftExpert): Optional live observed unique Tier-4 misses U_T4(T) per layer
    // indexed by T=1..16 (when > 0, overrides analytic tail growth estimate for n_t4).
    std::vector<double> measured_t4_union;
    // NV-W3 ([N5] DraftExpert): Optional live DFlash-2 draft survival curve S(d) = P(accept >= d)
    // for d = 1..max_K (index d-1, in [0, 1]). When non-empty, E[acc(K)] = 1 + sum_{d=1..K} S(d).
    std::vector<double> survival_curve;
};

struct SpecWidthDecision {
    int    recommended_K      = 0;
    double expected_tps       = 0.0;
    double baseline_k0_tps    = 0.0;
    double expected_acc_toks  = 1.0;
    double expected_win_ms    = 0.0;
    double expected_t4_misses = 0.0;  // Unique Tier-4 NVMe misses per layer at T = K + 1
    bool   throttled_by_nvme  = false;
};

// ============================================================================================
// OstinatoMakespanRouter
// ============================================================================================
class OstinatoMakespanRouter {
public:
    explicit OstinatoMakespanRouter(const HardwareProfile& prof = HardwareProfile{},
                                    double ewma_alpha = 0.15)
        : prof_(prof), ewma_alpha_(std::clamp(ewma_alpha, 0.02, 0.50)) {
        reset_telemetry_from_profile();
    }

    void set_profile(const HardwareProfile& prof) {
        prof_ = prof;
        reset_telemetry_from_profile();
    }

    const HardwareProfile&     profile() const noexcept { return prof_; }
    const RouterEwmaTelemetry& telemetry() const noexcept { return ewma_; }

    // Stage 6 Wave 6.2/6.3: Shared Crucial T710 queue-credit feedback from Tier-3 NVMe KV.
    // `kv_bw_share` in [0.0, 0.85] reserves that fraction of NVMe BW for active KV paging
    // without mutating any attention/router scores (100% lossless DIFF == 0).
    void   set_kv_nvme_pressure(double kv_bw_share) noexcept {
        kv_bw_share_ = std::clamp(kv_bw_share, 0.0, 0.85);
    }
    double kv_nvme_pressure() const noexcept { return kv_bw_share_; }

    // ---------------------------------------------------------------- Startup Micro-Probe Calibration
    // Runs a lightweight (< 50 ms) calibration:
    //   1. Measures true DDR5 sequential streaming read BW using a buffer > 96 MiB (128 MiB default)
    //      so Ryzen 7 7800X3D's 96 MiB 3D V-Cache is completely exceeded.
    //   2. Calls optional NVMe / P2P / CPU micro-probe callbacks supplied by the engine or test bench.
    struct CalibrationCallbacks {
        std::function<bool(double& bw_nvme_gbs, double& lat_nvme_us)>   probe_nvme;
        std::function<bool(double& bw_p1_gbs,   double& lat_p2p_us)>    probe_p1;
        std::function<bool(double& lat_cpu_us)>                         probe_cpu;
    };

    bool calibrate_startup(const CalibrationCallbacks& cbs, size_t ddr5_probe_bytes = (128ULL << 20)) {
#if !defined(__HIP_DEVICE_COMPILE__) && defined(__linux__)
        if (ddr5_probe_bytes >= (16ULL << 20)) {
            const double measured_ddr5 = measure_ddr5_read_bw_gbs(ddr5_probe_bytes);
            if (measured_ddr5 > 5.0 && measured_ddr5 < 400.0) {
                prof_.bw_ddr5_gbs = measured_ddr5;
                ewma_.bw_ddr5_gbs = measured_ddr5;
            }
        }
#else
        (void)ddr5_probe_bytes;
#endif
        if (cbs.probe_nvme) {
            double bw = 0.0, lat = 0.0;
            if (cbs.probe_nvme(bw, lat) && bw > 0.5) {
                prof_.bw_nvme_gbs = bw;
                prof_.lat_nvme_us = std::max(5.0, lat);
                ewma_.bw_nvme_gbs = bw;
            }
        }
        if (cbs.probe_p1) {
            double bw = 0.0, lat = 0.0;
            if (cbs.probe_p1(bw, lat) && bw > 0.5) {
                prof_.bw_pcie_gpu_gbs = bw;
                prof_.lat_p2p_us = std::max(5.0, lat);
                ewma_.bw_p1_gbs = bw;
                ewma_.lat_p2p_us = prof_.lat_p2p_us;
            }
        }
        if (cbs.probe_cpu) {
            double lat = 0.0;
            if (cbs.probe_cpu(lat) && lat > 1.0) {
                prof_.lat_cpu_us = lat;
                ewma_.lat_cpu_us = lat;
            }
        }
        return true;
    }

    // ---------------------------------------------------------------- Per-Step EWMA Telemetry Update
    void update_telemetry(const StepTelemetrySample& s) {
        ++ewma_.samples;
        // Fast warmup for first 8 steps, then steady ewma_alpha_.
        const double a = std::max(ewma_alpha_, 1.0 / static_cast<double>(ewma_.samples));

        auto upd = [a](double& cur, double sample, double lo, double hi) {
            if (sample <= 0.0 || !std::isfinite(sample)) return;
            const double clamped = std::clamp(sample, std::max(lo, cur * 0.25), std::min(hi, cur * 4.0));
            cur = (1.0 - a) * cur + a * clamped;
        };

        upd(ewma_.bw_nvme_gbs, s.measured_bw_nvme_gbs, 0.5, 64.0);
        upd(ewma_.bw_ddr5_gbs, s.measured_bw_ddr5_gbs, 8.0, 256.0);
        upd(ewma_.bw_p1_gbs,   s.measured_bw_p1_gbs,   1.0, 64.0);
        upd(ewma_.lat_p2p_us,  s.measured_lat_p2p_us,  2.0, 5000.0);
        upd(ewma_.lat_cpu_us,  s.measured_lat_cpu_us,  2.0, 5000.0);
        upd(ewma_.t_xtx_us,    s.measured_t_xtx_us,    5.0, 50000.0);
        upd(ewma_.t_cuda_us,   s.measured_t_cuda_us,   5.0, 50000.0);

        const int tot = s.cnt_t1 + s.cnt_t2 + s.cnt_t3 + s.cnt_t4;
        if (tot > 0) {
            const double inv = 1.0 / static_cast<double>(tot);
            ewma_.hit_t1 = (1.0 - a) * ewma_.hit_t1 + a * (static_cast<double>(s.cnt_t1) * inv);
            ewma_.hit_t2 = (1.0 - a) * ewma_.hit_t2 + a * (static_cast<double>(s.cnt_t2) * inv);
            ewma_.hit_t3 = (1.0 - a) * ewma_.hit_t3 + a * (static_cast<double>(s.cnt_t3) * inv);
            ewma_.hit_t4 = (1.0 - a) * ewma_.hit_t4 + a * (static_cast<double>(s.cnt_t4) * inv);
        }
    }

    // ---------------------------------------------------------------- Exact Makespan Split Solver
    // Evaluates all n_p1 in [0..min(N_t4, max_p1_staging)] in O(N_t4) (~0.3 us on CPU) and selects
    // the exact global minimum of max(T_xtx_hot, T_cuda_t2, T_nvme_gpu, T_ddr5_cpu).
    LayerPlan plan_layer(const LayerDemand& d, bool record_stats = true) {
        LayerPlan best{};
        const int n4 = std::max(0, d.n_t4);
        const double b_exp = static_cast<double>(d.expert_bytes);
        const double q_mult = cpu_quant_compute_multiplier(d.quant_type);

        // Sort Tier-4 misses by active-token count DESCENDING:
        // high-reuse experts (T>1) strongly prefer GPU Path 1, while single-token experts prefer CPU Path 2.
        std::vector<int> order(static_cast<size_t>(n4));
        std::iota(order.begin(), order.end(), 0);
        auto act_of = [&](int idx) -> int {
            if (static_cast<size_t>(idx) < d.t4_act_counts.size() && d.t4_act_counts[static_cast<size_t>(idx)] > 0u) {
                return static_cast<int>(d.t4_act_counts[static_cast<size_t>(idx)]);
            }
            return 1;
        };
        if ((!d.t4_act_counts.empty() || !d.t4_nvme_slots.empty()) && n4 > 1) {
            std::stable_sort(order.begin(), order.end(), [&](int a, int b) {
                const int pa = act_of(a);
                const int pb = act_of(b);
                if (pa != pb) return pa > pb;
                if (static_cast<size_t>(a) < d.t4_nvme_slots.size() &&
                    static_cast<size_t>(b) < d.t4_nvme_slots.size()) {
                    return d.t4_nvme_slots[static_cast<size_t>(a)] <
                           d.t4_nvme_slots[static_cast<size_t>(b)];
                }
                return a < b;
            });
        }

        // Prefix sums of per-expert CPU compute work factor so every split evaluates in O(1).
        std::vector<double> pref_cpu_work(static_cast<size_t>(n4 + 1), 0.0);
        std::vector<double> pref_gpu_work(static_cast<size_t>(n4 + 1), 0.0);
        for (int i = 0; i < n4; ++i) {
            const double extra = static_cast<double>(std::max(0, act_of(order[static_cast<size_t>(i)]) - 1));
            pref_cpu_work[static_cast<size_t>(i + 1)] =
                pref_cpu_work[static_cast<size_t>(i)] + (1.0 + prof_.cpu_extra_tok_factor * extra);
            pref_gpu_work[static_cast<size_t>(i + 1)] =
                pref_gpu_work[static_cast<size_t>(i)] + (1.0 + prof_.gpu_extra_tok_factor * extra);
        }
        const double total_cpu_t4_work = pref_cpu_work[static_cast<size_t>(n4)];

        // Effective live bandwidths (from EWMA, GB/s == bytes/ns => bytes / (GB/s * 1000) == microseconds).
        const double bw_nvme = std::max(0.5, ewma_.bw_nvme_gbs * (1.0 - kv_bw_share_));
        const double bw_ddr5 = std::max(8.0, ewma_.bw_ddr5_gbs);
        const double bw_p1_link = d.single_gpu_target
                                      ? std::min(ewma_.bw_p1_gbs, 0.5 * prof_.bw_pcie_gpu_gbs)
                                      : ewma_.bw_p1_gbs;
        const double bw_xtx  = std::max(100.0, prof_.bw_xtx_gbs);
        const double bw_cuda = std::max(50.0, prof_.bw_cuda_gbs);

        const double t_xtx_hot = prof_.lat_xtx_base_us +
                                 (static_cast<double>(d.n_t1) * b_exp) / (bw_xtx * 1000.0) *
                                     (1.0 + prof_.gpu_extra_tok_factor * static_cast<double>(std::max(0, d.T - 1)));

        const double t_cuda_t2 =
            (d.n_t2 > 0)
                ? (prof_.lat_cuda_base_us +
                   (static_cast<double>(d.n_t2) * b_exp) / (bw_cuda * 1000.0) *
                       (1.0 + 0.06 * static_cast<double>(std::max(0, d.T - 1))))
                : 0.0;

        const double t_nvme_io =
            (n4 > 0) ? (prof_.lat_nvme_us + (static_cast<double>(n4) * b_exp) / (bw_nvme * 1000.0)) : 0.0;

        // Per-expert AVX-512 single-expert time (us) at 1 active token.
        const double cpu_exp_base_us =
            (b_exp / (std::max(8.0, prof_.cpu_compute_base_gbs) * 1000.0)) * q_mult;
        const double t3_cpu_work =
            static_cast<double>(d.n_t3) * (1.0 + prof_.cpu_extra_tok_factor * std::max(0.0, d.avg_tok_t3 - 1.0));

        // Allowed n_p1 search interval.
        int lo = 0;
        int hi = std::min(n4, std::max(0, prof_.max_p1_staging_experts));
        if (prof_.force_policy == 1) { lo = hi; }
        else if (prof_.force_policy == 2) { hi = 0; }

        double best_score = std::numeric_limits<double>::infinity();
        int best_np1 = lo;

        auto eval_split = [&](int n_p1, LayerPlan& p) -> double {
            const int n_p2 = n4 - n_p1;
            const double p1_work = pref_gpu_work[static_cast<size_t>(n_p1)];
            const double p2_work = total_cpu_t4_work - pref_cpu_work[static_cast<size_t>(n_p1)];

            // Shared DDR5 traffic across all concurrent consumers in this layer:
            //   Tier-3 resident reads (1.0x) + Path-2 bounce (2.0x) + Path-1 bounce (0.0x P2P / 2-3x bounce).
            const double ddr5_bytes =
                (static_cast<double>(d.n_t3) +
                 static_cast<double>(n_p2) * prof_.ddr5_mult_p2 +
                 static_cast<double>(n_p1) * prof_.ddr5_mult_p1) *
                b_exp;
            const double t_ddr5_bus = (ddr5_bytes > 0.0) ? (ddr5_bytes / (bw_ddr5 * 1000.0)) : 0.0;

            // NVMe queue schedule: Path-2 experts are submitted FIRST so AVX-512 begins immediately
            // while NVMe streams remaining Path-1 experts to GPU.
            const double t_nvme_p2_done =
                (n_p2 > 0) ? (prof_.lat_nvme_us + (static_cast<double>(n_p2) * b_exp) / (bw_nvme * 1000.0)) : 0.0;

            // Path 1 (NVMe -> GPU VRAM staging + post-DMA MTYPE_UC XTX GEMV):
            double t_nvme_gpu = 0.0;
            if (n_p1 > 0) {
                // NV-W3 ([N4] HybriMoE): launch_t4_moe executes sequentially over all n_p1 experts
                // in uncached MTYPE_UC VRAM AFTER wait_p2p() completes, whereas Path-2 io_uring ->
                // CPU submitted FIRST overlaps with Path-1 DMA!
                const double bw_uc = std::max(40.0, d.single_gpu_target ? (0.5 * prof_.bw_uc_gpu_gbs)
                                                                        : prof_.bw_uc_gpu_gbs);
                const double t_p1_gemv_tail = (p1_work * b_exp) / (bw_uc * 1000.0);
                const double t_p1_first_avail =
                    (n_p2 > 0)
                        ? (t_nvme_p2_done + b_exp / (bw_nvme * 1000.0))
                        : (prof_.lat_nvme_us + b_exp / (bw_nvme * 1000.0));
                // Pipelined PCIe transfer of n_p1 experts after first Path-1 expert arrives.
                const double t_p1_pcie = t_p1_first_avail +
                                         (static_cast<double>(n_p1) * b_exp) / (std::max(1.0, bw_p1_link) * 1000.0);
                // Under true P2P (Backend B), NVMe writes straight to VRAM during t_nvme_io, so PCIe
                // only caps if bw_p1_link < bw_nvme; under Backend A bounce, last expert pays an H2D hop.
                const double t_p1_tail_hop = prof_.p2p_direct_active
                                                 ? (ewma_.lat_p2p_us + t_p1_gemv_tail)
                                                 : (ewma_.lat_p2p_us + b_exp / (std::max(1.0, bw_p1_link) * 1000.0) + t_p1_gemv_tail);
                t_nvme_gpu = std::max(t_nvme_io + t_p1_tail_hop, t_p1_pcie + ewma_.lat_p2p_us + t_p1_gemv_tail);
            }

            // Path 2 + Tier 3 (DDR5 + 7800X3D AVX-512):
            double t_ddr5_cpu = 0.0;
            if (d.n_t3 > 0 || n_p2 > 0) {
                const double t_cpu_compute = ewma_.lat_cpu_us + (t3_cpu_work + p2_work) * cpu_exp_base_us;
                const double t_p2_pipe =
                    (n_p2 > 0) ? (t_nvme_p2_done + cpu_exp_base_us * (p2_work / static_cast<double>(n_p2))) : 0.0;
                t_ddr5_cpu = std::max({t_cpu_compute, t_ddr5_bus, t_p2_pipe});
            } else if (t_ddr5_bus > 0.0) {
                // Pure Path-1 bounce with n_t3 == 0 & n_p2 == 0 still cannot exceed DDR5 bus ceiling.
                t_ddr5_cpu = t_ddr5_bus;
            }

            const double mk = std::max({t_xtx_hot, t_cuda_t2, t_nvme_gpu, t_ddr5_cpu});
            const double util = (mk > 1e-6) ? (t_ddr5_bus / mk) : 0.0;

            p.n_p1          = n_p1;
            p.n_p2          = n_p2;
            p.t_xtx_hot_us  = t_xtx_hot;
            p.t_cuda_t2_us  = t_cuda_t2;
            p.t_nvme_io_us  = t_nvme_io;
            p.t_nvme_gpu_us = t_nvme_gpu;
            p.t_ddr5_cpu_us = t_ddr5_cpu;
            p.t_ddr5_bus_us = t_ddr5_bus;
            p.makespan_us   = mk;
            p.ddr5_util_frac = util;

            // Soft penalty if DDR5 utilization pushes above ddr5_soft_cap_frac (prevents tail spikes),
            // plus tiny tie-breaker favoring lower DDR5 pressure.
            const double over = std::max(0.0, util - prof_.ddr5_soft_cap_frac);
            return mk * (1.0 + 0.15 * over) + 0.001 * t_ddr5_bus;
        };

        for (int n_p1 = lo; n_p1 <= hi; ++n_p1) {
            LayerPlan cand{};
            const double sc = eval_split(n_p1, cand);
            if (sc < best_score) {
                best_score = sc;
                best_np1 = n_p1;
                best = cand;
            }
        }

        // Materialize per-expert path assignment & priority NVMe submit order (Path 2 FIRST).
        best.assign.assign(static_cast<size_t>(n4), NvmeExecPath::kPath2NvmeToCpu);
        for (int i = 0; i < best_np1; ++i) {
            best.assign[static_cast<size_t>(order[static_cast<size_t>(i)])] = NvmeExecPath::kPath1NvmeToGpu;
        }
        best.nvme_submit_order.reserve(static_cast<size_t>(n4));
        for (int i = best_np1; i < n4; ++i) best.nvme_submit_order.push_back(order[static_cast<size_t>(i)]);
        for (int i = 0; i < best_np1; ++i)  best.nvme_submit_order.push_back(order[static_cast<size_t>(i)]);

        if (record_stats) {
            ewma_.p1_routed_total += static_cast<uint64_t>(best.n_p1);
            ewma_.p2_routed_total += static_cast<uint64_t>(best.n_p2);
            if (best.ddr5_util_frac > prof_.ddr5_soft_cap_frac) ++ewma_.ddr5_guard_trips;
        }
        return best;
    }

    // ---------------------------------------------------------------- Speculative Width (K) Hook
    // Prevents MoE expert-union bloat on 400B+ NVMe-spilling models (GLM-5.3-Flash, DeepSeek-V4.1)
    // by evaluating E[accepted(K, alpha)] / T_window(K) against the live makespan model.
    SpecWidthDecision recommend_spec_width(const SpecWidthQuery& q) {
        SpecWidthDecision best{};
        const double alpha = std::clamp(q.alpha_accept, 0.0, 0.985);
        const int max_k = std::clamp(q.max_K, 0, 15);

        // Precompute Zipfian expert selection weights for expected unique union U(T).
        std::vector<double> zipf_p;
        const int E = std::max(q.top_k, q.n_experts);
        if (q.measured_union_mult.empty()) {
            zipf_p.resize(static_cast<size_t>(E));
            double sum = 0.0;
            for (int e = 0; e < E; ++e) {
                zipf_p[static_cast<size_t>(e)] = 1.0 / std::pow(static_cast<double>(e + 1), q.zipf_skew);
                sum += zipf_p[static_cast<size_t>(e)];
            }
            for (double& v : zipf_p) v /= sum;
        }

        auto expected_union = [&](int T) -> double {
            if (T <= 1) return static_cast<double>(q.top_k);
            if (static_cast<size_t>(T) < q.measured_union_mult.size() && q.measured_union_mult[static_cast<size_t>(T)] > 0.0) {
                return std::min<double>(static_cast<double>(E),
                                        static_cast<double>(q.top_k) * q.measured_union_mult[static_cast<size_t>(T)]);
            }
            // Per-token activation prob p_e ~ min(1, top_k * zipf_p[e]), union E[U(T)] = sum_e (1 - (1 - p_e)^T).
            double u = 0.0;
            for (int e = 0; e < E; ++e) {
                const double pe = std::min(0.999, static_cast<double>(q.top_k) * zipf_p[static_cast<size_t>(e)]);
                u += 1.0 - std::pow(1.0 - pe, static_cast<double>(T));
            }
            return std::clamp(u, static_cast<double>(q.top_k), static_cast<double>(E));
        };

        auto eval_k = [&](int K) -> SpecWidthDecision {
            const int T = K + 1;
            double exp_acc = 1.0;
            if (K > 0) {
                if (!q.survival_curve.empty()) {
                    double surv = 1.0;
                    for (int step = 1; step <= K; ++step) {
                        const double p = (static_cast<size_t>(step - 1) < q.survival_curve.size())
                                             ? std::clamp(q.survival_curve[static_cast<size_t>(step - 1)], 0.0, 1.0)
                                             : alpha;
                        surv = std::min(surv, p);
                        exp_acc += surv;
                    }
                } else {
                    exp_acc = (alpha > 0.9999)
                                  ? static_cast<double>(T)
                                  : (1.0 - std::pow(alpha, static_cast<double>(T))) / (1.0 - alpha);
                }
            }
            const double u_tot = expected_union(T);
            // Hotter tiers saturate faster under union growth; cold Tier-4 misses grow nearly linearly with tail!
            const double u1_ref = static_cast<double>(q.top_k);
            const double extra_u = std::max(0.0, u_tot - u1_ref);
            // Weight tail growth toward Tiers 3/4 (cold tail has far more distinct experts than hot Tier 1).
            const double tail_denom = std::max(1e-6, 0.4 * q.p_t1 + 0.7 * q.p_t2 + 1.2 * q.p_t3 + 1.8 * q.p_t4);
            const double n1_f = u1_ref * q.p_t1 + extra_u * (0.4 * q.p_t1 / tail_denom);
            const double n2_f = u1_ref * q.p_t2 + extra_u * (0.7 * q.p_t2 / tail_denom);
            const double n3_f = u1_ref * q.p_t3 + extra_u * (1.2 * q.p_t3 / tail_denom);
            double n4_f = u1_ref * q.p_t4 + extra_u * (1.8 * q.p_t4 / tail_denom);
            if (static_cast<size_t>(T) < q.measured_t4_union.size() &&
                q.measured_t4_union[static_cast<size_t>(T)] > 0.0) {
                n4_f = q.measured_t4_union[static_cast<size_t>(T)];
            }

            LayerDemand ld{};
            ld.T            = T;
            ld.quant_type   = q.quant_type;
            ld.expert_bytes = q.expert_bytes;
            ld.n_t1         = static_cast<int>(std::llround(n1_f));
            ld.n_t2         = static_cast<int>(std::llround(n2_f));
            ld.n_t3         = static_cast<int>(std::llround(n3_f));
            ld.n_t4         = static_cast<int>(std::llround(n4_f));
            ld.avg_tok_t3   = (n3_f > 0.5) ? std::max(1.0, (static_cast<double>(T) * u1_ref * q.p_t3) / n3_f) : 1.0;

            const LayerPlan lp = plan_layer(ld, /*record_stats=*/false);
            const double draft_us = (K > 0) ? (q.draft_base_us + static_cast<double>(K) * q.draft_per_k_us) : 0.0;
            const double win_us = draft_us + static_cast<double>(q.n_layers) * lp.makespan_us;
            const double win_ms = win_us / 1000.0;

            SpecWidthDecision d{};
            d.recommended_K      = K;
            d.expected_acc_toks  = exp_acc;
            d.expected_win_ms    = win_ms;
            d.expected_tps       = (win_ms > 1e-6) ? (exp_acc * 1000.0 / win_ms) : 0.0;
            d.expected_t4_misses = n4_f;
            return d;
        };

        const SpecWidthDecision d0 = eval_k(0);
        best = d0;
        SpecWidthDecision cur_d = (q.cur_K >= 0 && q.cur_K <= max_k) ? eval_k(q.cur_K) : d0;

        for (int K = 1; K <= max_k; ++K) {
            const SpecWidthDecision cand = eval_k(K);
            if (cand.expected_tps > best.expected_tps) {
                best = cand;
            }
        }
        // Apply hysteresis so K does not oscillate on noisy acceptance estimates.
        if (q.cur_K >= 0 && q.cur_K <= max_k && best.recommended_K != q.cur_K &&
            best.expected_tps < cur_d.expected_tps * (1.0 + q.hysteresis_frac)) {
            best = cur_d;
        }
        best.baseline_k0_tps = d0.expected_tps;
        best.throttled_by_nvme = ((q.p_t4 > 0.01 || !q.measured_t4_union.empty()) && best.recommended_K < max_k);
        return best;
    }

private:
    void reset_telemetry_from_profile() {
        ewma_.bw_nvme_gbs = prof_.bw_nvme_gbs;
        ewma_.bw_ddr5_gbs = prof_.bw_ddr5_gbs;
        ewma_.bw_p1_gbs   = prof_.bw_pcie_gpu_gbs;
        ewma_.lat_p2p_us  = prof_.lat_p2p_us;
        ewma_.lat_cpu_us  = prof_.lat_cpu_us;
    }

#if !defined(__HIP_DEVICE_COMPILE__) && defined(__linux__)
    static double measure_ddr5_read_bw_gbs(size_t bytes) {
        void* p = ::mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (p == MAP_FAILED) return 0.0;
        uint64_t* u = static_cast<uint64_t*>(p);
        const size_t n = bytes / sizeof(uint64_t);
        for (size_t i = 0; i < n; i += 512u) u[i] = static_cast<uint64_t>(i);  // touch 1/page

        struct timespec t0{}, t1{};
        ::clock_gettime(CLOCK_MONOTONIC_RAW, &t0);
        uint64_t s0 = 0, s1 = 0, s2 = 0, s3 = 0;
        for (size_t i = 0; i + 4u <= n; i += 4u) {
            s0 += u[i];
            s1 += u[i + 1u];
            s2 += u[i + 2u];
            s3 += u[i + 3u];
        }
        volatile uint64_t sink = s0 + s1 + s2 + s3;
        (void)sink;
        ::clock_gettime(CLOCK_MONOTONIC_RAW, &t1);
        ::munmap(p, bytes);

        const double sec = static_cast<double>(t1.tv_sec - t0.tv_sec) +
                           static_cast<double>(t1.tv_nsec - t0.tv_nsec) * 1e-9;
        return (sec > 1e-6) ? (static_cast<double>(bytes) / (sec * 1e9)) : 0.0;
    }
#endif

    HardwareProfile     prof_;
    double              ewma_alpha_ = 0.15;
    double              kv_bw_share_ = 0.0;
    RouterEwmaTelemetry ewma_{};
};

}  // namespace nvme_router
}  // namespace gx
