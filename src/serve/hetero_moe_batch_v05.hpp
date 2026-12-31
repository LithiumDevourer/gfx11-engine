// src/serve/hetero_moe_batch_v05.hpp — gfx11-engine v0.5.0 Track S4 (Part 4B):
//   Part 4B.1: HeteroMoE Activation-Aware Cold-Expert Batch Partitioner & Roofline Estimator
//   Part 4B.2: Opt-In 3C Strictly Read-Only 2:1 Weighted Dual-NVMe Striper
//
// Clean-room implementation distilled strictly from permissive public papers & engine headers:
//   - HeteroMoE (arXiv:2611.40668v1): activation-count descending ordering & CPU/GPU roofline model
//   - AdaOffload (arXiv:2611.10219v1): multi-GPU adaptive offload fraction `q in {0..64}/64`
//   - `src/serve/ostinato_makespan_router.hpp`: Dual RX 7900 XTX / 7800X3D / 4070 Ti / T710 constants
//   - `src/serve/nvme_transport.hpp`: dynamic `/sys/dev/block/<maj>:<min>` whole-disk resolution
//
// Hard invariants (GUARDRAILS.md §1.17, §2.3 & v0.5.0 Roadmap §4.4):
//   - HIP dual-pass safe: all Linux syscalls guarded by `#if !defined(__HIP_DEVICE_COMPILE__) && defined(__linux__)`
//   - Zero mandatory HIP/CUDA/liburing/libhipfile link dependencies
//   - DualNvmeReadOnlyStriper enforces `kSecondaryOpenFlags = O_RDONLY | O_DIRECT`, forbids all write
//     flags via BOTH `static_assert` and runtime checks, guarantees `bytes_written() == 0`, resolves
//     physical whole-disks dynamically via `stat().st_dev -> /sys/dev/block/<maj>:<min>` (never
//     hardcoding `nvme0n1`/`nvme1n1`), rejects same-disk-as-primary or OS-root collisions, and falls
//     back cleanly to single-drive mode when secondary is `nullptr` or unmounted.
#pragma once

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <mutex>
#include <string>
#include <vector>

#include "serve/nvme_transport.hpp"
#include "serve/ostinato_makespan_router.hpp"

#if !defined(__HIP_DEVICE_COMPILE__) && defined(__linux__)
#include <errno.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <sys/sysmacros.h>
#include <unistd.h>
#endif

namespace gx {
namespace v05 {

#ifndef GX_V05_MOE_ROUTE_CLASS_DEFINED
#define GX_V05_MOE_ROUTE_CLASS_DEFINED 1
enum MoERouteClass : uint8_t {
    kRouteGpuResident  = 0u,
    kRouteGpuPromote   = 1u,
    kRouteAsyncSidecar = 2u,
};
#endif

// ===========================================================================
// Part 4B.1 — HeteroMoE Activation-Aware Batch Partitioner
// ===========================================================================

static constexpr int kDefaultHeteroGpuMinTok = 3;

static inline bool v05_hetero_moe_enabled_from_str(const char* env_val) noexcept {
    if (!env_val || !*env_val) return true;  // default ON (1)
    return std::atoi(env_val) != 0;
}

static inline bool v05_hetero_moe_enabled() noexcept {
    return v05_hetero_moe_enabled_from_str(std::getenv("GX_V05_HETERO_MOE"));
}

static inline int v05_hetero_min_tok_from_str(const char* env_val) noexcept {
    if (!env_val || !*env_val) return kDefaultHeteroGpuMinTok;  // default 3
    char* end = nullptr;
    const long v = std::strtol(env_val, &end, 10);
    if (end == env_val || v < 1) return kDefaultHeteroGpuMinTok;
    return static_cast<int>(std::min<long>(v, 512L));
}

static inline int v05_hetero_min_tok() noexcept {
    return v05_hetero_min_tok_from_str(std::getenv("GX_V05_HETERO_MIN_TOK"));
}

// TP=1 / TP=2 safe runtime expert-ID mapper (matches `tp_local_expert_v05<Spec>`).
static inline int32_t tp_local_expert_runtime(int32_t global_exp, int32_t tp_size) noexcept {
    return (tp_size > 1) ? (global_exp >> 1) : global_exp;
}

static inline bool tp_owns_expert_runtime(int32_t global_exp, int32_t tp_size,
                                          int32_t rank) noexcept {
    return (tp_size > 1) ? ((global_exp & 1) == rank) : true;
}

enum class HeteroPolicyMode : uint8_t {
    // Deterministic threshold + VRAM staging cap (`cnt >= min_tok` -> GPU promote, `cnt < min_tok`
    // or staging overflow -> async sidecar), plus full roofline makespan telemetry.
    kThresholdCap    = 0u,
    // HeteroMoE Algorithm 1 roofline minimization over eligible `cnt >= min_tok` cold experts.
    kRooflineOptimal = 1u,
};

struct HeteroExpertInput {
    int32_t local_exp               = 0;
    int32_t nvme_slot               = -1;
    int32_t tok_cnt                 = 1;     // Exact token hit count `cnt[u]` (>= 1)
    bool    is_gpu_resident         = false; // Tier-1 XTX VRAM static resident
    bool    is_t4_vram_cached       = false; // Already hit in T4VramCache retained partition (0 DMA)
    bool    is_cuda_sidecar_resident = false;// Optional Tier-2 RTX 4070 Ti CUDA resident
};

struct HeteroMoELayerDemand {
    int32_t                        layer               = 0;
    int32_t                        T_hyb               = 1;    // 1..512
    int32_t                        tp_size             = 2;    // 1 or 2
    uint32_t                       quant_type          = 12u;  // gx::kT_* (default Q4_K)
    uint64_t                       expert_bytes        = 1382400ULL;
    int32_t                        t4_vram_staging_cap = 64;   // Available VRAM promotion staging slots
    int32_t                        hetero_min_tok      = kDefaultHeteroGpuMinTok;
    bool                           hetero_enabled      = true;
    bool                           sidecar_cpu_avail   = true; // Zen 4 AVX-512 cpu_moe
    bool                           sidecar_cuda_avail  = false;// Optional RTX 4070 Ti sidecar
    bool                           p2p_uc_active       = true; // HipFile P2P MTYPE_UC -> cached VRAM D2D
    bool                           dual_nvme_active    = false;// True when 2:1 DualNvmeReadOnlyStriper active
    HeteroPolicyMode               policy              = HeteroPolicyMode::kThresholdCap;
    std::vector<HeteroExpertInput> experts;
};

struct HeteroRooflinePoint {
    int32_t n_promoted     = 0;
    int32_t n_sidecar      = 0;
    double  t_gpu_res_us   = 0.0;
    double  t_xfer_us      = 0.0;  // HipFile P2P MTYPE_UC + D2D -> cached VRAM
    double  t_gpu_prom_us  = 0.0;  // GPU WMMA compute on promoted cold experts
    double  t_gpu_us       = 0.0;
    double  t_cpu_mem_us   = 0.0;  // HeteroMoE Eq. 1: t_rd * (N_cpu + theta * m)
    double  t_cpu_comp_us  = 0.0;  // HeteroMoE Eq. 1: compute bound on W_cpu(m)
    double  t_cpu_us       = 0.0;  // HeteroMoE Eq. 2: t_cpu0 + max(t_mem, t_comp)
    double  t_cuda_us      = 0.0;  // Optional RTX 4070 Ti sidecar branch
    double  makespan_us    = 0.0;  // max(t_gpu_us, t_cpu_us, t_cuda_us)
};

struct HeteroMoEPartitionPlan {
    std::vector<MoERouteClass> route;            // Aligned 1:1 with demand.experts
    std::vector<int32_t>       promote_indices;  // Indices into demand.experts (cnt DESC, li ASC)
    std::vector<int32_t>       sidecar_indices;  // Indices into demand.experts (cnt DESC, li ASC)
    std::vector<int32_t>       resident_indices; // Indices into demand.experts

    int32_t n_gpu_resident      = 0;
    int32_t n_t4_vram_hits      = 0;
    int32_t n_cold_total        = 0;
    int32_t n_cold_eligible     = 0;  // Cold with cnt >= hetero_min_tok
    int32_t n_gpu_promote       = 0;
    int32_t n_async_sidecar     = 0;
    int32_t n_staging_overflow  = 0;  // Eligible cold experts spilled to sidecar due to VRAM cap

    uint64_t promoted_tok_hits  = 0;
    uint64_t sidecar_tok_hits   = 0;
    uint64_t resident_tok_hits  = 0;

    // Combined HeteroMoE (arXiv:2611.40668) + AdaOffload (arXiv:2611.10219) + Ostinato roofline report
    HeteroRooflinePoint selected_roofline{};
    HeteroRooflinePoint roofline_opt{};
    HeteroRooflinePoint all_sidecar_ref{};
    HeteroRooflinePoint all_promote_ref{};
    double              adaoffload_q_opt       = 0.0;  // Optimal q in {0..64}/64
    double              speedup_vs_all_sidecar = 1.0;
};

class HeteroMoEPartitioner {
public:
    // Dual RX 7900 XTX MTYPE_UC -> cached VRAM D2D copy bandwidth (GB/s per card).
    static constexpr double kDefaultVramD2dPerCardGbs = 650.0;
    // Secondary Gen4 NVMe throughput multiplier added when 2:1 DualNvmeReadOnlyStriper is active.
    static constexpr double kDualNvmeBwMultiplier     = 1.50;

    explicit HeteroMoEPartitioner(
        const gx::nvme_router::HardwareProfile& prof =
            gx::nvme_router::HardwareProfile::default_backend_b_p2p()) noexcept
        : prof_(prof) {}

    void set_profile(const gx::nvme_router::HardwareProfile& prof) noexcept { prof_ = prof; }
    const gx::nvme_router::HardwareProfile& profile() const noexcept { return prof_; }

    // Evaluate HeteroMoE + AdaOffload + Ostinato roofline makespan for promoting the first `m`
    // cold experts in `cold_order` (sorted descending by tok_cnt) to GPU and routing the remaining
    // `cold_order.size() - m` cold experts to the async sidecar (7800X3D AVX-512 / 4070 Ti).
    HeteroRooflinePoint evaluate_roofline(const HeteroMoELayerDemand& d,
                                          const std::vector<int32_t>& cold_order,
                                          int32_t m_promote,
                                          int32_t n_res_active,
                                          uint64_t res_tok_work) const noexcept {
        HeteroRooflinePoint pt{};
        const int32_t n_cold = static_cast<int32_t>(cold_order.size());
        const int32_t m      = std::clamp<int32_t>(m_promote, 0, n_cold);
        const int32_t n_sc   = n_cold - m;
        pt.n_promoted        = m;
        pt.n_sidecar         = n_sc;

        const double tp_scale  = (d.tp_size <= 1) ? 0.5 : 1.0;
        const double b_exp     = static_cast<double>(d.expert_bytes);
        const double q_mult    = gx::nvme_router::cpu_quant_compute_multiplier(d.quant_type);
        const double bw_xtx    = std::max(100.0, prof_.bw_xtx_gbs * tp_scale);
        const double bw_pcie   = std::max(4.0, prof_.bw_pcie_gpu_gbs * tp_scale);
        const double bw_d2d    = std::max(100.0, kDefaultVramD2dPerCardGbs * (d.tp_size <= 1 ? 1.0 : 2.0));
        const double bw_nvme   = std::max(1.0, prof_.bw_nvme_gbs * (d.dual_nvme_active ? kDualNvmeBwMultiplier : 1.0));
        const double bw_ddr5   = std::max(8.0, prof_.bw_ddr5_gbs);
        const double bw_cuda   = std::max(50.0, prof_.bw_cuda_gbs);

        // 1. GPU resident branch (Tier-1 VRAM + T4VramCache hits)
        const double avg_extra_res =
            (n_res_active > 0)
                ? std::max(0.0, static_cast<double>(res_tok_work) / static_cast<double>(n_res_active) - 1.0)
                : 0.0;
        pt.t_gpu_res_us =
            prof_.lat_xtx_base_us +
            (static_cast<double>(n_res_active) * b_exp) / (bw_xtx * 1000.0) *
                (1.0 + prof_.gpu_extra_tok_factor * avg_extra_res);

        // 2. Promoted cold experts: HipFile P2P MTYPE_UC transfer + cached-VRAM D2D + GPU WMMA
        uint64_t prom_toks = 0ULL;
        for (int32_t i = 0; i < m; ++i) {
            prom_toks += static_cast<uint64_t>(std::max<int32_t>(1, d.experts[static_cast<size_t>(cold_order[static_cast<size_t>(i)])].tok_cnt));
        }
        if (m > 0) {
            const double bw_xfer = std::min(bw_nvme, bw_pcie);
            const double lat_x   = d.p2p_uc_active ? prof_.lat_p2p_us : (prof_.lat_p2p_us + 24.0);
            // GUARDRAILS §1.17: MTYPE_UC HipFile P2P DMA followed by D2D copy to cached VRAM before WMMA.
            const double t_dma = (static_cast<double>(m) * b_exp) / (bw_xfer * 1000.0);
            const double t_d2d = (static_cast<double>(m) * b_exp) / (bw_d2d * 1000.0);
            pt.t_xfer_us       = lat_x + t_dma + t_d2d;

            const double avg_extra_prom =
                std::max(0.0, static_cast<double>(prom_toks) / static_cast<double>(m) - 1.0);
            pt.t_gpu_prom_us =
                (static_cast<double>(m) * b_exp) / (bw_xtx * 1000.0) *
                (1.0 + prof_.gpu_extra_tok_factor * avg_extra_prom);
        }
        // Resident experts execute concurrently with transfer of promoted experts.
        pt.t_gpu_us = std::max(pt.t_gpu_res_us, pt.t_xfer_us) + pt.t_gpu_prom_us;

        // 3. Async Sidecar branch (HeteroMoE Eq. 1 & 2: memory-bound vs compute-bound roofline)
        int32_t n_cpu_sc  = 0;
        int32_t n_cuda_sc = 0;
        double  cpu_work  = 0.0;
        double  cuda_work = 0.0;
        for (int32_t i = m; i < n_cold; ++i) {
            const HeteroExpertInput& e = d.experts[static_cast<size_t>(cold_order[static_cast<size_t>(i)])];
            const double extra = static_cast<double>(std::max<int32_t>(0, e.tok_cnt - 1));
            if (d.sidecar_cuda_avail && e.is_cuda_sidecar_resident) {
                ++n_cuda_sc;
                cuda_work += 1.0 + 0.06 * extra;
            } else {
                ++n_cpu_sc;
                cpu_work += 1.0 + prof_.cpu_extra_tok_factor * extra;
            }
        }

        // HeteroMoE Eq. 1: theta = 0 under true HipFile P2P MTYPE_UC (zero DDR5 bounce contention).
        const double theta = d.p2p_uc_active ? 0.0 : 0.35;
        const double t_rd  = b_exp / (bw_ddr5 * 1000.0);
        if (n_cpu_sc > 0) {
            pt.t_cpu_mem_us = t_rd * (static_cast<double>(n_cpu_sc) + theta * static_cast<double>(m));
            const double cpu_exp_base_us =
                (b_exp / (std::max(8.0, prof_.cpu_compute_base_gbs) * 1000.0)) * q_mult;
            pt.t_cpu_comp_us = cpu_work * cpu_exp_base_us;
            pt.t_cpu_us      = prof_.lat_cpu_us + std::max(pt.t_cpu_mem_us, pt.t_cpu_comp_us);
        }
        if (n_cuda_sc > 0) {
            pt.t_cuda_us = prof_.lat_cuda_base_us + (cuda_work * b_exp) / (bw_cuda * 1000.0);
        }

        pt.makespan_us = std::max({pt.t_gpu_us, pt.t_cpu_us, pt.t_cuda_us});
        return pt;
    }

    HeteroMoEPartitionPlan partition_layer(const HeteroMoELayerDemand& d) const {
        HeteroMoEPartitionPlan plan{};
        const size_t n_exp = d.experts.size();
        plan.route.assign(n_exp, kRouteGpuResident);

        std::vector<int32_t> cold_order;
        cold_order.reserve(n_exp);

        for (size_t i = 0; i < n_exp; ++i) {
            const HeteroExpertInput& e = d.experts[i];
            const uint64_t cnt = static_cast<uint64_t>(std::max<int32_t>(1, e.tok_cnt));
            if (e.is_gpu_resident || e.is_t4_vram_cached) {
                plan.route[i] = kRouteGpuResident;
                plan.resident_indices.push_back(static_cast<int32_t>(i));
                ++plan.n_gpu_resident;
                if (e.is_t4_vram_cached && !e.is_gpu_resident) ++plan.n_t4_vram_hits;
                plan.resident_tok_hits += cnt;
            } else {
                cold_order.push_back(static_cast<int32_t>(i));
            }
        }
        plan.n_cold_total = static_cast<int32_t>(cold_order.size());

        // HeteroMoE Algorithm 1 Step 3: sort cold experts strictly by (tok_cnt DESC, local_exp ASC).
        std::sort(cold_order.begin(), cold_order.end(), [&](int32_t a, int32_t b) {
            const HeteroExpertInput& ea = d.experts[static_cast<size_t>(a)];
            const HeteroExpertInput& eb = d.experts[static_cast<size_t>(b)];
            if (ea.tok_cnt != eb.tok_cnt) return ea.tok_cnt > eb.tok_cnt;
            return ea.local_exp < eb.local_exp;
        });

        const bool    sidecar_avail = (d.sidecar_cpu_avail || d.sidecar_cuda_avail);
        const int32_t min_tok       = std::max<int32_t>(1, d.hetero_min_tok);
        const int32_t cap           = std::max<int32_t>(0, d.t4_vram_staging_cap);

        // Count eligible cold experts (`tok_cnt >= min_tok`).
        int32_t n_elig = 0;
        for (int32_t idx : cold_order) {
            if (d.experts[static_cast<size_t>(idx)].tok_cnt >= min_tok) ++n_elig;
        }
        plan.n_cold_eligible = n_elig;

        // Evaluate reference endpoints & HeteroMoE Algorithm 1 roofline optimum.
        plan.all_sidecar_ref = evaluate_roofline(d, cold_order, 0,
                                                 plan.n_gpu_resident, plan.resident_tok_hits);
        const int32_t max_m_all = std::min<int32_t>(plan.n_cold_total, cap);
        plan.all_promote_ref = evaluate_roofline(d, cold_order, max_m_all,
                                                 plan.n_gpu_resident, plan.resident_tok_hits);

        // Search m* in [0 .. min(n_elig, cap)] (HeteroMoE Eq. 1-2 + AdaOffload q in {0..64}/64).
        const int32_t m_search_hi = sidecar_avail ? std::min<int32_t>(n_elig, cap) : max_m_all;
        HeteroRooflinePoint best_pt = plan.all_sidecar_ref;
        for (int32_t m = 0; m <= m_search_hi; ++m) {
            const HeteroRooflinePoint cand =
                evaluate_roofline(d, cold_order, m, plan.n_gpu_resident, plan.resident_tok_hits);
            if (cand.makespan_us < best_pt.makespan_us) {
                best_pt = cand;
            }
        }
        plan.roofline_opt = best_pt;

        // AdaOffload (arXiv:2611.10219 Eq. 3): discrete offload fraction q* in {0/64 .. 64/64}.
        if (plan.n_cold_total > 0) {
            double best_q_mk = std::numeric_limits<double>::infinity();
            double best_q    = 0.0;
            for (int32_t qi = 0; qi <= 64; ++qi) {
                const double q = static_cast<double>(qi) / 64.0;
                const int32_t mq = std::clamp<int32_t>(
                    static_cast<int32_t>(std::llround(q * static_cast<double>(plan.n_cold_total))),
                    0, m_search_hi);
                const HeteroRooflinePoint pt =
                    evaluate_roofline(d, cold_order, mq, plan.n_gpu_resident, plan.resident_tok_hits);
                if (pt.makespan_us < best_q_mk) {
                    best_q_mk = pt.makespan_us;
                    best_q    = q;
                }
            }
            plan.adaoffload_q_opt = best_q;
        }

        // Choose final promotion count `m_chosen`.
        int32_t m_chosen = 0;
        if (!sidecar_avail) {
            // No sidecar available: promote up to VRAM staging cap; track any overflow.
            m_chosen = max_m_all;
        } else if (!d.hetero_enabled) {
            // Legacy toggle GX_V05_HETERO_MOE=0: keep all cold experts on async sidecar.
            m_chosen = 0;
        } else if (d.policy == HeteroPolicyMode::kRooflineOptimal) {
            m_chosen = best_pt.n_promoted;
        } else {
            // Deterministic threshold + VRAM staging cap (`cnt >= min_tok` up to `cap`).
            m_chosen = std::min<int32_t>(n_elig, cap);
        }

        for (int32_t pos = 0; pos < plan.n_cold_total; ++pos) {
            const int32_t idx = cold_order[static_cast<size_t>(pos)];
            const HeteroExpertInput& e = d.experts[static_cast<size_t>(idx)];
            const uint64_t cnt = static_cast<uint64_t>(std::max<int32_t>(1, e.tok_cnt));
            if (pos < m_chosen) {
                plan.route[static_cast<size_t>(idx)] = kRouteGpuPromote;
                plan.promote_indices.push_back(idx);
                ++plan.n_gpu_promote;
                plan.promoted_tok_hits += cnt;
            } else {
                plan.route[static_cast<size_t>(idx)] =
                    sidecar_avail ? kRouteAsyncSidecar : kRouteGpuPromote;
                if (sidecar_avail) {
                    plan.sidecar_indices.push_back(idx);
                    ++plan.n_async_sidecar;
                    plan.sidecar_tok_hits += cnt;
                } else {
                    plan.promote_indices.push_back(idx);
                    ++plan.n_gpu_promote;
                    plan.promoted_tok_hits += cnt;
                }
                if (e.tok_cnt >= min_tok) {
                    ++plan.n_staging_overflow;
                }
            }
        }

        plan.selected_roofline =
            evaluate_roofline(d, cold_order, m_chosen, plan.n_gpu_resident, plan.resident_tok_hits);
        if (plan.selected_roofline.makespan_us > 1e-6) {
            plan.speedup_vs_all_sidecar =
                plan.all_sidecar_ref.makespan_us / plan.selected_roofline.makespan_us;
        }
        return plan;
    }

private:
    gx::nvme_router::HardwareProfile prof_;
};

// ===========================================================================
// Part 4B.2 — Opt-In 3C Strictly Read-Only 2:1 Weighted Dual-NVMe Striper
//   (`--nvme-moe-secondary <path>`, disabled `nullptr` by default)
// ===========================================================================

enum class NvmeDriveTarget : uint8_t {
    kPrimary   = 0u,  // Crucial T710 Gen5x4 (weight 2)
    kSecondary = 1u,  // Opt-in read-only Gen4 secondary mirror (weight 1)
};

struct BlockDeviceInfo {
    bool        ok         = false;
    uint64_t    dev_id     = 0ULL;
    uint32_t    maj        = 0u;
    uint32_t    min        = 0u;
    std::string sys_node;    // Realpath of /sys/dev/block/<maj>:<min>
    std::string whole_disk;  // Physical whole-disk sysfs path (climbed past partition & dm slaves)
};

struct DualNvmeStriperStats {
    bool     secondary_active    = false;
    uint32_t primary_weight      = 2u;
    uint32_t secondary_weight    = 1u;
    uint64_t primary_reqs        = 0ULL;
    uint64_t secondary_reqs      = 0ULL;
    uint64_t primary_bytes       = 0ULL;
    uint64_t secondary_bytes     = 0ULL;
    uint64_t inflight_primary    = 0ULL;
    uint64_t inflight_secondary  = 0ULL;
    uint64_t bytes_written       = 0ULL;  // Permanently 0 (strict read-only mirror)
};

class DualNvmeReadOnlyStriper {
public:
    using DeviceResolverFn = std::function<BlockDeviceInfo(const std::string& path)>;

#if !defined(__HIP_DEVICE_COMPILE__) && defined(__linux__)
    static constexpr int kSecondaryOpenFlags = O_RDONLY | O_DIRECT;
    static constexpr int kForbiddenWriteFlags =
        O_WRONLY | O_RDWR | O_CREAT | O_TRUNC | O_APPEND;

    static_assert((kSecondaryOpenFlags & kForbiddenWriteFlags) == 0,
                  "DualNvmeReadOnlyStriper: secondary open flags MUST forbid all write flags");
    static_assert((kSecondaryOpenFlags & O_ACCMODE) == O_RDONLY,
                  "DualNvmeReadOnlyStriper: secondary access mode MUST be O_RDONLY");
    static_assert((kSecondaryOpenFlags & O_DIRECT) == O_DIRECT,
                  "DualNvmeReadOnlyStriper: secondary open flags MUST enforce O_DIRECT");
#else
    static constexpr int kSecondaryOpenFlags  = 0x00004000;  // O_RDONLY | O_DIRECT fallback bit
    static constexpr int kForbiddenWriteFlags = 0x00000643;  // WRONLY|RDWR|CREAT|TRUNC|APPEND
    static_assert((kSecondaryOpenFlags & kForbiddenWriteFlags) == 0,
                  "DualNvmeReadOnlyStriper: secondary open flags MUST forbid all write flags");
#endif

    static constexpr uint32_t kDefaultPrimaryWeight   = 2u;  // Gen5 Crucial T710
    static constexpr uint32_t kDefaultSecondaryWeight = 1u;  // Gen4 secondary mirror

    DualNvmeReadOnlyStriper(uint32_t primary_weight   = kDefaultPrimaryWeight,
                            uint32_t secondary_weight = kDefaultSecondaryWeight) noexcept
        : w_pri_(std::max<uint32_t>(1u, primary_weight)),
          w_sec_(std::max<uint32_t>(1u, secondary_weight)) {}

    ~DualNvmeReadOnlyStriper() {
        close_secondary();
    }

    DualNvmeReadOnlyStriper(const DualNvmeReadOnlyStriper&)            = delete;
    DualNvmeReadOnlyStriper& operator=(const DualNvmeReadOnlyStriper&) = delete;

    // Runtime open-flag safety check (forbids O_WRONLY, O_RDWR, O_CREAT, O_TRUNC, O_APPEND).
    static inline bool validate_readonly_open_flags(int flags, std::string& err_out) {
        if ((flags & kForbiddenWriteFlags) != 0) {
            err_out = "DualNvmeReadOnlyStriper: forbidden write/create/truncate/append flag requested";
            return false;
        }
#if !defined(__HIP_DEVICE_COMPILE__) && defined(__linux__)
        if ((flags & O_ACCMODE) != O_RDONLY) {
            err_out = "DualNvmeReadOnlyStriper: access mode is not O_RDONLY";
            return false;
        }
        if ((flags & O_DIRECT) == 0) {
            err_out = "DualNvmeReadOnlyStriper: O_DIRECT is required for secondary mirror";
            return false;
        }
#endif
        return true;
    }

    // Production dynamic block-device resolver via `stat().st_dev -> /sys/dev/block/<maj>:<min>`.
    // Strictly complies with GUARDRAILS §2.3 (zero hardcoded `nvme0n1`/`nvme1n1` device names!).
    static inline BlockDeviceInfo linux_resolve_block_device(const std::string& path) {
        BlockDeviceInfo info{};
#if !defined(__HIP_DEVICE_COMPILE__) && defined(__linux__)
        if (path.empty()) return info;
        struct stat st{};
        if (::stat(path.c_str(), &st) != 0) return info;
        info.dev_id = static_cast<uint64_t>(st.st_dev);
        info.maj    = static_cast<uint32_t>(major(st.st_dev));
        info.min    = static_cast<uint32_t>(minor(st.st_dev));
        if (info.maj == 0u) return info;  // Virtual/tmpfs/pseudo filesystem
        info.sys_node   = gx::nvme::resolve_block_node(st.st_dev);
        info.whole_disk = gx::nvme::resolve_block_disk(st.st_dev);
        info.ok         = !info.whole_disk.empty();
#else
        (void)path;
#endif
        return info;
    }

    static inline bool is_same_physical_disk(const BlockDeviceInfo& a,
                                             const BlockDeviceInfo& b) noexcept {
        if (!a.ok || !b.ok) return false;
        if (a.dev_id != 0ULL && a.dev_id == b.dev_id) return true;
        if (!a.sys_node.empty() && !b.sys_node.empty() && a.sys_node == b.sys_node) return true;
        if (!a.whole_disk.empty() && !b.whole_disk.empty() && a.whole_disk == b.whole_disk) return true;
        return false;
    }

    static inline bool has_dotdot_path_segment(const std::string& p) noexcept {
        size_t i = 0;
        while (i < p.size()) {
            while (i < p.size() && p[i] == '/') ++i;
            size_t j = i;
            while (j < p.size() && p[j] != '/') ++j;
            if (j - i == 2u && p[i] == '.' && p[i + 1u] == '.') return true;
            i = j;
        }
        return false;
    }

    // Validate secondary mirror path against primary and OS root/boot/efi physical whole-disks.
    // Returns true iff secondary is distinct from primary AND distinct from OS root disk (`/`).
    static inline bool validate_secondary_device_policy(
        const std::string& primary_path,
        const std::string& secondary_path,
        const DeviceResolverFn& resolver,
        std::string& err_out,
        BlockDeviceInfo* out_pri_info = nullptr,
        BlockDeviceInfo* out_sec_info = nullptr) {
        if (secondary_path.empty()) {
            err_out = "secondary path disabled (empty); using single-drive primary mode";
            return false;
        }
        if (primary_path.empty()) {
            err_out = "primary NVMe store path is empty";
            return false;
        }
        if (has_dotdot_path_segment(secondary_path)) {
            err_out = "refusing secondary mirror path containing '..': " + secondary_path;
            return false;
        }
        if (!resolver) {
            err_out = "missing block-device resolver";
            return false;
        }

        const BlockDeviceInfo pri = resolver(primary_path);
        if (!pri.ok || pri.maj == 0u || pri.whole_disk.empty()) {
            err_out = "failed to dynamically resolve primary physical block device: " + primary_path;
            return false;
        }
        const BlockDeviceInfo sec = resolver(secondary_path);
        if (!sec.ok || sec.maj == 0u || sec.whole_disk.empty()) {
            err_out = "secondary mirror unmounted or non-block device (falling back to primary): " +
                      secondary_path;
            return false;
        }
        const BlockDeviceInfo root = resolver("/");
        if (!root.ok || root.whole_disk.empty()) {
            err_out = "failed to dynamically resolve OS root '/' physical block device";
            return false;
        }

        if (out_pri_info) *out_pri_info = pri;
        if (out_sec_info) *out_sec_info = sec;

        // Reject if secondary resides on OS root physical whole-disk (`/`).
        if (is_same_physical_disk(sec, root)) {
            err_out = "refusing secondary mirror on OS root whole-disk (" + sec.whole_disk + ")";
            return false;
        }
        // Also guard /boot and /boot/efi if mounted on separate OS partitions/disks.
        const BlockDeviceInfo boot = resolver("/boot");
        if (boot.ok && is_same_physical_disk(sec, boot)) {
            err_out = "refusing secondary mirror on /boot whole-disk (" + sec.whole_disk + ")";
            return false;
        }
        const BlockDeviceInfo efi = resolver("/boot/efi");
        if (efi.ok && is_same_physical_disk(sec, efi)) {
            err_out = "refusing secondary mirror on /boot/efi whole-disk (" + sec.whole_disk + ")";
            return false;
        }
        // Reject if secondary resides on the SAME physical whole-disk as primary (no striping gain).
        if (is_same_physical_disk(sec, pri)) {
            err_out = "refusing secondary mirror on same physical whole-disk as primary (" +
                      sec.whole_disk + ")";
            return false;
        }
        return true;
    }

    // Configure striper policy with an injectable block-device resolver (does not call ::open;
    // used by unit tests or when binding an externally opened strictly-read-only fd).
    // Passing secondary_path == nullptr cleanly falls back to single-drive mode.
    bool configure_with_resolver(const char* primary_path,
                                 const char* secondary_path,
                                 const DeviceResolverFn& resolver,
                                 std::string& err_out,
                                 int requested_flags = kSecondaryOpenFlags) {
        std::lock_guard<std::mutex> lk(mu_);
        close_secondary_locked();
        secondary_active_ = false;
        err_out.clear();

        if (!validate_readonly_open_flags(requested_flags, err_out)) {
            return false;
        }
        if (secondary_path == nullptr || secondary_path[0] == '\0') {
            return false;  // Disabled by default -> clean single-drive fallback
        }
        const std::string pri_s = (primary_path != nullptr) ? std::string(primary_path) : std::string();
        const std::string sec_s(secondary_path);
        if (!validate_secondary_device_policy(pri_s, sec_s, resolver, err_out, &pri_dev_, &sec_dev_)) {
            return false;
        }
        secondary_path_   = sec_s;
        secondary_active_ = true;
        return true;
    }

    // Production open path: validates read-only flags & dynamic `/sys/dev/block/<maj>:<min>`
    // whole-disk separation, then opens the secondary mirror strictly with `O_RDONLY | O_DIRECT`.
    // Never creates, truncates, or writes to secondary; gracefully falls back to primary on any rejection.
    bool open_secondary_readonly(const char* primary_path,
                                 const char* secondary_path,
                                 std::string& err_out,
                                 int requested_flags = kSecondaryOpenFlags,
                                 const DeviceResolverFn& resolver = linux_resolve_block_device) {
        std::lock_guard<std::mutex> lk(mu_);
        close_secondary_locked();
        secondary_active_ = false;
        err_out.clear();

        if (!validate_readonly_open_flags(requested_flags, err_out)) {
            return false;
        }
        if (secondary_path == nullptr || secondary_path[0] == '\0') {
            return false;  // Opt-in disabled -> clean single-drive fallback
        }
        const std::string pri_s = (primary_path != nullptr) ? std::string(primary_path) : std::string();
        const std::string sec_s(secondary_path);
        if (!validate_secondary_device_policy(pri_s, sec_s, resolver, err_out, &pri_dev_, &sec_dev_)) {
            return false;
        }
#if !defined(__HIP_DEVICE_COMPILE__) && defined(__linux__)
        // Strictly O_RDONLY | O_DIRECT (compile-time & runtime checked above).
        const int fd = ::open(sec_s.c_str(), kSecondaryOpenFlags);
        if (fd < 0) {
            err_out = "O_RDONLY|O_DIRECT open failed on secondary mirror '" + sec_s +
                      "': " + std::strerror(errno) + " (falling back to primary)";
            return false;
        }
        secondary_fd_     = fd;
        secondary_path_   = sec_s;
        secondary_active_ = true;
        return true;
#else
        err_out = "DualNvmeReadOnlyStriper: Linux host required for ::open";
        return false;
#endif
    }

    void close_secondary() noexcept {
        std::lock_guard<std::mutex> lk(mu_);
        close_secondary_locked();
    }

    // 2:1 Weighted Least-Inflight Queue-Depth Striping:
    //   Selects argmin(inflight_bytes / weight) using exact 128-bit integer cross-multiplication
    //   (`inflight_pri * w_sec <= inflight_sec * w_pri`, deterministic tie-break to primary).
    //   Cleanly routes 100% of requests to primary when secondary is inactive.
    NvmeDriveTarget acquire_drive(uint64_t req_bytes) noexcept {
        std::lock_guard<std::mutex> lk(mu_);
        const uint64_t bytes = (req_bytes > 0ULL) ? req_bytes : 4096ULL;
        if (!secondary_active_) {
            inflight_pri_ += bytes;
            ++pri_reqs_;
            pri_bytes_ += bytes;
            return NvmeDriveTarget::kPrimary;
        }
        const unsigned __int128 pri_score =
            static_cast<unsigned __int128>(inflight_pri_) * static_cast<unsigned __int128>(w_sec_);
        const unsigned __int128 sec_score =
            static_cast<unsigned __int128>(inflight_sec_) * static_cast<unsigned __int128>(w_pri_);
        if (pri_score <= sec_score) {
            inflight_pri_ += bytes;
            ++pri_reqs_;
            pri_bytes_ += bytes;
            return NvmeDriveTarget::kPrimary;
        }
        inflight_sec_ += bytes;
        ++sec_reqs_;
        sec_bytes_ += bytes;
        return NvmeDriveTarget::kSecondary;
    }

    void release_drive(NvmeDriveTarget target, uint64_t req_bytes) noexcept {
        std::lock_guard<std::mutex> lk(mu_);
        const uint64_t bytes = (req_bytes > 0ULL) ? req_bytes : 4096ULL;
        if (target == NvmeDriveTarget::kPrimary) {
            inflight_pri_ = (inflight_pri_ >= bytes) ? (inflight_pri_ - bytes) : 0ULL;
        } else {
            inflight_sec_ = (inflight_sec_ >= bytes) ? (inflight_sec_ - bytes) : 0ULL;
        }
    }

    bool secondary_active() const noexcept {
        std::lock_guard<std::mutex> lk(mu_);
        return secondary_active_;
    }

    int secondary_fd() const noexcept {
        std::lock_guard<std::mutex> lk(mu_);
        return secondary_fd_;
    }

    // Permanently 0: secondary mirror is strictly read-only.
    static constexpr uint64_t bytes_written() noexcept { return 0ULL; }

    DualNvmeStriperStats stats() const noexcept {
        std::lock_guard<std::mutex> lk(mu_);
        DualNvmeStriperStats s{};
        s.secondary_active   = secondary_active_;
        s.primary_weight     = w_pri_;
        s.secondary_weight   = w_sec_;
        s.primary_reqs       = pri_reqs_;
        s.secondary_reqs     = sec_reqs_;
        s.primary_bytes      = pri_bytes_;
        s.secondary_bytes    = sec_bytes_;
        s.inflight_primary   = inflight_pri_;
        s.inflight_secondary = inflight_sec_;
        s.bytes_written      = 0ULL;
        return s;
    }

    void reset_counters() noexcept {
        std::lock_guard<std::mutex> lk(mu_);
        pri_reqs_     = 0ULL;
        sec_reqs_     = 0ULL;
        pri_bytes_    = 0ULL;
        sec_bytes_    = 0ULL;
        inflight_pri_ = 0ULL;
        inflight_sec_ = 0ULL;
    }

private:
    void close_secondary_locked() noexcept {
#if !defined(__HIP_DEVICE_COMPILE__) && defined(__linux__)
        if (secondary_fd_ >= 0) {
            ::close(secondary_fd_);
            secondary_fd_ = -1;
        }
#endif
        secondary_active_ = false;
        secondary_path_.clear();
    }

    mutable std::mutex mu_;
    uint32_t           w_pri_            = kDefaultPrimaryWeight;
    uint32_t           w_sec_            = kDefaultSecondaryWeight;
    bool               secondary_active_ = false;
    int                secondary_fd_     = -1;
    std::string        secondary_path_;
    BlockDeviceInfo    pri_dev_{};
    BlockDeviceInfo    sec_dev_{};
    uint64_t           inflight_pri_     = 0ULL;
    uint64_t           inflight_sec_     = 0ULL;
    uint64_t           pri_reqs_         = 0ULL;
    uint64_t           sec_reqs_         = 0ULL;
    uint64_t           pri_bytes_        = 0ULL;
    uint64_t           sec_bytes_        = 0ULL;
};

}  // namespace v05
}  // namespace gx
