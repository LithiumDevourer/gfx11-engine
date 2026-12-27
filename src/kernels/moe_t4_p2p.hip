// src/kernels/moe_t4_p2p.hip — Stage 6.5 Live Tier-4 NVMe-to-VRAM HipFile P2P Expert Streaming.
//
// Strictly Neon-authored, pre-certified by standalone microprobe tests/probe_nvme_moe_p2p.hip:
//   - Direct MTYPE_UC (hipDeviceMallocUncached, GUARDRAILS §1.17) compute (Mode A won 5/5 shapes
//     1.04x-1.20x over Copy+Cached -> 0 B cached staging copy, 0 extra copy kernel).
//   - Zero spills, 0 AMDGPUPromoteAlloca across all quant types (Q6_K 57 VGPR, Q5_K 57 VGPR,
//     Q4_K 44 VGPR, Q8_0 down 31 VGPR, 10,240/2,560 B static LDS -> 4 WGs/CU).
//   - Exact 0-ULP single-source gx::iqmoe::dot32_or_rt<T_EX>() + exact ascending router-rank
//     accumulation (0 bit diffs vs Tier-1 VRAM across T=1 and T=2..16).
//   - 100% HIP-graph & OwnDispatch safe (GX_KACQ() prologue; 0 extra graph nodes when --nvme-moe
//     is OFF; 0 B extra VRAM when OFF; 0 B added to gx::tp2::Args).
//   - Branch B strict HipFile AIS P2P (n_posix_reads == 0, 11.1-13.86 GB/s dual-GPU) with
//     seamless Branch A IoUringBounceTransport Path-2 fallback when GX_NVME_MOE_FORCE_URING=1 or
//     when a single layer exceeds slot_cap.
#pragma once

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include "kernels/kacq_s50.cuh"
#include "kernels/iq_moe_dot.hip"
#include "loader/tp2_q2_loader.hpp"
#include "serve/nvme_transport.hpp"
#include "serve/ostinato_makespan_router.hpp"

namespace gx {
namespace nvmemoe {

static constexpr int kT4Embd    = gx::ActiveSpec::kEmbd;
static constexpr int kT4Ffn     = gx::ActiveSpec::kFfn;
static constexpr int kT4TopK    = gx::ActiveSpec::kTopK;
static constexpr int kT4MaxT    = (kT4Embd <= 2048) ? 16 : 8;
static constexpr int kMaxT4Slots = 32;

struct T4SlotDesc {
    uint64_t vram_off;
    uint32_t gate_off;
    uint32_t up_off;
    uint32_t down_off;
    uint32_t gate_rb;
    uint32_t up_rb;
    uint32_t down_rb;
    uint32_t gate_type;
    uint32_t up_type;
    uint32_t down_type;
    uint32_t tok_mask;
    uint32_t pad0;
    float    w[kT4MaxT];
};

// Mapped coherent host<->GPU descriptor updated by CPU worker BEFORE ack_epoch release.
struct alignas(64) T4Ring {
    uint32_t   n4;
    uint32_t   T;
    uint32_t   overwrite_cold_out;
    uint32_t   pad0;
    int16_t    by_slot[kT4MaxT][kT4TopK];
    T4SlotDesc slot[kMaxT4Slots];
};

#if defined(__HIPCC__)

__device__ __forceinline__ float t4_silu_f(float x) {
    return x * (1.0f / (1.0f + __expf(-x)));
}

// Zero-spill, 0-ULP gate+up+SwiGLU directly from MTYPE_UC P2P staging ring.
// Static LDS: 10,240 B (QFN) / 8,192 B (35B) <= 16 KB -> 4 WGs/CU, 0 PromoteAlloca.
template <int T_EX>
__global__ void __launch_bounds__(256, 4)
k_t4_gu(const T4Ring* __restrict__ ring, const uint8_t* __restrict__ vram_base,
        const uint32_t* __restrict__ pending_ep, const float* __restrict__ mixed_t,
        float* __restrict__ hbuf_t4) {
    GX_KACQ();
    if (!pending_ep || *pending_ep == 0u) return;
    const uint32_t k  = (uint32_t)blockIdx.y;
    const uint32_t n4 = ring->n4;
    if (k >= n4) return;

    const uint32_t mask = ring->slot[k].tok_mask;
    if (mask == 0u) return;

    __shared__ __align__(16) float smX[kT4Embd];
    const int tid  = (int)threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int r    = (int)blockIdx.x * 8 + wid;

    const uint8_t* ex  = vram_base + ring->slot[k].vram_off;
    const uint8_t* bg  = ex + ring->slot[k].gate_off;
    const uint8_t* bu  = ex + ring->slot[k].up_off;
    const int64_t  rbg = (int64_t)ring->slot[k].gate_rb;
    const int64_t  rbu = (int64_t)ring->slot[k].up_rb;
    const int      gt  = (int)ring->slot[k].gate_type;
    const int      ut  = (int)ring->slot[k].up_type;
    const int64_t  nbs = kT4Embd >> 5;

    for (uint32_t m = mask; m != 0u; m &= (m - 1u)) {
        const int t = __ffs((int)m) - 1;
        const float4* src4 = reinterpret_cast<const float4*>(mixed_t + (size_t)t * kT4Embd);
        float4* dst4 = reinterpret_cast<float4*>(smX);
#pragma unroll
        for (int i = tid; i < (kT4Embd >> 2); i += 256) dst4[i] = src4[i];
        __syncthreads();

        if (r < kT4Ffn) {
            const uint8_t* row_g = bg + (int64_t)r * rbg;
            const uint8_t* row_u = bu + (int64_t)r * rbu;
            float ag = 0.0f, au = 0.0f;
            for (int64_t sb = lane; sb < nbs; sb += 32) {
                ag += gx::iqmoe::dot32_or_rt<T_EX>(row_g, sb, gt, smX);
                au += gx::iqmoe::dot32_or_rt<T_EX>(row_u, sb, ut, smX);
            }
            ag = gx::iqmoe::warp_sum(ag);
            au = gx::iqmoe::warp_sum(au);
            if (lane == 0) {
                hbuf_t4[((size_t)k * kT4MaxT + (size_t)t) * kT4Ffn + (size_t)r] = t4_silu_f(ag) * au;
            }
        }
        __syncthreads();
    }
}

// Zero-spill, 0-ULP down projection + exact ascending router-rank accumulation into cold_out.
// Static LDS: 2,560 B (QFN) / 2,048 B (35B) <= 16 KB -> 4 WGs/CU, 0 PromoteAlloca.
template <int T_EX>
__global__ void __launch_bounds__(256, 4)
k_t4_down_add(const T4Ring* __restrict__ ring, const uint8_t* __restrict__ vram_base,
              const uint32_t* __restrict__ pending_ep, const float* __restrict__ hbuf_t4,
              float* __restrict__ cold_out) {
    GX_KACQ();
    if (!pending_ep || *pending_ep == 0u) return;
    const uint32_t n4 = ring->n4;
    if (n4 == 0u) return;
    const uint32_t t = (uint32_t)blockIdx.y;
    if (t >= ring->T) return;

    __shared__ __align__(16) float smH[kT4Ffn];
    const int tid  = (int)threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int r    = (int)blockIdx.x * 8 + wid;
    const int64_t nbs = kT4Ffn >> 5;

    float acc = 0.0f;
    bool any = false;
    for (int j = 0; j < kT4TopK; ++j) {
        const int k = (int)ring->by_slot[t][j];
        if (k < 0) continue;
        any = true;
        const float4* hs4 = reinterpret_cast<const float4*>(
            hbuf_t4 + ((size_t)k * kT4MaxT + (size_t)t) * kT4Ffn);
        float4* sm4 = reinterpret_cast<float4*>(smH);
        for (int i = tid; i < (kT4Ffn >> 2); i += 256) sm4[i] = hs4[i];
        __syncthreads();

        if (r < kT4Embd) {
            const uint8_t* row_d = vram_base + ring->slot[k].vram_off + ring->slot[k].down_off +
                                   (int64_t)r * (int64_t)ring->slot[k].down_rb;
            const int dt = (int)ring->slot[k].down_type;
            float a = 0.0f;
            for (int64_t sb = lane; sb < nbs; sb += 32) {
                a += gx::iqmoe::dot32_or_rt<T_EX>(row_d, sb, dt, smH);
            }
            acc = fmaf(ring->slot[k].w[t], gx::iqmoe::warp_sum(a), acc);
        }
        __syncthreads();
    }
    if (r < kT4Embd && lane == 0) {
        float* dst = cold_out + (size_t)t * kT4Embd + (size_t)r;
        if (ring->overwrite_cold_out) {
            *dst = acc;
        } else if (any) {
            *dst += acc;
        }
    }
}

static inline void launch_t4_moe(int gt, int ut, int dt,
                                 const T4Ring* t4_ring, const uint8_t* vram_uc,
                                 float* hbuf_t4, uint32_t cap,
                                 const uint32_t* pending_ep,
                                 const float* mixed_t, float* cold_out,
                                 int T, hipStream_t s) {
    if (!t4_ring || !vram_uc || !hbuf_t4 || cap == 0u || T <= 0) return;
    const dim3 g_gu((unsigned)((kT4Ffn + 7) / 8), cap);
    const int t_gu = (gt == ut) ? gt : 0;
    switch (t_gu) {
        case (int)gx::kT_Q6_K:   k_t4_gu<(int)gx::kT_Q6_K>  <<<g_gu, 256, 0, s>>>(t4_ring, vram_uc, pending_ep, mixed_t, hbuf_t4); break;
        case (int)gx::kT_Q5_K:   k_t4_gu<(int)gx::kT_Q5_K>  <<<g_gu, 256, 0, s>>>(t4_ring, vram_uc, pending_ep, mixed_t, hbuf_t4); break;
        case (int)gx::kT_Q4_K:   k_t4_gu<(int)gx::kT_Q4_K>  <<<g_gu, 256, 0, s>>>(t4_ring, vram_uc, pending_ep, mixed_t, hbuf_t4); break;
        case (int)gx::kT_Q8_0:   k_t4_gu<(int)gx::kT_Q8_0>  <<<g_gu, 256, 0, s>>>(t4_ring, vram_uc, pending_ep, mixed_t, hbuf_t4); break;
        case (int)gx::kT_IQ3_S:  k_t4_gu<(int)gx::kT_IQ3_S> <<<g_gu, 256, 0, s>>>(t4_ring, vram_uc, pending_ep, mixed_t, hbuf_t4); break;
        case (int)gx::kT_IQ4_XS: k_t4_gu<(int)gx::kT_IQ4_XS><<<g_gu, 256, 0, s>>>(t4_ring, vram_uc, pending_ep, mixed_t, hbuf_t4); break;
        default:                 k_t4_gu<0>                 <<<g_gu, 256, 0, s>>>(t4_ring, vram_uc, pending_ep, mixed_t, hbuf_t4); break;
    }
    const dim3 g_dn((unsigned)((kT4Embd + 7) / 8), (unsigned)T);
    switch (dt) {
        case (int)gx::kT_Q8_0:   k_t4_down_add<(int)gx::kT_Q8_0>  <<<g_dn, 256, 0, s>>>(t4_ring, vram_uc, pending_ep, hbuf_t4, cold_out); break;
        case (int)gx::kT_Q5_1:   k_t4_down_add<(int)gx::kT_Q5_1>  <<<g_dn, 256, 0, s>>>(t4_ring, vram_uc, pending_ep, hbuf_t4, cold_out); break;
        case (int)gx::kT_IQ4_NL: k_t4_down_add<(int)gx::kT_IQ4_NL><<<g_dn, 256, 0, s>>>(t4_ring, vram_uc, pending_ep, hbuf_t4, cold_out); break;
        case (int)gx::kT_Q4_K:   k_t4_down_add<(int)gx::kT_Q4_K>  <<<g_dn, 256, 0, s>>>(t4_ring, vram_uc, pending_ep, hbuf_t4, cold_out); break;
        case (int)gx::kT_Q5_K:   k_t4_down_add<(int)gx::kT_Q5_K>  <<<g_dn, 256, 0, s>>>(t4_ring, vram_uc, pending_ep, hbuf_t4, cold_out); break;
        case (int)gx::kT_Q6_K:   k_t4_down_add<(int)gx::kT_Q6_K>  <<<g_dn, 256, 0, s>>>(t4_ring, vram_uc, pending_ep, hbuf_t4, cold_out); break;
        default:                 k_t4_down_add<0>                 <<<g_dn, 256, 0, s>>>(t4_ring, vram_uc, pending_ep, hbuf_t4, cold_out); break;
    }
}

#endif  // __HIPCC__

// ============================================================================================
// HOST-SIDE TIER-4 NVMe-TO-VRAM P2P RUNTIME BRIDGE (HIP Dual-Pass Safe)
// ============================================================================================
#if !defined(__HIP_DEVICE_COMPILE__) && defined(__linux__)

struct T4TaskReq {
    int32_t  nvme_slot = -1;
    uint32_t orig_u    = 0;
    uint32_t tok_mask  = 0;
    float    w[kT4MaxT];
    uint8_t  rank_plus1[kT4MaxT];
};

class NvmeMoeBridge {
public:
    struct CardState {
        int                              dev = 0;
        gx::nvme::NvmeExpertStore        store;
        gx::nvme::hipfile_abi::Handle    fh = nullptr;
        gx::nvme::hipfile_abi::BatchHandle bh = nullptr;
        std::unique_ptr<gx::nvme::IoUringBounceTransport> uring_tr;
        gx::nvme_router::OstinatoMakespanRouter router;
        uint8_t*                         d_vram_uc = nullptr;  // hipDeviceMallocUncached (§1.17)
        float*                           d_hbuf    = nullptr;
        T4Ring*                          h_ring    = nullptr;  // mapped coherent host
        size_t                           vram_bytes = 0;
        uint64_t                         slot_stride = 0;
        uint32_t                         slot_cap = 0;
        uint64_t                         layer_mask = 0;
        bool                             p2p_active = false;
        bool                             uring_active = false;
        uint32_t                         n_experts = 0;
        std::string                      store_path;
        // Telemetry
        std::atomic<uint64_t>            p2p_calls{0};
        std::atomic<uint64_t>            p2p_experts{0};
        std::atomic<uint64_t>            p2p_bytes{0};
        std::atomic<uint64_t>            p2p_io_ns{0};
        std::atomic<uint64_t>            p2_experts{0};
        std::atomic<uint64_t>            p2_bytes{0};
        std::atomic<uint64_t>            io_errors{0};
    };

    CardState card[2];
    bool      active_ = false;
    bool      drv_acquired_ = false;
    uint64_t  nvfs_rd_start_ = 0;
    uint64_t  posix_rd_start_ = 0;
    mutable bool stats_printed_ = false;

    static inline uint64_t mono_ns() noexcept {
        struct timespec ts;
        clock_gettime(CLOCK_MONOTONIC_RAW, &ts);
        return (uint64_t)ts.tv_sec * 1000000000ull + (uint64_t)ts.tv_nsec;
    }

    static inline bool force_uring_mode() noexcept {
        const char* e = std::getenv("GX_NVME_MOE_FORCE_URING");
        return (e && e[0] == '1');
    }

    static inline int env_slot_cap_override() noexcept {
        const char* e = std::getenv("GX_NVME_MOE_SLOTS");
        if (!e || !*e) return 0;
        const int v = std::atoi(e);
        if (v < 1) return 0;
        return (v > kMaxT4Slots) ? kMaxT4Slots : v;
    }

    static inline uint64_t fnv1a_step(uint64_t h, uint64_t v) noexcept {
        h ^= v;
        h *= 1099511628211ull;
        return h;
    }

    inline bool enabled() const noexcept { return active_; }

    // Open or pack one rank's Tier-4 store, allocate hipDeviceMallocUncached P2P staging ring,
    // register with HipFileSharedDriver (or fallback to IoUringBounceTransport).
    bool init_card(int r, int dev, const std::string& dir, const std::string& filename,
                   const gx::nvme::NvmeStoreModelMeta& meta,
                   const std::vector<gx::nvme::ExpertWriteSpec>& specs,
                   bool force_rebuild, double t4_frac, std::string& err_out) {
        if (r < 0 || r >= 2) { err_out = "invalid rank"; return false; }
        CardState& C = card[r];
        C.dev = dev;
        C.n_experts = (uint32_t)specs.size();
        if (specs.empty()) return true;

        const std::string path = dir + "/" + filename;
        C.store_path = path;

        // Try reusing an existing verified .gxnvme store file first.
        bool reused = false;
        if (!force_rebuild) {
            std::string oerr;
            if (C.store.open(path, /*require_odirect=*/true, oerr)) {
                const auto& h = C.store.header();
                bool ok = (h.rank == meta.rank && h.n_layers == meta.n_layers &&
                           h.n_loc_exp == meta.n_loc_exp && h.embd == meta.embd &&
                           h.moe_inter == meta.moe_inter && h.n_experts == (uint32_t)specs.size());
                if (ok) {
                    for (const auto& s : specs) {
                        const auto* d = C.store.find(s.layer, s.local_exp);
                        if (!d || d->gate_bytes != s.gate_bytes || d->up_bytes != s.up_bytes ||
                            d->down_bytes != s.down_bytes || d->gate_type != s.gate_type ||
                            d->up_type != s.up_type || d->down_type != s.down_type) {
                            ok = false;
                            break;
                        }
                    }
                }
                if (ok) {
                    reused = true;
                } else {
                    C.store.close();
                }
            }
        }

        if (!reused) {
            const uint64_t t0 = mono_ns();
            if (!gx::nvme::NvmeExpertStoreWriter::write_store(
                    dir, filename, meta, specs, /*compute_crc=*/false,
                    /*allow_tmp_selftest=*/false, err_out)) {
                return false;
            }
            const double sec = (double)(mono_ns() - t0) * 1e-9;
            if (!C.store.open(path, /*require_odirect=*/true, err_out)) {
                return false;
            }
            std::printf("  [nvme-moe] rank %d packed %u Tier-4 experts (%.2f GiB) -> %s in %.2f s\n",
                        r, (unsigned)specs.size(), (double)C.store.file_size() / 1073741824.0,
                        path.c_str(), sec);
        } else {
            std::printf("  [nvme-moe] rank %d reused cached Tier-4 store %s (%u experts, %.2f GiB)\n",
                        r, path.c_str(), (unsigned)specs.size(),
                        (double)C.store.file_size() / 1073741824.0);
        }

        C.slot_stride = C.store.max_aligned_bytes();
        const int ovr = env_slot_cap_override();
        uint32_t want_cap = (ovr > 0) ? (uint32_t)ovr : ((t4_frac > 0.35) ? 32u : 16u);
        if (want_cap > (uint32_t)kMaxT4Slots) want_cap = (uint32_t)kMaxT4Slots;
        if (want_cap > C.n_experts) want_cap = C.n_experts;
        if (want_cap < 1u) want_cap = 1u;

        // Build per-card layer_mask.
        C.layer_mask = 0ull;
        for (const auto& s : specs) {
            if (s.layer < 64u) C.layer_mask |= (1ull << s.layer);
        }

        // Initialize Branch B HipFile strict AIS P2P into hipDeviceMallocUncached (GUARDRAILS §1.17).
        const bool want_p2p = !force_uring_mode();
        if (want_p2p) {
            auto& drv = gx::nvme::shared_hipfile_driver();
            std::string herr;
            if (!drv_acquired_) {
                if (drv.acquire(herr)) {
                    drv_acquired_ = true;
                    (void)drv.get_l3_read_stats(nvfs_rd_start_, posix_rd_start_);
                } else {
                    std::fprintf(stderr, "WARN: [nvme-moe] HipFile driver unavailable (%s); using io_uring Path-2\n",
                                 herr.c_str());
                }
            }
            if (drv_acquired_) {
                hipError_t he = hipSetDevice(dev);
                if (he == hipSuccess) {
                    // Allocate MTYPE_UC VRAM staging ring, stepping down cap if VRAM is tight.
                    while (want_cap >= 4u) {
                        const size_t bytes = (size_t)want_cap * (size_t)C.slot_stride;
                        if (hipExtMallocWithFlags((void**)&C.d_vram_uc, bytes, hipDeviceMallocUncached) == hipSuccess &&
                            C.d_vram_uc != nullptr) {
                            C.vram_bytes = bytes;
                            C.slot_cap = want_cap;
                            break;
                        }
                        (void)hipGetLastError();
                        C.d_vram_uc = nullptr;
                        want_cap >>= 1;
                    }
                    if (!C.d_vram_uc) {
                        const size_t bytes = (size_t)C.slot_stride;
                        if (hipExtMallocWithFlags((void**)&C.d_vram_uc, bytes, hipDeviceMallocUncached) == hipSuccess &&
                            C.d_vram_uc != nullptr) {
                            C.vram_bytes = bytes;
                            C.slot_cap = 1u;
                        } else {
                            (void)hipGetLastError();
                        }
                    }
                    if (C.d_vram_uc) {
                        const size_t hb_bytes = (size_t)C.slot_cap * (size_t)kT4MaxT * (size_t)kT4Ffn * sizeof(float);
                        if (hipMalloc((void**)&C.d_hbuf, hb_bytes) != hipSuccess ||
                            hipHostMalloc((void**)&C.h_ring, sizeof(T4Ring),
                                          hipHostMallocPortable | hipHostMallocMapped | hipHostMallocCoherent) != hipSuccess) {
                            (void)hipGetLastError();
                            if (C.d_hbuf) { (void)hipFree(C.d_hbuf); C.d_hbuf = nullptr; }
                            if (C.h_ring) { (void)hipHostFree(C.h_ring); C.h_ring = nullptr; }
                            (void)hipFree(C.d_vram_uc); C.d_vram_uc = nullptr; C.vram_bytes = 0; C.slot_cap = 0;
                        } else {
                            std::memset(C.h_ring, 0, sizeof(T4Ring));
                            if (drv.register_fd(C.store.fd(), C.fh, herr) &&
                                drv.register_vram(C.d_vram_uc, C.vram_bytes, herr) &&
                                drv.create_batch(64u, C.bh)) {
                                C.p2p_active = true;
                            } else {
                                std::fprintf(stderr, "WARN: [nvme-moe] rank %d HipFile registration failed (%s); falling back to io_uring\n",
                                             r, herr.c_str());
                                if (C.bh) { drv.destroy_batch(C.bh); C.bh = nullptr; }
                                if (C.fh) { drv.deregister_fd(C.fh); C.fh = nullptr; }
                                drv.deregister_vram(C.d_vram_uc);
                                (void)hipHostFree(C.h_ring); C.h_ring = nullptr;
                                (void)hipFree(C.d_hbuf); C.d_hbuf = nullptr;
                                (void)hipFree(C.d_vram_uc); C.d_vram_uc = nullptr;
                                C.vram_bytes = 0; C.slot_cap = 0;
                            }
                        }
                    }
                }
            }
        }

        if (!C.p2p_active) {
            if (!ensure_uring(C, err_out)) {
                return false;
            }
        }

        auto prof = C.p2p_active ? gx::nvme_router::HardwareProfile::default_backend_b_p2p()
                                 : gx::nvme_router::HardwareProfile::default_backend_a_bounce(false);
        prof.max_p1_staging_experts = C.p2p_active ? (int)C.slot_cap : 0;
        prof.force_policy = C.p2p_active ? 1 : 2;  // 0-ULP T=1 == T=8 parity lock (Path 1 P2P up to slot_cap)
        C.router.set_profile(prof);

        std::printf("  [nvme-moe] rank %d ready: mode=%s  t4_experts=%u  p2p_slots=%u (%.1f MiB MTYPE_UC VRAM)  path2_uring=%s\n",
                    r, C.p2p_active ? "HipFile-P2P-Direct" : "io_uring-Bounce-CPU",
                    C.n_experts, C.slot_cap, (double)C.vram_bytes / 1048576.0,
                    C.uring_active ? "active" : "lazy");
        return true;
    }

    bool ensure_uring(CardState& C, std::string& err_out) {
        if (C.uring_active && C.uring_tr) return true;
        if (!C.store.is_open()) { err_out = "store not open"; return false; }
        gx::nvme::IoUringBounceConfig ucfg{};
        ucfg.num_slots        = 32u;
        ucfg.slot_bytes       = std::max<size_t>((size_t)C.slot_stride, 4u << 20);
        ucfg.chunk_bytes      = 512u * 1024u;
        ucfg.enable_sqpoll    = false;
        ucfg.register_buffers = true;
        auto tr = std::make_unique<gx::nvme::IoUringBounceTransport>(ucfg);
        if (!tr->open_store(C.store.fd(), C.store.file_size(), err_out)) {
            return false;
        }
        C.uring_tr = std::move(tr);
        C.uring_active = true;
        return true;
    }

    void mark_active() noexcept {
        active_ = (card[0].n_experts > 0u || card[1].n_experts > 0u);
        stats_printed_ = false;
    }

    // Populate T4Ring + issue synchronous HipFile P2P batch read into GPU `r`'s MTYPE_UC ring.
    // Called from the claiming CpuMoePool worker thread CONCURRENTLY with Tier-3 AVX-512 & Tier-2 CUDA.
    // Returns 0 on success, non-zero error code on I/O failure.
    int stage_p2p_sync(int r, uint32_t T, bool overwrite_cold_out,
                       const T4TaskReq* tasks, int n_tasks) {
        if (r < 0 || r >= 2) return EINVAL;
        CardState& C = card[r];
        if (!C.p2p_active || !C.h_ring || !C.d_vram_uc || n_tasks <= 0) {
            if (C.h_ring) C.h_ring->n4 = 0u;
            return (n_tasks <= 0) ? 0 : ENODEV;
        }
        if ((uint32_t)n_tasks > C.slot_cap) return EOVERFLOW;

        gx::nvme::CoalescedRun runs[kMaxT4Slots];
        int64_t dev_offs[kMaxT4Slots];
        uint64_t total_bytes = 0u;

        T4Ring& R = *C.h_ring;
        R.T = T;
        R.overwrite_cold_out = overwrite_cold_out ? 1u : 0u;
        for (uint32_t t = 0u; t < T; ++t) {
            for (int j = 0; j < kT4TopK; ++j) R.by_slot[t][j] = (int16_t)-1;
        }

        for (int k = 0; k < n_tasks; ++k) {
            const auto* d = C.store.desc_at(tasks[k].nvme_slot);
            if (!d) {
                R.n4 = 0u;
                C.io_errors.fetch_add(1ull, std::memory_order_relaxed);
                return EINVAL;
            }
            const uint64_t voff = (uint64_t)k * C.slot_stride;
            T4SlotDesc& sd = R.slot[k];
            sd.vram_off  = voff;
            sd.gate_off  = d->gate_off;
            sd.up_off    = d->up_off;
            sd.down_off  = d->down_off;
            sd.gate_rb   = d->gate_rb;
            sd.up_rb     = d->up_rb;
            sd.down_rb   = d->down_rb;
            sd.gate_type = d->gate_type;
            sd.up_type   = d->up_type;
            sd.down_type = d->down_type;
            sd.tok_mask  = tasks[k].tok_mask;
            sd.pad0      = 0u;
            for (uint32_t t = 0u; t < T; ++t) {
                sd.w[t] = tasks[k].w[t];
                const uint8_t rp1 = tasks[k].rank_plus1[t];
                if (rp1 > 0u && (int)(rp1 - 1u) < kT4TopK) {
                    R.by_slot[t][rp1 - 1u] = (int16_t)k;
                }
            }
            runs[k] = gx::nvme::CoalescedRun{};
            runs[k].start_page  = (uint32_t)(d->file_off / gx::nvme::kAlignBytes);
            runs[k].num_pages   = (uint32_t)(d->aligned_bytes / gx::nvme::kAlignBytes);
            runs[k].valid_pages = runs[k].num_pages;
            dev_offs[k] = (int64_t)voff;
            total_bytes += d->aligned_bytes;
        }

        auto& arb = gx::nvme::shared_nvme_arbiter();
        arb.begin_moe((uint32_t)n_tasks);
        (void)hipSetDevice(C.dev);
        const uint64_t t0 = mono_ns();
        int io_err = 0;
        const bool ok = gx::nvme::shared_hipfile_driver().batch_read_runs(
            C.bh, 64u, C.fh, 0ull, runs, (size_t)n_tasks,
            gx::nvme::kAlignBytes, C.d_vram_uc, dev_offs, io_err);
        const uint64_t dt = mono_ns() - t0;
        arb.end_moe((uint32_t)n_tasks, ok ? total_bytes : 0ull);

        if (!ok) {
            R.n4 = 0u;
            C.io_errors.fetch_add(1ull, std::memory_order_relaxed);
            return io_err ? io_err : EIO;
        }
        R.n4 = (uint32_t)n_tasks;
        C.p2p_calls.fetch_add(1ull, std::memory_order_relaxed);
        C.p2p_experts.fetch_add((uint64_t)n_tasks, std::memory_order_relaxed);
        C.p2p_bytes.fetch_add(total_bytes, std::memory_order_relaxed);
        C.p2p_io_ns.fetch_add(dt, std::memory_order_relaxed);
        return 0;
    }

    // Path-2 io_uring bounce read into plain anon RAM (used for Branch A fallback or n_t4 > slot_cap).
    bool read_path2_batch(int r, const int32_t* nvme_slots, int n_p2,
                          const uint8_t** out_g, const uint8_t** out_u, const uint8_t** out_d,
                          int32_t* out_bslots) {
        if (r < 0 || r >= 2 || n_p2 <= 0) return true;
        CardState& C = card[r];
        if (!C.uring_active) {
            std::string uerr;
            if (!ensure_uring(C, uerr)) {
                C.io_errors.fetch_add(1ull, std::memory_order_relaxed);
                return false;
            }
        }
        std::vector<gx::nvme::NvmeReadReq> reqs((size_t)n_p2);
        for (int i = 0; i < n_p2; ++i) {
            reqs[(size_t)i] = C.store.make_read_req(nvme_slots[i], (uint64_t)(i + 1), (uint64_t)i, r);
            out_bslots[i] = -1;
            out_g[i] = out_u[i] = out_d[i] = nullptr;
        }
        auto& arb = gx::nvme::shared_nvme_arbiter();
        arb.begin_moe((uint32_t)n_p2);
        int err = 0;
        int sub = 0;
        while (sub < n_p2) {
            const int s = C.uring_tr->submit_batch(reqs.data() + sub, n_p2 - sub, err);
            if (s < 0) { arb.end_moe((uint32_t)n_p2, 0ull); C.io_errors.fetch_add(1ull, std::memory_order_relaxed); return false; }
            if (s == 0) break;
            sub += s;
        }
        std::vector<gx::nvme::NvmeReadCompletion> comps((size_t)n_p2);
        int got = 0;
        uint64_t bytes = 0;
        bool ok = (sub == n_p2);
        while (got < sub) {
            const int n = C.uring_tr->poll_completions(comps.data() + got, sub - got, 1, err);
            if (n < 0) { ok = false; break; }
            got += n;
        }
        for (int i = 0; i < got; ++i) {
            const auto& cm = comps[(size_t)i];
            const int idx = (int)cm.user_tag;
            if (idx >= 0 && idx < n_p2 && cm.err_no == 0 && cm.host_ptr) {
                const auto* desc = C.store.desc_at(nvme_slots[idx]);
                const uint8_t* base = static_cast<const uint8_t*>(cm.host_ptr);
                out_g[idx] = base + desc->gate_off;
                out_u[idx] = base + desc->up_off;
                out_d[idx] = base + desc->down_off;
                out_bslots[idx] = cm.slot_idx;
                bytes += cm.bytes_read;
            } else {
                if (cm.slot_idx >= 0) C.uring_tr->release_slot(cm.slot_idx);
                ok = false;
            }
        }
        arb.end_moe((uint32_t)n_p2, bytes);
        if (ok) {
            C.p2_experts.fetch_add((uint64_t)n_p2, std::memory_order_relaxed);
            C.p2_bytes.fetch_add(bytes, std::memory_order_relaxed);
        } else {
            for (int i = 0; i < n_p2; ++i) {
                if (out_bslots[i] >= 0) { C.uring_tr->release_slot(out_bslots[i]); out_bslots[i] = -1; }
            }
            C.io_errors.fetch_add(1ull, std::memory_order_relaxed);
        }
        return ok;
    }

    inline void release_path2_slot(int r, int32_t bslot) {
        if (r >= 0 && r < 2 && bslot >= 0 && card[r].uring_active && card[r].uring_tr) {
            card[r].uring_tr->release_slot(bslot);
        }
    }

    void print_stats(const char* tag) const {
        if (!active_ || stats_printed_) return;
        uint64_t tot_calls = 0, tot_p2p_e = 0, tot_p2p_b = 0, tot_ns = 0, tot_p2_e = 0, tot_err = 0;
        uint32_t tot_nexp = 0;
        for (int r = 0; r < 2; ++r) {
            tot_nexp  += card[r].n_experts;
            tot_calls += card[r].p2p_calls.load(std::memory_order_relaxed);
            tot_p2p_e += card[r].p2p_experts.load(std::memory_order_relaxed);
            tot_p2p_b += card[r].p2p_bytes.load(std::memory_order_relaxed);
            tot_ns    += card[r].p2p_io_ns.load(std::memory_order_relaxed);
            tot_p2_e  += card[r].p2_experts.load(std::memory_order_relaxed);
            tot_err   += card[r].io_errors.load(std::memory_order_relaxed);
        }
        uint64_t nvfs_now = nvfs_rd_start_, posix_now = posix_rd_start_;
        if (drv_acquired_) {
            (void)gx::nvme::shared_hipfile_driver().get_l3_read_stats(nvfs_now, posix_now);
        }
        const uint64_t d_nvfs  = (nvfs_now >= nvfs_rd_start_) ? (nvfs_now - nvfs_rd_start_) : 0ull;
        const uint64_t d_posix = (posix_now >= posix_rd_start_) ? (posix_now - posix_rd_start_) : 0ull;
        const double gb_s = (tot_ns > 0u) ? ((double)tot_p2p_b / (double)tot_ns) : 0.0;
        const double avg_us = (tot_calls > 0u) ? ((double)tot_ns / (1000.0 * (double)tot_calls)) : 0.0;
        std::printf("[nvme-moe] (%s) t4_experts=%u  p2p_calls=%llu  p2p_exps=%llu (%.2f GiB, %.2f GB/s, %.1f us/call)  p2_uring_exps=%llu  nvfs_rd=%llu  posix_rd=%llu  io_err=%llu\n",
                    tag ? tag : "exit", tot_nexp,
                    (unsigned long long)tot_calls, (unsigned long long)tot_p2p_e,
                    (double)tot_p2p_b / 1073741824.0, gb_s, avg_us,
                    (unsigned long long)tot_p2_e,
                    (unsigned long long)d_nvfs, (unsigned long long)d_posix,
                    (unsigned long long)tot_err);
        stats_printed_ = true;
    }

    void shutdown() {
        if (!active_ && !drv_acquired_) return;
        print_stats("shutdown");
        auto& drv = gx::nvme::shared_hipfile_driver();
        for (int r = 0; r < 2; ++r) {
            CardState& C = card[r];
            if (C.p2p_active) {
                (void)hipSetDevice(C.dev);
                if (C.d_vram_uc) drv.deregister_vram(C.d_vram_uc);
                if (C.bh) { drv.destroy_batch(C.bh); C.bh = nullptr; }
                if (C.fh) { drv.deregister_fd(C.fh); C.fh = nullptr; }
                C.p2p_active = false;
            }
            if (C.h_ring)    { (void)hipHostFree(C.h_ring); C.h_ring = nullptr; }
            if (C.d_hbuf)    { (void)hipSetDevice(C.dev); (void)hipFree(C.d_hbuf); C.d_hbuf = nullptr; }
            if (C.d_vram_uc) { (void)hipSetDevice(C.dev); (void)hipFree(C.d_vram_uc); C.d_vram_uc = nullptr; }
            if (C.uring_active && C.uring_tr) {
                C.uring_tr->shutdown();
                C.uring_tr.reset();
                C.uring_active = false;
            }
            C.store.close();
            C.vram_bytes = 0;
            C.slot_cap = 0;
            C.layer_mask = 0;
            C.n_experts = 0;
        }
        if (drv_acquired_) {
            drv.release();
            drv_acquired_ = false;
        }
        active_ = false;
    }
};

#endif  // !defined(__HIP_DEVICE_COMPILE__) && defined(__linux__)

}  // namespace nvmemoe
}  // namespace gx
