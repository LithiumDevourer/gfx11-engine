// src/kernels/moe_k3.hip — Phase 4 Wave 4B: Persistent Claim/Done MoE Mini-Megakernel #1
//
// Standing Rule #6 (`src/common/model_spec.hpp`): 100% parameterized on `Spec::*`
// (`gx::ActiveSpec`); zero hardcoded 2560/10240/640/320/512/48/10 literals; all TP>1 P2P/AR
// code guarded with `if constexpr (Spec::kTP > 1)`.
//
// Included inside `namespace gx::tp2` at the end of `src/kernels/tp2_tier2_t1.hip`.
//
// Collapses an entire MoE half-layer into ONE persistent claim/done launch (0 arrival grid barriers):
//   - Q2_0: 3 launches (router + gu_sh + down_sh_ar) -> 1 launch/layer (-96 launches/tok)
//   - IQ3_S / v3.1 (`--cpu-moe-cold`): 6 launches (router + cpu_dispatch + gu_sh + down_sh +
//     cpu_wait_add + k_ar) -> 1 launch/layer (-240 launches/tok!), overlapping shared-expert GU
//     AND 7800X3D AVX-512 cold experts immediately behind router, and restoring FUSE_AR + hc_write
//     on `--cpu-moe-cold`!
//
// Production-tuned (`§46.8`): 192 blocks (2 WGs/CU = 4 WGs/WGP at 116-122 VGPR), <= 16 KB union LDS,
// 0 spills, 0 priv, 0-ULP bit-identical across nl in {0,1,2,5,7,10}:
//   Q2SoA default ON (`GX_W4B_MOE=1`), native IQ/K-quant opt-in (`GX_W4B_MOE=2`).
//
// Zero-rebuild A/B toggles:
//   - `GX_W4B_MOE=0` reverts to legacy multi-launch `tp2_moe` (default 1 = Q2SoA, 2 = +native)
//   - `GX_W4B_GRID=<N>` overrides persistent grid size (default 192 = 2 WGs/CU on 96-CU gfx1100)
#pragma once

namespace k3_moe {

static inline int w4b_moe_mode() {
    static const int m = []() {
        const char* e = std::getenv("GX_W4B_MOE");
        if (!e || !*e) return 1;  // default 1 = Q2SoA default ON (116 VGPR, 192 blks); 2 = +native opt-in; 0 = off
        return std::atoi(e);
    }();
    return m;
}

static inline int w4b_moe_grid() {
    static const int env_g = []() {
        if (const char* e = std::getenv("GX_W4B_GRID")) {
            const int v = std::atoi(e);
            if (v >= 32 && v <= 512) return v;
        }
        return 0;
    }();
    if (env_g > 0) return env_g;
    // At 116-122 VGPR, co-residency is 2 WGs/CU (192 on 7900 XTX, 120 on 7800 XT, 64 on 7600).
    int def_g = gx::rdna3_cu_count() * 2;
    if (def_g < 32) def_g = 32;
    if (def_g > 384) def_g = 384;
    return def_g;
}

struct K3MoeSync {
    unsigned claim_seg0;
    unsigned done_rtr;
    unsigned done_sh;
    unsigned router_ready;
    unsigned claim_gu;
    unsigned done_gu;
    unsigned claim_dn;
    unsigned grp_done[4];
    unsigned exit_cnt;
};
static __device__ K3MoeSync g_k3_moe_sync = {0u, 0u, 0u, 0u, 0u, 0u, 0u, {0u, 0u, 0u, 0u}, 0u};

GXK unsigned k3_claim(unsigned* p) {
    __shared__ unsigned sh_t;
    __syncthreads();
    if (threadIdx.x == 0)
        sh_t = __hip_atomic_fetch_add(p, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    __syncthreads();
    return sh_t;
}

// Wave D2: combined done publish + next claim in one tid==0 section (saves 1 __syncthreads/tile).
GXK unsigned k3_pub_and_claim(unsigned* done_p, unsigned* claim_p) {
    __shared__ unsigned sh_t;
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
    __syncthreads();
    if (threadIdx.x == 0) {
        __hip_atomic_fetch_add(done_p, 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
        sh_t = __hip_atomic_fetch_add(claim_p, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    }
    __syncthreads();
    return sh_t;
}

GXK bool k3_wait_ge_wd(unsigned* p, unsigned target, int* errflag) {
    __shared__ int sh_ok;
    if (threadIdx.x == 0) {
        int ok = 1;
        const long long t0 = wall_clock64();
        while (__hip_atomic_load(p, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) < target) {
            __builtin_amdgcn_s_sleep(1);
            if (spin_expired(t0, kSpinLimit)) {
                if (errflag) *errflag = 1;
                ok = 0;
                break;
            }
        }
        sh_ok = ok;
    }
    __syncthreads();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
    return sh_ok != 0;
}

// Spec-parameterized 8-warp Top-K router (handles QFN 512/10 AND Qwen4-35B 256/8, 0-ULP exact!)
template <typename Spec>
GXK void k3_router_top_k_8warp(const Args& P, int tid, int wp, int lane,
                               float* sh_topv, int* sh_topi) {
    static constexpr int kNE = Spec::kNExperts;
    static constexpr int kTK = Spec::kTopK;
    static constexpr int kPerThr = (kNE + 255) / 256;
    static constexpr int kStage2 = 8 * kTK;
    static_assert(kPerThr <= 4 && kStage2 <= 96, "k3_router_top_k_8warp bounds");

    const float kNegInf = -3.402823466e+38f;
    float v[kPerThr];
    int idx[kPerThr];
#pragma unroll
    for (int p = 0; p < kPerThr; ++p) {
        const int ii = wp * (32 * kPerThr) + p * 32 + lane;
        idx[p] = ii;
        v[p] = (ii < kNE) ? P.router_logits[ii] : kNegInf;
    }

#pragma unroll
    for (int k = 0; k < kTK; ++k) {
        float bv = v[0];
        int bi = idx[0];
#pragma unroll
        for (int p = 1; p < kPerThr; ++p) {
            if (v[p] > bv || (v[p] == bv && idx[p] < bi)) { bv = v[p]; bi = idx[p]; }
        }
#pragma unroll
        for (int s = 16; s > 0; s >>= 1) {
            const float ov = __shfl_xor(bv, s);
            const int oi = __shfl_xor(bi, s);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0) {
            sh_topv[wp * kTK + k] = bv;
            sh_topi[wp * kTK + k] = bi;
        }
#pragma unroll
        for (int p = 0; p < kPerThr; ++p) {
            if (idx[p] == bi) v[p] = kNegInf;
        }
    }
    __syncthreads();

    if (tid < 32) {
        static constexpr int kM = (kStage2 + 31) / 32;
        float mv[kM];
        int jv[kM];
#pragma unroll
        for (int m = 0; m < kM; ++m) {
            const int pos = m * 32 + tid;
            mv[m] = (pos < kStage2) ? sh_topv[pos] : kNegInf;
            jv[m] = (pos < kStage2) ? sh_topi[pos] : kNE;
        }
        // Wave D2: all kStage2 candidates are already live in mv[]/jv[]; reuse sh_topi[0..kTK-1]
        // and sh_topv[0..kTK-1] in LDS to eliminate ids[kTK]/pw[kTK]/w[kTK] (30 VGPRs, 0-ULP exact).
#pragma unroll
        for (int k = 0; k < kTK; ++k) {
            float bv = mv[0];
            int bi = jv[0];
#pragma unroll
            for (int m = 1; m < kM; ++m) {
                if (mv[m] > bv || (mv[m] == bv && jv[m] < bi)) { bv = mv[m]; bi = jv[m]; }
            }
#pragma unroll
            for (int s = 16; s > 0; s >>= 1) {
                const float ov = __shfl_xor(bv, s);
                const int oi = __shfl_xor(bi, s);
                if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
            }
            if (tid == 0) { sh_topi[k] = bi; sh_topv[k] = bv; }
#pragma unroll
            for (int m = 0; m < kM; ++m) {
                if (jv[m] == bi) mv[m] = kNegInf;
            }
        }
        if (tid == 0) {
            const float mx = sh_topv[0];
            float s = 0.0f;
#pragma unroll
            for (int k = 0; k < kTK; ++k) {
                const float wk = expf(sh_topv[k] - mx);
                sh_topv[k] = wk;
                s += wk;
            }
            const float den = s > (1.0f / 16384.0f) ? s : (1.0f / 16384.0f);
            const uint16_t* ex_map = P.lay[0].ex_map;
            int nl = 0;
#pragma unroll
            for (int k = 0; k < kTK; ++k) {
                const int idk = sh_topi[k];
                const float ww = sh_topv[k] / den;
                P.router_ids[k] = idk;
                P.router_w[k] = ww;
                const int m = ex_map ? (int)ex_map[idk] : idk;
                if constexpr (Spec::kTP > 1) {
                    if ((m & 1) == P.rank) {
                        P.local_e[nl] = m;
                        P.lw[nl] = ww;
                        ++nl;
                    }
                } else {
                    P.local_e[nl] = m;
                    P.lw[nl] = ww;
                    ++nl;
                }
            }
            *P.n_local = nl;
        }
    }
}

// Inline CPU-MoE cold-expert split & doorbell ring (verbatim k_cpu_moe_dispatch_t1 semantics)
template <typename Spec>
GXK void k3_cpu_moe_dispatch_inline(const Args& P, int tid, int L_idx) {
    __shared__ int sh_ncold;
    if (tid == 0) {
        const LayerAddr& L = P.lay[0];
        const gx::cpumoe::CpuMoeDev& D = P.cpu_moe;
        gx::cpumoe::CpuMoeRing* R = D.ring;
        const int nl = *P.n_local;
        int nhot = 0;
        int ncold = 0;
        const bool rec_tok = (L_idx >= 0 && L_idx < gx::cpumoe::kMaxLayers);
        if (rec_tok) {
            const int nl_c = (nl < 0) ? 0 : (nl > gx::cpumoe::kTopK ? gx::cpumoe::kTopK : nl);
            R->tok_nl[0][L_idx] = (uint8_t)nl_c;
        }
        for (int t0 = 0; t0 < gx::cpumoe::kMaxT; ++t0)
            for (int c0 = 0; c0 < gx::cpumoe::kTopK; ++c0) R->cold_by_slot[t0][c0] = (int8_t)-1;
        for (int j = 0; j < nl; ++j) {
            const int le = P.local_e[j];
            const int li = (Spec::kTP > 1) ? (le >> 1) : le;
            if (rec_tok && j < gx::cpumoe::kTopK) R->tok_li[0][L_idx][j] = (gx::cpumoe::CpuMoeRing::TokLiT)li;
            const int s = L.ex_loc ? L.ex_loc[li] : li;
            if (s >= 0) {
                P.local_e[nhot] = le;
                P.lw[nhot] = P.lw[j];
                ++nhot;
            } else {
                R->cold_host_slot[ncold] = ~s;
                R->cold_mask[ncold] = 1u;
                R->cold_w[ncold][0] = P.lw[j];
                R->cold_by_slot[0][j] = (int8_t)ncold;
                ++ncold;
                if (L.ex_hits) atomicAdd(&L.ex_hits[li], 1u);
                if (L.ex_miss) atomicAdd(L.ex_miss, 1);
            }
        }
        *P.n_local = nhot;
        sh_ncold = ncold;
        if (ncold == 0) {
            *D.pending_ep = 0u;
            __threadfence_system();
        }
    }
    __syncthreads();
    const int ncold = sh_ncold;
    if (ncold == 0) return;

    const uint32_t slot = (uint32_t)(L_idx & 1);
    const float4* src4 = reinterpret_cast<const float4*>(P.mixed);
    float4* dst4 = reinterpret_cast<float4*>(P.cpu_moe.ring->mixed_buf[slot][0]);
    for (int i = tid; i < (Spec::kEmbd >> 2); i += 256) dst4[i] = src4[i];
    __threadfence_system();
    __syncthreads();

    if (tid == 0) {
        const gx::cpumoe::CpuMoeDev& D = P.cpu_moe;
        gx::cpumoe::CpuMoeRing* R = D.ring;
        R->req_layer = (uint32_t)L_idx;
        R->req_T = 1u;
        R->req_ncold = (uint32_t)ncold;
        R->req_slot = slot;
        __threadfence_system();
        const uint32_t ep = (*D.epoch_ctr) + 1u;
        *D.epoch_ctr = ep;
        *D.pending_ep = ep;
        __hip_atomic_store(&R->req_epoch, ep, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
    }
}

// Inline 4-group CPU-MoE wait+add AND/OR FUSE_AR + hc_write epilogue (runs ONLY on the 4 winning
// blocks of Segment 2 — zero PCIe stall on the other 316 tiles!).
template <typename Spec>
GXK void k3_group_epilogue(const Args& P, int grp, int tid, bool cpu_moe, bool fuse_ar) {
    static constexpr int kGrpF4 = (Spec::kEmbd >> 2) / 4;  // 160 (QFN) / 128 (35B)
    static constexpr float kInvHc = 1.0f / (float)Spec::kHc;
    static_assert((Spec::kEmbd % 16) == 0 && kGrpF4 <= 256, "4-group AR epilogue alignment");

    const int u = grp * kGrpF4 + tid;
    const int d = u << 2;

    // Single agent-scope acquire fence after winning grp_done[grp] makes all P.routed and
    // P.block_out writes from the group's down-projection blocks visible for plain float4 loads.
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");

    bool have_m = false;
    float4 m = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    bool ep_ok = true;

    // 1. Optional CPU-MoE cold-output wait & accumulate into P.routed and m (block_out)
    if (cpu_moe) {
        __shared__ uint32_t sh_ep;
        __shared__ int sh_cpu_ok;
        if (tid == 0) {
            const gx::cpumoe::CpuMoeDev& D = P.cpu_moe;
            const uint32_t ep = __hip_atomic_load(D.pending_ep, __ATOMIC_ACQUIRE,
                                                  __HIP_MEMORY_SCOPE_AGENT);
            sh_ep = ep;
            sh_cpu_ok = 1;
            if (ep != 0u) {
                gx::cpumoe::CpuMoeRing* R = D.ring;
                const long long t0 = wall_clock64();
                const long long lim =
                    (long long)(D.timeout_us > 0 ? D.timeout_us : 500000) * 100ll;
                while (__hip_atomic_load(&R->ack_epoch, __ATOMIC_RELAXED,
                                         __HIP_MEMORY_SCOPE_SYSTEM) < ep) {
                    __builtin_amdgcn_s_sleep(1);
                    if ((long long)(wall_clock64() - t0) > lim) {
                        if (P.errflag) *P.errflag = 1;
                        sh_cpu_ok = 0;
                        break;
                    }
                }
                if (sh_cpu_ok) {
                    (void)__hip_atomic_load(&R->ack_epoch, __ATOMIC_ACQUIRE,
                                            __HIP_MEMORY_SCOPE_SYSTEM);
                    __threadfence_system();
                }
            }
        }
        __syncthreads();
        if (!sh_cpu_ok) {
            ep_ok = false;
        } else if (sh_ep != 0u) {
            if (tid < kGrpF4) {
                const float4 cv =
                    reinterpret_cast<const float4*>(P.cpu_moe.ring->cold_out[0])[u];
                float4 rv = reinterpret_cast<const float4*>(P.routed)[u];
                rv.x += cv.x;
                rv.y += cv.y;
                rv.z += cv.z;
                rv.w += cv.w;
                reinterpret_cast<float4*>(P.routed)[u] = rv;

                const float4 bv = reinterpret_cast<const float4*>(P.block_out)[u];
                m.x = bv.x + cv.x;
                m.y = bv.y + cv.y;
                m.z = bv.z + cv.z;
                m.w = bv.w + cv.w;
                if (!fuse_ar || Spec::kTP == 1) {
                    reinterpret_cast<float4*>(P.block_out)[u] = m;
                }
            }
            have_m = true;
        }
    }

    if (!ep_ok) return;

    // 2. Optional TP>1 4-group fast AR + hc_write epilogue (verbatim §45.3 relaxed spin!)
    if constexpr (Spec::kTP > 1) {
        if (!fuse_ar) return;
        __shared__ int sh_rnd;
        __shared__ int sh_abort;
        if (tid == 0) {
            sh_rnd = P.ar_round[grp];
            sh_abort = 0;
        }
        __syncthreads();
        const int round = sh_rnd;
        const int slot = round % kArRing;
        const int want = round + 1;
        const int fidx = slot * kArFlagPerSlot + grp * kArFlagLine;

        if (tid < kGrpF4) {
            if (!have_m) {
                m = reinterpret_cast<const float4*>(P.block_out)[u];
            }
            reinterpret_cast<float4*>(P.inbox_self + (size_t)slot * Spec::kEmbd)[u] = m;
        }
        __threadfence_system();
        __syncthreads();
        if (tid == 0) {
            __hip_atomic_store((int*)&P.flag_self[fidx], want, __ATOMIC_RELEASE,
                               __HIP_MEMORY_SCOPE_SYSTEM);
            const long long t0 = wall_clock64();
            if (P.ar_old) {
                __threadfence_system();
                while (__hip_atomic_load((int*)&P.flag_peer[fidx], __ATOMIC_ACQUIRE,
                                         __HIP_MEMORY_SCOPE_SYSTEM) < want) {
                    if (spin_expired(t0, kSpinLimit)) { *P.errflag = 1; sh_abort = 1; break; }
                }
            } else {
                long long nxt = t0 + 800;
                while (__hip_atomic_load((int*)&P.flag_peer[fidx], __ATOMIC_RELAXED,
                                         __HIP_MEMORY_SCOPE_SYSTEM) < want) {
                    const long long tn = wall_clock64();
                    if (tn >= nxt) {
                        if (P.ar_warm_peer)
                            __hip_atomic_store((int*)P.ar_warm_peer, (int)(unsigned)want,
                                               __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
                        nxt = tn + 800;
                    }
                    __builtin_amdgcn_s_sleep(1);
                    if (spin_expired(t0, kSpinLimit)) { *P.errflag = 1; sh_abort = 1; break; }
                }
                __scoped_atomic_thread_fence(__ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
            }
        }
        __syncthreads();
        if (sh_abort) return;

        float sc[Spec::kHc];
#pragma unroll
        for (int c = 0; c < Spec::kHc; ++c) sc[c] = sigm_f(P.inject[c] * kInvHc);
        const float4* pb4 = reinterpret_cast<const float4*>(P.inbox_peer + (size_t)slot * Spec::kEmbd);
        if (tid < kGrpF4) {
            const float4 v = pb4[u];
            float4 r;
            r.x = m.x + v.x;
            r.y = m.y + v.y;
            r.z = m.z + v.z;
            r.w = m.w + v.w;
            reinterpret_cast<float4*>(P.block_out)[u] = r;
            const float r2x = r.x * 2.0f;
            const float r2y = r.y * 2.0f;
            const float r2z = r.z * 2.0f;
            const float r2w = r.w * 2.0f;
#pragma unroll
            for (int c = 0; c < Spec::kHc; ++c) {
                float4* rp = reinterpret_cast<float4*>(P.R + (size_t)c * Spec::kEmbd + d);
                float4 rv = *rp;
                rv.x += r2x * sc[c];
                rv.y += r2y * sc[c];
                rv.z += r2z * sc[c];
                rv.w += r2w * sc[c];
                *rp = rv;
            }
        }
        __syncthreads();
        if (tid == 0) P.ar_round[grp] = want;
    }
}

// ============================================================================
// Persistent Claim/Done Mini-Megakernel #1: `k_moe_k3<Spec, T_GU, T_DN>`
// ============================================================================
template <typename Spec, int T_GU, int T_DN, bool NT = false>
__global__ void __launch_bounds__(256, 4)
k_moe_k3(Args P, bool fuse_ar, int L_idx) {
    GX_KACQ();
    static constexpr int kRtrTasks = Spec::kNExperts / 8;    // 64 (QFN) / 32 (35B)
    static constexpr int kFfnTasks = Spec::kFfn / 8;         // 80 (QFN) / 64 (35B)
    static constexpr int kSeg0Tasks = kRtrTasks + kFfnTasks; // 144 (QFN) / 96 (35B)
    static constexpr int kArBlocks = Spec::kArBlocks;        // 320 (QFN) / 256 (35B)
    static constexpr int kGrpBlks = kArBlocks / 4;           // 80 (QFN) / 64 (35B)
    static constexpr int kMaxLdsExp = 5;
    static_assert((Spec::kNExperts % 8) == 0 && (Spec::kFfn % 8) == 0 && (kArBlocks % 4) == 0,
                  "k_moe_k3 geometry alignment");

    int tid = (int)threadIdx.x;
    asm volatile("" : "+v"(tid));
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const bool cpu_moe = (T_GU >= 0 && L_idx >= 0 && P.cpu_moe.ring != nullptr);

    // Union LDS <= 15.6 KB (< 16 KB -> guaranteed 4 WGs/CU on gfx1100!)
    __shared__ __align__(16) union {
        struct {
            float topv[8 * Spec::kTopK];
            int topi[8 * Spec::kTopK];
            float red[8];
        } rtr;
        float smX[Spec::kEmbd];
        struct {
            __align__(16) char sh_raw[Spec::kFfn * 4];  // float xsh[kFfn] or BlockQ8_1 bq[kFfn/32]
            __align__(16) float smH[kMaxLdsExp * Spec::kFfn];
        } dn;
    } sm;
    __shared__ int smLi[Spec::kTopK];
    __shared__ float smLw[Spec::kTopK];
    __shared__ float sm_shgate;
    __shared__ int sm_nl;

    bool ok = true;

    // ---- Segment 0: CONCURRENT Router (64 tasks) + Shared-Expert GU (80 tasks)
    {
        const gxi::BlockQ8_1* xq8 = (const gxi::BlockQ8_1*)P.x_q8;
        for (;;) {
            const unsigned t = k3_claim(&g_k3_moe_sync.claim_seg0);
            if (t >= (unsigned)kSeg0Tasks) break;
            if (t < (unsigned)kRtrTasks) {
                const int row = (int)t * 8 + wid;
                const float val = t2_row_dot_any(P.lay[0].router8, P.mixed, xq8, row,
                                                 Spec::kNExperts, Spec::kEmbd, lane);
                if (lane == 0) P.router_logits[row] = val;
                __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
                __syncthreads();
                __shared__ int sh_last_rtr;
                if (tid == 0) {
                    const unsigned prev = __hip_atomic_fetch_add(&g_k3_moe_sync.done_rtr, 1u,
                                                                 __ATOMIC_ACQ_REL,
                                                                 __HIP_MEMORY_SCOPE_AGENT);
                    sh_last_rtr = (prev == (unsigned)(kRtrTasks - 1)) ? 1 : 0;
                }
                __syncthreads();
                if (sh_last_rtr) {
                    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
                    {
                        const uint16_t* gi = (const uint16_t*)P.lay[0].sh_inp;
                        float acc = 0.0f;
                        for (int i = tid; i < Spec::kEmbd; i += 256)
                            acc = fmaf(bf2f(gi[i]), P.mixed[i], acc);
                        acc = warp_red(acc);
                        if (lane == 0) sm.rtr.red[wid] = acc;
                        __syncthreads();
                        if (tid == 0) {
                            float s = 0.0f;
                            for (int w = 0; w < 8; ++w) s += sm.rtr.red[w];
                            P.sh_gate[0] = sigm_f(s);
                        }
                    }
                    k3_router_top_k_8warp<Spec>(P, tid, wid, lane, sm.rtr.topv, sm.rtr.topi);
                    __syncthreads();
                    if (cpu_moe) {
                        k3_cpu_moe_dispatch_inline<Spec>(P, tid, L_idx);
                    }
                    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
                    __syncthreads();
                    if (tid == 0)
                        __hip_atomic_store(&g_k3_moe_sync.router_ready, 1u, __ATOMIC_RELEASE,
                                           __HIP_MEMORY_SCOPE_AGENT);
                }
            } else {
                const int tile = (int)t - kRtrTasks;
                const int r = tile * 8 + wid;
                const I8Mat mg = P.lay[0].shg8;
                const I8Mat mu = P.lay[0].shu8;
                const float ag = t2_row_dot_any(mg, P.mixed, xq8, r, Spec::kFfn, Spec::kEmbd, lane);
                const float au = t2_row_dot_any(mu, P.mixed, xq8, r, Spec::kFfn, Spec::kEmbd, lane);
                if (lane == 0) P.sh_h[r] = silu_f(ag) * au;
                __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
                __syncthreads();
                if (tid == 0)
                    __hip_atomic_fetch_add(&g_k3_moe_sync.done_sh, 1u, __ATOMIC_RELEASE,
                                           __HIP_MEMORY_SCOPE_AGENT);
            }
        }
    }

    // ---- Segment 1: Routed Expert GU (load smX[Spec::kEmbd] ONCE per persistent block!)
    ok = k3_wait_ge_wd(&g_k3_moe_sync.router_ready, 1u, P.errflag);
    int nl = 0;
    unsigned total_gu = 0u;
    if (ok) {
        // k3_wait_ge_wd already issued __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent").
        if (tid == 0) sm_nl = *P.n_local;
        __syncthreads();
        nl = sm_nl;
        total_gu = (unsigned)(nl * kFfnTasks);

        if (total_gu > 0u) {
            unsigned t = k3_claim(&g_k3_moe_sync.claim_gu);
            if (t < total_gu) {
                const float4* mx4 = reinterpret_cast<const float4*>(P.mixed);
                float4* sm4 = reinterpret_cast<float4*>(sm.smX);
#pragma unroll
                for (int i = tid; i < (Spec::kEmbd >> 2); i += 256) sm4[i] = mx4[i];
                if (tid < nl && tid < Spec::kTopK) {
                    const int le = P.local_e[tid];
                    smLi[tid] = (Spec::kTP > 1) ? (le >> 1) : le;
                }
                __syncthreads();

                while (t < total_gu) {
                    const int j = (int)(t / (unsigned)kFfnTasks);
                    const int tile = (int)(t - (unsigned)j * (unsigned)kFfnTasks);
                    const int r = tile * 8 + wid;
                    const int li = smLi[j];
                    if constexpr (T_GU >= 0) {
                        const LayerAddr& L = P.lay[0];
                        const uint8_t* ex = tp2_ex_range(L, li);
                        const uint8_t* rg = ex + (int64_t)r * L.ex_rbg;
                        const uint8_t* ru = ex + L.ex_gb + (int64_t)r * L.ex_rbu;
                        const int64_t nbs = Spec::kEmbd >> 5;
                        float ag = 0.0f, au = 0.0f;
                        for (int64_t sb = lane; sb < nbs; sb += 32) {
                            ag += gx::iqmoe::dot32_or_rt<T_GU>(rg, sb, (int)L.ex_gt, sm.smX);
                            au += gx::iqmoe::dot32_or_rt<T_GU>(ru, sb, (int)L.ex_ut, sm.smX);
                        }
                        ag = gx::iqmoe::warp_sum(ag);
                        au = gx::iqmoe::warp_sum(au);
                        if (lane == 0) {
                            if (r == 0) {
                                if (L.ex_hits) atomicAdd(&L.ex_hits[li], 1u);
                                if (!cpu_moe && L.ex_miss && L.ex_loc && L.ex_loc[li] < 0)
                                    atomicAdd(L.ex_miss, 1);
                            }
                            P.hbuf[(size_t)j * Spec::kFfn + r] = silu_f(ag) * au;
                        }
                    } else {
                        // Q2SoA (Q2_0): exact 0-ULP sequential xv[16] matching k_moe_gu_plus_sh<0>
                        static constexpr int64_t nb = Spec::kEmbd >> 6;
                        static constexpr int64_t cb = Spec::kEmbd >> 2;
                        const uint8_t* ex =
                            (const uint8_t*)P.lay[0].exps + (int64_t)li * Spec::kExpertBytesQ2;
                        const int sub = lane >> 2, part = lane & 3;
                        const int64_t xo = 16 * (int64_t)part;
                        const uint8_t* cg = ex + (int64_t)r * cb;
                        const uint8_t* cu = cg + Spec::kExpertMatBytesQ2;
                        const uint16_t* sg =
                            (const uint16_t*)(ex + (int64_t)Spec::kFfn * cb) + (int64_t)r * nb;
                        const uint16_t* su =
                            (const uint16_t*)(ex + Spec::kExpertMatBytesQ2 +
                                              (int64_t)Spec::kFfn * cb) +
                            (int64_t)r * nb;
                        float ag = 0.0f, au = 0.0f;
                        for (int64_t b = sub; b < nb; b += 8) {
                            const uint32_t wg = gx::gx_ld_nt_u32<NT>((const uint32_t*)(cg + b * 16 + 4 * part));
                            const uint32_t wu = gx::gx_ld_nt_u32<NT>((const uint32_t*)(cu + b * 16 + 4 * part));
                            const uint16_t sgb = gx::gx_ld_nt_u16<NT>(&sg[b]);
                            const uint16_t sub_s = gx::gx_ld_nt_u16<NT>(&su[b]);
                            float sx = 0.0f, qg = 0.0f, qu = 0.0f;
#pragma unroll
                            for (int c = 0; c < 4; ++c) {
                                const float4 v =
                                    *reinterpret_cast<const float4*>(sm.smX + (b << 6) + xo + 4 * c);
                                const int sh = 8 * c;
                                sx += v.x;
                                qg = fmaf((float)((wg >> (sh + 0)) & 3u), v.x, qg);
                                qu = fmaf((float)((wu >> (sh + 0)) & 3u), v.x, qu);
                                sx += v.y;
                                qg = fmaf((float)((wg >> (sh + 2)) & 3u), v.y, qg);
                                qu = fmaf((float)((wu >> (sh + 2)) & 3u), v.y, qu);
                                sx += v.z;
                                qg = fmaf((float)((wg >> (sh + 4)) & 3u), v.z, qg);
                                qu = fmaf((float)((wu >> (sh + 4)) & 3u), v.z, qu);
                                sx += v.w;
                                qg = fmaf((float)((wg >> (sh + 6)) & 3u), v.w, qg);
                                qu = fmaf((float)((wu >> (sh + 6)) & 3u), v.w, qu);
                            }
                            ag += h2f(sgb) * (qg - sx);
                            au += h2f(sub_s) * (qu - sx);
                        }
                        ag = warp_red(ag);
                        au = warp_red(au);
                        if (lane == 0) P.hbuf[(size_t)j * Spec::kFfn + r] = silu_f(ag) * au;
                    }
                    t = k3_pub_and_claim(&g_k3_moe_sync.done_gu, &g_k3_moe_sync.claim_gu);
                }
            }
        }
    }

    // ---- Segment 2: Routed Down + Shared Down + Combine + Inline CPU-MoE Wait + FUSE_AR!
    if (ok) {
        unsigned blk = k3_claim(&g_k3_moe_sync.claim_dn);
        if (blk < (unsigned)kArBlocks) {
            if (total_gu > 0u) ok = k3_wait_ge_wd(&g_k3_moe_sync.done_gu, total_gu, P.errflag);
            if (ok) ok = k3_wait_ge_wd(&g_k3_moe_sync.done_sh, (unsigned)kFfnTasks, P.errflag);
            if (ok) {
                const I8Mat md = P.lay[0].shd8;
                gxi::BlockQ8_1* bq = (gxi::BlockQ8_1*)sm.dn.sh_raw;
                float* xsh = (float*)sm.dn.sh_raw;
                __syncthreads();
                if (md.dm16 == 3) {
                    for (int i = tid; i < Spec::kFfn; i += 256) xsh[i] = P.sh_h[i];
                } else {
                    gxi::ibq_make_block(P.sh_h, bq, Spec::kFfnSubBlocks,
                                        (P.s1_mask & 2) ? 1 : 0);
                }
                if (tid < nl && tid < Spec::kTopK) {
                    const int le = P.local_e[tid];
                    smLi[tid] = (Spec::kTP > 1) ? (le >> 1) : le;
                    smLw[tid] = P.lw[tid];
                }
                if (tid == 0) sm_shgate = ((Spec::kTP > 1) ? 0.5f : 1.0f) * P.sh_gate[0];
                const int nl_lds = (nl < kMaxLdsExp) ? nl : kMaxLdsExp;
                const int h_f4 = nl_lds * (Spec::kFfn >> 2);
                const float4* hsrc4 = reinterpret_cast<const float4*>(P.hbuf);
                float4* hdst4 = reinterpret_cast<float4*>(sm.dn.smH);
                for (int i = tid; i < h_f4; i += 256) hdst4[i] = hsrc4[i];
                __syncthreads();
                const float sh_half = sm_shgate;
                const bool need_epilogue = cpu_moe || (fuse_ar && Spec::kTP > 1);

                while (blk < (unsigned)kArBlocks) {
                    const int64_t r = (int64_t)blk * 8 + wid;
                    float acc = 0.0f;
                    if constexpr (T_DN >= 0) {
                        const LayerAddr& L = P.lay[0];
                        const int64_t nbs = Spec::kFfn >> 5;
                        for (int j = 0; j < nl; ++j) {
                            const int li = smLi[j];
                            const float lw = smLw[j];
                            const uint8_t* ex =
                                tp2_ex_range(L, li) + L.ex_gb + L.ex_ub + r * L.ex_rbd;
                            const float* hj = (j < kMaxLdsExp)
                                                  ? (sm.dn.smH + j * Spec::kFfn)
                                                  : (P.hbuf + (size_t)j * Spec::kFfn);
                            float a = 0.0f;
                            for (int64_t sb = lane; sb < nbs; sb += 32)
                                a += gx::iqmoe::dot32_or_rt<T_DN>(ex, sb, (int)L.ex_dt, hj);
                            acc = fmaf(lw, gx::iqmoe::warp_sum(a), acc);
                        }
                    } else {
                        static constexpr int64_t nb = Spec::kFfn >> 6;
                        static constexpr int64_t cb = Spec::kFfn >> 2;
                        const int sub = lane >> 2, part = lane & 3;
                        const int64_t xo = 16 * (int64_t)part;
                        for (int j = 0; j < nl; ++j) {
                            const int li = smLi[j];
                            const float lw = smLw[j];
                            const uint8_t* ex = (const uint8_t*)P.lay[0].exps +
                                                (int64_t)li * Spec::kExpertBytesQ2;
                            const uint8_t* base = ex + 2 * Spec::kExpertMatBytesQ2;
                            const uint8_t* cd = base + r * cb;
                            const uint16_t* sd =
                                (const uint16_t*)(base + (int64_t)Spec::kEmbd * cb) + r * nb;
                            const float* hj = (j < kMaxLdsExp)
                                                  ? (sm.dn.smH + j * Spec::kFfn)
                                                  : (P.hbuf + (size_t)j * Spec::kFfn);
                            float a = 0.0f;
                            for (int64_t b = sub; b < nb; b += 8) {
                                const uint32_t w = gx::gx_ld_nt_u32<NT>((const uint32_t*)(cd + b * 16 + 4 * part));
                                const uint16_t sdb = gx::gx_ld_nt_u16<NT>(&sd[b]);
                                float sx = 0.0f, q = 0.0f;
#pragma unroll
                                for (int c = 0; c < 4; ++c) {
                                    const float4 v = *reinterpret_cast<const float4*>(
                                        hj + (b << 6) + xo + 4 * c);
                                    const int sh = 8 * c;
                                    sx += v.x; q = fmaf((float)((w >> (sh + 0)) & 3u), v.x, q);
                                    sx += v.y; q = fmaf((float)((w >> (sh + 2)) & 3u), v.y, q);
                                    sx += v.z; q = fmaf((float)((w >> (sh + 4)) & 3u), v.z, q);
                                    sx += v.w; q = fmaf((float)((w >> (sh + 6)) & 3u), v.w, q);
                                }
                                a += h2f(sdb) * (q - sx);
                            }
                            acc = fmaf(lw, warp_red(a), acc);
                        }
                    }
                    const float sh_acc =
                        t2_row_dot_any(md, xsh, bq, r, Spec::kEmbd, Spec::kFfn, lane);
                    const float val = acc + sh_half * sh_acc;
                    if (lane == 0) {
                        P.routed[r] = acc;
                        P.block_out[r] = val;
                    }
                    if (need_epilogue) {
                        __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
                        __syncthreads();
                        const int grp = (int)blk / kGrpBlks;
                        __shared__ int sh_grp_win;
                        if (tid == 0) {
                            const unsigned prev = __hip_atomic_fetch_add(
                                &g_k3_moe_sync.grp_done[grp], 1u, __ATOMIC_ACQ_REL,
                                __HIP_MEMORY_SCOPE_AGENT);
                            sh_grp_win = (prev == (unsigned)(kGrpBlks - 1)) ? 1 : 0;
                        }
                        __syncthreads();
                        if (sh_grp_win) {
                            k3_group_epilogue<Spec>(P, grp, tid, cpu_moe, fuse_ar);
                        }
                    }
                    blk = k3_claim(&g_k3_moe_sync.claim_dn);
                }
            }
        }
    }

    // Self-resetting exit barrier: last exiting block zeroes g_k3_moe_sync cleanly (even on error!)
    __syncthreads();
    if (tid == 0) {
        const unsigned n = __hip_atomic_fetch_add(&g_k3_moe_sync.exit_cnt, 1u, __ATOMIC_ACQ_REL,
                                                  __HIP_MEMORY_SCOPE_AGENT);
        if (n + 1u == gridDim.x) {
            __hip_atomic_store(&g_k3_moe_sync.claim_seg0, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            __hip_atomic_store(&g_k3_moe_sync.done_rtr, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            __hip_atomic_store(&g_k3_moe_sync.done_sh, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            __hip_atomic_store(&g_k3_moe_sync.router_ready, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            __hip_atomic_store(&g_k3_moe_sync.claim_gu, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            __hip_atomic_store(&g_k3_moe_sync.done_gu, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            __hip_atomic_store(&g_k3_moe_sync.claim_dn, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            __hip_atomic_store(&g_k3_moe_sync.grp_done[0], 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            __hip_atomic_store(&g_k3_moe_sync.grp_done[1], 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            __hip_atomic_store(&g_k3_moe_sync.grp_done[2], 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            __hip_atomic_store(&g_k3_moe_sync.grp_done[3], 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            __hip_atomic_store(&g_k3_moe_sync.exit_cnt, 0u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
            __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
        }
    }
}

// Host dispatcher:
//   - mode 1 (default): Q2SoA (`!A.ex_gb`, 116 VGPR, 192 blocks = exact 2 WGs/CU co-residency)
//   - mode 2 (opt-in):  also enables <=122 VGPR native IQ/K-quant pairs (keeps 0 kernels > 128 VGPR
//     and avoids +0.3% cpu-moe-cold router doorbell delay on graphed IQ3_S/v3.1).
// Returns true if handled; returns false to fall back to legacy tp2_moe.
template <typename Spec>
static inline bool launch_moe_k3(const LayerAddr& A, const Args& P, hipStream_t s,
                                 bool fuse_ar, int L_idx) {
    if constexpr (Spec::kFamily != gx::ModelFamily::kQwen4) {
        (void)A; (void)P; (void)s; (void)fuse_ar; (void)L_idx;
        return false;
    } else {
    const int mode = w4b_moe_mode();
    if (mode <= 0) return false;
    if (!(P.s1_mask & 4)) return false;
    if (fuse_ar && !(P.s4_mask & 2)) return false;
    const int grid = w4b_moe_grid();
    if (!A.ex_gb) {
        if (gx::d2_nt_mask() & 1)
            k_moe_k3<Spec, -1, -1, true><<<grid, 256, 0, s>>>(P, fuse_ar, -1);
        else
            k_moe_k3<Spec, -1, -1, false><<<grid, 256, 0, s>>>(P, fuse_ar, -1);
        return true;
    }
    if (mode < 2) return false;
    if (A.ex_gt != A.ex_ut) return false;
    const int tg = (int)A.ex_gt;
    const int td = (int)A.ex_dt;
#define K3_CASE(G, D)                                                                              \
    if (tg == (int)gx::kT_##G && td == (int)gx::kT_##D) {                                          \
        k_moe_k3<Spec, (int)gx::kT_##G, (int)gx::kT_##D><<<grid, 256, 0, s>>>(P, fuse_ar, L_idx);  \
        return true;                                                                               \
    }
    K3_CASE(IQ3_S, IQ4_NL)
    K3_CASE(IQ3_S, Q2_0)
    K3_CASE(IQ2_S, IQ4_NL)
    K3_CASE(IQ2_S, Q2_0)
    K3_CASE(IQ3_XXS, IQ4_NL)
    K3_CASE(Q4_K, IQ4_NL)
#undef K3_CASE
    return false;
    }
}

}  // namespace k3_moe
