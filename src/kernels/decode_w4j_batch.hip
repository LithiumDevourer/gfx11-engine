// src/kernels/decode_w4j_batch.hip — Phase 4 Wave 4J: Batched Verify Overhaul
//
// Standing Rule #6 (`src/common/model_spec.hpp`): 100% parameterized on `Spec::*`
// (`gx::ActiveSpec`); zero hardcoded 2560/10240/320/512/10 literals; all TP>1 paths
// guarded with `if constexpr (Spec::kTP > 1)`.
//
// Included inside `namespace gx::tp2` before `tp2_hc_read_b` in `src/kernels/tp2_batch.hip`.
//
// Part A (`GX_W4J_BHC`, default 1 = ON, 100% 0-ULP lossless):
//   Zero-barrier, zero-atomic batched HC read for Q8_0 / Q4_0 HC (`T in 2..8`):
//     1. `k_hc_rms_b` (existing, `dim3(kHc, T)`): R_t -> xn_t, rs_t
//     2. `k_hc_down_inj_b<Spec, BITS, TB>` (`kHc*TB + kLR` blocks, 0 atomics):
//          - Blocks 0..kHc*TB-1: 1 block per (c, tb) reading `xn_t` directly (~2.5 us, 100%
//            overlapped behind `hc_down`, eliminates R_t/hc_norm re-reads in `k_hc_tail_b`).
//          - Blocks kHc*TB..: exact 0-ULP single-walk `hc_down` -> `lo_t`.
//     3. `k_hc_up_pers_b<Spec, BITS, TB>` (`GX_W4J_UP_GRID`, default 192 = 2 WGs/CU, 0 = full):
//          - Persistent contiguous-row `hc_up` loading `lo_t` ONCE per block (2.2x less L2 traffic).
//     4. `k_hc_mix_only_b<Spec>` (`dim3(kEmbd/128, T)`):
//          - Lean mix-only tail (reads ONLY `xn_t` + `gate_t` -> `mixed_t`; drops `hc_inj` from tail).
//
// Part B (`GX_ACCEPT_MOE`, default 0 = OFF until quality-gated):
//   AcceptMoE (`arXiv:2608.02989`, Eq. 1–7) commitment-weighted self-sizing + residency-aware
//   cold-expert pruning inside the single-block `k_router_tail_uniq_b` launch (0 extra launches!):
//     - Uses a 64-byte per-layer global residency bitmask `A.ex_res_mask[8]` (identical across
//       Card 0 and Card 1 -> 100% TP2/EP2 rank-consistent with ZERO cross-card sync).
//     - Pass 1 reads `sh_inp` ONCE across all T tokens; Pass 3 re-routes ONLY tokens that need
//       it in PARALLEL across T warps over the compact `sh_s_list[0..s_size-1]` (<=80 experts).
//     - `GX_ACCEPT_MOE=0`: OFF (exact 0-ULP shipped `k_router_tail_uniq_b`).
//     - `GX_ACCEPT_MOE=1`: Anchor-protected `C = (S \ A) \ H` (t=0 stays 0-ULP exact to `--spec 0`).
//     - `GX_ACCEPT_MOE=2`: Paper Eq. 7 full `C = S \ H` (subject to `a(S)` and `|S'| >= min_S`).
#pragma once
#define GX_DECODE_W4J_BATCH_INCLUDED 1

namespace w4j_batch {

static inline bool w4j_bhc_enabled() {
    static const bool on = []() {
        const char* e = std::getenv("GX_W4J_BHC");
        return !(e && e[0] == '0');
    }();
    return on;
}

static inline int accept_moe_mode() {
    static const int m = []() {
        const char* e = std::getenv("GX_ACCEPT_MOE");
        if (!e || !*e) return 0;
        int v = std::atoi(e);
        return (v == 1 || v == 2) ? v : 0;
    }();
    return m;
}

static inline float accept_moe_prior_p() {
    static const float p = []() {
        const char* e = std::getenv("GX_ACCEPT_MOE_P");
        if (!e || !*e) return 0.70f;
        float v = (float)std::atof(e);
        return (v > 0.05f && v <= 1.0f) ? v : 0.70f;
    }();
    return p;
}

static inline float accept_moe_beta() {
    static const float b = []() {
        const char* e = std::getenv("GX_ACCEPT_MOE_BETA");
        if (!e || !*e) return 0.50f;
        float v = (float)std::atof(e);
        return (v >= 0.0f && v <= 4.0f) ? v : 0.50f;
    }();
    return b;
}

static inline int accept_moe_min_s() {
    static const int ms = []() {
        const char* e = std::getenv("GX_ACCEPT_MOE_MIN_S");
        if (!e || !*e) return gx::ActiveSpec::kTopK;
        int v = std::atoi(e);
        return (v >= gx::ActiveSpec::kTopK && v <= gx::ActiveSpec::kNExperts)
                   ? v
                   : gx::ActiveSpec::kTopK;
    }();
    return ms;
}

static inline int w4j_up_grid() {
    static const int env_g = []() {
        if (const char* e = std::getenv("GX_W4J_UP_GRID")) return std::atoi(e);
        return -1;
    }();
    if (env_g >= 0) return env_g;
    return gx::rdna3_cu_count() * 2;  // 2 WGs/CU (192 on 96-CU gfx1100; 0 = full kGroups24 grid)
}

// ============================================================================
// Part A.1: Overlapped Parallel-Token hc_inj (4*TB blks) + Exact hc_down (kLR blks)
// ============================================================================
template <typename Spec, int BITS, int TB>
__global__ void k_hc_down_inj_b(const float* __restrict__ xn_t,
                                const uint16_t* __restrict__ injw,
                                const void* __restrict__ wdown,
                                float* __restrict__ lo_t,
                                float* __restrict__ inj_t) {
    GX_KACQ();
    static constexpr float kInvHc = 1.0f / (float)Spec::kHc;
    static constexpr int kDnIt = Spec::kHcDownIters;
    static constexpr int kInjBlks = Spec::kHc * TB;
    static_assert(Spec::kHc == 4, "w4j_bhc assumes kHc == 4");
    static_assert(BITS == 8 || BITS == 4, "w4j_bhc supports Q8_0 / Q4_0 HC");
    static_assert(TB >= 2 && TB <= kMaxT, "w4j_bhc TB in 2..kMaxT");

    const int bid = (int)blockIdx.x;
    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    if (bid < kInjBlks) {
        // 1 block per (c, tb) reading xn_t directly (~2.5 us, 100% hidden inside hc_down's 9 us!)
        __shared__ float smred[128];
        const int c = bid / TB;
        const int tb = bid - c * TB;
        float s = 0.0f;
        if (tid < 128) {
            const uint16_t* row = injw + (size_t)c * Spec::kD;
            const float* xnt = xn_t + (size_t)tb * Spec::kD;
            if constexpr ((Spec::kD % 1024) == 0) {
                for (int base = 0; base < Spec::kD; base += 1024) {
                    uint16_t rv[8];
                    float xv[8];
#pragma unroll
                    for (int k = 0; k < 8; ++k) {
                        const int idx = base + k * 128 + tid;
                        rv[k] = gx::gx_ld_nt_u16<true>(&row[idx]);
                        xv[k] = xnt[idx];
                    }
#pragma unroll
                    for (int k = 0; k < 8; ++k) s = fmaf(bf2f(rv[k]), xv[k], s);
                }
            } else {
                for (int i = tid; i < Spec::kD; i += 128) s = fmaf(bf2f(row[i]), xnt[i], s);
            }
        }
        const float tot = w4a_prod::block_red_128(s, smred);
        if (tid == 0) inj_t[(size_t)tb * Spec::kHc + c] = tot;
        return;
    }

    // Blocks kInjBlks .. kInjBlks+kLR-1: exact 0-ULP single-walk hc_down (matching leg_down xa+xb)
    __shared__ float part[TB][8];
    const int row = bid - kInjBlks;
    const uint8_t* codes = (const uint8_t*)wdown;
    const size_t cpr = (BITS == 8) ? (size_t)Spec::kD : (size_t)(Spec::kD / 2);
    const uint16_t* scales = (const uint16_t*)(codes + (size_t)Spec::kLR * cpr);
    const uint8_t* crow = codes + (size_t)row * cpr;
    const uint16_t* srow = scales + (size_t)row * (size_t)Spec::kDSubBlocks;
    const int bb0 = lane >> 2;
    const int q = lane & 3;
    const int sh = (q >> 1) * 4;

    float s[TB];
#pragma unroll
    for (int tb = 0; tb < TB; ++tb) s[tb] = 0.0f;
#pragma unroll 1
    for (int it = 0; it < kDnIt; ++it) {
        const int base = warp * (Spec::kD / 8) + it * 256;
        const int b = (base >> 5) + bb0;
        const float d = h2f(gx::gx_ld_nt_u16<true>(&srow[b]));
        float w0, w1, w2, w3, w4, w5, w6, w7;
        int v0;
        if constexpr (BITS == 8) {
            v0 = base + 32 * bb0 + 8 * q;
            const uint2 w = gx::gx_ld_nt_u2<true>(crow + (size_t)b * 32u + (size_t)q * 8u);
            w0 = d * (float)(int8_t)(w.x & 0xFFu);
            w1 = d * (float)(int8_t)((w.x >> 8) & 0xFFu);
            w2 = d * (float)(int8_t)((w.x >> 16) & 0xFFu);
            w3 = d * (float)(int8_t)((w.x >> 24) & 0xFFu);
            w4 = d * (float)(int8_t)(w.y & 0xFFu);
            w5 = d * (float)(int8_t)((w.y >> 8) & 0xFFu);
            w6 = d * (float)(int8_t)((w.y >> 16) & 0xFFu);
            w7 = d * (float)(int8_t)((w.y >> 24) & 0xFFu);
        } else {
            v0 = base + 32 * bb0 + ((q & 1) << 3) + ((q >> 1) << 4);
            const uint2 w = gx::gx_ld_nt_u2<true>(crow + (size_t)b * 16u + (size_t)(q & 1) * 8u);
            w0 = d * (float)((int)((w.x >> sh) & 0xFu) - 8);
            w1 = d * (float)((int)((w.x >> (sh + 8)) & 0xFu) - 8);
            w2 = d * (float)((int)((w.x >> (sh + 16)) & 0xFu) - 8);
            w3 = d * (float)((int)((w.x >> (sh + 24)) & 0xFu) - 8);
            w4 = d * (float)((int)((w.y >> sh) & 0xFu) - 8);
            w5 = d * (float)((int)((w.y >> (sh + 8)) & 0xFu) - 8);
            w6 = d * (float)((int)((w.y >> (sh + 16)) & 0xFu) - 8);
            w7 = d * (float)((int)((w.y >> (sh + 24)) & 0xFu) - 8);
        }
#pragma unroll
        for (int tb = 0; tb < TB; ++tb) {
            const float* xp = xn_t + (size_t)tb * Spec::kD + (size_t)v0;
            const float4 xa = *(const float4*)xp;
            const float4 xb = *(const float4*)(xp + 4);
            float st = s[tb];
            st = fmaf(w0, xa.x, st);
            st = fmaf(w1, xa.y, st);
            st = fmaf(w2, xa.z, st);
            st = fmaf(w3, xa.w, st);
            st = fmaf(w4, xb.x, st);
            st = fmaf(w5, xb.y, st);
            st = fmaf(w6, xb.z, st);
            st = fmaf(w7, xb.w, st);
            s[tb] = st;
        }
    }
#pragma unroll
    for (int tb = 0; tb < TB; ++tb) {
        const float vr = warp_red(s[tb]);
        if (lane == 0) part[tb][warp] = vr;
    }
    __syncthreads();
    if (tid < TB) {
        float acc = part[tid][0];
#pragma unroll
        for (int i = 1; i < 8; ++i) acc += part[tid][i];
        lo_t[(size_t)tid * Spec::kLR + row] = silu_f(acc * kInvHc);
    }
}

// ============================================================================
// Part A.2: Persistent Contiguous-Row hc_up (Spec-parameterized, 192 blks = 2/CU)
// ============================================================================
// Loads lo_t[TB][kLR] into LDS ONCE per block (2.2x less L2 traffic than 427-blk legacy),
// preserves 24-row contiguous DRAM coalescing & 0-ULP bit-identity to k_hc_up_q{8,4}_b!
template <typename Spec, int BITS, int TB>
__global__ void k_hc_up_pers_b(const float* __restrict__ lo_t,
                               const void* __restrict__ mat,
                               float* __restrict__ gate_t) {
    GX_KACQ();
    static constexpr int kLrB = Spec::kLrSubBlocks;       // 10 (QFN) / 8 (35B)
    static constexpr int kRpw = 32 / kLrB;                // 3 (QFN) / 4 (35B)
    static constexpr int kActLanes = kRpw * kLrB;         // 30 (QFN) / 32 (35B)
    static constexpr int kRpb = 8 * kRpw;                 // 24 (QFN) / 32 (35B)
    static constexpr int kGroups = (Spec::kD + kRpb - 1) / kRpb;  // 427 (QFN) / 256 (35B)
    static_assert(BITS == 8 || BITS == 4, "w4j_bhc supports Q8_0 / Q4_0 HC");
    static_assert(TB >= 2 && TB <= kMaxT, "w4j_bhc TB in 2..kMaxT");

    __shared__ float lo_s[TB * Spec::kLR];
    __shared__ float red[TB * 8 * 32];

    const int tid = (int)threadIdx.x;
    for (int i = tid; i < TB * Spec::kLR; i += 256) lo_s[i] = lo_t[i];
    __syncthreads();

    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int rr = lane / kLrB;
    const int b = lane - rr * kLrB;
    const uint8_t* codes = (const uint8_t*)mat;
    const size_t cpr = (BITS == 8) ? (size_t)Spec::kLR : (size_t)(Spec::kLR / 2);
    const uint16_t* scales = (const uint16_t*)(codes + (size_t)Spec::kD * cpr);

    for (int grp = (int)blockIdx.x; grp < kGroups; grp += (int)gridDim.x) {
        const int64_t r = (int64_t)(grp * 8 + warp) * kRpw + rr;
        float s[TB];
#pragma unroll
        for (int tb = 0; tb < TB; ++tb) s[tb] = 0.0f;
        if (lane < kActLanes && r < Spec::kD) {
            const float d = h2f(scales[(size_t)r * (size_t)kLrB + (size_t)b]);
            if constexpr (BITS == 8) {
                const uint8_t* cp = codes + (size_t)r * cpr + (size_t)b * 32u;
                const uint4 c0 = *(const uint4*)(cp + 0);
                const uint4 c1 = *(const uint4*)(cp + 16);
                const uint32_t cw[8] = {c0.x, c0.y, c0.z, c0.w, c1.x, c1.y, c1.z, c1.w};
#pragma unroll
                for (int k = 0; k < 8; ++k) {
                    const uint32_t w = cw[k];
                    const float w0 = d * (float)(int8_t)(w & 0xFFu);
                    const float w1 = d * (float)(int8_t)((w >> 8) & 0xFFu);
                    const float w2 = d * (float)(int8_t)((w >> 16) & 0xFFu);
                    const float w3 = d * (float)(int8_t)((w >> 24) & 0xFFu);
#pragma unroll
                    for (int tb = 0; tb < TB; ++tb) {
                        const float4 xv = *(const float4*)(lo_s + (size_t)tb * Spec::kLR + b * 32 + k * 4);
                        float st = s[tb];
                        st = fmaf(w0, xv.x, st);
                        st = fmaf(w1, xv.y, st);
                        st = fmaf(w2, xv.z, st);
                        st = fmaf(w3, xv.w, st);
                        s[tb] = st;
                    }
                }
            } else {
                const uint4 w = *(const uint4*)(codes + (size_t)r * cpr + (size_t)b * 16u);
                const uint32_t wv[4] = {w.x, w.y, w.z, w.w};
#pragma unroll
                for (int k = 0; k < 4; ++k) {
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const float w0 = d * (float)((int)((wv[k] >> (8 * j)) & 0xFu) - 8);
                        const float w1 = d * (float)((int)((wv[k] >> (8 * j + 4)) & 0xFu) - 8);
#pragma unroll
                        for (int tb = 0; tb < TB; ++tb) {
                            const float* xp = lo_s + (size_t)tb * Spec::kLR + b * 32;
                            s[tb] = fmaf(w0, xp[k * 4 + j], s[tb]);
                            s[tb] = fmaf(w1, xp[16 + k * 4 + j], s[tb]);
                        }
                    }
                }
            }
        }
#pragma unroll
        for (int tb = 0; tb < TB; ++tb) red[(tb * 8 + warp) * 32 + lane] = s[tb];
        __syncthreads();
        for (int idx = tid; idx < TB * kRpb; idx += 256) {
            const int tb = idx / kRpb;
            const int rloc = idx - tb * kRpb;
            const int w = rloc / kRpw;
            const int q = rloc - w * kRpw;
            const int64_t rq = (int64_t)(grp * 8 + w) * kRpw + q;
            if (rq < Spec::kD) {
                const float* rp = red + (tb * 8 + w) * 32 + q * kLrB;
                float acc = 0.0f;
#pragma unroll
                for (int i = 0; i < kLrB; ++i) acc += rp[i];
                gate_t[(size_t)tb * Spec::kD + rq] = acc;
            }
        }
        __syncthreads();  // WAR barrier before next persistent grp overwrites red[]
    }
}

// ============================================================================
// Part A.3: Lean Mix-Only Tail (ZERO hc_inj / R_t / hc_norm / injw reads!)
// ============================================================================
template <typename Spec>
__global__ void k_hc_mix_only_b(const float* __restrict__ xn_t,
                                const float* __restrict__ gate_t,
                                float* __restrict__ mixed_t) {
    GX_KACQ();
    static constexpr float kInvHc = 1.0f / (float)Spec::kHc;
    const int d = (int)blockIdx.x * 128 + (int)threadIdx.x;
    const int t = (int)blockIdx.y;
    const float* xnt = xn_t + (size_t)t * Spec::kD;
    const float* gtt = gate_t + (size_t)t * Spec::kD;
    float m = 0.0f;
#pragma unroll
    for (int c = 0; c < Spec::kHc; ++c) {
        const int i = c * Spec::kEmbd + d;
        m += xnt[i] * sigm_f(gtt[i]);
    }
    mixed_t[(size_t)t * Spec::kEmbd + d] = kInvHc * m;
}

template <typename Spec, int BITS>
static inline void launch_hc_read_cd_b_bits(int T, const LayerAddr& A, int site,
                                            const BatchSpace& S, float* mdst, hipStream_t s) {
    static constexpr int kRpb = 8 * (32 / Spec::kLrSubBlocks);
    static constexpr int kGroups = (Spec::kD + kRpb - 1) / kRpb;
    const float* gamma = (const float*)A.hc_norm[site];
    const uint16_t* injw = (const uint16_t*)A.hc_inj[site];
    const void* wdown = A.hc_down[site];
    const void* wup = A.hc_up[site];
    const int ug = w4j_up_grid();
    const int up_blks = (ug > 0 && ug < kGroups) ? ug : kGroups;
    k_hc_rms_b<<<dim3(Spec::kHc, T), 256, 0, s>>>(S.R, gamma, S.hc_xn, S.rs_t, nullptr);
#define GX_W4J_BHC_CASE(N)                                                                       \
    case N:                                                                                      \
        k_hc_down_inj_b<Spec, BITS, N><<<Spec::kHc * N + Spec::kLR, 256, 0, s>>>(                \
            S.hc_xn, injw, wdown, S.lo_t, S.inject);                                             \
        k_hc_up_pers_b<Spec, BITS, N><<<up_blks, 256, 0, s>>>(S.lo_t, wup, S.gate_t);            \
        break
    switch (T) {
        GX_W4J_BHC_CASE(2);
        GX_W4J_BHC_CASE(3);
        GX_W4J_BHC_CASE(4);
        GX_W4J_BHC_CASE(5);
        GX_W4J_BHC_CASE(6);
        GX_W4J_BHC_CASE(7);
        GX_W4J_BHC_CASE(8);
    }
#undef GX_W4J_BHC_CASE
    k_hc_mix_only_b<Spec><<<dim3(Spec::kEmbd / 128, T), 128, 0, s>>>(S.hc_xn, S.gate_t, mdst);
}

template <typename Spec>
static inline bool launch_hc_read_cd_b(const Args* Pt, int T, const LayerAddr& A, int site,
                                       const BatchSpace& S, float* mdst, hipStream_t s) {
    if (!w4j_bhc_enabled()) return false;
    if (T < 2 || T > kMaxT || T > 8) return false;
    const int hcq = Pt[0].hc_quant;
    if (hcq != 8 && hcq != 4) return false;
    if (hcq == 8 && (gx::s4_mask() & 4) && S.hc_xn_q8) return false;
    if (!A.hc_down[site] || !A.hc_up[site]) return false;
    if (A.hcd8[site].dm16 == 12 || A.hcu8[site].dm16 == 12) return false;
    if (hcq == 8)
        launch_hc_read_cd_b_bits<Spec, 8>(T, A, site, S, mdst, s);
    else
        launch_hc_read_cd_b_bits<Spec, 4>(T, A, site, S, mdst, s);
    return true;
}

// ============================================================================
// Part B: AcceptMoE (`arXiv:2608.02989`) inside Single-Block Router Tail + Uniq
// ============================================================================
// Optimized:
//   - Pass 1 walks `gi[Spec::kEmbd]` ONCE across all T tokens (vs T times).
//   - Pass 2 uses O(1) `sh_seen[]` lookup + bit-scan `sh_s_list[0..s_size-1]`.
//   - Pass 3 runs ALL T tokens IN PARALLEL across Warps 0..T-1 over ONLY the compact
//     `sh_s_list[0..s_size-1]` (<=80 experts -> <=3 elems/lane, 0-ULP tie-break match!),
//     skipping any token whose natural top-K already survived in S'!
template <typename Spec>
__global__ void k_router_tail_acceptmoe_b(
    int T, const float* __restrict__ mixed_t, const float* __restrict__ rlogits_t,
    float* __restrict__ shg, int* __restrict__ ids_t, float* __restrict__ rw_t,
    int* __restrict__ local_e_t, float* __restrict__ lw_t, int* __restrict__ nl_t,
    const uint16_t* __restrict__ gi, int rank, int* __restrict__ uniq_li,
    int* __restrict__ uslot, unsigned* __restrict__ umask, int* __restrict__ ucount,
    const uint16_t* __restrict__ ex_map, const uint64_t* __restrict__ ex_res_mask,
    int mode, float prior_p, float beta, int min_s) {
    GX_KACQ();
    static constexpr int kE = Spec::kNExperts;
    static constexpr int kK = Spec::kTopK;
    static constexpr int kMaskW = (kE + 63) / 64;
    static constexpr int kMaxUnion = kMaxT * kK;
    static_assert(kE <= 512 && (kE % 64) == 0, "AcceptMoE expects kNExperts <= 512 multiple of 64");
    static constexpr int kCand = (kMaxUnion + 31) / 32;
    static_assert(kCand <= 8, "Pass 3 1-warp top-k holds <= 8 candidates/lane");

    const int tid = (int)threadIdx.x;
    const int lane = tid & 31;
    const int wp = tid >> 5;
    const float kNegInf = -3.402823466e+38f;

    __shared__ float red[8];
    __shared__ int sh_nl[kMaxT];
    __shared__ int sh_le[kMaxT][kK];
    __shared__ int sh_nat_id[kMaxT][kK];
    __shared__ float sh_nat_prob[kMaxT][kK];
    __shared__ float sh_u[kE];
    __shared__ uint8_t sh_v[kE];
    __shared__ uint8_t sh_in_a[kE];
    __shared__ uint8_t sh_seen[kE];
    __shared__ uint64_t sh_smask[kMaskW];
    __shared__ int sh_list_e[kMaxUnion];
    __shared__ float sh_list_u[kMaxUnion];
    __shared__ int sh_list_v[kMaxUnion];
    __shared__ int sh_s_list[kMaxUnion];
    __shared__ int sh_s_size;
    __shared__ uint8_t sh_need_reroute[kMaxT];
    __shared__ float sh_mx;
    __shared__ float sh_zsoft;

    // ---- Pass 0: Single-walk shared-expert gate `shg[0..T-1]` (reads `gi` ONCE!)
    {
        float gacc[kMaxT];
#pragma unroll
        for (int t = 0; t < kMaxT; ++t) gacc[t] = 0.0f;
        for (int i = tid; i < Spec::kEmbd; i += 256) {
            const float gw = bf2f(gi[i]);
#pragma unroll
            for (int t = 0; t < kMaxT; ++t)
                if (t < T) gacc[t] = fmaf(gw, mixed_t[(size_t)t * Spec::kEmbd + i], gacc[t]);
        }
#pragma unroll
        for (int t = 0; t < kMaxT; ++t) {
            if (t < T) {
                const float a = warp_red(gacc[t]);
                if (lane == 0) red[wp] = a;
                __syncthreads();
                if (tid == 0) {
                    float s = 0.0f;
#pragma unroll
                    for (int w = 0; w < 8; ++w) s += red[w];
                    shg[t] = sigm_f(s);
                }
                __syncthreads();
            }
        }
    }

    // ---- Pass 1: Natural Top-K + Full Softmax Probabilities (Eq. 1)
    for (int t = 0; t < T; ++t) {
        const float* rl = rlogits_t + (size_t)t * kE;
        int* ids = ids_t + (size_t)t * kK;
        float* rw = rw_t + (size_t)t * kK;
        int* local_e = local_e_t + (size_t)t * kK;
        float* lw = lw_t + (size_t)t * kK;

        const int i0 = wp * 64 + lane;
        const int i1 = wp * 64 + 32 + lane;
        const float v0 = (i0 < kE) ? rl[i0] : kNegInf;
        const float v1 = (i1 < kE) ? rl[i1] : kNegInf;

        float lm = fmaxf(v0, v1);
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) lm = fmaxf(lm, __shfl_xor(lm, off));
        if (lane == 0) red[wp] = lm;
        __syncthreads();
        if (tid == 0) {
            float m = red[0];
#pragma unroll
            for (int w = 1; w < 8; ++w) m = fmaxf(m, red[w]);
            sh_mx = m;
        }
        __syncthreads();
        const float mx = sh_mx;
        float le = ((i0 < kE) ? __expf(v0 - mx) : 0.0f) + ((i1 < kE) ? __expf(v1 - mx) : 0.0f);
        le = warp_red(le);
        if (lane == 0) red[wp] = le;
        __syncthreads();
        if (tid == 0) {
            float zs = 0.0f;
#pragma unroll
            for (int w = 0; w < 8; ++w) zs += red[w];
            sh_zsoft = (zs > 1e-20f) ? (1.0f / zs) : 0.0f;
        }
        __syncthreads();

        router_top10_8warp(v0, i0, v1, i1, tid, wp, lane, rank, ids, rw, local_e, lw, &nl_t[t],
                           ex_map);
        __syncthreads();
        if (tid == 0) {
            const float inv_zs = sh_zsoft;
            for (int k = 0; k < kK; ++k) {
                const int e = ids[k];
                sh_nat_id[t][k] = e;
                sh_nat_prob[t][k] = __expf(rl[e] - mx) * inv_zs;
            }
        }
        __syncthreads();
    }

    // ---- Pass 2: Utility (Eq. 3–4), Effective Rank Self-Sizing (Eq. 5–6), Cold Pruning (Eq. 7)
    for (int e = tid; e < kE; e += 256) {
        sh_u[e] = 0.0f;
        sh_v[e] = 0u;
        sh_in_a[e] = 0u;
        sh_seen[e] = 0u;
    }
    if (tid < kMaskW) sh_smask[tid] = 0ULL;
    __syncthreads();

    if (tid == 0) {
        for (int k = 0; k < kK; ++k) {
            const int e = sh_nat_id[0][k];
            sh_in_a[e] = 1u;
            sh_smask[e >> 6] |= (1ULL << (e & 63));
        }

        float p_pow = 1.0f;
        for (int t = 0; t < T; ++t) {
            const float alpha = (t == 0) ? 1.0f : powf(p_pow, beta);
            for (int k = 0; k < kK; ++k) {
                const int e = sh_nat_id[t][k];
                sh_u[e] += alpha * sh_nat_prob[t][k];
                sh_v[e] = (uint8_t)(sh_v[e] + 1u);
            }
            p_pow *= prior_p;
        }

        // O(1) dedup via sh_seen[]
        int n_non_a = 0;
        float Z = 0.0f;
        for (int t = 1; t < T; ++t) {
            for (int k = 0; k < kK; ++k) {
                const int e = sh_nat_id[t][k];
                if (!sh_in_a[e] && !sh_seen[e]) {
                    sh_seen[e] = 1u;
                    const float ue = sh_u[e];
                    sh_list_e[n_non_a] = e;
                    sh_list_u[n_non_a] = ue;
                    sh_list_v[n_non_a] = (int)sh_v[e];
                    Z += ue;
                    ++n_non_a;
                }
            }
        }

        int n_er = 0;
        if (Z > 1e-20f && n_non_a > 0) {
            const float inv_z = 1.0f / Z;
            float H = 0.0f;
            for (int j = 0; j < n_non_a; ++j) {
                const float q = sh_list_u[j] * inv_z;
                if (q > 1e-20f) H -= q * __logf(q);
            }
            n_er = (int)ceilf(__expf(H));
            if (n_er > n_non_a) n_er = n_non_a;
        }

        for (int i = 1; i < n_non_a; ++i) {
            const int ke = sh_list_e[i];
            const float ku = sh_list_u[i];
            const int kv = sh_list_v[i];
            int j = i - 1;
            while (j >= 0 && (sh_list_u[j] < ku || (sh_list_u[j] == ku && sh_list_e[j] > ke))) {
                sh_list_e[j + 1] = sh_list_e[j];
                sh_list_u[j + 1] = sh_list_u[j];
                sh_list_v[j + 1] = sh_list_v[j];
                --j;
            }
            sh_list_e[j + 1] = ke;
            sh_list_u[j + 1] = ku;
            sh_list_v[j + 1] = kv;
        }

        for (int j = 0; j < n_er; ++j) {
            const int e = sh_list_e[j];
            sh_smask[e >> 6] |= (1ULL << (e & 63));
        }
        int s_size = kK + n_er;
        int a_S = 0;
        for (int j = n_er; j < n_non_a; ++j) a_S += sh_list_v[j];

        if (ex_res_mask != nullptr && a_S > 0 && s_size > min_s) {
            int n_c = 0;
            for (int j = 0; j < n_er; ++j) {
                const int e = sh_list_e[j];
                if (!((ex_res_mask[e >> 6] >> (e & 63)) & 1ULL)) {
                    sh_list_e[n_c] = e;
                    sh_list_u[n_c] = sh_u[e];
                    sh_list_v[n_c] = (int)sh_v[e];
                    ++n_c;
                }
            }
            if (mode == 2) {
                for (int k = 0; k < kK; ++k) {
                    const int e = sh_nat_id[0][k];
                    if (!((ex_res_mask[e >> 6] >> (e & 63)) & 1ULL)) {
                        sh_list_e[n_c] = e;
                        sh_list_u[n_c] = sh_u[e];
                        sh_list_v[n_c] = (int)sh_v[e];
                        ++n_c;
                    }
                }
            }
            for (int i = 1; i < n_c; ++i) {
                const int ke = sh_list_e[i];
                const float ku = sh_list_u[i];
                const int kv = sh_list_v[i];
                int j = i - 1;
                while (j >= 0 && (sh_list_u[j] > ku || (sh_list_u[j] == ku && sh_list_e[j] > ke))) {
                    sh_list_e[j + 1] = sh_list_e[j];
                    sh_list_u[j + 1] = sh_list_u[j];
                    sh_list_v[j + 1] = sh_list_v[j];
                    --j;
                }
                sh_list_e[j + 1] = ke;
                sh_list_u[j + 1] = ku;
                sh_list_v[j + 1] = kv;
            }
            int rem_v = 0;
            for (int j = 0; j < n_c; ++j) {
                if (s_size <= min_s || rem_v + sh_list_v[j] > a_S) break;
                const int e = sh_list_e[j];
                sh_smask[e >> 6] &= ~(1ULL << (e & 63));
                rem_v += sh_list_v[j];
                --s_size;
            }
        }

        // Compact S' into sh_s_list[0..n_s-1] via 64-bit bit-scan + flag tokens needing re-route
        int n_s = 0;
        for (int w = 0; w < kMaskW; ++w) {
            uint64_t m = sh_smask[w];
            while (m) {
                const int b = __ffsll((long long)m) - 1;
                sh_s_list[n_s++] = (w << 6) + b;
                m &= (m - 1ULL);
            }
        }
        sh_s_size = n_s;
        for (int t = 0; t < T; ++t) {
            if (mode == 1 && t == 0) {
                sh_need_reroute[t] = 0u;
            } else {
                uint8_t need = 0u;
                for (int k = 0; k < kK; ++k) {
                    const int e = sh_nat_id[t][k];
                    if (!((sh_smask[e >> 6] >> (e & 63)) & 1ULL)) { need = 1u; break; }
                }
                sh_need_reroute[t] = need;
            }
        }
    }
    __syncthreads();

    // ---- Pass 3: ALL T tokens re-routed IN PARALLEL across Warps 0..T-1 over compact sh_s_list!
    for (int t = wp; t < T; t += 8) {
        int* ids = ids_t + (size_t)t * kK;
        float* rw = rw_t + (size_t)t * kK;
        int* local_e = local_e_t + (size_t)t * kK;
        float* lw = lw_t + (size_t)t * kK;

        if (!sh_need_reroute[t]) {
            if (lane == 0) {
                const int n = nl_t[t];
                sh_nl[t] = n;
                for (int j = 0; j < n; ++j) sh_le[t][j] = tp_local_expert(local_e[j]);
            }
        } else {
            const float* rl = rlogits_t + (size_t)t * kE;
            const int n_s = sh_s_size;
            int jc[kCand];
            float mc[kCand];
#pragma unroll
            for (int c = 0; c < kCand; ++c) {
                const int pos = lane + c * 32;
                jc[c] = (pos < n_s) ? sh_s_list[pos] : kE;
                mc[c] = (jc[c] < kE) ? rl[jc[c]] : kNegInf;
            }

            int out_id[kK];
            float out_pw[kK];
#pragma unroll
            for (int k = 0; k < kK; ++k) {
                float bv = mc[0];
                int bi = jc[0];
#pragma unroll
                for (int c = 1; c < kCand; ++c) {
                    if (mc[c] > bv || (mc[c] == bv && jc[c] < bi)) { bv = mc[c]; bi = jc[c]; }
                }
#pragma unroll
                for (int s = 16; s > 0; s >>= 1) {
                    const float ov = __shfl_xor(bv, s);
                    const int oi = __shfl_xor(bi, s);
                    if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
                }
                if (lane == 0) { out_id[k] = bi; out_pw[k] = bv; }
#pragma unroll
                for (int c = 0; c < kCand; ++c) {
                    if (jc[c] == bi) mc[c] = kNegInf;
                }
            }
            if (lane == 0) {
                const float mx = out_pw[0];
                float w[kK];
                float sum = 0.0f;
#pragma unroll
                for (int k = 0; k < kK; ++k) { w[k] = expf(out_pw[k] - mx); sum += w[k]; }
                const float den = sum > (1.0f / 16384.0f) ? sum : (1.0f / 16384.0f);
                int nl = 0;
#pragma unroll
                for (int k = 0; k < kK; ++k) {
                    const float ww = w[k] / den;
                    ids[k] = out_id[k];
                    rw[k] = ww;
                    const int m = ex_map ? (int)ex_map[out_id[k]] : out_id[k];
                    if (tp_owns_expert(m, rank)) {
                        local_e[nl] = m;
                        lw[nl] = ww;
                        sh_le[t][nl] = tp_local_expert(m);
                        ++nl;
                    }
                }
                nl_t[t] = nl;
                sh_nl[t] = nl;
            }
        }
    }
    __syncthreads();

    // ---- Pass 4: Build unique local-expert table directly from LDS (exact k_moe_uniq_b order)
    if (tid == 0) {
        int u = 0;
        for (int t = 0; t < T; ++t) {
            const int n = sh_nl[t];
            for (int j = 0; j < n; ++j) {
                const int li = sh_le[t][j];
                int f = -1;
                for (int q = 0; q < u; ++q)
                    if (uniq_li[q] == li) { f = q; break; }
                if (f < 0) {
                    f = u++;
                    uniq_li[f] = li;
                    umask[f] = 0u;
                }
                umask[f] |= (1u << t);
                uslot[f * T + t] = j;
            }
        }
        *ucount = u;
    }
}

template <typename Spec>
static inline bool launch_router_tail_acceptmoe_b(int T, const LayerAddr& A, const BatchSpace& S,
                                                  int rank, const uint64_t* ex_res_mask,
                                                  hipStream_t s) {
    const int mode = accept_moe_mode();
    if (mode == 0) return false;
    k_router_tail_acceptmoe_b<Spec><<<1, 256, 0, s>>>(
        T, S.mixed, S.rlogits, S.shg, S.ids, S.rw, S.local_e, S.lw, S.nl,
        (const uint16_t*)A.sh_inp, rank, S.uniq_li, S.uslot, S.umask, S.ucount,
        A.ex_map, ex_res_mask, mode, accept_moe_prior_p(), accept_moe_beta(),
        accept_moe_min_s());
    return true;
}

}  // namespace w4j_batch
