// src/kernels/burst_exact.hip — Stage 4 (`v0.2.0`): Lossless 0-ULP Exact Burst Verifier (`T = kMaxT+1 .. 128`)
//
// Included inside `namespace gx::tp2` at the bottom of `src/kernels/tp2_batch.hip`.
//
// Design invariants (GUARDRAILS.md):
//   * 100% 0-ULP bit-exact to sequential `T=1` decode & `T=2..kMaxT` verify (`cos 1.00000000`, `maxabs 0.000000`).
//   * Zero cooperative grid barriers (`0`), zero `AMDGPUPromoteAlloca`, zero new register spills (`SPILL_SUM == 82`).
//   * Zero `PfRun` touch, zero `d0-borrow` eviction, zero GPU-pinned cold-expert weight RAM (`0 B`).
//   * Zero-reload CSR routed MoE: each hit VRAM expert is read ONCE across all `T <= kBurstMaxT` tokens
//     (`k_burst_moe_gu_s50`/`down_s50` on 35B via `load_kq_i8`+`dot_kq_f32`; `k_burst_moe_gu_iq`/`down_iq`
//     on QFN via single-source `gx::iqmoe::dot32_or_rt<WT>` with 100% L1D-hot row reuse; `k_burst_moe_*_q2`
//     on QFN Q2SoA).
//   * Cold experts (`cpu_moe_on`) are sub-batched in `<= kMaxT` slices via `k_cpu_moe_dispatch_b`, with Slice 0
//     overlapped behind the GPU hot-expert CSR pass and exact `k_gemv_comb_ar_2d_s50` / `k_cpu_moe_wait_add_b` fold.
//   * Reuses existing `k_gdn_ssm_split8_s50` (single-launch across all `T`), `k_qsa_prep_fused_b`, `k_idx_q_b`,
//     `k_idx_k_append_b`, `d3_rb::k_gdn_commit_all_b`, `d3_rb::k_ple_ring_push_all_b`, `d3_rb::k_idx_k_append_all_b`,
//     and existing `E.c[r].bs.logits_loc` with early-exit sliced `lm_head` (0 B extra logit VRAM).
#pragma once

namespace burst_ex {

static constexpr int kBurstMaxT = gx::ActiveSpec::kBurstMaxT;

static inline bool burst_env_enabled() {
    static const bool on = []() {
        const char* e = std::getenv("GX_BURST_EXACT");
        return (e && e[0] == '1');
    }();
    return on;
}

static inline int burst_max_t_cfg() {
    static const int v = []() {
        const char* e = std::getenv("GX_BURST_MAX_T");
        int n = (e && *e) ? std::atoi(e) : kBurstMaxT;
        if (n < kMaxT + 1) n = kMaxT + 1;
        if (n > kBurstMaxT) n = kBurstMaxT;
        return n;
    }();
    return v;
}

struct BurstSlice {
    int off;
    int len;
};

// Partition T > kMaxT into slices where EVERY slice satisfies 2 <= len <= kMaxT
// (so every batched helper taking TB in [2..kMaxT] runs at full speed with zero T==1 tail).
static inline int make_burst_slices(int T, BurstSlice* out) {
    int n = 0;
    int s0 = 0;
    while (s0 < T) {
        const int rem = T - s0;
        int cT = rem;
        if (rem > kMaxT) {
            cT = (rem == kMaxT + 1) ? (kMaxT - 1) : kMaxT;
        }
        out[n].off = s0;
        out[n].len = cT;
        ++n;
        s0 += cT;
    }
    return n;
}

// ============================================================================
// Per-Card Burst Arena (isolated from BatchSpace & PfRun; rollback history
// automatically drops to zero-VRAM mapped pinned host RAM on tight-VRAM packs)
// ============================================================================
struct BurstCard {
    bool ready = false;
    int  dev = 0;
    int  maxt = 0;
    int  df2_n_taps = 0;
    bool rb_in_vram = false;
    size_t vram_bytes = 0;
    size_t host_bytes = 0;

    // Active single-layer VRAM buffers [maxt][...]
    float* R = nullptr;
    float* mixed = nullptr;
    float* block_out = nullptr;
    float* qkv = nullptr;
    float* z = nullptr;
    float* y = nullptr;
    float* ssmo = nullptr;
    float* sh_out = nullptr;
    float* routed = nullptr;
    float* hbuf = nullptr;
    float* sh_h = nullptr;
    float* qg = nullptr;
    float* kv = nullptr;
    float* attn_o = nullptr;
    float* ple_emb = nullptr;
    float* rlogits = nullptr;
    float* inject = nullptr;
    int*   pos = nullptr;
    int*   ids = nullptr;
    int*   local_e = nullptr;
    int*   nl = nullptr;
    float* rw = nullptr;
    float* lw = nullptr;
    float* shg = nullptr;
    float* xn_t = nullptr;
    float* idx_q_t = nullptr;
    float* idx_sel_t = nullptr;
    int*   idx_nsel_t = nullptr;
    float* idx_ktmp_cur = nullptr;      // [maxt][128] VRAM scratch when !rb_in_vram
    gxi::BlockQ8_1* mixed_q8 = nullptr;
    gxi::BlockQ8_1* ssmo_q8 = nullptr;
    gxi::BlockQ8_1* attn_o_q8 = nullptr;
    gxi::BlockQ8_1* sh_q8 = nullptr;
    float* hc_xn = nullptr;             // [maxt][kD] single-pass HC RMS output
    float* lo_t = nullptr;              // [maxt][kLR] single-pass HC down output
    float* rs_t = nullptr;              // [maxt][kHc] single-pass HC RMS inv-scale
    float* down_part = nullptr;         // [maxt][kTopK][kEmbd]
    float* df2_tap = nullptr;           // Card 0 only: [maxt][df2_n_taps * kEmbd]

    // CSR routed-MoE plan buffers (VRAM, tiny ~20 KB)
    int* csr_nhot = nullptr;            // [1]
    int* csr_li   = nullptr;            // [kLocExp]
    int* csr_off  = nullptr;            // [kLocExp]
    int* csr_cnt  = nullptr;            // [kLocExp]
    int* csr_tok  = nullptr;            // [maxt * kTopK]
    int* csr_slot = nullptr;            // [maxt * kTopK]

    // Per-layer rollback arrays (qkv_t & idx_ktmp_t drop to 0-VRAM mapped host RAM on tight packs;
    // ab_t is <1 MiB so it ALWAYS stays in VRAM -> 35-60x faster rollback with 0 mixed0 traffic!)
    float* qkv_t = nullptr;             // device pointer [kGdnLayers][maxt][kGdnQkvLoc]
    float* ab_t = nullptr;              // VRAM device pointer [kGdnLayers][maxt][2 * kLocVHeads]
    float* idx_ktmp_t = nullptr;        // device pointer [kQsaSlots][maxt][128]
    float* h_qkv_t = nullptr;           // host pointer to free if !rb_in_vram
    float* h_idx_ktmp_t = nullptr;
};

struct BurstHost {
    bool ready = false;
    int  maxt = 0;
    float* emb_pin = nullptr;           // [maxt][kD]
    float* ple_pin = nullptr;           // [maxt][kEmbd]
    int*   pos_pin = nullptr;           // [maxt]
};

struct BurstCtx {
    BurstCard c[2];
    BurstHost h;
    gx::v04::w4::V04BurstArena<gx::ActiveSpec> v04_ar[2];  // Lazy TP=2 single-pass AR ring (0 B idle)
    bool ready = false;
    int  maxt = 0;
};

static inline void burst_card_free(BurstCard& B) {
    if (!B.ready && !B.R && !B.h_qkv_t && !B.qkv_t) return;
    (void)hipSetDevice(B.dev);
    auto fd = [](auto*& p) {
        if (p) { (void)hipFree((void*)p); p = nullptr; }
    };
    auto fh = [](auto*& p) {
        if (p) { (void)hipHostFree((void*)p); p = nullptr; }
    };
    fd(B.R); fd(B.mixed); fd(B.block_out); fd(B.qkv); fd(B.z); fd(B.y); fd(B.ssmo);
    fd(B.sh_out); fd(B.routed); fd(B.hbuf); fd(B.sh_h); fd(B.qg); fd(B.kv); fd(B.attn_o);
    fd(B.ple_emb); fd(B.rlogits); fd(B.inject); fd(B.pos); fd(B.ids); fd(B.local_e);
    fd(B.nl); fd(B.rw); fd(B.lw); fd(B.shg); fd(B.xn_t); fd(B.idx_q_t); fd(B.idx_sel_t);
    fd(B.idx_nsel_t); fd(B.idx_ktmp_cur); fd(B.mixed_q8); fd(B.ssmo_q8); fd(B.attn_o_q8);
    fd(B.sh_q8); fd(B.hc_xn); fd(B.lo_t); fd(B.rs_t);
    fd(B.down_part); fd(B.df2_tap);
    fd(B.csr_nhot); fd(B.csr_li); fd(B.csr_off); fd(B.csr_cnt); fd(B.csr_tok); fd(B.csr_slot);
    fd(B.ab_t);
    if (B.rb_in_vram) {
        fd(B.qkv_t);
        fd(B.idx_ktmp_t);
    } else {
        fh(B.h_qkv_t);
        fh(B.h_idx_ktmp_t);
        B.qkv_t = nullptr;
        B.idx_ktmp_t = nullptr;
    }
    B = BurstCard{};
}

static inline void burst_host_free(BurstHost& H) {
    if (H.emb_pin) { (void)hipHostFree(H.emb_pin); H.emb_pin = nullptr; }
    if (H.ple_pin) { (void)hipHostFree(H.ple_pin); H.ple_pin = nullptr; }
    if (H.pos_pin) { (void)hipHostFree(H.pos_pin); H.pos_pin = nullptr; }
    H = BurstHost{};
}

static inline void burst_free(BurstCtx& C) {
    for (int r = 0; r < gx::ActiveSpec::kTP; ++r) C.v04_ar[r].free_arena();
    for (int r = 0; r < gx::ActiveSpec::kTP; ++r) burst_card_free(C.c[r]);
    burst_host_free(C.h);
    C.ready = false;
    C.maxt = 0;
}

// v0.4.0 Stage W4: Lazy TP=2 single-pass AR bounce ring (0 B VRAM on TP=1, 64 B/card on TP=2;
// reuses BurstCard active buffers directly with zero duplicate VRAM).
static inline bool burst_v04_ar_ensure(BurstCtx& C, const int devs[2]) {
    if constexpr (gx::ActiveSpec::kTP <= 1) {
        (void)C; (void)devs;
        return true;
    } else {
        const size_t need_stride = (size_t)C.maxt * (size_t)kEmbd;
        if (C.v04_ar[0].ar_ready && C.v04_ar[1].ar_ready &&
            C.v04_ar[0].ar_stride_f >= need_stride) {
            return true;
        }
        C.v04_ar[0].free_arena();
        C.v04_ar[1].free_arena();
        auto& a0 = C.v04_ar[0];
        auto& a1 = C.v04_ar[1];
        a0.dev = devs[0];
        a1.dev = devs[1];
        a0.maxt = a1.maxt = C.maxt;
        a0.ar_stride_f = a1.ar_stride_f = need_stride;
        const size_t seq_b  = (size_t)gx::v04::w4::kV04ArMaxBlocks * sizeof(unsigned);
        const size_t buf_b  = (size_t)gx::v04::w4::kV04ArSlots * need_stride * sizeof(float);
        const size_t flag_b = (size_t)gx::v04::w4::kV04ArSlots *
                              (size_t)gx::v04::w4::kV04ArFlagPerSlot * sizeof(unsigned);
        const unsigned flg = hipHostMallocPortable | hipHostMallocMapped;
        if (hipSetDevice(devs[0]) != hipSuccess) return false;
        if (hipMalloc((void**)&a0.ar_bar_seq, seq_b) != hipSuccess) { a0.free_arena(); return false; }
        (void)hipMemset(a0.ar_bar_seq, 0, seq_b);
        for (int r = 0; r < 2; ++r) {
            if (hipHostMalloc((void**)&a0.h_ar_buf[r], buf_b, flg) != hipSuccess ||
                hipHostMalloc((void**)&a0.h_ar_flag[r], flag_b, flg) != hipSuccess) {
                a0.free_arena();
                return false;
            }
            std::memset(a0.h_ar_buf[r], 0, buf_b);
            std::memset(a0.h_ar_flag[r], 0, flag_b);
        }
        if (hipHostGetDevicePointer((void**)&a0.ar_binbox_self, a0.h_ar_buf[0], 0) != hipSuccess ||
            hipHostGetDevicePointer((void**)&a0.ar_binbox_peer, a0.h_ar_buf[1], 0) != hipSuccess ||
            hipHostGetDevicePointer((void**)&a0.ar_bflag_self, a0.h_ar_flag[0], 0) != hipSuccess ||
            hipHostGetDevicePointer((void**)&a0.ar_bflag_peer, a0.h_ar_flag[1], 0) != hipSuccess) {
            a0.free_arena();
            return false;
        }
        a0.ar_owns_host = true;
        a0.ar_ready = true;
        a0.vram_bytes_ = seq_b;
        a0.host_bytes_ = 2u * (buf_b + flag_b);

        if (hipSetDevice(devs[1]) != hipSuccess) { a0.free_arena(); return false; }
        if (hipMalloc((void**)&a1.ar_bar_seq, seq_b) != hipSuccess) {
            a1.free_arena(); a0.free_arena(); return false;
        }
        (void)hipMemset(a1.ar_bar_seq, 0, seq_b);
        if (hipHostGetDevicePointer((void**)&a1.ar_binbox_self, a0.h_ar_buf[1], 0) != hipSuccess ||
            hipHostGetDevicePointer((void**)&a1.ar_binbox_peer, a0.h_ar_buf[0], 0) != hipSuccess ||
            hipHostGetDevicePointer((void**)&a1.ar_bflag_self, a0.h_ar_flag[1], 0) != hipSuccess ||
            hipHostGetDevicePointer((void**)&a1.ar_bflag_peer, a0.h_ar_flag[0], 0) != hipSuccess) {
            a1.free_arena(); a0.free_arena(); return false;
        }
        a1.ar_owns_host = false;
        a1.ar_ready = true;
        a1.vram_bytes_ = seq_b;
        return true;
    }
}

static inline bool burst_card_alloc(BurstCard& B, int dev, int maxt, int df2_n_taps, bool allow_rb_vram) {
    burst_card_free(B);
    B.dev = dev;
    B.maxt = maxt;
    B.df2_n_taps = df2_n_taps;
    GXH(hipSetDevice(dev));

    const size_t T = (size_t)maxt;
    size_t vbytes = 0;
    auto ad = [&](auto*& p, size_t n_elems) -> bool {
        const size_t nb = (n_elems ? n_elems : 1u) * sizeof(*p);
        hipError_t e = hipMalloc((void**)&p, nb);
        if (e != hipSuccess) return false;
        (void)hipMemset(p, 0, nb);
        vbytes += nb;
        return true;
    };

    const bool ok =
        ad(B.R, T * (size_t)kD) &&
        ad(B.mixed, T * (size_t)kEmbd) &&
        ad(B.block_out, T * (size_t)kEmbd) &&
        ad(B.qkv, T * (size_t)kGdnQkvLoc) &&
        ad(B.z, T * (size_t)kGdnGateLoc) &&
        ad(B.y, T * (size_t)kGdnQkvLoc) &&
        ad(B.ssmo, T * (size_t)kGdnGateLoc) &&
        ad(B.sh_out, T * (size_t)kEmbd) &&
        ad(B.routed, T * (size_t)kEmbd) &&
        ad(B.hbuf, T * (size_t)kTopK * (size_t)kFfn) &&
        ad(B.sh_h, T * (size_t)kFfn) &&
        ad(B.qg, T * (size_t)kQsaQLoc) &&
        ad(B.kv, T * (size_t)(2 * kLocKvHeads * kHeadDim)) &&
        ad(B.attn_o, T * (size_t)kQsaOutKLoc) &&
        ad(B.ple_emb, T * (size_t)kEmbd) &&
        ad(B.rlogits, T * (size_t)kExperts) &&
        ad(B.inject, T * (size_t)kHc) &&
        ad(B.pos, T) &&
        ad(B.ids, T * (size_t)kTopK) &&
        ad(B.local_e, T * (size_t)kTopK) &&
        ad(B.nl, T) &&
        ad(B.rw, T * (size_t)kTopK) &&
        ad(B.lw, T * (size_t)kTopK) &&
        ad(B.shg, T) &&
        ad(B.xn_t, T * (size_t)kD) &&
        ad(B.idx_q_t, T * 512u) &&
        ad(B.idx_sel_t, T * 2056u) &&
        ad(B.idx_nsel_t, T) &&
        ad(B.idx_ktmp_cur, T * 128u) &&
        ad(B.mixed_q8, T * (size_t)(kEmbd >> 5)) &&
        ad(B.ssmo_q8, T * (size_t)(kGdnGateLoc >> 5)) &&
        ad(B.attn_o_q8, T * (size_t)(kQsaOutKLoc >> 5)) &&
        ((gx::ActiveSpec::kTP > 1) || ad(B.sh_q8, T * (size_t)(kFfn >> 5))) &&
        ((gx::ActiveSpec::kTP > 1) || ad(B.hc_xn, T * (size_t)kD)) &&
        ((gx::ActiveSpec::kTP > 1) || ad(B.lo_t, T * (size_t)kLR)) &&
        ((gx::ActiveSpec::kTP > 1) || ad(B.rs_t, T * (size_t)kHc)) &&
        ad(B.down_part, T * (size_t)kTopK * (size_t)kEmbd) &&
        (df2_n_taps <= 0 || ad(B.df2_tap, T * (size_t)df2_n_taps * (size_t)kEmbd)) &&
        ad(B.csr_nhot, 1u) &&
        ad(B.csr_li, (size_t)kLocExp) &&
        ad(B.csr_off, (size_t)kLocExp) &&
        ad(B.csr_cnt, (size_t)kLocExp) &&
        ad(B.csr_tok, T * (size_t)kTopK) &&
        ad(B.csr_slot, T * (size_t)kTopK) &&
        ad(B.ab_t, (size_t)gx::ActiveSpec::kGdnLayers * T * (size_t)(2 * kLocVHeads));
    if (!ok) {
        burst_card_free(B);
        return false;
    }

    const size_t qkv_el = (size_t)gx::ActiveSpec::kGdnLayers * T * (size_t)kGdnQkvLoc;
    const size_t idx_el = (size_t)kQsaSlots * T * 128u;
    const size_t rb_bytes = (qkv_el + idx_el) * sizeof(float);

    size_t fr = 0, tot = 0;
    (void)hipMemGetInfo(&fr, &tot);
    // Keep qkv_t rollback history in VRAM ONLY when card has plenty of headroom (e.g. 35B TP=2);
    // on tight-VRAM packs (35B TP=1, QFN IQ3_S/Q4XL), use zero-VRAM mapped host RAM so 0 experts
    // are displaced, while tiny (<1 MiB) ab_t stays in VRAM so rollback skips 128x mixed0 reads!
    const bool use_vram_rb = allow_rb_vram && (fr >= rb_bytes + (size_t)1024u * 1024u * 1024u);
    if (use_vram_rb) {
        B.rb_in_vram = true;
        if (!ad(B.qkv_t, qkv_el) || !ad(B.idx_ktmp_t, idx_el)) {
            burst_card_free(B);
            return false;
        }
    } else {
        B.rb_in_vram = false;
        const unsigned flg = hipHostMallocPortable | hipHostMallocMapped;
        auto ah = [&](float*& hp, float*& dp, size_t nel) -> bool {
            const size_t nb = nel * sizeof(float);
            if (hipHostMalloc((void**)&hp, nb, flg) != hipSuccess) return false;
            std::memset(hp, 0, nb);
            if (hipHostGetDevicePointer((void**)&dp, hp, 0) != hipSuccess) return false;
            B.host_bytes += nb;
            return true;
        };
        if (!ah(B.h_qkv_t, B.qkv_t, qkv_el) || !ah(B.h_idx_ktmp_t, B.idx_ktmp_t, idx_el)) {
            burst_card_free(B);
            return false;
        }
    }

    B.vram_bytes = vbytes;
    B.ready = true;
    return true;
}

static inline bool burst_alloc(BurstCtx& C, const int devs[2], int maxt, int df2_n_taps) {
    burst_free(C);
    if (maxt < kMaxT + 1) maxt = kMaxT + 1;
    if (maxt > kBurstMaxT) maxt = kBurstMaxT;

    // Symmetric VRAM-rollback decision across TP ranks: only place rollback arrays in VRAM
    // on 35B TP=2 where both cards have abundant headroom (>12 GiB free before expert pool,
    // and >8 GiB free even after all 256 experts). Tight packs (QFN, 35B TP=1) always keep
    // rollback history in 0-VRAM mapped host RAM so 0 experts are evicted.
    const bool allow_rb_vram = (gx::ActiveSpec::kEmbd <= 2048 && gx::ActiveSpec::kTP > 1);
    for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
        if (!burst_card_alloc(C.c[r], devs[r], maxt, (r == 0) ? df2_n_taps : 0, allow_rb_vram)) {
            burst_free(C);
            return false;
        }
    }
    const unsigned flg = hipHostMallocPortable | hipHostMallocMapped;
    GXH(hipSetDevice(devs[0]));
    if (hipHostMalloc((void**)&C.h.emb_pin, (size_t)maxt * (size_t)kD * sizeof(float), flg) != hipSuccess ||
        hipHostMalloc((void**)&C.h.ple_pin, (size_t)maxt * (size_t)kEmbd * sizeof(float), flg) != hipSuccess ||
        hipHostMalloc((void**)&C.h.pos_pin, (size_t)maxt * sizeof(int), flg) != hipSuccess) {
        burst_free(C);
        return false;
    }
    C.h.maxt = maxt;
    C.h.ready = true;
    C.maxt = maxt;
    C.ready = true;
    return true;
}

// Lightweight zero-copy BatchSpace view over slice [s0, s0 + cT) of BurstCard B,
// reusing S0's existing per-slice scratch buffers (hc_xn, lo_t, qsa_part_b, logits_loc, ssm_tmp, aux_*).
static inline BatchSpace burst_slice_view(const BurstCard& B, const BatchSpace& S0, int s0) {
    BatchSpace sv = S0;
    sv.maxt       = B.maxt;
    sv.R          = B.R + (size_t)s0 * (size_t)kD;
    sv.mixed      = B.mixed + (size_t)s0 * (size_t)kEmbd;
    sv.block_out  = B.block_out + (size_t)s0 * (size_t)kEmbd;
    sv.qkv        = B.qkv + (size_t)s0 * (size_t)kGdnQkvLoc;
    sv.z          = B.z + (size_t)s0 * (size_t)kGdnGateLoc;
    sv.y          = B.y + (size_t)s0 * (size_t)kGdnQkvLoc;
    sv.ssmo       = B.ssmo + (size_t)s0 * (size_t)kGdnGateLoc;
    sv.sh_out     = B.sh_out + (size_t)s0 * (size_t)kEmbd;
    sv.routed     = B.routed + (size_t)s0 * (size_t)kEmbd;
    sv.hbuf       = B.hbuf + (size_t)s0 * (size_t)kTopK * (size_t)kFfn;
    sv.sh_h       = B.sh_h + (size_t)s0 * (size_t)kFfn;
    sv.qg         = B.qg + (size_t)s0 * (size_t)kQsaQLoc;
    sv.kv         = B.kv + (size_t)s0 * (size_t)(2 * kLocKvHeads * kHeadDim);
    sv.attn_o     = B.attn_o + (size_t)s0 * (size_t)kQsaOutKLoc;
    sv.ple_emb    = B.ple_emb + (size_t)s0 * (size_t)kEmbd;
    sv.rlogits    = B.rlogits + (size_t)s0 * (size_t)kExperts;
    sv.inject     = B.inject + (size_t)s0 * (size_t)kHc;
    sv.pos        = B.pos + s0;
    sv.ids        = B.ids + (size_t)s0 * (size_t)kTopK;
    sv.local_e    = B.local_e + (size_t)s0 * (size_t)kTopK;
    sv.nl         = B.nl + s0;
    sv.rw         = B.rw + (size_t)s0 * (size_t)kTopK;
    sv.lw         = B.lw + (size_t)s0 * (size_t)kTopK;
    sv.shg        = B.shg + s0;
    sv.xn_t       = B.xn_t + (size_t)s0 * (size_t)kD;
    sv.idx_q_t    = B.idx_q_t + (size_t)s0 * 512u;
    sv.idx_sel_t  = B.idx_sel_t + (size_t)s0 * 2056u;
    sv.idx_nsel_t = B.idx_nsel_t + s0;
    sv.mixed_q8   = B.mixed_q8 + (size_t)s0 * (size_t)(kEmbd >> 5);
    sv.ssmo_q8    = B.ssmo_q8 + (size_t)s0 * (size_t)(kGdnGateLoc >> 5);
    sv.attn_o_q8  = B.attn_o_q8 + (size_t)s0 * (size_t)(kQsaOutKLoc >> 5);
    sv.down_part  = B.down_part + (size_t)s0 * (size_t)kTopK * (size_t)kEmbd;
    sv.qkv_t      = B.qkv_t;
    sv.mixed0     = nullptr;
    sv.idx_ktmp_t = B.idx_ktmp_t;
    sv.df2_tap    = nullptr;   // Burst handles DFlash-2 taps explicitly across all T tokens
    return sv;
}

// ============================================================================
// Device Kernels (0 spills, 0 AMDGPUPromoteAlloca, 0 grid barriers)
// ============================================================================

__global__ void __launch_bounds__(256, 4)
k_burst_copy_f4(float* __restrict__ dst, const float* __restrict__ src, size_t n4) {
    GX_KACQ();
    const size_t tid = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;
    const size_t str = (size_t)gridDim.x * (size_t)blockDim.x;
    const float4* s4 = reinterpret_cast<const float4*>(src);
    float4* d4 = reinterpret_cast<float4*>(dst);
    for (size_t i = tid; i < n4; i += str) d4[i] = s4[i];
}

// Pack precomputed (beta, log_g) from `B.block_out[t][0..2*kVH-1]` into tiny VRAM `ab_L` (<1 us).
template <typename Spec>
__global__ void __launch_bounds__(64, 8)
k_burst_pack_ab(const float* __restrict__ bo_t, float* __restrict__ ab_L) {
    GX_KACQ();
    static constexpr int kVH = Spec::kLocVHeads;
    static_assert(2 * kVH <= 128, "k_burst_pack_ab expects 2 * kLocVHeads <= 128");
    const int t = (int)blockIdx.x;
    for (int i = (int)threadIdx.x; i < 2 * kVH; i += 64) {
        ab_L[(size_t)t * (size_t)(2 * kVH) + (size_t)i] =
            bo_t[(size_t)t * (size_t)Spec::kEmbd + (size_t)i];
    }
}

// 0-ULP fallback alpha/beta precompute when `!all_precomp_ab` (e.g. GX_S50_MASK=0 / GX_S505_GDN=0).
template <typename Spec>
__global__ void __launch_bounds__(256, 4)
k_burst_compute_ab(const uint16_t* __restrict__ alpha_base, const uint16_t* __restrict__ beta_base,
                   const float* __restrict__ av, const float* __restrict__ dv,
                   const float* __restrict__ mixed_t, float* __restrict__ ab_L, int T) {
    GX_KACQ();
    static constexpr int HD = Spec::kGdnHeadDim;
    static constexpr int kVH = Spec::kLocVHeads;
    const int lv = (int)blockIdx.x;
    const int tid = (int)threadIdx.x;
    const int is_b = tid >> 7;
    const int lt = tid & 127;
    const uint16_t* wrow = (is_b ? beta_base : alpha_base) + (size_t)lv * (size_t)Spec::kEmbd;
    __shared__ float sm[2][128];
    __shared__ float res[2];
    for (int t = 0; t < T; ++t) {
        const float* mixt = mixed_t + (size_t)t * (size_t)Spec::kEmbd;
        float s = 0.0f;
        for (int it = 0; it < Spec::kGdnAbIters4; ++it) {
            const int i = it * (4 * HD) + lt;
            s = fmaf(bf2f(wrow[i + 0 * HD]), mixt[i + 0 * HD], s);
            s = fmaf(bf2f(wrow[i + 1 * HD]), mixt[i + 1 * HD], s);
            s = fmaf(bf2f(wrow[i + 2 * HD]), mixt[i + 2 * HD], s);
            s = fmaf(bf2f(wrow[i + 3 * HD]), mixt[i + 3 * HD], s);
        }
        sm[is_b][lt] = s;
        __syncthreads();
        if (lt < 32) {
            float x = (sm[is_b][lt] + sm[is_b][lt + 64]) + (sm[is_b][lt + 32] + sm[is_b][lt + 96]);
            x += __shfl_down(x, 16, 32);
            x += __shfl_down(x,  8, 32);
            x += __shfl_down(x,  4, 32);
            x += __shfl_down(x,  2, 32);
            x += __shfl_down(x,  1, 32);
            if (lt == 0) res[is_b] = x;
        }
        __syncthreads();
        if (tid == 0) {
            const float v = res[0] + dv[lv];
            const float sp = (v > 20.0f) ? v : __logf(1.0f + __expf(v));
            ab_L[(size_t)t * (size_t)(2 * kVH) + (size_t)lv] = sigm_f(res[1]);
            ab_L[(size_t)t * (size_t)(2 * kVH) + (size_t)kVH + (size_t)lv] = sp * av[lv];
        }
        __syncthreads();
    }
}

// 0-ULP All-Layer GDN Commit using VRAM `ab_t` (<1 MiB) + compact `qkv_t[kGdnLayers]`.
// Eliminates 100% of `mixed0` (0 B VRAM/host, 0 PCIe alpha/beta GEMV -> 35-60x faster rollback!).
template <typename Spec, int NW>
__global__ void __launch_bounds__(NW * 32, NW == 4 ? 4 : 2)
k_burst_gdn_commit_ab_all(const LayerAddr* __restrict__ lay_dev, int a, int maxt,
                          const float* __restrict__ snap_conv, float* __restrict__ conv_base,
                          const float* __restrict__ snap_ssm, float* __restrict__ ssm_base,
                          const float* __restrict__ qkv_t, const float* __restrict__ ab_t) {
    GX_KACQ();
    static constexpr int HD = Spec::kGdnHeadDim;
    static constexpr int RN = HD / NW;
    static constexpr int kVH = Spec::kLocVHeads;
    static constexpr int kKOff = Spec::kLocQkHeads * HD;
    static constexpr int kVOff = 2 * Spec::kLocQkHeads * HD;
    static constexpr int kGdnPerBlock = Spec::kQsaInterval - 1;
    static_assert(HD == 128 && (HD % NW) == 0, "k_burst_gdn_commit_ab_all expects HD=128 divisible by NW");
    static_assert(Spec::kGdnStateSplits == HD / 32, "k_burst_gdn_commit_ab_all expects 32 cols/split");
    static_assert(Spec::kLocQkHeads <= Spec::kLocVHeads, "k_burst_gdn_commit_ab_all expects QK <= V");
    static_assert(Spec::kLayers == Spec::kGdnLayers + Spec::kQsaLayers, "layer count mismatch");

    const int lv = (int)blockIdx.x;
    const int split = (int)blockIdx.y;
    const int g = (int)blockIdx.z;
    const int L = g + (g / kGdnPerBlock);
    const int lqh = lv % Spec::kLocQkHeads;

    const int tid = (int)threadIdx.x;
    const int wp = tid >> 5;
    const int lane = tid & 31;
    const int col = split * 32 + lane;
    const int r0 = wp * RN;

    const LayerAddr& LA = lay_dev[L];
    const float* cw = (const float*)LA.conv;
    const float* c_src = snap_conv + (size_t)L * (size_t)Spec::kGdnQkvLoc * 4u;
    float* c_dst = conv_base + (size_t)L * (size_t)Spec::kGdnQkvLoc * 4u;
    const float* qkv_L = qkv_t + (size_t)g * (size_t)maxt * (size_t)Spec::kGdnQkvLoc;
    const float* ab_L  = ab_t  + (size_t)g * (size_t)maxt * (size_t)(2 * kVH);

    const size_t s_off = ((size_t)L * (size_t)kVH + (size_t)lv) * (size_t)HD * (size_t)HD;
    float* S = ssm_base + s_off;
    const float* S0 = (snap_ssm != nullptr) ? (snap_ssm + s_off) : S;

    float sr[RN];
#pragma unroll
    for (int r = 0; r < RN; ++r) sr[r] = S0[(size_t)(r0 + r) * (size_t)HD + col];

    const int k_ch = kKOff + lqh * HD + tid;
    float hk0 = c_src[(size_t)k_ch * 4u + 0u];
    float hk1 = c_src[(size_t)k_ch * 4u + 1u];
    float hk2 = c_src[(size_t)k_ch * 4u + 2u];
    const float hk3 = c_src[(size_t)k_ch * 4u + 3u];
    const float wk0 = cw[(size_t)k_ch * 4u + 0u];
    const float wk1 = cw[(size_t)k_ch * 4u + 1u];
    const float wk2 = cw[(size_t)k_ch * 4u + 2u];
    const float wk3 = cw[(size_t)k_ch * 4u + 3u];

    const int v_ch = kVOff + lv * HD + col;
    float hv0 = 0.0f, hv1 = 0.0f, hv2 = 0.0f, hv3 = 0.0f;
    float wv0 = 0.0f, wv1 = 0.0f, wv2 = 0.0f, wv3 = 0.0f;
    if (wp == 0) {
        hv0 = c_src[(size_t)v_ch * 4u + 0u];
        hv1 = c_src[(size_t)v_ch * 4u + 1u];
        hv2 = c_src[(size_t)v_ch * 4u + 2u];
        hv3 = c_src[(size_t)v_ch * 4u + 3u];
        wv0 = cw[(size_t)v_ch * 4u + 0u];
        wv1 = cw[(size_t)v_ch * 4u + 1u];
        wv2 = cw[(size_t)v_ch * 4u + 2u];
        wv3 = cw[(size_t)v_ch * 4u + 3u];
    }

    __shared__ float sk[HD];
    __shared__ float sv[32];
    __shared__ float sb2[1];
    __shared__ float smred[HD];
    __shared__ float sh_chain[32];

    for (int t = 0; t < a; ++t) {
        const float* qkvt = qkv_L + (size_t)t * (size_t)Spec::kGdnQkvLoc;

        const float xk = qkvt[k_ch];
        const float sk_raw = silu_f(d4_tree::gdn_conv4_dot(wk0, wk1, wk2, wk3, hk0, hk1, hk2, xk));
        hk0 = hk1; hk1 = hk2; hk2 = xk;
        sk[tid] = sk_raw;

        if (wp == 0) {
            const float xv = qkvt[v_ch];
            sv[lane] = silu_f(d4_tree::gdn_conv4_dot(wv0, wv1, wv2, wv3, hv0, hv1, hv2, xv));
            hv0 = hv1; hv1 = hv2; hv2 = xv;
        }

        const float sk2 = w4a_prod::block_red_128(sk_raw * sk_raw, smred);
        if (tid == 0) sb2[0] = rsqrtf(sk2 + kRmsEps);
        __syncthreads();
        sk[tid] *= sb2[0];

        const float beta  = ab_L[(size_t)t * (size_t)(2 * kVH) + (size_t)lv];
        const float g_dec = __expf(ab_L[(size_t)t * (size_t)(2 * kVH) + (size_t)kVH + (size_t)lv]);

#pragma unroll
        for (int w = 0; w < NW; ++w) {
            if (wp == w) {
                float acc = (w == 0) ? 0.0f : sh_chain[lane];
#pragma unroll
                for (int r = 0; r < RN; ++r) acc = fmaf(sr[r], sk[r0 + r], acc);
                sh_chain[lane] = acc;
            }
            __syncthreads();
        }
        const float kv = sh_chain[lane];
        const float delta = (sv[lane] - g_dec * kv) * beta;

#pragma unroll
        for (int r = 0; r < RN; ++r) sr[r] = fmaf(g_dec, sr[r], sk[r0 + r] * delta);
        __syncthreads();
    }

#pragma unroll
    for (int r = 0; r < RN; ++r) S[(size_t)(r0 + r) * (size_t)HD + col] = sr[r];

    if (wp == 0) {
        c_dst[(size_t)v_ch * 4u + 0u] = hv0;
        c_dst[(size_t)v_ch * 4u + 1u] = hv1;
        c_dst[(size_t)v_ch * 4u + 2u] = hv2;
        c_dst[(size_t)v_ch * 4u + 3u] = hv3;
    }

    if (split == 0 && lv < Spec::kLocQkHeads) {
        c_dst[(size_t)k_ch * 4u + 0u] = hk0;
        c_dst[(size_t)k_ch * 4u + 1u] = hk1;
        c_dst[(size_t)k_ch * 4u + 2u] = hk2;
        c_dst[(size_t)k_ch * 4u + 3u] = hk3;

        const int q_ch = lv * HD + tid;
        float hq0 = c_src[(size_t)q_ch * 4u + 0u];
        float hq1 = c_src[(size_t)q_ch * 4u + 1u];
        float hq2 = c_src[(size_t)q_ch * 4u + 2u];
        const float hq3 = c_src[(size_t)q_ch * 4u + 3u];
        const int t0_q = (a > 3) ? (a - 3) : 0;
        for (int t = t0_q; t < a; ++t) {
            const float xq = qkv_L[(size_t)t * (size_t)Spec::kGdnQkvLoc + q_ch];
            hq0 = hq1; hq1 = hq2; hq2 = xq;
        }
        c_dst[(size_t)q_ch * 4u + 0u] = hq0;
        c_dst[(size_t)q_ch * 4u + 1u] = hq1;
        c_dst[(size_t)q_ch * 4u + 2u] = hq2;
        c_dst[(size_t)q_ch * 4u + 3u] = hq3;
    }
}

// Exact TP=1/TP=2 unique-expert table builder for a slice [0..cT) feeding `k_cpu_moe_dispatch_b`.
// Unlike legacy `k_moe_uniq_b` (which hardcoded `>> 1`), this uses `tp_local_expert(...)` cleanly.
template <typename Spec>
__global__ void __launch_bounds__(32, 1)
k_burst_cold_uniq_slice(const int* __restrict__ local_e, const int* __restrict__ nl, int cT,
                        int* __restrict__ uniq_li, int* __restrict__ uslot,
                        unsigned* __restrict__ umask, int* __restrict__ ucount) {
    GX_KACQ();
    if (blockIdx.x != 0 || threadIdx.x != 0) return;
    int u = 0;
    for (int t = 0; t < cT; ++t) {
        const int n = nl[t];
        for (int j = 0; j < n; ++j) {
            const int li = tp_local_expert(local_e[t * Spec::kTopK + j]);
            int f = -1;
            for (int q = 0; q < u; ++q) {
                if (uniq_li[q] == li) { f = q; break; }
            }
            if (f < 0) {
                f = u++;
                uniq_li[f] = li;
                umask[f] = 0u;
                for (int tt = 0; tt < cT; ++tt) uslot[f * cT + tt] = 0;
            }
            umask[f] |= (1u << t);
            uslot[f * cT + t] = j;
        }
    }
    *ucount = u;
}

// Single-block 256-thread CSR builder for GPU hot experts across ALL T <= kBurstMaxT tokens.
// Deterministic ascending (li, t, j) layout, ~4.6 KB LDS, 0 spills, < 2 us/layer.
template <typename Spec>
__global__ void __launch_bounds__(256, 4)
k_burst_moe_plan(int T, const int* __restrict__ local_e, const int* __restrict__ nl,
                 const int* __restrict__ ex_loc, unsigned int* __restrict__ ex_hits,
                 int* __restrict__ ex_miss, int offload_cold,
                 int* __restrict__ csr_nhot, int* __restrict__ csr_li,
                 int* __restrict__ csr_off, int* __restrict__ csr_cnt,
                 int* __restrict__ csr_tok, int* __restrict__ csr_slot) {
    GX_KACQ();
    static constexpr int kLE = Spec::kLocExp;
    static constexpr int kTK = Spec::kTopK;
    static_assert(kLE <= 512, "k_burst_moe_plan expects kLocExp <= 512");

    __shared__ int sh_cnt[kLE];
    __shared__ int sh_off[kLE];
    __shared__ uint8_t sh_nl[kBurstMaxT];
    __shared__ int16_t sh_le[kBurstMaxT * kTK];

    const int tid = (int)threadIdx.x;
    for (int i = tid; i < kLE; i += 256) sh_cnt[i] = 0;
    if (tid < T) sh_nl[tid] = (uint8_t)nl[tid];
    const int tot_slots = T * kTK;
    for (int idx = tid; idx < tot_slots; idx += 256) {
        const int t = idx / kTK;
        const int j = idx - t * kTK;
        const int li = (j < nl[t]) ? tp_local_expert(local_e[idx]) : -1;
        sh_le[idx] = (int16_t)li;
    }
    __syncthreads();

    for (int idx = tid; idx < tot_slots; idx += 256) {
        const int li = (int)sh_le[idx];
        if (li >= 0) {
            if (!(offload_cold && ex_loc && ex_loc[li] < 0)) {
                atomicAdd(&sh_cnt[li], 1);
            }
        }
    }
    __syncthreads();

    if (tid == 0) {
        int nhot = 0;
        int run = 0;
        for (int li = 0; li < kLE; ++li) {
            const int c = sh_cnt[li];
            if (c > 0) {
                csr_li[nhot]  = li;
                csr_off[nhot] = run;
                csr_cnt[nhot] = c;
                sh_off[li]    = run;
                if (ex_hits) atomicAdd(&ex_hits[li], (unsigned)c);
                if (!offload_cold && ex_miss && ex_loc && ex_loc[li] < 0) atomicAdd(ex_miss, c);
                run += c;
                ++nhot;
            }
        }
        *csr_nhot = nhot;
    }
    __syncthreads();

    for (int li = tid; li < kLE; li += 256) {
        if (sh_cnt[li] > 0) {
            int pos = sh_off[li];
            for (int t = 0; t < T; ++t) {
                const int n = (int)sh_nl[t];
                const int base = t * kTK;
                for (int j = 0; j < n; ++j) {
                    if ((int)sh_le[base + j] == li) {
                        csr_tok[pos]  = t;
                        csr_slot[pos] = j;
                        ++pos;
                    }
                }
            }
        }
    }
}

// ---- 35B (`kEmbd == 2048, kFfn == 512`) Zero-Reload 0-ULP FP32 CSR MoE ----
template <typename Spec, int WT>
__global__ void __launch_bounds__(256, 3)
k_burst_moe_gu_s50(s50_fast::S50ExDesc D, const float* __restrict__ mixed,
                   float* __restrict__ hbuf,
                   const int* __restrict__ csr_li, const int* __restrict__ csr_off,
                   const int* __restrict__ csr_cnt, const int* __restrict__ csr_tok,
                   const int* __restrict__ csr_slot, const int* __restrict__ csr_nhot) {
    GX_KACQ();
    static constexpr int kE = Spec::kEmbd;
    static constexpr int kF = Spec::kFfn;
    static constexpr int kTK = Spec::kTopK;
    static_assert(kE == 2048 && kF == 512, "k_burst_moe_gu_s50 expects 35B geometry");

    const int u = (int)blockIdx.y;
    if (u >= *csr_nhot) return;
    const int li = csr_li[u];
    const uint8_t* ex = s50_fast::s50_ex_base(D, li);
    if (!ex) return;

    const int wid = (int)(threadIdx.x >> 5);
    const int lane = (int)(threadIdx.x & 31u);
    const int r = (int)blockIdx.x * 8 + wid;
    if (r >= kF) return;

    const int off = csr_off[u];
    const int cnt = csr_cnt[u];
    const int64_t xo0 = (int64_t)lane << 5;
    const int64_t xo1 = ((int64_t)lane + 32) << 5;

    __shared__ float sm_ag[8][kBurstMaxT];

    // Pass 1: Gate weights loaded ONCE into registers across all `cnt <= 128` active tokens!
    // `#pragma unroll 1` + `sched_barrier(0)` between d0 and d1 halves live float4 loads (-32 VGPRs -> 3 WGs/CU!).
    {
        const uint8_t* rg = ex + (int64_t)r * D.ex_rbg;
        s50_fast::KqPack p0, p1;
        s50_fast::load_kq_i8<WT>(rg, lane, p0);
        s50_fast::load_kq_i8<WT>(rg, lane + 32, p1);
#pragma unroll 1
        for (int k = 0; k < cnt; ++k) {
            const int t = csr_tok[off + k];
            const float* xt = mixed + (int64_t)t * kE;
            const float d0 = s50_fast::dot_kq_f32<WT>(p0, xt + xo0);
            __builtin_amdgcn_sched_barrier(0);
            const float d1 = s50_fast::dot_kq_f32<WT>(p1, xt + xo1);
            const float ag = s50_fast::warp_sum_32(d0 + d1);
            if (lane == 0) sm_ag[wid][k] = silu_f(ag);
        }
    }
    __builtin_amdgcn_sched_barrier(0);
    // Pass 2: Up weights loaded ONCE into registers across all `cnt <= 128` active tokens!
    {
        const uint8_t* ru = ex + D.ex_gb + (int64_t)r * D.ex_rbu;
        s50_fast::KqPack p0, p1;
        s50_fast::load_kq_i8<WT>(ru, lane, p0);
        s50_fast::load_kq_i8<WT>(ru, lane + 32, p1);
#pragma unroll 1
        for (int k = 0; k < cnt; ++k) {
            const int t = csr_tok[off + k];
            const int j = csr_slot[off + k];
            const float* xt = mixed + (int64_t)t * kE;
            const float d0 = s50_fast::dot_kq_f32<WT>(p0, xt + xo0);
            __builtin_amdgcn_sched_barrier(0);
            const float d1 = s50_fast::dot_kq_f32<WT>(p1, xt + xo1);
            const float au = s50_fast::warp_sum_32(d0 + d1);
            if (lane == 0) hbuf[((int64_t)t * kTK + j) * kF + r] = sm_ag[wid][k] * au;
        }
    }
}

template <typename Spec, int WT>
__global__ void __launch_bounds__(256, 4)
k_burst_moe_down_s50(s50_fast::S50ExDesc D, const float* __restrict__ hbuf,
                     float* __restrict__ down_part,
                     const int* __restrict__ csr_li, const int* __restrict__ csr_off,
                     const int* __restrict__ csr_cnt, const int* __restrict__ csr_tok,
                     const int* __restrict__ csr_slot, const int* __restrict__ csr_nhot) {
    GX_KACQ();
    static constexpr int kE = Spec::kEmbd;
    static constexpr int kF = Spec::kFfn;
    static constexpr int kTK = Spec::kTopK;
    static_assert(kF == 512 && (kE % 32) == 0, "k_burst_moe_down_s50 expects 35B geometry");

    const int u = (int)blockIdx.y;
    if (u >= *csr_nhot) return;
    const int li = csr_li[u];
    const uint8_t* ex = s50_fast::s50_ex_base(D, li);
    if (!ex) return;

    const int wid = (int)(threadIdx.x >> 5);
    const int lane = (int)(threadIdx.x & 31u);
    const int hw = lane >> 4;
    const int hl = lane & 15;
    const uint8_t* ex_d = ex + D.ex_gb + D.ex_ub;
    const int64_t xoff = (int64_t)hl << 5;
    const int off = csr_off[u];
    const int cnt = csr_cnt[u];

#pragma unroll 1
    for (int rp = 0; rp < 2; ++rp) {
        const int r = (int)blockIdx.x * 32 + rp * 16 + wid * 2 + hw;
        s50_fast::KqPack p;
        s50_fast::load_kq_i8<WT>(ex_d + (int64_t)r * D.ex_rbd, hl, p);
#pragma unroll 1
        for (int k = 0; k < cnt; ++k) {
            const int t = csr_tok[off + k];
            const int j = csr_slot[off + k];
            const float a = s50_fast::warp_sum_16(
                s50_fast::dot_kq_f32<WT>(p, hbuf + ((int64_t)t * kTK + j) * kF + xoff));
            if (hl == 0) down_part[((size_t)t * kTK + j) * kE + r] = a;
        }
    }
}

// ---- QFN (`kEmbd > 2048`) Universal Native-IQ & Q2SoA 0-ULP L1D-Hot CSR MoE ----
template <typename Spec, int WT>
__global__ void __launch_bounds__(256, (WT > 0) ? 4 : 1)
k_burst_moe_gu_iq(s50_fast::S50ExDesc D, int gt_rt, int ut_rt,
                  const float* __restrict__ mixed, float* __restrict__ hbuf,
                  const int* __restrict__ csr_li, const int* __restrict__ csr_off,
                  const int* __restrict__ csr_cnt, const int* __restrict__ csr_tok,
                  const int* __restrict__ csr_slot, const int* __restrict__ csr_nhot) {
    GX_KACQ();
    static constexpr int kE = Spec::kEmbd;
    static constexpr int kF = Spec::kFfn;
    static constexpr int kTK = Spec::kTopK;
    static constexpr int64_t kNbs = kE >> 5;

    const int u = (int)blockIdx.y;
    if (u >= *csr_nhot) return;
    const int li = csr_li[u];
    const uint8_t* ex = s50_fast::s50_ex_base(D, li);
    if (!ex) return;

    const int wid = (int)(threadIdx.x >> 5);
    const int lane = (int)(threadIdx.x & 31u);
    const int r = (int)blockIdx.x * 8 + wid;
    if (r >= kF) return;

    const int off = csr_off[u];
    const int cnt = csr_cnt[u];
    const uint8_t* rg = ex + (int64_t)r * D.ex_rbg;
    const uint8_t* ru = ex + D.ex_gb + (int64_t)r * D.ex_rbu;

    __shared__ float sm_ag[8][kBurstMaxT];

    // Pass 1: Gate (row ~1.1 KB x 8 warps = 8.8 KB stays 100% L1D-hot across k = 0..cnt-1!)
    for (int k = 0; k < cnt; ++k) {
        const int t = csr_tok[off + k];
        const float* xt = mixed + (size_t)t * kE;
        float ag = 0.0f;
        for (int64_t sb = lane; sb < kNbs; sb += 32)
            ag += gx::iqmoe::dot32_or_rt<WT>(rg, sb, gt_rt, xt);
        ag = gx::iqmoe::warp_sum(ag);
        if (lane == 0) sm_ag[wid][k] = silu_f(ag);
    }
    // Pass 2: Up (row ~1.1 KB stays 100% L1D-hot across k = 0..cnt-1!)
    for (int k = 0; k < cnt; ++k) {
        const int t = csr_tok[off + k];
        const int j = csr_slot[off + k];
        const float* xt = mixed + (size_t)t * kE;
        float au = 0.0f;
        for (int64_t sb = lane; sb < kNbs; sb += 32)
            au += gx::iqmoe::dot32_or_rt<WT>(ru, sb, ut_rt, xt);
        au = gx::iqmoe::warp_sum(au);
        if (lane == 0) hbuf[((size_t)t * kTK + j) * kF + r] = sm_ag[wid][k] * au;
    }
}

template <typename Spec, int WT>
__global__ void __launch_bounds__(256, (WT > 0) ? 4 : 1)
k_burst_moe_down_iq(s50_fast::S50ExDesc D, int dt_rt,
                    const float* __restrict__ hbuf, float* __restrict__ down_part,
                    const int* __restrict__ csr_li, const int* __restrict__ csr_off,
                    const int* __restrict__ csr_cnt, const int* __restrict__ csr_tok,
                    const int* __restrict__ csr_slot, const int* __restrict__ csr_nhot) {
    GX_KACQ();
    static constexpr int kE = Spec::kEmbd;
    static constexpr int kF = Spec::kFfn;
    static constexpr int kTK = Spec::kTopK;
    static constexpr int64_t kNbs = kF >> 5;

    const int u = (int)blockIdx.y;
    if (u >= *csr_nhot) return;
    const int li = csr_li[u];
    const uint8_t* ex = s50_fast::s50_ex_base(D, li);
    if (!ex) return;

    const int wid = (int)(threadIdx.x >> 5);
    const int lane = (int)(threadIdx.x & 31u);
    const int r = (int)blockIdx.x * 8 + wid;
    if (r >= kE) return;

    const int off = csr_off[u];
    const int cnt = csr_cnt[u];
    const uint8_t* rd = ex + D.ex_gb + D.ex_ub + (int64_t)r * D.ex_rbd;

    for (int k = 0; k < cnt; ++k) {
        const int t = csr_tok[off + k];
        const int j = csr_slot[off + k];
        const float* hj = hbuf + ((size_t)t * kTK + j) * kF;
        float a = 0.0f;
        for (int64_t sb = lane; sb < kNbs; sb += 32)
            a += gx::iqmoe::dot32_or_rt<WT>(rd, sb, dt_rt, hj);
        a = gx::iqmoe::warp_sum(a);
        if (lane == 0) down_part[((size_t)t * kTK + j) * kE + r] = a;
    }
}

template <typename Spec>
__global__ void __launch_bounds__(256, 4)
k_burst_moe_gu_q2(const void* __restrict__ exps, const float* __restrict__ mixed,
                  float* __restrict__ hbuf,
                  const int* __restrict__ csr_li, const int* __restrict__ csr_off,
                  const int* __restrict__ csr_cnt, const int* __restrict__ csr_tok,
                  const int* __restrict__ csr_slot, const int* __restrict__ csr_nhot) {
    GX_KACQ();
    static constexpr int kE = Spec::kEmbd;
    static constexpr int kF = Spec::kFfn;
    static constexpr int kTK = Spec::kTopK;
    static constexpr int64_t kNb = kE >> 6;
    static constexpr int64_t kCb = kE >> 2;

    const int u = (int)blockIdx.y;
    if (u >= *csr_nhot) return;
    const int li = csr_li[u];
    const int wid = (int)(threadIdx.x >> 5);
    const int lane = (int)(threadIdx.x & 31u);
    const int r = (int)blockIdx.x * 8 + wid;
    if (r >= kF) return;

    const uint8_t* ex = (const uint8_t*)exps + (int64_t)li * kExpertBytes;
    const int sub = lane >> 2, part = lane & 3;
    const int64_t xo = 16 * (int64_t)part;
    const uint8_t* cg = ex + (int64_t)r * kCb;
    const uint8_t* cu = cg + kExpertMatBytes;
    const uint16_t* sg = (const uint16_t*)(ex + (int64_t)kF * kCb) + (int64_t)r * kNb;
    const uint16_t* su = (const uint16_t*)(ex + kExpertMatBytes + (int64_t)kF * kCb) + (int64_t)r * kNb;
    const int off = csr_off[u];
    const int cnt = csr_cnt[u];

    for (int k = 0; k < cnt; ++k) {
        const int t = csr_tok[off + k];
        const int j = csr_slot[off + k];
        const float* xt = mixed + (size_t)t * kE;
        float ag = 0.0f, au = 0.0f;
        for (int64_t b = sub; b < kNb; b += 8) {
            const uint32_t wg = *(const uint32_t*)(cg + b * 16 + 4 * part);
            const uint32_t wu = *(const uint32_t*)(cu + b * 16 + 4 * part);
            float xv[16];
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                const float4 v = *(const float4*)(xt + (b << 6) + xo + 4 * c);
                xv[4 * c + 0] = v.x; xv[4 * c + 1] = v.y;
                xv[4 * c + 2] = v.z; xv[4 * c + 3] = v.w;
            }
            float sx = 0.0f, qg = 0.0f, qu = 0.0f;
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                const int sh = 2 * i;
                sx += xv[i];
                qg = fmaf((float)((wg >> sh) & 3u), xv[i], qg);
                qu = fmaf((float)((wu >> sh) & 3u), xv[i], qu);
            }
            ag = fmaf(h2f(sg[b]), qg - sx, ag);
            au = fmaf(h2f(su[b]), qu - sx, au);
        }
        ag = warp_red(ag);
        au = warp_red(au);
        if (lane == 0) hbuf[((size_t)t * kTK + j) * kF + r] = silu_f(ag) * au;
    }
}

template <typename Spec>
__global__ void __launch_bounds__(256, 4)
k_burst_moe_down_q2(const void* __restrict__ exps, const float* __restrict__ hbuf,
                    float* __restrict__ down_part,
                    const int* __restrict__ csr_li, const int* __restrict__ csr_off,
                    const int* __restrict__ csr_cnt, const int* __restrict__ csr_tok,
                    const int* __restrict__ csr_slot, const int* __restrict__ csr_nhot) {
    GX_KACQ();
    static constexpr int kE = Spec::kEmbd;
    static constexpr int kF = Spec::kFfn;
    static constexpr int kTK = Spec::kTopK;
    static constexpr int64_t kNb = kF >> 6;
    static constexpr int64_t kCb = kF >> 2;

    const int u = (int)blockIdx.y;
    if (u >= *csr_nhot) return;
    const int li = csr_li[u];
    const int wid = (int)(threadIdx.x >> 5);
    const int lane = (int)(threadIdx.x & 31u);
    const int r = (int)blockIdx.x * 8 + wid;
    if (r >= kE) return;

    const uint8_t* ex = (const uint8_t*)exps + (int64_t)li * kExpertBytes;
    const uint8_t* base = ex + 2 * kExpertMatBytes;
    const uint8_t* cd = base + (int64_t)r * kCb;
    const uint16_t* sd = (const uint16_t*)(base + (int64_t)kE * kCb) + (int64_t)r * kNb;
    const int sub = lane >> 2, part = lane & 3;
    const int64_t xo = 16 * (int64_t)part;
    const int off = csr_off[u];
    const int cnt = csr_cnt[u];

    for (int k = 0; k < cnt; ++k) {
        const int t = csr_tok[off + k];
        const int j = csr_slot[off + k];
        const float* h = hbuf + ((size_t)t * kTK + j) * kF;
        float a = 0.0f;
        for (int64_t b = sub; b < kNb; b += 8) {
            float xv[16];
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                const float4 v = *(const float4*)(h + (b << 6) + xo + 4 * c);
                xv[4 * c + 0] = v.x; xv[4 * c + 1] = v.y;
                xv[4 * c + 2] = v.z; xv[4 * c + 3] = v.w;
            }
            const uint32_t w = *(const uint32_t*)(cd + b * 16 + 4 * part);
            float sx = 0.0f;
#pragma unroll
            for (int i = 0; i < 16; ++i) sx += xv[i];
            float q = 0.0f;
#pragma unroll
            for (int i = 0; i < 16; ++i) q = fmaf((float)((w >> (2 * i)) & 3u), xv[i], q);
            a += h2f(sd[b]) * (q - sx);
        }
        a = warp_red(a);
        if (lane == 0) down_part[((size_t)t * kTK + j) * kE + r] = a;
    }
}

// ============================================================================
// Host Launch Helpers (Zero-Reload CSR MoE, Phase 0/1, Rollback)
// ============================================================================

static inline bool burst_layer_supported(const LayerAddr& A) {
    if constexpr (gx::ActiveSpec::kEmbd == 2048 && gx::ActiveSpec::kFfn == 512) {
        if (!A.ex_gb || A.ex_gt != A.ex_ut) return false;
        auto ok35 = [](uint32_t t) {
            return t == gx::kT_Q4_K || t == gx::kT_Q5_K || t == gx::kT_Q6_K || t == gx::kT_Q8_0;
        };
        return ok35(A.ex_gt) && ok35(A.ex_dt);
    } else {
        if (!A.ex_gb) return true;  // Q2SoA
        if (A.ex_gt != A.ex_ut) return false;
        auto okqfn = [](uint32_t t) {
            switch (t) {
                case gx::kT_IQ2_S: case gx::kT_IQ3_S: case gx::kT_IQ3_XXS:
                case gx::kT_IQ4_NL: case gx::kT_IQ4_XS: case gx::kT_Q2_0:
                case gx::kT_Q4_0: case gx::kT_Q5_0: case gx::kT_Q5_1: case gx::kT_Q8_0:
                case gx::kT_Q4_K: case gx::kT_Q5_K: case gx::kT_Q6_K: return true;
                default: return false;
            }
        };
        return okqfn(A.ex_gt) && okqfn(A.ex_dt);
    }
}

static inline void launch_burst_moe_gpu(const Args& P0, const LayerAddr& A, const BurstCard& B,
                                        hipStream_t s) {
    if (A.ex_gb) {
        s50_fast::S50ExDesc D{};
        D.ex_vram = A.ex_vram;
        D.ex_ovf  = A.ex_ovf;
        D.ex_ovf_ptr = P0.lay
            ? reinterpret_cast<const void* const*>(reinterpret_cast<const char*>(P0.lay) +
                                                   offsetof(LayerAddr, ex_ovf))
            : nullptr;
        D.ex_host   = A.ex_host;
        D.ex_loc    = A.ex_loc;
        D.ex_hits   = A.ex_hits;
        D.ex_miss   = A.ex_miss;
        D.ex_stride = A.ex_gb + A.ex_ub + A.ex_db;
        D.ex_gb     = A.ex_gb;
        D.ex_ub     = A.ex_ub;
        D.ex_rbg    = A.ex_rbg;
        D.ex_rbu    = A.ex_rbu;
        D.ex_rbd    = A.ex_rbd;

        if constexpr (gx::ActiveSpec::kEmbd == 2048 && gx::ActiveSpec::kFfn == 512) {
            const dim3 g_gu((unsigned)(kFfn / 8), (unsigned)kLocExp);
            const dim3 g_dn((unsigned)(kEmbd / 32), (unsigned)kLocExp);
            switch ((int)A.ex_gt) {
                case (int)gx::kT_Q4_K: k_burst_moe_gu_s50<gx::ActiveSpec, (int)gx::kT_Q4_K><<<g_gu, 256, 0, s>>>(D, B.mixed, B.hbuf, B.csr_li, B.csr_off, B.csr_cnt, B.csr_tok, B.csr_slot, B.csr_nhot); break;
                case (int)gx::kT_Q5_K: k_burst_moe_gu_s50<gx::ActiveSpec, (int)gx::kT_Q5_K><<<g_gu, 256, 0, s>>>(D, B.mixed, B.hbuf, B.csr_li, B.csr_off, B.csr_cnt, B.csr_tok, B.csr_slot, B.csr_nhot); break;
                case (int)gx::kT_Q6_K: k_burst_moe_gu_s50<gx::ActiveSpec, (int)gx::kT_Q6_K><<<g_gu, 256, 0, s>>>(D, B.mixed, B.hbuf, B.csr_li, B.csr_off, B.csr_cnt, B.csr_tok, B.csr_slot, B.csr_nhot); break;
                case (int)gx::kT_Q8_0: k_burst_moe_gu_s50<gx::ActiveSpec, (int)gx::kT_Q8_0><<<g_gu, 256, 0, s>>>(D, B.mixed, B.hbuf, B.csr_li, B.csr_off, B.csr_cnt, B.csr_tok, B.csr_slot, B.csr_nhot); break;
                default: break;
            }
            switch ((int)A.ex_dt) {
                case (int)gx::kT_Q4_K: k_burst_moe_down_s50<gx::ActiveSpec, (int)gx::kT_Q4_K><<<g_dn, 256, 0, s>>>(D, B.hbuf, B.down_part, B.csr_li, B.csr_off, B.csr_cnt, B.csr_tok, B.csr_slot, B.csr_nhot); break;
                case (int)gx::kT_Q5_K: k_burst_moe_down_s50<gx::ActiveSpec, (int)gx::kT_Q5_K><<<g_dn, 256, 0, s>>>(D, B.hbuf, B.down_part, B.csr_li, B.csr_off, B.csr_cnt, B.csr_tok, B.csr_slot, B.csr_nhot); break;
                case (int)gx::kT_Q6_K: k_burst_moe_down_s50<gx::ActiveSpec, (int)gx::kT_Q6_K><<<g_dn, 256, 0, s>>>(D, B.hbuf, B.down_part, B.csr_li, B.csr_off, B.csr_cnt, B.csr_tok, B.csr_slot, B.csr_nhot); break;
                case (int)gx::kT_Q8_0: k_burst_moe_down_s50<gx::ActiveSpec, (int)gx::kT_Q8_0><<<g_dn, 256, 0, s>>>(D, B.hbuf, B.down_part, B.csr_li, B.csr_off, B.csr_cnt, B.csr_tok, B.csr_slot, B.csr_nhot); break;
                default: break;
            }
        } else {
            const dim3 g_gu((unsigned)((kFfn + 7) / 8), (unsigned)kLocExp);
            const dim3 g_dn((unsigned)((kEmbd + 7) / 8), (unsigned)kLocExp);
#define GX_B_GU(T) case (int)gx::T: k_burst_moe_gu_iq<gx::ActiveSpec, (int)gx::T><<<g_gu, 256, 0, s>>>(D, (int)A.ex_gt, (int)A.ex_ut, B.mixed, B.hbuf, B.csr_li, B.csr_off, B.csr_cnt, B.csr_tok, B.csr_slot, B.csr_nhot); break
            switch ((int)A.ex_gt) {
                GX_B_GU(kT_IQ2_S); GX_B_GU(kT_IQ3_S); GX_B_GU(kT_IQ3_XXS);
                GX_B_GU(kT_IQ4_NL); GX_B_GU(kT_IQ4_XS); GX_B_GU(kT_Q2_0);
                GX_B_GU(kT_Q4_0); GX_B_GU(kT_Q5_0); GX_B_GU(kT_Q5_1); GX_B_GU(kT_Q8_0);
                GX_B_GU(kT_Q4_K); GX_B_GU(kT_Q5_K); GX_B_GU(kT_Q6_K);
                default: break;
            }
#undef GX_B_GU
#define GX_B_DN(T) case (int)gx::T: k_burst_moe_down_iq<gx::ActiveSpec, (int)gx::T><<<g_dn, 256, 0, s>>>(D, (int)A.ex_dt, B.hbuf, B.down_part, B.csr_li, B.csr_off, B.csr_cnt, B.csr_tok, B.csr_slot, B.csr_nhot); break
            switch ((int)A.ex_dt) {
                GX_B_DN(kT_IQ2_S); GX_B_DN(kT_IQ3_S); GX_B_DN(kT_IQ3_XXS);
                GX_B_DN(kT_IQ4_NL); GX_B_DN(kT_IQ4_XS); GX_B_DN(kT_Q2_0);
                GX_B_DN(kT_Q4_0); GX_B_DN(kT_Q5_0); GX_B_DN(kT_Q5_1); GX_B_DN(kT_Q8_0);
                GX_B_DN(kT_Q4_K); GX_B_DN(kT_Q5_K); GX_B_DN(kT_Q6_K);
                default: break;
            }
#undef GX_B_DN
        }
    } else {
        if constexpr (gx::ActiveSpec::kEmbd > 2048) {
            const dim3 g_gu((unsigned)((kFfn + 7) / 8), (unsigned)kLocExp);
            const dim3 g_dn((unsigned)((kEmbd + 7) / 8), (unsigned)kLocExp);
            k_burst_moe_gu_q2<gx::ActiveSpec><<<g_gu, 256, 0, s>>>(
                A.exps, B.mixed, B.hbuf, B.csr_li, B.csr_off, B.csr_cnt, B.csr_tok, B.csr_slot, B.csr_nhot);
            k_burst_moe_down_q2<gx::ActiveSpec><<<g_dn, 256, 0, s>>>(
                A.exps, B.hbuf, B.down_part, B.csr_li, B.csr_off, B.csr_cnt, B.csr_tok, B.csr_slot, B.csr_nhot);
        }
    }
    GXH(hipGetLastError());
}

static inline void burst_ensure_aux(const Args& P0, BatchSpace& S0) {
    if (S0.aux_init) return;
    S0.aux_k8 = P0.k8; S0.aux_v8 = P0.v8; S0.aux_ks = P0.ks; S0.aux_vs = P0.vs;
    S0.aux_k8h = P0.k8h; S0.aux_v8h = P0.v8h; S0.aux_ksh = P0.ksh; S0.aux_vsh = P0.vsh;
    S0.aux_ip = P0.idx_pool; S0.aux_id = P0.idx_dead; S0.aux_it = P0.idx_tail;
    S0.aux_isc = P0.idx_score; S0.aux_isel = P0.idx_sel; S0.aux_ins = P0.idx_nsel;
    S0.aux_idx_blocks = P0.idx_blocks;
    S0.aux_iqsave = P0.idx_qsave;
    S0.aux_sq8 = P0.ssm_q8;
    S0.aux_ssc = P0.ssm_sc;
    S0.aux_init = true;
}

static inline void burst_bind_layer_args(Args& Q, const BatchSpace& S0, const LayerAddr* lay_dev,
                                         float* conv_base, float* ssm_base,
                                         __half* kc_base, __half* vc_base, int L) {
    Q.lay = lay_dev + L;
    Q.conv_st = conv_base + (int64_t)L * kGdnQkvLoc * 4;
    Q.ssm_st = Q.gdn_i8 ? ssm_base : (ssm_base + (int64_t)L * kLocVHeads * 128 * 128);
    const int gkv_slot = gx::ActiveSpec::global_kv_slot(L);
    const int64_t ql_l = (gkv_slot >= 0) ? (int64_t)gkv_slot : 0ll;
    Q.kc = kc_base + ql_l * kKvSlotElems;
    Q.vc = vc_base + ql_l * kKvSlotElems;
    if (Q.kv_i8 && Q_kv_has_pager(Q)) {
        const int64_t ql = ql_l;
        const int64_t kcs = (int64_t)kv_code_stride(Q.kv_i8);
        const int64_t ksh = (int64_t)kv_sc_halves(Q.kv_i8);
        const int64_t pl = ql * (int64_t)Q.kv_pager.vram_pages * 8 * (int64_t)kLocKvHeads;
        const int64_t sl = ql * (int64_t)Q.kv_max * (int64_t)kLocKvHeads;
        Q.k8 = Q.k8_pool + pl * kcs;
        Q.v8 = Q.v8_pool + pl * kcs;
        Q.ks = S0.aux_ks + sl * ksh;
        Q.vs = S0.aux_vs + sl * ksh;
        Q.kv_page_slot = Q.kv_pager_unspilled
                             ? nullptr
                             : (Q.pslot_pool + ql * (int64_t)Q.kv_pager.max_pages);
        Q.qsa_layer = (int)ql;
        Q.k8h = nullptr; Q.v8h = nullptr; Q.ksh = nullptr; Q.vsh = nullptr;
    } else if (Q.kv_i8) {
        const int64_t sl = ql_l * (int64_t)Q.kv_res * (int64_t)kLocKvHeads;
        const int64_t hl = ql_l * (int64_t)(Q.kv_max - Q.kv_res) * (int64_t)kLocKvHeads;
        const int64_t kcs = (int64_t)kv_code_stride(Q.kv_i8);
        const int64_t ksh = (int64_t)kv_sc_halves(Q.kv_i8);
        Q.k8 = S0.aux_k8 + sl * kcs;
        Q.v8 = S0.aux_v8 + sl * kcs;
        Q.ks = S0.aux_ks + sl * ksh;
        Q.vs = S0.aux_vs + sl * ksh;
        Q.k8h = S0.aux_k8h ? S0.aux_k8h + hl * kcs : nullptr;
        Q.v8h = S0.aux_v8h ? S0.aux_v8h + hl * kcs : nullptr;
        Q.ksh = S0.aux_ksh ? S0.aux_ksh + hl * ksh : nullptr;
        Q.vsh = S0.aux_vsh ? S0.aux_vsh + hl * ksh : nullptr;
    }
    if (Q.idx_pool != nullptr) {
        const int64_t isl = ql_l;
        Q.idx_pool = S0.aux_ip + isl * (int64_t)(Q.idx_blocks + 1) * 128;
        Q.idx_dead = S0.aux_id + isl * 128;
        Q.idx_tail = S0.aux_it + isl * 3 * 128;
        Q.idx_score = S0.aux_isc + isl * (int64_t)Q.idx_blocks;
        Q.idx_sel = S0.aux_isel + isl * 2056;
        Q.idx_nsel = S0.aux_ins + isl;
        Q.idx_qsave = S0.aux_iqsave ? S0.aux_iqsave + isl * 512 : nullptr;
    }
}

// ============================================================================
// Single-Pass T <= kBurstMaxT 0-ULP HC & Dense Projection Kernels (1x weight read!)
// Eliminates 8x slice weight re-reads on 35B (T=128) & QFN (T=64), 0 spills, 0-ULP exact.
// ============================================================================

// 1. Single-pass 0-ULP Q8_0 HC down + inject across all T tokens (reads wdown ONCE!).
template <typename Spec>
__global__ void __launch_bounds__(256, 4)
k_burst_hc_down_inj_q8(const float* __restrict__ xn_t, const uint16_t* __restrict__ injw,
                       const void* __restrict__ wdown, float* __restrict__ lo_t,
                       float* __restrict__ inj_t, int T) {
    GX_KACQ();
    static constexpr float kInvHc = 1.0f / (float)Spec::kHc;
    static constexpr int kDnIt = Spec::kHcDownIters;
    static_assert(Spec::kHc == 4, "k_burst_hc_down_inj_q8 expects kHc == 4");

    const int bid = (int)blockIdx.x;
    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int kInjBlks = Spec::kHc * T;

    if (bid < kInjBlks) {
        __shared__ float smred[128];
        const int c = bid / T;
        const int tb = bid - c * T;
        float s = 0.0f;
        if (tid < 128) {
            const uint16_t* row = injw + (size_t)c * (size_t)Spec::kD;
            const float* xnt = xn_t + (size_t)tb * (size_t)Spec::kD;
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

    __shared__ float part[8];
    const int row = bid - kInjBlks;
    const uint8_t* codes = (const uint8_t*)wdown;
    const uint16_t* scales = (const uint16_t*)(codes + (size_t)Spec::kLR * (size_t)Spec::kD);
    const uint8_t* crow = codes + (size_t)row * (size_t)Spec::kD;
    const uint16_t* srow = scales + (size_t)row * (size_t)Spec::kDSubBlocks;
    const int bb0 = lane >> 2;
    const int q = lane & 3;

    // Load ENTIRE row across all kDnIt (4 on 35B, 5 on QFN) ONCE into 12-15 VGPRs!
    uint2 wv[kDnIt];
    float dv[kDnIt];
#pragma unroll
    for (int it = 0; it < kDnIt; ++it) {
        const int base = warp * (Spec::kD / 8) + it * 256;
        const int b = (base >> 5) + bb0;
        dv[it] = h2f(gx::gx_ld_nt_u16<true>(&srow[b]));
        wv[it] = gx::gx_ld_nt_u2<true>(crow + (size_t)b * 32u + (size_t)q * 8u);
    }

#pragma unroll 1
    for (int tb = 0; tb < T; ++tb) {
        const float* xnt = xn_t + (size_t)tb * (size_t)Spec::kD;
        float s = 0.0f;
#pragma unroll
        for (int it = 0; it < kDnIt; ++it) {
            const int v0 = warp * (Spec::kD / 8) + it * 256 + 32 * bb0 + 8 * q;
            const float d = dv[it];
            const uint2 w = wv[it];
            const float4 xa = *(const float4*)(xnt + v0);
            const float4 xb = *(const float4*)(xnt + v0 + 4);
            s = fmaf(d * (float)(int8_t)(w.x & 0xFFu),         xa.x, s);
            s = fmaf(d * (float)(int8_t)((w.x >>  8) & 0xFFu), xa.y, s);
            s = fmaf(d * (float)(int8_t)((w.x >> 16) & 0xFFu), xa.z, s);
            s = fmaf(d * (float)(int8_t)((w.x >> 24) & 0xFFu), xa.w, s);
            s = fmaf(d * (float)(int8_t)(w.y & 0xFFu),         xb.x, s);
            s = fmaf(d * (float)(int8_t)((w.y >>  8) & 0xFFu), xb.y, s);
            s = fmaf(d * (float)(int8_t)((w.y >> 16) & 0xFFu), xb.z, s);
            s = fmaf(d * (float)(int8_t)((w.y >> 24) & 0xFFu), xb.w, s);
        }
        const float vr = warp_red(s);
        if (lane == 0) part[warp] = vr;
        __syncthreads();
        if (tid == 0) {
            float acc = part[0];
#pragma unroll
            for (int i = 1; i < 8; ++i) acc += part[i];
            lo_t[(size_t)tb * (size_t)Spec::kLR + row] = silu_f(acc * kInvHc);
        }
        if (tb + 1 < T) __syncthreads();
    }
}

// 2. Single-pass 0-ULP Q8_0 HC up + mix + BlockQ8_1 quant across all T tokens (reads wup ONCE!).
template <typename Spec>
__global__ void __launch_bounds__(256, 4)
k_burst_hc_up_mix_q8(const float* __restrict__ lo_t, const void* __restrict__ mat,
                     const float* __restrict__ xn_t, float* __restrict__ mdst,
                     gxi::BlockQ8_1* __restrict__ mixed_q8, int T) {
    GX_KACQ();
    static constexpr int kHc = Spec::kHc;
    static constexpr int kEmbd = Spec::kEmbd;
    static constexpr int kD = Spec::kD;
    static constexpr int kLR = Spec::kLR;
    static constexpr int kLrB = Spec::kLrSubBlocks;  // 8 (35B) / 10 (QFN)
    static constexpr int kRpw = 32 / kLrB;           // 4 (35B) / 3 (QFN)
    static constexpr int kActLanes = kRpw * kLrB;    // 32 (35B) / 30 (QFN)
    static constexpr float kInvHc = 1.0f / (float)kHc;
    static_assert(kHc == 4 && (kEmbd % 32) == 0, "k_burst_hc_up_mix_q8 geometry");

    __shared__ float sh_m[kBurstMaxT][32];  // 16 KB (35B) / 8 KB (QFN) -> 4 WGs/CU!

    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int rr = lane / kLrB;
    const int b = lane - rr * kLrB;
    const int base_lane = (lane < kActLanes) ? (rr * kLrB) : 0;
    const int d0 = (int)blockIdx.x * 32;

    for (int tb = warp; tb < T; tb += 8) sh_m[tb][lane] = 0.0f;
    __syncthreads();

    const uint8_t* codes = (const uint8_t*)mat;
    const uint16_t* scales = (const uint16_t*)(codes + (size_t)kD * (size_t)kLR);

#pragma unroll 1
    for (int sub = 0; sub < 32; sub += 8 * kRpw) {
        const int d_loc = sub + warp * kRpw + rr;
        const bool active = (lane < kActLanes && d_loc < 32);
#pragma unroll 1
        for (int c = 0; c < kHc; ++c) {
            const int64_t r = (int64_t)c * (int64_t)kEmbd + (int64_t)(d0 + d_loc);
            float sc = 0.0f;
            uint4 c0{}, c1{};
            if (active) {
                sc = h2f(gx::gx_ld_nt_u16<true>(scales + (size_t)r * (size_t)kLrB + (size_t)b));
                const uint8_t* cp = codes + (size_t)r * (size_t)kLR + (size_t)b * 32u;
                c0 = gx::gx_ld_nt_u4<true>(cp + 0);
                c1 = gx::gx_ld_nt_u4<true>(cp + 16);
            }
#pragma unroll 1
            for (int tb = 0; tb < T; ++tb) {
                float st = 0.0f;
                if (active) {
                    const float* lp = lo_t + (size_t)tb * (size_t)kLR + (size_t)b * 32u;
#pragma unroll 1
                    for (int k = 0; k < 8; ++k) {
                        const uint32_t lo_w = (k & 2) ? ((k & 1) ? c0.w : c0.z) : ((k & 1) ? c0.y : c0.x);
                        const uint32_t hi_w = (k & 2) ? ((k & 1) ? c1.w : c1.z) : ((k & 1) ? c1.y : c1.x);
                        const uint32_t w = (k & 4) ? hi_w : lo_w;
                        const float4 xv = *(const float4*)(lp + (k << 2));
                        st = fmaf(sc * (float)(int8_t)(w & 0xFFu),         xv.x, st);
                        st = fmaf(sc * (float)(int8_t)((w >>  8) & 0xFFu), xv.y, st);
                        st = fmaf(sc * (float)(int8_t)((w >> 16) & 0xFFu), xv.z, st);
                        st = fmaf(sc * (float)(int8_t)((w >> 24) & 0xFFu), xv.w, st);
                    }
                }
                float acc = 0.0f;
#pragma unroll
                for (int i = 0; i < kLrB; ++i) acc += __shfl(st, base_lane + i, 32);
                if (b == 0 && active) {
                    sh_m[tb][d_loc] +=
                        xn_t[(size_t)tb * (size_t)kD + (size_t)c * (size_t)kEmbd + (size_t)(d0 + d_loc)] *
                        sigm_f(acc);
                }
            }
        }
    }
    __syncthreads();

    for (int tb = warp; tb < T; tb += 8) {
        const int d = d0 + lane;
        const float mv = kInvHc * sh_m[tb][lane];
        mdst[(size_t)tb * (size_t)kEmbd + d] = mv;
        if (mixed_q8) {
            gxi::ibq_make_reg_warp(
                mv, mixed_q8 + (size_t)tb * (size_t)(kEmbd >> 5) + (int)blockIdx.x, lane);
        }
    }
}

static inline bool launch_burst_hc_read_q8(const Args& P_L, const BurstCard& B, const LayerAddr& A,
                                           int site, int T, hipStream_t st, bool* out_has_q8) {
    if constexpr (gx::ActiveSpec::kTP > 1 ||
                  gx::ActiveSpec::kFamily == gx::ModelFamily::kNemoChonk95B ||
                  gx::ActiveSpec::kFamily == gx::ModelFamily::kDeepSeekV41Flash) {
        (void)P_L; (void)B; (void)A; (void)site; (void)T; (void)st; (void)out_has_q8;
        return false;
    } else {
        if (P_L.hc_quant != 8 || !A.hc_down[site] || !A.hc_up[site] || !A.hc_norm[site] || !A.hc_inj[site])
            return false;
        if (A.hcd8[site].dm16 == 12 || A.hcu8[site].dm16 == 12) return false;
        if (bt_seq_mode() || !(w6b_batch::w6b_mask() & 1) || !(d1_batch::d1_mask() & 2) ||
            !w4j_batch::w4j_bhc_enabled() || s50_fast::s50_a8hc_on<gx::ActiveSpec>())
            return false;
        k_hc_rms_b<<<dim3(kHc, T), 256, 0, st>>>(B.R, (const float*)A.hc_norm[site], B.hc_xn, B.rs_t, nullptr);
        k_burst_hc_down_inj_q8<gx::ActiveSpec><<<kHc * T + kLR, 256, 0, st>>>(
            B.hc_xn, (const uint16_t*)A.hc_inj[site], A.hc_down[site], B.lo_t, B.inject, T);
        gxi::BlockQ8_1* mq8 = ((w6b_batch::w6b_mask() & 6) && B.mixed_q8) ? B.mixed_q8 : nullptr;
        k_burst_hc_up_mix_q8<gx::ActiveSpec><<<gx::ActiveSpec::kEmbdSubBlocks, 256, 0, st>>>(
            B.lo_t, A.hc_up[site], B.hc_xn, B.mixed, mq8, T);
        if (out_has_q8) *out_has_q8 = (mq8 != nullptr);
        GXH(hipGetLastError());
        return true;
    }
}

// 3. Single-pass 0-ULP Q8H16 (`DM16 == 10`) 1-row/warp dot helper (K = 2048 -> 20 VGPRs, 1x weight read!)
__device__ __forceinline__ float burst_sdot4_dm10_step(const uint4& w, float f,
                                                       const gxi::BlockQ8_1& bk, int off, float acc) {
    const uint4 qx = *(const uint4*)(bk.qs + off);
    int a = gxi::sdot4((int)w.x, (int)qx.x, 0);
    a = gxi::sdot4((int)w.y, (int)qx.y, a);
    a = gxi::sdot4((int)w.z, (int)qx.z, a);
    a = gxi::sdot4((int)w.w, (int)qx.w, a);
    return fmaf(f * bk.d, (float)a, acc);
}

// 4. Single-pass 0-ULP 35B GDN `qkv + conv + gate + ab` across ALL T tokens (reads qkv8/agate8 ONCE!)
template <typename Spec>
__global__ void __launch_bounds__(256, 4)
k_burst_gdn_qkv_gate_conv_ab_s50(Args P, const gxi::BlockQ8_1* __restrict__ bq_t,
                                 const float* __restrict__ mixed_t,
                                 float* __restrict__ qkv_out, float* __restrict__ y_out,
                                 float* __restrict__ gate_out, float* __restrict__ bo_t,
                                 float* __restrict__ ab_L, int T) {
    GX_KACQ();
    static constexpr int kQkvM     = Spec::kGdnQkvLoc;
    static constexpr int kGateM    = Spec::kGdnGateLoc;
    static constexpr int kQkvBlks  = kQkvM >> 3;
    static constexpr int kGateBlks = kGateM >> 3;
    static constexpr int kVH       = Spec::kLocVHeads;
    static constexpr int HD        = Spec::kGdnHeadDim;
    static_assert(Spec::kEmbd == 2048 && (kQkvM % 8) == 0 && (kGateM % 8) == 0,
                  "k_burst_gdn_qkv_gate_conv_ab_s50 expects kEmbd=2048");

    const int tid  = (int)threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int bx   = (int)blockIdx.x;

    if (bx >= kQkvBlks + kGateBlks) {
        const int lv = bx - (kQkvBlks + kGateBlks);
        const int is_b = tid >> 7;
        const int lt = tid & 127;
        const uint16_t* wrow = (is_b ? (const uint16_t*)P.lay[0].beta : (const uint16_t*)P.lay[0].alpha) +
                               (size_t)lv * (size_t)Spec::kEmbd;
        const float* av = (const float*)P.lay[0].ssm_a;
        const float* dv = (const float*)P.lay[0].dt;
        __shared__ float sm[2][128];
        __shared__ float res[2];
#pragma unroll 1
        for (int t = 0; t < T; ++t) {
            const float* mixt = mixed_t + (size_t)t * (size_t)Spec::kEmbd;
            float s = 0.0f;
            for (int it = 0; it < Spec::kGdnAbIters4; ++it) {
                const int i = it * (4 * HD) + lt;
                s = fmaf(bf2f(wrow[i + 0 * HD]), mixt[i + 0 * HD], s);
                s = fmaf(bf2f(wrow[i + 1 * HD]), mixt[i + 1 * HD], s);
                s = fmaf(bf2f(wrow[i + 2 * HD]), mixt[i + 2 * HD], s);
                s = fmaf(bf2f(wrow[i + 3 * HD]), mixt[i + 3 * HD], s);
            }
            sm[is_b][lt] = s;
            __syncthreads();
            if (lt < 32) {
                float x = (sm[is_b][lt] + sm[is_b][lt + 64]) + (sm[is_b][lt + 32] + sm[is_b][lt + 96]);
                x += __shfl_down(x, 16, 32);
                x += __shfl_down(x,  8, 32);
                x += __shfl_down(x,  4, 32);
                x += __shfl_down(x,  2, 32);
                x += __shfl_down(x,  1, 32);
                if (lt == 0) res[is_b] = x;
            }
            __syncthreads();
            if (tid == 0) {
                const float v = res[0] + dv[lv];
                const float sp = (v > 20.0f) ? v : __logf(1.0f + __expf(v));
                const float bv = sigm_f(res[1]);
                const float lg = sp * av[lv];
                bo_t[(size_t)t * (size_t)Spec::kEmbd + (size_t)lv] = bv;
                bo_t[(size_t)t * (size_t)Spec::kEmbd + (size_t)kVH + (size_t)lv] = lg;
                ab_L[(size_t)t * (size_t)(2 * kVH) + (size_t)lv] = bv;
                ab_L[(size_t)t * (size_t)(2 * kVH) + (size_t)kVH + (size_t)lv] = lg;
            }
            if (t + 1 < T) __syncthreads();
        }
        return;
    }

    const bool is_qkv = (bx < kQkvBlks);
    const I8Mat m = is_qkv ? P.lay[0].qkv8 : P.lay[0].agate8;
    const int row = (is_qkv ? bx : (bx - kQkvBlks)) * 8 + wid;
    const int8_t* wrow = (const int8_t*)m.q + (size_t)row * 2048u;
    const uint16_t* drow = (const uint16_t*)m.dm + (size_t)row * 64u;
    const int off = (lane & 1) << 4;
    const int swz = ((row >> 3) & 3) << 5;
    const int g0 = (lane +  0 + swz) & 127;
    const int g1 = (lane + 32 + swz) & 127;
    const int g2 = (lane + 64 + swz) & 127;
    const int g3 = (lane + 96 + swz) & 127;
    const uint4 w0 = gx::gx_ld_nt_u4<true>(wrow + ((size_t)g0 << 4));
    const uint4 w1 = gx::gx_ld_nt_u4<true>(wrow + ((size_t)g1 << 4));
    const uint4 w2 = gx::gx_ld_nt_u4<true>(wrow + ((size_t)g2 << 4));
    const uint4 w3 = gx::gx_ld_nt_u4<true>(wrow + ((size_t)g3 << 4));
    const float f0 = h2f(drow[g0 >> 1]);
    const float f1 = h2f(drow[g1 >> 1]);
    const float f2 = h2f(drow[g2 >> 1]);
    const float f3 = h2f(drow[g3 >> 1]);

    if (is_qkv) {
        float cw0 = 0.0f, cw1 = 0.0f, cw2 = 0.0f, cw3 = 0.0f;
        float h0 = 0.0f, h1 = 0.0f, h2 = 0.0f;
        float* hptr = P.conv_st + (size_t)row * 4u;
        if (lane == 0) {
            const float* cw = (const float*)P.lay[0].conv + (size_t)row * 4u;
            cw0 = cw[0]; cw1 = cw[1]; cw2 = cw[2]; cw3 = cw[3];
            h0 = hptr[0]; h1 = hptr[1]; h2 = hptr[2];
        }
#pragma unroll 1
        for (int t = 0; t < T; ++t) {
            const gxi::BlockQ8_1* bq = bq_t + (size_t)t * 64u;
            float acc = 0.0f;
            acc = burst_sdot4_dm10_step(w0, f0, bq[g0 >> 1], off, acc);
            acc = burst_sdot4_dm10_step(w1, f1, bq[g1 >> 1], off, acc);
            acc = burst_sdot4_dm10_step(w2, f2, bq[g2 >> 1], off, acc);
            acc = burst_sdot4_dm10_step(w3, f3, bq[g3 >> 1], off, acc);
            const float x = gxi::warp_red(acc);
            if (lane == 0) {
                qkv_out[(size_t)t * (size_t)kQkvM + (size_t)row] = x;
                const float s = s50_fast::conv4_dot_exact(cw0, h0, cw1, h1, cw2, h2, cw3, x);
                h0 = h1; h1 = h2; h2 = x;
                y_out[(size_t)t * (size_t)kQkvM + (size_t)row] = silu_f(s);
            }
        }
        if (lane == 0) { hptr[0] = h0; hptr[1] = h1; hptr[2] = h2; }
    } else {
#pragma unroll 1
        for (int t = 0; t < T; ++t) {
            const gxi::BlockQ8_1* bq = bq_t + (size_t)t * 64u;
            float acc = 0.0f;
            acc = burst_sdot4_dm10_step(w0, f0, bq[g0 >> 1], off, acc);
            acc = burst_sdot4_dm10_step(w1, f1, bq[g1 >> 1], off, acc);
            acc = burst_sdot4_dm10_step(w2, f2, bq[g2 >> 1], off, acc);
            acc = burst_sdot4_dm10_step(w3, f3, bq[g3 >> 1], off, acc);
            const float v = gxi::warp_red(acc);
            if (lane == 0) gate_out[(size_t)t * (size_t)kGateM + (size_t)row] = v;
        }
    }
}

// 5. Single-pass 0-ULP 35B QSA `qg + k + v` across ALL T tokens (reads weights ONCE!)
template <typename Spec>
__global__ void __launch_bounds__(256, 4)
k_burst_qsa_qkv_dm10(I8Mat qg8, I8Mat k8, I8Mat v8,
                     const gxi::BlockQ8_1* __restrict__ bq_t,
                     float* __restrict__ qg_out, float* __restrict__ kv_out, int T) {
    GX_KACQ();
    static constexpr int kKvW   = Spec::kLocKvHeads * Spec::kQsaHeadDim;
    static constexpr int kBqEnd = Spec::kQsaQLoc >> 3;
    static constexpr int kBkEnd = kBqEnd + (kKvW >> 3);
    static_assert(Spec::kEmbd == 2048, "k_burst_qsa_qkv_dm10 expects kEmbd=2048");

    const int wid  = (int)(threadIdx.x >> 5);
    const int lane = (int)(threadIdx.x & 31u);
    const int bx   = (int)blockIdx.x;
    I8Mat m;
    int row = 0;
    float* dst = nullptr;
    int64_t ystride = 0;
    if (bx < kBqEnd) {
        m = qg8; row = bx * 8 + wid; dst = qg_out; ystride = Spec::kQsaQLoc;
    } else if (bx < kBkEnd) {
        m = k8; row = (bx - kBqEnd) * 8 + wid; dst = kv_out; ystride = 2 * kKvW;
    } else {
        m = v8; row = (bx - kBkEnd) * 8 + wid; dst = kv_out + kKvW; ystride = 2 * kKvW;
    }
    const int8_t* wrow = (const int8_t*)m.q + (size_t)row * 2048u;
    const uint16_t* drow = (const uint16_t*)m.dm + (size_t)row * 64u;
    const int off = (lane & 1) << 4;
    const int swz = ((row >> 3) & 3) << 5;
    const int g0 = (lane +  0 + swz) & 127;
    const int g1 = (lane + 32 + swz) & 127;
    const int g2 = (lane + 64 + swz) & 127;
    const int g3 = (lane + 96 + swz) & 127;
    const uint4 w0 = gx::gx_ld_nt_u4<true>(wrow + ((size_t)g0 << 4));
    const uint4 w1 = gx::gx_ld_nt_u4<true>(wrow + ((size_t)g1 << 4));
    const uint4 w2 = gx::gx_ld_nt_u4<true>(wrow + ((size_t)g2 << 4));
    const uint4 w3 = gx::gx_ld_nt_u4<true>(wrow + ((size_t)g3 << 4));
    const float f0 = h2f(drow[g0 >> 1]);
    const float f1 = h2f(drow[g1 >> 1]);
    const float f2 = h2f(drow[g2 >> 1]);
    const float f3 = h2f(drow[g3 >> 1]);
#pragma unroll 1
    for (int t = 0; t < T; ++t) {
        const gxi::BlockQ8_1* bq = bq_t + (size_t)t * 64u;
        float acc = 0.0f;
        acc = burst_sdot4_dm10_step(w0, f0, bq[g0 >> 1], off, acc);
        acc = burst_sdot4_dm10_step(w1, f1, bq[g1 >> 1], off, acc);
        acc = burst_sdot4_dm10_step(w2, f2, bq[g2 >> 1], off, acc);
        acc = burst_sdot4_dm10_step(w3, f3, bq[g3 >> 1], off, acc);
        const float v = gxi::warp_red(acc);
        if (lane == 0) dst[(size_t)t * (size_t)ystride + (size_t)row] = v;
    }
}

// 6. Single-pass 0-ULP Q8H16 (`DM16 == 10`) GEMV for K=2048 (`TP=2` out) or K=4096 (`TP=1` out).
template <int K_CONST>
__global__ void __launch_bounds__(256, 4)
k_burst_gemv_q8_dm10(const void* __restrict__ Wq, const void* __restrict__ Wdm,
                     const gxi::BlockQ8_1* __restrict__ bq_t, float* __restrict__ y,
                     int64_t M, int64_t ystride, int T) {
    GX_KACQ();
    static_assert(K_CONST == 2048 || K_CONST == 4096, "k_burst_gemv_q8_dm10 expects K=2048 or 4096");
    static constexpr int kNb = K_CONST >> 5;
    const int wid  = (int)(threadIdx.x >> 5);
    const int lane = (int)(threadIdx.x & 31u);
    const int64_t row = (int64_t)blockIdx.x * 8 + wid;
    if (row >= M) return;
    const int8_t* wrow = (const int8_t*)Wq + (size_t)row * (size_t)K_CONST;
    const uint16_t* drow = (const uint16_t*)Wdm + (size_t)row * (size_t)kNb;
    const int off = (lane & 1) << 4;

    if constexpr (K_CONST == 2048) {
        const int swz = ((int)(row >> 3) & 3) << 5;
        const int g0 = (lane +  0 + swz) & 127;
        const int g1 = (lane + 32 + swz) & 127;
        const int g2 = (lane + 64 + swz) & 127;
        const int g3 = (lane + 96 + swz) & 127;
        const uint4 w0 = gx::gx_ld_nt_u4<true>(wrow + ((size_t)g0 << 4));
        const uint4 w1 = gx::gx_ld_nt_u4<true>(wrow + ((size_t)g1 << 4));
        const uint4 w2 = gx::gx_ld_nt_u4<true>(wrow + ((size_t)g2 << 4));
        const uint4 w3 = gx::gx_ld_nt_u4<true>(wrow + ((size_t)g3 << 4));
        const float f0 = h2f(drow[g0 >> 1]);
        const float f1 = h2f(drow[g1 >> 1]);
        const float f2 = h2f(drow[g2 >> 1]);
        const float f3 = h2f(drow[g3 >> 1]);
#pragma unroll 1
        for (int t = 0; t < T; ++t) {
            const gxi::BlockQ8_1* bq = bq_t + (size_t)t * 64u;
            float acc = 0.0f;
            acc = burst_sdot4_dm10_step(w0, f0, bq[g0 >> 1], off, acc);
            acc = burst_sdot4_dm10_step(w1, f1, bq[g1 >> 1], off, acc);
            acc = burst_sdot4_dm10_step(w2, f2, bq[g2 >> 1], off, acc);
            acc = burst_sdot4_dm10_step(w3, f3, bq[g3 >> 1], off, acc);
            const float v = gxi::warp_red(acc);
            if (lane == 0) y[(size_t)t * (size_t)ystride + (size_t)row] = v;
        }
    } else {
        const uint4 w0 = gx::gx_ld_nt_u4<true>(wrow + ((size_t)(lane +   0) << 4));
        const uint4 w1 = gx::gx_ld_nt_u4<true>(wrow + ((size_t)(lane +  32) << 4));
        const uint4 w2 = gx::gx_ld_nt_u4<true>(wrow + ((size_t)(lane +  64) << 4));
        const uint4 w3 = gx::gx_ld_nt_u4<true>(wrow + ((size_t)(lane +  96) << 4));
        const uint4 w4 = gx::gx_ld_nt_u4<true>(wrow + ((size_t)(lane + 128) << 4));
        const uint4 w5 = gx::gx_ld_nt_u4<true>(wrow + ((size_t)(lane + 160) << 4));
        const uint4 w6 = gx::gx_ld_nt_u4<true>(wrow + ((size_t)(lane + 192) << 4));
        const uint4 w7 = gx::gx_ld_nt_u4<true>(wrow + ((size_t)(lane + 224) << 4));
        const float f0 = h2f(drow[(lane +   0) >> 1]);
        const float f1 = h2f(drow[(lane +  32) >> 1]);
        const float f2 = h2f(drow[(lane +  64) >> 1]);
        const float f3 = h2f(drow[(lane +  96) >> 1]);
        const float f4 = h2f(drow[(lane + 128) >> 1]);
        const float f5 = h2f(drow[(lane + 160) >> 1]);
        const float f6 = h2f(drow[(lane + 192) >> 1]);
        const float f7 = h2f(drow[(lane + 224) >> 1]);
#pragma unroll 1
        for (int t = 0; t < T; ++t) {
            const gxi::BlockQ8_1* bq = bq_t + (size_t)t * 128u;
            float acc = 0.0f;
            acc = burst_sdot4_dm10_step(w0, f0, bq[(lane +   0) >> 1], off, acc);
            acc = burst_sdot4_dm10_step(w1, f1, bq[(lane +  32) >> 1], off, acc);
            acc = burst_sdot4_dm10_step(w2, f2, bq[(lane +  64) >> 1], off, acc);
            acc = burst_sdot4_dm10_step(w3, f3, bq[(lane +  96) >> 1], off, acc);
            acc = burst_sdot4_dm10_step(w4, f4, bq[(lane + 128) >> 1], off, acc);
            acc = burst_sdot4_dm10_step(w5, f5, bq[(lane + 160) >> 1], off, acc);
            acc = burst_sdot4_dm10_step(w6, f6, bq[(lane + 192) >> 1], off, acc);
            acc = burst_sdot4_dm10_step(w7, f7, bq[(lane + 224) >> 1], off, acc);
            const float v = gxi::warp_red(acc);
            if (lane == 0) y[(size_t)t * (size_t)ystride + (size_t)row] = v;
        }
    }
}

// 7. Single-pass 0-ULP 35B Router (`DM_R=0` or `10`) + Shared-Expert Gate+Up SwiGLU across ALL T!
template <typename Spec, int DM_R>
__global__ void __launch_bounds__(256, 4)
k_burst_rtr_shgu_s50(I8Mat router8, I8Mat shg8, I8Mat shu8,
                     const gxi::BlockQ8_1* __restrict__ bq_t,
                     float* __restrict__ rlogits, float* __restrict__ sh_h, int T) {
    GX_KACQ();
    static constexpr int kRtrBlks = Spec::kNExperts >> 3;
    static_assert(Spec::kEmbd == 2048 && (Spec::kNExperts % 8) == 0 && (Spec::kFfn % 8) == 0,
                  "k_burst_rtr_shgu_s50 expects 35B geometry");

    const int wid  = (int)(threadIdx.x >> 5);
    const int lane = (int)(threadIdx.x & 31u);
    const int bx   = (int)blockIdx.x;
    const int off  = (lane & 1) << 4;

    if (bx < kRtrBlks) {
        const int row = bx * 8 + wid;
        const int8_t* wrow = (const int8_t*)router8.q + (size_t)row * 2048u;
        if constexpr (DM_R == 10) {
            const uint16_t* drow = (const uint16_t*)router8.dm + (size_t)row * 64u;
            const int swz = ((row >> 3) & 3) << 5;
            const int g0 = (lane +  0 + swz) & 127;
            const int g1 = (lane + 32 + swz) & 127;
            const int g2 = (lane + 64 + swz) & 127;
            const int g3 = (lane + 96 + swz) & 127;
            const uint4 w0 = gx::gx_ld_nt_u4<true>(wrow + ((size_t)g0 << 4));
            const uint4 w1 = gx::gx_ld_nt_u4<true>(wrow + ((size_t)g1 << 4));
            const uint4 w2 = gx::gx_ld_nt_u4<true>(wrow + ((size_t)g2 << 4));
            const uint4 w3 = gx::gx_ld_nt_u4<true>(wrow + ((size_t)g3 << 4));
            const float f0 = h2f(drow[g0 >> 1]);
            const float f1 = h2f(drow[g1 >> 1]);
            const float f2 = h2f(drow[g2 >> 1]);
            const float f3 = h2f(drow[g3 >> 1]);
#pragma unroll 1
            for (int t = 0; t < T; ++t) {
                const gxi::BlockQ8_1* bq = bq_t + (size_t)t * 64u;
                float acc = 0.0f;
                acc = burst_sdot4_dm10_step(w0, f0, bq[g0 >> 1], off, acc);
                acc = burst_sdot4_dm10_step(w1, f1, bq[g1 >> 1], off, acc);
                acc = burst_sdot4_dm10_step(w2, f2, bq[g2 >> 1], off, acc);
                acc = burst_sdot4_dm10_step(w3, f3, bq[g3 >> 1], off, acc);
                const float v = gxi::warp_red(acc);
                if (lane == 0) rlogits[(size_t)t * (size_t)Spec::kNExperts + (size_t)row] = v;
            }
        } else {
            const float2* drow = (const float2*)router8.dm + (size_t)row * 64u;
            const uint4 w0 = gx::gx_ld_nt_u4<true>(wrow + ((size_t)(lane +  0) << 4));
            const uint4 w1 = gx::gx_ld_nt_u4<true>(wrow + ((size_t)(lane + 32) << 4));
            const uint4 w2 = gx::gx_ld_nt_u4<true>(wrow + ((size_t)(lane + 64) << 4));
            const uint4 w3 = gx::gx_ld_nt_u4<true>(wrow + ((size_t)(lane + 96) << 4));
            const float2 dm0 = drow[(lane +  0) >> 1];
            const float2 dm1 = drow[(lane + 32) >> 1];
            const float2 dm2 = drow[(lane + 64) >> 1];
            const float2 dm3 = drow[(lane + 96) >> 1];
            auto step0 = [&](const uint4& w, const float2& dm, const gxi::BlockQ8_1& bk, float acc) {
                const uint4 qx = *(const uint4*)(bk.qs + off);
                int a = gxi::sdot4((int)w.x, (int)qx.x, 0);
                a = gxi::sdot4((int)w.y, (int)qx.y, a);
                a = gxi::sdot4((int)w.z, (int)qx.z, a);
                a = gxi::sdot4((int)w.w, (int)qx.w, a);
                const float sy = off ? bk.sy1 : bk.sy0;
                return fmaf(dm.x * bk.d, (float)a, acc) - dm.y * (bk.d * sy);
            };
#pragma unroll 1
            for (int t = 0; t < T; ++t) {
                const gxi::BlockQ8_1* bq = bq_t + (size_t)t * 64u;
                float acc = 0.0f;
                acc = step0(w0, dm0, bq[(lane +  0) >> 1], acc);
                acc = step0(w1, dm1, bq[(lane + 32) >> 1], acc);
                acc = step0(w2, dm2, bq[(lane + 64) >> 1], acc);
                acc = step0(w3, dm3, bq[(lane + 96) >> 1], acc);
                const float v = gxi::warp_red(acc);
                if (lane == 0) rlogits[(size_t)t * (size_t)Spec::kNExperts + (size_t)row] = v;
            }
        }
        return;
    }

    __shared__ float sm_g[8][kBurstMaxT];  // 4 KB LDS
    const int row = (bx - kRtrBlks) * 8 + wid;
    const int swz = ((row >> 3) & 3) << 5;
    const int g0 = (lane +  0 + swz) & 127;
    const int g1 = (lane + 32 + swz) & 127;
    const int g2 = (lane + 64 + swz) & 127;
    const int g3 = (lane + 96 + swz) & 127;
    {
        const int8_t* wrow = (const int8_t*)shg8.q + (size_t)row * 2048u;
        const uint16_t* drow = (const uint16_t*)shg8.dm + (size_t)row * 64u;
        const uint4 w0 = gx::gx_ld_nt_u4<true>(wrow + ((size_t)g0 << 4));
        const uint4 w1 = gx::gx_ld_nt_u4<true>(wrow + ((size_t)g1 << 4));
        const uint4 w2 = gx::gx_ld_nt_u4<true>(wrow + ((size_t)g2 << 4));
        const uint4 w3 = gx::gx_ld_nt_u4<true>(wrow + ((size_t)g3 << 4));
        const float f0 = h2f(drow[g0 >> 1]);
        const float f1 = h2f(drow[g1 >> 1]);
        const float f2 = h2f(drow[g2 >> 1]);
        const float f3 = h2f(drow[g3 >> 1]);
#pragma unroll 1
        for (int t = 0; t < T; ++t) {
            const gxi::BlockQ8_1* bq = bq_t + (size_t)t * 64u;
            float acc = 0.0f;
            acc = burst_sdot4_dm10_step(w0, f0, bq[g0 >> 1], off, acc);
            acc = burst_sdot4_dm10_step(w1, f1, bq[g1 >> 1], off, acc);
            acc = burst_sdot4_dm10_step(w2, f2, bq[g2 >> 1], off, acc);
            acc = burst_sdot4_dm10_step(w3, f3, bq[g3 >> 1], off, acc);
            const float vg = gxi::warp_red(acc);
            if (lane == 0) sm_g[wid][t] = silu_f(vg);
        }
    }
    {
        const int8_t* wrow = (const int8_t*)shu8.q + (size_t)row * 2048u;
        const uint16_t* drow = (const uint16_t*)shu8.dm + (size_t)row * 64u;
        const uint4 w0 = gx::gx_ld_nt_u4<true>(wrow + ((size_t)g0 << 4));
        const uint4 w1 = gx::gx_ld_nt_u4<true>(wrow + ((size_t)g1 << 4));
        const uint4 w2 = gx::gx_ld_nt_u4<true>(wrow + ((size_t)g2 << 4));
        const uint4 w3 = gx::gx_ld_nt_u4<true>(wrow + ((size_t)g3 << 4));
        const float f0 = h2f(drow[g0 >> 1]);
        const float f1 = h2f(drow[g1 >> 1]);
        const float f2 = h2f(drow[g2 >> 1]);
        const float f3 = h2f(drow[g3 >> 1]);
#pragma unroll 1
        for (int t = 0; t < T; ++t) {
            const gxi::BlockQ8_1* bq = bq_t + (size_t)t * 64u;
            float acc = 0.0f;
            acc = burst_sdot4_dm10_step(w0, f0, bq[g0 >> 1], off, acc);
            acc = burst_sdot4_dm10_step(w1, f1, bq[g1 >> 1], off, acc);
            acc = burst_sdot4_dm10_step(w2, f2, bq[g2 >> 1], off, acc);
            acc = burst_sdot4_dm10_step(w3, f3, bq[g3 >> 1], off, acc);
            const float vu = gxi::warp_red(acc);
            if (lane == 0) sh_h[(size_t)t * (size_t)Spec::kFfn + (size_t)row] = sm_g[wid][t] * vu;
        }
    }
}

// 8. Single-pass 0-ULP 35B Shared-Expert Down (`DM16 == 10, K=512`) + Routed Fold across ALL T!
template <typename Spec>
__global__ void __launch_bounds__(128, 8)
k_burst_shd_fold_dm10(const void* __restrict__ Wq, const void* __restrict__ Wdm,
                      const gxi::BlockQ8_1* __restrict__ sh_q8,
                      const float* __restrict__ down_part,
                      const float* __restrict__ lw, const int* __restrict__ nl,
                      const float* __restrict__ shg, float* __restrict__ routed_t,
                      float* __restrict__ block_out_t, int T) {
    GX_KACQ();
    static constexpr int kEmbd = Spec::kEmbd;
    static constexpr int kTopK = Spec::kTopK;
    static constexpr int kShBlocks = Spec::kFfn >> 5;  // 16
    static constexpr float kShScale = (Spec::kTP > 1) ? 0.5f : 1.0f;
    static_assert(Spec::kFfn == 512 && (kEmbd % 8) == 0, "k_burst_shd_fold_dm10 expects 35B geometry");

    const int tid = (int)threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int hw = lane >> 4;
    const int hl = lane & 15;
    const int hw_base = hw << 4;
    const int row = (int)blockIdx.x * 8 + wid * 2 + hw;

    const int8_t* wrow = (const int8_t*)Wq + (int64_t)row * 512;
    const uint16_t* drow = (const uint16_t*)Wdm + (int64_t)row * 16;
    const int b0 = hl >> 1;
    const int off = (hl & 1) << 4;
    const uint4 w0 = gx::gx_ld_nt_u4<true>(wrow + ((size_t)hl << 4));
    const uint4 w1 = gx::gx_ld_nt_u4<true>(wrow + ((size_t)(hl + 16) << 4));
    const float d0 = h2f(drow[b0]);
    const float d1 = h2f(drow[(hl + 16) >> 1]);

#pragma unroll 1
    for (int t = 0; t < T; ++t) {
        const gxi::BlockQ8_1& bk0 = sh_q8[(size_t)t * kShBlocks + b0];
        const gxi::BlockQ8_1& bk1 = sh_q8[(size_t)t * kShBlocks + ((hl + 16) >> 1)];
        const uint4 qx0 = *(const uint4*)(bk0.qs + off);
        const uint4 qx1 = *(const uint4*)(bk1.qs + off);
        int i0 = gxi::sdot4((int)w0.x, (int)qx0.x, 0);
        i0 = gxi::sdot4((int)w0.y, (int)qx0.y, i0);
        i0 = gxi::sdot4((int)w0.z, (int)qx0.z, i0);
        i0 = gxi::sdot4((int)w0.w, (int)qx0.w, i0);
        int i1 = gxi::sdot4((int)w1.x, (int)qx1.x, 0);
        i1 = gxi::sdot4((int)w1.y, (int)qx1.y, i1);
        i1 = gxi::sdot4((int)w1.z, (int)qx1.z, i1);
        i1 = gxi::sdot4((int)w1.w, (int)qx1.w, i1);
        const float sh_part = fmaf(d0 * bk0.d, (float)i0, 0.0f) + fmaf(d1 * bk1.d, (float)i1, 0.0f);
        const float sh_acc = s50_fast::warp_sum_16(sh_part);

        const int n = nl[t];
        float w_hl = 0.0f, dp_hl = 0.0f;
        if (hl < n) {
            w_hl = lw[(size_t)t * kTopK + hl];
            if (w_hl != 0.0f) dp_hl = down_part[((size_t)t * kTopK + hl) * kEmbd + row];
        }
        float racc = 0.0f;
        for (int j = 0; j < n; ++j) {
            const float wj  = __shfl(w_hl,  hw_base + j, 32);
            const float dpj = __shfl(dp_hl, hw_base + j, 32);
            if (hl == 0 && wj != 0.0f) racc = fmaf(wj, dpj, racc);
        }
        if (hl == 0) {
            const float val = racc + (kShScale * shg[t]) * sh_acc;
            if constexpr (Spec::kTP == 1) routed_t[(size_t)t * kEmbd + row] = racc;
            block_out_t[(size_t)t * kEmbd + row] = val;
        }
    }
}

struct BurstPhase0Meta {
    bool is_qsa = false;
    bool have_out_q8 = false;
    bool out_gemv_done = false;
};

static inline BurstPhase0Meta burst_layer_phase0_pre_ar(
        const Args& P_L, int T, const BurstSlice* sls, int n_sl,
        const LayerAddr& A, int L, hipStream_t st,
        const BurstCard& B, const BatchSpace& S0, bool lazy) {
    BurstPhase0Meta meta{};
    const bool is_qsa = ((L % 4) == 3);
    meta.is_qsa = is_qsa;

    // 1. DFlash-2 tap (!df2_tap_block_input -> QFN raw R mean)
    if (P_L.rank == 0 && B.df2_tap != nullptr && !P_L.df2_tap_block_input) {
        for (int ti = 0; ti < P_L.df2_n_taps; ++ti) {
            if (L == P_L.df2_tap_entry[ti]) {
                k_df2_tap_hc_mean_b<<<dim3(grd(kEmbd >> 2, 256), (unsigned)T), 256, 0, st>>>(
                    B.R, B.df2_tap, P_L.df2_n_taps, ti);
                break;
            }
        }
    }

    // 2. PLE injection on layer kPleLayer (sequential across slices -> exact 0-ULP ple_hist!)
    if (L == gx::ActiveSpec::kPleLayer) {
        for (int si = 0; si < n_sl; ++si) {
            BatchSpace sv = burst_slice_view(B, S0, sls[si].off);
            const int cT = sls[si].len;
            if (!d1_batch::launch_ple_b<gx::ActiveSpec>(P_L, cT, sv, st)) {
                Args Pt[kMaxT];
                for (int t = 0; t < cT; ++t) {
                    Pt[t] = batch_args(P_L, sv, t);
                    tp2_ple(Pt[t], st);
                    GXH(hipMemcpyAsync(sv.xn_t + (int64_t)t * kD, Pt[t].xn,
                                       (size_t)kD * sizeof(float), hipMemcpyDeviceToDevice, st));
                }
            }
        }
    }

    // 3. Site-0 HC read (+ BlockQ8_1 quant): 1-pass Q8_0 across ALL T tokens (fallback: slices)
    float* mixed_site0 = B.mixed;
    bool all_mq8 = true;
    if (!launch_burst_hc_read_q8(P_L, B, A, 0, T, st, &all_mq8)) {
        all_mq8 = true;
        for (int si = 0; si < n_sl; ++si) {
            const int s0 = sls[si].off;
            const int cT = sls[si].len;
            BatchSpace sv = burst_slice_view(B, S0, s0);
            Args Pt[kMaxT];
            for (int t = 0; t < cT; ++t) Pt[t] = batch_args(P_L, sv, t);
            float* m_dst = mixed_site0 + (size_t)s0 * (size_t)kEmbd;
            bool hq = false;
            tp2_hc_read_b(Pt, cT, A, 0, st, sv, m_dst, false, &hq);
            if (!hq && (w6b_batch::w6b_mask() & 2) && sv.mixed_q8) {
                w6b_batch::k_quant_q8_b<<<dim3(kEmbd >> 5, cT), 32, 0, st>>>(m_dst, sv.mixed_q8, kEmbd, kEmbd);
                hq = true;
            }
            if (!hq) all_mq8 = false;
        }
    }
    const gxi::BlockQ8_1* mq8_all = all_mq8 ? B.mixed_q8 : nullptr;

    // 4. DFlash-2 tap (df2_tap_block_input -> 35B site-0 mixed)
    if (P_L.rank == 0 && B.df2_tap != nullptr && P_L.df2_tap_block_input) {
        for (int ti = 0; ti < P_L.df2_n_taps; ++ti) {
            if (L == P_L.df2_tap_entry[ti]) {
                k_df2_tap_copy_b<<<dim3(grd(kEmbd >> 2, 256), (unsigned)T), 256, 0, st>>>(
                    mixed_site0, B.df2_tap, P_L.df2_n_taps, ti);
                break;
            }
        }
    }

    // 5. Attention core (QSA vs GDN)
    if (is_qsa) {
        const int isl = gx::ActiveSpec::global_kv_slot(L);
        float* idx_ktmp_L = B.idx_ktmp_t + (size_t)isl * (size_t)B.maxt * 128u;
        if (Q_kv_paged(P_L)) {
            const bool has_idx_p1 = (A.idx_on != 0 && P_L.idx_pool != nullptr);
            const bool idx_ready_p1 = has_idx_p1 && P_L.idx_blocks > 0 && A.idxq8.q && A.idxk8.q &&
                                      B.idx_q_t && B.idx_sel_t && B.idx_nsel_t && S0.aux_isc &&
                                      (t2_mask() & 32) && w4f_prod::w4f_idx_cd_enabled();
            if (gxt3_v03::p1_batch_decode_enabled() && !bt_seq_mode() && P_L.idx_qsave == nullptr &&
                (!has_idx_p1 || idx_ready_p1)) {
                // v0.3.0 P1 (FlatCake [N1] FC-CIO + DualPath [N6]): batched indexer -> window-union
                // probe overlapped with slice QKV GEMVs -> wait_install -> batched prep + s50 QSA.
                gxi::BlockQ8_1* aoq8_all = ((w6b_batch::w6b_mask() & 2) && B.attn_o_q8) ? B.attn_o_q8 : nullptr;
                bool all_aoq8 = (aoq8_all != nullptr);
                if (has_idx_p1) {
                    constexpr int qdim = gx::ActiveSpec::kIdxHeads * gx::ActiveSpec::kIdxDim;
                    constexpr int kdim = gx::ActiveSpec::kIdxDim;
                    float* ktmp_vram = B.rb_in_vram ? idx_ktmp_L : B.idx_ktmp_cur;
                    for (int si = 0; si < n_sl; ++si) {
                        const int s0 = sls[si].off;
                        const int cT = sls[si].len;
                        const float* mx_sl = B.mixed + (size_t)s0 * (size_t)kEmbd;
                        const gxi::BlockQ8_1* mq8_sl =
                            mq8_all ? (mq8_all + (size_t)s0 * (size_t)(kEmbd >> 5)) : nullptr;
                        if (!(mq8_sl && (w6c_idx::w6c_mask() & 4) &&
                              w6b_batch::launch_gemv_q8_w6b(A.idxq8, mq8_sl, B.idx_q_t + (size_t)s0 * qdim, qdim, kEmbd, cT, qdim, st)) &&
                            !tq8_b(A.idxq8, mx_sl, B.idx_q_t + (size_t)s0 * qdim, qdim, kEmbd, cT, kEmbd, qdim, st)) {
                            for (int lt = 0; lt < cT; ++lt)
                                tq8(A.idxq8, mx_sl + (size_t)lt * kEmbd, B.idx_q_t + (size_t)(s0 + lt) * qdim, qdim, kEmbd, st, "idx_q");
                        }
                        if (!(mq8_sl && (w6c_idx::w6c_mask() & 4) &&
                              w6b_batch::launch_gemv_q8_w6b(A.idxk8, mq8_sl, ktmp_vram + (size_t)s0 * kdim, kdim, kEmbd, cT, kdim, st)) &&
                            !tq8_b(A.idxk8, mx_sl, ktmp_vram + (size_t)s0 * kdim, kdim, kEmbd, cT, kEmbd, kdim, st)) {
                            for (int lt = 0; lt < cT; ++lt)
                                tq8(A.idxk8, mx_sl + (size_t)lt * kEmbd, ktmp_vram + (size_t)(s0 + lt) * kdim, kdim, kEmbd, st, "idx_k");
                        }
                    }
                    if (!B.rb_in_vram) {
                        const size_t n4 = ((size_t)T * (size_t)kdim) >> 2;
                        k_burst_copy_f4<<<grd((int)n4, 256), 256, 0, st>>>(idx_ktmp_L, ktmp_vram, n4);
                    }
                    d1_batch::k_idx_q_b<gx::ActiveSpec><<<dim3(gx::ActiveSpec::kIdxHeads, T), kdim, 0, st>>>(
                        B.idx_q_t, (const float*)A.idx_qn, B.pos);
                    d1_batch::k_idx_k_append_b<gx::ActiveSpec><<<1, kdim, 0, st>>>(
                        T, ktmp_vram, (const float*)A.idx_kn, P_L.idx_pool, P_L.idx_dead, P_L.idx_tail, B.pos);
                }

                const int nbmax = P_L.idx_blocks > 0 ? P_L.idx_blocks : 1;
                const int sblk  = ((nbmax + 31) / 32 < 768) ? ((nbmax + 31) / 32) : 768;
                const int g_sc  = sblk > 0 ? sblk : 1;
                constexpr int kKvW = kLocKvHeads * kHeadDim;

                for (int si = 0; si < n_sl; ++si) {
                    const int s0 = sls[si].off;
                    const int cT = sls[si].len;
                    BatchSpace sv = burst_slice_view(B, S0, s0);
                    const gxi::BlockQ8_1* mq8_sl =
                        mq8_all ? (mq8_all + (size_t)s0 * (size_t)(kEmbd >> 5)) : nullptr;
                    int* sel_base = has_idx_p1 ? (int*)sv.idx_sel_t : nullptr;
                    if (has_idx_p1) {
                        if (cT == 1) {
                            k_idx_score_fast<<<g_sc, 128, 0, st>>>(
                                P_L.idx_pool, P_L.idx_dead, sv.idx_q_t, nbmax, sv.pos, S0.aux_isc);
                        } else {
#define GX_BP1_IDXSC(N)                                                                              \
    case N:                                                                                          \
        if constexpr (kMaxT >= (N) && gx::ActiveSpec::kIdxHeads == 4 && gx::ActiveSpec::kIdxDim == 128) { \
            d1_batch::k_idx_score_fast_b<gx::ActiveSpec, N><<<g_sc, 128, 0, st>>>(                   \
                P_L.idx_pool, P_L.idx_dead, sv.idx_q_t, nbmax, sv.pos, S0.aux_isc);                  \
        }                                                                                            \
        break
                            switch (cT) {
                                GX_BP1_IDXSC(2);  GX_BP1_IDXSC(3);  GX_BP1_IDXSC(4);  GX_BP1_IDXSC(5);
                                GX_BP1_IDXSC(6);  GX_BP1_IDXSC(7);  GX_BP1_IDXSC(8);  GX_BP1_IDXSC(9);
                                GX_BP1_IDXSC(10); GX_BP1_IDXSC(11); GX_BP1_IDXSC(12); GX_BP1_IDXSC(13);
                                GX_BP1_IDXSC(14); GX_BP1_IDXSC(15); GX_BP1_IDXSC(16);
                            }
#undef GX_BP1_IDXSC
                        }
                        if (!w6c_idx::launch_idx_select_1blk<gx::ActiveSpec>(
                                S0.aux_isc, nbmax, gx::ActiveSpec::kIdxWidth, sv.pos,
                                sel_base, sv.idx_nsel_t, cT, 2056, st)) {
                            for (int lt = 0; lt < cT; ++lt) {
                                w4f_prod::launch_idx_select_cd<gx::ActiveSpec>(
                                    S0.aux_isc + (size_t)lt * nbmax, nbmax, gx::ActiveSpec::kIdxWidth,
                                    sv.pos + lt, sel_base + (size_t)lt * 2056, sv.idx_nsel_t + lt,
                                    P_L.errflag, st);
                            }
                        }
                    }

                    const int subT_cap = gxt3_v03::p1_decode_sub_t(
                        cT, P_L.kv_pager.vram_pages, gxt3::kMaxMissPages, gxt3_v03::p1_strict_subt_enabled());
                    const int subT0 = (subT_cap < cT) ? subT_cap : cT;
                    gxt3_v03::k_kv_pager_probe_batch_v03<<<1, 256, 0, st>>>(
                        P_L.kv_pager, sv.pos, subT0, has_idx_p1 ? sel_base : nullptr,
                        has_idx_p1 ? sv.idx_nsel_t : nullptr, 2056, P_L.k8, P_L.v8,
                        P_L.errflag, P_L.qsa_layer, /*is_spec=*/1);

                    // Slice QKV GEMVs overlap slice-0 CardPager HipFile P2P DMA.
                    int qkv_rc = w6b_batch::launch_qsa_qkv_fused_q8_w6b<gx::ActiveSpec>(A, cT, mq8_sl, sv.qg, sv.kv, st);
                    if (qkv_rc == 0) qkv_rc = d1_batch::launch_qsa_qkv_fused_b<gx::ActiveSpec>(P_L, A, cT, sv.mixed, sv.qg, sv.kv, st);
                    if (qkv_rc == 0) {
                        if (!w6b_batch::launch_gemv_q8_w6b(A.k8, mq8_sl, sv.kv, kKvW, kEmbd, cT, 2 * kKvW, st) &&
                            !tq8_b(A.k8, sv.mixed, sv.kv, kKvW, kEmbd, cT, kEmbd, 2 * kKvW, st)) {
                            for (int lt = 0; lt < cT; ++lt)
                                tq8(A.k8, sv.mixed + (size_t)lt * kEmbd, sv.kv + (size_t)lt * 2 * kKvW, kKvW, kEmbd, st, "attn_k");
                        }
                        if (!w6b_batch::launch_gemv_q8_w6b(A.v8, mq8_sl, sv.kv + kKvW, kKvW, kEmbd, cT, 2 * kKvW, st) &&
                            !tq8_b(A.v8, sv.mixed, sv.kv + kKvW, kKvW, kEmbd, cT, kEmbd, 2 * kKvW, st)) {
                            for (int lt = 0; lt < cT; ++lt)
                                tq8(A.v8, sv.mixed + (size_t)lt * kEmbd, sv.kv + (size_t)lt * 2 * kKvW + kKvW, kKvW, kEmbd, st, "attn_v");
                        }
                    }
                    if (qkv_rc < 2) {
                        if (!w6b_batch::launch_gemv_q8_w6b(A.qg8, mq8_sl, sv.qg, kQsaQLoc, kEmbd, cT, kQsaQLoc, st) &&
                            !tq8_b(A.qg8, sv.mixed, sv.qg, kQsaQLoc, kEmbd, cT, kEmbd, kQsaQLoc, st)) {
                            for (int lt = 0; lt < cT; ++lt)
                                tq8(A.qg8, sv.mixed + (size_t)lt * kEmbd, sv.qg + (size_t)lt * kQsaQLoc, kQsaQLoc, kEmbd, st, "attn_q");
                        }
                    }

                    for (int lt0 = 0; lt0 < cT; lt0 += subT_cap) {
                        const int subT = ((cT - lt0) < subT_cap) ? (cT - lt0) : subT_cap;
                        float* qg_sub  = sv.qg + (size_t)lt0 * (size_t)kQsaQLoc;
                        float* kv_sub  = sv.kv + (size_t)lt0 * (size_t)(2 * kKvW);
                        const int* pos_sub  = sv.pos + lt0;
                        const int* sel_sub  = has_idx_p1 ? (sel_base + (size_t)lt0 * 2056u) : nullptr;
                        const int* nsel_sub = has_idx_p1 ? (sv.idx_nsel_t + lt0) : nullptr;
                        float* ao_f_sub     = sv.attn_o + (size_t)lt0 * (size_t)kQsaOutKLoc;
                        gxi::BlockQ8_1* ao_q8_sub =
                            aoq8_all ? (sv.attn_o_q8 + (size_t)lt0 * (size_t)(kQsaOutKLoc >> 5)) : nullptr;

                        if (lt0 > 0) {
                            gxt3_v03::k_kv_pager_probe_batch_v03<<<1, 256, 0, st>>>(
                                P_L.kv_pager, pos_sub, subT, sel_sub, nsel_sub, 2056,
                                P_L.k8, P_L.v8, P_L.errflag, P_L.qsa_layer, /*is_spec=*/1);
                        }
                        gxt3::k_kv_pager_wait_install<<<1, 256, 0, st>>>(
                            P_L.kv_pager, P_L.k8, P_L.v8, P_L.errflag, P_L.qsa_layer);
                        k_qsa_prep_fused_b<<<dim3(kLocQHeads + kLocKvHeads, subT), 256, 0, st>>>(
                            P_L, qg_sub, kv_sub, pos_sub);

                        if (!s50_fast::launch_qsa_attn_gqa8_s50<gx::ActiveSpec>(
                                P_L, subT, qg_sub, pos_sub, sel_sub, nsel_sub, has_idx_p1 ? 2056 : 0,
                                S0.qsa_part_b, ao_f_sub, ao_q8_sub, st)) {
                            if constexpr (gx::ActiveSpec::kQsaHeadDim == 256) {
                                if (has_idx_p1) {
                                    dim3 sq(kLocQHeads, kQsaSplits, subT);
                                    if (w6c_idx::w6c_mask() & 8)
                                        w6c_idx::k_qsa_attn_split_sparse_w6c<gx::ActiveSpec><<<sq, kHeadDim, kQsaTile * (int)sizeof(float), st>>>(
                                            P_L, qg_sub, pos_sub, sel_sub, nsel_sub, S0.qsa_part_b);
                                    else
                                        d1_batch::k_qsa_attn_split_sparse_b<gx::ActiveSpec><<<sq, kHeadDim, kQsaTile * (int)sizeof(float), st>>>(
                                            P_L, qg_sub, pos_sub, sel_sub, nsel_sub, S0.qsa_part_b);
                                    d1_batch::k_qsa_attn_merge_d1<gx::ActiveSpec><<<dim3(kLocQHeads, subT), kHeadDim, 0, st>>>(
                                        S0.qsa_part_b, qg_sub, ao_f_sub, ao_q8_sub);
                                } else {
                                    all_aoq8 = false;
                                    for (int k = 0; k < subT; ++k) {
                                        Args Q = batch_args(P_L, sv, lt0 + k);
                                        dim3 sq(kLocQHeads, kQsaSplits);
                                        k_qsa_attn_split<<<sq, 256, kQsaTile * (int)sizeof(float), st>>>(Q);
                                        k_qsa_attn_merge<<<kLocQHeads, 256, 0, st>>>(Q);
                                    }
                                }
                            } else {
                                all_aoq8 = false;
                            }
                        }
                    }
                }
                GXH(hipGetLastError());
                meta.have_out_q8 = all_aoq8;
                return meta;
            }
            // Spilled paged KV path (c638f44 default when GX_V03_P1_NVME_KV=0): exact per-token probe + wait_install + QSA
            const bool use_w6c_paged = (w6c_idx::w6c_mask() & 1) && (P_L.s2_mask & 2) && (B.attn_o_q8 != nullptr);
            bool used_ao_q8 = false;
            for (int si = 0; si < n_sl; ++si) {
                const int s0 = sls[si].off;
                const int cT = sls[si].len;
                BatchSpace sv = burst_slice_view(B, S0, s0);
                const gxi::BlockQ8_1* mq8_sl = mq8_all ? (mq8_all + (size_t)s0 * (size_t)(kEmbd >> 5)) : nullptr;
                int qkv_rc = w6b_batch::launch_qsa_qkv_fused_q8_w6b<gx::ActiveSpec>(A, cT, mq8_sl, sv.qg, sv.kv, st);
                if (qkv_rc == 0) qkv_rc = d1_batch::launch_qsa_qkv_fused_b<gx::ActiveSpec>(P_L, A, cT, sv.mixed, sv.qg, sv.kv, st);
                if (qkv_rc == 0) {
                    constexpr int kKvW = kLocKvHeads * kHeadDim;
                    if (!w6b_batch::launch_gemv_q8_w6b(A.k8, mq8_sl, sv.kv, kKvW, kEmbd, cT, 2 * kKvW, st))
                        (void)tq8_b(A.k8, sv.mixed, sv.kv, kKvW, kEmbd, cT, kEmbd, 2 * kKvW, st);
                    if (!w6b_batch::launch_gemv_q8_w6b(A.v8, mq8_sl, sv.kv + kKvW, kKvW, kEmbd, cT, 2 * kKvW, st))
                        (void)tq8_b(A.v8, sv.mixed, sv.kv + kKvW, kKvW, kEmbd, cT, kEmbd, 2 * kKvW, st);
                }
                if (qkv_rc < 2) {
                    if (!w6b_batch::launch_gemv_q8_w6b(A.qg8, mq8_sl, sv.qg, kQsaQLoc, kEmbd, cT, kQsaQLoc, st))
                        (void)tq8_b(A.qg8, sv.mixed, sv.qg, kQsaQLoc, kEmbd, cT, kEmbd, kQsaQLoc, st);
                }
                for (int lt = 0; lt < cT; ++lt) {
                    const int gt = s0 + lt;
                    Args Q = batch_args(P_L, sv, lt);
                    const void* t_xq8 = mq8_sl ? (const void*)(mq8_sl + (size_t)lt * (kEmbd >> 5)) : nullptr;
                    tp2_idx_step(Q, A, st, t_xq8);
                    if (A.idx_on && P_L.idx_pool != nullptr) {
                        k_burst_copy_f4<<<1, 32, 0, st>>>(idx_ktmp_L + (size_t)gt * 128u, Q.idx_ktmp, 32u);
                    }
                    gxt3::k_kv_pager_probe<<<1, 256, 0, st>>>(Q.kv_pager, Q.cur_pos, Q.idx_sel, Q.idx_nsel,
                                                             Q.k8, Q.v8, Q.errflag, Q.qsa_layer, 1);
                    gxt3::k_kv_pager_wait_install<<<1, 256, 0, st>>>(Q.kv_pager, Q.k8, Q.v8, Q.errflag, Q.qsa_layer);
                    k_qsa_prep_fused<<<kLocQHeads + kLocKvHeads, 256, 0, st>>>(Q);
                    gxi::BlockQ8_1* ao_q8_t =
                        B.attn_o_q8 ? (B.attn_o_q8 + (size_t)gt * (size_t)(kQsaOutKLoc >> 5)) : nullptr;
                    if (s50_fast::launch_qsa_attn_gqa8_s50<gx::ActiveSpec>(
                            Q, 1, Q.qg, Q.cur_pos, Q.idx_sel, Q.idx_nsel, 2056, Q.qsa_part, Q.attn_o, ao_q8_t, st)) {
                        if (gt == 0) used_ao_q8 = (ao_q8_t != nullptr);
                    } else if (use_w6c_paged) {
                        Args Qw = Q;
                        Qw.attn_o_q8 = (void*)ao_q8_t;
                        w6c_idx::launch_qsa_attn_auto_w6c<gx::ActiveSpec>(Qw, -1, st);
                        if (gt == 0) used_ao_q8 = true;
                    } else {
                        dim3 sqb(kLocQHeads, kQsaSplits);
                        k_qsa_attn_split<<<sqb, 256, kQsaTile * (int)sizeof(float), st>>>(Q);
                        k_qsa_attn_merge<<<kLocQHeads, 256, 0, st>>>(Q);
                    }
                }
            }
            meta.have_out_q8 = used_ao_q8;
            return meta;
        }

        // Unspilled QSA fast path: TP=1 1-pass QKV GEMVs (TP=2 keeps LDS-tiled w6b/s50!) -> 1-launch prep
        bool qsa_qkv_fast = false;
        if constexpr (gx::ActiveSpec::kTP == 1 && gx::ActiveSpec::kEmbd == 2048) {
            if (mq8_all && (w6b_batch::w6b_mask() & 2) &&
                A.qg8.q && A.qg8.dm && A.qg8.dm16 == 10 &&
                A.k8.q  && A.k8.dm  && A.k8.dm16  == 10 &&
                A.v8.q  && A.v8.dm  && A.v8.dm16  == 10) {
                constexpr int kKvW = kLocKvHeads * kHeadDim;
                k_burst_qsa_qkv_dm10<gx::ActiveSpec><<<(kQsaQLoc + 2 * kKvW) >> 3, 256, 0, st>>>(
                    A.qg8, A.k8, A.v8, mq8_all, B.qg, B.kv, T);
                qsa_qkv_fast = true;
            }
        }
        if (!qsa_qkv_fast) {
            for (int si = 0; si < n_sl; ++si) {
                const int s0 = sls[si].off;
                const int cT = sls[si].len;
                BatchSpace sv = burst_slice_view(B, S0, s0);
                const gxi::BlockQ8_1* mq8_sl = mq8_all ? (mq8_all + (size_t)s0 * (size_t)(kEmbd >> 5)) : nullptr;
                int qkv_rc = w6b_batch::launch_qsa_qkv_fused_q8_w6b<gx::ActiveSpec>(A, cT, mq8_sl, sv.qg, sv.kv, st);
                if (qkv_rc == 0) qkv_rc = d1_batch::launch_qsa_qkv_fused_b<gx::ActiveSpec>(P_L, A, cT, sv.mixed, sv.qg, sv.kv, st);
                if (qkv_rc == 0) {
                    constexpr int kKvW = kLocKvHeads * kHeadDim;
                    if (!w6b_batch::launch_gemv_q8_w6b(A.k8, mq8_sl, sv.kv, kKvW, kEmbd, cT, 2 * kKvW, st) &&
                        !tq8_b(A.k8, sv.mixed, sv.kv, kKvW, kEmbd, cT, kEmbd, 2 * kKvW, st)) {
                        for (int lt = 0; lt < cT; ++lt)
                            tq8(A.k8, sv.mixed + (size_t)lt * kEmbd, sv.kv + (size_t)lt * 2 * kKvW, kKvW, kEmbd, st, "attn_k");
                    }
                    if (!w6b_batch::launch_gemv_q8_w6b(A.v8, mq8_sl, sv.kv + kKvW, kKvW, kEmbd, cT, 2 * kKvW, st) &&
                        !tq8_b(A.v8, sv.mixed, sv.kv + kKvW, kKvW, kEmbd, cT, kEmbd, 2 * kKvW, st)) {
                        for (int lt = 0; lt < cT; ++lt)
                            tq8(A.v8, sv.mixed + (size_t)lt * kEmbd, sv.kv + (size_t)lt * 2 * kKvW + kKvW, kKvW, kEmbd, st, "attn_v");
                    }
                }
                if (qkv_rc < 2) {
                    if (!w6b_batch::launch_gemv_q8_w6b(A.qg8, mq8_sl, sv.qg, kQsaQLoc, kEmbd, cT, kQsaQLoc, st) &&
                        !tq8_b(A.qg8, sv.mixed, sv.qg, kQsaQLoc, kEmbd, cT, kEmbd, kQsaQLoc, st)) {
                        for (int lt = 0; lt < cT; ++lt)
                            tq8(A.qg8, sv.mixed + (size_t)lt * kEmbd, sv.qg + (size_t)lt * kQsaQLoc, kQsaQLoc, kEmbd, st, "attn_q");
                    }
                }
            }
        }
        k_qsa_prep_fused_b<<<dim3(kLocQHeads + kLocKvHeads, T), 256, 0, st>>>(P_L, B.qg, B.kv, B.pos);
        GXH(hipGetLastError());

        gxi::BlockQ8_1* aoq8_all = ((w6b_batch::w6b_mask() & 2) && B.attn_o_q8) ? B.attn_o_q8 : nullptr;
        bool all_aoq8 = (aoq8_all != nullptr);
        if (A.idx_on && P_L.idx_pool != nullptr && P_L.idx_blocks > 0 && A.idxq8.q && A.idxk8.q) {
            constexpr int qdim = gx::ActiveSpec::kIdxHeads * gx::ActiveSpec::kIdxDim;
            constexpr int kdim = gx::ActiveSpec::kIdxDim;
            float* ktmp_vram = B.rb_in_vram ? idx_ktmp_L : B.idx_ktmp_cur;
            for (int si = 0; si < n_sl; ++si) {
                const int s0 = sls[si].off;
                const int cT = sls[si].len;
                const float* mx_sl = B.mixed + (size_t)s0 * (size_t)kEmbd;
                const gxi::BlockQ8_1* mq8_sl = mq8_all ? (mq8_all + (size_t)s0 * (size_t)(kEmbd >> 5)) : nullptr;
                if (!(mq8_sl && (w6c_idx::w6c_mask() & 4) &&
                      w6b_batch::launch_gemv_q8_w6b(A.idxq8, mq8_sl, B.idx_q_t + (size_t)s0 * qdim, qdim, kEmbd, cT, qdim, st)))
                    (void)tq8_b(A.idxq8, mx_sl, B.idx_q_t + (size_t)s0 * qdim, qdim, kEmbd, cT, kEmbd, qdim, st);
                if (!(mq8_sl && (w6c_idx::w6c_mask() & 4) &&
                      w6b_batch::launch_gemv_q8_w6b(A.idxk8, mq8_sl, ktmp_vram + (size_t)s0 * kdim, kdim, kEmbd, cT, kdim, st)))
                    (void)tq8_b(A.idxk8, mx_sl, ktmp_vram + (size_t)s0 * kdim, kdim, kEmbd, cT, kEmbd, kdim, st);
            }
            if (!B.rb_in_vram) {
                const size_t n4 = ((size_t)T * (size_t)kdim) >> 2;
                k_burst_copy_f4<<<grd((int)n4, 256), 256, 0, st>>>(idx_ktmp_L, ktmp_vram, n4);
            }
            d1_batch::k_idx_q_b<gx::ActiveSpec><<<dim3(gx::ActiveSpec::kIdxHeads, T), kdim, 0, st>>>(
                B.idx_q_t, (const float*)A.idx_qn, B.pos);
            d1_batch::k_idx_k_append_b<gx::ActiveSpec><<<1, kdim, 0, st>>>(
                T, ktmp_vram, (const float*)A.idx_kn, P_L.idx_pool, P_L.idx_dead, P_L.idx_tail, B.pos);

            const int nbmax = P_L.idx_blocks > 0 ? P_L.idx_blocks : 1;
            const int sblk = ((nbmax + 31) / 32 < 768) ? ((nbmax + 31) / 32) : 768;
            const int g_sc = sblk > 0 ? sblk : 1;

            for (int si = 0; si < n_sl; ++si) {
                const int s0 = sls[si].off;
                const int cT = sls[si].len;
                BatchSpace sv = burst_slice_view(B, S0, s0);
#define GX_B_IDXSC(N)                                                                                \
    case N:                                                                                          \
        if constexpr (kMaxT >= (N) && gx::ActiveSpec::kIdxHeads == 4 && gx::ActiveSpec::kIdxDim == 128) { \
            d1_batch::k_idx_score_fast_b<gx::ActiveSpec, N><<<g_sc, 128, 0, st>>>(                   \
                P_L.idx_pool, P_L.idx_dead, sv.idx_q_t, nbmax, sv.pos, S0.aux_isc);                  \
        }                                                                                            \
        break
                switch (cT) {
                    GX_B_IDXSC(2); GX_B_IDXSC(3); GX_B_IDXSC(4); GX_B_IDXSC(5);
                    GX_B_IDXSC(6); GX_B_IDXSC(7); GX_B_IDXSC(8); GX_B_IDXSC(9);
                    GX_B_IDXSC(10); GX_B_IDXSC(11); GX_B_IDXSC(12); GX_B_IDXSC(13);
                    GX_B_IDXSC(14); GX_B_IDXSC(15); GX_B_IDXSC(16);
                }
#undef GX_B_IDXSC
                int* sel_base = (int*)sv.idx_sel_t;
                if (!w6c_idx::launch_idx_select_1blk<gx::ActiveSpec>(
                        S0.aux_isc, nbmax, gx::ActiveSpec::kIdxWidth, sv.pos, sel_base, sv.idx_nsel_t, cT, 2056, st)) {
                    for (int lt = 0; lt < cT; ++lt) {
                        w4f_prod::launch_idx_select_cd<gx::ActiveSpec>(
                            S0.aux_isc + (size_t)lt * nbmax, nbmax, gx::ActiveSpec::kIdxWidth, sv.pos + lt,
                            sel_base + (size_t)lt * 2056, sv.idx_nsel_t + lt, P_L.errflag, st);
                    }
                }
                gxi::BlockQ8_1* ao_sl = aoq8_all ? sv.attn_o_q8 : nullptr;
                if (!s50_fast::launch_qsa_attn_gqa8_s50<gx::ActiveSpec>(
                        P_L, cT, sv.qg, sv.pos, sel_base, sv.idx_nsel_t, 2056,
                        S0.qsa_part_b, sv.attn_o, ao_sl, st)) {
                    if constexpr (gx::ActiveSpec::kQsaHeadDim == 256) {
                        dim3 sq(kLocQHeads, kQsaSplits, cT);
                        if (w6c_idx::w6c_mask() & 8)
                            w6c_idx::k_qsa_attn_split_sparse_w6c<gx::ActiveSpec><<<sq, kHeadDim, kQsaTile * (int)sizeof(float), st>>>(
                                P_L, sv.qg, sv.pos, sel_base, sv.idx_nsel_t, S0.qsa_part_b);
                        else
                            d1_batch::k_qsa_attn_split_sparse_b<gx::ActiveSpec><<<sq, kHeadDim, kQsaTile * (int)sizeof(float), st>>>(
                                P_L, sv.qg, sv.pos, sel_base, sv.idx_nsel_t, S0.qsa_part_b);
                        d1_batch::k_qsa_attn_merge_d1<gx::ActiveSpec><<<dim3(kLocQHeads, cT), kHeadDim, 0, st>>>(
                            S0.qsa_part_b, sv.qg, sv.attn_o, ao_sl);
                    }
                }
            }
        } else {
            for (int si = 0; si < n_sl; ++si) {
                const int s0 = sls[si].off;
                const int cT = sls[si].len;
                BatchSpace sv = burst_slice_view(B, S0, s0);
                gxi::BlockQ8_1* ao_sl = aoq8_all ? sv.attn_o_q8 : nullptr;
                if (!s50_fast::launch_qsa_attn_gqa8_s50<gx::ActiveSpec>(
                        P_L, cT, sv.qg, sv.pos, nullptr, nullptr, 0, S0.qsa_part_b, sv.attn_o, ao_sl, st)) {
                    dim3 sq(kLocQHeads, kQsaSplits);
                    const size_t smem = (size_t)cT * kQsaTileB * sizeof(float);
                    switch (cT) {
                        case 2: k_qsa_attn_split_b<2><<<sq, 256, smem, st>>>(P_L, sv.qg, sv.pos, S0.qsa_part_b); break;
                        case 3: k_qsa_attn_split_b<3><<<sq, 256, smem, st>>>(P_L, sv.qg, sv.pos, S0.qsa_part_b); break;
                        case 4: k_qsa_attn_split_b<4><<<sq, 256, smem, st>>>(P_L, sv.qg, sv.pos, S0.qsa_part_b); break;
                        case 5: k_qsa_attn_split_b<5><<<sq, 256, smem, st>>>(P_L, sv.qg, sv.pos, S0.qsa_part_b); break;
                        case 6: k_qsa_attn_split_b<6><<<sq, 256, smem, st>>>(P_L, sv.qg, sv.pos, S0.qsa_part_b); break;
                        case 7: k_qsa_attn_split_b<7><<<sq, 256, smem, st>>>(P_L, sv.qg, sv.pos, S0.qsa_part_b); break;
                        case 8: k_qsa_attn_split_b<8><<<sq, 256, smem, st>>>(P_L, sv.qg, sv.pos, S0.qsa_part_b); break;
                        case 9: if constexpr (kMaxT >= 9) { k_qsa_attn_split_b<9><<<sq, 256, smem, st>>>(P_L, sv.qg, sv.pos, S0.qsa_part_b); } break;
                        case 10: if constexpr (kMaxT >= 10) { k_qsa_attn_split_b<10><<<sq, 256, smem, st>>>(P_L, sv.qg, sv.pos, S0.qsa_part_b); } break;
                        case 11: if constexpr (kMaxT >= 11) { k_qsa_attn_split_b<11><<<sq, 256, smem, st>>>(P_L, sv.qg, sv.pos, S0.qsa_part_b); } break;
                        case 12: if constexpr (kMaxT >= 12) { k_qsa_attn_split_b<12><<<sq, 256, smem, st>>>(P_L, sv.qg, sv.pos, S0.qsa_part_b); } break;
                        case 13: if constexpr (kMaxT >= 13) { k_qsa_attn_split_b<13><<<sq, 256, smem, st>>>(P_L, sv.qg, sv.pos, S0.qsa_part_b); } break;
                        case 14: if constexpr (kMaxT >= 14) { k_qsa_attn_split_b<14><<<sq, 256, smem, st>>>(P_L, sv.qg, sv.pos, S0.qsa_part_b); } break;
                        case 15: if constexpr (kMaxT >= 15) { k_qsa_attn_split_b<15><<<sq, 256, smem, st>>>(P_L, sv.qg, sv.pos, S0.qsa_part_b); } break;
                        case 16: if constexpr (kMaxT >= 16) { k_qsa_attn_split_b<16><<<sq, 256, smem, st>>>(P_L, sv.qg, sv.pos, S0.qsa_part_b); } break;
                    }
                    k_qsa_attn_merge_b<<<dim3(kLocQHeads, cT), 256, 0, st>>>(S0.qsa_part_b, sv.qg, sv.attn_o, ao_sl);
                }
            }
        }
        GXH(hipGetLastError());
        meta.have_out_q8 = all_aoq8;
        if constexpr (gx::ActiveSpec::kTP == 1 && (kQsaOutKLoc == 2048 || kQsaOutKLoc == 4096)) {
            if (all_aoq8 && aoq8_all && (w6b_batch::w6b_mask() & 2) &&
                A.aout8.q && A.aout8.dm && A.aout8.dm16 == 10) {
                k_burst_gemv_q8_dm10<kQsaOutKLoc><<<grd(kEmbd, 8), 256, 0, st>>>(
                    A.aout8.q, A.aout8.dm, aoq8_all, B.block_out, kEmbd, kEmbd, T);
                meta.out_gemv_done = true;
                GXH(hipGetLastError());
            }
        }
        return meta;
    }

    // GDN fast path: 1-pass qkv/gate/conv/ab -> ONE SINGLE `k_gdn_ssm_split8_s50` -> 1-pass ssmout!
    const int gl = gx::ActiveSpec::recurrent_slot(L);
    float* qkv_L = B.qkv_t + (size_t)gl * (size_t)B.maxt * (size_t)kGdnQkvLoc;
    float* ab_L  = B.ab_t  + (size_t)gl * (size_t)B.maxt * (size_t)(2 * kLocVHeads);
    float* qkv_vram = B.rb_in_vram ? qkv_L : B.qkv;
    bool all_precomp_ab = true;
    bool all_conv_done = true;
    bool ab_saved = false;

    if constexpr (gx::ActiveSpec::kTP == 1 && gx::ActiveSpec::kEmbd == 2048) {
        if (!P_L.gdn_i8 && g_bgd_b && w4c_prod::w4c_bgdn_enabled() &&
            (s50_fast::s50_mask<gx::ActiveSpec>() & 16) && mq8_all &&
            A.qkv8.q && A.qkv8.dm && A.qkv8.dm16 == 10 &&
            A.agate8.q && A.agate8.dm && A.agate8.dm16 == 10) {
            const int blocks = ((kGdnQkvLoc + kGdnGateLoc) >> 3) + kLocVHeads;
            k_burst_gdn_qkv_gate_conv_ab_s50<gx::ActiveSpec><<<blocks, 256, 0, st>>>(
                P_L, mq8_all, mixed_site0, qkv_vram, B.y, B.z, B.block_out, ab_L, T);
            ab_saved = true;
        }
    }
    if (!ab_saved) {
        for (int si = 0; si < n_sl; ++si) {
            const int s0 = sls[si].off;
            const int cT = sls[si].len;
            BatchSpace sv = burst_slice_view(B, S0, s0);
            const float* m_sl = mixed_site0 + (size_t)s0 * (size_t)kEmbd;
            float* q_sl = qkv_vram + (size_t)s0 * (size_t)kGdnQkvLoc;
            const gxi::BlockQ8_1* mq8_sl = mq8_all ? (mq8_all + (size_t)s0 * (size_t)(kEmbd >> 5)) : nullptr;

            bool fused_s50 = false;
            if (!P_L.gdn_i8 && g_bgd_b && w4c_prod::w4c_bgdn_enabled()) {
                fused_s50 = s50_fast::launch_gdn_qkv_gate_conv_ab_s50<gx::ActiveSpec>(
                    P_L, cT, A, mq8_sl, m_sl, q_sl, sv.y, sv.z, sv.block_out, st);
            }
            if (!fused_s50) {
                if (!w6b_batch::launch_gdn_qkv_gate_q8_w6b<gx::ActiveSpec>(A, cT, mq8_sl, q_sl, sv.z, st)) {
                    if (!w6b_batch::launch_gemv_q8_w6b(A.qkv8, mq8_sl, q_sl, kGdnQkvLoc, kEmbd, cT, kGdnQkvLoc, st) &&
                        !tq8_b(A.qkv8, m_sl, q_sl, kGdnQkvLoc, kEmbd, cT, kEmbd, kGdnQkvLoc, st)) {
                        for (int lt = 0; lt < cT; ++lt)
                            tq8(A.qkv8, m_sl + (size_t)lt * kEmbd, q_sl + (size_t)lt * kGdnQkvLoc, kGdnQkvLoc, kEmbd, st, "attn_qkv");
                    }
                    if (!w6b_batch::launch_gemv_q8_w6b(A.agate8, mq8_sl, sv.z, kGdnGateLoc, kEmbd, cT, kGdnGateLoc, st) &&
                        !tq8_b(A.agate8, m_sl, sv.z, kGdnGateLoc, kEmbd, cT, kEmbd, kGdnGateLoc, st)) {
                        for (int lt = 0; lt < cT; ++lt)
                            tq8(A.agate8, m_sl + (size_t)lt * kEmbd, sv.z + (size_t)lt * kGdnGateLoc, kGdnGateLoc, kEmbd, st, "attn_gate");
                    }
                }
                if (!P_L.gdn_i8 && w4c_prod::w4c_bgdn_enabled() &&
                    s50_fast::launch_gdn_conv_ab_qfn_s505<gx::ActiveSpec>(P_L, cT, m_sl, q_sl, sv.y, sv.block_out, st)) {
                    // QFN fused conv + alpha/beta succeeded for this slice
                } else {
                    all_conv_done = false;
                    all_precomp_ab = false;
                }
            }
        }
    }
    if (!B.rb_in_vram) {
        const size_t n4 = ((size_t)T * (size_t)kGdnQkvLoc) >> 2;
        k_burst_copy_f4<<<grd((int)n4, 256), 256, 0, st>>>(qkv_L, qkv_vram, n4);
    }
    if (!ab_saved) {
        if (all_precomp_ab) {
            k_burst_pack_ab<gx::ActiveSpec><<<T, 64, 0, st>>>(B.block_out, ab_L);
        } else {
            k_burst_compute_ab<gx::ActiveSpec><<<kLocVHeads, 256, 0, st>>>(
                (const uint16_t*)A.alpha, (const uint16_t*)A.beta,
                (const float*)A.ssm_a, (const float*)A.dt, mixed_site0, ab_L, T);
        }
    }
    if (!all_conv_done) {
        k_gdn_conv_b<<<grd(kGdnQkvLoc, 64), 64, 0, st>>>(P_L, T, qkv_vram, B.y);
    }
    gxi::BlockQ8_1* soq8_all = ((w6b_batch::w6b_mask() & 2) && B.ssmo_q8) ? B.ssmo_q8 : nullptr;
    if (all_precomp_ab && w4c_prod::w4c_bgdn_enabled()) {
        s50_fast::k_gdn_ssm_split8_s50<gx::ActiveSpec><<<dim3(kLocVHeads, 8), 64, 0, st>>>(
            P_L, T, B.z, B.y, B.ssmo, B.block_out,
            lazy ? P_L.ssm_st : nullptr, lazy ? S0.ssm_tmp : P_L.ssm_st, soq8_all);
        meta.have_out_q8 = (soq8_all != nullptr);
    } else if (w4c_prod::w4c_bgdn_enabled()) {
        w4c_prod::launch_gdn_ssm_split_b<gx::ActiveSpec>(
            P_L, T, mixed_site0, B.z, B.y, B.ssmo, B.block_out,
            lazy ? P_L.ssm_st : nullptr, lazy ? S0.ssm_tmp : P_L.ssm_st, st, soq8_all);
        meta.have_out_q8 = (soq8_all != nullptr);
    } else {
        k_gdn_ssm_fused_b<<<kLocVHeads, 128, 0, st>>>(
            P_L, T, mixed_site0, B.z, B.y, B.ssmo, B.block_out,
            lazy ? P_L.ssm_st : nullptr, lazy ? S0.ssm_tmp : P_L.ssm_st);
        meta.have_out_q8 = false;
    }
    if constexpr (gx::ActiveSpec::kTP == 1 && (kGdnGateLoc == 2048 || kGdnGateLoc == 4096)) {
        if (meta.have_out_q8 && soq8_all && (w6b_batch::w6b_mask() & 2) &&
            A.ssmout8.q && A.ssmout8.dm && A.ssmout8.dm16 == 10) {
            k_burst_gemv_q8_dm10<kGdnGateLoc><<<grd(kEmbd, 8), 256, 0, st>>>(
                A.ssmout8.q, A.ssmout8.dm, soq8_all, B.block_out, kEmbd, kEmbd, T);
            meta.out_gemv_done = true;
        }
    }
    GXH(hipGetLastError());
    return meta;
}

static inline void burst_layer_phase0_ar_slice(
        const Args& P_L, const BurstSlice& sl, const BurstPhase0Meta& meta,
        const LayerAddr& A, hipStream_t st, const BurstCard& B, const BatchSpace& S0) {
    BatchSpace sv = burst_slice_view(B, S0, sl.off);
    const int cT = sl.len;
    if (meta.out_gemv_done) {
        if constexpr (gx::ActiveSpec::kTP == 1) {
            k_hc_write_b<<<dim3(grd(kD, 256), cT), 256, 0, st>>>(sv.R, sv.block_out, sv.inject);
        } else {
            Args P_ar = batch_args(P_L, sv, 0);
            tp2_ar_b(P_ar, cT, st, &sv);
            if (!bt_hcw_on()) tp2_hc_write_b(cT, sv, st);
        }
        return;
    }
    const I8Mat& mout = meta.is_qsa ? A.aout8 : A.ssmout8;
    const int64_t K_out = meta.is_qsa ? kQsaOutKLoc : kGdnGateLoc;
    const float* x_fp32 = meta.is_qsa ? sv.attn_o : sv.ssmo;
    const gxi::BlockQ8_1* x_q8 = meta.is_qsa ? sv.attn_o_q8 : sv.ssmo_q8;

    bool ar_done = false;
    if (meta.have_out_q8 &&
        w6b_batch::launch_out_ar_q8_w6b<gx::ActiveSpec>(P_L, mout, x_q8, sv, K_out, cT, st)) {
        ar_done = true;
    } else if (d1_batch::launch_out_ar_b<gx::ActiveSpec>(P_L, mout, x_fp32, sv, K_out, cT, K_out, st)) {
        ar_done = true;
    } else {
        if (!(meta.have_out_q8 && w6b_batch::launch_gemv_q8_w6b(mout, x_q8, sv.block_out, kEmbd, K_out, cT, kEmbd, st)) &&
            !tq8_b(mout, x_fp32, sv.block_out, kEmbd, K_out, cT, K_out, kEmbd, st)) {
            for (int lt = 0; lt < cT; ++lt)
                tq8(mout, x_fp32 + (size_t)lt * K_out, sv.block_out + (size_t)lt * kEmbd, kEmbd, K_out, st, "out");
        }
    }
    if (!ar_done) {
        Args P_ar = batch_args(P_L, sv, 0);
        tp2_ar_b(P_ar, cT, st, &sv);
        if (!bt_hcw_on()) tp2_hc_write_b(cT, sv, st);
    }
}

struct BurstPhase1Meta {
    bool cpu_moe_on = false;
    bool have_mq8 = false;
    bool allow_sh_rtr = false;
    bool shd_fold_done = false;
    int  sh_mode = 0;
};

static inline BurstPhase1Meta burst_layer_phase1_pre_ar(
        const Args& P_L, int T, const BurstSlice* sls, int n_sl,
        const LayerAddr& A, int L, hipStream_t st,
        const BurstCard& B, const BatchSpace& S0) {
    BurstPhase1Meta meta{};
    const bool cpu_moe_on = cpu_moe_layer_on(P_L, A, L);
    meta.cpu_moe_on = cpu_moe_on;

    // 1. Site-1 HC read (+ BlockQ8_1 quant): 1-pass Q8_0 across ALL T tokens (fallback: slices)
    bool all_mq8 = true;
    if (!launch_burst_hc_read_q8(P_L, B, A, 1, T, st, &all_mq8)) {
        all_mq8 = true;
        for (int si = 0; si < n_sl; ++si) {
            const int s0 = sls[si].off;
            const int cT = sls[si].len;
            BatchSpace sv = burst_slice_view(B, S0, s0);
            Args Pt[kMaxT];
            for (int t = 0; t < cT; ++t) Pt[t] = batch_args(P_L, sv, t);
            bool hq = false;
            tp2_hc_read_b(Pt, cT, A, 1, st, sv, nullptr, false, &hq);
            if (!hq && (w6b_batch::w6b_mask() & 6) && sv.mixed_q8) {
                w6b_batch::k_quant_q8_b<<<dim3(kEmbd >> 5, cT), 32, 0, st>>>(sv.mixed, sv.mixed_q8, kEmbd, kEmbd);
                hq = true;
            }
            if (!hq) all_mq8 = false;
        }
    }
    const gxi::BlockQ8_1* mq8_all = all_mq8 ? B.mixed_q8 : nullptr;
    meta.have_mq8 = all_mq8;

    // 2. Router + Shared-Expert Gate/Up across ALL T tokens (TP=1 35B 1-pass; TP=2 keeps fused shd+AR!)
    bool fast_rtr_shgu = false;
    if constexpr (gx::ActiveSpec::kTP == 1 && gx::ActiveSpec::kEmbd == 2048 && gx::ActiveSpec::kFfn == 512) {
        if (mq8_all && (w6b_batch::w6b_mask() & 2) && !s50_fast::s50_shard_sh_on<gx::ActiveSpec>() &&
            w4j_batch::accept_moe_mode() == 0 && !std::getenv("GX_NOFUSESHEXP") &&
            A.router8.q && A.router8.dm && (A.router8.dm16 == 0 || A.router8.dm16 == 10) &&
            A.shg8.q && A.shg8.dm && A.shg8.dm16 == 10 &&
            A.shu8.q && A.shu8.dm && A.shu8.dm16 == 10) {
            const int blks = (kExperts + kFfn) >> 3;
            if (A.router8.dm16 == 10) {
                k_burst_rtr_shgu_s50<gx::ActiveSpec, 10><<<blks, 256, 0, st>>>(
                    A.router8, A.shg8, A.shu8, mq8_all, B.rlogits, B.sh_h, T);
            } else {
                k_burst_rtr_shgu_s50<gx::ActiveSpec, 0><<<blks, 256, 0, st>>>(
                    A.router8, A.shg8, A.shu8, mq8_all, B.rlogits, B.sh_h, T);
            }
            k_router_tail_b<<<T, 256, 0, st>>>(T, B.mixed, B.rlogits, B.shg, B.ids, B.rw,
                                               B.local_e, B.lw, B.nl, (const uint16_t*)A.sh_inp,
                                               P_L.rank, (gx::s1_mask() & 4) ? 1 : 0, A.ex_map);
            fast_rtr_shgu = true;
            meta.sh_mode = 1;
        }
    }
    if (!fast_rtr_shgu) {
        const bool can_defer_fold = (gx::s5_mask() & 1) &&
            (!cpu_moe_on || gx::ActiveSpec::kTP == 1 ||
             w6b_batch::comb_ar_2d_s50_can_cold<gx::ActiveSpec>(A.shd8, kFfn, sls[0].len)) &&
            d1_batch::d1_fused_ar_allowed<gx::ActiveSpec>() && !std::getenv("GX_NOFUSESHEXP") &&
            A.shd8.q && A.shd8.dm && A.shd8.dm16 != 12 && (kFfn & 63) == 0 &&
            A.shg8.q && A.shu8.q && A.shg8.dm16 != 12 && A.shu8.dm16 != 12;
        const bool allow_sh_rtr = can_defer_fold && A.ex_gb &&
            s50_fast::moe_2d_s50_ok<gx::ActiveSpec>((int)A.ex_gt, (int)A.ex_ut, (int)A.ex_dt);
        meta.allow_sh_rtr = allow_sh_rtr;

        int sh_mode_all = -1;
        for (int si = 0; si < n_sl; ++si) {
            const int s0 = sls[si].off;
            const int cT = sls[si].len;
            BatchSpace sv = burst_slice_view(B, S0, s0);
            const gxi::BlockQ8_1* mq8_sl = mq8_all ? (mq8_all + (size_t)s0 * (size_t)(kEmbd >> 5)) : nullptr;
            int sh_mode = 0;
            if (A.router8.q && w4j_batch::accept_moe_mode() == 0 &&
                w6b_batch::launch_router_fused_w6b<gx::ActiveSpec>(P_L, cT, A, sv, mq8_sl, st, allow_sh_rtr, &sh_mode)) {
                if (sh_mode_all < 0) sh_mode_all = sh_mode;
                else if (sh_mode_all != sh_mode) sh_mode_all = 0;
            } else {
                sh_mode_all = 0;
                if (A.router8.q) {
                    if (!w6b_batch::launch_gemv_q8_w6b(A.router8, mq8_sl, sv.rlogits, kExperts, kEmbd, cT, kExperts, st) &&
                        !tq8_b(A.router8, sv.mixed, sv.rlogits, kExperts, kEmbd, cT, kEmbd, kExperts, st)) {
                        for (int lt = 0; lt < cT; ++lt)
                            gxi::gemv_i8soa(A.router8.q, A.router8.dm16, 1, sv.mixed + (size_t)lt * kEmbd,
                                            sv.rlogits + (size_t)lt * kExperts, kExperts, kEmbd, 0, st);
                    }
                    k_router_tail_b<<<cT, 256, 0, st>>>(cT, sv.mixed, sv.rlogits, sv.shg, sv.ids, sv.rw,
                                                        sv.local_e, sv.lw, sv.nl, (const uint16_t*)A.sh_inp,
                                                        P_L.rank, (gx::s1_mask() & 4) ? 1 : 0, A.ex_map);
                } else {
                    for (int lt = 0; lt < cT; ++lt) {
                        Args Pt_l = batch_args(P_L, sv, lt);
                        k_router_fused<<<grd(kExperts, 8), 256, 0, st>>>(Pt_l);
                    }
                }
            }
        }
        meta.sh_mode = (sh_mode_all > 0) ? sh_mode_all : 0;
    }

    // 3. Build single-pass CSR plan across ALL T tokens (excluding cold experts when cpu_moe_on)
    k_burst_moe_plan<gx::ActiveSpec><<<1, 256, 0, st>>>(
        T, B.local_e, B.nl, A.ex_loc, A.ex_hits, A.ex_miss, cpu_moe_on ? 1 : 0,
        B.csr_nhot, B.csr_li, B.csr_off, B.csr_cnt, B.csr_tok, B.csr_slot);

    // 4. Overlap Slice 0 cold experts on 7800X3D/CUDA behind the big GPU hot-expert CSR pass!
    if (cpu_moe_on) {
        BatchSpace sv0 = burst_slice_view(B, S0, sls[0].off);
        const int cT0 = sls[0].len;
        k_burst_cold_uniq_slice<gx::ActiveSpec><<<1, 32, 0, st>>>(
            sv0.local_e, sv0.nl, cT0, S0.uniq_li, S0.uslot, S0.umask, S0.ucount);
        gx::cpumoe::k_cpu_moe_dispatch_b<<<1, 256, 0, st>>>(
            P_L.cpu_moe, cT0, sv0.mixed, sv0.lw, S0.uniq_li, S0.umask, S0.uslot, S0.ucount,
            A.ex_loc, A.ex_hits, A.ex_miss, L, 0);
    }

    // 5. Zero-reload GPU Hot-Expert CSR MoE (ONE GU launch + ONE Down launch across ALL T tokens!)
    launch_burst_moe_gpu(P_L, A, B, st);

    // 6. Single-pass 35B TP=1 Shared-Expert Down + Routed Fold across ALL T tokens (TP=2 keeps fused comb+AR!)
    if constexpr (gx::ActiveSpec::kTP == 1 && gx::ActiveSpec::kEmbd == 2048 && gx::ActiveSpec::kFfn == 512) {
        if (fast_rtr_shgu && B.sh_q8 && A.shd8.q && A.shd8.dm && A.shd8.dm16 == 10 &&
            (!cpu_moe_on || gx::ActiveSpec::kTP == 1)) {
            w6b_batch::k_quant_q8_b<<<dim3(kFfn >> 5, T), 32, 0, st>>>(B.sh_h, B.sh_q8, kFfn, kFfn);
            k_burst_shd_fold_dm10<gx::ActiveSpec><<<kEmbd >> 3, 128, 0, st>>>(
                A.shd8.q, A.shd8.dm, B.sh_q8, B.down_part, B.lw, B.nl, B.shg, B.routed, B.block_out, T);
            if constexpr (gx::ActiveSpec::kTP == 1) {
                k_hc_write_b<<<dim3(grd(kD, 256), T), 256, 0, st>>>(B.R, B.block_out, B.inject);
            }
            meta.shd_fold_done = true;
            GXH(hipGetLastError());
        }
    }
    return meta;
}

static inline void burst_layer_phase1_ar_slice(
        const Args& P_L, int si, const BurstSlice& sl, const BurstPhase1Meta& meta,
        const LayerAddr& A, int L, hipStream_t st,
        const BurstCard& B, const BatchSpace& S0) {
    BatchSpace sv = burst_slice_view(B, S0, sl.off);
    const int cT = sl.len;
    if (meta.shd_fold_done) {
        if (meta.cpu_moe_on) {
            if (si > 0) {
                k_burst_cold_uniq_slice<gx::ActiveSpec><<<1, 32, 0, st>>>(
                    sv.local_e, sv.nl, cT, S0.uniq_li, S0.uslot, S0.umask, S0.ucount);
                gx::cpumoe::k_cpu_moe_dispatch_b<<<1, 256, 0, st>>>(
                    P_L.cpu_moe, cT, sv.mixed, sv.lw, S0.uniq_li, S0.umask, S0.uslot, S0.ucount,
                    A.ex_loc, A.ex_hits, A.ex_miss, L, 0);
            }
            gx::cpumoe::k_cpu_moe_wait_add_b<<<1, 256, 0, st>>>(
                P_L.cpu_moe, cT, sv.routed, sv.block_out, P_L.errflag, sv.R, sv.inject, 1);
            GXH(hipGetLastError());
            return;
        }
        if constexpr (gx::ActiveSpec::kTP > 1) {
            Args P_ar = batch_args(P_L, sv, 0);
            tp2_ar_b(P_ar, cT, st, &sv);
            if (!bt_hcw_on()) tp2_hc_write_b(cT, sv, st);
        }
        return;
    }
    const gxi::BlockQ8_1* mq8_sl =
        (meta.have_mq8 && B.mixed_q8) ? (B.mixed_q8 + (size_t)sl.off * (size_t)(kEmbd >> 5)) : nullptr;

    // For si > 0 with cpu_moe_on, dispatch this slice's cold experts now (overlapped behind shexp SwiGLU!)
    if (meta.cpu_moe_on && si > 0) {
        k_burst_cold_uniq_slice<gx::ActiveSpec><<<1, 32, 0, st>>>(
            sv.local_e, sv.nl, cT, S0.uniq_li, S0.uslot, S0.umask, S0.ucount);
        gx::cpumoe::k_cpu_moe_dispatch_b<<<1, 256, 0, st>>>(
            P_L.cpu_moe, cT, sv.mixed, sv.lw, S0.uniq_li, S0.umask, S0.uslot, S0.ucount,
            A.ex_loc, A.ex_hits, A.ex_miss, L, 0);
    }

    bool have_h = (meta.sh_mode > 0);
    if (!have_h)
        have_h = w6b_batch::launch_swiglu_q8_w6b(A.shg8, A.shu8, mq8_sl, sv.sh_h, kFfn, kEmbd, cT, kFfn, st);
    if (!have_h)
        have_h = tq8_swiglu_bt(A.shg8, A.shu8, sv.mixed, sv.sh_h, kFfn, kEmbd, cT, kEmbd, kFfn, st);
    if (!have_h &&
        (w6b_batch::launch_gemv_q8_w6b(A.shg8, mq8_sl, sv.sh_h, kFfn, kEmbd, cT, kFfn, st) ||
         tq8_b(A.shg8, sv.mixed, sv.sh_h, kFfn, kEmbd, cT, kEmbd, kFfn, st)) &&
        (w6b_batch::launch_gemv_q8_w6b(A.shu8, mq8_sl, sv.hbuf, kFfn, kEmbd, cT, kFfn, st) ||
         tq8_b(A.shu8, sv.mixed, sv.hbuf, kFfn, kEmbd, cT, kEmbd, kFfn, st))) {
        k_sh_mul_b<<<dim3(grd(kFfn, 256), cT), 256, 0, st>>>(sv.sh_h, sv.hbuf, cT);
        have_h = true;
    }

    const bool s50_can_cold = meta.cpu_moe_on &&
        w6b_batch::comb_ar_2d_s50_can_cold<gx::ActiveSpec>(A.shd8, kFfn, cT);
    const gxi::BlockQ8_1* sh_q8_in = (meta.sh_mode >= 2) ? (const gxi::BlockQ8_1*)sv.sh_out : nullptr;
    bool sh_done = false;
    bool ar1_done = false;
    bool cold_consumed = false;

    if (have_h) {
        if (s50_can_cold) {
            gx::cpumoe::k_cpu_moe_wait_only<<<1, 32, 0, st>>>(P_L.cpu_moe, P_L.errflag);
            GXH(hipGetLastError());
            if (w6b_batch::launch_comb_ar_2d_w6b<gx::ActiveSpec>(
                    P_L, A.shd8, sv.sh_h, sv, kFfn, cT, kFfn, st, sh_q8_in, true,
                    P_L.cpu_moe.ring->cold_out[0], P_L.cpu_moe.pending_ep)) {
                sh_done = true;
                ar1_done = true;
                cold_consumed = true;
            }
        } else if ((!meta.cpu_moe_on || gx::ActiveSpec::kTP == 1) &&
                   w6b_batch::launch_comb_ar_2d_w6b<gx::ActiveSpec>(
                       P_L, A.shd8, sv.sh_h, sv, kFfn, cT, kFfn, st, sh_q8_in, true)) {
            sh_done = true;
            ar1_done = true;
        }
    }

    if (!sh_done) {
        switch (cT) {
            case 2: w6b_batch::k_moe_down_fold_w6b<gx::ActiveSpec, 2><<<grd(kEmbd, 256), 256, 0, st>>>(sv.down_part, sv.lw, sv.nl, sv.routed); break;
            case 3: w6b_batch::k_moe_down_fold_w6b<gx::ActiveSpec, 3><<<grd(kEmbd, 256), 256, 0, st>>>(sv.down_part, sv.lw, sv.nl, sv.routed); break;
            case 4: w6b_batch::k_moe_down_fold_w6b<gx::ActiveSpec, 4><<<grd(kEmbd, 256), 256, 0, st>>>(sv.down_part, sv.lw, sv.nl, sv.routed); break;
            case 5: w6b_batch::k_moe_down_fold_w6b<gx::ActiveSpec, 5><<<grd(kEmbd, 256), 256, 0, st>>>(sv.down_part, sv.lw, sv.nl, sv.routed); break;
            case 6: w6b_batch::k_moe_down_fold_w6b<gx::ActiveSpec, 6><<<grd(kEmbd, 256), 256, 0, st>>>(sv.down_part, sv.lw, sv.nl, sv.routed); break;
            case 7: w6b_batch::k_moe_down_fold_w6b<gx::ActiveSpec, 7><<<grd(kEmbd, 256), 256, 0, st>>>(sv.down_part, sv.lw, sv.nl, sv.routed); break;
            case 8: w6b_batch::k_moe_down_fold_w6b<gx::ActiveSpec, 8><<<grd(kEmbd, 256), 256, 0, st>>>(sv.down_part, sv.lw, sv.nl, sv.routed); break;
            case 9: if constexpr (kMaxT >= 9) { w6b_batch::k_moe_down_fold_w6b<gx::ActiveSpec, 9><<<grd(kEmbd, 256), 256, 0, st>>>(sv.down_part, sv.lw, sv.nl, sv.routed); } break;
            case 10: if constexpr (kMaxT >= 10) { w6b_batch::k_moe_down_fold_w6b<gx::ActiveSpec, 10><<<grd(kEmbd, 256), 256, 0, st>>>(sv.down_part, sv.lw, sv.nl, sv.routed); } break;
            case 11: if constexpr (kMaxT >= 11) { w6b_batch::k_moe_down_fold_w6b<gx::ActiveSpec, 11><<<grd(kEmbd, 256), 256, 0, st>>>(sv.down_part, sv.lw, sv.nl, sv.routed); } break;
            case 12: if constexpr (kMaxT >= 12) { w6b_batch::k_moe_down_fold_w6b<gx::ActiveSpec, 12><<<grd(kEmbd, 256), 256, 0, st>>>(sv.down_part, sv.lw, sv.nl, sv.routed); } break;
            case 13: if constexpr (kMaxT >= 13) { w6b_batch::k_moe_down_fold_w6b<gx::ActiveSpec, 13><<<grd(kEmbd, 256), 256, 0, st>>>(sv.down_part, sv.lw, sv.nl, sv.routed); } break;
            case 14: if constexpr (kMaxT >= 14) { w6b_batch::k_moe_down_fold_w6b<gx::ActiveSpec, 14><<<grd(kEmbd, 256), 256, 0, st>>>(sv.down_part, sv.lw, sv.nl, sv.routed); } break;
            case 15: if constexpr (kMaxT >= 15) { w6b_batch::k_moe_down_fold_w6b<gx::ActiveSpec, 15><<<grd(kEmbd, 256), 256, 0, st>>>(sv.down_part, sv.lw, sv.nl, sv.routed); } break;
            case 16: if constexpr (kMaxT >= 16) { w6b_batch::k_moe_down_fold_w6b<gx::ActiveSpec, 16><<<grd(kEmbd, 256), 256, 0, st>>>(sv.down_part, sv.lw, sv.nl, sv.routed); } break;
        }
        if (have_h) {
            if (!tq8_comb_bt(A.shd8, sv.sh_h, sv.block_out, sv.routed, sv.shg, kEmbd, kFfn, cT, kFfn, kEmbd, st)) {
                (void)tq8_b(A.shd8, sv.sh_h, sv.sh_out, kEmbd, kFfn, cT, kFfn, kEmbd, st);
                k_moe_combine_b<<<dim3(grd(kEmbd, 256), cT), 256, 0, st>>>(sv.block_out, sv.routed, sv.sh_out, sv.shg, cT);
            }
        } else {
            for (int lt = 0; lt < cT; ++lt) {
                Args Pt_l = batch_args(P_L, sv, lt);
                if (!tq8_swiglu(A.shg8, A.shu8, Pt_l.mixed, Pt_l.sh_h, kFfn, kEmbd, st)) {
                    if (!tq8(A.shg8, Pt_l.mixed, Pt_l.sh_h, kFfn, kEmbd, st, "sh_gate"))
                        tq(A.t_shg, A.sh_gate, Pt_l.mixed, Pt_l.sh_h, kFfn, kEmbd, st, "sh_gate");
                    if (!tq8(A.shu8, Pt_l.mixed, Pt_l.hbuf, kFfn, kEmbd, st, "sh_up"))
                        tq(A.t_shu, A.sh_up, Pt_l.mixed, Pt_l.hbuf, kFfn, kEmbd, st, "sh_up");
                    k_sh_mul<<<grd(kFfn, 256), 256, 0, st>>>(Pt_l);
                }
                if (!tq8_comb(A.shd8, Pt_l.sh_h, Pt_l.block_out, Pt_l.routed, Pt_l.sh_gate, kEmbd, kFfn, st)) {
                    if (!tq8(A.shd8, Pt_l.sh_h, Pt_l.sh_out, kEmbd, kFfn, st, "sh_down"))
                        tq(A.t_shd, A.sh_down, Pt_l.sh_h, Pt_l.sh_out, kEmbd, kFfn, st, "sh_down");
                    k_moe_combine<<<grd(kEmbd, 256), 256, 0, st>>>(Pt_l);
                }
            }
        }
    }

    if (meta.cpu_moe_on && !cold_consumed) {
        if constexpr (gx::ActiveSpec::kTP == 1) {
            if (ar1_done) {
                gx::cpumoe::k_cpu_moe_wait_add_b<<<1, 256, 0, st>>>(
                    P_L.cpu_moe, cT, sv.routed, sv.block_out, P_L.errflag, sv.R, sv.inject, 1);
            } else {
                gx::cpumoe::k_cpu_moe_wait_add_b<<<1, 256, 0, st>>>(
                    P_L.cpu_moe, cT, sv.routed, sv.block_out, P_L.errflag);
            }
        } else {
            gx::cpumoe::k_cpu_moe_wait_add_b<<<1, 256, 0, st>>>(
                P_L.cpu_moe, cT, sv.routed, sv.block_out, P_L.errflag);
        }
        GXH(hipGetLastError());
    }

    if (!ar1_done) {
        Args P_ar = batch_args(P_L, sv, 0);
        tp2_ar_b(P_ar, cT, st, &sv);
        if (!bt_hcw_on()) tp2_hc_write_b(cT, sv, st);
    }
}

// Single-launch per-state rollback for arbitrary accepted length 1 <= a <= B.maxt
// directly invoking `d3_rb` kernels (which already accept runtime `a` and `maxt`!).
static inline bool burst_v04_wmma_layer_supported(const LayerAddr& A, const Args& P0, int L) {
    if (!gx::v04::w2::v04_w2_enabled() || P0.hc_quant != 8) return false;
    if (!A.hc_norm[0] || !A.hc_inj[0] || !A.hc_down[0] || !A.hc_up[0]) return false;
    if (!A.hc_norm[1] || !A.hc_inj[1] || !A.hc_down[1] || !A.hc_up[1]) return false;
    auto mat_ok = [](const I8Mat& m, int64_t K) {
        if (!m.q || !gx::v04::w2::v04_dm16_supported(m.dm16, K)) return false;
        if (m.dm16 != 3 && m.dm16 != 7 && !m.dm) return false;
        return true;
    };
    const bool is_qsa = (gx::ActiveSpec::global_kv_slot(L) >= 0);
    if (is_qsa) {
        if (!mat_ok(A.k8, kEmbd) || !mat_ok(A.v8, kEmbd) || !mat_ok(A.qg8, kEmbd) ||
            !mat_ok(A.aout8, kQsaOutKLoc)) return false;
        if (A.k8.dm16 != A.v8.dm16) return false;
        if (A.idx_on && P0.idx_pool != nullptr && (!mat_ok(A.idxq8, kEmbd) || !mat_ok(A.idxk8, kEmbd)))
            return false;
    } else {
        if (!mat_ok(A.qkv8, kEmbd) || !mat_ok(A.agate8, kEmbd) || !mat_ok(A.ssmout8, kGdnGateLoc))
            return false;
    }
    if (!mat_ok(A.router8, kEmbd) || !mat_ok(A.shg8, kEmbd) || !mat_ok(A.shu8, kEmbd) ||
        !mat_ok(A.shd8, kFfn) || A.shg8.dm16 != A.shu8.dm16) return false;
    const int eff_gt = (A.ex_gb == 0) ? gx::v04::w3::kV04WtQ2SoA : (int)A.ex_gt;
    const int eff_ut = (A.ex_gb == 0) ? gx::v04::w3::kV04WtQ2SoA : (int)A.ex_ut;
    const int eff_dt = (A.ex_gb == 0) ? gx::v04::w3::kV04WtQ2SoA : (int)A.ex_dt;
    if (eff_gt != eff_ut) return false;
    if (gx::v04::w3::v04_w3_enabled()) {
        return gx::v04::w3::v04_wt_f16_supported(eff_gt) && gx::v04::w3::v04_wt_f16_supported(eff_dt);
    }
    return burst_layer_supported(A);
}

// Unified single-pass v0.4.0 Stage W4 Phase-0 pre-AR (ZERO make_burst_slices() loops!).
template <typename Spec = gx::ActiveSpec>
static inline void burst_v04_wmma_phase0_pre_ar(
        const Args& P_L, int T, const LayerAddr& A, int L, hipStream_t st,
        const BurstCard& B, const BatchSpace& S0, bool lazy, int32_t mrope_delta) {
    if constexpr (Spec::kFamily == gx::ModelFamily::kNemoChonk95B ||
                  Spec::kFamily == gx::ModelFamily::kDeepSeekV41Flash) {
        (void)P_L; (void)T; (void)A; (void)L; (void)st; (void)B; (void)S0;
        (void)lazy; (void)mrope_delta;
        return;
    } else {
    const bool is_qsa = (gx::ActiveSpec::global_kv_slot(L) >= 0);

    if (P_L.rank == 0 && B.df2_tap != nullptr && !P_L.df2_tap_block_input) {
        for (int ti = 0; ti < P_L.df2_n_taps; ++ti) {
            if (L == P_L.df2_tap_entry[ti]) {
                k_df2_tap_hc_mean_b<<<dim3(grd(kEmbd >> 2, 256), (unsigned)T), 256, 0, st>>>(
                    B.R, B.df2_tap, P_L.df2_n_taps, ti);
                break;
            }
        }
    }

    if (L == gx::ActiveSpec::kPleLayer) {
        for (int off = 0; off < T; off += kMaxT) {
            const int cT = (T - off < kMaxT) ? (T - off) : kMaxT;
            BatchSpace sv = burst_slice_view(B, S0, off);
            if (!d1_batch::launch_ple_b<gx::ActiveSpec>(P_L, cT, sv, st)) {
                Args Pt[kMaxT];
                for (int t = 0; t < cT; ++t) {
                    Pt[t] = batch_args(P_L, sv, t);
                    tp2_ple(Pt[t], st);
                    GXH(hipMemcpyAsync(sv.xn_t + (int64_t)t * kD, Pt[t].xn,
                                       (size_t)kD * sizeof(float), hipMemcpyDeviceToDevice, st));
                }
            }
        }
    }

    // 1. Single-pass Site-0 WMMA HC Read + BlockQ8_1 quant across ALL T tokens.
    // On TP=2, burst_card_alloc skips B.hc_xn/B.rs_t to keep idle/legacy burst VRAM minimal;
    // B.down_part ([T][kTopK][kEmbd]) is completely dead during Phase 0 and holds >= 8x the
    // required HC scratch (`T * (8 * (kLR + kHc) + kHc)` floats) with 0 B extra VRAM!
    static_assert((size_t)kTopK * (size_t)kEmbd >= (size_t)(8 * (kLR + kHc) + kHc),
                  "B.down_part must hold v04 HC Read scratch + rs_t");
    float* hc_scr = B.hc_xn ? B.hc_xn : B.down_part;
    float* hc_rs  = B.rs_t  ? B.rs_t  : (B.down_part + (size_t)T * (size_t)(8 * (kLR + kHc)));
    (void)gx::v04::w2::launch_v04_hc_read_wmma<gx::ActiveSpec>(
        B.R, A, 0, T, hc_scr, B.mixed, B.mixed_q8, B.inject, hc_rs, st);

    if (P_L.rank == 0 && B.df2_tap != nullptr && P_L.df2_tap_block_input) {
        for (int ti = 0; ti < P_L.df2_n_taps; ++ti) {
            if (L == P_L.df2_tap_entry[ti]) {
                k_df2_tap_copy_b<<<dim3(grd(kEmbd >> 2, 256), (unsigned)T), 256, 0, st>>>(
                    B.mixed, B.df2_tap, P_L.df2_n_taps, ti);
                break;
            }
        }
    }

    if (is_qsa) {
        const int qkv_rc = gx::v04::w2::launch_v04_qsa_qkv_wmma<gx::ActiveSpec>(
            A, T, B.mixed_q8, B.mixed, B.qg, B.kv, st);
        if (qkv_rc == 1) {
            (void)gx::v04::w2::launch_v04_i8mat_wmma(
                A.qg8, B.mixed_q8, B.mixed, B.qg, kQsaQLoc, kEmbd, kQsaQLoc, T, st);
        }
        gx::v04::w4::V04KvWriteDesc kv{};
        kv.q_norm          = (const float*)A.q_norm;
        kv.k_norm          = (const float*)A.k_norm;
        kv.kc              = P_L.kc;
        kv.vc              = P_L.vc;
        kv.k8              = P_L.k8;
        kv.v8              = P_L.v8;
        kv.ks              = P_L.ks;
        kv.vs              = P_L.vs;
        kv.k8h             = P_L.k8h;
        kv.v8h             = P_L.v8h;
        kv.ksh             = P_L.ksh;
        kv.vsh             = P_L.vsh;
        kv.kv_page_slot    = P_L.kv_page_slot;
        kv.kv_i8           = P_L.kv_i8;
        kv.kv_res          = P_L.kv_res;
        kv.max_pos_fp16    = kMaxPos;
        kv.rank            = P_L.rank;
        kv.mrope_delta     = mrope_delta;
        kv.mrope_delta_dev = nullptr;
        gx::v04::w4::launch_v04_burst_qsa_prep_mrope<gx::ActiveSpec>(kv, B.qg, B.kv, B.pos, T, st);

        const bool dc_on = dc_box::active_for_qsa(P_L, A);
        if (dc_on) {
            int* dc_sel_t  = dc_box::sel_ptr(P_L.rank);
            int* dc_nsel_t = dc_box::nsel_ptr(P_L.rank);
            for (int off = 0; off < T; off += kMaxT) {
                const int cT = (T - off < kMaxT) ? (T - off) : kMaxT;
                dc_box::launch_update_batch<gx::ActiveSpec>(P_L, P_L.qsa_layer, B.pos + off, cT, st);
                dc_box::launch_select_batch<gx::ActiveSpec>(
                    P_L, P_L.qsa_layer, B.qg + (size_t)off * (size_t)kQsaQLoc, B.pos + off, cT,
                    dc_sel_t, dc_nsel_t, dc_box::kSelStride, st);
                (void)gx::v04::w2::launch_v04_qsa_wmma<gx::ActiveSpec>(
                    P_L, cT, B.qg + (size_t)off * (size_t)kQsaQLoc, B.pos + off,
                    dc_sel_t, dc_nsel_t, dc_box::kSelStride, S0.qsa_part_b,
                    B.attn_o + (size_t)off * (size_t)kQsaOutKLoc,
                    B.attn_o_q8 + (size_t)off * (size_t)(kQsaOutKLoc >> 5), st);
            }
        } else if (A.idx_on && P_L.idx_pool != nullptr) {
            constexpr int qdim = gx::ActiveSpec::kIdxHeads * gx::ActiveSpec::kIdxDim;
            constexpr int kdim = gx::ActiveSpec::kIdxDim;
            const int isl = gx::ActiveSpec::global_kv_slot(L);
            float* idx_ktmp_L = B.idx_ktmp_t + (size_t)isl * (size_t)B.maxt * (size_t)kdim;
            float* ktmp_vram  = B.rb_in_vram ? idx_ktmp_L : B.idx_ktmp_cur;
            (void)gx::v04::w2::launch_v04_i8mat_wmma(
                A.idxq8, B.mixed_q8, B.mixed, B.idx_q_t, qdim, kEmbd, qdim, T, st);
            (void)gx::v04::w2::launch_v04_i8mat_wmma(
                A.idxk8, B.mixed_q8, B.mixed, ktmp_vram, kdim, kEmbd, kdim, T, st);
            if (!B.rb_in_vram) {
                const size_t n4 = ((size_t)T * (size_t)kdim) >> 2;
                k_burst_copy_f4<<<grd((int)n4, 256), 256, 0, st>>>(idx_ktmp_L, ktmp_vram, n4);
            }
            d1_batch::k_idx_q_b<gx::ActiveSpec><<<dim3(gx::ActiveSpec::kIdxHeads, T), kdim, 0, st>>>(
                B.idx_q_t, (const float*)A.idx_qn, B.pos);
            d1_batch::k_idx_k_append_b<gx::ActiveSpec><<<1, kdim, 0, st>>>(
                T, ktmp_vram, (const float*)A.idx_kn, P_L.idx_pool, P_L.idx_dead, P_L.idx_tail, B.pos);
            const int nbmax = P_L.idx_blocks > 0 ? P_L.idx_blocks : 1;
            const int sblk  = ((nbmax + 31) / 32 < 768) ? ((nbmax + 31) / 32) : 768;
            const int g_sc  = sblk > 0 ? sblk : 1;
            for (int off = 0; off < T; off += kMaxT) {
                const int cT = (T - off < kMaxT) ? (T - off) : kMaxT;
                int* sel_sl  = (int*)B.idx_sel_t + (size_t)off * 2056u;
                int* nsel_sl = B.idx_nsel_t + off;
                const float* iq_sl = B.idx_q_t + (size_t)off * (size_t)qdim;
                if (cT == 1) {
                    k_idx_score_fast<<<g_sc, 128, 0, st>>>(
                        P_L.idx_pool, P_L.idx_dead, iq_sl, nbmax, B.pos + off, S0.aux_isc);
                } else {
#define GX_V04_IDXSC(N)                                                                             \
    case N:                                                                                         \
        if constexpr (kMaxT >= (N)) {                                                               \
            d1_batch::k_idx_score_fast_b<gx::ActiveSpec, N><<<g_sc, 128, 0, st>>>(                  \
                P_L.idx_pool, P_L.idx_dead, iq_sl, nbmax, B.pos + off, S0.aux_isc);                 \
        }                                                                                           \
        break
                    switch (cT) {
                        GX_V04_IDXSC(2);  GX_V04_IDXSC(3);  GX_V04_IDXSC(4);  GX_V04_IDXSC(5);
                        GX_V04_IDXSC(6);  GX_V04_IDXSC(7);  GX_V04_IDXSC(8);  GX_V04_IDXSC(9);
                        GX_V04_IDXSC(10); GX_V04_IDXSC(11); GX_V04_IDXSC(12); GX_V04_IDXSC(13);
                        GX_V04_IDXSC(14); GX_V04_IDXSC(15); GX_V04_IDXSC(16);
                    }
#undef GX_V04_IDXSC
                }
                if (!w6c_idx::launch_idx_select_1blk<gx::ActiveSpec>(
                        S0.aux_isc, nbmax, gx::ActiveSpec::kIdxWidth, B.pos + off,
                        sel_sl, nsel_sl, cT, 2056, st)) {
                    for (int lt = 0; lt < cT; ++lt) {
                        w4f_prod::launch_idx_select_cd<gx::ActiveSpec>(
                            S0.aux_isc + (size_t)lt * nbmax, nbmax, gx::ActiveSpec::kIdxWidth,
                            B.pos + off + lt, sel_sl + (size_t)lt * 2056, nsel_sl + lt,
                            P_L.errflag, st);
                    }
                }
                (void)gx::v04::w2::launch_v04_qsa_wmma<gx::ActiveSpec>(
                    P_L, cT, B.qg + (size_t)off * (size_t)kQsaQLoc, B.pos + off,
                    sel_sl, nsel_sl, 2056, S0.qsa_part_b,
                    B.attn_o + (size_t)off * (size_t)kQsaOutKLoc,
                    B.attn_o_q8 + (size_t)off * (size_t)(kQsaOutKLoc >> 5), st);
            }
        } else {
            // Reuses S0.qsa_part_b (0 B extra VRAM, 0 weight reloads; KV-cache bound)
            for (int off = 0; off < T; off += kMaxT) {
                const int cT = (T - off < kMaxT) ? (T - off) : kMaxT;
                (void)gx::v04::w2::launch_v04_qsa_wmma<gx::ActiveSpec>(
                    P_L, cT, B.qg + (size_t)off * (size_t)kQsaQLoc, B.pos + off,
                    nullptr, nullptr, 0, S0.qsa_part_b,
                    B.attn_o + (size_t)off * (size_t)kQsaOutKLoc,
                    B.attn_o_q8 + (size_t)off * (size_t)(kQsaOutKLoc >> 5), st);
            }
        }
        (void)gx::v04::w2::launch_v04_i8mat_wmma(
            A.aout8, B.attn_o_q8, B.attn_o, B.block_out, kEmbd, kQsaOutKLoc, kEmbd, T, st);
    } else {
        const int gl = gx::ActiveSpec::recurrent_slot(L);
        float* qkv_L    = B.qkv_t + (size_t)gl * (size_t)B.maxt * (size_t)kGdnQkvLoc;
        float* ab_L     = B.ab_t  + (size_t)gl * (size_t)B.maxt * (size_t)(2 * kLocVHeads);
        float* qkv_vram = B.rb_in_vram ? qkv_L : B.qkv;

        (void)gx::v04::w2::launch_v04_gdn_qkv_gate_wmma<gx::ActiveSpec>(
            A, T, B.mixed_q8, B.mixed, qkv_vram, B.z, st);
        gx::v04::w4::launch_v04_burst_gdn_conv_ab<gx::ActiveSpec>(
            (const float*)A.conv, P_L.conv_st,
            (const uint16_t*)A.alpha, (const uint16_t*)A.beta,
            (const float*)A.ssm_a, (const float*)A.dt,
            B.mixed, qkv_vram, B.rb_in_vram ? nullptr : qkv_L,
            B.y, B.block_out, ab_L, T, st);
        s50_fast::k_gdn_ssm_split8_s50<gx::ActiveSpec><<<dim3(kLocVHeads, 8), 64, 0, st>>>(
            P_L, T, B.z, B.y, B.ssmo, B.block_out,
            lazy ? P_L.ssm_st : nullptr, lazy ? S0.ssm_tmp : P_L.ssm_st, B.ssmo_q8);
        (void)gx::v04::w2::launch_v04_i8mat_wmma(
            A.ssmout8, B.ssmo_q8, B.ssmo, B.block_out, kEmbd, kGdnGateLoc, kEmbd, T, st);
    }
    GXH(hipGetLastError());
    }  // else (!kNemoChonk95B)
}

// Unified single-pass v0.4.0 Stage W4 Phase-1 pre-AR (ZERO make_burst_slices() loops!).
template <typename Spec = gx::ActiveSpec>
static inline void burst_v04_wmma_phase1_pre_ar(
        const Args& P_L, int T, const LayerAddr& A, int L, hipStream_t st,
        const BurstCard& B, const BatchSpace& S0) {
    if constexpr (Spec::kFamily == gx::ModelFamily::kNemoChonk95B ||
                  Spec::kFamily == gx::ModelFamily::kDeepSeekV41Flash) {
        (void)P_L; (void)T; (void)A; (void)L; (void)st; (void)B; (void)S0;
        return;
    } else {
    const bool cpu_moe_on = cpu_moe_layer_on(P_L, A, L);

    // 1. Single-pass Site-1 WMMA HC Read + BlockQ8_1 quant (B.down_part dead before Step 4 MoE)
    float* hc_scr = B.hc_xn ? B.hc_xn : B.down_part;
    float* hc_rs  = B.rs_t  ? B.rs_t  : (B.down_part + (size_t)T * (size_t)(8 * (kLR + kHc)));
    (void)gx::v04::w2::launch_v04_hc_read_wmma<gx::ActiveSpec>(
        B.R, A, 1, T, hc_scr, B.mixed, B.mixed_q8, B.inject, hc_rs, st);

    // 2. Single-pass Router GEMM + Router Tail + Hot-First CSR Plan
    (void)gx::v04::w2::launch_v04_i8mat_wmma(
        A.router8, B.mixed_q8, B.mixed, B.rlogits, kExperts, kEmbd, kExperts, T, st);
    gx::v04::w4::launch_v04_burst_router_tail<gx::ActiveSpec>(
        T, B.mixed, B.rlogits, B.shg, B.ids, B.rw, B.local_e, B.lw, B.nl,
        (const uint16_t*)A.sh_inp, P_L.rank, A.ex_map, st);
    gx::v04::w4::launch_v04_burst_csr_plan<gx::ActiveSpec>(
        T, B.local_e, B.nl, A.ex_loc, A.ex_hits, A.ex_miss, cpu_moe_on ? 1 : 0,
        B.csr_nhot, B.csr_li, B.csr_off, B.csr_cnt, B.csr_tok, B.csr_slot, st);

    // 3. Overlap cold Slice 0 on 7800X3D/Tier-4 behind the GPU hot-expert CSR WMMA pass
    const int cT0 = (T < kMaxT) ? T : kMaxT;
    if (cpu_moe_on) {
        BatchSpace sv0 = burst_slice_view(B, S0, 0);
        k_burst_cold_uniq_slice<gx::ActiveSpec><<<1, 32, 0, st>>>(
            sv0.local_e, sv0.nl, cT0, S0.uniq_li, S0.uslot, S0.umask, S0.ucount);
        gx::cpumoe::k_cpu_moe_dispatch_b<<<1, 256, 0, st>>>(
            P_L.cpu_moe, cT0, sv0.mixed, sv0.lw, S0.uniq_li, S0.umask, S0.uslot, S0.ucount,
            A.ex_loc, A.ex_hits, A.ex_miss, L, 0);
    }

    // 4. Single-pass W3 CSR WMMA Routed MoE (falls back to Stage 4 CSR if W3 disabled)
    bool moe_done = false;
    if (gx::v04::w3::v04_w3_enabled()) {
        const void* const* lay_ovf_ptr =
            P_L.lay ? reinterpret_cast<const void* const*>(
                          reinterpret_cast<const char*>(P_L.lay) + offsetof(LayerAddr, ex_ovf))
                    : nullptr;
        gx::v04::w3::V04ExDesc D{};
        D.ex_vram    = A.ex_vram;
        D.ex_ovf     = A.ex_ovf;
        D.ex_ovf_ptr = lay_ovf_ptr;
        D.ex_host    = A.ex_host;
        D.ex_loc     = A.ex_loc;
        D.ex_hits    = A.ex_hits;
        D.ex_miss    = A.ex_miss;
        D.ex_stride  = A.ex_gb + A.ex_ub + A.ex_db;
        D.ex_gb      = A.ex_gb;
        D.ex_ub      = A.ex_ub;
        D.ex_rbg     = A.ex_rbg;
        D.ex_rbu     = A.ex_rbu;
        D.ex_rbd     = A.ex_rbd;
        D.exps       = A.exps;
        moe_done = gx::v04::w3::launch_v04_burst_moe_wmma<gx::ActiveSpec>(
            (int)A.ex_gt, (int)A.ex_ut, (int)A.ex_dt, D,
            B.mixed, B.mixed_q8, B.hbuf, B.down_part,
            B.csr_li, B.csr_off, B.csr_cnt, B.csr_tok, B.csr_slot, B.csr_nhot, st,
            T, /*hot_only=*/false);
    }
    if (!moe_done) {
        launch_burst_moe_gpu(P_L, A, B, st);
    }

    // 5. Single-pass Shared Expert WMMA + Deterministic Slot-Order Down Fold + Combine
    // On TP=2, B.sh_q8 is nullptr; reuse dead post-MoE B.hbuf (zero-alias, >20x larger, 0 B extra VRAM).
    static_assert((size_t)kTopK * (size_t)kFfn * sizeof(float) >=
                      (size_t)(kFfn >> 5) * sizeof(gxi::BlockQ8_1),
                  "B.hbuf must hold v04 shared-expert BlockQ8_1");
    gxi::BlockQ8_1* sh_q8_buf = B.sh_q8 ? B.sh_q8 : reinterpret_cast<gxi::BlockQ8_1*>(B.hbuf);
    (void)gx::v04::w2::launch_v04_sh_gu_swiglu_q8_wmma<gx::ActiveSpec>(
        A.shg8, A.shu8, B.mixed_q8, B.mixed, B.sh_h, sh_q8_buf, kFfn, kFfn, T, st);
    (void)gx::v04::w2::launch_v04_i8mat_wmma(
        A.shd8, sh_q8_buf, B.sh_h, B.sh_out, kEmbd, kFfn, kEmbd, T, st);
    gx::v04::w4::launch_v04_burst_down_fold_combine<gx::ActiveSpec>(
        B.down_part, B.lw, B.nl, B.sh_out, B.shg, B.block_out, B.routed, T, st, 0);

    // 6. Fold overlapped cold Slice 0 + any remaining cold slices BEFORE single-pass AR+HCW
    if (cpu_moe_on) {
        auto wait_fold_slice = [&](int off, int cT) {
            BatchSpace sv = burst_slice_view(B, S0, off);
            if (nvme_moe_layer_on(P_L, L)) {
                gx::cpumoe::k_cpu_moe_wait_only<<<1, 32, 0, st>>>(P_L.cpu_moe, P_L.errflag);
                auto* cr = P_L.cpu_moe.ring;
                gx::nvmemoe::launch_t4_moe((int)A.ex_gt, (int)A.ex_ut, (int)A.ex_dt,
                                           cr->t4_ring, cr->t4_vram_uc, cr->t4_hbuf, cr->t4_cap,
                                           P_L.cpu_moe.pending_ep, sv.mixed, cr->cold_out[0], cT, st);
            }
            gx::cpumoe::k_cpu_moe_wait_add_b<<<1, 256, 0, st>>>(
                P_L.cpu_moe, cT, sv.routed, sv.block_out, P_L.errflag);
        };
        wait_fold_slice(0, cT0);
        for (int off = cT0; off < T; off += kMaxT) {
            const int cT = (T - off < kMaxT) ? (T - off) : kMaxT;
            BatchSpace sv = burst_slice_view(B, S0, off);
            k_burst_cold_uniq_slice<gx::ActiveSpec><<<1, 32, 0, st>>>(
                sv.local_e, sv.nl, cT, S0.uniq_li, S0.uslot, S0.umask, S0.ucount);
            gx::cpumoe::k_cpu_moe_dispatch_b<<<1, 256, 0, st>>>(
                P_L.cpu_moe, cT, sv.mixed, sv.lw, S0.uniq_li, S0.umask, S0.uslot, S0.ucount,
                A.ex_loc, A.ex_hits, A.ex_miss, L, 0);
            wait_fold_slice(off, cT);
        }
    }
    GXH(hipGetLastError());
    }  // else (!kNemoChonk95B)
}

template <typename Spec = gx::ActiveSpec>
static inline bool burst_rollback_card(const BatchSnap& snap, const Args& P0, int a,
                                       const LayerAddr* lay_dev, float* conv_base, float* ssm_base,
                                       const BurstCard& B, const BatchSpace& S0, hipStream_t st) {
    if constexpr (Spec::kFamily == gx::ModelFamily::kNemoChonk95B) {
        (void)snap; (void)lay_dev; (void)conv_base; (void)ssm_base; (void)B; (void)S0;
        gx::nemochonk::nc_rollback_single(P0.rank, a, st);
        return true;
    } else if constexpr (Spec::kFamily == gx::ModelFamily::kDeepSeekV41Flash) {
        (void)snap; (void)lay_dev; (void)conv_base; (void)ssm_base; (void)B; (void)S0;
        return gx::dsv41::dsv41_rollback_single(P0.rank, a, st);
    } else {
    if (a < 1 || a > B.maxt) return false;
    if (P0.gdn_i8) return false;
    if (!snap.conv || snap.conv == conv_base) return false;
    if (!snap.ple || snap.ple == P0.ple_hist) return false;
    if (snap.ssm && snap.ssm == ssm_base) return false;

    const dim3 g_grid((unsigned)gx::ActiveSpec::kLocVHeads,
                      (unsigned)gx::ActiveSpec::kGdnStateSplits,
                      (unsigned)gx::ActiveSpec::kGdnLayers);
    k_burst_gdn_commit_ab_all<gx::ActiveSpec, 4><<<g_grid, 128, 0, st>>>(
        lay_dev, a, B.maxt, snap.conv, conv_base, snap.ssm, ssm_base, B.qkv_t, B.ab_t);
    GXH(hipGetLastError());

    d3_rb::k_ple_ring_push_all_b<gx::ActiveSpec><<<grd(kD, 256), 256, 0, st>>>(
        snap.ple, P0.ple_hist, B.xn_t, a);
    GXH(hipGetLastError());

    if (P0.idx_pool != nullptr && S0.aux_init && B.idx_ktmp_t != nullptr &&
        snap.idx_tail != nullptr && snap.idx_dead != nullptr) {
        d3_rb::k_idx_k_append_all_b<gx::ActiveSpec><<<gx::ActiveSpec::kQsaLayers, gx::ActiveSpec::kIdxDim, 0, st>>>(
            lay_dev, a, B.maxt, P0.idx_blocks, B.idx_ktmp_t, (__half*)S0.aux_ip,
            snap.idx_tail, snap.idx_dead, S0.aux_it, S0.aux_id, B.pos);
        GXH(hipGetLastError());
    }
    return true;
    }  // else (!kNemoChonk95B)
}

}  // namespace burst_ex
