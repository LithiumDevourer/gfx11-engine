// §44.18 / §44.28 Phase 4A-1 + Tier 1 single-walk batched (T = 2..8) TP2 verify forward pass.
//
// The T=1 path in tp2_forward.hip is untouched: everything here is additive, and the harness only
// enters it when --bt T > 1 (or --spec K > 0 / small-chunk prefill).
//
// §44.28 Tier 1 rewrite — EVERY weight matrix and KV sweep is walked ONCE across all T tokens:
//   * Hyper-Connections (ALL modes: --hc-quant 8, --hc-quant 4, --hc-quant 0 bf16, and i8soa >= 3):
//     single-walk k_hc_down_{q8,q4,bf16}_b<TB> + LDS-staged k_hc_up_{q8,q4,bf16}_b<TB> + k_hc_tail_b
//   * Dense projections: tq8_b (I8SoA / N4SoA / Q2SoA) + zero-copy S.mixed0/S.qkv_t (-84 D2D copies)
//   * GDN: single-pass k_gdn_conv_b + k_gdn_ssm_fused_b (fused S-update + output dot)
//   * QSA: single-launch k_qsa_prep_fused_b + single-walk causal k_qsa_attn_split_b<TB> + merge_b
//     (when --qsa-indexer 1 is active, runs exact tp2_idx_step + sparse attention per token)
//   * Routed MoE (BOTH Q2_0 AND native IQ packs): per-layer unique-expert dedup (k_moe_uniq_b),
//     single-walk k_moe_gu_{q2,iqn}_b<TB> (single decode per sub-block), and 320-block direct-fold
//     k_moe_down_{q2,iqn}_b<TB> (single DRAM/PCIe walk + 2.5 KB LDS slot-order fold => ZERO parts
//     buffer, ZERO k_moe_combine_parts_b launch, 0-ULP bit-exact to T=1!)
//   * Shared expert (ALL dm16 = 0, 1, 2, 3): single-walk fused SwiGLU + fused Combine
//   * Final head: single-walk BF16 HC + fused mix+Q8_K roundtrip + single-walk k_head_fast_b<TY, TB>
//
// EXACTNESS: every batched kernel keeps the T=1 lane/block reduction order (compile-time unrolled
// TB with uniform SGPR masks, zero register spill), preserving bit-exact greedy parity and rollback.
#pragma once

#include <cstdio>
#include <cstdlib>

#include "kernels/tp2_forward.hip"
#if !GX_ACTIVE_IS_GLIMMER15 && !GX_ACTIVE_IS_HY41
#include "kernels/burst_v04_wmma.hip"   // v0.4.0 Stage W4: Unified single-pass WMMA PfBurst (opt-in)
#endif
#include "mtp/sam_splice_v04.hpp"       // v0.4.0 Stage W4: Online Blumer SAM + Splice controller (opt-in)

namespace gx {
namespace tp2 {

static constexpr int kMaxT = 16;
static const int kQsaTileB = 512;               // §44.28: match T=1 kQsaTile=512 (<= 16 KB at T=8)
// §44.19: A/B switch for the single-pass GDN (GX_GDNB=0 forces the per-token path).
static inline bool g_bgd_b = true;
static inline bool g_bgd_b_init() {
    const char* e = std::getenv("GX_GDNB");
    g_bgd_b = !(e && e[0] == '0');
    return g_bgd_b;
}
static const int kArSlotsB = 16;                // §44.19: batched AR payload slots
static constexpr int kArMaxT = (kMaxBatchSlots > kMaxT) ? kMaxBatchSlots : kMaxT;
static const int kArBatchStride = kArMaxT * kEmbd; // one slot holds up to kArMaxT x kEmbd floats

// ---------------------------------------------------------------- per-token buffer set
struct BatchSpace {
    // §44.23 Phase 4B-2: pristine per-card bases for the §44.22 int8-KV and indexer tiers.
    bool aux_init = false;
    int8_t* aux_k8 = nullptr;   int8_t* aux_v8 = nullptr;
    __half* aux_ks = nullptr;   __half* aux_vs = nullptr;
    int8_t* aux_k8h = nullptr;  int8_t* aux_v8h = nullptr;
    __half* aux_ksh = nullptr;  __half* aux_vsh = nullptr;
    __half* aux_ip = nullptr;   float* aux_id = nullptr;  float* aux_it = nullptr;
    float* aux_isc = nullptr;   int* aux_isel = nullptr;  int* aux_ins = nullptr;
    int aux_idx_blocks = 0;
    float* aux_iqsave = nullptr;  // §44.24: pristine idx_qsave base
    uint32_t* aux_sq8 = nullptr;  // Phase 4 Wave 4D: pristine ssm_q8 base
    uint16_t* aux_ssc = nullptr;  // Phase 4 Wave 4D: pristine ssm_sc base

    int maxt = 0;
    int head_rows_loc = 0;
    float* R = nullptr;          // [maxt][kD]
    float* mixed = nullptr;      // [maxt][kEmbd]
    float* block_out = nullptr;  // [maxt][kEmbd]
    float* qkv = nullptr;        // [maxt][kGdnQkvLoc]
    float* z = nullptr;          // [maxt][kGdnGateLoc]
    float* y = nullptr;          // [maxt][kGdnQkvLoc]
    float* ssmo = nullptr;       // [maxt][kGdnGateLoc]
    float* sh_out = nullptr;     // [maxt][kEmbd]
    float* routed = nullptr;     // [maxt][kEmbd]
    float* parts = nullptr;      // (unused in §44.28 direct-fold MoE; kept for struct compat)
    float* hbuf = nullptr;       // [maxt][kTopK][kFfn]
    float* sh_h = nullptr;       // [maxt][kFfn]
    float* qg = nullptr;         // [maxt][kQsaQLoc]
    float* kv = nullptr;         // [maxt][2*kHeadDim]
    float* attn_o = nullptr;     // [maxt][kQsaOutKLoc]
    float* qsa_part_b = nullptr; // §44.28: [maxt][kLocQHeads][kQsaSplits][2 + kHeadDim] (1.58 MiB)
    float* logits_loc = nullptr; // [maxt][head_rows_loc]
    float* ple_emb = nullptr;    // [maxt][kEmbd]
    float* rlogits = nullptr;    // [maxt][512]
    float* inject = nullptr;     // [maxt][kHc]
    int*   pos = nullptr;        // [maxt]
    int*   slot_id = nullptr;    // §54 (v0.2.1): [maxt] per-token active slot id for multi-slot batching
    int*   ids = nullptr;        // [maxt][kTopK]
    int*   local_e = nullptr;    // [maxt][kTopK]
    int*   nl = nullptr;         // [maxt]
    float* rw = nullptr;         // [maxt][kTopK]
    float* lw = nullptr;         // [maxt][kTopK]
    float* shg = nullptr;        // [maxt]
    int*   uniq_li = nullptr;    // [maxt*kTopK]
    int*   uslot = nullptr;      // [maxt*kTopK][maxt]
    unsigned* umask = nullptr;   // [maxt*kTopK]
    int*   ucount = nullptr;     // [1]
    float* xn_t = nullptr;       // [maxt][kD]
    float* hc_xn = nullptr;      // [maxt][kD]
    float* rs_t = nullptr;       // [maxt][kHc]
    float* lo_t = nullptr;       // [maxt][kLR]
    float* gate_t = nullptr;     // [maxt][kD]
    float* gated = nullptr;      // [kD]
    float* scr = nullptr;        // [kGdnQkvLoc] conv-replay scratch
    float* scr2 = nullptr;       // [kGdnQkvLoc] spare scratch
    float* qkv_t = nullptr;      // [kLayers][maxt][kGdnQkvLoc] raw pre-conv qkv per layer+token
    float* mixed0 = nullptr;     // [kLayers][maxt][kEmbd] site-0 mixed (GDN a/b input)
    float* idx_ktmp_t = nullptr; // §44.28b: [kQsaSlots][maxt][128] raw indexer k per layer+token
    void* hc_xn_q8 = nullptr;    // 44.34: [maxt][kD>>5] BlockQ8_1 of hc_xn for sdot4 HC
    // ---- 44.40 bit 1/2 scratch
    float* idx_q_t = nullptr;    // [T][512] batched indexer q (one RMSNorm+Rope pass per token)
    float* idx_sel_t = nullptr;  // [T][kQsaIdxTop] selected pool rows for the sparse attention
    int*   idx_nsel_t = nullptr; // [T] number of selected pool rows per token
    float* y_rb = nullptr;       // [36][maxt][kGdnQkvLoc] GDN post-gate y for the 36L rollback
    // §45.5: ONE-layer reusable GDN state.  The speculative verify pass writes its T token
    // states here so ssm_base stays untouched and no 75.5 MiB snapshot is needed.
    float* ssm_tmp = nullptr;    // [kLocVHeads * 128 * 128]
    __half* idx_leaf_pool = nullptr;  // Wave D4A: [3][128] side-leaf pooled indexer keys (768 B)
    // Roadmap v4 Wave 6B: pre-quantized BlockQ8_1 scratch + 2D MoE down partials (~0.89 MiB/card)
    gxi::BlockQ8_1* mixed_q8 = nullptr;   // [maxt][kEmbd>>5] (25.6 KB)
    gxi::BlockQ8_1* ssmo_q8 = nullptr;    // [maxt][kGdnGateLoc>>5] (30.7 KB)
    gxi::BlockQ8_1* attn_o_q8 = nullptr;  // [maxt][kQsaOutKLoc>>5] (30.7 KB)
    float* down_part = nullptr;           // [maxt][kTopK][kEmbd] (819.2 KB)
    float* df2_tap = nullptr;             // Wave 6C.2: non-owning Card-0 [maxt][n_taps*kEmbd] tap (owned by DFlash2Ctx)
};

static inline float* bs_arr(size_t n, const char* what) {
    float* p = nullptr;
    hipError_t e = hipMalloc((void**)&p, (n ? n : 1) * sizeof(float));
    if (e != hipSuccess) {
        std::printf("tp2 batch: hipMalloc(%zu floats) for %s failed: %s\n", n, what,
                    hipGetErrorString(e));
        std::exit(2);
    }
    hipMemset(p, 0, (n ? n : 1) * sizeof(float));
    return p;
}
static inline int* bs_iarr(size_t n, const char* what) {
    int* p = nullptr;
    hipError_t e = hipMalloc((void**)&p, (n ? n : 1) * sizeof(int));
    if (e != hipSuccess) {
        std::printf("tp2 batch: hipMalloc(%zu ints) for %s failed: %s\n", n, what,
                    hipGetErrorString(e));
        std::exit(2);
    }
    hipMemset(p, 0, (n ? n : 1) * sizeof(int));
    return p;
}

static inline bool batch_alloc(BatchSpace& S, int maxt, int head_rows_loc = (int)kHeadRowsLoc) {
    S.maxt = maxt;
    const size_t T = (size_t)maxt;
    const size_t hrows = (head_rows_loc > 0) ? (size_t)head_rows_loc : (size_t)kHeadRowsLoc;
    S.head_rows_loc = (int)hrows;
#if GX_ACTIVE_IS_GLIMMER15
    // Slim dense-only BatchSpace: ZERO MoE, GDN, HC, PLE, or Indexer allocations!
    S.R          = bs_arr(T * kEmbd, "R");
    S.mixed      = bs_arr(T * kEmbd, "mixed");
    S.block_out  = bs_arr(T * kEmbd, "block_out");
    S.logits_loc = bs_arr(T * hrows, "logits_loc");
    S.pos        = bs_iarr(T, "pos");
    S.slot_id    = bs_iarr(T, "slot_id");
    return true;
#elif GX_ACTIVE_IS_HY41
    // Slim Hy4.1 BatchSpace (0 GDN / 0 PLE / 0 Qwen4-HC scratch; Hy4.1 state lives in Hy41CardRuntime!)
    S.R          = bs_arr(T * kD, "R");
    S.mixed      = bs_arr(T * kEmbd, "mixed");
    S.block_out  = bs_arr(T * kEmbd, "block_out");
    S.logits_loc = bs_arr(T * hrows, "logits_loc");
    S.pos        = bs_iarr(T, "pos");
    S.slot_id    = bs_iarr(T, "slot_id");
    return true;
#else
    if constexpr (gx::ActiveSpec::kFamily == gx::ModelFamily::kNemoChonk95B) {
        // Slim NemoChonk BatchSpace: state/scratch live in nc_ctx(r) (saves ~250 MiB/card VRAM!)
        S.R          = bs_arr(T * kD, "R");
        S.mixed      = bs_arr(T * kEmbd, "mixed");
        S.block_out  = bs_arr(T * kEmbd, "block_out");
        S.logits_loc = bs_arr(T * hrows, "logits_loc");
        S.pos        = bs_iarr(T, "pos");
        S.slot_id    = bs_iarr(T, "slot_id");
        return true;
    }
    S.R = bs_arr(T * kD, "R");
    S.mixed = bs_arr(T * kEmbd, "mixed");
    S.block_out = bs_arr(T * kEmbd, "block_out");
    S.qkv = bs_arr(T * kGdnQkvLoc, "qkv");
    S.z = bs_arr(T * kGdnGateLoc, "z");
    S.y = bs_arr(T * kGdnQkvLoc, "y");
    S.ssmo = bs_arr(T * kGdnGateLoc, "ssmo");
    S.sh_out = bs_arr(T * kEmbd, "sh_out");
    S.routed = bs_arr(T * kEmbd, "routed");
    S.parts = nullptr;   // §44.28: eliminated by direct LDS slot-order fold
    S.hbuf = bs_arr(T * kTopK * kFfn, "hbuf");
    S.sh_h = bs_arr(T * kFfn, "sh_h");
    S.qg = bs_arr(T * kQsaQLoc, "qg");
    S.kv = bs_arr(T * 2 * kLocKvHeads * kHeadDim, "kv");
    S.attn_o = bs_arr(T * kQsaOutKLoc, "attn_o");
    S.qsa_part_b = bs_arr(T * kLocQHeads * gx::ActiveSpec::kAttnSplits * (2 + kHeadDim), "qsa_part_b");
    S.logits_loc = bs_arr(T * hrows, "logits_loc");
    S.ple_emb = bs_arr(T * kEmbd, "ple_emb");
    S.rlogits = bs_arr(T * kExperts, "rlogits");
    S.inject = bs_arr(T * kHc, "inject");
    S.pos = bs_iarr(T, "pos");
    S.slot_id = bs_iarr(T, "slot_id");
    S.ids = bs_iarr(T * kTopK, "ids");
    S.local_e = bs_iarr(T * kTopK, "local_e");
    S.nl = bs_iarr(T, "nl");
    S.rw = bs_arr(T * kTopK, "rw");
    S.lw = bs_arr(T * kTopK, "lw");
    S.shg = bs_arr(T, "shg");
    S.uniq_li = bs_iarr(T * kTopK, "uniq_li");
    S.uslot = bs_iarr(T * kTopK * T, "uslot");
    S.umask = (unsigned*)bs_iarr(T * kTopK, "umask");
    S.ucount = bs_iarr(1, "ucount");
    S.xn_t = bs_arr(T * kD, "xn_t");
    S.hc_xn = bs_arr(T * kD, "hc_xn");
    S.rs_t = bs_arr(T * kHc, "rs_t");
    S.lo_t = bs_arr(T * kLR, "lo_t");
    S.gate_t = bs_arr(T * kD, "gate_t");
    S.gated = bs_arr(kD, "gated");
    S.scr = bs_arr(kGdnQkvLoc, "scr");
    S.scr2 = bs_arr(kGdnQkvLoc, "scr2");
    S.qkv_t = bs_arr((int64_t)kLayers * (int64_t)T * kGdnQkvLoc, "qkv_t");
    S.mixed0 = bs_arr((int64_t)kLayers * (int64_t)T * kEmbd, "mixed0");
    S.idx_ktmp_t = bs_arr((size_t)kQsaSlots * T * 128, "idx_ktmp_t");
    S.hc_xn_q8 = (void*)bs_arr((size_t)T * (size_t)(kD >> 5) * 12, "hc_xn_q8");
    // ---- 44.40 bit 1/2 scratch (`S.idx_q_t` 512 q floats/token, 2056 selection slots/token)
    S.idx_q_t = bs_arr((int64_t)T * 512, "idx_q_t");
    S.idx_sel_t = bs_arr((int64_t)T * 2056, "idx_sel_t");
    S.idx_nsel_t = (int*)bs_arr((int64_t)T, "idx_nsel_t");
    S.y_rb = bs_arr((int64_t)gx::ActiveSpec::kGdnLayers * T * kGdnQkvLoc, "y_rb");
    S.ssm_tmp = bs_arr((int64_t)kLocVHeads * 128 * 128, "ssm_tmp");   // §45.5 lazy GDN commit
    S.idx_leaf_pool = (__half*)bs_arr((size_t)3 * 128, "idx_leaf_pool");   // §47.7 TreeWY side-leaf pool
    const size_t bq_f = (sizeof(gxi::BlockQ8_1) + sizeof(float) - 1) / sizeof(float);
    S.mixed_q8 = (gxi::BlockQ8_1*)bs_arr(T * (size_t)(kEmbd >> 5) * bq_f, "mixed_q8");
    S.ssmo_q8 = (gxi::BlockQ8_1*)bs_arr(T * (size_t)(kGdnGateLoc >> 5) * bq_f, "ssmo_q8");
    S.attn_o_q8 = (gxi::BlockQ8_1*)bs_arr(T * (size_t)(kQsaOutKLoc >> 5) * bq_f, "attn_o_q8");
    S.down_part = bs_arr(T * (size_t)kTopK * (size_t)kEmbd, "down_part");
    return true;
#endif  // !GX_ACTIVE_IS_GLIMMER15 && !GX_ACTIVE_IS_HY41
}

static inline void batch_free(BatchSpace& S) {
    auto f = [](auto*& p) {
        if (p) {
            hipFree((void*)p);
            p = nullptr;
        }
    };
    f(S.R); f(S.mixed); f(S.block_out); f(S.qkv); f(S.z); f(S.y); f(S.ssmo);
    f(S.sh_out); f(S.routed); f(S.parts); f(S.hbuf); f(S.sh_h); f(S.qg); f(S.kv);
    f(S.attn_o); f(S.qsa_part_b); f(S.logits_loc); f(S.ple_emb); f(S.rlogits); f(S.inject);
    f(S.pos); f(S.slot_id); f(S.ids); f(S.local_e); f(S.nl); f(S.rw); f(S.lw); f(S.shg);
    f(S.uniq_li); f(S.uslot); f(S.umask); f(S.ucount);
    f(S.xn_t); f(S.hc_xn); f(S.rs_t); f(S.lo_t); f(S.gate_t); f(S.gated);
    f(S.scr); f(S.scr2); f(S.qkv_t); f(S.mixed0); f(S.idx_ktmp_t); f(S.hc_xn_q8);
    f(S.idx_q_t); f(S.idx_sel_t); f(S.idx_nsel_t); f(S.y_rb); f(S.ssm_tmp); f(S.idx_leaf_pool);
    f(S.mixed_q8); f(S.ssmo_q8); f(S.attn_o_q8); f(S.down_part);
    S = BatchSpace{};
}

static inline Args batch_args(const Args& P, const BatchSpace& S, int t) {
    Args A = P;
    const int64_t hrows = (S.head_rows_loc > 0) ? (int64_t)S.head_rows_loc : (int64_t)kHeadRowsLoc;
    A.R = S.R ? (S.R + (int64_t)t * kD) : nullptr;
    A.mixed = S.mixed ? (S.mixed + (int64_t)t * kEmbd) : nullptr;
    A.block_out = S.block_out ? (S.block_out + (int64_t)t * kEmbd) : nullptr;
    A.qkv = S.qkv ? (S.qkv + (int64_t)t * kGdnQkvLoc) : nullptr;
    A.z = S.z ? (S.z + (int64_t)t * kGdnGateLoc) : nullptr;
    A.y = S.y ? (S.y + (int64_t)t * kGdnQkvLoc) : nullptr;
    A.ssm_o = S.ssmo ? (S.ssmo + (int64_t)t * kGdnGateLoc) : nullptr;
    A.sh_out = S.sh_out ? (S.sh_out + (int64_t)t * kEmbd) : nullptr;
    A.routed = S.routed ? (S.routed + (int64_t)t * kEmbd) : nullptr;
    A.hbuf = S.hbuf ? (S.hbuf + (int64_t)t * (int64_t)kTopK * kFfn) : nullptr;
    A.sh_h = S.sh_h ? (S.sh_h + (int64_t)t * kFfn) : nullptr;
    A.qg = S.qg ? (S.qg + (int64_t)t * kQsaQLoc) : nullptr;
    A.kv = S.kv ? (S.kv + (int64_t)t * 2 * kLocKvHeads * kHeadDim) : nullptr;
    A.attn_o = S.attn_o ? (S.attn_o + (int64_t)t * kQsaOutKLoc) : nullptr;
    A.logits_loc = S.logits_loc ? (S.logits_loc + (int64_t)t * hrows) : nullptr;
    A.ple_emb = S.ple_emb ? (S.ple_emb + (int64_t)t * kEmbd) : nullptr;
    A.router_logits = S.rlogits ? (S.rlogits + (int64_t)t * kExperts) : nullptr;
    A.inject = S.inject ? (S.inject + (int64_t)t * kHc) : nullptr;
    A.xn = S.hc_xn ? (S.hc_xn + (int64_t)t * kD) : nullptr;
    A.rs = S.rs_t ? (S.rs_t + (int64_t)t * kHc) : nullptr;
    A.lo = S.lo_t ? (S.lo_t + (int64_t)t * kLR) : nullptr;
    A.gate = S.gate_t ? (S.gate_t + (int64_t)t * kD) : nullptr;
    A.gated = S.gated;
    A.cur_pos = S.pos ? (S.pos + t) : nullptr;
    A.router_ids = S.ids ? (S.ids + (int64_t)t * kTopK) : nullptr;
    A.local_e = S.local_e ? (S.local_e + (int64_t)t * kTopK) : nullptr;
    A.lw = S.lw ? (S.lw + (int64_t)t * kTopK) : nullptr;
    A.router_w = S.rw ? (S.rw + (int64_t)t * kTopK) : nullptr;
    A.n_local = S.nl ? (S.nl + t) : nullptr;
    A.sh_gate = S.shg ? (S.shg + t) : nullptr;
    return A;
}

// ---------------------------------------------------------------- timing switches
static inline bool bt_seq_mode() {
    static const bool v = []() {
        const char* e = std::getenv("GX_BTSEQ");
        return e && *e && *e != '0';
    }();
    return v;
}

// Attribution switch (timing only): GX_BTSKIP bits 1=hyper-connection, 2=attention core,
// 4=MoE+shared expert, 8=head, 16=all-reduce.
static inline int bt_skip_mask() {
    static const int v = []() {
        const char* e = std::getenv("GX_BTSKIP");
        return e ? std::atoi(e) : 0;
    }();
    return v;
}
// §44.30 bit 0: when a batched k_ar_b carries the batch space, the residual write-back
// rides along, so tp2_layer_phase_b must not launch its own k_hc_write.
static inline bool bt_hcw_on() {
#if GX_ACTIVE_IS_GLIMMER15 || GX_ACTIVE_IS_HY41
    return false;
#else
    return (t2_mask() & 1) && !(bt_skip_mask() & 1) && !(bt_skip_mask() & 16);
#endif
}


// §44.28 bisect mask (default 63 = all new kernels on):
//   bit 0 (1)=HC, bit 1 (2)=QSA, bit 2 (4)=Routed MoE, bit 3 (8)=ShExp, bit 4 (16)=Head, bit 5 (32)=ZeroCopy
static inline int bt_new_mask() {
    static const int v = []() {
        const char* e = std::getenv("GX_BT_NEW");
        return e ? std::atoi(e) : 63;
    }();
    return v;
}

#if !GX_ACTIVE_IS_GLIMMER15 && !GX_ACTIVE_IS_HY41
// ---------------------------------------------------------------- batched I8SoA / N4SoA / Q2SoA GEMV
template <int DM16, int TB>
__global__ void k_gemv_i8soa_b(const int8_t* __restrict__ Wq, const float2* __restrict__ Wdm,
                               const float* __restrict__ x, float* __restrict__ y, int64_t M,
                               int64_t K, int64_t xstride, int64_t ystride, int coop = 1) {
    GX_KACQ();
    extern __shared__ __align__(16) char bq_raw[];
    gxi::BlockQ8_1* bq = (gxi::BlockQ8_1*)bq_raw;   // TB * 16 blocks
    const int lane = (int)(threadIdx.x & 31u);
    const int wid = (int)(threadIdx.x >> 5);
    const int64_t row = (int64_t)blockIdx.x * 8 + wid;
    const int64_t ng = K >> 4;
    const int64_t nd = DM16 ? (K >> 4) : (K >> 5);
    const int8_t* wrow = Wq + row * K;
    const float2* drow = Wdm + row * nd;
    const bool valid = (row < M);
    float acc[TB];
#pragma unroll
    for (int t = 0; t < TB; ++t) acc[t] = 0.0f;
    for (int64_t w0 = 0; w0 < ng; w0 += 32) {
        const int nbw = (int)((ng - w0) < 32 ? (ng - w0) : 32);
        const int nblk = (nbw + 1) >> 1;
        __syncthreads();
        if (coop) {
            const int nw = (int)(blockDim.x >> 5);
            for (int i = wid; i < TB * nblk; i += nw) {
                const int t = i / nblk, bl = i - t * nblk;
                gxi::ibq_make_warp(x + (int64_t)t * xstride + ((w0 >> 1) + bl) * 32,
                                   bq + t * 16 + bl, lane);
            }
        } else {
            for (int i = (int)threadIdx.x; i < TB * nblk; i += (int)blockDim.x) {
                const int t = i / nblk, bl = i - t * nblk;
                gxi::ibq_make(x + (int64_t)t * xstride + ((w0 >> 1) + bl) * 32, bq + t * 16 + bl);
            }
        }
        __syncthreads();
        if (valid) {
            for (int64_t g = w0 + lane; g < w0 + nbw; g += 32) {
                const int bl = (int)(g - w0) >> 1;
                const int half = ((int)g & 1) << 4;
                const uint4 w = *(const uint4*)(wrow + (g << 4));
                const float2 dm = drow[DM16 ? g : (g >> 1)];
#pragma unroll
                for (int t = 0; t < TB; ++t) {
                    const gxi::BlockQ8_1& bk = bq[t * 16 + bl];
                    const uint4 qx = *(const uint4*)(bk.qs + half);
                    int a = gxi::sdot4((int)w.x, (int)qx.x, 0);
                    a = gxi::sdot4((int)w.y, (int)qx.y, a);
                    a = gxi::sdot4((int)w.z, (int)qx.z, a);
                    a = gxi::sdot4((int)w.w, (int)qx.w, a);
                    const float sy = half ? bk.sy1 : bk.sy0;
                    acc[t] = fmaf(dm.x * bk.d, (float)a, acc[t]) - dm.y * (bk.d * sy);
                }
            }
        }
    }
    if (valid) {
#pragma unroll
        for (int t = 0; t < TB; ++t) acc[t] = gxi::warp_red(acc[t]);
        if (lane == 0) {
#pragma unroll
            for (int t = 0; t < TB; ++t) y[(int64_t)t * ystride + row] = acc[t];
        }
    }
}

template <int TB>
__global__ void k_gemv_n4soa_b(const uint8_t* __restrict__ Wq, const float2* __restrict__ Wdm,
                               const float* __restrict__ x, float* __restrict__ y, int64_t M,
                               int64_t K, int64_t xstride, int64_t ystride, int coop = 1) {
    GX_KACQ();
    extern __shared__ __align__(16) char bq_raw[];
    gxi::BlockQ8_1* bq = (gxi::BlockQ8_1*)bq_raw;   // TB * 32 blocks
    const int lane = (int)(threadIdx.x & 31u);
    const int wid = (int)(threadIdx.x >> 5);
    const int64_t row = (int64_t)blockIdx.x * 8 + wid;
    const int64_t nb = K >> 5;
    const uint8_t* wrow = Wq + row * (K >> 1);
    const float2* drow = Wdm + row * nb;
    const bool valid = (row < M);
    float acc[TB];
#pragma unroll
    for (int t = 0; t < TB; ++t) acc[t] = 0.0f;
    for (int64_t b0 = 0; b0 < nb; b0 += 32) {
        const int nbw = (int)((nb - b0) < 32 ? (nb - b0) : 32);
        __syncthreads();
        if (coop) {
            const int nw = (int)(blockDim.x >> 5);
            for (int i = wid; i < TB * nbw; i += nw) {
                const int t = i / nbw, bl = i - t * nbw;
                gxi::ibq_make_warp(x + (int64_t)t * xstride + ((b0 + bl) << 5), bq + t * 32 + bl,
                                   lane);
            }
        } else {
            for (int i = (int)threadIdx.x; i < TB * nbw; i += (int)blockDim.x) {
                const int t = i / nbw, bl = i - t * nbw;
                gxi::ibq_make(x + (int64_t)t * xstride + ((b0 + bl) << 5), bq + t * 32 + bl);
            }
        }
        __syncthreads();
        if (valid) {
            for (int64_t b = b0 + lane; b < b0 + nbw; b += 32) {
                const int bl = (int)(b - b0);
                const uint4 w = *(const uint4*)(wrow + (b << 4));
                const float2 dm = drow[b];
                const int wl0 = (int)(w.x & 0x0F0F0F0Fu), wl1 = (int)(w.y & 0x0F0F0F0Fu);
                const int wl2 = (int)(w.z & 0x0F0F0F0Fu), wl3 = (int)(w.w & 0x0F0F0F0Fu);
                const int wh0 = (int)((w.x >> 4) & 0x0F0F0F0Fu), wh1 = (int)((w.y >> 4) & 0x0F0F0F0Fu);
                const int wh2 = (int)((w.z >> 4) & 0x0F0F0F0Fu), wh3 = (int)((w.w >> 4) & 0x0F0F0F0Fu);
#pragma unroll
                for (int t = 0; t < TB; ++t) {
                    const gxi::BlockQ8_1& bk = bq[t * 32 + bl];
                    const uint4 qx = *(const uint4*)(bk.qs);
                    const uint4 qy = *(const uint4*)(bk.qs + 16);
                    int a = gxi::sdot4(wl0, (int)qx.x, 0);
                    a = gxi::sdot4(wl1, (int)qx.y, a);
                    a = gxi::sdot4(wl2, (int)qx.z, a);
                    a = gxi::sdot4(wl3, (int)qx.w, a);
                    a = gxi::sdot4(wh0, (int)qy.x, a);
                    a = gxi::sdot4(wh1, (int)qy.y, a);
                    a = gxi::sdot4(wh2, (int)qy.z, a);
                    a = gxi::sdot4(wh3, (int)qy.w, a);
                    acc[t] = fmaf(dm.x * bk.d, (float)a, acc[t]) - dm.y * (bk.d * (bk.sy0 + bk.sy1));
                }
            }
        }
    }
    if (valid) {
#pragma unroll
        for (int t = 0; t < TB; ++t) acc[t] = gxi::warp_red(acc[t]);
        if (lane == 0) {
#pragma unroll
            for (int t = 0; t < TB; ++t) y[(int64_t)t * ystride + row] = acc[t];
        }
    }
}

template <int TB>
__global__ void k_gemv_q2soa_b(const uint8_t* __restrict__ W, const float* __restrict__ x,
                               float* __restrict__ y, int64_t M, int64_t K, int64_t xstride,
                               int64_t ystride) {
    GX_KACQ();
    extern __shared__ __align__(16) char xs_raw[];   // TB * 512 floats
    float* xs = (float*)xs_raw;
    const int lane = (int)(threadIdx.x & 31u);
    const int wid = (int)(threadIdx.x >> 5);
    const int64_t row = (int64_t)blockIdx.x * 8 + wid;
    const int64_t nb = K >> 6;
    const int64_t cpr = K >> 2;
    const uint8_t* wrow = W + row * cpr;
    const uint16_t* srow = (const uint16_t*)(W + M * cpr) + row * nb;
    const int sub = lane >> 2;
    const int part = lane & 3;
    const int64_t xo = 16 * (int64_t)part;
    const bool valid = (row < M);
    float acc[TB];
#pragma unroll
    for (int t = 0; t < TB; ++t) acc[t] = 0.0f;
    for (int64_t b0 = 0; b0 < nb; b0 += 8) {
        const int nbw = (int)((nb - b0) < 8 ? (nb - b0) : 8);
        __syncthreads();
        for (int i = (int)threadIdx.x; i < TB * 512; i += (int)blockDim.x) {
            const int t = i >> 9, kk = i & 511;
            const int64_t col = (b0 << 6) + kk;
            xs[i] = (col < K) ? x[(int64_t)t * xstride + col] : 0.0f;
        }
        __syncthreads();
        if (valid) {
            for (int64_t b = b0 + sub; b < b0 + nbw; b += 8) {
                const int bl = (int)(b - b0);
                const uint32_t w = *(const uint32_t*)(wrow + b * 16 + 4 * part);
                const float d = gxf::h2f_ld(srow[b]);
#pragma unroll
                for (int t = 0; t < TB; ++t) {
                    const float* xb = xs + (int64_t)t * 512 + (bl << 6) + xo;
                    float xv[16];
                    gxf::ld_x8(xb, xv);
                    gxf::ld_x8(xb + 8, xv + 8);
                    float sq = 0.0f, sx = 0.0f;
#pragma unroll
                    for (int k2 = 0; k2 < 16; ++k2) {
                        const uint32_t q = (w >> (2 * k2)) & 3u;
                        sq += (float)q * xv[k2];
                        sx += xv[k2];
                    }
                    acc[t] += d * (sq - sx);
                }
            }
        }
    }
    if (valid) {
#pragma unroll
        for (int t = 0; t < TB; ++t) acc[t] = gxi::warp_red(acc[t]);
        if (lane == 0) {
#pragma unroll
            for (int t = 0; t < TB; ++t) y[(int64_t)t * ystride + row] = acc[t];
        }
    }
}

// ============================================================ §44.32: batched compact dense
// Lossless native-format (IQ4SoA / Q5KSoA / Q6KSoA) batched GEMVs.  Each 32-weight block is
// decoded ONCE into int w[8] and then dotted with every token's staged Q8_1 block, so the
// arithmetic per token is identical to the T=1 single-walk kernel (0-ULP).
template <int DM16, int TB>
__device__ __forceinline__ void compact_b_dot1(const void* __restrict__ Wq,
                                              const void* __restrict__ Wdm,
                                              const gxi::BlockQ8_1* __restrict__ bq0, int bstride,
                                              int64_t row, int64_t b, int64_t nb, int64_t M,
                                              int64_t K, float* acc) {
    if constexpr (DM16 == 10) {
        const int8_t* wr = (const int8_t*)Wq + row * K + (b << 5);
        const uint4 w0 = gx::gx_ld_nt_u4<true>(wr + 0);
        const uint4 w1 = gx::gx_ld_nt_u4<true>(wr + 16);
        const float d = gxi::cmp_h2f(gx::gx_ld_nt_u16<true>((const uint16_t*)Wdm + row * nb + b));
#pragma unroll
        for (int t = 0; t < TB; ++t) {
            const gxi::BlockQ8_1& bk = bq0[t * bstride];
            const uint4 qx0 = *(const uint4*)(bk.qs + 0);
            const uint4 qx1 = *(const uint4*)(bk.qs + 16);
            int a0 = gxi::sdot4((int)w0.x, (int)qx0.x, 0);
            a0 = gxi::sdot4((int)w0.y, (int)qx0.y, a0);
            a0 = gxi::sdot4((int)w0.z, (int)qx0.z, a0);
            a0 = gxi::sdot4((int)w0.w, (int)qx0.w, a0);
            acc[t] = fmaf(d * bk.d, (float)a0, acc[t]);
            int a1 = gxi::sdot4((int)w1.x, (int)qx1.x, 0);
            a1 = gxi::sdot4((int)w1.y, (int)qx1.y, a1);
            a1 = gxi::sdot4((int)w1.z, (int)qx1.z, a1);
            a1 = gxi::sdot4((int)w1.w, (int)qx1.w, a1);
            acc[t] = fmaf(d * bk.d, (float)a1, acc[t]);
        }
        return;
    }
    const int64_t nsb = K >> 8;
    const uint4 v = *(const uint4*)((const uint8_t*)Wq + row * (K >> 1) + (b << 4));
    int w[8];
    if constexpr (DM16 == 4 || DM16 == 8) {
        float sc;
        if constexpr (DM16 == 4) {
            const int8_t s = ((const int8_t*)Wdm)[row * nb + b];
            const uint16_t* d_base =
                (const uint16_t*)((const uint8_t*)Wdm + gxi::iq4xs_sc_bytes(M, K));
            sc = gxi::cmp_h2f(d_base[row * nsb + (b >> 3)]) * (float)s;
        } else {
            sc = gxi::cmp_h2f(((const uint16_t*)Wdm)[row * nb + b]);
        }
        gxi::decode_iq4_32(v, w);
#pragma unroll
        for (int t = 0; t < TB; ++t) {
            const gxi::BlockQ8_1& bk = bq0[t * bstride];
            const uint4 qx0 = *(const uint4*)(bk.qs + 0);
            const uint4 qx1 = *(const uint4*)(bk.qs + 16);
            int a = gxi::sdot4(w[0], (int)qx0.x, 0);
            a = gxi::sdot4(w[1], (int)qx0.y, a);
            a = gxi::sdot4(w[2], (int)qx0.z, a);
            a = gxi::sdot4(w[3], (int)qx0.w, a);
            a = gxi::sdot4(w[4], (int)qx1.x, a);
            a = gxi::sdot4(w[5], (int)qx1.y, a);
            a = gxi::sdot4(w[6], (int)qx1.z, a);
            a = gxi::sdot4(w[7], (int)qx1.w, a);
            acc[t] = fmaf(sc * bk.d, (float)a, acc[t]);
        }
    } else if constexpr (DM16 == 5) {
        const uint32_t qh = ((const uint32_t*)Wdm)[row * nb + b];
        const uint16_t scm =
            ((const uint16_t*)((const uint8_t*)Wdm + gxi::q5k_qh_bytes(M, K)))[row * nb + b];
        const uint32_t ddu =
            ((const uint32_t*)((const uint8_t*)Wdm + gxi::q5k_qh_bytes(M, K) +
                               gxi::q5k_scm_bytes(M, K)))[row * nsb + (b >> 3)];
        const float2 dd = gxi::cmp_h22f2(ddu);
        const float d1 = dd.x * (float)(scm & 0xFFu);
        const float m1 = dd.y * (float)(scm >> 8);
        gxi::decode_q5k_32(v, qh, w);
#pragma unroll
        for (int t = 0; t < TB; ++t) {
            const gxi::BlockQ8_1& bk = bq0[t * bstride];
            const uint4 qx0 = *(const uint4*)(bk.qs + 0);
            const uint4 qx1 = *(const uint4*)(bk.qs + 16);
            int a = gxi::sdot4(w[0], (int)qx0.x, 0);
            a = gxi::sdot4(w[1], (int)qx0.y, a);
            a = gxi::sdot4(w[2], (int)qx0.z, a);
            a = gxi::sdot4(w[3], (int)qx0.w, a);
            a = gxi::sdot4(w[4], (int)qx1.x, a);
            a = gxi::sdot4(w[5], (int)qx1.y, a);
            a = gxi::sdot4(w[6], (int)qx1.z, a);
            a = gxi::sdot4(w[7], (int)qx1.w, a);
            acc[t] = fmaf(d1 * bk.d, (float)a, acc[t]) - m1 * (bk.d * (bk.sy0 + bk.sy1));
        }
    } else if constexpr (DM16 == 9) {
        const uint32_t qh = ((const uint32_t*)Wdm)[row * nb + b];
        const uint16_t dh =
            ((const uint16_t*)((const uint8_t*)Wdm + gxi::q5k_qh_bytes(M, K)))[row * nb + b];
        const float d1 = gxi::cmp_h2f(dh);
        gxi::decode_q5k_32(v, qh, w);
#pragma unroll
        for (int t = 0; t < TB; ++t) {
            const gxi::BlockQ8_1& bk = bq0[t * bstride];
            const uint4 qx0 = *(const uint4*)(bk.qs + 0);
            const uint4 qx1 = *(const uint4*)(bk.qs + 16);
            int a = gxi::sdot4(w[0], (int)qx0.x, 0);
            a = gxi::sdot4(w[1], (int)qx0.y, a);
            a = gxi::sdot4(w[2], (int)qx0.z, a);
            a = gxi::sdot4(w[3], (int)qx0.w, a);
            a = gxi::sdot4(w[4], (int)qx1.x, a);
            a = gxi::sdot4(w[5], (int)qx1.y, a);
            a = gxi::sdot4(w[6], (int)qx1.z, a);
            a = gxi::sdot4(w[7], (int)qx1.w, a);
            acc[t] = fmaf(d1 * bk.d, (float)a - 16.0f * (bk.sy0 + bk.sy1), acc[t]);
        }
    } else if constexpr (DM16 == 7) {
        const float d_all = gxi::cmp_h2f((uint16_t)(v.w & 0xFFFFu));
        const float dsx = d_all * (float)(int8_t)((v.w >> 16) & 0xFFu);
        const float dsy = d_all * (float)(int8_t)((v.w >> 24) & 0xFFu);
        gxi::decode_q3k_32(v, w);
#pragma unroll
        for (int t = 0; t < TB; ++t) {
            const gxi::BlockQ8_1& bk = bq0[t * bstride];
            const uint4 qx0 = *(const uint4*)(bk.qs + 0);
            const uint4 qx1 = *(const uint4*)(bk.qs + 16);
            int a0 = gxi::sdot4(w[0], (int)qx0.x, 0);
            a0 = gxi::sdot4(w[1], (int)qx0.y, a0);
            a0 = gxi::sdot4(w[2], (int)qx0.z, a0);
            a0 = gxi::sdot4(w[3], (int)qx0.w, a0);
            int a1 = gxi::sdot4(w[4], (int)qx1.x, 0);
            a1 = gxi::sdot4(w[5], (int)qx1.y, a1);
            a1 = gxi::sdot4(w[6], (int)qx1.z, a1);
            a1 = gxi::sdot4(w[7], (int)qx1.w, a1);
            acc[t] = fmaf(dsx * bk.d, (float)a0 - 4.0f * bk.sy0, acc[t]);
            acc[t] = fmaf(dsy * bk.d, (float)a1 - 4.0f * bk.sy1, acc[t]);
        }
    } else {
        // DM16 == 6 (Exact Q6_K)
        const uint2 qh = ((const uint2*)Wdm)[row * nb + b];
        const uint16_t sc2 =
            ((const uint16_t*)((const uint8_t*)Wdm + gxi::q6ksoa_qh_bytes(M, K)))[row * nb + b];
        const uint16_t dh =
            ((const uint16_t*)((const uint8_t*)Wdm + gxi::q6ksoa_qh_bytes(M, K) +
                               gxi::q6k_sc_bytes(M, K)))[row * nsb + (b >> 3)];
        const float d = gxi::cmp_h2f(dh);
        const float dsx = d * (float)(int8_t)(sc2 & 0xFFu);
        const float dsy = d * (float)(int8_t)(sc2 >> 8);
        gxi::decode_q6k_32(v, qh, w);
#pragma unroll
        for (int t = 0; t < TB; ++t) {
            const gxi::BlockQ8_1& bk = bq0[t * bstride];
            const uint4 qx0 = *(const uint4*)(bk.qs + 0);
            const uint4 qx1 = *(const uint4*)(bk.qs + 16);
            int a0 = gxi::sdot4(w[0], (int)qx0.x, 0);
            a0 = gxi::sdot4(w[1], (int)qx0.y, a0);
            a0 = gxi::sdot4(w[2], (int)qx0.z, a0);
            a0 = gxi::sdot4(w[3], (int)qx0.w, a0);
            int a1 = gxi::sdot4(w[4], (int)qx1.x, 0);
            a1 = gxi::sdot4(w[5], (int)qx1.y, a1);
            a1 = gxi::sdot4(w[6], (int)qx1.z, a1);
            a1 = gxi::sdot4(w[7], (int)qx1.w, a1);
            acc[t] = fmaf(dsx * bk.d, (float)a0 - 32.0f * bk.sy0, acc[t]);
            acc[t] = fmaf(dsy * bk.d, (float)a1 - 32.0f * bk.sy1, acc[t]);
        }
    }
}


template <int DM16, int TB>
__global__ void k_gemv_compact_b(const void* __restrict__ Wq, const void* __restrict__ Wdm,
                                 const float* __restrict__ x, float* __restrict__ y,
                                 int64_t M, int64_t K, int64_t xstride, int64_t ystride,
                                 int coop = 0) {
    GX_KACQ();
    extern __shared__ __align__(16) char bq_raw[];
    gxi::BlockQ8_1* bq = (gxi::BlockQ8_1*)bq_raw;   // TB * 32 blocks
    const int lane = (int)(threadIdx.x & 31u);
    const int wid = (int)(threadIdx.x >> 5);
    const int64_t row = (int64_t)blockIdx.x * 8 + wid;
    const int64_t nb = K >> 5;
    const bool valid = (row < M);
    float acc[TB];
#pragma unroll
    for (int t = 0; t < TB; ++t) acc[t] = 0.0f;
    for (int64_t b0 = 0; b0 < nb; b0 += 32) {
        const int nbw = (int)((nb - b0) < 32 ? (nb - b0) : 32);
        __syncthreads();
        if (coop) {
            const int nw = (int)(blockDim.x >> 5);
            for (int i = wid; i < TB * nbw; i += nw) {
                const int t = i / nbw, bl = i - t * nbw;
                gxi::ibq_make_warp(x + (int64_t)t * xstride + ((b0 + bl) << 5),
                                   bq + t * 32 + bl, lane);
            }
        } else {
            for (int i = (int)threadIdx.x; i < TB * nbw; i += (int)blockDim.x) {
                const int t = i / nbw, bl = i - t * nbw;
                gxi::ibq_make(x + (int64_t)t * xstride + ((b0 + bl) << 5), bq + t * 32 + bl);
            }
        }
        __syncthreads();
        if (valid) {
            for (int64_t b = b0 + lane; b < b0 + nbw; b += 32)
                compact_b_dot1<DM16, TB>(Wq, Wdm, bq + (int)(b - b0), 32, row, b, nb, M, K, acc);
        }
    }
    if (valid) {
#pragma unroll
        for (int t = 0; t < TB; ++t) {
            acc[t] = gxi::warp_red(acc[t]);
            if (lane == 0) y[(int64_t)t * ystride + row] = acc[t];
        }
    }
}

template <int DM16, int TB>
__global__ void k_gemv_swiglu_compact_b(const void* __restrict__ Wg, const void* __restrict__ Dg,
                                        const void* __restrict__ Wu, const void* __restrict__ Du,
                                        const float* __restrict__ x, float* __restrict__ out,
                                        int64_t M, int64_t K, int64_t xstride, int64_t ystride,
                                        int coop = 1) {
    GX_KACQ();
    extern __shared__ __align__(16) char bq_raw[];
    gxi::BlockQ8_1* bq = (gxi::BlockQ8_1*)bq_raw;   // TB * 32 blocks
    const int lane = (int)(threadIdx.x & 31u);
    const int wp = (int)(threadIdx.x >> 5);
    const int64_t row = (int64_t)(blockIdx.x * 8 + wp);
    const bool valid = (row < M);
    const int64_t nb = K >> 5;
    float ag[TB], au[TB];
#pragma unroll
    for (int tt = 0; tt < TB; ++tt) { ag[tt] = 0.0f; au[tt] = 0.0f; }
    for (int64_t b0 = 0; b0 < nb; b0 += 32) {
        const int nbw = (int)((nb - b0) < 32 ? (nb - b0) : 32);
        __syncthreads();
        if (coop) {
            const int nw = (int)(blockDim.x >> 5);
            for (int i = wp; i < TB * nbw; i += nw) {
                const int tt = i / nbw, bl = i - tt * nbw;
                gxi::ibq_make_warp(x + (int64_t)tt * xstride + ((b0 + bl) << 5), bq + tt * 32 + bl,
                                   lane);
            }
        } else {
            for (int i = (int)threadIdx.x; i < TB * nbw; i += (int)blockDim.x) {
                const int tt = i / nbw, bl = i - tt * nbw;
                gxi::ibq_make(x + (int64_t)tt * xstride + ((b0 + bl) << 5), bq + tt * 32 + bl);
            }
        }
        __syncthreads();
        if (valid) {
            for (int64_t b = b0 + lane; b < b0 + nbw; b += 32) {
                const int bl = (int)(b - b0);
                compact_b_dot1<DM16, TB>(Wg, Dg, bq + bl, 32, row, b, nb, M, K, ag);
                compact_b_dot1<DM16, TB>(Wu, Du, bq + bl, 32, row, b, nb, M, K, au);
            }
        }
    }
    if (valid) {
#pragma unroll
        for (int tt = 0; tt < TB; ++tt) {
            ag[tt] = gxi::warp_red(ag[tt]);
            au[tt] = gxi::warp_red(au[tt]);
            if (lane == 0) out[(size_t)tt * ystride + row] = silu_f(ag[tt]) * au[tt];
        }
    }
}

template <int DM16, int TB>
__global__ void k_gemv_comb_compact_b(const void* __restrict__ W, const void* __restrict__ D,
                                      const float* __restrict__ x, float* __restrict__ out,
                                      const float* __restrict__ routed,
                                      const float* __restrict__ shg, int64_t M, int64_t K,
                                      int64_t xstride, int64_t ystride, int coop = 1) {
    GX_KACQ();
    extern __shared__ __align__(16) char bq_raw[];
    gxi::BlockQ8_1* bq = (gxi::BlockQ8_1*)bq_raw;   // TB * nb blocks (nb = 20 for K=640)
    const int64_t nb = K >> 5;
    if (coop) {
        const int nw = (int)(blockDim.x >> 5);
        for (int64_t b = (int64_t)(threadIdx.x >> 5); b < nb * TB; b += nw) {
            const int64_t tt = b / nb;
            gxi::ibq_make_warp(x + tt * xstride + (b - tt * nb) * 32, bq + b,
                               (int)(threadIdx.x & 31));
        }
    } else {
        for (int64_t b = (int64_t)threadIdx.x; b < nb * TB; b += (int64_t)blockDim.x) {
            const int64_t tt = b / nb;
            gxi::ibq_make(x + tt * xstride + (b - tt * nb) * 32, bq + b);
        }
    }
    __syncthreads();
    const int lane = (int)(threadIdx.x & 31u);
    const int wp = (int)(threadIdx.x >> 5);
    const int64_t row = (int64_t)(blockIdx.x * 8 + wp);
    if (row >= M) return;
    float acc[TB];
#pragma unroll
    for (int tt = 0; tt < TB; ++tt) acc[tt] = 0.0f;
    for (int64_t b = lane; b < nb; b += 32)
        compact_b_dot1<DM16, TB>(W, D, bq + b, (int)nb, row, b, nb, M, K, acc);
#pragma unroll
    for (int tt = 0; tt < TB; ++tt) {
        acc[tt] = gxi::warp_red(acc[tt]);
        if (lane == 0)
            out[(size_t)tt * ystride + row] =
                routed[(size_t)tt * kEmbd + row] + (kShScale * shg[tt]) * acc[tt];
    }
}

template <int TB>
static inline bool tq8_b_tb(const I8Mat& m, const float* x, float* y, int64_t M, int64_t K,
                            int64_t xstride, int64_t ystride, hipStream_t s) {
    if (!m.q || !m.dm) return false;
    if ((K & 63) != 0) return false;
    if (m.dm16 == 3) {
        const size_t smem = (size_t)TB * 512u * sizeof(float);
        k_gemv_q2soa_b<TB><<<grd(M, 8), 256, smem, s>>>((const uint8_t*)m.q, x, y, M, K, xstride,
                                                        ystride);
    } else if (m.dm16 == 2) {
        const size_t smem = (size_t)TB * 32u * sizeof(gxi::BlockQ8_1);
        k_gemv_n4soa_b<TB><<<grd(M, 8), 256, smem, s>>>((const uint8_t*)m.q, m.dm, x, y, M, K,
                                                        xstride, ystride, (gx::s1_mask() & 2) ? 1 : 0);
    } else if (m.dm16 >= 4) {   // 44.32: compact blobs MUST be decoded by the compact kernels
        const size_t smem = (size_t)TB * 32u * sizeof(gxi::BlockQ8_1);
        const int cf = (gx::s1_mask() & 2) ? 1 : 0;
        if (m.dm16 == 4)
            k_gemv_compact_b<4, TB><<<grd(M, 8), 256, smem, s>>>((const uint8_t*)m.q, m.dm, x, y,
                                                                 M, K, xstride, ystride, cf);
        else if (m.dm16 == 5)
            k_gemv_compact_b<5, TB><<<grd(M, 8), 256, smem, s>>>((const uint8_t*)m.q, m.dm, x, y,
                                                                 M, K, xstride, ystride, cf);
        else if (m.dm16 == 6)
            k_gemv_compact_b<6, TB><<<grd(M, 8), 256, smem, s>>>((const uint8_t*)m.q, m.dm, x, y,
                                                                 M, K, xstride, ystride, cf);
        else if (m.dm16 == 7)
            k_gemv_compact_b<7, TB><<<grd(M, 8), 256, smem, s>>>((const uint8_t*)m.q, m.dm, x, y,
                                                                 M, K, xstride, ystride, cf);
        else if (m.dm16 == 8)
            k_gemv_compact_b<8, TB><<<grd(M, 8), 256, smem, s>>>((const uint8_t*)m.q, m.dm, x, y,
                                                                 M, K, xstride, ystride, cf);
        else if (m.dm16 == 10)
            k_gemv_compact_b<10, TB><<<grd(M, 8), 256, smem, s>>>((const uint8_t*)m.q, m.dm, x, y,
                                                                  M, K, xstride, ystride, cf);
        else
            k_gemv_compact_b<9, TB><<<grd(M, 8), 256, smem, s>>>((const uint8_t*)m.q, m.dm, x, y,
                                                                 M, K, xstride, ystride, cf);
    } else {
        const size_t smem = (size_t)TB * 16u * sizeof(gxi::BlockQ8_1);
        if (m.dm16 == 1)
            k_gemv_i8soa_b<1, TB><<<grd(M, 8), 256, smem, s>>>(m.q, m.dm, x, y, M, K, xstride,
                                                               ystride, (gx::s1_mask() & 2) ? 1 : 0);
        else
            k_gemv_i8soa_b<0, TB><<<grd(M, 8), 256, smem, s>>>(m.q, m.dm, x, y, M, K, xstride,
                                                               ystride, (gx::s1_mask() & 2) ? 1 : 0);
    }
    return hipSuccess == hipGetLastError();
}

static inline bool tq8_b(const I8Mat& m, const float* x, float* y, int64_t M, int64_t K, int T,
                         int64_t xstride, int64_t ystride, hipStream_t s) {
    if (bt_seq_mode()) {
        for (int tt = 0; tt < T; ++tt)
            if (!tq8(m, x + (size_t)tt * xstride, y + (size_t)tt * ystride, M, K, s, "btseq"))
                return false;
        return true;
    }
    if (T == 1) return tq8(m, x, y, M, K, s, "bt1");
    if (T > 8) {
        return tq8_b(m, x, y, M, K, 8, xstride, ystride, s) &&
               tq8_b(m, x + (size_t)8 * xstride, y + (size_t)8 * ystride, M, K, T - 8, xstride, ystride, s);
    }
    switch (T) {
        case 2: return tq8_b_tb<2>(m, x, y, M, K, xstride, ystride, s);
        case 3: return tq8_b_tb<3>(m, x, y, M, K, xstride, ystride, s);
        case 4: return tq8_b_tb<4>(m, x, y, M, K, xstride, ystride, s);
        case 5: return tq8_b_tb<5>(m, x, y, M, K, xstride, ystride, s);
        case 6: return tq8_b_tb<6>(m, x, y, M, K, xstride, ystride, s);
        case 7: return tq8_b_tb<7>(m, x, y, M, K, xstride, ystride, s);
        case 8: return tq8_b_tb<8>(m, x, y, M, K, xstride, ystride, s);
        default: return false;
    }
}

// ---------------------------------------------------------------- §44.28 single-walk batched HC
// Covers EVERY --hc-quant mode (8 = Q8_0 SoA default, 4 = Q4_0 SoA, 0 = BF16, and i8soa >= 3).
// Every weight matrix (hc_down [320x10240], hc_up [10240x320]) is streamed ONCE across all T tokens
// with exact T=1 arithmetic order => 0-ULP bit-exact for Q8_0 / Q4_0 / i8soa >= 3.

// Per-stream RMSNorm for all T tokens in one launch: grid = (kHc, T), 256 threads.
// Bit-identical to k_hc_rms.
__global__ void k_hc_rms_b(const float* __restrict__ R_t, const float* __restrict__ gamma,
                           float* __restrict__ xn_t, float* __restrict__ rs_t,
                           gxi::BlockQ8_1* __restrict__ xn_q8_t = nullptr) {
    GX_KACQ();
    const int c = (int)blockIdx.x;
    const int t = (int)blockIdx.y;
    const float* xs = R_t + (size_t)t * kD + (size_t)c * kEmbd;
    float* os = xn_t + (size_t)t * kD + (size_t)c * kEmbd;
    float ss = 0.0f;
#pragma unroll 4
    for (int i = (int)threadIdx.x; i < kEmbd; i += (int)blockDim.x) ss = fmaf(xs[i], xs[i], ss);
    ss = block_red(ss);
    __shared__ float r;
    if (threadIdx.x == 0) {
        r = rsqrtf(ss / (float)kEmbd + kRmsEps);
        if (rs_t) rs_t[(size_t)t * kHc + c] = r;
    }
    __syncthreads();
    const int lane = (int)(threadIdx.x & 31u);
#pragma unroll 4
    for (int i = (int)threadIdx.x; i < kEmbd; i += (int)blockDim.x) {
        const float xv = xs[i] * r * gamma[(size_t)c * kEmbd + i];
        os[i] = xv;
        if (xn_q8_t)
            gxi::ibq_make_reg_warp(
                xv, xn_q8_t + ((int64_t)t * (kD >> 5) + (int64_t)c * (kEmbd >> 5) + (i >> 5)), lane);
    }
}

// Single-walk Q8_0 SoA hc_down [kLR][kD] + silu(dot * 0.25f) -> lo_t[TB][kLR].
// Grid = kLR (320 blocks), 256 threads (8 warps).  Bit-identical to k_hc_down_q8.
template <int TB>
__global__ void k_hc_down_q8_b(const float* __restrict__ xn_t, const void* __restrict__ mat,
                               float* __restrict__ lo_t) {
    GX_KACQ();
    __shared__ float part[TB][8];
    const int row = (int)blockIdx.x;
    const int warp = (int)(threadIdx.x >> 5);
    const int lane = (int)(threadIdx.x & 31u);
    const uint8_t* codes = (const uint8_t*)mat;
    const uint16_t* scales = (const uint16_t*)(codes + (size_t)kLR * (size_t)kD);
    const uint8_t* crow = codes + (size_t)row * (size_t)kD;
    const uint16_t* srow = scales + (size_t)row * (size_t)(kD / 32);
    const int bb0 = lane >> 2;
    const int q = lane & 3;
    float s[TB];
#pragma unroll
    for (int t = 0; t < TB; ++t) s[t] = 0.0f;
    for (int it = 0; it < (kD / 8) / 256; ++it) {
        const int base = warp * (kD / 8) + it * 256;
        const int b = (base >> 5) + bb0;
        const int v0 = base + 32 * bb0 + 8 * q;
        const uint2 w = *(const uint2*)(crow + (size_t)b * 32u + (size_t)q * 8u);
        const float d = h2f(srow[b]);
        const float w0 = d * (float)(int8_t)(w.x & 0xFFu);
        const float w1 = d * (float)(int8_t)((w.x >> 8) & 0xFFu);
        const float w2 = d * (float)(int8_t)((w.x >> 16) & 0xFFu);
        const float w3 = d * (float)(int8_t)((w.x >> 24) & 0xFFu);
        const float w4 = d * (float)(int8_t)(w.y & 0xFFu);
        const float w5 = d * (float)(int8_t)((w.y >> 8) & 0xFFu);
        const float w6 = d * (float)(int8_t)((w.y >> 16) & 0xFFu);
        const float w7 = d * (float)(int8_t)((w.y >> 24) & 0xFFu);
#pragma unroll
        for (int t = 0; t < TB; ++t) {
            const float* xp = xn_t + (size_t)t * kD + (size_t)v0;
            const float4 xa = *(const float4*)xp;
            const float4 xb = *(const float4*)(xp + 4);
            float st = s[t];
            st = fmaf(w0, xa.x, st);
            st = fmaf(w1, xa.y, st);
            st = fmaf(w2, xa.z, st);
            st = fmaf(w3, xa.w, st);
            st = fmaf(w4, xb.x, st);
            st = fmaf(w5, xb.y, st);
            st = fmaf(w6, xb.z, st);
            st = fmaf(w7, xb.w, st);
            s[t] = st;
        }
    }
#pragma unroll
    for (int t = 0; t < TB; ++t) {
        const float vr = warp_red(s[t]);
        if (lane == 0) part[t][warp] = vr;
    }
    __syncthreads();
    if ((int)threadIdx.x < TB) {
        const int t = (int)threadIdx.x;
        float acc = part[t][0];
#pragma unroll
        for (int i = 1; i < 8; ++i) acc += part[t][i];
        lo_t[(size_t)t * kLR + row] = silu_f(acc * 0.25f);
    }
}

// Single-walk Q8_0 SoA hc_up [kD][kLR] -> gate_t[TB][kD], lo_t staged in LDS.
// Grid = kD / 24 + 1 (427 blocks), 256 threads.  Bit-identical to k_hc_up_q8.
template <int TB>
__global__ void k_hc_up_q8_b(const float* __restrict__ lo_t, const void* __restrict__ mat,
                             float* __restrict__ gate_t) {
    GX_KACQ();
    extern __shared__ __align__(16) char up_smem[];
    float* lo_s = (float*)up_smem;                 // [TB][kLR]
    float* red = lo_s + (size_t)TB * kLR;          // [TB][8 * 32]
    const int tid = (int)threadIdx.x;
    for (int i = tid; i < TB * kLR; i += (int)blockDim.x) lo_s[i] = lo_t[i];
    __syncthreads();
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int rr = lane / 10, b = lane % 10;
    const int64_t r = (int64_t)(blockIdx.x * 8 + warp) * 3 + rr;
    float s[TB];
#pragma unroll
    for (int t = 0; t < TB; ++t) s[t] = 0.0f;
    if (lane < 30 && r < kD) {
        const uint8_t* codes = (const uint8_t*)mat;
        const uint16_t* scales = (const uint16_t*)(codes + (size_t)kD * (size_t)kLR);
        const uint8_t* cp = codes + (size_t)r * (size_t)kLR + (size_t)b * 32u;
        const uint4 c0 = *(const uint4*)cp;
        const uint4 c1 = *(const uint4*)(cp + 16);
        const uint32_t cw[8] = {c0.x, c0.y, c0.z, c0.w, c1.x, c1.y, c1.z, c1.w};
        const float d = h2f(scales[(size_t)r * (size_t)(kLR / 32) + b]);
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const uint32_t w = cw[k];
            const float w0 = d * (float)(int8_t)(w & 0xFFu);
            const float w1 = d * (float)(int8_t)((w >> 8) & 0xFFu);
            const float w2 = d * (float)(int8_t)((w >> 16) & 0xFFu);
            const float w3 = d * (float)(int8_t)((w >> 24) & 0xFFu);
#pragma unroll
            for (int t = 0; t < TB; ++t) {
                const float4 xv = *(const float4*)(lo_s + (size_t)t * kLR + b * 32 + k * 4);
                float st = s[t];
                st = fmaf(w0, xv.x, st);
                st = fmaf(w1, xv.y, st);
                st = fmaf(w2, xv.z, st);
                st = fmaf(w3, xv.w, st);
                s[t] = st;
            }
        }
    }
#pragma unroll
    for (int t = 0; t < TB; ++t) red[(t * 8 + warp) * 32 + lane] = s[t];
    __syncthreads();
    for (int idx = tid; idx < TB * 24; idx += (int)blockDim.x) {
        const int t = idx / 24;
        const int r24 = idx - t * 24;
        const int w = r24 / 3, q = r24 % 3;
        const int64_t rq = (int64_t)(blockIdx.x * 8 + w) * 3 + q;
        if (rq < kD) {
            const float* rp = red + (t * 8 + w) * 32 + q * 10;
            float acc = 0.0f;
#pragma unroll
            for (int i = 0; i < 10; ++i) acc += rp[i];
            gate_t[(size_t)t * kD + rq] = acc;
        }
    }
}

// Single-walk Q4_0 SoA hc_down / hc_up (for --hc-quant 4).  Bit-identical to k_hc_{down,up}_q4.
template <int TB>
__global__ void k_hc_down_q4_b(const float* __restrict__ xn_t, const void* __restrict__ mat,
                               float* __restrict__ lo_t) {
    GX_KACQ();
    __shared__ float part[TB][8];
    const int row = (int)blockIdx.x;
    const int warp = (int)(threadIdx.x >> 5);
    const int lane = (int)(threadIdx.x & 31u);
    const uint8_t* codes = (const uint8_t*)mat;
    const uint16_t* scales = (const uint16_t*)(codes + (size_t)kLR * (size_t)(kD / 2));
    const uint8_t* crow = codes + (size_t)row * (size_t)(kD / 2);
    const uint16_t* srow = scales + (size_t)row * (size_t)(kD / 32);
    const int bb0 = lane >> 2;
    const int q = lane & 3;
    const int sh = (q >> 1) * 4;
    float s[TB];
#pragma unroll
    for (int t = 0; t < TB; ++t) s[t] = 0.0f;
    for (int it = 0; it < (kD / 8) / 256; ++it) {
        const int base = warp * (kD / 8) + it * 256;
        const int b = (base >> 5) + bb0;
        const int v0 = base + 32 * bb0 + ((q & 1) << 3) + ((q >> 1) << 4);
        const uint2 w = *(const uint2*)(crow + (size_t)b * 16u + (size_t)(q & 1) * 8u);
        const float d = h2f(srow[b]);
        const float w0 = d * (float)((int)((w.x >> sh) & 0xFu) - 8);
        const float w1 = d * (float)((int)((w.x >> (sh + 8)) & 0xFu) - 8);
        const float w2 = d * (float)((int)((w.x >> (sh + 16)) & 0xFu) - 8);
        const float w3 = d * (float)((int)((w.x >> (sh + 24)) & 0xFu) - 8);
        const float w4 = d * (float)((int)((w.y >> sh) & 0xFu) - 8);
        const float w5 = d * (float)((int)((w.y >> (sh + 8)) & 0xFu) - 8);
        const float w6 = d * (float)((int)((w.y >> (sh + 16)) & 0xFu) - 8);
        const float w7 = d * (float)((int)((w.y >> (sh + 24)) & 0xFu) - 8);
#pragma unroll
        for (int t = 0; t < TB; ++t) {
            const float* xp = xn_t + (size_t)t * kD + (size_t)v0;
            const float4 xa = *(const float4*)xp;
            const float4 xb = *(const float4*)(xp + 4);
            float st = s[t];
            st = fmaf(w0, xa.x, st);
            st = fmaf(w1, xa.y, st);
            st = fmaf(w2, xa.z, st);
            st = fmaf(w3, xa.w, st);
            st = fmaf(w4, xb.x, st);
            st = fmaf(w5, xb.y, st);
            st = fmaf(w6, xb.z, st);
            st = fmaf(w7, xb.w, st);
            s[t] = st;
        }
    }
#pragma unroll
    for (int t = 0; t < TB; ++t) {
        const float vr = warp_red(s[t]);
        if (lane == 0) part[t][warp] = vr;
    }
    __syncthreads();
    if ((int)threadIdx.x < TB) {
        const int t = (int)threadIdx.x;
        float acc = part[t][0];
#pragma unroll
        for (int i = 1; i < 8; ++i) acc += part[t][i];
        lo_t[(size_t)t * kLR + row] = silu_f(acc * 0.25f);
    }
}

template <int TB>
__global__ void k_hc_up_q4_b(const float* __restrict__ lo_t, const void* __restrict__ mat,
                             float* __restrict__ gate_t) {
    GX_KACQ();
    extern __shared__ __align__(16) char up_smem[];
    float* lo_s = (float*)up_smem;
    float* red = lo_s + (size_t)TB * kLR;
    const int tid = (int)threadIdx.x;
    for (int i = tid; i < TB * kLR; i += (int)blockDim.x) lo_s[i] = lo_t[i];
    __syncthreads();
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int rr = lane / 10, b = lane % 10;
    const int64_t r = (int64_t)(blockIdx.x * 8 + warp) * 3 + rr;
    float s[TB];
#pragma unroll
    for (int t = 0; t < TB; ++t) s[t] = 0.0f;
    if (lane < 30 && r < kD) {
        const uint8_t* codes = (const uint8_t*)mat;
        const uint16_t* scales = (const uint16_t*)(codes + (size_t)kD * (size_t)(kLR / 2));
        const uint4 w = *(const uint4*)(codes + (size_t)r * (size_t)(kLR / 2) + (size_t)b * 16u);
        const float d = h2f(scales[(size_t)r * (size_t)(kLR / 32) + b]);
        const uint32_t wv[4] = {w.x, w.y, w.z, w.w};
#pragma unroll
        for (int k = 0; k < 4; ++k) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float w0 = d * (float)((int)((wv[k] >> (8 * j)) & 0xFu) - 8);
                const float w1 = d * (float)((int)((wv[k] >> (8 * j + 4)) & 0xFu) - 8);
#pragma unroll
                for (int t = 0; t < TB; ++t) {
                    const float* xp = lo_s + (size_t)t * kLR + b * 32;
                    s[t] = fmaf(w0, xp[k * 4 + j], s[t]);
                    s[t] = fmaf(w1, xp[16 + k * 4 + j], s[t]);
                }
            }
        }
    }
#pragma unroll
    for (int t = 0; t < TB; ++t) red[(t * 8 + warp) * 32 + lane] = s[t];
    __syncthreads();
    for (int idx = tid; idx < TB * 24; idx += (int)blockDim.x) {
        const int t = idx / 24;
        const int r24 = idx - t * 24;
        const int w = r24 / 3, q = r24 % 3;
        const int64_t rq = (int64_t)(blockIdx.x * 8 + w) * 3 + q;
        if (rq < kD) {
            const float* rp = red + (t * 8 + w) * 32 + q * 10;
            float acc = 0.0f;
#pragma unroll
            for (int i = 0; i < 10; ++i) acc += rp[i];
            gate_t[(size_t)t * kD + rq] = acc;
        }
    }
}

// Single-walk BF16 hc_down [kLR][kD] + silu(dot * 0.25f) -> lo_t[TB][kLR].
// 2 rows/block x 4 warps/row (grid = kLR / 2 = 160 blocks, 256 threads): 0-ULP bit-identical
// to k_hc_read_fused phase B (4 quarters of 320 uint4s per row).
// Used by BOTH --hc-quant 0 (layer HC) and tp2_head_b (output_hc_down).
template <int TB>
__global__ void k_hc_down_bf16_b(const float* __restrict__ xn_t, const uint16_t* __restrict__ W,
                                 float* __restrict__ lo_t) {
    GX_KACQ();
    __shared__ float pb[TB][8];
    const int tid = (int)threadIdx.x;
    const int lw = tid >> 5;
    const int lane = tid & 31;
    const int part = lw & 3;
    const int row = (int)blockIdx.x * 2 + (lw >> 2);
    const uint4* rp = (const uint4*)(W + (size_t)row * kD);
    const int q4 = (kD / 4) / 8;   // 320 uint4 per quarter (2560 elements)
    const int base = part * q4;
    float s[TB];
#pragma unroll
    for (int t = 0; t < TB; ++t) s[t] = 0.0f;
    for (int i = base + lane; i < base + q4; i += 32) {
        const uint4 v = rp[i];
        const float w0 = bf2f((uint16_t)(v.x & 0xFFFFu));
        const float w1 = bf2f((uint16_t)(v.x >> 16));
        const float w2 = bf2f((uint16_t)(v.y & 0xFFFFu));
        const float w3 = bf2f((uint16_t)(v.y >> 16));
        const float w4 = bf2f((uint16_t)(v.z & 0xFFFFu));
        const float w5 = bf2f((uint16_t)(v.z >> 16));
        const float w6 = bf2f((uint16_t)(v.w & 0xFFFFu));
        const float w7 = bf2f((uint16_t)(v.w >> 16));
        const size_t xoff = (size_t)i * 8u;
#pragma unroll
        for (int t = 0; t < TB; ++t) {
            const float* xp = xn_t + (size_t)t * kD + xoff;
            const float4 xa = *(const float4*)xp;
            const float4 xb = *(const float4*)(xp + 4);
            float st = s[t];
            st = fmaf(w0, xa.x, st);
            st = fmaf(w1, xa.y, st);
            st = fmaf(w2, xa.z, st);
            st = fmaf(w3, xa.w, st);
            st = fmaf(w4, xb.x, st);
            st = fmaf(w5, xb.y, st);
            st = fmaf(w6, xb.z, st);
            st = fmaf(w7, xb.w, st);
            s[t] = st;
        }
    }
#pragma unroll
    for (int t = 0; t < TB; ++t) {
        const float vr = warp_red(s[t]);
        if (lane == 0) pb[t][lw] = vr;
    }
    __syncthreads();
    if (tid < 2 * TB) {
        const int t = tid >> 1;
        const int r = tid & 1;
        const int r2 = (int)blockIdx.x * 2 + r;
        const float acc = pb[t][r * 4] + pb[t][r * 4 + 1] + pb[t][r * 4 + 2] + pb[t][r * 4 + 3];
        lo_t[(size_t)t * kLR + r2] = silu_f(acc * 0.25f);
    }
}

// Single-walk BF16 hc_up [kD][kLR] -> gate_t[TB][kD], lo_t staged in LDS.
// Used by BOTH --hc-quant 0 (layer HC) and tp2_head_b (output_hc_up).
template <int TB>
__global__ void k_hc_up_bf16_b(const float* __restrict__ lo_t, const uint16_t* __restrict__ W,
                               float* __restrict__ gate_t) {
    GX_KACQ();
    extern __shared__ __align__(16) char up_smem[];
    float* lo_s = (float*)up_smem;   // [TB][kLR]
    const int tid = (int)threadIdx.x;
    for (int i = tid; i < TB * kLR; i += (int)blockDim.x) lo_s[i] = lo_t[i];
    __syncthreads();
    const int lane = tid & 31;
    const int wid = tid >> 5;
    const int64_t row = (int64_t)blockIdx.x * 8 + wid;
    if (row >= kD) return;
    const uint4* rp = (const uint4*)(W + (size_t)row * kLR);
    float s[TB];
#pragma unroll
    for (int t = 0; t < TB; ++t) s[t] = 0.0f;
    for (int i = lane; i < kLR / 8; i += 32) {
        const uint4 v = rp[i];
        const float w0 = bf2f((uint16_t)(v.x & 0xFFFFu));
        const float w1 = bf2f((uint16_t)(v.x >> 16));
        const float w2 = bf2f((uint16_t)(v.y & 0xFFFFu));
        const float w3 = bf2f((uint16_t)(v.y >> 16));
        const float w4 = bf2f((uint16_t)(v.z & 0xFFFFu));
        const float w5 = bf2f((uint16_t)(v.z >> 16));
        const float w6 = bf2f((uint16_t)(v.w & 0xFFFFu));
        const float w7 = bf2f((uint16_t)(v.w >> 16));
#pragma unroll
        for (int t = 0; t < TB; ++t) {
            const float* xp = lo_s + (size_t)t * kLR + (size_t)i * 8u;
            const float4 xa = *(const float4*)xp;
            const float4 xb = *(const float4*)(xp + 4);
            float st = s[t];
            st = fmaf(w0, xa.x, st);
            st = fmaf(w1, xa.y, st);
            st = fmaf(w2, xa.z, st);
            st = fmaf(w3, xa.w, st);
            st = fmaf(w4, xb.x, st);
            st = fmaf(w5, xb.y, st);
            st = fmaf(w6, xb.z, st);
            st = fmaf(w7, xb.w, st);
            s[t] = st;
        }
    }
#pragma unroll
    for (int t = 0; t < TB; ++t) {
        const float vr = warp_red(s[t]);
        if (lane == 0) gate_t[(size_t)t * kD + row] = vr;
    }
}

// Batched k_hc_tail: grid = (kEmbd/128 + kHc, T), block = 128 (hcq != 0, bit-identical to k_hc_tail)
// or 256 (hcq == 0, bit-identical to k_hc_read_fused phase D).
__global__ void k_hc_tail_b(const float* __restrict__ R_t, const float* __restrict__ nrm,
                            const uint16_t* __restrict__ injw, const float* __restrict__ xn_t,
                            const float* __restrict__ rs_t, const float* __restrict__ gate_t,
                            float* __restrict__ mixed_t, float* __restrict__ inj_t) {
    GX_KACQ();
    const int nb = kEmbd / 128;   // 20 blocks of mixed, then kHc of inject
    const int bx = (int)blockIdx.x;
    const int t = (int)blockIdx.y;
    const int tid = (int)threadIdx.x;
    const int nthr = (int)blockDim.x;
    if (bx < nb) {
        if (tid < 128) {
            const float* xnt = xn_t + (size_t)t * kD;
            const float* gtt = gate_t + (size_t)t * kD;
            float* mxt = mixed_t + (size_t)t * kEmbd;
            const int d = bx * 128 + tid;
            float m = 0.0f;
#pragma unroll
            for (int c = 0; c < kHc; ++c) {
                const int i = c * kEmbd + d;
                m += xnt[i] * sigm_f(gtt[i]);
            }
            mxt[d] = 0.25f * m;
        }
    } else {
        const int c = bx - nb;
        const uint16_t* row = injw + (size_t)c * kD;
        const float* Rt = R_t + (size_t)t * kD;
        const float* rst = rs_t + (size_t)t * kHc;
        int i = tid;
        int st = i / kEmbd;
        int lim = (st + 1) * kEmbd;
        float s = 0.0f;
#pragma unroll 4
        for (; i < kD; i += nthr) {
            if (i >= lim) { ++st; lim += kEmbd; }
            const float xn = Rt[i] * rst[st] * nrm[i];
            s = fmaf(bf2f(row[i]), xn, s);
        }
        s = block_red(s);
        if (tid == 0) inj_t[(size_t)t * kHc + c] = s;
    }
}

// §44.20 C1 helpers (for --hc-quant 0 with i8soa >= 3)
__global__ void k_hc_norm_inj_b(int T, const float* R_t, const float* gamma, const uint16_t* injw,
                                float* xn_t, float* rs_t, float* inj_t) {
    GX_KACQ();
    const int t = (int)blockIdx.x;
    const int tid = (int)threadIdx.x;
    const int nthr = (int)blockDim.x;
    float* xn = xn_t + (size_t)t * kD;
    const float* R = R_t + (size_t)t * kD;
    __shared__ float sh_r;
    for (int c = 0; c < kHc; ++c) {
        const float* xs = R + (size_t)c * kEmbd;
        float ss = 0.0f;
#pragma unroll 4
        for (int i = tid; i < kEmbd; i += nthr) ss = fmaf(xs[i], xs[i], ss);
        ss = block_red(ss);
        if (tid == 0) sh_r = rsqrtf(ss / (float)kEmbd + kRmsEps);
        __syncthreads();
        const float r = sh_r;
        if (tid == 0) rs_t[t * kHc + c] = r;
#pragma unroll 4
        for (int i = tid; i < kEmbd; i += nthr)
            xn[(size_t)c * kEmbd + i] = xs[i] * r * gamma[(size_t)c * kEmbd + i];
        __syncthreads();
    }
    for (int c = 0; c < kHc; ++c) {
        const uint16_t* row = injw + (size_t)c * kD;
        float s = 0.0f;
#pragma unroll 4
        for (int i = tid; i < kD; i += nthr) s = fmaf(bf2f(row[i]), xn[i], s);
        s = block_red(s);
        if (tid == 0) inj_t[t * kHc + c] = s;
    }
}

__global__ void k_hc_lo_epi_b(int n, float* lo) {
    GX_KACQ();
    const int i = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (i < n) lo[i] = silu_f(lo[i] * 0.25f);
}

__global__ void k_hc_up_b(int T, const int8_t* wq, const float2* wdm, const float* lo_t,
                          float* gate_t, int coop = 1) {
    GX_KACQ();
    extern __shared__ __align__(16) char hc_up_smem[];
    if constexpr (kLR < 32) {
        (void)T; (void)wq; (void)wdm; (void)lo_t; (void)gate_t; (void)coop; (void)hc_up_smem;
        return;
    } else {
    gxi::BlockQ8_1* blq = (gxi::BlockQ8_1*)hc_up_smem;
    constexpr int nb = (kLR >= 32) ? (int)(kLR / 32) : 1;
    const int tid = (int)threadIdx.x;
    const int nthr = (int)blockDim.x;
    const int lane = tid & 31;
    if (coop) {
        const int nw = nthr >> 5;
        for (int b = (tid >> 5); b < T * nb; b += nw) {
            const int tt = b / nb;
            const int bb = b - tt * nb;
            gxi::ibq_make_warp(lo_t + (size_t)tt * kLR + (size_t)bb * 32, blq + b, lane);
        }
    } else {
        for (int b = tid; b < T * nb; b += nthr) {
            const int tt = b / nb;
            const int bb = b - tt * nb;
            gxi::ibq_make(lo_t + (size_t)tt * kLR + (size_t)bb * 32, blq + b);
        }
    }
    __syncthreads();
    const int row = (int)((blockIdx.x * blockDim.x + tid) >> 5);
    if (row >= kD) return;
    const bool hc_on = (lane < (int)(kLR / 16));
    const uint4 hv = hc_on ? *(const uint4*)(wq + (size_t)row * kLR + (size_t)lane * 16)
                           : make_uint4(0u, 0u, 0u, 0u);
    const float2* dmr = wdm + (size_t)row * nb;
    for (int tt = 0; tt < T; ++tt) {
        float a = hc_on ? hc_dot16(hv, blq + (size_t)tt * nb, dmr, lane) : 0.0f;
        a = warp_red(a);
        if (lane == 0) gate_t[(size_t)tt * kD + row] = a;
    }
    }
}

__global__ void k_hc_mix_b(int T, const float* xn_t, const float* gate_t, float* mixed_t) {
    GX_KACQ();
    const int dd = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (dd >= kEmbd) return;
    for (int t = 0; t < T; ++t) {
        const float* xnt = xn_t + (size_t)t * kD;
        const float* gtt = gate_t + (size_t)t * kD;
        float m = 0.0f;
#pragma unroll
        for (int c = 0; c < kHc; ++c) {
            const int i = c * kEmbd + dd;
            m += xnt[i] * sigm_f(gtt[i]);
        }
        mixed_t[(size_t)t * kEmbd + dd] = 0.25f * m;
    }
}

// §44.28: 2D grid (grd(kD, 256), T) saturates all 96 CUs instead of 40 blocks.
__global__ void k_hc_write_b(float* __restrict__ R_t, const float* __restrict__ bo_t,
                             const float* __restrict__ inj_t) {
    GX_KACQ();
    const int i = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= kD) return;
    const int t = (int)blockIdx.y;
    const int c = i / kEmbd;
    const int d = i - c * kEmbd;
    R_t[(size_t)t * kD + i] +=
        bo_t[(size_t)t * kEmbd + d] * 2.0f * sigm_f(inj_t[(size_t)t * kHc + c] * 0.25f);
}

// §44.34 bit2: 0-ULP batched single-walk Q8 sdot4 HC (T = 2..TB).  The 32-weight block is loaded
// ONCE and dotted with every token's pre-quantized BlockQ8_1, exactly like the T=1 kernel — so the
// per-token arithmetic order is identical and the batched result is bit-identical to T=1.
template <int TB>
__global__ void k_hc_down_q8_sdot4_b(const gxi::BlockQ8_1* __restrict__ xn_q8_t,
                                     const void* __restrict__ mat, float* __restrict__ lo_t) {
    GX_KACQ();
    __shared__ float part[TB][8];
    const int row = (int)blockIdx.x;
    const int warp = (int)(threadIdx.x >> 5);
    const int lane = (int)(threadIdx.x & 31u);
    const int tid = (int)threadIdx.x;
    const uint8_t* codes = (const uint8_t*)mat;
    const uint16_t* scales = (const uint16_t*)(codes + (size_t)kLR * (size_t)kD);
    const uint8_t* crow = codes + (size_t)row * (size_t)kD;
    const uint16_t* srow = scales + (size_t)row * (size_t)(kD >> 5);
    const int b_beg = warp * 40;
    const int b_end = b_beg + 40;
    float s[TB];
#pragma unroll
    for (int t = 0; t < TB; ++t) s[t] = 0.0f;
    for (int b = b_beg + lane; b < b_end; b += 32) {
        const uint4 w0 = *(const uint4*)(crow + (size_t)b * 32u + 0u);
        const uint4 w1 = *(const uint4*)(crow + (size_t)b * 32u + 16u);
        const float sc = h2f(srow[b]);
#pragma unroll
        for (int t = 0; t < TB; ++t) {
            const gxi::BlockQ8_1& bk = xn_q8_t[(int64_t)t * (kD >> 5) + b];
            const uint4 qx0 = *(const uint4*)(bk.qs + 0);
            const uint4 qx1 = *(const uint4*)(bk.qs + 16);
            int a = gxi::sdot4((int)w0.x, (int)qx0.x, 0);
            a = gxi::sdot4((int)w0.y, (int)qx0.y, a);
            a = gxi::sdot4((int)w0.z, (int)qx0.z, a);
            a = gxi::sdot4((int)w0.w, (int)qx0.w, a);
            a = gxi::sdot4((int)w1.x, (int)qx1.x, a);
            a = gxi::sdot4((int)w1.y, (int)qx1.y, a);
            a = gxi::sdot4((int)w1.z, (int)qx1.z, a);
            a = gxi::sdot4((int)w1.w, (int)qx1.w, a);
            s[t] = fmaf(sc * bk.d, (float)a, s[t]);
        }
    }
#pragma unroll
    for (int t = 0; t < TB; ++t) {
        s[t] = warp_red(s[t]);
        if (lane == 0) part[t][warp] = s[t];
    }
    __syncthreads();
    if (tid < TB) {
        float tot = part[tid][0];
#pragma unroll
        for (int i = 1; i < 8; ++i) tot += part[tid][i];
        lo_t[(size_t)tid * kLR + row] = silu_f(tot * 0.25f);
    }
}

template <int TB>
__global__ void k_hc_up_q8_sdot4_b(const float* __restrict__ lo_t, const void* __restrict__ mat,
                                   float* __restrict__ gate_t) {
    GX_KACQ();
    extern __shared__ __align__(16) char smem_raw[];
    gxi::BlockQ8_1* slo_q8 = (gxi::BlockQ8_1*)smem_raw;   // TB * 10 blocks of kLR=320
    const int warp = (int)(threadIdx.x >> 5);
    const int lane = (int)(threadIdx.x & 31u);
    for (int i = warp; i < TB * 10; i += 8) {
        const int t = i / 10;
        const int b = i - t * 10;
        gxi::ibq_make_warp(lo_t + (size_t)t * kLR + (size_t)b * 32u, slo_q8 + i, lane);
    }
    __syncthreads();
    const uint8_t* codes = (const uint8_t*)mat;
    const uint16_t* scales = (const uint16_t*)(codes + (size_t)kD * (size_t)kLR);
    const int sub = lane >> 4;
    const int hl = lane & 15;
    const int r = ((int)blockIdx.x * 8 + warp) * 2 + sub;
    float s[TB];
#pragma unroll
    for (int t = 0; t < TB; ++t) s[t] = 0.0f;
    if (hl < 10 && r < kD) {
        const uint8_t* cp_ptr = codes + (size_t)r * (size_t)kLR + (size_t)hl * 32u;
        const uint4 w0 = *(const uint4*)(cp_ptr + 0);
        const uint4 w1 = *(const uint4*)(cp_ptr + 16);
        const float sc = h2f(scales[(size_t)r * 10u + (size_t)hl]);
#pragma unroll
        for (int t = 0; t < TB; ++t) {
            const gxi::BlockQ8_1& bk = slo_q8[t * 10 + hl];
            const uint4 qx0 = *(const uint4*)(bk.qs + 0);
            const uint4 qx1 = *(const uint4*)(bk.qs + 16);
            int a = gxi::sdot4((int)w0.x, (int)qx0.x, 0);
            a = gxi::sdot4((int)w0.y, (int)qx0.y, a);
            a = gxi::sdot4((int)w0.z, (int)qx0.z, a);
            a = gxi::sdot4((int)w0.w, (int)qx0.w, a);
            a = gxi::sdot4((int)w1.x, (int)qx1.x, a);
            a = gxi::sdot4((int)w1.y, (int)qx1.y, a);
            a = gxi::sdot4((int)w1.z, (int)qx1.z, a);
            a = gxi::sdot4((int)w1.w, (int)qx1.w, a);
            s[t] = sc * bk.d * (float)a;
        }
    }
#pragma unroll
    for (int t = 0; t < TB; ++t) {
        s[t] += __shfl_down(s[t], 8, 16);
        s[t] += __shfl_down(s[t], 4, 16);
        s[t] += __shfl_down(s[t], 2, 16);
        s[t] += __shfl_down(s[t], 1, 16);
        if (hl == 0 && r < kD) gate_t[(size_t)t * kD + r] = s[t];
    }
}

template <int TB>
static inline void tp2_hc_down_up_tb(int hcq, const void* wdown, const void* wup,
                                     const float* xn_t, float* lo_t, float* gate_t, hipStream_t s,
                                     const gxi::BlockQ8_1* xn_q8_t = nullptr) {
    if (hcq == 8 && (gx::s4_mask() & 4) && xn_q8_t) {
        k_hc_down_q8_sdot4_b<TB><<<kLR, 256, 0, s>>>(xn_q8_t, wdown, lo_t);
        const size_t smem = (size_t)TB * 10u * sizeof(gxi::BlockQ8_1);
        k_hc_up_q8_sdot4_b<TB><<<grd(kD, 16), 256, smem, s>>>(lo_t, wup, gate_t);
    } else if (hcq == 8) {
        k_hc_down_q8_b<TB><<<kLR, 256, 0, s>>>(xn_t, wdown, lo_t);
        const size_t smem = (size_t)TB * (size_t)(kLR + 256) * sizeof(float);
        k_hc_up_q8_b<TB><<<kD / 24 + 1, 256, smem, s>>>(lo_t, wup, gate_t);
    } else if (hcq == 4) {
        k_hc_down_q4_b<TB><<<kLR, 256, 0, s>>>(xn_t, wdown, lo_t);
        const size_t smem = (size_t)TB * (size_t)(kLR + 256) * sizeof(float);
        k_hc_up_q4_b<TB><<<kD / 24 + 1, 256, smem, s>>>(lo_t, wup, gate_t);
    } else {
        k_hc_down_bf16_b<TB><<<kLR / 2, 256, 0, s>>>(xn_t, (const uint16_t*)wdown, lo_t);
        const size_t smem = (size_t)TB * (size_t)kLR * sizeof(float);
        k_hc_up_bf16_b<TB><<<grd(kD, 8), 256, smem, s>>>(lo_t, (const uint16_t*)wup, gate_t);
    }
    GXH(hipGetLastError());
}

// Phase 4 Wave 4J: Batched claim/done 0-ULP HC read + opt-in AcceptMoE router pruning.
#include "kernels/decode_w4j_batch.hip"
// Roadmap v3 Wave D1: 0-ULP verify overhaul (parallel router tail, bank-free hc_up, compile-time-DM16 fused dense,
// producer-epilogue 4-group AR, batched PLE, batched QSA indexer + sparse split-KV).
#include "kernels/decode_d1_batch.hip"
// Roadmap v4 Wave 6B: 0-ULP verify-cliff overhaul (fused HC+q8, zero-LDS pre-quantized dense
// GEMVs, 8-warp zero-LDS fused router, multi-row 2D expert-parallel Q2 MoE + fused combine).
#include "kernels/decode_w6b_batch.hip"
#include "kernels/decode_w7a_iq_nt.hip"
#include "kernels/decode_w7a_df2_nt.hip"

template <typename Spec = gx::ActiveSpec>
static inline void tp2_hc_read_b(Args* Pt, int T, const LayerAddr& A, int site, hipStream_t s,
                                 BatchSpace& S, float* mixed_dst = nullptr, bool need_gate = false,
                                 bool* out_has_q8 = nullptr,
                                 float* host_mixed = nullptr,
                                 bool* out_mirrored = nullptr) {
    if constexpr (Spec::kFamily == gx::ModelFamily::kNemoChonk95B ||
                  Spec::kFamily == gx::ModelFamily::kDeepSeekV41Flash) {
        (void)Pt; (void)T; (void)A; (void)site; (void)s; (void)S;
        (void)mixed_dst; (void)need_gate; (void)host_mixed;
        if (out_has_q8) *out_has_q8 = false;
        if (out_mirrored) *out_mirrored = false;
        return;
    } else {
    if (out_has_q8) *out_has_q8 = false;
    if (out_mirrored) *out_mirrored = false;
    float* mdst = mixed_dst ? mixed_dst : S.mixed;
    if (!bt_seq_mode() && (bt_new_mask() & 1)) {
        if (A.hc_down[site] && A.hc_up[site] && T > kMaxT && T <= S.maxt &&
            !(Pt[0].hc_quant == 0 && Pt[0].i8soa >= 3 && A.hcd8[site].q && A.hcu8[site].q)) {
            bool all_q8 = true;
            int off = 0;
            while (off < T) {
                const int rem = T - off;
                const int c = (rem == kMaxT + 1) ? 9 : (rem > kMaxT ? kMaxT : rem);
                BatchSpace S_sub = S;
                S_sub.maxt     = c;
                S_sub.R        = S.R        + (size_t)off * (size_t)kD;
                S_sub.hc_xn    = S.hc_xn    + (size_t)off * (size_t)kD;
                S_sub.rs_t     = S.rs_t     + (size_t)off * (size_t)kHc;
                S_sub.inject   = S.inject   + (size_t)off * (size_t)kHc;
                S_sub.lo_t     = S.lo_t     + (size_t)off * (size_t)kLR;
                S_sub.gate_t   = S.gate_t   + (size_t)off * (size_t)kD;
                S_sub.mixed    = S.mixed    + (size_t)off * (size_t)kEmbd;
                S_sub.hc_xn_q8 = S.hc_xn_q8
                                     ? (void*)((gxi::BlockQ8_1*)S.hc_xn_q8 +
                                               (size_t)off * (size_t)(kD >> 5))
                                     : nullptr;
                S_sub.mixed_q8 = S.mixed_q8
                                     ? (S.mixed_q8 + (size_t)off * (size_t)(kEmbd >> 5))
                                     : nullptr;
                bool chunk_q8 = false;
                tp2_hc_read_b(Pt + off, c, A, site, s, S_sub, mdst + (size_t)off * (size_t)kEmbd,
                              need_gate, &chunk_q8, nullptr, nullptr);
                if (!chunk_q8) all_q8 = false;
                off += c;
            }
            if (out_has_q8) *out_has_q8 = all_q8;
            return;
        }
        if (Pt[0].hc_quant == 0 && Pt[0].i8soa >= 3 && A.hcd8[site].q && A.hcu8[site].q) {
            const I8Mat& md = A.hcd8[site];
            const I8Mat& mu = A.hcu8[site];
            const float* gamma = (const float*)A.hc_norm[site];
            const uint16_t* injw = (const uint16_t*)A.hc_inj[site];
            k_hc_norm_inj_b<<<T, 256, 0, s>>>(T, S.R, gamma, injw, S.hc_xn, S.rs_t, S.inject);
            GXH(hipGetLastError());
            if (tq8_b(md, S.hc_xn, S.lo_t, kLR, kD, T, kD, kLR, s)) {
                k_hc_lo_epi_b<<<grd(T * kLR, 256), 256, 0, s>>>((int)(T * kLR), S.lo_t);
                const size_t smem = (size_t)T * (size_t)(kLR / 32) * sizeof(gxi::BlockQ8_1);
                k_hc_up_b<<<grd(kD, 8), 256, smem, s>>>(T, mu.q, mu.dm, S.lo_t, S.gate_t, (gx::s1_mask() & 2) ? 1 : 0);
                k_hc_mix_b<<<grd(kEmbd, 256), 256, 0, s>>>(T, S.hc_xn, S.gate_t, mdst);
                GXH(hipGetLastError());
                return;
            }
        } else if (A.hc_down[site] && A.hc_up[site] && T >= 2 && T <= kMaxT) {
            if (!need_gate && Pt[0].hc_quant == 8 && gx::v04::w2::v04_w2_sub_for_t(gx::v04::w2::kW2BitHcRead, T)) {
                gxi::BlockQ8_1* mq8 = ((w6b_batch::w6b_mask() & 2) && S.mixed_q8) ? S.mixed_q8 : nullptr;
                if (gx::v04::w2::launch_v04_hc_read_wmma<gx::ActiveSpec>(
                        S.R, A, site, T, S.hc_xn, mdst, mq8, S.inject, S.rs_t, s, host_mixed)) {
                    if (out_has_q8 && mq8) *out_has_q8 = true;
                    if (out_mirrored && host_mixed) *out_mirrored = true;
                    GXH(hipGetLastError());
                    return;
                }
            }
            if (!need_gate && w6b_batch::launch_hc_read_w6b<gx::ActiveSpec>(Pt, T, A, site, S, mdst, s,
                                                                            out_has_q8, host_mixed, out_mirrored)) {
                GXH(hipGetLastError());
                return;
            }
            if (!need_gate && d1_batch::launch_hc_read_d1_b<gx::ActiveSpec>(Pt, T, A, site, S, mdst, s)) {
                GXH(hipGetLastError());
                return;
            }
            if (!need_gate && w4j_batch::launch_hc_read_cd_b<gx::ActiveSpec>(Pt, T, A, site, S, mdst, s)) {
                GXH(hipGetLastError());
                return;
            }
            const int hcq = Pt[0].hc_quant;
            // §44.34 bit2: only feed hc_xn_q8 when the sdot4 HC path is armed and hc_quant == 8.
            gxi::BlockQ8_1* xnq8 = ((gx::s4_mask() & 4) && hcq == 8)
                                       ? (gxi::BlockQ8_1*)S.hc_xn_q8
                                       : nullptr;
            k_hc_rms_b<<<dim3(kHc, T), 256, 0, s>>>(S.R, (const float*)A.hc_norm[site], S.hc_xn,
                                                    S.rs_t, xnq8);
            GXH(hipGetLastError());
            // §54 fix: split T > 8 (35B kMaxT == 16 when hc_quant == 0 / fallback) into two
            // chunks both in [2..8] (5+4 for T==9, 8+(T-8) for T in 10..16; zero new spills).
            auto run_hcdu = [&](int off, int n) {
                const float* xn_off = S.hc_xn + (size_t)off * (size_t)kD;
                float* lo_off = S.lo_t + (size_t)off * (size_t)kLR;
                float* gate_off = S.gate_t + (size_t)off * (size_t)kD;
                const gxi::BlockQ8_1* q8_off =
                    xnq8 ? ((const gxi::BlockQ8_1*)xnq8 + (size_t)off * (size_t)(kD >> 5))
                         : nullptr;
#define GX434_HCDU(N)                                                                        \
    tp2_hc_down_up_tb<N>(hcq, A.hc_down[site], A.hc_up[site], xn_off, lo_off, gate_off, s, \
                         q8_off)
                switch (n) {
                    case 2: GX434_HCDU(2); break;
                    case 3: GX434_HCDU(3); break;
                    case 4: GX434_HCDU(4); break;
                    case 5: GX434_HCDU(5); break;
                    case 6: GX434_HCDU(6); break;
                    case 7: GX434_HCDU(7); break;
                    case 8: GX434_HCDU(8); break;
                }
#undef GX434_HCDU
            };
            if (T <= 8) {
                run_hcdu(0, T);
            } else if (T == 9) {
                run_hcdu(0, 5);
                run_hcdu(5, 4);
            } else {
                run_hcdu(0, 8);
                run_hcdu(8, T - 8);
            }
            const int tail_thr = (hcq == 0) ? 256 : 128;
            k_hc_tail_b<<<dim3(kEmbd / 128 + kHc, T), tail_thr, 0, s>>>(
                S.R, (const float*)A.hc_norm[site], (const uint16_t*)A.hc_inj[site], S.hc_xn,
                S.rs_t, S.gate_t, mdst, S.inject);
            GXH(hipGetLastError());
            return;
        }
    }
    for (int t = 0; t < T; ++t) tp2_hc_read(Pt[t], A, site, s);
    if (mdst != S.mixed)
        GXH(hipMemcpyAsync(mdst, S.mixed, (size_t)T * kEmbd * sizeof(float),
                           hipMemcpyDeviceToDevice, s));
    }  // else (!kNemoChonk95B)
}

static inline void tp2_hc_write_b(int T, BatchSpace& S, hipStream_t s) {
    if (!S.inject || !S.R) return;
    k_hc_write_b<<<dim3(grd(kD, 256), T), 256, 0, s>>>(S.R, S.block_out, S.inject);
    GXH(hipGetLastError());
}

// ---------------------------------------------------------------- §44.19/44.28 single-pass GDN
__global__ void k_gdn_conv_b(Args P, int T, const float* qkv_t, float* y_t) {
    GX_KACQ();
    const float* w = (const float*)P.lay[0].conv;
    for (int c = (int)threadIdx.x + (int)blockIdx.x * (int)blockDim.x; c < kGdnQkvLoc;
         c += (int)blockDim.x * (int)gridDim.x) {
        float* h = P.conv_st + (size_t)c * 4;
        for (int t = 0; t < T; ++t) {
            const float x = qkv_t[(size_t)t * kGdnQkvLoc + c];
            const float s = s50_fast::conv4_dot_exact(
                w[c * 4 + 0], h[0], w[c * 4 + 1], h[1], w[c * 4 + 2], h[2], w[c * 4 + 3], x);
            h[0] = h[1];
            h[1] = h[2];
            h[2] = x;
            y_t[(size_t)t * kGdnQkvLoc + c] = silu_f(s);
        }
    }
}

__global__ void k_gdn_ssm_fused_b(Args P, int T, const float* mixed_t, const float* z_t,
                                  float* y_t, float* ssm_o_t, float* bo_t,
                                  const float* ssm_src, float* ssm_dst) {
    GX_KACQ();
    const int lv = (int)blockIdx.x;
    const int lqh = lv % kLocQkHeads;
    const int tid = (int)threadIdx.x;
    __shared__ float sk[128];
    __shared__ float sq[128];
    __shared__ float sb2[2];
    const uint16_t* arow = (const uint16_t*)P.lay[0].alpha + (size_t)lv * kEmbd;
    const uint16_t* brow = (const uint16_t*)P.lay[0].beta + (size_t)lv * kEmbd;
    const float* av = (const float*)P.lay[0].ssm_a;
    const float* dv = (const float*)P.lay[0].dt;
    const float* vh = (const float*)P.lay[0].ssm_norm;
    // §45.5: t=0 may read the untouched base and write the lazy buffer; t>=1 runs in place.
    float* S = ssm_dst + (size_t)lv * 128 * 128;
    const float* S0 = (ssm_src != nullptr) ? (ssm_src + (size_t)lv * 128 * 128) : S;
    for (int t = 0; t < T; ++t) {
        const float* Srd = (t == 0) ? S0 : S;
        const float* yt = y_t + (size_t)t * kGdnQkvLoc;
        const float* mixt = mixed_t + (size_t)t * kEmbd;
        sk[tid] = yt[(size_t)kLocQkHeads * 128 + (size_t)lqh * 128 + tid];
        sq[tid] = yt[(size_t)lqh * 128 + tid];
        float sk2 = sk[tid] * sk[tid];
        sk2 = block_red(sk2);
        if (tid == 0) sb2[0] = rsqrtf(sk2 + kRmsEps);
        __syncthreads();
        sk[tid] *= sb2[0];
        float sq2 = sq[tid] * sq[tid];
        sq2 = block_red(sq2);
        if (tid == 0) sb2[1] = rsqrtf(sq2 + kRmsEps);
        __syncthreads();
        sq[tid] *= sb2[1];
        float sa = 0.0f, sb = 0.0f;
        for (int i = tid; i < kEmbd; i += 128) {
            sa = fmaf(bf2f(arow[i]), mixt[i], sa);
            sb = fmaf(bf2f(brow[i]), mixt[i], sb);
        }
        sa = block_red(sa);
        __syncthreads();
        sb = block_red(sb);
        __syncthreads();
        if (tid == 0) {
            const float v = sa + dv[lv];
            const float sp = (v > 20.0f) ? v : __logf(1.0f + __expf(v));
            bo_t[(size_t)t * kEmbd + lv] = sigm_f(sb);
            bo_t[(size_t)t * kEmbd + kLocVHeads + lv] = sp * av[lv];
            sb2[0] = sigm_f(sb);
            sb2[1] = __expf(sp * av[lv]);
        }
        __syncthreads();
        const float beta = sb2[0];
        const float g = sb2[1];
        const int col = tid;
        const float* v = yt + (size_t)(2 * kLocQkHeads) * 128 + (size_t)lv * 128;
        float kv = 0.0f;
        for (int i = 0; i < 128; ++i) kv = fmaf(Srd[(size_t)i * 128 + col], sk[i], kv);
        const float delta = (v[col] - g * kv) * beta;
        // §44.28: fuse S-update and output dot (eliminates 1 full S read pass per token; bit-exact).
        float o = 0.0f;
        for (int i = 0; i < 128; ++i) {
            const float sv = fmaf(g, Srd[(size_t)i * 128 + col], sk[i] * delta);
            S[(size_t)i * 128 + col] = sv;
            o = fmaf(sv, sq[i], o);
        }
        const float ov = o * rsqrtf(128.0f);
/* §44.28b2: the gated-normed output goes straight into ssm_o_t; y_t stays read-only so the 24 head
   blocks (and the t+1 look-ahead of faster blocks) cannot clobber another head's q/k/v. */
        {
            float ss = ov * ov;
            ss = block_red(ss);
            if (tid == 0) sb2[1] = rsqrtf(ss / 128.0f + kRmsEps);
            __syncthreads();
            const int gi = lv * 128 + col;
            ssm_o_t[(size_t)t * kGdnGateLoc + gi] =
                ov * sb2[1] * vh[col] * sigm_f(z_t[(size_t)t * kGdnGateLoc + gi]);
            __syncthreads();
        }
    }
}

// Phase 4 Wave 4C: Spec-parameterized register-resident batched GDN (2.26-2.60x verify, 0-ULP).
#include "kernels/decode_w4c.hip"
// §47.7 Wave D4A: 0-ULP comb-tree speculative verifier (`TreeWY`, zero extra snapshots).
#include "kernels/decode_d4_treewy.hip"

} }  // namespace gx::tp2
#define GX_V045_QSA_LAUNCH_FWD_DECL 1
namespace gx { namespace v045 {
struct DynTreeMeta;
template <typename Spec>
static inline bool launch_ple_dyntree_v045(const gx::tp2::Args& P0, gx::tp2::BatchSpace& S,
                                           const DynTreeMeta* d_meta, int B, hipStream_t s);
template <typename Spec>
static inline void launch_gdn_dyntree_v045_ex(const gx::tp2::Args& P, const DynTreeMeta* d_meta,
                                              const float* mixed_in, const float* qkv_in,
                                              gx::tp2::BatchSpace& S, hipStream_t s,
                                              gxi::BlockQ8_1* ssmo_q8 = nullptr,
                                              bool skip_conv_ab = false,
                                              bool* out_have_soq8 = nullptr);
template <typename Spec>
static inline void launch_gdn_dyntree_v045(const gx::tp2::Args& P, const DynTreeMeta* d_meta,
                                           const float* mixed_in, const float* qkv_in,
                                           gx::tp2::BatchSpace& S, hipStream_t s,
                                           gxi::BlockQ8_1* ssmo_q8 = nullptr);
template <typename Spec>
static inline bool launch_qsa_dyntree_v045_ex(gx::tp2::Args* Pt, const DynTreeMeta* d_meta, int B,
                                              const gx::tp2::LayerAddr& A, gx::tp2::BatchSpace& S,
                                              int L, hipStream_t s,
                                              __half* tree_idx_pool = nullptr,
                                              int* phys_pos_buf = nullptr,
                                              gxi::BlockQ8_1* attn_o_q8 = nullptr,
                                              const gxi::BlockQ8_1* mq8 = nullptr,
                                              bool* out_have_aoq8 = nullptr);
template <typename Spec>
static inline bool launch_qsa_dyntree_v045(gx::tp2::Args* Pt, const DynTreeMeta* d_meta, int B,
                                           const gx::tp2::LayerAddr& A, gx::tp2::BatchSpace& S,
                                           int L, hipStream_t s,
                                           __half* tree_idx_pool = nullptr,
                                           int* phys_pos_buf = nullptr,
                                           gxi::BlockQ8_1* attn_o_q8 = nullptr,
                                           const gxi::BlockQ8_1* mq8 = nullptr);
}}  // namespace gx::v045
namespace gx { namespace tp2 {

template <typename Spec = gx::ActiveSpec>
static inline void tp2_gdn_b(Args* Pt, int T, const float* mixed_in, const float* qkv_in,
                             BatchSpace& S, hipStream_t s, bool use_b, bool lazy = false,
                             const d4_tree::TreeDesc* tree = nullptr,
                             gxi::BlockQ8_1* ssmo_q8 = nullptr,
                             bool* out_has_ssmo_q8 = nullptr,
                             bool skip_conv = false, bool precomp_ab = false,
                             const MultiSlotDesc* ms = nullptr, int L = 0,
                             const gx::v045::DynTreeMeta* d_dyntree = nullptr) {
    if constexpr (Spec::kFamily == gx::ModelFamily::kNemoChonk95B ||
                  Spec::kFamily == gx::ModelFamily::kDeepSeekV41Flash) {
        (void)Pt; (void)T; (void)mixed_in; (void)qkv_in; (void)S; (void)s; (void)use_b;
        (void)lazy; (void)tree; (void)ssmo_q8; (void)skip_conv; (void)precomp_ab;
        (void)ms; (void)L; (void)d_dyntree;
        if (out_has_ssmo_q8) *out_has_ssmo_q8 = false;
        return;
    } else {
    if (out_has_ssmo_q8) *out_has_ssmo_q8 = false;
    if (ms != nullptr) {
        static constexpr int kConvBlks = (kGdnQkvLoc + 255) / 256;
        s50_fast::k_gdn_conv_ab_ms<gx::ActiveSpec><<<dim3(kConvBlks + kLocVHeads, T), 256, 0, s>>>(
            Pt[0], *ms, L, mixed_in, qkv_in, S.y, S.block_out);
        s50_fast::k_gdn_ssm_split8_ms<gx::ActiveSpec><<<dim3(kLocVHeads, 8, T), 64, 0, s>>>(
            Pt[0], *ms, L, S.z, S.y, S.ssmo, S.block_out, ssmo_q8);
        if (out_has_ssmo_q8) *out_has_ssmo_q8 = (ssmo_q8 != nullptr);
        GXH(hipGetLastError());
        return;
    }
    if (d_dyntree != nullptr && !Pt[0].gdn_i8) {
        gx::v045::launch_gdn_dyntree_v045_ex<gx::ActiveSpec>(
            Pt[0], d_dyntree, mixed_in, qkv_in, S, s, ssmo_q8,
            skip_conv && precomp_ab, out_has_ssmo_q8);
        return;
    }
    if (tree != nullptr && tree->valid() && !Pt[0].gdn_i8) {
        d4_tree::launch_gdn_tree_b<gx::ActiveSpec>(Pt[0], *tree, mixed_in, qkv_in, S, s);
        return;
    }
    if (use_b) {
        Args P = Pt[0];
        if (!skip_conv && !precomp_ab && !P.gdn_i8 && w4c_prod::w4c_bgdn_enabled() &&
            s50_fast::launch_gdn_conv_ab_qfn_s505<gx::ActiveSpec>(
                P, T, mixed_in, qkv_in, S.y, S.block_out, s)) {
            skip_conv = true;
            precomp_ab = true;
            GXH(hipGetLastError());
        }
        if (!skip_conv) {
            k_gdn_conv_b<<<grd(kGdnQkvLoc, 64), 64, 0, s>>>(P, T, qkv_in, S.y);
            GXH(hipGetLastError());
        }
        if (P.gdn_i8) {
            if (lazy)
                sq_gdn::launch_gdn_i8_b<gx::ActiveSpec, false>(
                    P, T, mixed_in, S.z, S.y, S.ssmo, S.block_out, P.ssm_q8, P.ssm_sc, s);
            else
                sq_gdn::launch_gdn_i8_b<gx::ActiveSpec, true>(
                    P, T, mixed_in, S.z, S.y, S.ssmo, S.block_out, P.ssm_q8, P.ssm_sc, s);
        } else if (precomp_ab && w4c_prod::w4c_bgdn_enabled()) {
            s50_fast::k_gdn_ssm_split8_s50<gx::ActiveSpec><<<dim3(kLocVHeads, 8), 64, 0, s>>>(
                P, T, S.z, S.y, S.ssmo, S.block_out,
                lazy ? P.ssm_st : nullptr, lazy ? S.ssm_tmp : P.ssm_st, ssmo_q8);
            if (out_has_ssmo_q8) *out_has_ssmo_q8 = (ssmo_q8 != nullptr);
        } else if (w4c_prod::w4c_bgdn_enabled()) {
            w4c_prod::launch_gdn_ssm_split_b<gx::ActiveSpec>(
                P, T, mixed_in, S.z, S.y, S.ssmo, S.block_out,
                lazy ? P.ssm_st : nullptr, lazy ? S.ssm_tmp : P.ssm_st, s, ssmo_q8);
            if (out_has_ssmo_q8) *out_has_ssmo_q8 = (ssmo_q8 != nullptr);
        } else {
            k_gdn_ssm_fused_b<<<kLocVHeads, 128, 0, s>>>(P, T, mixed_in, S.z, S.y, S.ssmo,
                                                          S.block_out, lazy ? P.ssm_st : nullptr,
                                                          lazy ? S.ssm_tmp : P.ssm_st);
        }
        GXH(hipGetLastError());
        return;
    }
    for (int t = 0; t < T; ++t) {
        Args P = Pt[t];
        P.qkv = (float*)(qkv_in + (size_t)t * kGdnQkvLoc);
        P.mixed = (float*)(mixed_in + (size_t)t * kEmbd);
        k_gdn_conv<<<grd(kGdnQkvLoc, 64), 64, 0, s>>>(P);
        if (P.gdn_i8)
            sq_gdn::launch_gdn_i8_bdr<gx::ActiveSpec>(P, s);
        else
            k_gdn_ssm_fused<<<kLocVHeads, 128, 0, s>>>(P);
    }
    }  // else (!kNemoChonk95B)
}

// ---------------------------------------------------------------- §44.28 batched QSA
// One launch for all T tokens: blocks (0..kLocQHeads-1, t) do q RMSNorm+RoPE;
// blocks (kLocQHeads, t) do k RMSNorm+RoPE + KV append at pos_t[t].  Bit-identical to k_qsa_prep_fused.
__global__ void k_qsa_prep_fused_b(Args P, float* __restrict__ qg_t, float* __restrict__ kv_t,
                                   const int* __restrict__ pos_t) {
    GX_KACQ();
    const int b = (int)blockIdx.x;
    const int t = (int)blockIdx.y;
    const int tid = (int)threadIdx.x;
    const int pos = pos_t[t];
    const int rpos = pos + g_mrope_dev.delta;
    if (b >= kLocQHeads) {
        const int kvh = b - kLocQHeads;
        float* x  = kv_t + (size_t)t * (2 * kLocKvHeads * kHeadDim) + (size_t)kvh * kHeadDim;
        float* xv = kv_t + (size_t)t * (2 * kLocKvHeads * kHeadDim) + (size_t)(kLocKvHeads + kvh) * kHeadDim;
        const float* gamma = (const float*)P.lay[0].k_norm;
        float ss = 0.0f;
        for (int i = tid; i < kHeadDim; i += (int)blockDim.x) ss = fmaf(x[i], x[i], ss);
        ss = block_red(ss);
        __shared__ float r;
        if (tid == 0) r = rsqrtf(ss / (float)kHeadDim + kRmsEps);
        __syncthreads();
        for (int i = tid; i < kHeadDim; i += (int)blockDim.x) x[i] = x[i] * r * gamma[i];
        __syncthreads();
        if (tid < 32) {
            const int i = tid;
            const float th = (float)rpos * __powf(kRopeBase, -2.0f * (float)i / (float)kNrot);
            const float cs = __cosf(th), sn = __sinf(th);
            const float a = x[i], bb = x[i + 32];
            x[i] = a * cs - bb * sn;
            x[i + 32] = a * sn + bb * cs;
        }
        __syncthreads();
        if (P.kv_i8) {
            if constexpr (kAllowNvfp4Kv) {
                if (P.kv_i8 == 2) {
                    kv4_store_pair(P, x, xv, pos, kvh);
                    return;
                }
            }
            kv8_store(x,  kv8_kw(P, pos, kvh), kv8_ksw(P, pos, kvh), kHeadDim);
            kv8_store(xv, kv8_vw(P, pos, kvh), kv8_vsw(P, pos, kvh), kHeadDim);
            return;
        }
        __half* kc = P.kc + ((size_t)kv_fp16_head(P, kvh) * kMaxPos + (size_t)pos) * kHeadDim;
        __half* vc = P.vc + ((size_t)kv_fp16_head(P, kvh) * kMaxPos + (size_t)pos) * kHeadDim;
        for (int i = tid; i < kHeadDim; i += (int)blockDim.x) {
            kc[i] = __float2half(x[i]);
            vc[i] = __float2half(xv[i]);
        }
        return;
    }
    float* qv = qg_t + (size_t)t * kQsaQLoc + (size_t)b * 512;
    const float* gamma = (const float*)P.lay[0].q_norm;
    float ss = 0.0f;
    if (tid < 256) ss = fmaf(qv[tid], qv[tid], ss);
    ss = block_red(ss);
    __shared__ float r;
    if (tid == 0) r = rsqrtf(ss / 256.0f + kRmsEps);
    __syncthreads();
    if (tid < 256) qv[tid] = qv[tid] * r * gamma[tid];
    __syncthreads();
    if (tid < 32) {
        const int i = tid;
        const float th = (float)rpos * __powf(kRopeBase, -2.0f * (float)i / (float)kNrot);
        const float cs = __cosf(th), sn = __sinf(th);
        const float a = qv[i], bb = qv[i + 32];
        qv[i] = a * cs - bb * sn;
        qv[i + 32] = a * sn + bb * cs;
    }
}

// §54 (v0.2.1): Multi-slot QSA Q/K RMSNorm + RoPE + per-slot KV append (0 spills, 0 Args copies).
__global__ void __launch_bounds__(256, 4)
k_qsa_prep_fused_ms(Args P, MultiSlotDesc ms, int ql, float* __restrict__ qg_t,
                    float* __restrict__ kv_t, const int* __restrict__ pos_t) {
    GX_KACQ();
    const int b = (int)blockIdx.x;
    const int t = (int)blockIdx.y;
    const int tid = (int)threadIdx.x;
    const int pos = pos_t[t];
    const int sid = ms.slot_t[t];
    const int rpos = pos + g_mrope_dev.slot_delta[sid];
    if (b >= kLocQHeads) {
        const int kvh = b - kLocQHeads;
        float* x  = kv_t + (size_t)t * (2 * kLocKvHeads * kHeadDim) + (size_t)kvh * kHeadDim;
        float* xv = kv_t + (size_t)t * (2 * kLocKvHeads * kHeadDim) + (size_t)(kLocKvHeads + kvh) * kHeadDim;
        const float* gamma = (const float*)P.lay[0].k_norm;
        float ss = 0.0f;
        for (int i = tid; i < kHeadDim; i += (int)blockDim.x) ss = fmaf(x[i], x[i], ss);
        ss = block_red(ss);
        __shared__ float r;
        if (tid == 0) r = rsqrtf(ss / (float)kHeadDim + kRmsEps);
        __syncthreads();
        for (int i = tid; i < kHeadDim; i += (int)blockDim.x) x[i] = x[i] * r * gamma[i];
        __syncthreads();
        if (tid < 32) {
            const int i = tid;
            const float th = (float)rpos * __powf(kRopeBase, -2.0f * (float)i / (float)kNrot);
            const float cs = __cosf(th), sn = __sinf(th);
            const float a = x[i], bb = x[i + 32];
            x[i] = a * cs - bb * sn;
            x[i + 32] = a * sn + bb * cs;
        }
        __syncthreads();
        const SlotDevState& st = ms.slots[sid];
        if (P.kv_i8) {
            const int kh = (kLocKvHeads == 1) ? 0 : kvh;
            const size_t kcs = kv_code_stride(P.kv_i8);
            const size_t ksh = kv_sc_halves(P.kv_i8);
            const bool in_res = (pos < P.kv_res);
            const int64_t l_off = in_res
                ? ((int64_t)ql * (int64_t)P.kv_res * (int64_t)kLocKvHeads)
                : ((int64_t)ql * (int64_t)(P.kv_max - P.kv_res) * (int64_t)kLocKvHeads);
            const size_t c_off = (size_t)(in_res ? pos : (pos - P.kv_res)) * (size_t)kLocKvHeads + (size_t)kh;
            int8_t* kw  = (in_res ? st.k8 : st.k8h) + (l_off + (int64_t)c_off) * (int64_t)kcs;
            int8_t* vw  = (in_res ? st.v8 : st.v8h) + (l_off + (int64_t)c_off) * (int64_t)kcs;
            __half* ksw = (in_res ? st.ks : st.ksh) + (l_off + (int64_t)c_off) * (int64_t)ksh;
            __half* vsw = (in_res ? st.vs : st.vsh) + (l_off + (int64_t)c_off) * (int64_t)ksh;
            if constexpr (kAllowNvfp4Kv) {
                if (P.kv_i8 == 2) {
                    if (tid < 32) {
                        gx::nvfp4::pack_kv256_warp(
                            x, xv,
                            reinterpret_cast<uint8_t*>(kw), reinterpret_cast<uint8_t*>(ksw),
                            reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(ksw) + 16),
                            reinterpret_cast<uint8_t*>(vw), reinterpret_cast<uint8_t*>(vsw),
                            reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(vsw) + 16), tid);
                    }
                    return;
                }
            }
            kv8_store(x,  kw, ksw, kHeadDim);
            kv8_store(xv, vw, vsw, kHeadDim);
            return;
        }
        const int64_t l_fp16 = (int64_t)ql * (int64_t)kKvSlotElems;
        __half* kc = st.kc + l_fp16 + ((size_t)kv_fp16_head(P, kvh) * kMaxPos + (size_t)pos) * kHeadDim;
        __half* vc = st.vc + l_fp16 + ((size_t)kv_fp16_head(P, kvh) * kMaxPos + (size_t)pos) * kHeadDim;
        for (int i = tid; i < kHeadDim; i += (int)blockDim.x) {
            kc[i] = __float2half(x[i]);
            vc[i] = __float2half(xv[i]);
        }
        return;
    }
    float* qv = qg_t + (size_t)t * kQsaQLoc + (size_t)b * 512;
    const float* gamma = (const float*)P.lay[0].q_norm;
    float ss = 0.0f;
    if (tid < 256) ss = fmaf(qv[tid], qv[tid], ss);
    ss = block_red(ss);
    __shared__ float r;
    if (tid == 0) r = rsqrtf(ss / 256.0f + kRmsEps);
    __syncthreads();
    if (tid < 256) qv[tid] = qv[tid] * r * gamma[tid];
    __syncthreads();
    if (tid < 32) {
        const int i = tid;
        const float th = (float)rpos * __powf(kRopeBase, -2.0f * (float)i / (float)kNrot);
        const float cs = __cosf(th), sn = __sinf(th);
        const float a = qv[i], bb = qv[i + 32];
        qv[i] = a * cs - bb * sn;
        qv[i + 32] = a * sn + bb * cs;
    }
}

// Single-walk causal split-KV flash decoding across all TB tokens simultaneously.
// Uses each token's exact T=1 split range [si*span_t, min(pos_t+1, (si+1)*span_t)) with
// kQsaTileB == kQsaTile == 512 so every split and tile boundary is 0-ULP bit-identical to T=1
// k_qsa_attn_split at ALL positions (including windows straddling multiples of 16), while still
// reading every K and V cell ONCE from DRAM/KV-cache.  Grid = (kLocQHeads, kQsaSplits), 256 threads.
template <int TB>
__global__ void k_qsa_attn_split_b(Args P, const float* __restrict__ qg_t,
                                   const int* __restrict__ pos_t,
                                   float* __restrict__ qsa_part_b) {
    GX_KACQ();
    if constexpr (gx::ActiveSpec::kKvLayoutKind != gx::KvLayoutKind::kSplitGqa) {
        (void)P; (void)qg_t; (void)pos_t; (void)qsa_part_b;
        return;
    } else {
    const int h = (int)blockIdx.x;
    const int si = (int)blockIdx.y;
    const int tid = (int)threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    const int nw = (int)(blockDim.x >> 5);
    const int dim = tid;
    __shared__ int sh_sp[TB];
    __shared__ int sh_s0[TB];
    __shared__ int sh_s1[TB];
    __shared__ float wmax[TB][8];
    __shared__ float wsum[TB][8];
    if (tid < TB) {
        const int n = pos_t[tid] + 1;
        const int sp = (n + kQsaSplits - 1) / kQsaSplits;
        const int s0t = si * sp;
        sh_sp[tid] = sp;
        sh_s0[tid] = s0t;
        sh_s1[tid] = (s0t < n) ? min(n, s0t + sp) : s0t;
    }
    __syncthreads();
    int u0 = 0x7fffffff, u1 = 0;
#pragma unroll
    for (int t = 0; t < TB; ++t) {
        if (sh_s1[t] > sh_s0[t]) {
            if (sh_s0[t] < u0) u0 = sh_s0[t];
            if (sh_s1[t] > u1) u1 = sh_s1[t];
        }
    }
    if (u0 >= u1) {
#pragma unroll
        for (int t = 0; t < TB; ++t) {
            float* part = qsa_part_b + (((size_t)t * kLocQHeads + h) * kQsaSplits + si) * (2 + kHeadDim);
            part[2 + dim] = 0.0f;
            if (tid == 0) { part[0] = -1e30f; part[1] = 0.0f; }
        }
        return;
    }
    extern __shared__ float sh[];   // [TB][kQsaTileB]
    float m[TB], l[TB], acc[TB];
#pragma unroll
    for (int t = 0; t < TB; ++t) { m[t] = -1e30f; l[t] = 0.0f; acc[t] = 0.0f; }
    const int sp_lo = sh_sp[0];
    const int sp_hi = sh_sp[TB - 1];
    if (sp_lo == sp_hi) {
        // Common path (75% of all windows at any depth): identical s0 across all TB tokens.
        for (int t0 = u0; t0 < u1; t0 += kQsaTileB) {
            const int cnt = min(kQsaTileB, u1 - t0);
            __syncthreads();
            for (int j = wid; j < cnt; j += nw) {
                const int cell = t0 + j;
                float kf[kHeadDim / 32];
                if (P.kv_i8) {
                    bool done4 = false;
                    if constexpr (kAllowNvfp4Kv) {
                        if (P.kv_i8 == 2) {
                            kv4_load_lane8(kv8_k(P, cell, kv_local_head(h)), kv8_ksp(P, cell, kv_local_head(h)), lane, kf);
                            done4 = true;
                        }
                    }
                    if (!done4) {
                        const int8_t* kr = kv8_k(P, cell, kv_local_head(h));
                        const __half* shs = kv8_ksp(P, cell, kv_local_head(h));
                        const float sg[4] = {__half2float(shs[0]), __half2float(shs[1]),
                                             __half2float(shs[2]), __half2float(shs[3])};
#pragma unroll
                        for (int u = 0; u < kHeadDim / 32; ++u)
                            kf[u] = sg[u >> 1] * (float)kr[u * 32 + lane];
                    }
                } else {
                    const __half* kr = P.kc + ((size_t)kv_fp16_head(P, kv_local_head(h)) * kMaxPos + (size_t)cell) * kHeadDim;
#pragma unroll
                    for (int u = 0; u < kHeadDim / 32; ++u)
                        kf[u] = __half2float(kr[u * 32 + lane]);
                }
#pragma unroll
                for (int t = 0; t < TB; ++t) {
                    if (cell < sh_s1[t]) {
                        const float* qt = qg_t + (size_t)t * kQsaQLoc + (size_t)h * 512;
                        float dot = 0.0f;
#pragma unroll
                        for (int u = 0; u < kHeadDim / 32; ++u)
                            dot = fmaf(qt[u * 32 + lane], kf[u], dot);
#pragma unroll
                        for (int off = 16; off > 0; off >>= 1) dot += __shfl_down(dot, off);
                        if (lane == 0) sh[t * kQsaTileB + j] = dot * 0.0625f;
                    }
                }
            }
            __syncthreads();
#pragma unroll
            for (int t = 0; t < TB; ++t) {
                const int cnt_t = min(cnt, max(0, sh_s1[t] - t0));
                if (cnt_t > 0) {
                    float tmax = -1e30f;
                    for (int j = tid; j < cnt_t; j += (int)blockDim.x)
                        tmax = fmaxf(tmax, sh[t * kQsaTileB + j]);
#pragma unroll
                    for (int off = 16; off > 0; off >>= 1) tmax = fmaxf(tmax, __shfl_xor(tmax, off));
                    if (lane == 0) wmax[t][wid] = tmax;
                }
            }
            __syncthreads();
            float mnew_t[TB], alpha_t[TB];
#pragma unroll
            for (int t = 0; t < TB; ++t) {
                const int cnt_t = min(cnt, max(0, sh_s1[t] - t0));
                if (cnt_t > 0) {
                    float tmax = wmax[t][0];
#pragma unroll
                    for (int i = 1; i < 8; ++i) tmax = fmaxf(tmax, wmax[t][i]);
                    const float mnew = fmaxf(m[t], tmax);
                    mnew_t[t] = mnew;
                    alpha_t[t] = __expf(m[t] - mnew);
                    float tsum = 0.0f;
                    for (int j = tid; j < cnt_t; j += (int)blockDim.x) {
                        const float e = __expf(sh[t * kQsaTileB + j] - mnew);
                        sh[t * kQsaTileB + j] = e;
                        tsum += e;
                    }
#pragma unroll
                    for (int off = 16; off > 0; off >>= 1) tsum += __shfl_xor(tsum, off);
                    if (lane == 0) wsum[t][wid] = tsum;
                }
            }
            __syncthreads();
#pragma unroll
            for (int t = 0; t < TB; ++t) {
                const int cnt_t = min(cnt, max(0, sh_s1[t] - t0));
                if (cnt_t > 0) {
                    float tsum = 0.0f;
#pragma unroll
                    for (int i = 0; i < 8; ++i) tsum += wsum[t][i];
                    acc[t] *= alpha_t[t];
                    m[t] = mnew_t[t];
                    l[t] = l[t] * alpha_t[t] + tsum;
                }
            }
            for (int j = 0; j < cnt; ++j) {
                const int cell = t0 + j;
                const float vv = kv_cell_v(P, cell, dim, kv_local_head(h));
#pragma unroll
                for (int t = 0; t < TB; ++t)
                    if (cell < sh_s1[t])
                        acc[t] = fmaf(sh[t * kQsaTileB + j], vv, acc[t]);
            }
        }
    } else if (sp_hi <= kQsaTileB) {
        // Straddle window (pos < 8192): each token fits in ONE tile [sh_s0[t], sh_s1[t]).
        // Single DRAM walk over [u0, u1), scattering each token's scores to exact index cell - sh_s0[t].
        const int ucnt = u1 - u0;
        for (int j = wid; j < ucnt; j += nw) {
            const int cell = u0 + j;
            float kf[kHeadDim / 32];
            if (P.kv_i8) {
                bool done4 = false;
                if constexpr (kAllowNvfp4Kv) {
                    if (P.kv_i8 == 2) {
                        kv4_load_lane8(kv8_k(P, cell, kv_local_head(h)), kv8_ksp(P, cell, kv_local_head(h)), lane, kf);
                        done4 = true;
                    }
                }
                if (!done4) {
                    const int8_t* kr = kv8_k(P, cell, kv_local_head(h));
                    const __half* shs = kv8_ksp(P, cell, kv_local_head(h));
                    const float sg[4] = {__half2float(shs[0]), __half2float(shs[1]),
                                         __half2float(shs[2]), __half2float(shs[3])};
#pragma unroll
                    for (int u = 0; u < kHeadDim / 32; ++u)
                        kf[u] = sg[u >> 1] * (float)kr[u * 32 + lane];
                }
            } else {
                const __half* kr = P.kc + ((size_t)kv_fp16_head(P, kv_local_head(h)) * kMaxPos + (size_t)cell) * kHeadDim;
#pragma unroll
                for (int u = 0; u < kHeadDim / 32; ++u)
                    kf[u] = __half2float(kr[u * 32 + lane]);
            }
#pragma unroll
            for (int t = 0; t < TB; ++t) {
                const int jt = cell - sh_s0[t];
                const int cnt_t = sh_s1[t] - sh_s0[t];
                if (jt >= 0 && jt < cnt_t) {
                    const float* qt = qg_t + (size_t)t * kQsaQLoc + (size_t)h * 512;
                    float dot = 0.0f;
#pragma unroll
                    for (int u = 0; u < kHeadDim / 32; ++u)
                        dot = fmaf(qt[u * 32 + lane], kf[u], dot);
#pragma unroll
                    for (int off = 16; off > 0; off >>= 1) dot += __shfl_down(dot, off);
                    if (lane == 0) sh[t * kQsaTileB + jt] = dot * 0.0625f;
                }
            }
        }
        __syncthreads();
#pragma unroll
        for (int t = 0; t < TB; ++t) {
            const int cnt_t = sh_s1[t] - sh_s0[t];
            if (cnt_t > 0) {
                float tmax = -1e30f;
                for (int j = tid; j < cnt_t; j += (int)blockDim.x)
                    tmax = fmaxf(tmax, sh[t * kQsaTileB + j]);
#pragma unroll
                for (int off = 16; off > 0; off >>= 1) tmax = fmaxf(tmax, __shfl_xor(tmax, off));
                if (lane == 0) wmax[t][wid] = tmax;
            }
        }
        __syncthreads();
        float mnew_t[TB], alpha_t[TB];
#pragma unroll
        for (int t = 0; t < TB; ++t) {
            const int cnt_t = sh_s1[t] - sh_s0[t];
            if (cnt_t > 0) {
                float tmax = wmax[t][0];
#pragma unroll
                for (int i = 1; i < 8; ++i) tmax = fmaxf(tmax, wmax[t][i]);
                const float mnew = fmaxf(m[t], tmax);
                mnew_t[t] = mnew;
                alpha_t[t] = __expf(m[t] - mnew);
                float tsum = 0.0f;
                for (int j = tid; j < cnt_t; j += (int)blockDim.x) {
                    const float e = __expf(sh[t * kQsaTileB + j] - mnew);
                    sh[t * kQsaTileB + j] = e;
                    tsum += e;
                }
#pragma unroll
                for (int off = 16; off > 0; off >>= 1) tsum += __shfl_xor(tsum, off);
                if (lane == 0) wsum[t][wid] = tsum;
            }
        }
        __syncthreads();
#pragma unroll
        for (int t = 0; t < TB; ++t) {
            const int cnt_t = sh_s1[t] - sh_s0[t];
            if (cnt_t > 0) {
                float tsum = 0.0f;
#pragma unroll
                for (int i = 0; i < 8; ++i) tsum += wsum[t][i];
                acc[t] *= alpha_t[t];
                m[t] = mnew_t[t];
                l[t] = l[t] * alpha_t[t] + tsum;
            }
        }
        for (int j = 0; j < ucnt; ++j) {
            const int cell = u0 + j;
            const float vv = kv_cell_v(P, cell, dim, kv_local_head(h));
#pragma unroll
            for (int t = 0; t < TB; ++t) {
                const int jt = cell - sh_s0[t];
                if (jt >= 0 && jt < sh_s1[t] - sh_s0[t])
                    acc[t] = fmaf(sh[t * kQsaTileB + jt], vv, acc[t]);
            }
        }
    } else {
        // Rare straddle window at pos >= 8192 dense: run 2 exact-span groups (sp_lo, then sp_hi).
        for (int grp = 0; grp < 2; ++grp) {
            const int target_sp = (grp == 0) ? sp_lo : sp_hi;
            const int g0 = si * target_sp;
            int g1 = g0;
#pragma unroll
            for (int t = 0; t < TB; ++t)
                if (sh_sp[t] == target_sp && sh_s1[t] > g1) g1 = sh_s1[t];
            if (g0 >= g1) continue;
            for (int t0 = g0; t0 < g1; t0 += kQsaTileB) {
                const int cnt = min(kQsaTileB, g1 - t0);
                __syncthreads();
                for (int j = wid; j < cnt; j += nw) {
                    const int cell = t0 + j;
                    float kf[kHeadDim / 32];
                    if (P.kv_i8) {
                        bool done4 = false;
                        if constexpr (kAllowNvfp4Kv) {
                            if (P.kv_i8 == 2) {
                                kv4_load_lane8(kv8_k(P, cell, kv_local_head(h)), kv8_ksp(P, cell, kv_local_head(h)), lane, kf);
                                done4 = true;
                            }
                        }
                        if (!done4) {
                            const int8_t* kr = kv8_k(P, cell, kv_local_head(h));
                            const __half* shs = kv8_ksp(P, cell, kv_local_head(h));
                            const float sg[4] = {__half2float(shs[0]), __half2float(shs[1]),
                                                 __half2float(shs[2]), __half2float(shs[3])};
#pragma unroll
                            for (int u = 0; u < kHeadDim / 32; ++u)
                                kf[u] = sg[u >> 1] * (float)kr[u * 32 + lane];
                        }
                    } else {
                        const __half* kr = P.kc + ((size_t)kv_fp16_head(P, kv_local_head(h)) * kMaxPos + (size_t)cell) * kHeadDim;
#pragma unroll
                        for (int u = 0; u < kHeadDim / 32; ++u)
                            kf[u] = __half2float(kr[u * 32 + lane]);
                    }
#pragma unroll
                    for (int t = 0; t < TB; ++t) {
                        if (sh_sp[t] == target_sp && cell < sh_s1[t]) {
                            const float* qt = qg_t + (size_t)t * kQsaQLoc + (size_t)h * 512;
                            float dot = 0.0f;
#pragma unroll
                            for (int u = 0; u < kHeadDim / 32; ++u)
                                dot = fmaf(qt[u * 32 + lane], kf[u], dot);
#pragma unroll
                            for (int off = 16; off > 0; off >>= 1) dot += __shfl_down(dot, off);
                            if (lane == 0) sh[t * kQsaTileB + j] = dot * 0.0625f;
                        }
                    }
                }
                __syncthreads();
#pragma unroll
                for (int t = 0; t < TB; ++t) {
                    const int cnt_t = (sh_sp[t] == target_sp) ? min(cnt, max(0, sh_s1[t] - t0)) : 0;
                    if (cnt_t > 0) {
                        float tmax = -1e30f;
                        for (int j = tid; j < cnt_t; j += (int)blockDim.x)
                            tmax = fmaxf(tmax, sh[t * kQsaTileB + j]);
#pragma unroll
                        for (int off = 16; off > 0; off >>= 1) tmax = fmaxf(tmax, __shfl_xor(tmax, off));
                        if (lane == 0) wmax[t][wid] = tmax;
                    }
                }
                __syncthreads();
                float mnew_t[TB], alpha_t[TB];
#pragma unroll
                for (int t = 0; t < TB; ++t) {
                    const int cnt_t = (sh_sp[t] == target_sp) ? min(cnt, max(0, sh_s1[t] - t0)) : 0;
                    if (cnt_t > 0) {
                        float tmax = wmax[t][0];
#pragma unroll
                        for (int i = 1; i < 8; ++i) tmax = fmaxf(tmax, wmax[t][i]);
                        const float mnew = fmaxf(m[t], tmax);
                        mnew_t[t] = mnew;
                        alpha_t[t] = __expf(m[t] - mnew);
                        float tsum = 0.0f;
                        for (int j = tid; j < cnt_t; j += (int)blockDim.x) {
                            const float e = __expf(sh[t * kQsaTileB + j] - mnew);
                            sh[t * kQsaTileB + j] = e;
                            tsum += e;
                        }
#pragma unroll
                        for (int off = 16; off > 0; off >>= 1) tsum += __shfl_xor(tsum, off);
                        if (lane == 0) wsum[t][wid] = tsum;
                    }
                }
                __syncthreads();
#pragma unroll
                for (int t = 0; t < TB; ++t) {
                    const int cnt_t = (sh_sp[t] == target_sp) ? min(cnt, max(0, sh_s1[t] - t0)) : 0;
                    if (cnt_t > 0) {
                        float tsum = 0.0f;
#pragma unroll
                        for (int i = 0; i < 8; ++i) tsum += wsum[t][i];
                        acc[t] *= alpha_t[t];
                        m[t] = mnew_t[t];
                        l[t] = l[t] * alpha_t[t] + tsum;
                    }
                }
                for (int j = 0; j < cnt; ++j) {
                    const int cell = t0 + j;
                    const float vv = kv_cell_v(P, cell, dim, kv_local_head(h));
#pragma unroll
                    for (int t = 0; t < TB; ++t)
                        if (sh_sp[t] == target_sp && cell < sh_s1[t])
                            acc[t] = fmaf(sh[t * kQsaTileB + j], vv, acc[t]);
                }
            }
        }
    }
#pragma unroll
    for (int t = 0; t < TB; ++t) {
        float* part = qsa_part_b + (((size_t)t * kLocQHeads + h) * kQsaSplits + si) * (2 + kHeadDim);
        if (l[t] > 0.0f) {
            part[2 + dim] = acc[t];
            if (tid == 0) { part[0] = m[t]; part[1] = l[t]; }
        } else {
            part[2 + dim] = 0.0f;
            if (tid == 0) { part[0] = -1e30f; part[1] = 0.0f; }
        }
    }
    }
}

__global__ void k_qsa_attn_merge_b(const float* __restrict__ qsa_part_b,
                                   const float* __restrict__ qg_t, float* __restrict__ attn_o_t,
                                   gxi::BlockQ8_1* __restrict__ attn_o_q8 = nullptr) {
    GX_KACQ();
    const int h = (int)blockIdx.x;
    const int t = (int)blockIdx.y;
    const int dim = (int)threadIdx.x;
    const float* base = qsa_part_b + ((size_t)t * kLocQHeads + h) * kQsaSplits * (2 + kHeadDim);
    float m = -1e30f;
    for (int s = 0; s < kQsaSplits; ++s) m = fmaxf(m, base[(size_t)s * (2 + kHeadDim)]);
    float acc = 0.0f;
    float l = 0.0f;
    for (int s = 0; s < kQsaSplits; ++s) {
        const float* p = base + (size_t)s * (2 + kHeadDim);
        const float wgt = (p[1] > 0.0f) ? __expf(p[0] - m) : 0.0f;
        l = fmaf(wgt, p[1], l);
        acc = fmaf(wgt, p[2 + dim], acc);
    }
    const float* q = qg_t + (size_t)t * kQsaQLoc + (size_t)h * 512;
    const float val = (acc / l) * sigm_f(q[kHeadDim + dim]);
    const size_t out_idx = (size_t)t * kQsaOutKLoc + (size_t)h * kHeadDim + dim;
    attn_o_t[out_idx] = val;
    if (attn_o_q8) gxi::ibq_make_reg_warp(val, attn_o_q8 + (out_idx >> 5), dim & 31);
}

// 44.57 Phase 4B-2 + §52.1: separate pool layout (ring != nullptr) from active spilled paging.
static inline bool Q_kv_has_pager(const Args& P) { return P.kv_pager.ring != nullptr; }
static inline bool Q_kv_paged(const Args& P) {
    return P.kv_pager.ring != nullptr && !P.kv_pager_unspilled;
}

// v0.3.0 Pillar 1 (`P1` — FlatCake [N1] FC-CIO + DualPath [N6]):
// Collapses T serial per-token NVMe doorbells into a single coalesced window-union probe
// launched BEFORE QSA QKV GEMVs (overlapping CardPager HipFile P2P DMA with local QKV compute
// and completing wait_install strictly before QSA attn and tp2_ar_b P2P BAR exchanges).
// Tiny-pool-safe `subT` partitioner guarantees `subT * 513 <= vram_pages - safety` on < 32K
// pools (e.g. 528-page selftest) while running >= 32K pools in 1 doorbell/QSA-layer.
static inline bool tp2_qsa_paged_p1_b(Args* Pt, int T, const LayerAddr& A, BatchSpace& S, int L,
                                      hipStream_t s, gxi::BlockQ8_1* attn_o_q8,
                                      bool* out_has_attno_q8, const gxi::BlockQ8_1* mq8) {
    if (!gxt3_v03::p1_batch_decode_enabled() || !Q_kv_paged(Pt[0]) || dc_box::active_for_qsa(Pt[0], A)) return false;
    if (bt_seq_mode() || T < 2 || T > kMaxT || Pt[0].idx_qsave != nullptr) return false;

    const bool has_idx = (A.idx_on != 0 && Pt[0].idx_pool != nullptr);
    if (has_idx) {
        if (!A.idxq8.q || !A.idxk8.q || !S.idx_q_t || !S.idx_ktmp_t || !S.idx_sel_t ||
            !S.idx_nsel_t || !S.aux_isc || Pt[0].idx_blocks <= 0 ||
            !(t2_mask() & 32) || !w4f_prod::w4f_idx_cd_enabled()) {
            return false;
        }
    }

    int* sel_base = nullptr;
    if (has_idx) {
        const int qdim = gx::ActiveSpec::kIdxHeads * gx::ActiveSpec::kIdxDim;
        const int kdim = gx::ActiveSpec::kIdxDim;
        const int isl  = gx::ActiveSpec::global_kv_slot(L);
        float* ktmp_L  = S.idx_ktmp_t + (size_t)isl * (size_t)S.maxt * (size_t)kdim;

        const bool use_w6b_idx = (mq8 != nullptr) && ((w6c_idx::w6c_mask() & 4) != 0);
        bool q_ok = use_w6b_idx && w6b_batch::launch_gemv_q8_w6b(
            A.idxq8, mq8, S.idx_q_t, qdim, gx::ActiveSpec::kEmbd, T, qdim, s);
        if (!q_ok) {
            q_ok = tq8_b(A.idxq8, S.mixed, S.idx_q_t, qdim, gx::ActiveSpec::kEmbd,
                         T, gx::ActiveSpec::kEmbd, qdim, s);
        }
        if (!q_ok) return false;

        bool k_ok = use_w6b_idx && w6b_batch::launch_gemv_q8_w6b(
            A.idxk8, mq8, ktmp_L, kdim, gx::ActiveSpec::kEmbd, T, kdim, s);
        if (!k_ok) {
            k_ok = tq8_b(A.idxk8, S.mixed, ktmp_L, kdim, gx::ActiveSpec::kEmbd,
                         T, gx::ActiveSpec::kEmbd, kdim, s);
        }
        if (!k_ok) return false;

        d1_batch::k_idx_q_b<gx::ActiveSpec><<<dim3(gx::ActiveSpec::kIdxHeads, T), kdim, 0, s>>>(
            S.idx_q_t, (const float*)A.idx_qn, S.pos);
        d1_batch::k_idx_k_append_b<gx::ActiveSpec><<<1, kdim, 0, s>>>(
            T, ktmp_L, (const float*)A.idx_kn, Pt[0].idx_pool, Pt[0].idx_dead, Pt[0].idx_tail, S.pos);

        const int nbmax = Pt[0].idx_blocks > 0 ? Pt[0].idx_blocks : 1;
        const int sblk  = ((nbmax + 31) / 32 < 768) ? ((nbmax + 31) / 32) : 768;
        const int g_sc  = sblk > 0 ? sblk : 1;
#define GX_P1_IDXSC_CASE(N)                                                                      \
    case N:                                                                                      \
        if constexpr (kMaxT >= (N) && gx::ActiveSpec::kIdxHeads == 4 && gx::ActiveSpec::kIdxDim == 128) { \
            d1_batch::k_idx_score_fast_b<gx::ActiveSpec, N><<<g_sc, 128, 0, s>>>(                \
                Pt[0].idx_pool, Pt[0].idx_dead, S.idx_q_t, nbmax, S.pos, S.aux_isc);             \
        }                                                                                        \
        break
        switch (T) {
            GX_P1_IDXSC_CASE(2);  GX_P1_IDXSC_CASE(3);  GX_P1_IDXSC_CASE(4);  GX_P1_IDXSC_CASE(5);
            GX_P1_IDXSC_CASE(6);  GX_P1_IDXSC_CASE(7);  GX_P1_IDXSC_CASE(8);  GX_P1_IDXSC_CASE(9);
            GX_P1_IDXSC_CASE(10); GX_P1_IDXSC_CASE(11); GX_P1_IDXSC_CASE(12); GX_P1_IDXSC_CASE(13);
            GX_P1_IDXSC_CASE(14); GX_P1_IDXSC_CASE(15); GX_P1_IDXSC_CASE(16);
        }
#undef GX_P1_IDXSC_CASE

        sel_base = (int*)S.idx_sel_t;
        if (!w6c_idx::launch_idx_select_1blk<gx::ActiveSpec>(
                S.aux_isc, nbmax, gx::ActiveSpec::kIdxWidth, S.pos, sel_base, S.idx_nsel_t,
                T, 2056, s)) {
            for (int t = 0; t < T; ++t) {
                w4f_prod::launch_idx_select_cd<gx::ActiveSpec>(
                    S.aux_isc + (size_t)t * nbmax, nbmax, gx::ActiveSpec::kIdxWidth, S.pos + t,
                    sel_base + (size_t)t * 2056, S.idx_nsel_t + t, Pt[0].errflag, s);
            }
        }
    }

    // Launch slice-0 window-union pager probe BEFORE QKV GEMVs so CardPager P2P DMA overlaps QKV!
    const int subT_cap = gxt3_v03::p1_decode_sub_t(
        T, Pt[0].kv_pager.vram_pages, gxt3::kMaxMissPages, gxt3_v03::p1_strict_subt_enabled());
    const int subT0 = (subT_cap < T) ? subT_cap : T;
    gxt3_v03::k_kv_pager_probe_batch_v03<<<1, 256, 0, s>>>(
        Pt[0].kv_pager, S.pos, subT0, has_idx ? sel_base : nullptr,
        has_idx ? S.idx_nsel_t : nullptr, 2056, Pt[0].k8, Pt[0].v8,
        Pt[0].errflag, Pt[0].qsa_layer, /*is_spec=*/1);

    // Run QSA QKV GEMVs across all T tokens while slice-0 NVMe/HipFile P2P DMA is in flight.
    int qkv_rc = w6b_batch::launch_qsa_qkv_fused_q8_w6b<gx::ActiveSpec>(A, T, mq8, S.qg, S.kv, s);
    if (qkv_rc == 0)
        qkv_rc = d1_batch::launch_qsa_qkv_fused_b<gx::ActiveSpec>(Pt[0], A, T, S.mixed, S.qg, S.kv, s);
    if (qkv_rc == 0) {
        constexpr int kKvW = kLocKvHeads * kHeadDim;
        if (!w6b_batch::launch_gemv_q8_w6b(A.k8, mq8, S.kv + 0, kKvW, kEmbd, T, 2 * kKvW, s) &&
            !tq8_b(A.k8, S.mixed, S.kv + 0, kKvW, kEmbd, T, kEmbd, 2 * kKvW, s))
            for (int t = 0; t < T; ++t)
                tq8(A.k8, Pt[t].mixed, Pt[t].kv, kKvW, kEmbd, s, "attn_k");
        if (!w6b_batch::launch_gemv_q8_w6b(A.v8, mq8, S.kv + kKvW, kKvW, kEmbd, T, 2 * kKvW, s) &&
            !tq8_b(A.v8, S.mixed, S.kv + kKvW, kKvW, kEmbd, T, kEmbd, 2 * kKvW, s))
            for (int t = 0; t < T; ++t)
                tq8(A.v8, Pt[t].mixed, Pt[t].kv + kKvW, kKvW, kEmbd, s, "attn_v");
    }
    if (qkv_rc < 2) {
        if (!w6b_batch::launch_gemv_q8_w6b(A.qg8, mq8, S.qg, kQsaQLoc, kEmbd, T, kQsaQLoc, s) &&
            !tq8_b(A.qg8, S.mixed, S.qg, kQsaQLoc, kEmbd, T, kEmbd, kQsaQLoc, s))
            for (int t = 0; t < T; ++t)
                tq8(A.qg8, Pt[t].mixed, Pt[t].qg, kQsaQLoc, kEmbd, s, "attn_q");
    }

    constexpr int kKvStride = 2 * kLocKvHeads * kHeadDim;
    bool all_aoq8 = (attn_o_q8 != nullptr);
    for (int s0 = 0; s0 < T; s0 += subT_cap) {
        const int subT = ((T - s0) < subT_cap) ? (T - s0) : subT_cap;
        float* qg_sl  = S.qg + (size_t)s0 * (size_t)kQsaQLoc;
        float* kv_sl  = S.kv + (size_t)s0 * (size_t)kKvStride;
        const int* pos_sl  = S.pos + s0;
        const int* sel_sl  = has_idx ? (sel_base + (size_t)s0 * 2056u) : nullptr;
        const int* nsel_sl = has_idx ? (S.idx_nsel_t + s0) : nullptr;
        float* ao_f_sl     = S.attn_o + (size_t)s0 * (size_t)kQsaOutKLoc;
        gxi::BlockQ8_1* ao_q8_sl =
            attn_o_q8 ? (attn_o_q8 + (size_t)s0 * (size_t)(kQsaOutKLoc >> 5)) : nullptr;

        if (s0 > 0) {
            gxt3_v03::k_kv_pager_probe_batch_v03<<<1, 256, 0, s>>>(
                Pt[0].kv_pager, pos_sl, subT, sel_sl, nsel_sl, 2056,
                Pt[0].k8, Pt[0].v8, Pt[0].errflag, Pt[0].qsa_layer, /*is_spec=*/1);
        }
        gxt3::k_kv_pager_wait_install<<<1, 256, 0, s>>>(
            Pt[0].kv_pager, Pt[0].k8, Pt[0].v8, Pt[0].errflag, Pt[0].qsa_layer);
        k_qsa_prep_fused_b<<<dim3(kLocQHeads + kLocKvHeads, subT), 256, 0, s>>>(
            Pt[0], qg_sl, kv_sl, pos_sl);

        if (!s50_fast::launch_qsa_attn_gqa8_s50<gx::ActiveSpec>(
                Pt[0], subT, qg_sl, pos_sl, sel_sl, nsel_sl, has_idx ? 2056 : 0,
                S.qsa_part_b, ao_f_sl, ao_q8_sl, s)) {
            if constexpr (gx::ActiveSpec::kQsaHeadDim == 256) {
                if (has_idx) {
                    dim3 sq(kLocQHeads, kQsaSplits, subT);
                    if (w6c_idx::w6c_mask() & 8)
                        w6c_idx::k_qsa_attn_split_sparse_w6c<gx::ActiveSpec><<<sq, kHeadDim, kQsaTile * (int)sizeof(float), s>>>(
                            Pt[0], qg_sl, pos_sl, sel_sl, nsel_sl, S.qsa_part_b);
                    else
                        d1_batch::k_qsa_attn_split_sparse_b<gx::ActiveSpec><<<sq, kHeadDim, kQsaTile * (int)sizeof(float), s>>>(
                            Pt[0], qg_sl, pos_sl, sel_sl, nsel_sl, S.qsa_part_b);
                    d1_batch::k_qsa_attn_merge_d1<gx::ActiveSpec><<<dim3(kLocQHeads, subT), kHeadDim, 0, s>>>(
                        S.qsa_part_b, qg_sl, ao_f_sl, ao_q8_sl);
                } else {
                    all_aoq8 = false;
                    for (int lt = 0; lt < subT; ++lt) {
                        dim3 sq(kLocQHeads, kQsaSplits);
                        k_qsa_attn_split<<<sq, 256, kQsaTile * (int)sizeof(float), s>>>(Pt[s0 + lt]);
                        k_qsa_attn_merge<<<kLocQHeads, 256, 0, s>>>(Pt[s0 + lt]);
                    }
                }
            } else {
                all_aoq8 = false;
            }
        }
    }
    if (out_has_attno_q8) *out_has_attno_q8 = all_aoq8;
    GXH(hipGetLastError());
    return true;
}

static inline void tp2_qsa_attn_b(Args* Pt, int T, const LayerAddr& A, BatchSpace& S, int L,
                                  hipStream_t s, const d4_tree::TreeDesc* tree = nullptr,
                                  gxi::BlockQ8_1* attn_o_q8 = nullptr,
                                  bool* out_has_attno_q8 = nullptr,
                                  const gxi::BlockQ8_1* mq8 = nullptr,
                                  const MultiSlotDesc* ms = nullptr,
                                  const gx::v045::DynTreeMeta* d_dyntree = nullptr) {
    if (out_has_attno_q8) *out_has_attno_q8 = false;
    if (ms != nullptr) {
        const int ql = gx::ActiveSpec::global_kv_slot(L);
        k_qsa_prep_fused_ms<<<dim3(kLocQHeads + kLocKvHeads, T), 256, 0, s>>>(
            Pt[0], *ms, ql, S.qg, S.kv, S.pos);
        GXH(hipGetLastError());
        if (A.idx_on && Pt[0].idx_pool != nullptr) {
            bool idx_qk_done = false;
            if (mq8 && (w6c_idx::w6c_mask() & 4) && T >= 2 && T <= kMaxT &&
                A.idxq8.q && A.idxk8.q && S.idx_q_t && S.idx_ktmp_t && S.idx_sel_t &&
                S.idx_nsel_t && S.aux_isc && Pt[0].idx_blocks > 0) {
                const int qdim = gx::ActiveSpec::kIdxHeads * gx::ActiveSpec::kIdxDim;
                const int kdim = gx::ActiveSpec::kIdxDim;
                const int isl = gx::ActiveSpec::global_kv_slot(L);
                float* ktmp_L = S.idx_ktmp_t + (size_t)isl * (size_t)S.maxt * (size_t)kdim;
                if (w6b_batch::launch_gemv_q8_w6b(A.idxq8, mq8, S.idx_q_t, qdim,
                                                  gx::ActiveSpec::kEmbd, T, qdim, s) &&
                    w6b_batch::launch_gemv_q8_w6b(A.idxk8, mq8, ktmp_L, kdim,
                                                  gx::ActiveSpec::kEmbd, T, kdim, s)) {
                    idx_qk_done = true;
                }
            }
            if (d1_batch::launch_qsa_idx_ms_b<gx::ActiveSpec>(
                    Pt, T, A, S, *ms, L, s, attn_o_q8, idx_qk_done)) {
                if (out_has_attno_q8) *out_has_attno_q8 = (attn_o_q8 != nullptr);
                return;
            }
        }
        if (s50_fast::launch_qsa_attn_gqa8_ms<gx::ActiveSpec>(
                Pt[0], *ms, ql, T, S.qg, S.pos, nullptr, nullptr, 0, S.qsa_part_b, S.attn_o,
                attn_o_q8, s)) {
            if (out_has_attno_q8) *out_has_attno_q8 = (attn_o_q8 != nullptr);
            GXH(hipGetLastError());
            return;
        }
        return;
    }
    const bool dc_on = dc_box::active_for_qsa(Pt[0], A);
    if (d_dyntree != nullptr && !dc_on) {
        bool dy_aoq8 = false;
        if (gx::v045::launch_qsa_dyntree_v045_ex<gx::ActiveSpec>(Pt, d_dyntree, T, A, S, L, s,
                                                                 nullptr, nullptr, attn_o_q8, mq8,
                                                                 &dy_aoq8)) {
            if (out_has_attno_q8) *out_has_attno_q8 = dy_aoq8;
            return;
        }
    }
    if (tree != nullptr && tree->valid() && !Q_kv_paged(Pt[0]) && !dc_on) {
        if (d4_tree::launch_qsa_tree_b<gx::ActiveSpec>(Pt, *tree, A, S, L, s)) return;
    }
    if (Q_kv_paged(Pt[0])) {
        // 44.57 + §49.4 (NV-3) + §50.2 + §52.1: match T=1 s50/w6c QSA + attn_o_q8 quantization
        // so spilled paged verify is 0-ULP identical to T=1, unspilled fast path, and NVMe-OFF!
        const bool use_w6c_paged = (w6c_idx::w6c_mask() & 1) && (Pt[0].s2_mask & 2) && (attn_o_q8 != nullptr);
        bool used_ao_q8 = false;
        for (int t = 0; t < T; ++t) {
            Args& Q = Pt[t];
            if (dc_on) {
                int* dc_sel  = dc_box::sel_ptr(Q.rank);
                int* dc_nsel = dc_box::nsel_ptr(Q.rank);
                dc_box::launch_q_norm_rope_t1<gx::ActiveSpec>(Q, s);
                dc_box::launch_select_t1<gx::ActiveSpec>(Q, Q.qsa_layer, Q.qg, Q.cur_pos,
                                                         dc_sel, dc_nsel, s);
                gxt3::k_kv_pager_probe<<<1, 256, 0, s>>>(Q.kv_pager, Q.cur_pos, dc_sel, dc_nsel,
                                                         Q.k8, Q.v8, Q.errflag, Q.qsa_layer, 1, 1);
                gxt3::k_kv_pager_wait_install<<<1, 256, 0, s>>>(Q.kv_pager, Q.k8, Q.v8, Q.errflag,
                                                                Q.qsa_layer);
                dc_box::launch_k_norm_rope_store_t1<gx::ActiveSpec>(Q, s);
                dc_box::launch_update_t1<gx::ActiveSpec>(Q, Q.qsa_layer, Q.cur_pos, s);
                Q.idx_sel  = dc_sel;
                Q.idx_nsel = dc_nsel;
            } else {
                const void* t_xq8 = mq8 ? (const void*)(mq8 + (size_t)t * (kEmbd >> 5)) : nullptr;
                tp2_idx_step(Q, A, s, t_xq8);
                if (A.idx_on && Pt[0].idx_pool != nullptr && S.idx_ktmp_t != nullptr)
                    GXH(hipMemcpyAsync(S.idx_ktmp_t + ((size_t)gx::ActiveSpec::global_kv_slot(L) * S.maxt + t) * 128,
                                       Q.idx_ktmp, 128 * sizeof(float), hipMemcpyDeviceToDevice, s));
                gxt3::k_kv_pager_probe<<<1, 256, 0, s>>>(Q.kv_pager, Q.cur_pos, Q.idx_sel, Q.idx_nsel,
                                                         Q.k8, Q.v8, Q.errflag, Q.qsa_layer, 1);
                gxt3::k_kv_pager_wait_install<<<1, 256, 0, s>>>(Q.kv_pager, Q.k8, Q.v8, Q.errflag,
                                                                Q.qsa_layer);
                k_qsa_prep_fused<<<kLocQHeads + kLocKvHeads, 256, 0, s>>>(Q);
            }
            gxi::BlockQ8_1* ao_q8_t =
                attn_o_q8 ? (attn_o_q8 + (size_t)t * (kQsaOutKLoc >> 5)) : nullptr;
            if (gx::v04::w2::v04_w2_sub_for_t(gx::v04::w2::kW2BitQsaAttn, T) &&
                gx::v04::w2::launch_v04_qsa_wmma<gx::ActiveSpec>(
                    Q, 1, Q.qg, Q.cur_pos, Q.idx_sel, Q.idx_nsel, 2056, Q.qsa_part, Q.attn_o,
                    ao_q8_t, s)) {
                if (t == 0) used_ao_q8 = (ao_q8_t != nullptr);
            } else if (s50_fast::launch_qsa_attn_gqa8_s50<gx::ActiveSpec>(
                    Q, 1, Q.qg, Q.cur_pos, Q.idx_sel, Q.idx_nsel, 2056, Q.qsa_part, Q.attn_o,
                    ao_q8_t, s)) {
                if (t == 0) used_ao_q8 = (ao_q8_t != nullptr);
            } else if (use_w6c_paged) {
                Args Qw = Q;
                Qw.attn_o_q8 = (void*)ao_q8_t;
                w6c_idx::launch_qsa_attn_auto_w6c<gx::ActiveSpec>(Qw, -1, s);
                if (t == 0) used_ao_q8 = true;
            } else {
                dim3 sqb(kLocQHeads, kQsaSplits);
                k_qsa_attn_split<<<sqb, 256, kQsaTile * (int)sizeof(float), s>>>(Q);
                k_qsa_attn_merge<<<kLocQHeads, 256, 0, s>>>(Q);
            }
        }
        if (used_ao_q8 && out_has_attno_q8) *out_has_attno_q8 = true;
        GXH(hipGetLastError());
        return;
    }
    if (!(bt_new_mask() & 2)) {
        for (int t = 0; t < T; ++t) {
            k_qsa_prep_fused<<<kLocQHeads + kLocKvHeads, 256, 0, s>>>(Pt[t]);
            if (dc_on) {
                int* dc_sel  = dc_box::sel_ptr(Pt[t].rank);
                int* dc_nsel = dc_box::nsel_ptr(Pt[t].rank);
                dc_box::launch_update_t1<gx::ActiveSpec>(Pt[t], Pt[t].qsa_layer, Pt[t].cur_pos, s);
                dc_box::launch_select_t1<gx::ActiveSpec>(Pt[t], Pt[t].qsa_layer, Pt[t].qg,
                                                         Pt[t].cur_pos, dc_sel, dc_nsel, s);
                Pt[t].idx_sel  = dc_sel;
                Pt[t].idx_nsel = dc_nsel;
            } else {
                tp2_idx_step(Pt[t], A, s);
                if (A.idx_on && Pt[0].idx_pool != nullptr && S.idx_ktmp_t != nullptr)
                    GXH(hipMemcpyAsync(S.idx_ktmp_t + ((size_t)gx::ActiveSpec::global_kv_slot(L) * S.maxt + t) * 128,
                                       Pt[t].idx_ktmp, 128 * sizeof(float), hipMemcpyDeviceToDevice, s));
            }
            dim3 sq(kLocQHeads, kQsaSplits);
            k_qsa_attn_split<<<sq, 256, kQsaTile * (int)sizeof(float), s>>>(Pt[t]);
            k_qsa_attn_merge<<<kLocQHeads, 256, 0, s>>>(Pt[t]);
        }
        GXH(hipGetLastError());
        return;
    }
    k_qsa_prep_fused_b<<<dim3(kLocQHeads + kLocKvHeads, T), 256, 0, s>>>(Pt[0], S.qg, S.kv, S.pos);
    GXH(hipGetLastError());
    if (dc_on) {
        int* dc_sel_t  = dc_box::sel_ptr(Pt[0].rank);
        int* dc_nsel_t = dc_box::nsel_ptr(Pt[0].rank);
        dc_box::launch_update_batch<gx::ActiveSpec>(Pt[0], Pt[0].qsa_layer, S.pos, T, s);
        dc_box::launch_select_batch<gx::ActiveSpec>(Pt[0], Pt[0].qsa_layer, S.qg, S.pos, T,
                                                    dc_sel_t, dc_nsel_t, dc_box::kSelStride, s);
        if (gx::v04::w2::v04_w2_sub_for_t(gx::v04::w2::kW2BitQsaAttn, T) &&
            gx::v04::w2::launch_v04_qsa_wmma<gx::ActiveSpec>(
                Pt[0], T, S.qg, S.pos, dc_sel_t, dc_nsel_t, dc_box::kSelStride,
                S.qsa_part_b, S.attn_o, attn_o_q8, s)) {
            if (out_has_attno_q8) *out_has_attno_q8 = (attn_o_q8 != nullptr);
            GXH(hipGetLastError());
            return;
        }
        if (s50_fast::launch_qsa_attn_gqa8_s50<gx::ActiveSpec>(
                Pt[0], T, S.qg, S.pos, dc_sel_t, dc_nsel_t, dc_box::kSelStride,
                S.qsa_part_b, S.attn_o, attn_o_q8, s)) {
            if (out_has_attno_q8) *out_has_attno_q8 = (attn_o_q8 != nullptr);
            GXH(hipGetLastError());
            return;
        }
        if constexpr (gx::ActiveSpec::kQsaHeadDim == 256) {
            const dim3 sq(kLocQHeads, kQsaSplits, T);
            w6c_idx::k_qsa_attn_split_sparse_w6c<gx::ActiveSpec>
                <<<sq, 256, kQsaTile * (int)sizeof(float), s>>>(
                    Pt[0], S.qg, S.pos, dc_sel_t, dc_nsel_t, S.qsa_part_b);
            k_qsa_attn_merge_b<<<dim3(kLocQHeads, T), 256, 0, s>>>(S.qsa_part_b, S.qg, S.attn_o,
                                                                   attn_o_q8);
            if (out_has_attno_q8) *out_has_attno_q8 = (attn_o_q8 != nullptr);
            GXH(hipGetLastError());
            return;
        } else {
            if (out_has_attno_q8) *out_has_attno_q8 = false;
            return;
        }
    }
    if (A.idx_on && Pt[0].idx_pool != nullptr) {
        bool idx_qk_done = false;
        if (mq8 && (w6c_idx::w6c_mask() & 4) && (d1_batch::d1_mask() & 32) && !bt_seq_mode() &&
            T >= 2 && T <= kMaxT && A.idxq8.q && A.idxk8.q && Pt[0].idx_qsave == nullptr &&
            S.idx_q_t && S.idx_ktmp_t && S.idx_sel_t && S.idx_nsel_t && S.aux_isc &&
            Pt[0].idx_blocks > 0 && (t2_mask() & 32) && w4f_prod::w4f_idx_cd_enabled()) {
            const int qdim = gx::ActiveSpec::kIdxHeads * gx::ActiveSpec::kIdxDim;
            const int kdim = gx::ActiveSpec::kIdxDim;
            const int isl = gx::ActiveSpec::global_kv_slot(L);
            float* ktmp_L = S.idx_ktmp_t + (size_t)isl * (size_t)S.maxt * (size_t)kdim;
            if (w6b_batch::launch_gemv_q8_w6b(A.idxq8, mq8, S.idx_q_t, qdim, gx::ActiveSpec::kEmbd,
                                              T, qdim, s) &&
                w6b_batch::launch_gemv_q8_w6b(A.idxk8, mq8, ktmp_L, kdim, gx::ActiveSpec::kEmbd,
                                              T, kdim, s)) {
                idx_qk_done = true;
            }
        }
        if (d1_batch::launch_qsa_idx_b<gx::ActiveSpec>(Pt, T, A, S, L, s, attn_o_q8, idx_qk_done)) {
            if (out_has_attno_q8) *out_has_attno_q8 = (attn_o_q8 != nullptr);
            return;
        }
        // Exact block-4 ReLU indexer: advance pooled keys & run sparse selection per token.
        for (int t = 0; t < T; ++t) {
            tp2_idx_step(Pt[t], A, s);
            if (A.idx_on && Pt[0].idx_pool != nullptr && S.idx_ktmp_t != nullptr)
                GXH(hipMemcpyAsync(S.idx_ktmp_t + ((size_t)gx::ActiveSpec::global_kv_slot(L) * S.maxt + t) * 128,
                                   Pt[t].idx_ktmp, 128 * sizeof(float), hipMemcpyDeviceToDevice, s));
            dim3 sq(kLocQHeads, kQsaSplits);
            k_qsa_attn_split<<<sq, 256, kQsaTile * (int)sizeof(float), s>>>(Pt[t]);
            k_qsa_attn_merge<<<kLocQHeads, 256, 0, s>>>(Pt[t]);
        }
        GXH(hipGetLastError());
        return;
    }
    if (!bt_seq_mode() && T >= 2 && T <= kMaxT) {
        if (gx::v04::w2::v04_w2_sub_for_t(gx::v04::w2::kW2BitQsaAttn, T) &&
            gx::v04::w2::launch_v04_qsa_wmma<gx::ActiveSpec>(
                Pt[0], T, S.qg, S.pos, nullptr, nullptr, 0, S.qsa_part_b, S.attn_o,
                attn_o_q8, s)) {
            if (out_has_attno_q8) *out_has_attno_q8 = (attn_o_q8 != nullptr);
            GXH(hipGetLastError());
            return;
        }
        if (s50_fast::launch_qsa_attn_gqa8_s50<gx::ActiveSpec>(
                Pt[0], T, S.qg, S.pos, nullptr, nullptr, 0, S.qsa_part_b, S.attn_o,
                attn_o_q8, s)) {
            if (out_has_attno_q8) *out_has_attno_q8 = (attn_o_q8 != nullptr);
            GXH(hipGetLastError());
            return;
        }
        dim3 sq(kLocQHeads, kQsaSplits);
        const size_t smem = (size_t)T * kQsaTileB * sizeof(float);
        switch (T) {
            case 2: k_qsa_attn_split_b<2><<<sq, 256, smem, s>>>(Pt[0], S.qg, S.pos, S.qsa_part_b); break;
            case 3: k_qsa_attn_split_b<3><<<sq, 256, smem, s>>>(Pt[0], S.qg, S.pos, S.qsa_part_b); break;
            case 4: k_qsa_attn_split_b<4><<<sq, 256, smem, s>>>(Pt[0], S.qg, S.pos, S.qsa_part_b); break;
            case 5: k_qsa_attn_split_b<5><<<sq, 256, smem, s>>>(Pt[0], S.qg, S.pos, S.qsa_part_b); break;
            case 6: k_qsa_attn_split_b<6><<<sq, 256, smem, s>>>(Pt[0], S.qg, S.pos, S.qsa_part_b); break;
            case 7: k_qsa_attn_split_b<7><<<sq, 256, smem, s>>>(Pt[0], S.qg, S.pos, S.qsa_part_b); break;
            case 8: k_qsa_attn_split_b<8><<<sq, 256, smem, s>>>(Pt[0], S.qg, S.pos, S.qsa_part_b); break;
            case 9: if constexpr (kMaxT >= 9) { k_qsa_attn_split_b<9><<<sq, 256, smem, s>>>(Pt[0], S.qg, S.pos, S.qsa_part_b); } break;
            case 10: if constexpr (kMaxT >= 10) { k_qsa_attn_split_b<10><<<sq, 256, smem, s>>>(Pt[0], S.qg, S.pos, S.qsa_part_b); } break;
            case 11: if constexpr (kMaxT >= 11) { k_qsa_attn_split_b<11><<<sq, 256, smem, s>>>(Pt[0], S.qg, S.pos, S.qsa_part_b); } break;
            case 12: if constexpr (kMaxT >= 12) { k_qsa_attn_split_b<12><<<sq, 256, smem, s>>>(Pt[0], S.qg, S.pos, S.qsa_part_b); } break;
            case 13: if constexpr (kMaxT >= 13) { k_qsa_attn_split_b<13><<<sq, 256, smem, s>>>(Pt[0], S.qg, S.pos, S.qsa_part_b); } break;
            case 14: if constexpr (kMaxT >= 14) { k_qsa_attn_split_b<14><<<sq, 256, smem, s>>>(Pt[0], S.qg, S.pos, S.qsa_part_b); } break;
            case 15: if constexpr (kMaxT >= 15) { k_qsa_attn_split_b<15><<<sq, 256, smem, s>>>(Pt[0], S.qg, S.pos, S.qsa_part_b); } break;
            case 16: if constexpr (kMaxT >= 16) { k_qsa_attn_split_b<16><<<sq, 256, smem, s>>>(Pt[0], S.qg, S.pos, S.qsa_part_b); } break;
        }
        k_qsa_attn_merge_b<<<dim3(kLocQHeads, T), 256, 0, s>>>(S.qsa_part_b, S.qg, S.attn_o,
                                                               attn_o_q8);
        if (out_has_attno_q8) *out_has_attno_q8 = (attn_o_q8 != nullptr);
        GXH(hipGetLastError());
        return;
    }
    for (int t = 0; t < T; ++t) {
        dim3 sq(kLocQHeads, kQsaSplits);
        k_qsa_attn_split<<<sq, 256, kQsaTile * (int)sizeof(float), s>>>(Pt[t]);
        k_qsa_attn_merge<<<kLocQHeads, 256, 0, s>>>(Pt[t]);
    }
    GXH(hipGetLastError());
}

// ---------------------------------------------------------------- §44.28 single-walk batched MoE
// Unique local-expert table across the T tokens of the window (used by BOTH Q2_0 AND native IQ).
__global__ void k_moe_uniq_b(const int* __restrict__ ids, const int* __restrict__ nl, int T,
                             int* __restrict__ uniq_li, int* __restrict__ uslot,
                             unsigned* __restrict__ umask, int* __restrict__ ucount) {
    GX_KACQ();
    if (blockIdx.x != 0 || threadIdx.x != 0) return;
    int u = 0;
    for (int t = 0; t < T; ++t) {
        const int n = nl[t];
        for (int j = 0; j < n; ++j) {
            const int li = tp_local_expert(ids[t * kTopK + j]);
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

// ---- Q2_0 routed experts (ex_gb == 0): unique-expert single-walk gate+up & direct-fold down ----
template <int TB>
__global__ void k_moe_gu_q2_b(Args P, const float* __restrict__ mixed, float* __restrict__ hbuf,
                              const int* __restrict__ uniq_li, const unsigned* __restrict__ umask,
                              const int* __restrict__ uslot, const int* __restrict__ ucount) {
    GX_KACQ();
    const int u = (int)blockIdx.y;
    if (u >= *ucount) return;
    const int nw = (int)(blockDim.x >> 5);
    const int wid = (int)(threadIdx.x >> 5);
    const int lane = (int)(threadIdx.x & 31u);
    const int r = (int)blockIdx.x * nw + wid;
    if (r >= kFfn) return;
    const int li = uniq_li[u];
    const unsigned mask = umask[u];
    const uint8_t* ex = (const uint8_t*)P.lay[0].exps + (int64_t)li * kExpertBytes;
    const int sub = lane >> 2;
    const int part = lane & 3;
    const int64_t nb = kEmbd >> 6;
    const int64_t cb = kEmbd >> 2;
    const int64_t xo = 16 * (int64_t)part;
    const uint8_t* cg = ex + (int64_t)r * cb;
    const uint8_t* cu = cg + kExpertMatBytes;
    const uint16_t* sg = (const uint16_t*)(ex + (int64_t)kFfn * cb) + (int64_t)r * nb;
    const uint16_t* su =
        (const uint16_t*)(ex + kExpertMatBytes + (int64_t)kFfn * cb) + (int64_t)r * nb;
    float ag[TB], au[TB];
#pragma unroll
    for (int t = 0; t < TB; ++t) { ag[t] = 0.0f; au[t] = 0.0f; }
    for (int64_t b = sub; b < nb; b += 8) {
        const uint32_t wg = *(const uint32_t*)(cg + b * 16 + 4 * part);
        const uint32_t wu = *(const uint32_t*)(cu + b * 16 + 4 * part);
        const float dg = h2f(sg[b]);
        const float du = h2f(su[b]);
#pragma unroll
        for (int t = 0; t < TB; ++t) {
            if (!((mask >> t) & 1u)) continue;
            float xv[16];
            const float* xp = mixed + (int64_t)t * kEmbd + (b << 6) + xo;
            ld_x8f(xp, xv);
            ld_x8f(xp + 8, xv + 8);
            float sx = 0.0f;
#pragma unroll
            for (int i = 0; i < 16; ++i) sx += xv[i];
            float qg = 0.0f, qu = 0.0f;
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                qg = fmaf((float)((wg >> (2 * i)) & 3u), xv[i], qg);
                qu = fmaf((float)((wu >> (2 * i)) & 3u), xv[i], qu);
            }
            ag[t] += dg * (qg - sx);
            au[t] += du * (qu - sx);
        }
    }
#pragma unroll
    for (int t = 0; t < TB; ++t) {
        if (!((mask >> t) & 1u)) continue;
        ag[t] = warp_red(ag[t]);
        au[t] = warp_red(au[t]);
        if (lane == 0) {
            const int j = uslot[u * TB + t];
            hbuf[((int64_t)t * kTopK + j) * kFfn + r] = silu_f(ag[t]) * au[t];
        }
    }
}

// 320-block direct-fold Q2_0 down projection: walks every unique expert ONCE, stores warp-local
// slot partials into 2.5 KB LDS, then folds ascending j = 0..nl[t]-1 => ZERO parts buffer,
// ZERO combine launch, 0-ULP bit-exact to k_moe_down1!
template <int TB>
__global__ void k_moe_down_q2_b(Args P, const float* __restrict__ hbuf,
                                const float* __restrict__ lw, const int* __restrict__ nl,
                                float* __restrict__ routed, const int* __restrict__ uniq_li,
                                const unsigned* __restrict__ umask, const int* __restrict__ uslot,
                                const int* __restrict__ ucount) {
    GX_KACQ();
    __shared__ float s_part[8 * TB * kTopK];   // <= 2.5 KB at TB=8
    const int nw = (int)(blockDim.x >> 5);
    const int wid = (int)(threadIdx.x >> 5);
    const int lane = (int)(threadIdx.x & 31u);
    const int r = (int)blockIdx.x * nw + wid;
    if (r >= kEmbd) return;
    const int sub = lane >> 2;
    const int part = lane & 3;
    const int64_t nb = kFfn >> 6;
    const int64_t cb = kFfn >> 2;
    const int64_t xo = 16 * (int64_t)part;
    const int uc = *ucount;
    const uint8_t* ex_all = (const uint8_t*)P.lay[0].exps;
    for (int u = 0; u < uc; ++u) {
        const unsigned mask = umask[u];
        const uint8_t* ex = ex_all + (int64_t)uniq_li[u] * kExpertBytes;
        const uint8_t* base = ex + 2 * kExpertMatBytes;
        const uint8_t* cd = base + (int64_t)r * cb;
        const uint16_t* sd = (const uint16_t*)(base + (int64_t)kEmbd * cb) + (int64_t)r * nb;
        float a[TB];
#pragma unroll
        for (int t = 0; t < TB; ++t) a[t] = 0.0f;
        for (int64_t b = sub; b < nb; b += 8) {
            const uint32_t w = *(const uint32_t*)(cd + b * 16 + 4 * part);
            const float d = h2f(sd[b]);
#pragma unroll
            for (int t = 0; t < TB; ++t) {
                if (!((mask >> t) & 1u)) continue;
                const int j = uslot[u * TB + t];
                const float* h = hbuf + ((int64_t)t * kTopK + j) * kFfn + (b << 6) + xo;
                float xv[16];
                ld_x8f(h, xv);
                ld_x8f(h + 8, xv + 8);
                float sx = 0.0f;
#pragma unroll
                for (int i = 0; i < 16; ++i) sx += xv[i];
                float q = 0.0f;
#pragma unroll
                for (int i = 0; i < 16; ++i) q = fmaf((float)((w >> (2 * i)) & 3u), xv[i], q);
                a[t] += d * (q - sx);
            }
        }
#pragma unroll
        for (int t = 0; t < TB; ++t) {
            if (!((mask >> t) & 1u)) continue;
            const float vr = warp_red(a[t]);
            if (lane == 0) {
                const int j = uslot[u * TB + t];
                s_part[(wid * TB + t) * kTopK + j] = vr;
            }
        }
    }
    if (lane == 0) {
#pragma unroll
        for (int t = 0; t < TB; ++t) {
            const int n = nl[t];
            float acc = 0.0f;
            for (int j = 0; j < n; ++j) {
                // §45.2: a zero weight marks a slot peeled off to the 7800X3D pool, whose LDS
                // partial was never written -> skip instead of folding uninitialised memory.
                const float w = lw[t * kTopK + j];
                if (w != 0.0f) acc = fmaf(w, s_part[(wid * TB + t) * kTopK + j], acc);
            }
            routed[(int64_t)t * kEmbd + r] = acc;
        }
    }
}

// ---- Native IQ routed experts (ex_gb != 0): single-decode multi-token dot32_b ----
// Decodes every 32-value sub-block ONCE (reading VRAM or mapped-host PCIe ONCE!) and dots all
// active tokens in `mask` using a local per-sub-block `sub[TB]` accumulator added to `acc[TB]`
// at the end — matching gx::iqmoe::dot32's exact FP32 summation tree to 0 ULP!
template <int TB>
GXK void iq_dot32_b(const uint8_t* __restrict__ row, int64_t sb, int type,
                    const float* const* __restrict__ xp, unsigned mask, float acc[TB]) {
    const int64_t xoff = sb << 5;
    float sub[TB];
#pragma unroll
    for (int t = 0; t < TB; ++t) sub[t] = 0.0f;
    if (type == (int)kT_IQ4_NL) {
        const uint8_t* blk = row + (sb * 18);
        const float d = gx::iqmoe::iq_h2f(*(const uint16_t*)blk);
        const uint8_t* qs = blk + 2;
#pragma unroll 4
        for (int g = 0; g < 4; ++g) {
            const uint32_t q4 = gx::iqmoe::iq_ld_u32_unaligned(qs + 4 * g);
            const uint32_t wlo = gx::iqmoe::iq_lut4_iq4nl(q4 & 0x0F0F0F0Fu);
            const uint32_t whi = gx::iqmoe::iq_lut4_iq4nl((q4 >> 4) & 0x0F0F0F0Fu);
            const int j0 = 4 * g;
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const float w0 = d * (float)(int8_t)(wlo >> (8 * k));
                const float w1 = d * (float)(int8_t)(whi >> (8 * k));
#pragma unroll
                for (int t = 0; t < TB; ++t) {
                    if (!((mask >> t) & 1u)) continue;
                    const float* xv = xp[t] + xoff;
                    sub[t] = fmaf(w0, xv[j0 + k], sub[t]);
                    sub[t] = fmaf(w1, xv[j0 + k + 16], sub[t]);
                }
            }
        }
    } else if (type == (int)kT_IQ2_S) {
        const uint8_t* blk = row + (sb >> 3) * 82;
        const int ib = (int)(sb & 7);
        const float d = gx::iqmoe::iq_h2f(*(const uint16_t*)blk);
        const uint8_t* qs = blk + 2;
        const uint8_t* qh = blk + 66;
        const uint8_t* sc = blk + 74;
        const float db0 = d * (0.5f + (float)(sc[ib] & 0xf)) * 0.25f;
        const float db1 = d * (0.5f + (float)(sc[ib] >> 4)) * 0.25f;
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const float dl = (l < 2) ? db0 : db1;
            const uint32_t gi =
                (uint32_t)qs[4 * ib + l] | (((uint32_t)qh[ib] << (8 - 2 * l)) & 0x300u);
            const uint64_t g = gxiq::iq2s_grid[gi & 1023u];
            const uint8_t sg = qs[32 + 4 * ib + l];
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float w = (float)(int)((g >> (8 * j)) & 0xFFull);
                const float dls = dl * ((sg & (1u << j)) ? -1.0f : 1.0f);
#pragma unroll
                for (int t = 0; t < TB; ++t) {
                    if (!((mask >> t) & 1u)) continue;
                    sub[t] = fmaf(dls, w * xp[t][xoff + 8 * l + j], sub[t]);
                }
            }
        }
    } else if (type == (int)kT_IQ3_S) {
        const uint8_t* blk = row + (sb >> 3) * 110;
        const int pair = (int)((sb & 7) >> 1);
        const int half = (int)(sb & 1);
        const float d = gx::iqmoe::iq_h2f(*(const uint16_t*)blk);
        const uint8_t* qh = blk + 66;
        const uint8_t* signs = blk + 74;
        const uint8_t* sc = blk + 106;
        const int scb = sc[pair];
        const float db = d * (1.0f + 2.0f * (float)(half == 0 ? (scb & 0xf) : (scb >> 4)));
        const uint32_t qhb = qh[2 * pair + half];
        const uint8_t* qs = blk + 2 + 16 * pair + 8 * half;
        const uint8_t* sgp = signs + 8 * pair + 4 * half;
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint32_t i1 = (uint32_t)qs[2 * l + 0] | ((qhb << (8 - 2 * l)) & 256u);
            const uint32_t i2 = (uint32_t)qs[2 * l + 1] | ((qhb << (7 - 2 * l)) & 256u);
            const uint32_t g1 = gxiq::iq3s_grid[i1 & 511u];
            const uint32_t g2 = gxiq::iq3s_grid[i2 & 511u];
            const uint8_t sg = sgp[l];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float w1 = (float)(int)((g1 >> (8 * j)) & 0xFFu);
                const float w2 = (float)(int)((g2 >> (8 * j)) & 0xFFu);
                const float dbs1 = db * ((sg & (1u << j)) ? -1.0f : 1.0f);
                const float dbs2 = db * ((sg & (1u << (j + 4))) ? -1.0f : 1.0f);
#pragma unroll
                for (int t = 0; t < TB; ++t) {
                    if (!((mask >> t) & 1u)) continue;
                    const float* xx = xp[t] + xoff + 8 * l;
                    sub[t] = fmaf(dbs1, w1 * xx[j], sub[t]);
                    sub[t] = fmaf(dbs2, w2 * xx[j + 4], sub[t]);
                }
            }
        }
    } else if (type == (int)kT_IQ3_XXS) {
        const uint8_t* blk = row + (sb >> 3) * 98;
        const int ib = (int)(sb & 7);
        const float d = gx::iqmoe::iq_h2f(*(const uint16_t*)blk);
        const uint8_t* qs = blk + 2;
        const uint32_t aux32 = gx::iqmoe::iq_ld_u32_unaligned(blk + 66 + 4 * ib);
        const float db = d * (0.5f + (float)(aux32 >> 28)) * 0.5f;
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint8_t sg = gxiq::ksigns_iq2xs[(aux32 >> (7 * l)) & 127u];
            const uint32_t g1 = gxiq::iq3xxs_grid[qs[8 * ib + 2 * l + 0]];
            const uint32_t g2 = gxiq::iq3xxs_grid[qs[8 * ib + 2 * l + 1]];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float w1 = (float)(int)((g1 >> (8 * j)) & 0xFFu);
                const float w2 = (float)(int)((g2 >> (8 * j)) & 0xFFu);
                const float dbs1 = db * ((sg & (1u << j)) ? -1.0f : 1.0f);
                const float dbs2 = db * ((sg & (1u << (j + 4))) ? -1.0f : 1.0f);
#pragma unroll
                for (int t = 0; t < TB; ++t) {
                    if (!((mask >> t) & 1u)) continue;
                    const float* xx = xp[t] + xoff + 8 * l;
                    sub[t] = fmaf(dbs1, w1 * xx[j], sub[t]);
                    sub[t] = fmaf(dbs2, w2 * xx[j + 4], sub[t]);
                }
            }
        }
    } else if (type == (int)kT_IQ4_XS) {
        const uint8_t* blk = row + (sb >> 3) * 136;
        const int ib = (int)(sb & 7);
        const float d = gx::iqmoe::iq_h2f(*(const uint16_t*)blk);
        const uint32_t scales_h = *(const uint16_t*)(blk + 2);
        const uint8_t* scales_l = blk + 4;
        const uint8_t* qs = blk + 8 + 16 * ib;
        const int ls = (int)((scales_l[ib >> 1] >> (4 * (ib & 1))) & 0xf) |
                       (int)(((scales_h >> (2 * ib)) & 3u) << 4);
        const float dl = d * (float)(ls - 32);
#pragma unroll 4
        for (int g = 0; g < 4; ++g) {
            const uint32_t q4 = gx::iqmoe::iq_ld_u32_unaligned(qs + 4 * g);
            const uint32_t wlo = gx::iqmoe::iq_lut4_iq4nl(q4 & 0x0F0F0F0Fu);
            const uint32_t whi = gx::iqmoe::iq_lut4_iq4nl((q4 >> 4) & 0x0F0F0F0Fu);
            const int j0 = 4 * g;
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const float w0 = dl * (float)(int8_t)(wlo >> (8 * k));
                const float w1 = dl * (float)(int8_t)(whi >> (8 * k));
#pragma unroll
                for (int t = 0; t < TB; ++t) {
                    if (!((mask >> t) & 1u)) continue;
                    const float* xv = xp[t] + xoff;
                    sub[t] = fmaf(w0, xv[j0 + k], sub[t]);
                    sub[t] = fmaf(w1, xv[j0 + k + 16], sub[t]);
                }
            }
        }
    } else if (type == (int)kT_Q5_0) {
        const uint8_t* blk = row + sb * 22;
        const float d = gx::iqmoe::iq_h2f(*(const uint16_t*)blk);
        const uint32_t qh = gx::iqmoe::iq_ld_u32_unaligned(blk + 2);
        const uint8_t* qs = blk + 6;
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            const int xh0 = (int)(((qh >> j) << 4) & 0x10u);
            const int xh1 = (int)((qh >> (j + 12)) & 0x10u);
            const float w0 = d * ((float)((int)(qs[j] & 0x0f) | xh0) - 16.0f);
            const float w1 = d * ((float)((int)(qs[j] >> 4) | xh1) - 16.0f);
#pragma unroll
            for (int t = 0; t < TB; ++t) {
                if (!((mask >> t) & 1u)) continue;
                const float* xv = xp[t] + xoff;
                sub[t] = fmaf(w0, xv[j], sub[t]);
                sub[t] = fmaf(w1, xv[j + 16], sub[t]);
            }
        }
    } else if (type == (int)kT_Q5_1) {
        const uint8_t* blk = row + sb * 24;
        const float d = gx::iqmoe::iq_h2f(*(const uint16_t*)blk);
        const float m = gx::iqmoe::iq_h2f(*(const uint16_t*)(blk + 2));
        const uint32_t qh = gx::iqmoe::iq_ld_u32_unaligned(blk + 4);
        const uint8_t* qs = blk + 8;
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            const int xh0 = (int)(((qh >> j) << 4) & 0x10u);
            const int xh1 = (int)((qh >> (j + 12)) & 0x10u);
            const float w0 = fmaf(d, (float)((int)(qs[j] & 0x0f) | xh0), m);
            const float w1 = fmaf(d, (float)((int)(qs[j] >> 4) | xh1), m);
#pragma unroll
            for (int t = 0; t < TB; ++t) {
                if (!((mask >> t) & 1u)) continue;
                const float* xv = xp[t] + xoff;
                sub[t] = fmaf(w0, xv[j], sub[t]);
                sub[t] = fmaf(w1, xv[j + 16], sub[t]);
            }
        }
    } else if (type == (int)kT_Q2_0) {
        const uint8_t* blk = row + (sb >> 1) * 18;
        const int half = (int)(sb & 1);
        const float d = gx::iqmoe::iq_h2f(*(const uint16_t*)blk);
        const uint8_t* qs = blk + 2 + 8 * half;
#pragma unroll 4
        for (int b = 0; b < 8; ++b) {
            const uint32_t qb = qs[b];
            const uint32_t codes = (qb & 0x03u) | (((qb >> 2) & 0x03u) << 8) |
                                   (((qb >> 4) & 0x03u) << 16) | (((qb >> 6) & 0x03u) << 24);
            const uint32_t w4 = gx::iqmoe::iq_lut2_q20(codes);
            const int j0 = 4 * b;
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const float w0 = d * (float)(int8_t)(w4 >> (8 * k));
#pragma unroll
                for (int t = 0; t < TB; ++t) {
                    if (!((mask >> t) & 1u)) continue;
                    sub[t] = fmaf(w0, xp[t][xoff + j0 + k], sub[t]);
                }
            }
        }
    } else if (type == (int)kT_Q4_0) {
        const uint8_t* blk = row + sb * 18;
        const float d = gx::iqmoe::iq_h2f(*(const uint16_t*)blk);
        const uint8_t* qs = blk + 2;
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            const float w0 = d * (float)((int)(qs[j] & 0xf) - 8);
            const float w1 = d * (float)((int)(qs[j] >> 4) - 8);
#pragma unroll
            for (int t = 0; t < TB; ++t) {
                if (!((mask >> t) & 1u)) continue;
                const float* xv = xp[t] + xoff;
                sub[t] = fmaf(w0, xv[j], sub[t]);
                sub[t] = fmaf(w1, xv[j + 16], sub[t]);
            }
        }
    } else if (type == (int)kT_Q8_0) {
        const uint8_t* blk = row + sb * 34;
        const float d = gx::iqmoe::iq_h2f(*(const uint16_t*)blk);
        const int8_t* qs = (const int8_t*)(blk + 2);
#pragma unroll
        for (int j = 0; j < 32; ++j) {
            const float w0 = d * (float)qs[j];
#pragma unroll
            for (int t = 0; t < TB; ++t) {
                if (!((mask >> t) & 1u)) continue;
                sub[t] = fmaf(w0, xp[t][xoff + j], sub[t]);
            }
        }
    } else if (type == (int)kT_Q4_K) {
        const uint8_t* blk = row + (sb >> 3) * 144;
        const int ib = (int)(sb & 7);
        const int j64 = ib >> 1;
        const int sub_ = ib & 1;
        const float d = gx::iqmoe::iq_h2f(*(const uint16_t*)blk);
        const float dmin = gx::iqmoe::iq_h2f(*(const uint16_t*)(blk + 2));
        uint8_t sc = 0, m = 0;
        gx::get_scale_min_k4(ib, blk + 4, &sc, &m);
        const float d1 = d * (float)sc;
        const float m1 = dmin * (float)m;
        const uint8_t* q = blk + 16 + j64 * 32;
#pragma unroll 4
        for (int g = 0; g < 8; ++g) {
            const uint32_t q4 = gx::iqmoe::iq_ld_u32_unaligned(q + 4 * g);
            const uint32_t nibs = sub_ ? ((q4 >> 4) & 0x0F0F0F0Fu) : (q4 & 0x0F0F0F0Fu);
            const int j0 = 4 * g;
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int qq = (int)((nibs >> (8 * k)) & 0x0Fu);
                const float w0 = d1 * (float)qq - m1;
#pragma unroll
                for (int t = 0; t < TB; ++t) {
                    if (!((mask >> t) & 1u)) continue;
                    sub[t] = fmaf(w0, xp[t][xoff + j0 + k], sub[t]);
                }
            }
        }
    } else if (type == (int)kT_Q5_K) {
        const uint8_t* blk = row + (sb >> 3) * 176;
        const int ib = (int)(sb & 7);
        const int j64 = ib >> 1;
        const int sub_ = ib & 1;
        const float d = gx::iqmoe::iq_h2f(*(const uint16_t*)blk);
        const float dmin = gx::iqmoe::iq_h2f(*(const uint16_t*)(blk + 2));
        uint8_t sc = 0, m = 0;
        gx::get_scale_min_k4(ib, blk + 4, &sc, &m);
        const float d1 = d * (float)sc;
        const float m1 = dmin * (float)m;
        const uint8_t* qh = blk + 16;
        const uint8_t* ql = blk + 48 + j64 * 32;
        const uint32_t u = 1u << ib;
#pragma unroll
        for (int j = 0; j < 32; ++j) {
            const int hi = (qh[j] & u) ? 16 : 0;
            const int qq = (sub_ ? (int)(ql[j] >> 4) : (int)(ql[j] & 0x0F)) + hi;
            const float w0 = d1 * (float)qq - m1;
#pragma unroll
            for (int t = 0; t < TB; ++t) {
                if (!((mask >> t) & 1u)) continue;
                sub[t] = fmaf(w0, xp[t][xoff + j], sub[t]);
            }
        }
    } else if (type == (int)kT_Q6_K) {
        const uint8_t* blk = row + (sb >> 3) * 210;
        const int ib = (int)(sb & 7);
        const int n = ib >> 2;
        const int qtr = ib & 3;
        const uint8_t* ql = blk + n * 64 + (((qtr & 1) != 0) ? 32 : 0);
        const uint8_t* qh = blk + 128 + n * 32;
        const int8_t* sc = (const int8_t*)(blk + 192 + n * 8 + 2 * qtr);
        const float d = gx::iqmoe::iq_h2f(*(const uint16_t*)(blk + 208));
        const float d0 = d * (float)sc[0];
        const float d1 = d * (float)sc[1];
        const int qshift = 2 * qtr;
#pragma unroll
        for (int j = 0; j < 32; ++j) {
            const int q4 = (qtr < 2) ? (int)(ql[j] & 0x0F) : (int)(ql[j] >> 4);
            const int hi = (int)((qh[j] >> qshift) & 3);
            const int qv = (q4 | (hi << 4)) - 32;
            const float w0 = ((j < 16) ? d0 : d1) * (float)qv;
#pragma unroll
            for (int t = 0; t < TB; ++t) {
                if (!((mask >> t) & 1u)) continue;
                sub[t] = fmaf(w0, xp[t][xoff + j], sub[t]);
            }
        }
    } else {
        const float nanv = __int_as_float(0x7fc00000);
#pragma unroll
        for (int t = 0; t < TB; ++t)
            if ((mask >> t) & 1u) sub[t] = nanv;
    }
#pragma unroll
    for (int t = 0; t < TB; ++t)
        if ((mask >> t) & 1u) acc[t] += sub[t];
}

template <int TB>
__global__ void k_moe_gu_iqn_b(Args P, const float* __restrict__ mixed, float* __restrict__ hbuf,
                               const int* __restrict__ uniq_li, const unsigned* __restrict__ umask,
                               const int* __restrict__ uslot, const int* __restrict__ ucount) {
    GX_KACQ();
    const int u = (int)blockIdx.y;
    if (u >= *ucount) return;
    const LayerAddr& L = P.lay[0];
    const int nw = (int)(blockDim.x >> 5);
    const int wid = (int)(threadIdx.x >> 5);
    const int lane = (int)(threadIdx.x & 31u);
    const int r = (int)blockIdx.x * nw + wid;
    if (r >= kFfn) return;
    const int li = uniq_li[u];
    const unsigned mask = umask[u];
    const uint8_t* ex = tp2_ex_range(L, li);
    const uint8_t* rg = ex + (int64_t)r * L.ex_rbg;
    const uint8_t* ru = ex + L.ex_gb + (int64_t)r * L.ex_rbu;
    const int gt = (int)L.ex_gt;
    const int ut = (int)L.ex_ut;
    const int64_t nbs = kEmbd >> 5;
    const float* xp[TB];
#pragma unroll
    for (int t = 0; t < TB; ++t) xp[t] = mixed + (int64_t)t * kEmbd;
    float ag[TB], au[TB];
#pragma unroll
    for (int t = 0; t < TB; ++t) { ag[t] = 0.0f; au[t] = 0.0f; }
    for (int64_t sb = lane; sb < nbs; sb += 32) {
        iq_dot32_b<TB>(rg, sb, gt, xp, mask, ag);
        iq_dot32_b<TB>(ru, sb, ut, xp, mask, au);
    }
#pragma unroll
    for (int t = 0; t < TB; ++t) {
        if (!((mask >> t) & 1u)) continue;
        ag[t] = gx::iqmoe::warp_sum(ag[t]);
        au[t] = gx::iqmoe::warp_sum(au[t]);
    }
    if (lane == 0) {
        if (r == 0) {
            const unsigned c = (unsigned)__popc(mask);
            if (L.ex_hits) atomicAdd(&L.ex_hits[li], c);
            if (L.ex_miss && L.ex_loc && L.ex_loc[li] < 0) atomicAdd(L.ex_miss, (int)c);
        }
#pragma unroll
        for (int t = 0; t < TB; ++t) {
            if (!((mask >> t) & 1u)) continue;
            const int j = uslot[u * TB + t];
            hbuf[((int64_t)t * kTopK + j) * kFfn + r] = silu_f(ag[t]) * au[t];
        }
    }
}

// 320-block direct-fold native IQ down projection: walks every unique expert ONCE (fixing the
// mapped-host PCIe multi-read bug), stores warp-local slot partials into 2.5 KB LDS, folds
// ascending j = 0..nl[t]-1 => ZERO parts buffer, ZERO combine launch, 0-ULP bit-exact!
template <int TB>
__global__ void k_moe_down_iqn_b(Args P, const float* __restrict__ hbuf,
                                 const float* __restrict__ lw, const int* __restrict__ nl,
                                 float* __restrict__ routed, const int* __restrict__ uniq_li,
                                 const unsigned* __restrict__ umask, const int* __restrict__ uslot,
                                 const int* __restrict__ ucount) {
    GX_KACQ();
    __shared__ float s_part[8 * TB * kTopK];   // <= 2.5 KB at TB=8
    const int nw = (int)(blockDim.x >> 5);
    const int wid = (int)(threadIdx.x >> 5);
    const int lane = (int)(threadIdx.x & 31u);
    const int r = (int)blockIdx.x * nw + wid;
    if (r >= kEmbd) return;
    const LayerAddr& L = P.lay[0];
    const int dt = (int)L.ex_dt;
    const int64_t nbs = kFfn >> 5;
    const int uc = *ucount;
    for (int u = 0; u < uc; ++u) {
        const unsigned mask = umask[u];
        const uint8_t* ex =
            tp2_ex_range(L, uniq_li[u]) + L.ex_gb + L.ex_ub + (int64_t)r * L.ex_rbd;
        const float* hp[TB];
        int slot_t[TB];
#pragma unroll
        for (int t = 0; t < TB; ++t) {
            const int j = ((mask >> t) & 1u) ? uslot[u * TB + t] : 0;
            slot_t[t] = j;
            hp[t] = hbuf + ((int64_t)t * kTopK + j) * kFfn;
        }
        float a[TB];
#pragma unroll
        for (int t = 0; t < TB; ++t) a[t] = 0.0f;
        for (int64_t sb = lane; sb < nbs; sb += 32)
            iq_dot32_b<TB>(ex, sb, dt, hp, mask, a);
#pragma unroll
        for (int t = 0; t < TB; ++t) {
            if (!((mask >> t) & 1u)) continue;
            const float vr = gx::iqmoe::warp_sum(a[t]);
            if (lane == 0) s_part[(wid * TB + t) * kTopK + slot_t[t]] = vr;
        }
    }
    if (lane == 0) {
#pragma unroll
        for (int t = 0; t < TB; ++t) {
            const int n = nl[t];
            float acc = 0.0f;
            for (int j = 0; j < n; ++j) {
                // §45.2: a zero weight marks a slot peeled off to the 7800X3D pool, whose LDS
                // partial was never written -> skip instead of folding uninitialised memory.
                const float w = lw[t * kTopK + j];
                if (w != 0.0f) acc = fmaf(w, s_part[(wid * TB + t) * kTopK + j], acc);
            }
            routed[(int64_t)t * kEmbd + r] = acc;
        }
    }
}

static inline bool tp2_v04_w3_t16_eligible(const LayerAddr& A, int T, const BatchSpace& S) {
    if (!gx::v04::w3::v04_w3_for_t(T) || !S.down_part) return false;
    // v0.5.1 Track R1/R4: keep FP32-oracle quant types (Q2SoA on 35B nvfp4 -> Track R1 0-ULP 2D;
    // IQ3_S/IQ2_S -> w7a_iq_nt 0-ULP 2D) off W3 at T <= 16 in default kV04ModeIu8 mode!
    if (gx::v04::w3::v04_moe_mode() == (int)gx::v04::w3::kV04ModeIu8) {
        if (!A.ex_gb || A.ex_gt != A.ex_ut) return false;
        const int gt = (int)A.ex_gt;
        const int dt = (int)A.ex_dt;
        if (!gx::v04::w3::v04_wt_iu8_0ulp_eligible(gt) ||
            !gx::v04::w3::v04_wt_iu8_0ulp_eligible(dt)) {
            return false;
        }
        if constexpr ((kFfn % 256) == 0) {
            if (gt == (int)gx::kT_Q4_K) return dt == (int)gx::kT_Q4_K || dt == (int)gx::kT_Q5_K || dt == (int)gx::kT_Q6_K;
            if (gt == (int)gx::kT_Q5_K) return dt == (int)gx::kT_Q5_K || dt == (int)gx::kT_Q6_K;
            if (gt == (int)gx::kT_Q6_K) return dt == (int)gx::kT_Q6_K || dt == (int)gx::kT_Q8_0;
            if (gt == (int)gx::kT_Q8_0) return dt == (int)gx::kT_Q8_0;
            if (gt == (int)gx::kT_IQ4_XS || gt == (int)gx::kT_IQ4_NL) {
                return dt == gt || dt == (int)gx::kT_Q4_K || dt == (int)gx::kT_Q5_K || dt == (int)gx::kT_Q6_K;
            }
            return false;
        } else {
            return (gt == (int)gx::kT_Q8_0 && dt == (int)gx::kT_Q8_0) ||
                   ((gt == (int)gx::kT_IQ4_XS || gt == (int)gx::kT_IQ4_NL) && dt == (int)gx::kT_IQ4_NL);
        }
    }
    return true;
}

template <int TB>
static inline bool tp2_routed_moe_tb(Args P, const LayerAddr& A, BatchSpace& S, hipStream_t s,
                                     bool skip_uniq = false, int L_idx = -1,
                                     bool defer_down_fold = false,
                                     const gxi::BlockQ8_1* mq8 = nullptr,
                                     bool mixed_prewritten = false,
                                     int tok_off = 0) {
    const int maxu = TB * kTopK;
    const bool use_v04_w3 = tp2_v04_w3_t16_eligible(A, TB, S);
    // §44.39 bit0: k_router_tail_uniq_b already built uniq_li/uslot/umask/ucount.
    // v0.4.0 W3: descending-count hot-first sort BEFORE CPU-MoE cold-expert peeling.
    if (use_v04_w3) {
        gx::v04::w3::launch_v04_moe_uniq_sort<gx::ActiveSpec, TB>(
            S.local_e, S.nl, S.uniq_li, S.uslot, S.umask, S.ucount, s);
    } else if (!skip_uniq) {
        k_moe_uniq_b<<<1, 1, 0, s>>>(S.local_e, S.nl, TB, S.uniq_li, S.uslot, S.umask, S.ucount);
    }
    // §45.2 + §50.4: peel cold experts out of the unique list and ring the 7800X3D pool (zero copy
    // when k_hc_up_mix_q8_w6b already mirrored mixed_buf[L & 1] over PCIe!).
    const bool cpu_moe_on = cpu_moe_layer_on(P, A, L_idx);
    if (cpu_moe_on) {
        gx::cpumoe::k_cpu_moe_dispatch_b<<<1, 256, 0, s>>>(
            P.cpu_moe, TB, S.mixed, S.lw, S.uniq_li, S.umask, S.uslot, S.ucount,
            A.ex_loc, A.ex_hits, A.ex_miss, L_idx, mixed_prewritten ? 1 : 0, tok_off);
        GXH(hipGetLastError());  // CKLAUNCH
    }
    bool in_down_part = false;
    if (use_v04_w3) {
        const void* const* lay_ovf_ptr =
            P.lay ? reinterpret_cast<const void* const*>(
                        reinterpret_cast<const char*>(P.lay) + offsetof(LayerAddr, ex_ovf))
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
        if (gx::v04::w3::launch_v04_moe_pers_wmma<gx::ActiveSpec, TB>(
                (int)A.ex_gt, (int)A.ex_ut, (int)A.ex_dt, D,
                S.mixed, mq8, S.hbuf, S.down_part,
                S.uniq_li, S.umask, S.uslot, S.ucount, s)) {
            if (defer_down_fold) {
                in_down_part = true;
            } else {
                w6b_batch::k_moe_down_fold_w6b<gx::ActiveSpec, TB><<<grd(kEmbd, 256), 256, 0, s>>>(
                    S.down_part, S.lw, S.nl, S.routed);
            }
            GXH(hipGetLastError());
            return in_down_part;
        }
    }
    if (A.ex_gb) {
        const void* const* lay_ovf_ptr =
            P.lay ? reinterpret_cast<const void* const*>(reinterpret_cast<const char*>(P.lay) + offsetof(LayerAddr, ex_ovf))
                  : nullptr;
        bool gu_done = false, down_done = false;
        if (S.down_part &&
            s50_fast::launch_moe_2d_s50<gx::ActiveSpec, TB>(
                A, S.mixed, mq8, S.hbuf, S.down_part,
                S.uniq_li, S.umask, S.uslot, S.ucount, s, lay_ovf_ptr)) {
            if (defer_down_fold) {
                in_down_part = true;
            } else {
                w6b_batch::k_moe_down_fold_w6b<gx::ActiveSpec, TB><<<grd(kEmbd, 256), 256, 0, s>>>(
                    S.down_part, S.lw, S.nl, S.routed);
            }
            gu_done = true;
            down_done = true;
        } else if (w7a_iq_nt::iq_nt_2d_on()) {
            w7a_iq_nt::IqExDesc D{};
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
            if (w7a_iq_nt::iq_nt_2d_gu_wins<gx::ActiveSpec>((int)A.ex_gt, (int)A.ex_ut)) {
                gu_done = w7a_iq_nt::launch_moe_gu_iqn_2d_opt<gx::ActiveSpec, TB>(
                    D, (int)A.ex_gt, (int)A.ex_ut, S.mixed, S.hbuf,
                    S.uniq_li, S.umask, S.uslot, S.ucount, s);
            }
            if constexpr (TB <= 8) {
                if (!gu_done) {
                    k_moe_gu_iqn_b<TB><<<dim3((kFfn + 7) / 8, maxu), 256, 0, s>>>(
                        P, S.mixed, S.hbuf, S.uniq_li, S.umask, S.uslot, S.ucount);
                    gu_done = true;
                }
            }
            if (gu_done && S.down_part &&
                w7a_iq_nt::iq_nt_2d_down_wins<gx::ActiveSpec>((int)A.ex_dt)) {
                down_done = w7a_iq_nt::launch_moe_down_iqn_2d_opt<gx::ActiveSpec, TB>(
                    D, (int)A.ex_dt, S.hbuf, S.down_part,
                    S.uniq_li, S.umask, S.uslot, S.ucount, s);
                if (down_done) {
                    if (defer_down_fold) {
                        in_down_part = true;
                    } else {
                        w6b_batch::k_moe_down_fold_w6b<gx::ActiveSpec, TB><<<grd(kEmbd, 256), 256, 0, s>>>(
                            S.down_part, S.lw, S.nl, S.routed);
                    }
                }
            }
        }
        if constexpr (TB <= 8) {
            if (!gu_done) {
                k_moe_gu_iqn_b<TB><<<dim3((kFfn + 7) / 8, maxu), 256, 0, s>>>(
                    P, S.mixed, S.hbuf, S.uniq_li, S.umask, S.uslot, S.ucount);
            }
            if (!down_done) {
                k_moe_down_iqn_b<TB><<<grd(kEmbd, 8), 256, 0, s>>>(
                    P, S.hbuf, S.lw, S.nl, S.routed, S.uniq_li, S.umask, S.uslot, S.ucount);
            }
        }
    } else {
        if constexpr (TB <= 16) {
            if ((w6b_batch::w6b_mask() & 8) && S.down_part) {
                w6b_batch::k_moe_gu_q2_w6b<gx::ActiveSpec, TB><<<dim3(kFfn / 16, maxu), 256, 0, s>>>(
                    P, S.mixed, S.hbuf, S.uniq_li, S.umask, S.uslot, S.ucount);
                w6b_batch::k_moe_down_q2_2d_w6b<gx::ActiveSpec, TB><<<dim3(kEmbd / 32, maxu), 256, 0, s>>>(
                    P, S.hbuf, S.down_part, S.uniq_li, S.umask, S.uslot, S.ucount);
                if (defer_down_fold) {
                    in_down_part = true;
                } else {
                    w6b_batch::k_moe_down_fold_w6b<gx::ActiveSpec, TB><<<grd(kEmbd, 256), 256, 0, s>>>(
                        S.down_part, S.lw, S.nl, S.routed);
                }
            } else if constexpr (TB <= 8) {
                k_moe_gu_q2_b<TB><<<dim3((kFfn + 7) / 8, maxu), 256, 0, s>>>(
                    P, S.mixed, S.hbuf, S.uniq_li, S.umask, S.uslot, S.ucount);
                k_moe_down_q2_b<TB><<<grd(kEmbd, 8), 256, 0, s>>>(
                    P, S.hbuf, S.lw, S.nl, S.routed, S.uniq_li, S.umask, S.uslot, S.ucount);
            }
        }
    }
    GXH(hipGetLastError());
    return in_down_part;
}

// v0.6.0-rc2 (F1): Returns true iff a single TB in 9..16 pass executes a 0-ULP fast 2D/persistent
// MoE kernel (identical FP32 reduction order to TB <= 8 / T = 1). Strictly symmetric across TP ranks!
static inline bool tp2_t16_moe_0ulp_ok(const LayerAddr& A, int T, const BatchSpace& S) {
    if (tp2_v04_w3_t16_eligible(A, T, S)) return true;
    if (!A.ex_gb && (w6b_batch::w6b_mask() & 8) && S.down_part) return true;
    if (A.ex_gb && S.down_part) {
        // When s50_fast::moe_2d_s50_ok holds, launch_moe_2d_s50 takes precedence over w7a_iq_nt.
        // At TB > 8, launch_moe_2d_s50 switches to 32-lane emitq8 ONLY when use_q8_dn is enabled;
        // default GX_S50_Q8MOE=4 (use_q8_dn=false) runs 0-ULP FP32/persistent kernels for TB=2..16.
        if (s50_fast::moe_2d_s50_ok<gx::ActiveSpec>((int)A.ex_gt, (int)A.ex_ut, (int)A.ex_dt)) {
            return !(s50_fast::s50_q8moe_on<gx::ActiveSpec>() &&
                     s50_fast::s50_q8down_on<gx::ActiveSpec>());
        }
        if (w7a_iq_nt::iq_nt_2d_on() &&
            w7a_iq_nt::iq_nt_2d_t16_fast_win<gx::ActiveSpec>((int)A.ex_gt, (int)A.ex_ut, (int)A.ex_dt)) {
            return true;
        }
    }
    return false;
}

template <typename Spec = gx::ActiveSpec>
static inline bool tp2_routed_moe_b(Args* Pt, int T, const LayerAddr& A, BatchSpace& S,
                                    hipStream_t s, bool skip_uniq = false, int L_idx = -1,
                                    bool defer_down_fold = false,
                                    const gxi::BlockQ8_1* mq8 = nullptr,
                                    bool mixed_prewritten = false,
                                    bool* out_cold_consumed = nullptr,
                                    bool* out_sh_done = nullptr,
                                    int tok_off = 0) {
    if constexpr (Spec::kFamily == gx::ModelFamily::kNemoChonk95B ||
                  Spec::kFamily == gx::ModelFamily::kDeepSeekV41Flash) {
        (void)Pt; (void)T; (void)A; (void)S; (void)s; (void)skip_uniq; (void)L_idx;
        (void)defer_down_fold; (void)mq8; (void)mixed_prewritten; (void)tok_off;
        if (out_cold_consumed) *out_cold_consumed = false;
        if (out_sh_done) *out_sh_done = false;
        return false;
    } else {
    const bool t16_moe_ok = (T <= 8) || tp2_t16_moe_0ulp_ok(A, T, S);
    if (!bt_seq_mode() && (bt_new_mask() & 4) && T >= 2 && T <= kMaxT && T <= S.maxt && t16_moe_ok) {
        switch (T) {
            case 2: return tp2_routed_moe_tb<2>(Pt[0], A, S, s, skip_uniq, L_idx, defer_down_fold, mq8, mixed_prewritten, tok_off);
            case 3: return tp2_routed_moe_tb<3>(Pt[0], A, S, s, skip_uniq, L_idx, defer_down_fold, mq8, mixed_prewritten, tok_off);
            case 4: return tp2_routed_moe_tb<4>(Pt[0], A, S, s, skip_uniq, L_idx, defer_down_fold, mq8, mixed_prewritten, tok_off);
            case 5: return tp2_routed_moe_tb<5>(Pt[0], A, S, s, skip_uniq, L_idx, defer_down_fold, mq8, mixed_prewritten, tok_off);
            case 6: return tp2_routed_moe_tb<6>(Pt[0], A, S, s, skip_uniq, L_idx, defer_down_fold, mq8, mixed_prewritten, tok_off);
            case 7: return tp2_routed_moe_tb<7>(Pt[0], A, S, s, skip_uniq, L_idx, defer_down_fold, mq8, mixed_prewritten, tok_off);
            case 8: return tp2_routed_moe_tb<8>(Pt[0], A, S, s, skip_uniq, L_idx, defer_down_fold, mq8, mixed_prewritten, tok_off);
            case 9: if constexpr (kMaxT >= 9) { return tp2_routed_moe_tb<9>(Pt[0], A, S, s, skip_uniq, L_idx, defer_down_fold, mq8, mixed_prewritten, tok_off); } break;
            case 10: if constexpr (kMaxT >= 10) { return tp2_routed_moe_tb<10>(Pt[0], A, S, s, skip_uniq, L_idx, defer_down_fold, mq8, mixed_prewritten, tok_off); } break;
            case 11: if constexpr (kMaxT >= 11) { return tp2_routed_moe_tb<11>(Pt[0], A, S, s, skip_uniq, L_idx, defer_down_fold, mq8, mixed_prewritten, tok_off); } break;
            case 12: if constexpr (kMaxT >= 12) { return tp2_routed_moe_tb<12>(Pt[0], A, S, s, skip_uniq, L_idx, defer_down_fold, mq8, mixed_prewritten, tok_off); } break;
            case 13: if constexpr (kMaxT >= 13) { return tp2_routed_moe_tb<13>(Pt[0], A, S, s, skip_uniq, L_idx, defer_down_fold, mq8, mixed_prewritten, tok_off); } break;
            case 14: if constexpr (kMaxT >= 14) { return tp2_routed_moe_tb<14>(Pt[0], A, S, s, skip_uniq, L_idx, defer_down_fold, mq8, mixed_prewritten, tok_off); } break;
            case 15: if constexpr (kMaxT >= 15) { return tp2_routed_moe_tb<15>(Pt[0], A, S, s, skip_uniq, L_idx, defer_down_fold, mq8, mixed_prewritten, tok_off); } break;
            case 16: if constexpr (kMaxT >= 16) { return tp2_routed_moe_tb<16>(Pt[0], A, S, s, skip_uniq, L_idx, defer_down_fold, mq8, mixed_prewritten, tok_off); } break;
        }
    }
    // v0.5.1 Track R4: MultiSlotDesc ragged batch (`T > 16`, `T <= 64`) CSR hot/tail split!
    // Reuses dead Phase-0 scratch `S.scr` (`0 B` new VRAM before `expert_pool_both()`):
    //   - Hot experts `[0 .. *csr_nhot)` (`cnt >= min_tok`) -> compacted `iu8` WMMA grid
    //   - Sparse tail `[*csr_nhot .. *csr_nuniq)` (`1 <= cnt < min_tok`) -> 0-ULP `iu8` 2D sdot4
    const bool any_cpu_moe = cpu_moe_layer_on(Pt[0], A, L_idx);
    if (!bt_seq_mode() && (bt_new_mask() & 4) && T > 16 && T <= S.maxt && T <= 64 &&
        !any_cpu_moe && S.down_part != nullptr && S.scr != nullptr &&
        gx::v04::w3::v04_w3_for_t(T) && A.ex_gb && A.ex_gt == A.ex_ut &&
        gx::v04::w3::v04_wt_iu8_0ulp_eligible((int)A.ex_gt) &&
        gx::v04::w3::v04_wt_iu8_0ulp_eligible((int)A.ex_dt) &&
        ((kFfn % 256) == 0 || A.ex_dt == gx::kT_Q8_0 || A.ex_dt == gx::kT_IQ4_NL)) {
        static_assert(gx::ActiveSpec::kGdnQkvLoc >=
                          2 + 3 * gx::ActiveSpec::kLocExp + 2 * 64 * gx::ActiveSpec::kTopK,
                      "BatchSpace::scr must hold Track R4 CSR hot/tail plan for T <= 64");
        int* csr_base  = reinterpret_cast<int*>(S.scr);
        int* csr_nhot  = csr_base + 0;
        int* csr_nuniq = csr_base + 1;
        int* csr_li    = csr_base + 2;
        int* csr_off   = csr_li   + kLocExp;
        int* csr_cnt   = csr_off  + kLocExp;
        int* csr_tok   = csr_cnt  + kLocExp;
        int* csr_slot  = csr_tok  + 64 * kTopK;

        const void* const* lay_ovf_ptr =
            Pt[0].lay ? reinterpret_cast<const void* const*>(
                            reinterpret_cast<const char*>(Pt[0].lay) + offsetof(LayerAddr, ex_ovf))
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

        const int min_tok = gx::v04::w3::v04_wmma_min_tok();
        gx::v04::w3::launch_v04_csr_plan_hot_tail<gx::ActiveSpec, 64>(
            T, min_tok, S.local_e, S.nl, A.ex_loc, A.ex_hits, A.ex_miss, 0,
            csr_nhot, csr_nuniq, csr_li, csr_off, csr_cnt, csr_tok, csr_slot, s);
        if (gx::v04::w3::launch_v04_csr_hot_moe_wmma<gx::ActiveSpec>(
                (int)A.ex_gt, (int)A.ex_ut, (int)A.ex_dt, D,
                S.mixed, mq8, S.hbuf, S.down_part,
                csr_li, csr_off, csr_cnt, csr_tok, csr_slot, csr_nhot,
                T, s, min_tok, /*bypass_w3_toggle=*/true, /*force_iu8=*/true) &&
            gx::v04::w3::launch_v04_csr_tail_moe_iu8<gx::ActiveSpec>(
                (int)A.ex_gt, (int)A.ex_ut, (int)A.ex_dt, D,
                S.mixed, mq8, S.hbuf, S.down_part,
                csr_li, csr_off, csr_cnt, csr_tok, csr_slot, csr_nhot, csr_nuniq,
                T, s)) {
            gx::v04::w3::launch_v04_down_fold_gen<gx::ActiveSpec>(
                S.down_part, S.lw, S.nl, S.routed, T, s);
            GXH(hipGetLastError());
            return false;
        }
    }
    // v0.5.5 S1: when T > kMaxT (e.g. B=32 MultiSlotDesc) and W3 CSR Hot/Tail is OFF or ineligible,
    // chunk into <= kMaxT slices on the fast 0-ULP 2D/persistent path (s50_fast / w7a_iq_nt / w6b)
    // instead of falling through to 32 sequential T=1 launches!
    if (!bt_seq_mode() && (bt_new_mask() & 4) && T > kMaxT && T <= S.maxt && !any_cpu_moe &&
        t16_moe_ok) {
        int off = 0;
        while (off < T) {
            const int rem = T - off;
            const int c = (rem == kMaxT + 1) ? 9 : (rem > kMaxT ? kMaxT : rem);
            BatchSpace S_sub = S;
            S_sub.maxt      = c;
            S_sub.mixed     = S.mixed     + (size_t)off * (size_t)kEmbd;
            S_sub.local_e   = S.local_e   + (size_t)off * (size_t)kTopK;
            S_sub.nl        = S.nl        + off;
            S_sub.lw        = S.lw        + (size_t)off * (size_t)kTopK;
            S_sub.hbuf      = S.hbuf      + (size_t)off * (size_t)kTopK * (size_t)kFfn;
            S_sub.down_part = S.down_part
                                  ? (S.down_part + (size_t)off * (size_t)kTopK * (size_t)kEmbd)
                                  : nullptr;
            S_sub.routed    = S.routed    + (size_t)off * (size_t)kEmbd;
            const gxi::BlockQ8_1* mq8_sub =
                mq8 ? (mq8 + (size_t)off * (size_t)(kEmbd >> 5)) : nullptr;
            (void)tp2_routed_moe_b(Pt + off, c, A, S_sub, s, /*skip_uniq=*/false, L_idx,
                                   /*defer_down_fold=*/false, mq8_sub, /*mixed_prewritten=*/false,
                                   nullptr, nullptr);
            off += c;
        }
        return false;
    }
    const bool do_sh_inline = any_cpu_moe && (out_sh_done != nullptr);
    for (int t = 0; t < T; ++t) {
        // §45.2: peel the cold slots of this token off to the 7800X3D, then fold their partial
        // into Pt[t].routed/Pt[t].block_out. When do_sh_inline is set, run the shared expert +
        // combine BEFORE k_cpu_moe_wait_add_t1 so (routed_hot + sh) + cold matches T=1 0-ULP
        // and overlaps shared-expert GEMV with the in-flight cold experts.
        const bool cpu_moe_on = cpu_moe_layer_on(Pt[t], A, L_idx);
        if (cpu_moe_on) {
            gx::cpumoe::k_cpu_moe_dispatch_t1<<<1, 256, 0, s>>>(
                Pt[t].cpu_moe, Pt[t].mixed, Pt[t].local_e, Pt[t].lw, Pt[t].n_local, A.ex_loc,
                A.ex_hits, A.ex_miss, L_idx);
            GXH(hipGetLastError());  // CKLAUNCH
        }
        if (A.ex_gb) {
            k_moe_gu_iqn<<<dim3((kFfn + 7) / 8, kTopK), 256, 0, s>>>(Pt[t]);
            k_moe_down_iqn<<<grd(kEmbd, 8), 256, 0, s>>>(Pt[t]);
        } else {
            k_moe_gu1<<<dim3((kFfn + 7) / 8, kTopK), 256, 0, s>>>(Pt[t]);
            k_moe_down1<<<grd(kEmbd, 8), 256, 0, s>>>(Pt[t]);
        }
        if (do_sh_inline) {
            if (!tq8_swiglu(A.shg8, A.shu8, Pt[t].mixed, Pt[t].sh_h, kFfn, kEmbd, s)) {
                if (!tq8(A.shg8, Pt[t].mixed, Pt[t].sh_h, kFfn, kEmbd, s, "sh_gate"))
                    tq(A.t_shg, A.sh_gate, Pt[t].mixed, Pt[t].sh_h, kFfn, kEmbd, s, "sh_gate");
                if (!tq8(A.shu8, Pt[t].mixed, Pt[t].hbuf, kFfn, kEmbd, s, "sh_up"))
                    tq(A.t_shu, A.sh_up, Pt[t].mixed, Pt[t].hbuf, kFfn, kEmbd, s, "sh_up");
                k_sh_mul<<<grd(kFfn, 256), 256, 0, s>>>(Pt[t]);
            }
            if (!tq8_comb(A.shd8, Pt[t].sh_h, Pt[t].block_out, Pt[t].routed,
                          Pt[t].sh_gate, kEmbd, kFfn, s)) {
                if (!tq8(A.shd8, Pt[t].sh_h, Pt[t].sh_out, kEmbd, kFfn, s, "sh_down"))
                    tq(A.t_shd, A.sh_down, Pt[t].sh_h, Pt[t].sh_out, kEmbd, kFfn, s, "sh_down");
                k_moe_combine<<<grd(kEmbd, 256), 256, 0, s>>>(Pt[t]);
            }
        }
        if (cpu_moe_on) {
            if (nvme_moe_layer_on(Pt[t], L_idx)) {
                gx::cpumoe::k_cpu_moe_wait_only<<<1, 32, 0, s>>>(Pt[t].cpu_moe, Pt[t].errflag);
                GXH(hipGetLastError());  // CKLAUNCH
                auto* cr = Pt[t].cpu_moe.ring;
                gx::nvmemoe::launch_t4_moe((int)A.ex_gt, (int)A.ex_ut, (int)A.ex_dt,
                                           cr->t4_ring, cr->t4_vram_uc, cr->t4_hbuf, cr->t4_cap,
                                           Pt[t].cpu_moe.pending_ep, Pt[t].mixed, cr->cold_out[0], 1, s);
                GXH(hipGetLastError());  // CKLAUNCH
            }
            gx::cpumoe::k_cpu_moe_wait_add_t1<<<1, 256, 0, s>>>(Pt[t].cpu_moe, Pt[t].routed,
                                                               Pt[t].block_out, Pt[t].errflag);
            GXH(hipGetLastError());  // CKLAUNCH
        }
    }
    if (any_cpu_moe && out_cold_consumed) *out_cold_consumed = true;
    if (do_sh_inline && out_sh_done) *out_sh_done = true;
    return false;
    }  // else (!kNemoChonk95B)
}

// ---------------------------------------------------------------- §44.39 bit 0 batched shared-expert helpers
// Batched SwiGLU epilogue for mixed-dm16 shared expert: sh_h[t][i] = silu(sh_h[t][i]) * up[t][i].
__global__ void k_sh_mul_b(float* __restrict__ sh_h, const float* __restrict__ up_buf, int T) {
    GX_KACQ();
    const int i = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    const int t = (int)blockIdx.y;
    if (i < kFfn && t < T) {
        const size_t idx = (size_t)t * kFfn + (size_t)i;
        sh_h[idx] = silu_f(sh_h[idx]) * up_buf[idx];
    }
}

// Batched MoE combine epilogue (also the GX_NOFUSESHEXP=1 fallback).
__global__ void k_moe_combine_b(float* __restrict__ block_out, const float* __restrict__ routed,
                                const float* __restrict__ sh_out, const float* __restrict__ shg,
                                int T) {
    GX_KACQ();
    const int i = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    const int t = (int)blockIdx.y;
    if (i < kEmbd && t < T) {
        const size_t idx = (size_t)t * kEmbd + (size_t)i;
        block_out[idx] = routed[idx] + (kShScale * shg[t]) * sh_out[idx];
    }
}

// Fused 1-block batched router tail + unique-expert deduplication (replaces k_router_tail_b with
// fast_top=1 + k_moe_uniq_b: -48 launches/window, 0-ULP bit-exact to the pair).
__global__ void k_router_tail_uniq_b(int T, const float* __restrict__ mixed_t,
                                     const float* __restrict__ rlogits_t, float* __restrict__ shg,
                                     int* __restrict__ ids_t, float* __restrict__ rw_t,
                                     int* __restrict__ local_e_t, float* __restrict__ lw_t,
                                     int* __restrict__ nl_t, const uint16_t* __restrict__ gi,
                                     int rank, int* __restrict__ uniq_li, int* __restrict__ uslot,
                                     unsigned* __restrict__ umask, int* __restrict__ ucount, const uint16_t* ex_map) {
    GX_KACQ();
    const int tid = (int)threadIdx.x;
    const int lane = tid & 31;
    const int wp = tid >> 5;
    __shared__ float red[8];
    __shared__ int sh_nl[kMaxT];
    __shared__ int sh_le[kMaxT][kTopK];

    for (int t = 0; t < T; ++t) {
        const float* mixed = mixed_t + (size_t)t * kEmbd;
        const float* rl = rlogits_t + (size_t)t * kExperts;
        int* ids = ids_t + (size_t)t * kTopK;
        float* rw = rw_t + (size_t)t * kTopK;
        int* local_e = local_e_t + (size_t)t * kTopK;
        float* lw = lw_t + (size_t)t * kTopK;

        float acc = 0.0f;
        for (int i = tid; i < kEmbd; i += 256) acc = fmaf(bf2f(gi[i]), mixed[i], acc);
        acc = warp_red(acc);
        if (lane == 0) red[wp] = acc;
        __syncthreads();
        if (tid == 0) {
            float s = 0.0f;
#pragma unroll
            for (int w = 0; w < 8; ++w) s += red[w];
            shg[t] = sigm_f(s);
        }
        const float kNegInf = -3.402823466e+38f;
        const int i0 = wp * 64 + lane;
        const int i1 = wp * 64 + 32 + lane;
        const float v0 = (i0 < kExperts) ? rl[i0] : kNegInf;
        const float v1 = (i1 < kExperts) ? rl[i1] : kNegInf;
        router_top10_8warp(v0, i0, v1, i1, tid, wp, lane, rank, ids, rw, local_e, lw, &nl_t[t], ex_map);
        __syncthreads();
        if (tid == 0) {
            const int n = nl_t[t];
            sh_nl[t] = n;
            for (int j = 0; j < n; ++j) sh_le[t][j] = tp_local_expert(local_e[j]);
        }
        __syncthreads();
    }

    // Unique local-expert table across all T tokens directly from LDS (identical order to k_moe_uniq_b).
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

// ---------------------------------------------------------------- §44.20/44.28 batched router + shared expert
__global__ void k_router_tail_b(int T, const float* mixed_t, const float* rlogits_t, float* shg,
                                int* ids_t, float* rw_t, int* local_e_t, float* lw_t, int* nl_t,
                                const uint16_t* gi, int rank, int fast_top, const uint16_t* ex_map) {
    GX_KACQ();
    const int t = (int)blockIdx.x;
    if (t >= T) return;
    const float* mixed = mixed_t + (size_t)t * kEmbd;
    const float* rl = rlogits_t + (size_t)t * kExperts;
    int* ids = ids_t + (size_t)t * kTopK;
    float* rw = rw_t + (size_t)t * kTopK;
    int* local_e = local_e_t + (size_t)t * kTopK;
    float* lw = lw_t + (size_t)t * kTopK;
    const int tid = (int)threadIdx.x;
    const int nthr = (int)blockDim.x;
    const int lane = (int)(tid & 31);
    __shared__ float lg[kExperts];
    {
        __shared__ float red[8];
        float acc = 0.0f;
        for (int i = tid; i < kEmbd; i += nthr) acc = fmaf(bf2f(gi[i]), mixed[i], acc);
        acc = warp_red(acc);
        if (lane == 0) red[tid >> 5] = acc;
        __syncthreads();
        if (tid == 0) {
            float s = 0.0f;
            for (int w = 0; w < (int)(nthr >> 5); ++w) s += red[w];
            shg[t] = sigm_f(s);
        }
        if (fast_top && nthr == 256) {
            const float kNegInf = -3.402823466e+38f;
            const int wp = tid >> 5;
            const int i0 = wp * 64 + lane;
            const int i1 = wp * 64 + 32 + lane;
            const float v0 = (i0 < kExperts) ? rl[i0] : kNegInf;
            const float v1 = (i1 < kExperts) ? rl[i1] : kNegInf;
            router_top10_8warp(v0, i0, v1, i1, tid, wp, lane, rank, ids, rw, local_e, lw, &nl_t[t], ex_map);
            return;
        }
    }
    for (int i = tid; i < kExperts; i += nthr) lg[i] = rl[i];
    __syncthreads();
    if (tid < 32) {
        int idsl[kTopK];
        float pw[kTopK];
#pragma unroll
        for (int k = 0; k < kTopK; ++k) {
            float bv = -3.402823466e+38f;
            int bi = 0;
            for (int i = tid; i < kExperts; i += 32) {
                const float v = lg[i];
                if (v > bv || (v == bv && i < bi)) { bv = v; bi = i; }
            }
#pragma unroll
            for (int s = 16; s > 0; s >>= 1) {
                const float ov = __shfl_xor_sync(0xFFFFFFFFFFFFFFFFull, bv, s);
                const int oi = __shfl_xor_sync(0xFFFFFFFFFFFFFFFFull, bi, s);
                if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
            }
            if (tid == 0) { idsl[k] = bi; pw[k] = bv; lg[bi] = -3.402823466e+38f; }
            __syncwarp();
        }
        if (tid == 0) {
            const float mx = pw[0];
            float w[kTopK];
            float s = 0.0f;
#pragma unroll
            for (int k = 0; k < kTopK; ++k) { w[k] = expf(pw[k] - mx); s += w[k]; }
            const float den = s > (1.0f / 16384.0f) ? s : (1.0f / 16384.0f);
            int nl = 0;
#pragma unroll
            for (int k = 0; k < kTopK; ++k) {
                const float ww = w[k] / den;
                ids[k] = idsl[k];
                rw[k] = ww;
                {
                    // §45.1: owner permutation (the module map, since the batch kernels take no LayerAddr)
                    const int m = ex_map ? (int)ex_map[idsl[k]] : idsl[k];
                    if (tp_owns_expert(m, rank)) {
                        local_e[nl] = m;
                        lw[nl] = ww;
                        nl++;
                    }
                }
            }
            nl_t[t] = nl;
        }
    }
}

// ---- Shared-expert fused SwiGLU (I8SoA / N4SoA / Q2SoA) ----
template <int DM16, int TB>
__global__ void k_gemv_swiglu_i8_b(const int8_t* __restrict__ Wg, const float2* __restrict__ Dg,
                                   const int8_t* __restrict__ Wu, const float2* __restrict__ Du,
                                   const float* __restrict__ x, float* __restrict__ out, int64_t M,
                                   int64_t K, int64_t xstride, int64_t ystride, int coop = 1) {
    GX_KACQ();
    extern __shared__ __align__(16) char bq_raw[];
    gxi::BlockQ8_1* bq = (gxi::BlockQ8_1*)bq_raw;   // TB * 16 blocks
    const int lane = (int)(threadIdx.x & 31u);
    const int wp = (int)(threadIdx.x >> 5);
    const int64_t row = (int64_t)(blockIdx.x * 8 + wp);
    const bool valid = (row < M);
    const int64_t ng = K >> 4;
    const int64_t nd = DM16 ? (K >> 4) : (K >> 5);
    const int8_t* wg = Wg + row * K;
    const int8_t* wu = Wu + row * K;
    const float2* dg = Dg + row * nd;
    const float2* du = Du + row * nd;
    float ag[TB], au[TB];
#pragma unroll
    for (int tt = 0; tt < TB; ++tt) { ag[tt] = 0.0f; au[tt] = 0.0f; }
    for (int64_t w0 = 0; w0 < ng; w0 += 32) {
        const int nbw = (int)((ng - w0) < 32 ? (ng - w0) : 32);
        const int nblk = (nbw + 1) >> 1;
        __syncthreads();
        if (coop) {
            const int nw = (int)(blockDim.x >> 5);
            for (int i = wp; i < TB * nblk; i += nw) {
                const int tt = i / nblk, bl = i - tt * nblk;
                gxi::ibq_make_warp(x + (int64_t)tt * xstride + ((w0 >> 1) + bl) * 32,
                                   bq + tt * 16 + bl, lane);
            }
        } else {
            for (int i = (int)threadIdx.x; i < TB * nblk; i += (int)blockDim.x) {
                const int tt = i / nblk, bl = i - tt * nblk;
                gxi::ibq_make(x + (int64_t)tt * xstride + ((w0 >> 1) + bl) * 32, bq + tt * 16 + bl);
            }
        }
        __syncthreads();
        if (valid) {
            for (int64_t g = w0 + lane; g < w0 + nbw; g += 32) {
                const int bl = (int)(g - w0) >> 1;
                const int half = ((int)g & 1) << 4;
                const uint4 w1 = *(const uint4*)(wg + (g << 4));
                const uint4 w2 = *(const uint4*)(wu + (g << 4));
                const float2 d1 = dg[DM16 ? g : (g >> 1)];
                const float2 d2 = du[DM16 ? g : (g >> 1)];
#pragma unroll
                for (int tt = 0; tt < TB; ++tt) {
                    const gxi::BlockQ8_1& bk = bq[tt * 16 + bl];
                    const uint4 qx = *(const uint4*)(bk.qs + half);
                    const float sy = half ? bk.sy1 : bk.sy0;
                    int a = gxi::sdot4((int)w1.x, (int)qx.x, 0);
                    a = gxi::sdot4((int)w1.y, (int)qx.y, a);
                    a = gxi::sdot4((int)w1.z, (int)qx.z, a);
                    a = gxi::sdot4((int)w1.w, (int)qx.w, a);
                    ag[tt] = fmaf(d1.x * bk.d, (float)a, ag[tt]) - d1.y * (bk.d * sy);
                    int c = gxi::sdot4((int)w2.x, (int)qx.x, 0);
                    c = gxi::sdot4((int)w2.y, (int)qx.y, c);
                    c = gxi::sdot4((int)w2.z, (int)qx.z, c);
                    c = gxi::sdot4((int)w2.w, (int)qx.w, c);
                    au[tt] = fmaf(d2.x * bk.d, (float)c, au[tt]) - d2.y * (bk.d * sy);
                }
            }
        }
    }
    if (valid) {
#pragma unroll
        for (int tt = 0; tt < TB; ++tt) {
            ag[tt] = gxi::warp_red(ag[tt]);
            au[tt] = gxi::warp_red(au[tt]);
            if (lane == 0) out[(size_t)tt * ystride + row] = silu_f(ag[tt]) * au[tt];
        }
    }
}

template <int TB>
__global__ void k_gemv_swiglu_n4_b(const uint8_t* __restrict__ Wg, const float2* __restrict__ Dg,
                                   const uint8_t* __restrict__ Wu, const float2* __restrict__ Du,
                                   const float* __restrict__ x, float* __restrict__ out, int64_t M,
                                   int64_t K, int64_t xstride, int64_t ystride, int coop = 1) {
    GX_KACQ();
    extern __shared__ __align__(16) char bq_raw[];
    gxi::BlockQ8_1* bq = (gxi::BlockQ8_1*)bq_raw;   // TB * 32 blocks
    const int lane = (int)(threadIdx.x & 31u);
    const int wp = (int)(threadIdx.x >> 5);
    const int64_t row = (int64_t)(blockIdx.x * 8 + wp);
    const bool valid = (row < M);
    const int64_t nb = K >> 5;
    const uint8_t* wg = Wg + row * (K >> 1);
    const uint8_t* wu = Wu + row * (K >> 1);
    const float2* dg = Dg + row * nb;
    const float2* du = Du + row * nb;
    float ag[TB], au[TB];
#pragma unroll
    for (int tt = 0; tt < TB; ++tt) { ag[tt] = 0.0f; au[tt] = 0.0f; }
    for (int64_t b0 = 0; b0 < nb; b0 += 32) {
        const int nbw = (int)((nb - b0) < 32 ? (nb - b0) : 32);
        __syncthreads();
        if (coop) {
            const int nw = (int)(blockDim.x >> 5);
            for (int i = wp; i < TB * nbw; i += nw) {
                const int tt = i / nbw, bl = i - tt * nbw;
                gxi::ibq_make_warp(x + (int64_t)tt * xstride + ((b0 + bl) << 5), bq + tt * 32 + bl,
                                   lane);
            }
        } else {
            for (int i = (int)threadIdx.x; i < TB * nbw; i += (int)blockDim.x) {
                const int tt = i / nbw, bl = i - tt * nbw;
                gxi::ibq_make(x + (int64_t)tt * xstride + ((b0 + bl) << 5), bq + tt * 32 + bl);
            }
        }
        __syncthreads();
        if (valid) {
            for (int64_t b = b0 + lane; b < b0 + nbw; b += 32) {
                const int bl = (int)(b - b0);
                const uint4 w1 = *(const uint4*)(wg + (b << 4));
                const uint4 w2 = *(const uint4*)(wu + (b << 4));
                const float2 d1 = dg[b];
                const float2 d2 = du[b];
#pragma unroll
                for (int tt = 0; tt < TB; ++tt) {
                    const gxi::BlockQ8_1& bk = bq[tt * 32 + bl];
                    const uint4 qx = *(const uint4*)(bk.qs);
                    const uint4 qy = *(const uint4*)(bk.qs + 16);
                    int a = gxi::sdot4((int)(w1.x & 0x0F0F0F0Fu), (int)qx.x, 0);
                    a = gxi::sdot4((int)(w1.y & 0x0F0F0F0Fu), (int)qx.y, a);
                    a = gxi::sdot4((int)(w1.z & 0x0F0F0F0Fu), (int)qx.z, a);
                    a = gxi::sdot4((int)(w1.w & 0x0F0F0F0Fu), (int)qx.w, a);
                    a = gxi::sdot4((int)((w1.x >> 4) & 0x0F0F0F0Fu), (int)qy.x, a);
                    a = gxi::sdot4((int)((w1.y >> 4) & 0x0F0F0F0Fu), (int)qy.y, a);
                    a = gxi::sdot4((int)((w1.z >> 4) & 0x0F0F0F0Fu), (int)qy.z, a);
                    a = gxi::sdot4((int)((w1.w >> 4) & 0x0F0F0F0Fu), (int)qy.w, a);
                    ag[tt] = fmaf(d1.x * bk.d, (float)a, ag[tt]) - d1.y * (bk.d * (bk.sy0 + bk.sy1));
                    int c = gxi::sdot4((int)(w2.x & 0x0F0F0F0Fu), (int)qx.x, 0);
                    c = gxi::sdot4((int)(w2.y & 0x0F0F0F0Fu), (int)qx.y, c);
                    c = gxi::sdot4((int)(w2.z & 0x0F0F0F0Fu), (int)qx.z, c);
                    c = gxi::sdot4((int)(w2.w & 0x0F0F0F0Fu), (int)qx.w, c);
                    c = gxi::sdot4((int)((w2.x >> 4) & 0x0F0F0F0Fu), (int)qy.x, c);
                    c = gxi::sdot4((int)((w2.y >> 4) & 0x0F0F0F0Fu), (int)qy.y, c);
                    c = gxi::sdot4((int)((w2.z >> 4) & 0x0F0F0F0Fu), (int)qy.z, c);
                    c = gxi::sdot4((int)((w2.w >> 4) & 0x0F0F0F0Fu), (int)qy.w, c);
                    au[tt] = fmaf(d2.x * bk.d, (float)c, au[tt]) - d2.y * (bk.d * (bk.sy0 + bk.sy1));
                }
            }
        }
    }
    if (valid) {
#pragma unroll
        for (int tt = 0; tt < TB; ++tt) {
            ag[tt] = gxi::warp_red(ag[tt]);
            au[tt] = gxi::warp_red(au[tt]);
            if (lane == 0) out[(size_t)tt * ystride + row] = silu_f(ag[tt]) * au[tt];
        }
    }
}

template <int TB>
__global__ void k_gemv_swiglu_q2_b(const uint8_t* __restrict__ Wg, const uint8_t* __restrict__ Wu,
                                   const float* __restrict__ x, float* __restrict__ out, int64_t M,
                                   int64_t K, int64_t xstride, int64_t ystride) {
    GX_KACQ();
    extern __shared__ __align__(16) char xs_raw[];   // TB * 512 floats
    float* xs = (float*)xs_raw;
    const int lane = (int)(threadIdx.x & 31u);
    const int wid = (int)(threadIdx.x >> 5);
    const int64_t row = (int64_t)blockIdx.x * 8 + wid;
    const bool valid = (row < M);
    const int64_t nb = K >> 6;
    const int64_t cpr = K >> 2;
    const uint8_t* wgr = Wg + row * cpr;
    const uint8_t* wur = Wu + row * cpr;
    const uint16_t* sgr = (const uint16_t*)(Wg + M * cpr) + row * nb;
    const uint16_t* sur = (const uint16_t*)(Wu + M * cpr) + row * nb;
    const int sub = lane >> 2;
    const int part = lane & 3;
    const int64_t xo = 16 * (int64_t)part;
    float ag[TB], au[TB];
#pragma unroll
    for (int t = 0; t < TB; ++t) { ag[t] = 0.0f; au[t] = 0.0f; }
    for (int64_t b0 = 0; b0 < nb; b0 += 8) {
        const int nbw = (int)((nb - b0) < 8 ? (nb - b0) : 8);
        __syncthreads();
        for (int i = (int)threadIdx.x; i < TB * 512; i += (int)blockDim.x) {
            const int t = i >> 9, kk = i & 511;
            const int64_t col = (b0 << 6) + kk;
            xs[i] = (col < K) ? x[(int64_t)t * xstride + col] : 0.0f;
        }
        __syncthreads();
        if (valid) {
            for (int64_t b = b0 + sub; b < b0 + nbw; b += 8) {
                const int bl = (int)(b - b0);
                const uint32_t wg = *(const uint32_t*)(wgr + b * 16 + 4 * part);
                const uint32_t wu = *(const uint32_t*)(wur + b * 16 + 4 * part);
                const float dg = gxf::h2f_ld(sgr[b]);
                const float du = gxf::h2f_ld(sur[b]);
#pragma unroll
                for (int t = 0; t < TB; ++t) {
                    const float* xb = xs + (int64_t)t * 512 + (bl << 6) + xo;
                    float xv[16];
                    gxf::ld_x8(xb, xv);
                    gxf::ld_x8(xb + 8, xv + 8);
                    float sqg = 0.0f, squ = 0.0f, sx = 0.0f;
#pragma unroll
                    for (int k2 = 0; k2 < 16; ++k2) {
                        sqg += (float)((wg >> (2 * k2)) & 3u) * xv[k2];
                        squ += (float)((wu >> (2 * k2)) & 3u) * xv[k2];
                        sx += xv[k2];
                    }
                    ag[t] += dg * (sqg - sx);
                    au[t] += du * (squ - sx);
                }
            }
        }
    }
    if (valid) {
#pragma unroll
        for (int t = 0; t < TB; ++t) {
            ag[t] = gxi::warp_red(ag[t]);
            au[t] = gxi::warp_red(au[t]);
            if (lane == 0) out[(size_t)t * ystride + row] = silu_f(ag[t]) * au[t];
        }
    }
}

// ---- Shared-expert fused sh_down + combine (I8SoA / N4SoA / Q2SoA) ----
template <int DM16, int TB>
__global__ void k_gemv_comb_i8_b(const int8_t* __restrict__ W, const float2* __restrict__ D,
                                 const float* __restrict__ x, float* __restrict__ out,
                                 const float* __restrict__ routed, const float* __restrict__ shg,
                                 int64_t M, int64_t K, int64_t xstride, int64_t ystride,
                                 int coop = 1) {
    GX_KACQ();
    extern __shared__ __align__(16) char bq_raw[];
    gxi::BlockQ8_1* bq = (gxi::BlockQ8_1*)bq_raw;
    const int64_t nb = K >> 5;
    if (coop) {
        const int nw = (int)(blockDim.x >> 5);
        for (int64_t b = (int64_t)(threadIdx.x >> 5); b < nb * TB; b += nw) {
            const int64_t tt = b / nb;
            gxi::ibq_make_warp(x + tt * xstride + (b - tt * nb) * 32, bq + b, (int)(threadIdx.x & 31));
        }
    } else {
        for (int64_t b = (int64_t)threadIdx.x; b < nb * TB; b += (int64_t)blockDim.x) {
            const int64_t tt = b / nb;
            gxi::ibq_make(x + tt * xstride + (b - tt * nb) * 32, bq + b);
        }
    }
    __syncthreads();
    const int lane = (int)(threadIdx.x & 31u);
    const int wp = (int)(threadIdx.x >> 5);
    const int64_t row = (int64_t)(blockIdx.x * 8 + wp);
    if (row >= M) return;
    const int64_t ng = K >> 4;
    const int64_t nd = DM16 ? (K >> 4) : (K >> 5);
    const int8_t* w = W + row * K;
    const float2* d = D + row * nd;
    float acc[TB];
#pragma unroll
    for (int tt = 0; tt < TB; ++tt) acc[tt] = 0.0f;
    for (int64_t g = lane; g < ng; g += 32) {
        const uint4 wv = *(const uint4*)(w + (g << 4));
        const float2 dv = d[DM16 ? g : (g >> 1)];
#pragma unroll
        for (int tt = 0; tt < TB; ++tt) {
            const gxi::BlockQ8_1& bk = bq[tt * nb + (g >> 1)];
            const uint4 qx = *(const uint4*)(bk.qs + (((int)(g) & 1) << 4));
            const float sy = ((int)(g) & 1) ? bk.sy1 : bk.sy0;
            int a = gxi::sdot4((int)wv.x, (int)qx.x, 0);
            a = gxi::sdot4((int)wv.y, (int)qx.y, a);
            a = gxi::sdot4((int)wv.z, (int)qx.z, a);
            a = gxi::sdot4((int)wv.w, (int)qx.w, a);
            acc[tt] = fmaf(dv.x * bk.d, (float)a, acc[tt]) - dv.y * (bk.d * sy);
        }
    }
#pragma unroll
    for (int tt = 0; tt < TB; ++tt) {
        acc[tt] = gxi::warp_red(acc[tt]);
        if (lane == 0)
            out[(size_t)tt * ystride + row] =
                routed[(size_t)tt * kEmbd + row] + (kShScale * shg[tt]) * acc[tt];
    }
}

template <int TB>
__global__ void k_gemv_comb_n4_b(const uint8_t* __restrict__ W, const float2* __restrict__ D,
                                 const float* __restrict__ x, float* __restrict__ out,
                                 const float* __restrict__ routed, const float* __restrict__ shg,
                                 int64_t M, int64_t K, int64_t xstride, int64_t ystride,
                                 int coop = 1) {
    GX_KACQ();
    extern __shared__ __align__(16) char bq_raw[];
    gxi::BlockQ8_1* bq = (gxi::BlockQ8_1*)bq_raw;   // TB * nb blocks (nb = 20 for K=640)
    const int64_t nb = K >> 5;
    if (coop) {
        const int nw = (int)(blockDim.x >> 5);
        for (int64_t b = (int64_t)(threadIdx.x >> 5); b < nb * TB; b += nw) {
            const int64_t tt = b / nb;
            gxi::ibq_make_warp(x + tt * xstride + (b - tt * nb) * 32, bq + b, (int)(threadIdx.x & 31));
        }
    } else {
        for (int64_t b = (int64_t)threadIdx.x; b < nb * TB; b += (int64_t)blockDim.x) {
            const int64_t tt = b / nb;
            gxi::ibq_make(x + tt * xstride + (b - tt * nb) * 32, bq + b);
        }
    }
    __syncthreads();
    const int lane = (int)(threadIdx.x & 31u);
    const int wp = (int)(threadIdx.x >> 5);
    const int64_t row = (int64_t)(blockIdx.x * 8 + wp);
    if (row >= M) return;
    const uint8_t* w = W + row * (K >> 1);
    const float2* d = D + row * nb;
    float acc[TB];
#pragma unroll
    for (int tt = 0; tt < TB; ++tt) acc[tt] = 0.0f;
    for (int64_t b = lane; b < nb; b += 32) {
        const uint4 wv = *(const uint4*)(w + (b << 4));
        const float2 dv = d[b];
#pragma unroll
        for (int tt = 0; tt < TB; ++tt) {
            const gxi::BlockQ8_1& bk = bq[tt * nb + b];
            const uint4 qx = *(const uint4*)(bk.qs);
            const uint4 qy = *(const uint4*)(bk.qs + 16);
            int a = gxi::sdot4((int)(wv.x & 0x0F0F0F0Fu), (int)qx.x, 0);
            a = gxi::sdot4((int)(wv.y & 0x0F0F0F0Fu), (int)qx.y, a);
            a = gxi::sdot4((int)(wv.z & 0x0F0F0F0Fu), (int)qx.z, a);
            a = gxi::sdot4((int)(wv.w & 0x0F0F0F0Fu), (int)qx.w, a);
            a = gxi::sdot4((int)((wv.x >> 4) & 0x0F0F0F0Fu), (int)qy.x, a);
            a = gxi::sdot4((int)((wv.y >> 4) & 0x0F0F0F0Fu), (int)qy.y, a);
            a = gxi::sdot4((int)((wv.z >> 4) & 0x0F0F0F0Fu), (int)qy.z, a);
            a = gxi::sdot4((int)((wv.w >> 4) & 0x0F0F0F0Fu), (int)qy.w, a);
            acc[tt] = fmaf(dv.x * bk.d, (float)a, acc[tt]) - dv.y * (bk.d * (bk.sy0 + bk.sy1));
        }
    }
#pragma unroll
    for (int tt = 0; tt < TB; ++tt) {
        acc[tt] = gxi::warp_red(acc[tt]);
        if (lane == 0)
            out[(size_t)tt * ystride + row] =
                routed[(size_t)tt * kEmbd + row] + (kShScale * shg[tt]) * acc[tt];
    }
}

template <int TB>
__global__ void k_gemv_comb_q2_b(const uint8_t* __restrict__ W, const float* __restrict__ x,
                                 float* __restrict__ out, const float* __restrict__ routed,
                                 const float* __restrict__ shg, int64_t M, int64_t K,
                                 int64_t xstride, int64_t ystride) {
    GX_KACQ();
    extern __shared__ __align__(16) char xs_raw[];   // TB * 512 floats
    float* xs = (float*)xs_raw;
    const int lane = (int)(threadIdx.x & 31u);
    const int wid = (int)(threadIdx.x >> 5);
    const int64_t row = (int64_t)blockIdx.x * 8 + wid;
    const bool valid = (row < M);
    const int64_t nb = K >> 6;
    const int64_t cpr = K >> 2;
    const uint8_t* wrow = W + row * cpr;
    const uint16_t* srow = (const uint16_t*)(W + M * cpr) + row * nb;
    const int sub = lane >> 2;
    const int part = lane & 3;
    const int64_t xo = 16 * (int64_t)part;
    float acc[TB];
#pragma unroll
    for (int t = 0; t < TB; ++t) acc[t] = 0.0f;
    for (int64_t b0 = 0; b0 < nb; b0 += 8) {
        const int nbw = (int)((nb - b0) < 8 ? (nb - b0) : 8);
        __syncthreads();
        for (int i = (int)threadIdx.x; i < TB * 512; i += (int)blockDim.x) {
            const int t = i >> 9, kk = i & 511;
            const int64_t col = (b0 << 6) + kk;
            xs[i] = (col < K) ? x[(int64_t)t * xstride + col] : 0.0f;
        }
        __syncthreads();
        if (valid) {
            for (int64_t b = b0 + sub; b < b0 + nbw; b += 8) {
                const int bl = (int)(b - b0);
                const uint32_t w = *(const uint32_t*)(wrow + b * 16 + 4 * part);
                const float d = gxf::h2f_ld(srow[b]);
#pragma unroll
                for (int t = 0; t < TB; ++t) {
                    const float* xb = xs + (int64_t)t * 512 + (bl << 6) + xo;
                    float xv[16];
                    gxf::ld_x8(xb, xv);
                    gxf::ld_x8(xb + 8, xv + 8);
                    float sq = 0.0f, sx = 0.0f;
#pragma unroll
                    for (int k2 = 0; k2 < 16; ++k2) {
                        sq += (float)((w >> (2 * k2)) & 3u) * xv[k2];
                        sx += xv[k2];
                    }
                    acc[t] += d * (sq - sx);
                }
            }
        }
    }
    if (valid) {
#pragma unroll
        for (int t = 0; t < TB; ++t) {
            acc[t] = gxi::warp_red(acc[t]);
            if (lane == 0)
                out[(size_t)t * ystride + row] =
                    routed[(size_t)t * kEmbd + row] + (kShScale * shg[t]) * acc[t];
        }
    }
}

template <int TB>
static inline bool tq8_swiglu_b(const I8Mat& g, const I8Mat& u, const float* x, float* out,
                                int64_t M, int64_t K, int64_t xstride, int64_t ystride,
                                hipStream_t s) {
    if (!g.q || !g.dm || !u.q || !u.dm) return false;
    if (g.dm16 == 12 || u.dm16 == 12) return false;   // 44.48: falls back to tq8_b + k_sh_mul_b
    if (g.dm16 != u.dm16) return false;
    if (std::getenv("GX_NOFUSESHEXP")) return false;
    const int blocks = (int)((M + 7) / 8);
    if (g.dm16 == 3) {
        if ((K & 63) != 0) return false;
        const size_t smem = (size_t)TB * 512u * sizeof(float);
        k_gemv_swiglu_q2_b<TB><<<blocks, 256, smem, s>>>((const uint8_t*)g.q, (const uint8_t*)u.q,
                                                         x, out, M, K, xstride, ystride);
    } else if (g.dm16 == 2) {
        if ((K & 31) != 0) return false;
        const size_t smem = (size_t)TB * 32u * sizeof(gxi::BlockQ8_1);
        k_gemv_swiglu_n4_b<TB><<<blocks, 256, smem, s>>>((const uint8_t*)g.q, g.dm,
                                                         (const uint8_t*)u.q, u.dm, x, out, M, K,
                                                         xstride, ystride, (gx::s1_mask() & 2) ? 1 : 0);
    } else if (g.dm16 >= 4) {   // 44.32: compact blobs MUST be decoded by the compact kernels
        if ((K & 31) != 0) return false;
        const size_t smem = (size_t)TB * 32u * sizeof(gxi::BlockQ8_1);
        const int cf = (gx::s1_mask() & 2) ? 1 : 0;
        if (g.dm16 == 4)
            k_gemv_swiglu_compact_b<4, TB><<<blocks, 256, smem, s>>>(g.q, g.dm, u.q, u.dm, x, out,
                                                                     M, K, xstride, ystride, cf);
        else if (g.dm16 == 5)
            k_gemv_swiglu_compact_b<5, TB><<<blocks, 256, smem, s>>>(g.q, g.dm, u.q, u.dm, x, out,
                                                                     M, K, xstride, ystride, cf);
        else if (g.dm16 == 6)
            k_gemv_swiglu_compact_b<6, TB><<<blocks, 256, smem, s>>>(g.q, g.dm, u.q, u.dm, x, out,
                                                                     M, K, xstride, ystride, cf);
        else if (g.dm16 == 7)
            k_gemv_swiglu_compact_b<7, TB><<<blocks, 256, smem, s>>>(g.q, g.dm, u.q, u.dm, x, out,
                                                                     M, K, xstride, ystride, cf);
        else if (g.dm16 == 8)
            k_gemv_swiglu_compact_b<8, TB><<<blocks, 256, smem, s>>>(g.q, g.dm, u.q, u.dm, x, out,
                                                                     M, K, xstride, ystride, cf);
        else if (g.dm16 == 10)
            k_gemv_swiglu_compact_b<10, TB><<<blocks, 256, smem, s>>>(g.q, g.dm, u.q, u.dm, x, out,
                                                                      M, K, xstride, ystride, cf);
        else
            k_gemv_swiglu_compact_b<9, TB><<<blocks, 256, smem, s>>>(g.q, g.dm, u.q, u.dm, x, out,
                                                                     M, K, xstride, ystride, cf);
    } else {
        const size_t smem = (size_t)TB * 16u * sizeof(gxi::BlockQ8_1);
        if (g.dm16 == 1)
            k_gemv_swiglu_i8_b<1, TB><<<blocks, 256, smem, s>>>(g.q, g.dm, u.q, u.dm, x, out, M, K,
                                                                xstride, ystride, (gx::s1_mask() & 2) ? 1 : 0);
        else
            k_gemv_swiglu_i8_b<0, TB><<<blocks, 256, smem, s>>>(g.q, g.dm, u.q, u.dm, x, out, M, K,
                                                                xstride, ystride, (gx::s1_mask() & 2) ? 1 : 0);
    }
    GXH(hipGetLastError());
    return true;
}

template <int TB>
static inline bool tq8_comb_b(const I8Mat& m, const float* x, float* out, const float* routed,
                              const float* shg, int64_t M, int64_t K, int64_t xstride,
                              int64_t ystride, hipStream_t s) {
    if (!m.q || !m.dm) return false;
    if (m.dm16 == 12) return false;   // 44.48: falls back to tq8_b + k_moe_combine_b
    if (std::getenv("GX_NOFUSESHEXP")) return false;
    const int blocks = (int)((M + 7) / 8);
    if (m.dm16 == 3) {
        if ((K & 63) != 0) return false;
        const size_t smem = (size_t)TB * 512u * sizeof(float);
        k_gemv_comb_q2_b<TB><<<blocks, 256, smem, s>>>((const uint8_t*)m.q, x, out, routed, shg, M,
                                                       K, xstride, ystride);
    } else if (m.dm16 == 2) {
        if ((K & 31) != 0 || (K >> 5) > 64) return false;
        const size_t smem = (size_t)TB * (size_t)(K >> 5) * sizeof(gxi::BlockQ8_1);
        k_gemv_comb_n4_b<TB><<<blocks, 256, smem, s>>>((const uint8_t*)m.q, m.dm, x, out, routed,
                                                       shg, M, K, xstride, ystride, (gx::s1_mask() & 2) ? 1 : 0);
    } else if (m.dm16 >= 4) {   // 44.32: compact blobs MUST be decoded by the compact kernels
        if ((K & 31) != 0 || (K >> 5) > 64) return false;
        const size_t smem = (size_t)TB * (size_t)(K >> 5) * sizeof(gxi::BlockQ8_1);
        const int cf = (gx::s1_mask() & 2) ? 1 : 0;
        if (m.dm16 == 4)
            k_gemv_comb_compact_b<4, TB><<<blocks, 256, smem, s>>>(m.q, m.dm, x, out, routed, shg,
                                                                   M, K, xstride, ystride, cf);
        else if (m.dm16 == 5)
            k_gemv_comb_compact_b<5, TB><<<blocks, 256, smem, s>>>(m.q, m.dm, x, out, routed, shg,
                                                                   M, K, xstride, ystride, cf);
        else if (m.dm16 == 6)
            k_gemv_comb_compact_b<6, TB><<<blocks, 256, smem, s>>>(m.q, m.dm, x, out, routed, shg,
                                                                   M, K, xstride, ystride, cf);
        else if (m.dm16 == 7)
            k_gemv_comb_compact_b<7, TB><<<blocks, 256, smem, s>>>(m.q, m.dm, x, out, routed, shg,
                                                                   M, K, xstride, ystride, cf);
        else if (m.dm16 == 8)
            k_gemv_comb_compact_b<8, TB><<<blocks, 256, smem, s>>>(m.q, m.dm, x, out, routed, shg,
                                                                   M, K, xstride, ystride, cf);
        else if (m.dm16 == 10)
            k_gemv_comb_compact_b<10, TB><<<blocks, 256, smem, s>>>(m.q, m.dm, x, out, routed, shg,
                                                                    M, K, xstride, ystride, cf);
        else
            k_gemv_comb_compact_b<9, TB><<<blocks, 256, smem, s>>>(m.q, m.dm, x, out, routed, shg,
                                                                   M, K, xstride, ystride, cf);
    } else {
        const size_t smem = (size_t)TB * (size_t)(K >> 5) * sizeof(gxi::BlockQ8_1);
        if (m.dm16 == 1)
            k_gemv_comb_i8_b<1, TB><<<blocks, 256, smem, s>>>(m.q, m.dm, x, out, routed, shg, M, K,
                                                              xstride, ystride, (gx::s1_mask() & 2) ? 1 : 0);
        else
            k_gemv_comb_i8_b<0, TB><<<blocks, 256, smem, s>>>(m.q, m.dm, x, out, routed, shg, M, K,
                                                              xstride, ystride, (gx::s1_mask() & 2) ? 1 : 0);
    }
    GXH(hipGetLastError());
    return true;
}

static inline bool tq8_swiglu_bt(const I8Mat& g, const I8Mat& u, const float* x, float* out,
                                 int64_t M, int64_t K, int T, int64_t xstride, int64_t ystride,
                                 hipStream_t s) {
    if (!(bt_new_mask() & 8) && (g.dm16 == 2 || g.dm16 == 3)) return false;
    if (bt_seq_mode()) {
        for (int t = 0; t < T; ++t)
            if (!tq8_swiglu(g, u, x + (size_t)t * xstride, out + (size_t)t * ystride, M, K, s))
                return false;
        return true;
    }
    if (T == 1) return tq8_swiglu(g, u, x, out, M, K, s);
    if (T > 8) {
        return tq8_swiglu_bt(g, u, x, out, M, K, 8, xstride, ystride, s) &&
               tq8_swiglu_bt(g, u, x + (size_t)8 * xstride, out + (size_t)8 * ystride, M, K, T - 8, xstride, ystride, s);
    }
    switch (T) {
        case 2: return tq8_swiglu_b<2>(g, u, x, out, M, K, xstride, ystride, s);
        case 3: return tq8_swiglu_b<3>(g, u, x, out, M, K, xstride, ystride, s);
        case 4: return tq8_swiglu_b<4>(g, u, x, out, M, K, xstride, ystride, s);
        case 5: return tq8_swiglu_b<5>(g, u, x, out, M, K, xstride, ystride, s);
        case 6: return tq8_swiglu_b<6>(g, u, x, out, M, K, xstride, ystride, s);
        case 7: return tq8_swiglu_b<7>(g, u, x, out, M, K, xstride, ystride, s);
        case 8: return tq8_swiglu_b<8>(g, u, x, out, M, K, xstride, ystride, s);
        default: return false;
    }
}

static inline bool tq8_comb_bt(const I8Mat& m, const float* x, float* out, const float* routed,
                               const float* shg, int64_t M, int64_t K, int T, int64_t xstride,
                               int64_t ystride, hipStream_t s) {
    if (!(bt_new_mask() & 8) && (m.dm16 == 2 || m.dm16 == 3)) return false;
    if (bt_seq_mode()) {
        for (int t = 0; t < T; ++t)
            if (!tq8_comb(m, x + (size_t)t * xstride, out + (size_t)t * ystride,
                          routed + (size_t)t * kEmbd, shg + t, M, K, s))
                return false;
        return true;
    }
    if (T == 1) return tq8_comb(m, x, out, routed, shg, M, K, s);
    if (T > 8) {
        return tq8_comb_bt(m, x, out, routed, shg, M, K, 8, xstride, ystride, s) &&
               tq8_comb_bt(m, x + (size_t)8 * xstride, out + (size_t)8 * ystride,
                           routed + (size_t)8 * kEmbd, shg + 8, M, K, T - 8, xstride, ystride, s);
    }
    switch (T) {
        case 2: return tq8_comb_b<2>(m, x, out, routed, shg, M, K, xstride, ystride, s);
        case 3: return tq8_comb_b<3>(m, x, out, routed, shg, M, K, xstride, ystride, s);
        case 4: return tq8_comb_b<4>(m, x, out, routed, shg, M, K, xstride, ystride, s);
        case 5: return tq8_comb_b<5>(m, x, out, routed, shg, M, K, xstride, ystride, s);
        case 6: return tq8_comb_b<6>(m, x, out, routed, shg, M, K, xstride, ystride, s);
        case 7: return tq8_comb_b<7>(m, x, out, routed, shg, M, K, xstride, ystride, s);
        case 8: return tq8_comb_b<8>(m, x, out, routed, shg, M, K, xstride, ystride, s);
        default: return false;
    }
}

// ---------------------------------------------------------------- batch phase driver
} }  // namespace gx::tp2
#define GX_V03_MOE_LOOKAHEAD_GPU_BATCH
#include "kernels/moe_v03_lookahead_ar.hip"
namespace gx { namespace tp2 {
#else
namespace d4_tree {
struct TreeDesc {
    int C = 0;
    int B = 0;
    __host__ __device__ inline int T() const { return C + B; }
    __host__ __device__ inline bool valid() const {
        return C >= 2 && C <= 5 && B >= 1 && B <= 3 && B < C && (C + B) <= kMaxT;
    }
    __host__ __device__ inline int par(int t) const {
        return (t == 0) ? -1 : ((t < C) ? (t - 1) : (t - C));
    }
    __host__ __device__ inline int depth(int t) const {
        return (t < C) ? t : ((t - C) + 1);
    }
};
struct PathDesc {
    int a = 0;
    int8_t idx[8] = {0, 1, 2, 3, 4, 5, 6, 7};
    int leaf_src = -1;
};
}  // namespace d4_tree
#endif  // !GX_ACTIVE_IS_GLIMMER15 && !GX_ACTIVE_IS_HY41
static inline void tp2_ar_b(Args& P, int T, hipStream_t s, BatchSpace* S_hcw = nullptr);

template <typename Spec = gx::ActiveSpec>
static inline bool tp2_layer_phase_b(Args* Pt, int T, const LayerAddr* lay_dev,
                                     const LayerAddr* lay_host, float* conv_base,
                                     float* ssm_base, __half* kc_base, __half* vc_base, int L,
                                     int phase, hipStream_t s, BatchSpace& S,
                                     StepHook* hook = nullptr, bool lazy = false,
                                     bool fuse_ar = false,
                                     const d4_tree::TreeDesc* tree = nullptr,
                                     const MultiSlotDesc* ms = nullptr,
                                     const gx::v045::DynTreeMeta* d_dyntree = nullptr,
                                     bool allow_v03_ear = true,
                                     int tok_off = 0) {
#if GX_ACTIVE_IS_GLIMMER15
    (void)lay_dev; (void)conv_base; (void)ssm_base; (void)kc_base; (void)vc_base;
    (void)hook; (void)lazy; (void)fuse_ar; (void)tree; (void)allow_v03_ear; (void)tok_off;
    static_assert(kArSlotsB == 16 &&
                  kArBatchStride == (((kMaxBatchSlots > 16) ? kMaxBatchSlots : 16) * kEmbd),
                  "Glimmer-1.5 T=1 and batch AR ring strides must stay in exact lockstep");
    return gx::glimmer15::glimmer15_layer_phase<gx::ActiveSpec>(
        Pt[0], lay_host[L], gx::glimmer15::g15_card_rt(Pt[0].rank),
        L, phase, 0, T, S.R, (ms == nullptr) ? S.df2_tap : nullptr,
        kArSlotsB, kArBatchStride, s, S.pos, d_dyntree);
}
static inline void tp2_ar_b(Args& P, int T, hipStream_t s, BatchSpace* S_hcw) {
    (void)P; (void)T; (void)s; (void)S_hcw;
}
template <typename Spec = gx::ActiveSpec>
static inline void tp2_head_b(Args* Pt, int T, hipStream_t s) {
    if (bt_skip_mask() & 8) return;
    auto& RT = gx::glimmer15::g15_card_rt(Pt[0].rank);
    const int m_loc = RT.vocab_layout.row_count(Pt[0].rank);
    int off = 0;
    while (off < T) {
        const int c = (T - off > kMaxT) ? kMaxT : (T - off);
        gx::glimmer15::glimmer15_head_forward<gx::ActiveSpec>(
            Pt[0], RT,
            Pt[0].R + (size_t)off * (size_t)kEmbd,
            Pt[0].logits_loc + (size_t)off * (size_t)m_loc,
            c, s, false);
        off += c;
    }
}
#elif GX_ACTIVE_IS_HY41
    (void)lay_dev; (void)lay_host; (void)conv_base; (void)ssm_base; (void)kc_base; (void)vc_base;
    (void)hook; (void)lazy; (void)fuse_ar; (void)tree; (void)ms; (void)d_dyntree; (void)allow_v03_ear; (void)tok_off;
    if (phase > 1) return false;
    auto& RT = gx::hy41::hy41_card_rt(Pt[0].rank);
    return gx::hy41::hy41_layer_phase<gx::ActiveSpec>(RT, L, phase, 0, T, S.pos, s);
}
static inline void tp2_ar_b(Args& P, int T, hipStream_t s, BatchSpace* S_hcw) {
    (void)P; (void)T; (void)s; (void)S_hcw;
}
template <typename Spec = gx::ActiveSpec>
static inline void tp2_head_b(Args* Pt, int T, hipStream_t s) {
    if (bt_skip_mask() & 8) return;
    auto& RT = gx::hy41::hy41_card_rt(Pt[0].rank);
    const int m_loc = RT.vocab_layout.row_count(Pt[0].rank);
    int off = 0;
    while (off < T) {
        const int c = (T - off > kMaxT) ? kMaxT : (T - off);
        gx::hy41::hy41_head_forward<gx::ActiveSpec>(
            RT, c, Pt[0].logits_loc + (size_t)off * (size_t)m_loc, s);
        off += c;
    }
    GXH(hipGetLastError());
}
#else
    if constexpr (Spec::kFamily == gx::ModelFamily::kNemoChonk95B) {
        (void)lay_dev; (void)lay_host; (void)conv_base; (void)ssm_base;
        (void)kc_base; (void)vc_base; (void)hook; (void)lazy; (void)fuse_ar;
        (void)tree; (void)d_dyntree; (void)allow_v03_ear; (void)tok_off;
        // Universal tp2_layer_phase_b contract (v0.6.0-rc2 Trap 3B):
        // return true iff AR is already done / not needed (caller calls tp2_ar_b iff false).
        // nc_forward_phase returns need_ar (true on TP=2 phases needing 3072-AR, false on TP=1/FFN-less).
        const bool need_ar = gx::nemochonk::nc_forward_phase(
            Pt[0].rank, L, phase, T, S.pos, 0,
            S.R, S.mixed, S.block_out,
            (ms != nullptr) ? ms->slot_t : nullptr,
            (ms == nullptr) ? S.df2_tap : nullptr,
            Pt[0].df2_n_taps, Pt[0].df2_tap_entry, s);
        return !need_ar;
    } else if constexpr (Spec::kFamily == gx::ModelFamily::kDeepSeekV41Flash) {
        (void)lay_dev; (void)lay_host; (void)conv_base; (void)ssm_base;
        (void)kc_base; (void)vc_base; (void)hook; (void)lazy; (void)fuse_ar;
        (void)tree; (void)ms; (void)d_dyntree; (void)allow_v03_ear;
        return gx::dsv41::dsv41_forward_phase(
            Pt[0].rank, L, phase, T, 0, S.R, S.mixed, S.block_out, s);
    } else {
    const LayerAddr& A = lay_host[L];
    const bool is_qsa = (gx::ActiveSpec::global_kv_slot(L) >= 0);
    const int bskip = bt_skip_mask();
    if (!S.aux_init && T > 0) {
        Args& Q0 = Pt[0];
        S.aux_k8 = Q0.k8;  S.aux_v8 = Q0.v8;  S.aux_ks = Q0.ks;  S.aux_vs = Q0.vs;
        S.aux_k8h = Q0.k8h; S.aux_v8h = Q0.v8h; S.aux_ksh = Q0.ksh; S.aux_vsh = Q0.vsh;
        S.aux_ip = Q0.idx_pool; S.aux_id = Q0.idx_dead; S.aux_it = Q0.idx_tail;
        S.aux_isc = Q0.idx_score; S.aux_isel = Q0.idx_sel; S.aux_ins = Q0.idx_nsel;
        S.aux_idx_blocks = Q0.idx_blocks;
        S.aux_iqsave = Q0.idx_qsave;
        S.aux_sq8 = Q0.ssm_q8;
        S.aux_ssc = Q0.ssm_sc;
        S.aux_init = true;
    }
    for (int t = 0; t < T; ++t) {
        Pt[t].lay = lay_dev + L;
        Pt[t].conv_st = conv_base + (int64_t)L * kGdnQkvLoc * 4;
        Pt[t].ssm_st = Pt[t].gdn_i8 ? ssm_base : (ssm_base + (int64_t)L * kLocVHeads * 128 * 128);
        if (Pt[t].gdn_i8) {
            Pt[t].ssm_q8 = S.aux_sq8 + (int64_t)L * (int64_t)sq_gdn::SqLayout<gx::ActiveSpec>::kQ8LayerU32;
            Pt[t].ssm_sc = S.aux_ssc + (int64_t)L * (int64_t)sq_gdn::SqLayout<gx::ActiveSpec>::kScLayerU16;
        }
        const int gkv_slot = gx::ActiveSpec::global_kv_slot(L);
        const int64_t ql_l = (gkv_slot >= 0) ? (int64_t)gkv_slot : 0ll;
        Pt[t].qsa_layer = (int)ql_l;
        Pt[t].kc = kc_base + ql_l * kKvSlotElems;
        Pt[t].vc = vc_base + ql_l * kKvSlotElems;
        if (Pt[t].kv_i8 && Q_kv_has_pager(Pt[t])) {
            // 44.57 Phase 4B-2 + §52.1: paged pool layout (null kv_page_slot while unspilled).
            Args& Q = Pt[t];
            const int64_t ql = ql_l;
            const int64_t kcs = (int64_t)kv_code_stride(Q.kv_i8);
            const int64_t ksh = (int64_t)kv_sc_halves(Q.kv_i8);
            const int64_t pl = ql * (int64_t)Q.kv_pager.vram_pages * 8 * (int64_t)kLocKvHeads;
            const int64_t sl = ql * (int64_t)Q.kv_max * (int64_t)kLocKvHeads;
            Q.k8 = Q.k8_pool + pl * kcs;
            Q.v8 = Q.v8_pool + pl * kcs;
            Q.ks = S.aux_ks + sl * ksh;
            Q.vs = S.aux_vs + sl * ksh;
            Q.kv_page_slot = Q.kv_pager_unspilled
                                 ? nullptr
                                 : (Q.pslot_pool + ql * (int64_t)Q.kv_pager.max_pages);
            Q.qsa_layer = (int)ql;
            Q.k8h = nullptr; Q.v8h = nullptr; Q.ksh = nullptr; Q.vsh = nullptr;
        } else if (Pt[t].kv_i8) {
            Args& Q = Pt[t];
            const int64_t sl = ql_l * (int64_t)Q.kv_res * (int64_t)kLocKvHeads;
            const int64_t hl = ql_l * (int64_t)(Q.kv_max - Q.kv_res) * (int64_t)kLocKvHeads;
            const int64_t kcs = (int64_t)kv_code_stride(Q.kv_i8);
            const int64_t ksh = (int64_t)kv_sc_halves(Q.kv_i8);
            Q.k8 = S.aux_k8 + sl * kcs;
            Q.v8 = S.aux_v8 + sl * kcs;
            Q.ks = S.aux_ks + sl * ksh;
            Q.vs = S.aux_vs + sl * ksh;
            Q.k8h = S.aux_k8h ? S.aux_k8h + hl * kcs : nullptr;
            Q.v8h = S.aux_v8h ? S.aux_v8h + hl * kcs : nullptr;
            Q.ksh = S.aux_ksh ? S.aux_ksh + hl * ksh : nullptr;
            Q.vsh = S.aux_vsh ? S.aux_vsh + hl * ksh : nullptr;
        }
        if (Pt[t].idx_pool != nullptr) {
            Args& Q = Pt[t];
            const int64_t isl = ql_l;
            Q.idx_pool = S.aux_ip + isl * (int64_t)(Q.idx_blocks + 1) * 128;
            Q.idx_dead = S.aux_id + isl * 128;
            Q.idx_tail = S.aux_it + isl * 3 * 128;
            Q.idx_score = S.aux_isc + isl * (int64_t)Q.idx_blocks;
            Q.idx_sel = S.aux_isel + isl * 2056;
            Q.idx_nsel = S.aux_ins + isl;
            Q.idx_qsave = S.aux_iqsave ? S.aux_iqsave + isl * 512 : nullptr;
        }
    }
    if (phase == 0) {
        if (ms == nullptr && Pt[0].rank == 0 && S.df2_tap != nullptr && !Pt[0].df2_tap_block_input) {
            for (int ti = 0; ti < Pt[0].df2_n_taps; ++ti) {
                if (L == Pt[0].df2_tap_entry[ti]) {
                    k_df2_tap_hc_mean_b<<<dim3(grd(kEmbd >> 2, 256), (unsigned)T), 256, 0, s>>>(
                        S.R, S.df2_tap, Pt[0].df2_n_taps, ti);
                    break;
                }
            }
        }
        if (L == gx::ActiveSpec::kPleLayer) {
            if (ms != nullptr) {
                (void)d1_batch::launch_ple_ms_b<gx::ActiveSpec>(Pt[0], T, S, *ms, s);
            } else if (!hook && d_dyntree != nullptr &&
                       gx::v045::launch_ple_dyntree_v045<gx::ActiveSpec>(Pt[0], S, d_dyntree, T, s)) {
                // v0.4.5: non-mutating 0-ULP dynamic-tree PLE conv
            } else if (!hook && tree != nullptr && tree->valid() &&
                d4_tree::launch_ple_tree_b<gx::ActiveSpec>(Pt[0], S, *tree, s)) {
                // Wave D4A: non-mutating 0-ULP comb-tree PLE conv
            } else if (!hook && d1_batch::launch_ple_b<gx::ActiveSpec>(Pt[0], T, S, s)) {
                // Batched PLE wrote S.xn_t directly (0 D2D copies) and updated S.R + P.ple_hist.
            } else {
                for (int t = 0; t < T; ++t) {
                    if (hook) hook->before_ple(Pt[t], L);
                    tp2_ple(Pt[t], s);
                    if (hook) hook->after_ple(Pt[t], L);
                    GXH(hipMemcpyAsync(S.xn_t + (int64_t)t * kD, Pt[t].xn,
                                       (size_t)kD * sizeof(float), hipMemcpyDeviceToDevice, s));
                }
            }
        }
        // §44.28 zero-copy rollback buffers: on GDN layers (when !hook), write site-0 mixed
        // directly into S.mixed0[L] and qkv directly into S.qkv_t[L], eliminating all 84 D2D
        // hipMemcpyAsync nodes per window (QSA layers never read S.mixed0 during rollback).
        const bool zc = (bt_new_mask() & 32) != 0;
        float* m0_gdn = S.mixed0 + ((int64_t)L * S.maxt) * kEmbd;
        float* mixed_site0 = (!is_qsa && !hook && zc) ? m0_gdn : S.mixed;
        bool have_mq8 = false;
        if (!(bskip & 1)) tp2_hc_read_b(Pt, T, A, 0, s, S, mixed_site0, hook != nullptr, &have_mq8);
        if (ms == nullptr && Pt[0].rank == 0 && S.df2_tap != nullptr && Pt[0].df2_tap_block_input) {
            for (int ti = 0; ti < Pt[0].df2_n_taps; ++ti) {
                if (L == Pt[0].df2_tap_entry[ti]) {
                    k_df2_tap_copy_b<<<dim3(grd(kEmbd >> 2, 256), (unsigned)T), 256, 0, s>>>(
                        mixed_site0, S.df2_tap, Pt[0].df2_n_taps, ti);
                    break;
                }
            }
        }
        if (hook) for (int t = 0; t < T; ++t) hook->after_hc_read(Pt[t], L, 0);
        if (!have_mq8 && (w6b_batch::w6b_mask() & 2) && S.mixed_q8 && !bt_seq_mode() &&
            T >= 2 && T <= S.maxt) {
            w6b_batch::k_quant_q8_b<<<dim3(kEmbd >> 5, T), 32, 0, s>>>(
                mixed_site0, S.mixed_q8, kEmbd, kEmbd);
            have_mq8 = true;
        }
        const gxi::BlockQ8_1* mq8 = have_mq8 ? S.mixed_q8 : nullptr;
        if (mixed_site0 != m0_gdn && !is_qsa)
            GXH(hipMemcpyAsync(m0_gdn, S.mixed, (size_t)T * kEmbd * sizeof(float),
                               hipMemcpyDeviceToDevice, s));
        if (is_qsa) {
            bool have_aoq8 = false;
            gxi::BlockQ8_1* aoq8 = ((w6b_batch::w6b_mask() & 2) && S.attn_o_q8) ? S.attn_o_q8 : nullptr;
            bool p1_paged_done = false;
            if (!gx::v04::w2::v04_w2_sub_for_t(gx::v04::w2::kW2BitQsaAttn, T) &&
                gxt3_v03::p1_batch_decode_enabled() && Q_kv_paged(Pt[0]) &&
                ms == nullptr && d_dyntree == nullptr && (tree == nullptr || !tree->valid()) && !(bskip & 2)) {
                p1_paged_done = tp2_qsa_paged_p1_b(Pt, T, A, S, L, s, aoq8, &have_aoq8, mq8);
            }
            if (!p1_paged_done) {
                const bool w2_qsa_qkv = gx::v04::w2::v04_w2_sub_for_t(gx::v04::w2::kW2BitQsaQkv, T);
                int qkv_rc = w2_qsa_qkv
                    ? gx::v04::w2::launch_v04_qsa_qkv_wmma<gx::ActiveSpec>(
                          A, T, mq8, S.mixed, S.qg, S.kv, s)
                    : 0;
                if (qkv_rc == 0)
                    qkv_rc = w6b_batch::launch_qsa_qkv_fused_q8_w6b<gx::ActiveSpec>(
                        A, T, mq8, S.qg, S.kv, s);
                if (qkv_rc == 0)
                    qkv_rc = d1_batch::launch_qsa_qkv_fused_b<gx::ActiveSpec>(Pt[0], A, T, S.mixed,
                                                                              S.qg, S.kv, s);
                if (qkv_rc == 0) {
                    constexpr int kKvW = kLocKvHeads * kHeadDim;
                    if (!(w2_qsa_qkv &&
                          gx::v04::w2::launch_v04_i8mat_wmma(A.k8, mq8, S.mixed, S.kv + 0, kKvW, kEmbd,
                                                             2 * kKvW, T, s)) &&
                        !w6b_batch::launch_gemv_q8_w6b(A.k8, mq8, S.kv + 0, kKvW, kEmbd, T,
                                                       2 * kKvW, s) &&
                        !tq8_b(A.k8, S.mixed, S.kv + 0, kKvW, kEmbd, T, kEmbd, 2 * kKvW, s))
                        for (int t = 0; t < T; ++t)
                            tq8(A.k8, Pt[t].mixed, Pt[t].kv, kKvW, kEmbd, s, "attn_k");
                    if (!(w2_qsa_qkv &&
                          gx::v04::w2::launch_v04_i8mat_wmma(A.v8, mq8, S.mixed, S.kv + kKvW, kKvW, kEmbd,
                                                             2 * kKvW, T, s)) &&
                        !w6b_batch::launch_gemv_q8_w6b(A.v8, mq8, S.kv + kKvW, kKvW, kEmbd, T,
                                                       2 * kKvW, s) &&
                        !tq8_b(A.v8, S.mixed, S.kv + kKvW, kKvW, kEmbd, T, kEmbd, 2 * kKvW, s))
                        for (int t = 0; t < T; ++t)
                            tq8(A.v8, Pt[t].mixed, Pt[t].kv + kKvW, kKvW, kEmbd, s, "attn_v");
                }
                if (qkv_rc < 2) {
                    if (!(w2_qsa_qkv &&
                          gx::v04::w2::launch_v04_i8mat_wmma(A.qg8, mq8, S.mixed, S.qg, kQsaQLoc, kEmbd,
                                                             kQsaQLoc, T, s)) &&
                        !w6b_batch::launch_gemv_q8_w6b(A.qg8, mq8, S.qg, kQsaQLoc, kEmbd, T,
                                                       kQsaQLoc, s) &&
                        !tq8_b(A.qg8, S.mixed, S.qg, kQsaQLoc, kEmbd, T, kEmbd, kQsaQLoc, s))
                        for (int t = 0; t < T; ++t)
                            tq8(A.qg8, Pt[t].mixed, Pt[t].qg, kQsaQLoc, kEmbd, s, "attn_q");
                }
                if (!(bskip & 2)) tp2_qsa_attn_b(Pt, T, A, S, L, s, tree, aoq8, &have_aoq8, mq8, ms, d_dyntree);
            }
            if (gx::v04::w2::v04_w2_sub_for_t(gx::v04::w2::kW2BitOutProj, T) && !hook) {
                if (!have_aoq8 && S.attn_o_q8) {
                    w6b_batch::k_quant_q8_b<<<dim3(kQsaOutKLoc >> 5, T), 32, 0, s>>>(
                        S.attn_o, S.attn_o_q8, kQsaOutKLoc, kQsaOutKLoc);
                    have_aoq8 = true;
                }
                const int do_hcw = (fuse_ar && bt_hcw_on()) ? 1 : 0;
                if ((fuse_ar || gx::ActiveSpec::kTP == 1) &&
                    gx::v04::p2::launch_v04_p2_i8mat_wmma_ar_tail<gx::ActiveSpec>(
                        Pt[0], A.aout8, have_aoq8 ? S.attn_o_q8 : nullptr, S.attn_o,
                        S.block_out, do_hcw ? S.R : nullptr, do_hcw ? S.inject : nullptr,
                        do_hcw, kEmbd, kQsaOutKLoc, T, kArSlotsB, kArBatchStride, s)) {
                    GXH(hipGetLastError());
                    return fuse_ar;
                }
                if (gx::v04::w2::launch_v04_i8mat_wmma(
                        A.aout8, have_aoq8 ? S.attn_o_q8 : nullptr, S.attn_o,
                        S.block_out, kEmbd, kQsaOutKLoc, kEmbd, T, s)) {
                    GXH(hipGetLastError());
                    return false;
                }
            }
            if (fuse_ar && !hook && have_aoq8 &&
                w6b_batch::launch_out_ar_q8_w6b<gx::ActiveSpec>(Pt[0], A.aout8, S.attn_o_q8, S,
                                                                kQsaOutKLoc, T, s))
                return true;
            if (fuse_ar && !hook &&
                d1_batch::launch_out_ar_b<gx::ActiveSpec>(Pt[0], A.aout8, S.attn_o, S,
                                                          kQsaOutKLoc, T, kQsaOutKLoc, s))
                return true;
            if (!(have_aoq8 && w6b_batch::launch_gemv_q8_w6b(A.aout8, S.attn_o_q8, S.block_out,
                                                             kEmbd, kQsaOutKLoc, T, kEmbd, s)) &&
                !tq8_b(A.aout8, S.attn_o, S.block_out, kEmbd, kQsaOutKLoc, T, kQsaOutKLoc, kEmbd, s))
                for (int t = 0; t < T; ++t)
                    tq8(A.aout8, Pt[t].attn_o, Pt[t].block_out, kEmbd, kQsaOutKLoc, s,
                        "attn_output");
        } else {
            float* qkv_dst = S.qkv_t + ((int64_t)L * S.maxt) * kGdnQkvLoc;
            const bool v04_gdn_fused_ok = (ms == nullptr) && (tree == nullptr || !tree->valid()) &&
                                          !Pt[0].gdn_i8 && g_bgd_b &&
                                          w4c_prod::w4c_bgdn_enabled() && !(bskip & 2);
            const bool s50_gdn_ok = v04_gdn_fused_ok && (d_dyntree == nullptr);
            bool v04_gdn_qkv = false;
            bool v04_gdn_conv = false;
            if (gx::v04::w2::v04_w2_sub_for_t(gx::v04::w2::kW2BitGdnQkv, T)) {
                if (v04_gdn_fused_ok &&
                    gx::v04::w2::launch_v04_gdn_qkv_gate_conv_ab_wmma<gx::ActiveSpec>(
                        Pt[0], A, T, mq8, mixed_site0, qkv_dst, S.y, S.z, S.block_out, s,
                        d_dyntree, /*update_conv_st=*/(d_dyntree == nullptr))) {
                    v04_gdn_qkv = true;
                    v04_gdn_conv = true;
                } else if (gx::v04::w2::launch_v04_gdn_qkv_gate_wmma<gx::ActiveSpec>(
                               A, T, mq8, mixed_site0, qkv_dst, S.z, s)) {
                    v04_gdn_qkv = true;
                    if (s50_gdn_ok &&
                        gx::v04::w2::launch_v04_gdn_conv_ab<gx::ActiveSpec>(
                            Pt[0], T, mixed_site0, qkv_dst, S.y, S.block_out, s)) {
                        v04_gdn_conv = true;
                    }
                }
            }
            const bool s50_gdn_fused = !v04_gdn_qkv && s50_gdn_ok &&
                s50_fast::launch_gdn_qkv_gate_conv_ab_s50<gx::ActiveSpec>(
                    Pt[0], T, A, mq8, mixed_site0, qkv_dst, S.y, S.z, S.block_out, s);
            if (!v04_gdn_qkv && !s50_gdn_fused &&
                !w6b_batch::launch_gdn_qkv_gate_q8_w6b<gx::ActiveSpec>(A, T, mq8, qkv_dst, S.z, s)) {
                if (!w6b_batch::launch_gemv_q8_w6b(A.qkv8, mq8, qkv_dst, kGdnQkvLoc, kEmbd, T,
                                                   kGdnQkvLoc, s) &&
                    !tq8_b(A.qkv8, mixed_site0, qkv_dst, kGdnQkvLoc, kEmbd, T, kEmbd, kGdnQkvLoc, s))
                    for (int t = 0; t < T; ++t)
                        tq8(A.qkv8, mixed_site0 + (size_t)t * kEmbd,
                            qkv_dst + (size_t)t * kGdnQkvLoc, kGdnQkvLoc, kEmbd, s, "attn_qkv");
                if (!w6b_batch::launch_gemv_q8_w6b(A.agate8, mq8, S.z, kGdnGateLoc, kEmbd, T,
                                                   kGdnGateLoc, s) &&
                    !tq8_b(A.agate8, mixed_site0, S.z, kGdnGateLoc, kEmbd, T, kEmbd, kGdnGateLoc, s))
                    for (int t = 0; t < T; ++t)
                        tq8(A.agate8, mixed_site0 + (size_t)t * kEmbd, Pt[t].z, kGdnGateLoc, kEmbd, s,
                            "attn_gate");
            }
            bool have_soq8 = false;
            gxi::BlockQ8_1* soq8 = ((w6b_batch::w6b_mask() & 2) && S.ssmo_q8) ? S.ssmo_q8 : nullptr;
            if (!(bskip & 2))
                tp2_gdn_b(Pt, T, mixed_site0, qkv_dst, S, s, g_bgd_b, lazy, tree, soq8, &have_soq8,
                          v04_gdn_conv || s50_gdn_fused, v04_gdn_conv || s50_gdn_fused, ms, L, d_dyntree);
            // §44.28b2: ssm_out reads S.ssmo (kGdnGateLoc stride), the S.y conv buffer is read-only.
            if (gx::v04::w2::v04_w2_sub_for_t(gx::v04::w2::kW2BitOutProj, T) && !hook) {
                if (!have_soq8 && S.ssmo_q8) {
                    w6b_batch::k_quant_q8_b<<<dim3(kGdnGateLoc >> 5, T), 32, 0, s>>>(
                        S.ssmo, S.ssmo_q8, kGdnGateLoc, kGdnGateLoc);
                    have_soq8 = true;
                }
                const int do_hcw = (fuse_ar && bt_hcw_on()) ? 1 : 0;
                if ((fuse_ar || gx::ActiveSpec::kTP == 1) &&
                    gx::v04::p2::launch_v04_p2_i8mat_wmma_ar_tail<gx::ActiveSpec>(
                        Pt[0], A.ssmout8, have_soq8 ? S.ssmo_q8 : nullptr, S.ssmo,
                        S.block_out, do_hcw ? S.R : nullptr, do_hcw ? S.inject : nullptr,
                        do_hcw, kEmbd, kGdnGateLoc, T, kArSlotsB, kArBatchStride, s)) {
                    GXH(hipGetLastError());
                    return fuse_ar;
                }
                if (gx::v04::w2::launch_v04_i8mat_wmma(
                        A.ssmout8, have_soq8 ? S.ssmo_q8 : nullptr, S.ssmo,
                        S.block_out, kEmbd, kGdnGateLoc, kEmbd, T, s)) {
                    GXH(hipGetLastError());
                    return false;
                }
            }
            if (fuse_ar && !hook && have_soq8 &&
                w6b_batch::launch_out_ar_q8_w6b<gx::ActiveSpec>(Pt[0], A.ssmout8, S.ssmo_q8, S,
                                                                kGdnGateLoc, T, s))
                return true;
            if (fuse_ar && !hook &&
                d1_batch::launch_out_ar_b<gx::ActiveSpec>(Pt[0], A.ssmout8, S.ssmo, S,
                                                          kGdnGateLoc, T, kGdnGateLoc, s))
                return true;
            if (!(have_soq8 && w6b_batch::launch_gemv_q8_w6b(A.ssmout8, S.ssmo_q8, S.block_out,
                                                             kEmbd, kGdnGateLoc, T, kEmbd, s)) &&
                !tq8_b(A.ssmout8, S.ssmo, S.block_out, kEmbd, kGdnGateLoc, T, kGdnGateLoc, kEmbd, s))
                for (int t = 0; t < T; ++t)
                    tq8(A.ssmout8, Pt[t].ssm_o, Pt[t].block_out, kEmbd, kGdnGateLoc, s, "ssm_out");
        }
        return false;
    }
    if (phase == 1) {
        // v0.5.5 S1 + v0.6.0-rc2 (F1): When T > slice_cap (slice_cap = kMaxT when a 0-ULP TB=9..16
        // 2D/persistent kernel exists, else 8 for QFN kFfn > 512, 35B IQ4_XS/IQ4_NL layers, or
        // s50_q8down emitq8), slice Phase 1 into <= slice_cap chunks (e.g. 8+4 at B=12, 8+6 at B=14,
        // 5+4 at T=9, 16+16 at B=32 on 35B Q8_0).
        // Predicate is strictly symmetric across Card 0 & Card 1 (independent of per-card
        // cpu_moe_layer_on) so P2P bar_seq stays in 100% lockstep; allow_v03_ear=false prevents
        // any cross-card cold_out[0] reuse race between consecutive chunks of the same layer L.
        // Zero new kernel template instantiations; T <= 8 and 35B Q8_0 T <= 16 are untouched!
        const int slice_cap = tp2_t16_moe_0ulp_ok(A, T, S) ? kMaxT : 8;
        const bool w3_active = (T <= kMaxT) ? tp2_v04_w3_t16_eligible(A, T, S)
                                            : gx::v04::w3::v04_w3_for_t(T);
        if (T > slice_cap && T <= S.maxt && !bt_seq_mode() && (bt_new_mask() & 4) && !hook &&
            !w3_active) {
            int off = 0;
            while (off < T) {
                const int rem = T - off;
                const int c = (rem == slice_cap + 1) ? (slice_cap / 2 + 1)
                                                     : (rem > slice_cap ? slice_cap : rem);
                BatchSpace S_sub = S;
                S_sub.maxt      = c;
                S_sub.R         = S.R         + (size_t)off * (size_t)kD;
                S_sub.mixed     = S.mixed     + (size_t)off * (size_t)kEmbd;
                S_sub.block_out = S.block_out + (size_t)off * (size_t)kEmbd;
                S_sub.sh_out    = S.sh_out    + (size_t)off * (size_t)kEmbd;
                S_sub.routed    = S.routed    + (size_t)off * (size_t)kEmbd;
                S_sub.hbuf      = S.hbuf      + (size_t)off * (size_t)kTopK * (size_t)kFfn;
                S_sub.sh_h      = S.sh_h      + (size_t)off * (size_t)kFfn;
                S_sub.rlogits   = S.rlogits   + (size_t)off * (size_t)kExperts;
                S_sub.inject    = S.inject    + (size_t)off * (size_t)kHc;
                S_sub.ids       = S.ids       + (size_t)off * (size_t)kTopK;
                S_sub.local_e   = S.local_e   + (size_t)off * (size_t)kTopK;
                S_sub.nl        = S.nl        + off;
                S_sub.rw        = S.rw        + (size_t)off * (size_t)kTopK;
                S_sub.lw        = S.lw        + (size_t)off * (size_t)kTopK;
                S_sub.shg       = S.shg       + off;
                S_sub.xn_t      = S.xn_t      + (size_t)off * (size_t)kD;
                S_sub.hc_xn     = S.hc_xn     + (size_t)off * (size_t)kD;
                S_sub.rs_t      = S.rs_t      + (size_t)off * (size_t)kHc;
                S_sub.lo_t      = S.lo_t      + (size_t)off * (size_t)kLR;
                S_sub.gate_t    = S.gate_t    + (size_t)off * (size_t)kD;
                S_sub.hc_xn_q8  = S.hc_xn_q8
                                      ? (void*)((gxi::BlockQ8_1*)S.hc_xn_q8 +
                                                (size_t)off * (size_t)(kD >> 5))
                                      : nullptr;
                S_sub.mixed_q8  = S.mixed_q8
                                      ? (S.mixed_q8 + (size_t)off * (size_t)(kEmbd >> 5))
                                      : nullptr;
                S_sub.down_part = S.down_part
                                      ? (S.down_part + (size_t)off * (size_t)kTopK * (size_t)kEmbd)
                                      : nullptr;
                const bool c_ar1 = tp2_layer_phase_b(Pt + off, c, lay_dev, lay_host, conv_base,
                                                     ssm_base, kc_base, vc_base, L, 1, s, S_sub,
                                                     nullptr, lazy, fuse_ar, tree, ms, d_dyntree,
                                                     /*allow_v03_ear=*/false, tok_off + off);
                if (fuse_ar && !c_ar1) {
                    tp2_ar_b(Pt[off], c, s, &S_sub);
                }
                off += c;
            }
            return fuse_ar;
        }
        if (!(bskip & 1) && !bt_hcw_on()) tp2_hc_write_b(T, S, s);
        const bool cpu_moe_on = cpu_moe_layer_on(Pt[0], A, L);
        float* host_mixed = (cpu_moe_on && !hook && !(bskip & 4) &&
                             gx::cpumoe::cpu_moe_mirror_enabled() && T >= 2 && T <= kMaxT)
                                ? Pt[0].cpu_moe.ring->mixed_buf[L & 1][0]
                                : nullptr;
        bool have_mq8 = false;
        bool mixed_mirrored = false;
        if (!(bskip & 1))
            tp2_hc_read_b(Pt, T, A, 1, s, S, nullptr, hook != nullptr, &have_mq8,
                          host_mixed, &mixed_mirrored);
        if (hook) for (int t = 0; t < T; ++t) {
            hook->after_hc_read(Pt[t], L, 1);
            hook->after_moe_input(Pt[t], L);
        }
        if (!have_mq8 && (w6b_batch::w6b_mask() & 6) && S.mixed_q8 && !bt_seq_mode() &&
            T >= 2 && T <= S.maxt) {
            w6b_batch::k_quant_q8_b<<<dim3(kEmbd >> 5, T), 32, 0, s>>>(
                S.mixed, S.mixed_q8, kEmbd, kEmbd);
            have_mq8 = true;
        }
        const gxi::BlockQ8_1* mq8 = have_mq8 ? S.mixed_q8 : nullptr;
        bool ar1_done = false;
        bool cold_consumed = false;
        if (!(bskip & 4)) {
            const bool v03_ear = allow_v03_ear &&
                gx::v03_moe::early_ar_eligible_b<gx::ActiveSpec>(Pt[0], A, T, fuse_ar, hook != nullptr, bskip, L);
            const bool v03_2d = v03_ear && w6b_batch::comb_ar_2d_s50_can_cold<gx::ActiveSpec>(A.shd8, kFfn, T);
            const bool s5b0 = (gx::s5_mask() & 1) && T >= 2 && T <= kMaxT;
            const bool s50_can_cold = cpu_moe_on && !v03_ear &&
                w6b_batch::comb_ar_2d_s50_can_cold<gx::ActiveSpec>(A.shd8, kFfn, T);
            // Only defer fold + hcw_delta_only=1 on TP=1 when T=1 also fuses hcw via launch_moe_t1_s50
            // (35B TP=1: kFfn==512, kEmbd==2048). On Qfn_TP1_Spec (kFfn==1280), T=1 runs hcw_delta_only=0
            // so deferring here splits R += (hot+sh+cold)*2*sc into 2 FP32 rounds and regresses 23%.
            const bool tp1_s50_hcw = (gx::ActiveSpec::kTP == 1) && (gx::ActiveSpec::kFfn == 512) &&
                (gx::ActiveSpec::kEmbd == 2048) &&
                s50_fast::moe_2d_s50_ok<gx::ActiveSpec>((int)A.ex_gt, (int)A.ex_ut, (int)A.ex_dt);
            const bool v04_w2_on = gx::v04::w2::v04_w2_sub_for_t(gx::v04::w2::kW2BitMoeDense, T);
            const bool v04_w2_rtr = v04_w2_on && gx::v04::w2::v04_w2_router_wmma_on(T);
            const int do_hcw_shd = (fuse_ar && bt_hcw_on()) ? 1 : 0;
            const bool v04_p2_shd_ok = v04_w2_on &&
                (fuse_ar || gx::ActiveSpec::kTP == 1) && !hook && !v03_ear &&
                A.shg8.q && A.shu8.q &&
                gx::v04::w2::v04_dm16_supported(A.shg8.dm16, kEmbd) &&
                gx::v04::w2::v04_dm16_supported(A.shu8.dm16, kEmbd) &&
                gx::v04::p2::can_launch_v04_p2_shd_comb_wmma_ar_tail<gx::ActiveSpec>(
                    Pt[0], A.shd8, reinterpret_cast<const gxi::BlockQ8_1*>(S.hbuf), S.sh_h,
                    S.down_part, S.lw, S.nl, S.shg, S.routed,
                    S.block_out, do_hcw_shd ? S.R : nullptr, do_hcw_shd ? S.inject : nullptr,
                    do_hcw_shd, kEmbd, kFfn, T, kArBatchStride);
            const bool can_defer_fold = s5b0 && fuse_ar && !hook && (!v03_ear || v03_2d) &&
                (!cpu_moe_on || tp1_s50_hcw || s50_can_cold || v03_2d || v04_p2_shd_ok) &&
                d1_batch::d1_fused_ar_allowed<gx::ActiveSpec>() && !std::getenv("GX_NOFUSESHEXP") &&
                A.shd8.q && A.shd8.dm && A.shd8.dm16 != 12 && (kFfn & 63) == 0 &&
                A.shg8.q && A.shu8.q && A.shg8.dm16 != 12 && A.shu8.dm16 != 12;
            const bool allow_sh_rtr = !v04_p2_shd_ok && can_defer_fold && A.ex_gb && S.down_part &&
                s50_fast::moe_2d_s50_ok<gx::ActiveSpec>((int)A.ex_gt, (int)A.ex_ut, (int)A.ex_dt);
            bool uniq_done = false;
            int sh_mode = 0;
            if (A.router8.q) {
                if (!v04_w2_rtr && s5b0 && w4j_batch::accept_moe_mode() == 0 &&
                    w6b_batch::launch_router_fused_w6b<gx::ActiveSpec>(
                        Pt[0], T, A, S, mq8, s, allow_sh_rtr, &sh_mode)) {
                    uniq_done = true;
                } else {
                    if (!(v04_w2_rtr && gx::v04::w2::launch_v04_i8mat_wmma(A.router8, mq8, S.mixed, S.rlogits, gx::ActiveSpec::kNExperts, kEmbd, gx::ActiveSpec::kNExperts, T, s)) &&
                        !w6b_batch::launch_gemv_q8_w6b(A.router8, mq8, S.rlogits, gx::ActiveSpec::kNExperts, kEmbd, T, gx::ActiveSpec::kNExperts, s) &&
                        !tq8_b(A.router8, S.mixed, S.rlogits, kExperts, kEmbd, T, kEmbd, kExperts, s))
                        for (int t = 0; t < T; ++t)
                            gxi::gemv_i8soa(A.router8.q, A.router8.dm16, 1, Pt[t].mixed,
                                            Pt[t].router_logits, kExperts, kEmbd, 0, s);
                    if (s5b0) {
                        // §44.39 bit0 + Wave 4J + Wave D1: parallel TB-warp router tail + O(1) dedup.
                        if (!w4j_batch::launch_router_tail_acceptmoe_b<gx::ActiveSpec>(
                                T, A, S, Pt[0].rank, A.ex_res_mask, s) &&
                            !d1_batch::launch_router_tail_uniq_d1<gx::ActiveSpec>(
                                T, A, S, Pt[0].rank, s)) {
                            k_router_tail_uniq_b<<<1, 256, 0, s>>>(T, S.mixed, S.rlogits, S.shg, S.ids, S.rw,
                                                                   S.local_e, S.lw, S.nl,
                                                                   (const uint16_t*)A.sh_inp, Pt[0].rank,
                                                                   S.uniq_li, S.uslot, S.umask, S.ucount, A.ex_map);
                        }
                        uniq_done = true;
                    } else {
                        k_router_tail_b<<<T, 256, 0, s>>>(T, S.mixed, S.rlogits, S.shg, S.ids, S.rw,
                                                          S.local_e, S.lw, S.nl,
                                                          (const uint16_t*)A.sh_inp, Pt[0].rank,
                                                          (gx::s1_mask() & 4) ? 1 : 0, A.ex_map);
                    }
                }
            } else {
                for (int t = 0; t < T; ++t) k_router_fused<<<grd(kExperts, 8), 256, 0, s>>>(Pt[t]);
            }
            // Fold-In 2.3b (`GX_V04_P2_MASK & 8`): overlap shared-expert WMMA on an existing idle
            // stream (<= 4 streams/card, GUARDRAILS §3.16; auto-skipped during graph capture).
            // Uses disjoint S.sh_h + S.attn_o_q8 (Phase-0 scratch dead in Phase 1) + S.sh_out.
            bool sh_ovl_launched = false;
            if (v04_w2_on && !can_defer_fold && !hook && S.attn_o_q8 != nullptr &&
                gx::v04::p2::sh_overlap_can_use(Pt[0].rank, s)) {
                static_assert(gx::ActiveSpec::kQsaOutKLoc >= gx::ActiveSpec::kFfn,
                              "S.attn_o_q8 must hold >= kFfn/32 BlockQ8_1 blocks");
                hipStream_t sh_st = gx::v04::p2::sh_overlap_fork(Pt[0].rank, s);
                if (gx::v04::w2::launch_v04_sh_gu_swiglu_q8_wmma<gx::ActiveSpec>(
                        A.shg8, A.shu8, mq8, S.mixed, S.sh_h, S.attn_o_q8,
                        kFfn, kFfn, T, sh_st) &&
                    gx::v04::w2::launch_v04_i8mat_wmma(
                        A.shd8, S.attn_o_q8, S.sh_h, S.sh_out,
                        kEmbd, kFfn, kEmbd, T, sh_st)) {
                    sh_ovl_launched = true;
                } else {
                    // Cleanly join fork if shared-expert launch declined
                    gx::v04::p2::sh_overlap_join(Pt[0].rank, s);
                }
            }
            bool sh_done_from_routed = false;
            const bool routed_in_dp =
                tp2_routed_moe_b(Pt, T, A, S, s, uniq_done, L, can_defer_fold, mq8, mixed_mirrored,
                                 &cold_consumed, sh_ovl_launched ? nullptr : &sh_done_from_routed,
                                 tok_off);
            bool sh_done = sh_done_from_routed;
            if (sh_ovl_launched) {
                gx::v04::p2::sh_overlap_join(Pt[0].rank, s);
                if (!routed_in_dp) {
                    k_moe_combine_b<<<dim3(grd(kEmbd, 256), T), 256, 0, s>>>(
                        S.block_out, S.routed, S.sh_out, S.shg, T);
                    GXH(hipGetLastError());
                    sh_done = true;
                }
            }
            // v0.5.1 Track R2/R3: 2-launch fused Shared WMMA (`sh_gu_swiglu` + `shd8+down_fold+cold+16-grp P2.2 AR+HCW`).
            // Preserves QFN cold-tier Early AR (`v03_ear`) cleanly via `v04_p2_shd_ok` (`!v03_ear`).
            // Note: `sh_mode == 2` is TP-sharded half-width (`s50_shard_sh_on`) and is excluded via `!v04_p2_shd_ok` on `allow_sh_rtr`.
            if (!sh_done && v04_p2_shd_ok && sh_mode != 2) {
                const gxi::BlockQ8_1* sh_q8_ptr = nullptr;
                bool sh_gu_ok = false;
                if (sh_mode == 3) {
                    sh_q8_ptr = reinterpret_cast<const gxi::BlockQ8_1*>(S.sh_out);
                    sh_gu_ok = true;
                } else if (sh_mode == 1) {
                    w6b_batch::k_quant_q8_b<<<dim3(kFfn >> 5, T), 32, 0, s>>>(
                        S.sh_h, reinterpret_cast<gxi::BlockQ8_1*>(S.hbuf), kFfn, kFfn);
                    sh_q8_ptr = reinterpret_cast<const gxi::BlockQ8_1*>(S.hbuf);
                    sh_gu_ok = true;
                } else if (gx::v04::w2::launch_v04_sh_gu_swiglu_q8_wmma<gx::ActiveSpec>(
                               A.shg8, A.shu8, mq8, S.mixed, S.sh_h,
                               reinterpret_cast<gxi::BlockQ8_1*>(S.hbuf), kFfn, kFfn, T, s)) {
                    sh_q8_ptr = reinterpret_cast<const gxi::BlockQ8_1*>(S.hbuf);
                    sh_gu_ok = true;
                }
                const float* dp_ptr = routed_in_dp ? S.down_part : nullptr;
                if (sh_gu_ok &&
                    gx::v04::p2::can_launch_v04_p2_shd_comb_wmma_ar_tail<gx::ActiveSpec>(
                        Pt[0], A.shd8, sh_q8_ptr, S.sh_h, dp_ptr, S.lw, S.nl, S.shg, S.routed,
                        S.block_out, do_hcw_shd ? S.R : nullptr, do_hcw_shd ? S.inject : nullptr,
                        do_hcw_shd, kEmbd, kFfn, T, kArBatchStride)) {
                    const float* cold_ptr = nullptr;
                    const uint32_t* cold_ep_ptr = nullptr;
                    if (cpu_moe_on && !cold_consumed) {
                        gx::cpumoe::k_cpu_moe_wait_only<<<1, 32, 0, s>>>(Pt[0].cpu_moe, Pt[0].errflag);
                        GXH(hipGetLastError());
                        if (nvme_moe_layer_on(Pt[0], L)) {
                            auto* cr = Pt[0].cpu_moe.ring;
                            gx::nvmemoe::launch_t4_moe((int)A.ex_gt, (int)A.ex_ut, (int)A.ex_dt,
                                                       cr->t4_ring, cr->t4_vram_uc, cr->t4_hbuf, cr->t4_cap,
                                                       Pt[0].cpu_moe.pending_ep, S.mixed, cr->cold_out[0], T, s);
                            GXH(hipGetLastError());
                        }
                        cold_ptr    = Pt[0].cpu_moe.ring->cold_out[0];
                        cold_ep_ptr = Pt[0].cpu_moe.pending_ep;
                    }
                    if (gx::v04::p2::launch_v04_p2_shd_comb_wmma_ar_tail<gx::ActiveSpec>(
                            Pt[0], A.shd8, sh_q8_ptr, S.sh_h, dp_ptr, S.lw, S.nl, S.shg, S.routed,
                            S.block_out, do_hcw_shd ? S.R : nullptr, do_hcw_shd ? S.inject : nullptr,
                            do_hcw_shd, kEmbd, kFfn, T, kArSlotsB, kArBatchStride, s,
                            cold_ptr, cold_ep_ptr)) {
                        sh_done = true;
                        ar1_done = fuse_ar;
                        if (cold_ptr != nullptr) cold_consumed = true;
                        GXH(hipGetLastError());
                    }
                }
            }
            if (!sh_done && v04_w2_on && !routed_in_dp &&
                gx::v04::w2::launch_v04_sh_gu_swiglu_q8_wmma<gx::ActiveSpec>(
                    A.shg8, A.shu8, mq8, S.mixed, S.sh_h, (gxi::BlockQ8_1*)S.hbuf,
                    kFfn, kFfn, T, s)) {
                if (gx::v04::w2::launch_v04_i8mat_wmma(
                        A.shd8, (const gxi::BlockQ8_1*)S.hbuf, S.sh_h, S.sh_out,
                        kEmbd, kFfn, kEmbd, T, s)) {
                    k_moe_combine_b<<<dim3(grd(kEmbd, 256), T), 256, 0, s>>>(
                        S.block_out, S.routed, S.sh_out, S.shg, T);
                    GXH(hipGetLastError());
                    sh_done = true;
                }
            }
            if (!sh_done && s5b0) {
                bool have_h = (sh_mode > 0);
                if (!have_h)
                    have_h = w6b_batch::launch_swiglu_q8_w6b(A.shg8, A.shu8, mq8, S.sh_h,
                                                             kFfn, kEmbd, T, kFfn, s);
                if (!have_h)
                    have_h = tq8_swiglu_bt(A.shg8, A.shu8, S.mixed, S.sh_h, kFfn, kEmbd, T, kEmbd,
                                           kFfn, s);
                if (!have_h &&
                    (w6b_batch::launch_gemv_q8_w6b(A.shg8, mq8, S.sh_h, kFfn, kEmbd, T, kFfn, s) ||
                     tq8_b(A.shg8, S.mixed, S.sh_h, kFfn, kEmbd, T, kEmbd, kFfn, s)) &&
                    (w6b_batch::launch_gemv_q8_w6b(A.shu8, mq8, S.hbuf, kFfn, kEmbd, T, kFfn, s) ||
                     tq8_b(A.shu8, S.mixed, S.hbuf, kFfn, kEmbd, T, kEmbd, kFfn, s))) {
                    k_sh_mul_b<<<dim3(grd(kFfn, 256), T), 256, 0, s>>>(S.sh_h, S.hbuf, T);
                    have_h = true;
                }
                if (have_h) {
                    const gxi::BlockQ8_1* sh_q8_in = (sh_mode >= 2) ? (const gxi::BlockQ8_1*)S.sh_out : nullptr;
                    if (routed_in_dp && v03_2d && fuse_ar && !hook &&
                        gx::v03_moe::run_comb_early_ar_2d_b<gx::ActiveSpec>(Pt[0], A, S, mq8, kFfn, T, L, cpu_moe_on, bt_hcw_on(), s)) {
                        sh_done = ar1_done = cold_consumed = true;
                    } else if (routed_in_dp && s50_can_cold && fuse_ar && !hook) {
                        gx::cpumoe::k_cpu_moe_wait_only<<<1, 32, 0, s>>>(Pt[0].cpu_moe, Pt[0].errflag);
                        GXH(hipGetLastError());
                        if (nvme_moe_layer_on(Pt[0], L)) {
                            auto* cr = Pt[0].cpu_moe.ring;
                            gx::nvmemoe::launch_t4_moe((int)A.ex_gt, (int)A.ex_ut, (int)A.ex_dt,
                                                       cr->t4_ring, cr->t4_vram_uc, cr->t4_hbuf, cr->t4_cap,
                                                       Pt[0].cpu_moe.pending_ep, S.mixed, cr->cold_out[0], T, s);
                            GXH(hipGetLastError());
                        }
                        if (w6b_batch::launch_comb_ar_2d_w6b<gx::ActiveSpec>(
                                Pt[0], A.shd8, S.sh_h, S, kFfn, T, kFfn, s, sh_q8_in, true,
                                Pt[0].cpu_moe.ring->cold_out[0], Pt[0].cpu_moe.pending_ep)) {
                            sh_done = true;
                            ar1_done = true;
                            cold_consumed = true;
                        }
                    } else if (routed_in_dp && (!cpu_moe_on || tp1_s50_hcw) && !v03_ear &&
                        w6b_batch::launch_comb_ar_2d_w6b<gx::ActiveSpec>(
                            Pt[0], A.shd8, S.sh_h, S, kFfn, T, kFfn, s, sh_q8_in, true)) {
                        sh_done = true;
                        ar1_done = true;
                    } else if (!routed_in_dp && fuse_ar && !hook && !cpu_moe_on && !v03_ear &&
                        d1_batch::launch_comb_ar_b<gx::ActiveSpec>(Pt[0], A.shd8, S.sh_h, S, kFfn,
                                                                   T, kFfn, s)) {
                        sh_done = true;
                        ar1_done = true;
                    }
                }
                if (routed_in_dp && !sh_done) {
                    switch (T) {
                        case 2: w6b_batch::k_moe_down_fold_w6b<gx::ActiveSpec, 2><<<grd(kEmbd, 256), 256, 0, s>>>(S.down_part, S.lw, S.nl, S.routed); break;
                        case 3: w6b_batch::k_moe_down_fold_w6b<gx::ActiveSpec, 3><<<grd(kEmbd, 256), 256, 0, s>>>(S.down_part, S.lw, S.nl, S.routed); break;
                        case 4: w6b_batch::k_moe_down_fold_w6b<gx::ActiveSpec, 4><<<grd(kEmbd, 256), 256, 0, s>>>(S.down_part, S.lw, S.nl, S.routed); break;
                        case 5: w6b_batch::k_moe_down_fold_w6b<gx::ActiveSpec, 5><<<grd(kEmbd, 256), 256, 0, s>>>(S.down_part, S.lw, S.nl, S.routed); break;
                        case 6: w6b_batch::k_moe_down_fold_w6b<gx::ActiveSpec, 6><<<grd(kEmbd, 256), 256, 0, s>>>(S.down_part, S.lw, S.nl, S.routed); break;
                        case 7: w6b_batch::k_moe_down_fold_w6b<gx::ActiveSpec, 7><<<grd(kEmbd, 256), 256, 0, s>>>(S.down_part, S.lw, S.nl, S.routed); break;
                        case 8: w6b_batch::k_moe_down_fold_w6b<gx::ActiveSpec, 8><<<grd(kEmbd, 256), 256, 0, s>>>(S.down_part, S.lw, S.nl, S.routed); break;
                        case 9: if constexpr (kMaxT >= 9) { w6b_batch::k_moe_down_fold_w6b<gx::ActiveSpec, 9><<<grd(kEmbd, 256), 256, 0, s>>>(S.down_part, S.lw, S.nl, S.routed); } break;
                        case 10: if constexpr (kMaxT >= 10) { w6b_batch::k_moe_down_fold_w6b<gx::ActiveSpec, 10><<<grd(kEmbd, 256), 256, 0, s>>>(S.down_part, S.lw, S.nl, S.routed); } break;
                        case 11: if constexpr (kMaxT >= 11) { w6b_batch::k_moe_down_fold_w6b<gx::ActiveSpec, 11><<<grd(kEmbd, 256), 256, 0, s>>>(S.down_part, S.lw, S.nl, S.routed); } break;
                        case 12: if constexpr (kMaxT >= 12) { w6b_batch::k_moe_down_fold_w6b<gx::ActiveSpec, 12><<<grd(kEmbd, 256), 256, 0, s>>>(S.down_part, S.lw, S.nl, S.routed); } break;
                        case 13: if constexpr (kMaxT >= 13) { w6b_batch::k_moe_down_fold_w6b<gx::ActiveSpec, 13><<<grd(kEmbd, 256), 256, 0, s>>>(S.down_part, S.lw, S.nl, S.routed); } break;
                        case 14: if constexpr (kMaxT >= 14) { w6b_batch::k_moe_down_fold_w6b<gx::ActiveSpec, 14><<<grd(kEmbd, 256), 256, 0, s>>>(S.down_part, S.lw, S.nl, S.routed); } break;
                        case 15: if constexpr (kMaxT >= 15) { w6b_batch::k_moe_down_fold_w6b<gx::ActiveSpec, 15><<<grd(kEmbd, 256), 256, 0, s>>>(S.down_part, S.lw, S.nl, S.routed); } break;
                        case 16: if constexpr (kMaxT >= 16) { w6b_batch::k_moe_down_fold_w6b<gx::ActiveSpec, 16><<<grd(kEmbd, 256), 256, 0, s>>>(S.down_part, S.lw, S.nl, S.routed); } break;
                    }
                }
                if (have_h && !sh_done) {
                    if (tq8_comb_bt(A.shd8, S.sh_h, S.block_out, S.routed, S.shg, kEmbd,
                                    kFfn, T, kFfn, kEmbd, s)) {
                        sh_done = true;
                    } else if (tq8_b(A.shd8, S.sh_h, S.sh_out, kEmbd, kFfn, T, kFfn, kEmbd, s)) {
                        k_moe_combine_b<<<dim3(grd(kEmbd, 256), T), 256, 0, s>>>(
                            S.block_out, S.routed, S.sh_out, S.shg, T);
                        sh_done = true;
                    }
                }
            }
            if (!sh_done) {
                if (tq8_swiglu_bt(A.shg8, A.shu8, S.mixed, S.sh_h, kFfn, kEmbd, T, kEmbd, kFfn, s)) {
                    if (!tq8_comb_bt(A.shd8, S.sh_h, S.block_out, S.routed, S.shg, kEmbd, kFfn, T,
                                     kFfn, kEmbd, s)) {
                        for (int t = 0; t < T; ++t) {
                            if (!tq8(A.shd8, Pt[t].sh_h, Pt[t].sh_out, kEmbd, kFfn, s, "sh_down"))
                                tq(A.t_shd, A.sh_down, Pt[t].sh_h, Pt[t].sh_out, kEmbd, kFfn, s,
                                   "sh_down");
                            k_moe_combine<<<grd(kEmbd, 256), 256, 0, s>>>(Pt[t]);
                        }
                    }
                } else
                    for (int t = 0; t < T; ++t) {
                        if (!tq8_swiglu(A.shg8, A.shu8, Pt[t].mixed, Pt[t].sh_h, kFfn, kEmbd, s)) {
                            if (!tq8(A.shg8, Pt[t].mixed, Pt[t].sh_h, kFfn, kEmbd, s, "sh_gate"))
                                tq(A.t_shg, A.sh_gate, Pt[t].mixed, Pt[t].sh_h, kFfn, kEmbd, s,
                                   "sh_gate");
                            if (!tq8(A.shu8, Pt[t].mixed, Pt[t].hbuf, kFfn, kEmbd, s, "sh_up"))
                                tq(A.t_shu, A.sh_up, Pt[t].mixed, Pt[t].hbuf, kFfn, kEmbd, s, "sh_up");
                            k_sh_mul<<<grd(kFfn, 256), 256, 0, s>>>(Pt[t]);
                        }
                        if (!tq8_comb(A.shd8, Pt[t].sh_h, Pt[t].block_out, Pt[t].routed,
                                      Pt[t].sh_gate, kEmbd, kFfn, s)) {
                            if (!tq8(A.shd8, Pt[t].sh_h, Pt[t].sh_out, kEmbd, kFfn, s, "sh_down"))
                                tq(A.t_shd, A.sh_down, Pt[t].sh_h, Pt[t].sh_out, kEmbd, kFfn, s,
                                   "sh_down");
                            k_moe_combine<<<grd(kEmbd, 256), 256, 0, s>>>(Pt[t]);
                        }
                    }
            }
        }
        // §45.2: fold the 7800X3D cold partials into routed/block_out, then let the caller hand
        // the finished block_out to tp2_ar_b.
        if (!cold_consumed && !ar1_done && allow_v03_ear &&
            gx::v03_moe::early_ar_eligible_b<gx::ActiveSpec>(Pt[0], A, T, fuse_ar, hook != nullptr, bskip, L)) {
            ar1_done = gx::v03_moe::run_early_ar_and_lookahead_b<gx::ActiveSpec>(Pt[0], A, S, mq8, T, L, cpu_moe_on, bt_hcw_on(), s);
            cold_consumed = true;
        }
        if (cpu_moe_on && !cold_consumed) {
            if (gx::v03_moe::moe_look_enabled()) gx::v03_moe::launch_lookahead_horizon<gx::ActiveSpec>(Pt[0], S.mixed, mq8, T, L, s);
            if (nvme_moe_layer_on(Pt[0], L)) {
                gx::cpumoe::k_cpu_moe_wait_only<<<1, 32, 0, s>>>(Pt[0].cpu_moe, Pt[0].errflag);
                GXH(hipGetLastError());  // CKLAUNCH
                auto* cr = Pt[0].cpu_moe.ring;
                gx::nvmemoe::launch_t4_moe((int)A.ex_gt, (int)A.ex_ut, (int)A.ex_dt,
                                           cr->t4_ring, cr->t4_vram_uc, cr->t4_hbuf, cr->t4_cap,
                                           Pt[0].cpu_moe.pending_ep, S.mixed, cr->cold_out[0], T, s);
                GXH(hipGetLastError());  // CKLAUNCH
            }
            if constexpr (gx::ActiveSpec::kTP == 1) {
                if (ar1_done) {
                    gx::cpumoe::k_cpu_moe_wait_add_b<<<1, 256, 0, s>>>(
                        Pt[0].cpu_moe, T, S.routed, S.block_out, Pt[0].errflag, S.R, S.inject, 1);
                    GXH(hipGetLastError());  // CKLAUNCH
                } else {
                    gx::cpumoe::k_cpu_moe_wait_add_b<<<1, 256, 0, s>>>(
                        Pt[0].cpu_moe, T, S.routed, S.block_out, Pt[0].errflag);
                    GXH(hipGetLastError());  // CKLAUNCH
                }
            } else {
                gx::cpumoe::k_cpu_moe_wait_add_b<<<1, 256, 0, s>>>(Pt[0].cpu_moe, T, S.routed,
                                                                   S.block_out, Pt[0].errflag);
                GXH(hipGetLastError());  // CKLAUNCH
            }
        }
        if (hook) for (int t = 0; t < T; ++t) hook->after_moe(Pt[t], L);
        return ar1_done;
    }
    if (!(bskip & 1) && !bt_hcw_on()) tp2_hc_write_b(T, S, s);
    return false;
    }  // else (!kNemoChonk95B)
}

// ---------------------------------------------------------------- batched cross-card all-reduce
// §44.19: race-free batched all-reduce, 16 monotonic slots.
// §44.30 bit 0: hcw != 0 folds the k_hc_write that follows the reduction into this kernel
// (one launch per half-layer instead of two).
__global__ void k_ar_b(Args P, const float* mine, float* out, int T, int hcw = 0,
                       float* R_t = nullptr, const float* inj_t = nullptr) {
    GX_KACQ();
    const int bid = (int)blockIdx.x;
    if constexpr (gx::ActiveSpec::kTP == 1) {
        const int nb = (int)gridDim.x;
        const int nq = (T * kEmbd) >> 2;
        const int chunk = (nq + nb - 1) / nb;
        const int u0 = bid * chunk;
        const int u1 = (u0 + chunk < nq) ? (u0 + chunk) : nq;
        __shared__ float sh_sc[kArMaxT][kHc];
        if (hcw) {
            for (int ti = (int)threadIdx.x; ti < T * kHc; ti += (int)blockDim.x) {
                sh_sc[ti >> 2][ti & 3] = sigm_f(inj_t[ti] * 0.25f);
            }
        }
        __syncthreads();
        const int q_per_tok = kEmbd >> 2;
        for (int u = u0 + (int)threadIdx.x; u < u1; u += (int)blockDim.x) {
            const float4 r = *(const float4*)(mine + (u << 2));
            if (out != mine) *(float4*)(out + (u << 2)) = r;
            if (hcw) {
                const int t = u / q_per_tok;
                const int d = (u - t * q_per_tok) << 2;
                const float r2x = r.x * 2.0f, r2y = r.y * 2.0f, r2z = r.z * 2.0f, r2w = r.w * 2.0f;
#pragma unroll
                for (int c = 0; c < kHc; ++c) {
                    const float sc = sh_sc[t][c];
                    float4* rp = (float4*)(R_t + (size_t)t * kD + (size_t)c * kEmbd + d);
                    float4 rv = *rp;
                    rv.x += r2x * sc; rv.y += r2y * sc; rv.z += r2z * sc; rv.w += r2w * sc;
                    *rp = rv;
                }
            }
        }
        return;
    }
    const int nb = (int)gridDim.x;
    if (bid >= kArMaxBlocks) return;
    const unsigned cur = P.bar_seq[bid];
    const int slot = (int)(cur & (unsigned)(kArSlotsB - 1));
    const unsigned seq = cur + 1u;
    const int fidx = slot * kArFlagPerSlot + bid * kArFlagLine;
    const int nq = (T * kEmbd) >> 2;
    const int chunk = (nq + nb - 1) / nb;
    const int u0 = bid * chunk;
    const int u1 = (u0 + chunk < nq) ? (u0 + chunk) : nq;

    __shared__ float sh_sc[kArMaxT][kHc];
    if (hcw) {
        for (int ti = (int)threadIdx.x; ti < T * kHc; ti += (int)blockDim.x) {
            sh_sc[ti >> 2][ti & 3] = sigm_f(inj_t[ti] * 0.25f);
        }
    }
    float4* sb4 = (float4*)(P.binbox_self + (size_t)slot * kArBatchStride);
    for (int u = u0 + (int)threadIdx.x; u < u1; u += (int)blockDim.x)
        sb4[u] = *(const float4*)(mine + (u << 2));
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence_system();
        __hip_atomic_store((unsigned*)&P.bflag_self[fidx], seq, __ATOMIC_RELEASE,
                           __HIP_MEMORY_SCOPE_SYSTEM);
        __threadfence_system();
        const long long t0 = wall_clock64();
        int timed_out = 0;
        // Wave 2A (§46.3): relaxed spin + s_sleep(1) + single post-wait acquire (GUARDRAILS §1.4)
        while (__hip_atomic_load((unsigned*)&P.bflag_peer[fidx], __ATOMIC_RELAXED,
                                 __HIP_MEMORY_SCOPE_SYSTEM) < seq) {
            __builtin_amdgcn_s_sleep(1);
            if (spin_expired(t0, kSpinLimit)) { *P.errflag = 1; timed_out = 1; break; }
        }
        if (!timed_out) {
            (void)__hip_atomic_load((unsigned*)&P.bflag_peer[fidx], __ATOMIC_ACQUIRE,
                                    __HIP_MEMORY_SCOPE_SYSTEM);
            __threadfence_system();
        }
    }
    __syncthreads();
    // 44.40: after a spin timeout never fold stale peer data into R (0-ULP, zero perf change).
    if (*P.errflag) return;
    const float4* pb4 = (const float4*)(P.binbox_peer + (size_t)slot * kArBatchStride);
    const int q_per_tok = kEmbd >> 2;   // 640
    for (int u = u0 + (int)threadIdx.x; u < u1; u += (int)blockDim.x) {
        const float4 v = pb4[u];
        const float4 m = *(const float4*)(mine + (u << 2));
        float4 r;
        r.x = m.x + v.x;
        r.y = m.y + v.y;
        r.z = m.z + v.z;
        r.w = m.w + v.w;
        *(float4*)(out + (u << 2)) = r;
        if (hcw) {
            const int t = u / q_per_tok;
            const int d = (u - t * q_per_tok) << 2;
            const float r2x = r.x * 2.0f;
            const float r2y = r.y * 2.0f;
            const float r2z = r.z * 2.0f;
            const float r2w = r.w * 2.0f;
#pragma unroll
            for (int c = 0; c < kHc; ++c) {
                const float sc = sh_sc[t][c];
                float4* rp = (float4*)(R_t + (size_t)t * kD + (size_t)c * kEmbd + d);
                float4 rv = *rp;
                rv.x += r2x * sc;
                rv.y += r2y * sc;
                rv.z += r2z * sc;
                rv.w += r2w * sc;
                *rp = rv;
            }
        }
    }
    __syncthreads();
    if (threadIdx.x == 0) P.bar_seq[bid] = seq;
}

static inline void tp2_ar_b(Args& P, int T, hipStream_t s, BatchSpace* S_hcw) {
    if (bt_skip_mask() & 16) return;
    // v0.6.0-rc2 Issue #3: slim BatchSpace families (NemoChonk, Glimmer-1.5, Hy4.1) have
    // S_hcw->inject == nullptr and handle residual post-write outside k_ar_b.
    const bool do_hcw =
        (S_hcw != nullptr && S_hcw->inject != nullptr && S_hcw->R != nullptr && bt_hcw_on());
    if constexpr (gx::ActiveSpec::kTP == 1) {
        if (!do_hcw) return;
    }
    const int nb = ar_launch_blk(true);
    const int nthr = ar_launch_thr(true);
    if (do_hcw)
        k_ar_b<<<nb, nthr, 0, s>>>(P, P.block_out, P.block_out, T, 1, S_hcw->R, S_hcw->inject);
    else
        k_ar_b<<<nb, nthr, 0, s>>>(P, P.block_out, P.block_out, T);
}

// ---------------------------------------------------------------- §44.28 single-walk batched head
// Fuses k_hc_gated_full + k_hc_mixed_full + k_q8k_roundtrip for all T tokens in ONE launch:
// grid = (kEmbd / 256, T), 256 threads.  Bit-identical to the 3-kernel T=1 sequence.
__global__ void k_hc_mix_q8k_b(const float* __restrict__ xn_t, const float* __restrict__ gate_t,
                               float* __restrict__ mixed_t) {
    GX_KACQ();
    const int blk = (int)blockIdx.x;
    const int t = (int)blockIdx.y;
    const int tid = (int)threadIdx.x;
    const int d = blk * 256 + tid;
    const float* xnt = xn_t + (size_t)t * kD;
    const float* gtt = gate_t + (size_t)t * kD;
    const float g0 = xnt[d] * sigm_f(gtt[d]);
    const float g1 = xnt[kEmbd + d] * sigm_f(gtt[kEmbd + d]);
    const float g2 = xnt[2 * kEmbd + d] * sigm_f(gtt[2 * kEmbd + d]);
    const float g3 = xnt[3 * kEmbd + d] * sigm_f(gtt[3 * kEmbd + d]);
    const float v = 0.25f * (g0 + g1 + g2 + g3);
    float a = fabsf(v), m = v;
    for (int off = 16; off > 0; off >>= 1) {
        const float oa = __shfl_down(a, off), om = __shfl_down(m, off);
        if (oa > a) { a = oa; m = om; }
    }
    __shared__ float sh_a[8], sh_m[8];
    if ((tid & 31) == 0) { sh_a[tid >> 5] = a; sh_m[tid >> 5] = m; }
    __syncthreads();
    __shared__ float isc_s;
    if (tid == 0) {
        float ba = 0.0f, bm = 0.0f;
        for (int g = 0; g < 8; ++g)
            if (sh_a[g] > ba) { ba = sh_a[g]; bm = sh_m[g]; }
        isc_s = (bm != 0.0f) ? (-128.0f / bm) : 0.0f;
    }
    __syncthreads();
    const float isc = isc_s;
    float q = rintf(isc * v);
    q = fminf(fmaxf(q, -128.0f), 127.0f);
    mixed_t[(size_t)t * kEmbd + d] = (isc != 0.0f) ? (q / isc) : 0.0f;
}

// Single-decode K-quant lane unpacker (mirrors gxf::kq_lane bit-for-bit, decoding 8 weights ONCE).
template <uint32_t TY>
GXK void kq_decode_lane(const uint8_t* __restrict__ b, int lane, float wv[8]);

template <>
GXK void kq_decode_lane<gx::kT_Q5_K>(const uint8_t* __restrict__ b, int lane, float wv[8]) {
    const float d = gxf::h2f_ld(gxf::u16_at(b));
    const float dmin = gxf::h2f_ld(gxf::u16_at(b + 2));
    const uint8_t* scales12 = b + 4;
    const uint8_t* qh = b + 16;
    const uint8_t* ql = b + 48;
    const uint8_t qhl = qh[lane];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int j64 = i >> 1;
        const int sub = i & 1;
        uint8_t sc, m;
        gx::get_scale_min_k4(j64 * 2 + sub, scales12, &sc, &m);
        const float d1 = d * (float)sc;
        const float m1 = dmin * (float)m;
        const uint8_t u = (uint8_t)(sub ? (2u << (2 * j64)) : (1u << (2 * j64)));
        const int hi = (qhl & u) ? 16 : 0;
        const uint8_t qlb = ql[j64 * 32 + lane];
        const int qq = (sub ? (int)(qlb >> 4) : (int)(qlb & 0x0F)) + hi;
        wv[i] = d1 * (float)qq - m1;
    }
}

template <>
GXK void kq_decode_lane<gx::kT_Q6_K>(const uint8_t* __restrict__ b, int lane, float wv[8]) {
    const uint8_t* ql = b;
    const uint8_t* qh = b + 128;
    const int8_t* sc = (const int8_t*)(b + 192);
    const float d = gxf::h2f_ld(gxf::u16_at_nt<true>(b + 208));
    const int l = lane;
    const int is = lane >> 4;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int n = i >> 2;
        const int quarter = i & 3;
        const uint8_t qlb = gx::gx_ld_nt_u8<true>(&ql[n * 64 + l + ((quarter & 1) ? 32 : 0)]);
        const int q5 = (quarter < 2) ? (int)(qlb & 0x0F) : (int)(qlb >> 4);
        const int hi = (int)((gx::gx_ld_nt_u8<true>(&qh[n * 32 + l]) >> (2 * quarter)) & 3);
        const int qv = (q5 | (hi << 4)) - 32;
        const float dsc = d * (float)gx::gx_ld_nt_i8<true>(&sc[n * 8 + is + 2 * quarter]);
        wv[i] = dsc * (float)qv;
    }
}

template <>
GXK void kq_decode_lane<gx::kT_Q4_K>(const uint8_t* __restrict__ b, int lane, float wv[8]) {
    const float d = gxf::h2f_ld(gxf::u16_at(b));
    const float dmin = gxf::h2f_ld(gxf::u16_at(b + 2));
    const uint8_t* scales12 = b + 4;
    const uint8_t* q = b + 16;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int j64 = i >> 1;
        const int sub = i & 1;
        uint8_t sc, m;
        gx::get_scale_min_k4(j64 * 2 + sub, scales12, &sc, &m);
        const float d1 = d * (float)sc;
        const float m1 = dmin * (float)m;
        const uint8_t qb = q[j64 * 32 + lane];
        const int qq = sub ? (int)(qb >> 4) : (int)(qb & 0x0F);
        wv[i] = d1 * (float)qq - m1;
    }
}

template <>
GXK void kq_decode_lane<gx::kT_Q3_K>(const uint8_t* __restrict__ b, int lane, float wv[8]) {
    const uint8_t* hm = b;
    const uint8_t* q = b + 32;
    const float d_all = gxf::h2f_ld(gxf::u16_at(b + 108));
    int8_t sc[16];
    gx::q3k_scales(b + 96, sc);
    const int l = lane & 15;
    const int half = lane >> 4;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int n = i >> 2;
        const int jj = i & 3;
        const int is = n * 8 + 2 * jj + half;
        const float dl = d_all * (float)((int)sc[is] - 32);
        const int qq = (int)((q[n * 32 + half * 16 + l] >> (2 * jj)) & 3);
        const int hi = (hm[half * 16 + l] & (1u << (4 * n + jj))) ? 0 : 4;
        wv[i] = dl * (float)(qq - hi);
    }
}

template <>
GXK void kq_decode_lane<gx::kT_IQ4_XS>(const uint8_t* __restrict__ b, int lane, float wv[8]) {
    const float d = gxf::h2f_ld(gxf::u16_at(b));
    const uint32_t scales_h = gxf::u16_at(b + 2);
    const uint32_t sl4 = ((const uint32_t*)(b + 4))[0];
    const uint8_t* qs = b + 8;
    const int eo = lane;
    const int hi_half = (eo < 16) ? 0 : 4;
    const uint8_t* qp = qs + (eo & 15);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const uint32_t sb = (sl4 >> (8 * (i >> 1))) & 0xFFu;
        const int ls = (int)((sb >> (4 * (i & 1))) & 0xFu) |
                       (int)(((scales_h >> (2 * i)) & 3u) << 4);
        const float dl = d * (float)(ls - 32);
        const int idx = (int)((qp[i * 16] >> hi_half) & 0x0Fu);
        wv[i] = dl * (float)gxf::iq4nl_fast(idx);
    }
}

// Single-walk batched lm_head GEMV: walks 437-521 MB output.weight ONCE across all TB tokens,
// staging one 256-value super-block window per token in LDS (<= 8 KB).  0-ULP bit-exact to gxf::gemv_fast.
template <uint32_t TY, int TB>
__global__ void k_head_fast_b(const uint8_t* __restrict__ W, const float* __restrict__ mixed_t,
                              float* __restrict__ logits_t, int64_t M, int64_t K) {
    GX_KACQ();
    constexpr int BB = gx::QT<TY>::kBB;
    extern __shared__ float xs[];   // TB * 256 floats
    const int tid = (int)threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    const int64_t row = (int64_t)blockIdx.x * 8 + wid;
    const bool valid = (row < M);
    const int64_t nb = K >> 8;
    const uint8_t* wrow = W + row * (nb * (int64_t)BB);
    float acc[TB];
#pragma unroll
    for (int t = 0; t < TB; ++t) acc[t] = 0.0f;
    for (int64_t b = 0; b < nb; ++b) {
        __syncthreads();
        const int64_t boff = b << 8;
#pragma unroll
        for (int t = 0; t < TB; ++t)
            xs[t * 256 + tid] = mixed_t[(int64_t)t * K + boff + tid];
        __syncthreads();
        if (valid) {
            float wv[8];
            kq_decode_lane<TY>(wrow + b * BB, lane, wv);
#pragma unroll
            for (int t = 0; t < TB; ++t) {
                const float* xl = xs + t * 256 + lane;
                float a = acc[t];
#pragma unroll
                for (int i = 0; i < 8; ++i) a += wv[i] * xl[32 * i];
                acc[t] = a;
            }
        }
    }
    if (valid) {
#pragma unroll
        for (int t = 0; t < TB; ++t) {
            const float v = gxf::warp_reduce_sum(acc[t]);
            if (lane == 0) logits_t[(int64_t)t * M + row] = v;
        }
    }
}

template <int TB>
static inline bool tp2_head_tb(const Args& P0, hipStream_t s) {
    k_hc_rms_b<<<dim3(kHc, TB), 256, 0, s>>>(P0.R, (const float*)P0.o_hc_norm, P0.xn, P0.rs);
    k_hc_down_bf16_b<TB><<<kLR / 2, 256, 0, s>>>(P0.xn, (const uint16_t*)P0.o_hc_down, P0.lo);
    k_hc_up_bf16_b<TB><<<grd(kD, 8), 256, (size_t)TB * kLR * sizeof(float), s>>>(
        P0.lo, (const uint16_t*)P0.o_hc_up, P0.gate);
    k_hc_mix_q8k_b<<<dim3(kEmbd / 256, TB), 256, 0, s>>>(P0.xn, P0.gate, P0.mixed);
    const int blocks = grd(kHeadRowsLoc, 8);
    const size_t smem = (size_t)TB * 256u * sizeof(float);
    const uint8_t* W = (const uint8_t*)P0.head_rows;
    if (P0.head_type == gx::kT_Q6_K && P0.gate != nullptr &&
        gx::v04::p2::launch_v04_p2_q6k_dpp_head(
            P0.head_type, W, P0.mixed, (gxi::BlockQ8_1*)P0.gate, P0.logits_loc,
            kHeadRowsLoc, kEmbd, TB, s)) {
        GXH(hipGetLastError());
        return true;
    }
    if (P0.gate != nullptr &&
        gx::v04::w1::launch_v04_head_wmma_spec<gx::ActiveSpec>(
            P0.head_type, W, P0.mixed, (gxi::BlockQ8_1*)P0.gate, P0.logits_loc, TB, s)) {
        GXH(hipGetLastError());
        return true;
    }
    switch (P0.head_type) {
        case gx::kT_Q5_K:
            k_head_fast_b<gx::kT_Q5_K, TB><<<blocks, 256, smem, s>>>(
                W, P0.mixed, P0.logits_loc, kHeadRowsLoc, kEmbd);
            break;
        case gx::kT_Q6_K:
            if (!s50_fast::launch_head_q6k_q8_s50<gx::ActiveSpec, TB>(
                    W, P0.mixed, (gxi::BlockQ8_1*)P0.gate, P0.logits_loc, kHeadRowsLoc, s)) {
                k_head_fast_b<gx::kT_Q6_K, TB><<<blocks, 256, smem, s>>>(
                    W, P0.mixed, P0.logits_loc, kHeadRowsLoc, kEmbd);
            }
            break;
        case gx::kT_Q4_K:
            k_head_fast_b<gx::kT_Q4_K, TB><<<blocks, 256, smem, s>>>(
                W, P0.mixed, P0.logits_loc, kHeadRowsLoc, kEmbd);
            break;
        case gx::kT_Q3_K:
            k_head_fast_b<gx::kT_Q3_K, TB><<<blocks, 256, smem, s>>>(
                W, P0.mixed, P0.logits_loc, kHeadRowsLoc, kEmbd);
            break;
        case gx::kT_IQ4_XS:
            k_head_fast_b<gx::kT_IQ4_XS, TB><<<blocks, 256, smem, s>>>(
                W, P0.mixed, P0.logits_loc, kHeadRowsLoc, kEmbd);
            break;
        case gx::kT_Q8_0:
            if (s50_fast::launch_head_q8_f32_s50<gx::ActiveSpec, TB>(
                    W, P0.mixed, P0.logits_loc, kHeadRowsLoc, s)) {
                break;
            }
            if (w7a_df2_nt::df2_nt_on()) {
                w7a_df2_nt::k_head_q8_nt_b<TB><<<grd(kHeadRowsLoc, 4), 128, 0, s>>>(
                    W, P0.mixed, nullptr, P0.logits_loc, kHeadRowsLoc, kEmbd);
            } else {
                for (int t = 0; t < TB; ++t)
                    tq(P0.head_type, P0.head_rows, P0.mixed + (size_t)t * kEmbd,
                       P0.logits_loc + (size_t)t * kHeadRowsLoc, kHeadRowsLoc, kEmbd, s, "head");
            }
            break;
        default:
            for (int t = 0; t < TB; ++t)
                tq(P0.head_type, P0.head_rows, P0.mixed + (size_t)t * kEmbd,
                   P0.logits_loc + (size_t)t * kHeadRowsLoc, kHeadRowsLoc, kEmbd, s, "head");
            break;
    }
    GXH(hipGetLastError());
    return true;
}

template <typename Spec = gx::ActiveSpec>
static inline void tp2_head_b(Args* Pt, int T, hipStream_t s) {
    if constexpr (Spec::kFamily == gx::ModelFamily::kNemoChonk95B) {
        if (bt_skip_mask() & 8) return;
        gx::nemochonk::nc_head_collapse(Pt[0].rank, Pt[0].R, Pt[0].mixed, T, s);
        const auto& NC = gx::nemochonk::nc_ctx(Pt[0].rank).h_dev;
        const int rows_loc = (NC.head_row_cnt > 0) ? NC.head_row_cnt : (int)kHeadRowsLoc;
        gxi::BlockQ8_1* q8s = reinterpret_cast<gxi::BlockQ8_1*>(NC.x_q8_buf ? NC.x_q8_buf : Pt[0].x_q8);
        const bool head_ok =
            (Pt[0].head_type == gx::kT_BF16)
                ? gx::nemochonk::launch_nc_bf16_gemm(Pt[0].head_rows, Pt[0].mixed, Pt[0].logits_loc,
                                                     rows_loc, kEmbd, T, 0, s)
                : gx::v04::w1::launch_v04_head_wmma(
                      Pt[0].head_type, Pt[0].head_rows, Pt[0].mixed, q8s, Pt[0].logits_loc,
                      rows_loc, kEmbd, T, s);
        if (!head_ok) {
            for (int t = 0; t < T; ++t) {
                tq(Pt[0].head_type, Pt[0].head_rows, Pt[0].mixed + (size_t)t * kEmbd,
                   Pt[0].logits_loc + (size_t)t * rows_loc, rows_loc, kEmbd, s, "head");
            }
        }
        GXH(hipGetLastError());
        return;
    } else if constexpr (Spec::kFamily == gx::ModelFamily::kDeepSeekV41Flash) {
        if (bt_skip_mask() & 8) return;
        const auto& D = gx::dsv41::g_dsv41_host[Pt[0].rank & 1];
        if (D.hc_coeffs && D.output_norm) {
            gx::hc4::k_hc4_read_mix_rms<gx::hc4::Hc4Mode::kSinglePassMHC, kEmbd><<<T, 256, 0, s>>>(
                Pt[0].R, D.hc_coeffs, D.output_norm, gx::dsv41::kDsv41RmsEps, T, Pt[0].mixed);
        }
        for (int t = 0; t < T; ++t) {
            tq(Pt[t].head_type, Pt[t].head_rows, Pt[t].mixed, Pt[t].logits_loc, (int)kHeadRowsLoc, kEmbd, s, "head");
        }
        GXH(hipGetLastError());
        return;
    } else {
    if (bt_skip_mask() & 8) return;
    if (!bt_seq_mode() && (bt_new_mask() & 16) && T > kMaxT && !fast_off("head") &&
        !tq_tag_hit(1, "head")) {
        int off = 0;
        while (off < T) {
            const int rem = T - off;
            const int c = (rem == kMaxT + 1) ? 9 : (rem > kMaxT ? kMaxT : rem);
            tp2_head_b(Pt + off, c, s);
            off += c;
        }
        return;
    }
    if (!bt_seq_mode() && (bt_new_mask() & 16) && T >= 2 && T <= kMaxT && !fast_off("head") &&
        !tq_tag_hit(1, "head")) {
        if (T > 8) {
            if constexpr (kEmbd == 2048) {
                const bool v04_p2_q6k_gt8 =
                    (Pt[0].head_type == gx::kT_Q6_K && gx::v04::p2::v04_p2_q6k_dpp_enabled() &&
                     Pt[0].gate != nullptr);
                const bool v04_hd_gt8 =
                    (gx::v04::w1::v04_w1_enabled() &&
                     gx::v04::w1::v04_head_type_supported(Pt[0].head_type) &&
                     Pt[0].gate != nullptr);
                const bool s50_q6k_gt8 =
                    (Pt[0].head_type == gx::kT_Q6_K && (s50_fast::s50_mask<gx::ActiveSpec>() & 8) &&
                     s50_fast::s50_q8head_on<gx::ActiveSpec>() && Pt[0].gate != nullptr);
                const bool s50_q8_gt8 =
                    (Pt[0].head_type == gx::kT_Q8_0 && (s50_fast::s50_mask<gx::ActiveSpec>() & 8) &&
                     s50_fast::s50_head_on());
                if (v04_p2_q6k_gt8 || v04_hd_gt8 || s50_q6k_gt8 || s50_q8_gt8) {
                    auto run_ohc = [&](const Args& Pa, int nb) {
                        k_hc_rms_b<<<dim3(kHc, nb), 256, 0, s>>>(Pa.R, (const float*)Pa.o_hc_norm, Pa.xn, Pa.rs);
                        auto ohc_body = [&](auto tag) {
                            constexpr int N = decltype(tag)::value;
                            k_hc_down_bf16_b<N><<<kLR / 2, 256, 0, s>>>(Pa.xn, (const uint16_t*)Pa.o_hc_down, Pa.lo);
                            k_hc_up_bf16_b<N><<<grd(kD, 8), 256, (size_t)N * kLR * sizeof(float), s>>>(
                                Pa.lo, (const uint16_t*)Pa.o_hc_up, Pa.gate);
                        };
                        switch (nb) {
                            case 1: ohc_body(std::integral_constant<int, 1>{}); break;
                            case 2: ohc_body(std::integral_constant<int, 2>{}); break;
                            case 3: ohc_body(std::integral_constant<int, 3>{}); break;
                            case 4: ohc_body(std::integral_constant<int, 4>{}); break;
                            case 5: ohc_body(std::integral_constant<int, 5>{}); break;
                            case 6: ohc_body(std::integral_constant<int, 6>{}); break;
                            case 7: ohc_body(std::integral_constant<int, 7>{}); break;
                            case 8: ohc_body(std::integral_constant<int, 8>{}); break;
                            default: break;
                        }
                        k_hc_mix_q8k_b<<<dim3(kEmbd / 256, nb), 256, 0, s>>>(Pa.xn, Pa.gate, Pa.mixed);
                    };
                    run_ohc(Pt[0], 8);
                    run_ohc(Pt[8], T - 8);
                    bool ok_hd = false;
                    if (v04_p2_q6k_gt8) {
                        ok_hd = gx::v04::p2::launch_v04_p2_q6k_dpp_head(
                            Pt[0].head_type, Pt[0].head_rows, Pt[0].mixed,
                            (gxi::BlockQ8_1*)Pt[0].gate, Pt[0].logits_loc,
                            kHeadRowsLoc, kEmbd, T, s);
                    }
                    if (!ok_hd && v04_hd_gt8) {
                        ok_hd = gx::v04::w1::launch_v04_head_wmma_spec<gx::ActiveSpec>(
                            Pt[0].head_type, Pt[0].head_rows, Pt[0].mixed,
                            (gxi::BlockQ8_1*)Pt[0].gate, Pt[0].logits_loc, T, s);
                    }
                    if (!ok_hd && s50_q6k_gt8) {
                        switch (T) {
                            case 9:  ok_hd = s50_fast::launch_head_q6k_q8_s50<gx::ActiveSpec, 9>(Pt[0].head_rows, Pt[0].mixed, (gxi::BlockQ8_1*)Pt[0].gate, Pt[0].logits_loc, kHeadRowsLoc, s); break;
                            case 10: ok_hd = s50_fast::launch_head_q6k_q8_s50<gx::ActiveSpec, 10>(Pt[0].head_rows, Pt[0].mixed, (gxi::BlockQ8_1*)Pt[0].gate, Pt[0].logits_loc, kHeadRowsLoc, s); break;
                            case 11: ok_hd = s50_fast::launch_head_q6k_q8_s50<gx::ActiveSpec, 11>(Pt[0].head_rows, Pt[0].mixed, (gxi::BlockQ8_1*)Pt[0].gate, Pt[0].logits_loc, kHeadRowsLoc, s); break;
                            case 12: ok_hd = s50_fast::launch_head_q6k_q8_s50<gx::ActiveSpec, 12>(Pt[0].head_rows, Pt[0].mixed, (gxi::BlockQ8_1*)Pt[0].gate, Pt[0].logits_loc, kHeadRowsLoc, s); break;
                            case 13: ok_hd = s50_fast::launch_head_q6k_q8_s50<gx::ActiveSpec, 13>(Pt[0].head_rows, Pt[0].mixed, (gxi::BlockQ8_1*)Pt[0].gate, Pt[0].logits_loc, kHeadRowsLoc, s); break;
                            case 14: ok_hd = s50_fast::launch_head_q6k_q8_s50<gx::ActiveSpec, 14>(Pt[0].head_rows, Pt[0].mixed, (gxi::BlockQ8_1*)Pt[0].gate, Pt[0].logits_loc, kHeadRowsLoc, s); break;
                            case 15: ok_hd = s50_fast::launch_head_q6k_q8_s50<gx::ActiveSpec, 15>(Pt[0].head_rows, Pt[0].mixed, (gxi::BlockQ8_1*)Pt[0].gate, Pt[0].logits_loc, kHeadRowsLoc, s); break;
                            case 16: ok_hd = s50_fast::launch_head_q6k_q8_s50<gx::ActiveSpec, 16>(Pt[0].head_rows, Pt[0].mixed, (gxi::BlockQ8_1*)Pt[0].gate, Pt[0].logits_loc, kHeadRowsLoc, s); break;
                            default: break;
                        }
                    } else if (!ok_hd && s50_q8_gt8) {
                        switch (T) {
                            case 9:  ok_hd = s50_fast::launch_head_q8_f32_s50<gx::ActiveSpec, 9>(Pt[0].head_rows, Pt[0].mixed, Pt[0].logits_loc, kHeadRowsLoc, s); break;
                            case 10: ok_hd = s50_fast::launch_head_q8_f32_s50<gx::ActiveSpec, 10>(Pt[0].head_rows, Pt[0].mixed, Pt[0].logits_loc, kHeadRowsLoc, s); break;
                            case 11: ok_hd = s50_fast::launch_head_q8_f32_s50<gx::ActiveSpec, 11>(Pt[0].head_rows, Pt[0].mixed, Pt[0].logits_loc, kHeadRowsLoc, s); break;
                            case 12: ok_hd = s50_fast::launch_head_q8_f32_s50<gx::ActiveSpec, 12>(Pt[0].head_rows, Pt[0].mixed, Pt[0].logits_loc, kHeadRowsLoc, s); break;
                            case 13: ok_hd = s50_fast::launch_head_q8_f32_s50<gx::ActiveSpec, 13>(Pt[0].head_rows, Pt[0].mixed, Pt[0].logits_loc, kHeadRowsLoc, s); break;
                            case 14: ok_hd = s50_fast::launch_head_q8_f32_s50<gx::ActiveSpec, 14>(Pt[0].head_rows, Pt[0].mixed, Pt[0].logits_loc, kHeadRowsLoc, s); break;
                            case 15: ok_hd = s50_fast::launch_head_q8_f32_s50<gx::ActiveSpec, 15>(Pt[0].head_rows, Pt[0].mixed, Pt[0].logits_loc, kHeadRowsLoc, s); break;
                            case 16: ok_hd = s50_fast::launch_head_q8_f32_s50<gx::ActiveSpec, 16>(Pt[0].head_rows, Pt[0].mixed, Pt[0].logits_loc, kHeadRowsLoc, s); break;
                            default: break;
                        }
                    }
                    if (ok_hd) { GXH(hipGetLastError()); return; }
                }
            }
            tp2_head_b(Pt, 8, s); tp2_head_b(Pt + 8, T - 8, s); return;
        }
        switch (T) {
            case 2: tp2_head_tb<2>(Pt[0], s); return;
            case 3: tp2_head_tb<3>(Pt[0], s); return;
            case 4: tp2_head_tb<4>(Pt[0], s); return;
            case 5: tp2_head_tb<5>(Pt[0], s); return;
            case 6: tp2_head_tb<6>(Pt[0], s); return;
            case 7: tp2_head_tb<7>(Pt[0], s); return;
            case 8: tp2_head_tb<8>(Pt[0], s); return;
        }
    }
    for (int t = 0; t < T; ++t) {
        Args P = Pt[t];
        k_hc_rms<<<kHc, 256, 0, s>>>(P.R, (const float*)P.o_hc_norm, P.xn, P.rs);
        gx::gemv_quant(gx::kT_BF16, P.o_hc_down, P.xn, P.lo, kLR, kD, 0, s);
        k_silu_scale<<<1, 128, 0, s>>>(P.lo, kLR, 0.25f);
        gx::gemv_quant(gx::kT_BF16, P.o_hc_up, P.lo, P.gate, kD, kLR, 0, s);
        k_hc_gated_full<<<grd(kD, 256), 256, 0, s>>>(P);
        k_hc_mixed_full<<<grd(kEmbd, 256), 256, 0, s>>>(P);
        k_q8k_roundtrip<<<(kEmbd + 255) / 256, 256, 0, s>>>(P.mixed, kEmbd);
        tq(P.head_type, P.head_rows, P.mixed, P.logits_loc, kHeadRowsLoc, kEmbd, s, "head");
    }
    }  // else (!kNemoChonk95B)
}

// ---------------------------------------------------------------------------------------------
// §44.18 STEP 3: exact state rollback for a partial accept (1 <= a <= T).
__global__ void k_ple_ring_push(Args P, const float* xnt) {
    GX_KACQ();
    for (int c = (int)(threadIdx.x + blockIdx.x * blockDim.x); c < kD;
         c += (int)(blockDim.x * gridDim.x)) {
        float* h = P.ple_hist + (size_t)c * kPleHist;
#pragma unroll
        for (int r = 0; r < kPleHist - 1; ++r) h[r] = h[r + 1];
        h[kPleHist - 1] = xnt[c];
    }
}
#endif  // !GX_ACTIVE_IS_GLIMMER15 && !GX_ACTIVE_IS_HY41

struct BatchSnap {
    float* ssm = nullptr;        // kLayers * kLocVHeads*128*128
    uint32_t* ssm_q8 = nullptr;  // Wave 4D (--gdn-i8): kLayers * kQ8LayerU32
    uint16_t* ssm_sc = nullptr;  // Wave 4D (--gdn-i8): kLayers * kScLayerU16
    float* conv = nullptr;       // kLayers * kGdnQkvLoc*4
    float* ple = nullptr;        // kD * kPleHist
    float* idx_tail = nullptr;   // §44.28b: kQsaSlots * 3 * 128 (block-4 pooling carry)
    float* idx_dead = nullptr;   // §44.28b: kQsaSlots * 128 (position-0 dead key)
};

inline bool batch_snap_alloc(BatchSnap& S, bool with_ssm = true, bool gdn_i8 = false) {
#if GX_ACTIVE_IS_GLIMMER15 || GX_ACTIVE_IS_HY41
    (void)S; (void)with_ssm; (void)gdn_i8;
    return true;  // 0 B GDN/PLE/Indexer snapshot on Glimmer-1.5 and Hy4.1-Flash!
#else
    if (with_ssm && gdn_i8) {
        S.ssm = nullptr;
        const size_t nq8 = (size_t)gx::ActiveSpec::kLayers * sq_gdn::SqLayout<gx::ActiveSpec>::kQ8LayerU32;
        const size_t nsc = (size_t)gx::ActiveSpec::kLayers * sq_gdn::SqLayout<gx::ActiveSpec>::kScLayerU16;
        GXH(hipMalloc((void**)&S.ssm_q8, nq8 * sizeof(uint32_t)));
        GXH(hipMalloc((void**)&S.ssm_sc, nsc * sizeof(uint16_t)));
    } else {
        S.ssm = with_ssm ? bs_arr((size_t)kLayers * kLocVHeads * 128 * 128, "snap.ssm") : nullptr;
        S.ssm_q8 = nullptr;
        S.ssm_sc = nullptr;
    }
    S.conv = bs_arr((size_t)kLayers * kGdnQkvLoc * 4, "snap.conv");
    S.ple = bs_arr((size_t)kD * kPleHist, "snap.ple");
    S.idx_tail = bs_arr((size_t)kQsaSlots * 3 * 128, "snap.idx_tail");
    S.idx_dead = bs_arr((size_t)kQsaSlots * 128, "snap.idx_dead");
    return true;
#endif  // !GX_ACTIVE_IS_GLIMMER15 && !GX_ACTIVE_IS_HY41
}

inline void batch_snap_free(BatchSnap& S) {
    if (S.ssm) { (void)hipFree(S.ssm); S.ssm = nullptr; }
    if (S.ssm_q8) { (void)hipFree(S.ssm_q8); S.ssm_q8 = nullptr; }
    if (S.ssm_sc) { (void)hipFree(S.ssm_sc); S.ssm_sc = nullptr; }
    if (S.conv) { (void)hipFree(S.conv); S.conv = nullptr; }
    if (S.ple) { (void)hipFree(S.ple); S.ple = nullptr; }
    if (S.idx_tail) { (void)hipFree(S.idx_tail); S.idx_tail = nullptr; }
    if (S.idx_dead) { (void)hipFree(S.idx_dead); S.idx_dead = nullptr; }
}

// §50.2 Rev4: 1-launch coalesced lazy snapshot copy (replaces 4 D2D hipMemcpyAsync SDMA calls!).
__global__ void __launch_bounds__(256, 4)
k_snap_save_lazy_s50(float* __restrict__ d_conv, const float* __restrict__ s_conv, size_t nc4,
                     float* __restrict__ d_ple,  const float* __restrict__ s_ple,  size_t np4,
                     float* __restrict__ d_it,   const float* __restrict__ s_it,   size_t nit4,
                     float* __restrict__ d_id,   const float* __restrict__ s_id,   size_t nid4) {
    GX_KACQ();
    const size_t tid = (size_t)blockIdx.x * 256u + (size_t)threadIdx.x;
    const size_t str = (size_t)gridDim.x * 256u;
    const size_t tot = nc4 + np4 + nit4 + nid4;
    for (size_t i = tid; i < tot; i += str) {
        if (i < nc4) {
            ((float4*)d_conv)[i] = ((const float4*)s_conv)[i];
        } else if (i < nc4 + np4) {
            const size_t j = i - nc4;
            ((float4*)d_ple)[j] = ((const float4*)s_ple)[j];
        } else if (i < nc4 + np4 + nit4) {
            const size_t j = i - (nc4 + np4);
            ((float4*)d_it)[j] = ((const float4*)s_it)[j];
        } else {
            const size_t j = i - (nc4 + np4 + nit4);
            ((float4*)d_id)[j] = ((const float4*)s_id)[j];
        }
    }
}

inline void batch_snap_copy(BatchSnap& S, float* ssm_base, float* conv_base, float* ple_hist,
                            bool take, hipStream_t s, float* idx_tail_base = nullptr,
                            float* idx_dead_base = nullptr, uint32_t* ssm_q8_base = nullptr,
                            uint16_t* ssm_sc_base = nullptr) {
#if GX_ACTIVE_IS_GLIMMER15 || GX_ACTIVE_IS_HY41
    (void)S; (void)ssm_base; (void)conv_base; (void)ple_hist; (void)take; (void)s;
    (void)idx_tail_base; (void)idx_dead_base; (void)ssm_q8_base; (void)ssm_sc_base;
    return;
#else
    const size_t ns = (size_t)kLayers * kLocVHeads * 128 * 128;
    const size_t nc = (size_t)kLayers * kGdnQkvLoc * 4;
    const size_t np = (size_t)kD * kPleHist;
    float* d_ssm = take ? S.ssm : ssm_base;
    float* s_ssm = take ? ssm_base : S.ssm;
    float* d_conv = take ? S.conv : conv_base;
    float* s_conv = take ? conv_base : S.conv;
    float* d_ple = take ? S.ple : ple_hist;
    float* s_ple = take ? ple_hist : S.ple;
    if (!S.ssm && !(S.ssm_q8 && ssm_q8_base && S.ssm_sc && ssm_sc_base)) {
        float* d_it = (idx_tail_base && S.idx_tail) ? (take ? S.idx_tail : idx_tail_base) : nullptr;
        float* s_it = (idx_tail_base && S.idx_tail) ? (take ? idx_tail_base : S.idx_tail) : nullptr;
        float* d_id = (idx_dead_base && S.idx_dead) ? (take ? S.idx_dead : idx_dead_base) : nullptr;
        float* s_id = (idx_dead_base && S.idx_dead) ? (take ? idx_dead_base : S.idx_dead) : nullptr;
        const size_t nit4 = d_it ? (((size_t)kQsaSlots * 3u * 128u) >> 2) : 0u;
        const size_t nid4 = d_id ? (((size_t)kQsaSlots * 128u) >> 2) : 0u;
        k_snap_save_lazy_s50<<<gx::rdna3_cu_count(), 256, 0, s>>>(d_conv, s_conv, nc >> 2, d_ple, s_ple, np >> 2,
                                                d_it, s_it, nit4, d_id, s_id, nid4);
        return;
    }
    if (S.ssm_q8 && ssm_q8_base && S.ssm_sc && ssm_sc_base) {
        const size_t nq8 = (size_t)gx::ActiveSpec::kLayers * sq_gdn::SqLayout<gx::ActiveSpec>::kQ8LayerU32;
        const size_t nsc = (size_t)gx::ActiveSpec::kLayers * sq_gdn::SqLayout<gx::ActiveSpec>::kScLayerU16;
        GXH(hipMemcpyAsync(take ? S.ssm_q8 : ssm_q8_base, take ? ssm_q8_base : S.ssm_q8,
                           nq8 * sizeof(uint32_t), hipMemcpyDeviceToDevice, s));
        GXH(hipMemcpyAsync(take ? S.ssm_sc : ssm_sc_base, take ? ssm_sc_base : S.ssm_sc,
                           nsc * sizeof(uint16_t), hipMemcpyDeviceToDevice, s));
    } else if (S.ssm)   // §45.5: no 75.5 MiB ssm snapshot on the lazy-commit path
        GXH(hipMemcpyAsync(d_ssm, s_ssm, ns * sizeof(float), hipMemcpyDeviceToDevice, s));
    GXH(hipMemcpyAsync(d_conv, s_conv, nc * sizeof(float), hipMemcpyDeviceToDevice, s));
    GXH(hipMemcpyAsync(d_ple, s_ple, np * sizeof(float), hipMemcpyDeviceToDevice, s));
    if (idx_tail_base && S.idx_tail) {   // §44.28b: indexer pooling carry + dead key
        float* d_it = take ? S.idx_tail : idx_tail_base;
        float* s_it = take ? idx_tail_base : S.idx_tail;
        GXH(hipMemcpyAsync(d_it, s_it, (size_t)kQsaSlots * 3 * 128 * sizeof(float),
                           hipMemcpyDeviceToDevice, s));
    }
    if (idx_dead_base && S.idx_dead) {
        float* d_id = take ? S.idx_dead : idx_dead_base;
        float* s_id = take ? idx_dead_base : S.idx_dead;
        GXH(hipMemcpyAsync(d_id, s_id, (size_t)kQsaSlots * 128 * sizeof(float),
                           hipMemcpyDeviceToDevice, s));
    }
#endif  // !GX_ACTIVE_IS_GLIMMER15 && !GX_ACTIVE_IS_HY41
}

#include "kernels/decode_d3_rollback.hip"

#if !GX_ACTIVE_IS_GLIMMER15 && !GX_ACTIVE_IS_HY41
inline void tp2_gdn_state_only(Args A, const float* ysrc, float* ydst, hipStream_t s) {
    GXH(hipMemcpyAsync(ydst, ysrc, (size_t)kGdnQkvLoc * sizeof(float), hipMemcpyDeviceToDevice, s));
    A.y = ydst;
    k_gdn_conv<<<grd(kGdnQkvLoc, 64), 64, 0, s>>>(A);
    k_gdn_ssm_fused<<<kLocVHeads, 128, 0, s>>>(A);
}

template <typename Spec = gx::ActiveSpec>
inline bool tp2_rollback_b(Args* Pt, int a, const LayerAddr* lay_dev, const LayerAddr* lay_host,
                           float* conv_base, float* ssm_base, BatchSpace& S, hipStream_t s) {
    if constexpr (Spec::kFamily == gx::ModelFamily::kNemoChonk95B) {
        (void)lay_dev; (void)lay_host; (void)conv_base; (void)ssm_base; (void)S;
        gx::nemochonk::nc_rollback_single(Pt[0].rank, a, s);
        return true;
    } else if constexpr (Spec::kFamily == gx::ModelFamily::kDeepSeekV41Flash) {
        (void)lay_dev; (void)lay_host; (void)conv_base; (void)ssm_base; (void)S;
        return gx::dsv41::dsv41_rollback_single(Pt[0].rank, a, s);
    } else {
    // §44.28b: layer-major replay.  One k_gdn_conv_b + one k_gdn_ssm_fused_b cover all `a`
    // accepted tokens (they loop over t internally and walk the conv ring / SSM state in order),
    // which collapses 36 * a * 3 eager launches into 36 * 2 and makes the whole rollback
    // capturable as a graph.  QSA layers additionally replay their block-4 indexer keys, which
    // the verify window advanced for all T tokens.
    uint32_t* sq8_base = S.aux_init ? S.aux_sq8 : Pt[0].ssm_q8;
    uint16_t* ssc_base = S.aux_init ? S.aux_ssc : Pt[0].ssm_sc;
    for (int L = 0; L < kLayers; ++L) {
        Args P = Pt[0];
        P.lay = lay_dev + L;
        P.conv_st = conv_base + (int64_t)L * kGdnQkvLoc * 4;
        P.ssm_st = P.gdn_i8 ? ssm_base : (ssm_base + (int64_t)L * kLocVHeads * 128 * 128);
        if (P.gdn_i8) {
            P.ssm_q8 = sq8_base + (int64_t)L * (int64_t)sq_gdn::SqLayout<gx::ActiveSpec>::kQ8LayerU32;
            P.ssm_sc = ssc_base + (int64_t)L * (int64_t)sq_gdn::SqLayout<gx::ActiveSpec>::kScLayerU16;
        }
        if (L == gx::ActiveSpec::kPleLayer) {
            for (int t = 0; t < a; ++t)
                k_ple_ring_push<<<grd(kD, 256), 256, 0, s>>>(P, S.xn_t + (int64_t)t * kD);
        }
        if ((L % 4) == 3) {
            const int isl = gx::ActiveSpec::global_kv_slot(L);
            if (Pt[0].idx_pool != nullptr && lay_host[L].idx_on && S.aux_init &&
                S.idx_ktmp_t != nullptr) {
                __half* pool_L = (__half*)(S.aux_ip + (int64_t)isl * (Pt[0].idx_blocks + 1) * 128);
                float* dead_L = S.aux_id + (int64_t)isl * 128;
                float* tail_L = S.aux_it + (int64_t)isl * 3 * 128;
                const float* kn = (const float*)lay_host[L].idx_kn;
                for (int t = 0; t < a; ++t)
                    k_idx_k_append<<<1, 128, 0, s>>>(
                        S.idx_ktmp_t + ((size_t)isl * S.maxt + t) * 128, kn, pool_L, dead_L,
                        tail_L, S.pos + t);
            }
            continue;
        }
        P.qkv = S.qkv_t + (int64_t)L * S.maxt * kGdnQkvLoc;
        P.mixed = S.mixed0 + (int64_t)L * S.maxt * kEmbd;
        P.z = S.z;
        GXH(hipGetLastError());
        k_gdn_conv_b<<<grd(kGdnQkvLoc, 64), 64, 0, s>>>(P, a, P.qkv, S.y);
        GXH(hipGetLastError());
        if (P.gdn_i8) {
            sq_gdn::launch_gdn_i8_b<gx::ActiveSpec, true>(
                P, a, P.mixed, S.z, S.y, S.ssmo, S.block_out, P.ssm_q8, P.ssm_sc, s);
        } else if (w4c_prod::w4c_bgdn_enabled()) {
            w4c_prod::launch_gdn_ssm_split_b<gx::ActiveSpec>(
                P, a, P.mixed, S.z, S.y, S.ssmo, S.block_out, nullptr, P.ssm_st, s);
        } else {
            k_gdn_ssm_fused_b<<<kLocVHeads, 128, 0, s>>>(P, a, P.mixed, S.z, S.y, S.ssmo,
                                                          S.block_out, nullptr, P.ssm_st);
        }
        GXH(hipGetLastError());
    }
    return true;
    }  // else (!kNemoChonk95B)
}

// Stage 4 (v0.2.0): Lossless 0-ULP Exact Burst Verifier (`T = kMaxT+1 .. 128`).
#include "kernels/burst_exact.hip"
#else
inline void tp2_gdn_state_only(Args A, const float* ysrc, float* ydst, hipStream_t s) {
    (void)A; (void)ysrc; (void)ydst; (void)s;
}
inline bool tp2_rollback_b(Args* Pt, int a, const LayerAddr* lay_dev, const LayerAddr* lay_host,
                           float* conv_base, float* ssm_base, BatchSpace& S, hipStream_t s) {
    (void)Pt; (void)lay_dev; (void)lay_host; (void)conv_base; (void)ssm_base; (void)S; (void)s;
#if GX_ACTIVE_IS_HY41
    return (a >= 1 && a <= kMaxT); // SWA-512 ring + global MLA KV are 0-ULP rollback-invariant!
#else
    (void)a;
    return true;
#endif
}
#endif  // !GX_ACTIVE_IS_GLIMMER15 && !GX_ACTIVE_IS_HY41

}  // namespace tp2
}  // namespace gx

// v0.4.5 Stage T2: 0-ULP Single-Graph Dynamic TreeWY Verifier & 1-Launch PathDesc32 Commit.
#include "kernels/decode_v045_treewy_dyn.hip"
