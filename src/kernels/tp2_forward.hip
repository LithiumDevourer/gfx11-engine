// ??44.5 TP2 decode step launcher: 48 layers + head, one lean launch per stage.
//
// PEER EXCHANGES (the only cross-card reductions in the whole step):
//   * ssm_out  K-split  -> AR sum  (2560)   1 per GDN layer
//   * attn_out K-split  -> AR sum  (2560)   1 per QSA layer
//   * MoE      experts  -> AR sum  (2560)   1 per layer
//   = 96 exchanges per token (??44.3's measured 2.44 us each ~= 0.23 ms)
// Everything else is replicated or private to one card:
//   HC read/write (replicated R, norm, inject), router + top-10 (replicated),
//   GDN q/k/v heads (a card owns q/k heads that feed exactly its own v heads),
//   QSA kv head (q heads 0..11 use kv head 0, 12..23 use kv head 1 == rank).
#pragma once

#include <cstdlib>
#include <cstdio>
#include <cmath>
#include <cstring>
#include "kernels/gemv_fast_quants.hip"
#include "kernels/gemv_i8soa_sdot4.hip"
#include "kernels/gemv_n4soa_sdot4.hip"
#include "kernels/gemv_compact_sdot4.hip"   // §44.32: lossless IQ4SoA/Q5KSoA/Q6KSoA sdot4
#include "kernels/tp2_fast_decode.hip"
#if !GX_ACTIVE_IS_GLIMMER15 && !GX_ACTIVE_IS_HY41
#include "kernels/tp2_tier2_t1.hip"
#include "kernels/kv_v03_dc_box.hip"          // v0.3.0 Pillar 3: opt-in DC-Box NVMe KV indexer
#define GX_V03_MOE_LOOKAHEAD_GPU_T1
#include "kernels/moe_v03_lookahead_ar.hip"   // §44.30 Tier 2 fusions (gated by GX_T2_MASK)
#endif
#include "kernels/decode_v04_wmma_head.hip"   // v0.4.0 Stage W1: Wave32 iu8 WMMA lm_head (opt-in)
#if !GX_ACTIVE_IS_HY41
#include "kernels/decode_v04_wmma_dense_qsa.hip" // v0.4.0 Stage W2: Skinny-N WMMA dense/HC/QSA (opt-in)
#endif
#if !GX_ACTIVE_IS_GLIMMER15 && !GX_ACTIVE_IS_HY41
#include "kernels/decode_v04_wmma_moe.hip"       // v0.4.0 Stage W3: Weight-major persistent WMMA MoE (opt-in)
#endif
#if !GX_ACTIVE_IS_HY41
#include "kernels/decode_v04_p2_foldins.hip"     // v0.4.0 Phase 2: Competitor Fold-Ins 2.1/2.2/2.3 (opt-in)
#endif
#if !GX_ACTIVE_IS_GLIMMER15 && !GX_ACTIVE_IS_HY41
#include "kernels/nemochonk_forward.hip"         // v0.6.0 Wave N2: Mistral 5 Nano (NemoChonk-Nano-95B) engine
#include "kernels/dsv41_forward.hip"             // v0.6.0 Wave D1: DeepSeek-V4.1-Flash-1214 engine
#elif GX_ACTIVE_IS_GLIMMER15
#include "kernels/glimmer15_forward.hip"         // v0.6.0 Wave G1: Muse-Glimmer-1.5-30B Dense Engine
namespace gx {
namespace v05 {
template <typename Spec> static inline int v05_sarathi_tau() { return 0; }
}  // namespace v05
namespace v04 {
namespace w3 {
static inline bool v04_w3_for_t(int) { return false; }
static inline int v04_w3_min_t() { return 0; }
static inline int v04_moe_mode() { return 0; }
}  // namespace w3
namespace w4 {
template <typename Spec>
static inline void launch_v04_burst_ar_hcw(const void*, float*, float*, float*, const float*, int*, int, bool, hipStream_t) {}
}  // namespace w4
}  // namespace v04
namespace tp2 {
static inline int t2_mask() { return 0; }
static inline bool Q_kv_paged(const Args&) { return false; }
static int gx_tp2_dbg_gdn = 0;
namespace s50_fast {
template <typename Spec> static inline int s50_mask() { return 0; }
template <typename Spec> static inline bool s50_q8head_on() { return false; }
template <typename Spec> static inline bool s50_q8moe_on() { return false; }
}  // namespace s50_fast
namespace w6c_idx {
static inline void dec_sel2_free_all() {}
}  // namespace w6c_idx
namespace dc_box {
static constexpr int kPageToks = 8;
static inline std::atomic<int>& cli_flag_storage() {
    static std::atomic<int> v{-1};  // -1 = unset (defer to env), 0 = OFF, 1 = ON
    return v;
}
static inline void set_cli_flag(int val) {
    cli_flag_storage().store(val, std::memory_order_relaxed);
}
static inline bool enabled() {
    const int cv = cli_flag_storage().load(std::memory_order_relaxed);
    if (cv >= 0) return cv != 0;
    static const bool env_on = []() {
        const char* e = std::getenv("GX_KV_DC_BOX");
        return (e && *e && std::atoi(e) != 0);
    }();
    return env_on;
}
static inline bool rank_ready(int rank) {
    const auto& RT = gx::glimmer15::g15_card_rt(rank);
    return RT.initialized && RT.dcbox.enabled && RT.dcbox.boxes != nullptr;
}
static inline void reset_rank(int, int) {}
static inline void free_all() {}
template <typename Spec>
static inline void launch_rewind_all(const Args& P, int new_pos, hipStream_t s) {
    if (!enabled() || new_pos <= 0) return;
    auto& RT = gx::glimmer15::g15_card_rt(P.rank);
    if (!RT.initialized || !RT.dcbox.enabled || !RT.dcbox.boxes) return;
    gx::glimmer15::SlotKvDesc sdesc{0, new_pos, RT.max_pages, RT.page_table_dev};
    gx::glimmer15::launch_glimmer15_dcbox_rebuild_all<Spec>(
        RT.kv, sdesc, RT.dcbox, new_pos - 1, 1, 0, s, nullptr);
}
template <typename Spec>
static inline void launch_rollback_all(const Args& P, const int* pos_arr, int a, hipStream_t s) {
    if (!enabled() || !pos_arr || a <= 0) return;
    auto& RT = gx::glimmer15::g15_card_rt(P.rank);
    if (!RT.initialized || !RT.dcbox.enabled || !RT.dcbox.boxes) return;
    gx::glimmer15::SlotKvDesc sdesc{0, 0, RT.max_pages, RT.page_table_dev};
    gx::glimmer15::launch_glimmer15_dcbox_rebuild_all<Spec>(
        RT.kv, sdesc, RT.dcbox, 0, a, 0, s, pos_arr);
}
template <typename Spec>
static inline void launch_update_commit_all(const Args& P, const int* pos_arr, int a, hipStream_t s) {
    launch_rollback_all<Spec>(P, pos_arr, a, s);
}
template <typename Spec>
static inline void launch_update_commit_tree_all(const Args& P, const int* pos_arr,
                                                 const void* d_path_v, hipStream_t s) {
    if (!enabled() || !pos_arr || !d_path_v) return;
    auto& RT = gx::glimmer15::g15_card_rt(P.rank);
    if (!RT.initialized || !RT.dcbox.enabled || !RT.dcbox.boxes) return;
    gx::glimmer15::SlotKvDesc sdesc{0, 0, RT.max_pages, RT.page_table_dev};
    gx::glimmer15::launch_glimmer15_dcbox_rebuild_path32<Spec>(
        RT.kv, sdesc, RT.dcbox,
        static_cast<const gx::v045::PathDesc32*>(d_path_v), pos_arr, s);
}
}  // namespace dc_box
namespace burst_ex {
static constexpr int kBurstMaxT = 16;
struct BurstCard {
    bool rb_in_vram = false;
    size_t vram_bytes = 0;
    size_t host_bytes = 0;
    int* pos = nullptr;
    float* R = nullptr;
    float* ple_emb = nullptr;
    float* block_out = nullptr;
    float* inject = nullptr;
    float* df2_tap = nullptr;
};
struct BurstHost {
    int* pos_pin = nullptr;
    float* emb_pin = nullptr;
    float* ple_pin = nullptr;
};
struct BurstCtx {
    bool ready = false;
    int maxt = 0;
    BurstCard c[2]{};
    BurstHost h{};
    void* v04_ar[2] = {nullptr, nullptr};
};
static inline bool burst_env_enabled() { return false; }
static inline int burst_max_t_cfg() { return 16; }
static inline bool burst_alloc(BurstCtx&, const int[2], int, int) { return false; }
static inline void burst_free(BurstCtx&) {}
static inline bool burst_layer_supported(const LayerAddr&) { return false; }
static inline bool burst_v04_wmma_layer_supported(const LayerAddr&, const Args&, int) { return false; }
}  // namespace burst_ex
}  // namespace tp2
}  // namespace gx
#elif GX_ACTIVE_IS_HY41
namespace gx {
namespace v045 { struct DynTreeMeta; }
namespace v04 {
namespace w2 {
static inline bool v04_w2_enabled() { return false; }
}  // namespace w2
namespace w3 {
static inline bool v04_w3_for_t(int) { return false; }
static inline int v04_w3_min_t() { return 0; }
static inline int v04_moe_mode() { return 0; }
}  // namespace w3
namespace p2 {
static inline bool v04_p2_prime_sh_enabled() { return false; }
static inline int prime_hw_queues(int, hipStream_t*, int) { return 0; }
static inline void sh_overlap_register_stream(int, int, hipStream_t) {}
static inline void sh_overlap_shutdown() {}
}  // namespace p2
namespace w4 {
template <typename Spec>
static inline void launch_v04_burst_ar_hcw(void*, float*, float*, float*, float*, int*, int, bool, hipStream_t) {}
}  // namespace w4
}  // namespace v04
namespace tp2 {
static bool gx_tp2_dbg_gdn = false;
static inline int t2_mask() { return 0; }
static inline bool Q_kv_paged(const Args& P) {
    return (P.kv_i8 != 0) && (P.kv_pager.ring != nullptr) && (P.pslot_pool != nullptr);
}
namespace s50_fast {
template <typename Spec>
static inline int s50_mask() { return 0; }
template <typename Spec>
static inline bool s50_q8head_on() { return false; }
template <typename Spec>
static inline bool s50_q8moe_on() { return false; }
}  // namespace s50_fast
namespace w6c_idx {
static inline bool w6c_idx_enabled() { return false; }
static inline void set_cli_enabled(int) {}
static inline size_t estimate_bytes(int, int) { return 0; }
static inline bool dec_sel2_ensure(int) { return false; }
static inline void dec_sel2_free_all() {}
}  // namespace w6c_idx
namespace sq_gdn {
template <typename Spec>
struct SqLayout {
    static constexpr size_t kQ8LayerU32 = 1;
    static constexpr size_t kScLayerU16 = 1;
    static constexpr size_t kQ8TotalU32 = 1;
    static constexpr size_t kScTotalU16 = 1;
    static constexpr size_t kF32LayerElems = 1;
};
static inline float gdn_i8_bdr_eps() { return 0.0f; }
}  // namespace sq_gdn
namespace dc_box {
static constexpr int kPageToks = 8;
static inline bool enabled() { return false; }
static inline bool env_enabled() { return false; }
static inline void set_cli_flag(int) {}
static inline bool rank_ready(int) { return false; }
static inline void reset_rank(int, int) {}
static inline void free_all() {}
template <typename Spec>
static inline size_t estimate_vram_bytes(int) { return 0; }
static inline bool alloc_rank(int, int, int, int) { return false; }
template <typename Spec>
static inline void launch_rewind_all(const Args&, int, hipStream_t) {}
template <typename Spec>
static inline void launch_rollback_all(const Args&, const int*, int, hipStream_t) {}
template <typename Spec>
static inline void launch_update_commit_all(const Args&, const int*, int, hipStream_t) {}
template <typename Spec>
static inline void launch_update_commit_tree_all(const Args&, const int*, const void*, hipStream_t) {}
}  // namespace dc_box
namespace burst_ex {
static constexpr int kBurstMaxT = 16;
struct BurstCard {
    bool rb_in_vram = false;
    size_t vram_bytes = 0;
    size_t host_bytes = 0;
    int* pos = nullptr;
    float* R = nullptr;
    float* ple_emb = nullptr;
    float* block_out = nullptr;
    float* inject = nullptr;
    float* df2_tap = nullptr;
};
struct BurstHost {
    int* pos_pin = nullptr;
    float* emb_pin = nullptr;
    float* ple_pin = nullptr;
};
struct BurstCtx {
    bool ready = false;
    int maxt = 0;
    BurstCard c[2]{};
    BurstHost h{};
    void* v04_ar[2] = {nullptr, nullptr};
};
static inline bool burst_env_enabled() { return false; }
static inline int burst_max_t_cfg() { return 16; }
static inline bool burst_alloc(BurstCtx&, const int[2], int, int) { return false; }
static inline void burst_free(BurstCtx&) {}
static inline bool burst_layer_supported(const LayerAddr&) { return false; }
static inline bool burst_v04_wmma_layer_supported(const LayerAddr&, const Args&, int) { return false; }
}  // namespace burst_ex
}  // namespace tp2
}  // namespace gx
#endif

namespace gx {
namespace tp2 {

// launch-error check (the harness may define its own, identical one)
#ifndef GXH
#define GXH(x)                                                                 \
    do {                                                                       \
        hipError_t e_ = (x);                                                   \
        if (e_ != hipSuccess) {                                                \
            std::printf("HIP error %s at %s:%d\n", hipGetErrorString(e_),       \
                        __FILE__, __LINE__);                                   \
            std::exit(2);                                                      \
        }                                                                      \
    } while (0)
#endif

inline int grd(int64_t n, int div) { return (int)((n + div - 1) / div); }

// Â§44.7 bisect switch: TP2_FAST_OFF="attn_qkv,attn_output" (or "all") sends those projections
// back through the reference gx::gemv_quant, so one binary can attribute a parity difference to a
// single kernel without a rebuild.
// 44.8: TP2_SPLITK_OFF=<tag,tag,...> keeps a tensor on the 1-warp-per-row path (the
// split-K association is not bit-identical, so each user is gated separately).
static inline bool splitk_off(const char* tag) {
    const char* off = std::getenv("TP2_SPLITK_OFF");
    if (!off || !*off) return false;
    const size_t n = std::strlen(tag);
    for (const char* p = off; *p;) {
        const char* c = std::strchr(p, ',');
        const size_t m = c ? (size_t)(c - p) : std::strlen(p);
        if (m == n && std::strncmp(p, tag, n) == 0) return true;
        if (!c) break;
        p = c + 1;
    }
    return false;
}

static inline bool fast_off(const char* tag) {
    const char* off = std::getenv("TP2_FAST_OFF");
    if (!off || !*off) return false;
    const size_t n = std::strlen(tag);
    for (const char* p = off; *p;) {
        const char* c = std::strchr(p, ',');
        const size_t m = c ? (size_t)(c - p) : std::strlen(p);
        if (m == 3 && std::strncmp(p, "all", 3) == 0) return true;
        if (m == n && std::strncmp(p, tag, n) == 0) return true;
        if (!c) break;
        p = c + 1;
    }
    return false;
}

// Native-type GEMV for one dense projection. The blob holds whole GGUF rows (or a 256-aligned
// K window of them), so the runtime type dispatch of gx::gemv_quant can read it directly -
// this is the same arithmetic the single-card oracle runs, which is what keeps parity.
//
// Â§44.7 Step 3: the block-parallel wave-32 decoders in gemv_fast_quants.hip take the hot
// K-quant / Q2_0 projections first (same per-element decode maths, only the FP32 summation
// order differs); anything they do not serve falls through to the reference dispatch.
// 44.9 experiment switches (comma separated tag list, or the word all):
//   TP2_LDS=<tags>   route those projections through gxf::gemv_lds (x staged once per block)
//   TP2_SKIP=<tags>  do not launch them at all (timing attribution only, output is garbage)
static inline const char* tq_env(int which) {   // 0 = LDS, 1 = SKIP
    static const char* e0 = std::getenv("TP2_LDS");
    static const char* e1 = std::getenv("TP2_SKIP");
    return which == 0 ? e0 : e1;
}

static inline bool tq_tag_hit(int which, const char* tag) {
    const char* e = tq_env(which);
    if (!e || !*e) return false;
    if (!std::strcmp(e, "all")) return true;
    const char* p = e;
    const size_t n = std::strlen(tag);
    while (*p) {
        const char* q = std::strchr(p, ',');
        const size_t len = q ? (size_t)(q - p) : std::strlen(p);
        if (len == n && !std::strncmp(p, tag, n)) return true;
        if (!q) break;
        p = q + 1;
    }
    return false;
}

static inline void tq(uint32_t type, const void* W, const float* x, float* y, int64_t M, int64_t K,
                      hipStream_t s, const char* tag) {
    if (!W) {
        std::printf("tp2: %s has no weight blob (type %u)\n", tag, type);
        std::exit(2);
    }
    if (tq_tag_hit(1, tag)) return;
    bool handled = false;
    // 44.8 Step 2: small-M projections go through deterministic split-K (one block per row).
    if (!fast_off(tag) && tq_tag_hit(0, tag)) {
        gxf::gemv_lds(type, W, x, y, M, K, 0, s, &handled);
        if (!handled) gxf::gemv_fast(type, W, x, y, M, K, 0, s, &handled);
    } else if (!fast_off(tag)) {
        if (M <= 1024 && !splitk_off(tag)) gxf::gemv_splitk(type, W, x, y, M, K, 0, s, &handled);
        if (!handled) gxf::gemv_fast(type, W, x, y, M, K, 0, s, &handled);
    }
    // Â§44.7 debug: TP2_DBG_TQ=<tag> also runs the reference path and prints the per-call delta.
    {
        static const char* dbg = std::getenv("TP2_DBG_TQ");
        static float* d_ref = nullptr;
        static int calls = 0;
        if (dbg && handled && std::strcmp(dbg, tag) == 0) {
            if (!d_ref) GXH(hipMalloc(&d_ref, (size_t)200000 * sizeof(float)));
            if (gx::gemv_quant(type, W, x, d_ref, M, K, 0, s)) {
                GXH(hipStreamSynchronize(s));
                float* hf = (float*)std::malloc((size_t)M * sizeof(float));
                float* hr = (float*)std::malloc((size_t)M * sizeof(float));
                GXH(hipMemcpy(hf, y, (size_t)M * sizeof(float), hipMemcpyDeviceToHost));
                GXH(hipMemcpy(hr, d_ref, (size_t)M * sizeof(float), hipMemcpyDeviceToHost));
                double md = 0.0, mr = 0.0;
                int imax = 0;
                for (int64_t i = 0; i < M; ++i) {
                    const double d = std::fabs((double)hf[i] - (double)hr[i]);
                    if (d > md) { md = d; imax = (int)i; }
                    if (std::fabs((double)hr[i]) > mr) mr = std::fabs((double)hr[i]);
                }
                std::printf("  [dbg %s] call %d M=%lld K=%lld maxdiff %.3e (row %d: fast %.6f "
                            "ref %.6f) max|ref| %.4f\n",
                            tag, calls++, (long long)M, (long long)K, md, imax, hf[imax],
                            hr[imax], mr);
                std::free(hf);
                std::free(hr);
            }
        }
    }
    if (!handled && !gx::gemv_quant(type, W, x, y, M, K, 0, s)) {
        std::printf("tp2: gemv_quant failed for %s (type %u, M %lld, K %lld)\n", tag, type,
                    (long long)M, (long long)K);
        std::exit(2);
    }
    GXH(hipGetLastError());  // CKLAUNCH
}

// out = mine + peer_partial: the last step of the copy-engine peer reduction.
__global__ void k_add2(float* out, const float* mine, const float* recv, int n) {
    GX_KACQ();
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = mine[i] + recv[i];
}

// Device-side final pick, only needed if the host cannot read the pinned argmax.
__global__ void k_pick_tok(Args P, int* tok_out) {
    GX_KACQ();
    if (threadIdx.x == 0)
        *tok_out = (P.am_val[1] > P.am_val[0]) ? P.am_idx[1] : P.am_idx[0];
}

// One HC read site: rms -> down -> silu(/hc) -> up -> gated -> mixed -> inject.
// All of it is replicated work on replicated inputs, so both cards are bit-identical.
// `A` is the HOST copy of the current layer's addresses (P.lay is device memory and
// must never be dereferenced from host code).
// §44.10: resident-grid sizing for the barrier-fused HC kernel.  Never exceed the number of
// blocks the GPU can hold at once, or a grid barrier deadlocks by construction.
static inline int hc_fused_grid() {
    static int g = -1;
    if (g < 0) {
        int mb = 0, ncu = 0;
        if (hipOccupancyMaxActiveBlocksPerMultiprocessor(
                &mb, (const void*)k_hc_read_fused, 256, 0) != hipSuccess || mb <= 0)
            mb = 4;
        int dev = 0;
        if (hipGetDevice(&dev) != hipSuccess || dev < 0) dev = 0;
        if (hipDeviceGetAttribute(&ncu, hipDeviceAttributeMultiprocessorCount, dev) != hipSuccess ||
            ncu <= 0)
            ncu = 48;
        g = mb * ncu;
        // 44.12: tests/probe_gbar.hip measured the real co-residency ceiling on this rig -- every
        // grid from 48 up to 288 blocks completed 200 barriers with the 3 s watchdog silent, and the
        // per-barrier cost FALLS with the grid (15.2 us at 48 -> 3.1 us at 192).  The 44.10
        // 384-block deadlock was therefore over-subscription, not a barrier limit, so cap at four
        // blocks per CU (the measured-safe region) instead of one, and allow GX_HCGRID to override
        // for a sweep.
        const int hard = ncu > 0 ? ncu * 4 : 192;
        if (g > hard) g = hard;
        if (const char* ev = std::getenv("GX_HCGRID")) {
            const int v = std::atoi(ev);
            if (v > 0) g = v;
        }
        if (g < 16) g = 16;
        std::fprintf(stderr, "[hc_fused] mb=%d ncu=%d grid=%d\n", mb, ncu, g);
    }
    return g;
}

// 44.11: co-resident block count for the sdot4 HC read.  EXACTLY one block per WGP: the
// 44.10 barrier rule (48 proven deadlock-free, 384 deadlocked, never exceed 96).
static inline int hc_sdot4_smem() {
    return (int)((size_t)(kD / 32) + (size_t)(kLR / 32)) * (int)sizeof(gxi::BlockQ8_1);
}

static inline int hc_sdot4_grid() {
    static int g = -1;
    if (g < 0) {
        int mb = 0, ncu = 0;
        if (hipOccupancyMaxActiveBlocksPerMultiprocessor(&mb, (const void*)k_hc_read_sdot4_fused,
                                                        256, hc_sdot4_smem()) != hipSuccess ||
            mb <= 0)
            mb = 4;
        int dev = 0;
        if (hipGetDevice(&dev) != hipSuccess || dev < 0) dev = 0;
        if (hipDeviceGetAttribute(&ncu, hipDeviceAttributeMultiprocessorCount, dev) != hipSuccess ||
            ncu <= 0)
            ncu = 48;
        g = mb * ncu;
        if (const char* ev = std::getenv("GX_HCGRID")) {
            const int v = std::atoi(ev);
            if (v > 0) g = v;
        }
        if (g > ncu * 4) g = ncu * 4;   // probe_gbar: <= 4 blocks/CU stays co-resident
        if (g < 16) g = 16;
        std::fprintf(stderr, "[hc_sdot4] mb=%d ncu=%d grid=%d\n", mb, ncu, g);
    }
    return g;
}


// ---------------------------------------------------------------- §44.41 activation calibration
// Opt-in (GX_CAL=1): accumulate per-channel max|x| and mean(x^2) for the nine activation
// sites a SmoothQuant scale needs, then dump them with GX_CAL_DUMP=<path>.
__global__ void k_cal_acc(const float* __restrict__ x, float* __restrict__ mx, float* __restrict__ sq,
                          int64_t K) {
    for (int64_t c = (int64_t)threadIdx.x + (int64_t)blockIdx.x * blockDim.x; c < K;
         c += (int64_t)blockDim.x * gridDim.x) {
        const float v = fabsf(x[c]);
        atomicMax((int*)&mx[c], __float_as_int(v));
        atomicAdd(&sq[c], x[c] * x[c]);
    }
}

struct CalState {
    float* mx[2][48][9];
    float* sq[2][48][9];
    int n[2][48][9];
    int64_t K[9];
    int rank;
    int dev[2];
};

static CalState& cal_state() {
    static CalState st = {};
    static bool init = false;
    if (!init) { init = true; st.dev[0] = -1; st.dev[1] = -1; }
    return st;
}

static inline bool cal_on() {
    static const bool on = (std::getenv("GX_CAL") != nullptr);
    return on;
}

// site ids: 0 site0_mixed 2560 | 1 gdn_ssm_o 3072/rank | 2 qsa_attn_o 3072/rank | 3 site1_mixed 2560
//           4 sh_h 640 | 5 hc0_xn 10240 | 6 hc1_xn 10240 | 7 hc0_lo 320 | 8 hc1_lo 320
static const int kCalKGlobal[9] = {2560, 6144, 6144, 2560, 640, 10240, 10240, 320, 320};

static inline void cal_site(int L, int site, const float* x, int64_t K, hipStream_t s) {
    if (!cal_on() || site < 0 || site > 8 || L < 0 || L > 47 || x == nullptr) return;
    CalState& st = cal_state();
    const int r = st.rank;
    float*& mx = st.mx[r][L][site];
    float*& sq = st.sq[r][L][site];
    if (mx == nullptr) {
        int dev = 0;
        if (hipGetDevice(&dev) == hipSuccess) st.dev[r] = dev;
        if (hipMalloc((void**)&mx, (size_t)K * 4) != hipSuccess) return;
        if (hipMalloc((void**)&sq, (size_t)K * 4) != hipSuccess) return;
        if (hipMemset(mx, 0, (size_t)K * 4) != hipSuccess) return;
        if (hipMemset(sq, 0, (size_t)K * 4) != hipSuccess) return;
    }
    st.K[site] = K;
    ++st.n[r][L][site];
    k_cal_acc<<<grd(K, 256), 256, 0, s>>>(x, mx, sq, K);
    GXH(hipGetLastError());  // CKLAUNCH
}

// format v2: magic 0x4c414335, then per (L, site) a record {L, site, n, K_global},
// then K_global floats of max|x| and K_global floats of rms.
static inline void cal_dump(const char* path) {
    if (!cal_on()) return;
    CalState& st = cal_state();
    std::FILE* f = std::fopen(path, "wb");
    if (!f) {
        std::printf("cal: cannot write %s\n", path);
        return;
    }
    const int hdr[3] = {0x4c414335, 48 * 9, 0};
    std::fwrite(hdr, 4, 3, f);
    std::vector<float> tota((size_t)10240, 0.0f), tots((size_t)10240, 0.0f);
    int nrec = 0;
    for (int L = 0; L < 48; ++L) {
        for (int site = 0; site < 9; ++site) {
            const int Kg = kCalKGlobal[site];
            const bool ksplit1 = (site == 1), ksplit2 = (site == 2);
            int n = 0;
            bool any = false;
            for (int r = 0; r < 2; ++r) {
                if (st.mx[r][L][site] == nullptr || st.n[r][L][site] <= 0) continue;
                any = true;
                if (st.n[r][L][site] > n) n = st.n[r][L][site];
            }
            if (!any) continue;
            std::fill(tota.begin(), tota.end(), 0.0f);
            std::fill(tots.begin(), tots.end(), 0.0f);
            std::vector<float> mx, sq;
            const int64_t Kloc = st.K[site] > 0 ? st.K[site] : Kg;
            mx.resize((size_t)Kloc);
            sq.resize((size_t)Kloc);
            for (int r = 0; r < 2; ++r) {
                if (st.mx[r][L][site] == nullptr || st.n[r][L][site] <= 0) continue;
                if (st.dev[r] < 0) continue;
                GXH(hipSetDevice(st.dev[r]));
                GXH(hipMemcpy(mx.data(), st.mx[r][L][site], (size_t)Kloc * 4, hipMemcpyDeviceToHost));
                GXH(hipMemcpy(sq.data(), st.sq[r][L][site], (size_t)Kloc * 4, hipMemcpyDeviceToHost));
                const float inv = 1.0f / (float)st.n[r][L][site];
                for (int64_t c = 0; c < Kloc; ++c) sq[(size_t)c] = sqrtf(sq[(size_t)c] * inv);
                if (ksplit1) {
                    for (int g = 0; g < 3; ++g) {
                        for (int j = 0; j < 1024; ++j) {
                            const int64_t src = (int64_t)g * 1024 + j;
                            const int64_t dst = (int64_t)g * 2048 + (int64_t)r * 1024 + j;
                            if (src >= Kloc) continue;
                            tota[(size_t)dst] = std::max(tota[(size_t)dst], mx[(size_t)src]);
                            tots[(size_t)dst] = std::max(tots[(size_t)dst], sq[(size_t)src]);
                        }
                    }
                } else if (ksplit2) {
                    for (int64_t c = 0; c < Kloc && c < 3072; ++c) {
                        const int64_t dst = (int64_t)r * 3072 + c;
                        tota[(size_t)dst] = std::max(tota[(size_t)dst], mx[(size_t)c]);
                        tots[(size_t)dst] = std::max(tots[(size_t)dst], sq[(size_t)c]);
                    }
                } else {
                    for (int64_t c = 0; c < Kloc && c < Kg; ++c) {
                        tota[(size_t)c] = std::max(tota[(size_t)c], mx[(size_t)c]);
                        tots[(size_t)c] = std::max(tots[(size_t)c], sq[(size_t)c]);
                    }
                }
            }
            int rec[4] = {L, site, n, Kg};
            std::fwrite(rec, 4, 4, f);
            std::fwrite(tota.data(), 4, (size_t)Kg, f);
            std::fwrite(tots.data(), 4, (size_t)Kg, f);
            ++nrec;
        }
    }
    std::fclose(f);
    std::printf("cal: wrote %s recs=%d\n", path, nrec);
}

#if !GX_ACTIVE_IS_GLIMMER15 && !GX_ACTIVE_IS_HY41
template <typename Spec = gx::ActiveSpec>
inline void tp2_hc_read(Args& P, const LayerAddr& A, int site, hipStream_t s,
                        bool write_gate = true,
                        float* host_mixed = nullptr, bool* out_mirrored = nullptr) {
    if constexpr (Spec::kFamily == gx::ModelFamily::kNemoChonk95B ||
                  Spec::kFamily == gx::ModelFamily::kDeepSeekV41Flash) {
        (void)P; (void)A; (void)site; (void)s; (void)write_gate; (void)host_mixed;
        if (out_mirrored) *out_mirrored = false;
        return;
    } else {
    if (out_mirrored) *out_mirrored = false;
    P.hc_site = site;
    // §44.30 bit 1: one co-resident HC-read launch for the Q8_0/Q4_0 quantised modes
    // (was rms + down + up + tail = 4 launches per site, 384 per token).
    if (t2_mask() & 2) {
        if (P.hc_quant == 8) {
            if (gx::v04::w2::v04_w2_sub(gx::v04::w2::kW2BitT1) &&
                gx::v04::w2::v04_w2_sub(gx::v04::w2::kW2BitHcRead) && !write_gate) {
                if (P.hc_defer) {
                    k_hc_write<<<grd(kD, 256), 256, 0, s>>>(P);
                    P.hc_defer = 0;
                }
                gxi::BlockQ8_1* mq8 = ((gx::s2_mask() & 2) && P.x_q8)
                                          ? (gxi::BlockQ8_1*)P.x_q8
                                          : nullptr;
                if (gx::v04::w2::launch_v04_hc_read_wmma<gx::ActiveSpec>(
                        P.R, A, site, 1, P.xn, P.mixed, mq8, P.inject, P.rs, s, host_mixed)) {
                    if (out_mirrored && host_mixed) *out_mirrored = true;
                    GXH(hipGetLastError());
                    return;
                }
            }
            if ((gx::s4_mask() & 4) && P.xn_q8) {
                // §44.34 bit2: 2-barrier uint4+sdot4 Q8 HC read (bit-identical to the batched one)
                k_hc_read_q8_sdot4<<<hc_q8_sdot4_grid(), 256, 0, s>>>(P);
                GXH(hipGetLastError());
                return;
            }
            if (s50_fast::launch_hc_read_t1_s50<gx::ActiveSpec>(P, A, site, write_gate, s)) {
                GXH(hipGetLastError());
                return;
            }
            if (w4a_prod::w4a_hc_enabled())
                w4a_prod::launch_hc_read_cd<gx::ActiveSpec, 8>(P, s, host_mixed, out_mirrored);
            else
                k_hc_read_q_fused<8><<<hc_q_fused_grid<8>(), 256, 0, s>>>(P);
            GXH(hipGetLastError());  // CKLAUNCH
            return;
        }
        if (P.hc_quant == 4) {
            if (w4a_prod::w4a_hc_enabled())
                w4a_prod::launch_hc_read_cd<gx::ActiveSpec, 4>(P, s, host_mixed, out_mirrored);
            else
                k_hc_read_q_fused<4><<<hc_q_fused_grid<4>(), 256, 0, s>>>(P);
            GXH(hipGetLastError());  // CKLAUNCH
            return;
        }
    }
    if (P.hc_quant == 0 && P.i8soa >= 3 && P.lay[0].hcd8[site].q && P.lay[0].hcu8[site].q) {
        // 44.11 --mode sdot4: ONE 48-block co-resident launch, I8SoA Q8_1 activations.
        k_hc_read_sdot4_fused<<<hc_sdot4_grid(), 256, hc_sdot4_smem(), s>>>(P);
        GXH(hipGetLastError());  // CKLAUNCH
        return;
    }
    if (P.hc_quant == 0) {
        // §44.10 fused path does its own RMSNorm inside the co-resident grid.
        k_hc_read_fused<<<hc_fused_grid(), 256, 0, s>>>(P);
        GXH(hipGetLastError());  // CKLAUNCH
        return;
    }
    k_hc_rms<<<kHc, 256, 0, s>>>(P.R, (const float*)A.hc_norm[site], P.xn, P.rs);
    GXH(hipGetLastError());  // CKLAUNCH
    if (P.hc_quant == 8) {
        k_hc_down_q8<<<kLR, 256, 0, s>>>(P, A.hc_down[site]);
        GXH(hipGetLastError());  // CKLAUNCH
        k_hc_up_q8<<<kD / 24 + 1, 256, 0, s>>>(P, A.hc_up[site]);
        GXH(hipGetLastError());  // CKLAUNCH
    } else if (P.hc_quant == 4) {
        k_hc_down_q4<<<kLR, 256, 0, s>>>(P, A.hc_down[site]);
        GXH(hipGetLastError());  // CKLAUNCH
        k_hc_up_q4<<<kD / 24 + 1, 256, 0, s>>>(P, A.hc_up[site]);
        GXH(hipGetLastError());  // CKLAUNCH
    }
    k_hc_tail<<<kEmbd / 128 + kHc, 128, 0, s>>>(P);
    GXH(hipGetLastError());  // CKLAUNCH
    GXH(hipGetLastError());
    }  // else (!kNemoChonk95B)
}

bool gx_tp2_dbg_gdn = false;

static void dbgn(hipStream_t s, const char* tag, const float* d, int n) {
    if (!gx_tp2_dbg_gdn || !d) return;
    float* h = (float*)std::malloc((size_t)n * sizeof(float));
    if (!h) return;
    hipMemcpyAsync(h, d, (size_t)n * sizeof(float), hipMemcpyDeviceToHost, s);
    hipStreamSynchronize(s);
    double sum = 0.0, amax = 0.0;
    for (int i = 0; i < n; ++i) {
        const double v = (double)h[i];
        sum += v * v;
        if (v == v && (v > amax || -v > amax)) amax = (v > 0 ? v : -v);
    }
    std::printf("    [gdn] %-10s |.|=%-12.6g amax=%-12.6g [0]=%.6g [1]=%.6g\n",
                tag, std::sqrt(sum), amax, h[0], n > 1 ? h[1] : 0.0f);
    std::free(h);
}

// §44.9: Q4_0 SoA LDS-staged projection.  Returns false (and launches nothing) when the blob is
// absent, i.e. when --gdn-q4 / --qsa-q4 is off and the native path must run instead.
static inline bool tq4(const void* Wq4, const float* x, float* y, int64_t M, int64_t K,
                       hipStream_t s, const char* tag) {
    if (!Wq4) return false;
    // ??44.9: the LDS-staged variant measured 117-155 GB/s on these shapes (bench_gemv_fast)
    // because it serialises x through a shared-memory barrier per block; the bare kernel's
    // global x reads hit L2 (10 KB re-read per row) and reach 282-386 GB/s.
    static const bool no_lds = std::getenv("TP2_Q4LDS") == nullptr;
    const bool ok = no_lds ? gxf::q4soa_gemv(Wq4, x, y, M, K, 0, s)
                           : gxf::q4soa_gemv_lds(Wq4, x, y, M, K, 0, s);
    if (!ok) {
        std::printf("tp2: q4soa gemv failed for %s (M %lld, K %lld)\n", tag, (long long)M,
                    (long long)K);
        std::exit(2);
    }
    GXH(hipGetLastError());  // CKLAUNCH
    return true;
}

// 44.11 --mode sdot4: universal weight-lossless I8SoA projection (Q8_1 activations, hardware
// v_dot4_i32_i8).  Returns false (and launches nothing) when the blob is absent, i.e. when
// --mode sdot4 is off and the Q4_0 / native path must run instead.
// 44.14 Step 2: GX_TQ8_OFF=<tag,tag,...> routes that projection back to the native quant path,
// so one binary can measure a per-tensor I8SoA win/loss without a rebuild ("all" = every tag).
static inline bool tq8_off(const char* tag) {
    const char* off = std::getenv("GX_TQ8_OFF");
    if (!off || !*off || !tag) return false;
    if (!std::strcmp(off, "all")) return true;
    const size_t n = std::strlen(tag);
    for (const char* p = off; *p;) {
        const char* c = std::strchr(p, ',');
        const size_t m = c ? (size_t)(c - p) : std::strlen(p);
        if (m == n && !std::strncmp(p, tag, n)) return true;
        if (!c) break;
        p = c + 1;
    }
    return false;
}

static inline bool tq8(const I8Mat& m, const float* x, float* y, int64_t M, int64_t K,
                       hipStream_t s, const char* tag = nullptr, const void* xq_pre = nullptr) {
    if (!m.q || !m.dm) return false;
    if (tq8_off(tag)) return false;
    // §44.32: producer-fused Q8_1 blocks (P.x_q8 / P.ssm_o_q8 / P.attn_o_q8) -> 0-LDS direct-L1 dot.
    if (xq_pre && (gx::s2_mask() & 2)) {
        gxi::gemv_sdot4_l1(m.q, m.dm, m.dm16, xq_pre, y, M, K, 0, s);
        GXH(hipGetLastError());
        return true;
    }
    if (m.dm16 >= 4) {  // §44.32: lossless compact native format, self-quantising
        gxi::gemv_compact_f32(m.q, m.dm, m.dm16, x, y, M, K, 0, s);
        GXH(hipGetLastError());
        return true;
    }
    if (m.dm16 == 3) {  // 44.14 Step 3.2: compact 2-bit Q2SoA (0.28125 B/w) -- Q2_0 dense tensors
        gxf::q2soa_gemv(m.q, x, y, M, K, 0, s);
        GXH(hipGetLastError());
        return true;
    }
    if (m.dm16 == 2) {  // compact nibble N4SoA (0.75 B/w) -- Q4_K / Q4_0 dense tensors
        gxi::gemv_n4soa(m.q, 1, x, y, M, K, 0, s);
        GXH(hipGetLastError());
        return true;
    }
    gxi::gemv_i8soa(m.q, m.dm16, 1, x, y, M, K, 0, s);
    GXH(hipGetLastError());  // CKLAUNCH
    return true;
}

// 44.14 Step 2.1: shared Q8_1 activations.  Every projection at a site reads the same P.mixed,
// so its 80 Q8_1 blocks are built ONCE by k_quant_q8_1 and every GEMV then stages them from
// global instead of re-quantising x in every block.  GX_XQ8=0 restores the in-kernel quantiser
// so one binary can A/B the change (the values are bit-identical either way: same ibq_make).
// MEASURED (44.14 Step 2.1): default OFF -- sharing x_q8 added one launch node per site and cost
// +0.36 ms/token (12.556 vs 12.201), i.e. an extra graph node is ~3.6 us while the redundant
// in-kernel quantiser is cheaper than that.  GX_XQ8=1 re-enables it for A/B only.
static inline bool hc_post_defer() {
    // 45.4: opt-in only.  The deferred write-back is arithmetically identical but the oracle
    // gate recomputes the layer with the eager k_hc_write, so mixing the two diverges at the
    // first hc_read (gate 4a per-layer moein fails from L0).  Default 0 keeps the shipped path.
    static const bool on = (std::getenv("GX_HC_POST_DEFER") != nullptr);
    return on;
}

static inline bool gdn_new_enabled() {
    // 45.4: the single-read body is OPT-IN.  It is bit-identical and cuts GDN state traffic 33 %,
    // but on IQ3_S it needs 33,800 B of dynamic shared memory per block, which costs occupancy:
    // gdn 2.037 -> 2.726 ms (-34 %), ctx-4096 graph 12.118 -> 12.811 ms.  On Q2_0 it is neutral.
    // Default = the old double-read body; GX_GDN_NEW=1 selects the single-read one.
    static const bool on = (std::getenv("GX_GDN_NEW") != nullptr);
    return on;
}

static inline bool xq8_enabled() {
    static const bool on = (std::getenv("GX_XQ8") != nullptr);
    return on;
}

static inline void xq8_site(Args& P, int64_t K, hipStream_t s) {
    if (P.x_q8 && xq8_enabled()) {
        gxi::quantize_q8_1(P.mixed, P.x_q8, K, s);
        GXH(hipGetLastError());
    }
}

static inline bool tq8x(const I8Mat& m, Args& P, float* y, int64_t M, int64_t K,
                        hipStream_t s) {
    if (!P.x_q8 || !xq8_enabled() || !m.q || !m.dm) return false;
    if (m.dm16 == 12) return false;   // 44.48: no shared Q8_1 for W4Sym blobs (tq8 handles them)
    if (m.dm16 >= 4)
        gxi::gemv_sdot4_l1(m.q, m.dm, m.dm16, P.x_q8, y, M, K, 0, s);
    else if (m.dm16 == 2)
        gxi::gemv_n4soa_qx(m.q, 1, P.x_q8, y, M, K, 0, s);
    else
        gxi::gemv_i8soa_qx(m.q, m.dm16, 1, P.x_q8, y, M, K, 0, s);
    GXH(hipGetLastError());
    return true;
}

template <typename Spec = gx::ActiveSpec>
inline bool tp2_gdn(Args& P, const LayerAddr& A, hipStream_t s, bool fuse_ar = false) {
    if constexpr (Spec::kFamily == gx::ModelFamily::kNemoChonk95B ||
                  Spec::kFamily == gx::ModelFamily::kDeepSeekV41Flash) {
        (void)P; (void)A; (void)s; (void)fuse_ar;
        return false;
    } else {
    xq8_site(P, kEmbd, s);
    // §44.30 bit 2: qkv + gate GEMVs + 4-tap conv in one launch, then the S-update and
    // the output dot in one launch (was 6 launches per GDN layer).
    const bool use_xq8 = (gx::s2_mask() & 2) && P.x_q8 && (t2_mask() & 2) &&
                         (P.hc_quant == 8 || P.hc_quant == 4) && !xq8_enabled() &&
                         A.hcd8[0].dm16 != 12 && A.hcu8[0].dm16 != 12;  // 44.43: W4 HC writes no P.x_q8
    if (gx::v04::w2::v04_w2_sub(gx::v04::w2::kW2BitT1) &&
        gx::v04::w2::v04_w2_sub(gx::v04::w2::kW2BitGdnQkv) && !gx_tp2_dbg_gdn && !xq8_enabled() &&
        !tq8_off("attn_qkv") && !tq8_off("attn_gate") &&
        gx::v04::w2::launch_v04_gdn_qkv_gate_wmma<gx::ActiveSpec>(
            A, 1, use_xq8 ? (const gxi::BlockQ8_1*)P.x_q8 : nullptr, P.mixed, P.qkv, P.z, s)) {
        GXH(hipGetLastError());
        const bool v04_gdn_fast = !P.gdn_i8 && !gdn_new_enabled() && w4a_prod::w4a_gdn_enabled();
        bool have_soq8 = false;
        if (v04_gdn_fast &&
            gx::v04::w2::launch_v04_gdn_conv_ab<gx::ActiveSpec>(P, 1, P.mixed, P.qkv, P.y, P.block_out, s)) {
            gxi::BlockQ8_1* soq8 = ((gx::s2_mask() & 2) && P.ssm_o_q8)
                                       ? (gxi::BlockQ8_1*)P.ssm_o_q8
                                       : nullptr;
            s50_fast::k_gdn_ssm_split8_s50<gx::ActiveSpec><<<dim3(kLocVHeads, 8), 64, 0, s>>>(
                P, 1, P.z, P.y, P.ssm_o, P.block_out, nullptr, P.ssm_st, soq8);
            have_soq8 = (soq8 != nullptr);
        } else {
            k_gdn_conv<<<grd(kGdnQkvLoc, 64), 64, 0, s>>>(P);
            if (P.gdn_i8)
                sq_gdn::launch_gdn_i8_bdr<gx::ActiveSpec>(P, s);
            else
                k_gdn_ssm_fused<<<kLocVHeads, 128, 0, s>>>(P);
        }
        GXH(hipGetLastError());
        if (!tq8_off("ssm_out") &&
            gx::v04::w2::launch_v04_i8mat_wmma(
                A.ssmout8, have_soq8 ? (const gxi::BlockQ8_1*)P.ssm_o_q8 : nullptr,
                P.ssm_o, P.block_out, kEmbd, kGdnGateLoc, kEmbd, 1, s)) {
            GXH(hipGetLastError());
            return false;
        }
        if (!(tq8(A.ssmout8, P.ssm_o, P.block_out, kEmbd, kGdnGateLoc, s, "ssm_out",
                  have_soq8 ? (const void*)P.ssm_o_q8 : nullptr) ||
              tq4(A.ssmout_q4, P.ssm_o, P.block_out, kEmbd, kGdnGateLoc, s, "ssm_out")))
            tq(A.t_ssmout, A.ssm_out, P.ssm_o, P.block_out, kEmbd, kGdnGateLoc, s, "ssm_out");
        GXH(hipGetLastError());
        return false;
    }
    if ((t2_mask() & 4) && A.qkv8.q && A.qkv8.dm && A.agate8.q && A.agate8.dm &&
        A.qkv8.dm16 != 12 && A.agate8.dm16 != 12 &&   // 44.41b: no W4Sym blob in the fused kernel
       
        !tq8_off("attn_qkv") && !tq8_off("attn_gate") && !gx_tp2_dbg_gdn &&
        !xq8_enabled()) {
        const bool s50_qkv_ok = use_xq8 && (s50_fast::s50_mask<gx::ActiveSpec>() & 2) &&
                                A.qkv8.dm16 == 10 && A.agate8.dm16 == 10;
        const bool s50_gdn8 = s50_qkv_ok && !P.gdn_i8 && !gdn_new_enabled() &&
                              w4a_prod::w4a_gdn_enabled() && (gx::ActiveSpec::kEmbd == 2048);
        if (s50_gdn8) {
            s50_fast::k_gdn_qkvz_conv_q8h_s50<gx::ActiveSpec, true><<<
                (kGdnQkvLoc + kGdnGateLoc) / 8 + kLocVHeads, 256, 0, s>>>(P);
        } else if (s50_qkv_ok) {
            s50_fast::k_gdn_qkvz_conv_q8h_s50<gx::ActiveSpec, false><<<
                (kGdnQkvLoc + kGdnGateLoc) / 8, 256, 0, s>>>(P);
        } else if (use_xq8) {
            k_gdn_qkvz_conv<true><<<(kGdnQkvLoc + kGdnGateLoc) / 8, 256, 0, s>>>(P);
        } else {
            k_gdn_qkvz_conv<false><<<(kGdnQkvLoc + kGdnGateLoc) / 8, 256, 0, s>>>(P);
        }
        GXH(hipGetLastError());  // CKLAUNCH
        if (s50_gdn8) {
            gxi::BlockQ8_1* soq8 = ((gx::s2_mask() & 2) && P.ssm_o_q8)
                                       ? (gxi::BlockQ8_1*)P.ssm_o_q8
                                       : nullptr;
            s50_fast::k_gdn_ssm_split8_s50<gx::ActiveSpec><<<dim3(kLocVHeads, 8), 64, 0, s>>>(
                P, 1, P.z, P.y, P.ssm_o, P.block_out, nullptr, P.ssm_st, soq8);
        } else if (P.gdn_i8) {
            sq_gdn::launch_gdn_i8_bdr<gx::ActiveSpec>(P, s);
        } else if (!gdn_new_enabled() && w4a_prod::w4a_gdn_enabled()) {
            w4a_prod::launch_gdn_ssm_split<gx::ActiveSpec>(P, s);
        } else if (!gdn_new_enabled()) {
            k_gdn_ssm_fused_t2_ref<<<kLocVHeads, 128, 0, s>>>(P);
        } else {
            static bool shm_set = false;
            if (!shm_set) {
                hipFuncSetAttribute((const void*)k_gdn_ssm_fused_t2,
                                    hipFuncAttributeMaxDynamicSharedMemorySize, kGdnShmBytes);
                shm_set = true;
            }
            k_gdn_ssm_fused_t2<<<kLocVHeads, 128, kGdnShmBytes, s>>>(P);
        }
        GXH(hipGetLastError());  // CKLAUNCH
        // §44.33 bit 1: fold the 4-group AR + hc_write into the ssm_out producer epilogue.
        const bool use_ssmo_q8 = (gx::s2_mask() & 2) && P.ssm_o_q8 != nullptr;
        if (fuse_ar && use_ssmo_q8 && !tq8_off("ssm_out") &&
            (s50_fast::s50_mask<gx::ActiveSpec>() & 2) && A.ssmout8.dm16 == 10 &&
            s50_fast::launch_gemv_q8h_l1_ar_s50(P, A.ssmout8, (const gxi::BlockQ8_1*)P.ssm_o_q8, kGdnGateLoc, s)) {
            GXH(hipGetLastError());
            return true;
        }
        if (fuse_ar && use_ssmo_q8 && !tq8_off("ssm_out") &&
            launch_gemv_sdot4_l1_ar(P, A.ssmout8, P.ssm_o_q8, kGdnGateLoc, s)) {
            GXH(hipGetLastError());  // CKLAUNCH
            return true;
        }
        if (!(tq8(A.ssmout8, P.ssm_o, P.block_out, kEmbd, kGdnGateLoc, s, "ssm_out",
                  use_xq8 ? (const void*)P.ssm_o_q8 : nullptr) ||
              tq4(A.ssmout_q4, P.ssm_o, P.block_out, kEmbd, kGdnGateLoc, s, "ssm_out")))
            tq(A.t_ssmout, A.ssm_out, P.ssm_o, P.block_out, kEmbd, kGdnGateLoc, s,
               "ssm_out");
        GXH(hipGetLastError());  // CKLAUNCH
        return false;
    }
    if (!(tq8x(A.qkv8, P, P.qkv, kGdnQkvLoc, kEmbd, s) ||
          tq8(A.qkv8, P.mixed, P.qkv, kGdnQkvLoc, kEmbd, s, "attn_qkv") ||
          tq4(A.qkv_q4, P.mixed, P.qkv, kGdnQkvLoc, kEmbd, s, "attn_qkv")))
        tq(A.t_qkv, A.qkv, P.mixed, P.qkv, kGdnQkvLoc, kEmbd, s, "attn_qkv");
        dbgn(s, "qkv", P.qkv, kGdnQkvLoc);
    k_gdn_conv<<<grd(kGdnQkvLoc, 64), 64, 0, s>>>(P);
    GXH(hipGetLastError());  // CKLAUNCH
        dbgn(s, "conv", P.y, kGdnQkvLoc);
    GXH(hipGetLastError());  // CKLAUNCH
        dbgn(s, "l2", P.y, kGdnQkvLoc);
    GXH(hipGetLastError());  // CKLAUNCH
        dbgn(s, "ab", P.block_out, 2 * kLocVHeads);
    GXH(hipGetLastError());  // CKLAUNCH
        dbgn(s, "ssm_o", P.ssm_o, kLocVHeads * 128);
    if (!(tq8x(A.agate8, P, P.z, kGdnGateLoc, kEmbd, s) ||
          tq8(A.agate8, P.mixed, P.z, kGdnGateLoc, kEmbd, s, "attn_gate") ||
          tq4(A.agate_q4, P.mixed, P.z, kGdnGateLoc, kEmbd, s, "attn_gate")))
        tq(A.t_agate, A.agate, P.mixed, P.z, kGdnGateLoc, kEmbd, s, "attn_gate");
        dbgn(s, "gate", P.z, kGdnGateLoc);
    // 44.14 Step 2.3: k_gdn_norm folded into k_gdn_ssm_fused's epilogue (see that kernel).
    if (P.gdn_i8)
        sq_gdn::launch_gdn_i8_bdr<gx::ActiveSpec>(P, s);
    else
        k_gdn_ssm_fused<<<kLocVHeads, 128, 0, s>>>(P);
    GXH(hipGetLastError());  // CKLAUNCH
        dbgn(s, "norm", P.y, kLocVHeads * 128);
    // §44.28b2: the GDN normed output lives in P.ssm_o (P.y is the read-only conv output).
    if (!(tq8(A.ssmout8, P.ssm_o, P.block_out, kEmbd, kGdnGateLoc, s, "ssm_out") ||
          tq4(A.ssmout_q4, P.ssm_o, P.block_out, kEmbd, kGdnGateLoc, s, "ssm_out")))
        tq(A.t_ssmout, A.ssm_out, P.ssm_o, P.block_out, kEmbd, kGdnGateLoc, s, "ssm_out");
    dbgn(s, "out", P.block_out, kEmbd);
    GXH(hipGetLastError());
    return false;
    }  // else (!kNemoChonk95B)
}

// 44.24 Phase 4B-3 (Step 1): one block-4 indexer step for the token at *P.cur_pos.
// Shared by the T=1 path (tp2_qsa) and the batched path (tp2_layer_phase_b) so a chunked prefill
// builds exactly the same pooled-key cache and selection as a per-token prefill.  The prep work
// (q/k projections, q norm+rope, pooled append) must run on EVERY token; score and selection run
// past the 2051-cell bound only, and k_idx_select clears nsel below it so the dense path runs.
inline void tp2_idx_step(Args& P, const LayerAddr& A, hipStream_t s, const void* xq_pre = nullptr) {
    if (!A.idx_on || P.idx_pool == nullptr) return;
    const void* idx_xq = (xq_pre && (w6c_idx::w6c_mask() & 4)) ? xq_pre : nullptr;
    if (A.idxq8.q != nullptr)
        // 44.32 + Wave 6C.1: batch callers leave xq_pre==nullptr (P.x_q8 is stale in T>=2),
        // while T=1 tp2_qsa passes fresh P.x_q8 (0-ULP bit-identical, zero LDS self-quant).
        tq8(A.idxq8, P.mixed, P.idx_q, 512, kEmbd, s, "idx_q", idx_xq);
    if (A.idxk8.q != nullptr)
        tq8(A.idxk8, P.mixed, P.idx_ktmp, 128, kEmbd, s, "idx_k", idx_xq);
    // Fixed-shape launches (graph-capture safe): the token position is read on the device from
    // P.cur_pos, and both score and selection early-out below the 2051-cell bound.
    k_idx_q<<<4, 128, 0, s>>>(P.idx_q, (const float*)A.idx_qn, P.cur_pos);
    if (P.idx_qsave != nullptr)
        GXH(hipMemcpyAsync(P.idx_qsave, P.idx_q, (size_t)512 * sizeof(float),
                           hipMemcpyDeviceToDevice, s));
    k_idx_k_append<<<1, 128, 0, s>>>(P.idx_ktmp, (const float*)A.idx_kn, P.idx_pool, P.idx_dead,
                                     P.idx_tail, P.cur_pos);
    const int nbmax = P.idx_blocks > 0 ? P.idx_blocks : 1;
    // §44.30 bit 5b: coalesced single-read scorer (1 warp per pooled block, 8-byte loads)
    // and a 64-block 4-pass 8-bit radix selector (was 1 block x 32 passes, serial).
    if (t2_mask() & 32) {
        const int sblk = ((nbmax + 31) / 32 < 768) ? ((nbmax + 31) / 32) : 768;
        k_idx_score_fast<<<sblk > 0 ? sblk : 1, 128, 0, s>>>(
            P.idx_pool, P.idx_dead, P.idx_q, nbmax, P.cur_pos, P.idx_score);
        if (w6c_idx::launch_idx_select_1blk<gx::ActiveSpec>(
                P.idx_score, nbmax, kIdxWidth, P.cur_pos, P.idx_sel, P.idx_nsel, 1, 2056, s)) {
        } else if (w4f_prod::w4f_idx_cd_enabled())
            w4f_prod::launch_idx_select_cd<gx::ActiveSpec>(
                P.idx_score, nbmax, kIdxWidth, P.cur_pos, P.idx_sel, P.idx_nsel, P.errflag, s);
        else
            k_idx_select_fast<<<kIdxSelBlocks, 256, 0, s>>>(
                P.idx_score, nbmax, kIdxWidth, P.cur_pos, P.idx_sel, P.idx_nsel, P.errflag);
    } else {
    k_idx_score<<<(nbmax + 255) >> 8, 256, 0, s>>>(P.idx_pool, P.idx_dead, P.idx_q, nbmax,
                                                   P.cur_pos, P.idx_score);
    k_idx_select<<<1, 256, 0, s>>>(P.idx_score, nbmax, kIdxWidth, P.cur_pos, P.idx_sel, P.idx_nsel);
    }
    GXH(hipGetLastError());
}

inline bool tp2_qsa(Args& P, const LayerAddr& A, hipStream_t s, bool fuse_ar = false) {
    xq8_site(P, kEmbd, s);
    // §44.30 bit 3: attn_k + attn_v + attn_q in ONE launch (was 3).
    const bool t2_qkv = (t2_mask() & 8) && A.qg8.q && A.k8.q && A.v8.q && A.qg8.dm16 != 12 &&
                        !tq8_off("attn_q") && !tq8_off("attn_k") &&
                        !tq8_off("attn_v") && !xq8_enabled();
    const bool use_xq8 = (gx::s2_mask() & 2) && P.x_q8 && (t2_mask() & 8) &&
                         (P.hc_quant == 8 || P.hc_quant == 4) && !xq8_enabled() &&
                         A.hcd8[0].dm16 != 12 && A.hcu8[0].dm16 != 12;  // 44.43: W4 HC writes no P.x_q8
    // §44.33 hygiene: attn_o_q8 is produced by the QSA comb epilogue whenever S2 bit 2 is on, so
    // its consumer must key off that buffer rather than use_xq8 (which also gates the x_q8 producer).
    const bool use_ao_q8 = (gx::s2_mask() & 2) && P.attn_o_q8 != nullptr && (t2_mask() & 8);
    const bool dc_on = dc_box::active_for_qsa(P, A);
    // 44.57 Phase 4B-2: the pager needs the page list before the KV append, and idx_step is
    // independent of it, so in paged mode idx+probe move ahead of attn_qkv (the NVMe read then
    // overlaps the QKV GEMV). wait_install stays *after* qkv and *before* prep_fused.
    if (P.kv_page_slot != nullptr && !dc_on) {
        tp2_idx_step(P, A, s, use_xq8 ? (const void*)P.x_q8 : nullptr);
        gxt3::k_kv_pager_probe<<<1, 256, 0, s>>>(P.kv_pager, P.cur_pos, P.idx_sel, P.idx_nsel,
                                                 P.k8, P.v8, P.errflag, P.qsa_layer, 0);
    }
    int v04_qkv_rc = 0;
    if (gx::v04::w2::v04_w2_sub(gx::v04::w2::kW2BitT1) &&
        gx::v04::w2::v04_w2_sub(gx::v04::w2::kW2BitQsaQkv) && !tq8_off("attn_q") && !tq8_off("attn_k") &&
        !tq8_off("attn_v") && !xq8_enabled()) {
        v04_qkv_rc = gx::v04::w2::launch_v04_qsa_qkv_wmma<gx::ActiveSpec>(
            A, 1, use_xq8 ? (const gxi::BlockQ8_1*)P.x_q8 : nullptr, P.mixed, P.qg, P.kv, s);
        if (v04_qkv_rc == 1) {
            if (!gx::v04::w2::launch_v04_i8mat_wmma(
                    A.qg8, use_xq8 ? (const gxi::BlockQ8_1*)P.x_q8 : nullptr, P.mixed,
                    P.qg, kQsaQLoc, kEmbd, kQsaQLoc, 1, s) &&
                !(tq8x(A.qg8, P, P.qg, kQsaQLoc, kEmbd, s) ||
                  tq8(A.qg8, P.mixed, P.qg, kQsaQLoc, kEmbd, s, "attn_q") ||
                  tq4(A.qg_q4, P.mixed, P.qg, kQsaQLoc, kEmbd, s, "attn_q"))) {
                tq(A.t_qg, A.qg, P.mixed, P.qg, kQsaQLoc, kEmbd, s, "attn_q");
            }
            v04_qkv_rc = 2;
        }
        if (v04_qkv_rc > 0) GXH(hipGetLastError());
    }
    if (v04_qkv_rc == 0 && t2_qkv) {
        if (use_xq8 && (s50_fast::s50_mask<gx::ActiveSpec>() & 2) &&
            A.qg8.dm16 == 10 && A.k8.dm16 == 10 && A.v8.dm16 == 10)
            s50_fast::k_qsa_qkv_q8h_s50<gx::ActiveSpec><<<(kQsaQLoc + 2 * kLocKvHeads * kHeadDim) / 8, 256, 0, s>>>(P);
        else if (use_xq8)
            k_qsa_qkv_fused<true><<<(kQsaQLoc + 2 * kLocKvHeads * kHeadDim) / 8, 256, 0, s>>>(P);
        else
            k_qsa_qkv_fused<false><<<(kQsaQLoc + 2 * kLocKvHeads * kHeadDim) / 8, 256, 0, s>>>(P);
        GXH(hipGetLastError());  // CKLAUNCH
    }
    if (v04_qkv_rc == 0 && !t2_qkv) {
    constexpr int kKvW = kLocKvHeads * kHeadDim;
    if (!(tq8x(A.k8, P, P.kv, kKvW, kEmbd, s) ||
          tq8(A.k8, P.mixed, P.kv, kKvW, kEmbd, s, "attn_k")))
        tq(A.t_k, A.k, P.mixed, P.kv, kKvW, kEmbd, s, "attn_k");
    // 44.14 Step 2.3: k_norm_rope + kv_append folded into k_qsa_prep_fused (below).
    // v must be materialised BEFORE the cache append (the oracle order is k -> v -> append);
    // with the append first, the cached v would be one token stale.
    if (!(tq8x(A.v8, P, P.kv + kKvW, kKvW, kEmbd, s) ||
          tq8(A.v8, P.mixed, P.kv + kKvW, kKvW, kEmbd, s, "attn_v")))
        tq(A.t_v, A.v, P.mixed, P.kv + kKvW, kKvW, kEmbd, s, "attn_v");
    // 44.14 Step 2.3: kv_append folded into k_qsa_prep_fused (below).
    if (!(tq8x(A.qg8, P, P.qg, kQsaQLoc, kEmbd, s) ||
          tq8(A.qg8, P.mixed, P.qg, kQsaQLoc, kEmbd, s, "attn_q") ||
          tq4(A.qg_q4, P.mixed, P.qg, kQsaQLoc, kEmbd, s, "attn_q")))
        tq(A.t_qg, A.qg, P.mixed, P.qg, kQsaQLoc, kEmbd, s, "attn_q");
    }
    // 44.14 Step 2.3: one launch does q RMSNorm+RoPE (blocks 0..11) and k RMSNorm+RoPE+cache
    // append (block 12) instead of three launches.
    // Pillar 3 (--kv-dc-box): when opt-in DC-Box is active (!A.idx_on), score roped Q against
    // causal DC-Boxes and feed idx_sel/idx_nsel into KvPagerDev & k_qsa_attn_gqa8_s50.
    if (dc_on) {
        int* dc_sel  = dc_box::sel_ptr(P.rank);
        int* dc_nsel = dc_box::nsel_ptr(P.rank);
        if (P.kv_page_slot != nullptr) {
            dc_box::launch_q_norm_rope_t1<gx::ActiveSpec>(P, s);
            dc_box::launch_select_t1<gx::ActiveSpec>(P, P.qsa_layer, P.qg, P.cur_pos,
                                                     dc_sel, dc_nsel, s);
            gxt3::k_kv_pager_probe<<<1, 256, 0, s>>>(P.kv_pager, P.cur_pos, dc_sel, dc_nsel,
                                                     P.k8, P.v8, P.errflag, P.qsa_layer, 0, 1);
            gxt3::k_kv_pager_wait_install<<<1, 256, 0, s>>>(P.kv_pager, P.k8, P.v8, P.errflag,
                                                            P.qsa_layer);
            dc_box::launch_k_norm_rope_store_t1<gx::ActiveSpec>(P, s);
            dc_box::launch_update_t1<gx::ActiveSpec>(P, P.qsa_layer, P.cur_pos, s);
        } else {
            k_qsa_prep_fused<<<kLocQHeads + kLocKvHeads, 256, 0, s>>>(P);
            dc_box::launch_update_t1<gx::ActiveSpec>(P, P.qsa_layer, P.cur_pos, s);
            dc_box::launch_select_t1<gx::ActiveSpec>(P, P.qsa_layer, P.qg, P.cur_pos,
                                                     dc_sel, dc_nsel, s);
        }
        P.idx_sel  = dc_sel;
        P.idx_nsel = dc_nsel;
        GXH(hipGetLastError());  // CKLAUNCH
    } else {
        if (P.kv_page_slot != nullptr)
            gxt3::k_kv_pager_wait_install<<<1, 256, 0, s>>>(P.kv_pager, P.k8, P.v8, P.errflag,
                                                            P.qsa_layer);
        k_qsa_prep_fused<<<kLocQHeads + kLocKvHeads, 256, 0, s>>>(P);
        GXH(hipGetLastError());  // CKLAUNCH
        if (P.kv_page_slot == nullptr) tp2_idx_step(P, A, s, use_xq8 ? (const void*)P.x_q8 : nullptr);
    }
    {   // 44.13 Step 1: split-KV flash decoding (12 heads x 16 splits = 192 blocks) + merge
        dim3 sq(kLocQHeads, kQsaSplits);
        // §44.30 bit 3: the combine-into-merge atomic finish fuses the second launch.
        if (t2_mask() & 8) {
            // Auto: host-KV (1M) tiers read each K/V cell ONCE per split instead of 12x.
            const int g12 = gqa12_mode();
            // 44.57 Phase 4B-2: keep the 2-tier kernel-choice rule exactly (paged arms have
            // k8h == nullptr, so they take the same split/comb kernel as a fully resident
            // 2-tier run - that is what makes the parity comparison like-for-like).
            if (gx::v04::w2::v04_w2_sub(gx::v04::w2::kW2BitT1) &&
                gx::v04::w2::v04_w2_sub(gx::v04::w2::kW2BitQsaAttn) &&
                gx::v04::w2::launch_v04_qsa_wmma<gx::ActiveSpec>(
                    P, 1, P.qg, P.cur_pos, P.idx_sel, P.idx_nsel, 2056, P.qsa_part,
                    P.attn_o, use_ao_q8 ? (gxi::BlockQ8_1*)P.attn_o_q8 : nullptr, s)) {
                GXH(hipGetLastError());
            } else if (s50_fast::launch_qsa_attn_gqa8_s50<gx::ActiveSpec>(
                    P, 1, P.qg, P.cur_pos, P.idx_sel, P.idx_nsel, 2056, P.qsa_part,
                    P.attn_o, use_ao_q8 ? (gxi::BlockQ8_1*)P.attn_o_q8 : nullptr, s)) {
                GXH(hipGetLastError());
            } else if (w6c_idx::launch_qsa_attn_auto_w6c<gx::ActiveSpec>(P, g12, s)) {
                GXH(hipGetLastError());
            } else if (P.kv_i8 && (g12 == 1 || (g12 < 0 && P.k8h != nullptr))) {
                k_qsa_attn_gqa12_comb<<<dim3((unsigned)kQsaSplits, (unsigned)kLocKvHeads), 256, 0, s>>>(P);
                GXH(hipGetLastError());
            } else if (w4f_prod::w4f_qsa_enabled()) {
                w4f_prod::launch_qsa_attn_split_comb_w4f<gx::ActiveSpec>(P, s);
                GXH(hipGetLastError());
            } else {
                k_qsa_attn_split_comb<<<sq, 256, kQsaTile * (int)sizeof(float), s>>>(P);
                GXH(hipGetLastError());
            }
        } else {
            k_qsa_attn_split<<<sq, 256, kQsaTile * (int)sizeof(float), s>>>(P);
            GXH(hipGetLastError());
            k_qsa_attn_merge<<<kLocQHeads, 256, 0, s>>>(P);
            GXH(hipGetLastError());
        }
    }
    // §49.4 (NV-4): no eager decode flush; dirty committed victims flush in >=64 KiB batches on eviction.
    GXH(hipGetLastError());  // CKLAUNCH
    if (gx::v04::w2::v04_w2_sub(gx::v04::w2::kW2BitT1) &&
        gx::v04::w2::v04_w2_sub(gx::v04::w2::kW2BitOutProj) && !tq8_off("attn_output") &&
        gx::v04::w2::launch_v04_i8mat_wmma(
            A.aout8, use_ao_q8 ? (const gxi::BlockQ8_1*)P.attn_o_q8 : nullptr,
            P.attn_o, P.block_out, kEmbd, kQsaOutKLoc, kEmbd, 1, s)) {
        GXH(hipGetLastError());
        return false;
    }
    if (fuse_ar && use_ao_q8 && !tq8_off("attn_output") &&
        (s50_fast::s50_mask<gx::ActiveSpec>() & 2) && A.aout8.dm16 == 10 &&
        s50_fast::launch_gemv_q8h_l1_ar_s50(P, A.aout8, (const gxi::BlockQ8_1*)P.attn_o_q8, kQsaOutKLoc, s)) {
        GXH(hipGetLastError());
        return true;
    }
    if (fuse_ar && use_ao_q8 && !tq8_off("attn_output") &&
        launch_gemv_sdot4_l1_ar(P, A.aout8, P.attn_o_q8, kQsaOutKLoc, s)) {
        GXH(hipGetLastError());  // CKLAUNCH
        return true;
    }
    if (!(tq8(A.aout8, P.attn_o, P.block_out, kEmbd, kQsaOutKLoc, s, "attn_output",
              use_ao_q8 ? (const void*)P.attn_o_q8 : nullptr) ||
          tq4(A.aout_q4, P.attn_o, P.block_out, kEmbd, kQsaOutKLoc, s, "attn_output")))
        tq(A.t_aout, A.aout, P.attn_o, P.block_out, kEmbd, kQsaOutKLoc, s, "attn_output");
    GXH(hipGetLastError());
    return false;
}

// 44.14 Step 2.2: fused shared-expert gate+up+SwiGLU.  Returns false (launching nothing) when the
// I8SoA/N4SoA blobs are absent, i.e. outside --mode sdot4.
static inline bool tq8_swiglu(const I8Mat& g, const I8Mat& u, const float* x, float* out, int64_t M,
                              int64_t K, hipStream_t s) {
    if (!g.q || !g.dm || !u.q || !u.dm) return false;
    if (g.dm16 != u.dm16) return false;
    if (std::getenv("GX_NOFUSESHEXP")) return false;
    if (g.dm16 == 3) return false;   // 44.14: Q2SoA compact blobs fall back to the unfused path
    if (g.dm16 >= 4) return false;   // §44.32: compact blobs use the unfused tq8 path
    const size_t smem = (size_t)(K >> 5) * sizeof(gxi::BlockQ8_1);
    const int blocks = (int)((M + 7) / 8);
    if (g.dm16 == 2)
        k_gemv_swiglu_n4<<<blocks, 256, smem, s>>>((const uint8_t*)g.q, g.dm, (const uint8_t*)u.q,
                                                   u.dm, x, out, M, K);
    else if (g.dm16 == 1)
        k_gemv_swiglu_i8<1><<<blocks, 256, smem, s>>>(g.q, g.dm, u.q, u.dm, x, out, M, K);
    else
        k_gemv_swiglu_i8<0><<<blocks, 256, smem, s>>>(g.q, g.dm, u.q, u.dm, x, out, M, K);
    GXH(hipGetLastError());
    return true;
}

// 44.14 Step 2.2b: sh_down + k_moe_combine in one launch (returns false when no blob).
static inline bool tq8_comb(const I8Mat& m, const float* x, float* out, const float* routed,
                            const float* sh_gate, int64_t M, int64_t K, hipStream_t s) {
    if (!m.q || !m.dm) return false;
    if (std::getenv("GX_NOFUSESHEXP")) return false;
    if (m.dm16 == 3) return false;   // 44.14: Q2SoA compact blobs fall back to the unfused path
    if (m.dm16 >= 4) return false;   // §44.32: compact blobs use the unfused tq8 path
    const size_t smem = (size_t)(K >> 5) * sizeof(gxi::BlockQ8_1);
    const int blocks = (int)((M + 7) / 8);
    if (m.dm16 == 2)
        k_gemv_comb_n4<<<blocks, 256, smem, s>>>((const uint8_t*)m.q, m.dm, x, out, routed, sh_gate,
                                                 M, K);
    else if (m.dm16 == 1)
        k_gemv_comb_i8<1><<<blocks, 256, smem, s>>>(m.q, m.dm, x, out, routed, sh_gate, M, K);
    else
        k_gemv_comb_i8<0><<<blocks, 256, smem, s>>>(m.q, m.dm, x, out, routed, sh_gate, M, K);
    GXH(hipGetLastError());
    return true;
}

template <typename Spec = gx::ActiveSpec>
inline bool tp2_moe(Args& P, const LayerAddr& A, hipStream_t s, bool fuse_ar = false,
                    int L_idx = -1, bool mixed_prewritten = false) {
    if constexpr (Spec::kFamily != gx::ModelFamily::kQwen4) {
        (void)P; (void)A; (void)s; (void)fuse_ar; (void)L_idx; (void)mixed_prewritten;
        return false;
    } else {
    const bool use_xq8 = (gx::s2_mask() & 2) && P.x_q8 && (t2_mask() & 2) &&
                         (P.hc_quant == 8 || P.hc_quant == 4) && !xq8_enabled() &&
                         A.hcd8[1].dm16 != 12 && A.hcu8[1].dm16 != 12;  // 44.43: W4 HC writes no P.x_q8
    // Phase 4 Wave 4B: Persistent claim/done MoE mini-megakernel (router + sh_gu + cpu_dispatch +
    // routed_gu + routed_down + sh_down + cpu_wait_add + FUSE_AR in ONE launch; GX_W4B_MOE=0 reverts).
    {
        static const char* moe_lean_k3_chk = std::getenv("GX_MOE_LEAN");
        const bool lean_off =
            !(moe_lean_k3_chk && moe_lean_k3_chk[0] >= '1' && moe_lean_k3_chk[0] <= '3');
        if (use_xq8 && lean_off && (t2_mask() & 16) && A.router8.q &&
            !(gx::v04::w2::v04_w2_sub(gx::v04::w2::kW2BitT1) &&
              gx::v04::w2::v04_w2_sub(gx::v04::w2::kW2BitMoeDense)) &&
            !gx::v04::w3::v04_w3_for_t(1) &&
            !gx::v03_moe::early_ar_eligible_t1<gx::ActiveSpec>(P, A, fuse_ar, L_idx) &&
            A.shg8.q && A.shu8.q && A.shd8.q &&
            A.shg8.dm16 != 12 && A.shu8.dm16 != 12 && A.shd8.dm16 != 12 &&
            !std::getenv("GX_NOFUSESHEXP")) {
            const bool cpu_moe_k3 = cpu_moe_layer_on(P, A, L_idx);
            const bool k3_fuse_ar = fuse_ar && !P.hc_defer && (gx::ActiveSpec::kTP > 1) &&
                                    (gx::ActiveSpec::kArGroups == 4);
            if (k3_moe::launch_moe_k3<gx::ActiveSpec>(A, P, s, k3_fuse_ar,
                                                      cpu_moe_k3 ? L_idx : -1)) {
                GXH(hipGetLastError());  // CKLAUNCH
                return k3_fuse_ar;
            }
        }
    }
    bool router_did_sh_outer = false;
    if (A.router8.q) {
        // 44.12: barrier-free router -- one sdot4 Q8_0 GEMV (512x2560) + one 1-block tail.
        bool& router_did_sh = router_did_sh_outer;
        if (gx::ActiveSpec::kNExperts == 512 &&
            gx::v04::w2::v04_w2_sub(gx::v04::w2::kW2BitT1) &&
            gx::v04::w2::v04_w2_sub(gx::v04::w2::kW2BitMoeDense) &&
            gx::v04::w2::launch_v04_i8mat_wmma(
                A.router8, use_xq8 ? (const gxi::BlockQ8_1*)P.x_q8 : nullptr, P.mixed,
                P.router_logits, kExperts, kEmbd, kExperts, 1, s)) {
            k_router_tail<<<1, 256, 0, s>>>(P);
            GXH(hipGetLastError());
        } else if (t2_mask() & 16) {
            const char* mle = std::getenv("GX_MOE_LEAN");
            const bool no_lean = !(mle && mle[0] >= '1' && mle[0] <= '3');
            const bool cpu_moe_p = cpu_moe_layer_on(P, A, L_idx);
            const bool do_fuse_ar_p = fuse_ar && (!cpu_moe_p || gx::ActiveSpec::kTP == 1);
            const bool ar_ok_p = !do_fuse_ar_p || ((P.s4_mask & 2) && !P.ar_old && !P.ar_warm_peer);
            const bool s50_can_sh = no_lean && ar_ok_p;
            if (s50_fast::launch_router_t1_s50<gx::ActiveSpec>(P, A, use_xq8, s50_can_sh, s, &router_did_sh)) {
                /* handled by §50.1 fused Router + sharded shexp GU + sh_h_q8 */
            } else if (use_xq8)
                k_router_sdot4_fused<true><<<grd(kExperts, 8), 256, 0, s>>>(P);
            else
                k_router_sdot4_fused<false><<<grd(kExperts, 8), 256, 0, s>>>(P);
            GXH(hipGetLastError());  // CKLAUNCH
        } else {
        gxi::gemv_i8soa(A.router8.q, A.router8.dm16, 1, P.mixed, P.router_logits, kExperts, kEmbd, 0, s);
        GXH(hipGetLastError());  // CKLAUNCH
        k_router_tail<<<1, 256, 0, s>>>(P);
        GXH(hipGetLastError());  // CKLAUNCH
        }
    } else {
        // §44.9 fused: router gemv + shared-expert gate scalar + top-10 in ONE co-resident grid.
        k_router_fused<<<grd(kExperts, 8), 256, 0, s>>>(P);
        GXH(hipGetLastError());  // CKLAUNCH
    }
    // §44.30 bit 4: routed gate/up + shared-expert gate/up/SwiGLU in ONE launch, then routed
    // down + shared down + combine in ONE launch (the extra grid.y slot is the shared expert).
    // §45.2: cold routed experts (ex_loc[li] < 0) are peeled out of P.local_e/P.lw here and
    // handed to the 7800X3D pool, which then runs fully overlapped with the kernels below.
    const bool cpu_moe_on = cpu_moe_layer_on(P, A, L_idx);
    const bool v03_ear = gx::v03_moe::early_ar_eligible_t1<gx::ActiveSpec>(P, A, fuse_ar, L_idx);
    if (cpu_moe_on) {
        gx::cpumoe::k_cpu_moe_dispatch_t1<<<1, 256, 0, s>>>(
            P.cpu_moe, P.mixed, P.local_e, P.lw, P.n_local, A.ex_loc, A.ex_hits, A.ex_miss, L_idx,
            mixed_prewritten ? 1 : 0);
        GXH(hipGetLastError());  // CKLAUNCH
    }
    // §45.2: the producer-folded AR must be disabled for this call so k_ar runs AFTER the cold
    // partial has been added (otherwise the peer would reduce a partial missing its cold experts).
    const bool do_fuse_ar = fuse_ar && !cpu_moe_on && !v03_ear;
    // §45.9/45.10: the lean decode MoE is OPT-IN. GX_MOE_LEAN selects a temporary bisect mode
    // used to localise the 0.9887 numerics bug: 1 = both lean, 2 = gu lean + down old,
    // 3 = gu old + down lean. Unset = verbatim old path (the shipped default).
    static const char* moe_lean_env = std::getenv("GX_MOE_LEAN");
    static const int moe_lean_mode =
        (moe_lean_env != nullptr && moe_lean_env[0] >= '1' && moe_lean_env[0] <= '3')
            ? (int)(moe_lean_env[0] - '0')
            : 0;
    const bool lean_gu = (moe_lean_mode == 1 || moe_lean_mode == 2);
    const bool lean_down = (moe_lean_mode == 1 || moe_lean_mode == 3);
    if (!(gx::v04::w2::v04_w2_sub(gx::v04::w2::kW2BitT1) &&
          gx::v04::w2::v04_w2_sub(gx::v04::w2::kW2BitMoeDense)) &&
        !gx::v04::w3::v04_w3_for_t(1) &&
        (t2_mask() & 16) && A.shg8.q && A.shu8.q && A.shd8.q &&
        A.shg8.dm16 != 12 && A.shu8.dm16 != 12 && A.shd8.dm16 != 12 &&   // 44.41b
        !std::getenv("GX_NOFUSESHEXP")) {
        bool s50_did_hcw = false;
        if (A.ex_gb) {
            const bool s50_fuse_ar = do_fuse_ar || (gx::ActiveSpec::kTP == 1 && fuse_ar && !v03_ear);
            if (!lean_gu && !lean_down &&
                s50_fast::launch_moe_t1_s50<gx::ActiveSpec>(A, P, use_xq8, s50_fuse_ar, router_did_sh_outer, s)) {
                s50_did_hcw = s50_fuse_ar;
                /* handled by §50.1 Pass 3 rev3 Q8_GU + FP32 Down + sharded shexp + Win-Only AR */
            } else {
            if (!lean_gu) {
                if (use_xq8)
                    k_moe_gu_plus_sh<1, true><<<dim3((kFfn + 7) / 8, kTopK + 1), 256, 0, s>>>(P);
                else
                    k_moe_gu_plus_sh<1, false><<<dim3((kFfn + 7) / 8, kTopK + 1), 256, 0, s>>>(P);
            } else if (use_xq8) {
                lean_moe::launch_moe_gu_plus_sh_lean<true>(A, P, s);
            } else {
                lean_moe::launch_moe_gu_plus_sh_lean<false>(A, P, s);
            }
            GXH(hipGetLastError());  // CKLAUNCH
            if (!lean_down) {
                if (do_fuse_ar)
                    k_moe_down_plus_sh<1, true><<<grd(kEmbd, 8), 256, 0, s>>>(P);
                else
                    k_moe_down_plus_sh<1><<<grd(kEmbd, 8), 256, 0, s>>>(P);
            } else if (do_fuse_ar) {
                lean_moe::launch_moe_down_plus_sh_lean<true>(A, P, s);
            } else {
                lean_moe::launch_moe_down_plus_sh_lean<false>(A, P, s);
            }
            }
        } else {
            if (!lean_gu) {
                if (use_xq8)
                    k_moe_gu_plus_sh<0, true><<<dim3((kFfn + 7) / 8, kTopK + 1), 256, 0, s>>>(P);
                else
                    k_moe_gu_plus_sh<0, false><<<dim3((kFfn + 7) / 8, kTopK + 1), 256, 0, s>>>(P);
            } else if (use_xq8) {
                lean_moe::launch_moe_gu_plus_sh_lean<true>(A, P, s);
            } else {
                lean_moe::launch_moe_gu_plus_sh_lean<false>(A, P, s);
            }
            GXH(hipGetLastError());  // CKLAUNCH
            if (!lean_down) {
                if (do_fuse_ar)
                    k_moe_down_plus_sh<0, true><<<grd(kEmbd, 8), 256, 0, s>>>(P);
                else
                    k_moe_down_plus_sh<0><<<grd(kEmbd, 8), 256, 0, s>>>(P);
            } else if (do_fuse_ar) {
                lean_moe::launch_moe_down_plus_sh_lean<true>(A, P, s);
            } else {
                lean_moe::launch_moe_down_plus_sh_lean<false>(A, P, s);
            }
        }
        GXH(hipGetLastError());  // CKLAUNCH
        // §45.2 + Stage 6.5: fold Tier-2/3/4 cold partial into routed/block_out, then run k_ar.
        if (v03_ear) {
            return gx::v03_moe::run_early_ar_and_lookahead_t1<gx::ActiveSpec>(
                P, A, L_idx, cpu_moe_on, use_xq8, s);
        }
        if (cpu_moe_on) {
            if (gx::v03_moe::moe_look_enabled()) {
                gx::v03_moe::launch_lookahead_horizon<gx::ActiveSpec>(
                    P, P.mixed, use_xq8 ? static_cast<const gxi::BlockQ8_1*>(P.x_q8) : nullptr, 1, L_idx, s);
            }
            if (nvme_moe_layer_on(P, L_idx)) {
                gx::cpumoe::k_cpu_moe_wait_only<<<1, 32, 0, s>>>(P.cpu_moe, P.errflag);
                GXH(hipGetLastError());  // CKLAUNCH
                auto* cr = P.cpu_moe.ring;
                gx::nvmemoe::launch_t4_moe((int)A.ex_gt, (int)A.ex_ut, (int)A.ex_dt,
                                           cr->t4_ring, cr->t4_vram_uc, cr->t4_hbuf, cr->t4_cap,
                                           P.cpu_moe.pending_ep, P.mixed, cr->cold_out[0], 1, s);
                GXH(hipGetLastError());  // CKLAUNCH
            }
            if constexpr (gx::ActiveSpec::kTP == 1) {
                if (fuse_ar) {
                    gx::cpumoe::k_cpu_moe_wait_add_t1<<<1, 256, 0, s>>>(
                        P.cpu_moe, P.routed, P.block_out, P.errflag, P.R, P.inject,
                        s50_did_hcw ? 1 : 0);
                    GXH(hipGetLastError());  // CKLAUNCH
                    return true;
                }
            }
            gx::cpumoe::k_cpu_moe_wait_add_t1<<<1, 256, 0, s>>>(P.cpu_moe, P.routed, P.block_out,
                                                               P.errflag);
            GXH(hipGetLastError());  // CKLAUNCH
            return false;
        }
        return fuse_ar;
    }
    // §44.15: native IQ experts decode their own blocks; Q2_0 keeps the Q2SoA kernels.
    bool v04_moe_t1_done = false;
    if (gx::v04::w3::v04_w3_for_t(1)) {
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
        v04_moe_t1_done = gx::v04::w3::launch_v04_moe_t1_wmma<gx::ActiveSpec>(
            (int)A.ex_gt, (int)A.ex_ut, (int)A.ex_dt, D,
            P.mixed, use_xq8 ? (const gxi::BlockQ8_1*)P.x_q8 : nullptr,
            P.local_e, P.lw, P.n_local, P.hbuf, nullptr, P.routed, s);
        if (v04_moe_t1_done) GXH(hipGetLastError());
    }
    if (!v04_moe_t1_done) {
    if (A.ex_gb) {
        k_moe_gu_iqn<<<dim3((kFfn + 7) / 8, kTopK), 256, 0, s>>>(P);
        GXH(hipGetLastError());  // CKLAUNCH
        k_moe_down_iqn<<<grd(kEmbd, 8), 256, 0, s>>>(P);
        GXH(hipGetLastError());  // CKLAUNCH
    } else {
        k_moe_gu1<<<dim3((kFfn + 7) / 8, kTopK), 256, 0, s>>>(P);
        GXH(hipGetLastError());  // CKLAUNCH
        k_moe_down1<<<grd(kEmbd, 8), 256, 0, s>>>(P);
        GXH(hipGetLastError());  // CKLAUNCH
    }
    }
    // shared expert (replicated): gate -> sh_h, up -> hbuf scratch (free after k_moe_down)
    // §44.10: REVERTED - the fused version is numerically different from the split-K reference
    // order that the oracle taps were taken with, and it flipped the 3rd greedy token while buying
    // only 0.10 ms.  Kept as a comment for the record.
    // 44.14 Step 2.2: gate + up + SwiGLU in one launch (was gate, up, k_sh_mul = 3 nodes/layer).
    bool v04_sh_done = false;
    if (gx::v04::w2::v04_w2_sub(gx::v04::w2::kW2BitT1) &&
        gx::v04::w2::v04_w2_sub(gx::v04::w2::kW2BitMoeDense) &&
        gx::v04::w2::launch_v04_sh_gu_swiglu_q8_wmma<gx::ActiveSpec>(
            A.shg8, A.shu8, use_xq8 ? (const gxi::BlockQ8_1*)P.x_q8 : nullptr, P.mixed,
            P.sh_h, (gxi::BlockQ8_1*)P.hbuf, kFfn, kFfn, 1, s)) {
        if (gx::v04::w2::launch_v04_i8mat_wmma(
                A.shd8, (const gxi::BlockQ8_1*)P.hbuf, P.sh_h, P.sh_out, kEmbd, kFfn, kEmbd, 1, s)) {
            k_moe_combine<<<grd(kEmbd, 256), 256, 0, s>>>(P);
            GXH(hipGetLastError());
            v04_sh_done = true;
        }
    }
    if (!v04_sh_done) {
    if (!tq8_swiglu(A.shg8, A.shu8, P.mixed, P.sh_h, kFfn, kEmbd, s)) {
        if (!(tq8x(A.shg8, P, P.sh_h, kFfn, kEmbd, s) ||
              tq8(A.shg8, P.mixed, P.sh_h, kFfn, kEmbd, s, "sh_gate")))
            tq(A.t_shg, A.sh_gate, P.mixed, P.sh_h, kFfn, kEmbd, s, "sh_gate");
        // §44.9: k_sh_gate folded into k_router_fused (one node less).
        if (!(tq8x(A.shu8, P, P.hbuf, kFfn, kEmbd, s) ||
              tq8(A.shu8, P.mixed, P.hbuf, kFfn, kEmbd, s, "sh_up")))
            tq(A.t_shu, A.sh_up, P.mixed, P.hbuf, kFfn, kEmbd, s, "sh_up");
        k_sh_mul<<<grd(kFfn, 256), 256, 0, s>>>(P);
        GXH(hipGetLastError());  // CKLAUNCH
    }
    // 44.14 Step 2.2b: sh_down GEMV with the shared-expert combine folded in (was 2 nodes/layer).
    if (!tq8_comb(A.shd8, P.sh_h, P.block_out, P.routed, P.sh_gate, kEmbd, kFfn, s)) {
        if (!tq8(A.shd8, P.sh_h, P.sh_out, kEmbd, kFfn, s, "sh_down"))
            tq(A.t_shd, A.sh_down, P.sh_h, P.sh_out, kEmbd, kFfn, s, "sh_down");
        k_moe_combine<<<grd(kEmbd, 256), 256, 0, s>>>(P);
        GXH(hipGetLastError());  // CKLAUNCH
    }
    }
    GXH(hipGetLastError());  // CKLAUNCH
    // §45.2 + Stage 6.5: same cold-partial fold on the unfused shared-expert path.
    if (cpu_moe_on) {
        if (nvme_moe_layer_on(P, L_idx)) {
            gx::cpumoe::k_cpu_moe_wait_only<<<1, 32, 0, s>>>(P.cpu_moe, P.errflag);
            GXH(hipGetLastError());  // CKLAUNCH
            auto* cr = P.cpu_moe.ring;
            gx::nvmemoe::launch_t4_moe((int)A.ex_gt, (int)A.ex_ut, (int)A.ex_dt,
                                       cr->t4_ring, cr->t4_vram_uc, cr->t4_hbuf, cr->t4_cap,
                                       P.cpu_moe.pending_ep, P.mixed, cr->cold_out[0], 1, s);
            GXH(hipGetLastError());  // CKLAUNCH
        }
        gx::cpumoe::k_cpu_moe_wait_add_t1<<<1, 256, 0, s>>>(P.cpu_moe, P.routed, P.block_out,
                                                           P.errflag);
        GXH(hipGetLastError());  // CKLAUNCH
    }
    return false;   // §44.33: no producer-folded AR on the unfused shared-expert path
    }
}

inline void tp2_ple(Args& P, hipStream_t s) {
    if (P.ple_key_dm >= 0) {  // §44.15: Q8_0 key projection via the generic sdot4 GEMV
        gxi::gemv_i8soa((const void*)P.ple_key, P.ple_key_dm, 1, P.ple_emb, P.ple_key_out, kD,
                        kEmbd, 0, s);
        GXH(hipGetLastError());  // CKLAUNCH
    } else {
        k_ple_key<<<grd(kD, 8), 256, 0, s>>>(P);
        GXH(hipGetLastError());  // CKLAUNCH
    }
    k_ple_value<<<grd(kEmbd, 8), 256, 0, s>>>(P);
    GXH(hipGetLastError());  // CKLAUNCH
    k_ple_norm_to<<<kHc, 256, 0, s>>>(P.R, (const float*)P.ple_nq, P.gated);
    GXH(hipGetLastError());  // CKLAUNCH
    k_ple_norm<<<kHc, 256, 0, s>>>(P.ple_key_out, (const float*)P.ple_nk);
    GXH(hipGetLastError());  // CKLAUNCH
    k_ple_score<<<kHc, 256, 0, s>>>(P);
    GXH(hipGetLastError());  // CKLAUNCH
    k_ple_gate<<<1, 32, 0, s>>>(P);
    GXH(hipGetLastError());  // CKLAUNCH
    k_ple_broadcast<<<grd(kD, 256), 256, 0, s>>>(P);
    GXH(hipGetLastError());  // CKLAUNCH
    k_ple_norm_to<<<kHc, 256, 0, s>>>(P.gated, (const float*)P.ple_nc, P.xn);
    GXH(hipGetLastError());  // CKLAUNCH
    k_ple_conv<<<grd(kD, 64), 64, 0, s>>>(P);
    GXH(hipGetLastError());  // CKLAUNCH
    GXH(hipGetLastError());
}
#elif GX_ACTIVE_IS_HY41
inline void tp2_hc_read(Args&, const LayerAddr&, int, hipStream_t, bool = true, float* = nullptr, bool* = nullptr) {}
inline bool tp2_gdn(Args&, const LayerAddr&, hipStream_t, bool = false) { return false; }
inline bool tp2_qsa(Args&, const LayerAddr&, hipStream_t, bool = false) { return false; }
inline bool tp2_moe(Args&, const LayerAddr&, hipStream_t, bool = false, int = 0, bool = false) { return false; }
inline void tp2_ple(Args&, hipStream_t) {}
#endif  // !GX_ACTIVE_IS_GLIMMER15 && !GX_ACTIVE_IS_HY41

// Optional per-layer hook (debug dumps in the un-captured Gate A path).
struct StepHook {
    virtual ~StepHook() {}
    virtual void after_moe_input(Args& P, int L) { (void)P; (void)L; }
    virtual void before_ple(Args& P, int L) { (void)P; (void)L; }
    virtual void after_ple(Args& P, int L) { (void)P; (void)L; }
    virtual void after_hc_read(Args& P, int L, int site) { (void)P; (void)L; (void)site; }
    virtual void after_moe(Args& P, int L) { (void)P; (void)L; }
};

// The step is split at its two peer reductions so the host can enqueue both cards in
// lockstep and drive the exchange between the halves:
//   phase 0: PLE + HC read (attn) + GDN/QSA   -> block_out holds this card's partial
//   phase 1: HC write + HC read (ffn) + MoE   -> block_out holds this card's partial
//   phase 2: HC write
template <typename Spec = gx::ActiveSpec>
inline bool tp2_layer_phase(Args P0, const LayerAddr* lay_dev, const LayerAddr* lay_host,
                            float* conv_base, float* ssm_base, int L, int phase,
                            hipStream_t s, StepHook* hook = nullptr,
                            bool skip_hcw = false, bool fuse_ar = false) {
#if GX_ACTIVE_IS_GLIMMER15
    (void)lay_dev; (void)conv_base; (void)ssm_base; (void)hook; (void)skip_hcw; (void)fuse_ar;
    // Exact lockstep with gx::tp2::kArSlotsB (16) and gx::tp2::kArBatchStride (max(kMaxBatchSlots,16)*kEmbd)
    // in tp2_batch.hip (verified by static_assert in tp2_batch.hip::tp2_layer_phase_b).
    constexpr int kG15ArSlotsB      = 16;
    constexpr int kG15ArMaxT        = (gx::tp2::kMaxBatchSlots > 16) ? gx::tp2::kMaxBatchSlots : 16;
    constexpr int kG15ArBatchStride = kG15ArMaxT * kEmbd;
    return gx::glimmer15::glimmer15_layer_phase<gx::ActiveSpec>(
        P0, lay_host[L], gx::glimmer15::g15_card_rt(P0.rank),
        L, phase, 0, 1, P0.R, P0.df2_tap,
        kG15ArSlotsB, kG15ArBatchStride, s, P0.cur_pos, nullptr);
#elif GX_ACTIVE_IS_HY41
    (void)lay_dev; (void)lay_host; (void)conv_base; (void)ssm_base; (void)hook; (void)skip_hcw; (void)fuse_ar;
    if (phase > 1) return false;
    auto& RT = gx::hy41::hy41_card_rt(P0.rank);
    return gx::hy41::hy41_layer_phase<gx::ActiveSpec>(RT, L, phase, 0, 1, P0.cur_pos, s);
#else
    if constexpr (Spec::kFamily == gx::ModelFamily::kNemoChonk95B) {
        (void)lay_dev; (void)lay_host; (void)conv_base; (void)ssm_base;
        (void)hook; (void)skip_hcw; (void)fuse_ar;
        return gx::nemochonk::nc_forward_phase(
            P0.rank, L, phase, /*T=*/1, P0.cur_pos, 0,
            P0.R, P0.mixed, P0.block_out, /*ms_slot_t=*/nullptr,
            P0.df2_tap, P0.df2_n_taps, P0.df2_tap_entry, s);
    } else if constexpr (Spec::kFamily == gx::ModelFamily::kDeepSeekV41Flash) {
        (void)lay_dev; (void)lay_host; (void)conv_base; (void)ssm_base;
        (void)hook; (void)skip_hcw; (void)fuse_ar;
        return gx::dsv41::dsv41_forward_phase(
            P0.rank, L, phase, /*T=*/1, 0, P0.R, P0.mixed, P0.block_out, s);
    } else {
    cal_state().rank = P0.rank;   // 44.41b: per-(rank, L, site) calibration
    Args P = P0;
    P.lay = lay_dev + L;
    P.conv_st = conv_base + (int64_t)L * kGdnQkvLoc * 4;
    P.ssm_st = P0.gdn_i8 ? ssm_base : (ssm_base + (int64_t)L * kLocVHeads * 128 * 128);
    if (P0.gdn_i8) {
        P.ssm_q8 = P0.ssm_q8 + (int64_t)L * (int64_t)sq_gdn::SqLayout<gx::ActiveSpec>::kQ8LayerU32;
        P.ssm_sc = P0.ssm_sc + (int64_t)L * (int64_t)sq_gdn::SqLayout<gx::ActiveSpec>::kScLayerU16;
    }
    // Each global attention layer owns its own KV cache slot (`global_kv_slot(L)`).
    const int gkv_slot = gx::ActiveSpec::global_kv_slot(L);
    const int64_t ql = (gkv_slot >= 0) ? (int64_t)gkv_slot : 0ll;
    P.qsa_layer = (int)ql;
    P.kc = P0.kc + ql * kKvSlotElems;
    P.vc = P0.vc + ql * kKvSlotElems;
    // §44.22 Phase 4B-1: per-layer int8 KV tiers (one local kv head, two tiers). Only touched when
    // --kv int8 is live, so the fp16 path above stays byte-identical.
    if (P0.kv_i8 && P0.kv_pager.ring != nullptr) {
        // 44.57 Phase 4B-2 + §52.1: one Tier-1 page arena + one full-length scale buffer per QSA layer.
        // While unspilled (1:1 identity-mapped), P.kv_page_slot is nulled so tp2_qsa skips probe/wait
        // and reads P.k8/P.ks linearly with zero pager overhead while preserving P0.kv_max scale stride.
        const int64_t kcs = (int64_t)kv_code_stride(P0.kv_i8);
        const int64_t ksh = (int64_t)kv_sc_halves(P0.kv_i8);
        const int64_t pl = ql * (int64_t)P0.kv_pager.vram_pages * 8 * (int64_t)kLocKvHeads;
        const int64_t sl = ql * (int64_t)P0.kv_max * (int64_t)kLocKvHeads;
        P.k8 = P0.k8_pool + pl * kcs;
        P.v8 = P0.v8_pool + pl * kcs;
        P.ks = P0.ks + sl * ksh;
        P.vs = P0.vs + sl * ksh;
        P.k8h = nullptr; P.v8h = nullptr; P.ksh = nullptr; P.vsh = nullptr;
        P.kv_page_slot = P0.kv_pager_unspilled
                             ? nullptr
                             : (P0.pslot_pool + ql * (int64_t)P0.kv_pager.max_pages);
        P.qsa_layer = (int)ql;
    } else if (P0.kv_i8) {
        const int64_t sl = ql * (int64_t)P0.kv_res * (int64_t)kLocKvHeads;
        const int64_t hl = ql * (int64_t)(P0.kv_max - P0.kv_res) * (int64_t)kLocKvHeads;
        const int64_t kcs = (int64_t)kv_code_stride(P0.kv_i8);
        const int64_t ksh = (int64_t)kv_sc_halves(P0.kv_i8);
        P.k8 = P0.k8 + sl * kcs;
        P.v8 = P0.v8 + sl * kcs;
        P.ks = P0.ks + sl * ksh;
        P.vs = P0.vs + sl * ksh;
        P.k8h = P0.k8h ? P0.k8h + hl * kcs : nullptr;
        P.v8h = P0.v8h ? P0.v8h + hl * kcs : nullptr;
        P.ksh = P0.ksh ? P0.ksh + hl * ksh : nullptr;
        P.vsh = P0.vsh ? P0.vsh + hl * ksh : nullptr;
    }
    // 44.22 Phase 4B-1: per-layer indexer state (one slice per QSA layer slot).
    if (P0.idx_pool != nullptr) {
        const int64_t isl = ql;
        P.idx_pool = P0.idx_pool + isl * (int64_t)(P0.idx_blocks + 1) * 128;
        P.idx_dead = P0.idx_dead + isl * 128;
        P.idx_tail = P0.idx_tail + isl * 3 * 128;
        P.idx_score = P0.idx_score + isl * (int64_t)P0.idx_blocks;
        P.idx_sel = P0.idx_sel + isl * 2056;
        P.idx_nsel = P0.idx_nsel + isl;
        P.idx_qsave = P0.idx_qsave ? P0.idx_qsave + isl * 512 : nullptr;
    }
    const LayerAddr& A = lay_host[L];
    const bool is_qsa = (gkv_slot >= 0);
    if (phase == 0) {
        if (P.rank == 0 && P.df2_tap != nullptr && !P.df2_tap_block_input) {
            for (int ti = 0; ti < P.df2_n_taps; ++ti) {
                if (L == P.df2_tap_entry[ti]) {
                    k_df2_tap_hc_mean_t1<<<grd(kEmbd >> 2, 256), 256, 0, s>>>(
                        P.R, P.df2_tap + (size_t)ti * (size_t)kEmbd);
                    break;
                }
            }
        }
        cal_site(L, 0, P.mixed, kEmbd, s);
        if (L == 1) { if (hook) hook->before_ple(P, L); tp2_ple(P, s); if (hook) hook->after_ple(P, L); }
        tp2_hc_read(P, A, 0, s, hook != nullptr);
        if (P.rank == 0 && P.df2_tap != nullptr && P.df2_tap_block_input) {
            for (int ti = 0; ti < P.df2_n_taps; ++ti) {
                if (L == P.df2_tap_entry[ti]) {
                    k_df2_tap_copy_t1<<<grd(kEmbd >> 2, 256), 256, 0, s>>>(
                        P.mixed, P.df2_tap + (size_t)ti * (size_t)kEmbd);
                    break;
                }
            }
        }
        cal_site(L, 5, P.xn, kD, s);
        cal_site(L, 7, P.lo, kLR, s);
    if (hook) hook->after_hc_read(P, L, 0);
        const bool did_ar = is_qsa ? tp2_qsa(P, A, s, fuse_ar) : tp2_gdn(P, A, s, fuse_ar);
        cal_site(L, 1, P.ssm_o, kGdnGateLoc, s);
        cal_site(L, 2, P.attn_o, kQsaOutKLoc, s);
        return did_ar;
    }
    if (phase == 1) {
        cal_site(L, 3, P.mixed, kEmbd, s);
        // §44.30 bit 0: with skip_hcw the preceding k_ar already folded this write-back in.
        // §45.4: otherwise hand the write-back to the hc_read that immediately follows it, so the
        // 40 KB block_out read and the 40 KB R read happen once inside the norm pass instead of in
        // a separate kernel (GX_HC_POST_OLD=1 restores the old k_hc_write launch).
        if (!skip_hcw) {
            if (hc_post_defer()) {
                P.hc_defer = 1;
            } else {
                k_hc_write<<<grd(kD, 256), 256, 0, s>>>(P);
                GXH(hipGetLastError());  // CKLAUNCH
            }
        }
        const bool cm_on = cpu_moe_layer_on(P, A, L);
        float* host_mixed = (cm_on && !hook && gx::cpumoe::cpu_moe_mirror_enabled())
                                ? P.cpu_moe.ring->mixed_buf[L & 1][0]
                                : nullptr;
        bool mixed_mirrored = false;
        tp2_hc_read(P, A, 1, s, hook != nullptr, host_mixed, &mixed_mirrored);
        cal_site(L, 6, P.xn, kD, s);
        cal_site(L, 8, P.lo, kLR, s);
    if (hook) hook->after_hc_read(P, L, 1);
        if (hook) hook->after_moe_input(P, L);
        const bool did_ar = tp2_moe(P, A, s, fuse_ar, L, mixed_mirrored);
        cal_site(L, 4, P.sh_h, kFfn, s);
        if (hook) hook->after_moe(P, L);
        return did_ar;
    }
    if (skip_hcw) return false;   // §44.30 bit 0: already applied by the second k_ar
    k_hc_write<<<grd(kD, 256), 256, 0, s>>>(P);
    GXH(hipGetLastError());  // CKLAUNCH
    return false;
    }  // else (!kNemoChonk95B)
#endif  // !GX_ACTIVE_IS_GLIMMER15 && !GX_ACTIVE_IS_HY41
}

// Final head: HC read with output_hc_*, no inject, no write-back, no output_norm.
template <typename Spec = gx::ActiveSpec>
inline void tp2_head(Args P, hipStream_t s) {
#if GX_ACTIVE_IS_GLIMMER15
    gx::glimmer15::glimmer15_head_forward<gx::ActiveSpec>(
        P, gx::glimmer15::g15_card_rt(P.rank), P.R, P.logits_loc, 1, s, true);
    GXH(hipGetLastError());
    return;
#elif GX_ACTIVE_IS_HY41
    auto& RT = gx::hy41::hy41_card_rt(P.rank);
    gx::hy41::hy41_head_forward<gx::ActiveSpec>(RT, 1, P.logits_loc, s);
    k_step_end<<<1, 32, 0, s>>>(P);
    GXH(hipGetLastError());
    return;
#else
    if constexpr (Spec::kFamily == gx::ModelFamily::kNemoChonk95B) {
        gx::nemochonk::nc_head_collapse(P.rank, P.R, P.mixed, /*T=*/1, s);
        const auto& NC = gx::nemochonk::nc_ctx(P.rank).h_dev;
        const int rows_loc = (NC.head_row_cnt > 0) ? NC.head_row_cnt : (int)kHeadRowsLoc;
        const int row_off  = (NC.head_row_cnt > 0) ? NC.head_row_off : (P.rank * (int)kHeadRowsLoc);
        gxi::BlockQ8_1* q8s = reinterpret_cast<gxi::BlockQ8_1*>(NC.x_q8_buf ? NC.x_q8_buf : P.x_q8);
        const bool head_ok =
            (P.head_type == gx::kT_BF16)
                ? gx::nemochonk::launch_nc_bf16_gemm(P.head_rows, P.mixed, P.logits_loc,
                                                     rows_loc, kEmbd, /*T=*/1, 0, s)
                : gx::v04::w1::launch_v04_head_wmma(
                      P.head_type, P.head_rows, P.mixed, q8s, P.logits_loc,
                      rows_loc, kEmbd, /*T=*/1, s);
        if (!head_ok) {
            tq(P.head_type, P.head_rows, P.mixed, P.logits_loc, rows_loc, kEmbd, s, "head");
        }
        gx::nemochonk::launch_nc_head_argmax_and_step_end(
            P.logits_loc, rows_loc, row_off, P.rank, P.am_val, P.am_idx, P.cur_pos, P.bp4_greedy, s);
        GXH(hipGetLastError());
        return;
    } else if constexpr (Spec::kFamily == gx::ModelFamily::kDeepSeekV41Flash) {
        // Final collapse via L39 Single-Pass mHC (NO hc_head!) + output_norm(1e-20f) -> lm_head
        const auto& D = gx::dsv41::g_dsv41_host[P.rank & 1];
        if (D.hc_coeffs && D.output_norm) {
            gx::hc4::k_hc4_read_mix_rms<gx::hc4::Hc4Mode::kSinglePassMHC, kEmbd><<<1, 256, 0, s>>>(
                P.R, D.hc_coeffs, D.output_norm, gx::dsv41::kDsv41RmsEps, 1, P.mixed);
        }
        tq(P.head_type, P.head_rows, P.mixed, P.logits_loc, (int)kHeadRowsLoc, kEmbd, s, "head");
        k_head_argmax<<<16, 256, 0, s>>>(P);
        GXH(hipGetLastError());
        k_step_end<<<1, 32, 0, s>>>(P);
        GXH(hipGetLastError());
        return;
    } else {
// ---- final head: HC read with output_hc_*, no inject, no write-back, no out_norm
if ((gx::s1_mask() & 1) && (t2_mask() & 32)) {
    if (w4a_prod::w4e_head_hc_enabled())
        w4a_prod::launch_head_hc_bf16_cd<gx::ActiveSpec>(P, s);
    else
        k_head_hc_bf16_fused<<<head_hc_fused_grid(), 256, 0, s>>>(P);
    GXH(hipGetLastError());  // CKLAUNCH
} else {
k_hc_rms<<<kHc, 256, 0, s>>>(P.R, (const float*)P.o_hc_norm, P.xn, P.rs);
GXH(hipGetLastError());  // CKLAUNCH
gx::gemv_quant(gx::kT_BF16, P.o_hc_down, P.xn, P.lo, kLR, kD, 0, s);
k_silu_scale<<<1, 128, 0, s>>>(P.lo, kLR, 0.25f);
GXH(hipGetLastError());  // CKLAUNCH
gx::gemv_quant(gx::kT_BF16, P.o_hc_up, P.lo, P.gate, kD, kLR, 0, s);
// §44.30 bit 5a: gated -> stream mean -> Q8_K round trip in ONE launch (was 3).
if (t2_mask() & 32) {
    k_head_mix_q8k_1<<<kEmbd / 256, 256, 0, s>>>(P.xn, P.gate, P.mixed);
    GXH(hipGetLastError());  // CKLAUNCH
} else {
k_hc_gated_full<<<grd(kD, 256), 256, 0, s>>>(P);
GXH(hipGetLastError());  // CKLAUNCH
k_hc_mixed_full<<<grd(kEmbd, 256), 256, 0, s>>>(P);
GXH(hipGetLastError());  // CKLAUNCH
    k_q8k_roundtrip<<<(kEmbd + 255) / 256, 256, 0, s>>>(P.mixed, kEmbd);   // one block per 256-elem Q8_K block
GXH(hipGetLastError());  // CKLAUNCH
}
}
if (P.bp4_greedy && P.bp4 && P.bp4->ready && P.head_type == gx::kT_Q8_0 &&
    !gx::v04::w1::v04_w1_enabled()) {
    gx_bp4::launch_bp4_greedy(*P.bp4, P.mixed, P.am_val + P.rank, P.am_idx + P.rank, s,
                              P.rank * (int)kHeadRowsLoc);
    GXH(hipGetLastError());  // CKLAUNCH
} else {
    bool ok_hd = false;
    if (!fast_off("head") && !tq_tag_hit(1, "head")) {
        if (P.head_type == gx::kT_Q6_K && gx::v04::p2::v04_p2_q6k_dpp_enabled() && P.x_q8 != nullptr) {
            ok_hd = gx::v04::p2::launch_v04_p2_q6k_dpp_head(
                P.head_type, P.head_rows, P.mixed, (gxi::BlockQ8_1*)P.x_q8, P.logits_loc,
                kHeadRowsLoc, kEmbd, 1, s);
        }
        if (!ok_hd) {
            ok_hd = gx::v04::w1::launch_v04_head_wmma_spec<gx::ActiveSpec>(
                P.head_type, P.head_rows, P.mixed, (gxi::BlockQ8_1*)P.x_q8, P.logits_loc, 1, s);
        }
        if (!ok_hd && P.head_type == gx::kT_Q6_K) {
            ok_hd = s50_fast::launch_head_q6k_q8_s50<gx::ActiveSpec, 1>(
                P.head_rows, P.mixed, (gxi::BlockQ8_1*)P.x_q8, P.logits_loc, kHeadRowsLoc, s);
        } else if (!ok_hd && P.head_type == gx::kT_Q8_0) {
            ok_hd = s50_fast::launch_head_q8_f32_s50<gx::ActiveSpec, 1>(
                P.head_rows, P.mixed, P.logits_loc, kHeadRowsLoc, s);
        }
    }
    if (!ok_hd) {
        tq(P.head_type, P.head_rows, P.mixed, P.logits_loc, kHeadRowsLoc, kEmbd, s, "head");
    }
    k_head_argmax<<<16, 256, 0, s>>>(P);
    GXH(hipGetLastError());  // CKLAUNCH
}
k_step_end<<<1, 32, 0, s>>>(P);
GXH(hipGetLastError());  // CKLAUNCH
    }  // else (!kNemoChonk95B)
#endif  // !GX_ACTIVE_IS_GLIMMER15 && !GX_ACTIVE_IS_HY41
}

// Local (single-card) step: no peer reduction is performed here.
inline void tp2_step(Args P0, const LayerAddr* lay_dev, const LayerAddr* lay_host,
                     float* conv_base, float* ssm_base,
                     hipStream_t s, int Lbegin = 0, int Lend = gx::ActiveSpec::kLayers, bool do_head = true,
                     StepHook* hook = nullptr) {
    Args P = P0;
    for (int L = Lbegin; L < Lend; ++L) {
        tp2_layer_phase(P, lay_dev, lay_host, conv_base, ssm_base, L, 0, s, hook);
        tp2_layer_phase(P, lay_dev, lay_host, conv_base, ssm_base, L, 1, s, hook);
        tp2_layer_phase(P, lay_dev, lay_host, conv_base, ssm_base, L, 2, s, hook);
    }
    P.lay = lay_dev + (Lend > 0 ? Lend - 1 : 0);
    P.conv_st = conv_base;
    P.ssm_st = ssm_base;
    if (do_head) tp2_head(P, s);
}

}  // namespace tp2
}  // namespace gx
