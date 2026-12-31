// src/prefill/tp2_prefill.hip -- Â§44.24 Phase 4B-3: rocBLAS BF16/F16->F32 WMMA prefill.
//
// Scope: FP16/BF16 baseline prefill ONLY (pure ROCm 10.2, librocblas from core-10.2).  Phase 3
// INT4 mixed precision (iu4 WMMA / SILVERTHRONE32) is deliberately untouched.
//
// This file ships the GEMM infrastructure the whole chunked path rests on:
//   * one reusable per-card BF16 weight tile (<= the tile budget, default 64 MiB) filled by
//     dequantising an already-resident weight blob - weights are never duplicated in VRAM,
//   * y[C][M] = x[C][K] @ W[M][K]^T through rocblas_gemm_ex (bf16 x bf16 -> f32),
//   * `--prefill-gemm-test N`: dequantise layer 0's attention QKV blob, run the GEMM, validate it
//     against the shipped I8SoA GEMV and report the achievable GFLOPS + equivalent prefill rate.
#pragma once
#if GX_ACTIVE_IS_GLIMMER15
#include <algorithm>
#include <chrono>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <unistd.h>
#include <vector>
#include "vision/vis_types.hpp"

namespace prefill {

static inline double pf_now() {
    using namespace std::chrono;
    return duration<double>(steady_clock::now().time_since_epoch()).count();
}

static inline int pf_shexp_test(Engine& E, int reps) {
    (void)E; (void)reps;
    std::printf("prefill shexp test: skipped on dense Muse-Glimmer-1.5\n");
    return 0;
}
static inline int pf_selftest(Engine& E, int reps) {
    (void)E; (void)reps;
    std::printf("prefill selftest: dense Muse-Glimmer-1.5 uses W2 iu8 WMMA chunked prefill\n");
    return 0;
}

namespace pfch {

struct PfMmapLayer {
    const uint8_t* g_ptr = nullptr;
    const uint8_t* u_ptr = nullptr;
    const uint8_t* d_ptr = nullptr;
    int g_fd = -1, u_fd = -1, d_fd = -1;
    int64_t g_off = 0, u_off = 0, d_off = 0;
};

struct PfBorrowSeg {
    void* ptr = nullptr;
    size_t bytes = 0;
};

struct PfDf2Tap {
    __half* dst = nullptr;
    int start = 0;
    int cap = 0;
    int n_taps = 0;
    bool block_input = false;
    int entry[8] = {-1, -1, -1, -1, -1, -1, -1, -1};
};

static PfDf2Tap g_pf_df2_tap{};
static inline void pf_df2_tap_set(__half* dst, int start, int cap, int n_taps,
                                  const int entry[8], bool block_input = false) {
    g_pf_df2_tap.dst = dst;
    g_pf_df2_tap.start = start;
    g_pf_df2_tap.cap = cap;
    g_pf_df2_tap.n_taps = n_taps;
    g_pf_df2_tap.block_input = block_input;
    for (int i = 0; i < 8; ++i) g_pf_df2_tap.entry[i] = entry[i];
}
static inline void pf_df2_tap_clear() { g_pf_df2_tap.dst = nullptr; }

static inline void pf_pread_all(int fd, void* dst, size_t nb, int64_t off) {
    size_t got = 0;
    while (got < nb) {
        const ssize_t n = ::pread(fd, (uint8_t*)dst + got, nb - got, (off_t)(off + (int64_t)got));
        if (n < 0) { if (errno == EINTR) continue; break; }
        if (n == 0) break;
        got += (size_t)n;
    }
}
static inline bool pf_mmap_use_memcpy() { return false; }
static inline void pf_set_ex_host(int, int, int64_t) {}
static inline void pf_set_ex_host_layers(int, const int*, int) {}
static inline void pf_set_ex_cpu_host(int, const void*, const int64_t*, int) {}
static inline void pf_set_ex_cpu_mmap(int, bool, const PfMmapLayer*, const uint16_t*, int) {}
static inline void pf_set_cal(void*) {}
typedef void (*PfBalTap)(int, const int*, int);
static inline void pf_set_bal_tap(PfBalTap) {}
using PfPreAllocCb = void (*)(Engine&);
static inline void pf_set_pre_alloc_cb(PfPreAllocCb) {}
static inline const uint32_t* pf_last_ecnt(int) { return nullptr; }
static inline int pf_get_borrow_segs(int, PfBorrowSeg*, int) { return 0; }
static inline void pf_sync_before_borrow(Engine&) {}
static inline hipStream_t pf_get_dma_stream(int) { return nullptr; }
static inline hipStream_t pf_get_ar_stream(int) { return nullptr; }
static inline void pf_fill_vis_borrow_info(int, gx::vis::PfBorrowInfo& out) { out = gx::vis::PfBorrowInfo{}; }
static inline hipStream_t pf_vis_copy_stream(int) { return nullptr; }
static inline void pf_reclaim_zero(Engine&, int) {}
static inline bool pf_is_preallocated(int) { return true; }
static inline void pf_prealloc(Engine&, int, int = 0, bool = false) {}
static inline int pf_stage_test(Engine&, int) { return 0; }
static inline int pf_loan_selftest(Engine&, void* const[2], const int[2][64],
                                   const int64_t[2][64], const int64_t[2][64], int) { return 0; }
using PfChunkHook = void (*)(Engine&, const int64_t*, int, int, int64_t);
static PfChunkHook g_pf_chunk_hook = nullptr;
static inline void pf_set_chunk_hook(PfChunkHook h) { g_pf_chunk_hook = h; }
static inline const float* pf_chunk_residual_card(Engine& E, int r) {
    (void)E; (void)r;
    return nullptr;
}

__global__ void __launch_bounds__(256, 4)
k_g15_pf_tap_f32_to_f16(const float* __restrict__ src, __half* __restrict__ dst,
                        int64_t src_tok_off, int64_t dst_tok_off, int n_tok, int row_elems) {
    GX_KACQ();
    const int64_t i = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
    const int t = static_cast<int>(blockIdx.y);
    if (t >= n_tok || i >= row_elems) return;
    dst[(dst_tok_off + t) * row_elems + i] = __float2half_rn(src[(src_tok_off + t) * row_elems + i]);
}

// Muse-Glimmer-1.5 dense chunked prefill (tiled T<=128 W2 iu8 WMMA CT=2 + Wave32 Split-KV SWA
// + chunked 16-group FP32 AR + Global NoPE KV/DC-Box + optional DFlash-2 prefill taps).
// Zero MoE/GDN/HC/PLE/Indexer allocations; uses lazily-allocated `RT.pf` scratch so decode
// `BatchSpace::R` (kMaxT=16) and captured decode HIP graph pointers are never overrun or invalidated!
static int pf_chunk_run_at(Engine& E, const int64_t* ids, int n, int chunk, int pos0,
                           double* ms, const gx::vis::VisPrefillView* vis_view = nullptr) {
    (void)chunk; (void)vis_view;
    if (n <= 0) { if (ms) *ms = 0.0; return 0; }
    const double t0 = pf_now();
    constexpr int kE = gx::ActiveSpec::kEmbd;
    constexpr int kMaxPfTile = gx::v04::w2::kV04MaxT;  // 128

    int want_tile = kMaxPfTile;
    if (const char* et = std::getenv("GX_GL15_PF_TILE"); et && *et) {
        const int v = std::atoi(et);
        if (v >= 1 && v <= kMaxPfTile) want_tile = v;
    }
    const auto& rt0 = gx::glimmer15::g15_card_rt(0);
    int kTile = gx::glimmer15::glimmer15_swa_max_safe_tile(
        rt0.kv.swa_ring_cap, rt0.kv.swa_window, want_tile);

    // Lazily allocate prefill-scoped scratch (`T <= kTile`) on each rank; clean fallback to kMaxVerifyT=16 on OOM.
    bool use_pf_scratch = (kTile > gx::ActiveSpec::kMaxVerifyT) && (n > gx::ActiveSpec::kMaxVerifyT);
    if (use_pf_scratch) {
        for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
            if (!gx::glimmer15::g15_card_rt(r).ensure_pf_scratch<gx::ActiveSpec>(E.c[r].dev, kTile)) {
                use_pf_scratch = false;
                break;
            }
        }
        if (!use_pf_scratch) {
            kTile = gx::ActiveSpec::kMaxVerifyT;  // 16 fallback using decode scratch + E.c[r].bs.R
        }
    } else if (kTile > gx::ActiveSpec::kMaxVerifyT) {
        kTile = gx::ActiveSpec::kMaxVerifyT;
    }

    const int64_t rb = gx::row_bytes(E.tok_emb.type, kE);
    // Pinned host embedding staging buffer + per-rank H2D events for overlap without pageable stalls
    float* emb_tile_pin = nullptr;
    std::vector<float> emb_tile_vec;
    float* emb_tile_ptr = nullptr;
    GXH(hipSetDevice(E.c[0].dev));
    if (hipHostMalloc((void**)&emb_tile_pin, (size_t)kTile * (size_t)kE * sizeof(float),
                      hipHostMallocPortable) == hipSuccess) {
        emb_tile_ptr = emb_tile_pin;
    } else {
        (void)hipGetLastError();
        emb_tile_vec.resize((size_t)kTile * (size_t)kE);
        emb_tile_ptr = emb_tile_vec.data();
    }
    hipEvent_t ev_h2d[2] = {nullptr, nullptr};
    bool ev_h2d_recorded[2] = {false, false};
    for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
        GXH(hipSetDevice(E.c[r].dev));
        GXH(hipEventCreateWithFlags(&ev_h2d[r], hipEventDisableTiming));
    }

    // Optional Card-0 FP32 staging buffer for DFlash-2 prefill taps (sized for kTile!)
    float* d_tap_f32 = nullptr;
    const bool want_tap = (g_pf_df2_tap.dst != nullptr && g_pf_df2_tap.n_taps > 0 && g_pf_df2_tap.cap > 0);
    if (want_tap) {
        GXH(hipSetDevice(E.c[0].dev));
        GXH(hipMalloc((void**)&d_tap_f32, (size_t)kTile * (size_t)g_pf_df2_tap.n_taps * (size_t)kE * sizeof(float)));
    }

    const int64_t n_vocab = (E.tok_emb.ne1 > 0) ? E.tok_emb.ne1 : (int64_t)gx::ActiveSpec::kVocab;
    int off = 0;
    while (off < n) {
        const int c = (n - off > kTile) ? kTile : (n - off);
        // Wait for prior tile's H2D copy to finish before overwriting emb_tile_ptr
        for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
            if (ev_h2d_recorded[r]) {
                GXH(hipSetDevice(E.c[r].dev));
                GXH(hipEventSynchronize(ev_h2d[r]));
                ev_h2d_recorded[r] = false;
            }
        }
        for (int t = 0; t < c; ++t) {
            int64_t tok = ids[off + t];
            if (n_vocab > 0 && (tok < 0 || tok >= n_vocab)) {
                tok = ((tok % n_vocab) + n_vocab) % n_vocab;
            }
            gx::dequant_row(E.tok_emb.type, E.tok_emb.p + tok * rb,
                            emb_tile_ptr + (size_t)t * (size_t)kE, kE);
        }
        float* r_buf_card[2] = {nullptr, nullptr};
        for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
            GXH(hipSetDevice(E.c[r].dev));
            auto& RT = gx::glimmer15::g15_card_rt(r);
            r_buf_card[r] = (use_pf_scratch && RT.pf.r_buf != nullptr && RT.pf.max_t >= c)
                ? RT.pf.r_buf : E.c[r].bs.R;
            GXH(hipMemcpyAsync(r_buf_card[r], emb_tile_ptr,
                               (size_t)c * (size_t)kE * sizeof(float),
                               hipMemcpyHostToDevice, E.st[r]));
            GXH(hipEventRecord(ev_h2d[r], E.st[r]));
            ev_h2d_recorded[r] = true;
        }

        const int c_pos0 = pos0 + off;
        const bool tile_has_tap = want_tap &&
            (c_pos0 + c > g_pf_df2_tap.start) && (c_pos0 < g_pf_df2_tap.start + g_pf_df2_tap.cap);

        gx::tp2::Args Ptap = E.c[0].P;
        if (tile_has_tap) {
            Ptap.df2_n_taps = g_pf_df2_tap.n_taps;
            for (int ti = 0; ti < 8; ++ti) Ptap.df2_tap_entry[ti] = g_pf_df2_tap.entry[ti];
        }

        for (int L = 0; L < g_nlayers; ++L) {
            for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
                GXH(hipSetDevice(E.c[r].dev));
                const gx::tp2::Args& Pr = (r == 0 && tile_has_tap) ? Ptap : E.c[r].P;
                float* tap_dst = (r == 0 && tile_has_tap) ? d_tap_f32 : nullptr;
                (void)gx::glimmer15::glimmer15_layer_phase<gx::ActiveSpec>(
                    Pr, E.c[r].lay_h[(size_t)L], gx::glimmer15::g15_card_rt(r),
                    L, 0, c_pos0, c, r_buf_card[r], tap_dst,
                    gx::tp2::kArSlotsB, gx::tp2::kArBatchStride, E.st[r], nullptr, nullptr);
            }
            for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
                GXH(hipSetDevice(E.c[r].dev));
                (void)gx::glimmer15::glimmer15_layer_phase<gx::ActiveSpec>(
                    E.c[r].P, E.c[r].lay_h[(size_t)L], gx::glimmer15::g15_card_rt(r),
                    L, 1, c_pos0, c, r_buf_card[r], nullptr,
                    gx::tp2::kArSlotsB, gx::tp2::kArBatchStride, E.st[r], nullptr, nullptr);
            }
        }

        if (tile_has_tap) {
            GXH(hipSetDevice(E.c[0].dev));
            const int ov_lo = std::max(c_pos0, g_pf_df2_tap.start);
            const int ov_hi = std::min(c_pos0 + c, g_pf_df2_tap.start + g_pf_df2_tap.cap);
            const int ov_n  = ov_hi - ov_lo;
            if (ov_n > 0) {
                const int row_elems = g_pf_df2_tap.n_taps * kE;
                k_g15_pf_tap_f32_to_f16<<<dim3((unsigned)((row_elems + 255) >> 8), (unsigned)ov_n), 256, 0, E.st[0]>>>(
                    d_tap_f32, g_pf_df2_tap.dst,
                    (int64_t)(ov_lo - c_pos0), (int64_t)(ov_lo - g_pf_df2_tap.start),
                    ov_n, row_elems);
            }
        }

        // Preserve final token residual in E.c[r].P.R for optional head inspection
        if (off + c == n) {
            for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
                GXH(hipSetDevice(E.c[r].dev));
                GXH(hipMemcpyAsync(E.c[r].P.R,
                                   r_buf_card[r] + (size_t)(c - 1) * (size_t)kE,
                                   (size_t)kE * sizeof(float),
                                   hipMemcpyDeviceToDevice, E.st[r]));
            }
        }
        off += c;
    }

    for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
        GXH(hipSetDevice(E.c[r].dev));
        GXH(hipStreamSynchronize(E.st[r]));
        if (ev_h2d[r]) GXH(hipEventDestroy(ev_h2d[r]));
    }
    if (emb_tile_pin) {
        GXH(hipSetDevice(E.c[0].dev));
        GXH(hipHostFree(emb_tile_pin));
    }
    if (d_tap_f32) {
        GXH(hipSetDevice(E.c[0].dev));
        GXH(hipFree(d_tap_f32));
    }
    if (pos0 >= 0) {
        E.hist.resize((size_t)pos0);
        for (int i = 0; i < n; ++i) E.hist.push_back(ids[i]);
    }
    set_pos(E, pos0 + n);
    if (ms) *ms = (pf_now() - t0) * 1000.0;
    return 0;
}

static int pf_chunk_run(Engine& E, const int64_t* ids, int n, int chunk, double* ms,
                        const gx::vis::VisPrefillView* vis_view = nullptr) {
    return pf_chunk_run_at(E, ids, n, chunk, 0, ms, vis_view);
}

}  // namespace pfch

using pfch::pf_fill_vis_borrow_info;
using pfch::pf_vis_copy_stream;

static int pf_chunk_run(Engine& E, const int64_t* ids, int n, int chunk, double* ms) {
    return pfch::pf_chunk_run(E, ids, n, chunk, ms, nullptr);
}
static int pf_stage_test(Engine& E, int reps) { return pfch::pf_stage_test(E, reps); }

}  // namespace prefill
#elif GX_ACTIVE_IS_HY41
#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <unistd.h>
#include <vector>
#include "vision/vis_types.hpp"

namespace prefill {

static inline double pf_now() {
    using namespace std::chrono;
    return duration<double>(steady_clock::now().time_since_epoch()).count();
}

static inline int pf_shexp_test(Engine& E, int reps) {
    (void)E; (void)reps;
    std::printf("prefill shexp test: Hy4.1-Flash uses hy41_forward chunked prefill\n");
    return 0;
}
static inline int pf_selftest(Engine& E, int reps) {
    (void)E; (void)reps;
    return gx::hy41::hy41_run_selftest<gx::ActiveSpec>(E.c[0].dev);
}

namespace pfch {

struct PfMmapLayer {
    const uint8_t* g_ptr = nullptr;
    const uint8_t* u_ptr = nullptr;
    const uint8_t* d_ptr = nullptr;
    int g_fd = -1, u_fd = -1, d_fd = -1;
    int64_t g_off = 0, u_off = 0, d_off = 0;
};

struct PfBorrowSeg {
    void* ptr = nullptr;
    size_t bytes = 0;
};

struct PfDf2Tap {
    __half* dst = nullptr;
    int start = 0;
    int cap = 0;
    int n_taps = 0;
    bool block_input = false;
    int entry[8] = {-1, -1, -1, -1, -1, -1, -1, -1};
};

static PfDf2Tap g_pf_df2_tap{};
static inline void pf_df2_tap_set(__half* dst, int start, int cap, int n_taps,
                                  const int entry[8], bool block_input = false) {
    g_pf_df2_tap.dst = dst;
    g_pf_df2_tap.start = start;
    g_pf_df2_tap.cap = cap;
    g_pf_df2_tap.n_taps = n_taps;
    g_pf_df2_tap.block_input = block_input;
    for (int i = 0; i < 8; ++i) g_pf_df2_tap.entry[i] = entry[i];
}
static inline void pf_df2_tap_clear() { g_pf_df2_tap.dst = nullptr; }

static inline void pf_pread_all(int fd, void* dst, size_t nb, int64_t off) {
    size_t got = 0;
    while (got < nb) {
        const ssize_t n = ::pread(fd, (uint8_t*)dst + got, nb - got, (off_t)(off + (int64_t)got));
        if (n < 0) { if (errno == EINTR) continue; break; }
        if (n == 0) break;
        got += (size_t)n;
    }
}
static inline bool pf_mmap_use_memcpy() { return false; }
static inline void pf_set_ex_host(int, int, int64_t) {}
static inline void pf_set_ex_host_layers(int, const int*, int) {}
static inline void pf_set_ex_cpu_host(int, const void*, const int64_t*, int) {}
static inline void pf_set_ex_cpu_mmap(int, bool, const PfMmapLayer*, const uint16_t*, int) {}
static inline void pf_set_cal(void*) {}
typedef void (*PfBalTap)(int, const int*, int);
static inline void pf_set_bal_tap(PfBalTap) {}
using PfPreAllocCb = void (*)(Engine&);
static inline void pf_set_pre_alloc_cb(PfPreAllocCb) {}
static inline const uint32_t* pf_last_ecnt(int) { return nullptr; }
static inline int pf_get_borrow_segs(int, PfBorrowSeg*, int) { return 0; }
static inline void pf_sync_before_borrow(Engine&) {}
static inline hipStream_t pf_get_dma_stream(int) { return nullptr; }
static inline hipStream_t pf_get_ar_stream(int) { return nullptr; }
static inline void pf_fill_vis_borrow_info(int, gx::vis::PfBorrowInfo& out) { out = gx::vis::PfBorrowInfo{}; }
static inline hipStream_t pf_vis_copy_stream(int) { return nullptr; }
static inline void pf_reclaim_zero(Engine&, int) {}
static inline bool pf_is_preallocated(int) { return true; }
static inline void pf_prealloc(Engine&, int, int = 0, bool = false) {}
static inline int pf_stage_test(Engine& E, int) {
    return gx::hy41::hy41_run_selftest<gx::ActiveSpec>(E.c[0].dev);
}
static inline int pf_loan_selftest(Engine&, void* const[2], const int[2][64],
                                   const int64_t[2][64], const int64_t[2][64], int) { return 0; }
using PfChunkHook = void (*)(Engine&, const int64_t*, int, int, int64_t);
static PfChunkHook g_pf_chunk_hook = nullptr;
static inline void pf_set_chunk_hook(PfChunkHook h) { g_pf_chunk_hook = h; }
static inline const float* pf_chunk_residual_card(Engine& E, int r) {
    (void)E; (void)r;
    return nullptr;
}

// Hy4.1-Flash chunked prefill driver: tiles T <= 16 micro-chunks through hy41_embed_and_prefetch
// (pre-L0 async io_uring Engram prefetch) + 42L hy41_layer_phase (12 Sparse kpool=4 + 30 SWA-512).
static int pf_chunk_run_at(Engine& E, const int64_t* ids, int n, int chunk, int pos0, double* ms,
                           const gx::vis::VisPrefillView* vis_view = nullptr) {
    (void)chunk; (void)vis_view;
    const double t0 = pf_now();
    if (n <= 0) { if (ms) *ms = 0.0; return 0; }
    constexpr int kTile = gx::hy41::kMaxVerifyT;
    std::vector<int32_t> h_hist((size_t)n);
    for (int i = 0; i < n; ++i) h_hist[(size_t)i] = (int32_t)ids[i];

    int32_t* d_toks[2] = {nullptr, nullptr};
    for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
        GXH(hipSetDevice(E.c[r].dev));
        GXH(hipMalloc((void**)&d_toks[r], (size_t)kTile * sizeof(int32_t)));
    }

    int off = 0;
    while (off < n) {
        const int c = (n - off > kTile) ? kTile : (n - off);
        for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
            GXH(hipSetDevice(E.c[r].dev));
            GXH(hipMemcpyAsync(d_toks[r], h_hist.data() + off,
                               (size_t)c * sizeof(int32_t), hipMemcpyHostToDevice, E.st[r]));
            gx::hy41::hy41_embed_and_prefetch<gx::ActiveSpec>(
                gx::hy41::hy41_card_rt(r), d_toks[r],
                h_hist.data(), n, off, pos0 + off, c, nullptr, E.st[r]);
        }
        for (int L = 0; L < g_nlayers; ++L) {
            for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
                GXH(hipSetDevice(E.c[r].dev));
                (void)gx::hy41::hy41_layer_phase<gx::ActiveSpec>(
                    gx::hy41::hy41_card_rt(r), L, 0, pos0 + off, c, nullptr, E.st[r]);
            }
            for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
                GXH(hipSetDevice(E.c[r].dev));
                (void)gx::hy41::hy41_layer_phase<gx::ActiveSpec>(
                    gx::hy41::hy41_card_rt(r), L, 1, pos0 + off, c, nullptr, E.st[r]);
            }
        }
        off += c;
    }

    for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
        GXH(hipSetDevice(E.c[r].dev));
        GXH(hipStreamSynchronize(E.st[r]));
        if (d_toks[r]) (void)hipFree(d_toks[r]);
    }
    if (pos0 >= 0) {
        E.hist.resize((size_t)pos0);
        for (int i = 0; i < n; ++i) E.hist.push_back(ids[i]);
    }
    set_pos(E, pos0 + n);
    if (ms) *ms = (pf_now() - t0) * 1000.0;
    return 0;
}

static int pf_chunk_run(Engine& E, const int64_t* ids, int n, int chunk, double* ms,
                        const gx::vis::VisPrefillView* vis_view = nullptr) {
    return pf_chunk_run_at(E, ids, n, chunk, 0, ms, vis_view);
}

}  // namespace pfch

using pfch::pf_fill_vis_borrow_info;
using pfch::pf_vis_copy_stream;

static int pf_chunk_run(Engine& E, const int64_t* ids, int n, int chunk, double* ms) {
    return pfch::pf_chunk_run(E, ids, n, chunk, ms, nullptr);
}
static int pf_stage_test(Engine& E, int reps) { return pfch::pf_stage_test(E, reps); }

}  // namespace prefill
#else
#include <rocblas/rocblas.h>
#include "kernels/f16_f32_wmma_fast.hip"   // 44.45
#include "prefill/prefill_w6d_fast.hip"    // Roadmap v4 Wave 6D.1 (§48.4a)
#include "prefill/prefill_w6d4_fast.hip"   // Roadmap v4 Wave 6D.4 (§48.4d)
#include "prefill/prefill_moe_h11p.hip"    // Roadmap v4 Wave 6D.4b (§48.4e)
#include "prefill/prefill_dense_w7a.hip"   // Roadmap v4 Wave 7A.2 (§49.2, 0-ULP BK=64 WMMA)
#include "prefill/prefill_qsa_paired_w7a.hip" // Roadmap v4 Wave 7A.2 (§49.2, GQA-8 paired QSA)
#include "loader/ostinato_ep2.hpp"   // Ã‚Â§45.1 CalStats (calibration tap)
#include "prefill/prefill_idx_wmma.hip"     // 44.48: WMMA QSA indexer scoring
#include "prefill/prefill_idx_select_v2.hip"  // 45.7i: exact 2-pass float4 selector
#include "kernels/qsa_exact_prefilter_v055.hip"  // v0.5.5 Track P2: 0-ULP QSA_PREFILTER/QUAD/DPF
#include "prefill/prefill_gdn_flashqla.hip"   // Wave 3B (s46.6): FlashQLA hybrid head-split GDN
#include "prefill/prefill_s503_fast.hip"      // Stage 8 §50.3: 35B prefill overhaul (QFN untouched)
#include "prefill/ple_iouring.hpp"
#include "prefill/prefill_t4_stream_v03.hpp"
#include "prefill/prefill_loan_v055.hpp"
#include "prefill/hipblaslt_table_v055.hpp"
#include "prefill/prefill_nemochonk.hip"   // v0.6.0 Wave N2: Mistral 5 Nano (NemoChonk) chunked prefill
#include "vision/vis_types.hpp"
#include <algorithm>
#include <cerrno>
#include <chrono>
#include <unistd.h>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <atomic>
#include <condition_variable>
#include <mutex>
#include <thread>   // 44.46: parallel host PLE fill
#include <sys/mman.h>   // 45.7k: MAP_SHARED view of the PLE table
#include <sys/stat.h>
#include <cstring>
#include <string>
#include <vector>

namespace prefill {

static inline double pf_now() {
    using namespace std::chrono;
    return duration<double>(steady_clock::now().time_since_epoch()).count();
}

// ---------------------------------------------------------------- BF16 helpers
__device__ __forceinline__ uint16_t pf_f2bf(float v) {
    uint32_t u;
    memcpy(&u, &v, 4);
    u += 0x7fffu + ((u >> 16) & 1u);   // round-to-nearest-even
    return (uint16_t)(u >> 16);
}

// v0.3.5: 3D Interleaved M-RoPE [11, 11, 10] coordinate resolver for prefill Q/K and QSAIndexer.
// Preserves exact 0-ULP arithmetic when pos3d == nullptr && prev_delta == 0 && prev_open.blk < 0.
// Reads fields by value (never takes address of by-value prev_open) to avoid AMDGPUPromoteAlloca.
__device__ __forceinline__ int pf_mrope_pos(
    int logical_pos, int i_pair,
    const gx::vis::MropePos3D* pos3d, int pos3d_base, int n_pos3d,
    int32_t prev_delta, gx::vis::MropeOpenGrp prev_open) {
    if (pos3d && logical_pos >= pos3d_base && logical_pos < pos3d_base + n_pos3d) {
        const gx::vis::MropePos3D p = pos3d[logical_pos - pos3d_base];
        const int ax = gx::vis::mrope_axis_for_pair(i_pair);
        return (ax == 0) ? p.t : ((ax == 1) ? p.h : p.w);
    }
    if (prev_open.blk >= 0 && (logical_pos >> 2) == prev_open.blk && (logical_pos & 3) == 0) {
        const int ax = gx::vis::mrope_axis_for_pair(i_pair);
        return (ax == 0) ? prev_open.pos_t : ((ax == 1) ? prev_open.pos_h : prev_open.pos_w);
    }
    return logical_pos + prev_delta;
}

// I8SoA -> bf16.  The shipped GEMV applies  y = sum_groups ( dm.x * sum(q*x) - dm.y * sum(x) ),
// so the dequantised weight is exactly  w = dm.x*q - dm.y.  Codes are int8 [M][K] row-major and
// dm is float2 [M][K/16] (dm16) or [M][K/32]; the caller passes the dm base.
__global__ void k_pf_i8soa_to_bf16(const int8_t* __restrict__ Wq, const float2* __restrict__ Wdm,
                                   int dm16, __half* __restrict__ Wb, int64_t M, int64_t K,
                                   int to_f16) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= M * K) return;
    const int64_t r = i / K;
    const int64_t c = i - r * K;
    const int64_t per = dm16 ? (K >> 4) : (K >> 5);
    const float2 dm = Wdm[r * per + (dm16 ? (c >> 4) : (c >> 5))];
    const float w = fmaf(dm.x, (float)Wq[i], -dm.y);
    Wb[i] = to_f16 ? __float2half(w) : __ushort_as_half(pf_f2bf(w));
}

__global__ void k_pf_f32_to_bf16(const float* __restrict__ x, __half* __restrict__ xb, int64_t n) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) xb[i] = __ushort_as_half(pf_f2bf(x[i]));
}

// ------------------------------------------------------------------------- state
struct Pf {
    rocblas_handle h = nullptr;
    void* tile = nullptr;        // reusable bf16 weight tile (row-major [M][K])
    size_t tile_bytes = 0;
    bool ready = false;
};

static inline bool pf_init(Pf& P, hipStream_t s, size_t tile_mib = 64) {
    if (P.ready) return true;
    if (rocblas_create_handle(&P.h) != rocblas_status_success) {
        std::printf("prefill: rocblas_create_handle failed\n");
        return false;
    }
    P.tile_bytes = tile_mib << 20;
    if (hipMalloc(&P.tile, P.tile_bytes) != hipSuccess) {
        std::printf("prefill: weight tile of %.0f MiB does not fit\n", (double)tile_mib);
        return false;
    }
    // The GEMM must run on OUR stream, otherwise rocBLAS work lands on the legacy default
    // stream and a hipStreamSynchronize(s) measures nothing (the first timing attempt did
    // exactly that and reported a physically impossible 1.2 PFLOPS).
    if (rocblas_set_stream(P.h, s) != rocblas_status_success) {
        std::printf("prefill: rocblas_set_stream failed\n");
        return false;
    }
    P.ready = true;
    return true;
}

// y[C][M] = x[C][K] @ W[M][K]^T, bf16 in, f32 out.  Column-major algebra:
//   (M x C) col-major  =  op(A)(M x K) * op(B)(K x C)
//   A = W row-major [M][K] == col-major (K x M) with lda = K and op(A) = transpose
//   B = x row-major [C][K] == col-major (K x C) with ldb = K and op(B) = none
//   C = y row-major [C][M] == col-major (M x C) with ldc = M
static inline bool pf_gemm(Pf& P, const __half* Wb, const __half* xb, float* y, int M, int C,
                           int K, hipStream_t s) {
    float alpha = 1.0f, beta = 0.0f;
    rocblas_status st = rocblas_gemm_ex(
        P.h, rocblas_operation_transpose, rocblas_operation_none, M, C, K, &alpha,
        Wb, rocblas_datatype_bf16_r, K,
        xb, rocblas_datatype_bf16_r, K,
        &beta,
        y, rocblas_datatype_f32_r, M,
        y, rocblas_datatype_f32_r, M,
        rocblas_datatype_f32_r, rocblas_gemm_algo_standard, 0, 0);
    if (st != rocblas_status_success) {
        std::printf("prefill: rocblas_gemm_ex(%d,%d,%d) -> %s\n", M, C, K,
                    rocblas_status_to_string(st));
        return false;
    }
    return true;
}

// ------------------------------------------------------------------ f16 helpers (host + device)
static inline float pf_h2f(uint16_t h) {
    const uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    uint32_t e = (h >> 10) & 0x1fu, m = h & 0x3ffu, out;
    if (e == 0) {
        if (m == 0) out = sign;
        else { int ex = -1; do { ++ex; m <<= 1; } while (!(m & 0x400u)); m &= 0x3ffu;
               out = sign | ((uint32_t)(127 - 15 - ex) << 23) | (m << 13); }
    } else if (e == 31) out = sign | 0x7f800000u | (m << 13);
    else out = sign | ((e + 127 - 15) << 23) | (m << 13);
    float f; memcpy(&f, &out, 4); return f;
}
__global__ void k_pf_bf16_to_f16(const __half* __restrict__ src, __half* __restrict__ dst, int64_t n) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __float2half(__uint_as_float((uint32_t)__half_as_ushort(src[i]) << 16));
}
__global__ void k_pf_f32_to_f16(const float* __restrict__ x, __half* __restrict__ xb, int64_t n) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) xb[i] = __float2half(x[i]);
}

// Generic rocBLAS GEMM for the dtype sweep: A is [K x M] accessed transposed (lda = K), B is
// [K x C] (ldb = K), C/D are [M x C] (ldc = M).  Output type may be 32- or 16-bit.
static inline bool pf_gemm_dt(Pf& P, rocblas_datatype at, rocblas_datatype bt, rocblas_datatype ct,
                              rocblas_datatype dt, rocblas_datatype comp, const void* A,
                              const void* B, void* C, int M, int C_, int K, hipStream_t s,
                              uint32_t flags) {
    float alpha = 1.0f, beta = 0.0f;
    rocblas_status st = rocblas_gemm_ex(P.h, rocblas_operation_transpose, rocblas_operation_none, M,
                                        C_, K, &alpha, A, at, K, B, bt, K, &beta, C, ct, M, C, dt, M,
                                        comp, rocblas_gemm_algo_standard, 0, flags);
    if (st != rocblas_status_success) {
        std::printf("prefill: gemm_dt failed -> %s\n", rocblas_status_to_string(st));
        return false;
    }
    return true;
}

// ------------------------------------------------- Â§44.25 production f16 GEMM (dtype winner)
// f16 x f16 -> f16 with rocblas_gemm_flags_fp16_alt_impl measured at 71.9 TFLOPS vs 12.6 fo
// bf16->f32 on the real qkv shape.  Callers convert to f32 at the epilogue.
__global__ void k_pf_swiglu_f16(const __half* __restrict__ g, const __half* __restrict__ u,
                                __half* __restrict__ out, int64_t n) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float gv = __half2float(g[i]);
    out[i] = __float2half(gv * (1.0f / (1.0f + __expf(-gv))) * __half2float(u[i]));
}
__global__ void k_pf_f16_to_f32(const __half* __restrict__ x, float* __restrict__ y, int64_t n) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = __half2float(x[i]);
}
static inline bool pf_to_f16(Pf& P, const float* xd, __half* xb, int64_t n, hipStream_t s) {
    (void)P;
    k_pf_f32_to_f16<<<(unsigned)((n + 255) / 256), 256, 0, s>>>(xd, xb, n);
    return hipGetLastError() == hipSuccess;
}
static inline bool pf_gemm_f16_raw(Pf& P, const __half* A, const __half* B, __half* Cb,
                                  int M, int Cn, int K, hipStream_t s) {
    float alpha = 1.0f, beta = 0.0f;
    rocblas_status st = rocblas_gemm_ex(
        P.h, rocblas_operation_transpose, rocblas_operation_none, M, Cn, K, &alpha,
        A, rocblas_datatype_f16_r, K,
        B, rocblas_datatype_f16_r, K,
        &beta,
        Cb, rocblas_datatype_f16_r, M,
        Cb, rocblas_datatype_f16_r, M,
        rocblas_datatype_f32_r, rocblas_gemm_algo_standard, 0, rocblas_gemm_flags_fp16_alt_impl);
    if (st != rocblas_status_success) {
        std::printf("prefill: pf_gemm_f16(%d,%d,%d) -> %s\n", M, Cn, K, rocblas_status_to_string(st));
        return false;
    }
    return true;
}

static inline bool pf_upload_i8soa(Pf& P, const gx::tp2::I8Mat& W, int M, int K, hipStream_t s,
                                   int to_f16 = 0);

// ------------------------------------------------- Â§44.26 Step 1: shape-keyed dtype dispatch
// Â§44.25 shipped f16 x f16 -> f16 with rocblas_gemm_flags_fp16_alt_impl for every shape.  A
// 3-round, 3-warm-up sweep of every shape this pipeline issues (benchmarks/bench_pf_smallm.hip;
// log in notes Â§44.26) settles the open question from Â§44.25 and changes two of its conclusions:
//
//   1. The 30.1 ms shared-expert call was COLD TENSILE JIT, not a small-M cliff.  The FIRST call
//      on a fresh (shape, dtype) costs 0.05-146 ms (M=640,K=2560,C=16: 145.9 ms f16-alt, 53.0 ms
//      bf16); the steady state of every shape in the model is 0.012-0.83 ms.  So there is no
//      shape to route around -- but each shape must be WARMED ONCE, or the first chunk of a
//      prefill pays the whole JIT bill (this is what pf_warm below is for).
//   2. alt_impl buys nothing: steady state is within noise of the default flags on almost every
//      shape and 1.40x SLOWER on (320,10240,512) (0.1358 vs 0.0972 ms).  Never rely on it.
//   3. bf16 x bf16 -> bf16 (default flags, f32 compute) is the fastest dtype on the wide
//      projections that dominate a chunk: qkv (5120,2560) 0.610 vs 0.691 ms at C=2048 and
//      0.1697 vs 0.1849 at C=512 (86.0 vs 76.0 TFLOPS); qsa qg (6144,2560) 0.2125 vs 0.2331 at
//      C=512; HC down (320,10240) 0.0728 vs 0.0972; router (512,2560) 0.0854 vs 0.1206;
//      ple_key (10240,2560) 0.4053 vs 0.4406; MoE buckets (640,2560,C=16) 0.0116 vs 0.0207.
//      f16 keeps a >8% edge on only three small-C shapes, which stay f16 below.
//
// GX_PF_DT=f16|f16alt|bf16 forces one dtype everywhere for A/B without a rebuild; unset = auto.
struct PfDt {
    rocblas_datatype t;
    uint32_t flags;
    int to_f16;
    const char* name;
};

static inline PfDt pf_dt_f16() { return PfDt{rocblas_datatype_f16_r, 0u, 1, "f16"}; }
static inline PfDt pf_dt_f16alt() {
    return PfDt{rocblas_datatype_f16_r, rocblas_gemm_flags_fp16_alt_impl, 1, "f16alt"};
}
static inline PfDt pf_dt_bf16() { return PfDt{rocblas_datatype_bf16_r, 0u, 0, "bf16"}; }

static inline PfDt pf_pick_dt(int M, int Cn, int K) {
    if (const char* e = std::getenv("GX_PF_DT")) {
        if (!std::strcmp(e, "f16")) return pf_dt_f16();
        if (!std::strcmp(e, "f16alt")) return pf_dt_f16alt();
        if (!std::strcmp(e, "bf16")) return pf_dt_bf16();
    }
    // A NUMERIC gate outranks the throughput sweep that picked the dtype above: bf16 x bf16 ->
    // bf16 is the fastest tile format (86 TFLOPS on qkv) but its 8-bit mantissa only reaches
    // cos 0.846 against the f32 I8SoA GEMV on that same 5120x2560x2048 product, nowhere near the
    // 0.999 parity gate; f16 (11-bit mantissa, f32 accumulate) reaches cos 0.9999937.  So the
    // chunk pipeline is f16 end to end; pf_dt_bf16() stays reachable through GX_PF_DT=bf16 only,
    // for A/B experiments that do not have to pass the gate.
    // Shape exception: alt_impl is 1.40x SLOWER on HC down (320 x 10240 @ C=512), so that one
    // keeps the default flags.
    if (M == gx::tp2::kLR && K == gx::tp2::kD) return pf_dt_f16();
    return pf_dt_f16alt();
}

// Cast one chunk activation buffer [n] f32 -> the dtype the GEMM was told to expect.
static inline bool pf_cast_x(const float* xd, void* xb, int64_t n, const PfDt& dt,
                             hipStream_t s) {
    const unsigned blocks = (unsigned)((n + 255) / 256);
    if (dt.to_f16)
        k_pf_f32_to_f16<<<blocks, 256, 0, s>>>(xd, (__half*)xb, n);
    else
        k_pf_f32_to_bf16<<<blocks, 256, 0, s>>>(xd, (__half*)xb, n);
    return hipGetLastError() == hipSuccess;
}

// Dequantise into the tile with the dtype pf_pick_dt picked for this shape.
static inline bool pf_upload_dt(Pf& P, const gx::tp2::I8Mat& W, int M, int K, hipStream_t s,
                                const PfDt& dt) {
    return pf_upload_i8soa(P, W, M, K, s, dt.to_f16);
}

// The dispatching GEMM every chunk stage calls: y[C][M] = x[C][K] @ W[M][K]^T, dtype by shape.
// A/B/C must already be in pf_pick_dt(M, C, K)'s dtype (pf_upload_dt / pf_cast_x).
static inline bool pf_gemm_f16(Pf& P, const void* A, const void* B, void* Cb, int M, int Cn, int K,
                               hipStream_t s) {
    const PfDt dt = pf_pick_dt(M, Cn, K);
    float alpha = 1.0f, beta = 0.0f;
    rocblas_status st = rocblas_gemm_ex(
        P.h, rocblas_operation_transpose, rocblas_operation_none, M, Cn, K, &alpha,
        A, dt.t, K,
        B, dt.t, K,
        &beta,
        Cb, dt.t, M,
        Cb, dt.t, M,
        rocblas_datatype_f32_r, rocblas_gemm_algo_standard, 0, dt.flags);
    if (st != rocblas_status_success) {
        std::printf("prefill: pf_gemm_f16(%d,%d,%d,%s) -> %s\n", M, Cn, K, dt.name,
                    rocblas_status_to_string(st));
        return false;
    }
    return true;
}

// Â§44.26 Step 1: pay every Tensile `.co` JIT bill up front, once, outside the measured region.
// The first call on a fresh (M,K,C,dtype) costs 0.05-146 ms; afterwards it is 0.012-0.83 ms.  A
// chunk prefill hits ~14 distinct dense shapes and 3-6 expert shapes, so warming costs a few
// hundred ms ONCE per process instead of a random stall inside the first chunk.
static inline void pf_warm_shape(Pf& P, int M, int Cn, int K, hipStream_t s) {
    const PfDt dt = pf_pick_dt(M, Cn, K);
    const int64_t nb = (int64_t)Cn * (int64_t)K;
    void* B = nullptr;
    if (hipMalloc(&B, (size_t)nb * 2) != hipSuccess) return;
    hipMemsetAsync(B, 0, (size_t)nb * 2, s);
    // The tile must hold SOMETHING of the right dtype for A; zeros keep the result finite.
    hipMemsetAsync(P.tile, 0, std::min((size_t)M * (size_t)K * 2u, P.tile_bytes), s);
    pf_gemm_f16(P, P.tile, B, (void*)B, M, Cn, K, s);
    hipStreamSynchronize(s);
    hipFree(B);
}


// ------------------------------------------------------- Â§44.25 chunk stage gate: shared expert
// The shared expert is the smallest complete "dequant tile -> GEMM -> epilogue -> GEMM -> f32"
// chain, so it is the first stage validated against the shipped per-token path:
//   sh_h[C][kFfn]   = silu(gate8 @ x) * (up8 @ x)
//   sh_out[C][kEmbd] = down8 @ sh_h
static inline int pf_shexp_test(Engine& E, int reps) {
    const int K = gx::tp2::kEmbd, FF = gx::tp2::kFfn, MO = gx::tp2::kEmbd, C = 512;
    if (hipSetDevice(E.c[0].dev) != hipSuccess) return 2;
    gx::tp2::LayerAddr& A = E.c[0].lay_h[0];
    if (!A.shg8.q || !A.shu8.q || !A.shd8.q) {
        std::printf("prefill: shared-expert I8SoA blobs missing on card 0 layer 0\n");
        return 2;
    }
    Pf P;
    if (!pf_init(P, E.st[0])) return 2;
    hipStream_t s = E.st[0];
    std::vector<float> x((size_t)C * K), y((size_t)C * MO);
    for (size_t i = 0; i < x.size(); ++i) {
        const float t = (float)((i * 2654435761u) % 1000) / 1000.0f - 0.5f;
        x[i] = t * 3.2f;
    }
    float* xd = nullptr;
    float* yd32 = nullptr;
    __half* xb = nullptr;
    __half* g16 = nullptr;
    __half* u16 = nullptr;
    __half* h16 = nullptr;
    __half* y16 = nullptr;
    float* gx = nullptr;
    float* yr = nullptr;
    if (hipMalloc(&xd, x.size() * 4) != hipSuccess || hipMalloc(&yd32, y.size() * 4) != hipSuccess ||
        hipMalloc(&xb, x.size() * 2) != hipSuccess || hipMalloc(&g16, (size_t)C * FF * 2) != hipSuccess ||
        hipMalloc(&u16, (size_t)C * FF * 2) != hipSuccess || hipMalloc(&h16, (size_t)C * FF * 2) != hipSuccess ||
        hipMalloc(&y16, y.size() * 2) != hipSuccess || hipMalloc(&gx, (size_t)K * 4) != hipSuccess ||
        hipMalloc(&yr, (size_t)MO * 4) != hipSuccess) {
        std::printf("prefill: shexp alloc failed\n");
        return 2;
    }
    hipMemcpyAsync(xd, x.data(), x.size() * 4, hipMemcpyHostToDevice, s);
    if (!pf_to_f16(P, xd, xb, (int64_t)x.size(), s)) return 2;
    const double t0 = pf_now();
    for (int r = 0; r < reps; ++r) {
        if (!pf_upload_i8soa(P, A.shg8, FF, K, s, 1)) { std::printf("prefill: shg upload failed\n"); return 2; }
        if (!pf_gemm_f16_raw(P, (__half*)P.tile, xb, g16, FF, C, K, s)) return 2;
        if (!pf_upload_i8soa(P, A.shu8, FF, K, s, 1)) { std::printf("prefill: shu upload failed\n"); return 2; }
        if (!pf_gemm_f16_raw(P, (__half*)P.tile, xb, u16, FF, C, K, s)) return 2;
        k_pf_swiglu_f16<<<(unsigned)(((size_t)C * FF + 255) / 256), 256, 0, s>>>(g16, u16, h16, (int64_t)C * FF);
        if (!pf_upload_i8soa(P, A.shd8, MO, FF, s, 1)) { std::printf("prefill: shd upload failed\n"); return 2; }
        if (!pf_gemm_f16_raw(P, (__half*)P.tile, h16, y16, MO, C, FF, s)) return 2;
    }
    if (hipStreamSynchronize(s) != hipSuccess) { std::printf("prefill: shexp sync failed\n"); return 2; }
    const double ms = (pf_now() - t0) * 1000.0 / (double)(reps > 0 ? reps : 1);
    const double macs = 2.0 * (double)C * ((double)FF * K * 2.0 + (double)MO * FF);
    std::printf("prefill: shared-expert chunk C=%d : %.3f ms = %.1f TFLOPS-equivalent "
                "(2 GEMM %dx%d + swiglu + GEMM %dx%d)\n", C, ms, macs / (ms * 1e-3) / 1e12, FF, K, MO, FF);
    k_pf_f16_to_f32<<<(unsigned)((y.size() + 255) / 256), 256, 0, s>>>(y16, yd32, (int64_t)y.size());
    if (hipStreamSynchronize(s) != hipSuccess) return 2;
    hipMemcpy(y.data(), yd32, y.size() * 4, hipMemcpyDeviceToHost);
    int bad = 0;
    double worst = 1.0;
    float* sh_out = nullptr;
    if (hipMalloc(&sh_out, (size_t)MO * 4) != hipSuccess) return 2;
    for (int t = 0; t < C; t += 73) {
        hipMemcpy(gx, &x[(size_t)t * K], (size_t)K * 4, hipMemcpyHostToDevice);
        // Reference: the shipped unfused path per token (tq8 gate, tq8 up, host SwiGLU), which is
        // always available; the fused tq8_swiglu has stricter blob preconditions.
        float* gtmp = nullptr;
        float* utmp = nullptr;
        if (hipMalloc(&gtmp, (size_t)FF * 4) != hipSuccess || hipMalloc(&utmp, (size_t)FF * 4) != hipSuccess)
            return 2;
        if (!gx::tp2::tq8(A.shg8, gx, gtmp, FF, K, s, "pf-shg") ||
            !gx::tp2::tq8(A.shu8, gx, utmp, FF, K, s, "pf-shu")) {
            std::printf("prefill: tq8 unavailable\n");
            return 2;
        }
        if (hipStreamSynchronize(s) != hipSuccess) return 2;
        std::vector<float> gh(FF), uh(FF), hh(FF);
        hipMemcpy(gh.data(), gtmp, (size_t)FF * 4, hipMemcpyDeviceToHost);
        hipMemcpy(uh.data(), utmp, (size_t)FF * 4, hipMemcpyDeviceToHost);
        hipFree(gtmp);
        hipFree(utmp);
        for (int i = 0; i < FF; ++i) hh[i] = (gh[i] / (1.0f + std::exp(-gh[i]))) * uh[i];
        hipMemcpy(yr, hh.data(), (size_t)FF * 4, hipMemcpyHostToDevice);
        if (!gx::tp2::tq8(A.shd8, yr, sh_out, MO, FF, s, "pf-shd")) {
            std::printf("prefill: tq8 unavailable\n");
            return 2;
        }
        if (hipStreamSynchronize(s) != hipSuccess) return 2;
        std::vector<float> ref(MO);
        hipMemcpy(ref.data(), sh_out, (size_t)MO * 4, hipMemcpyDeviceToHost);
        double dot = 0, na = 0, nb = 0;
        for (int m = 0; m < MO; ++m) {
            const double a = ref[m], b = y[(size_t)t * MO + m];
            dot += a * b;
            na += a * a;
            nb += b * b;
        }
        const double cs = dot / (std::sqrt(na * nb) + 1e-30);
        const bool ok = (cs == cs) && cs >= 0.999;
        if (cs == cs) worst = std::min(worst, cs); else worst = -1.0;
        if (!ok) ++bad;
        std::printf("prefill: shexp row %3d  chunk vs shipped per-token path  cos %.7f\n", t, cs);
    }
    std::printf("prefill: shexp cos worst %.7f -> %s\n", worst, bad ? "FAIL" : "PASS");
    return bad ? 5 : 0;
}

// Dequantise one I8SoA blob into the reusable tile.  False when the matrix exceeds the tile.
static inline bool pf_upload_i8soa(Pf& P, const gx::tp2::I8Mat& W, int M, int K, hipStream_t s,
                                   int to_f16) {
    const size_t bytes = (size_t)M * (size_t)K * 2u;
    if (!W.q || bytes > P.tile_bytes) return false;
    const int64_t n = (int64_t)M * (int64_t)K;
    const int64_t blocks = (n + 255) / 256;
    k_pf_i8soa_to_bf16<<<(unsigned)blocks, 256, 0, s>>>(
        W.q, W.dm, W.dm16 ? 1 : 0, (__half*)P.tile, M, K, to_f16);
    return hipGetLastError() == hipSuccess;
}

// ------------------------------------------------------- GEMM smoke test / benchmark
static inline int pf_selftest(Engine& E, int reps) {
    const int M = gx::tp2::kGdnQkvLoc, K = gx::tp2::kEmbd, C = 512;
    if (hipSetDevice(E.c[0].dev) != hipSuccess) return 2;
    gx::tp2::I8Mat W = E.c[0].lay_h[0].qkv8;
    if (!W.q) { std::printf("prefill: card 0 layer 0 qkv8 blob missing\n"); return 2; }
    Pf P;
    if (!pf_init(P, E.st[0])) return 2;
    hipStream_t s = E.st[0];
    const double td0 = pf_now();
    if (!pf_upload_i8soa(P, W, M, K, s)) { std::printf("prefill: tile too small for qkv\n"); return 2; }
    hipStreamSynchronize(s);
    const double tile_ms = (pf_now() - td0) * 1000.0;
    std::printf("prefill: dequantised %dx%d (%d,%d) I8SoA qkv blob into the tile in %.2f ms "
                "(%.1f MiB usable)\n", M, K, M, K, tile_ms, (double)P.tile_bytes / 1048576.0);
    const int CMAX = 2048;
    std::vector<float> x((size_t)CMAX * K), y((size_t)CMAX * M), xr(K), yg(M);
    for (size_t i = 0; i < x.size(); ++i) {
        const float t = (float)(i % 977) / 977.0f - 0.5f;
        x[i] = t * 1.7f + 0.11f;
    }
    float* xd = nullptr;
    float* yd = nullptr;
    float* ygv = nullptr;
    float* xrv = nullptr;
    __half* xbd = nullptr;
    if (hipMalloc(&xd, x.size() * 4) != hipSuccess || hipMalloc(&yd, y.size() * 4) != hipSuccess ||
        hipMalloc(&ygv, (size_t)M * 4) != hipSuccess || hipMalloc(&xrv, (size_t)K * 4) != hipSuccess ||
        hipMalloc(&xbd, x.size() * 2) != hipSuccess) {
        std::printf("prefill: alloc failed\n");
        return 2;
    }
    hipMemcpyAsync(xd, x.data(), x.size() * 4, hipMemcpyHostToDevice, s);
    k_pf_f32_to_bf16<<<(unsigned)((x.size() + 255) / 256), 256, 0, s>>>(xd, xbd, (int64_t)x.size());
    if (hipGetLastError() != hipSuccess) { std::printf("prefill: bf16 cast failed\n"); return 2; }
    // ---- Â§44.25 Step 1: dtype sweep.  rocBLAS on gfx1100 only reaches WMMA/Tensile speeds fo
    // some (in, out, compute) combinations, so measure them on the real shape before choosing.
    __half* tile16 = nullptr;
    __half* xbd16 = nullptr;
    __half* y16 = nullptr;
    if (hipMalloc(&tile16, (size_t)M * K * 2) != hipSuccess || hipMalloc(&xbd16, x.size() * 2) != hipSuccess ||
        hipMalloc(&y16, y.size() * 2) != hipSuccess) { std::printf("prefill: f16 alloc failed\n"); return 2; }
    k_pf_bf16_to_f16<<<(unsigned)(((size_t)M * K + 255) / 256), 256, 0, s>>>((__half*)P.tile, tile16, (int64_t)M * K);
    k_pf_f32_to_f16<<<(unsigned)((x.size() + 255) / 256), 256, 0, s>>>(xd, xbd16, (int64_t)x.size());
    if (hipGetLastError() != hipSuccess) { std::printf("prefill: dtype cast failed\n"); return 2; }
    struct DtCfg { const char* name; int f16; int out16; int alt; };
    const DtCfg cfgs[] = {
        {"bf16 x bf16 -> f32", 0, 0, 0},
        {"bf16 x bf16 -> bf16", 0, 1, 0},
        {"f16  x f16  -> f32", 1, 0, 0},
        {"f16  x f16  -> f16", 1, 1, 0},
        {"f16  x f16  -> f16 (alt)", 1, 1, 1},
        {"f16  x f16  -> f32 (alt)", 1, 0, 1},
    };
    const int CD = 2048;
    const double gfl = 2.0 * (double)M * (double)CD * (double)K * 1e-9;
    int best = 0;
    double best_tflops = 0.0;
    std::printf("prefill: --- dtype sweep, qkv %dx%d for %d tokens (rocBLAS, gfx1100) ---\n", M, K, CD);
    for (int ci = 0; ci < (int)(sizeof(cfgs) / sizeof(cfgs[0])); ++ci) {
        const DtCfg& c = cfgs[ci];
        const rocblas_datatype at = c.f16 ? rocblas_datatype_f16_r : rocblas_datatype_bf16_r;
        const rocblas_datatype dt = c.out16 ? at : rocblas_datatype_f32_r;
        const void* A = c.f16 ? (const void*)tile16 : (const void*)P.tile;
        const void* B = c.f16 ? (const void*)xbd16 : (const void*)xbd;
        void* Cb = c.out16 ? (void*)y16 : (void*)yd;
        const uint32_t flags = c.alt ? rocblas_gemm_flags_fp16_alt_impl : 0u;
        if (!pf_gemm_dt(P, at, at, dt, dt, rocblas_datatype_f32_r, A, B, Cb, M, CD, K, s, flags))
            continue;
        if (hipStreamSynchronize(s) != hipSuccess) return 2;
        const double t0 = pf_now();
        for (int r = 0; r < reps; ++r)
            pf_gemm_dt(P, at, at, dt, dt, rocblas_datatype_f32_r, A, B, Cb, M, CD, K, s, flags);
        if (hipStreamSynchronize(s) != hipSuccess) return 2;
        const double ms = (pf_now() - t0) * 1000.0 / (double)(reps > 0 ? reps : 1);
        const double tf = gfl / (ms * 1e-3) / 1000.0;
        std::printf("prefill: %-26s %8.3f ms = %7.1f TFLOPS\n", c.name, ms, tf);
        if (tf > best_tflops) { best_tflops = tf; best = ci; }
    }
    std::printf("prefill: dtype winner: %s (%.1f TFLOPS)\n", cfgs[best].name, best_tflops);
    const DtCfg& dsel = cfgs[best];
    const rocblas_datatype wAt = dsel.f16 ? rocblas_datatype_f16_r : rocblas_datatype_bf16_r;
    const rocblas_datatype wDt = dsel.out16 ? wAt : rocblas_datatype_f32_r;
    const uint32_t wFlags = dsel.alt ? rocblas_gemm_flags_fp16_alt_impl : 0u;
    const void* wA = dsel.f16 ? (const void*)tile16 : (const void*)P.tile;
    const void* wB = dsel.f16 ? (const void*)xbd16 : (const void*)xbd;
    // 44.26 Step 1: the THROUGHPUT winner (bf16 x bf16 -> bf16, 84.8 TFLOPS at C=2048) cannot
    // feed the 0.999 parity gates -- bf16's 8-bit mantissa gives cos ~0.846 against the shipped
    // GEMV.  Validate the shape path the chunk pipeline will actually use: f16 in, f16 out, the
    // alt_impl flag, whose steady state is within 1% of the winner and >=0.9999937 in cos.
    const rocblas_datatype vAt = rocblas_datatype_f16_r;
    const rocblas_datatype vDt = rocblas_datatype_f16_r;
    const uint32_t vFlags = rocblas_gemm_flags_fp16_alt_impl;
    const void* vA = (const void*)tile16;
    const void* vB = (const void*)xbd16;
    std::printf("prefill: validating with the production dispatch: f16 x f16 -> f16 (alt)\n");

    // C sweep with the winning dtype (512 / 1024 / 2048 tokens).
    for (int cs = 512; cs <= 2048; cs <<= 1) {
        void* Cb = dsel.out16 ? (void*)y16 : (void*)yd;
        if (!pf_gemm_dt(P, wAt, wAt, wDt, wDt, rocblas_datatype_f32_r, wA, wB, Cb, M, cs, K, s, wFlags))
            return 2;
        if (hipStreamSynchronize(s) != hipSuccess) return 2;
        const double t0 = pf_now();
        for (int r = 0; r < reps; ++r)
            pf_gemm_dt(P, wAt, wAt, wDt, wDt, rocblas_datatype_f32_r, wA, wB, Cb, M, cs, K, s, wFlags);
        if (hipStreamSynchronize(s) != hipSuccess) return 2;
        const double ms = (pf_now() - t0) * 1000.0 / (double)(reps > 0 ? reps : 1);
        const double gf = 2.0 * (double)M * (double)cs * (double)K * 1e-9;
        std::printf("prefill: winner %-22s C=%4d %8.3f ms = %7.1f TFLOPS ; that projection alone "
                    "sustains %.0f tok/s\n", cfgs[best].name, cs, ms, gf / (ms * 1e-3) / 1000.0,
                    (double)cs / (ms * 1e-3));
    }
    {
        // 16-bit output: bring the PRODUCTION path's C=512 result back for validation.
        if (!pf_gemm_dt(P, vAt, vAt, vDt, vDt, rocblas_datatype_f32_r, vA, vB, (void*)y16, M, C, K, s,
                        vFlags)) return 2;
        if (hipStreamSynchronize(s) != hipSuccess) return 2;
        std::vector<uint16_t> y16h((size_t)C * M);
        if (hipMemcpy(y16h.data(), y16, (size_t)C * M * 2, hipMemcpyDeviceToHost) != hipSuccess) return 2;
        for (size_t i = 0; i < y16h.size(); ++i) y[i] = pf_h2f(y16h[i]);
    }
    hipFree(tile16);
    hipFree(xbd16);
    hipFree(y16);
    // (validation data was already copied back by the dtype block above)
    int bad = 0;
    double worst = 1.0;
    for (int t = 0; t < C; t += 255) {
        for (int i = 0; i < K; ++i) xr[i] = x[(size_t)t * K + i];
        hipMemcpy(xrv, xr.data(), (size_t)K * 4, hipMemcpyHostToDevice);
        if (!gx::tp2::tq8(W, xrv, ygv, M, K, s, "pf-gemv")) {
            std::printf("prefill: tq8 unavailable\n");
            return 2;
        }
        hipStreamSynchronize(s);
        hipMemcpy(yg.data(), ygv, (size_t)M * 4, hipMemcpyDeviceToHost);
        double dot = 0, na = 0, nb = 0, mx = 0;
        for (int m = 0; m < M; ++m) {
            const double a = yg[m], b = y[(size_t)t * M + m];
            dot += a * b;
            na += a * a;
            nb += b * b;
            mx = std::max(mx, std::fabs(a - b));
        }
        const double cos = dot / (std::sqrt(na * nb) + 1e-30);
        worst = std::min(worst, cos);
        if (cos < 0.999) ++bad;
        std::printf("prefill: token %3d  GEMM vs I8SoA GEMV  cos %.8f  maxabs %.4f\n", t, cos, mx);
    }
    std::printf("prefill: GEMM-vs-GEMV cos worst %.8f -> %s\n", worst,
                bad == 0 ? "PASS" : "FAIL");
    return bad == 0 ? 0 : 5;
}

// ================================================================ 44.26 Phase 4B-5
// T_chunk = 512..2048 WMMA prefill.  Every dense projection is dequantised ONCE per stage into
// the 64 MiB Pf::tile (f16) and fed to rocBLAS; the MoE keeps the checkpoint blocks in thei
// native quant form and dots them straight out of expert_pool() (a dequant round-trip would
// triple the 26.7 GB/chunk expert stream).  f16 end-to-end: bf16's 8-bit mantissa measured
// cos 0.846 against the shipped GEMV path in Step 1, far below the 0.999 parity gate.
namespace pfch {

static constexpr int kE     = gx::tp2::kEmbd;        // 2560
static constexpr int kDh    = gx::tp2::kD;           // 10240
static constexpr int kLRl   = gx::tp2::kLR;          // 320
static constexpr int kFF    = gx::tp2::kFfn;         // 640
// §45.7d: the MoE routed combine is the one place where ten experts reach the same
// token's row from different CTAs.  A float atomicAdd makes that sum order dependent, which
// is why chunked prefill was never bit-reproducible.  Integer atomics ARE order independent,
// so the v3 down kernel accumulates in fixed point at this scale and converts once at the end.
// 45.7h: measured on Q2_0 4K real prose (GX_PF_MAX=1): max|pv| = 2.24364, max|routed| = 2.30579.
// 2^17 gives a 7.63e-6 step (8x finer than 2^14) and still fits int32 with a 700x margin over the
// measured magnitude: 10 * 1600 * 131072 = 2,097,152,000 < INT32_MAX = 2,147,483,647.
static constexpr float kPfRoutedScale    = 131072.0f;
static constexpr float kPfRoutedInvScale = 1.0f / 131072.0f;
static constexpr int kTK    = gx::tp2::kTopK;        // 10
static constexpr int kQkvW  = gx::tp2::kGdnQkvLoc;   // 5120
static constexpr int kGateW = gx::tp2::kGdnGateLoc;  // 3072
static constexpr int kQW    = gx::tp2::kQsaQLoc;     // 6144
static constexpr int kOW    = gx::tp2::kQsaOutKLoc;  // 3072
static constexpr int kHD    = gx::tp2::kHeadDim;     // 256
static constexpr int kLocE  = gx::tp2::kLocExp;      // 256
static constexpr int kVH    = gx::tp2::kLocVHeads;   // 24
static constexpr int kQH    = gx::tp2::kLocQHeads;   // 12
static constexpr int kIdxW  = gx::tp2::kIdxWidth;    // 2051
static constexpr int kHc    = gx::tp2::kHc;          // 4

// ---------------------------------------------------------------- scratch
// One struct, one allocation pass, all VRAM per card.  At C=512 the whole bundle is ~150 MiB.
struct PfC {
    int C = 0;          // token capacity
    int nt = 0;         // tokens live in the current chunk
    int pos0 = 0;       // absolute position of token 0 of the chunk
    const float* xh_src = nullptr; // Wave 6D.1: cached f32 source mirrored in C.xh
    const __half* xh_ptr = nullptr; // §50.3: optional f16 buffer backing xh_src (null => C.xh)
    int64_t xh_n = 0;
    // activations (f32)
    float* R = nullptr;      // [C][kD] residual
    float* xn = nullptr;     // [C][kD] hc rmsnorm / then gated
    float* mixed = nullptr;  // [C][kE]
    float* lo = nullptr;     // [C][kLRl]
    float* inj = nullptr;    // [C][4]
    float* bo = nullptr;     // [C][kE]   this card's block_out
    float* routed = nullptr; // [C][kE]
    // 45.7h: one-shot magnitude instrumentation (GX_PF_MAX=1): [0] max|pv| (per-expert term),
    // [1] max|routed| (the 10-expert sum after the fixed-point combine).
    uint32_t* dbgmax = nullptr; // [2]
    float* shh = nullptr;    // [C][kFF]
    float* ab = nullptr;     // [C][2*kVH] beta | g-logit
    float* attn = nullptr;   // [C][kE]
    float* pkey = nullptr;   // [C][kD]    ple_key_out
    float* pval = nullptr;   // [C][kE]    ple_value_out
    float* psc = nullptr;    // [C][4]     ple score/gate
    float* iq = nullptr;     // [C][512]   indexer q (f32, per token)
    int*   isel = nullptr;   // [C][kIdxW]
    int*   insel = nullptr;  // [C]
    // activations (f16 GEMM staging)
    __half* xh = nullptr;    // [C][kD]    GEMM input
    __half* oh = nullptr;    // [C][kD]    GEMM output
    __half* y16 = nullptr;   // [C][kQkvW] gdn conv out
    __half* z16 = nullptr;   // [C][kGateW] gdn attn gate
    __half* s16 = nullptr;   // [C][kGateW] gdn ssm out
    __half* qg16 = nullptr;  // [C][kQW]   qsa q|gate
    __half* kv16 = nullptr;  // [C][kHD]   qsa k (then v reused)
    __half* vv16 = nullptr;  // [C][kHD]   qsa v
    __half* ld16 = nullptr;  // [C][kLRl]  hc lo
    __half* sc16 = nullptr;  // [C][2*kVH] gdn ab (f16 copy for gemm-free stage)
    __half* xl = nullptr;    // [C][kD]    hi/lo activation residual
    float*  hcu = nullptr;   // [C][kD]    hc up projection (f32)
    float*  qkv32 = nullptr; // [C][kQkvW] gdn qkv (f32, exact)
    float*  y32 = nullptr;   // [C][kQkvW] gdn conv out (f32)
    float*  z32 = nullptr;   // [C][kGateW] gdn attn gate (f32)
    float*  qg32 = nullptr;  // [C][kQW]   qsa q|gate (f32)
    float*  kv32 = nullptr;  // [C][kHD]   qsa k (f32)
    float*  vv32 = nullptr;  // [C][kHD]   qsa v (f32)
    float*  ld32 = nullptr;  // [C][kLRl]  hc lo (f32)
    float*  oh32 = nullptr;  // [C][kD]    f32 projection staging
    float*  s32 = nullptr;   // [C][kGateW] gdn ssm output (f32)
    float*  shd32 = nullptr; // [C][kE]    shared-expert down output (f32)
    // moe bucket machinery
    int*    eoff = nullptr;  // [kLocE+1]
    int*    ecnt = nullptr;  // [kLocE]
    int*    etok = nullptr;  // [C*kTK]
    float*  ew = nullptr;    // [C*kTK]
    __half* hb16 = nullptr;  // [C][kTK][kFF]  expert hidden (swiglu result)
    // 44.42: full-duplex BF16 all-reduce staging (prefill only)
    uint16_t* bo_bf16 = nullptr;      // [C][kE]
    uint16_t* bounce_bf16 = nullptr;  // [C][kE]
    // cross-card bounce for the chunk all-reduce
    float* bounce = nullptr; // [C][kE]
    int64_t bounce_pos = 0;  // slot round-robin (unused: one exchange is fully consumed)
    // host staging
    void*  arena = nullptr;      // 44.43: single block backing every chunk buffe
    size_t arena_bytes = 0;
    float* emb_host = nullptr;  // [C][kD]  pinned host staging for the chunk activations
    size_t emb_bytes = 0;
};

struct PfField { void** p; size_t bytes; const char* name; };

// 44.43: every chunk buffer lives in ONE arena allocation.  A per-buffer hipMalloc chain was
// failing at ~6 MB on the IQ packs once the expert pool owned most of VRAM (fragmentation, not
// size), and it also kept ~1.1 GiB of dead or duplicated f16 buffers alive.  The 12 dead fields
// (oh, y16, z16, s16, qg16, kv16, vv16, ld16, hb16, pkey, pval, iq) are gone, oh32 aliases hcu,
// and the whole bundle is one hipMalloc so the allocator cannot fragment it.
static constexpr bool kIs35B = gx::ActiveSpec::kUseS50Fast35BPath;
static inline int pf_lo_on();
static inline int pf_f32_on();

static void pf_chunk_fields(PfC& C, int64_t Cc, std::vector<PfField>& v) {
    v.clear();
    auto add = [&](void** p, size_t bytes, const char* n) { PfField f; f.p = p; f.bytes = bytes; f.name = n; v.push_back(f); };
    // f32 activations
    constexpr bool kAliasTp1 = kIs35B && (gx::ActiveSpec::kTP == 1) && (kQkvW == kDh);
    add((void**)&C.R,      (size_t)Cc * kDh * 4, "R");
    if constexpr (!kAliasTp1) add((void**)&C.xn, (size_t)Cc * kDh * 4, "xn");
    add((void**)&C.mixed,  (size_t)Cc * kE  * 4, "mixed");
    add((void**)&C.lo,     (size_t)Cc * kLRl * 4, "lo");
    add((void**)&C.inj,    (size_t)Cc * kHc * 4, "inj");
    add((void**)&C.bo,     (size_t)Cc * kE  * 4, "bo");
    add((void**)&C.routed, (size_t)Cc * kE  * 4, "routed");
    add((void**)&C.dbgmax, 2 * sizeof(uint32_t), "dbgmax");
    add((void**)&C.shh,    (size_t)Cc * kFF * 4, "shh");
    add((void**)&C.ab,     (size_t)Cc * 2 * kVH * 4, "ab");
    add((void**)&C.attn,   (size_t)Cc * kE  * 4, "attn");
    add((void**)&C.psc,    (size_t)Cc * 4   * 4, "psc");
    if constexpr (!(kIs35B && gx::ActiveSpec::kTP == 1)) {
        add((void**)&C.bounce,      (size_t)Cc * kE * 4, "bounce");
        add((void**)&C.bo_bf16,     (size_t)Cc * kE * 2, "bo_bf16");
        add((void**)&C.bounce_bf16, (size_t)Cc * kE * 2, "bounce_bf16");
    }
    add((void**)&C.isel,   (size_t)Cc * kIdxW * sizeof(int), "isel");
    add((void**)&C.insel,  (size_t)Cc * sizeof(int), "insel");
    add((void**)&C.eoff,   (size_t)(kLocE + 1) * sizeof(int), "eoff");
    add((void**)&C.ecnt,   (size_t)kLocE * sizeof(int), "ecnt");
    add((void**)&C.etok,   (size_t)Cc * kTK * sizeof(int), "etok");
    add((void**)&C.ew,     (size_t)Cc * kTK * 4, "ew");
    // f16 / f32 GEMM staging
    add((void**)&C.xh,     (size_t)Cc * kDh * 2, "xh");
    const size_t xl_b = (!pf_lo_on())
        ? std::max<size_t>(8ull << 20, (size_t)Cc * (size_t)(kLRl + kE) * 2u)
        : (size_t)Cc * kDh * 2u;
    add((void**)&C.xl,     xl_b, "xl");
    if constexpr (!kAliasTp1) add((void**)&C.hcu, (size_t)Cc * kDh * 4, "hcu");
    add((void**)&C.s32,    (size_t)Cc * kGateW * 4, "s32");
    add((void**)&C.shd32,  (size_t)Cc * kE * 4, "shd32");
    add((void**)&C.qkv32,  (size_t)Cc * kQkvW * 4, "qkv32");
    add((void**)&C.y32,    (size_t)Cc * kQkvW * 4, "y32");
    add((void**)&C.z32,    (size_t)Cc * kGateW * 4, "z32");
    add((void**)&C.qg32,   (size_t)Cc * kQW * 4, "qg32");
    add((void**)&C.kv32,   (size_t)Cc * gx::tp2::kLocKvHeads * kHD * 4, "kv32");
    add((void**)&C.vv32,   (size_t)Cc * gx::tp2::kLocKvHeads * kHD * 4, "vv32");
    add((void**)&C.ld32,   (size_t)Cc * kLRl * 4, "ld32");
}

static void pf_chunk_free(PfC& C) {
    std::vector<PfField> v;
    pf_chunk_fields(C, 0, v);
    for (auto& f : v) *f.p = nullptr;
    C.xn = nullptr;
    C.hcu = nullptr;
    C.oh32 = nullptr;  // alias of hcu
    C.bounce = nullptr;
    C.bo_bf16 = nullptr;
    C.bounce_bf16 = nullptr;
    C.xh_src = nullptr;
    C.xh_ptr = nullptr;
    C.xh_n = 0;
    if (C.arena) {
        hipFree(C.arena);
        C.arena = nullptr;
    }
    C.arena_bytes = 0;
    if (C.emb_host) {
        hipHostFree(C.emb_host);
        C.emb_host = nullptr;
    }
    C.emb_bytes = 0;
    C.C = 0;
    C.nt = 0;
}

static bool pf_chunk_alloc(PfC& C, int Ccap, hipStream_t s) {
    pf_chunk_free(C);
    C.C = Ccap;
    C.nt = 0;
    const int64_t Cc = Ccap;
    std::vector<PfField> v;
    pf_chunk_fields(C, Cc, v);
    size_t total = 0;
    for (auto& f : v) total += (f.bytes + 255) & ~(size_t)255;
    if (hipMalloc((void**)&C.arena, total) != hipSuccess) {
        std::printf("prefill: chunk arena alloc failed (%.1f MiB)\n", total / 1048576.0);
        C.arena = nullptr;
        return false;
    }
    C.arena_bytes = total;
    size_t off = 0;
    for (auto& f : v) {
        const size_t o = (off + 255) & ~(size_t)255;
        *f.p = (void*)((char*)C.arena + o);
        off = o + f.bytes;
    }
    if constexpr (kIs35B && gx::ActiveSpec::kTP == 1 && kQkvW == kDh) {
        // §50.3: zero lifetime overlap with GDN (pfc_hc_read/ple/qsa/moe never run inside GDN).
        C.xn  = C.qkv32;
        C.hcu = C.y32;
    }
    C.oh32 = C.hcu;  // 44.43: hc_up result is consumed before QSA/MoE reuse this buffe
    hipMemsetAsync(C.arena, 0, total, s);
    // §50.4: C.emb_host unused on both 35B and QFN
    std::printf("prefill: chunk arena %.1f MiB/card at C=%d (one alloc)\n", total / 1048576.0, Ccap);
    return true;
}

// bump allocator inside the 64 MiB f16 weight tile
struct PfBump {
    Pf* P = nullptr;
    size_t used = 0;
};
static inline void pfb_reset(PfBump& b) { b.used = 0; }
static inline __half* pfb_take(PfBump& b, size_t bytes) {
    const size_t off = (b.used + 255) & ~(size_t)255;
    if (!b.P || off + bytes > b.P->tile_bytes) return nullptr;
    b.used = off + bytes;
    return (__half*)((char*)b.P->tile + off);
}

// ---------------------------------------------------------------- dequant to f16 tile
// N4SoA (dm16==2): codes[rows][K/2] (256B-aligned), then float2 dm[rows][K/32].
__global__ void k_pf_deq_n4soa(const uint8_t* __restrict__ codes, const float2* __restrict__ dm,
                               int cmin, __half* __restrict__ dst, int M, int K) {
    const int64_t n = (int64_t)M * K;
    for (int64_t i = blockIdx.x * (int64_t)blockDim.x + threadIdx.x; i < n;
         i += (int64_t)gridDim.x * blockDim.x) {
        const int r = (int)(i / K);
        const int c = (int)(i - (int64_t)r * K);
        const int blk = c >> 5;
        const int j = c & 31;
        const uint8_t byte = codes[(int64_t)r * (K >> 1) + blk * 16 + (j & 15)];
        const int nib = (j < 16) ? (int)(byte & 0xf) : (int)(byte >> 4);
        const float2 d = dm[(int64_t)r * (K >> 5) + blk];
        dst[i] = __float2half_rn(fmaf(d.x, (float)(nib + cmin), -d.y));
    }
}

// Q2SoA (dm16==3): codes[rows][K/4], then f16 sc[rows][K/64]; w = d*(q-1), q = 2-bit code.
__global__ void k_pf_deq_q2soa(const uint8_t* __restrict__ codes, const __half* __restrict__ sc,
                               __half* __restrict__ dst, int M, int K) {
    const int64_t n = (int64_t)M * K;
    for (int64_t i = blockIdx.x * (int64_t)blockDim.x + threadIdx.x; i < n;
         i += (int64_t)gridDim.x * blockDim.x) {
        const int r = (int)(i / K);
        const int c = (int)(i - (int64_t)r * K);
        const int blk = c >> 6;
        const int j = c & 63;
        const uint8_t byte = codes[(int64_t)r * (K >> 2) + blk * 16 + (j >> 2)];
        const int q = (int)((byte >> (2 * (j & 3))) & 3);
        const float d = __half2float(sc[(int64_t)r * (K >> 6) + blk]);
        dst[i] = __float2half_rn(d * (float)(q - 1));
    }
}

// Upload one dense projection (any SoA layout) into an f16 tile region.
// The N4SoA repack stores nibble = code - cmin and folds the shift into the min term
// (src/kernels/gemv_n4soa_sdot4.hip:217/226: lo = c[j] - cmin, drow.y = m0 - d0*cmin), and the
// GEMV decodes w = d*n - m.  So the decoder origin is 0 for every N4SoA type (Q4_0 AND Q4_K).
static inline int pf_cmin_of(uint32_t qt) { (void)qt; return 0; }

static bool pf_upload_mat(Pf& P, __half* dst, const gx::tp2::I8Mat& W, int M, int K,
                          hipStream_t s, int cmin8 = -8) {
    if (!W.q || !dst) return false;
    const int64_t n = (int64_t)M * K;
    const int th = 256;
    const int nb = (int)std::min<int64_t>((n + th - 1) / th, 4096);
    if (W.dm16 == 12) {
        std::printf("prefill: W4 sidecar weights (dm16=12) need the iu4 GEMM path\n");
        return false;
    }
    if (W.dm16 >= 4) {
        if (W.dm16 == 10 && (K & 31) == 0 && (n & 15) == 0 && ((gx_s503::s503_mask() & 1) != 0)) {
            const int64_t n16 = n >> 4;
            const int nb16 = (int)std::min<int64_t>((n16 + 255) / 256, 4096);
            gx_s503::k_s503_deq_q8s_f16_v16<0><<<nb16, 256, 0, s>>>(
                (const uint8_t*)W.q, (const __half*)W.dm, dst, n16);
            return true;
        }
        // 44.44: compact lossless native formats -> f16 tile (exact codes, f16-rounded scales).
        gxi::dequant_compact_f16(W.q, W.dm, W.dm16, dst, M, K, s);
        return true;
    }
    if (W.dm16 == 3) {
        // Q2SoA packs codes[M][K/4] then scales f16[M][K/64]; I8Mat.dm does not point there
        // (up_i8 offsets it by the int8 code size), so derive it from the codes exactly as the
        // shipped q2soa GEMV does.
        // BYTE offset: codes[M][K/4] then scales f16[M][K/64].
        const __half* sc = (const __half*)((const uint8_t*)W.q + (int64_t)M * (int64_t)(K >> 2));
        k_pf_deq_q2soa<<<nb, th, 0, s>>>((const uint8_t*)W.q, sc, dst, M, K);
    } else if (W.dm16 == 2) {
        k_pf_deq_n4soa<<<nb, th, 0, s>>>((const uint8_t*)W.q, W.dm, cmin8, dst, M, K);
    } else {
        return pf_upload_i8soa(P, W, M, K, s, 1);
    }
    return true;
}

// ---------------------------------------------------------------- elementwise helpers
__global__ void k_pfc_silu_scale(float* __restrict__ x, int n, float sc) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x)
        x[i] = silu_f(x[i] * sc);
}

// hc read step A: per (token, stream) RMSNorm of R -> xn, and the 1/rms factors.
__global__ void k_pfc_hc_rms(const float* __restrict__ R, const float* __restrict__ gamma,
                             float* __restrict__ xn, float* __restrict__ rs, int C) {
    const int t = blockIdx.x;
    const int c = blockIdx.y;
    const float* xs = R + (int64_t)t * kDh + (int64_t)c * kE;
    float* os = xn + (int64_t)t * kDh + (int64_t)c * kE;
    float ss = 0.0f;
    for (int i = threadIdx.x; i < kE; i += blockDim.x) {
        const float v = xs[i];
        ss += v * v;
    }
    ss = block_red(ss);
    const float r = rsqrtf(ss / (float)kE + gx::tp2::kRmsEps);
    for (int i = threadIdx.x; i < kE; i += blockDim.x)
        os[i] = xs[i] * r * gamma[c * kE + i];
    if (threadIdx.x == 0) rs[(int64_t)t * kHc + c] = r;
}

// hc read: inject[c] = dot(xn, hc_inj[c])   (plain dot, no softmax)
__global__ void k_pfc_hc_inject(const float* __restrict__ xn, const uint16_t* __restrict__ inj,
                                float* __restrict__ out, int C) {
    const int t = blockIdx.x;
    const float* xs = xn + (int64_t)t * kDh;
    for (int c = 0; c < kHc; ++c) {
        const uint16_t* w = inj + (int64_t)c * kDh;
        float a = 0.0f;
        for (int i = threadIdx.x; i < kDh; i += blockDim.x) a = fmaf(bf2f(w[i]), xs[i], a);
        a = block_red(a);
        if (threadIdx.x == 0) out[(int64_t)t * kHc + c] = a;
    }
}

// hc read step C: gated = xn*sigmoid(gate); mixed[d] = 0.25*sum_c gated[c][d]
__global__ void k_pfc_hc_up_epi(const float* __restrict__ xn, const __half* __restrict__ g16,
                                float* __restrict__ gated, float* __restrict__ mixed, int C) {
    const int t = blockIdx.x;
    const float* xt = xn + (int64_t)t * kDh;
    const __half* gt = g16 + (int64_t)t * kDh;
    float* ot = gated + (int64_t)t * kDh;
    float* mt = mixed + (int64_t)t * kE;
    for (int i = threadIdx.x; i < kE; i += blockDim.x) {
        float acc = 0.0f;
#pragma unroll
        for (int c = 0; c < kHc; ++c) {
            const int j = c * kE + i;
            const float g = xt[j] * sigm_f(__half2float(gt[j]));
            ot[j] = g;
            acc += g;
        }
        mt[i] = 0.25f * acc;
    }
}

// hc write: R[c][d] += bo[d] * 2*sigmoid(inject[c]/4)   (all 4 streams)
__global__ void k_pfc_hc_write(float* __restrict__ R, const float* __restrict__ bo,
                               const float* __restrict__ inj, int64_t n) {
    for (int64_t i = blockIdx.x * (int64_t)blockDim.x + threadIdx.x; i < n;
         i += (int64_t)gridDim.x * blockDim.x) {
        const int t = (int)(i / kDh);
        const int j = (int)(i - (int64_t)t * kDh);
        const int c = j / kE;
        const int d = j - c * kE;
        R[i] += bo[(int64_t)t * kE + d] * 2.0f * sigm_f(inj[(int64_t)t * kHc + c] * 0.25f);
    }
}

// ---------------------------------------------------------------- GDN
// 4-tap depthwise conv over the chunk, sequential in t, one thread per channel, exact carry.
__global__ void k_pfc_gdn_conv(const __half* __restrict__ qkv, const float* __restrict__ w,
                               float* __restrict__ st, __half* __restrict__ y, int C) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= kQkvW) return;
    float* h = st + (size_t)c * 4;
    float h0 = h[0], h1 = h[1], h2 = h[2];
    const float* wc = w + (size_t)c * 4;
    for (int t = 0; t < C; ++t) {
        const float x = __half2float(qkv[(int64_t)t * kQkvW + c]);
        const float sum = wc[0] * h0 + wc[1] * h1 + wc[2] * h2 + wc[3] * x;
        h0 = h1;
        h1 = h2;
        h2 = x;
        y[(int64_t)t * kQkvW + c] = __float2half_rn(silu_f(sum));
    }
    h[0] = h0;
    h[1] = h1;
    h[2] = h2;
}

// alpha/beta per (token, local v head): beta = sigmoid(sb), glogit = softplus(sa + dt)*ssm_a
__global__ void k_pfc_gdn_ab(const float* __restrict__ mixed, const uint16_t* __restrict__ alphab,
                             const uint16_t* __restrict__ betab, const float* __restrict__ ssm_a,
                             const float* __restrict__ dtv, float* __restrict__ ab, int C) {
    const int t = blockIdx.x;
    const int lv = blockIdx.y;  // local v head
    const uint16_t* arow = alphab + (size_t)lv * kE;
    const uint16_t* brow = betab + (size_t)lv * kE;
    const float* xt = mixed + (int64_t)t * kE;
    float sa = 0.0f, sb = 0.0f;
    for (int i = threadIdx.x; i < kE; i += blockDim.x) {
        sa = fmaf(bf2f(arow[i]), xt[i], sa);
        sb = fmaf(bf2f(brow[i]), xt[i], sb);
    }
    sa = block_red(sa);
    __syncthreads();
    sb = block_red(sb);
    __syncthreads();
    if (threadIdx.x == 0) {
        const float v = sa + dtv[lv];
        const float sp = (v > 20.0f) ? v : __logf(1.0f + __expf(v));
        ab[(int64_t)t * 2 * kVH + lv] = sigm_f(sb);
        ab[(int64_t)t * 2 * kVH + kVH + lv] = sp * ssm_a[lv];
    }
}

// GDN SSM over the chunk: one block per local v head, one thread per column, S held in VRAM.
// Loads/stores the 128x128 state once for the whole chunk (the T=1 kernel does it per token).
__global__ void k_pfc_gdn_ssm(const __half* __restrict__ y, const __half* __restrict__ z16,
                              float* __restrict__ ssm_st, const float* __restrict__ ngam,
                              const float* __restrict__ ab, float* __restrict__ out, int C) {
    constexpr int kQKH  = gx::ActiveSpec::kLocQkHeads;
    constexpr int kKOff = kQKH * 128;
    constexpr int kVOff = 2 * kKOff;
    const int lv = blockIdx.x;
    const int lqh = lv % kQKH;
    const int tid = (int)threadIdx.x;  // 128 = column
    __shared__ float sk[128];
    __shared__ float sq[128];
    __shared__ float sc[2];
    float* S = ssm_st + (size_t)lv * 128 * 128;
    for (int t = 0; t < C; ++t) {
        const __half* yt = y + (int64_t)t * kQkvW;
        sk[tid] = __half2float(yt[kKOff + (size_t)lqh * 128 + tid]);
        sq[tid] = __half2float(yt[(size_t)lqh * 128 + tid]);
        float s2 = sk[tid] * sk[tid];
        s2 = block_red(s2);
        if (tid == 0) sc[0] = rsqrtf(s2 + gx::tp2::kRmsEps);
        __syncthreads();
        sk[tid] *= sc[0];
        float q2 = sq[tid] * sq[tid];
        q2 = block_red(q2);
        if (tid == 0) sc[1] = rsqrtf(q2 + gx::tp2::kRmsEps);
        __syncthreads();
        sq[tid] *= sc[1];
        const float beta = ab[(int64_t)t * 2 * kVH + lv];
        const float g = __expf(ab[(int64_t)t * 2 * kVH + kVH + lv]);
        const float v = __half2float(yt[kVOff + (size_t)lv * 128 + tid]);
        float kv = 0.0f;
        for (int i = 0; i < 128; ++i) kv = fmaf(S[(size_t)i * 128 + tid], sk[i], kv);
        const float delta = (v - g * kv) * beta;
        for (int i = 0; i < 128; ++i) {
            float* sp = &S[(size_t)i * 128 + tid];
            *sp = fmaf(g, *sp, sk[i] * delta);
        }
        float o = 0.0f;
        for (int i = 0; i < 128; ++i) o = fmaf(S[(size_t)i * 128 + tid], sq[i], o);
        const float ov = o * rsqrtf(128.0f);
        float ss = ov * ov;
        ss = block_red(ss);
        if (tid == 0) sc[0] = rsqrtf(ss / 128.0f + gx::tp2::kRmsEps);
        __syncthreads();
        const int gi = lv * 128 + tid;
        out[(int64_t)t * kGateW + gi] =
            ov * sc[0] * ngam[tid] * sigm_f(__half2float(z16[(int64_t)t * kGateW + gi]));
    }
}

}  // namespace pfch
namespace pfch {

// ---------------------------------------------------------------- QSA chunk kernels
// 44.26: the per-token QSA path is 14 launches/token; here the whole chunk goes through one
// launch per (stage, sub-block).  Arithmetic is copied op-for-op from k_qsa_prep_fused /
// k_idx_q / k_idx_k_append / k_idx_score / k_idx_select / k_qsa_attn_split / merge.
static constexpr int kSub = 256;  // 45.7l: QSA sub-block (was 64).  Q.score is
                                         // sub_cap*nbmax*4 B/card: 9.4 MiB at 34K,
                                         // 134 MiB at 1M (capped to 128 rows there)
static constexpr int kSpl = gx::tp2::kQsaSplits;

struct PfQsa {
    float* qf = nullptr;    // [C][kQW]     normed+roped q (f32, attention input)
    float* ik = nullptr;    // [C][512]     indexer q (4 heads x 128)
    float* part = nullptr;  // [kSub][kQH][kSpl][2+kHD] attention parts
    float* score = nullptr; // [kSub][nbmax]
    // 45.7i: select_v2 scratch (2048-bin histogram, per-token meta, candidate list)
    uint32_t* sel2_hist = nullptr;  // [kSub][kSel2Bins]
    uint32_t* sel2_meta = nullptr;  // [kSub][4]
    uint32_t* sel2_ck = nullptr;    // [kSub][kSel2Cap]
    int32_t* sel2_cb = nullptr;     // [kSub][kSel2Cap]
    // Wave 7A.2: GQA-8 query-pair union scratch (2.5 MiB/card on 35B; 0 B on QFN)
    int* pair_uid = nullptr;        // [(kSub+1)/2][2 * kIdxW]
    uint8_t* pair_ufl = nullptr;    // [(kSub+1)/2][2 * kIdxW]
    int* pair_un = nullptr;         // [(kSub+1)/2]
    // Stage 6 Wave 6.4: head-major FP16 Q buffer for 64x128 long-context WMMA scorer (<= 1 MiB, nbmax >= 16384 only)
    __half* ik16 = nullptr;
    int ik16_stride = 0;
    int nbmax = 0;
    int score_rows = 0;  // 45.7l: rows actually allocated in `score` (== sub_cap)
    int sub_cap = 0;     // 45.7l: runtime sub-block width in tokens (<= score_rows)
    int pair_cap = 0;    // §50.5 Wave 2b: max tokens supported in single-launch pair_uid/ufl/un
};

static void pf_qsa_free(PfQsa& Q) {
    if (Q.qf) { hipFree(Q.qf); Q.qf = nullptr; }
    if (Q.ik) { hipFree(Q.ik); Q.ik = nullptr; }
    if (Q.part) { hipFree(Q.part); Q.part = nullptr; }
    if (Q.score) { hipFree(Q.score); Q.score = nullptr; }
    if (Q.sel2_hist) { hipFree(Q.sel2_hist); Q.sel2_hist = nullptr; }
    if (Q.sel2_meta) { hipFree(Q.sel2_meta); Q.sel2_meta = nullptr; }
    if (Q.sel2_ck) { hipFree(Q.sel2_ck); Q.sel2_ck = nullptr; }
    if (Q.sel2_cb) { hipFree(Q.sel2_cb); Q.sel2_cb = nullptr; }
    if (Q.pair_uid) { hipFree(Q.pair_uid); Q.pair_uid = nullptr; }
    if (Q.pair_ufl) { hipFree(Q.pair_ufl); Q.pair_ufl = nullptr; }
    if (Q.pair_un)  { hipFree(Q.pair_un);  Q.pair_un  = nullptr; }
    if (Q.ik16)     { hipFree(Q.ik16);     Q.ik16     = nullptr; }
    Q.ik16_stride = 0;
    Q.nbmax = 0;
    Q.score_rows = 0;
    Q.sub_cap = 0;
    Q.pair_cap = 0;
}

static bool pf_qsa_alloc(PfQsa& Q, int Ccap, int nbmax, hipStream_t s, bool kv_i8_on = false) {
    pf_qsa_free(Q);
    bool ok = true;
    auto al = [&](void** p, size_t bytes, const char* what) {
        if (!ok) return;
        if (hipMalloc(p, bytes) != hipSuccess) {
            std::printf("prefill: qsa alloc failed at %s (%zu B)\n", what, bytes);
            ok = false;
            return;
        }
        hipMemsetAsync(*p, 0, bytes, s);
    };
    al((void**)&Q.qf, (size_t)Ccap * kQW * 4, "qf");
    al((void**)&Q.ik, (size_t)Ccap * 512 * 4, "ik");
    // 45.7l: the sub-block width is a VRAM decision, not a constant.  `score` is the only
    // quadratic term (sub_cap x nbmax x 4 B): 9.4 MiB/card at 34K/128K; nbmax > 65536 triggers
    // the 128-row cap past 256K ctx (134 MiB at 1M).  sub_cap <= score_rows is the launch invariant.
    int rows = ((nbmax > 0 ? nbmax : 1) > 65536 && kSub > 128) ? 128 : kSub;
    bool pair12_ok = false;
    if constexpr ((kIs35B && gx::ActiveSpec::kGqaRatio == 8) || gx::ActiveSpec::kGqaRatio == 12) {
        const char* qoe = std::getenv("GX_PF_QSA_OLD");
        const bool qsa_old = (qoe && *qoe && *qoe != '0');
        if ((gx_s503::s503_mask() & 2) != 0 && !qsa_old && !pf_lo_on()) {
            const int nb_e = nbmax > 0 ? nbmax : 1;
            if constexpr (gx::ActiveSpec::kGqaRatio == 12) {
                if (kv_i8_on) {
                    // §50.5 Wave 2b: 1024-row indexer up to 64K ctx halves idx_p2p syncs & sub-blocks
                    rows = (nb_e <= 16384) ? 1024 : ((nb_e <= 40960) ? 512 : 256);
                    pair12_ok = true;
                }
            } else if constexpr (gx::ActiveSpec::kTP > 1) {
                rows = (nb_e <= 40960) ? 1024 : ((nb_e <= 65536) ? 512 : 256);
            } else {
                rows = (nb_e <= 40960) ? 512 : 256;
            }
            if (rows > Ccap) rows = Ccap;
        }
    }
    Q.score_rows = rows;
    Q.sub_cap = rows;
    {
        const char* qoe = std::getenv("GX_PF_QSA_OLD");
        const bool qsa_old = (qoe && *qoe && *qoe != '0');
        const bool nosplit_ok = !qsa_old && ((gx_w6d4::w6d4_mask() & 4) != 0) && !pf_lo_on();
        const bool skip_part = kIs35B && nosplit_ok;
        if (!skip_part) {
            const int part_rows = (!kIs35B && (nosplit_ok || pair12_ok) && rows > 64) ? 64 : rows;
            al((void**)&Q.part, (size_t)part_rows * kQH * kSpl * (2 + kHD) * 4, "part");
        }
    }
    Q.nbmax = nbmax > 0 ? nbmax : 1;
    if (ok && Q.nbmax >= 16384) {
        const int istr = (rows + 15) & ~15;
        __half* p16 = nullptr;
        if (hipMalloc(&p16, (size_t)4 * (size_t)istr * 128u * sizeof(__half)) == hipSuccess && p16) {
            Q.ik16 = p16;
            Q.ik16_stride = istr;
        }
    }
    al((void**)&Q.score, (size_t)rows * Q.nbmax * 4, "score");
    al((void**)&Q.sel2_hist, gx::pf_idx::pf_idx_sel2_hist_elems(rows) * 4, "sel2_hist");
    al((void**)&Q.sel2_meta, gx::pf_idx::pf_idx_sel2_meta_elems(rows) * 4, "sel2_meta");
    al((void**)&Q.sel2_ck, gx::pf_idx::pf_idx_sel2_cand_elems(rows) * 4, "sel2_ck");
    al((void**)&Q.sel2_cb, gx::pf_idx::pf_idx_sel2_cand_elems(rows) * 4, "sel2_cb");
    if constexpr (gx::ActiveSpec::kGqaRatio == 8 || gx::ActiveSpec::kGqaRatio == 12) {
        const int p_rows = (gx::ActiveSpec::kGqaRatio == 12 && pair12_ok) ? Ccap : rows;
        const size_t np = (size_t)((p_rows + 1) / 2);
        const size_t nq = (gx::ActiveSpec::kGqaRatio == 8) ? (size_t)((rows + 3) / 4) : 0u;
        const size_t u_elems = std::max(np * (size_t)(2 * kIdxW), nq * (size_t)(4 * kIdxW));
        al((void**)&Q.pair_uid, u_elems * sizeof(int), "pair_uid");
        al((void**)&Q.pair_ufl, u_elems * sizeof(uint8_t), "pair_ufl");
        al((void**)&Q.pair_un,  std::max(np, nq) * sizeof(int), "pair_un");
        Q.pair_cap = p_rows;
    }
    if (!ok) { pf_qsa_free(Q); return false; }
    return true;
}

// RMSNorm + NEOX rope over the first 64 dims of one W-wide head (copies k_idx_q / the q-head
// part of k_qsa_prep_fused exactly).  grid (tokens, heads), W threads.
template <int W>
__global__ void k_pfc_qrope(const __half* __restrict__ src, float* __restrict__ dst,
                            const float* __restrict__ gamma, int hstride, int tstride, int pos0,
                            const gx::vis::MropePos3D* __restrict__ pos3d = nullptr,
                            int pos3d_base = 0, int n_pos3d = 0, int32_t prev_delta = 0,
                            gx::vis::MropeOpenGrp prev_open = gx::vis::kInactiveOpenGrp) {
    const int t = blockIdx.x;
    const int h = blockIdx.y;
    const int i = threadIdx.x;
    const int pos = pos0 + t;
    const __half* srow = src + (int64_t)t * tstride + (int64_t)h * hstride;
    float* drow = dst + (int64_t)t * tstride + (int64_t)h * hstride;
    __shared__ float sm[W];
    const float x = __half2float(srow[i]);
    sm[i] = x * x;
    __syncthreads();
    for (int s = W >> 1; s > 0; s >>= 1) {
        if (i < s) sm[i] += sm[i + s];
        __syncthreads();
    }
    const float r = rsqrtf(sm[0] * (1.0f / (float)W) + gx::tp2::kRmsEps);
    sm[i] = x * r * gamma[i];
    __syncthreads();
    if (i < (gx::tp2::kNrot >> 1)) {
        const int a = i, b = i + (gx::tp2::kNrot >> 1);
        const int rpos = pf_mrope_pos(pos, i, pos3d, pos3d_base, n_pos3d, prev_delta, prev_open);
        const float th =
            (float)rpos * __powf(gx::tp2::kRopeBase, -2.0f * (float)i / (float)gx::tp2::kNrot);
        const float cs = __cosf(th), sn = __sinf(th);
        const float xa = sm[a], xb = sm[b];
        sm[a] = xa * cs - xb * sn;
        sm[b] = xa * sn + xb * cs;
    }
    __syncthreads();
    drow[i] = sm[i];
}

// k/v append for the single local kv head: block per token, 256 threads.  k is normed+roped in
// shared memory (gamma = attn_k_norm), v is written raw; both honour the int8 two-tier layout.
__global__ void k_pfc_kv_append(const Args A, const __half* __restrict__ k16,
                                const __half* __restrict__ v16, int pos0,
                                const gx::vis::MropePos3D* __restrict__ pos3d = nullptr,
                                int pos3d_base = 0, int n_pos3d = 0, int32_t prev_delta = 0,
                                gx::vis::MropeOpenGrp prev_open = gx::vis::kInactiveOpenGrp) {
    constexpr int kLKV = gx::tp2::kLocKvHeads;
    const int t = blockIdx.x;
    const int kvh = (kLKV == 1) ? 0 : (int)blockIdx.y;
    const int i = threadIdx.x;
    const int pos = pos0 + t;
    __shared__ float sm[kHD];
    __shared__ float smv[gx::tp2::kAllowNvfp4Kv ? kHD : 1];
    __shared__ float s2[2];
    const int64_t row_off = ((int64_t)t * kLKV + kvh) * kHD;
    const float x = __half2float(k16[row_off + i]);
    sm[i] = x * x;
    __syncthreads();
    for (int s = kHD >> 1; s > 0; s >>= 1) {
        if (i < s) sm[i] += sm[i + s];
        __syncthreads();
    }
    const float* gamma = (const float*)A.lay[0].k_norm;
    const float r = rsqrtf(sm[0] * (1.0f / (float)kHD) + gx::tp2::kRmsEps);
    sm[i] = x * r * gamma[i];
    __syncthreads();
    if (i < (gx::tp2::kNrot >> 1)) {
        const int a = i, b = i + (gx::tp2::kNrot >> 1);
        const int rpos = pf_mrope_pos(pos, i, pos3d, pos3d_base, n_pos3d, prev_delta, prev_open);
        const float th =
            (float)rpos * __powf(gx::tp2::kRopeBase, -2.0f * (float)i / (float)gx::tp2::kNrot);
        const float cs = __cosf(th), sn = __sinf(th);
        const float xa = sm[a], xb = sm[b];
        sm[a] = xa * cs - xb * sn;
        sm[b] = xa * sn + xb * cs;
    }
    __syncthreads();
    const float vf = __half2float(v16[row_off + i]);
    if (A.kv_i8) {
        bool done4 = false;
        if constexpr (gx::tp2::kAllowNvfp4Kv) {
            if (A.kv_i8 == 2) {
                smv[i] = vf;
                __syncthreads();
                gx::tp2::kv4_store_pair(A, sm, smv, pos, kvh);
                done4 = true;
            }
        }
        if (!done4) {
            kv8_store(sm, gx::tp2::kv8_kw(A, pos, kvh), gx::tp2::kv8_ksw(A, pos, kvh), kHD);
            __syncthreads();
            sm[i] = vf;
            __syncthreads();
            kv8_store(sm, gx::tp2::kv8_vw(A, pos, kvh), gx::tp2::kv8_vsw(A, pos, kvh), kHD);
        }
    } else {
        const int64_t fo = ((int64_t)gx::tp2::kv_fp16_head(A, kvh) * kMaxPos + pos) * kHD + i;
        A.kc[fo] = __float2half_rn(sm[i]);
        A.vc[fo] = v16[row_off + i];
    }
}

// indexer k append + block-4 pool, sequential over the chunk (the 3-deep tail is a carry chain).
__global__ void k_pfc_idxk_append(const float* __restrict__ kraw, const float* __restrict__ gamma,
                                  __half* __restrict__ pool, float* __restrict__ dead,
                                  float* __restrict__ tail, int pos0, int nt,
                                  const gx::vis::MropePos3D* __restrict__ pos3d = nullptr,
                                  int pos3d_base = 0, int n_pos3d = 0, int32_t prev_delta = 0,
                                  gx::vis::MropeOpenGrp prev_open = gx::vis::kInactiveOpenGrp) {
    const int t = (int)threadIdx.x;  // 128
    __shared__ float sm[128];
    if (!kraw || !gamma || !pool || !dead || !tail) return;
    for (int k = 0; k < nt; ++k) {
        const int pos = pos0 + k;
        const float v = __half2float(__float2half_rn(kraw[(int64_t)k * 128 + t]));
        const int pb = pos & 3;
        if (pos > 0 && pb < 3) {
            tail[pb * 128 + t] = v;
            continue;
        }
        const float s = (pos == 0) ? (4.0f * v)
                                   : (((tail[0 * 128 + t] + tail[1 * 128 + t]) + tail[2 * 128 + t]) + v);
        const float mean = s * 0.25f;
        __syncthreads();
        sm[t] = mean * mean;
        __syncthreads();
        for (int q = 64; q > 0; q >>= 1) {
            if (t < q) sm[t] += sm[t + q];
            __syncthreads();
        }
        const float r = rsqrtf(sm[0] * (1.0f / 128.0f) + gx::tp2::kRmsEps);
        sm[t] = r * mean * gamma[t];
        __syncthreads();
        if (t < (gx::tp2::kNrot >> 1)) {
            const int a = t, b = t + (gx::tp2::kNrot >> 1);
            const int rp = (pos == 0)
                               ? 0
                               : pf_mrope_pos(4 * (pos >> 2), t, pos3d, pos3d_base, n_pos3d,
                                              prev_delta, prev_open);
            const float th =
                (float)rp * __powf(gx::tp2::kRopeBase, -2.0f * (float)t / (float)gx::tp2::kNrot);
            const float cs = __cosf(th), sn = __sinf(th);
            const float xa = sm[a], xb = sm[b];
            sm[a] = xa * cs - xb * sn;
            sm[b] = xa * sn + xb * cs;
        }
        __syncthreads();
        const int blk = pos >> 2;
        pool[(size_t)blk * 128 + t] = __float2half(sm[t]);
        if (pos == 0) dead[t] = sm[t];
        __syncthreads();
    }
}

// Block scores for every token of the sub-block: same body as k_idx_score with a token axis.
__global__ void k_pfc_idx_score(const __half* __restrict__ pool, const float* __restrict__ dead,
                                const float* __restrict__ q, int nbmax, int pos0, int nt,
                                float* __restrict__ score) {
    const int tk = blockIdx.x;
    if (tk >= nt) return;
    const int n_kv = pos0 + tk + 1;
    const int nb = (n_kv + 3) >> 2;
    const int bend = nb < nbmax ? nb : nbmax;
    const float* qa = q + (int64_t)tk * 512;
    float* sc = score + (int64_t)tk * nbmax;
    for (int b = (int)(blockIdx.y * blockDim.x + threadIdx.x); b < bend;
         b += (int)(gridDim.y * blockDim.x)) {
        const bool part = (b == nb - 1) && ((n_kv & 3) != 0);
        const __half* kk = pool + (size_t)b * 128;
        float s = 0.0f;
        for (int h = 0; h < 4; ++h) {
            const float* qh = qa + (size_t)h * 128;
            float d = 0.0f;
            if (part) {
                for (int i = 0; i < 128; ++i) d = fmaf(qh[i], dead[i], d);
            } else {
                for (int i = 0; i < 128; ++i) d = fmaf(qh[i], __half2float(kk[i]), d);
            }
            s += fmaxf(d, 0.0f);
        }
        sc[b] = part ? (s + 1e9f) : s;
    }
}

// One block per token: exact copy of k_idx_select (4 radix passes + two chunked scans).
__global__ void k_pfc_idx_select(const float* __restrict__ score, int nbmax, int width, int pos0,
                                 int nt, int* __restrict__ sel, int* __restrict__ nsel) {
    const int tk = blockIdx.x;
    if (tk >= nt) return;
    const int tid = (int)threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    const int nw = (int)(blockDim.x >> 5);
    const int n_kv = pos0 + tk + 1;
    int* out = sel + (int64_t)tk * width;
    if (n_kv <= width) {
        if (tid == 0) nsel[tk] = 0;
        return;
    }
    const float* score_t = score + (int64_t)tk * nbmax;
    const int nb = (n_kv + 3) >> 2;
    const int tailw = (n_kv & 3) ? (n_kv & 3) : 4;
    unsigned thr = 0u;
    for (int bit = 31; bit >= 0; --bit) {
        const unsigned cand = thr | (1u << bit);
        int cnt = 0;
        for (int b = tid; b < nb; b += (int)blockDim.x) {
            if (idx_ordkey(score_t[b]) >= cand) cnt += (b == nb - 1) ? tailw : 4;
        }
        cnt = (int)block_red((float)cnt);
        if (cnt >= width) thr = cand;
        __syncthreads();
    }
    __shared__ int sw[32];
    __shared__ int soff[33];
    int base = 0;
    for (int start = 0; start < nb; start += (int)blockDim.x) {
        const int b = start + tid;
        int w = 0;
        if (b < nb) {
            const unsigned k = idx_ordkey(score_t[b]);
            if (k > thr) w = (b == nb - 1) ? tailw : 4;
        }
        int inc = w;
#pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const int v = __shfl_up_sync(0xFFFFFFFFFFFFFFFFull, inc, off);
            if (lane >= off) inc += v;
        }
        if (lane == 31) sw[wid] = inc;
        __syncthreads();
        if (tid == 0) {
            int acc = 0;
            for (int i = 0; i < nw; ++i) {
                soff[i] = acc;
                acc += sw[i];
            }
            soff[nw] = acc;
        }
        __syncthreads();
        const int at = base + soff[wid] + (inc - w);
        if (w)
            for (int c = 0; c < w; ++c) {
                const int po = at + c;
                if (po >= 0 && po < width) out[po] = b * 4 + c;
            }
        base += soff[nw];
        __syncthreads();
    }
    const int need = width - base;
    if (need > 0) {
        int used = 0;
        for (int start = 0; start < nb; start += (int)blockDim.x) {
            const int b = start + tid;
            int w = 0;
            if (b < nb) {
                const unsigned k = idx_ordkey(score_t[b]);
                if (k == thr) w = (b == nb - 1) ? tailw : 4;
            }
            int inc = w;
#pragma unroll
            for (int off = 1; off < 32; off <<= 1) {
                const int v = __shfl_up_sync(0xFFFFFFFFFFFFFFFFull, inc, off);
                if (lane >= off) inc += v;
            }
            if (lane == 31) sw[wid] = inc;
            __syncthreads();
            if (tid == 0) {
                int acc = 0;
                for (int i = 0; i < nw; ++i) {
                    soff[i] = acc;
                    acc += sw[i];
                }
                soff[nw] = acc;
            }
            __syncthreads();
            const int at = used + soff[wid] + (inc - w);
            if (w) {
                for (int c = 0; c < w; ++c) {
                    const int pos = at + c;
                    if (pos < need) out[base + pos] = b * 4 + c;
                }
            }
            used += soff[nw];
            __syncthreads();
            if (used >= need) break;
        }
    }
    if (tid == 0) nsel[tk] = base < width ? base : width;
}

// Causal FlashAttention over the chunk's cells: grid (tokens, head, split), 256 threads.
__global__ void k_pfc_attn_split(const Args A, const float* __restrict__ qf,
                                 const int* __restrict__ sel, const int* __restrict__ nsel,
                                 int pos0, int nt, float* __restrict__ part) {
    const int tk = blockIdx.x;
    if (tk >= nt) return;
    const int h = (int)blockIdx.y;
    const int si = (int)blockIdx.z;
    const int tid = (int)threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    const int nw = (int)(blockDim.x >> 5);
    const int dim = tid;
    float* pt = part + (((int64_t)tk * kQH + h) * kSpl + si) * (2 + kHD);
    const int nselv = nsel ? nsel[tk] : -1;
    const int sparse = (nselv > 0) ? 1 : 0;
    const int pos = pos0 + tk;
    const int n = sparse ? nselv : (pos + 1);
    const int* st = sel ? (sel + (int64_t)tk * kIdxW) : nullptr;
    const int span = (n + kSpl - 1) / kSpl;
    const int s0 = si * span;
    if (s0 >= n) {
        pt[2 + dim] = 0.0f;
        if (tid == 0) {
            pt[0] = -1e30f;
            pt[1] = 0.0f;
        }
        return;
    }
    const int s1 = min(n, s0 + span);
    const float* q = qf + (int64_t)tk * kQW + (size_t)h * 512;
    extern __shared__ float sh[];  // kQsaTile score slots
    __shared__ float w[8], w_sum[8];  // §49.4: separate max/sum scratchpads (eliminates WAR race)
    float m = -1e30f;
    float l = 0.0f;
    float acc = 0.0f;
    for (int t0 = s0; t0 < s1; t0 += gx::tp2::kQsaTile) {
        const int cnt = min(gx::tp2::kQsaTile, s1 - t0);
        __syncthreads();
        for (int j = wid; j < cnt; j += nw) {
            float sc = kv_cell_dot(A, q, sparse ? st[t0 + j] : (t0 + j), lane, gx::tp2::kv_local_head(h));
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) sc += __shfl_down(sc, off);
            if (lane == 0) sh[j] = sc * 0.0625f;
        }
        __syncthreads();
        float tmax = -1e30f;
        for (int j = tid; j < cnt; j += (int)blockDim.x) tmax = fmaxf(tmax, sh[j]);
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) tmax = fmaxf(tmax, __shfl_xor(tmax, off));
        if (lane == 0) w[wid] = tmax;
        __syncthreads();
        tmax = w[0];
        for (int i = 1; i < nw; ++i) tmax = fmaxf(tmax, w[i]);
        const float mnew = fmaxf(m, tmax);
        const float alpha = __expf(m - mnew);
        float tsum = 0.0f;
        for (int j = tid; j < cnt; j += (int)blockDim.x) {
            const float e = __expf(sh[j] - mnew);
            sh[j] = e;
            tsum += e;
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) tsum += __shfl_xor(tsum, off);
        if (lane == 0) w_sum[wid] = tsum;
        __syncthreads();
        tsum = 0.0f;
        for (int i = 0; i < nw; ++i) tsum += w_sum[i];
        float a = acc * alpha;
        for (int j = 0; j < cnt; ++j)
            a = fmaf(sh[j], kv_cell_v(A, sparse ? st[t0 + j] : (t0 + j), dim, gx::tp2::kv_local_head(h)), a);
        acc = a;
        m = mnew;
        l = l * alpha + tsum;
    }
    pt[2 + dim] = acc;
    if (tid == 0) {
        pt[0] = m;
        pt[1] = l;
    }
}

// Merge the splits and apply the sigmoid(gate) epilogue.  grid (tokens, heads), 256 threads.
__global__ void k_pfc_attn_merge(const float* __restrict__ part, const float* __restrict__ qf,
                                 int nt, float* __restrict__ out) {
    const int tk = blockIdx.x;
    if (tk >= nt) return;
    const int h = (int)blockIdx.y;
    const int dim = (int)threadIdx.x;
    const float* base = part + (((int64_t)tk * kQH + h) * kSpl) * (2 + kHD);
    float m = -1e30f;
    for (int si = 0; si < kSpl; ++si) m = fmaxf(m, base[(size_t)si * (2 + kHD) + 0]);
    float l = 0.0f;
    float acc = 0.0f;
    for (int si = 0; si < kSpl; ++si) {
        const float* p = base + (size_t)si * (2 + kHD);
        const float wgt = __expf(p[0] - m);
        l += wgt * p[1];
        acc = fmaf(wgt, p[2 + dim], acc);
    }
    const float* q = qf + (int64_t)tk * kQW + (size_t)h * 512;
    out[(int64_t)tk * kOW + (size_t)h * kHD + dim] = (acc / l) * sigm_f(q[kHD + dim]);
}

}  // namespace pfch

// ================================================================ 44.26 Phase 4B-5 section C
// Grouped-by-expert MoE (router -> deterministic-enough buckets -> per-expert quarter tiles),
// the shared expert, and the layer-1 PLE chain, all over a C-token chunk.
namespace pfch {

// ---------------------------------------------------------------- MoE scratch
struct PfMoe {
    float* rl = nullptr;     // [Ccap][512]      router logits (f32)
    int* ids = nullptr;      // [Ccap*kTK]       selected global expert ids
    float* rw = nullptr;     // [Ccap*kTK]       normalised router weights
    int* ecnt = nullptr;     // [kLocE]          tokens per local expert
    int* eoff = nullptr;     // [kLocE+1]        bucket slot offsets
    int* efill = nullptr;    // [kLocE]          running fill counters
    int* etok = nullptr;     // [Ccap*kTK]       token owning a bucket slot
    float* ew = nullptr;     // [Ccap*kTK]       weight owning a bucket slot
    float* hb = nullptr;     // [Ccap*kTK][kFF]  expert hidden (f32)
    float* shh = nullptr;    // [Ccap][kFF]      shared-expert hidden (f32)
    __half* sh16 = nullptr;  // [Ccap][kFF]      shared-expert hidden (f16, down-GEMM input)
    // 44.48: when non-null, host-resident experts are read from this per-layer DMA staging buffer
    // instead of the mapped-host pool.  Set on the host copy before each MoE launch (the kernels
    // take PfMoe by value) and never freed here — the DMA buffer belongs to PfRun.
    const void* ex_host_vram = nullptr;
    gx_s503::MoeTilePlan s503_plan{};  // §50.3 flat-tile MoE schedule (~12 KB on 35B; null on QFN)
};

static inline void pf_moe_plan_free(gx_s503::MoeTilePlan& pl) {
    if (pl.tile_exp)    { hipFree(pl.tile_exp);    pl.tile_exp = nullptr; }
    if (pl.tile_sbase)  { hipFree(pl.tile_sbase);  pl.tile_sbase = nullptr; }
    if (pl.total_tiles) { hipFree(pl.total_tiles); pl.total_tiles = nullptr; }
    pl.cap_tiles = 0;
}

static inline bool pf_moe_plan_alloc(gx_s503::MoeTilePlan& pl, int64_t slots, hipStream_t s) {
    pf_moe_plan_free(pl);
    const int cap = (int)(slots / 128) + kLocE + 16;
    if (hipMalloc((void**)&pl.tile_exp, (size_t)cap * 4) != hipSuccess ||
        hipMalloc((void**)&pl.tile_sbase, (size_t)cap * 4) != hipSuccess ||
        hipMalloc((void**)&pl.total_tiles, 4) != hipSuccess) {
        pf_moe_plan_free(pl);
        return false;
    }
    pl.cap_tiles = cap;
    if (s) hipMemsetAsync(pl.total_tiles, 0, 4, s);
    return true;
}

// 44.48: expert pointer resolution, identical to gx::tp2::tp2_ex_range but with an optional
// staging override for the host slot.  `host_vram` is the contiguous per-layer DMA copy of the
// host-resident experts (slot i at i * stride), or null for the mapped host pool.
__device__ __forceinline__ const uint8_t* pf_ex_ptr(const gx::tp2::LayerAddr& L, const void* host_vram,
                                                    int j) {
    static_assert(gx::ActiveSpec::kLocExp <= gx::kExOvfBase,
                  "Wave D0 ex_ovf sentinel requires ActiveSpec::kLocExp <= kExOvfBase");
    const int s = L.ex_loc ? L.ex_loc[j] : j;
    const int64_t stride = L.ex_gb + L.ex_ub + L.ex_db;
    if (s >= gx::kExOvfBase) return (const uint8_t*)L.ex_ovf + (int64_t)(s - gx::kExOvfBase) * stride;
    if (s >= 0) return (const uint8_t*)L.ex_vram + (int64_t)s * stride;
    const uint8_t* hb = host_vram ? (const uint8_t*)host_vram : (const uint8_t*)L.ex_host;
    if (!hb) return nullptr;
    return hb + (int64_t)(-s - 1) * stride;
}

static inline bool pf_moe_alloc(PfMoe& Mo, int Ccap, hipStream_t s) {
    const int64_t slots = (int64_t)Ccap * kTK;
    auto al = [&](void** p, size_t bytes, const char* what) -> bool {
        if (hipMalloc(p, bytes) != hipSuccess) {
            std::printf("prefill: pf_moe_alloc failed on %s (%zu B)\n", what, bytes);
            return false;
        }
        hipMemsetAsync(*p, 0, bytes, s);
        return true;
    };
    if (!al((void**)&Mo.ids, (size_t)slots * 4, "router ids")) return false;
    if (!al((void**)&Mo.rw, (size_t)slots * 4, "router weights")) return false;
    if (!al((void**)&Mo.ecnt, (size_t)kLocE * 4, "expert counts")) return false;
    if (!al((void**)&Mo.eoff, (size_t)(kLocE + 1) * 4, "expert offsets")) return false;
    if (!al((void**)&Mo.efill, (size_t)kLocE * 4, "expert fill")) return false;
    if (!al((void**)&Mo.etok, (size_t)slots * 4, "bucket tokens")) return false;
    if (!al((void**)&Mo.ew, (size_t)slots * 4, "bucket weights")) return false;
    if (!al((void**)&Mo.hb, (size_t)slots * kFF * 4, "expert hidden")) return false;
    if (!pf_moe_plan_alloc(Mo.s503_plan, slots, s)) return false;
    return true;
}

static inline void pf_moe_free(PfMoe& Mo) {
    pf_moe_plan_free(Mo.s503_plan);
    void** ps[] = {(void**)&Mo.rl,  (void**)&Mo.ids,  (void**)&Mo.rw,  (void**)&Mo.ecnt,
                   (void**)&Mo.eoff, (void**)&Mo.efill, (void**)&Mo.etok, (void**)&Mo.ew,
                   (void**)&Mo.hb,  (void**)&Mo.shh,  (void**)&Mo.sh16};
    for (void** p : ps)
        if (*p) { hipFree(*p); *p = nullptr; }
}


// ================================================================ 45.6c layer-major super-window
// Chunk-major runs [chunk(C) -> layer(0..N-1)], so at 34K every layer's experts see only nt <= C
// tokens: the weights are re-read once per chunk (16x at 34K) and host-resident experts are
// re-streamed over PCIe once per chunk (16x).  Layer-major runs
// [window(W) -> layer(0..N-1) -> micro-chunk(C)] inside the SAME PfC arena: attention/QSA/GDN still
// execute micro-chunk by micro-chunk in exact causal order, but each layer's routed MoE runs ONCE
// over all nw window tokens (full 64-token WMMA tiles) and its host-expert DMA stages ONCE.
// Bit-exactness: k_pfc_moe_gu_wmma_v3 / k_pfc_moe_down_wmma_v3 are per-(token,expert) with int32
// fixed-point atomics (kPfRoutedScale = 2^17), so the ten-expert sum is an exact integer sum and is
// independent of bucket order/batching (verified from prefill_moe_wmma_v3.hip: the accumulator is a
// single-slot dot per column, one atomicAdd per (token,rank)).
struct PfLm {
    int W = 0;                  // window capacity in tokens (0 = not available)
    int C = 0;                  // micro-chunk size the buffers were sized for
    float* R_win[2] = {nullptr, nullptr};    // [W][kDh] fp32 residual stream
    __half* ffn_xh[2] = {nullptr, nullptr};  // [W][kE]  post-attn FFN input (f16)
    int32_t* routed[2] = {nullptr, nullptr}; // [W][kE]  int32 fixed-point routed output
    // Wave 3A (A-19): save shared-expert output + gate + HC inject from L1 so L3 skips
    // duplicate pfc_hc_read(1) + shared-expert GEMMs (0-ULP bit-exact with chunk-major).
    float* ffn_sh[2] = {nullptr, nullptr};   // [W][kE]  shared expert down output (f32)
    float* ffn_shg[2] = {nullptr, nullptr};  // [W]      sigmoid(shared gate)
    float* ffn_inj[2] = {nullptr, nullptr};  // [W][kHc] FFN-site HC inject weights
    // Wave 3A + 6D.4: 4 AR slots (0,1 Attn L1; 2,3 FFN L3) for fused cross-layer L3+L1 overlap.
    float* bo1[2] = {nullptr, nullptr};              // [C][kE]
    float* bounce1[2] = {nullptr, nullptr};          // [C][kE]
    uint16_t* bo_bf16_1[2] = {nullptr, nullptr};     // [C][kE]
    uint16_t* bounce_bf16_1[2] = {nullptr, nullptr}; // [C][kE]
    float* bo2[2] = {nullptr, nullptr};              // [C][kE]
    float* bounce2[2] = {nullptr, nullptr};          // [C][kE]
    uint16_t* bo_bf16_2[2] = {nullptr, nullptr};     // [C][kE]
    uint16_t* bounce_bf16_2[2] = {nullptr, nullptr}; // [C][kE]
    float* bo3[2] = {nullptr, nullptr};              // [C][kE]
    float* bounce3[2] = {nullptr, nullptr};          // [C][kE]
    uint16_t* bo_bf16_3[2] = {nullptr, nullptr};     // [C][kE]
    uint16_t* bounce_bf16_3[2] = {nullptr, nullptr}; // [C][kE]
    float* inj1[2] = {nullptr, nullptr};             // [C][kHc]
    PfMoe Mo[2];                             // window-sized router ids + bucket + hb
    float* hs_win = nullptr;                 // pinned host [W][kDh]
    float* hp_win = nullptr;                 // pinned host [W][kE]
    float* hs_win2 = nullptr;                // lazy 2nd pinned host slot [W][kDh] for multi-window overlap
    float* hp_win2 = nullptr;                // lazy 2nd pinned host slot [W][kE]
    hipEvent_t h2d_done[2][2] = {{nullptr, nullptr}, {nullptr, nullptr}};  // [wslot][card] H2D completion
};

static void pf_lm_free(PfLm& Lm, int r) {
    if (r >= 0) {
        auto f = [](void** p) { if (*p) { hipFree(*p); *p = nullptr; } };
        f((void**)&Lm.R_win[r]);
        f((void**)&Lm.ffn_xh[r]);
        f((void**)&Lm.routed[r]);
        f((void**)&Lm.ffn_sh[r]);
        f((void**)&Lm.ffn_shg[r]);
        f((void**)&Lm.ffn_inj[r]);
        f((void**)&Lm.bo1[r]);
        f((void**)&Lm.bounce1[r]);
        f((void**)&Lm.bo_bf16_1[r]);
        f((void**)&Lm.bounce_bf16_1[r]);
        f((void**)&Lm.bo2[r]);
        f((void**)&Lm.bounce2[r]);
        f((void**)&Lm.bo_bf16_2[r]);
        f((void**)&Lm.bounce_bf16_2[r]);
        f((void**)&Lm.bo3[r]);
        f((void**)&Lm.bounce3[r]);
        f((void**)&Lm.bo_bf16_3[r]);
        f((void**)&Lm.bounce_bf16_3[r]);
        f((void**)&Lm.inj1[r]);
        f((void**)&Lm.Mo[r].ids);
        f((void**)&Lm.Mo[r].rw);
        f((void**)&Lm.Mo[r].ecnt);
        f((void**)&Lm.Mo[r].eoff);
        f((void**)&Lm.Mo[r].efill);
        f((void**)&Lm.Mo[r].etok);
        f((void**)&Lm.Mo[r].ew);
        f((void**)&Lm.Mo[r].hb);
        pf_moe_plan_free(Lm.Mo[r].s503_plan);
        for (int sl = 0; sl < 2; ++sl) {
            if (Lm.h2d_done[sl][r]) { (void)hipEventDestroy(Lm.h2d_done[sl][r]); Lm.h2d_done[sl][r] = nullptr; }
        }
    }
    if (Lm.hs_win) { (void)hipHostFree(Lm.hs_win); Lm.hs_win = nullptr; }
    if (Lm.hp_win) { (void)hipHostFree(Lm.hp_win); Lm.hp_win = nullptr; }
    if (Lm.hs_win2) { (void)hipHostFree(Lm.hs_win2); Lm.hs_win2 = nullptr; }
    if (Lm.hp_win2) { (void)hipHostFree(Lm.hp_win2); Lm.hp_win2 = nullptr; }
    Lm.W = 0;
}

// ~81 KB/token of device-resident window state (R 40 + xh 5 + routed 10 + ffn_sh 10 + hb 12.5 +
// ids/rw/etok/ew 2.5 KB) + ~30 KB/Ccap for 2-slot AR buffers + 192 MiB post-PfC headroom floor.
static constexpr size_t kLmTokB_s = (size_t)kDh * 4u + (size_t)kE * 10u + 4u + (size_t)kHc * 4u +
                                    (size_t)kTK * (16u + (size_t)kFF * 2u);
static constexpr size_t kLmArB_s  = (kIs35B && gx::ActiveSpec::kTP == 1)
                                    ? 0u
                                    : ((size_t)kE * 36u + (size_t)kHc * 4u);
static constexpr size_t kLmHeadroom_s     = (size_t)512u * 1024u * 1024u;
static constexpr size_t kLmHeadroomCuda_s = (size_t)768u * 1024u * 1024u;
static bool g_pf_cuda_moe_pending = false;

static inline size_t pf_vram_headroom_bytes() noexcept {
    return g_pf_cuda_moe_pending ? kLmHeadroomCuda_s : kLmHeadroom_s;
}

static bool pf_lm_fits(const int* devs, int W, int C = 2048, size_t reclaim_b = 0) {
    const size_t need = (size_t)W * kLmTokB_s + (size_t)C * kLmArB_s + pf_vram_headroom_bytes();
    for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
        if (hipSetDevice(devs[r]) != hipSuccess) return false;
        size_t fr = 0, tot = 0;
        if (hipMemGetInfo(&fr, &tot) != hipSuccess) return false;
        if (fr + reclaim_b < need) return false;
    }
    return true;
}

static bool pf_lm_alloc(PfLm& Lm, int W, int C, const int* devs) {
    Lm.W = W;
    Lm.C = C;
    auto al = [](void** p, size_t b, const char* what) -> bool {
        if (hipMalloc(p, b) != hipSuccess) {
            std::printf("prefill: lm alloc failed on %s (%zu B)\n", what, b);
            return false;
        }
        return true;
    };
    for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
        if (hipSetDevice(devs[r]) != hipSuccess) return false;
        PfMoe& Mw = Lm.Mo[r];
        if (!al((void**)&Lm.R_win[r], (size_t)W * kDh * 4, "lm R_win")) return false;
        if (!al((void**)&Lm.ffn_xh[r], (size_t)W * kE * 2, "lm ffn_xh")) return false;
        if (!al((void**)&Lm.routed[r], (size_t)W * kE * 4, "lm routed")) return false;
        if (!al((void**)&Lm.ffn_sh[r], (size_t)W * kE * 4, "lm ffn_sh")) return false;
        if (!al((void**)&Lm.ffn_shg[r], (size_t)W * 4, "lm ffn_shg")) return false;
        if (!al((void**)&Lm.ffn_inj[r], (size_t)W * kHc * 4, "lm ffn_inj")) return false;
        if constexpr (!(kIs35B && gx::ActiveSpec::kTP == 1)) {
            if (!al((void**)&Lm.bo1[r], (size_t)C * kE * 4, "lm bo1")) return false;
            if (!al((void**)&Lm.bounce1[r], (size_t)C * kE * 4, "lm bounce1")) return false;
            if (!al((void**)&Lm.bo_bf16_1[r], (size_t)C * kE * 2, "lm bo_bf16_1")) return false;
            if (!al((void**)&Lm.bounce_bf16_1[r], (size_t)C * kE * 2, "lm bounce_bf16_1")) return false;
            if (!al((void**)&Lm.bo2[r], (size_t)C * kE * 4, "lm bo2")) return false;
            if (!al((void**)&Lm.bounce2[r], (size_t)C * kE * 4, "lm bounce2")) return false;
            if (!al((void**)&Lm.bo_bf16_2[r], (size_t)C * kE * 2, "lm bo_bf16_2")) return false;
            if (!al((void**)&Lm.bounce_bf16_2[r], (size_t)C * kE * 2, "lm bounce_bf16_2")) return false;
            if (!al((void**)&Lm.bo3[r], (size_t)C * kE * 4, "lm bo3")) return false;
            if (!al((void**)&Lm.bounce3[r], (size_t)C * kE * 4, "lm bounce3")) return false;
            if (!al((void**)&Lm.bo_bf16_3[r], (size_t)C * kE * 2, "lm bo_bf16_3")) return false;
            if (!al((void**)&Lm.bounce_bf16_3[r], (size_t)C * kE * 2, "lm bounce_bf16_3")) return false;
            if (!al((void**)&Lm.inj1[r], (size_t)C * kHc * 4, "lm inj1")) return false;
        }
        if (!al((void**)&Mw.ids, (size_t)W * kTK * 4, "lm ids")) return false;
        if (!al((void**)&Mw.rw, (size_t)W * kTK * 4, "lm rw")) return false;
        if (!al((void**)&Mw.ecnt, (size_t)kLocE * 4, "lm ecnt")) return false;
        if (!al((void**)&Mw.eoff, (size_t)(kLocE + 1) * 4, "lm eoff")) return false;
        if (!al((void**)&Mw.efill, (size_t)kLocE * 4, "lm efill")) return false;
        if (!al((void**)&Mw.etok, (size_t)W * kTK * 4, "lm etok")) return false;
        if (!al((void**)&Mw.ew, (size_t)W * kTK * 4, "lm ew")) return false;
        if (!al((void**)&Mw.hb, (size_t)W * kTK * kFF * 2, "lm hb16")) return false;
        if (!pf_moe_plan_alloc(Mw.s503_plan, (int64_t)W * kTK, nullptr)) return false;
        for (int sl = 0; sl < 2; ++sl) {
            if (hipEventCreateWithFlags(&Lm.h2d_done[sl][r], hipEventDisableTiming) != hipSuccess) {
                std::printf("prefill: lm h2d_done event create failed\n");
                return false;
            }
        }
    }
    const size_t hsb = (size_t)W * kE * 4, hpb = (size_t)W * kE * 4;
    if (hipHostMalloc((void**)&Lm.hs_win, hsb, hipHostMallocPortable) != hipSuccess) {
        std::printf("prefill: lm host alloc failed (hs %zu B)\n", hsb);
        return false;
    }
    if (hipHostMalloc((void**)&Lm.hp_win, hpb, hipHostMallocPortable) != hipSuccess) {
        std::printf("prefill: lm host alloc failed (hp %zu B)\n", hpb);
        return false;
    }
    return true;
}

// ---------------------------------------------------------------- router top-10 per token
// Verbatim arithmetic of k_router_top10 (stable descending order, tie -> smaller id, softmax ove
// the selected logits, denominator floored at 2^-14), but one block per chunk token.
__global__ void k_pfc_top10(const float* __restrict__ rl, int nt, int* __restrict__ ids,
                            float* __restrict__ rw) {
    const int t = (int)blockIdx.x;
    if (t >= nt) return;
    constexpr int kExp = gx::tp2::kExperts;
    __shared__ float lg[kExp];
    __shared__ float pw[kTK];
    __shared__ int sel[kTK];
    const float* row = rl + (int64_t)t * kExp;
    for (int i = (int)threadIdx.x; i < kExp; i += (int)blockDim.x) lg[i] = row[i];
    __syncthreads();
    if (threadIdx.x < 32) {
        const int lane = (int)threadIdx.x;
        for (int k = 0; k < kTK; ++k) {
            float bv = -3.402823466e+38f;
            int bi = 0;
            for (int i = lane; i < kExp; i += 32) {
                const float v = lg[i];
                if (v > bv || (v == bv && i < bi)) { bv = v; bi = i; }
            }
            for (int off = 16; off > 0; off >>= 1) {
                const float ov = __shfl_down(bv, off);
                const int oi = __shfl_down(bi, off);
                if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
            }
            bv = __shfl(bv, 0);
            bi = __shfl(bi, 0);
            if (lane == 0) { sel[k] = bi; pw[k] = bv; lg[bi] = -3.402823466e+38f; }
            __syncwarp();
        }
        if (lane == 0) {
            float w[kTK], s = 0.0f;
            float mx = pw[0];
            for (int k = 0; k < kTK; ++k) { w[k] = expf(pw[k] - mx); s += w[k]; }
            const float den = s > (1.0f / 16384.0f) ? s : (1.0f / 16384.0f);
            for (int k = 0; k < kTK; ++k) {
                ids[(int64_t)t * kTK + k] = sel[k];
                rw[(int64_t)t * kTK + k] = w[k] / den;
            }
        }
    }
}

// ---------------------------------------------------------------- bucketing (counting sort)
// card `rank` owns every global expert id with (id & 1) == rank; local slot = id >> 1.
__global__ void k_pfc_bucket_count(const int* __restrict__ ids, int nt, int rank,
                                   int* __restrict__ ecnt, const uint16_t* __restrict__ ex_map) {
    const int i = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= nt * kTK) return;
    const int e = ids[i];
    const int m = ex_map ? (int)ex_map[e] : e;   // §45.1 owner permutation
    if (!gx::tp2::tp_owns_expert(m, rank)) return;
    atomicAdd(&ecnt[gx::tp2::tp_local_expert(m)], 1);
}

__global__ void k_pfc_bucket_prefix(int* __restrict__ ecnt, int* __restrict__ eoff,
                                    int* __restrict__ efill, int nl) {
    if (threadIdx.x != 0) return;
    int acc = 0;
    for (int j = 0; j < nl; ++j) {
        eoff[j] = acc;
        acc += ecnt[j];
        efill[j] = 0;
    }
    eoff[nl] = acc;
}

__global__ void k_pfc_bucket_fill(const int* __restrict__ ids, const float* __restrict__ rw,
                                  int nt, int rank, int* __restrict__ eoff,
                                  int* __restrict__ efill, int* __restrict__ etok,
                                  float* __restrict__ ew, const uint16_t* __restrict__ ex_map) {
    const int i = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= nt * kTK) return;
    const int e = ids[i];
    const int m = ex_map ? (int)ex_map[e] : e;
    if (!gx::tp2::tp_owns_expert(m, rank)) return;
    const int j = gx::tp2::tp_local_expert(m);
    const int slot = eoff[j] + atomicAdd(&efill[j], 1);
    etok[slot] = i / kTK;
    ew[slot] = rw[i];
}

// ---------------------------------------------------------------- expert gate/up (one f16 tile)
// grid (kFF/8, kLocE), 256 threads: warp `wid` owns row blockIdx.x*8+wid for every token of its
// expert's bucket.  Native packs stream gx::iqmoe::dot32 straight from the quant block bank; the
// Q2_0 pack uses the SoA pool.  The tile is NOT used here -- the checkpoint blocks are read in
// place, which is what makes the MoE independent of the 64 MiB staging tile.
__global__ void k_pfc_moe_gu(const Args A, const PfMoe Mo, const float* __restrict__ mixed,
                             int nt) {
    const int j = (int)blockIdx.y;
    const int cnt = Mo.ecnt[j];
    if (cnt == 0) return;
    const int nw = (int)(blockDim.x >> 5);
    const int wid = (int)(threadIdx.x >> 5);
    const int lane = (int)(threadIdx.x & 31);
    const int r = (int)blockIdx.x * nw + wid;
    if (r >= kFF) return;
    const gx::tp2::LayerAddr& L = A.lay[0];
    const uint8_t* exg = nullptr;
    const uint8_t* exu = nullptr;
    int tg = 0, tu = 0;
    const bool native = (L.ex_gb != 0);
    if (native) {
        const uint8_t* ex = pf_ex_ptr(L, Mo.ex_host_vram, j);
        if (!ex) return;
        exg = ex + (int64_t)r * L.ex_rbg;
        exu = ex + L.ex_gb + (int64_t)r * L.ex_rbu;
        tg = (int)L.ex_gt;
        tu = (int)L.ex_ut;
    } else {
        const uint8_t* ex = (const uint8_t*)L.exps + (int64_t)j * gx::tp2::kExpertBytes;
        exg = ex;
        exu = ex + gx::tp2::kExpertMatBytes;
    }
    const int s0 = Mo.eoff[j];
    for (int si = 0; si < cnt; ++si) {
        const int slot = s0 + si;
        const float* x = mixed + (int64_t)Mo.etok[slot] * kE;
        if (native) {
            const int64_t nbs = kE >> 5;
            float ag = 0.0f, au = 0.0f;
            for (int64_t sb = lane; sb < nbs; sb += 32) {
                ag += gx::iqmoe::dot32(exg, sb, tg, x);
                au += gx::iqmoe::dot32(exu, sb, tu, x);
            }
            ag = gx::iqmoe::warp_sum(ag);
            au = gx::iqmoe::warp_sum(au);
            if (lane == 0) Mo.hb[(int64_t)slot * kFF + r] = silu_f(ag) * au;
        } else {
            float g1 = 0.0f, u1 = 0.0f;
            q2soa_rows_dot(exg, kFF, kE, r, 1, x, lane, &g1);
            q2soa_rows_dot(exu, kFF, kE, r, 1, x, lane, &u1);
            if (lane == 0) Mo.hb[(int64_t)slot * kFF + r] = silu_f(g1) * u1;
        }
    }
}

// ---------------------------------------------------------------- expert down (weighted scatter-add)
// grid (kE/8, kLocE), 256 threads.  Each (expert, row) warp walks its bucket and accumulates
// weight * dot into the token's `routed` row.  Different experts reach the same token from
// different blocks, so the combine is an atomicAdd; that changes only the float summation orde
// across the 10 selected experts, which is already different from the per-token reference path.
__global__ void k_pfc_moe_down(const Args A, const PfMoe Mo, int32_t* __restrict__ routed32,
                               int nt, uint32_t* __restrict__ dbgmax) {
    const int j = (int)blockIdx.y;
    const int cnt = Mo.ecnt[j];
    if (cnt == 0) return;
    const int nw = (int)(blockDim.x >> 5);
    const int wid = (int)(threadIdx.x >> 5);
    const int lane = (int)(threadIdx.x & 31);
    const int r = (int)blockIdx.x * nw + wid;
    if (r >= kE) return;
    const gx::tp2::LayerAddr& L = A.lay[0];
    const bool native = (L.ex_gb != 0);
    const uint8_t* exd = nullptr;
    int td = 0;
    if (native) {
        const uint8_t* ex = pf_ex_ptr(L, Mo.ex_host_vram, j);
        if (!ex) return;
        exd = ex + L.ex_gb + L.ex_ub + (int64_t)r * L.ex_rbd;
        td = (int)L.ex_dt;
    } else {
        exd = (const uint8_t*)L.exps + (int64_t)j * gx::tp2::kExpertBytes +
              2 * gx::tp2::kExpertMatBytes;
    }
    const int s0 = Mo.eoff[j];
    for (int si = 0; si < cnt; ++si) {
        const int slot = s0 + si;
        const float* h = Mo.hb + (int64_t)slot * kFF;
        float v = 0.0f;
        if (native) {
            const int64_t nbs = kFF >> 5;
            for (int64_t sb = lane; sb < nbs; sb += 32) v += gx::iqmoe::dot32(exd, sb, td, h);
            v = gx::iqmoe::warp_sum(v);
        } else {
            q2soa_rows_dot(exd, kE, kFF, r, 1, h, lane, &v);
        }
        if (lane == 0) {
            const float pv = Mo.ew[slot] * v;
            if (dbgmax) atomicMax(&dbgmax[0], __float_as_uint(fabsf(pv)));
            const float pvc = fmaxf(-1600.0f, fminf(1600.0f, pv));
            atomicAdd(&routed32[(int64_t)Mo.etok[slot] * kE + r],
                      __float2int_rn(pvc * kPfRoutedScale));
        }
    }
}

// ---------------------------------------------------------------- shared expert + combine
__global__ void k_pfc_swiglu_f32(const __half* __restrict__ g, const __half* __restrict__ u,
                                 float* __restrict__ out, int n) {
    const int i = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= n) return;
    const float gv = __half2float(g[i]);
    out[i] = gv * sigm_f(gv) * __half2float(u[i]);
}

// sh_gate = sigmoid(sum_j bf16(sh_inp[j]) * mixed[j])   (sh_inp is bf16 on every pack)
__global__ void k_pfc_sh_gate(const float* __restrict__ mixed, const void* __restrict__ sh_inp,
                              int nt, float* __restrict__ out) {
    const int t = (int)blockIdx.x;
    if (t >= nt) return;
    const uint16_t* w = (const uint16_t*)sh_inp;
    const float* x = mixed + (int64_t)t * kE;
    float s = 0.0f;
    for (int i = (int)threadIdx.x; i < kE; i += (int)blockDim.x) s = fmaf(bf2f(w[i]), x[i], s);
    s = block_red(s);
    if (threadIdx.x == 0) out[t] = sigm_f(s);
}

// block_out = routed + 0.5 * sigmoid(sh_gate) * sh_out   (0.5 because BOTH cards run the shared
// expert and the peer AR then sums the two halves bit-exactly -- see k_moe_combine).
__global__ void k_pfc_moe_combine(const float* __restrict__ routed, const float* __restrict__ sh32,
                                  const float* __restrict__ shg, float* __restrict__ bo, int n,
                                  int nt) {
    const int i = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= n) return;
    const int t = i / kE;
    (void)nt;
    bo[i] = routed[i] + (gx::tp2::kShScale * shg[t]) * sh32[i];
}

// §45.7e: the v3 down kernel accumulates the routed combine in fixed point (int32 at 1/16384) so
// the ten-expert sum is order independent.  This single kernel both decodes that accumulator back
// to f32 IN PLACE (so --pf-stage-test and the calibrators still see valid FP32 C.routed) and folds
// in the shared-expert term, which removes the old separate convert launch and the 8 MiB routed32
// buffer entirely.
// 45.7f: take the fixed-point words as int32_t (no float*->int32_t* alias, no sNaN reinterprets) and
// only pay the in-place FP32 writeback when a diagnostic inspects C.routed (saves 8 MiB/layer of dead
// GDDR6 writes at C=2048, 320 MiB/layer at W=32K).  g_pf_routed_wb is set by pf_stage_test().
static bool g_pf_routed_wb = false;
// 45.7h: the magnitude counters cost one atomicMax per routed term, so they only run when the
// operator asks for them (GX_PF_MAX=1) -- the values are recorded in the notes.
static bool pf_max_on() {
    static const bool v = [] {
        const char* e = std::getenv("GX_PF_MAX");
        return e && e[0] == '1';
    }();
    return v;
}

__global__ void k_pfc_moe_combine_i32(int32_t* __restrict__ routed_i32, const float* __restrict__ sh32,
                                      const float* __restrict__ shg, float* __restrict__ bo, int n,
                                      int nt, int writeback, uint32_t* __restrict__ dbgmax) {
    const int i = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= n) return;
    const int t = i / kE;
    (void)nt;
    const float rf = (float)routed_i32[i] * kPfRoutedInvScale;
    if (dbgmax) atomicMax(&dbgmax[1], __float_as_uint(fabsf(rf)));   // 45.7h one-shot
    if (writeback) routed_i32[i] = __float_as_int(rf);   // rf is finite: |rf| <= kTopK*1600
    bo[i] = rf + (gx::tp2::kShScale * shg[t]) * sh32[i];
}

// ---------------------------------------------------------------- PLE (layer 1 only)
struct PfPle {
    float* pkey = nullptr;    // [Ccap][kD]  ple_key @ ple_emb, normalised in place
    float* pval = nullptr;    // [Ccap][kE]  ple_value @ ple_emb
    float* psc = nullptr;     // [Ccap][4]   per-stream score
    float* pgate = nullptr;   // [Ccap][4]   per-stream gate
    __half* emb16 = nullptr;  // [Ccap][kE]  ple_emb staging for the GEMMs
};

static inline bool pf_ple_alloc(PfPle& Pl, int Ccap, hipStream_t s) {
    auto al = [&](void** p, size_t bytes, const char* what) -> bool {
        if (hipMalloc(p, bytes) != hipSuccess) {
            std::printf("prefill: pf_ple_alloc failed on %s (%zu B)\n", what, bytes);
            return false;
        }
        hipMemsetAsync(*p, 0, bytes, s);
        return true;
    };
    if (!al((void**)&Pl.pkey, (size_t)Ccap * kDh * 4, "ple key")) return false;
    if (!al((void**)&Pl.pval, (size_t)Ccap * kE * 4, "ple value")) return false;
    if (!al((void**)&Pl.psc, (size_t)Ccap * kHc * 4, "ple score")) return false;
    if (!al((void**)&Pl.pgate, (size_t)Ccap * kHc * 4, "ple gate")) return false;
    if (!al((void**)&Pl.emb16, (size_t)Ccap * kE * 2, "ple emb f16")) return false;
    return true;
}

static inline void pf_ple_free(PfPle& Pl) {
    void** ps[] = {(void**)&Pl.pkey, (void**)&Pl.pval, (void**)&Pl.psc, (void**)&Pl.pgate,
                   (void**)&Pl.emb16};
    for (void** p : ps)
        if (*p) { hipFree(*p); p = nullptr; }
}

// per (token, stream) RMSNorm with a [kD] gamma:  dst = src * r * gamma[c*kE+i]
__global__ void k_pfc_ple_norm_to(const float* __restrict__ src, const float* __restrict__ gamma,
                                  float* __restrict__ dst, int nt) {
    const int t = (int)blockIdx.x;
    const int c = (int)blockIdx.y;
    const int64_t base = (int64_t)t * kDh + (int64_t)c * kE;
    __shared__ float sm[256];
    const float* xs = src + base;
    float ss = 0.0f;
    for (int i = (int)threadIdx.x; i < kE; i += (int)blockDim.x) ss = fmaf(xs[i], xs[i], ss);
    sm[threadIdx.x] = ss;
    __syncthreads();
    for (int w = (int)(blockDim.x >> 1); w > 0; w >>= 1) {
        if ((int)threadIdx.x < w) sm[threadIdx.x] += sm[threadIdx.x + w];
        __syncthreads();
    }
    const float r = rsqrtf(sm[0] / (float)kE + kRmsEps);
    for (int i = (int)threadIdx.x; i < kE; i += (int)blockDim.x)
        dst[base + i] = xs[i] * r * gamma[(int64_t)c * kE + i];
}

// in-place per (token, stream) RMSNorm over the [kD] key buffe
__global__ void k_pfc_ple_norm(float* __restrict__ buf, const float* __restrict__ gamma, int nt) {
    const int t = (int)blockIdx.x;
    const int c = (int)blockIdx.y;
    const int64_t base = (int64_t)t * kDh + (int64_t)c * kE;
    __shared__ float sm[256];
    float* xs = buf + base;
    float ss = 0.0f;
    for (int i = (int)threadIdx.x; i < kE; i += (int)blockDim.x) ss = fmaf(xs[i], xs[i], ss);
    sm[threadIdx.x] = ss;
    __syncthreads();
    for (int w = (int)(blockDim.x >> 1); w > 0; w >>= 1) {
        if ((int)threadIdx.x < w) sm[threadIdx.x] += sm[threadIdx.x + w];
        __syncthreads();
    }
    const float r = rsqrtf(sm[0] / (float)kE + kRmsEps);
    for (int i = (int)threadIdx.x; i < kE; i += (blockDim.x))
        xs[i] = xs[i] * r * gamma[(int64_t)c * kE + i];
}

__global__ void k_pfc_ple_score(const float* __restrict__ key, const float* __restrict__ gated,
                                float* __restrict__ sc, int nt) {
    const int t = (int)blockIdx.x;
    const int c = (int)blockIdx.y;
    const int64_t base = (int64_t)t * kDh + (int64_t)c * kE;
    float s = 0.0f;
    for (int i = (int)threadIdx.x; i < kE; i += (int)blockDim.x)
        s = fmaf(key[base + i], gated[base + i], s);
    s = block_red(s);
    if (threadIdx.x == 0) sc[(int64_t)t * kHc + c] = s * rsqrtf((float)kE);
}

__global__ void k_pfc_ple_gate(const float* __restrict__ sc, float* __restrict__ gate, int n) {
    const int i = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= n) return;
    const float s = sc[i];
    const float mag = sqrtf(fabsf(s) > 1e-6f ? fabsf(s) : 1e-6f);
    const float sg = (s < 0.0f) ? -1.0f : (s > 0.0f ? 1.0f : 0.0f);
    gate[i] = sigm_f(sg * mag);
}

// gated[i] = value[i % kE] * gate[i / kE]
__global__ void k_pfc_ple_broadcast(const float* __restrict__ val, const float* __restrict__ gate,
                                    float* __restrict__ gated, int n) {
    const int i = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= n) return;
    const int t = i / kDh;
    const int r = i - t * kDh;
    gated[i] = val[(int64_t)t * kE + (r % kE)] * gate[(int64_t)t * kHc + (r / kE)];
}

// 4-tap depthwise conv over the 9-deep per-channel ring, taps (cur-9, cur-6, cur-3, cur):
//   R[t][i] += gated[t][i] + silu(sum_k w[i*4+k] * taps[k])
__global__ void k_pfc_ple_conv(const float* __restrict__ xn, const float* __restrict__ gated,
                               const __half* __restrict__ w, float* __restrict__ hist,
                               float* __restrict__ R, int nt) {
    const int i = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= kDh) return;
    float* h = hist + (int64_t)i * 9;
    const __half* wi = w + (int64_t)i * 4;
    const float w0 = __half2float(wi[0]), w1 = __half2float(wi[1]);
    const float w2 = __half2float(wi[2]), w3 = __half2float(wi[3]);
    for (int t = 0; t < nt; ++t) {
        const int64_t o = (int64_t)t * kDh + i;
        const float cur = xn[o];
        const float s = fmaf(w3, cur, fmaf(w2, h[6], fmaf(w1, h[3], w0 * h[0])));
        for (int r = 0; r < 8; ++r) h[r] = h[r + 1];
        h[8] = cur;
        R[o] += gated[o] + silu_f(s);
    }
}

}  // namespace pfch

// -----------------------------------------------------------------------------------------
// Â§44.26 Phase 4B-5 section D: the chunk driver.
//
// One chunk of `nt` prompt tokens goes through all 48 layers with one rocBLAS f16 GEMM pe
// projection (weights staged into the single 64 MiB tile), one copy-engine peer reduction pe
// half-layer, and exactly the incremental state the T=1 path writes (GDN conv ring, GDN SSM
// state, PLE 9-deep ring, int8 two-tier KV, block-4 indexer pool, cur_pos).
//
// Per-layer order (same as tp2_layer_phase):
//   [PLE if L==1] -> hc_read(site0) -> attn -> AR -> hc_write(site0)
//                 -> hc_read(site1) -> moe  -> AR -> hc_write(site1)
//
// The prompt's final token is NOT run here: prefill_chunked_timed keeps it on the T=1 path so
// the caller's base Args (R, logits_loc, am_val/am_idx) end up holding that token's result,
// exactly as the per-token arm leaves them.
// -----------------------------------------------------------------------------------------
namespace pfch {

static inline int pf_dbg_on() {
    static int v = -1;
    if (v < 0) {
        const char* e = getenv("GX_PF_DBG");
        v = e ? atoi(e) : 0;
    }
    return v;
}
#define PFDBG(...)                        \
    do {                                  \
        if (pf_dbg_on()) {                \
            std::printf(__VA_ARGS__);     \
            std::fflush(stdout);          \
        }                                 \
    } while (0)

__global__ void k_pfc_add(float* __restrict__ a, const float* __restrict__ b, long long n) {
    for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < n;
         i += (long long)gridDim.x * blockDim.x)
        a[i] += b[i];
}

// The gate half of a local q head (qg[t][h*512 + 256 + d]) is never normalised or roped, but the
// attention epilogue multiplies by sigmoid(gate), so it has to reach f32 as well.
__global__ void k_pfc_qgate_copy(const __half* __restrict__ qg, float* __restrict__ qf,
                                 long long n) {
    for (long long k = (long long)blockIdx.x * blockDim.x + threadIdx.x; k < n;
         k += (long long)gridDim.x * blockDim.x) {
        const int d = (int)(k % kHD);
        const long long rr = k / kHD;  // t*kQH + h
        const int h = (int)(rr % kQH);
        const long long t = rr / kQH;
        const long long i = t * kQW + (long long)h * 512 + kHD + d;
        qf[i] = __half2float(qg[i]);
    }
}

// mixed[d] = 0.25f * sum_c xn[c][d] * sigmoid(gate[c][d])   (accumulation order of k_hc_mixed_full)
__global__ void k_pfc_hc_mixed(const float* __restrict__ xn, const float* __restrict__ g32,
                               float* __restrict__ mixed, int C) {
    const int t = (int)blockIdx.x;
    const float* xt = xn + (int64_t)t * kDh;
    const float* gt = g32 + (int64_t)t * kDh;
    float* mt = mixed + (int64_t)t * kE;
    for (int i = (int)threadIdx.x; i < kE; i += (int)blockDim.x) {
        float acc = 0.0f;
#pragma unroll
        for (int c = 0; c < kHc; ++c) {
            const int j = c * kE + i;
            acc += xt[j] * sigm_f(gt[j]);
        }
        mt[i] = 0.25f * acc;
    }
}

static inline void pf_dbg_sync(Engine& E) {
    if (!pf_dbg_on()) return;
    for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
        hipSetDevice(E.c[r].dev);
        hipStreamSynchronize(E.st[r]);
    }
    std::printf("    synced\n");
    std::fflush(stdout);
}

#define PFSTEP(name)                                     \
    do {                                                 \
        if (pf_dbg_on() > 1) {                           \
            hipStreamSynchronize(s);                     \
            std::printf("      " name "\n");             \
            std::fflush(stdout);                         \
        }                                                \
    } while (0)

// Q8_0 SoA blob (the --hc-quant q8 layout): int8 codes [M][K] then one f16 scale per 32 values.
__global__ void k_pf_deq_q8s(const uint8_t* __restrict__ src, __half* __restrict__ dst, int M,
                             int K) {
    const int64_t n = (int64_t)M * K;
    const uint16_t* sc = (const uint16_t*)(src + n);
    for (int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; i < n;
         i += (int64_t)gridDim.x * blockDim.x) {
        const int64_t r = i / K;
        const int c = (int)(i - r * K);
        dst[i] = __float2half_rn(h2f(sc[r * (K / 32) + (c >> 5)]) * (float)(int8_t)src[i]);
    }
}

static inline bool pf_upload_q8s(Pf& P, const void* W, int M, int K, hipStream_t s) {
    const size_t bytes = (size_t)M * (size_t)K * 2;
    if (!W || bytes > P.tile_bytes) return false;
    const int64_t n = (int64_t)M * K;
    k_pf_deq_q8s<<<gx::tp2::grd((int)n, 256), 256, 0, s>>>((const uint8_t*)W, (__half*)P.tile, M, K);
    return true;
}

// ---------------------------------------------------------------- PfRun: per-card chunk state
static constexpr int kArEv = 128;  // copy-engine peer-reduction event ring (96 exchanges/chunk)
// 44.48: host-expert counts per card (filled by the harness right after expert_pool()) so the
// prefill stager can size its DMA buffers without seeing the harness-side PoolInfo.
static int g_pf_nhost[2] = {0, 0};          // max over layers (DMA buffer sizing)
static int g_pf_nhost_l[2][64] = {{0}};     // Ã‚Â§45.1 per-layer host-resident expert counts
static int64_t g_pf_stride_max[2] = {0, 0};
static inline void pf_set_ex_host(int r, int nhost, int64_t stride_max) {
    if (r < 0 || r > 1) return;
    g_pf_nhost[r] = nhost;
    g_pf_stride_max[r] = stride_max;
    for (int L = 0; L < 64; ++L) g_pf_nhost_l[r][L] = nhost;
}
// Ã‚Â§45.1: Ostinato gives every layer its own resident count, so the stager takes the vector.
static inline void pf_set_ex_host_layers(int r, const int* nhost_l, int nlayers) {
    if (r < 0 || r > 1 || !nhost_l) return;
    int mx = 0;
    for (int L = 0; L < nlayers && L < 64; ++L) {
        g_pf_nhost_l[r][L] = nhost_l[L];
        if (nhost_l[L] > mx) mx = nhost_l[L];
    }
    for (int L = nlayers; L < 64; ++L) g_pf_nhost_l[r][L] = 0;
    g_pf_nhost[r] = mx;
}
// §45.2 + Stage 3A: plain-CPU-RAM or zero-copy read-only GGUF mmap cold experts.
// A non-null host_cpu OR g_pf_mmap_on[r]==true means LH.ex_host is null (0 B GPU-pinned cold pool)
// and the stager pulls each layer's cold experts via PfPinDmaPipe into R.dma_buf[r].
struct PfMmapLayer {
    const uint8_t* g_ptr = nullptr;
    const uint8_t* u_ptr = nullptr;
    const uint8_t* d_ptr = nullptr;
    int g_fd = -1, u_fd = -1, d_fd = -1;
    int64_t g_off = 0, u_off = 0, d_off = 0;
};
static const void* g_pf_cpu_host[2] = {nullptr, nullptr};
static const int64_t* g_pf_host_off[2] = {nullptr, nullptr};
static bool g_pf_mmap_on[2] = {false, false};
static PfMmapLayer g_pf_mmap_lay[64];
static const uint16_t* g_pf_mmap_slot_ge[2] = {nullptr, nullptr};
static inline void pf_set_ex_cpu_host(int r, const void* host_cpu, const int64_t* host_off,
                                      int nlayers) {
    if (r < 0 || r > 1) return;
    g_pf_cpu_host[r] = host_cpu;
    g_pf_host_off[r] = host_off;
    (void)nlayers;
}
static inline void pf_set_ex_cpu_mmap(int r, bool on, const PfMmapLayer* lays,
                                      const uint16_t* slot_ge, int nlayers) {
    if (r < 0 || r > 1) return;
    g_pf_mmap_on[r] = on;
    g_pf_mmap_slot_ge[r] = on ? slot_ge : nullptr;
    if (on && lays) {
        for (int L = 0; L < nlayers && L < 64; ++L) g_pf_mmap_lay[L] = lays[L];
    }
}
static inline void pf_pread_all(int fd, void* dst, size_t nb, int64_t off) {
    size_t got = 0;
    while (got < nb) {
        const ssize_t n = ::pread(fd, (uint8_t*)dst + got, nb - got, (off_t)(off + (int64_t)got));
        if (n < 0) {
            if (errno == EINTR) continue;
            break;
        }
        if (n == 0) break;
        got += (size_t)n;
    }
}
static inline bool pf_mmap_use_memcpy() {
    static const bool v = []() {
        const char* e = std::getenv("GX_PF_MMAP_MEMCPY");
        return (e != nullptr && e[0] == '1');
    }();
    return v;
}
static inline int pf_mmap_pack_threads() {
    static const int v = []() {
        const char* e = std::getenv("GX_PF_MMAP_THREADS");
        if (e && *e) {
            const int n = std::atoi(e);
            if (n >= 1 && n <= 8) return n;
        }
        return 4;
    }();
    return v;
}
static inline void pf_pack_mmap_slice(const Engine& E, int c, int L, void* dst, int hs0, int count) {
    if (!dst || count <= 0 || hs0 < 0 || L < 0 || L >= 64 || !g_pf_mmap_slot_ge[c]) return;
    const gx::tp2::LayerAddr& LH = E.c[c].lay_h[(size_t)L];
    const int64_t gb = LH.ex_gb, ub = LH.ex_ub, db = LH.ex_db;
    const int64_t st = gb + ub + db;
    const PfMmapLayer& ML = g_pf_mmap_lay[L];
    const uint16_t* sge = g_pf_mmap_slot_ge[c] + (size_t)L * gx::ActiveSpec::kLocExp;
    struct GeHs { uint16_t ge; uint16_t local_idx; };
    GeHs ord[gx::ActiveSpec::kLocExp];
    const int max_c = gx::ActiveSpec::kLocExp - hs0;
    const int n = (count <= max_c) ? count : max_c;
    if (n <= 0) return;
    if (gx::nvw4_pf::nvw4_gate_may_activate() &&
        gx::nvw4_pf::try_pack_hybrid_slice(E, c, L, dst, hs0, n, g_pf_nhost_l, g_nlayers,
                                           ML, sge, pf_mmap_pack_threads())) {
        return;
    }
    for (int i = 0; i < n; ++i) ord[i] = {sge[hs0 + i], (uint16_t)i};
    std::sort(ord, ord + n, [](const GeHs& a, const GeHs& b) { return a.ge < b.ge; });
    uint8_t* out = (uint8_t*)dst;
    const bool use_pread = (!pf_mmap_use_memcpy() && ML.g_fd >= 0 && ML.u_fd >= 0 && ML.d_fd >= 0);
    const int total = 3 * n;
    std::atomic<int> next_task{0};
    auto worker = [&]() {
        while (true) {
            const int t = next_task.fetch_add(1, std::memory_order_relaxed);
            if (t >= total) break;
            const int m = t / n;
            const int i = t - m * n;
            const int64_t ge = (int64_t)ord[i].ge;
            uint8_t* base_out = out + (size_t)ord[i].local_idx * (size_t)st;
            if (m == 0) {
                if (use_pread) pf_pread_all(ML.g_fd, base_out, (size_t)gb, ML.g_off + ge * gb);
                else std::memcpy(base_out, ML.g_ptr + (size_t)ge * (size_t)gb, (size_t)gb);
            } else if (m == 1) {
                if (use_pread) pf_pread_all(ML.u_fd, base_out + (size_t)gb, (size_t)ub, ML.u_off + ge * ub);
                else std::memcpy(base_out + (size_t)gb, ML.u_ptr + (size_t)ge * (size_t)ub, (size_t)ub);
            } else {
                if (use_pread) pf_pread_all(ML.d_fd, base_out + (size_t)(gb + ub), (size_t)db, ML.d_off + ge * db);
                else std::memcpy(base_out + (size_t)(gb + ub), ML.d_ptr + (size_t)ge * (size_t)db, (size_t)db);
            }
        }
    };
    const int req = pf_mmap_pack_threads();
    const int nth = (n >= 8 && req > 1) ? std::min(req, total) : 1;
    if (nth <= 1) {
        worker();
    } else {
        std::thread ths[7];
        for (int ti = 0; ti < nth - 1; ++ti) ths[ti] = std::thread(worker);
        worker();
        for (int ti = 0; ti < nth - 1; ++ti) ths[ti].join();
    }
}
static inline void pf_pack_mmap_layer(const Engine& E, int c, int L, void* dst, int nhl) {
    pf_pack_mmap_slice(E, c, L, dst, 0, nhl);
}
static inline size_t pf_pin_tile_bytes() {
    static const size_t v = []() -> size_t {
        const char* e = std::getenv("GX_PF_PIN_TILE_MIB");
        if (e && *e) {
            const int m = std::atoi(e);
            return (m <= 0) ? 0u : (size_t)m * (1024u * 1024u);
        }
        return 128u * 1024u * 1024u;  // Stage 6.5: 128 MiB/slot (512 MiB total vs 3.15 GiB on Q6_K_XL)
    }();
    return v;
}
// Ã‚Â§45.1: calibration tap (rank 0 only, while a CalStats sink is installed).
static gx::ost::CalStats* g_pf_cal = nullptr;
static inline void pf_set_cal(gx::ost::CalStats* c) { g_pf_cal = c; }
// 45.1-fix: per-token balance tap (L, ids[t*10..t*10+9], nt) so the held-out E[max(n0,n1)]
// metric is computed per token instead of from layer-summed hit counts.
typedef void (*PfBalTap)(int, const int*, int);
static PfBalTap g_pf_bal_tap = nullptr;
static inline void pf_set_bal_tap(PfBalTap t) { g_pf_bal_tap = t; }
// §47.1 Wave D0: pre-alloc callback releases decode overflow slab in O(1) before PfRun VRAM alloc.
using PfPreAllocCb = void (*)(Engine&);
static PfPreAllocCb g_pf_pre_alloc_cb = nullptr;
static inline void pf_set_pre_alloc_cb(PfPreAllocCb cb) { g_pf_pre_alloc_cb = cb; }
static inline bool pf_env_on(const char* name);   // defined below (44.48 uses it earlier)

__global__ void k_pfc_ecnt_acc(uint32_t* __restrict__ acc, const int* __restrict__ ecnt, int n) {
    const int i = (int)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) acc[i] += (uint32_t)ecnt[i];
}

static constexpr int kPfCMax = gx::ActiveSpec::kPfChunkMax;   // 44.48 / W7A.2

// 44.50: chunked-WY GDN (BT=32 exact decomposition + FP16->FP32 WMMA recurrence).
#include "prefill/prefill_gdn_wy.hip"

struct PfRun {
    Pf P[2];
    PfC C[2];
    PfQsa Q[2];
    PfMoe Mo[2];
    PfPle Pl[2];
    PfGdnWy GdnWy[2];  // 44.50: BT=32 chunked-WY GDN scratch (~63 MiB at C=2048)
    __half* qkv16[2];  // [Ccap][kQkvW]  qkv GEMM out (conv reads it)
    float* ao[2];      // [Ccap][kOW]    attention out (aout GEMM reads it)
    float* shg[2];     // [Ccap]         sigmoid(shared gate)
    float* hs[2];      // pinned host    embedding rows [Ccap][kD]
    float* hp[2];      // pinned host    ple rows       [Ccap][kE]
    hipEvent_t ev[2][kArEv];
    hipEvent_t evb[2][kArEv];  // copy-retired barrie
    // Wave 3A: Caminus-style SysEvent (hipEventReleaseToSystem) async push AR copy streams.
    hipStream_t ar_st[2] = {nullptr, nullptr};
    hipEvent_t ar_ready[4][2] = {{nullptr, nullptr}, {nullptr, nullptr}, {nullptr, nullptr}, {nullptr, nullptr}}; // [slot][card], system release
    hipEvent_t ar_done[4][2] = {{nullptr, nullptr}, {nullptr, nullptr}, {nullptr, nullptr}, {nullptr, nullptr}};  // [slot][card]
    hipEvent_t ar_read[4][2] = {{nullptr, nullptr}, {nullptr, nullptr}, {nullptr, nullptr}, {nullptr, nullptr}};  // [slot][card]
    bool ar_read_valid[4][2] = {{false, false}, {false, false}, {false, false}, {false, false}};
    // 44.48: async SDMA staging of the host-resident experts (mapped-host reads are ~10-20x slower
    // than a real copy).  One buffer per card, sized nhost * stride_max.
    void* dma_buf[2] = {nullptr, nullptr};
    size_t dma_bytes[2] = {0, 0};
    hipStream_t dma_st[2] = {nullptr, nullptr};
    hipEvent_t dma_ready[2] = {nullptr, nullptr};
    hipEvent_t dma_free[2] = {nullptr, nullptr};
    // Wave 3E + Stage 6.5: 2-slot tiled pinned host bounce ring for --cpu-moe-cold (0 extra VRAM,
    // capped at 128 MiB/slot = 256 MiB/card by default -> reclaims ~2.65 GiB DDR5 on UD-Q6_K_XL).
    void* dma_pin[2][2] = {{nullptr, nullptr}, {nullptr, nullptr}};
    size_t dma_pin_bytes[2] = {0, 0};
    hipEvent_t dma_pin_done[2][2] = {{nullptr, nullptr}, {nullptr, nullptr}};
    int ar_slot;
    PfLm Lm;                 // 45.6c layer-major super-window state
    int dev[2] = {-1, -1};   // 45.7l: hip device of each rank (helpers hop devices mid-stage)
    gx_w6d::PfHipBlasLt lt[2]; // Wave 6D.1: cached per-shape hipBLASLt + WMMA hybrid
    gx::v055::lt::TuningTable lt_table; // v0.5.5 P1: version-guarded static Tensile table (default OFF)
    std::unique_ptr<gx::v055::loan::PfLoanSession> loan_sess; // v0.5.5 P1: borrowed-slot cold-MoE ring (default OFF)
    int Ccap, nbmax;
    bool ready;
    // §47.1 Wave D0: per-layer prefill router hit histogram (48 KiB/card) & reclaimable VRAM flag.
    uint32_t* pf_ecnt_dev[2] = {nullptr, nullptr};
    uint32_t* pf_ecnt_pin[2] = {nullptr, nullptr};
    bool vram_live = false;
    // v0.3.5: Lazy per-rank device 3D M-RoPE coordinates (0 B allocated on text-only runs).
    gx::vis::MropePos3D* d_pos3d[2] = {nullptr, nullptr};
    int d_pos3d_cap[2] = {0, 0};
    bool mrope_active = false;
    int mrope_pos3d_base = 0;
    int mrope_n_pos3d = 0;
    int32_t mrope_prev_delta = 0;
    gx::vis::MropeOpenGrp mrope_prev_open = gx::vis::kInactiveOpenGrp;
};

static PfRun* g_pfr = nullptr;

// 44.55: card-0 residual of the chunk that just ran (null when no chunk state exists yet).
static inline const float* pf_chunk_residual(Engine& E) {
    (void)E;
    if (!g_pfr || !g_pfr->ready || !g_pfr->vram_live) return nullptr;
    return g_pfr->C[0].R;
}

static inline const float* pf_chunk_residual_card(Engine& E, int r) {
    (void)E;
    if (!g_pfr || !g_pfr->ready || !g_pfr->vram_live || r < 0 || r > 1) return nullptr;
    return g_pfr->C[r].R;
}

static inline const uint32_t* pf_last_ecnt(int r) {
    if (!g_pfr || r < 0 || r > 1) return nullptr;
    return g_pfr->pf_ecnt_pin[r];
}

// §47.1 Wave D0 (Zero-hipFree Shared Permanent Arena):
// PfRun keeps its VRAM scratch allocations permanently resident (0 hipFree / 0 hipMalloc across
// multi-turn decode<->prefill transitions, eliminating ROCm 10.2 slab-cache fragmentation and
// ensuring bit-identical deterministic overflow residency between --spec 0 and --spec 4).
struct PfBorrowSeg {
    void* ptr = nullptr;
    size_t bytes = 0;
};

static inline int pf_get_borrow_segs(int r, PfBorrowSeg* out, int cap) {
    if (!g_pfr || !g_pfr->ready || !g_pfr->vram_live || r < 0 || r > 1) return 0;
    int n = 0;
    auto add = [&](void* p, size_t b) {
        if (!p || b < (4u << 20) || n >= cap) return;
        const uintptr_t raw = (uintptr_t)p;
        const uintptr_t aligned = (raw + 255u) & ~(uintptr_t)255u;
        const size_t pad = (size_t)(aligned - raw);
        if (b <= pad + (2u << 20)) return;
        out[n++] = {(void*)aligned, b - pad};
    };
    // Exact permanently-allocated scratch buffers (all 100% dead between prefills):
    add(g_pfr->C[r].arena, g_pfr->C[r].arena_bytes);                      // ~666.6 MiB (C=2048)
    add(g_pfr->P[r].tile, g_pfr->P[r].tile_bytes);                        // 128.0 MiB
    add(g_pfr->dma_buf[r], g_pfr->dma_bytes[r]);                          // ~100-160 MiB
    if (g_pfr->Mo[r].hb)
        add(g_pfr->Mo[r].hb, (size_t)g_pfr->Ccap * kTK * kFF * 4u);       // 50.0 MiB (f32)
    if (g_pfr->Lm.W > 0) {
        const size_t W = (size_t)g_pfr->Lm.W;
        const size_t C = (size_t)g_pfr->Lm.C;
        add(g_pfr->Lm.R_win[r], W * kDh * 4u);                            // ~160-320 MiB
        add(g_pfr->Lm.Mo[r].hb, W * kTK * kFF * 2u);                      // 50-100 MiB (f16)
        add(g_pfr->Lm.routed[r], W * kE * 4u);                            // ~40-80 MiB
        add(g_pfr->Lm.ffn_sh[r], W * kE * 4u);                            // ~40-80 MiB
        add(g_pfr->Lm.ffn_xh[r], W * kE * 2u);                            // ~20-40 MiB
        // §50.4: expose Lm AR buffers (+180 MiB on QFN C=2048; 100% dead between prefills)
        add(g_pfr->Lm.bo1[r], C * kE * 4u);
        add(g_pfr->Lm.bo2[r], C * kE * 4u);
        add(g_pfr->Lm.bo3[r], C * kE * 4u);
        add(g_pfr->Lm.bounce1[r], C * kE * 4u);
        add(g_pfr->Lm.bounce2[r], C * kE * 4u);
        add(g_pfr->Lm.bounce3[r], C * kE * 4u);
        add(g_pfr->Lm.bo_bf16_1[r], C * kE * 2u);
        add(g_pfr->Lm.bo_bf16_2[r], C * kE * 2u);
        add(g_pfr->Lm.bo_bf16_3[r], C * kE * 2u);
        add(g_pfr->Lm.bounce_bf16_1[r], C * kE * 2u);
        add(g_pfr->Lm.bounce_bf16_2[r], C * kE * 2u);
        add(g_pfr->Lm.bounce_bf16_3[r], C * kE * 2u);
    }
    add(g_pfr->ao[r], (size_t)g_pfr->Ccap * kOW * 4u);                    // 24.0 MiB
    add(g_pfr->qkv16[r], (size_t)g_pfr->Ccap * kQkvW * 2u);               // 20.0 MiB
    // §50.5 Lever 1: reclaim additional 100%-dead prefill scratch (+226..282 MiB/card!)
    if (g_pfr->GdnWy[r].Ccap > 0) {
        const size_t n_hcd = (size_t)kVH * (size_t)g_pfr->GdnWy[r].Ccap * 128u;
        add(g_pfr->GdnWy[r].U,  n_hcd * sizeof(float));                   // 24.0 MiB
        add(g_pfr->GdnWy[r].W,  n_hcd * sizeof(_Float16));                // 12.0 MiB
        add(g_pfr->GdnWy[r].Qs, n_hcd * sizeof(_Float16));                // 12.0 MiB
        add(g_pfr->GdnWy[r].Kd, n_hcd * sizeof(_Float16));                // 12.0 MiB
    }
    add(g_pfr->Pl[r].pkey,  (size_t)g_pfr->Ccap * kDh * 4u);              // 80.0 MiB
    add(g_pfr->Pl[r].pval,  (size_t)g_pfr->Ccap * kE * 4u);               // 20.0 MiB
    add(g_pfr->Pl[r].emb16, (size_t)g_pfr->Ccap * kE * 2u);               // 10.0 MiB
    add(g_pfr->Q[r].qf,     (size_t)g_pfr->Ccap * kQW * 4u);              // 24.0 MiB
    add(g_pfr->Q[r].ik,     (size_t)g_pfr->Ccap * 512u * 4u);             //  4.0 MiB
    if (g_pfr->Q[r].score && g_pfr->Q[r].score_rows > 0 && g_pfr->Q[r].nbmax > 0)
        add(g_pfr->Q[r].score, (size_t)g_pfr->Q[r].score_rows * (size_t)g_pfr->Q[r].nbmax * 4u);
    return n;
}

static inline void pf_sync_before_borrow(Engine& E) {
    if (!g_pfr || !g_pfr->ready) return;
    for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
        GXH(hipSetDevice(E.c[r].dev));
        if (g_pfr->dma_st[r]) (void)hipStreamSynchronize(g_pfr->dma_st[r]);
        if (g_pfr->ar_st[r]) (void)hipStreamSynchronize(g_pfr->ar_st[r]);
        if (E.st[r]) GXH(hipStreamSynchronize(E.st[r]));
    }
}

static inline hipStream_t pf_get_dma_stream(int r) {
    if (!g_pfr || !g_pfr->ready || r < 0 || r > 1) return nullptr;
    return g_pfr->dma_st[r];
}

static inline hipStream_t pf_get_ar_stream(int r) {
    if (!g_pfr || !g_pfr->ready || r < 0 || r > 1) return nullptr;
    return g_pfr->ar_st[r];
}

// v0.3.5 Phase-0 Vision Borrowing Helpers (0 new Card-0 HIP streams, 0 hipMalloc):
inline void pf_fill_vis_borrow_info(int r, gx::vis::PfBorrowInfo& out) {
    out = gx::vis::PfBorrowInfo{};
    if (!g_pfr || !g_pfr->ready || r < 0 || r > 1) return;
    PfBorrowSeg segs[gx::vis::kMaxVisBorrowSegs];
    const int n = pf_get_borrow_segs(r, segs, gx::vis::kMaxVisBorrowSegs);
    out.n_segs = n;
    for (int i = 0; i < n; ++i) {
        out.seg_ptr[i] = segs[i].ptr;
        out.seg_bytes[i] = segs[i].bytes;
    }
    out.dma_pin[0] = g_pfr->dma_pin[r][0];
    out.dma_pin[1] = g_pfr->dma_pin[r][1];
    out.dma_pin_bytes = g_pfr->dma_pin_bytes[r];
}

inline hipStream_t pf_vis_copy_stream(int r) {
    if (!g_pfr || !g_pfr->ready || r < 0 || r > 1) return nullptr;
    return g_pfr->dma_st[r] ? g_pfr->dma_st[r] : g_pfr->ar_st[r];
}

static inline void pf_reclaim_zero(Engine& E, int r) {
    if (!g_pfr || !g_pfr->ready || r < 0 || r > 1) return;
    GXH(hipSetDevice(E.c[r].dev));
    if (g_pfr->dma_st[r]) (void)hipStreamSynchronize(g_pfr->dma_st[r]);
    if (g_pfr->ar_st[r]) (void)hipStreamSynchronize(g_pfr->ar_st[r]);
    hipStream_t s = E.st[r];
    if (g_pfr->C[r].arena && g_pfr->C[r].arena_bytes > 0)
        GXH(hipMemsetAsync(g_pfr->C[r].arena, 0, g_pfr->C[r].arena_bytes, s));
    if (g_pfr->Mo[r].hb)
        GXH(hipMemsetAsync(g_pfr->Mo[r].hb, 0, (size_t)g_pfr->Ccap * kTK * kFF * 4u, s));
    if (g_pfr->Pl[r].pkey)
        GXH(hipMemsetAsync(g_pfr->Pl[r].pkey, 0, (size_t)g_pfr->Ccap * kDh * 4u, s));
    if (g_pfr->Pl[r].pval)
        GXH(hipMemsetAsync(g_pfr->Pl[r].pval, 0, (size_t)g_pfr->Ccap * kE * 4u, s));
    if (g_pfr->Pl[r].emb16)
        GXH(hipMemsetAsync(g_pfr->Pl[r].emb16, 0, (size_t)g_pfr->Ccap * kE * 2u, s));
    if (g_pfr->Q[r].qf)
        GXH(hipMemsetAsync(g_pfr->Q[r].qf, 0, (size_t)g_pfr->Ccap * kQW * 4u, s));
    if (g_pfr->Q[r].ik)
        GXH(hipMemsetAsync(g_pfr->Q[r].ik, 0, (size_t)g_pfr->Ccap * 512u * 4u, s));
    if (g_pfr->Q[r].score && g_pfr->Q[r].score_rows > 0 && g_pfr->Q[r].nbmax > 0)
        GXH(hipMemsetAsync(g_pfr->Q[r].score, 0,
                           (size_t)g_pfr->Q[r].score_rows * (size_t)g_pfr->Q[r].nbmax * 4u, s));
    for (int sl = 0; sl < 4; ++sl) {
        g_pfr->ar_read_valid[sl][r] = false;
    }
    GXH(hipStreamSynchronize(s));
}

// Host view of the layer being run: the arguments the KERNELS take live in VRAM (A.lay), and
// reading them from the host costs a BAR access per field, so the stages read lay_h[L] instead.
static const LayerAddr* g_pf_lay = nullptr;

static void pf_run_free(PfRun& R) {
    if (R.loan_sess && R.loan_sess->active()) (void)R.loan_sess->restore_before_decode(false);
    R.loan_sess.reset();
    for (int r = 0; r < gx::ActiveSpec::kTP; ++r) R.lt[r].table = nullptr;
    R.lt_table.clear();
    for (int r = 0; r < gx::ActiveSpec::kTP; ++r) pf_gdn_wy_free(R.GdnWy[r]);
    for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
        if (R.dev[r] >= 0) (void)hipSetDevice(R.dev[r]);
        if (R.qkv16[r]) { hipFree(R.qkv16[r]); R.qkv16[r] = nullptr; }
        if (R.ao[r]) { hipFree(R.ao[r]); R.ao[r] = nullptr; }
        if (R.shg[r]) { hipFree(R.shg[r]); R.shg[r] = nullptr; }
        if (r == 0) {
            for (int sl = 0; sl < 2; ++sl) {
                if (R.hs[sl]) { hipHostFree(R.hs[sl]); R.hs[sl] = nullptr; }
                if (R.hp[sl]) { hipHostFree(R.hp[sl]); R.hp[sl] = nullptr; }
            }
        }
        if (R.dma_st[r]) { (void)hipStreamSynchronize(R.dma_st[r]); hipStreamDestroy(R.dma_st[r]); R.dma_st[r] = nullptr; }
        if (R.dma_buf[r]) { hipFree(R.dma_buf[r]); R.dma_buf[r] = nullptr; }
        R.dma_bytes[r] = 0;
        if (R.dma_ready[r]) { hipEventDestroy(R.dma_ready[r]); R.dma_ready[r] = nullptr; }
        if (R.dma_free[r]) { hipEventDestroy(R.dma_free[r]); R.dma_free[r] = nullptr; }
        for (int sl = 0; sl < 2; ++sl) {
            if (R.dma_pin_done[r][sl]) { hipEventDestroy(R.dma_pin_done[r][sl]); R.dma_pin_done[r][sl] = nullptr; }
            if (R.dma_pin[r][sl]) { hipHostFree(R.dma_pin[r][sl]); R.dma_pin[r][sl] = nullptr; }
        }
        R.dma_pin_bytes[r] = 0;
        if (R.ar_st[r]) { (void)hipStreamSynchronize(R.ar_st[r]); hipStreamDestroy(R.ar_st[r]); R.ar_st[r] = nullptr; }
        for (int sl = 0; sl < 4; ++sl) {
            if (R.ar_ready[sl][r]) { hipEventDestroy(R.ar_ready[sl][r]); R.ar_ready[sl][r] = nullptr; }
            if (R.ar_done[sl][r]) { hipEventDestroy(R.ar_done[sl][r]); R.ar_done[sl][r] = nullptr; }
            if (R.ar_read[sl][r]) { hipEventDestroy(R.ar_read[sl][r]); R.ar_read[sl][r] = nullptr; }
            R.ar_read_valid[sl][r] = false;
        }
        for (int k = 0; k < kArEv; ++k) {
            if (R.ev[r][k]) { hipEventDestroy(R.ev[r][k]); R.ev[r][k] = nullptr; }
            if (R.evb[r][k]) { hipEventDestroy(R.evb[r][k]); R.evb[r][k] = nullptr; }
        }
        pf_chunk_free(R.C[r]);
        pf_qsa_free(R.Q[r]);
        pf_moe_free(R.Mo[r]);
        pf_lm_free(R.Lm, r);
        pf_ple_free(R.Pl[r]);
        if (R.P[r].tile) { hipFree(R.P[r].tile); R.P[r].tile = nullptr; }
        R.lt[r].destroy();
        if (R.P[r].h) { rocblas_destroy_handle(R.P[r].h); R.P[r].h = nullptr; }
        if (R.pf_ecnt_dev[r]) { hipFree(R.pf_ecnt_dev[r]); R.pf_ecnt_dev[r] = nullptr; }
        if (R.pf_ecnt_pin[r]) { hipHostFree(R.pf_ecnt_pin[r]); R.pf_ecnt_pin[r] = nullptr; }
        if (R.d_pos3d[r]) { (void)hipFree(R.d_pos3d[r]); R.d_pos3d[r] = nullptr; }
        R.d_pos3d_cap[r] = 0;
        R.P[r].ready = false;
    }
    R.mrope_active = false;
    R.mrope_pos3d_base = 0;
    R.mrope_n_pos3d = 0;
    R.mrope_prev_delta = 0;
    R.mrope_prev_open = gx::vis::kInactiveOpenGrp;
    R.vram_live = false;
    R.ready = false;
    R.Ccap = 0;
}

static inline bool pf_gemm_f32c(Pf& P, const void* A, const __half* B, float* Cf, int M, int Cn,
                                int K, float beta, hipStream_t s,
                                gx_w6d::PfHipBlasLt* lt = nullptr);
static inline int pf_f32_on();
static inline int pf_rocblas_on();   // 44.45

// 44.44: warm every dense/HC/shexp f16x f16->f32 GEMM shape once so chunk 0 pays no Tensile JIT.
static void pf_warm_f16_shapes(Pf& P, hipStream_t s) {
    static const int shapes[][2] = {{kEmbd, kLR},   {kD, kLR},     {kLR, kD},     {kGdnQkvLoc, kEmbd},
                                    {kGdnGateLoc, kEmbd}, {kQsaQLoc, kEmbd}, {kQsaOutKLoc, kEmbd},
                                    {kFfn, kEmbd},  {kEmbd, kFfn},  {gx::tp2::kExperts, kEmbd},  {128, kEmbd},
                                    {kE, kE},       {kDh, kE}};
    for (unsigned i = 0; i < sizeof(shapes) / sizeof(shapes[0]); ++i) {
        const int M = shapes[i][0], K = shapes[i][1];
        const size_t aw = (size_t)M * K * 2, ab = (size_t)64 * K * 2, ac = (size_t)M * 64 * 4;
        if (aw > (size_t)64 << 20) continue;
        __half* dA = nullptr;
        __half* dB = nullptr;
        float* dC = nullptr;
        if (hipMalloc(&dA, aw) != hipSuccess) continue;
        if (hipMalloc(&dB, ab) != hipSuccess || hipMalloc(&dC, ac) != hipSuccess) {
            hipFree(dA);
            continue;
        }
        hipMemset(dA, 0, aw);
        hipMemset(dB, 0, ab);
        (void)pf_gemm_f32c(P, dA, dB, dC, M, 64, K, 0.0f, s);
        hipFree(dA);
        hipFree(dB);
        hipFree(dC);
    }
}

static bool pf_run_alloc(PfRun& R, Engine& E, int Ccap) {
    pf_run_free(R);
    R = PfRun{};
    const int nbmax = E.c[0].P.idx_blocks > 0 ? E.c[0].P.idx_blocks : 1;
    R.nbmax = nbmax;
    R.Ccap = Ccap;
    R.ar_slot = 0;
    std::printf("prefill: allocating WMMA chunk state for %d tokens/card "
                "(scratch ~%d MiB + %d MiB weight tile) at pos 0\n",
                Ccap, (int)(((int64_t)Ccap * (kDh * 4 * 2 + kDh * 2 * 2 + kE * 4 * 6) +
                             (int64_t)Ccap * kQkvW * 2) >> 20), 64);
    for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
        GXH(hipSetDevice(E.c[r].dev));
        hipStream_t s = E.st[r];
        R.dev[r] = E.c[r].dev;
        if (!pf_init(R.P[r], s, 128)) return false;
        if (!pf_chunk_alloc(R.C[r], Ccap, s)) return false;
        if (!pf_qsa_alloc(R.Q[r], Ccap, nbmax, s, E.c[r].P.kv_i8 != 0)) return false;
        if (!pf_moe_alloc(R.Mo[r], Ccap, s)) return false;
        if (!pf_ple_alloc(R.Pl[r], Ccap, s)) return false;
        if (hipMalloc((void**)&R.ao[r], (size_t)Ccap * kOW * 4) != hipSuccess) return false;
        if (hipMalloc((void**)&R.shg[r], (size_t)Ccap * 4) != hipSuccess) return false;
        if (r == 0) {
            for (int sl = 0; sl < 2; ++sl) {
                if (hipHostMalloc((void**)&R.hs[sl], (size_t)Ccap * kE * 4, hipHostMallocPortable) !=
                    hipSuccess) return false;
                if (hipHostMalloc((void**)&R.hp[sl], (size_t)Ccap * kE * 4, hipHostMallocPortable) !=
                    hipSuccess) return false;
            }
        }
        // 44.48: async expert staging buffer (graceful fallback to the mapped host pool).
        // 44.50: the async stager is ON BY DEFAULT.  The §44.48 divergence was the L0-copy
        // race (the wait was guarded by `L > 0`), fixed in 44.49; the three missing controls
        // (IQ3_S C=512 adapt-0 x2, v3.1 C=512, IQ3_S C=4096) all hit 3/3 in 44.50.
        // GX_PF_NO_DMA=1 reverts to the zero-copy mapped-host path.
        const bool cpu_cold = (g_pf_cpu_host[r] != nullptr) || g_pf_mmap_on[r];
        const bool dma_opt_in = cpu_cold || !pf_env_on("GX_PF_NO_DMA");
        if (dma_opt_in && g_pf_nhost[r] > 0 && g_pf_stride_max[r] > 0) {
            // v0.6.0-rc2 (F2): size R.dma_buf[r] to exact max_L(nhost_l[L] * stride[L]) across
            // spilled layers (never over-allocating using VRAM-only high-stride outlier layers),
            // and check live free VRAM against the 512 MiB (768 MiB w/ --cuda-moe) floor.
            size_t db_exact = 0;
            for (int L = 0; L < g_nlayers && L < 64 && L < (int)E.c[r].lay_h.size(); ++L) {
                const int nhl = g_pf_nhost_l[r][L];
                if (nhl <= 0) continue;
                const gx::tp2::LayerAddr& LH = E.c[r].lay_h[(size_t)L];
                const int64_t st = LH.ex_gb + LH.ex_ub + LH.ex_db;
                if (st > 0) {
                    const size_t lb = (size_t)nhl * (size_t)st;
                    if (lb > db_exact) db_exact = lb;
                }
            }
            const size_t db_raw = (size_t)g_pf_nhost[r] * (size_t)g_pf_stride_max[r];
            const size_t db = (db_exact > 0 && db_exact < db_raw) ? db_exact : db_raw;
            size_t fr = 0, tot = 0;
            const bool have_mem = (hipMemGetInfo(&fr, &tot) == hipSuccess);
            const size_t headroom_b = pf_vram_headroom_bytes();
            bool try_dma_alloc = true;
            if (have_mem && !cpu_cold && fr < db + headroom_b) {
                try_dma_alloc = false;
                std::printf("prefill: card %d skipping expert DMA buffer (%.1f MiB) to preserve %.0f MiB VRAM floor (free %.1f MiB), using mapped host pool\n",
                            r, db / 1048576.0, headroom_b / 1048576.0, fr / 1048576.0);
            } else if (have_mem && cpu_cold) {
                // GUARDRAILS §3.15: cpu_cold requires R.dma_buf[r] >= db_exact (no L.ex_host fallback).
                // Enforce hard safety floor (256 MiB w/ --cuda-moe, 16 MiB non-CUDA) to prevent KFD
                // 0x008012B0 SQC faults while preserving tight-VRAM non-CUDA IQ3_S compatibility.
                const size_t hard_floor = g_pf_cuda_moe_pending ? ((size_t)256u << 20)
                                                                : ((size_t)16u << 20);
                if (fr < db + hard_floor) {
                    std::printf("prefill: card %d FATAL: --cpu-moe-cold expert DMA buffer (%.1f MiB) would breach %.0f MiB free VRAM floor (free %.1f MiB); raise --expert-reserve\n",
                                r, db / 1048576.0, hard_floor / 1048576.0, fr / 1048576.0);
                    return false;
                }
                if (fr < db + headroom_b) {
                    std::printf("prefill: card %d NOTE: expert DMA buffer %.1f MiB leaves %.1f MiB free (< %.0f MiB target; R.Lm/LT will stay gated)\n",
                                r, db / 1048576.0, (double)(fr - db) / 1048576.0, headroom_b / 1048576.0);
                }
            }
            if (try_dma_alloc && hipMalloc(&R.dma_buf[r], db) == hipSuccess) {
                R.dma_bytes[r] = db;
                if (hipStreamCreateWithFlags(&R.dma_st[r], hipStreamNonBlocking) != hipSuccess ||
                    hipEventCreateWithFlags(&R.dma_ready[r], hipEventDisableTiming) != hipSuccess ||
                    hipEventCreateWithFlags(&R.dma_free[r], hipEventDisableTiming) != hipSuccess) {
                    std::printf("prefill: card %d expert DMA setup failed\n", r);
                    if (R.dma_buf[r]) { hipFree(R.dma_buf[r]); R.dma_buf[r] = nullptr; }
                    R.dma_bytes[r] = 0;
                    if (cpu_cold) return false;
                } else {
                    std::printf("prefill: card %d async expert DMA buffer %.1f MiB (%d host experts%s)\n",
                                r, db / 1048576.0, g_pf_nhost[r],
                                (db < db_raw) ? ", exact-layer-max" : "");
                    if (cpu_cold && !pf_env_on("GX_PF_NO_PIN_DMA")) {
                        const size_t pin_cap = pf_pin_tile_bytes();
                        const size_t pbytes = (pin_cap > 0u && db > pin_cap)
                                                  ? std::max(pin_cap, (size_t)g_pf_stride_max[r])
                                                  : db;
                        bool pin_ok = true;
                        for (int sl = 0; sl < 2; ++sl) {
                            if (hipHostMalloc(&R.dma_pin[r][sl], pbytes, hipHostMallocDefault) != hipSuccess ||
                                hipEventCreateWithFlags(&R.dma_pin_done[r][sl], hipEventDisableTiming) != hipSuccess) {
                                pin_ok = false;
                                break;
                            }
                        }
                        if (!pin_ok) {
                            (void)hipGetLastError();
                            for (int sl = 0; sl < 2; ++sl) {
                                if (R.dma_pin_done[r][sl]) { hipEventDestroy(R.dma_pin_done[r][sl]); R.dma_pin_done[r][sl] = nullptr; }
                                if (R.dma_pin[r][sl]) { hipHostFree(R.dma_pin[r][sl]); R.dma_pin[r][sl] = nullptr; }
                            }
                            R.dma_pin_bytes[r] = 0;
                            std::printf("prefill: card %d pinned DMA bounce unavailable (2x%.1f MiB), using pageable H2D\n",
                                        r, pbytes / 1048576.0);
                        } else {
                            R.dma_pin_bytes[r] = pbytes;
                            std::printf("prefill: card %d async pinned DMA bounce 2x%.1f MiB%s (0 extra VRAM)\n",
                                        r, pbytes / 1048576.0, (pbytes < db) ? " tiled" : "");
                        }
                    }
                }
            } else if (try_dma_alloc) {
                (void)hipGetLastError();
                if (cpu_cold) {
                    std::printf("prefill: card %d FATAL: --cpu-moe-cold requires expert DMA buffer (%zu B)\n",
                                r, db);
                    return false;
                }
                std::printf("prefill: card %d no expert DMA buffer (%zu B), using the mapped host pool\n",
                            r, db);
            }
        }
        // 44.50 / Wave 3A: only allocate chunked-WY GDN scratch (63 MiB/card) when GX_PF_GDN_WY=1,
        // and clear sticky hipErrorMemoryAllocation on any non-fatal fallback so the first GEMM's
        // hipGetLastError() check is never poisoned on tight-VRAM packs (IQ3_S 34K).
        if (pf_env_on("GX_PF_GDN_WY")) {
            if (!pf_gdn_wy_alloc(R.GdnWy[r], Ccap)) {
                (void)hipGetLastError();
                std::printf("prefill: card %d GDN WY scratch unavailable, using the register recurrence\n", r);
            }
        }
        for (int k = 0; k < kArEv; ++k) {
            if (hipEventCreateWithFlags(&R.evb[r][k], hipEventDisableTiming) != hipSuccess)
                return false;
            if (hipEventCreateWithFlags(&R.ev[r][k], hipEventDisableTiming) != hipSuccess)
                return false;
        }
        if (hipStreamCreateWithFlags(&R.ar_st[r], hipStreamNonBlocking) != hipSuccess)
            return false;
#ifdef hipEventReleaseToSystem
        constexpr unsigned kPfEvSys = hipEventDisableTiming | hipEventReleaseToSystem;
#else
        constexpr unsigned kPfEvSys = hipEventDisableTiming | 0x80000000u;
#endif
        for (int sl = 0; sl < 4; ++sl) {
            if (hipEventCreateWithFlags(&R.ar_ready[sl][r], kPfEvSys) != hipSuccess) return false;
            if (hipEventCreateWithFlags(&R.ar_done[sl][r], kPfEvSys) != hipSuccess) return false;
            if (hipEventCreateWithFlags(&R.ar_read[sl][r], kPfEvSys) != hipSuccess) return false;
            R.ar_read_valid[sl][r] = false;
        }
        const size_t ebytes = (size_t)gx::ActiveSpec::kLayers * (size_t)kLocE * sizeof(uint32_t);
        if (hipMalloc((void**)&R.pf_ecnt_dev[r], ebytes) != hipSuccess ||
            hipHostMalloc((void**)&R.pf_ecnt_pin[r], ebytes, hipHostMallocDefault) != hipSuccess)
            return false;
        hipMemsetAsync(R.pf_ecnt_dev[r], 0, ebytes, s);
        std::memset(R.pf_ecnt_pin[r], 0, ebytes);
    }
    const bool init_lt = ((gx_w6d::w6d_mask() & 4) != 0) &&
                         ((std::getenv("GX_PF_FORCE_LT") != nullptr && std::atoi(std::getenv("GX_PF_FORCE_LT")) != 0) ||
                          gx::v055::lt::lt_table_env_enabled());
    if (init_lt) {
        size_t min_fr = ~size_t(0);
        for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
            size_t fr = 0, tot = 0;
            GXH(hipSetDevice(E.c[r].dev));
            if (hipMemGetInfo(&fr, &tot) != hipSuccess) { min_fr = 0; break; }
            if (fr < min_fr) min_fr = fr;
        }
        const size_t lt_min_free = g_pf_cuda_moe_pending ? pf_vram_headroom_bytes() : (256ull << 20);
        if (min_fr >= lt_min_free) {
            const size_t xl_b = (!pf_lo_on())
                ? std::max<size_t>(8ull << 20, (size_t)Ccap * (size_t)(kLRl + kE) * 2u)
                : (size_t)Ccap * kDh * 2u;
            const size_t lt_ws = (xl_b < gx_w6d::PfHipBlasLt::kWsTarget) ? xl_b : gx_w6d::PfHipBlasLt::kWsTarget;
            for (int r = 0; r < gx::ActiveSpec::kTP; ++r) (void)R.lt[r].init(E.c[r].dev, R.C[r].xl, lt_ws);
            if (gx::v055::lt::lt_table_env_enabled() && R.lt[0].h != nullptr) {
                int lt_ver = 0;
                hipDeviceProp_t prop{};
                std::string lt_err;
                const bool have_ver = gx::v055::lt::query_runtime_hipblaslt_version(R.lt[0].h, lt_ver);
                const bool have_prop = (hipGetDeviceProperties(&prop, E.c[0].dev) == hipSuccess);
                const std::string lt_path = gx::v055::lt::lt_table_env_path_for_ver(lt_ver);
                if (have_ver && have_prop &&
                    R.lt_table.load(lt_path, prop.gcnArchName, lt_ver, lt_err)) {
                    for (int r = 0; r < gx::ActiveSpec::kTP; ++r) R.lt[r].table = &R.lt_table;
                    std::printf("prefill: loaded hipBLASLt table (%s ver=%d rows=%zu path=%s)\n",
                                R.lt_table.arch().c_str(), R.lt_table.version(), R.lt_table.rows().size(),
                                lt_path.c_str());
                } else {
                    for (int r = 0; r < gx::ActiveSpec::kTP; ++r) R.lt[r].table = nullptr;
                    std::printf("prefill: hipBLASLt table fallback (%s); using deterministic WMMA/static LT\n",
                                lt_err.empty() ? "runtime query unavailable" : lt_err.c_str());
                }
            }
        } else {
            std::printf("prefill: hipBLASLt skipped (min_free %.1f MiB < 256 MiB); using WMMA fast\n",
                        min_fr / 1048576.0);
        }
    }
    if constexpr (gx::ActiveSpec::kTP > 1) {
        // Warm the non-blocking peer copy streams once outside timed chunks (Caminus xchg.py:128).
        for (int r = 0; r < 2; ++r) {
            GXH(hipSetDevice(E.c[r].dev));
            GXH(hipMemcpyPeerAsync(R.C[1 - r].bounce_bf16, E.c[1 - r].dev, R.C[r].bo_bf16, E.c[r].dev,
                                   256, R.ar_st[r]));
        }
        for (int r = 0; r < 2; ++r) {
            GXH(hipSetDevice(E.c[r].dev));
            GXH(hipStreamSynchronize(R.ar_st[r]));
        }
    }
    if (!pf_f32_on() && pf_rocblas_on()) {
        // 44.45: only the rocBLAS fallback needs a Tensile JIT warm-up.
        for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
            GXH(hipSetDevice(E.c[r].dev));
            pf_warm_f16_shapes(R.P[r], E.st[r]);
        }
    }
    R.vram_live = true;
    R.ready = true;
    return true;
}

// ---------------------------------------------------------------- argument slicing
// Exact copy of the pointer arithmetic in tp2_layer_phase (each QSA layer owns a KV / indexer slot).
static Args pf_slice_args(const Args& P0, int L) {
    Args P = P0;
    P.lay = P0.lay + L;
    P.conv_st = P0.conv_st + (int64_t)L * kQkvW * 4;
    P.ssm_st = P0.gdn_i8 ? P0.ssm_st : (P0.ssm_st + (int64_t)L * kVH * 128 * 128);
    if (P0.gdn_i8) {
        P.ssm_q8 = P0.ssm_q8 + (int64_t)L * (int64_t)gx::tp2::sq_gdn::SqLayout<gx::ActiveSpec>::kQ8LayerU32;
        P.ssm_sc = P0.ssm_sc + (int64_t)L * (int64_t)gx::tp2::sq_gdn::SqLayout<gx::ActiveSpec>::kScLayerU16;
    }
    const int gkv_slot = gx::ActiveSpec::global_kv_slot(L);
    const int64_t ql = (gkv_slot >= 0) ? (int64_t)gkv_slot : 0ll;
    P.qsa_layer = (int)ql;
    P.kc = P0.kc + ql * kKvSlotElems;
    P.vc = P0.vc + ql * kKvSlotElems;
    if (P0.kv_i8) {
        const int64_t kcs = (int64_t)gx::tp2::kv_code_stride(P0.kv_i8);
        const int64_t ksh = (int64_t)gx::tp2::kv_sc_halves(P0.kv_i8);
        if (P0.kv_page_slot != nullptr) {
            const int64_t pl = ql * (int64_t)P0.kv_pager.vram_pages * 8 * (int64_t)gx::tp2::kLocKvHeads;
            const int64_t sl = ql * (int64_t)P0.kv_max * (int64_t)gx::tp2::kLocKvHeads;
            P.qsa_layer = (int)ql;
            P.k8 = P0.k8_pool + pl * kcs;
            P.v8 = P0.v8_pool + pl * kcs;
            P.ks = P0.ks + sl * ksh;
            P.vs = P0.vs + sl * ksh;
            P.k8h = nullptr;
            P.v8h = nullptr;
            P.ksh = nullptr;
            P.vsh = nullptr;
            P.kv_page_slot = P0.pslot_pool + ql * (int64_t)P0.kv_pager.max_pages;
        } else {
            const int64_t sl = ql * (int64_t)P0.kv_res * (int64_t)gx::tp2::kLocKvHeads;
            const int64_t hl = ql * (int64_t)(P0.kv_max - P0.kv_res) * (int64_t)gx::tp2::kLocKvHeads;
            P.k8 = P0.k8 + sl * kcs;
            P.v8 = P0.v8 + sl * kcs;
            P.ks = P0.ks + sl * ksh;
            P.vs = P0.vs + sl * ksh;
            P.k8h = P0.k8h ? P0.k8h + hl * kcs : nullptr;
            P.v8h = P0.v8h ? P0.v8h + hl * kcs : nullptr;
            P.ksh = P0.ksh ? P0.ksh + hl * ksh : nullptr;
            P.vsh = P0.vsh ? P0.vsh + hl * ksh : nullptr;
        }
    }
    if (P0.idx_pool) {
        const int64_t isl = ql;
        P.idx_pool = P0.idx_pool + isl * (int64_t)(P0.idx_blocks + 1) * 128;
        P.idx_dead = P0.idx_dead + isl * 128;
        P.idx_tail = P0.idx_tail + isl * 3 * 128;
        P.idx_score = P0.idx_score ? P0.idx_score + isl * (int64_t)P0.idx_blocks : nullptr;
        P.idx_sel = P0.idx_sel + isl * 2056;  // tp2_layer_phase uses the padded stride
        P.idx_nsel = P0.idx_nsel + isl;
        P.idx_qsave = P0.idx_qsave ? P0.idx_qsave + isl * 512 : nullptr;
    }
    return P;
}

// I8Mat view over a raw dense blob (dm16 -1 = compact Q2_0 SoA, 2 = N4SoA, 0/1 = I8SoA).
static inline gx::tp2::I8Mat pf_mat_at(const void* base, int M, int K, int dm16) {
    gx::tp2::I8Mat m{};
    m.q = (const int8_t*)base;
    m.dm16 = dm16;
    if (dm16 == -1) {
        m.dm16 = 3;
        m.dm = (const float2*)((const uint8_t*)base + (int64_t)M * (K >> 2));
    } else if (dm16 == 2) {
        m.dm = (const float2*)((const uint8_t*)base + (((int64_t)M * (K >> 1) + 255) / 256) * 256);
    } else {
        m.dm = (const float2*)((const uint8_t*)base + gxi::i8soa_codes_bytes(M, K));
    }
    return m;
}

static inline bool pf_upload_bf16(Pf& P, const void* W, int M, int K, hipStream_t s) {
    const size_t bytes = (size_t)M * (size_t)K * 2;
    if (!W || bytes > P.tile_bytes) return false;
    const int64_t n = (int64_t)M * K;
    k_pf_bf16_to_f16<<<gx::tp2::grd((int)n, 256), 256, 0, s>>>((const __half*)W, (__half*)P.tile, n);
    return true;
}

// one projection: stage the weight into the tile, GEMM against the f16 activation block
// A bad weight pointer on the GPU does not fail loudly: the card retries the faulting access
// forever and the stream never completes.  Under GX_PF_DBG this pulls one byte out of every blob
// so the pointer is validated (and reported) instead.
// DBG>1: prove a stage actually retired on the card before the next one is enqueued.
#define PFDONE(name)                                                       \
    do {                                                                   \
        if (pf_dbg_on() > 1) {                                             \
            const hipError_t e_ = hipStreamSynchronize(s);                 \
            std::printf("      %s done (%s)\n", name, hipGetErrorString(e_)); \
            std::fflush(stdout);                                           \
        }                                                                  \
    } while (0)

static bool pf_probe_ptr(const void* p, const char* what, int M, int K, hipStream_t s) {
    if (!p) {
        std::printf("!! chunk: %s M=%d K=%d null blob\n", what, M, K);
        std::fflush(stdout);
        return false;
    }
    unsigned char v = 0;
    const hipError_t e = hipMemcpy(&v, p, 1, hipMemcpyDeviceToHost);
    if (e != hipSuccess) {
        std::printf("!! chunk: %s M=%d K=%d ptr %p unreadable (%s)\n", what, M, K, p,
                    hipGetErrorString(e));
        std::fflush(stdout);
        return false;
    }
    std::printf("      probe %s M=%d K=%d ptr %p ok b0=%u\n", what, M, K, p, (unsigned)v);
    std::fflush(stdout);
    return true;
}

static inline bool pfc_gemm_w(Pf& P, const gx::tp2::I8Mat& W, const __half* xb, int M, int K, int nt,
                              __half* out, hipStream_t s, uint32_t qt = 0xffu) {
    if (!W.q) {
        std::printf("prefill: chunk projection M=%d K=%d has no SoA blob (need --mode sdot4)\n", M, K);
        return false;
    }
    if (pf_dbg_on() > 1) {
        std::printf("      gemm.upload M=%d K=%d Cn=%d dm16=%d tile %p\n", M, K, nt, W.dm16,
                    P.tile);
        std::fflush(stdout);
    }
    if (pf_dbg_on() > 2) {
        if (!pf_probe_ptr((const void*)W.q, "codes", M, K, s)) return false;
        if (!pf_probe_ptr((const void*)xb, "act", M, K, s)) return false;
        if (!pf_probe_ptr((const void*)out, "out", M, K, s)) return false;
    }
    if (!pf_upload_mat(P, (__half*)P.tile, W, M, K, s, pf_cmin_of(qt))) return false;
    if (pf_dbg_on() > 1) {
        GXH(hipStreamSynchronize(s));
        std::printf("      gemm.upload done\n");
        std::printf("      gemm.call M=%d K=%d Cn=%d\n", M, K, nt);
        std::fflush(stdout);
    }
    const bool ok = pf_gemm_f16(P, P.tile, xb, out, M, nt, K, s);
    if (pf_dbg_on() > 1) {
        GXH(hipStreamSynchronize(s));
        std::printf("      gemm.call done\n");
        std::fflush(stdout);
    }
    return ok;
}

// ---------------------------------------------- full-precision chunk projections
// 44.45: single-pass is the default again.  With the hand-written WMMA (95 TFLOPS vs rocBLAS
// 16) a second hi/lo pass now costs 2x a fast GEMM, and the measured f16 single-pass accuracy
// was cos 0.9995 on the stage gate, so GX_PF_LO=1 opts back into the two-pass recovery.
static inline int pf_lo_on() {
    static int v = -1;
    if (v < 0) {
        const char* e = getenv("GX_PF_LO");
        v = (e && e[0] == '1') ? 1 : 0;
    }
    return v;
}

// Split x into an f16 high part and the f16 residual.  The residual stream has outlie
// channels above 2^10 where a single f16 rounds by whole units, so one extra GEMM with the
// residual recovers the bits f16 cannot carry (about 22 mantissa bits for 2x the GEMM cost).
__global__ void k_pfc_split_hi_lo(const float* __restrict__ x, __half* __restrict__ h,
                                  __half* __restrict__ l, int64_t n) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float xv = x[i];
    const __half hv = __float2half_rn(xv);
    h[i] = hv;
    l[i] = __float2half_rn(xv - __half2float(hv));
}

// 44.45: GX_PF_ROCBLAS=1 restores the rocBLAS path (used by the 44.43/44.44 comparison runs).
static inline int pf_rocblas_on() {
    static int v = -1;
    if (v < 0) {
        const char* e = getenv("GX_PF_ROCBLAS");
        v = (e && e[0] == '1') ? 1 : 0;
    }
    return v;
}
// 44.45: single-pass activation cast (no residual stream) for the custom WMMA path.
__global__ void k_pf_f32_to_f16_clamped(const float* __restrict__ x, __half* __restrict__ h,
                                       int64_t n) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    h[i] = __float2half_rn(fmaxf(-65000.0f, fminf(65000.0f, x[i])));
}

// Wave 7A.2 (§49.2) prefill mask: bit0 = 0-ULP BK=64 WMMA dense, bit1 = GQA-8 paired QSA, bit2 = FlashQLA P=8
static inline int w7a_pf_mask() {
    static int v = -1;
    if (v < 0) {
        const char* e = std::getenv("GX_PF_W7A_MASK");
        v = e ? std::atoi(e) : 7;
    }
    return v;
}

static inline bool pf_gemm_f32c(Pf& P, const void* A, const __half* B, float* Cf, int M, int Cn,
                                int K, float beta, hipStream_t s,
                                gx_w6d::PfHipBlasLt* lt) {
    // 44.45 / Wave 6D.1 / Wave 7A.2: 0-ULP BK=64 WMMA dense first -> hipBLASLt -> BK=32 swz WMMA.
    if (!pf_rocblas_on() && (K & 31) == 0) {
        if constexpr (kIs35B) {
            if (((gx_s503::s503_mask() & 32) != 0) && beta == 0.0f &&
                M == 256 && Cn >= 1024 && (K & 63) == 0) {
                const int blocks = ((M + 63) / 64) * ((Cn + 63) / 64);
                gx_s503::k_s503_wmma_64x64x64_w4<0><<<blocks, 128, 0, s>>>(
                    (const __half*)A, B, Cf, M, Cn, K);
                return true;
            }
        }
        const bool lt_table_hit =
            (lt != nullptr && lt->table != nullptr && lt->table->loaded() &&
             Cn >= 1024 &&
             lt->table->closest(gx::v055::lt::InputType::f16, M, K, M, Cn) != nullptr);
        if (!lt_table_hit && ((w7a_pf_mask() & 1) != 0) && (K & 63) == 0 &&
            gx_w7a::launch_w7a_wmma_bk64((const __half*)A, B, Cf, M, Cn, K, beta, s)) {
            return true;
        }
        const bool ok = lt ? lt->gemm_f16_f32((const __half*)A, B, Cf, M, Cn, K, beta, s)
                           : gx_w6d3::launch_f16_f32_wmma_swz((const __half*)A, B, Cf, M, Cn, K, beta, s);
        if (ok) return true;
        std::printf("prefill: wmma/lt f16->f32 launch failed M=%d N=%d K=%d\n", M, Cn, K);
        return false;
    }
    const float alpha = 1.0f;
    const rocblas_status st =
        rocblas_gemm_ex(P.h, rocblas_operation_transpose, rocblas_operation_none, M, Cn, K, &alpha,
                        A, rocblas_datatype_f16_r, K, B, rocblas_datatype_f16_r, K, &beta, Cf,
                        rocblas_datatype_f32_r, M, Cf, rocblas_datatype_f32_r, M,
                        rocblas_datatype_f32_r, rocblas_gemm_algo_standard, 0, 0);
    if (st != rocblas_status_success) {
        std::printf("prefill: gemm_f32c failed -> %s\n", rocblas_status_to_string(st));
        return false;
    }
    return true;
}

// Wave 6D.1: unified xh-cached f32->f16 cast + hybrid hipBLASLt/WMMA GEMM helper.
static inline bool pfc_run_x_f16_gemm(PfRun& R, int r, const float* xf, float* yf,
                                      int M, int nt, int K, hipStream_t s) {
    Pf& P = R.P[r];
    PfC& C = R.C[r];
    const int64_t n = (int64_t)nt * K;
    const bool fast_cast = ((gx_w6d::w6d_mask() & 2) != 0) && !pf_lo_on();
    const __half* xh_use = C.xh;
    if (fast_cast && (n & 3) == 0) {
        if (C.xh_src != xf || C.xh_n != n) {
            gx_w6d::launch_f32_to_f16_fast(xf, C.xh, n, s);
            C.xh_src = (xf == C.mixed) ? C.mixed : nullptr;
            C.xh_ptr = nullptr;
            C.xh_n   = (xf == C.mixed) ? n : 0;
        } else {
            if (C.xh_ptr) xh_use = C.xh_ptr;
            if (xf != C.mixed) {
                C.xh_src = nullptr;
                C.xh_ptr = nullptr;
                C.xh_n   = 0;
            }
        }
    } else {
        C.xh_src = nullptr;
        C.xh_ptr = nullptr;
        C.xh_n = 0;
        k_pfc_split_hi_lo<<<(unsigned)((n + 255) / 256), 256, 0, s>>>(xf, C.xh, C.xl, n);
    }
    gx_w6d::PfHipBlasLt* lt = (R.lt[r].h != nullptr && ((gx_w6d::w6d_mask() & 4) != 0) && !pf_lo_on()) ? &R.lt[r] : nullptr;
    if (!pf_gemm_f32c(P, P.tile, xh_use, yf, M, nt, K, 0.0f, s, lt)) return false;
    if (pf_lo_on() && !pf_gemm_f32c(P, P.tile, C.xl, yf, M, nt, K, 1.0f, s, lt)) return false;
    return true;
}

// y[Cn][M] = x[Cn][K] @ W[M][K]^T with an f32 accumulator/result and a hi/lo activation split.
static inline bool pfc_gemm_x32(PfRun& R, int r, const gx::tp2::I8Mat& W, const float* xf,
                                float* yf, int M, int K, int nt, hipStream_t s,
                                uint32_t qt = 0xffu) {
    Pf& P = R.P[r];
    if (!W.q) {
        std::printf("prefill: chunk projection M=%d K=%d has no SoA blob (need --mode sdot4)\n", M,
                    K);
        return false;
    }
    if (!pf_upload_mat(P, (__half*)P.tile, W, M, K, s, pf_cmin_of(qt))) return false;
    return pfc_run_x_f16_gemm(R, r, xf, yf, M, nt, K, s);
}

static inline bool pfc_cast(const float* xf, __half* xb, int64_t n, hipStream_t s) {
    if (((gx_w6d::w6d_mask() & 2) != 0) && (n & 3) == 0) {
        gx_w6d::launch_f32_to_f16_fast(xf, xb, n, s);
        return true;
    }
    return pf_cast_x(xf, (void*)xb, n, pf_dt_f16(), s);
}

// ============================ Â§44.26 f32 (exact) chunk projection path ============================
// The f16 GEMM path rounds both the dequantised weights and the activations to 11 bits, which
// costs ~1e-3 of the residual cosine after 48 layers.  The reference per-token path dequantises
// with the same codes but keeps f32 all the way, so the chunk path must too: the weight tile is
// dequantised to f32 and rocBLAS runs a plain f32 GEMM with an f32 accumulator and f32 output.
// Summation order is the only remaining difference, which is ~1e-7 relative.

__global__ void k_pf_deq_i8soa_f32(const int8_t* __restrict__ q, const float2* __restrict__ dm,
                                   int dm16, float* __restrict__ W, int64_t n, int K) {
    for (int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; i < n;
         i += (int64_t)gridDim.x * blockDim.x) {
    const int r = (int)(i / K), c = (int)(i - (int64_t)r * K);
    const int per = dm16 ? (K >> 4) : (K >> 5);
    const float2 d = dm[(int64_t)r * per + (dm16 ? (c >> 4) : (c >> 5))];
    W[i] = fmaf(d.x, (float)q[i], -d.y);
    }
}

__global__ void k_pf_deq_n4soa_f32(const uint8_t* __restrict__ codes,
                                   const float2* __restrict__ dm, float* __restrict__ W,
                                   int64_t n, int K) {
    for (int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; i < n;
         i += (int64_t)gridDim.x * blockDim.x) {
        const int r = (int)(i / K), c = (int)(i - (int64_t)r * K);
        const int blk = c >> 5, j = c & 31;
        const uint8_t byte = codes[(int64_t)r * (K >> 1) + blk * 16 + (j & 15)];
        const int nib = (j < 16) ? (int)(byte & 0xf) : (int)(byte >> 4);
        const float2 d = dm[(int64_t)r * (K >> 5) + blk];
        W[i] = fmaf(d.x, (float)nib, -d.y);
    }
}

__global__ void k_pf_deq_q2soa_f32(const uint8_t* __restrict__ codes,
                                   const __half* __restrict__ sc, float* __restrict__ W,
                                   int64_t n, int K) {
    for (int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; i < n;
         i += (int64_t)gridDim.x * blockDim.x) {
        const int r = (int)(i / K), c = (int)(i - (int64_t)r * K);
        const uint8_t byte = codes[(int64_t)r * (K >> 2) + (c >> 2)];
        const int qv = (int)((byte >> (2 * (c & 3))) & 3u);
        const float d = __half2float(sc[(int64_t)r * (K >> 6) + (c >> 6)]);
        W[i] = d * (float)(qv - 1);
    }
}

__global__ void k_pf_deq_q8s_f32(const uint8_t* __restrict__ src, const __half* __restrict__ sc,
                                 float* __restrict__ W, int64_t n, int K) {
    for (int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; i < n;
         i += (int64_t)gridDim.x * blockDim.x) {
        const int r = (int)(i / K), c = (int)(i - (int64_t)r * K);
        W[i] = __half2float(sc[(int64_t)r * (K >> 5) + (c >> 5)]) * (float)((const int8_t*)src)[i];
    }
}

__global__ void k_pf_deq_q8s_f16(const uint8_t* __restrict__ src, const __half* __restrict__ sc,
                                 __half* __restrict__ W, int64_t n, int K) {
    for (int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; i < n;
         i += (int64_t)gridDim.x * blockDim.x) {
        const int r = (int)(i / K), c = (int)(i - (int64_t)r * K);
        const float w = __half2float(sc[(int64_t)r * (K >> 5) + (c >> 5)]) *
                        (float)((const int8_t*)src)[i];
        W[i] = __float2half_rn(w);
    }
}

__global__ void k_pf_bf16_f16(const uint16_t* __restrict__ src, __half* __restrict__ W,
                              int64_t n) {
    for (int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; i < n;
         i += (int64_t)gridDim.x * blockDim.x)
        W[i] = __float2half_rn(bf2f(src[i]));
}

__global__ void k_pf_bf16_f32(const uint16_t* __restrict__ src, float* __restrict__ W,
                              int64_t n) {
    for (int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; i < n;
         i += (int64_t)gridDim.x * blockDim.x)
        W[i] = bf2f(src[i]);
}

// Dequantise one projection into the f32 weight tile (I8SoA / N4SoA / Q2SoA / Q8_0 SoA / bf16).
static inline bool pf_upload_mat32(Pf& P, const gx::tp2::I8Mat& W, int M, int K, hipStream_t s) {
    if (!W.q) return false;
    const int64_t n = (int64_t)M * K;
    if ((size_t)n * 4 > P.tile_bytes) {
        std::printf("prefill: f32 tile too small for M=%d K=%d (%.1f MiB)\n", M, K,
                    (double)n * 4 / (1024.0 * 1024.0));
        return false;
    }
    const int th = 256;
    const int nb = (int)std::min<int64_t>((n + th - 1) / th, 4096);
    float* dst = (float*)P.tile;
    if (W.dm16 == 3) {
        const __half* sc = (const __half*)((const uint8_t*)W.q + (int64_t)M * (int64_t)(K >> 2));
        k_pf_deq_q2soa_f32<<<nb, th, 0, s>>>((const uint8_t*)W.q, sc, dst, n, K);
    } else if (W.dm16 >= 4) {
        // Â§44.32: compact lossless native format -> f32 tile (the chunked pipeline is f32).
        gxi::dequant_compact_f32(W.q, W.dm, W.dm16, dst, M, K, s);
    } else if (W.dm16 == 2) {
        k_pf_deq_n4soa_f32<<<nb, th, 0, s>>>((const uint8_t*)W.q, W.dm, dst, n, K);
    } else {
        k_pf_deq_i8soa_f32<<<nb, th, 0, s>>>((const int8_t*)W.q, W.dm, W.dm16, dst, n, K);
    }
    return true;
}

static inline bool pf_upload_q8s32(Pf& P, const void* W, int M, int K, hipStream_t s) {
    const int64_t n = (int64_t)M * K;
    if (!W || (size_t)n * 4 > P.tile_bytes) return false;
    const int nb = (int)std::min<int64_t>((n + 255) / 256, 4096);
    const __half* sc = (const __half*)((const uint8_t*)W + (size_t)n);
    k_pf_deq_q8s_f32<<<nb, 256, 0, s>>>((const uint8_t*)W, sc, (float*)P.tile, n, K);
    return true;
}

static inline bool pf_upload_bf16_32(Pf& P, const void* W, int M, int K, hipStream_t s) {
    const int64_t n = (int64_t)M * K;
    if (!W || (size_t)n * 4 > P.tile_bytes) return false;
    const int nb = (int)std::min<int64_t>((n + 255) / 256, 4096);
    k_pf_bf16_f32<<<nb, 256, 0, s>>>((const uint16_t*)W, (float*)P.tile, n);
    return true;
}

static inline bool pf_upload_q8s16(Pf& P, const void* W, int M, int K, hipStream_t s) {
    const int64_t n = (int64_t)M * K;
    if (!W || (size_t)n * 2 > P.tile_bytes) return false;
    const __half* sc = (const __half*)((const uint8_t*)W + (size_t)n);
    if ((K & 31) == 0 && (n & 15) == 0 && ((gx_s503::s503_mask() & 1) != 0)) {
        const int64_t n16 = n >> 4;
        const int nb = (int)std::min<int64_t>((n16 + 255) / 256, 4096);
        gx_s503::k_s503_deq_q8s_f16_v16<0><<<nb, 256, 0, s>>>(
            (const uint8_t*)W, sc, (__half*)P.tile, n16);
        return true;
    }
    const int nb = (int)std::min<int64_t>((n + 255) / 256, 4096);
    k_pf_deq_q8s_f16<<<nb, 256, 0, s>>>((const uint8_t*)W, sc, (__half*)P.tile, n, K);
    return true;
}

static inline bool pf_upload_bf16_16(Pf& P, const void* W, int M, int K, hipStream_t s) {
    const int64_t n = (int64_t)M * K;
    if (!W || (size_t)n * 2 > P.tile_bytes) return false;
    const int nb = (int)std::min<int64_t>((n + 255) / 256, 4096);
    k_pf_bf16_f16<<<nb, 256, 0, s>>>((const uint16_t*)W, (__half*)P.tile, n);
    return true;
}

// 44.45: f16 -> f32 (hand-written WMMA) is the DEFAULT again: the 44.44 rejection was caused by
// rocBLAS's 8.1 TFLOPS f16 gemm (one pass cost 2,844 ms of the 48-layer 4K prefill!).  With the
// custom kernel one pass is ~4x cheaper, so f16 weights + f16 activations + f32 accumulate is
// both fast and lossless enough (stage gate >= 0.9996).  GX_PF_F32=1 forces the old SGEMM path.
static inline int pf_f32_on() {
    static int v = -1;
    if (v < 0) {
        const char* e = getenv("GX_PF_F32");
        v = (e && e[0] == '1') ? 1 : 0;
    }
    return v;
}

// y[Cn][M] = x[Cn][K] @ Wf[M][K]^T in f32 (Wf is the dequantised tile).
static inline bool pf_gemm_f32x(Pf& P, const float* Wf, const float* xf, float* yf, int M, int Cn,
                                int K, hipStream_t s) {
    const float alpha = 1.0f, beta = 0.0f;
    const rocblas_status st = rocblas_gemm_ex(
        P.h, rocblas_operation_transpose, rocblas_operation_none, M, Cn, K, &alpha, Wf,
        rocblas_datatype_f32_r, K, xf, rocblas_datatype_f32_r, K, &beta, yf, rocblas_datatype_f32_r,
        M, yf, rocblas_datatype_f32_r, M, rocblas_datatype_f32_r, rocblas_gemm_algo_standard, 0, 0);
    if (st != rocblas_status_success) {
        std::printf("prefill: gemm_f32 failed -> %s\n", rocblas_status_to_string(st));
        return false;
    }
    return true;
}

// One projection, f32 in / f32 out.
static inline bool pfc_gemm32(PfRun& R, int r, const gx::tp2::I8Mat& W, const float* xf,
                              int M, int K, int nt, float* yf, hipStream_t s) {
    Pf& P = R.P[r];
    PfC& C = R.C[r];
    if (W.dm16 == 12) {
        // 45.6a: the W4A8 prefill GEMM path is gone (k_w4a8_wmma_fast_g32 and the iu4 dispatch).
        // No W4 sidecar is staged on disk, so refuse cleanly; when one is staged, dequantise
        // W4Sym -> FP16 into P.tile once and take the k_pfc_split_hi_lo / pf_gemm_f32c pair below
        // instead of resurrecting W4A8.
        std::printf("prefill: W4Sym sidecar weights (dm16=12) need the FP16 unrotate path; "
                    "the W4A8 prefill GEMM was removed in 45.6a (M=%d K=%d nt=%d)\n", M, K, nt);
        return false;
    }
    if (!W.q) {
        std::printf("prefill: chunk projection M=%d K=%d has no SoA blob (need --mode sdot4)\n", M,
                    K);
        return false;
    }
    if (pf_f32_on()) {
        if (!pf_upload_mat32(P, W, M, K, s)) return false;
        return pf_gemm_f32x(P, (const float*)P.tile, xf, yf, M, nt, K, s);
    }
    if (!pf_upload_mat(P, (__half*)P.tile, W, M, K, s, pf_cmin_of(0))) return false;
    return pfc_run_x_f16_gemm(R, r, xf, yf, M, nt, K, s);
}

// Same, but for the Q8_0 SoA HC blobs (`const void*` with codes then f16 group scales).
static inline bool pfc_gemm32_q8s(PfRun& R, int r, const void* W, const float* xf, int M, int K,
                                  int nt, float* yf, hipStream_t s) {
    Pf& P = R.P[r];
    if (pf_f32_on()) {
        if (!pf_upload_q8s32(P, W, M, K, s)) {
            std::printf("prefill: Q8_0 HC upload failed M=%d K=%d\n", M, K);
            return false;
        }
        return pf_gemm_f32x(P, (const float*)P.tile, xf, yf, M, nt, K, s);
    }
    if (!pf_upload_q8s16(P, W, M, K, s)) {
        std::printf("prefill: Q8_0 HC upload failed M=%d K=%d\n", M, K);
        return false;
    }
    return pfc_run_x_f16_gemm(R, r, xf, yf, M, nt, K, s);
}

// ---------------------------------------------------------------- f32 elementwise/stage kernels
__global__ void k_pfc_gdn_conv32(const float* __restrict__ qkv, const float* __restrict__ w,
                                 float* __restrict__ st, float* __restrict__ y, int C) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= kQkvW) return;
    float* h = st + (size_t)c * 4;
    float h0 = h[0], h1 = h[1], h2 = h[2];
    const float* wc = w + (size_t)c * 4;
    for (int t = 0; t < C; ++t) {
        const float x = qkv[(int64_t)t * kQkvW + c];
        const float sum = wc[0] * h0 + wc[1] * h1 + wc[2] * h2 + wc[3] * x;
        h0 = h1;
        h1 = h2;
        h2 = x;
        y[(int64_t)t * kQkvW + c] = silu_f(sum);
    }
    h[0] = h0;
    h[1] = h1;
    h[2] = h2;
}

__global__ void k_pfc_gdn_ssm32(const float* __restrict__ y, const float* __restrict__ z,
                                float* __restrict__ ssm_st, const float* __restrict__ ngam,
                                const float* __restrict__ ab, float* __restrict__ out, int C) {
    constexpr int kQKH  = gx::ActiveSpec::kLocQkHeads;
    constexpr int kKOff = kQKH * 128;
    constexpr int kVOff = 2 * kKOff;
    const int lv = blockIdx.x;
    const int lqh = lv % kQKH;
    const int tid = (int)threadIdx.x;  // 128 = column
    __shared__ float sk[128];
    __shared__ float sq[128];
    __shared__ float sc[2];
    float* S = ssm_st + (size_t)lv * 128 * 128;
    for (int t = 0; t < C; ++t) {
        const float* yt = y + (int64_t)t * kQkvW;
        sk[tid] = yt[kKOff + (size_t)lqh * 128 + tid];
        sq[tid] = yt[(size_t)lqh * 128 + tid];
        float s2 = sk[tid] * sk[tid];
        s2 = block_red(s2);
        if (tid == 0) sc[0] = rsqrtf(s2 + gx::tp2::kRmsEps);
        __syncthreads();
        sk[tid] *= sc[0];
        float q2 = sq[tid] * sq[tid];
        q2 = block_red(q2);
        if (tid == 0) sc[1] = rsqrtf(q2 + gx::tp2::kRmsEps);
        __syncthreads();
        sq[tid] *= sc[1];
        const float beta = ab[(int64_t)t * 2 * kVH + lv];
        const float g = __expf(ab[(int64_t)t * 2 * kVH + kVH + lv]);
        const float v = yt[kVOff + (size_t)lv * 128 + tid];
        float kv = 0.0f;
        for (int i = 0; i < 128; ++i) kv = fmaf(S[(size_t)i * 128 + tid], sk[i], kv);
        const float delta = (v - g * kv) * beta;
        for (int i = 0; i < 128; ++i) {
            float* sp = &S[(size_t)i * 128 + tid];
            *sp = fmaf(g, *sp, sk[i] * delta);
        }
        float o = 0.0f;
        for (int i = 0; i < 128; ++i) o = fmaf(S[(size_t)i * 128 + tid], sq[i], o);
        const float ov = o * rsqrtf(128.0f);
        float ss = ov * ov;
        ss = block_red(ss);
        if (tid == 0) sc[0] = rsqrtf(ss / 128.0f + gx::tp2::kRmsEps);
        __syncthreads();
        const int gi = lv * 128 + tid;
        out[(int64_t)t * kGateW + gi] = ov * sc[0] * ngam[tid] * sigm_f(z[(int64_t)t * kGateW + gi]);
    }
}

// RMSNorm + NEOX rope on the first kNrot dims of each W-wide head, f32 in and out.
template <int W>
__global__ void k_pfc_qrope32(const float* __restrict__ src, float* __restrict__ dst,
                              const float* __restrict__ gamma, int hstride, int tstride,
                              int pos0,
                              const gx::vis::MropePos3D* __restrict__ pos3d = nullptr,
                              int pos3d_base = 0, int n_pos3d = 0, int32_t prev_delta = 0,
                              gx::vis::MropeOpenGrp prev_open = gx::vis::kInactiveOpenGrp) {
    const int t = blockIdx.x;
    const int h = blockIdx.y;
    const int i = (int)threadIdx.x;
    __shared__ float sm[256];
    const float* s = src + (int64_t)t * tstride + (int64_t)h * hstride;
    float* o = dst + (int64_t)t * tstride + (int64_t)h * hstride;
    sm[i] = s[i];
    float ss = sm[i] * sm[i];
    ss = block_red(ss);
    __syncthreads();
    const float r = rsqrtf(ss * (1.0f / (float)W) + gx::tp2::kRmsEps);
    sm[i] = r * sm[i] * gamma[i];
    __syncthreads();
    if (i < (gx::tp2::kNrot >> 1)) {
        const int a = i, b = i + (gx::tp2::kNrot >> 1);
        const int rpos = pf_mrope_pos(pos0 + t, i, pos3d, pos3d_base, n_pos3d,
                                      prev_delta, prev_open);
        const float th = (float)rpos *
                         __powf(gx::tp2::kRopeBase, -2.0f * (float)i / (float)gx::tp2::kNrot);
        const float cs = __cosf(th), sn = __sinf(th);
        const float xa = sm[a], xb = sm[b];
        sm[a] = xa * cs - xb * sn;
        sm[b] = xa * sn + xb * cs;
    }
    __syncthreads();
    o[i] = sm[i];
}

// Copy the gate half of each q head straight through (it is only scaled by sigmoid later).
__global__ void k_pfc_qgate_copy32(const float* __restrict__ qg, float* __restrict__ qf, int n) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x) {
        const int t = i / (kQH * kHD);
        const int rest = i - t * (kQH * kHD);
        const int h = rest / kHD;
        const int d = rest - h * kHD;
        qf[(int64_t)t * kQW + (int64_t)h * 512 + kHD + d] = qg[(int64_t)t * kQW + (int64_t)h * 512 + kHD + d];
    }
}

__global__ void k_pfc_kv_append32(const Args A, const float* __restrict__ kf,
                                  const float* __restrict__ vf, int pos0,
                                  const gx::vis::MropePos3D* __restrict__ pos3d = nullptr,
                                  int pos3d_base = 0, int n_pos3d = 0, int32_t prev_delta = 0,
                                  gx::vis::MropeOpenGrp prev_open = gx::vis::kInactiveOpenGrp) {
    constexpr int kLKV = gx::tp2::kLocKvHeads;
    const int t = blockIdx.x;
    const int kvh = (kLKV == 1) ? 0 : (int)blockIdx.y;
    const int i = (int)threadIdx.x;  // 256
    __shared__ float sm[256];
    const int pos = pos0 + t;
    const float* kt = kf + ((int64_t)t * kLKV + kvh) * kHD;
    const float* vt = vf + ((int64_t)t * kLKV + kvh) * kHD;
    const float* gam = (const float*)A.lay[0].k_norm;
    sm[i] = kt[i];
    float ss = sm[i] * sm[i];
    ss = block_red(ss);
    __syncthreads();
    const float r = rsqrtf(ss * (1.0f / (float)kHD) + gx::tp2::kRmsEps);
    sm[i] = r * sm[i] * gam[i];
    __syncthreads();
    if (i < (gx::tp2::kNrot >> 1)) {
        const int a = i, b = i + (gx::tp2::kNrot >> 1);
        const int rpos = pf_mrope_pos(pos, i, pos3d, pos3d_base, n_pos3d, prev_delta, prev_open);
        const float th =
            (float)rpos * __powf(gx::tp2::kRopeBase, -2.0f * (float)i / (float)gx::tp2::kNrot);
        const float cs = __cosf(th), sn = __sinf(th);
        const float xa = sm[a], xb = sm[b];
        sm[a] = xa * cs - xb * sn;
        sm[b] = xa * sn + xb * cs;
    }
    __syncthreads();
    if (A.kv_i8) {
        bool done4 = false;
        if constexpr (gx::tp2::kAllowNvfp4Kv) {
            if (A.kv_i8 == 2) {
                gx::tp2::kv4_store_pair(A, sm, vt, pos, kvh);
                done4 = true;
            }
        }
        if (!done4) {
            kv8_store(sm, gx::tp2::kv8_kw(A, pos, kvh), gx::tp2::kv8_ksw(A, pos, kvh), kHD);
            __syncthreads();
            sm[i] = vt[i];
            __syncthreads();
            kv8_store(sm, gx::tp2::kv8_vw(A, pos, kvh), gx::tp2::kv8_vsw(A, pos, kvh), kHD);
        }
    } else {
        const int64_t fo = ((int64_t)gx::tp2::kv_fp16_head(A, kvh) * kMaxPos + pos) * kHD + i;
        A.kc[fo] = __float2half_rn(sm[i]);
        A.vc[fo] = __float2half_rn(vt[i]);
    }
}

__global__ void k_pfc_swiglu32(const float* __restrict__ g, const float* __restrict__ u,
                               float* __restrict__ out, int n) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x)
        out[i] = silu_f(g[i]) * u[i];
}

__global__ void k_pfc_hc_mixed32(const float* __restrict__ xn, const float* __restrict__ g32,
                                 float* __restrict__ mixed, int C) {
    const int t = blockIdx.x;
    const float* xt = xn + (int64_t)t * kDh;
    const float* gt = g32 + (int64_t)t * kDh;
    float* mt = mixed + (int64_t)t * kE;
    for (int i = threadIdx.x; i < kE; i += blockDim.x) {
        float acc = 0.0f;
        for (int c = 0; c < kHc; ++c) acc += xt[c * kE + i] * sigm_f(gt[c * kE + i]);
        mt[i] = 0.25f * acc;
    }
}

// ---------------------------------------------------------------- HC read / write (f32)
template <typename Spec = gx::ActiveSpec>
static bool pfc_hc_read(PfRun& R, int r, const Args& A, int site, int nt, hipStream_t s,
                        const float* fuse_bo = nullptr, const uint16_t* fuse_bnc_bf16 = nullptr,
                        const float* fuse_prev_inj = nullptr, __half* mixed_xh_out = nullptr) {
    if constexpr (Spec::kFamily == gx::ModelFamily::kNemoChonk95B ||
                  Spec::kFamily == gx::ModelFamily::kDeepSeekV41Flash) {
        (void)R; (void)r; (void)A; (void)site; (void)nt; (void)s;
        (void)fuse_bo; (void)fuse_bnc_bf16; (void)fuse_prev_inj; (void)mixed_xh_out;
        return true;
    } else {
    Pf& P = R.P[r];
    PFDBG("  card %d hc_read site %d\n", r, site);
    PfC& C = R.C[r];
    const LayerAddr& L = *g_pf_lay;
    C.xh_src = nullptr;
    C.xh_ptr = nullptr;
    C.xh_n = 0;
    {
        const bool hc_soa_s = L.hcd8[site].q && L.hcu8[site].q;
        const bool hc_q8s_s = !hc_soa_s && (A.hc_quant == 8) && L.hc_down[site] && L.hc_up[site];
        if (((gx_s503::s503_mask() & 1) != 0) && ((gx_w6d::w6d_mask() & 2) != 0) &&
            !pf_lo_on() && !pf_f32_on() && (hc_soa_s || hc_q8s_s)) {
            if (fuse_bo && fuse_prev_inj) {
                gx_s503::k_s503_hc_rms_inj_f16<kE, kHc, true><<<nt, 256, 0, s>>>(
                    C.R, fuse_bo, fuse_bnc_bf16, fuse_prev_inj,
                    (const float*)L.hc_norm[site], (const uint16_t*)L.hc_inj[site],
                    nullptr, C.xh, C.psc, C.inj, nt, gx::tp2::kRmsEps);
            } else {
                gx_s503::k_s503_hc_rms_inj_f16<kE, kHc, false><<<nt, 256, 0, s>>>(
                    C.R, nullptr, nullptr, nullptr,
                    (const float*)L.hc_norm[site], (const uint16_t*)L.hc_inj[site],
                    nullptr, C.xh, C.psc, C.inj, nt, gx::tp2::kRmsEps);
            }
            if (hc_soa_s) {
                if (!pf_upload_mat(P, (__half*)P.tile, L.hcd8[site], kLRl, kDh, s)) return false;
            } else {
                if (!pf_upload_q8s16(P, L.hc_down[site], kLRl, kDh, s)) return false;
            }
            gx_w6d::PfHipBlasLt* lt = (R.lt[r].h != nullptr && ((gx_w6d::w6d_mask() & 4) != 0)) ? &R.lt[r] : nullptr;
            if (!pf_gemm_f32c(P, P.tile, C.xh, C.ld32, kLRl, nt, kDh, 0.0f, s, lt)) return false;
            // C.xl holds ld16 [0..nt*kLRl) and disjoint mixed_xh [nt*kLRl..nt*(kLRl+kE)), leaving C.xh intact!
            gx_w6d4::k_w6d4_silu_scale_f16<<<gx::tp2::grd(nt * kLRl, 256), 256, 0, s>>>(
                C.ld32, C.xl, nt * kLRl, 0.25f);
            if (hc_soa_s) {
                if (!pf_upload_mat(P, (__half*)P.tile, L.hcu8[site], kDh, kLRl, s)) return false;
            } else {
                if (!pf_upload_q8s16(P, L.hc_up[site], kDh, kLRl, s)) return false;
            }
            __half* mxh = mixed_xh_out ? mixed_xh_out : (C.xl + (size_t)nt * kLRl);
            const int hcu_blocks = (kE / 64) * ((nt + 63) / 64);
            gx_s503::k_s503_hc_up_mix_f16<kE, kHc, kLRl>
                <<<hcu_blocks, 256, 0, s>>>(
                    (const __half*)P.tile, C.xl, C.R, C.psc, (const float*)L.hc_norm[site],
                    C.mixed, mxh, nt);
            C.xh_src = C.mixed;
            C.xh_ptr = mxh;
            C.xh_n = (int64_t)nt * kE;
            PFDONE("hc_read_s503");
            return true;
        }
    }
    const bool w6d_hc = (gx_w6d::w6d_mask() & 1) != 0;
    const bool w6d_f16 = ((gx_w6d::w6d_mask() & 2) != 0) && !pf_lo_on() && !pf_f32_on();
    if (w6d_hc) {
        if ((gx_w6d4::w6d4_mask() & 2) != 0) {
            gx_w6d4::k_w6d4_hc_rms_inj_f16<kE, kHc><<<nt, 256, 0, s>>>(
                C.R, (const float*)L.hc_norm[site], (const uint16_t*)L.hc_inj[site],
                C.xn, w6d_f16 ? C.xh : nullptr, C.psc, C.inj, nt, gx::tp2::kRmsEps);
        } else {
            gx_w6d::k_w6d_hc_rms_inj_f16<kE, kHc><<<nt, 256, 0, s>>>(
                C.R, (const float*)L.hc_norm[site], (const uint16_t*)L.hc_inj[site],
                C.xn, w6d_f16 ? C.xh : nullptr, C.psc, C.inj, nt, gx::tp2::kRmsEps);
        }
        if (w6d_f16) { C.xh_src = C.xn; C.xh_n = (int64_t)nt * kDh; }
    } else {
        k_pfc_hc_rms<<<dim3(nt, kHc), 256, 0, s>>>(C.R, (const float*)L.hc_norm[site], C.xn, C.psc, nt);
    }
    const bool hc_soa = L.hcd8[site].q && L.hcu8[site].q;
    if (hc_soa) {
        if (!pfc_gemm32(R, r, L.hcd8[site], C.xn, kLRl, kDh, nt, C.ld32, s)) return false;
    } else {
        if (A.hc_quant != 8) {
            std::printf("prefill: HC site %d needs --hc-quant 0 (SoA) or 8 (Q8_0), have %d\n", site,
                        A.hc_quant);
            return false;
        }
        if (!pfc_gemm32_q8s(R, r, L.hc_down[site], C.xn, kLRl, kDh, nt, C.ld32, s)) return false;
    }
    C.xh_src = nullptr; C.xh_n = 0;
    if ((gx_w6d4::w6d4_mask() & 2) != 0 && w6d_f16) {
        gx_w6d4::k_w6d4_silu_scale_f16<<<gx::tp2::grd(nt * kLRl, 256), 256, 0, s>>>(
            C.ld32, C.xh, nt * kLRl, 0.25f);
        C.xh_src = C.ld32; C.xh_n = (int64_t)nt * kLRl;
    } else {
        k_pfc_silu_scale<<<gx::tp2::grd(nt * kLRl, 256), 256, 0, s>>>(C.ld32, nt * kLRl, 0.25f);
    }
    if (hc_soa) {
        if (!pfc_gemm32(R, r, L.hcu8[site], C.ld32, kDh, kLRl, nt, C.hcu, s)) return false;
    } else {
        if (!pfc_gemm32_q8s(R, r, L.hc_up[site], C.ld32, kDh, kLRl, nt, C.hcu, s)) return false;
    }
    if (w6d_hc) {
        gx_w6d::k_w6d_hc_mixed32_f16<kE, kHc><<<nt, 256, 0, s>>>(
            C.xn, C.hcu, C.mixed, w6d_f16 ? C.xh : nullptr, nt);
        if (w6d_f16) { C.xh_src = C.mixed; C.xh_n = (int64_t)nt * kE; }
    } else {
        k_pfc_hc_inject<<<nt, 256, 0, s>>>(C.xn, (const uint16_t*)L.hc_inj[site], C.inj, nt);
        k_pfc_hc_mixed32<<<nt, 256, 0, s>>>(C.xn, C.hcu, C.mixed, nt);
    }
    PFDONE("hc_read");
    return true;
    }  // else (!kNemoChonk95B)
}

static inline void pfc_hc_write(PfC& C, int nt, hipStream_t s) {
    PFDBG("  hc_write %d\n", nt);
    if ((gx_w6d::w6d_mask() & 1) != 0) {
        gx_w6d::k_w6d_hc_write_v4<kE, kHc><<<dim3(((kE >> 2) + 255) / 256, (unsigned)nt), 256, 0, s>>>(
            C.R, C.bo, C.inj, nt);
    } else {
        k_pfc_hc_write<<<gx::tp2::grd(nt * kDh, 256), 256, 0, s>>>(C.R, C.bo, C.inj, (int64_t)nt * kDh);
    }
}

// ---------------------------------------------------------------- GDN half (f32)
// 44.42: opt-out switches so every prefill upgrade can be A/B'd without a rebuild.
static inline bool pf_env_on(const char* name) {
    const char* e = getenv(name);
    return e && *e && *e != '0';
}

// ---- 44.42 upgrade 1: register-resident 96-block GDN SSM (plan prefill_gdn_reg96.hip)
// plans/prefill_gdn_reg96.hip â€” Register-Resident 96-Block GDN SSM Prefill Kernel
//
// Replaces 24-block VRAM-streaming k_pfc_gdn_ssm32 (which streamed S 3x per token = 905 GB/4K
// on only 24/96 CUs -> 2,788 ms at 4K).
//
// Design:
//   - Grid: dim3(kVH=24, 4) = 96 blocks (100% of RX 7900 XTX CUs), 256 threads/block (8 warps).
//   - Each block owns 32 value columns of S[128][128]; each warp owns 16 rows x 32 cols ->
//     S stays 100% in 16 FP32 VGPRs per lane (float s[16]) for the ENTIRE chunk C!
//   - Global VRAM traffic for S drops 512x (read once at t=0, written once at t=C-1).
//   - Exact FP32 math (same order as k_pfc_gdn_ssm32):
//       1. k_pfc_gdn_ssm_reg96: register-resident recurrence -> writes scaled o to C.s32
//       2. k_pfc_gdn_norm_gate: 128-wide RMSNorm * ngam * sigm(z) in place on C.s32


// Grid: dim3(kVH, 4) = (24, 4) = 96 blocks, Block: 256 threads (8 warps x 32 lanes)
// Each block holds S[128][c_base .. c_base+31] entirely in registers (16 floats/thread).
__global__ void __launch_bounds__(256, 2)
k_pfc_gdn_ssm_reg96(const float* __restrict__ y,
                    float* __restrict__ ssm_st,
                    const float* __restrict__ ab,
                    float* __restrict__ out,
                    int C) {
    constexpr int kQKH  = gx::ActiveSpec::kLocQkHeads;
    constexpr int kKOff = kQKH * 128;
    constexpr int kVOff = 2 * kKOff;
    const int lv = (int)blockIdx.x;       // 0..kVH-1 local v head
    const int c_blk = (int)blockIdx.y;    // 0..3 -> columns [c_blk*32 .. c_blk*32+31]
    const int lqh = lv % kQKH;            // 0..kQKH-1 local q/k head
    const int tid = (int)threadIdx.x;     // 0..255
    const int w = tid >> 5;               // 0..7 (owns rows w*16 .. w*16+15)
    const int lane = tid & 31;            // 0..31 (column within 32-col slice)
    const int col = c_blk * 32 + lane;    // 0..127

    float* S = ssm_st + (size_t)lv * 128 * 128;

    // Load S[w*16 .. w*16+15][col] ONCE into registers
    float s[16];
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        s[i] = S[(size_t)(w * 16 + i) * 128 + col];
    }

    __shared__ float sk[128];
    __shared__ float sq[128];
    __shared__ float red[8][33];          // +1 pad for bank-conflict-free col sum
    __shared__ float nrm_sm[8];           // warp partials for 128-elem L2 norm

    const float inv_sqrt128 = rsqrtf(128.0f);

    for (int t = 0; t < C; ++t) {
        const float* yt = y + (int64_t)t * kQkvW;

        // Co-op load & L2-normalize k (warps 0..3, tid 0..127) and q (warps 4..7, tid 128..255) simultaneously!
        if (tid < 128) {
            const float kv0 = yt[kKOff + (size_t)lqh * 128 + tid];
            sk[tid] = kv0;
            float p = kv0 * kv0;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) p += __shfl_down(p, o, 32);
            if (lane == 0) nrm_sm[w] = p;
        } else {
            const int j = tid - 128;
            const float qv0 = yt[(size_t)lqh * 128 + j];
            sq[j] = qv0;
            float p = qv0 * qv0;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) p += __shfl_down(p, o, 32);
            if (lane == 0) nrm_sm[w] = p;
        }
        __syncthreads();

        if (tid < 128) {
            const float k2 = (nrm_sm[0] + nrm_sm[1]) + (nrm_sm[2] + nrm_sm[3]);
            sk[tid] *= rsqrtf(k2 + gx::tp2::kRmsEps);
        } else {
            const float q2 = (nrm_sm[4] + nrm_sm[5]) + (nrm_sm[6] + nrm_sm[7]);
            sq[tid - 128] *= rsqrtf(q2 + gx::tp2::kRmsEps);
        }
        __syncthreads();

        // Phase 1: kv_w = sum_{i=0..15} S[w*16+i][col] * sk[w*16+i]
        float kv_w = 0.0f;
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            kv_w = fmaf(s[i], sk[w * 16 + i], kv_w);
        }
        red[w][lane] = kv_w;
        __syncthreads();

        const float kv = ((red[0][lane] + red[1][lane]) + (red[2][lane] + red[3][lane])) +
                         ((red[4][lane] + red[5][lane]) + (red[6][lane] + red[7][lane]));
        const float beta = ab[(int64_t)t * 2 * kVH + lv];
        const float g = __expf(ab[(int64_t)t * 2 * kVH + kVH + lv]);
        const float v = yt[kVOff + (size_t)lv * 128 + col];
        const float delta = (v - g * kv) * beta;

        // Phase 2: fused register S update + output dot o_w
        float o_w = 0.0f;
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            const float sv = fmaf(g, s[i], sk[w * 16 + i] * delta);
            s[i] = sv;
            o_w = fmaf(sv, sq[w * 16 + i], o_w);
        }
        red[w][lane] = o_w;
        __syncthreads();

        if (w == 0) {
            const float o = ((red[0][lane] + red[1][lane]) + (red[2][lane] + red[3][lane])) +
                            ((red[4][lane] + red[5][lane]) + (red[6][lane] + red[7][lane]));
            out[(int64_t)t * kGateW + lv * 128 + col] = o * inv_sqrt128;
        }
    }

    // Store updated S[w*16 .. w*16+15][col] ONCE back to VRAM
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        S[(size_t)(w * 16 + i) * 128 + col] = s[i];
    }
}

// Epilogue: 128-wide RMSNorm * ngam * sigm(z) in place on C.s32
// Grid: dim3(C, kVH), Block: 128 threads
__global__ void k_pfc_gdn_norm_gate(float* __restrict__ out,
                                    const float* __restrict__ z,
                                    const float* __restrict__ ngam,
                                    int C) {
    const int t = (int)blockIdx.x;
    const int lv = (int)blockIdx.y;
    const int tid = (int)threadIdx.x;  // 0..127
    const int gi = lv * 128 + tid;
    const int64_t idx = (int64_t)t * kGateW + gi;
    const float ov = out[idx];
    float ss = ov * ov;
    ss = block_red(ss);
    __shared__ float inv_rms;
    if (tid == 0) inv_rms = rsqrtf(ss / 128.0f + gx::tp2::kRmsEps);
    __syncthreads();
    out[idx] = ov * inv_rms * ngam[tid] * sigm_f(z[idx]);
}

template <typename Spec = gx::ActiveSpec>
static bool pfc_gdn_stage(PfRun& R, int r, const Args& A, int nt, hipStream_t s) {
    if constexpr (Spec::kFamily == gx::ModelFamily::kNemoChonk95B ||
                  Spec::kFamily == gx::ModelFamily::kDeepSeekV41Flash) {
        (void)R; (void)r; (void)A; (void)nt; (void)s;
        return true;
    } else {
    PFDBG("  card %d gdn\n", r);
    PfC& C = R.C[r];
    const LayerAddr& L = *g_pf_lay;
    if (!pfc_gemm32(R, r, L.qkv8, C.mixed, kQkvW, kE, nt, C.qkv32, s)) return false;
    if ((gx_s503::s503_mask() & 4) != 0) {
        gx_s503::launch_s503_gdn_conv32<kQkvW>(C.qkv32, (const float*)L.conv, A.conv_st, C.y32, nt, s);
    } else if ((gx_w6d3::w6d3_mask() & 4) != 0) {
        gx_w6d3::k_w6d3_gdn_conv32<kQkvW, 4><<<gx::tp2::grd(kQkvW, 64), 64, 0, s>>>(
            C.qkv32, (const float*)L.conv, A.conv_st, C.y32, nt);
    } else {
        k_pfc_gdn_conv32<<<gx::tp2::grd(kQkvW, 256), 256, 0, s>>>(C.qkv32, (const float*)L.conv,
                                                                 A.conv_st, C.y32, nt);
    }
    if (!pfc_gemm32(R, r, L.agate8, C.mixed, kGateW, kE, nt, C.z32, s)) return false;
    if ((gx_w6d3::w6d3_mask() & 2) != 0 && !pf_f32_on() && !pf_lo_on()) {
        const int64_t nmx = (int64_t)nt * kE;
        if (C.xh_src != C.mixed || C.xh_n != nmx) {
            gx_w6d::launch_f32_to_f16_fast(C.mixed, C.xh, nmx, s);
            C.xh_src = C.mixed; C.xh_ptr = nullptr; C.xh_n = nmx;
        }
        const __half* xh_ab = C.xh_ptr ? C.xh_ptr : C.xh;
        gx_w6d3::k_w6d3_gdn_ab_wmma<kE, kVH><<<dim3((2 * kVH + 15) / 16, (nt + 63) / 64), 256, 0, s>>>(
            xh_ab, (const uint16_t*)L.alpha, (const uint16_t*)L.beta,
            (const float*)L.ssm_a, (const float*)L.dt, C.ab, nt);
    } else if ((gx_w6d3::w6d3_mask() & 4) != 0) {
        gx_w6d3::k_w6d3_gdn_ab_exact<kE, kVH><<<nt, 256, 0, s>>>(
            C.mixed, (const uint16_t*)L.alpha, (const uint16_t*)L.beta,
            (const float*)L.ssm_a, (const float*)L.dt, C.ab, nt);
    } else {
        k_pfc_gdn_ab<<<dim3(nt, kVH), 256, 0, s>>>(C.mixed, (const uint16_t*)L.alpha,
                                                   (const uint16_t*)L.beta, (const float*)L.ssm_a,
                                                   (const float*)L.dt, C.ab, nt);
    }
    // Wave 3B (s46.6): FlashQLA Hybrid Head-Split BT=32 WY WMMA GDN (2.7-3.8x faster than reg96,
    // 0 spills, 0.0 B extra VRAM by aliasing dead QSA buffers C.qg32, Q.qf, and P.tile!).
    // GX_PF_GDN_FQL=0 or GX_PF_GDN_REG=1 reverts to exact FP32 reg96.
    auto make_fql_view = [&](gx::gdn_fql::PfGdnFql& Gf) -> bool {
        const int Cc = R.Ccap;
        if (Cc < 32 || !C.qg32 || !R.Q[r].qf || !R.P[r].tile || R.P[r].tile_bytes < (16u << 20))
            return false;
        const int nch = (Cc + 31) / 32;
        constexpr int Pmax = (kVH <= 16) ? 8 : 4;
        auto a256 = [](size_t x) -> size_t { return (x + 255u) & ~(size_t)255u; };
        const size_t qg_lim = (size_t)Cc * (size_t)kQW * 4u;
        const size_t qf_lim = (size_t)Cc * (size_t)kQW * 4u;
        const size_t tl_lim = R.P[r].tile_bytes;
        const size_t b_hcd2 = (size_t)kVH * (size_t)Cc * 128u * sizeof(_Float16);
        const size_t b_hcd4 = (size_t)kVH * (size_t)Cc * 128u * sizeof(float);
        const size_t b_kdt  = (size_t)kVH * (size_t)nch * 128u * 32u * sizeof(_Float16);
        const size_t b_p    = (size_t)kVH * (size_t)nch * 32u * 32u * sizeof(_Float16);
        const size_t st1    = (size_t)kVH * 128u * 128u;
        const size_t b_hex  = (size_t)(Pmax - 1) * st1 * sizeof(float);
        const size_t b_sen  = (size_t)Pmax * st1 * sizeof(float);
        const size_t b_mbuf = (size_t)(Pmax - 1) * st1 * sizeof(_Float16);
        const size_t b_g    = (size_t)kVH * (size_t)nch * sizeof(float);
        const size_t b_pf   = (size_t)Pmax * (size_t)kVH * sizeof(int);

        uint8_t* p_qg = (uint8_t*)C.qg32;
        size_t o = 0;
        Gf.W  = (_Float16*)(p_qg + o); o = a256(o + b_hcd2);
        Gf.Qs = (_Float16*)(p_qg + o); o = a256(o + b_hcd2);
        Gf.P  = (_Float16*)(p_qg + o); o = a256(o + b_p);
        if (o > qg_lim) return false;

        uint8_t* p_qf = (uint8_t*)R.Q[r].qf;
        o = 0;
        Gf.U   = (float*)(p_qf + o);    o = a256(o + b_hcd4);
        Gf.KdT = (_Float16*)(p_qf + o); o = a256(o + b_kdt);
        if (o > qf_lim) return false;

        uint8_t* p_tl = (uint8_t*)R.P[r].tile;
        o = 0;
        Gf.H_exit     = (float*)(p_tl + o);    o = a256(o + b_hex);
        Gf.S_entry    = (float*)(p_tl + o);    o = a256(o + b_sen);
        Gf.M_buf      = (_Float16*)(p_tl + o); o = a256(o + b_mbuf);
        Gf.gend       = (float*)(p_tl + o);    o = a256(o + b_g);
        Gf.gsum       = (float*)(p_tl + o);    o = a256(o + b_g);
        Gf.warmup_cnt = (int*)(p_tl + o);      o = a256(o + b_pf);
        Gf.fallback   = (int*)(p_tl + o);      o = a256(o + b_pf);
        if (o > tl_lim) return false;

        Gf.Ccap = Cc;
        Gf.nch_max = nch;
        Gf.P_max = Pmax;
        return true;
    };
    static const char* fql_env = std::getenv("GX_PF_GDN_FQL");
    static const bool fql_on = !pf_env_on("GX_PF_GDN_REG") && !pf_env_on("GX_PF_GDN_OLD") &&
                               !pf_env_on("GX_PF_GDN_WY") && (fql_env == nullptr || fql_env[0] != '0');
    static const char* fql_p_env = std::getenv("GX_PF_GDN_FQL_P");
    static const int fql_p_ov = fql_p_env ? std::atoi(fql_p_env) : 0;
    static const char* fql_thr_env = std::getenv("GX_PF_GDN_FQL_THR");
    static const float fql_thr = fql_thr_env ? (float)std::atof(fql_thr_env) : -10.0f;

    if (A.gdn_i8)
        gx::tp2::sq_gdn::launch_i8_to_f32<gx::ActiveSpec>(A.ssm_q8, A.ssm_sc, A.ssm_st, s);
    const bool w6d_f16 = ((gx_w6d::w6d_mask() & 2) != 0) && !pf_lo_on() && !pf_f32_on();
    auto launch_norm_gate = [&]() {
        if ((gx_w6d4::w6d4_mask() & 2) != 0) {
            gx_w6d4::k_w6d4_gdn_norm_gate_f16<kGateW, kVH><<<dim3(nt, (kVH + 7) / 8), 256, 0, s>>>(
                C.s32, C.z32, (const float*)L.ssm_norm, w6d_f16 ? C.xh : nullptr, nt, gx::tp2::kRmsEps);
            if (w6d_f16) { C.xh_src = C.s32; C.xh_ptr = nullptr; C.xh_n = (int64_t)nt * kGateW; }
        } else {
            k_pfc_gdn_norm_gate<<<dim3(nt, kVH), 128, 0, s>>>(C.s32, C.z32, (const float*)L.ssm_norm, nt);
        }
    };
    gx::gdn_fql::PfGdnFql Gf{};
    if (pf_env_on("GX_PF_GDN_OLD")) {
        k_pfc_gdn_ssm32<<<kVH, 128, 0, s>>>(C.y32, C.z32, A.ssm_st, (const float*)L.ssm_norm, C.ab,
                                            C.s32, nt);
    } else if (pf_env_on("GX_PF_GDN_WY") && nt >= 32 && R.GdnWy[r].W != nullptr) {
        // 44.50: algebraically exact BT=32 chunked-WY recurrence (plan prefill_gdn_wy.hip).
        const int nchunks = (nt + 31) / 32;
        k_pfc_gdn_wy_prep<<<dim3(nchunks, kVH), 128, 0, s>>>(C.y32, C.ab, R.GdnWy[r], nt, nchunks);
        k_pfc_gdn_wy_recur<<<dim3(kVH, 4), 128, 0, s>>>(R.GdnWy[r], A.ssm_st, C.s32, nt, nchunks);
        launch_norm_gate();
    } else if (fql_on && nt >= 64 && make_fql_view(Gf)) {
        if ((gx_s503::s503_mask() & 8) != 0)
            gx_s503::pf_gdn_fql_launch_s503<0>(Gf, C.y32, C.ab, A.ssm_st, C.s32, nt, s, fql_p_ov, fql_thr);
        else
            gx::gdn_fql::pf_gdn_fql_launch(Gf, C.y32, C.ab, A.ssm_st, C.s32, nt, s, fql_p_ov, fql_thr);
        launch_norm_gate();
    } else {
        k_pfc_gdn_ssm_reg96<<<dim3(kVH, 4), 256, 0, s>>>(C.y32, A.ssm_st, C.ab, C.s32, nt);
        launch_norm_gate();
    }
    if (A.gdn_i8)
        gx::tp2::sq_gdn::launch_f32_to_i8<gx::ActiveSpec>(A.ssm_st, A.ssm_q8, A.ssm_sc, s);
    if (!pfc_gemm32(R, r, L.ssmout8, C.s32, kE, kGateW, nt, C.bo, s)) return false;
    PFDONE("gdn");
    return true;
    }  // else (!kNemoChonk95B)
}

// ---------------------------------------------------------------- QSA half (f32)
// ---- 44.43 upgrade 2: GQA-12 WMMA FlashAttention + fast indexer (plan prefill_qsa_fast.hip)
using v16f16_q = _Float16 __attribute__((ext_vector_type(16)));
using v8f32_q  = float    __attribute__((ext_vector_type(8)));

// ============================================================================
// 1. GQA-12 WMMA FlashAttention Split Kernel
//    Grid:  dim3(ns, kSpl), Block: 256 threads (8 warps x wave32)
//    Output: part[((tk * kQH + h) * kSpl + si) * (2 + kHD)] (exact k_pfc_attn_split format)
// ============================================================================
__global__ void __launch_bounds__(256, 2)
k_pfc_attn_gqa12_wmma(const Args A, const float* __restrict__ qf,
                      const int* __restrict__ sel, const int* __restrict__ nsel,
                      int pos0, int nt, float* __restrict__ part) {
    constexpr int kLKV = gx::tp2::kLocKvHeads;
    constexpr int kGqa = kQH / kLKV;
    const int tk = (int)blockIdx.x;
    if (tk >= nt) return;
    const int si = (int)blockIdx.y;
    const int kvh = (kLKV == 1) ? 0 : (int)blockIdx.z;
    const int h0  = (kLKV == 1) ? 0 : (kvh * kGqa);
    const int tid = (int)threadIdx.x;   // 0..255
    const int wid = tid >> 5;           // 0..7
    const int lane = tid & 31;          // 0..31
    const int l16 = lane & 15;
    const int half = lane >> 4;

    const int nselv = nsel ? nsel[tk] : -1;
    const int sparse = (nselv > 0) ? 1 : 0;
    const int pos = pos0 + tk;
    const int n = sparse ? nselv : (pos + 1);
    const int* st = sel ? (sel + (int64_t)tk * kIdxW) : nullptr;

    const int span = (n + kSpl - 1) / kSpl;
    const int s0 = si * span;
    if (s0 >= n) {
        // Empty split for all kGqa heads in this KV group
        for (int h = 0; h < kGqa; ++h) {
            float* pt = part + (((int64_t)tk * kQH + (h0 + h)) * kSpl + si) * (2 + kHD);
            pt[2 + tid] = 0.0f;
            if (tid == 0) {
                pt[0] = -1e30f;
                pt[1] = 0.0f;
            }
        }
        return;
    }
    const int s1 = min(n, s0 + span);

    // Padded LDS (+2 halfs = 258 halfs = 129 words -> gcd(129, 32)=1, bank-conflict-free col reads!)
    __shared__ _Float16 smQ[16][258];
    __shared__ _Float16 smKV[16][258];
    __shared__ float    smS_red[8][16][16];
    __shared__ float    smS[16][16];
    __shared__ _Float16 smP[16][16];
    __shared__ float    sm_m[16];
    __shared__ float    sm_l[16];
    __shared__ float    sm_alpha[16];
    __shared__ int      smCell[16];

    const float* q_tok = qf + (int64_t)tk * kQW;
    for (int h = 0; h < kGqa; ++h) {
        const float v = q_tok[(size_t)(h0 + h) * 512 + tid];
        smQ[h][tid] = (_Float16)fmaxf(-65000.f, fminf(65000.f, v));
    }
    for (int h = kGqa; h < 16; ++h) smQ[h][tid] = (_Float16)0.0f;
    if (tid < 16) {
        sm_m[tid] = -1e30f;
        sm_l[tid] = 0.0f;
        sm_alpha[tid] = 0.0f;
    }
    __syncthreads();

    // Each warp wid (0..7) permanently holds 2 output D-tiles (cols wid*32 .. wid*32+31)
    v8f32_q accO[2] = {{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f},
                       {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f}};

    // Thread mapping for loading 16 KV cells x 256 dims: 16 cells (j) x 16 groups of 16 dims (g)
    const int ld_j = tid >> 4;   // 0..15 (cell in tile)
    const int ld_g = tid & 15;   // 0..15 -> dims [ld_g*16 .. ld_g*16+15]
    const int ld_d0 = ld_g * 16;
    const int ld_sg = ld_g >> 2; // 0..3 (64-element int8 scale group)

    for (int t0 = s0; t0 < s1; t0 += 16) {
        const int cnt = min(16, s1 - t0);
        if (tid < cnt) smCell[tid] = sparse ? st[t0 + tid] : (t0 + tid);
        __syncthreads();

        // ---- Step 1: Co-op load K[0..cnt-1][0..255] into smKV
        if (ld_j < cnt) {
            const int cell = smCell[ld_j];
            if (A.kv_i8) {
                bool done4 = false;
                if constexpr (gx::tp2::kAllowNvfp4Kv) {
                    if (A.kv_i8 == 2) {
                        uint2 u2;
                        __builtin_memcpy(&u2, kv8_k(A, cell, kvh) + ld_g * 8, 8);
                        const float sc = gx::tp2::kv4_eff_sc(gx::tp2::kv8_ksp(A, cell, kvh), ld_g);
                        gx::tp2::kv4_unpack_g16(u2.x, u2.y, sc, &smKV[ld_j][ld_d0]);
                        done4 = true;
                    }
                }
                if (!done4) {
                    const int8_t* kr = kv8_k(A, cell, kvh) + ld_d0;
                    const float sc = kv8_ks(A, cell, ld_sg, kvh);
                    const uint4 packed = *(const uint4*)kr;
                    const uint32_t w[4] = {packed.x, packed.y, packed.z, packed.w};
#pragma unroll
                    for (int wi = 0; wi < 4; ++wi) {
                        const uint32_t u = w[wi];
                        smKV[ld_j][ld_d0 + wi * 4 + 0] = (_Float16)(sc * (float)(int8_t)(u & 0xFFu));
                        smKV[ld_j][ld_d0 + wi * 4 + 1] = (_Float16)(sc * (float)(int8_t)((u >> 8) & 0xFFu));
                        smKV[ld_j][ld_d0 + wi * 4 + 2] = (_Float16)(sc * (float)(int8_t)((u >> 16) & 0xFFu));
                        smKV[ld_j][ld_d0 + wi * 4 + 3] = (_Float16)(sc * (float)(int8_t)((u >> 24) & 0xFFu));
                    }
                }
            } else {
                const __half* kr = A.kc + ((size_t)gx::tp2::kv_fp16_head(A, kvh) * kMaxPos + (size_t)cell) * kHeadDim + ld_d0;
#pragma unroll
                for (int k = 0; k < 16; ++k) smKV[ld_j][ld_d0 + k] = (_Float16)__half2float(kr[k]);
            }
        } else {
#pragma unroll
            for (int k = 0; k < 16; ++k) smKV[ld_j][ld_d0 + k] = (_Float16)0.0f;
        }
        __syncthreads();

        // ---- Step 2: Q @ K^T via 8 warps splitting D=256 (each warp = 32 dims = 2 WMMAs)
        v8f32_q s_acc = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const int ko = wid * 32 + ks * 16;
            v16f16_q aq, bk;
#pragma unroll
            for (int k = 0; k < 16; ++k) {
                aq[k] = smQ[l16][ko + k];
                bk[k] = smKV[l16][ko + k];
            }
            s_acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(aq, bk, s_acc);
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            smS_red[wid][i * 2 + half][l16] = s_acc[i];
        }
        __syncthreads();

        // ---- Step 3: Reduce 8 warps + Online Softmax across 12 heads x 16 cells in parallel!
        // tid = h*16 + j (h=0..15, j=0..15); each head's 16 cells live in one half-warp!
        {
            const int h = tid >> 4;
            const int j = tid & 15;
            if (h < kGqa) {
                float sc = ((smS_red[0][h][j] + smS_red[1][h][j]) + (smS_red[2][h][j] + smS_red[3][h][j])) +
                           ((smS_red[4][h][j] + smS_red[5][h][j]) + (smS_red[6][h][j] + smS_red[7][h][j]));
                sc = (j < cnt) ? (sc * 0.0625f) : -1e30f;

                float tmax = sc;
                tmax = fmaxf(tmax, __shfl_xor(tmax, 8, 32));
                tmax = fmaxf(tmax, __shfl_xor(tmax, 4, 32));
                tmax = fmaxf(tmax, __shfl_xor(tmax, 2, 32));
                tmax = fmaxf(tmax, __shfl_xor(tmax, 1, 32));

                const float mold = sm_m[h];
                const float mnew = fmaxf(mold, tmax);
                const float alpha = __expf(mold - mnew);
                const float e = (j < cnt) ? __expf(sc - mnew) : 0.0f;

                float tsum = e;
                tsum += __shfl_xor(tsum, 8, 32);
                tsum += __shfl_xor(tsum, 4, 32);
                tsum += __shfl_xor(tsum, 2, 32);
                tsum += __shfl_xor(tsum, 1, 32);

                smP[h][j] = (_Float16)e;
                if (j == 0) {
                    sm_alpha[h] = alpha;
                    sm_m[h] = mnew;
                    sm_l[h] = sm_l[h] * alpha + tsum;
                }
            } else {
                smP[h][j] = (_Float16)0.0f;
                if (j == 0) sm_alpha[h] = 0.0f;
            }
        }
        __syncthreads();

        // ---- Step 4: Co-op load V[0..cnt-1][0..255] into smKV (reusing K buffer!)
        if (ld_j < cnt) {
            const int cell = smCell[ld_j];
            if (A.kv_i8) {
                bool done4 = false;
                if constexpr (gx::tp2::kAllowNvfp4Kv) {
                    if (A.kv_i8 == 2) {
                        uint2 u2;
                        __builtin_memcpy(&u2, kv8_v(A, cell, kvh) + ld_g * 8, 8);
                        const float sc = gx::tp2::kv4_eff_sc(gx::tp2::kv8_vsp(A, cell, kvh), ld_g);
                        gx::tp2::kv4_unpack_g16(u2.x, u2.y, sc, &smKV[ld_j][ld_d0]);
                        done4 = true;
                    }
                }
                if (!done4) {
                    const int8_t* vr = kv8_v(A, cell, kvh) + ld_d0;
                    const float sc = kv8_vs(A, cell, ld_sg, kvh);
                    const uint4 packed = *(const uint4*)vr;
                    const uint32_t w[4] = {packed.x, packed.y, packed.z, packed.w};
#pragma unroll
                    for (int wi = 0; wi < 4; ++wi) {
                        const uint32_t u = w[wi];
                        smKV[ld_j][ld_d0 + wi * 4 + 0] = (_Float16)(sc * (float)(int8_t)(u & 0xFFu));
                        smKV[ld_j][ld_d0 + wi * 4 + 1] = (_Float16)(sc * (float)(int8_t)((u >> 8) & 0xFFu));
                        smKV[ld_j][ld_d0 + wi * 4 + 2] = (_Float16)(sc * (float)(int8_t)((u >> 16) & 0xFFu));
                        smKV[ld_j][ld_d0 + wi * 4 + 3] = (_Float16)(sc * (float)(int8_t)((u >> 24) & 0xFFu));
                    }
                }
            } else {
                const __half* vr = A.vc + ((size_t)gx::tp2::kv_fp16_head(A, kvh) * kMaxPos + (size_t)cell) * kHeadDim + ld_d0;
#pragma unroll
                for (int k = 0; k < 16; ++k) smKV[ld_j][ld_d0 + k] = (_Float16)__half2float(vr[k]);
            }
        } else {
#pragma unroll
            for (int k = 0; k < 16; ++k) smKV[ld_j][ld_d0 + k] = (_Float16)0.0f;
        }
        __syncthreads();

        // ---- Step 5: Rescale accO by alpha[h], then P[16x16] @ V[16x256] via 2 WMMAs/warp
        v16f16_q ap;
#pragma unroll
        for (int j = 0; j < 16; ++j) ap[j] = smP[l16][j];

#pragma unroll
        for (int dt = 0; dt < 2; ++dt) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                accO[dt][i] *= sm_alpha[i * 2 + half];
            }
            const int col_d = wid * 32 + dt * 16 + l16;
            v16f16_q bv;
#pragma unroll
            for (int j = 0; j < 16; ++j) bv[j] = smKV[j][col_d];
            accO[dt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(ap, bv, accO[dt]);
        }
        __syncthreads();
    }

    // Store accO[dt][i] and (m, l) into part[((tk * kQH + h) * kSpl + si) * (2 + kHD)]
#pragma unroll
    for (int dt = 0; dt < 2; ++dt) {
        const int col_d = wid * 32 + dt * 16 + l16;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int h = i * 2 + half;
            if (h < kGqa) {
                float* pt = part + (((int64_t)tk * kQH + (h0 + h)) * kSpl + si) * (2 + kHD);
                pt[2 + col_d] = accO[dt][i];
            }
        }
    }
    if (tid < kGqa) {
        float* pt = part + (((int64_t)tk * kQH + (h0 + tid)) * kSpl + si) * (2 + kHD);
        pt[0] = sm_m[tid];
        pt[1] = sm_l[tid];
    }
}

// ============================================================================
// 2. Coalesced Multi-Token Indexer Score
//    Grid: dim3(ns, (nbmax + 31) / 32), Block: 128 threads (32 blocks x 4 heads)
// ============================================================================
__global__ void k_pfc_idx_score_fast(const __half* __restrict__ pool,
                                     const float* __restrict__ dead,
                                     const float* __restrict__ q,
                                     int nbmax, int pos0, int nt,
                                     float* __restrict__ score) {
    const int tk = (int)blockIdx.x;
    if (tk >= nt) return;
    const int n_kv = pos0 + tk + 1;
    const int nb = (n_kv + 3) >> 2;
    const int bend = nb < nbmax ? nb : nbmax;
    const int b0 = (int)blockIdx.y * 32;
    if (b0 >= bend) return;
    const int nblk = (bend - b0 < 32) ? (bend - b0) : 32;
    const int tid = (int)threadIdx.x;  // 0..127

    __shared__ float sq[4][128];
    __shared__ __half sk[32][128];
    __shared__ float sh_part[32][4];

    // Load this token's 4 indexer query heads (512 floats)
    const float* qa = q + (int64_t)tk * 512;
#pragma unroll
    for (int u = 0; u < 4; ++u) sq[u][tid] = qa[u * 128 + tid];

    // Coalesced uint4 load of up to 32 pooled blocks (256 B = 16 uint4s per block)
    const uint4* src = (const uint4*)(pool + (size_t)b0 * 128);
    const int nu4 = nblk * 16;
    for (int u = tid; u < nu4; u += 128) ((uint4*)sk[u >> 4])[u & 15] = src[u];
    __syncthreads();

    const int j = tid >> 2;  // 0..31 block within tile
    const int h = tid & 3;   // 0..3 head
    const int b = b0 + j;
    if (j < nblk) {
        const bool part = (b == nb - 1) && ((n_kv & 3) != 0);
        float d = 0.0f;
        if (part) {
            for (int i = 0; i < 128; ++i) d = fmaf(sq[h][i], dead[i], d);
        } else {
            for (int i = 0; i < 128; ++i) d = fmaf(sq[h][i], __half2float(sk[j][i]), d);
        }
        sh_part[j][h] = fmaxf(d, 0.0f);
    }
    __syncthreads();

    if (tid < nblk) {
        const int bb = b0 + tid;
        const bool part = (bb == nb - 1) && ((n_kv & 3) != 0);
        const float s = (sh_part[tid][0] + sh_part[tid][1]) + (sh_part[tid][2] + sh_part[tid][3]);
        score[(int64_t)tk * nbmax + bb] = part ? (s + 1e9f) : s;
    }
}

// ============================================================================
// 3. 4-Pass 8-Bit Radix Top-K Indexer Selector (replaces 32-pass k_pfc_idx_select)
//    Grid: ns blocks, Block: 256 threads
// ============================================================================
__global__ void k_pfc_idx_select_fast(const float* __restrict__ score, int nbmax, int width,
                                      int pos0, int nt, int* __restrict__ sel,
                                      int* __restrict__ nsel) {
    const int tk = (int)blockIdx.x;
    if (tk >= nt) return;
    const int tid = (int)threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    const int nw = 8;
    const int n_kv = pos0 + tk + 1;
    int* out = sel + (int64_t)tk * width;
    if (n_kv <= width) {
        if (tid == 0) nsel[tk] = 0;
        return;
    }
    const float* score_t = score + (int64_t)tk * nbmax;
    const int nb_raw = (n_kv + 3) >> 2;
    const int nb = nb_raw < nbmax ? nb_raw : nbmax;
    const int tailw = (n_kv & 3) ? (n_kv & 3) : 4;

    __shared__ unsigned sh_h[256];
    __shared__ unsigned sh_thr;
    __shared__ int sh_rem;

    unsigned thr = 0u;
    unsigned mask = 0u;
    int rem = width;

    // 4 passes of 8-bit radix histogram (descending bin 255 -> 0)
    for (int pass = 0; pass < 4; ++pass) {
        const int shift = 24 - pass * 8;
        sh_h[tid] = 0u;
        __syncthreads();
        for (int b = tid; b < nb; b += 256) {
            const unsigned k = idx_ordkey(score_t[b]);
            if ((k & mask) == thr) {
                const unsigned w = (unsigned)((b == nb - 1) ? tailw : 4);
                atomicAdd(&sh_h[(k >> shift) & 0xFFu], w);
            }
        }
        __syncthreads();
        if (tid == 0) {
            int acc = 0;
            unsigned chosen = 0u;
            for (int bin = 255; bin >= 0; --bin) {
                const int c = (int)sh_h[bin];
                if (acc + c >= rem) {
                    chosen = (unsigned)bin;
                    sh_rem = rem - acc;
                    break;
                }
                acc += c;
            }
            sh_thr = thr | (chosen << shift);
        }
        __syncthreads();
        thr = sh_thr;
        rem = sh_rem;
        mask |= (0xFFu << shift);
    }

    // Emit strictly-greater blocks, then ties up to `width`
    __shared__ int sw[8];
    __shared__ int soff[9];
    int base = 0;
    for (int start = 0; start < nb; start += 256) {
        const int b = start + tid;
        int w = 0;
        if (b < nb && idx_ordkey(score_t[b]) > thr) w = (b == nb - 1) ? tailw : 4;
        int inc = w;
#pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const int v = __shfl_up(inc, off, 32);
            if (lane >= off) inc += v;
        }
        if (lane == 31) sw[wid] = inc;
        __syncthreads();
        if (tid == 0) {
            int acc = 0;
            for (int i = 0; i < nw; ++i) { soff[i] = acc; acc += sw[i]; }
            soff[nw] = acc;
        }
        __syncthreads();
        const int at = base + soff[wid] + (inc - w);
        if (w) {
            for (int c = 0; c < w; ++c) {
                const int po = at + c;
                if (po >= 0 && po < width) out[po] = b * 4 + c;
            }
        }
        base += soff[nw];
        __syncthreads();
    }
    const int need = width - base;
    int used = 0;
    if (need > 0) {
        for (int start = 0; start < nb; start += 256) {
            const int b = start + tid;
            int w = 0;
            if (b < nb && idx_ordkey(score_t[b]) == thr) w = (b == nb - 1) ? tailw : 4;
            int inc = w;
#pragma unroll
            for (int off = 1; off < 32; off <<= 1) {
                const int v = __shfl_up(inc, off, 32);
                if (lane >= off) inc += v;
            }
            if (lane == 31) sw[wid] = inc;
            __syncthreads();
            if (tid == 0) {
                int acc = 0;
                for (int i = 0; i < nw; ++i) { soff[i] = acc; acc += sw[i]; }
                soff[nw] = acc;
            }
            __syncthreads();
            const int at = used + soff[wid] + (inc - w);
            if (w) {
                for (int c = 0; c < w; ++c) {
                    const int po = at + c;
                    if (po < need) out[base + po] = b * 4 + c;
                }
            }
            used += soff[nw];
            __syncthreads();
            if (used >= need) break;
        }
    }
    if (tid == 0) {
        const int tot = base + (used < need ? used : need);
        nsel[tk] = tot < width ? tot : width;
    }
}

// 45.7i: exact 2-pass float4 selector (certified 17/17 zero-diff vs k_pfc_idx_select_fast in
// tests/probe_idx_select_v2.hip: 1.2x at 4K, 2.1x at 34K, 3.8x at 128K, 9.2x at 1M).
static inline bool idx_sel_old() {
    static const bool v = pf_env_on("GX_PF_IDX_OLD_SEL");
    return v;
}

static void idx_select_v2(PfQsa& Q, const float* score, int nbmax, int pos, int ns,
                          int* sel, int* nsel, hipStream_t s) {
    if (gx::pf_idx::pf_idx_select_gvr_v03(score, nbmax, kIdxW, pos, ns, Q.sel2_ck, Q.sel2_cb, sel, nsel, s))
        return;
    const int nsplits = gx::pf_idx::pf_idx_sel2_splits(ns, nbmax);
    // nsplits == 1: the hist kernel overwrites its bins, so the memset would be dead work.
    if (nsplits > 1)
        GXH(hipMemsetAsync(Q.sel2_hist, 0, gx::pf_idx::pf_idx_sel2_hist_elems(ns) * 4, s));
    gx::pf_idx::k_pfc_idx_sel2_hist<<<dim3((unsigned)ns, (unsigned)nsplits), 256, 0, s>>>(
        score, nbmax, kIdxW, pos, ns, nsplits, Q.sel2_hist);
    gx::pf_idx::k_pfc_idx_sel2_bin<<<ns, 256, 0, s>>>(Q.sel2_hist, kIdxW, pos, ns, Q.sel2_meta);
    gx::pf_idx::k_pfc_idx_sel2_emit<<<ns, 256, 0, s>>>(score, Q.sel2_meta, nbmax, kIdxW, pos, ns,
                                                       Q.sel2_ck, Q.sel2_cb, sel, nsel);
}

// 45.7l: bind the calling thread to rank r's device before touching its stream/pointers.  A
// negative dev means the run never went through pf_run_init (probe paths), where the caller has
// already made its device current, so it is a no-op there.
static inline void pf_dev_use(PfRun& R, int r) {
    if (R.dev[r] >= 0) (void)hipSetDevice(R.dev[r]);
}

// 45.7l: the old whole-stage function, decomposed into four composable helpers so
// pf_chunk_one() can interleave the two cards (pre -> [idx | p2p | attn] per sub-block -> post)
// without duplicating a single kernel call.  pfc_qsa_pre/post are rank-wide; the sub-block
// helpers touch only [sb, sb+ns) and, when tok_n > 0, run the indexer on tokens
// [tok_off, tok_off + tok_n) writing Q.score rows [0, tok_n).
static bool pfc_qsa_pre(PfRun& R, int r, const Args& A, int nt, int pos0, hipStream_t s) {
    PFDBG("  card %d qsa pos %d\n", r, pos0);
    pf_dev_use(R, r);
    PfC& C = R.C[r];
    PfQsa& Q = R.Q[r];
    const LayerAddr& L = *g_pf_lay;
    if (!pfc_gemm32(R, r, L.k8, C.mixed, gx::tp2::kLocKvHeads * kHD, kE, nt, C.kv32, s)) return false;
    PFSTEP("qsa.k");
    if (!pfc_gemm32(R, r, L.v8, C.mixed, gx::tp2::kLocKvHeads * kHD, kE, nt, C.vv32, s)) return false;
    PFSTEP("qsa.v");
    if (!pfc_gemm32(R, r, L.qg8, C.mixed, kQW, kE, nt, C.qg32, s)) return false;
    PFSTEP("qsa.qg");
    const gx::vis::MropePos3D* d_pos3d =
        (R.mrope_active && R.mrope_n_pos3d > 0) ? R.d_pos3d[r] : nullptr;
    const int pos3d_base = R.mrope_active ? R.mrope_pos3d_base : 0;
    const int n_pos3d = R.mrope_active ? R.mrope_n_pos3d : 0;
    const int32_t prev_delta = R.mrope_active ? R.mrope_prev_delta : 0;
    const gx::vis::MropeOpenGrp prev_open =
        R.mrope_active ? R.mrope_prev_open : gx::vis::kInactiveOpenGrp;
    // indexer query (4 heads x 128) and key (128)
    if (!pfc_gemm32(R, r, L.idxq8, C.mixed, 512, kE, nt, C.oh32, s)) return false;
    PFSTEP("qsa.idxq");
    k_pfc_qrope32<128><<<dim3(nt, 4), 128, 0, s>>>(C.oh32, Q.ik, (const float*)L.idx_qn, 128, 512,
                                                   pos0, d_pos3d, pos3d_base, n_pos3d,
                                                   prev_delta, prev_open);
    if (!pfc_gemm32(R, r, L.idxk8, C.mixed, 128, kE, nt, C.oh32 + (int64_t)nt * 128, s))
        return false;
    PFSTEP("qsa.idxk");
    if ((gx_s503::s503_mask() & 1) != 0 && kHD == 256) {
        gx_s503::k_s503_qrope_gate32<256, gx::tp2::kNrot><<<dim3(nt, kQH), 256, 0, s>>>(
            C.qg32, Q.qf, (const float*)L.q_norm, 512, kQW, pos0, gx::tp2::kRmsEps, gx::tp2::kRopeBase,
            d_pos3d, pos3d_base, n_pos3d, prev_delta, prev_open);
        PFSTEP("qsa.rope");
    } else {
        k_pfc_qrope32<256><<<dim3(nt, kQH), 256, 0, s>>>(C.qg32, Q.qf, (const float*)L.q_norm, 512,
                                                         kQW, pos0, d_pos3d, pos3d_base, n_pos3d,
                                                         prev_delta, prev_open);
        PFSTEP("qsa.rope");
        k_pfc_qgate_copy32<<<gx::tp2::grd(nt * kQH * kHD, 256), 256, 0, s>>>(C.qg32, Q.qf, nt * kQH * kHD);
        PFSTEP("qsa.qgate");
    }
    if (A.kv_page_slot != nullptr && nt > 0) {
        const int pg0 = pos0 >> 3;
        const int pg1 = (pos0 + nt - 1) >> 3;
        const int fetch_pg0 = (pos0 > 0 && (pos0 & 7) != 0) ? 1 : 0;
        gxt3::k_kv_pager_prefill_prep<<<1, 256, 0, s>>>(A.kv_pager, pg0, pg1, A.k8, A.v8,
                                                        A.errflag, A.qsa_layer, fetch_pg0);
    }
    k_pfc_kv_append32<<<dim3(nt, gx::tp2::kLocKvHeads), 256, 0, s>>>(
        A, C.kv32, C.vv32, pos0, d_pos3d, pos3d_base, n_pos3d, prev_delta, prev_open);
    if (gx::tp2::dc_box::active_for_prefill(A, r)) {
        gx::tp2::dc_box::launch_update_range<gx::ActiveSpec>(A, r, A.qsa_layer, pos0, nt, s);
    }
    PFSTEP("qsa.kv");
    return true;
}

// 45.7l: indexer half of one sub-block.  k_pfc_idxk_append runs for ALL ns tokens on BOTH cards
// so idx_pool / idx_dead / idx_tail stay byte-identical; only the score+select kernels are split.
static bool pfc_qsa_sub_idx(PfRun& R, int r, const Args& A, int nt, int sb, int ns, int pos,
                            int tok_off, int tok_n, hipStream_t s) {
    pf_dev_use(R, r);
    PfC& C = R.C[r];
    PfQsa& Q = R.Q[r];
    const LayerAddr& L = *g_pf_lay;
    // The shipped tp2_idx_step() bails out when the indexer state is absent
    // (`if (!A.idx_on || !P.idx_pool) return;`), which leaves nsel == 0 and the dense path.
    const bool use_idx = A.idx_on != 0 && A.idx_pool != nullptr && A.idx_dead != nullptr &&
                         A.idx_tail != nullptr;
    if (!use_idx && gx::tp2::dc_box::active_for_prefill(A, r)) {
        if (ns <= 0) return true;
        if (tok_off < 0 || tok_n < 0 || tok_off + tok_n > ns) return false;
        if (tok_n > 0) {
            gx::tp2::dc_box::launch_select_prefill<gx::ActiveSpec>(
                A, r, A.qsa_layer, Q.qf + (int64_t)(sb + tok_off) * kQW,
                pos + tok_off, tok_n,
                C.isel + (int64_t)(sb + tok_off) * kIdxW,
                C.insel + (sb + tok_off), kIdxW, s);
        }
        return true;
    }
    if (!use_idx || ns <= 0) return true;
    // Bounds check BEFORE any launch (gcvm delta must stay 0): the owned token slice must sit
    // inside the sub-block and its score rows must fit the allocation.
    if (tok_off < 0 || tok_n < 0 || tok_off + tok_n > ns || tok_n > Q.score_rows) {
        std::printf("prefill: qsa DP bounds sb %d ns %d off %d n %d rows %d\n", sb, ns, tok_off,
                    tok_n, Q.score_rows);
        return false;
    }
    const int nbmax = A.idx_blocks > 0 ? A.idx_blocks : 1;
    const gx::vis::MropePos3D* d_pos3d =
        (R.mrope_active && R.mrope_n_pos3d > 0) ? R.d_pos3d[r] : nullptr;
    const int pos3d_base = R.mrope_active ? R.mrope_pos3d_base : 0;
    const int n_pos3d = R.mrope_active ? R.mrope_n_pos3d : 0;
    const int32_t prev_delta = R.mrope_active ? R.mrope_prev_delta : 0;
    const gx::vis::MropeOpenGrp prev_open =
        R.mrope_active ? R.mrope_prev_open : gx::vis::kInactiveOpenGrp;
    PFSTEP("qsa.loop");
    if ((gx_w6d4::w6d4_mask() & 1) != 0) {
        gx_w6d4::launch_w6d4_idxk_append<gx::tp2::kNrot>(
            C.oh32 + (int64_t)nt * 128 + (int64_t)sb * 128,
            (const float*)L.idx_kn, A.idx_pool, A.idx_dead,
            A.idx_tail, pos, ns, gx::tp2::kRmsEps, gx::tp2::kRopeBase, s,
            d_pos3d, pos3d_base, n_pos3d, prev_delta, prev_open);
    } else {
        k_pfc_idxk_append<<<1, 128, 0, s>>>(C.oh32 + (int64_t)nt * 128 + (int64_t)sb * 128,
                                            (const float*)L.idx_kn, A.idx_pool, A.idx_dead,
                                            A.idx_tail, pos, ns,
                                            d_pos3d, pos3d_base, n_pos3d, prev_delta, prev_open);
    }
    PFSTEP("qsa.idkapp");
    if (pos == 0 && sb == 0 && ::gx::v055_qsa::dpf_env_mode() > 0) {
        ::gx::v055_qsa::dpf_reset_on_rewind(R.dev[r] >= 0 ? R.dev[r] : 0, s, true);
    }
    if (tok_n > 0) {
        const int bend_max = std::min(nbmax, (pos + tok_off + tok_n + 3) >> 2);
        if (!idx_sel_old() &&
            ::gx::v055_qsa::launch_prefill_prefilter_v055(
                A.idx_pool, A.idx_dead, Q.ik + (int64_t)(sb + tok_off) * 512,
                pos + tok_off, tok_n, nbmax, kIdxW, Q.score,
                C.isel + (int64_t)(sb + tok_off) * kIdxW, C.insel + (sb + tok_off), s)) {
            PFSTEP("qsa.sel");
            return true;
        }
        static const bool use_idx_v2 = []() {
            const char* e = std::getenv("GX_PF_IDX_V2");
            return !(e && e[0] == '0');
        }();
        if (pf_env_on("GX_PF_IDX_SCALAR")) {
            k_pfc_idx_score_fast<<<dim3(tok_n, (std::max(1, bend_max) + 31) / 32), 128, 0, s>>>(
                A.idx_pool, A.idx_dead, Q.ik + (int64_t)(sb + tok_off) * 512, nbmax,
                pos + tok_off, tok_n, Q.score);
        } else if (use_idx_v2 && Q.ik16 != nullptr && bend_max >= 16384 && tok_n >= 64) {
            // Stage 6 Wave 6.4: 0-ULP 64x128 WMMA scorer v2c (0 spills, 1.38x @512K, 1.44x @950K)
            const int nt_str = (tok_n + 15) & ~15;
            if (nt_str <= Q.ik16_stride) {
                gx::pf_idx::k_pfc_idx_q_to_f16<<<dim3((unsigned)nt_str, 4u), 128, 0, s>>>(
                    Q.ik + (int64_t)(sb + tok_off) * 512, Q.ik16, tok_n, nt_str);
                gx::pf_idx::k_pfc_idx_score_wmma_v2_64x128<<<
                    dim3((unsigned)((tok_n + 63) / 64), (unsigned)((bend_max + 127) / 128)),
                    256, 0, s>>>(
                    A.idx_pool, A.idx_dead, Q.ik + (int64_t)(sb + tok_off) * 512, Q.ik16,
                    nt_str, nbmax, pos + tok_off, tok_n, Q.score);
            } else {
                gx::pf_idx::k_pfc_idx_score_wmma<<<dim3((unsigned)((tok_n + 15) / 16),
                                                       (unsigned)((std::max(1, bend_max) + 63) / 64)),
                                                  128, 0, s>>>(
                    A.idx_pool, A.idx_dead, Q.ik + (int64_t)(sb + tok_off) * 512, nbmax,
                    pos + tok_off, tok_n, Q.score);
            }
        } else {   // 44.48: 16-token x 64-block WMMA tiles (tight bend_max Y grid)
            gx::pf_idx::k_pfc_idx_score_wmma<<<dim3((unsigned)((tok_n + 15) / 16),
                                                   (unsigned)((std::max(1, bend_max) + 63) / 64)),
                                              128, 0, s>>>(
                A.idx_pool, A.idx_dead, Q.ik + (int64_t)(sb + tok_off) * 512, nbmax,
                pos + tok_off, tok_n, Q.score);
        }
        PFSTEP("qsa.score");
        if (idx_sel_old())
            k_pfc_idx_select_fast<<<tok_n, 256, 0, s>>>(Q.score, nbmax, kIdxW, pos + tok_off,
                                                       tok_n,
                                                       C.isel + (int64_t)(sb + tok_off) * kIdxW,
                                                       C.insel + (sb + tok_off));
        else
            idx_select_v2(Q, Q.score, nbmax, pos + tok_off, tok_n,
                          C.isel + (int64_t)(sb + tok_off) * kIdxW, C.insel + (sb + tok_off), s);
        PFSTEP("qsa.sel");
    }
    return true;
}

// §52.1 + v0.3.0 P1: Coherent pinned int buffer (legacy 2-slot + lazy 32-slot ring for
// zero-hipStreamSynchronize spilled-prefill early plan_nb handoff).
struct PfPagerNbPin {
    static constexpr int kRingSlots = 32;
    int* h = nullptr;
    int* d[2] = {nullptr, nullptr};
    int devs[2] = {-1, -1};
    int* h_ring = nullptr;
    int* d_ring[2] = {nullptr, nullptr};
    int ring_devs[2] = {-1, -1};
    uint32_t ring_seq = 0u;

    bool ensure(int r, int dev) {
        if (!h) {
            constexpr unsigned flg =
                hipHostMallocPortable | hipHostMallocMapped | hipHostMallocCoherent;
            if (hipHostMalloc((void**)&h, 32 * sizeof(int), flg) != hipSuccess || !h) return false;
            for (int i = 0; i < 32; ++i) h[i] = 0;
        }
        if (d[r] == nullptr || devs[r] != dev) {
            GXH(hipSetDevice(dev));
            void* dp = nullptr;
            if (hipHostGetDevicePointer(&dp, h + r * 16, 0) != hipSuccess || !dp) return false;
            d[r] = (int*)dp;
            devs[r] = dev;
        }
        return true;
    }

    bool ensure_ring(int r, int dev) {
        if (!h_ring) {
            constexpr unsigned flg =
                hipHostMallocPortable | hipHostMallocMapped | hipHostMallocCoherent;
            constexpr size_t nints = (size_t)2u * (size_t)kRingSlots * 16u;
            if (hipHostMalloc((void**)&h_ring, nints * sizeof(int), flg) != hipSuccess || !h_ring)
                return false;
            std::memset(h_ring, 0, nints * sizeof(int));
        }
        if (d_ring[r] == nullptr || ring_devs[r] != dev) {
            GXH(hipSetDevice(dev));
            void* dp = nullptr;
            if (hipHostGetDevicePointer(&dp, h_ring + (size_t)r * (size_t)kRingSlots * 16u, 0) !=
                    hipSuccess ||
                !dp)
                return false;
            d_ring[r] = (int*)dp;
            ring_devs[r] = dev;
        }
        return true;
    }

    inline int* slot_h(int r, uint32_t seq) const noexcept {
        return h_ring + ((size_t)r * (size_t)kRingSlots + (size_t)(seq & (uint32_t)(kRingSlots - 1))) * 16u;
    }
    inline int* slot_d(int r, uint32_t seq) const noexcept {
        return d_ring[r] + (size_t)(seq & (uint32_t)(kRingSlots - 1)) * 16u;
    }
};
static PfPagerNbPin& pf_pager_nb_pin() {
    static PfPagerNbPin p;
    return p;
}

static inline bool pf_kv_pager_unspilled(const Args& A, int r, int end_pos) {
    if (A.kv_page_slot == nullptr) return true;
    if (pf_env_on("GX_KV_PAGER_NO_FAST")) return false;
    return end_pos <= (A.kv_pager.vram_pages * 8) && kv_pager_can_identity(r);
}

// Core batched QSA attention execution over [sb .. sb + ns) (all needed KV pages already resident).
static bool pfc_qsa_sub_attn_exec(PfRun& R, int r, const Args& A_in, int sb, int ns, int pos,
                                  hipStream_t s, __half* xh_out = nullptr,
                                  bool* used_nosplit = nullptr, bool force_nosplit = false) {
    pf_dev_use(R, r);
    PfC& C = R.C[r];
    PfQsa& Q = R.Q[r];
    if (used_nosplit) *used_nosplit = false;
    if (ns <= 0) return true;
    const bool use_idx = (A_in.idx_on != 0 && A_in.idx_pool != nullptr && A_in.idx_dead != nullptr &&
                          A_in.idx_tail != nullptr) ||
                         gx::tp2::dc_box::active_for_prefill(A_in, r);
    // §52.1 Fix 1: while unspilled & 1:1 identity-mapped, drop kv_page_slot indirection in attention.
    Args A = A_in;
    if (A.kv_page_slot != nullptr && pf_kv_pager_unspilled(A_in, r, pos + ns)) {
        A.kv_page_slot = nullptr;
    }
    if constexpr (gx::ActiveSpec::kGqaRatio == 8) {
        if (!pf_env_on("GX_PF_QSA_OLD") && !pf_lo_on() && Q.pair_uid != nullptr &&
            (Q.pair_cap <= 0 || ns <= Q.pair_cap)) {
            if constexpr (kIs35B) {
                if ((gx_s503::s503_mask() & 2) != 0) {
                    const int qm = gx_s503::s503_qsa_mode();
                    const bool use_quad = (qm == 2) || (qm == 0 && A.kv_i8 == 0);
                    if (use_quad) {
                        const int nquads = (ns + 3) / 4;
                        if (use_idx) {
                            gx_s503::k_s503_pa_union4<kIdxW><<<nquads, 256, 0, s>>>(
                                C.isel + (int64_t)sb * kIdxW, C.insel + sb, pos, ns,
                                Q.pair_uid, Q.pair_ufl, Q.pair_un);
                        }
                        gx_s503::k_s503_qsa_quad_wmma<gx::ActiveSpec::kGqaRatio, kHD, kQW, kOW, kIdxW, kMaxPos, Args>
                            <<<dim3(nquads, gx::tp2::kLocKvHeads), 256, 0, s>>>(
                                A, Q.qf + (int64_t)sb * kQW,
                                use_idx ? Q.pair_uid : nullptr,
                                use_idx ? Q.pair_ufl : nullptr,
                                use_idx ? Q.pair_un  : nullptr,
                                use_idx ? (C.isel + (int64_t)sb * kIdxW) : nullptr,
                                use_idx ? (C.insel + sb) : nullptr,
                                pos, ns,
                                R.ao[r] + (int64_t)sb * kOW,
                                xh_out ? (xh_out + (int64_t)sb * kOW) : nullptr);
                        if (used_nosplit) *used_nosplit = true;
                        PFSTEP("qsa.s503_quad");
                        return true;
                    } else {
                        const int npairs = (ns + 1) / 2;
                        if (use_idx) {
                            gx_w7a::k_w7a_pa_union<kIdxW><<<npairs, 256, 0, s>>>(
                                C.isel + (int64_t)sb * kIdxW, C.insel + sb, pos, ns,
                                Q.pair_uid, Q.pair_ufl, Q.pair_un);
                        }
                        if (A.kv_i8 == 2) {
                            gx_s503::k_s503_qsa_pair_wmma<2, gx::ActiveSpec::kGqaRatio, kHD, kQW, kOW, kIdxW, kMaxPos, Args>
                                <<<dim3(npairs, gx::tp2::kLocKvHeads), 256, 0, s>>>(
                                    A, Q.qf + (int64_t)sb * kQW,
                                    use_idx ? Q.pair_uid : nullptr,
                                    use_idx ? Q.pair_ufl : nullptr,
                                    use_idx ? Q.pair_un  : nullptr,
                                    pos, ns,
                                    R.ao[r] + (int64_t)sb * kOW,
                                    xh_out ? (xh_out + (int64_t)sb * kOW) : nullptr);
                        } else if (A.kv_i8 == 1) {
                            gx_s503::k_s503_qsa_pair_wmma<1, gx::ActiveSpec::kGqaRatio, kHD, kQW, kOW, kIdxW, kMaxPos, Args>
                                <<<dim3(npairs, gx::tp2::kLocKvHeads), 256, 0, s>>>(
                                    A, Q.qf + (int64_t)sb * kQW,
                                    use_idx ? Q.pair_uid : nullptr,
                                    use_idx ? Q.pair_ufl : nullptr,
                                    use_idx ? Q.pair_un  : nullptr,
                                    pos, ns,
                                    R.ao[r] + (int64_t)sb * kOW,
                                    xh_out ? (xh_out + (int64_t)sb * kOW) : nullptr);
                        } else {
                            gx_s503::k_s503_qsa_pair_wmma<0, gx::ActiveSpec::kGqaRatio, kHD, kQW, kOW, kIdxW, kMaxPos, Args>
                                <<<dim3(npairs, gx::tp2::kLocKvHeads), 256, 0, s>>>(
                                    A, Q.qf + (int64_t)sb * kQW,
                                    use_idx ? Q.pair_uid : nullptr,
                                    use_idx ? Q.pair_ufl : nullptr,
                                    use_idx ? Q.pair_un  : nullptr,
                                    pos, ns,
                                    R.ao[r] + (int64_t)sb * kOW,
                                    xh_out ? (xh_out + (int64_t)sb * kOW) : nullptr);
                        }
                        if (used_nosplit) *used_nosplit = true;
                        PFSTEP("qsa.s503_pair");
                        return true;
                    }
                }
            }
            if ((w7a_pf_mask() & 2) != 0) {
                const int npairs = (ns + 1) / 2;
                if (use_idx) {
                    gx_w7a::k_w7a_pa_union<kIdxW><<<npairs, 256, 0, s>>>(
                        C.isel + (int64_t)sb * kIdxW, C.insel + sb, pos, ns,
                        Q.pair_uid, Q.pair_ufl, Q.pair_un);
                }
                gx_w7a::k_w7a_attn_pair_nosplit<gx::ActiveSpec::kGqaRatio, kHD, kQW, kOW, kIdxW, kMaxPos, Args>
                    <<<dim3(npairs, gx::tp2::kLocKvHeads), 256, 0, s>>>(
                        A, Q.qf + (int64_t)sb * kQW,
                        use_idx ? Q.pair_uid : nullptr,
                        use_idx ? Q.pair_ufl : nullptr,
                        use_idx ? Q.pair_un  : nullptr,
                        pos, ns,
                        R.ao[r] + (int64_t)sb * kOW,
                        xh_out ? (xh_out + (int64_t)sb * kOW) : nullptr);
                if (used_nosplit) *used_nosplit = true;
                PFSTEP("qsa.pair");
                return true;
            }
        }
    } else if constexpr (gx::ActiveSpec::kGqaRatio == 12) {
        if (A.kv_i8 == 1 && !pf_env_on("GX_PF_QSA_OLD") && !pf_lo_on() &&
            Q.pair_uid != nullptr && ((gx_s503::s503_mask() & 2) != 0) &&
            (Q.pair_cap <= 0 || ns <= Q.pair_cap)) {
            const int npairs = (ns + 1) / 2;
            if (use_idx) {
                gx_w7a::k_w7a_pa_union<kIdxW><<<npairs, 256, 0, s>>>(
                    C.isel + (int64_t)sb * kIdxW, C.insel + sb, pos, ns,
                    Q.pair_uid, Q.pair_ufl, Q.pair_un);
            }
            gx_s503::k_s503_qsa_pair_wmma_gqa12<kHD, kQW, kOW, kIdxW, kMaxPos, Args>
                <<<dim3(npairs, gx::tp2::kLocKvHeads), 256, 0, s>>>(
                    A, Q.qf + (int64_t)sb * kQW,
                    use_idx ? Q.pair_uid : nullptr,
                    use_idx ? Q.pair_ufl : nullptr,
                    use_idx ? Q.pair_un  : nullptr,
                    pos, ns,
                    R.ao[r] + (int64_t)sb * kOW,
                    xh_out ? (xh_out + (int64_t)sb * kOW) : nullptr);
            if (used_nosplit) *used_nosplit = true;
            PFSTEP("qsa.s503_pair12");
            return true;
        }
    }
    if constexpr (kHD == 256 && (kQH / gx::tp2::kLocKvHeads) <= 16 && (kQH % gx::tp2::kLocKvHeads) == 0) {
        if (!pf_env_on("GX_PF_QSA_OLD") && ((gx_w6d4::w6d4_mask() & 4) != 0) &&
            (ns >= 64 || force_nosplit)) {
            gx_w6d4::k_w6d4_attn_gqa12_nosplit<kQH, kHD, kQW, kOW, kIdxW, kMaxPos, Args, gx::tp2::kLocKvHeads><<<dim3(ns, gx::tp2::kLocKvHeads), 256, 0, s>>>(
                A, Q.qf + (int64_t)sb * kQW, use_idx ? C.isel + (int64_t)sb * kIdxW : nullptr,
                use_idx ? C.insel + sb : nullptr, pos, ns,
                R.ao[r] + (int64_t)sb * kOW, xh_out ? (xh_out + (int64_t)sb * kOW) : nullptr);
            if (used_nosplit) *used_nosplit = true;
            PFSTEP("qsa.nosplit");
            return true;
        }
    }
    if (pf_env_on("GX_PF_QSA_OLD"))
        k_pfc_attn_split<<<dim3(ns, kQH, kSpl), 256, (size_t)gx::tp2::kQsaTile * 4, s>>>(
            A, Q.qf + (int64_t)sb * kQW, use_idx ? C.isel + (int64_t)sb * kIdxW : nullptr,
            use_idx ? C.insel + sb : nullptr, pos, ns, Q.part);
    else
        k_pfc_attn_gqa12_wmma<<<dim3(ns, kSpl, gx::tp2::kLocKvHeads), 256, 0, s>>>(
            A, Q.qf + (int64_t)sb * kQW, use_idx ? C.isel + (int64_t)sb * kIdxW : nullptr,
            use_idx ? C.insel + sb : nullptr, pos, ns, Q.part);
    PFSTEP("qsa.split");
    k_pfc_attn_merge<<<dim3(ns, kQH), 256, 0, s>>>(Q.part, Q.qf + (int64_t)sb * kQW, ns,
                                                   R.ao[r] + (int64_t)sb * kOW);
    return true;
}

// §52.1 Fix 2 (L8): Parallel single-rank or dual-rank adaptive chunk-batched spilled prefill paging.
// Both ranks execute k_kv_pager_pf_batch_fetch simultaneously (parallel CardPager I/O threads),
// synchronize together, take min(nb), align even for pair-WMMA parity, and run batched QSA in parallel.
static bool pfc_qsa_sub_attn_paged_ranks(PfRun& R, int r0, int nr, const Args A[2],
                                         const hipStream_t st[2], int sb, int ns, int pos,
                                         int chunk_pos0, int chunk_nt,
                                         __half* const xh_out[2], bool used_nosplit[2]) {
    for (int i = 0; i < nr; ++i) {
        const int r = r0 + i;
        used_nosplit[i] = true;
        kv_pager_mark_identity_broken(r);
        if (!pf_pager_nb_pin().ensure(r, R.dev[r])) return false;
    }
    const int cpg0 = (chunk_pos0 >= 0) ? (chunk_pos0 >> 3) : (pos >> 3);
    const int cpg1 = (chunk_pos0 >= 0 && chunk_nt > 0) ? ((chunk_pos0 + chunk_nt - 1) >> 3)
                                                       : ((pos + ns - 1) >> 3);
    const bool tok1_mode = pf_env_on("GX_KV_PAGER_PF_TOK");
    const int max_b_cap = tok1_mode ? 1 : 256;
    PfPagerNbPin& nbp = pf_pager_nb_pin();

    int min_vp = A[r0].kv_pager.vram_pages;
    for (int i = 1; i < nr; ++i) {
        const int vp = A[r0 + i].kv_pager.vram_pages;
        if (vp < min_vp) min_vp = vp;
    }
    const int chunk_pgs = (cpg1 >= cpg0) ? (cpg1 - cpg0 + 1) : 0;
    const int b_safe = gxt3_v03::compute_pf_b_safe(max_b_cap, min_vp, chunk_pgs, gxt3::kMaxMissPages);
    const bool use_p1_nosync =
        gxt3_v03::p1_prefill_nosync_enabled() && !tok1_mode && b_safe >= 2;

    if (use_p1_nosync) {
        for (int i = 0; i < nr; ++i) {
            const int r = r0 + i;
            if (!nbp.ensure_ring(r, R.dev[r])) return false;
        }
        const bool strict_bsafe = gxt3_v03::p1_pf_strict_bsafe_enabled();
        const int64_t timeout_us =
            std::max<int64_t>(10000000LL, (int64_t)A[r0].kv_pager.timeout_us);

        int ti = 0;
        while (ti < ns) {
            const int rem = ns - ti;
            if (rem <= b_safe || strict_bsafe) {
                // Guaranteed-safe deterministic sub-batch: 0 hipStreamSynchronize, 0 host polls!
                int nb = (rem < b_safe) ? rem : b_safe;
                nb = gxt3_v03::align_even_interior_split(nb, ti, ns);
                for (int i = 0; i < nr; ++i) {
                    const int r = r0 + i;
                    pf_dev_use(R, r);
                    const bool use_dc = gx::tp2::dc_box::active_for_prefill(A[r], r);
                    const bool use_idx = (A[r].idx_on != 0 && A[r].idx_pool != nullptr &&
                                          A[r].idx_dead != nullptr && A[r].idx_tail != nullptr) ||
                                         use_dc;
                    gxt3::k_kv_pager_pf_batch_plan<<<1, 256, 0, st[r]>>>(
                        A[r].kv_pager, pos + ti, nb, nb, cpg0, cpg1,
                        use_idx ? (R.C[r].isel + (int64_t)(sb + ti) * kIdxW) : nullptr,
                        use_idx ? (R.C[r].insel + (sb + ti)) : nullptr, kIdxW,
                        A[r].errflag, A[r].qsa_layer, nullptr, use_dc ? 1 : 0);
                    gxt3::k_kv_pager_pf_evict_copy<<<64, 256, 0, st[r]>>>(
                        A[r].kv_pager, A[r].k8, A[r].v8, A[r].qsa_layer);
                    gxt3::k_kv_pager_pf_ring_wait<<<1, 256, 0, st[r]>>>(
                        A[r].kv_pager, A[r].errflag, A[r].qsa_layer, nullptr);
                    gxt3::k_kv_pager_pf_install_vram<<<64, 256, 0, st[r]>>>(
                        A[r].kv_pager, A[r].k8, A[r].v8, A[r].qsa_layer);
                    bool b_ns = false;
                    if (!pfc_qsa_sub_attn_exec(R, r, A[r], sb + ti, nb, pos + ti, st[r],
                                               xh_out ? xh_out[i] : nullptr, &b_ns, true))
                        return false;
                    if (!b_ns) used_nosplit[i] = false;
                }
                if (kv_pager_has_io_error()) {
                    for (int i = 0; i < nr; ++i) used_nosplit[i] = false;
                    break;
                }
                ti += nb;
            } else {
                // Zero-hipStreamSynchronize early plan_nb handoff: queue pager stages asynchronously
                // and read only `k_kv_pager_pf_batch_plan`'s coherent ring output (~20 us, BEFORE
                // ring_wait HipFile P2P DMA completes) so pair-WMMA retains full 128..256 occupancy!
                const int max_b = (rem < max_b_cap) ? rem : max_b_cap;
                const uint32_t seq = nbp.ring_seq++;
                for (int i = 0; i < nr; ++i) {
                    const int r = r0 + i;
                    pf_dev_use(R, r);
                    __atomic_store_n(nbp.slot_h(r, seq), 0, __ATOMIC_RELEASE);
                    const bool use_dc = gx::tp2::dc_box::active_for_prefill(A[r], r);
                    const bool use_idx = (A[r].idx_on != 0 && A[r].idx_pool != nullptr &&
                                          A[r].idx_dead != nullptr && A[r].idx_tail != nullptr) ||
                                         use_dc;
                    gxt3::k_kv_pager_pf_batch_plan<<<1, 256, 0, st[r]>>>(
                        A[r].kv_pager, pos + ti, rem, max_b, cpg0, cpg1,
                        use_idx ? (R.C[r].isel + (int64_t)(sb + ti) * kIdxW) : nullptr,
                        use_idx ? (R.C[r].insel + (sb + ti)) : nullptr, kIdxW,
                        A[r].errflag, A[r].qsa_layer, nbp.slot_d(r, seq), use_dc ? 1 : 0);
                    gxt3::k_kv_pager_pf_evict_copy<<<64, 256, 0, st[r]>>>(
                        A[r].kv_pager, A[r].k8, A[r].v8, A[r].qsa_layer);
                    gxt3::k_kv_pager_pf_ring_wait<<<1, 256, 0, st[r]>>>(
                        A[r].kv_pager, A[r].errflag, A[r].qsa_layer, nullptr);
                    gxt3::k_kv_pager_pf_install_vram<<<64, 256, 0, st[r]>>>(
                        A[r].kv_pager, A[r].k8, A[r].v8, A[r].qsa_layer);
                    (void)hipStreamQuery(st[r]);
                }
                int nb = rem;
                bool bad = false;
                const auto t0 = std::chrono::steady_clock::now();
                for (int i = 0; i < nr; ++i) {
                    const int r = r0 + i;
                    const int* sh = nbp.slot_h(r, seq);
                    uint64_t spins = 0;
                    int got = 0;
                    while ((got = __atomic_load_n(sh, __ATOMIC_ACQUIRE)) == 0) {
                        if ((++spins & 63u) == 0u) {
                            if (kv_pager_has_io_error()) { bad = true; break; }
                            const int64_t el_us =
                                std::chrono::duration_cast<std::chrono::microseconds>(
                                    std::chrono::steady_clock::now() - t0).count();
                            if (el_us > timeout_us) { bad = true; break; }
                        }
                        if (spins < 40000u) {
#if defined(__x86_64__)
                            __builtin_ia32_pause();
#endif
                        } else {
                            std::this_thread::sleep_for(std::chrono::microseconds(50));
                        }
                    }
                    if (got <= 0) bad = true;
                    else if (got < nb) nb = got;
                }
                if (bad || kv_pager_has_io_error()) {
                    for (int i = 0; i < nr; ++i) used_nosplit[i] = false;
                    break;
                }
                nb = gxt3_v03::align_even_interior_split(nb, ti, ns);
                for (int i = 0; i < nr; ++i) {
                    const int r = r0 + i;
                    bool b_ns = false;
                    if (!pfc_qsa_sub_attn_exec(R, r, A[r], sb + ti, nb, pos + ti, st[r],
                                               xh_out ? xh_out[i] : nullptr, &b_ns, true))
                        return false;
                    if (!b_ns) used_nosplit[i] = false;
                }
                ti += nb;
            }
        }
        pf_dev_use(R, r0);
        hipStream_t s = st[r0];
        PFSTEP("qsa.paged");
        return true;
    }

    int ti = 0;
    while (ti < ns) {
        const int rem = ns - ti;
        const int max_b = (rem < max_b_cap) ? rem : max_b_cap;
        for (int i = 0; i < nr; ++i) {
            const int r = r0 + i;
            pf_dev_use(R, r);
            nbp.h[r * 16] = 0;
            const bool use_dc = gx::tp2::dc_box::active_for_prefill(A[r], r);
            const bool use_idx = (A[r].idx_on != 0 && A[r].idx_pool != nullptr &&
                                  A[r].idx_dead != nullptr && A[r].idx_tail != nullptr) ||
                                 use_dc;
            gxt3::k_kv_pager_pf_batch_plan<<<1, 256, 0, st[r]>>>(
                A[r].kv_pager, pos + ti, rem, max_b, cpg0, cpg1,
                use_idx ? (R.C[r].isel + (int64_t)(sb + ti) * kIdxW) : nullptr,
                use_idx ? (R.C[r].insel + (sb + ti)) : nullptr, kIdxW,
                A[r].errflag, A[r].qsa_layer, nbp.d[r], use_dc ? 1 : 0);
            gxt3::k_kv_pager_pf_evict_copy<<<64, 256, 0, st[r]>>>(
                A[r].kv_pager, A[r].k8, A[r].v8, A[r].qsa_layer);
            gxt3::k_kv_pager_pf_ring_wait<<<1, 256, 0, st[r]>>>(
                A[r].kv_pager, A[r].errflag, A[r].qsa_layer, nbp.d[r]);
            gxt3::k_kv_pager_pf_install_vram<<<64, 256, 0, st[r]>>>(
                A[r].kv_pager, A[r].k8, A[r].v8, A[r].qsa_layer);
        }
        int nb = rem;
        bool bad = false;
        for (int i = 0; i < nr; ++i) {
            const int r = r0 + i;
            pf_dev_use(R, r);
            GXH(hipStreamSynchronize(st[r]));
            const int got = nbp.h[r * 16];
            if (got <= 0) bad = true;
            else if (got < nb) nb = got;
        }
        if (bad || kv_pager_has_io_error()) {
            // Leave errflag=1 / io_error intact so pf_chunk_run_at exits with rc=5 cleanly.
            for (int i = 0; i < nr; ++i) used_nosplit[i] = false;
            break;
        }
        // Keep interior sub-batch splits even so pair-WMMA (2k, 2k+1) pairing matches NVMe-OFF!
        if (nb > 1 && (nb & 1) == 1 && (ti + nb) < ns) --nb;
        for (int i = 0; i < nr; ++i) {
            const int r = r0 + i;
            bool b_ns = false;
            if (!pfc_qsa_sub_attn_exec(R, r, A[r], sb + ti, nb, pos + ti, st[r],
                                       xh_out ? xh_out[i] : nullptr, &b_ns, true))
                return false;
            if (!b_ns) used_nosplit[i] = false;
        }
        ti += nb;
    }
    pf_dev_use(R, r0);
    hipStream_t s = st[r0];
    PFSTEP("qsa.paged");
    return true;
}

// 45.7l + 6D.4 + §52.1: attention half of one sub-block (optional single-pass no-split WMMA + fused xh).
static bool pfc_qsa_sub_attn(PfRun& R, int r, const Args& A, int sb, int ns, int pos,
                             hipStream_t s, __half* xh_out = nullptr, bool* used_nosplit = nullptr,
                             int chunk_pos0 = -1, int chunk_nt = 0) {
    if (used_nosplit) *used_nosplit = false;
    if (ns <= 0) return true;
    if (A.kv_page_slot != nullptr &&
        ((pos + ns) > (A.kv_pager.vram_pages * 8) || kv_pager_has_spilled(r))) {
        Args Aa[2]{};
        hipStream_t st[2]{};
        Aa[r] = A;
        st[r] = s;
        __half* xh[2] = {xh_out, nullptr};
        bool ns_out[2] = {false, false};
        const bool ok = pfc_qsa_sub_attn_paged_ranks(R, r, 1, Aa, st, sb, ns, pos, chunk_pos0,
                                                     chunk_nt, xh, ns_out);
        if (used_nosplit) *used_nosplit = ns_out[0];
        return ok;
    }
    return pfc_qsa_sub_attn_exec(R, r, A, sb, ns, pos, s, xh_out, used_nosplit, false);
}

// 45.7l: output projection (rank-wide).
static bool pfc_qsa_post(PfRun& R, int r, const Args& A, int nt, hipStream_t s) {
    pf_dev_use(R, r);
    PfC& C = R.C[r];
    const LayerAddr& L = *g_pf_lay;
    (void)A;
    if (!pfc_gemm32(R, r, L.aout8, R.ao[r], kE, kOW, nt, C.bo, s)) return false;
    PFDONE("qsa");
    return true;
}

// 45.7l: whole-stage path (unchanged arithmetic; kSub_eff = sub_cap so a 1M-context run with
// GX_PF_IDX_NO_DP=1 can never exceed Q.score_rows).
static bool pfc_qsa_stage(PfRun& R, int r, const Args& A, int nt, int pos0, hipStream_t s) {
    const int sub = R.Q[r].sub_cap > 0 ? R.Q[r].sub_cap : kSub;
    if (!pfc_qsa_pre(R, r, A, nt, pos0, s)) return false;
    const bool w6d_f16 = ((gx_w6d::w6d_mask() & 2) != 0) && !pf_lo_on() && !pf_f32_on();
    const bool pair_qsa = (gx::ActiveSpec::kGqaRatio == 8) && !pf_env_on("GX_PF_QSA_OLD") &&
                          !pf_lo_on() && ((w7a_pf_mask() & 2) != 0) && (R.Q[r].pair_uid != nullptr);
    bool xh_all = w6d_f16 && (((gx_w6d4::w6d4_mask() & 4) != 0) || pair_qsa);
    for (int sb = 0; sb < nt; sb += sub) {
        const int ns = (nt - sb) < sub ? (nt - sb) : sub;
        const int pos = pos0 + sb;
        if (!pfc_qsa_sub_idx(R, r, A, nt, sb, ns, pos, 0, ns, s)) return false;
        bool ns_used = false;
        if (!pfc_qsa_sub_attn(R, r, A, sb, ns, pos, s, xh_all ? R.C[r].xh : nullptr, &ns_used,
                              pos0, nt))
            return false;
        if (!ns_used) xh_all = false;
    }
    if (xh_all) {
        R.C[r].xh_src = R.ao[r];
        R.C[r].xh_ptr = nullptr;
        R.C[r].xh_n = (int64_t)nt * kOW;
    }
    return pfc_qsa_post(R, r, A, nt, s);
}

// §52.1 Fix 2: Dual-GPU parallel QSA stage for Layer-Major spilled prefill (prevents Card 0/1
// serialization across adaptive batched pager syncs while keeping unspilled/TP=1 identical).
static bool pfc_qsa_stage_both(Engine& E, PfRun& R, const Args Aa[2], int L, int nt, int pos0) {
    constexpr int nr = gx::ActiveSpec::kTP;
    const int sub = R.Q[0].sub_cap > 0 ? R.Q[0].sub_cap : kSub;
    for (int r = 0; r < nr; ++r) {
        GXH(hipSetDevice(E.c[r].dev));
        g_pf_lay = &E.c[r].lay_h[(size_t)L];
        if (!pfc_qsa_pre(R, r, Aa[r], nt, pos0, E.st[r])) return false;
    }
    const bool w6d_f16 = ((gx_w6d::w6d_mask() & 2) != 0) && !pf_lo_on() && !pf_f32_on();
    bool xh_all[2] = {false, false};
    for (int r = 0; r < nr; ++r) {
        const bool pair_qsa = (gx::ActiveSpec::kGqaRatio == 8) && !pf_env_on("GX_PF_QSA_OLD") &&
                              !pf_lo_on() && ((w7a_pf_mask() & 2) != 0) &&
                              (R.Q[r].pair_uid != nullptr);
        xh_all[r] = w6d_f16 && (((gx_w6d4::w6d4_mask() & 4) != 0) || pair_qsa);
    }
    hipStream_t st[2] = {E.st[0], (nr > 1) ? E.st[1] : E.st[0]};
    for (int sb = 0; sb < nt; sb += sub) {
        const int ns = (nt - sb) < sub ? (nt - sb) : sub;
        const int pos = pos0 + sb;
        for (int r = 0; r < nr; ++r) {
            GXH(hipSetDevice(E.c[r].dev));
            g_pf_lay = &E.c[r].lay_h[(size_t)L];
            if (!pfc_qsa_sub_idx(R, r, Aa[r], nt, sb, ns, pos, 0, ns, E.st[r])) return false;
        }
        __half* xhp[2] = {xh_all[0] ? R.C[0].xh : nullptr,
                          (nr > 1 && xh_all[1]) ? R.C[1].xh : nullptr};
        bool ns_used[2] = {false, false};
        if (!pfc_qsa_sub_attn_paged_ranks(R, 0, nr, Aa, st, sb, ns, pos, pos0, nt, xhp, ns_used))
            return false;
        for (int r = 0; r < nr; ++r) {
            if (!ns_used[r]) xh_all[r] = false;
        }
    }
    for (int r = 0; r < nr; ++r) {
        if (xh_all[r]) {
            R.C[r].xh_src = R.ao[r];
            R.C[r].xh_ptr = nullptr;
            R.C[r].xh_n = (int64_t)nt * kOW;
        }
        GXH(hipSetDevice(E.c[r].dev));
        g_pf_lay = &E.c[r].lay_h[(size_t)L];
        if (!pfc_qsa_post(R, r, Aa[r], nt, E.st[r])) return false;
    }
    return true;
}

// ---- 44.42 upgrade 2: universal multi-token expert-bucketed WMMA MoE (plan prefill_moe_wmma.hip)
// ---- 44.43 upgrade 1: block-cached WMMA MoE v2 (8x less host-mapped PCIe)
using v16f16_m = _Float16 __attribute__((ext_vector_type(16)));
using v8f32_m  = float    __attribute__((ext_vector_type(8)));

__device__ __forceinline__ int iq_block256_bytes(int type) {
    if (type == (int)gx::kT_IQ2_S)   return 82;
    if (type == (int)gx::kT_IQ3_S)   return 110;
    if (type == (int)gx::kT_IQ3_XXS) return 98;
    if (type == (int)gx::kT_IQ4_XS)  return 136;
    if (type == (int)gx::kT_Q4_K)    return 144;  // fits smBlk[32][36] exactly (0 LDS growth)
    return 0;  // 32/64-value block types (IQ4_NL, Q5_0, Q2_0) and Q5_K/Q6_K (no LDS expansion)
}

// Safe 16-bit-aligned copy of one 256-value IQ block (82/98/110/136 B — all even!) into LDS.
__device__ __forceinline__ void load_iq256_blk(const uint8_t* __restrict__ src,
                                               uint8_t* __restrict__ dst, int nbytes) {
    const uint16_t* s16 = (const uint16_t*)src;
    uint16_t* d16 = (uint16_t*)dst;
    const int n16 = nbytes >> 1;
    for (int i = 0; i < n16; ++i) d16[i] = s16[i];
}

// Decode sub-block `ib` (0..7) from a 256-value IQ block ALREADY staged in LDS `blk`.
__device__ __forceinline__ void dequant32_blk256_f16(const uint8_t* __restrict__ blk,
                                                     int ib, int type,
                                                     _Float16* __restrict__ out) {
    if (type == (int)gx::kT_IQ2_S) {
        const float d = gx::iqmoe::iq_h2f(*(const uint16_t*)blk);
        const uint8_t* qs = blk + 2;
        const uint8_t* qh = blk + 66;
        const uint8_t* sc = blk + 74;
        const float db0 = d * (0.5f + (float)(sc[ib] & 0xf)) * 0.25f;
        const float db1 = d * (0.5f + (float)(sc[ib] >> 4)) * 0.25f;
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const float dl = (l < 2) ? db0 : db1;
            const uint32_t gi = (uint32_t)qs[4 * ib + l] | (((uint32_t)qh[ib] << (8 - 2 * l)) & 0x300u);
            const uint64_t g = gxiq::iq2s_grid[gi & 1023u];
            const uint8_t sg = qs[32 + 4 * ib + l];
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float w = (float)(int)((g >> (8 * j)) & 0xFFull);
                const float s = (sg & (1u << j)) ? -dl : dl;
                out[8 * l + j] = (_Float16)(s * w);
            }
        }
    } else if (type == (int)gx::kT_IQ3_S) {
        const int pair = ib >> 1;
        const int half = ib & 1;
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
                const float s1 = (sg & (1u << j)) ? -db : db;
                const float s2 = (sg & (1u << (j + 4))) ? -db : db;
                out[8 * l + j]     = (_Float16)(s1 * w1);
                out[8 * l + j + 4] = (_Float16)(s2 * w2);
            }
        }
    } else if (type == (int)gx::kT_IQ3_XXS) {
        const float d = gx::iqmoe::iq_h2f(*(const uint16_t*)blk);
        const uint8_t* qs = blk + 2;
        const uint32_t aux32 = *(const uint32_t*)(blk + 66 + 4 * ib);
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
                const float s1 = (sg & (1u << j)) ? -db : db;
                const float s2 = (sg & (1u << (j + 4))) ? -db : db;
                out[8 * l + j]     = (_Float16)(s1 * w1);
                out[8 * l + j + 4] = (_Float16)(s2 * w2);
            }
        }
    } else if (type == (int)gx::kT_IQ4_XS) {
        const float d = gx::iqmoe::iq_h2f(*(const uint16_t*)blk);
        const uint32_t scales_h = *(const uint16_t*)(blk + 2);
        const uint8_t* scales_l = blk + 4;
        const uint8_t* qs = blk + 8 + 16 * ib;
        const int ls = (int)((scales_l[ib >> 1] >> (4 * (ib & 1))) & 0xf) |
                       (int)(((scales_h >> (2 * ib)) & 3u) << 4);
        const float dl = d * (float)(ls - 32);
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            out[j]      = (_Float16)(dl * (float)gxiq::kvalues_iq4nl[qs[j] & 0xf]);
            out[j + 16] = (_Float16)(dl * (float)gxiq::kvalues_iq4nl[qs[j] >> 4]);
        }
    } else if (type == (int)gx::kT_Q4_K) {
        // §45.1: 144 B block staged in smBlk (exactly 36 x uint32), 8 sub-blocks of 32 values.
        const float d = gx::iqmoe::iq_h2f(*(const uint16_t*)blk);
        const float dmin = gx::iqmoe::iq_h2f(*(const uint16_t*)(blk + 2));
        uint8_t sc = 0, m = 0;
        gx::get_scale_min_k4(ib, blk + 4, &sc, &m);
        const float d1 = d * (float)sc;
        const float m1 = dmin * (float)m;
        const uint8_t* q = blk + 16 + (ib >> 1) * 32;
        const int sub = ib & 1;
#pragma unroll
        for (int j = 0; j < 32; ++j) {
            const int qq = sub ? (int)(q[j] >> 4) : (int)(q[j] & 0x0F);
            out[j] = (_Float16)(d1 * (float)qq - m1);
        }
    }
}

// Decode 32/64-value native types (IQ4_NL, Q5_0, Q2_0) directly from `row`.
__device__ __forceinline__ void dequant32_small_f16(const uint8_t* __restrict__ row,
                                                    int64_t sb, int type,
                                                    _Float16* __restrict__ out) {
    if (type == (int)gx::kT_IQ4_NL) {
        const uint8_t* blk = row + sb * 18;
        const float d = gx::iqmoe::iq_h2f(*(const uint16_t*)blk);
        const uint8_t* qs = blk + 2;
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            out[j]      = (_Float16)(d * (float)gxiq::kvalues_iq4nl[qs[j] & 0xf]);
            out[j + 16] = (_Float16)(d * (float)gxiq::kvalues_iq4nl[qs[j] >> 4]);
        }
    } else if (type == (int)gx::kT_Q5_0) {
        const uint8_t* blk = row + sb * 22;
        const float d = gx::iqmoe::iq_h2f(*(const uint16_t*)blk);
        const uint32_t qh = *(const uint32_t*)(blk + 2);
        const uint8_t* qs = blk + 6;
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            const int xh0 = (int)(((qh >> j) << 4) & 0x10u);
            const int xh1 = (int)((qh >> (j + 12)) & 0x10u);
            const float w0 = (float)((int)(qs[j] & 0x0f) | xh0) - 16.0f;
            const float w1 = (float)((int)(qs[j] >> 4) | xh1) - 16.0f;
            out[j]      = (_Float16)(d * w0);
            out[j + 16] = (_Float16)(d * w1);
        }
    } else if (type == (int)gx::kT_Q5_1) {
        const uint8_t* blk = row + sb * 24;
        const float d = gx::iqmoe::iq_h2f(*(const uint16_t*)blk);
        const float m = gx::iqmoe::iq_h2f(*(const uint16_t*)(blk + 2));
        const uint32_t qh = *(const uint32_t*)(blk + 4);
        const uint8_t* qs = blk + 8;
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            const int xh0 = (int)(((qh >> j) << 4) & 0x10u);
            const int xh1 = (int)((qh >> (j + 12)) & 0x10u);
            out[j]      = (_Float16)fmaf(d, (float)((int)(qs[j] & 0x0f) | xh0), m);
            out[j + 16] = (_Float16)fmaf(d, (float)((int)(qs[j] >> 4) | xh1), m);
        }
    } else if (type == (int)gx::kT_Q2_0) {
        const uint8_t* blk = row + (sb >> 1) * 18;
        const int half = (int)(sb & 1);
        const float d = gx::iqmoe::iq_h2f(*(const uint16_t*)blk);
        const uint8_t* qs = blk + 2 + 8 * half;
#pragma unroll
        for (int j = 0; j < 32; ++j) {
            const int q = (int)((qs[j >> 2] >> (2 * (j & 3))) & 0x03u) - 1;
            out[j] = (_Float16)(d * (float)q);
        }
    } else if (type == (int)gx::kT_Q4_0) {
        const uint8_t* blk = row + sb * 18;
        const float d = gx::iqmoe::iq_h2f(*(const uint16_t*)blk);
        const uint8_t* qs = blk + 2;
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            out[j]      = (_Float16)(d * (float)((int)(qs[j] & 0xf) - 8));
            out[j + 16] = (_Float16)(d * (float)((int)(qs[j] >> 4) - 8));
        }
    } else if (type == (int)gx::kT_Q8_0) {
        const uint8_t* blk = row + sb * 34;
        const float d = gx::iqmoe::iq_h2f(*(const uint16_t*)blk);
        const int8_t* qs = (const int8_t*)(blk + 2);
#pragma unroll
        for (int j = 0; j < 32; ++j) out[j] = (_Float16)(d * (float)qs[j]);
    } else if (type == (int)gx::kT_Q5_K) {
        const uint8_t* blk = row + (sb >> 3) * 176;
        const int ib = (int)(sb & 7);
        const float d = gx::iqmoe::iq_h2f(*(const uint16_t*)blk);
        const float dmin = gx::iqmoe::iq_h2f(*(const uint16_t*)(blk + 2));
        uint8_t sc = 0, m = 0;
        gx::get_scale_min_k4(ib, blk + 4, &sc, &m);
        const float d1 = d * (float)sc;
        const float m1 = dmin * (float)m;
        const uint8_t* qh = blk + 16;
        const uint8_t* ql = blk + 48 + (ib >> 1) * 32;
        const uint32_t u = 1u << ib;
        const int sub = ib & 1;
#pragma unroll
        for (int j = 0; j < 32; ++j) {
            const int hi = (qh[j] & u) ? 16 : 0;
            const int qq = (sub ? (int)(ql[j] >> 4) : (int)(ql[j] & 0x0F)) + hi;
            out[j] = (_Float16)(d1 * (float)qq - m1);
        }
    } else if (type == (int)gx::kT_Q6_K) {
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
            out[j] = (_Float16)(((j < 16) ? d0 : d1) * (float)qv);
        }
    } else {
        const _Float16 nanv = (_Float16)__int_as_float(0x7fc00000);
#pragma unroll
        for (int j = 0; j < 32; ++j) out[j] = nanv;
    }
}

__device__ __forceinline__ void dequant32_q2soa_cached_f16(uint32_t w0, uint32_t w1, float d,
                                                           _Float16* __restrict__ out) {
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        out[j]      = (_Float16)(d * (float)((int)((w0 >> (2 * j)) & 3u) - 1));
        out[16 + j] = (_Float16)(d * (float)((int)((w1 >> (2 * j)) & 3u) - 1));
    }
}

// -----------------------------------------------------------------------------------------
// Block-Cached Multi-Token Gate + Up + SwiGLU WMMA Kernel
// Grid: (kFF / 32, kLocE), Block: 128 threads (4 warps)
// -----------------------------------------------------------------------------------------
__global__ void __launch_bounds__(128, 3)
k_pfc_moe_gu_wmma(const Args A, const PfMoe Mo, const float* __restrict__ mixed, int nt) {
    (void)nt;
    const int j = (int)blockIdx.y;
    const int cnt = Mo.ecnt[j];
    if (cnt == 0) return;

    const int m0 = (int)blockIdx.x * 32;
    const int tid = (int)threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int l16 = lane & 15;
    const int half = lane >> 4;
    const int w_m = wid & 1;
    const int w_n = wid >> 1;

    const gx::tp2::LayerAddr& L = A.lay[0];
    const bool native = (L.ex_gb != 0);
    const uint8_t* ex_base = native ? pf_ex_ptr(L, Mo.ex_host_vram, j)
                                    : ((const uint8_t*)L.exps + (int64_t)j * gx::tp2::kExpertBytes);
    if (!ex_base) return;
    const int tg = native ? (int)L.ex_gt : 0;
    const int tu = native ? (int)L.ex_ut : 0;
    const int bg_bytes = native ? iq_block256_bytes(tg) : 0;
    const int bu_bytes = native ? iq_block256_bytes(tu) : 0;

    __shared__ _Float16 smWg[32][36];
    __shared__ _Float16 smWu[32][36];
    __shared__ _Float16 smX[64][36];
    __shared__ uint32_t smBlkG[32][36];  // 144 B/row (4-byte aligned, fits 136B IQ4_XS / 110B IQ3_S)
    __shared__ uint32_t smBlkU[32][36];
    __shared__ int smTok[64];

    const int s0 = Mo.eoff[j];
    constexpr int nbs = kE >> 5;  // 80

    // Precompute row pointers for Wave 0 (gate) and Wave 1 (up)
    const int my_r = m0 + lane;
    const uint8_t* g_row = native ? (ex_base + (int64_t)my_r * L.ex_rbg) : nullptr;
    const uint8_t* u_row = native ? (ex_base + L.ex_gb + (int64_t)my_r * L.ex_rbu) : nullptr;

    for (int s_base = 0; s_base < cnt; s_base += 64) {
        const int t_cnt = (cnt - s_base) < 64 ? (cnt - s_base) : 64;
        if (tid < t_cnt) smTok[tid] = Mo.etok[s0 + s_base + tid];
        __syncthreads();

        v8f32_m acc_g[2] = {{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f},
                            {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f}};
        v8f32_m acc_u[2] = {{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f},
                            {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f}};

        uint4 q2_cache = {0, 0, 0, 0};
        float q2_d = 0.0f;

        for (int sb = 0; sb < nbs; ++sb) {
            if (wid == 0) {
                if (native) {
                    if (bg_bytes > 0) {
                        if ((sb & 7) == 0)
                            load_iq256_blk(g_row + (sb >> 3) * bg_bytes, (uint8_t*)smBlkG[lane], bg_bytes);
                        dequant32_blk256_f16((const uint8_t*)smBlkG[lane], sb & 7, tg, &smWg[lane][0]);
                    } else {
                        dequant32_small_f16(g_row, sb, tg, &smWg[lane][0]);
                    }
                } else {
                    if ((sb & 1) == 0) {
                        const int64_t b = sb >> 1;
                        constexpr int64_t cb = kE >> 2, nb = kE >> 6;
                        q2_cache = *(const uint4*)(ex_base + (size_t)my_r * cb + (size_t)b * 16u);
                        const uint16_t* sc = (const uint16_t*)(ex_base + (size_t)kFF * cb) + (size_t)my_r * nb;
                        q2_d = gx::iqmoe::iq_h2f(sc[b]);
                        dequant32_q2soa_cached_f16(q2_cache.x, q2_cache.y, q2_d, &smWg[lane][0]);
                    } else {
                        dequant32_q2soa_cached_f16(q2_cache.z, q2_cache.w, q2_d, &smWg[lane][0]);
                    }
                }
            } else if (wid == 1) {
                if (native) {
                    if (bu_bytes > 0) {
                        if ((sb & 7) == 0)
                            load_iq256_blk(u_row + (sb >> 3) * bu_bytes, (uint8_t*)smBlkU[lane], bu_bytes);
                        dequant32_blk256_f16((const uint8_t*)smBlkU[lane], sb & 7, tu, &smWu[lane][0]);
                    } else {
                        dequant32_small_f16(u_row, sb, tu, &smWu[lane][0]);
                    }
                } else {
                    const uint8_t* ub = ex_base + gx::tp2::kExpertMatBytes;
                    if ((sb & 1) == 0) {
                        const int64_t b = sb >> 1;
                        constexpr int64_t cb = kE >> 2, nb = kE >> 6;
                        q2_cache = *(const uint4*)(ub + (size_t)my_r * cb + (size_t)b * 16u);
                        const uint16_t* sc = (const uint16_t*)(ub + (size_t)kFF * cb) + (size_t)my_r * nb;
                        q2_d = gx::iqmoe::iq_h2f(sc[b]);
                        dequant32_q2soa_cached_f16(q2_cache.x, q2_cache.y, q2_d, &smWu[lane][0]);
                    } else {
                        dequant32_q2soa_cached_f16(q2_cache.z, q2_cache.w, q2_d, &smWu[lane][0]);
                    }
                }
            } else {
                const int lt = tid - 64;
                const int r_lane = lt >> 3;
                const int c_lane = lt & 7;
                const int k_off = sb * 32 + c_lane * 4;
                const int t_pad = (t_cnt + 15) & ~15;
                for (int t = r_lane; t < t_pad; t += 8) {
                    if (t < t_cnt) {
                        const float4 v = *(const float4*)(mixed + (int64_t)smTok[t] * kE + k_off);
                        smX[t][c_lane * 4 + 0] = (_Float16)fmaxf(-65000.f, fminf(65000.f, v.x));
                        smX[t][c_lane * 4 + 1] = (_Float16)fmaxf(-65000.f, fminf(65000.f, v.y));
                        smX[t][c_lane * 4 + 2] = (_Float16)fmaxf(-65000.f, fminf(65000.f, v.z));
                        smX[t][c_lane * 4 + 3] = (_Float16)fmaxf(-65000.f, fminf(65000.f, v.w));
                    } else {
                        smX[t][c_lane * 4 + 0] = (_Float16)0.0f;
                        smX[t][c_lane * 4 + 1] = (_Float16)0.0f;
                        smX[t][c_lane * 4 + 2] = (_Float16)0.0f;
                        smX[t][c_lane * 4 + 3] = (_Float16)0.0f;
                    }
                }
            }
            __syncthreads();

            if (w_n * 32 < t_cnt) {
#pragma unroll
                for (int ks = 0; ks < 2; ++ks) {
                    const int ko = ks * 16;
                    v16f16_m bg, bu;
                    const int wr = w_m * 16 + l16;
#pragma unroll
                    for (int k = 0; k < 16; ++k) {
                        bg[k] = smWg[wr][ko + k];
                        bu[k] = smWu[wr][ko + k];
                    }
#pragma unroll
                    for (int wn = 0; wn < 2; ++wn) {
                        const int tb = w_n * 32 + wn * 16;
                        if (tb < t_cnt) {
                            v16f16_m ax;
                            const int tr = tb + l16;
#pragma unroll
                            for (int k = 0; k < 16; ++k) ax[k] = smX[tr][ko + k];
                            acc_g[wn] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(ax, bg, acc_g[wn]);
                            acc_u[wn] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(ax, bu, acc_u[wn]);
                        }
                    }
                }
            }
            __syncthreads();
        }

        const int r = m0 + w_m * 16 + l16;
#pragma unroll
        for (int wn = 0; wn < 2; ++wn) {
            const int tb = w_n * 32 + wn * 16;
            if (tb < t_cnt) {
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int t = tb + i * 2 + half;
                    if (t < t_cnt) {
                        const int slot = s0 + s_base + t;
                        Mo.hb[(int64_t)slot * kFF + r] = silu_f(acc_g[wn][i]) * acc_u[wn][i];
                    }
                }
            }
        }
        __syncthreads();
    }
}

// -----------------------------------------------------------------------------------------
// Block-Cached Multi-Token Down + Scatter-Add WMMA Kernel
// Grid: (kE / 32, kLocE), Block: 128 threads (4 warps)
// -----------------------------------------------------------------------------------------
__global__ void __launch_bounds__(128, 4)
k_pfc_moe_down_wmma(const Args A, const PfMoe Mo, float* __restrict__ routed, int nt) {
    (void)nt;
    const int j = (int)blockIdx.y;
    const int cnt = Mo.ecnt[j];
    if (cnt == 0) return;

    const int m0 = (int)blockIdx.x * 32;
    const int tid = (int)threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int l16 = lane & 15;
    const int half = lane >> 4;
    const int w_m = wid & 1;
    const int w_n = wid >> 1;

    const gx::tp2::LayerAddr& L = A.lay[0];
    const bool native = (L.ex_gb != 0);
    const uint8_t* ex_base = native ? pf_ex_ptr(L, Mo.ex_host_vram, j)
                                    : ((const uint8_t*)L.exps + (int64_t)j * gx::tp2::kExpertBytes);
    if (!ex_base) return;
    const uint8_t* exd_base = native ? (ex_base + L.ex_gb + L.ex_ub)
                                     : (ex_base + 2 * gx::tp2::kExpertMatBytes);
    const int td = native ? (int)L.ex_dt : 0;
    const int bd_bytes = native ? iq_block256_bytes(td) : 0;

    __shared__ _Float16 smWd[32][36];
    __shared__ _Float16 smH[64][36];
    __shared__ uint32_t smBlkD[32][36];
    __shared__ int smTok[64];
    __shared__ float smW[64];

    const int s0 = Mo.eoff[j];
    constexpr int nbs = kFF >> 5;  // 20
    const int my_r = m0 + lane;
    const uint8_t* d_row = native ? (exd_base + (int64_t)my_r * L.ex_rbd) : nullptr;

    for (int s_base = 0; s_base < cnt; s_base += 64) {
        const int t_cnt = (cnt - s_base) < 64 ? (cnt - s_base) : 64;
        if (tid < t_cnt) {
            smTok[tid] = Mo.etok[s0 + s_base + tid];
            smW[tid]   = Mo.ew[s0 + s_base + tid];
        }
        __syncthreads();

        v8f32_m acc[2] = {{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f},
                          {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f}};

        uint4 q2_cache = {0, 0, 0, 0};
        float q2_d = 0.0f;

        for (int sb = 0; sb < nbs; ++sb) {
            if (wid == 0) {
                if (native) {
                    if (bd_bytes > 0) {
                        if ((sb & 7) == 0)
                            load_iq256_blk(d_row + (sb >> 3) * bd_bytes, (uint8_t*)smBlkD[lane], bd_bytes);
                        dequant32_blk256_f16((const uint8_t*)smBlkD[lane], sb & 7, td, &smWd[lane][0]);
                    } else {
                        dequant32_small_f16(d_row, sb, td, &smWd[lane][0]);
                    }
                } else {
                    if ((sb & 1) == 0) {
                        const int64_t b = sb >> 1;
                        constexpr int64_t cb = kFF >> 2, nb = kFF >> 6;
                        q2_cache = *(const uint4*)(exd_base + (size_t)my_r * cb + (size_t)b * 16u);
                        const uint16_t* sc = (const uint16_t*)(exd_base + (size_t)kE * cb) + (size_t)my_r * nb;
                        q2_d = gx::iqmoe::iq_h2f(sc[b]);
                        dequant32_q2soa_cached_f16(q2_cache.x, q2_cache.y, q2_d, &smWd[lane][0]);
                    } else {
                        dequant32_q2soa_cached_f16(q2_cache.z, q2_cache.w, q2_d, &smWd[lane][0]);
                    }
                }
            } else {
                const int lt = tid - 32;
                const int r_lane = lt >> 3;
                const int c_lane = lt & 7;
                const int k_off = sb * 32 + c_lane * 4;
                const int t_pad = (t_cnt + 15) & ~15;
                for (int t = r_lane; t < t_pad; t += 12) {
                    if (t < t_cnt) {
                        const int slot = s0 + s_base + t;
                        const float4 v = *(const float4*)(Mo.hb + (int64_t)slot * kFF + k_off);
                        smH[t][c_lane * 4 + 0] = (_Float16)fmaxf(-65000.f, fminf(65000.f, v.x));
                        smH[t][c_lane * 4 + 1] = (_Float16)fmaxf(-65000.f, fminf(65000.f, v.y));
                        smH[t][c_lane * 4 + 2] = (_Float16)fmaxf(-65000.f, fminf(65000.f, v.z));
                        smH[t][c_lane * 4 + 3] = (_Float16)fmaxf(-65000.f, fminf(65000.f, v.w));
                    } else {
                        smH[t][c_lane * 4 + 0] = (_Float16)0.0f;
                        smH[t][c_lane * 4 + 1] = (_Float16)0.0f;
                        smH[t][c_lane * 4 + 2] = (_Float16)0.0f;
                        smH[t][c_lane * 4 + 3] = (_Float16)0.0f;
                    }
                }
            }
            __syncthreads();

            if (w_n * 32 < t_cnt) {
#pragma unroll
                for (int ks = 0; ks < 2; ++ks) {
                    const int ko = ks * 16;
                    v16f16_m bd;
                    const int wr = w_m * 16 + l16;
#pragma unroll
                    for (int k = 0; k < 16; ++k) bd[k] = smWd[wr][ko + k];
#pragma unroll
                    for (int wn = 0; wn < 2; ++wn) {
                        const int tb = w_n * 32 + wn * 16;
                        if (tb < t_cnt) {
                            v16f16_m ah;
                            const int tr = tb + l16;
#pragma unroll
                            for (int k = 0; k < 16; ++k) ah[k] = smH[tr][ko + k];
                            acc[wn] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(ah, bd, acc[wn]);
                        }
                    }
                }
            }
            __syncthreads();
        }

        const int r = m0 + w_m * 16 + l16;
#pragma unroll
        for (int wn = 0; wn < 2; ++wn) {
            const int tb = w_n * 32 + wn * 16;
            if (tb < t_cnt) {
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int t = tb + i * 2 + half;
                    if (t < t_cnt) {
                        atomicAdd(&routed[(int64_t)smTok[t] * kE + r], smW[t] * acc[wn][i]);
                    }
                }
            }
        }
        __syncthreads();
    }
}

// 44.50: MoE WMMA v3 (BM=64 uint4-swizzled LDS, f16 xh -> f16 hb).  Included here so it sees
// Args, PfMoe, pf_ex_ptr, iq_block256_bytes, load_iq256_blk, dequant32_* and kFF/kE/kLocE.
#include "prefill/prefill_moe_wmma_v3.hip"
#include "prefill/prefill_moe_wmma_v4.hip"

// ---------------------------------------------------------------- MoE half (f32)
// 44.55: --serve primes the speculative drafter from the chunk prefill itself.  After each
// pf_chunk_one() the post-L47 residual of the chunk's tokens sits in PfC::R (f32, [C][kD]); the
// drafter wants (residual, next token) pairs, exactly the input the T<=8 path feeds from bs.R.
using PfChunkHook = void (*)(Engine&, const int64_t*, int, int, int64_t);
static PfChunkHook g_pf_chunk_hook = nullptr;
static inline void pf_set_chunk_hook(PfChunkHook h) { g_pf_chunk_hook = h; }

// Wave 6C.2 (§48.3b): 5-layer raw-R HC-mean prefill tap for DFlash-2 priming (Card 0 only).
// Uses coalesced 32-bit __half2 writes into zero-VRAM mapped host buffer (<= 52.4 MiB).
__global__ void __launch_bounds__(256, 4)
k_pfc_df2_tap_f16(const float* __restrict__ R_src, __half* __restrict__ dst_base,
                  int t_off, int n_rows, int out_row0, int n_taps, int tap_idx) {
    constexpr int kE2 = kE / 2;
    const int p = (int)blockIdx.x * 256 + (int)threadIdx.x;
    const int r = (int)blockIdx.y;
    if (p < kE2 && r < n_rows) {
        const int d = p * 2;
        const float* R = R_src + (size_t)(t_off + r) * (size_t)kDh;
        float a0 = 0.0f, a1 = 0.0f;
#pragma unroll
        for (int c = 0; c < gx::ActiveSpec::kHc; ++c) {
            const float* Rc = R + (size_t)c * (size_t)kE;
            a0 += Rc[d];
            a1 += Rc[d + 1];
        }
        constexpr float inv_hc = 1.0f / (float)gx::ActiveSpec::kHc;
        const __half2 h2 = __float22half2_rn(make_float2(a0 * inv_hc, a1 * inv_hc));
        __half* dst = dst_base +
            (((size_t)(out_row0 + r) * (size_t)n_taps + (size_t)tap_idx) * (size_t)kE) + d;
        *reinterpret_cast<__half2*>(dst) = h2;
    }
}

// §50.2: RadixArk block-input prefill tap (`mixed` after hc_read half-0 -> coalesced __half2).
__global__ void __launch_bounds__(256, 4)
k_pfc_df2_tap_mixed_f16(const float* __restrict__ mixed_src, __half* __restrict__ dst_base,
                        int t_off, int n_rows, int out_row0, int n_taps, int tap_idx) {
    constexpr int kE2 = kE / 2;
    const int p = (int)blockIdx.x * 256 + (int)threadIdx.x;
    const int r = (int)blockIdx.y;
    if (p < kE2 && r < n_rows) {
        const int d = p * 2;
        const float* mr = mixed_src + (size_t)(t_off + r) * (size_t)kE;
        const __half2 h2 = __float22half2_rn(make_float2(mr[d], mr[d + 1]));
        __half* dst = dst_base +
            (((size_t)(out_row0 + r) * (size_t)n_taps + (size_t)tap_idx) * (size_t)kE) + d;
        *reinterpret_cast<__half2*>(dst) = h2;
    }
}

struct PfDf2Tap {
    __half* dst = nullptr;
    int start = 0;
    int cap = 0;
    int n_taps = 0;
    bool block_input = false;
    int entry[8] = {-1, -1, -1, -1, -1, -1, -1, -1};
};
static PfDf2Tap g_pf_df2_tap{};
static inline void pf_df2_tap_set(__half* dst, int start, int cap, int n_taps,
                                  const int entry[8], bool block_input = false) {
    g_pf_df2_tap.dst = dst;
    g_pf_df2_tap.start = start;
    g_pf_df2_tap.cap = cap;
    g_pf_df2_tap.n_taps = n_taps;
    g_pf_df2_tap.block_input = block_input;
    for (int i = 0; i < 8; ++i) g_pf_df2_tap.entry[i] = entry[i];
}
static inline void pf_df2_tap_clear() { g_pf_df2_tap.dst = nullptr; }
// Wave 6D.4b (§48.4e): bit0 = native IQ/K-quant h11p (default ON), bit1 = Q2SoA h11p (OFF per GUARDRAILS §3.16).
static inline int pf_h11p_mask() {
    static int v = -1;
    if (v < 0) {
        const char* e = std::getenv("GX_PF_MOE_H11P");
        v = e ? std::atoi(e) : 1;
    }
    return v;
}

static inline gx_h11p::H11pArgs pf_make_h11p_args(const LayerAddr& L, const PfMoe& Mo) {
    gx_h11p::H11pArgs Ha{};
    Ha.ex_vram = (L.ex_gb == 0) ? L.exps : L.ex_vram;
    Ha.ex_ovf  = L.ex_ovf;
    Ha.ex_host = Mo.ex_host_vram ? Mo.ex_host_vram : L.ex_host;
    Ha.ex_loc  = L.ex_loc;
    Ha.ex_gb = L.ex_gb; Ha.ex_ub = L.ex_ub; Ha.ex_db = L.ex_db;
    Ha.ex_rbg = L.ex_rbg; Ha.ex_rbu = L.ex_rbu; Ha.ex_rbd = L.ex_rbd;
    Ha.q2_ex_bytes  = gx::tp2::kExpertBytes;
    Ha.q2_mat_bytes = gx::tp2::kExpertMatBytes;
    Ha.ecnt = Mo.ecnt; Ha.eoff = Mo.eoff; Ha.etok = Mo.etok; Ha.ew = Mo.ew;
    return Ha;
}

static inline bool pf_h11p_gu(const LayerAddr& L, const PfMoe& Mo, const __half* xh,
                              _Float16* hb16, hipStream_t s) {
    if (pf_lo_on()) return false;
    const int hm = pf_h11p_mask();
    const bool is_q2 = (L.ex_gb == 0);
    if (is_q2) {
        if (!(hm & 2)) return false;
    } else {
        if (!(hm & 1) || L.ex_gt != L.ex_ut) return false;
    }
    const int wt = is_q2 ? gx_h11p::kT_Q2_SOA : (int)L.ex_gt;
    const gx_h11p::H11pArgs Ha = pf_make_h11p_args(L, Mo);
    if (!is_q2 && ((gx_s503::s503_mask() & 16) != 0) && Mo.s503_plan.tile_exp != nullptr) {
        gx_s503::k_s503_moe_plan_tiles<0><<<1, 256, 0, s>>>(
            Mo.ecnt, kLocE, Mo.s503_plan.cap_tiles,
            Mo.s503_plan.tile_exp, Mo.s503_plan.tile_sbase, Mo.s503_plan.total_tiles);
        if (gx_s503::launch_gu_h11p_flat<kE, kFF>(wt, Ha, Mo.s503_plan, Mo.s503_plan.cap_tiles,
                                                  xh, hb16, s)) {
            return true;
        }
    }
    return gx_h11p::launch_gu_h11p<kE, kFF>(wt, Ha, kLocE, xh, hb16, s);
}

static inline bool pf_h11p_down(const LayerAddr& L, const PfMoe& Mo, const _Float16* hb16,
                                int32_t* routed32, uint32_t* dbgmax, hipStream_t s) {
    if (pf_lo_on()) return false;
    const int hm = pf_h11p_mask();
    const bool is_q2 = (L.ex_gb == 0);
    if (is_q2) {
        if (!(hm & 2)) return false;
    } else {
        if (!(hm & 1)) return false;
    }
    const int wt = is_q2 ? gx_h11p::kT_Q2_SOA : (int)L.ex_dt;
    const gx_h11p::H11pArgs Ha = pf_make_h11p_args(L, Mo);
    if (!is_q2 && ((gx_s503::s503_mask() & 16) != 0) && Mo.s503_plan.tile_exp != nullptr) {
        if (gx_s503::launch_down_h11p_flat<kE, kFF>(wt, Ha, Mo.s503_plan, Mo.s503_plan.cap_tiles,
                                                    hb16, routed32, dbgmax, s)) {
            return true;
        }
    }
    return gx_h11p::launch_down_h11p<kE, kFF>(wt, Ha, kLocE, hb16, routed32, dbgmax, s);
}

static inline void pf_df2_tap_at_entry(const float* dR0, int pos0, int nt, int L, hipStream_t s) {
    if (!g_pf_df2_tap.dst || g_pf_df2_tap.block_input || g_pf_df2_tap.cap <= 0) return;
    int ti = -1;
    for (int i = 0; i < g_pf_df2_tap.n_taps; ++i)
        if (g_pf_df2_tap.entry[i] == L) { ti = i; break; }
    if (ti < 0) return;
    const int a = (pos0 > g_pf_df2_tap.start) ? pos0 : g_pf_df2_tap.start;
    const int b_end = pos0 + nt;
    const int c_end = g_pf_df2_tap.start + g_pf_df2_tap.cap;
    const int b = (b_end < c_end) ? b_end : c_end;
    if (b <= a) return;
    const int n_rows = b - a;
    const int t_off = a - pos0;
    const int out_row0 = a - g_pf_df2_tap.start;
    constexpr int kE2 = kE / 2;
    k_pfc_df2_tap_f16<<<dim3((kE2 + 255) / 256, (unsigned)n_rows), 256, 0, s>>>(
        dR0, g_pf_df2_tap.dst, t_off, n_rows, out_row0, g_pf_df2_tap.n_taps, ti);
}

static inline void pf_df2_tap_mixed_at_entry(const float* d_mixed0, int pos0, int nt, int L, hipStream_t s) {
    if (!g_pf_df2_tap.dst || !g_pf_df2_tap.block_input || g_pf_df2_tap.cap <= 0) return;
    int ti = -1;
    for (int i = 0; i < g_pf_df2_tap.n_taps; ++i)
        if (g_pf_df2_tap.entry[i] == L) { ti = i; break; }
    if (ti < 0) return;
    const int a = (pos0 > g_pf_df2_tap.start) ? pos0 : g_pf_df2_tap.start;
    const int b_end = pos0 + nt;
    const int c_end = g_pf_df2_tap.start + g_pf_df2_tap.cap;
    const int b = (b_end < c_end) ? b_end : c_end;
    if (b <= a) return;
    const int n_rows = b - a;
    const int t_off = a - pos0;
    const int out_row0 = a - g_pf_df2_tap.start;
    constexpr int kE2 = kE / 2;
    k_pfc_df2_tap_mixed_f16<<<dim3((kE2 + 255) / 256, (unsigned)n_rows), 256, 0, s>>>(
        d_mixed0, g_pf_df2_tap.dst, t_off, n_rows, out_row0, g_pf_df2_tap.n_taps, ti);
}

static bool pfc_moe_stage_pre(PfRun& R, int r, const Args& A, int nt, hipStream_t s,
                              int L_idx = -1, int* ecnt_pin_out = nullptr,
                              hipEvent_t ecnt_ev_out = nullptr) {
    PFDBG("  card %d moe\n", r);
    PfC& C = R.C[r];
    PfMoe& Mo = R.Mo[r];
    const LayerAddr& L = *g_pf_lay;
    if (!pfc_gemm32(R, r, L.router8, C.mixed, gx::tp2::kExperts, kE, nt, C.oh32, s)) return false;
    PFSTEP("moe.router");
    if constexpr (kIs35B && gx::tp2::kExperts == 256 && kTK == 8) {
        if ((gx_s503::s503_mask() & 16) != 0) {
            gx_s503::k_s503_top8_w32<256, 8><<<(nt + 7) / 8, 256, 0, s>>>(C.oh32, nt, Mo.ids, Mo.rw);
        } else {
            k_pfc_top10<<<nt, 256, 0, s>>>(C.oh32, nt, Mo.ids, Mo.rw);
        }
    } else {
        k_pfc_top10<<<nt, 256, 0, s>>>(C.oh32, nt, Mo.ids, Mo.rw);
    }
    // Ã‚Â§45.1 calibration tap: record this layer's per-token global expert ids (rank 0 only).
    if (g_pf_cal && r == 0 && L_idx >= 0 && nt <= kPfCMax) {
        static int* pin_ids = nullptr;
        if (!pin_ids)
            (void)hipHostMalloc((void**)&pin_ids, (size_t)kPfCMax * kTK * sizeof(int),
                                hipHostMallocPortable | hipHostMallocMapped);
        if (pin_ids) {
            GXH(hipStreamSynchronize(s));
            if (hipMemcpy(pin_ids, Mo.ids, (size_t)nt * kTK * sizeof(int),
                          hipMemcpyDeviceToHost) == hipSuccess) {
                g_pf_cal->record_layer_batch(L_idx, pin_ids, nt);
                if (g_pf_bal_tap) g_pf_bal_tap(L_idx, pin_ids, nt);
            }
        }
    }
    GXH(hipMemsetAsync(Mo.ecnt, 0, (size_t)kLocE * 4, s));
    k_pfc_bucket_count<<<gx::tp2::grd(nt * kTK, 256), 256, 0, s>>>(Mo.ids, nt, A.rank, Mo.ecnt, L.ex_map);
    if (ecnt_pin_out && ecnt_ev_out) {
        GXH(hipMemcpyAsync(ecnt_pin_out, Mo.ecnt, (size_t)kLocE * sizeof(int),
                           hipMemcpyDeviceToHost, s));
        GXH(hipEventRecord(ecnt_ev_out, s));
    }
    if (R.pf_ecnt_dev[r] && L_idx >= 0 && L_idx < gx::ActiveSpec::kLayers)
        k_pfc_ecnt_acc<<<1, 256, 0, s>>>(R.pf_ecnt_dev[r] + (size_t)L_idx * kLocE, Mo.ecnt, kLocE);
    k_pfc_bucket_prefix<<<1, 32, 0, s>>>(Mo.ecnt, Mo.eoff, Mo.efill, kLocE);
    k_pfc_bucket_fill<<<gx::tp2::grd(nt * kTK, 256), 256, 0, s>>>(Mo.ids, Mo.rw, nt, A.rank, Mo.eoff,
                                                                 Mo.efill, Mo.etok, Mo.ew, L.ex_map);
    PFSTEP("moe.buckets");
    if (!pfc_gemm32(R, r, L.shg8, C.mixed, kFF, kE, nt, C.oh32, s)) return false;
    PFSTEP("moe.shg");
    if (!pfc_gemm32(R, r, L.shu8, C.mixed, kFF, kE, nt, C.oh32 + (int64_t)nt * kFF, s)) return false;
    PFSTEP("moe.shu");
    k_pfc_swiglu32<<<gx::tp2::grd(nt * kFF, 256), 256, 0, s>>>(C.oh32, C.oh32 + (int64_t)nt * kFF,
                                                              C.shh, nt * kFF);
    PFSTEP("moe.swiglu");
    if (!pfc_gemm32(R, r, L.shd8, C.shh, kE, kFF, nt, C.shd32, s)) return false;
    PFSTEP("moe.shd");
    GXH(hipMemsetAsync(C.routed, 0, (size_t)nt * kE * 4, s));
    return true;
}

static bool pfc_moe_stage_post(PfRun& R, int r, const Args& A, int nt, hipStream_t s,
                               bool use_dma = false, int L_idx = -1) {
    (void)L_idx;
    PfC& C = R.C[r];
    PfMoe& Mo = R.Mo[r];
    const LayerAddr& L = *g_pf_lay;
    // 44.48: wait for this layer's expert staging copy, then point the MoE kernels at it.
    if (use_dma && R.dma_buf[r] && g_pf_nhost[r] > 0) {
        GXH(hipStreamWaitEvent(s, R.dma_ready[r], 0));
        Mo.ex_host_vram = R.dma_buf[r];
    } else {
        Mo.ex_host_vram = nullptr;
    }
    const bool moe_scalar = pf_env_on("GX_PF_MOE_SCALAR");
    const bool moe_v2     = pf_env_on("GX_PF_MOE_V2");
    const bool moe_v4_q2 = ((gx_w6d::w6d_mask() & 8) != 0) && (L.ex_gb == 0);
    const bool moe_v4_iq = ((gx_w6d3::w6d3_mask() & 8) != 0) && (L.ex_gb != 0);
    const __half* xh_moe = C.xh;
    if (!moe_scalar && !moe_v2) {
        const int64_t nmx = (int64_t)nt * kE;
        if (!((gx_w6d::w6d_mask() & 2) != 0 && C.xh_src == C.mixed && C.xh_n == nmx)) {
            if (!pfc_cast(C.mixed, C.xh, nmx, s)) return false;
            C.xh_src = C.mixed; C.xh_ptr = nullptr; C.xh_n = nmx;
        }
        if (C.xh_ptr) xh_moe = C.xh_ptr;
    }
    if (moe_scalar) {
        k_pfc_moe_gu<<<dim3((kFF + 7) / 8, kLocE), 256, 0, s>>>(A, Mo, C.mixed, nt);
    } else if (moe_v2) {
        k_pfc_moe_gu_wmma<<<dim3((kFF + 31) / 32, kLocE), 128, 0, s>>>(A, Mo, C.mixed, nt);
    } else if (pf_h11p_gu(L, Mo, xh_moe, (_Float16*)Mo.hb, s)) {
        // Wave 6D.4b h11p 128x128x64 FP16-codebook WMMA (native IQ/K-quant default)
    } else if (moe_v4_q2) {
        k_pfc_moe_gu_wmma_v4_q2<<<dim3(kFF / 64, kLocE), 256, 0, s>>>(A, Mo, C.xh, (_Float16*)Mo.hb, nt);
    } else if (moe_v4_iq) {
        k_pfc_moe_gu_wmma_v4_iq<<<dim3(kFF / 64, kLocE), 256, 0, s>>>(A, Mo, C.xh, (_Float16*)Mo.hb, nt);
    } else {
        k_pfc_moe_gu_wmma_v3<<<dim3(kFF / 64, kLocE), 256, 0, s>>>(A, Mo, C.xh, (_Float16*)Mo.hb, nt);
    }
    PFSTEP("moe.gu");
    if (moe_scalar) {
        k_pfc_moe_down<<<dim3((kE + 7) / 8, kLocE), 256, 0, s>>>(
            A, Mo, reinterpret_cast<int32_t*>(C.routed), nt, pf_max_on() ? C.dbgmax : nullptr);
    } else if (moe_v2) {
        k_pfc_moe_down_wmma<<<dim3((kE + 31) / 32, kLocE), 128, 0, s>>>(A, Mo, C.routed, nt);
    } else if (pf_h11p_down(L, Mo, (_Float16*)Mo.hb, reinterpret_cast<int32_t*>(C.routed),
                            pf_max_on() ? C.dbgmax : nullptr, s)) {
        // Wave 6D.4b h11p 128x128x64 FP16-codebook WMMA (native IQ/K-quant default)
    } else if (moe_v4_q2) {
        k_pfc_moe_down_wmma_v4_q2<<<dim3(kE / 64, kLocE), 256, 0, s>>>(A, Mo, (_Float16*)Mo.hb,
                                                                      reinterpret_cast<int32_t*>(C.routed), nt,
                                                                      pf_max_on() ? C.dbgmax : nullptr);
    } else if (moe_v4_iq) {
        k_pfc_moe_down_wmma_v4_iq<<<dim3(kE / 64, kLocE), 256, 0, s>>>(A, Mo, (_Float16*)Mo.hb,
                                                                      reinterpret_cast<int32_t*>(C.routed), nt,
                                                                      pf_max_on() ? C.dbgmax : nullptr);
    } else {
        k_pfc_moe_down_wmma_v3<<<dim3(kE / 64, kLocE), 256, 0, s>>>(A, Mo, (_Float16*)Mo.hb,
                                                                   reinterpret_cast<int32_t*>(C.routed), nt,
                                                                   pf_max_on() ? C.dbgmax : nullptr);
    }
    PFSTEP("moe.down");
    if (use_dma && R.dma_buf[r] && g_pf_nhost[r] > 0) {
        GXH(hipEventRecord(R.dma_free[r], s));   // the buffer may be refilled once these reads retire
    }
    Mo.ex_host_vram = nullptr;
    k_pfc_sh_gate<<<nt, 256, 0, s>>>(C.mixed, L.sh_inp, nt, R.shg[r]);
    if (moe_v2) {
        k_pfc_moe_combine<<<gx::tp2::grd(nt * kE, 256), 256, 0, s>>>(C.routed, C.shd32, R.shg[r],
                                                                   C.bo, nt * kE, nt);
    } else {
        k_pfc_moe_combine_i32<<<gx::tp2::grd(nt * kE, 256), 256, 0, s>>>(reinterpret_cast<int32_t*>(C.routed), C.shd32, R.shg[r],
                                                                       C.bo, nt * kE, nt,
                                   g_pf_routed_wb, pf_max_on() ? C.dbgmax : nullptr);
    }
    PFDONE("moe");
    return true;
}

static bool pfc_moe_stage(PfRun& R, int r, const Args& A, int nt, hipStream_t s, bool use_dma = false,
                          int L_idx = -1) {
    if (!pfc_moe_stage_pre(R, r, A, nt, s, L_idx)) return false;
    return pfc_moe_stage_post(R, r, A, nt, s, use_dma, L_idx);
}

// ---------------------------------------------------------------- PLE (layer 1 only, f32)
static bool pfc_ple_stage(PfRun& R, int r, const Args& A, int nt, hipStream_t s) {
    PFDBG("  card %d ple\n", r);
    PfC& C = R.C[r];
    PfPle& Pl = R.Pl[r];
    // ple_key_out = ple_key[10240 x 2560] @ ple_emb   (C.attn already holds the host gather)
    {
        const gx::tp2::I8Mat K = pf_mat_at(A.ple_key, kDh, kE, A.ple_key_dm);
        if (!pfc_gemm32(R, r, K, C.attn, kDh, kE, nt, Pl.pkey, s)) return false;
    }
    // ple_value_out = ple_value[2560 x 2560 bf16] @ ple_emb
    {
        Pf& P = R.P[r];
        PfC& Cp = R.C[r];
        if (pf_f32_on()) {
            if (!pf_upload_bf16_32(P, A.ple_value, kE, kE, s)) {
                std::printf("prefill: ple_value upload failed\n");
                return false;
            }
            if (!pf_gemm_f32x(P, (const float*)P.tile, C.attn, Pl.pval, kE, nt, kE, s))
                return false;
        } else {
            if (!pf_upload_bf16_16(P, A.ple_value, kE, kE, s)) {
                std::printf("prefill: ple_value f16 upload failed\n");
                return false;
            }
            if (!pfc_run_x_f16_gemm(R, r, C.attn, Pl.pval, kE, nt, kE, s)) return false;
        }
    }
    k_pfc_ple_norm_to<<<dim3(nt, kHc), 256, 0, s>>>(C.R, (const float*)A.ple_nq, C.xn, nt);
    k_pfc_ple_norm<<<dim3(nt, kHc), 256, 0, s>>>(Pl.pkey, (const float*)A.ple_nk, nt);
    k_pfc_ple_score<<<dim3(nt, kHc), 256, 0, s>>>(Pl.pkey, C.xn, Pl.psc, nt);
    k_pfc_ple_gate<<<gx::tp2::grd(nt * kHc, 256), 256, 0, s>>>(Pl.psc, Pl.pgate, nt * kHc);
    k_pfc_ple_broadcast<<<gx::tp2::grd(nt * kDh, 256), 256, 0, s>>>(Pl.pval, Pl.pgate, C.xn, nt * kDh);
    k_pfc_ple_norm_to<<<dim3(nt, kHc), 256, 0, s>>>(C.xn, (const float*)A.ple_nc, Pl.pkey, nt);
    if ((gx_s503::s503_mask() & 1) != 0) {
        gx_s503::launch_s503_ple_conv<kDh>(Pl.pkey, C.xn, (const __half*)A.ple_conv,
                                           A.ple_hist, C.R, nt, s);
    } else {
        k_pfc_ple_conv<<<gx::tp2::grd(kDh, 256), 256, 0, s>>>(Pl.pkey, C.xn, (const __half*)A.ple_conv,
                                                             A.ple_hist, C.R, nt);
    }
    PFDONE("ple");
    return true;
}


// ---------------------------------------------------------------- Â§44.26 stage attribution
// GX_PF_T=1 times each chunk stage on card 0 with events and prints the totals per prefill.
static double g_pft[6] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
static int g_pft_on = -1;
static hipEvent_t g_pft_ev[2];
static double g_pft_ar0 = 0.0;
static double g_pft_hw0 = 0.0;
static int g_pft_cur = 0;
static hipEvent_t g_pft_b[6], g_pft_e[6];
static int g_pft_ev_ok = 0;
static inline bool pf_t_on() {
    if (g_pft_on < 0) {
        const char* e = getenv("GX_PF_T");
        g_pft_on = (e && *e && *e != '0') ? 1 : 0;
    }
    return g_pft_on != 0;
}
// Events are device objects: create them on the card that records them (card 0) and only there.
static inline void pf_t_ev_init() {
    if (g_pft_ev_ok) return;
    (void)hipEventCreate(&g_pft_ev[0]);
    (void)hipEventCreate(&g_pft_ev[1]);
    for (int k = 0; k < 6; ++k) {
        (void)hipEventCreate(&g_pft_b[k]);
        (void)hipEventCreate(&g_pft_e[k]);
    }
    g_pft_ev_ok = 1;
}
// 44.42: never synchronise inside the enqueue loop.  Each stage records its stop event and the
// elapsed time is harvested later (pf_t_drain), when the streams are already ordered by the AR
// barrier or by the end of the chunk -- so the timing cannot stall the pipeline it measures.
static int g_pft_pend[6] = {0, 0, 0, 0, 0, 0};
static double g_pft_xfer = 0.0;
static double g_pft_xfer0 = 0.0;
static inline void pf_t_ring_drain_all();   // 44.49: defined with the ring below
static inline void pf_t_drain_k(int k) {
    if (!g_pft_pend[k]) return;
    float msv = 0.0f;
    if (hipEventElapsedTime(&msv, g_pft_b[k], g_pft_e[k]) == hipSuccess) g_pft[k] += (double)msv;
    g_pft_pend[k] = 0;
}
static inline void pf_t_drain() {
    if (!pf_t_on()) return;
    for (int k = 0; k < 6; ++k) pf_t_drain_k(k);
    pf_t_ring_drain_all();   // 44.49: flush the stage event ring too
}
// 44.42: event-based per-card stage timing was removed -- hipEvents created on one card cannot be
// recorded/queried from the other, and the pair bookkeeping faulted (invalid resource handle) when
// the enqueue loop interleaved both cards.  GX_PF_T=1 still reports the host-side numbers that need
// no device objects: AR transfer time (host clock) and the host PLE/embedding fill.
// 44.49: GX_PF_T=1 per-stage timing, card 0 only.  hipEvents are device objects, so the ring is
// created and recorded exclusively while card 0 is current (r == 0); card 1 never touches it.
static constexpr int kPfTRing = 32;
static hipEvent_t g_pft_rb[kPfTRing];
static hipEvent_t g_pft_re[kPfTRing];
static int g_pft_rk[kPfTRing];
static int g_pft_rnext = 0;
static int g_pft_rslot = 0;
static int g_pft_ring_ok = 0;
// 44.50: consecutive prompts must not accumulate stale stage totals.
static inline void pf_t_reset() {
    if (!pf_t_on()) return;
    pf_t_ring_drain_all();
    for (int k = 0; k < 8; ++k) g_pft[k] = 0.0;
    g_pft_xfer = 0.0;
}

static inline void pf_t_ring_init() {
    if (g_pft_ring_ok) return;
    for (int i = 0; i < kPfTRing; ++i) {
        if (hipEventCreate(&g_pft_rb[i]) != hipSuccess) return;
        if (hipEventCreate(&g_pft_re[i]) != hipSuccess) return;
        g_pft_rk[i] = -1;
    }
    g_pft_ring_ok = 1;
}
static inline void pf_t_slot_flush(int sl) {
    if (!g_pft_ring_ok || g_pft_rk[sl] < 0) return;
    const int k = g_pft_rk[sl];
    g_pft_rk[sl] = -1;
    if (k < 0 || k >= 6) return;
    float msv = 0.0f;
    if (hipEventElapsedTime(&msv, g_pft_rb[sl], g_pft_re[sl]) == hipSuccess) g_pft[k] += (double)msv;
}
static inline void pf_t_ring_drain_all() {
    for (int i = 0; i < kPfTRing; ++i) pf_t_slot_flush(i);
}
static inline void pf_t_begin(int r, hipStream_t s) {
    if (!pf_t_on() || r != 0) return;
    pf_t_ring_init();
    if (!g_pft_ring_ok) return;
    const int sl = g_pft_rnext % kPfTRing;
    pf_t_slot_flush(sl);   // 32 stages old: already retired, so this cannot stall the pipeline
    if (hipEventRecord(g_pft_rb[sl], s) != hipSuccess) { g_pft_rslot = -1; return; }
    g_pft_rk[sl] = -2;
    g_pft_rslot = sl;
    ++g_pft_rnext;
}
static inline void pf_t_end(int k, int r, hipStream_t s) {
    if (!pf_t_on() || r != 0) return;
    const int sl = g_pft_rslot;
    if (sl < 0 || sl >= kPfTRing) return;
    if (hipEventRecord(g_pft_re[sl], s) != hipSuccess) return;
    g_pft_rk[sl] = k;
}
static inline void pf_t_ar_xfer_begin() {
    if (pf_t_on()) g_pft_xfer0 = pf_now();
}
static inline void pf_t_ar_xfer_end() {
    if (pf_t_on()) g_pft_xfer += (pf_now() - g_pft_xfer0) * 1000.0;
}
static inline void pf_t_ar_begin() { g_pft_ar0 = pf_now(); }
static inline void pf_t_ar_end() { if (pf_t_on()) g_pft[2] += (pf_now() - g_pft_ar0) * 1000.0; }
static inline void pf_t_hw_begin() { g_pft_hw0 = pf_now(); }
static inline void pf_t_hw_end() { if (pf_t_on()) g_pft[0] += (pf_now() - g_pft_hw0) * 1000.0; }

// 44.42: BF16 cross-card all-reduce staging (prefill only).  bf16 rounding is applied to the
// float block_out before exchange; the add reads it back as float, so the pair sum is exact in
// f32 arithmetic given the rounded inputs.
__device__ __forceinline__ uint16_t pf_f2bf16(float f) {
    uint32_t u = __float_as_uint(f);
    const uint32_t rnd = 0x7fffu + ((u >> 16) & 1u);
    return (uint16_t)((u + rnd) >> 16);
}
__device__ __forceinline__ float pf_bf16f(uint16_t b) {
    return __uint_as_float((uint32_t)b << 16);
}
__global__ void k_pfc_f32_to_bf16(const float* __restrict__ src, uint16_t* __restrict__ dst,
                                  long long n) {
    for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < n;
         i += (long long)gridDim.x * blockDim.x)
        dst[i] = pf_f2bf16(src[i]);
}
__global__ void k_pfc_add_bf16(float* __restrict__ dst, const uint16_t* __restrict__ peer,
                               long long n) {
    for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < n;
         i += (long long)gridDim.x * blockDim.x)
        dst[i] += pf_bf16f(peer[i]);
}

// 44.49: INT8-wire prefill all-reduce.  Each 32-value block is quantised symmetrically
// (absmax over the warp via __shfl_xor) into int8 + one f16 scale, so the peer copy moves
// 1.0625 B/value instead of 2 B/value (1.88x less) with no extra VRAM: the bytes live in the
// existing bo_bf16 / bounce_bf16 buffers (provisioned for 2 B/value).
__global__ void k_pfc_f32_to_q8(const float* __restrict__ src, int8_t* __restrict__ q,
                                __half* __restrict__ sc, long long n) {
    const int lane = (int)threadIdx.x & 31;
    const long long blk = (long long)(blockIdx.x * (blockDim.x >> 5)) + (threadIdx.x >> 5);
    if (blk * 32 >= n) return;
    const long long i = blk * 32 + lane;
    float amax = 0.0f;
    float v = 0.0f;
    if (i < n) { v = src[i]; amax = fabsf(v); }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor(amax, off, 32));
    const float d = amax / 127.0f;
    const float id = (d > 0.0f) ? (1.0f / d) : 0.0f;
    if (i < n) {
        int qi = (int)lrintf(v * id);
        if (qi > 127) qi = 127;
        if (qi < -127) qi = -127;
        q[i] = (int8_t)qi;
    }
    if (lane == 0) sc[blk] = __float2half(d);
}
__global__ void k_pfc_add_q8(float* __restrict__ dst, const int8_t* __restrict__ q,
                            const __half* __restrict__ sc, long long n) {
    for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < n;
         i += (long long)gridDim.x * blockDim.x)
        dst[i] += (float)q[i] * __half2float(sc[i >> 5]);
}

// 45.7g: honest per-chunk wall-clock partition.  Deliberately works with GX_PF_T=0 so it costs
// none of the 13.9 % hipEvent-ring tax, and it keeps GPU compute OUT of the "AR" bucket: "gpu_wait"
// is the first hipStreamSynchronize inside pfc_ar, i.e. the time the host spends waiting for the
// layer's kernels, not time the all-reduce spends.  Buckets: 0 fill_host, 1 gpu_wait, 2 xfer,
// 3 add+drain, 4 final_sync, 5 alloc.
static bool pf_wall_on() { static const bool v = pf_env_on("GX_PF_WALL"); return v; }
// 45.7g: pf_fill_host is pure I/O (32 small PLE preads per token), so it is latency-bound, not
// CPU-bound: 8 threads leave the NVMe queue mostly idle.  GX_PF_FILL_THREADS overrides; the work
// split is by token range, so any thread count is bit-exact by construction.
static int pf_fill_threads() {
    const int cli = gx::cli_threads();
    static const int env_v = []() {
        const char* e = std::getenv("GX_PF_FILL_THREADS");
        return (e && *e) ? std::atoi(e) : 0;
    }();
    int v = (env_v > 0) ? env_v : ((cli > 0) ? cli : gx::host_logical_cpus());
    if (v < 1) v = 1;
    if (v > 64) v = 64;
    return v;
}
static double g_pfw[7];   // 45.7l: +6 = idx_p2p (QSA isel/insel exchange)
static inline void pf_w_set(int i, double ms) { if (pf_wall_on()) g_pfw[i] += ms; }
static inline void pf_w_zero() { for (int i = 0; i < 7; ++i) g_pfw[i] = 0.0; }

static inline bool pf_ar_event_on() {
    static const char* e = std::getenv("GX_PF_AR_EVENT");
    static const bool on = (e == nullptr) || (std::atoi(e) != 0);
    return on;
}

// Wave 3A: Caminus-style SysEvent (hipEventReleaseToSystem) non-blocking push AR.
// Eliminates all 192 host-GPU barriers/chunk and enables 2-slot overlapped micro-chunk AR in LM.
static void pfc_ar_post(Engine& E, PfRun& R, int nt, int sl, float* bo[2], uint16_t* bo16[2],
                        float* bnc[2], uint16_t* bnc16[2], bool skip_bf16_cast = false) {
    if constexpr (gx::ActiveSpec::kTP == 1) { (void)E; (void)R; (void)nt; (void)sl; (void)bo; (void)bo16; (void)bnc; (void)bnc16; (void)skip_bf16_cast; return; }
    const long long n = (long long)nt * kE;
    const bool ar32 = pf_env_on("GX_PF_AR32");
    const bool ar8 = !ar32 && pf_env_on("GX_PF_AR8");
    const size_t qoff = ((size_t)n + 255u) & ~(size_t)255u;
    const size_t qbytes = qoff + (size_t)(n / 32) * 2;
    const size_t bytes = ar32 ? (size_t)n * 4 : (ar8 ? qbytes : (size_t)n * 2);
    const int nblk = (int)std::min<long long>((n + 255) / 256, 4096);
    const int nwarp = (int)std::min<long long>((n + 31) / 32, 65536);
    for (int r = 0; r < 2; ++r) {
        GXH(hipSetDevice(E.c[r].dev));
        if (!ar32) {
            if (ar8) {
                uint8_t* b = (uint8_t*)bo16[r];
                k_pfc_f32_to_q8<<<(nwarp + 7) / 8, 256, 0, E.st[r]>>>(
                    bo[r], (int8_t*)b, (__half*)(b + qoff), n);
            } else if (!skip_bf16_cast) {
                if ((n & 3) == 0 && ((gx_s503::s503_mask() & 1) != 0)) {
                    const int64_t n4 = (int64_t)n >> 2;
                    const int nb4 = (int)std::min<int64_t>((n4 + 255) / 256, 4096);
                    gx_s503::k_s503_f32_to_bf16_v4<0><<<nb4, 256, 0, E.st[r]>>>(
                        bo[r], bo16[r], n4);
                } else {
                    k_pfc_f32_to_bf16<<<nblk, 256, 0, E.st[r]>>>(bo[r], bo16[r], n);
                }
            }
        }
        GXH(hipEventRecord(R.ar_ready[sl][r], E.st[r]));
    }
    for (int r = 0; r < 2; ++r) {
        const int d = 1 - r;
        GXH(hipSetDevice(E.c[r].dev));
        GXH(hipStreamWaitEvent(R.ar_st[r], R.ar_ready[sl][r], 0));
        if (R.ar_read_valid[sl][d]) GXH(hipStreamWaitEvent(R.ar_st[r], R.ar_read[sl][d], 0));
        if (ar32)
            GXH(hipMemcpyPeerAsync(bnc[d], E.c[d].dev, bo[r], E.c[r].dev, bytes, R.ar_st[r]));
        else
            GXH(hipMemcpyPeerAsync(bnc16[d], E.c[d].dev, bo16[r], E.c[r].dev, bytes, R.ar_st[r]));
        GXH(hipEventRecord(R.ar_done[sl][r], R.ar_st[r]));
    }
}

static void pfc_ar_finish(Engine& E, PfRun& R, int nt, int sl, float* bo[2], float* bnc[2],
                          uint16_t* bnc16[2]) {
    if constexpr (gx::ActiveSpec::kTP == 1) { (void)E; (void)R; (void)nt; (void)sl; (void)bo; (void)bnc; (void)bnc16; return; }
    const long long n = (long long)nt * kE;
    const bool ar32 = pf_env_on("GX_PF_AR32");
    const bool ar8 = !ar32 && pf_env_on("GX_PF_AR8");
    const size_t qoff = ((size_t)n + 255u) & ~(size_t)255u;
    const int nblk = (int)std::min<long long>((n + 255) / 256, 4096);
    for (int r = 0; r < 2; ++r) {
        GXH(hipSetDevice(E.c[r].dev));
        GXH(hipStreamWaitEvent(E.st[r], R.ar_done[sl][1 - r], 0));
        GXH(hipStreamWaitEvent(E.st[r], R.ar_done[sl][r], 0));
        if (ar32) {
            k_pfc_add<<<gx::tp2::grd((int)n, 256), 256, 0, E.st[r]>>>(bo[r], bnc[r], n);
        } else if (ar8) {
            const uint8_t* b = (const uint8_t*)bnc16[r];
            k_pfc_add_q8<<<gx::tp2::grd((int)n, 256), 256, 0, E.st[r]>>>(
                bo[r], (const int8_t*)b, (const __half*)(b + qoff), n);
        } else {
            k_pfc_add_bf16<<<nblk, 256, 0, E.st[r]>>>(bo[r], bnc16[r], n);
        }
        GXH(hipEventRecord(R.ar_read[sl][r], E.st[r]));
        R.ar_read_valid[sl][r] = true;
    }
    GXH(hipSetDevice(E.c[0].dev));
    GXH(hipGetLastError());
}

static bool pfc_ar(Engine& E, PfRun& R, int nt) {
    if constexpr (gx::ActiveSpec::kTP == 1) { (void)E; (void)R; (void)nt; return true; }
    PFDBG("  ar %d tok\n", nt);
    const bool dma_active = (R.dma_buf[0] != nullptr || R.dma_buf[1] != nullptr) &&
                            ((gx_w6d4::w6d4_mask() & 8) != 0) &&
                            (std::getenv("GX_PF_AR_EVENT") == nullptr);
    if (!dma_active && pf_ar_event_on() && !pf_t_on() && !pf_env_on("GX_PF_DBG_SYNC")) {
        float* bo[2] = {R.C[0].bo, R.C[1].bo};
        uint16_t* bo16[2] = {R.C[0].bo_bf16, R.C[1].bo_bf16};
        float* bnc[2] = {R.C[0].bounce, R.C[1].bounce};
        uint16_t* bnc16[2] = {R.C[0].bounce_bf16, R.C[1].bounce_bf16};
        pfc_ar_post(E, R, nt, 0, bo, bo16, bnc, bnc16);
        pfc_ar_finish(E, R, nt, 0, bo, bnc, bnc16);
        return true;
    }
    const long long n = (long long)nt * kE;
    const bool ar32 = pf_env_on("GX_PF_AR32");
    // 44.49: INT8 wire is OPT-IN.  It moves 1.0625 B/value instead of 2 (1.88x less peer traffic) and
    // is bit-identical to bf16 at 4K, but on IQ3_S it shifted the 4K needle answer (2/3 vs 3/3 at C=512
    // and 1/3 vs 3/3 at C=2048), so the shipped default stays bf16 and GX_PF_AR8=1 opts in.
    const bool ar8 = !ar32 && pf_env_on("GX_PF_AR8");
    const size_t qoff = ((size_t)n + 255u) & ~(size_t)255u;
    const size_t qbytes = qoff + (size_t)(n / 32) * 2;
    const size_t bytes = ar32 ? (size_t)n * 4 : (ar8 ? qbytes : (size_t)n * 2);
    const int nblk = (int)std::min<long long>((n + 255) / 256, 4096);
    const int nwarp = (int)std::min<long long>((n + 31) / 32, 65536);
    // Phase 0: convert on both cards, in parallel (int8+scale or bf16).
    if (!ar32) {
        for (int r = 0; r < 2; ++r) {
            GXH(hipSetDevice(E.c[r].dev));
            if (ar8) {
                uint8_t* b = (uint8_t*)R.C[r].bo_bf16;
                k_pfc_f32_to_q8<<<(nwarp + 7) / 8, 256, 0, E.st[r]>>>(
                    R.C[r].bo, (int8_t*)b, (__half*)(b + qoff), n);
            } else {
                k_pfc_f32_to_bf16<<<nblk, 256, 0, E.st[r]>>>(R.C[r].bo, R.C[r].bo_bf16, n);
            }
        }
    }
    // Host barrier (GX_PF_AR_EVENT=0 / GX_PF_T=1 fallback), then BOTH peer
    // copies are issued before the next barrier so the two directions overlap (full duplex).
    {
        const double tw0 = pf_now();
        for (int r = 0; r < 2; ++r) {
            GXH(hipSetDevice(E.c[r].dev));
            GXH(hipStreamSynchronize(E.st[r]));
        }
        pf_w_set(1, (pf_now() - tw0) * 1000.0);   // gpu_wait: waiting for this half's kernels
    }
    pf_t_ar_xfer_begin();
    const double tx0 = pf_now();
    for (int r = 0; r < 2; ++r) {
        GXH(hipSetDevice(E.c[r].dev));
        if (ar32)
            GXH(hipMemcpyPeerAsync(R.C[r].bounce, E.c[r].dev, R.C[1 - r].bo, E.c[1 - r].dev, bytes,
                                   E.st[r]));
        else
            GXH(hipMemcpyPeerAsync(R.C[r].bounce_bf16, E.c[r].dev, R.C[1 - r].bo_bf16,
                                   E.c[1 - r].dev, bytes, E.st[r]));   // ar8: q + scales, contiguous
    }
    for (int r = 0; r < 2; ++r) {
        GXH(hipSetDevice(E.c[r].dev));
        GXH(hipStreamSynchronize(E.st[r]));
    }
    pf_t_ar_xfer_end();
    pf_w_set(2, (pf_now() - tx0) * 1000.0);   // xfer: peer DMA + its barrier
    for (int r = 0; r < 2; ++r) {
        GXH(hipSetDevice(E.c[r].dev));
        if (ar32) {
            k_pfc_add<<<gx::tp2::grd((int)n, 256), 256, 0, E.st[r]>>>(R.C[r].bo, R.C[r].bounce, n);
        } else if (ar8) {
            const uint8_t* b = (const uint8_t*)R.C[r].bounce_bf16;
            k_pfc_add_q8<<<gx::tp2::grd((int)n, 256), 256, 0, E.st[r]>>>(
                R.C[r].bo, (const int8_t*)b, (const __half*)(b + qoff), n);
        } else {
            k_pfc_add_bf16<<<nblk, 256, 0, E.st[r]>>>(R.C[r].bo, R.C[r].bounce_bf16, n);
        }
    }
    GXH(hipSetDevice(E.c[0].dev));
    {
        const double ta0 = pf_now();
        pf_t_drain();
        pf_w_set(3, (pf_now() - ta0) * 1000.0);   // add+drain
    }
    GXH(hipGetLastError());
    return true;
}


// ---------------------------------------------------------------- host side: embeddings + PLE rows
// 44.46: 8-thread parallel host fill.  The history is pre-pushed so the threads are read-only
// on E.hist, and every thread owns a stack copy of the PLE row buffer (E.ple_raw is shared).
// Bit-identical to the old sequential loop: same dequant, same rows, same order per token.
// 45.7h: the history push moved to the caller and the destination slot is explicit, so this can
// run on a background thread while the GPU works on the previous chunk.  Everything it reads
// (E.hist[base-2 .. base-1] for the first two tokens, then its own toks) is immutable while it
// runs: the caller only pushes the NEXT chunk's tokens after joining.
// 45.7k: the pre-45.7k loader, kept verbatim for A/B under GX_PF_PLE_UNSORTED=1.
static bool pf_fill_host_unsorted(Engine& E, PfRun& R, const int64_t* toks, int n, int slot,
                                  int64_t base,
                                  const gx::vis::VisPrefillView* vis_view = nullptr,
                                  int32_t tok_pos0 = 0) {
    float* hs = R.hs[slot];
    float* hp = R.hp[slot];
    const int64_t rb = gx::row_bytes(E.tok_emb.type, kEmbd);
    // 45.14 (A-04): one-shot opt-in GX_PF_PLE_FADV=1 outside the worker threads (no data race).
    static const bool s_ple_fadv = pf_env_on("GX_PF_PLE_FADV");
    static std::atomic<int> s_ple_fadv_done(0);
    if (s_ple_fadv && E.ple_fd >= 0 && s_ple_fadv_done.exchange(1, std::memory_order_relaxed) == 0) {
        (void)posix_fadvise(E.ple_fd, 0, 0, POSIX_FADV_RANDOM);
    }
    const bool has_vis = (vis_view != nullptr && vis_view->has_images());
    if (has_vis && vis_view->emb_dim != 0 && vis_view->emb_dim != kEmbd) {
        std::printf("prefill: vis_view emb_dim mismatch (%d vs kEmbd=%d)\n",
                    vis_view->emb_dim, kEmbd);
        return false;
    }
    std::atomic<bool> bad(false);
    const int prb = E.ple_row_bytes;
    const uint32_t pty = E.ple_type;
    if (prb <= 0 || prb > 512) { std::printf("PLE bad row_bytes %d\n", prb); return false; }
    auto work = [&](int t0, int t1) {
        uint8_t raw[512];
        for (int t = t0; t < t1; ++t) {
            if (bad.load(std::memory_order_relaxed)) return;
            const int64_t tok = toks[t];
            float* e = hs + (int64_t)t * kEmbd;
            const int32_t vis_row = has_vis ? vis_view->find_emb_row(tok_pos0 + t) : -1;
            if (vis_row >= 0) {
                if (tok != gx::vis::kTokImagePad) {
                    if (!bad.exchange(true, std::memory_order_relaxed)) {
                        std::printf("prefill: vis_view span mismatch at logical pos %d "
                                    "(tok=%lld, expected %d)\n",
                                    tok_pos0 + t, (long long)tok, (int)gx::vis::kTokImagePad);
                    }
                    return;
                }
                std::memcpy(e, vis_view->emb_f32 + (size_t)vis_row * (size_t)kEmbd,
                            (size_t)kEmbd * sizeof(float));
            } else {
                gx::dequant_row(E.tok_emb.type, E.tok_emb.p + tok * rb, e, kEmbd);
            }
            const int64_t nh = base + (int64_t)t + 1;
            const int64_t c1 = (nh >= 2) ? E.hist[(size_t)(nh - 2)] : -1;
            const int64_t c2 = (nh >= 3) ? E.hist[(size_t)(nh - 3)] : -1;
            ple::Ctx ctx(tok);
            ctx.c[1] = (c1 < 0 || c1 == ple::kPleEos) ? ple::kPleEos : c1;
            ctx.c[2] = (ctx.c[1] == ple::kPleEos || c2 < 0 || c2 == ple::kPleEos) ? ple::kPleEos : c2;
            int64_t rows[16];
            ple::rows_for(ctx, E.heads, rows);
            float* pe = hp + (int64_t)t * kE;
            for (int h = 0; h < ple::kHeads; ++h) {
                const off_t o = (off_t)(E.ple_off + (uint64_t)rows[h] * (uint64_t)prb);
                const ssize_t got = pread(E.ple_fd, raw, (size_t)prb, o);
                if (got != prb) {
                    std::printf("PLE pread failed: %zd\n", (ssize_t)got);
                    bad.store(true, std::memory_order_relaxed);
                    return;
                }
                gx::dequant_row(pty, raw, pe + (size_t)h * ple::kHeadDim, ple::kHeadDim);
            }
        }
    };
    const int nth = (n >= 64) ? pf_fill_threads() : 1;
    if (nth <= 1 || nth > n) {
        work(0, n);
    } else {
        std::vector<std::thread> th((size_t)nth);
        for (int i = 0; i < nth; ++i)
            th[(size_t)i] = std::thread(work, (int)((int64_t)n * i / nth),
                                        (int)((int64_t)n * (i + 1) / nth));
        for (int i = 0; i < nth; ++i) th[(size_t)i].join();
    }
    return !bad.load();
}


// 45.7k: PLE chunk loader.  The old path issued n*16 unsorted preads (65,536 for a
// 4K chunk) although the same history rows repeat heavily -- measured 5,525 unique
// rows for Q2_0 4K real prose -- and it read them one 90-byte IQ4_NL row at a time
// from an exfat volume over NVMe.  This loader gathers (row -> destination slots),
// sorts by row, dedups, then reads each unique row ONCE in ascending offset order,
// dequantises it once and scatters 640 B to every slot that wants it.  Reads go
// through a MAP_SHARED view of ple/g7.bin when one is available (GX_PF_PLE_NOMAP=1
// forces pread), and the whole thing is bit-exact against the unsorted path because
// the dequant is per-row and the destination slot is unchanged.
// GX_PF_PLE_UNSORTED=1 restores the old path; GX_PF_PLE_THREADS sets readers.
static const uint8_t* pf_ple_view(Engine& E, size_t* bytes) {
    static const uint8_t* s_base = nullptr;
    static size_t s_bytes = 0;
    static int s_fd = -1;
    if (s_base && s_fd != E.ple_fd) {
        (void)munmap((void*)s_base, s_bytes);
        s_base = nullptr;
        s_bytes = 0;
        s_fd = -1;
    }
    if (!s_base && !pf_env_on("GX_PF_PLE_NOMAP") && E.ple_fd >= 0) {
        struct stat st;
        if (fstat(E.ple_fd, &st) == 0 && st.st_size > 0) {
            void* p = mmap(nullptr, (size_t)st.st_size, PROT_READ, MAP_SHARED, E.ple_fd, 0);
            if (p != MAP_FAILED) {
                s_base = (const uint8_t*)p;
                s_bytes = (size_t)st.st_size;
                s_fd = E.ple_fd;
                madvise(p, (size_t)st.st_size, MADV_RANDOM);
                std::printf("prefill PLE: mmap view %zu B (ascending unique-row reads)\n", s_bytes);
            }
        }
    }
    *bytes = s_bytes;
    return s_base;
}

static int pf_ple_readers() {
    const int cli = gx::cli_threads();
    static const int env_v = []() {
        const char* e = std::getenv("GX_PF_PLE_THREADS");
        return (e && *e) ? std::atoi(e) : 0;
    }();
    int v = (env_v > 0) ? env_v : ((cli > 0) ? cli : gx::host_logical_cpus());
    if (v < 1) v = 1;
    if (v > 64) v = 64;
    return v;
}

static bool pf_fill_host(Engine& E, PfRun& R, const int64_t* toks, int n, int slot,
                         int64_t base, float* dst_hs = nullptr, float* dst_hp = nullptr,
                         bool do_hs = true, bool do_hp = true,
                         const gx::vis::VisPrefillView* vis_view = nullptr,
                         int32_t tok_pos0 = 0) {
    if (do_hs && do_hp && pf_env_on("GX_PF_PLE_UNSORTED") && !dst_hs && !dst_hp)
        return pf_fill_host_unsorted(E, R, toks, n, slot, base, vis_view, tok_pos0);
    float* hs = dst_hs ? dst_hs : R.hs[slot];
    float* hp = dst_hp ? dst_hp : R.hp[slot];
    const int64_t rb = gx::row_bytes(E.tok_emb.type, kEmbd);
    const int64_t nslot = (int64_t)n * ple::kHeads;

    if (do_hp && nslot >= (1ll << 24)) {
        std::printf("PLE nslot overflow: %lld\n", (long long)nslot);
        return false;
    }
    const bool has_vis = (do_hs && vis_view != nullptr && vis_view->has_images());
    if (has_vis && vis_view->emb_dim != 0 && vis_view->emb_dim != kEmbd) {
        std::printf("prefill: vis_view emb_dim mismatch (%d vs kEmbd=%d)\n",
                    vis_view->emb_dim, kEmbd);
        return false;
    }
    // phase 1 (Wave 3A / A-20 + §50.5 Wave 2e packed uint64_t keys): parallel token emb dequant and/or PLE plan.
    std::vector<uint64_t> keys(do_hp ? (size_t)nslot : 0u);
    std::atomic<bool> emb_bad(false);
    auto emb_work = [&](int t0, int t1) {
        for (int t = t0; t < t1; ++t) {
            if (emb_bad.load(std::memory_order_relaxed)) return;
            const int64_t tok = toks[t];
            if (do_hs) {
                float* e = hs + (int64_t)t * kEmbd;
                const int32_t vis_row = has_vis ? vis_view->find_emb_row(tok_pos0 + t) : -1;
                if (vis_row >= 0) {
                    if (tok != gx::vis::kTokImagePad) {
                        if (!emb_bad.exchange(true, std::memory_order_relaxed)) {
                            std::printf("prefill: vis_view span mismatch at logical pos %d "
                                        "(tok=%lld, expected %d)\n",
                                        tok_pos0 + t, (long long)tok, (int)gx::vis::kTokImagePad);
                        }
                        return;
                    }
                    std::memcpy(e, vis_view->emb_f32 + (size_t)vis_row * (size_t)kEmbd,
                                (size_t)kEmbd * sizeof(float));
                } else {
                    gx::dequant_row(E.tok_emb.type, E.tok_emb.p + tok * rb, e, kEmbd);
                }
            }
            if (do_hp) {
                const int64_t nh = base + (int64_t)t + 1;
                const int64_t c1 = (nh >= 2) ? E.hist[(size_t)(nh - 2)] : -1;
                const int64_t c2 = (nh >= 3) ? E.hist[(size_t)(nh - 3)] : -1;
                ple::Ctx ctx(tok);
                ctx.c[1] = (c1 < 0 || c1 == ple::kPleEos) ? ple::kPleEos : c1;
                ctx.c[2] = (ctx.c[1] == ple::kPleEos || c2 < 0 || c2 == ple::kPleEos) ? ple::kPleEos : c2;
                int64_t rows[16];
                ple::rows_for(ctx, E.heads, rows);
                const size_t base_s = (size_t)t * ple::kHeads;
                for (int h = 0; h < ple::kHeads; ++h) {
                    const uint64_t sc = (uint64_t)(base_s + (size_t)h);
                    keys[base_s + (size_t)h] = ((uint64_t)rows[h] << 24) | sc;
                }
            }
        }
    };
    const int nth_emb = (n >= 512) ? std::min(8, n / 256) : 1;
    if (nth_emb <= 1) {
        emb_work(0, n);
    } else {
        std::vector<std::thread> eth((size_t)nth_emb);
        for (int i = 0; i < nth_emb; ++i)
            eth[(size_t)i] = std::thread(emb_work, (int)((int64_t)n * i / nth_emb),
                                         (int)((int64_t)n * (i + 1) / nth_emb));
        for (int i = 0; i < nth_emb; ++i) eth[(size_t)i].join();
    }
    if (emb_bad.load(std::memory_order_relaxed)) return false;
    if (!do_hp) return true;

    // phase 2 (§50.5 Wave 2e): 4-thread parallel sort+merge on packed (row<<24)|slot (100% bit-exact order)
    if (nslot >= 32768) {
        const size_t N = (size_t)nslot;
        const size_t m1 = N / 4, m2 = N / 2, m3 = (3 * N) / 4;
        std::thread t1([&]() { std::sort(keys.begin() + m1, keys.begin() + m2); });
        std::thread t2([&]() { std::sort(keys.begin() + m2, keys.begin() + m3); });
        std::thread t3([&]() { std::sort(keys.begin() + m3, keys.end()); });
        std::sort(keys.begin(), keys.begin() + m1);
        t1.join(); t2.join(); t3.join();
        std::vector<uint64_t> tmp(N);
        std::thread tm([&]() {
            std::merge(keys.begin() + m2, keys.begin() + m3,
                       keys.begin() + m3, keys.end(), tmp.begin() + m2);
        });
        std::merge(keys.begin(), keys.begin() + m1,
                   keys.begin() + m1, keys.begin() + m2, tmp.begin());
        tm.join();
        std::merge(tmp.begin(), tmp.begin() + m2,
                   tmp.begin() + m2, tmp.end(), keys.begin());
    } else {
        std::sort(keys.begin(), keys.end());
    }
    std::vector<int64_t> urow;
    std::vector<size_t> ubeg;
    urow.reserve((size_t)nslot);
    ubeg.reserve((size_t)nslot + 1);
    for (int64_t i = 0; i < nslot; ++i) {
        const int64_t r = (int64_t)(keys[(size_t)i] >> 24);
        if (urow.empty() || urow.back() != r) {
            urow.push_back(r);
            ubeg.push_back((size_t)i);
        }
    }
    ubeg.push_back((size_t)nslot);

    // phase 3: read each unique row once (ascending offsets, contiguous slices) and scatter
    std::atomic<bool> bad(false);
    const int nu = (int)urow.size();
#if !defined(__HIP_DEVICE_COMPILE__) && defined(__linux__)
    const int uring_mode = gx::ple_uring::ple_iouring_mode(gx::ActiveSpec::kPleUringCount);
    if (uring_mode > 0 && E.ple_fd >= 0 && nu > 0) {
        auto& pool = gx::ple_uring::pool();
        std::lock_guard<std::mutex> lk(pool.mu);
        const int want_rings = std::min<int>(
            gx::ple_uring::Pool::kMaxRings,
            std::max<int>(1, (uring_mode > 1) ? uring_mode : 4));
        const int qd = gx::ple_uring::ple_iouring_qd();
        const int nr = std::min<int>(want_rings, (nu >= 64) ? want_rings : 1);
        bool rings_ok = true;
        const int prb_u = E.ple_row_bytes;
        const uint32_t pty_u = E.ple_type;
        for (int i = 0; i < nr; ++i) {
            if (!pool.rings[i].init(qd, (size_t)prb_u)) { rings_ok = false; break; }
        }
        if (rings_ok) {
            if (!pool.announced) {
                pool.announced = true;
                std::printf("prefill PLE: io_uring async (%d rings x QD=%d = %d in-flight)\n",
                            nr, qd, nr * qd);
            }
            auto ur_work = [&](int ri, int u0, int u1) {
                float head[ple::kHeadDim];
                bool ok = pool.rings[ri].read_range(
                    E.ple_fd, (uint64_t)E.ple_off, (size_t)prb_u, urow.data(), u0, u1,
                    [&](int u, const uint8_t* raw) {
                        gx::dequant_row(pty_u, raw, head, ple::kHeadDim);
                        for (size_t j = ubeg[(size_t)u]; j < ubeg[(size_t)u + 1]; ++j) {
                            const int32_t sc = (int32_t)(keys[j] & 0xFFFFFFu);
                            const int t = sc / ple::kHeads;
                            const int h = sc - t * ple::kHeads;
                            std::memcpy(hp + (int64_t)t * kE + (size_t)h * ple::kHeadDim, head,
                                        sizeof(float) * (size_t)ple::kHeadDim);
                        }
                    });
                if (!ok) bad.store(true, std::memory_order_relaxed);
            };
            if (nr <= 1) {
                ur_work(0, 0, nu);
            } else {
                std::vector<std::thread> th((size_t)nr);
                for (int i = 0; i < nr; ++i)
                    th[(size_t)i] = std::thread(ur_work, i, (int)((int64_t)nu * i / nr),
                                                (int)((int64_t)nu * (i + 1) / nr));
                for (int i = 0; i < nr; ++i) th[(size_t)i].join();
            }
            return !bad.load();
        }
    }
#endif
    size_t view_bytes = 0;
    const uint8_t* view = pf_ple_view(E, &view_bytes);
    const int nth = std::min(nu, (nu >= 64) ? pf_ple_readers() : 1);
    const int prb = E.ple_row_bytes;
    const uint32_t pty = E.ple_type;
    if (prb <= 0 || prb > 512) { std::printf("PLE bad row_bytes %d\n", prb); return false; }
    auto work = [&](int u0, int u1) {
        uint8_t raw[512];
        float head[ple::kHeadDim];
        for (int u = u0; u < u1; ++u) {
            if (bad.load(std::memory_order_relaxed)) return;
            const int64_t row = urow[(size_t)u];
            const off_t o = (off_t)(E.ple_off + (uint64_t)row * (uint64_t)prb);
            if (view) {
                const size_t fo = (size_t)E.ple_off + (size_t)row * (size_t)prb;
                if (fo + (size_t)prb > view_bytes) {
                    std::printf("PLE mmap out of range: row %lld off %zu/%zu\n", (long long)row, fo, view_bytes);
                    bad.store(true, std::memory_order_relaxed);
                    return;
                }
                std::memcpy(raw, view + fo, (size_t)prb);
            } else {
                const ssize_t got = pread(E.ple_fd, raw, (size_t)prb, o);
                if (got != prb) {
                    std::printf("PLE pread failed: %zd\n", (ssize_t)got);
                    bad.store(true, std::memory_order_relaxed);
                    return;
                }
            }
            gx::dequant_row(pty, raw, head, ple::kHeadDim);
            for (size_t j = ubeg[(size_t)u]; j < ubeg[(size_t)u + 1]; ++j) {
                const int32_t sc = (int32_t)(keys[j] & 0xFFFFFFu);
                const int t = sc / ple::kHeads;
                const int h = sc - t * ple::kHeads;
                std::memcpy(hp + (int64_t)t * kE + (size_t)h * ple::kHeadDim, head,
                            sizeof(float) * (size_t)ple::kHeadDim);
            }
        }
    };
    if (nth <= 1 || nth > nu) {
        work(0, nu);
    } else {
        std::vector<std::thread> th((size_t)nth);
        for (int i = 0; i < nth; ++i)
            th[(size_t)i] = std::thread(work, (int)((int64_t)nu * i / nth),
                                        (int)((int64_t)nu * (i + 1) / nth));
        for (int i = 0; i < nth; ++i) th[(size_t)i].join();
    }
    return !bad.load();
}

// ---------------------------------------------------------------- one chunk
// 45.7l: 2-card data-parallel QSA indexer.  Card 0 owns the first ceil(ns/2) tokens of every
// sub-block, card 1 the rest; after the selector both cards exchange the ~1.0 MiB isel slices
// (kIdxW = 2051 ints/token) plus the insel counts with full-duplex hipMemcpyPeerAsync, then both
// run the attention on all ns tokens.  Zero numerical change: the indexer is 4 Q heads x 1 shared
// K head, so the two cards' score/select results are bit-identical to the unsplit run.
static bool pfc_qsa_dp(Engine& E, PfRun& R, const Args A[2], int L, int nt, int pos0) {
    const int sub = R.Q[0].sub_cap > 0 ? R.Q[0].sub_cap : kSub;
    for (int r = 0; r < 2; ++r) {   // pre both ranks (projections, RoPE, KV append)
        g_pf_lay = &E.c[r].lay_h[(size_t)L];
        if (!pfc_qsa_pre(R, r, A[r], nt, pos0, E.st[r])) return false;
    }
    const bool dp_unspilled = pf_kv_pager_unspilled(A[0], 0, pos0 + nt) &&
                              pf_kv_pager_unspilled(A[1], 1, pos0 + nt);
    const bool hoist_pair12 = (gx::ActiveSpec::kGqaRatio == 12) &&
                              (A[0].kv_i8 == 1) && dp_unspilled &&
                              !pf_env_on("GX_PF_QSA_OLD") && !pf_lo_on() &&
                              ((gx_s503::s503_mask() & 2) != 0) &&
                              (R.Q[0].pair_uid != nullptr) && (R.Q[1].pair_uid != nullptr) &&
                              (nt <= R.Q[0].pair_cap) && (nt <= R.Q[1].pair_cap);
    for (int sb = 0; sb < nt; sb += sub) {
        const int ns = (nt - sb) < sub ? (nt - sb) : sub;
        const int pos = pos0 + sb;
        const int ns0 = (ns + 1) / 2;
        const int ns1 = ns - ns0;
        g_pf_lay = &E.c[0].lay_h[(size_t)L];
        if (!pfc_qsa_sub_idx(R, 0, A[0], nt, sb, ns, pos, 0, ns0, E.st[0])) return false;
        g_pf_lay = &E.c[1].lay_h[(size_t)L];
        if (!pfc_qsa_sub_idx(R, 1, A[1], nt, sb, ns, pos, ns0, ns1, E.st[1])) return false;
        if (ns1 > 0) {
            // Host barrier (cross-device events are not ordered reliably on this rig), then all
            // four peer copies are issued before the second barrier so both directions overlap.
            for (int r = 0; r < 2; ++r) {
                GXH(hipSetDevice(E.c[r].dev));
                GXH(hipStreamSynchronize(E.st[r]));
            }
            const double tp2p0 = pf_now();
            GXH(hipSetDevice(E.c[0].dev));
            GXH(hipMemcpyPeerAsync(R.C[0].isel + (int64_t)(sb + ns0) * kIdxW, E.c[0].dev,
                                   R.C[1].isel + (int64_t)(sb + ns0) * kIdxW, E.c[1].dev,
                                   (size_t)ns1 * kIdxW * 4, E.st[0]));
            GXH(hipMemcpyPeerAsync(R.C[0].insel + (sb + ns0), E.c[0].dev,
                                   R.C[1].insel + (sb + ns0), E.c[1].dev, (size_t)ns1 * 4,
                                   E.st[0]));
            GXH(hipSetDevice(E.c[1].dev));
            GXH(hipMemcpyPeerAsync(R.C[1].isel + (int64_t)sb * kIdxW, E.c[1].dev,
                                   R.C[0].isel + (int64_t)sb * kIdxW, E.c[0].dev,
                                   (size_t)ns0 * kIdxW * 4, E.st[1]));
            GXH(hipMemcpyPeerAsync(R.C[1].insel + sb, E.c[1].dev, R.C[0].insel + sb, E.c[0].dev,
                                   (size_t)ns0 * 4, E.st[1]));
            for (int r = 0; r < 2; ++r) {
                GXH(hipSetDevice(E.c[r].dev));
                GXH(hipStreamSynchronize(E.st[r]));
            }
            pf_w_set(6, (pf_now() - tp2p0) * 1000.0);   // idx_p2p: isel/insel exchange
        }
        if (!hoist_pair12) {
            const bool dp_spilled =
                (A[0].kv_page_slot != nullptr) &&
                ((pos + ns) > (A[0].kv_pager.vram_pages * 8) || kv_pager_has_spilled(0) ||
                 kv_pager_has_spilled(1));
            if (dp_spilled) {
                hipStream_t st[2] = {E.st[0], E.st[1]};
                __half* xhp[2] = {nullptr, nullptr};
                bool ns_used[2] = {false, false};
                if (!pfc_qsa_sub_attn_paged_ranks(R, 0, 2, A, st, sb, ns, pos, pos0, nt, xhp,
                                                  ns_used))
                    return false;
            } else {
                for (int r = 0; r < 2; ++r) {   // attention on all ns tokens, both cards
                    g_pf_lay = &E.c[r].lay_h[(size_t)L];
                    if (!pfc_qsa_sub_attn(R, r, A[r], sb, ns, pos, E.st[r], nullptr, nullptr, pos0, nt))
                        return false;
                }
            }
        }
    }
    if (hoist_pair12) {
        // §50.5 Wave 2b: single full-chunk QSA launch (1024 pairs vs 4x256 -> eliminates 33%->6% tail waste!)
        for (int r = 0; r < 2; ++r) {
            g_pf_lay = &E.c[r].lay_h[(size_t)L];
            if (!pfc_qsa_sub_attn(R, r, A[r], 0, nt, pos0, E.st[r], nullptr, nullptr, pos0, nt))
                return false;
        }
    }
    for (int r = 0; r < 2; ++r) {
        g_pf_lay = &E.c[r].lay_h[(size_t)L];
        if (!pfc_qsa_post(R, r, A[r], nt, E.st[r])) return false;
    }
    return true;
}

// Wave 3E + Stage 6.5: RAII double-buffered tiled pinned host DMA pipe for --cpu-moe-cold
// (0 extra VRAM, 0 cross-thread HIP API calls, capped at 128 MiB/slot -> reclaims ~2.65 GiB DDR5
// on UD-Q6_K_XL while keeping IQ3_S on exact 1-tile behavior).
struct PfPinDmaPipe {
    struct CardWorker {
        std::mutex mu;
        std::condition_variable cv;
        std::thread th;
        void* dst = nullptr;
        const void* src = nullptr;
        size_t nb = 0;
        int layer = -1;
        int hs0 = 0;
        int cnt = 0;
        bool has_job = false;
        bool stop = false;
    };
    Engine& E;
    PfRun& R;
    int NL = 0;
    gx::nvw4_pf::PfT4StreamSession* t4_sess = nullptr;
    bool active[2] = {false, false};
    bool pin_busy[2][2] = {{false, false}, {false, false}};
    uint32_t next_sl[2] = {0u, 0u};
    bool pend_valid[2] = {false, false};
    int pend_L[2] = {-1, -1};
    int pend_hs0[2] = {0, 0};
    int pend_cnt[2] = {0, 0};
    int pend_sl[2] = {0, 0};
    CardWorker w[2];

    PfPinDmaPipe(Engine& e, PfRun& r, int nl,
                 gx::nvw4_pf::PfT4StreamSession* t4s = nullptr)
        : E(e), R(r), NL(nl), t4_sess(t4s) {
        for (int c = 0; c < gx::ActiveSpec::kTP; ++c) {
            active[c] = (R.dma_buf[c] != nullptr && R.dma_pin[c][0] != nullptr &&
                         R.dma_pin[c][1] != nullptr && R.dma_pin_bytes[c] > 0u &&
                         (g_pf_cpu_host[c] != nullptr || g_pf_mmap_on[c]));
            if (!active[c]) continue;
            w[c].th = std::thread([this, c]() {
                CardWorker& cw = w[c];
                for (;;) {
                    void* d = nullptr;
                    const void* s = nullptr;
                    size_t n = 0;
                    int lay_j = -1;
                    int hs0_j = 0;
                    int cnt_j = 0;
                    {
                        std::unique_lock<std::mutex> lk(cw.mu);
                        cw.cv.wait(lk, [&]() { return cw.has_job || cw.stop; });
                        if (!cw.has_job && cw.stop) break;
                        d = cw.dst;
                        s = cw.src;
                        n = cw.nb;
                        lay_j = cw.layer;
                        hs0_j = cw.hs0;
                        cnt_j = cw.cnt;
                    }
                    if (t4_sess && t4_sess->layer_defers_t4(c, lay_j)) {
                        if (d && lay_j >= 0 && cnt_j > 0) {
                            const uint16_t* sge = g_pf_mmap_slot_ge[c]
                                                      ? (g_pf_mmap_slot_ge[c] +
                                                         (size_t)lay_j * gx::ActiveSpec::kLocExp)
                                                      : nullptr;
                            t4_sess->pack_t3_compact_slice(E, c, lay_j, d, hs0_j, cnt_j,
                                                           g_pf_mmap_on[c], g_pf_mmap_lay[lay_j],
                                                           sge, g_pf_cpu_host[c], g_pf_host_off[c],
                                                           pf_mmap_pack_threads());
                        }
                    } else if (g_pf_mmap_on[c]) {
                        if (d && lay_j >= 0 && cnt_j > 0)
                            pf_pack_mmap_slice(E, c, lay_j, d, hs0_j, cnt_j);
                    } else if (d && s && n > 0) {
                        std::memcpy(d, s, n);
                    }
                    {
                        std::lock_guard<std::mutex> lk(cw.mu);
                        cw.has_job = false;
                    }
                    cw.cv.notify_one();
                }
            });
        }
        for (int c = 0; c < gx::ActiveSpec::kTP; ++c) kick_layer(c, 0);
    }

    ~PfPinDmaPipe() {
        for (int c = 0; c < gx::ActiveSpec::kTP; ++c) {
            if (!active[c]) continue;
            {
                std::lock_guard<std::mutex> lk(w[c].mu);
                w[c].stop = true;
            }
            w[c].cv.notify_one();
            if (w[c].th.joinable()) w[c].th.join();
        }
    }

    void drain_worker_for_borrow(int c) {
        if (!active[c]) return;
        std::unique_lock<std::mutex> lk(w[c].mu);
        w[c].cv.wait(lk, [&]() { return !w[c].has_job; });
        pend_valid[c] = false;
    }

    int acquire_pin_slot(int c) {
        const int sl = (int)(next_sl[c] & 1u);
        ++next_sl[c];
        if (pin_busy[c][sl]) {
            (void)hipSetDevice(E.c[c].dev);
            (void)hipEventSynchronize(R.dma_pin_done[c][sl]);
            pin_busy[c][sl] = false;
        }
        return sl;
    }

    void release_pin_slot_on_stream(int c, int sl) {
        GXH(hipEventRecord(R.dma_pin_done[c][sl], R.dma_st[c]));
        pin_busy[c][sl] = true;
    }

    int tile_exps(int c, int L) const {
        if (L < 0 || L >= NL || L >= 64) return 0;
        const gx::tp2::LayerAddr& LH = E.c[c].lay_h[(size_t)L];
        const int64_t st = LH.ex_gb + LH.ex_ub + LH.ex_db;
        const int nhl = (t4_sess && t4_sess->layer_defers_t4(c, L))
                            ? t4_sess->t3_count(c, L)
                            : g_pf_nhost_l[c][L];
        if (nhl <= 0 || st <= 0) return 0;
        const int max_e = (int)(R.dma_pin_bytes[c] / (size_t)st);
        return std::min(nhl, std::max(1, max_e));
    }

    void kick_slice(int c, int L, int hs0) {
        if (!active[c] || L < 0 || L >= NL || L >= 64) return;
        const gx::tp2::LayerAddr& LH = E.c[c].lay_h[(size_t)L];
        const int64_t st = LH.ex_gb + LH.ex_ub + LH.ex_db;
        const bool defer_t4 = (t4_sess && t4_sess->layer_defers_t4(c, L));
        const int nhl = defer_t4 ? t4_sess->t3_count(c, L) : g_pf_nhost_l[c][L];
        if (nhl <= 0 || st <= 0 || hs0 < 0 || hs0 >= nhl) return;
        const int cnt = std::min(nhl - hs0, tile_exps(c, L));
        const size_t nb = (size_t)cnt * (size_t)st;
        if ((!defer_t4 && (size_t)(hs0 + cnt) * (size_t)st > R.dma_bytes[c]) ||
            nb > R.dma_pin_bytes[c]) return;
        const int sl = (int)(next_sl[c] & 1u);
        ++next_sl[c];
        if (pin_busy[c][sl]) {
            (void)hipSetDevice(E.c[c].dev);
            (void)hipEventSynchronize(R.dma_pin_done[c][sl]);
            pin_busy[c][sl] = false;
        }
        const uint8_t* esrc = (g_pf_mmap_on[c] || defer_t4)
                                  ? nullptr
                                  : ((const uint8_t*)g_pf_cpu_host[c] +
                                     (g_pf_host_off[c] ? g_pf_host_off[c][L] : 0) +
                                     (size_t)hs0 * (size_t)st);
        {
            std::unique_lock<std::mutex> lk(w[c].mu);
            w[c].cv.wait(lk, [&]() { return !w[c].has_job; });
            w[c].dst = R.dma_pin[c][sl];
            w[c].src = esrc;
            w[c].nb = nb;
            w[c].layer = L;
            w[c].hs0 = hs0;
            w[c].cnt = cnt;
            w[c].has_job = true;
        }
        pend_L[c] = L;
        pend_hs0[c] = hs0;
        pend_cnt[c] = cnt;
        pend_sl[c] = sl;
        pend_valid[c] = true;
        w[c].cv.notify_one();
    }

    void kick_layer(int c, int L) { kick_slice(c, L, 0); }

    bool wait_slice(int c, int L, int hs0, int& out_cnt, int& out_sl) {
        if (!active[c]) return false;
        if (!pend_valid[c] || pend_L[c] != L || pend_hs0[c] != hs0) {
            // Drain any stale job before kicking requested slice.
            if (pend_valid[c]) {
                std::unique_lock<std::mutex> lk(w[c].mu);
                w[c].cv.wait(lk, [&]() { return !w[c].has_job; });
                pend_valid[c] = false;
            }
            kick_slice(c, L, hs0);
            if (!pend_valid[c]) return false;
        }
        {
            std::unique_lock<std::mutex> lk(w[c].mu);
            w[c].cv.wait(lk, [&]() { return !w[c].has_job; });
        }
        out_cnt = pend_cnt[c];
        out_sl = pend_sl[c];
        pend_valid[c] = false;
        return true;
    }

    // Emit one pre-packed pinned tile to R.dma_buf[c] + hs_done * st, kicking the next tile
    // (or next layer Tile 0) immediately. Records R.dma_ready[c] once hs_done reaches nhl.
    bool emit_next_tile(int c, int L, int& hs_done, int nhl, int64_t st, size_t dchk,
                        bool wait_dma_free, bool wait_l3_ar, int ar_l3_slot) {
        if (!active[c] || hs_done >= nhl || nhl <= 0 || st <= 0) return false;
        if (t4_sess && t4_sess->layer_defers_t4(c, L)) {
            const int total_t3 = t4_sess->t3_count(c, L);
            if (total_t3 <= 0) {
                hs_done = nhl;
                if (t4_sess->use_p2p(c) && L + 1 < NL) kick_layer(c, L + 1);
                return false;
            }
            int cnt = 0, sl = 0;
            if (!wait_slice(c, L, hs_done, cnt, sl)) return false;
            GXH(hipSetDevice(E.c[c].dev));
            if (wait_dma_free && R.dma_free[c]) {
                GXH(hipStreamWaitEvent(R.dma_st[c], R.dma_free[c], 0));
                t4_sess->set_dma_free_waited(c, L);
            }
            if constexpr (gx::ActiveSpec::kTP > 1) {
                if (wait_l3_ar) {
                    GXH(hipStreamWaitEvent(R.dma_st[c], R.ar_done[ar_l3_slot][c], 0));
                    GXH(hipStreamWaitEvent(R.dma_st[c], R.ar_done[ar_l3_slot][1 - c], 0));
                }
            }
            if (!t4_sess->emit_t3_runs_h2d(c, L, hs_done, cnt, st, dchk,
                                           R.dma_pin[c][sl], R.dma_buf[c], R.dma_st[c])) {
                return false;
            }
            GXH(hipEventRecord(R.dma_pin_done[c][sl], R.dma_st[c]));
            pin_busy[c][sl] = true;
            hs_done += cnt;
            if (hs_done < total_t3) {
                kick_slice(c, L, hs_done);
            } else {
                hs_done = nhl;
                if (t4_sess->use_p2p(c) && L + 1 < NL) kick_layer(c, L + 1);
            }
            return true;
        }
        int cnt = 0, sl = 0;
        if (!wait_slice(c, L, hs_done, cnt, sl)) return false;
        const size_t dst_off = (size_t)hs_done * (size_t)st;
        const size_t len = (size_t)cnt * (size_t)st;
        GXH(hipSetDevice(E.c[c].dev));
        if (wait_dma_free && R.dma_free[c])
            GXH(hipStreamWaitEvent(R.dma_st[c], R.dma_free[c], 0));
        if constexpr (gx::ActiveSpec::kTP > 1) {
            if (wait_l3_ar) {
                GXH(hipStreamWaitEvent(R.dma_st[c], R.ar_done[ar_l3_slot][c], 0));
                GXH(hipStreamWaitEvent(R.dma_st[c], R.ar_done[ar_l3_slot][1 - c], 0));
            }
        }
        const uint8_t* src_p = (const uint8_t*)R.dma_pin[c][sl];
        uint8_t* dst_p = (uint8_t*)R.dma_buf[c] + dst_off;
        if (dchk > 0 && len > dchk) {
            for (size_t off = 0; off < len; off += dchk) {
                const size_t lb = (len - off < dchk) ? (len - off) : dchk;
                GXH(hipMemcpyAsync(dst_p + off, src_p + off, lb, hipMemcpyHostToDevice, R.dma_st[c]));
            }
        } else {
            GXH(hipMemcpyAsync(dst_p, src_p, len, hipMemcpyHostToDevice, R.dma_st[c]));
        }
        GXH(hipEventRecord(R.dma_pin_done[c][sl], R.dma_st[c]));
        pin_busy[c][sl] = true;
        hs_done += cnt;
        if (hs_done < nhl) {
            kick_slice(c, L, hs_done);
        } else {
            GXH(hipEventRecord(R.dma_ready[c], R.dma_st[c]));
            if (L + 1 < NL) kick_layer(c, L + 1);
        }
        return true;
    }
};

static bool pf_chunk_one(Engine& E, PfRun& R, const int64_t* toks, int nt, int pos0, int slot,
                         const gx::vis::VisPrefillView* vis_view = nullptr) {
    (void)toks;
    (void)vis_view;
    const int NL = g_nlayers;
    gx::nvw4_pf::PfT4StreamSession t4_sess;
    t4_sess.init(E, R, NL, g_pf_nhost_l, g_pf_mmap_on, g_pf_cpu_host,
                 pf_env_on("GX_PF_DMA_CHECK"), pos0, nt);
    PfPinDmaPipe pin_pipe(E, R, NL, t4_sess.active() ? &t4_sess : nullptr);
    for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
        GXH(hipSetDevice(E.c[r].dev));
        GXH(hipMemcpyAsync(R.C[r].mixed, R.hs[slot], (size_t)nt * kE * 4, hipMemcpyHostToDevice,
                           E.st[r]));
        gx_s503::k_s503_embed_bcast4<kE, kHc>
            <<<dim3(((kE >> 2) + 255) / 256, (unsigned)nt), 256, 0, E.st[r]>>>(
                R.C[r].mixed, R.C[r].R, nt);
        GXH(hipMemcpyAsync(R.C[r].attn, R.hp[slot], (size_t)nt * kE * 4, hipMemcpyHostToDevice,
                           E.st[r]));
    }
    R.ar_slot = 0;
    for (int sl = 0; sl < 4; ++sl) {
        R.ar_read_valid[sl][0] = R.ar_read_valid[sl][1] = false;
    }
    PFDBG("chunk pos %d T %d\n", pos0, nt);
    for (int L = 0; L < NL; ++L) {
        if (g_pf_df2_tap.dst) {
            GXH(hipSetDevice(E.c[0].dev));
            pf_df2_tap_at_entry(R.C[0].R, pos0, nt, L, E.st[0]);
        }
        // 44.48 / Wave 3E / Stage 6.5: kick Tile 0 of this layer's host-expert staging copy on
        // the DMA stream before attention; any remaining tiles stream during/after attention!
        int chunk_hs_done[2] = {0, 0};
        int chunk_nhl[2] = {0, 0};
        int64_t chunk_st[2] = {0, 0};
        for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
            const gx::tp2::LayerAddr& LH = E.c[r].lay_h[(size_t)L];
            const int64_t st = LH.ex_gb + LH.ex_ub + LH.ex_db;
            const int nhl = (L < 64) ? g_pf_nhost_l[r][L] : 0;
            chunk_nhl[r] = nhl;
            chunk_st[r] = st;
            if (!R.dma_buf[r] || nhl <= 0 || st <= 0) { chunk_hs_done[r] = nhl; continue; }
            const size_t nb = (size_t)nhl * (size_t)st;
            if (pin_pipe.active[r] && (nb <= R.dma_bytes[r])) {
                pin_pipe.emit_next_tile(r, L, chunk_hs_done[r], nhl, st, 0u,
                                        /*wait_dma_free=*/true, /*wait_l3_ar=*/false, 0);
            } else {
                if (nb > R.dma_bytes[r]) {
                    std::printf("prefill: card %d FATAL: layer %d DMA size %zu B exceeds R.dma_bytes %zu B\n",
                                r, L, nb, R.dma_bytes[r]);
                    return false;
                }
                GXH(hipSetDevice(E.c[r].dev));
                if (R.dma_free[r]) GXH(hipStreamWaitEvent(R.dma_st[r], R.dma_free[r], 0));
                static std::vector<uint8_t> mmap_fb[2];
                const void* dma_src = nullptr;
                if (g_pf_mmap_on[r]) {
                    GXH(hipStreamSynchronize(R.dma_st[r]));
                    if (mmap_fb[r].size() < nb) mmap_fb[r].resize(nb);
                    pf_pack_mmap_layer(E, r, L, mmap_fb[r].data(), nhl);
                    dma_src = mmap_fb[r].data();
                } else {
                    const uint8_t* esrc = g_pf_cpu_host[r]
                                              ? ((const uint8_t*)g_pf_cpu_host[r] +
                                                 (g_pf_host_off[r] ? g_pf_host_off[r][L] : 0))
                                              : (const uint8_t*)LH.ex_host;
                    dma_src = (const void*)esrc;
                }
                GXH(hipMemcpyAsync(R.dma_buf[r], dma_src, nb, hipMemcpyHostToDevice, R.dma_st[r]));
                GXH(hipEventRecord(R.dma_ready[r], R.dma_st[r]));
                chunk_hs_done[r] = nhl;
                if (pf_env_on("GX_PF_DMA_SYNC")) GXH(hipStreamSynchronize(R.dma_st[r]));
            }
        }
        // ---- attention half
        // 45.7l: QSA's indexer (4 Q heads x 1 shared K head) is *supposed* to be identical on both
        // cards, so the 2-card DP path splits each sub-block's tokens 50/50 and exchanges only the
        // winning (isel, insel) slices.  Measured at Q2_0 4K that is NOT bit-exact against the
        // single-card path (4K sha 75bdaec1 vs 5f78dd7c), so DP stays OPT-IN (GX_PF_IDX_DP=1) and
        // the shipped default keeps the certified whole-stage-per-card path.
        Args Aa[2];
        for (int r = 0; r < gx::ActiveSpec::kTP; ++r) Aa[r] = pf_slice_args(E.c[r].P, L);
        const bool qsa_dp = (gx::ActiveSpec::kTP > 1) && (L % 4) == 3 && nt >= 2 && pf_env_on("GX_PF_IDX_DP") &&
                            !pf_env_on("GX_PF_IDX_NO_DP") &&
                            Aa[0].idx_on != 0 && Aa[0].idx_pool != nullptr &&
                            Aa[0].idx_dead != nullptr && Aa[0].idx_tail != nullptr &&
                            Aa[1].idx_on != 0 && Aa[1].idx_pool != nullptr &&
                            Aa[1].idx_dead != nullptr && Aa[1].idx_tail != nullptr;
        for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
            GXH(hipSetDevice(E.c[r].dev));
            const Args A = Aa[r];
            g_pf_lay = &E.c[r].lay_h[(size_t)L];
            hipStream_t s = E.st[r];
            pf_t_begin(r, s);
            if (L == 1 && !pfc_ple_stage(R, r, A, nt, s)) return false;
            if (!pfc_hc_read(R, r, A, 0, nt, s)) return false;
            if (r == 0 && g_pf_df2_tap.dst && g_pf_df2_tap.block_input)
                pf_df2_tap_mixed_at_entry(R.C[0].mixed, pos0, nt, L, s);
            if (!((gx_w6d::w6d_mask() & 2) != 0 && R.C[r].xh_src == R.C[r].mixed && R.C[r].xh_n == (int64_t)nt * kE)) { if (!pfc_cast(R.C[r].mixed, R.C[r].xh, (int64_t)nt * kE, s)) return false; }
            pf_t_end(1, r, s);
            if ((L % 4) == 3) {
                if (!qsa_dp) {   // 45.7l: the DP arm runs after this loop, both cards interleaved
                    pf_t_begin(r, s);
                    if (!pfc_qsa_stage(R, r, A, nt, pos0, s)) return false;
                    pf_t_end(3, r, s);
                }
            } else {
                pf_t_begin(r, s);
                if (!pfc_gdn_stage(R, r, A, nt, s)) return false;
                pf_t_end(4, r, s);
            }
        }
        // 45.7l diagnostic (GX_PF_IDX_CHECK=1, once, first QSA layer): the DP path is only sound if
        // both cards' indexers agree block-for-block, so prove it on the non-DP path by comparing
        // the same sub-block's winning index list on card 0 against card 1.
        if constexpr (gx::ActiveSpec::kTP > 1)
        if (!qsa_dp && (L == 3 || L == gx::ActiveSpec::kLayers - 1) && (pos0 + nt > kIdxW) && pf_env_on("GX_PF_IDX_CHECK")) {
            static int idx_chk_mask = 0;
            const int bit = (L == 3) ? 1 : 2;
            if ((idx_chk_mask & bit) == 0) {
                idx_chk_mask |= bit;
                const bool idx_ready = Aa[0].idx_on != 0 && Aa[0].idx_pool != nullptr &&
                                       Aa[1].idx_on != 0 && Aa[1].idx_pool != nullptr;
                if (!idx_ready) {
                    std::printf("prefill[IDX CHECK] L %d pos0 %d skipped: --qsa-indexer is OFF "
                                "(pass --qsa-indexer 1)\n", L, pos0);
                    std::fflush(stdout);
                } else {
                    // Token t has n_kv = pos0 + t + 1; sparse selection activates when pos0 + t >= kIdxW.
                    const int t0 = (pos0 < kIdxW) ? (kIdxW - pos0) : 0;
                    const int nrem = nt - t0;
                    const int nchk = (nrem < 256) ? nrem : 256;
                    const size_t nb = (size_t)nchk * kIdxW * sizeof(int);
                    const size_t nnb = (size_t)nchk * sizeof(int);
                    int *h0 = nullptr, *h1 = nullptr, *n0 = nullptr, *n1 = nullptr;
                    const bool ok_a =
                        hipHostMalloc(&h0, nb, hipHostMallocDefault) == hipSuccess &&
                        hipHostMalloc(&h1, nb, hipHostMallocDefault) == hipSuccess &&
                        hipHostMalloc(&n0, nnb, hipHostMallocDefault) == hipSuccess &&
                        hipHostMalloc(&n1, nnb, hipHostMallocDefault) == hipSuccess;
                    if (ok_a) {
                        for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
                            GXH(hipSetDevice(E.c[r].dev));
                            GXH(hipStreamSynchronize(E.st[r]));
                            GXH(hipMemcpy(r ? h1 : h0, R.C[r].isel + (size_t)t0 * kIdxW, nb,
                                          hipMemcpyDeviceToHost));
                            GXH(hipMemcpy(r ? n1 : n0, R.C[r].insel + t0, nnb,
                                          hipMemcpyDeviceToHost));
                        }
                        int64_t ndiff = 0, idiff = 0, active = 0;
                        int first = -1;
                        for (int t = 0; t < nchk; ++t) {
                            if (n0[t] != n1[t]) { ++ndiff; if (first < 0) first = t; continue; }
                            const int ns = n0[t];
                            if (ns > 0) ++active;
                            for (int k = 0; k < ns && k < kIdxW; ++k) {
                                const size_t off = (size_t)t * kIdxW + (size_t)k;
                                if (h0[off] != h1[off]) {
                                    if (first < 0) first = t;
                                    ++idiff;
                                    break;
                                }
                            }
                        }
                        std::printf("prefill[IDX CHECK] L %d pos0 %d t0 %d tokens %d active %lld: "
                                    "insel_diff %lld isel_diff %lld first_tok %d\n",
                                    L, pos0, t0, nchk, (long long)active, (long long)ndiff,
                                    (long long)idiff, (first >= 0) ? (t0 + first) : -1);
                        std::fflush(stdout);
                    }
                    if (h0) (void)hipHostFree(h0);
                    if (h1) (void)hipHostFree(h1);
                    if (n0) (void)hipHostFree(n0);
                    if (n1) (void)hipHostFree(n1);
                }
            }
        }
        if constexpr (gx::ActiveSpec::kTP > 1)
        if (qsa_dp) {
            g_pf_lay = &E.c[0].lay_h[(size_t)L];
            GXH(hipSetDevice(E.c[0].dev));
            pf_t_begin(0, E.st[0]);
            if (!pfc_qsa_dp(E, R, Aa, L, nt, pos0)) return false;
            GXH(hipSetDevice(E.c[0].dev));
            pf_t_end(3, 0, E.st[0]);
        }
        pf_dbg_sync(E);
        pf_t_ar_begin();
        if (!pfc_ar(E, R, nt)) return false;
        pf_t_ar_end();
        pf_dbg_sync(E);
        const auto& L0_c1 = E.c[0].lay_h[(size_t)L];
        const bool hc_ok_c1 = (L0_c1.hcd8[1].q != nullptr && L0_c1.hcu8[1].q != nullptr) ||
                              (E.c[0].P.hc_quant == 8 && L0_c1.hc_down[1] != nullptr && L0_c1.hc_up[1] != nullptr);
        const bool fuse_c1 = ((gx_s503::s503_mask() & 1) != 0) &&
                             !pf_lo_on() && !pf_f32_on() && hc_ok_c1;
        if (!fuse_c1) {
            for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
                GXH(hipSetDevice(E.c[r].dev));
                pf_t_hw_begin();
                pfc_hc_write(R.C[r], nt, E.st[r]);
                pf_t_hw_end();
            }
        }
        // Stage 6.5: drain any remaining tiled cold-expert H2D slices (overlapped with attention!).
        while (chunk_hs_done[0] < chunk_nhl[0] ||
               (gx::ActiveSpec::kTP > 1 && chunk_hs_done[1] < chunk_nhl[1])) {
            for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
                if (chunk_hs_done[r] < chunk_nhl[r]) {
                    pin_pipe.emit_next_tile(r, L, chunk_hs_done[r], chunk_nhl[r], chunk_st[r], 0u,
                                            /*wait_dma_free=*/false, /*wait_l3_ar=*/false, 0);
                }
            }
        }
        if (t4_sess.layer_defers_t4_any(L) && !t4_sess.filter_active()) {
            if (!t4_sess.stream_t4_both(E, R, pin_pipe, L, /*use_ecnt_filter=*/false, 0u))
                return false;
        }
        if (pf_env_on("GX_PF_DMA_CHECK") && L < 3) {
            for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
                if (!R.dma_buf[r] || chunk_nhl[r] <= 0 || chunk_st[r] <= 0) continue;
                const size_t nb = (size_t)chunk_nhl[r] * (size_t)chunk_st[r];
                GXH(hipSetDevice(E.c[r].dev));
                GXH(hipStreamSynchronize(R.dma_st[r]));
                std::vector<uint8_t> back(nb), ref(nb);
                GXH(hipMemcpy(back.data(), R.dma_buf[r], nb, hipMemcpyDeviceToHost));
                if (g_pf_mmap_on[r]) {
                    pf_pack_mmap_layer(E, r, L, ref.data(), chunk_nhl[r]);
                } else {
                    const uint8_t* esrc = g_pf_cpu_host[r]
                                              ? ((const uint8_t*)g_pf_cpu_host[r] +
                                                 (g_pf_host_off[r] ? g_pf_host_off[r][L] : 0))
                                              : (const uint8_t*)E.c[r].lay_h[(size_t)L].ex_host;
                    std::memcpy(ref.data(), esrc, nb);
                }
                size_t bad = 0;
                for (size_t i = 0; i < nb; ++i) if (back[i] != ref[i]) ++bad;
                std::printf("prefill: dma check L=%d r=%d nb=%zu mismatches=%zu\n", L, r, nb, bad);
            }
        }
        if (pf_env_on("GX_PF_DMA_SYNC")) {
            for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
                if (R.dma_buf[r] && chunk_nhl[r] > 0) {
                    GXH(hipSetDevice(E.c[r].dev));
                    GXH(hipStreamSynchronize(R.dma_st[r]));
                }
            }
        }
        // ---- FFN half
        if (t4_sess.layer_defers_t4_any(L) && t4_sess.filter_active()) {
            for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
                GXH(hipSetDevice(E.c[r].dev));
                const Args A = pf_slice_args(E.c[r].P, L);
                g_pf_lay = &E.c[r].lay_h[(size_t)L];
                hipStream_t s = E.st[r];
                pf_t_begin(r, s);
                if (!pfc_hc_read(R, r, A, 1, nt, s,
                                 fuse_c1 ? R.C[r].bo : nullptr, nullptr,
                                 fuse_c1 ? R.C[r].inj : nullptr, nullptr)) return false;
                if (!((gx_w6d::w6d_mask() & 2) != 0 && R.C[r].xh_src == R.C[r].mixed && R.C[r].xh_n == (int64_t)nt * kE)) { if (!pfc_cast(R.C[r].mixed, R.C[r].xh, (int64_t)nt * kE, s)) return false; }
                pf_t_end(1, r, s);
                pf_t_begin(r, s);
                const bool df = t4_sess.layer_defers_t4(r, L);
                if (!pfc_moe_stage_pre(R, r, A, nt, s, L,
                                       df ? t4_sess.ecnt_pin_ptr(r) : nullptr,
                                       df ? t4_sess.ecnt_ev(r) : nullptr)) return false;
                pf_t_end(5, r, s);
            }
            if (!t4_sess.stream_t4_both(E, R, pin_pipe, L, /*use_ecnt_filter=*/true, 0u))
                return false;
            for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
                GXH(hipSetDevice(E.c[r].dev));
                const Args A = pf_slice_args(E.c[r].P, L);
                g_pf_lay = &E.c[r].lay_h[(size_t)L];
                hipStream_t s = E.st[r];
                pf_t_begin(r, s);
                if (!pfc_moe_stage_post(R, r, A, nt, s, R.dma_buf[r] != nullptr, L)) return false;
                pf_t_end(5, r, s);
            }
        } else {
            for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
                GXH(hipSetDevice(E.c[r].dev));
                const Args A = pf_slice_args(E.c[r].P, L);
                g_pf_lay = &E.c[r].lay_h[(size_t)L];
                hipStream_t s = E.st[r];
                pf_t_begin(r, s);
                if (!pfc_hc_read(R, r, A, 1, nt, s,
                                 fuse_c1 ? R.C[r].bo : nullptr, nullptr,
                                 fuse_c1 ? R.C[r].inj : nullptr, nullptr)) return false;
                if (!((gx_w6d::w6d_mask() & 2) != 0 && R.C[r].xh_src == R.C[r].mixed && R.C[r].xh_n == (int64_t)nt * kE)) { if (!pfc_cast(R.C[r].mixed, R.C[r].xh, (int64_t)nt * kE, s)) return false; }
                pf_t_end(1, r, s);
                pf_t_begin(r, s);
                if (!pfc_moe_stage(R, r, A, nt, s, R.dma_buf[r] != nullptr, L)) return false;
                pf_t_end(5, r, s);
            }
        }
        pf_dbg_sync(E);
        pf_t_ar_begin();
        if (!pfc_ar(E, R, nt)) return false;
        pf_t_ar_end();
        pf_dbg_sync(E);
        for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
            GXH(hipSetDevice(E.c[r].dev));
            pf_t_hw_begin();
            pfc_hc_write(R.C[r], nt, E.st[r]);
            pf_t_hw_end();
        }
    }
    {
        const double ts0 = pf_now();
        for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
            GXH(hipSetDevice(E.c[r].dev));
            GXH(hipStreamSynchronize(E.st[r]));
            if (R.dma_st[r]) GXH(hipStreamSynchronize(R.dma_st[r]));
        }
        pf_w_set(4, (pf_now() - ts0) * 1000.0);
    }
    int* ep = g_err_pin();
    for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
        GXH(hipSetDevice(E.c[r].dev));
        GXH(hipMemcpy(ep + r, E.c[r].P.errflag, 4, hipMemcpyDeviceToHost));
    }
    const int err = ep[0] + ((gx::ActiveSpec::kTP > 1) ? ep[1] : 0);
    if (err) {
        std::printf("!! prefill chunk: peer error flag %d\n", err);
        return false;
    }
    return true;
}


// ---------------------------------------------------------------- 45.6c layer-major driver
// Pick (and lazily allocate) the largest window that fits both cards.  Returns 0 when chunk-major
// must be used (small prompt, opt-out, hook/calibration taps active, or no size fits).
static int pf_lm_ensure(Engine& E, PfRun& R, int n, int Ccap) {
    if (n <= Ccap) return 0;
    // OPT-IN (GX_PF_LM=1).  The layer-major path is bit-exact with chunk-major (4K sha16
    // 5f78dd7c2a820d14 with W=2048 and W=4095, 34K sha16 836dd87146b91df3 with W=16384) and it
    // does collapse the routed MoE to one pass per layer, but its host fill is currently ~6.7x the
    // chunk-major rate at 4K (1.28 vs 0.19 ms/token, GX_PF_WALL fill_host 5257.8 vs 794.8 ms), so
    // 4K wall regresses 2200 -> 6810 ms.  Chunk-major therefore stays the default; enable with
    // GX_PF_LM=1 (window size GX_PF_LM_W, capped by free VRAM) once the fill is fixed.
    const char* lme = std::getenv("GX_PF_LM");
    const bool lm_req = lme ? (lme[0] != '0' && lme[0] != '\0')
                            : (((gx_w6d4::w6d4_mask() & 16) != 0) && n >= 4096);
    if (!lm_req) return 0;
    if (pf_env_on("GX_PF_NO_LM")) return 0;
    if (g_pf_chunk_hook || g_pf_cal || g_pf_bal_tap) return 0;
    if (pf_env_on("GX_PF_MOE_SCALAR") || pf_env_on("GX_PF_MOE_V2")) return 0;
    int Wenv = (g_pf_nhost[0] > 120) ? 32768 : 16384;
    if (const char* e = getenv("GX_PF_LM_W")) {
        const int v = std::atoi(e);
        if (v > 0) Wenv = v;
    }
    int Wmax = Wenv;
    if (Wmax > n) Wmax = n;
    if (Wmax < Ccap) Wmax = Ccap;
    if (R.Lm.W > 0 && R.Lm.C == Ccap && R.Lm.W >= Wmax) return Wmax;
    const int devs[2] = {E.c[0].dev, (gx::ActiveSpec::kTP > 1) ? E.c[1].dev : E.c[0].dev};
    const int cands[6] = {Wmax, (Wmax / Ccap) * Ccap, 16384, 12288, 8192, 4096};
    const size_t cur_lm_b = (R.Lm.W > 0)
        ? ((size_t)R.Lm.W * kLmTokB_s + (size_t)R.Lm.C * kLmArB_s)
        : 0u;
    int best_W = 0;
    for (int i = 0; i < 6; ++i) {
        const int W = cands[i];
        if (W <= 0 || W > Wmax || W < Ccap) continue;
        bool dup = false;
        for (int j = 0; j < i; ++j) {
            if (cands[j] == W) dup = true;
        }
        if (dup) continue;
        if (pf_lm_fits(devs, W, Ccap, cur_lm_b)) {
            best_W = W;
            break;
        }
    }
    if (R.Lm.W > 0 && R.Lm.C == Ccap && best_W <= R.Lm.W) {
        return R.Lm.W;
    }
    if (R.Lm.W > 0) {
        for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
            GXH(hipSetDevice(E.c[r].dev));
            pf_lm_free(R.Lm, r);
        }
    }
    for (int i = 0; i < 6; ++i) {
        const int W = cands[i];
        if (W <= 0 || W > Wmax || W < Ccap) continue;
        bool dup = false;
        for (int j = 0; j < i; ++j) {
            if (cands[j] == W) dup = true;
        }
        if (dup) continue;
        if (!pf_lm_fits(devs, W, Ccap)) continue;
        if (!pf_lm_alloc(R.Lm, W, Ccap, devs)) {
            (void)hipGetLastError();
            for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
                (void)hipSetDevice(devs[r]);
                pf_lm_free(R.Lm, r);
            }
            continue;
        }
        std::printf("prefill: layer-major window W=%d tokens (Cint %d, %.1f MiB/card window state)\n",
                    W, Ccap, ((double)W * (double)kLmTokB_s + (double)Ccap * (double)kLmArB_s) / 1048576.0);
        std::fflush(stdout);
        return W;
    }
    {
        size_t f0 = 0, t0 = 0, f1 = 0, t1 = 0;
        (void)hipSetDevice(E.c[0].dev);
        (void)hipMemGetInfo(&f0, &t0);
        if constexpr (gx::ActiveSpec::kTP > 1) {
            (void)hipSetDevice(E.c[1].dev);
            (void)hipMemGetInfo(&f1, &t1);
        }
        const int Wmin = (Ccap > 4096) ? Ccap : 4096;
        const double ar_mib = (double)Ccap * (double)kLmArB_s / 1048576.0;
        const double hr_mib = (double)pf_vram_headroom_bytes() / 1048576.0;
        std::printf("prefill: LM skipped (free0=%.0f free1=%.0f MiB, min_need=%.0f MiB [W=%d], max_need=%.0f MiB [W=%d])\n",
                    (double)f0 / 1048576.0, (double)f1 / 1048576.0,
                    (double)Wmin * (double)kLmTokB_s / 1048576.0 + ar_mib + hr_mib, Wmin,
                    (double)Wmax * (double)kLmTokB_s / 1048576.0 + ar_mib + hr_mib, Wmax);
    }
    return 0;
}

static bool pf_lm_run(Engine& E, PfRun& R, const int64_t* toks, int n, int Ccap, int pos0,
                      float* pre_hs = nullptr, float* pre_hp = nullptr, int cur_wslot = -1,
                      const std::atomic<int>* hp_ready = nullptr,
                      const std::atomic<bool>* hp_bad = nullptr,
                      const gx::vis::VisPrefillView* vis_view = nullptr) {
    const int W = R.Lm.W;
    const int S = (n + Ccap - 1) / Ccap;
    const int NL = g_nlayers;
    float* win_hs = pre_hs ? pre_hs : R.Lm.hs_win;
    float* win_hp = pre_hp ? pre_hp : R.Lm.hp_win;
    // 1) host fill over the ENTIRE window (skipped when caller pre-filled asynchronously!)
    if (!pre_hs) {
        const int64_t bh = (int64_t)E.hist.size();
        for (int t = 0; t < n; ++t) E.hist.push_back(toks[t]);
        const double tf0 = pf_now();
        const bool fok = pf_fill_host(E, R, toks, n, 0, bh, win_hs, win_hp,
                                      /*do_hs=*/true, /*do_hp=*/true, vis_view, pos0);
        pf_w_set(0, (pf_now() - tf0) * 1000.0);
        if (!fok) {
            std::printf("prefill: layer-major host fill failed\n");
            return false;
        }
    }
    // 2) H2D the whole window residual (exact FP32, same bytes chunk-major would copy per chunk)
    {
        const double tx0 = pf_now();
        for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
            GXH(hipSetDevice(E.c[r].dev));
            GXH(hipMemcpyAsync(R.Lm.ffn_sh[r], win_hs, (size_t)n * kE * 4, hipMemcpyHostToDevice,
                               E.st[r]));
            gx_s503::k_s503_embed_bcast4<kE, kHc>
                <<<dim3(((kE >> 2) + 255) / 256, (unsigned)n), 256, 0, E.st[r]>>>(
                    R.Lm.ffn_sh[r], R.Lm.R_win[r], n);
            if (NL <= 1 && cur_wslot >= 0 && R.Lm.h2d_done[cur_wslot][r]) {
                GXH(hipEventRecord(R.Lm.h2d_done[cur_wslot][r], E.st[r]));
            }
        }
        pf_w_set(2, (pf_now() - tx0) * 1000.0);
    }
    R.ar_slot = 0;
    for (int sl = 0; sl < 4; ++sl) {
        R.ar_read_valid[sl][0] = R.ar_read_valid[sl][1] = false;
    }
    float* orig_R[2] = {R.C[0].R, R.C[1].R};
    float* orig_bo[2] = {R.C[0].bo, R.C[1].bo};
    uint16_t* orig_bo16[2] = {R.C[0].bo_bf16, R.C[1].bo_bf16};
    float* orig_bnc[2] = {R.C[0].bounce, R.C[1].bounce};
    uint16_t* orig_bnc16[2] = {R.C[0].bounce_bf16, R.C[1].bounce_bf16};
    float* orig_inj[2] = {R.C[0].inj, R.C[1].inj};
    struct LmRGuard {
        PfRun& R;
        float* oR[2];
        float* oBo[2];
        uint16_t* oBo16[2];
        float* oBnc[2];
        uint16_t* oBnc16[2];
        float* oInj[2];
        ~LmRGuard() {
            for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
                if (R.dev[r] >= 0 && R.ar_st[r]) {
                    (void)hipSetDevice(R.dev[r]);
                    (void)hipStreamSynchronize(R.ar_st[r]);
                }
                R.C[r].R = oR[r];
                R.C[r].bo = oBo[r];
                R.C[r].bo_bf16 = oBo16[r];
                R.C[r].bounce = oBnc[r];
                R.C[r].bounce_bf16 = oBnc16[r];
                R.C[r].inj = oInj[r];
            }
        }
    } lm_r_guard{R,
                 {orig_R[0], orig_R[1]},
                 {orig_bo[0], orig_bo[1]},
                 {orig_bo16[0], orig_bo16[1]},
                 {orig_bnc[0], orig_bnc[1]},
                 {orig_bnc16[0], orig_bnc16[1]},
                 {orig_inj[0], orig_inj[1]}};

    float* bo_s[4][2] = {{orig_bo[0], orig_bo[1]}, {R.Lm.bo1[0], R.Lm.bo1[1]},
                         {R.Lm.bo2[0], R.Lm.bo2[1]}, {R.Lm.bo3[0], R.Lm.bo3[1]}};
    uint16_t* bo16_s[4][2] = {{orig_bo16[0], orig_bo16[1]}, {R.Lm.bo_bf16_1[0], R.Lm.bo_bf16_1[1]},
                              {R.Lm.bo_bf16_2[0], R.Lm.bo_bf16_2[1]}, {R.Lm.bo_bf16_3[0], R.Lm.bo_bf16_3[1]}};
    float* bnc_s[4][2] = {{orig_bnc[0], orig_bnc[1]}, {R.Lm.bounce1[0], R.Lm.bounce1[1]},
                          {R.Lm.bounce2[0], R.Lm.bounce2[1]}, {R.Lm.bounce3[0], R.Lm.bounce3[1]}};
    uint16_t* bnc16_s[4][2] = {{orig_bnc16[0], orig_bnc16[1]}, {R.Lm.bounce_bf16_1[0], R.Lm.bounce_bf16_1[1]},
                               {R.Lm.bounce_bf16_2[0], R.Lm.bounce_bf16_2[1]}, {R.Lm.bounce_bf16_3[0], R.Lm.bounce_bf16_3[1]}};
    float* inj_s[2][2] = {{orig_inj[0], orig_inj[1]}, {R.Lm.inj1[0], R.Lm.inj1[1]}};
    const bool ovl_ar = (gx::ActiveSpec::kTP > 1) && (S >= 2) && pf_ar_event_on() && !pf_t_on() &&
                        !pf_env_on("GX_PF_DBG_SYNC");
    const bool s503_hc_ok = ((gx_s503::s503_mask() & 1) != 0) && !pf_lo_on() && !pf_f32_on() &&
                            !pf_env_on("GX_PF_AR32") && !pf_env_on("GX_PF_AR8");
    const bool fuse_l3_l1 = ovl_ar && ((gx_w6d4::w6d4_mask() & 16) != 0) &&
                            R.Lm.bo2[0] != nullptr && R.Lm.bo3[0] != nullptr;
    const bool fuse_tp1_l3_l1 = (gx::ActiveSpec::kTP == 1) && s503_hc_ok;
    gx::nvw4_pf::PfT4StreamSession t4_sess;
    t4_sess.init(E, R, NL, g_pf_nhost_l, g_pf_mmap_on, g_pf_cpu_host,
                 pf_env_on("GX_PF_DMA_CHECK"), pos0, n);
    PfPinDmaPipe pin_pipe(E, R, NL, t4_sess.active() ? &t4_sess : nullptr);
    auto pf_dma_chunk_bytes = []() -> size_t {
        static const size_t cb = []() -> size_t {
            const char* e = std::getenv("GX_PF_DMA_CHUNK_MB");
            const int mb = e ? std::atoi(e) : 4;
            return (mb > 0) ? ((size_t)mb << 20) : 0u;
        }();
        return cb;
    };
    auto pf_dma_pace_on = []() -> bool {
        static const bool on = []() -> bool {
            const char* e = std::getenv("GX_PF_DMA_PACE");
            return !(e && e[0] == '0');
        }();
        return on;
    };
    auto l3_combine_post = [&](int moff, int mnt, int fsl) {
        const bool fuse_bf = ((gx_s503::s503_mask() & 16) != 0) &&
                             !pf_env_on("GX_PF_AR32") && !pf_env_on("GX_PF_AR8");
        for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
            GXH(hipSetDevice(E.c[r].dev));
            hipStream_t s2 = E.st[r];
            pf_t_begin(r, s2);
            if ((gx_s503::s503_mask() & 16) != 0) {
                gx_s503::k_s503_moe_combine_bf16_v4<kE>
                    <<<dim3(((kE >> 2) + 255) / 256, (unsigned)mnt), 256, 0, s2>>>(
                        R.Lm.routed[r] + (int64_t)moff * kE, R.Lm.ffn_sh[r] + (int64_t)moff * kE,
                        R.Lm.ffn_shg[r] + moff, bo_s[fsl][r],
                        fuse_bf ? bo16_s[fsl][r] : nullptr, mnt,
                        kPfRoutedInvScale, gx::tp2::kShScale, g_pf_routed_wb,
                        pf_max_on() ? R.C[r].dbgmax : nullptr);
            } else {
                k_pfc_moe_combine_i32<<<gx::tp2::grd(mnt * kE, 256), 256, 0, s2>>>(
                    R.Lm.routed[r] + (int64_t)moff * kE, R.Lm.ffn_sh[r] + (int64_t)moff * kE,
                    R.Lm.ffn_shg[r] + moff, bo_s[fsl][r], mnt * kE, mnt, g_pf_routed_wb,
                    pf_max_on() ? R.C[r].dbgmax : nullptr);
            }
            pf_t_end(5, r, s2);
        }
        pfc_ar_post(E, R, mnt, fsl, bo_s[fsl], bo16_s[fsl], bnc_s[fsl], bnc16_s[fsl], fuse_bf);
    };

    for (int L = 0; L < NL; ++L) {
        if (g_pf_df2_tap.dst && !((fuse_l3_l1 || fuse_tp1_l3_l1) && L > 0)) {
            GXH(hipSetDevice(E.c[0].dev));
            pf_df2_tap_at_entry(R.Lm.R_win[0], pos0, n, L, E.st[0]);
        }
        // §50.4 Ckpt 1.5b: issue L-1 FFN AR (s=0, slot 2) BEFORE R.dma_st[r] cold-expert H2D so
        // s=0's unoverlapped FFN AR (~0.8 ms) runs first on an idle SDMA0 instead of stalling
        // 8-14 ms behind a monolithic 100-266 MB expert copy; chunk R.dma_st[r] in 4 MiB slices
        // so interleaved s=1..3 FFN/Attn ARs on R.ar_st[r] never hit an unpreemptible SDMA wall.
        if (fuse_l3_l1 && L > 0) {
            const int nt0 = (n < Ccap) ? n : Ccap;
            l3_combine_post(0, nt0, 2);
        }
        // L0: stage this layer's host-resident experts ONCE for the whole window
        // §50.4 Ckpt 1.5c: when ovl_ar && S >= 2, pace cold-expert H2D into S slices across
        // micro-chunks s=0..S-1, each waiting on the active FFN/Attn R.ar_done events so
        // R.dma_st[r] NEVER head-of-line blocks s=0..S-1 AR transfers on SDMA0!
        const size_t dchk = (gx::ActiveSpec::kTP > 1) ? pf_dma_chunk_bytes() : 0u;
        size_t dma_nb[2] = {0u, 0u};
        const void* dma_src_l[2] = {nullptr, nullptr};
        bool dma_pin_l[2] = {false, false};
        int lm_hs_done[2] = {0, 0};
        int lm_nhl[2] = {0, 0};
        int64_t lm_st[2] = {0, 0};
        bool any_tiled_lm = false;
        static std::vector<uint8_t> mmap_lm_fb[2];
        for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
            const gx::tp2::LayerAddr& LH = E.c[r].lay_h[(size_t)L];
            const int64_t st = LH.ex_gb + LH.ex_ub + LH.ex_db;
            const int nhl = (L < 64) ? g_pf_nhost_l[r][L] : 0;
            lm_nhl[r] = nhl;
            lm_st[r] = st;
            if (!R.dma_buf[r] || nhl <= 0 || st <= 0) { lm_hs_done[r] = nhl; continue; }
            const size_t nb = (size_t)nhl * (size_t)st;
            dma_nb[r] = nb;
            dma_pin_l[r] = pin_pipe.active[r] && (nb <= R.dma_bytes[r]);
            if (dma_pin_l[r]) {
                if (nb > R.dma_pin_bytes[r] || t4_sess.layer_defers_t4(r, L)) any_tiled_lm = true;
            } else if (g_pf_mmap_on[r]) {
                GXH(hipSetDevice(E.c[r].dev));
                GXH(hipStreamSynchronize(R.dma_st[r]));
                if (mmap_lm_fb[r].size() < nb) mmap_lm_fb[r].resize(nb);
                pf_pack_mmap_layer(E, r, L, mmap_lm_fb[r].data(), nhl);
                dma_src_l[r] = mmap_lm_fb[r].data();
            } else {
                const uint8_t* esrc = g_pf_cpu_host[r]
                                          ? ((const uint8_t*)g_pf_cpu_host[r] +
                                             (g_pf_host_off[r] ? g_pf_host_off[r][L] : 0))
                                          : (const uint8_t*)LH.ex_host;
                dma_src_l[r] = (const void*)esrc;
            }
        }
        const bool pace_dma = (!any_tiled_lm) && (gx::ActiveSpec::kTP > 1) && ovl_ar && (S >= 2) && pf_dma_pace_on();
        int lm_pin_sl[2] = {0, 0};
        if (!any_tiled_lm) {
            for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
                if (!dma_pin_l[r]) continue;
                int cnt = 0, sl = 0;
                if (pin_pipe.wait_slice(r, L, 0, cnt, sl)) {
                    dma_src_l[r] = R.dma_pin[r][sl];
                    lm_pin_sl[r] = sl;
                }
            }
        }
        auto emit_dma_range = [&](int r, size_t b0, size_t b1) {
            if (b1 <= b0) return;
            if (b1 > R.dma_bytes[r]) {
                std::printf("prefill: card %d FATAL: LM DMA range %zu B exceeds R.dma_bytes %zu B\n",
                            r, b1, R.dma_bytes[r]);
                return;
            }
            const size_t len = b1 - b0;
            if (dchk > 0 && len > dchk) {
                for (size_t off_b = b0; off_b < b1; off_b += dchk) {
                    const size_t len_b = (b1 - off_b < dchk) ? (b1 - off_b) : dchk;
                    GXH(hipMemcpyAsync((uint8_t*)R.dma_buf[r] + off_b,
                                       (const uint8_t*)dma_src_l[r] + off_b,
                                       len_b, hipMemcpyHostToDevice, R.dma_st[r]));
                }
            } else {
                GXH(hipMemcpyAsync((uint8_t*)R.dma_buf[r] + b0,
                                   (const uint8_t*)dma_src_l[r] + b0,
                                   len, hipMemcpyHostToDevice, R.dma_st[r]));
            }
        };
        if (any_tiled_lm) {
            for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
                if (dma_nb[r] == 0u) continue;
                if (dma_pin_l[r]) {
                    pin_pipe.emit_next_tile(r, L, lm_hs_done[r], lm_nhl[r], lm_st[r], dchk,
                                            /*wait_dma_free=*/true,
                                            /*wait_l3_ar=*/(fuse_l3_l1 && L > 0), 2);
                } else {
                    GXH(hipSetDevice(E.c[r].dev));
                    if (R.dma_free[r]) GXH(hipStreamWaitEvent(R.dma_st[r], R.dma_free[r], 0));
                    emit_dma_range(r, 0u, dma_nb[r]);
                    GXH(hipEventRecord(R.dma_ready[r], R.dma_st[r]));
                    lm_hs_done[r] = lm_nhl[r];
                }
            }
        } else if (!pace_dma) {
            for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
                if (dma_nb[r] == 0u) continue;
                GXH(hipSetDevice(E.c[r].dev));
                if (R.dma_free[r]) GXH(hipStreamWaitEvent(R.dma_st[r], R.dma_free[r], 0));
                if constexpr (gx::ActiveSpec::kTP > 1) {
                    if (fuse_l3_l1 && L > 0) {
                        GXH(hipStreamWaitEvent(R.dma_st[r], R.ar_done[2][r], 0));
                        GXH(hipStreamWaitEvent(R.dma_st[r], R.ar_done[2][1 - r], 0));
                    }
                }
                emit_dma_range(r, 0u, dma_nb[r]);
                GXH(hipEventRecord(R.dma_ready[r], R.dma_st[r]));
                lm_hs_done[r] = lm_nhl[r];
                if (dma_pin_l[r]) {
                    GXH(hipEventRecord(R.dma_pin_done[r][lm_pin_sl[r]], R.dma_st[r]));
                    pin_pipe.pin_busy[r][lm_pin_sl[r]] = true;
                }
            }
        }
        if (!any_tiled_lm && L + 1 < NL) {
            for (int r = 0; r < gx::ActiveSpec::kTP; ++r) pin_pipe.kick_layer(r, L + 1);
        }
        Args Aa[2];
        for (int r = 0; r < gx::ActiveSpec::kTP; ++r) Aa[r] = pf_slice_args(E.c[r].P, L);

        // Helper: finish attention AR + hc_write + FFN hc_read(1) + router/top10 + shared expert
        // for micro-chunk (moff, mnt) in AR slot `msl` (Wave 3A A-19 + overlapped AR).
        const auto& L0_lm = E.c[0].lay_h[(size_t)L];
        const bool hc_soa_0 = (L0_lm.hcd8[0].q != nullptr && L0_lm.hcu8[0].q != nullptr) ||
                              (Aa[0].hc_quant == 8 && L0_lm.hc_down[0] != nullptr && L0_lm.hc_up[0] != nullptr);
        const bool hc_soa_1 = (L0_lm.hcd8[1].q != nullptr && L0_lm.hcu8[1].q != nullptr) ||
                              (Aa[0].hc_quant == 8 && L0_lm.hc_down[1] != nullptr && L0_lm.hc_up[1] != nullptr);
        auto l1_finish_chunk = [&](int moff, int mnt, int msl) -> bool {
            const bool fuse_s1 = s503_hc_ok && hc_soa_1;
            if (ovl_ar && !fuse_s1) {
                pfc_ar_finish(E, R, mnt, msl, bo_s[msl], bnc_s[msl], bnc16_s[msl]);
            }
            for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
                GXH(hipSetDevice(E.c[r].dev));
                R.C[r].R = R.Lm.R_win[r] + (int64_t)moff * kDh;
                R.C[r].bo = bo_s[msl][r];
                R.C[r].bo_bf16 = bo16_s[msl][r];
                R.C[r].bounce = bnc_s[msl][r];
                R.C[r].bounce_bf16 = bnc16_s[msl][r];
                R.C[r].inj = inj_s[msl][r];
                if (!fuse_s1) {
                    pf_t_hw_begin();
                    if ((gx_w6d::w6d_mask() & 1) != 0) {
                        gx_w6d::k_w6d_hc_write_v4<kE, kHc><<<dim3(((kE >> 2) + 255) / 256, (unsigned)mnt), 256, 0, E.st[r]>>>(
                            R.C[r].R, bo_s[msl][r], inj_s[msl][r], mnt);
                    } else {
                        k_pfc_hc_write<<<gx::tp2::grd(mnt * kDh, 256), 256, 0, E.st[r]>>>(
                            R.C[r].R, bo_s[msl][r], inj_s[msl][r], (int64_t)mnt * kDh);
                    }
                    pf_t_hw_end();
                } else if (ovl_ar) {
                    GXH(hipStreamWaitEvent(E.st[r], R.ar_done[msl][1 - r], 0));
                    GXH(hipStreamWaitEvent(E.st[r], R.ar_done[msl][r], 0));
                }
            }
            for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
                GXH(hipSetDevice(E.c[r].dev));
                const Args A = Aa[r];
                g_pf_lay = &E.c[r].lay_h[(size_t)L];
                hipStream_t s2 = E.st[r];
                PfC& Cc = R.C[r];
                pf_t_begin(r, s2);
                __half* ffn_xh_dst = R.Lm.ffn_xh[r] + (int64_t)moff * kE;
                if (!pfc_hc_read(R, r, A, 1, mnt, s2,
                                 fuse_s1 ? bo_s[msl][r] : nullptr,
                                 (fuse_s1 && ovl_ar) ? bnc16_s[msl][r] : nullptr,
                                 fuse_s1 ? inj_s[msl][r] : nullptr,
                                 fuse_s1 ? ffn_xh_dst : nullptr)) return false;
                if (fuse_s1 && ovl_ar) {
                    GXH(hipEventRecord(R.ar_read[msl][r], s2));
                    R.ar_read_valid[msl][r] = true;
                }
                // A-19: save FFN-site HC inject for L3 hc_write (eliminates duplicate pfc_hc_read(1))
                GXH(hipMemcpyAsync(R.Lm.ffn_inj[r] + (int64_t)moff * kHc, Cc.inj,
                                   (size_t)mnt * kHc * sizeof(float), hipMemcpyDeviceToDevice, s2));
                if (!fuse_s1) {
                    if (!pfc_cast(Cc.mixed, ffn_xh_dst, (int64_t)mnt * kE, s2))
                        return false;
                }
                if (!pfc_gemm32(R, r, g_pf_lay->router8, Cc.mixed, gx::tp2::kExperts, kE, mnt, Cc.oh32, s2))
                    return false;
                if constexpr (kIs35B && gx::tp2::kExperts == 256 && kTK == 8) {
                    if ((gx_s503::s503_mask() & 16) != 0) {
                        gx_s503::k_s503_top8_w32<256, 8><<<(mnt + 7) / 8, 256, 0, s2>>>(
                            Cc.oh32, mnt,
                            R.Lm.Mo[r].ids + (int64_t)moff * kTK,
                            R.Lm.Mo[r].rw + (int64_t)moff * kTK);
                    } else {
                        k_pfc_top10<<<mnt, 256, 0, s2>>>(Cc.oh32, mnt,
                                                         R.Lm.Mo[r].ids + (int64_t)moff * kTK,
                                                         R.Lm.Mo[r].rw + (int64_t)moff * kTK);
                    }
                } else {
                    k_pfc_top10<<<mnt, 256, 0, s2>>>(Cc.oh32, mnt,
                                                     R.Lm.Mo[r].ids + (int64_t)moff * kTK,
                                                     R.Lm.Mo[r].rw + (int64_t)moff * kTK);
                }
                // A-19: run shared expert while Cc.mixed is already hot; store into Lm.ffn_sh/ffn_shg.
                if (!pfc_gemm32(R, r, g_pf_lay->shg8, Cc.mixed, kFF, kE, mnt, Cc.oh32, s2))
                    return false;
                if (!pfc_gemm32(R, r, g_pf_lay->shu8, Cc.mixed, kFF, kE, mnt,
                                Cc.oh32 + (int64_t)mnt * kFF, s2))
                    return false;
                const bool w6d_f16 = ((gx_w6d::w6d_mask() & 2) != 0) && !pf_lo_on() && !pf_f32_on();
                if ((gx_w6d4::w6d4_mask() & 2) != 0 && w6d_f16) {
                    gx_w6d4::k_w6d4_swiglu32_f16<<<gx::tp2::grd(mnt * kFF, 256), 256, 0, s2>>>(
                        Cc.oh32, Cc.oh32 + (int64_t)mnt * kFF, Cc.shh, Cc.xh, mnt * kFF);
                    Cc.xh_src = Cc.shh; Cc.xh_ptr = nullptr; Cc.xh_n = (int64_t)mnt * kFF;
                } else {
                    k_pfc_swiglu32<<<gx::tp2::grd(mnt * kFF, 256), 256, 0, s2>>>(
                        Cc.oh32, Cc.oh32 + (int64_t)mnt * kFF, Cc.shh, mnt * kFF);
                }
                if (!pfc_gemm32(R, r, g_pf_lay->shd8, Cc.shh, kE, kFF, mnt,
                                R.Lm.ffn_sh[r] + (int64_t)moff * kE, s2))
                    return false;
                if ((gx_s503::s503_mask() & 1) != 0 && !pf_f32_on() && !pf_lo_on()) {
                    gx_s503::k_s503_sh_gate_f16_w32<kE><<<(mnt + 7) / 8, 256, 0, s2>>>(
                        R.Lm.ffn_xh[r] + (int64_t)moff * kE, (const uint16_t*)g_pf_lay->sh_inp,
                        mnt, R.Lm.ffn_shg[r] + moff);
                } else {
                    k_pfc_sh_gate<<<mnt, 256, 0, s2>>>(Cc.mixed, g_pf_lay->sh_inp, mnt,
                                                       R.Lm.ffn_shg[r] + moff);
                }
                pf_t_end(5, r, s2);
            }
            return true;
        };

        auto l3_finish_early = [&](int moff, int mnt, int msl) {
            if (ovl_ar) {
                pfc_ar_finish(E, R, mnt, msl, bo_s[msl], bnc_s[msl], bnc16_s[msl]);
            }
            for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
                GXH(hipSetDevice(E.c[r].dev));
                pf_t_hw_begin();
                if ((gx_w6d::w6d_mask() & 1) != 0) {
                    gx_w6d::k_w6d_hc_write_v4<kE, kHc><<<dim3(((kE >> 2) + 255) / 256, (unsigned)mnt), 256, 0, E.st[r]>>>(
                        R.Lm.R_win[r] + (int64_t)moff * kDh, bo_s[msl][r],
                        R.Lm.ffn_inj[r] + (int64_t)moff * kHc, mnt);
                } else {
                    k_pfc_hc_write<<<gx::tp2::grd(mnt * kDh, 256), 256, 0, E.st[r]>>>(
                        R.Lm.R_win[r] + (int64_t)moff * kDh, bo_s[msl][r],
                        R.Lm.ffn_inj[r] + (int64_t)moff * kHc, (int64_t)mnt * kDh);
                }
                pf_t_hw_end();
            }
        };
        // L1 (Wave 6D.4: when fuse_l3_l1 && L > 0, fuses L-1 FFN AR+hc_write directly into L1;
        // s=0 l3_combine_post(0, nt0, 2) was already issued at the top of Layer L before R.dma_st.)
        const bool raw_r_tap = (g_pf_df2_tap.dst != nullptr && !g_pf_df2_tap.block_input);
        const bool fuse_s0_tp2 = fuse_l3_l1 && (L >= 2) && !raw_r_tap && s503_hc_ok && hc_soa_0;
        const bool fuse_s0_tp1 = fuse_tp1_l3_l1 && (L >= 2) && !raw_r_tap && hc_soa_0;
        for (int s = 0; s < S; ++s) {
            const int off = s * Ccap;
            const int nt = (n - off < Ccap) ? (n - off) : Ccap;
            const int pos = pos0 + off;
            const int sl = ovl_ar ? (s & 1) : 0;
            const int fsl = 2 + (s & 1);
            if (fuse_l3_l1 && L > 0) {
                if (s + 1 < S) {
                    const int noff = (s + 1) * Ccap;
                    const int nnt = (n - noff < Ccap) ? (n - noff) : Ccap;
                    l3_combine_post(noff, nnt, 2 + ((s + 1) & 1));
                }
                if (!fuse_s0_tp2) {
                    l3_finish_early(off, nt, fsl);
                    if (g_pf_df2_tap.dst) {
                        GXH(hipSetDevice(E.c[0].dev));
                        pf_df2_tap_at_entry(R.Lm.R_win[0] + (int64_t)off * kDh, pos, nt, L, E.st[0]);
                    }
                } else {
                    for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
                        GXH(hipSetDevice(E.c[r].dev));
                        GXH(hipStreamWaitEvent(E.st[r], R.ar_done[fsl][1 - r], 0));
                        GXH(hipStreamWaitEvent(E.st[r], R.ar_done[fsl][r], 0));
                    }
                }
            } else if (fuse_tp1_l3_l1 && L > 0) {
                GXH(hipSetDevice(E.c[0].dev));
                hipStream_t s2 = E.st[0];
                pf_t_begin(0, s2);
                if ((gx_s503::s503_mask() & 16) != 0) {
                    gx_s503::k_s503_moe_combine_bf16_v4<kE>
                        <<<dim3(((kE >> 2) + 255) / 256, (unsigned)nt), 256, 0, s2>>>(
                            R.Lm.routed[0] + (int64_t)off * kE, R.Lm.ffn_sh[0] + (int64_t)off * kE,
                            R.Lm.ffn_shg[0] + off, orig_bo[0], nullptr, nt,
                            kPfRoutedInvScale, gx::tp2::kShScale, g_pf_routed_wb,
                            pf_max_on() ? R.C[0].dbgmax : nullptr);
                } else {
                    k_pfc_moe_combine_i32<<<gx::tp2::grd(nt * kE, 256), 256, 0, s2>>>(
                        R.Lm.routed[0] + (int64_t)off * kE, R.Lm.ffn_sh[0] + (int64_t)off * kE,
                        R.Lm.ffn_shg[0] + off, orig_bo[0], nt * kE, nt, g_pf_routed_wb,
                        pf_max_on() ? R.C[0].dbgmax : nullptr);
                }
                pf_t_end(5, 0, s2);
                if (!fuse_s0_tp1) {
                    pf_t_hw_begin();
                    gx_w6d::k_w6d_hc_write_v4<kE, kHc><<<dim3(((kE >> 2) + 255) / 256, (unsigned)nt), 256, 0, s2>>>(
                        R.Lm.R_win[0] + (int64_t)off * kDh, orig_bo[0],
                        R.Lm.ffn_inj[0] + (int64_t)off * kHc, nt);
                    pf_t_hw_end();
                    if (g_pf_df2_tap.dst) {
                        pf_df2_tap_at_entry(R.Lm.R_win[0] + (int64_t)off * kDh, pos, nt, L, s2);
                    }
                }
            }
            if constexpr (gx::ActiveSpec::kTP > 1) {
                if (pace_dma) {
                    for (int r = 0; r < 2; ++r) {
                        const size_t nb = dma_nb[r];
                        if (nb == 0u) continue;
                        GXH(hipSetDevice(E.c[r].dev));
                        if (s == 0 && R.dma_free[r])
                            GXH(hipStreamWaitEvent(R.dma_st[r], R.dma_free[r], 0));
                        if (s > 0) {
                            const int asl = (s - 1) & 1;
                            GXH(hipStreamWaitEvent(R.dma_st[r], R.ar_done[asl][r], 0));
                            GXH(hipStreamWaitEvent(R.dma_st[r], R.ar_done[asl][1 - r], 0));
                        }
                        if (fuse_l3_l1 && L > 0 && s + 1 < S) {
                            const int nsl = 2 + ((s + 1) & 1);
                            GXH(hipStreamWaitEvent(R.dma_st[r], R.ar_done[nsl][r], 0));
                            GXH(hipStreamWaitEvent(R.dma_st[r], R.ar_done[nsl][1 - r], 0));
                        }
                        const size_t b0 = (s == 0) ? 0u : (((nb * (size_t)s) / (size_t)S) & ~(size_t)255u);
                        const size_t b1 = (s == S - 1) ? nb : (((nb * (size_t)(s + 1)) / (size_t)S) & ~(size_t)255u);
                        emit_dma_range(r, b0, b1);
                        if (s == S - 1) {
                            GXH(hipEventRecord(R.dma_ready[r], R.dma_st[r]));
                            lm_hs_done[r] = lm_nhl[r];
                            if (dma_pin_l[r]) {
                                GXH(hipEventRecord(R.dma_pin_done[r][lm_pin_sl[r]], R.dma_st[r]));
                                pin_pipe.pin_busy[r][lm_pin_sl[r]] = true;
                            }
                        }
                    }
                } else if (any_tiled_lm) {
                    // Advance 1 tiled cold-expert slice per attention micro-chunk so H2D overlaps L1.
                    for (int r = 0; r < 2; ++r) {
                        if (dma_pin_l[r] && lm_hs_done[r] < lm_nhl[r]) {
                            pin_pipe.emit_next_tile(r, L, lm_hs_done[r], lm_nhl[r], lm_st[r], dchk,
                                                    /*wait_dma_free=*/false, /*wait_l3_ar=*/false, 0);
                        }
                    }
                }
            }
            for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
                GXH(hipSetDevice(E.c[r].dev));
                R.C[r].R = R.Lm.R_win[r] + (int64_t)off * kDh;
                R.C[r].bo = bo_s[sl][r];
                R.C[r].bo_bf16 = bo16_s[sl][r];
                R.C[r].bounce = bnc_s[sl][r];
                R.C[r].bounce_bf16 = bnc16_s[sl][r];
                R.C[r].inj = inj_s[sl][r];
            }
            if (L == 1) {
                if (hp_ready) {
                    const double twp = pf_now();
                    const int need_tok = off + nt;
                    while (hp_ready->load(std::memory_order_acquire) < need_tok) {
                        if (hp_bad && hp_bad->load(std::memory_order_acquire)) return false;
                        std::this_thread::yield();
                    }
                    if (hp_bad && hp_bad->load(std::memory_order_acquire)) return false;
                    pf_w_set(0, (pf_now() - twp) * 1000.0);
                }
                for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
                    GXH(hipSetDevice(E.c[r].dev));
                    GXH(hipMemcpyAsync(R.C[r].attn, win_hp + (int64_t)off * kE,
                                       (size_t)nt * kE * 4, hipMemcpyHostToDevice, E.st[r]));
                    if (s == S - 1 && cur_wslot >= 0 && R.Lm.h2d_done[cur_wslot][r]) {
                        GXH(hipEventRecord(R.Lm.h2d_done[cur_wslot][r], E.st[r]));
                    }
                }
            }
            const bool lm_qsa_spilled_tp2 =
                (gx::ActiveSpec::kTP > 1) && ((L % 4) == 3) &&
                (Aa[0].kv_page_slot != nullptr) &&
                ((pos + nt) > (Aa[0].kv_pager.vram_pages * 8) || kv_pager_has_spilled(0) ||
                 (gx::ActiveSpec::kTP > 1 && kv_pager_has_spilled(1)));
            for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
                GXH(hipSetDevice(E.c[r].dev));
                const Args A = Aa[r];
                g_pf_lay = &E.c[r].lay_h[(size_t)L];
                hipStream_t s2 = E.st[r];
                pf_t_begin(r, s2);
                if (L == 1 && !pfc_ple_stage(R, r, A, nt, s2)) return false;
                const float* f0_bo  = fuse_s0_tp2 ? bo_s[fsl][r] : (fuse_s0_tp1 ? orig_bo[0] : nullptr);
                const uint16_t* f0_bf = fuse_s0_tp2 ? bnc16_s[fsl][r] : nullptr;
                const float* f0_inj = (fuse_s0_tp2 || fuse_s0_tp1) ? (R.Lm.ffn_inj[r] + (int64_t)off * kHc) : nullptr;
                if (!pfc_hc_read(R, r, A, 0, nt, s2, f0_bo, f0_bf, f0_inj, nullptr)) return false;
                if (fuse_s0_tp2) {
                    GXH(hipEventRecord(R.ar_read[fsl][r], s2));
                    R.ar_read_valid[fsl][r] = true;
                }
                if (r == 0 && g_pf_df2_tap.dst && g_pf_df2_tap.block_input)
                    pf_df2_tap_mixed_at_entry(R.C[0].mixed, pos, nt, L, s2);
                if (!((gx_w6d::w6d_mask() & 2) != 0 && R.C[r].xh_src == R.C[r].mixed &&
                      R.C[r].xh_n == (int64_t)nt * kE)) {
                    if (!pfc_cast(R.C[r].mixed, R.C[r].xh, (int64_t)nt * kE, s2)) return false;
                }
                pf_t_end(1, r, s2);
                if ((L % 4) == 3) {
                    if (!lm_qsa_spilled_tp2) {
                        pf_t_begin(r, s2);
                        if (!pfc_qsa_stage(R, r, A, nt, pos, s2)) return false;
                        pf_t_end(3, r, s2);
                    }
                } else {
                    pf_t_begin(r, s2);
                    if (!pfc_gdn_stage(R, r, A, nt, s2)) return false;
                    pf_t_end(4, r, s2);
                }
            }
            if (lm_qsa_spilled_tp2) {
                GXH(hipSetDevice(E.c[0].dev));
                pf_t_begin(0, E.st[0]);
                if (!pfc_qsa_stage_both(E, R, Aa, L, nt, pos)) return false;
                GXH(hipSetDevice(E.c[0].dev));
                pf_t_end(3, 0, E.st[0]);
            }
            if (ovl_ar) {
                pfc_ar_post(E, R, nt, sl, bo_s[sl], bo16_s[sl], bnc_s[sl], bnc16_s[sl]);
                if (s > 0) {
                    const int poff = (s - 1) * Ccap;
                    const int pnt = Ccap;
                    if (!l1_finish_chunk(poff, pnt, (s - 1) & 1)) return false;
                }
            } else {
                pf_dbg_sync(E);
                pf_t_ar_begin();
                if (!pfc_ar(E, R, nt)) return false;
                pf_t_ar_end();
                pf_dbg_sync(E);
                if (!l1_finish_chunk(off, nt, 0)) return false;
            }
        }
        if (ovl_ar) {
            const int loff = (S - 1) * Ccap;
            const int lnt = (n - loff < Ccap) ? (n - loff) : Ccap;
            if (!l1_finish_chunk(loff, lnt, (S - 1) & 1)) return false;
        }
        // Stage 6.5: drain any remaining tiled cold-expert H2D slices before L2 MoE.
        while (lm_hs_done[0] < lm_nhl[0] ||
               (gx::ActiveSpec::kTP > 1 && lm_hs_done[1] < lm_nhl[1])) {
            for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
                if (dma_pin_l[r] && lm_hs_done[r] < lm_nhl[r]) {
                    pin_pipe.emit_next_tile(r, L, lm_hs_done[r], lm_nhl[r], lm_st[r], dchk,
                                            /*wait_dma_free=*/false, /*wait_l3_ar=*/false, 0);
                } else {
                    lm_hs_done[r] = lm_nhl[r];
                }
            }
        }
        if (t4_sess.layer_defers_t4_any(L) && !t4_sess.filter_active()) {
            if (!t4_sess.stream_t4_both(E, R, pin_pipe, L, /*use_ecnt_filter=*/false, dchk))
                return false;
        }
        // L2: the routed MoE for the whole window, once per layer
        const bool lm_t4_filter = t4_sess.layer_defers_t4_any(L) && t4_sess.filter_active();
        if (lm_t4_filter) {
            for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
                GXH(hipSetDevice(E.c[r].dev));
                const Args A = Aa[r];
                g_pf_lay = &E.c[r].lay_h[(size_t)L];
                hipStream_t s2 = E.st[r];
                PfMoe& Mw = R.Lm.Mo[r];
                pf_t_begin(r, s2);
                GXH(hipMemsetAsync(Mw.ecnt, 0, (size_t)kLocE * 4, s2));
                k_pfc_bucket_count<<<gx::tp2::grd(n * kTK, 256), 256, 0, s2>>>(Mw.ids, n, A.rank, Mw.ecnt,
                                                                              g_pf_lay->ex_map);
                if (t4_sess.layer_defers_t4(r, L)) {
                    GXH(hipMemcpyAsync(t4_sess.ecnt_pin_ptr(r), Mw.ecnt, (size_t)kLocE * sizeof(int),
                                       hipMemcpyDeviceToHost, s2));
                    GXH(hipEventRecord(t4_sess.ecnt_ev(r), s2));
                }
                if (R.pf_ecnt_dev[r] && L >= 0 && L < gx::ActiveSpec::kLayers)
                    k_pfc_ecnt_acc<<<1, 256, 0, s2>>>(R.pf_ecnt_dev[r] + (size_t)L * kLocE, Mw.ecnt, kLocE);
                k_pfc_bucket_prefix<<<1, 32, 0, s2>>>(Mw.ecnt, Mw.eoff, Mw.efill, kLocE);
                k_pfc_bucket_fill<<<gx::tp2::grd(n * kTK, 256), 256, 0, s2>>>(Mw.ids, Mw.rw, n, A.rank,
                                                                             Mw.eoff, Mw.efill, Mw.etok,
                                                                             Mw.ew, g_pf_lay->ex_map);
                GXH(hipMemsetAsync(R.Lm.routed[r], 0, (size_t)n * kE * 4, s2));
                pf_t_end(5, r, s2);
            }
            if (!t4_sess.stream_t4_both(E, R, pin_pipe, L, /*use_ecnt_filter=*/true, dchk))
                return false;
        }
        for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
            GXH(hipSetDevice(E.c[r].dev));
            const Args A = Aa[r];
            g_pf_lay = &E.c[r].lay_h[(size_t)L];
            hipStream_t s2 = E.st[r];
            PfMoe& Mw = R.Lm.Mo[r];
            pf_t_begin(r, s2);
            if (!lm_t4_filter) {
                GXH(hipMemsetAsync(Mw.ecnt, 0, (size_t)kLocE * 4, s2));
                k_pfc_bucket_count<<<gx::tp2::grd(n * kTK, 256), 256, 0, s2>>>(Mw.ids, n, A.rank, Mw.ecnt,
                                                                              g_pf_lay->ex_map);
                if (R.pf_ecnt_dev[r] && L >= 0 && L < gx::ActiveSpec::kLayers)
                    k_pfc_ecnt_acc<<<1, 256, 0, s2>>>(R.pf_ecnt_dev[r] + (size_t)L * kLocE, Mw.ecnt, kLocE);
                k_pfc_bucket_prefix<<<1, 32, 0, s2>>>(Mw.ecnt, Mw.eoff, Mw.efill, kLocE);
                k_pfc_bucket_fill<<<gx::tp2::grd(n * kTK, 256), 256, 0, s2>>>(Mw.ids, Mw.rw, n, A.rank,
                                                                             Mw.eoff, Mw.efill, Mw.etok,
                                                                             Mw.ew, g_pf_lay->ex_map);
                GXH(hipMemsetAsync(R.Lm.routed[r], 0, (size_t)n * kE * 4, s2));
            }
            if (R.dma_buf[r] && g_pf_nhost[r] > 0) {
                GXH(hipStreamWaitEvent(s2, R.dma_ready[r], 0));
                Mw.ex_host_vram = R.dma_buf[r];
            } else {
                Mw.ex_host_vram = nullptr;
            }
            if (!pf_h11p_gu(*g_pf_lay, Mw, R.Lm.ffn_xh[r], (_Float16*)Mw.hb, s2)) {
                if (((gx_w6d::w6d_mask() & 8) != 0) && (g_pf_lay->ex_gb == 0)) {
                    k_pfc_moe_gu_wmma_v4_q2<<<dim3(kFF / 64, kLocE), 256, 0, s2>>>(A, Mw, R.Lm.ffn_xh[r],
                                                                                   (_Float16*)Mw.hb, n);
                } else if (((gx_w6d3::w6d3_mask() & 8) != 0) && (g_pf_lay->ex_gb != 0)) {
                    k_pfc_moe_gu_wmma_v4_iq<<<dim3(kFF / 64, kLocE), 256, 0, s2>>>(A, Mw, R.Lm.ffn_xh[r],
                                                                                   (_Float16*)Mw.hb, n);
                } else {
                    k_pfc_moe_gu_wmma_v3<<<dim3(kFF / 64, kLocE), 256, 0, s2>>>(A, Mw, R.Lm.ffn_xh[r],
                                                                               (_Float16*)Mw.hb, n);
                }
            }
            if (!pf_h11p_down(*g_pf_lay, Mw, (_Float16*)Mw.hb, R.Lm.routed[r],
                              pf_max_on() ? R.C[r].dbgmax : nullptr, s2)) {
                if (((gx_w6d::w6d_mask() & 8) != 0) && (g_pf_lay->ex_gb == 0)) {
                    k_pfc_moe_down_wmma_v4_q2<<<dim3(kE / 64, kLocE), 256, 0, s2>>>(
                        A, Mw, (_Float16*)Mw.hb, R.Lm.routed[r], n, pf_max_on() ? R.C[r].dbgmax : nullptr);
                } else if (((gx_w6d3::w6d3_mask() & 8) != 0) && (g_pf_lay->ex_gb != 0)) {
                    k_pfc_moe_down_wmma_v4_iq<<<dim3(kE / 64, kLocE), 256, 0, s2>>>(
                        A, Mw, (_Float16*)Mw.hb, R.Lm.routed[r], n, pf_max_on() ? R.C[r].dbgmax : nullptr);
                } else {
                    k_pfc_moe_down_wmma_v3<<<dim3(kE / 64, kLocE), 256, 0, s2>>>(
                        A, Mw, (_Float16*)Mw.hb, R.Lm.routed[r], n, pf_max_on() ? R.C[r].dbgmax : nullptr);
                }
            }
            if (R.dma_buf[r] && g_pf_nhost[r] > 0) GXH(hipEventRecord(R.dma_free[r], s2));
            pf_t_end(5, r, s2);
        }
        // L3 (Wave 6D.4 + §50.3: deferred into L+1 L1 when fuse_l3_l1 or fuse_tp1_l3_l1!)
        if ((fuse_l3_l1 || fuse_tp1_l3_l1) && L + 1 < NL) continue;
        auto l3_finish_chunk = [&](int moff, int mnt, int msl) {
            if (ovl_ar) {
                pfc_ar_finish(E, R, mnt, msl, bo_s[msl], bnc_s[msl], bnc16_s[msl]);
            }
            for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
                GXH(hipSetDevice(E.c[r].dev));
                pf_t_hw_begin();
                if ((gx_w6d::w6d_mask() & 1) != 0) {
                    gx_w6d::k_w6d_hc_write_v4<kE, kHc><<<dim3(((kE >> 2) + 255) / 256, (unsigned)mnt), 256, 0, E.st[r]>>>(
                        R.Lm.R_win[r] + (int64_t)moff * kDh, bo_s[msl][r],
                        R.Lm.ffn_inj[r] + (int64_t)moff * kHc, mnt);
                } else {
                    k_pfc_hc_write<<<gx::tp2::grd(mnt * kDh, 256), 256, 0, E.st[r]>>>(
                        R.Lm.R_win[r] + (int64_t)moff * kDh, bo_s[msl][r],
                        R.Lm.ffn_inj[r] + (int64_t)moff * kHc, (int64_t)mnt * kDh);
                }
                pf_t_hw_end();
            }
        };
        for (int s = 0; s < S; ++s) {
            const int off = s * Ccap;
            const int nt = (n - off < Ccap) ? (n - off) : Ccap;
            const int sl = ovl_ar ? (s & 1) : 0;
            for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
                GXH(hipSetDevice(E.c[r].dev));
                R.C[r].R = R.Lm.R_win[r] + (int64_t)off * kDh;
                R.C[r].bo = bo_s[sl][r];
                R.C[r].bo_bf16 = bo16_s[sl][r];
                R.C[r].bounce = bnc_s[sl][r];
                R.C[r].bounce_bf16 = bnc16_s[sl][r];
                hipStream_t s2 = E.st[r];
                pf_t_begin(r, s2);
                k_pfc_moe_combine_i32<<<gx::tp2::grd(nt * kE, 256), 256, 0, s2>>>(
                    R.Lm.routed[r] + (int64_t)off * kE, R.Lm.ffn_sh[r] + (int64_t)off * kE,
                    R.Lm.ffn_shg[r] + off, bo_s[sl][r], nt * kE, nt, g_pf_routed_wb,
                    pf_max_on() ? R.C[r].dbgmax : nullptr);
                pf_t_end(5, r, s2);
            }
            if (ovl_ar) {
                pfc_ar_post(E, R, nt, sl, bo_s[sl], bo16_s[sl], bnc_s[sl], bnc16_s[sl]);
                if (s > 0) l3_finish_chunk((s - 1) * Ccap, Ccap, (s - 1) & 1);
            } else {
                pf_dbg_sync(E);
                pf_t_ar_begin();
                if (!pfc_ar(E, R, nt)) return false;
                pf_t_ar_end();
                pf_dbg_sync(E);
                l3_finish_chunk(off, nt, 0);
            }
        }
        if (ovl_ar) {
            const int loff = (S - 1) * Ccap;
            const int lnt = (n - loff < Ccap) ? (n - loff) : Ccap;
            l3_finish_chunk(loff, lnt, (S - 1) & 1);
        }
    }
    // 3) restore the arena pointers and hand the last micro-chunk's residual to PfC::R, exactly the
    // bytes chunk-major would leave there for the hook/decode hand-off.
    const int loff = (S - 1) * Ccap;
    const int lnt = (n - loff < Ccap) ? (n - loff) : Ccap;
    for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
        GXH(hipSetDevice(E.c[r].dev));
        GXH(hipMemcpyAsync(orig_R[r], R.Lm.R_win[r] + (int64_t)loff * kDh, (size_t)lnt * kDh * 4,
                           hipMemcpyDeviceToDevice, E.st[r]));
    }
    {
        const double ts0 = pf_now();
        for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
            GXH(hipSetDevice(E.c[r].dev));
            GXH(hipStreamSynchronize(E.st[r]));
            if (R.dma_st[r]) GXH(hipStreamSynchronize(R.dma_st[r]));
        }
        pf_w_set(4, (pf_now() - ts0) * 1000.0);
    }
    int* ep = g_err_pin();
    for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
        GXH(hipSetDevice(E.c[r].dev));
        GXH(hipMemcpy(ep + r, E.c[r].P.errflag, 4, hipMemcpyDeviceToHost));
    }
    const int err = ep[0] + ((gx::ActiveSpec::kTP > 1) ? ep[1] : 0);
    if (err) {
        std::printf("!! prefill window: peer error flag %d\n", err);
        return false;
    }
    return true;
}

// ---------------------------------------------------------------- public entry
// §50.3: pre-allocate PfRun + PfLm + pinned LM double-buffers at startup so 1st-call prefill
// incurs 0 ms lazy hipMalloc / hipHostMalloc / KFD page-pinning cliff (GX_PF_WALL <= 250 ms).
static bool pf_is_preallocated(int chunk) {
    if constexpr (gx::ActiveSpec::kFamily == gx::ModelFamily::kNemoChonk95B) {
        return chunk > 1 && gx::nemochonk::nc_ctx(0).ready &&
               gx::nemochonk::nc_ctx(0).d_pf_R != nullptr;
    }
    return chunk > 1 && g_pfr != nullptr && g_pfr->ready;
}

static void pf_prealloc(Engine& E, int chunk, int prompt_n_hint = 0, bool cuda_moe_pending = false) {
    if constexpr (gx::ActiveSpec::kFamily == gx::ModelFamily::kNemoChonk95B) {
        // v0.6.0-rc2 Issue #5 / Trap 5A: NemoChonk uses its own 7.5 MiB/card T=128 WMMA tile
        // buffers (`nc_prefill_ensure_bufs`), never Qwen4's 644.2 MiB/card `PfRun` chunk arena.
        (void)chunk; (void)prompt_n_hint; (void)cuda_moe_pending;
        const int max_t = gx::nemochonk::nc_ctx(0).h_dev.max_t;
        const int tile_cap = (max_t > 0)
                                 ? std::min(gx::nemochonk::kDefaultPrefillMaxT, max_t)
                                 : gx::nemochonk::kDefaultPrefillMaxT;
        for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
            GXH(hipSetDevice(E.c[r].dev));
            (void)gx::nemochonk::nc_prefill_ensure_bufs(r, tile_cap);
        }
        return;
    }
    if (cuda_moe_pending) g_pf_cuda_moe_pending = true;
    if (chunk <= 1) return;
    int Ccap = chunk < 32 ? 32 : chunk;
    if (Ccap > kPfCMax) Ccap = kPfCMax;
    if (E.c[0].P.kv_page_slot != nullptr) {
        const int max_pg = std::max(8, std::min(E.c[0].P.kv_pager.vram_pages - gxt3::kMaxTokPages,
                                                gxt3::kMaxTokPages - 2));
        const int max_c = std::max(64, (max_pg * 8) & ~63);
        if (Ccap > max_c) Ccap = max_c;
    }
    if (!g_pfr) g_pfr = new PfRun();
    PfRun& R = *g_pfr;
    if (g_pf_pre_alloc_cb) g_pf_pre_alloc_cb(E);
    if (!R.ready || R.Ccap < Ccap) {
        if (!pf_run_alloc(R, E, Ccap)) return;
    }
    // v0.6.0-rc2 (F2): When initial prompt length is known and < 4096 (e.g. 4K eval trials),
    // skip pf_lm_ensure completely so 0 B of R.Lm (355.7 MiB/card) is stranded unused in VRAM.
    if (prompt_n_hint > 0 && prompt_n_hint < 4096) {
        return;
    }
    const int kv_cap = (E.c[0].P.kv_max > 0) ? E.c[0].P.kv_max : (int)gx::tp2::kMaxPos;
    const int n_hint = (prompt_n_hint >= 4096) ? std::min(kv_cap, prompt_n_hint) : kv_cap;
    if (n_hint > Ccap) {
        const int lm_W = pf_lm_ensure(E, R, n_hint, Ccap);
        if (lm_W > 0) {
            const char* fpe = std::getenv("GX_PF_FILL_PIPE");
            const bool pipe = !pf_env_on("GX_PF_NO_FILL_PIPE") && (fpe == nullptr || fpe[0] != '0');
            const bool lm_pipe = pipe && ((gx_w6d4::w6d4_mask() & 16) != 0);
            if (lm_pipe) {
                if (!R.Lm.hs_win2) {
                    const size_t hsb = (size_t)R.Lm.W * kE * 4;
                    if (hipHostMalloc((void**)&R.Lm.hs_win2, hsb, hipHostMallocPortable) != hipSuccess)
                        R.Lm.hs_win2 = nullptr;
                }
                if (!R.Lm.hp_win2) {
                    const size_t hpb = (size_t)R.Lm.W * kE * 4;
                    if (hipHostMalloc((void**)&R.Lm.hp_win2, hpb, hipHostMallocPortable) != hipSuccess)
                        R.Lm.hp_win2 = nullptr;
                }
            }
        }
    }
}

// 44.51: pos0 lets serve mode prefill a continuation of an already-resident prefix.
template <typename Spec = gx::ActiveSpec>
static int pf_chunk_run_at(Engine& E, const int64_t* ids, int n, int chunk, int pos0,
                           double* ms, const gx::vis::VisPrefillView* vis_view = nullptr) {
    if constexpr (Spec::kFamily == gx::ModelFamily::kNemoChonk95B) {
        (void)chunk; (void)vis_view;
        if (n <= 0) { if (ms) *ms = 0.0; return 0; }
        const bool want_tap = (g_pf_df2_tap.dst != nullptr && g_pf_df2_tap.n_taps > 0 &&
                               g_pf_df2_tap.cap > 0);
        if (!want_tap) {
            // v0.6.0-rc2 Issue #5 / Trap 5A: forward directly to NemoChonk's 7.5 MiB/card T=128
            // WMMA prefill (`nc_prefill_run_at`) so --eval-file, DFly2, MTP, and serve prefill
            // never touch Qwen4's PfRun or drop to T<=16 tiling.
            if (pos0 >= 0 && (int)E.hist.size() > pos0) E.hist.resize((size_t)pos0);
            struct NcCalCtx { gx::ost::CalStats* cal; PfBalTap bal; };
            NcCalCtx cctx{g_pf_cal, g_pf_bal_tap};
            auto nc_cal_tramp = +[](int L_idx, const int* top_ids, int nt_in, void* u) {
                auto* ctx = static_cast<NcCalCtx*>(u);
                if (ctx->cal) ctx->cal->record_layer_batch(L_idx, top_ids, nt_in);
                if (ctx->bal) ctx->bal(L_idx, top_ids, nt_in);
            };
            const bool want_cal = (g_pf_cal != nullptr || g_pf_bal_tap != nullptr);
            const int rc = gx::nemochonk::nc_prefill_run_at(
                E, ids, n, pos0, g_nlayers, ms, want_cal ? nc_cal_tramp : nullptr, &cctx);
            if (rc == 0 && pos0 >= 0 && (int)E.hist.size() != pos0 + n) {
                E.hist.resize((size_t)pos0);
                for (int i = 0; i < n; ++i) E.hist.push_back(ids[i]);
            }
            return rc;
        }
        if (!ids || !E.tok_emb.p || !E.c[0].bs.mixed || !E.c[0].bs.R) return 2;
        const double t0 = pf_now();
        // Tap-capturing fallback for 5-tap DFlash-2 on NemoChonk (zero Qwen4 PfRun alloc)
        const int bs_cap = (E.c[0].bs.maxt > 0) ? E.c[0].bs.maxt : gx::tp2::kMaxT;
        const int nc_cap = std::max(1, gx::nemochonk::nc_ctx(0).h_dev.max_t);
        const int max_tile = std::max(1, std::min(nc_cap, std::min(bs_cap, gx::tp2::kArMaxT)));
        const int64_t rb = gx::row_bytes(E.tok_emb.type, kE);
        const int64_t n_vocab = (E.tok_emb.ne1 > 0) ? E.tok_emb.ne1 : (int64_t)Spec::kVocab;

        // Pinned host staging buffer + per-rank H2D events (GUARDRAILS §1.9, zero tile-reuse race)
        float* emb_pin = nullptr;
        GXH(hipHostMalloc((void**)&emb_pin, (size_t)max_tile * (size_t)kE * sizeof(float),
                          hipHostMallocPortable));
        hipEvent_t h2d_ev[2] = {nullptr, nullptr};
        bool h2d_busy[2] = {false, false};
        for (int r = 0; r < Spec::kTP; ++r) {
            GXH(hipSetDevice(E.c[r].dev));
            GXH(hipEventCreateWithFlags(&h2d_ev[r], hipEventDisableTiming));
        }

        constexpr int kE2 = kE / 2;

        for (int off = 0; off < n; off += max_tile) {
            const int nt = std::min(max_tile, n - off);
            const int c_pos0 = pos0 + off;
            // Ensure prior tile's H2D copy finished before refilling emb_pin
            for (int r = 0; r < Spec::kTP; ++r) {
                if (h2d_busy[r]) {
                    GXH(hipSetDevice(E.c[r].dev));
                    GXH(hipEventSynchronize(h2d_ev[r]));
                    h2d_busy[r] = false;
                }
            }
            for (int t = 0; t < nt; ++t) {
                int64_t tok = ids[off + t];
                if (n_vocab > 0 && (tok < 0 || tok >= n_vocab)) {
                    tok = ((tok % n_vocab) + n_vocab) % n_vocab;
                }
                gx::dequant_row(E.tok_emb.type, E.tok_emb.p + tok * rb,
                                emb_pin + (size_t)t * (size_t)kE, kE);
            }
            // Upload embeddings to bs.mixed and expand into WideResidual3 R[nt][3][3072] on each rank
            for (int r = 0; r < Spec::kTP; ++r) {
                GXH(hipSetDevice(E.c[r].dev));
                GXH(hipMemcpyAsync(E.c[r].bs.mixed, emb_pin,
                                   (size_t)nt * (size_t)kE * sizeof(float),
                                   hipMemcpyHostToDevice, E.st[r]));
                GXH(hipEventRecord(h2d_ev[r], E.st[r]));
                h2d_busy[r] = true;
                gx::nemochonk::nc_prefill_expand_init(E.c[r].bs.mixed, nt, E.c[r].bs.R, E.st[r]);
            }

            const int tap_a = want_tap ? std::max(c_pos0, g_pf_df2_tap.start) : 0;
            const int tap_b = want_tap ? std::min(c_pos0 + nt, g_pf_df2_tap.start + g_pf_df2_tap.cap) : 0;
            const int tap_n = (tap_b > tap_a) ? (tap_b - tap_a) : 0;

            for (int L = 0; L < Spec::kLayers; ++L) {
                // Capture pre-block DFlash-2 / DFly2 tap at entry L (Card-0, 0 extra VRAM)
                if (tap_n > 0) {
                    for (int ti = 0; ti < g_pf_df2_tap.n_taps; ++ti) {
                        if (g_pf_df2_tap.entry[ti] == L) {
                            GXH(hipSetDevice(E.c[0].dev));
                            gx::hc4::k_wide_res3_head<Spec::kEmbd><<<dim3(nt), dim3(256), 0, E.st[0]>>>(
                                E.c[0].bs.R, gx::nemochonk::nc_ctx(0).h_layers[L].hc_attn_r,
                                nullptr, gx::nemochonk::kRmsEps, nt, E.c[0].bs.mixed);
                            k_pfc_df2_tap_mixed_f16<<<dim3((kE2 + 255) / 256, (unsigned)tap_n), 256, 0, E.st[0]>>>(
                                E.c[0].bs.mixed, g_pf_df2_tap.dst,
                                tap_a - c_pos0, tap_n, tap_a - g_pf_df2_tap.start,
                                g_pf_df2_tap.n_taps, ti);
                            break;
                        }
                    }
                }
                bool need_ar0 = false;
                for (int r = 0; r < Spec::kTP; ++r) {
                    GXH(hipSetDevice(E.c[r].dev));
                    need_ar0 = gx::nemochonk::nc_prefill_layer_phase_tile(
                        r, L, 0, nt, c_pos0,
                        E.c[r].bs.R, E.c[r].bs.mixed, E.c[r].bs.block_out, E.st[r]);
                }
                if (need_ar0 && Spec::kTP > 1) {
                    for (int r = 0; r < Spec::kTP; ++r) {
                        GXH(hipSetDevice(E.c[r].dev));
                        gx::tp2::Args P_ar = E.c[r].P;
                        P_ar.block_out = E.c[r].bs.block_out;
                        gx::tp2::tp2_ar_b(P_ar, nt, E.st[r], nullptr);
                    }
                }
                bool need_ar1 = false;
                for (int r = 0; r < Spec::kTP; ++r) {
                    GXH(hipSetDevice(E.c[r].dev));
                    need_ar1 = gx::nemochonk::nc_prefill_layer_phase_tile(
                        r, L, 1, nt, c_pos0,
                        E.c[r].bs.R, E.c[r].bs.mixed, E.c[r].bs.block_out, E.st[r]);
                }
                if (need_ar1 && Spec::kTP > 1) {
                    for (int r = 0; r < Spec::kTP; ++r) {
                        GXH(hipSetDevice(E.c[r].dev));
                        gx::tp2::Args P_ar = E.c[r].P;
                        P_ar.block_out = E.c[r].bs.block_out;
                        gx::tp2::tp2_ar_b(P_ar, nt, E.st[r], nullptr);
                    }
                }
                for (int r = 0; r < Spec::kTP; ++r) {
                    GXH(hipSetDevice(E.c[r].dev));
                    (void)gx::nemochonk::nc_prefill_layer_phase_tile(
                        r, L, 2, nt, c_pos0,
                        E.c[r].bs.R, E.c[r].bs.mixed, E.c[r].bs.block_out, E.st[r]);
                }
            }
            // Capture post-L39 (`entry == Spec::kLayers == 40`) 5-tap DFlash-2 residual tap
            if (tap_n > 0) {
                for (int ti = 0; ti < g_pf_df2_tap.n_taps; ++ti) {
                    if (g_pf_df2_tap.entry[ti] == Spec::kLayers) {
                        GXH(hipSetDevice(E.c[0].dev));
                        gx::hc4::k_wide_res3_head<Spec::kEmbd><<<dim3(nt), dim3(256), 0, E.st[0]>>>(
                            E.c[0].bs.R, gx::nemochonk::nc_ctx(0).h_dev.hc_head_read,
                            nullptr, gx::nemochonk::kRmsEps, nt, E.c[0].bs.mixed);
                        k_pfc_df2_tap_mixed_f16<<<dim3((kE2 + 255) / 256, (unsigned)tap_n), 256, 0, E.st[0]>>>(
                            E.c[0].bs.mixed, g_pf_df2_tap.dst,
                            tap_a - c_pos0, tap_n, tap_a - g_pf_df2_tap.start,
                            g_pf_df2_tap.n_taps, ti);
                        break;
                    }
                }
            }
            // Preserve final token residual in E.c[r].P.R for post-prefill head / logit inspection
            if (off + nt == n) {
                for (int r = 0; r < Spec::kTP; ++r) {
                    GXH(hipSetDevice(E.c[r].dev));
                    GXH(hipMemcpyAsync(E.c[r].P.R,
                                       E.c[r].bs.R + (size_t)(nt - 1) * (size_t)kDh,
                                       (size_t)kDh * sizeof(float),
                                       hipMemcpyDeviceToDevice, E.st[r]));
                }
            }
        }
        for (int r = 0; r < Spec::kTP; ++r) {
            GXH(hipSetDevice(E.c[r].dev));
            GXH(hipStreamSynchronize(E.st[r]));
            if (h2d_ev[r]) GXH(hipEventDestroy(h2d_ev[r]));
        }
        if (emb_pin) GXH(hipHostFree(emb_pin));
        if (pos0 >= 0) {
            E.hist.resize((size_t)pos0);
            for (int i = 0; i < n; ++i) E.hist.push_back(ids[i]);
        }
        set_pos(E, pos0 + n);
        if (ms) *ms = (pf_now() - t0) * 1000.0;
        return 0;
    } else if constexpr (Spec::kFamily == gx::ModelFamily::kDeepSeekV41Flash) {
        (void)chunk; (void)vis_view;
        if (n <= 0) { if (ms) *ms = 0.0; return 0; }
        if (!ids || !E.tok_emb.p || !E.c[0].bs.mixed || !E.c[0].bs.R) return 2;
        const double t0 = pf_now();
        // 40L CED prefill: L0..20 run all tokens, CED prunes to trailing SWA(128) after L20, L21..39 run n_kept!
        const int bs_cap = (E.c[0].bs.maxt > 0) ? E.c[0].bs.maxt : gx::tp2::kMaxT;
        const int ds_cap = std::max(1, gx::dsv41::g_dsv41_host[0].max_t);
        const int max_tile = std::max(1, std::min(ds_cap, std::min(bs_cap, gx::tp2::kArMaxT)));
        const int64_t rb = gx::row_bytes(E.tok_emb.type, kE);
        const int64_t n_vocab = (E.tok_emb.ne1 > 0) ? E.tok_emb.ne1 : (int64_t)Spec::kVocab;

        float* emb_pin = nullptr;
        GXH(hipHostMalloc((void**)&emb_pin, (size_t)max_tile * (size_t)kE * sizeof(float),
                          hipHostMallocPortable));
        hipEvent_t h2d_ev[2] = {nullptr, nullptr};
        bool h2d_busy[2] = {false, false};
        for (int r = 0; r < Spec::kTP; ++r) {
            GXH(hipSetDevice(E.c[r].dev));
            GXH(hipEventCreateWithFlags(&h2d_ev[r], hipEventDisableTiming));
        }

        for (int off = 0; off < n; off += max_tile) {
            const int nt = std::min(max_tile, n - off);
            const int c_pos0 = pos0 + off;
            for (int r = 0; r < Spec::kTP; ++r) {
                if (h2d_busy[r]) {
                    GXH(hipSetDevice(E.c[r].dev));
                    GXH(hipEventSynchronize(h2d_ev[r]));
                    h2d_busy[r] = false;
                }
            }
            for (int t = 0; t < nt; ++t) {
                int64_t tok = ids[off + t];
                if (n_vocab > 0 && (tok < 0 || tok >= n_vocab)) {
                    tok = ((tok % n_vocab) + n_vocab) % n_vocab;
                }
                gx::dequant_row(E.tok_emb.type, E.tok_emb.p + tok * rb,
                                emb_pin + (size_t)t * (size_t)kE, kE);
            }
            // Upload embeddings to bs.mixed and expand 4-stream HC into bs.R[nt][4][kE]
            for (int r = 0; r < Spec::kTP; ++r) {
                GXH(hipSetDevice(E.c[r].dev));
                GXH(hipMemcpyAsync(E.c[r].bs.mixed, emb_pin,
                                   (size_t)nt * (size_t)kE * sizeof(float),
                                   hipMemcpyHostToDevice, E.st[r]));
                GXH(hipEventRecord(h2d_ev[r], E.st[r]));
                h2d_busy[r] = true;
                gx::hc4::k_hc4_expand_init<Spec::kEmbd><<<dim3((Spec::kEmbd / 4 + 255) / 256, nt), dim3(256), 0, E.st[r]>>>(
                    E.c[r].bs.mixed, nt, E.c[r].bs.R);
            }
            for (int L = 0; L < Spec::kLayers; ++L) {
                for (int r = 0; r < Spec::kTP; ++r) {
                    GXH(hipSetDevice(E.c[r].dev));
                    (void)gx::dsv41::dsv41_forward_phase(
                        r, L, 0, nt, c_pos0,
                        E.c[r].bs.R, E.c[r].bs.mixed, E.c[r].bs.block_out, E.st[r]);
                }
                if constexpr (Spec::kTP > 1) {
                    for (int r = 0; r < Spec::kTP; ++r) {
                        GXH(hipSetDevice(E.c[r].dev));
                        gx::tp2::Args P_ar = E.c[r].P;
                        P_ar.block_out = E.c[r].bs.block_out;
                        gx::tp2::tp2_ar_b(P_ar, nt, E.st[r], nullptr);
                    }
                }
                for (int r = 0; r < Spec::kTP; ++r) {
                    GXH(hipSetDevice(E.c[r].dev));
                    (void)gx::dsv41::dsv41_forward_phase(
                        r, L, 1, nt, c_pos0,
                        E.c[r].bs.R, E.c[r].bs.mixed, E.c[r].bs.block_out, E.st[r]);
                }
                if constexpr (Spec::kTP > 1) {
                    for (int r = 0; r < Spec::kTP; ++r) {
                        GXH(hipSetDevice(E.c[r].dev));
                        gx::tp2::Args P_ar = E.c[r].P;
                        P_ar.block_out = E.c[r].bs.block_out;
                        gx::tp2::tp2_ar_b(P_ar, nt, E.st[r], nullptr);
                    }
                }
            }
            if (off + nt == n) {
                for (int r = 0; r < Spec::kTP; ++r) {
                    GXH(hipSetDevice(E.c[r].dev));
                    GXH(hipMemcpyAsync(E.c[r].P.R,
                                       E.c[r].bs.R + (size_t)(nt - 1) * (size_t)kDh,
                                       (size_t)kDh * sizeof(float),
                                       hipMemcpyDeviceToDevice, E.st[r]));
                }
            }
        }
        for (int r = 0; r < Spec::kTP; ++r) {
            GXH(hipSetDevice(E.c[r].dev));
            GXH(hipStreamSynchronize(E.st[r]));
            if (h2d_ev[r]) GXH(hipEventDestroy(h2d_ev[r]));
        }
        if (emb_pin) GXH(hipHostFree(emb_pin));
        if (pos0 >= 0) {
            E.hist.resize((size_t)pos0);
            for (int i = 0; i < n; ++i) E.hist.push_back(ids[i]);
        }
        set_pos(E, pos0 + n);
        if (ms) *ms = (pf_now() - t0) * 1000.0;
        return 0;
    } else {
    if (n <= 0) {
        if (ms) *ms = 0.0;
        return 0;
    }
    int Ccap = chunk < 32 ? 32 : chunk;
    if (Ccap > kPfCMax) Ccap = kPfCMax;
    if (E.c[0].P.kv_page_slot != nullptr) {
        // Keep chunk pages <= kMaxTokPages - 1 (even for unaligned pos0) and leave room for 520 sparse fetches.
        const int max_pg = std::max(8, std::min(E.c[0].P.kv_pager.vram_pages - gxt3::kMaxTokPages,
                                                gxt3::kMaxTokPages - 2));
        const int max_c = std::max(64, (max_pg * 8) & ~63);
        if (Ccap > max_c) Ccap = max_c;
    }
    if (!g_pfr) g_pfr = new PfRun();
    PfRun& R = *g_pfr;
    pf_t_reset();
    pf_w_zero();
    if (g_pf_pre_alloc_cb) g_pf_pre_alloc_cb(E);
    if (!R.ready || R.Ccap < Ccap) {
        const double tal0 = pf_now();
        const bool aok = pf_run_alloc(R, E, Ccap);
        pf_w_set(5, (pf_now() - tal0) * 1000.0);
        if (!aok) {
            std::printf("prefill: WMMA chunk allocation failed\n");
            return 3;
        }
    }
    // v0.3.5: RAII M-RoPE prefill state setup (0 B allocated on text-only runs).
    struct PfMropeGuard {
        PfRun& R;
        ~PfMropeGuard() {
            R.mrope_active = false;
            R.mrope_pos3d_base = 0;
            R.mrope_n_pos3d = 0;
            R.mrope_prev_delta = 0;
            R.mrope_prev_open = gx::vis::kInactiveOpenGrp;
        }
    } mrope_guard{R};
    R.mrope_active = false;
    R.mrope_pos3d_base = 0;
    R.mrope_n_pos3d = 0;
    R.mrope_prev_delta = 0;
    R.mrope_prev_open = gx::vis::kInactiveOpenGrp;
    if (vis_view != nullptr && vis_view->needs_mrope()) {
        R.mrope_prev_delta = vis_view->prev_delta;
        R.mrope_prev_open = vis_view->prev_open;
        if (vis_view->pos3d != nullptr && vis_view->n_pos3d > 0) {
            const size_t pbytes = (size_t)vis_view->n_pos3d * sizeof(gx::vis::MropePos3D);
            for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
                GXH(hipSetDevice(E.c[r].dev));
                if (R.d_pos3d_cap[r] < vis_view->n_pos3d) {
                    if (R.d_pos3d[r]) {
                        GXH(hipStreamSynchronize(E.st[r]));
                        (void)hipFree(R.d_pos3d[r]);
                        R.d_pos3d[r] = nullptr;
                        R.d_pos3d_cap[r] = 0;
                    }
                    // Round up to 4096-token granularity (48 KiB) for 0 hipMalloc/hipFree across CUA turns.
                    const int new_cap = std::max(4096, (vis_view->n_pos3d + 4095) & ~4095);
                    const size_t alloc_bytes = (size_t)new_cap * sizeof(gx::vis::MropePos3D);
                    if (hipMalloc((void**)&R.d_pos3d[r], alloc_bytes) != hipSuccess) {
                        std::printf("prefill: d_pos3d allocation failed (%d tokens)\n", new_cap);
                        return 3;
                    }
                    R.d_pos3d_cap[r] = new_cap;
                }
                GXH(hipMemcpyAsync(R.d_pos3d[r], vis_view->pos3d, pbytes,
                                   hipMemcpyHostToDevice, E.st[r]));
            }
            for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
                GXH(hipSetDevice(E.c[r].dev));
                GXH(hipStreamSynchronize(E.st[r]));
            }
            R.mrope_pos3d_base = vis_view->pos3d_base;
            R.mrope_n_pos3d = vis_view->n_pos3d;
        }
        R.mrope_active = true;
    }
    {
        const size_t ebytes = (size_t)gx::ActiveSpec::kLayers * (size_t)kLocE * sizeof(uint32_t);
        for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
            if (!R.pf_ecnt_dev[r]) continue;
            GXH(hipSetDevice(E.c[r].dev));
            GXH(hipMemsetAsync(R.pf_ecnt_dev[r], 0, ebytes, E.st[r]));
        }
    }
    if (pf_max_on()) {
        for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
            if (!R.C[r].dbgmax) continue;
            GXH(hipSetDevice(E.c[r].dev));
            GXH(hipMemsetAsync(R.C[r].dbgmax, 0, 2 * sizeof(uint32_t), E.st[r]));
        }
    }
    const double t0 = pf_now();
    // 45.7h: OPT-IN.  Measured good windows (2 chunks, 4K real prose): 2248 ms pipelined vs 2519 ms
    // synchronous (-10.8 %).  But the background PLE preads sit behind this loop's own mapped-host
    // MoE staging reads, and three of five runs stalled: 15077 ms, 2504 ms back to back at 16 fill
    // threads, 38422 ms at 8, 30386 ms on the §45.7g synchronous sweep at 32.  A default that can
    // lose 20x is not a win, so it stays opt-in until the read path is separated (own thread pool /
    // O_DIRECT queue) -- GX_PF_FILL_PIPE=1 enables it.
    // Wave 3A (A-18): real CPU/GPU overlap on ext4 -- default ON unless GX_PF_FILL_PIPE=0 or
    // GX_PF_NO_FILL_PIPE=1. Spawns filler(c+1) into slot^1 BEFORE pf_chunk_one(c, slot) with an
    // RAII join guard so early error returns never call std::terminate().
    const char* fpe = std::getenv("GX_PF_FILL_PIPE");
    const bool pipe = !pf_env_on("GX_PF_NO_FILL_PIPE") && (fpe == nullptr || fpe[0] != '0');
    const int lm_W = pf_lm_ensure(E, R, n, Ccap);
    if (lm_W > 0) {
        const bool lm_pipe = pipe && ((gx_w6d4::w6d4_mask() & 16) != 0) && (n > lm_W);
        if (lm_pipe) {
            if (!R.Lm.hs_win2) {
                const size_t hsb = (size_t)R.Lm.W * kE * 4;
                if (hipHostMalloc((void**)&R.Lm.hs_win2, hsb, hipHostMallocPortable) != hipSuccess)
                    R.Lm.hs_win2 = nullptr;
            }
            if (!R.Lm.hp_win2) {
                const size_t hpb = (size_t)R.Lm.W * kE * 4;
                if (hipHostMalloc((void**)&R.Lm.hp_win2, hpb, hipHostMallocPortable) != hipSuccess)
                    R.Lm.hp_win2 = nullptr;
            }
        }
        if (lm_pipe && R.Lm.hs_win2 && R.Lm.hp_win2) {
            const int64_t bh0 = (int64_t)E.hist.size();
            for (int t = 0; t < n; ++t) E.hist.push_back(ids[t]);
            // §50.5 Wave 2c: Declare atomics BEFORE lm_fill_guard so RAII joins thread before destruction!
            std::atomic<bool> lm_fill_bad(false);
            std::atomic<int> w0_hp_ready(0);
            std::thread lm_filler;
            struct LmFillGuard {
                std::thread& t;
                ~LmFillGuard() { if (t.joinable()) t.join(); }
            } lm_fill_guard{lm_filler};
            bool h2d_pending[2] = {false, false};
            auto start_win_fill = [&](int off, int cnt, int wsl) {
                // Stage6-48.4d audit fix: ensure prior GPU H2D reads of slot `wsl` retired before refill!
                if (h2d_pending[wsl]) {
                    for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
                        if (R.Lm.h2d_done[wsl][r]) {
                            GXH(hipSetDevice(E.c[r].dev));
                            GXH(hipEventSynchronize(R.Lm.h2d_done[wsl][r]));
                        }
                    }
                    h2d_pending[wsl] = false;
                }
                float* dhs = wsl ? R.Lm.hs_win2 : R.Lm.hs_win;
                float* dhp = wsl ? R.Lm.hp_win2 : R.Lm.hp_win;
                lm_filler = std::thread([&E, &R, ids, off, cnt, bh0, dhs, dhp, vis_view, pos0, &lm_fill_bad]() {
                    if (!pf_fill_host(E, R, ids + off, cnt, 0, bh0 + off, dhs, dhp,
                                      /*do_hs=*/true, /*do_hp=*/true, vis_view, pos0 + off))
                        lm_fill_bad.store(true, std::memory_order_release);
                });
            };
            int w0 = Ccap;
            bool w0_is_lm = false;
            bool w0_hp_async = false;
            int wslot = 0;
            {
                // §50.5 Wave 2e + Wave 7C determinism fix (GUARDRAILS §3.15):
                // Always select deterministic `target_w0 = min(n, lm_W)` (removing the wall-clock
                // `probe_ms < 28.0` branch that flipped Window-0 between `S>=2` fused AR/HC and
                // `S=1` unfused AR/HC under I/O jitter) and overlap Window-0 PLE (`hp_win`, kQ=4096)
                // + Window-1 fill asynchronously whenever `target_w0 >= 8192`.
                const int target_w0 = (n < lm_W) ? n : lm_W;
                const bool use_ovl_hp = (target_w0 >= 8192) && (g_nlayers >= 2) && !pf_env_on("GX_PF_NO_W0_OVL");
                w0 = target_w0;
                w0_is_lm = true;
                w0_hp_async = use_ovl_hp;
                if (w0_hp_async) {
                    const int woff0 = w0;
                    const int w1_cnt0 = (woff0 < n) ? ((n - woff0 < lm_W) ? (n - woff0) : lm_W) : 0;
                    lm_filler = std::thread([&E, &R, ids, w0, bh0, woff0, w1_cnt0, vis_view, pos0, &w0_hp_ready, &lm_fill_bad]() {
                        constexpr int kQ = 4096;
                        for (int q = 0; q < w0; q += kQ) {
                            const int qn = (w0 - q < kQ) ? (w0 - q) : kQ;
                            if (!pf_fill_host(E, R, ids + q, qn, 0, bh0 + q,
                                              nullptr, R.Lm.hp_win + (size_t)q * kE,
                                              /*do_hs=*/false, /*do_hp=*/true, nullptr, pos0 + q)) {
                                lm_fill_bad.store(true, std::memory_order_release);
                                return;
                            }
                            w0_hp_ready.store(q + qn, std::memory_order_release);
                        }
                        if (w1_cnt0 > 0) {
                            if (!pf_fill_host(E, R, ids + woff0, w1_cnt0, 0, bh0 + woff0,
                                              R.Lm.hs_win2, R.Lm.hp_win2, /*do_hs=*/true, /*do_hp=*/true,
                                              vis_view, pos0 + woff0)) {
                                lm_fill_bad.store(true, std::memory_order_release);
                            }
                        }
                    });
                }
                const double tf0 = pf_now();
                if (!pf_fill_host(E, R, ids, target_w0, 0, bh0, R.Lm.hs_win, R.Lm.hp_win,
                                  /*do_hs=*/true, /*do_hp=*/!use_ovl_hp, vis_view, pos0)) {
                    std::printf("prefill: LM window-0 host fill failed\n");
                    return 4;
                }
                pf_w_set(0, (pf_now() - tf0) * 1000.0);
            }
            auto win_sz = [&](int off) -> int {
                const int cap = lm_W;
                return (n - off < cap) ? (n - off) : cap;
            };
            int woff = w0;
            if (w0_is_lm) {
                wslot = 1;
                if (w0_hp_async) {
                    // Already launched before Window-0 hs_win dequant (kQ=4096 + Window-1 tail).
                } else if (woff < n) {
                    start_win_fill(woff, win_sz(woff), wslot);
                }
                if (!pf_lm_run(E, R, ids, w0, Ccap, pos0, R.Lm.hs_win, R.Lm.hp_win, 0,
                               w0_hp_async ? &w0_hp_ready : nullptr,
                               w0_hp_async ? &lm_fill_bad : nullptr, vis_view)) {
                    std::printf("prefill: LM window-0 failed\n");
                    return 4;
                }
                h2d_pending[0] = true;
            } else {
                if (woff < n) start_win_fill(woff, win_sz(woff), wslot);
                if (!pf_chunk_one(E, R, ids, w0, pos0, 0, vis_view)) {
                    std::printf("prefill: LM window-0 chunk failed\n");
                    return 4;
                }
            }
            while (woff < n) {
                const int wcnt = win_sz(woff);
                if (lm_filler.joinable()) {
                    const double tw0 = pf_now();
                    lm_filler.join();
                    pf_w_set(0, (pf_now() - tw0) * 1000.0);
                    if (lm_fill_bad.load()) {
                        std::printf("prefill: LM background host fill failed at pos %d\n", pos0 + woff);
                        return 4;
                    }
                }
                const int next_off = woff + wcnt;
                if (next_off < n) {
                    start_win_fill(next_off, win_sz(next_off), wslot ^ 1);
                }
                float* cur_hs = wslot ? R.Lm.hs_win2 : R.Lm.hs_win;
                float* cur_hp = wslot ? R.Lm.hp_win2 : R.Lm.hp_win;
                if (!pf_lm_run(E, R, ids + woff, wcnt, Ccap, pos0 + woff, cur_hs, cur_hp, wslot,
                               nullptr, nullptr, vis_view)) {
                    std::printf("prefill: layer-major window failed at pos %d\n", pos0 + woff);
                    return 4;
                }
                h2d_pending[wslot] = true;
                woff = next_off;
                wslot ^= 1;
            }
        } else {
            bool h2d_pending0 = false;
            for (int woff = 0; woff < n; woff += lm_W) {
                if (h2d_pending0) {
                    for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
                        if (R.Lm.h2d_done[0][r]) {
                            GXH(hipSetDevice(E.c[r].dev));
                            GXH(hipEventSynchronize(R.Lm.h2d_done[0][r]));
                        }
                    }
                    h2d_pending0 = false;
                }
                const int wcnt = (n - woff < lm_W) ? (n - woff) : lm_W;
                if (!pf_lm_run(E, R, ids + woff, wcnt, Ccap, pos0 + woff, nullptr, nullptr, 0,
                               nullptr, nullptr, vis_view)) {
                    std::printf("prefill: layer-major window failed at pos %d\n", pos0 + woff);
                    return 4;
                }
                h2d_pending0 = true;
            }
        }
        goto lm_done;
    }
    {
    int slot = 0;
    std::thread filler;
    struct ThreadJoinGuard {
        std::thread& t;
        ~ThreadJoinGuard() { if (t.joinable()) t.join(); }
    } fill_guard{filler};
    std::atomic<bool> fill_bad(false);
    auto push_hist = [&](const int64_t* tk, int nt) {
        for (int t = 0; t < nt; ++t) E.hist.push_back(tk[t]);
        return (int64_t)E.hist.size() - nt;
    };
    auto fill_sync = [&](const int64_t* tk, int nt, int sl, int32_t chunk_pos) {
        const int64_t bh = push_hist(tk, nt);
        const double tf0 = pf_now();
        const bool ok = pf_fill_host(E, R, tk, nt, sl, bh, nullptr, nullptr,
                                     /*do_hs=*/true, /*do_hp=*/true, vis_view, chunk_pos);
        pf_w_set(0, (pf_now() - tf0) * 1000.0);
        return ok;
    };
    {
        const int T0 = (n < Ccap) ? n : Ccap;
        if (!fill_sync(ids, T0, 0, pos0)) {
            std::printf("prefill: host fill failed\n");
            return 4;
        }
    }
    int pos = pos0;
    while (pos < pos0 + n) {
        const int T = (pos0 + n - pos) < Ccap ? (pos0 + n - pos) : Ccap;
        if (filler.joinable()) {
            const double tw0 = pf_now();
            filler.join();
            pf_w_set(0, (pf_now() - tw0) * 1000.0);
            if (fill_bad.load()) {
                std::printf("prefill: background host fill failed\n");
                return 4;
            }
        }
        // Wave 3A (A-18): spawn chunk c+1 host fill into slot^1 BEFORE launching chunk c on GPU!
        // E.hist is pre-pushed here on the main thread (pf_chunk_one never reads E.hist).
        const int next_pos = pos + T;
        if (pipe && next_pos < pos0 + n) {
            const int Tn = (pos0 + n - next_pos) < Ccap ? (pos0 + n - next_pos) : Ccap;
            const int64_t* tk = ids + (next_pos - pos0);
            const int next_sl = slot ^ 1;
            const int64_t bh = push_hist(tk, Tn);
            filler = std::thread([&E, &R, tk, Tn, next_sl, bh, vis_view, next_pos, &fill_bad]() {
                if (!pf_fill_host(E, R, tk, Tn, next_sl, bh, nullptr, nullptr,
                                  /*do_hs=*/true, /*do_hp=*/true, vis_view, next_pos))
                    fill_bad.store(true);
            });
        }
        if (!pf_chunk_one(E, R, ids + (pos - pos0), T, pos, slot, vis_view)) {
            std::printf("prefill: chunk failed at pos %d (T %d)\n", pos, T);
            return 4;
        }
        if (g_pf_chunk_hook) {
            const int ii = pos - pos0 + T;
            const int64_t nxt = (ii <= n - 2) ? ids[ii] : (int64_t)-1;
            g_pf_chunk_hook(E, ids + (pos - pos0), T, pos, nxt);
        }
        pos = next_pos;
        if (pos < pos0 + n) {
            if (pipe) {
                slot ^= 1;
            } else {
                const int Tn = (pos0 + n - pos) < Ccap ? (pos0 + n - pos) : Ccap;
                const int64_t* tk = ids + (pos - pos0);
                if (!fill_sync(tk, Tn, 0, pos)) {
                    std::printf("prefill: host fill failed\n");
                    return 4;
                }
                slot = 0;
            }
        }
    }
    }
lm_done:
    {
        const size_t ebytes = (size_t)gx::ActiveSpec::kLayers * (size_t)kLocE * sizeof(uint32_t);
        for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
            if (!R.pf_ecnt_dev[r] || !R.pf_ecnt_pin[r]) continue;
            GXH(hipSetDevice(E.c[r].dev));
            GXH(hipMemcpy(R.pf_ecnt_pin[r], R.pf_ecnt_dev[r], ebytes, hipMemcpyDeviceToHost));
        }
    }
    if (pf_t_on()) {
        const double tot = g_pft[0] + g_pft[1] + g_pft[2] + g_pft[3] + g_pft[4] + g_pft[5];
        std::printf("prefill attrib (card 0, ms): dense+HC %.1f | QSA+idx %.1f | GDN+SSM %.1f | "
                    "MoE %.1f | hc_write %.1f | AR %.1f | ar_xfer %.1f | sum %.1f\n",
                    g_pft[1], g_pft[3], g_pft[4], g_pft[5], g_pft[0], g_pft[2], g_pft_xfer, tot);
        std::fflush(stdout);
        for (int k = 0; k < 6; ++k) g_pft[k] = 0.0;
        g_pft_xfer = 0.0;
    }
    if (E.c[0].P.kv_page_slot != nullptr) {
        int* ep = g_err_pin();
        ep[0] = ep[1] = 0;
        for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
            GXH(hipSetDevice(E.c[r].dev));
            GXH(hipStreamSynchronize(E.st[r]));
            GXH(hipMemcpy(ep + r, E.c[r].P.errflag, 4, hipMemcpyDeviceToHost));
        }
        if (ep[0] || ep[1] || kv_pager_has_io_error()) {
            std::printf("!! prefill: KV pager I/O or watchdog error (err=%d/%d io_err=%d)\n",
                        ep[0], ep[1], (int)kv_pager_has_io_error());
            return 5;
        }
    }
    set_pos(E, pos0 + n);
    kv_pager_commit_pos(E, pos0 + n);
    const double el = pf_now() - t0;
    if (pf_max_on()) {
        uint32_t* hpin = nullptr;
        GXH(hipHostMalloc(&hpin, 2 * sizeof(uint32_t), hipHostMallocDefault));
        uint32_t h[2] = {0u, 0u};
        for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
            if (!R.C[r].dbgmax) continue;
            GXH(hipSetDevice(E.c[r].dev));
            hpin[0] = 0u;
            hpin[1] = 0u;
            GXH(hipMemcpy(hpin, R.C[r].dbgmax, 2 * sizeof(uint32_t), hipMemcpyDeviceToHost));
            if (hpin[0] > h[0]) h[0] = hpin[0];
            if (hpin[1] > h[1]) h[1] = hpin[1];
        }
        (void)hipHostFree(hpin);
        float f0 = 0.0f, f1 = 0.0f;
        std::memcpy(&f0, &h[0], sizeof(float));
        std::memcpy(&f1, &h[1], sizeof(float));
        std::printf("prefill[GX_PF_MAX]: max|pv| = %.6g | max|routed| = %.6g (all %d layers)\n",
                    (double)f0, (double)f1, g_nlayers);
        std::fflush(stdout);
    }
    if (pf_wall_on()) {
        const double wall = el * 1000.0;
        const double acc = g_pfw[0] + g_pfw[1] + g_pfw[2] + g_pfw[3] + g_pfw[4] + g_pfw[6];
        std::printf("prefill[GX_PF_WALL]: %.1f ms = fill_host %.1f | gpu_wait %.1f | xfer %.1f | "
                    "add_drain %.1f | final_sync %.1f | alloc %.1f | idx_p2p %.1f | "
                    "residual(enq+other) %.1f\n",
                    wall, g_pfw[0], g_pfw[1], g_pfw[2], g_pfw[3], g_pfw[4], g_pfw[5], g_pfw[6],
                    wall - acc);
        std::fflush(stdout);
    }
    if (ms) *ms = el * 1000.0;
    std::printf("prefill: WMMA chunk %d tok in %.3f ms (%.1f tok/s), Cint %d, %d chunks", n,
                el * 1000.0, (double)n / el, Ccap, (n + Ccap - 1) / Ccap);
    if (pos0 > 0) std::printf(" from %d", pos0);
    std::printf("\n");
    return 0;
    }  // else (!kNemoChonk95B)
}

static int pf_chunk_run(Engine& E, const int64_t* ids, int n, int chunk, double* ms,
                        const gx::vis::VisPrefillView* vis_view = nullptr) {
    return pf_chunk_run_at(E, ids, n, chunk, 0, ms, vis_view);
}

// v0.5.5 Track P1: --pf-loan-selftest (verifies borrowed-slot SDMA restore via FNV-1a + LT table guard).
static int pf_loan_selftest(Engine& E, void* const pool_vram[2], const int nres_l[2][64],
                            const int64_t vram_off[2][64], const int64_t stride[2][64], int nlayers) {
    if (!g_pfr || !g_pfr->ready) {
        std::printf("pf-loan-selftest: PfRun not initialized; allocating C=2048\n");
        if (!g_pfr) g_pfr = new PfRun{};
        if (!pf_run_alloc(*g_pfr, E, 2048)) return 2;
    }
    PfRun& R = *g_pfr;
    gx::v055::loan::LoanPlan plans[2];
    gx::v055::loan::HipPoolLoanTarget tgt{};
    const int req_slots = gx::v055::loan::pf_loan_env_slots();
    for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
        tgt.dev[r]           = E.c[r].dev;
        tgt.vram_base[r]     = static_cast<uint8_t*>(pool_vram[r]);
        tgt.dma_st[r]        = R.dma_st[r] ? R.dma_st[r] : E.st[r];
        tgt.dma_pin[r][0]    = static_cast<uint8_t*>(R.dma_pin[r][0]);
        tgt.dma_pin[r][1]    = static_cast<uint8_t*>(R.dma_pin[r][1]);
        tgt.dma_pin_bytes[r] = R.dma_pin_bytes[r];
        std::vector<gx::v055::loan::LayerPoolSlice> slices;
        for (int L = 0; L < nlayers && L < 64; ++L) {
            if (nres_l[r][L] <= 0 || stride[r][L] <= 0) continue;
            gx::v055::loan::LayerPoolSlice ls;
            ls.layer = L;
            ls.n_res_slots = nres_l[r][L];
            ls.vram_base_off = static_cast<uint64_t>(vram_off[r][L]);
            ls.slot_stride = static_cast<size_t>(stride[r][L]);
            slices.push_back(std::move(ls));
        }
        plans[r] = gx::v055::loan::build_tail_loan_plan(r, slices, req_slots);
    }
    // Temporary pinned bounce ONLY if PfRun had no cold-expert R.dma_pin (freed before exit).
    void* tmp_pin[2][2] = {{nullptr, nullptr}, {nullptr, nullptr}};
    for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
        if (!tgt.dma_pin[r][0] && plans[r].borrowed_slots > 0 && plans[r].max_slot_stride > 0) {
            const size_t pb = std::max<size_t>(4096u, plans[r].max_slot_stride);
            GXH(hipSetDevice(E.c[r].dev));
            for (int s = 0; s < 2; ++s) {
                GXH(hipHostMalloc(&tmp_pin[r][s], pb, hipHostMallocDefault));
                tgt.dma_pin[r][s] = static_cast<uint8_t*>(tmp_pin[r][s]);
            }
            tgt.dma_pin_bytes[r] = pb;
        }
    }
    int rc = 0;
    {
        gx::v055::loan::PfLoanSession sess;
        const auto ops = gx::v055::loan::make_hip_loan_ops(tgt);
        gx::v055::loan::LoanRestoreGuard guard(&sess, true);
        if (!sess.begin_borrow(gx::ActiveSpec::kTP, plans, ops, true)) {
            std::printf("pf-loan-selftest: FAIL begin_borrow\n");
            rc = 3;
        } else if (!guard.restore_now()) {
            std::printf("pf-loan-selftest: FAIL FNV-1a restore mismatch (ok=%llu bad=%llu)\n",
                        (unsigned long long)sess.stats().fnv_verified_ok,
                        (unsigned long long)sess.stats().fnv_verified_bad);
            rc = 4;
        } else {
            std::printf("pf-loan-selftest: PASS (slots=%d/%d, fnv_ok=%llu, fnv_bad=%llu, perm_pin=0 B, new_st=0)\n",
                        plans[0].borrowed_slots, (gx::ActiveSpec::kTP > 1) ? plans[1].borrowed_slots : 0,
                        (unsigned long long)sess.stats().fnv_verified_ok,
                        (unsigned long long)sess.stats().fnv_verified_bad);
        }
    }
    for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
        for (int s = 0; s < 2; ++s) {
            if (tmp_pin[r][s]) (void)hipHostFree(tmp_pin[r][s]);
        }
    }
    return rc;
}

}  // namespace pfch

using pfch::pf_fill_vis_borrow_info;
using pfch::pf_vis_copy_stream;

// entry point used by the test driver (declared before prefill_chunked_timed)
static int pf_chunk_run(Engine& E, const int64_t* ids, int n, int chunk, double* ms) {
    return pfch::pf_chunk_run(E, ids, n, chunk, ms, nullptr);
}

namespace pfch {
// ---------------------------------------------------------------- Â§44.26 stage gate
// One card, one token: run the shipped per-token driver for layer L and the chunk stage for the
// same layer on identical inputs, then report cos/maxabs per stage.  Without this the 48-laye
// pipeline only tells us "wrong", never "wrong here".
static double pf_cos2(const float* a, const float* b, int64_t n, double* mx) {
    double ab = 0.0, aa = 0.0, bb = 0.0, m = 0.0;
    for (int64_t i = 0; i < n; ++i) {
        const double x = a[i];
        const double y = b[i];
        ab += x * y;
        aa += x * x;
        bb += y * y;
        const double d = (x > y ? x - y : y - x);
        if (d > m) m = d;
    }
    if (mx) *mx = m;
    if (aa <= 0.0 || bb <= 0.0) return 0.0;
    return ab / std::sqrt(aa * bb);
}

static bool pf_grab(std::vector<float>& v, const float* dev, int64_t n) {
    v.resize((size_t)n);
    return hipMemcpy(v.data(), dev, (size_t)n * 4, hipMemcpyDeviceToHost) == hipSuccess;
}

static int pf_check(const char* what, int L, const std::vector<float>& mine,
                    const std::vector<float>& ref, double gate, int* bad) {
    double mx = 0.0;
    const double c = pf_cos2(mine.data(), ref.data(), (int64_t)mine.size(), &mx);
    const bool ok = (c >= gate);
    if (!ok) ++*bad;
    std::printf("  stage L=%2d %-10s cos %.8f maxabs %.5g gate %.3f %s\n", L, what, c, mx, gate,
                ok ? "PASS" : "FAIL");
    std::fflush(stdout);
    return ok ? 0 : 1;
}

// Compares, for one layer: PLE residual, hc_read site0, attention partial, hc_read site1, moe
// partial.  Both arms start from the same zeroed state and the same token embedding, so any
// difference is the chunk kernel itself.
// ---------------------------------------------------------------- GDN sub-step gate
// 44.26: when the whole-stage gate says "attention half is wrong", this bisects it: the shipped
// per-token sub-kernels are replayed one at a time (tq8 qkv -> k_gdn_conv -> tq8 agate ->
// k_gdn_ssm_fused -> tq8 ssmout) and each intermediate is compared against the chunk buffers.
static bool pf_grab16(std::vector<float>& v, const __half* dev, int64_t n) {
    std::vector<__half> h((size_t)n);
    if (hipMemcpy(h.data(), dev, (size_t)n * sizeof(__half), hipMemcpyDeviceToHost) != hipSuccess)
        return false;
    v.resize((size_t)n);
    for (int64_t i = 0; i < n; ++i) v[(size_t)i] = __half2float(h[(size_t)i]);
    return true;
}

static int pf_gdn_sub(Engine& E, int L, int* bad) {
    const int tok = 2235;
    const int nt = 1;
    hipStream_t s = E.st[0];
    PfRun& R = *g_pfr;
    PfC& C = R.C[0];
    const LayerAddr& LA = E.c[0].lay_h[(size_t)L];
    std::printf("== gdn sub-gate: layer %d ==\n", L);
    std::printf("  blobs qkv dm16=%d t=%u | agate dm16=%d t=%u | ssmout dm16=%d t=%u | shg dm16=%d t=%u\n",
                LA.qkv8.dm16, LA.t_qkv, LA.agate8.dm16, LA.t_agate, LA.ssmout8.dm16, LA.t_ssmout,
                LA.shg8.dm16, LA.t_shg);
    std::fflush(stdout);

    // ---------------- arm A: shipped sub-kernels, one step at a time
    std::vector<float> a_qkv, a_conv, a_z, a_ssm, a_bo;
    {
        reset_state(E);
        push_token(E, tok, true);
        GXH(hipSetDevice(E.c[0].dev));
        Args PA = pf_slice_args(E.c[0].P, L);
        tp2_hc_read(PA, LA, 0, s);
        if (!tq8(LA.qkv8, PA.mixed, PA.qkv, kQkvW, kE, s, "gdnsub_qkv")) {
            std::printf("  gdn sub: no qkv8 blob\n");
            return 1;
        }
        GXH(hipStreamSynchronize(s));
        pf_grab(a_qkv, PA.qkv, kQkvW);
        k_gdn_conv<<<gx::tp2::grd(kQkvW, 64), 64, 0, s>>>(PA);
        GXH(hipStreamSynchronize(s));
        pf_grab(a_conv, PA.y, kQkvW);
        if (!tq8(LA.agate8, PA.mixed, PA.z, kGateW, kE, s, "gdnsub_agate")) {
            std::printf("  gdn sub: no agate8 blob\n");
            return 1;
        }
        GXH(hipStreamSynchronize(s));
        pf_grab(a_z, PA.z, kGateW);
        k_gdn_ssm_fused<<<kVH, 128, 0, s>>>(PA);
        GXH(hipStreamSynchronize(s));
        pf_grab(a_ssm, PA.y, kGateW);
        if (!tq8(LA.ssmout8, PA.y, PA.block_out, kE, kGateW, s, "gdnsub_ssmout")) {
            std::printf("  gdn sub: no ssmout8 blob\n");
            return 1;
        }
        GXH(hipStreamSynchronize(s));
        pf_grab(a_bo, PA.block_out, kE);
    }

    // ---------------- arm B: chunk sub-steps, same state
    std::vector<float> b_qkv, b_conv, b_z, b_ssm, b_bo;
    {
        reset_state(E);
        push_token(E, tok, true);
        GXH(hipSetDevice(E.c[0].dev));
        g_pf_lay = &E.c[0].lay_h[(size_t)L];
        const Args A = pf_slice_args(E.c[0].P, L);
        std::printf("  blobs L=%d shg dm16=%d t=%u | shu dm16=%d t=%u | shd dm16=%d t=%u | router dm16=%d | qkv dm16=%d t=%u\n",
                    L, g_pf_lay->shg8.dm16, g_pf_lay->t_shg, g_pf_lay->shu8.dm16, g_pf_lay->t_shu,
                    g_pf_lay->shd8.dm16, g_pf_lay->t_shd, g_pf_lay->router8.dm16,
                    g_pf_lay->qkv8.dm16, g_pf_lay->t_qkv);
        std::fflush(stdout);
        {
            const Args A0 = pf_slice_args(E.c[0].P, L);
            GXH(hipMemcpy(C.R, A0.R, (size_t)kDh * 4, hipMemcpyDeviceToDevice));
            GXH(hipMemcpy(C.attn, A0.ple_emb, (size_t)kE * 4, hipMemcpyDeviceToDevice));
        }
        if (!pfc_hc_read(R, 0, A, 0, nt, s)) { std::printf("  gdn sub: hc_read failed\n"); return 2; }
        if (!pfc_cast(C.mixed, C.xh, (int64_t)nt * kE, s)) return 2;
        if (!pfc_gdn_stage(R, 0, A, nt, s)) { std::printf("  gdn sub: gdn stage failed\n"); return 2; }
        GXH(hipStreamSynchronize(s));
        pf_grab(b_qkv, C.qkv32, kQkvW);
        pf_grab(b_conv, C.y32, kQkvW);
        pf_grab(b_z, C.z32, kGateW);
        pf_grab(b_ssm, C.s32, kGateW);
        pf_grab(b_bo, C.bo, kE);
    }

    pf_check("gdn.qkv ", L, b_qkv, a_qkv, 0.999, bad);
    pf_check("gdn.conv", L, b_conv, a_conv, 0.999, bad);
    pf_check("gdn.z   ", L, b_z, a_z, 0.999, bad);
    pf_check("gdn.ssm ", L, b_ssm, a_ssm, 0.999, bad);
    pf_check("gdn.bo  ", L, b_bo, a_bo, 0.999, bad);
    return 0;
}

static int pf_stage_test(Engine& E, int reps) {
    g_pf_routed_wb = true;   // 45.7f: this path reads C.routed as FP32
    (void)reps;
    const int Ccap = 64;
    const int nt = 1;
    const int pos0 = 0;
    const int64_t tok = 2235;   // fixed token: any id whose PLE rows exist
    if (!g_pfr) g_pfr = new PfRun();
    PfRun& R = *g_pfr;
    if (!pf_run_alloc(R, E, Ccap)) {
        std::printf("prefill stage: scratch alloc failed\n");
        return 2;
    }
    Card& cd = E.c[0];
    hipStream_t s = E.st[0];
    int bad = 0;
    int lays[8] = {0, 1, 3, 0, 0, 0, 0, 0};
    int nlay = 3;
    if (const char* ev = getenv("GX_PF_LAYS")) {
        nlay = 0;
        const char* q = ev;
        while (*q && nlay < 8) {
            lays[nlay++] = atoi(q);
            while (*q && *q != ',') ++q;
            if (*q == ',') ++q;
        }
    }
    for (int li = 0; li < nlay; ++li) {
        const int L = lays[li];
        std::printf("== stage gate: layer %d (%s) ==\n", L, ((L % 4) == 3) ? "QSA" : "GDN");
        std::fflush(stdout);
        if (L == 0 && getenv("GX_PF_GDNSUB")) {
            if (pf_gdn_sub(E, 0, &bad) != 0) return 2;
        }
        std::fflush(stdout);
        GXH(hipSetDevice(cd.dev));

        // ---------------- arm A: shipped per-token drive
        reset_state(E);
        const size_t hist0 = E.hist.size();
        push_token(E, tok, true);
        GXH(hipSetDevice(cd.dev));
        Args& PA = E.c[0].P;
        gx::tp2::tp2_layer_phase(PA, E.c[0].lay_dev, E.c[0].lay_h.data(), E.c[0].conv_base,
                                 E.c[0].ssm_base, L, 0, s, nullptr);
        std::vector<float> mixedA0, boA0, RA;
        if (!pf_grab(mixedA0, PA.mixed, kE)) return 2;
        if (!pf_grab(boA0, PA.block_out, kE)) return 2;
        if (!pf_grab(RA, PA.R, kDh)) return 2;
        gx::tp2::tp2_layer_phase(PA, E.c[0].lay_dev, E.c[0].lay_h.data(), E.c[0].conv_base,
                                 E.c[0].ssm_base, L, 1, s, nullptr);
        std::vector<float> mixedA1, boA1;
        if (!pf_grab(mixedA1, PA.mixed, kE)) return 2;
        if (!pf_grab(boA1, PA.block_out, kE)) return 2;
        GXH(hipStreamSynchronize(s));

        // ---------------- arm B: chunk stages, same state and same residual
        E.hist.resize(hist0);
        reset_state(E);
        push_token(E, tok, true);
        GXH(hipSetDevice(cd.dev));
        PfC& C = R.C[0];
        GXH(hipMemcpy(C.R, PA.R, (size_t)kDh * 4, hipMemcpyDeviceToDevice));
        GXH(hipMemcpy(C.attn, PA.ple_emb, (size_t)kE * 4, hipMemcpyDeviceToDevice));
        g_pf_lay = &E.c[0].lay_h[(size_t)L];
        const Args A = pf_slice_args(E.c[0].P, L);
        std::printf("  blobs L=%d shg dm16=%d t=%u | shu dm16=%d t=%u | shd dm16=%d t=%u | router dm16=%d | qkv dm16=%d t=%u\n",
                    L, g_pf_lay->shg8.dm16, g_pf_lay->t_shg, g_pf_lay->shu8.dm16, g_pf_lay->t_shu,
                    g_pf_lay->shd8.dm16, g_pf_lay->t_shd, g_pf_lay->router8.dm16,
                    g_pf_lay->qkv8.dm16, g_pf_lay->t_qkv);
        std::fflush(stdout);
        if (L == 1) {
            if (!pfc_ple_stage(R, 0, A, nt, s)) { std::printf("  ple stage failed\n"); return 2; }
            std::vector<float> RB;
            if (!pf_grab(RB, C.R, kDh)) return 2;
            pf_check("ple.R", L, RB, RA, 0.999, &bad);
        }
        if (!pfc_hc_read(R, 0, A, 0, nt, s)) { std::printf("  hc_read0 failed\n"); return 2; }
        {
            std::vector<float> v;
            if (!pf_grab(v, C.mixed, kE)) return 2;
            pf_check("hc0.mixed", L, v, mixedA0, 0.999, &bad);
        }
        if (!pfc_cast(C.mixed, C.xh, (int64_t)nt * kE, s)) return 2;
        if ((L % 4) == 3) {
            if (!pfc_qsa_stage(R, 0, A, nt, pos0, s)) { std::printf("  qsa stage failed\n"); return 2; }
        } else {
            if (!pfc_gdn_stage(R, 0, A, nt, s)) { std::printf("  gdn stage failed\n"); return 2; }
        }
        {
            std::vector<float> v;
            if (!pf_grab(v, C.bo, kE)) return 2;
            pf_check("attn.bo", L, v, boA0, 0.999, &bad);
        }
        pfc_hc_write(C, nt, s);
        if (!pfc_hc_read(R, 0, A, 1, nt, s)) { std::printf("  hc_read1 failed\n"); return 2; }
        {
            std::vector<float> v;
            if (!pf_grab(v, C.mixed, kE)) return 2;
            pf_check("hc1.mixed", L, v, mixedA1, 0.999, &bad);
        }
        if (!pfc_cast(C.mixed, C.xh, (int64_t)nt * kE, s)) return 2;
        if (!pfc_moe_stage(R, 0, A, nt, s)) { std::printf("  moe stage failed\n"); return 2; }
        {
            std::vector<int> bid(16, -1);
            std::vector<float> bw(16, 0.f), br(kE, 0.f), mr(kE, 0.f);
            hipMemcpy(bid.data(), R.Mo[0].ids, 10 * sizeof(int), hipMemcpyDeviceToHost);
            hipMemcpy(bw.data(), R.Mo[0].rw, 10 * sizeof(float), hipMemcpyDeviceToHost);
            hipMemcpy(mr.data(), C.routed, (size_t)kE * 4, hipMemcpyDeviceToHost);
            hipMemcpy(br.data(), E.c[0].P.routed, (size_t)kE * 4, hipMemcpyDeviceToHost);
            std::printf("  moe ids mine:");
            for (int q = 0; q < 10; ++q) std::printf(" %d", bid[(size_t)q]);
            std::printf("\n  moe ids ref :");
            for (int q = 0; q < 10; ++q) std::printf(" %d", E.c[0].P.router_ids[q]);
            std::printf("\n  moe w mine: %.6f %.6f | ref: %.6f %.6f\n", bw[0], bw[1],
                        E.c[0].P.router_w[0], E.c[0].P.router_w[1]);
            double mx2 = 0.0;
            const double cr = pf_cos2(mr.data(), br.data(), kE, &mx2);
            std::printf("  moe routed cos %.8f maxabs %.5g\n", cr, mx2);
            std::vector<float> mbo(kE, 0.f), bbo(kE, 0.f), msh(kFF, 0.f), bsh(kFF, 0.f);
            hipMemcpy(mbo.data(), C.bo, (size_t)kE * 4, hipMemcpyDeviceToHost);
            hipMemcpy(bbo.data(), E.c[0].P.block_out, (size_t)kE * 4, hipMemcpyDeviceToHost);
            hipMemcpy(msh.data(), C.shh, (size_t)kFF * 4, hipMemcpyDeviceToHost);
            hipMemcpy(bsh.data(), E.c[0].P.sh_h, (size_t)kFF * 4, hipMemcpyDeviceToHost);
            for (int i = 0; i < kE; ++i) { mbo[(size_t)i] -= mr[(size_t)i]; bbo[(size_t)i] -= br[(size_t)i]; }
            double mx3 = 0.0, mx4 = 0.0;
            const double cs = pf_cos2(mbo.data(), bbo.data(), kE, &mx3);
            const double ch = pf_cos2(msh.data(), bsh.data(), kFF, &mx4);
            float gs[2] = {0.f, 0.f};
            hipMemcpy(gs, R.shg[0], sizeof(float), hipMemcpyDeviceToHost);
            std::printf("  moe shared cos %.8f maxabs %.5g | swiglu cos %.8f maxabs %.5g | shg %.6f vs %.6f\n",
                        cs, mx3, ch, mx4, gs[0], E.c[0].P.sh_gate[0]);
            std::fflush(stdout);
        }
        {
            std::vector<float> v;
            if (!pf_grab(v, C.bo, kE)) return 2;
            pf_check("moe.bo", L, v, boA1, 0.999, &bad);
        }
        GXH(hipStreamSynchronize(s));
    }
    std::printf("prefill stage gate: %s (%d bad)\n", bad ? "FAIL" : "PASS", bad);
    g_pf_routed_wb = false;   // 45.7g: nothing outside the stage test may see FP32 C.routed
    return bad ? 5 : 0;
}
}  // namespace pfch

static int pf_stage_test(Engine& E, int reps) { return pfch::pf_stage_test(E, reps); }

}  // namespace prefill
#endif  // !GX_ACTIVE_IS_GLIMMER15 && !GX_ACTIVE_IS_HY41
