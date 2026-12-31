// src/vision/vis_types.hpp — Shared v0.3.5 Vision & 3D Interleaved M-RoPE Contract
//
// Zero-dependency host+device header shared across:
//   - src/vision/mmproj_loader.hpp, image_preproc.hpp, qwen4_vit_cpu.hpp
//   - src/vision/qwen4_vit_hip.hip, vis_residency.hpp
//   - src/kernels/tp2_fast_decode.hip, tp2_batch.hip, decode_d1_batch.hip,
//     decode_d3_rollback.hip, decode_d4_treewy.hip, kv_v03_dc_box.hip
//   - src/prefill/tp2_prefill.hip, prefill_s503_fast.hip, prefill_w6d4_fast.hip
//   - src/serve/tokenizer.hpp, http_server.hpp, tests/test_tp2_fast.hip
//
// Hard invariants:
//   - 0 bytes added to gx::tp2::Args (sizeof(Args) == 1120 locked)
//   - 0-ULP identical to v0.3.0 when no images are active (delta == 0, open_grp.blk < 0)
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

#ifndef GX_VIS_HD
#  if defined(__HIPCC__) || defined(__CUDACC__)
#    define GX_VIS_HD __host__ __device__ __forceinline__
#  else
#    define GX_VIS_HD inline
#  endif
#endif

namespace gx {
namespace vis {

// Verified Qwen4-35B-A3B & Qwen3.8-Flash-Next vision special token IDs
static constexpr int32_t kTokVisionStart = 248053;
static constexpr int32_t kTokVisionEnd   = 248054;
static constexpr int32_t kTokImagePad    = 248056;
static constexpr int32_t kTokVideoPad    = 248057;

// Verified smart_resize pixel budgets (factor = patch(16) * spatial_merge(2) = 32)
static constexpr int64_t kDefaultMinPixels = 65536;     // 256x256   =   64 LLM tokens
static constexpr int64_t kDefaultMaxPixels = 2097152;   // ~1448x1448 = 2048 LLM tokens
static constexpr int64_t kConfigMaxPixels  = 16777216;  // 4096x4096 = 16384 LLM tokens

// Exact 3D Interleaved M-RoPE [11, 11, 10] axis selection for NEOX pair i in [0..31] (kNrot = 64):
//   T (0): 0,3,6,9,12,15,18,21,24,27,30 (11 pairs)
//   H (1): 1,4,7,10,13,16,19,22,25,28,31 (11 pairs)
//   W (2): 2,5,8,11,14,17,20,23,26,29    (10 pairs)
GX_VIS_HD int mrope_axis_for_pair(int i_pair) {
    return (i_pair < 30) ? (i_pair % 3) : ((i_pair == 31) ? 1 : 0);
}

// C18: Spec-parameterized 3D Interleaved M-RoPE axis selection supporting arbitrary
// `Spec::kMropeSection[3]` ({11,11,10} Qwen4, {12,10,10} Hy4.1, {0,0,0} 1D/NoPE families).
template <typename Spec>
GX_VIS_HD int mrope_axis_for_pair_spec(int i_pair) {
    if constexpr (!Spec::kUsesMrope) {
        (void)i_pair;
        return 0;
    } else if constexpr (Spec::kMropeSection[0] == 11 &&
                         Spec::kMropeSection[1] == 11 &&
                         Spec::kMropeSection[2] == 10) {
        return mrope_axis_for_pair(i_pair);
    } else {
        // General interleaved 3-axis M-RoPE layout (e.g. Hy4.1 {12, 10, 10}):
        // cycle T(0), H(1), W(2) while each axis has remaining quota, then assign remainder.
        const int s0 = Spec::kMropeSection[0];
        const int s1 = Spec::kMropeSection[1];
        const int s2 = Spec::kMropeSection[2];
        const int m3 = (s0 < s1 ? (s0 < s2 ? s0 : s2) : (s1 < s2 ? s1 : s2));
        if (i_pair < 3 * m3) return i_pair % 3;
        int rem = i_pair - 3 * m3;
        const int r0 = s0 - m3;
        const int r1 = s1 - m3;
        const int r2 = s2 - m3;
        if (r0 > 0 && r1 > 0) {
            const int m2 = (r0 < r1) ? r0 : r1;
            if (rem < 2 * m2) return (rem & 1) ? 1 : 0;
            rem -= 2 * m2;
            return (r0 > m2) ? 0 : 1;
        }
        if (r0 > 0 && r2 > 0) {
            const int m2 = (r0 < r2) ? r0 : r2;
            if (rem < 2 * m2) return (rem & 1) ? 2 : 0;
            rem -= 2 * m2;
            return (r0 > m2) ? 0 : 2;
        }
        if (r1 > 0 && r2 > 0) {
            const int m2 = (r1 < r2) ? r1 : r2;
            if (rem < 2 * m2) return (rem & 1) ? 2 : 1;
            rem -= 2 * m2;
            return (r1 > m2) ? 1 : 2;
        }
        if (r0 > 0) return 0;
        if (r1 > 0) return 1;
        return 2;
    }
}

struct MropePos3D {
    int32_t t;
    int32_t h;
    int32_t w;
};

GX_VIS_HD int32_t mrope_coord(const MropePos3D& p, int i_pair) {
    const int ax = mrope_axis_for_pair(i_pair);
    return (ax == 0) ? p.t : ((ax == 1) ? p.h : p.w);
}

// Straddling open 4-token QSAIndexer group (when a multimodal prompt ends with P % 4 != 0).
// blk >= 0 iff group `blk = P / 4` has a non-uniform 3D start position at token 4*blk; -1 = inactive.
struct MropeOpenGrp {
    int32_t blk;
    int32_t pos_t;
    int32_t pos_h;
    int32_t pos_w;
};

static constexpr MropeOpenGrp kInactiveOpenGrp{-1, 0, 0, 0};

// Group-first 3D M-RoPE coordinate for completed 4-token QSAIndexer block `blk` (for pos > 0).
GX_VIS_HD int32_t mrope_idx_grp_pos(int32_t blk, int i_pair,
                                    int32_t delta, const MropeOpenGrp& og) {
    if (blk == og.blk) {
        const int ax = mrope_axis_for_pair(i_pair);
        return (ax == 0) ? og.pos_t : ((ax == 1) ? og.pos_h : og.pos_w);
    }
    return 4 * blk + delta;
}

// Per-device global M-RoPE state (matches gx::tp2::kMaxBatchSlots == 32).
// Kept strictly outside gx::tp2::Args so sizeof(Args) == 1120 is invariant.
static constexpr int kMaxMropeSlots = 32;

struct MropeDevState {
    int32_t      delta;
    MropeOpenGrp open_grp;
    int32_t      slot_delta[kMaxMropeSlots];
    MropeOpenGrp slot_open[kMaxMropeSlots];
};

inline MropeDevState make_default_mrope_dev_state() {
    MropeDevState s{};
    s.delta = 0;
    s.open_grp = kInactiveOpenGrp;
    for (int i = 0; i < kMaxMropeSlots; ++i) {
        s.slot_delta[i] = 0;
        s.slot_open[i] = kInactiveOpenGrp;
    }
    return s;
}

// Dynamic mmproj residency modes (--mmproj-residency)
enum class ResidencyMode : int {
    kAuto = 0,
    kDram = 1,
    kNvme = 2,
    kVram = 3,
    kCpu  = 4,
};

inline const char* residency_mode_name(ResidencyMode m) {
    switch (m) {
        case ResidencyMode::kAuto: return "auto";
        case ResidencyMode::kDram: return "dram";
        case ResidencyMode::kNvme: return "nvme";
        case ResidencyMode::kVram: return "vram";
        case ResidencyMode::kCpu:  return "cpu";
    }
    return "unknown";
}

inline bool parse_residency_mode(const char* s, ResidencyMode& out) {
    if (!s) return false;
    if (std::strcmp(s, "auto") == 0) { out = ResidencyMode::kAuto; return true; }
    if (std::strcmp(s, "dram") == 0) { out = ResidencyMode::kDram; return true; }
    if (std::strcmp(s, "nvme") == 0) { out = ResidencyMode::kNvme; return true; }
    if (std::strcmp(s, "vram") == 0) { out = ResidencyMode::kVram; return true; }
    if (std::strcmp(s, "cpu")  == 0) { out = ResidencyMode::kCpu;  return true; }
    return false;
}

// Per-image span metadata inside an expanded prompt token sequence.
// Sorted strictly by tok_start, non-overlapping.
struct VisSpanKey {
    int32_t  tok_start = 0;   // logical index of first <|image_pad|> token
    int32_t  tok_len   = 0;   // h_m * w_m
    int32_t  h_m       = 0;   // merged LLM token rows (H_grid / 2)
    int32_t  w_m       = 0;   // merged LLM token cols (W_grid / 2)
    int32_t  emb_row0  = 0;   // row offset inside PromptVisData::emb_f32 (or -1 if cached)
    uint64_t hash_lo   = 0;   // 128-bit content hash over resized RGB + (h_m, w_m)
    uint64_t hash_hi   = 0;

    inline bool same_span_and_content(const VisSpanKey& o) const {
        return tok_start == o.tok_start && tok_len == o.tok_len &&
               h_m == o.h_m && w_m == o.w_m &&
               hash_lo == o.hash_lo && hash_hi == o.hash_hi;
    }
};

// Non-owning prefill view passed into pf_chunk_run_at / pf_fill_host / pf_fill_host_unsorted.
// When nullptr (or no images & prev_delta == 0 & prev_open.blk < 0), prefill is 0-ULP identical to v0.3.0.
struct VisPrefillView {
    const float*       emb_f32     = nullptr; // [total_llm, emb_dim] row-major FP32
    int32_t            total_llm   = 0;
    int32_t            emb_dim     = 0;
    const VisSpanKey*  spans       = nullptr; // sorted by tok_start, non-overlapping
    int32_t            n_spans     = 0;
    const MropePos3D*  pos3d       = nullptr; // host [n_pos3d] for logical tokens [pos3d_base .. pos3d_base + n_pos3d)
    int32_t            pos3d_base  = 0;
    int32_t            n_pos3d     = 0;
    int32_t            prev_delta  = 0;       // scalar delta carried from prior turns
    MropeOpenGrp       prev_open   = kInactiveOpenGrp;

    inline bool has_images() const {
        return emb_f32 != nullptr && spans != nullptr && n_spans > 0 && total_llm > 0;
    }

    inline bool needs_mrope() const {
        return (pos3d != nullptr && n_pos3d > 0) || prev_delta != 0 || prev_open.blk >= 0;
    }

    // Returns embedding row index in [0 .. total_llm-1] if logical token `tok_idx` is an image pad, else -1.
    inline int32_t find_emb_row(int32_t tok_idx) const {
        if (!has_images()) return -1;
        int lo = 0, hi = n_spans - 1;
        while (lo <= hi) {
            const int mid = lo + ((hi - lo) >> 1);
            const VisSpanKey& sp = spans[mid];
            if (tok_idx < sp.tok_start) {
                hi = mid - 1;
            } else if (tok_idx >= sp.tok_start + sp.tok_len) {
                lo = mid + 1;
            } else {
                const int32_t row = sp.emb_row0 + (tok_idx - sp.tok_start);
                return (row >= 0 && row < total_llm) ? row : -1;
            }
        }
        return -1;
    }
};

// Collision-proof multimodal longest common prefix across token IDs + VisSpanKeys.
// Prevents same-resolution distinct images from colliding on identical 248056 spans,
// and never splits mid-image.
template <typename IntT>
inline size_t lcp_len_vis(const std::vector<IntT>& a_ids,
                          const std::vector<VisSpanKey>& a_vis,
                          const std::vector<IntT>& b_ids,
                          const std::vector<VisSpanKey>& b_vis) {
    const size_t n = std::min(a_ids.size(), b_ids.size());
    size_t L = 0;
    while (L < n && a_ids[L] == b_ids[L]) ++L;
    if (a_vis.empty() && b_vis.empty()) return L;

    size_t ia = 0, ib = 0;
    while (ia < a_vis.size() || ib < b_vis.size()) {
        const bool has_a = (ia < a_vis.size()) && ((size_t)a_vis[ia].tok_start < L);
        const bool has_b = (ib < b_vis.size()) && ((size_t)b_vis[ib].tok_start < L);
        if (!has_a && !has_b) break;
        if (has_a && !has_b) {
            L = std::min(L, (size_t)a_vis[ia].tok_start);
            break;
        }
        if (!has_a && has_b) {
            L = std::min(L, (size_t)b_vis[ib].tok_start);
            break;
        }
        const VisSpanKey& sa = a_vis[ia];
        const VisSpanKey& sb = b_vis[ib];
        if (!sa.same_span_and_content(sb)) {
            L = std::min(L, (size_t)std::min(sa.tok_start, sb.tok_start));
            break;
        }
        const size_t span_end = (size_t)sa.tok_start + (size_t)sa.tok_len;
        if (span_end > L) {
            L = std::min(L, (size_t)sa.tok_start);
            break;
        }
        ++ia;
        ++ib;
    }
    return L;
}

// Closed-form scalar mrope_delta at any non-mid-image prefix length L.
inline int32_t mrope_delta_at_prefix(size_t L, const std::vector<VisSpanKey>& spans) {
    int32_t d = 0;
    for (const auto& sp : spans) {
        if ((size_t)sp.tok_start + (size_t)sp.tok_len > L) break;
        d += std::max(sp.h_m, sp.w_m) - sp.tok_len;
    }
    return d;
}

// Closed-form (mrope_delta, MropeOpenGrp) at any non-mid-image prefix length L.
// Safe under arbitrary PrefixCache / TailReplayCache rewinds.
// C3/C18: `idx_block_stride` defaults to 4 (Qwen4 block-4 indexer); non-block-4 specs pass <= 1.
inline void mrope_state_at_prefix(size_t L,
                                  const std::vector<VisSpanKey>& spans,
                                  int32_t& out_delta,
                                  MropeOpenGrp& out_open,
                                  int idx_block_stride = 4) {
    out_delta = mrope_delta_at_prefix(L, spans);
    out_open = kInactiveOpenGrp;
    if (idx_block_stride <= 1 || (L % (size_t)idx_block_stride) == 0u) return;

    const int32_t open_blk = (int32_t)(L / (size_t)idx_block_stride);
    const int32_t start_tok = open_blk * idx_block_stride;
    MropePos3D st_p{start_tok + out_delta, start_tok + out_delta, start_tok + out_delta};

    bool found_in_span = false;
    int32_t delta_before = 0;
    for (const auto& sp : spans) {
        if (start_tok < sp.tok_start) break;
        if (start_tok < sp.tok_start + sp.tok_len) {
            const int32_t p = sp.tok_start + delta_before;
            const int32_t idx = start_tok - sp.tok_start;
            const int32_t mr = (sp.w_m > 0) ? (idx / sp.w_m) : 0;
            const int32_t mc = (sp.w_m > 0) ? (idx % sp.w_m) : 0;
            st_p = MropePos3D{p, p + mr, p + mc};
            found_in_span = true;
            break;
        }
        delta_before += std::max(sp.h_m, sp.w_m) - sp.tok_len;
    }
    if (!found_in_span) {
        const int32_t p = start_tok + delta_before;
        st_p = MropePos3D{p, p, p};
    }

    const int32_t scalar_expected = 4 * open_blk + out_delta;
    if (st_p.t != scalar_expected || st_p.h != scalar_expected || st_p.w != scalar_expected) {
        out_open = MropeOpenGrp{open_blk, st_p.t, st_p.h, st_p.w};
    }
}

// Compute per-token 3D M-RoPE positions for turn slice [pos0 .. pos0 + n_toks),
// plus updated (out_delta, out_open) at pos0 + n_toks.
inline void build_mrope_positions(int32_t pos0,
                                  int32_t n_toks,
                                  const std::vector<VisSpanKey>& spans,
                                  int32_t prev_delta,
                                  const MropeOpenGrp& prev_open,
                                  std::vector<MropePos3D>& out_pos3d,
                                  int32_t& out_delta,
                                  MropeOpenGrp& out_open) {
    out_pos3d.resize((size_t)n_toks);
    int32_t cur_pos = pos0 + prev_delta;
    size_t si = 0;
    while (si < spans.size() && spans[si].tok_start + spans[si].tok_len <= pos0) ++si;

    int32_t t = 0;
    while (t < n_toks) {
        const int32_t gpos = pos0 + t;
        if (si < spans.size() && spans[si].tok_start == gpos) {
            const VisSpanKey& sp = spans[si];
            const int32_t p = cur_pos;
            const int32_t hm = sp.h_m;
            const int32_t wm = sp.w_m;
            int32_t k = 0;
            for (int32_t mr = 0; mr < hm && (t + k) < n_toks; ++mr) {
                for (int32_t mc = 0; mc < wm && (t + k) < n_toks; ++mc) {
                    out_pos3d[(size_t)(t + k)] = MropePos3D{p, p + mr, p + mc};
                    ++k;
                }
            }
            cur_pos = p + std::max(hm, wm);
            t += k;
            ++si;
        } else {
            out_pos3d[(size_t)t] = MropePos3D{cur_pos, cur_pos, cur_pos};
            ++cur_pos;
            ++t;
        }
    }

    const int32_t total_end = pos0 + n_toks;
    out_delta = cur_pos - total_end;

    out_open = kInactiveOpenGrp;
    if ((total_end & 3) != 0) {
        const int32_t open_blk = total_end >> 2;
        const int32_t start_tok = open_blk << 2;
        MropePos3D st_p{start_tok + out_delta, start_tok + out_delta, start_tok + out_delta};
        if (start_tok >= pos0) {
            st_p = out_pos3d[(size_t)(start_tok - pos0)];
        } else if (prev_open.blk == open_blk) {
            st_p = MropePos3D{prev_open.pos_t, prev_open.pos_h, prev_open.pos_w};
        } else {
            st_p = MropePos3D{start_tok + prev_delta, start_tok + prev_delta, start_tok + prev_delta};
        }
        const int32_t scalar_expected = 4 * open_blk + out_delta;
        if (st_p.t != scalar_expected || st_p.h != scalar_expected || st_p.w != scalar_expected) {
            out_open = MropeOpenGrp{open_blk, st_p.t, st_p.h, st_p.w};
        }
    }
}

// ---------------------------------------------------------------------------
// Shared Vision Pipeline Contract Structs (Loader <-> HIP ViT <-> Serve/CLI)
// ---------------------------------------------------------------------------

// GGML type constants relevant to mmproj GGUFs
static constexpr uint32_t kGgmlTypeF32   = 0;
static constexpr uint32_t kGgmlTypeF16   = 1;
static constexpr uint32_t kGgmlTypeQ4_0  = 2;
static constexpr uint32_t kGgmlTypeQ5_0  = 6;
static constexpr uint32_t kGgmlTypeQ5_1  = 7;
static constexpr uint32_t kGgmlTypeQ8_0  = 8;
static constexpr uint32_t kGgmlTypeQ4_K  = 12;
static constexpr uint32_t kGgmlTypeBF16  = 30;
static constexpr uint32_t kGgmlTypeMXFP4 = 39;

struct MmprojTensorInfo {
    std::string name;
    uint64_t    abs_off = 0;   // absolute byte offset in mmproj GGUF file (data_offset + rel_off)
    uint64_t    nbytes  = 0;
    uint32_t    type    = 0;   // GGML tensor type id
    uint32_t    ndims   = 0;
    int64_t     ne[4]   = {1, 1, 1, 1};
};

// 4 KiB-aligned contiguous disk span covering a single ViT block (12 tensors) or PatchMerger (4 tensors).
// Enables unmodified stock .gguf streaming via O_DIRECT / io_uring / HipFile P2P with n_posix_rd == 0.
struct MmprojBlockSpan {
    int32_t  blk         = -1; // 0..26 for ViT blocks, -2 for PatchMerger (mm.0/mm.2)
    uint64_t aligned_off = 0;  // 4096-byte aligned file offset <= min(tensor.abs_off)
    uint64_t aligned_len = 0;  // 4096-byte aligned byte length >= max(tensor_end) - aligned_off
    uint64_t min_off     = 0;
    uint64_t max_end     = 0;
};

struct MmprojMeta {
    int32_t depth               = 27;
    int32_t hidden              = 1152;
    int32_t heads               = 16;
    int32_t head_dim            = 72;
    int32_t rot_dim             = 36;
    int32_t ffn_hidden          = 4304; // read dynamically from v.blk.0.ffn_up.weight ne[1] (4304 or 4352)
    int32_t patch_size          = 16;
    int32_t temporal_patch_size = 2;
    int32_t spatial_merge       = 2;
    int32_t num_pos             = 2304; // 48 * 48
    int32_t pos_grid            = 48;
    int32_t out_dim             = 2048; // 2048 for 35B, 2560 for QFN
    float   ln_eps              = 1e-6f;
    float   rope_theta          = 10000.0f;
    float   img_mean[3]         = {0.5f, 0.5f, 0.5f};
    float   img_std[3]          = {0.5f, 0.5f, 0.5f};
    bool    has_deepstack       = false;
};

struct DecodedImage {
    int                  w = 0;
    int                  h = 0;
    std::vector<uint8_t> rgb; // [h * w * 3], tightly packed RGB8
};

struct PreprocImage {
    int32_t              orig_w = 0, orig_h = 0;
    int32_t              h_px = 0, w_px = 0;
    int32_t              h_grid = 0, w_grid = 0;
    int32_t              h_m = 0, w_m = 0;
    int32_t              n_raw = 0;   // h_grid * w_grid
    int32_t              n_llm = 0;   // h_m * w_m = n_raw / 4
    uint64_t             hash_lo = 0; // 128-bit content hash over resized RGB + (h_m, w_m)
    uint64_t             hash_hi = 0;
    std::vector<float>   patches_chw; // [n_raw * 768] in pre-ViT 2x2 merge order, [C=3, H=16, W=16] planar
    std::vector<int32_t> grid_h;      // [n_raw] raw patch row gh in [0..h_grid-1]
    std::vector<int32_t> grid_w;      // [n_raw] raw patch col gw in [0..w_grid-1]
};

struct PackedImageBatch {
    int32_t              total_raw = 0;
    int32_t              total_llm = 0;
    std::vector<int32_t> cu_seqlens; // [M + 1], cumulative raw patch offsets
    std::vector<int32_t> grid_h;     // [total_raw]
    std::vector<int32_t> grid_w;     // [total_raw]
    std::vector<int32_t> img_h_grid; // [M]
    std::vector<int32_t> img_w_grid; // [M]
    std::vector<float>   patches_chw;// [total_raw * 768]
};

// Decoupled PfRun borrow descriptor (populated from pf_get_borrow_segs without circular includes)
static constexpr int kMaxVisBorrowSegs = 36;
struct PfBorrowInfo {
    void*   seg_ptr[kMaxVisBorrowSegs]   = {};
    size_t  seg_bytes[kMaxVisBorrowSegs] = {};
    int     n_segs                       = 0;
    void*   dma_pin[2]                   = {nullptr, nullptr};
    size_t  dma_pin_bytes                = 0;
};

struct VisRuntimeConfig {
    std::string   mmproj_path;
    ResidencyMode residency  = ResidencyMode::kAuto;
    int64_t       min_pixels = kDefaultMinPixels;
    int64_t       max_pixels = kDefaultMaxPixels;
};

struct VisEncodeStats {
    double        encode_ms      = 0.0;
    ResidencyMode used_mode      = ResidencyMode::kAuto;
    uint64_t      n_hip_malloc   = 0;
    uint64_t      n_hip_free     = 0;
    uint64_t      n_posix_rd     = 0;
    uint64_t      n_nvme_bytes   = 0;
    int32_t       n_images       = 0;
    int32_t       total_raw      = 0;
    int32_t       total_llm      = 0;
};

} // namespace vis
} // namespace gx
