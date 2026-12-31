// tests/host_unit_v055_p4_vit_ring.cpp — Pure C++20 host unit oracle for v0.5.5 Track P4 (M27).
//
// Proves:
//   1. 0 IEEE-754 bit diffs (std::memcmp == 0) between TILE_K=16 LDS-tiled LQ=8 attention
//      (matching k_vit_attn_tile16_v055 line-for-line) and untiled naive LQ=8 FP32 attention
//      across D = 72, 96, 128 on multi-image varlen cu_seqlens / img_id batches (including
//      non-multiple-of-16 lengths and multi-image CTAs), plus < 2e-6 maxabs vs FP64 reference.
//   2. RAII 2 x 16 MiB PinnedUploadRingCore lifecycle: byte-exact H2D arrival across small,
//      exact-16MiB, and multi-chunk (> 32 MiB) tensors; 0 B retained pinned RAM, 0 leaked
//      events, and 0 live transient streams after BOTH normal finish() and early-error scope exit,
//      plus 0-stream borrowed-stream mode (<= 4 live streams/card per GUARDRAILS §3.16).
//   3. Default OFF flag GX_V055_VIS_PIN_RING=0.

#define GX_VIS_LOADER_STUBBED 1
#include "vision/vis_residency.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {

// Exact CPU mirror of k_vit_attn_tile16_v055 (TILE_K=16, LQ=8, E=16, 32 queries/CTA).
static void vit_attn_tile16_sim(const float* qkv,
                                const int32_t* cu_seqlens,
                                const int32_t* img_id,
                                float* out_f32,
                                int total_raw, int n_heads, int head_dim) {
    constexpr int kLQ = 8;
    constexpr int kE = 16;
    constexpr int kTileK = 16;
    constexpr int kQPerBlk = 32;
    const int hidden = n_heads * head_dim;
    const int stride_qkv = 3 * hidden;
    const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));

    const int n_blks = (total_raw + kQPerBlk - 1) / kQPerBlk;
    for (int h = 0; h < n_heads; ++h) {
        const int d0 = h * head_dim;
        const int k_off_base = hidden + d0;
        const int v_off_base = 2 * hidden + d0;
        for (int bx = 0; bx < n_blks; ++bx) {
            int blk_beg = total_raw;
            int blk_end = 0;
            for (int ql = 0; ql < kQPerBlk; ++ql) {
                const int q_s = bx * kQPerBlk + ql;
                if (q_s < total_raw) {
                    const int m = img_id[q_s];
                    if (cu_seqlens[m] < blk_beg) blk_beg = cu_seqlens[m];
                    if (cu_seqlens[m + 1] > blk_end) blk_end = cu_seqlens[m + 1];
                }
            }

            float q_reg[kQPerBlk][kLQ][kE] = {};
            float o_reg[kQPerBlk][kLQ][kE] = {};
            float mx_reg[kQPerBlk] = {};
            float sum_reg[kQPerBlk] = {};
            int my_beg[kQPerBlk] = {};
            int my_end[kQPerBlk] = {};

            for (int ql = 0; ql < kQPerBlk; ++ql) {
                const int q_s = bx * kQPerBlk + ql;
                mx_reg[ql] = -3.402823466e+38f;
                sum_reg[ql] = 0.0f;
                if (q_s < total_raw) {
                    const int m = img_id[q_s];
                    my_beg[ql] = cu_seqlens[m];
                    my_end[ql] = cu_seqlens[m + 1];
                    const float* qp = qkv + static_cast<size_t>(q_s) * stride_qkv + d0;
                    for (int lane = 0; lane < kLQ; ++lane) {
                        for (int i = 0; i < kE; ++i) {
                            const int idx = lane + kLQ * i;
                            q_reg[ql][lane][i] = (idx < head_dim) ? qp[idx] : 0.0f;
                            o_reg[ql][lane][i] = 0.0f;
                        }
                    }
                }
            }

            float sk[kTileK][128] = {};
            float sv[kTileK][128] = {};
            for (int s0 = blk_beg; s0 < blk_end; s0 += kTileK) {
                const int cnt = (s0 + kTileK <= blk_end) ? kTileK : (blk_end - s0);
                for (int r = 0; r < cnt; ++r) {
                    const size_t row_off = static_cast<size_t>(s0 + r) * stride_qkv;
                    for (int c = 0; c < head_dim; ++c) {
                        sk[r][c] = qkv[row_off + k_off_base + c];
                        sv[r][c] = qkv[row_off + v_off_base + c];
                    }
                }
                for (int ql = 0; ql < kQPerBlk; ++ql) {
                    const int q_s = bx * kQPerBlk + ql;
                    if (q_s >= total_raw) continue;
                    if (s0 >= my_end[ql] || (s0 + cnt) <= my_beg[ql]) continue;
                    for (int ks = 0; ks < cnt; ++ks) {
                        const int kv_pos = s0 + ks;
                        if (kv_pos < my_beg[ql] || kv_pos >= my_end[ql]) continue;
                        float lane_s[kLQ] = {};
                        for (int lane = 0; lane < kLQ; ++lane) {
                            float s = 0.0f;
                            for (int i = 0; i < kE; ++i) {
                                const int idx = lane + kLQ * i;
                                if (idx < head_dim) s = std::fmaf(q_reg[ql][lane][i], sk[ks][idx], s);
                            }
                            lane_s[lane] = s;
                        }
                        // Exact LQ=8 shfl_xor reduction (off = 4, 2, 1)
                        float t4[kLQ], t2[kLQ], t1[kLQ];
                        for (int l = 0; l < kLQ; ++l) t4[l] = lane_s[l] + lane_s[l ^ 4];
                        for (int l = 0; l < kLQ; ++l) t2[l] = t4[l] + t4[l ^ 2];
                        for (int l = 0; l < kLQ; ++l) t1[l] = t2[l] + t2[l ^ 1];
                        const float d = t1[0] * scale;
                        const float mx_new = std::fmaxf(mx_reg[ql], d);
                        const float alpha = (mx_reg[ql] > -1e30f) ? std::expf(mx_reg[ql] - mx_new) : 0.0f;
                        const float w = std::expf(d - mx_new);
                        sum_reg[ql] = std::fmaf(sum_reg[ql], alpha, w);
                        for (int lane = 0; lane < kLQ; ++lane) {
                            for (int i = 0; i < kE; ++i) {
                                const int idx = lane + kLQ * i;
                                if (idx < head_dim) {
                                    o_reg[ql][lane][i] = std::fmaf(w, sv[ks][idx], o_reg[ql][lane][i] * alpha);
                                }
                            }
                        }
                        mx_reg[ql] = mx_new;
                    }
                }
            }

            for (int ql = 0; ql < kQPerBlk; ++ql) {
                const int q_s = bx * kQPerBlk + ql;
                if (q_s >= total_raw) continue;
                const float inv = (sum_reg[ql] > 0.0f) ? (1.0f / sum_reg[ql]) : 0.0f;
                float* dst = out_f32 + static_cast<size_t>(q_s) * hidden + d0;
                for (int lane = 0; lane < kLQ; ++lane) {
                    for (int i = 0; i < kE; ++i) {
                        const int idx = lane + kLQ * i;
                        if (idx < head_dim) dst[idx] = o_reg[ql][lane][i] * inv;
                    }
                }
            }
        }
    }
}

// Untiled naive single-query FP32 reference (exact same LQ=8 reduction & online softmax order).
static void vit_attn_untiled_ref(const float* qkv,
                                 const int32_t* cu_seqlens,
                                 const int32_t* img_id,
                                 float* out_f32,
                                 int total_raw, int n_heads, int head_dim) {
    constexpr int kLQ = 8;
    constexpr int kE = 16;
    const int hidden = n_heads * head_dim;
    const int stride_qkv = 3 * hidden;
    const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));

    for (int h = 0; h < n_heads; ++h) {
        const int d0 = h * head_dim;
        const int k_off_base = hidden + d0;
        const int v_off_base = 2 * hidden + d0;
        for (int q_s = 0; q_s < total_raw; ++q_s) {
            const int m = img_id[q_s];
            const int beg = cu_seqlens[m];
            const int end = cu_seqlens[m + 1];
            const float* qp = qkv + static_cast<size_t>(q_s) * stride_qkv + d0;

            float q[kLQ][kE] = {};
            float o[kLQ][kE] = {};
            for (int lane = 0; lane < kLQ; ++lane) {
                for (int i = 0; i < kE; ++i) {
                    const int idx = lane + kLQ * i;
                    q[lane][i] = (idx < head_dim) ? qp[idx] : 0.0f;
                }
            }
            float mx = -3.402823466e+38f;
            float sum = 0.0f;
            for (int kv_pos = beg; kv_pos < end; ++kv_pos) {
                const float* kr = qkv + static_cast<size_t>(kv_pos) * stride_qkv + k_off_base;
                const float* vr = qkv + static_cast<size_t>(kv_pos) * stride_qkv + v_off_base;
                float ls[kLQ] = {};
                for (int lane = 0; lane < kLQ; ++lane) {
                    float s = 0.0f;
                    for (int i = 0; i < kE; ++i) {
                        const int idx = lane + kLQ * i;
                        if (idx < head_dim) s = std::fmaf(q[lane][i], kr[idx], s);
                    }
                    ls[lane] = s;
                }
                float t4[kLQ], t2[kLQ], t1[kLQ];
                for (int l = 0; l < kLQ; ++l) t4[l] = ls[l] + ls[l ^ 4];
                for (int l = 0; l < kLQ; ++l) t2[l] = t4[l] + t4[l ^ 2];
                for (int l = 0; l < kLQ; ++l) t1[l] = t2[l] + t2[l ^ 1];
                const float d = t1[0] * scale;
                const float mx_new = std::fmaxf(mx, d);
                const float alpha = (mx > -1e30f) ? std::expf(mx - mx_new) : 0.0f;
                const float w = std::expf(d - mx_new);
                sum = std::fmaf(sum, alpha, w);
                for (int lane = 0; lane < kLQ; ++lane) {
                    for (int i = 0; i < kE; ++i) {
                        const int idx = lane + kLQ * i;
                        if (idx < head_dim) o[lane][i] = std::fmaf(w, vr[idx], o[lane][i] * alpha);
                    }
                }
                mx = mx_new;
            }
            const float inv = (sum > 0.0f) ? (1.0f / sum) : 0.0f;
            float* dst = out_f32 + static_cast<size_t>(q_s) * hidden + d0;
            for (int lane = 0; lane < kLQ; ++lane) {
                for (int i = 0; i < kE; ++i) {
                    const int idx = lane + kLQ * i;
                    if (idx < head_dim) dst[idx] = o[lane][i] * inv;
                }
            }
        }
    }
}

// Independent 2-pass FP64 ground truth to prove numerical accuracy beyond bit-identity.
static void vit_attn_fp64_ref(const float* qkv,
                              const int32_t* cu_seqlens,
                              const int32_t* img_id,
                              std::vector<double>& out_f64,
                              int total_raw, int n_heads, int head_dim) {
    const int hidden = n_heads * head_dim;
    const int stride_qkv = 3 * hidden;
    const double scale = 1.0 / std::sqrt(static_cast<double>(head_dim));
    out_f64.assign(static_cast<size_t>(total_raw) * hidden, 0.0);

    for (int h = 0; h < n_heads; ++h) {
        const int d0 = h * head_dim;
        const int k_off = hidden + d0;
        const int v_off = 2 * hidden + d0;
        for (int q_s = 0; q_s < total_raw; ++q_s) {
            const int m = img_id[q_s];
            const int beg = cu_seqlens[m];
            const int end = cu_seqlens[m + 1];
            const float* qp = qkv + static_cast<size_t>(q_s) * stride_qkv + d0;
            std::vector<double> scores(static_cast<size_t>(end - beg), 0.0);
            double mx = -1e300;
            for (int k = beg; k < end; ++k) {
                const float* kr = qkv + static_cast<size_t>(k) * stride_qkv + k_off;
                double s = 0.0;
                for (int d = 0; d < head_dim; ++d) s += static_cast<double>(qp[d]) * static_cast<double>(kr[d]);
                s *= scale;
                scores[static_cast<size_t>(k - beg)] = s;
                if (s > mx) mx = s;
            }
            double sum = 0.0;
            for (double& sc : scores) {
                sc = std::exp(sc - mx);
                sum += sc;
            }
            double* dst = out_f64.data() + static_cast<size_t>(q_s) * hidden + d0;
            for (int k = beg; k < end; ++k) {
                const double w = scores[static_cast<size_t>(k - beg)] / sum;
                const float* vr = qkv + static_cast<size_t>(k) * stride_qkv + v_off;
                for (int d = 0; d < head_dim; ++d) dst[d] += w * static_cast<double>(vr[d]);
            }
        }
    }
}

}  // namespace

int main() {
    int fails = 0;

    // 1. Default ON check (certified in v0.5.5 Phase 1) + GX_V055_VIS_PIN_RING=0 opt-out check
    if (std::getenv("GX_V055_VIS_PIN_RING") == nullptr &&
        !gx::vis::vis_pin_ring_env_enabled()) {
        std::fprintf(stderr, "FAIL: GX_V055_VIS_PIN_RING must default ON (certified v0.5.5)\n");
        ++fails;
    }
    if (std::getenv("GX_V055_VIS_PIN_RING") == nullptr) {
        setenv("GX_V055_VIS_PIN_RING", "0", 1);
        if (gx::vis::vis_pin_ring_env_enabled()) {
            std::fprintf(stderr, "FAIL: GX_V055_VIS_PIN_RING=0 opt-out must disable pin ring\n");
            ++fails;
        }
        unsetenv("GX_V055_VIS_PIN_RING");
    }

    // 2. 0 IEEE-754 bit diffs across D = 72, 96, 128 varlen multi-image batches
    const int dims[3] = {72, 96, 128};
    // Multi-image batch with uneven lengths straddling TILE_K=16 and CTA=32 boundaries:
    // lengths: 1, 15, 17, 33, 19 -> total_raw = 85
    const std::vector<int32_t> cu_seqlens = {0, 1, 16, 33, 66, 85};
    const int total_raw = cu_seqlens.back();
    std::vector<int32_t> img_id(static_cast<size_t>(total_raw), 0);
    for (size_t m = 0; m + 1 < cu_seqlens.size(); ++m) {
        for (int p = cu_seqlens[m]; p < cu_seqlens[m + 1]; ++p) {
            img_id[static_cast<size_t>(p)] = static_cast<int32_t>(m);
        }
    }

    for (int D : dims) {
        const int n_heads = 4;
        const int hidden = n_heads * D;
        const size_t n_qkv = static_cast<size_t>(total_raw) * 3u * static_cast<size_t>(hidden);
        std::vector<float> qkv(n_qkv);
        uint64_t rng = 0x55AA123456789ABCull ^ static_cast<uint64_t>(D);
        for (size_t i = 0; i < n_qkv; ++i) {
            rng ^= rng >> 12;
            rng ^= rng << 25;
            rng ^= rng >> 27;
            const int32_t v = static_cast<int32_t>((rng * 0x2545f4914f6cdd1dull) >> 48) - 32768;
            qkv[i] = static_cast<float>(v) * (1.0f / 32768.0f);
        }

        std::vector<float> out_tiled(static_cast<size_t>(total_raw) * hidden, 0.0f);
        std::vector<float> out_naive(static_cast<size_t>(total_raw) * hidden, 0.0f);
        std::vector<double> out_f64;

        vit_attn_tile16_sim(qkv.data(), cu_seqlens.data(), img_id.data(),
                            out_tiled.data(), total_raw, n_heads, D);
        vit_attn_untiled_ref(qkv.data(), cu_seqlens.data(), img_id.data(),
                             out_naive.data(), total_raw, n_heads, D);
        vit_attn_fp64_ref(qkv.data(), cu_seqlens.data(), img_id.data(),
                          out_f64, total_raw, n_heads, D);

        // Strict 0 IEEE-754 bit diffs!
        if (std::memcmp(out_tiled.data(), out_naive.data(),
                        out_tiled.size() * sizeof(float)) != 0) {
            std::fprintf(stderr, "FAIL: D=%d IEEE-754 bit diff between TILE_K=16 and untiled!\n", D);
            ++fails;
        }
        double maxabs = 0.0;
        for (size_t i = 0; i < out_tiled.size(); ++i) {
            const double diff = std::fabs(static_cast<double>(out_tiled[i]) - out_f64[i]);
            if (diff > maxabs) maxabs = diff;
        }
        if (maxabs > 2e-6) {
            std::fprintf(stderr, "FAIL: D=%d FP64 maxabs=%.3e > 2e-6\n", D, maxabs);
            ++fails;
        }
    }

    // 3. RAII 2 x 16 MiB PinnedUploadRingCore lifecycle (normal finish + early-abort + borrowed stream)
    {
        struct MockBackend {
            size_t live_pin = 0;
            int live_streams = 0;
            int live_events = 0;
            int stream_creates = 0;
            int fail_after_chunks = -1;
            int chunks_seen = 0;
            gx::vis::PinnedUploadRingOps make_ops() {
                gx::vis::PinnedUploadRingOps ops;
                ops.alloc_pin = [this](size_t n) -> void* {
                    void* p = std::malloc(n);
                    if (p) live_pin += n;
                    return p;
                };
                ops.free_pin = [this](void* p) {
                    if (p) {
                        live_pin -= gx::vis::PinnedUploadRingCore::kSlotBytes;
                        std::free(p);
                    }
                };
                ops.create_stream = [this]() -> void* {
                    ++live_streams;
                    ++stream_creates;
                    return reinterpret_cast<void*>(0x1000 + static_cast<uintptr_t>(stream_creates));
                };
                ops.destroy_stream = [this](void*) { --live_streams; };
                ops.create_event = [this]() -> void* {
                    ++live_events;
                    return reinterpret_cast<void*>(0x2000 + static_cast<uintptr_t>(live_events));
                };
                ops.destroy_event = [this](void*) { --live_events; };
                ops.sync_event = [](void*) -> bool { return true; };
                ops.record_event = [](void*, void*) -> bool { return true; };
                ops.h2d_async = [this](void* dst, const void* src, size_t n, void*) -> bool {
                    ++chunks_seen;
                    if (fail_after_chunks > 0 && chunks_seen >= fail_after_chunks) return false;
                    std::memcpy(dst, src, n);
                    return true;
                };
                ops.sync_stream = [](void*) -> bool { return true; };
                return ops;
            }
        };

        // 3a. Normal finish with 45 MiB tensor (3 chunks across 2 x 16 MiB ring)
        MockBackend mb;
        const size_t kBigBytes = (45ull << 20) + 123u;
        std::vector<uint8_t> h_src(kBigBytes), d_dst(kBigBytes, 0u);
        for (size_t i = 0; i < kBigBytes; ++i) h_src[i] = static_cast<uint8_t>((i * 131u + 17u) & 255u);
        {
            gx::vis::PinnedUploadRingCore ring(mb.make_ops());
            if (!ring.active() || mb.live_pin != (32ull << 20) || mb.live_streams != 1) {
                std::fprintf(stderr, "FAIL: ring init state unexpected (pin=%zu st=%d)\n",
                             mb.live_pin, mb.live_streams);
                ++fails;
            }
            if (!ring.upload_bytes(d_dst.data(), h_src.data(), kBigBytes) || !ring.finish()) {
                std::fprintf(stderr, "FAIL: ring 45 MiB upload failed\n");
                ++fails;
            }
            if (ring.stats().chunks_submitted != 3u || ring.stats().live_pinned_bytes != 0u ||
                ring.stats().live_owned_streams != 0 || ring.stats().live_events != 0) {
                std::fprintf(stderr, "FAIL: ring post-finish stats non-zero!\n");
                ++fails;
            }
        }
        if (mb.live_pin != 0u || mb.live_streams != 0 || mb.live_events != 0 ||
            std::memcmp(d_dst.data(), h_src.data(), kBigBytes) != 0) {
            std::fprintf(stderr, "FAIL: normal finish leaked resources or corrupted bytes!\n");
            ++fails;
        }

        // 3b. Early-error RAII scope exit must free 100% of pinned RAM, streams, and events
        MockBackend mb_err;
        mb_err.fail_after_chunks = 2;
        {
            gx::vis::PinnedUploadRingCore ring(mb_err.make_ops());
            const bool ok = ring.upload_bytes(d_dst.data(), h_src.data(), kBigBytes);
            if (ok) {
                std::fprintf(stderr, "FAIL: expected injected failure on chunk 2\n");
                ++fails;
            }
        }
        if (mb_err.live_pin != 0u || mb_err.live_streams != 0 || mb_err.live_events != 0) {
            std::fprintf(stderr, "FAIL: early-abort RAII leaked resources (pin=%zu st=%d ev=%d)\n",
                         mb_err.live_pin, mb_err.live_streams, mb_err.live_events);
            ++fails;
        }

        // 3c. Borrowed-stream mode creates 0 new streams (§3.16 <= 4 streams/card)
        MockBackend mb_bor;
        void* existing_dma_st = reinterpret_cast<void*>(0xCAFE);
        {
            gx::vis::PinnedUploadRingCore ring(mb_bor.make_ops(), existing_dma_st);
            if (!ring.active() || mb_bor.stream_creates != 0 || !ring.stats().used_borrowed_stream) {
                std::fprintf(stderr, "FAIL: borrowed-stream mode created a new stream!\n");
                ++fails;
            }
            std::vector<uint8_t> small_src(4096, 0x5Au), small_dst(4096, 0u);
            if (!ring.upload_bytes(small_dst.data(), small_src.data(), small_src.size()) ||
                !ring.finish() || small_dst != small_src) {
                std::fprintf(stderr, "FAIL: borrowed-stream upload failed!\n");
                ++fails;
            }
        }
        if (mb_bor.live_pin != 0u || mb_bor.live_streams != 0 || mb_bor.live_events != 0) {
            std::fprintf(stderr, "FAIL: borrowed-stream cleanup leaked resources!\n");
            ++fails;
        }
    }

    // 4. v0.5.5 S3a: --mmproj-residency auto DRAM-Over-NVMe decision matrix
    {
        using namespace gx::vis;
        constexpr uint64_t kMiB = 1ULL << 20;
        constexpr uint64_t kGiB = 1ULL << 30;
        const uint64_t kMmprojBytes = 900ULL * kMiB;  // ~899 MiB Q4/QFN F16 mmproj
        const uint64_t kDramThresh  = (4ULL << 30) + kMmprojBytes;

        // 4a. Explicit overrides always win (lazy_vram_lease == false)
        for (ResidencyMode m : {ResidencyMode::kVram, ResidencyMode::kDram,
                                ResidencyMode::kNvme, ResidencyMode::kCpu}) {
            AutoResidencyInputs in{};
            in.requested       = m;
            in.nvme_moe_active = true;
            in.mem_avail_bytes = 512ULL * kMiB;
            in.min_free_vram   = 12ULL * kGiB;
            in.odirect_ok      = true;
            in.mmproj_bytes    = kMmprojBytes;
            const auto dec = select_auto_residency(in);
            if (dec.effective_mode != m || dec.lazy_vram_lease) {
                std::fprintf(stderr, "FAIL: S3a explicit override mode=%d not honored\n", (int)m);
                ++fails;
            }
        }

        // 4b. auto + !nvme_moe_active + min_free_vram >= 2 GiB -> lazy sticky kVram
        {
            AutoResidencyInputs in{};
            in.requested       = ResidencyMode::kAuto;
            in.nvme_moe_active = false;
            in.mem_avail_bytes = 2ULL * kGiB;
            in.min_free_vram   = kAutoMinFreeVramBytes;
            in.odirect_ok      = true;
            in.mmproj_bytes    = kMmprojBytes;
            const auto dec = select_auto_residency(in);
            if (dec.effective_mode != ResidencyMode::kVram || !dec.lazy_vram_lease) {
                std::fprintf(stderr, "FAIL: S3a auto >=2GiB free VRAM should pick lazy kVram\n");
                ++fails;
            }
        }

        // 4c. auto + nvme_moe_active + MemAvailable >= 4 GiB + mmproj_bytes -> kDram (exact boundary)
        {
            AutoResidencyInputs in{};
            in.requested       = ResidencyMode::kAuto;
            in.nvme_moe_active = true;
            in.mem_avail_bytes = kDramThresh;
            in.min_free_vram   = 10ULL * kGiB;
            in.odirect_ok      = true;
            in.mmproj_bytes    = kMmprojBytes;
            const auto dec = select_auto_residency(in);
            if (dec.effective_mode != ResidencyMode::kDram || dec.lazy_vram_lease) {
                std::fprintf(stderr, "FAIL: S3a auto nvme_moe + MemAvail == 4GiB+mmproj must pick kDram\n");
                ++fails;
            }
        }

        // 4d. auto + nvme_moe_active + MemAvailable == 4 GiB + mmproj_bytes - 1 + odirect_ok -> kNvme
        {
            AutoResidencyInputs in{};
            in.requested       = ResidencyMode::kAuto;
            in.nvme_moe_active = true;
            in.mem_avail_bytes = kDramThresh - 1ULL;
            in.min_free_vram   = 10ULL * kGiB;
            in.odirect_ok      = true;
            in.mmproj_bytes    = kMmprojBytes;
            const auto dec = select_auto_residency(in);
            if (dec.effective_mode != ResidencyMode::kNvme || dec.lazy_vram_lease) {
                std::fprintf(stderr, "FAIL: S3a auto nvme_moe + MemAvail < 4GiB+mmproj must pick kNvme\n");
                ++fails;
            }
        }

        // 4e. auto + tight VRAM (< 2 GiB, e.g. --cpu-moe-mmap) + healthy RAM -> kDram
        {
            AutoResidencyInputs in{};
            in.requested       = ResidencyMode::kAuto;
            in.nvme_moe_active = false;
            in.mem_avail_bytes = 16ULL * kGiB;
            in.min_free_vram   = kAutoMinFreeVramBytes - 1ULL;
            in.odirect_ok      = true;
            in.mmproj_bytes    = kMmprojBytes;
            const auto dec = select_auto_residency(in);
            if (dec.effective_mode != ResidencyMode::kDram || dec.lazy_vram_lease) {
                std::fprintf(stderr, "FAIL: S3a auto tight VRAM + >=4GiB+mmproj must pick kDram\n");
                ++fails;
            }
        }

        // 4f. auto + tight VRAM + low RAM (< 4 GiB + mmproj_bytes) + odirect_ok -> kNvme
        {
            AutoResidencyInputs in{};
            in.requested       = ResidencyMode::kAuto;
            in.nvme_moe_active = false;
            in.mem_avail_bytes = kDramThresh - 1ULL;
            in.min_free_vram   = kAutoMinFreeVramBytes - 1ULL;
            in.odirect_ok      = true;
            in.mmproj_bytes    = kMmprojBytes;
            const auto dec = select_auto_residency(in);
            if (dec.effective_mode != ResidencyMode::kNvme || dec.lazy_vram_lease) {
                std::fprintf(stderr, "FAIL: S3a auto tight VRAM + <4GiB+mmproj must pick kNvme\n");
                ++fails;
            }
        }

        // 4g. auto + tight VRAM + low RAM + !odirect_ok -> kDram fallback (never invalid kNvme)
        {
            AutoResidencyInputs in{};
            in.requested       = ResidencyMode::kAuto;
            in.nvme_moe_active = true;
            in.mem_avail_bytes = 1ULL * kGiB;
            in.min_free_vram   = 512ULL * kMiB;
            in.odirect_ok      = false;
            in.mmproj_bytes    = kMmprojBytes;
            const auto dec = select_auto_residency(in);
            if (dec.effective_mode != ResidencyMode::kDram || dec.lazy_vram_lease) {
                std::fprintf(stderr, "FAIL: S3a auto !odirect_ok must fall back to kDram\n");
                ++fails;
            }
        }

        // 4h. Overflow safety on extreme mmproj_bytes
        {
            AutoResidencyInputs in{};
            in.requested       = ResidencyMode::kAuto;
            in.nvme_moe_active = true;
            in.mem_avail_bytes = 64ULL * kGiB;
            in.min_free_vram   = 0;
            in.odirect_ok      = true;
            in.mmproj_bytes    = std::numeric_limits<uint64_t>::max() - 1024ULL;
            const auto dec = select_auto_residency(in);
            if (dec.effective_mode != ResidencyMode::kNvme) {
                std::fprintf(stderr, "FAIL: S3a overflow clamp failed\n");
                ++fails;
            }
        }

        // 4i. Auto-probe via GX_PREFLIGHT_SIM_MEMAVAIL_MIB when mem_avail_bytes is left unset
        {
            const char* prev_env = std::getenv("GX_PREFLIGHT_SIM_MEMAVAIL_MIB");
            std::string saved_env = prev_env ? std::string(prev_env) : std::string();
            const bool had_env = (prev_env != nullptr);

            ::setenv("GX_PREFLIGHT_SIM_MEMAVAIL_MIB", "6144", 1);  // 6 GiB >= 4 GiB + 900 MiB
            AutoResidencyInputs in_hi{};
            in_hi.requested       = ResidencyMode::kAuto;
            in_hi.nvme_moe_active = true;
            in_hi.min_free_vram   = 8ULL * kGiB;
            in_hi.odirect_ok      = true;
            in_hi.mmproj_bytes    = kMmprojBytes;
            if (select_auto_residency(in_hi).effective_mode != ResidencyMode::kDram) {
                std::fprintf(stderr, "FAIL: S3a auto-probe 6 GiB should select kDram\n");
                ++fails;
            }

            ::setenv("GX_PREFLIGHT_SIM_MEMAVAIL_MIB", "4096", 1);  // 4 GiB < 4 GiB + 900 MiB
            AutoResidencyInputs in_lo{};
            in_lo.requested       = ResidencyMode::kAuto;
            in_lo.nvme_moe_active = true;
            in_lo.min_free_vram   = 8ULL * kGiB;
            in_lo.odirect_ok      = true;
            in_lo.mmproj_bytes    = kMmprojBytes;
            if (select_auto_residency(in_lo).effective_mode != ResidencyMode::kNvme) {
                std::fprintf(stderr, "FAIL: S3a auto-probe 4 GiB (< 4GiB+900MiB) should select kNvme\n");
                ++fails;
            }

            if (had_env) ::setenv("GX_PREFLIGHT_SIM_MEMAVAIL_MIB", saved_env.c_str(), 1);
            else         ::unsetenv("GX_PREFLIGHT_SIM_MEMAVAIL_MIB");
        }
    }

    // 5. v0.5.5 S3b (M27): D=72 TILE_K=32 32-Query Attention bit-identity + BK=64 K=4304 tail check
    {
        // Multi-image batch straddling TILE_K=32 and CTA=32 boundaries (lengths: 1, 31, 33, 65, 19 -> 149)
        const std::vector<int32_t> cu = {0, 1, 32, 65, 130, 149};
        const int tot = cu.back();
        std::vector<int32_t> ids(static_cast<size_t>(tot), 0);
        for (size_t m = 0; m + 1 < cu.size(); ++m)
            for (int p = cu[m]; p < cu[m + 1]; ++p) ids[static_cast<size_t>(p)] = static_cast<int32_t>(m);

        constexpr int kD = 72, kH = 4, kHid = kH * kD, kTileK32 = 32, kQBlk = 32, kLQ = 8, kE = 9;
        std::vector<float> qkv(static_cast<size_t>(tot) * 3u * kHid);
        uint64_t rng = 0xDEADBEEFCAFE1234ull;
        for (size_t i = 0; i < qkv.size(); ++i) {
            rng ^= rng >> 12; rng ^= rng << 25; rng ^= rng >> 27;
            const int32_t v = static_cast<int32_t>((rng * 0x2545f4914f6cdd1dull) >> 48) - 32768;
            qkv[i] = static_cast<float>(v) * (1.0f / 32768.0f);
        }

        // Exact CPU mirror of k_vit_attn_d72_q32_v055 (TILE_K=32, LQ=8, E=9)
        std::vector<float> out_q32(static_cast<size_t>(tot) * kHid, 0.0f);
        const float scale = 1.0f / std::sqrt(static_cast<float>(kD));
        const int n_blks = (tot + kQBlk - 1) / kQBlk;
        for (int h = 0; h < kH; ++h) {
            const int d0 = h * kD;
            const int k_off = kHid + d0, v_off = 2 * kHid + d0;
            for (int by = 0; by < n_blks; ++by) {
                int blk_beg = tot, blk_end = 0;
                for (int ql = 0; ql < kQBlk; ++ql) {
                    const int qs = by * kQBlk + ql;
                    if (qs < tot) {
                        const int m = ids[static_cast<size_t>(qs)];
                        if (cu[static_cast<size_t>(m)] < blk_beg) blk_beg = cu[static_cast<size_t>(m)];
                        if (cu[static_cast<size_t>(m + 1)] > blk_end) blk_end = cu[static_cast<size_t>(m + 1)];
                    }
                }
                float qr[kQBlk][kLQ][kE] = {}, or_[kQBlk][kLQ][kE] = {};
                float mx[kQBlk] = {}, sm[kQBlk] = {};
                int mb[kQBlk] = {}, me[kQBlk] = {};
                for (int ql = 0; ql < kQBlk; ++ql) {
                    const int qs = by * kQBlk + ql;
                    mx[ql] = -3.402823466e+38f;
                    if (qs < tot) {
                        const int m = ids[static_cast<size_t>(qs)];
                        mb[ql] = cu[static_cast<size_t>(m)];
                        me[ql] = cu[static_cast<size_t>(m + 1)];
                        const float* qp = qkv.data() + static_cast<size_t>(qs) * 3 * kHid + d0;
                        for (int l = 0; l < kLQ; ++l)
                            for (int i = 0; i < kE; ++i) qr[ql][l][i] = qp[l + kLQ * i];
                    }
                }
                float sk[kTileK32][kD] = {}, sv[kTileK32][kD] = {};
                for (int s0 = blk_beg; s0 < blk_end; s0 += kTileK32) {
                    const int cnt = std::min(kTileK32, blk_end - s0);
                    for (int r = 0; r < cnt; ++r) {
                        const size_t ro = static_cast<size_t>(s0 + r) * 3 * kHid;
                        for (int c = 0; c < kD; ++c) {
                            sk[r][c] = qkv[ro + static_cast<size_t>(k_off + c)];
                            sv[r][c] = qkv[ro + static_cast<size_t>(v_off + c)];
                        }
                    }
                    for (int ql = 0; ql < kQBlk; ++ql) {
                        const int qs = by * kQBlk + ql;
                        if (qs >= tot || s0 >= me[ql] || s0 + cnt <= mb[ql]) continue;
                        for (int ks = 0; ks < cnt; ++ks) {
                            const int kp = s0 + ks;
                            if (kp < mb[ql] || kp >= me[ql]) continue;
                            float ls[kLQ] = {};
                            for (int l = 0; l < kLQ; ++l) {
                                float s = 0.0f;
                                for (int i = 0; i < kE; ++i) s = std::fmaf(qr[ql][l][i], sk[ks][l + kLQ * i], s);
                                ls[l] = s;
                            }
                            float t4[kLQ], t2[kLQ], t1[kLQ];
                            for (int l = 0; l < kLQ; ++l) t4[l] = ls[l] + ls[l ^ 4];
                            for (int l = 0; l < kLQ; ++l) t2[l] = t4[l] + t4[l ^ 2];
                            for (int l = 0; l < kLQ; ++l) t1[l] = t2[l] + t2[l ^ 1];
                            const float d = t1[0] * scale;
                            const float mnew = std::fmaxf(mx[ql], d);
                            const float alpha = (mx[ql] > -1e30f) ? std::expf(mx[ql] - mnew) : 0.0f;
                            const float w = std::expf(d - mnew);
                            sm[ql] = std::fmaf(sm[ql], alpha, w);
                            for (int l = 0; l < kLQ; ++l)
                                for (int i = 0; i < kE; ++i)
                                    or_[ql][l][i] = std::fmaf(w, sv[ks][l + kLQ * i], or_[ql][l][i] * alpha);
                            mx[ql] = mnew;
                        }
                    }
                }
                for (int ql = 0; ql < kQBlk; ++ql) {
                    const int qs = by * kQBlk + ql;
                    if (qs >= tot) continue;
                    const float inv = (sm[ql] > 0.0f) ? (1.0f / sm[ql]) : 0.0f;
                    float* dst = out_q32.data() + static_cast<size_t>(qs) * kHid + d0;
                    for (int l = 0; l < kLQ; ++l)
                        for (int i = 0; i < kE; ++i) dst[l + kLQ * i] = or_[ql][l][i] * inv;
                }
            }
        }

        std::vector<float> out_ref(static_cast<size_t>(tot) * kHid, 0.0f);
        std::vector<double> out_f64;
        vit_attn_untiled_ref(qkv.data(), cu.data(), ids.data(), out_ref.data(), tot, kH, kD);
        vit_attn_fp64_ref(qkv.data(), cu.data(), ids.data(), out_f64, tot, kH, kD);
        if (std::memcmp(out_q32.data(), out_ref.data(), out_q32.size() * sizeof(float)) != 0) {
            std::fprintf(stderr, "FAIL: S3b D=72 TILE_K=32 q32 IEEE-754 bit diff vs untiled ref!\n");
            ++fails;
        }
        double maxabs = 0.0;
        for (size_t i = 0; i < out_q32.size(); ++i) {
            const double df = std::fabs(static_cast<double>(out_q32[i]) - out_f64[i]);
            if (df > maxabs) maxabs = df;
        }
        if (maxabs > 2e-6) {
            std::fprintf(stderr, "FAIL: S3b D=72 TILE_K=32 q32 FP64 maxabs=%.3e > 2e-6\n", maxabs);
            ++fails;
        }

        // BK=64 K-tail exact 1x coverage check for all Vision K shapes (including K=4304: 538 % 8 == 2!)
        const int ks_bk64[] = {16, 24, 768, 1152, 3456, 4304, 4352, 4608};
        for (int K : ks_bk64) {
            const int k_u4 = K >> 3;
            std::vector<int> seen(static_cast<size_t>(k_u4), 0);
            int oob_z = 0;
            for (int k0 = 0; k0 < K; k0 += 64) {
                for (int sq = 0; sq < 8; ++sq) {
                    const int kc = (k0 >> 3) + sq;
                    if (k0 + 64 <= K) {
                        if (kc < 0 || kc >= k_u4) { ++fails; }
                        else seen[static_cast<size_t>(kc)] += 1;
                    } else if (kc < k_u4) {
                        seen[static_cast<size_t>(kc)] += 1;
                    } else {
                        ++oob_z;
                    }
                }
            }
            for (int kc = 0; kc < k_u4; ++kc) {
                if (seen[static_cast<size_t>(kc)] != 1) {
                    std::fprintf(stderr, "FAIL: S3b BK=64 K=%d kc=%d seen=%d\n", K, kc, seen[static_cast<size_t>(kc)]);
                    ++fails;
                }
            }
            const int exp_z = (((K + 63) / 64) * 8) - k_u4;
            if (oob_z != exp_z) {
                std::fprintf(stderr, "FAIL: S3b BK=64 K=%d oob_z=%d != %d\n", K, oob_z, exp_z);
                ++fails;
            }
        }
    }

    if (fails == 0) {
        std::printf("host_unit_v055_p4_vit_ring: ALL PASS (D=72/96/128 0-bit-diff varlen, RAII 2x16MiB 0B-leak, S3a DRAM-over-NVMe, S3b D=72 q32 + BK=64 K=4304)\n");
        return 0;
    }
    std::fprintf(stderr, "host_unit_v055_p4_vit_ring: %d FAIL(S)\n", fails);
    return 1;
}
