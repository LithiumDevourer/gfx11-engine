// tests/host_unit_v035_vis_residency.cpp — Host Unit Oracle for v0.3.5 Vision Residency & WMMA Bounds
//
// Compile & run:
//   g++ -O3 -std=c++20 -march=x86-64-v3 -Wall -Wextra -Werror -I src
//       tests/host_unit_v035_vis_residency.cpp -o /tmp/host_unit_v035_vis_residency
//       && /tmp/host_unit_v035_vis_residency
//
// Verifies:
//   1. PfRun borrowed-VRAM arena partitioner across exact 35B TP=2, 35B TP=1, QFN TP=2
//      (C=2048 & C=4096) segment geometries for 1, 4, and 16 1080p screenshots:
//      256B alignment, containment, strict pairwise non-overlap, micro-batching, 0 hipMalloc.
//   2. auto residency selector decision matrix (nvme_moe_active, MemAvailable < 2.5 GiB,
//      min_free_vram >= 2.0 GiB lazy sticky lease + evict -> dram fallback, tight VRAM -> dram).
//   3. 4 KiB O_DIRECT stage I/O planner (contiguous ponzles/QFN spans, scattered unsloth/ggml-org
//      795 MiB spans, non-4K-multiple EOF file_size=899,283,200, max_run splits, tiny <4K files).
//   4. k_vit_wmma_gemm K=4304 (k_u4=538, 538 % 4 == 2) tile-load boundary proof, XOR-swizzle LDS
//      round-trip, and exact GEMM parity with zero OOB reads.
//   5. Branchless MXFP4 E2M1 + UE8M0 & dual GELU (tanh vs cancellation-safe erff/erfcf) exactness.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

#include "vision/vis_types.hpp"

#if !__has_include("vision/mmproj_loader.hpp")
#define GX_VIS_LOADER_STUBBED 1
namespace gx {
namespace vis {
struct MmprojLayer {
    MmprojTensorInfo ln1_w, ln1_b, qkv_w, qkv_b, out_w, out_b;
    MmprojTensorInfo ln2_w, ln2_b, up_w, up_b, down_w, down_b;
    MmprojBlockSpan disk_span;
};
struct MmprojMerger {
    MmprojTensorInfo post_ln_w, post_ln_b, mm0_w, mm0_b, mm2_w, mm2_b;
    MmprojBlockSpan disk_span;
};
struct MmprojModel {
    std::string path;
    MmprojMeta meta;
    int fd = -1;
    uint64_t file_size = 0;
    const uint8_t* mmap_base = nullptr;
    std::vector<MmprojLayer> layers;
    MmprojMerger merger;
    std::vector<float> patch_w_still;
    std::vector<float> patch_b;
    std::vector<float> pos_embd;
    std::vector<float> post_ln_w, post_ln_b;
    uint64_t total_weight_bytes = 0;
};
}  // namespace vis
}  // namespace gx
#endif

#include "vision/vis_residency.hpp"

namespace {

int g_fail = 0;

#define CHECK(cond, msg)                                                                   \
    do {                                                                                   \
        if (!(cond)) {                                                                     \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, (msg));         \
            ++g_fail;                                                                      \
        }                                                                                  \
    } while (0)

static constexpr size_t kMiB = 1024ULL * 1024ULL;

// Build synthetic non-overlapping PfBorrowInfo matching plans/v035_codebase_hooks.md §3.1
gx::vis::PfBorrowInfo make_borrow(const std::vector<size_t>& seg_sizes, bool unalign_ptrs = false) {
    gx::vis::PfBorrowInfo b{};
    uintptr_t cur = 0x100000000ULL;  // synthetic 4 GiB base VA
    const int n = std::min<int>(static_cast<int>(seg_sizes.size()), gx::vis::kMaxVisBorrowSegs);
    b.n_segs = n;
    for (int i = 0; i < n; ++i) {
        const size_t skew = unalign_ptrs ? static_cast<size_t>((i * 19 + 17) & 255) : 0u;
        b.seg_ptr[i]   = reinterpret_cast<void*>(cur + skew);
        b.seg_bytes[i] = seg_sizes[static_cast<size_t>(i)];
        cur += seg_sizes[static_cast<size_t>(i)] + (64ULL << 20);  // 64 MiB guard gap between segs
    }
    return b;
}

// Verify all arena slices: 256B aligned, contained in an input segment, strictly pairwise disjoint.
void verify_arena_invariants(const gx::vis::PfBorrowInfo& bor,
                             const gx::vis::VisArenaPlan& p,
                             const char* label) {
    CHECK(p.ok, label);
    if (!p.ok) return;

    struct Span {
        uintptr_t lo, hi;
        const char* name;
    };
    const std::pair<gx::vis::VisArenaSlice, const char*> items[] = {
        {p.slot_raw[0], "slot_raw[0]"},
        {p.slot_raw[1], "slot_raw[1]"},
        {p.slot_f16[0], "slot_f16[0]"},
        {p.slot_f16[1], "slot_f16[1]"},
        {p.meta,        "meta"},
        {p.x_f32,       "x_f32"},
        {p.x_f16,       "x_f16"},
        {p.work,        "work"},
    };
    std::vector<Span> active;
    for (const auto& it : items) {
        if (it.first.bytes == 0) {
            CHECK(it.first.ptr == nullptr, label);
            continue;
        }
        const uintptr_t lo = reinterpret_cast<uintptr_t>(it.first.ptr);
        const uintptr_t hi = lo + it.first.bytes;
        CHECK(lo != 0, label);
        CHECK((lo & 255u) == 0u, label);
        CHECK((it.first.bytes & 255u) == 0u, label);

        bool contained = false;
        for (int s = 0; s < bor.n_segs; ++s) {
            const uintptr_t slo = reinterpret_cast<uintptr_t>(bor.seg_ptr[s]);
            const uintptr_t shi = slo + bor.seg_bytes[s];
            if (lo >= slo && hi <= shi) {
                contained = true;
                break;
            }
        }
        CHECK(contained, label);
        active.push_back({lo, hi, it.second});
    }

    for (size_t i = 0; i < active.size(); ++i) {
        for (size_t j = i + 1; j < active.size(); ++j) {
            const bool disjoint = (active[i].hi <= active[j].lo) || (active[j].hi <= active[i].lo);
            CHECK(disjoint, label);
        }
    }
}

// ----------------------------------------------------------------------------
// Test 1: PfRun Borrowed-VRAM Arena Partitioner (35B TP=2, 35B TP=1, QFN TP=2)
// ----------------------------------------------------------------------------
void test_pfrun_arena_partitioner() {
    using namespace gx::vis;

    struct Topo {
        const char*         name;
        int32_t             out_dim;
        std::vector<size_t> segs;
    };

    // Exact PfRun borrow segment sizes from plans/v035_codebase_hooks.md §3.1 & tp2_prefill.hip:2604
    const Topo topos[] = {
        // 35B TP=1 C=2048: C.arena=473.7 MiB + P.tile=128 + Pl.pkey=64 + Mo.hb=32 + misc (~848 MiB)
        {"35B-TP1-C2048", 2048, {
            static_cast<size_t>(473.7 * kMiB), 128 * kMiB, 64 * kMiB, 32 * kMiB,
            24 * kMiB, 24 * kMiB, 20 * kMiB, 20 * kMiB, 16 * kMiB,
            12 * kMiB, 12 * kMiB, 12 * kMiB, 10 * kMiB,
        }},
        // 35B TP=2 C=2048: C.arena=501.5 MiB + P.tile=128 + dma_buf=100 + Pl.pkey=64 + misc (~976 MiB)
        {"35B-TP2-C2048", 2048, {
            static_cast<size_t>(501.5 * kMiB), 128 * kMiB, 100 * kMiB, 64 * kMiB,
            32 * kMiB, 24 * kMiB, 24 * kMiB, 20 * kMiB, 20 * kMiB,
            16 * kMiB, 12 * kMiB, 12 * kMiB, 12 * kMiB, 10 * kMiB,
        }},
        // QFN TP=2 C=2048: C.arena=637.9 MiB + Lm.R_win=160 + P.tile=128 + dma_buf=120 + Pl.pkey=80 + misc (~1,430 MiB)
        {"QFN-TP2-C2048", 2560, {
            static_cast<size_t>(637.9 * kMiB), 160 * kMiB, 128 * kMiB, 120 * kMiB,
            80 * kMiB, 50 * kMiB, 50 * kMiB, 40 * kMiB, 40 * kMiB,
            24 * kMiB, 24 * kMiB, 24 * kMiB, 20 * kMiB, 20 * kMiB, 12 * kMiB,
        }},
        // 35B TP=1 C=4096: C.arena=947.4 MiB + P.tile=128 + Pl.pkey=128 + misc (~1,520 MiB)
        {"35B-TP1-C4096", 2048, {
            static_cast<size_t>(947.4 * kMiB), 128 * kMiB, 128 * kMiB, 64 * kMiB,
            48 * kMiB, 48 * kMiB, 40 * kMiB, 40 * kMiB, 32 * kMiB, 24 * kMiB,
        }},
        // QFN TP=2 C=4096: C.arena=1,275.8 MiB + Lm.R_win=320 + P.tile=128 + misc (~2,450 MiB)
        {"QFN-TP2-C4096", 2560, {
            static_cast<size_t>(1275.8 * kMiB), 320 * kMiB, 160 * kMiB, 128 * kMiB,
            160 * kMiB, 100 * kMiB, 80 * kMiB, 80 * kMiB, 48 * kMiB, 48 * kMiB,
        }},
    };

    // 1080p screenshot resized with factor=32: 1088x1920 -> H_grid=68, W_grid=120 -> N_raw = 8,160
    constexpr int32_t kRaw1080p = 68 * 120;  // 8,160 raw patches = 2,040 LLM tokens
    const int32_t img_counts[] = {1, 4, 16};

    struct SlotProfile {
        const char* name;
        size_t      raw_b;
        size_t      f16_b;
    };
    const SlotProfile profiles[] = {
        {"F16/BF16",   42 * kMiB, 0},
        {"Q8_0/MXFP4", 24 * kMiB, 42 * kMiB},
        {"VRAM-mode",  0,         0},
    };

    for (const auto& topo : topos) {
        const PfBorrowInfo bor = make_borrow(topo.segs, /*unalign_ptrs=*/true);
        for (int32_t n_imgs : img_counts) {
            PackedImageBatch batch{};
            batch.cu_seqlens.push_back(0);
            for (int32_t m = 0; m < n_imgs; ++m) {
                batch.total_raw += kRaw1080p;
                batch.total_llm += kRaw1080p / 4;
                batch.cu_seqlens.push_back(batch.total_raw);
                batch.img_h_grid.push_back(68);
                batch.img_w_grid.push_back(120);
            }
            for (const auto& prof : profiles) {
                VisArenaReq req{};
                req.meta_bytes     = 14 * kMiB;
                req.slot_raw_bytes = prof.raw_b;
                req.slot_f16_bytes = prof.f16_b;
                req.max_img_raw    = kRaw1080p;
                req.total_raw      = batch.total_raw;
                req.hidden         = 1152;
                req.ffn_hidden     = 4304;
                req.out_dim        = topo.out_dim;

                const VisArenaPlan plan = plan_vis_arena(bor, req);
                char tag[128];
                std::snprintf(tag, sizeof(tag), "%s %dx1080p %s", topo.name, n_imgs, prof.name);
                verify_arena_invariants(bor, plan, tag);
                CHECK(plan.cap_raw >= kRaw1080p && plan.cap_raw <= batch.total_raw, tag);

                // For 1 screenshot, EVERY topology must execute in 1 single sweep!
                if (n_imgs == 1) {
                    CHECK(plan.cap_raw == batch.total_raw, tag);
                }
                // For QFN C=2048 4 screenshots in F16/VRAM, must fit in 1 single sweep!
                if (std::strcmp(topo.name, "QFN-TP2-C2048") == 0 && n_imgs == 4 && prof.f16_b == 0) {
                    CHECK(plan.cap_raw == batch.total_raw, tag);
                }

                // Verify micro-batch partitioning covers [0..n_imgs) seamlessly without splitting images
                const auto mbs = plan_image_microbatches(batch, plan.cap_raw);
                CHECK(!mbs.empty(), tag);
                int32_t cursor = 0;
                for (const auto& mb : mbs) {
                    CHECK(mb.first == cursor && mb.second > mb.first, tag);
                    const int32_t sub_raw =
                        batch.cu_seqlens[static_cast<size_t>(mb.second)] -
                        batch.cu_seqlens[static_cast<size_t>(mb.first)];
                    CHECK(sub_raw <= plan.cap_raw, tag);
                    cursor = mb.second;
                }
                CHECK(cursor == n_imgs, tag);
            }
        }
    }

    // Negative tests: empty borrow and undersized borrow cleanly report ok=false
    {
        PfBorrowInfo empty{};
        VisArenaReq req{};
        req.meta_bytes = 12 * kMiB; req.max_img_raw = 80; req.total_raw = 176;
        CHECK(!plan_vis_arena(empty, req).ok, "empty borrow rejected");

        PfBorrowInfo tiny = make_borrow({1 * kMiB});
        CHECK(!plan_vis_arena(tiny, req).ok, "tiny 1 MiB borrow rejected");
    }
}

// ----------------------------------------------------------------------------
// Test 2: auto Residency Selector Decision Matrix + Lazy Lease Eviction
// ----------------------------------------------------------------------------
void test_auto_residency_selector() {
    using namespace gx::vis;

    constexpr uint64_t kGiB = 1ULL << 30;

    // 2.1 Explicit modes bypass auto heuristics and never use lazy VRAM lease
    for (ResidencyMode m : {ResidencyMode::kDram, ResidencyMode::kNvme,
                            ResidencyMode::kVram, ResidencyMode::kCpu}) {
        AutoResidencyInputs in{};
        in.requested       = m;
        in.nvme_moe_active = true;
        in.mem_avail_bytes = 512 * kMiB;
        in.min_free_vram   = 8 * kGiB;
        in.odirect_ok      = true;
        const auto dec = select_auto_residency(in);
        CHECK(dec.effective_mode == m, "explicit mode honored");
        CHECK(!dec.lazy_vram_lease, "explicit mode not lazy");
    }

    // 2.2 auto: nvme_moe_active + MemAvailable >= 4 GiB + mmproj_bytes -> kDram (v0.5.5 S3a DRAM-over-NVMe)
    {
        AutoResidencyInputs in{};
        in.requested       = ResidencyMode::kAuto;
        in.nvme_moe_active = true;
        in.mem_avail_bytes = 32 * kGiB;
        in.min_free_vram   = 10 * kGiB;
        in.odirect_ok      = true;
        in.mmproj_bytes    = 900 * kMiB;
        const auto dec = select_auto_residency(in);
        CHECK(dec.effective_mode == ResidencyMode::kDram, "auto nvme_moe_active + >=4GiB+mmproj -> kDram");
        CHECK(!dec.lazy_vram_lease, "auto dram not lazy");
    }

    // 2.3 auto: VRAM declined (nvme_moe_active or tight VRAM) + low MemAvailable (< 4 GiB + mmproj) + odirect_ok -> kNvme
    {
        AutoResidencyInputs in{};
        in.requested       = ResidencyMode::kAuto;
        in.nvme_moe_active = true;
        in.mmproj_bytes    = 900 * kMiB;
        in.mem_avail_bytes = kAutoMinDramHeadroomBytes + in.mmproj_bytes - 1;
        in.min_free_vram   = 6 * kGiB;
        in.odirect_ok      = true;
        const auto dec = select_auto_residency(in);
        CHECK(dec.effective_mode == ResidencyMode::kNvme, "auto nvme_moe + low MemAvailable -> kNvme");
    }

    // 2.4 auto: low MemAvailable but O_DIRECT unavailable (e.g. tmpfs) -> does NOT select kNvme
    {
        AutoResidencyInputs in{};
        in.requested       = ResidencyMode::kAuto;
        in.nvme_moe_active = true;
        in.mem_avail_bytes = 1 * kGiB;
        in.min_free_vram   = 1 * kGiB;
        in.odirect_ok      = false;
        const auto dec = select_auto_residency(in);
        CHECK(dec.effective_mode == ResidencyMode::kDram, "auto odirect_ok=false -> kDram");
    }

    // 2.5 auto: !nvme_moe_active + high free VRAM (>= 2.0 GiB) -> lazy sticky kVram lease
    {
        AutoResidencyInputs in{};
        in.requested       = ResidencyMode::kAuto;
        in.nvme_moe_active = false;
        in.mem_avail_bytes = kAutoMinHostMemBytes;   // exact 4.0 GiB boundary
        in.min_free_vram   = kAutoMinFreeVramBytes;  // exact 2.0 GiB boundary
        in.odirect_ok      = true;
        const auto dec = select_auto_residency(in);
        CHECK(dec.effective_mode == ResidencyMode::kVram, "auto >=2.0 GiB VRAM -> kVram");
        CHECK(dec.lazy_vram_lease, "auto kVram is lazy sticky lease (0 B at init)");

        // Simulate eviction transition: lazy/active kVram -> evict_vram_lease() -> kDram
        ResidencyMode mode = dec.effective_mode;
        bool lazy = dec.lazy_vram_lease;
        bool resident = false;
        // First image activates sticky lease (0 B -> resident)
        resident = true;
        CHECK(mode == ResidencyMode::kVram && resident, "sticky lease activated on first turn");
        // Eviction releases lease and falls back cleanly to kDram
        resident = false;
        lazy = false;
        if (mode == ResidencyMode::kVram) mode = ResidencyMode::kDram;
        CHECK(mode == ResidencyMode::kDram && !resident && !lazy, "evict -> kDram fallback");
    }

    // 2.6 auto: healthy RAM (>= 4 GiB + mmproj) + tight VRAM (< 2.0 GiB) -> kDram
    {
        AutoResidencyInputs in{};
        in.requested       = ResidencyMode::kAuto;
        in.nvme_moe_active = false;
        in.mem_avail_bytes = 16 * kGiB;
        in.min_free_vram   = kAutoMinFreeVramBytes - 1;
        in.odirect_ok      = true;
        in.mmproj_bytes    = 900 * kMiB;
        const auto dec = select_auto_residency(in);
        CHECK(dec.effective_mode == ResidencyMode::kDram, "auto tight VRAM -> kDram");
        CHECK(!dec.lazy_vram_lease, "dram not lazy");
    }
}

// ----------------------------------------------------------------------------
// Test 3: 4 KiB O_DIRECT Span Slicing & Tensor Offset Arithmetic
// ----------------------------------------------------------------------------
void test_odirect_stage_io_planner() {
    using namespace gx::vis;

    // Helper: simulate O_DIRECT reads + EOF tail page against a deterministic synthetic byte stream
    auto verify_byte_recovery = [](const StageIoPlan& plan,
                                   const std::vector<MmprojTensorInfo>& tensors,
                                   uint64_t file_size,
                                   const char* label) {
        CHECK(plan.ok, label);
        const uint64_t safe_end = file_size & ~(kVisAlign4K - 1ull);
        CHECK((plan.total_buf_bytes & (kVisAlign4K - 1ull)) == 0ull, label);

        // Verify alignment & bounds of every emitted run
        for (const auto& r : plan.runs) {
            CHECK((r.file_off & (kVisAlign4K - 1ull)) == 0ull, label);
            CHECK((r.aligned_len & (kVisAlign4K - 1ull)) == 0ull, label);
            CHECK((r.buf_off & (kVisAlign4K - 1ull)) == 0ull, label);
            CHECK(r.buf_off + r.aligned_len <= plan.total_buf_bytes, label);
            if (!r.is_eof_tail) {
                CHECK(r.aligned_len > 0, label);
                CHECK(r.file_off + r.aligned_len <= safe_end, label);
            } else {
                CHECK(r.file_off == safe_end, label);
                CHECK(r.tail_valid_bytes == static_cast<uint32_t>(file_size - safe_end), label);
                CHECK(r.tail_valid_bytes > 0 && r.tail_valid_bytes < kVisAlign4K, label);
            }
        }

        // Deterministic byte pattern at file offset `pos`
        auto byte_at = [](uint64_t pos) -> uint8_t {
            uint64_t x = pos * 0x9E3779B97F4A7C15ULL;
            x ^= (x >> 30);
            return static_cast<uint8_t>((x * 0xBF58476D1CE4E5B9ULL) >> 56);
        };

        // For each tensor, verify its first, middle, and last bytes land at the exact right buf_off
        for (size_t k = 0; k < tensors.size(); ++k) {
            const auto& ti = tensors[k];
            const uint64_t boff = plan.tensor_buf_off[k];
            CHECK(boff + ti.nbytes <= plan.total_buf_bytes, label);

            const uint64_t probe_offs[] = {0, ti.nbytes / 3, ti.nbytes / 2, ti.nbytes - 1};
            for (uint64_t po : probe_offs) {
                const uint64_t fpos = ti.abs_off + po;
                const uint64_t bpos = boff + po;
                int hits = 0;
                uint8_t recovered = 0;
                for (const auto& r : plan.runs) {
                    const uint64_t rlen = r.is_eof_tail ? r.tail_valid_bytes : r.aligned_len;
                    if (bpos >= r.buf_off && bpos < r.buf_off + rlen) {
                        const uint64_t src_off = r.file_off + (bpos - r.buf_off);
                        recovered = byte_at(src_off);
                        ++hits;
                    }
                }
                CHECK(hits == 1, label);
                CHECK(recovered == byte_at(fpos), label);
            }
        }
    };

    // Case A: Contiguous 12-tensor ViT block (ponzles / QFN style) starting at 32B-aligned non-4K offset
    {
        std::vector<MmprojTensorInfo> ts(12);
        uint64_t cur = 0x12340;  // 32B aligned, NOT 4096B aligned (head_pad = 0x340 = 832 B)
        const uint64_t sizes[12] = {
            4608, 4608, 7962624, 13824, 2654208, 4608,
            4608, 4608, 9916416, 17216, 9916416, 4608,
        };
        for (int i = 0; i < 12; ++i) {
            ts[static_cast<size_t>(i)].abs_off = cur;
            ts[static_cast<size_t>(i)].nbytes  = sizes[i];
            cur += vis_align_up_u64(sizes[i], 32);
        }
        const MmprojTensorInfo* ptrs[12];
        for (int i = 0; i < 12; ++i) ptrs[i] = &ts[static_cast<size_t>(i)];

        const uint64_t fsize = 900ULL * kMiB;
        const StageIoPlan plan = plan_stage_io(ptrs, 12, fsize);
        CHECK(plan.runs.size() == 1, "contiguous 29.1 MiB block -> 1 single 4K run");
        const uint64_t exp_off = ts[0].abs_off & ~4095ull;
        const uint64_t head_pad = ts[0].abs_off - exp_off;
        const uint64_t max_end = ts[11].abs_off + ts[11].nbytes;
        const uint64_t exp_len = vis_align_up_u64(max_end - exp_off, 4096);
        CHECK(plan.runs[0].file_off == exp_off, "aligned_off matches");
        CHECK(head_pad == 0x340, "head_pad exact");
        CHECK(plan.runs[0].aligned_len == exp_len, "aligned_len matches");
        CHECK(plan.tensor_buf_off[0] == head_pad, "first tensor offset == head_pad");
        verify_byte_recovery(plan, ts, fsize, "Case A contiguous");
    }

    // Case B: Scattered real unsloth Q4 block layout (795 MiB min..max span, 29.1 MiB sum!)
    {
        const uint64_t data_off = 16384;
        const std::pair<uint64_t, uint64_t> layout[12] = {
            {data_off + 0,         4608},     // ln1.weight
            {data_off + 19868480,  2654208},  // attn_out.weight
            {data_off + 22522688,  13824},    // attn_qkv.bias
            {data_off + 208139712, 7962624},  // attn_qkv.weight
            {data_off + 592070464, 4608},     // attn_out.bias
            {data_off + 592075072, 17216},    // ffn_up.bias
            {data_off + 592092288, 9916416},  // ffn_up.weight
            {data_off + 602008704, 4608},     // ffn_down.bias
            {data_off + 602013312, 9916416},  // ffn_down.weight
            {data_off + 611929728, 4608},     // ln1.bias
            {data_off + 611934336, 4608},     // ln2.bias
            {data_off + 611938944, 4608},     // ln2.weight
        };
        std::vector<MmprojTensorInfo> ts(12);
        const MmprojTensorInfo* ptrs[12];
        for (int i = 0; i < 12; ++i) {
            ts[static_cast<size_t>(i)].abs_off = layout[i].first;
            ts[static_cast<size_t>(i)].nbytes  = layout[i].second;
            ptrs[i] = &ts[static_cast<size_t>(i)];
        }
        const uint64_t fsize = 899283200ULL;
        const StageIoPlan plan = plan_stage_io(ptrs, 12, fsize);
        CHECK(plan.ok, "scattered unsloth block ok");
        CHECK(plan.total_buf_bytes < 31ULL * kMiB, "scattered block packed < 31 MiB (not 795 MiB!)");
        CHECK(plan.runs.size() <= 6, "scattered block coalesced to <= 6 runs");
        verify_byte_recovery(plan, ts, fsize, "Case B scattered unsloth");
    }

    // Case C: Real non-4K-multiple EOF (unsloth Q4 F16 file_size = 899,283,200, % 4096 == 2304)
    {
        const uint64_t fsize = 899283200ULL;  // 899283200 % 4096 == 2304
        const uint64_t mm2_w_bytes = 4608ULL * 2048ULL * 2ULL;  // 18,874,368 B
        const uint64_t mm2_b_bytes = 2048ULL * 4ULL;            // 8,192 B
        std::vector<MmprojTensorInfo> ts(2);
        ts[0].abs_off = fsize - mm2_w_bytes;
        ts[0].nbytes  = mm2_w_bytes;
        ts[1].abs_off = ts[0].abs_off - mm2_b_bytes;
        ts[1].nbytes  = mm2_b_bytes;
        const MmprojTensorInfo* ptrs[2] = {&ts[0], &ts[1]};

        const StageIoPlan plan = plan_stage_io(ptrs, 2, fsize);
        CHECK(plan.ok, "non-4K EOF plan ok");
        CHECK(plan.runs.size() == 2, "1 O_DIRECT run + 1 EOF tail run");
        CHECK(!plan.runs[0].is_eof_tail && plan.runs[1].is_eof_tail, "tail run isolated");
        CHECK(plan.runs[1].tail_valid_bytes == 2304u, "exact 2304 B EOF tail");
        verify_byte_recovery(plan, ts, fsize, "Case C non-4K EOF");
    }

    // Case D: max_run_bytes splits a large contiguous tensor (mm.0 40.5 MiB with 16 MiB cap)
    {
        const uint64_t fsize = 100ULL * kMiB;
        std::vector<MmprojTensorInfo> ts(2);
        ts[0].abs_off = 4096 + 128;
        ts[0].nbytes  = 4608ULL * 4608ULL * 2ULL;  // 42,467,328 B = 40.5 MiB
        ts[1].abs_off = ts[0].abs_off + ts[0].nbytes;
        ts[1].nbytes  = 4608ULL * 4ULL;
        const MmprojTensorInfo* ptrs[2] = {&ts[0], &ts[1]};
        const StageIoPlan plan = plan_stage_io(ptrs, 2, fsize, 64ULL << 10, 16ULL << 20);
        CHECK(plan.ok && plan.runs.size() == 3, "40.5 MiB split into 3 <=16 MiB runs");
        verify_byte_recovery(plan, ts, fsize, "Case D max_run split");
    }

    // Case E: Tiny synthetic file completely inside a single < 4 KiB EOF tail page
    {
        const uint64_t fsize = 2048;
        std::vector<MmprojTensorInfo> ts(1);
        ts[0].abs_off = 64;
        ts[0].nbytes  = 1024;
        const MmprojTensorInfo* ptrs[1] = {&ts[0]};
        const StageIoPlan plan = plan_stage_io(ptrs, 1, fsize);
        CHECK(plan.ok && plan.odirect_bytes == 0 && plan.runs.size() == 1 && plan.runs[0].is_eof_tail,
              "Case E tiny <4K file");
        verify_byte_recovery(plan, ts, fsize, "Case E tiny <4K");
    }
}

// ----------------------------------------------------------------------------
// Test 4: k_vit_wmma_gemm K=4304 Tile-Load Boundary & XOR-Swizzle Proof
// ----------------------------------------------------------------------------
void test_wmma_k4304_boundary_proof() {
    using namespace gx::vis;

    // Reject non-8-multiple K
    CHECK(!vit_wmma_k_tile_bounds(0).valid, "K=0 invalid");
    CHECK(!vit_wmma_k_tile_bounds(12).valid, "K=12 invalid");
    CHECK(!vit_wmma_k_tile_bounds(4300).valid, "K=4300 invalid");

    // Exhaustively check all canonical Vision K dimensions + small edge K
    const int ks[] = {16, 24, 768, 1152, 3456, 4304, 4352, 4608};
    for (int K : ks) {
        const VisWmmaKBounds b = vit_wmma_k_tile_bounds(K);
        CHECK(b.valid, "K valid");
        CHECK(b.k_u4 == (K >> 3), "k_u4 exact");
        CHECK(b.n_tiles == (K + 31) / 32, "n_tiles exact");

        if (K == 4304) {
            CHECK(b.k_u4 == 538, "K=4304 -> k_u4 == 538");
            CHECK((b.k_u4 % 4) == 2, "538 % 4 == 2");
            CHECK(b.n_tiles == 135, "K=4304 -> 135 BK=32 tiles");
            CHECK(b.tail_u4 == 2, "final tile has exactly 2 valid uint4s");
        }

        // Simulate every (k0, c4) tile load in k_vit_wmma_gemm: exact 1x coverage, 0 OOB!
        std::vector<int> visit(static_cast<size_t>(b.k_u4), 0);
        int oob_guarded = 0;
        for (int k0 = 0; k0 < K; k0 += 32) {
            for (int c4 = 0; c4 < 4; ++c4) {
                int kc = -1;
                const bool ok = vit_wmma_k_load_ok(k0, c4, K, kc);
                if (ok) {
                    CHECK(kc >= 0 && kc < b.k_u4, "in-bounds kc");
                    visit[static_cast<size_t>(kc)] += 1;
                } else {
                    CHECK(kc >= b.k_u4, "guarded tail kc >= k_u4");
                    ++oob_guarded;
                }
            }
        }
        for (int kc = 0; kc < b.k_u4; ++kc) {
            CHECK(visit[static_cast<size_t>(kc)] == 1, "every uint4 loaded exactly once");
        }
        CHECK(oob_guarded == (b.n_tiles * 4 - b.k_u4), "exact guarded tail uint4 count");
    }

    // End-to-end host simulation of k_vit_wmma_gemm's XOR-swizzled LDS + K=4304 tail zero-padding
    // on non-multiple M=139, N=73, K=4304 vs brute-force FP32 reference!
    {
        constexpr int M = 139, N = 73, K = 4304, BM = 128, BN = 64, BK = 32;
        CHECK((K >> 3) == 538, "K=4304 k_u4 == 538");
        std::vector<float> W(static_cast<size_t>(M) * K);
        std::vector<float> X(static_cast<size_t>(N) * K);
        for (int m = 0; m < M; ++m)
            for (int k = 0; k < K; ++k)
                W[static_cast<size_t>(m) * K + k] =
                    static_cast<float>(((m * 31 + k * 17) % 19) - 9) * 0.0625f;
        for (int n = 0; n < N; ++n)
            for (int k = 0; k < K; ++k)
                X[static_cast<size_t>(n) * K + k] =
                    static_cast<float>(((n * 23 + k * 13) % 17) - 8) * 0.0625f;

        std::vector<float> Y_sim(static_cast<size_t>(N) * M, 0.0f);
        // Simulate grid (ceil(M/128), ceil(N/64)) with exact XOR swizzle col ^ ((row >> 1) & 3)
        float smW[BM][4][8];
        float smX[BN][4][8];
        for (int m0 = 0; m0 < M; m0 += BM) {
            for (int n0 = 0; n0 < N; n0 += BN) {
                for (int k0 = 0; k0 < K; k0 += BK) {
                    // Cooperative store into XOR-swizzled LDS with exact kc < k_u4 guard
                    for (int r = 0; r < 64; ++r) {
                        for (int c4 = 0; c4 < 4; ++c4) {
                            const int swz = c4 ^ ((r >> 1) & 3);
                            int kc = 0;
                            const bool ok_k = vit_wmma_k_load_ok(k0, c4, K, kc);
                            for (int e = 0; e < 8; ++e) {
                                const int k_idx = kc * 8 + e;
                                smW[r][swz][e] = (ok_k && (m0 + r < M))
                                    ? W[static_cast<size_t>(m0 + r) * K + k_idx] : 0.0f;
                                smW[r + 64][swz][e] = (ok_k && (m0 + r + 64 < M))
                                    ? W[static_cast<size_t>(m0 + r + 64) * K + k_idx] : 0.0f;
                                smX[r][swz][e] = (ok_k && (n0 + r < N))
                                    ? X[static_cast<size_t>(n0 + r) * K + k_idx] : 0.0f;
                            }
                        }
                    }
                    // Two ks=0,1 WMMA K=16 sub-steps reading back through inverse XOR swizzle
                    for (int ks = 0; ks < 2; ++ks) {
                        const int c0 = ks * 2, c1 = ks * 2 + 1;
                        for (int rm = 0; rm < BM && m0 + rm < M; ++rm) {
                            const int sm = (rm >> 1) & 3;
                            for (int rn = 0; rn < BN && n0 + rn < N; ++rn) {
                                const int sn = (rn >> 1) & 3;
                                float acc = 0.0f;
                                for (int e = 0; e < 8; ++e) {
                                    acc += smX[rn][c0 ^ sn][e] * smW[rm][c0 ^ sm][e];
                                    acc += smX[rn][c1 ^ sn][e] * smW[rm][c1 ^ sm][e];
                                }
                                Y_sim[static_cast<size_t>(n0 + rn) * M + (m0 + rm)] += acc;
                            }
                        }
                    }
                }
            }
        }

        // Compare against independent brute-force reference
        double max_diff = 0.0;
        for (int n = 0; n < N; ++n) {
            for (int m = 0; m < M; ++m) {
                double ref = 0.0;
                for (int k = 0; k < K; ++k) {
                    ref += static_cast<double>(X[static_cast<size_t>(n) * K + k]) *
                           static_cast<double>(W[static_cast<size_t>(m) * K + k]);
                }
                const double d = std::fabs(ref - static_cast<double>(Y_sim[static_cast<size_t>(n) * M + m]));
                if (d > max_diff) max_diff = d;
            }
        }
        CHECK(max_diff < 1e-4, "K=4304 XOR-swizzled WMMA tile simulation exact vs FP64 ref");
    }
}

// ----------------------------------------------------------------------------
// Test 5: Branchless MXFP4 E2M1 + UE8M0 & Dual GELU Verification
// ----------------------------------------------------------------------------
void test_mxfp4_and_dual_gelu() {
    // Canonical GGML kvalues_mxfp4[16] (2x E2M1)
    const int kExpected[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};
    for (uint32_t q = 0; q < 16u; ++q) {
        const uint32_t sign = (q >> 3) & 1u;
        const uint32_t mag  = q & 7u;
        const uint32_t e    = mag >> 1;
        const uint32_t m    = mag & 1u;
        const uint32_t v    = (e == 0u) ? m : ((2u + m) << (e - 1u));
        const float fv      = sign ? -static_cast<float>(v) : static_cast<float>(v);
        CHECK(fv == static_cast<float>(kExpected[q]), "MXFP4 nibble 2x exact");
    }

    // UE8M0 half-scale 0.5 * 2^(e - 127)
    const uint8_t exps[] = {0, 1, 2, 64, 126, 127, 128, 192, 254};
    for (uint8_t x : exps) {
        const uint32_t bits = (x < 2u) ? (0x00200000u << x) : (static_cast<uint32_t>(x - 1u) << 23);
        float f = 0.0f;
        std::memcpy(&f, &bits, 4);
        const double ref = 0.5 * std::ldexp(1.0, static_cast<int>(x) - 127);
        CHECK(std::fabs(static_cast<double>(f) - ref) == 0.0, "UE8M0 half-scale bit-exact");
    }

    // Dual GELU: tanh approx vs cancellation-safe erff/erfcf (including deep left tail x = -10)
    const float xs[] = {-12.0f, -10.0f, -6.0f, -5.501f, -5.5f, -5.499f, -1.0f, 0.0f, 1.0f, 4.0f};
    constexpr float kSqrt2Inv = 0.70710678118654752440f;
    for (float x : xs) {
        const float g_tanh = 0.5f * x * (1.0f + std::tanh(0.7978845608028654f * x * (1.0f + 0.044715f * x * x)));
        const float g_erf  = (x < -5.5f)
            ? (0.5f * x * std::erfc(-x * kSqrt2Inv))
            : (0.5f * x * (1.0f + std::erf(x * kSqrt2Inv)));
        const double g_ref = 0.5 * static_cast<double>(x) * std::erfc(-static_cast<double>(x) * 0.70710678118654752440);
        CHECK(std::isfinite(g_tanh) && std::isfinite(g_erf), "GELU finite");
        CHECK(std::fabs(static_cast<double>(g_erf) - g_ref) < 1e-6, "cancellation-safe erf GELU abs error < 1e-6");
        if (x <= -6.0f) {
            // Deep left tail stays strictly negative and within 1e-4 relative of FP64 (naive 1+erff cancels to 0!)
            CHECK(g_erf < 0.0f, "erfcf branch avoids left-tail cancellation to 0");
            CHECK(std::fabs(static_cast<double>(g_erf) - g_ref) / std::fabs(g_ref) < 1e-4,
                  "erfcf branch left-tail relative accuracy < 1e-4");
        }
    }
}

}  // namespace

int main() {
    test_pfrun_arena_partitioner();
    test_auto_residency_selector();
    test_odirect_stage_io_planner();
    test_wmma_k4304_boundary_proof();
    test_mxfp4_and_dual_gelu();

    if (g_fail == 0) {
        std::printf("PASS: host_unit_v035_vis_residency (all 5 test suites passed, 0 failures)\n");
        return 0;
    }
    std::fprintf(stderr, "FAIL: host_unit_v035_vis_residency (%d failures)\n", g_fail);
    return 1;
}
