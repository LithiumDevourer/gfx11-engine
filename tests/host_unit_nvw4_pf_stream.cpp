// tests/host_unit_nvw4_pf_stream.cpp — Standalone pure-CPU oracle for NV-W4
// (Tideway [N2] Phase-Aware Scan-Resistant Streaming Prefill).
//
// Compile & run:
//   g++ -O3 -std=c++20 -march=x86-64-v3 -Wall -Wextra -Werror -I src
//       tests/host_unit_nvw4_pf_stream.cpp -o /tmp/host_unit_nvw4_pf_stream -lpthread &&
//       /tmp/host_unit_nvw4_pf_stream
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <list>
#include <string>
#include <unordered_map>
#include <vector>

#include <sys/stat.h>
#include <unistd.h>

#include "prefill/prefill_t4_stream_v03.hpp"

namespace {

static int g_failures = 0;

#define CHECK(cond, msg, ...)                                                               \
    do {                                                                                    \
        if (!(cond)) {                                                                      \
            std::fprintf(stderr, "FAIL [%s:%d]: " msg "\n", __FILE__, __LINE__, ##__VA_ARGS__); \
            ++g_failures;                                                                   \
        }                                                                                   \
    } while (0)

static inline uint32_t xorshift32(uint32_t& s) noexcept {
    s ^= s << 13;
    s ^= s >> 17;
    s ^= s << 5;
    return s;
}

static void fill_pattern(uint8_t* p, size_t n, uint32_t seed) {
    uint32_t s = seed ? seed : 0x9E3779B9u;
    for (size_t i = 0; i < n; ++i) {
        p[i] = static_cast<uint8_t>((xorshift32(s) >> 16) & 0xFFu);
    }
}

struct MockModel {
    int n_layers = 0;
    int n_loc_exp = 0;
    int n_glob_exp = 0;
    int64_t gb = 0, ub = 0, db = 0;
    // Per-layer global expert tensors [L][n_glob_exp * bytes]
    std::vector<std::vector<uint8_t>> true_g, true_u, true_d;
    // Poisoned mmap copy where Tier-4 entries are overwritten with 0xEE to prove
    // Tier-4 NEVER reads from GGUF mmap (100% sourced from O_DIRECT .gxnvme!).
    std::vector<std::vector<uint8_t>> mmap_g, mmap_u, mmap_d;
    // Per-layer ex_loc[n_loc_exp], mmap_slot_ge[n_loc_exp], nhl, local->global map
    std::vector<std::vector<int>> ex_loc;
    std::vector<std::vector<uint16_t>> slot_ge;
    std::vector<std::vector<uint16_t>> li_to_ge;
    std::vector<int> nhl;
    std::vector<std::vector<bool>> is_t4_li;

    void build(int nl, int nloc, int64_t g_bytes, int64_t u_bytes, int64_t d_bytes,
               int nres_per_l, int t4_mod, uint32_t seed) {
        n_layers   = nl;
        n_loc_exp  = nloc;
        n_glob_exp = nloc * 2;
        gb = g_bytes;
        ub = u_bytes;
        db = d_bytes;

        true_g.resize(static_cast<size_t>(nl));
        true_u.resize(static_cast<size_t>(nl));
        true_d.resize(static_cast<size_t>(nl));
        mmap_g.resize(static_cast<size_t>(nl));
        mmap_u.resize(static_cast<size_t>(nl));
        mmap_d.resize(static_cast<size_t>(nl));
        ex_loc.resize(static_cast<size_t>(nl));
        slot_ge.resize(static_cast<size_t>(nl));
        li_to_ge.resize(static_cast<size_t>(nl));
        nhl.assign(static_cast<size_t>(nl), 0);
        is_t4_li.resize(static_cast<size_t>(nl));

        uint32_t rng = seed;
        for (int L = 0; L < nl; ++L) {
            true_g[static_cast<size_t>(L)].resize(static_cast<size_t>(n_glob_exp) * static_cast<size_t>(gb));
            true_u[static_cast<size_t>(L)].resize(static_cast<size_t>(n_glob_exp) * static_cast<size_t>(ub));
            true_d[static_cast<size_t>(L)].resize(static_cast<size_t>(n_glob_exp) * static_cast<size_t>(db));
            for (int ge = 0; ge < n_glob_exp; ++ge) {
                fill_pattern(true_g[static_cast<size_t>(L)].data() + static_cast<size_t>(ge) * static_cast<size_t>(gb),
                             static_cast<size_t>(gb), seed ^ (static_cast<uint32_t>(L) << 20) ^ (static_cast<uint32_t>(ge) << 4) ^ 1u);
                fill_pattern(true_u[static_cast<size_t>(L)].data() + static_cast<size_t>(ge) * static_cast<size_t>(ub),
                             static_cast<size_t>(ub), seed ^ (static_cast<uint32_t>(L) << 20) ^ (static_cast<uint32_t>(ge) << 4) ^ 2u);
                fill_pattern(true_d[static_cast<size_t>(L)].data() + static_cast<size_t>(ge) * static_cast<size_t>(db),
                             static_cast<size_t>(db), seed ^ (static_cast<uint32_t>(L) << 20) ^ (static_cast<uint32_t>(ge) << 4) ^ 3u);
            }
            mmap_g[static_cast<size_t>(L)] = true_g[static_cast<size_t>(L)];
            mmap_u[static_cast<size_t>(L)] = true_u[static_cast<size_t>(L)];
            mmap_d[static_cast<size_t>(L)] = true_d[static_cast<size_t>(L)];

            // Non-trivial Max-Cut permutation for li -> ge
            std::vector<uint16_t> perm(static_cast<size_t>(n_glob_exp));
            for (int i = 0; i < n_glob_exp; ++i) perm[static_cast<size_t>(i)] = static_cast<uint16_t>(i);
            for (int i = n_glob_exp - 1; i > 0; --i) {
                const int j = static_cast<int>(xorshift32(rng) % static_cast<uint32_t>(i + 1));
                std::swap(perm[static_cast<size_t>(i)], perm[static_cast<size_t>(j)]);
            }
            li_to_ge[static_cast<size_t>(L)].resize(static_cast<size_t>(nloc));
            for (int li = 0; li < nloc; ++li) {
                li_to_ge[static_cast<size_t>(L)][static_cast<size_t>(li)] = perm[static_cast<size_t>(li)];
            }

            ex_loc[static_cast<size_t>(L)].assign(static_cast<size_t>(nloc), 0);
            slot_ge[static_cast<size_t>(L)].assign(static_cast<size_t>(nloc), 0u);
            is_t4_li[static_cast<size_t>(L)].assign(static_cast<size_t>(nloc), false);

            // Shuffle which local experts are VRAM vs host, then interleave Tier-3 and Tier-4.
            int res_cur = 0;
            int hs_cur = 0;
            for (int li = 0; li < nloc; ++li) {
                const bool in_vram = ((li + L) % 4 == 0) && (res_cur < nres_per_l);
                if (in_vram) {
                    ex_loc[static_cast<size_t>(L)][static_cast<size_t>(li)] = res_cur++;
                } else {
                    const int hs = hs_cur++;
                    ex_loc[static_cast<size_t>(L)][static_cast<size_t>(li)] = ~hs;
                    const uint16_t ge = li_to_ge[static_cast<size_t>(L)][static_cast<size_t>(li)];
                    slot_ge[static_cast<size_t>(L)][static_cast<size_t>(hs)] = ge;
                    const bool is_t4 = (t4_mod > 0) && (((hs + L * 3) % t4_mod) != 0);
                    is_t4_li[static_cast<size_t>(L)][static_cast<size_t>(li)] = is_t4;
                    if (is_t4) {
                        // Poison mmap bytes for Tier-4 experts to prove they are NEVER read from mmap!
                        std::memset(mmap_g[static_cast<size_t>(L)].data() + static_cast<size_t>(ge) * static_cast<size_t>(gb),
                                    0xEE, static_cast<size_t>(gb));
                        std::memset(mmap_u[static_cast<size_t>(L)].data() + static_cast<size_t>(ge) * static_cast<size_t>(ub),
                                    0xEE, static_cast<size_t>(ub));
                        std::memset(mmap_d[static_cast<size_t>(L)].data() + static_cast<size_t>(ge) * static_cast<size_t>(db),
                                    0xEE, static_cast<size_t>(db));
                    }
                }
            }
            nhl[static_cast<size_t>(L)] = hs_cur;
        }
    }

    bool write_gxnvme(const std::string& dir, const std::string& fname, std::string& err) const {
        std::vector<gx::nvme::ExpertWriteSpec> specs;
        for (int L = 0; L < n_layers; ++L) {
            for (int li = 0; li < n_loc_exp; ++li) {
                if (!is_t4_li[static_cast<size_t>(L)][static_cast<size_t>(li)]) continue;
                const uint16_t ge = li_to_ge[static_cast<size_t>(L)][static_cast<size_t>(li)];
                gx::nvme::ExpertWriteSpec ws{};
                ws.layer      = static_cast<uint32_t>(L);
                ws.local_exp  = static_cast<uint32_t>(li);
                ws.gate_raw   = true_g[static_cast<size_t>(L)].data() + static_cast<size_t>(ge) * static_cast<size_t>(gb);
                ws.gate_bytes = static_cast<uint32_t>(gb);
                ws.gate_type  = 14u;
                ws.gate_rb    = 64u;
                ws.up_raw     = true_u[static_cast<size_t>(L)].data() + static_cast<size_t>(ge) * static_cast<size_t>(ub);
                ws.up_bytes   = static_cast<uint32_t>(ub);
                ws.up_type    = 14u;
                ws.up_rb      = 64u;
                ws.down_raw   = true_d[static_cast<size_t>(L)].data() + static_cast<size_t>(ge) * static_cast<size_t>(db);
                ws.down_bytes = static_cast<uint32_t>(db);
                ws.down_type  = 8u;
                ws.down_rb    = 64u;
                specs.push_back(ws);
            }
        }
        gx::nvme::NvmeStoreModelMeta meta{};
        meta.rank      = 0u;
        meta.n_layers  = static_cast<uint32_t>(n_layers);
        meta.n_loc_exp = static_cast<uint32_t>(n_loc_exp);
        meta.embd      = 256u;
        meta.moe_inter = 64u;
        meta.top_k     = 4u;
        meta.model_tag = "nvw4_unit_test";
        return gx::nvme::NvmeExpertStoreWriter::write_store(
            dir, fname, meta, specs, /*compute_crc=*/true, /*allow_tmp_selftest=*/true, err);
    }

    void build_reference_slot(int L, int hs, uint8_t* dst) const {
        const uint16_t ge = slot_ge[static_cast<size_t>(L)][static_cast<size_t>(hs)];
        std::memcpy(dst,
                    true_g[static_cast<size_t>(L)].data() + static_cast<size_t>(ge) * static_cast<size_t>(gb),
                    static_cast<size_t>(gb));
        std::memcpy(dst + gb,
                    true_u[static_cast<size_t>(L)].data() + static_cast<size_t>(ge) * static_cast<size_t>(ub),
                    static_cast<size_t>(ub));
        std::memcpy(dst + gb + ub,
                    true_d[static_cast<size_t>(L)].data() + static_cast<size_t>(ge) * static_cast<size_t>(db),
                    static_cast<size_t>(db));
    }
};

// Test 1: Tier-3 mmap anchor vs Tier-4 O_DIRECT .gxnvme split across BOTH 64B-aligned
// (QFN/35B fast path) AND non-64B-aligned (general padded unpack) shapes, tiled slices.
static void test_tier3_anchor_vs_tier4_odirect(const std::string& tmp_dir) {
    struct Shape { int64_t gb, ub, db; const char* tag; };
    const Shape shapes[2] = {
        {4096, 4096, 4096, "aligned_64B_fastpath"},
        {1300, 1420, 1750, "unaligned_64B_padded"},
    };
    for (const Shape& sh : shapes) {
        MockModel mm;
        mm.build(/*nl=*/4, /*nloc=*/48, sh.gb, sh.ub, sh.db, /*nres=*/8, /*t4_mod=*/3, 0x12345678u);
        const std::string fname = std::string("test1_") + sh.tag + ".gxnvme";
        std::string err;
        CHECK(mm.write_gxnvme(tmp_dir, fname, err), "write_gxnvme(%s) failed: %s", sh.tag, err.c_str());

        gx::nvme::NvmeExpertStore store;
        CHECK(store.open(tmp_dir + "/" + fname, /*require_odirect=*/false, err),
              "store.open(%s) failed: %s", sh.tag, err.c_str());

        gx::nvw4_pf::OdirectStoreReader reader;
        const int64_t st = sh.gb + sh.ub + sh.db;

        for (int L = 0; L < mm.n_layers; ++L) {
            gx::nvw4_pf::LayerTierMap tmap;
            gx::nvw4_pf::build_layer_tier_map(mm.ex_loc[static_cast<size_t>(L)].data(),
                                              mm.n_loc_exp, mm.nhl[static_cast<size_t>(L)], L,
                                              sh.gb, sh.ub, sh.db, store, tmap);
            const int nhl = mm.nhl[static_cast<size_t>(L)];
            CHECK(static_cast<int>(tmap.t3_hs.size() + tmap.t4_items.size()) == nhl,
                  "%s L=%d partition sum mismatch", sh.tag, L);

            gx::nvw4_pf::MmapSliceView mv{};
            mv.g_ptr = mm.mmap_g[static_cast<size_t>(L)].data();
            mv.u_ptr = mm.mmap_u[static_cast<size_t>(L)].data();
            mv.d_ptr = mm.mmap_d[static_cast<size_t>(L)].data();
            mv.g_fd = mv.u_fd = mv.d_fd = -1;  // forbid any buffered pread fallback!

            // Stream in non-multiple tiles (tile = 13) to test slice boundary handling.
            std::vector<uint8_t> out(static_cast<size_t>(nhl) * static_cast<size_t>(st), 0xCC);
            gx::nvw4_pf::HybridSliceStats hstats{};
            for (int hs0 = 0; hs0 < nhl; hs0 += 13) {
                const int cnt = std::min(13, nhl - hs0);
                const bool ok = gx::nvw4_pf::stream_hybrid_slice_cpu(
                    tmap, mv, mm.slot_ge[static_cast<size_t>(L)].data(), store, reader,
                    hs0, cnt, sh.gb, sh.ub, sh.db,
                    out.data() + static_cast<size_t>(hs0) * static_cast<size_t>(st),
                    /*rank=*/0, /*max_threads=*/4, nullptr, 0, &hstats);
                CHECK(ok, "%s L=%d hs0=%d stream_hybrid_slice_cpu failed", sh.tag, L, hs0);
            }

            CHECK(hstats.pread_fallbacks == 0u, "%s L=%d unexpected pread fallback", sh.tag, L);
            CHECK(hstats.mmap_copies == tmap.t3_hs.size(),
                  "%s L=%d expected %zu mmap copies got %llu",
                  sh.tag, L, tmap.t3_hs.size(), static_cast<unsigned long long>(hstats.mmap_copies));
            CHECK(hstats.odirect_reads == tmap.t4_items.size(),
                  "%s L=%d expected %zu odirect reads got %llu",
                  sh.tag, L, tmap.t4_items.size(), static_cast<unsigned long long>(hstats.odirect_reads));

            std::vector<uint8_t> ref(static_cast<size_t>(st));
            for (int hs = 0; hs < nhl; ++hs) {
                mm.build_reference_slot(L, hs, ref.data());
                const uint8_t* got = out.data() + static_cast<size_t>(hs) * static_cast<size_t>(st);
                CHECK(std::memcmp(got, ref.data(), static_cast<size_t>(st)) == 0,
                      "%s L=%d hs=%d byte mismatch (t4=%d)",
                      sh.tag, L, hs, tmap.hs_to_nvme[static_cast<size_t>(hs)] >= 0 ? 1 : 0);
            }
        }
        reader.shutdown();
        store.close();
        ::unlink((tmp_dir + "/" + fname).c_str());
    }
    std::printf("  [PASS] Test 1: Tier-3 mmap anchor vs Tier-4 O_DIRECT .gxnvme split (aligned + padded, 0 byte diffs)\n");
}

// Simulated deterministic int32 fixed-point routed MoE forward pass (mirrors k_pfc_moe_gu/down):
// Experts with ecnt[li] == 0 are NEVER read (matching every prefill MoE kernel's `if (cnt == 0) return;`).
static std::vector<int32_t> eval_mock_moe_layer(int n_tokens, int embd, int ffn, int topk,
                                                const std::vector<int>& tok_li,
                                                const std::vector<float>& tok_w,
                                                const std::vector<float>& x_in,
                                                const std::vector<int>& ex_loc,
                                                const std::vector<uint8_t>& vram_buf,
                                                const std::vector<uint8_t>& host_dma_buf,
                                                int64_t gb, int64_t ub, int64_t db) {
    const int n_loc = static_cast<int>(ex_loc.size());
    std::vector<int> ecnt(static_cast<size_t>(n_loc), 0);
    for (int i = 0; i < n_tokens * topk; ++i) {
        const int li = tok_li[static_cast<size_t>(i)];
        if (li >= 0 && li < n_loc) ++ecnt[static_cast<size_t>(li)];
    }
    const int64_t st = gb + ub + db;
    std::vector<int32_t> routed(static_cast<size_t>(n_tokens) * static_cast<size_t>(embd), 0);
    constexpr float kScale = 131072.0f;  // kPfRoutedScale = 2^17

    for (int li = 0; li < n_loc; ++li) {
        if (ecnt[static_cast<size_t>(li)] == 0) continue;  // exact kernel guard!
        const int lv = ex_loc[static_cast<size_t>(li)];
        const uint8_t* ex = (lv >= 0)
            ? (vram_buf.data() + static_cast<size_t>(lv) * static_cast<size_t>(st))
            : (host_dma_buf.data() + static_cast<size_t>(~lv) * static_cast<size_t>(st));
        const int8_t* wg = reinterpret_cast<const int8_t*>(ex);
        const int8_t* wu = reinterpret_cast<const int8_t*>(ex + gb);
        const int8_t* wd = reinterpret_cast<const int8_t*>(ex + gb + ub);

        for (int t = 0; t < n_tokens; ++t) {
            for (int k = 0; k < topk; ++k) {
                if (tok_li[static_cast<size_t>(t * topk + k)] != li) continue;
                const float rw = tok_w[static_cast<size_t>(t * topk + k)];
                std::vector<float> h(static_cast<size_t>(ffn), 0.0f);
                for (int r = 0; r < ffn; ++r) {
                    float ag = 0.0f, au = 0.0f;
                    for (int c = 0; c < embd; ++c) {
                        const float xv = x_in[static_cast<size_t>(t * embd + c)];
                        ag = std::fma(static_cast<float>(wg[r * embd + c]) * (1.0f / 127.0f), xv, ag);
                        au = std::fma(static_cast<float>(wu[r * embd + c]) * (1.0f / 127.0f), xv, au);
                    }
                    const float silu = ag / (1.0f + std::exp(-ag));
                    h[static_cast<size_t>(r)] = silu * au;
                }
                for (int e = 0; e < embd; ++e) {
                    float acc = 0.0f;
                    for (int r = 0; r < ffn; ++r) {
                        acc = std::fma(static_cast<float>(wd[e * ffn + r]) * (1.0f / 127.0f),
                                       h[static_cast<size_t>(r)], acc);
                    }
                    const int32_t q = static_cast<int32_t>(std::lrintf(rw * acc * kScale));
                    routed[static_cast<size_t>(t * embd + e)] += q;
                }
            }
        }
    }
    return routed;
}

// Test 2: Active-expert prefill filtering (ecnt > 0) skips unrouted Tier-4 experts completely
// while producing 0-ULP bit-identical MoE outputs across 0%, 15%, 50%, 85%, and 100% routing density.
static void test_active_expert_filtering_0ulp(const std::string& tmp_dir) {
    constexpr int kEmbd = 32;
    constexpr int kFfn  = 16;
    constexpr int kLoc  = 64;
    constexpr int kTopK = 4;
    const int64_t gb = kFfn * kEmbd;
    const int64_t ub = kFfn * kEmbd;
    const int64_t db = kEmbd * kFfn;
    const int64_t st = gb + ub + db;

    MockModel mm;
    mm.build(/*nl=*/2, kLoc, gb, ub, db, /*nres=*/12, /*t4_mod=*/2, 0xCAFEBABEu);
    const std::string fname = "test2_active_filter.gxnvme";
    std::string err;
    CHECK(mm.write_gxnvme(tmp_dir, fname, err), "test2 write_gxnvme failed: %s", err.c_str());

    gx::nvme::NvmeExpertStore store;
    CHECK(store.open(tmp_dir + "/" + fname, /*require_odirect=*/false, err),
          "test2 store.open failed: %s", err.c_str());
    gx::nvw4_pf::OdirectStoreReader reader;

    // Build VRAM buffer for Layer 0 (shared by both reference & filtered paths).
    const int L = 0;
    const int nhl = mm.nhl[0];
    std::vector<uint8_t> vram_buf(16u * static_cast<size_t>(st), 0u);
    for (int li = 0; li < kLoc; ++li) {
        const int lv = mm.ex_loc[0][static_cast<size_t>(li)];
        if (lv >= 0) {
            const uint16_t ge = mm.li_to_ge[0][static_cast<size_t>(li)];
            uint8_t* dst = vram_buf.data() + static_cast<size_t>(lv) * static_cast<size_t>(st);
            std::memcpy(dst, mm.true_g[0].data() + static_cast<size_t>(ge) * static_cast<size_t>(gb), static_cast<size_t>(gb));
            std::memcpy(dst + gb, mm.true_u[0].data() + static_cast<size_t>(ge) * static_cast<size_t>(ub), static_cast<size_t>(ub));
            std::memcpy(dst + gb + ub, mm.true_d[0].data() + static_cast<size_t>(ge) * static_cast<size_t>(db), static_cast<size_t>(db));
        }
    }

    gx::nvw4_pf::LayerTierMap tmap;
    gx::nvw4_pf::build_layer_tier_map(mm.ex_loc[0].data(), kLoc, nhl, L, gb, ub, db, store, tmap);
    gx::nvw4_pf::MmapSliceView mv{mm.mmap_g[0].data(), mm.mmap_u[0].data(), mm.mmap_d[0].data(),
                                  -1, -1, -1, 0, 0, 0};

    // Unfiltered ground-truth host_dma_buf (all Tier-3 + all Tier-4).
    std::vector<uint8_t> ref_host(static_cast<size_t>(nhl) * static_cast<size_t>(st), 0u);
    for (int hs = 0; hs < nhl; ++hs) {
        mm.build_reference_slot(0, hs, ref_host.data() + static_cast<size_t>(hs) * static_cast<size_t>(st));
    }

    // Test five sparsity regimes: 0% T4 routed, 15%, 50%, 85%, 100% T4 routed.
    const int target_pcts[5] = {0, 15, 50, 85, 100};
    uint32_t rng = 0x55AA1234u;
    for (int pct : target_pcts) {
        // Choose subset of Tier-4 local experts to activate.
        std::vector<int> allowed_li;
        int exp_t4_active = 0;
        for (int li = 0; li < kLoc; ++li) {
            if (!mm.is_t4_li[0][static_cast<size_t>(li)]) {
                allowed_li.push_back(li);
            } else {
                const bool pick = (pct == 100) ||
                                  (pct > 0 && static_cast<int>((li * 37) % 100) < pct);
                if (pick) {
                    allowed_li.push_back(li);
                    ++exp_t4_active;
                }
            }
        }
        const int n_tokens = std::max(16, static_cast<int>(allowed_li.size()));
        std::vector<int> tok_li(static_cast<size_t>(n_tokens * kTopK), 0);
        std::vector<float> tok_w(static_cast<size_t>(n_tokens * kTopK), 0.25f);
        std::vector<int> ecnt(static_cast<size_t>(kLoc), 0);
        for (int t = 0; t < n_tokens; ++t) {
            for (int k = 0; k < kTopK; ++k) {
                const int li = allowed_li[static_cast<size_t>((t + k * 7) % static_cast<int>(allowed_li.size()))];
                tok_li[static_cast<size_t>(t * kTopK + k)] = li;
                tok_w[static_cast<size_t>(t * kTopK + k)] = 0.1f + 0.15f * static_cast<float>(k);
                ++ecnt[static_cast<size_t>(li)];
            }
        }
        std::vector<float> x_in(static_cast<size_t>(n_tokens * kEmbd));
        for (float& v : x_in) {
            v = (static_cast<float>(static_cast<int32_t>(xorshift32(rng) % 2001u) - 1000)) * 0.002f;
        }

        // Pre-fill filtered staging buffer with 0xCD poison so unrouted slots prove 0 writes!
        std::vector<uint8_t> filt_host(static_cast<size_t>(nhl) * static_cast<size_t>(st), 0xCD);
        gx::nvw4_pf::HybridSliceStats hstats{};
        const bool ok = gx::nvw4_pf::stream_hybrid_slice_cpu(
            tmap, mv, mm.slot_ge[0].data(), store, reader,
            0, nhl, gb, ub, db, filt_host.data(), /*rank=*/0, /*max_threads=*/2,
            ecnt.data(), kLoc, &hstats);
        CHECK(ok, "pct=%d stream_hybrid_slice_cpu failed", pct);

        const int exp_skipped = static_cast<int>(tmap.t4_items.size()) - exp_t4_active;
        CHECK(static_cast<int>(hstats.t4_active_exps) == exp_t4_active,
              "pct=%d t4_active=%llu != %d", pct,
              static_cast<unsigned long long>(hstats.t4_active_exps), exp_t4_active);
        CHECK(static_cast<int>(hstats.t4_skipped_exps) == exp_skipped,
              "pct=%d t4_skipped=%llu != %d", pct,
              static_cast<unsigned long long>(hstats.t4_skipped_exps), exp_skipped);
        CHECK(static_cast<int>(hstats.odirect_reads) == exp_t4_active,
              "pct=%d odirect_reads=%llu != %d", pct,
              static_cast<unsigned long long>(hstats.odirect_reads), exp_t4_active);

        // Verify unrouted Tier-4 slots were NEVER written (still 0xCD poison).
        for (const auto& item : tmap.t4_items) {
            const uint8_t* slot_p = filt_host.data() + static_cast<size_t>(item.hs) * static_cast<size_t>(st);
            if (ecnt[static_cast<size_t>(item.li)] == 0) {
                bool untouched = true;
                for (int64_t b = 0; b < st; ++b) {
                    if (slot_p[b] != 0xCD) { untouched = false; break; }
                }
                CHECK(untouched, "pct=%d unrouted T4 hs=%d li=%d was unexpectedly touched!",
                      pct, item.hs, item.li);
            } else {
                const uint8_t* ref_p = ref_host.data() + static_cast<size_t>(item.hs) * static_cast<size_t>(st);
                CHECK(std::memcmp(slot_p, ref_p, static_cast<size_t>(st)) == 0,
                      "pct=%d routed T4 hs=%d li=%d mismatch", pct, item.hs, item.li);
            }
        }

        // Exact 0-ULP MoE output parity between unfiltered reference & active-filtered staging!
        const auto out_ref  = eval_mock_moe_layer(n_tokens, kEmbd, kFfn, kTopK, tok_li, tok_w,
                                                  x_in, mm.ex_loc[0], vram_buf, ref_host, gb, ub, db);
        const auto out_filt = eval_mock_moe_layer(n_tokens, kEmbd, kFfn, kTopK, tok_li, tok_w,
                                                  x_in, mm.ex_loc[0], vram_buf, filt_host, gb, ub, db);
        CHECK(out_ref == out_filt, "pct=%d 0-ULP MoE output mismatch!", pct);
    }

    reader.shutdown();
    store.close();
    ::unlink((tmp_dir + "/" + fname).c_str());
    std::printf("  [PASS] Test 2: Active-expert ecnt>0 filtering (0/15/50/85/100%%, 0-ULP bit-identical MoE output)\n");
}

// Test 3: MTYPE_UC HipFile P2P batch planner (GUARDRAILS §1.17 alignment, bounds, coalescing,
// replay parity) + coalesce_hs_runs (zero Tier-4 garbage transfer on H2D).
static void test_p2p_mtype_uc_planner_and_hs_coalescing(const std::string& tmp_dir) {
    const int64_t gb = 4096, ub = 4096, db = 3584;  // stride = 11776 (NOT 4 KiB multiple -> aligned_bytes = 12288)
    const int64_t st = gb + ub + db;
    MockModel mm;
    mm.build(/*nl=*/2, /*nloc=*/40, gb, ub, db, /*nres=*/4, /*t4_mod=*/2, 0xA1B2C3D4u);
    const std::string fname = "test3_p2p_plan.gxnvme";
    std::string err;
    CHECK(mm.write_gxnvme(tmp_dir, fname, err), "test3 write_gxnvme failed: %s", err.c_str());

    gx::nvme::NvmeExpertStore store;
    CHECK(store.open(tmp_dir + "/" + fname, /*require_odirect=*/false, err),
          "test3 store.open failed: %s", err.c_str());

    gx::nvw4_pf::LayerTierMap tmap;
    gx::nvw4_pf::build_layer_tier_map(mm.ex_loc[0].data(), mm.n_loc_exp, mm.nhl[0], 0,
                                      gb, ub, db, store, tmap);

    // 3a) Test coalesce_hs_runs on Tier-3 host slots: verify exact coverage & zero Tier-4 slots.
    std::vector<gx::nvw4_pf::ContiguousHsRun> hs_runs;
    gx::nvw4_pf::coalesce_hs_runs(tmap.t3_hs.data(), static_cast<int>(tmap.t3_hs.size()), hs_runs);
    std::vector<uint8_t> covered(static_cast<size_t>(mm.nhl[0]), 0u);
    int total_run_exps = 0;
    for (const auto& r : hs_runs) {
        for (int k = 0; k < r.count; ++k) {
            const int hs = r.hs_start + k;
            CHECK(hs == static_cast<int>(tmap.t3_hs[static_cast<size_t>(r.compact_start + k)]),
                  "hs_run compact mapping mismatch");
            CHECK(tmap.hs_to_nvme[static_cast<size_t>(hs)] < 0,
                  "hs_run erroneously covers Tier-4 slot hs=%d!", hs);
            ++covered[static_cast<size_t>(hs)];
            ++total_run_exps;
        }
    }
    CHECK(total_run_exps == static_cast<int>(tmap.t3_hs.size()), "hs_runs missed Tier-3 slots");
    for (int hs = 0; hs < mm.nhl[0]; ++hs) {
        const uint8_t expect = (tmap.hs_to_nvme[static_cast<size_t>(hs)] < 0) ? 1u : 0u;
        CHECK(covered[static_cast<size_t>(hs)] == expect, "hs=%d coverage=%u != %u",
              hs, covered[static_cast<size_t>(hs)], expect);
    }

    // 3b) Test plan_p2p_batches across tight (1-slot) and multi-slot (4-slot, 16-slot) MTYPE_UC slabs.
    const size_t exp_aligned = store.max_aligned_bytes();
    CHECK(exp_aligned == 12288u, "expected 12288 aligned_bytes got %zu", exp_aligned);

    const size_t uc_caps[3] = {exp_aligned, 4u * exp_aligned, 16u * exp_aligned};
    for (size_t cap_bytes : uc_caps) {
        std::vector<gx::nvw4_pf::P2pBatchPlan> batches;
        const bool ok = gx::nvw4_pf::plan_p2p_batches(tmap.t4_items, store, cap_bytes,
                                                      /*max_batch_runs=*/8u,
                                                      /*max_coalesce_bytes=*/32768u, batches);
        CHECK(ok, "plan_p2p_batches(cap=%zu) failed", cap_bytes);
        CHECK(!batches.empty(), "plan_p2p_batches produced empty batches");

        // Replay P2P batches through a simulated MTYPE_UC slab + D2D unpack into simulated R.dma_buf!
        std::vector<uint8_t> sim_uc(cap_bytes, 0x00);
        std::vector<uint8_t> sim_dma_buf(static_cast<size_t>(mm.nhl[0]) * static_cast<size_t>(st), 0xCC);
        size_t total_exps = 0u;
        size_t total_runs = 0u;
        for (const auto& bp : batches) {
            CHECK(bp.runs.size() == bp.dev_offs.size(), "runs/dev_offs size mismatch");
            CHECK(bp.runs.size() <= 8u, "exceeded max_batch_runs");
            std::memset(sim_uc.data(), 0xAA, sim_uc.size());
            for (size_t k = 0; k < bp.runs.size(); ++k) {
                const uint64_t foff = static_cast<uint64_t>(bp.runs[k].start_page) * gx::nvme::kAlignBytes;
                const size_t sz = static_cast<size_t>(bp.runs[k].num_pages) * gx::nvme::kAlignBytes;
                const int64_t doff = bp.dev_offs[k];
                CHECK((foff % gx::nvme::kAlignBytes) == 0u, "unaligned file_off");
                CHECK((sz % gx::nvme::kAlignBytes) == 0u, "unaligned transfer size");
                CHECK((doff % static_cast<int64_t>(gx::nvme::kAlignBytes)) == 0, "unaligned dev_off");
                CHECK(doff >= 0 && static_cast<size_t>(doff) + sz <= cap_bytes, "MTYPE_UC overflow!");
                int perr = 0;
                CHECK(gx::nvme::pread_all(store.fd(), sim_uc.data() + doff, sz, foff, perr),
                      "simulated P2P read failed errno=%d", perr);
            }
            total_runs += bp.runs.size();
            for (const auto& pe : bp.experts) {
                CHECK((pe.uc_off % gx::nvme::kAlignBytes) == 0u, "unaligned expert uc_off");
                const auto* d = store.desc_at(pe.nvme_slot);
                CHECK(d != nullptr && pe.uc_off + d->aligned_bytes <= cap_bytes, "expert uc_off OOB");
                uint8_t* dst = sim_dma_buf.data() + static_cast<size_t>(pe.hs) * static_cast<size_t>(st);
                gx::nvw4_pf::unpack_gxnvme_record_to_dense(
                    dst, sim_uc.data() + pe.uc_off, *d,
                    static_cast<size_t>(gb), static_cast<size_t>(ub), static_cast<size_t>(db));
                ++total_exps;
            }
        }
        CHECK(total_exps == tmap.t4_items.size(), "replayed experts mismatch");
        if (cap_bytes >= 4u * exp_aligned && tmap.t4_items.size() >= 4u) {
            CHECK(total_runs < total_exps, "expected adjacent .gxnvme experts to coalesce (runs=%zu exps=%zu)",
                  total_runs, total_exps);
        }
        std::vector<uint8_t> ref(static_cast<size_t>(st));
        for (const auto& it : tmap.t4_items) {
            mm.build_reference_slot(0, it.hs, ref.data());
            const uint8_t* got = sim_dma_buf.data() + static_cast<size_t>(it.hs) * static_cast<size_t>(st);
            CHECK(std::memcmp(got, ref.data(), static_cast<size_t>(st)) == 0,
                  "cap=%zu replayed P2P expert hs=%d mismatch", cap_bytes, it.hs);
        }
    }

    store.close();
    ::unlink((tmp_dir + "/" + fname).c_str());
    std::printf("  [PASS] Test 3: MTYPE_UC P2P planner (4 KiB aligned, coalesced, exact replay) & hs-run coalescer\n");
}

// Minimal exact LRU OS page-cache simulator proving Tideway [N2] Fig. 3a multi-chunk scan resistance.
class SimPageCache {
public:
    explicit SimPageCache(size_t cap_experts) : cap_(cap_experts) {}

    // Buffered read (GGUF pread or mmap): brings expert into page cache, evicting LRU if full.
    // Returns true on cache hit (0 SSD I/O), false on miss (evicts LRU if at capacity).
    bool access_buffered(uint64_t key, bool is_tier3) {
        auto it = pos_.find(key);
        if (it != pos_.end()) {
            lru_.splice(lru_.begin(), lru_, it->second);
            if (is_tier3) ++t3_hits_;
            return true;
        }
        if (is_tier3) ++t3_misses_;
        else          ++t4_buffered_misses_;
        if (lru_.size() >= cap_) {
            const auto [ev_key, ev_t3] = lru_.back();
            lru_.pop_back();
            pos_.erase(ev_key);
            if (ev_t3) ++t3_evictions_;
        }
        lru_.emplace_front(key, is_tier3);
        pos_[key] = lru_.begin();
        return false;
    }

    // O_DIRECT / HipFile P2P read: bypasses OS page cache completely (0 cache insertions, 0 evictions!).
    void access_odirect() { ++t4_odirect_reads_; }

    uint64_t t3_hits() const { return t3_hits_; }
    uint64_t t3_misses() const { return t3_misses_; }
    uint64_t t3_evictions() const { return t3_evictions_; }
    uint64_t t4_buffered_misses() const { return t4_buffered_misses_; }
    uint64_t t4_odirect_reads() const { return t4_odirect_reads_; }

private:
    size_t cap_;
    std::list<std::pair<uint64_t, bool>> lru_;
    std::unordered_map<uint64_t, std::list<std::pair<uint64_t, bool>>::iterator> pos_;
    uint64_t t3_hits_ = 0, t3_misses_ = 0, t3_evictions_ = 0;
    uint64_t t4_buffered_misses_ = 0, t4_odirect_reads_ = 0;
};

// Test 4: Multi-chunk (8 x 2048 = 16K) scan-resistance & zero page-cache pollution invariant.
static void test_multichunk_zero_page_cache_pollution(const std::string& tmp_dir) {
    constexpr int kLayers = 12;
    constexpr int kLoc    = 32;
    constexpr int kChunks = 8;
    const int64_t gb = 2048, ub = 2048, db = 2048;
    const int64_t st = gb + ub + db;

    MockModel mm;
    mm.build(kLayers, kLoc, gb, ub, db, /*nres=*/8, /*t4_mod=*/3, 0xFACEB00Cu);
    const std::string fname = "test4_multichunk.gxnvme";
    std::string err;
    CHECK(mm.write_gxnvme(tmp_dir, fname, err), "test4 write_gxnvme failed: %s", err.c_str());

    gx::nvme::NvmeExpertStore store;
    CHECK(store.open(tmp_dir + "/" + fname, /*require_odirect=*/false, err),
          "test4 store.open failed: %s", err.c_str());
    gx::nvw4_pf::OdirectStoreReader reader;

    std::vector<gx::nvw4_pf::LayerTierMap> maps(static_cast<size_t>(kLayers));
    size_t total_t3 = 0u, total_t4 = 0u;
    for (int L = 0; L < kLayers; ++L) {
        gx::nvw4_pf::build_layer_tier_map(mm.ex_loc[static_cast<size_t>(L)].data(),
                                          kLoc, mm.nhl[static_cast<size_t>(L)], L,
                                          gb, ub, db, store, maps[static_cast<size_t>(L)]);
        total_t3 += maps[static_cast<size_t>(L)].t3_hs.size();
        total_t4 += maps[static_cast<size_t>(L)].t4_items.size();
    }
    CHECK(total_t3 > 0u && total_t4 > 0u, "expected both Tier-3 and Tier-4 experts");

    // Set OS page-cache capacity to exact Tier-3 DDR5 footprint (+ small slack < Tier-4 size),
    // mirroring QFN UD-Q6_K_XL on a 64 GiB RAM host where Tier-3 fits in DDR5 but Tier-3+Tier-4 overflows!
    const size_t page_cache_cap = total_t3 + 4u;
    SimPageCache base_pc(page_cache_cap);
    SimPageCache nvw4_pc(page_cache_cap);

    uint64_t base_syscalls = 0u;
    uint64_t nvw4_odirect_ops = 0u;
    uint64_t nvw4_skipped = 0u;
    uint32_t rng = 0x77771234u;

    for (int ch = 0; ch < kChunks; ++ch) {
        for (int L = 0; L < kLayers; ++L) {
            const auto& tmap = maps[static_cast<size_t>(L)];
            const int nhl = tmap.nhl;

            // Construct synthetic chunk ecnt with ~35% unrouted Tier-4 tail experts.
            std::vector<int> ecnt(static_cast<size_t>(kLoc), 0);
            for (int li = 0; li < kLoc; ++li) {
                if (!mm.is_t4_li[static_cast<size_t>(L)][static_cast<size_t>(li)]) {
                    ecnt[static_cast<size_t>(li)] = 10;
                } else {
                    ecnt[static_cast<size_t>(li)] = ((xorshift32(rng) % 100u) < 65u) ? 3 : 0;
                }
            }

            // Baseline: 3 buffered pread()s per expert for EVERY host expert (Tier-3 + Tier-4).
            for (int hs = 0; hs < nhl; ++hs) {
                const uint64_t key = (static_cast<uint64_t>(L) << 16) | static_cast<uint64_t>(hs);
                const bool is_t3 = (tmap.hs_to_nvme[static_cast<size_t>(hs)] < 0);
                base_pc.access_buffered(key, is_t3);
                base_syscalls += 3u;
            }

            // NV-W4: Tier-3 anchored via mmap (buffered), active Tier-4 via 1 O_DIRECT read,
            // unrouted Tier-4 skipped!
            std::vector<uint8_t> out(static_cast<size_t>(nhl) * static_cast<size_t>(st), 0xCD);
            gx::nvw4_pf::MmapSliceView mv{mm.mmap_g[static_cast<size_t>(L)].data(),
                                          mm.mmap_u[static_cast<size_t>(L)].data(),
                                          mm.mmap_d[static_cast<size_t>(L)].data(),
                                          -1, -1, -1, 0, 0, 0};
            gx::nvw4_pf::HybridSliceStats hstats{};
            const bool ok = gx::nvw4_pf::stream_hybrid_slice_cpu(
                tmap, mv, mm.slot_ge[static_cast<size_t>(L)].data(), store, reader,
                0, nhl, gb, ub, db, out.data(), /*rank=*/0, /*max_threads=*/2,
                ecnt.data(), kLoc, &hstats);
            CHECK(ok, "chunk=%d L=%d stream_hybrid_slice_cpu failed", ch, L);
            CHECK(hstats.pread_fallbacks == 0u, "chunk=%d L=%d unexpected pread fallback", ch, L);

            for (int16_t hs : tmap.t3_hs) {
                const uint64_t key = (static_cast<uint64_t>(L) << 16) | static_cast<uint64_t>(hs);
                nvw4_pc.access_buffered(key, /*is_tier3=*/true);
            }
            for (uint64_t k = 0; k < hstats.odirect_reads; ++k) nvw4_pc.access_odirect();
            nvw4_odirect_ops += hstats.odirect_reads;
            nvw4_skipped     += hstats.t4_skipped_exps;

            // Byte-exact check on every Tier-3 and routed Tier-4 slot in every chunk!
            std::vector<uint8_t> ref(static_cast<size_t>(st));
            for (int hs = 0; hs < nhl; ++hs) {
                const int li = static_cast<int>(tmap.hs_to_li[static_cast<size_t>(hs)]);
                if (tmap.hs_to_nvme[static_cast<size_t>(hs)] >= 0 && ecnt[static_cast<size_t>(li)] == 0) {
                    continue;
                }
                mm.build_reference_slot(L, hs, ref.data());
                const uint8_t* got = out.data() + static_cast<size_t>(hs) * static_cast<size_t>(st);
                CHECK(std::memcmp(got, ref.data(), static_cast<size_t>(st)) == 0,
                      "chunk=%d L=%d hs=%d byte mismatch", ch, L, hs);
            }
        }
    }

    // Core Tideway [N2] invariants across 8 chunks:
    //   - Baseline suffers massive cyclic Tier-3 page-cache eviction (every chunk thrashing!)
    //   - NV-W4 suffers EXACTLY 0 Tier-3 evictions across all 8 chunks, 100% Tier-3 hit rate on
    //     chunks 1..7 (only 1 cold fault-in per Tier-3 expert on chunk 0!), and enters decode 100% warm!
    CHECK(base_pc.t3_evictions() > total_t3 * 4u,
          "expected baseline cyclic thrashing, got t3_evictions=%llu",
          static_cast<unsigned long long>(base_pc.t3_evictions()));
    CHECK(nvw4_pc.t3_evictions() == 0u,
          "NV-W4 caused Tier-3 page-cache evictions=%llu (must be 0!)",
          static_cast<unsigned long long>(nvw4_pc.t3_evictions()));
    CHECK(nvw4_pc.t3_misses() == total_t3,
          "NV-W4 Tier-3 misses=%llu != cold chunk-0 count %zu",
          static_cast<unsigned long long>(nvw4_pc.t3_misses()), total_t3);
    CHECK(nvw4_pc.t3_hits() == total_t3 * (kChunks - 1u),
          "NV-W4 Tier-3 hits=%llu != expected %zu",
          static_cast<unsigned long long>(nvw4_pc.t3_hits()), total_t3 * (kChunks - 1u));
    CHECK(nvw4_pc.t4_buffered_misses() == 0u,
          "NV-W4 polluted OS page cache with Tier-4 experts!");
    CHECK(nvw4_skipped > 0u, "expected active-expert filter to skip unrouted Tier-4 experts");
    CHECK(nvw4_odirect_ops * 3u < base_syscalls,
          "expected dramatic I/O op reduction vs 3x pread baseline");

    reader.shutdown();
    store.close();
    ::unlink((tmp_dir + "/" + fname).c_str());
    std::printf("  [PASS] Test 4: 8-chunk (16K) scan resistance: base_t3_evict=%llu vs nvw4_t3_evict=%llu "
                "(nvw4 t3_hits=%llu/%llu=100%% chunks 1..7, t4_odirect=%llu, t4_skipped=%llu vs base_preads=%llu)\n",
                static_cast<unsigned long long>(base_pc.t3_evictions()),
                static_cast<unsigned long long>(nvw4_pc.t3_evictions()),
                static_cast<unsigned long long>(nvw4_pc.t3_hits()),
                static_cast<unsigned long long>(total_t3 * (kChunks - 1u)),
                static_cast<unsigned long long>(nvw4_odirect_ops),
                static_cast<unsigned long long>(nvw4_skipped),
                static_cast<unsigned long long>(base_syscalls));
}

// ============================================================================================
// TEST 5: v0.3.0-polish Item 2 — Tri-State NV-W4 Auto-Gate (t4_frac >= 0.30)
// ============================================================================================
static void test_nvw4_tristate_auto_gate() {
    using gx::nvw4_pf::Nvw4Gate;
    using gx::nvw4_pf::decode_nvw4_gate;
    using gx::nvw4_pf::decode_nvw4_min_t4_frac;
    using gx::nvw4_pf::nvw4_should_activate;

    // 5A. Gate env parser
    CHECK(decode_nvw4_gate(nullptr) == Nvw4Gate::kAuto, "unset must decode to kAuto");
    CHECK(decode_nvw4_gate("")      == Nvw4Gate::kAuto, "empty must decode to kAuto");
    CHECK(decode_nvw4_gate("auto")  == Nvw4Gate::kAuto, "'auto' must decode to kAuto");
    CHECK(decode_nvw4_gate("0")     == Nvw4Gate::kForceOff, "'0' must decode to kForceOff");
    CHECK(decode_nvw4_gate("off")   == Nvw4Gate::kForceOff, "'off' must decode to kForceOff");
    CHECK(decode_nvw4_gate("1")     == Nvw4Gate::kForceOn, "'1' must decode to kForceOn");
    CHECK(decode_nvw4_gate("on")    == Nvw4Gate::kForceOn, "'on' must decode to kForceOn");
    CHECK(decode_nvw4_gate("bogus") == Nvw4Gate::kAuto, "unrecognized string must default to kAuto");

    // 5B. Min-fraction threshold parser + [0.0, 1.0] clamp + invalid fallback
    CHECK(std::fabs(decode_nvw4_min_t4_frac(nullptr) - 0.30) < 1e-12, "default min_t4_frac != 0.30");
    CHECK(std::fabs(decode_nvw4_min_t4_frac("")      - 0.30) < 1e-12, "empty min_t4_frac != 0.30");
    CHECK(std::fabs(decode_nvw4_min_t4_frac("0.45")  - 0.45) < 1e-12, "custom 0.45 parse failed");
    CHECK(std::fabs(decode_nvw4_min_t4_frac("-0.5")  - 0.00) < 1e-12, "negative must clamp to 0.0");
    CHECK(std::fabs(decode_nvw4_min_t4_frac("1.75")  - 1.00) < 1e-12, ">1.0 must clamp to 1.0");
    CHECK(std::fabs(decode_nvw4_min_t4_frac("nan")   - 0.30) < 1e-12, "NaN must fallback to 0.30");
    CHECK(std::fabs(decode_nvw4_min_t4_frac("inf")   - 0.30) < 1e-12, "Inf must fallback to 0.30");
    CHECK(std::fabs(decode_nvw4_min_t4_frac("abc")   - 0.30) < 1e-12, "invalid must fallback to 0.30");

    // 5C. Activation matrix across real Q6_K_XL operating points + exact threshold boundary
    const double def_thr = decode_nvw4_min_t4_frac(nullptr);
    // 0.0 (no T4 experts) -> false in all modes
    CHECK(!nvw4_should_activate(Nvw4Gate::kAuto,     0u, 15561u, def_thr), "0/15561 auto must be false");
    CHECK(!nvw4_should_activate(Nvw4Gate::kForceOn,  0u, 15561u, def_thr), "0/15561 force-on must be false");
    CHECK(!nvw4_should_activate(Nvw4Gate::kForceOff, 0u, 15561u, def_thr), "0/15561 force-off must be false");
    CHECK(!nvw4_should_activate(Nvw4Gate::kAuto,  1000u,     0u, def_thr), "0 host must be false");

    // 0.1524 (QFN UD-Q6_K_XL auto small-spill: 2372 / 15561) -> auto OFF, force-on ON, force-off OFF
    CHECK(!nvw4_should_activate(Nvw4Gate::kAuto,     2372u, 15561u, def_thr), "2372/15561 auto must be false");
    CHECK( nvw4_should_activate(Nvw4Gate::kForceOn,  2372u, 15561u, def_thr), "2372/15561 force-on must be true");
    CHECK(!nvw4_should_activate(Nvw4Gate::kForceOff, 2372u, 15561u, def_thr), "2372/15561 force-off must be false");

    // Exact boundary: 0.2999 -> false, 0.3000 -> true
    CHECK(!nvw4_should_activate(Nvw4Gate::kAuto, 2999u, 10000u, def_thr), "0.2999 auto must be false");
    CHECK( nvw4_should_activate(Nvw4Gate::kAuto, 3000u, 10000u, def_thr), "0.3000 auto must be true");

    // 0.7518 (QFN UD-Q6_K_XL heavy 400B spill: 11699 / 15561) -> auto ON, force-on ON, force-off OFF
    CHECK( nvw4_should_activate(Nvw4Gate::kAuto,     11699u, 15561u, def_thr), "11699/15561 auto must be true");
    CHECK( nvw4_should_activate(Nvw4Gate::kForceOn,  11699u, 15561u, def_thr), "11699/15561 force-on must be true");
    CHECK(!nvw4_should_activate(Nvw4Gate::kForceOff, 11699u, 15561u, def_thr), "11699/15561 force-off must be false");

    // Custom min_t4_frac override (e.g. 0.15 activates small-spill; 0.80 suppresses heavy-spill)
    CHECK( nvw4_should_activate(Nvw4Gate::kAuto,  2372u, 15561u, decode_nvw4_min_t4_frac("0.15")),
           "2372/15561 with min=0.15 must be true");
    CHECK(!nvw4_should_activate(Nvw4Gate::kAuto, 11699u, 15561u, decode_nvw4_min_t4_frac("0.80")),
           "11699/15561 with min=0.80 must be false");

    std::printf("  [PASS] Test 5: Tri-State NV-W4 Auto-Gate: gate/frac parsers + boundary (0.0/0.1524/0.2999/0.3000/0.7518) "
                "+ force-on/off + custom threshold PASS\n");
}

}  // namespace

int main() {
    const std::string tmp_dir = "/tmp/gxnvme_selftest_nvw4_" + std::to_string(::getpid());
    ::mkdir(tmp_dir.c_str(), 0755);

    std::printf("=== NV-W4 Tideway [N2] Streaming Prefill Host Oracle ===\n");
    test_tier3_anchor_vs_tier4_odirect(tmp_dir);
    test_active_expert_filtering_0ulp(tmp_dir);
    test_p2p_mtype_uc_planner_and_hs_coalescing(tmp_dir);
    test_multichunk_zero_page_cache_pollution(tmp_dir);
    test_nvw4_tristate_auto_gate();

    ::rmdir(tmp_dir.c_str());
    if (g_failures == 0) {
        std::printf("ALL 5/5 NV-W4 HOST ORACLE TESTS PASSED (0 failures)\n");
        return 0;
    }
    std::fprintf(stderr, "NV-W4 HOST ORACLE FAILED (%d failures)\n", g_failures);
    return 1;
}
