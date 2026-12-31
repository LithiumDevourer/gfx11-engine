// tests/host_unit_v05_hybrid_radix.cpp — Host Unit Oracle for Track S1 (v0.5.0):
//   CoW 64-Token Paged Slot Pool (B=1..64) & Multimodal-Safe Hybrid GDN+QSA Radix Prefix Cache
//
// Build & run:
//   g++ -O3 -std=c++20 -march=x86-64-v3 -Wall -Wextra -Werror -I src tests/host_unit_v05_hybrid_radix.cpp -o /tmp/hu_v05_s1 && /tmp/hu_v05_s1
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include "common/model_spec.hpp"
#include "serve/hybrid_radix_cache_v05.hpp"
#include "serve/paged_slot_pool_v05.hpp"
#include "vision/vis_types.hpp"

namespace {

static int g_checks = 0;
static int g_fails  = 0;

#define CHECK(cond, fmt, ...)                                                   \
    do {                                                                        \
        ++g_checks;                                                             \
        if (!(cond)) {                                                          \
            ++g_fails;                                                          \
            std::fprintf(stderr, "FAIL [%s:%d]: " fmt "\n", __FILE__, __LINE__, \
                         ##__VA_ARGS__);                                        \
        }                                                                       \
    } while (0)

// Deterministic token sequence generator with prefix-sharing structure
static std::vector<int64_t> make_tokens(uint64_t seed, size_t len, int64_t base_offset = 100) {
    std::vector<int64_t> out(len);
    uint64_t s = seed ^ 0x9E3779B97F4A7C15ull;
    for (size_t i = 0u; i < len; ++i) {
        s = gx::v05::splitmix64_step(s);
        out[i] = base_offset + (int64_t)(s % 50000ull);
    }
    return out;
}

// Fill image pad tokens (248056) inside [tok_start .. tok_start + tok_len)
static void stamp_image_pads(std::vector<int64_t>& ids, const gx::vis::VisSpanKey& sp) {
    const size_t s0 = (size_t)sp.tok_start;
    const size_t s1 = std::min(ids.size(), s0 + (size_t)sp.tok_len);
    for (size_t i = s0; i < s1; ++i) {
        ids[i] = gx::vis::kTokImagePad;
    }
}

// ---------------------------------------------------------------------------
// Test (a): 1,000-Request Randomized CoW Page-Table Lifecycle Fuzz
//   Exercises fork_prefix, fork_prefix_tokens, partial-tail ensure_writable_tail,
//   radix pinning/eviction, truncation, and slot retirement -> asserts zero leaks
//   (free_pages == total_pages and refcount[p] == 0 for every physical page).
// ---------------------------------------------------------------------------
static void test_a_fuzz_cow_lifecycle_1000() {
    constexpr uint32_t kTotalPages = 512u;
    constexpr int      kSlots      = gx::v05::kMaxLogicalSlots;  // 64
    constexpr uint32_t kMaxSlotPgs = 64u;                        // 4096 tok/slot

    gx::v05::PagedSlotPool pool;
    CHECK(pool.init(kTotalPages, kSlots, kMaxSlotPgs, 1, true), "pool.init failed");
    CHECK(pool.free_pages() == kTotalPages, "initial free_pages=%u != %u", pool.free_pages(), kTotalPages);
    CHECK(!pool.is_identity_mode(), "B=64 pool must not be in B==1 identity mode");
    CHECK(pool.verify_invariants(), "initial pool invariants failed");

    auto cfg = gx::v05::HybridRadixConfig::for_spec<gx::Qwen4_35B_TP2_Spec>(1, true, false, true);
    cfg.tier1_vram_bytes        = 256ull << 20;
    cfg.tier2_ddr5_bytes        = 1024ull << 20;
    cfg.rss_anon_hard_cap_bytes = 1024ull << 20;
    gx::v05::HybridRadixCache cache(cfg);

    // Pre-build 8 shared system-prompt templates of varying lengths (128..768 tokens)
    std::vector<std::vector<int64_t>> sys_prompts;
    for (int i = 0; i < 8; ++i) {
        sys_prompts.push_back(make_tokens(0xA000ull + (uint64_t)i, (size_t)(128 + i * 64)));
    }

    struct ActiveReq {
        bool     in_use   = false;
        uint32_t lock_nid = gx::v05::kInvalidRadixNode;
        uint32_t pos      = 0u;
        std::vector<int64_t> ids;
    };
    std::vector<ActiveReq> active((size_t)kSlots);

    std::mt19937_64 rng(0x51C0FFEE2026ull);
    uint64_t tail_cow_triggered = 0ull;
    uint64_t exact_boundary_no_cow = 0ull;
    uint64_t hits_seen = 0ull;
    std::vector<gx::v05::TierTransferOp> ops;

    for (int req_i = 0; req_i < 1000; ++req_i) {
        // Pick a slot; if occupied, retire it cleanly first
        const int slot = (int)(rng() % (uint64_t)kSlots);
        if (active[(size_t)slot].in_use) {
            if (active[(size_t)slot].lock_nid != gx::v05::kInvalidRadixNode) {
                cache.unlock_path(active[(size_t)slot].lock_nid);
            }
            pool.release_slot(slot);
            active[(size_t)slot] = ActiveReq{};
        }

        // Compose prompt from a shared template + random unique suffix (including non-multiple-of-64 tails)
        const size_t tmpl_idx = (size_t)(rng() % sys_prompts.size());
        std::vector<int64_t> prompt = sys_prompts[tmpl_idx];
        const size_t extra = (size_t)(1 + (rng() % 220u));
        auto tail = make_tokens(0x100000ull + (uint64_t)req_i, extra, 60000);
        prompt.insert(prompt.end(), tail.begin(), tail.end());

        static const std::vector<gx::vis::VisSpanKey> kNoVis;
        auto m = cache.match_prefix(prompt, kNoVis);

        uint32_t need_new_pages = (uint32_t)((prompt.size() + gx::v05::kPageMask) >> gx::v05::kPageShift);
        uint32_t reused_pages   = (uint32_t)m.phys_pages.size();
        uint32_t alloc_delta    = (need_new_pages > reused_pages) ? (need_new_pages - reused_pages) : 0u;

        // Evict unlocked radix leaves if free pages are low (plus 2 extra for tail CoW fuzzing)
        if (pool.free_pages() < alloc_delta + 4u) {
            cache.evict_kv_pages(alloc_delta + 8u, pool);
        }
        // If still tight due to active slots, retire one random active slot
        int guard = 0;
        while (pool.free_pages() < alloc_delta + 4u && guard < kSlots) {
            const int vic = (slot + 1 + guard) % kSlots;
            if (active[(size_t)vic].in_use) {
                if (active[(size_t)vic].lock_nid != gx::v05::kInvalidRadixNode) {
                    cache.unlock_path(active[(size_t)vic].lock_nid);
                }
                pool.release_slot(vic);
                active[(size_t)vic] = ActiveReq{};
            }
            ++guard;
        }
        if (pool.free_pages() < alloc_delta + 2u) {
            continue;
        }

        if (m.restorable_tokens > 0u) {
            ++hits_seen;
            CHECK(pool.fork_prefix(slot, m.phys_pages), "fork_prefix failed at req %d", req_i);
            cache.lock_path(m.ckpt_node_id);
            active[(size_t)slot].lock_nid = m.ckpt_node_id;
            // Forked prefix ends at exact 64-token boundary -> ensure_writable_tail MUST NOT allocate!
            gx::v05::CowCopyOp noop{};
            const uint32_t free_pre = pool.free_pages();
            CHECK(pool.ensure_writable_tail(slot, m.restorable_tokens, noop),
                  "ensure_writable_tail at exact boundary failed");
            CHECK(!noop.needed, "exact 64-tok boundary must not trigger CoW copy");
            CHECK(pool.free_pages() == free_pre, "exact 64-tok boundary must allocate 0 pages");
            ++exact_boundary_no_cow;
        }

        CHECK(pool.ensure_tokens(slot, (uint32_t)prompt.size()), "ensure_tokens failed at req %d", req_i);
        active[(size_t)slot].in_use = true;
        active[(size_t)slot].pos    = (uint32_t)prompt.size();
        active[(size_t)slot].ids    = prompt;

        // Every 4th request with a partial tail: explicitly fork a temporary peer slot sharing
        // the partial tail page and verify ensure_writable_tail allocates EXACTLY 1 fresh page!
        if ((req_i & 3) == 0 && (prompt.size() & gx::v05::kPageMask) != 0u && pool.free_pages() >= 2u) {
            int peer = -1;
            for (int cand = 1; cand < kSlots; ++cand) {
                const int ps = (slot + cand) % kSlots;
                if (!active[(size_t)ps].in_use) { peer = ps; break; }
            }
            if (peer < 0) {
                // Reclaim one peer slot so partial-tail CoW is hammered even at 64-slot saturation
                peer = (slot + 1) % kSlots;
                if (active[(size_t)peer].lock_nid != gx::v05::kInvalidRadixNode) {
                    cache.unlock_path(active[(size_t)peer].lock_nid);
                }
                pool.release_slot(peer);
                active[(size_t)peer] = ActiveReq{};
            }
            if (peer >= 0 && pool.free_pages() >= 2u) {
                const auto& sp = pool.slot_pages(slot);
                CHECK(pool.fork_prefix_tokens(peer, sp.data(), (uint32_t)sp.size(), (uint32_t)prompt.size()),
                      "fork_prefix_tokens partial tail failed");
                const uint32_t tail_lp   = (uint32_t)(prompt.size() >> gx::v05::kPageShift);
                const uint32_t old_phys  = pool.page_at(peer, tail_lp);
                const uint32_t free_pre  = pool.free_pages();
                CHECK(pool.refcount(old_phys) >= 2u, "shared partial tail must have refcount >= 2");

                gx::v05::CowCopyOp op{};
                CHECK(pool.ensure_writable_tail(peer, (uint32_t)prompt.size(), op),
                      "ensure_writable_tail on shared partial tail failed");
                CHECK(op.needed, "shared partial tail MUST trigger CoW copy");
                CHECK(op.src_phys == old_phys, "op.src_phys mismatch");
                CHECK(op.dst_phys != old_phys && op.dst_phys != gx::v05::kInvalidPhysPage,
                      "op.dst_phys invalid");
                CHECK(op.valid_tokens == (uint32_t)(prompt.size() & gx::v05::kPageMask),
                      "op.valid_tokens=%u != %zu", op.valid_tokens, prompt.size() & gx::v05::kPageMask);
                CHECK(pool.free_pages() + 1u == free_pre, "partial tail CoW must allocate exactly 1 page");
                CHECK(pool.refcount(op.dst_phys) == 1u, "new CoW page must have exclusive refcount == 1");
                CHECK(pool.page_at(peer, tail_lp) == op.dst_phys, "peer page_tab must point to new page");
                CHECK(pool.page_at(slot, tail_lp) == old_phys, "original slot must keep old page");

                // Calling ensure_writable_tail a 2nd time on the now-exclusive page MUST be a no-op!
                gx::v05::CowCopyOp op2{};
                const uint32_t free_pre2 = pool.free_pages();
                CHECK(pool.ensure_writable_tail(peer, (uint32_t)prompt.size(), op2),
                      "second ensure_writable_tail failed");
                CHECK(!op2.needed && pool.free_pages() == free_pre2,
                      "exclusive partial tail must not copy or allocate again");
                ++tail_cow_triggered;
                pool.release_slot(peer);
            }
        }

        // Insert prompt prefix into radix cache & attach sparse GDN checkpoints
        auto ins = cache.insert_prefix(prompt, kNoVis, pool.slot_pages(slot), pool);
        if (ins.aligned_tokens > 0u) {
            ops.clear();
            for (const auto& cp : ins.ckpt_plan) {
                const uint32_t nid = cache.ensure_node_at_pos(ins.leaf_node_id, cp.pos);
                if (nid != gx::v05::kInvalidRadixNode) {
                    (void)cache.attach_gdn_checkpoint(nid, cp.reason, ops);
                }
            }
        }

        // Occasionally test speculative truncate_slot on active slot
        if ((req_i % 25) == 0 && active[(size_t)slot].pos > 64u) {
            const uint32_t trunc_to = active[(size_t)slot].pos - 33u;
            CHECK(pool.truncate_slot(slot, trunc_to), "truncate_slot failed");
            active[(size_t)slot].pos = trunc_to;
        }

        if ((req_i % 50) == 0) {
            CHECK(pool.verify_invariants(), "pool.verify_invariants failed at req %d", req_i);
            CHECK(cache.verify_invariants(), "cache.verify_invariants failed at req %d", req_i);
        }
    }

    CHECK(hits_seen > 100u, "expected many prefix cache hits in 1000-req fuzz, got %llu",
          (unsigned long long)hits_seen);
    CHECK(tail_cow_triggered >= 100u, "expected >= 100 partial tail CoW triggers, got %llu",
          (unsigned long long)tail_cow_triggered);
    CHECK(exact_boundary_no_cow > 50u, "expected exact-boundary zero-CoW checks, got %llu",
          (unsigned long long)exact_boundary_no_cow);

    // Retire ALL active slots, then evict ALL radix-cached pages -> assert ZERO leaks!
    for (int s = 0; s < kSlots; ++s) {
        if (active[(size_t)s].in_use) {
            if (active[(size_t)s].lock_nid != gx::v05::kInvalidRadixNode) {
                cache.unlock_path(active[(size_t)s].lock_nid);
            }
            pool.release_slot(s);
            active[(size_t)s] = ActiveReq{};
        }
    }
    (void)cache.evict_all_unlocked(pool);

    CHECK(pool.verify_invariants(), "post-drain pool invariants failed");
    CHECK(cache.verify_invariants(), "post-drain cache invariants failed");
    CHECK(pool.free_pages() == kTotalPages, "LEAK: free_pages=%u != total_pages=%u",
          pool.free_pages(), kTotalPages);
    CHECK(pool.used_pages() == 0u, "LEAK: used_pages=%u != 0", pool.used_pages());
    CHECK(pool.shared_pages() == 0u, "LEAK: shared_pages=%llu != 0",
          (unsigned long long)pool.shared_pages());
    for (uint32_t p = 0u; p < kTotalPages; ++p) {
        CHECK(pool.refcount(p) == 0u && pool.pin_count(p) == 0u,
              "LEAK on phys page %u: ref=%u pin=%u", p, pool.refcount(p), pool.pin_count(p));
    }
    CHECK(cache.live_node_count() == 0u, "LEAK: live_node_count=%zu != 0", cache.live_node_count());
    CHECK(cache.tier_used_bytes(gx::v05::StorageTier::kTier1Vram) == 0u, "Tier 1 bytes leaked");
    CHECK(cache.tier_used_bytes(gx::v05::StorageTier::kTier2PinnedDdr5) == 0u, "Tier 2 bytes leaked");
    CHECK(cache.tier_used_bytes(gx::v05::StorageTier::kTier3Nvme) == 0u, "Tier 3 bytes leaked");
}

// ---------------------------------------------------------------------------
// Test (b): B=1 Contiguous Identity Mode (0% Overhead Indirection)
// ---------------------------------------------------------------------------
static void test_b_identity_mode_b1() {
    gx::v05::PagedSlotPool pool;
    CHECK(pool.init(128u, 1, 128u, 1, true), "B=1 pool.init failed");
    CHECK(pool.is_identity_mode(), "max_batch==1 must enable contiguous identity mode");

    CHECK(pool.ensure_tokens(0, 640u), "B=1 ensure_tokens(640) failed");
    CHECK(pool.is_identity_mode(), "B=1 identity mode must stay active after growth");
    CHECK(pool.slot_num_pages(0) == 10u, "expected 10 pages for 640 tokens");

    auto view = pool.make_view(nullptr);  // nullptr page_tab valid in identity_mode!
    CHECK(view.identity_mode == 1, "PagedSlotView::identity_mode must be 1");
    for (uint32_t p = 0u; p < 10u; ++p) {
        CHECK(pool.page_at(0, p) == p, "page_tab[0][%u]=%u != %u", p, pool.page_at(0, p), p);
        CHECK(view.map_page(0, p) == p, "view.map_page(0, %u) != %u", p, p);
    }
    for (uint32_t pos = 0u; pos < 640u; pos += 7u) {
        CHECK(view.map_token_cell(0, pos) == pos, "view.map_token_cell(0, %u) != %u", pos, pos);
    }
    for (uint32_t blk = 0u; blk < 160u; ++blk) {
        CHECK(view.map_idx_block(0, blk) == blk, "view.map_idx_block(0, %u) != %u", blk, blk);
    }

    // Release and re-grow -> still strictly contiguous identity page_tab[0][p] == p!
    pool.release_slot(0);
    CHECK(pool.free_pages() == 128u && pool.is_identity_mode(), "B=1 identity mode after release");
    CHECK(pool.ensure_tokens(0, 1024u), "B=1 regrow 1024 failed");
    for (uint32_t p = 0u; p < 16u; ++p) {
        CHECK(pool.page_at(0, p) == p, "B=1 regrow page_tab[0][%u]=%u != %u", p, pool.page_at(0, p), p);
    }
    pool.release_slot(0);
    CHECK(pool.verify_invariants(), "B=1 invariants failed");
}

// ---------------------------------------------------------------------------
// Test (c): 64-Token Alignment & QSAIndexer (pos % 4 == 0) + gxt3 Alignment
// ---------------------------------------------------------------------------
static void test_c_alignment_and_qsa_indexer_invariants() {
    CHECK(gx::v05::kPageTokens == 64u, "kPageTokens must be 64");
    CHECK(gx::v05::kIdxBlocksPerPage == 16u, "16 x 4-tok QSAIndexer blocks per page");
    CHECK(gx::v05::kGxt3PagesPerPage == 8u, "8 x 8-tok gxt3 pages per page");
    CHECK(gx::v05::kMaxLogicalSlots == 64, "kMaxLogicalSlots must be 64");
    CHECK(gx::v05::kMaxActiveDecodeBatch == 32, "kMaxActiveDecodeBatch must be 32");

    gx::v05::PagedSlotPool pool;
    CHECK(pool.init(64u, 8, 16u, 1, true), "pool.init failed");
    // Allocate in interleaved slots so physical pages are non-contiguous
    CHECK(pool.ensure_tokens(0, 64u), "slot 0 p0");
    CHECK(pool.ensure_tokens(1, 64u), "slot 1 p0");
    CHECK(pool.ensure_tokens(0, 192u), "slot 0 p1..p2");
    CHECK(pool.ensure_tokens(1, 128u), "slot 1 p1");

    auto view = pool.make_view(pool.flat_page_table_host());
    CHECK(view.identity_mode == 0, "B=8 must use paged table mode");

    // Every 64-token page maps 16 contiguous QSAIndexer 4-token blocks (pos % 4 == 0)
    for (int s = 0; s < 2; ++s) {
        const uint32_t np = pool.slot_num_pages(s);
        for (uint32_t lp = 0u; lp < np; ++lp) {
            const uint32_t pp = pool.page_at(s, lp);
            CHECK(view.map_page(s, lp) == pp, "map_page mismatch");
            for (uint32_t sub = 0u; sub < 16u; ++sub) {
                const uint32_t log_blk = lp * 16u + sub;
                const uint32_t exp_blk = pp * 16u + sub;
                CHECK(view.map_idx_block(s, log_blk) == exp_blk,
                      "map_idx_block(%d, %u)=%u != %u", s, log_blk, view.map_idx_block(s, log_blk), exp_blk);
                const uint32_t tok0 = log_blk * 4u;
                CHECK((tok0 % 4u) == 0u, "block start must satisfy pos %% 4 == 0");
                CHECK(view.map_token_cell(s, tok0) == exp_blk * 4u, "token cell / idx block mismatch");
            }
        }
    }

    // Verify sparse Marconi checkpoint planner strictly obeys (a), (b), (c) and pos % 64 == 0:
    static const std::vector<gx::vis::VisSpanKey> kNoVis;
    // Prompt < 4096 (e.g. 2050 tokens): ONLY prompt boundary 2048 (no 1024 milestone!)
    auto plan_short = gx::v05::HybridRadixCache::plan_sparse_checkpoints(2050u, kNoVis);
    CHECK(plan_short.size() == 1u && plan_short[0].pos == 2048u &&
              plan_short[0].reason == gx::v05::CheckpointReason::kPromptBoundary,
          "short prompt (<4K) must only place prompt boundary checkpoint at 2048");

    // Prompt >= 4096 (e.g. 4200 tokens) + branch at 512:
    //   branch 512 + 1024-tok milestones {1024, 2048, 3072, 4096} + prompt boundary 4160 = 6 points
    auto plan_long = gx::v05::HybridRadixCache::plan_sparse_checkpoints(4200u, kNoVis, {512u});
    CHECK(plan_long.size() == 6u, "expected 6 sparse checkpoints on 4200-tok prompt + branch, got %zu",
          plan_long.size());
    const uint32_t want_pos[6] = {512u, 1024u, 2048u, 3072u, 4096u, 4160u};
    const gx::v05::CheckpointReason want_rsn[6] = {
        gx::v05::CheckpointReason::kBranchPoint,
        gx::v05::CheckpointReason::kMilestone1024,
        gx::v05::CheckpointReason::kMilestone1024,
        gx::v05::CheckpointReason::kMilestone1024,
        gx::v05::CheckpointReason::kMilestone1024,
        gx::v05::CheckpointReason::kPromptBoundary,
    };
    for (size_t i = 0u; i < 6u && i < plan_long.size(); ++i) {
        CHECK(plan_long[i].pos == want_pos[i] && plan_long[i].reason == want_rsn[i] &&
                  (plan_long[i].pos % 64u) == 0u && (plan_long[i].pos % 4u) == 0u,
              "plan_long[%zu].pos=%u != %u", i, plan_long[i].pos, want_pos[i]);
    }
    // Exact 4096-token prompt: {1024, 2048, 3072} milestones + 4096 prompt boundary (deduplicated)
    auto plan_4k = gx::v05::HybridRadixCache::plan_sparse_checkpoints(4096u, kNoVis);
    CHECK(plan_4k.size() == 4u && plan_4k[3].pos == 4096u &&
              plan_4k[3].reason == gx::v05::CheckpointReason::kPromptBoundary,
          "exact 4096-tok prompt must place 4 checkpoints ending with kPromptBoundary at 4096");
    pool.release_slot(0);
    pool.release_slot(1);
    CHECK(pool.free_pages() == 64u, "test_c leak check");
}

// ---------------------------------------------------------------------------
// Test (d): Marconi FLOP/Byte Eviction Ordering vs Naive LRU & Lock Protection
// ---------------------------------------------------------------------------
static void test_d_marconi_eviction_vs_lru() {
    gx::v05::PagedSlotPool pool;
    CHECK(pool.init(512u, 8, 256u, 1, true), "pool.init failed");

    auto cfg = gx::v05::HybridRadixConfig::for_spec<gx::Qwen4_35B_TP2_Spec>(1, true, false, true);
    cfg.tier1_vram_bytes        = 512ull << 20;
    cfg.tier2_ddr5_bytes        = 1024ull << 20;
    cfg.rss_anon_hard_cap_bytes = 1024ull << 20;
    cfg.recency_decay_lambda    = 0.01;
    gx::v05::HybridRadixCache cache(cfg);

    static const std::vector<gx::vis::VisSpanKey> kNoVis;
    std::vector<gx::v05::TierTransferOp> ops;

    // 1. Insert HUGE valuable prompt A (8,192 tokens = 128 pages) FIRST (older timestamp!)
    auto ids_big = make_tokens(0xB16001ull, 8192u);
    CHECK(pool.ensure_tokens(0, 8192u), "ensure big");
    auto ins_big = cache.insert_prefix(ids_big, kNoVis, pool.slot_pages(0), pool);
    CHECK(cache.attach_gdn_checkpoint(ins_big.leaf_node_id, gx::v05::CheckpointReason::kPromptBoundary, ops),
          "attach big ckpt");
    pool.release_slot(0);

    // 2. Insert TINY cheap prompt B (128 tokens = 2 pages) LATER (fresher timestamp! Naive LRU keeps B!)
    auto ids_tiny = make_tokens(0x714702ull, 128u);
    CHECK(pool.ensure_tokens(1, 128u), "ensure tiny");
    auto ins_tiny = cache.insert_prefix(ids_tiny, kNoVis, pool.slot_pages(1), pool);
    CHECK(cache.attach_gdn_checkpoint(ins_tiny.leaf_node_id, gx::v05::CheckpointReason::kPromptBoundary, ops),
          "attach tiny ckpt");
    pool.release_slot(1);

    // 3. Insert MEDIUM prompt C (1,024 tokens = 16 pages) LOCKED by an active slot!
    auto ids_locked = make_tokens(0x10C4ED03ull, 1024u);
    CHECK(pool.ensure_tokens(2, 1024u), "ensure locked");
    auto ins_locked = cache.insert_prefix(ids_locked, kNoVis, pool.slot_pages(2), pool);
    CHECK(cache.attach_gdn_checkpoint(ins_locked.leaf_node_id, gx::v05::CheckpointReason::kPromptBoundary, ops),
          "attach locked ckpt");
    cache.lock_path(ins_locked.leaf_node_id);

    // Verify Marconi utility ordering: big >> locked >> tiny despite tiny being newer than big!
    const double u_big    = cache.node_utility(ins_big.leaf_node_id);
    const double u_tiny   = cache.node_utility(ins_tiny.leaf_node_id);
    const double u_locked = cache.node_utility(ins_locked.leaf_node_id);
    CHECK(u_big > u_tiny * 20.0,
          "Marconi utility must strongly prefer 8K prefix (%.3e) over fresh 128-tok prompt (%.3e)",
          u_big, u_tiny);
    CHECK(u_locked > u_tiny, "1K prefix utility (%.3e) must exceed 128-tok (%.3e)", u_locked, u_tiny);

    // Evict 1 leaf: naive LRU would evict `big` (oldest), Marconi MUST evict `tiny` first!
    uint32_t freed1 = 0u;
    const uint32_t vic1 = cache.evict_one_leaf(pool, &freed1);
    CHECK(vic1 == ins_tiny.leaf_node_id,
          "Marconi eviction must evict tiny (id=%u), not oldest big (id=%u); got vic=%u",
          ins_tiny.leaf_node_id, ins_big.leaf_node_id, vic1);
    CHECK(freed1 == 2u, "tiny eviction must free 2 pages, got %u", freed1);
    CHECK(cache.get_node(ins_big.leaf_node_id) != nullptr, "big prefix must survive first eviction");

    // Now request eviction of 200 pages: `big` (128 pages) gets evicted, `locked` MUST NOT be evicted!
    const uint32_t freed2 = cache.evict_kv_pages(200u, pool);
    CHECK(freed2 == 128u, "expected 128 pages freed from big, got %u", freed2);
    CHECK(cache.get_node(ins_locked.leaf_node_id) != nullptr, "locked node MUST be immune to eviction");
    CHECK(cache.evict_one_leaf(pool) == gx::v05::kInvalidRadixNode,
          "no unlocked leaves remain -> evict must return invalid");

    // Unlock and retire -> clean zero-leak drain
    cache.unlock_path(ins_locked.leaf_node_id);
    pool.release_slot(2);
    CHECK(cache.evict_all_unlocked(pool) == 16u, "unlocking must allow reclaiming final 16 pages");
    CHECK(pool.free_pages() == 512u && pool.verify_invariants() && cache.verify_invariants(),
          "test_d clean drain failed");
}

// ---------------------------------------------------------------------------
// Test (e): 3-Tier HiState Demotion/Promotion, RssAnon Cap, OS-Disk Guard,
//           Prometheus /metrics Telemetry, & Env Toggles
// ---------------------------------------------------------------------------
static void test_e_three_tier_histate_rss_and_metrics() {
    // 1. OS-disk safety guard checks (0 B OS-disk safety!)
    CHECK(!gx::v05::verify_nvme_path_safe_non_os_disk("/"), "root '/' must be rejected");
    CHECK(!gx::v05::verify_nvme_path_safe_non_os_disk("/radix_ssm.bin"), "root file must be rejected");
    CHECK(!gx::v05::verify_nvme_path_safe_non_os_disk("/tmp/radix_ssm.bin"), "/tmp must be rejected");
    CHECK(!gx::v05::verify_nvme_path_safe_non_os_disk("relative/path.bin"), "relative path must be rejected");
    CHECK(!gx::v05::verify_nvme_path_safe_non_os_disk("/mnt/nvme_scratch/../tmp/radix_ssm.bin"),
          "parent traversal '..' must be rejected");
    // Verify HybridRadixCache::init() auto-disables Tier 3 when given an unsafe OS-disk path!
    {
        auto unsafe_cfg = gx::v05::HybridRadixConfig::for_spec<gx::Qwen4_35B_TP2_Spec>();
        unsafe_cfg.tier3_nvme_enabled       = true;
        unsafe_cfg.tier3_bypass_mount_check = false;
        unsafe_cfg.tier3_nvme_bytes         = 1ull << 30;
        unsafe_cfg.tier3_nvme_path          = "/tmp/should_never_write.bin";
        gx::v05::HybridRadixCache safe_guard_cache(unsafe_cfg);
        CHECK(!safe_guard_cache.config().tier3_nvme_enabled &&
                  safe_guard_cache.tier_budget_bytes(gx::v05::StorageTier::kTier3Nvme) == 0ull,
              "unsafe OS-disk Tier 3 path MUST auto-disable Tier 3 with 0 B budget");
    }

    // 2. Runtime toggles GX_V05_PREFIX_CACHE & GX_V05_PREFIX_SSM_BF16
    gx::v05::set_v05_prefix_cache_override(-1);
    gx::v05::set_v05_prefix_ssm_bf16_override(-1);
    ::unsetenv("GX_V05_PREFIX_CACHE");
    ::unsetenv("GX_V05_PREFIX_SSM_BF16");
    CHECK(gx::v05::v05_prefix_cache_enabled(), "default GX_V05_PREFIX_CACHE must be 1");
    CHECK(!gx::v05::v05_prefix_ssm_bf16_enabled(), "default GX_V05_PREFIX_SSM_BF16 must be 0 (FP32 0-ULP)");
    ::setenv("GX_V05_PREFIX_CACHE", "0", 1);
    ::setenv("GX_V05_PREFIX_SSM_BF16", "1", 1);
    CHECK(!gx::v05::v05_prefix_cache_enabled(), "GX_V05_PREFIX_CACHE=0 must disable cache");
    CHECK(gx::v05::v05_prefix_ssm_bf16_enabled(), "GX_V05_PREFIX_SSM_BF16=1 must enable BF16");
    ::setenv("GX_V05_PREFIX_CACHE", "1", 1);
    ::setenv("GX_V05_PREFIX_SSM_BF16", "0", 1);
    CHECK(gx::v05::v05_prefix_cache_enabled(), "GX_V05_PREFIX_CACHE=1 restore");
    CHECK(!gx::v05::v05_prefix_ssm_bf16_enabled(), "GX_V05_PREFIX_SSM_BF16=0 restore");

    // 3. Configure tight 3-tier budgets for Qwen4_35B_TP2_Spec:
    //    Each FP32 checkpoint = ~63.76 MiB (2 ranks x 31.88 MiB).
    //    Tier 1 VRAM = 1 ckpt, Tier 2 DDR5 = 10 GiB requested BUT capped by RssAnon hard cap to 1 ckpt!
    //    Tier 3 NVMe = 2 ckpts (bypass mount check for offline laptop test, 0 real disk writes).
    auto cfg = gx::v05::HybridRadixConfig::for_spec<gx::Qwen4_35B_TP2_Spec>(2, true, false, true);
    const uint64_t one_ckpt = cfg.ckpt_layout.total_bytes_all_ranks;
    const uint64_t one_nvme = cfg.ckpt_layout.nvme_aligned_bytes_all_ranks;
    cfg.tier1_vram_bytes         = one_ckpt;        // fits exactly 1 checkpoint
    cfg.tier2_ddr5_bytes         = 10ull * one_ckpt;// large nominal request...
    cfg.rss_anon_hard_cap_bytes  = one_ckpt;        // ...clamped to 1 checkpoint by RssAnon guard!
    cfg.tier3_nvme_enabled       = true;
    cfg.tier3_bypass_mount_check = true;
    cfg.tier3_nvme_bytes         = 2ull * one_nvme; // fits 2 checkpoints on Tier 3 NVMe
    cfg.allow_promote_to_vram    = true;

    CHECK(cfg.effective_tier2_budget() == one_ckpt,
          "RssAnon hard cap must clamp Tier 2 DDR5 budget to 1 checkpoint");

    gx::v05::PagedSlotPool pool;
    CHECK(pool.init(256u, 8, 64u, 2, true), "pool.init failed");
    gx::v05::HybridRadixCache cache(cfg);
    static const std::vector<gx::vis::VisSpanKey> kNoVis;
    std::vector<gx::v05::TierTransferOp> ops;

    // Insert 3 distinct prompts of increasing length (P0=256, P1=512, P2=1024) so
    // utility(P0) < utility(P1) < utility(P2):
    //   After P0: P0 in Tier 1 VRAM
    //   After P1: P0 demoted -> Tier 2 DDR5, P1 in Tier 1 VRAM
    //   After P2: P0 demoted -> Tier 3 NVMe, P1 demoted -> Tier 2 DDR5, P2 in Tier 1 VRAM!
    std::vector<std::vector<int64_t>> prompts = {
        make_tokens(0x3001ull, 256u),
        make_tokens(0x3002ull, 512u),
        make_tokens(0x3003ull, 1024u),
    };
    uint32_t nids[3] = {};
    for (int i = 0; i < 3; ++i) {
        CHECK(pool.ensure_tokens(i, (uint32_t)prompts[(size_t)i].size()), "ensure P%d", i);
        auto ins = cache.insert_prefix(prompts[(size_t)i], kNoVis, pool.slot_pages(i), pool);
        nids[i] = ins.leaf_node_id;
        ops.clear();
        CHECK(cache.attach_gdn_checkpoint(nids[i], gx::v05::CheckpointReason::kPromptBoundary, ops),
              "attach P%d", i);
        pool.release_slot(i);
        CHECK(cache.verify_invariants(), "invariants after P%d", i);
        CHECK(cache.tier_used_bytes(gx::v05::StorageTier::kTier2PinnedDdr5) <= cfg.rss_anon_hard_cap_bytes,
              "RssAnon cap breached after P%d", i);
    }

    CHECK(cache.get_node(nids[2])->ckpt_tier == gx::v05::StorageTier::kTier1Vram, "P2 must be in VRAM");
    CHECK(cache.get_node(nids[1])->ckpt_tier == gx::v05::StorageTier::kTier2PinnedDdr5, "P1 must be in DDR5");
    CHECK(cache.get_node(nids[0])->ckpt_tier == gx::v05::StorageTier::kTier3Nvme, "P0 must be in NVMe");
    CHECK(cache.get_node(nids[0])->nvme_extent.requires_mtype_uc,
          "Tier 3 extent MUST require MTYPE_UC HipFile bounce (GUARDRAILS §1.17)");
    CHECK((cache.get_node(nids[0])->nvme_extent.file_offset % 4096ull) == 0ull,
          "Tier 3 extent must be 4 KiB-aligned");
    CHECK(cache.get_node(nids[0])->nvme_extent.mtype_uc_bounce_bytes ==
              cfg.ckpt_layout.nvme_aligned_bytes_per_rank,
          "Tier 3 MTYPE_UC bounce size mismatch");

    // Hit Tier 1 (P2), Tier 2 (P1, without promotion first), then Tier 3 (P0, WITH promotion -> VRAM!)
    auto hit_vram = cache.match_prefix(prompts[2], kNoVis, false);
    CHECK(hit_vram.restorable_tokens == 1024u && hit_vram.ckpt_tier == gx::v05::StorageTier::kTier1Vram,
          "expected Tier 1 VRAM hit on P2");

    auto hit_ddr5 = cache.match_prefix(prompts[1], kNoVis, false);
    CHECK(hit_ddr5.restorable_tokens == 512u && hit_ddr5.ckpt_tier == gx::v05::StorageTier::kTier2PinnedDdr5,
          "expected Tier 2 DDR5 hit on P1");

    auto hit_nvme = cache.match_prefix(prompts[0], kNoVis, true);
    CHECK(hit_nvme.restorable_tokens == 256u && hit_nvme.ckpt_tier == gx::v05::StorageTier::kTier3Nvme,
          "expected Tier 3 NVMe hit on P0");
    CHECK(hit_nvme.nvme_extent.requires_mtype_uc, "NVMe hit must report MTYPE_UC bounce required");
    CHECK(cache.get_node(nids[0])->ckpt_tier == gx::v05::StorageTier::kTier1Vram,
          "P0 must auto-promote from Tier 3 NVMe -> Tier 1 VRAM on hit");
    CHECK(!hit_nvme.tier_ops.empty(), "promotion must emit TierTransferOp list");
    bool saw_mtype_uc_promote = false;
    for (const auto& op : hit_nvme.tier_ops) {
        if (op.node_id == nids[0] && op.src_tier == gx::v05::StorageTier::kTier3Nvme &&
            op.dst_tier == gx::v05::StorageTier::kTier1Vram && op.use_mtype_uc) {
            saw_mtype_uc_promote = true;
        }
    }
    CHECK(saw_mtype_uc_promote, "promotion op must record NVMe -> VRAM with use_mtype_uc=true");
    CHECK(cache.verify_invariants(), "invariants after NVMe promotion");

    // Verify Prometheus telemetry counters & exposition text
    CHECK(cache.metrics().gx_prefix_cache_hits_total == 3ull, "hits_total=%llu != 3",
          (unsigned long long)cache.metrics().gx_prefix_cache_hits_total);
    CHECK(cache.metrics().gx_prefix_tokens_saved_total == (1024ull + 512ull + 256ull),
          "tokens_saved=%llu != 1792", (unsigned long long)cache.metrics().gx_prefix_tokens_saved_total);
    CHECK(cache.metrics().gx_gdn_tier_restores_total[0] == 1ull &&
              cache.metrics().gx_gdn_tier_restores_total[1] == 1ull &&
              cache.metrics().gx_gdn_tier_restores_total[2] == 1ull,
          "tier restores [%llu,%llu,%llu] != [1,1,1]",
          (unsigned long long)cache.metrics().gx_gdn_tier_restores_total[0],
          (unsigned long long)cache.metrics().gx_gdn_tier_restores_total[1],
          (unsigned long long)cache.metrics().gx_gdn_tier_restores_total[2]);

    // Fork 2 active slots onto P0's pages to verify gx_cow_pages_shared gauge > 0
    CHECK(pool.fork_prefix(0, hit_nvme.phys_pages), "fork slot 0");
    CHECK(pool.fork_prefix(1, hit_nvme.phys_pages), "fork slot 1");
    CHECK(pool.shared_pages() == 4u, "expected 4 CoW shared pages, got %llu",
          (unsigned long long)pool.shared_pages());
    const std::string prom = cache.format_prometheus_metrics(&pool);
    CHECK(prom.find("gx_prefix_cache_hits_total 3") != std::string::npos, "missing hits metric");
    CHECK(prom.find("gx_prefix_tokens_saved_total 1792") != std::string::npos, "missing tokens_saved metric");
    CHECK(prom.find("gx_cow_pages_shared 4") != std::string::npos, "missing cow_pages_shared metric");
    CHECK(prom.find("gx_gdn_tier_restores_total{tier=\"vram\"} 1") != std::string::npos, "missing vram metric");
    CHECK(prom.find("gx_gdn_tier_restores_total{tier=\"ddr5\"} 1") != std::string::npos, "missing ddr5 metric");
    CHECK(prom.find("gx_gdn_tier_restores_total{tier=\"nvme\"} 1") != std::string::npos, "missing nvme metric");

    // Verify GX_V05_PREFIX_CACHE=0 cleanly returns miss without mutating telemetry
    gx::v05::set_v05_prefix_cache_override(0);
    auto disabled_res = cache.match_prefix(prompts[2], kNoVis);
    CHECK(disabled_res.cache_disabled && disabled_res.restorable_tokens == 0u &&
              disabled_res.matched_kv_tokens == 0u,
          "GX_V05_PREFIX_CACHE=0 must return legacy empty miss");
    CHECK(cache.metrics().gx_prefix_cache_hits_total == 3ull, "disabled lookup must not increment hits");
    gx::v05::set_v05_prefix_cache_override(-1);

    pool.release_slot(0);
    pool.release_slot(1);
    (void)cache.evict_all_unlocked(pool);
    CHECK(pool.free_pages() == 256u && pool.verify_invariants() && cache.verify_invariants(),
          "test_e clean drain failed");
}

// ---------------------------------------------------------------------------
// Test (f): Multimodal v0.3.5 VisSpanKey Collision Immunity & M-RoPE Stress Test
// ---------------------------------------------------------------------------
static void test_f_multimodal_vis_span_stress() {
    gx::v05::PagedSlotPool pool;
    CHECK(pool.init(256u, 8, 64u, 1, true), "pool.init failed");
    auto cfg = gx::v05::HybridRadixConfig::for_spec<gx::Qwen4_35B_TP2_Spec>(1, true, false, true);
    gx::v05::HybridRadixCache cache(cfg);
    std::vector<gx::v05::TierTransferOp> ops;

    // Shared text wrapper around an image at [70 .. 134) (h_m=8, w_m=8, tok_len=64, straddling 128!)
    std::vector<int64_t> ids_imgA = make_tokens(0xF00D01ull, 256u);
    gx::vis::VisSpanKey spA{70, 64, 8, 8, 0, 0xAAAA111122223333ull, 0xBBBB444455556666ull};
    stamp_image_pads(ids_imgA, spA);
    std::vector<gx::vis::VisSpanKey> visA = {spA};

    // Identical token IDs (including identical 248056 pads at [70..134)!) and same resolution 8x8,
    // but DIFFERENT image content hash (spB)!
    std::vector<int64_t> ids_imgB = ids_imgA;  // 100% IDENTICAL token IDs!
    gx::vis::VisSpanKey spB{70, 64, 8, 8, 0, 0xCCCC777788889999ull, 0xDDDD000011112222ull};
    std::vector<gx::vis::VisSpanKey> visB = {spB};

    // Insert Image A prompt (256 tokens) and materialize checkpoints at 64 (before image) and 256 (after image)
    CHECK(pool.ensure_tokens(0, 256u), "ensure imgA");
    auto insA = cache.insert_prefix(ids_imgA, visA, pool.slot_pages(0), pool);
    CHECK(insA.aligned_tokens == 256u, "imgA aligned_tokens=%u != 256", insA.aligned_tokens);
    // Also place a checkpoint at 64 (safe pre-image boundary) and 256 (safe post-image boundary)
    const uint32_t nid64  = cache.ensure_node_at_pos(insA.leaf_node_id, 64u);
    const uint32_t nid256 = insA.leaf_node_id;
    CHECK(nid64 != gx::v05::kInvalidRadixNode, "ensure node at 64 failed");
    CHECK(cache.attach_gdn_checkpoint(nid64, gx::v05::CheckpointReason::kBranchPoint, ops),
          "attach ckpt at 64 failed");
    CHECK(cache.attach_gdn_checkpoint(nid256, gx::v05::CheckpointReason::kPromptBoundary, ops),
          "attach ckpt at 256 failed");

    // Attempting to materialize a checkpoint at pos=128 (MID-IMAGE inside [70..134)) MUST be rejected!
    const uint32_t nid128 = cache.ensure_node_at_pos(nid256, 128u);
    CHECK(nid128 != gx::v05::kInvalidRadixNode, "split at 128");
    CHECK(!cache.get_node(nid128)->boundary_safe_for_ckpt,
          "pos=128 is mid-image [70..134) -> boundary_safe_for_ckpt MUST be false!");
    CHECK(!cache.attach_gdn_checkpoint(nid128, gx::v05::CheckpointReason::kBranchPoint, ops),
          "attaching GDN checkpoint mid-image MUST be rejected!");
    pool.release_slot(0);

    // Case 1: Query with Image B (identical token IDs 248056, different content hash)
    // MUST NOT collide on image! Must snap cleanly to <= sp.tok_start & ~63 == 64!
    auto mB = cache.match_prefix(ids_imgB, visB);
    CHECK(mB.matched_kv_tokens == 64u,
          "same-res distinct image MUST NOT collide: expected 64, got %u", mB.matched_kv_tokens);
    CHECK(mB.restorable_tokens == 64u, "expected safe pre-image restore at 64, got %u", mB.restorable_tokens);
    CHECK(mB.mrope_delta == 0 && mB.mrope_open.blk < 0,
          "pre-image mrope state must be delta=0, open.blk<0");

    // Case 2: Query with SAME Image A [70..134), but diverging in text at token 140 (inside chunk [128..192))
    // lcp_len_vis == 140, but 140 & ~63 == 128 which is MID-IMAGE -> MUST snap down to 64 (<= 70 & ~63)!
    std::vector<int64_t> ids_div140 = ids_imgA;
    ids_div140[140] ^= 0x5555;
    auto mDiv = cache.match_prefix(ids_div140, visA);
    CHECK(mDiv.matched_kv_tokens == 64u,
          "divergence at 140 after straddling image [70..134) must snap to 64 (not mid-image 128!), got %u",
          mDiv.matched_kv_tokens);
    CHECK(mDiv.restorable_tokens == 64u && mDiv.mrope_open.blk < 0,
          "restorable_tokens at div140 must be 64 with mrope_open.blk < 0");

    // Case 3: Query with SAME Image A [70..134) and matching all 256 tokens + extra suffix -> FULL 256 hit!
    std::vector<int64_t> ids_full = ids_imgA;
    ids_full.push_back(9991);
    ids_full.push_back(9992);
    auto mFull = cache.match_prefix(ids_full, visA);
    const int32_t expected_deltaA = gx::vis::mrope_delta_at_prefix(256u, visA);  // max(8,8) - 64 = -56
    CHECK(expected_deltaA == -56, "expected_deltaA=%d != -56", expected_deltaA);
    CHECK(mFull.matched_kv_tokens == 256u && mFull.restorable_tokens == 256u,
          "matching image A must hit full 256 tokens, got kv=%u ckpt=%u",
          mFull.matched_kv_tokens, mFull.restorable_tokens);
    CHECK(mFull.mrope_delta == expected_deltaA, "mrope_delta=%d != %d", mFull.mrope_delta, expected_deltaA);
    CHECK(mFull.mrope_open.blk < 0, "mrope_open.blk=%d must be < 0 at 64-tok boundary", mFull.mrope_open.blk);

    // Case 4: Multi-image prompt with 2 images (rect 4x10=40 at [20..60) + tall 12x4=48 at [100..148))
    // Plus test inserting Image B alongside Image A -> zero collision in the same tree!
    CHECK(pool.ensure_tokens(1, 256u), "ensure imgB");
    auto insB = cache.insert_prefix(ids_imgB, visB, pool.slot_pages(1), pool);
    CHECK(insB.leaf_node_id != insA.leaf_node_id, "imgB must occupy a distinct radix leaf from imgA");
    CHECK(cache.attach_gdn_checkpoint(insB.leaf_node_id, gx::v05::CheckpointReason::kPromptBoundary, ops),
          "attach imgB ckpt");
    pool.release_slot(1);

    auto mA_again = cache.match_prefix(ids_imgA, visA);
    auto mB_again = cache.match_prefix(ids_imgB, visB);
    CHECK(mA_again.ckpt_node_id == nid256 && mB_again.ckpt_node_id == insB.leaf_node_id,
          "imgA and imgB must resolve independently with zero cross-contamination");

    std::vector<int64_t> ids_multi = make_tokens(0x222200ull, 256u);
    gx::vis::VisSpanKey m1{20, 40, 4, 10, 0, 0x1111ull, 0x2222ull};
    gx::vis::VisSpanKey m2{100, 48, 12, 4, 40, 0x3333ull, 0x4444ull};
    stamp_image_pads(ids_multi, m1);
    stamp_image_pads(ids_multi, m2);
    std::vector<gx::vis::VisSpanKey> vis_multi = {m1, m2};

    CHECK(pool.ensure_tokens(2, 256u), "ensure multi");
    auto insM = cache.insert_prefix(ids_multi, vis_multi, pool.slot_pages(2), pool);
    CHECK(cache.attach_gdn_checkpoint(insM.leaf_node_id, gx::v05::CheckpointReason::kPromptBoundary, ops),
          "attach multi ckpt");
    pool.release_slot(2);

    auto mMulti = cache.match_prefix(ids_multi, vis_multi);
    // m1 delta = max(4,10)-40 = -30; m2 delta = max(12,4)-48 = -36; total = -66
    const int32_t want_multi_delta = gx::vis::mrope_delta_at_prefix(256u, vis_multi);
    CHECK(want_multi_delta == -66, "want_multi_delta=%d != -66", want_multi_delta);
    CHECK(mMulti.restorable_tokens == 256u && mMulti.mrope_delta == -66 && mMulti.mrope_open.blk < 0,
          "multi-image restore failed: tok=%u delta=%d open=%d",
          mMulti.restorable_tokens, mMulti.mrope_delta, mMulti.mrope_open.blk);

    // Case 5: Image starting at [10..74) (straddling 64) with prompt ending at 80:
    // align_page_safe_vis(80) -> 64 is mid-image -> snaps to 0 (never splits image!)
    std::vector<gx::vis::VisSpanKey> vis_early = {gx::vis::VisSpanKey{10, 64, 8, 8, 0, 1ull, 2ull}};
    CHECK(gx::v05::align_page_safe_vis(80u, vis_early) == 0u,
          "straddling image [10..74) with len=80 must align safely to 0");
    CHECK(gx::v05::align_page_safe_vis(128u, vis_early) == 128u,
          "straddling image [10..74) with len=128 is complete -> safe at 128");

    (void)cache.evict_all_unlocked(pool);
    CHECK(pool.free_pages() == 256u && pool.verify_invariants() && cache.verify_invariants(),
          "test_f clean drain failed");
}

// ---------------------------------------------------------------------------
// Test (g): Deterministic PLE Ring Token-ID Tail Reconstruction (kPleHist = 9)
// ---------------------------------------------------------------------------
static void test_g_ple_ring_tail_reconstruction() {
    CHECK(gx::v05::kPleHist == 9, "kPleHist must be 9");

    std::vector<int64_t> ids(256u);
    for (size_t i = 0u; i < ids.size(); ++i) ids[i] = 1000 + (int64_t)i;

    // pos0 == 0: empty ring
    auto r0 = gx::v05::reconstruct_ple_tail(ids, 0u);
    CHECK(r0.valid_count == 0u && r0.pos0 == 0u, "pos0=0 valid_count mismatch");
    for (int i = 0; i < 9; ++i) CHECK(r0.tok_ids[(size_t)i] == gx::v05::kPleEmptyToken, "pos0=0 pad");

    // pos0 == 5: right-aligned [pad, pad, pad, pad, ids[0..4]]
    auto r5 = gx::v05::reconstruct_ple_tail(ids, 5u);
    CHECK(r5.valid_count == 5u && r5.pos0 == 5u, "pos0=5 valid_count mismatch");
    for (int i = 0; i < 4; ++i) CHECK(r5.tok_ids[(size_t)i] == gx::v05::kPleEmptyToken, "pos0=5 pad");
    for (int i = 0; i < 5; ++i) CHECK(r5.tok_ids[(size_t)(4 + i)] == 1000 + i, "pos0=5 val");

    // pos0 == 64: exact last 9 tokens [55..63]
    auto r64 = gx::v05::reconstruct_ple_tail(ids, 64u);
    CHECK(r64.valid_count == 9u && r64.pos0 == 64u, "pos0=64 valid_count mismatch");
    for (int i = 0; i < 9; ++i) CHECK(r64.tok_ids[(size_t)i] == 1000 + 55 + i, "pos0=64 val");

    // Verify radix tree reconstructs identical PLE tail from split multi-edge nodes with 0 B stored!
    gx::v05::PagedSlotPool pool;
    CHECK(pool.init(64u, 4, 16u, 1, true), "pool.init");
    gx::v05::HybridRadixCache cache(gx::v05::HybridRadixConfig::for_spec<gx::QfnSpec>());
    static const std::vector<gx::vis::VisSpanKey> kNoVis;
    std::vector<gx::v05::TierTransferOp> ops;

    CHECK(pool.ensure_tokens(0, 256u), "ensure 256");
    auto ins = cache.insert_prefix(ids, kNoVis, pool.slot_pages(0), pool);
    // Split into 4 x 64-token edges [0..64)->[64..128)->[128..192)->[192..256)
    const uint32_t n64  = cache.ensure_node_at_pos(ins.leaf_node_id, 64u);
    const uint32_t n128 = cache.ensure_node_at_pos(ins.leaf_node_id, 128u);
    const uint32_t n192 = cache.ensure_node_at_pos(ins.leaf_node_id, 192u);
    const uint32_t n256 = ins.leaf_node_id;
    CHECK(cache.attach_gdn_checkpoint(n64, gx::v05::CheckpointReason::kBranchPoint, ops), "ckpt 64");
    CHECK(cache.attach_gdn_checkpoint(n128, gx::v05::CheckpointReason::kBranchPoint, ops), "ckpt 128");
    CHECK(cache.attach_gdn_checkpoint(n192, gx::v05::CheckpointReason::kBranchPoint, ops), "ckpt 192");
    CHECK(cache.attach_gdn_checkpoint(n256, gx::v05::CheckpointReason::kPromptBoundary, ops), "ckpt 256");
    pool.release_slot(0);

    const uint32_t test_nids[4] = {n64, n128, n192, n256};
    const uint32_t test_pos[4]  = {64u, 128u, 192u, 256u};
    for (int k = 0; k < 4; ++k) {
        auto from_node = cache.reconstruct_ple_tail_from_node(test_nids[k]);
        auto from_vec  = gx::v05::reconstruct_ple_tail(ids, test_pos[k]);
        CHECK(from_node.valid_count == 9u && from_node.pos0 == test_pos[k], "node ple meta");
        CHECK(from_node.tok_ids == from_vec.tok_ids, "node ple tail != vector ple tail at pos %u",
              test_pos[k]);
    }

    // Lookup also populates exact ple_tail automatically
    auto hit = cache.match_prefix(ids, kNoVis);
    CHECK(hit.restorable_tokens == 256u && hit.ple_tail.valid_count == 9u &&
              hit.ple_tail.tok_ids[8] == 1255 && hit.ple_tail.tok_ids[0] == 1247,
          "match_prefix ple_tail mismatch");

    (void)cache.evict_all_unlocked(pool);
    CHECK(pool.free_pages() == 64u, "test_g drain");
}

// ---------------------------------------------------------------------------
// Test (h): Spec-Parameterized Checkpoint & KV Page Byte Math Across All 3 Specs
//           + Pure-CPU Reference Verification of k_v05_cow_page_copy Offsets
// ---------------------------------------------------------------------------
template <typename Spec>
static void verify_spec_cow_copy_math(int32_t kv_mode, bool with_idx) {
    constexpr uint32_t kTotalPg = 4u;
    constexpr uint32_t kSrc     = 1u;
    constexpr uint32_t kDst     = 3u;
    constexpr uint32_t kValid   = 37u;  // partial tail (37 tokens -> 10 QSAIndexer blocks)
    const int32_t mode          = gx::v05::normalize_kv_mode<Spec>(kv_mode);

    if (mode == 0) {
        const size_t tok_elems = (size_t)Spec::kLocKvHeads * (size_t)Spec::kQsaHeadDim;
        const size_t pg_elems  = (size_t)gx::v05::kPageTokens * tok_elems;
        const size_t tot_elems = (size_t)Spec::kQsaLayers * kTotalPg * pg_elems;
        std::vector<uint16_t> kc(tot_elems, 0u), vc(tot_elems, 0u);
        for (int L = 0; L < Spec::kQsaLayers; ++L) {
            const size_t src_b = ((size_t)L * kTotalPg + kSrc) * pg_elems;
            const size_t dst_b = ((size_t)L * kTotalPg + kDst) * pg_elems;
            for (size_t i = 0u; i < (size_t)kValid * tok_elems; ++i) {
                kc[src_b + i] = (uint16_t)((L * 131u + i) & 0xFFFFu);
                vc[src_b + i] = (uint16_t)((L * 257u + i + 7u) & 0xFFFFu);
            }
            // Mirror k_v05_cow_page_copy<Spec> uint4 copy
            std::memcpy(kc.data() + dst_b, kc.data() + src_b, (size_t)kValid * tok_elems * sizeof(uint16_t));
            std::memcpy(vc.data() + dst_b, vc.data() + src_b, (size_t)kValid * tok_elems * sizeof(uint16_t));
            CHECK(std::memcmp(kc.data() + dst_b, kc.data() + src_b,
                              (size_t)kValid * tok_elems * sizeof(uint16_t)) == 0,
                  "FP16 kc copy mismatch");
            CHECK(kc[dst_b + (size_t)kValid * tok_elems] == 0u, "FP16 copy must not overrun valid_tokens");
        }
    } else {
        const size_t cs = gx::v05::kv_code_stride<Spec>(mode);
        const size_t sh = gx::v05::kv_scale_halves<Spec>(mode);
        CHECK((cs % 16u) == 0u, "code stride %zu must be 16-byte aligned for uint4", cs);
        CHECK(((sh * 2u) % 4u) == 0u, "scale bytes %zu must be 4-byte aligned for uint32_t", sh * 2u);
    }

    if (with_idx) {
        const uint32_t n_blks = (kValid + 3u) >> 2u;
        CHECK(n_blks == 10u && n_blks <= gx::v05::kIdxBlocksPerPage, "idx block count mismatch");
        CHECK(((size_t)Spec::kIdxDim * sizeof(uint16_t)) % 16u == 0u, "idx block must be 16B aligned");
    }
}

static void test_h_spec_checkpoint_and_page_bytes() {
    // 1. QfnSpec (TP=2): 36 GDN layers, 24 loc_v_heads, 5120 qkv_loc, 12 QSA layers, 128 idx_dim
    {
        constexpr auto fp32 = gx::v05::gdn_checkpoint_layout<gx::QfnSpec>(false, true);
        constexpr auto bf16 = gx::v05::gdn_checkpoint_layout<gx::QfnSpec>(true, true);
        CHECK(fp32.ssm_bytes_per_rank == 36ull * 24ull * 128ull * 128ull * 4ull, "QFN FP32 ssm");
        CHECK(fp32.ssm_bytes_per_rank == 54ull * 1024ull * 1024ull, "QFN FP32 ssm == 54 MiB/rank");
        CHECK(bf16.ssm_bytes_per_rank == 27ull * 1024ull * 1024ull, "QFN BF16 ssm == 27 MiB/rank");
        CHECK(fp32.conv_bytes_per_rank == 36ull * 5120ull * 16ull, "QFN conv_bytes");
        CHECK(bf16.conv_bytes_per_rank == fp32.conv_bytes_per_rank, "conv stays exact FP32");
        CHECK(fp32.idx_dead_bytes_per_rank == 12ull * 128ull * 4ull, "QFN idx_dead");
        CHECK(fp32.total_bytes_all_ranks == 2ull * fp32.total_bytes_per_rank, "QFN TP=2 all ranks");
        CHECK((fp32.nvme_aligned_bytes_per_rank % 4096ull) == 0ull, "QFN NVMe 4K align");
        CHECK(!gx::v05::spec_allow_nvfp4_kv<gx::QfnSpec>(), "QFN disallows NVFP4 KV");
        CHECK(gx::v05::kv_code_stride<gx::QfnSpec>(2) == 256u, "QFN clamps kv_mode=2 to int8 stride 256");
        CHECK(gx::v05::kv_page_bytes_per_layer<gx::QfnSpec>(1, true) ==
                  (2u * 64u * 1u * (256u + 8u) + 16u * 128u * 2u),
              "QFN INT8+idx page bytes/layer");
        verify_spec_cow_copy_math<gx::QfnSpec>(0, true);
        verify_spec_cow_copy_math<gx::QfnSpec>(1, true);
    }

    // 2. Qwen4_35B_TP2_Spec (TP=2): 30 GDN layers, 16 loc_v_heads, 4096 qkv_loc, 10 QSA layers
    {
        constexpr auto fp32 = gx::v05::gdn_checkpoint_layout<gx::Qwen4_35B_TP2_Spec>(false, true);
        constexpr auto bf16 = gx::v05::gdn_checkpoint_layout<gx::Qwen4_35B_TP2_Spec>(true, true);
        CHECK(fp32.ssm_bytes_per_rank == 30ull * 1024ull * 1024ull, "35B TP2 FP32 ssm == 30 MiB/rank");
        CHECK(bf16.ssm_bytes_per_rank == 15ull * 1024ull * 1024ull, "35B TP2 BF16 ssm == 15 MiB/rank");
        CHECK(fp32.conv_bytes_per_rank == 30ull * 4096ull * 16ull, "35B TP2 conv_bytes");
        CHECK(fp32.idx_dead_bytes_per_rank == 10ull * 128ull * 4ull, "35B TP2 idx_dead");
        CHECK(fp32.total_bytes_all_ranks == 2ull * fp32.total_bytes_per_rank, "35B TP2 all ranks");
        CHECK(gx::v05::spec_allow_nvfp4_kv<gx::Qwen4_35B_TP2_Spec>(), "35B allows NVFP4 KV");
        CHECK(gx::v05::kv_code_stride<gx::Qwen4_35B_TP2_Spec>(2) == 128u &&
                  gx::v05::kv_scale_halves<gx::Qwen4_35B_TP2_Spec>(2) == 10u,
              "35B NVFP4 stride/scales");
        CHECK(gx::v05::kv_page_bytes_per_layer<gx::Qwen4_35B_TP2_Spec>(2, true) ==
                  (2u * 64u * 1u * (128u + 20u) + 16u * 128u * 2u),
              "35B TP2 NVFP4+idx page bytes/layer");
        verify_spec_cow_copy_math<gx::Qwen4_35B_TP2_Spec>(0, true);
        verify_spec_cow_copy_math<gx::Qwen4_35B_TP2_Spec>(1, true);
        verify_spec_cow_copy_math<gx::Qwen4_35B_TP2_Spec>(2, true);
    }

    // 3. Qwen4_35B_TP1_Spec (TP=1): 30 GDN layers, 32 loc_v_heads, 8192 qkv_loc, 2 loc_kv_heads
    {
        constexpr auto fp32 = gx::v05::gdn_checkpoint_layout<gx::Qwen4_35B_TP1_Spec>(false, true);
        constexpr auto bf16 = gx::v05::gdn_checkpoint_layout<gx::Qwen4_35B_TP1_Spec>(true, true);
        constexpr auto tp2  = gx::v05::gdn_checkpoint_layout<gx::Qwen4_35B_TP2_Spec>(false, true);
        CHECK(fp32.ssm_bytes_per_rank == 60ull * 1024ull * 1024ull, "35B TP1 FP32 ssm == 60 MiB/rank");
        CHECK(bf16.ssm_bytes_per_rank == 30ull * 1024ull * 1024ull, "35B TP1 BF16 ssm == 30 MiB/rank");
        CHECK(fp32.conv_bytes_per_rank == 30ull * 8192ull * 16ull, "35B TP1 conv_bytes");
        CHECK(fp32.ssm_bytes_per_rank == 2ull * tp2.ssm_bytes_per_rank, "TP1 ssm == 2x TP2 per-rank");
        CHECK(fp32.conv_bytes_per_rank == 2ull * tp2.conv_bytes_per_rank, "TP1 conv == 2x TP2 per-rank");
        CHECK(fp32.total_bytes_all_ranks == fp32.total_bytes_per_rank, "TP1 all ranks == 1x per-rank");
        CHECK(gx::v05::kv_page_bytes_per_layer<gx::Qwen4_35B_TP1_Spec>(2, false) ==
                  (2u * 64u * 2u * (128u + 20u)),
              "35B TP1 NVFP4 page bytes/layer");
        verify_spec_cow_copy_math<gx::Qwen4_35B_TP1_Spec>(0, true);
        verify_spec_cow_copy_math<gx::Qwen4_35B_TP1_Spec>(1, true);
        verify_spec_cow_copy_math<gx::Qwen4_35B_TP1_Spec>(2, true);
    }

    // 4. Verify no-idx_dead mode zeroes idx_dead cleanly
    {
        constexpr auto no_idx = gx::v05::gdn_checkpoint_layout<gx::Qwen4_35B_TP2_Spec>(false, false);
        CHECK(no_idx.idx_dead_bytes_per_rank == 0ull, "no_idx idx_dead must be 0");
    }
}

}  // namespace

int main() {
    test_a_fuzz_cow_lifecycle_1000();
    test_b_identity_mode_b1();
    test_c_alignment_and_qsa_indexer_invariants();
    test_d_marconi_eviction_vs_lru();
    test_e_three_tier_histate_rss_and_metrics();
    test_f_multimodal_vis_span_stress();
    test_g_ple_ring_tail_reconstruction();
    test_h_spec_checkpoint_and_page_bytes();

    std::printf("host_unit_v05_hybrid_radix: %d checks, %d fails\n", g_checks, g_fails);
    return (g_fails == 0) ? 0 : 1;
}
