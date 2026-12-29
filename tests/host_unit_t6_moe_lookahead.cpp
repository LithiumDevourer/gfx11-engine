// tests/host_unit_t6_moe_lookahead.cpp — Wave-A Slot A5 (T6) Standalone Pure-CPU Unit Gate.
//
// Build & run (offline laptop pre-gate #4):
//   g++ -O3 -std=c++20 -march=x86-64-v3 -pthread -I src tests/host_unit_t6_moe_lookahead.cpp -o /tmp/host_unit_t6_moe_lookahead && /tmp/host_unit_t6_moe_lookahead
//
// Proves:
//   1. Exact 0-ULP bitwise equality (memcmp == 0) of Early FP32 P2P AR + sh_ord (rank_plus1)
//      Stage-B cold-partial fold vs synchronous baseline across:
//        - TP=2 (both ranks match baseline & each other bit-for-bit) and TP=1,
//        - Asymmetric cold counts ((>0, 0), (0, >0), (0, 0), (>0, >0)),
//        - Mixed Tier-1 / Tier-2 / Tier-3 / Tier-4 hits with adversarial expert permutations,
//        - Decoupled parallel Tier-2 chunk fold vs serial baseline fold,
//        - Lookahead hit rates 0%, 50%, 100%, and stale-prediction invalidation on T4LookaheadCache
//          (proving active-layer pinned slots are never overwritten).
//   2. Dedicated single-thread MADV_WILLNEED readahead helper (MmapReadaheadHelper) + page-warm
//      bitset across 8 concurrent worker threads:
//        - 0 madvise calls from worker threads,
//        - 100% of calls from 1 single dedicated helper thread ID,
//        - 0 duplicate syscalls for warm or already-faulted experts,
//        - 4096-byte page alignment + contiguous span coalescing,
//        - Clean shutdown with 0 leaked threads (/proc/self/status Threads count check).

#define GX_V03_HOST_ONLY_TEST 1
#include "kernels/moe_v03_lookahead_ar.hip"

#include <atomic>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <mutex>
#include <numeric>
#include <set>
#include <string>
#include <thread>
#include <vector>

namespace {

static uint32_t xorshift32(uint32_t& s) {
    s ^= s << 13;
    s ^= s >> 17;
    s ^= s << 5;
    return s;
}

static float rand_f32(uint32_t& s, float scale = 1.0f) {
    const uint32_t r = xorshift32(s);
    const float u = (float)(r & 0x00FFFFFFu) / (float)0x01000000u;
    return (u * 2.0f - 1.0f) * scale;
}

static uint32_t f32_bits(float v) {
    uint32_t u = 0;
    std::memcpy(&u, &v, sizeof(u));
    return u;
}

static int read_proc_thread_count() {
#if defined(__linux__)
    std::ifstream in("/proc/self/status");
    std::string line;
    while (std::getline(in, line)) {
        if (line.rfind("Threads:", 0) == 0) {
            return std::atoi(line.c_str() + 8);
        }
    }
#endif
    return -1;
}

// ============================================================================================
// TEST 1: Exact 0-ULP sh_ord (rank_plus1) Stage-B Fold & Early FP32 AR across TP=2 / TP=1,
//         mixed Tier-1/2/3/4, adversarial expert arrival permutations, and decoupled T2 fold.
// ============================================================================================
struct MockExpert {
    int   tier;           // 1=VRAM, 2=Sidecar, 3=CPU-mmap, 4=NVMe-T4
    int   nvme_slot;      // >=0 if tier==4
    int   rank_plus1;     // 1..top_k
    float weight;
    std::vector<float> down_vec;
};

static bool test_early_ar_and_sh_ord_0ulp(int tp, int embd, int top_k, int T,
                                          int cold_mask_ranks, uint32_t seed) {
    uint32_t rng = seed;
    const int n_ranks = tp;

    // Per-rank, per-token Tier-1 partial + mixed Tier-2/3/4 cold experts.
    std::vector<std::vector<float>> t1_partial((size_t)n_ranks, std::vector<float>((size_t)T * embd));
    std::vector<std::vector<std::vector<MockExpert>>> cold_exps(
        (size_t)n_ranks, std::vector<std::vector<MockExpert>>((size_t)T));

    for (int r = 0; r < n_ranks; ++r) {
        const bool rank_has_cold = ((cold_mask_ranks >> r) & 1) != 0;
        for (int t = 0; t < T; ++t) {
            for (int d = 0; d < embd; ++d) {
                t1_partial[r][(size_t)t * embd + d] = rand_f32(rng, 2.5f);
            }
            if (!rank_has_cold) continue;

            // Assign 1..top_k cold experts with mixed Tier-2, Tier-3, Tier-4 and distinct rank_plus1.
            std::vector<int> ranks(top_k);
            std::iota(ranks.begin(), ranks.end(), 1);
            for (int i = top_k - 1; i > 0; --i) {
                const int j = (int)(xorshift32(rng) % (uint32_t)(i + 1));
                std::swap(ranks[i], ranks[j]);
            }
            const int ncold = 1 + (int)(xorshift32(rng) % (uint32_t)top_k);
            // Adversarial shuffled insertion order (NOT sorted by rank_plus1!).
            for (int u = 0; u < ncold; ++u) {
                MockExpert e;
                e.tier = 2 + (int)(xorshift32(rng) % 3u);  // 2, 3, or 4
                e.nvme_slot = (e.tier == 4) ? (r * 100 + t * 16 + u) : -1;
                e.rank_plus1 = ranks[u];
                e.weight = 0.05f + std::fabs(rand_f32(rng, 0.45f));
                e.down_vec.resize((size_t)embd);
                for (int d = 0; d < embd; ++d) e.down_vec[d] = rand_f32(rng, 1.5f);
                cold_exps[r][t].push_back(std::move(e));
            }
        }
    }

    // ---- Reference synchronous baseline ----
    // Per rank r:
    //   y_t3 = ascending-rank Stage-B sum of Tier-3 experts
    //   y_t2 = ascending-rank Stage-B sum of Tier-2 experts (sh_ord)
    //   y_t4 = ascending-rank Stage-B sum of Tier-4 experts (by_slot)
    //   cold_r = (y_t3 + y_t2) + y_t4
    //   local_r = t1_r + cold_r (if rank_has_cold) else t1_r
    //   sync_out[r] = (tp == 2) ? (local_0 + local_1) : local_0
    std::vector<std::vector<float>> ref_local((size_t)n_ranks, std::vector<float>((size_t)T * embd));
    std::vector<std::vector<float>> cold_ref((size_t)n_ranks, std::vector<float>((size_t)T * embd, 0.0f));
    for (int r = 0; r < n_ranks; ++r) {
        const bool rank_has_cold = ((cold_mask_ranks >> r) & 1) != 0;
        for (int t = 0; t < T; ++t) {
            std::vector<float> y2(embd, 0.0f), y3(embd, 0.0f), y4(embd, 0.0f);
            bool has2 = false, has3 = false, has4 = false;
            // Synchronous reference explicitly sorts by rank_plus1 = 1..top_k per tier.
            for (int tier = 2; tier <= 4; ++tier) {
                std::vector<float>& dst = (tier == 2) ? y2 : ((tier == 3) ? y3 : y4);
                bool& has = (tier == 2) ? has2 : ((tier == 3) ? has3 : has4);
                for (int rk = 1; rk <= top_k; ++rk) {
                    for (const auto& e : cold_exps[r][t]) {
                        if (e.tier == tier && e.rank_plus1 == rk) {
                            has = true;
                            for (int d = 0; d < embd; ++d) {
                                dst[d] = std::fmaf(e.weight, e.down_vec[d], dst[d]);
                            }
                        }
                    }
                }
            }
            for (int d = 0; d < embd; ++d) {
                float c = has3 ? y3[d] : 0.0f;
                if (has2) c = has3 ? (c + y2[d]) : y2[d];
                if (has4) c = (has3 || has2) ? (c + y4[d]) : y4[d];
                cold_ref[r][(size_t)t * embd + d] = c;
                const float t1v = t1_partial[r][(size_t)t * embd + d];
                ref_local[r][(size_t)t * embd + d] = rank_has_cold ? (t1v + c) : t1v;
            }
        }
    }

    std::vector<std::vector<float>> sync_out((size_t)n_ranks, std::vector<float>((size_t)T * embd));
    for (int r = 0; r < n_ranks; ++r) {
        for (size_t i = 0; i < (size_t)T * embd; ++i) {
            sync_out[r][i] = (tp == 2) ? (ref_local[r][i] + ref_local[1 - r][i]) : ref_local[r][i];
        }
    }

    // ---- T6 Path: Early FP32 P2P AR + sh_ord Stage-B + decoupled T2 chunk fold ----
    // Step 1 (Early AR): exchange t1_partial immediately across ranks (before cold completes!).
    std::vector<std::vector<float>> early_peer_t1((size_t)n_ranks, std::vector<float>((size_t)T * embd, 0.0f));
    if (tp == 2) {
        early_peer_t1[0] = t1_partial[1];
        early_peer_t1[1] = t1_partial[0];
    }

    // Step 2 (Cold tiers using production v03_fold_sh_ord_stage_b + decoupled chunked T2 fold):
    std::vector<std::vector<float>> cold_t6((size_t)n_ranks, std::vector<float>((size_t)T * embd, 0.0f));
    for (int r = 0; r < n_ranks; ++r) {
        for (int t = 0; t < T; ++t) {
            auto run_tier = [&](int tier, std::vector<float>& out, bool& any) {
                std::vector<const float*> ptrs;
                std::vector<float> ws;
                std::vector<uint8_t> rps;
                for (const auto& e : cold_exps[r][t]) {
                    if (e.tier == tier) {
                        ptrs.push_back(e.down_vec.data());
                        ws.push_back(e.weight);
                        rps.push_back((uint8_t)e.rank_plus1);
                    }
                }
                any = !ptrs.empty();
                out.assign((size_t)embd, 0.0f);
                if (any) {
                    gx::v03_moe::v03_fold_sh_ord_stage_b(
                        ptrs.data(), ws.data(), rps.data(),
                        (int)ptrs.size(), embd, top_k, out.data(), /*use_fma=*/true);
                }
            };
            std::vector<float> y2, y3, y4;
            bool has2 = false, has3 = false, has4 = false;
            run_tier(2, y2, has2);
            run_tier(3, y3, has3);
            run_tier(4, y4, has4);

            // Simulate decoupled Tier-2 chunk fold: even 32-row chunks fold inline in workers,
            // odd 32-row chunks fold in residual tail -> MUST be 0-ULP identical to serial fold!
            float* dst = cold_t6[r].data() + (size_t)t * embd;
            const int kChunk = 32;
            const int nchunks = embd / kChunk;
            std::vector<uint8_t> folded((size_t)nchunks, 0u);
            for (int c = 0; c < nchunks; ++c) {
                const int r0 = c * kChunk;
                for (int i = 0; i < kChunk; ++i) dst[r0 + i] = has3 ? y3[r0 + i] : 0.0f;
                if (has2 && (c & 1) == 0) {
                    for (int i = 0; i < kChunk; ++i) dst[r0 + i] = has3 ? (dst[r0 + i] + y2[r0 + i]) : y2[r0 + i];
                    folded[c] = 1u;
                }
            }
            if (has2) {
                for (int c = 0; c < nchunks; ++c) {
                    if (folded[c]) continue;
                    const int r0 = c * kChunk;
                    for (int i = 0; i < kChunk; ++i) dst[r0 + i] = has3 ? (dst[r0 + i] + y2[r0 + i]) : y2[r0 + i];
                }
            }
            if (has4) {
                for (int d = 0; d < embd; ++d) dst[d] = (has3 || has2) ? (dst[d] + y4[d]) : y4[d];
            }
        }
    }

    // Step 3 (Final Early-AR Fold using production v03_early_ar_combine_channel):
    std::vector<std::vector<float>> t6_out((size_t)n_ranks, std::vector<float>((size_t)T * embd));
    for (int r = 0; r < n_ranks; ++r) {
        const bool my_cold   = ((cold_mask_ranks >> r) & 1) != 0;
        const bool peer_cold = (tp == 2) && (((cold_mask_ranks >> (1 - r)) & 1) != 0);
        for (size_t i = 0; i < (size_t)T * embd; ++i) {
            t6_out[r][i] = gx::v03_moe::v03_early_ar_combine_channel(
                t1_partial[r][i], my_cold, cold_t6[r][i],
                (tp == 2) ? early_peer_t1[r][i] : 0.0f,
                peer_cold,
                (tp == 2) ? cold_t6[1 - r][i] : 0.0f,
                tp == 2);
        }
    }

    // Strict 0-ULP bitwise equality check against synchronous baseline AND across TP=2 ranks!
    for (int r = 0; r < n_ranks; ++r) {
        for (size_t i = 0; i < (size_t)T * embd; ++i) {
            if (f32_bits(t6_out[r][i]) != f32_bits(sync_out[r][i])) {
                std::fprintf(stderr, "FAIL 0-ULP (tp=%d embd=%d T=%d cmask=%d r=%d i=%zu): t6=0x%08x sync=0x%08x\n",
                             tp, embd, T, cold_mask_ranks, r, i,
                             f32_bits(t6_out[r][i]), f32_bits(sync_out[r][i]));
                return false;
            }
            if (tp == 2 && f32_bits(t6_out[0][i]) != f32_bits(t6_out[1][i])) {
                std::fprintf(stderr, "FAIL cross-rank bitwise mismatch at i=%zu\n", i);
                return false;
            }
        }
    }
    return true;
}

// ============================================================================================
// TEST 2: T4LookaheadCache (0% hit, 50% hit, 100% hit, stale-prediction invalidation,
//         active-layer slot pin protection, and 0-ULP Stage-B output parity through cache!)
// ============================================================================================
static bool test_t4_lookahead_cache_and_parity() {
    gx::v03_moe::T4LookaheadCache cache;
    const uint32_t slot_cap = 8u;
    const int embd = 256;
    const int top_k = 10;
    cache.init(0, slot_cap);

    // Backing "NVMe store" of 64 experts (each has a deterministic FP32 vector of length embd)
    // and simulated MTYPE_UC VRAM staging buffer [slot_cap][embd].
    std::vector<std::vector<float>> nvme_store(64, std::vector<float>(embd));
    uint32_t rng = 0x54341234u;
    for (int e = 0; e < 64; ++e)
        for (int d = 0; d < embd; ++d) nvme_store[e][d] = rand_f32(rng, 2.0f);

    std::vector<std::vector<float>> vram_uc(slot_cap, std::vector<float>(embd, NAN));

    std::atomic<int> dma_in_flight{0};
    std::atomic<int> dma_max_concurrent{0};
    auto do_dma = [&](const int32_t* ns, const uint32_t* vs, int n) -> int {
        const int cur = dma_in_flight.fetch_add(1, std::memory_order_acq_rel) + 1;
        int prev = dma_max_concurrent.load(std::memory_order_relaxed);
        while (cur > prev && !dma_max_concurrent.compare_exchange_weak(prev, cur, std::memory_order_relaxed)) {}
        for (int i = 0; i < n; ++i) {
            if (ns[i] < 0 || ns[i] >= 64 || vs[i] >= slot_cap) {
                dma_in_flight.fetch_sub(1, std::memory_order_acq_rel);
                return EINVAL;
            }
            vram_uc[vs[i]] = nvme_store[ns[i]];
        }
        dma_in_flight.fetch_sub(1, std::memory_order_acq_rel);
        return 0;
    };

    auto verify_stage_0ulp = [&](uint32_t cur_L, const std::vector<int32_t>& req,
                                 int expect_hits, int expect_misses) -> bool {
        const int n = (int)req.size();
        std::vector<uint32_t> chosen((size_t)n, 999u);
        int hits = -1, misses = -1;
        int rc = cache.stage_active_with_dma(0, cur_L, req.data(), n, chosen.data(), hits, misses, do_dma);
        if (rc != 0 || hits != expect_hits || misses != expect_misses) {
            std::fprintf(stderr, "FAIL T4 cache L=%u: rc=%d hits=%d (exp %d) misses=%d (exp %d)\n",
                         cur_L, rc, hits, expect_hits, misses, expect_misses);
            return false;
        }
        // Verify Stage-B sh_ord fold directly from MTYPE_UC VRAM slots matches nvme_store 0-ULP!
        std::vector<const float*> ptrs_uc(n), ptrs_ref(n);
        std::vector<float> ws(n);
        std::vector<uint8_t> rps(n);
        for (int k = 0; k < n; ++k) {
            ptrs_uc[k]  = vram_uc[chosen[k]].data();
            ptrs_ref[k] = nvme_store[req[k]].data();
            ws[k]  = 0.1f * (float)(k + 1);
            rps[k] = (uint8_t)(n - k);  // reversed rank_plus1 to stress sh_ord sorting
        }
        std::vector<float> out_uc(embd), out_ref(embd);
        gx::v03_moe::v03_fold_sh_ord_stage_b(ptrs_uc.data(), ws.data(), rps.data(), n, embd, top_k, out_uc.data());
        gx::v03_moe::v03_fold_sh_ord_stage_b(ptrs_ref.data(), ws.data(), rps.data(), n, embd, top_k, out_ref.data());
        if (std::memcmp(out_uc.data(), out_ref.data(), (size_t)embd * sizeof(float)) != 0) {
            std::fprintf(stderr, "FAIL T4 cache L=%u: Stage-B 0-ULP mismatch!\n", cur_L);
            return false;
        }
        return true;
    };

    // Case A: 0% hit — Layer 2 arrives with no prior prefetch (4 misses, 0 hits).
    if (!verify_stage_0ulp(2, {10, 11, 12, 13}, /*hits=*/0, /*misses=*/4)) return false;

    // While Layer 2 is PINNED_ACTIVE in 4 slots, lookahead prefetches Layer 4 ({20, 21, 22, 23}).
    // Must ONLY use the 4 UNPINNED slots and NEVER overwrite Layer 2's 4 pinned slots!
    {
        int32_t req_pf[4] = {20, 21, 22, 23};
        int npf = cache.prefetch_lookahead_with_dma(0, /*cur_L=*/2, /*dst_L=*/4, req_pf, 4, 4, do_dma);
        if (npf != 4) { std::fprintf(stderr, "FAIL T4 lookahead prefetch npf=%d\n", npf); return false; }
        // Verify Layer 2's pinned slots STILL hold exact unmodified Layer 2 data!
        for (int e = 10; e <= 13; ++e) {
            bool intact = false;
            for (uint32_t s = 0; s < slot_cap; ++s) {
                if (cache.card[0].slots[s].state == gx::v03_moe::T4LookaheadCache::kPinned &&
                    cache.card[0].slots[s].nvme_slot == e &&
                    std::memcmp(vram_uc[s].data(), nvme_store[e].data(), (size_t)embd * sizeof(float)) == 0) {
                    intact = true;
                    break;
                }
            }
            if (!intact) { std::fprintf(stderr, "FAIL T4 pinned expert %d corrupted!\n", e); return false; }
        }
    }

    // Case B: 100% hit — Layer 4 arrives requesting {20, 21, 22, 23} -> 4 hits, 0 misses (0 DMA!).
    if (!verify_stage_0ulp(4, {20, 21, 22, 23}, /*hits=*/4, /*misses=*/0)) return false;

    // Prefetch stale prediction for Layer 5 ({30, 31}) AND good prediction for Layer 6 ({40, 41}).
    {
        int32_t pf5[2] = {30, 31};
        int32_t pf6[2] = {40, 41};
        int n5 = cache.prefetch_lookahead_with_dma(0, 4, 5, pf5, 2, 2, do_dma);
        if (n5 != 2) { std::fprintf(stderr, "FAIL T4 pf5 n5=%d\n", n5); return false; }

        int n6 = cache.prefetch_lookahead_with_dma(0, 4, 6, pf6, 2, 2, do_dma);
        if (n6 != 2) { std::fprintf(stderr, "FAIL T4 pf6 n6=%d\n", n6); return false; }
    }

    // Case C: 50% hit + Stale-prediction invalidation!
    // Layer 6 arrives (skipping Layer 5's unused prediction {30, 31}, which becomes STALE!)
    // requesting {40, 41, 42, 43} -> {40, 41} hit (2), {42, 43} miss (2) and evict stale {30, 31}!
    const uint64_t stale_before = cache.card[0].stale_invalidated.load();
    if (!verify_stage_0ulp(6, {40, 41, 42, 43}, /*hits=*/2, /*misses=*/2)) return false;
    const uint64_t stale_after = cache.card[0].stale_invalidated.load();
    if (stale_after <= stale_before) {
        std::fprintf(stderr, "FAIL T4 stale predictions were not invalidated (before=%llu after=%llu)\n",
                     (unsigned long long)stale_before, (unsigned long long)stale_after);
        return false;
    }

    // Case D: 0% hit after wrong prediction for Layer 8 ({50, 51, 52, 53} predicted, {54, 55, 56, 57} actual).
    {
        int32_t pf8[4] = {50, 51, 52, 53};
        int n8 = cache.prefetch_lookahead_with_dma(0, 6, 8, pf8, 4, 4, do_dma);
        if (n8 != 4) { std::fprintf(stderr, "FAIL T4 pf8 n8=%d\n", n8); return false; }
    }
    if (!verify_stage_0ulp(8, {54, 55, 56, 57}, /*hits=*/0, /*misses=*/4)) return false;

    // Case E: Concurrent 2-thread stress — active stage_active_with_dma vs helper prefetch_lookahead_with_dma.
    // Proves strict single-owner DMA serialization (dma_max_concurrent == 1) and 0 pinned-slot corruption!
    {
        std::atomic<bool> stress_stop{false};
        std::atomic<uint32_t> cur_L_atom{10u};
        std::thread helper_t([&]() {
            uint32_t iter = 0u;
            while (!stress_stop.load(std::memory_order_acquire)) {
                const uint32_t cl = cur_L_atom.load(std::memory_order_relaxed);
                const uint32_t dl = cl + 2u + (iter & 1u);
                int32_t req_pf[4];
                for (int i = 0; i < 4; ++i) req_pf[i] = (int32_t)((dl * 4u + (uint32_t)i) % 64u);
                (void)cache.prefetch_lookahead_with_dma(0, cl, dl, req_pf, 4, 4, do_dma);
                ++iter;
            }
        });

        for (uint32_t L = 10u; L < 170u; ++L) {
            cur_L_atom.store(L, std::memory_order_relaxed);
            std::vector<int32_t> req(4);
            for (int i = 0; i < 4; ++i) req[i] = (int32_t)((L * 4u + (uint32_t)i) % 64u);
            std::vector<uint32_t> chosen(4, 999u);
            int hits = 0, misses = 0;
            int rc = cache.stage_active_with_dma(0, L, req.data(), 4, chosen.data(), hits, misses, do_dma);
            if (rc != 0 || hits + misses != 4) {
                stress_stop.store(true, std::memory_order_release);
                helper_t.join();
                std::fprintf(stderr, "FAIL T4 concurrent stress L=%u: rc=%d h=%d m=%d\n", L, rc, hits, misses);
                return false;
            }
            // While L is pinned active, read all 4 slots (simulating GPU compute) and verify 0-ULP!
            for (int i = 0; i < 4; ++i) {
                if (std::memcmp(vram_uc[chosen[i]].data(), nvme_store[req[i]].data(),
                                (size_t)embd * sizeof(float)) != 0) {
                    stress_stop.store(true, std::memory_order_release);
                    helper_t.join();
                    std::fprintf(stderr, "FAIL T4 concurrent stress L=%u slot %u overwritten while pinned!\n",
                                 L, chosen[i]);
                    return false;
                }
            }
        }
        stress_stop.store(true, std::memory_order_release);
        helper_t.join();
        if (dma_max_concurrent.load(std::memory_order_acquire) != 1) {
            std::fprintf(stderr, "FAIL T4 concurrent DMA serialization violated: max_concurrent=%d\n",
                         dma_max_concurrent.load());
            return false;
        }
    }

    return true;
}

// ============================================================================================
// TEST 2B: Tier2EpochGate Fallback & Early-Arrival Serialization (0 Infinite Spin!)
// ============================================================================================
static bool test_tier2_epoch_gate_fallback() {
    gx::v03_moe::Tier2EpochGate gate;
    constexpr int kEpochs = 200;
    std::atomic<int> accepted_cnt{0};
    std::atomic<int> rejected_cnt{0};
    std::atomic<bool> failed{false};

    // Simulated aux sidecar runner (completes accepted submit_ep).
    std::atomic<bool> stop_aux{false};
    std::thread aux_t([&]() {
        uint32_t seen = 0u;
        while (!stop_aux.load(std::memory_order_acquire)) {
            const uint32_t sub = gate.submit_ep.load(std::memory_order_acquire);
            if (sub > seen) {
                seen = sub;
                gate.done_ep.store(sub, std::memory_order_release);
            } else {
                std::this_thread::yield();
            }
        }
    });

    // Simulated final AVX-512 worker arriving concurrently with Worker 0 (sometimes BEFORE Worker 0
    // reaches submit_async_decoupled, matching C.state publish before submit in cpu_moe_avx512.hpp).
    std::atomic<uint32_t> phase1_ep{0u};
    std::atomic<uint32_t> ack_ep{0u};
    std::thread worker_t([&]() {
        for (uint32_t ep = 1u; ep <= (uint32_t)kEpochs; ++ep) {
            while (phase1_ep.load(std::memory_order_acquire) < ep) std::this_thread::yield();
            const bool expect_accept = ((ep % 3u) != 0u);
            const bool got = gate.wait_decision_and_done(ep);
            if (got != expect_accept) {
                failed.store(true, std::memory_order_release);
                ack_ep.store((uint32_t)kEpochs, std::memory_order_release);
                return;
            }
            if (got) accepted_cnt.fetch_add(1, std::memory_order_relaxed);
            else     rejected_cnt.fetch_add(1, std::memory_order_relaxed);
            ack_ep.store(ep, std::memory_order_release);
        }
    });

    // Simulated Worker 0 alternating accepted decoupled epochs and rejected fallback epochs.
    for (uint32_t ep = 1u; ep <= (uint32_t)kEpochs; ++ep) {
        phase1_ep.store(ep, std::memory_order_release);
        if ((ep & 3u) == 0u) std::this_thread::yield();  // force worker early-arrival race!
        if ((ep % 3u) != 0u) gate.publish_accepted(ep);
        else                 gate.publish_rejected(ep);
        while (ack_ep.load(std::memory_order_acquire) < ep) std::this_thread::yield();
    }

    worker_t.join();
    stop_aux.store(true, std::memory_order_release);
    aux_t.join();

    if (failed.load() || accepted_cnt.load() + rejected_cnt.load() != kEpochs || rejected_cnt.load() == 0) {
        std::fprintf(stderr, "FAIL Tier2EpochGate: failed=%d acc=%d rej=%d\n",
                     (int)failed.load(), accepted_cnt.load(), rejected_cnt.load());
        return false;
    }
    return true;
}

// ============================================================================================
// TEST 3: MmapReadaheadHelper (Single-thread MADV_WILLNEED, 0 worker calls, page-warm bitset
//         deduplication, contiguous span coalescing, and 0 leaked threads on shutdown!)
// ============================================================================================
struct AdviseSpy {
    std::mutex                mu;
    std::set<std::thread::id> caller_tids;
    std::vector<std::pair<uintptr_t, size_t>> calls;
    std::atomic<uint64_t>     total_calls{0};
    std::atomic<bool>         bad_alignment{false};

    static void cb(const void* addr, size_t len, void* ctx) {
        auto* self = static_cast<AdviseSpy*>(ctx);
        const uintptr_t a = reinterpret_cast<uintptr_t>(addr);
        if ((a & 4095u) != 0u || (len & 4095u) != 0u || len == 0u) {
            self->bad_alignment.store(true, std::memory_order_relaxed);
        }
        {
            std::lock_guard<std::mutex> lk(self->mu);
            self->caller_tids.insert(std::this_thread::get_id());
            self->calls.emplace_back(a, len);
        }
        self->total_calls.fetch_add(1ull, std::memory_order_relaxed);
    }
};

static bool test_mmap_readahead_helper() {
    const int thr_before = read_proc_thread_count();

    // Allocate a fake page-aligned read-only mmap arena (plain aligned buffer, 0 GPU memory).
    const size_t kArenaBytes = 16u * 1024u * 1024u;  // 16 MiB
    std::vector<uint8_t> arena(kArenaBytes + 4096u, 0x5Au);
    const uintptr_t base_aligned = (reinterpret_cast<uintptr_t>(arena.data()) + 4095u) & ~uintptr_t(4095u);
    const uint8_t* base = reinterpret_cast<const uint8_t*>(base_aligned);

    AdviseSpy spy;
    gx::v03_moe::MmapReadaheadHelper helper;
    helper.set_advise_callback(&AdviseSpy::cb, &spy);
    // Simulate all hinted pages initially cold (non-resident) and unlimited budget to stress 48-expert coalescing.
    helper.set_residency_callback([](const void*, void*) -> bool { return false; }, nullptr);
    helper.set_window_budget(0u);
    helper.start(/*pin_cpu=*/-1);

    // Pre-mark experts hs in [60..63] on layer 0 as already warm (simulating worker first-touch).
    for (int hs = 60; hs < 64; ++hs) helper.mark_warm(0, 0, hs);

    // Spawn 8 concurrent worker threads hammering overlapping lookahead hints across 48 experts.
    // Every expert hs in [0..47] is hinted 16x across the 8 workers; experts [60..63] are warm.
    std::set<std::thread::id> worker_tids;
    std::mutex wtid_mu;
    std::vector<std::thread> workers;
    workers.reserve(8);

    // Non-contiguous G/U/D layout for hs < 24 (3 distinct pages -> 3 syscalls/expert),
    // contiguous G+U+D layout for hs in [24..47] (coalesces into 1 syscall/expert!).
    for (int tid = 0; tid < 8; ++tid) {
        workers.emplace_back([&, tid]() {
            {
                std::lock_guard<std::mutex> lk(wtid_mu);
                worker_tids.insert(std::this_thread::get_id());
            }
            for (int rep = 0; rep < 4; ++rep) {
                for (int hs = 0; hs < 48; ++hs) {
                    const int L = hs % 6;
                    const int r = hs & 1;
                    const uint8_t* g = nullptr;
                    const uint8_t* u = nullptr;
                    const uint8_t* d = nullptr;
                    const int64_t sz = 8192;  // 2 pages
                    if (hs < 24) {
                        // Separated by > 1 page so 3 distinct spans
                        g = base + (size_t)hs * 65536u + 128u;
                        u = base + (size_t)hs * 65536u + 20480u;
                        d = base + (size_t)hs * 65536u + 40960u;
                    } else {
                        // Contiguous -> must coalesce into 1 single madvise call!
                        const uint8_t* e0 = base + (size_t)hs * 65536u;
                        g = e0;
                        u = e0 + sz;
                        d = e0 + 2 * sz;
                    }
                    helper.enqueue_hint(r, L, hs, g, sz, u, sz, d, sz, /*sw_prefetch_if_warm=*/true);
                }
                // Also repeatedly hint pre-warmed experts [60..63] -> MUST emit 0 syscalls!
                for (int hs = 60; hs < 64; ++hs) {
                    const uint8_t* e0 = base + (size_t)hs * 65536u;
                    helper.enqueue_hint(0, 0, hs, e0, 8192, e0 + 8192, 8192, e0 + 16384, 8192, true);
                }
            }
            (void)tid;
        });
    }
    for (auto& th : workers) th.join();
    helper.drain_wait(3000u);

    const uint64_t calls_after_wave1 = spy.total_calls.load();
    const uint64_t exps_after_wave1  = helper.experts_advised();

    // Wave 2: re-hint ALL 48 now-warm experts 10x -> MUST trigger EXACTLY 0 new syscalls!
    for (int rep = 0; rep < 10; ++rep) {
        for (int hs = 0; hs < 48; ++hs) {
            const int L = hs % 6;
            const int r = hs & 1;
            const uint8_t* e0 = base + (size_t)hs * 65536u;
            helper.enqueue_hint(r, L, hs, e0, 8192, e0 + 8192, 8192, e0 + 16384, 8192, true);
        }
    }
    helper.drain_wait(1000u);
    const uint64_t calls_after_wave2 = spy.total_calls.load();

    // Shutdown cleanly and verify restart+shutdown leaves 0 leaked threads!
    helper.shutdown();
    if (helper.is_running()) {
        std::fprintf(stderr, "FAIL helper still running after shutdown!\n");
        return false;
    }
    // Second start/shutdown cycle to verify clean re-init and zero leaks.
    helper.start();
    helper.shutdown();

    const int thr_after = read_proc_thread_count();

    // Assertions:
    if (spy.bad_alignment.load()) {
        std::fprintf(stderr, "FAIL unaligned madvise address/length observed!\n");
        return false;
    }
    if (spy.caller_tids.size() != 1u) {
        std::fprintf(stderr, "FAIL expected exactly 1 madvise caller thread, got %zu\n",
                     spy.caller_tids.size());
        return false;
    }
    const std::thread::id helper_tid = *spy.caller_tids.begin();
    if (worker_tids.count(helper_tid) != 0u || helper_tid == std::this_thread::get_id()) {
        std::fprintf(stderr, "FAIL madvise was invoked from a worker or main thread!\n");
        return false;
    }
    // Exactly 48 unique cold experts (24 non-contiguous * 3 syscalls + 24 contiguous * 1 syscall = 96 syscalls).
    if (exps_after_wave1 != 48ull || calls_after_wave1 != 96ull) {
        std::fprintf(stderr, "FAIL expected 48 experts & 96 coalesced syscalls, got exps=%llu calls=%llu\n",
                     (unsigned long long)exps_after_wave1, (unsigned long long)calls_after_wave1);
        return false;
    }
    if (calls_after_wave2 != calls_after_wave1) {
        std::fprintf(stderr, "FAIL warm experts triggered %llu duplicate syscalls!\n",
                     (unsigned long long)(calls_after_wave2 - calls_after_wave1));
        return false;
    }
    if (helper.dedup_warm_skips() < 480ull) {
        std::fprintf(stderr, "FAIL expected >= 480 warm skips, got %llu\n",
                     (unsigned long long)helper.dedup_warm_skips());
        return false;
    }
    if (thr_before > 0 && thr_after > 0 && thr_after != thr_before) {
        std::fprintf(stderr, "FAIL leaked threads: before=%d after=%d\n", thr_before, thr_after);
        return false;
    }

    std::printf("  [PASS] MmapReadaheadHelper: 1 dedicated helper thread, 0 worker calls, "
                "48 cold exps -> 96 coalesced syscalls, 0 dup syscalls on warm (%llu warm_skips, %llu q_skips), "
                "threads before=%d after=%d (0 leaked)\n",
                (unsigned long long)helper.dedup_warm_skips(),
                (unsigned long long)helper.dedup_queued_skips(),
                thr_before, thr_after);
    return true;
}

// ============================================================================================
// TEST 4: A5 v2 Guards — GX_V03_MOE_LOOK bitmask decoder, mincore() resident skip (0 syscalls
//         on warm DDR5!), active-worker busy deferral, per-window budget cap (<=4), and exact
//         0-ULP bit-for-bit equality against k_gemv_comb_ar_2d_s50 & d1_batch::launch_comb_ar_b!
// ============================================================================================
static bool test_v2_guards_and_comb_ar_0ulp() {
    // 4A. GX_V03_MOE_LOOK bitmask decoding (v3 shipping default: unset -> 0x01 Early AR only; 0 -> OFF)
    using gx::v03_moe::decode_moe_look_mask;
    if (decode_moe_look_mask(nullptr, nullptr, nullptr) != 0x01u ||
        decode_moe_look_mask("", nullptr, nullptr)      != 0x01u ||
        decode_moe_look_mask(nullptr, nullptr, "0")     != 0x00u ||
        decode_moe_look_mask(nullptr, "0", nullptr)     != 0x00u ||
        decode_moe_look_mask(nullptr, "9", nullptr)     != 0x09u ||
        decode_moe_look_mask("0", nullptr, nullptr)     != 0x00u ||
        decode_moe_look_mask("0", "15", nullptr)        != 0x00u ||
        decode_moe_look_mask("1", nullptr, nullptr)     != 0x0Fu ||
        decode_moe_look_mask("1", nullptr, "0")         != 0x0Eu ||
        decode_moe_look_mask("16", nullptr, nullptr)    != 0x01u ||
        decode_moe_look_mask("2", nullptr, nullptr)     != 0x02u ||
        decode_moe_look_mask("3", nullptr, nullptr)     != 0x03u ||
        decode_moe_look_mask("4", nullptr, nullptr)     != 0x04u ||
        decode_moe_look_mask("8", nullptr, nullptr)     != 0x08u ||
        decode_moe_look_mask("9", nullptr, nullptr)     != 0x09u ||
        decode_moe_look_mask("15", nullptr, nullptr)    != 0x0Fu ||
        decode_moe_look_mask("1", "1", nullptr)         != 0x01u) {
        std::fprintf(stderr, "FAIL decode_moe_look_mask!\n");
        return false;
    }

    // 4B. Exact 0-ULP bit-for-bit parity vs baseline k_gemv_comb_ar_2d_s50 & d1_batch::launch_comb_ar_b:
    //     Baseline k_gemv_comb_ar_2d_s50:
    //       t1_r = racc_r + (0.5f * shg[t]) * sh_acc_r
    //       fv_r = fl(t1_r + cold_r)
    //       out  = fl(fv_0 + fv_1)
    //       R[c] += (out * 2.0f) * sigm(inj[c] * 0.25f)
    //     v2 k_v03_comb_early_ar_2d + k_v03_early_ar_wait_fold_hcw_b:
    //       Exchanges t1_0 <-> t1_1 early (pure float4 copy), then folds
    //       fl(fl(t1_self + cold_self) + fl(t1_peer + cold_peer)) + HCW.
    {
        uint32_t rng = 0x50A52026u;
        constexpr int kT = 8, kEmb = 2560, kTopK = 10, kHc = 4;
        for (int cm = 0; cm < 4; ++cm) {
            std::vector<float> down_part[2], lw[2], sh_acc[2], cold[2], shg(kT), inj(kT * kHc);
            std::vector<float> R_base[2], R_ear[2];
            for (int r = 0; r < 2; ++r) {
                down_part[r].resize((size_t)kT * kTopK * kEmb);
                lw[r].resize((size_t)kT * kTopK);
                sh_acc[r].resize((size_t)kT * kEmb);
                cold[r].resize((size_t)kT * kEmb, 0.0f);
                R_base[r].resize((size_t)kT * kHc * kEmb);
                for (float& v : down_part[r]) v = rand_f32(rng, 2.0f);
                for (float& v : lw[r])        v = ((rng & 3u) == 0u) ? 0.0f : rand_f32(rng, 0.5f);
                for (float& v : sh_acc[r])    v = rand_f32(rng, 2.0f);
                if ((cm >> r) & 1) {
                    for (float& v : cold[r]) v = rand_f32(rng, 1.5f);
                }
                for (float& v : R_base[r])    v = rand_f32(rng, 3.0f);
                R_ear[r] = R_base[r];
            }
            for (float& v : shg) v = rand_f32(rng, 1.0f);
            for (float& v : inj) v = rand_f32(rng, 2.0f);

            std::vector<float> t1[2], bo_base[2], bo_ear[2];
            for (int r = 0; r < 2; ++r) {
                t1[r].resize((size_t)kT * kEmb);
                bo_base[r].resize((size_t)kT * kEmb);
                bo_ear[r].resize((size_t)kT * kEmb);
                for (int t = 0; t < kT; ++t) {
                    for (int row = 0; row < kEmb; ++row) {
                        float racc = 0.0f;
                        for (int j = 0; j < kTopK; ++j) {
                            const float wj = lw[r][t * kTopK + j];
                            if (wj != 0.0f) {
                                racc = std::fmaf(wj, down_part[r][((size_t)t * kTopK + j) * kEmb + row], racc);
                            }
                        }
                        t1[r][(size_t)t * kEmb + row] = racc + (0.5f * shg[t]) * sh_acc[r][(size_t)t * kEmb + row];
                    }
                }
            }
            // Baseline synchronous k_gemv_comb_ar_2d_s50 & d1_batch::launch_comb_ar_b order
            for (int r = 0; r < 2; ++r) {
                const int p = r ^ 1;
                const bool hc_r = ((cm >> r) & 1) != 0;
                const bool hc_p = ((cm >> p) & 1) != 0;
                for (int t = 0; t < kT; ++t) {
                    float sc[kHc];
                    for (int c = 0; c < kHc; ++c) sc[c] = 1.0f / (1.0f + std::exp(-(inj[t * kHc + c] * 0.25f)));
                    for (int row = 0; row < kEmb; ++row) {
                        const size_t idx = (size_t)t * kEmb + row;
                        const float fv_self = hc_r ? (t1[r][idx] + cold[r][idx]) : t1[r][idx];
                        const float fv_peer = hc_p ? (t1[p][idx] + cold[p][idx]) : t1[p][idx];
                        const float out_b   = fv_self + fv_peer;
                        bo_base[r][idx] = out_b;
                        const float r2 = out_b * 2.0f;
                        for (int c = 0; c < kHc; ++c) {
                            R_base[r][((size_t)t * kHc + c) * kEmb + row] += r2 * sc[c];
                        }
                        // Early-AR v2 fold + HCW
                        const float out_e = gx::v03_moe::v03_early_ar_combine_channel(
                            t1[r][idx], hc_r, cold[r][idx], t1[p][idx], hc_p, cold[p][idx], true);
                        bo_ear[r][idx] = out_e;
                        const float r2e = out_e * 2.0f;
                        for (int c = 0; c < kHc; ++c) {
                            R_ear[r][((size_t)t * kHc + c) * kEmb + row] += r2e * sc[c];
                        }
                        if (f32_bits(bo_base[r][idx]) != f32_bits(bo_ear[r][idx])) {
                            std::fprintf(stderr, "FAIL comb_early_ar_2d bo mismatch cm=%d r=%d t=%d row=%d!\n",
                                         cm, r, t, row);
                            return false;
                        }
                    }
                }
                if (std::memcmp(R_base[r].data(), R_ear[r].data(), R_base[r].size() * sizeof(float)) != 0) {
                    std::fprintf(stderr, "FAIL comb_early_ar_2d R_t HCW mismatch cm=%d r=%d!\n", cm, r);
                    return false;
                }
            }
        }
    }

    // 4C. MmapReadaheadHelper v2 guards: mincore resident skip, worker-busy deferral, per-window budget cap
    {
        std::vector<uint8_t> arena(4u * 1024u * 1024u + 4096u, 0x3Cu);
        const uintptr_t base_aligned = (reinterpret_cast<uintptr_t>(arena.data()) + 4095u) & ~uintptr_t(4095u);
        const uint8_t* base = reinterpret_cast<const uint8_t*>(base_aligned);

        // (i) All pages resident in DDR5 -> 0 madvise syscalls!
        {
            AdviseSpy spy;
            gx::v03_moe::MmapReadaheadHelper h;
            h.set_advise_callback(&AdviseSpy::cb, &spy);
            h.set_residency_callback([](const void*, void*) -> bool { return true; }, nullptr);
            h.set_window_budget(4u);
            h.start(-1);
            for (int hs = 0; hs < 48; ++hs) {
                const uint8_t* p = base + (size_t)hs * 16384u;
                h.enqueue_hint(0, 0, hs, p, 4096, p + 4096, 4096, p + 8192, 4096, false);
            }
            h.drain_wait(1000u);
            h.shutdown();
            if (spy.total_calls.load() != 0ull || h.mincore_resident_skips() != 48ull) {
                std::fprintf(stderr, "FAIL mincore resident skip: calls=%llu res_skips=%llu\n",
                             (unsigned long long)spy.total_calls.load(),
                             (unsigned long long)h.mincore_resident_skips());
                return false;
            }
        }

        // (ii) Worker-busy deferral + per-window budget cap (<= 4 cold experts/window)!
        {
            AdviseSpy spy;
            std::atomic<bool> workers_busy{true};
            gx::v03_moe::MmapReadaheadHelper h;
            h.set_advise_callback(&AdviseSpy::cb, &spy);
            h.set_residency_callback([](const void*, void*) -> bool { return false; }, nullptr);
            h.set_busy_check_callback([](void* ctx) -> bool {
                return static_cast<std::atomic<bool>*>(ctx)->load(std::memory_order_acquire);
            }, &workers_busy);
            h.set_window_budget(4u);
            h.start(-1);
            for (int hs = 0; hs < 20; ++hs) {
                const uint8_t* p = base + (size_t)hs * 16384u;
                h.enqueue_hint(0, 1, hs, p, 4096, p + 4096, 4096, p + 8192, 4096, false);
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(20));
            const uint64_t calls_while_busy = spy.total_calls.load();
            if (calls_while_busy != 0ull) {
                h.shutdown();
                std::fprintf(stderr, "FAIL helper fired %llu madvise calls while AVX-512 workers busy!\n",
                             (unsigned long long)calls_while_busy);
                return false;
            }
            // Workers go idle -> helper drains, strictly capped at window_budget = 4!
            workers_busy.store(false, std::memory_order_release);
            h.wake();
            h.drain_wait(2000u);
            const uint64_t exps_w1 = h.experts_advised();
            const uint64_t bud_skips = h.budget_skips();
            // Reset window budget -> next 4 cold experts can be advised!
            h.reset_window_budget();
            for (int hs = 20; hs < 30; ++hs) {
                const uint8_t* p = base + (size_t)hs * 16384u;
                h.enqueue_hint(0, 1, hs, p, 4096, p + 4096, 4096, p + 8192, 4096, false);
            }
            h.drain_wait(2000u);
            const uint64_t exps_w2 = h.experts_advised();
            h.shutdown();
            if (exps_w1 != 4ull || bud_skips != 16ull || exps_w2 != 8ull) {
                std::fprintf(stderr, "FAIL T3 budget cap: w1=%llu bud_skips=%llu w2=%llu\n",
                             (unsigned long long)exps_w1, (unsigned long long)bud_skips,
                             (unsigned long long)exps_w2);
                return false;
            }
        }
    }

    std::printf("  [PASS] A5 v3 Guards + k_v03_comb_early_ar_2d: bitmask 17/17 (unset->0x01, 0->0x00, 1->0x0F), "
                "comb_ar_2d+HCW 0-ULP BIT-EXACT (4/4 masks), mincore resident 0 syscalls (48/48 skips), "
                "worker-busy 0 preemption, budget cap 4/win PASS\n");
    return true;
}

// ============================================================================================
// TEST 5: v0.3.0-polish Item 1 — GX_V03_EARLY_AR_T4 parser & symmetric cross-rank union gate
// ============================================================================================
static bool test_early_ar_t4_symmetric_bypass() {
    using gx::v03_moe::EarlyArT4Mode;
    using gx::v03_moe::decode_early_ar_t4_mode;
    using gx::v03_moe::early_ar_allowed_for_t4;
    using gx::v03_moe::kDefaultEarlyArT4Mode;

    // 5A. Env string decoder coverage across all documented inputs (locked default = kBypassLayer).
    static_assert(kDefaultEarlyArT4Mode == EarlyArT4Mode::kBypassLayer,
                  "v0.3.0-polish default must remain locked to kBypassLayer");
    struct EnvCase { const char* s; EarlyArT4Mode want; };
    const EnvCase cases[] = {
        {nullptr,   kDefaultEarlyArT4Mode},
        {"",        kDefaultEarlyArT4Mode},
        {"auto",    kDefaultEarlyArT4Mode},
        {"1",       EarlyArT4Mode::kForceOn},
        {"on",      EarlyArT4Mode::kForceOn},
        {"layer",   EarlyArT4Mode::kBypassLayer},
        {"0",       EarlyArT4Mode::kBypassSession},
        {"off",     EarlyArT4Mode::kBypassSession},
        {"session", EarlyArT4Mode::kBypassSession},
        {"bogus",   kDefaultEarlyArT4Mode},
    };
    for (const auto& c : cases) {
        const EarlyArT4Mode got = decode_early_ar_t4_mode(c.s);
        if (got != c.want) {
            std::fprintf(stderr, "FAIL decode_early_ar_t4_mode('%s'): got=%u want=%u\n",
                         c.s ? c.s : "<null>", (unsigned)got, (unsigned)c.want);
            return false;
        }
    }

    // 5B. Asymmetric per-rank t4_layer_mask symmetry check across all 48 layers & all 3 modes:
    //     rank0_mask = 0x5 (layers 0, 2), rank1_mask = 0x8 (layer 3) -> union 0xD (layers 0, 2, 3).
    const uint64_t r0_mask = 0x0000000000000005ull;
    const uint64_t r1_mask = 0x0000000000000008ull;
    const uint64_t union_mask = r0_mask | r1_mask;
    const EarlyArT4Mode all_modes[3] = {
        EarlyArT4Mode::kForceOn,
        EarlyArT4Mode::kBypassLayer,
        EarlyArT4Mode::kBypassSession,
    };
    for (const EarlyArT4Mode mode : all_modes) {
        for (int L = 0; L < 48; ++L) {
            const bool dec_r0 = early_ar_allowed_for_t4(r0_mask, r1_mask, L, mode);
            const bool dec_r1 = early_ar_allowed_for_t4(r1_mask, r0_mask, L, mode);
            if (dec_r0 != dec_r1) {
                std::fprintf(stderr, "FAIL cross-rank asymmetry mode=%u L=%d: r0=%d r1=%d\n",
                             (unsigned)mode, L, (int)dec_r0, (int)dec_r1);
                return false;
            }
            const bool want =
                (mode == EarlyArT4Mode::kForceOn) ? true
                : (mode == EarlyArT4Mode::kBypassSession) ? false
                : (((union_mask >> L) & 1ull) == 0ull);
            if (dec_r0 != want) {
                std::fprintf(stderr, "FAIL asymmetric truth mode=%u L=%d: got=%d want=%d\n",
                             (unsigned)mode, L, (int)dec_r0, (int)want);
                return false;
            }

            // One-sided mask (rank 0 has layer 17, rank 1 has 0) -> strictly identical on both ranks.
            const bool os_r0 = early_ar_allowed_for_t4(1ull << 17, 0ull, L, mode);
            const bool os_r1 = early_ar_allowed_for_t4(0ull, 1ull << 17, L, mode);
            if (os_r0 != os_r1) {
                std::fprintf(stderr, "FAIL one-sided asymmetry mode=%u L=%d: r0=%d r1=%d\n",
                             (unsigned)mode, L, (int)os_r0, (int)os_r1);
                return false;
            }

            // Non-NVMe session (both masks 0) -> ALWAYS true across every layer & every mode.
            const bool nv0_r0 = early_ar_allowed_for_t4(0ull, 0ull, L, mode);
            const bool nv0_r1 = early_ar_allowed_for_t4(0ull, 0ull, L, mode);
            if (!nv0_r0 || !nv0_r1) {
                std::fprintf(stderr, "FAIL non-NVMe invariance mode=%u L=%d: got=%d/%d want=1/1\n",
                             (unsigned)mode, L, (int)nv0_r0, (int)nv0_r1);
                return false;
            }
        }
    }

    std::printf("  [PASS] Early-AR T4 Symmetric Bypass: env decoder 10/10, asymmetric masks (0x5|0x8, 1<<17|0) "
                "100%% rank-symmetric across 48L x 3 modes, non-NVMe 0x0 100%% true PASS\n");
    return true;
}

}  // namespace

int main() {
    std::printf("=== Wave-A Slot A5 (T6) Host Unit Gate ===\n");

    // 1. Exhaustive 0-ULP Early FP32 AR + sh_ord Stage-B matrix:
    //    QFN (embd=2560, top_k=10, TP=2) and 35B (embd=2048, top_k=8, TP=2 & TP=1)
    //    across T in {1, 5, 8, 16} and all 4 asymmetric cold rank masks {0, 1, 2, 3}.
    int cases = 0;
    uint32_t seed = 0xC0DE0306u;
    struct Shape { int tp; int embd; int top_k; int T; };
    const Shape shapes[] = {
        {2, 2560, 10, 1},
        {2, 2560, 10, 5},
        {2, 2560, 10, 8},
        {2, 2048,  8, 1},
        {2, 2048,  8, 8},
        {2, 2048,  8, 16},
        {1, 2048,  8, 1},
        {1, 2048,  8, 8},
        {1, 2048,  8, 16},
    };
    for (const auto& sh : shapes) {
        const int max_mask = (sh.tp == 2) ? 4 : 2;
        for (int cm = 0; cm < max_mask; ++cm) {
            if (!test_early_ar_and_sh_ord_0ulp(sh.tp, sh.embd, sh.top_k, sh.T, cm, seed++)) {
                return 1;
            }
            ++cases;
        }
    }
    std::printf("  [PASS] Early FP32 AR + sh_ord Stage-B + decoupled T2 fold: %d/%d matrix cases 0-ULP BIT-EXACT\n",
                cases, cases);

    // 2. T4LookaheadCache 0% / 50% / 100% hit + stale invalidation + active pin protection + concurrent DMA serialization + 0-ULP parity.
    if (!test_t4_lookahead_cache_and_parity()) return 1;
    std::printf("  [PASS] T4LookaheadCache: 0%%/50%%/100%% hit, active-pin protection, stale invalidation, concurrent DMA serialization (max=1), 0-ULP Stage-B PASS\n");

    // 2B. Tier2EpochGate decoupled accept vs fallback reject under early-arrival race (0 deadlock).
    if (!test_tier2_epoch_gate_fallback()) return 1;
    std::printf("  [PASS] Tier2EpochGate: 200 alternating accept/reject epochs under concurrent early-arrival race PASS (0 deadlock)\n");

    // 3. Single-thread MADV_WILLNEED readahead helper + warm bitset dedup + 0 worker calls + 0 leaks.
    if (!test_mmap_readahead_helper()) return 1;

    // 4. A5 v2 guards: bitmask decoder, k_v03_comb_early_ar_2d 0-ULP vs k_gemv_comb_ar_2d_s50,
    //    mincore resident skip, active-worker busy deferral, and per-window budget cap.
    if (!test_v2_guards_and_comb_ar_0ulp()) return 1;

    // 5. v0.3.0-polish Item 1: GX_V03_EARLY_AR_T4 decoder + cross-rank-symmetric Tier-4 bypass.
    if (!test_early_ar_t4_symmetric_bypass()) return 1;

    std::printf("ALL T6 HOST UNIT GATES PASSED (0 errors).\n");
    return 0;
}
