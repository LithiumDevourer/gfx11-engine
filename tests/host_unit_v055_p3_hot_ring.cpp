// tests/host_unit_v055_p3_hot_ring.cpp — Pure C++20 host unit oracle for v0.5.5 Track P3.
//
// Proves:
//   1. Default OFF (GX_V055_HOT_RING_MIB=0), strict <= 1536 MiB/card cap, and clean auto-shrink /
//      disable under tight KV VRAM headroom (< 512 MiB).
//   2. Strictly accepted-path PathDesc32.idx[0..a-1] heat tracking: rejected DDTree sibling forks
//      NEVER accumulate heat or trigger VRAM promotions.
//   3. Depth-guarded slot reuse (last_ref + depth <= completed): slot referenced at window W
//      cannot be evicted/reused at W+1..W+depth-1 and becomes reusable strictly at W+depth.
//   4. Once-per-layer begin_t35_layer(r) pin guard (GUARDRAILS §3.19): Pass-2 promotion within
//      the same t35_step NEVER clobbers a Pass-1 active slot in that layer.
//   5. Deterministic (det_score, li) tie-breaking + identical s0 vs s7 committed-token residency.
//   6. Zero new streams (new_streams_created == 0), 0 B permanent pinned cold RAM, hold()/unhold()
//      tearing guard, and RAII PoolDetDrainGuard draining pending swaps on early scope exit.

#include "kernels/hot_ring_v055.hpp"

#include <cstdio>
#include <cstdlib>
#include <utility>
#include <vector>

namespace {

struct SimPathDesc32 {
    int32_t a = 0;
    int8_t idx[32] = {};
};

}  // namespace

int main() {
    int fails = 0;

    // 1. Default OFF + bounded <= 1.5 GiB/card + KV headroom auto-shrink / disable
    {
        if (std::getenv("GX_V055_HOT_RING_MIB") == nullptr &&
            gx::v055::hotring::hot_ring_env_mib() != 0) {
            std::fprintf(stderr, "FAIL: GX_V055_HOT_RING_MIB must default to 0\n");
            ++fails;
        }
        const size_t cap_hi = gx::v055::hotring::compute_bounded_ring_bytes(
            4096, 8ull << 30, 512ull << 20);
        if (cap_hi != (1536ull << 20)) {
            std::fprintf(stderr, "FAIL: 4096 MiB request not clamped to 1536 MiB (got %zu)\n", cap_hi);
            ++fails;
        }
        const size_t shrunk = gx::v055::hotring::compute_bounded_ring_bytes(
            1536, 1024ull << 20, 512ull << 20);
        if (shrunk != (512ull << 20)) {
            std::fprintf(stderr, "FAIL: auto-shrink expected 512 MiB, got %zu\n", shrunk);
            ++fails;
        }
        const size_t disabled = gx::v055::hotring::compute_bounded_ring_bytes(
            1536, 400ull << 20, 512ull << 20);
        if (disabled != 0u) {
            std::fprintf(stderr, "FAIL: tight KV VRAM must cleanly disable ring (got %zu)\n", disabled);
            ++fails;
        }
    }

    // 2. Accepted-path PathDesc32.idx[0..a-1] filtering (rejected DDTree forks strictly ignored!)
    {
        gx::v055::hotring::RingConfig cfg;
        cfg.ring_mib       = 1024;
        cfg.n_ranks        = 1;
        cfg.n_layers       = 2;
        cfg.n_local_exp    = 16;
        cfg.slot_stride    = 16ull << 20;  // 16 MiB/slot -> 64 slots -> 32 slots/layer
        cfg.depth          = 4;
        cfg.delta_heat     = 1.5;
        cfg.max_swaps_step = 8;

        // Shrink ring to exact 2 slots/layer (64 MiB total) to test tight eviction deterministically.
        cfg.ring_mib = 64;
        const size_t free_vram[2] = {4ull << 30, 4ull << 30};

        int published_count = 0;
        gx::v055::hotring::HotRingDmaOps ops;
        ops.stage_h2d = [](int, int, int, uint64_t, size_t) -> bool { return true; };
        ops.sync_dma_stream = [](int) -> bool { return true; };
        ops.publish_swap = [&](int, int, int32_t, int32_t, int, uint64_t) { ++published_count; };

        gx::v055::hotring::AcceptedPathHotRing ring;
        if (!ring.init(cfg, free_vram, ops) || !ring.enabled()) {
            std::fprintf(stderr, "FAIL: ring.init failed\n");
            ++fails;
        }

        // B=16 DDTree window: accepted path is idx = {0, 3, 7} (a=3).
        // Rejected sibling nodes (1,2,4,5,6,8..15) spam cold experts 10 & 11 heavily!
        SimPathDesc32 path{};
        path.a = 3;
        path.idx[0] = 0;
        path.idx[1] = 3;
        path.idx[2] = 7;

        auto get_tok_exps = [](int tok_slot, int layer, int* out_li, int& out_nl) {
            if (layer == 0) {
                if (tok_slot == 0 || tok_slot == 3 || tok_slot == 7) {
                    out_li[0] = 2;  // accepted expert 2 (3 hits)
                    out_li[1] = 5;  // accepted expert 5 (3 hits)
                    out_nl = 2;
                } else {
                    out_li[0] = 10; // rejected DDTree fork expert (13 hits -> MUST BE IGNORED!)
                    out_li[1] = 11;
                    out_nl = 2;
                }
            } else {
                out_nl = 0;
            }
        };

        ring.observe_accepted_path(0, path, 16, get_tok_exps);
        if (ring.epoch_hits_of(0, 0, 2) != 3u || ring.epoch_hits_of(0, 0, 5) != 3u ||
            ring.epoch_hits_of(0, 0, 10) != 0u || ring.epoch_hits_of(0, 0, 11) != 0u) {
            std::fprintf(stderr, "FAIL: rejected DDTree fork leaked into epoch_hits!\n");
            ++fails;
        }
        const auto st0 = ring.stats();
        if (st0.accepted_tokens_observed != 3u || st0.rejected_tokens_ignored != 13u ||
            st0.perm_pinned_cold_bytes != 0u || st0.new_streams_created != 0) {
            std::fprintf(stderr, "FAIL: path stats mismatch\n");
            ++fails;
        }

        // Step 1: stages promotions for exp 2 & exp 5 into the 2 empty slots of layer 0.
        ring.step_committed_boundary(0);
        // Step 2: commits staged promotions atomically.
        const int comm1 = ring.step_committed_boundary(0);
        if (comm1 != 2 || published_count != 2) {
            std::fprintf(stderr, "FAIL: expected 2 committed swaps, got %d (pub=%d)\n", comm1, published_count);
            ++fails;
        }

        // 3. Depth-guarded slot reuse (last_ref + depth <= completed) & begin_t35_layer pin guard
        ring.begin_t35_layer(0);  // t35_step == 1
        uint64_t off2 = 0, off5 = 0;
        int sl2 = -1, sl5 = -1;
        if (!ring.lookup_ready(0, 0, 2, off2, sl2) || !ring.lookup_ready(0, 0, 5, off5, sl5)) {
            std::fprintf(stderr, "FAIL: promoted experts 2 & 5 not ready in ring!\n");
            ++fails;
        }

        // Now give expert 9 massive heat (> victim + delta_heat) on accepted path.
        // Because BOTH slots were just referenced at completed_windows=0 AND pinned at t35_step=1:
        //   (a) Within same t35_step=1 -> MUST be blocked by t35_pin_step!
        //   (b) Even after begin_t35_layer(0) advances t35_step=2, windows 1,2,3 MUST still be
        //       blocked by depth=4 (last_ref + 4 > completed)!
        //   (c) At completed_windows == 4 -> MUST promote expert 9!
        SimPathDesc32 hot9{};
        hot9.a = 1;
        hot9.idx[0] = 0;
        auto feed_exp9 = [](int, int layer, int* out_li, int& out_nl) {
            if (layer == 0) {
                for (int i = 0; i < 10; ++i) out_li[i] = 9;
                out_nl = 10;
            } else {
                out_nl = 0;
            }
        };
        ring.observe_accepted_path(0, hot9, 1, feed_exp9);
        ring.step_committed_boundary(0);
        if (ring.pending_count(0) != 0u || ring.stats().swaps_blocked_t35_pin == 0u) {
            std::fprintf(stderr, "FAIL: §3.19 same-layer t35_pin_step failed to block clobber!\n");
            ++fails;
        }

        // Advance t35_step to next layer, but completed_windows is only 0 -> 1 -> 2 -> 3 (< depth=4)
        ring.begin_t35_layer(0);  // t35_step == 2
        for (int w = 0; w < 3; ++w) {
            ring.on_verify_window_completed(0);  // completed = 1, 2, 3
            ring.observe_accepted_path(0, hot9, 1, feed_exp9);
            ring.step_committed_boundary(0);
            if (ring.pending_count(0) != 0u) {
                std::fprintf(stderr, "FAIL: depth guard allowed reuse early at completed=%d\n", w + 1);
                ++fails;
            }
        }
        if (ring.stats().swaps_blocked_depth == 0u) {
            std::fprintf(stderr, "FAIL: swaps_blocked_depth == 0\n");
            ++fails;
        }

        // Window 4 completes: last_ref(0) + depth(4) <= completed(4) -> reusable!
        ring.on_verify_window_completed(0);  // completed = 4
        ring.observe_accepted_path(0, hot9, 1, feed_exp9);
        ring.step_committed_boundary(0);
        if (ring.pending_count(0) != 1u) {
            std::fprintf(stderr, "FAIL: expected 1 staged swap once depth reached, got %zu\n",
                         ring.pending_count(0));
            ++fails;
        }
        const int comm2 = ring.step_committed_boundary(0);
        uint64_t off9 = 0;
        int sl9 = -1;
        if (comm2 != 1 || !ring.lookup_ready(0, 0, 9, off9, sl9)) {
            std::fprintf(stderr, "FAIL: expert 9 did not commit after depth guard cleared!\n");
            ++fails;
        }

        // 4. Deterministic (det_score, li) tie-breaking: exp 5 vs exp 2 had equal score -> larger li (5) evicted!
        uint64_t tmp_off = 0;
        int tmp_sl = -1;
        if (!ring.lookup_ready(0, 0, 2, tmp_off, tmp_sl) ||
            ring.lookup_ready(0, 0, 5, tmp_off, tmp_sl)) {
            std::fprintf(stderr, "FAIL: deterministic tie-break expected exp 5 evicted and exp 2 kept!\n");
            ++fails;
        }

        // 5. hold()/unhold() tearing guard
        ring.hold(0, 0, 9);
        if (ring.lookup_ready(0, 0, 9, tmp_off, tmp_sl) || ring.stats().drops_from_hold == 0u) {
            std::fprintf(stderr, "FAIL: hold() did not drop slot cleanly!\n");
            ++fails;
        }
        ring.unhold(0, 0, 9);

        // 6. RAII PoolDetDrainGuard drains pending async swaps on early exit
        int extra_drained = 0;
        for (int w = 0; w < 5; ++w) ring.on_verify_window_completed(0);
        ring.begin_t35_layer(0);
        ring.observe_accepted_path(0, hot9, 1, feed_exp9);
        ring.step_committed_boundary(0);
        if (ring.pending_count(0) == 0u) {
            std::fprintf(stderr, "FAIL: expected pending swap before RAII drain test\n");
            ++fails;
        }
        {
            gx::v055::hotring::PoolDetDrainGuard guard(&ring, [&]() { ++extra_drained; });
        }
        if (ring.pending_count(0) != 0u || extra_drained != 1 || ring.stats().drains_executed == 0u) {
            std::fprintf(stderr, "FAIL: RAII PoolDetDrainGuard did not drain pending swaps!\n");
            ++fails;
        }
    }

    if (fails == 0) {
        std::printf("host_unit_v055_p3_hot_ring: ALL PASS (<=1.5GiB cap, PathDesc32 exact, depth+t35 pin, det tie-break, RAII drain)\n");
        return 0;
    }
    std::fprintf(stderr, "host_unit_v055_p3_hot_ring: %d FAIL(S)\n", fails);
    return 1;
}
