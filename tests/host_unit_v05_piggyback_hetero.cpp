// tests/host_unit_v05_piggyback_hetero.cpp — Pure-CPU Host Unit Oracle for gfx11-engine v0.5.0 Track S4:
//   (a) SarathiTickPlanner (tau in {0, 128, 256, 512}, T_dec in {1..32}, ragged spec spans,
//       final vs non-final lm_head compaction map, ContBatchVisPrefillPlan 3D M-RoPE slicing,
//       ITL target yield clamping + forward-progress guarantee)
//   (b) POD-Attention split-CTA QSA CPU oracle vs independent FP64 attention reference
//       (cos >= 0.999999, max_abs < 1e-5 on BOTH decode and causal prefill slices across FP16/INT8,
//        dense/sparse, gated/ungated, GQA-8/GQA-12, TP=1/TP=2)
//   (c) HeteroMoEPartitioner + k_moe_uniq_hetero_v05 CPU mirror across T_hyb in {1, 8, 32, 256, 512}
//       (cnt >= 3 GPU promote, cnt <= 2 sidecar, VRAM cap spillover, TP=1 & TP=2 expert mapping,
//        HeteroMoE + AdaOffload roofline makespan verification)
//   (d) DualNvmeReadOnlyStriper: 2:1 weighted scheduling (~66.7% primary / ~33.3% secondary over
//       1,000 requests), strict 0-write-flag enforcement, bytes_written == 0, and dynamic
//       /sys/dev/block device-collision rejection (same-disk & OS-root rejection via mock resolver)
//
// Compile & run (strictly offline, pure host C++20, zero warnings, STRAY AVX-512 == 0):
//   g++ -O3 -std=c++20 -march=x86-64-v3 -Wall -Wextra -Werror -I src tests/host_unit_v05_piggyback_hetero.cpp -o /tmp/hu_v05_s4 && /tmp/hu_v05_s4

#define GX_HTTP_SERVER_MM_HOST_UNIT 1

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <map>
#include <numeric>
#include <queue>
#include <random>
#include <string>
#include <vector>

#include "kernels/hybrid_piggyback_v05.hip"
#include "serve/hetero_moe_batch_v05.hpp"
#include "serve/http_server.hpp"

namespace {

static int g_fails  = 0;
static int g_checks = 0;

#define CHECK(cond, fmt, ...)                                                                   \
    do {                                                                                        \
        ++g_checks;                                                                             \
        if (!(cond)) {                                                                          \
            std::fprintf(stderr, "FAIL [%s:%d]: " fmt "\n", __FILE__, __LINE__, ##__VA_ARGS__); \
            ++g_fails;                                                                          \
        }                                                                                       \
    } while (0)

// ===========================================================================
// (a) SarathiTickPlanner + lm_head compaction + 3D M-RoPE + ITL clamping
// ===========================================================================
static void test_sarathi_tick_planner() {
    // 1. Runtime toggle defaults & env parsing
    CHECK(gx::v05::v05_sarathi_default_tau<gx::Qwen4_35B_TP2_Spec>() == 256, "35B TP2 default tau=256");
    CHECK(gx::v05::v05_sarathi_default_tau<gx::Qwen4_35B_TP1_Spec>() == 256, "35B TP1 default tau=256");
    CHECK(gx::v05::v05_sarathi_default_tau<gx::QfnSpec>() == 128, "QFN default tau=128");
    CHECK(gx::v05::v05_sarathi_tau_from_str<gx::Qwen4_35B_TP2_Spec>(nullptr) == 256, "null -> default 256");
    CHECK(gx::v05::v05_sarathi_tau_from_str<gx::QfnSpec>("") == 128, "empty -> default 128");
    CHECK(gx::v05::v05_sarathi_tau_from_str<gx::Qwen4_35B_TP2_Spec>("0") == 0, "0 -> legacy off");
    CHECK(gx::v05::v05_sarathi_tau_from_str<gx::QfnSpec>("512") == 512, "512 override");
    CHECK(gx::v05::v05_sarathi_tau_from_str<gx::QfnSpec>("2048") == 512, "clamped to kMaxHybridTokens");
    CHECK(gx::v05::v05_sarathi_tau_from_str<gx::QfnSpec>("-16") == 0, "negative -> legacy off");
    // Exercise live std::getenv wrapper `v05_sarathi_tau<Spec>()`
    ::unsetenv("GX_V05_SARATHI_TAU");
    CHECK(gx::v05::v05_sarathi_tau<gx::Qwen4_35B_TP2_Spec>() == 256, "getenv unset -> 256 (35B)");
    CHECK(gx::v05::v05_sarathi_tau<gx::QfnSpec>() == 128, "getenv unset -> 128 (QFN)");
    ::setenv("GX_V05_SARATHI_TAU", "0", 1);
    CHECK(gx::v05::v05_sarathi_tau<gx::Qwen4_35B_TP2_Spec>() == 0, "getenv 0 -> legacy");
    ::setenv("GX_V05_SARATHI_TAU", "384", 1);
    CHECK(gx::v05::v05_sarathi_tau<gx::QfnSpec>() == 384, "getenv 384 -> 384");
    ::unsetenv("GX_V05_SARATHI_TAU");

    // 2. Sweep tau in {0, 128, 256, 512} x T_dec in {1..32} with ragged spec spans
    const int taus[4] = {0, 128, 256, 512};
    for (int tau : taus) {
        for (int target_tdec = 1; target_tdec <= 32; ++target_tdec) {
            std::vector<gx::v05::DecodeSlotInput> decs;
            int rem = target_tdec;
            int sid = 0;
            while (rem > 0) {
                const int span = std::min(rem, 1 + ((sid * 3 + target_tdec) % 5));
                gx::v05::DecodeSlotInput ds{};
                ds.slot_id     = sid;
                ds.pos0        = 100 + sid * 37;
                ds.span_len    = span;
                ds.mrope_delta = (sid % 2 == 0) ? 0 : (-12 * sid);
                decs.push_back(ds);
                rem -= span;
                ++sid;
            }

            // Non-final prefill chunk (pf_body = 2000, pf_done = 512)
            {
                gx::v05::SarathiTickInput in{};
                in.dec_slots = decs.data();
                in.n_dec     = static_cast<int32_t>(decs.size());
                in.pf_slot   = 33;
                in.pf_done   = 512;
                in.pf_body   = 2000;
                in.tau       = tau;

                const auto p = gx::v05::SarathiTickPlanner::plan(in);
                if (tau == 0) {
                    CHECK(!p.use_hybrid && p.legacy_fallback, "tau=0 legacy fallback");
                    CHECK(p.T_hyb == 0 && p.T_pf == 0 && p.n_lm == 0, "tau=0 produces empty hybrid plan");
                } else {
                    const int exp_tpf = std::min(2000 - 512, std::max(0, tau - target_tdec));
                    CHECK(p.use_hybrid && !p.legacy_fallback, "tau=%d hybrid active", tau);
                    CHECK(p.T_dec == target_tdec, "T_dec=%d got %d", target_tdec, p.T_dec);
                    CHECK(p.T_pf == exp_tpf, "T_pf=%d got %d (tau=%d, T_dec=%d)", exp_tpf, p.T_pf, tau, target_tdec);
                    CHECK(p.T_hyb == target_tdec + exp_tpf && p.T_hyb <= tau, "T_hyb <= tau");
                    CHECK(!p.pf_is_final, "non-final prefill chunk");
                    CHECK(p.n_lm == target_tdec, "non-final n_lm == T_dec (%d vs %d)", p.n_lm, target_tdec);
                    CHECK(p.dead_pf_lm_skipped == exp_tpf, "all %d dead pf lm rows skipped", exp_tpf);
                    for (int t = 0; t < target_tdec; ++t) {
                        CHECK(p.tok_is_pf[t] == 0u, "decode token flag at %d", t);
                        CHECK(p.lm_rows[t] == t, "lm_rows[%d] == %d", t, t);
                    }
                    for (int k = 0; k < exp_tpf; ++k) {
                        const int t = target_tdec + k;
                        CHECK(p.tok_is_pf[t] == 1u, "prefill token flag at %d", t);
                        CHECK(p.tok_slot[t] == 33, "prefill slot at %d", t);
                        CHECK(p.tok_pos[t] == 512 + k, "prefill pos at %d", t);
                    }
                }
            }

            // Final prefill chunk (pf_rem <= tau - target_tdec)
            if (tau > 0) {
                const int pf_rem = std::min(19, std::max(1, tau - target_tdec));
                gx::v05::SarathiTickInput in{};
                in.dec_slots = decs.data();
                in.n_dec     = static_cast<int32_t>(decs.size());
                in.pf_slot   = 41;
                in.pf_done   = 1000 - pf_rem;
                in.pf_body   = 1000;
                in.tau       = tau;

                const auto p = gx::v05::SarathiTickPlanner::plan(in);
                CHECK(p.pf_is_final, "final chunk detected (tau=%d, T_dec=%d)", tau, target_tdec);
                CHECK(p.pf_next_done == 1000, "pf_next_done reaches pf_body");
                CHECK(p.T_pf == pf_rem, "T_pf == pf_rem");
                CHECK(p.n_lm == target_tdec + 1, "final chunk adds exactly 1 lm_head row");
                CHECK(p.lm_rows[target_tdec] == p.T_hyb - 1, "final lm_row is T_hyb - 1");
                CHECK(p.dead_pf_lm_skipped == pf_rem - 1, "skips exactly T_pf - 1 dead pf rows");
            }
        }
    }

    // 3. lm_head row compaction CPU reference check (QfnSpec kD=10240 & 35B kD=8192)
    {
        const int T_hyb = 64;
        const int n_lm  = 5;
        const int32_t lm_rows[n_lm] = {0, 1, 2, 3, 63};
        std::vector<float> R_hyb(static_cast<size_t>(T_hyb) * gx::QfnSpec::kD);
        for (int t = 0; t < T_hyb; ++t) {
            for (int d = 0; d < gx::QfnSpec::kD; ++d) {
                R_hyb[static_cast<size_t>(t) * gx::QfnSpec::kD + static_cast<size_t>(d)] =
                    static_cast<float>(t * 100000 + d) * 1e-4f;
            }
        }
        std::vector<float> R_lm(static_cast<size_t>(n_lm) * gx::QfnSpec::kD, -1.0f);
        gx::v05::compact_lmhead_rows_cpu_ref<gx::QfnSpec>(R_hyb.data(), R_lm.data(), lm_rows, n_lm, T_hyb);
        for (int o = 0; o < n_lm; ++o) {
            const int src = lm_rows[o];
            for (int d = 0; d < gx::QfnSpec::kD; d += 127) {
                const float got = R_lm[static_cast<size_t>(o) * gx::QfnSpec::kD + static_cast<size_t>(d)];
                const float exp = R_hyb[static_cast<size_t>(src) * gx::QfnSpec::kD + static_cast<size_t>(d)];
                CHECK(got == exp, "compact row %d col %d mismatch", o, d);
            }
        }
    }

    // 4. Multimodal ContBatchVisPrefillPlan 3D M-RoPE slicing + g_mrope_dev decode isolation
    {
        // Construct a prompt with 2 images (4x6=24 tokens at tok_start=7; 5x3=15 tokens at tok_start=45)
        // total body = 90 tokens, tested across non-4-aligned pf_done boundaries!
        const int32_t pf_body = 90;
        std::vector<gx::vis::VisSpanKey> spans(2);
        spans[0] = gx::vis::VisSpanKey{7, 24, 4, 6, 0, 0x1111ULL, 0x2222ULL};
        spans[1] = gx::vis::VisSpanKey{45, 15, 5, 3, 24, 0x3333ULL, 0x4444ULL};

        gxsrv::ContBatchVisPrefillPlan vis_plan;
        vis_plan.init(pf_body, spans);
        CHECK(vis_plan.built && static_cast<int32_t>(vis_plan.pos3d_body.size()) == pf_body,
              "ContBatchVisPrefillPlan built");

        gx::vis::MropeDevState mrope_dev = gx::vis::make_default_mrope_dev_state();
        mrope_dev.slot_delta[0] = -18;  // Slot 0 previously saw an image
        mrope_dev.slot_delta[2] = 0;    // Slot 2 is text-only

        gx::v05::DecodeSlotInput decs[2]{};
        decs[0] = gx::v05::DecodeSlotInput{0, 140, 3, mrope_dev.slot_delta[0], gx::vis::kInactiveOpenGrp};
        decs[1] = gx::v05::DecodeSlotInput{2, 220, 2, mrope_dev.slot_delta[2], gx::vis::kInactiveOpenGrp};

        // Step through the entire multimodal prompt in odd non-4-aligned chunks (tau=22 -> T_pf=17!)
        int32_t pf_done = 0;
        int32_t chunks = 0;
        std::vector<float> dummy_emb(static_cast<size_t>(39) * gx::Qwen4_35B_TP2_Spec::kEmbd, 0.5f);
        while (pf_done < pf_body) {
            gx::v05::SarathiTickInput in{};
            in.dec_slots         = decs;
            in.n_dec             = 2;
            in.pf_slot           = 5;
            in.pf_done           = pf_done;
            in.pf_body           = pf_body;
            in.tau               = 22;  // T_dec=5 -> T_pf <= 17 (forces non-4-aligned pf_done!)
            in.pf_pos3d_body     = vis_plan.pos3d_body.data();
            in.pf_pos3d_body_len = static_cast<int32_t>(vis_plan.pos3d_body.size());

            const auto plan = gx::v05::SarathiTickPlanner::plan(in);
            bool chunk_imgs = false;
            const auto ref_view = vis_plan.make_chunk_view(
                pf_done, plan.T_pf, dummy_emb, gx::Qwen4_35B_TP2_Spec::kEmbd, spans, chunk_imgs);

            CHECK(plan.pf_has_mrope_pos3d, "chunk %d has mrope_pos3d", chunks);
            CHECK(plan.pf_pos3d_base == (pf_done & ~3), "base_al == pf_done & ~3 (%d vs %d)",
                  plan.pf_pos3d_base, pf_done & ~3);
            CHECK(plan.pf_pos3d_base == ref_view.pos3d_base, "matches ContBatchVisPrefillPlan pos3d_base");
            CHECK(plan.pf_n_pos3d == ref_view.n_pos3d, "matches ContBatchVisPrefillPlan n_pos3d");
            CHECK(plan.pf_pos3d == ref_view.pos3d, "matches ContBatchVisPrefillPlan pos3d pointer");

            // Verify decode rows honor g_mrope_dev.slot_delta[sid]
            for (int t = 0; t < plan.T_dec; ++t) {
                const int sid = plan.tok_slot[t];
                const int exp = plan.tok_pos[t] + mrope_dev.slot_delta[sid];
                for (int pair = 0; pair < 32; ++pair) {
                    CHECK(plan.resolve_mrope_coord(t, pair, &mrope_dev) == exp,
                          "decode M-RoPE mismatch t=%d pair=%d", t, pair);
                }
            }
            // Verify prefill rows match 3D M-RoPE (t, h, w) across all 32 NEOX pairs
            for (int k = 0; k < plan.T_pf; ++k) {
                const int t   = plan.T_dec + k;
                const int pos = pf_done + k;
                const gx::vis::MropePos3D exp_p = vis_plan.pos3d_body[static_cast<size_t>(pos)];
                const gx::vis::MropePos3D got_p = plan.resolve_mrope_pos(t, &mrope_dev);
                CHECK(got_p.t == exp_p.t && got_p.h == exp_p.h && got_p.w == exp_p.w,
                      "prefill 3D M-RoPE mismatch at pos=%d", pos);
                for (int pair = 0; pair < 32; ++pair) {
                    CHECK(plan.resolve_mrope_coord(t, pair, &mrope_dev) == gx::vis::mrope_coord(exp_p, pair),
                          "prefill mrope_coord mismatch pos=%d pair=%d", pos, pair);
                }
            }
            pf_done = plan.pf_next_done;
            ++chunks;
            CHECK(chunks <= 20, "bounded chunks");
        }
        CHECK(pf_done == pf_body && chunks == 6, "completed 90-tok prompt in 6 chunks (got %d)", chunks);
    }

    // 5. ITL target yield clamping + forward-progress guarantee
    {
        gx::v05::DecodeSlotInput ds{0, 500, 16, 0, gx::vis::kInactiveOpenGrp};
        gx::v05::SarathiTickInput in{};
        in.dec_slots      = &ds;
        in.n_dec          = 1;
        in.pf_slot        = 1;
        in.pf_done        = 0;
        in.pf_body        = 4096;
        in.tau            = 256;
        in.base_decode_ms = 4.0f;
        in.ema_ms_per_tok = 0.25f;
        in.min_pf_chunk   = 8;

        // Generous ITL target (100 ms -> budget 384 tok > tau=256): no clamp
        in.itl_target_ms = 100.0f;
        auto p_gen = gx::v05::SarathiTickPlanner::plan(in);
        CHECK(!p_gen.itl_clamped && p_gen.T_pf == 240, "generous ITL does not clamp (got %d)", p_gen.T_pf);

        // Tight ITL target (20 ms -> (20-4)/0.25 = 64 tok total -> 64 - 16 = 48 prefill tok)
        in.itl_target_ms = 20.0f;
        auto p_tight = gx::v05::SarathiTickPlanner::plan(in);
        CHECK(p_tight.itl_clamped && p_tight.T_pf == 48 && p_tight.T_hyb == 64,
              "tight ITL clamps T_pf to 48 (got %d)", p_tight.T_pf);

        // Ultra-tight ITL target (5 ms -> budget 4 tok < T_dec=16): guaranteed forward progress == min_pf_chunk (8)
        in.itl_target_ms = 5.0f;
        auto p_min = gx::v05::SarathiTickPlanner::plan(in);
        CHECK(p_min.itl_clamped && p_min.T_pf == 8 && p_min.T_hyb == 24,
              "ultra-tight ITL guarantees min_pf_chunk=8 (got %d)", p_min.T_pf);

        // Tail smaller than min_pf_chunk (pf_rem = 3): never overshoots pf_rem
        in.pf_done = 4093;
        auto p_tail = gx::v05::SarathiTickPlanner::plan(in);
        CHECK(p_tail.T_pf == 3 && p_tail.pf_is_final, "min_pf_chunk clamped to pf_rem=3");
    }
}

// ===========================================================================
// (b) POD-Attention Split-CTA CPU Oracle vs Independent FP64 Attention Ref
// ===========================================================================
template <typename Spec>
static void run_pod_attention_oracle_case(const char* label, int kv_mode, int dec_splits,
                                          int apply_gate, bool use_sparse, int interleave,
                                          uint32_t seed) {
    static constexpr int HD = Spec::kQsaHeadDim;
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(-0.6f, 0.6f);

    const int n_slots = 4;
    const int kv_cap  = 240;
    const int T_dec   = 5;   // 3 slots with ragged lengths (2, 1, 2)
    const int T_pf    = 19;  // Non-multiple of 4 & crosses pf_blk_rows=8 and kv_tile=64
    const int T_hyb   = T_dec + T_pf;

    std::vector<int32_t> tok_slot(static_cast<size_t>(T_hyb));
    std::vector<int32_t> tok_pos(static_cast<size_t>(T_hyb));
    // Decode tokens at [0..4] across slots 0, 1, 2 at varied KV lengths (including > 64 and > 128)
    tok_slot[0] = 0; tok_pos[0] = 18;
    tok_slot[1] = 0; tok_pos[1] = 19;
    tok_slot[2] = 1; tok_pos[2] = 77;
    tok_slot[3] = 2; tok_pos[3] = 149;
    tok_slot[4] = 2; tok_pos[4] = 150;
    // Prefill slice at [5..23] on slot 3 starting at pf_pos0 = 58 (crosses kv_tile=64 mid-chunk!)
    for (int k = 0; k < T_pf; ++k) {
        tok_slot[static_cast<size_t>(T_dec + k)] = 3;
        tok_pos[static_cast<size_t>(T_dec + k)]  = 58 + k;
    }

    // Allocate QG [T_hyb, Spec::kQsaQLoc]
    std::vector<float> qg(static_cast<size_t>(T_hyb) * static_cast<size_t>(Spec::kQsaQLoc));
    for (float& v : qg) v = dist(rng);

    // Allocate KV caches per slot in either FP16 or INT8 (4 scales per 256-dim)
    std::vector<std::vector<gx::v05::PodHalf>> kc_buf(n_slots), vc_buf(n_slots);
    std::vector<std::vector<int8_t>>           k8_buf(n_slots), v8_buf(n_slots);
    std::vector<std::vector<gx::v05::PodHalf>> ks_buf(n_slots), vs_buf(n_slots);
    std::vector<gx::v05::PodSlotKv>            slot_kv(n_slots);

    for (int s = 0; s < n_slots; ++s) {
        slot_kv[static_cast<size_t>(s)].kv_cap = kv_cap;
        const size_t n_cells = static_cast<size_t>(kv_cap) * static_cast<size_t>(Spec::kLocKvHeads);
        if (kv_mode == 0) {
            kc_buf[static_cast<size_t>(s)].resize(n_cells * HD);
            vc_buf[static_cast<size_t>(s)].resize(n_cells * HD);
            for (size_t i = 0; i < n_cells * HD; ++i) {
                kc_buf[static_cast<size_t>(s)][i] = gx::v05::v05_f32_to_pod_half(dist(rng));
                vc_buf[static_cast<size_t>(s)][i] = gx::v05::v05_f32_to_pod_half(dist(rng));
            }
            slot_kv[static_cast<size_t>(s)].kc = kc_buf[static_cast<size_t>(s)].data();
            slot_kv[static_cast<size_t>(s)].vc = vc_buf[static_cast<size_t>(s)].data();
        } else {
            k8_buf[static_cast<size_t>(s)].resize(n_cells * HD);
            v8_buf[static_cast<size_t>(s)].resize(n_cells * HD);
            ks_buf[static_cast<size_t>(s)].resize(n_cells * 4u);
            vs_buf[static_cast<size_t>(s)].resize(n_cells * 4u);
            for (size_t c = 0; c < n_cells; ++c) {
                for (int g = 0; g < 4; ++g) {
                    float raw_k[64], raw_v[64];
                    float amax_k = 1e-6f, amax_v = 1e-6f;
                    for (int i = 0; i < 64; ++i) {
                        raw_k[i] = dist(rng);
                        raw_v[i] = dist(rng);
                        amax_k = std::max(amax_k, std::fabs(raw_k[i]));
                        amax_v = std::max(amax_v, std::fabs(raw_v[i]));
                    }
                    const float sk = amax_k / 127.0f;
                    const float sv = amax_v / 127.0f;
                    ks_buf[static_cast<size_t>(s)][c * 4u + static_cast<size_t>(g)] = gx::v05::v05_f32_to_pod_half(sk);
                    vs_buf[static_cast<size_t>(s)][c * 4u + static_cast<size_t>(g)] = gx::v05::v05_f32_to_pod_half(sv);
                    for (int i = 0; i < 64; ++i) {
                        const int qk = std::clamp<int>(static_cast<int>(std::llround(raw_k[i] / sk)), -127, 127);
                        const int qv = std::clamp<int>(static_cast<int>(std::llround(raw_v[i] / sv)), -127, 127);
                        k8_buf[static_cast<size_t>(s)][c * HD + static_cast<size_t>(g * 64 + i)] = static_cast<int8_t>(qk);
                        v8_buf[static_cast<size_t>(s)][c * HD + static_cast<size_t>(g * 64 + i)] = static_cast<int8_t>(qv);
                    }
                }
            }
            slot_kv[static_cast<size_t>(s)].k8 = k8_buf[static_cast<size_t>(s)].data();
            slot_kv[static_cast<size_t>(s)].v8 = v8_buf[static_cast<size_t>(s)].data();
            slot_kv[static_cast<size_t>(s)].ks = ks_buf[static_cast<size_t>(s)].data();
            slot_kv[static_cast<size_t>(s)].vs = vs_buf[static_cast<size_t>(s)].data();
        }
    }

    // Optional sparse selection lists
    const int sel_stride = 96;
    std::vector<int32_t> sel_base;
    std::vector<int32_t> nsel_t;
    if (use_sparse) {
        sel_base.assign(static_cast<size_t>(T_hyb) * static_cast<size_t>(sel_stride), 0);
        nsel_t.assign(static_cast<size_t>(T_hyb), -1);
        for (int t = 0; t < T_hyb; ++t) {
            if (tok_pos[static_cast<size_t>(t)] >= 65) {
                // Select an unsorted sparse subset of <= 70 valid cells
                const int nsel = std::min(70, tok_pos[static_cast<size_t>(t)] + 1);
                nsel_t[static_cast<size_t>(t)] = nsel;
                for (int i = 0; i < nsel; ++i) {
                    sel_base[static_cast<size_t>(t) * static_cast<size_t>(sel_stride) + static_cast<size_t>(i)] =
                        (tok_pos[static_cast<size_t>(t)] - i);
                }
            }
        }
    }

    const int pf_blk_rows = 8;
    const int n_dec_blks  = T_dec * dec_splits;
    const int n_pf_blks   = (T_pf + pf_blk_rows - 1) / pf_blk_rows;

    std::vector<float> dec_part(
        static_cast<size_t>(T_dec) * static_cast<size_t>(Spec::kLocQHeads) *
            static_cast<size_t>(dec_splits) * static_cast<size_t>(2 + HD),
        0.0f);
    std::vector<float> attn_got(static_cast<size_t>(T_hyb) * static_cast<size_t>(Spec::kQsaOutKLoc), 0.0f);

    gx::v05::PodQsaDesc desc{};
    desc.qg_t           = qg.data();
    desc.slot_kv        = slot_kv.data();
    desc.tok_slot       = tok_slot.data();
    desc.tok_pos        = tok_pos.data();
    desc.sel_base       = use_sparse ? sel_base.data() : nullptr;
    desc.nsel_t         = use_sparse ? nsel_t.data() : nullptr;
    desc.dec_part       = dec_part.data();
    desc.attn_o         = attn_got.data();
    desc.T_dec          = T_dec;
    desc.T_pf           = T_pf;
    desc.dec_splits     = dec_splits;
    desc.n_dec_blks     = n_dec_blks;
    desc.pf_blk_rows    = pf_blk_rows;
    desc.n_pf_blks      = n_pf_blks;
    desc.kv_mode        = kv_mode;
    desc.sel_stride     = sel_stride;
    desc.apply_gate     = apply_gate;
    desc.interleave_cta = interleave;

    gx::v05::pod_qsa_split_dispatch_cpu_ref<Spec>(desc);

    // Independent FP64 reference attention oracle
    auto load_kv_f64 = [&](int sid, bool is_v, int kvh, int cell, int dim) -> double {
        const auto& kv = slot_kv[static_cast<size_t>(sid)];
        if (kv_mode == 0) {
            const gx::v05::PodHalf* base = is_v ? kv.vc : kv.kc;
            const size_t idx = (static_cast<size_t>(kvh) * static_cast<size_t>(kv.kv_cap) +
                                static_cast<size_t>(cell)) *
                                   static_cast<size_t>(HD) +
                               static_cast<size_t>(dim);
            return static_cast<double>(gx::v05::v05_pod_half_to_f32(base[idx]));
        }
        const int8_t*           qptr = is_v ? kv.v8 : kv.k8;
        const gx::v05::PodHalf* sptr = is_v ? kv.vs : kv.ks;
        const size_t c_off =
            static_cast<size_t>(cell) * static_cast<size_t>(Spec::kLocKvHeads) +
            static_cast<size_t>(kvh);
        const double sc = static_cast<double>(
            gx::v05::v05_pod_half_to_f32(sptr[c_off * 4u + static_cast<size_t>(dim >> 6)]));
        return sc * static_cast<double>(qptr[c_off * static_cast<size_t>(HD) + static_cast<size_t>(dim)]);
    };

    double dec_dot = 0.0, dec_na = 0.0, dec_nb = 0.0, dec_max_abs = 0.0;
    double pf_dot  = 0.0, pf_na  = 0.0, pf_nb  = 0.0, pf_max_abs  = 0.0;

    for (int t = 0; t < T_hyb; ++t) {
        const int  sid    = tok_slot[static_cast<size_t>(t)];
        const int  nsel   = use_sparse ? nsel_t[static_cast<size_t>(t)] : -1;
        const bool sparse = (nsel > 0);
        const int  n      = sparse ? nsel : (tok_pos[static_cast<size_t>(t)] + 1);
        for (int qh = 0; qh < Spec::kLocQHeads; ++qh) {
            const int    kvh = (Spec::kLocKvHeads == 1) ? 0 : (qh / Spec::kGqaRatio);
            const float* qv  = qg.data() + static_cast<size_t>(t) * static_cast<size_t>(Spec::kQsaQLoc) +
                              static_cast<size_t>(qh) * static_cast<size_t>(2 * HD);
            std::vector<double> scores(static_cast<size_t>(n));
            double mx = -1e300;
            for (int c = 0; c < n; ++c) {
                const int cell = sparse
                                     ? sel_base[static_cast<size_t>(t) * static_cast<size_t>(sel_stride) +
                                                static_cast<size_t>(c)]
                                     : c;
                double s = 0.0;
                for (int d = 0; d < HD; ++d) {
                    s += static_cast<double>(qv[d]) * load_kv_f64(sid, false, kvh, cell, d);
                }
                scores[static_cast<size_t>(c)] = s * 0.0625;
                if (scores[static_cast<size_t>(c)] > mx) mx = scores[static_cast<size_t>(c)];
            }
            double denom = 0.0;
            for (int c = 0; c < n; ++c) {
                scores[static_cast<size_t>(c)] = std::exp(scores[static_cast<size_t>(c)] - mx);
                denom += scores[static_cast<size_t>(c)];
            }
            const float* got = attn_got.data() +
                               static_cast<size_t>(t) * static_cast<size_t>(Spec::kQsaOutKLoc) +
                               static_cast<size_t>(qh) * static_cast<size_t>(HD);
            for (int d = 0; d < HD; ++d) {
                double acc = 0.0;
                for (int c = 0; c < n; ++c) {
                    const int cell = sparse
                                         ? sel_base[static_cast<size_t>(t) * static_cast<size_t>(sel_stride) +
                                                    static_cast<size_t>(c)]
                                         : c;
                    acc += scores[static_cast<size_t>(c)] * load_kv_f64(sid, true, kvh, cell, d);
                }
                double ref = acc / denom;
                if (apply_gate) {
                    ref *= 1.0 / (1.0 + std::exp(-static_cast<double>(qv[HD + d])));
                }
                const double g   = static_cast<double>(got[d]);
                const double err = std::fabs(g - ref);
                if (t < T_dec) {
                    dec_dot += g * ref;
                    dec_na += g * g;
                    dec_nb += ref * ref;
                    if (err > dec_max_abs) dec_max_abs = err;
                } else {
                    pf_dot += g * ref;
                    pf_na += g * g;
                    pf_nb += ref * ref;
                    if (err > pf_max_abs) pf_max_abs = err;
                }
            }
        }
    }

    const double dec_cos = dec_dot / std::sqrt(dec_na * dec_nb);
    const double pf_cos  = pf_dot / std::sqrt(pf_na * pf_nb);
    CHECK(dec_cos >= 0.999999 && dec_max_abs < 1e-5,
          "POD decode [%s]: cos=%.9f max_abs=%.3e", label, dec_cos, dec_max_abs);
    CHECK(pf_cos >= 0.999999 && pf_max_abs < 1e-5,
          "POD prefill [%s]: cos=%.9f max_abs=%.3e", label, pf_cos, pf_max_abs);
}

static void test_pod_attention_oracle() {
    // 1. Exhaustive bijection proof for pod_map_cta_v05 across 0..17 x 0..17
    for (int interleave = 0; interleave <= 1; ++interleave) {
        for (int nd = 0; nd <= 17; ++nd) {
            for (int np = 0; np <= 17; ++np) {
                std::vector<int> dec_seen(static_cast<size_t>(nd), 0);
                std::vector<int> pf_seen(static_cast<size_t>(np), 0);
                const int tot = nd + np;
                for (int bx = 0; bx < tot; ++bx) {
                    bool is_pf = false;
                    int  sub   = -1;
                    gx::v05::pod_map_cta_v05(bx, nd, np, interleave, is_pf, sub);
                    if (!is_pf) {
                        CHECK(sub >= 0 && sub < nd, "dec sub OOB");
                        dec_seen[static_cast<size_t>(sub)]++;
                    } else {
                        CHECK(sub >= 0 && sub < np, "pf sub OOB");
                        pf_seen[static_cast<size_t>(sub)]++;
                    }
                }
                for (int i = 0; i < nd; ++i) CHECK(dec_seen[static_cast<size_t>(i)] == 1, "dec %d seen once", i);
                for (int i = 0; i < np; ++i) CHECK(pf_seen[static_cast<size_t>(i)] == 1, "pf %d seen once", i);
            }
        }
    }

    // 2. Full FP64 parity sweep across specs, KV modes, splits, dense/sparse, gate on/off
    run_pod_attention_oracle_case<gx::Qwen4_35B_TP2_Spec>("35B-TP2-fp16-s8-gate", 0, 8, 1, false, 1, 101u);
    run_pod_attention_oracle_case<gx::Qwen4_35B_TP1_Spec>("35B-TP1-i8-s4-gate",   1, 4, 1, false, 1, 202u);
    run_pod_attention_oracle_case<gx::QfnSpec>           ("QFN-TP2-i8-s8-sparse", 1, 8, 1, true,  1, 303u);
    run_pod_attention_oracle_case<gx::QfnSpec>           ("QFN-TP2-fp16-s1-raw",  0, 1, 0, false, 0, 404u);
}

// ===========================================================================
// (c) HeteroMoEPartitioner & Arbitrary-Width TP-Safe k_moe_uniq_hetero_v05
// ===========================================================================
template <typename Spec>
static void test_hetero_moe_for_spec(const char* tag) {
    gx::v05::HeteroMoEPartitioner part;

    // 1. Verify TP=1 vs TP=2 local-expert mapping (zero hardcoded `>> 1`!)
    for (int ge = 0; ge < Spec::kNExperts; ++ge) {
        const int expected_li = (Spec::kTP > 1) ? (ge >> 1) : ge;
        CHECK(gx::v05::tp_local_expert_v05<Spec>(ge) == expected_li,
              "%s tp_local_expert_v05(%d) == %d", tag, ge, expected_li);
        CHECK(gx::v05::tp_local_expert_runtime(ge, Spec::kTP) == expected_li,
              "%s tp_local_expert_runtime(%d) == %d", tag, ge, expected_li);
    }

    // 2. Sweep T_hyb in {1, 8, 32, 256, 512} comparing GPU kernel CPU mirror vs HeteroMoEPartitioner
    const int T_list[5] = {1, 8, 32, 256, 512};
    std::mt19937 rng(0x5A4C100u + static_cast<uint32_t>(Spec::kLocExp));

    // Mark first 35% of local experts as Tier-1 GPU resident, rest cold
    std::vector<int32_t> ex_loc(Spec::kLocExp);
    const int n_res_exp = (Spec::kLocExp * 35) / 100;
    for (int li = 0; li < Spec::kLocExp; ++li) {
        ex_loc[static_cast<size_t>(li)] = (li < n_res_exp) ? li : -1;
    }

    for (int T_hyb : T_list) {
        std::vector<int32_t> local_e(static_cast<size_t>(T_hyb) * Spec::kTopK, 0);
        std::vector<int32_t> nl(static_cast<size_t>(T_hyb), 0);
        // Zipf-like skewed expert picks: ensure mix of cnt==1, cnt==2, cnt>=3 cold experts
        for (int t = 0; t < T_hyb; ++t) {
            int n_loc = 0;
            std::vector<int> used;
            for (int k = 0; k < Spec::kTopK; ++k) {
                int li = 0;
                if (k == 0) {
                    li = n_res_exp + (t % 4);  // Hot cold experts -> high cnt at T >= 8
                } else if (k == 1) {
                    li = (t * 7 + k * 13) % n_res_exp;  // Resident
                } else if (k == 2 && T_hyb >= 8) {
                    // Controlled tail singletons/pairs
                    li = std::min(Spec::kLocExp - 1, n_res_exp + 4 + ((t / 2) % (Spec::kLocExp - n_res_exp - 4)));
                } else {
                    li = static_cast<int>(rng() % static_cast<uint32_t>(Spec::kLocExp));
                }
                if (std::find(used.begin(), used.end(), li) != used.end()) continue;
                used.push_back(li);
                // Encode global expert ID for rank 0: TP=2 -> 2*li, TP=1 -> li
                const int ge = (Spec::kTP > 1) ? (li << 1) : li;
                local_e[static_cast<size_t>(t) * Spec::kTopK + static_cast<size_t>(n_loc)] = ge;
                ++n_loc;
            }
            nl[static_cast<size_t>(t)] = n_loc;
        }

        const int promote_cap = 16;  // Tight staging cap to force spillover at T_hyb = 256, 512!
        const int min_tok     = gx::v05::kDefaultHeteroGpuMinTok;  // 3

        std::vector<int32_t>  uniq_li(Spec::kLocExp, -1);
        std::vector<int32_t>  uniq_cnt(Spec::kLocExp, 0);
        std::vector<uint8_t>  uniq_is_cold(Spec::kLocExp, 0);
        std::vector<uint8_t>  uniq_route(Spec::kLocExp, 0);
        std::vector<uint64_t> uniq_mask(static_cast<size_t>(Spec::kLocExp) * gx::v05::kHybridMaskWords, 0ULL);
        int32_t               ucount = 0;

        gx::v05::moe_uniq_hetero_cpu_ref<Spec>(
            local_e.data(), nl.data(), T_hyb, ex_loc.data(),
            min_tok, promote_cap, /*sidecar_avail=*/1,
            uniq_li.data(), uniq_cnt.data(), uniq_is_cold.data(),
            uniq_route.data(), uniq_mask.data(), &ucount);

        // Build HeteroMoELayerDemand from the exact unique-expert counts
        gx::v05::HeteroMoELayerDemand dem{};
        dem.T_hyb               = T_hyb;
        dem.tp_size             = Spec::kTP;
        dem.quant_type          = 12u;  // Q4_K
        dem.expert_bytes        = static_cast<uint64_t>(Spec::kExpertBytesQ2);
        dem.t4_vram_staging_cap = promote_cap;
        dem.hetero_min_tok      = min_tok;
        dem.hetero_enabled      = true;
        dem.sidecar_cpu_avail   = true;
        dem.p2p_uc_active       = true;
        dem.policy              = gx::v05::HeteroPolicyMode::kThresholdCap;
        dem.experts.resize(static_cast<size_t>(ucount));

        int total_tok_hits = 0;
        for (int i = 0; i < ucount; ++i) {
            // Verify 512-bit token mask popcount == uniq_cnt[i]
            int pop = 0;
            for (int w = 0; w < gx::v05::kHybridMaskWords; ++w) {
                pop += __builtin_popcountll(
                    uniq_mask[static_cast<size_t>(i) * gx::v05::kHybridMaskWords + static_cast<size_t>(w)]);
            }
            CHECK(pop == uniq_cnt[static_cast<size_t>(i)],
                  "%s T=%d mask popcount %d != cnt %d", tag, T_hyb, pop, uniq_cnt[static_cast<size_t>(i)]);
            total_tok_hits += uniq_cnt[static_cast<size_t>(i)];

            gx::v05::HeteroExpertInput e{};
            e.local_exp       = uniq_li[static_cast<size_t>(i)];
            e.tok_cnt         = uniq_cnt[static_cast<size_t>(i)];
            e.is_gpu_resident = (uniq_is_cold[static_cast<size_t>(i)] == 0u);
            dem.experts[static_cast<size_t>(i)] = e;
        }
        int sum_nl = 0;
        for (int t = 0; t < T_hyb; ++t) sum_nl += nl[static_cast<size_t>(t)];
        CHECK(total_tok_hits == sum_nl, "%s T=%d total hits match sum(nl)", tag, T_hyb);

        const auto plan = part.partition_layer(dem);
        CHECK(plan.n_gpu_promote <= promote_cap, "%s T=%d promoted %d <= cap %d",
              tag, T_hyb, plan.n_gpu_promote, promote_cap);

        // 100% agreement between device kernel route_class and host HeteroMoEPartitioner!
        for (int i = 0; i < ucount; ++i) {
            CHECK(static_cast<uint8_t>(plan.route[static_cast<size_t>(i)]) == uniq_route[static_cast<size_t>(i)],
                  "%s T=%d u=%d route mismatch (host=%u dev=%u cnt=%d cold=%u)",
                  tag, T_hyb, i,
                  static_cast<unsigned>(plan.route[static_cast<size_t>(i)]),
                  static_cast<unsigned>(uniq_route[static_cast<size_t>(i)]),
                  uniq_cnt[static_cast<size_t>(i)],
                  static_cast<unsigned>(uniq_is_cold[static_cast<size_t>(i)]));
            if (!dem.experts[static_cast<size_t>(i)].is_gpu_resident) {
                if (dem.experts[static_cast<size_t>(i)].tok_cnt < min_tok) {
                    CHECK(plan.route[static_cast<size_t>(i)] == gx::v05::kRouteAsyncSidecar,
                          "%s T=%d cnt=%d < %d MUST go sidecar", tag, T_hyb,
                          dem.experts[static_cast<size_t>(i)].tok_cnt, min_tok);
                }
            } else {
                CHECK(plan.route[static_cast<size_t>(i)] == gx::v05::kRouteGpuResident,
                      "%s T=%d resident MUST stay GPU resident", tag, T_hyb);
            }
        }

        // At T_hyb == 1, every expert has cnt == 1 < 3 -> 0 promoted, all cold go sidecar!
        if (T_hyb == 1) {
            CHECK(plan.n_gpu_promote == 0 && plan.n_async_sidecar == plan.n_cold_total,
                  "%s T=1: all cold experts route to sidecar", tag);
        }
        // At T_hyb >= 256, verify staging cap spillover & roofline speedup vs all-sidecar
        if (T_hyb >= 256) {
            CHECK(plan.n_gpu_promote == promote_cap, "%s T=%d fills staging cap %d (got %d)",
                  tag, T_hyb, promote_cap, plan.n_gpu_promote);
            CHECK(plan.n_staging_overflow > 0, "%s T=%d records staging overflow (%d)",
                  tag, T_hyb, plan.n_staging_overflow);
            // Verify promoted experts have cnt >= every overflowed sidecar expert
            int min_prom_cnt = 1 << 30;
            for (int idx : plan.promote_indices) {
                min_prom_cnt = std::min(min_prom_cnt, dem.experts[static_cast<size_t>(idx)].tok_cnt);
            }
            for (int idx : plan.sidecar_indices) {
                CHECK(dem.experts[static_cast<size_t>(idx)].tok_cnt <= min_prom_cnt,
                      "%s T=%d sidecar cnt %d > min promoted cnt %d",
                      tag, T_hyb, dem.experts[static_cast<size_t>(idx)].tok_cnt, min_prom_cnt);
            }
            CHECK(plan.selected_roofline.makespan_us > 0.0 &&
                      plan.roofline_opt.makespan_us <= plan.all_sidecar_ref.makespan_us + 1e-6,
                  "%s T=%d roofline opt <= all_sidecar", tag, T_hyb);

            // Verify dual-NVMe striping cuts transfer time on TP=2 (25 GB/s PCIe > 14 GB/s single NVMe)
            // and stays cleanly bounded by single-card PCIe 4.0 x8 (12.5 GB/s) on TP=1!
            auto dem_dual = dem;
            dem_dual.dual_nvme_active = true;
            const auto plan_dual = part.partition_layer(dem_dual);
            if constexpr (Spec::kTP > 1) {
                CHECK(plan_dual.selected_roofline.t_xfer_us < plan.selected_roofline.t_xfer_us,
                      "%s T=%d dual-NVMe reduces t_xfer_us (%.1f < %.1f)",
                      tag, T_hyb, plan_dual.selected_roofline.t_xfer_us, plan.selected_roofline.t_xfer_us);
            } else {
                CHECK(plan_dual.selected_roofline.t_xfer_us <= plan.selected_roofline.t_xfer_us + 1e-9,
                      "%s T=%d TP=1 PCIe-x8 ceiling preserves t_xfer_us (%.1f <= %.1f)",
                      tag, T_hyb, plan_dual.selected_roofline.t_xfer_us, plan.selected_roofline.t_xfer_us);
            }
        }
    }
}

static void test_hetero_moe_partitioner() {
    // Env toggle defaults & parsing
    CHECK(gx::v05::v05_hetero_moe_enabled_from_str(nullptr), "GX_V05_HETERO_MOE default true");
    CHECK(!gx::v05::v05_hetero_moe_enabled_from_str("0"), "GX_V05_HETERO_MOE=0 false");
    CHECK(gx::v05::v05_hetero_min_tok_from_str(nullptr) == 3, "GX_V05_HETERO_MIN_TOK default 3");
    CHECK(gx::v05::v05_hetero_min_tok_from_str("4") == 4, "GX_V05_HETERO_MIN_TOK=4");

    test_hetero_moe_for_spec<gx::QfnSpec>("QFN-TP2");
    test_hetero_moe_for_spec<gx::Qwen4_35B_TP2_Spec>("35B-TP2");
    test_hetero_moe_for_spec<gx::Qwen4_35B_TP1_Spec>("35B-TP1");

    // Verify T4VramCache hit stays kRouteGpuResident (0 staging consumed) and GX_V05_HETERO_MOE=0 disables promote
    gx::v05::HeteroMoEPartitioner part;
    gx::v05::HeteroMoELayerDemand dem{};
    dem.T_hyb               = 32;
    dem.tp_size             = 2;
    dem.t4_vram_staging_cap = 2;
    dem.hetero_min_tok      = 3;
    dem.experts = {
        {10, 0, 12, false, true,  false},  // Already in T4VramCache -> resident (0 staging!)
        {11, 1, 10, false, false, false},  // Cold cnt=10 -> promote #1
        {12, 2,  5, false, false, false},  // Cold cnt=5  -> promote #2
        {13, 3,  4, false, false, false},  // Cold cnt=4  -> staging overflow -> sidecar
        {14, 4,  2, false, false, false},  // Cold cnt=2  -> tail miss -> sidecar
        {15, 5,  1, false, false, false},  // Cold cnt=1  -> singleton -> sidecar
    };
    const auto p_on = part.partition_layer(dem);
    CHECK(p_on.n_t4_vram_hits == 1 && p_on.route[0] == gx::v05::kRouteGpuResident, "T4VramCache hit stays resident");
    CHECK(p_on.route[1] == gx::v05::kRouteGpuPromote && p_on.route[2] == gx::v05::kRouteGpuPromote, "top 2 promoted");
    CHECK(p_on.route[3] == gx::v05::kRouteAsyncSidecar && p_on.n_staging_overflow == 1, "overflow to sidecar");
    CHECK(p_on.route[4] == gx::v05::kRouteAsyncSidecar && p_on.route[5] == gx::v05::kRouteAsyncSidecar, "cnt<=2 sidecar");

    dem.hetero_enabled = false;
    const auto p_off = part.partition_layer(dem);
    CHECK(p_off.n_gpu_promote == 0 && p_off.n_async_sidecar == 5, "hetero_enabled=false keeps all cold on sidecar");
}

// ===========================================================================
// (d) DualNvmeReadOnlyStriper: Read-Only Flags, Dynamic Device Rejection, 2:1 Striping
// ===========================================================================
static gx::v05::BlockDeviceInfo make_mock_dev(uint64_t dev_id, uint32_t maj, uint32_t min,
                                              const char* node, const char* disk) {
    gx::v05::BlockDeviceInfo b{};
    b.ok         = true;
    b.dev_id     = dev_id;
    b.maj        = maj;
    b.min        = min;
    b.sys_node   = node;
    b.whole_disk = disk;
    return b;
}

static void test_dual_nvme_readonly_striper() {
    using Striper = gx::v05::DualNvmeReadOnlyStriper;

    // 1. Strict 0-write-flag compile-time & runtime enforcement
    CHECK(Striper::kSecondaryOpenFlags == (O_RDONLY | O_DIRECT), "kSecondaryOpenFlags == O_RDONLY | O_DIRECT");
    CHECK(Striper::bytes_written() == 0ULL, "bytes_written permanently 0");
    {
        std::string err;
        CHECK(Striper::validate_readonly_open_flags(O_RDONLY | O_DIRECT, err), "O_RDONLY|O_DIRECT valid");
        CHECK(!Striper::validate_readonly_open_flags(O_WRONLY | O_DIRECT, err), "reject O_WRONLY");
        CHECK(!Striper::validate_readonly_open_flags(O_RDWR   | O_DIRECT, err), "reject O_RDWR");
        CHECK(!Striper::validate_readonly_open_flags(O_RDONLY | O_CREAT | O_DIRECT, err), "reject O_CREAT");
        CHECK(!Striper::validate_readonly_open_flags(O_RDONLY | O_TRUNC | O_DIRECT, err), "reject O_TRUNC");
        CHECK(!Striper::validate_readonly_open_flags(O_RDONLY | O_APPEND | O_DIRECT, err), "reject O_APPEND");
        CHECK(!Striper::validate_readonly_open_flags(O_RDONLY, err), "reject missing O_DIRECT");
    }

    // 2. Dynamic /sys/dev/block device-collision rejection via injectable mock resolver
    {
        std::map<std::string, gx::v05::BlockDeviceInfo> topo = {
            {"/",                 make_mock_dev(0x101, 259, 1, "/sys/devices/pci0/nvme2/nvme2n1/nvme2n1p1", "/sys/devices/pci0/nvme2/nvme2n1")},
            {"/boot",             make_mock_dev(0x102, 259, 2, "/sys/devices/pci0/nvme2/nvme2n1/nvme2n1p2", "/sys/devices/pci0/nvme2/nvme2n1")},
            {"/boot/efi",         make_mock_dev(0x103, 259, 3, "/sys/devices/pci0/nvme2/nvme2n1/nvme2n1p3", "/sys/devices/pci0/nvme2/nvme2n1")},
            {"/mnt/gen5/exp.bin", make_mock_dev(0x201, 259, 4, "/sys/devices/pci1/nvme0/nvme0n1/nvme0n1p1", "/sys/devices/pci1/nvme0/nvme0n1")},
            {"/mnt/gen5/p2.bin",  make_mock_dev(0x202, 259, 5, "/sys/devices/pci1/nvme0/nvme0n1/nvme0n1p2", "/sys/devices/pci1/nvme0/nvme0n1")},
            {"/mnt/gen4/exp.bin", make_mock_dev(0x301, 259, 6, "/sys/devices/pci2/nvme1/nvme1n1/nvme1n1p1", "/sys/devices/pci2/nvme1/nvme1n1")},
            {"/var/os/exp.bin",   make_mock_dev(0x104, 259, 7, "/sys/devices/pci0/nvme2/nvme2n1/nvme2n1p4", "/sys/devices/pci0/nvme2/nvme2n1")},
        };
        auto resolver = [&](const std::string& p) -> gx::v05::BlockDeviceInfo {
            auto it = topo.find(p);
            return (it != topo.end()) ? it->second : gx::v05::BlockDeviceInfo{};
        };

        Striper st;
        std::string err;

        // Default disabled (nullptr): clean single-drive fallback
        CHECK(!st.configure_with_resolver("/mnt/gen5/exp.bin", nullptr, resolver, err), "nullptr disables secondary");
        CHECK(!st.secondary_active(), "secondary inactive on nullptr");
        CHECK(st.acquire_drive(1048576ULL) == gx::v05::NvmeDriveTarget::kPrimary, "fallback routes to primary");
        st.release_drive(gx::v05::NvmeDriveTarget::kPrimary, 1048576ULL);

        // Same physical whole-disk as primary (different partition nvme0n1p2 vs nvme0n1p1) -> REJECTED!
        CHECK(!st.configure_with_resolver("/mnt/gen5/exp.bin", "/mnt/gen5/p2.bin", resolver, err),
              "reject same whole-disk as primary");
        CHECK(err.find("same physical whole-disk") != std::string::npos, "err explains same-disk rejection: %s", err.c_str());

        // Same physical whole-disk as OS root `/` (nvme2n1p4 vs nvme2n1p1) -> REJECTED!
        CHECK(!st.configure_with_resolver("/mnt/gen5/exp.bin", "/var/os/exp.bin", resolver, err),
              "reject OS root whole-disk");
        CHECK(err.find("OS root whole-disk") != std::string::npos, "err explains OS-root rejection: %s", err.c_str());

        // Unmounted secondary -> REJECTED, clean single-drive fallback
        CHECK(!st.configure_with_resolver("/mnt/gen5/exp.bin", "/mnt/unmounted/exp.bin", resolver, err),
              "reject unmounted secondary");
        CHECK(!st.secondary_active(), "unmounted keeps single-drive fallback");

        // Traversal '..' -> REJECTED!
        CHECK(!st.configure_with_resolver("/mnt/gen5/exp.bin", "/mnt/gen4/../gen4/exp.bin", resolver, err),
              "reject '..' traversal");

        // Forbidden write flag -> REJECTED even on valid distinct disk!
        CHECK(!st.configure_with_resolver("/mnt/gen5/exp.bin", "/mnt/gen4/exp.bin", resolver, err,
                                          O_RDWR | O_DIRECT),
              "reject O_RDWR even on valid secondary disk");

        // Swapped PCIe enumeration (GUARDRAILS §2.3: `/` on nvme0n1, primary on nvme1n1, secondary on nvme2n1) -> ACCEPTED!
        std::map<std::string, gx::v05::BlockDeviceInfo> swapped = {
            {"/",                make_mock_dev(0x901, 259, 1, "/sys/devices/pci0/nvme0/nvme0n1/nvme0n1p1", "/sys/devices/pci0/nvme0/nvme0n1")},
            {"/mnt/pri/exp.bin", make_mock_dev(0x902, 259, 2, "/sys/devices/pci1/nvme1/nvme1n1/nvme1n1p1", "/sys/devices/pci1/nvme1/nvme1n1")},
            {"/mnt/sec/exp.bin", make_mock_dev(0x903, 259, 3, "/sys/devices/pci2/nvme2/nvme2n1/nvme2n1p1", "/sys/devices/pci2/nvme2/nvme2n1")},
        };
        auto swap_res = [&](const std::string& p) -> gx::v05::BlockDeviceInfo {
            auto it = swapped.find(p);
            return (it != swapped.end()) ? it->second : gx::v05::BlockDeviceInfo{};
        };
        CHECK(st.configure_with_resolver("/mnt/pri/exp.bin", "/mnt/sec/exp.bin", swap_res, err),
              "swapped enumeration accepted dynamically (%s)", err.c_str());
        CHECK(st.secondary_active(), "secondary active on distinct swapped disks");

        // Valid primary (nvme0n1) + secondary (nvme1n1) + root (nvme2n1) -> ACCEPTED!
        CHECK(st.configure_with_resolver("/mnt/gen5/exp.bin", "/mnt/gen4/exp.bin", resolver, err),
              "valid distinct dual-NVMe accepted (%s)", err.c_str());
        CHECK(st.secondary_active(), "secondary active");

        // 3. 2:1 Weighted Least-Inflight Queue-Depth Striping over 1,000 requests
        st.reset_counters();
        const uint64_t kExpBytes = 1384448ULL;  // 4 KiB-aligned QFN expert
        // Deterministic tie-break: first request (0 == 0) MUST select primary
        const auto first = st.acquire_drive(kExpBytes);
        CHECK(first == gx::v05::NvmeDriveTarget::kPrimary, "tie-break selects primary");
        for (int i = 1; i < 1000; ++i) {
            (void)st.acquire_drive(kExpBytes);
        }
        const auto s_batch = st.stats();
        CHECK(s_batch.primary_reqs == 667ULL && s_batch.secondary_reqs == 333ULL,
              "1000 equal requests exact 2:1 split: pri=%llu sec=%llu",
              static_cast<unsigned long long>(s_batch.primary_reqs),
              static_cast<unsigned long long>(s_batch.secondary_reqs));
        CHECK(s_batch.bytes_written == 0ULL, "0 bytes written");

        // 4. Streaming QD=16 simulation with 2:1 Gen5 (14 GB/s) vs Gen4 (7 GB/s) completion rates
        st.reset_counters();
        struct InflightOp {
            double                    done_us;
            gx::v05::NvmeDriveTarget  tgt;
            uint64_t                  bytes;
            bool operator>(const InflightOp& o) const noexcept { return done_us > o.done_us; }
        };
        std::priority_queue<InflightOp, std::vector<InflightOp>, std::greater<InflightOp>> pq;
        std::mt19937 rng(42u);
        double pri_free_us = 0.0;
        double sec_free_us = 0.0;
        double now_us      = 0.0;
        for (int i = 0; i < 1000; ++i) {
            while (pq.size() >= 16u) {
                const auto done = pq.top();
                pq.pop();
                now_us = std::max(now_us, done.done_us);
                st.release_drive(done.tgt, done.bytes);
            }
            const uint64_t sz = (512ULL + (rng() % 8u) * 256ULL) * 1024ULL;
            const auto tgt = st.acquire_drive(sz);
            if (tgt == gx::v05::NvmeDriveTarget::kPrimary) {
                pri_free_us = std::max(pri_free_us, now_us) + static_cast<double>(sz) / (14.0 * 1000.0);
                pq.push(InflightOp{pri_free_us, tgt, sz});
            } else {
                sec_free_us = std::max(sec_free_us, now_us) + static_cast<double>(sz) / (7.0 * 1000.0);
                pq.push(InflightOp{sec_free_us, tgt, sz});
            }
        }
        while (!pq.empty()) {
            const auto done = pq.top();
            pq.pop();
            st.release_drive(done.tgt, done.bytes);
        }
        const auto s_stream = st.stats();
        const double pri_frac = static_cast<double>(s_stream.primary_bytes) /
                                static_cast<double>(s_stream.primary_bytes + s_stream.secondary_bytes);
        const double sec_frac = 1.0 - pri_frac;
        CHECK(s_stream.inflight_primary == 0ULL && s_stream.inflight_secondary == 0ULL,
              "inflight drains cleanly to 0");
        CHECK(pri_frac >= 0.63 && pri_frac <= 0.70,
              "streaming QD=16 primary share ~66.7%% (got %.2f%%, pri=%llu sec=%llu)",
              pri_frac * 100.0,
              static_cast<unsigned long long>(s_stream.primary_reqs),
              static_cast<unsigned long long>(s_stream.secondary_reqs));
        CHECK(sec_frac >= 0.30 && sec_frac <= 0.37,
              "streaming QD=16 secondary share ~33.3%% (got %.2f%%)", sec_frac * 100.0);
        CHECK(s_stream.bytes_written == 0ULL, "streaming bytes_written permanently 0");
    }
}

}  // namespace

int main() {
    test_sarathi_tick_planner();
    test_pod_attention_oracle();
    test_hetero_moe_partitioner();
    test_dual_nvme_readonly_striper();

    if (g_fails == 0) {
        std::printf("PASS host_unit_v05_piggyback_hetero (%d checks, 0 failures)\n", g_checks);
        return 0;
    }
    std::fprintf(stderr, "FAIL host_unit_v05_piggyback_hetero (%d failures / %d checks)\n",
                 g_fails, g_checks);
    return 1;
}
