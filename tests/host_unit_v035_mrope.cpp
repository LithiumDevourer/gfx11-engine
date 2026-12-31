// tests/host_unit_v035_mrope.cpp — Host Unit Oracle for v0.3.5 3D Interleaved M-RoPE,
// QSAIndexer Straddling Open-Group Rotation, 0-ULP Text-Only Invariance, and Layer-0 Injection.
//
// Build & run:
//   g++ -O3 -std=c++20 -march=x86-64-v3 -Wall -Wextra -Werror -I src tests/host_unit_v035_mrope.cpp -o /tmp/host_unit_v035_mrope -lm && /tmp/host_unit_v035_mrope
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <type_traits>
#include <vector>

#include "vision/vis_types.hpp"

namespace {

static int g_checks = 0;
static int g_fails  = 0;

#define CHECK(cond, fmt, ...)                                                      \
    do {                                                                           \
        ++g_checks;                                                                \
        if (!(cond)) {                                                             \
            ++g_fails;                                                             \
            std::fprintf(stderr, "FAIL [%s:%d]: " fmt "\n", __FILE__, __LINE__,    \
                         ##__VA_ARGS__);                                           \
        }                                                                          \
    } while (0)

// Host mirror of prefill::pf_mrope_pos (src/prefill/tp2_prefill.hip, prefill_s503_fast.hip,
// prefill_w6d4_fast.hip) — kept 100% identical to verify all branches exhaustively on host.
static inline int32_t host_pf_mrope_pos(
    int32_t logical_pos, int i_pair,
    const gx::vis::MropePos3D* pos3d, int32_t pos3d_base, int32_t n_pos3d,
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

static inline void apply_neox_pair(float a, float b, int32_t rpos, int i_pair,
                                   float& out_a, float& out_b) {
    static constexpr float kRopeBase = 1e7f;
    static constexpr int kNrot = 64;
    const float th = (float)rpos * std::pow(kRopeBase, -2.0f * (float)i_pair / (float)kNrot);
    const float cs = std::cos(th);
    const float sn = std::sin(th);
    out_a = a * cs - b * sn;
    out_b = a * sn + b * cs;
}

// ---------------------------------------------------------------------------
// 1. Exact [11, 11, 10] Interleaved M-RoPE axis table vs vllm/main/mrope.py:235-245
// ---------------------------------------------------------------------------
static void test_interleaved_axis_map() {
    // Exact vLLM apply_interleaved_rope(x, mrope_section=[11, 11, 10]) formula:
    //   is_height = (c % 3 == 1) & (c < 11 * 3)
    //   is_width  = (c % 3 == 2) & (c < 10 * 3)
    //   axis = 2 if is_width else (1 if is_height else 0)
    int cnt[3] = {0, 0, 0};
    for (int i = 0; i < 32; ++i) {
        const bool is_h = ((i % 3) == 1) && (i < 11 * 3);
        const bool is_w = ((i % 3) == 2) && (i < 10 * 3);
        const int ref_ax = is_w ? 2 : (is_h ? 1 : 0);
        const int got_ax = gx::vis::mrope_axis_for_pair(i);
        CHECK(got_ax == ref_ax, "pair %d: axis got %d != vllm ref %d", i, got_ax, ref_ax);
        ++cnt[got_ax];

        const gx::vis::MropePos3D p{101, 202, 303};
        const int32_t want_c = (ref_ax == 0) ? 101 : ((ref_ax == 1) ? 202 : 303);
        CHECK(gx::vis::mrope_coord(p, i) == want_c,
              "pair %d: mrope_coord got %d != %d", i, gx::vis::mrope_coord(p, i), want_c);
    }
    CHECK(cnt[0] == 11 && cnt[1] == 11 && cnt[2] == 10,
          "section counts got [%d,%d,%d] != [11,11,10]", cnt[0], cnt[1], cnt[2]);
}

// ---------------------------------------------------------------------------
// 2. build_mrope_positions & mrope_state_at_prefix across single/multi-image,
//    multi-turn incremental, and arbitrary rewind prefix lengths
// ---------------------------------------------------------------------------
static void test_build_and_rewind_positions() {
    struct Case {
        const char* name;
        int32_t total_len;
        std::vector<gx::vis::VisSpanKey> spans;
    };

    const std::vector<Case> cases = {
        {
            "single_img_rect_3x5",
            31,
            {
                gx::vis::VisSpanKey{5, 15, 3, 5, 0, 0x1111ull, 0x2222ull},
            },
        },
        {
            "single_img_tall_5x2",
            27,
            {
                gx::vis::VisSpanKey{4, 10, 5, 2, 0, 0x3333ull, 0x4444ull},
            },
        },
        {
            "multi_img_3_varied",
            105,
            {
                gx::vis::VisSpanKey{3, 12, 3, 4, 0, 0xaaaaull, 0x1001ull},
                gx::vis::VisSpanKey{22, 24, 6, 4, 12, 0xbbbbull, 0x2002ull},
                gx::vis::VisSpanKey{58, 35, 5, 7, 36, 0xccccull, 0x3003ull},
            },
        },
        {
            "multi_img_edge_1x6_and_2x2",
            42,
            {
                gx::vis::VisSpanKey{1, 6, 1, 6, 0, 0xdeadull, 0xbeefull},
                gx::vis::VisSpanKey{10, 4, 2, 2, 6, 0xcafeull, 0xbabeull},
                gx::vis::VisSpanKey{25, 9, 3, 3, 10, 0xfaceull, 0xfeedull},
            },
        },
    };

    auto is_mid_image = [](int32_t L, const std::vector<gx::vis::VisSpanKey>& spans) -> bool {
        for (const auto& sp : spans) {
            if (L > sp.tok_start && L < sp.tok_start + sp.tok_len) return true;
        }
        return false;
    };

    for (const auto& c : cases) {
        std::vector<gx::vis::MropePos3D> full_pos;
        int32_t full_delta = 0;
        gx::vis::MropeOpenGrp full_open = gx::vis::kInactiveOpenGrp;
        gx::vis::build_mrope_positions(0, c.total_len, c.spans, 0, gx::vis::kInactiveOpenGrp,
                                       full_pos, full_delta, full_open);
        CHECK((int32_t)full_pos.size() == c.total_len, "%s: full_pos size mismatch", c.name);

        // Verify explicit expected coordinates inside each image span & after each span
        int32_t exp_cur = 0;
        size_t si = 0;
        for (int32_t t = 0; t < c.total_len; ) {
            if (si < c.spans.size() && c.spans[si].tok_start == t) {
                const auto& sp = c.spans[si];
                const int32_t p = exp_cur;
                for (int32_t mr = 0; mr < sp.h_m; ++mr) {
                    for (int32_t mc = 0; mc < sp.w_m; ++mc) {
                        const int32_t idx = t + mr * sp.w_m + mc;
                        const auto& got = full_pos[(size_t)idx];
                        CHECK(got.t == p && got.h == p + mr && got.w == p + mc,
                              "%s tok %d: got (%d,%d,%d) != (%d,%d,%d)",
                              c.name, idx, got.t, got.h, got.w, p, p + mr, p + mc);
                    }
                }
                exp_cur = p + std::max(sp.h_m, sp.w_m);
                t += sp.tok_len;
                ++si;
            } else {
                const auto& got = full_pos[(size_t)t];
                CHECK(got.t == exp_cur && got.h == exp_cur && got.w == exp_cur,
                      "%s text tok %d: got (%d,%d,%d) != (%d,%d,%d)",
                      c.name, t, got.t, got.h, got.w, exp_cur, exp_cur, exp_cur);
                ++exp_cur;
                ++t;
            }
        }
        CHECK(full_delta == exp_cur - c.total_len, "%s: full_delta mismatch", c.name);

        // Exhaustively check EVERY non-mid-image split point L:
        //   (a) mrope_state_at_prefix(L) matches build_mrope_positions(0, L)
        //   (b) Incremental 2-turn [0..L) + [L..total_len) matches single-shot [0..total_len)
        for (int32_t L = 0; L <= c.total_len; ++L) {
            if (is_mid_image(L, c.spans)) continue;

            int32_t st_delta = 0;
            gx::vis::MropeOpenGrp st_open = gx::vis::kInactiveOpenGrp;
            gx::vis::mrope_state_at_prefix((size_t)L, c.spans, st_delta, st_open);

            std::vector<gx::vis::MropePos3D> p1;
            int32_t d1 = 0;
            gx::vis::MropeOpenGrp o1 = gx::vis::kInactiveOpenGrp;
            gx::vis::build_mrope_positions(0, L, c.spans, 0, gx::vis::kInactiveOpenGrp,
                                           p1, d1, o1);

            CHECK(st_delta == d1, "%s L=%d: state_at_prefix delta %d != build %d",
                  c.name, L, st_delta, d1);
            CHECK(st_open.blk == o1.blk && st_open.pos_t == o1.pos_t &&
                  st_open.pos_h == o1.pos_h && st_open.pos_w == o1.pos_w,
                  "%s L=%d: state_at_prefix open (%d:%d,%d,%d) != build (%d:%d,%d,%d)",
                  c.name, L, st_open.blk, st_open.pos_t, st_open.pos_h, st_open.pos_w,
                  o1.blk, o1.pos_t, o1.pos_h, o1.pos_w);

            // Turn 2 incremental build starting at pos0 = L with (st_delta, st_open)
            std::vector<gx::vis::MropePos3D> p2;
            int32_t d2 = 0;
            gx::vis::MropeOpenGrp o2 = gx::vis::kInactiveOpenGrp;
            gx::vis::build_mrope_positions(L, c.total_len - L, c.spans, st_delta, st_open,
                                           p2, d2, o2);

            CHECK(d2 == full_delta, "%s split L=%d: turn2 delta %d != full %d",
                  c.name, L, d2, full_delta);
            CHECK(o2.blk == full_open.blk && o2.pos_t == full_open.pos_t &&
                  o2.pos_h == full_open.pos_h && o2.pos_w == full_open.pos_w,
                  "%s split L=%d: turn2 open (%d:%d,%d,%d) != full (%d:%d,%d,%d)",
                  c.name, L, o2.blk, o2.pos_t, o2.pos_h, o2.pos_w,
                  full_open.blk, full_open.pos_t, full_open.pos_h, full_open.pos_w);

            for (int32_t t = 0; t < c.total_len - L; ++t) {
                const auto& a = p2[(size_t)t];
                const auto& b = full_pos[(size_t)(L + t)];
                CHECK(a.t == b.t && a.h == b.h && a.w == b.w,
                      "%s split L=%d tok %d: inc (%d,%d,%d) != full (%d,%d,%d)",
                      c.name, L, L + t, a.t, a.h, a.w, b.t, b.h, b.w);
            }
        }
    }

    // Verify 3-turn incremental chain (Turn 1 image -> Turn 2 text -> Turn 3 image)
    {
        const std::vector<gx::vis::VisSpanKey> all_spans = {
            gx::vis::VisSpanKey{2, 12, 3, 4, 0, 0x101ull, 0x202ull},   // ends at 14 (14%4==2)
            gx::vis::VisSpanKey{21, 16, 4, 4, 12, 0x303ull, 0x404ull}, // ends at 37 (37%4==1)
        };
        const int32_t t1_end = 15; // 15 % 4 == 3, group blk=3 starts at tok 12 INSIDE image 0!
        const int32_t t2_end = 19; // text-only Turn 2 closes blk=3 at tok 15, leaves blk=4 open
        const int32_t t3_end = 43; // Turn 3 has image 1, ends at 43 (43%4==3)

        std::vector<gx::vis::MropePos3D> full_p, p1, p2, p3;
        int32_t full_d = 0, d1 = 0, d2 = 0, d3 = 0;
        gx::vis::MropeOpenGrp full_o{}, o1{}, o2{}, o3{};
        gx::vis::build_mrope_positions(0, t3_end, all_spans, 0, gx::vis::kInactiveOpenGrp,
                                       full_p, full_d, full_o);

        gx::vis::build_mrope_positions(0, t1_end, all_spans, 0, gx::vis::kInactiveOpenGrp,
                                       p1, d1, o1);
        // tok 12 is inside image 0 (tok_start=2, idx=10 -> mr=2, mc=2, p=2 => {2, 4, 4})
        // whereas 4*3 + d1 = 12 + (4 - 12) = 4 => {4, 4, 4}, so o1 MUST be active with blk=3!
        CHECK(o1.blk == 3 && o1.pos_t == 2 && o1.pos_h == 4 && o1.pos_w == 4,
              "3-turn T1 open_grp got (%d:%d,%d,%d) != (3:2,4,4)",
              o1.blk, o1.pos_t, o1.pos_h, o1.pos_w);

        gx::vis::build_mrope_positions(t1_end, t2_end - t1_end, all_spans, d1, o1, p2, d2, o2);
        CHECK(d2 == d1 && o2.blk == -1, "3-turn T2 text should keep delta and clear open_grp");

        gx::vis::build_mrope_positions(t2_end, t3_end - t2_end, all_spans, d2, o2, p3, d3, o3);
        CHECK(d3 == full_d && o3.blk == full_o.blk && o3.pos_t == full_o.pos_t &&
              o3.pos_h == full_o.pos_h && o3.pos_w == full_o.pos_w,
              "3-turn final state mismatch");
        for (int32_t t = 0; t < t3_end - t2_end; ++t) {
            const auto& a = p3[(size_t)t];
            const auto& b = full_p[(size_t)(t2_end + t)];
            CHECK(a.t == b.t && a.h == b.h && a.w == b.w, "3-turn T3 pos mismatch at %d", t2_end + t);
        }
    }
}

// ---------------------------------------------------------------------------
// 3. QSAIndexer group-first 4*blk rotation across ALL 4 P%4 phases (0,1,2,3)
//    including straddling open groups closing in decode, Turn-2 text prefill,
//    Turn-2 multimodal prefill, and mixed-slot ContBatch (_ms)
// ---------------------------------------------------------------------------
static void test_qsa_indexer_straddling_groups() {
    // Test all 4 P % 4 phases where an image ends right before post-image text.
    // Image is 4x6 = 24 tokens (delta = max(4,6) - 24 = -18).
    // Vary image tok_start in {3, 4, 5, 6} and post-image text tail length so
    // prompt end P lands on EVERY P % 4 in {0, 1, 2, 3} AND specifically covers
    // cases where 4 * (P >> 2) falls INSIDE the image span (non-uniform T != H != W)!
    for (int phase = 0; phase < 4; ++phase) {
        // Place 4x6 image at tok_start = 5 (covers tokens 5..28, ends at 29).
        // Let P = 29 + extra_text such that P % 4 == phase:
        //   phase=1: P=29 -> blk=7, start_tok=28 (inside image! idx=23 -> mr=3,mc=5 -> {5,8,10})
        //   phase=2: P=30 -> blk=7, start_tok=28 (inside image! {5,8,10})
        //   phase=3: P=31 -> blk=7, start_tok=28 (inside image! {5,8,10})
        //   phase=0: P=32 -> blk=7 already closed during prefill at tok 31; open_grp inactive (-1)
        const int32_t tok_start = 5;
        const int32_t h_m = 4, w_m = 6, tok_len = h_m * w_m; // 24 tokens: [5..28]
        const int32_t extra = (phase == 0) ? 3 : (phase - 1); // P in {32, 29, 30, 31}
        const int32_t P = tok_start + tok_len + extra;
        CHECK((P & 3) == phase, "phase setup error");

        const std::vector<gx::vis::VisSpanKey> spans = {
            gx::vis::VisSpanKey{tok_start, tok_len, h_m, w_m, 0, 0x5555ull, 0x6666ull},
        };
        const int32_t total_len = P + 16; // 16 post-prompt tokens (decode or Turn 2)

        // Ground-truth single-shot full sequence positions [0..total_len)
        std::vector<gx::vis::MropePos3D> full_pos;
        int32_t full_delta = 0;
        gx::vis::MropeOpenGrp full_open{};
        gx::vis::build_mrope_positions(0, total_len, spans, 0, gx::vis::kInactiveOpenGrp,
                                       full_pos, full_delta, full_open);

        // Prompt prefill [0..P)
        std::vector<gx::vis::MropePos3D> pf_pos;
        int32_t pf_delta = 0;
        gx::vis::MropeOpenGrp pf_open{};
        gx::vis::build_mrope_positions(0, P, spans, 0, gx::vis::kInactiveOpenGrp,
                                       pf_pos, pf_delta, pf_open);

        if (phase != 0) {
            // Token 28 is (mr=3, mc=5) inside image starting at p=5 => (5, 8, 10)
            CHECK(pf_open.blk == 7 && pf_open.pos_t == 5 &&
                  pf_open.pos_h == 8 && pf_open.pos_w == 10,
                  "phase %d: expected straddling open_grp (7:5,8,10), got (%d:%d,%d,%d)",
                  phase, pf_open.blk, pf_open.pos_t, pf_open.pos_h, pf_open.pos_w);
        } else {
            CHECK(pf_open.blk == -1, "phase 0: expected inactive open_grp, got blk=%d", pf_open.blk);
        }

        // (A) Verify Turn-1 prefill blocks [0 .. P/4 - 1]
        for (int32_t pos = 0; pos < P; ++pos) {
            if (pos > 0 && (pos & 3) != 3) continue;
            const int32_t blk = pos >> 2;
            for (int i = 0; i < 32; ++i) {
                const int32_t got = (pos == 0)
                                        ? 0
                                        : host_pf_mrope_pos(4 * blk, i, pf_pos.data(), 0, P,
                                                            0, gx::vis::kInactiveOpenGrp);
                const int32_t want = (pos == 0) ? 0 : gx::vis::mrope_coord(full_pos[(size_t)(4 * blk)], i);
                CHECK(got == want, "phase %d pf idx pos=%d blk=%d pair=%d: got %d != %d",
                      phase, pos, blk, i, got, want);
            }
        }

        // (B) Verify post-image DECODE (`mrope_idx_grp_pos` + scalar `pos + delta`) for [P .. total_len)
        for (int32_t pos = P; pos < total_len; ++pos) {
            // Q/K scalar decode RoPE
            for (int i = 0; i < 32; ++i) {
                const int32_t got_qk = pos + pf_delta;
                const int32_t want_qk = gx::vis::mrope_coord(full_pos[(size_t)pos], i);
                CHECK(got_qk == want_qk, "phase %d decode Q/K pos=%d pair=%d: got %d != %d",
                      phase, pos, i, got_qk, want_qk);
            }
            // Indexer K completion when (pos & 3) == 3
            if ((pos & 3) == 3) {
                const int32_t blk = pos >> 2;
                for (int i = 0; i < 32; ++i) {
                    const int32_t got_ik = gx::vis::mrope_idx_grp_pos(blk, i, pf_delta, pf_open);
                    const int32_t want_ik = gx::vis::mrope_coord(full_pos[(size_t)(4 * blk)], i);
                    CHECK(got_ik == want_ik, "phase %d decode idxK pos=%d blk=%d pair=%d: got %d != %d",
                          phase, pos, blk, i, got_ik, want_ik);
                }
            }
        }

        // (C) Verify Turn-2 TEXT-ONLY PREFILL (`pos3d == nullptr, prev_delta = pf_delta, prev_open = pf_open`)
        for (int32_t pos = P; pos < total_len; ++pos) {
            for (int i = 0; i < 32; ++i) {
                const int32_t got_qk = host_pf_mrope_pos(pos, i, nullptr, 0, 0, pf_delta, pf_open);
                const int32_t want_qk = gx::vis::mrope_coord(full_pos[(size_t)pos], i);
                CHECK(got_qk == want_qk, "phase %d turn2-text Q/K pos=%d pair=%d: got %d != %d",
                      phase, pos, i, got_qk, want_qk);
            }
            if ((pos & 3) == 3) {
                const int32_t blk = pos >> 2;
                for (int i = 0; i < 32; ++i) {
                    const int32_t got_ik = host_pf_mrope_pos(4 * blk, i, nullptr, 0, 0, pf_delta, pf_open);
                    const int32_t want_ik = gx::vis::mrope_coord(full_pos[(size_t)(4 * blk)], i);
                    CHECK(got_ik == want_ik, "phase %d turn2-text idxK pos=%d blk=%d pair=%d: got %d != %d",
                          phase, pos, blk, i, got_ik, want_ik);
                }
            }
        }

        // (D) Verify Turn-2 MULTIMODAL PREFILL (new image in Turn 2 starting at P+2,
        //     `pos3d != nullptr, pos3d_base = P`, closing Turn-1 straddling open_grp at 4*7=28 < P!)
        {
            std::vector<gx::vis::VisSpanKey> spans2 = spans;
            spans2.push_back(gx::vis::VisSpanKey{P + 2, 12, 3, 4, tok_len, 0x7777ull, 0x8888ull});
            const int32_t total2 = P + 20;

            std::vector<gx::vis::MropePos3D> full2, t2_pos;
            int32_t full2_d = 0, t2_d = 0;
            gx::vis::MropeOpenGrp full2_o{}, t2_o{};
            gx::vis::build_mrope_positions(0, total2, spans2, 0, gx::vis::kInactiveOpenGrp,
                                           full2, full2_d, full2_o);
            gx::vis::build_mrope_positions(P, total2 - P, spans2, pf_delta, pf_open,
                                           t2_pos, t2_d, t2_o);

            for (int32_t pos = P; pos < total2; ++pos) {
                for (int i = 0; i < 32; ++i) {
                    const int32_t got_qk = host_pf_mrope_pos(pos, i, t2_pos.data(), P, total2 - P,
                                                             pf_delta, pf_open);
                    const int32_t want_qk = gx::vis::mrope_coord(full2[(size_t)pos], i);
                    CHECK(got_qk == want_qk, "phase %d turn2-mm Q/K pos=%d pair=%d: got %d != %d",
                          phase, pos, i, got_qk, want_qk);
                }
                if ((pos & 3) == 3) {
                    const int32_t blk = pos >> 2;
                    for (int i = 0; i < 32; ++i) {
                        const int32_t got_ik = host_pf_mrope_pos(4 * blk, i, t2_pos.data(), P, total2 - P,
                                                                 pf_delta, pf_open);
                        const int32_t want_ik = gx::vis::mrope_coord(full2[(size_t)(4 * blk)], i);
                        CHECK(got_ik == want_ik, "phase %d turn2-mm idxK pos=%d blk=%d pair=%d: got %d != %d",
                              phase, pos, blk, i, got_ik, want_ik);
                    }
                }
            }
        }
    }

    // (E) Verify mixed text + image concurrent slots in MropeDevState (`_ms` kernels)
    {
        gx::vis::MropeDevState dev = gx::vis::make_default_mrope_dev_state();
        // Slot 0: pure text (delta=0, inactive open_grp)
        // Slot 3: multimodal (delta=-18, open_grp={7, 5, 8, 10})
        // Slot 7: multimodal (delta=-50, open_grp={20, 40, 42, 45})
        dev.slot_delta[3] = -18;
        dev.slot_open[3]  = gx::vis::MropeOpenGrp{7, 5, 8, 10};
        dev.slot_delta[7] = -50;
        dev.slot_open[7]  = gx::vis::MropeOpenGrp{20, 40, 42, 45};

        // Slot 0 remains 100% text-only even while slots 3 & 7 are multimodal
        for (int i = 0; i < 32; ++i) {
            CHECK(31 + dev.slot_delta[0] == 31, "ms slot 0 Q/K clobbered");
            CHECK(gx::vis::mrope_idx_grp_pos(7, i, dev.slot_delta[0], dev.slot_open[0]) == 28,
                  "ms slot 0 idxK clobbered");
            CHECK(31 + dev.slot_delta[3] == 13, "ms slot 3 Q/K wrong");
            const int32_t want3 = gx::vis::mrope_coord(gx::vis::MropePos3D{5, 8, 10}, i);
            CHECK(gx::vis::mrope_idx_grp_pos(7, i, dev.slot_delta[3], dev.slot_open[3]) == want3,
                  "ms slot 3 straddling blk 7 wrong");
            CHECK(gx::vis::mrope_idx_grp_pos(8, i, dev.slot_delta[3], dev.slot_open[3]) == 14,
                  "ms slot 3 post-open blk 8 wrong");
            const int32_t want7 = gx::vis::mrope_coord(gx::vis::MropePos3D{40, 42, 45}, i);
            CHECK(gx::vis::mrope_idx_grp_pos(20, i, dev.slot_delta[7], dev.slot_open[7]) == want7,
                  "ms slot 7 straddling blk 20 wrong");
        }
    }
}

// ---------------------------------------------------------------------------
// 4. 0-ULP bit-exact equivalence (`memcmp == 0`) across pos = 0..131072
//    when delta == 0 && open_grp.blk == -1
// ---------------------------------------------------------------------------
static void test_zero_ulp_text_invariance() {
    const gx::vis::MropeDevState def = gx::vis::make_default_mrope_dev_state();
    int64_t total_pairs = 0;
    for (int32_t pos = 0; pos <= 131072; ++pos) {
        const bool check_idx = (pos == 0) || ((pos & 3) == 3);
        const int32_t blk = pos >> 2;
        for (int i = 0; i < 32; ++i) {
            const float x0 = 0.75f + 0.01f * (float)i;
            const float x1 = -0.375f - 0.005f * (float)i;

            // Legacy 1D NEOX RoPE
            float leg_a = 0.0f, leg_b = 0.0f;
            apply_neox_pair(x0, x1, pos, i, leg_a, leg_b);

            // Decode M-RoPE (delta == 0)
            float dec_a = 0.0f, dec_b = 0.0f;
            apply_neox_pair(x0, x1, pos + def.delta, i, dec_a, dec_b);

            // Prefill M-RoPE (pos3d == nullptr, prev_delta == 0, prev_open == inactive)
            float pf_a = 0.0f, pf_b = 0.0f;
            const int32_t pf_rpos = host_pf_mrope_pos(pos, i, nullptr, 0, 0, 0,
                                                      gx::vis::kInactiveOpenGrp);
            apply_neox_pair(x0, x1, pf_rpos, i, pf_a, pf_b);

            if (std::memcmp(&leg_a, &dec_a, sizeof(float)) != 0 ||
                std::memcmp(&leg_b, &dec_b, sizeof(float)) != 0 ||
                std::memcmp(&leg_a, &pf_a, sizeof(float)) != 0 ||
                std::memcmp(&leg_b, &pf_b, sizeof(float)) != 0) {
                CHECK(false, "0-ULP Q/K violation at pos=%d pair=%d", pos, i);
                return;
            }

            if (check_idx) {
                const int32_t leg_rp = (pos == 0) ? 0 : (4 * blk);
                const int32_t dec_rp = (pos == 0)
                                           ? 0
                                           : gx::vis::mrope_idx_grp_pos(blk, i, def.delta, def.open_grp);
                const int32_t pf_rp = (pos == 0)
                                          ? 0
                                          : host_pf_mrope_pos(4 * blk, i, nullptr, 0, 0, 0,
                                                              gx::vis::kInactiveOpenGrp);
                float il_a, il_b, id_a, id_b, ip_a, ip_b;
                apply_neox_pair(x0, x1, leg_rp, i, il_a, il_b);
                apply_neox_pair(x0, x1, dec_rp, i, id_a, id_b);
                apply_neox_pair(x0, x1, pf_rp, i, ip_a, ip_b);
                if (std::memcmp(&il_a, &id_a, sizeof(float)) != 0 ||
                    std::memcmp(&il_b, &id_b, sizeof(float)) != 0 ||
                    std::memcmp(&il_a, &ip_a, sizeof(float)) != 0 ||
                    std::memcmp(&il_b, &ip_b, sizeof(float)) != 0) {
                    CHECK(false, "0-ULP idxK violation at pos=%d pair=%d", pos, i);
                    return;
                }
            }
            ++total_pairs;
        }
    }
    CHECK(total_pairs == 131073ll * 32ll, "0-ULP sweep count mismatch: %lld", (long long)total_pairs);
}

// ---------------------------------------------------------------------------
// 5. VisPrefillView::find_emb_row & pf_fill_host chunk-straddling injection
//    across C=2048 chunk boundaries and multi-image prompts
// ---------------------------------------------------------------------------
static void test_vis_prefill_view_chunk_straddle() {
    constexpr int32_t kPromptLen = 6500;
    constexpr int32_t kChunk = 2048;
    constexpr int32_t kEmbDim = 16; // compact test dim for exact row memcmp

    // 4 images:
    //   img 0: [10 .. 74)       (inside chunk 0)
    //   img 1: [2000 .. 2128)   (straddles C=2048 boundary: 48 toks in chunk 0, 80 in chunk 1)
    //   img 2: [4090 .. 4106)   (straddles 2*C=4096 boundary: 6 toks in chunk 1, 10 in chunk 2)
    //   img 3: [5500 .. 5564)   (inside chunk 2)
    const std::vector<gx::vis::VisSpanKey> spans = {
        gx::vis::VisSpanKey{10, 64, 8, 8, 0, 0x1001ull, 0x2001ull},
        gx::vis::VisSpanKey{2000, 128, 8, 16, 64, 0x1002ull, 0x2002ull},
        gx::vis::VisSpanKey{4090, 16, 4, 4, 192, 0x1003ull, 0x2003ull},
        gx::vis::VisSpanKey{5500, 64, 8, 8, 208, 0x1004ull, 0x2004ull},
    };
    const int32_t total_llm = 64 + 128 + 16 + 64; // 272

    std::vector<int64_t> ids((size_t)kPromptLen, 1000);
    std::vector<int32_t> expected_row((size_t)kPromptLen, -1);
    for (const auto& sp : spans) {
        ids[(size_t)(sp.tok_start - 1)] = gx::vis::kTokVisionStart;
        ids[(size_t)(sp.tok_start + sp.tok_len)] = gx::vis::kTokVisionEnd;
        for (int32_t k = 0; k < sp.tok_len; ++k) {
            ids[(size_t)(sp.tok_start + k)] = gx::vis::kTokImagePad;
            expected_row[(size_t)(sp.tok_start + k)] = sp.emb_row0 + k;
        }
    }

    std::vector<float> emb_f32((size_t)total_llm * kEmbDim);
    for (int32_t r = 0; r < total_llm; ++r) {
        for (int32_t d = 0; d < kEmbDim; ++d) {
            emb_f32[(size_t)r * kEmbDim + d] = (float)(r * 100 + d) * 0.125f;
        }
    }

    gx::vis::VisPrefillView view{};
    view.emb_f32 = emb_f32.data();
    view.total_llm = total_llm;
    view.emb_dim = kEmbDim;
    view.spans = spans.data();
    view.n_spans = (int32_t)spans.size();
    CHECK(view.has_images(), "VisPrefillView::has_images should be true");

    // Simulate chunked pf_fill_host across C=2048 boundaries
    std::vector<float> injected((size_t)kPromptLen * kEmbDim, -999.0f);
    int32_t matched_img_toks = 0;
    for (int32_t pos0 = 0; pos0 < kPromptLen; pos0 += kChunk) {
        const int32_t nt = std::min(kChunk, kPromptLen - pos0);
        for (int32_t t = 0; t < nt; ++t) {
            const int32_t gpos = pos0 + t;
            const int32_t row = view.find_emb_row(gpos);
            CHECK(row == expected_row[(size_t)gpos],
                  "chunk pos0=%d gpos=%d: find_emb_row got %d != %d",
                  pos0, gpos, row, expected_row[(size_t)gpos]);
            float* dst = injected.data() + (size_t)gpos * kEmbDim;
            if (row >= 0) {
                CHECK(ids[(size_t)gpos] == gx::vis::kTokImagePad,
                      "gpos=%d expected kTokImagePad", gpos);
                std::memcpy(dst, view.emb_f32 + (size_t)row * kEmbDim,
                            (size_t)kEmbDim * sizeof(float));
                ++matched_img_toks;
            } else {
                for (int32_t d = 0; d < kEmbDim; ++d) dst[d] = (float)ids[(size_t)gpos];
            }
        }
    }
    CHECK(matched_img_toks == total_llm, "matched image tokens %d != %d", matched_img_toks, total_llm);

    // Verify exact injected embeddings for image 1 right across the 2048 boundary (2047 & 2048)
    for (int32_t gpos : {2000, 2047, 2048, 2127, 4095, 4096}) {
        const int32_t row = expected_row[(size_t)gpos];
        CHECK(row >= 0, "boundary gpos=%d should be image pad", gpos);
        CHECK(std::memcmp(injected.data() + (size_t)gpos * kEmbDim,
                          emb_f32.data() + (size_t)row * kEmbDim,
                          (size_t)kEmbDim * sizeof(float)) == 0,
              "boundary gpos=%d embedding copy mismatch", gpos);
    }

    // Verify out-of-range & empty views return -1
    CHECK(view.find_emb_row(-1) == -1, "negative tok_idx must return -1");
    CHECK(view.find_emb_row(kPromptLen + 100) == -1, "past-end tok_idx must return -1");
    const gx::vis::VisPrefillView empty_view{};
    CHECK(!empty_view.has_images() && !empty_view.needs_mrope(), "empty view should be inactive");
    CHECK(empty_view.find_emb_row(10) == -1, "empty view find_emb_row must return -1");

    // Verify lcp_len_vis rejects same-resolution distinct-hash image spans & never splits mid-image
    {
        auto spans_b = spans;
        spans_b[1].hash_lo ^= 1ull; // same (tok_start, tok_len, h_m, w_m), different image content!
        const size_t lcp_diff = gx::vis::lcp_len_vis(ids, spans, ids, spans_b);
        CHECK(lcp_diff == 2000u, "lcp_len_vis distinct image hash got %zu != 2000", lcp_diff);

        std::vector<int64_t> ids_cut = ids;
        ids_cut[2048] = 9999; // differs mid-image 1
        const size_t lcp_cut = gx::vis::lcp_len_vis(ids, spans, ids_cut, spans);
        CHECK(lcp_cut == 2000u, "lcp_len_vis mid-image cut got %zu != 2000", lcp_cut);

        const size_t lcp_same = gx::vis::lcp_len_vis(ids, spans, ids, spans);
        CHECK(lcp_same == (size_t)kPromptLen, "lcp_len_vis identical got %zu != %d",
              lcp_same, kPromptLen);
    }
}

// ---------------------------------------------------------------------------
// 6. MropeDevState layout, POD invariants & kMaxMropeSlots == 32
// ---------------------------------------------------------------------------
static void test_mrope_dev_state_layout() {
    static_assert(gx::vis::kMaxMropeSlots == 32, "kMaxMropeSlots must equal 32");
    static_assert(sizeof(gx::vis::MropePos3D) == 12, "MropePos3D must be 12 B");
    static_assert(sizeof(gx::vis::MropeOpenGrp) == 16, "MropeOpenGrp must be 16 B");
    static_assert(sizeof(gx::vis::MropeDevState) == 660,
                  "MropeDevState must be 4 + 16 + 128 + 512 = 660 B");
    static_assert(alignof(gx::vis::MropeDevState) == 4, "MropeDevState alignment must be 4 B");
    static_assert(std::is_trivially_copyable_v<gx::vis::MropeDevState>,
                  "MropeDevState must be trivially copyable for hipMemcpyToSymbolAsync");
    static_assert(std::is_standard_layout_v<gx::vis::MropeDevState>,
                  "MropeDevState must have standard layout");

    const gx::vis::MropeDevState def = gx::vis::make_default_mrope_dev_state();
    CHECK(def.delta == 0, "default delta != 0");
    CHECK(def.open_grp.blk == -1 && def.open_grp.pos_t == 0 &&
          def.open_grp.pos_h == 0 && def.open_grp.pos_w == 0,
          "default open_grp not inactive");
    for (int s = 0; s < gx::vis::kMaxMropeSlots; ++s) {
        CHECK(def.slot_delta[s] == 0, "default slot_delta[%d] != 0", s);
        CHECK(def.slot_open[s].blk == -1 && def.slot_open[s].pos_t == 0 &&
              def.slot_open[s].pos_h == 0 && def.slot_open[s].pos_w == 0,
              "default slot_open[%d] not inactive", s);
    }
}

}  // namespace

int main() {
    test_interleaved_axis_map();
    test_build_and_rewind_positions();
    test_qsa_indexer_straddling_groups();
    test_zero_ulp_text_invariance();
    test_vis_prefill_view_chunk_straddle();
    test_mrope_dev_state_layout();

    if (g_fails == 0) {
        std::printf("host_unit_v035_mrope: PASS (%d checks, 0 failures)\n", g_checks);
        return 0;
    }
    std::fprintf(stderr, "host_unit_v035_mrope: FAIL (%d/%d failed)\n", g_fails, g_checks);
    return 1;
}
