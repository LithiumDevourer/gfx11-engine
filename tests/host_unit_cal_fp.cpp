// tests/host_unit_cal_fp.cpp — Pure-CPU Host Oracle for Ostinato TP=1/TP=2 Identity/Max-Cut
// & Backwards-Compatible .cal GGUF Fingerprint Footer ("FP01").
//
// Build & run under BOTH TP=2 (default QfnSpec) and TP=1 (-DGX_MODEL_SPEC=Qwen4_35B_TP1_Spec):
//   g++ -O3 -std=c++20 -march=x86-64-v3 -Wall -Wextra -Werror -pthread -I src tests/host_unit_cal_fp.cpp -o /tmp/hu_tp2 && /tmp/hu_tp2
//   g++ -O3 -std=c++20 -march=x86-64-v3 -Wall -Wextra -Werror -pthread -I src -DGX_MODEL_SPEC=Qwen4_35B_TP1_Spec tests/host_unit_cal_fp.cpp -o /tmp/hu_tp1 && /tmp/hu_tp1

#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>
#include <unistd.h>

#include "loader/ostinato_ep2.hpp"

#define CHECK(cond, msg)                                                                   \
    do {                                                                                   \
        if (!(cond)) {                                                                     \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, (msg));         \
            return 1;                                                                      \
        }                                                                                  \
    } while (0)

static int test_identity_and_ostinato() {
    using namespace gx::ost;
    constexpr int NL = 4;
    const Ep2Plan P = make_identity_ep2(NL);
    CHECK(P.nlayers == NL, "identity nlayers");
    CHECK(!P.use_maxcut, "identity use_maxcut false");
    CHECK(P.ex_map.size() == (size_t)NL * kNExperts, "ex_map size");
    CHECK(P.inv_map[0].size() == (size_t)NL * kLocExp, "inv_map[0] size");
    CHECK(P.inv_map[1].size() == (size_t)NL * kLocExp, "inv_map[1] size");

    for (int L = 0; L < NL; ++L) {
        std::vector<int> seen((size_t)kNExperts, 0);
        for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
            for (int li = 0; li < kLocExp; ++li) {
                const int ge = P.inv_map[r][(size_t)L * kLocExp + (size_t)li];
                CHECK(ge >= 0 && ge < kNExperts, "inv_map ge in range");
                if constexpr (gx::ActiveSpec::kTP == 1) {
                    CHECK(ge == li, "TP=1 identity inv_map[0][L*N + e] == e");
                } else {
                    CHECK(ge == 2 * li + r, "TP=2 identity inv_map[r][L*Loc + li] == 2*li + r");
                }
                seen[(size_t)ge]++;
            }
        }
        for (int e = 0; e < kNExperts; ++e) {
            CHECK(seen[(size_t)e] == 1, "bijection across active ranks");
        }
    }

    // Build synthetic skewed calibration stats so hot experts live in the upper half (e >= 128)
    // which would have been silently zeroed by the old TP=1 bug!
    CalStats cal;
    cal.init(NL);
    for (int L = 0; L < NL; ++L) {
        for (int e = 0; e < kNExperts; ++e) {
            // Make high-ID experts (e >= kNExperts/2) 10x hotter than low-ID experts.
            cal.hits[(size_t)L * kNExperts + (size_t)e] =
                (e >= kNExperts / 2) ? (uint64_t)(1000 + e + L * 17) : (uint64_t)(10 + (e & 7));
        }
        // Populate some co-activation edges.
        int ids[kTopK];
        for (int t = 0; t < 32; ++t) {
            for (int k = 0; k < kTopK; ++k) ids[k] = (kNExperts / 2 + t * 3 + k * 7) % kNExperts;
            cal.record_layer_batch(L, ids, 1);
        }
    }

    // solve_ep2_maxcut must succeed without UB/crash on both TP=1 and TP=2.
    const Ep2Plan mc = solve_ep2_maxcut(cal, true);
    CHECK(mc.nlayers == NL, "maxcut nlayers");
    if constexpr (gx::ActiveSpec::kTP == 1) {
        CHECK(!mc.use_maxcut, "TP=1 maxcut stays identity");
        for (int e = 0; e < kNExperts; ++e) {
            CHECK(mc.inv_map[0][(size_t)e] == e, "TP=1 maxcut inv_map[0] == identity");
        }
    } else {
        CHECK(mc.use_maxcut, "TP=2 maxcut enabled");
        for (int L = 0; L < NL; ++L) {
            std::vector<int> seen((size_t)kNExperts, 0);
            for (int r = 0; r < 2; ++r) {
                for (int li = 0; li < kLocExp; ++li) {
                    const int ge = mc.inv_map[r][(size_t)L * kLocExp + (size_t)li];
                    CHECK(ge >= 0 && ge < kNExperts, "TP=2 maxcut ge valid");
                    seen[(size_t)ge]++;
                }
            }
            for (int e = 0; e < kNExperts; ++e) CHECK(seen[(size_t)e] == 1, "TP=2 maxcut bijection");
        }
    }

    // Solve Ostinato pool with budget fitting exactly 50% of experts (all hot upper-half experts
    // must land in VRAM!).
    std::vector<int64_t> lstride((size_t)NL, 1024LL * 1024LL);
    const int64_t budget = (int64_t)NL * (int64_t)(kLocExp / 2) * (1024LL * 1024LL);
    const OstinatoPoolPlan O = solve_ostinato_pool(0, NL, lstride, budget, P, cal, 8, 0.0);
    CHECK(O.nres_total == NL * (kLocExp / 2), "exact half experts resident");
    CHECK(O.nhost_total == NL * (kLocExp / 2), "exact half experts cold");
    CHECK(O.ostinato_cal_hit_pct > 90.0, "hot upper-half experts placed in VRAM (>90% cal hit)");

    if constexpr (gx::ActiveSpec::kTP == 1) {
        // Verify specifically that upper-half experts (li >= 128) are resident!
        int upper_res = 0;
        for (int L = 0; L < NL; ++L) {
            for (int li = kNExperts / 2; li < kNExperts; ++li) {
                if (O.init_loc[(size_t)L * kLocExp + (size_t)li] >= 0) ++upper_res;
            }
        }
        CHECK(upper_res > (NL * kNExperts / 2) * 9 / 10, "TP=1 upper-half experts actually placed in VRAM");
    }
    return 0;
}

static int test_cal_fp_roundtrip() {
    using namespace gx::ost;
    constexpr int NL = 2;
    const std::string base = "/tmp/host_unit_cal_fp_" + std::to_string((long long)::getpid());
    const std::string p_ecl_fp  = base + "_ecl_fp.cal";
    const std::string p_ecl_old = base + "_ecl_old.cal";
    const std::string p_strp_fp = base + "_strp_fp.cal";
    const std::string p_strp_old = base + "_strp_old.cal";

    const uint64_t fp_v35 = cal_fnv1a_u64(cal_fnv1a_bytes(cal_fnv1a_init(), "UD35_TEST", 9), 25096552544ULL);
    const uint64_t fp_v31 = cal_fnv1a_u64(cal_fnv1a_bytes(cal_fnv1a_init(), "UD31_TEST", 9), 24719106144ULL);
    const uint64_t sz_v35 = 25096552544ULL;
    const uint64_t sz_v31 = 24719106144ULL;

    // 1. ECL1 with FP01 footer round-trip + mismatch + shard-size mismatch
    CalStats c1;
    c1.init(NL);
    c1.tokens = 4096;
    c1.hits[0] = 42;
    c1.hits[(size_t)NL * kNExperts - 1] = 999;
    c1.coact[7] = 13;
    c1.has_gguf_fp = true;
    c1.gguf_fp = fp_v35;
    c1.shard0_bytes = sz_v35;
    CHECK(c1.save(p_ecl_fp), "save ECL1 with FP01");

    CalStats r1;
    bool is_strp = true;
    CHECK(r1.load(p_ecl_fp, &is_strp), "load ECL1 with FP01");
    CHECK(!is_strp, "ECL1 not STRP");
    CHECK(r1.has_gguf_fp, "has_gguf_fp true");
    CHECK(r1.gguf_fp == fp_v35, "gguf_fp exact match");
    CHECK(r1.shard0_bytes == sz_v35, "shard0_bytes exact match");
    CHECK(r1.tokens == 4096 && r1.hits[0] == 42 && r1.hits[(size_t)NL * kNExperts - 1] == 999 && r1.coact[7] == 13,
          "ECL1 payload intact");
    CHECK(check_cal_gguf_fp(r1, fp_v35, sz_v35) == CalFpStatus::kMatch, "FP match");
    CHECK(check_cal_gguf_fp(r1, fp_v31, sz_v35) == CalFpStatus::kMismatch, "FP hash mismatch detected");
    CHECK(check_cal_gguf_fp(r1, fp_v35, sz_v31) == CalFpStatus::kMismatch, "FP shard0 size mismatch detected");

    // 2. Legacy v1 ECL1 (no footer) must load cleanly and report kLegacyMissing
    CalStats c2 = c1;
    c2.has_gguf_fp = false;
    c2.gguf_fp = 0;
    c2.shard0_bytes = 0;
    CHECK(c2.save(p_ecl_old), "save legacy ECL1");

    // Reload into r1 (which previously held has_gguf_fp=true) to verify no stale state!
    CHECK(r1.load(p_ecl_old, &is_strp), "load legacy ECL1");
    CHECK(!r1.has_gguf_fp && r1.gguf_fp == 0 && r1.shard0_bytes == 0, "legacy ECL1 clears fp fields");
    CHECK(check_cal_gguf_fp(r1, fp_v35, sz_v35) == CalFpStatus::kLegacyMissing, "legacy ECL1 status");

    // 3. STRP with and without FP01 footer
    auto write_strp = [&](const std::string& p, bool with_fp) -> bool {
        FILE* f = std::fopen(p.c_str(), "wb");
        if (!f) return false;
        const uint32_t hdr[6] = {kStrpMagic, 1u, (uint32_t)NL, (uint32_t)kNExperts, 4u, 4u};
        const uint16_t pairs[8] = {0, 5, 0, 12, 1, 3, 1, 9};
        bool ok = (std::fwrite(hdr, sizeof(uint32_t), 6, f) == 6) &&
                  (std::fwrite(pairs, sizeof(uint16_t), 8, f) == 8);
        if (ok && with_fp) {
            CalFpFooter ft{kCalFpMagic, 1u, fp_v35, sz_v35, (uint32_t)NL, (uint32_t)kNExperts};
            ok = (std::fwrite(&ft, sizeof(CalFpFooter), 1, f) == 1);
        }
        std::fclose(f);
        return ok;
    };
    CHECK(write_strp(p_strp_fp, true), "write STRP with FP01");
    CHECK(write_strp(p_strp_old, false), "write legacy STRP");

    CalStats rs;
    CHECK(rs.load(p_strp_fp, &is_strp), "load STRP with FP01");
    CHECK(is_strp && rs.has_gguf_fp && rs.gguf_fp == fp_v35 && rs.shard0_bytes == sz_v35, "STRP FP01 parsed");
    CHECK(check_cal_gguf_fp(rs, fp_v35, sz_v35) == CalFpStatus::kMatch, "STRP FP match");
    CHECK(check_cal_gguf_fp(rs, fp_v31, sz_v31) == CalFpStatus::kMismatch, "STRP FP mismatch");

    CHECK(rs.load(p_strp_old, &is_strp), "load legacy STRP");
    CHECK(is_strp && !rs.has_gguf_fp, "legacy STRP clears fp");
    CHECK(check_cal_gguf_fp(rs, fp_v35, sz_v35) == CalFpStatus::kLegacyMissing, "legacy STRP status");

    (void)::unlink(p_ecl_fp.c_str());
    (void)::unlink(p_ecl_old.c_str());
    (void)::unlink(p_strp_fp.c_str());
    (void)::unlink(p_strp_old.c_str());
    return 0;
}

static int test_c17_multifamily_fp_seed() {
    using namespace gx::ost;
    // 1. Backwards-compatibility lock: ALL 4 Qwen4 specs MUST produce the exact legacy "GXCALFP1"
    //    hash stream so existing rig `.cal` files (35b_udq4kxl_corpus.cal, 35b_q8_corpus.cal, QFN)
    //    continue matching bit-for-bit!
    auto legacy_qwen4_hdr = [](int kL, int kE, int kF, int kNE, int kTK, int kV, int nl) {
        uint64_t h = cal_fnv1a_init();
        h = cal_fnv1a_bytes(h, "GXCALFP1", 8);
        h = cal_fnv1a_u64(h, (uint64_t)kL);
        h = cal_fnv1a_u64(h, (uint64_t)kE);
        h = cal_fnv1a_u64(h, (uint64_t)kF);
        h = cal_fnv1a_u64(h, (uint64_t)kNE);
        h = cal_fnv1a_u64(h, (uint64_t)kTK);
        h = cal_fnv1a_u64(h, (uint64_t)kV);
        h = cal_fnv1a_u64(h, (uint64_t)nl);
        return h;
    };
    const uint64_t h_qfn2 = cal_fnv1a_spec_header<gx::Qfn_TP2_Spec>(48);
    const uint64_t h_qfn1 = cal_fnv1a_spec_header<gx::Qfn_TP1_Spec>(48);
    CHECK(h_qfn2 == legacy_qwen4_hdr(48, 2560, 640, 512, 10, 248320, 48), "Qfn_TP2 legacy FP01 exact match");
    CHECK(h_qfn1 == h_qfn2, "Qfn TP1 == TP2 FP01 invariance");

    const uint64_t h_35b2 = cal_fnv1a_spec_header<gx::Qwen4_35B_TP2_Spec>(40);
    const uint64_t h_35b1 = cal_fnv1a_spec_header<gx::Qwen4_35B_TP1_Spec>(40);
    CHECK(h_35b2 == legacy_qwen4_hdr(40, 2048, 512, 256, 8, 248320, 40), "35B_TP2 legacy FP01 exact match");
    CHECK(h_35b1 == h_35b2, "35B TP1 == TP2 FP01 invariance");

    // 2. Non-Qwen4 families fold (kFamily, kMoeInputDim, kMoeLayers) under "GXCALFP2" and stay TP-invariant
    const uint64_t h_nc2  = cal_fnv1a_spec_header<gx::NemoChonk95B_TP2_Spec>(28);
    const uint64_t h_nc1  = cal_fnv1a_spec_header<gx::NemoChonk95B_TP1_Spec>(28);
    const uint64_t h_hy2  = cal_fnv1a_spec_header<gx::Hy41Flash_TP2_Spec>(41);
    const uint64_t h_hy1  = cal_fnv1a_spec_header<gx::Hy41Flash_TP1_Spec>(41);
    const uint64_t h_glm2 = cal_fnv1a_spec_header<gx::Glm53Flash_TP2_Spec>(42);
    const uint64_t h_glm1 = cal_fnv1a_spec_header<gx::Glm53Flash_TP1_Spec>(42);
    const uint64_t h_ds2  = cal_fnv1a_spec_header<gx::DeepSeekV41Flash_TP2_Spec>(40);
    const uint64_t h_ds1  = cal_fnv1a_spec_header<gx::DeepSeekV41Flash_TP1_Spec>(40);

    CHECK(h_nc1 == h_nc2, "NemoChonk TP1 == TP2 FP01 invariance");
    CHECK(h_hy1 == h_hy2, "Hy4.1 TP1 == TP2 FP01 invariance");
    CHECK(h_glm1 == h_glm2, "GLM-5.3 TP1 == TP2 FP01 invariance");
    CHECK(h_ds1 == h_ds2, "DS-V4.1 TP1 == TP2 FP01 invariance");

    // 3. Pairwise non-collision across all 512E / multi-family MoE specs
    const uint64_t all_h[] = {h_qfn2, h_35b2, h_nc2, h_hy2, h_glm2, h_ds2};
    for (size_t i = 0; i < 6; ++i) {
        for (size_t j = i + 1; j < 6; ++j) {
            CHECK(all_h[i] != all_h[j], "multi-family FP01 header non-collision");
        }
    }
    return 0;
}

int main() {
    if (test_identity_and_ostinato() != 0) return 1;
    if (test_cal_fp_roundtrip() != 0) return 1;
    if (test_c17_multifamily_fp_seed() != 0) return 1;
    std::printf("host_unit_cal_fp (TP=%d, kLayers=%d, kNExperts=%d, kLocExp=%d): ALL PASS\n",
                gx::ActiveSpec::kTP, gx::ActiveSpec::kLayers,
                gx::ActiveSpec::kNExperts, gx::ActiveSpec::kLocExp);
    return 0;
}
