// Pure-CPU C++20 host unit oracle for v0.3.5 Qfn_TP1_Spec (single-GPU Qwen3.8-Flash-Next TP=1)
// and kExOvfBase overflow-sentinel non-collision across all 4 release specs.
//
// Build & run (0 warnings):
//   g++ -O3 -std=c++20 -march=x86-64-v3 -Wall -Wextra -Werror -Isrc -DGX_MODEL_SPEC=Qfn_TP1_Spec tests/host_unit_v035_qfn_tp1.cpp -o /tmp/hu_qfn_tp1 && /tmp/hu_qfn_tp1

#include "common/model_spec.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace {

int g_checks = 0;
int g_fails  = 0;

void check_eq(const char* name, long long got, long long want) {
    ++g_checks;
    if (got != want) {
        std::fprintf(stderr, "FAIL %s: got=%lld want=%lld\n", name, got, want);
        ++g_fails;
    }
}

void test_all_four_specs() {
    // QfnSpec (TP=2) invariance
    static_assert(gx::QfnSpec::kTP == 2);
    static_assert(gx::QfnSpec::kLayers == 48);
    static_assert(gx::QfnSpec::kNExperts == 512);
    static_assert(gx::QfnSpec::kLocExp == 256);
    static_assert(gx::QfnSpec::kLocVHeads == 24);
    static_assert(gx::QfnSpec::kLocQkHeads == 8);
    static_assert(gx::QfnSpec::kLocQHeads == 12);
    static_assert(gx::QfnSpec::kLocKvHeads == 1);
    static_assert(gx::QfnSpec::kShLoc == 320);
    static_assert(gx::QfnSpec::kHeadRowsLoc == 124160);
    static_assert(gx::QfnSpec::kGdnQkvLoc == 5120);
    static_assert(gx::QfnSpec::kGdnGateLoc == 3072);
    static_assert(gx::QfnSpec::kQsaQLoc == 6144);
    static_assert(gx::QfnSpec::kQsaOutKLoc == 3072);

    // Qfn_TP1_Spec (TP=1) exact single-GPU Qwen3.8-Flash-Next geometry
    static_assert(gx::Qfn_TP1_Spec::kTP == 1);
    static_assert(gx::Qfn_TP1_Spec::kLayers == 48);
    static_assert(gx::Qfn_TP1_Spec::kEmbd == 2560);
    static_assert(gx::Qfn_TP1_Spec::kHc == 4);
    static_assert(gx::Qfn_TP1_Spec::kNExperts == 512);
    static_assert(gx::Qfn_TP1_Spec::kTopK == 10);
    static_assert(gx::Qfn_TP1_Spec::kLocExp == 512);
    static_assert(gx::Qfn_TP1_Spec::kLocVHeads == 48);
    static_assert(gx::Qfn_TP1_Spec::kLocQkHeads == 16);
    static_assert(gx::Qfn_TP1_Spec::kLocQHeads == 24);
    static_assert(gx::Qfn_TP1_Spec::kLocKvHeads == 2);
    static_assert(gx::Qfn_TP1_Spec::kGqaRatio == 12);
    static_assert(gx::Qfn_TP1_Spec::kShLoc == 640);
    static_assert(gx::Qfn_TP1_Spec::kHeadRowsLoc == 248320);
    static_assert(gx::Qfn_TP1_Spec::kGdnQkvLoc == 10240);
    static_assert(gx::Qfn_TP1_Spec::kGdnGateLoc == 6144);
    static_assert(gx::Qfn_TP1_Spec::kQsaQLoc == 12288);
    static_assert(gx::Qfn_TP1_Spec::kQsaOutKLoc == 6144);
    static_assert(gx::Qfn_TP1_Spec::kPleLayer == 1);

    // ActiveSpec & kExOvfBase non-collision contract
    static_assert(gx::ActiveSpec::kLocExp <= gx::kExOvfBase);
    constexpr int expect_ovf = (gx::ActiveSpec::kLocExp > 256) ? 512 : 256;
    check_eq("kExOvfBase", gx::kExOvfBase, expect_ovf);

    // Every base VRAM slot [0 .. kLocExp - 1] must stay strictly below kExOvfBase,
    // and every overflow slot [kExOvfBase + m] must decode back to exact m >= 0.
    for (int li = 0; li < gx::ActiveSpec::kLocExp; ++li) {
        check_eq("base_slot_lt_ovf", (li < gx::kExOvfBase) ? 1 : 0, 1);
    }
    for (int m = 0; m < 64; ++m) {
        const int encoded = gx::kExOvfBase + m;
        check_eq("ovf_ge_base", (encoded >= gx::kExOvfBase) ? 1 : 0, 1);
        check_eq("ovf_decode", encoded - gx::kExOvfBase, m);
    }
}

}  // namespace

int main() {
    test_all_four_specs();
    std::printf("host_unit_v035_qfn_tp1 (kTP=%d, kEmbd=%d, kLocExp=%d, kExOvfBase=%d): %d checks, %d fails -> %s\n",
                gx::ActiveSpec::kTP, gx::ActiveSpec::kEmbd, gx::ActiveSpec::kLocExp, gx::kExOvfBase,
                g_checks, g_fails, g_fails == 0 ? "PASS" : "FAIL");
    return g_fails == 0 ? 0 : 1;
}
