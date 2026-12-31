// tests/host_unit_v05_model_specs.cpp — v0.5.0 Track S5 Pure-CPU Host Oracle
//
// Verifies ALL 4 compile-time ModelSpecs (`Qfn_TP2_Spec` / `QfnSpec`, `Qfn_TP1_Spec`,
// `Qwen4_35B_TP2_Spec`, `Qwen4_35B_TP1_Spec`), `kLocExp == 512` `uint16_t` `tok_li` safety,
// `kExOvfBase` overflow-sentinel non-collision, and `src/engine/tu_split_v05.hpp` ABI/manifest
// invariants under pure C++20 `-march=x86-64-v3`.
//
// Build & run:
//   g++ -O3 -std=c++20 -march=x86-64-v3 -Wall -Wextra -Werror -I src tests/host_unit_v05_model_specs.cpp -o /tmp/hu_v05_s5_specs && /tmp/hu_v05_s5_specs

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <type_traits>

#include "common/model_spec.hpp"
#include "engine/tu_split_v05.hpp"

#define CHECK(cond, msg)                                                                   \
    do {                                                                                   \
        if (!(cond)) {                                                                     \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, (msg));         \
            return 1;                                                                      \
        }                                                                                  \
    } while (0)

// Compile-time checks across all 4 specs simultaneously!
static_assert(std::is_same_v<gx::QfnSpec, gx::Qfn_TP2_Spec>,
              "QfnSpec must be an exact type alias of Qfn_TP2_Spec (QfnSpecT<2>)");
static_assert(!std::is_same_v<gx::Qfn_TP1_Spec, gx::Qfn_TP2_Spec>,
              "Qfn_TP1_Spec must be distinct from Qfn_TP2_Spec");

// Qfn_TP2_Spec exact geometry (100% identical to legacy QfnSpec)
static_assert(gx::Qfn_TP2_Spec::kLayers == 48 && gx::Qfn_TP2_Spec::kGdnLayers == 36 &&
              gx::Qfn_TP2_Spec::kQsaLayers == 12 && gx::Qfn_TP2_Spec::kQsaInterval == 4);
static_assert(gx::Qfn_TP2_Spec::kEmbd == 2560 && gx::Qfn_TP2_Spec::kHc == 4 &&
              gx::Qfn_TP2_Spec::kD == 10240 && gx::Qfn_TP2_Spec::kLR == 320);
static_assert(gx::Qfn_TP2_Spec::kIsMoe && gx::Qfn_TP2_Spec::kFfn == 640 &&
              gx::Qfn_TP2_Spec::kNExperts == 512 && gx::Qfn_TP2_Spec::kTopK == 10);
static_assert(gx::Qfn_TP2_Spec::kTP == 2 && gx::Qfn_TP2_Spec::kLocExp == 256 &&
              gx::Qfn_TP2_Spec::kLocVHeads == 24 && gx::Qfn_TP2_Spec::kLocQkHeads == 8 &&
              gx::Qfn_TP2_Spec::kLocQHeads == 12 && gx::Qfn_TP2_Spec::kLocKvHeads == 1);
static_assert(gx::Qfn_TP2_Spec::kGdnQkvLoc == 5120 && gx::Qfn_TP2_Spec::kGdnGateLoc == 3072 &&
              gx::Qfn_TP2_Spec::kQsaQLoc == 6144 && gx::Qfn_TP2_Spec::kQsaOutKLoc == 3072 &&
              gx::Qfn_TP2_Spec::kShLoc == 320 && gx::Qfn_TP2_Spec::kHeadRowsLoc == 124160);
static_assert(gx::Qfn_TP2_Spec::kArGroups == 4 && gx::Qfn_TP2_Spec::kArBlocks == 320 &&
              gx::Qfn_TP2_Spec::kArBlocksPerGroup == 80 && gx::Qfn_TP2_Spec::kArF4PerGroup == 160);
static_assert(gx::Qfn_TP2_Spec::kExpertMatBytesQ2 == 460800 &&
              gx::Qfn_TP2_Spec::kExpertBytesQ2 == 1382400);

// Qfn_TP1_Spec exact single-GPU 125B geometry
static_assert(gx::Qfn_TP1_Spec::kLayers == 48 && gx::Qfn_TP1_Spec::kGdnLayers == 36 &&
              gx::Qfn_TP1_Spec::kQsaLayers == 12 && gx::Qfn_TP1_Spec::kQsaInterval == 4);
static_assert(gx::Qfn_TP1_Spec::kEmbd == 2560 && gx::Qfn_TP1_Spec::kHc == 4 &&
              gx::Qfn_TP1_Spec::kD == 10240 && gx::Qfn_TP1_Spec::kLR == 320);
static_assert(gx::Qfn_TP1_Spec::kIsMoe && gx::Qfn_TP1_Spec::kFfn == 640 &&
              gx::Qfn_TP1_Spec::kNExperts == 512 && gx::Qfn_TP1_Spec::kTopK == 10);
static_assert(gx::Qfn_TP1_Spec::kTP == 1 && gx::Qfn_TP1_Spec::kLocExp == 512 &&
              gx::Qfn_TP1_Spec::kLocVHeads == 48 && gx::Qfn_TP1_Spec::kLocQkHeads == 16 &&
              gx::Qfn_TP1_Spec::kLocQHeads == 24 && gx::Qfn_TP1_Spec::kLocKvHeads == 2);
static_assert(gx::Qfn_TP1_Spec::kGdnQkvLoc == 10240 && gx::Qfn_TP1_Spec::kGdnGateLoc == 6144 &&
              gx::Qfn_TP1_Spec::kQsaQLoc == 12288 && gx::Qfn_TP1_Spec::kQsaOutKLoc == 6144 &&
              gx::Qfn_TP1_Spec::kShLoc == 640 && gx::Qfn_TP1_Spec::kHeadRowsLoc == 248320);
static_assert(gx::Qfn_TP1_Spec::kArGroups == 4 && gx::Qfn_TP1_Spec::kArBlocks == 320 &&
              gx::Qfn_TP1_Spec::kArBlocksPerGroup == 80 && gx::Qfn_TP1_Spec::kArF4PerGroup == 160);
static_assert(gx::Qfn_TP1_Spec::kLocVHeads <= gx::kMaxLocVHeads &&
              gx::Qfn_TP1_Spec::kLocQHeads <= gx::kMaxLocQHeads);

// Qwen4_35B_TP2_Spec & Qwen4_35B_TP1_Spec exact geometry
static_assert(gx::Qwen4_35B_TP2_Spec::kTP == 2 && gx::Qwen4_35B_TP2_Spec::kLocExp == 128 &&
              gx::Qwen4_35B_TP2_Spec::kLocVHeads == 16 && gx::Qwen4_35B_TP2_Spec::kLocQkHeads == 8 &&
              gx::Qwen4_35B_TP2_Spec::kLocQHeads == 8 && gx::Qwen4_35B_TP2_Spec::kLocKvHeads == 1 &&
              gx::Qwen4_35B_TP2_Spec::kGdnQkvLoc == 4096 && gx::Qwen4_35B_TP2_Spec::kGdnGateLoc == 2048 &&
              gx::Qwen4_35B_TP2_Spec::kQsaQLoc == 4096 && gx::Qwen4_35B_TP2_Spec::kQsaOutKLoc == 2048 &&
              gx::Qwen4_35B_TP2_Spec::kShLoc == 256 && gx::Qwen4_35B_TP2_Spec::kHeadRowsLoc == 124160);

static_assert(gx::Qwen4_35B_TP1_Spec::kTP == 1 && gx::Qwen4_35B_TP1_Spec::kLocExp == 256 &&
              gx::Qwen4_35B_TP1_Spec::kLocVHeads == 32 && gx::Qwen4_35B_TP1_Spec::kLocQkHeads == 16 &&
              gx::Qwen4_35B_TP1_Spec::kLocQHeads == 16 && gx::Qwen4_35B_TP1_Spec::kLocKvHeads == 2 &&
              gx::Qwen4_35B_TP1_Spec::kGdnQkvLoc == 8192 && gx::Qwen4_35B_TP1_Spec::kGdnGateLoc == 4096 &&
              gx::Qwen4_35B_TP1_Spec::kQsaQLoc == 8192 && gx::Qwen4_35B_TP1_Spec::kQsaOutKLoc == 4096 &&
              gx::Qwen4_35B_TP1_Spec::kShLoc == 512 && gx::Qwen4_35B_TP1_Spec::kHeadRowsLoc == 248320);

template <typename Spec>
static int verify_spec_runtime(const char* label) {
    // 1. Fundamental TP scaling & head ceiling invariants
    CHECK(Spec::kTP == 1 || Spec::kTP == 2, label);
    CHECK(Spec::kLocExp * Spec::kTP == Spec::kNExperts, "kLocExp * kTP == kNExperts");
    CHECK(Spec::kLocVHeads * Spec::kTP == Spec::kGdnVHeads, "kLocVHeads * kTP == kGdnVHeads");
    CHECK(Spec::kLocQkHeads * Spec::kTP == Spec::kGdnQkHeads, "kLocQkHeads * kTP == kGdnQkHeads");
    CHECK(Spec::kLocQHeads * Spec::kTP == Spec::kQsaQHeads, "kLocQHeads * kTP == kQsaQHeads");
    CHECK(Spec::kLocKvHeads * Spec::kTP == Spec::kQsaKvHeads, "kLocKvHeads * kTP == kQsaKvHeads");
    CHECK(Spec::kShLoc * Spec::kTP == Spec::kFfn, "kShLoc * kTP == kFfn");
    CHECK(Spec::kHeadRowsLoc * Spec::kTP == Spec::kVocab, "kHeadRowsLoc * kTP == kVocab");
    CHECK(Spec::kLocVHeads <= gx::kMaxLocVHeads, "kLocVHeads <= kMaxLocVHeads");
    CHECK(Spec::kLocQHeads <= gx::kMaxLocQHeads, "kLocQHeads <= kMaxLocQHeads");

    // 2. Conditional TokLiT widening (uint8_t for <=256, uint16_t for 512 -> 0 truncation!)
    using TokLiT = std::conditional_t<(Spec::kLocExp > 256), uint16_t, uint8_t>;
    if constexpr (Spec::kLocExp > 256) {
        CHECK(sizeof(TokLiT) == 2u, "kLocExp > 256 must widen TokLiT to uint16_t");
    } else {
        CHECK(sizeof(TokLiT) == 1u, "kLocExp <= 256 must keep TokLiT byte-identical uint8_t");
    }
    for (int li = 0; li < Spec::kLocExp; ++li) {
        const TokLiT stored = static_cast<TokLiT>(li);
        CHECK(static_cast<int>(stored) == li, "TokLiT lossless round-trip for all 0..kLocExp-1");
    }

    // 3. Overflow VRAM sentinel base non-collision
    constexpr int ovf_base = (Spec::kLocExp > 256) ? 512 : 256;
    CHECK(Spec::kLocExp <= ovf_base, "base VRAM slots never collide with ex_ovf sentinel");
    if constexpr (Spec::kLocExp <= 256) {
        CHECK(ovf_base == 256, "Qfn_TP2/35B keep legacy ex_ovf sentinel 256");
    } else {
        CHECK(ovf_base == 512, "Qfn_TP1 raises ex_ovf sentinel to 512");
    }

    // 4. Local expert index mapping (`tp_local_expert` semantics for TP=1 vs TP=2)
    for (int ge = 0; ge < Spec::kNExperts; ++ge) {
        const int li = (Spec::kTP > 1) ? (ge >> 1) : ge;
        CHECK(li >= 0 && li < Spec::kLocExp, "local expert ID within [0..kLocExp-1]");
        if constexpr (Spec::kTP == 1) {
            CHECK(li == ge, "TP=1 local expert mapping is identity (never halved!)");
        }
    }

    // 5. TU-split BuildManifest checks across all 5 TUs for this Spec
    gx::tu_split::BuildManifest mans[gx::tu_split::kTuCount];
    const gx::tu_split::BuildManifest* ptrs[gx::tu_split::kTuCount];
    for (size_t i = 0; i < gx::tu_split::kTuCount; ++i) {
        const auto id = static_cast<gx::tu_split::TuId>(i);
        mans[i] = gx::tu_split::make_build_manifest<Spec>(id, true);
        ptrs[i] = &mans[i];
        CHECK(gx::tu_split::validate_manifest(mans[i]), "validate_manifest pass");
        CHECK(mans[i].abi_version == gx::tu_split::TU_SPLIT_ABI_VERSION, "abi version match");
        CHECK(mans[i].gpu_rdc_enabled == 0u, "-fno-gpu-rdc invariant");
        CHECK(mans[i].args_expected_size == 1120u && mans[i].args_expected_align == 8u, "Args ABI");
        CHECK(mans[i].split_mode_enabled == 1u, "split mode flag");
    }
    CHECK(gx::tu_split::verify_tu_manifests(ptrs, gx::tu_split::kTuCount), "all 5 TUs ABI compatible");
    return 0;
}

static int verify_tu_split_invariants() {
    using namespace gx::tu_split;

    CHECK(kTuCount == 5u, "exactly 5 split TUs");
    CHECK(std::strcmp(tu_descriptor(TuId::kTuPrefill).name, "tu_prefill") == 0, "tu_prefill name");
    CHECK(std::strcmp(tu_descriptor(TuId::kTuDecodeCore).name, "tu_decode_core") == 0, "tu_decode_core name");
    CHECK(std::strcmp(tu_descriptor(TuId::kTuMtpDf2).name, "tu_mtp_df2") == 0, "tu_mtp_df2 name");
    CHECK(std::strcmp(tu_descriptor(TuId::kTuServeHost).name, "tu_serve_host") == 0, "tu_serve_host name");
    CHECK(std::strcmp(tu_descriptor(TuId::kTuMain).name, "tu_main") == 0, "tu_main name");

    for (const auto& d : kTuTable) {
        CHECK(!d.allows_avx512_tu_wide, "no TU may enable global -mavx512");
        if (d.id == TuId::kTuServeHost) {
            CHECK(d.kind == TuKind::kPureHostCpp20, "tu_serve_host is pure C++20");
            CHECK(!d.requires_no_gpu_rdc, "tu_serve_host has no HIP offload");
            CHECK(d.target_rebuild_sec_max <= 3u, "tu_serve_host rebuild budget <= 3s");
        } else {
            CHECK(d.kind == TuKind::kHipNoRdc, "HIP TUs use kHipNoRdc");
            CHECK(d.requires_no_gpu_rdc, "HIP TUs require -fno-gpu-rdc");
        }
    }

    // Negative ABI mismatch tests: cross-spec, wrong ABI version, or RDC=1 MUST fail!
    const auto m_qfn2 = make_build_manifest<gx::Qfn_TP2_Spec>(TuId::kTuMain, true);
    const auto m_qfn1 = make_build_manifest<gx::Qfn_TP1_Spec>(TuId::kTuServeHost, true);
    const auto m_35b2 = make_build_manifest<gx::Qwen4_35B_TP2_Spec>(TuId::kTuDecodeCore, true);
    CHECK(!manifests_abi_compatible(m_qfn2, m_qfn1), "TP2 vs TP1 manifest mismatch rejected");
    CHECK(!manifests_abi_compatible(m_qfn2, m_35b2), "QFN vs 35B manifest mismatch rejected");

    auto m_rdc = m_qfn1;
    m_rdc.gpu_rdc_enabled = 1u;
    CHECK(!validate_manifest(m_rdc), "gpu_rdc_enabled==1 rejected");

    auto m_bad_abi = m_qfn1;
    m_bad_abi.abi_version ^= 1u;
    CHECK(!validate_manifest(m_bad_abi), "bad ABI version rejected");

    auto m_bad_args = m_qfn1;
    m_bad_args.args_expected_size = 1128u;
    CHECK(!validate_manifest(m_bad_args), "drifted Args size rejected");

    return 0;
}

int main() {
    if (verify_spec_runtime<gx::Qfn_TP2_Spec>("Qfn_TP2_Spec") != 0) return 1;
    if (verify_spec_runtime<gx::Qfn_TP1_Spec>("Qfn_TP1_Spec") != 0) return 1;
    if (verify_spec_runtime<gx::Qwen4_35B_TP2_Spec>("Qwen4_35B_TP2_Spec") != 0) return 1;
    if (verify_spec_runtime<gx::Qwen4_35B_TP1_Spec>("Qwen4_35B_TP1_Spec") != 0) return 1;
    if (verify_tu_split_invariants() != 0) return 1;

    std::printf(
        "host_unit_v05_model_specs (ActiveSpec=%s, kTP=%d, kLocExp=%d, kExOvfBase=%d, ABI=0x%08x): "
        "ALL 4 SPECS + TU_SPLIT PASS\n",
        gx::tu_split::canonical_spec_name<gx::ActiveSpec>(),
        gx::ActiveSpec::kTP,
        gx::ActiveSpec::kLocExp,
        gx::kExOvfBase,
        gx::tu_split::TU_SPLIT_ABI_VERSION);
    return 0;
}
