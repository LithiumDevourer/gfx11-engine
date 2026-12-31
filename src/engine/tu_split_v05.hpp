// src/engine/tu_split_v05.hpp — v0.5.0 Track S5: `-fno-gpu-rdc` Host-Callable Multi-TU Split Contract
//
// Partitions `gfx11-engine` into 5 incremental translation units while preserving `-fno-gpu-rdc`
// across every `.hip` TU so `llvm-amdgpu` retains 100% intra-TU kernel inlining and 0 ABI register
// spill regressions (`SPILL_SUM <= 82`, `max_lds <= 65536`, `sizeof(gx::tp2::Args) == 1120`).
//
//   1. `tu_prefill`     (HIP `-fno-gpu-rdc`)  — chunked prefill, FlashQLA GDN, QSA, h11p/WMMA MoE
//   2. `tu_decode_core` (HIP `-fno-gpu-rdc`)  — T=1/batched decode, burst_exact, GPU sampler, rollback
//   3. `tu_mtp_df2`     (HIP `-fno-gpu-rdc`)  — MTP / DFlash-2 draft, TreeWY, ragged spec verify
//   4. `tu_serve_host`  (Pure C++20 `-march=x86-64-v3`, < 2.5 s rebuild) — HTTP, scheduler, radix cache,
//                                               JSON-schema PDA, HeteroMoE partitioner (zero HIP headers!)
//   5. `tu_main`        (HIP `-fno-gpu-rdc`)  — CLI driver, engine lifecycle, selftests, entrypoint
//
// Strict Boundary Invariant:
//   ALL cross-TU calls are HOST-CALLABLE ONLY (`__device__` symbols NEVER cross TU boundaries!).
//   Host ISA stays globally `-march=x86-64-v3` (`STRAY_NON_AVX512_SYMS == 0`; AVX-512 remains
//   strictly target-attributed inside `src/kernels/cpu_moe_avx512.hpp`).
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <type_traits>

#include "common/model_spec.hpp"

#ifndef GX_TU_SPLIT_ABI_VERSION
#define GX_TU_SPLIT_ABI_VERSION 0x00050001u
#endif

namespace gx {
namespace tu_split {

static constexpr uint32_t TU_SPLIT_ABI_VERSION  = GX_TU_SPLIT_ABI_VERSION;
static constexpr uint32_t kArgsExpectedSize     = 1120u;
static constexpr uint32_t kArgsExpectedAlign    = 8u;
static constexpr uint32_t kMaxAllowedSpillSum   = 82u;
static constexpr uint32_t kMaxAllowedLdsBytes   = 65536u;

enum class TuId : uint8_t {
    kTuPrefill    = 0,
    kTuDecodeCore = 1,
    kTuMtpDf2     = 2,
    kTuServeHost  = 3,
    kTuMain       = 4,
    kCount        = 5,
};

static constexpr size_t kTuCount = static_cast<size_t>(TuId::kCount);

enum class TuKind : uint8_t {
    kHipNoRdc      = 0,
    kPureHostCpp20 = 1,
};

struct TuDescriptor {
    TuId        id;
    const char* name;
    const char* obj_stem;
    const char* primary_owner;
    TuKind      kind;
    bool        requires_no_gpu_rdc;
    bool        allows_avx512_tu_wide;
    uint32_t    target_rebuild_sec_max;
};

static constexpr std::array<TuDescriptor, kTuCount> kTuTable = {{
    {
        TuId::kTuPrefill,
        "tu_prefill",
        "tu_prefill.o",
        "src/prefill/tp2_prefill.hip",
        TuKind::kHipNoRdc,
        true,
        false,
        15u,
    },
    {
        TuId::kTuDecodeCore,
        "tu_decode_core",
        "tu_decode_core.o",
        "src/kernels/tp2_fast_decode.hip",
        TuKind::kHipNoRdc,
        true,
        false,
        15u,
    },
    {
        TuId::kTuMtpDf2,
        "tu_mtp_df2",
        "tu_mtp_df2.o",
        "src/mtp/mtp_forward.hip",
        TuKind::kHipNoRdc,
        true,
        false,
        10u,
    },
    {
        TuId::kTuServeHost,
        "tu_serve_host",
        "tu_serve_host.o",
        "src/serve/http_server.hpp",
        TuKind::kPureHostCpp20,
        false,
        false,
        3u,
    },
    {
        TuId::kTuMain,
        "tu_main",
        "tu_main.o",
        "tests/test_tp2_fast.hip",
        TuKind::kHipNoRdc,
        true,
        false,
        12u,
    },
}};

static_assert(kTuTable[static_cast<size_t>(TuId::kTuPrefill)].kind == TuKind::kHipNoRdc,
              "tu_prefill must be compiled with -fno-gpu-rdc");
static_assert(kTuTable[static_cast<size_t>(TuId::kTuDecodeCore)].kind == TuKind::kHipNoRdc,
              "tu_decode_core must be compiled with -fno-gpu-rdc");
static_assert(kTuTable[static_cast<size_t>(TuId::kTuMtpDf2)].kind == TuKind::kHipNoRdc,
              "tu_mtp_df2 must be compiled with -fno-gpu-rdc");
static_assert(kTuTable[static_cast<size_t>(TuId::kTuServeHost)].kind == TuKind::kPureHostCpp20,
              "tu_serve_host must be pure C++20 -march=x86-64-v3");
static_assert(kTuTable[static_cast<size_t>(TuId::kTuMain)].kind == TuKind::kHipNoRdc,
              "tu_main must be compiled with -fno-gpu-rdc");

constexpr const TuDescriptor& tu_descriptor(TuId id) {
    return kTuTable[static_cast<size_t>(id)];
}

// Per-TU build-manifest POD emitted by each compiled object so link-time / startup checks can
// verify that all 5 TUs were compiled with matching Spec, ABI version, and `-fno-gpu-rdc`.
struct BuildManifest {
    uint32_t    abi_version;
    uint32_t    model_tp;
    uint32_t    model_layers;
    uint32_t    model_embd;
    uint32_t    model_n_experts;
    uint32_t    model_loc_exp;
    uint32_t    model_loc_vheads;
    uint32_t    model_loc_qheads;
    uint32_t    model_vocab;
    uint32_t    model_head_rows_loc;
    uint32_t    ex_ovf_base;
    uint32_t    tok_li_bytes;
    uint32_t    args_expected_size;
    uint32_t    args_expected_align;
    uint32_t    tu_count;
    uint8_t     tu_id;
    uint8_t     tu_kind;
    uint8_t     split_mode_enabled;
    uint8_t     gpu_rdc_enabled;     // MUST remain 0 (-fno-gpu-rdc invariant)
    const char* spec_name;
    const char* tu_name;
};

static_assert(std::is_standard_layout_v<BuildManifest>, "BuildManifest must be standard-layout");
static_assert(std::is_trivially_copyable_v<BuildManifest>, "BuildManifest must be trivially copyable");

template <typename Spec>
constexpr const char* canonical_spec_name() {
    if constexpr (std::is_same_v<Spec, gx::Qfn_TP2_Spec>) {
        return "Qfn_TP2_Spec";
    } else if constexpr (std::is_same_v<Spec, gx::Qfn_TP1_Spec>) {
        return "Qfn_TP1_Spec";
    } else if constexpr (std::is_same_v<Spec, gx::Qwen4_35B_TP2_Spec>) {
        return "Qwen4_35B_TP2_Spec";
    } else if constexpr (std::is_same_v<Spec, gx::Qwen4_35B_TP1_Spec>) {
        return "Qwen4_35B_TP1_Spec";
    } else if constexpr (std::is_same_v<Spec, gx::MuseGlimmer15_TP2_Spec>) {
        return "MuseGlimmer15_TP2_Spec";
    } else if constexpr (std::is_same_v<Spec, gx::MuseGlimmer15_TP1_Spec>) {
        return "MuseGlimmer15_TP1_Spec";
    } else if constexpr (std::is_same_v<Spec, gx::NemoChonk95B_TP2_Spec>) {
        return "NemoChonk95B_TP2_Spec";
    } else if constexpr (std::is_same_v<Spec, gx::NemoChonk95B_TP1_Spec>) {
        return "NemoChonk95B_TP1_Spec";
    } else if constexpr (std::is_same_v<Spec, gx::Hy41Flash_TP2_Spec>) {
        return "Hy41Flash_TP2_Spec";
    } else if constexpr (std::is_same_v<Spec, gx::Hy41Flash_TP1_Spec>) {
        return "Hy41Flash_TP1_Spec";
    } else if constexpr (std::is_same_v<Spec, gx::Glm53Flash_TP2_Spec>) {
        return "Glm53Flash_TP2_Spec";
    } else if constexpr (std::is_same_v<Spec, gx::Glm53Flash_TP1_Spec>) {
        return "Glm53Flash_TP1_Spec";
    } else if constexpr (std::is_same_v<Spec, gx::DeepSeekV41Flash_TP2_Spec>) {
        return "DeepSeekV41Flash_TP2_Spec";
    } else if constexpr (std::is_same_v<Spec, gx::DeepSeekV41Flash_TP1_Spec>) {
        return "DeepSeekV41Flash_TP1_Spec";
    } else {
        return "CustomSpec";
    }
}

template <typename Spec = gx::ActiveSpec>
constexpr BuildManifest make_build_manifest(TuId id, bool split_enabled =
#if defined(GX_BUILD_SPLIT) && (GX_BUILD_SPLIT != 0)
                                                 true
#else
                                                 false
#endif
) {
    const TuDescriptor& desc = kTuTable[static_cast<size_t>(id)];
    constexpr uint32_t kRecLocHeads = []() constexpr -> uint32_t {
        if constexpr (requires { Spec::kGdpLayers; Spec::kLocGdpHeads; }) {
            if constexpr (Spec::kGdpLayers > 0) return static_cast<uint32_t>(Spec::kLocGdpHeads);
        }
        return static_cast<uint32_t>(Spec::kLocVHeads);
    }();
    return BuildManifest{
        TU_SPLIT_ABI_VERSION,
        static_cast<uint32_t>(Spec::kTP),
        static_cast<uint32_t>(Spec::kLayers),
        static_cast<uint32_t>(Spec::kEmbd),
        static_cast<uint32_t>(Spec::kNExperts),
        static_cast<uint32_t>(Spec::kLocExp),
        kRecLocHeads,
        static_cast<uint32_t>(Spec::kLocQHeads),
        static_cast<uint32_t>(Spec::kVocab),
        static_cast<uint32_t>(Spec::kHeadRowsLoc),
        static_cast<uint32_t>((Spec::kLocExp > 256) ? 512 : 256),
        static_cast<uint32_t>((Spec::kLocExp > 256) ? sizeof(uint16_t) : sizeof(uint8_t)),
        kArgsExpectedSize,
        kArgsExpectedAlign,
        static_cast<uint32_t>(kTuCount),
        static_cast<uint8_t>(desc.id),
        static_cast<uint8_t>(desc.kind),
        static_cast<uint8_t>(split_enabled ? 1u : 0u),
        0u,
        canonical_spec_name<Spec>(),
        desc.name,
    };
}

constexpr bool validate_manifest(const BuildManifest& m) {
    if (m.abi_version != TU_SPLIT_ABI_VERSION) return false;
    if (m.gpu_rdc_enabled != 0u) return false;
    if (m.args_expected_size != kArgsExpectedSize) return false;
    if (m.args_expected_align != kArgsExpectedAlign) return false;
    if (m.tu_count != static_cast<uint32_t>(kTuCount)) return false;
    if (m.tu_id >= static_cast<uint8_t>(TuId::kCount)) return false;
    if (m.model_tp != 1u && m.model_tp != 2u) return false;
    if (m.model_loc_exp * m.model_tp != m.model_n_experts) return false;
    if (m.model_head_rows_loc * m.model_tp != m.model_vocab) return false;
    if (m.model_loc_vheads > static_cast<uint32_t>(gx::kMaxLocVHeads)) return false;
    if (m.model_loc_qheads > static_cast<uint32_t>(gx::kMaxLocQHeads)) return false;
    if (m.model_loc_exp > m.ex_ovf_base) return false;
    const uint32_t expect_tok_li_bytes = (m.model_loc_exp > 256u) ? 2u : 1u;
    if (m.tok_li_bytes != expect_tok_li_bytes) return false;
    return true;
}

constexpr bool manifests_abi_compatible(const BuildManifest& a, const BuildManifest& b) {
    if (!validate_manifest(a) || !validate_manifest(b)) return false;
    return a.abi_version         == b.abi_version &&
           a.model_tp            == b.model_tp &&
           a.model_layers        == b.model_layers &&
           a.model_embd          == b.model_embd &&
           a.model_n_experts     == b.model_n_experts &&
           a.model_loc_exp       == b.model_loc_exp &&
           a.model_loc_vheads    == b.model_loc_vheads &&
           a.model_loc_qheads    == b.model_loc_qheads &&
           a.model_vocab         == b.model_vocab &&
           a.model_head_rows_loc == b.model_head_rows_loc &&
           a.ex_ovf_base         == b.ex_ovf_base &&
           a.tok_li_bytes        == b.tok_li_bytes &&
           a.args_expected_size  == b.args_expected_size &&
           a.args_expected_align == b.args_expected_align &&
           a.gpu_rdc_enabled     == b.gpu_rdc_enabled;
}

inline bool verify_tu_manifests(const BuildManifest* const* manifests, size_t n) {
    if (!manifests || n == 0 || !manifests[0]) return false;
    if (!validate_manifest(*manifests[0])) return false;
    for (size_t i = 1; i < n; ++i) {
        if (!manifests[i]) return false;
        if (!manifests_abi_compatible(*manifests[0], *manifests[i])) return false;
    }
    return true;
}

// ---------------------------------------------------------------------------
// Opaque Host-Callable Cross-TU Boundary Descriptors (zero HIP header leakage)
// ---------------------------------------------------------------------------
// Type-erased handles so `tu_serve_host` compiles purely as C++20 `-march=x86-64-v3`
// without including `<hip/hip_runtime.h>`, while HIP TUs cast cleanly to `hipStream_t`
// / `Engine*` / `MultiSlotDesc*`.
using OpaqueStream = void*;
using OpaqueEngine = void*;

struct PrefillLaunchCtx {
    OpaqueEngine engine;
    int32_t      slot_id;
    int32_t      chunk_pos0;
    int32_t      chunk_len;
    const int32_t* token_ids;
    const void*  vis_plan;       // optional const gx::vis::ContBatchVisPrefillPlan*
    uint32_t     flags;
    uint32_t     reserved;
};

struct DecodeCoreLaunchCtx {
    OpaqueEngine engine;
    int32_t      n_tokens;       // T == 1 (Tier-1) or T >= 2 (batched / ragged / hybrid)
    int32_t      n_active_slots;
    const void*  batch_desc;     // MultiSlotDesc* / RaggedPackDesc* / HybridTickPlan*
    const void*  sampler_desc;   // GpuPenaltyDesc* / VocabBitmaskDesc*
    uint32_t     flags;
    uint32_t     reserved;
};

struct MtpDf2LaunchCtx {
    OpaqueEngine engine;
    int32_t      slot_id;
    int32_t      draft_depth;
    int32_t      mode;           // 0=off, 1=MTP, 2=DFlash-2, 3=TreeWY/Ragged
    int32_t*     out_draft_ids;
    float*       out_draft_probs;
    uint32_t     flags;
    uint32_t     reserved;
};

struct ServeHostCtx {
    OpaqueEngine engine;
    const char*  bind_host;
    int32_t      bind_port;
    int32_t      max_batch;
    uint32_t     v05_feature_mask;
    uint32_t     reserved;
};

// Host-callable cross-TU entrypoints (implemented by their respective TUs when GX_BUILD_SPLIT=1).
// Never call __device__ functions across these boundaries!
extern "C" {

const BuildManifest* gx_tu_prefill_manifest(void);
const BuildManifest* gx_tu_decode_core_manifest(void);
const BuildManifest* gx_tu_mtp_df2_manifest(void);
const BuildManifest* gx_tu_serve_host_manifest(void);
const BuildManifest* gx_tu_main_manifest(void);

int gx_tu_prefill_run_chunk(const PrefillLaunchCtx* ctx);
int gx_tu_decode_core_step_t1(const DecodeCoreLaunchCtx* ctx);
int gx_tu_decode_core_step_batch(const DecodeCoreLaunchCtx* ctx);
int gx_tu_mtp_df2_draft_step(const MtpDf2LaunchCtx* ctx);
int gx_tu_serve_host_run_loop(const ServeHostCtx* ctx);

}  // extern "C"

}  // namespace tu_split
}  // namespace gx
