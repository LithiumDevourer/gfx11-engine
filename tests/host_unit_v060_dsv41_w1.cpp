// tests/host_unit_v060_dsv41_w1.cpp — Exhaustive Wave D1 Host Oracle for DeepSeek-V4.1-Flash-1214.
//
// Compile & run:
//   g++ -O3 -std=c++20 -march=x86-64-v3 -Wall -Wextra -Werror -pthread -I src tests/host_unit_v060_dsv41_w1.cpp -o /tmp/hu_dsv41_w1 -lm && /tmp/hu_dsv41_w1
//
// Suites:
//   Suite 1: 40-layer CED schedule, 1,043 backbone / 78 DSpark / 298 deepseek41v vision skip,
//            8.53/277.48 GiB + 890 B/tok + 10.0 MiB budgets, CED post-L20 prune, Catch #10 lock.
//   Suite 2: RMSNorm(eps=1e-20f) near-zero precision & Raw SWA / YaRN NORM RoPE + derope invertibility.
//   Suite 3: CSA2 2:1/1:1 compressor, FP4 E2M1+E4M3 KV (288 B/row), L20 2048x8 cand filter,
//            CSA2 dual-cache attention + attn_sinks + derope, & grouped o_lora (8x1024).
//   Suite 4: 2/3/4-gram Engram hashing (24 cols/layer, pad=2, DEAD prop) & RMS-dot-sqrt gate.
//   Suite 5: sqrtsoftplus dual-VL router (384/6, scale=1.5), MXFP4 clamped SwiGLU (10.0f),
//            Single-Pass mHC (Sinkhorn-20, eps=1e-20), & DSpark Markov-256 + conf_proj.
//   Suite 6: UD-Q2_K_XL & UD-IQ1_S quant decoders (kT_Q2_K=10 84B != kT_Q2_0=42 72B,
//            kT_IQ2_XXS=16 66B, kT_IQ2_XS=17 74B, kT_IQ1_S=19 50B): unaligned +0..+3 exact decode,
//            quant_all == iq_decode == GGML formula, and CpuMoePool scalar==AVX2==AVX512 (0 bit diffs!).
//   Suite 7: Dsv41CardRuntime ABI, synthetic "deepseek41" GGUF meta + 298 vision skip,
//            real ple_uring::Ring::read_engram_odirect() O_DIRECT/pread round-trip,
//            M32 --pf-loan Dsv41PfLoanBridge (17.93 MiB/expert, 32..168 slots, notify_uc_staging_used,
//            FNV-1a exact restore), & DSpark DICE DIFF==0 verifier parity.

#define GX_CPU_MOE_HOST_ONLY_DOT_TEST 1

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <random>
#include <string>
#include <unistd.h>
#include <vector>

#include "common/iq_decode.hpp"
#include "common/quant_all.hpp"
#include "common/quant_blocks.hpp"
#include "cuda/cu_moe_api.h"
#include "kernels/cpu_moe_avx512.hpp"
#include "kernels/csa2_dual_attn.cuh"
#include "kernels/dsv41_engram_moe.cuh"
#include "kernels/dsv41_forward.hip"
#include "kernels/dsv41_spec.hpp"
#include "kernels/hc4_residual.cuh"
#include "kernels/mxfp4_rdna3.cuh"
#include "loader/gguf_pack.hpp"
#include "loader/q2_model_loader.hpp"

namespace {

static inline uint32_t f32_bits(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    return u;
}

static inline float max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
    assert(a.size() == b.size());
    float mx = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) {
        const float d = std::fabs(a[i] - b[i]);
        if (d > mx) mx = d;
    }
    return mx;
}

static inline size_t count_bit_diffs(const std::vector<float>& a, const std::vector<float>& b) {
    assert(a.size() == b.size());
    size_t n = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        if (f32_bits(a[i]) != f32_bits(b[i])) ++n;
    }
    return n;
}

static inline uint16_t encode_f16_safe(float f) {
    // Simple IEEE-754 float32 -> finite normal float16 helper for deterministic synthetic blocks
    uint32_t x = f32_bits(f);
    uint32_t s = (x >> 16) & 0x8000u;
    int32_t  e = static_cast<int32_t>((x >> 23) & 0xFFu) - 127 + 15;
    uint32_t m = x & 0x7FFFFFu;
    if (e <= 0) return static_cast<uint16_t>(s);
    if (e >= 31) return static_cast<uint16_t>(s | 0x7BFFu);
    return static_cast<uint16_t>(s | (static_cast<uint32_t>(e) << 10) | (m >> 13));
}

// ============================================================================
// Suite 1: 40-Layer Schedule, 1,043 / 78 / 298 Tensor Inventories, Budgets & CED
// ============================================================================
static void test_suite1_schedule_inventory_and_ced() {
    using Spec = gx::dsv41::Dsv41_TP2_Spec;
    using Base = Spec::Base;

    // Audit Catch #10 compile-time & runtime lock: BOTH target & DSpark MUST use RopeKind::kNorm!
    static_assert(gx::DeepSeekV41Flash_TP2_Spec::kRopeKind == gx::RopeKind::kNorm);
    static_assert(gx::DeepSeekV41Flash_TP2_Spec::kDrafterRopeKind == gx::RopeKind::kNorm);
    static_assert(gx::DeepSeekV41Flash_TP1_Spec::kRopeKind == gx::RopeKind::kNorm);
    static_assert(gx::DeepSeekV41Flash_TP1_Spec::kDrafterRopeKind == gx::RopeKind::kNorm);
    static_assert(gx::dsv41::DsparkSpec::kRopeKind == gx::RopeKind::kNorm);

    assert(Spec::kLayers == 40);
    assert(Spec::kFirstDenseLayers == 0 && Spec::kMoeLayers == 40 && Spec::kFfn == 2304);
    assert(Spec::kGlobalKvOwners == 4 && Spec::kIdxOwners == 8 && Spec::kIdxTopK == 512);
    assert(Spec::kVerifiedRopeKind == gx::RopeKind::kNorm);
    assert(Spec::kVerifiedDrafterRopeKind == gx::RopeKind::kNorm);
    assert(gx::dsv41::quant_block_elems(gx::dsv41::QuantType::kIQ2_XS) == 256);
    assert(gx::dsv41::quant_block_bytes(gx::dsv41::QuantType::kIQ2_XS) == 74);

    for (int L = 0; L < 40; ++L) {
        const auto d = Base::layer_desc(L);
        assert(d.ffn == gx::FfnKind::kStandardMoE);
        assert(d.moe_slot == L);
        assert(d.swa_kv_slot == L);
        if (L < 2) {
            assert(Spec::is_pure_swa(L));
            assert(d.attn == gx::AttnKind::kSwaGqa);
            assert(d.compress_ratio == 0);
            assert(d.global_kv_slot == -1 && d.idx_cache_slot == -1);
        } else {
            assert(!Spec::is_pure_swa(L));
            assert(d.compress_ratio == (L < 20 ? 2 : 1));
            assert(d.is_encoder == (L < 20));
            const bool kvo = (L == 2 || L == 8 || L == 14 || L == 20);
            const bool ixo = (kvo || L == 24 || L == 28 || L == 32 || L == 36);
            assert(Spec::is_kv_owner(L) == kvo);
            assert(Spec::is_idx_owner(L) == ixo);
            if (kvo) {
                assert(d.attn == gx::AttnKind::kCsa2Full && d.kv_owner_layer == -1);
            } else if (ixo) {
                assert(d.attn == gx::AttnKind::kCsa2Reindex && d.kv_owner_layer == 20);
            } else {
                assert(d.attn == gx::AttnKind::kCsa2Reuse && d.kv_owner_layer >= 2);
            }
        }
        assert(Spec::is_engram_layer(L) == (L == 1 || L == 14));
        assert(Spec::is_cand_source(L) == (L == 20));
        assert(Spec::uses_cand_filter(L) == (L == 24 || L == 28 || L == 32 || L == 36));
    }

    // Enumerate & classify ALL 1,043 backbone GGUF tensors!
    std::vector<std::string> backbone_names = {
        "token_embd.weight", "output.weight", "output_norm.weight", "per_layer_token_embd.weight"
    };
    const char* base_sufs[25] = {
        "attn_norm.weight", "attn_sinks.weight", "attn_q_a.weight", "attn_q_a_norm.weight",
        "attn_q_b.weight", "attn_kv.weight", "attn_kv_a_norm.weight",
        "attn_output_a.weight", "attn_output_b.weight",
        "hc_attn_fn.weight", "hc_attn_base.weight", "hc_attn_scale.weight",
        "hc_ffn_fn.weight", "hc_ffn_base.weight", "hc_ffn_scale.weight",
        "ffn_norm.weight", "ffn_gate_inp.weight", "exp_probs_b.bias", "exp_probs_b_vl.bias",
        "ffn_gate_exps.weight", "ffn_down_exps.weight", "ffn_up_exps.weight",
        "ffn_gate_shexp.weight", "ffn_down_shexp.weight", "ffn_up_shexp.weight"
    };
    for (int L = 0; L < 40; ++L) {
        const std::string pfx = "blk." + std::to_string(L) + ".";
        for (const char* s : base_sufs) backbone_names.push_back(pfx + s);
        if (Spec::is_engram_layer(L)) {
            backbone_names.push_back(pfx + "engram_kv.weight");
            backbone_names.push_back(pfx + "engram_gate.weight");
        }
        if (Spec::is_kv_owner(L)) {
            backbone_names.push_back(pfx + "attn_compressor_kv.weight");
            backbone_names.push_back(pfx + "attn_compressor_norm.weight");
            if (Spec::compress_ratio(L) > 1) backbone_names.push_back(pfx + "attn_compressor_gate.weight");
            backbone_names.push_back(pfx + "indexer.attn_k.weight");
            backbone_names.push_back(pfx + "indexer.k_norm.weight");
            backbone_names.push_back(pfx + "indexer.attn_q_b.weight");
            backbone_names.push_back(pfx + "indexer.proj.weight");
        } else if (Spec::is_idx_owner(L)) {
            backbone_names.push_back(pfx + "indexer.attn_q_b.weight");
            backbone_names.push_back(pfx + "indexer.proj.weight");
        }
    }
    assert(static_cast<int>(backbone_names.size()) == Spec::kBackboneTotalTensors);
    int n_pinned = 0, n_tiered = 0, n_lazy = 0;
    for (const auto& nm : backbone_names) {
        const auto c = gx::dsv41::classify_dsv41_tensor(nm);
        assert(c.valid && c.role != gx::dsv41::TensorRole::kUnknown);
        if (c.tier == gx::dsv41::ResidencyTier::kPinnedVram) ++n_pinned;
        else if (c.tier == gx::dsv41::ResidencyTier::kTieredMoe) ++n_tiered;
        else if (c.tier == gx::dsv41::ResidencyTier::kLazyNvme) ++n_lazy;
    }
    assert(n_tiered == 120 && n_lazy == 1 && n_pinned == 922);
    assert(!gx::dsv41::classify_dsv41_tensor("blk.20.attn_compressor_gate.weight").valid);
    assert(!gx::dsv41::classify_dsv41_tensor("blk.0.engram_kv.weight").valid);

    // Enumerate & classify ALL 78 DSpark tensors!
    std::vector<std::string> dspark_names = {
        "fc.weight", "hidden_norm.weight", "output_norm.weight",
        "markov_w1.weight", "markov_w2.weight", "conf_proj.weight"
    };
    for (int L = 0; L < 3; ++L) {
        const std::string pfx = "blk." + std::to_string(L) + ".";
        for (const char* s : base_sufs) {
            if (std::string_view(s) == "exp_probs_b_vl.bias") continue;
            dspark_names.push_back(pfx + s);
        }
    }
    assert(static_cast<int>(dspark_names.size()) == gx::dsv41::DsparkSpec::kTotalTensors);
    for (const auto& nm : dspark_names) assert(gx::dsv41::classify_dspark_tensor(nm).valid);
    assert(!gx::dsv41::classify_dspark_tensor("blk.0.exp_probs_b_vl.bias").valid);

    // Enumerate & verify ALL 298 deepseek41v mmproj vision tensors are skipped!
    std::vector<std::string> vis_names = {
        "mm.1.weight", "mm.1.bias", "mm.2.weight", "mm.2.bias",
        "v.post_ln.weight", "v.patch_embd.weight", "v.patch_embd.bias",
        "v.token_embd.img_start", "v.token_embd.img_end", "v.image_newline"
    };
    const char* vis_sufs[9] = {
        "attn_out.weight", "attn_out.bias", "attn_qkv.weight", "attn_qkv.bias",
        "ffn_gate.weight", "ffn_up.weight", "ffn_down.weight", "ln1.weight", "ln2.weight"
    };
    for (int L = 0; L < 32; ++L) {
        const std::string pfx = "v.blk." + std::to_string(L) + ".";
        for (const char* s : vis_sufs) vis_names.push_back(pfx + s);
    }
    assert(static_cast<int>(vis_names.size()) == gx::dsv41::VisionMmprojSkipDesc::kTotalTensors);
    for (const auto& nm : vis_names) {
        assert(gx::dsv41::is_vision_tensor_to_skip(nm));
        const auto c = gx::dsv41::classify_dsv41_tensor(nm);
        assert(c.valid && c.role == gx::dsv41::TensorRole::kVisionSkip && c.tier == gx::dsv41::ResidencyTier::kSkip);
    }

    // Exact rig memory & KV budgets
    const auto b_q8e = gx::dsv41::compute_dsv41_budget(gx::dsv41::QuantType::kMXFP4, gx::dsv41::QuantType::kQ8_0, 1048576, true);
    const auto b_i4e = gx::dsv41::compute_dsv41_budget(gx::dsv41::QuantType::kMXFP4, gx::dsv41::QuantType::kIQ4_NL, 131072, true);
    constexpr double kGiB = 1024.0 * 1024.0 * 1024.0;
    assert(std::fabs(static_cast<double>(b_q8e.pinned_base_bytes) / kGiB - 8.53) < 0.05);
    assert(std::fabs(static_cast<double>(b_q8e.routed_moe_bytes) / kGiB - 268.95) < 0.05);
    assert(std::fabs(static_cast<double>(b_q8e.backbone_total_bytes) / kGiB - 277.48) < 0.05);
    assert(std::fabs(b_q8e.t4_frac - 0.626) < 0.005);
    assert(b_q8e.nv_w4_auto_on);
    assert(b_q8e.swa_ring_bytes == 10ULL * 1024ULL * 1024ULL);
    assert(b_q8e.global_kv_bytes == 1048576ULL * 890ULL);
    assert(b_i4e.global_kv_bytes == 131072ULL * 890ULL);
    assert(b_i4e.engram_per_tok_bytes == 6912ULL);
    assert(b_q8e.engram_per_tok_bytes == 13056ULL);

    // Dynamic-vocab validation
    gx::dsv41::Dsv41RuntimeConfig rcfg{};
    assert(gx::dsv41::validate_dsv41_runtime_config(rcfg, 129280, 129280).dspark_usable);
    rcfg.n_vocab = 129313;
    const auto rep_ft = gx::dsv41::validate_dsv41_runtime_config(rcfg, 129313, 129313);
    assert(rep_ft.ok && !rep_ft.dspark_usable && rep_ft.rank0_vocab_rows + rep_ft.rank1_vocab_rows == 129313);

    // CED post-L20 prefill pruning math
    constexpr int T_pf = 4096;
    std::vector<int32_t> pos_in(T_pf), pos_out(128);
    std::vector<float>   x_in(static_cast<size_t>(T_pf) * 64), x_out(128 * 64);
    std::vector<float>   pp_in(static_cast<size_t>(T_pf) * 4), pp_out(128 * 4);
    std::vector<int32_t> tk_in(static_cast<size_t>(T_pf) * 16), tk_out(128 * 16);
    for (int t = 0; t < T_pf; ++t) {
        pos_in[static_cast<size_t>(t)] = t;
        for (int j = 0; j < 64; ++j) x_in[static_cast<size_t>(t) * 64 + j] = static_cast<float>(t * 100 + j);
        for (int s = 0; s < 4; ++s)  pp_in[static_cast<size_t>(t) * 4 + s] = static_cast<float>(t + s) * 0.1f;
        for (int k = 0; k < 16; ++k) tk_in[static_cast<size_t>(t) * 16 + k] = t * 16 + k;
    }
    const auto plan = gx::dsv41::ced_prune_prefill_window(
        x_in.data(), pp_in.data(), pos_in.data(), tk_in.data(), nullptr,
        T_pf, T_pf - 1, 128, 64, 16,
        x_out.data(), pp_out.data(), pos_out.data(), tk_out.data());
    assert(plan.pruned && plan.first_kept == 3968 && plan.n_tokens_kept == 128);
    assert(plan.prefill_moe_ratio < 0.55f && plan.prefill_moe_ratio > 0.52f);
    for (int i = 0; i < 128; ++i) {
        assert(pos_out[static_cast<size_t>(i)] == 3968 + i);
        assert(x_out[static_cast<size_t>(i) * 64 + 7] == static_cast<float>((3968 + i) * 100 + 7));
        assert(tk_out[static_cast<size_t>(i) * 16 + 3] == (3968 + i) * 16 + 3);
    }

    std::printf("[PASS] Suite 1: 40L schedule, 1043/78/298 inventories, Catch #10 NORM lock, budgets & CED (ratio=%.4f)\n",
                plan.prefill_moe_ratio);
}

// ============================================================================
// Suite 2: RMSNorm(eps=1e-20f) Near-Zero Precision & YaRN/Raw RoPE + derope
// ============================================================================
static void test_suite2_rmsnorm_1e20_and_rope_derope() {
    std::mt19937 rng(4101);
    std::uniform_real_distribution<float> ud(-1.5f, 1.5f);

    constexpr int D = 5120;
    std::vector<float> w(D), x(4 * D, 0.0f), y(4 * D, 0.0f);
    for (int d = 0; d < D; ++d) {
        w[static_cast<size_t>(d)] = 0.5f + 0.5f * std::fabs(ud(rng));
        x[0 * D + d] = ud(rng);
        x[1 * D + d] = ud(rng) * 1e-9f;
        x[2 * D + d] = 0.0f;
        x[3 * D + d] = 1e-20f;
    }
    gx::dsv41::rmsnorm_1e20_ref(x.data(), w.data(), 4, D, y.data(), 1e-20f);
    for (float v : y) assert(std::isfinite(v));
    double ss1 = 0.0;
    for (int d = 0; d < D; ++d) ss1 += static_cast<double>(x[1 * D + d]) * static_cast<double>(x[1 * D + d]);
    const double inv1 = 1.0 / std::sqrt(ss1 / D + 1e-20);
    float mx_nz = 0.0f;
    for (int d = 0; d < D; ++d) {
        const float ref = static_cast<float>(static_cast<double>(x[1 * D + d]) * inv1 * static_cast<double>(w[static_cast<size_t>(d)]));
        mx_nz = std::max(mx_nz, std::fabs(y[1 * D + d] - ref));
    }
    assert(mx_nz < 1e-5f);
    for (int d = 0; d < D; ++d) assert(y[2 * D + d] == 0.0f);

    const int32_t test_pos[7] = {0, 1, 127, 4096, 65535, 131072, 1048575};
    constexpr int nH = 8, HD = 512;
    std::vector<float> orig(7 * nH * HD);
    for (float& v : orig) v = ud(rng);

    const gx::dsv41::Dsv41RopeParams modes[2] = {
        gx::dsv41::Dsv41RopeParams::raw_swa(),
        gx::dsv41::Dsv41RopeParams::comp_yarn()
    };
    float max_inv_err = 0.0f, max_fp64_err = 0.0f;
    for (int m = 0; m < 2; ++m) {
        std::vector<float> buf = orig;
        gx::dsv41::rope_yarn_64_ref(buf.data(), test_pos, 7, nH, HD, 448, modes[m], false);
        for (int t = 0; t < 7; ++t) {
            for (int h = 0; h < nH; ++h) {
                const size_t base = (static_cast<size_t>(t) * nH + h) * HD;
                for (int d = 0; d < 448; ++d) assert(buf[base + d] == orig[base + d]);
                for (int p = 0; p < 32; ++p) {
                    const float freq_f = gx::dsv41::dsv41_rope_inv_freq(p, modes[m]);
                    const double th    = static_cast<double>(static_cast<float>(test_pos[t]) * freq_f);
                    const double c = std::cos(th), s = std::sin(th);
                    const double x0 = orig[base + 448 + 2 * p];
                    const double x1 = orig[base + 448 + 2 * p + 1];
                    max_fp64_err = std::max(max_fp64_err, std::fabs(buf[base + 448 + 2 * p] - static_cast<float>(x0 * c - x1 * s)));
                    max_fp64_err = std::max(max_fp64_err, std::fabs(buf[base + 448 + 2 * p + 1] - static_cast<float>(x0 * s + x1 * c)));
                }
            }
        }
        gx::dsv41::rope_yarn_64_ref(buf.data(), test_pos, 7, nH, HD, 448, modes[m], true);
        max_inv_err = std::max(max_inv_err, max_abs_diff(buf, orig));
    }
    assert(max_inv_err < 1e-6f && max_fp64_err < 1e-5f);
    std::printf("[PASS] Suite 2: RMSNorm(1e-20) near-zero err=%.2e, YaRN+Raw NORM RoPE+derope err=%.2e\n",
                mx_nz, max_inv_err);
}

// ============================================================================
// Suite 3: CSA2 2:1/1:1 Compressor, FP4 KV (288 B/row), L20 2048x8 Cand Filter,
//          CSA2 Dual-Cache Attention + Sinks + derope, & Grouped O-LoRA (8x1024)
// ============================================================================
static void test_suite3_csa2_compress_cand_attn_olora() {
    std::mt19937 rng(4102);
    std::uniform_real_distribution<float> ud(-1.0f, 1.0f);
    const auto yarn = gx::dsv41::Dsv41RopeParams::comp_yarn();

    constexpr int nG = 8;
    std::vector<float> kv2(nG * 2 * 512), gate2(nG * 2 * 512), nw(512);
    for (float& v : kv2) v = ud(rng);
    for (float& v : gate2) v = ud(rng) * 2.0f;
    for (float& v : nw) v = 0.7f + 0.3f * std::fabs(ud(rng));
    std::vector<int32_t> gpos2(nG);
    for (int g = 0; g < nG; ++g) gpos2[static_cast<size_t>(g)] = g * 2;

    std::vector<float> pre2(nG * 512), rot2(nG * 512);
    std::vector<gx::dsv41::Fp4KvRow512> fp4_rows(nG);
    gx::dsv41::csa2_compress_2to1_ref(kv2.data(), gate2.data(), nw.data(), gpos2.data(),
                                      nG, 2, yarn, pre2.data(), rot2.data(), fp4_rows.data());

    float comp_err = 0.0f;
    for (int g = 0; g < nG; ++g) {
        std::vector<double> tmp(512);
        double ss = 0.0;
        for (int d = 0; d < 512; ++d) {
            const double s0 = gate2[(2 * g + 0) * 512 + d];
            const double s1 = gate2[(2 * g + 1) * 512 + d];
            const double w0 = 1.0 / (1.0 + std::exp(s1 - s0));
            const double v  = w0 * kv2[(2 * g + 0) * 512 + d] + (1.0 - w0) * kv2[(2 * g + 1) * 512 + d];
            tmp[static_cast<size_t>(d)] = v;
            ss += v * v;
        }
        const double inv = 1.0 / std::sqrt(ss / 512.0 + 1e-20);
        for (int d = 0; d < 512; ++d) {
            const float ref = static_cast<float>(tmp[static_cast<size_t>(d)] * inv * nw[static_cast<size_t>(d)]);
            comp_err = std::max(comp_err, std::fabs(pre2[static_cast<size_t>(g) * 512 + d] - ref));
        }
        std::vector<float> qtest(512);
        for (float& v : qtest) v = ud(rng);
        double dot_perm = 0.0, dot_ref = 0.0;
        for (int grp = 0; grp < 32; ++grp) {
            dot_perm += static_cast<double>(gx::dsv41::dot16_fp4_e4m3_group(fp4_rows[static_cast<size_t>(g)], grp, qtest.data() + grp * 16));
        }
        for (int d = 0; d < 512; ++d) {
            dot_ref += static_cast<double>(qtest[static_cast<size_t>(d)]) *
                       static_cast<double>(gx::dsv41::dequant_fp4_kv512_elem(fp4_rows[static_cast<size_t>(g)], d));
        }
        assert(std::fabs(dot_perm - dot_ref) < 1e-4);
    }
    assert(comp_err < 1e-5f);

    std::vector<float> pre1(nG * 512), rot1(nG * 512);
    gx::dsv41::csa2_compress_2to1_ref(kv2.data(), nullptr, nw.data(), gpos2.data(),
                                      nG, 1, yarn, pre1.data(), rot1.data(), nullptr);
    std::vector<float> rms_only(nG * 512);
    gx::dsv41::rmsnorm_1e20_ref(kv2.data(), nw.data(), nG, 512, rms_only.data(), 1e-20f);
    assert(max_abs_diff(pre1, rms_only) < 1e-6f);

    // L20 Level-1 2048x8 Candidate Block Filter + 3-pass radix parity
    constexpr int n_blk = 3000, n_comp = n_blk * 8 - 3, n_vis = 22003;
    std::vector<float> scores(n_comp, -INFINITY);
    for (int i = 0; i < n_vis; ++i) {
        const int b = i / 8;
        if (b >= 100 && b <= 150) scores[static_cast<size_t>(i)] = 0.5f;
        else if (b == 2750)       scores[static_cast<size_t>(i)] = -999.0f;
        else                      scores[static_cast<size_t>(i)] = ud(rng);
    }
    const int32_t vis_arr[1] = {n_vis};
    std::vector<int32_t> cand_ids(2048), cand_cnt(1);
    gx::dsv41::l20_block_cand_filter_ref(scores.data(), vis_arr, 1, n_comp, 8, 2048,
                                         cand_ids.data(), cand_cnt.data());
    assert(cand_cnt[0] == 2048);
    bool pinned_found = false;
    for (int i = 0; i < 2048; ++i) {
        assert(cand_ids[static_cast<size_t>(i)] >= 0 && cand_ids[static_cast<size_t>(i)] <= 2750);
        if (i > 0) assert(cand_ids[static_cast<size_t>(i)] > cand_ids[static_cast<size_t>(i - 1)]);
        if (cand_ids[static_cast<size_t>(i)] == 2750) pinned_found = true;
    }
    assert(pinned_found);

    // CSA2 Dual-Cache Attention (SWA-128 wrapped + FP4 Global KV + attn_sinks + derope)
    constexpr int T_a = 2, nH_a = 8;
    std::vector<float> q_a(T_a * nH_a * 512), swa_ring(256 * 512), sinks(nH_a), out_fp4(T_a * nH_a * 512), out_dom(T_a * nH_a * 512);
    for (float& v : q_a) v = ud(rng);
    for (float& v : swa_ring) v = ud(rng);
    for (int h = 0; h < nH_a; ++h) sinks[static_cast<size_t>(h)] = -0.5f + 0.3f * h;
    const int32_t qpos_a[T_a] = {511, 512};
    const int32_t tids_a[T_a * 8] = {0, 2, 3, 5, 7, -1, -1, -1,  1, 2, 4, 6, 7, 0, -1, -1};
    gx::dsv41::csa2_attn_sinks_derope_ref(
        q_a.data(), swa_ring.data(), 128, 255, fp4_rows.data(), nullptr,
        tids_a, 8, sinks.data(), qpos_a, T_a, nH_a, yarn, out_fp4.data());
    std::vector<float> fp4_deq(nG * 512), out_f32(T_a * nH_a * 512);
    for (int g = 0; g < nG; ++g)
        for (int d = 0; d < 512; ++d)
            fp4_deq[static_cast<size_t>(g) * 512 + d] = gx::dsv41::dequant_fp4_kv512_elem(fp4_rows[static_cast<size_t>(g)], d);
    gx::dsv41::csa2_attn_sinks_derope_ref(
        q_a.data(), swa_ring.data(), 128, 255, nullptr, fp4_deq.data(),
        tids_a, 8, sinks.data(), qpos_a, T_a, nH_a, yarn, out_f32.data());
    assert(max_abs_diff(out_fp4, out_f32) < 1e-6f);
    std::vector<float> dom_sinks(nH_a, 60.0f);
    gx::dsv41::csa2_attn_sinks_derope_ref(
        q_a.data(), swa_ring.data(), 128, 255, fp4_rows.data(), nullptr,
        tids_a, 8, dom_sinks.data(), qpos_a, T_a, nH_a, yarn, out_dom.data());
    for (float v : out_dom) assert(std::fabs(v) < 1e-6f);

    // Grouped Output LoRA (8x1024 block isolation)
    constexpr int oG = 8, gIn = 128, oR = 32, outD = 160;
    std::vector<float> o_in(oG * gIn), wo_a(oG * oR * gIn), wo_b(outD * oG * oR), oa(oG * oR), yo(outD);
    for (float& v : o_in) v = ud(rng);
    for (float& v : wo_a) v = ud(rng) * 0.1f;
    for (float& v : wo_b) v = ud(rng) * 0.1f;
    gx::dsv41::grouped_o_lora_ref(o_in.data(), wo_a.data(), wo_b.data(), 1, oG, gIn, oR, outD, oa.data(), yo.data());
    std::vector<float> o_in2 = o_in, oa2(oG * oR), yo2(outD);
    for (int d = 0; d < gIn; ++d) o_in2[3 * gIn + d] += 5.0f;
    gx::dsv41::grouped_o_lora_ref(o_in2.data(), wo_a.data(), wo_b.data(), 1, oG, gIn, oR, outD, oa2.data(), yo2.data());
    for (int g = 0; g < oG; ++g) {
        float gdiff = 0.0f;
        for (int r = 0; r < oR; ++r) gdiff = std::max(gdiff, std::fabs(oa[g * oR + r] - oa2[g * oR + r]));
        if (g == 3) assert(gdiff > 1e-3f);
        else        assert(gdiff == 0.0f);
    }

    std::printf("[PASS] Suite 3: CSA2 2:1/1:1 compress (err=%.2e), L20 2048x8 cand, FP4+sinks+derope, 8-grp o_lora\n",
                comp_err);
}

// ============================================================================
// Suite 4: 2/3/4-Gram Engram Hashing (24 cols/layer, pad=2) + RMS-Dot-Sqrt Gate
// ============================================================================
static void test_suite4_engram_hash_and_rms_sqrt_gate() {
    using Spec = gx::dsv41::Dsv41_TP2_Spec;

    std::vector<int32_t> tmap(Spec::kVocab);
    for (int i = 0; i < Spec::kVocab; ++i) tmap[static_cast<size_t>(i)] = i % Spec::kEngramCompressedVocab;
    tmap[2] = 77;

    gx::dsv41::Dsv41EngramHashConfig cfg{};
    cfg.token_map   = tmap.data();
    cfg.multipliers = Spec::kOfficialEngramMultipliers.data();
    cfg.primes      = Spec::kOfficialEngramPrimes.data();
    cfg.offsets     = Spec::kOfficialEngramOffsets.data();

    const int32_t seq[8]   = {10, 20, 30, 129264, 40, 50, 60, 70};
    const uint8_t tmask[8] = {1,  1,  1,  0,      1,  1,  1,  1};
    std::vector<int32_t> rows(2 * 8 * 24, -1);
    assert(gx::dsv41::dsv41_engram_hash_sequence(cfg, seq, tmask, 0, 8, rows.data()));

    for (int i = 0; i < 8; ++i) {
        uint64_t toks[4];
        bool blocked = false;
        for (int s = 0; s < 4; ++s) {
            const int p = i - s;
            const bool dead = (p < 0) || (tmask[p] == 0) || (seq[p] == 129264);
            blocked = blocked || dead;
            toks[s] = static_cast<uint64_t>(blocked ? tmap[2] : tmap[seq[p]]);
        }
        if (i == 4) assert(toks[0] == 40 && toks[1] == 77 && toks[2] == 77 && toks[3] == 77);
        if (i == 3) assert(toks[0] == 77 && toks[1] == 77 && toks[2] == 77 && toks[3] == 77);
        for (int e = 0; e < 2; ++e) {
            const uint64_t* m = Spec::kOfficialEngramMultipliers.data() + e * 4;
            uint64_t rolling = toks[0] * m[0];
            for (int o = 1; o < 4; ++o) {
                rolling ^= toks[o] * m[o];
                for (int h = 0; h < 8; ++h) {
                    const int col = (o - 1) * 8 + h;
                    const uint32_t prime = Spec::kOfficialEngramPrimes[static_cast<size_t>(e * 24 + col)];
                    const uint32_t off   = Spec::kOfficialEngramOffsets[static_cast<size_t>(e * 24 + col)];
                    const int32_t  exp_id = static_cast<int32_t>((rolling % prime) + off);
                    const int32_t  got_id = rows[(static_cast<size_t>(e) * 8 + i) * 24 + col];
                    assert(got_id == exp_id);
                    const auto req = gx::dsv41::make_engram_odirect_req(4096ULL, got_id, gx::dsv41::QuantType::kIQ4_NL);
                    assert((req.aligned_file_off % 4096ULL) == 0 && (req.read_bytes % 4096u) == 0);
                    assert(req.row_bytes == 144u && req.intra_offset + req.row_bytes <= req.read_bytes);
                }
            }
        }
    }

    std::mt19937 rng(4103);
    std::uniform_real_distribution<float> ud(-1.0f, 1.0f);
    constexpr int T_e = 3, C = 5120;
    std::vector<float> X(T_e * 4 * C), kv(T_e * 5 * C), eg(4 * C), gates(T_e * 4);
    for (float& v : X)  v = ud(rng);
    for (float& v : kv) v = ud(rng);
    for (float& v : eg) v = ud(rng);
    for (int d = 0; d < C; ++d) kv[(1 * 5 + 2) * C + d] = 0.0f;
    const float keep[T_e] = {1.0f, 1.0f, 0.0f};
    const std::vector<float> X_orig = X;

    gx::dsv41::engram_rms_sqrt_gate_ref(X.data(), kv.data(), eg.data(), keep, T_e, C, gates.data());

    for (int s = 0; s < 4; ++s) {
        assert(gates[2 * 4 + s] == 0.0f);
        for (int d = 0; d < C; ++d) assert(X[(2 * 4 + s) * C + d] == X_orig[(2 * 4 + s) * C + d]);
    }
    const float exp_zero_gate = static_cast<float>(1.0 / (1.0 + std::exp(-1e-3)));
    assert(std::fabs(gates[1 * 4 + 2] - exp_zero_gate) < 1e-6f);
    for (int s = 0; s < 4; ++s) {
        double sx = 0.0, sk = 0.0, dp = 0.0;
        for (int d = 0; d < C; ++d) {
            const double xv = X_orig[(0 * 4 + s) * C + d];
            const double kv_d = kv[(0 * 5 + s) * C + d];
            sx += xv * xv; sk += kv_d * kv_d;
            dp += xv * kv_d * eg[s * C + d];
        }
        const double dot = dp / std::sqrt((sx / C + 1e-20) * (sk / C + 1e-20) * C);
        const double g_ref = 1.0 / (1.0 + std::exp(-(dot >= 0.0 ? 1.0 : -1.0) * std::sqrt(std::max(std::fabs(dot), 1e-6))));
        assert(std::fabs(gates[0 * 4 + s] - static_cast<float>(g_ref)) < 1e-6f);
    }

    std::printf("[PASS] Suite 4: Engram 2/3/4-gram hash (48 primes, pad=2, DEAD prop) & RMS-dot-sqrt gate\n");
}

// ============================================================================
// Suite 5: sqrtsoftplus Router + MXFP4 SwiGLU(10.0) + Single-Pass mHC + DSpark
// ============================================================================
static void test_suite5_router_mxfp4_mhc_dspark() {
    std::mt19937 rng(4104);
    std::uniform_real_distribution<float> ud(-2.0f, 2.0f);

    constexpr int T_r = 2, nE = 384, topK = 6;
    std::vector<float> r_logits(T_r * nE), b_txt(nE), b_vl(nE);
    for (int e = 0; e < nE; ++e) {
        const float v = ud(rng);
        r_logits[0 * nE + e] = v;
        r_logits[1 * nE + e] = v;
        b_txt[static_cast<size_t>(e)] = (e < 6) ? 10.0f : 0.0f;
        b_vl[static_cast<size_t>(e)]  = (e >= 378) ? 10.0f : 0.0f;
    }
    assert(std::isfinite(gx::dsv41::sqrtsoftplus_f32(-50.0f)));
    assert(std::fabs(gx::dsv41::sqrtsoftplus_f32(50.0f) - std::sqrt(50.0f)) < 1e-5f);

    const uint8_t is_vl[T_r] = {0, 1};
    std::vector<int32_t> r_ids(T_r * topK);
    std::vector<float>   r_wts(T_r * topK);
    gx::dsv41::router_sqrtsoftplus_topk_ref(
        r_logits.data(), b_txt.data(), b_vl.data(), is_vl,
        T_r, nE, topK, 1.5f, true, r_ids.data(), r_wts.data());
    for (int k = 0; k < topK; ++k) {
        assert(r_ids[0 * topK + k] < 6);
        assert(r_ids[1 * topK + k] >= 378);
    }
    for (int t = 0; t < T_r; ++t) {
        double sw = 0.0, su = 0.0;
        for (int k = 0; k < topK; ++k) {
            sw += r_wts[static_cast<size_t>(t * topK + k)];
            const double lg = r_logits[static_cast<size_t>(t * nE + r_ids[static_cast<size_t>(t * topK + k)])];
            su += std::sqrt(std::log1p(std::exp(lg)));
        }
        assert(std::fabs(sw - 1.5) < 1e-5);
        for (int k = 0; k < topK; ++k) {
            const double lg = r_logits[static_cast<size_t>(t * nE + r_ids[static_cast<size_t>(t * topK + k)])];
            const float exp_w = static_cast<float>(std::sqrt(std::log1p(std::exp(lg))) / (su + 1e-20) * 1.5);
            assert(std::fabs(r_wts[static_cast<size_t>(t * topK + k)] - exp_w) < 1e-5f);
        }
    }

    // Clamped SwiGLU (10.0f) parity with NemoChonk's GX_CU_ACT_SWIGLU_CLAMP = 2
    assert(f32_bits(gx::mxfp4::swiglu_clamp_f32(50.0f, 50.0f, 10.0f)) ==
           f32_bits(gx::cpumoe::cpu_moe_eval_act(GX_CU_ACT_SWIGLU_CLAMP, 10.0f, 50.0f, 50.0f)));
    assert(f32_bits(gx::mxfp4::swiglu_clamp_f32(-20.0f, -50.0f, 10.0f)) ==
           f32_bits(gx::cpumoe::cpu_moe_eval_act(GX_CU_ACT_SWIGLU_CLAMP, 10.0f, -20.0f, -50.0f)));

    // Single-Pass mHC (Sinkhorn-20, eps=1e-20)
    constexpr int hcC = 64;
    std::vector<float> Xhc(4 * hcC), hc_fn(24 * 4 * hcC), bpre(4, 0.1f), bpost(4, -0.1f), bres(16, 0.0f), x_l0(hcC);
    for (float& v : Xhc)   v = ud(rng);
    for (float& v : hc_fn) v = ud(rng) * 0.05f;
    gx::hc4::Hc4ParamSet hp{};
    hp.rms_eps = 1e-20f; hp.hc_eps = 1e-6f; hp.sk_eps = 1e-6f; hp.post_scale = 2.0f;
    hp.b_pre = bpre.data(); hp.b_post = bpost.data(); hp.b_res = bres.data();
    gx::hc4::Hc4Coeffs cf{};
    gx::hc4::hc4_single_pass_mix_and_pre_ref<20>(Xhc.data(), hc_fn.data(), hp, nullptr, nullptr, 1e-20f, 1, hcC, &cf, x_l0.data());
    for (int d = 0; d < hcC; ++d) assert(x_l0[static_cast<size_t>(d)] == Xhc[static_cast<size_t>(d)]);
    for (int i = 0; i < 4; ++i) {
        float rs = 0.0f, cs = 0.0f;
        for (int j = 0; j < 4; ++j) { rs += cf.h_res[i][j]; cs += cf.h_res[j][i]; }
        assert(std::fabs(rs - 1.0f) < 1e-4f && std::fabs(cs - 1.0f) < 1e-4f);
    }

    // DSpark Markov-256 + conf_proj[5376, 1]
    constexpr int dB = 2, dBlk = 5, dV = 64, dE = 5120, dR = 256;
    std::vector<float> base_lg(dB * dBlk * dV), x_pn(dB * dBlk * dE), mw1(dV * dR), mw2(dV * dR), cproj(dE + dR);
    for (float& v : base_lg) v = ud(rng) * 0.2f;
    for (float& v : x_pn)    v = ud(rng) * 0.1f;
    for (float& v : mw1)     v = ud(rng) * 0.2f;
    for (float& v : mw2)     v = ud(rng) * 0.2f;
    for (float& v : cproj)   v = ud(rng) * 0.02f;
    for (int p = 0; p < dV; ++p) {
        const int nxt = (p + 7) % dV;
        for (int r = 0; r < dR; ++r) {
            mw1[static_cast<size_t>(p) * dR + r]   = (r == p) ? 5.0f : 0.0f;
            mw2[static_cast<size_t>(nxt) * dR + r] = (r == p) ? 5.0f : 0.0f;
        }
    }
    const int32_t anchors[dB] = {3, 19};
    const float   c_bias[1]   = {0.25f};
    std::vector<float>   out_lg(dB * dBlk * dV), out_conf(dB * dBlk);
    std::vector<int32_t> out_tok(dB * dBlk);
    gx::dsv41::dspark_markov_block_step_ref(
        base_lg.data(), x_pn.data(), anchors, mw1.data(), mw2.data(), nullptr,
        cproj.data(), c_bias, dB, dBlk, dV, dE, dR,
        out_lg.data(), out_tok.data(), out_conf.data());
    for (int b = 0; b < dB; ++b) {
        int expected_prev = anchors[b];
        for (int i = 0; i < dBlk; ++i) {
            const int expected_tok = (expected_prev + 7) % dV;
            assert(out_tok[static_cast<size_t>(b) * dBlk + i] == expected_tok);
            expected_prev = expected_tok;
        }
    }
    std::printf("[PASS] Suite 5: sqrtsoftplus dual-VL router, MXFP4 SwiGLU(10.0), mHC, DSpark Markov-256 + conf\n");
}

// ============================================================================
// Suite 6: UD-Q2_K_XL & UD-IQ1_S Quant Decoders (Q2_K, IQ2_XXS, IQ2_XS, IQ1_S)
//          Unaligned +0..+3 Exact Decode + CpuMoePool scalar==AVX2==AVX512 (0 bit diffs!)
// ============================================================================
static void fill_random_quant_row(uint32_t type, int K, std::mt19937& rng, std::vector<uint8_t>& out) {
    assert(K % 256 == 0);
    const int nb = K / 256;
    const size_t bb = static_cast<size_t>(gx::block_bytes(type));
    out.assign(static_cast<size_t>(nb) * bb, 0u);
    std::uniform_int_distribution<int> ub(0, 255);
    std::uniform_real_distribution<float> uf(0.05f, 0.75f);

    for (int b = 0; b < nb; ++b) {
        uint8_t* p = out.data() + static_cast<size_t>(b) * bb;
        for (size_t i = 0; i < bb; ++i) p[i] = static_cast<uint8_t>(ub(rng));
        if (type == gx::kT_Q2_K) {
            // d at [80..81], dmin at [82..83]
            const uint16_t hd    = encode_f16_safe(uf(rng));
            const uint16_t hdmin = encode_f16_safe(uf(rng) * 0.5f);
            std::memcpy(p + 80, &hd, 2);
            std::memcpy(p + 82, &hdmin, 2);
        } else if (type == gx::kT_IQ2_XXS || type == gx::kT_IQ2_XS || type == gx::kT_IQ1_S) {
            // d at [0..1]
            const uint16_t hd = encode_f16_safe(uf(rng));
            std::memcpy(p + 0, &hd, 2);
        } else if (type == gx::kT_MXFP4) {
            for (int sb = 0; sb < 8; ++sb) p[sb * 17] = static_cast<uint8_t>(118 + (ub(rng) % 6));
        }
    }
}

// Independent reference GGML dequantizer for Q2_K / IQ2_XXS / IQ2_XS / IQ1_S
static void ref_ggml_dequant_row(uint32_t type, const uint8_t* raw, float* out, int K) {
    const int nb = K / 256;
    if (type == gx::kT_Q2_K) {
        for (int b = 0; b < nb; ++b) {
            const uint8_t* p = raw + static_cast<size_t>(b) * 84u;
            uint16_t hd = 0, hdmin = 0;
            std::memcpy(&hd, p + 80, 2);
            std::memcpy(&hdmin, p + 82, 2);
            const float d = gx::f16_to_f32(hd);
            const float m = gx::f16_to_f32(hdmin);
            const uint8_t* sc = p;
            const uint8_t* qs = p + 16;
            float* y = out + static_cast<size_t>(b) * 256u;
            int is = 0;
            for (int n = 0; n < 256; n += 128) {
                int shift = 0;
                for (int j = 0; j < 4; ++j) {
                    const float dl0 = d * static_cast<float>(sc[is] & 0xFu);
                    const float ml0 = m * static_cast<float>(sc[is] >> 4);
                    ++is;
                    for (int l = 0; l < 16; ++l) {
                        *y++ = dl0 * static_cast<float>((qs[l] >> shift) & 3u) - ml0;
                    }
                    const float dl1 = d * static_cast<float>(sc[is] & 0xFu);
                    const float ml1 = m * static_cast<float>(sc[is] >> 4);
                    ++is;
                    for (int l = 0; l < 16; ++l) {
                        *y++ = dl1 * static_cast<float>((qs[16 + l] >> shift) & 3u) - ml1;
                    }
                    shift += 2;
                }
                qs += 32;
            }
        }
    } else if (type == gx::kT_IQ2_XXS) {
        for (int b = 0; b < nb; ++b) {
            const uint8_t* p = raw + static_cast<size_t>(b) * 66u;
            uint16_t hd = 0;
            std::memcpy(&hd, p, 2);
            const float d = gx::f16_to_f32(hd);
            float* y = out + static_cast<size_t>(b) * 256u;
            for (int ib32 = 0; ib32 < 8; ++ib32) {
                uint32_t aux32[2];
                std::memcpy(aux32, p + 2 + ib32 * 8, 8);
                const uint8_t* aux8 = reinterpret_cast<const uint8_t*>(aux32);
                const float db = d * (0.5f + static_cast<float>(aux32[1] >> 28)) * 0.25f;
                for (int l = 0; l < 4; ++l) {
                    const uint64_t grid = gx::iq::iq2xxs_grid[aux8[l]];
                    const uint8_t signs = gx::iq::ksigns_iq2xs[(aux32[1] >> (7 * l)) & 127u];
                    for (int j = 0; j < 8; ++j) {
                        const float gv = static_cast<float>((grid >> (8 * j)) & 0xFFu);
                        y[ib32 * 32 + l * 8 + j] = db * gv * ((signs & gx::iq::kmask_iq2xs[j]) ? -1.0f : 1.0f);
                    }
                }
            }
        }
    } else if (type == gx::kT_IQ2_XS) {
        for (int b = 0; b < nb; ++b) {
            const uint8_t* p = raw + static_cast<size_t>(b) * 74u;
            uint16_t hd = 0;
            std::memcpy(&hd, p, 2);
            const float d = gx::f16_to_f32(hd);
            float* y = out + static_cast<size_t>(b) * 256u;
            for (int ib32 = 0; ib32 < 8; ++ib32) {
                const uint8_t sc = p[66 + ib32];
                const float db0 = d * (0.5f + static_cast<float>(sc & 0xFu)) * 0.25f;
                const float db1 = d * (0.5f + static_cast<float>(sc >> 4)) * 0.25f;
                for (int l = 0; l < 4; ++l) {
                    uint16_t q16 = 0;
                    std::memcpy(&q16, p + 2 + (ib32 * 4 + l) * 2, 2);
                    const uint64_t grid = gx::iq::iq2xs_grid[q16 & 511u];
                    const uint8_t signs = gx::iq::ksigns_iq2xs[q16 >> 9];
                    const float db = (l < 2) ? db0 : db1;
                    for (int j = 0; j < 8; ++j) {
                        const float gv = static_cast<float>((grid >> (8 * j)) & 0xFFu);
                        y[ib32 * 32 + l * 8 + j] = db * gv * ((signs & gx::iq::kmask_iq2xs[j]) ? -1.0f : 1.0f);
                    }
                }
            }
        }
    } else if (type == gx::kT_IQ1_S) {
        for (int b = 0; b < nb; ++b) {
            const uint8_t* p = raw + static_cast<size_t>(b) * 50u;
            uint16_t hd = 0;
            std::memcpy(&hd, p, 2);
            const float d = gx::f16_to_f32(hd);
            float* y = out + static_cast<size_t>(b) * 256u;
            for (int ib = 0; ib < 8; ++ib) {
                uint16_t qh = 0;
                std::memcpy(&qh, p + 34 + ib * 2, 2);
                const float dl = d * static_cast<float>(2 * ((qh >> 12) & 7u) + 1);
                const float delta = (qh & 0x8000u) ? -0.125f : 0.125f;
                for (int l = 0; l < 4; ++l) {
                    const uint32_t gidx = static_cast<uint32_t>(p[2 + ib * 4 + l]) |
                                          ((static_cast<uint32_t>(qh >> (3 * l)) & 7u) << 8);
                    const uint16_t g16 = gx::iq::iq1s_grid16[gidx];
                    for (int j = 0; j < 8; ++j) {
                        const int8_t qv = static_cast<int8_t>(((g16 >> (2 * j)) & 3u)) - 1;
                        y[ib * 32 + l * 8 + j] = dl * (static_cast<float>(qv) + delta);
                    }
                }
            }
        }
    } else {
        assert(false);
    }
}

static void test_suite6_ud_q2kxl_and_iq1s_quants() {
    // Compile-time layout & non-collision checks (kT_Q2_K=10 84B MUST be strictly distinct from kT_Q2_0=42 72B!)
    static_assert(gx::kT_Q2_K == 10u && gx::kT_Q2_0 == 42u && gx::kT_Q2_K != gx::kT_Q2_0);
    static_assert(gx::kT_IQ2_XXS == 16u && gx::kT_IQ2_XS == 17u && gx::kT_IQ1_S == 19u);
    static_assert(sizeof(gx::BlockQ2_K)    == 84 && alignof(gx::BlockQ2_K)    == 1);
    static_assert(sizeof(gx::BlockQ2_0)    == 18); // 64 elems / 18 B -> 72 B per 256 elems != 84 B Q2_K!
    static_assert(sizeof(gx::BlockIQ2_XXS) == 66 && alignof(gx::BlockIQ2_XXS) == 1);
    static_assert(sizeof(gx::BlockIQ2_XS)  == 74 && alignof(gx::BlockIQ2_XS)  == 1);
    static_assert(sizeof(gx::BlockIQ1_S)   == 50 && alignof(gx::BlockIQ1_S)   == 1);
    static_assert(gx::QT<gx::kT_Q2_K>::kBE == 256    && gx::QT<gx::kT_Q2_K>::kBB == 84);
    static_assert(gx::QT<gx::kT_IQ2_XXS>::kBE == 256 && gx::QT<gx::kT_IQ2_XXS>::kBB == 66);
    static_assert(gx::QT<gx::kT_IQ2_XS>::kBE == 256  && gx::QT<gx::kT_IQ2_XS>::kBB == 74);
    static_assert(gx::QT<gx::kT_IQ1_S>::kBE == 256   && gx::QT<gx::kT_IQ1_S>::kBB == 50);

    assert(std::strcmp(gx::type_name(gx::kT_Q2_K),    "Q2_K")    == 0);
    assert(std::strcmp(gx::type_name(gx::kT_Q2_0),    "Q2_0")    == 0);
    assert(std::strcmp(gx::type_name(gx::kT_IQ2_XXS), "IQ2_XXS") == 0);
    assert(std::strcmp(gx::type_name(gx::kT_IQ2_XS),  "IQ2_XS")  == 0);
    assert(std::strcmp(gx::type_name(gx::kT_IQ1_S),   "IQ1_S")   == 0);

    assert(gx::block_bytes(gx::kT_Q2_K) == 84    && gx::block_bytes(gx::kT_Q2_0) == 18);
    assert(gx::row_bytes(gx::kT_Q2_K, 256) == 84 && gx::row_bytes(gx::kT_Q2_0, 256) == 72);
    assert(gx::block_bytes(gx::kT_IQ2_XXS) == 66 && gx::block_bytes(gx::kT_IQ2_XS) == 74);
    assert(gx::block_bytes(gx::kT_IQ1_S) == 50);
    // Exact DeepSeek-V4.1 row sizes (`K = 5120 = 20 * 256`, `K = 2304 = 9 * 256`)
    assert(gx::row_bytes(gx::kT_Q2_K,    5120) == 20 * 84);
    assert(gx::row_bytes(gx::kT_IQ2_XXS, 5120) == 20 * 66);
    assert(gx::row_bytes(gx::kT_IQ2_XS,  5120) == 20 * 74);
    assert(gx::row_bytes(gx::kT_IQ1_S,   5120) == 20 * 50);
    assert(gx::row_bytes(gx::kT_Q2_K,    2304) ==  9 * 84);
    assert(gx::row_bytes(gx::kT_IQ2_XS,  2304) ==  9 * 74);

    std::mt19937 rng(20261230u);
    std::normal_distribution<float> nd(0.0f, 0.7f);

    const uint32_t new_types[4] = {gx::kT_Q2_K, gx::kT_IQ2_XXS, gx::kT_IQ2_XS, gx::kT_IQ1_S};
    const int test_Ks[3] = {256, 2304, 5120};
    constexpr int kNAct = 8;

    for (uint32_t t : new_types) {
        for (int K : test_Ks) {
            std::vector<uint8_t> raw;
            fill_random_quant_row(t, K, rng, raw);
            const size_t rb = raw.size();

            std::vector<float> ref_deq(K);
            ref_ggml_dequant_row(t, raw.data(), ref_deq.data(), K);

            std::vector<std::vector<float>> xs(kNAct, std::vector<float>(K));
            const float* ax[kNAct];
            for (int a = 0; a < kNAct; ++a) {
                for (float& v : xs[a]) v = nd(rng);
                ax[a] = xs[a].data();
            }

            // Test deliberate unaligned byte offsets +0, +1, +2, +3 (GUARDRAILS §1.10!)
            std::vector<uint8_t> unaligned(rb + 8u, 0xA5u);
            for (int off = 0; off < 4; ++off) {
                std::memcpy(unaligned.data() + off, raw.data(), rb);
                const uint8_t* rp = unaligned.data() + off;

                // 1. quant_all::dequant_row == independent GGML ref (0 bit diffs!)
                std::vector<float> qa_deq(K), iq_deq(K);
                assert(gx::dequant_row(t, rp, qa_deq.data(), K));
                assert(count_bit_diffs(qa_deq, ref_deq) == 0);

                // 2. iq_decode::iq_row_decode == independent GGML ref (0 bit diffs!)
                gx::iq_row_decode(rp, t, K, iq_deq.data());
                assert(count_bit_diffs(iq_deq, ref_deq) == 0);

                // 3. quant_all::dot_row_host vs FP64 dot
                double ref_dot0 = 0.0;
                for (int i = 0; i < K; ++i) ref_dot0 += static_cast<double>(ref_deq[static_cast<size_t>(i)]) * xs[0][static_cast<size_t>(i)];
                float qa_dot0 = 0.0f;
                assert(gx::dot_row_host(t, rp, xs[0].data(), K, &qa_dot0));
                assert(std::fabs(static_cast<double>(qa_dot0) - ref_dot0) <= 1e-4 * (1.0 + std::fabs(ref_dot0)));

                // 4. CpuMoePool scalar == AVX2_t1 == AVX2_n == AVX512_t1 == AVX512_n (EXACT 0 bit diffs!)
                float o_sc[kNAct] = {};
                gx::cpumoe::dot_row_scalar(rp, K, t, ax, kNAct, o_sc);
                assert(std::fabs(static_cast<double>(o_sc[0]) - ref_dot0) <= 1e-4 * (1.0 + std::fabs(ref_dot0)));

                if (gx::cpumoe::cpu_moe_hw_avx2()) {
                    float o_a2n[kNAct] = {}, o_a2t1[kNAct] = {};
                    gx::cpumoe::dot_row_avx2(rp, K, t, ax, kNAct, o_a2n);
                    for (int a = 0; a < kNAct; ++a) {
                        const float* p1[1] = {ax[a]};
                        gx::cpumoe::dot_row_avx2(rp, K, t, p1, 1, &o_a2t1[a]);
                        assert(f32_bits(o_sc[a]) == f32_bits(o_a2n[a]));
                        assert(f32_bits(o_sc[a]) == f32_bits(o_a2t1[a]));
                    }
                }
                if (gx::cpumoe::cpu_moe_hw_avx512()) {
                    float o_512n[kNAct] = {}, o_512t1[kNAct] = {};
                    gx::cpumoe::dot_row_avx512(rp, K, t, ax, kNAct, o_512n);
                    for (int a = 0; a < kNAct; ++a) {
                        const float* p1[1] = {ax[a]};
                        gx::cpumoe::dot_row_avx512(rp, K, t, p1, 1, &o_512t1[a]);
                        assert(f32_bits(o_sc[a]) == f32_bits(o_512n[a]));
                        assert(f32_bits(o_sc[a]) == f32_bits(o_512t1[a]));
                    }
                }
            }
        }
    }

    std::printf("[PASS] Suite 6: Q2_K(84B!=Q2_0 72B)/IQ2_XXS(66B)/IQ2_XS(74B)/IQ1_S(50B) unaligned +0..+3 & scalar==AVX2==AVX512 (0 bit diffs!)\n");
}

// ============================================================================
// Suite 7: Dsv41CardRuntime ABI, Synthetic "deepseek41" GGUF + 298 Vision Skip,
//          Real ple_iouring O_DIRECT Engram, M32 --pf-loan Tail Slab, & DICE DIFF==0
// ============================================================================
static void push_u32(std::vector<uint8_t>& buf, uint32_t v) {
    for (int i = 0; i < 4; ++i) buf.push_back(static_cast<uint8_t>((v >> (8 * i)) & 0xFFu));
}
static void push_u64(std::vector<uint8_t>& buf, uint64_t v) {
    for (int i = 0; i < 8; ++i) buf.push_back(static_cast<uint8_t>((v >> (8 * i)) & 0xFFu));
}
static void push_f32(std::vector<uint8_t>& buf, float v) {
    push_u32(buf, f32_bits(v));
}
static void push_str(std::vector<uint8_t>& buf, const std::string& s) {
    push_u64(buf, s.size());
    buf.insert(buf.end(), s.begin(), s.end());
}

static void test_suite7_runtime_gguf_iouring_loan_and_dice() {
    // 7A. Dsv41CardRuntime POD alignment & layout (strictly outside gx::tp2::Args!)
    static_assert(alignof(gx::dsv41::Dsv41LayerDev)    == 8);
    static_assert(alignof(gx::dsv41::Dsv41DsparkDev)   == 8);
    static_assert(alignof(gx::dsv41::Dsv41CardRuntime) == 8);
    static_assert(std::is_trivially_copyable_v<gx::dsv41::Dsv41CardRuntime>);

    // 7B. Synthetic "deepseek41" GGUF testing parse_dsv41_gguf_meta() + Shard::open() 298-tensor vision skip!
    const std::string gguf_path = "/tmp/hu_dsv41_w1_synth_" + std::to_string(static_cast<long>(getpid())) + ".gguf";
    {
        std::vector<std::string> tnames = {
            "token_embd.weight",
            "per_layer_token_embd.weight",
            "blk.1.engram_kv.weight",
            "blk.20.attn_compressor_kv.weight",
            "mm.1.weight", "mm.1.bias", "mm.2.weight", "mm.2.bias",
            "v.post_ln.weight", "v.patch_embd.weight", "v.patch_embd.bias",
            "v.token_embd.img_start", "v.token_embd.img_end", "v.image_newline"
        };
        const char* vis_sufs[9] = {
            "attn_out.weight", "attn_out.bias", "attn_qkv.weight", "attn_qkv.bias",
            "ffn_gate.weight", "ffn_up.weight", "ffn_down.weight", "ln1.weight", "ln2.weight"
        };
        for (int L = 0; L < 32; ++L) {
            for (const char* s : vis_sufs) tnames.push_back("v.blk." + std::to_string(L) + "." + s);
        }
        assert(tnames.size() == 4 + 298);

        std::vector<uint8_t> g;
        g.insert(g.end(), {'G', 'G', 'U', 'F'});
        push_u32(g, 3u);
        push_u64(g, tnames.size());
        push_u64(g, 13u);

        auto add_kv_str = [&](const char* k, const char* v) { push_str(g, k); push_u32(g, 8u); push_str(g, v); };
        auto add_kv_u32 = [&](const char* k, uint32_t v)    { push_str(g, k); push_u32(g, 4u); push_u32(g, v); };
        auto add_kv_f32 = [&](const char* k, float v)       { push_str(g, k); push_u32(g, 6u); push_f32(g, v); };

        add_kv_str("general.architecture", "deepseek41");
        add_kv_u32("deepseek41.block_count", 40u);
        add_kv_u32("deepseek41.embedding_length", 5120u);
        add_kv_u32("deepseek41.expert_count", 384u);
        add_kv_u32("deepseek41.expert_used_count", 6u);
        add_kv_u32("deepseek41.expert_feed_forward_length", 2304u);
        add_kv_u32("deepseek41.attention.head_count", 64u);
        add_kv_u32("deepseek41.attention.sliding_window", 128u);
        add_kv_u32("deepseek41.indexer.candidate_source_layer", 20u);
        add_kv_f32("deepseek41.expert_weights_scale", 1.5f);
        add_kv_f32("deepseek41.attention.layer_norm_rms_epsilon", 1e-20f);
        add_kv_f32("deepseek41.swiglu_clamp_limit", 10.0f);
        add_kv_u32("general.alignment", 32u);

        for (size_t i = 0; i < tnames.size(); ++i) {
            push_str(g, tnames[i]);
            push_u32(g, 1u);
            push_u64(g, 32ull);
            push_u32(g, 0u);
            push_u64(g, i * 128ull);
        }
        while ((g.size() & 31u) != 0u) g.push_back(0u);
        g.resize(g.size() + tnames.size() * 128ull, 0u);

        FILE* f = std::fopen(gguf_path.c_str(), "wb");
        assert(f != nullptr);
        assert(std::fwrite(g.data(), 1, g.size(), f) == g.size());
        std::fclose(f);
    }

    gx::GgufFile gf;
    gf.path = gguf_path;
    std::string err;
    assert(gf.parse(err));
    gx::Dsv41GgufMeta dm;
    assert(gx::parse_dsv41_gguf_meta(gf, dm, err));
    assert(dm.arch == "deepseek41" && dm.block_count == 40 && dm.embedding_length == 5120);
    assert(dm.expert_count == 384 && dm.expert_used_count == 6 && dm.expert_ffn_length == 2304);
    assert(dm.head_count == 64 && dm.sliding_window == 128 && dm.cand_source_layer == 20);
    assert(std::fabs(dm.expert_weights_scale - 1.5) < 1e-6 && std::fabs(dm.swiglu_limit - 10.0) < 1e-6);
    assert(dm.rms_eps > 0.0 && dm.rms_eps < 1e-18);

    gx::Shard shard;
    assert(shard.open(gguf_path, err));
    assert(shard.skipped_vision_tensors() == 298);
    assert(shard.find("per_layer_token_embd.weight") != nullptr);
    assert(shard.find("blk.1.engram_kv.weight") != nullptr);
    ::unlink(gguf_path.c_str());

    // 7C. Real ple_uring::Ring::read_engram_odirect() temp-file round-trip (IQ4_NL 144 B/row!)
    const std::string eng_path = "/tmp/hu_dsv41_w1_engram_" + std::to_string(static_cast<long>(getpid())) + ".bin";
    {
        constexpr int kRows = 64;
        constexpr uint32_t kRowB = 144u; // IQ4_NL 256 elems = 8 * 18 B
        const uint64_t table_off = 4096ULL;
        std::vector<uint8_t> file_buf(table_off + kRows * kRowB + 4096ULL, 0u);
        for (int r = 0; r < kRows; ++r) {
            uint8_t* rp = file_buf.data() + table_off + static_cast<size_t>(r) * kRowB;
            for (uint32_t j = 0; j < kRowB; ++j) rp[j] = static_cast<uint8_t>((r * 37 + j * 13 + 7) & 0xFF);
        }
        FILE* f = std::fopen(eng_path.c_str(), "wb");
        assert(f != nullptr);
        assert(std::fwrite(file_buf.data(), 1, file_buf.size(), f) == file_buf.size());
        std::fclose(f);

        const int fd_fb = ::open(eng_path.c_str(), O_RDONLY);
        const int fd_od = ::open(eng_path.c_str(), O_RDONLY | O_DIRECT);
        assert(fd_fb >= 0);

        std::vector<gx::dsv41::Dsv41EngramIoReq> reqs;
        const int pick[6] = {0, 1, 28, 29, 55, 63}; // includes 4096-B page straddle (row 28 = 4032..4176!)
        for (int r : pick) {
            reqs.push_back(gx::dsv41::make_engram_odirect_req(table_off, r, gx::dsv41::QuantType::kIQ4_NL));
        }
        gx::ple_uring::Ring ring;
        (void)ring.init(64, 8192u);
        int verified = 0;
        const bool ok = ring.read_engram_odirect(
            fd_od, fd_fb, reqs.data(), static_cast<int>(reqs.size()),
            [&](int idx, const uint8_t* got, uint32_t rb) {
                assert(rb == kRowB);
                const uint8_t* exp = file_buf.data() + table_off + static_cast<size_t>(pick[idx]) * kRowB;
                assert(std::memcmp(got, exp, kRowB) == 0);
                ++verified;
            });
        assert(ok && verified == 6);
        if (fd_od >= 0) ::close(fd_od);
        ::close(fd_fb);
        ::unlink(eng_path.c_str());
    }

    // 7D. M32 --pf-loan Dsv41PfLoanBridge (17.93 MiB/expert large-slot contiguous tail slab + FNV-1a!)
    {
        constexpr size_t kSlotBytes = 18800640ULL; // ~17.93 MiB/expert (DeepSeek-V4.1 MXFP4)
        std::vector<gx::v055::loan::LayerPoolSlice> real_slices[gx::v055::loan::kMaxRanks];
        for (int L = 0; L < 40; ++L) {
            gx::v055::loan::LayerPoolSlice sl{};
            sl.layer = L;
            sl.n_res_slots = 4; // 40 * 4 = 160 resident slots/rank (matching ~168 MXFP4 slots/card!)
            sl.slot_stride = kSlotBytes;
            sl.vram_base_off = static_cast<uint64_t>(L) * 4ULL * kSlotBytes;
            real_slices[0].push_back(sl);
        }
        const auto plan_big = gx::v055::loan::build_contiguous_tail_slab_plan(0, real_slices[0], 64);
        assert(plan_big.contiguous_slab);
        assert(plan_big.borrowed_slots == 64); // Allowed down to 32 (not clamped up to 128!)
        assert(plan_big.total_borrowed_bytes == 64ULL * kSlotBytes);
        assert(plan_big.slot_vram_offs.size() == 64u);
        assert(plan_big.slab_base_vram_off == plan_big.slot_vram_offs.front());
        for (size_t i = 1; i < plan_big.slot_vram_offs.size(); ++i) {
            assert(plan_big.slot_vram_offs[i] == plan_big.slot_vram_offs[i - 1] + kSlotBytes);
        }

        // Live Dsv41PfLoanBridge borrow -> stream T3 + defer T4 UC -> notify_uc_staging_used -> FNV-1a exact restore!
        constexpr size_t kMockSlotB = 8192ULL; // 8 KiB mock slots for fast in-RAM test
        constexpr int kMockL = 16, kMockS = 12; // 192 slots total
        std::vector<uint8_t> mock_vram(static_cast<size_t>(kMockL) * kMockS * kMockSlotB);
        for (size_t i = 0; i < mock_vram.size(); ++i) mock_vram[i] = static_cast<uint8_t>((i * 29 + 3) & 0xFF);
        const std::vector<uint8_t> orig_vram = mock_vram;

        std::vector<gx::v055::loan::LayerPoolSlice> mock_slices[gx::v055::loan::kMaxRanks];
        for (int L = 0; L < kMockL; ++L) {
            gx::v055::loan::LayerPoolSlice sl{};
            sl.layer = L;
            sl.n_res_slots = kMockS;
            sl.vram_base_off = static_cast<uint64_t>(L) * kMockS * kMockSlotB;
            sl.slot_stride = kMockSlotB;
            mock_slices[0].push_back(sl);
        }
        std::vector<uint8_t> pin0(kMockSlotB), pin1(kMockSlotB);
        int uc_notify_cnt = 0;
        gx::v055::loan::LoanTransportOps ops{};
        ops.dma_pin[0][0] = pin0.data();
        ops.dma_pin[0][1] = pin1.data();
        ops.dma_pin_bytes[0] = kMockSlotB;
        ops.d2h_to_pin = [&](int, void* pin_dst, uint64_t vram_off, size_t nbytes) -> bool {
            std::memcpy(pin_dst, mock_vram.data() + vram_off, nbytes);
            return true;
        };
        ops.h2d_from_pin = [&](int, uint64_t vram_off, const void* pin_src, size_t nbytes, int) -> bool {
            std::memcpy(mock_vram.data() + vram_off, pin_src, nbytes);
            return true;
        };
        ops.sync_dma_stream = [&](int) -> bool { return true; };
        ops.notify_uc_staging_used = [&](int) { ++uc_notify_cnt; };

        gx::dsv41::Dsv41PfLoanBridge bridge;
        assert(bridge.begin_prefill_loan(1, mock_slices, 128, ops, true));
        assert(bridge.plans[0].borrowed_slots == 128);

        // Stream 1 active T3 cold expert + 1 idle T3 (skipped) + 1 active T4 NVMe expert (deferred to UC!)
        std::vector<uint8_t> cold_t3(kMockSlotB, 0xCCu);
        std::vector<gx::v055::loan::ActiveColdJob> jobs = {
            {0, 0, kMockSlotB, false, cold_t3.data()}, // active T3 -> streamed into borrowed tail ring
            {0, 1, kMockSlotB, false, cold_t3.data()}, // idle (ecnt=0) -> skipped!
            {0, 2, kMockSlotB, true,  nullptr}         // active T4 -> deferred to MTYPE_UC + notify_uc_staging_used!
        };
        const uint32_t ecnt[4] = {3u, 0u, 2u, 0u};
        std::vector<uint64_t> out_offs;
        assert(bridge.sess.stream_active_cold_layer(0, jobs, ecnt, 4, out_offs));
        assert(out_offs[0] == bridge.plans[0].slots[0].vram_byte_off);
        assert(out_offs[1] == ~uint64_t(0) && out_offs[2] == ~uint64_t(0));
        assert(uc_notify_cnt == 1);
        assert(bridge.sess.stats().t3_experts_streamed == 1);
        assert(bridge.sess.stats().t3_experts_skipped_idle == 1);
        assert(bridge.sess.stats().t4_experts_deferred_uc == 1);
        assert(bridge.sess.stats().uc_invalidations == 1);
        assert(bridge.sess.stats().perm_pinned_cold_bytes == 0);
        assert(bridge.sess.stats().new_streams_created == 0);

        assert(bridge.restore_before_decode(true));
        assert(bridge.sess.stats().fnv_verified_ok == 128 && bridge.sess.stats().fnv_verified_bad == 0);
        assert(mock_vram == orig_vram); // 100% bit-exact restore!
    }

    // 7E. DSpark DICE (`DIFF == 0`) counter-based verifier parity (greedy & stochastic temp=0.8!)
    {
        std::mt19937 rng(4105);
        std::normal_distribution<float> nd(0.0f, 1.0f);
        constexpr int V = 256, nDraft = 4;
        std::vector<float> logits((nDraft + 1) * V);
        for (float& v : logits) v = nd(rng);
        const uint64_t seed = 0xDEADBEEF12345678ULL;
        const uint64_t pos0 = 1024ULL;
        for (float temp : {0.0f, 0.8f}) {
            // Compute exact --spec 0 reference tokens at pos0..pos0+4
            int32_t ref_seq[nDraft + 1];
            for (int i = 0; i <= nDraft; ++i) {
                ref_seq[i] = gx::dsv41::dsv41_dice_sample_at_pos(
                    logits.data() + static_cast<size_t>(i) * V, V, seed, pos0 + static_cast<uint64_t>(i), temp);
            }
            // Case 1: 100% accepted draft -> emits all 5 tokens byte-identical to --spec 0!
            int32_t out_all[nDraft + 1] = {};
            const int n_all = gx::dsv41::dsv41_dspark_verify_block_dice(
                ref_seq, nDraft, logits.data(), V, seed, pos0, temp, out_all);
            assert(n_all == nDraft + 1);
            for (int i = 0; i <= nDraft; ++i) assert(out_all[i] == ref_seq[i]);

            // Case 2: Mismatch at draft slot 2 -> emits exact ref_seq[0..2] (3 tokens), DIFF == 0!
            int32_t bad_draft[nDraft] = {ref_seq[0], ref_seq[1], (ref_seq[2] + 1) % V, ref_seq[3]};
            int32_t out_rej[nDraft + 1] = {};
            const int n_rej = gx::dsv41::dsv41_dspark_verify_block_dice(
                bad_draft, nDraft, logits.data(), V, seed, pos0, temp, out_rej);
            assert(n_rej == 3);
            for (int i = 0; i < 3; ++i) assert(out_rej[i] == ref_seq[i]);
        }
    }

    std::printf("[PASS] Suite 7: Dsv41CardRuntime ABI, GGUF+298 vision skip, ple_iouring O_DIRECT, M32 --pf-loan FNV-1a, DICE DIFF==0\n");
}

}  // namespace

int main() {
    test_suite1_schedule_inventory_and_ced();
    test_suite2_rmsnorm_1e20_and_rope_derope();
    test_suite3_csa2_compress_cand_attn_olora();
    test_suite4_engram_hash_and_rms_sqrt_gate();
    test_suite5_router_mxfp4_mhc_dspark();
    test_suite6_ud_q2kxl_and_iq1s_quants();
    test_suite7_runtime_gguf_iouring_loan_and_dice();
    std::printf("=== ALL WAVE D1 DEEPSEEK-V4.1-FLASH HOST UNIT SUITES PASSED (7/7) ===\n");
    return 0;
}
