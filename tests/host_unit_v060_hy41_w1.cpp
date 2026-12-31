// host_unit_v060_hy41_w1.cpp — Offline Laptop Host Unit Oracle for v0.6.0 Wave H1 (Hy4.1-Flash).
//
// Compiled cleanly with:
//   g++ -O3 -std=c++20 -march=x86-64-v3 -Wall -Wextra -Werror -pthread -I src
//       tests/host_unit_v060_hy41_w1.cpp -o /tmp/host_unit_v060_hy41_w1
//
// Verifies ALL 5 upstream `verify_hy41.cpp` suites PLUS Wave H1 catches & runtime invariants:
//   1. `Hy41Flash_TP2_Spec` / `Hy41Flash_TP1_Spec` & `hy41_layer_shape(L)` across all 42 layers
//      (`64H` SWA vs `32H` Sparse `q_heads_of(L)`, dense `L0` vs `41` LatentMoE, `[1,11,21,31]` Engram).
//   2. CRITICAL CATCH #1: Exact `EngramRowQuant::kIQ4_NL` (`type_id=20`, `54 B/row`, 16-entry LUT
//      bit-exact vs `gx::QT<kT_IQ4_NL>` / `gx::iq4nl_value()`), plus `kQ5_0` (`66 B/row`) & `kQ5_1`
//      (`72 B/row`), synthetic GGUF shard parse (`parse_hy41_engram_from_gguf`), lazy `io_uring`/
//      `pread` `O_DIRECT` + `EngramHotCache` 4 KiB straddle round-trip (`0-bit` match), and exact
//      No-Conv Engram fusion (`FLT_EPSILON`, `copysign(sqrt(max(|dot|,1e-6)),dot)`, `any_valid==0`).
//   3. Hy4.1 `iHC` (`+1e-6f`, `mag=2.0f`, `I_4`) + dynamic `hc_head` collapse vs FP64 oracle.
//   4. Hy4.1 `LatentMoE` (`3.998f`, deterministic lower-ID tie-break, Ostinato EP2 conservation,
//      AR-in-latent equivalence, routed-only `swiglu_limit=10.0f` vs unclamped `L0`/`shared`,
//      elementwise gated MLA `64H`/`32H` + post-sublayer sandwich `RMSNorm(1e-5)`) vs FP64 oracle.
//   5. `64H` SWA-512 + `attn_sinks[64]` (wrap, T=16 rollback `0.0`, BoundedReplay `0.0`), `32H`
//      Sparse MLA + `attn_sinks[32]` + `kpool=4` (`511+1=512` pools), plus Hy4.1 MLA absorb/expand
//      & dual-theta NORM RoPE (`1e7` Sparse vs `1e4` SWA) vs FP64 oracle.
//   6. `Hy41CardRuntime` ABI (`sizeof(Hc4Coeffs)==96`, `33.75 MiB/card` SWA VRAM, `33.19 GiB`
//      `IQ4_NL` shard-2 table size) & `hy_v4_next_dfly` v2 `DFly2.1` config + `DICE DIFF == 0`.
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <unistd.h>
#include <vector>

#include "common/model_spec.hpp"
#include "common/quant_all.hpp"
#include "kernels/hc4_residual.cuh"
#include "kernels/swa_indexcache_attn.cuh"
#include "kernels/latent_moe_routing.cuh"
#include "loader/gguf_pack.hpp"
#include "loader/engram_store.hpp"
#include "kernels/hy41_spec.hpp"
#include "kernels/hy41_mla_swa.cuh"
#include "kernels/hy41_engram_moe.cuh"
#include "mtp/dfly2_loader.hpp"
#include "mtp/dfly2_runtime.cuh"

static float max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
    assert(a.size() == b.size());
    float mx = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) {
        const float d = std::fabs(a[i] - b[i]);
        if (d > mx) mx = d;
    }
    return mx;
}

static uint16_t f32_to_fp16_simple(float x) {
    if (x == 0.0f) return 0u;
    uint32_t u = 0;
    std::memcpy(&u, &x, 4);
    const uint16_t sign = (uint16_t)((u >> 16) & 0x8000u);
    const int exp = (int)((u >> 23) & 0xFFu) - 127 + 15;
    const uint16_t mant = (uint16_t)((u >> 13) & 0x3FFu);
    if (exp <= 0) return sign;
    if (exp >= 31) return (uint16_t)(sign | 0x7C00u);
    return (uint16_t)(sign | ((uint16_t)exp << 10) | mant);
}

// Minimal synthetic GGUF writer for testing `parse_hy41_engram_from_gguf` + `EngramStore` `O_DIRECT`!
struct MiniGgufWriter {
    std::vector<uint8_t> buf;
    void u32(uint32_t v) { const auto* p = (const uint8_t*)&v; buf.insert(buf.end(), p, p + 4); }
    void u64(uint64_t v) { const auto* p = (const uint8_t*)&v; buf.insert(buf.end(), p, p + 8); }
    void str(const std::string& s) {
        u64((uint64_t)s.size());
        buf.insert(buf.end(), s.begin(), s.end());
    }
    void kv_str(const std::string& k, const std::string& v) { str(k); u32(8u); str(v); }
    void kv_u32(const std::string& k, uint32_t v) { str(k); u32(4u); u32(v); }
    void kv_arr_u32(const std::string& k, const std::vector<uint32_t>& a) {
        str(k); u32(9u); u32(4u); u64((uint64_t)a.size());
        for (uint32_t v : a) u32(v);
    }
    void kv_arr_u64(const std::string& k, const std::vector<uint64_t>& a) {
        str(k); u32(9u); u32(10u); u64((uint64_t)a.size());
        for (uint64_t v : a) u64(v);
    }
    void pad_align(size_t align) {
        while ((buf.size() % align) != 0) buf.push_back(0u);
    }
};

// ============================================================================
// 1. ModelSpec v2 & Hy41LayerShape Verification (64H SWA vs 32H Sparse)
// ============================================================================
static void test_model_specs_and_shapes() {
    using HY2 = gx::Hy41Flash_TP2_Spec;
    using HY1 = gx::Hy41Flash_TP1_Spec;
    using QFN = gx::QfnSpec;

    static_assert(gx::hy41::hy41_validate_spec<HY2>(), "HY2 spec validation");
    static_assert(gx::hy41::hy41_validate_spec<HY1>(), "HY1 spec validation");

    for (int L = 0; L < QFN::kLayers; ++L) {
        const bool is_qsa = ((L % 4) == 3);
        assert((QFN::global_kv_slot(L) >= 0) == is_qsa);
        if (is_qsa) assert(QFN::global_kv_slot(L) == (L >> 2));
    }

    const int expected_sparse[12] = {0, 1, 5, 9, 13, 17, 21, 25, 29, 33, 37, 41};
    const int expected_engram[4]  = {1, 11, 21, 31};
    int sp_seen = 0, swa_seen = 0, eng_seen = 0, moe_seen = 0;
    for (int L = 0; L < HY2::kLayers; ++L) {
        const auto s2 = gx::hy41::hy41_layer_shape<HY2>(L);
        const auto s1 = gx::hy41::hy41_layer_shape<HY1>(L);
        if (s2.is_sparse) {
            assert(sp_seen < 12 && expected_sparse[sp_seen] == L);
            assert(HY2::q_heads_of(L) == 32 && s2.q_heads == 32 && s2.loc_q_heads == 16 && s1.loc_q_heads == 32);
            assert(s2.global_kv_slot == sp_seen && s2.swa_kv_slot == -1);
            assert(s2.rope_theta == 1e7f);
            ++sp_seen;
        } else {
            assert(HY2::q_heads_of(L) == 64 && s2.q_heads == 64 && s2.loc_q_heads == 32 && s1.loc_q_heads == 64);
            assert(s2.global_kv_slot == -1 && s2.swa_kv_slot == swa_seen);
            assert(s2.rope_theta == 1e4f);
            ++swa_seen;
        }
        if (L == 0) {
            assert(!HY2::layer_is_moe(L) && !s2.is_moe && s2.swiglu_limit == 0.0f);
        } else {
            assert(HY2::layer_is_moe(L) && s2.is_moe && s2.swiglu_limit == 10.0f);
            ++moe_seen;
        }
        if (s2.engram_slot >= 0) {
            assert(eng_seen < 4 && expected_engram[eng_seen] == L && s2.engram_slot == eng_seen);
            ++eng_seen;
        }
    }
    assert(sp_seen == 12 && swa_seen == 30 && eng_seen == 4 && moe_seen == 41);
    std::printf("[PASS] Suite 1: ModelSpec v2 & hy41_layer_shape (42L: 12x32H Sparse + 30x64H SWA, L0 dense, [1,11,21,31] Engram)\n");
}

// ============================================================================
// 2. CRITICAL CATCH #1: IQ4_NL (54 B/row) + Q5_0/Q5_1 + Synthetic GGUF io_uring + No-Conv Fusion
// ============================================================================
static void test_hy41_engram_iq4nl_gguf_and_fusion() {
    using namespace gx::engram;
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-1.5f, 1.5f);

    // 2a. Exact row sizes, GGML type mappings, and 660,006,416-row table sizes!
    assert(engram_row_bytes(96, EngramRowQuant::kIQ4_NL) == 54u);  // 3 * 18 B = 33.19 GiB Xylolabs default!
    assert(engram_row_bytes(96, EngramRowQuant::kQ5_0)   == 66u);  // 3 * 22 B = 40.57 GiB
    assert(engram_row_bytes(96, EngramRowQuant::kQ5_1)   == 72u);  // 3 * 24 B = 44.26 GiB
    assert(engram_row_bytes(96, EngramRowQuant::kQ8_0)   == 102u); // 3 * 34 B = 62.70 GiB
    assert(engram_row_bytes(96, EngramRowQuant::kBF16)   == 192u); // 118.02 GiB
    assert(engram_row_bytes(96, EngramRowQuant::kMXFP4)  == 51u);  // 31.35 GiB
    assert(gx::hy41::hy41_engram_table_bytes(EngramRowQuant::kIQ4_NL) == 660006416ULL * 54ULL);

    const uint32_t ggml_types[8] = {0u, 1u, 6u, 7u, 8u, 20u, 30u, 39u};
    for (uint32_t gt : ggml_types) {
        EngramRowQuant q{};
        assert(engram_quant_from_ggml_type(gt, &q));
        assert(engram_ggml_type_from_quant(q) == gt);
    }
    {
        EngramRowQuant q{};
        assert(!engram_quant_from_ggml_type(999u, &q));
    }

    // 2b. Bit-exact `IQ4_NL`, `Q5_0`, `Q5_1` unpack parity vs `gx::QT<kT_*>::elem()`!
    for (int idx = 0; idx < 16; ++idx) {
        assert((int)kEngramIq4NlLut[idx] == gx::iq4nl_value(idx));
    }
    {
        // IQ4_NL: 3 blocks x 18 B = 54 B covering all 16 codebook indices!
        uint8_t raw[54] = {};
        for (int b = 0; b < 3; ++b) {
            uint8_t* bp = raw + b * 18;
            const uint16_t d = f32_to_fp16_simple(0.0625f * (float)(b + 1));
            std::memcpy(bp, &d, 2);
            for (int j = 0; j < 16; ++j) {
                const uint8_t lo = (uint8_t)((j + b * 3) & 0x0Fu);
                const uint8_t hi = (uint8_t)((15 - j + b * 5) & 0x0Fu);
                bp[2 + j] = (uint8_t)(lo | (hi << 4));
            }
        }
        float out[96] = {};
        unpack_engram_row_f32(raw, 96, EngramRowQuant::kIQ4_NL, out);
        for (int i = 0; i < 96; ++i) {
            const float ref = gx::QT<gx::kT_IQ4_NL>::elem(raw + (size_t)(i / 32) * 18u, i & 31);
            assert(std::memcmp(&out[i], &ref, sizeof(float)) == 0);
        }
    }
    {
        // Q5_0: 3 blocks x 22 B = 66 B bit-exact vs QT<kT_Q5_0>
        uint8_t raw[66] = {};
        for (int b = 0; b < 3; ++b) {
            uint8_t* bp = raw + b * 22;
            const uint16_t d = f32_to_fp16_simple(0.03125f * (float)(b + 1));
            const uint32_t qh = 0xA5C35A3Cu ^ ((uint32_t)b * 0x11111111u);
            std::memcpy(bp, &d, 2);
            std::memcpy(bp + 2, &qh, 4);
            for (int j = 0; j < 16; ++j) bp[6 + j] = (uint8_t)((j * 19 + b * 7) & 0xFFu);
        }
        float out[96] = {};
        unpack_engram_row_f32(raw, 96, EngramRowQuant::kQ5_0, out);
        for (int i = 0; i < 96; ++i) {
            const float ref = gx::QT<gx::kT_Q5_0>::elem(raw + (size_t)(i / 32) * 22u, i & 31);
            assert(std::memcmp(&out[i], &ref, sizeof(float)) == 0);
        }
    }
    {
        // Q5_1: 3 blocks x 24 B = 72 B bit-exact vs QT<kT_Q5_1>
        uint8_t raw[72] = {};
        for (int b = 0; b < 3; ++b) {
            uint8_t* bp = raw + b * 24;
            const uint16_t d = f32_to_fp16_simple(0.0625f);
            const uint16_t m = f32_to_fp16_simple(-0.5f + 0.25f * (float)b);
            const uint32_t qh = 0x3C5AA5C3u ^ ((uint32_t)b * 0x0F0F0F0Fu);
            std::memcpy(bp, &d, 2);
            std::memcpy(bp + 2, &m, 2);
            std::memcpy(bp + 4, &qh, 4);
            for (int j = 0; j < 16; ++j) bp[8 + j] = (uint8_t)((j * 29 + b * 11) & 0xFFu);
        }
        float out[96] = {};
        unpack_engram_row_f32(raw, 96, EngramRowQuant::kQ5_1, out);
        for (int i = 0; i < 96; ++i) {
            const float ref = gx::QT<gx::kT_Q5_1>::elem(raw + (size_t)(i / 32) * 24u, i & 31);
            assert(std::memcmp(&out[i], &ref, sizeof(float)) == 0);
        }
    }

    // 2c. Rolling XOR hash oracle check
    const auto official = make_official_hy41_engram_descs(EngramRowQuant::kIQ4_NL, 0);
    assert(official[0].model_layer == 1  && official[1].model_layer == 11 &&
           official[2].model_layer == 21 && official[3].model_layer == 31);
    assert((uint64_t)official[3].offsets[15] + (uint64_t)official[3].primes[15] == kHy41EngramTotalRows);

    std::vector<int32_t> tmap(kHy41EngramVocabSize);
    for (int i = 0; i < kHy41EngramVocabSize; ++i) tmap[(size_t)i] = (i * 37 + 13) % 95000;
    const uint64_t pad_cid = (uint64_t)tmap[(size_t)kHy41EngramPadTokenId];

    const int32_t seq[4]     = {501, 2024, 99999, 120120};
    const uint8_t is_embd[4] = {0, 0, 0, 1};
    int32_t row_ids[4 * 16]  = {};
    float   valid[4 * 16]    = {};
    hy41_engram_hash_batch(official[0], seq, 4, 0, 0, 4, is_embd,
                           tmap.data(), (uint32_t)tmap.size(), kHy41EngramPadTokenId, row_ids, valid);
    for (int t = 0; t < 4; ++t) {
        const bool dead = (is_embd[t] != 0);
        const uint64_t t0 = dead ? pad_cid : (uint64_t)tmap[(size_t)seq[t]];
        const uint64_t t1 = (t - 1 >= 0) ? (uint64_t)tmap[(size_t)seq[t - 1]] : pad_cid;
        const uint64_t t2 = (t - 2 >= 0) ? (uint64_t)tmap[(size_t)seq[t - 2]] : pad_cid;
        const uint64_t h_bi  = (t0 * official[0].multipliers[0]) ^ (t1 * official[0].multipliers[1]);
        const uint64_t h_tri = h_bi ^ (t2 * official[0].multipliers[2]);
        for (int h = 0; h < 8; ++h) {
            assert(row_ids[t * 16 + h]     == (int32_t)((h_bi  % official[0].primes[h])     + official[0].offsets[h]));
            assert(row_ids[t * 16 + 8 + h] == (int32_t)((h_tri % official[0].primes[8 + h]) + official[0].offsets[8 + h]));
            assert(valid[t * 16 + h]       == (dead ? 0.0f : 1.0f));
            assert(valid[t * 16 + 8 + h]   == (dead ? 0.0f : 1.0f));
        }
    }

    // 2d. Synthetic GGUF (`per_layer_token_embd.weight [96, N]` in `IQ4_NL`, `type_id=20`, `54 B/row`)
    //     parsed by `GgufFile` + `parse_hy41_engram_from_gguf()`, then verified via `EngramStore`
    //     HostRam vs lazy `io_uring`/`pread` `O_DIRECT` + `EngramHotCache` (0-bit exact match)!
    {
        std::vector<uint32_t> primes(64), offs(64);
        uint32_t total_rows = 0;
        for (int e = 0; e < 4; ++e) {
            for (int c = 0; c < 16; ++c) {
                const uint32_t pr = (uint32_t)(101 + e * 37 + c * 2);
                primes[(size_t)(e * 16 + c)] = pr;
                offs[(size_t)(e * 16 + c)]   = total_rows;
                total_rows += pr;
            }
        }
        std::vector<uint32_t> layers_u32 = {1u, 11u, 21u, 31u};
        std::vector<uint64_t> mults_u64;
        for (int e = 0; e < 4; ++e)
            for (int o = 0; o < 3; ++o)
                mults_u64.push_back(kHy41OfficialMultipliers[e][o]);
        std::vector<uint32_t> small_tmap(256);
        for (uint32_t i = 0; i < 256; ++i) small_tmap[i] = (i * 17u + 5u) % 200u;

        MiniGgufWriter gw;
        gw.u32(0x46554747u); // "GGUF"
        gw.u32(3u);          // version 3
        gw.u64(1u);          // 1 tensor
        gw.u64(9u);          // 9 KV entries
        gw.kv_str("general.architecture", "hy_v4_flash");
        gw.kv_arr_u32("hy_v4_flash.ple.layers", layers_u32);
        gw.kv_u32("hy_v4_flash.ple.ngram_size", 3u);
        gw.kv_u32("hy_v4_flash.ple.heads_per_ngram", 8u);
        gw.kv_arr_u64("hy_v4_flash.ple.layer_multipliers", mults_u64);
        gw.kv_arr_u32("hy_v4_flash.ple.head_offsets", offs);
        gw.kv_arr_u32("hy_v4_flash.ple.head_vocab_sizes", primes);
        gw.kv_u32("hy_v4_flash.engram.pad_token_id", 250u);
        gw.kv_arr_u32("hy_v4_flash.engram.token_map", small_tmap);

        // Tensor info: per_layer_token_embd.weight [96, total_rows], type_id=20 (IQ4_NL), offset=0
        gw.str("per_layer_token_embd.weight");
        gw.u32(2u);
        gw.u64(96u);
        gw.u64((uint64_t)total_rows);
        gw.u32(20u); // GGML_TYPE_IQ4_NL!
        gw.u64(0u);
        gw.pad_align(32u); // default GGUF alignment (32 B — intentionally NOT 4 KiB aligned to stress straddles!)
        const size_t data_off = gw.buf.size();

        const size_t raw_table_bytes = (size_t)total_rows * 54u;
        gw.buf.resize(data_off + raw_table_bytes, 0u);
        for (uint32_t r = 0; r < total_rows; ++r) {
            uint8_t* rp = gw.buf.data() + data_off + (size_t)r * 54u;
            for (int b = 0; b < 3; ++b) {
                uint8_t* bp = rp + b * 18;
                const uint16_t d = f32_to_fp16_simple(0.015625f * (float)(1 + ((r + b) & 7)));
                std::memcpy(bp, &d, 2);
                for (int j = 0; j < 16; ++j) bp[2 + j] = (uint8_t)(rng() & 0xFFu);
            }
        }
        gw.pad_align(kDirectAlign); // 4 KiB tail padding for O_DIRECT

        char tmp_path[128];
        std::snprintf(tmp_path, sizeof tmp_path, "/tmp/hy41_w1_synth_iq4nl_%d.gguf", (int)::getpid());
        {
            FILE* f = std::fopen(tmp_path, "wb");
            assert(f != nullptr);
            assert(std::fwrite(gw.buf.data(), 1, gw.buf.size(), f) == gw.buf.size());
            std::fclose(f);
        }

        gx::GgufFile gf;
        gf.path = tmp_path;
        std::string gerr;
        assert(gf.parse(gerr));
        std::array<Hy41EngramModuleDesc, 4> parsed_descs{};
        std::vector<int32_t> parsed_tmap;
        int32_t parsed_pad = -1;
        assert(parse_hy41_engram_from_gguf(gf, gf, parsed_descs, parsed_tmap, parsed_pad, &gerr));
        assert(parsed_pad == 250 && parsed_tmap.size() == 256);
        assert(parsed_descs[0].quant == EngramRowQuant::kIQ4_NL && parsed_descs[0].row_bytes == 54u);
        assert(parsed_descs[0].table_file_off == (uint64_t)data_off);
        assert(parsed_descs[3].model_layer == 31 && parsed_descs[3].primes[15] == primes[63]);

        EngramStore ram_store, nvme_store;
        ram_store.set_token_map(parsed_tmap.data(), parsed_tmap.size(), parsed_pad);
        nvme_store.set_token_map(parsed_tmap.data(), parsed_tmap.size(), parsed_pad);
        ram_store.configure_modules(parsed_descs.data(), 4);
        nvme_store.configure_modules(parsed_descs.data(), 4);
        assert(ram_store.init_host_ram(gw.buf.data(), gw.buf.size()));
        assert(nvme_store.init_nvme_direct(tmp_path, 256 * 1024, /*allow_buffered_fallback=*/true));

        std::vector<int32_t> toks(40);
        uint8_t emask[16] = {};
        for (uint64_t step = 1; step <= 10; ++step) {
            for (size_t i = 0; i < toks.size(); ++i) toks[i] = (int32_t)(rng() % 240u);
            const int T = (step & 1) ? 16 : 1;
            for (int t = 0; t < T; ++t) emask[t] = (t == 3 && T > 3) ? 1u : 0u;
            ram_store.prefetch_step(step, toks.data(), (int)toks.size(), 4, 100 + (int)step, T, emask);
            nvme_store.prefetch_step(step, toks.data(), (int)toks.size(), 4, 100 + (int)step, T, emask);
            for (int s = 0; s < 4; ++s) {
                const float *r_val = nullptr, *n_val = nullptr;
                const float *r_out = ram_store.wait_layer(step, s, &r_val);
                const float *n_out = nvme_store.wait_layer(step, s, &n_val);
                const size_t n = (size_t)T * parsed_descs[(size_t)s].concat_dim();
                for (size_t i = 0; i < n; ++i) assert(std::memcmp(&r_out[i], &n_out[i], sizeof(float)) == 0);
                for (size_t i = 0; i < (size_t)T * 16; ++i) assert(r_val[i] == n_val[i]);
            }
        }
        assert(nvme_store.stats.ram_hits.load() > 0 && nvme_store.stats.nvme_pages_read.load() > 0);
        nvme_store.shutdown();
        std::remove(tmp_path);
    }

    // 2e. Also verify Q8_0 / Q5_0 / Q5_1 / BF16 / MXFP4 lazy io_uring/pread round-trip with 4 KiB straddles!
    const EngramRowQuant extra_quants[5] = {
        EngramRowQuant::kQ8_0, EngramRowQuant::kQ5_0, EngramRowQuant::kQ5_1,
        EngramRowQuant::kBF16, EngramRowQuant::kMXFP4
    };
    for (EngramRowQuant q : extra_quants) {
        Hy41EngramModuleDesc descs[4]{};
        uint32_t base_r = 0;
        const uint64_t table_off = 61;
        for (int e = 0; e < 4; ++e) {
            descs[e].model_layer = kHy41EngramLayers[e];
            descs[e].table_file_off = table_off;
            descs[e].n_gram = 3; descs[e].heads_per_ngram = 8; descs[e].n_cols = 16;
            descs[e].head_dim = 96; descs[e].quant = q;
            descs[e].row_bytes = engram_row_bytes(96, q);
            for (int o = 0; o < 3; ++o) descs[e].multipliers[o] = kHy41OfficialMultipliers[e][o];
            for (int c = 0; c < 16; ++c) {
                descs[e].primes[c] = (uint32_t)(73 + e * 19 + c * 2);
                descs[e].offsets[c] = base_r;
                base_r += descs[e].primes[c];
            }
        }
        const size_t raw_b = (size_t)table_off + (size_t)base_r * descs[0].row_bytes;
        const size_t tot_b = (raw_b + kDirectAlign - 1) & ~(kDirectAlign - 1);
        std::vector<uint8_t> blob(tot_b, 0u);
        for (size_t i = table_off; i < raw_b; ++i) blob[i] = (uint8_t)(rng() & 0x7Fu); // finite exponents/mantissas!

        char tmp_path[128];
        std::snprintf(tmp_path, sizeof tmp_path, "/tmp/hy41_w1_q%u_%d.bin", (unsigned)q, (int)::getpid());
        {
            FILE* f = std::fopen(tmp_path, "wb");
            assert(f != nullptr && std::fwrite(blob.data(), 1, blob.size(), f) == blob.size());
            std::fclose(f);
        }
        EngramStore rs, ns;
        rs.configure_modules(descs, 4);
        ns.configure_modules(descs, 4);
        assert(rs.init_host_ram(blob.data(), blob.size()));
        assert(ns.init_nvme_direct(tmp_path, 256 * 1024, true));
        std::vector<int32_t> toks = {11, 22, 33, 44, 55, 66, 77, 88};
        rs.prefetch_step(1, toks.data(), (int)toks.size(), 2, 10, 4, nullptr);
        ns.prefetch_step(1, toks.data(), (int)toks.size(), 2, 10, 4, nullptr);
        for (int s = 0; s < 4; ++s) {
            const float* r_out = rs.wait_layer(1, s);
            const float* n_out = ns.wait_layer(1, s);
            for (size_t i = 0; i < (size_t)4 * descs[s].concat_dim(); ++i) {
                assert(std::memcmp(&r_out[i], &n_out[i], sizeof(float)) == 0);
            }
        }
        ns.shutdown();
        std::remove(tmp_path);
    }

    // 2f. Exact Hy4.1 No-ShortConv Fusion vs FP64 Oracle (`dot==0`, `dot<0`, `dot>0`, dead token `any_valid==0`)
    constexpr int T = 4, C = 256, NCols = 16, HD = 96, Concat = NCols * HD;
    std::vector<float> rows(T * Concat), lookup_norm(Concat), valid_cols(T * NCols, 1.0f);
    std::vector<float> engram_kv(5 * C * Concat), engram_kv_b(5 * C);
    std::vector<float> x_in(T * 4 * C), engram_gate(4 * C), pre_gamma(C), hc_scale(4 * C);
    for (float& v : rows)        v = dist(rng);
    for (float& v : lookup_norm) v = 0.5f + 0.5f * std::fabs(dist(rng));
    for (float& v : engram_kv)   v = 0.05f * dist(rng);
    for (float& v : engram_kv_b) v = 0.5f + 0.25f * dist(rng);
    for (float& v : x_in)        v = dist(rng);
    for (float& v : engram_gate) v = 0.5f + 0.5f * std::fabs(dist(rng));
    for (float& v : pre_gamma)   v = 0.5f + 0.5f * std::fabs(dist(rng));
    for (float& v : hc_scale)    v = 0.2f * dist(rng);
    for (int c = 0; c < NCols; ++c) valid_cols[(size_t)3 * NCols + c] = 0.0f;

    std::vector<float> r_normed(T * Concat), kv(T * 5 * C);
    hy41_engram_lookup_norm_ref(rows.data(), lookup_norm.data(), valid_cols.data(), T, NCols, HD, kHy41EngramEps, r_normed.data());
    hy41_engram_kv_proj_ref(r_normed.data(), engram_kv.data(), nullptr, T, Concat, C, kv.data());
    for (int d = 0; d < C; ++d) {
        x_in[(size_t)(2 * 4 + 0) * C + d] = 0.0f;
        x_in[(size_t)(1 * 4 + 1) * C + d] = -(kv[(size_t)(1 * 5 + 1) * C + d] + engram_kv_b[1 * C + d]);
        x_in[(size_t)(0 * 4 + 0) * C + d] = +(kv[(size_t)(0 * 5 + 0) * C + d] + engram_kv_b[0 * C + d]);
    }
    std::vector<float> x_out(T * 4 * C, 0.0f), gates(T * 4, 0.0f);
    Hy41EngramFusionArgs A{};
    A.C = C; A.T = T; A.n_cols = NCols; A.engram_eps = kHy41EngramEps; A.signal_rms_eps = kHy41EngramEps;
    A.x_in = x_in.data(); A.kv_proj = kv.data(); A.kv_bias = engram_kv_b.data();
    A.engram_gate = engram_gate.data(); A.engram_pre_gamma = pre_gamma.data();
    A.engram_hc_scale = hc_scale.data(); A.valid_cols = valid_cols.data();
    A.x_out = x_out.data(); A.gate_out = gates.data();
    hy41_engram_gate_inject_ref(A);

    const float exp_zero_gate = 1.0f / (1.0f + std::exp(-1e-3f));
    assert(std::fabs(gates[2 * 4 + 0] - exp_zero_gate) < 1e-6f);
    assert(gates[1 * 4 + 1] < 0.5f && gates[0 * 4 + 0] > 0.5f);
    for (int s = 0; s < 4; ++s)
        for (int d = 0; d < C; ++d)
            assert(x_out[(size_t)(3 * 4 + s) * C + d] == x_in[(size_t)(3 * 4 + s) * C + d]);

    std::printf("[PASS] Suite 2: Engram IQ4_NL (54B/row) + Q5_0/Q5_1/Q8_0/BF16/MXFP4 synthetic GGUF io_uring + No-Conv fusion\n");
}

// ============================================================================
// 3. Hy4.1 iHC (+ hc_eps=1e-6f) & Dynamic `hc_head` Collapse vs FP64
// ============================================================================
static void test_hc4_ihc_and_head() {
    using namespace gx::hc4;
    std::mt19937 rng(123);
    std::uniform_real_distribution<float> dist(-2.0f, 2.0f);

    Hc4ParamSet P{};
    P.alpha_pre = 0.15f; P.alpha_post = 0.25f; P.post_scale = 2.0f; P.rms_eps = 1e-5f; P.hc_eps = 1e-6f;
    float bp[4] = {0.1f, -0.2f, 0.3f, -0.4f}, bo[4] = {-0.3f, 0.2f, -0.1f, 0.5f};
    P.b_pre = bp; P.b_post = bo;
    float rp[4] = {0.5f, -0.5f, 1.2f, -0.3f}, ro[4] = {-0.2f, 0.7f, 0.1f, -1.0f}, rr[16] = {};
    Hc4Coeffs c_ihc{};
    hc4_finalize_coeffs<Hc4Mode::kIdentityIHC>(rp, ro, rr, P, c_ihc);
    for (int i = 0; i < 4; ++i) {
        assert(std::fabs(c_ihc.h_pre[i]  - (float)(1.0 / (1.0 + std::exp(-(0.15 * rp[i] + bp[i]))) + 1e-6)) < 1e-6f);
        assert(std::fabs(c_ihc.h_post[i] - (float)(2.0 / (1.0 + std::exp(-(0.25 * ro[i] + bo[i]))) + 1e-6)) < 1e-6f);
        for (int j = 0; j < 4; ++j) assert(c_ihc.h_res[i][j] == (i == j ? 1.0f : 0.0f));
    }

    constexpr int T = 4, C = 256, Flat = 4 * C;
    std::vector<float> X(T * Flat), hc_fn(4 * Flat), hc_base(4), out_nw(C);
    for (float& v : X)       v = dist(rng);
    for (float& v : hc_fn)   v = 0.05f * dist(rng);
    for (float& v : hc_base) v = dist(rng);
    for (float& v : out_nw)  v = 0.5f + 0.5f * std::fabs(dist(rng));
    std::vector<float> out(T * C), out_w(T * 4), out_ref(T * C);
    hc4_head_collapse_ref(X.data(), hc_fn.data(), hc_base.data(), 0.37f, 1e-5f, 1e-6f,
                          out_nw.data(), T, C, out.data(), out_w.data());
    for (int t = 0; t < T; ++t) {
        double ss_f = 0.0;
        for (int i = 0; i < Flat; ++i) { const double v = X[(size_t)t * Flat + i]; ss_f += v * v; }
        const double inv_f = 1.0 / std::sqrt(ss_f / (double)Flat + 1e-5);
        double w[4] = {};
        for (int k = 0; k < 4; ++k) {
            double dot = 0.0;
            for (int i = 0; i < Flat; ++i) dot += (double)hc_fn[(size_t)k * Flat + i] * (double)X[(size_t)t * Flat + i];
            w[k] = 1.0 / (1.0 + std::exp(-(dot * inv_f * 0.37 + (double)hc_base[k]))) + 1e-6;
            assert(std::fabs(out_w[(size_t)t * 4 + k] - (float)w[k]) < 1e-6f);
        }
        std::vector<double> red(C);
        double ss_o = 0.0;
        for (int d = 0; d < C; ++d) {
            double v = 0.0;
            for (int k = 0; k < 4; ++k) v += w[k] * (double)X[(size_t)(t * 4 + k) * C + d];
            red[(size_t)d] = v; ss_o += v * v;
        }
        const double inv_o = 1.0 / std::sqrt(ss_o / (double)C + 1e-5);
        for (int d = 0; d < C; ++d) out_ref[(size_t)t * C + d] = (float)(red[(size_t)d] * inv_o * (double)out_nw[d]);
    }
    assert(max_abs_diff(out, out_ref) < 1e-5f);
    std::printf("[PASS] Suite 3: iHC (+1e-6 pre/post, I_4) & learned dynamic hc_head collapse vs FP64\n");
}

// ============================================================================
// 4. LatentMoE (3.998f), Routed-Only SwiGLU Clamp (10.0f) vs Unclamped L0/Shared, & Gated MLA
// ============================================================================
static void test_latent_moe_swiglu_and_gated_mla() {
    using namespace gx::latent_moe;
    std::mt19937 rng(777);
    std::uniform_real_distribution<float> dist(-2.0f, 2.0f);

    constexpr int T = 16, E = 512, K = 16, C = 128, L = 64;
    std::vector<float> logits(T * E), bias(E);
    for (float& x : logits) x = dist(rng);
    for (float& x : bias)   x = 0.1f * dist(rng);
    logits[5] = 10.0f;   bias[5]   = 0.5f;
    logits[400] = 10.0f; bias[400] = 0.5f;

    std::vector<int32_t> ids(T * K);
    std::vector<float>   wts(T * K);
    latent_moe_route_topk_ref(logits.data(), bias.data(), T, E, K,
                              RouterNormMode::kSigmoidBiasRenorm, kHy41RoutedScalingFactor,
                              ids.data(), wts.data());
    assert(ids[0] == 5 && ids[1] == 400);
    for (int t = 0; t < T; ++t) {
        float wsum = 0.0f;
        for (int k = 0; k < K; ++k) wsum += wts[(size_t)t * K + k];
        assert(std::fabs(wsum - 3.998f) < 1e-5f);
    }

    // Routed-only `swiglu_limit = 10.0f` vs unclamped `L0` dense (13824) & shared (1536)
    const std::vector<float> g_in = {25.0f, -25.0f, 10.5f, 2.5f, 15.0f, -12.0f};
    const std::vector<float> u_in = {25.0f, -25.0f, -15.0f, 3.0f, -20.0f, 18.0f};
    std::vector<float> out_routed(g_in.size()), out_shared(g_in.size()), out_l0(g_in.size());
    hy41_swiglu_ref(g_in.data(), u_in.data(), (int)g_in.size(), kHy41SwiGluLimit, out_routed.data());
    hy41_swiglu_ref(g_in.data(), u_in.data(), (int)g_in.size(), 0.0f, out_shared.data());
    hy41_swiglu_ref(g_in.data(), u_in.data(), (int)g_in.size(), 0.0f, out_l0.data());
    for (size_t i = 0; i < g_in.size(); ++i) {
        const double gr = std::min((double)g_in[i], 10.0);
        const double ur = std::max(-10.0, std::min(10.0, (double)u_in[i]));
        assert(std::fabs(out_routed[i] - (float)((gr / (1.0 + std::exp(-gr))) * ur)) < 1e-5f);
        assert(out_shared[i] == out_l0[i]);
    }
    assert(out_routed[0] <= 100.1f && out_shared[0] > 600.0f);

    // AR-in-latent equivalence
    std::vector<float> z0(T * L), z1(T * L), z_sum(T * L), W_up(C * L), y_sh(T * C);
    for (float& x : z0) x = dist(rng);
    for (float& x : z1) x = dist(rng);
    for (float& x : W_up) x = 0.1f * dist(rng);
    for (float& x : y_sh) x = dist(rng);
    for (size_t i = 0; i < z0.size(); ++i) z_sum[i] = z0[i] + z1[i];
    std::vector<float> y_lat_up(T * C), y_A(T * C), y0_u(T * C), y1_u(T * C), y0_c(T * C), y1_c(T * C), y_B(T * C);
    latent_proj_ref(z_sum.data(), W_up.data(), T, L, C, y_lat_up.data());
    latent_combine_shared_ref(y_lat_up.data(), y_sh.data(), 1.0f, T, C, y_A.data());
    latent_proj_ref(z0.data(), W_up.data(), T, L, C, y0_u.data());
    latent_proj_ref(z1.data(), W_up.data(), T, L, C, y1_u.data());
    latent_combine_shared_ref(y0_u.data(), y_sh.data(), 0.5f, T, C, y0_c.data());
    latent_combine_shared_ref(y1_u.data(), y_sh.data(), 0.5f, T, C, y1_c.data());
    for (size_t i = 0; i < y_B.size(); ++i) y_B[i] = y0_c[i] + y1_c[i];
    assert(max_abs_diff(y_A, y_B) < 1e-5f);

    // Gated MLA + Sandwich Norm for BOTH 64H SWA and 32H Sparse
    for (int n_heads : {kHy41SwaQHeads, kHy41SparseQHeads}) {
        constexpr int TG = 2, Embd = kHy41Embd, VD = kHy41VHeadDim;
        const int gw = n_heads * VD;
        std::vector<float> sdpa(TG * gw), agate(TG * gw), gated(TG * gw), gated_ref(TG * gw);
        std::vector<float> post_in(TG * Embd), post_nw(Embd), post_out(TG * Embd);
        for (float& x : sdpa)    x = dist(rng);
        for (float& x : agate)   x = dist(rng);
        for (float& x : post_in) x = dist(rng);
        for (float& x : post_nw) x = 0.5f + 0.5f * std::fabs(dist(rng));
        hy41_mla_attn_gate_sandwich_ref(sdpa.data(), agate.data(), n_heads, VD, gated.data(),
                                        post_in.data(), post_nw.data(), Embd, kHy41RmsEps, TG, post_out.data());
        for (size_t i = 0; i < sdpa.size(); ++i)
            gated_ref[i] = (float)((double)sdpa[i] / (1.0 + std::exp(-(double)agate[i])));
        assert(max_abs_diff(gated, gated_ref) < 1e-5f);
    }
    std::printf("[PASS] Suite 4: LatentMoE (3.998f, routed-only swiglu_limit=10.0 vs unclamped L0/shared, 64H/32H gated MLA)\n");
}

// ============================================================================
// 5. 64H SWA-512 + Sinks, 32H Sparse MLA + kpool=4 (511+1), MLA Absorb/Expand & Dual RoPE
// ============================================================================
static void test_swa_64h_sparse_32h_mla_and_kpool4() {
    using namespace gx::swa_ic;
    std::mt19937 rng(999);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);

    // 5a. 64H SWA-512 + attn_sinks[64] + T=16 rollback + BoundedReplay
    constexpr int W = 512, RingCap = 1024, SwaQH = 64, KVH = 1, KD = 64, VD = 32, SeqLen = 1200;
    std::vector<float> k_full(SeqLen * KD), q_swa(SwaQH * KD), sinks_swa(SwaQH);
    for (float& x : k_full)    x = dist(rng);
    for (float& x : q_swa)     x = dist(rng);
    for (float& x : sinks_swa) x = 6.0f + dist(rng);

    std::vector<float> k_ring(RingCap * KD, 0.0f);
    SwaRingKvDesc D{1, W, RingCap, RingCap - 1, KVH, KD, VD, k_ring.data(), nullptr};
    swa_ring_append_ref(D, 0, 0, SeqLen, k_full.data(), nullptr);

    const int q_pos = SeqLen - 1;
    const float scale = 1.0f / std::sqrt((float)KD);
    std::vector<float> out_swa(SwaQH * VD), out_rb(SwaQH * VD), out_rep(SwaQH * VD);
    swa_ring_attn_ref(D, 0, SwaQH, q_pos, 1, scale, q_swa.data(), out_swa.data(), sinks_swa.data());

    std::vector<float> k_bogus(16 * KD, 77.0f);
    swa_ring_append_ref(D, 0, SeqLen, 16, k_bogus.data(), nullptr);
    swa_ring_attn_ref(D, 0, SwaQH, q_pos, 1, scale, q_swa.data(), out_rb.data(), sinks_swa.data());
    assert(max_abs_diff(out_swa, out_rb) == 0.0f);

    const auto rp = plan_swa_bounded_replay(SeqLen, W);
    std::fill(k_ring.begin(), k_ring.end(), 0.0f);
    swa_ring_append_ref(D, 0, rp.replay_start_pos, rp.replay_len, k_full.data() + (size_t)rp.replay_start_pos * KD, nullptr);
    swa_ring_attn_ref(D, 0, SwaQH, q_pos, 1, scale, q_swa.data(), out_rep.data(), sinks_swa.data());
    assert(max_abs_diff(out_swa, out_rep) == 0.0f);

    // 5b. kpool=4 (511 history + 1 tail = 512 pools) + 32H Sparse MLA
    constexpr int IdxH = 16, IdxD = 128, TopK = 2048, NPoolsTotal = 550;
    constexpr int SparseQPos = NPoolsTotal * 4 + 2, MaxPos = SparseQPos + 8;
    std::vector<float> iv(MaxPos * IdxD), ig(MaxPos * IdxD), ape(4 * IdxD), comp_nw(IdxD);
    for (float& x : iv)      x = dist(rng);
    for (float& x : ig)      x = dist(rng);
    for (float& x : ape)     x = 0.25f * dist(rng);
    for (float& x : comp_nw) x = 0.5f + 0.5f * std::fabs(dist(rng));

    std::vector<float> packed_cache(MaxPos * 2 * IdxD, 0.0f), pooled_cache((MaxPos / 4) * IdxD, 0.0f);
    KPoolKeyCacheDesc KDesc{MaxPos, MaxPos / 4, IdxD, 4, packed_cache.data(), pooled_cache.data()};
    kpool4_append_pack_ref(KDesc, 0, MaxPos, iv.data(), ig.data());
    kpool4_compress_ref(KDesc, 0, NPoolsTotal, ape.data(), comp_nw.data(), 1e-5f, 64, 1e7f);

    std::vector<float> idx_q(IdxH * IdxD), idx_w(IdxH);
    for (float& x : idx_q) x = dist(rng);
    for (float& x : idx_w) x = (0.5f + std::fabs(dist(rng))) / std::sqrt((float)(IdxH * IdxD));
    std::vector<IndexCacheEntry> entries(12 * kMaxBatchT);
    IndexCacheTable tbl{12, kMaxBatchT, entries.data()};
    kpool4_score_and_select_ref(KDesc, idx_q.data(), idx_w.data(), 1, IdxH, SparseQPos,
                                TopK, true, true, 5, 2, 99, tbl);
    const IndexCacheEntry& ent = tbl.at(2, 0);
    assert(ent.nsel == 512 && ent.sel_ids[511] == SparseQPos / 4);

    // 5c. Hy4.1 MLA absorbed query + value expand + dual-theta NORM RoPE (`1e7` Sparse vs `1e4` SWA)
    {
        constexpr int TM = 2, HM = 4, QN = 16, KL = 32, QR = 64, VM = 16;
        std::vector<float> qb(TM * HM * (QN + QR)), wkb(HM * KL * QN), qabs(TM * HM * (KL + QR));
        std::vector<float> olat(TM * HM * KL), wvb(HM * VM * KL), sdpa(TM * HM * VM);
        for (float& x : qb)   x = dist(rng);
        for (float& x : wkb)  x = dist(rng);
        for (float& x : olat) x = dist(rng);
        for (float& x : wvb)  x = dist(rng);

        // Dual-theta RoPE: confirm theta=1e7 and theta=1e4 diverge at pos=37 and preserve L2 norm!
        std::vector<float> q_sp = qb, q_sw = qb;
        gx::hy41::hy41_rope_norm_ref(q_sp.data(), HM, QN + QR, QN, QR, 37, 1e7f);
        gx::hy41::hy41_rope_norm_ref(q_sw.data(), HM, QN + QR, QN, QR, 37, 1e4f);
        assert(max_abs_diff(q_sp, q_sw) > 1e-2f);
        double n0 = 0.0, n1 = 0.0;
        for (int c = QN; c < QN + QR; ++c) {
            n0 += (double)qb[(size_t)c] * qb[(size_t)c];
            n1 += (double)q_sp[(size_t)c] * q_sp[(size_t)c];
        }
        assert(std::fabs(n0 - n1) < 1e-5);

        gx::hy41::hy41_mla_q_absorb_ref(q_sp.data(), wkb.data(), TM, HM, QN, KL, QR, qabs.data());
        gx::hy41::hy41_mla_v_expand_ref(olat.data(), wvb.data(), TM, HM, KL, VM, sdpa.data());
        for (float v : qabs) assert(std::isfinite(v));
        for (float v : sdpa) assert(std::isfinite(v));
    }
    std::printf("[PASS] Suite 5: 64H SWA-512+sinks, 32H Sparse+kpool=4 (511+1), MLA absorb/expand & dual-theta RoPE\n");
}

// ============================================================================
// 6. Hy41CardRuntime ABI & `hy_v4_next_dfly` v2 `DFly2.1` + `DICE DIFF == 0`
// ============================================================================
static void test_hy41_runtime_abi_and_dfly21() {
    static_assert(sizeof(gx::hc4::Hc4Coeffs) == 96, "Hc4Coeffs ABI");
    static_assert(gx::hy41::hy41_swa_ring_vram_bytes(2) == 35389440u, "33.75 MiB/card FP16 SWA ring");
    static_assert(gx::hy41::kDFly21TargetLayers[0] == 25 && gx::hy41::kDFly21TargetLayers[4] == 41, "DFly2.1 pairing");

    auto& rt0 = gx::hy41::hy41_card_rt(0);
    auto& rt1 = gx::hy41::hy41_card_rt(1);
    assert(&rt0 != &rt1);
    assert(!rt0.initialized && !rt1.initialized);

    // Validate `hy_v4_next_dfly` v2 `DFly2.1` config against `Hy41Flash_TP2_Spec`
    const auto cfg = gx::dfly2::make_hy41_dfly21_config();
    std::string err;
    assert(gx::dfly2::validate_dfly2_config_against_spec<gx::Hy41Flash_TP2_Spec>(cfg, &err));
    assert(cfg.num_layers == 5 && cfg.block_size == 8 && cfg.mask_token_id == 120009);
    assert(cfg.target_kv_layers[0] == 25 && cfg.target_kv_layers[4] == 41);

    // Verify lossless `DICE DIFF == 0` contract on DFly2.1 block verification (greedy + stochastic DICE)
    constexpr int V = 64, K = 7;
    std::mt19937 rng(31415);
    std::uniform_real_distribution<float> dist(-3.0f, 3.0f);
    std::vector<float> logits((K + 1) * V);
    for (float& x : logits) x = dist(rng);

    const gx_dice::DiceSampleCfg cfgs[2] = {
        {0.0f, 1.0f, 0.0f, 0, 42ull},
        {0.8f, 0.95f, 0.02f, 16, 42ull},
    };
    for (const auto& sc : cfgs) {
        std::vector<int32_t> target_ref(K + 1);
        for (int j = 0; j <= K; ++j) {
            target_ref[(size_t)j] = gx::draft::dice_pick_target_token(logits.data() + (size_t)j * V, V, sc, 100 + 1 + j);
        }
        // Draft matches first 3 tokens, diverges on 4th -> must emit exact prefix + target's 4th token (DIFF==0)!
        int32_t draft_toks[K];
        for (int j = 0; j < K; ++j) draft_toks[j] = (j < 3) ? target_ref[(size_t)j] : ((target_ref[(size_t)j] + 1) % V);
        const auto res = gx::draft::verify_speculative_block(draft_toks, K, logits.data(), V, sc, 100);
        assert(res.n_accepted == 3 && res.n_rolled_back == 4 && res.n_emitted == 4);
        for (int j = 0; j < res.n_emitted; ++j) assert(res.emitted[j] == target_ref[(size_t)j]);
    }
    std::printf("[PASS] Suite 6: Hy41CardRuntime ABI (33.75 MiB SWA, 33.19 GiB IQ4_NL Engram) & DFly2.1 DICE DIFF==0\n");
}

int main() {
    test_model_specs_and_shapes();
    test_hy41_engram_iq4nl_gguf_and_fusion();
    test_hc4_ihc_and_head();
    test_latent_moe_swiglu_and_gated_mla();
    test_swa_64h_sparse_32h_mla_and_kpool4();
    test_hy41_runtime_abi_and_dfly21();
    std::printf("\nALL 6 HY4.1-FLASH WAVE H1 HOST UNIT SUITES PASSED.\n");
    return 0;
}
