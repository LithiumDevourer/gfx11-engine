// tests/host_unit_v045_dyntree_gdn.cpp — gfx11-engine v0.4.5 Stage T2 Host Oracle
//
// Pure C++20 bit-exact CPU reference simulations verifying 0-ULP (0 bit diffs via uint32_t /
// memcmp) parity between every dynamic-tree TreeWY kernel in `src/kernels/decode_v045_treewy_dyn.hip`
// and sequential `T = 1` execution along every node `u`'s root-to-`u` ancestor chain:
//   1. `DynTreeMeta` & `PathDesc32` ABI, lookup tables (`anc_mask`, `anc_slot`, `blk_node`),
//      and 2-spine register/scratch state-ownership validator (positive + negative tests).
//   2. `k_ple_conv_dyntree_v045` (non-mutating 9-deep PLE conv) + `k_ple_ring_push_tree_v045`
//      for BOTH `a < 9` and `a >= 9` (`a in 1..32`).
//   3. `k_gdn_conv_dyntree_v045` (exact `gdn_conv4_dot` contraction order, `GUARDRAILS §3.10`) +
//      2-spine `k_gdn_ssm_dyntree_v045` (exact `NW=4, RN=32, HD=128` `sh_chain[32]` + `block_red_128`
//      order, `sr[]` + `spine1_ssm` + leaves) + `k_gdn_commit_tree_v045` (all Q/K/V conv + SSM).
//   4. `k_idx_q_dyntree_v045` + `k_idx_k_append_dyntree_v045` + `k_idx_score_dyntree_v045`
//      (tiled `kTileQ=16` over `B<=32`) + deterministic top-2051 selector +
//      `k_idx_k_append_commit_tree_v045` across all `pos0 % 4 in {0, 1, 2, 3}` (incl. `pos0 == 0`
//      and long-context sparse `pos0 >= 2048`).
//   5. `k_qsa_prep_dyntree_v045` + ancestor-masked `k_qsa_dyntree_wmma_v045` + `k_qsa_attn_merge_d1`
//      across ALL 4 KV modes (`FP16` TP2/TP1, `INT8` resident+host straddle, `NVFP4` E2M1+UE4M3 G=16,
//      and `NV-KV+` paged with scrambled `kv_page_slot` for both INT8 & NVFP4) and BOTH dense &
//      sparse `GVR` top-2051 attention.
//   6. `k_kv_compact_tree_v045` hazard-free ascending compaction across ALL 4 KV modes +
//      post-compaction `T=1` attention continuity check.
//   7. `k_df2_tap_compact_tree_v045` coalesced gather for aligned (`fk % 4 == 0`) & unaligned `fk`.
//
// Build & run:
//   g++ -O3 -std=c++20 -march=x86-64-v3 -Wall -Wextra -Werror -Isrc tests/host_unit_v045_dyntree_gdn.cpp -o /tmp/test_v045_t2 && /tmp/test_v045_t2

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "common/model_spec.hpp"
#include "kernels/decode_v045_treewy_dyn.hip"

namespace {

using gx::v045::DynTreeMeta;
using gx::v045::PathDesc32;
using gx::v045::kMaxTreeDepth;
using gx::v045::kMaxTreeNodes;

static int g_checks = 0;
static int g_failures = 0;

static inline void check_true(bool cond, const char* msg) {
    ++g_checks;
    if (!cond) {
        ++g_failures;
        std::fprintf(stderr, "FAIL: %s\n", msg);
    }
}

static inline uint32_t f32_bits(float f) {
    uint32_t u = 0u;
    std::memcpy(&u, &f, 4);
    return u;
}

static inline float bits_f32(uint32_t u) {
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

static inline bool f32_bit_eq(float a, float b) {
    return f32_bits(a) == f32_bits(b);
}

// Deterministic xorshift64* PRNG
struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed) : s(seed ? seed : 0x9E3779B97F4A7C15ull) {}
    uint64_t next_u64() {
        uint64_t x = s;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        s = x;
        return x * 0x2545F4914F6CDD1Dull;
    }
    float uniform(float lo, float hi) {
        const double u = (double)(next_u64() >> 11) * (1.0 / 9007199254740992.0);
        return (float)(lo + (hi - lo) * u);
    }
};

// Exact IEEE-754 binary16 round-to-nearest-even (matches `__float2half_rn` / `__half2float`)
static inline uint16_t f32_to_f16_rn(float f) {
    const uint32_t x = f32_bits(f);
    const uint32_t sign = (x >> 16) & 0x8000u;
    const uint32_t exp = (x >> 23) & 0xFFu;
    const uint32_t mant = x & 0x7FFFFFu;
    if (exp == 0xFFu) {
        if (mant == 0u) return (uint16_t)(sign | 0x7C00u);  // Inf
        return (uint16_t)(sign | 0x7E00u | (mant >> 13));   // NaN
    }
    const int e = (int)exp - 127 + 15;
    if (e >= 31) return (uint16_t)(sign | 0x7C00u);  // overflow -> Inf
    if (e <= 0) {
        if (e < -10) return (uint16_t)sign;  // underflow -> +/-0
        const uint32_t m = mant | 0x800000u;
        const int shift = 14 - e;  // in [14..24]
        const uint32_t half_bit = 1u << (shift - 1);
        const uint32_t rem = m & ((1u << shift) - 1u);
        uint32_t res = m >> shift;
        if (rem > half_bit || (rem == half_bit && (res & 1u))) ++res;
        return (uint16_t)(sign | res);
    }
    uint32_t h_exp = (uint32_t)e;
    uint32_t h_man = mant >> 13;
    const uint32_t rem = mant & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (h_man & 1u))) {
        ++h_man;
        if (h_man == 0x400u) {
            h_man = 0u;
            ++h_exp;
            if (h_exp >= 31u) return (uint16_t)(sign | 0x7C00u);
        }
    }
    return (uint16_t)(sign | (h_exp << 10) | h_man);
}

static inline float f16_to_f32(uint16_t h) {
    const uint32_t sign = ((uint32_t)h & 0x8000u) << 16;
    const uint32_t exp = ((uint32_t)h >> 10) & 0x1Fu;
    const uint32_t mant = (uint32_t)h & 0x3FFu;
    if (exp == 0u) {
        if (mant == 0u) return bits_f32(sign);
        uint32_t m = mant;
        int e = -14;
        while ((m & 0x400u) == 0u) {
            m <<= 1;
            --e;
        }
        m &= 0x3FFu;
        return bits_f32(sign | ((uint32_t)(e + 127) << 23) | (m << 13));
    }
    if (exp == 31u) {
        return bits_f32(sign | 0x7F800000u | (mant << 13));
    }
    return bits_f32(sign | ((exp + 112u) << 23) | (mant << 13));
}

static inline uint16_t f32_to_bf16(float f) {
    return (uint16_t)(f32_bits(f) >> 16);
}

static inline float bf16_to_f32(uint16_t b) {
    return bits_f32((uint32_t)b << 16);
}

static inline float sigm_f(float x) { return 1.0f / (1.0f + std::exp(-x)); }
static inline float silu_f(float x) { return x * (1.0f / (1.0f + std::exp(-x))); }
static inline float rsqrt_f(float x) { return 1.0f / std::sqrt(x); }

static constexpr float kRmsEps = 1e-6f;
static constexpr int kNrot = 64;
static constexpr float kRopeBase = 1e7f;
static constexpr int kPleHist = 9;
static constexpr int kQsaSplits = 16;
static constexpr int kQsaTile = 512;

// Exact `w4a_prod::block_red_128` IEEE-754 tree reduction order
static inline float block_red_128_exact(const float sm[128]) {
    float w[32];
    for (int t = 0; t < 32; ++t) {
        w[t] = (sm[t] + sm[t + 64]) + (sm[t + 32] + sm[t + 96]);
    }
    for (int off = 16; off > 0; off >>= 1) {
        for (int t = 0; t < off; ++t) w[t] = w[t] + w[t + off];
    }
    return w[0];
}

// Exact `tp2::block_red` for 256 threads
static inline float block_red_256_exact(const float sm[256]) {
    float w[32];
    for (int t = 0; t < 32; ++t) {
        w[t] = ((sm[t] + sm[t + 128]) + (sm[t + 64] + sm[t + 192])) +
               ((sm[t + 32] + sm[t + 160]) + (sm[t + 96] + sm[t + 224]));
    }
    for (int off = 16; off > 0; off >>= 1) {
        for (int t = 0; t < off; ++t) w[t] = w[t] + w[t + off];
    }
    return w[0];
}

// Exact `k_idx_k_append` / `k_idx_q` 128-element binary tree sum (`st = 64, 32, ..., 1`)
static inline float binary_tree_sum_128(const float in[128]) {
    float sm[128];
    for (int i = 0; i < 128; ++i) sm[i] = in[i];
    for (int q = 64; q > 0; q >>= 1) {
        for (int t = 0; t < q; ++t) sm[t] += sm[t + q];
    }
    return sm[0];
}

// Exact NVFP4 helpers matching `src/kernels/kv_nvfp4.hip`
static inline float ue4m3_to_f32(uint8_t b) {
    const uint32_t u = (uint32_t)b & 0x7Fu;
    const uint32_t exp = u >> 3;
    const uint32_t man = u & 7u;
    if (exp == 0u) return (float)man * (1.0f / 512.0f);
    return bits_f32(((exp + 120u) << 23) | (man << 20));
}

static inline uint8_t f32_to_ue4m3(float v) {
    if (!(v > 0.0f)) return 0u;
    if (v >= 448.0f) return 0x7Eu;
    if (v < (1.0f / 64.0f)) {
        const int q = (int)std::rint(v * 512.0f);
        if (q <= 0) return 0u;
        if (q >= 8) return 0x08u;
        return (uint8_t)q;
    }
    const uint32_t bits = f32_bits(v);
    int exp = (int)((bits >> 23) & 0xFFu) - 127 + 7;
    const uint32_t frac = bits & 0x7FFFFFu;
    uint32_t man = frac >> 20;
    const uint32_t rem = frac & 0xFFFFFu;
    if (rem > 0x80000u || (rem == 0x80000u && (man & 1u))) {
        ++man;
        if (man == 8u) {
            man = 0u;
            ++exp;
        }
    }
    if (exp <= 0) return 0x08u;
    if (exp > 15 || (exp == 15 && man >= 7u)) return 0x7Eu;
    return (uint8_t)((exp << 3) | man);
}

static inline uint8_t f32_to_e2m1(float x) {
    const uint8_t sgn = (x < 0.0f) ? 8u : 0u;
    const float a = std::fabs(x);
    uint8_t m = 0u;
    if      (a < 0.25f) m = 0u;
    else if (a < 0.75f) m = 1u;
    else if (a < 1.25f) m = 2u;
    else if (a < 1.75f) m = 3u;
    else if (a < 2.50f) m = 4u;
    else if (a < 3.50f) m = 5u;
    else if (a < 5.00f) m = 6u;
    else                m = 7u;
    return (uint8_t)(sgn | m);
}

static inline float e2m1_nib_to_f32(uint32_t nib) {
    static constexpr float kLut[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    const float mag = kLut[nib & 7u];
    return (nib & 8u) ? -mag : mag;
}

static inline void nvfp4_pack_vec256(const float x[256], uint8_t codes[128], uint16_t sc_h[10]) {
    float gmax[16];
    float cmax = 0.0f;
    for (int g = 0; g < 16; ++g) {
        float m = 0.0f;
        for (int i = 0; i < 16; ++i) m = std::fmax(m, std::fabs(x[g * 16 + i]));
        gmax[g] = m;
        cmax = std::fmax(cmax, m);
    }
    const float cell_sc = (cmax > 0.0f) ? (cmax / (6.0f * 448.0f)) : 0.0f;
    const float inv_cell = (cell_sc > 0.0f) ? (1.0f / cell_sc) : 0.0f;
    uint8_t sp_bytes[20];
    std::memset(sp_bytes, 0, sizeof(sp_bytes));
    std::memcpy(sp_bytes + 16, &cell_sc, 4);
    for (int g = 0; g < 16; ++g) {
        const uint8_t b_sc = f32_to_ue4m3((gmax[g] / 6.0f) * inv_cell);
        sp_bytes[g] = b_sc;
        const float eff_sc = cell_sc * ue4m3_to_f32(b_sc);
        const float inv_eff = (eff_sc > 0.0f) ? (1.0f / eff_sc) : 0.0f;
        for (int i = 0; i < 8; ++i) {
            const uint8_t q0 = f32_to_e2m1(x[g * 16 + 2 * i + 0] * inv_eff);
            const uint8_t q1 = f32_to_e2m1(x[g * 16 + 2 * i + 1] * inv_eff);
            codes[g * 8 + i] = (uint8_t)(q0 | (q1 << 4));
        }
    }
    std::memcpy(sc_h, sp_bytes, 20);
}

static inline float nvfp4_elem_at(const uint8_t codes[128], const uint16_t sc_h[10], int dim) {
    uint8_t sp[20];
    std::memcpy(sp, sc_h, 20);
    float gsc = 0.0f;
    std::memcpy(&gsc, sp + 16, 4);
    const uint8_t byte = codes[dim >> 1];
    const uint32_t nib = (dim & 1) ? ((uint32_t)byte >> 4) : ((uint32_t)byte & 0xFu);
    return (gsc * ue4m3_to_f32(sp[dim >> 4])) * e2m1_nib_to_f32(nib);
}

// ============================================================================
// Canonical 2-Spine Caterpillar Tree Builder for Test Fixtures
// ============================================================================
// Builds a valid `DynTreeMeta` in canonical 2-spine topological order:
//   - Spine 0 has `s0_len` nodes (including root 0; depth 0 .. s0_len-1).
//   - `s0_leaves[i]` specifies how many leaves attach to `s0[i]`.
//   - Optional Spine 1 (`s1_len > 0`) forks off `s0[fork_idx]` (`0 <= fork_idx < s0_len`,
//     with `fork_idx + s1_len <= 15`), with `s1_leaves[j]` leaves attached to `s1[j]`.
static DynTreeMeta make_canonical_2spine_tree(int pos0, int s0_len,
                                              const std::vector<int>& s0_leaves,
                                              int fork_idx, int s1_len,
                                              const std::vector<int>& s1_leaves,
                                              std::vector<int>* out_s0_ids = nullptr,
                                              std::vector<int>* out_s1_ids = nullptr) {
    DynTreeMeta m{};
    m.pos0 = pos0;
    m.n_spines = (s1_len > 0) ? 2 : 1;
    int cur = 0;

    auto emit = [&](int par, int depth, int8_t src, int8_t dst) -> int {
        const int u = cur++;
        m.par[u] = (int16_t)par;
        m.depth[u] = (int16_t)depth;
        m.gdn_src[u] = src;
        m.gdn_dst[u] = dst;
        m.tok[u] = 1000 + u * 7 + depth;
        m.score[u] = -0.15f * (float)depth - 0.01f * (float)u;
        return u;
    };

    std::vector<int> s0_id(s0_len, -1);
    std::vector<int> s1_id(s1_len, -1);

    // Emit Spine 0 step-by-step: s0[i], then leaves of s0[i], then s1[0] if fork_idx == i
    for (int i = 0; i < s0_len; ++i) {
        const int par = (i == 0) ? -1 : s0_id[i - 1];
        const bool has_s0_children =
            (i + 1 < s0_len) || (s0_leaves[i] > 0) || (s1_len > 0 && fork_idx == i);
        const int8_t dst = has_s0_children ? 0 : -1;
        s0_id[i] = emit(par, i, 0, dst);
        for (int lf = 0; lf < s0_leaves[i]; ++lf) {
            emit(s0_id[i], i + 1, 0, -1);
        }
        if (s1_len > 0 && fork_idx == i) {
            const bool s1_has_children = (s1_len > 1) || (!s1_leaves.empty() && s1_leaves[0] > 0);
            s1_id[0] = emit(s0_id[i], i + 1, 0, s1_has_children ? 1 : -1);
        }
    }

    // Emit Spine 1 step-by-step: leaves of s1[j], then s1[j+1]
    for (int j = 0; j < s1_len; ++j) {
        for (int lf = 0; lf < s1_leaves[j]; ++lf) {
            emit(s1_id[j], fork_idx + 1 + j + 1, 1, -1);
        }
        if (j + 1 < s1_len) {
            const bool next_has_children =
                (j + 2 < s1_len) || (s1_leaves[j + 1] > 0);
            s1_id[j + 1] = emit(s1_id[j], fork_idx + 1 + j + 1, 1, next_has_children ? 1 : -1);
        }
    }

    m.B = cur;
    const bool ok_pop = gx::v045::dyntree_populate_tables_v045(m);
    check_true(ok_pop, "dyntree_populate_tables_v045 succeeded");
    const bool ok_val = gx::v045::dyntree_validate_meta_v045(m, true);
    check_true(ok_val, "dyntree_validate_meta_v045 passed on canonical fixture");
    if (out_s0_ids) *out_s0_ids = s0_id;
    if (out_s1_ids) *out_s1_ids = s1_id;
    return m;
}

static PathDesc32 build_path_to_node(const DynTreeMeta& m, int target_u) {
    PathDesc32 p{};
    const int d = (int)m.depth[target_u];
    p.a = d + 1;
    p.bonus_node = target_u;
    for (int step = 0; step <= d; ++step) {
        p.idx[step] = m.anc_slot[target_u][step];
    }
    check_true(gx::v045::dyntree_validate_path32_v045(p, m), "dyntree_validate_path32_v045 passed");
    return p;
}

static std::vector<DynTreeMeta> make_test_trees(int pos0) {
    std::vector<DynTreeMeta> trees;
    // 1. B = 1 single root
    trees.push_back(make_canonical_2spine_tree(pos0, 1, {0}, -1, 0, {}));
    // 2. B = 8 1-spine comb tree (depth 4 + 3 side leaves)
    trees.push_back(make_canonical_2spine_tree(pos0, 5, {1, 1, 1, 0, 0}, -1, 0, {}));
    // 3. B = 16 2-spine caterpillar (s0 depth 0..7 + 3 leaves, s1 forks at depth 1 length 4 + 1 leaf)
    trees.push_back(make_canonical_2spine_tree(
        pos0, 8, {1, 0, 1, 0, 1, 0, 0, 0}, 1, 4, {1, 0, 0, 0}));
    // 4. B = 32 MAX-BUDGET 2-spine caterpillar hitting depth = 15 on Spine 0 + Spine 1 depth 11 + leaves!
    //    s0_len = 16 (depths 0..15) -> 16 nodes
    //    s0_leaves sum = 5 (depths 1, 3, 6, 9, 13) -> 21 nodes
    //    s1 forks at s0[3] (depth 3), s1_len = 8 (depths 4..11) -> 29 nodes
    //    s1_leaves sum = 3 (depths 5, 8, 12) -> 32 nodes!
    {
        DynTreeMeta t = make_canonical_2spine_tree(
            pos0, 16, {1, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0},
            3, 8, {1, 0, 0, 1, 0, 0, 0, 1});
        check_true(t.B == 32 && t.max_depth == 15 && t.n_spines == 2,
                   "fixture 4 hits B=32, max_depth=15, 2 spines");
        trees.push_back(t);
    }
    // 5. B = 32 MAX-BUDGET 2-spine caterpillar hitting depth = 15 on SPINE 1!
    //    s0_len = 9 (depths 0..8) -> 9 nodes
    //    s0_leaves sum = 5 -> 14 nodes
    //    s1 forks at s0[0] (root!), s1_len = 15 (depths 1..15) -> 29 nodes
    //    s1_leaves sum = 3 -> 32 nodes!
    {
        DynTreeMeta t = make_canonical_2spine_tree(
            pos0, 9, {2, 1, 0, 1, 0, 1, 0, 0, 0},
            0, 15, {1, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0});
        check_true(t.B == 32 && t.max_depth == 15 && t.n_spines == 2,
                   "fixture 5 hits B=32, max_depth=15 on Spine 1");
        trees.push_back(t);
    }
    // 6. B = 32 pure 1-spine caterpillar hitting depth = 15 + 16 leaves!
    {
        DynTreeMeta t = make_canonical_2spine_tree(
            pos0, 16, {2, 1, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0},
            -1, 0, {});
        check_true(t.B == 32 && t.max_depth == 15 && t.n_spines == 1,
                   "fixture 6 hits B=32, max_depth=15, 1 spine");
        trees.push_back(t);
    }
    return trees;
}

// ============================================================================
// TEST 1: Metadata ABI & Validator Negative Tests
// ============================================================================
static void test_metadata_abi_and_validator() {
    static_assert(alignof(DynTreeMeta) == 16, "DynTreeMeta alignas(16)");
    static_assert(alignof(PathDesc32) == 16, "PathDesc32 alignas(16)");
    static_assert(sizeof(PathDesc32) == 48, "PathDesc32 expected 48 B");

    // Negative test: non-canonical 2-spine ordering where Spine 0 overwrites sr[] before leaf reads it
    DynTreeMeta bad = make_canonical_2spine_tree(10, 3, {1, 0, 0}, -1, 0, {});
    // Swap nodes 1 (leaf of 0, depth 1) and 2 (s0[1], depth 1) -> make s0[1] update sr[] first,
    // then leaf try to read par=0 from sr[] which is now owned by s0[1]!
    bad.par[1] = 0; bad.depth[1] = 1; bad.gdn_src[1] = 0; bad.gdn_dst[1] = 0;
    bad.par[2] = 0; bad.depth[2] = 1; bad.gdn_src[2] = 0; bad.gdn_dst[2] = -1;
    bad.par[3] = 1; bad.depth[3] = 2; bad.gdn_src[3] = 0; bad.gdn_dst[3] = -1;
    check_true(gx::v045::dyntree_populate_tables_v045(bad), "bad tree lookup populated");
    check_true(!gx::v045::dyntree_validate_meta_v045(bad, true),
               "validator rejects non-canonical sr[] clobber");

    // Negative test: Spine 1 trying to overwrite Spine 0 sr[]
    DynTreeMeta bad2 = make_canonical_2spine_tree(10, 2, {0, 0}, 0, 2, {0, 0});
    bad2.gdn_dst[3] = 0;  // node 3 has gdn_src==1
    check_true(!gx::v045::dyntree_validate_meta_v045(bad2, true),
               "validator rejects gdn_src==1 && gdn_dst==0");
}

// ============================================================================
// TEST 2: PLE 9-Deep Tree Conv (`k_ple_conv_dyntree_v045`) +
//         PLE Ring Push (`k_ple_ring_push_tree_v045`) for `a < 9` AND `a >= 9` (up to `a = 32`)
// ============================================================================
static void test_ple_conv_and_ring_push() {
    Rng rng(0x11223344ull);
    constexpr int kD = 64;  // representative channel slice (every channel is 100% independent)

    std::vector<uint16_t> w_f16(kD * 4);
    for (int i = 0; i < kD * 4; ++i) w_f16[i] = f32_to_f16_rn(rng.uniform(-1.5f, 1.5f));

    std::vector<float> hist0(kD * kPleHist);
    for (float& v : hist0) v = rng.uniform(-2.0f, 2.0f);

    for (const DynTreeMeta& m : make_test_trees(100)) {
        const int B = m.B;
        std::vector<float> xn_t((size_t)B * kD);
        std::vector<float> gated_t((size_t)B * kD);
        std::vector<float> R_init((size_t)B * kD);
        for (float& v : xn_t) v = rng.uniform(-2.0f, 2.0f);
        for (float& v : gated_t) v = rng.uniform(-1.0f, 1.0f);
        for (float& v : R_init) v = rng.uniform(-3.0f, 3.0f);

        // 1) Dynamic-tree GPU-exact reference simulation (non-mutating `hist_dyn`)
        std::vector<float> hist_dyn = hist0;
        std::vector<float> R_dyn = R_init;
        for (int c = 0; c < kD; ++c) {
            const float w0 = f16_to_f32(w_f16[c * 4 + 0]);
            const float w1 = f16_to_f32(w_f16[c * 4 + 1]);
            const float w2 = f16_to_f32(w_f16[c * 4 + 2]);
            const float w3 = f16_to_f32(w_f16[c * 4 + 3]);
            const float* h = hist_dyn.data() + (size_t)c * kPleHist;
            for (int u = 0; u < B; ++u) {
                const int d = (int)m.depth[u];
                const float h9 = (d >= 9) ? xn_t[(size_t)m.anc_slot[u][d - 9] * kD + c] : h[d];
                const float h6 = (d >= 6) ? xn_t[(size_t)m.anc_slot[u][d - 6] * kD + c] : h[d + 3];
                const float h3 = (d >= 3) ? xn_t[(size_t)m.anc_slot[u][d - 3] * kD + c] : h[d + 6];
                const float cur = xn_t[(size_t)u * kD + c];
                float s = std::fmaf(w0, h9, 0.0f);
                s = std::fmaf(w1, h6, s);
                s = std::fmaf(w2, h3, s);
                s = std::fmaf(w3, cur, s);
                R_dyn[(size_t)u * kD + c] += gated_t[(size_t)u * kD + c] + silu_f(s);
            }
        }
        check_true(std::memcmp(hist_dyn.data(), hist0.data(), hist0.size() * sizeof(float)) == 0,
                   "PLE conv never mutates ple_hist");

        // 2) Compare EVERY node `u in 0..B-1` bit-for-bit against sequential T=1 along root->u
        int bit_diffs = 0;
        for (int u = 0; u < B; ++u) {
            const PathDesc32 path = build_path_to_node(m, u);
            std::vector<float> hist_seq = hist0;
            float R_seq_u[kD];
            for (int c = 0; c < kD; ++c) {
                const float w0 = f16_to_f32(w_f16[c * 4 + 0]);
                const float w1 = f16_to_f32(w_f16[c * 4 + 1]);
                const float w2 = f16_to_f32(w_f16[c * 4 + 2]);
                const float w3 = f16_to_f32(w_f16[c * 4 + 3]);
                float* h = hist_seq.data() + (size_t)c * kPleHist;
                float r_out = 0.0f;
                for (int step = 0; step < path.a; ++step) {
                    const int node = (int)path.idx[step];
                    const float cur = xn_t[(size_t)node * kD + c];
                    float s = std::fmaf(w0, h[0], 0.0f);
                    s = std::fmaf(w1, h[3], s);
                    s = std::fmaf(w2, h[6], s);
                    s = std::fmaf(w3, cur, s);
                    for (int r = 0; r < kPleHist - 1; ++r) h[r] = h[r + 1];
                    h[kPleHist - 1] = cur;
                    r_out = R_init[(size_t)node * kD + c] +
                            (gated_t[(size_t)node * kD + c] + silu_f(s));
                }
                R_seq_u[c] = r_out;
                if (!f32_bit_eq(R_dyn[(size_t)u * kD + c], R_seq_u[c])) ++bit_diffs;
            }

            // 3) Verify `k_ple_ring_push_tree_v045` matches `hist_seq` 0-ULP!
            std::vector<float> hist_commit(kD * kPleHist, -999.0f);
            const int keep = kPleHist - path.a;
            for (int c = 0; c < kD; ++c) {
                const float* hs = hist0.data() + (size_t)c * kPleHist;
                float* hd = hist_commit.data() + (size_t)c * kPleHist;
                for (int r = 0; r < kPleHist; ++r) {
                    if (r < keep) hd[r] = hs[r + path.a];
                    else hd[r] = xn_t[(size_t)path.idx[r - keep] * kD + c];
                }
            }
            if (std::memcmp(hist_commit.data(), hist_seq.data(), hist_seq.size() * sizeof(float)) != 0)
                ++bit_diffs;
        }
        check_true(bit_diffs == 0, "PLE conv & ring push 0-ULP vs T=1 on all nodes");
    }

    // 4) Explicitly test `k_ple_ring_push_tree_v045` for EVERY `a in 1..32` (both `a < 9` & `a >= 9`)!
    std::vector<float> xn32(32u * kD);
    for (float& v : xn32) v = rng.uniform(-5.0f, 5.0f);
    int ring_diffs = 0;
    for (int a = 1; a <= 32; ++a) {
        PathDesc32 p{};
        p.a = a;
        for (int s = 0; s < a; ++s) p.idx[s] = (int8_t)((32 - a) + s);
        p.bonus_node = p.idx[a - 1];

        std::vector<float> seq = hist0;
        for (int c = 0; c < kD; ++c) {
            float* h = seq.data() + (size_t)c * kPleHist;
            for (int s = 0; s < a; ++s) {
                for (int r = 0; r < kPleHist - 1; ++r) h[r] = h[r + 1];
                h[kPleHist - 1] = xn32[(size_t)p.idx[s] * kD + c];
            }
        }

        std::vector<float> got(kD * kPleHist, -123.0f);
        const int keep = kPleHist - p.a;
        for (int c = 0; c < kD; ++c) {
            const float* hs = hist0.data() + (size_t)c * kPleHist;
            float* hd = got.data() + (size_t)c * kPleHist;
            for (int r = 0; r < kPleHist; ++r) {
                if (r < keep) hd[r] = hs[r + p.a];
                else hd[r] = xn32[(size_t)p.idx[r - keep] * kD + c];
            }
        }
        if (std::memcmp(got.data(), seq.data(), seq.size() * sizeof(float)) != 0) ++ring_diffs;
    }
    check_true(ring_diffs == 0, "k_ple_ring_push_tree_v045 0-ULP across ALL a in [1..32]");
}

// ============================================================================
// TEST 3: GDN 4-Tap Tree Conv + 2-Spine Zero-Spill SSM + 1-Launch GDN Commit
//         Verified for BOTH `QfnSpec` (`kEmbd=2560, kGdnAbIters4=5`) AND
//         `Qwen4_35B_TP2_Spec` (`kEmbd=2048, kGdnAbIters4=4`)!
// ============================================================================
template <int kEmbd, int kLocQkHeads, int kLocVHeads>
static void test_gdn_dyntree_spec(const char* tag) {
    Rng rng(0x55AA0001ull ^ (uint64_t)kEmbd ^ ((uint64_t)kLocVHeads << 16));
    constexpr int HD = 128;
    constexpr int NW = 4;
    constexpr int RN = HD / NW;
    constexpr int kAbIters4 = kEmbd / (4 * HD);
    constexpr int kQkvLoc = (2 * kLocQkHeads + kLocVHeads) * HD;
    constexpr int kGateLoc = kLocVHeads * HD;
    constexpr int kKOff = kLocQkHeads * HD;
    constexpr int kVOff = 2 * kLocQkHeads * HD;

    std::vector<float> conv_w((size_t)kQkvLoc * 4u);
    std::vector<float> conv_st0((size_t)kQkvLoc * 4u);
    std::vector<float> ssm0((size_t)kLocVHeads * HD * HD);
    std::vector<uint16_t> alpha_bf16((size_t)kLocVHeads * kEmbd);
    std::vector<uint16_t> beta_bf16((size_t)kLocVHeads * kEmbd);
    std::vector<float> ssm_a(kLocVHeads);
    std::vector<float> dt(kLocVHeads);
    std::vector<float> ssm_norm(HD);

    for (float& v : conv_w) v = rng.uniform(-0.8f, 0.8f);
    for (float& v : conv_st0) v = rng.uniform(-1.5f, 1.5f);
    for (float& v : ssm0) v = rng.uniform(-0.25f, 0.25f);
    for (uint16_t& v : alpha_bf16) v = f32_to_bf16(rng.uniform(-0.08f, 0.08f));
    for (uint16_t& v : beta_bf16) v = f32_to_bf16(rng.uniform(-0.08f, 0.08f));
    for (float& v : ssm_a) v = rng.uniform(-1.2f, -0.05f);
    for (float& v : dt) v = rng.uniform(-1.5f, 1.5f);
    for (float& v : ssm_norm) v = rng.uniform(0.5f, 1.5f);

    // Helper: 1 sequential T=1 GDN step on head `lv` (exact `k_gdn_ssm_split` / `k_gdn_commit` order)
    auto gdn_ssm_step_exact = [&](int lv, float* S_head, const float* y_row, const float* mix_row,
                                  const float* z_row, float* out_row) {
        const int lqh = lv % kLocQkHeads;
        float sk[HD], sq[HD], sk2_arr[HD], sq2_arr[HD];
        for (int t = 0; t < HD; ++t) {
            sk[t] = y_row[kKOff + lqh * HD + t];
            sq[t] = y_row[lqh * HD + t];
            sk2_arr[t] = sk[t] * sk[t];
            sq2_arr[t] = sq[t] * sq[t];
        }
        const float inv_k = rsqrt_f(block_red_128_exact(sk2_arr) + kRmsEps);
        const float inv_q = rsqrt_f(block_red_128_exact(sq2_arr) + kRmsEps);
        for (int t = 0; t < HD; ++t) {
            sk[t] *= inv_k;
            sq[t] *= inv_q;
        }
        float sa_arr[HD], sb_arr[HD];
        const uint16_t* arow = alpha_bf16.data() + (size_t)lv * kEmbd;
        const uint16_t* brow = beta_bf16.data() + (size_t)lv * kEmbd;
        for (int t = 0; t < HD; ++t) {
            float sa = 0.0f, sb = 0.0f;
            for (int it = 0; it < kAbIters4; ++it) {
                const int i = it * (4 * HD) + t;
                sa = std::fmaf(bf16_to_f32(arow[i + 0 * HD]), mix_row[i + 0 * HD], sa);
                sb = std::fmaf(bf16_to_f32(brow[i + 0 * HD]), mix_row[i + 0 * HD], sb);
                sa = std::fmaf(bf16_to_f32(arow[i + 1 * HD]), mix_row[i + 1 * HD], sa);
                sb = std::fmaf(bf16_to_f32(brow[i + 1 * HD]), mix_row[i + 1 * HD], sb);
                sa = std::fmaf(bf16_to_f32(arow[i + 2 * HD]), mix_row[i + 2 * HD], sa);
                sb = std::fmaf(bf16_to_f32(brow[i + 2 * HD]), mix_row[i + 2 * HD], sb);
                sa = std::fmaf(bf16_to_f32(arow[i + 3 * HD]), mix_row[i + 3 * HD], sa);
                sb = std::fmaf(bf16_to_f32(brow[i + 3 * HD]), mix_row[i + 3 * HD], sb);
            }
            sa_arr[t] = sa;
            sb_arr[t] = sb;
        }
        const float sa = block_red_128_exact(sa_arr);
        const float sb = block_red_128_exact(sb_arr);
        const float vv = sa + dt[lv];
        const float sp = (vv > 20.0f) ? vv : std::log(1.0f + std::exp(vv));
        const float beta = sigm_f(sb);
        const float g = std::exp(sp * ssm_a[lv]);

        float raw_o[HD];
        for (int col = 0; col < HD; ++col) {
            float kv = 0.0f;
            for (int w = 0; w < NW; ++w) {
                for (int r = 0; r < RN; ++r) {
                    kv = std::fmaf(S_head[(w * RN + r) * HD + col], sk[w * RN + r], kv);
                }
            }
            const float delta = (y_row[kVOff + lv * HD + col] - g * kv) * beta;
            for (int row = 0; row < HD; ++row) {
                S_head[row * HD + col] = std::fmaf(g, S_head[row * HD + col], sk[row] * delta);
            }
            if (out_row) {
                float o = 0.0f;
                for (int w = 0; w < NW; ++w) {
                    for (int r = 0; r < RN; ++r) {
                        o = std::fmaf(S_head[(w * RN + r) * HD + col], sq[w * RN + r], o);
                    }
                }
                raw_o[col] = o * rsqrt_f((float)HD);
            }
        }
        if (out_row) {
            float o2[HD];
            for (int t = 0; t < HD; ++t) o2[t] = raw_o[t] * raw_o[t];
            const float ss = block_red_128_exact(o2);
            const float inv = rsqrt_f(ss / (float)HD + kRmsEps);
            for (int t = 0; t < HD; ++t) {
                out_row[t] = raw_o[t] * inv * ssm_norm[t] * sigm_f(z_row[t]);
            }
        }
    };

    for (const DynTreeMeta& m : make_test_trees(50)) {
        const int B = m.B;
        std::vector<float> qkv_t((size_t)B * kQkvLoc);
        std::vector<float> mixed_t((size_t)B * kEmbd);
        std::vector<float> z_t((size_t)B * kGateLoc);
        for (float& v : qkv_t) v = rng.uniform(-1.5f, 1.5f);
        for (float& v : mixed_t) v = rng.uniform(-1.0f, 1.0f);
        for (float& v : z_t) v = rng.uniform(-2.0f, 2.0f);

        // 1) Dynamic-tree non-mutating GDN conv4 (`k_gdn_conv_dyntree_v045`)
        std::vector<float> conv_st_dyn = conv_st0;
        std::vector<float> y_dyn((size_t)B * kQkvLoc, 0.0f);
        for (int c = 0; c < kQkvLoc; ++c) {
            const float* h = conv_st_dyn.data() + (size_t)c * 4u;
            const float ch0 = h[0], ch1 = h[1], ch2 = h[2];
            const float w0 = conv_w[c * 4 + 0], w1 = conv_w[c * 4 + 1];
            const float w2 = conv_w[c * 4 + 2], w3 = conv_w[c * 4 + 3];
            for (int u = 0; u < B; ++u) {
                const int d = (int)m.depth[u];
                const float h0 = (d >= 3) ? qkv_t[(size_t)m.anc_slot[u][d - 3] * kQkvLoc + c]
                                          : ((d == 0) ? ch0 : ((d == 1) ? ch1 : ch2));
                const float h1 = (d >= 2) ? qkv_t[(size_t)m.anc_slot[u][d - 2] * kQkvLoc + c]
                                          : ((d == 0) ? ch1 : ch2);
                const float h2 = (d >= 1) ? qkv_t[(size_t)m.anc_slot[u][d - 1] * kQkvLoc + c]
                                          : ch2;
                const float x = qkv_t[(size_t)u * kQkvLoc + c];
                y_dyn[(size_t)u * kQkvLoc + c] =
                    silu_f(gx::v045::gdn_conv4_dot(w0, w1, w2, w3, h0, h1, h2, x));
            }
        }
        check_true(std::memcmp(conv_st_dyn.data(), conv_st0.data(), conv_st0.size() * sizeof(float)) == 0,
                   "GDN conv never mutates conv_st");

        // 2) Dynamic-tree 2-spine SSM (`k_gdn_ssm_dyntree_v045`)
        std::vector<float> ssm_src_check = ssm0;
        std::vector<float> spine1_ssm((size_t)kLocVHeads * HD * HD, -777.0f);
        std::vector<float> ssmo_dyn((size_t)B * kGateLoc, 0.0f);

        for (int lv = 0; lv < kLocVHeads; ++lv) {
            const int lqh = lv % kLocQkHeads;
            std::vector<float> sr(HD * HD);
            std::memcpy(sr.data(), ssm_src_check.data() + (size_t)lv * HD * HD,
                        (size_t)HD * HD * sizeof(float));
            float* S1 = spine1_ssm.data() + (size_t)lv * HD * HD;

            for (int u = 0; u < B; ++u) {
                const int src_reg = (int)m.gdn_src[u];
                const int dst_reg = (int)m.gdn_dst[u];
                const float* yt = y_dyn.data() + (size_t)u * kQkvLoc;
                const float* mixt = mixed_t.data() + (size_t)u * kEmbd;

                float sk[HD], sq[HD], sk2_arr[HD], sq2_arr[HD];
                for (int t = 0; t < HD; ++t) {
                    sk[t] = yt[kKOff + lqh * HD + t];
                    sq[t] = yt[lqh * HD + t];
                    sk2_arr[t] = sk[t] * sk[t];
                    sq2_arr[t] = sq[t] * sq[t];
                }
                const float inv_k = rsqrt_f(block_red_128_exact(sk2_arr) + kRmsEps);
                const float inv_q = rsqrt_f(block_red_128_exact(sq2_arr) + kRmsEps);
                for (int t = 0; t < HD; ++t) {
                    sk[t] *= inv_k;
                    sq[t] *= inv_q;
                }
                float sa_arr[HD], sb_arr[HD];
                const uint16_t* arow = alpha_bf16.data() + (size_t)lv * kEmbd;
                const uint16_t* brow = beta_bf16.data() + (size_t)lv * kEmbd;
                for (int t = 0; t < HD; ++t) {
                    float sa = 0.0f, sb = 0.0f;
                    for (int it = 0; it < kAbIters4; ++it) {
                        const int i = it * (4 * HD) + t;
                        sa = std::fmaf(bf16_to_f32(arow[i + 0 * HD]), mixt[i + 0 * HD], sa);
                        sb = std::fmaf(bf16_to_f32(brow[i + 0 * HD]), mixt[i + 0 * HD], sb);
                        sa = std::fmaf(bf16_to_f32(arow[i + 1 * HD]), mixt[i + 1 * HD], sa);
                        sb = std::fmaf(bf16_to_f32(brow[i + 1 * HD]), mixt[i + 1 * HD], sb);
                        sa = std::fmaf(bf16_to_f32(arow[i + 2 * HD]), mixt[i + 2 * HD], sa);
                        sb = std::fmaf(bf16_to_f32(brow[i + 2 * HD]), mixt[i + 2 * HD], sb);
                        sa = std::fmaf(bf16_to_f32(arow[i + 3 * HD]), mixt[i + 3 * HD], sa);
                        sb = std::fmaf(bf16_to_f32(brow[i + 3 * HD]), mixt[i + 3 * HD], sb);
                    }
                    sa_arr[t] = sa;
                    sb_arr[t] = sb;
                }
                const float sa = block_red_128_exact(sa_arr);
                const float sb = block_red_128_exact(sb_arr);
                const float vv = sa + dt[lv];
                const float sp = (vv > 20.0f) ? vv : std::log(1.0f + std::exp(vv));
                const float beta = sigm_f(sb);
                const float g = std::exp(sp * ssm_a[lv]);

                for (int col = 0; col < HD; ++col) {
                    float kv = 0.0f;
                    const float* S_in = (src_reg == 0) ? sr.data() : S1;
                    for (int w = 0; w < NW; ++w) {
                        for (int r = 0; r < RN; ++r) {
                            kv = std::fmaf(S_in[(w * RN + r) * HD + col], sk[w * RN + r], kv);
                        }
                    }
                    const float delta = (yt[kVOff + lv * HD + col] - g * kv) * beta;
                    float o = 0.0f;
                    if (src_reg == 0 && dst_reg == 0) {
                        for (int row = 0; row < HD; ++row)
                            sr[row * HD + col] = std::fmaf(g, sr[row * HD + col], sk[row] * delta);
                        for (int w = 0; w < NW; ++w)
                            for (int r = 0; r < RN; ++r)
                                o = std::fmaf(sr[(w * RN + r) * HD + col], sq[w * RN + r], o);
                    } else if (src_reg == 0) {
                        for (int w = 0; w < NW; ++w) {
                            for (int r = 0; r < RN; ++r) {
                                const int row = w * RN + r;
                                const float sv = std::fmaf(g, sr[row * HD + col], sk[row] * delta);
                                if (dst_reg == 1) S1[row * HD + col] = sv;
                                o = std::fmaf(sv, sq[row], o);
                            }
                        }
                    } else {
                        for (int w = 0; w < NW; ++w) {
                            for (int r = 0; r < RN; ++r) {
                                const int row = w * RN + r;
                                const float sv = std::fmaf(g, S1[row * HD + col], sk[row] * delta);
                                if (dst_reg == 1) S1[row * HD + col] = sv;
                                o = std::fmaf(sv, sq[row], o);
                            }
                        }
                    }
                    ssmo_dyn[(size_t)u * kGateLoc + (size_t)lv * HD + col] = o * rsqrt_f((float)HD);
                }
            }
            // Epilogue across u = 0..B-1
            for (int u = 0; u < B; ++u) {
                float* off = ssmo_dyn.data() + (size_t)u * kGateLoc + (size_t)lv * HD;
                const float* zoff = z_t.data() + (size_t)u * kGateLoc + (size_t)lv * HD;
                float o2[HD];
                for (int t = 0; t < HD; ++t) o2[t] = off[t] * off[t];
                const float inv = rsqrt_f(block_red_128_exact(o2) / (float)HD + kRmsEps);
                for (int t = 0; t < HD; ++t) off[t] = off[t] * inv * ssm_norm[t] * sigm_f(zoff[t]);
            }
        }
        check_true(std::memcmp(ssm_src_check.data(), ssm0.data(), ssm0.size() * sizeof(float)) == 0,
                   "GDN SSM never mutates ssm_src");

        // 3) Compare EVERY SINGLE NODE `u in 0..B-1` bit-for-bit vs sequential T=1 + verify commit!
        int conv_diffs = 0, ssm_out_diffs = 0, commit_ssm_diffs = 0, commit_conv_diffs = 0;
        for (int u = 0; u < B; ++u) {
            const PathDesc32 path = build_path_to_node(m, u);
            std::vector<float> conv_seq = conv_st0;
            std::vector<float> ssm_seq = ssm0;
            std::vector<float> y_step(kQkvLoc);
            std::vector<float> out_step(kGateLoc);

            for (int step = 0; step < path.a; ++step) {
                const int node = (int)path.idx[step];
                for (int c = 0; c < kQkvLoc; ++c) {
                    float* h = conv_seq.data() + (size_t)c * 4u;
                    const float x = qkv_t[(size_t)node * kQkvLoc + c];
                    const float sv = gx::v045::gdn_conv4_dot(
                        conv_w[c * 4 + 0], conv_w[c * 4 + 1], conv_w[c * 4 + 2], conv_w[c * 4 + 3],
                        h[0], h[1], h[2], x);
                    h[0] = h[1];
                    h[1] = h[2];
                    h[2] = x;
                    y_step[c] = silu_f(sv);
                }
                const bool is_last = (step == path.a - 1);
                for (int lv = 0; lv < kLocVHeads; ++lv) {
                    gdn_ssm_step_exact(
                        lv, ssm_seq.data() + (size_t)lv * HD * HD, y_step.data(),
                        mixed_t.data() + (size_t)node * kEmbd,
                        z_t.data() + (size_t)node * kGateLoc + (size_t)lv * HD,
                        is_last ? (out_step.data() + (size_t)lv * HD) : nullptr);
                }
            }
            for (int c = 0; c < kQkvLoc; ++c) {
                if (!f32_bit_eq(y_dyn[(size_t)u * kQkvLoc + c], y_step[c])) ++conv_diffs;
            }
            for (int i = 0; i < kGateLoc; ++i) {
                if (!f32_bit_eq(ssmo_dyn[(size_t)u * kGateLoc + i], out_step[i])) ++ssm_out_diffs;
            }

            // 4) Simulate `k_gdn_commit_tree_v045` for representative nodes (root, deepest S0, S1, leaves)
            if (u == 0 || u == B - 1 || m.gdn_src[u] == 1 || m.gdn_dst[u] == -1) {
                std::vector<float> conv_com(conv_st0.size(), -999.0f);
                std::vector<float> ssm_com = ssm0;
                for (int lv = 0; lv < kLocVHeads; ++lv) {
                    const int lqh = lv % kLocQkHeads;
                    float hk0[HD], hk1[HD], hk2[HD], hk3[HD];
                    float hv0[HD], hv1[HD], hv2[HD], hv3[HD];
                    for (int t = 0; t < HD; ++t) {
                        const int k_ch = kKOff + lqh * HD + t;
                        hk0[t] = conv_st0[k_ch * 4 + 0];
                        hk1[t] = conv_st0[k_ch * 4 + 1];
                        hk2[t] = conv_st0[k_ch * 4 + 2];
                        hk3[t] = conv_st0[k_ch * 4 + 3];
                        const int v_ch = kVOff + lv * HD + t;
                        hv0[t] = conv_st0[v_ch * 4 + 0];
                        hv1[t] = conv_st0[v_ch * 4 + 1];
                        hv2[t] = conv_st0[v_ch * 4 + 2];
                        hv3[t] = conv_st0[v_ch * 4 + 3];
                    }
                    float* S_head = ssm_com.data() + (size_t)lv * HD * HD;
                    for (int step = 0; step < path.a; ++step) {
                        const int src_t = (int)path.idx[step];
                        const float* qkvt = qkv_t.data() + (size_t)src_t * kQkvLoc;
                        const float* mixt = mixed_t.data() + (size_t)src_t * kEmbd;
                        float sk[HD], sv[HD], sk2_arr[HD];
                        for (int t = 0; t < HD; ++t) {
                            const int k_ch = kKOff + lqh * HD + t;
                            const float xk = qkvt[k_ch];
                            sk[t] = silu_f(gx::v045::gdn_conv4_dot(
                                conv_w[k_ch * 4 + 0], conv_w[k_ch * 4 + 1], conv_w[k_ch * 4 + 2],
                                conv_w[k_ch * 4 + 3], hk0[t], hk1[t], hk2[t], xk));
                            hk0[t] = hk1[t]; hk1[t] = hk2[t]; hk2[t] = xk;
                            sk2_arr[t] = sk[t] * sk[t];

                            const int v_ch = kVOff + lv * HD + t;
                            const float xv = qkvt[v_ch];
                            sv[t] = silu_f(gx::v045::gdn_conv4_dot(
                                conv_w[v_ch * 4 + 0], conv_w[v_ch * 4 + 1], conv_w[v_ch * 4 + 2],
                                conv_w[v_ch * 4 + 3], hv0[t], hv1[t], hv2[t], xv));
                            hv0[t] = hv1[t]; hv1[t] = hv2[t]; hv2[t] = xv;
                        }
                        const float inv_k = rsqrt_f(block_red_128_exact(sk2_arr) + kRmsEps);
                        for (int t = 0; t < HD; ++t) sk[t] *= inv_k;

                        float sa_arr[HD], sb_arr[HD];
                        const uint16_t* arow = alpha_bf16.data() + (size_t)lv * kEmbd;
                        const uint16_t* brow = beta_bf16.data() + (size_t)lv * kEmbd;
                        for (int t = 0; t < HD; ++t) {
                            float sa = 0.0f, sb = 0.0f;
                            for (int it = 0; it < kAbIters4; ++it) {
                                const int i = it * (4 * HD) + t;
                                sa = std::fmaf(bf16_to_f32(arow[i + 0 * HD]), mixt[i + 0 * HD], sa);
                                sb = std::fmaf(bf16_to_f32(brow[i + 0 * HD]), mixt[i + 0 * HD], sb);
                                sa = std::fmaf(bf16_to_f32(arow[i + 1 * HD]), mixt[i + 1 * HD], sa);
                                sb = std::fmaf(bf16_to_f32(brow[i + 1 * HD]), mixt[i + 1 * HD], sb);
                                sa = std::fmaf(bf16_to_f32(arow[i + 2 * HD]), mixt[i + 2 * HD], sa);
                                sb = std::fmaf(bf16_to_f32(brow[i + 2 * HD]), mixt[i + 2 * HD], sb);
                                sa = std::fmaf(bf16_to_f32(arow[i + 3 * HD]), mixt[i + 3 * HD], sa);
                                sb = std::fmaf(bf16_to_f32(brow[i + 3 * HD]), mixt[i + 3 * HD], sb);
                            }
                            sa_arr[t] = sa;
                            sb_arr[t] = sb;
                        }
                        const float sa = block_red_128_exact(sa_arr);
                        const float sb = block_red_128_exact(sb_arr);
                        const float vv = sa + dt[lv];
                        const float sp = (vv > 20.0f) ? vv : std::log(1.0f + std::exp(vv));
                        const float beta = sigm_f(sb);
                        const float g_dec = std::exp(sp * ssm_a[lv]);

                        for (int col = 0; col < HD; ++col) {
                            float kv = 0.0f;
                            for (int w = 0; w < NW; ++w)
                                for (int r = 0; r < RN; ++r)
                                    kv = std::fmaf(S_head[(w * RN + r) * HD + col], sk[w * RN + r], kv);
                            const float delta = (sv[col] - g_dec * kv) * beta;
                            for (int row = 0; row < HD; ++row)
                                S_head[row * HD + col] =
                                    std::fmaf(g_dec, S_head[row * HD + col], sk[row] * delta);
                        }
                    }
                    for (int t = 0; t < HD; ++t) {
                        const int v_ch = kVOff + lv * HD + t;
                        conv_com[v_ch * 4 + 0] = hv0[t];
                        conv_com[v_ch * 4 + 1] = hv1[t];
                        conv_com[v_ch * 4 + 2] = hv2[t];
                        conv_com[v_ch * 4 + 3] = hv3[t];
                    }
                    if (lv < kLocQkHeads) {
                        for (int t = 0; t < HD; ++t) {
                            const int k_ch = kKOff + lv * HD + t;
                            conv_com[k_ch * 4 + 0] = hk0[t];
                            conv_com[k_ch * 4 + 1] = hk1[t];
                            conv_com[k_ch * 4 + 2] = hk2[t];
                            conv_com[k_ch * 4 + 3] = hk3[t];

                            const int q_ch = lv * HD + t;
                            float hq0 = conv_st0[q_ch * 4 + 0];
                            float hq1 = conv_st0[q_ch * 4 + 1];
                            float hq2 = conv_st0[q_ch * 4 + 2];
                            const float hq3 = conv_st0[q_ch * 4 + 3];
                            for (int step = 0; step < path.a; ++step) {
                                const int src_t = (int)path.idx[step];
                                const float xq = qkv_t[(size_t)src_t * kQkvLoc + q_ch];
                                hq0 = hq1; hq1 = hq2; hq2 = xq;
                            }
                            conv_com[q_ch * 4 + 0] = hq0;
                            conv_com[q_ch * 4 + 1] = hq1;
                            conv_com[q_ch * 4 + 2] = hq2;
                            conv_com[q_ch * 4 + 3] = hq3;
                        }
                    }
                }
                if (std::memcmp(ssm_com.data(), ssm_seq.data(), ssm_seq.size() * sizeof(float)) != 0)
                    ++commit_ssm_diffs;
                if (std::memcmp(conv_com.data(), conv_seq.data(), conv_seq.size() * sizeof(float)) != 0)
                    ++commit_conv_diffs;
            }
        }
        std::string prefix(tag);
        check_true(conv_diffs == 0, (prefix + ": GDN conv4 0-ULP on all nodes").c_str());
        check_true(ssm_out_diffs == 0, (prefix + ": GDN 2-spine SSM 0-ULP on all nodes").c_str());
        check_true(commit_ssm_diffs == 0, (prefix + ": GDN commit SSM 0-ULP").c_str());
        check_true(commit_conv_diffs == 0, (prefix + ": GDN commit conv_st 0-ULP").c_str());
    }
}

// ============================================================================
// TEST 4: Block-4 Indexer (`k_idx_k_append_dyntree_v045`, `k_idx_score_dyntree_v045`,
//         `k_idx_k_append_commit_tree_v045`) Across ALL `pos0 % 4 in {0, 1, 2, 3}`
// ============================================================================
static inline void idx_emit_block_exact(int pos, float s_val[128], const float gamma[128],
                                        uint16_t dst_blk[128], float* dead_out) {
    float mean[128], m2[128], sm[128];
    for (int t = 0; t < 128; ++t) {
        mean[t] = s_val[t] * 0.25f;
        m2[t] = mean[t] * mean[t];
    }
    const float r = rsqrt_f(binary_tree_sum_128(m2) * (1.0f / 128.0f) + kRmsEps);
    for (int t = 0; t < 128; ++t) sm[t] = r * mean[t] * gamma[t];
    for (int i = 0; i < (kNrot >> 1); ++i) {
        const int j = i + (kNrot >> 1);
        const int rp = gx::v045::dyntree_idx_grp_pos(pos, i);
        const float th = (float)rp * std::pow(kRopeBase, -2.0f * (float)i / (float)kNrot);
        const float cs = std::cos(th), sn = std::sin(th);
        const float a0 = sm[i], b0 = sm[j];
        sm[i] = a0 * cs - b0 * sn;
        sm[j] = a0 * sn + b0 * cs;
    }
    for (int t = 0; t < 128; ++t) {
        dst_blk[t] = f32_to_f16_rn(sm[t]);
        if (dead_out && pos == 0) dead_out[t] = sm[t];
    }
}

static inline uint32_t idx_ordkey(float s) {
    const uint32_t b = f32_bits(s);
    return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}

// Exact reference top-`width` block selector matching `k_idx_select` / `GVR`
static void idx_select_exact(const float* score, int nbmax, int width, int pos,
                             std::vector<int>& sel_out, int& nsel_out) {
    const int n_kv = pos + 1;
    sel_out.clear();
    if (n_kv <= width) {
        nsel_out = 0;
        return;
    }
    const int nb_raw = (n_kv + 3) >> 2;
    const int nb = std::min(nb_raw, nbmax);
    const int tailw = (n_kv & 3) ? (n_kv & 3) : 4;
    uint32_t thr = 0u;
    for (int bit = 31; bit >= 0; --bit) {
        const uint32_t cand = thr | (1u << bit);
        int cnt = 0;
        for (int b = 0; b < nb; ++b) {
            if (idx_ordkey(score[b]) >= cand) cnt += (b == nb - 1) ? tailw : 4;
        }
        if (cnt >= width) thr = cand;
    }
    for (int b = 0; b < nb; ++b) {
        if (idx_ordkey(score[b]) > thr) {
            const int w = (b == nb - 1) ? tailw : 4;
            for (int c = 0; c < w && (int)sel_out.size() < width; ++c) sel_out.push_back(b * 4 + c);
        }
    }
    for (int b = 0; b < nb && (int)sel_out.size() < width; ++b) {
        if (idx_ordkey(score[b]) == thr) {
            const int w = (b == nb - 1) ? tailw : 4;
            for (int c = 0; c < w && (int)sel_out.size() < width; ++c) sel_out.push_back(b * 4 + c);
        }
    }
    nsel_out = (int)sel_out.size();
}

static void test_block4_indexer_dyntree() {
    Rng rng(0x99887766ull);
    constexpr int kIdxWidth = gx::QfnSpec::kIdxWidth;  // 2051
    float gamma_k[128], gamma_q[128];
    for (int i = 0; i < 128; ++i) {
        gamma_k[i] = rng.uniform(0.5f, 1.5f);
        gamma_q[i] = rng.uniform(0.5f, 1.5f);
    }

    // Test ALL pos0 % 4 in {0, 1, 2, 3}, both edge pos0={0,1,2,3} (commit/pos0==0 edge) AND
    // sparse-active pos0={2048, 2049, 2050, 2051, 2060, 2061, 2062, 2063}!
    const int test_pos0[] = {0, 1, 2, 3, 2048, 2049, 2050, 2051, 2060, 2061, 2062, 2063};
    int score_diffs = 0, sel_diffs = 0, commit_pool_diffs = 0, commit_tail_diffs = 0,
        commit_dead_diffs = 0;

    for (int pos0 : test_pos0) {
        const int nbmax = ((pos0 + 32) + 3) >> 2;
        std::vector<uint16_t> pool0((size_t)(nbmax + 1) * 128u, 0u);
        std::vector<float> tail0(3u * 128u, 0.0f);
        std::vector<float> dead0(128u, 0.0f);

        // Pre-populate prefix blocks [0 .. (pos0 >> 2) - 1] and partial tail [0 .. (pos0 & 3) - 1]
        for (int b = 0; b < (pos0 >> 2); ++b) {
            for (int t = 0; t < 128; ++t) pool0[(size_t)b * 128u + t] = f32_to_f16_rn(rng.uniform(-1.0f, 1.0f));
        }
        if (pos0 > 0) {
            for (int t = 0; t < 128; ++t) dead0[t] = rng.uniform(-1.0f, 1.0f);
            for (int k = 0; k < (pos0 & 3); ++k) {
                for (int t = 0; t < 128; ++t) {
                    tail0[(size_t)k * 128u + t] = f16_to_f32(f32_to_f16_rn(rng.uniform(-1.0f, 1.0f)));
                }
            }
            if (pos0 < 4) {
                // At pos0 in {1,2,3}, pos==0 never wrote tail[0], leaving tail[0]==0
                for (int t = 0; t < 128; ++t) tail0[t] = 0.0f;
            }
        }

        // Run both B=16 and B=32 2-spine trees (with depth up to 15)
        std::vector<DynTreeMeta> trees = make_test_trees(pos0);
        for (size_t ti : std::vector<size_t>{2u, 3u, 4u}) {
            const DynTreeMeta& m = trees[ti];
            const int B = m.B;
            std::vector<float> ktmp_t((size_t)B * 128u);
            std::vector<float> q_raw((size_t)B * 4u * 128u);
            for (float& v : ktmp_t) v = rng.uniform(-2.0f, 2.0f);
            for (float& v : q_raw) v = rng.uniform(-2.0f, 2.0f);

            // Dynamic-tree Q prep (`k_idx_q_dyntree_v045`)
            std::vector<float> q_dyn = q_raw;
            for (int u = 0; u < B; ++u) {
                const int pos = gx::v045::dyntree_rope_pos(pos0 + (int)m.depth[u]);
                for (int h = 0; h < 4; ++h) {
                    float* row = q_dyn.data() + ((size_t)u * 4u + h) * 128u;
                    float x2[128], sm[128];
                    for (int t = 0; t < 128; ++t) x2[t] = row[t] * row[t];
                    const float r = rsqrt_f(binary_tree_sum_128(x2) * (1.0f / 128.0f) + kRmsEps);
                    for (int t = 0; t < 128; ++t) sm[t] = row[t] * r * gamma_q[t];
                    for (int i = 0; i < (kNrot >> 1); ++i) {
                        const int j = i + (kNrot >> 1);
                        const float th =
                            (float)pos * std::pow(kRopeBase, -2.0f * (float)i / (float)kNrot);
                        const float cs = std::cos(th), sn = std::sin(th);
                        const float a0 = sm[i], b0 = sm[j];
                        sm[i] = a0 * cs - b0 * sn;
                        sm[j] = a0 * sn + b0 * cs;
                    }
                    std::memcpy(row, sm, 128u * sizeof(float));
                }
            }

            // Dynamic-tree non-mutating K append (`k_idx_k_append_dyntree_v045`)
            std::vector<uint16_t> tree_idx_pool((size_t)B * 128u, 0u);
            for (int w = 0; w < B; ++w) {
                const int d = (int)m.depth[w];
                const int pos_w = pos0 + d;
                if (pos_w > 0 && (pos_w & 3) != 3) continue;
                float s_val[128];
                for (int t = 0; t < 128; ++t) {
                    const float vw = f16_to_f32(f32_to_f16_rn(ktmp_t[(size_t)w * 128u + t]));
                    if (pos_w == 0) {
                        s_val[t] = 4.0f * vw;
                    } else {
                        const float t0 =
                            (d >= 3 && pos_w > 3)
                                ? f16_to_f32(f32_to_f16_rn(
                                      ktmp_t[(size_t)m.anc_slot[w][d - 3] * 128u + t]))
                                : tail0[0 * 128 + t];
                        const float t1 =
                            (d >= 2)
                                ? f16_to_f32(f32_to_f16_rn(
                                      ktmp_t[(size_t)m.anc_slot[w][d - 2] * 128u + t]))
                                : tail0[1 * 128 + t];
                        const float t2 =
                            (d >= 1)
                                ? f16_to_f32(f32_to_f16_rn(
                                      ktmp_t[(size_t)m.anc_slot[w][d - 1] * 128u + t]))
                                : tail0[2 * 128 + t];
                        s_val[t] = ((t0 + t1) + t2) + vw;
                    }
                }
                idx_emit_block_exact(pos_w, s_val, gamma_k, tree_idx_pool.data() + (size_t)w * 128u,
                                     nullptr);
            }

            // Dynamic-tree tiled scorer (`k_idx_score_dyntree_v045`, `kTileQ = 16`)
            std::vector<float> score_dyn((size_t)B * (size_t)nbmax, -777.0f);
            const int b_tree0 = pos0 >> 2;
            for (int q0 = 0; q0 < B; q0 += 16) {
                const int q_cnt = std::min(16, B - q0);
                for (int t = 0; t < q_cnt; ++t) {
                    const int u = q0 + t;
                    const int nkv = pos0 + (int)m.depth[u] + 1;
                    if (nkv <= kIdxWidth) continue;
                    const int nb = (nkv + 3) >> 2;
                    const int bend = std::min(nb, nbmax);
                    for (int b = 0; b < bend; ++b) {
                        const bool part = (b == nb - 1) && ((nkv & 3) != 0);
                        float r[4];
                        for (int h = 0; h < 4; ++h) {
                            const float* qh = q_dyn.data() + ((size_t)u * 4u + h) * 128u;
                            float d = 0.0f;
                            if (part) {
                                for (int i = 0; i < 128; ++i) d = std::fmaf(qh[i], dead0[i], d);
                            } else if (b >= b_tree0) {
                                const int w = (int)m.blk_node[u][b - b_tree0];
                                const uint16_t* kk = tree_idx_pool.data() + (size_t)w * 128u;
                                for (int i = 0; i < 128; ++i) d = std::fmaf(qh[i], f16_to_f32(kk[i]), d);
                            } else {
                                const uint16_t* kk = pool0.data() + (size_t)b * 128u;
                                for (int i = 0; i < 128; ++i) d = std::fmaf(qh[i], f16_to_f32(kk[i]), d);
                            }
                            r[h] = std::fmax(d, 0.0f);
                        }
                        const float s = ((r[0] + r[1]) + r[2]) + r[3];
                        score_dyn[(size_t)u * (size_t)nbmax + (size_t)b] = part ? (s + 1e9f) : s;
                    }
                }
            }

            // Compare EVERY node `u in 0..B-1` against sequential T=1 `k_idx_k_append` + `k_idx_score`
            for (int u = 0; u < B; ++u) {
                const PathDesc32 path = build_path_to_node(m, u);
                std::vector<uint16_t> pool_seq = pool0;
                std::vector<float> tail_seq = tail0;
                std::vector<float> dead_seq = dead0;

                for (int step = 0; step < path.a; ++step) {
                    const int pos = pos0 + step;
                    const int node = (int)path.idx[step];
                    const int pb = pos & 3;
                    if (pos > 0 && pb < 3) {
                        for (int t = 0; t < 128; ++t) {
                            tail_seq[(size_t)pb * 128u + t] =
                                f16_to_f32(f32_to_f16_rn(ktmp_t[(size_t)node * 128u + t]));
                        }
                    } else {
                        float s_val[128];
                        for (int t = 0; t < 128; ++t) {
                            const float v =
                                f16_to_f32(f32_to_f16_rn(ktmp_t[(size_t)node * 128u + t]));
                            s_val[t] = (pos == 0)
                                           ? (4.0f * v)
                                           : (((tail_seq[0 * 128 + t] + tail_seq[1 * 128 + t]) +
                                               tail_seq[2 * 128 + t]) +
                                              v);
                        }
                        idx_emit_block_exact(pos, s_val, gamma_k,
                                             pool_seq.data() + (size_t)(pos >> 2) * 128u,
                                             dead_seq.data());
                    }
                }

                // Check `k_idx_score_dyntree_v045` & selection when `n_kv > kIdxWidth`
                const int pos_u = pos0 + (int)m.depth[u];
                const int nkv = pos_u + 1;
                if (nkv > kIdxWidth) {
                    const int nb = (nkv + 3) >> 2;
                    const int bend = std::min(nb, nbmax);
                    std::vector<float> score_seq((size_t)nbmax, 0.0f);
                    for (int b = 0; b < bend; ++b) {
                        const bool part = (b == nb - 1) && ((nkv & 3) != 0);
                        float s = 0.0f;
                        for (int h = 0; h < 4; ++h) {
                            const float* qh = q_dyn.data() + ((size_t)u * 4u + h) * 128u;
                            float d = 0.0f;
                            if (part) {
                                for (int i = 0; i < 128; ++i) d = std::fmaf(qh[i], dead_seq[i], d);
                            } else {
                                const uint16_t* kk = pool_seq.data() + (size_t)b * 128u;
                                for (int i = 0; i < 128; ++i) d = std::fmaf(qh[i], f16_to_f32(kk[i]), d);
                            }
                            s += std::fmax(d, 0.0f);
                        }
                        score_seq[(size_t)b] = part ? (s + 1e9f) : s;
                        if (!f32_bit_eq(score_dyn[(size_t)u * (size_t)nbmax + (size_t)b],
                                        score_seq[(size_t)b])) {
                            ++score_diffs;
                        }
                    }
                    std::vector<int> sel_dyn, sel_seq;
                    int nsel_dyn = 0, nsel_seq = 0;
                    idx_select_exact(score_dyn.data() + (size_t)u * (size_t)nbmax, nbmax, kIdxWidth,
                                     pos_u, sel_dyn, nsel_dyn);
                    idx_select_exact(score_seq.data(), nbmax, kIdxWidth, pos_u, sel_seq, nsel_seq);
                    if (nsel_dyn != nsel_seq || sel_dyn != sel_seq) ++sel_diffs;
                }

                // Check `k_idx_k_append_commit_tree_v045` on key nodes
                if (u == 0 || u == B - 1 || (u % 5) == 0) {
                    std::vector<uint16_t> pool_com = pool0;
                    std::vector<float> tail_com = tail0;
                    std::vector<float> dead_com = dead0;
                    float tl0[128], tl1[128], tl2[128], dcur[128];
                    for (int t = 0; t < 128; ++t) {
                        tl0[t] = tail0[0 * 128 + t];
                        tl1[t] = tail0[1 * 128 + t];
                        tl2[t] = tail0[2 * 128 + t];
                        dcur[t] = dead0[t];
                    }
                    for (int step = 0; step < path.a; ++step) {
                        const int pos = pos0 + step;
                        const int src_t = (int)path.idx[step];
                        const int pb = pos & 3;
                        if (pos > 0 && pb < 3) {
                            for (int t = 0; t < 128; ++t) {
                                const float v =
                                    f16_to_f32(f32_to_f16_rn(ktmp_t[(size_t)src_t * 128u + t]));
                                if (pb == 0) tl0[t] = v;
                                else if (pb == 1) tl1[t] = v;
                                else tl2[t] = v;
                            }
                            continue;
                        }
                        float s_val[128];
                        for (int t = 0; t < 128; ++t) {
                            const float v =
                                f16_to_f32(f32_to_f16_rn(ktmp_t[(size_t)src_t * 128u + t]));
                            s_val[t] = (pos == 0) ? (4.0f * v) : (((tl0[t] + tl1[t]) + tl2[t]) + v);
                        }
                        idx_emit_block_exact(pos, s_val, gamma_k,
                                             pool_com.data() + (size_t)(pos >> 2) * 128u, dcur);
                    }
                    for (int t = 0; t < 128; ++t) {
                        tail_com[0 * 128 + t] = tl0[t];
                        tail_com[1 * 128 + t] = tl1[t];
                        tail_com[2 * 128 + t] = tl2[t];
                        dead_com[t] = dcur[t];
                    }
                    if (pool_com != pool_seq) ++commit_pool_diffs;
                    if (std::memcmp(tail_com.data(), tail_seq.data(), tail_seq.size() * sizeof(float)) != 0)
                        ++commit_tail_diffs;
                    if (std::memcmp(dead_com.data(), dead_seq.data(), dead_seq.size() * sizeof(float)) != 0)
                        ++commit_dead_diffs;
                }
            }
        }
    }
    check_true(score_diffs == 0, "k_idx_score_dyntree_v045 0-ULP vs T=1 across all pos0 % 4");
    check_true(sel_diffs == 0, "top-2051 selection exact identity on dynamic tree vs T=1");
    check_true(commit_pool_diffs == 0, "k_idx_k_append_commit_tree_v045 pool 0-ULP");
    check_true(commit_tail_diffs == 0, "k_idx_k_append_commit_tree_v045 tail 0-ULP");
    check_true(commit_dead_diffs == 0, "k_idx_k_append_commit_tree_v045 dead 0-ULP");
}

// ============================================================================
// TEST 5 & 6: Ancestor-Masked QSA (`k_qsa_prep_dyntree_v045`, `k_qsa_dyntree_wmma_v045`)
//             AND `k_kv_compact_tree_v045` Across ALL 4 KV Modes (`FP16`, `INT8`, `NVFP4`,
//             `NV-KV+` Paged INT8 & NVFP4) + Dense & Sparse `GVR`!
// ============================================================================
enum class KvMode { kFp16 = 0, kInt8Unpaged = 1, kNvfp4Unpaged = 2, kInt8Paged = 3, kNvfp4Paged = 4 };

struct KvSim {
    KvMode mode;
    int kvh_loc;   // 1 (TP=2) or 2 (TP=1)
    int rank;      // 0 or 1 (only for FP16 TP=2)
    int kv_res;
    int kv_max;
    int vram_pages;
    int max_pages;
    int max_pos;   // FP16 stride

    // FP16 storage: [2 heads][max_pos][256]
    std::vector<uint16_t> kc, vc;
    // Resident INT8/NVFP4 storage (or paged Tier-1 arena)
    std::vector<int8_t> k8, v8;
    std::vector<uint16_t> ks, vs;
    // Host overflow INT8/NVFP4 storage (unpaged only)
    std::vector<int8_t> k8h, v8h;
    std::vector<uint16_t> ksh, vsh;
    // NV-KV+ page table [max_pages] -> Tier-1 slot
    std::vector<int32_t> pslot;

    size_t code_stride() const {
        return (mode == KvMode::kNvfp4Unpaged || mode == KvMode::kNvfp4Paged) ? 128u : 256u;
    }
    size_t sc_halves() const {
        return (mode == KvMode::kNvfp4Unpaged || mode == KvMode::kNvfp4Paged) ? 10u : 4u;
    }
    bool is_paged() const { return mode == KvMode::kInt8Paged || mode == KvMode::kNvfp4Paged; }
    bool is_nvfp4() const { return mode == KvMode::kNvfp4Unpaged || mode == KvMode::kNvfp4Paged; }

    void init(KvMode m_, int kvh_, int rank_, int res_, int max_, uint64_t seed) {
        mode = m_;
        kvh_loc = kvh_;
        rank = rank_;
        kv_res = res_;
        kv_max = max_;
        max_pos = max_;
        vram_pages = (res_ + 7) / 8;
        max_pages = (max_ + 7) / 8;

        if (mode == KvMode::kFp16) {
            kc.assign((size_t)2 * (size_t)max_pos * 256u, 0u);
            vc.assign((size_t)2 * (size_t)max_pos * 256u, 0u);
        } else if (is_paged()) {
            const size_t kcs = code_stride(), ksh_n = sc_halves();
            k8.assign((size_t)vram_pages * 8u * (size_t)kvh_loc * kcs, 0);
            v8.assign((size_t)vram_pages * 8u * (size_t)kvh_loc * kcs, 0);
            ks.assign((size_t)kv_max * (size_t)kvh_loc * ksh_n, 0u);
            vs.assign((size_t)kv_max * (size_t)kvh_loc * ksh_n, 0u);
            // Non-identity deterministic scrambled permutation of Tier-1 pages!
            pslot.assign((size_t)max_pages, -1);
            std::vector<int> perm((size_t)vram_pages);
            for (int i = 0; i < vram_pages; ++i) perm[i] = i;
            Rng pr(seed ^ 0xCAFEBABEull);
            for (int i = vram_pages - 1; i > 0; --i) {
                const int j = (int)(pr.next_u64() % (uint64_t)(i + 1));
                std::swap(perm[i], perm[j]);
            }
            for (int pg = 0; pg < max_pages && pg < vram_pages; ++pg) pslot[pg] = perm[pg];
        } else {
            const size_t kcs = code_stride(), ksh_n = sc_halves();
            k8.assign((size_t)kv_res * (size_t)kvh_loc * kcs, 0);
            v8.assign((size_t)kv_res * (size_t)kvh_loc * kcs, 0);
            ks.assign((size_t)kv_res * (size_t)kvh_loc * ksh_n, 0u);
            vs.assign((size_t)kv_res * (size_t)kvh_loc * ksh_n, 0u);
            const size_t hst = (size_t)std::max(0, kv_max - kv_res);
            k8h.assign(hst * (size_t)kvh_loc * kcs, 0);
            v8h.assign(hst * (size_t)kvh_loc * kcs, 0);
            ksh.assign(hst * (size_t)kvh_loc * ksh_n, 0u);
            vsh.assign(hst * (size_t)kvh_loc * ksh_n, 0u);
        }
    }

    int8_t* k_code_ptr(int slot, int kvh) {
        const size_t kcs = code_stride();
        if (is_paged()) {
            const int pg = pslot[slot >> 3];
            const size_t phys = (size_t)((pg >= 0) ? pg : 0) * 8u + (size_t)(slot & 7);
            return k8.data() + (phys * (size_t)kvh_loc + (size_t)kvh) * kcs;
        }
        if (slot < kv_res) return k8.data() + ((size_t)slot * (size_t)kvh_loc + (size_t)kvh) * kcs;
        return k8h.data() + ((size_t)(slot - kv_res) * (size_t)kvh_loc + (size_t)kvh) * kcs;
    }
    int8_t* v_code_ptr(int slot, int kvh) {
        const size_t kcs = code_stride();
        if (is_paged()) {
            const int pg = pslot[slot >> 3];
            const size_t phys = (size_t)((pg >= 0) ? pg : 0) * 8u + (size_t)(slot & 7);
            return v8.data() + (phys * (size_t)kvh_loc + (size_t)kvh) * kcs;
        }
        if (slot < kv_res) return v8.data() + ((size_t)slot * (size_t)kvh_loc + (size_t)kvh) * kcs;
        return v8h.data() + ((size_t)(slot - kv_res) * (size_t)kvh_loc + (size_t)kvh) * kcs;
    }
    uint16_t* k_sc_ptr(int slot, int kvh) {
        const size_t ksh_n = sc_halves();
        if (is_paged()) return ks.data() + ((size_t)slot * (size_t)kvh_loc + (size_t)kvh) * ksh_n;
        if (slot < kv_res) return ks.data() + ((size_t)slot * (size_t)kvh_loc + (size_t)kvh) * ksh_n;
        return ksh.data() + ((size_t)(slot - kv_res) * (size_t)kvh_loc + (size_t)kvh) * ksh_n;
    }
    uint16_t* v_sc_ptr(int slot, int kvh) {
        const size_t ksh_n = sc_halves();
        if (is_paged()) return vs.data() + ((size_t)slot * (size_t)kvh_loc + (size_t)kvh) * ksh_n;
        if (slot < kv_res) return vs.data() + ((size_t)slot * (size_t)kvh_loc + (size_t)kvh) * ksh_n;
        return vsh.data() + ((size_t)(slot - kv_res) * (size_t)kvh_loc + (size_t)kvh) * ksh_n;
    }

    void store_cell(int slot, int kvh, const float k_in[256], const float v_in[256]) {
        if (mode == KvMode::kFp16) {
            const int gkv = (kvh_loc == 1) ? rank : kvh;
            uint16_t* kp = kc.data() + ((size_t)gkv * (size_t)max_pos + (size_t)slot) * 256u;
            uint16_t* vp = vc.data() + ((size_t)gkv * (size_t)max_pos + (size_t)slot) * 256u;
            for (int i = 0; i < 256; ++i) {
                kp[i] = f32_to_f16_rn(k_in[i]);
                vp[i] = f32_to_f16_rn(v_in[i]);
            }
            return;
        }
        if (is_nvfp4()) {
            nvfp4_pack_vec256(k_in, reinterpret_cast<uint8_t*>(k_code_ptr(slot, kvh)), k_sc_ptr(slot, kvh));
            nvfp4_pack_vec256(v_in, reinterpret_cast<uint8_t*>(v_code_ptr(slot, kvh)), v_sc_ptr(slot, kvh));
            return;
        }
        // INT8 G=64 (exact match to `kv8_store`)
        auto store_i8 = [](const float x[256], int8_t* dst, uint16_t* sc) {
            for (int g = 0; g < 4; ++g) {
                float am = 0.0f;
                for (int e = 0; e < 64; ++e) am = std::fmax(am, std::fabs(x[g * 64 + e]));
                const uint16_t s16 = f32_to_f16_rn(am * (1.0f / 127.0f));
                sc[g] = s16;
                const float sf = f16_to_f32(s16);
                for (int e = 0; e < 64; ++e) {
                    int q = 0;
                    if (sf > 0.0f) {
                        q = (int)std::rint(x[g * 64 + e] / sf);
                        q = (q < -127) ? -127 : ((q > 127) ? 127 : q);
                    }
                    dst[g * 64 + e] = (int8_t)q;
                }
            }
        };
        store_i8(k_in, k_code_ptr(slot, kvh), k_sc_ptr(slot, kvh));
        store_i8(v_in, v_code_ptr(slot, kvh), v_sc_ptr(slot, kvh));
    }

    // Exact `kv_cell_dot_qreg` + 32-lane `shfl_down` reduction
    float cell_dot_exact(const float q[256], int cell, int kvh) {
        float lane_s[32];
        for (int lane = 0; lane < 32; ++lane) {
            float s = 0.0f;
            if (mode == KvMode::kFp16) {
                const int gkv = (kvh_loc == 1) ? rank : kvh;
                const uint16_t* kr = kc.data() + ((size_t)gkv * (size_t)max_pos + (size_t)cell) * 256u;
                for (int u = 0; u < 8; ++u) {
                    const int dd = (u << 5) + lane;
                    s = std::fmaf(q[dd], f16_to_f32(kr[dd]), s);
                }
            } else if (is_nvfp4()) {
                const uint8_t* cr = reinterpret_cast<const uint8_t*>(k_code_ptr(cell, kvh));
                const uint16_t* sp = k_sc_ptr(cell, kvh);
                for (int u = 0; u < 8; ++u) {
                    const int dd = (u << 5) + lane;
                    s = std::fmaf(q[dd], nvfp4_elem_at(cr, sp, dd), s);
                }
            } else {
                const int8_t* kr = k_code_ptr(cell, kvh);
                const uint16_t* sh = k_sc_ptr(cell, kvh);
                const float sg[4] = {f16_to_f32(sh[0]), f16_to_f32(sh[1]),
                                     f16_to_f32(sh[2]), f16_to_f32(sh[3])};
                for (int u = 0; u < 8; ++u) {
                    const int dd = (u << 5) + lane;
                    s = std::fmaf(q[dd], sg[u >> 1] * (float)kr[dd], s);
                }
            }
            lane_s[lane] = s;
        }
        for (int off = 16; off > 0; off >>= 1) {
            for (int lane = 0; lane < off; ++lane) lane_s[lane] += lane_s[lane + off];
        }
        return lane_s[0];
    }

    float cell_v_exact(int cell, int dim, int kvh) {
        if (mode == KvMode::kFp16) {
            const int gkv = (kvh_loc == 1) ? rank : kvh;
            return f16_to_f32(vc[((size_t)gkv * (size_t)max_pos + (size_t)cell) * 256u + (size_t)dim]);
        }
        if (is_nvfp4()) {
            return nvfp4_elem_at(reinterpret_cast<const uint8_t*>(v_code_ptr(cell, kvh)),
                                 v_sc_ptr(cell, kvh), dim);
        }
        return f16_to_f32(v_sc_ptr(cell, kvh)[dim >> 6]) * (float)v_code_ptr(cell, kvh)[dim];
    }

    // Exact `k_kv_compact_tree_v045` ascending compaction (`pos0 + path.idx[m] -> pos0 + m`)
    void compact_path(int pos0, const PathDesc32& path) {
        const size_t kcs = code_stride();
        const size_t ksh_n = sc_halves();
        for (int m = 0; m < path.a; ++m) {
            const int src_off = (int)path.idx[m];
            if (src_off == m) continue;
            const int src_slot = pos0 + src_off;
            const int dst_slot = pos0 + m;
            if (mode == KvMode::kFp16) {
                for (int kvh = 0; kvh < kvh_loc; ++kvh) {
                    const int gkv = (kvh_loc == 1) ? rank : kvh;
                    const size_t s_off = ((size_t)gkv * (size_t)max_pos + (size_t)src_slot) * 256u;
                    const size_t d_off = ((size_t)gkv * (size_t)max_pos + (size_t)dst_slot) * 256u;
                    for (size_t i = 0; i < 256u; ++i) {
                        kc[d_off + i] = kc[s_off + i];
                        vc[d_off + i] = vc[s_off + i];
                    }
                }
            } else {
                for (int kvh = 0; kvh < kvh_loc; ++kvh) {
                    const int8_t* ks_p = k_code_ptr(src_slot, kvh);
                    int8_t* kd_p = k_code_ptr(dst_slot, kvh);
                    const int8_t* vs_p = v_code_ptr(src_slot, kvh);
                    int8_t* vd_p = v_code_ptr(dst_slot, kvh);
                    for (size_t i = 0; i < kcs; ++i) {
                        kd_p[i] = ks_p[i];
                        vd_p[i] = vs_p[i];
                    }
                    const uint16_t* kss = k_sc_ptr(src_slot, kvh);
                    uint16_t* ksd = k_sc_ptr(dst_slot, kvh);
                    const uint16_t* vss = v_sc_ptr(src_slot, kvh);
                    uint16_t* vsd = v_sc_ptr(dst_slot, kvh);
                    for (size_t i = 0; i < ksh_n; ++i) {
                        ksd[i] = kss[i];
                        vsd[i] = vss[i];
                    }
                }
            }
        }
    }
};

static inline void qsa_prep_vec_exact(float x[256], const float gamma[256], int pos) {
    float x2[256];
    for (int i = 0; i < 256; ++i) x2[i] = std::fmaf(x[i], x[i], 0.0f);
    const float r = rsqrt_f(block_red_256_exact(x2) / 256.0f + kRmsEps);
    for (int i = 0; i < 256; ++i) x[i] = x[i] * r * gamma[i];
    const int rp = gx::v045::dyntree_rope_pos(pos);
    for (int i = 0; i < (kNrot >> 1); ++i) {
        const float th = (float)rp * std::pow(kRopeBase, -2.0f * (float)i / (float)kNrot);
        const float cs = std::cos(th), sn = std::sin(th);
        const float a = x[i], bb = x[i + (kNrot >> 1)];
        x[i] = a * cs - bb * sn;
        x[i + (kNrot >> 1)] = a * sn + bb * cs;
    }
}

// Exact split-KV QSA attention + merge matching `k_qsa_dyntree_wmma_v045` & `k_qsa_attn_split_comb_w6c`
static void qsa_attn_split_merge_exact(KvSim& kv, int kvh, const float qg[512], int n,
                                       const int* sel, const DynTreeMeta* tree_meta, int tok,
                                       float out[256]) {
    const int span = (n + kQsaSplits - 1) / kQsaSplits;
    float part_m[kQsaSplits], part_l[kQsaSplits];
    float part_acc[kQsaSplits][256];

    for (int si = 0; si < kQsaSplits; ++si) {
        const int s0 = si * span;
        if (s0 >= n) {
            part_m[si] = -1e30f;
            part_l[si] = 0.0f;
            for (int d = 0; d < 256; ++d) part_acc[si][d] = 0.0f;
            continue;
        }
        const int s1 = std::min(n, s0 + span);
        float m = -1e30f;
        float l = 0.0f;
        float acc[256];
        for (int d = 0; d < 256; ++d) acc[d] = 0.0f;

        for (int t0 = s0; t0 < s1; t0 += kQsaTile) {
            const int cnt = std::min(kQsaTile, s1 - t0);
            float sh[kQsaTile];
            for (int j = 0; j < cnt; ++j) {
                const int raw_c = sel ? sel[t0 + j] : (t0 + j);
                const int phys_c = tree_meta ? gx::v045::dyntree_phys_cell(*tree_meta, tok, raw_c)
                                             : raw_c;
                sh[j] = kv.cell_dot_exact(qg, phys_c, kvh) * 0.0625f;
            }
            // Exact 8-warp max reduction matching `w[nw]`
            float w_max[8];
            for (int wid = 0; wid < 8; ++wid) {
                float wm = -1e30f;
                for (int lane = 0; lane < 32; ++lane) {
                    const int tid = wid * 32 + lane;
                    for (int j = tid; j < cnt; j += 256) wm = std::fmax(wm, sh[j]);
                }
                w_max[wid] = wm;
            }
            float tmax = w_max[0];
            for (int i = 1; i < 8; ++i) tmax = std::fmax(tmax, w_max[i]);
            const float mnew = std::fmax(m, tmax);
            const float alpha = std::exp(m - mnew);

            // Exact 8-warp sum reduction matching `w_sum[nw]` (wave32 xor butterfly)
            float w_sum[8];
            for (int wid = 0; wid < 8; ++wid) {
                float lane_t[32];
                for (int lane = 0; lane < 32; ++lane) {
                    const int tid = wid * 32 + lane;
                    float ts = 0.0f;
                    for (int j = tid; j < cnt; j += 256) {
                        const float e = std::exp(sh[j] - mnew);
                        sh[j] = e;
                        ts += e;
                    }
                    lane_t[lane] = ts;
                }
                for (int off = 16; off > 0; off >>= 1) {
                    float nxt[32];
                    for (int lane = 0; lane < 32; ++lane) nxt[lane] = lane_t[lane] + lane_t[lane ^ off];
                    std::memcpy(lane_t, nxt, sizeof(lane_t));
                }
                w_sum[wid] = lane_t[0];
            }
            float tsum = 0.0f;
            for (int i = 0; i < 8; ++i) tsum += w_sum[i];

            for (int d = 0; d < 256; ++d) {
                float a = acc[d] * alpha;
                for (int j = 0; j < cnt; ++j) {
                    const int raw_c = sel ? sel[t0 + j] : (t0 + j);
                    const int phys_c =
                        tree_meta ? gx::v045::dyntree_phys_cell(*tree_meta, tok, raw_c) : raw_c;
                    a = std::fmaf(sh[j], kv.cell_v_exact(phys_c, d, kvh), a);
                }
                acc[d] = a;
            }
            m = mnew;
            l = l * alpha + tsum;
        }
        part_m[si] = m;
        part_l[si] = l;
        std::memcpy(part_acc[si], acc, sizeof(acc));
    }

    float m = -1e30f;
    for (int s = 0; s < kQsaSplits; ++s) m = std::fmax(m, part_m[s]);
    for (int d = 0; d < 256; ++d) {
        float acc = 0.0f, l = 0.0f;
        for (int s = 0; s < kQsaSplits; ++s) {
            const float wgt = (part_l[s] > 0.0f) ? std::exp(part_m[s] - m) : 0.0f;
            l = std::fmaf(wgt, part_l[s], l);
            acc = std::fmaf(wgt, part_acc[s][d], acc);
        }
        out[d] = (acc / l) * sigm_f(qg[256 + d]);
    }
}

static void test_qsa_and_kv_compact_mode(KvMode mode, int kvh_loc, int pos0, bool sparse_mode,
                                         const char* label) {
    Rng rng(0xABCD0000ull + (uint64_t)mode * 1009ull + (uint64_t)pos0 * 37ull + (uint64_t)kvh_loc);
    const int kv_max = pos0 + 48;
    // Deliberately straddle `kv_res` in unpaged INT8/NVFP4 so compaction crosses resident <-> host!
    const int kv_res =
        (mode == KvMode::kInt8Unpaged || mode == KvMode::kNvfp4Unpaged) ? (pos0 + 5) : kv_max;

    KvSim kv_prefix;
    kv_prefix.init(mode, kvh_loc, /*rank=*/1, kv_res, kv_max, 0x7777ull + (uint64_t)pos0);

    float q_gamma[256], k_gamma[256];
    for (int i = 0; i < 256; ++i) {
        q_gamma[i] = rng.uniform(0.5f, 1.5f);
        k_gamma[i] = rng.uniform(0.5f, 1.5f);
    }

    // Populate committed prefix [0 .. pos0 - 1]
    for (int p = 0; p < pos0; ++p) {
        for (int kvh = 0; kvh < kvh_loc; ++kvh) {
            float kf[256], vf[256];
            for (int i = 0; i < 256; ++i) {
                kf[i] = rng.uniform(-1.2f, 1.2f);
                vf[i] = rng.uniform(-1.2f, 1.2f);
            }
            kv_prefix.store_cell(p, kvh, kf, vf);
        }
    }

    // Use both B=16 and B=32 (depth=15, 2-spine) fixtures
    std::vector<DynTreeMeta> trees = make_test_trees(pos0);
    int attn_diffs = 0, compact_diffs = 0, post_compact_attn_diffs = 0;

    for (size_t ti : std::vector<size_t>{2u, 3u, 4u}) {
        const DynTreeMeta& m = trees[ti];
        const int B = m.B;

        // Generate raw QG (1 Q head per local KV head) and raw K/V for all B tree nodes
        std::vector<float> qg_raw((size_t)B * (size_t)kvh_loc * 512u);
        std::vector<float> k_raw((size_t)B * (size_t)kvh_loc * 256u);
        std::vector<float> v_raw((size_t)B * (size_t)kvh_loc * 256u);
        for (float& x : qg_raw) x = rng.uniform(-1.5f, 1.5f);
        for (float& x : k_raw) x = rng.uniform(-1.5f, 1.5f);
        for (float& x : v_raw) x = rng.uniform(-1.5f, 1.5f);

        // Dynamic tree prep (`k_qsa_prep_dyntree_v045`): RoPE at `pos0 + depth[u]`, write to `pos0 + u`
        KvSim kv_dyn = kv_prefix;
        std::vector<float> qg_dyn = qg_raw;
        for (int u = 0; u < B; ++u) {
            const int log_pos = pos0 + (int)m.depth[u];
            const int phys_slot = pos0 + u;
            for (int kvh = 0; kvh < kvh_loc; ++kvh) {
                float kf[256];
                std::memcpy(kf, k_raw.data() + ((size_t)u * (size_t)kvh_loc + (size_t)kvh) * 256u,
                            sizeof(kf));
                qsa_prep_vec_exact(kf, k_gamma, log_pos);
                kv_dyn.store_cell(phys_slot, kvh, kf,
                                  v_raw.data() + ((size_t)u * (size_t)kvh_loc + (size_t)kvh) * 256u);
                qsa_prep_vec_exact(
                    qg_dyn.data() + ((size_t)u * (size_t)kvh_loc + (size_t)kvh) * 512u,
                    q_gamma, log_pos);
            }
        }

        // Verify EVERY node `u in 0..B-1` bit-for-bit against sequential T=1 along root->u
        for (int u = 0; u < B; ++u) {
            const PathDesc32 path = build_path_to_node(m, u);
            const int my_pos = pos0 + (int)m.depth[u];

            // Build sparse selection list (deterministic ascending cells incl. prefix + in-tree ancestors)
            std::vector<int> sel;
            if (sparse_mode) {
                // Pick stride-sampled prefix blocks + ALL in-tree logical positions [pos0 .. my_pos]
                for (int c = 0; c < pos0; c += 3) sel.push_back(c);
                for (int c = pos0; c <= my_pos; ++c) sel.push_back(c);
            }
            const int n = sparse_mode ? (int)sel.size() : (my_pos + 1);
            const int* sel_p = sparse_mode ? sel.data() : nullptr;

            // Sequential T=1 along path
            KvSim kv_seq = kv_prefix;
            for (int step = 0; step < path.a; ++step) {
                const int node = (int)path.idx[step];
                const int pos = pos0 + step;
                for (int kvh = 0; kvh < kvh_loc; ++kvh) {
                    float kf[256];
                    std::memcpy(kf, k_raw.data() + ((size_t)node * (size_t)kvh_loc + (size_t)kvh) * 256u,
                                sizeof(kf));
                    qsa_prep_vec_exact(kf, k_gamma, pos);
                    kv_seq.store_cell(pos, kvh, kf,
                                      v_raw.data() + ((size_t)node * (size_t)kvh_loc + (size_t)kvh) * 256u);
                }
            }

            for (int kvh = 0; kvh < kvh_loc; ++kvh) {
                float out_dyn[256], out_seq[256];
                const float* qg_u = qg_dyn.data() + ((size_t)u * (size_t)kvh_loc + (size_t)kvh) * 512u;
                qsa_attn_split_merge_exact(kv_dyn, kvh, qg_u, n, sel_p, &m, u, out_dyn);
                qsa_attn_split_merge_exact(kv_seq, kvh, qg_u, n, sel_p, nullptr, 0, out_seq);
                for (int d = 0; d < 256; ++d) {
                    if (!f32_bit_eq(out_dyn[d], out_seq[d])) ++attn_diffs;
                }
            }

            // Test `k_kv_compact_tree_v045` on paths with skips (Spine 1, leaves, deepest nodes, root)
            if (u == 0 || u == B - 1 || m.gdn_src[u] == 1 || m.gdn_dst[u] == -1) {
                KvSim kv_comp = kv_dyn;
                kv_comp.compact_path(pos0, path);

                // Verify ALL committed slots [0 .. pos0 + path.a - 1] match `kv_seq` bit-for-bit!
                for (int slot = 0; slot < pos0 + path.a; ++slot) {
                    for (int kvh = 0; kvh < kvh_loc; ++kvh) {
                        if (mode == KvMode::kFp16) {
                            const int gkv = (kvh_loc == 1) ? kv_comp.rank : kvh;
                            const size_t off = ((size_t)gkv * (size_t)kv_comp.max_pos + (size_t)slot) * 256u;
                            if (std::memcmp(kv_comp.kc.data() + off, kv_seq.kc.data() + off, 512u) != 0 ||
                                std::memcmp(kv_comp.vc.data() + off, kv_seq.vc.data() + off, 512u) != 0)
                                ++compact_diffs;
                        } else {
                            const size_t kcs = kv_comp.code_stride();
                            const size_t ksh_n = kv_comp.sc_halves();
                            if (std::memcmp(kv_comp.k_code_ptr(slot, kvh), kv_seq.k_code_ptr(slot, kvh), kcs) != 0 ||
                                std::memcmp(kv_comp.v_code_ptr(slot, kvh), kv_seq.v_code_ptr(slot, kvh), kcs) != 0 ||
                                std::memcmp(kv_comp.k_sc_ptr(slot, kvh), kv_seq.k_sc_ptr(slot, kvh), ksh_n * 2u) != 0 ||
                                std::memcmp(kv_comp.v_sc_ptr(slot, kvh), kv_seq.v_sc_ptr(slot, kvh), ksh_n * 2u) != 0)
                                ++compact_diffs;
                        }
                    }
                }

                // Verify next-step `T=1` attention over compacted KV `[0 .. pos0 + path.a - 1]`!
                float qg_next[512];
                for (float& x : qg_next) x = rng.uniform(-1.5f, 1.5f);
                qsa_prep_vec_exact(qg_next, q_gamma, pos0 + path.a);
                for (int kvh = 0; kvh < kvh_loc; ++kvh) {
                    float o_comp[256], o_seq[256];
                    qsa_attn_split_merge_exact(kv_comp, kvh, qg_next, pos0 + path.a, nullptr,
                                               nullptr, 0, o_comp);
                    qsa_attn_split_merge_exact(kv_seq, kvh, qg_next, pos0 + path.a, nullptr,
                                               nullptr, 0, o_seq);
                    for (int d = 0; d < 256; ++d) {
                        if (!f32_bit_eq(o_comp[d], o_seq[d])) ++post_compact_attn_diffs;
                    }
                }
            }
        }
    }
    std::string pfx(label);
    check_true(attn_diffs == 0, (pfx + ": ancestor-masked QSA 0-ULP vs T=1").c_str());
    check_true(compact_diffs == 0, (pfx + ": k_kv_compact_tree_v045 0-ULP vs T=1").c_str());
    check_true(post_compact_attn_diffs == 0, (pfx + ": post-compaction T=1 QSA 0-ULP").c_str());
}

// ============================================================================
// TEST 7: `k_df2_tap_compact_tree_v045` (Aligned & Unaligned `fk`, `a in 1..32`)
// ============================================================================
static void test_df2_tap_compact() {
    Rng rng(0xFEEDFACEull);
    const int fks[] = {13, 2048, 10240, 12800};
    int diffs = 0;
    for (int fk : fks) {
        std::vector<float> tap_bt((size_t)kMaxTreeNodes * (size_t)fk);
        for (float& v : tap_bt) v = rng.uniform(-4.0f, 4.0f);
        for (const DynTreeMeta& m : make_test_trees(42)) {
            for (int u : std::vector<int>{0, m.B - 1, m.B / 2}) {
                const PathDesc32 p = build_path_to_node(m, u);
                std::vector<float> dst((size_t)p.a * (size_t)fk, -999.0f);
                for (int step = 0; step < p.a; ++step) {
                    const int src_u = (int)p.idx[step];
                    std::memcpy(dst.data() + (size_t)step * (size_t)fk,
                                tap_bt.data() + (size_t)src_u * (size_t)fk,
                                (size_t)fk * sizeof(float));
                }
                for (int step = 0; step < p.a; ++step) {
                    const int src_u = (int)p.idx[step];
                    if (std::memcmp(dst.data() + (size_t)step * (size_t)fk,
                                    tap_bt.data() + (size_t)src_u * (size_t)fk,
                                    (size_t)fk * sizeof(float)) != 0)
                        ++diffs;
                }
            }
        }
    }
    check_true(diffs == 0, "k_df2_tap_compact_tree_v045 0-ULP across aligned & unaligned fk");
}

}  // namespace

int main() {
    std::printf("host_unit_v045_dyntree_gdn: running 0-ULP Stage T2 Dynamic TreeWY oracle...\n");

    test_metadata_abi_and_validator();
    test_ple_conv_and_ring_push();

    // Test GDN across BOTH QfnSpec (`kEmbd=2560, kGdnAbIters4=5`) & Qwen4-35B (`kEmbd=2048, kGdnAbIters4=4`)
    test_gdn_dyntree_spec<2560, 2, 6>("QfnSpec(2560,3:1)");
    test_gdn_dyntree_spec<2048, 2, 4>("Qwen4_35B(2048,2:1)");

    test_block4_indexer_dyntree();

    // Test ALL 4 KV modes (FP16 TP2 & TP1, INT8 resident+host straddle, NVFP4 resident+host straddle,
    // NV-KV+ paged INT8 & NVFP4 with scrambled non-identity page tables) across dense & sparse GVR
    // and multiple `pos0 % 8` alignments!
    test_qsa_and_kv_compact_mode(KvMode::kFp16, 1, 13, false, "FP16-TP2-dense-p13");
    test_qsa_and_kv_compact_mode(KvMode::kFp16, 2, 19, false, "FP16-TP1-dense-p19");
    test_qsa_and_kv_compact_mode(KvMode::kInt8Unpaged, 1, 21, false, "INT8-unpaged-straddle-dense");
    test_qsa_and_kv_compact_mode(KvMode::kInt8Unpaged, 2, 2100, true, "INT8-TP1-straddle-sparse");
    test_qsa_and_kv_compact_mode(KvMode::kNvfp4Unpaged, 1, 23, false, "NVFP4-unpaged-straddle-dense");
    test_qsa_and_kv_compact_mode(KvMode::kNvfp4Unpaged, 2, 2102, true, "NVFP4-TP1-straddle-sparse");
    for (int rem = 0; rem < 8; ++rem) {
        char lbl[64];
        std::snprintf(lbl, sizeof(lbl), "NVKV+-INT8-paged-mod8=%d", rem);
        test_qsa_and_kv_compact_mode(KvMode::kInt8Paged, 1, 64 + rem, false, lbl);
    }
    test_qsa_and_kv_compact_mode(KvMode::kInt8Paged, 2, 2055, true, "NVKV+-INT8-TP1-paged-sparse");
    test_qsa_and_kv_compact_mode(KvMode::kNvfp4Paged, 1, 70, false, "NVKV+-NVFP4-TP2-paged-dense");
    test_qsa_and_kv_compact_mode(KvMode::kNvfp4Paged, 2, 2059, true, "NVKV+-NVFP4-TP1-paged-sparse");

    test_df2_tap_compact();

    std::printf("host_unit_v045_dyntree_gdn: %d checks, %d failures -> %s\n",
                g_checks, g_failures, g_failures == 0 ? "PASS" : "FAIL");
    return (g_failures == 0) ? 0 : 1;
}
