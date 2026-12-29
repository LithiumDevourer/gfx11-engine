// tests/host_unit_nvw2_tier_cache.cpp — Offline host unit test for v0.3.0 NV-W2
// ([N2] Tideway + [N3] SSD-LLaMA):
//   1. T4VramCache Retained vs Ephemeral Scratch scan resistance (access_count == 1 never evicts
//      multi-hit residents; 0 B NVMe I/O on Retained hits; slot-table bijective invariant).
//   2. T4VramCache frequency-recency admission, intra-layer pinning, periodic aging decay, and
//      DMA-error slot rollback.
//   3. T35HotRing plain-anonymous-RAM (0 B GPU-pinned) promotion threshold, 4 KiB alignment,
//      abort rollback, and Tideway replica-aware eviction on VRAM admission.
//   4. 0-ULP dot_row_t4_exact (AVX2 8-subblock + non-multiple-of-8 tail) vs scalar reference
//      across all 13 GGML quant formats + t4_silu_ieee accuracy/determinism.
//
// Compile & run (strictly offline, pure host C++20):
//   g++ -O3 -std=c++20 -march=x86-64-v3 -Wall -Wextra -Werror -Isrc tests/host_unit_nvw2_tier_cache.cpp -o /tmp/host_unit_nvw2 && /tmp/host_unit_nvw2

#define GX_T4_HOST_UNIT 1

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#include "kernels/moe_t4_p2p.hip"

namespace {

static int g_fails = 0;

#define CHECK(cond, fmt, ...)                                                               \
    do {                                                                                    \
        if (!(cond)) {                                                                      \
            std::fprintf(stderr, "FAIL [%s:%d]: " fmt "\n", __FILE__, __LINE__, ##__VA_ARGS__); \
            ++g_fails;                                                                      \
        }                                                                                   \
    } while (0)

static uint32_t f2u(float v) {
    uint32_t u = 0u;
    std::memcpy(&u, &v, 4);
    return u;
}

static void check_vram_bijection(const gx::nvmemoe::T4VramCache& c, uint32_t n_experts) {
    std::vector<int> seen(n_experts, 0);
    for (uint32_t p = 0u; p < c.retained_slots(); ++p) {
        const auto* m = c.retained_meta(p);
        CHECK(m != nullptr, "retained_meta(%u) null", p);
        if (!m || m->nvme_slot < 0) continue;
        CHECK((uint32_t)m->nvme_slot < n_experts, "oob nvme_slot %d", m->nvme_slot);
        CHECK(c.is_resident(m->nvme_slot), "retained slot %u ns=%d not marked resident", p, m->nvme_slot);
        seen[(size_t)m->nvme_slot]++;
        CHECK(seen[(size_t)m->nvme_slot] == 1, "duplicate nvme_slot %d in retained table", m->nvme_slot);
    }
    uint32_t tot_res = 0u;
    for (uint32_t ns = 0u; ns < n_experts; ++ns) {
        if (c.is_resident((int32_t)ns)) {
            CHECK(seen[ns] == 1, "is_resident(%u) true without retained entry", ns);
            ++tot_res;
        }
    }
    CHECK(tot_res <= c.retained_slots(), "resident count %u > ret_slots %u", tot_res, c.retained_slots());
}

static void test_vram_cache_scan_resistance() {
    gx::nvmemoe::T4VramCache cache;
    const uint32_t kNExp = 512u;
    const uint64_t kStride = 2ull << 20;
    cache.init(kNExp, 48u, kStride);
    CHECK(cache.enabled(), "cache enabled");
    CHECK(cache.total_slots() == 48u, "total=48");
    CHECK(cache.retained_slots() == 40u, "ret=40 (got %u)", cache.retained_slots());
    CHECK(cache.ephemeral_slots() == 8u, "eph=8 (got %u)", cache.ephemeral_slots());

    // Warm 40 hot experts (ns = 0..39) to cnt = 3 so they fill all 40 Retained slots.
    for (int pass = 0; pass < 3; ++pass) {
        for (int base = 0; base < 40; base += 8) {
            int32_t req[8];
            for (int k = 0; k < 8; ++k) req[k] = base + k;
            auto bp = cache.plan_batch((uint32_t)(base / 8), req, 8);
            if (pass == 0) {
                // First access (cnt == 1) uses Ephemeral Scratch.
                CHECK(bp.n_ephemeral == 8, "pass 0 should use ephemeral scratch (got %d)", bp.n_ephemeral);
                CHECK(bp.n_admitted == 0, "pass 0 should admit 0 (got %d)", bp.n_admitted);
                for (int k = 0; k < 8; ++k) {
                    CHECK(bp.need_dma[k], "pass 0 miss must DMA");
                    CHECK(bp.phys_slot[k] >= cache.retained_slots(), "pass 0 must map to ephemeral");
                }
            } else if (pass == 1) {
                // Second access (cnt == 2) admits to empty Retained slots!
                CHECK(bp.n_admitted == 8, "pass 1 should admit 8 (got %d)", bp.n_admitted);
                CHECK(bp.n_evicted == 0, "pass 1 should evict 0");
                for (int k = 0; k < 8; ++k) {
                    CHECK(bp.need_dma[k], "pass 1 admission must DMA");
                    CHECK(bp.phys_slot[k] < cache.retained_slots(), "pass 1 must map to retained");
                }
            } else {
                // Third access: 100% Retained hit -> 0 B NVMe I/O!
                CHECK(bp.n_hits == 8 && bp.n_misses == 0, "pass 2 expected 8/8 hits (got %d/%d)",
                      bp.n_hits, bp.n_misses);
                for (int k = 0; k < 8; ++k) CHECK(!bp.need_dma[k], "pass 2 hit must skip DMA");
            }
        }
    }
    check_vram_bijection(cache, kNExp);

    // Record exact physical slot bindings of the 40 hot residents.
    uint32_t hot_phys[40];
    for (int base = 0; base < 40; base += 8) {
        int32_t req[8];
        for (int k = 0; k < 8; ++k) req[k] = base + k;
        auto bp = cache.plan_batch(0u, req, 8);
        CHECK(bp.n_hits == 8, "pre-scan hit check failed");
        for (int k = 0; k < 8; ++k) hot_phys[base + k] = bp.phys_slot[k];
    }

    // Stream 200 distinct one-off cold misses (ns = 100..299, cnt == 1) in batches of 8.
    // Must ALL execute out of Ephemeral Scratch with ZERO evictions of the 40 hot residents!
    for (int base = 100; base < 300; base += 8) {
        const int nb = std::min(8, 300 - base);
        int32_t req[8];
        for (int k = 0; k < nb; ++k) req[k] = base + k;
        auto bp = cache.plan_batch(10u, req, nb);
        CHECK(bp.n_hits == 0, "cold scan expected 0 hits");
        CHECK(bp.n_ephemeral == nb, "cold scan expected %d ephemeral (got %d)", nb, bp.n_ephemeral);
        CHECK(bp.n_evicted == 0, "cold scan must evict 0 hot residents (got %d)", bp.n_evicted);
        for (int k = 0; k < nb; ++k) {
            CHECK(bp.phys_slot[k] >= cache.retained_slots(), "cold miss went into retained!");
        }
    }
    check_vram_bijection(cache, kNExp);

    // Verify ALL 40 hot residents are STILL resident at their exact same physical VRAM slots!
    for (int base = 0; base < 40; base += 8) {
        int32_t req[8];
        for (int k = 0; k < 8; ++k) req[k] = base + k;
        auto bp = cache.plan_batch(0u, req, 8);
        CHECK(bp.n_hits == 8 && bp.n_misses == 0, "post-scan hot residents lost! hits=%d", bp.n_hits);
        for (int k = 0; k < 8; ++k) {
            CHECK(bp.phys_slot[k] == hot_phys[base + k], "slot binding drifted for ns=%d", base + k);
        }
    }
    std::printf("  [PASS] test_vram_cache_scan_resistance (40 ret + 8 eph, 200 cold misses -> 0 evictions)\n");
}

static void test_vram_cache_admission_pinning_decay_rollback() {
    gx::nvmemoe::T4VramCache cache;
    const uint32_t kNExp = 256u;
    cache.init(kNExp, 12u, 2ull << 20);  // 8 retained + 4 ephemeral
    CHECK(cache.retained_slots() == 8u && cache.ephemeral_slots() == 4u, "8 ret + 4 eph");

    // Fill 8 retained slots (ns = 0..7) with cnt = 3 (ns=0 gets cnt=2 so it's the coldest victim).
    for (int pass = 0; pass < 3; ++pass) {
        int32_t req[8];
        int n = 0;
        for (int i = 0; i < 8; ++i) {
            if (pass == 2 && i == 0) continue;  // leave ns=0 at cnt=2
            req[n++] = i;
        }
        (void)cache.plan_batch(1u, req, n);
    }
    CHECK(cache.is_resident(0) && cache.is_resident(7), "all 0..7 resident");

    // Test intra-layer pinning: request ns=0 (retained hit, coldest!) together with a hot miss ns=50.
    // Warm ns=50 via history to cnt=4 first so it beats everyone!
    for (int i = 0; i < 4; ++i) (void)cache.record_access_only(50);
    int32_t pin_req[2] = {0, 50};
    int32_t adm[gx::nvmemoe::kMaxT4Slots];
    int n_adm = 0;
    auto bp = cache.plan_batch(2u, pin_req, 2, adm, &n_adm);
    CHECK(bp.n_hits == 1 && !bp.need_dma[0], "ns=0 must hit");
    CHECK(bp.need_dma[1] && n_adm == 1 && adm[0] == 50, "ns=50 must be admitted");
    CHECK(cache.is_resident(0), "pinned ns=0 MUST NOT be evicted in same layer!");
    CHECK(cache.is_resident(50), "ns=50 must now be resident");
    CHECK(bp.phys_slot[0] != bp.phys_slot[1], "same-layer hit & miss collided on phys_slot!");
    check_vram_bijection(cache, kNExp);

    // Test DMA rollback via invalidate_slot on newly admitted ns=50.
    const uint32_t p50 = bp.phys_slot[1];
    cache.invalidate_slot(p50);
    CHECK(!cache.is_resident(50), "invalidate_slot must evict ns=50");
    check_vram_bijection(cache, kNExp);

    // Test periodic aging decay past kAgeDecayInterval (4096 steps).
    int32_t r0[1] = {0};
    for (uint64_t s = 0; s < gx::nvmemoe::T4VramCache::kAgeDecayInterval + 5ull; ++s) {
        (void)cache.plan_batch(0u, r0, 1);
    }
    const auto* m0 = cache.retained_meta(bp.phys_slot[0]);
    CHECK(m0 != nullptr && m0->nvme_slot == 0, "ns=0 still resident");
    CHECK(m0->access_count < gx::nvmemoe::T4VramCache::kAgeDecayInterval,
          "aging decay did not halve access_count (got %u)", m0->access_count);
    check_vram_bijection(cache, kNExp);
    std::printf("  [PASS] test_vram_cache_admission_pinning_decay_rollback\n");
}

static void test_t35_hot_ring_non_redundant() {
    gx::nvmemoe::T35HotRing ring;
    const uint32_t kNExp = 128u;
    const uint64_t kStride = 128ull * 1024ull;  // 128 KiB aligned slots
    const uint64_t kBudget = 16ull * kStride;   // 16 slots = 2 MiB plain anon RAM
    CHECK(ring.init(kNExp, kBudget, kStride, /*promote_thresh=*/2u), "T35 init failed");
    CHECK(ring.enabled() && ring.capacity() == 16u, "capacity expected 16 (got %u)", ring.capacity());
    CHECK(ring.mapped_bytes() == kBudget, "mapped_bytes mismatch");

    // Scan resistance: cand_cnt == 1 must be declined.
    uint8_t* dst = nullptr;
    CHECK(ring.reserve_promote(5, 0u, /*cand_cnt=*/1u, 1ull, 0u, 4096u, 8192u, dst) < 0,
          "cand_cnt==1 must not promote to T35");
    CHECK(dst == nullptr, "declined reserve must leave dst==nullptr");

    // Promote 16 experts (ns = 10..25) with cnt = 2..17.
    for (int i = 0; i < 16; ++i) {
        const int32_t ns = 10 + i;
        uint8_t* p = nullptr;
        const int32_t sl = ring.reserve_promote(ns, (uint32_t)i, (uint32_t)(2 + i), (uint64_t)(10 + i),
                                                0u, 4096u, 8192u, p);
        CHECK(sl >= 0 && p != nullptr, "reserve_promote failed for ns=%d", ns);
        CHECK((((uintptr_t)p) & (gx::nvme::kAlignBytes - 1u)) == 0u, "T35 slot not 4 KiB O_DIRECT aligned!");
        std::memset(p, (uint8_t)(0x40 + i), 12288u);
        const uint8_t *og = nullptr, *ou = nullptr, *od = nullptr;
        ring.commit_promote(sl, og, ou, od);
        CHECK(og == p && ou == p + 4096u && od == p + 8192u, "commit_promote offsets mismatch");
        CHECK(og[0] == (uint8_t)(0x40 + i), "payload byte mismatch");
    }
    CHECK(ring.resident_count() == 16u && ring.promotions() == 16u, "expected 16 residents");

    // Verify hit lookup and byte integrity.
    for (int i = 0; i < 16; ++i) {
        const uint8_t *og = nullptr, *ou = nullptr, *od = nullptr;
        CHECK(ring.lookup(10 + i, 100ull + (uint64_t)i, og, ou, od), "lookup miss for ns=%d", 10 + i);
        CHECK(og[0] == (uint8_t)(0x40 + i) && ou[0] == (uint8_t)(0x40 + i) && od[0] == (uint8_t)(0x40 + i),
              "corrupted payload on lookup for ns=%d", 10 + i);
    }
    CHECK(ring.hits() == 16u, "hits expected 16 (got %llu)", (unsigned long long)ring.hits());

    // Simulate abort_promote on simulated O_DIRECT read failure (ns=80 with cnt=100 evicts coldest).
    uint8_t* p_fail = nullptr;
    const int32_t sl_fail = ring.reserve_promote(80, 0u, 100u, 200ull, 0u, 4096u, 8192u, p_fail);
    CHECK(sl_fail >= 0 && p_fail != nullptr, "hot candidate should reserve slot");
    ring.abort_promote(sl_fail);
    CHECK(!ring.contains(80), "aborted slot must not be visible");

    // Tideway [N2] non-redundant replica reclaim when VRAM cache admits ns=15.
    CHECK(ring.contains(15), "ns=15 should be in T35 before VRAM admission");
    ring.evict_if_present(15);
    CHECK(!ring.contains(15), "ns=15 must be evicted from T35 on VRAM admission");
    CHECK(ring.reclaimed_replicas() == 1u, "reclaimed_replicas expected 1");

    ring.shutdown();
    CHECK(!ring.enabled() && ring.capacity() == 0u, "shutdown did not clean up");
    std::printf("  [PASS] test_t35_hot_ring_non_redundant (16 plain-anon 4K slots, 0 B pinned, replica reclaim OK)\n");
}

static size_t row_bytes_for(uint32_t type, int K) {
    switch (type) {
        case gx::kT_IQ4_NL:  return (size_t)(K / 32) * 18u;
        case gx::kT_IQ2_S:   return (size_t)(K / 256) * 82u;
        case gx::kT_IQ3_S:   return (size_t)(K / 256) * 110u;
        case gx::kT_IQ3_XXS: return (size_t)(K / 256) * 98u;
        case gx::kT_IQ4_XS:  return (size_t)(K / 256) * 136u;
        case gx::kT_Q5_0:    return (size_t)(K / 32) * 22u;
        case gx::kT_Q5_1:    return (size_t)(K / 32) * 24u;
        case gx::kT_Q2_0:    return (size_t)(K / 64) * 18u;
        case gx::kT_Q4_0:    return (size_t)(K / 32) * 18u;
        case gx::kT_Q8_0:    return (size_t)(K / 32) * 34u;
        case gx::kT_Q4_K:    return (size_t)(K / 256) * 144u;
        case gx::kT_Q5_K:    return (size_t)(K / 256) * 176u;
        case gx::kT_Q6_K:    return (size_t)(K / 256) * 210u;
        default: return 0u;
    }
}

static uint16_t f32_to_f16_simple(float v) {
    // Simple exact encoder for normal floats in [0.001, 2.0] for deterministic test blocks.
    uint32_t u = f2u(v);
    uint32_t sign = (u >> 16) & 0x8000u;
    int exp = (int)((u >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = (u >> 13) & 0x03FFu;
    if (exp <= 0) return (uint16_t)sign;
    if (exp >= 31) return (uint16_t)(sign | 0x7BFFu);
    return (uint16_t)(sign | ((uint32_t)exp << 10) | mant);
}

static void sanitize_f16_headers(std::vector<uint8_t>& buf, uint32_t type, int K, std::mt19937& rng) {
    std::uniform_real_distribution<float> fd(-0.25f, 0.25f);
    auto set16 = [&](size_t off) {
        float v = fd(rng);
        if (std::fabs(v) < 0.01f) v = 0.05f;
        uint16_t h = f32_to_f16_simple(v);
        std::memcpy(buf.data() + off, &h, 2);
    };
    const int n32 = K / 32;
    const int n256 = K / 256;
    switch (type) {
        case gx::kT_IQ4_NL:
        case gx::kT_Q4_0:
            for (int b = 0; b < n32; ++b) set16((size_t)b * 18u);
            break;
        case gx::kT_Q5_0:
            for (int b = 0; b < n32; ++b) set16((size_t)b * 22u);
            break;
        case gx::kT_Q5_1:
            for (int b = 0; b < n32; ++b) { set16((size_t)b * 24u); set16((size_t)b * 24u + 2u); }
            break;
        case gx::kT_Q2_0:
            for (int b = 0; b < K / 64; ++b) set16((size_t)b * 18u);
            break;
        case gx::kT_Q8_0:
            for (int b = 0; b < n32; ++b) set16((size_t)b * 34u);
            break;
        case gx::kT_IQ2_S:
            for (int b = 0; b < n256; ++b) set16((size_t)b * 82u);
            break;
        case gx::kT_IQ3_S:
            for (int b = 0; b < n256; ++b) set16((size_t)b * 110u);
            break;
        case gx::kT_IQ3_XXS:
            for (int b = 0; b < n256; ++b) set16((size_t)b * 98u);
            break;
        case gx::kT_IQ4_XS:
            for (int b = 0; b < n256; ++b) set16((size_t)b * 136u);
            break;
        case gx::kT_Q4_K:
            for (int b = 0; b < n256; ++b) { set16((size_t)b * 144u); set16((size_t)b * 144u + 2u); }
            break;
        case gx::kT_Q5_K:
            for (int b = 0; b < n256; ++b) { set16((size_t)b * 176u); set16((size_t)b * 176u + 2u); }
            break;
        case gx::kT_Q6_K:
            for (int b = 0; b < n256; ++b) set16((size_t)b * 210u + 208u);
            break;
        default: break;
    }
}

static void test_exact_dot_and_silu() {
    std::mt19937 rng(0x5EED2026u);
    std::uniform_real_distribution<float> fx(-1.5f, 1.5f);
    const uint32_t kAllTypes[13] = {
        gx::kT_IQ4_NL, gx::kT_IQ2_S, gx::kT_IQ3_S, gx::kT_IQ3_XXS, gx::kT_IQ4_XS,
        gx::kT_Q5_0,   gx::kT_Q5_1,  gx::kT_Q2_0,  gx::kT_Q4_0,    gx::kT_Q8_0,
        gx::kT_Q4_K,   gx::kT_Q5_K,  gx::kT_Q6_K
    };
    const int kLens[2] = {2560, 640};  // K=2560 (nsb=80, mult of 8) & K=640 (nsb=20, tail=4)
    int checks = 0;
    for (int K : kLens) {
        std::vector<float> x0((size_t)K), x1((size_t)K), x2((size_t)K);
        for (int i = 0; i < K; ++i) { x0[i] = fx(rng); x1[i] = fx(rng); x2[i] = fx(rng); }
        const float* ax[3] = {x0.data(), x1.data(), x2.data()};
        for (uint32_t tp : kAllTypes) {
            if (K == 640 && (tp == gx::kT_IQ2_S || tp == gx::kT_IQ3_S || tp == gx::kT_IQ3_XXS ||
                             tp == gx::kT_IQ4_XS || tp == gx::kT_Q4_K || tp == gx::kT_Q5_K ||
                             tp == gx::kT_Q6_K)) {
                // 256-value super-blocks require K % 256 == 0 (in QFN K=640 down uses Q8_0/Q5_1/IQ4_NL/Q2_0).
                continue;
            }
            const size_t rb = row_bytes_for(tp, K);
            std::vector<uint8_t> row(rb);
            for (size_t i = 0; i < rb; ++i) row[i] = (uint8_t)(rng() & 0xFFu);
            sanitize_f16_headers(row, tp, K, rng);

            float out[3] = {};
            gx::nvmemoe::dot_row_t4_exact(row.data(), K, tp, ax, 3, out);

            const int nsb = K >> 5;
            for (int a = 0; a < 3; ++a) {
                float lane[32] = {};
                for (int sb = 0; sb < nsb; ++sb) {
                    lane[sb & 31] = lane[sb & 31] + gx::nvmemoe::dot32_t4_host_exact(row.data(), sb, tp, ax[a]);
                }
                const float ref = gx::nvmemoe::t4_warp_sum_exact(lane);
                CHECK(f2u(out[a]) == f2u(ref),
                      "0-ULP mismatch tp=%u K=%d a=%d: got=%08x (%.8g) ref=%08x (%.8g)",
                      tp, K, a, f2u(out[a]), out[a], f2u(ref), ref);
                ++checks;
            }
        }
    }

    // Verify t4_silu_ieee accuracy & clamping.
    double max_err = 0.0;
    for (int i = -1000; i <= 300; ++i) {
        const float x = (float)i * 0.1f;
        const float y = gx::nvmemoe::t4_silu_ieee(x);
        const double ref = (double)x / (1.0 + std::exp(-(double)x));
        const double err = std::fabs((double)y - ref);
        if (err > max_err) max_err = err;
        CHECK(std::isfinite(y), "t4_silu_ieee non-finite at x=%g", x);
    }
    CHECK(max_err < 2e-5, "t4_silu_ieee max_err=%g too large", max_err);
    CHECK(f2u(gx::nvmemoe::t4_silu_ieee(25.0f)) == f2u(25.0f), "silu clamp hi");
    CHECK(f2u(gx::nvmemoe::t4_silu_ieee(-90.0f)) == f2u(0.0f), "silu clamp lo");
    std::printf("  [PASS] test_exact_dot_and_silu (%d checks across 13 quant formats, 0 bit diffs, silu max_err=%.2e)\n",
                checks, max_err);
}

static void test_t35_same_layer_pin_no_clobber() {
    gx::nvmemoe::T35HotRing ring;
    constexpr uint64_t kStride = 4096ull;
    CHECK(ring.init(64u, 8ull * kStride, kStride, 2u), "t35 pin init");
    // Fill all 8 slots at step 1 with experts 0..7 (cnt=2).
    for (int i = 0; i < 8; ++i) {
        uint8_t* dst = nullptr;
        const int32_t s = ring.reserve_promote(i, 0u, 2u, 1ull, 0u, 1024u, 2048u, dst);
        CHECK(s >= 0 && dst != nullptr, "fill slot %d", i);
        std::memset(dst, (uint8_t)(0x40 + i), kStride);
        const uint8_t *og = nullptr, *ou = nullptr, *od = nullptr;
        ring.commit_promote(s, og, ou, od);
    }
    // Layer step 2: look up experts 0..5 (pinned at step 2), then promote hotter experts 10..15
    // at the SAME layer step 2. Only unpinned slots (6, 7) may be evicted; 0..5 MUST stay intact!
    const uint8_t* ptrs[6] = {};
    for (int i = 0; i < 6; ++i) {
        const uint8_t *og = nullptr, *ou = nullptr, *od = nullptr;
        CHECK(ring.lookup(i, 2ull, og, ou, od), "same-layer lookup %d", i);
        ptrs[i] = og;
    }
    int promoted = 0;
    for (int i = 10; i < 16; ++i) {
        uint8_t* dst = nullptr;
        const int32_t s = ring.reserve_promote(i, 0u, 99u, 2ull, 0u, 1024u, 2048u, dst);
        if (s >= 0 && dst != nullptr) {
            std::memset(dst, 0xEE, kStride);
            const uint8_t *og = nullptr, *ou = nullptr, *od = nullptr;
            ring.commit_promote(s, og, ou, od);
            ++promoted;
        }
    }
    CHECK(promoted == 2, "expected exactly 2 unpinned evictions, got %d", promoted);
    for (int i = 0; i < 6; ++i) {
        CHECK(ring.contains(i), "pinned expert %d was evicted on same layer!", i);
        CHECK(ptrs[i][0] == (uint8_t)(0x40 + i) && ptrs[i][2048] == (uint8_t)(0x40 + i),
              "pinned expert %d bytes clobbered on same layer!", i);
    }
    // evict_if_present at same cur_step=2 must also spare pinned expert 0.
    ring.evict_if_present(0, 2ull);
    CHECK(ring.contains(0), "evict_if_present evicted pinned expert 0!");
    ring.evict_if_present(0, 3ull);
    CHECK(!ring.contains(0), "evict_if_present failed to reclaim unpinned expert 0 at step 3!");
    std::printf("  [PASS] test_t35_same_layer_pin_no_clobber (6 pinned spared, 2 unpinned evicted, 0 clobbers)\n");
}

}  // namespace

int main() {
    std::printf("=== host_unit_nvw2_tier_cache ===\n");
    test_vram_cache_scan_resistance();
    test_vram_cache_admission_pinning_decay_rollback();
    test_t35_hot_ring_non_redundant();
    test_t35_same_layer_pin_no_clobber();
    test_exact_dot_and_silu();
    if (g_fails != 0) {
        std::fprintf(stderr, "FAILED: %d failure(s)\n", g_fails);
        return 1;
    }
    std::printf("ALL PASS (0 failures)\n");
    return 0;
}
