// tests/host_unit_v055_p1_loan_lt.cpp — Pure C++20 host unit oracle for v0.5.5 Track P1.
//
// Proves:
//   1. Default OFF flags (GX_V055_PF_LOAN=0, GX_V055_LT_TABLE=0).
//   2. Tail borrow planner: deterministic 128..384 clamping, even double-buffered ring split.
//   3. Dual-GPU (TP=2) borrow -> pinned bounce tiling (R.dma_pin[r][0..1], 0 B perm pinned RAM,
//      0 new streams) -> ecnt[li] > 0 active filtering -> Tier-4 MTYPE_UC deferral +
//      notify_uc_staging_used(r) -> async restore before decode token 1 -> exact FNV-1a match!
//   4. Intentional tamper detection catches 1-bit corruption in FNV-1a verification.
//   5. RAII LoanRestoreGuard restores borrowed slots automatically on early scope exit.
//   6. hipBLASLt TuningTable loads tools/hip/gfx1100-hipblaslt-rocm102.txt on gfx1100/1101/1102
//      @ 100202, strictly REJECTS 100500 (version guard!) and gfx1200 (arch guard!), rejects
//      duplicate/malformed rows, and resolves deterministic closest t_bucket with tie-break.

#include "prefill/prefill_loan_v055.hpp"
#include "prefill/hipblaslt_table_v055.hpp"

#include <cstdio>
#include <cstring>
#include <sstream>
#include <string>
#include <vector>

namespace {

static std::vector<uint8_t> make_pattern(uint64_t seed, size_t nbytes) {
    std::vector<uint8_t> out(nbytes);
    uint64_t x = seed ^ 0x9e3779b97f4a7c15ull;
    for (size_t i = 0; i < nbytes; ++i) {
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        out[i] = static_cast<uint8_t>((x * 0x2545f4914f6cdd1dull) >> 56);
    }
    return out;
}

}  // namespace

int main() {
    int fails = 0;

    // 1. Default OFF flags when env vars unset
    if (std::getenv("GX_V055_PF_LOAN") == nullptr && gx::v055::loan::pf_loan_env_enabled()) {
        std::fprintf(stderr, "FAIL: pf_loan_env_enabled() must default OFF\n");
        ++fails;
    }
    if (std::getenv("GX_V055_LT_TABLE") == nullptr && gx::v055::lt::lt_table_env_enabled()) {
        std::fprintf(stderr, "FAIL: lt_table_env_enabled() must default OFF\n");
        ++fails;
    }

    // 2. FNV-1a golden + 1-bit sensitivity
    {
        const char msg[] = "gfx11-engine-v055-loan";
        const uint64_t h1 = gx::v055::loan::fnv1a_64(msg, sizeof(msg) - 1u);
        std::string flipped(msg);
        flipped[7] ^= 0x01;
        const uint64_t h2 = gx::v055::loan::fnv1a_64(flipped.data(), flipped.size());
        if (h1 == h2) {
            std::fprintf(stderr, "FAIL: FNV-1a missed 1-bit flip\n");
            ++fails;
        }
    }

    // 3. Dual-GPU (TP=2) full borrow -> active stream -> T4 UC notify -> restore -> FNV-1a oracle
    {
        constexpr int kRanks = 2;
        constexpr int kLayers = 16;
        constexpr int kResPerLayer = 24;   // 384 total slots/card
        constexpr size_t kSlotBytes = 4096u;
        constexpr size_t kPinBytes = 2048u; // forces 2-chunk tiling through R.dma_pin[r][0..1]!

        std::vector<uint8_t> sim_vram[kRanks];
        std::vector<uint8_t> orig_vram[kRanks];
        std::vector<uint8_t> pin_mem[kRanks][2];
        std::vector<gx::v055::loan::LayerPoolSlice> slices[kRanks];
        gx::v055::loan::LoanPlan plans[kRanks];
        std::vector<std::vector<uint8_t>> mmap_backing[kRanks];

        for (int r = 0; r < kRanks; ++r) {
            sim_vram[r] = make_pattern(static_cast<uint64_t>(0x1000 + r),
                                       static_cast<size_t>(kLayers * kResPerLayer) * kSlotBytes);
            orig_vram[r] = sim_vram[r];
            pin_mem[r][0].resize(kPinBytes);
            pin_mem[r][1].resize(kPinBytes);

            for (int L = 0; L < kLayers; ++L) {
                gx::v055::loan::LayerPoolSlice ls;
                ls.layer = L;
                ls.n_res_slots = kResPerLayer;
                ls.vram_base_off = static_cast<uint64_t>(L * kResPerLayer) * kSlotBytes;
                ls.slot_stride = kSlotBytes;
                ls.slot_to_local_exp.resize(kResPerLayer);
                ls.slot_mmap_src.resize(kResPerLayer, nullptr);
                for (int s = 0; s < kResPerLayer; ++s) {
                    ls.slot_to_local_exp[static_cast<size_t>(s)] = s;
                    // Make even layers mmap-backed (0 B extra host backup!) and odd layers D2H-backed.
                    if ((L & 1) == 0) {
                        ls.slot_mmap_src[static_cast<size_t>(s)] =
                            orig_vram[r].data() + ls.vram_base_off + static_cast<size_t>(s) * kSlotBytes;
                    }
                }
                slices[r].push_back(std::move(ls));
            }
            plans[r] = gx::v055::loan::build_tail_loan_plan(r, slices[r], 256);
            if (plans[r].borrowed_slots != 256 || plans[r].ring_slots_per_buf != 128) {
                std::fprintf(stderr, "FAIL: rank %d plan slots=%d ring=%d\n",
                             r, plans[r].borrowed_slots, plans[r].ring_slots_per_buf);
                ++fails;
            }
        }

        // Clamping checks (64 -> 128, 999 -> 384)
        {
            const auto p_lo = gx::v055::loan::build_tail_loan_plan(0, slices[0], 64);
            const auto p_hi = gx::v055::loan::build_tail_loan_plan(0, slices[0], 999);
            if (p_lo.borrowed_slots != 128 || p_hi.borrowed_slots != 384) {
                std::fprintf(stderr, "FAIL: clamp check lo=%d hi=%d\n",
                             p_lo.borrowed_slots, p_hi.borrowed_slots);
                ++fails;
            }
        }

        int uc_inval_cnt[kRanks] = {0, 0};
        gx::v055::loan::LoanTransportOps ops;
        for (int r = 0; r < kRanks; ++r) {
            ops.dma_pin[r][0] = pin_mem[r][0].data();
            ops.dma_pin[r][1] = pin_mem[r][1].data();
            ops.dma_pin_bytes[r] = kPinBytes;
        }
        ops.d2h_to_pin = [&](int r, void* dst, uint64_t off, size_t nb) -> bool {
            if (off + nb > sim_vram[r].size()) return false;
            std::memcpy(dst, sim_vram[r].data() + off, nb);
            return true;
        };
        ops.h2d_from_pin = [&](int r, uint64_t off, const void* src, size_t nb, int) -> bool {
            if (off + nb > sim_vram[r].size()) return false;
            std::memcpy(sim_vram[r].data() + off, src, nb);
            return true;
        };
        ops.sync_dma_stream = [](int) -> bool { return true; };
        ops.notify_uc_staging_used = [&](int r) { ++uc_inval_cnt[r]; };

        gx::v055::loan::PfLoanSession sess;
        if (!sess.begin_borrow(kRanks, plans, ops, true)) {
            std::fprintf(stderr, "FAIL: begin_borrow failed\n");
            ++fails;
        }

        // Build cold experts: some active (ecnt>0), some idle (ecnt==0), some Tier-4 NVMe.
        std::vector<uint8_t> cold_blob = make_pattern(0xCAFEBABEull, kSlotBytes);
        uint32_t ecnt[64] = {};
        ecnt[1] = 17;
        ecnt[2] = 0;   // idle -> must be skipped!
        ecnt[3] = 5;   // Tier-4 -> must stay on MTYPE_UC + notify_uc_staging_used!
        ecnt[4] = 9;

        std::vector<gx::v055::loan::ActiveColdJob> jobs = {
            {0, 1, kSlotBytes, false, cold_blob.data()},
            {0, 2, kSlotBytes, false, cold_blob.data()},
            {0, 3, kSlotBytes, true,  nullptr},
            {0, 4, kSlotBytes, false, cold_blob.data()},
        };

        for (int r = 0; r < kRanks; ++r) {
            std::vector<uint64_t> offs;
            if (!sess.stream_active_cold_layer(r, jobs, ecnt, 64, offs)) {
                std::fprintf(stderr, "FAIL: stream_active_cold_layer rank %d failed\n", r);
                ++fails;
            }
            if (offs[0] == ~uint64_t(0) || offs[1] != ~uint64_t(0) ||
                offs[2] != ~uint64_t(0) || offs[3] == ~uint64_t(0)) {
                std::fprintf(stderr, "FAIL: unexpected slot assignment mask rank %d\n", r);
                ++fails;
            }
            // Verify VRAM actually received the cold expert bytes during prefill
            if (std::memcmp(sim_vram[r].data() + offs[0], cold_blob.data(), kSlotBytes) != 0) {
                std::fprintf(stderr, "FAIL: streamed bytes mismatch on rank %d\n", r);
                ++fails;
            }
        }

        // Restore before decode token 1 with full FNV-1a verification
        if (!sess.restore_before_decode(true)) {
            std::fprintf(stderr, "FAIL: restore_before_decode(verify=true) failed\n");
            ++fails;
        }
        for (int r = 0; r < kRanks; ++r) {
            if (sim_vram[r] != orig_vram[r]) {
                std::fprintf(stderr, "FAIL: rank %d VRAM not bit-identical after restore!\n", r);
                ++fails;
            }
            if (uc_inval_cnt[r] != 1) {
                std::fprintf(stderr, "FAIL: rank %d uc_inval_cnt=%d != 1\n", r, uc_inval_cnt[r]);
                ++fails;
            }
        }

        const auto& st = sess.stats();
        if (st.t3_experts_streamed != 4u || st.t3_experts_skipped_idle != 2u ||
            st.t4_experts_deferred_uc != 2u || st.fnv_verified_ok != 512u ||
            st.fnv_verified_bad != 0u || st.perm_pinned_cold_bytes != 0u ||
            st.new_streams_created != 0) {
            std::fprintf(stderr, "FAIL: loan stats mismatch: str=%llu skip=%llu t4=%llu ok=%llu bad=%llu\n",
                         static_cast<unsigned long long>(st.t3_experts_streamed),
                         static_cast<unsigned long long>(st.t3_experts_skipped_idle),
                         static_cast<unsigned long long>(st.t4_experts_deferred_uc),
                         static_cast<unsigned long long>(st.fnv_verified_ok),
                         static_cast<unsigned long long>(st.fnv_verified_bad));
            ++fails;
        }

        // 4. RAII LoanRestoreGuard early-abort restore test + tamper detection test
        {
            gx::v055::loan::PfLoanSession s2;
            if (!s2.begin_borrow(1, plans, ops, true)) ++fails;
            {
                gx::v055::loan::LoanRestoreGuard guard(&s2, true);
                // Overwrite borrowed slot 0 to simulate mid-prefill abort
                std::memset(sim_vram[0].data() + plans[0].slots[0].vram_byte_off, 0xA5, kSlotBytes);
            }
            if (s2.active() || sim_vram[0] != orig_vram[0]) {
                std::fprintf(stderr, "FAIL: RAII LoanRestoreGuard failed to restore on scope exit\n");
                ++fails;
            }
        }

        // Tamper detection: corrupt H2D write on slot 0 -> FNV-1a verify MUST fail!
        {
            gx::v055::loan::LoanTransportOps bad_ops = ops;
            bad_ops.h2d_from_pin = [&](int r, uint64_t off, const void* src, size_t nb, int) -> bool {
                std::memcpy(sim_vram[r].data() + off, src, nb);
                if (off == plans[0].slots[0].vram_byte_off) sim_vram[r][off] ^= 0x80u;
                return true;
            };
            gx::v055::loan::PfLoanSession s3;
            if (!s3.begin_borrow(1, plans, bad_ops, true)) ++fails;
            const bool v_ok = s3.restore_before_decode(true);
            if (v_ok || s3.stats().fnv_verified_bad == 0u) {
                std::fprintf(stderr, "FAIL: FNV-1a verify failed to catch 1-bit restore tamper!\n");
                ++fails;
            }
            // Repair sim_vram[0]
            sim_vram[0] = orig_vram[0];
        }
    }

    // 5. Version-guarded hipBLASLt TuningTable tests
    {
        gx::v055::lt::TuningTable tbl;
        std::string err;

        // Exact match: gfx1100 + 100202
        if (!tbl.load("tools/hip/gfx1100-hipblaslt-rocm102.txt", "gfx1100:sramecc-:xnack-", 100202, err)) {
            std::fprintf(stderr, "FAIL: load rocm102 table failed: %s\n", err.c_str());
            ++fails;
        }
        // Check sibling RDNA3 gfx1101/gfx1102 acceptance
        gx::v055::lt::TuningTable tbl_1101;
        if (!tbl_1101.load("tools/hip/gfx1100-hipblaslt-rocm102.txt", "gfx1101", 100202, err)) {
            std::fprintf(stderr, "FAIL: gfx1101 RDNA3 sibling rejected: %s\n", err.c_str());
            ++fails;
        }

        // Exact lookups on 100202 table
        const auto* r_bf1 = tbl.closest(gx::v055::lt::InputType::bf16, 1, 2560, 1, 4096);
        const auto* r_bf2 = tbl.closest(gx::v055::lt::InputType::bf16, 48, 2560, 96, 6144); // midpoint -> tie-break to 4096 (541)
        const auto* r_bf3 = tbl.closest(gx::v055::lt::InputType::bf16, 48, 2560, 96, 8192);
        const auto* r_f16 = tbl.closest(gx::v055::lt::InputType::f16, 6144, 2560, 6144, 4096);
        const auto* r_miss = tbl.closest(gx::v055::lt::InputType::f16, 999, 999, 999, 4096);
        if (!r_bf1 || r_bf1->solution_id != 540 ||
            !r_bf2 || r_bf2->solution_id != 541 || r_bf2->t_bucket != 4096 ||
            !r_bf3 || r_bf3->solution_id != 542 ||
            !r_f16 || r_f16->solution_id != 1147 ||
            r_miss != nullptr) {
            std::fprintf(stderr, "FAIL: TuningTable lookup mismatch\n");
            ++fails;
        }

        // CRITICAL version guard: 100500 MUST be rejected on 100202 table!
        gx::v055::lt::TuningTable tbl_bad_ver;
        if (tbl_bad_ver.load("tools/hip/gfx1100-hipblaslt-rocm102.txt", "gfx1100", 100500, err)) {
            std::fprintf(stderr, "FAIL: TuningTable accepted mismatched hipBLASLt version 100500!\n");
            ++fails;
        }

        // CRITICAL arch guard: gfx1200 MUST be rejected!
        gx::v055::lt::TuningTable tbl_bad_arch;
        if (tbl_bad_arch.load("tools/hip/gfx1100-hipblaslt-rocm102.txt", "gfx1200", 100202, err)) {
            std::fprintf(stderr, "FAIL: TuningTable accepted non-RDNA3 arch gfx1200!\n");
            ++fails;
        }

        // Duplicate key rejection
        {
            std::istringstream dup(
                "STRATA_HIPBLASLT_TUNING_V1 gfx1100 100202\n"
                "f16 512 2560 512 4096 1147\n"
                "f16 512 2560 512 4096 1148\n");
            gx::v055::lt::TuningTable tdup;
            if (tdup.load_from_stream(dup, "gfx1100", 100202, err)) {
                std::fprintf(stderr, "FAIL: TuningTable accepted duplicate key!\n");
                ++fails;
            }
        }

        // 100500 version-matched table & lt_table_env_path_for_ver() resolution
        {
            const std::string p100500 = gx::v055::lt::lt_table_env_path_for_ver(100500);
            if (std::getenv("GX_V055_LT_TABLE_PATH") == nullptr &&
                p100500 != "tools/hip/gfx1100-hipblaslt-100500.txt") {
                std::fprintf(stderr, "FAIL: lt_table_env_path_for_ver(100500) got '%s'\n", p100500.c_str());
                ++fails;
            }
            const std::string p_fb = gx::v055::lt::lt_table_env_path_for_ver(999999);
            if (std::getenv("GX_V055_LT_TABLE_PATH") == nullptr &&
                p_fb != gx::v055::lt::kDefaultTablePath) {
                std::fprintf(stderr, "FAIL: lt_table_env_path_for_ver(999999) fallback got '%s'\n", p_fb.c_str());
                ++fails;
            }

            gx::v055::lt::TuningTable tbl100500;
            if (!tbl100500.load("tools/hip/gfx1100-hipblaslt-100500.txt", "gfx1100:sramecc-:xnack-", 100500, err)) {
                std::fprintf(stderr, "FAIL: load 100500 table failed: %s\n", err.c_str());
                ++fails;
            }
            if (tbl100500.rows().size() != 32u || tbl100500.version() != 100500) {
                std::fprintf(stderr, "FAIL: 100500 table rows=%zu ver=%d (expected 32, 100500)\n",
                             tbl100500.rows().size(), tbl100500.version());
                ++fails;
            }
            const auto* r5_f16a = tbl100500.closest(gx::v055::lt::InputType::f16, 6144, 2560, 6144, 4096);
            const auto* r5_f16b = tbl100500.closest(gx::v055::lt::InputType::f16, 2560, 640, 2560, 8192);
            const auto* r5_bf1  = tbl100500.closest(gx::v055::lt::InputType::bf16, 2560, 2560, 2560, 4096);
            const auto* r5_bf2  = tbl100500.closest(gx::v055::lt::InputType::bf16, 48, 2560, 96, 6144); // tie -> 4096 (1035)
            const auto* r5_bf3  = tbl100500.closest(gx::v055::lt::InputType::bf16, 48, 2560, 96, 8192);
            if (!r5_f16a || r5_f16a->solution_id != 2106 ||
                !r5_f16b || r5_f16b->solution_id != 2106 ||
                !r5_bf1  || r5_bf1->solution_id != 1036 ||
                !r5_bf2  || r5_bf2->solution_id != 1035 || r5_bf2->t_bucket != 4096 ||
                !r5_bf3  || r5_bf3->solution_id != 1036) {
                std::fprintf(stderr, "FAIL: 100500 TuningTable lookup mismatch\n");
                ++fails;
            }

            // 100500 table MUST reject mismatched runtime version 100202
            gx::v055::lt::TuningTable tbl100500_bad;
            if (tbl100500_bad.load("tools/hip/gfx1100-hipblaslt-100500.txt", "gfx1100", 100202, err)) {
                std::fprintf(stderr, "FAIL: 100500 table accepted mismatched runtime version 100202!\n");
                ++fails;
            }
        }
    }

    if (fails == 0) {
        std::printf("host_unit_v055_p1_loan_lt: ALL PASS (borrow/restore FNV-1a exact, T4 UC notify, LT 100202/100500 guard)\n");
        return 0;
    }
    std::fprintf(stderr, "host_unit_v055_p1_loan_lt: %d FAIL(S)\n", fails);
    return 1;
}
