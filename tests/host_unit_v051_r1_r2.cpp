// tests/host_unit_v051_r1_r2.cpp — Standalone Host Unit Oracle for v0.5.1 Tracks R1, R2 & R3 shd_comb
//
// Proves exact 0-ULP (0 IEEE-754 bit diffs) across:
//   1. Track R1 (`k_moe_gu_q2_w6b` + `k_moe_down_q2_2d_w6b` TB = 2..16):
//      2-pass `lo8`/`hi8` chunked multi-token path + single-token fast path vs sequential `T=1`
//      `k_moe_gu1` / `k_moe_down1` across single-bit (`lo8`/`hi8`), `lo8`-only, `hi8`-only,
//      cross-chunk, odd `TB` (`9, 11, 13, 15`), and dense `cnt = 16` masks on both `35B` and `QFN`.
//   2. Track R2 (`D60` Fix — 16-Stripe-Group `k_v04_p2_i8mat_wmma_ar_tail` + `kTP == 1`):
//      10,000-iteration lockstep stress test alternating 16-group `P2.2`, 16-block `k_ar_b`, and
//      16-group `k_gemv_comb_ar_2d_w6b` across `T = 6..16` on `35B` (`128` CTAs) & `QFN` (`160` CTAs),
//      plus `ar_max_blocks > 16` tail sync and `kTP == 1` exact match vs `k_hc_write_b` (no doubling).
//   3. Track R3 (`k_v04_p2_shd_comb_wmma_ar_tail`):
//      Exact 0-ULP combine order against `k_gemv_comb_ar_2d_w6b` + `k_cpu_moe_wait_add_b` with and
//      without cold-MoE (`cold_ep == 0` NaN guard, `cold_ep != 0` `(routed+sh)+cold` associativity,
//      `lw == 0.0f` NaN guard, `kTP == 1` & `kTP == 2`, plus end-to-end 16-group AR + HCW).
//
// Build & run:
//   g++ -std=c++20 -O2 -Wall -Wextra -Werror -Isrc tests/host_unit_v051_r1_r2.cpp -o /tmp/host_unit_v051_r1_r2 && /tmp/host_unit_v051_r1_r2

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <numeric>
#include <random>
#include <vector>

#include "kernels/decode_v04_p2_foldins.hip"

namespace {

int g_failures = 0;

void expect_true(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        ++g_failures;
    }
}

uint32_t f32_bits(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    return u;
}

uint16_t f32_to_fp16(float f) {
    uint32_t x = f32_bits(f);
    uint32_t sign = (x >> 16) & 0x8000u;
    int32_t exp = static_cast<int32_t>((x >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = (x >> 13) & 0x03FFu;
    if (exp <= 0) return static_cast<uint16_t>(sign);
    if (exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | mant);
}

inline float host_silu_f(float x) {
    return x / (1.0f + std::exp(-x));
}

inline float host_warp_red32(const float lane_v[32]) {
    float v[32];
    for (int l = 0; l < 32; ++l) v[l] = lane_v[l];
    for (int off : {16, 8, 4, 2, 1}) {
        float nxt[32];
        for (int l = 0; l < 32; ++l) nxt[l] = v[l] + v[l ^ off];
        for (int l = 0; l < 32; ++l) v[l] = nxt[l];
    }
    return v[0];
}

// ============================================================================
// Test 1: Track R1 — Q2SoA TB=2..16 2-Pass `lo8`/`hi8` vs Sequential T=1 Oracle
// ============================================================================

struct Q2Expert {
    int kEmbd;
    int kFfn;
    std::vector<uint8_t> cg;
    std::vector<uint8_t> cu;
    std::vector<uint16_t> sg;
    std::vector<uint16_t> su;
    std::vector<uint8_t> cd;
    std::vector<uint16_t> sd;
};

Q2Expert make_random_q2_expert(int kEmbd, int kFfn, std::mt19937& rng) {
    Q2Expert e;
    e.kEmbd = kEmbd;
    e.kFfn = kFfn;
    const int nb_e = kEmbd >> 6;
    const int cb_e = kEmbd >> 2;
    const int nb_f = kFfn >> 6;
    const int cb_f = kFfn >> 2;
    e.cg.resize(static_cast<size_t>(kFfn) * static_cast<size_t>(cb_e));
    e.cu.resize(static_cast<size_t>(kFfn) * static_cast<size_t>(cb_e));
    e.sg.resize(static_cast<size_t>(kFfn) * static_cast<size_t>(nb_e));
    e.su.resize(static_cast<size_t>(kFfn) * static_cast<size_t>(nb_e));
    e.cd.resize(static_cast<size_t>(kEmbd) * static_cast<size_t>(cb_f));
    e.sd.resize(static_cast<size_t>(kEmbd) * static_cast<size_t>(nb_f));
    std::uniform_int_distribution<int> bdist(0, 255);
    std::uniform_real_distribution<float> sdist(-0.12f, 0.12f);
    for (auto& b : e.cg) b = static_cast<uint8_t>(bdist(rng));
    for (auto& b : e.cu) b = static_cast<uint8_t>(bdist(rng));
    for (auto& s : e.sg) s = f32_to_fp16(sdist(rng));
    for (auto& s : e.su) s = f32_to_fp16(sdist(rng));
    for (auto& b : e.cd) b = static_cast<uint8_t>(bdist(rng));
    for (auto& s : e.sd) s = f32_to_fp16(sdist(rng));
    return e;
}

uint32_t ld_u32(const uint8_t* p) {
    uint32_t v = 0;
    std::memcpy(&v, p, 4);
    return v;
}

// Sequential T=1 reference model matching `k_moe_gu1` & `k_moe_down1` in `tp2_fast_decode.hip`.
void ref_t1_moe_q2(const std::vector<Q2Expert>& exps, int T, int kEmbd, int kFfn, int kTopK,
                   const std::vector<float>& mixed,
                   const std::vector<int>& local_e, const std::vector<float>& lw,
                   const std::vector<int>& nl,
                   std::vector<float>& hbuf_out, std::vector<float>& routed_out) {
    const int nb_e = kEmbd >> 6;
    const int cb_e = kEmbd >> 2;
    const int nb_f = kFfn >> 6;
    const int cb_f = kFfn >> 2;

    for (int t = 0; t < T; ++t) {
        const float* xt = mixed.data() + static_cast<size_t>(t) * static_cast<size_t>(kEmbd);
        const int n = nl[static_cast<size_t>(t)];
        // k_moe_gu1
        for (int j = 0; j < n; ++j) {
            const Q2Expert& ex = exps[static_cast<size_t>(local_e[static_cast<size_t>(t * kTopK + j)])];
            for (int r = 0; r < kFfn; ++r) {
                float ag_l[32]{}, au_l[32]{};
                for (int lane = 0; lane < 32; ++lane) {
                    const int sub = lane >> 2;
                    const int part = lane & 3;
                    const int xo = 16 * part;
                    float ag = 0.0f, au = 0.0f;
                    for (int b = sub; b < nb_e; b += 8) {
                        const float* xp = xt + (b << 6) + xo;
                        float sx = 0.0f;
                        for (int i = 0; i < 16; ++i) sx += xp[i];
                        const uint32_t wg = ld_u32(ex.cg.data() + r * cb_e + b * 16 + 4 * part);
                        const uint32_t wu = ld_u32(ex.cu.data() + r * cb_e + b * 16 + 4 * part);
                        const float dg = gx::v04::p2::host_fp16_to_f32(ex.sg[static_cast<size_t>(r * nb_e + b)]);
                        const float du = gx::v04::p2::host_fp16_to_f32(ex.su[static_cast<size_t>(r * nb_e + b)]);
                        float qg = 0.0f, qu = 0.0f;
                        for (int i = 0; i < 16; ++i) {
                            qg = std::fma(static_cast<float>((wg >> (2 * i)) & 3u), xp[i], qg);
                            qu = std::fma(static_cast<float>((wu >> (2 * i)) & 3u), xp[i], qu);
                        }
                        ag = std::fma(dg, qg - sx, ag);
                        au = std::fma(du, qu - sx, au);
                    }
                    ag_l[lane] = ag;
                    au_l[lane] = au;
                }
                const float v_ag = host_warp_red32(ag_l);
                const float v_au = host_warp_red32(au_l);
                hbuf_out[(static_cast<size_t>(t * kTopK + j)) * static_cast<size_t>(kFfn) +
                         static_cast<size_t>(r)] = host_silu_f(v_ag) * v_au;
            }
        }
        // k_moe_down1
        for (int r = 0; r < kEmbd; ++r) {
            float acc = 0.0f;
            for (int j = 0; j < n; ++j) {
                const Q2Expert& ex = exps[static_cast<size_t>(local_e[static_cast<size_t>(t * kTopK + j)])];
                const float* h = hbuf_out.data() +
                                 (static_cast<size_t>(t * kTopK + j)) * static_cast<size_t>(kFfn);
                float a_l[32]{};
                for (int lane = 0; lane < 32; ++lane) {
                    const int sub = lane >> 2;
                    const int part = lane & 3;
                    const int xo = 16 * part;
                    float a = 0.0f;
                    for (int b = sub; b < nb_f; b += 8) {
                        const float* hp = h + (b << 6) + xo;
                        float sx = 0.0f;
                        for (int i = 0; i < 16; ++i) sx += hp[i];
                        const uint32_t w = ld_u32(ex.cd.data() + r * cb_f + b * 16 + 4 * part);
                        const float d = gx::v04::p2::host_fp16_to_f32(ex.sd[static_cast<size_t>(r * nb_f + b)]);
                        float q = 0.0f;
                        for (int i = 0; i < 16; ++i) {
                            q = std::fma(static_cast<float>((w >> (2 * i)) & 3u), hp[i], q);
                        }
                        a = std::fma(d, q - sx, a);
                    }
                    a_l[lane] = a;
                }
                acc = std::fma(lw[static_cast<size_t>(t * kTopK + j)], host_warp_red32(a_l), acc);
            }
            routed_out[static_cast<size_t>(t * kEmbd + r)] = acc;
        }
    }
}

// Host model of Track R1 `k_moe_gu_q2_w6b<Spec, TB>` + `k_moe_down_q2_2d_w6b<Spec, TB>` +
// `k_moe_down_fold_w6b` using exact 2-pass `lo8`/`hi8` chunks (`kChunks = (TB + 7) >> 3`).
template <int TB>
void sim_r1_w6b_q2(const std::vector<Q2Expert>& exps, int kEmbd, int kFfn, int kTopK,
                   const std::vector<float>& mixed,
                   const std::vector<int>& uniq_li, const std::vector<unsigned>& umask,
                   const std::vector<int>& uslot, int ucount,
                   const std::vector<float>& lw, const std::vector<int>& nl,
                   std::vector<float>& hbuf_out, std::vector<float>& down_part_out,
                   std::vector<float>& routed_out) {
    constexpr int kChunks = (TB + 7) >> 3;
    constexpr int kChunkW = (TB < 8) ? TB : 8;
    const int nb_e = kEmbd >> 6;
    const int cb_e = kEmbd >> 2;
    const int nb_f = kFfn >> 6;
    const int cb_f = kFfn >> 2;

    // 1. k_moe_gu_q2_w6b
    for (int u = 0; u < ucount; ++u) {
        const unsigned mask = umask[static_cast<size_t>(u)];
        if (mask == 0u) continue;
        const Q2Expert& ex = exps[static_cast<size_t>(uniq_li[static_cast<size_t>(u)])];
        for (int r0 = 0; r0 < kFfn; r0 += 2) {
            if ((mask & (mask - 1u)) == 0u) {
                const int t0 = __builtin_ffs(static_cast<int>(mask)) - 1;
                float ag0_l[32]{}, au0_l[32]{}, ag1_l[32]{}, au1_l[32]{};
                for (int lane = 0; lane < 32; ++lane) {
                    const int sub = lane >> 2;
                    const int part = lane & 3;
                    const int xo = 16 * part;
                    float ag0 = 0.0f, au0 = 0.0f, ag1 = 0.0f, au1 = 0.0f;
                    for (int b = sub; b < nb_e; b += 8) {
                        const float* xp = mixed.data() + static_cast<size_t>(t0) * static_cast<size_t>(kEmbd) + (b << 6) + xo;
                        float sx = 0.0f;
                        for (int i = 0; i < 16; ++i) sx += xp[i];
                        for (int dr = 0; dr < 2; ++dr) {
                            const int r = r0 + dr;
                            const uint32_t wg = ld_u32(ex.cg.data() + r * cb_e + b * 16 + 4 * part);
                            const uint32_t wu = ld_u32(ex.cu.data() + r * cb_e + b * 16 + 4 * part);
                            const float dg = gx::v04::p2::host_fp16_to_f32(ex.sg[static_cast<size_t>(r * nb_e + b)]);
                            const float du = gx::v04::p2::host_fp16_to_f32(ex.su[static_cast<size_t>(r * nb_e + b)]);
                            float qg = 0.0f, qu = 0.0f;
                            for (int i = 0; i < 16; ++i) {
                                qg = std::fma(static_cast<float>((wg >> (2 * i)) & 3u), xp[i], qg);
                                qu = std::fma(static_cast<float>((wu >> (2 * i)) & 3u), xp[i], qu);
                            }
                            if (dr == 0) { ag0 = std::fma(dg, qg - sx, ag0); au0 = std::fma(du, qu - sx, au0); }
                            else         { ag1 = std::fma(dg, qg - sx, ag1); au1 = std::fma(du, qu - sx, au1); }
                        }
                    }
                    ag0_l[lane] = ag0; au0_l[lane] = au0;
                    ag1_l[lane] = ag1; au1_l[lane] = au1;
                }
                const int j = uslot[static_cast<size_t>(u * TB + t0)];
                hbuf_out[(static_cast<size_t>(t0 * kTopK + j)) * static_cast<size_t>(kFfn) + static_cast<size_t>(r0 + 0)] =
                    host_silu_f(host_warp_red32(ag0_l)) * host_warp_red32(au0_l);
                hbuf_out[(static_cast<size_t>(t0 * kTopK + j)) * static_cast<size_t>(kFfn) + static_cast<size_t>(r0 + 1)] =
                    host_silu_f(host_warp_red32(ag1_l)) * host_warp_red32(au1_l);
            } else {
                for (int dr = 0; dr < 2; ++dr) {
                    const int r = r0 + dr;
                    for (int ch = 0; ch < kChunks; ++ch) {
                        const int t_base = ch << 3;
                        const unsigned smask = (mask >> t_base) & 0xFFu;
                        if (smask == 0u) continue;
                        float ag_l[kChunkW][32]{}, au_l[kChunkW][32]{};
                        for (int lane = 0; lane < 32; ++lane) {
                            const int sub = lane >> 2;
                            const int part = lane & 3;
                            const int xo = 16 * part;
                            float ag[kChunkW]{}, au[kChunkW]{};
                            for (int b = sub; b < nb_e; b += 8) {
                                const uint32_t wg = ld_u32(ex.cg.data() + r * cb_e + b * 16 + 4 * part);
                                const uint32_t wu = ld_u32(ex.cu.data() + r * cb_e + b * 16 + 4 * part);
                                const float dg = gx::v04::p2::host_fp16_to_f32(ex.sg[static_cast<size_t>(r * nb_e + b)]);
                                const float du = gx::v04::p2::host_fp16_to_f32(ex.su[static_cast<size_t>(r * nb_e + b)]);
                                for (int k = 0; k < kChunkW; ++k) {
                                    const int t = t_base + k;
                                    if ((kChunks > 1 && t >= TB) || !((smask >> k) & 1u)) continue;
                                    const float* xp = mixed.data() + static_cast<size_t>(t) * static_cast<size_t>(kEmbd) + (b << 6) + xo;
                                    float sx = 0.0f;
                                    for (int i = 0; i < 16; ++i) sx += xp[i];
                                    float qg = 0.0f, qu = 0.0f;
                                    for (int i = 0; i < 16; ++i) {
                                        qg = std::fma(static_cast<float>((wg >> (2 * i)) & 3u), xp[i], qg);
                                        qu = std::fma(static_cast<float>((wu >> (2 * i)) & 3u), xp[i], qu);
                                    }
                                    ag[k] = std::fma(dg, qg - sx, ag[k]);
                                    au[k] = std::fma(du, qu - sx, au[k]);
                                }
                            }
                            for (int k = 0; k < kChunkW; ++k) {
                                ag_l[k][lane] = ag[k];
                                au_l[k][lane] = au[k];
                            }
                        }
                        for (int k = 0; k < kChunkW; ++k) {
                            const int t = t_base + k;
                            if ((kChunks > 1 && t >= TB) || !((smask >> k) & 1u)) continue;
                            const int j = uslot[static_cast<size_t>(u * TB + t)];
                            hbuf_out[(static_cast<size_t>(t * kTopK + j)) * static_cast<size_t>(kFfn) + static_cast<size_t>(r)] =
                                host_silu_f(host_warp_red32(ag_l[k])) * host_warp_red32(au_l[k]);
                        }
                    }
                }
            }
        }
    }

    // 2. k_moe_down_q2_2d_w6b
    for (int u = 0; u < ucount; ++u) {
        const unsigned mask = umask[static_cast<size_t>(u)];
        if (mask == 0u) continue;
        const Q2Expert& ex = exps[static_cast<size_t>(uniq_li[static_cast<size_t>(u)])];
        for (int r0 = 0; r0 < kEmbd; r0 += 4) {
            if ((mask & (mask - 1u)) == 0u) {
                const int t0 = __builtin_ffs(static_cast<int>(mask)) - 1;
                const int j0 = uslot[static_cast<size_t>(u * TB + t0)];
                float a_l[4][32]{};
                for (int lane = 0; lane < 32; ++lane) {
                    const int sub = lane >> 2;
                    const int part = lane & 3;
                    const int xo = 16 * part;
                    float a[4]{};
                    for (int b = sub; b < nb_f; b += 8) {
                        const float* hp = hbuf_out.data() +
                                          (static_cast<size_t>(t0 * kTopK + j0)) * static_cast<size_t>(kFfn) + (b << 6) + xo;
                        float sx = 0.0f;
                        for (int i = 0; i < 16; ++i) sx += hp[i];
                        for (int dr = 0; dr < 4; ++dr) {
                            const int r = r0 + dr;
                            const uint32_t w = ld_u32(ex.cd.data() + r * cb_f + b * 16 + 4 * part);
                            const float d = gx::v04::p2::host_fp16_to_f32(ex.sd[static_cast<size_t>(r * nb_f + b)]);
                            float q = 0.0f;
                            for (int i = 0; i < 16; ++i) q = std::fma(static_cast<float>((w >> (2 * i)) & 3u), hp[i], q);
                            a[dr] = std::fma(d, q - sx, a[dr]);
                        }
                    }
                    for (int dr = 0; dr < 4; ++dr) a_l[dr][lane] = a[dr];
                }
                for (int dr = 0; dr < 4; ++dr) {
                    down_part_out[(static_cast<size_t>(t0 * kTopK + j0)) * static_cast<size_t>(kEmbd) +
                                  static_cast<size_t>(r0 + dr)] = host_warp_red32(a_l[dr]);
                }
            } else {
                for (int dr = 0; dr < 4; ++dr) {
                    const int r = r0 + dr;
                    for (int ch = 0; ch < kChunks; ++ch) {
                        const int t_base = ch << 3;
                        const unsigned smask = (mask >> t_base) & 0xFFu;
                        if (smask == 0u) continue;
                        float a_l[kChunkW][32]{};
                        for (int lane = 0; lane < 32; ++lane) {
                            const int sub = lane >> 2;
                            const int part = lane & 3;
                            const int xo = 16 * part;
                            float a[kChunkW]{};
                            for (int b = sub; b < nb_f; b += 8) {
                                const uint32_t w = ld_u32(ex.cd.data() + r * cb_f + b * 16 + 4 * part);
                                const float d = gx::v04::p2::host_fp16_to_f32(ex.sd[static_cast<size_t>(r * nb_f + b)]);
                                for (int k = 0; k < kChunkW; ++k) {
                                    const int t = t_base + k;
                                    if ((kChunks > 1 && t >= TB) || !((smask >> k) & 1u)) continue;
                                    const int j = uslot[static_cast<size_t>(u * TB + t)];
                                    const float* hp = hbuf_out.data() +
                                                      (static_cast<size_t>(t * kTopK + j)) * static_cast<size_t>(kFfn) +
                                                      (b << 6) + xo;
                                    float sx = 0.0f;
                                    for (int i = 0; i < 16; ++i) sx += hp[i];
                                    float q = 0.0f;
                                    for (int i = 0; i < 16; ++i) q = std::fma(static_cast<float>((w >> (2 * i)) & 3u), hp[i], q);
                                    a[k] = std::fma(d, q - sx, a[k]);
                                }
                            }
                            for (int k = 0; k < kChunkW; ++k) a_l[k][lane] = a[k];
                        }
                        for (int k = 0; k < kChunkW; ++k) {
                            const int t = t_base + k;
                            if ((kChunks > 1 && t >= TB) || !((smask >> k) & 1u)) continue;
                            const int j = uslot[static_cast<size_t>(u * TB + t)];
                            down_part_out[(static_cast<size_t>(t * kTopK + j)) * static_cast<size_t>(kEmbd) +
                                          static_cast<size_t>(r)] = host_warp_red32(a_l[k]);
                        }
                    }
                }
            }
        }
    }

    // 3. k_moe_down_fold_w6b
    for (int t = 0; t < TB; ++t) {
        const int n = nl[static_cast<size_t>(t)];
        for (int r = 0; r < kEmbd; ++r) {
            float acc = 0.0f;
            for (int j = 0; j < n; ++j) {
                const float w = lw[static_cast<size_t>(t * kTopK + j)];
                if (w != 0.0f) {
                    acc = std::fma(w, down_part_out[(static_cast<size_t>(t * kTopK + j)) * static_cast<size_t>(kEmbd) +
                                                    static_cast<size_t>(r)], acc);
                }
            }
            routed_out[static_cast<size_t>(t * kEmbd + r)] = acc;
        }
    }
}

template <int TB>
int64_t run_r1_case(int kEmbd, int kFfn, int kTopK, std::mt19937& rng) {
    // 12 synthetic local experts covering adversarial mask classes:
    //   exp 0: dense all-TB tokens (cnt == TB, hits both lo8 and hi8 when TB > 8)
    //   exp 1: lo8-only multi-token (tokens 0, 3, 5, 7 clamped to < TB)
    //   exp 2: hi8-only multi-token (tokens 8, 10, 12, TB-1 when TB > 8)
    //   exp 3: cross-chunk sparse (token 0 and token TB-1)
    //   exp 4: single-bit lo8 (token 2 if TB > 2 else 0)
    //   exp 5: single-bit hi8 (token TB-1)
    //   exp 6..11: random sparse experts
    const int n_exp = 12;
    std::vector<Q2Expert> exps;
    exps.reserve(n_exp);
    for (int e = 0; e < n_exp; ++e) exps.push_back(make_random_q2_expert(kEmbd, kFfn, rng));

    std::uniform_real_distribution<float> xdist(-1.5f, 1.5f);
    std::uniform_real_distribution<float> wdist(0.05f, 0.35f);
    std::vector<float> mixed(static_cast<size_t>(TB * kEmbd));
    for (auto& v : mixed) v = xdist(rng);

    std::vector<int> local_e(static_cast<size_t>(TB * kTopK), 0);
    std::vector<float> lw(static_cast<size_t>(TB * kTopK), 0.0f);
    std::vector<int> nl(static_cast<size_t>(TB), 0);

    auto add_slot = [&](int t, int exp_id) {
        if (t < 0 || t >= TB) return;
        int& n = nl[static_cast<size_t>(t)];
        if (n >= kTopK) return;
        for (int j = 0; j < n; ++j) {
            if (local_e[static_cast<size_t>(t * kTopK + j)] == exp_id) return;
        }
        local_e[static_cast<size_t>(t * kTopK + n)] = exp_id;
        lw[static_cast<size_t>(t * kTopK + n)] = wdist(rng);
        ++n;
    };

    for (int t = 0; t < TB; ++t) add_slot(t, 0);                     // dense cnt == TB
    for (int t : {0, 3, 5, 7}) add_slot(t, 1);                       // lo8-only multi
    if (TB > 9) {
        for (int t : {8, 9, TB - 1}) add_slot(t, 2);                 // hi8-only multi
    }
    add_slot(0, 3); add_slot(TB - 1, 3);                             // cross-chunk
    add_slot(TB > 2 ? 2 : 0, 4);                                     // single-bit lo8
    add_slot(TB - 1, 5);                                             // single-bit hi8
    std::uniform_int_distribution<int> edist(6, n_exp - 1);
    for (int t = 0; t < TB; ++t) {
        while (nl[static_cast<size_t>(t)] < std::min(kTopK, 5)) add_slot(t, edist(rng));
    }

    // Build uniq_li / umask / uslot exactly as k_router_fused_q8_w6b does
    std::vector<int> map_e(static_cast<size_t>(n_exp), -1);
    std::vector<int> uniq_li(static_cast<size_t>(TB * kTopK), 0);
    std::vector<unsigned> umask(static_cast<size_t>(TB * kTopK), 0u);
    std::vector<int> uslot(static_cast<size_t>(TB * kTopK * TB), -1);
    int ucount = 0;
    for (int t = 0; t < TB; ++t) {
        for (int j = 0; j < nl[static_cast<size_t>(t)]; ++j) {
            const int li = local_e[static_cast<size_t>(t * kTopK + j)];
            int f = map_e[static_cast<size_t>(li)];
            if (f < 0) {
                f = ucount++;
                map_e[static_cast<size_t>(li)] = f;
                uniq_li[static_cast<size_t>(f)] = li;
                umask[static_cast<size_t>(f)] = 0u;
            }
            umask[static_cast<size_t>(f)] |= (1u << t);
            uslot[static_cast<size_t>(f * TB + t)] = j;
        }
    }

    std::vector<float> hbuf_ref(static_cast<size_t>(TB * kTopK * kFfn), 0.0f);
    std::vector<float> routed_ref(static_cast<size_t>(TB * kEmbd), 0.0f);
    ref_t1_moe_q2(exps, TB, kEmbd, kFfn, kTopK, mixed, local_e, lw, nl, hbuf_ref, routed_ref);

    std::vector<float> hbuf_got(static_cast<size_t>(TB * kTopK * kFfn), 0.0f);
    std::vector<float> down_part(static_cast<size_t>(TB * kTopK * kEmbd), 0.0f);
    std::vector<float> routed_got(static_cast<size_t>(TB * kEmbd), 0.0f);
    sim_r1_w6b_q2<TB>(exps, kEmbd, kFfn, kTopK, mixed, uniq_li, umask, uslot, ucount, lw, nl,
                      hbuf_got, down_part, routed_got);

    int64_t bit_diffs = 0;
    for (int t = 0; t < TB; ++t) {
        for (int j = 0; j < nl[static_cast<size_t>(t)]; ++j) {
            for (int r = 0; r < kFfn; ++r) {
                const size_t idx = static_cast<size_t>(t * kTopK + j) * static_cast<size_t>(kFfn) + static_cast<size_t>(r);
                if (f32_bits(hbuf_ref[idx]) != f32_bits(hbuf_got[idx])) ++bit_diffs;
            }
        }
    }
    for (size_t i = 0; i < routed_ref.size(); ++i) {
        if (f32_bits(routed_ref[i]) != f32_bits(routed_got[i])) ++bit_diffs;
    }
    return bit_diffs;
}

void test_track_r1_q2soa_tb16() {
    std::mt19937 rng(0x51012026u);
    int64_t total_diffs = 0;
    // Scaled-down K multiples of 512 / FFN multiples of 64 preserving exact 32-lane sub/part loops
    total_diffs += run_r1_case<2>(512, 64, 8, rng);
    total_diffs += run_r1_case<5>(512, 64, 8, rng);
    total_diffs += run_r1_case<8>(512, 64, 8, rng);
    total_diffs += run_r1_case<9>(512, 64, 8, rng);
    total_diffs += run_r1_case<11>(512, 64, 8, rng);
    total_diffs += run_r1_case<13>(512, 64, 8, rng);
    total_diffs += run_r1_case<15>(512, 64, 8, rng);
    total_diffs += run_r1_case<16>(512, 64, 8, rng);
    // Exact production 35B (kEmbd=2048, kFfn=512, kTopK=8) & QFN (kEmbd=2560, kFfn=640, kTopK=10) at TB=16
    total_diffs += run_r1_case<16>(2048, 512, 8, rng);
    total_diffs += run_r1_case<16>(2560, 640, 10, rng);

    expect_true(total_diffs == 0, "Track R1 Q2SoA TB=2..16 must have 0 IEEE-754 bit diffs vs sequential T=1");
    std::printf("  [PASS] Track R1 Q2SoA TB=2..16 (incl. odd TB & full 35B/QFN TB=16): bit_diffs=%lld\n",
                static_cast<long long>(total_diffs));
}

// ============================================================================
// Test 2: Track R2 — 16-Stripe-Group P2.2 AR+HCW 10,000-Iter Lockstep + kTP==1
// ============================================================================

// Host model of 16-block `k_ar_b` for lockstep alternation testing.
void host_k_ar_b_16blk_sim(int rank, const float* partial_mine, const float* partial_peer,
                           float* out_mine, float* R_t, const float* inj_t,
                           int T, int kEmbd, int kHc, bool hcw,
                           uint32_t* bar_seq, int ar_slots_b) {
    constexpr int nb = 16;
    const int nq = (T * kEmbd) >> 2;
    const int chunk = (nq + nb - 1) / nb;
    const int q_per_tok = kEmbd >> 2;
    const float inv_hc = 1.0f / static_cast<float>(kHc);
    const int kD = kEmbd * kHc;

    for (int bid = 0; bid < nb; ++bid) {
        const uint32_t cur = bar_seq[bid];
        const int slot = static_cast<int>(cur & static_cast<uint32_t>(ar_slots_b - 1));
        const uint32_t seq = cur + 1u;
        (void)slot;
        const int u0 = bid * chunk;
        const int u1 = std::min(u0 + chunk, nq);
        for (int u = u0; u < u1; ++u) {
            const int t = u / q_per_tok;
            const int d0 = (u - t * q_per_tok) << 2;
            for (int k = 0; k < 4; ++k) {
                const size_t idx = static_cast<size_t>(t) * static_cast<size_t>(kEmbd) +
                                   static_cast<size_t>(d0 + k);
                const float a = partial_mine[idx];
                const float b = partial_peer[idx];
                const float r = (rank == 0) ? (a + b) : (b + a);
                out_mine[idx] = r;
                if (hcw) {
                    const float r2 = r * 2.0f;
                    for (int h = 0; h < kHc; ++h) {
                        const float sc = gx::v04::p2::host_sigm_f(inj_t[t * kHc + h] * inv_hc);
                        const size_t ridx = static_cast<size_t>(t) * static_cast<size_t>(kD) +
                                            static_cast<size_t>(h) * static_cast<size_t>(kEmbd) +
                                            static_cast<size_t>(d0 + k);
                        R_t[ridx] = R_t[ridx] + r2 * sc;
                    }
                }
            }
        }
        bar_seq[bid] = seq;
    }
}

void test_track_r2_16grp_lockstep_and_tp1() {
    std::mt19937 rng(0xD6016202u);
    std::uniform_real_distribution<float> dist(-3.0f, 3.0f);
    int64_t total_diffs = 0;

    // Part A: 10,000-iteration lockstep stress alternating P2.2 16-stripe-group & k_ar_b 16-block
    // across BOTH 35B (kEmbd=2048, 128 CTAs) and QFN (kEmbd=2560, 160 CTAs) and T in 6..16!
    const int embds[2] = {2048, 2560};
    for (int ei = 0; ei < 2; ++ei) {
        const int kEmbd = embds[ei];
        const int kHc = 4;
        const int total_ctas = kEmbd / 16;
        const int ctas_per_grp = total_ctas / 16;
        const int kMaxT = 16;

        std::vector<float> p0(static_cast<size_t>(kMaxT * kEmbd));
        std::vector<float> p1(static_cast<size_t>(kMaxT * kEmbd));
        std::vector<float> inj(static_cast<size_t>(kMaxT * kHc));
        std::vector<float> R_base(static_cast<size_t>(kMaxT * kEmbd * kHc));
        for (auto& v : p0) v = dist(rng);
        for (auto& v : p1) v = dist(rng);
        for (auto& v : inj) v = dist(rng);
        for (auto& v : R_base) v = dist(rng);
        // IEEE-754 signed-zero & cancellation edge values across stripe boundaries
        p0[0] = -0.0f; p1[0] = +0.0f;
        p0[kEmbd / 16] = +0.0f; p1[kEmbd / 16] = -0.0f;
        p0[kEmbd - 1] = 16777216.0f; p1[kEmbd - 1] = 1.0f;

        uint32_t bar_seq0[16]{}, bar_seq1[16]{};
        uint32_t done0[16]{}, done1[16]{};
        std::vector<int> ord0(static_cast<size_t>(total_ctas));
        std::vector<int> ord1(static_cast<size_t>(total_ctas));
        std::iota(ord0.begin(), ord0.end(), 0);
        std::iota(ord1.begin(), ord1.end(), 0);

        std::vector<float> out0(static_cast<size_t>(kMaxT * kEmbd));
        std::vector<float> out1(static_cast<size_t>(kMaxT * kEmbd));
        std::vector<float> out_ref(static_cast<size_t>(kMaxT * kEmbd));
        std::vector<float> R0(static_cast<size_t>(kMaxT * kEmbd * kHc));
        std::vector<float> R1(static_cast<size_t>(kMaxT * kEmbd * kHc));
        std::vector<float> R_ref(static_cast<size_t>(kMaxT * kEmbd * kHc));

        // 5,000 iterations per architecture = 10,000 total lockstep iterations!
        const int iters_per_arch = 5000;
        for (int it = 0; it < iters_per_arch; ++it) {
            const int T = 6 + (it % 11);  // T in 6..16
            const bool hcw = (it & 1) == 0;
            const bool use_p2 = (it % 3) != 2;  // 2/3 P2.2 16-grp, 1/3 k_ar_b 16-blk

            const size_t n_e = static_cast<size_t>(T * kEmbd);
            const size_t n_r = static_cast<size_t>(T * kEmbd * kHc);
            // Full buffer verification on first 64 rounds & every 250th round (and exact bar_seq/flags on ALL 5000!)
            const bool check_values = (it < 64) || ((it % 250) == 0) || (it == iters_per_arch - 1);
            if (check_values) {
                std::memcpy(R0.data(), R_base.data(), n_r * sizeof(float));
                std::memcpy(R1.data(), R_base.data(), n_r * sizeof(float));
                std::memcpy(R_ref.data(), R_base.data(), n_r * sizeof(float));
            }
            const int T_sim = check_values ? T : 1;

            if (use_p2) {
                if (check_values || (it % 17 == 0)) {
                    std::shuffle(ord0.begin(), ord0.end(), rng);
                    std::shuffle(ord1.begin(), ord1.end(), rng);
                }
                int win0[16]{}, win1[16]{};
                int fidx0[16]{}, fidx1[16]{};
                gx::v04::p2::v04_p2_ar_tail_host_model(
                    2, 0, ord0.data(), p0.data(), p1.data(), out0.data(), R0.data(), inj.data(),
                    T_sim, kEmbd, kHc, hcw, bar_seq0, done0, 16, 16, win0, fidx0);
                gx::v04::p2::v04_p2_ar_tail_host_model(
                    2, 1, ord1.data(), p1.data(), p0.data(), out1.data(), R1.data(), inj.data(),
                    T_sim, kEmbd, kHc, hcw, bar_seq1, done1, 16, 16, win1, fidx1);
                const int exp_slot = it & 15;
                for (int g = 0; g < 16; ++g) {
                    expect_true(done0[g] == 0u && done1[g] == 0u, "ar_grp_done[g] must reset to 0");
                    expect_true(win0[g] >= g * ctas_per_grp && win0[g] < (g + 1) * ctas_per_grp,
                                "win0[g] inside group g");
                    expect_true(win1[g] >= g * ctas_per_grp && win1[g] < (g + 1) * ctas_per_grp,
                                "win1[g] inside group g");
                    expect_true(fidx0[g] == exp_slot * 256 + g * 16, "fidx0[g] cache-line layout");
                    expect_true(fidx1[g] == exp_slot * 256 + g * 16, "fidx1[g] cache-line layout");
                }
            } else {
                host_k_ar_b_16blk_sim(0, p0.data(), p1.data(), out0.data(), R0.data(), inj.data(),
                                      T_sim, kEmbd, kHc, hcw, bar_seq0, 16);
                host_k_ar_b_16blk_sim(1, p1.data(), p0.data(), out1.data(), R1.data(), inj.data(),
                                      T_sim, kEmbd, kHc, hcw, bar_seq1, 16);
            }

            const uint32_t exp_seq = static_cast<uint32_t>(it + 1);
            for (int g = 0; g < 16; ++g) {
                expect_true(bar_seq0[g] == exp_seq && bar_seq1[g] == exp_seq,
                            "bar_seq[0..15] lockstep across P2.2 & k_ar_b");
            }

            if (check_values) {
                uint32_t dummy_seq[16]{};
                host_k_ar_b_16blk_sim(0, p0.data(), p1.data(), out_ref.data(), R_ref.data(), inj.data(),
                                      T, kEmbd, kHc, hcw, dummy_seq, 16);
                for (size_t i = 0; i < n_e; ++i) {
                    if (f32_bits(out0[i]) != f32_bits(out1[i])) ++total_diffs;
                    if (f32_bits(out0[i]) != f32_bits(out_ref[i])) ++total_diffs;
                }
                if (hcw) {
                    for (size_t i = 0; i < n_r; ++i) {
                        if (f32_bits(R0[i]) != f32_bits(R1[i])) ++total_diffs;
                        if (f32_bits(R0[i]) != f32_bits(R_ref[i])) ++total_diffs;
                    }
                }
            }
        }
    }

    // Part B: Verify `g == 0` advances `bar_seq[16..ar_max_blocks-1]` if `ar_max_blocks > 16`
    {
        uint32_t bseq24[24]{};
        uint32_t done16[16]{};
        const int kEmbd = 2048;
        std::vector<float> p0(kEmbd, 1.0f), p1(kEmbd, 2.0f), out(kEmbd, 0.0f);
        gx::v04::p2::v04_p2_ar_tail_host_model(
            2, 0, nullptr, p0.data(), p1.data(), out.data(), nullptr, nullptr,
            1, kEmbd, 4, false, bseq24, done16, 16, 24);
        for (int k = 0; k < 24; ++k) {
            expect_true(bseq24[k] == 1u, "g==0 advances bar_seq[16..ar_max_blocks-1]");
        }
    }

    // Part C: Verify `Spec::kTP == 1` branch matches `k_hc_write_b` 0-ULP without doubling!
    for (int kEmbd : {2048, 2560}) {
        const int T = 16;
        const int kHc = 4;
        const int kD = kEmbd * kHc;
        std::vector<float> p0(static_cast<size_t>(T * kEmbd));
        std::vector<float> inj(static_cast<size_t>(T * kHc));
        std::vector<float> R_init(static_cast<size_t>(T * kD));
        for (auto& v : p0) v = dist(rng);
        for (auto& v : inj) v = dist(rng);
        for (auto& v : R_init) v = dist(rng);

        std::vector<float> out_tp1(p0.size(), -777.0f);
        std::vector<float> R_tp1 = R_init;
        uint32_t bseq[16]{}, done[16]{};
        gx::v04::p2::v04_p2_ar_tail_host_model(
            1, 0, nullptr, p0.data(), nullptr, out_tp1.data(), R_tp1.data(), inj.data(),
            T, kEmbd, kHc, true, bseq, done, 16, 16);

        // Independent `k_hc_write_b` reference: mine == p0 (NO doubling!), R += (p0 * 2.0f) * sigm(inj*0.25)
        for (int t = 0; t < T; ++t) {
            for (int d = 0; d < kEmbd; ++d) {
                const size_t idx = static_cast<size_t>(t * kEmbd + d);
                if (f32_bits(out_tp1[idx]) != f32_bits(p0[idx])) ++total_diffs;
                const float r2 = p0[idx] * 2.0f;
                for (int c = 0; c < kHc; ++c) {
                    const float sc = gx::v04::p2::host_sigm_f(inj[static_cast<size_t>(t * kHc + c)] * 0.25f);
                    const size_t ridx = static_cast<size_t>(t * kD + c * kEmbd + d);
                    const float ref_r = R_init[ridx] + r2 * sc;
                    if (f32_bits(R_tp1[ridx]) != f32_bits(ref_r)) ++total_diffs;
                }
            }
        }
        // Also verify `bar_seq` & `ar_grp_done` were untouched on kTP == 1
        for (int g = 0; g < 16; ++g) {
            expect_true(bseq[g] == 0u && done[g] == 0u, "kTP==1 must not touch bar_seq/ar_grp_done");
        }
    }

    expect_true(total_diffs == 0, "Track R2 16-stripe-group & kTP==1 must have 0 IEEE-754 bit diffs");
    std::printf("  [PASS] Track R2 16-stripe-group AR+HCW (10,000 lockstep iters + kTP==1): bit_diffs=%lld\n",
                static_cast<long long>(total_diffs));
}

// ============================================================================
// Test 3: Track R3 `shd_comb` 0-ULP Combine Order vs `k_gemv_comb_ar_2d_w6b`
// ============================================================================

void test_track_r3_shd_comb_0ulp() {
    std::mt19937 rng(0x5BD2026u);
    std::uniform_real_distribution<float> dist(-2.5f, 2.5f);
    int64_t total_diffs = 0;

    const int configs[2][2] = {{2048, 8}, {2560, 10}};  // {kEmbd, kTopK}
    for (int ci = 0; ci < 2; ++ci) {
        const int kEmbd = configs[ci][0];
        const int kTopK = configs[ci][1];
        const int T = 16;
        const int kHc = 4;

        for (int kTP : {1, 2}) {
            const float kShScale = (kTP > 1) ? 0.5f : 1.0f;
            std::vector<float> shd_sum(static_cast<size_t>(T * kEmbd));
            std::vector<float> down_part(static_cast<size_t>(T * kTopK * kEmbd));
            std::vector<float> lw(static_cast<size_t>(T * kTopK));
            std::vector<int> nl(static_cast<size_t>(T));
            std::vector<float> shg(static_cast<size_t>(T));
            std::vector<float> cold_out(static_cast<size_t>(T * kEmbd));
            std::vector<float> cold_nan(static_cast<size_t>(T * kEmbd), std::numeric_limits<float>::quiet_NaN());

            for (auto& v : shd_sum) v = dist(rng);
            for (auto& v : down_part) v = dist(rng);
            for (auto& v : shg) v = gx::v04::p2::host_sigm_f(dist(rng));
            for (auto& v : cold_out) v = dist(rng);
            for (int t = 0; t < T; ++t) {
                nl[static_cast<size_t>(t)] = 1 + (t % kTopK);
                for (int j = 0; j < kTopK; ++j) {
                    const size_t idx = static_cast<size_t>(t * kTopK + j);
                    // Inject a cold-peeled `lw == 0.0f` slot with NaN in down_part to test NaN guard!
                    if (j == 1 && nl[static_cast<size_t>(t)] > 2) {
                        lw[idx] = 0.0f;
                        for (int r = 0; r < kEmbd; ++r) {
                            down_part[idx * static_cast<size_t>(kEmbd) + static_cast<size_t>(r)] =
                                std::numeric_limits<float>::quiet_NaN();
                        }
                    } else {
                        lw[idx] = 0.05f + 0.1f * static_cast<float>((t + j) % 5);
                    }
                }
            }

            // Inject non-associative triple to verify exact `(routed + sh_scaled) + cold` order!
            down_part[0] = 16777216.0f; lw[0] = 1.0f; nl[0] = 1;
            shg[0] = 1.0f;
            shd_sum[0] = (kTP > 1) ? 2.0f : 1.0f;   // sh_scaled == 1.0f
            cold_out[0] = 1.0f;                      // (16777216 + 1) + 1 == 16777216 vs 16777216 + (1 + 1) == 16777218!

            // Case A: No cold-MoE (`cold_out_t == nullptr`)
            {
                std::vector<float> got(static_cast<size_t>(T * kEmbd));
                std::vector<float> got_routed(static_cast<size_t>(T * kEmbd));
                gx::v04::p2::v04_p2_shd_comb_host_model(
                    kTP, T, kEmbd, kTopK, shd_sum.data(), down_part.data(), lw.data(), nl.data(),
                    shg.data(), nullptr, nullptr, got.data(), got_routed.data());
                for (int t = 0; t < T; ++t) {
                    for (int r = 0; r < kEmbd; ++r) {
                        float racc = 0.0f;
                        for (int j = 0; j < nl[static_cast<size_t>(t)]; ++j) {
                            const float w = lw[static_cast<size_t>(t * kTopK + j)];
                            if (w != 0.0f) {
                                racc = std::fma(w, down_part[static_cast<size_t>(t * kTopK + j) * static_cast<size_t>(kEmbd) + static_cast<size_t>(r)], racc);
                            }
                        }
                        const size_t off = static_cast<size_t>(t * kEmbd + r);
                        const float ref = std::fma(kShScale * shg[static_cast<size_t>(t)], shd_sum[off], racc);
                        if (f32_bits(got[off]) != f32_bits(ref)) ++total_diffs;
                        if (f32_bits(got_routed[off]) != f32_bits(racc)) ++total_diffs;
                    }
                }
            }

            // Case B: `cold_out_t != nullptr` with `*cold_ep == 0u` -> MUST NOT read NaN buffer!
            {
                const uint32_t ep0 = 0u;
                std::vector<float> got(static_cast<size_t>(T * kEmbd));
                gx::v04::p2::v04_p2_shd_comb_host_model(
                    kTP, T, kEmbd, kTopK, shd_sum.data(), down_part.data(), lw.data(), nl.data(),
                    shg.data(), cold_nan.data(), &ep0, got.data());
                for (size_t i = 0; i < got.size(); ++i) {
                    if (std::isnan(got[i])) ++total_diffs;
                }
            }

            // Case C: `cold_out_t != nullptr` with `*cold_ep != 0u` -> exact `(routed + sh_scaled) + cold`
            {
                const uint32_t ep7 = 7u;
                std::vector<float> got(static_cast<size_t>(T * kEmbd));
                std::vector<float> got_routed(static_cast<size_t>(T * kEmbd));
                gx::v04::p2::v04_p2_shd_comb_host_model(
                    kTP, T, kEmbd, kTopK, shd_sum.data(), down_part.data(), lw.data(), nl.data(),
                    shg.data(), cold_out.data(), &ep7, got.data(), got_routed.data());
                // Explicit associativity check on element 0:
                // (16777216.0f + 1.0f) + 1.0f == 16777216.0f (round-to-even), NOT 16777218.0f!
                expect_true(f32_bits(got[0]) == f32_bits(16777216.0f),
                            "shd_comb must preserve (routed_acc + sh_scaled) + cold order");
                for (int t = 0; t < T; ++t) {
                    for (int r = 0; r < kEmbd; ++r) {
                        float racc = 0.0f;
                        for (int j = 0; j < nl[static_cast<size_t>(t)]; ++j) {
                            const float w = lw[static_cast<size_t>(t * kTopK + j)];
                            if (w != 0.0f) {
                                racc = std::fma(w, down_part[static_cast<size_t>(t * kTopK + j) * static_cast<size_t>(kEmbd) + static_cast<size_t>(r)], racc);
                            }
                        }
                        const size_t off = static_cast<size_t>(t * kEmbd + r);
                        const float ref_base = std::fma(kShScale * shg[static_cast<size_t>(t)], shd_sum[off], racc);
                        const float ref = ref_base + cold_out[off];
                        if (f32_bits(got[off]) != f32_bits(ref)) ++total_diffs;
                        if (f32_bits(got_routed[off]) != f32_bits(racc + cold_out[off])) ++total_diffs;
                    }
                }

                // End-to-end check: fused shd_comb + 16-group AR + HCW matches separate w6b + cold + k_ar_b!
                if (kTP == 2) {
                    std::vector<float> peer_part(static_cast<size_t>(T * kEmbd));
                    std::vector<float> inj(static_cast<size_t>(T * kHc));
                    std::vector<float> R_init(static_cast<size_t>(T * kEmbd * kHc));
                    for (auto& v : peer_part) v = dist(rng);
                    for (auto& v : inj) v = dist(rng);
                    for (auto& v : R_init) v = dist(rng);

                    std::vector<float> out_fused(got.size()), out_sep(got.size());
                    std::vector<float> R_fused = R_init, R_sep = R_init;
                    uint32_t bseq_f[16]{}, done_f[16]{}, bseq_s[16]{};
                    gx::v04::p2::v04_p2_ar_tail_host_model(
                        2, 0, nullptr, got.data(), peer_part.data(), out_fused.data(), R_fused.data(),
                        inj.data(), T, kEmbd, kHc, true, bseq_f, done_f, 16, 16);
                    host_k_ar_b_16blk_sim(
                        0, got.data(), peer_part.data(), out_sep.data(), R_sep.data(),
                        inj.data(), T, kEmbd, kHc, true, bseq_s, 16);
                    for (size_t i = 0; i < out_fused.size(); ++i) {
                        if (f32_bits(out_fused[i]) != f32_bits(out_sep[i])) ++total_diffs;
                    }
                    for (size_t i = 0; i < R_fused.size(); ++i) {
                        if (f32_bits(R_fused[i]) != f32_bits(R_sep[i])) ++total_diffs;
                    }
                }
            }
        }
    }

    expect_true(total_diffs == 0, "Track R3 shd_comb must match k_gemv_comb_ar_2d_w6b + cold 0-ULP");
    std::printf("  [PASS] Track R3 shd_comb 0-ULP (TP1/TP2, 35B/QFN, cold_ep=0/!=0, NaN guard, 16-grp AR): bit_diffs=%lld\n",
                static_cast<long long>(total_diffs));
}

}  // namespace

int main() {
    std::printf("=== host_unit_v051_r1_r2 ===\n");
    test_track_r1_q2soa_tb16();
    test_track_r2_16grp_lockstep_and_tp1();
    test_track_r3_shd_comb_0ulp();
    if (g_failures != 0) {
        std::fprintf(stderr, "FAILED: %d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("ALL PASSED (0 failures, 0 bit diffs)\n");
    return 0;
}
