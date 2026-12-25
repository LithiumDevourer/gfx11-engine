// §44.4 Phase 2A — the per-layer forward of Qwen3.8-Flash-Next on real Q2_0 weights, one token at
// a time, layers 0..23 on one GPU and 24..47 on the other.
//
// Everything here is deliberately sequential and readable: correctness against the §44.1 oracle
// first, speed in §44.5. Each function quotes the Strata kernel it reproduces.
#pragma once

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

#include "kernels/qwen4exp_ops.hip"
#include "loader/q2_model_loader.hpp"

namespace gx {
namespace q4x {

struct Bufs {
    float* R = nullptr;          // 10240 residual
    float* xn = nullptr;         // 10240
    float* lo = nullptr;         // 320
    float* gate = nullptr;       // 10240
    float* gated = nullptr;      // 10240
    float* mixed = nullptr;      // 2560
    float* inject = nullptr;     // 4
    float* qkv = nullptr;        // 10240
    float* beta_raw = nullptr;   // 48
    float* alpha_raw = nullptr;  // 48
    float* beta = nullptr;       // 48
    float* ab_gate = nullptr;    // 48
    float* q = nullptr;          // 2048 (view into y)
    float* o = nullptr;          // 6144
    float* y = nullptr;          // 6144
    float* z = nullptr;          // 6144
    float* block_out = nullptr;  // 2560
    float* qfull = nullptr;      // 12288
    float* qhead = nullptr;      // 6144
    float* qgate = nullptr;      // 6144
    float* routed = nullptr;     // 2560
    float* shared = nullptr;     // 2560
    float* h1 = nullptr;         // 640
    float* h2 = nullptr;         // 640
    float* tmp = nullptr;        // 2560
    float* router = nullptr;     // 512
    float* sh_gate = nullptr;    // 1
    float* logits = nullptr;     // 248320
    float* ple_emb = nullptr;    // 2560
    float* ple_key = nullptr;    // 10240
    float* ple_value = nullptr;  // 2560
    float* ple_score = nullptr;  // 4
    float* ple_gate = nullptr;   // 4
};

struct LayerState {
    float* conv = nullptr;      // 3 * 10240 (GDN conv ring)
    float* ssm = nullptr;       // 48 * 128 * 128 (GDN recurrent state)
    __half* kc = nullptr;       // QSA fp16 KV cache (matches the oracle's --kv fp16)
    __half* vc = nullptr;
    float* ple_hist = nullptr;  // 9 * 10240 (layer 1 only)
};

constexpr int kMaxPos = 512;   // §44.4 only needs 8; kept small so the state stays cheap

inline void hip_chk(hipError_t e, const char* what) {
    if (e != hipSuccess) {
        std::fprintf(stderr, "HIP error in %s: %s\n", what, hipGetErrorString(e));
        std::abort();
    }
}

/// Set GX_TRACE=1 to serialise the pipeline: every op is followed by a sync, so a failing kernel is
/// named at the exact call instead of at the next D2H.
inline void dbg(hipStream_t st, const char* what) {
    static const bool on = std::getenv("GX_TRACE") != nullptr;
    if (!on) return;
    const hipError_t e = hipStreamSynchronize(st);
    std::printf("    [trace] %-24s %s\n", what, e == hipSuccess ? "ok" : hipGetErrorString(e));
    std::fflush(stdout);
    if (e != hipSuccess) std::abort();
}

template <typename T>
inline bool dev_alloc(T** p, int64_t n, int dev, const char* what) {    hip_chk(hipSetDevice(dev), what);
    return hipMalloc((void**)p, (size_t)n * sizeof(T)) == hipSuccess;
}

inline bool bufs_alloc(Bufs& b, int dev, bool with_head, const char* tag) {
    hip_chk(hipSetDevice(dev), tag);
    auto A = [&](float** p, int64_t n) {
        if (hipMalloc((void**)p, (size_t)n * 4) != hipSuccess) {
            std::fprintf(stderr, "alloc %lld floats failed on gpu%d (%s)\n", (long long)n, dev, tag);
            return false;
        }
        return true;
    };
    if (!A(&b.R, kHcDim) || !A(&b.xn, kHcDim) || !A(&b.lo, kHcRank) || !A(&b.gate, kHcDim) ||
        !A(&b.gated, kHcDim) || !A(&b.mixed, kNEmbd) || !A(&b.inject, kHc) || !A(&b.qkv, kQkvWidth) ||
        !A(&b.beta_raw, kSsmHeads) || !A(&b.alpha_raw, kSsmHeads) || !A(&b.beta, kSsmHeads) ||
        !A(&b.ab_gate, kSsmHeads) || !A(&b.o, kSsmV) || !A(&b.y, kQkvWidth) || !A(&b.z, kSsmV) ||
        !A(&b.block_out, kNEmbd) || !A(&b.qfull, kQRot) || !A(&b.qhead, kQHeads * kHeadDim) ||
        !A(&b.qgate, kQHeads * kHeadDim) || !A(&b.routed, kNEmbd) || !A(&b.shared, kNEmbd) ||
        !A(&b.h1, kFfn) || !A(&b.h2, kFfn) || !A(&b.tmp, kNEmbd) || !A(&b.router, kExperts) ||
        !A(&b.sh_gate, 1) || !A(&b.ple_emb, kNEmbd) || !A(&b.ple_key, kPleD) ||
        !A(&b.ple_value, kNEmbd) || !A(&b.ple_score, kHc) || !A(&b.ple_gate, kHc))
        return false;
    b.q = b.y;   // q|k live in y's first 4096 slots after the conv
    if (with_head && !A(&b.logits, kNVocab)) return false;
    return true;
}

inline bool state_alloc(LayerState& s, int dev, bool is_qsa, bool is_ple, const char* tag) {
    hip_chk(hipSetDevice(dev), tag);
    if (is_qsa) {
        if (hipMalloc((void**)&s.kc, (size_t)kKvHeads * kMaxPos * kHeadDim * 2) != hipSuccess)
            return false;
        if (hipMalloc((void**)&s.vc, (size_t)kKvHeads * kMaxPos * kHeadDim * 2) != hipSuccess)
            return false;
        if (hipMemset(s.kc, 0, (size_t)kKvHeads * kMaxPos * kHeadDim * 2) != hipSuccess) return false;
        if (hipMemset(s.vc, 0, (size_t)kKvHeads * kMaxPos * kHeadDim * 2) != hipSuccess) return false;
    } else {
        if (hipMalloc((void**)&s.conv, (size_t)kConvCh * 3 * 4) != hipSuccess) return false;
        if (hipMemset(s.conv, 0, (size_t)kConvCh * 3 * 4) != hipSuccess) return false;
        if (hipMalloc((void**)&s.ssm, (size_t)kSsmHeads * kSsmState * kSsmState * 4) != hipSuccess)
            return false;
        if (hipMemset(s.ssm, 0, (size_t)kSsmHeads * kSsmState * kSsmState * 4) != hipSuccess)
            return false;
    }
    if (is_ple) {
        if (hipMalloc((void**)&s.ple_hist, (size_t)kPleD * kPleHist * 4) != hipSuccess) return false;
        if (hipMemset(s.ple_hist, 0, (size_t)kPleD * kPleHist * 4) != hipSuccess) return false;
    }
    return true;
}

/// Zero every recurrent buffer so a fresh prompt can run on the same weights.
inline bool state_zero(LayerState& s, int dev) {
    hip_chk(hipSetDevice(dev), "state zero");
    if (s.kc && hipMemset(s.kc, 0, (size_t)kKvHeads * kMaxPos * kHeadDim * 2) != hipSuccess) return false;
    if (s.vc && hipMemset(s.vc, 0, (size_t)kKvHeads * kMaxPos * kHeadDim * 2) != hipSuccess) return false;
    if (s.conv && hipMemset(s.conv, 0, (size_t)kConvCh * 3 * 4) != hipSuccess) return false;
    if (s.ssm && hipMemset(s.ssm, 0, (size_t)kSsmHeads * kSsmState * kSsmState * 4) != hipSuccess)
        return false;
    if (s.ple_hist && hipMemset(s.ple_hist, 0, (size_t)kPleD * kPleHist * 4) != hipSuccess) return false;
    return true;
}

// ---------------------------------------------------------------- embed/// x[tok] dequantised then broadcast to all 4 residual streams (MODEL_SPEC §2).
inline void embed_bcast(const HostTensor& emb, int64_t tok, Bufs& b, std::vector<float>& host,
                        hipStream_t st = 0) {
    host.resize(kNEmbd);
    gx::dequant_row(emb.type, emb.ptr + tok * emb.row_bytes(), host.data(), kNEmbd);
    std::vector<float> full(kHcDim);
    for (int c = 0; c < kHc; ++c)
        std::memcpy(full.data() + (int64_t)c * kNEmbd, host.data(), kNEmbd * sizeof(float));
    hip_chk(hipMemcpyAsync(b.R, full.data(), kHcDim * sizeof(float), hipMemcpyHostToDevice, st),
            "embed H2D");
}

// ---------------------------------------------------------------- hyper-connection read
/// gr.cu: per-stream mean-square RMS with a 10240-wide gamma, one 320-wide low-rank SiLU projection,
/// a 10240-wide gate, a mean over the 4 streams, and (optionally) the 4-way inject vector.
inline void hc_read(const Bufs& b, const DevTensor& norm, const DevTensor& down,
                    const DevTensor& up, const DevTensor* inject, hipStream_t st = 0) {
    rms_streams(b.R, (const float*)norm.p, b.xn, kNEmbd, kHc, kRmsEps, kNEmbd, st);
    dbg(st, "hc rms");
    gemv_quant(down.type, down.p, b.xn, b.lo, kHcRank, kHcDim, 0, st);
    dbg(st, "hc down gemv");
    silu(b.lo, kHcRank, 1.0f / (float)kHc, st);
    gemv_quant(up.type, up.p, b.lo, b.gate, kHcDim, kHcRank, 0, st);
    dbg(st, "hc up gemv");
    gated_kernel<<<20, 256, 0, st>>>(b.xn, b.gate, b.gated, kHcDim);
    mixed_kernel<<<10, 256, 0, st>>>(b.gated, b.mixed, kNEmbd, kHc);
    dbg(st, "hc gated+mixed");
    if (inject) {
        gemv_quant(inject->type, inject->p, b.xn, b.inject, kHc, kHcDim, 0, st);
        dbg(st, "hc inject gemv");
    }
}

inline void hc_write(Bufs& b, const float* block_out, hipStream_t st = 0) {
    hc_write_kernel<<<10, 256, 0, st>>>(b.R, block_out, b.inject, kNEmbd, kHc);
}

// ---------------------------------------------------------------- layer 1 PLE
/// optional instrumentation hook (test binaries only; nullptr in production)
inline void (*ple_tap_fn)(const char*, const float*, int64_t) = nullptr;
/// native_ple_postops.cu: score per stream -> warped sigmoid gate -> broadcast value -> grouped
/// norm -> dilation-3 conv over a 9-deep history -> R = hidden + gated + silu(conv).
inline void ple_block(const Bufs& b, const DevTensor& ple_key, const DevTensor& ple_value,
                      const DevTensor& ple_conv, const DevTensor& n_key, const DevTensor& n_query,
                      const DevTensor& n_conv, LayerState& s, const float* emb_host,
                      hipStream_t st = 0) {
    hip_chk(hipMemcpyAsync(b.ple_emb, emb_host, kNEmbd * sizeof(float), hipMemcpyHostToDevice, st),
            "ple emb");
    if (ple_tap_fn) ple_tap_fn("ple_emb", b.ple_emb, kNEmbd);
    gemv_quant(ple_key.type, ple_key.p, b.ple_emb, b.ple_key, kPleD, kNEmbd, 0, st);
    if (ple_tap_fn) ple_tap_fn("ple_key_raw", b.ple_key, kPleD);
    gemv_quant(ple_value.type, ple_value.p, b.ple_emb, b.ple_value, kNEmbd, kNEmbd, 0, st);
    if (ple_tap_fn) ple_tap_fn("ple_value", b.ple_value, kNEmbd);
    // query = grouped_norm(R, ple_norm_query); key = grouped_norm_per_stream(key, ple_norm_key)
    rms_streams(b.R, (const float*)n_query.p, b.gated, kNEmbd, kHc, kRmsEps, kNEmbd, st);
    if (ple_tap_fn) ple_tap_fn("ple_q", b.gated, kPleD);
    rms_streams(b.ple_key, (const float*)n_key.p, b.ple_key, kNEmbd, kHc, kRmsEps, kNEmbd, st);
    if (ple_tap_fn) ple_tap_fn("ple_k", b.ple_key, kPleD);
    // score[c] = (sum_d key[c][d] * query[c][d]) / sqrt(2560)
    ple_score(b.ple_key, b.gated, b.ple_score, kNEmbd, kHc, st);
    if (ple_tap_fn) ple_tap_fn("ple_score", b.ple_score, kHc);
    ple_gate_kernel<<<1, kHc, 0, st>>>(b.ple_score, b.ple_gate, kHc);
    if (ple_tap_fn) ple_tap_fn("ple_gate_t", b.ple_gate, kHc);
    ple_broadcast_kernel<<<40, 256, 0, st>>>(b.ple_value, b.ple_gate, b.gated, kNEmbd, kHc);
    if (ple_tap_fn) ple_tap_fn("ple_bcast", b.gated, kPleD);
    rms_streams(b.gated, (const float*)n_conv.p, b.xn, kNEmbd, kHc, kRmsEps, kNEmbd, st);
    if (ple_tap_fn) ple_tap_fn("ple_xn", b.xn, kPleD);
    // hidden = the pre-PLE residual; result lands in b.R
    ple_conv_kernel<<<40, 256, 0, st>>>(b.xn, (const __half*)ple_conv.p, s.ple_hist, b.R, b.gated,
                                        b.R, kPleD);
    if (ple_tap_fn) ple_tap_fn("ple_R", b.R, kPleD);
}

// ple_score_kernel / ple_score live in qwen4exp_ops.hip (shared with the ops unit tests).

// ---------------------------------------------------------------- GDN layer
inline void gdn_block(const Bufs& b, const LayerDev& w, LayerState& s, int pos,
                      hipStream_t st = 0) {
    gemv_quant(w.attn_qkv.type, w.attn_qkv.p, b.mixed, b.qkv, kQkvWidth, kNEmbd, 0, st);
    dbg(st, "gdn qkv gemv");
    gdn_conv_kernel<<<40, 256, 0, st>>>(b.qkv, (const float*)w.ssm_conv1d.p, s.conv, b.y, kConvCh);
    silu(b.y, kConvCh, 1.0f, st);
    dbg(st, "gdn conv+silu");
    // L2 on q (16 heads x 128) and k (16 heads x 128): rsqrtf(ss + eps), no /128
    rms_streams(b.y, nullptr, b.y, kSsmState, 2 * kSsmGroups, kRmsEps, 1, st);
    dbg(st, "gdn qk l2");
    gemv_quant(w.ssm_beta.type, w.ssm_beta.p, b.mixed, b.beta_raw, kSsmHeads, kNEmbd, 0, st);
    gemv_quant(w.ssm_alpha.type, w.ssm_alpha.p, b.mixed, b.alpha_raw, kSsmHeads, kNEmbd, 0, st);
    gdn_ab_kernel<<<1, 64, 0, st>>>(b.beta_raw, b.alpha_raw, (const float*)w.ssm_dt.p,
                                    (const float*)w.ssm_a.p, b.beta, b.ab_gate, kSsmHeads);
    dbg(st, "gdn beta/alpha");
    gdn_step_kernel<<<kSsmHeads, kSsmState, 0, st>>>(b.y, b.y + kSsmQk, b.y + 2 * kSsmQk, b.beta,
                                                    b.ab_gate, s.ssm, b.o, kSsmHeads, kSsmGroups,
                                                    kSsmState);
    dbg(st, "gdn recurrence");
    gemv_quant(w.attn_gate.type, w.attn_gate.p, b.mixed, b.z, kSsmV, kNEmbd, 0, st);
    dbg(st, "gdn z gemv");
    gdn_norm_kernel<<<kSsmHeads, 128, 0, st>>>(b.o, b.z, (const float*)w.ssm_norm.p, b.y, kSsmHeads,
                                               kSsmState, kRmsEps);
    dbg(st, "gdn norm");
    gemv_quant(w.ssm_out.type, w.ssm_out.p, b.y, b.block_out, kNEmbd, kSsmV, 0, st);
    dbg(st, "gdn out gemv");
    (void)pos;
}

// ---------------------------------------------------------------- QSA layer
inline void qsa_block(const Bufs& b, const LayerDev& w, LayerState& s, int pos,
                      hipStream_t st = 0) {
    gemv_quant(w.attn_k.type, w.attn_k.p, b.mixed, b.y, kKvRot, kNEmbd, 0, st);
    dbg(st, "qsa k gemv");
    norm_rope_kernel<<<kKvHeads, 256, 0, st>>>(b.y, (const float*)w.attn_k_norm.p, kHeadDim, kNrot,
                                               pos, kRopeBase, kRmsEps);
    dbg(st, "qsa k norm+rope");
    gemv_quant(w.attn_v.type, w.attn_v.p, b.mixed, b.o, kKvRot, kNEmbd, 0, st);
    kv_append_kernel<<<4, 256, 0, st>>>(s.kc, s.vc, b.y, b.o, pos, kKvHeads, kHeadDim, kMaxPos);
    gemv_quant(w.attn_q.type, w.attn_q.p, b.mixed, b.qfull, kQRot, kNEmbd, 0, st);
    dbg(st, "qsa q gemv");
    qsa_split_q_gate_kernel<<<40, 256, 0, st>>>(b.qfull, b.qhead, b.qgate, kQHeads, kHeadDim);
    norm_rope_kernel<<<kQHeads, 256, 0, st>>>(b.qhead, (const float*)w.attn_q_norm.p, kHeadDim,
                                              kNrot, pos, kRopeBase, kRmsEps);
    dbg(st, "qsa q norm+rope");
    const size_t shbytes = (512 + kHeadDim) * sizeof(float);
    qsa_attn_kernel<<<kQHeads, kHeadDim, shbytes, st>>>(b.qhead, s.kc, s.vc, b.qgate, b.o, pos,
                                                        kKvHeads, kHeadDim, kMaxPos,
                                                        1.0f / sqrtf((float)kHeadDim));
    dbg(st, "qsa attention");
    gemv_quant(w.attn_output.type, w.attn_output.p, b.o, b.block_out, kNEmbd, kQHeads * kHeadDim,
               0, st);
    dbg(st, "qsa out gemv");
}

// ---------------------------------------------------------------- router + MoE
struct RoutePick {
    int ids[kTopK];
    float w[kTopK];
};

/// FP64 softmax over all 512 router logits, top-10 (ties to the lowest id), then renormalise by
/// max(sum_w, 2^-14) — layout.cpp / moe.cpp.
inline RoutePick route(const float* logits, int n) {
    std::vector<double> p(n);
    double mx = -1e300;
    for (int i = 0; i < n; ++i) mx = std::fmax(mx, (double)logits[i]);
    double sum = 0.0;
    for (int i = 0; i < n; ++i) {
        p[i] = std::exp((double)logits[i] - mx);
        sum += p[i];
    }
    for (int i = 0; i < n; ++i) p[i] /= sum;
    std::vector<int> idx(n);
    for (int i = 0; i < n; ++i) idx[i] = i;
    std::stable_sort(idx.begin(), idx.end(), [&](int a, int b) {
        if (p[a] != p[b]) return p[a] > p[b];
        return a < b;
    });
    RoutePick r{};
    double s = 0.0;
    for (int i = 0; i < kTopK; ++i) {
        r.ids[i] = idx[i];
        r.w[i] = (float)p[idx[i]];
        s += p[idx[i]];
    }
    const double den = std::fmax(s, 1.0 / 16384.0);
    for (int i = 0; i < kTopK; ++i) r.w[i] = (float)(p[r.ids[i]] / den);
    return r;
}

inline RoutePick moe_block(const Bufs& b, const LayerDev& w, const float* mixed,
                           hipStream_t st = 0) {
    gemv_quant(w.ffn_gate_inp.type, w.ffn_gate_inp.p, mixed, b.router, kExperts, kNEmbd, 0, st);
    dbg(st, "moe router gemv");
    std::vector<float> host(kExperts);
    hip_chk(hipMemcpyAsync(host.data(), b.router, kExperts * sizeof(float),
                           hipMemcpyDeviceToHost, st),
            "router D2H");
    hip_chk(hipStreamSynchronize(st), "router sync");
    const RoutePick pick = route(host.data(), kExperts);

    hip_chk(hipMemsetAsync(b.routed, 0, kNEmbd * sizeof(float), st), "routed zero");
    for (int i = 0; i < kTopK; ++i) {
        const int64_t off = w.ffn_gate_exps.expert_off(pick.ids[i]);
        gemv_quant(w.ffn_gate_exps.type, (const uint8_t*)w.ffn_gate_exps.p + off, mixed, b.h1, kFfn,
                   kNEmbd, 0, st);
        gemv_quant(w.ffn_up_exps.type, (const uint8_t*)w.ffn_up_exps.p + off, mixed, b.h2, kFfn,
                   kNEmbd, 0, st);
        silu_mul_kernel<<<3, 256, 0, st>>>(b.h1, b.h2, kFfn);
        gemv_quant(w.ffn_down_exps.type, (const uint8_t*)w.ffn_down_exps.p + off, b.h1, b.tmp,
                   kNEmbd, kFfn, 0, st);
        axpy_kernel<<<10, 256, 0, st>>>(b.routed, b.tmp, pick.w[i], kNEmbd);
    }
    dbg(st, "moe experts");
    // shared expert: silu(gate@x) * (up@x) -> down@h, gated by sigmoid(dot(x, gate_shexp))
    gemv_quant(w.ffn_gate_shexp.type, w.ffn_gate_shexp.p, mixed, b.h1, kFfn, kNEmbd, 0, st);
    gemv_quant(w.ffn_up_shexp.type, w.ffn_up_shexp.p, mixed, b.h2, kFfn, kNEmbd, 0, st);
    silu_mul_kernel<<<3, 256, 0, st>>>(b.h1, b.h2, kFfn);
    gemv_quant(w.ffn_down_shexp.type, w.ffn_down_shexp.p, b.h1, b.shared, kNEmbd, kFfn, 0, st);
    dbg(st, "moe shared down");
    dot1(w.ffn_gate_inp_shexp.type, w.ffn_gate_inp_shexp.p, mixed, b.sh_gate, kNEmbd, st);
    moe_combine_kernel<<<10, 256, 0, st>>>(b.routed, b.shared, b.sh_gate, kNEmbd);
    dbg(st, "moe combine");
    return pick;
}

}  // namespace q4x
}  // namespace gx
