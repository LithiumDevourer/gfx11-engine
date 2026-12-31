// §44.21 Phase 4A-4 STEP 1: MTP draft-layer pack loader.
//
// The pack `<mtp-pack-dir>` (docs/MTP_SPEC.md, commit 893078f) is
//   dense.bin        116,099,072 B   29 tensors described by 29-row dense.txt
//                                     name kind rows cols offset bytes
//   experts.bin      707,788,800 B   512 * 1,382,400 B  (S2 Q2_0 expert blobs)
//   draft_vocab.bin      425,196 B   106,299 int32 subset of the 248,320-wide vocab
//
// This header does three things and nothing else:
//   1. mmap those three files READ-ONLY (the pack is never written: the MTP pack directory
//      is input-only),
//   2. validate every row (name/kind/rows/cols/offset/bytes, contiguous, 256-B aligned,
//      exact file bounds) and every derived size, rejecting any unknown kind tag,
//   3. upload the tensors to VRAM: q8_0 / bf16 dense matrices through the existing
//      weight-lossless I8SoA repack (`gxi::i8soa_repack`, dm16 = 0), f32 norm gammas
//      raw, and this card's parity half of the 512 experts verbatim (S2 layout).
//
// Row/col convention in dense.txt: rows = output features (M), cols = input features (K),
// which is also the (M, K) order every gxi:: GEMV and tq8() take.
#pragma once

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace mtp {

namespace tp2 = gx::tp2;              // kernel-side types used by the draft layer
using gx::tp2::I8Mat;

// ---------------------------------------------------------------- exact pack facts
static constexpr int64_t kDenseFileBytes = 116099072;
static constexpr int64_t kExpertsFileBytes = 707788800;
static constexpr int64_t kDvocabFileBytes = 425196;
static constexpr int kExpertCount = 512;
static constexpr int64_t kExpertBlobBytes = 1382400;   // = 3 * 460800 (S2 Q2_0)
static constexpr int kDvocabCount = 106299;
static constexpr int kNumDenseRows = 29;
static constexpr int kGlobalVocab = 248320;

// S2 Q2_0 expert blob planes (see docs/MTP_SPEC.md §3).  Every expert is 1,382,400 B:
//   +0          819,200  interleaved gate/up codes: 1280 rows * 40 blocks * 16 B
//                        row 2r = gate row r, row 2r+1 = up row r (interleaved by
//                        output feature), 40 ten-byte... i.e. 40 16-B code blocks per row
//   +819,200    409,600  down codes: 2560 rows * 10 blocks * 16 B   (K = 640)
//   +1,228,800  102,400  interleaved gate/up fp16 scales: 1280 rows * 40 * 2 B
//   +1,331,200   51,200  down fp16 scales: 2560 rows * 10 * 2 B
// dequant: w = (code - 1) * d with code in {0..3}, one fp16 d per 64 values, 4 codes/byte.
static constexpr int64_t kS2InterCodes = 819200;
static constexpr int64_t kS2DownCodes = 409600;
static constexpr int64_t kS2InterScales = 1228800;
static constexpr int64_t kS2DownScales = 1331200;

// ---------------------------------------------------------------- dense.txt ground truth
struct WantRow {
    const char* name;
    const char* kind;
    int64_t rows;   // output features
    int64_t cols;   // input features
};

// The 29 rows, in file order.  Validated field by field: a renamed tensor, a different
// quantization or a different shape is a hard load error, never a silent guess.
static constexpr WantRow kWant[kNumDenseRows] = {
    {"fc_embedding.weight", "q8_0", 2560, 2560},
    {"fc_hidden.weight", "q8_0", 2560, 2560},
    {"hyper_connection_mixer.hc_norm.weight", "f32", 1, 10240},
    {"hyper_connection_mixer.input_mix_weight_down.weight", "bf16", 320, 10240},
    {"hyper_connection_mixer.input_mix_weight_up.weight", "bf16", 10240, 320},
    {"attn_hyper_connection.block_inject_weight.weight", "bf16", 4, 10240},
    {"attn_hyper_connection.hc_norm.weight", "f32", 1, 10240},
    {"attn_hyper_connection.input_mix_weight_down.weight", "bf16", 320, 10240},
    {"attn_hyper_connection.input_mix_weight_up.weight", "bf16", 10240, 320},
    {"mlp.gate.weight", "bf16", 512, 2560},
    {"mlp.shared_expert.down_proj.weight", "q8_0", 2560, 640},
    {"mlp.shared_expert.gate_proj.weight", "q8_0", 640, 2560},
    {"mlp.shared_expert.up_proj.weight", "q8_0", 640, 2560},
    {"mlp.shared_expert_gate.weight", "bf16", 1, 2560},
    {"mlp_hyper_connection.block_inject_weight.weight", "bf16", 4, 10240},
    {"mlp_hyper_connection.hc_norm.weight", "f32", 1, 10240},
    {"mlp_hyper_connection.input_mix_weight_down.weight", "bf16", 320, 10240},
    {"mlp_hyper_connection.input_mix_weight_up.weight", "bf16", 10240, 320},
    {"self_attn.indexer.index_qk_proj.weight", "q8_0", 640, 2560},
    {"self_attn.indexer.k_layernorm.weight", "f32", 1, 128},
    {"self_attn.indexer.q_layernorm.weight", "f32", 1, 128},
    {"self_attn.k_norm.weight", "f32", 1, 256},
    {"self_attn.k_proj.weight", "q8_0", 512, 2560},
    {"self_attn.o_proj.weight", "q8_0", 2560, 6144},
    {"self_attn.q_norm.weight", "f32", 1, 256},
    {"self_attn.q_proj.weight", "q8_0", 12288, 2560},
    {"self_attn.v_proj.weight", "q8_0", 512, 2560},
    {"pre_fc_norm_embedding.weight", "f32", 1, 2560},
    {"pre_fc_norm_hidden.weight", "f32", 1, 10240},
};

// Bytes implied by a (kind, rows, cols) triple, or -1 for an unknown kind tag.
static inline int64_t bytes_for(const char* kind, int64_t rows, int64_t cols) {
    if (!std::strcmp(kind, "q8_0")) return rows * ((cols + 31) / 32) * 34;  // 34 B / 32 values
    if (!std::strcmp(kind, "bf16")) return rows * cols * 2;
    if (!std::strcmp(kind, "f32")) return rows * cols * 4;
    return -1;
}

struct Row {
    std::string name, kind;
    int64_t rows = 0, cols = 0, off = 0, bytes = 0;
    const uint8_t* p = nullptr;   // dense.bin + off
};

struct Pack {
    std::string dir;
    std::vector<Row> rows;
    const uint8_t* dense = nullptr;
    const uint8_t* experts = nullptr;
    const int32_t* dvocab = nullptr;
    void* map[3] = {nullptr, nullptr, nullptr};
    size_t maplen[3] = {0, 0, 0};

    const Row* find(const char* nm) const {
        for (const Row& r : rows)
            if (r.name == nm) return &r;
        return nullptr;
    }
};

static inline void put_err(std::string* err, const std::string& s) {
    if (err) *err = s;
}

// mmap one file read-only and require its exact byte size.
static inline bool map_file(const std::string& path, int64_t want, void** base, size_t* len,
                            std::string* err) {
    const int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) { put_err(err, "mtp: open " + path + ": " + std::strerror(errno)); return false; }
    struct stat st{};
    if (::fstat(fd, &st) != 0) {
        put_err(err, "mtp: fstat " + path + ": " + std::strerror(errno));
        ::close(fd);
        return false;
    }
    if ((int64_t)st.st_size != want) {
        char b[256];
        std::snprintf(b, sizeof b, "mtp: %s is %lld B, spec says %lld B", path.c_str(),
                      (long long)st.st_size, (long long)want);
        put_err(err, b);
        ::close(fd);
        return false;
    }
    void* p = ::mmap(nullptr, (size_t)want, PROT_READ, MAP_PRIVATE, fd, 0);
    ::close(fd);
    if (p == MAP_FAILED) { put_err(err, "mtp: mmap " + path + ": " + std::strerror(errno)); return false; }
    *base = p;
    *len = (size_t)want;
    return true;
}

// Parse + validate dense.txt, then map the three binaries and validate the derived sizes.
static inline bool load(const std::string& dir, Pack& pk, std::string* err) {
    pk = Pack{};
    pk.dir = dir;
    const std::string dpath = dir + "/dense.txt";
    const int fd = ::open(dpath.c_str(), O_RDONLY);
    if (fd < 0) { put_err(err, "mtp: open " + dpath + ": " + std::strerror(errno)); return false; }
    std::string txt;
    {
        char buf[4096];
        ssize_t n;
        while ((n = ::read(fd, buf, sizeof buf)) > 0) txt.append(buf, (size_t)n);
        ::close(fd);
        if (n < 0) { put_err(err, "mtp: read dense.txt"); return false; }
    }
    // split into whitespace-separated lines of 6 fields
    size_t i = 0;
    while (i < txt.size()) {
        size_t j = txt.find('\n', i);
        if (j == std::string::npos) j = txt.size();
        std::string ln = txt.substr(i, j - i);
        i = j + 1;
        if (ln.empty() || ln[0] == '#') continue;
        char name[160] = {0}, kind[16] = {0};
        long long rows = 0, cols = 0, off = 0, bytes = 0;
        if (std::sscanf(ln.c_str(), "%159s %15s %lld %lld %lld %lld", name, kind, &rows, &cols,
                        &off, &bytes) != 6) {
            put_err(err, "mtp: dense.txt row is not `name kind rows cols offset bytes`: " + ln);
            return false;
        }
        Row r;
        r.name = name;
        r.kind = kind;
        r.rows = rows;
        r.cols = cols;
        r.off = off;
        r.bytes = bytes;
        pk.rows.push_back(r);
    }
    if ((int)pk.rows.size() != kNumDenseRows) {
        char b[160];
        std::snprintf(b, sizeof b, "mtp: dense.txt has %d rows, spec says %d", (int)pk.rows.size(),
                      kNumDenseRows);
        put_err(err, b);
        return false;
    }
    // Row-by-row: exact name/kind/shape in file order, byte count, contiguity, alignment.
    int64_t need = 0;
    for (int k = 0; k < kNumDenseRows; ++k) {
        const Row& r = pk.rows[(size_t)k];
        const WantRow& w = kWant[k];
        char b[512];
        if (r.name != w.name || r.kind != w.kind || r.rows != w.rows || r.cols != w.cols) {
            std::snprintf(b, sizeof b,
                          "mtp: dense.txt row %d is `%s %s %lld %lld`, spec says "
                          "`%s %s %lld %lld` -- refusing to guess",
                          k, r.name.c_str(), r.kind.c_str(), (long long)r.rows,
                          (long long)r.cols, w.name, w.kind, (long long)w.rows, (long long)w.cols);
            put_err(err, b);
            return false;
        }
        const int64_t want = bytes_for(w.kind, w.rows, w.cols);
        if (want < 0) { put_err(err, std::string("mtp: unknown kind tag `") + r.kind + "`"); return false; }
        if (r.bytes != want) {
            std::snprintf(b, sizeof b, "mtp: %s is %lld B, %s %lldx%lld implies %lld B",
                          r.name.c_str(), (long long)r.bytes, w.kind, (long long)w.rows,
                          (long long)w.cols, (long long)want);
            put_err(err, b);
            return false;
        }
        if (r.off != need) {
            std::snprintf(b, sizeof b, "mtp: %s offset %lld, contiguous layout needs %lld",
                          r.name.c_str(), (long long)r.off, (long long)need);
            put_err(err, b);
            return false;
        }
        if (r.off % 256 != 0) {
            std::snprintf(b, sizeof b, "mtp: %s offset %lld is not 256-B aligned", r.name.c_str(),
                          (long long)r.off);
            put_err(err, b);
            return false;
        }
        need = r.off + r.bytes;
    }
    if (need != kDenseFileBytes) {
        char b[192];
        std::snprintf(b, sizeof b, "mtp: dense rows cover %lld B, dense.bin holds %lld B",
                      (long long)need, (long long)kDenseFileBytes);
        put_err(err, b);
        return false;
    }
    // Files.
    if (!map_file(dir + "/dense.bin", kDenseFileBytes, &pk.map[0], &pk.maplen[0], err)) return false;
    if (!map_file(dir + "/experts.bin", kExpertsFileBytes, &pk.map[1], &pk.maplen[1], err)) return false;
    if (!map_file(dir + "/draft_vocab.bin", kDvocabFileBytes, &pk.map[2], &pk.maplen[2], err)) return false;
    pk.dense = (const uint8_t*)pk.map[0];
    pk.experts = (const uint8_t*)pk.map[1];
    pk.dvocab = (const int32_t*)pk.map[2];
    for (Row& r : pk.rows) r.p = pk.dense + r.off;
    // draft vocab: subset of [0, kGlobalVocab) mapping subset index -> global token id.  It is
    // NOT sorted (the packer emits a union of ascending runs: 0..40519, 248315..248319, then
    // 33253.. ascending), so only validate the range and reject duplicates.
    {
        static uint8_t seen[(kGlobalVocab + 7) / 8];
        std::memset(seen, 0, sizeof seen);
        for (int k = 0; k < kDvocabCount; ++k) {
            const int32_t v = pk.dvocab[k];
            if (v < 0 || v >= kGlobalVocab) {
                char b[160];
                std::snprintf(b, sizeof b, "mtp: draft_vocab[%d] = %d outside [0, %d)", k, (int)v,
                              kGlobalVocab);
                put_err(err, b);
                return false;
            }
            const uint8_t bit = (uint8_t)(1u << (v & 7));
            if (seen[v >> 3] & bit) {
                char b[160];
                std::snprintf(b, sizeof b, "mtp: draft_vocab[%d] = %d is a duplicate", k, (int)v);
                put_err(err, b);
                return false;
            }
            seen[v >> 3] |= bit;
        }
    }
    return true;
}

// ---------------------------------------------------------------- VRAM residency
// Resident MTP weights.  Both cards hold the full dense half (the draft layer is evaluated
// bit-identically on both so no per-projection peer exchange is needed); the 512 S2 expert
// blobs are split by the engine's parity convention: card r owns global ids with (id&1)==r,
// so local index k is global id 2k+r and the blob base is (id>>1)*1,382,400 B.
struct Dev {
    // dense matrices in the weight-lossless I8SoA form (dm16 = 0, Q8_1 activations)
    I8Mat fc_emb{}, fc_hid{}, k_proj{}, v_proj{}, q_proj{}, o_proj{};
    I8Mat sh_gate_proj{}, sh_up{}, sh_down{}, router{};
    const void* n_emb = nullptr;    // pre_fc_norm_embedding.weight  f32[2560]
    const void* n_hid = nullptr;    // pre_fc_norm_hidden.weight     f32[10240]
    const void* q_norm = nullptr;   // self_attn.q_norm.weight       f32[256]
    const void* k_norm = nullptr;   // self_attn.k_norm.weight       f32[256]
    // hyper-connection sites: 0 = attention, 1 = mlp, 2 = final mixer (no inject needed)
    const void* hc_norm[3] = {nullptr, nullptr, nullptr};
    const void* hc_down[3] = {nullptr, nullptr, nullptr};
    const void* hc_up[3] = {nullptr, nullptr, nullptr};
    const void* hc_inj[3] = {nullptr, nullptr, nullptr};
    const void* sh_gate_bf16 = nullptr;   // mlp.shared_expert_gate.weight bf16[2560]
    // routed experts: this card's 256 blobs, verbatim S2
    uint8_t* exps = nullptr;
    // Args.lay table: [0] attn HC site, [1] mlp HC site, [2] mixer site, [3] MoE/router site
    tp2::LayerAddr* lay_h = nullptr;
    tp2::LayerAddr* lay_d = nullptr;
    // scratch (see mtp_forward.hip for the sizes)
    float *emb = nullptr, *e2 = nullptr, *h2 = nullptr, *R = nullptr, *xn = nullptr;
    float *lo = nullptr, *gate = nullptr, *gated = nullptr, *mixed = nullptr, *inject = nullptr;
    float *rs = nullptr, *qfull = nullptr, *qcur = nullptr, *attn32 = nullptr, *bo = nullptr;
    float *y = nullptr, *sh_h = nullptr, *sh_out = nullptr, *sh_gate = nullptr, *routed = nullptr;
    float *rlogits = nullptr, *logits = nullptr, *kvk = nullptr, *kvv = nullptr, *hscan = nullptr;
    float* hbuf = nullptr;   // [kTopK][kFfn] routed-expert hidden rows
    float* hfold = nullptr;  // pinned host landing pad for the 12-byte scan result
    int32_t *router_ids = nullptr, *local_e = nullptr;
    float *router_w = nullptr, *lw = nullptr;
    int* n_local = nullptr;
    // --- forward-pass state (mtp_forward.hip) ---
    __half* kc = nullptr;        // MTP QSA cache, k: [kNKV][kMaxCells][kHD]
    __half* vc = nullptr;        // MTP QSA cache, v: same shape
    int32_t* dvocab_d = nullptr; // device copy of the 106,299-entry draft vocab (index -> global id)
    int32_t* dv_gid = nullptr;   // this card's subset: global ids inside its head half
    int32_t* dv_idx = nullptr;   // this card's subset: their subset indices (argmax tie-break order)
    int dv_n = 0;                // how many entries this card scans
    int rowbase = 0;             // this card's first global head row (= rank * kHeadRowsLoc)
    int hscan_i = 0;             // (host mirror of the scan argmax index)
    int* harg = nullptr;         // device slot for the scan argmax (dvocab index)
    size_t vram = 0;
    tp2::Args P{};   // kernels that take Args read these pointers
};

static inline bool up_blob(const void* src, size_t bytes, void** dst, std::string* err);

// Upload the draft-vocab table and pick this card's slice of it.  The head rows live in
// [rank*kHeadRowsLoc, (rank+1)*kHeadRowsLoc) on each card, but dvocab is not sorted, so a card's
// entries are NOT one contiguous range: compact them into (global id, subset index) pairs so a
// single block scans exactly the ids whose logits this card owns.
static inline bool upload_dvocab(const Pack& pk, int rank, Dev& d, std::string* err) {
    if (!up_blob(pk.dvocab, (size_t)kDvocabFileBytes, (void**)&d.dvocab_d, err)) return false;
    const int64_t base = (int64_t)rank * (kGlobalVocab / 2);
    const int64_t hi = base + kGlobalVocab / 2;
    std::vector<int32_t> gid, idx;
    gid.reserve((size_t)kDvocabCount / 2);
    idx.reserve((size_t)kDvocabCount / 2);
    for (int i = 0; i < kDvocabCount; ++i) {
        const int64_t v = pk.dvocab[i];
        if (v >= base && v < hi) {
            gid.push_back((int32_t)v);
            idx.push_back((int32_t)i);
        }
    }
    if (gid.empty()) {
        put_err(err, "mtp: draft vocab has no entry in this card's head half");
        return false;
    }
    const size_t bytes = gid.size() * sizeof(int32_t);
    if (!up_blob(gid.data(), bytes, (void**)&d.dv_gid, err)) return false;
    if (!up_blob(idx.data(), bytes, (void**)&d.dv_idx, err)) return false;
    d.dv_n = (int)gid.size();
    d.rowbase = (int)base;
    d.vram += 2 * bytes;
    return true;
}

// Upload one host blob to a fresh device allocation.
static inline bool up_blob(const void* src, size_t bytes, void** dst, std::string* err) {
    if (bytes == 0) return true;
    void* p = nullptr;
    const hipError_t e = hipMalloc(&p, bytes);
    if (e != hipSuccess) {
        char b[192];
        std::snprintf(b, sizeof b, "mtp: hipMalloc %zu B: %s", bytes, hipGetErrorString(e));
        put_err(err, b);
        return false;
    }
    if (hipMemcpy(p, src, bytes, hipMemcpyHostToDevice) != hipSuccess) {
        put_err(err, "mtp: H2D copy failed");
        return false;
    }
    *dst = p;
    return true;
}

// Repack a dense.txt row into I8SoA (q8_0 -> exact int8 codes; bf16 -> Q8_0 codes) and
// upload.  f32 rows are uploaded raw (norm gammas: bit-exact by construction).
static inline bool up_dense_row(const Pack& pk, const char* name, I8Mat* out, const void** raw,
                                std::string* err) {
    const Row* r = pk.find(name);
    if (!r) { put_err(err, std::string("mtp: dense row `") + name + "` missing"); return false; }
    const int64_t K = r->cols, M = r->rows;
    if (out) {
        std::vector<uint8_t> blob;
        const uint32_t ty = (r->kind == "q8_0") ? gx::kT_Q8_0 : gx::kT_BF16;
        if (r->kind != "q8_0" && r->kind != "bf16") {
            put_err(err, std::string("mtp: ") + name + " is not a repackable kind");
            return false;
        }
        std::string ierr;
        if (!gxi::i8soa_repack(r->p, ty, K, M, nullptr, blob, 0, &ierr)) {
            put_err(err, std::string("mtp: i8soa repack ") + name + ": " + ierr);
            return false;
        }
        void* d = nullptr;
        if (!up_blob(blob.data(), blob.size(), &d, err)) return false;
        out->q = (const int8_t*)d;
        out->dm = (const float2*)((const uint8_t*)d + gxi::i8soa_codes_bytes(M, K));
        out->dm16 = 0;
        out->pad_ = 0;
        return true;
    }
    // Raw upload: an f32 gamma, or a bf16 matrix the native kernels read directly
    // (k_hc_down/k_hc_up take bf16 rows, k_hc_inject and k_sh_gate take bf16 too).
    if (r->kind != "f32" && r->kind != "bf16") {
        put_err(err, std::string("mtp: ") + name + " is neither f32 nor bf16");
        return false;
    }
    void* d = nullptr;
    if (!up_blob(r->p, (size_t)r->bytes, &d, err)) return false;
    *raw = d;
    return true;
}

// Upload the dense half (identical on both cards) into `d`.
static inline bool upload_dense(const Pack& pk, Dev& d, std::string* err) {
    if (!up_dense_row(pk, "fc_embedding.weight", &d.fc_emb, nullptr, err)) return false;
    if (!up_dense_row(pk, "fc_hidden.weight", &d.fc_hid, nullptr, err)) return false;
    if (!up_dense_row(pk, "self_attn.q_proj.weight", &d.q_proj, nullptr, err)) return false;
    if (!up_dense_row(pk, "self_attn.k_proj.weight", &d.k_proj, nullptr, err)) return false;
    if (!up_dense_row(pk, "self_attn.v_proj.weight", &d.v_proj, nullptr, err)) return false;
    if (!up_dense_row(pk, "self_attn.o_proj.weight", &d.o_proj, nullptr, err)) return false;
    if (!up_dense_row(pk, "mlp.shared_expert.gate_proj.weight", &d.sh_gate_proj, nullptr, err)) return false;
    if (!up_dense_row(pk, "mlp.shared_expert.up_proj.weight", &d.sh_up, nullptr, err)) return false;
    if (!up_dense_row(pk, "mlp.shared_expert.down_proj.weight", &d.sh_down, nullptr, err)) return false;
    if (!up_dense_row(pk, "mlp.gate.weight", &d.router, nullptr, err)) return false;
    if (!up_dense_row(pk, "pre_fc_norm_embedding.weight", nullptr, &d.n_emb, err)) return false;
    if (!up_dense_row(pk, "pre_fc_norm_hidden.weight", nullptr, &d.n_hid, err)) return false;
    if (!up_dense_row(pk, "self_attn.q_norm.weight", nullptr, &d.q_norm, err)) return false;
    if (!up_dense_row(pk, "self_attn.k_norm.weight", nullptr, &d.k_norm, err)) return false;
    // hyper-connection sites (bf16 mats read by the native k_hc_down / k_hc_up, f32 gammas)
    if (!up_dense_row(pk, "attn_hyper_connection.hc_norm.weight", nullptr, &d.hc_norm[0], err)) return false;
    if (!up_dense_row(pk, "attn_hyper_connection.input_mix_weight_down.weight", nullptr, &d.hc_down[0], err)) return false;
    if (!up_dense_row(pk, "attn_hyper_connection.input_mix_weight_up.weight", nullptr, &d.hc_up[0], err)) return false;
    if (!up_dense_row(pk, "attn_hyper_connection.block_inject_weight.weight", nullptr, &d.hc_inj[0], err)) return false;
    if (!up_dense_row(pk, "mlp_hyper_connection.hc_norm.weight", nullptr, &d.hc_norm[1], err)) return false;
    if (!up_dense_row(pk, "mlp_hyper_connection.input_mix_weight_down.weight", nullptr, &d.hc_down[1], err)) return false;
    if (!up_dense_row(pk, "mlp_hyper_connection.input_mix_weight_up.weight", nullptr, &d.hc_up[1], err)) return false;
    if (!up_dense_row(pk, "mlp_hyper_connection.block_inject_weight.weight", nullptr, &d.hc_inj[1], err)) return false;
    if (!up_dense_row(pk, "hyper_connection_mixer.hc_norm.weight", nullptr, &d.hc_norm[2], err)) return false;
    if (!up_dense_row(pk, "hyper_connection_mixer.input_mix_weight_down.weight", nullptr, &d.hc_down[2], err)) return false;
    if (!up_dense_row(pk, "hyper_connection_mixer.input_mix_weight_up.weight", nullptr, &d.hc_up[2], err)) return false;
    d.hc_inj[2] = d.hc_inj[0];   // the mixer has no inject: k_hc_tail needs a readable row, its
                                 // result is never used (the mixer output is P.mixed)
    if (!up_dense_row(pk, "mlp.shared_expert_gate.weight", nullptr, &d.sh_gate_bf16, err)) return false;
    return true;
}

// Upload this card's parity half of the 512 S2 expert blobs (verbatim, layout untouched).
static inline bool upload_experts(const Pack& pk, int rank, Dev& d, std::string* err) {
    const int local = kExpertCount / 2;
    const size_t bytes = (size_t)local * (size_t)kExpertBlobBytes;
    void* p = nullptr;
    const hipError_t e = hipMalloc(&p, bytes);
    if (e != hipSuccess) {
        char b[192];
        std::snprintf(b, sizeof b, "mtp: hipMalloc experts %zu B: %s", bytes, hipGetErrorString(e));
        put_err(err, b);
        return false;
    }
    d.exps = (uint8_t*)p;
    for (int k = 0; k < local; ++k) {
        const int gid = 2 * k + rank;   // (gid & 1) == rank
        const uint8_t* src = pk.experts + (size_t)gid * (size_t)kExpertBlobBytes;
        if (hipMemcpy(d.exps + (size_t)k * (size_t)kExpertBlobBytes, src,
                      (size_t)kExpertBlobBytes, hipMemcpyHostToDevice) != hipSuccess) {
            put_err(err, "mtp: expert H2D copy failed");
            return false;
        }
    }
    return true;
}

// Non-finite scan over the whole pack (host side, mmap'd bytes).  bf16/f32 tensors are
// interpreted numerically; q8_0 blocks are checked through their fp16 scale + codes and
// every expert blob through its fp16 scales (a NaN/Inf can only come from a scale, or from
// an f32/bf16 element).  Returns the number of non-finite values found.
static inline bool fin16(uint16_t h) {
    return ((h & 0x7C00u) == 0x7C00u);
}
static inline int scan_nonfinite(const Pack& pk, std::string* detail) {
    int bad = 0;
    for (const Row& r : pk.rows) {
        int n = 0;
        if (r.kind == "f32") {
            const float* v = (const float*)r.p;
            for (int64_t i = 0; i < r.rows * r.cols; ++i)
                if (!std::isfinite(v[i])) ++n;
        } else if (r.kind == "bf16") {
            const uint16_t* v = (const uint16_t*)r.p;
            for (int64_t i = 0; i < r.rows * r.cols; ++i)
                if (fin16(v[i])) ++n;
        } else if (r.kind == "q8_0") {
            const int64_t nb = r.bytes / 34;
            for (int64_t i = 0; i < nb; ++i)
                if (fin16(((const uint16_t*)r.p)[i * 17])) ++n;
        }
        if (n && detail) { *detail += r.name + "=" + std::to_string(n) + " "; }
        bad += n;
    }
    // experts: 4 fp16 scale planes per blob
    {
        int n = 0;
        for (int k = 0; k < kExpertCount; ++k) {
            const uint8_t* b = pk.experts + (size_t)k * (size_t)kExpertBlobBytes;
            const uint16_t* s1 = (const uint16_t*)(b + kS2InterScales);
            const uint16_t* s2 = (const uint16_t*)(b + kS2DownScales);
            for (int i = 0; i < 51200; ++i) if (fin16(s1[i])) ++n;
            for (int i = 0; i < 25600; ++i) if (fin16(s2[i])) ++n;
        }
        if (n && detail) *detail += "experts=" + std::to_string(n) + " ";
        bad += n;
    }
    return bad;
}

// v0.6.0 NemoChonk `blk.40` Native GGUF MTP Loader (`29` tensors, single-stream residual, NO `hc_*`).
// Validates `drafter_vocab_compatible(mtp_vocab)` before enabling speculative depth <= 3 (`T = 4` verify).
static inline bool load_mtp_gguf_nemochonk(const gx::tp2::ShardSet& ss, int rank,
                                           int target_vocab, gx::tp2::LayerBlob& out_blob,
                                           std::string& err) {
    if (ss.n <= 0 || ss.s[0] == nullptr) {
        err = "load_mtp_gguf_nemochonk: empty shard set";
        return false;
    }
    const auto& gf = ss.s[0]->gguf();
    const int64_t mtp_vocab = gf.get_i64("nemochonk.vocab_size", target_vocab);
    gx::nemochonk::NemoChonkRuntimeConfig rcfg{};
    rcfg.n_vocab = target_vocab;
    if (!rcfg.drafter_vocab_compatible((int)mtp_vocab)) {
        err = "load_mtp_gguf_nemochonk: drafter vocab mismatch";
        return false;
    }
    return gx::tp2::load_nemochonk_layer(ss, gx::nemochonk::kMtpBlockIndex, rank, out_blob, err,
                                         /*is_mtp=*/true);
}

}  // namespace mtp
