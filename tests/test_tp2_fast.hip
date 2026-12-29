// ??44.5 Phase 2B gate harness: real-weight dual-gfx1100 TP2 decode.
//
//   Gate A  un-captured TP2 oracle parity (moein taps, r_all, logits, greedy chain)
//   Gate B  captured HIP-graph parity (bit-identical token ids)
//   Gate C  real-weight pure T=1 speed (short + 4096-token context) + phase breakdown
//
// usage: test_tp2_fast [--layers N] [--tokens N] [--no-gate-a] [--no-gate-c]
#include <hip/hip_runtime.h>

#include <dirent.h>
#include <sys/resource.h>
#include <unistd.h>
#include <fcntl.h>       // 45.8b: POSIX_FADV_DONTNEED in the sequential pool loader
#include <limits.h>
#include <sys/mman.h>
#include <sys/statfs.h>
#include <sys/statvfs.h>
#include <sys/sysmacros.h>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <memory>
#include <string>
#include <vector>
#include <atomic>   // §45.2 cpu_moe_avx512.hpp worker pool
#include <condition_variable>
#include <mutex>
#include <thread>
#include <ctime>

#include "common/quant_all.hpp"
#include "common/ple_cache.hpp"
#include "prefill/ple_iouring.hpp"
#include "loader/tp2_q2_loader.hpp"
#include "core/own_dispatch_s50.hpp"
#include "serve/nvme_transport.hpp"
#include "serve/ostinato_makespan_router.hpp"
#include "kernels/tp2_forward.hip"
#include "kernels/tp2_batch.hip"   // Â§44.18 Phase 4A-1: batched verify-window kernels
#include "mtp/mtp_loader.hpp"      // Â§44.21 Phase 4A-4: MTP draft-layer pack (mmap + I8SoA upload)
#include "mtp/dice_prng.hpp"       // §47.5 Wave D3B: DICE synchronized-PRNG Gumbel-max

using namespace gx;
using namespace gx::tp2;

static int g_fail = 0;
static unsigned* g_flag_base = nullptr;  // pinned [2][kArRing]: flags ride host memory
static float* g_inbox_base = nullptr;      // pinned ring for card 0
static float* g_inbox_peer_base = nullptr; // pinned ring for card 1 (dev 1 current at alloc)
static unsigned* g_flag_peer_base = nullptr;
static float* g_binbox_base = nullptr;      // Â§44.19: batched AR ring (pinned, per device)
static float* g_binbox_peer_base = nullptr;
static unsigned* g_bflag_base = nullptr;
static unsigned* g_bflag_peer_base = nullptr;
static float* g_vring[2] = {nullptr, nullptr};   // 44.14: own-VRAM inbox rings
static float* g_bvring[2] = {nullptr, nullptr};  // Â§44.31: own-VRAM batched (T>1) inbox rings
static int g_ar_arena = 1;                       // 1 = own VRAM, 0 = pinned host
static float* g_am_val = nullptr;   // pinned [2], shared by both cards
static int* g_am_idx = nullptr;     // pinned [2], shared by both cards
static int g_nlayers = gx::ActiveSpec::kLayers;
static int g_hc_quant = 0;   // --hc-quant: 0 bf16 (native), 4 = Q4_0 SoA, 8 = Q8_0 SoA
static int g_fast_q4 = 0;    // Â§44.9 --gdn-q4 (bit0) / --qsa-q4 (bit1): Q4_0 SoA dense path
static unsigned long long* g_ar_prof[2] = {nullptr, nullptr};
static int g_i8soa = 0;      // 44.11 --mode sdot4: dense (+HC) from I8SoA blobs
static std::string g_eval_file;   // Â§44.9 --eval-file: <tag>|<ids> per line
static std::string g_eval_out;    // Â§44.9 --eval-out:  <tag>|<gens> per line
static int g_eval_gen = 12;       // Â§44.9 --eval-gen: greedy tokens per case
static int g_ctx_tokens = 4096;   // --ctx: long-context Gate C depth (<= kMaxPos-1)
// 44.36 4C: GX_TYPE_DUMP=L0|all, and report the TRUE native byte count.
static inline bool gx_type_dump_this(int L) {
    const char* td = std::getenv("GX_TYPE_DUMP");
    if (!td) return false;
    return L == 0 || std::strcmp(td, "all") == 0;
}
// 44.36: teacher-forced full-vocab logits dump for the exact-scale KL check (Part 2).
static std::string g_kl_dump;     // --kl-dump <path>: write N rows of 248320 f32 logits
static int g_kl_tokens = 2048;    // --kl-tokens <N>
static std::string g_kl_meta;     // metadata shard used to (re)build the fixed corpus ids
// Â§44.22 Phase 4B-1: int8 two-tier KV (opt-in; the fp16 path is untouched when these stay 0).
static int g_kv_i8 = 0;           // --kv fp16|int8|nvfp4 (2 = NVFP4 E2M1+UE4M3 G=16, 35B only)
static int g_gdn_i8 = 0;          // --gdn-i8 / GX_GDN_I8=1: Wave 4D StateQuant INT8 g16 + BDR
static int g_max_ctx = 0;         // --max-context N (0 = kMaxPos)
static int g_kv_res = 0;          // --kv-resident R (0 = Stage 6 auto-sized pure-VRAM with expert-floor guard)
// 44.57 Phase 4B-2 + §52.2 + Stage 6 Wave 6.1: KV auto-sizing, unpaged Tier-2 DRAM fast path, & 3-tier pager.
static std::string g_kv_nvme_tier;              // --kv-auto / --kv-nvme-tier DIR (write-back VRAM->DRAM->NVMe)
static bool g_kv_dram_only = false;             // §52.2: --kv-dram-only (0 SSD wear, no NVMe scratch dir)
static int g_kv_dram_mib = 1024;                // --kv-dram-mib M (per card; auto-sized when omitted)
static bool g_kv_dram_mib_explicit = false;     // true when --kv-dram-mib explicitly passed
static uint64_t g_kv_auto_dram_cap_card = 0;    // §52.2: safe per-card DRAM auto cap from MemAvailable
static bool g_kv_plan_done = false;             // Stage 6 Wave 6.1: symmetric rank-0/rank-1 KV placement lock
static int g_kv_plan_max = 0;
static int g_kv_plan_res = 0;
static bool g_kv_plan_use_pager = false;
static uint64_t g_kv_ram_cache_bytes = 0;       // §52.2: --kv-ram-cache-gib / --kv-ram-cache-mib
static bool g_cpu_moe_skip_core0 = false;       // §52.2: --cpu-moe-skip-core0
// CardPager owns a std::thread, so it is non-copyable: hold pointers, allocate lazily per rank.
static gxt3::CardPager* g_kv_pager[2] = {nullptr, nullptr};
static void (*g_nvme_on_reset_cb)() = nullptr;
// Â§44.22: the mapped-host KV tier is allocated with hipHostMalloc(Mapped); the kernels need the
// device alias from hipHostGetDevicePointer while host memsets need the host base.
static void* g_kv_host[2][4] = {{nullptr, nullptr, nullptr, nullptr},
                               {nullptr, nullptr, nullptr, nullptr}};
static void kv_host_zero_impl(int rank, int kv_max, int kv_res) {
    if (rank < 0 || rank > 1 || !g_kv_host[rank][0]) return;
    const size_t kcs = gx::tp2::kv_code_stride(g_kv_i8);
    const size_t ksh = gx::tp2::kv_sc_halves(g_kv_i8);
    const size_t hb = (size_t)gx::tp2::kQsaSlots * (size_t)(kv_max - kv_res) * gx::tp2::kLocKvHeads * kcs;
    const size_t hs = (size_t)gx::tp2::kQsaSlots * (size_t)(kv_max - kv_res) * gx::tp2::kLocKvHeads * ksh * 2u;
    std::memset(g_kv_host[rank][0], 0, hb);
    std::memset(g_kv_host[rank][1], 0, hb);
    std::memset(g_kv_host[rank][2], 0, hs);
    std::memset(g_kv_host[rank][3], 0, hs);
}
static int g_idx_on = 0;          // --qsa-indexer 1|0: exact block-4 ReLU top-2051 sparse QSA
// Â§44.21 Phase 4A-4: MTP draft layer + greedy speculative decoding.
static const char* g_mtp_dir = nullptr;   // --mtp DIR: rt/ pack (dense.bin, experts.bin, draft_vocab.bin)
static const char* g_df2_path = nullptr;  // --dflash2 PATH: DFlash-2 .gguf or .safetensors drafter
static bool g_mtp_selftest = false;       // --mtp-selftest: standalone unit gate, then exit path
static int g_spec = 0;                    // --spec K: draft depth per window (0 = pure T=1 decode)
static int g_mtp_parity = 0;              // --mtp-parity N: greedy vs speculative diff gate over --eval-file
static float g_spec_min_p = 0.5f;         // --spec-min-p P: stop drafting below this probability
static int g_prefill_chunk = 0;  // --prefill-chunk N: chunked prefill width (0/1 = historical per-token loop)
static int g_prefill_bench = 0;  // --prefill-bench N: time one prefill of N ids, print the row, exit
static int g_prefill_parity = 0; // --prefill-parity N: per-token vs chunked prefill parity gate on N ids
static int g_prefill_gemm_test = 0;  // Â§44.24: rocBLAS bf16 GEMM smoke-test repetitions
static int g_pf_stage_test = 0;      // Â§44.26: per-stage chunk-vs-shipped gate
static int g_pf_shexp_test = 0;      // Â§44.25: shared-expert chunk stage gate (reps)
// Â§44.15: real-weight bring-up.  --pack iq3xxs selects the UD-IQ3_XXS checkpoint (IQ2_S gate/up,
// IQ4_NL down) and keeps the routed experts NATIVE -- no repack -- so they can stream.
// Â§44.17: --pack iq3s (2 shards) and --pack v31 (4 shards, v3.1 UD-Q3_K_XL production quant).
// `g_pack_iq3` doubles as the cross-quantization flag: the oracle taps are always Q2_0, so every
// non-Q2_0 pack is compared across quantizations (xo gates in Gate A/B).
static int g_pack_id = 0;          // 0 = Q2_0 (in-tree pack), 1 = iq3xxs, 2 = iq3s, 3 = v31
static int g_pack_iq3 = 0;
static int g_adapt_every = 32;     // --adapt-every N: resident swapper period (0 = static, A/B hook)
static bool g_adapt_every_set = false; // true iff --adapt-every explicitly supplied on CLI
static int g_adapt_swaps = 16;     // --adapt-swaps: expert exchanges per adapt step, PER GPU (x2 = 32/step overall)
static int g_res_mib = -1;         // --expert-reserve: MiB left free for dense + scratch (-1 = 640)
static bool g_no_oracle = false;   // --no-oracle: checkpoint has no Q2_0 oracle taps
static bool g_dbg = false;
static int g_bt = 0;              // --bt T: batched verify-window width (0 = T=1 only)
static int g_max_batch = 1;       // §54 (v0.2.1): --max-batch B (1..8, default 1 = zero overhead)
static bool g_batch_selftest = false;  // §54 (v0.2.1): --batch-selftest (B=4 DIFF=0 + scaling)
static int g_prefill_batch_chunk = 512; // §54 (v0.2.1): chunked-prefill interleave width (512..1024)
static bool g_bt_only = false;    // --batch-only: run the batched parity/timing test and exit
static int g_bt_fill = 5;         // --bt-fill N: T=1 prefill depth before the batch window
static bool g_bt_dbg = false;      // --bt-dbg: print the batched-GEMV self-test
static int g_bt_accept = -1;       // --bt-accept A: rollback test with exactly A accepted tokens
static int g_bt_diag_a = -1;       // --bt-rb-diag A: dump the state after window+rollback(A)
static bool g_treewy = false;      // --treewy: §47.7 Wave D4A TreeWY top-2 micro-tree verify
static bool g_bt_tree = false;     // --bt-tree: 0-ULP comb-tree parity + graph + rollback self-test
static int  g_burst_cli = -1;      // Stage 4 (v0.2.0): --burst/--burst-exact (1) / --no-burst (0) / -1 = env default (OFF unless GX_BURST_EXACT=1)
static bool g_bt_burst = false;    // --bt-burst: Stage 4 0-ULP exact burst (T=16..128) parity + timing gate
static bool g_bt_graph = false;    // --bt-graph: captured dual-GPU graph vs eager
static std::vector<int> g_bt_multi;  // --bt-multi 2,4,5,6: every width in ONE process
static int g_bt_reps = 0;             // Â§44.19: --bt-reps N consecutive windows
static bool g_bt_all = false;      // --bt-all: parity + graph + rollback sweep
static int g_bt_extra = 8;         // --bt-extra N: greedy continuation after the rollback
static bool g_stage = false;   // --stage: op-level L0 per-stage taps
static bool g_stage_only = false;  // --stage-only: exit after the stage diag
static void gate(bool ok, const char* what, const std::string& detail) {
    std::printf("  [%s] %-46s %s\n", ok ? "PASS" : "FAIL", what, detail.c_str());
    if (!ok) ++g_fail;
}
#define GXH(x)                                                                 \
    do {                                                                       \
        hipError_t e_ = (x);                                                   \
        if (e_ != hipSuccess) {                                                \
            std::printf("HIP error %s at %s:%d\n", hipGetErrorString(e_),       \
                        __FILE__, __LINE__);                                   \
            std::exit(2);                                                      \
        }                                                                      \
    } while (0)

// ---------------------------------------------------------------- file helpers
static bool read_file(const std::string& path, std::vector<uint8_t>& out) {
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) return false;
    std::fseek(f, 0, SEEK_END);
    const long n = std::ftell(f);
    std::fseek(f, 0, SEEK_SET);
    out.resize((size_t)n);
    const bool ok = (n == 0) || (std::fread(out.data(), 1, (size_t)n, f) == (size_t)n);
    std::fclose(f);
    return ok;
}

static bool write_file(const std::string& path, const void* data, size_t bytes) {
    FILE* f = std::fopen(path.c_str(), "wb");
    if (!f) return false;
    const bool ok = std::fwrite(data, 1, bytes, f) == bytes;
    std::fclose(f);
    return ok;
}
struct Cmp { double cos = 0, maxabs = 0, l2a = 0, l2b = 0, rel_l2 = 0; };
static Cmp compare(const float* a, const float* b, int64_t n) {
    Cmp c;
    double dot = 0, na = 0, nb = 0, d2 = 0;
    for (int64_t i = 0; i < n; ++i) {
        const double x = a[i], y = b[i];
        dot += x * y; na += x * x; nb += y * y;
        const double d = x - y;
        if (std::fabs(d) > c.maxabs) c.maxabs = std::fabs(d);
        d2 += d * d;
    }
    c.l2a = std::sqrt(na); c.l2b = std::sqrt(nb);
    c.cos = (na > 0 && nb > 0) ? dot / std::sqrt(na * nb) : 0.0;
    c.rel_l2 = (nb > 0) ? std::sqrt(d2 / nb) : 0.0;
    return c;
}

struct MoeIn { std::vector<float> x; std::vector<int32_t> ids; };
static bool load_moein(const std::string& dir, int layer, MoeIn& m) {
    std::vector<uint8_t> raw;
    if (!read_file(dir + "/moein.bin.L" + std::to_string(layer), raw)) return false;
    if (raw.size() != 24u + 4u * kEmbd * 4u + 4u * 10u * 4u) return false;
    int64_t hdr[3];
    std::memcpy(hdr, raw.data(), 24);
    if (hdr[0] != 4 || hdr[1] != kEmbd || hdr[2] != 10) return false;
    m.x.resize((size_t)4 * kEmbd);
    std::memcpy(m.x.data(), raw.data() + 24, (size_t)4 * kEmbd * 4);
    m.ids.resize(40);
    std::memcpy(m.ids.data(), raw.data() + 24 + (size_t)4 * kEmbd * 4, 40 * 4);
    return true;
}

static bool load_r_all(const std::string& dir, std::vector<float>& out) {
    std::vector<uint8_t> raw;
    if (!read_file(dir + "/r_all.bin", raw)) return false;
    const size_t n = 4u * kD;
    if (raw.size() != n * 2u) return false;
    out.resize(n);
    const uint16_t* b = (const uint16_t*)raw.data();
    for (size_t i = 0; i < n; ++i) out[i] = gx::bf16_to_f32(b[i]);
    return true;
}

struct LogitRec { int T = 0, n_vocab = 0, record = 0; int64_t pos = 0; std::vector<float> x; };
static bool load_logits_tap(const std::string& dir, std::vector<LogitRec>& out) {
    std::vector<uint8_t> raw;
    if (!read_file(dir + "/logits_tap.bin", raw) &&
        !read_file(dir + "/r1/logits_tap.bin", raw) &&
        !read_file(dir + "/r3/logits_tap.bin", raw)) return false;
    size_t off = 0;
    while (off + 24 <= raw.size()) {
        LogitRec r;
        int32_t magic = 0;
        std::memcpy(&magic, raw.data() + off, 4);
        std::memcpy(&r.T, raw.data() + off + 4, 4);
        std::memcpy(&r.n_vocab, raw.data() + off + 8, 4);
        std::memcpy(&r.record, raw.data() + off + 12, 4);
        std::memcpy(&r.pos, raw.data() + off + 16, 8);
        if (magic != 0x53474F4C || r.n_vocab != kNVocab || r.T <= 0) break;
        const size_t n = (size_t)r.T * (size_t)r.n_vocab;
        if (off + 24 + n * 4 > raw.size()) break;
        r.x.resize(n);
        std::memcpy(r.x.data(), raw.data() + off + 24, n * 4);
        out.push_back(std::move(r));
        off += 24 + n * 4;
    }
    return !out.empty();
}

static int argmax(const float* x, int64_t n) {
    int best = 0;
    for (int64_t i = 1; i < n; ++i) if (x[i] > x[best]) best = (int)i;
    return best;
}
static std::vector<int> topk(const float* x, int64_t n, int k) {
    std::vector<int> idx((size_t)n);
    for (int64_t i = 0; i < n; ++i) idx[(size_t)i] = (int)i;
    std::partial_sort(idx.begin(), idx.begin() + k, idx.end(), [&](int a, int b) {
        return x[a] != x[b] ? x[a] > x[b] : a < b;
    });
    idx.resize((size_t)k);
    return idx;
}

// ---------------------------------------------------------------- per-card state
struct Card {
    int rank = 0;
    int dev = 0;
    std::vector<LayerBlob> lay;
    PleBlob ple;
    GlobalBlob g;
    std::vector<LayerAddr> lay_h;     // host mirror of the device LayerAddr array
    LayerAddr* lay_dev = nullptr;
    Args P{};
    float* conv_base = nullptr;
    float* ssm_base = nullptr;
    uint32_t* ssm_q8_base = nullptr;
    uint16_t* ssm_sc_base = nullptr;
    hipGraphExec_t exec = nullptr;
    hipGraph_t graph = nullptr;
    BatchSpace bs;   // Â§44.18: T-deep per-token activation set for the batched verify pass
    gx_bp4::Bp4LmHead bp4;  // Wave 7A.2: provably 0-ULP Q8_0 bit-plane greedy lm_head
    // §54 (v0.2.1): Multi-slot continuous-batching arena (allocated ONLY when g_max_batch > 1).
    gx::tp2::SlotDevState slots_h[gx::tp2::kMaxBatchSlots]{};
    gx::tp2::SlotDevState* slots_dev = nullptr;
    void* kv_host_slots[gx::tp2::kMaxBatchSlots][4] = {{nullptr}};
};

static void* up_raw(const std::vector<uint8_t>& v) {
    void* p = nullptr;
    if (v.empty()) return nullptr;
    GXH(hipMalloc(&p, v.size()));
    GXH(hipMemcpy(p, v.data(), v.size(), hipMemcpyHostToDevice));
    return p;
}

// 44.11: I8Mat view of an I8SoA host blob (codes, then the float2 (d,m) array inside it).
static I8Mat up_i8(const std::vector<uint8_t>& v, int dm16, int64_t M, int64_t K) {
    I8Mat m{};
    m.dm16 = dm16;
    if (v.empty()) return m;
    void* p = up_raw(v);
    m.q = (const int8_t*)p;
    if (dm16 == 7) {
        // Â§44.34 Q3KSoA: codes + scales are one uint4 stream, so dm is a non-null marker only.
        m.dm = (const float2*)p;
        return m;
    }
    m.dm = (const float2*)((const int8_t*)p + ((dm16 == 2 || (dm16 >= 4 && dm16 != 10))
                                                    ? gxi::compact_codes_bytes(M, K)
                                                    : gxi::i8soa_codes_bytes(M, K)));
    return m;
}
template <typename T>
static T* up_arr(size_t n, const char* what, bool pinned = false) {
    T* p = nullptr;
    if (pinned) {
        GXH(hipHostMalloc((void**)&p, n * sizeof(T),
                          hipHostMallocPortable | hipHostMallocMapped |
                              hipHostMallocCoherent));
    } else {
        GXH(hipMalloc((void**)&p, n * sizeof(T)));
        GXH(hipMemset(p, 0, n * sizeof(T)));
    }
    (void)what;
    return p;
}

// ---------------------------------------------------------------- engine
struct Engine {
    // Â§44.17: a checkpoint may be split over any number of GGUF files (v3.1 uses four, IQ3_S two);
    // `shards` is the ordered lookup list every load goes through.
    gx::Shard ss[8];
    tp2::ShardSet shards;
    Ref tok_emb{};
    uint64_t ple_off = 0;
    int ple_fd = -1;
    uint32_t ple_type = gx::kT_IQ4_NL;
    int ple_row_bytes = ple::kRowBytes;
    Card c[2];
    ple::HeadTable heads = ple::default_heads();
    std::vector<int64_t> hist;
    std::vector<float> emb_host;      // 10240 (4 broadcast copies)
    std::vector<uint8_t> ple_raw;     // 16 * 90
    std::vector<float> ple_emb;       // 2560
    hipStream_t st[2] = {nullptr, nullptr};
    std::unique_ptr<gx::OwnDispatch> od[2];
    // §54 (v0.2.1): Continuous-batching runtime state (max_batch==1 keeps legacy single-slot path untouched).
    int max_batch = 1;
    int bound_slot = 0;
    int dev_cur_pos = -1;
};

static inline void gx_prepare_graph(Engine& E, int r, hipGraphExec_t exec) {
    if (E.od[r] && exec) E.od[r]->prepare(exec);
}

static inline hipError_t gx_launch_graph(Engine& E, int r, hipGraphExec_t exec) {
    hipError_t e = hipSuccess;
    if (E.od[r] && E.od[r]->launch(exec, 0, e)) return e;
    return hipGraphLaunch(exec, E.st[r]);
}


// 44.11 --mode sdot4: universal weight-lossless I8SoA repack of every dense + shared projection.
// One format serves IQ4_XS / Q4_K / Q5_K / Q3_K / Q6_K / Q4_0 / Q5_0 / Q8_0 / Q2_0 with EXACT
// int8 codes (zero weight error) and bf16 via Q8_0 codes (the shipped --hc-quant 8 convention),
// so the decoder is a single v_dot4 GEMV.  The native blob is released right after its repack.
// 44.14 Step 3 switches (read once; the defaults are the measured winners)
static bool q2_compact() {
    static const bool on = (std::getenv("GX_Q2COMPACT") == nullptr);
    return on;
}
static bool iq4_native() {
    static const bool on = (std::getenv("GX_QKV_NATIVE") != nullptr);
    return on;
}

static bool repack_i8soa(LayerBlob& b, int L, std::string* err) {
    struct Rep { std::vector<uint8_t>* src; std::vector<uint8_t>* dst; int* dm; uint32_t ty;
                 int64_t K; int64_t M; const char* nm; };
    Rep reps[] = {
        {&b.qkv, &b.qkv8, &b.dm_qkv, b.t_qkv, kEmbd, kGdnQkvLoc, "attn_qkv"},
        {&b.agate, &b.agate8, &b.dm_agate, b.t_agate, kEmbd, kGdnGateLoc, "attn_gate"},
        {&b.ssm_out, &b.ssmout8, &b.dm_ssmout, b.t_ssmout, kGdnGateLoc, kEmbd, "ssm_out"},
        {&b.qg, &b.qg8, &b.dm_qg, b.t_qg, kEmbd, kQsaQLoc, "attn_q"},
        {&b.k, &b.k8, &b.dm_k, b.t_k, kEmbd, (int64_t)gx::tp2::kLocKvHeads * kHeadDim, "attn_k"},
        {&b.v, &b.v8, &b.dm_v, b.t_v, kEmbd, (int64_t)gx::tp2::kLocKvHeads * kHeadDim, "attn_v"},
        {&b.aout, &b.aout8, &b.dm_aout, b.t_aout, kQsaOutKLoc, kEmbd, "attn_output"},
        {&b.sh_gate, &b.shg8, &b.dm_shg, b.t_shg, kEmbd, kFfn, "ffn_gate_shexp"},
        {&b.sh_up, &b.shu8, &b.dm_shu, b.t_shu, kEmbd, kFfn, "ffn_up_shexp"},
        {&b.sh_down, &b.shd8, &b.dm_shd, b.t_shd, kFfn, kEmbd, "ffn_down_shexp"},
        // 44.12: the router 512x2560 bf16 matrix (read once per layer, 2.6 MB) in the
        // lossless Q8_0 I8SoA form -- halves the bytes AND drops the fused router's two
        // grid barriers (k_router_fused measured 27.4 us/node, ~15 of it barrier skew).
        {&b.router, &b.router8, &b.dm_router, gx::kT_BF16, kEmbd, kExperts, "ffn_gate_inp"},
        // Â§44.22 Phase 4B-1: the QSA indexer projections (QSA layers only; empty elsewhere).
        {&b.idxq, &b.idxq8, &b.dm_idxq, b.t_idxq, kEmbd, 512, "indexer.q_proj"},
        {&b.idxk, &b.idxk8, &b.dm_idxk, b.t_idxk, kEmbd, 128, "indexer.k_proj"},
    };
    for (const Rep& r : reps) {
        if (r.src->empty()) continue;   // layer-type specific (GDN vs QSA), or already Q4_0
        // 44.14 Step 3.1 A/B: keep the NATIVE IQ4_XS blob for attn_qkv and let tq() decode it in
        // place (0.53 B/w vs I8SoA's 1.25 B/w, at the cost of a per-element LUT).
        if (r.ty == gx::kT_IQ4_XS && iq4_native() && std::strcmp(r.nm, "attn_qkv") == 0) {
            *r.dm = 0;
            continue;
        }
        // 44.14 Step 3.2: Q2_0 -> compact 2-bit Q2SoA (0.28125 B/w, 4.44x smaller than I8SoA).
        if (r.ty == gx::kT_Q2_0 && q2_compact()) {
            if (!gxf::q2soa_repack(r.src->data(), r.ty, r.K, r.M, *r.dst, err)) {
                if (err && err->empty()) *err = std::string("q2soa repack: ") + r.nm;
                return false;
            }
            *r.dm = 3;
            r.src->clear();
            r.src->shrink_to_fit();
            continue;
        }
        // Â§44.32: 100%-lossless compact native-format repack (IQ4SoA / Q5KSoA / Q6KSoA).
        if ((gx::s2_mask() & 1) && gxi::compact_type_ok(r.ty)) {
            int cdm = 0;
            std::string cerr;
            if (gxi::compact_repack(r.src->data(), r.ty, r.K, r.M, *r.dst, &cdm, &cerr)) {
                *r.dm = cdm;
                if (gx_type_dump_this(L))
                    std::printf("TYPE L=%d %-18s ty=%-3u dm=%d K=%lld M=%lld bytes=%zu native=%zu (compact)\n",
                                L, r.nm, r.ty, *r.dm, (long long)r.K, (long long)r.M, r.dst->size(),
                                (size_t)((size_t)r.M * gx::row_bytes(r.ty, r.K)));
                r.src->clear();
                r.src->shrink_to_fit();
                continue;
            }
            // A scale outside the safe f16 normal range -> fall through to lossless I8SoA.
        }
        const bool n4 = gxi::n4soa_type_ok(r.ty);
        *r.dm = n4 ? 2 : gxi::i8soa_dm16(r.ty);
        const bool rok =
            n4 ? gxi::n4soa_repack(r.src->data(), r.ty, r.K, r.M, nullptr, *r.dst, err)
               : gxi::i8soa_repack(r.src->data(), r.ty, r.K, r.M, nullptr, *r.dst, *r.dm, err);
        if (!rok) {
            if (err && err->empty()) *err = std::string("i8soa repack: ") + r.nm;
            return false;
        }
        if (gx_type_dump_this(L))
            std::printf("TYPE L=%d %-18s ty=%-3u dm=%d K=%lld M=%lld bytes=%zu native=%zu\n", L, r.nm,
                        r.ty, *r.dm, (long long)r.K, (long long)r.M, r.dst->size(),
                        (size_t)((size_t)r.M * gx::row_bytes(r.ty, r.K)));
        r.src->clear();
        r.src->shrink_to_fit();
    }
    // Â§44.40: exact 48-layer shared-expert inventory (gate/up/down ggml type + chosen dm16).
    if (const char* td = std::getenv("GX_TYPE_DUMP")) {
        if (!std::strcmp(td, "shexp") || !std::strcmp(td, "all")) {
            std::printf("SHEXP L=%02d gate=%u/%d up=%u/%d down=%u/%d\n", L, reps[7].ty, *reps[7].dm,
                        reps[8].ty, *reps[8].dm, reps[9].ty, *reps[9].dm);
        }
    }
    if (g_i8soa >= 3 && g_hc_quant == 0) {
        // HC projections are replicated on all 48 layers, so they are repacked ONCE (L0) and the
        // bf16 natives are dropped everywhere: 44.11's sdot4 HC kernel reads P.lay[0].hcd8/hcu8.
        // P.lay is advanced to the CURRENT layer inside the step, so every layer needs its own
        // copy of the (replicated) HC blobs -- the sdot4 kernel reads P.lay[0].hcd8/hcu8.
        // GATED ON i8soa >= 3, matching the dispatch in tp2_hc_read: at i8soa == 2 the bf16 fused
        // kernel is the one that runs, so freeing the bf16 natives here would hand it NULL
        // pointers (observed: async fault on one card + AR spin on the other = a hang).
        for (int s = 0; s < 2; ++s) {
            if (!gxi::i8soa_repack(b.hc_down[s].data(), gx::kT_BF16, kD, kLR, nullptr, b.hcd8[s],
                                   0, err))
                return false;
            if (!gxi::i8soa_repack(b.hc_up[s].data(), gx::kT_BF16, kLR, kD, nullptr, b.hcu8[s], 0,
                                   err))
                return false;
            b.hc_down[s].clear(); b.hc_down[s].shrink_to_fit();
            b.hc_up[s].clear();   b.hc_up[s].shrink_to_fit();
        }
    }
    return true;
}


static bool upload_card(Engine& E, Card& C, int nlayers) {
    const int r = C.rank;
    GXH(hipSetDevice(C.dev));
    std::vector<LayerAddr> hl((size_t)gx::ActiveSpec::kLayers);
    for (int L = 0; L < gx::ActiveSpec::kLayers; ++L) {
        LayerAddr& a = hl[(size_t)L];
        std::memset(&a, 0, sizeof a);
        if (L >= nlayers) { a.is_qsa = ((L % 4) == 3) ? 1 : 0; continue; }
        LayerBlob& b = C.lay[(size_t)L];
        if (g_i8soa) {
            std::string er2;
            if (!repack_i8soa(b, L, &er2)) {
                std::printf("i8soa repack L%d rank %d: %s\n", L, r, er2.c_str());
                return false;
            }
        }
        a.is_qsa = b.is_qsa;
        a.idx_on = b.is_qsa ? g_idx_on : 0;
        a.hc_norm[0] = up_raw(b.hc_norm[0]); a.hc_norm[1] = up_raw(b.hc_norm[1]);
        a.hc_down[0] = up_raw(b.hc_down[0]); a.hc_down[1] = up_raw(b.hc_down[1]);
        a.hc_up[0] = up_raw(b.hc_up[0]);     a.hc_up[1] = up_raw(b.hc_up[1]);
        a.hc_inj[0] = up_raw(b.hc_inj[0]);   a.hc_inj[1] = up_raw(b.hc_inj[1]);
        if (std::getenv("GX_HCDBG") && L == 0) {
            GXH(hipSetDevice(C.dev));
            uint16_t hb[4] = {0, 0, 0, 0}, db[4] = {0, 0, 0, 0};
            if (b.hc_inj[0].size() >= 8) std::memcpy(hb, b.hc_inj[0].data(), 8);
            if (a.hc_inj[0]) { GXH(hipMemcpy(db, a.hc_inj[0], 8, hipMemcpyDeviceToHost)); }
            std::printf("[HCDBG] rank %d L0 host_inj_bf16 %04x %04x %04x %04x | dev_inj_bf16 %04x %04x %04x %04x | bytes %zu\n",
                        C.rank, hb[0], hb[1], hb[2], hb[3], db[0], db[1], db[2], db[3], b.hc_inj[0].size());
            uint16_t hd[4] = {0, 0, 0, 0};
            float dn[4] = {0, 0, 0, 0};
            if (b.hc_down[0].size() >= 8) std::memcpy(hd, b.hc_down[0].data(), 8);
            std::printf("[HCDBG] rank %d L0 host_down_bf16 %04x %04x %04x %04x | down_bytes %zu norm_bytes %zu\n",
                        C.rank, hd[0], hd[1], hd[2], hd[3], b.hc_down[0].size(), b.hc_norm[0].size());
            (void)dn;
        }
        a.qkv = up_raw(b.qkv);
        a.agate = up_raw(b.agate);
        a.ssm_out = up_raw(b.ssm_out);
        a.alpha = up_raw(b.alpha);
        a.beta = up_raw(b.beta);     a.ssm_a = up_raw(b.ssm_a);
        a.dt = up_raw(b.dt);         a.conv = up_raw(b.conv);
        a.ssm_norm = up_raw(b.ssm_norm);
        a.qg = up_raw(b.qg);
        a.k = up_raw(b.k);
        a.v = up_raw(b.v);
        a.aout = up_raw(b.aout);
        a.q_norm = up_raw(b.q_norm); a.k_norm = up_raw(b.k_norm);
        a.router = up_raw(b.router); a.sh_inp = up_raw(b.sh_inp);
    // Â§44.22 Phase 4B-1 indexer weights (QSA layers only)
    if (b.is_qsa) {
        a.idxq8 = up_i8(b.idxq8, b.dm_idxq, 512, kEmbd);
        a.idxk8 = up_i8(b.idxk8, b.dm_idxk, 128, kEmbd);
        a.idx_qn = up_raw(b.idx_qn);
        a.idx_kn = up_raw(b.idx_kn);
    }
        a.sh_gate = up_raw(b.sh_gate); a.sh_up = up_raw(b.sh_up);
        a.sh_down = up_raw(b.sh_down); a.exps = up_raw(b.exps);
        a.qkv8    = up_i8(b.qkv8,    b.dm_qkv,    kGdnQkvLoc,   kEmbd);
        a.agate8  = up_i8(b.agate8,  b.dm_agate,  kGdnGateLoc,  kEmbd);
        a.ssmout8 = up_i8(b.ssmout8, b.dm_ssmout, kEmbd,        kGdnGateLoc);
        a.qg8     = up_i8(b.qg8,     b.dm_qg,     kQsaQLoc,     kEmbd);
        a.k8      = up_i8(b.k8,      b.dm_k,      (int64_t)gx::tp2::kLocKvHeads * kHeadDim, kEmbd);
        a.v8      = up_i8(b.v8,      b.dm_v,      (int64_t)gx::tp2::kLocKvHeads * kHeadDim, kEmbd);
        a.aout8   = up_i8(b.aout8,   b.dm_aout,   kEmbd,        kQsaOutKLoc);
        a.shg8    = up_i8(b.shg8,    b.dm_shg,    kFfn,         kEmbd);
        a.shu8    = up_i8(b.shu8,    b.dm_shu,    kFfn,         kEmbd);
        a.shd8    = up_i8(b.shd8,    b.dm_shd,    kEmbd,        kFfn);
        a.router8 = up_i8(b.router8, b.dm_router, kExperts,     kEmbd);
        for (int s = 0; s < 2; ++s) {
            a.hcd8[s] = up_i8(b.hcd8[s], 0, kLR, kD);
            a.hcu8[s] = up_i8(b.hcu8[s], 0, kD, kLR);
        }
        a.qkv_q4 = up_raw(b.qkv_q4);     a.agate_q4 = up_raw(b.agate_q4);
        a.ssmout_q4 = up_raw(b.ssmout_q4);
        a.qg_q4 = up_raw(b.qg_q4);       a.aout_q4 = up_raw(b.aout_q4);
        a.gdn_q4 = b.gdn_q4;             a.qsa_q4 = b.qsa_q4;
        a.t_qkv = b.t_qkv;   a.t_agate = b.t_agate; a.t_ssmout = b.t_ssmout;
        a.t_qg = b.t_qg;     a.t_k = b.t_k;         a.t_v = b.t_v;
        a.t_aout = b.t_aout; a.t_shg = b.t_shg;     a.t_shu = b.t_shu;
        a.t_shd = b.t_shd;
    }
    GXH(hipMalloc(&C.lay_dev, (size_t)gx::ActiveSpec::kLayers * sizeof(LayerAddr)));
    GXH(hipMemcpy(C.lay_dev, hl.data(), (size_t)gx::ActiveSpec::kLayers * sizeof(LayerAddr), hipMemcpyHostToDevice));
    C.lay_h = hl;

    Args& P = C.P;
    std::memset(&P, 0, sizeof P);
    P.rank = r;
    P.peer = 1 - r;
    P.lay = C.lay_dev;
    P.i8soa = g_i8soa;
    P.R = up_arr<float>(kD, "R");
    P.xn = up_arr<float>(kD, "xn");
    P.lo = up_arr<float>(kLR, "lo");
    P.gate = up_arr<float>(kD, "gate");
    P.gated = up_arr<float>(kD, "gated");
    P.mixed = up_arr<float>(kEmbd, "mixed");
    P.inject = up_arr<float>(kHc, "inject");
    P.qkv = up_arr<float>(kGdnQkvLoc, "qkv");
    P.z = up_arr<float>(kGdnGateLoc, "z");
    P.y = up_arr<float>(kGdnQkvLoc, "y");
    P.ssm_o = up_arr<float>(kGdnGateLoc, "ssm_o");
    P.block_out = up_arr<float>(kEmbd, "block_out");
    P.qg = up_arr<float>(kQsaQLoc, "qg");
    P.kv = up_arr<float>(2 * gx::tp2::kLocKvHeads * kHeadDim, "kv");
    P.attn_o = up_arr<float>(kQsaOutKLoc, "attn_o");
    P.qsa_part = up_arr<float>((size_t)kLocQHeads * (kEmbd <= 2048 ? 32 : kQsaSplits) * (2 + kHeadDim), "qsa_part");
    P.routed = up_arr<float>(kEmbd, "routed");
    P.hbuf = up_arr<float>((size_t)kTopK * kFfn, "hbuf");
    P.sh_h = up_arr<float>(kFfn, "sh_h");   // full shared-expert hidden width (replicated)
    P.sh_out = up_arr<float>(kEmbd, "sh_out");
    P.sh_gate = up_arr<float>(1, "sh_gate");
    // 44.14 2.1: one Q8_1 activation buffer per card (BlockQ8_1 = 48 B = 12 floats / 32 values),
    // allocated outside graph capture and shared by every projection that reads P.mixed.
    P.x_q8 = (void*)up_arr<float>((kEmbd >> 5) * 12, "x_q8");
    P.xn_q8 = (void*)up_arr<float>((kD >> 5) * 12, "xn_q8");   // 44.34: BlockQ8_1[320]
    // Â§44.32: producer-fused Q8_1 blocks for P.ssm_o (96) and P.attn_o (96).
    P.ssm_o_q8 = (void*)up_arr<float>((kGdnGateLoc >> 5) * 12, "ssm_o_q8");
    P.attn_o_q8 = (void*)up_arr<float>((kQsaOutKLoc >> 5) * 12, "attn_o_q8");
    P.router_logits = up_arr<float>(kExperts, "router_logits");
    P.rs = up_arr<float>(kHc, "rs");
    P.lw = up_arr<float>(kTopK, "lw");
    P.logits_loc = up_arr<float>(kHeadRowsLoc, "logits_loc");
    P.ple_emb = up_arr<float>(kEmbd, "ple_emb");
    C.conv_base = up_arr<float>((size_t)gx::ActiveSpec::kLayers * kGdnQkvLoc * 4, "conv_st");
    if (g_gdn_i8) {
        using SqL = gx::tp2::sq_gdn::SqLayout<gx::ActiveSpec>;
        C.ssm_q8_base = up_arr<uint32_t>((size_t)gx::ActiveSpec::kLayers * SqL::kQ8LayerU32, "ssm_q8");
        C.ssm_sc_base = up_arr<uint16_t>((size_t)gx::ActiveSpec::kLayers * SqL::kScLayerU16, "ssm_sc");
        C.ssm_base = up_arr<float>(SqL::kF32LayerElems, "ssm_st_1L");
        P.ssm_q8 = C.ssm_q8_base;
        P.ssm_sc = C.ssm_sc_base;
        P.gdn_i8 = 1;
        std::printf("  rank %d --gdn-i8 StateQuant g16+BDR (eps=%.2f): 21.75 MiB vs 72.00 MiB FP32 (saves 50.25 MiB/card)\n",
                    C.rank, gx::tp2::sq_gdn::gdn_i8_bdr_eps());
    } else {
        C.ssm_base = up_arr<float>((size_t)gx::ActiveSpec::kLayers * kLocVHeads * 128 * 128, "ssm_st");
        P.ssm_q8 = nullptr;
        P.ssm_sc = nullptr;
        P.gdn_i8 = 0;
    }
    P.conv_st = C.conv_base;
    P.ssm_st = C.ssm_base;
    P.ple_hist = up_arr<float>((size_t)kD * kPleHist, "ple_hist");
    if (C.ple.key_dm >= 0) {  // Â§44.15: native Q8_0 key rows -> lossless I8SoA
        std::vector<uint8_t> i8;
        std::string er;
        if (!gxi::i8soa_repack(C.ple.key.data(), C.ple.key_type, kEmbd, kD, nullptr, i8,
                               C.ple.key_dm, &er)) {
            std::printf("ple key repack: %s\n", er.c_str());
            return false;
        }
        C.ple.key.swap(i8);
    }
    P.ple_key = up_raw(C.ple.key);
    P.ple_key_dm = C.ple.key_dm;
    P.ple_value = up_raw(C.ple.value);
    P.ple_conv = up_raw(C.ple.conv);
    P.ple_nk = up_raw(C.ple.nk);
    P.ple_nq = up_raw(C.ple.nq);
    P.ple_nc = up_raw(C.ple.nc);
    P.ple_key_out = up_arr<float>(kD, "ple_key_out");
    P.ple_value_out = up_arr<float>(kEmbd, "ple_value_out");
    P.ple_score = up_arr<float>(kHc, "ple_score");
    P.ple_gate = up_arr<float>(kHc, "ple_gate");
    P.o_hc_norm = up_raw(C.g.o_hc_norm);
    P.o_hc_down = up_raw(C.g.o_hc_down);
    P.o_hc_up = up_raw(C.g.o_hc_up);
    P.head_rows = up_raw(C.g.head_rows);
    P.head_type = C.g.head_type;
    // Stage 6 Wave 6.1: --max-batch-aware pure-VRAM KV auto-sizing (with cold-MoE expert-budget floor)
    // and zero-doorbell unpaged Tier-2 mapped-host DRAM fast path before falling back to 3-tier CardPager.
    P.kv_i8 = g_kv_i8;
    P.kv_max = 0;
    P.kv_res = 0;
    bool use_kv_pager = false;
    if (g_kv_i8) {
        if (!g_kv_plan_done) {
            int kv_max = (g_max_ctx > 0) ? g_max_ctx : (int)gx::tp2::kMaxPos;
            if (g_ctx_tokens + 4096 > kv_max) kv_max = g_ctx_tokens + 4096;
            {
                const int need = (g_prefill_bench > g_prefill_parity ? g_prefill_bench
                                                                    : g_prefill_parity) + 4096;
                if (need > kv_max && need > 0) kv_max = need;
            }
            const int B = (g_max_batch > 1) ? g_max_batch : 1;
            const size_t kcs = gx::tp2::kv_code_stride(g_kv_i8);
            const size_t ksh = gx::tp2::kv_sc_halves(g_kv_i8);
            const uint64_t kv_tok_bytes =
                (uint64_t)gx::tp2::kQsaSlots * (uint64_t)gx::tp2::kLocKvHeads *
                2ull * ((uint64_t)kcs + (uint64_t)ksh * 2ull);

            int kv_res = 0;
            if (g_kv_res > 0) {
                kv_res = std::min(g_kv_res, kv_max);
            } else {
                // Compute exact post-dense remaining VRAM budget on rank 0 (tightest card: holds DF2/MTP/burst).
                int64_t stride_sum = 0, stride_max = 0;
                for (int L = 0; L < nlayers; ++L) {
                    const LayerBlob& bl = C.lay[(size_t)L];
                    int64_t ls = 0;
                    if (bl.ex_gb > 0 && bl.ex_ub > 0 && bl.ex_db > 0) {
                        ls = ((bl.ex_gb + 63) & ~63ll) + ((bl.ex_ub + 63) & ~63ll) + ((bl.ex_db + 63) & ~63ll);
                    }
                    stride_sum += ls;
                    if (ls > stride_max) stride_max = ls;
                }
                const uint64_t total_ex_bytes =
                    (uint64_t)kLocExp * (uint64_t)(stride_sum > 0 ? stride_sum : 0);

                // Match pb_card_alloc() prefill reserve heuristic verbatim so LM prefill & d0-borrow stay intact.
                int res_mib = g_res_mib;
                if (res_mib < 0) {
                    const int c_eff = (g_prefill_chunk >= 32) ? (g_prefill_chunk < 4096 ? g_prefill_chunk : 4096) : 512;
                    if constexpr (gx::ActiveSpec::kEmbd > 2048) {
                        if (c_eff <= 512) res_mib = 640;
                        else if (c_eff <= 1024) res_mib = 960;
                        else if (c_eff <= 2048) {
                            const int eff_ctx = (g_max_ctx > 0) ? g_max_ctx : 8192;
                            if (stride_max > (3ll << 20)) res_mib = (eff_ctx > 8192) ? 5120 : 2560;
                            else res_mib = (eff_ctx > 8192) ? 3456 : 2432;
                        } else res_mib = 3584;
                    } else {
                        if (c_eff <= 512) res_mib = 640;
                        else if (c_eff <= 1024) res_mib = 960;
                        else if (c_eff <= 2048) res_mib = 1472;
                        else res_mib = 2496;
                    }
                }
                const uint64_t pf_reserve = (uint64_t)res_mib << 20;
                uint64_t idx_vram = 0;
                if (g_idx_on) {
                    const uint64_t nb = (uint64_t)(kv_max / 4 + 1);
                    const uint64_t qsl = (uint64_t)gx::tp2::kQsaSlots;
                    const uint64_t sc_sl = std::max<uint64_t>(qsl, (uint64_t)gx::tp2::kMaxT);
                    idx_vram = (uint64_t)B * qsl * ((nb + 1ull) * 256ull + 2048ull) +
                               (sc_sl * nb + qsl * 2056ull) * 4ull;
                } else if (gx::tp2::dc_box::enabled()) {
                    idx_vram = gx::tp2::dc_box::estimate_vram_bytes<gx::ActiveSpec>(kv_max);
                }
                const uint64_t slot_state_bytes =
                    ((uint64_t)gx::ActiveSpec::kLayers * ((uint64_t)kGdnQkvLoc * 4ull + (uint64_t)kLocVHeads * 16384ull) +
                     (uint64_t)kD * (uint64_t)kPleHist) * sizeof(float);
                const uint64_t extra_slots_vram = (uint64_t)(B - 1) * slot_state_bytes;
                const bool burst_on_est =
                    (g_burst_cli > 0) || (g_burst_cli < 0 && gx::tp2::burst_ex::burst_env_enabled());
                const uint64_t drafter_vram =
                    (g_mtp_dir ? (512ull << 20) : 0ull) +
                    (g_df2_path ? (544ull << 20) : 0ull) +
                    (burst_on_est ? (128ull << 20) : 0ull);
                const uint64_t fixed_overhead =
                    pf_reserve + idx_vram + extra_slots_vram + (32ull << 20) + drafter_vram + (256ull << 20);

                size_t vfree = 0, vtot = 0;
                GXH(hipMemGetInfo(&vfree, &vtot));

                uint64_t avail_kv_vram = 0;
                const char* env_cap = std::getenv("GX_KV_AUTO_VRAM_MIB");
                if (env_cap && *env_cap && std::atoi(env_cap) > 0) {
                    avail_kv_vram = (uint64_t)std::atoi(env_cap) << 20;
                } else if ((uint64_t)vfree > fixed_overhead + total_ex_bytes) {
                    // 100%-VRAM-capable model (e.g. 35B TP=2, QFN Q2_0): give all spare VRAM to pure-VRAM KV.
                    avail_kv_vram = (uint64_t)vfree - fixed_overhead - total_ex_bytes;
                } else {
                    // VRAM-tight cold-MoE model: enforce expert-budget floor guard (VALINOR/MFLASHKV Item 1)
                    // so auto-KV never evicts hot experts past break-even.
                    uint64_t cap_mib = 1024ull;
                    if constexpr (gx::ActiveSpec::kEmbd > 2048) {
                        // QFN: UD-Q4_K_XL (stride > 3 MiB) caps at 384 MiB (~64K B=1); IQ3_S caps at 1024 MiB (~168K B=1 -> 128K pure VRAM!).
                        cap_mib = (stride_max > (3ll << 20)) ? 384ull : 1024ull;
                    } else {
                        // 35B TP=1: cap at 1664 MiB (~275K nvfp4 B=1 -> 256K pure VRAM with ~230+/256 experts resident!).
                        cap_mib = 1664ull;
                    }
                    const uint64_t hard_lim =
                        ((uint64_t)vfree > fixed_overhead + (512ull << 20))
                            ? ((uint64_t)vfree - fixed_overhead - (512ull << 20))
                            : (256ull << 20);
                    avail_kv_vram = std::min<uint64_t>(cap_mib << 20, hard_lim);
                }

                const uint64_t denom = (uint64_t)B * kv_tok_bytes;
                const uint64_t max_toks = (denom > 0) ? (avail_kv_vram / denom) : 0ull;
                if (max_toks >= (uint64_t)kv_max) {
                    kv_res = kv_max;
                } else {
                    const int min_res = std::min(kv_max, gxt3::kMinVramPages * 8);
                    kv_res = std::max(min_res, (int)(max_toks & ~7ull));
                    if (kv_res > kv_max) kv_res = kv_max;
                }
            }

            const bool want_paged = (!g_kv_nvme_tier.empty() || g_kv_dram_only);
            const bool force_pager =
                (std::getenv("GX_KV_FORCE_PAGER") != nullptr && std::atoi(std::getenv("GX_KV_FORCE_PAGER")) != 0);
            const uint64_t dram_tail_card =
                (kv_max > kv_res) ? ((uint64_t)B * (uint64_t)(kv_max - kv_res) * kv_tok_bytes) : 0ull;
            // AMD ROCm KFD pins hipHostMalloc via /dev/kfd TTM accounting rather than POSIX RLIMIT_MEMLOCK
            // (which defaults to 8 MiB on standard Linux). Gate unpaged Tier-2 mapped-host DRAM on the
            // safe MemAvailable auto-cap (<= (MemAvailable - 4 GiB - ram_cache) / 2 / kTP) instead.
            const bool host_dram_ok =
                (dram_tail_card == 0ull) || (g_kv_auto_dram_cap_card == 0ull) ||
                (dram_tail_card <= g_kv_auto_dram_cap_card);

            bool plan_pager = false;
            if (want_paged) {
                if (force_pager) {
                    plan_pager = true;
                } else if (kv_res == kv_max && !g_kv_dram_mib_explicit) {
                    // Pure-VRAM fit: bypass pager doorbells and NVMe completely (0 overhead!).
                    plan_pager = false;
                } else if (g_kv_dram_only) {
                    // Unpaged Tier-2 mapped-host DRAM fast path unless an explicit smaller --kv-dram-mib cap
                    // or safe KFD host-RAM ceiling requires bounded DramLru (preserving ENOMEM rc=4 tests).
                    const bool fits_explicit_cap =
                        !g_kv_dram_mib_explicit || (dram_tail_card <= ((uint64_t)g_kv_dram_mib << 20));
                    plan_pager = !(host_dram_ok && fits_explicit_cap);
                } else {
                    // --kv-auto <dir>: route through zero-doorbell unpaged Tier-2 DRAM when the full tail
                    // fits inside the safe MemAvailable auto-cap (no explicit small --kv-dram-mib forcing NVMe spill).
                    const bool fits_auto_dram =
                        !g_kv_dram_mib_explicit && g_kv_auto_dram_cap_card > 0 &&
                        dram_tail_card <= g_kv_auto_dram_cap_card;
                    plan_pager = !(host_dram_ok && fits_auto_dram);
                }
            }

            if (plan_pager && g_max_batch > 1) {
                std::printf("!! --max-batch > 1 requires pure-VRAM or unpaged Tier-2 DRAM KV "
                            "(reduce --max-context or drop explicit --kv-dram-mib to avoid 3-tier pager)\n");
                return false;
            }

            g_kv_plan_max = kv_max;
            g_kv_plan_res = kv_res;
            g_kv_plan_use_pager = plan_pager;
            g_kv_plan_done = true;

            const char* mode_str =
                plan_pager ? (g_kv_dram_only ? "dram-paged" : "3tier-nvme-pager")
                           : ((kv_res == kv_max) ? "pure-vram" : "unpaged-dram");
            const double vram_mib_card =
                (double)((uint64_t)B * (uint64_t)kv_res * kv_tok_bytes) / (1024.0 * 1024.0);
            const double dram_mib_card = (double)dram_tail_card / (1024.0 * 1024.0);
            std::printf("  [kv-plan] %s max=%d B=%d -> vram_res=%d (%.1f MiB/card) dram_tail=%d (%.1f MiB/card) "
                        "mode=%s (auto_res=%d)\n",
                        (g_kv_i8 == 2) ? "nvfp4" : "int8", kv_max, B, kv_res, vram_mib_card,
                        kv_max - kv_res, dram_mib_card, mode_str, (g_kv_res == 0) ? 1 : 0);
        }
        P.kv_max = g_kv_plan_max;
        P.kv_res = g_kv_plan_res;
        use_kv_pager = g_kv_plan_use_pager;
    }
    if (g_kv_i8 && use_kv_pager) {
        // 44.57 Phase 4B-2 + §52.2: paged VRAM arena (Tier-1) + DRAM LRU (Tier-2) + optional NVMe (Tier-3).
        {
            const int min_res = gxt3::kMinVramPages * 8;
            if (P.kv_res < min_res) P.kv_res = std::min(P.kv_max, min_res);
        }
        if (P.rank < 0 || P.rank > 1) return false;
        if (g_kv_pager[P.rank] == nullptr) g_kv_pager[P.rank] = new gxt3::CardPager();
        const std::string tdir =
            g_kv_dram_only ? std::string() : (g_kv_nvme_tier + "/r" + std::to_string(P.rank));
        if (!g_kv_pager[P.rank]->init(P.rank, C.dev, tdir, P.kv_max, (int)P.kv_res,
                                      g_kv_dram_mib, g_kv_i8, g_kv_dram_only,
                                      g_kv_dram_mib_explicit, g_kv_auto_dram_cap_card)) {
            std::printf("%s KV pager init FAILED (rank %d%s%s)\n",
                        g_kv_dram_only ? "DRAM-only" : "3-tier", P.rank,
                        g_kv_dram_only ? "" : " dir ", tdir.c_str());
            return false;
        }
        g_kv_pager[P.rank]->reset_device_tables();
        P.kv_pager = g_kv_pager[P.rank]->dev_meta;
        P.kv_res = P.kv_pager.vram_pages * gxt3::kPageToks;
        P.kv_pager_unspilled = 0;
        const size_t vpg = (size_t)P.kv_pager.vram_pages;
        const size_t kcs = gx::tp2::kv_code_stride(g_kv_i8);
        const size_t ksh = gx::tp2::kv_sc_halves(g_kv_i8);
        P.k8 = (int8_t*)up_arr<int8_t>((size_t)gx::tp2::kQsaSlots * vpg * 8 * gx::tp2::kLocKvHeads * kcs, "k8_pg");
        P.v8 = (int8_t*)up_arr<int8_t>((size_t)gx::tp2::kQsaSlots * vpg * 8 * gx::tp2::kLocKvHeads * kcs, "v8_pg");
        P.ks = (__half*)up_arr<__half>((size_t)gx::tp2::kQsaSlots * (size_t)P.kv_max * gx::tp2::kLocKvHeads * ksh, "ks_pg");
        P.vs = (__half*)up_arr<__half>((size_t)gx::tp2::kQsaSlots * (size_t)P.kv_max * gx::tp2::kLocKvHeads * ksh, "vs_pg");
        P.ksh = nullptr; P.vsh = nullptr; P.k8h = nullptr; P.v8h = nullptr;
        P.k8_pool = P.k8;
        P.v8_pool = P.v8;
        P.kv_page_slot = P.kv_pager.page_slot;
        P.pslot_pool = P.kv_pager.page_slot;
        P.qsa_layer = 0;
        const double dram_mib_actual =
            ((double)g_kv_pager[P.rank]->lru.cap_pages *
             (double)g_kv_pager[P.rank]->lru.entry_bytes) /
            (1024.0 * 1024.0);
        if (g_kv_dram_only) {
            std::printf("  DRAM-only KV: rank %d tier1 %zu pages (%d tok), tier2 %.1f MiB (%d pages, no_evict=1)\n",
                        P.rank, vpg, (int)(vpg * 8), dram_mib_actual,
                        g_kv_pager[P.rank]->lru.cap_pages);
        } else {
            std::printf("  Write-back KV: rank %d tier1 %zu pages (%d tok), tier2 %.1f MiB (%d pages), tier3 %s\n",
                        P.rank, vpg, (int)(vpg * 8), dram_mib_actual,
                        g_kv_pager[P.rank]->lru.cap_pages, tdir.c_str());
        }
    } else if (!g_kv_i8) {
        P.kc = (__half*)up_arr<__half>((size_t)gx::tp2::kQsaSlots * gx::tp2::kKvSlotElems, "kc");
        P.vc = (__half*)up_arr<__half>((size_t)gx::tp2::kQsaSlots * gx::tp2::kKvSlotElems, "vc");
    } else {
        const size_t res = (size_t)P.kv_res;
        const size_t hst = (size_t)(P.kv_max - P.kv_res);
        const size_t kcs = gx::tp2::kv_code_stride(g_kv_i8);
        const size_t ksh = gx::tp2::kv_sc_halves(g_kv_i8);
        P.k8 = (int8_t*)up_arr<int8_t>((size_t)gx::tp2::kQsaSlots * res * gx::tp2::kLocKvHeads * kcs, "k8");
        P.v8 = (int8_t*)up_arr<int8_t>((size_t)gx::tp2::kQsaSlots * res * gx::tp2::kLocKvHeads * kcs, "v8");
        P.ks = (__half*)up_arr<__half>((size_t)gx::tp2::kQsaSlots * res * gx::tp2::kLocKvHeads * ksh, "ks");
        P.vs = (__half*)up_arr<__half>((size_t)gx::tp2::kQsaSlots * res * gx::tp2::kLocKvHeads * ksh, "vs");
        if (hst > 0) {
            const size_t hb = (size_t)gx::tp2::kQsaSlots * hst * gx::tp2::kLocKvHeads * kcs;
            const size_t hs = (size_t)gx::tp2::kQsaSlots * hst * gx::tp2::kLocKvHeads * ksh * 2u;
            void *h1 = nullptr, *h2 = nullptr, *h3 = nullptr, *h4 = nullptr;
            // Coherent makes host stores immediately visible to the GPU; the kernels still use the
            // explicit device alias â€” a Portable|Mapped pointer is not device-usable as-is, which
            // is exactly what hung the 128K run (XNACK storm: 100 % GPU, no memory traffic).
            const unsigned hmflags = hipHostMallocPortable | hipHostMallocMapped | hipHostMallocCoherent;
            GXH(hipHostMalloc(&h1, hb, hmflags));
            GXH(hipHostMalloc(&h2, hb, hmflags));
            GXH(hipHostMalloc(&h3, hs, hmflags));
            GXH(hipHostMalloc(&h4, hs, hmflags));
            std::memset(h1, 0, hb); std::memset(h2, 0, hb);
            std::memset(h3, 0, hs); std::memset(h4, 0, hs);
            void *d1 = nullptr, *d2 = nullptr, *d3 = nullptr, *d4 = nullptr;
            GXH(hipHostGetDevicePointer(&d1, h1, 0));
            GXH(hipHostGetDevicePointer(&d2, h2, 0));
            GXH(hipHostGetDevicePointer(&d3, h3, 0));
            GXH(hipHostGetDevicePointer(&d4, h4, 0));
            g_kv_host[r][0] = h1; g_kv_host[r][1] = h2;
            g_kv_host[r][2] = h3; g_kv_host[r][3] = h4;
            P.k8h = (int8_t*)d1; P.v8h = (int8_t*)d2; P.ksh = (__half*)d3; P.vsh = (__half*)d4;
            std::printf("  rank %d kv host tier: host %p dev %p (aliased %s)\n", r, h1, d1,
                        (h1 == d1) ? "yes" : "no");
        }
        std::printf("  rank %d kv %s: max %d res %d -> vram %.1f MiB, mapped host %.1f MiB\n",
                    r, (g_kv_i8 == 2) ? "nvfp4" : "int8", P.kv_max, P.kv_res,
                    (double)((size_t)gx::tp2::kQsaSlots * res * gx::tp2::kLocKvHeads * 2 * (kcs + ksh * 2u)) / (1024.0 * 1024.0),
                    (double)((size_t)gx::tp2::kQsaSlots * hst * gx::tp2::kLocKvHeads * 2 * (kcs + ksh * 2u)) / (1024.0 * 1024.0));
    }
    // 44.22 Phase 4B-1: indexer state.  Pooled block keys (f16) + per-layer score/selection arrays
    // are allocated before expert_pool() (rule 4).  At 16K that is ~13 MiB/card; at 1M ~805 MiB.
    if (g_idx_on) {
        P.idx_on = 1;
        P.idx_blocks = (P.kv_max > 0 ? P.kv_max : (int)gx::tp2::kMaxPos) / 4 + 1;
        const size_t nb = (size_t)P.idx_blocks;
        const size_t slots = (size_t)gx::tp2::kQsaSlots;
        P.idx_pool = (__half*)up_arr<__half>(slots * (nb + 1) * 128, "idx_pool");
        P.idx_dead = (float*)up_arr<float>(slots * 128, "idx_dead");
        P.idx_tail = (float*)up_arr<float>(slots * 3 * 128, "idx_tail");
        const size_t sc_slots = std::max(slots, (size_t)gx::tp2::kMaxT);
        P.idx_score = (float*)up_arr<float>(sc_slots * nb, "idx_score");
        P.idx_sel = (int*)up_arr<int>(slots * 2056, "idx_sel");
        P.idx_nsel = (int*)up_arr<int>(slots, "idx_nsel");
        P.idx_q = (float*)up_arr<float>(512, "idx_q");
        P.idx_ktmp = (float*)up_arr<float>(128, "idx_ktmp");
        P.idx_qsave = (std::getenv("GX_IDX_DUMP") != nullptr)
                          ? (float*)up_arr<float>(slots * 512, "idx_qsave")
                          : nullptr;
        const double mb = (double)(slots * ((nb + 1) * 128 * 2 + 128 * 4 + 3 * 128 * 4 + nb * 4 + 2056 * 4 + 4)) /
                          (1024.0 * 1024.0);
        const bool sel2_ok = (P.idx_blocks > 2048) ? gx::tp2::w6c_idx::dec_sel2_ensure(C.dev) : false;
        std::printf("  rank %d qsa indexer: blocks %zu -> %.1f MiB (dec_sel2=%d)\n",
                    r, nb, mb, (int)sel2_ok);
    } else {
        P.idx_on = 0;
        P.idx_blocks = (P.kv_max > 0 ? P.kv_max : (int)gx::tp2::kMaxPos) / 4 + 1;
        if (gx::tp2::dc_box::enabled()) {
            const int dc_kv_max = (P.kv_max > 0) ? P.kv_max : (int)gx::tp2::kMaxPos;
            const int dc_vpg = (P.kv_pager.ring != nullptr) ? P.kv_pager.vram_pages : 0;
            if (!gx::tp2::dc_box::alloc_rank(P.rank, C.dev, dc_kv_max, dc_vpg)) {
                std::printf("!! rank %d dc-box indexer alloc FAILED (kv_max=%d)\n", P.rank, dc_kv_max);
                return false;
            }
        }
    }
    P.router_ids = up_arr<int>(kTopK, "router_ids");
    P.n_local = up_arr<int>(1, "n_local");
    P.local_e = up_arr<int>(kTopK, "local_e");
    P.router_w = up_arr<float>(kTopK, "router_w");
    P.cur_pos = up_arr<int>(1, "cur_pos");
    P.am_val = g_am_val;
    P.am_idx = g_am_idx;
    // The AR ring pair MUST live in one shared host-pinned allocation: that is the only
    // mapping whose VA is identical in both cards' address spaces, so each card can reach
    // its own half and the peer half through one base pointer (measured marginal cost
    // 2.2 us per exchange; a VRAM inbox costs 17 us and a per-card allocation is not
    // reachable from the other card at all).
    // Peer exchange buffers live in my OWN VRAM: my partial is pushed into the peer's
    // inbox and the peer pushes its partial into mine, so every read is a local read of
    // my own L2 (a remote read of the peer's VRAM is stale and a host-pinned flag is only
    // visible at kernel boundaries, both measured).
    P.inbox_self = nullptr;   // set in wire_peers (one shared pinned ring pair)
    P.flag_self = nullptr;    // set in wire_peers (one shared pinned ring pair)
    P.ack_self = nullptr;     // Â§44.19: set in wire_peers
    P.ack_peer = nullptr;
    P.binbox_self = nullptr;  // Â§44.19: set in wire_peers
    P.binbox_peer = nullptr;
    P.bflag_self = nullptr;
    P.bflag_peer = nullptr;
    P.ar_round = up_arr<int>(gx::tp2::kArMaxBlocks, "ar_round");
    P.bar_seq = up_arr<unsigned>(gx::tp2::kArMaxBlocks, "bar_seq");   // Â§44.19
    P.s1_mask = gx::s1_mask();
    P.s2_mask = gx::s2_mask();
    P.s4_mask = gx::s4_mask();   // 44.34
    P.ar_grp_done = up_arr<unsigned>(gx::tp2::kArMaxBlocks, "ar_grp_done");   // §47.4: up to N=16 AR groups
    P.errflag = up_arr<int>(1, "errflag");
    P.hc_quant = g_hc_quant;
    // Â§44.18: T-deep activation set for the batched verify pass (~8 MiB; kMaxT slots).
    if (!batch_alloc(C.bs, gx::tp2::kMaxT)) return false;

    // §54 (v0.2.1): Multi-slot state slices allocated ONLY when --max-batch > 1 (BEFORE
    // expert_pool_both() so GPU residency auto-sizes with zero OOM/GCVM risk).
    if (g_max_batch > 1) {
        const int B = g_max_batch;
        C.slots_h[0].conv_base = C.conv_base;
        C.slots_h[0].ssm_base  = C.ssm_base;
        C.slots_h[0].ple_hist  = P.ple_hist;
        C.slots_h[0].kc        = P.kc;
        C.slots_h[0].vc        = P.vc;
        C.slots_h[0].k8        = P.k8;
        C.slots_h[0].v8        = P.v8;
        C.slots_h[0].ks        = P.ks;
        C.slots_h[0].vs        = P.vs;
        C.slots_h[0].k8h       = P.k8h;
        C.slots_h[0].v8h       = P.v8h;
        C.slots_h[0].ksh       = P.ksh;
        C.slots_h[0].vsh       = P.vsh;
        C.slots_h[0].idx_pool  = P.idx_pool;
        C.slots_h[0].idx_dead  = P.idx_dead;
        C.slots_h[0].idx_tail  = P.idx_tail;
        for (int k = 0; k < 4; ++k) C.kv_host_slots[0][k] = g_kv_host[r][k];

        size_t extra_vram_b = 0;
        size_t extra_host_b = 0;
        const size_t conv_el = (size_t)gx::ActiveSpec::kLayers * kGdnQkvLoc * 4u;
        const size_t ssm_el  = (size_t)gx::ActiveSpec::kLayers * kLocVHeads * 128u * 128u;
        const size_t ple_el  = (size_t)kD * kPleHist;
        const size_t qsa_sl  = (size_t)gx::tp2::kQsaSlots;
        for (int s = 1; s < B; ++s) {
            SlotDevState& st = C.slots_h[s];
            st = SlotDevState{};
            st.conv_base = up_arr<float>(conv_el, "slot_conv");
            st.ssm_base  = up_arr<float>(ssm_el,  "slot_ssm");
            st.ple_hist  = up_arr<float>(ple_el,  "slot_ple");
            extra_vram_b += (conv_el + ssm_el + ple_el) * sizeof(float);
            if (!P.kv_i8) {
                const size_t kv_el = qsa_sl * (size_t)gx::tp2::kKvSlotElems;
                st.kc = (__half*)up_arr<__half>(kv_el, "slot_kc");
                st.vc = (__half*)up_arr<__half>(kv_el, "slot_vc");
                extra_vram_b += 2u * kv_el * sizeof(__half);
            } else {
                const size_t res = (size_t)P.kv_res;
                const size_t hst = (size_t)(P.kv_max - P.kv_res);
                const size_t kcs = gx::tp2::kv_code_stride(P.kv_i8);
                const size_t ksh = gx::tp2::kv_sc_halves(P.kv_i8);
                const size_t c_el = qsa_sl * res * (size_t)gx::tp2::kLocKvHeads * kcs;
                const size_t s_el = qsa_sl * res * (size_t)gx::tp2::kLocKvHeads * ksh;
                st.k8 = up_arr<int8_t>(c_el, "slot_k8");
                st.v8 = up_arr<int8_t>(c_el, "slot_v8");
                st.ks = up_arr<__half>(s_el, "slot_ks");
                st.vs = up_arr<__half>(s_el, "slot_vs");
                extra_vram_b += 2u * c_el + 2u * s_el * sizeof(__half);
                if (hst > 0) {
                    const size_t hb = qsa_sl * hst * (size_t)gx::tp2::kLocKvHeads * kcs;
                    const size_t hs = qsa_sl * hst * (size_t)gx::tp2::kLocKvHeads * ksh * 2u;
                    const unsigned hmflags =
                        hipHostMallocPortable | hipHostMallocMapped | hipHostMallocCoherent;
                    void *h1 = nullptr, *h2 = nullptr, *h3 = nullptr, *h4 = nullptr;
                    GXH(hipHostMalloc(&h1, hb, hmflags));
                    GXH(hipHostMalloc(&h2, hb, hmflags));
                    GXH(hipHostMalloc(&h3, hs, hmflags));
                    GXH(hipHostMalloc(&h4, hs, hmflags));
                    std::memset(h1, 0, hb); std::memset(h2, 0, hb);
                    std::memset(h3, 0, hs); std::memset(h4, 0, hs);
                    void *d1 = nullptr, *d2 = nullptr, *d3 = nullptr, *d4 = nullptr;
                    GXH(hipHostGetDevicePointer(&d1, h1, 0));
                    GXH(hipHostGetDevicePointer(&d2, h2, 0));
                    GXH(hipHostGetDevicePointer(&d3, h3, 0));
                    GXH(hipHostGetDevicePointer(&d4, h4, 0));
                    C.kv_host_slots[s][0] = h1; C.kv_host_slots[s][1] = h2;
                    C.kv_host_slots[s][2] = h3; C.kv_host_slots[s][3] = h4;
                    st.k8h = (int8_t*)d1; st.v8h = (int8_t*)d2;
                    st.ksh = (__half*)d3; st.vsh = (__half*)d4;
                    extra_host_b += 2u * hb + 2u * hs;
                }
            }
            if (P.idx_pool != nullptr) {
                const size_t nb = (size_t)P.idx_blocks;
                st.idx_pool = up_arr<__half>(qsa_sl * (nb + 1u) * 128u, "slot_idx_pool");
                st.idx_dead = up_arr<float>(qsa_sl * 128u, "slot_idx_dead");
                st.idx_tail = up_arr<float>(qsa_sl * 3u * 128u, "slot_idx_tail");
                extra_vram_b += qsa_sl * ((nb + 1u) * 128u * 2u + 4u * 128u * 4u);
            }
        }
        C.slots_dev = up_arr<SlotDevState>((size_t)B, "slots_dev");
        GXH(hipMemcpy(C.slots_dev, C.slots_h, (size_t)B * sizeof(SlotDevState),
                      hipMemcpyHostToDevice));
        std::printf("  rank %d continuous batching: %d slots (extra %.1f MiB VRAM, %.1f MiB host KV)\n",
                    r, B, (double)extra_vram_b / (1024.0 * 1024.0),
                    (double)extra_host_b / (1024.0 * 1024.0));
    }
    return true;
}

// ---------------------------------------------------------------- token push
// Wave D2: split host-side token+PLE staging from H2D copies so run_token_graph can stage once
// into portable pinned memory and overlap both cards' H2D + hipGraphLaunch + status D2H.
// §50.1: Batched async io_uring PLE row gather (QD=256, opt-out GX_DEC_PLE_IOURING=0,
// automatic synchronous pread fallback). Replaces 16..256 serial QD=1 preads per step.
static void ple_read_rows(Engine& E, const int64_t* rows, int nrows, float* pe_dst) {
    if (nrows <= 0) return;
#if !defined(__HIP_DEVICE_COMPILE__) && defined(__linux__)
    static const bool use_uring = []() {
        const char* e = std::getenv("GX_DEC_PLE_IOURING");
        return !(e && e[0] == '0');
    }();
    if (use_uring && E.ple_fd >= 0) {
        static std::mutex g_ple_mu;
        static gx::ple_uring::Ring g_ple_ring;
        std::lock_guard<std::mutex> lk(g_ple_mu);
        if (!g_ple_ring.init_tried) g_ple_ring.init(256, (size_t)E.ple_row_bytes);
        if (g_ple_ring.ok) {
            const bool ok = g_ple_ring.read_range(
                E.ple_fd, E.ple_off, (size_t)E.ple_row_bytes, rows, 0, nrows,
                [&](int u, const uint8_t* raw) {
                    gx::dequant_row(E.ple_type, raw, pe_dst + (size_t)u * ple::kHeadDim,
                                    ple::kHeadDim);
                });
            if (ok) return;
        }
    }
#endif
    for (int u = 0; u < nrows; ++u) {
        const off_t o = (off_t)(E.ple_off + (uint64_t)rows[u] * (uint64_t)E.ple_row_bytes);
        const ssize_t got = pread(E.ple_fd, E.ple_raw.data(), (size_t)E.ple_row_bytes, o);
        if (got != E.ple_row_bytes) {
            std::printf("PLE pread failed: %zd\n", (ssize_t)got);
            std::exit(3);
        }
        gx::dequant_row(E.ple_type, E.ple_raw.data(), pe_dst + (size_t)u * ple::kHeadDim,
                        ple::kHeadDim);
    }
}

static void prep_token_host(Engine& E, int64_t tok, bool ple_on, float* e_dst, float* pe_dst) {
    const int64_t rb = gx::row_bytes(E.tok_emb.type, kEmbd);
    gx::dequant_row(E.tok_emb.type, E.tok_emb.p + tok * rb, e_dst, kEmbd);
    for (int c = 1; c < kHc; ++c)
        std::memcpy(e_dst + (size_t)c * kEmbd, e_dst, (size_t)kEmbd * 4);
    if (!ple_on) return;
    const int64_t n = (int64_t)E.hist.size();
    const int64_t c1 = (n >= 2) ? E.hist[(size_t)(n - 2)] : -1;
    const int64_t c2 = (n >= 3) ? E.hist[(size_t)(n - 3)] : -1;
    ple::Ctx ctx(tok);
    ctx.c[1] = (c1 < 0 || c1 == ple::kPleEos) ? ple::kPleEos : c1;
    ctx.c[2] = (ctx.c[1] == ple::kPleEos || c2 < 0 || c2 == ple::kPleEos) ? ple::kPleEos : c2;
    int64_t rows[16];
    ple::rows_for(ctx, E.heads, rows);
    ple_read_rows(E, rows, ple::kHeads, pe_dst);
    {
        static int once = 0;
        if (!once++) {
            const off_t o0 = (off_t)(E.ple_off + (uint64_t)rows[0] * (uint64_t)E.ple_row_bytes);
            uint8_t b0[4] = {0, 0, 0, 0};
            if (pread(E.ple_fd, b0, 4, o0) != 4) b0[0] = 0xff;
            std::printf("PLE dbg: fd %d ple_off %llu rows %lld %lld %lld %lld raw0 %u %u %u %u "
                        "emb0 %g %g\n",
                        E.ple_fd, (unsigned long long)E.ple_off, (long long)rows[0],
                        (long long)rows[1], (long long)rows[2], (long long)rows[3], b0[0], b0[1],
                        b0[2], b0[3], (double)pe_dst[0], (double)pe_dst[1]);
        }
    }
}

static void push_token(Engine& E, int64_t tok, bool ple_on) {
    float* e = E.emb_host.data();
    float* pe = E.ple_emb.data();
    prep_token_host(E, tok, ple_on, e, pe);
    for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
        GXH(hipSetDevice(E.c[r].dev));
        GXH(hipMemcpy(E.c[r].P.R, e, (size_t)kD * 4, hipMemcpyHostToDevice));
    }
    if (!ple_on) return;
    for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
        GXH(hipSetDevice(E.c[r].dev));
        GXH(hipMemcpy(E.c[r].P.ple_emb, pe, (size_t)kEmbd * 4, hipMemcpyHostToDevice));
    }
}

// ---------------------------------------------------------------- tap hook
struct RunOut {
    std::vector<float> tap;       // [48][4][2560]
    std::vector<int> ids;         // [48][4][10]
    std::vector<float> r_all;     // [4][10240]
    std::vector<float> logits;    // 248320
};

struct TapHook : StepHook {
    Engine* E = nullptr;
    RunOut* out = nullptr;
    int pos = 0;
    void after_moe_input(Args& P, int L) override {
        const int64_t base = ((int64_t)L * 4 + pos) * kEmbd;
        if ((int64_t)out->tap.size() < base + kEmbd) return;   // logits-only runs
        GXH(hipMemcpy(out->tap.data() + base, P.mixed, (size_t)kEmbd * 4,
                      hipMemcpyDeviceToHost));
        if (stage0(L, pos)) {
            char nm2[96];
            std::snprintf(nm2, sizeof nm2, "stage%d_mixed.f32", g_stage_layer);
            tap_out(P, P.mixed, kEmbd, nm2);
            std::snprintf(nm2, sizeof nm2, "stage%d_y.f32", g_stage_layer);
            tap_out(P, P.y, gx::tp2::kGdnGateLoc, nm2);
            std::snprintf(nm2, sizeof nm2, "stage%d_qkv.f32", g_stage_layer);
            tap_out(P, P.qkv, gx::tp2::kGdnQkvLoc, nm2);
            std::snprintf(nm2, sizeof nm2, "stage%d_z.f32", g_stage_layer);
            tap_out(P, P.z, gx::tp2::kGdnGateLoc, nm2);
            std::snprintf(nm2, sizeof nm2, "stage%d_ssmo.f32", g_stage_layer);
            tap_out(P, P.ssm_o, gx::tp2::kGdnGateLoc, nm2);
            std::snprintf(nm2, sizeof nm2, "stage%d_aout.f32", g_stage_layer);
            tap_out(P, P.attn_o, gx::tp2::kQsaOutKLoc, nm2);
        }
    }
    void after_moe(Args& P, int L) override {   // router_ids are only valid after tp2_moe
        const int64_t base = ((int64_t)L * 4 + pos) * 10;
        if ((int64_t)out->ids.size() < base + 10) return;
        const int ncopy = (gx::tp2::kTopK < 10) ? gx::tp2::kTopK : 10;
        GXH(hipMemcpy(out->ids.data() + base, P.router_ids, (size_t)ncopy * sizeof(int),
                      hipMemcpyDeviceToHost));
        if (stage0(L, pos)) {   // Â§44.16: routed_moe -> sh_moe -> combine
            char nm2[96];
            std::snprintf(nm2, sizeof nm2, "stage%d_routed.f32", L);
            tap_out(P, P.routed, kEmbd, nm2);
            std::snprintf(nm2, sizeof nm2, "stage%d_shout.f32", L);
            tap_out(P, P.sh_out, kEmbd, nm2);
            std::snprintf(nm2, sizeof nm2, "stage%d_comb.f32", L);
            tap_out(P, P.block_out, kEmbd, nm2);
            std::snprintf(nm2, sizeof nm2, "stage%d_shgate.f32", L);
            tap_out(P, P.sh_gate, 1, nm2);
            std::snprintf(nm2, sizeof nm2, "stage%d_shh.f32", L);
            tap_out(P, P.sh_h, gx::tp2::kFfn, nm2);
            std::snprintf(nm2, sizeof nm2, "stage%d_rlogits.f32", L);
            tap_out(P, P.router_logits, 512, nm2);
        }
        if (g_moetap(L, pos)) {
            int nl = 0;
            GXH(hipMemcpy(&nl, P.n_local, sizeof(int), hipMemcpyDeviceToHost));
            tap_ints(P.local_e, nl, "moetap_local_e.i32");
            tap_out(P, P.lw, nl, "moetap_lw.f32");
            tap_out(P, P.hbuf, (int64_t)nl * gx::tp2::kFfn, "moetap_hbuf.f32");
            tap_out(P, P.routed, gx::tp2::kEmbd, "moetap_routed.f32");
            tap_out(P, P.mixed, gx::tp2::kEmbd, "moetap_mixed.f32");
            std::printf("  [moetap] L%d pos%d rank%d nl=%d\n", L, pos, P.rank, nl);
        }
    }
    void tap_ints(const int* dev, int64_t n, const char* nm) {
        const char* ev = std::getenv("GX_EVIDENCE");
        const std::string d = ev ? std::string(ev) : std::string("./evidence");
        std::vector<int> tmp((size_t)n);
        GXH(hipDeviceSynchronize());
        GXH(hipMemcpy(tmp.data(), dev, (size_t)n * 4, hipMemcpyDeviceToHost));
        FILE* f = std::fopen((d + "/" + nm).c_str(), "wb");
        if (f) { std::fwrite(tmp.data(), 4, (size_t)n, f); std::fclose(f); }
    }
    bool g_moetap(int L, int p) {
        const char* ev = std::getenv("GX_MOETAP");
        if (!ev) return false;
        return std::atoi(ev) == L && p == 0;
    }
    void tap_out(Args& P, float* dev, int64_t n, const char* nm) {
        (void)P;
        const char* ev = std::getenv("GX_EVIDENCE");
        const std::string d = ev ? std::string(ev) : std::string("./evidence");
        std::vector<float> tmp((size_t)n);
        GXH(hipDeviceSynchronize());
        GXH(hipMemcpy(tmp.data(), dev, (size_t)n * 4, hipMemcpyDeviceToHost));
        FILE* f = std::fopen((d + "/" + nm).c_str(), "wb");
        if (f) { std::fwrite(tmp.data(), 4, (size_t)n, f); std::fclose(f); }
    }

    int g_stage_layer = 0;
    bool stage0(int L, int p) {
        const char* ev = std::getenv("GX_STAGE0TAP");
        if (!ev) return false;
        const char* lv = std::getenv("GX_STAGEL");
        const int want = lv ? std::atoi(lv) : 0;
        g_stage_layer = L;
        if (want < 0) return p == 0;   // Â§44.16: -1 = every layer (full sub-stage ladder)
        return L == want && p == 0;
    }
    void after_hc_read(Args& P, int L, int site) override {
        if (!stage0(L, pos)) return;
        char nm[96];
        std::snprintf(nm, sizeof nm, "stage%d_hc%d.f32", L, site);
        tap_out(P, P.mixed, kEmbd, nm);
        // Â§44.16: the residual entering (site 0) / leaving the attn write (site 1), so the
        // ladder has rs_in -> ... -> rs_mid -> ... -> rs_out with no gap.
        std::snprintf(nm, sizeof nm, "stage%d_R_hc%d.f32", L, site);
        tap_out(P, P.R, gx::tp2::kD, nm);
        if (site == 0) {
            std::snprintf(nm, sizeof nm, "stage%d_xn.f32", L);
            tap_out(P, P.xn, gx::tp2::kD, nm);
            std::snprintf(nm, sizeof nm, "stage%d_lo.f32", L);
            tap_out(P, P.lo, gx::tp2::kLR, nm);
            std::snprintf(nm, sizeof nm, "stage%d_gate.f32", L);
            tap_out(P, P.gate, gx::tp2::kD, nm);
            std::snprintf(nm, sizeof nm, "stage%d_inject.f32", L);
            tap_out(P, P.inject, gx::tp2::kHc, nm);
            std::snprintf(nm, sizeof nm, "stage%d_rs.f32", L);
            tap_out(P, P.rs, gx::tp2::kHc, nm);
        } else {
            // site 1 runs after k_hc_write(block_out), so block_out still holds the attn block
            // output AFTER the peer reduction: attn_out (post-AR).
            std::snprintf(nm, sizeof nm, "stage%d_blockout_hc1.f32", L);
            tap_out(P, P.block_out, kEmbd, nm);
        }
    }
    void before_ple(Args& P, int L) override {
        if (!std::getenv("GX_PLETAP") || L != 1) return;
        char nm[96];
        std::snprintf(nm, sizeof nm, "pletap_Rin_p%d.f32", pos);
        tap_out(P, P.R, kD, nm);
        std::snprintf(nm, sizeof nm, "pletap_keyout_p%d.f32", pos);
        tap_out(P, P.ple_key_out, kD, nm);
    }
    void after_ple(Args& P, int L) override {
        if (!std::getenv("GX_PLETAP") || L != 1) return;
        char nm[96];
        std::snprintf(nm, sizeof nm, "pletap_pleemb_p%d.f32", pos);
        tap_out(P, P.ple_emb, kEmbd, nm);
        std::snprintf(nm, sizeof nm, "pletap_R_p%d.f32", pos);
        tap_out(P, P.R, kD, nm);
        std::snprintf(nm, sizeof nm, "pletap_keyout2_p%d.f32", pos);
        tap_out(P, P.ple_key_out, kD, nm);
        std::snprintf(nm, sizeof nm, "pletap_valout_p%d.f32", pos);
        tap_out(P, P.ple_value_out, kEmbd, nm);
        std::snprintf(nm, sizeof nm, "pletap_gated_p%d.f32", pos);
        tap_out(P, P.gated, kD, nm);
        std::snprintf(nm, sizeof nm, "pletap_xn_p%d.f32", pos);
        tap_out(P, P.xn, kD, nm);
        std::snprintf(nm, sizeof nm, "pletap_score_p%d.f32", pos);
        tap_out(P, P.ple_score, kHc, nm);
        std::snprintf(nm, sizeof nm, "pletap_gate_p%d.f32", pos);
        tap_out(P, P.ple_gate, kHc, nm);
    }
};

// 44.59c: D2H staging must go through pinned host memory.  A blocking hipMemcpy
// straight into a pageable std::vector makes the SDMA engine write into brk-heap
// pages that have no GPU mapping, raising GCVM_L2_PROTECTION_FAULT_STATUS
// 0x00841A51 (Faulty UTCL2 client SDMA0, RW=1) on card 0.
static float* g_logits_pin = nullptr;   // [kNVocab]
static float* g_R_pin = nullptr;        // [kD]

static void read_logits(Engine& E, std::vector<float>& out) {
    if (!g_logits_pin)
        GXH(hipHostMalloc((void**)&g_logits_pin, (size_t)kNVocab * sizeof(float),
                          hipHostMallocPortable | hipHostMallocMapped));
    out.resize(kNVocab);
    for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
        GXH(hipSetDevice(E.c[r].dev));
        GXH(hipMemcpy(g_logits_pin + (size_t)r * kHeadRowsLoc, E.c[r].P.logits_loc,
                      (size_t)kHeadRowsLoc * 4, hipMemcpyDeviceToHost));
    }
    std::memcpy(out.data(), g_logits_pin, (size_t)kNVocab * sizeof(float));
}

// §46.16 (GUARDRAILS §1.9 / §44.59 completion): stage batched logits D2H through pinned
// g_logits_pin so SDMA0 never writes into pageable std::vector brk-heap pages (0x00841A51).
static void read_logits_batch(Engine& E, int T, std::vector<std::vector<float>>& out) {
    if (!g_logits_pin)
        GXH(hipHostMalloc((void**)&g_logits_pin, (size_t)kNVocab * sizeof(float),
                          hipHostMallocPortable | hipHostMallocMapped));
    out.assign((size_t)T, std::vector<float>((size_t)kNVocab, 0.0f));
    for (int t = 0; t < T; ++t) {
        for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
            GXH(hipSetDevice(E.c[r].dev));
            GXH(hipMemcpy(g_logits_pin + (size_t)r * kHeadRowsLoc,
                          E.c[r].bs.logits_loc + (int64_t)t * kHeadRowsLoc,
                          (size_t)kHeadRowsLoc * 4, hipMemcpyDeviceToHost));
        }
        std::memcpy(out[(size_t)t].data(), g_logits_pin, (size_t)kNVocab * sizeof(float));
    }
}

// §45.3: distributed head top-k + exact LSE.  One block per card writes its 520 B pin straight
// into mapped host memory, so the sampled path moves 1,040 B/token instead of 993,280 B.
static TkPin* g_topk_pin = nullptr;     // [2], pinned portable|mapped
static TkPin* g_topk_pin_b = nullptr;   // [2 * kMaxT], pinned portable|mapped (Wave D3B DICE)
static gx_dice::DiceSampleCfg g_dice_cfg;
static bool g_bp4_disable_serve = false;
static const char* g_draft_vocab_path = nullptr;
static float* g_dice_d_out[2] = {nullptr, nullptr};
static float* g_dice_h_out = nullptr;   // [4], pinned host

static inline void ensure_topk_batch_pin() {
    if (!g_topk_pin_b)
        GXH(hipHostMalloc((void**)&g_topk_pin_b, (size_t)(2 * gx::tp2::kMaxT) * sizeof(TkPin),
                          hipHostMallocPortable | hipHostMallocMapped));
}

static void read_topk64(Engine& E, float inv_t, float* vout, int* iout, int& nout, double& mx,
                        double& sum) {
    if (!g_topk_pin)
        GXH(hipHostMalloc((void**)&g_topk_pin, 2 * sizeof(TkPin),
                          hipHostMallocPortable | hipHostMallocMapped));
    for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
        GXH(hipSetDevice(E.c[r].dev));
        k_head_topk<<<1, 1024, 2 * 1024 * sizeof(float), E.st[r]>>>(
            E.c[r].P.logits_loc, (int)kHeadRowsLoc, g_topk_pin + r, inv_t);
        GXH(hipStreamSynchronize(E.st[r]));
    }
    const TkPin* a = g_topk_pin;
    if constexpr (gx::ActiveSpec::kTP > 1) {
        const TkPin* b = g_topk_pin + 1;
        mx = (double)(a->mx > b->mx ? a->mx : b->mx);
        sum = (double)a->sum * std::exp((double)a->mx - mx) +
              (double)b->sum * std::exp((double)b->mx - mx);
    } else {
        mx = (double)a->mx;
        sum = (double)a->sum;
    }
    nout = 0;
    for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
        const TkPin* p = g_topk_pin + r;
        const int lim = p->n < 0 ? 0 : (p->n > kHeadTopkOut ? kHeadTopkOut : p->n);
        for (int i = 0; i < lim; ++i) {
            if (p->idx[i] < 0) break;
            vout[nout] = p->val[i];
            iout[nout] = r * (int)kHeadRowsLoc + p->idx[i];
            nout++;
        }
    }
}

static void read_R(Engine& E, float* dst) {
    if (!g_R_pin)
        GXH(hipHostMalloc((void**)&g_R_pin, (size_t)kD * sizeof(float),
                          hipHostMallocPortable | hipHostMallocMapped));
    GXH(hipSetDevice(E.c[0].dev));
    GXH(hipMemcpy(g_R_pin, E.c[0].P.R, (size_t)kD * 4, hipMemcpyDeviceToHost));
    std::memcpy(dst, g_R_pin, (size_t)kD * sizeof(float));
}

// Cross-wire the two cards: peer-accessible inbox pointers, peer flag rings and the
// shared pinned argmax slot.  Must run after both cards are uploaded.
static void wire_peers(Engine& E) {
    if constexpr (gx::ActiveSpec::kTP == 1) {
        if (!g_am_val) {
            GXH(hipHostMalloc((void**)&g_am_val, 2 * sizeof(float),
                              hipHostMallocPortable | hipHostMallocMapped));
            GXH(hipHostMalloc((void**)&g_am_idx, 2 * sizeof(int),
                              hipHostMallocPortable | hipHostMallocMapped));
        }
        E.c[0].P.am_val = g_am_val;
        E.c[0].P.am_idx = g_am_idx;
        std::printf("  TP=1 single-GPU mode (zero AR, card 0 dev %d)\n", E.c[0].dev);
        return;
    }
    const int d0 = E.c[0].dev;
    const int d1 = E.c[1].dev;
    int can01 = 0, can10 = 0;
    GXH(hipSetDevice(d0));
    GXH(hipDeviceCanAccessPeer(&can01, d0, d1));
    if (can01) {
        hipError_t pe = hipDeviceEnablePeerAccess(d1, 0);
        if (pe == hipErrorPeerAccessAlreadyEnabled) { (void)hipGetLastError(); pe = hipSuccess; }
        if (pe != hipSuccess) GXH(pe);
    }
    GXH(hipSetDevice(d1));
    GXH(hipDeviceCanAccessPeer(&can10, d1, d0));
    if (can10) {
        hipError_t pe = hipDeviceEnablePeerAccess(d0, 0);
        if (pe == hipErrorPeerAccessAlreadyEnabled) { (void)hipGetLastError(); pe = hipSuccess; }
        if (pe != hipSuccess) GXH(pe);
    }
    std::printf("  peer access %d->%d %d, %d->%d %d\n", d0, d1, can01, d1, d0, can10);
    if (!can01 || !can10) {
        std::printf("!! no PCIe peer access between GPUs %d and %d - TP=2 AR cannot work\n", d0, d1);
        std::exit(2);
    }
    if (!g_am_val) {
        GXH(hipHostMalloc((void**)&g_am_val, 2 * sizeof(float),
                          hipHostMallocPortable | hipHostMallocMapped));
        GXH(hipHostMalloc((void**)&g_am_idx, 2 * sizeof(int),
                          hipHostMallocPortable | hipHostMallocMapped));
    }
    // The ring pair and the flag rings live in ONE pinned host allocation: that VA is then
    // identical in both cards' address spaces, which is exactly the transport that
    // benchmarks/probe_ar.hip measures at 18.3 us/exchange with 0/320 parity diffs.
    // Mirror benchmarks/probe_ar.hip exactly: one host-pinned buffer PER DEVICE, allocated
    // with that device current, and each card writes into the PEER's buffer while polling
    // its OWN buffer.  A single shared allocation (both halves in one hipHostMalloc) is the
    // variant that leaves one card permanently blind, so the per-device buffers matter.
    if (!g_inbox_base) {
        // Â§44.31: the multi-CU AR needs kArFlagPerSlot (256) flags per ring slot, so the flag
        // region grows from kArRing to kArRing * kArFlagPerSlot unsigneds (acks after it).
        const size_t ring = (size_t)kArRing * kEmbd * sizeof(float) +
                            (size_t)kArRing * gx::tp2::kArFlagPerSlot * sizeof(unsigned) +
                            (size_t)kArRing * sizeof(unsigned);
        GXH(hipSetDevice(d0));
        GXH(hipHostMalloc((void**)&g_inbox_base, ring, hipHostMallocCoherent | hipHostMallocMapped));
        GXH(hipSetDevice(d1));
        GXH(hipHostMalloc((void**)&g_inbox_peer_base, ring, hipHostMallocCoherent | hipHostMallocMapped));
        GXH(hipSetDevice(d0));
        std::memset(g_inbox_base, 0, ring);
        std::memset(g_inbox_peer_base, 0, ring);
    }
    // Â§44.19: the batched (T>1) all-reduce gets its own 16-slot pinned ring, independent of the
    // T=1 ring, so the two protocols can never collide on a flag.
    if (!g_binbox_base) {
        const size_t bsz =
            (size_t)gx::tp2::kArSlotsB * gx::tp2::kArBatchStride * sizeof(float) +
            (size_t)gx::tp2::kArSlotsB * gx::tp2::kArFlagPerSlot * sizeof(unsigned);
        GXH(hipSetDevice(d0));
        GXH(hipHostMalloc((void**)&g_binbox_base, bsz, hipHostMallocCoherent | hipHostMallocMapped));
        GXH(hipSetDevice(d1));
        GXH(hipHostMalloc((void**)&g_binbox_peer_base, bsz,
                          hipHostMallocCoherent | hipHostMallocMapped));
        GXH(hipSetDevice(d0));
        std::memset(g_binbox_base, 0, bsz);
        std::memset(g_binbox_peer_base, 0, bsz);
        g_bflag_base = (unsigned*)(g_binbox_base +
                                   (size_t)gx::tp2::kArSlotsB * gx::tp2::kArBatchStride);
        g_bflag_peer_base = (unsigned*)(g_binbox_peer_base +
                                        (size_t)gx::tp2::kArSlotsB * gx::tp2::kArBatchStride);
        std::printf("  batched AR ring: %d slots x %d floats + flags (%.2f MiB/device)\n",
                    (int)gx::tp2::kArSlotsB, (int)gx::tp2::kArBatchStride,
                    (double)bsz / 1048576.0);
    }
    // 44.14 STEP 1.3: an own-VRAM ring was tried and is DEAD on this rig - a peer BAR read of
    // the other card's hipMalloc'd ring returns 0 on both ranks (AR self-test 1.0/65.0 instead
    // of 66.0, then gate 4a cos 0.36-0.59), exactly the "one card never sees the other's VRAM"
    // history.  The pinned host ring is the only transport that carries data here, so it is the
    // default; GX_AR_ARENA=vram keeps the dead path for re-testing only.
    {
        const char* ae = std::getenv("GX_AR_ARENA");
        g_ar_arena = (ae && ae[0] == 'v') ? 1 : ((ae && ae[0] == 'u') ? 2 : 0);   // Â§44.31: 2 = uncached
        if (g_ar_arena && !g_vring[0]) {
            const size_t ringb = (size_t)kArRing * kEmbd * sizeof(float);
            const size_t bringb = (size_t)gx::tp2::kArSlotsB * gx::tp2::kArBatchStride * sizeof(float);
            for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
                GXH(hipSetDevice(r));
                if (g_ar_arena == 2) {
                    GXH(hipExtMallocWithFlags((void**)&g_vring[r], ringb, hipDeviceMallocUncached));
                    GXH(hipExtMallocWithFlags((void**)&g_bvring[r], bringb, hipDeviceMallocUncached));
                } else {
                    GXH(hipMalloc((void**)&g_vring[r], ringb));
                    GXH(hipMalloc((void**)&g_bvring[r], bringb));
                }
                GXH(hipMemset(g_vring[r], 0, ringb));
                GXH(hipMemset(g_bvring[r], 0, bringb));
            }
            GXH(hipSetDevice(0));
            std::printf("  AR arena: %s rings (%zu B + %zu B each)\n",
                        g_ar_arena == 2 ? "uncached VRAM" : "own-VRAM", ringb, bringb);
        }
        const char* be = std::getenv("GX_AR_BF16");
        const int ar_bf16 = (be && be[0] == '1') ? 1 : 0;
        for (int r = 0; r < gx::ActiveSpec::kTP; ++r) E.c[r].P.ar_bf16 = ar_bf16;
        std::printf("  AR payload: %s\n", ar_bf16 ? "bf16 5,120 B" : "fp32 10,240 B");
    }
    // 45.3: GX_AR_OLD=1 restores the shipped baseline AR spin; the default is the faster arm-1
    // relaxed spin. Each card gets a private pinned word in the OTHER card's memory to warm the link.
    static unsigned* g_ar_warm[2] = {nullptr, nullptr};
    {
        const char* ao = std::getenv("GX_AR_OLD");
        const int ar_old = (ao && ao[0] == '1') ? 1 : 0;
        if (!g_ar_warm[0]) {
            for (int k = 0; k < 2; ++k) {
                GXH(hipHostMalloc((void**)&g_ar_warm[k], 256,
                                  hipHostMallocCoherent | hipHostMallocMapped));
                std::memset(g_ar_warm[k], 0, 256);
            }
        }
        const char* aw = std::getenv("GX_AR_WARM");
        const int ar_warm = (aw && aw[0] == '1') ? 1 : 0;   // opt-in: measured slower at real gaps
        for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
            E.c[r].P.ar_old = ar_old;
            E.c[r].P.ar_warm_peer = ar_warm ? g_ar_warm[1 - r] : nullptr;
        }
        std::printf("  AR spin: %s%s\n", ar_old ? "baseline (GX_AR_OLD=1)"
                                                : "arm-1 relaxed + one acquire fence",
                    ar_warm ? " + link warm-store" : "");
    }
    g_flag_base = (unsigned*)(g_inbox_base + (size_t)kArRing * kEmbd);
    g_flag_peer_base = (unsigned*)(g_inbox_peer_base + (size_t)kArRing * kEmbd);
    // Â§44.19: the consumed counters sit right after each card's flag array (Â§44.31: widened).
    unsigned* g_ack_base = g_flag_base + (size_t)kArRing * gx::tp2::kArFlagPerSlot;
    unsigned* g_ack_peer_base = g_flag_peer_base + (size_t)kArRing * gx::tp2::kArFlagPerSlot;
    unsigned* flag_peer_base = g_flag_peer_base;
    {
        float* hb[2] = {g_ar_arena ? g_vring[0] : g_inbox_base,
                        g_ar_arena ? g_vring[1] : g_inbox_peer_base};
        unsigned* fb[2] = {g_flag_base, flag_peer_base};
        unsigned* ab[2] = {g_ack_base, g_ack_peer_base};
        for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
            const int o = 1 - r;
            E.c[r].P.inbox_self = hb[r];
            E.c[r].P.inbox_peer = hb[o];
            E.c[r].P.flag_self = fb[r];
            E.c[r].P.flag_peer = fb[o];
            E.c[r].P.ack_self = ab[r];
            E.c[r].P.ack_peer = ab[o];
            const bool vram_b = (g_ar_arena != 0);
            E.c[r].P.binbox_self = vram_b ? g_bvring[r] : ((r == 0) ? g_binbox_base : g_binbox_peer_base);
            E.c[r].P.binbox_peer = vram_b ? g_bvring[o] : ((r == 0) ? g_binbox_peer_base : g_binbox_base);
            E.c[r].P.bflag_self = (r == 0) ? g_bflag_base : g_bflag_peer_base;
            E.c[r].P.bflag_peer = (r == 0) ? g_bflag_peer_base : g_bflag_base;
        }
    }
    for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
        E.c[r].P.am_val = g_am_val;
        E.c[r].P.am_idx = g_am_idx;
        std::printf("  card %d: inbox_self %p inbox_peer %p flag_self %p flag_peer %p\n", r,
                    (void*)E.c[r].P.inbox_self, (void*)E.c[r].P.inbox_peer,
                    (void*)E.c[r].P.flag_self, (void*)E.c[r].P.flag_peer);
    }
    std::printf("  peers wired (inbox_peer + flag_peer + shared argmax)\n");
}

static void reset_state(Engine& E) {
    if (g_nvme_on_reset_cb) g_nvme_on_reset_cb();
    // Â§44.32: quiesce BOTH cards before touching the peer-visible AR flags (and again after),
    // so a multi-block AR from the previous capture cannot republish a flag into the zeroed window.
    for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
        GXH(hipSetDevice(E.c[r].dev));
        GXH(hipDeviceSynchronize());
    }
    for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
        GXH(hipSetDevice(E.c[r].dev));
        Args& P = E.c[r].P;
        if (!P.kv_i8) {
            GXH(hipMemset(P.kc, 0, (size_t)gx::tp2::kQsaSlots * gx::tp2::kKvSlotElems * 2));
            GXH(hipMemset(P.vc, 0, (size_t)gx::tp2::kQsaSlots * gx::tp2::kKvSlotElems * 2));
        } else {
            // Â§44.22: only the resident tier needs clearing; the mapped-host tier is written
            // before it is ever read (cells appear in pos order).
            const size_t kcs = gx::tp2::kv_code_stride(P.kv_i8);
            const size_t ksh = gx::tp2::kv_sc_halves(P.kv_i8);
            if (P.kv_page_slot != nullptr) {   // 44.57 + §49.4: paged arena + page table + full-length scales
                const size_t np = (size_t)gx::tp2::kQsaSlots * (size_t)P.kv_pager.vram_pages * 8 * gx::tp2::kLocKvHeads * kcs;
                const size_t ns = (size_t)gx::tp2::kQsaSlots * (size_t)P.kv_max * gx::tp2::kLocKvHeads * ksh * 2u;
                GXH(hipMemset(P.k8_pool, 0, np));
                GXH(hipMemset(P.v8_pool, 0, np));
                GXH(hipMemset(P.ks, 0, ns));
                GXH(hipMemset(P.vs, 0, ns));
                P.kv_pager_unspilled = 0;
                if (g_kv_pager[r] != nullptr) g_kv_pager[r]->reset_device_tables();
            } else {
                GXH(hipMemset(P.k8, 0, (size_t)gx::tp2::kQsaSlots * P.kv_res * gx::tp2::kLocKvHeads * kcs));
                GXH(hipMemset(P.v8, 0, (size_t)gx::tp2::kQsaSlots * P.kv_res * gx::tp2::kLocKvHeads * kcs));
                GXH(hipMemset(P.ks, 0, (size_t)gx::tp2::kQsaSlots * P.kv_res * gx::tp2::kLocKvHeads * ksh * 2u));
                GXH(hipMemset(P.vs, 0, (size_t)gx::tp2::kQsaSlots * P.kv_res * gx::tp2::kLocKvHeads * ksh * 2u));
                if (P.k8h) kv_host_zero_impl(P.rank, P.kv_max, P.kv_res);
            }
        }
        GXH(hipMemset(E.c[r].conv_base, 0, (size_t)gx::ActiveSpec::kLayers * kGdnQkvLoc * 4 * 4));
        if (P.gdn_i8) {
            using SqL = gx::tp2::sq_gdn::SqLayout<gx::ActiveSpec>;
            GXH(hipMemset(E.c[r].ssm_base, 0, SqL::kF32LayerElems * sizeof(float)));
            GXH(hipMemset(E.c[r].ssm_q8_base, 0,
                          (size_t)gx::ActiveSpec::kLayers * SqL::kQ8LayerU32 * sizeof(uint32_t)));
            GXH(hipMemset(E.c[r].ssm_sc_base, 0,
                          (size_t)gx::ActiveSpec::kLayers * SqL::kScLayerU16 * sizeof(uint16_t)));
        } else {
            GXH(hipMemset(E.c[r].ssm_base, 0, (size_t)gx::ActiveSpec::kLayers * kLocVHeads * 128 * 128 * 4));
        }
        GXH(hipMemset(P.ple_hist, 0, (size_t)kD * kPleHist * 4));
        // 44.22: indexer state starts empty (nsel = 0 -> dense until the 2051-cell bound).
        if (P.idx_pool != nullptr) {
            const size_t slots = (size_t)gx::tp2::kQsaSlots;
            GXH(hipMemset(P.idx_pool, 0, slots * (size_t)(P.idx_blocks + 1) * 128 * 2));
            GXH(hipMemset(P.idx_dead, 0, slots * 128 * 4));
            GXH(hipMemset(P.idx_tail, 0, slots * 3 * 128 * 4));
            GXH(hipMemset(P.idx_sel, 0, slots * 2056 * 4));
            GXH(hipMemset(P.idx_nsel, 0, slots * 4));
        }
        gx::tp2::dc_box::reset_rank(r, E.c[r].dev);
        const int z = 0;
        GXH(hipMemcpy(P.cur_pos, &z, 4, hipMemcpyHostToDevice));
        GXH(hipMemset(P.ar_round, 0, (size_t)gx::tp2::kArMaxBlocks * 4));
    GXH(hipMemset(P.ar_grp_done, 0, (size_t)gx::tp2::kArMaxBlocks * 4));   // §47.4: N<=16 AR counters
        if (P.flag_self) GXH(hipMemset(P.flag_self, 0, (size_t)kArRing * gx::tp2::kArFlagPerSlot * 4));
        if (P.ack_self) GXH(hipMemset(P.ack_self, 0, kArRing * 4));  // Â§44.19
        if (P.bflag_self) GXH(hipMemset(P.bflag_self, 0, (size_t)gx::tp2::kArSlotsB * gx::tp2::kArFlagPerSlot * 4));  // Â§44.19
        GXH(hipMemset(P.bar_seq, 0, (size_t)gx::tp2::kArMaxBlocks * 4));
        if (P.inbox_self) GXH(hipMemset(P.inbox_self, 0, (size_t)kArRing * kEmbd * 4));
        if (P.binbox_self) GXH(hipMemset(P.binbox_self, 0, (size_t)gx::tp2::kArSlotsB * gx::tp2::kArBatchStride * 4));
        GXH(hipMemset(P.errflag, 0, 4));
    }
    for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
        GXH(hipSetDevice(E.c[r].dev));
        GXH(hipDeviceSynchronize());
    }
    E.hist.clear();
    E.dev_cur_pos = 0;
}

// §54 (v0.2.1): Sync GPU `P.cur_pos` only when switching slots or transitioning B>=2 -> B==1.
static inline void sync_dev_pos(Engine& E, int pos) {
    if (E.dev_cur_pos == pos) return;
    for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
        GXH(hipSetDevice(E.c[r].dev));
        GXH(hipMemcpy(E.c[r].P.cur_pos, &pos, sizeof(int), hipMemcpyHostToDevice));
    }
    E.dev_cur_pos = pos;
}

// §54 (v0.2.1): Bind slot `slot` into `E.c[r].P` and `conv_base/ssm_base` for single-slot eager
// ops (chunked prefill, T<=8 prefill, or lazy per-slot graph capture). Resets `bs.aux_init` so
// `tp2_layer_phase_b` never uses stale Slot-0 pointers for Slot s > 0.
static void slot_bind(Engine& E, int slot) {
    if (E.max_batch <= 1 || slot < 0 || slot >= E.max_batch) return;
    if (E.bound_slot == slot) return;
    for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
        Card& C = E.c[r];
        const SlotDevState& st = C.slots_h[slot];
        C.conv_base  = st.conv_base;
        C.ssm_base   = st.ssm_base;
        C.P.conv_st  = st.conv_base;
        C.P.ssm_st   = st.ssm_base;
        C.P.ple_hist = st.ple_hist;
        C.P.kc       = st.kc;
        C.P.vc       = st.vc;
        C.P.k8       = st.k8;
        C.P.v8       = st.v8;
        C.P.ks       = st.ks;
        C.P.vs       = st.vs;
        C.P.k8h      = st.k8h;
        C.P.v8h      = st.v8h;
        C.P.ksh      = st.ksh;
        C.P.vsh      = st.vsh;
        C.P.idx_pool = st.idx_pool;
        C.P.idx_dead = st.idx_dead;
        C.P.idx_tail = st.idx_tail;
        C.bs.aux_init = false;
    }
    E.bound_slot = slot;
}

struct SlotBindGuard {
    Engine& E;
    int prev;
    SlotBindGuard(Engine& eng, int slot) : E(eng), prev(eng.bound_slot) {
        if (E.max_batch > 1 && slot != prev) {
            for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
                if (E.st[r]) {
                    GXH(hipSetDevice(E.c[r].dev));
                    GXH(hipStreamSynchronize(E.st[r]));
                }
            }
            slot_bind(E, slot);
        }
    }
    ~SlotBindGuard() {
        if (E.max_batch > 1 && E.bound_slot != prev) {
            for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
                if (E.st[r]) {
                    (void)hipSetDevice(E.c[r].dev);
                    (void)hipStreamSynchronize(E.st[r]);
                }
            }
            slot_bind(E, prev);
        }
    }
};

// §54 (v0.2.1): Reset ONLY slot `slot`'s per-slot sequence state (GDN, PLE, KV, indexer), leaving
// global monotonic TP=2 AR ring flags & other active slots completely untouched.
static void slot_reset(Engine& E, int slot) {
    if (E.max_batch <= 1) {
        reset_state(E);
        return;
    }
    if (slot < 0 || slot >= E.max_batch) return;
    for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
        GXH(hipSetDevice(E.c[r].dev));
        if (E.st[r]) GXH(hipStreamSynchronize(E.st[r]));
    }
    for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
        Card& C = E.c[r];
        const Args& P = C.P;
        const SlotDevState& st = C.slots_h[slot];
        GXH(hipSetDevice(C.dev));
        hipStream_t s = E.st[r];
        if (!P.kv_i8) {
            const size_t kvb = (size_t)gx::tp2::kQsaSlots * (size_t)gx::tp2::kKvSlotElems * 2u;
            GXH(hipMemsetAsync(st.kc, 0, kvb, s));
            GXH(hipMemsetAsync(st.vc, 0, kvb, s));
        } else {
            const size_t kcs = gx::tp2::kv_code_stride(P.kv_i8);
            const size_t ksh = gx::tp2::kv_sc_halves(P.kv_i8);
            const size_t cb = (size_t)gx::tp2::kQsaSlots * (size_t)P.kv_res * gx::tp2::kLocKvHeads * kcs;
            const size_t sb = (size_t)gx::tp2::kQsaSlots * (size_t)P.kv_res * gx::tp2::kLocKvHeads * ksh * 2u;
            GXH(hipMemsetAsync(st.k8, 0, cb, s));
            GXH(hipMemsetAsync(st.v8, 0, cb, s));
            GXH(hipMemsetAsync(st.ks, 0, sb, s));
            GXH(hipMemsetAsync(st.vs, 0, sb, s));
            if (C.kv_host_slots[slot][0] != nullptr && P.kv_max > P.kv_res) {
                const size_t hst = (size_t)(P.kv_max - P.kv_res);
                const size_t hb = (size_t)gx::tp2::kQsaSlots * hst * gx::tp2::kLocKvHeads * kcs;
                const size_t hs = (size_t)gx::tp2::kQsaSlots * hst * gx::tp2::kLocKvHeads * ksh * 2u;
                std::memset(C.kv_host_slots[slot][0], 0, hb);
                std::memset(C.kv_host_slots[slot][1], 0, hb);
                std::memset(C.kv_host_slots[slot][2], 0, hs);
                std::memset(C.kv_host_slots[slot][3], 0, hs);
            }
        }
        GXH(hipMemsetAsync(st.conv_base, 0, (size_t)gx::ActiveSpec::kLayers * kGdnQkvLoc * 4u * 4u, s));
        GXH(hipMemsetAsync(st.ssm_base, 0, (size_t)gx::ActiveSpec::kLayers * kLocVHeads * 128u * 128u * 4u, s));
        GXH(hipMemsetAsync(st.ple_hist, 0, (size_t)kD * kPleHist * 4u, s));
        if (st.idx_pool != nullptr) {
            const size_t qsl = (size_t)gx::tp2::kQsaSlots;
            GXH(hipMemsetAsync(st.idx_pool, 0, qsl * (size_t)(P.idx_blocks + 1) * 128u * 2u, s));
            GXH(hipMemsetAsync(st.idx_dead, 0, qsl * 128u * 4u, s));
            GXH(hipMemsetAsync(st.idx_tail, 0, qsl * 3u * 128u * 4u, s));
        }
    }
    for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
        GXH(hipSetDevice(E.c[r].dev));
        if (E.st[r]) GXH(hipStreamSynchronize(E.st[r]));
    }
}

static void slot_free_extra(Engine& E) {
    if (E.max_batch <= 1) return;
    slot_bind(E, 0);
    for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
        Card& C = E.c[r];
        (void)hipSetDevice(C.dev);
        for (int s = 1; s < E.max_batch; ++s) {
            SlotDevState& st = C.slots_h[s];
            auto df = [](auto*& p) { if (p) { (void)hipFree((void*)p); p = nullptr; } };
            df(st.conv_base); df(st.ssm_base); df(st.ple_hist);
            df(st.kc); df(st.vc);
            df(st.k8); df(st.v8); df(st.ks); df(st.vs);
            df(st.idx_pool); df(st.idx_dead); df(st.idx_tail);
            st.k8h = nullptr; st.v8h = nullptr; st.ksh = nullptr; st.vsh = nullptr;
            for (int k = 0; k < 4; ++k) {
                if (C.kv_host_slots[s][k]) {
                    (void)hipHostFree(C.kv_host_slots[s][k]);
                    C.kv_host_slots[s][k] = nullptr;
                }
            }
        }
        if (C.slots_dev) { (void)hipFree(C.slots_dev); C.slots_dev = nullptr; }
    }
}

// ---- copy-engine peer reduction ------------------------------------------------
// The in-kernel spin could not rendezvous on this rig (one card never sees the other's
// flag, in VRAM or pinned host memory), so the exchange is issued from the host: both
// cards record an event after their partial, each waits on the peer's event, pulls the
// peer's partial with hipMemcpyPeerAsync, and adds it locally.
static float* g_recv[2] = {nullptr, nullptr};
static hipEvent_t g_ev[2][128];
static hipEvent_t g_ev2[2][128];
static int g_ar_slot = 0;
static bool g_ev_ready = false;

static void ar_link_init(Engine& E) {
    for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
        GXH(hipSetDevice(E.c[r].dev));
        GXH(hipMalloc((void**)&g_recv[r], (size_t)gx::tp2::kEmbd * sizeof(float)));
        for (int k = 0; k < 128; ++k) {
            GXH(hipEventCreateWithFlags(&g_ev[r][k], hipEventDisableTiming));
            GXH(hipEventCreateWithFlags(&g_ev2[r][k], hipEventDisableTiming));
        }
    }
    g_ar_slot = 0;
    g_ev_ready = true;
}

static double l2_of(Engine& E, int r, const float* d, int n, const char* tag) {
    GXH(hipSetDevice(E.c[r].dev));
    std::vector<float> h((size_t)n, 0.f);
    GXH(hipMemcpy(h.data(), d, (size_t)n * 4, hipMemcpyDeviceToHost));
    double s = 0.0;
    for (int i = 0; i < n; ++i) s += (double)h[i] * h[i];
    s = std::sqrt(s);
    std::printf("    [stage] card %d %-10s |.|=%.6g  [0]=%.6g\n", r, tag, s, (double)h[0]);
    return s;
}

static void ar2(Engine& E) {
    if constexpr (gx::ActiveSpec::kTP == 1) { (void)E; return; }
    const int slot = g_ar_slot & 127;
    for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
        GXH(hipSetDevice(E.c[r].dev));
        GXH(hipEventRecord(g_ev[r][slot], E.st[r]));
    }
    for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
        GXH(hipSetDevice(E.c[r].dev));
        GXH(hipStreamWaitEvent(E.st[r], g_ev[1 - r][slot], 0));
    }
    for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
        GXH(hipSetDevice(E.c[r].dev));
        GXH(hipMemcpyPeerAsync(g_recv[r], E.c[r].dev, E.c[1 - r].P.block_out, E.c[1 - r].dev,
                               (size_t)gx::tp2::kEmbd * sizeof(float), E.st[r]));
        gx::tp2::k_add2<<<20, 256, 0, E.st[r]>>>(E.c[r].P.block_out, E.c[r].P.block_out,
                                                 g_recv[r], gx::tp2::kEmbd);
    }
    ++g_ar_slot;
}

// ---- in-stream (graph-capturable) peer reduction ------------------------------------
// Same 96 exchanges per token, but issued by k_ar inside each card's stream, so the whole
// token is one launch sequence per card and capture into one HIP graph per card. The two
// graphs are launched back-to-back: neither launch blocks, so the in-kernel spin always
// meets its peer. (A host-issued copy between phases cannot be captured - that was the
// old Gate B "graph capture: SKIPPED".)
// Which parts of the token go into the captured graph (bench breakdown only; the real
// path always uses 31). bit0 phase0 (hc_read + GDN/QSA), bit1 AR, bit2 phase1 (hc_write +
// hc_read + MoE), bit3 phase2 (hc_write), bit4 head.
static int g_p2p_mode = 31;
static int g_pad = 0;   // 44.9: extra no-op launches per layer (floor probe)

static void enqueue_card_p2p(Engine& E, int r, gx::tp2::StepHook* hook) {
    Card& C = E.c[r];
    GXH(hipSetDevice(C.dev));
    // Â§44.30 bit 0: fold each half-layer's k_hc_write into the preceding k_ar and drop
    // phase 2 entirely (-96 launches per token).  Only for the full production graph.
    const bool fuse_hcw = (!hook && (gx::tp2::t2_mask() & 1) && (g_p2p_mode == 31));
    // Â§44.33 bit 1: when the GEMV producer epilogue owns the exchange (4 x 80 block geometry,
    // fp32 raw, no hcw fold, no profiling) the two k_ar launches disappear (-96 nodes/token).
    const bool fuse_ar = (fuse_hcw && (gx::s3_mask() & 2) && !C.P.ar_bf16 &&
                          (gx::tp2::ar_launch_blk(false) == gx::ActiveSpec::kArGroups) && !C.P.ar_prof);
    if ((g_p2p_mode & 1) && C.P.kv_pager.ring != nullptr && C.P.kv_pager_unspilled) {
        gxt3::k_kv_pager_bind_identity<<<1, 32, 0, E.st[r]>>>(C.P.kv_pager, C.P.cur_pos, 1);
    }
    for (int L = 0; L < g_nlayers; ++L) {
        bool ar0 = false, ar1 = false;
        if (g_p2p_mode & 1)
            ar0 = gx::tp2::tp2_layer_phase(C.P, C.lay_dev, C.lay_h.data(), C.conv_base,
                                           C.ssm_base, L, 0, E.st[r], hook, false, fuse_ar);
        if ((g_p2p_mode & 2) && !ar0)
            gx::tp2::tp2_ar(C.P, C.P.block_out, C.P.block_out, gx::tp2::kEmbd, 0,
                            fuse_hcw ? 1 : 0, E.st[r]);
        if (g_p2p_mode & 4)
            ar1 = gx::tp2::tp2_layer_phase(C.P, C.lay_dev, C.lay_h.data(), C.conv_base,
                                           C.ssm_base, L, 1, E.st[r], hook, fuse_hcw, fuse_ar);
        if ((g_p2p_mode & 2) && !ar1)
            gx::tp2::tp2_ar(C.P, C.P.block_out, C.P.block_out, gx::tp2::kEmbd, 0,
                            fuse_hcw ? 1 : 0, E.st[r]);
        if ((g_p2p_mode & 8) && !fuse_hcw)
            gx::tp2::tp2_layer_phase(C.P, C.lay_dev, C.lay_h.data(), C.conv_base, C.ssm_base,
                                     L, 2, E.st[r], hook);
        for (int q = 0; q < g_pad; ++q)
            gx::tp2::k_nop<<<8, 64, 0, E.st[r]>>>(C.P.errflag);
    }
    if (g_p2p_mode & 16) gx::tp2::tp2_head(C.P, E.st[r]);
}

static hipGraphExec_t g_gexec[2] = {nullptr, nullptr};
static hipGraph_t g_ggraph[2] = {nullptr, nullptr};
static int g_gexec_unspilled = -1;

static int* g_err_pin() {
    static int* p = []() {
        int* ptr = nullptr;
        // 32 ints (128 B): Card 0 uses [0..1] (cache line 0), Card 1 uses [16..17] (cache line 1)
        // for zero PCIe/cacheline false sharing under concurrent dual-GPU async D2H; legacy serial
        // callers using [0..3] remain untouched.
        GXH(hipHostMalloc((void**)&ptr, 32 * sizeof(int),
                          hipHostMallocPortable | hipHostMallocMapped | hipHostMallocCoherent));
        for (int i = 0; i < 32; ++i) ptr[i] = 0;
        return ptr;
    }();
    return p;
}

// Wave D2: portable pinned single-token staging [kD + kEmbd] floats (51.2 KiB, read-only during GPU launch).
static float* g_push_pin() {
    static float* p = []() {
        float* ptr = nullptr;
        GXH(hipHostMalloc((void**)&ptr, (size_t)(kD + kEmbd) * sizeof(float), hipHostMallocPortable));
        std::memset(ptr, 0, (size_t)(kD + kEmbd) * sizeof(float));
        return ptr;
    }();
    return p;
}

static inline bool d2_par_launch_enabled() {
    static const bool on = []() {
        const char* e = std::getenv("GX_D2_PAR_LAUNCH");
        return !(e && e[0] == '0');
    }();
    return on;
}

// Persistent 1-thread dual-GPU launcher (Dekker-safe seq_cst wakeup, 0% idle CPU, <0.5 us hot wakeup).
// Eliminates serial hipGraphLaunch 127.5 us L=0 Card-0 spin skew + serial H2D/D2H round-trips.
struct DualLaunchHelper {
    using Fn = hipError_t (*)(void*);
    std::mutex mu;
    std::condition_variable cv;
    std::atomic<uint64_t> req{0};
    std::atomic<uint64_t> ack{0};
    std::atomic<bool> stop{false};
    std::atomic<bool> sleeping{false};
    Fn fn = nullptr;
    void* arg = nullptr;
    hipError_t res = hipSuccess;
    std::thread th;

    DualLaunchHelper() { th = std::thread([this]() { loop(); }); }
    ~DualLaunchHelper() {
        stop.store(true, std::memory_order_seq_cst);
        {
            std::lock_guard<std::mutex> lk(mu);
        }
        cv.notify_one();
        if (th.joinable()) th.join();
    }
    void loop() {
        uint64_t done = 0;
        for (;;) {
            uint64_t r = req.load(std::memory_order_acquire);
            if (r == done) {
                int spins = 0;
                while (r == done && !stop.load(std::memory_order_acquire) && spins < 8000) {
#if defined(__x86_64__)
                    _mm_pause();
#endif
                    ++spins;
                    r = req.load(std::memory_order_acquire);
                }
                if (r == done) {
                    std::unique_lock<std::mutex> lk(mu);
                    sleeping.store(true, std::memory_order_seq_cst);
                    cv.wait(lk, [&]() {
                        return req.load(std::memory_order_seq_cst) != done ||
                               stop.load(std::memory_order_seq_cst);
                    });
                    sleeping.store(false, std::memory_order_release);
                    r = req.load(std::memory_order_acquire);
                }
            }
            if (r == done && stop.load(std::memory_order_acquire)) break;
            res = fn(arg);
            done = r;
            ack.store(done, std::memory_order_release);
        }
    }
    hipError_t run_parallel(Fn fn0, void* a0, Fn fn1, void* a1) {
        fn = fn1;
        arg = a1;
        const uint64_t next = req.load(std::memory_order_relaxed) + 1ull;
        req.store(next, std::memory_order_seq_cst);
        if (sleeping.load(std::memory_order_seq_cst)) {
            std::lock_guard<std::mutex> lk(mu);
            cv.notify_one();
        }
        const hipError_t e0 = fn0(a0);
        while (ack.load(std::memory_order_acquire) < next) {
#if defined(__x86_64__)
            _mm_pause();
#endif
        }
        return (e0 != hipSuccess) ? e0 : res;
    }
};

static DualLaunchHelper& g_dual_launch() {
    static DualLaunchHelper h;
    return h;
}

static bool p2p_capture(Engine& E) {
    for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
        GXH(hipSetDevice(E.c[r].dev));
        GXH(hipStreamSynchronize(E.st[r]));
        if (g_gexec[r]) { if (E.od[r]) E.od[r]->forget(g_gexec[r]); GXH(hipGraphExecDestroy(g_gexec[r])); g_gexec[r] = nullptr; }
        if (g_ggraph[r]) { GXH(hipGraphDestroy(g_ggraph[r])); g_ggraph[r] = nullptr; }
    }
    const bool allow_bp4 =
        gx_bp4::bp4_enabled() && !g_dice_cfg.is_stochastic() && !g_bp4_disable_serve &&
        (E.c[0].P.head_type == gx::kT_Q8_0) && E.c[0].bp4.ready &&
        (gx::ActiveSpec::kTP == 1 || E.c[1].bp4.ready);
    for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
        GXH(hipSetDevice(E.c[r].dev));
        GXH(hipStreamSynchronize(E.st[r]));
        E.c[r].P.bp4_greedy = allow_bp4 ? 1 : 0;
        GXH(hipStreamBeginCapture(E.st[r], hipStreamCaptureModeThreadLocal));
        enqueue_card_p2p(E, r, nullptr);
        GXH(hipStreamEndCapture(E.st[r], &g_ggraph[r]));
        E.c[r].P.bp4_greedy = 0;
        size_t nn = 0;
        GXH(hipGraphGetNodes(g_ggraph[r], nullptr, &nn));
        GXH(hipGraphInstantiate(&g_gexec[r], g_ggraph[r], nullptr, nullptr, 0));
        if (E.od[r]) E.od[r]->note(g_gexec[r], nn);
    }
    g_gexec_unspilled = E.c[0].P.kv_pager_unspilled;
    size_t nodes = 0;
    GXH(hipGraphGetNodes(g_ggraph[0], nullptr, &nodes));
    std::printf("  p2p graphs captured: %zu nodes per card\n", nodes);
    return true;
}

static inline void kv_pager_commit_pos(Engine& E, int cpos) {
    (void)E;
    for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
        if (g_kv_pager[r] != nullptr) g_kv_pager[r]->set_committed_pos(cpos);
    }
}

static inline void kv_pager_rewind_pos(Engine& E, int new_pos) {
    for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
        if (gx::tp2::dc_box::enabled() && E.c[r].P.idx_on == 0 && gx::tp2::dc_box::rank_ready(r) &&
            new_pos > 0 && (new_pos & (gx::tp2::dc_box::kPageToks - 1)) != 0) {
            GXH(hipSetDevice(E.c[r].dev));
            gx::tp2::dc_box::launch_rewind_all<gx::ActiveSpec>(E.c[r].P, new_pos, E.st[r]);
            GXH(hipStreamSynchronize(E.st[r]));
        }
        if (g_kv_pager[r] != nullptr) g_kv_pager[r]->rewind_committed_pos(new_pos);
    }
}

static inline bool kv_pager_has_io_error() {
    for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
        if (g_kv_pager[r] != nullptr && g_kv_pager[r]->has_io_error()) return true;
    }
    return false;
}

static inline bool kv_pager_has_spilled(int r) {
    return (r >= 0 && r < gx::ActiveSpec::kTP && g_kv_pager[r] != nullptr) &&
           g_kv_pager[r]->has_spilled();
}

static inline bool kv_pager_can_identity(int r) {
    return (r >= 0 && r < gx::ActiveSpec::kTP && g_kv_pager[r] != nullptr) &&
           g_kv_pager[r]->can_use_identity();
}

static inline void kv_pager_mark_identity_broken(int r) {
    if (r >= 0 && r < gx::ActiveSpec::kTP && g_kv_pager[r] != nullptr) {
        g_kv_pager[r]->mark_identity_broken();
    }
}

static inline bool kv_pager_can_fast_unspilled(const Engine& E, int pos0, int T) {
    if (E.c[0].P.kv_pager.ring == nullptr) return false;
    static const bool disabled = []() {
        const char* e = std::getenv("GX_KV_PAGER_NO_FAST");
        return e && e[0] == '1';
    }();
    if (disabled) return false;
    const int cap = E.c[0].P.kv_pager.vram_pages * gxt3::kPageToks;
    if (pos0 < 0 || T < 0 || (pos0 + T) > cap) return false;
    for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
        if (g_kv_pager[r] == nullptr || !g_kv_pager[r]->can_use_identity()) return false;
    }
    return true;
}

static inline int kv_pager_sync_decode_mode(Engine& E, int pos0, int T) {
    if (E.c[0].P.kv_pager.ring == nullptr) {
        for (int r = 0; r < gx::ActiveSpec::kTP; ++r) E.c[r].P.kv_pager_unspilled = 0;
        return 0;
    }
    const int want = kv_pager_can_fast_unspilled(E, pos0, T) ? 1 : 0;
    for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
        E.c[r].P.kv_pager_unspilled = want;
        if (!want && g_kv_pager[r] != nullptr) g_kv_pager[r]->mark_identity_broken();
    }
    return want;
}

static inline void kv_pager_shutdown_all() {
    for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
        if (g_kv_pager[r] == nullptr) continue;
        g_kv_pager[r]->print_stats("3-tier KV pager");
        g_kv_pager[r]->shutdown();
        delete g_kv_pager[r];
        g_kv_pager[r] = nullptr;
    }
    gx::tp2::w6c_idx::dec_sel2_free_all();
    gx::tp2::dc_box::free_all();
}

static bool run_token_graph(Engine& E, int64_t tok, int pos, RunOut* out) {
    const int want_unsp = kv_pager_sync_decode_mode(E, pos, 1);
    if (!g_gexec[0] || g_gexec_unspilled != want_unsp) {
        if (!p2p_capture(E)) return false;
    }
    E.hist.push_back(tok);
    int* ep = g_err_pin();
    int err = 0, err1 = 0, ar0 = 0, ar1 = 0;
    if (gx::ActiveSpec::kTP > 1 && d2_par_launch_enabled()) {
        float* pin = g_push_pin();
        float* e_pin = pin;
        float* pe_pin = pin + kD;
        prep_token_host(E, tok, true, e_pin, pe_pin);
        struct T1Ctx {
            Engine* E;
            int r;
            const float* e_pin;
            const float* pe_pin;
            int* ep_slot;
        };
        auto run_card = [](void* vp) -> hipError_t {
            const T1Ctx* c = static_cast<const T1Ctx*>(vp);
            const int r = c->r;
            hipError_t e = hipSetDevice(c->E->c[r].dev);
            if (e == hipSuccess)
                e = hipMemcpyAsync(c->E->c[r].P.R, c->e_pin, (size_t)kD * 4,
                                   hipMemcpyHostToDevice, c->E->st[r]);
            if (e == hipSuccess)
                e = hipMemcpyAsync(c->E->c[r].P.ple_emb, c->pe_pin, (size_t)kEmbd * 4,
                                   hipMemcpyHostToDevice, c->E->st[r]);
            if (e == hipSuccess) e = gx_launch_graph(*c->E, r, g_gexec[r]);
            if (e == hipSuccess)
                e = hipMemcpyAsync(c->ep_slot + 0, c->E->c[r].P.errflag, 4,
                                   hipMemcpyDeviceToHost, c->E->st[r]);
            if (e == hipSuccess)
                e = hipMemcpyAsync(c->ep_slot + 1, c->E->c[r].P.ar_round, 4,
                                   hipMemcpyDeviceToHost, c->E->st[r]);
            if (e == hipSuccess) e = hipStreamSynchronize(c->E->st[r]);
            return e;
        };
        T1Ctx c0{&E, 0, e_pin, pe_pin, ep + 0};
        T1Ctx c1{&E, 1, e_pin, pe_pin, ep + 16};
        for (int r = 0; r < gx::ActiveSpec::kTP; ++r) gx_prepare_graph(E, r, g_gexec[r]);
        GXH(g_dual_launch().run_parallel(run_card, &c0, run_card, &c1));
        err = ep[0]; ar0 = ep[1];
        err1 = ep[16]; ar1 = ep[17];
    } else {
        push_token(E, tok, true);
        for (int r = 0; r < gx::ActiveSpec::kTP; ++r) gx_prepare_graph(E, r, g_gexec[r]);
        for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
            GXH(hipSetDevice(E.c[r].dev));
            GXH(gx_launch_graph(E, r, g_gexec[r]));
        }
        for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
            GXH(hipSetDevice(E.c[r].dev));
            GXH(hipStreamSynchronize(E.st[r]));
        }
        GXH(hipSetDevice(E.c[0].dev));
        GXH(hipMemcpy(ep + 0, E.c[0].P.errflag, 4, hipMemcpyDeviceToHost));
        GXH(hipMemcpy(ep + 2, E.c[0].P.ar_round, 4, hipMemcpyDeviceToHost));
        err = ep[0]; ar0 = ep[2]; err1 = 0; ar1 = ar0;
        if constexpr (gx::ActiveSpec::kTP > 1) {
            GXH(hipSetDevice(E.c[1].dev));
            GXH(hipMemcpy(ep + 1, E.c[1].P.errflag, 4, hipMemcpyDeviceToHost));
            GXH(hipMemcpy(ep + 3, E.c[1].P.ar_round, 4, hipMemcpyDeviceToHost));
            err1 = ep[1]; ar1 = ep[3];
        }
    }
    if (err || err1 || ar0 != ar1 || kv_pager_has_io_error()) {
        std::printf("!! p2p/pager problem at pos %d: err=%d/%d ar_round=%d/%d io_err=%d\n", pos,
                    err, err1, ar0, ar1, (int)kv_pager_has_io_error());
        return false;
    }
    kv_pager_commit_pos(E, pos + 1);
    if (out) read_logits(E, out->logits);
    E.dev_cur_pos = pos + 1;
    return true;
}

// §54 (v0.2.1): Read a single row `row` (0..T-1) of batched logits via pinned staging (GUARDRAILS §1.9).
static void read_logits_batch_row(Engine& E, int row, std::vector<float>& out) {
    if (!g_logits_pin)
        GXH(hipHostMalloc((void**)&g_logits_pin, (size_t)kNVocab * sizeof(float),
                          hipHostMallocPortable | hipHostMallocMapped));
    out.resize(kNVocab);
    for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
        GXH(hipSetDevice(E.c[r].dev));
        GXH(hipMemcpy(g_logits_pin + (size_t)r * kHeadRowsLoc,
                      E.c[r].bs.logits_loc + (int64_t)row * kHeadRowsLoc,
                      (size_t)kHeadRowsLoc * 4, hipMemcpyDeviceToHost));
    }
    std::memcpy(out.data(), g_logits_pin, (size_t)kNVocab * sizeof(float));
}

// §54 (v0.2.1): RAII O(1) swap between E.hist and a per-slot token history vector.
struct HistSwapGuard {
    std::vector<int64_t>& a;
    std::vector<int64_t>& b;
    HistSwapGuard(std::vector<int64_t>& x, std::vector<int64_t>& y) : a(x), b(y) { a.swap(b); }
    ~HistSwapGuard() { a.swap(b); }
};

// §54 (v0.2.1): Lazy per-slot T=1 captured graphs for solo survivor slots `s > 0`
// (Slot 0 always uses the untouched `g_gexec[r]` fast path!).
static hipGraphExec_t g_gexec_slot[gx::tp2::kMaxBatchSlots][2] = {{nullptr}};
static hipGraph_t     g_ggraph_slot[gx::tp2::kMaxBatchSlots][2] = {{nullptr}};

static bool p2p_capture_slot(Engine& E, int slot) {
    if (slot == 0) return p2p_capture(E);
    if (slot < 1 || slot >= E.max_batch) return false;
    for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
        GXH(hipSetDevice(E.c[r].dev));
        GXH(hipStreamSynchronize(E.st[r]));
        if (g_gexec_slot[slot][r]) {
            if (E.od[r]) E.od[r]->forget(g_gexec_slot[slot][r]);
            GXH(hipGraphExecDestroy(g_gexec_slot[slot][r]));
            g_gexec_slot[slot][r] = nullptr;
        }
        if (g_ggraph_slot[slot][r]) {
            GXH(hipGraphDestroy(g_ggraph_slot[slot][r]));
            g_ggraph_slot[slot][r] = nullptr;
        }
    }
    SlotBindGuard bind(E, slot);
    const bool allow_bp4 =
        gx_bp4::bp4_enabled() && !g_dice_cfg.is_stochastic() && !g_bp4_disable_serve &&
        (E.c[0].P.head_type == gx::kT_Q8_0) && E.c[0].bp4.ready &&
        (gx::ActiveSpec::kTP == 1 || E.c[1].bp4.ready);
    for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
        GXH(hipSetDevice(E.c[r].dev));
        GXH(hipStreamSynchronize(E.st[r]));
        E.c[r].P.bp4_greedy = allow_bp4 ? 1 : 0;
        GXH(hipStreamBeginCapture(E.st[r], hipStreamCaptureModeThreadLocal));
        enqueue_card_p2p(E, r, nullptr);
        GXH(hipStreamEndCapture(E.st[r], &g_ggraph_slot[slot][r]));
        E.c[r].P.bp4_greedy = 0;
        size_t nn = 0;
        GXH(hipGraphGetNodes(g_ggraph_slot[slot][r], nullptr, &nn));
        GXH(hipGraphInstantiate(&g_gexec_slot[slot][r], g_ggraph_slot[slot][r], nullptr, nullptr, 0));
        if (E.od[r]) E.od[r]->note(g_gexec_slot[slot][r], nn);
    }
    return true;
}

// §54 (v0.2.1): Run a single graphed T=1 step on `slot` (0..max_batch-1) using `slot_hist`.
// Slot 0 executes the untouched `run_token_graph` fast path; slots > 0 use lazy per-slot graphs.
static bool run_token_slot_graph(Engine& E, int slot, int64_t tok, int pos,
                                 std::vector<int64_t>& slot_hist) {
    if (slot < 0 || slot >= E.max_batch) return false;
    sync_dev_pos(E, pos);
    HistSwapGuard hguard(E.hist, slot_hist);
    if (slot == 0) {
        if (E.bound_slot != 0) slot_bind(E, 0);
        return run_token_graph(E, tok, pos, nullptr);
    }
    if (!g_gexec_slot[slot][0]) {
        if (!p2p_capture_slot(E, slot)) return false;
    }
    E.hist.push_back(tok);
    int* ep = g_err_pin();
    int err = 0, err1 = 0, ar0 = 0, ar1 = 0;
    if (gx::ActiveSpec::kTP > 1 && d2_par_launch_enabled()) {
        float* pin = g_push_pin();
        float* e_pin = pin;
        float* pe_pin = pin + kD;
        prep_token_host(E, tok, true, e_pin, pe_pin);
        struct T1SlotCtx {
            Engine* E;
            int r;
            int slot;
            const float* e_pin;
            const float* pe_pin;
            int* ep_slot;
        };
        auto run_card = [](void* vp) -> hipError_t {
            const T1SlotCtx* c = static_cast<const T1SlotCtx*>(vp);
            const int r = c->r;
            hipError_t e = hipSetDevice(c->E->c[r].dev);
            if (e == hipSuccess)
                e = hipMemcpyAsync(c->E->c[r].P.R, c->e_pin, (size_t)kD * 4,
                                   hipMemcpyHostToDevice, c->E->st[r]);
            if (e == hipSuccess)
                e = hipMemcpyAsync(c->E->c[r].P.ple_emb, c->pe_pin, (size_t)kEmbd * 4,
                                   hipMemcpyHostToDevice, c->E->st[r]);
            if (e == hipSuccess) e = gx_launch_graph(*c->E, r, g_gexec_slot[c->slot][r]);
            if (e == hipSuccess)
                e = hipMemcpyAsync(c->ep_slot + 0, c->E->c[r].P.errflag, 4,
                                   hipMemcpyDeviceToHost, c->E->st[r]);
            if (e == hipSuccess)
                e = hipMemcpyAsync(c->ep_slot + 1, c->E->c[r].P.ar_round, 4,
                                   hipMemcpyDeviceToHost, c->E->st[r]);
            if (e == hipSuccess) e = hipStreamSynchronize(c->E->st[r]);
            return e;
        };
        T1SlotCtx c0{&E, 0, slot, e_pin, pe_pin, ep + 0};
        T1SlotCtx c1{&E, 1, slot, e_pin, pe_pin, ep + 16};
        for (int r = 0; r < gx::ActiveSpec::kTP; ++r) gx_prepare_graph(E, r, g_gexec_slot[slot][r]);
        GXH(g_dual_launch().run_parallel(run_card, &c0, run_card, &c1));
        err = ep[0]; ar0 = ep[1];
        err1 = ep[16]; ar1 = ep[17];
    } else {
        push_token(E, tok, true);
        for (int r = 0; r < gx::ActiveSpec::kTP; ++r) gx_prepare_graph(E, r, g_gexec_slot[slot][r]);
        for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
            GXH(hipSetDevice(E.c[r].dev));
            GXH(gx_launch_graph(E, r, g_gexec_slot[slot][r]));
        }
        for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
            GXH(hipSetDevice(E.c[r].dev));
            GXH(hipStreamSynchronize(E.st[r]));
        }
        GXH(hipSetDevice(E.c[0].dev));
        GXH(hipMemcpy(ep + 0, E.c[0].P.errflag, 4, hipMemcpyDeviceToHost));
        GXH(hipMemcpy(ep + 2, E.c[0].P.ar_round, 4, hipMemcpyDeviceToHost));
        err = ep[0]; ar0 = ep[2]; err1 = 0; ar1 = ar0;
        if constexpr (gx::ActiveSpec::kTP > 1) {
            GXH(hipSetDevice(E.c[1].dev));
            GXH(hipMemcpy(ep + 1, E.c[1].P.errflag, 4, hipMemcpyDeviceToHost));
            GXH(hipMemcpy(ep + 3, E.c[1].P.ar_round, 4, hipMemcpyDeviceToHost));
            err1 = ep[1]; ar1 = ep[3];
        }
    }
    if (err || err1 || ar0 != ar1) {
        std::printf("!! slot %d p2p error at pos %d: err=%d/%d ar_round=%d/%d\n",
                    slot, pos, err, err1, ar0, ar1);
        return false;
    }
    E.dev_cur_pos = pos + 1;
    return true;
}

// Self-test of the peer reduction: card r holds 1000*r + 1 everywhere, so after the
// exchange both cards must hold 1001 everywhere.
static void ar_selftest(Engine& E) {
    if constexpr (gx::ActiveSpec::kTP == 1) { (void)E; return; }
    if (!g_ev_ready) ar_link_init(E);
    for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
        GXH(hipSetDevice(E.c[r].dev));
        std::vector<float> h((size_t)gx::tp2::kEmbd, 64.f * r + 1.f);
        GXH(hipMemcpy(E.c[r].P.block_out, h.data(), h.size() * 4, hipMemcpyHostToDevice));
    }
    // Production path: the in-stream peer-read reduction, launched back to back on the two
    // card streams so neither launch blocks (same pattern the captured graphs use).
    for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
        GXH(hipSetDevice(E.c[r].dev));
        gx::tp2::tp2_ar(E.c[r].P, E.c[r].P.block_out, E.c[r].P.block_out, gx::tp2::kEmbd,
                        0, 0, E.st[r]);
    }
    for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
        GXH(hipSetDevice(E.c[r].dev));
        GXH(hipStreamSynchronize(E.st[r]));
        std::vector<float> h((size_t)gx::tp2::kEmbd, 0.f);
        GXH(hipMemcpy(h.data(), E.c[r].P.block_out, h.size() * 4, hipMemcpyDeviceToHost));
        std::printf("  ar self-test card %d: [0]=%.1f [1]=%.1f [2559]=%.1f (expect 66.0)\n",
                    r, h[0], h[1], h[(size_t)gx::tp2::kEmbd - 1]);
        gate(h[0] == 66.f && h[1] == 66.f && h[(size_t)gx::tp2::kEmbd - 1] == 66.f,
             "AR self-test", std::string("card ") + std::to_string(r) + " v " + std::to_string(h[0]));
    }
}

// One token through both cards.  Un-captured path (dump == true) runs layer by
// layer with the tap hook; the captured path is one graph launch per card.
static bool run_token(Engine& E, int64_t tok, int pos, bool captured, RunOut* out) {
    (void)kv_pager_sync_decode_mode(E, pos, 1);
    E.hist.push_back(tok);   // push FIRST: push_token reads hist[n-2]/hist[n-3] like the oracle
    push_token(E, tok, true);
    TapHook hook;
    hook.E = &E;
    hook.out = out;
    hook.pos = pos;
    for (int r = 0; r < gx::ActiveSpec::kTP; ++r) GXH(hipSetDevice(E.c[r].dev));
    (void)captured;
    if (!g_ev_ready) ar_link_init(E);
    // Host-launched twin of run_token_graph: same kernels, same in-stream peer-read AR, just
    // not captured. Both cards are enqueued without blocking, so the spinning k_ar always
    // meets its peer, and the token is bit-identical to the captured path by construction.
    g_p2p_mode = 31;
    if (out) {
        // Tap run: interleave the two cards at every phase boundary. The tap hook synchronises
        // its device while it runs, so neither card may be left spinning on its peer at that
        // moment - a strictly per-card enqueue would deadlock (the peer's k_ar is not enqueued
        // yet), which is exactly what used to happen before the interleaved order.
        for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
            if (E.c[r].P.kv_pager.ring != nullptr && E.c[r].P.kv_pager_unspilled) {
                GXH(hipSetDevice(E.c[r].dev));
                gxt3::k_kv_pager_bind_identity<<<1, 32, 0, E.st[r]>>>(
                    E.c[r].P.kv_pager, E.c[r].P.cur_pos, 1);
            }
        }
        for (int L = 0; L < g_nlayers; ++L) {
            for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
                GXH(hipSetDevice(E.c[r].dev));
                gx::tp2::tp2_layer_phase(E.c[r].P, E.c[r].lay_dev, E.c[r].lay_h.data(),
                                         E.c[r].conv_base, E.c[r].ssm_base, L, 0, E.st[r], &hook);
            }
            for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
                GXH(hipSetDevice(E.c[r].dev));
                gx::tp2::tp2_ar(E.c[r].P, E.c[r].P.block_out, E.c[r].P.block_out,
                                gx::tp2::kEmbd, 0, 0, E.st[r]);
            }
            for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
                GXH(hipSetDevice(E.c[r].dev));
                gx::tp2::tp2_layer_phase(E.c[r].P, E.c[r].lay_dev, E.c[r].lay_h.data(),
                                         E.c[r].conv_base, E.c[r].ssm_base, L, 1, E.st[r], &hook);
            }
            for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
                GXH(hipSetDevice(E.c[r].dev));
                gx::tp2::tp2_ar(E.c[r].P, E.c[r].P.block_out, E.c[r].P.block_out,
                                gx::tp2::kEmbd, 0, 0, E.st[r]);
            }
            for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
                GXH(hipSetDevice(E.c[r].dev));
                gx::tp2::tp2_layer_phase(E.c[r].P, E.c[r].lay_dev, E.c[r].lay_h.data(),
                                         E.c[r].conv_base, E.c[r].ssm_base, L, 2, E.st[r], nullptr);
            }
        }
        for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
            GXH(hipSetDevice(E.c[r].dev));
            gx::tp2::tp2_head(E.c[r].P, E.st[r]);
        }
    } else {
        for (int r = 0; r < gx::ActiveSpec::kTP; ++r) enqueue_card_p2p(E, r, nullptr);
    }
    for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
        GXH(hipSetDevice(E.c[r].dev));
        GXH(hipStreamSynchronize(E.st[r]));
    }
    int* ep = g_err_pin();
    GXH(hipSetDevice(E.c[0].dev));
    GXH(hipMemcpy(ep + 0, E.c[0].P.errflag, 4, hipMemcpyDeviceToHost));
    GXH(hipMemcpy(ep + 2, E.c[0].P.ar_round, 4, hipMemcpyDeviceToHost));
    int err = ep[0], err1 = 0, ar0 = ep[2], ar1 = ar0;
    if constexpr (gx::ActiveSpec::kTP > 1) {
        GXH(hipSetDevice(E.c[1].dev));
        GXH(hipMemcpy(ep + 1, E.c[1].P.errflag, 4, hipMemcpyDeviceToHost));
        GXH(hipMemcpy(ep + 3, E.c[1].P.ar_round, 4, hipMemcpyDeviceToHost));
        err1 = ep[1]; ar1 = ep[3];
    }
    if (err || err1 || kv_pager_has_io_error()) {
        std::printf("!! peer/pager error (errflag) at pos %d: err[0]=%d err[1]=%d ar_round[0]=%d ar_round[1]=%d io_err=%d\n",
                    pos, err, err1, ar0, ar1, (int)kv_pager_has_io_error());
        std::printf("   flags: c0[0..3]=%u %u %u %u  c1[0..3]=%u %u %u %u\n",
                    g_flag_base ? g_flag_base[0] : 0u, g_flag_base ? g_flag_base[1] : 0u,
                    g_flag_base ? g_flag_base[2] : 0u, g_flag_base ? g_flag_base[3] : 0u,
                    g_flag_peer_base ? g_flag_peer_base[0] : 0u, g_flag_peer_base ? g_flag_peer_base[1] : 0u,
                    g_flag_peer_base ? g_flag_peer_base[2] : 0u, g_flag_peer_base ? g_flag_peer_base[3] : 0u);
        return false;
    }
    kv_pager_commit_pos(E, pos + 1);
    if (out) read_logits(E, out->logits);
    E.dev_cur_pos = pos + 1;
    return true;
}

// ---------------------------------------------------------------- Â§44.18 batched verify pass
// The T>1 forward lives in kernels/tp2_batch.hip; this is the harness half: push T tokens into
// the T-deep slots, drive the three phases with the peer exchange between them, and read back one
// logits row per token so it can be compared against T sequential T=1 steps.
static void set_pos(Engine& E, int pos) {
    for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
        GXH(hipSetDevice(E.c[r].dev));
        GXH(hipMemcpy(E.c[r].P.cur_pos, &pos, sizeof(int), hipMemcpyHostToDevice));
    }
    E.dev_cur_pos = pos;
}

// Same math as push_token, but into batch slot `t` (S.R[t] / S.ple_emb[t]).
static void push_token_b(Engine& E, int64_t tok, int t) {
    const int64_t rb = gx::row_bytes(E.tok_emb.type, kEmbd);
    float* e = E.emb_host.data();
    gx::dequant_row(E.tok_emb.type, E.tok_emb.p + tok * rb, e, kEmbd);
    for (int c = 1; c < kHc; ++c)
        std::memcpy(e + (size_t)c * kEmbd, e, (size_t)kEmbd * 4);
    for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
        GXH(hipSetDevice(E.c[r].dev));
        GXH(hipMemcpy(E.c[r].bs.R + (int64_t)t * kD, e, (size_t)kD * 4, hipMemcpyHostToDevice));
    }
    const int64_t n = (int64_t)E.hist.size();
    const int64_t c1 = (n >= 2) ? E.hist[(size_t)(n - 2)] : -1;
    const int64_t c2 = (n >= 3) ? E.hist[(size_t)(n - 3)] : -1;
    ple::Ctx ctx(tok);
    ctx.c[1] = (c1 < 0 || c1 == ple::kPleEos) ? ple::kPleEos : c1;
    ctx.c[2] = (ctx.c[1] == ple::kPleEos || c2 < 0 || c2 == ple::kPleEos) ? ple::kPleEos : c2;
    int64_t rows[16];
    ple::rows_for(ctx, E.heads, rows);
    float* pe = E.ple_emb.data();
    ple_read_rows(E, rows, ple::kHeads, pe);
    for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
        GXH(hipSetDevice(E.c[r].dev));
        GXH(hipMemcpy(E.c[r].bs.ple_emb + (int64_t)t * kEmbd, pe, (size_t)kEmbd * 4,
                      hipMemcpyHostToDevice));
    }
}

// One batched verify window over T tokens starting at absolute position pos0.
// Leaves cur_pos = pos0 + T on both cards (exactly what T sequential k_step_end calls would do)
// and, when `logits` is set, returns T rows of kNVocab logits.
static bool run_batch(Engine& E, const int64_t* toks, int T, int pos0,
                      std::vector<std::vector<float>>* logits, double* ms) {
    if (T < 2 || T > kMaxT) {
        std::printf("run_batch: T=%d out of range\n", T);
        return false;
    }
    (void)kv_pager_sync_decode_mode(E, pos0, T);
    std::vector<Args> Pa[2];
    std::vector<int> posv((size_t)T);
    for (int t = 0; t < T; ++t) posv[(size_t)t] = pos0 + t;
    for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
        GXH(hipSetDevice(E.c[r].dev));
        Pa[r].resize((size_t)T);
        for (int t = 0; t < T; ++t) Pa[r][(size_t)t] = batch_args(E.c[r].P, E.c[r].bs, t);
        GXH(hipMemcpy(E.c[r].bs.pos, posv.data(), (size_t)T * sizeof(int),
                      hipMemcpyHostToDevice));
        GXH(hipMemset(E.c[r].bs.pos + T, 0, 0));
    }
    if (g_bt_dbg) {   // batched-GEMV self-test: same activation through the T=1 and the T=2 launcher
        std::vector<float> xv((size_t)kEmbd);
        for (int i = 0; i < kEmbd; ++i) xv[(size_t)i] = std::sin(0.01f * (float)i) * 2.0f;
        for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
            GXH(hipSetDevice(E.c[r].dev));
            Args& A0 = Pa[r][0];
            float* tmp = E.c[r].bs.logits_loc;   // scratch, rewritten by the head later
            GXH(hipMemcpy(E.c[r].bs.mixed, xv.data(), (size_t)kEmbd * 4, hipMemcpyHostToDevice));
            GXH(hipMemcpy(E.c[r].bs.mixed + kEmbd, xv.data(), (size_t)kEmbd * 4,
                          hipMemcpyHostToDevice));
            tq8(E.c[r].lay_h[0].qkv8, E.c[r].bs.mixed, tmp, kGdnQkvLoc, kEmbd, E.st[r], "dbg");
            tq8_b(E.c[r].lay_h[0].qkv8, E.c[r].bs.mixed, E.c[r].bs.qkv, kGdnQkvLoc, kEmbd, 2, kEmbd, kGdnQkvLoc,
                  E.st[r]);
            GXH(hipStreamSynchronize(E.st[r]));
            std::vector<float> va((size_t)kGdnQkvLoc), vb((size_t)kGdnQkvLoc);
            GXH(hipMemcpy(va.data(), tmp, (size_t)kGdnQkvLoc * 4, hipMemcpyDeviceToHost));
            GXH(hipMemcpy(vb.data(), E.c[r].bs.qkv, (size_t)kGdnQkvLoc * 4,
                          hipMemcpyDeviceToHost));
            const Cmp c = compare(vb.data(), va.data(), kGdnQkvLoc);
            std::printf("  gemv selftest card %d: cos %.8f maxabs %.6f l2 %.4f/%.4f\n", r, c.cos,
                        c.maxabs, c.l2a, c.l2b);
            for (int i = 0; i < 4; ++i)
                std::printf("    row %d: a %10.6f  b %10.6f  ratio %.4f\n", i, va[(size_t)i],
                            vb[(size_t)i],
                            va[(size_t)i] != 0.0f ? vb[(size_t)i] / va[(size_t)i] : 0.0f);
            std::printf("    qkv8 dm16 %d q %d dm %d\n", E.c[r].lay_h[0].qkv8.dm16,
                        E.c[r].lay_h[0].qkv8.q != nullptr, E.c[r].lay_h[0].qkv8.dm != nullptr);
            // xstride = 0: both tokens read the SAME activation, so both rows must be identical
            tq8_b(E.c[r].lay_h[0].qkv8, E.c[r].bs.mixed, E.c[r].bs.qkv, kGdnQkvLoc, kEmbd, 2, 0,
                  kGdnQkvLoc, E.st[r]);
            GXH(hipStreamSynchronize(E.st[r]));
            std::vector<float> vc((size_t)2 * kGdnQkvLoc);
            GXH(hipMemcpy(vc.data(), E.c[r].bs.qkv, (size_t)2 * kGdnQkvLoc * 4,
                          hipMemcpyDeviceToHost));
            const Cmp cc = compare(vc.data() + kGdnQkvLoc, vc.data(), kGdnQkvLoc);
            std::printf("    xstride0 row0-vs-row1: cos %.8f maxabs %.6f\n", cc.cos, cc.maxabs);
            const Cmp c0 = compare(vc.data(), va.data(), kGdnQkvLoc);
            std::printf("    xstride0 row0 vs T=1: cos %.8f l2 %.4f/%.4f\n", c0.cos, c0.l2a,
                        c0.l2b);
        }
    }
    static int64_t hist_mark = 0;
    (void)hist_mark;
    for (int t = 0; t < T; ++t) {
        E.hist.push_back(toks[t]);
        push_token_b(E, toks[t], t);
    }
    hipEvent_t ev[2] = {nullptr, nullptr};
    if (ms) {
        GXH(hipSetDevice(E.c[0].dev));   // events bind to the device current at hipEventCreate
        GXH(hipEventCreate(&ev[0]));
        GXH(hipEventCreate(&ev[1]));
        GXH(hipEventRecord(ev[0], E.st[0]));
    }
    for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
        if (Pa[r][0].kv_pager.ring != nullptr && Pa[r][0].kv_pager_unspilled) {
            GXH(hipSetDevice(E.c[r].dev));
            gxt3::k_kv_pager_bind_identity<<<1, 32, 0, E.st[r]>>>(
                Pa[r][0].kv_pager, E.c[r].bs.pos, T);
        }
    }
    const int NL = g_nlayers;
    for (int L = 0; L < NL; ++L) {
        bool ar0[2] = {false, false};
        for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
            GXH(hipSetDevice(E.c[r].dev));
            ar0[r] = tp2_layer_phase_b(Pa[r].data(), T, E.c[r].lay_dev, E.c[r].lay_h.data(),
                                       E.c[r].conv_base, E.c[r].ssm_base, E.c[r].P.kc, E.c[r].P.vc,
                                       L, 0, E.st[r], E.c[r].bs, nullptr, false, true);
        }
        for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {   // Â§44.19: ONE batched exchange per half-layer
            if (ar0[r]) continue;
            GXH(hipSetDevice(E.c[r].dev));
            tp2_ar_b(Pa[r][0], T, E.st[r], &E.c[r].bs);   // Â§44.19 + Â§44.30 hcw fold
        }
        bool ar1[2] = {false, false};
        for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
            GXH(hipSetDevice(E.c[r].dev));
            ar1[r] = tp2_layer_phase_b(Pa[r].data(), T, E.c[r].lay_dev, E.c[r].lay_h.data(),
                                       E.c[r].conv_base, E.c[r].ssm_base, E.c[r].P.kc, E.c[r].P.vc,
                                       L, 1, E.st[r], E.c[r].bs, nullptr, false, true);
        }
        for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {   // Â§44.19: ONE batched exchange per half-layer
            if (ar1[r]) continue;
            GXH(hipSetDevice(E.c[r].dev));
            tp2_ar_b(Pa[r][0], T, E.st[r], &E.c[r].bs);   // Â§44.19 + Â§44.30 hcw fold
        }
        for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
            GXH(hipSetDevice(E.c[r].dev));
            tp2_layer_phase_b(Pa[r].data(), T, E.c[r].lay_dev, E.c[r].lay_h.data(),
                              E.c[r].conv_base, E.c[r].ssm_base, E.c[r].P.kc, E.c[r].P.vc, L, 2,
                              E.st[r], E.c[r].bs, nullptr);
        }
    }
    for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
        GXH(hipSetDevice(E.c[r].dev));
        tp2_head_b(Pa[r].data(), T, E.st[r]);
    }
    for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
        GXH(hipSetDevice(E.c[r].dev));
        GXH(hipStreamSynchronize(E.st[r]));
    }
    if (ms) {
        GXH(hipEventRecord(ev[1], E.st[0]));
        GXH(hipEventSynchronize(ev[1]));
        float dt = 0.0f;
        GXH(hipEventElapsedTime(&dt, ev[0], ev[1]));
        *ms = (double)dt;
        GXH(hipEventDestroy(ev[0]));
        GXH(hipEventDestroy(ev[1]));
    }
    int* ep = g_err_pin();
    ep[0] = ep[1] = 0;
    for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
        GXH(hipSetDevice(E.c[r].dev));
        GXH(hipMemcpy(ep + r, E.c[r].P.errflag, 4, hipMemcpyDeviceToHost));
    }
    if (ep[0] || ep[1] || kv_pager_has_io_error()) {
        std::printf("!! batch peer/pager error at pos %d T=%d: err[0]=%d err[1]=%d io_err=%d\n",
                    pos0, T, ep[0], ep[1], (int)kv_pager_has_io_error());
        return false;
    }
    if (logits) read_logits_batch(E, T, *logits);
    set_pos(E, pos0 + T);
    kv_pager_commit_pos(E, pos0 + T);
    return true;
}

// A/B: T sequential T=1 steps vs one T-wide batched window, from the same reset state.
// `fill_to > 0` replays a pure T=1 prefill to that depth before each side (state cannot be copied,
// so the prefill is run twice) â€” used for the 4096-context parity gate.
static bool batch_prefill(Engine& E, int fill_to);   // defined below the graph helpers


// Â§44.18 STEP 3: one captured dual-GPU graph per verify width T.  Every kernel argument is a
// stable pointer (the per-token views are fixed) and positions live behind S.pos, so a graph
// captured for width T is reusable at any pos0.
static hipGraphExec_t g_bexec[2] = {nullptr, nullptr};
static hipGraph_t g_bgraph[2] = {nullptr, nullptr};
static int g_bcapt = 0;   // width T of the graphs above (0 = none)
static int g_bcapt_unspilled_bt = -1;

static void enqueue_card_p2p_b(Engine& E, int r, Args* Pa, int T,
                               bool lazy = false,
                               const gx::tp2::d4_tree::TreeDesc* tree = nullptr) {
    Card& C = E.c[r];
    GXH(hipSetDevice(C.dev));
    if (Pa[0].kv_pager.ring != nullptr && Pa[0].kv_pager_unspilled) {
        gxt3::k_kv_pager_bind_identity<<<1, 32, 0, E.st[r]>>>(Pa[0].kv_pager, C.bs.pos, T);
    }
    for (int L = 0; L < g_nlayers; ++L) {
        const bool ar0 = tp2_layer_phase_b(Pa, T, C.lay_dev, C.lay_h.data(), C.conv_base,
                                           C.ssm_base, C.P.kc, C.P.vc, L, 0, E.st[r], C.bs,
                                           nullptr, lazy, true, tree);
        if (!ar0) tp2_ar_b(Pa[0], T, E.st[r], &C.bs);   // Â§44.19 + Â§44.30 hcw fold
        const bool ar1 = tp2_layer_phase_b(Pa, T, C.lay_dev, C.lay_h.data(), C.conv_base,
                                           C.ssm_base, C.P.kc, C.P.vc, L, 1, E.st[r], C.bs,
                                           nullptr, lazy, true, tree);
        if (!ar1) tp2_ar_b(Pa[0], T, E.st[r], &C.bs);   // Â§44.19 + Â§44.30 hcw fold
        tp2_layer_phase_b(Pa, T, C.lay_dev, C.lay_h.data(), C.conv_base, C.ssm_base, C.P.kc,
                          C.P.vc, L, 2, E.st[r], C.bs, nullptr, lazy, false, tree);
    }
    tp2_head_b(Pa, T, E.st[r]);
}

static bool batch_capture(Engine& E, int T, std::vector<Args>* Pa) {
    const int cur_u = Pa[0][0].kv_pager_unspilled;
    if (g_bcapt == T && g_bcapt_unspilled_bt == cur_u) return true;
    if (g_bcapt != 0) {   // one width at a time: drop the previous graphs
        for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
            GXH(hipSetDevice(E.c[r].dev));
            GXH(hipStreamSynchronize(E.st[r]));
            if (g_bexec[r]) { if (E.od[r]) E.od[r]->forget(g_bexec[r]); GXH(hipGraphExecDestroy(g_bexec[r])); }
            if (g_bgraph[r]) GXH(hipGraphDestroy(g_bgraph[r]));
            g_bexec[r] = nullptr;
            g_bgraph[r] = nullptr;
        }
        g_bcapt = 0;
    }
    for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
        GXH(hipSetDevice(E.c[r].dev));
        GXH(hipStreamSynchronize(E.st[r]));
        GXH(hipStreamBeginCapture(E.st[r], hipStreamCaptureModeRelaxed));
        enqueue_card_p2p_b(E, r, Pa[r].data(), T);
        GXH(hipStreamEndCapture(E.st[r], &g_bgraph[r]));
        size_t nn = 0;
        GXH(hipGraphGetNodes(g_bgraph[r], nullptr, &nn));
        GXH(hipGraphInstantiate(&g_bexec[r], g_bgraph[r], nullptr, nullptr, 0));
        if (E.od[r]) E.od[r]->note(g_bexec[r], nn);
    }
    g_bcapt = T;
    g_bcapt_unspilled_bt = cur_u;
    std::printf("  batch graph captured for T=%d\n", T);
    return true;
}

static bool batch_launch_graph(Engine& E, int T, double* ms) {
    if (g_bcapt != T) {
        std::printf("batch_launch_graph: no graph for T=%d (have %d)\n", T, g_bcapt);
        return false;
    }
    int* ep = g_err_pin();
    hipEvent_t ev[2] = {nullptr, nullptr};
    if (ms) {
        GXH(hipSetDevice(E.c[0].dev));
        GXH(hipEventCreate(&ev[0]));
        GXH(hipEventCreate(&ev[1]));
        GXH(hipEventRecord(ev[0], E.st[0]));
    }
    int err0 = 0, err1 = 0;
    if (gx::ActiveSpec::kTP > 1 && d2_par_launch_enabled()) {
        struct BLCtx { Engine* E; int r; int* ep_slot; hipEvent_t ev1; };
        auto run_card = [](void* vp) -> hipError_t {
            const BLCtx* c = static_cast<const BLCtx*>(vp);
            const int r = c->r;
            hipError_t e = hipSetDevice(c->E->c[r].dev);
            if (e == hipSuccess) e = gx_launch_graph(*c->E, r, g_bexec[r]);
            if (e == hipSuccess && c->ev1) e = hipEventRecord(c->ev1, c->E->st[r]);
            if (e == hipSuccess)
                e = hipMemcpyAsync(c->ep_slot, c->E->c[r].P.errflag, 4,
                                   hipMemcpyDeviceToHost, c->E->st[r]);
            if (e == hipSuccess) e = hipStreamSynchronize(c->E->st[r]);
            return e;
        };
        BLCtx c0{&E, 0, ep + 0, ms ? ev[1] : nullptr};
        BLCtx c1{&E, 1, ep + 16, nullptr};
        for (int r = 0; r < gx::ActiveSpec::kTP; ++r) gx_prepare_graph(E, r, g_bexec[r]);
        GXH(g_dual_launch().run_parallel(run_card, &c0, run_card, &c1));
        err0 = ep[0]; err1 = ep[16];
        if (ms) {
            GXH(hipSetDevice(E.c[0].dev));
            float dt = 0.0f;
            GXH(hipEventElapsedTime(&dt, ev[0], ev[1]));
            *ms = (double)dt;
            GXH(hipEventDestroy(ev[0]));
            GXH(hipEventDestroy(ev[1]));
        }
    } else {
        for (int r = 0; r < gx::ActiveSpec::kTP; ++r) gx_prepare_graph(E, r, g_bexec[r]);
        for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
            GXH(hipSetDevice(E.c[r].dev));
            GXH(gx_launch_graph(E, r, g_bexec[r]));
        }
        for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
            GXH(hipSetDevice(E.c[r].dev));
            GXH(hipStreamSynchronize(E.st[r]));
        }
        if (ms) {
            GXH(hipSetDevice(E.c[0].dev));
            GXH(hipEventRecord(ev[1], E.st[0]));
            GXH(hipEventSynchronize(ev[1]));
            float dt = 0.0f;
            GXH(hipEventElapsedTime(&dt, ev[0], ev[1]));
            *ms = (double)dt;
            GXH(hipEventDestroy(ev[0]));
            GXH(hipEventDestroy(ev[1]));
        }
        ep[0] = ep[1] = 0;
        for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
            GXH(hipSetDevice(E.c[r].dev));
            GXH(hipMemcpy(ep + r, E.c[r].P.errflag, 4, hipMemcpyDeviceToHost));
        }
        err0 = ep[0]; err1 = ep[1];
    }
    if (err0 || err1) {
        std::printf("!! batch GRAPH peer exchange timeout: %d %d\n", err0, err1);
        return false;
    }
    return true;
}

static bool batch_graph_check(Engine& E, const int64_t* toks, int T, int fill_to) {
    const int pos0 = fill_to;
    std::printf("\n-- Â§44.18 graph vs eager: T=%d pos0=%d --\n", T, pos0);
    std::vector<std::vector<float>> lg_e, lg_g;
    if (!batch_prefill(E, fill_to)) return false;
    double ms_e = 0.0;
    if (!run_batch(E, toks, T, pos0, &lg_e, &ms_e)) return false;
    // same window through the captured graph
    if (!batch_prefill(E, fill_to)) return false;
    (void)kv_pager_sync_decode_mode(E, pos0, T);
    std::vector<Args> Pa[2];
    std::vector<int> posv((size_t)T);
    for (int t = 0; t < T; ++t) posv[(size_t)t] = pos0 + t;
    for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
        GXH(hipSetDevice(E.c[r].dev));
        Pa[r].resize((size_t)T);
        for (int t = 0; t < T; ++t) Pa[r][(size_t)t] = batch_args(E.c[r].P, E.c[r].bs, t);
        GXH(hipMemcpy(E.c[r].bs.pos, posv.data(), (size_t)T * sizeof(int),
                      hipMemcpyHostToDevice));
    }
    for (int t = 0; t < T; ++t) {
        E.hist.push_back(toks[t]);
        push_token_b(E, toks[t], t);
    }
    if (!batch_capture(E, T, Pa)) return false;
    double ms_g = 0.0;
    if (!batch_launch_graph(E, T, &ms_g)) return false;
    read_logits_batch(E, T, lg_g);
    set_pos(E, pos0 + T);
    int diffs = 0;
    double worst = 1.0;
    for (int t = 0; t < T; ++t) {
        const Cmp c = compare(lg_g[(size_t)t].data(), lg_e[(size_t)t].data(), kNVocab);
        const int a0 = argmax(lg_e[(size_t)t].data(), (int64_t)lg_e[(size_t)t].size());
        const int a1 = argmax(lg_g[(size_t)t].data(), (int64_t)lg_g[(size_t)t].size());
        if (a0 != a1) ++diffs;
        if (c.cos < worst) worst = c.cos;
        std::printf("  t%d graph-vs-eager cos %.8f argmax %d/%d maxabs %.6f\n", t, c.cos, a1, a0,
                    c.maxabs);
    }
    char d1[128];
    std::snprintf(d1, sizeof(d1), "worst cos %.8f, %d argmax diffs", worst, diffs);
    gate(worst >= 0.99999 && diffs == 0, "Batch graph == eager", d1);
    std::printf("  eager %.3f ms  graph %.3f ms (%.3f ms/tok, %.1f tok/s)\n", ms_e, ms_g,
                ms_g / T, 1000.0 * T / ms_g);
    return true;
}


static bool prefill_chunked_timed(Engine& E, const std::vector<int64_t>& ids, int chunk, double* ms,
                                  bool borrow_after);

static bool batch_prefill(Engine& E, int fill_to) {
    static const int64_t prompt[5] = {760, 6511, 314, 9338, 369};
    static const int64_t cont[8] = {11751, 13, 248046, 9906, 11, 323, 358, 279};
    reset_state(E);
    E.hist.clear();
    if (g_prefill_chunk > 1 && fill_to > 64) {
        std::vector<int64_t> ids((size_t)fill_to);
        for (int p = 0; p < 5 && p < fill_to; ++p) ids[(size_t)p] = prompt[p];
        for (int p = 5; p < fill_to; ++p) ids[(size_t)p] = cont[p % 8];
        return prefill_chunked_timed(E, ids, g_prefill_chunk, nullptr, true);
    }
    for (int p = 0; p < 5; ++p)
        if (!run_token(E, prompt[p], p, false, nullptr)) return false;
    for (int p = 5; p < fill_to; ++p)
        if (!run_token(E, cont[p % 8], p, false, nullptr)) return false;
    return true;
}

// Â§44.18 STEP 3: rollback exactness.  Snapshot the recurrent state before a T-token verify window,
// accept only `a` of the T tokens, roll back, then replay the rest sequentially: the generated ids
// and the final logits must match a pure sequential T=1 run of the identical token stream.
static BatchSnap g_snap[2];
static bool g_snap_ready = false;

static bool snap_ensure(Engine& E, bool with_ssm = true) {
    if (g_snap_ready) return true;
    for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
        GXH(hipSetDevice(E.c[r].dev));
        if (!batch_snap_alloc(g_snap[r], with_ssm, g_gdn_i8 != 0)) return false;
    }
    g_snap_ready = true;
    return true;
}

// ---------------------------------------------------------------- Â§44.28b fast verify/rollback
// Pinned host staging so a T-token verify window costs 3 async copies per card instead of 2*T
// blocking H2D pushes, and per-width captured graphs so the verify and the rollback replay both
// run as one graph launch per card.
static float* g_bemb_pin = nullptr;   // [kMaxT][kD]
static float* g_bple_pin = nullptr;   // [kMaxT][kEmbd]
static int*   g_bpos_pin = nullptr;   // [kMaxT]
static float* g_bvfold_pin[2] = {nullptr, nullptr}; // [kMaxT * 2] per card (in-graph greedy argmax!)
static const float* g_bemb_dev[2] = {nullptr, nullptr};
static const float* g_bple_dev[2] = {nullptr, nullptr};
static const int*   g_bpos_dev[2] = {nullptr, nullptr};
static float* g_bvfold_dev[2] = {nullptr, nullptr};
static int*   g_berr_dev[2]   = {nullptr, nullptr};
static bool   g_bpin_ready = false;
static bool   g_bpin_dev_ready = false;

// §50.2 Rev4 Pillar 4: In-graph mapped-host input prep (eliminates 3 H2D hipMemcpyAsync calls/win!).
__global__ void __launch_bounds__(256, 4)
k_batch_prep_s50(const int* __restrict__ pos_src, int* __restrict__ pos_dst,
                 const float* __restrict__ emb_src, float* __restrict__ emb_dst,
                 const float* __restrict__ ple_src, float* __restrict__ ple_dst,
                 int T) {
    GX_KACQ();
    static_assert((kD & 3) == 0 && (kEmbd & 3) == 0, "k_batch_prep_s50 float4 alignment");
    const size_t tid = (size_t)blockIdx.x * 256u + (size_t)threadIdx.x;
    const size_t str = (size_t)gridDim.x * 256u;
    if (tid < (size_t)T) pos_dst[tid] = pos_src[tid];
    const size_t n_emb4 = ((size_t)T * (size_t)kD) >> 2;
    const size_t n_ple4 = ((size_t)T * (size_t)kEmbd) >> 2;
    const size_t tot4 = n_emb4 + n_ple4;
    for (size_t i = tid; i < tot4; i += str) {
        if (i < n_emb4) {
            ((float4*)emb_dst)[i] = ((const float4*)emb_src)[i];
        } else {
            const size_t j = i - n_emb4;
            ((float4*)ple_dst)[j] = ((const float4*)ple_src)[j];
        }
    }
}

// §50.2 Rev4 Pillar 4: In-graph greedy row-argmax + errflag publish to coherent mapped host RAM
// (matches k_mtp_row_argmax tie-break bit-for-bit; leaves logits_loc untouched for DICE!).
__global__ void __launch_bounds__(256, 2)
k_batch_pub_greedy_s50(const float* __restrict__ logits, int rows,
                       float* __restrict__ vfold_dst,
                       const int* __restrict__ err_src, int* __restrict__ err_dst) {
    GX_KACQ();
    const int t = (int)blockIdx.x;
    const float* src = logits + (size_t)t * (size_t)rows;
    int bi = -1;
    float bv = -3.0e38f;
    for (int i = (int)threadIdx.x; i < rows; i += 256) {
        const float v = src[i];
        if (v > bv || (v == bv && (bi < 0 || i < bi))) { bv = v; bi = i; }
    }
    __shared__ int si[256];
    __shared__ float sv[256];
    si[threadIdx.x] = bi;
    sv[threadIdx.x] = bv;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if ((int)threadIdx.x < s) {
            const int o = (int)threadIdx.x + s;
            const bool take = sv[o] > sv[threadIdx.x] ||
                              (sv[o] == sv[threadIdx.x] && si[o] >= 0 &&
                               (si[threadIdx.x] < 0 || si[o] < si[threadIdx.x]));
            if (take) { sv[threadIdx.x] = sv[o]; si[threadIdx.x] = si[o]; }
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        vfold_dst[2 * t] = sv[0];
        vfold_dst[2 * t + 1] = (float)si[0];
        if (t == 0 && err_src && err_dst) *err_dst = *err_src;
        __threadfence_system();
    }
}

static hipGraphExec_t g_bexec_t[2][kMaxT + 1][2] = {{{nullptr}}};
static hipGraph_t     g_bgraph_t[2][kMaxT + 1][2] = {{{nullptr}}};
static int            g_bcapt_t[2][kMaxT + 1] = {{0}};
static int            g_bcapt_unspilled[2][kMaxT + 1] = {{0}};
static hipGraphExec_t g_rbexec_t[kMaxT + 1][2] = {{nullptr}};
static hipGraph_t     g_rbgraph_t[kMaxT + 1][2] = {{nullptr}};
static int            g_rbcapt_t[kMaxT + 1] = {0};
// §47.7 Wave D4A: static comb-tree verify graphs indexed by [C][B][rank] (9 max)
static hipGraphExec_t g_texec[6][4][2] = {{{nullptr}}};
static hipGraph_t     g_tgraph[6][4][2] = {{{nullptr}}};
static int            g_tcapt[6][4] = {{0}};
static int            g_tcapt_unspilled[6][4] = {{0}};

static void batch_pin_ensure() {
    if (g_bpin_ready) return;
    constexpr unsigned flg = hipHostMallocPortable | hipHostMallocMapped | hipHostMallocCoherent;
    GXH(hipHostMalloc((void**)&g_bemb_pin, (size_t)kMaxT * kD * sizeof(float), flg));
    GXH(hipHostMalloc((void**)&g_bple_pin, (size_t)kMaxT * kEmbd * sizeof(float), flg));
    GXH(hipHostMalloc((void**)&g_bpos_pin, (size_t)kMaxT * sizeof(int), flg));
    for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
        GXH(hipHostMalloc((void**)&g_bvfold_pin[r], (size_t)kMaxT * 2u * sizeof(float), flg));
        std::memset(g_bvfold_pin[r], 0, (size_t)kMaxT * 2u * sizeof(float));
    }
    g_bpin_ready = true;
}

static void batch_pin_dev_ensure(Engine& E) {
    batch_pin_ensure();
    if (g_bpin_dev_ready) return;
    int* ep = g_err_pin();
    for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
        GXH(hipSetDevice(E.c[r].dev));
        GXH(hipHostGetDevicePointer((void**)&g_bemb_dev[r], g_bemb_pin, 0));
        GXH(hipHostGetDevicePointer((void**)&g_bple_dev[r], g_bple_pin, 0));
        GXH(hipHostGetDevicePointer((void**)&g_bpos_dev[r], g_bpos_pin, 0));
        GXH(hipHostGetDevicePointer((void**)&g_bvfold_dev[r], g_bvfold_pin[r], 0));
        GXH(hipHostGetDevicePointer((void**)&g_berr_dev[r], ep + r * 16, 0));
    }
    g_bpin_dev_ready = true;
}

// Host half of a verify window: embedding rows + PLE rows for all T tokens into pinned staging,
// mirroring push_token_b token for token (and appending to E.hist exactly like run_batch does).
static void fill_batch_host(Engine& E, const int64_t* toks, int T) {
    batch_pin_ensure();
    int64_t all_rows[kMaxT * 16];
    const int64_t rb = gx::row_bytes(E.tok_emb.type, kEmbd);
    for (int t = 0; t < T; ++t) {
        const int64_t tok = toks[t];
        E.hist.push_back(tok);
        float* e = g_bemb_pin + (size_t)t * kD;
        gx::dequant_row(E.tok_emb.type, E.tok_emb.p + tok * rb, e, kEmbd);
        for (int c = 1; c < kHc; ++c)
            std::memcpy(e + (size_t)c * kEmbd, e, (size_t)kEmbd * 4);
        const int64_t n = (int64_t)E.hist.size();
        const int64_t c1 = (n >= 2) ? E.hist[(size_t)(n - 2)] : -1;
        const int64_t c2 = (n >= 3) ? E.hist[(size_t)(n - 3)] : -1;
        ple::Ctx ctx(tok);
        ctx.c[1] = (c1 < 0 || c1 == ple::kPleEos) ? ple::kPleEos : c1;
        ctx.c[2] = (ctx.c[1] == ple::kPleEos || c2 < 0 || c2 == ple::kPleEos) ? ple::kPleEos : c2;
        ple::rows_for(ctx, E.heads, all_rows + t * ple::kHeads);
    }
    ple_read_rows(E, all_rows, T * ple::kHeads, g_bple_pin);
}

static bool batch_capture_t(Engine& E, int T, std::vector<Args>* Pa, bool lazy = false) {
    const int lz = lazy ? 1 : 0;
    if (g_bcapt_t[lz][T]) return true;
    batch_pin_dev_ensure(E);
    for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
        GXH(hipSetDevice(E.c[r].dev));
        GXH(hipStreamSynchronize(E.st[r]));
        if (g_bexec_t[lz][T][r]) {
            if (E.od[r]) E.od[r]->forget(g_bexec_t[lz][T][r]);
            GXH(hipGraphExecDestroy(g_bexec_t[lz][T][r]));
            g_bexec_t[lz][T][r] = nullptr;
        }
        if (g_bgraph_t[lz][T][r]) {
            GXH(hipGraphDestroy(g_bgraph_t[lz][T][r]));
            g_bgraph_t[lz][T][r] = nullptr;
        }
    }
    for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
        GXH(hipSetDevice(E.c[r].dev));
        GXH(hipStreamSynchronize(E.st[r]));
        GXH(hipStreamBeginCapture(E.st[r], hipStreamCaptureModeRelaxed));
        k_batch_prep_s50<<<64, 256, 0, E.st[r]>>>(
            g_bpos_dev[r], E.c[r].bs.pos,
            g_bemb_dev[r], E.c[r].bs.R,
            g_bple_dev[r], E.c[r].bs.ple_emb, T);
        enqueue_card_p2p_b(E, r, Pa[r].data(), T, lazy);
        k_batch_pub_greedy_s50<<<T, 256, 0, E.st[r]>>>(
            E.c[r].bs.logits_loc, tp2::kHeadRowsLoc,
            g_bvfold_dev[r], E.c[r].P.errflag, g_berr_dev[r]);
        GXH(hipStreamEndCapture(E.st[r], &g_bgraph_t[lz][T][r]));
        size_t nn = 0;
        GXH(hipGraphGetNodes(g_bgraph_t[lz][T][r], nullptr, &nn));
        GXH(hipGraphInstantiate(&g_bexec_t[lz][T][r], g_bgraph_t[lz][T][r], nullptr, nullptr, 0));
        if (E.od[r]) E.od[r]->note(g_bexec_t[lz][T][r], nn);
    }
    g_bcapt_t[lz][T] = 1;
    g_bcapt_unspilled[lz][T] = Pa[0][0].kv_pager_unspilled;
    std::printf("  batch graph captured for T=%d (lazy=%d)\n", T, lz);
    return true;
}

// One verify window, optionally through the captured per-T graph.  With sync_after == false the
// caller keeps the stream open so it can enqueue the row-argmax + D2H and pay ONE sync.
static bool run_batch_fast(Engine& E, const int64_t* toks, int T, int pos0, bool use_graph,
                           bool sync_after, bool lazy = false) {
    if (T < 2 || T > kMaxT) {
        std::printf("run_batch_fast: T=%d out of range\n", T);
        return false;
    }
    const int lz = lazy ? 1 : 0;
    const int want_unsp = kv_pager_sync_decode_mode(E, pos0, T);
    if (use_graph && g_bcapt_t[lz][T] && g_bcapt_unspilled[lz][T] != want_unsp) {
        g_bcapt_t[lz][T] = 0;
    }
    std::vector<Args> Pa[2];
    batch_pin_ensure();
    for (int t = 0; t < T; ++t) g_bpos_pin[t] = pos0 + t;
    if (!use_graph || !g_bcapt_t[lz][T]) {
        for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
            GXH(hipSetDevice(E.c[r].dev));
            Pa[r].resize((size_t)T);
            for (int t = 0; t < T; ++t) Pa[r][(size_t)t] = batch_args(E.c[r].P, E.c[r].bs, t);
        }
        if (use_graph && !g_bcapt_t[lz][T]) {
            if (!batch_capture_t(E, T, Pa, lazy)) return false;
        }
    }
    fill_batch_host(E, toks, T);
    int* ep = g_err_pin();
    if (use_graph) {
        ep[0] = 0; ep[16] = 0;
        std::atomic_thread_fence(std::memory_order_seq_cst);
        for (int r = 0; r < gx::ActiveSpec::kTP; ++r) gx_prepare_graph(E, r, g_bexec_t[lz][T][r]);
        if (gx::ActiveSpec::kTP > 1 && d2_par_launch_enabled()) {
            struct BFCtx { Engine* E; int r; int lz; int T; bool sync_after; };
            auto run_card = [](void* vp) -> hipError_t {
                const BFCtx* c = static_cast<const BFCtx*>(vp);
                const int r = c->r;
                hipError_t e = hipSetDevice(c->E->c[r].dev);
                if (e == hipSuccess) e = gx_launch_graph(*c->E, r, g_bexec_t[c->lz][c->T][r]);
                if (e == hipSuccess && c->sync_after) e = hipStreamSynchronize(c->E->st[r]);
                return e;
            };
            BFCtx c0{&E, 0, lz, T, sync_after};
            BFCtx c1{&E, 1, lz, T, sync_after};
            GXH(g_dual_launch().run_parallel(run_card, &c0, run_card, &c1));
        } else {
            for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
                GXH(hipSetDevice(E.c[r].dev));
                GXH(gx_launch_graph(E, r, g_bexec_t[lz][T][r]));
            }
            if (sync_after) {
                for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
                    GXH(hipSetDevice(E.c[r].dev));
                    GXH(hipStreamSynchronize(E.st[r]));
                }
            }
        }
        if (!sync_after) return true;
        if (ep[0] || (gx::ActiveSpec::kTP > 1 && ep[16]) || kv_pager_has_io_error()) {
            std::printf("!! batch_fast peer/pager error at pos %d T=%d: err[0]=%d err[1]=%d io_err=%d\n",
                        pos0, T, ep[0], ep[16], (int)kv_pager_has_io_error());
            return false;
        }
        set_pos(E, pos0 + T);
        return true;
    }
    for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
        GXH(hipSetDevice(E.c[r].dev));
        GXH(hipMemcpyAsync(E.c[r].bs.pos, g_bpos_pin, (size_t)T * sizeof(int),
                           hipMemcpyHostToDevice, E.st[r]));
        GXH(hipMemcpyAsync(E.c[r].bs.R, g_bemb_pin, (size_t)T * kD * sizeof(float),
                           hipMemcpyHostToDevice, E.st[r]));
        GXH(hipMemcpyAsync(E.c[r].bs.ple_emb, g_bple_pin, (size_t)T * kEmbd * sizeof(float),
                           hipMemcpyHostToDevice, E.st[r]));
        enqueue_card_p2p_b(E, r, Pa[r].data(), T, lazy);
    }
    if (!sync_after) return true;
    for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
        GXH(hipSetDevice(E.c[r].dev));
        GXH(hipStreamSynchronize(E.st[r]));
    }
    ep[0] = ep[1] = 0;
    for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
        GXH(hipSetDevice(E.c[r].dev));
        GXH(hipMemcpy(ep + r, E.c[r].P.errflag, 4, hipMemcpyDeviceToHost));
    }
    if (ep[0] || ep[1] || kv_pager_has_io_error()) {
        std::printf("!! batch_fast peer/pager error at pos %d T=%d: err[0]=%d err[1]=%d io_err=%d\n", pos0,
                    T, ep[0], ep[1], (int)kv_pager_has_io_error());
        return false;
    }
    set_pos(E, pos0 + T);
    return true;
}

// ============================================================================
// §54 (v0.2.1): Multi-Slot Continuous-Batching Graph Runner (`T = 2..8`)
//   - One captured graph per active width `T` handles ANY active slot subset/order dynamically
//     via `k_batch_prep_ms` reading `g_ms_slot_dev` -> `C.bs.slot_id` (0 graph recaptures!).
//   - Leaves `g_gexec`, `g_bexec_t`, and all B==1 / spec paths 100% untouched.
// ============================================================================
__global__ void __launch_bounds__(256, 4)
k_batch_prep_ms(const int* __restrict__ slot_src, int* __restrict__ slot_dst,
                const int* __restrict__ pos_src, int* __restrict__ pos_dst,
                const float* __restrict__ emb_src, float* __restrict__ emb_dst,
                const float* __restrict__ ple_src, float* __restrict__ ple_dst,
                int T) {
    GX_KACQ();
    static_assert((kD & 3) == 0 && (kEmbd & 3) == 0, "k_batch_prep_ms float4 alignment");
    const size_t tid = (size_t)blockIdx.x * 256u + (size_t)threadIdx.x;
    const size_t str = (size_t)gridDim.x * 256u;
    if (tid < (size_t)T) {
        slot_dst[tid] = slot_src[tid];
        pos_dst[tid]  = pos_src[tid];
    }
    const size_t n_emb4 = ((size_t)T * (size_t)kD) >> 2;
    const size_t n_ple4 = ((size_t)T * (size_t)kEmbd) >> 2;
    const size_t tot4 = n_emb4 + n_ple4;
    for (size_t i = tid; i < tot4; i += str) {
        if (i < n_emb4) {
            ((float4*)emb_dst)[i] = ((const float4*)emb_src)[i];
        } else {
            const size_t j = i - n_emb4;
            ((float4*)ple_dst)[j] = ((const float4*)ple_src)[j];
        }
    }
}

static int*      g_ms_slot_pin = nullptr;
static const int* g_ms_slot_dev[2] = {nullptr, nullptr};
static uint64_t* g_ms_seeds_pin = nullptr;
static const uint64_t* g_ms_seeds_dev[2] = {nullptr, nullptr};
static int*      g_ms_abspos_pin = nullptr;
static const int* g_ms_abspos_dev[2] = {nullptr, nullptr};
static float*    g_ms_invt_pin = nullptr;
static const float* g_ms_invt_dev[2] = {nullptr, nullptr};
static float*    g_ms_d_dice[2] = {nullptr, nullptr};
static float*    g_ms_h_dice[2] = {nullptr, nullptr};
static bool      g_ms_pin_ready = false;
static bool      g_ms_pin_dev_ready = false;

static hipGraphExec_t g_msexec_t[gx::tp2::kMaxBatchSlots + 1][2] = {{nullptr}};
static hipGraph_t     g_msgraph_t[gx::tp2::kMaxBatchSlots + 1][2] = {{nullptr}};
static int            g_mscapt_t[gx::tp2::kMaxBatchSlots + 1] = {0};

static void ms_pin_ensure() {
    batch_pin_ensure();
    if (g_ms_pin_ready) return;
    constexpr unsigned flg = hipHostMallocPortable | hipHostMallocMapped | hipHostMallocCoherent;
    GXH(hipHostMalloc((void**)&g_ms_slot_pin, (size_t)kMaxBatchSlots * sizeof(int), flg));
    GXH(hipHostMalloc((void**)&g_ms_seeds_pin, (size_t)kMaxBatchSlots * sizeof(uint64_t), flg));
    GXH(hipHostMalloc((void**)&g_ms_abspos_pin, (size_t)kMaxBatchSlots * sizeof(int), flg));
    GXH(hipHostMalloc((void**)&g_ms_invt_pin, (size_t)kMaxBatchSlots * sizeof(float), flg));
    for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
        GXH(hipHostMalloc((void**)&g_ms_h_dice[r], (size_t)kMaxBatchSlots * 2u * sizeof(float), flg));
        std::memset(g_ms_h_dice[r], 0, (size_t)kMaxBatchSlots * 2u * sizeof(float));
    }
    g_ms_pin_ready = true;
}

static void ms_pin_dev_ensure(Engine& E) {
    batch_pin_dev_ensure(E);
    ms_pin_ensure();
    if (g_ms_pin_dev_ready) return;
    for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
        GXH(hipSetDevice(E.c[r].dev));
        GXH(hipHostGetDevicePointer((void**)&g_ms_slot_dev[r], g_ms_slot_pin, 0));
        GXH(hipHostGetDevicePointer((void**)&g_ms_seeds_dev[r], g_ms_seeds_pin, 0));
        GXH(hipHostGetDevicePointer((void**)&g_ms_abspos_dev[r], g_ms_abspos_pin, 0));
        GXH(hipHostGetDevicePointer((void**)&g_ms_invt_dev[r], g_ms_invt_pin, 0));
        GXH(hipMalloc((void**)&g_ms_d_dice[r], (size_t)kMaxBatchSlots * 2u * sizeof(float)));
    }
    g_ms_pin_dev_ready = true;
}

static void enqueue_card_p2p_ms(Engine& E, int r, Args* Pa, int T) {
    Card& C = E.c[r];
    GXH(hipSetDevice(C.dev));
    const MultiSlotDesc ms{C.slots_dev, C.bs.slot_id, E.max_batch, 0};
    for (int L = 0; L < g_nlayers; ++L) {
        const bool ar0 = tp2_layer_phase_b(Pa, T, C.lay_dev, C.lay_h.data(), C.conv_base,
                                           C.ssm_base, C.P.kc, C.P.vc, L, 0, E.st[r], C.bs,
                                           nullptr, false, true, nullptr, &ms);
        if (!ar0) tp2_ar_b(Pa[0], T, E.st[r], &C.bs);
        const bool ar1 = tp2_layer_phase_b(Pa, T, C.lay_dev, C.lay_h.data(), C.conv_base,
                                           C.ssm_base, C.P.kc, C.P.vc, L, 1, E.st[r], C.bs,
                                           nullptr, false, true, nullptr, &ms);
        if (!ar1) tp2_ar_b(Pa[0], T, E.st[r], &C.bs);
        tp2_layer_phase_b(Pa, T, C.lay_dev, C.lay_h.data(), C.conv_base, C.ssm_base, C.P.kc,
                          C.P.vc, L, 2, E.st[r], C.bs, nullptr, false, false, nullptr, &ms);
    }
    tp2_head_b(Pa, T, E.st[r]);
}

static bool batch_capture_ms_t(Engine& E, int T, std::vector<Args>* Pa) {
    if (g_mscapt_t[T]) return true;
    ms_pin_dev_ensure(E);
    for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
        GXH(hipSetDevice(E.c[r].dev));
        GXH(hipStreamSynchronize(E.st[r]));
        if (g_msexec_t[T][r]) {
            if (E.od[r]) E.od[r]->forget(g_msexec_t[T][r]);
            GXH(hipGraphExecDestroy(g_msexec_t[T][r]));
            g_msexec_t[T][r] = nullptr;
        }
        if (g_msgraph_t[T][r]) {
            GXH(hipGraphDestroy(g_msgraph_t[T][r]));
            g_msgraph_t[T][r] = nullptr;
        }
    }
    for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
        GXH(hipSetDevice(E.c[r].dev));
        GXH(hipStreamSynchronize(E.st[r]));
        GXH(hipStreamBeginCapture(E.st[r], hipStreamCaptureModeRelaxed));
        k_batch_prep_ms<<<64, 256, 0, E.st[r]>>>(
            g_ms_slot_dev[r], E.c[r].bs.slot_id,
            g_bpos_dev[r], E.c[r].bs.pos,
            g_bemb_dev[r], E.c[r].bs.R,
            g_bple_dev[r], E.c[r].bs.ple_emb, T);
        enqueue_card_p2p_ms(E, r, Pa[r].data(), T);
        k_batch_pub_greedy_s50<<<T, 256, 0, E.st[r]>>>(
            E.c[r].bs.logits_loc, tp2::kHeadRowsLoc,
            g_bvfold_dev[r], E.c[r].P.errflag, g_berr_dev[r]);
        GXH(hipStreamEndCapture(E.st[r], &g_msgraph_t[T][r]));
        size_t nn = 0;
        GXH(hipGraphGetNodes(g_msgraph_t[T][r], nullptr, &nn));
        GXH(hipGraphInstantiate(&g_msexec_t[T][r], g_msgraph_t[T][r], nullptr, nullptr, 0));
        if (E.od[r]) E.od[r]->note(g_msexec_t[T][r], nn);
    }
    g_mscapt_t[T] = 1;
    std::printf("  multi-slot batch graph captured for B=%d\n", T);
    return true;
}

static void fill_batch_host_ms(Engine& E, const int64_t* toks,
                               std::vector<int64_t>* const* hists, int T) {
    batch_pin_ensure();
    int64_t all_rows[gx::tp2::kMaxBatchSlots * 16];
    const int64_t rb = gx::row_bytes(E.tok_emb.type, kEmbd);
    for (int t = 0; t < T; ++t) {
        const int64_t tok = toks[t];
        std::vector<int64_t>& hh = *hists[t];
        hh.push_back(tok);
        float* e = g_bemb_pin + (size_t)t * kD;
        gx::dequant_row(E.tok_emb.type, E.tok_emb.p + tok * rb, e, kEmbd);
        for (int c = 1; c < kHc; ++c)
            std::memcpy(e + (size_t)c * kEmbd, e, (size_t)kEmbd * 4);
        const int64_t n = (int64_t)hh.size();
        const int64_t c1 = (n >= 2) ? hh[(size_t)(n - 2)] : -1;
        const int64_t c2 = (n >= 3) ? hh[(size_t)(n - 3)] : -1;
        ple::Ctx ctx(tok);
        ctx.c[1] = (c1 < 0 || c1 == ple::kPleEos) ? ple::kPleEos : c1;
        ctx.c[2] = (ctx.c[1] == ple::kPleEos || c2 < 0 || c2 == ple::kPleEos) ? ple::kPleEos : c2;
        ple::rows_for(ctx, E.heads, all_rows + t * ple::kHeads);
    }
    ple_read_rows(E, all_rows, T * ple::kHeads, g_bple_pin);
}

static bool run_batch_multislot(Engine& E, const int* slot_ids, const int64_t* toks,
                                const int* pos_arr, std::vector<int64_t>* const* hists,
                                int T, bool use_graph = true) {
    if (E.max_batch <= 1 || T < 2 || T > E.max_batch || T > kMaxBatchSlots) {
        std::printf("run_batch_multislot: invalid T=%d (max_batch=%d)\n", T, E.max_batch);
        return false;
    }
    if (E.bound_slot != 0) slot_bind(E, 0);
    ms_pin_dev_ensure(E);
    for (int t = 0; t < T; ++t) {
        if (slot_ids[t] < 0 || slot_ids[t] >= E.max_batch) {
            std::printf("run_batch_multislot: invalid slot_id[%d]=%d\n", t, slot_ids[t]);
            return false;
        }
        g_ms_slot_pin[t] = slot_ids[t];
        g_bpos_pin[t]    = pos_arr[t];
    }
    std::vector<Args> Pa[2];
    if (!use_graph || !g_mscapt_t[T]) {
        for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
            GXH(hipSetDevice(E.c[r].dev));
            Pa[r].resize((size_t)T);
            for (int t = 0; t < T; ++t) Pa[r][(size_t)t] = batch_args(E.c[r].P, E.c[r].bs, t);
        }
        if (use_graph && !g_mscapt_t[T]) {
            if (!batch_capture_ms_t(E, T, Pa)) return false;
        }
    }
    fill_batch_host_ms(E, toks, hists, T);
    int* ep = g_err_pin();
    if (use_graph) {
        ep[0] = 0; ep[16] = 0;
        std::atomic_thread_fence(std::memory_order_seq_cst);
        for (int r = 0; r < gx::ActiveSpec::kTP; ++r) gx_prepare_graph(E, r, g_msexec_t[T][r]);
        if (gx::ActiveSpec::kTP > 1 && d2_par_launch_enabled()) {
            struct MsCtx { Engine* E; int r; int T; };
            auto run_card = [](void* vp) -> hipError_t {
                const MsCtx* c = static_cast<const MsCtx*>(vp);
                const int r = c->r;
                hipError_t e = hipSetDevice(c->E->c[r].dev);
                if (e == hipSuccess) e = gx_launch_graph(*c->E, r, g_msexec_t[c->T][r]);
                if (e == hipSuccess) e = hipStreamSynchronize(c->E->st[r]);
                return e;
            };
            MsCtx c0{&E, 0, T};
            MsCtx c1{&E, 1, T};
            GXH(g_dual_launch().run_parallel(run_card, &c0, run_card, &c1));
        } else {
            for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
                GXH(hipSetDevice(E.c[r].dev));
                GXH(gx_launch_graph(E, r, g_msexec_t[T][r]));
            }
            for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
                GXH(hipSetDevice(E.c[r].dev));
                GXH(hipStreamSynchronize(E.st[r]));
            }
        }
        if (ep[0] || (gx::ActiveSpec::kTP > 1 && ep[16])) {
            std::printf("!! multislot peer error T=%d: err[0]=%d err[1]=%d\n", T, ep[0], ep[16]);
            return false;
        }
        return true;
    }
    for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
        GXH(hipSetDevice(E.c[r].dev));
        GXH(hipMemcpyAsync(E.c[r].bs.slot_id, g_ms_slot_pin, (size_t)T * sizeof(int),
                           hipMemcpyHostToDevice, E.st[r]));
        GXH(hipMemcpyAsync(E.c[r].bs.pos, g_bpos_pin, (size_t)T * sizeof(int),
                           hipMemcpyHostToDevice, E.st[r]));
        GXH(hipMemcpyAsync(E.c[r].bs.R, g_bemb_pin, (size_t)T * kD * sizeof(float),
                           hipMemcpyHostToDevice, E.st[r]));
        GXH(hipMemcpyAsync(E.c[r].bs.ple_emb, g_bple_pin, (size_t)T * kEmbd * sizeof(float),
                           hipMemcpyHostToDevice, E.st[r]));
        enqueue_card_p2p_ms(E, r, Pa[r].data(), T);
    }
    for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
        GXH(hipSetDevice(E.c[r].dev));
        GXH(hipStreamSynchronize(E.st[r]));
    }
    ep[0] = ep[1] = 0;
    for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
        GXH(hipSetDevice(E.c[r].dev));
        GXH(hipMemcpy(ep + r, E.c[r].P.errflag, 4, hipMemcpyDeviceToHost));
    }
    if (ep[0] || ep[1]) {
        std::printf("!! multislot eager peer error T=%d: err[0]=%d err[1]=%d\n", T, ep[0], ep[1]);
        return false;
    }
    return true;
}

// GUARDRAILS §1.12: bind device & drain stream before any hipGraphExecDestroy!
static void ms_graphs_free(Engine& E) {
    for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
        (void)hipSetDevice(E.c[r].dev);
        if (E.st[r]) (void)hipStreamSynchronize(E.st[r]);
        for (int T = 2; T <= kMaxBatchSlots; ++T) {
            if (g_msexec_t[T][r]) {
                if (E.od[r]) E.od[r]->forget(g_msexec_t[T][r]);
                (void)hipGraphExecDestroy(g_msexec_t[T][r]);
                g_msexec_t[T][r] = nullptr;
            }
            if (g_msgraph_t[T][r]) {
                (void)hipGraphDestroy(g_msgraph_t[T][r]);
                g_msgraph_t[T][r] = nullptr;
            }
        }
        for (int s = 1; s < kMaxBatchSlots; ++s) {
            if (g_gexec_slot[s][r]) {
                if (E.od[r]) E.od[r]->forget(g_gexec_slot[s][r]);
                (void)hipGraphExecDestroy(g_gexec_slot[s][r]);
                g_gexec_slot[s][r] = nullptr;
            }
            if (g_ggraph_slot[s][r]) {
                (void)hipGraphDestroy(g_ggraph_slot[s][r]);
                g_ggraph_slot[s][r] = nullptr;
            }
        }
        if (g_ms_d_dice[r]) { (void)hipFree(g_ms_d_dice[r]); g_ms_d_dice[r] = nullptr; }
        if (g_ms_h_dice[r]) { (void)hipHostFree(g_ms_h_dice[r]); g_ms_h_dice[r] = nullptr; }
    }
    for (int T = 2; T <= kMaxBatchSlots; ++T) g_mscapt_t[T] = 0;
    if (g_ms_slot_pin)   { (void)hipHostFree(g_ms_slot_pin);   g_ms_slot_pin = nullptr; }
    if (g_ms_seeds_pin)  { (void)hipHostFree(g_ms_seeds_pin);  g_ms_seeds_pin = nullptr; }
    if (g_ms_abspos_pin) { (void)hipHostFree(g_ms_abspos_pin); g_ms_abspos_pin = nullptr; }
    if (g_ms_invt_pin)   { (void)hipHostFree(g_ms_invt_pin);   g_ms_invt_pin = nullptr; }
    g_ms_pin_ready = false;
    g_ms_pin_dev_ready = false;
}

static bool rollback_capture_a(Engine& E, int a) {
    if (g_rbcapt_t[a]) return true;
    if (!snap_ensure(E)) return false;
    std::vector<Args> Pa[2];
    for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
        GXH(hipSetDevice(E.c[r].dev));
        Pa[r].resize((size_t)kMaxT);
        for (int t = 0; t < kMaxT; ++t) Pa[r][(size_t)t] = batch_args(E.c[r].P, E.c[r].bs, t);
    }
    for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
        GXH(hipSetDevice(E.c[r].dev));
        GXH(hipStreamSynchronize(E.st[r]));
        GXH(hipStreamBeginCapture(E.st[r], hipStreamCaptureModeRelaxed));
        if (!gx::tp2::d3_rb::launch_rollback_d3<gx::ActiveSpec>(
                g_snap[r], Pa[r].data(), a, E.c[r].lay_dev, E.c[r].conv_base,
                E.c[r].ssm_base, E.c[r].bs, E.st[r])) {
            batch_snap_copy(g_snap[r], E.c[r].ssm_base, E.c[r].conv_base, E.c[r].P.ple_hist,
                            false, E.st[r], E.c[r].P.idx_tail, E.c[r].P.idx_dead,
                            E.c[r].ssm_q8_base, E.c[r].ssm_sc_base);
            tp2_rollback_b(Pa[r].data(), a, E.c[r].lay_dev, E.c[r].lay_h.data(),
                           E.c[r].conv_base, E.c[r].ssm_base, E.c[r].bs, E.st[r]);
        }
        gx::tp2::dc_box::launch_rollback_all<gx::ActiveSpec>(E.c[r].P, E.c[r].bs.pos, a, E.st[r]);
        GXH(hipStreamEndCapture(E.st[r], &g_rbgraph_t[a][r]));
        size_t nn = 0;
        GXH(hipGraphGetNodes(g_rbgraph_t[a][r], nullptr, &nn));
        GXH(hipGraphInstantiate(&g_rbexec_t[a][r], g_rbgraph_t[a][r], nullptr, nullptr, 0));
        if (E.od[r]) E.od[r]->note(g_rbexec_t[a][r], nn);
    }
    g_rbcapt_t[a] = 1;
    std::printf("  rollback graph captured for a=%d\n", a);
    return true;
}

// Wave 2A (§46.3): Pre-capture T=1, verify T=2..K+1, and rollback a=1..K+1 graphs BEFORE timed
// speculative decode windows so graph capture/instantiation never leaks into verify_ms/rollback_ms.
static bool spec_prewarm_graphs(Engine& E, int max_K, bool lazy) {
    const int maxT = std::min(max_K + 1, kMaxT);
    g_p2p_mode = 31;
    const int want_u1 = kv_pager_can_fast_unspilled(E, 0, 1) ? 1 : 0;
    for (int r = 0; r < gx::ActiveSpec::kTP; ++r) E.c[r].P.kv_pager_unspilled = want_u1;
    if ((!g_gexec[0] || g_gexec_unspilled != want_u1) && !p2p_capture(E)) return false;
    if (!snap_ensure(E, !lazy)) return false;
    batch_pin_ensure();
    const int lz = lazy ? 1 : 0;
    for (int T = 2; T <= maxT; ++T) {
        const int want_uT = kv_pager_can_fast_unspilled(E, 0, T) ? 1 : 0;
        for (int r = 0; r < gx::ActiveSpec::kTP; ++r) E.c[r].P.kv_pager_unspilled = want_uT;
        if (g_bcapt_t[lz][T] && g_bcapt_unspilled[lz][T] != want_uT) g_bcapt_t[lz][T] = 0;
        if (!g_bcapt_t[lz][T]) {
            std::vector<Args> Pa[2];
            for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
                GXH(hipSetDevice(E.c[r].dev));
                Pa[r].resize((size_t)T);
                for (int t = 0; t < T; ++t) Pa[r][(size_t)t] = batch_args(E.c[r].P, E.c[r].bs, t);
            }
            if (!batch_capture_t(E, T, Pa, lazy)) return false;
        }
    }
    for (int a = 1; a <= maxT; ++a) {
        if (!rollback_capture_a(E, a)) return false;
    }
    return true;
}

// §47.7 Wave D4A: host embedding + tree-ancestor PLE context gather (does NOT mutate E.hist!)
static void fill_tree_host(Engine& E, const int64_t* toks, gx::tp2::d4_tree::TreeDesc tree) {
    batch_pin_ensure();
    const int T = tree.T();
    int64_t all_rows[kMaxT * 16];
    const int64_t hlen = (int64_t)E.hist.size();
    const int64_t rb = gx::row_bytes(E.tok_emb.type, kEmbd);
    for (int t = 0; t < T; ++t) {
        const int64_t tok = toks[t];
        float* e = g_bemb_pin + (size_t)t * kD;
        gx::dequant_row(E.tok_emb.type, E.tok_emb.p + tok * rb, e, kEmbd);
        for (int c = 1; c < kHc; ++c)
            std::memcpy(e + (size_t)c * kEmbd, e, (size_t)kEmbd * 4);
        const int p1 = tree.par(t);
        const int p2 = (p1 >= 0) ? tree.par(p1) : -1;
        const int64_t c1 = (p1 >= 0) ? toks[p1] : ((hlen >= 1) ? E.hist[(size_t)(hlen - 1)] : -1);
        const int64_t c2 = (p2 >= 0) ? toks[p2]
                                     : ((p1 >= 0) ? ((hlen >= 1) ? E.hist[(size_t)(hlen - 1)] : -1)
                                                  : ((hlen >= 2) ? E.hist[(size_t)(hlen - 2)] : -1));
        ple::Ctx ctx(tok);
        ctx.c[1] = (c1 < 0 || c1 == ple::kPleEos) ? ple::kPleEos : c1;
        ctx.c[2] = (ctx.c[1] == ple::kPleEos || c2 < 0 || c2 == ple::kPleEos) ? ple::kPleEos : c2;
        ple::rows_for(ctx, E.heads, all_rows + t * ple::kHeads);
    }
    ple_read_rows(E, all_rows, T * ple::kHeads, g_bple_pin);
}

static bool tree_capture_cb(Engine& E, gx::tp2::d4_tree::TreeDesc tree, std::vector<Args>* Pa,
                            bool lazy = true) {
    if (!tree.valid()) return false;
    if (g_tcapt[tree.C][tree.B]) return true;
    const int T = tree.T();
    for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
        GXH(hipSetDevice(E.c[r].dev));
        GXH(hipStreamSynchronize(E.st[r]));
        if (g_texec[tree.C][tree.B][r]) {
            GXH(hipGraphExecDestroy(g_texec[tree.C][tree.B][r]));
            g_texec[tree.C][tree.B][r] = nullptr;
        }
        if (g_tgraph[tree.C][tree.B][r]) {
            GXH(hipGraphDestroy(g_tgraph[tree.C][tree.B][r]));
            g_tgraph[tree.C][tree.B][r] = nullptr;
        }
    }
    for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
        GXH(hipSetDevice(E.c[r].dev));
        GXH(hipStreamSynchronize(E.st[r]));
        GXH(hipStreamBeginCapture(E.st[r], hipStreamCaptureModeRelaxed));
        enqueue_card_p2p_b(E, r, Pa[r].data(), T, lazy, &tree);
        GXH(hipStreamEndCapture(E.st[r], &g_tgraph[tree.C][tree.B][r]));
        GXH(hipGraphInstantiate(&g_texec[tree.C][tree.B][r], g_tgraph[tree.C][tree.B][r],
                                nullptr, nullptr, 0));
    }
    g_tcapt[tree.C][tree.B] = 1;
    g_tcapt_unspilled[tree.C][tree.B] = Pa[0][0].kv_pager_unspilled;
    std::printf("  treewy graph captured for (C=%d, B=%d, T=%d)\n", tree.C, tree.B, T);
    return true;
}

static bool spec_prewarm_tree_graphs(Engine& E, int max_K, bool lazy) {
    const int maxT = std::min(max_K + 1, kMaxT);
    for (int C = 2; C <= 5 && C < maxT; ++C) {
        for (int B = 1; B <= 3 && B < C && (C + B) <= maxT; ++B) {
            gx::tp2::d4_tree::TreeDesc td{C, B};
            if (g_tcapt[C][B]) continue;
            std::vector<Args> Pa[2];
            for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
                GXH(hipSetDevice(E.c[r].dev));
                Pa[r].resize((size_t)td.T());
                for (int t = 0; t < td.T(); ++t) Pa[r][(size_t)t] = batch_args(E.c[r].P, E.c[r].bs, t);
            }
            if (!tree_capture_cb(E, td, Pa, lazy)) return false;
        }
    }
    return true;
}

static bool run_tree_fast(Engine& E, const int64_t* toks, gx::tp2::d4_tree::TreeDesc tree,
                          int pos0, bool use_graph, bool sync_after, bool lazy = true) {
    if (!tree.valid()) return false;
    const int T = tree.T();
    int max_d = 0;
    for (int t = 0; t < T; ++t) {
        const int d = tree.depth(t);
        if (d > max_d) max_d = d;
    }
    const int want_unsp = kv_pager_sync_decode_mode(E, pos0, max_d + 1);
    if (use_graph && g_tcapt[tree.C][tree.B] && g_tcapt_unspilled[tree.C][tree.B] != want_unsp) {
        g_tcapt[tree.C][tree.B] = 0;
    }
    std::vector<Args> Pa[2];
    batch_pin_ensure();
    for (int t = 0; t < T; ++t) g_bpos_pin[t] = pos0 + tree.depth(t);
    if (!use_graph || !g_tcapt[tree.C][tree.B]) {
        for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
            GXH(hipSetDevice(E.c[r].dev));
            Pa[r].resize((size_t)T);
            for (int t = 0; t < T; ++t) Pa[r][(size_t)t] = batch_args(E.c[r].P, E.c[r].bs, t);
        }
        if (use_graph && !g_tcapt[tree.C][tree.B]) {
            if (!tree_capture_cb(E, tree, Pa, lazy)) return false;
        }
    }
    fill_tree_host(E, toks, tree);
    int* ep = g_err_pin();
    if (gx::ActiveSpec::kTP > 1 && use_graph && d2_par_launch_enabled()) {
        struct TFCtx { Engine* E; int r; int C; int B; int T; bool sync_after; int* ep_slot; };
        auto run_card = [](void* vp) -> hipError_t {
            const TFCtx* c = static_cast<const TFCtx*>(vp);
            const int r = c->r;
            hipError_t e = hipSetDevice(c->E->c[r].dev);
            if (e == hipSuccess)
                e = hipMemcpyAsync(c->E->c[r].bs.pos, g_bpos_pin, (size_t)c->T * sizeof(int),
                                   hipMemcpyHostToDevice, c->E->st[r]);
            if (e == hipSuccess)
                e = hipMemcpyAsync(c->E->c[r].bs.R, g_bemb_pin, (size_t)c->T * kD * sizeof(float),
                                   hipMemcpyHostToDevice, c->E->st[r]);
            if (e == hipSuccess)
                e = hipMemcpyAsync(c->E->c[r].bs.ple_emb, g_bple_pin, (size_t)c->T * kEmbd * sizeof(float),
                                   hipMemcpyHostToDevice, c->E->st[r]);
            if (e == hipSuccess) e = hipGraphLaunch(g_texec[c->C][c->B][r], c->E->st[r]);
            if (c->sync_after) {
                if (e == hipSuccess)
                    e = hipMemcpyAsync(c->ep_slot, c->E->c[r].P.errflag, 4,
                                       hipMemcpyDeviceToHost, c->E->st[r]);
                if (e == hipSuccess) e = hipStreamSynchronize(c->E->st[r]);
            }
            return e;
        };
        TFCtx c0{&E, 0, tree.C, tree.B, T, sync_after, ep + 0};
        TFCtx c1{&E, 1, tree.C, tree.B, T, sync_after, ep + 16};
        GXH(g_dual_launch().run_parallel(run_card, &c0, run_card, &c1));
        if (!sync_after) return true;
        if (ep[0] || ep[16]) {
            std::printf("!! tree_fast peer exchange timeout at pos %d (C=%d,B=%d): err=%d,%d\n",
                        pos0, tree.C, tree.B, ep[0], ep[16]);
            return false;
        }
        return true;
    }
    for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
        GXH(hipSetDevice(E.c[r].dev));
        GXH(hipMemcpyAsync(E.c[r].bs.pos, g_bpos_pin, (size_t)T * sizeof(int),
                           hipMemcpyHostToDevice, E.st[r]));
        GXH(hipMemcpyAsync(E.c[r].bs.R, g_bemb_pin, (size_t)T * kD * sizeof(float),
                           hipMemcpyHostToDevice, E.st[r]));
        GXH(hipMemcpyAsync(E.c[r].bs.ple_emb, g_bple_pin, (size_t)T * kEmbd * sizeof(float),
                           hipMemcpyHostToDevice, E.st[r]));
    }
    if (use_graph) {
        for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
            GXH(hipSetDevice(E.c[r].dev));
            GXH(hipGraphLaunch(g_texec[tree.C][tree.B][r], E.st[r]));
        }
    } else {
        for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
            GXH(hipSetDevice(E.c[r].dev));
            enqueue_card_p2p_b(E, r, Pa[r].data(), T, lazy, &tree);
        }
    }
    if (!sync_after) return true;
    for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
        GXH(hipSetDevice(E.c[r].dev));
        GXH(hipStreamSynchronize(E.st[r]));
    }
    ep[0] = ep[1] = 0;
    for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
        GXH(hipSetDevice(E.c[r].dev));
        GXH(hipMemcpy(ep + r, E.c[r].P.errflag, 4, hipMemcpyDeviceToHost));
    }
    if (ep[0] || ep[1]) {
        std::printf("!! tree_fast peer exchange timeout at pos %d (C=%d,B=%d): err=%d,%d\n",
                    pos0, tree.C, tree.B, ep[0], ep[1]);
        return false;
    }
    return true;
}

static bool run_rollback_tree_fast(Engine& E, gx::tp2::d4_tree::PathDesc path) {
    if (!snap_ensure(E)) return false;
    int* ep = g_err_pin();
    if (gx::ActiveSpec::kTP > 1 && d2_par_launch_enabled()) {
        struct RTx { Engine* E; int r; gx::tp2::d4_tree::PathDesc path; int* ep_slot; };
        auto run_card = [](void* vp) -> hipError_t {
            const RTx* c = static_cast<const RTx*>(vp);
            const int r = c->r;
            hipError_t e = hipSetDevice(c->E->c[r].dev);
            if (e != hipSuccess) return e;
            if (!gx::tp2::d3_rb::launch_rollback_tree_d4<gx::ActiveSpec>(
                    g_snap[r], c->E->c[r].P, c->path, c->E->c[r].lay_dev, c->E->c[r].conv_base,
                    c->E->c[r].ssm_base, c->E->c[r].P.kc, c->E->c[r].P.vc, c->E->c[r].bs,
                    c->E->st[r]))
                return hipErrorInvalidValue;
            if (c->path.a > 0 && c->path.a <= 8) {
                gx::tp2::dc_box::launch_rollback_all<gx::ActiveSpec>(
                    c->E->c[r].P, c->E->c[r].bs.pos + c->path.idx[c->path.a - 1], 1, c->E->st[r]);
            }
            e = hipMemcpyAsync(c->ep_slot, c->E->c[r].P.errflag, 4, hipMemcpyDeviceToHost,
                               c->E->st[r]);
            if (e == hipSuccess) e = hipStreamSynchronize(c->E->st[r]);
            return e;
        };
        RTx c0{&E, 0, path, ep + 0};
        RTx c1{&E, 1, path, ep + 16};
        GXH(g_dual_launch().run_parallel(run_card, &c0, run_card, &c1));
        if (ep[0] || ep[16]) return false;
        return true;
    }
    for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
        GXH(hipSetDevice(E.c[r].dev));
        if (!gx::tp2::d3_rb::launch_rollback_tree_d4<gx::ActiveSpec>(
                g_snap[r], E.c[r].P, path, E.c[r].lay_dev, E.c[r].conv_base, E.c[r].ssm_base,
                E.c[r].P.kc, E.c[r].P.vc, E.c[r].bs, E.st[r]))
            return false;
        if (path.a > 0 && path.a <= 8) {
            gx::tp2::dc_box::launch_rollback_all<gx::ActiveSpec>(
                E.c[r].P, E.c[r].bs.pos + path.idx[path.a - 1], 1, E.st[r]);
        }
    }
    for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
        GXH(hipSetDevice(E.c[r].dev));
        GXH(hipStreamSynchronize(E.st[r]));
    }
    return true;
}


// Exact partial-accept rollback: restore the pre-window snapshot, then replay only the accepted
// tokens.  With use_graph the replay is one graph launch per card.
static bool run_rollback_fast(Engine& E, int a, bool use_graph) {
    if (a < 1 || a > kMaxT) return false;
    if (!snap_ensure(E)) return false;
    int* ep = g_err_pin();
    if (use_graph) {
        if (!g_rbcapt_t[a] && !rollback_capture_a(E, a)) return false;
        if (gx::ActiveSpec::kTP > 1 && d2_par_launch_enabled()) {
            struct RBCtx { Engine* E; int r; int a; int* ep_slot; };
            auto run_card = [](void* vp) -> hipError_t {
                const RBCtx* c = static_cast<const RBCtx*>(vp);
                const int r = c->r;
                hipError_t e = hipSetDevice(c->E->c[r].dev);
                if (e == hipSuccess) e = gx_launch_graph(*c->E, r, g_rbexec_t[c->a][r]);
                if (e == hipSuccess)
                    e = hipMemcpyAsync(c->ep_slot, c->E->c[r].P.errflag, 4,
                                       hipMemcpyDeviceToHost, c->E->st[r]);
                if (e == hipSuccess) e = hipStreamSynchronize(c->E->st[r]);
                return e;
            };
            RBCtx c0{&E, 0, a, ep + 0};
            RBCtx c1{&E, 1, a, ep + 16};
            for (int r = 0; r < gx::ActiveSpec::kTP; ++r) gx_prepare_graph(E, r, g_rbexec_t[a][r]);
            GXH(g_dual_launch().run_parallel(run_card, &c0, run_card, &c1));
            if (ep[0] || ep[16]) {
                std::printf("!! rollback_fast error flag: %d %d\n", ep[0], ep[16]);
                return false;
            }
            return true;
        }
        for (int r = 0; r < gx::ActiveSpec::kTP; ++r) gx_prepare_graph(E, r, g_rbexec_t[a][r]);
        for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
            GXH(hipSetDevice(E.c[r].dev));
            GXH(gx_launch_graph(E, r, g_rbexec_t[a][r]));
        }
    } else {
        std::vector<Args> Pa[2];
        for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
            GXH(hipSetDevice(E.c[r].dev));
            Pa[r].resize((size_t)kMaxT);
            for (int t = 0; t < kMaxT; ++t) Pa[r][(size_t)t] = batch_args(E.c[r].P, E.c[r].bs, t);
        }
        for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
            GXH(hipSetDevice(E.c[r].dev));
            if (!gx::tp2::d3_rb::launch_rollback_d3<gx::ActiveSpec>(
                    g_snap[r], Pa[r].data(), a, E.c[r].lay_dev, E.c[r].conv_base,
                    E.c[r].ssm_base, E.c[r].bs, E.st[r])) {
                batch_snap_copy(g_snap[r], E.c[r].ssm_base, E.c[r].conv_base, E.c[r].P.ple_hist, false,
                                E.st[r], E.c[r].P.idx_tail, E.c[r].P.idx_dead,
                                E.c[r].ssm_q8_base, E.c[r].ssm_sc_base);
                if (!tp2_rollback_b(Pa[r].data(), a, E.c[r].lay_dev, E.c[r].lay_h.data(),
                                    E.c[r].conv_base, E.c[r].ssm_base, E.c[r].bs, E.st[r]))
                    return false;
            }
            gx::tp2::dc_box::launch_rollback_all<gx::ActiveSpec>(E.c[r].P, E.c[r].bs.pos, a, E.st[r]);
        }
    }
    for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
        GXH(hipSetDevice(E.c[r].dev));
        GXH(hipStreamSynchronize(E.st[r]));
    }
    ep[0] = ep[1] = 0;
    for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
        GXH(hipSetDevice(E.c[r].dev));
        GXH(hipMemcpy(ep + r, E.c[r].P.errflag, 4, hipMemcpyDeviceToHost));
    }
    if (ep[0] || ep[1]) {
        std::printf("!! rollback_fast error flag: %d %d\n", ep[0], ep[1]);
        return false;
    }
    return true;
}


// Â§44.18 STEP 3 diagnostic: compare the recurrent state after a sequential a-token run against the
// state after `window + rollback(a)`, one tensor class at a time, to localise a replay error.
static bool batch_rb_diag(Engine& E, const int64_t* toks, int T, int a, int fill_to) {
    const int pos0 = fill_to;
    const size_t nssm = (size_t)kLocVHeads * 128 * 128;   // one layer
    const size_t nconv = (size_t)kGdnQkvLoc * 4;         // one layer
    const size_t nple = (size_t)kD * kPleHist;
    std::printf("\n-- Â§44.18 rollback state diag: T=%d a=%d pos0=%d --\n", T, a, pos0);
    if (g_gdn_i8) {
        std::printf("  (skipped under --gdn-i8: ssm_base is 1-layer scratch)\n");
        return true;
    }
    if (!snap_ensure(E)) return false;
    std::vector<float> ssm_s(nssm), conv_s(nconv), ple_s(nple);
    std::vector<float> ssm_b(nssm), conv_b(nconv), ple_b(nple);
    // (A) sequential reference state after `a` tokens
    if (!batch_prefill(E, fill_to)) return false;
    for (int t = 0; t < a; ++t) {
        set_pos(E, pos0 + t);
        if (!run_token(E, toks[t], pos0 + t, false, nullptr)) return false;
    }
    for (int r = 0; r < 1; ++r) {
        GXH(hipSetDevice(E.c[r].dev));
        GXH(hipStreamSynchronize(E.st[r]));
        GXH(hipMemcpy(ssm_s.data(), E.c[r].ssm_base + nssm, nssm * 4, hipMemcpyDeviceToHost));
        GXH(hipMemcpy(conv_s.data(), E.c[r].conv_base + nconv, nconv * 4, hipMemcpyDeviceToHost));
        GXH(hipMemcpy(ple_s.data(), E.c[r].P.ple_hist, nple * 4, hipMemcpyDeviceToHost));
    }
    // (B) window + rollback(a)
    if (!batch_prefill(E, fill_to)) return false;
    std::vector<Args> Pa[2];
    for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
        GXH(hipSetDevice(E.c[r].dev));
        Pa[r].resize((size_t)T);
        for (int t = 0; t < T; ++t) Pa[r][(size_t)t] = batch_args(E.c[r].P, E.c[r].bs, t);
        batch_snap_copy(g_snap[r], E.c[r].ssm_base, E.c[r].conv_base, E.c[r].P.ple_hist, true,
                        E.st[r], E.c[r].P.idx_tail, E.c[r].P.idx_dead,
                        E.c[r].ssm_q8_base, E.c[r].ssm_sc_base);
        GXH(hipStreamSynchronize(E.st[r]));
    }
    if (!run_batch(E, toks, T, pos0, nullptr, nullptr)) return false;
    for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
        GXH(hipSetDevice(E.c[r].dev));
        Pa[r].resize((size_t)T);
        for (int t = 0; t < T; ++t) Pa[r][(size_t)t] = batch_args(E.c[r].P, E.c[r].bs, t);
        if (!gx::tp2::d3_rb::launch_rollback_d3<gx::ActiveSpec>(
                g_snap[r], Pa[r].data(), a, E.c[r].lay_dev, E.c[r].conv_base,
                E.c[r].ssm_base, E.c[r].bs, E.st[r])) {
            batch_snap_copy(g_snap[r], E.c[r].ssm_base, E.c[r].conv_base, E.c[r].P.ple_hist, false,
                            E.st[r], E.c[r].P.idx_tail, E.c[r].P.idx_dead,
                            E.c[r].ssm_q8_base, E.c[r].ssm_sc_base);
            if (!tp2_rollback_b(Pa[r].data(), a, E.c[r].lay_dev, E.c[r].lay_h.data(),
                                E.c[r].conv_base, E.c[r].ssm_base, E.c[r].bs, E.st[r]))
                return false;
        }
        gx::tp2::dc_box::launch_rollback_all<gx::ActiveSpec>(E.c[r].P, E.c[r].bs.pos, a, E.st[r]);
        GXH(hipStreamSynchronize(E.st[r]));
    }
    for (int r = 0; r < 1; ++r) {
        GXH(hipSetDevice(E.c[r].dev));
        GXH(hipMemcpy(ssm_b.data(), E.c[r].ssm_base + nssm, nssm * 4, hipMemcpyDeviceToHost));
        GXH(hipMemcpy(conv_b.data(), E.c[r].conv_base + nconv, nconv * 4, hipMemcpyDeviceToHost));
        GXH(hipMemcpy(ple_b.data(), E.c[r].P.ple_hist, nple * 4, hipMemcpyDeviceToHost));
    }
    // also compare the raw pre-conv qkv the two paths fed to k_gdn_conv for the last accepted token
    std::vector<float> qkv_s((size_t)kGdnQkvLoc), qkv_b((size_t)kGdnQkvLoc);
    {
        GXH(hipSetDevice(E.c[0].dev));
        GXH(hipMemcpy(qkv_s.data(), E.c[0].P.qkv, qkv_s.size() * 4, hipMemcpyDeviceToHost));
        GXH(hipMemcpy(qkv_b.data(), E.c[0].bs.qkv, qkv_b.size() * 4, hipMemcpyDeviceToHost));
    }
    const Cmp cq = compare(qkv_b.data(), qkv_s.data(), (int64_t)kGdnQkvLoc);
    std::printf("  qkv seq[0..3] %.5f %.5f %.5f %.5f\n", qkv_s[0], qkv_s[1], qkv_s[2], qkv_s[3]);
    std::printf("  qkv bat[0..3] %.5f %.5f %.5f %.5f\n", qkv_b[0], qkv_b[1], qkv_b[2], qkv_b[3]);
    std::printf("  state qkv    : cos %.8f maxabs %.6f\n", cq.cos, cq.maxabs);
    for (int ch = 0; ch < 2; ++ch) {
        const float* hs = conv_s.data() + (size_t)ch * 4;
        const float* hb = conv_b.data() + (size_t)ch * 4;
        std::printf("  ring ch%d seq %.5f %.5f %.5f %.5f | bat %.5f %.5f %.5f %.5f\n", ch, hs[0],
                    hs[1], hs[2], hs[3], hb[0], hb[1], hb[2], hb[3]);
    }
    const Cmp cs = compare(ssm_b.data(), ssm_s.data(), (int64_t)nssm);
    const Cmp cc = compare(conv_b.data(), conv_s.data(), (int64_t)nconv);
    const Cmp cp = compare(ple_b.data(), ple_s.data(), (int64_t)nple);
    std::printf("  state L1 ssm : cos %.8f maxabs %.6f\n", cs.cos, cs.maxabs);
    std::printf("  state L1 conv: cos %.8f maxabs %.6f\n", cc.cos, cc.maxabs);
    std::printf("  state ple    : cos %.8f maxabs %.6f\n", cp.cos, cp.maxabs);
    return true;
}
static bool batch_rollback(Engine& E, const int64_t* toks, int T, int a, int fill_to, int extra) {
    const int pos0 = fill_to;
    std::printf("\n-- Â§44.18 rollback: T=%d accept a=%d pos0=%d extra=%d --\n", T, a, pos0, extra);
    if (!snap_ensure(E)) return false;
    std::vector<int> ref_ids, got_ids;
    std::vector<float> ref_lg, got_lg;
    // (A) reference: every window token through the untouched T=1 path, then greedy continuation
    if (!batch_prefill(E, fill_to)) return false;
    for (int t = 0; t < T; ++t) {
        set_pos(E, pos0 + t);
        if (!run_token(E, toks[t], pos0 + t, false, nullptr)) return false;
    }
    {
        std::vector<float> lg((size_t)kNVocab, 0.0f);
        read_logits(E, lg);
        int64_t cur = argmax(lg.data(), (int64_t)lg.size());
        for (int k = 0; k < extra; ++k) {
            ref_ids.push_back((int)cur);
            set_pos(E, pos0 + T + k);
            if (!run_token(E, cur, pos0 + T + k, false, nullptr)) return false;
            read_logits(E, lg);
            cur = argmax(lg.data(), (int64_t)lg.size());
        }
        ref_lg = lg;
    }
    // (B) snapshot, one T-token window, roll back to `a`, then the same tail through T=1
    if (!batch_prefill(E, fill_to)) return false;
    for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
        GXH(hipSetDevice(E.c[r].dev));
        batch_snap_copy(g_snap[r], E.c[r].ssm_base, E.c[r].conv_base, E.c[r].P.ple_hist, true,
                        E.st[r], E.c[r].P.idx_tail, E.c[r].P.idx_dead,
                        E.c[r].ssm_q8_base, E.c[r].ssm_sc_base);
        GXH(hipStreamSynchronize(E.st[r]));
    }
    if (!run_batch(E, toks, T, pos0, nullptr, nullptr)) return false;
    std::vector<Args> Pa[2];
    for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
        GXH(hipSetDevice(E.c[r].dev));
        Pa[r].resize((size_t)T);
        for (int t = 0; t < T; ++t) Pa[r][(size_t)t] = batch_args(E.c[r].P, E.c[r].bs, t);
        if (!gx::tp2::d3_rb::launch_rollback_d3<gx::ActiveSpec>(
                g_snap[r], Pa[r].data(), a, E.c[r].lay_dev, E.c[r].conv_base,
                E.c[r].ssm_base, E.c[r].bs, E.st[r])) {
            batch_snap_copy(g_snap[r], E.c[r].ssm_base, E.c[r].conv_base, E.c[r].P.ple_hist, false,
                            E.st[r], E.c[r].P.idx_tail, E.c[r].P.idx_dead,
                            E.c[r].ssm_q8_base, E.c[r].ssm_sc_base);
            if (!tp2_rollback_b(Pa[r].data(), a, E.c[r].lay_dev, E.c[r].lay_h.data(),
                                E.c[r].conv_base, E.c[r].ssm_base, E.c[r].bs, E.st[r]))
                return false;
        }
        gx::tp2::dc_box::launch_rollback_all<gx::ActiveSpec>(E.c[r].P, E.c[r].bs.pos, a, E.st[r]);
        GXH(hipStreamSynchronize(E.st[r]));
    }
    E.hist.resize((size_t)(pos0 + a));   // the rejected suffix never happened
    for (int t = a; t < T; ++t) {
        set_pos(E, pos0 + t);
        if (!run_token(E, toks[t], pos0 + t, false, nullptr)) return false;
    }
    {
        std::vector<float> lg((size_t)kNVocab, 0.0f);
        read_logits(E, lg);
        int64_t cur = argmax(lg.data(), (int64_t)lg.size());
        for (int k = 0; k < extra; ++k) {
            got_ids.push_back((int)cur);
            set_pos(E, pos0 + T + k);
            if (!run_token(E, cur, pos0 + T + k, false, nullptr)) return false;
            read_logits(E, lg);
            cur = argmax(lg.data(), (int64_t)lg.size());
        }
        got_lg = lg;
    }
    int diffs = 0;
    for (size_t k = 0; k < ref_ids.size() && k < got_ids.size(); ++k)
        if (ref_ids[k] != got_ids[k]) {
            if (diffs < 4)
                std::printf("  id[%zu] ref %d got %d\n", k, ref_ids[k], got_ids[k]);
            ++diffs;
        }
    const Cmp c = compare(got_lg.data(), ref_lg.data(), kNVocab);
    std::printf("  rollback a=%d/%d  ids %zu/%zu  diffs %d  logits cos %.8f maxabs %.6f\n", a, T,
                ref_ids.size(), got_ids.size(), diffs, c.cos, c.maxabs);
    char d1[96], d2[96];
    std::snprintf(d1, sizeof(d1), "%d diffs over %zu ids", diffs, ref_ids.size());
    std::snprintf(d2, sizeof(d2), "cos %.8f maxabs %.6f", c.cos, c.maxabs);
    gate(diffs == 0 && ref_ids.size() == got_ids.size(), "Rollback token ids", d1);
    gate(c.cos >= 0.99999 && c.maxabs == 0.0f, "Rollback logits", d2);
    return true;
}

static bool batch_parity(Engine& E, const int64_t* toks, int T, int fill_to) {
    const int pos0 = fill_to;
    std::printf("\n-- Â§44.18 batched parity: T=%d pos0=%d --\n", T, pos0);
    // (1) sequential reference on the untouched T=1 path

    if (!batch_prefill(E, fill_to)) return false;
    std::vector<std::vector<float>> ref((size_t)T);
    const auto t0 = std::chrono::steady_clock::now();
    for (int t = 0; t < T; ++t) {   // the fast T=1 path (no taps, no per-phase host sync)
        set_pos(E, pos0 + t);
        if (!run_token(E, toks[t], pos0 + t, false, nullptr)) return false;
        ref[(size_t)t].resize((size_t)kNVocab);
        read_logits(E, ref[(size_t)t]);
    }
    const auto t1 = std::chrono::steady_clock::now();
    double seq_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    // (2) batched window from the identical state
    if (!batch_prefill(E, fill_to)) return false;
    std::vector<std::vector<float>> got;
    double win_ms = 0.0;
    if (!run_batch(E, toks, T, pos0, &got, &win_ms)) return false;
    // (3) per-token comparison
    int argmax_ok = 0, top10_ok = 0;
    double worst_cos = 1.0;
    for (int t = 0; t < T; ++t) {
        const std::vector<float>& a = ref[(size_t)t];
        const std::vector<float>& b = got[(size_t)t];
        const Cmp c = compare(b.data(), a.data(), kNVocab);
        const int ab = argmax(b.data(), kNVocab), aa = argmax(a.data(), kNVocab);
        const std::vector<int> tb = topk(b.data(), kNVocab, 10), ta = topk(a.data(), kNVocab, 10);
        int hit = 0;
        for (int i = 0; i < 10; ++i)
            for (int j = 0; j < 10; ++j)
                if (tb[(size_t)i] == ta[(size_t)j]) ++hit;
        argmax_ok += (ab == aa);
        top10_ok += (hit == 10);
        if (c.cos < worst_cos) worst_cos = c.cos;
        std::printf("  t%d cos %.8f  argmax %d/%d  top10 %d/10  maxabs %.6f  l2 %.4f (ref %.4f)\n", t,
                    c.cos, ab, aa, hit, c.maxabs, c.l2a, c.l2b);
    }
    std::printf("  worst cos %.8f  argmax %d/%d  top10 %d/%d  |  seq %.3f ms (%.3f ms/tok)  "
                "batch %.3f ms (%.3f ms/tok)  speedup %.2fx\n",
                worst_cos, argmax_ok, T, top10_ok, T, seq_ms, seq_ms / T, win_ms, win_ms / T,
                seq_ms / (win_ms > 1e-9 ? win_ms : 1e-9));
    gate(worst_cos >= 0.99995, "Batch logits cos", "worst " + std::to_string(worst_cos));
    gate(argmax_ok == T, "Batch argmax", std::to_string(argmax_ok) + "/" + std::to_string(T));
    gate(top10_ok == T, "Batch top10", std::to_string(top10_ok) + "/" + std::to_string(T));
    return true;
}


// Â§44.19: stress the batched all-reduce across many consecutive windows.  N windows run back to back
// through the 16-slot ring, then the same N*T tokens are replayed one at a time on the T=1 path; every
// argmax must agree, which only holds if no exchange ever read a still-unpublished slot.
static bool batch_stress(Engine& E, const int64_t* toks, int T, int fill_to, int reps) {
    const int pos0 = fill_to;
    std::printf("\n-- Â§44.19 batched AR stress: T=%d pos0=%d windows=%d --\n", T, pos0, reps);
    std::vector<int> bid, rid;
    double ms_batch = 0.0;
    if (!batch_prefill(E, fill_to)) return false;
    for (int r = 0; r < reps; ++r) {
        std::vector<std::vector<float>> got;
        double ms = 0.0;
        if (!run_batch(E, toks, T, pos0 + r * T, &got, &ms)) return false;
        ms_batch += ms;
        for (int t = 0; t < T; ++t) bid.push_back(argmax(got[(size_t)t].data(), kNVocab));
    }
    if (!batch_prefill(E, fill_to)) return false;
    const auto t0 = std::chrono::steady_clock::now();
    for (int k = 0; k < reps * T; ++k) {
        set_pos(E, pos0 + k);
        if (!run_token(E, toks[k % T], pos0 + k, false, nullptr)) return false;
        std::vector<float> lg((size_t)kNVocab);
        read_logits(E, lg);
        rid.push_back(argmax(lg.data(), kNVocab));
    }
    const double seq_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    int diffs = 0;
    for (size_t i = 0; i < bid.size() && i < rid.size(); ++i)
        if (bid[i] != rid[i]) ++diffs;
    std::printf("  %d tokens: id diffs %d | batch %.1f ms (%.3f ms/tok) | seq %.1f ms\n",
                (int)bid.size(), diffs, ms_batch, ms_batch / (double)(reps * T), seq_ms);
    char buf[128];
    std::snprintf(buf, sizeof(buf), "%d id diffs over %d tokens across %d windows", diffs,
                  (int)bid.size(), reps);
    gate(diffs == 0, "AR stress ids", buf);
    std::printf("  stress %.3f ms/window  %.3f ms/tok\n", ms_batch / reps,
                ms_batch / (double)(reps * T));
    return true;
}

static int pick_tok(Engine& E) {
    if constexpr (gx::ActiveSpec::kTP == 1) return E.c[0].P.am_idx[0];
    const float v0 = E.c[0].P.am_val[0], v1 = E.c[0].P.am_val[1];
    const int i0 = E.c[0].P.am_idx[0], i1 = E.c[0].P.am_idx[1];
    return (v1 > v0) ? i1 : i0;
}

// Wave D3B (§47.5): unified greedy / DICE counter-based Gumbel-max token picker for T=1.
// Bit-identical to spec_decode verify row at `abs_pos` for both pure-temp and filtered sampling.
static int pick_tok_eval(Engine& E, int abs_pos) {
    if (!g_dice_cfg.is_stochastic()) return pick_tok(E);
    if (g_dice_cfg.is_filtered()) {
        float vbuf[2 * kHeadTopkOut];
        int ibuf[2 * kHeadTopkOut];
        int nc = 0;
        double mx = 0.0, sum = 0.0;
        read_topk64(E, 1.0f / g_dice_cfg.temp, vbuf, ibuf, nc, mx, sum);
        return gx_dice::dice_select_topk(vbuf, ibuf, nc, mx, sum, g_dice_cfg, abs_pos);
    }
    if (!g_dice_h_out)
        GXH(hipHostMalloc((void**)&g_dice_h_out, 4 * sizeof(float), hipHostMallocPortable));
    for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
        GXH(hipSetDevice(E.c[r].dev));
        if (!g_dice_d_out[r]) GXH(hipMalloc((void**)&g_dice_d_out[r], 2 * sizeof(float)));
        gx_dice::k_row_gumbel_argmax<<<1, 256, 0, E.st[r]>>>(
            E.c[r].P.logits_loc, (int)kHeadRowsLoc, r * (int)kHeadRowsLoc,
            g_dice_cfg.seed, abs_pos, 1.0f / g_dice_cfg.temp, g_dice_d_out[r]);
        GXH(hipMemcpyAsync(g_dice_h_out + r * 2, g_dice_d_out[r], 2 * sizeof(float),
                           hipMemcpyDeviceToHost, E.st[r]));
    }
    for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
        GXH(hipSetDevice(E.c[r].dev));
        GXH(hipStreamSynchronize(E.st[r]));
    }
    if constexpr (gx::ActiveSpec::kTP == 1) return (int)g_dice_h_out[1];
    const float v0 = g_dice_h_out[0], v1 = g_dice_h_out[2];
    const int i0 = (int)g_dice_h_out[1], i1 = (int)g_dice_h_out[3];
    return (v1 > v0) ? ((int)kHeadRowsLoc + i1) : i0;
}

// §54 (v0.2.1): Per-request T=1 DICE/greedy token picker (exact twin of `pick_tok_eval` with explicit cfg).
static int pick_tok_eval_cfg(Engine& E, int abs_pos, const gx_dice::DiceSampleCfg& cfg) {
    if (!cfg.is_stochastic()) return pick_tok(E);
    if (cfg.is_filtered()) {
        float vbuf[2 * kHeadTopkOut];
        int ibuf[2 * kHeadTopkOut];
        int nc = 0;
        double mx = 0.0, sum = 0.0;
        read_topk64(E, 1.0f / cfg.temp, vbuf, ibuf, nc, mx, sum);
        return gx_dice::dice_select_topk(vbuf, ibuf, nc, mx, sum, cfg, abs_pos);
    }
    if (!g_dice_h_out)
        GXH(hipHostMalloc((void**)&g_dice_h_out, 4 * sizeof(float), hipHostMallocPortable));
    for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
        GXH(hipSetDevice(E.c[r].dev));
        if (!g_dice_d_out[r]) GXH(hipMalloc((void**)&g_dice_d_out[r], 2 * sizeof(float)));
        gx_dice::k_row_gumbel_argmax<<<1, 256, 0, E.st[r]>>>(
            E.c[r].P.logits_loc, (int)kHeadRowsLoc, r * (int)kHeadRowsLoc,
            cfg.seed, abs_pos, 1.0f / cfg.temp, g_dice_d_out[r]);
        GXH(hipMemcpyAsync(g_dice_h_out + r * 2, g_dice_d_out[r], 2 * sizeof(float),
                           hipMemcpyDeviceToHost, E.st[r]));
    }
    for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
        GXH(hipSetDevice(E.c[r].dev));
        GXH(hipStreamSynchronize(E.st[r]));
    }
    if constexpr (gx::ActiveSpec::kTP == 1) return (int)g_dice_h_out[1];
    const float v0 = g_dice_h_out[0], v1 = g_dice_h_out[2];
    const int i0 = (int)g_dice_h_out[1], i1 = (int)g_dice_h_out[3];
    return (v1 > v0) ? ((int)kHeadRowsLoc + i1) : i0;
}

// §54 (v0.2.1): Batched multi-slot DICE/greedy sampler over `E.c[r].bs.logits_loc[0..T-1]`.
// Handles arbitrary mixes of greedy, pure-temp DICE, and filtered DICE across slots in <= 2 GPU
// launches, 0-ULP bit-identical to `pick_tok_eval_cfg` for every slot!
static void pick_toks_multislot_dice(Engine& E, int T, const int* abs_pos_arr,
                                     const gx_dice::DiceSampleCfg* cfgs, int* out_toks,
                                     bool used_graph_pub = true) {
    ms_pin_dev_ensure(E);
    bool need_pure_dice = false;
    bool need_filt_dice = false;
    for (int t = 0; t < T; ++t) {
        if (!cfgs[t].is_stochastic()) {
            if (!used_graph_pub) need_pure_dice = true;
        } else if (cfgs[t].is_filtered()) {
            need_filt_dice = true;
        } else {
            need_pure_dice = true;
        }
    }
    // 1. Greedy slots when in-graph `k_batch_pub_greedy_s50` already populated `g_bvfold_pin`.
    if (used_graph_pub) {
        for (int t = 0; t < T; ++t) {
            if (cfgs[t].is_stochastic()) continue;
            const int i0 = (int)g_bvfold_pin[0][t * 2 + 1];
            if constexpr (gx::ActiveSpec::kTP > 1) {
                const float v0 = g_bvfold_pin[0][t * 2 + 0];
                const float v1 = g_bvfold_pin[1][t * 2 + 0];
                const int i1 = (int)g_bvfold_pin[1][t * 2 + 1];
                out_toks[t] = (v1 > v0) ? ((int)kHeadRowsLoc + i1) : i0;
            } else {
                out_toks[t] = i0;
            }
        }
    }
    // 2. Pure-temp DICE slots (and eager greedy if `!used_graph_pub`) in ONE launch per card.
    if (need_pure_dice) {
        for (int t = 0; t < T; ++t) {
            g_ms_seeds_pin[t]  = cfgs[t].seed;
            g_ms_abspos_pin[t] = abs_pos_arr[t];
            g_ms_invt_pin[t]   = (cfgs[t].is_stochastic() && !cfgs[t].is_filtered())
                                     ? (1.0f / cfgs[t].temp)
                                     : 0.0f;
        }
        std::atomic_thread_fence(std::memory_order_seq_cst);
        for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
            GXH(hipSetDevice(E.c[r].dev));
            gx_dice::k_row_gumbel_argmax_ms<<<T, 256, 0, E.st[r]>>>(
                E.c[r].bs.logits_loc, (int)kHeadRowsLoc, r * (int)kHeadRowsLoc,
                g_ms_seeds_dev[r], g_ms_abspos_dev[r], g_ms_invt_dev[r], g_ms_d_dice[r]);
            GXH(hipMemcpyAsync(g_ms_h_dice[r], g_ms_d_dice[r], (size_t)T * 2u * sizeof(float),
                               hipMemcpyDeviceToHost, E.st[r]));
        }
        for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
            GXH(hipSetDevice(E.c[r].dev));
            GXH(hipStreamSynchronize(E.st[r]));
        }
        for (int t = 0; t < T; ++t) {
            if (cfgs[t].is_filtered()) continue;
            if (!cfgs[t].is_stochastic() && used_graph_pub) continue;
            const int i0 = (int)g_ms_h_dice[0][t * 2 + 1];
            if constexpr (gx::ActiveSpec::kTP > 1) {
                const float v0 = g_ms_h_dice[0][t * 2 + 0];
                const float v1 = g_ms_h_dice[1][t * 2 + 0];
                const int i1 = (int)g_ms_h_dice[1][t * 2 + 1];
                out_toks[t] = (v1 > v0) ? ((int)kHeadRowsLoc + i1) : i0;
            } else {
                out_toks[t] = i0;
            }
        }
    }
    // 3. Filtered DICE slots in ONE launch of `k_head_topk_ms` per card + host `dice_select_topk`.
    if (need_filt_dice) {
        ensure_topk_batch_pin();
        for (int t = 0; t < T; ++t) {
            g_ms_invt_pin[t] = cfgs[t].is_filtered() ? (1.0f / cfgs[t].temp) : 0.0f;
        }
        std::atomic_thread_fence(std::memory_order_seq_cst);
        for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
            GXH(hipSetDevice(E.c[r].dev));
            k_head_topk_ms<<<T, 1024, 2 * 1024 * sizeof(float), E.st[r]>>>(
                E.c[r].bs.logits_loc, (int)kHeadRowsLoc,
                g_topk_pin_b + (size_t)r * (size_t)gx::tp2::kMaxT, g_ms_invt_dev[r]);
        }
        for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
            GXH(hipSetDevice(E.c[r].dev));
            GXH(hipStreamSynchronize(E.st[r]));
        }
        float vbuf[2 * kHeadTopkOut];
        int ibuf[2 * kHeadTopkOut];
        for (int t = 0; t < T; ++t) {
            if (!cfgs[t].is_filtered()) continue;
            const TkPin* a0 = g_topk_pin_b + t;
            const TkPin* b0 = (gx::ActiveSpec::kTP > 1) ? (g_topk_pin_b + gx::tp2::kMaxT + t) : a0;
            const double mx = (gx::ActiveSpec::kTP > 1)
                                  ? (double)(a0->mx > b0->mx ? a0->mx : b0->mx)
                                  : (double)a0->mx;
            const double sum = (gx::ActiveSpec::kTP > 1)
                                   ? ((double)a0->sum * std::exp((double)a0->mx - mx) +
                                      (double)b0->sum * std::exp((double)b0->mx - mx))
                                   : (double)a0->sum;
            int nc = 0;
            for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
                const TkPin* p = (r == 0) ? a0 : b0;
                const int lim = std::max(0, std::min(p->n, kHeadTopkOut));
                for (int i = 0; i < lim; ++i) {
                    if (p->idx[i] < 0) break;
                    vbuf[nc] = p->val[i];
                    ibuf[nc] = r * (int)kHeadRowsLoc + p->idx[i];
                    ++nc;
                }
            }
            out_toks[t] = gx_dice::dice_select_topk(vbuf, ibuf, nc, mx, sum, cfgs[t], abs_pos_arr[t]);
        }
    }
}

// ---------------------------------------------------------------- Â§44.9 batch eval
// One model load, N independent prompt/generate cases.  Input line  <tag>|<id>,<id>,...
// Output line <tag>|<gen>,<gen>,...  Generation uses pick_tok (the shared pinned argmax
// pair), i.e. exactly the production decode path, not a logits round trip.
static void pool_adapt(Engine& E, int step);   // Â§44.16 swapper (defined with the expert pool)
static void pool_report(Engine& E, const char* tag);
// §47.1 Wave D0: two-zone PfRun VRAM borrow & post-prefill warm-expert promotion
static void pool_ovf_release(Engine& E);
static void pool_after_prefill(Engine& E);
static void pool_borrow_idle(Engine& E);
// §50.5 Lever 1: 100%-DIFF=0 committed-token deterministic live adaptation
static bool pool_det_adapt_on();
static void pool_det_reset();
static bool pool_is_high_res();
static int  pool_det_next_boundary(int dec_fwd);
static void pool_note_committed(Engine& E, int n_comm, const int8_t* t_idx = nullptr);
static void pool_adapt_det(Engine& E, int dec_fwd);
static void pool_det_drain();
static void pool_reset_stats(Engine& E);

// Stage 4 (v0.2.0): Lossless 0-ULP Exact Burst Verifier (`T = kMaxT+1 .. kBurstMaxT`)
static inline bool burst_is_enabled() {
    if (g_burst_cli >= 0) return g_burst_cli != 0;
    return gx::tp2::burst_ex::burst_env_enabled();
}

static void burst_fill_host(Engine& E, gx::tp2::burst_ex::BurstCtx& C, const int64_t* toks, int T) {
    int64_t all_rows[gx::tp2::burst_ex::kBurstMaxT * 16];
    const int64_t rb = gx::row_bytes(E.tok_emb.type, kEmbd);
    for (int t = 0; t < T; ++t) {
        const int64_t tok = toks[t];
        E.hist.push_back(tok);
        float* e = C.h.emb_pin + (size_t)t * (size_t)kD;
        gx::dequant_row(E.tok_emb.type, E.tok_emb.p + tok * rb, e, kEmbd);
        for (int c = 1; c < kHc; ++c)
            std::memcpy(e + (size_t)c * (size_t)kEmbd, e, (size_t)kEmbd * sizeof(float));
        const int64_t n = (int64_t)E.hist.size();
        const int64_t c1 = (n >= 2) ? E.hist[(size_t)(n - 2)] : -1;
        const int64_t c2 = (n >= 3) ? E.hist[(size_t)(n - 3)] : -1;
        ple::Ctx ctx(tok);
        ctx.c[1] = (c1 < 0 || c1 == ple::kPleEos) ? ple::kPleEos : c1;
        ctx.c[2] = (ctx.c[1] == ple::kPleEos || c2 < 0 || c2 == ple::kPleEos) ? ple::kPleEos : c2;
        ple::rows_for(ctx, E.heads, all_rows + t * ple::kHeads);
    }
    ple_read_rows(E, all_rows, T * ple::kHeads, C.h.ple_pin);
}

static bool burst_forward_exact(Engine& E, gx::tp2::burst_ex::BurstCtx& C,
                                const int64_t* toks, int T, int pos0, bool lazy = true) {
    if (!C.ready || T < 2 || T > C.maxt) {
        std::printf("!! burst_forward_exact: invalid T=%d (ready=%d maxt=%d)\n",
                    T, (int)C.ready, C.maxt);
        return false;
    }
    (void)kv_pager_sync_decode_mode(E, pos0, T);
    for (int t = 0; t < T; ++t) C.h.pos_pin[t] = pos0 + t;
    burst_fill_host(E, C, toks, T);

    for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
        GXH(hipSetDevice(E.c[r].dev));
        gx::tp2::burst_ex::burst_ensure_aux(E.c[r].P, E.c[r].bs);
        GXH(hipMemcpyAsync(C.c[r].pos, C.h.pos_pin, (size_t)T * sizeof(int),
                           hipMemcpyHostToDevice, E.st[r]));
        GXH(hipMemcpyAsync(C.c[r].R, C.h.emb_pin, (size_t)T * (size_t)kD * sizeof(float),
                           hipMemcpyHostToDevice, E.st[r]));
        GXH(hipMemcpyAsync(C.c[r].ple_emb, C.h.ple_pin, (size_t)T * (size_t)kEmbd * sizeof(float),
                           hipMemcpyHostToDevice, E.st[r]));
        if (E.c[r].P.kv_pager.ring != nullptr && E.c[r].P.kv_pager_unspilled) {
            gxt3::k_kv_pager_bind_identity<<<1, 32, 0, E.st[r]>>>(
                E.c[r].P.kv_pager, C.c[r].pos, T);
        }
    }

    gx::tp2::burst_ex::BurstSlice sls[gx::tp2::burst_ex::kBurstMaxT];
    const int n_sl = gx::tp2::burst_ex::make_burst_slices(T, sls);
    const int NL = g_nlayers;

    for (int L = 0; L < NL; ++L) {
        Args P_L[2];
        gx::tp2::burst_ex::BurstPhase0Meta m0[2];
        for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
            GXH(hipSetDevice(E.c[r].dev));
            P_L[r] = E.c[r].P;
            gx::tp2::burst_ex::burst_bind_layer_args(
                P_L[r], E.c[r].bs, E.c[r].lay_dev, E.c[r].conv_base, E.c[r].ssm_base,
                E.c[r].P.kc, E.c[r].P.vc, L);
            m0[r] = gx::tp2::burst_ex::burst_layer_phase0_pre_ar(
                P_L[r], T, sls, n_sl, E.c[r].lay_h[(size_t)L], L, E.st[r],
                C.c[r], E.c[r].bs, lazy);
        }
        for (int si = 0; si < n_sl; ++si) {
            for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
                GXH(hipSetDevice(E.c[r].dev));
                gx::tp2::burst_ex::burst_layer_phase0_ar_slice(
                    P_L[r], sls[si], m0[r], E.c[r].lay_h[(size_t)L], E.st[r],
                    C.c[r], E.c[r].bs);
            }
        }
        gx::tp2::burst_ex::BurstPhase1Meta m1[2];
        for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
            GXH(hipSetDevice(E.c[r].dev));
            m1[r] = gx::tp2::burst_ex::burst_layer_phase1_pre_ar(
                P_L[r], T, sls, n_sl, E.c[r].lay_h[(size_t)L], L, E.st[r],
                C.c[r], E.c[r].bs);
        }
        for (int si = 0; si < n_sl; ++si) {
            for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
                GXH(hipSetDevice(E.c[r].dev));
                gx::tp2::burst_ex::burst_layer_phase1_ar_slice(
                    P_L[r], si, sls[si], m1[r], E.c[r].lay_h[(size_t)L], L, E.st[r],
                    C.c[r], E.c[r].bs);
            }
        }
    }
    return true;
}

// Launch lm_head for slice [s0, s0 + cT) (1 <= cT <= kMaxT) directly into existing E.c[r].bs.logits_loc!
static void burst_head_slice(Engine& E, const gx::tp2::burst_ex::BurstCtx& C, int s0, int cT) {
    for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
        GXH(hipSetDevice(E.c[r].dev));
        Args Pt[kMaxT];
        for (int lt = 0; lt < cT; ++lt) {
            Pt[lt] = batch_args(E.c[r].P, E.c[r].bs, lt);
            Pt[lt].R = C.c[r].R + (int64_t)(s0 + lt) * kD;
        }
        tp2_head_b(Pt, cT, E.st[r]);
    }
}

static bool burst_rollback_exact(Engine& E, const gx::tp2::burst_ex::BurstCtx& C, int a) {
    if (!C.ready || a < 1 || a > C.maxt) return false;
    if (!snap_ensure(E)) return false;
    for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
        GXH(hipSetDevice(E.c[r].dev));
        if (!gx::tp2::burst_ex::burst_rollback_card(
                g_snap[r], E.c[r].P, a, E.c[r].lay_dev, E.c[r].conv_base,
                E.c[r].ssm_base, C.c[r], E.c[r].bs, E.st[r])) {
            return false;
        }
    }
    int* ep = g_err_pin();
    ep[0] = ep[1] = 0;
    for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
        GXH(hipSetDevice(E.c[r].dev));
        GXH(hipStreamSynchronize(E.st[r]));
        GXH(hipMemcpy(ep + r, E.c[r].P.errflag, 4, hipMemcpyDeviceToHost));
    }
    if (ep[0] || (gx::ActiveSpec::kTP > 1 && ep[1])) {
        std::printf("!! burst_rollback_exact error flag: %d %d\n", ep[0], ep[1]);
        return false;
    }
    return true;
}

// Â§44.21 Phase 4A-4: the MTP draft layer is included here (not at the top) because its host half
// drives the main model: it calls Engine/ar2/run_token/read_R/pick_tok/reset_state directly.

// Â§44.23 Phase 4B-2: chunked prefill.  The prompt goes through the bit-exact batched T=1..8 path
// (run_batch) instead of one token at a time, so one weight pass serves up to kMaxT tokens and the
// two TP2 peer reductions per phase are amortised over the chunk.  run_batch is the path Â§44.18
// verified bit-identical to T=1 (cos 1.00000000, 0 diffs / 500 tok), so the gate below expects an
// exact chain.  The chunk width is capped at kMaxT: that is the verified batch width, and growing it
// is the (deferred) T_chunk = 512..2048 GEMM path, not a flag change.
// Â§44.26 Phase 4B-5: the 48-layer WMMA GEMM chunk pipeline lives in src/prefill/tp2_prefill.hip,
// which is included further down, so its entry point is declared here.
namespace prefill {
static int pf_chunk_run(Engine& E, const int64_t* ids, int n, int chunk, double* ms);
namespace pfch {
using PfChunkHook = void (*)(Engine&, const int64_t*, int, int, int64_t);
static inline void pf_set_chunk_hook(PfChunkHook h);
static inline const float* pf_chunk_residual_card(Engine& E, int r);
static void pf_prealloc(Engine& E, int chunk);
static bool pf_is_preallocated(int chunk);
}
}

static bool prefill_chunked_timed(Engine& E, const std::vector<int64_t>& ids, int chunk, double* ms,
                                  bool borrow_after = false) {
    const auto t0 = std::chrono::steady_clock::now();
    // Â§44.26 Phase 4B-5: --prefill-chunk >= 32 runs the real T_chunk = 512..2048 WMMA GEMM
    // pipeline (one f16 GEMM per projection, expert buckets streamed from the checkpoint).  The
    // prompt's FINAL token still goes through the T=1 path so the caller's base Args (R, logits_loc,
    // am_val/am_idx) end up holding that token's result, exactly as the per-token arm leaves them.
    if (chunk >= 32) {
        const int Pc = (int)ids.size();
        const int nch = Pc > 1 ? Pc - 1 : 0;
        if (nch > 0 && prefill::pf_chunk_run(E, ids.data(), nch, chunk, nullptr) != 0) return false;
        if (nch > 0 && borrow_after) pool_after_prefill(E);
        if (Pc >= 1 && !run_token(E, ids[(size_t)Pc - 1], Pc - 1, false, nullptr)) return false;
        if (ms)
            *ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0)
                      .count();
        return true;
    }
    int W = chunk < 2 ? 1 : chunk;
    if (W > (int)gx::tp2::kMaxT) W = (int)gx::tp2::kMaxT;
    const int P = (int)ids.size();
    int pos = 0;
    while (pos < P) {
        int T = P - pos;
        if (T > W) T = W;
        if (pos + T == P && T >= 2) {
            // Leave the prompt's FINAL token to the T=1 path: run_batch() writes its per-row results
            // into the batch space, so the caller's base Args (R, logits_loc, am_val/am_idx) would
            // otherwise still hold whatever the previous step left there.  Exactly one token per
            // prefill runs unbatched, and the state the caller reads is the same either way.
            const int B = T - 1;
            if (B >= 2) {
                if (!run_batch(E, ids.data() + pos, B, pos, nullptr, nullptr)) return false;
            } else if (!run_token(E, ids[(size_t)pos], pos, false, nullptr)) {
                return false;
            }
            pos += B;
            continue;
        }
        if (T == 1) {
            if (!run_token(E, ids[(size_t)pos], pos, false, nullptr)) return false;
        } else if (!run_batch(E, ids.data() + pos, T, pos, nullptr, nullptr)) {
            return false;
        }
        pos += T;
        pool_adapt(E, pos);
    }
    // 45.7e audit fix: everything above only *enqueues* on E.st[0]/E.st[1]; without this sync the
    // caller's prefill ms measured the launch cost, not the work (and GX_PF_PROF mis-attributed it).
    for (int r = 0; r < gx::ActiveSpec::kTP; ++r)
        if (E.st[r]) GXH(hipStreamSynchronize(E.st[r]));
    if (ms)
        *ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0)
                  .count();
    return true;
}

// Prefill with whatever width the CLI asked for (0/1 keeps the historical per-token loop).
// Â§44.24 Step 1: refuse (instead of faulting) when a prompt cannot fit the int8 KV capacity.
// The bench drivers auto-clamp kv_max; an eval-file prompt is only known here, so guard it loudly.
static bool kv_fits_or_die(Engine& E, size_t ntok, const char* what) {
    if (!E.c[0].P.kv_i8) {
        if ((int)ntok + 4096 > gx::tp2::kMaxPos) {
            std::printf("!! %s: %zu tokens exceeds the fp16 KV depth (%d); use --kv int8 --max-context %zu\n",
                        what, ntok, gx::tp2::kMaxPos, ntok + 4096);
            return false;
        }
        return true;
    }
    if ((int)ntok + 4096 > E.c[0].P.kv_max) {
        std::printf("!! %s: %zu tokens needs --max-context >= %zu (have %d, kv-resident %d)\n",
                    what, ntok, ntok + 4096, E.c[0].P.kv_max, E.c[0].P.kv_res);
        return false;
    }
    return true;
}

static bool prefill_prompt(Engine& E, const std::vector<int64_t>& ids, int* pos_out) {
    if (g_prefill_chunk > 1) {
        if (!kv_fits_or_die(E, ids.size(), "chunked prefill")) return false;
        if (!prefill_chunked_timed(E, ids, g_prefill_chunk, nullptr, g_prefill_chunk >= 32)) return false;
        if (pos_out) *pos_out = (int)ids.size();
        return true;
    }
    pool_borrow_idle(E);
    int pos = 0;
    for (size_t i = 0; i < ids.size(); ++i, ++pos)
        if (!run_token(E, ids[i], pos, false, nullptr)) return false;
    if (pos_out) *pos_out = pos;
    return true;
}

// Â§44.23 Step-1 gate: per-token prefill vs chunked prefill on the same ids.
static void prefill_greedy(Engine& E, int n, int pos, std::vector<int>* out) {
    for (int k = 0; k < n; ++k) {
        const int nx = pick_tok(E);
        out->push_back(nx);
        if (!run_token(E, nx, pos + k, false, nullptr)) return;
    }
}

static int prefill_parity(Engine& E, const std::vector<int64_t>& ids, int chunk) {
    const int P = (int)ids.size();
    std::vector<float> lg[2];
    std::vector<std::vector<float>> rr(2, std::vector<float>((size_t)gx::tp2::kD));
    std::vector<int> gen[2];
    double ms[2] = {0.0, 0.0};
    for (int arm = 0; arm < 2; ++arm) {
        const int save = g_prefill_chunk;
        g_prefill_chunk = arm ? chunk : 0;
        reset_state(E);
        if (!prefill_chunked_timed(E, ids, g_prefill_chunk, &ms[arm])) return 3;
        g_prefill_chunk = save;
        read_R(E, rr[(size_t)arm].data());
        read_logits(E, lg[(size_t)arm]);
        prefill_greedy(E, 32, P, &gen[(size_t)arm]);
    }
    const Cmp cr = compare(rr[0].data(), rr[1].data(), (int64_t)gx::tp2::kD);
    const Cmp cl = compare(lg[0].data(), lg[1].data(), (int64_t)lg[0].size());
    const int i0 = argmax(lg[0].data(), (int64_t)lg[0].size());
    const int i1 = argmax(lg[1].data(), (int64_t)lg[1].size());
    int diffs = 0;
    const int n = (int)std::min(gen[0].size(), gen[1].size());
    for (int i = 0; i < n; ++i)
        if (gen[0][(size_t)i] != gen[1][(size_t)i]) ++diffs;
    std::printf("\n== 44.23 chunked-prefill parity: P %d, chunk %d | per-token %.1f ms, chunked %.1f ms (%.2fx) ==\n",
                P, chunk, ms[0], ms[1], ms[1] > 0 ? ms[0] / ms[1] : 0.0);
    {
        double n0 = 0.0, n1 = 0.0, m0 = 0.0, m1 = 0.0;
        for (size_t i = 0; i < rr[0].size(); ++i) {
            n0 += (double)rr[0][i] * rr[0][i];
            n1 += (double)rr[1][i] * rr[1][i];
            m0 = std::max(m0, (double)std::fabs(rr[0][i]));
            m1 = std::max(m1, (double)std::fabs(rr[1][i]));
        }
        std::printf("  arm R: ref |r| %.6f max %.6f | chunk |r| %.6f max %.6f\n",
                    std::sqrt(n0), m0, std::sqrt(n1), m1);
    }
    std::printf("  residual cos %.8f maxabs %.6g\n", cr.cos, cr.maxabs);
    std::printf("  logits   cos %.8f maxabs %.6g | argmax %d vs %d %s\n", cl.cos, cl.maxabs, i0, i1,
                i0 == i1 ? "MATCH" : "DIFF");
    std::printf("  next 32 greedy ids: %d/%d diffs%s\n", diffs, n,
                diffs == 0 ? " (bit-exact chain)" : "");
    const bool ok = (cr.cos >= 0.999) && (cl.cos >= 0.998) && (i0 == i1) && (diffs == 0);
    kv_pager_shutdown_all();   // 44.57 + §49.4: pager accounting + clean worker shutdown
    std::printf("  RESULT: %s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 5;
}

#include "mtp/mtp_forward.hip"
#include "prefill/tp2_prefill.hip"   // Â§44.24 Phase 4B-3: rocBLAS bf16 chunked prefill
static mtp::Mtp g_mtp;
#include "mtp/dflash2_forward.hip"
static df2::DFlash2Ctx g_df2;

// ============================================================================
// §54 (v0.2.1): Per-Slot Chunked Prefill & `--batch-selftest` Verification Harness
// ============================================================================
// Prefills `n` prompt tokens `[pos0 .. pos0 + n - 1]` into `slot` (updating `slot_hist`).
// Caller leaves the prompt's VERY LAST token to `run_token_slot_graph` so logits are ready.
static bool slot_prefill_chunk(Engine& E, int slot, const int64_t* ids, int n, int pos0,
                               std::vector<int64_t>& slot_hist, bool allow_wmma) {
    if (n <= 0) return true;
    if (slot < 0 || slot >= E.max_batch) return false;
    HistSwapGuard hguard(E.hist, slot_hist);
    SlotBindGuard bind(E, slot);
    if (allow_wmma && g_prefill_chunk >= 32 && n >= 64 &&
        std::getenv("GX_SERVE_NO_WMMA_PF") == nullptr) {
        const int prc = prefill::pfch::pf_chunk_run_at(
            E, ids, n, std::min(n, g_prefill_chunk), pos0, nullptr);
        if (prc == 0) { E.dev_cur_pos = -1; return true; }
        if (prc == 5 || kv_pager_has_io_error()) return false;
        E.hist.resize((size_t)pos0);
    }
    int done = 0;
    while (done < n) {
        int T = n - done;
        if (T > (int)gx::tp2::kMaxT) T = (int)gx::tp2::kMaxT;
        if (T >= 2) {
            if (!run_batch_fast(E, ids + done, T, pos0 + done, /*use_graph=*/(slot == 0),
                                /*sync_after=*/true))
                return false;
            done += T;
        } else {
            sync_dev_pos(E, pos0 + done);
            if (!run_token(E, ids[done], pos0 + done, false, nullptr)) return false;
            done += 1;
        }
    }
    return true;
}

// §54 (v0.2.1) `--batch-selftest`:
//   1. B=4 staggered continuous-batching DIFF==0 check vs 4 sequential B=1 --spec 0 DICE runs
//      (mixed greedy, pure-temp DICE, and filtered DICE across dynamic B=2->3->4->3->2->1).
//   2. Chunked-prefill interleaving + slot-reuse isolation DIFF==0 check (192-tok prompt fed in
//      64-tok chunks interleaved between active B=2 decode steps, then joining B=3 decode).
//   3. Throughput scaling table at B = 1, 2, 4, 8 (ms/step, tok/s per stream, aggregate tok/s).
static int run_batch_selftest(Engine& E) {
    std::printf("\n=== §54 (v0.2.1) Continuous Batching Selftest (max_batch=%d) ===\n", E.max_batch);
    if (E.max_batch < 4) {
        std::printf("!! --batch-selftest requires --max-batch >= 4 (have %d)\n", E.max_batch);
        return 2;
    }
    const int adapt_saved = g_adapt_every;
    g_adapt_every = 0;  // Static expert residency for strict 0-ULP comparison (GUARDRAILS §3.5)
    struct AdaptRestore {
        int saved;
        ~AdaptRestore() { g_adapt_every = saved; }
    } adapt_restore{adapt_saved};

    const int slot_kv_max = E.c[0].P.kv_i8 ? E.c[0].P.kv_max : tp2::kMaxPos;
    if (slot_kv_max < 384) {
        std::printf("!! --batch-selftest needs slot KV capacity >= 384 (have %d)\n", slot_kv_max);
        return 2;
    }

    static const int64_t kSeedToks[] = {
        760, 2235, 324, 55965, 51624, 42942, 279, 30129, 1396, 11129,
        11, 24217, 1754, 2923, 430, 551, 995, 364, 34227, 1578, 13,
        6511, 314, 9338, 369, 11751, 9906, 323, 358, 264, 315, 311,
        304, 389, 449, 439, 1493, 525, 198, 791, 1467, 1205, 572, 624
    };
    const int nseed = (int)(sizeof(kSeedToks) / sizeof(kSeedToks[0]));
    auto make_prompt = [&](int len, int offset) {
        std::vector<int64_t> p((size_t)len);
        for (int i = 0; i < len; ++i)
            p[(size_t)i] = kSeedToks[(offset + i * 3 + (i / 7)) % nseed] % kNVocab;
        return p;
    };

    auto run_seq_ref = [&](const std::vector<int64_t>& prompt, int ngen,
                           const gx_dice::DiceSampleCfg& cfg, std::vector<int>& out_ids) -> bool {
        out_ids.clear();
        slot_reset(E, 0);
        std::vector<int64_t> hist;
        const int plen = (int)prompt.size();
        if (plen > 1 && !slot_prefill_chunk(E, 0, prompt.data(), plen - 1, 0, hist, false))
            return false;
        if (!run_token_slot_graph(E, 0, prompt.back(), plen - 1, hist)) return false;
        int pos = plen;
        int tok = pick_tok_eval_cfg(E, pos, cfg);
        for (int k = 0; k < ngen; ++k) {
            out_ids.push_back(tok);
            if (k + 1 >= ngen) break;
            if (!run_token_slot_graph(E, 0, tok, pos, hist)) return false;
            ++pos;
            tok = pick_tok_eval_cfg(E, pos, cfg);
        }
        return true;
    };

    int selftest_fail = 0;

    // ---- Test 1: 4 staggered mixed-DICE streams (B=1 -> 2 -> 3 -> 4 -> 3 -> 2 -> 1)
    {
        const int plens[4] = {16, 29, 43, 61};
        const int ngens[4] = {32, 40, 48, 36};
        const int admit_step[4] = {0, 0, 4, 9};
        gx_dice::DiceSampleCfg cfgs[4];
        cfgs[0] = {0.0f, 1.0f, 0.0f, 0, 101ull};    // greedy
        cfgs[1] = {0.7f, 1.0f, 0.0f, 0, 202ull};    // pure-temp DICE
        cfgs[2] = {0.8f, 0.9f, 0.0f, 20, 303ull};   // filtered DICE
        cfgs[3] = {0.6f, 0.95f, 0.05f, 40, 404ull}; // filtered DICE + min_p

        std::vector<int64_t> prompts[4];
        std::vector<int> ref[4], got[4];
        for (int k = 0; k < 4; ++k) {
            prompts[k] = make_prompt(plens[k], k * 7);
            if (!run_seq_ref(prompts[k], ngens[k], cfgs[k], ref[k])) {
                std::printf("!! [batch-selftest] Test 1 sequential ref %d failed\n", k);
                return 3;
            }
        }

        struct SimSlot {
            bool active = false;
            bool admitted = false;
            int slot_id = 0;
            int pos = 0;
            int next_tok = 0;
            std::vector<int64_t> hist;
        } st[4];
        for (int k = 0; k < 4; ++k) st[k].slot_id = k;

        int step = 0;
        while (true) {
            for (int k = 0; k < 4; ++k) {
                if (!st[k].admitted && step >= admit_step[k]) {
                    st[k].admitted = true;
                    slot_reset(E, st[k].slot_id);
                    st[k].hist.clear();
                    const int plen = (int)prompts[k].size();
                    if (plen > 1 && !slot_prefill_chunk(E, st[k].slot_id, prompts[k].data(),
                                                        plen - 1, 0, st[k].hist, false))
                        return 3;
                    if (!run_token_slot_graph(E, st[k].slot_id, prompts[k].back(),
                                              plen - 1, st[k].hist))
                        return 3;
                    st[k].pos = plen;
                    st[k].next_tok = pick_tok_eval_cfg(E, st[k].pos, cfgs[k]);
                    got[k].push_back(st[k].next_tok);
                    st[k].active = ((int)got[k].size() < ngens[k]);
                }
            }
            int act_k[4], act_slots[4], act_pos[4], act_abspos[4];
            int64_t act_toks[4];
            std::vector<int64_t>* act_hists[4];
            gx_dice::DiceSampleCfg act_cfgs[4];
            int B = 0;
            for (int k = 0; k < 4; ++k) {
                if (!st[k].active) continue;
                act_k[B]      = k;
                act_slots[B]  = st[k].slot_id;
                act_toks[B]   = st[k].next_tok;
                act_pos[B]    = st[k].pos;
                act_abspos[B] = st[k].pos + 1;
                act_hists[B]  = &st[k].hist;
                act_cfgs[B]   = cfgs[k];
                ++B;
            }
            if (B == 0) {
                bool all_admitted = true;
                for (int k = 0; k < 4; ++k) if (!st[k].admitted) all_admitted = false;
                if (all_admitted) break;
                ++step;
                continue;
            }
            if (B == 1) {
                const int k = act_k[0];
                if (!run_token_slot_graph(E, st[k].slot_id, st[k].next_tok, st[k].pos, st[k].hist))
                    return 3;
                st[k].pos += 1;
                st[k].next_tok = pick_tok_eval_cfg(E, st[k].pos, cfgs[k]);
                got[k].push_back(st[k].next_tok);
                if ((int)got[k].size() >= ngens[k]) st[k].active = false;
            } else {
                if (!run_batch_multislot(E, act_slots, act_toks, act_pos, act_hists, B, true))
                    return 3;
                int sampled[4] = {0, 0, 0, 0};
                pick_toks_multislot_dice(E, B, act_abspos, act_cfgs, sampled, true);
                for (int i = 0; i < B; ++i) {
                    const int k = act_k[i];
                    st[k].pos += 1;
                    st[k].next_tok = sampled[i];
                    got[k].push_back(sampled[i]);
                    if ((int)got[k].size() >= ngens[k]) st[k].active = false;
                }
            }
            ++step;
        }

        int total_toks = 0, total_diffs = 0;
        for (int k = 0; k < 4; ++k) {
            int d = 0;
            const int n = std::min((int)ref[k].size(), (int)got[k].size());
            for (int j = 0; j < n; ++j) if (ref[k][(size_t)j] != got[k][(size_t)j]) ++d;
            if (ref[k].size() != got[k].size()) d += std::abs((int)ref[k].size() - (int)got[k].size());
            total_toks += (int)ref[k].size();
            total_diffs += d;
            std::printf("  [Test 1] stream %d (slot %d, plen=%d, gen=%d, T=%.1f, seed=%llu): %d/%zu diffs\n",
                        k, k, plens[k], ngens[k], cfgs[k].temp, (unsigned long long)cfgs[k].seed,
                        d, ref[k].size());
        }
        gate(total_diffs == 0, "batch-selftest B=4 staggered DICE DIFF==0",
             std::to_string(total_diffs) + "/" + std::to_string(total_toks) + " diffs");
        if (total_diffs != 0) ++selftest_fail;
    }

    // ---- Test 2: Chunked-prefill interleaving + slot-reuse isolation
    {
        std::vector<int64_t> pA = make_prompt(24, 3);
        std::vector<int64_t> pB = make_prompt(35, 11);
        std::vector<int64_t> pC = make_prompt(192, 19);
        const gx_dice::DiceSampleCfg cfgA{0.0f, 1.0f, 0.0f, 0, 505ull};
        const gx_dice::DiceSampleCfg cfgB{0.7f, 1.0f, 0.0f, 0, 606ull};
        const gx_dice::DiceSampleCfg cfgC{0.7f, 0.9f, 0.0f, 20, 707ull};
        const int ngen = 24;
        std::vector<int> refA, refB, refC, gotA, gotB, gotC;
        if (!run_seq_ref(pA, ngen, cfgA, refA) ||
            !run_seq_ref(pB, ngen, cfgB, refB) ||
            !run_seq_ref(pC, ngen, cfgC, refC))
            return 3;

        // Reuse slots 0, 1, 2 cleanly after Test 1.
        slot_reset(E, 0); slot_reset(E, 1); slot_reset(E, 2);
        std::vector<int64_t> hA, hB, hC;
        if (!slot_prefill_chunk(E, 0, pA.data(), (int)pA.size() - 1, 0, hA, false)) return 3;
        if (!run_token_slot_graph(E, 0, pA.back(), (int)pA.size() - 1, hA)) return 3;
        int posA = (int)pA.size(), tokA = pick_tok_eval_cfg(E, posA, cfgA);
        gotA.push_back(tokA);

        if (!slot_prefill_chunk(E, 1, pB.data(), (int)pB.size() - 1, 0, hB, false)) return 3;
        if (!run_token_slot_graph(E, 1, pB.back(), (int)pB.size() - 1, hB)) return 3;
        int posB = (int)pB.size(), tokB = pick_tok_eval_cfg(E, posB, cfgB);
        gotB.push_back(tokB);

        int pfC_done = 0;
        const int pfC_body = (int)pC.size() - 1;  // 191 tokens -> 64 + 64 + 63 chunks
        bool C_decoding = false;
        int posC = 0, tokC = 0;
        for (int step = 0; (int)gotA.size() < ngen || (int)gotB.size() < ngen || !C_decoding ||
                           (int)gotC.size() < ngen; ++step) {
            // Interleave ONE 64-tok prefill chunk for Slot 2 between active decode steps!
            if (step >= 2 && !C_decoding) {
                if (pfC_done < pfC_body) {
                    const int take = std::min(64, pfC_body - pfC_done);
                    if (!slot_prefill_chunk(E, 2, pC.data() + pfC_done, take, pfC_done, hC, false))
                        return 3;
                    pfC_done += take;
                }
                if (pfC_done == pfC_body) {
                    if (!run_token_slot_graph(E, 2, pC.back(), pfC_body, hC)) return 3;
                    posC = (int)pC.size();
                    tokC = pick_tok_eval_cfg(E, posC, cfgC);
                    gotC.push_back(tokC);
                    C_decoding = true;
                }
            }
            int sids[3], posa[3], absp[3], which[3];
            int64_t tks[3];
            std::vector<int64_t>* hps[3];
            gx_dice::DiceSampleCfg cf[3];
            int B = 0;
            if ((int)gotA.size() < ngen) {
                which[B] = 0; sids[B] = 0; tks[B] = tokA; posa[B] = posA; absp[B] = posA + 1;
                hps[B] = &hA; cf[B] = cfgA; ++B;
            }
            if ((int)gotB.size() < ngen) {
                which[B] = 1; sids[B] = 1; tks[B] = tokB; posa[B] = posB; absp[B] = posB + 1;
                hps[B] = &hB; cf[B] = cfgB; ++B;
            }
            if (C_decoding && (int)gotC.size() < ngen) {
                which[B] = 2; sids[B] = 2; tks[B] = tokC; posa[B] = posC; absp[B] = posC + 1;
                hps[B] = &hC; cf[B] = cfgC; ++B;
            }
            if (B == 1) {
                const int w = which[0];
                if (!run_token_slot_graph(E, sids[0], tks[0], posa[0], *hps[0])) return 3;
                const int nt = pick_tok_eval_cfg(E, absp[0], cf[0]);
                if (w == 0) { ++posA; tokA = nt; gotA.push_back(nt); }
                else if (w == 1) { ++posB; tokB = nt; gotB.push_back(nt); }
                else { ++posC; tokC = nt; gotC.push_back(nt); }
            } else if (B >= 2) {
                if (!run_batch_multislot(E, sids, tks, posa, hps, B, true)) return 3;
                int sampled[3] = {0, 0, 0};
                pick_toks_multislot_dice(E, B, absp, cf, sampled, true);
                for (int i = 0; i < B; ++i) {
                    const int w = which[i];
                    if (w == 0) { ++posA; tokA = sampled[i]; gotA.push_back(sampled[i]); }
                    else if (w == 1) { ++posB; tokB = sampled[i]; gotB.push_back(sampled[i]); }
                    else { ++posC; tokC = sampled[i]; gotC.push_back(sampled[i]); }
                }
            }
        }
        auto diff_vec = [](const std::vector<int>& a, const std::vector<int>& b) {
            int d = std::abs((int)a.size() - (int)b.size());
            const int n = std::min((int)a.size(), (int)b.size());
            for (int i = 0; i < n; ++i) if (a[(size_t)i] != b[(size_t)i]) ++d;
            return d;
        };
        const int dA = diff_vec(refA, gotA), dB = diff_vec(refB, gotB), dC = diff_vec(refC, gotC);
        const int d2 = dA + dB + dC;
        std::printf("  [Test 2] chunked-prefill interleave + slot reuse: A=%d B=%d C=%d diffs\n",
                    dA, dB, dC);
        gate(d2 == 0, "batch-selftest chunked-prefill interleave DIFF==0",
             std::to_string(d2) + "/" + std::to_string(3 * ngen) + " diffs");
        if (d2 != 0) ++selftest_fail;
    }

    // ---- Test 3: Throughput scaling printout at B = 1, 2, 4, 8
    {
        std::printf("\n  -- Throughput Scaling (ctx=64, diverse prompts, 32 steady-state decode steps) --\n");
        std::printf("  %3s | %9s | %12s | %13s | %9s\n",
                    "B", "ms/step", "stream tok/s", "total tok/s", "vs B=1");
        const int bs_list[4] = {1, 2, 4, 8};
        double b1_agg = 0.0;
        for (int bi = 0; bi < 4; ++bi) {
            const int B = bs_list[bi];
            if (B > E.max_batch) continue;
            std::vector<int64_t> hists[gx::tp2::kMaxBatchSlots];
            int sids[gx::tp2::kMaxBatchSlots];
            int posa[gx::tp2::kMaxBatchSlots];
            int64_t tks[gx::tp2::kMaxBatchSlots];
            std::vector<int64_t>* hps[gx::tp2::kMaxBatchSlots];
            for (int s = 0; s < B; ++s) {
                const std::vector<int64_t> p64 = make_prompt(64, 5 + s * 11);
                slot_reset(E, s);
                if (!slot_prefill_chunk(E, s, p64.data(), (int)p64.size() - 1, 0, hists[s], false))
                    return 3;
                if (!run_token_slot_graph(E, s, p64.back(), (int)p64.size() - 1, hists[s]))
                    return 3;
                sids[s] = s;
                posa[s] = (int)p64.size();
                tks[s]  = pick_tok(E);
                hps[s]  = &hists[s];
            }
            const int nwarm = 4;
            const int nsteps = 32;
            double ms_tot = 0.0;
            for (int it = 0; it < nwarm + nsteps; ++it) {
                const auto t0 = std::chrono::steady_clock::now();
                if (B == 1) {
                    if (!run_token_slot_graph(E, 0, tks[0], posa[0], hists[0])) return 3;
                    tks[0] = pick_tok(E);
                    posa[0] += 1;
                } else {
                    if (!run_batch_multislot(E, sids, tks, posa, hps, B, true)) return 3;
                    for (int s = 0; s < B; ++s) {
                        const int i0 = (int)g_bvfold_pin[0][s * 2 + 1];
                        if constexpr (gx::ActiveSpec::kTP > 1) {
                            const float v0 = g_bvfold_pin[0][s * 2 + 0];
                            const float v1 = g_bvfold_pin[1][s * 2 + 0];
                            const int i1 = (int)g_bvfold_pin[1][s * 2 + 1];
                            tks[s] = (v1 > v0) ? ((int)kHeadRowsLoc + i1) : i0;
                        } else {
                            tks[s] = i0;
                        }
                        posa[s] += 1;
                    }
                }
                const double dt = std::chrono::duration<double, std::milli>(
                                      std::chrono::steady_clock::now() - t0).count();
                if (it >= nwarm) ms_tot += dt;
            }
            const double ms_step = ms_tot / (double)nsteps;
            const double per_s = (ms_step > 0.0) ? (1000.0 / ms_step) : 0.0;
            const double agg_s = per_s * (double)B;
            if (B == 1) b1_agg = agg_s;
            const double scale = (b1_agg > 0.0) ? (agg_s / b1_agg) : 1.0;
            std::printf("  %3d | %9.3f | %12.2f | %13.2f | %8.2fx\n",
                        B, ms_step, per_s, agg_s, scale);
        }
    }
    std::printf("\n=== batch-selftest: %s ===\n", selftest_fail == 0 ? "PASS" : "FAIL");
    return selftest_fail == 0 ? 0 : 1;
}


// Â§44.22 Phase 4B-1: env-gated raw logits dump (kNVocab f32) so a --kv fp16 run and a --kv int8
// run at the same depth can be compared with an exact cosine / argmax / top-k gate offline.
static void dump_logits_env(Engine& E, const char* tag) {
    const char* path = std::getenv("GX_LOGITS_DUMP");
    if (!path) return;
    std::vector<float> lg;
    read_logits(E, lg);
    int best = 0;
    for (int i = 1; i < kNVocab; ++i)
        if (lg[(size_t)i] > lg[(size_t)best]) best = i;
    char full[512];
    std::snprintf(full, sizeof full, "%s.%s", path, tag);
    std::FILE* fo = std::fopen(full, "wb");
    if (!fo) { std::printf("logits dump: cannot write %s\n", full); return; }
    std::fwrite(lg.data(), sizeof(float), lg.size(), fo);
    std::fclose(fo);
    std::printf("  logits dump -> %s (argmax %d, p %.4f)\n", full, best, lg[(size_t)best]);
}

// 44.22 debug: env-gated indexer dump (slot 0 = QSA layer 3) so the block scores and the selected
// cell set can be re-derived on the host in exact f32/f64: header (nb, nsel), pooled f16 keys,
// indexer query, block scores, selected cells.
static void dump_idx_env(Engine& E, const char* tag) {
    const char* path = std::getenv("GX_IDX_DUMP");
    if (!path) return;
    for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
        GXH(hipSetDevice(E.c[r].dev));
        Args& P = E.c[r].P;
        if (P.idx_pool == nullptr) continue;
        const int nb = P.idx_blocks;
        int nsel = 0;
        GXH(hipMemcpy(&nsel, P.idx_nsel, 4, hipMemcpyDeviceToHost));
        std::vector<__half> pool((size_t)(nb + 1) * 128);
        std::vector<float> q((size_t)gx::tp2::kQsaSlots * 512), sco((size_t)nb);
        std::vector<int> sel(2056);
        GXH(hipMemcpy(pool.data(), P.idx_pool, pool.size() * 2, hipMemcpyDeviceToHost));
        if (P.idx_qsave) GXH(hipMemcpy(q.data(), P.idx_qsave, q.size() * 4, hipMemcpyDeviceToHost));
        GXH(hipMemcpy(sco.data(), P.idx_score, (size_t)nb * 4, hipMemcpyDeviceToHost));
        GXH(hipMemcpy(sel.data(), P.idx_sel, 2056 * 4, hipMemcpyDeviceToHost));
        char full[512];
        std::snprintf(full, sizeof full, "%s.%s.c%d.bin", path, tag, r);
        std::FILE* fo = std::fopen(full, "wb");
        if (!fo) { std::printf("idx dump: cannot write %s\n", full); continue; }
        std::fwrite(&nb, 4, 1, fo);
        std::fwrite(&nsel, 4, 1, fo);
        std::fwrite(pool.data(), 2, pool.size(), fo);
        std::fwrite(q.data(), 4, q.size(), fo);
        std::fwrite(sco.data(), 4, sco.size(), fo);
        std::fwrite(sel.data(), 4, sel.size(), fo);
        std::fclose(fo);
        std::printf("  idx dump -> %s (blocks %d, nsel %d)\n", full, nb, nsel);
    }
}

// Â§44.22 debug: env-gated KV dump of QSA layer 3 (slot 0), cells 0..1, per card â€” lets the host
// compare the fp16 reference cells against the int8 codes+scales elementwise.
static void dump_kv_env(Engine& E, const char* tag) {
    const char* path = std::getenv("GX_KV_DUMP");
    if (!path) return;
    const int NC = 4;   // cells 0..3, slot 0 = QSA layer 3
    char full[512];
    std::snprintf(full, sizeof full, "%s.%s.bin", path, tag);
    std::FILE* fo = std::fopen(full, "wb");
    if (!fo) { std::printf("kv dump: cannot write %s\n", full); return; }
    for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
        GXH(hipSetDevice(E.c[r].dev));
        Args& P = E.c[r].P;
        if (!P.kv_i8) {
            const size_t ne = (size_t)2 * (size_t)gx::tp2::kLocKvHeads * (size_t)NC * (size_t)kHeadDim;
            __half* pin = nullptr;
            GXH(hipHostMalloc((void**)&pin, ne * sizeof(__half), hipHostMallocPortable));
            for (int kvh = 0; kvh < gx::tp2::kLocKvHeads; ++kvh) {
                const int gh = gx::tp2::kv_fp16_head(P, kvh);
                const size_t dst_h = (size_t)kvh * 2u * (size_t)NC * (size_t)kHeadDim;
                for (int c = 0; c < NC; ++c) {
                    const size_t o = ((size_t)gh * kMaxPos + (size_t)c) * kHeadDim;
                    GXH(hipMemcpy(pin + dst_h + (size_t)c * kHeadDim, P.kc + o, kHeadDim * 2, hipMemcpyDeviceToHost));
                    GXH(hipMemcpy(pin + dst_h + (size_t)(NC + c) * kHeadDim, P.vc + o, kHeadDim * 2, hipMemcpyDeviceToHost));
                }
            }
            std::fwrite(pin, sizeof(__half), ne, fo);
            (void)hipHostFree(pin);
        } else {
            const size_t kcs = (size_t)gx::tp2::kLocKvHeads * gx::tp2::kv_code_stride(P.kv_i8);
            const size_t ksh = (size_t)gx::tp2::kLocKvHeads * gx::tp2::kv_sc_halves(P.kv_i8);
            const size_t qb = (size_t)2 * (size_t)NC * kcs;
            const size_t sb = (size_t)2 * (size_t)NC * ksh * sizeof(__half);
            int8_t* qpin = nullptr;
            __half* scpin = nullptr;
            GXH(hipHostMalloc((void**)&qpin, qb, hipHostMallocPortable));
            GXH(hipHostMalloc((void**)&scpin, sb, hipHostMallocPortable));
            for (int c = 0; c < NC; ++c) {
                GXH(hipMemcpy(qpin + (size_t)c * kcs, P.k8 + (size_t)c * kcs, kcs, hipMemcpyDeviceToHost));
                GXH(hipMemcpy(qpin + (size_t)(NC + c) * kcs, P.v8 + (size_t)c * kcs, kcs, hipMemcpyDeviceToHost));
                GXH(hipMemcpy(scpin + (size_t)c * ksh, P.ks + (size_t)c * ksh, ksh * 2u, hipMemcpyDeviceToHost));
                GXH(hipMemcpy(scpin + (size_t)(NC + c) * ksh, P.vs + (size_t)c * ksh, ksh * 2u, hipMemcpyDeviceToHost));
            }
            std::fwrite(qpin, 1, qb, fo);
            std::fwrite(scpin, sizeof(__half), (size_t)2 * (size_t)NC * ksh, fo);
            (void)hipHostFree(qpin);
            (void)hipHostFree(scpin);
        }
    }
    std::fclose(fo);
    std::printf("  kv dump -> %s\n", full);
}

static int run_eval(Engine& E, const char* in_path, const char* out_path, int ngen) {
    FILE* f = std::fopen(in_path, "r");
    if (!f) { std::printf("eval: cannot open %s\n", in_path); return 2; }
    FILE* g = std::fopen(out_path, "w");
    if (!g) { std::printf("eval: cannot write %s\n", out_path); std::fclose(f); return 2; }
    std::vector<int64_t> ids;
    std::string line_s;
    char rbuf[65536];
    auto read_line = [&]() -> bool {
        line_s.clear();
        while (std::fgets(rbuf, sizeof rbuf, f)) {
            line_s += rbuf;
            if (!line_s.empty() && line_s.back() == '\n') return true;
        }
        return !line_s.empty();
    };
    int ncase = 0, nfail = 0;
    mtp::SpecStats agg_sst{};
    long agg_ntok = 0;
    double agg_greedy_ms = 0.0;
    long agg_greedy_dec = 0;
    while (read_line()) {
        const size_t bpos = line_s.find('|');
        if (bpos == std::string::npos) continue;
        const std::string tag = line_s.substr(0, bpos);
        ids.clear();
        for (const char* p = line_s.c_str() + bpos + 1; *p; ) {
            while (*p == ' ' || *p == ',' || *p == '\t') ++p;
            if (*p == '\n' || *p == '\r' || !*p) break;
            char* e = nullptr;
            const long long v = std::strtoll(p, &e, 10);
            if (e == p) break;
            ids.push_back((int64_t)v);
            p = e;
        }
        if (ids.empty()) continue;
        if (g_spec > 0 && (df2::df2_ready(g_df2) || mtp::mtp_ready(g_mtp))) {
            std::vector<int32_t> gotv;
            mtp::SpecStats sst;
            const bool sok = df2::df2_ready(g_df2)
                                 ? df2::df2_spec_decode(E, g_df2, ids, ngen, g_spec, g_spec_min_p, &gotv, &sst)
                                 : mtp::spec_decode(E, g_mtp, ids, ngen, g_spec, g_spec_min_p, &gotv, &sst);
            std::string gs;
            for (size_t k = 0; k < gotv.size(); ++k) {
                if (k) gs += ',';
                gs += std::to_string(gotv[k]);
            }
            std::fprintf(g, "%s|%s\n", tag.c_str(), gs.c_str());
            std::fflush(g);
            std::printf("eval %-10s %3zu tok -> %s\n", tag.c_str(), ids.size(), gs.c_str());
            mtp::spec_stats_line(sst, (int)gotv.size());
            agg_sst.win += sst.win;
            agg_sst.drafted += sst.drafted;
            agg_sst.accepted += sst.accepted;
            agg_sst.t1_wins += sst.t1_wins;
            agg_sst.sam_wins += sst.sam_wins;
            agg_sst.cruise_wins += sst.cruise_wins;
            agg_sst.prefill_ms += sst.prefill_ms;
            agg_sst.draft_ms += sst.draft_ms;
            agg_sst.verify_ms += sst.verify_ms;
            agg_sst.snap_ms += sst.snap_ms;
            agg_sst.rollback_ms += sst.rollback_ms;
            agg_sst.catch_ms += sst.catch_ms;
            agg_sst.other_ms += sst.other_ms;
            agg_ntok += (long)gotv.size();
            if (sok) ++ncase; else ++nfail;
            continue;
        }
        reset_state(E);
        int pos = 0;
        bool ok = true;
        const auto pf_t0 = std::chrono::steady_clock::now();
        ok = prefill_prompt(E, ids, &pos);
        const double pf_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - pf_t0).count();
        if (ok && !ids.empty())
            std::printf("  prefill: %zu tok in %.1f ms (%.1f tok/s)\n", ids.size(), pf_ms,
                        pf_ms > 0.0 ? (double)ids.size() * 1000.0 / pf_ms : 0.0);
        if (ok && !ids.empty() && std::getenv("GX_PF_PROF")) {
            // \u00a745.7d: stage attribution for the prefill wave.  The engine does not expose per-kernel
            // timers, so this reports the geometry that actually produced pf_ms (chunk width, chunk
            // count) plus the derived per-token and per-chunk costs.  GX_PF_PROF=1 is opt-in.
            // For per-kernel stage timers (AR / GDN / MoE / QSA / dense+HC) run with GX_PF_T=1.
            const int pch = g_prefill_chunk > 1 ? g_prefill_chunk : (int)ids.size();
            const long nch = (long)((ids.size() + (size_t)pch - 1) / (size_t)pch);
            std::printf("  prefill[GX_PF_PROF]: %zu tok, %ld chunk(s) of %d tok, %.2f ms/chunk, "
                        "%.3f ms/tok-prefill, %.1f tok/s\n",
                        ids.size(), nch, pch, nch > 0 ? pf_ms / (double)nch : 0.0,
                        pf_ms / (double)ids.size(), pf_ms > 0.0 ? (double)ids.size() * 1000.0 / pf_ms : 0.0);
        }   // Â§44.23: --prefill-chunk N selects the chunked driver
        const char* evg_e = std::getenv("GX_EVAL_GRAPH");
        const bool ev_graph = !(evg_e && evg_e[0] == '0');   // §50.1: default ON (opt-out =0)
        if (ok && ev_graph) ok = p2p_capture(E);
        dump_logits_env(E, tag.c_str());
        dump_kv_env(E, tag.c_str());
        dump_idx_env(E, tag.c_str());
        std::string got;
        pool_det_reset();
        int dec_fwd = 0;
        const bool step_lat_on = (std::getenv("GX_STEP_LAT") != nullptr &&
                                  std::atoi(std::getenv("GX_STEP_LAT")) != 0);
        std::vector<double> step_lat_ms;
        if (step_lat_on && ngen > 1) step_lat_ms.reserve((size_t)ngen);
        const auto tg0 = std::chrono::steady_clock::now();
        for (int k = 0; k < ngen && ok; ++k) {
            if (!pool_det_adapt_on()) pool_adapt(E, k + 1);   // Â§44.16 legacy adapt (off when det-adapt active)
            const int nx = pick_tok_eval(E, pos);
            if (k) got += ',';
            got += std::to_string(nx);
            if (k + 1 == ngen) break;
            const auto st0 = step_lat_on ? std::chrono::steady_clock::now()
                                         : std::chrono::steady_clock::time_point{};
            const bool rok = ev_graph ? run_token_graph(E, nx, pos, nullptr)
                                      : run_token(E, nx, pos, false, nullptr);
            if (!rok) { ok = false; break; }
            ++pos;
            pool_note_committed(E, 1, nullptr);
            ++dec_fwd;
            const int nb = pool_det_next_boundary(dec_fwd - 1);
            if (nb > 0 && dec_fwd == nb && dec_fwd < ngen - 1) {
                pool_adapt_det(E, dec_fwd);
            }
            if (step_lat_on) {
                step_lat_ms.push_back(std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - st0).count());
            }
        }
        pool_det_drain();
        const double tgms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - tg0).count();
        if (ok && ngen > 1) {
            agg_greedy_ms += tgms;
            agg_greedy_dec += (long)(ngen - 1);
            std::printf("  greedy: %d tok in %.1f ms | %.3f ms/tok%s\n", ngen, tgms,
                        tgms / (double)(ngen - 1),
                        g_mtp_dir ? " (mtp resident)" : (g_df2_path ? " (df2 resident)" : ""));
            if (step_lat_on && !step_lat_ms.empty()) {
                std::sort(step_lat_ms.begin(), step_lat_ms.end());
                auto pct = [&](double p) -> double {
                    const size_t n = step_lat_ms.size();
                    const size_t idx = std::min(n - 1, (size_t)std::floor(p * (double)(n - 1)));
                    return step_lat_ms[idx];
                };
                std::printf("  [step-lat] greedy n=%zu step(ms) p50=%.3f p95=%.3f p99=%.3f max=%.3f\n",
                            step_lat_ms.size(), pct(0.50), pct(0.95), pct(0.99), step_lat_ms.back());
            }
        }
        std::fprintf(g, "%s|%s\n", tag.c_str(), got.c_str());
        std::fflush(g);
        std::printf("eval %-10s %3zu tok -> %s\n", tag.c_str(), ids.size(), got.c_str());
        if (ok) ++ncase; else ++nfail;
    }
    std::fclose(f);
    std::fclose(g);
    if (agg_sst.win > 0) {
        const double w = (double)agg_sst.win;
        const double tot = agg_sst.draft_ms + agg_sst.verify_ms + agg_sst.snap_ms +
                           agg_sst.rollback_ms + agg_sst.catch_ms + agg_sst.other_ms;
        const double dec = (double)(agg_ntok > ncase ? agg_ntok - ncase : 1);
        std::printf("eval spec TOTAL: %ld tok in %ld win (%ld T=1, %ld sam, %ld cr) | drafted %.2f/win tok/win %.2f | "
                    "draft_acc %.1f%% | draft %.3f verify %.3f snap %.3f rb %.3f catch %.3f other %.3f ms/win | "
                    "%.3f ms/tok (%.1f tok/s)\n",
                    agg_ntok, agg_sst.win, agg_sst.t1_wins, agg_sst.sam_wins, agg_sst.cruise_wins,
                    (double)agg_sst.drafted / w, (double)agg_sst.accepted / w,
                    agg_sst.drafted > 0 ? 100.0 * ((double)agg_sst.accepted - w) / (double)agg_sst.drafted : 0.0,
                    agg_sst.draft_ms / w, agg_sst.verify_ms / w, agg_sst.snap_ms / w,
                    agg_sst.rollback_ms / w, agg_sst.catch_ms / w, agg_sst.other_ms / w,
                    tot / dec, tot > 0.0 ? dec * 1000.0 / tot : 0.0);
    } else if (agg_greedy_dec > 0) {
        std::printf("eval greedy TOTAL: %ld dec tok in %.1f ms | %.3f ms/tok (%.1f tok/s)\n",
                    agg_greedy_dec, agg_greedy_ms, agg_greedy_ms / (double)agg_greedy_dec,
                    agg_greedy_ms > 0.0 ? (double)agg_greedy_dec * 1000.0 / agg_greedy_ms : 0.0);
    }
    std::printf("eval: %d ok, %d failed -> %s\n", ncase, nfail, out_path);
    pool_report(E, "eval");
    return nfail ? 4 : 0;
}

static void append_tok(int tok) { std::printf("  tok %d\n", tok); }

// TEMP diagnostics: first values of a tap vs the oracle.
static void dump_tap(const RunOut& o, int L, const MoeIn& m) {
    const float* p = o.tap.data() + (size_t)L * 4 * gx::tp2::kEmbd;
    double nn = 0.0;
    for (int i = 0; i < 4 * gx::tp2::kEmbd; ++i) nn += (double)p[i] * p[i];
    std::printf("  [dbg] L%d mine[0..3]=%.5f %.5f %.5f %.5f | ref[0..3]=%.5f %.5f %.5f %.5f | |mine|=%.4f\n",
                L, p[0], p[1], p[2], p[3], m.x[0], m.x[1], m.x[2], m.x[3], std::sqrt(nn));
}


// ---------------------------------------------------------------- 44.14 AR profiler
static void ar_prof_setup(Engine& E) {
    if (!std::getenv("GX_AR_PROF")) return;
    for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
        GXH(hipSetDevice(E.c[r].dev));
        GXH(hipMalloc(&g_ar_prof[r], sizeof(unsigned long long) * gx::tp2::kArRing * 8));
        GXH(hipMemset(g_ar_prof[r], 0, sizeof(unsigned long long) * gx::tp2::kArRing * 8));
        E.c[r].P.ar_prof = g_ar_prof[r];
    }
    std::printf("  GX_AR_PROF: taps armed (1 tick = 10 ns)\n");
}

static void ar_prof_dump(Engine& E) {
    if (!std::getenv("GX_AR_PROF")) return;
    const int R = gx::tp2::kArRing;
    std::vector<unsigned long long> d[2];
    for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
        d[r].resize((size_t)R * 8);
        GXH(hipSetDevice(E.c[r].dev));
        GXH(hipMemcpy(d[r].data(), g_ar_prof[r], sizeof(unsigned long long) * R * 8,
                      hipMemcpyDeviceToHost));
    }
    auto us = [](unsigned long long a, unsigned long long b) {
        return b >= a ? (double)(b - a) * 0.01 : 0.0;   // 100 MHz -> 10 ns/tick
    };
    std::printf("\n-- GX_AR_PROF: per-exchange taps (us; pub=publish, spin=flag wait, "
                "load=peer read+add, tot=kernel) --\n");
    std::printf("  ar |  pub0  spin0  load0   tot0 |  pub1  spin1  load1   tot1 | skew\n");
    double sp[2] = {0, 0}, ld[2] = {0, 0}, pb[2] = {0, 0}, tt[2] = {0, 0};
    int n = 0, nbig = 0;
    double worst = 0;
    for (int s = 0; s < R; ++s) {
        if (d[0][(size_t)s * 8 + 1] == 0 || d[1][(size_t)s * 8 + 1] == 0) continue;
        const int rd0 = (int)d[0][(size_t)s * 8], rd1 = (int)d[1][(size_t)s * 8];
        if (rd0 != rd1) continue;
        double v[2][4];
        for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
            const unsigned long long* q = &d[r][(size_t)s * 8];
            v[r][0] = us(q[1], q[2]);
            v[r][1] = us(q[3], q[4]);
            v[r][2] = us(q[4], q[5]);
            v[r][3] = us(q[1], q[6]);
        }
        const double skew = v[0][1] - v[1][1];
        if (n < 100)
            std::printf("  %2d | %5.2f  %5.2f  %5.2f  %5.2f | %5.2f  %5.2f  %5.2f  %5.2f | %+6.2f\n",
                        rd0, v[0][0], v[0][1], v[0][2], v[0][3], v[1][0], v[1][1], v[1][2],
                        v[1][3], skew);
        for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
            pb[r] += v[r][0]; sp[r] += v[r][1]; ld[r] += v[r][2]; tt[r] += v[r][3];
        }
        if (std::fabs(skew) > std::fabs(worst)) worst = skew;
        if (std::fabs(skew) > 3.0) ++nbig;
        ++n;
    }
    if (!n) { std::printf("  (no complete records)\n"); return; }
    std::printf("  mean over %d exchanges: pub0 %.2f spin0 %.2f load0 %.2f tot0 %.2f | "
                "pub1 %.2f spin1 %.2f load1 %.2f tot1 %.2f | max|skew| %.2f, >3us %d\n",
                n, pb[0] / n, sp[0] / n, ld[0] / n, tt[0] / n, pb[1] / n, sp[1] / n, ld[1] / n,
                tt[1] / n, std::fabs(worst), nbig);
    std::printf("  AR cost floor (max rank total) %.3f ms/token for 96 exchanges\n",
                96.0 * (tt[0] > tt[1] ? tt[0] : tt[1]) / n / 1000.0);
}


// ---------------------------------------------------------------- Â§44.15 native expert pool
// Design A (measured: 151 us vs 166 us for a staged copy): the resident prefix of every layer's
// experts sits in VRAM and the overflow sits in pinned, device-mapped host memory, so a miss is a
// PCIe read inside the same captured graph -- no staging copy, no graph break, no host round trip.
// `loc[j]` is the only indirection: >= 0 means resident slot, otherwise ~host_slot.
// Â§44.16 between-token adaptive LRU/LFU swapper state, one entry per card.
// ---------------------------------------------------------------- Ã‚Â§45.1 Ostinato / Max-Cut EP2
#include "loader/ostinato_ep2.hpp"
static gx::ost::CalStats g_ost_cal;    // calibration statistics (empty until loaded/recorded)
static uint64_t g_model_gguf_fp = 0ull;
static uint64_t g_model_shard0_bytes = 0ull;

static uint64_t compute_model_gguf_fingerprint(const Engine& E, int nlayers, uint64_t* shard0_bytes_out) {
    uint64_t h = gx::ost::cal_fnv1a_init();
    h = gx::ost::cal_fnv1a_bytes(h, "GXCALFP1", 8);
    // TP-independent model geometry so a .cal generated on TP=2 matches TP=1 for the exact same GGUF.
    h = gx::ost::cal_fnv1a_u64(h, (uint64_t)gx::ActiveSpec::kLayers);
    h = gx::ost::cal_fnv1a_u64(h, (uint64_t)gx::ActiveSpec::kEmbd);
    h = gx::ost::cal_fnv1a_u64(h, (uint64_t)gx::ActiveSpec::kFfn);
    h = gx::ost::cal_fnv1a_u64(h, (uint64_t)gx::ActiveSpec::kNExperts);
    h = gx::ost::cal_fnv1a_u64(h, (uint64_t)gx::ActiveSpec::kTopK);
    h = gx::ost::cal_fnv1a_u64(h, (uint64_t)gx::ActiveSpec::kVocab);
    h = gx::ost::cal_fnv1a_u64(h, (uint64_t)nlayers);
    h = gx::ost::cal_fnv1a_u64(h, (uint64_t)E.tok_emb.type);
    h = gx::ost::cal_fnv1a_u64(h, (uint64_t)E.c[0].P.head_type);
    h = gx::ost::cal_fnv1a_u64(h, (uint64_t)E.ple_type);

    const gx::Shard* sh0 = E.shards.owner("token_embd.weight");
    if (!sh0 && E.shards.n > 0) sh0 = E.shards.s[0];
    const uint64_t s0b = sh0 ? sh0->file_bytes() : 0ull;
    if (shard0_bytes_out) *shard0_bytes_out = s0b;
    h = gx::ost::cal_fnv1a_u64(h, s0b);
    if (sh0 && sh0->base() && s0b > 0ull) {
        const size_t nhead = (s0b < 65536ull) ? (size_t)s0b : 65536u;
        h = gx::ost::cal_fnv1a_bytes(h, sh0->base(), nhead);
    }

    for (int L = 0; L < nlayers && L < (int)E.c[0].lay.size(); ++L) {
        const LayerBlob& bl = E.c[0].lay[(size_t)L];
        h = gx::ost::cal_fnv1a_u64(h, (uint64_t)bl.ex_gt);
        h = gx::ost::cal_fnv1a_u64(h, (uint64_t)bl.ex_ut);
        h = gx::ost::cal_fnv1a_u64(h, (uint64_t)bl.ex_dt);
        h = gx::ost::cal_fnv1a_u64(h, (uint64_t)bl.ex_gb);
        h = gx::ost::cal_fnv1a_u64(h, (uint64_t)bl.ex_ub);
        h = gx::ost::cal_fnv1a_u64(h, (uint64_t)bl.ex_db);
        char nm[64];
        std::snprintf(nm, sizeof nm, "blk.%d.ffn_gate_exps.weight", L);
        const gx::Shard* sl = E.shards.owner(nm);
        h = gx::ost::cal_fnv1a_u64(h, sl ? sl->file_bytes() : 0ull);
    }
    return h;
}

static void report_cal_gguf_fp(const char* tag, const std::string& path, const gx::ost::CalStats& cal) {
    const gx::ost::CalFpStatus st =
        gx::ost::check_cal_gguf_fp(cal, g_model_gguf_fp, g_model_shard0_bytes);
    if (st == gx::ost::CalFpStatus::kMatch) {
        std::printf("  [cal-fp] %s GGUF match OK (fp=0x%016llx, shard0=%llu B)\n",
                    tag, (unsigned long long)g_model_gguf_fp, (unsigned long long)g_model_shard0_bytes);
    } else if (st == gx::ost::CalFpStatus::kMismatch) {
        std::printf("!! WARNING [cal-fp]: %s '%s' GGUF fingerprint MISMATCH "
                    "(cal=0x%016llx shard0=%llu B vs model=0x%016llx shard0=%llu B) -- "
                    "stale/upgraded GGUF or wrong quant! Re-run --cal-text / --cal-experts to refresh.\n",
                    tag, path.c_str(), (unsigned long long)cal.gguf_fp, (unsigned long long)cal.shard0_bytes,
                    (unsigned long long)g_model_gguf_fp, (unsigned long long)g_model_shard0_bytes);
        std::fprintf(stderr, "!! WARNING [cal-fp]: %s '%s' GGUF fingerprint MISMATCH "
                             "(cal=0x%016llx shard0=%llu B vs model=0x%016llx shard0=%llu B) -- "
                             "stale/upgraded GGUF or wrong quant! Re-run --cal-text / --cal-experts to refresh.\n",
                     tag, path.c_str(), (unsigned long long)cal.gguf_fp, (unsigned long long)cal.shard0_bytes,
                     (unsigned long long)g_model_gguf_fp, (unsigned long long)g_model_shard0_bytes);
    } else {
        std::printf("  [cal-fp] note: %s '%s' has no GGUF fingerprint footer (legacy v1 .cal); "
                    "re-run --cal-text / --cal-experts if this GGUF was upgraded.\n",
                    tag, path.c_str());
    }
}
static gx::ost::Ep2Plan g_ep2;         // balanced Max-Cut permutation (identity by default)
static bool g_ost_on = false;          // --ostinato: variable per-layer VRAM residency
static std::string g_ost_path;         // --ostinato <cal>
static std::string g_cal_load_path;    // --cal-load <cal> (planning only, uniform residency)
static std::vector<std::string> g_cal_merge_paths; // Stage 3C: --cal-merge <cal/strp>
static double g_cal_merge_weight = 1.0;            // Stage 3C: --cal-merge-weight <f>
static std::string g_cal_save_session;             // Stage 3C: --cal-save-session <out.cal>
static std::string g_cal_text;         // --cal-text <text>
static std::string g_cal_out;          // --cal-experts <out>
static std::string g_bal_text;         // --ep-balance-eval <text>
static int g_cal_tokens = 4096;        // --cal-tokens
static bool g_ep_maxcut = false;       // --ep-maxcut
// §45.2 + Stage 3A: cold/overflow routed experts move out of GPU-pinned mapped host RAM into
// zero-copy read-only GGUF mmap (default ON; --no-cpu-moe-mmap / GX_CPU_MOE_MMAP=0 restores
// anonymous posix_memalign + MADV_HUGEPAGE), evaluated by CPU AVX-512/AVX2/scalar workers.
static bool g_cpu_moe_cold = false;    // --cpu-moe-cold
static int g_cpu_moe_mmap = -1;        // -1=auto(ON), 1=--cpu-moe-mmap, 0=--no-cpu-moe-mmap
static int g_cpu_moe_threads = 0;      // --cpu-moe-threads N (0 = auto hardware_concurrency()-2)
static bool g_cpu_moe_selftest = false;  // --cpu-moe-selftest
static bool g_cuda_moe = false;          // §53/§58: Tier-2 static GPU expert pool (--cuda-moe or --hip-moe)
static bool g_cuda_moe_cli = false;      // explicit --cuda-moe flag
static bool g_hip_moe = false;           // §58: --hip-moe (non-P2P secondary AMD GPU static expert pool)
static int  g_cuda_moe_device = 0;       // §53: --cuda-moe-device <id> (or resolved --hip-moe-device)
static int  g_hip_moe_device = -1;       // §58: --hip-moe-device <id> (-1 = auto first unused HIP dev)
static float g_cuda_moe_gib = 0.0f;      // §53: --cuda-moe-gib / --hip-moe-gib <float> (0 = auto free - 0.8 GiB)
static bool g_cuda_moe_selftest = false; // §53: --cuda-moe-selftest
static bool g_hip_moe_selftest = false;  // §58: --hip-moe-selftest
static std::string g_nvme_moe_dir;       // Stage 6.5: --nvme-moe <dir> (Tier-4 HipFile P2P store dir)
static float g_nvme_moe_ddr5_gib = -1.0f;// Stage 6.5: --nvme-moe-ddr5-gib <F> (<0 auto MemAvail-8GiB, 0=all T4)
static bool g_nvme_moe_rebuild = false;  // Stage 6.5: --nvme-moe-rebuild (force repack .gxnvme)
static inline bool cpu_moe_mmap_enabled() {
    if (std::getenv("GX_POOL_OLD_MMAP") != nullptr) return false;
    if (g_cpu_moe_mmap >= 0) return g_cpu_moe_mmap != 0;
    if (const char* e = std::getenv("GX_CPU_MOE_MMAP"); e && *e) return e[0] != '0';
    return true;
}
static inline double det_adapt_decay_w(bool async_mode, bool high_res) {
    static const double env_d = []() {
        const char* e = std::getenv("GX_DET_ADAPT_DECAY");
        if (!e || !*e) return -1.0;
        const double v = std::atof(e);
        return (v >= 0.10 && v <= 0.99) ? v : -1.0;
    }();
    if (env_d > 0.0) return env_d;
    return async_mode ? (high_res ? 0.55 : 0.62) : 0.55;
}
// Opt-in Tier-2-aware d0-borrow (GX_CUDA_MOE_OVF_AWARE=1): prioritizes DDR5-only cold experts
// for XTX overflow so prompt-shifted pf_hits never duplicate 4070 Ti residents. Default 0 keeps
// Tier-1 XTX overflow bit-identical (DIFF=0) between --cuda-moe ON and OFF.
static inline bool cuda_moe_ovf_aware() {
    static const bool v = []() {
        const char* e = std::getenv("GX_CUDA_MOE_OVF_AWARE");
        return (e && e[0] == '1');
    }();
    return v;
}
// The 7800X3D worker pool is HOST-ONLY code (cpu_moe_avx512.hpp hides it from the device pass),
// so the object exists only in the host pass; every use is guarded the same way.
#if !defined(__HIP_DEVICE_COMPILE__)
static gx::cpumoe::CpuMoePool g_cpu_moe_pool;
static gx::cumoe::CuMoeBridge g_cu_moe_bridge;
#if defined(__linux__)
static gx::nvmemoe::NvmeMoeBridge g_nvme_moe_bridge;
#endif
static inline void cpu_moe_teardown_all(const char* tag) {
    if (!g_cpu_moe_cold) return;
    g_cpu_moe_pool.print_stats(tag);
    g_cpu_moe_pool.shutdown();
    if (g_cuda_moe) {
        g_cu_moe_bridge.print_stats(tag, g_cpu_moe_pool.cpu_fallbacks.load());
        g_cu_moe_bridge.shutdown();
    }
#if defined(__linux__)
    if (g_nvme_moe_bridge.enabled()) {
        g_nvme_moe_bridge.print_stats(tag);
        g_nvme_moe_bridge.shutdown();
    }
#endif
}
#endif
static inline void pool_sync_cpu_host_maps(int r, const int* loc_table, int nlayers);
static inline void cuda_moe_sync_loc_table(int r, const int* loc_table, int nlayers) {
    pool_sync_cpu_host_maps(r, loc_table, nlayers);
}

struct PoolInfo {
    void* vram = nullptr;             // resident experts (nres * stride_sum)
    void* host = nullptr;             // mapped-host overflow (nhost * stride_sum)
    // §45.2 plain-CPU-RAM cold pool: 0 B GPU-pinned, touched only by the 7800X3D workers.
    void* host_cpu = nullptr;         // posix_memalign(MADV_HUGEPAGE) cold expert bytes
    void* swap_pin = nullptr;         // pinned bounce for pool_adapt VRAM<->plain-RAM exchanges
    gx::cpumoe::CpuMoeRing* ring = nullptr;   // pinned coherent doorbell (GPU writes, CPU reads)
    unsigned int* epoch_ctr = nullptr;        // device: monotonic doorbell epoch (never reset)
    unsigned int* pending_ep = nullptr;       // device: epoch the wait kernel must await
    int* loc = nullptr;               // device: 48 x 256, >= 0 resident slot else ~host_slot
    unsigned int* hits = nullptr;     // device: 48 x 256 touch counters
    int* miss = nullptr;              // device: 1, slot misses (host-resident expert touched)
    void* stage = nullptr;            // device: one-expert staging buffer (stride_max bytes)
    int64_t stride[64] = {0};
    int64_t off[64] = {0};
    int64_t stride_max = 0;
    int nlayers = 0, nres = 0, nhost = 0;
    // Ã‚Â§45.1 per-layer residency (uniform mode keeps nres_l[L] == nres, same geometry as before)
    int nres_l[64] = {0};
    int nhost_l[64] = {0};
    int64_t vram_off[64] = {0};
    int64_t host_off[64] = {0};
    int nres_total = 0, nhost_total = 0;
    uint16_t* ex_map_dev = nullptr;   // device: [nlayers][512] Max-Cut permutation
    unsigned int* hits_pin = nullptr; // Ã‚Â§45.1 pinned telemetry scratch (no pageable D2H)
    int* loc_pin = nullptr;
    int* miss_pin = nullptr;
    std::vector<double> score;        // host: decaying popularity (epoch LFU)
    std::vector<unsigned int> last;   // host: previous counter snapshot
    long long swaps = 0;              // cumulative exchanges on this card
    double swap_ms = 0.0;             // cumulative swap wall time
    int steps = 0;                    // adapt steps taken
    // §47.1 Wave D0: two-zone reclaimable overflow slab borrowed from PfRun VRAM during decode
    void* ovf_vram = nullptr;         // device: overflow slab (~1.1-1.2 GiB/card)
    size_t ovf_bytes = 0;
    int ovf_n_l[64] = {0};            // overflow slots per layer
    int64_t ovf_off[64] = {0};        // byte offset of layer L's overflow slice inside ovf_vram
    int ovf_n_total = 0;              // total active overflow slots on this card
    std::vector<int> ovf_host_slot;   // [nlayers * kLocExp] original host_slot (>=0) while in ovf, else -1
    void* swap_pin2 = nullptr;        // second pinned bounce slot for pipelined overflow H2D
    // §50.5 Lever 1: extra pinned bounce slots (4-slot pipelined base swap) + committed-token adapt state
    void* swap_pin3 = nullptr;
    void* swap_pin4 = nullptr;
    std::vector<uint32_t> comm_hits;
    std::vector<uint32_t> comm_epoch_hits;
    std::vector<double>   det_score;
    long long det_swaps = 0;
    long long det_ovf_swaps = 0;
    long long det_base_swaps = 0;
    int       det_steps = 0;
    double    det_ms = 0.0;
    bool      det_score_seeded = false;
    // §50.5 Wave 2b: zero-stall async overlapped deterministic swapper (reuses idle R.dma_st[r], 0 new streams!)
    int dev = -1;
    int rank = 0;
    // Stage 3A: zero-copy read-only GGUF mmap cold experts (0 B anon host_cpu, 0 B host_pad_l)
    bool host_mmap = false;
    int64_t host_mmap_bytes = 0;
    prefill::pfch::PfMmapLayer mmap_lay[64];
    int64_t ex_gb[64] = {0}, ex_ub[64] = {0}, ex_db[64] = {0};
    uint16_t mmap_slot_ge[64][gx::ActiveSpec::kLocExp] = {};
    int host_pad_l[64] = {0};
    int last_pf_ntok = 0;
    std::vector<int> free_vram[64];
    std::vector<int> free_host[64];
    std::vector<double> cal_prior_w;    // cached per-expert Bayesian protection score
    struct DetAsyncOp {
        int L, cold, hot;               // cold == -1 means pure promotion into spare free_vram (0 eviction!)
        int cold_vram;
        int dst_vram;
        int hot_hs;
        int dst_hs;
        bool need_d2h;
    };
    std::vector<DetAsyncOp> det_pending;
    std::thread det_thread;
    bool det_in_flight = false;
    hipEvent_t swap_ev[4] = {nullptr, nullptr, nullptr, nullptr};
    void* lay_ovf_snap[64] = {nullptr};
    ~PoolInfo() {
        if (det_thread.joinable()) det_thread.join();
    }
};
static PoolInfo g_pool[2];

static inline int pool_ge_of_local(int r, int L, int li) {
    if constexpr (gx::ActiveSpec::kTP > 1) {
        return g_ep2.use_maxcut ? g_ep2.inv_map[r][(size_t)L * kLocExp + (size_t)li]
                                : (2 * li + r);
    }
    return li;
}

static inline void pool_read_mmap_expert(const PoolInfo& P, int L, int ge, void* dst) {
    uint8_t* out = (uint8_t*)dst;
    const int64_t gb = P.ex_gb[L], ub = P.ex_ub[L], db = P.ex_db[L];
    const prefill::pfch::PfMmapLayer& ML = P.mmap_lay[L];
    if (!prefill::pfch::pf_mmap_use_memcpy() && ML.g_fd >= 0 && ML.u_fd >= 0 && ML.d_fd >= 0) {
        prefill::pfch::pf_pread_all(ML.g_fd, out, (size_t)gb, ML.g_off + (int64_t)ge * gb);
        prefill::pfch::pf_pread_all(ML.u_fd, out + gb, (size_t)ub, ML.u_off + (int64_t)ge * ub);
        prefill::pfch::pf_pread_all(ML.d_fd, out + gb + ub, (size_t)db, ML.d_off + (int64_t)ge * db);
    } else {
        std::memcpy(out, ML.g_ptr + (size_t)ge * (size_t)gb, (size_t)gb);
        std::memcpy(out + gb, ML.u_ptr + (size_t)ge * (size_t)ub, (size_t)ub);
        std::memcpy(out + gb + ub, ML.d_ptr + (size_t)ge * (size_t)db, (size_t)db);
    }
}

static inline void pool_sync_cpu_host_maps(int r, const int* loc_table, int nlayers) {
#if !defined(__HIP_DEVICE_COMPILE__)
    if (r < 0 || r >= gx::ActiveSpec::kTP || !loc_table) return;
    PoolInfo& P = g_pool[r];
    auto& cc = g_cpu_moe_pool.card[r];
    for (int L = 0; L < nlayers && L < gx::cpumoe::kMaxLayers; ++L) {
        auto& m = cc.lay[L];
        const bool sync_cu = g_cuda_moe && g_cu_moe_bridge.enabled() && !m.cu_slot.empty();
#if defined(__linux__)
        const bool sync_t4 = g_nvme_moe_bridge.enabled() && !m.nvme_slot.empty();
#else
        const bool sync_t4 = false;
#endif
        if (sync_cu) std::fill(m.cu_slot.begin(), m.cu_slot.end(), -1);
        if (sync_t4) std::fill(m.nvme_slot.begin(), m.nvme_slot.end(), -1);
        if ((sync_cu || sync_t4) && !m.tier.empty())
            std::fill(m.tier.begin(), m.tier.end(), (uint8_t)3);
        if (!P.host_mmap && !sync_cu && !sync_t4) continue;
        const int* loc_l = loc_table + (size_t)L * gx::ActiveSpec::kLocExp;
        for (int li = 0; li < gx::ActiveSpec::kLocExp; ++li) {
            const int lv = loc_l[li];
            if (lv < 0) {
                const int hs = ~lv;
                if (hs >= 0 && hs < gx::ActiveSpec::kLocExp) {
                    if (P.host_mmap) {
                        const uint16_t ge = (uint16_t)pool_ge_of_local(r, L, li);
                        m.mmap_slot_ge[hs] = ge;
                        P.mmap_slot_ge[L][hs] = ge;
                    }
                    int32_t cs = -1;
                    if (sync_cu && (size_t)hs < m.cu_slot.size()) {
                        cs = m.cu_slot_by_exp[li];
                        m.cu_slot[(size_t)hs] = cs;
                    }
                    int32_t ns = -1;
                    if (sync_t4 && (size_t)hs < m.nvme_slot.size()) {
                        ns = m.nvme_slot_by_exp[li];
                        m.nvme_slot[(size_t)hs] = ns;
                    }
                    if ((sync_cu || sync_t4) && (size_t)hs < m.tier.size()) {
                        m.tier[(size_t)hs] = (cs >= 0) ? (uint8_t)2 : ((ns >= 0) ? (uint8_t)4 : (uint8_t)3);
                    }
                }
            }
        }
    }
#else
    (void)r; (void)loc_table; (void)nlayers;
#endif
}

static void pool_save_session_cal(int nlayers) {
    if (g_cal_save_session.empty() || nlayers <= 0) return;
    gx::ost::CalStats out;
    if (g_ost_cal.valid() && g_ost_cal.nlayers == nlayers) {
        out = g_ost_cal;
    } else {
        out.nlayers = nlayers;
        out.tokens = 0;
        out.hits.assign((size_t)nlayers * gx::ost::kNExperts, 0ull);
        out.coact.clear();
    }
    uint64_t added = 0;
    for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
        const PoolInfo& P = g_pool[r];
        if (P.comm_hits.size() != (size_t)nlayers * kLocExp) continue;
        for (int L = 0; L < nlayers; ++L) {
            for (int li = 0; li < kLocExp; ++li) {
                const uint32_t ch = P.comm_hits[(size_t)L * kLocExp + (size_t)li];
                if (!ch) continue;
                const int ge = pool_ge_of_local(r, L, li);
                if (ge >= 0 && ge < gx::ost::kNExperts) {
                    out.hits[(size_t)L * gx::ost::kNExperts + (size_t)ge] += (uint64_t)ch;
                    added += (uint64_t)ch;
                }
            }
        }
    }
    out.tokens += added / (uint64_t)std::max(1, (int)gx::ActiveSpec::kTopK);
    if (g_model_gguf_fp != 0ull) {
        out.has_gguf_fp = true;
        out.gguf_fp = g_model_gguf_fp;
        out.shard0_bytes = g_model_shard0_bytes;
    }
    if (out.save(g_cal_save_session)) {
        std::printf("  [cal-session] saved merged profile (%llu session hits) -> %s\n",
                    (unsigned long long)added, g_cal_save_session.c_str());
    } else {
        std::printf("  !! [cal-session] failed to write %s\n", g_cal_save_session.c_str());
    }
}
static unsigned long long g_pv_touch[2] = {0, 0};
static unsigned long long g_pv_miss[2] = {0, 0};
static uint64_t* g_res_mask_pin = nullptr;       // Wave 4J: [kLayers][8] global VRAM-resident bitmask (pinned)
static uint64_t* g_res_mask_dev[2] = {nullptr, nullptr};

static void pool_sync_res_mask(Engine& E, int nlayers) {
    if (nlayers <= 0 || nlayers > gx::ActiveSpec::kLayers) return;
    for (int r = 0; r < gx::ActiveSpec::kTP; ++r)
        if (!g_pool[r].loc || !g_pool[r].loc_pin) return;
    constexpr int kMaskW = (gx::ActiveSpec::kNExperts + 63) / 64;
    const size_t nbytes = (size_t)gx::ActiveSpec::kLayers * (size_t)kMaskW * sizeof(uint64_t);
    if (!g_res_mask_pin) {
        GXH(hipHostMalloc(&g_res_mask_pin, nbytes, hipHostMallocPortable | hipHostMallocMapped));
    }
    for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
        GXH(hipSetDevice(E.c[r].dev));
        if (!g_res_mask_dev[r]) GXH(hipMalloc(&g_res_mask_dev[r], nbytes));
        GXH(hipMemcpy(g_pool[r].loc_pin, g_pool[r].loc,
                      (size_t)nlayers * (size_t)kLocExp * sizeof(int), hipMemcpyDeviceToHost));
    }
    std::memset(g_res_mask_pin, 0, nbytes);
    for (int L = 0; L < nlayers; ++L) {
        uint64_t* dst = g_res_mask_pin + (size_t)L * kMaskW;
        for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
            const int* lp = g_pool[r].loc_pin + (size_t)L * kLocExp;
            for (int j = 0; j < kLocExp; ++j) {
                if (lp[j] >= 0) {
                    const int e = (gx::ActiveSpec::kTP > 1)
                                      ? (g_ep2.use_maxcut ? g_ep2.inv_map[r][(size_t)L * kLocExp + (size_t)j]
                                                          : (2 * j + r))
                                      : j;
                    if (e >= 0 && e < gx::ActiveSpec::kNExperts)
                        dst[e >> 6] |= (1ULL << (e & 63));
                }
            }
        }
    }
    for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
        GXH(hipSetDevice(E.c[r].dev));
        GXH(hipMemcpy(g_res_mask_dev[r], g_res_mask_pin, nbytes, hipMemcpyHostToDevice));
        if (!E.c[r].lay_h[0].ex_res_mask) {
            for (int L = 0; L < nlayers; ++L)
                E.c[r].lay_h[(size_t)L].ex_res_mask = g_res_mask_dev[r] + (size_t)L * kMaskW;
            GXH(hipMemcpy(E.c[r].lay_dev, E.c[r].lay_h.data(),
                          (size_t)gx::ActiveSpec::kLayers * sizeof(LayerAddr), hipMemcpyHostToDevice));
        }
    }
}

// §50.5 Lever 1: Zero-D2H res_mask refresh directly from authoritative host P.loc_pin (~5 us).
static void pool_sync_res_mask_from_pin(Engine& E, int nlayers) {
    if (nlayers <= 0 || nlayers > gx::ActiveSpec::kLayers) return;
    if (!g_res_mask_pin) { pool_sync_res_mask(E, nlayers); return; }
    for (int r = 0; r < gx::ActiveSpec::kTP; ++r)
        if (!g_pool[r].loc_pin || !g_res_mask_dev[r]) { pool_sync_res_mask(E, nlayers); return; }
    constexpr int kMaskW = (gx::ActiveSpec::kNExperts + 63) / 64;
    const size_t nbytes = (size_t)gx::ActiveSpec::kLayers * (size_t)kMaskW * sizeof(uint64_t);
    std::memset(g_res_mask_pin, 0, nbytes);
    for (int L = 0; L < nlayers; ++L) {
        uint64_t* dst = g_res_mask_pin + (size_t)L * kMaskW;
        for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
            const int* lp = g_pool[r].loc_pin + (size_t)L * kLocExp;
            for (int j = 0; j < kLocExp; ++j) {
                if (lp[j] >= 0) {
                    const int e = (gx::ActiveSpec::kTP > 1)
                                      ? (g_ep2.use_maxcut ? g_ep2.inv_map[r][(size_t)L * kLocExp + (size_t)j]
                                                          : (2 * j + r))
                                      : j;
                    if (e >= 0 && e < gx::ActiveSpec::kNExperts)
                        dst[e >> 6] |= (1ULL << (e & 63));
                }
            }
        }
    }
    for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
        GXH(hipSetDevice(E.c[r].dev));
        GXH(hipMemcpyAsync(g_res_mask_dev[r], g_res_mask_pin, nbytes, hipMemcpyHostToDevice, E.st[r]));
    }
    for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
        GXH(hipSetDevice(E.c[r].dev));
        GXH(hipStreamSynchronize(E.st[r]));
    }
}

// 44.49: drop the GGUF file pages of every shard.  madvise() alone only ran before the
// expert pools were loaded, so expert_pool() re-faulted all ~48 GB of v3.1 expert tensors
// back into VmRSS (60.4 GB RSS -> D-state swap thrash).  Call this after every pool build.
static void drop_shard_pages(Engine& E) {
    long long rss0 = 0, rss1 = 0;
    {
        std::ifstream st("/proc/self/status"); std::string ln;
        while (std::getline(st, ln))
            if (ln.rfind("VmRSS", 0) == 0) { std::sscanf(ln.c_str(), "VmRSS: %lld", &rss0); break; }
    }
    uint64_t avail_bytes = 0;
    {
        std::ifstream mi("/proc/meminfo"); std::string ln;
        long long akb = 0;
        while (std::getline(mi, ln))
            if (ln.rfind("MemAvailable:", 0) == 0) { std::sscanf(ln.c_str(), "MemAvailable: %lld", &akb); break; }
        if (akb > 0) avail_bytes = (uint64_t)akb * 1024ull;
    }
    const char* dp_e = std::getenv("GX_DROP_PLE");
    const bool force_drop_ple = (dp_e && dp_e[0] == '1');
    for (int i = 0; i < E.shards.n; ++i) {
        gx::Shard* sh = &E.ss[i];
        if (!force_drop_ple && E.ple_fd >= 0 && sh->fd() == E.ple_fd &&
            (uint64_t)sh->file_bytes() <= (16ull << 30) &&
            avail_bytes > (uint64_t)sh->file_bytes() + (12ull << 30)) {
            std::printf("  drop_shard_pages: keep PLE shard %d (%.2f GiB, MemAvailable %.2f GiB)\n",
                        i, (double)sh->file_bytes() / (1024.0 * 1024.0 * 1024.0),
                        (double)avail_bytes / (1024.0 * 1024.0 * 1024.0));
            continue;
        }
        if (sh->base() && sh->file_bytes())
            (void)::madvise((void*)sh->base(), (size_t)sh->file_bytes(), MADV_DONTNEED);
        if (sh->fd() >= 0)
            (void)::posix_fadvise(sh->fd(), 0, 0, POSIX_FADV_DONTNEED);
    }
    {
        std::ifstream st("/proc/self/status"); std::string ln;
        while (std::getline(st, ln))
            if (ln.rfind("VmRSS", 0) == 0) { std::sscanf(ln.c_str(), "VmRSS: %lld", &rss1); break; }
    }
    std::printf("  drop_shard_pages: VmRSS %lld -> %lld kB (n=%d)\n", rss0, rss1, E.shards.n);
}


// ---------------------------------------------------------------- 45.8b sequential pool loader
// Historical expert_pool() fills card 0 completely, then card 1, and inside each layer walks the
// unpinned GGUF mmap with 768 scattered jumps (256 experts x 3 matrices, each a 300-700 MB jump).
// drop_shard_pages() then evicts exactly what the other card still needs, so the pack is paged in
// TWICE through 4 KB faults -- measured 47 MB/s on IQ3_S (83.6 GB, ~30 min).  expert_pool_both()
// plans and allocates BOTH cards first, then streams every (layer, matrix) once, in order, with
// pread() through a pinned 32 MiB bounce buffer, dropping the page cache behind each batch and
// fanning the bytes out to whichever card owns that global expert.  GX_POOL_OLD_MMAP=1 keeps the
// historical path byte-for-byte.
struct PbCard {
    bool skip = false;
    bool ost_on = false;
    bool host_mmap = false;
    int64_t host_mmap_bytes = 0;
    prefill::pfch::PfMmapLayer mmap_lay[64];
    void* vram = nullptr;
    void* host = nullptr;
    void* host_cpu = nullptr;
    void* swap_pin = nullptr;
    void* host_dev = nullptr;
    int* loc = nullptr;
    int* miss = nullptr;
    unsigned int* hits = nullptr;
    gx::ost::OstinatoPoolPlan oplan;
    int nres = 0;
    int nhost = 0;
    int64_t vram_bytes = 0;
    int64_t host_bytes = 0;
    int64_t stride_max = 0;
    int64_t stride_sum = 0;
    size_t fr = 0;
    std::vector<int64_t> lstride;
    std::vector<int64_t> lroff;
};

// Allocation half of the historical expert_pool(), lifted verbatim; the tail is added below.
static bool pb_card_alloc(Engine& E, Card& C, int nlayers, PbCard& S) {
    const int r = C.rank;
    GXH(hipSetDevice(C.dev));
    const LayerBlob& b0 = C.lay[0];
    if (!b0.ex_native) {
        std::printf("  rank %d: experts are not native, pool skipped\n", r);
        return true;
    }
    // Â§44.16: the per-layer expert geometry is NOT uniform -- UD-IQ3_XXS layer 2 keeps its gate/up
    // experts in IQ3_S (1100 B/row) while every other layer is IQ2_S (820 B/row).  Sizing AND
    // filling the whole pool with layer 0's row bytes corrupted L2 (its region was written with
    // the wrong layout, which is what turned L2 into the first NaN layer once the per-layer base
    // was fixed).  Every layer now gets its own stride and running offset inside one allocation.
    std::vector<int64_t> lstride((size_t)nlayers, 0), lroff((size_t)nlayers, 0);
    int64_t stride_max = 0, stride_sum = 0;
    for (int L = 0; L < nlayers; ++L) {
        const LayerBlob& bl = C.lay[(size_t)L];
        if (!bl.ex_native) { std::printf("  rank %d: L%d experts not native\n", r, L); return false; }
        // Â§44.17: the device dot (gx::iqmoe::dot32) supports exactly these row formats; anything
        // else must stop the load here instead of silently producing a zeroed/NaN expert dot.
        const uint32_t et[3] = {bl.ex_gt, bl.ex_ut, bl.ex_dt};
        for (int m = 0; m < 3; ++m) {
            const uint32_t t = et[m];
            const bool ok = t == kT_IQ2_S || t == kT_IQ3_S || t == kT_IQ3_XXS || t == kT_IQ4_NL ||
                            t == kT_IQ4_XS || t == kT_Q5_0 || t == kT_Q5_1 || t == kT_Q2_0 ||
                            t == kT_Q4_0 || t == kT_Q8_0 || t == kT_Q4_K || t == kT_Q5_K ||
                            t == kT_Q6_K;
            if (!ok) {
                std::printf("  rank %d: L%d expert matrix %d has unsupported quant type %u\n", r, L, m, t);
                return false;
            }
        }
        lstride[(size_t)L] = bl.ex_gb + bl.ex_ub + bl.ex_db;
        if (lstride[(size_t)L] <= 0) {
            std::printf("  rank %d: L%d bad expert stride\n", r, L);
            return false;
        }
        lroff[(size_t)L] = stride_sum;
        stride_sum += lstride[(size_t)L];
        if (lstride[(size_t)L] > stride_max) stride_max = lstride[(size_t)L];
    }
    size_t fr = 0, tot = 0;
    GXH(hipMemGetInfo(&fr, &tot));
    // Â§44.16: 640 MiB of clean headroom by default (was 5500 MiB, which wasted ~4.9 GiB/card and
    // capped residency at 162-178/256).  --expert-reserve 0 now means a real 0 instead of the
    // old `> 0 ? : 5500` fallback that silently ignored it.
    // 44.48: the chunk scratch (166.7 MiB at C=512, 666.6 MiB at C=2048, ~1.3 GiB at C=4096)
    // is allocated AFTER the pool, so the default reserve has to scale with --prefill-chunk or
    // the bigger chunks cannot fit.  An explicit --expert-reserve is still honoured exactly.
    int res_mib = g_res_mib;
    if (res_mib < 0) {
        const int c_eff = (g_prefill_chunk >= 32) ? (g_prefill_chunk < 4096 ? g_prefill_chunk : 4096) : 512;
        if constexpr (gx::ActiveSpec::kEmbd > 2048) {
            if (c_eff <= 512) res_mib = 640;
            else if (c_eff <= 1024) res_mib = 960;
            else if (c_eff <= 2048) {
                // §50.4 Phase B.2: IQ3_S (stride <= 3 MiB) keeps 2432 (guaranteed LM W=8192 for
                // 5,500+ tok/s 34K prefill); Arm B Q4_K_XL (stride > 3 MiB, bp4 skipped) fits
                // LM W=4096 at <=8K ctx (2560) and 1-pass LM W=32768 at >8K ctx (5120, 100% borrowed
                // back by d0-borrow for decode!).
                const int eff_ctx = (g_max_ctx > 0) ? g_max_ctx : (g_kv_res > 0 ? g_kv_res : 8192);
                if (stride_max > (3ll << 20)) {
                    res_mib = (eff_ctx > 8192) ? 5120 : 2560;
                } else {
                    // §50.5 Wave 2b: >8K ctx reserves 3456 MiB on IQ3_S to unlock LM W=16384 (2 windows vs 4,
                    // 100% borrowed back by d0-borrow for decode); <=8K stays 2432 MiB unchanged!
                    res_mib = (eff_ctx > 8192) ? 3456 : 2432;
                }
            }
            else res_mib = 3584;
            // Stage 6.5: Heavy high-bit QFN packs (UD-Q5_K_XL / UD-Q6_K_XL, stride_max > 3 MiB)
            // need ~642-807 MiB for PfRun's async cold-expert DMA buffer even at C<=1024; reserve
            // exact headroom automatically (100% loaned back to decode by d0-borrow!).
            if (g_cpu_moe_cold && stride_max > (3ll << 20) && c_eff <= 1024) {
                const int64_t approx_vram = std::max<int64_t>(0, (int64_t)fr - ((int64_t)res_mib << 20));
                const int approx_nres = std::min<int>((int)kLocExp,
                                                      (int)(approx_vram / std::max<int64_t>(1, stride_sum)));
                const int approx_nhost = std::min<int>((int)kLocExp,
                                                       std::max<int>(0, ((int)kLocExp - approx_nres) * 4 / 3 + 16));
                const int dma_mib = (int)(((int64_t)approx_nhost * stride_max + (1ll << 20) - 1) >> 20);
                const int chunk_base = (c_eff <= 512) ? 512 : 960;
                if (res_mib < chunk_base + dma_mib) res_mib = chunk_base + dma_mib;
            }
            if (!g_nvme_moe_dir.empty()) res_mib += 160;
        } else {
            if (c_eff <= 512) res_mib = 640;
            else if (c_eff <= 1024) res_mib = 960;
            else if (c_eff <= 2048) res_mib = 1472;
            else res_mib = 2496;
        }
    }
    const int64_t reserve = (int64_t)res_mib << 20;
    int64_t budget = (int64_t)fr - reserve;
    if (budget < 0) budget = 0;
    // Â§44.16: size the pool against the SUM of the per-layer strides (what nres slots actually
    // cost), not `stride_max * nlayers`.  Sizing by the worst layer reserved 2,329,600 B for all 48
    // layers while 47 of them only need 1,971,200 B, so ~15 % of the budget was unusable and
    // residency stalled at 183/256.
    // §45.1: Ostinato solves a per-layer pool (variable nres_l[L]) from the calibration file;
    // without it the historical uniform nres is kept bit-for-bit.
    gx::ost::OstinatoPoolPlan oplan;
    const bool ost_on = g_ost_on;
    // Stage 3A: verify all native expert tensors are cleanly backed by read-only GGUF mmap shards.
    bool use_mmap = g_cpu_moe_cold && cpu_moe_mmap_enabled();
    prefill::pfch::PfMmapLayer mmap_lay[64];
    if (use_mmap) {
        const char* tnames[3] = {"ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight"};
        for (int L = 0; L < nlayers && L < 64 && use_mmap; ++L) {
            const LayerBlob& bl = C.lay[(size_t)L];
            const int64_t nbs[3] = {bl.ex_gb, bl.ex_ub, bl.ex_db};
            for (int m = 0; m < 3; ++m) {
                char nm[64];
                std::snprintf(nm, sizeof nm, "blk.%d.%s", L, tnames[m]);
                const GgufTensor* t = E.shards.find(nm);
                const gx::Shard* sh = E.shards.owner(nm);
                if (!t || !sh || !sh->base() || nbs[m] <= 0) { use_mmap = false; break; }
                const int64_t foff = (int64_t)sh->data_offset() + (int64_t)t->offset;
                if (foff < 0 || foff + (int64_t)kExperts * nbs[m] > (int64_t)sh->file_bytes()) {
                    use_mmap = false; break;
                }
                const uint8_t* ptr = sh->base() + (size_t)foff;
                if (m == 0) { mmap_lay[L].g_ptr = ptr; mmap_lay[L].g_fd = sh->fd(); mmap_lay[L].g_off = foff; }
                else if (m == 1) { mmap_lay[L].u_ptr = ptr; mmap_lay[L].u_fd = sh->fd(); mmap_lay[L].u_off = foff; }
                else { mmap_lay[L].d_ptr = ptr; mmap_lay[L].d_fd = sh->fd(); mmap_lay[L].d_off = foff; }
            }
        }
    }
    const bool need_host_pad = (!use_mmap) && !(g_adapt_every_set && g_adapt_every == 0) &&
                               g_cpu_moe_cold && (gx::ActiveSpec::kEmbd > 2048);
    int nres = 0, nhost = 0;
    int64_t vram_bytes = 0, host_bytes = 0, host_mmap_bytes = 0;
    if (ost_on) {
        if (!g_ost_cal.valid()) {
            std::printf("  rank %d: --ostinato needs a loaded calibration file\n", r);
            return false;
        }
        oplan = gx::ost::solve_ostinato_pool(r, nlayers, lstride, budget, g_ep2, g_ost_cal, 8);
        if (need_host_pad) {
            constexpr int kDetHostPad = 4;
            int64_t hoff = 0;
            for (int L = 0; L < nlayers; ++L) {
                oplan.host_off[(size_t)L] = hoff;
                const int cap = oplan.nhost_l[(size_t)L] + (oplan.nhost_l[(size_t)L] > 0 ? kDetHostPad : 0);
                hoff += (int64_t)cap * lstride[(size_t)L];
            }
            oplan.host_bytes = hoff;
        }
        vram_bytes = oplan.vram_bytes;
        host_bytes = oplan.host_bytes;
        nres = oplan.nres_total;
        nhost = oplan.nhost_total;
        std::printf("  rank %d ostinato: nres %d (per-layer %d..%d) / nhost %d, vram %.2f GiB %s %.2f GiB,"
                    " cal hit %.2f%% vs uniform %.2f%%\n",
                    r, oplan.nres_total, oplan.nres_min, oplan.nres_max, oplan.nhost_total,
                    vram_bytes / 1073741824.0, use_mmap ? "mmap-cold" : "host",
                    host_bytes / 1073741824.0,
                    oplan.ostinato_cal_hit_pct, oplan.uniform_cal_hit_pct);
    } else {
        nres = (int)(budget / stride_sum);
        if (nres > kLocExp) nres = kLocExp;
        nhost = kLocExp - nres;
        vram_bytes = (int64_t)nres * stride_sum;
        host_bytes = (int64_t)nhost * stride_sum;
    }
    if (use_mmap) {
        host_mmap_bytes = host_bytes;
        host_bytes = 0;
    }
    void* vram = nullptr;
    void* host = nullptr;
    void* host_cpu = nullptr;   // §45.2: plain anonymous RAM cold pool (0 B in Stage 3A mmap mode)
    void* swap_pin = nullptr;   // §45.2: pinned bounce buffer for pool_adapt/ovf H2D exchanges
    if (vram_bytes > 0) GXH(hipMalloc(&vram, (size_t)vram_bytes));
    if (g_cpu_moe_cold) {
        // §45.2 + Stage 3A: 0 B GPU-pinned cold pool; in mmap mode 0 B anonymous host_cpu too!
        if (!use_mmap && host_bytes > 0) {
            if (posix_memalign(&host_cpu, 4096, (size_t)host_bytes) != 0) {
                std::printf("  rank %d: posix_memalign(%lld) for the CPU cold pool failed\n", r,
                            (long long)host_bytes);
                return false;
            }
            (void)::madvise(host_cpu, (size_t)host_bytes, MADV_HUGEPAGE);
        }
        host = host_cpu;
        if (stride_max > 0)
            GXH(hipHostMalloc(&swap_pin, (size_t)stride_max,
                              hipHostMallocPortable | hipHostMallocMapped));
    } else if (host_bytes > 0) {
        GXH(hipHostMalloc(&host, (size_t)host_bytes,
                          hipHostMallocPortable | hipHostMallocMapped | hipHostMallocCoherent));
    }
    int* loc = nullptr;
    int* miss = nullptr;
    unsigned int* hits = nullptr;
    GXH(hipMalloc(&loc, (size_t)gx::ActiveSpec::kLayers * kLocExp * sizeof(int)));
    GXH(hipMalloc(&miss, sizeof(int)));
    GXH(hipMemset(miss, 0, sizeof(int)));
    GXH(hipMalloc(&hits, (size_t)gx::ActiveSpec::kLayers * kLocExp * sizeof(unsigned int)));
    GXH(hipMemset(hits, 0, (size_t)gx::ActiveSpec::kLayers * kLocExp * sizeof(unsigned int)));
    void* host_dev = host;
    // §45.1: upload the balanced Max-Cut permutation (ex_map[global_e] = (slot << 1) | rank)
    if (g_ep2.use_maxcut && g_ep2.nlayers > 0) {
        GXH(hipMalloc(&g_pool[r].ex_map_dev,
                      (size_t)g_ep2.nlayers * gx::ost::kNExperts * sizeof(uint16_t)));
        GXH(hipMemcpy(g_pool[r].ex_map_dev, g_ep2.ex_map.data(),
                      (size_t)g_ep2.nlayers * gx::ost::kNExperts * sizeof(uint16_t),
                      hipMemcpyHostToDevice));
    }

    S.skip = false;
    S.ost_on = ost_on;
    S.host_mmap = use_mmap;
    S.host_mmap_bytes = host_mmap_bytes;
    for (int L = 0; L < nlayers && L < 64; ++L) S.mmap_lay[L] = mmap_lay[L];
    S.vram = vram;
    S.host = host;
    S.host_cpu = host_cpu;
    S.swap_pin = swap_pin;
    S.host_dev = host_dev;
    S.loc = loc;
    S.miss = miss;
    S.hits = hits;
    S.nres = nres;
    S.nhost = nhost;
    S.vram_bytes = vram_bytes;
    S.host_bytes = host_bytes;
    S.stride_max = stride_max;
    S.stride_sum = stride_sum;
    S.fr = fr;
    S.lstride = lstride;
    S.lroff = lroff;
    S.oplan = oplan;
    return true;
}

// Publishing half: LayerAddr + loc upload + PoolInfo + telemetry, lifted verbatim from the tail of
// expert_pool() so the runtime sees byte-identical structures on both paths.
static bool pb_card_publish(Engine& E, Card& C, int nlayers, PbCard& S, double secs, int64_t copied) {
    const int r = C.rank;
    void* vram = S.vram;
    void* host = S.host;
    void* host_cpu = S.host_cpu;
    void* swap_pin = S.swap_pin;
    void* host_dev = S.host_dev;
    int* loc = S.loc;
    int* miss = S.miss;
    unsigned int* hits = S.hits;
    const int64_t vram_bytes = S.vram_bytes;
    const int64_t host_bytes = S.host_bytes;
    const int64_t stride_max = S.stride_max;
    const int nres = S.nres;
    const int nhost = S.nhost;
    const bool ost_on = S.ost_on;
    const size_t fr = S.fr;
    const gx::ost::OstinatoPoolPlan& oplan = S.oplan;
    const std::vector<int64_t>& lstride = S.lstride;
    const std::vector<int64_t>& lroff = S.lroff;
    for (int L = 0; L < nlayers; ++L) {
        const LayerBlob& bl = C.lay[(size_t)L];
        std::vector<int> lh((size_t)kLocExp);
        for (int j = 0; j < kLocExp; ++j) {
            const int iloc = ost_on ? oplan.init_loc[(size_t)L * kLocExp + (size_t)j] : 0;
            const bool res = ost_on ? (iloc >= 0) : (j < nres);
            const int sl = ost_on ? (res ? iloc : ~iloc) : (res ? j : j - nres);
            lh[(size_t)j] = res ? sl : ~sl;
        }
        LayerAddr& a = C.lay_h[(size_t)L];
        // Â§44.16 ROOT CAUSE: `loc[j]` is a PER-LAYER slot (resident j, host ~(j-nres)), but the
        // pool bases were the flat allocation start, so `tp2_ex_range` resolved every layer's
        // expert against LAYER 0's region -- L0 (the only layer Â§44.15's moe_ref check exercised)
        // was exact while L1+ mixed layer-0 experts into the routed sum, and the error compounded
        // layer by layer (moein 0.9946 -> 0.9910 -> 0.905 -> 0.743 ... -> 0.012, rs 2.6x small).
        // Fix: fold this layer's slice into the base pointer (no kernel change, no re-capture).
        a.ex_vram = (const void*)((const uint8_t*)vram +
                                  (ost_on ? oplan.vram_off[(size_t)L]
                                          : (int64_t)nres * lroff[(size_t)L]));
        a.ex_ovf = nullptr;
        // §45.2: with --cpu-moe-cold the host experts are reachable ONLY by the 7800X3D, so the
        // GPU must never resolve a host pointer here (ex_host = nullptr makes that a hard rule).
        a.ex_host = g_cpu_moe_cold
                        ? nullptr
                        : (const void*)((const uint8_t*)host_dev +
                                        (ost_on ? oplan.host_off[(size_t)L]
                                                : (int64_t)nhost * lroff[(size_t)L]));
        a.ex_map = (g_ep2.use_maxcut && g_pool[r].ex_map_dev)
                       ? (const uint16_t*)(g_pool[r].ex_map_dev + (size_t)L * gx::ost::kNExperts)
                       : nullptr;
        int* ldev = loc + (size_t)L * kLocExp;
        a.ex_loc = ldev;
        a.ex_miss = miss;
        a.ex_hits = hits + (size_t)L * kLocExp;
        a.ex_gb = bl.ex_gb; a.ex_ub = bl.ex_ub; a.ex_db = bl.ex_db;
        a.ex_rbg = bl.ex_rbg; a.ex_rbu = bl.ex_rbu; a.ex_rbd = bl.ex_rbd;
        a.ex_gt = bl.ex_gt; a.ex_ut = bl.ex_ut; a.ex_dt = bl.ex_dt;
        GXH(hipMemcpy(ldev, lh.data(), sizeof(int) * kLocExp, hipMemcpyHostToDevice));
    }
    (void)miss;
    // §45.2: wire the 7800X3D doorbell for this card.  The ring is pinned+mapped so the GPU can
    // publish with plain system-scope atomics; epoch_ctr / pending_ep live in DEVICE memory and are
    // zeroed exactly once here -- reset_state() must never clear them, or the GPU epoch would
    // restart behind workers that already advanced.
#if !defined(__HIP_DEVICE_COMPILE__)
    if (g_cpu_moe_cold) {
        PoolInfo& P = g_pool[r];
        if (!P.ring) {
            GXH(hipHostMalloc(&P.ring, sizeof(gx::cpumoe::CpuMoeRing),
                              hipHostMallocPortable | hipHostMallocMapped |
                                  hipHostMallocCoherent));
            std::memset((void*)P.ring, 0, sizeof(gx::cpumoe::CpuMoeRing));
            GXH(hipMalloc(&P.epoch_ctr, sizeof(unsigned int)));
            GXH(hipMemset(P.epoch_ctr, 0, sizeof(unsigned int)));
            GXH(hipMalloc(&P.pending_ep, sizeof(unsigned int)));
            GXH(hipMemset(P.pending_ep, 0, sizeof(unsigned int)));
            P.host_cpu = S.host_mmap ? nullptr : host_cpu;
            P.swap_pin = swap_pin;
        }
        C.P.cpu_moe.ring = nullptr;
        C.P.cpu_moe.epoch_ctr = P.epoch_ctr;
        C.P.cpu_moe.pending_ep = P.pending_ep;
        C.P.cpu_moe.timeout_us = 500000;   // 500 ms watchdog, same default as the header
        gx::cpumoe::CpuMoePool::CardCtx& cc = g_cpu_moe_pool.card[r];
        cc.ring = P.ring;
        cc.nlayers = nlayers;
        for (int L = 0; L < nlayers && L < gx::cpumoe::kMaxLayers; ++L) {
            const LayerBlob& bl = C.lay[(size_t)L];
            gx::cpumoe::LayerMeta& m = cc.lay[L];
            m.mmap_mode = S.host_mmap;
            m.mmap_g = S.host_mmap ? S.mmap_lay[L].g_ptr : nullptr;
            m.mmap_u = S.host_mmap ? S.mmap_lay[L].u_ptr : nullptr;
            m.mmap_d = S.host_mmap ? S.mmap_lay[L].d_ptr : nullptr;
            m.host_base = S.host_mmap ? nullptr
                                      : ((const uint8_t*)host_cpu +
                                         (ost_on ? oplan.host_off[(size_t)L]
                                                 : (int64_t)nhost * lroff[(size_t)L]));
            m.stride = lstride[(size_t)L];
            m.ex_gb = bl.ex_gb; m.ex_ub = bl.ex_ub; m.ex_db = bl.ex_db;
            m.ex_rbg = bl.ex_rbg; m.ex_rbu = bl.ex_rbu; m.ex_rbd = bl.ex_rbd;
            m.ex_gt = bl.ex_gt; m.ex_ut = bl.ex_ut; m.ex_dt = bl.ex_dt;
        }
        if (S.host_mmap) {
            std::printf("  rank %d cpu-moe: zero-copy GGUF mmap %.2f GiB (0.00 GiB anon RAM, 0 B GPU-pinned), "
                        "doorbell ring mapped, swap bounce %lld B\n",
                        r, S.host_mmap_bytes / 1073741824.0, (long long)stride_max);
        } else {
            std::printf("  rank %d cpu-moe: plain CPU RAM %.2f GiB (0 B GPU-pinned), doorbell ring "
                        "mapped, swap bounce %lld B\n",
                        r, host_bytes / 1073741824.0, (long long)stride_max);
        }
    }
#endif  // !__HIP_DEVICE_COMPILE__
    GXH(hipMemcpy(C.lay_dev, C.lay_h.data(), (size_t)gx::ActiveSpec::kLayers * sizeof(LayerAddr), hipMemcpyHostToDevice));
    // Â§44.16: hand the swapper everything it needs to exchange a resident expert with a
    // host-resident one without touching a single kernel: the two base pointers, the per-layer
    // stride/offset table, the location table, the touch counters and one staging buffer.
    {
        PoolInfo& P = g_pool[r];
        P.vram = vram;
        P.host = g_cpu_moe_cold ? nullptr : host_dev;   // §45.2: no mapped host pool in cpu mode
        P.host_cpu = (g_cpu_moe_cold && !S.host_mmap) ? host_cpu : nullptr;
        P.host_mmap = S.host_mmap;
        P.host_mmap_bytes = S.host_mmap_bytes;
        P.swap_pin = g_cpu_moe_cold ? swap_pin : nullptr;
        P.loc = loc;
        P.hits = hits;
        P.miss = miss;
        P.nlayers = nlayers;
        P.dev = C.dev;
        P.rank = r;
        P.nres = nres;
        P.nhost = nhost;
        P.stride_max = stride_max;
        // §45.1: per-layer geometry (uniform mode reproduces the old constants exactly)
        P.nres_total = 0;
        P.nhost_total = 0;
        const bool keep_pad = (!S.host_mmap) && !(g_adapt_every_set && g_adapt_every == 0) &&
                              ost_on && g_cpu_moe_cold && (gx::ActiveSpec::kEmbd > 2048);
        for (int L = 0; L < nlayers && L < 64; ++L) {
            const LayerBlob& bl = C.lay[(size_t)L];
            P.mmap_lay[L] = S.mmap_lay[L];
            P.ex_gb[L] = bl.ex_gb;
            P.ex_ub[L] = bl.ex_ub;
            P.ex_db[L] = bl.ex_db;
            P.nres_l[L] = ost_on ? oplan.nres_l[L] : nres;
            P.nhost_l[L] = ost_on ? oplan.nhost_l[L] : nhost;
            P.host_pad_l[L] = (keep_pad && P.nhost_l[L] > 0) ? 4 : 0;
            P.vram_off[L] = ost_on ? oplan.vram_off[L] : (int64_t)nres * lroff[(size_t)L];
            P.host_off[L] = ost_on ? oplan.host_off[L] : (int64_t)nhost * lroff[(size_t)L];
            P.nres_total += P.nres_l[L];
            P.nhost_total += P.nhost_l[L];
        }
#if !defined(__HIP_DEVICE_COMPILE__)
        uint64_t cm_mask = 0;
        for (int L = 0; L < nlayers && L < 64; ++L)
            if (P.nhost_l[L] > 0) cm_mask |= (1ull << L);
        C.P.cpu_moe_layer_mask = cm_mask;
        C.P.cpu_moe.ring = (g_cpu_moe_cold && P.nhost_total > 0) ? P.ring : nullptr;
#endif
        if (!P.hits_pin) {
            GXH(hipHostMalloc(&P.hits_pin, (size_t)gx::ActiveSpec::kLayers * kLocExp * sizeof(unsigned int),
                              hipHostMallocPortable | hipHostMallocMapped));
            GXH(hipHostMalloc(&P.loc_pin, (size_t)gx::ActiveSpec::kLayers * kLocExp * sizeof(int),
                              hipHostMallocPortable | hipHostMallocMapped));
            GXH(hipHostMalloc(&P.miss_pin, sizeof(int),
                              hipHostMallocPortable | hipHostMallocMapped));
        }
        for (int L = 0; L < nlayers && L < 64; ++L) {
            P.stride[L] = lstride[(size_t)L];
            P.off[L] = lroff[(size_t)L];
            int* lp = P.loc_pin + (size_t)L * kLocExp;
            for (int j = 0; j < kLocExp; ++j) {
                const int iloc = ost_on ? oplan.init_loc[(size_t)L * kLocExp + (size_t)j] : 0;
                const bool res = ost_on ? (iloc >= 0) : (j < nres);
                const int sl = ost_on ? (res ? iloc : ~iloc) : (res ? j : j - nres);
                lp[j] = res ? sl : ~sl;
            }
        }
        pool_sync_cpu_host_maps(r, P.loc_pin, nlayers);
        if (!P.stage && stride_max > 0) GXH(hipMalloc(&P.stage, (size_t)stride_max));
        P.score.assign((size_t)nlayers * kLocExp, 0.0);
        P.last.assign((size_t)nlayers * kLocExp, 0u);
    }
    (void)copied;
    const double card_copied = (double)(vram_bytes + host_bytes) / 1073741824.0;
    const double s = secs;   // 45.8b: the caller owns the window timer
    if (g_cpu_moe_cold && S.host_mmap)
        std::printf("  rank %d expert pool: %d/%d resident (%.1f %%), vram %.2f GiB, zero-copy mmap "
                    "%.2f GiB (0.00 GiB anon, 0 B GPU-pinned), copied %.2f GiB in %.1f s, free %.2f GiB\n",
                    r, nres, (int)kLocExp, 100.0 * nres / kLocExp, vram_bytes / 1073741824.0,
                    S.host_mmap_bytes / 1073741824.0, card_copied, s, fr / 1073741824.0);
    else if (g_cpu_moe_cold)
        std::printf("  rank %d expert pool: %d/%d resident (%.1f %%), vram %.2f GiB, plain CPU RAM "
                    "%.2f GiB (0 B GPU-pinned), copied %.2f GiB in %.1f s, free %.2f GiB\n",
                    r, nres, (int)kLocExp, 100.0 * nres / kLocExp, vram_bytes / 1073741824.0,
                    host_bytes / 1073741824.0, card_copied, s, fr / 1073741824.0);
    else
        std::printf("  rank %d expert pool: %d/%d resident (%.1f %%), vram %.2f GiB, mapped host %.2f GiB,"
                    " copied %.2f GiB in %.1f s, free %.2f GiB\n",
                    r, nres, (int)kLocExp, 100.0 * nres / kLocExp, vram_bytes / 1073741824.0,
                    host_bytes / 1073741824.0, card_copied, s, fr / 1073741824.0);
    return true;

}

static bool expert_pool_both(Engine& E, int nlayers) {
    if (nlayers <= 0) return true;
    PbCard S[2];
    for (int r = 0; r < gx::ActiveSpec::kTP; ++r)
        if (!pb_card_alloc(E, E.c[r], nlayers, S[r])) return false;
    if (S[0].lstride.empty()) return true;   // experts not native: historical loader skips too
    const size_t buf_bytes = (size_t)32 << 20;
    void* pbuf = nullptr;
    GXH(hipHostMalloc(&pbuf, buf_bytes, hipHostMallocPortable | hipHostMallocMapped));
    struct PbufGuard {
        void*& p;
        ~PbufGuard() { if (p) { (void)hipHostFree(p); p = nullptr; } }
    } pbuf_guard{pbuf};
    std::vector<uint8_t*> dstp((size_t)kExperts, nullptr);
    std::vector<uint8_t> mapped((size_t)kExperts, 0);
    std::vector<uint8_t> ismmap((size_t)kExperts, 0);
    std::vector<uint8_t> isdev((size_t)kExperts, 0);
    std::vector<uint8_t> rankof((size_t)kExperts, 0);
    int64_t copied = 0;
    const auto t0 = std::chrono::steady_clock::now();
    for (int L = 0; L < nlayers; ++L) {
        for (auto& dp : dstp) dp = nullptr;
        std::fill(mapped.begin(), mapped.end(), 0u);
        std::fill(ismmap.begin(), ismmap.end(), 0u);
        if constexpr (gx::ActiveSpec::kTP > 1) {
            if (S[0].lstride[(size_t)L] != S[1].lstride[(size_t)L]) {
                std::printf("  pool: L%d rank stride mismatch %lld vs %lld\n", L,
                            (long long)S[0].lstride[(size_t)L], (long long)S[1].lstride[(size_t)L]);
                return false;
            }
        }
        const LayerBlob& bl = E.c[0].lay[(size_t)L];
        for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
            PbCard& P = S[r];
            const int64_t stride = P.lstride[(size_t)L];
            for (int j = 0; j < kLocExp; ++j) {
                const int e = (gx::ActiveSpec::kTP > 1)
                                  ? (g_ep2.use_maxcut ? g_ep2.inv_map[r][(size_t)L * kLocExp + (size_t)j]
                                                      : (2 * j + r))
                                  : j;
                if (e < 0 || e >= kExperts) {
                    std::printf("  pool: L%d rank %d slot %d maps to bad expert %d\n", L, r, j, e);
                    return false;
                }
                const int iloc = P.ost_on ? P.oplan.init_loc[(size_t)L * kLocExp + (size_t)j] : 0;
                const bool res = P.ost_on ? (iloc >= 0) : (j < P.nres);
                const int sl = P.ost_on ? (res ? iloc : ~iloc) : (res ? j : j - P.nres);
                if (mapped[(size_t)e]) {
                    std::printf("  pool: L%d duplicate mapping for expert %d\n", L, e);
                    return false;
                }
                mapped[(size_t)e] = 1u;
                rankof[(size_t)e] = (uint8_t)r;
                if (!res && P.host_mmap) {
                    dstp[(size_t)e] = nullptr;
                    isdev[(size_t)e] = 0u;
                    ismmap[(size_t)e] = 1u;
                } else {
                    const int64_t base = res ? (P.ost_on ? P.oplan.vram_off[(size_t)L]
                                                         : (int64_t)P.nres * P.lroff[(size_t)L])
                                             : (P.ost_on ? P.oplan.host_off[(size_t)L]
                                                         : (int64_t)P.nhost * P.lroff[(size_t)L]);
                    uint8_t* whole = res ? (uint8_t*)P.vram : (uint8_t*)P.host;
                    if (!whole) {
                        std::printf("  pool: L%d expert %d has no %s pool\n", L, e, res ? "vram" : "host");
                        return false;
                    }
                    dstp[(size_t)e] = whole + base + (int64_t)sl * stride;
                    isdev[(size_t)e] = res ? 1u : 0u;
                    ismmap[(size_t)e] = 0u;
                }
            }
        }
        for (int e = 0; e < kExperts; ++e) {
            if (!mapped[(size_t)e]) {
                std::printf("  pool: L%d expert %d unmapped (%d of %d)\n", L, e, e, (int)kExperts);
                return false;
            }
        }
        const char* names[3] = {"ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight"};
        for (int m = 0; m < 3; ++m) {
            char nm[64];
            std::snprintf(nm, sizeof nm, "blk.%d.%s", L, names[m]);
            const GgufTensor* t = E.shards.find(nm);
            const gx::Shard* sh = E.shards.owner(nm);
            if (!t || !sh) { std::printf("  pool: L%d missing %s\n", L, nm); return false; }
            const int fd = sh->fd();
            const int64_t rows = (m == 2) ? kEmbd : kFfn;
            const int64_t rb = (m == 0) ? bl.ex_rbg : ((m == 1) ? bl.ex_rbu : bl.ex_rbd);
            const int64_t nb = rows * rb;
            if (nb <= 0 || (int64_t)nb > (int64_t)buf_bytes) {
                std::printf("  pool: L%d m%d expert bytes %lld out of bounce bounds\n", L, m, (long long)nb);
                return false;
            }
            const int64_t off_m = (m == 0) ? 0 : ((m == 1) ? bl.ex_gb : (bl.ex_gb + bl.ex_ub));
            if (off_m + nb > S[0].lstride[(size_t)L]) {
                std::printf("  pool: L%d m%d [%lld,%lld) exceeds stride %lld\n", L, m, (long long)off_m,
                            (long long)(off_m + nb), (long long)S[0].lstride[(size_t)L]);
                return false;
            }
            const int64_t base_foff = (int64_t)sh->data_offset() + (int64_t)t->offset;
            int64_t e_batch = (int64_t)(buf_bytes / (size_t)nb);
            if (e_batch < 1) e_batch = 1;
            for (int64_t e0 = 0; e0 < kExperts; e0 += e_batch) {
                const int64_t e1 = (e0 + e_batch < kExperts) ? (e0 + e_batch) : kExperts;
                int64_t r_lo = -1, r_hi = -1;
                for (int64_t e = e0; e < e1; ++e) {
                    if (isdev[(size_t)e] || !ismmap[(size_t)e]) {
                        if (r_lo < 0) r_lo = e;
                        r_hi = e;
                    }
                }
                if (r_lo < 0) continue;  // Stage 3A: zero disk I/O for all-cold mmap batches!
                const int64_t batch = (r_hi - r_lo + 1) * nb;
                const int64_t foff = base_foff + r_lo * nb;
                int64_t got = 0;
                while (got < batch) {
                    const ssize_t nread = ::pread(fd, (uint8_t*)pbuf + got, (size_t)(batch - got),
                                                  (off_t)(foff + got));
                    if (nread <= 0) {
                        std::printf("  pool: L%d m%d pread short at file offset %lld (got %lld of %lld)\n",
                                    L, m, (long long)(foff + got), (long long)got, (long long)batch);
                        return false;
                    }
                    got += (int64_t)nread;
                }
                (void)::posix_fadvise(fd, (off_t)foff, (off_t)batch, POSIX_FADV_DONTNEED);
                for (int64_t e = r_lo; e <= r_hi; ++e) {
                    if (ismmap[(size_t)e] && !isdev[(size_t)e]) continue;
                    uint8_t* d = dstp[(size_t)e] + off_m;
                    const uint8_t* sp = (const uint8_t*)pbuf + (size_t)(e - r_lo) * (size_t)nb;
                    if (isdev[(size_t)e]) {
                        GXH(hipSetDevice(E.c[rankof[(size_t)e]].dev));
                        GXH(hipMemcpy(d, sp, (size_t)nb, hipMemcpyHostToDevice));
                    } else {
                        std::memcpy(d, sp, (size_t)nb);
                    }
                    copied += nb;
                }
            }
        }
    }
    for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
        GXH(hipSetDevice(E.c[r].dev));
        GXH(hipDeviceSynchronize());
    }
    GXH(hipHostFree(pbuf));
    pbuf = nullptr;
    const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    {
        long long hwm = 0;
        std::ifstream st("/proc/self/status");
        std::string ln;
        while (std::getline(st, ln))
            if (ln.rfind("VmHWM", 0) == 0) { std::sscanf(ln.c_str(), "VmHWM: %lld", &hwm); break; }
        std::printf("  pool[45.8b]: sequential pread, both cards, %.2f GiB in %.1f s (%.0f MB/s), "
                    "peak VmRSS %lld kB\n", copied / 1073741824.0, s,
                    copied / 1048576.0 / (s > 0.0 ? s : 1e-9), hwm);
    }
    for (int r = 0; r < gx::ActiveSpec::kTP; ++r)
        if (!pb_card_publish(E, E.c[r], nlayers, S[r], s, copied)) return false;
    return true;
}

static bool expert_pool(Engine& E, Card& C, int nlayers) {
    if (nlayers <= 0) return true;
    const int r = C.rank;
    GXH(hipSetDevice(C.dev));
    const LayerBlob& b0 = C.lay[0];
    if (!b0.ex_native) {
        std::printf("  rank %d: experts are not native, pool skipped\n", r);
        return true;
    }
    // Â§44.16: the per-layer expert geometry is NOT uniform -- UD-IQ3_XXS layer 2 keeps its gate/up
    // experts in IQ3_S (1100 B/row) while every other layer is IQ2_S (820 B/row).  Sizing AND
    // filling the whole pool with layer 0's row bytes corrupted L2 (its region was written with
    // the wrong layout, which is what turned L2 into the first NaN layer once the per-layer base
    // was fixed).  Every layer now gets its own stride and running offset inside one allocation.
    std::vector<int64_t> lstride((size_t)nlayers, 0), lroff((size_t)nlayers, 0);
    int64_t stride_max = 0, stride_sum = 0;
    for (int L = 0; L < nlayers; ++L) {
        const LayerBlob& bl = C.lay[(size_t)L];
        if (!bl.ex_native) { std::printf("  rank %d: L%d experts not native\n", r, L); return false; }
        // Â§44.17: the device dot (gx::iqmoe::dot32) supports exactly these row formats; anything
        // else must stop the load here instead of silently producing a zeroed/NaN expert dot.
        const uint32_t et[3] = {bl.ex_gt, bl.ex_ut, bl.ex_dt};
        for (int m = 0; m < 3; ++m) {
            const uint32_t t = et[m];
            const bool ok = t == kT_IQ2_S || t == kT_IQ3_S || t == kT_IQ3_XXS || t == kT_IQ4_NL ||
                            t == kT_IQ4_XS || t == kT_Q5_0 || t == kT_Q5_1 || t == kT_Q2_0 ||
                            t == kT_Q4_0 || t == kT_Q8_0 || t == kT_Q4_K || t == kT_Q5_K ||
                            t == kT_Q6_K;
            if (!ok) {
                std::printf("  rank %d: L%d expert matrix %d has unsupported quant type %u\n", r, L, m, t);
                return false;
            }
        }
        lstride[(size_t)L] = bl.ex_gb + bl.ex_ub + bl.ex_db;
        if (lstride[(size_t)L] <= 0) {
            std::printf("  rank %d: L%d bad expert stride\n", r, L);
            return false;
        }
        lroff[(size_t)L] = stride_sum;
        stride_sum += lstride[(size_t)L];
        if (lstride[(size_t)L] > stride_max) stride_max = lstride[(size_t)L];
    }
    size_t fr = 0, tot = 0;
    GXH(hipMemGetInfo(&fr, &tot));
    // Â§44.16: 640 MiB of clean headroom by default (was 5500 MiB, which wasted ~4.9 GiB/card and
    // capped residency at 162-178/256).  --expert-reserve 0 now means a real 0 instead of the
    // old `> 0 ? : 5500` fallback that silently ignored it.
    // 44.48: the chunk scratch (166.7 MiB at C=512, 666.6 MiB at C=2048, ~1.3 GiB at C=4096)
    // is allocated AFTER the pool, so the default reserve has to scale with --prefill-chunk or
    // the bigger chunks cannot fit.  An explicit --expert-reserve is still honoured exactly.
    int res_mib = g_res_mib;
    if (res_mib < 0) {
        const int c_eff = (g_prefill_chunk >= 32) ? (g_prefill_chunk < 4096 ? g_prefill_chunk : 4096) : 512;
        if constexpr (gx::ActiveSpec::kEmbd > 2048) {
            if (c_eff <= 512) res_mib = 640;
            else if (c_eff <= 1024) res_mib = 960;
            else if (c_eff <= 2048) {
                // §50.4 Phase B.2: IQ3_S (stride <= 3 MiB) keeps 2432 (guaranteed LM W=8192 for
                // 5,500+ tok/s 34K prefill); Arm B Q4_K_XL (stride > 3 MiB, bp4 skipped) fits
                // LM W=4096 at <=8K ctx (2560) and 1-pass LM W=32768 at >8K ctx (5120, 100% borrowed
                // back by d0-borrow for decode!).
                const int eff_ctx = (g_max_ctx > 0) ? g_max_ctx : (g_kv_res > 0 ? g_kv_res : 8192);
                if (stride_max > (3ll << 20)) {
                    res_mib = (eff_ctx > 8192) ? 5120 : 2560;
                } else {
                    // §50.5 Wave 2b: >8K ctx reserves 3456 MiB on IQ3_S to unlock LM W=16384 (2 windows vs 4,
                    // 100% borrowed back by d0-borrow for decode); <=8K stays 2432 MiB unchanged!
                    res_mib = (eff_ctx > 8192) ? 3456 : 2432;
                }
            }
            else res_mib = 3584;
            // Stage 6.5: Heavy high-bit QFN packs (UD-Q5_K_XL / UD-Q6_K_XL, stride_max > 3 MiB)
            // need ~642-807 MiB for PfRun's async cold-expert DMA buffer even at C<=1024; reserve
            // exact headroom automatically (100% loaned back to decode by d0-borrow!).
            if (g_cpu_moe_cold && stride_max > (3ll << 20) && c_eff <= 1024) {
                const int64_t approx_vram = std::max<int64_t>(0, (int64_t)fr - ((int64_t)res_mib << 20));
                const int approx_nres = std::min<int>((int)kLocExp,
                                                      (int)(approx_vram / std::max<int64_t>(1, stride_sum)));
                const int approx_nhost = std::min<int>((int)kLocExp,
                                                       std::max<int>(0, ((int)kLocExp - approx_nres) * 4 / 3 + 16));
                const int dma_mib = (int)(((int64_t)approx_nhost * stride_max + (1ll << 20) - 1) >> 20);
                const int chunk_base = (c_eff <= 512) ? 512 : 960;
                if (res_mib < chunk_base + dma_mib) res_mib = chunk_base + dma_mib;
            }
            if (!g_nvme_moe_dir.empty()) res_mib += 160;
        } else {
            if (c_eff <= 512) res_mib = 640;
            else if (c_eff <= 1024) res_mib = 960;
            else if (c_eff <= 2048) res_mib = 1472;
            else res_mib = 2496;
        }
    }
    const int64_t reserve = (int64_t)res_mib << 20;
    int64_t budget = (int64_t)fr - reserve;
    if (budget < 0) budget = 0;
    // Â§44.16: size the pool against the SUM of the per-layer strides (what nres slots actually
    // cost), not `stride_max * nlayers`.  Sizing by the worst layer reserved 2,329,600 B for all 48
    // layers while 47 of them only need 1,971,200 B, so ~15 % of the budget was unusable and
    // residency stalled at 183/256.
    // §45.1: Ostinato solves a per-layer pool (variable nres_l[L]) from the calibration file;
    // without it the historical uniform nres is kept bit-for-bit.
    gx::ost::OstinatoPoolPlan oplan;
    const bool ost_on = g_ost_on;
    int nres = 0, nhost = 0;
    int64_t vram_bytes = 0, host_bytes = 0;
    if (ost_on) {
        if (!g_ost_cal.valid()) {
            std::printf("  rank %d: --ostinato needs a loaded calibration file\n", r);
            return false;
        }
        oplan = gx::ost::solve_ostinato_pool(r, nlayers, lstride, budget, g_ep2, g_ost_cal, 8);
        if (g_cpu_moe_cold && gx::ActiveSpec::kEmbd > 2048) {
            constexpr int kDetHostPad = 4;
            int64_t hoff = 0;
            for (int L = 0; L < nlayers; ++L) {
                oplan.host_off[(size_t)L] = hoff;
                const int cap = oplan.nhost_l[(size_t)L] + (oplan.nhost_l[(size_t)L] > 0 ? kDetHostPad : 0);
                hoff += (int64_t)cap * lstride[(size_t)L];
            }
            oplan.host_bytes = hoff;
        }
        vram_bytes = oplan.vram_bytes;
        host_bytes = oplan.host_bytes;
        nres = oplan.nres_total;
        nhost = oplan.nhost_total;
        std::printf("  rank %d ostinato: nres %d (per-layer %d..%d) / nhost %d, vram %.2f GiB host %.2f GiB,"
                    " cal hit %.2f%% vs uniform %.2f%%\n",
                    r, oplan.nres_total, oplan.nres_min, oplan.nres_max, oplan.nhost_total,
                    vram_bytes / 1073741824.0, host_bytes / 1073741824.0,
                    oplan.ostinato_cal_hit_pct, oplan.uniform_cal_hit_pct);
    } else {
        nres = (int)(budget / stride_sum);
        if (nres > kLocExp) nres = kLocExp;
        nhost = kLocExp - nres;
        vram_bytes = (int64_t)nres * stride_sum;
        host_bytes = (int64_t)nhost * stride_sum;
    }
    void* vram = nullptr;
    void* host = nullptr;
    void* host_cpu = nullptr;   // §45.2: plain anonymous RAM cold pool (0 B GPU-pinned)
    void* swap_pin = nullptr;   // §45.2: pinned bounce buffer for pool_adapt exchanges
    if (vram_bytes > 0) GXH(hipMalloc(&vram, (size_t)vram_bytes));
    if (g_cpu_moe_cold) {
        // §45.2: NOT hipHostMalloc -- the cold pool is ordinary RAM the 7800X3D reads directly,
        // so the GPU-pinned cold footprint stays at exactly 0 B.
        if (host_bytes > 0) {
            if (posix_memalign(&host_cpu, 4096, (size_t)host_bytes) != 0) {
                std::printf("  rank %d: posix_memalign(%lld) for the CPU cold pool failed\n", r,
                            (long long)host_bytes);
                return false;
            }
            (void)::madvise(host_cpu, (size_t)host_bytes, MADV_HUGEPAGE);
        }
        host = host_cpu;
        if (stride_max > 0)
            GXH(hipHostMalloc(&swap_pin, (size_t)stride_max,
                              hipHostMallocPortable | hipHostMallocMapped));
    } else if (host_bytes > 0) {
        GXH(hipHostMalloc(&host, (size_t)host_bytes,
                          hipHostMallocPortable | hipHostMallocMapped | hipHostMallocCoherent));
    }
    int* loc = nullptr;
    int* miss = nullptr;
    unsigned int* hits = nullptr;
    GXH(hipMalloc(&loc, (size_t)gx::ActiveSpec::kLayers * kLocExp * sizeof(int)));
    GXH(hipMalloc(&miss, sizeof(int)));
    GXH(hipMemset(miss, 0, sizeof(int)));
    GXH(hipMalloc(&hits, (size_t)gx::ActiveSpec::kLayers * kLocExp * sizeof(unsigned int)));
    GXH(hipMemset(hits, 0, (size_t)gx::ActiveSpec::kLayers * kLocExp * sizeof(unsigned int)));
    void* host_dev = host;
    // §45.1: upload the balanced Max-Cut permutation (ex_map[global_e] = (slot << 1) | rank)
    if (g_ep2.use_maxcut && g_ep2.nlayers > 0) {
        GXH(hipMalloc(&g_pool[r].ex_map_dev,
                      (size_t)g_ep2.nlayers * gx::ost::kNExperts * sizeof(uint16_t)));
        GXH(hipMemcpy(g_pool[r].ex_map_dev, g_ep2.ex_map.data(),
                      (size_t)g_ep2.nlayers * gx::ost::kNExperts * sizeof(uint16_t),
                      hipMemcpyHostToDevice));
    }
    const char* names[3] = {"ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight"};
    std::vector<int> lh((size_t)kLocExp);
    const auto t0 = std::chrono::steady_clock::now();
    int64_t copied = 0;
    for (int L = 0; L < nlayers; ++L) {
        // §45.2 peak-RSS fix (always on): every DROP_EVERY layers the pool has already consumed that
        // many layers of GGUF expert bytes, so drop the shard pages NOW instead of letting all 48
        // layers accumulate in VmRSS.  The 8-layer cadence capped IQ3_S at 49 GiB peak but still left
        // the v3.1 4-shard copy (26 GiB of expert payload) touching 57.8 GiB on the second card, so
        // the default is every 2 layers.  GX_POOL_DROP_EVERY (power of two) only exists so a bench run
        // can trade peak RSS for load throughput; it never changes which experts are resident.
        static const int drop_every = [] {
            const char* e = std::getenv("GX_POOL_DROP_EVERY");
            const int n = e ? std::atoi(e) : 2;
            return (n != 2 && n != 4 && n != 8 && n != 16) ? 2 : n;
        }();
        if ((L & (drop_every - 1)) == (drop_every - 1)) {
            GXH(hipDeviceSynchronize());
            drop_shard_pages(E);
        }
        const LayerBlob& bl = C.lay[(size_t)L];
        const gx::Shard* shs[3] = {nullptr, nullptr, nullptr};
        const GgufTensor* ts[3] = {nullptr, nullptr, nullptr};
        char nm[64];
        for (int m = 0; m < 3; ++m) {
            std::snprintf(nm, sizeof nm, "blk.%d.%s", L, names[m]);
            ts[m] = E.shards.find(nm);
            shs[m] = E.shards.owner(nm);
            if (!ts[m]) { std::printf("  pool: L%d missing %s\n", L, nm); return false; }
        }
        for (int j = 0; j < kLocExp; ++j) {
            // §45.1: the plan decides BOTH the owner (global expert id) and the per-layer residency.
            const int e = (gx::ActiveSpec::kTP > 1)
                              ? (g_ep2.use_maxcut ? g_ep2.inv_map[r][(size_t)L * kLocExp + (size_t)j]
                                                  : (2 * j + r))
                              : j;
            const int iloc = ost_on ? oplan.init_loc[(size_t)L * kLocExp + (size_t)j] : 0;
            const bool res = ost_on ? (iloc >= 0) : (j < nres);
            const int sl = ost_on ? (res ? iloc : ~iloc) : (res ? j : j - nres);
            lh[(size_t)j] = res ? sl : ~sl;
            const int64_t stride = lstride[(size_t)L];
            const int64_t base = res ? (ost_on ? oplan.vram_off[(size_t)L]
                                               : (int64_t)nres * lroff[(size_t)L])
                                     : (ost_on ? oplan.host_off[(size_t)L]
                                               : (int64_t)nhost * lroff[(size_t)L]);
            const int64_t slot = base + (int64_t)sl * stride;
            uint8_t* dst = res ? ((uint8_t*)vram + slot) : ((uint8_t*)host + slot);
            int64_t off = 0;
            for (int m = 0; m < 3; ++m) {
                const int64_t rows = (m == 2) ? kEmbd : kFfn;
                const int64_t rb = (m == 0) ? bl.ex_rbg : ((m == 1) ? bl.ex_rbu : bl.ex_rbd);
                const int64_t nb = rows * rb;
                const uint8_t* src = shs[m]->base() + shs[m]->data_offset() + ts[m]->offset +
                                     (int64_t)e * nb;
                if (res) GXH(hipMemcpy(dst + off, src, (size_t)nb, hipMemcpyHostToDevice));
                else std::memcpy(dst + off, src, (size_t)nb);
                off += nb;
            }
            copied += stride;
        }
        LayerAddr& a = C.lay_h[(size_t)L];
        // Â§44.16 ROOT CAUSE: `loc[j]` is a PER-LAYER slot (resident j, host ~(j-nres)), but the
        // pool bases were the flat allocation start, so `tp2_ex_range` resolved every layer's
        // expert against LAYER 0's region -- L0 (the only layer Â§44.15's moe_ref check exercised)
        // was exact while L1+ mixed layer-0 experts into the routed sum, and the error compounded
        // layer by layer (moein 0.9946 -> 0.9910 -> 0.905 -> 0.743 ... -> 0.012, rs 2.6x small).
        // Fix: fold this layer's slice into the base pointer (no kernel change, no re-capture).
        a.ex_vram = (const void*)((const uint8_t*)vram +
                                  (ost_on ? oplan.vram_off[(size_t)L]
                                          : (int64_t)nres * lroff[(size_t)L]));
        a.ex_ovf = nullptr;
        // §45.2: with --cpu-moe-cold the host experts are reachable ONLY by the 7800X3D, so the
        // GPU must never resolve a host pointer here (ex_host = nullptr makes that a hard rule).
        a.ex_host = g_cpu_moe_cold
                        ? nullptr
                        : (const void*)((const uint8_t*)host_dev +
                                        (ost_on ? oplan.host_off[(size_t)L]
                                                : (int64_t)nhost * lroff[(size_t)L]));
        a.ex_map = (g_ep2.use_maxcut && g_pool[r].ex_map_dev)
                       ? (const uint16_t*)(g_pool[r].ex_map_dev + (size_t)L * gx::ost::kNExperts)
                       : nullptr;
        int* ldev = loc + (size_t)L * kLocExp;
        a.ex_loc = ldev;
        a.ex_miss = miss;
        a.ex_hits = hits + (size_t)L * kLocExp;
        a.ex_gb = bl.ex_gb; a.ex_ub = bl.ex_ub; a.ex_db = bl.ex_db;
        a.ex_rbg = bl.ex_rbg; a.ex_rbu = bl.ex_rbu; a.ex_rbd = bl.ex_rbd;
        a.ex_gt = bl.ex_gt; a.ex_ut = bl.ex_ut; a.ex_dt = bl.ex_dt;
        GXH(hipMemcpy(ldev, lh.data(), sizeof(int) * kLocExp, hipMemcpyHostToDevice));
    }
    (void)miss;
    // §45.2: wire the 7800X3D doorbell for this card.  The ring is pinned+mapped so the GPU can
    // publish with plain system-scope atomics; epoch_ctr / pending_ep live in DEVICE memory and are
    // zeroed exactly once here -- reset_state() must never clear them, or the GPU epoch would
    // restart behind workers that already advanced.
#if !defined(__HIP_DEVICE_COMPILE__)
    if (g_cpu_moe_cold) {
        PoolInfo& P = g_pool[r];
        if (!P.ring) {
            GXH(hipHostMalloc(&P.ring, sizeof(gx::cpumoe::CpuMoeRing),
                              hipHostMallocPortable | hipHostMallocMapped |
                                  hipHostMallocCoherent));
            std::memset((void*)P.ring, 0, sizeof(gx::cpumoe::CpuMoeRing));
            GXH(hipMalloc(&P.epoch_ctr, sizeof(unsigned int)));
            GXH(hipMemset(P.epoch_ctr, 0, sizeof(unsigned int)));
            GXH(hipMalloc(&P.pending_ep, sizeof(unsigned int)));
            GXH(hipMemset(P.pending_ep, 0, sizeof(unsigned int)));
            P.host_cpu = host_cpu;
            P.swap_pin = swap_pin;
        }
        C.P.cpu_moe.ring = nullptr;
        C.P.cpu_moe.epoch_ctr = P.epoch_ctr;
        C.P.cpu_moe.pending_ep = P.pending_ep;
        C.P.cpu_moe.timeout_us = 500000;   // 500 ms watchdog, same default as the header
        gx::cpumoe::CpuMoePool::CardCtx& cc = g_cpu_moe_pool.card[r];
        cc.ring = P.ring;
        cc.nlayers = nlayers;
        for (int L = 0; L < nlayers && L < gx::cpumoe::kMaxLayers; ++L) {
            const LayerBlob& bl = C.lay[(size_t)L];
            gx::cpumoe::LayerMeta& m = cc.lay[L];
            m.host_base = (const uint8_t*)host_cpu + (ost_on
                                                          ? oplan.host_off[(size_t)L]
                                                          : (int64_t)nhost * lroff[(size_t)L]);
            m.stride = lstride[(size_t)L];
            m.ex_gb = bl.ex_gb; m.ex_ub = bl.ex_ub; m.ex_db = bl.ex_db;
            m.ex_rbg = bl.ex_rbg; m.ex_rbu = bl.ex_rbu; m.ex_rbd = bl.ex_rbd;
            m.ex_gt = bl.ex_gt; m.ex_ut = bl.ex_ut; m.ex_dt = bl.ex_dt;
        }
        std::printf("  rank %d cpu-moe: plain CPU RAM %.2f GiB (0 B GPU-pinned), doorbell ring "
                    "mapped, swap bounce %lld B\n",
                    r, host_bytes / 1073741824.0, (long long)stride_max);
    }
#endif  // !__HIP_DEVICE_COMPILE__
    GXH(hipMemcpy(C.lay_dev, C.lay_h.data(), (size_t)gx::ActiveSpec::kLayers * sizeof(LayerAddr), hipMemcpyHostToDevice));
    // Â§44.16: hand the swapper everything it needs to exchange a resident expert with a
    // host-resident one without touching a single kernel: the two base pointers, the per-layer
    // stride/offset table, the location table, the touch counters and one staging buffer.
    {
        PoolInfo& P = g_pool[r];
        P.vram = vram;
        P.host = g_cpu_moe_cold ? nullptr : host_dev;   // §45.2: no mapped host pool in cpu mode
        P.host_cpu = g_cpu_moe_cold ? host_cpu : nullptr;
        P.swap_pin = g_cpu_moe_cold ? swap_pin : nullptr;
        P.loc = loc;
        P.hits = hits;
        P.miss = miss;
        P.nlayers = nlayers;
        P.dev = C.dev;
        P.nres = nres;
        P.nhost = nhost;
        P.stride_max = stride_max;
        // §45.1: per-layer geometry (uniform mode reproduces the old constants exactly)
        P.nres_total = 0;
        P.nhost_total = 0;
        for (int L = 0; L < nlayers && L < 64; ++L) {
            P.nres_l[L] = ost_on ? oplan.nres_l[L] : nres;
            P.nhost_l[L] = ost_on ? oplan.nhost_l[L] : nhost;
            P.host_pad_l[L] = (ost_on && g_cpu_moe_cold && gx::ActiveSpec::kEmbd > 2048 && P.nhost_l[L] > 0) ? 4 : 0;
            P.vram_off[L] = ost_on ? oplan.vram_off[L] : (int64_t)nres * lroff[(size_t)L];
            P.host_off[L] = ost_on ? oplan.host_off[L] : (int64_t)nhost * lroff[(size_t)L];
            P.nres_total += P.nres_l[L];
            P.nhost_total += P.nhost_l[L];
        }
#if !defined(__HIP_DEVICE_COMPILE__)
        uint64_t cm_mask = 0;
        for (int L = 0; L < nlayers && L < 64; ++L)
            if (P.nhost_l[L] > 0) cm_mask |= (1ull << L);
        C.P.cpu_moe_layer_mask = cm_mask;
        C.P.cpu_moe.ring = (g_cpu_moe_cold && P.nhost_total > 0) ? P.ring : nullptr;
#endif
        if (!P.hits_pin) {
            GXH(hipHostMalloc(&P.hits_pin, (size_t)gx::ActiveSpec::kLayers * kLocExp * sizeof(unsigned int),
                              hipHostMallocPortable | hipHostMallocMapped));
            GXH(hipHostMalloc(&P.loc_pin, (size_t)gx::ActiveSpec::kLayers * kLocExp * sizeof(int),
                              hipHostMallocPortable | hipHostMallocMapped));
            GXH(hipHostMalloc(&P.miss_pin, sizeof(int),
                              hipHostMallocPortable | hipHostMallocMapped));
        }
        for (int L = 0; L < nlayers && L < 64; ++L) {
            P.stride[L] = lstride[(size_t)L];
            P.off[L] = lroff[(size_t)L];
        }
        if (!P.stage && stride_max > 0) GXH(hipMalloc(&P.stage, (size_t)stride_max));
        P.score.assign((size_t)nlayers * kLocExp, 0.0);
        P.last.assign((size_t)nlayers * kLocExp, 0u);
    }
    const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    if (g_cpu_moe_cold)
        std::printf("  rank %d expert pool: %d/%d resident (%.1f %%), vram %.2f GiB, plain CPU RAM "
                    "%.2f GiB (0 B GPU-pinned), copied %.2f GiB in %.1f s, free %.2f GiB\n",
                    r, nres, (int)kLocExp, 100.0 * nres / kLocExp, vram_bytes / 1073741824.0,
                    host_bytes / 1073741824.0, copied / 1073741824.0, s, fr / 1073741824.0);
    else
        std::printf("  rank %d expert pool: %d/%d resident (%.1f %%), vram %.2f GiB, mapped host %.2f GiB,"
                    " copied %.2f GiB in %.1f s, free %.2f GiB\n",
                    r, nres, (int)kLocExp, 100.0 * nres / kLocExp, vram_bytes / 1073741824.0,
                    host_bytes / 1073741824.0, copied / 1073741824.0, s, fr / 1073741824.0);
    return true;
}

// ---------------------------------------------------------------- Â§44.16 expert telemetry
// Exact hit/miss accounting straight from the device counters: `hits[L][e]` counts touches of
// local expert e (resident or not) and `miss` counts the subset that had to be read over PCIe.
static unsigned long long pool_touch_total(int r) {
    PoolInfo& P = g_pool[r];
    if (!P.hits) return 0;
    const size_t n = (size_t)P.nlayers * kLocExp;
    // the caller has already selected this card's device; §45.1: pinned staging (never pageable)
    if (!P.hits_pin || hipMemcpy(P.hits_pin, P.hits, n * sizeof(unsigned int),
                                 hipMemcpyDeviceToHost) != hipSuccess)
        return 0;
    unsigned long long t = 0;
    for (size_t i = 0; i < n; ++i) t += P.hits_pin[i];
    return t;
}

static unsigned long long pool_miss_total(int r) {
    PoolInfo& P = g_pool[r];
    if (!P.miss) return 0;
    if (!P.miss_pin) return 0;
    if (hipMemcpy(P.miss_pin, P.miss, sizeof(int), hipMemcpyDeviceToHost) != hipSuccess) return 0;
    return (unsigned long long)*P.miss_pin;
}

// Print the delta since the previous call for one window of `ntok` decode tokens.
static void pool_window(Engine& E, const char* tag, int ntok) {
    if (!g_pool[0].vram && !g_pool[1].vram) return;
    for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
        if (!g_pool[r].vram) continue;
        GXH(hipSetDevice(E.c[r].dev));
        const unsigned long long t = pool_touch_total(r), m = pool_miss_total(r);
        const unsigned long long dt = t - g_pv_touch[r], dm = m - g_pv_miss[r];
        g_pv_touch[r] = t;
        g_pv_miss[r] = m;
        const double hr = dt ? 100.0 * (double)(dt - dm) / (double)dt : 100.0;
        std::printf("  [pool] %-14s gpu%d  touches %8llu  hits %8llu  misses %6llu  hit %5.1f %%  "
                    "%6.2f miss/tok  (%d tok, %d+%d/%d resident)\n",
                    tag, r, dt, dt - dm, dm, hr, ntok ? (double)dm / (double)ntok : 0.0, ntok,
                    g_pool[r].nres_total, g_pool[r].ovf_n_total,
                    g_pool[r].nlayers * (int)kLocExp);
    }
}

// Cumulative per-card telemetry for the whole run (one line per GPU), plus the CEILING of what any
// resident set of this size could achieve: sum of the (nres * nlayers) hottest per-layer counters.
static void pool_report(Engine& E, const char* tag) {
    pool_det_drain();
    if (!g_pool[0].vram && !g_pool[1].vram) return;
    std::printf("\n-- Â§44.16 expert pool telemetry (%s) --\n", tag);
    for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
        if (!g_pool[r].vram) continue;
        PoolInfo& P = g_pool[r];
        GXH(hipSetDevice(E.c[r].dev));
        const size_t n = (size_t)P.nlayers * kLocExp;
        GXH(hipMemcpy(P.hits_pin, P.hits, n * sizeof(unsigned int), hipMemcpyDeviceToHost));
        std::vector<unsigned int> h(P.hits_pin, P.hits_pin + n);
        unsigned long long t = 0;
        for (size_t i = 0; i < n; ++i) t += h[i];
        const unsigned long long m = pool_miss_total(r);
        const double hr = t ? 100.0 * (double)(t - m) / (double)t : 100.0;
        // CEILING for this pool geometry: every layer keeps its own nres hottest slots (the resident
        // set is per-layer, so a global sort would overstate it).
        unsigned long long best = 0;
        unsigned int mx = 0;
        std::vector<unsigned int> tmp(kLocExp);
        for (int L = 0; L < P.nlayers; ++L) {
            const size_t b = (size_t)L * kLocExp;
            std::copy(h.begin() + (ptrdiff_t)b, h.begin() + (ptrdiff_t)(b + kLocExp), tmp.begin());
            std::sort(tmp.begin(), tmp.end(), std::greater<unsigned int>());
            for (int i = 0; i < P.nres && i < kLocExp; ++i) best += tmp[(size_t)i];
            mx = std::max(mx, tmp.empty() ? 0u : tmp[0]);
        }
        std::printf("  gpu%d: resident %d+%d/%d, touches %llu, hits %llu, misses %llu, "
                    "hit rate %.2f %%, swaps %lld\n",
                    r, P.nres_total, P.ovf_n_total, P.nlayers * (int)kLocExp, t, t - m, m, hr, P.swaps);
        if (P.nres_total != P.nres)
            std::printf("        per-layer: %d..%d resident, %d..%d host-resident\n",
                        *std::min_element(P.nres_l, P.nres_l + P.nlayers),
                        *std::max_element(P.nres_l, P.nres_l + P.nlayers),
                        *std::min_element(P.nhost_l, P.nhost_l + P.nlayers),
                        *std::max_element(P.nhost_l, P.nhost_l + P.nlayers));
        std::printf("        ceiling %d/layer = %.2f %% (skew: %zu of %zu slots ever touched, "
                    "max slot %u touches)\n",
                    P.nres, t ? 100.0 * (double)best / (double)t : 0.0,
                    (size_t)std::count_if(h.begin(), h.end(), [](unsigned int v) { return v; }), n,
                    mx);
    }
    if (g_pool[0].det_steps > 0 || pool_det_adapt_on())
        std::printf("  det-adapt: %d step(s), swaps gpu0 %lld (ovf %lld + base %lld) gpu1 %lld (ovf %lld + base %lld), "
                    "overhead %.2f ms total (%.2f ms/step)\n",
                    g_pool[0].det_steps,
                    g_pool[0].det_swaps, g_pool[0].det_ovf_swaps, g_pool[0].det_base_swaps,
                    g_pool[1].det_swaps, g_pool[1].det_ovf_swaps, g_pool[1].det_base_swaps,
                    g_pool[0].det_ms,
                    g_pool[0].det_steps > 0 ? g_pool[0].det_ms / (double)g_pool[0].det_steps : 0.0);
    else if (g_adapt_every > 0)
        std::printf("  adapt: --adapt-every %d --adapt-swaps %d, %d step(s) on gpu0, "
                    "swap overhead %.2f ms total\n",
                    g_adapt_every, g_adapt_swaps, g_pool[0].steps, g_pool[0].swap_ms);
    else
        std::printf("  adapt: disabled (--adapt-every 0): fully static residency\n");
}

// ---------------------------------------------------------------- Â§44.16 adaptive swapper
// Design A resolves `ex_loc[j]` INSIDE the captured graph, so an exchange is pure data movement:
// VRAM -> staging -> host and host -> VRAM, then the two `loc[]` entries are rewritten.  Nothing
// is re-captured, no kernel changes, no re-encode.
static void pool_adapt(Engine& E, int step) {
    if (g_adapt_every <= 0 || g_adapt_swaps <= 0) return;
    if (step <= 0 || (step % g_adapt_every) != 0) return;
    const auto t0 = std::chrono::steady_clock::now();
    // Per-card budget: `g_adapt_swaps` exchanges on EACH GPU (g_adapt_swaps*2 per step overall).
    // A shared budget starved the second card whenever the step hint was constant (window-local step
    // counters made the old (step/g_adapt_every)&1 alternation stick to one card).
    static long long adapt_calls = 0;
    const int first = (int)(++adapt_calls & 1);   // rotate which card is served first
    int done = 0;
    for (int k = 0; k < gx::ActiveSpec::kTP; ++k) {
        int budget = g_adapt_swaps;
        const int r = (gx::ActiveSpec::kTP > 1) ? ((first + k) & 1) : 0;
        PoolInfo& P = g_pool[r];
        if (!P.vram || P.nhost_total <= 0 || !P.hits_pin || !P.loc_pin) continue;
        Card& C = E.c[r];
        GXH(hipSetDevice(C.dev));
        GXH(hipDeviceSynchronize());
        const size_t n = (size_t)P.nlayers * kLocExp;
        GXH(hipMemcpy(P.hits_pin, P.hits, n * sizeof(unsigned int), hipMemcpyDeviceToHost));
        GXH(hipMemcpy(P.loc_pin, P.loc, n * sizeof(int), hipMemcpyDeviceToHost));
        std::vector<unsigned int> h(P.hits_pin, P.hits_pin + n);
        std::vector<int> loc(P.loc_pin, P.loc_pin + n);
        for (size_t i = 0; i < n; ++i) {           // epoch -> decaying LFU score
            const unsigned int cur = h[i];
            P.score[i] = 0.5 * P.score[i] + (double)(cur - P.last[i]);
            P.last[i] = cur;
        }
        // Global gain ranking: the budget is small (32 exchanges per step), so it must go to the
        // 32 (host->resident) upgrades with the largest popularity gap across ALL 48 layers, not to
        // whatever layer happens to come first.
        struct Cand {
            double gain;
            int L, cold, hot, res_pos, host_pos;
        };
        std::vector<Cand> cands;
        for (int L = 0; L < P.nlayers; ++L) {
            const size_t base = (size_t)L * kLocExp;
            std::vector<int> resv, hostv;          // local expert ids
            for (int e = 0; e < kLocExp; ++e)
                ((loc[base + (size_t)e] >= 0) ? resv : hostv).push_back(e);
            if (resv.empty() || hostv.empty()) continue;
            std::sort(resv.begin(), resv.end(), [&](int a, int b) {
                return P.score[base + (size_t)a] < P.score[base + (size_t)b];
            });
            std::sort(hostv.begin(), hostv.end(), [&](int a, int b) {
                return P.score[base + (size_t)a] > P.score[base + (size_t)b];
            });
            const size_t m = std::min(resv.size(), hostv.size());
            for (size_t q = 0; q < m; ++q) {
                const double sc = P.score[base + (size_t)resv[q]];
                const double sh = P.score[base + (size_t)hostv[q]];
                if (sh <= sc) break;               // no gain left in this layer
                cands.push_back({sh - sc, L, resv[q], hostv[q], loc[base + (size_t)resv[q]],
                                 ~loc[base + (size_t)hostv[q]]});
            }
        }
        std::sort(cands.begin(), cands.end(),
                  [](const Cand& a, const Cand& b) { return a.gain > b.gain; });
        bool touched[64] = {false};
        for (size_t i = 0; i < cands.size() && budget > 0; ++i) {
            const Cand& c = cands[i];
            const int64_t stride = P.stride[c.L];
            const size_t base = (size_t)c.L * kLocExp;
            uint8_t* hb = P.host_mmap ? nullptr
                                      : ((uint8_t*)(P.host_cpu ? P.host_cpu : P.host) + P.host_off[c.L] +
                                         (int64_t)c.host_pos * stride);
            if (c.res_pos >= 256) {
                // §47.1 Wave D0 Backing-Copy Invariant: evicted overflow expert already lives intact
                // at host_cpu[old_hs] (or read-only GGUF mmap), so replacing it inside ovf_vram is a 1-way H2D copy (0 D2H).
                const int old_hs = (P.ovf_host_slot.size() > base + (size_t)c.cold)
                                       ? P.ovf_host_slot[base + (size_t)c.cold]
                                       : -1;
                if (old_hs < 0 || !C.lay_h[(size_t)c.L].ex_ovf) continue;
                uint8_t* vb = (uint8_t*)C.lay_h[(size_t)c.L].ex_ovf +
                              (int64_t)(c.res_pos - 256) * stride;
                if ((P.host_cpu || P.host_mmap) && P.swap_pin) {
                    uint8_t* sp = (uint8_t*)P.swap_pin;
                    if (P.host_mmap) pool_read_mmap_expert(P, c.L, pool_ge_of_local(r, c.L, c.hot), sp);
                    else std::memcpy(sp, hb, (size_t)stride);
                    GXH(hipMemcpyAsync(vb, sp, (size_t)stride, hipMemcpyHostToDevice, E.st[r]));
                    GXH(hipStreamSynchronize(E.st[r]));
                } else {
                    GXH(hipMemcpyAsync(vb, hb, (size_t)stride, hipMemcpyHostToDevice, E.st[r]));
                }
                loc[base + (size_t)c.hot] = c.res_pos;
                loc[base + (size_t)c.cold] = ~old_hs;
                P.ovf_host_slot[base + (size_t)c.hot] = c.host_pos;
                P.ovf_host_slot[base + (size_t)c.cold] = -1;
            } else {
                // §45.1: per-layer byte offsets (Ostinato varies the resident set per layer)
                uint8_t* vb = (uint8_t*)P.vram + P.vram_off[c.L] + (int64_t)c.res_pos * stride;
                if (P.host_mmap && P.swap_pin) {
                    // Stage 3A: read-only GGUF mmap -> 0 D2H writeback needed!
                    uint8_t* sp = (uint8_t*)P.swap_pin;
                    pool_read_mmap_expert(P, c.L, pool_ge_of_local(r, c.L, c.hot), sp);
                    GXH(hipMemcpyAsync(vb, sp, (size_t)stride, hipMemcpyHostToDevice, E.st[r]));
                    GXH(hipStreamSynchronize(E.st[r]));
                } else if (P.host_cpu && P.swap_pin) {
                    uint8_t* sp = (uint8_t*)P.swap_pin;
                    std::memcpy(sp, hb, (size_t)stride);                       // plain RAM -> pinned
                    GXH(hipMemcpyAsync(P.stage, vb, (size_t)stride, hipMemcpyDeviceToDevice, E.st[r]));
                    GXH(hipMemcpyAsync(vb, sp, (size_t)stride, hipMemcpyHostToDevice, E.st[r]));
                    GXH(hipStreamSynchronize(E.st[r]));
                    GXH(hipMemcpyAsync(sp, P.stage, (size_t)stride, hipMemcpyDeviceToHost, E.st[r]));
                    GXH(hipStreamSynchronize(E.st[r]));
                    std::memcpy(hb, sp, (size_t)stride);                       // pinned -> plain RAM
                } else {
                    GXH(hipMemcpyAsync(P.stage, vb, (size_t)stride, hipMemcpyDeviceToDevice, E.st[r]));
                    GXH(hipMemcpyAsync(vb, hb, (size_t)stride, hipMemcpyHostToDevice, E.st[r]));
                    GXH(hipMemcpyAsync(hb, P.stage, (size_t)stride, hipMemcpyDeviceToHost, E.st[r]));
                }
                loc[base + (size_t)c.hot] = c.res_pos;
                loc[base + (size_t)c.cold] = ~c.host_pos;
            }
            // the incoming expert keeps its popularity (so it is not evicted again next step);
            // the outgoing one starts from zero -- a swapped pair must not ping-pong.
            P.score[base + (size_t)c.hot] = P.score[base + (size_t)c.hot];
            P.score[base + (size_t)c.cold] = 0.0;
            touched[c.L] = true;
            ++done;
            --budget;
            ++P.swaps;
        }
        for (int L = 0; L < P.nlayers && L < 64; ++L)
            if (touched[L]) {
                std::memcpy(P.loc_pin + (size_t)L * kLocExp, loc.data() + (size_t)L * kLocExp,
                            sizeof(int) * kLocExp);
            }
        pool_sync_cpu_host_maps(r, P.loc_pin, P.nlayers);
        for (int L = 0; L < P.nlayers && L < 64; ++L)
            if (touched[L]) {
                GXH(hipMemcpyAsync(P.loc + (size_t)L * kLocExp,
                                   P.loc_pin + (size_t)L * kLocExp, sizeof(int) * kLocExp,
                                   hipMemcpyHostToDevice, E.st[r]));
            }
        GXH(hipStreamSynchronize(E.st[r]));
        ++P.steps;
    }
    if (done > 0) pool_sync_res_mask(E, g_pool[0].nlayers);
    const double ms =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() * 1000.0;
    g_pool[0].swap_ms += done ? ms : 0.0;   // both cards share every step, so track the total once
    std::printf("  [adapt] step %d: %d exchange(s) in %.3f ms (total swaps gpu0 %lld, gpu1 %lld)\n",
                step, done, ms, g_pool[0].swaps, g_pool[1].swaps);
}

// ---------------------------------------------------------------- §47.1 Wave D0 two-zone PfRun borrow
static inline bool d0_borrow_on() {
    static const bool on = [] {
        const char* e = std::getenv("GX_D0_BORROW");
        return (e == nullptr) || (std::atoi(e) != 0);
    }();
    return on;
}

static inline bool d0_promo_on() {
    static const bool on = [] {
        const char* e = std::getenv("GX_D0_PROMO");
        return (e == nullptr) || (std::atoi(e) != 0);
    }();
    return on;
}

static inline bool det_async_on() {
    static const bool on = [] {
        const char* e = std::getenv("GX_DET_ASYNC");
        return !(e && e[0] == '0');
    }();
    return on;
}

static inline int d0_base_swaps(int64_t stride_max = 0, int n_pf_tokens = 0) {
    (void)n_pf_tokens;
    const char* e = std::getenv("GX_D0_BASE_SWAPS");
    if (e && *e) {
        int r = std::atoi(e);
        return r < 0 ? 0 : r;
    }
    if constexpr (gx::ActiveSpec::kEmbd <= 2048) return 64;
    // §50.5 Wave 2d: Keep 0 prefill base-swaps when async det-adapt is ON — preserves hot Ostinato
    // assistant/reasoning base experts (proven +8.5 tok/s Arm B & +20 tok/s Arm A edit vs pf_hits swaps!).
    return det_async_on() ? 0 : ((stride_max > (3ll << 20)) ? 512 : 256);
}

static inline int d0_sync_ovf_cap(int n_pf_tokens) {
    const char* e = std::getenv("GX_D0_SYNC_OVF");
    if (e && *e) return std::atoi(e);
    if constexpr (gx::ActiveSpec::kEmbd <= 2048) return -1;
    if (!det_async_on()) return -1;
    // §50.5 Wave 2d: -1 = unlimited (<=8K prompts fill all ovf minus staging synchronously);
    // 0 = zero sync ovf copies on >8K prompts (all ovf slots stream asynchronously during decode, ~2 ms d0-borrow!).
    return (n_pf_tokens > 8192) ? 0 : -1;
}

static inline double d0_cal_prior_alpha(int64_t stride_max = 0) {
    const char* e = std::getenv("GX_D0_CAL_PRIOR");
    if (e && *e) {
        double a = std::atof(e);
        return a < 0.0 ? 0.0 : a;
    }
    if constexpr (gx::ActiveSpec::kEmbd <= 2048) return 4.0;
    // §50.5 Wave 2c: Lighter corpus prior on Arm B (0.65) unlocks prompt-specific base promotion (+4 pp hit)!
    return (stride_max > (3ll << 20)) ? 0.65 : 1.5;
}

static inline void pool_ensure_bounce4(PoolInfo& P) {
    if ((!P.host_cpu && !P.host_mmap) || !P.swap_pin || P.stride_max <= 0) return;
    auto alloc_one = [&](void*& ptr) {
        if (ptr) return;
        if (hipHostMalloc(&ptr, (size_t)P.stride_max,
                          hipHostMallocPortable | hipHostMallocMapped) != hipSuccess) {
            (void)hipGetLastError();
            ptr = nullptr;
        }
    };
    alloc_one(P.swap_pin2);
    alloc_one(P.swap_pin3);
    alloc_one(P.swap_pin4);
}

struct PoolBaseSwapOp {
    int L, cold, hot, res_pos, host_pos;
};

// §50.5 Lever 1: Pipelined 0-D2D base-zone swapper using 4 pinned bounce slots (in[2] + out[2]).
// Eliminates per-swap hipStreamSynchronize and P.stage D2D copy (~3x faster than serialized path).
static void pool_exec_base_swaps_pipelined(PoolInfo& P, hipStream_t st,
                                           const PoolBaseSwapOp* ops, int nops) {
    if (nops <= 0) return;
    if (P.host_mmap && P.swap_pin) {
        // Stage 3A: read-only GGUF mmap -> pure pipelined H2D (0 D2H, 0 P.stage)!
        void* pins[4] = {P.swap_pin, P.swap_pin2, P.swap_pin3, P.swap_pin4};
        int nslots = 0;
        for (int k = 0; k < 4; ++k) if (pins[k]) pins[nslots++] = pins[k];
        hipEvent_t ev[4] = {nullptr, nullptr, nullptr, nullptr};
        bool armed[4] = {false, false, false, false};
        for (int k = 0; k < nslots; ++k) GXH(hipEventCreateWithFlags(&ev[k], hipEventDisableTiming));
        for (int i = 0; i < nops; ++i) {
            const int sl = i % nslots;
            if (armed[sl]) GXH(hipEventSynchronize(ev[sl]));
            const PoolBaseSwapOp& c = ops[i];
            const int64_t stride = P.stride[c.L];
            uint8_t* vb = (uint8_t*)P.vram + P.vram_off[c.L] + (int64_t)c.res_pos * stride;
            pool_read_mmap_expert(P, c.L, pool_ge_of_local(P.rank, c.L, c.hot), pins[sl]);
            GXH(hipMemcpyAsync(vb, pins[sl], (size_t)stride, hipMemcpyHostToDevice, st));
            GXH(hipEventRecord(ev[sl], st));
            armed[sl] = true;
        }
        GXH(hipStreamSynchronize(st));
        for (int k = 0; k < nslots; ++k) if (ev[k]) GXH(hipEventDestroy(ev[k]));
        return;
    }
    uint8_t* hbase_all = (uint8_t*)(P.host_cpu ? P.host_cpu : P.host);
    const bool use_pipe4 = (P.host_cpu && P.swap_pin && P.swap_pin2 && P.swap_pin3 && P.swap_pin4);
    if (!use_pipe4) {
        for (int i = 0; i < nops; ++i) {
            const PoolBaseSwapOp& c = ops[i];
            const int64_t stride = P.stride[c.L];
            uint8_t* vb = (uint8_t*)P.vram + P.vram_off[c.L] + (int64_t)c.res_pos * stride;
            uint8_t* hb = hbase_all + P.host_off[c.L] + (int64_t)c.host_pos * stride;
            if (P.host_cpu && P.swap_pin) {
                uint8_t* sp = (uint8_t*)P.swap_pin;
                uint8_t* sp2 = P.swap_pin2 ? (uint8_t*)P.swap_pin2 : sp;
                std::memcpy(sp, hb, (size_t)stride);
                if (sp2 == sp) {
                    GXH(hipMemcpyAsync(P.stage, vb, (size_t)stride, hipMemcpyDeviceToDevice, st));
                    GXH(hipMemcpyAsync(vb, sp, (size_t)stride, hipMemcpyHostToDevice, st));
                    GXH(hipStreamSynchronize(st));
                    GXH(hipMemcpyAsync(sp, P.stage, (size_t)stride, hipMemcpyDeviceToHost, st));
                    GXH(hipStreamSynchronize(st));
                    std::memcpy(hb, sp, (size_t)stride);
                } else {
                    GXH(hipMemcpyAsync(sp2, vb, (size_t)stride, hipMemcpyDeviceToHost, st));
                    GXH(hipMemcpyAsync(vb, sp, (size_t)stride, hipMemcpyHostToDevice, st));
                    GXH(hipStreamSynchronize(st));
                    std::memcpy(hb, sp2, (size_t)stride);
                }
            } else {
                GXH(hipMemcpyAsync(P.stage, vb, (size_t)stride, hipMemcpyDeviceToDevice, st));
                GXH(hipMemcpyAsync(vb, hb, (size_t)stride, hipMemcpyHostToDevice, st));
                GXH(hipMemcpyAsync(hb, P.stage, (size_t)stride, hipMemcpyDeviceToHost, st));
            }
        }
        GXH(hipStreamSynchronize(st));
        return;
    }

    uint8_t* pin_in[2]  = {(uint8_t*)P.swap_pin,  (uint8_t*)P.swap_pin2};
    uint8_t* pin_out[2] = {(uint8_t*)P.swap_pin3, (uint8_t*)P.swap_pin4};
    hipEvent_t ev_d2h[2] = {nullptr, nullptr};
    hipEvent_t ev_h2d[2] = {nullptr, nullptr};
    uint8_t* pend_hb[2]  = {nullptr, nullptr};
    size_t   pend_sz[2]  = {0, 0};
    bool     pend_h2d[2] = {false, false};
    for (int k = 0; k < 2; ++k) {
        GXH(hipEventCreateWithFlags(&ev_d2h[k], hipEventDisableTiming));
        GXH(hipEventCreateWithFlags(&ev_h2d[k], hipEventDisableTiming));
    }
    for (int i = 0; i < nops; ++i) {
        const int sl = i & 1;
        if (pend_h2d[sl]) {
            GXH(hipEventSynchronize(ev_h2d[sl]));
            pend_h2d[sl] = false;
        }
        if (pend_hb[sl]) {
            std::memcpy(pend_hb[sl], pin_out[sl], pend_sz[sl]);
            pend_hb[sl] = nullptr;
        }
        const PoolBaseSwapOp& c = ops[i];
        const int64_t stride = P.stride[c.L];
        uint8_t* vb = (uint8_t*)P.vram + P.vram_off[c.L] + (int64_t)c.res_pos * stride;
        uint8_t* hb = hbase_all + P.host_off[c.L] + (int64_t)c.host_pos * stride;
        std::memcpy(pin_in[sl], hb, (size_t)stride);
        GXH(hipMemcpyAsync(pin_out[sl], vb, (size_t)stride, hipMemcpyDeviceToHost, st));
        GXH(hipEventRecord(ev_d2h[sl], st));
        GXH(hipMemcpyAsync(vb, pin_in[sl], (size_t)stride, hipMemcpyHostToDevice, st));
        GXH(hipEventRecord(ev_h2d[sl], st));
        pend_hb[sl]  = hb;
        pend_sz[sl]  = (size_t)stride;
        pend_h2d[sl] = true;
    }
    for (int sl = 0; sl < 2; ++sl) {
        if (pend_hb[sl]) {
            GXH(hipEventSynchronize(ev_d2h[sl]));
            std::memcpy(pend_hb[sl], pin_out[sl], pend_sz[sl]);
            pend_hb[sl] = nullptr;
        }
        if (pend_h2d[sl]) {
            GXH(hipEventSynchronize(ev_h2d[sl]));
            pend_h2d[sl] = false;
        }
        if (ev_d2h[sl]) GXH(hipEventDestroy(ev_d2h[sl]));
        if (ev_h2d[sl]) GXH(hipEventDestroy(ev_h2d[sl]));
    }
}

static void pool_ovf_release(Engine& E) {
    pool_det_drain();
    bool any = false;
    for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
        PoolInfo& P = g_pool[r];
        if (P.ovf_n_total == 0) continue;
        any = true;
        Card& C = E.c[r];
        GXH(hipSetDevice(C.dev));
        if (E.st[r]) GXH(hipStreamSynchronize(E.st[r]));
        const size_t n = (size_t)P.nlayers * kLocExp;
        if (P.loc && P.loc_pin) {
            GXH(hipMemcpy(P.loc_pin, P.loc, n * sizeof(int), hipMemcpyDeviceToHost));
            uint8_t* hbase_all = (uint8_t*)(P.host_cpu ? P.host_cpu : P.host);
            for (int L = 0; L < P.nlayers && L < 64; ++L) {
                const size_t base = (size_t)L * kLocExp;
                const int64_t stride = P.stride[L];
                uint8_t* vbase_L = (uint8_t*)P.vram + P.vram_off[L];
                uint8_t* obase_L = (uint8_t*)C.lay_h[(size_t)L].ex_ovf;
                uint8_t* hbase_L = hbase_all ? (hbase_all + P.host_off[L]) : nullptr;

                // 1) Free host backups owned by experts currently sitting in base VRAM (<256)
                for (int li = 0; li < kLocExp; ++li) {
                    const int lv = P.loc_pin[base + (size_t)li];
                    if (lv >= 0 && lv < 256 && base + (size_t)li < P.ovf_host_slot.size()) {
                        const int bhs = P.ovf_host_slot[base + (size_t)li];
                        if (bhs >= 0) {
                            P.free_host[L].push_back(bhs);
                            P.ovf_host_slot[base + (size_t)li] = -1;
                        }
                    }
                }
                // 2) Fill any base VRAM holes (<256) in free_vram[L] from ovf experts via fast D2D (or host H2D)
                std::vector<int> base_holes;
                for (int sv : P.free_vram[L]) if (sv >= 0 && sv < 256) base_holes.push_back(sv);
                for (int bslot : base_holes) {
                    int pick = -1;
                    for (int li = 0; li < kLocExp; ++li) {
                        if (P.loc_pin[base + (size_t)li] >= 256) { pick = li; break; }
                    }
                    if (pick >= 0 && obase_L) {
                        const int om = P.loc_pin[base + (size_t)pick] - 256;
                        GXH(hipMemcpyAsync(vbase_L + (int64_t)bslot * stride,
                                           obase_L + (int64_t)om * stride,
                                           (size_t)stride, hipMemcpyDeviceToDevice, E.st[r]));
                        P.loc_pin[base + (size_t)pick] = bslot;
                        if (base + (size_t)pick < P.ovf_host_slot.size() && P.ovf_host_slot[base + (size_t)pick] >= 0) {
                            P.free_host[L].push_back(P.ovf_host_slot[base + (size_t)pick]);
                            P.ovf_host_slot[base + (size_t)pick] = -1;
                        }
                    } else if (hbase_L || P.host_mmap) {
                        for (int li = 0; li < kLocExp; ++li) {
                            if (P.loc_pin[base + (size_t)li] < 0) { pick = li; break; }
                        }
                        if (pick >= 0) {
                            const int hs = ~P.loc_pin[base + (size_t)pick];
                            if (P.host_mmap && P.swap_pin) {
                                pool_read_mmap_expert(P, L, pool_ge_of_local(r, L, pick), P.swap_pin);
                                GXH(hipMemcpy(vbase_L + (int64_t)bslot * stride, P.swap_pin,
                                              (size_t)stride, hipMemcpyHostToDevice));
                            } else if (P.host_cpu && P.swap_pin) {
                                std::memcpy(P.swap_pin, hbase_L + (int64_t)hs * stride, (size_t)stride);
                                GXH(hipMemcpy(vbase_L + (int64_t)bslot * stride, P.swap_pin,
                                              (size_t)stride, hipMemcpyHostToDevice));
                            } else {
                                GXH(hipMemcpy(vbase_L + (int64_t)bslot * stride, hbase_L + (int64_t)hs * stride,
                                              (size_t)stride, hipMemcpyHostToDevice));
                            }
                            P.loc_pin[base + (size_t)pick] = bslot;
                            if (!P.host_mmap) P.free_host[L].push_back(hs);
                        }
                    }
                }
                if (!base_holes.empty()) GXH(hipStreamSynchronize(E.st[r]));

                // 3) Evict every remaining ovf expert (>=256) back to host (0 D2H in mmap mode or if backed)
                if (P.host_mmap) {
                    int next_hs = 0;
                    for (int li = 0; li < kLocExp; ++li) {
                        const int lv = P.loc_pin[base + (size_t)li];
                        if (lv >= 256 || lv < 0) {
                            P.loc_pin[base + (size_t)li] = ~(next_hs++);
                            if (base + (size_t)li < P.ovf_host_slot.size())
                                P.ovf_host_slot[base + (size_t)li] = -1;
                        }
                    }
                    if (next_hs != P.nhost_l[L]) {
                        std::fprintf(stderr, "!! pool_ovf_release(mmap): gpu%d L%d nhost mismatch %d != %d\n",
                                     r, L, next_hs, P.nhost_l[L]);
                        std::exit(3);
                    }
                } else {
                for (int li = 0; li < kLocExp; ++li) {
                    const int lv = P.loc_pin[base + (size_t)li];
                    if (lv >= 256) {
                        int hs = (base + (size_t)li < P.ovf_host_slot.size()) ? P.ovf_host_slot[base + (size_t)li] : -1;
                        if (hs < 0) {
                            if (P.free_host[L].empty() || !obase_L || !hbase_L) {
                                std::fprintf(stderr, "!! pool_ovf_release: gpu%d L%d li%d missing backing slot\n",
                                             r, L, li);
                                std::exit(3);
                            }
                            hs = P.free_host[L].back();
                            P.free_host[L].pop_back();
                            const int om = lv - 256;
                            if (P.host_cpu && P.swap_pin) {
                                GXH(hipMemcpy(P.swap_pin, obase_L + (int64_t)om * stride,
                                              (size_t)stride, hipMemcpyDeviceToHost));
                                std::memcpy(hbase_L + (int64_t)hs * stride, P.swap_pin, (size_t)stride);
                            } else {
                                GXH(hipMemcpy(hbase_L + (int64_t)hs * stride, obase_L + (int64_t)om * stride,
                                              (size_t)stride, hipMemcpyDeviceToHost));
                            }
                        }
                        P.loc_pin[base + (size_t)li] = ~hs;
                        P.ovf_host_slot[base + (size_t)li] = -1;
                    }
                }

                // 4) Compact any host expert sitting in pad slots [nhost_l..nhost_l+pad) into [0..nhost_l)
                // so prefill R.dma_buf[r] always sees exact dense contiguous [0..nhost_l-1]!
                if (P.host_pad_l[L] > 0 && hbase_L && P.nhost_l[L] > 0) {
                    const int nh = P.nhost_l[L];
                    std::vector<uint8_t> used_h((size_t)nh, 0u);
                    std::vector<int> overflow_li;
                    for (int li = 0; li < kLocExp; ++li) {
                        const int lv = P.loc_pin[base + (size_t)li];
                        if (lv < 0) {
                            const int hs = ~lv;
                            if (hs < nh) used_h[(size_t)hs] = 1u;
                            else overflow_li.push_back(li);
                        }
                    }
                    int dst_h = 0;
                    for (int li : overflow_li) {
                        while (dst_h < nh && used_h[(size_t)dst_h]) ++dst_h;
                        if (dst_h >= nh) {
                            std::fprintf(stderr, "!! pool_ovf_release: gpu%d L%d host compaction overflow\n", r, L);
                            std::exit(3);
                        }
                        const int src_h = ~P.loc_pin[base + (size_t)li];
                        std::memcpy(hbase_L + (int64_t)dst_h * stride, hbase_L + (int64_t)src_h * stride, (size_t)stride);
                        P.loc_pin[base + (size_t)li] = ~dst_h;
                        used_h[(size_t)dst_h] = 1u;
                        ++dst_h;
                    }
                }
                }  // !P.host_mmap
                P.free_vram[L].clear();
                P.free_host[L].clear();
                P.lay_ovf_snap[L] = nullptr;
            }
            cuda_moe_sync_loc_table(r, P.loc_pin, P.nlayers);
            GXH(hipMemcpy(P.loc, P.loc_pin, n * sizeof(int), hipMemcpyHostToDevice));
        }
        for (int L = 0; L < P.nlayers && L < 64; ++L) {
            C.lay_h[(size_t)L].ex_ovf = nullptr;
            P.ovf_n_l[L] = 0;
            P.ovf_off[L] = 0;
        }
        GXH(hipMemcpy(C.lay_dev, C.lay_h.data(),
                      (size_t)gx::ActiveSpec::kLayers * sizeof(LayerAddr), hipMemcpyHostToDevice));
        const int64_t rel_b = P.ovf_bytes;
        const int rel_n = P.ovf_n_total;
        P.ovf_vram = nullptr;
        P.ovf_bytes = 0;
        P.ovf_n_total = 0;
        prefill::pfch::pf_reclaim_zero(E, r);
        std::printf("  [d0-reclaim] gpu%d released %d ovf slots (%.1f MiB aliased PfRun, 0 hipFree)\n",
                    r, rel_n, (double)rel_b / 1048576.0);
    }
    if (any) pool_sync_res_mask(E, g_pool[0].nlayers);
}

// First-Fit Decreasing layer packer across permanently-allocated PfRun scratch segments.
// Every active layer L gets one contiguous, 256B-aligned slice inside one segment (0 hipMalloc).
static bool pool_pack_ovf_segs(int nlayers, const int* cnt_l, const int64_t* stride_l,
                               const prefill::pfch::PfBorrowSeg* segs, int nsegs,
                               void* lay_ptr[64]) {
    for (int L = 0; L < nlayers && L < 64; ++L) lay_ptr[L] = nullptr;
    std::vector<int> order;
    order.reserve((size_t)nlayers);
    for (int L = 0; L < nlayers && L < 64; ++L) {
        if (cnt_l[L] > 0) order.push_back(L);
    }
    std::sort(order.begin(), order.end(), [&](int a, int b) {
        const int64_t na = (int64_t)cnt_l[a] * stride_l[a];
        const int64_t nb = (int64_t)cnt_l[b] * stride_l[b];
        return (na != nb) ? (na > nb) : (a < b);
    });
    if (nsegs > 36) return false;
    size_t used[36] = {0};
    for (int L : order) {
        const size_t need = (size_t)(((int64_t)cnt_l[L] * stride_l[L] + 255LL) & ~255LL);
        bool placed = false;
        for (int k = 0; k < nsegs; ++k) {
            if (used[k] + need <= segs[k].bytes) {
                lay_ptr[L] = (uint8_t*)segs[k].ptr + used[k];
                used[k] += need;
                placed = true;
                break;
            }
        }
        if (!placed) return false;
    }
    return true;
}

// Populate the reclaimable Zone-1 overflow slots by aliasing permanently-allocated idle PfRun
// scratch buffers (0 hipMalloc, 0 hipFree, 100% deterministic capacity across --spec 0 & --spec 7).
static void pool_ovf_populate(Engine& E, bool use_pf_hits) {
    if (!d0_borrow_on()) return;
    if (!g_pool[0].vram && !g_pool[1].vram) return;
    if (g_pool[0].nhost_total <= 0 && g_pool[1].nhost_total <= 0) return;
    pool_ovf_release(E);

    const auto t0 = std::chrono::steady_clock::now();
    const bool promo_on = d0_promo_on();
    std::atomic<bool> any{false};
    char logs[2][256] = {{0}, {0}};

    auto do_rank = [&](int r) {
        PoolInfo& P = g_pool[r];
        if (!P.vram || P.nhost_total <= 0 || !P.loc || !P.loc_pin) return;
        const double cal_alpha = d0_cal_prior_alpha(P.stride_max);
        prefill::pfch::PfBorrowSeg segs[36];
        const int nsegs = prefill::pfch::pf_get_borrow_segs(r, segs, 36);
        if (nsegs <= 0) return;
        int64_t total_cap = 0;
        for (int k = 0; k < nsegs; ++k) total_cap += (int64_t)segs[k].bytes;
        if (total_cap < P.stride_max) return;

        Card& C = E.c[r];
        GXH(hipSetDevice(C.dev));
        if (E.st[r]) GXH(hipStreamSynchronize(E.st[r]));
        const size_t n = (size_t)P.nlayers * kLocExp;
        if (P.ovf_host_slot.size() != n) P.ovf_host_slot.assign(n, -1);
        pool_ensure_bounce4(P);

        GXH(hipMemcpy(P.loc_pin, P.loc, n * sizeof(int), hipMemcpyDeviceToHost));
        const uint32_t* pf_hits = (use_pf_hits && promo_on) ? prefill::pfch::pf_last_ecnt(r) : nullptr;
        const bool have_cal = (g_ost_cal.nlayers == P.nlayers && !g_ost_cal.hits.empty());

        auto cal_raw = [&](int L, int li) -> double {
            if (!have_cal) return 0.0;
            const size_t base = (size_t)L * kLocExp;
            const int e = (gx::ActiveSpec::kTP > 1)
                              ? (g_ep2.use_maxcut ? g_ep2.inv_map[r][base + (size_t)li] : (2 * li + r))
                              : li;
            if (e >= 0 && e < gx::ost::kNExperts)
                return (double)g_ost_cal.hits[(size_t)L * gx::ost::kNExperts + (size_t)e];
            return 0.0;
        };

        // Precompute per-layer mean calibration hits for Bayesian prior scaling
        double cal_mean[64] = {0.0};
        if (have_cal) {
            for (int L = 0; L < P.nlayers && L < 64; ++L) {
                double sum = 0.0;
                for (int li = 0; li < kLocExp; ++li) sum += cal_raw(L, li);
                cal_mean[L] = (sum > 0.0) ? (sum / (double)kLocExp) : 1.0;
            }
        }

        struct OvfCand {
            int in_cu;
            double pf_d;
            double sc_d;
            double cal_d;
            int L;
            int li;
            int host_slot;
        };
        const bool ovf_aware = cuda_moe_ovf_aware() && g_cuda_moe;
        std::vector<OvfCand> cands;
        cands.reserve((size_t)P.nhost_total);
        for (int L = 0; L < P.nlayers; ++L) {
            const double inv_s = 1.0 / (double)P.stride[L];
            const size_t base = (size_t)L * kLocExp;
            for (int li = 0; li < kLocExp; ++li) {
                const int lv = P.loc_pin[base + (size_t)li];
                if (lv >= 0) continue;
                int in_cu = 0;
#if !defined(__HIP_DEVICE_COMPILE__)
                if (ovf_aware && g_cu_moe_bridge.enabled() && L < gx::cpumoe::kMaxLayers &&
                    g_cpu_moe_pool.card[r].lay[L].cu_slot_by_exp[li] >= 0) {
                    in_cu = 1;
                }
#else
                (void)ovf_aware;
#endif
                const double ph = pf_hits ? (double)pf_hits[base + (size_t)li] * inv_s : 0.0;
                const double sd = (g_adapt_every > 0 && base + (size_t)li < P.score.size())
                                      ? P.score[base + (size_t)li] * inv_s
                                      : 0.0;
                const double cd = cal_raw(L, li) * inv_s;
                cands.push_back({in_cu, ph, sd, cd, L, li, ~lv});
            }
        }
        std::sort(cands.begin(), cands.end(), [](const OvfCand& a, const OvfCand& b) {
            if (a.in_cu != b.in_cu) return a.in_cu < b.in_cu;
            if (a.pf_d != b.pf_d) return a.pf_d > b.pf_d;
            if (a.sc_d != b.sc_d) return a.sc_d > b.sc_d;
            if (a.cal_d != b.cal_d) return a.cal_d > b.cal_d;
            return (a.L != b.L) ? (a.L < b.L) : (a.li < b.li);
        });

        // §50.5 Lever 1: Bin-aware FFD packing — when a layer hits a segment ceiling, continue
        // placing smaller layers into remaining 10-20 MiB segments instead of stopping early!
        std::vector<std::vector<std::pair<int, int>>> by_layer((size_t)P.nlayers);
        int cnt_l[64] = {0};
        bool layer_full[64] = {false};
        void* lay_ptr[64] = {nullptr};
        int64_t used = 0;
        int nsel = 0;
        int nsel_hit = 0;
        // Phase 1: fast optimistic fill up to total_cap, then check FFD
        std::vector<size_t> placed_idx;
        placed_idx.reserve(cands.size());
        size_t scan_pos = 0;
        for (; scan_pos < cands.size(); ++scan_pos) {
            const OvfCand& c = cands[scan_pos];
            if (cnt_l[c.L] >= 255) continue;
            if (used + P.stride[c.L] > total_cap) break;
            by_layer[(size_t)c.L].push_back({c.li, c.host_slot});
            ++cnt_l[c.L];
            used += P.stride[c.L];
            ++nsel;
            if (c.pf_d > 0.0) ++nsel_hit;
            placed_idx.push_back(scan_pos);
        }
        // Back off until FFD fits, marking the failing layers full
        while (nsel > 0 && !pool_pack_ovf_segs(P.nlayers, cnt_l, P.stride, segs, nsegs, lay_ptr)) {
            const size_t ci = placed_idx.back();
            placed_idx.pop_back();
            const OvfCand& c = cands[ci];
            by_layer[(size_t)c.L].pop_back();
            --cnt_l[c.L];
            used -= P.stride[c.L];
            --nsel;
            if (c.pf_d > 0.0) --nsel_hit;
            layer_full[c.L] = true;
            if (ci < scan_pos) scan_pos = ci;
        }
        // Phase 2: greedily top up any remaining 10-20 MiB bins with non-full layers
        if (nsel > 0) {
            for (size_t ci = scan_pos; ci < cands.size(); ++ci) {
                const OvfCand& c = cands[ci];
                if (layer_full[c.L] || cnt_l[c.L] >= 255) continue;
                if (used + P.stride[c.L] > total_cap) continue;
                ++cnt_l[c.L];
                void* try_ptr[64] = {nullptr};
                if (pool_pack_ovf_segs(P.nlayers, cnt_l, P.stride, segs, nsegs, try_ptr)) {
                    by_layer[(size_t)c.L].push_back({c.li, c.host_slot});
                    used += P.stride[c.L];
                    ++nsel;
                    if (c.pf_d > 0.0) ++nsel_hit;
                    std::memcpy(lay_ptr, try_ptr, sizeof(lay_ptr));
                } else {
                    --cnt_l[c.L];
                    layer_full[c.L] = true;
                }
            }
        }
        if (nsel <= 0 || used <= 0) return;

        P.ovf_vram = segs[0].ptr;  // non-null sentinel (aliased, never hipFree'd)
        P.ovf_bytes = (size_t)used;
        P.ovf_n_total = nsel;

        for (int L = 0; L < P.nlayers; ++L) {
            P.ovf_n_l[L] = cnt_l[L];
            P.ovf_off[L] = 0;
            C.lay_h[(size_t)L].ex_ovf = (cnt_l[L] > 0) ? lay_ptr[L] : nullptr;
            P.lay_ovf_snap[L] = (cnt_l[L] > 0) ? lay_ptr[L] : nullptr;
            P.free_vram[L].clear();
            P.free_host[L].clear();
            for (int p = 0; p < P.host_pad_l[L]; ++p) P.free_host[L].push_back(P.nhost_l[L] + p);
        }

        // §50.5 Wave 2c: Gate staging strictly on `use_pf_hits` so `pool_borrow_idle` (bt5/bt7/evict)
        // fills 100% of borrowed VRAM (0 empty slots!), and reserve minimal dynamic staging slots
        // (1/L Arm A, 2/L Arm B) that get pure-filled back to 100.0% VRAM occupancy during decode!
        const bool use_async_stage = use_pf_hits && det_async_on() && g_cpu_moe_cold &&
                                     (gx::ActiveSpec::kEmbd > 2048) &&
                                     (prefill::pfch::pf_get_dma_stream(r) != nullptr);
        int pf_ntok_est = 0;
        if (use_pf_hits && pf_hits) {
            uint64_t sum0 = 0;
            for (int li = 0; li < kLocExp; ++li) sum0 += pf_hits[(size_t)li];
            pf_ntok_est = (int)((sum0 * 2u) / (uint64_t)std::max(1, (int)gx::ActiveSpec::kTopK));
        }
        P.last_pf_ntok = pf_ntok_est;
        const int max_bswaps = (use_pf_hits && promo_on) ? d0_base_swaps(P.stride_max, pf_ntok_est) : 0;
        const int sync_cap = use_async_stage ? d0_sync_ovf_cap(pf_ntok_est) : -1;
        const bool is_arm_b = (P.stride_max > (3ll << 20));
        int fill_l[64] = {0};
        for (int L = 0; L < P.nlayers; ++L) {
            int f = cnt_l[L];
            if (use_async_stage && cnt_l[L] >= 2) {
                const int k_st = is_arm_b
                    ? ((cnt_l[L] >= 4) ? 2 : 1)
                    : ((cnt_l[L] >= 8) ? 3 : ((cnt_l[L] >= 4) ? 2 : 1));
                f = cnt_l[L] - k_st;
            }
            fill_l[L] = f;
        }
        if (sync_cap == 0) {
            for (int L = 0; L < P.nlayers; ++L) fill_l[L] = 0;
        } else if (sync_cap > 0) {
            // Rank top sync_cap entries globally across layers by pf_d (already sorted in cands!)
            int tot_f = 0;
            for (int L = 0; L < P.nlayers; ++L) tot_f += fill_l[L];
            if (tot_f > sync_cap) {
                int cap_l[64] = {0};
                int took_c = 0;
                for (size_t ci = 0; ci < cands.size() && took_c < sync_cap; ++ci) {
                    const int L = cands[ci].L;
                    if (cap_l[L] < fill_l[L]) { ++cap_l[L]; ++took_c; }
                }
                for (int L = 0; L < P.nlayers; ++L) fill_l[L] = cap_l[L];
            }
        }
        for (int L = 0; L < P.nlayers; ++L) {
            for (int m = fill_l[L]; m < cnt_l[L]; ++m) P.free_vram[L].push_back(256 + m);
        }

        // Stream selected experts into aliased PfRun segments (4-slot pipelined pinned bounce)
        void* pins[4] = {P.swap_pin, P.swap_pin2, P.swap_pin3, P.swap_pin4};
        const bool use_bounce = (P.host_cpu != nullptr) || P.host_mmap;
        int nslots = 0;
        if (use_bounce) {
            for (int k = 0; k < 4; ++k) if (pins[k]) pins[nslots++] = pins[k];
        }
        hipEvent_t pev[4] = {nullptr, nullptr, nullptr, nullptr};
        bool pev_armed[4] = {false, false, false, false};
        if (use_bounce && nslots > 0) {
            for (int k = 0; k < nslots; ++k)
                GXH(hipEventCreateWithFlags(&pev[k], hipEventDisableTiming));
        }
        int copy_idx = 0;
        const uint8_t* hbase_all = (const uint8_t*)(P.host_cpu ? P.host_cpu : P.host);
        for (int L = 0; L < P.nlayers; ++L) {
            const int64_t stride = P.stride[L];
            const size_t base = (size_t)L * kLocExp;
            const auto& vec = by_layer[(size_t)L];
            uint8_t* lbase = (uint8_t*)C.lay_h[(size_t)L].ex_ovf;
            const int nfill = std::min((int)vec.size(), fill_l[L]);
            for (int m = 0; m < nfill; ++m) {
                const int li = vec[(size_t)m].first;
                const int hs = vec[(size_t)m].second;
                uint8_t* dst = lbase + (int64_t)m * stride;
                if (use_bounce && nslots > 0) {
                    const int sl = copy_idx % nslots;
                    if (pev_armed[sl]) GXH(hipEventSynchronize(pev[sl]));
                    if (P.host_mmap) {
                        pool_read_mmap_expert(P, L, pool_ge_of_local(r, L, li), pins[sl]);
                    } else {
                        const uint8_t* src = hbase_all + P.host_off[L] + (int64_t)hs * stride;
                        std::memcpy(pins[sl], src, (size_t)stride);
                    }
                    GXH(hipMemcpyAsync(dst, pins[sl], (size_t)stride, hipMemcpyHostToDevice, E.st[r]));
                    GXH(hipEventRecord(pev[sl], E.st[r]));
                    pev_armed[sl] = true;
                    ++copy_idx;
                } else {
                    const uint8_t* src = hbase_all + P.host_off[L] + (int64_t)hs * stride;
                    GXH(hipMemcpyAsync(dst, src, (size_t)stride, hipMemcpyHostToDevice, E.st[r]));
                }
                P.ovf_host_slot[base + (size_t)li] = hs;
                P.loc_pin[base + (size_t)li] = 256 + m;
            }
        }
        GXH(hipStreamSynchronize(E.st[r]));
        for (int k = 0; k < nslots; ++k) {
            if (pev[k]) GXH(hipEventDestroy(pev[k]));
        }

        // §50.5 Lever 1: Calibration-weighted Bayesian post-prefill base promotion + pipelined swapper.
        // Protects corpus-hot Ostinato base experts (evicts lowest Bayesian score & highest li first!)
        // and requires genuine prompt activity (pf_hits >= min_pf) + clear gain margin.
        int bswaps_done = 0;
        if (max_bswaps > 0 && pf_hits) {
            const uint32_t min_pf = (gx::ActiveSpec::kEmbd > 2048) ? (is_arm_b ? 2u : 4u) : 1u;
            struct BaseSwap {
                double gain;
                int L, cold, hot, res_pos, host_pos;
            };
            std::vector<BaseSwap> bcands;
            for (int L = 0; L < P.nlayers; ++L) {
                const size_t base = (size_t)L * kLocExp;
                const double inv_cm = (have_cal && cal_mean[L] > 0.0) ? (cal_alpha / cal_mean[L]) : 0.0;
                auto bscore = [&](int li) -> double {
                    return (double)pf_hits[base + (size_t)li] + cal_raw(L, li) * inv_cm;
                };
                std::vector<int> bres, bhost;
                for (int li = 0; li < kLocExp; ++li) {
                    const int lv = P.loc_pin[base + (size_t)li];
                    if (lv >= 0 && lv < 256) bres.push_back(li);
                    else if (lv < 0 && pf_hits[base + (size_t)li] >= min_pf) bhost.push_back(li);
                }
                if (bres.empty() || bhost.empty()) continue;
                // Evict lowest Bayesian score first; tie-break by li DESCENDING (Ostinato coldest!)
                std::sort(bres.begin(), bres.end(), [&](int a, int b) {
                    const double sa = bscore(a), sb = bscore(b);
                    if (sa != sb) return sa < sb;
                    return a > b;
                });
                // Promote highest Bayesian score first; tie-break by li ASCENDING
                std::sort(bhost.begin(), bhost.end(), [&](int a, int b) {
                    const double sa = bscore(a), sb = bscore(b);
                    if (sa != sb) return sa > sb;
                    return a < b;
                });
                const size_t mm = std::min(bres.size(), bhost.size());
                for (size_t q = 0; q < mm; ++q) {
                    const double sc = bscore(bres[q]);
                    const double sh = bscore(bhost[q]);
                    if (sh <= sc * (is_arm_b ? 1.10 : 1.25) + (is_arm_b ? 0.5 : 1.0)) break;
                    bcands.push_back({sh - sc, L, bres[q], bhost[q],
                                      P.loc_pin[base + (size_t)bres[q]],
                                      ~P.loc_pin[base + (size_t)bhost[q]]});
                }
            }
            std::sort(bcands.begin(), bcands.end(), [](const BaseSwap& a, const BaseSwap& b) {
                if (a.gain != b.gain) return a.gain > b.gain;
                if (a.L != b.L) return a.L < b.L;
                return a.hot < b.hot;
            });
            const int todo = std::min((int)bcands.size(), max_bswaps);
            if (todo > 0) {
                std::vector<PoolBaseSwapOp> ops((size_t)todo);
                for (int i = 0; i < todo; ++i) {
                    const BaseSwap& c = bcands[(size_t)i];
                    ops[(size_t)i] = {c.L, c.cold, c.hot, c.res_pos, c.host_pos};
                }
                pool_exec_base_swaps_pipelined(P, E.st[r], ops.data(), todo);
                for (int i = 0; i < todo; ++i) {
                    const BaseSwap& c = bcands[(size_t)i];
                    const size_t base = (size_t)c.L * kLocExp;
                    P.loc_pin[base + (size_t)c.hot] = c.res_pos;
                    P.loc_pin[base + (size_t)c.cold] = ~c.host_pos;
                }
                bswaps_done = todo;
            }
        }

        // §50.5 Wave 2d: Pure-live det_score on <=8K (0.0 initial score + tiny <=0.15 cal tie-breaker
        // so live decode comm_hits IMMEDIATELY evict 0-hit resident experts without stale pf_hits blocking!).
        // On >8K (sync_cap==0), seed gently from pf_hits purely to rank initial async ovf pure-fills.
        if (P.det_score.size() != n) P.det_score.assign(n, 0.0);
        if (P.cal_prior_w.size() != n) P.cal_prior_w.assign(n, 0.0);
        const bool seed_pf_for_ovf = (sync_cap >= 0);
        for (int L = 0; L < P.nlayers; ++L) {
            const size_t base = (size_t)L * kLocExp;
            const double inv_cm = (have_cal && cal_mean[L] > 0.0) ? (1.0 / cal_mean[L]) : 0.0;
            for (int li = 0; li < kLocExp; ++li) {
                const double cv_norm = cal_raw(L, li) * inv_cm;
                P.cal_prior_w[base + (size_t)li] = std::min(0.15, 0.04 * cv_norm);
                if (seed_pf_for_ovf && pf_hits) {
                    const double pfv = 0.02 * (double)pf_hits[base + (size_t)li];
                    P.det_score[base + (size_t)li] = std::min(0.45, pfv);
                } else {
                    P.det_score[base + (size_t)li] = 0.0;
                }
            }
        }
        P.det_score_seeded = true;

        if (pf_hits) {
            for (size_t i = 0; i < n && i < P.score.size(); ++i) {
                if (pf_hits[i] > 0) P.score[i] = std::max(P.score[i], 0.5 * (double)pf_hits[i]);
            }
        }
        cuda_moe_sync_loc_table(r, P.loc_pin, P.nlayers);
        GXH(hipMemcpy(P.loc, P.loc_pin, n * sizeof(int), hipMemcpyHostToDevice));
        GXH(hipMemcpy(C.lay_dev, C.lay_h.data(),
                      (size_t)gx::ActiveSpec::kLayers * sizeof(LayerAddr), hipMemcpyHostToDevice));
        any.store(true, std::memory_order_relaxed);
        size_t fr2 = 0, tot2 = 0;
        GXH(hipMemGetInfo(&fr2, &tot2));
        const double ms_el =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        int mn_o = 256, mx_o = 0;
        for (int L = 0; L < P.nlayers; ++L) {
            if (P.ovf_n_l[L] < mn_o) mn_o = P.ovf_n_l[L];
            if (P.ovf_n_l[L] > mx_o) mx_o = P.ovf_n_l[L];
        }
        std::snprintf(logs[r], sizeof(logs[r]),
                      "  [d0-borrow] gpu%d (%s): +%.1f MiB (+%d ovf [%d..%d/L], %d pf-hit, %d base-swaps) "
                      "-> %d/%d res (%.1f%%), free %.1f MiB in %.1f ms\n",
                      r, use_pf_hits ? "post-pf" : "idle", (double)used / 1048576.0, nsel, mn_o, mx_o,
                      nsel_hit, bswaps_done, P.nres_total + nsel, P.nlayers * (int)kLocExp,
                      100.0 * (double)(P.nres_total + nsel) / (double)(P.nlayers * kLocExp),
                      (double)fr2 / 1048576.0, ms_el);
    };
    if constexpr (gx::ActiveSpec::kTP > 1) {
        std::thread t1([&]() { do_rank(1); });
        do_rank(0);
        t1.join();
    } else {
        do_rank(0);
    }
    for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
        if (logs[r][0]) std::fputs(logs[r], stdout);
    }
    if (any.load(std::memory_order_relaxed)) pool_sync_res_mask_from_pin(E, g_pool[0].nlayers);
}

// ---------------------------------------------------------------- §50.5 Lever 1: Deterministic Live Adaptation
// 100%-DIFF=0 between s0 greedy and speculative s7 (DFlash-2 / MTP):
//   - Counts ONLY committed-token expert hits captured in CpuMoeRing::tok_li[0..a-1][L] (0 rejected hits!)
//   - Triggers at exact committed forward-pass boundaries (s7 caps T <= next_b - dec_fwd before boundary)
//   - Fast dual-card concurrent 1-way ovf replacement + pipelined 0-D2D base swap + zero-D2H res_mask refresh
static void pool_reset_stats(Engine& E) {
    for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
        PoolInfo& P = g_pool[r];
        if (!P.hits && !P.miss) continue;
        GXH(hipSetDevice(E.c[r].dev));
        if (P.hits && P.nlayers > 0)
            GXH(hipMemsetAsync(P.hits, 0, (size_t)P.nlayers * kLocExp * sizeof(unsigned int), E.st[r]));
        if (P.miss)
            GXH(hipMemsetAsync(P.miss, 0, sizeof(int), E.st[r]));
    }
    for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
        if (!g_pool[r].hits && !g_pool[r].miss) continue;
        GXH(hipSetDevice(E.c[r].dev));
        GXH(hipStreamSynchronize(E.st[r]));
    }
}

static bool pool_det_adapt_on() {
    if constexpr (gx::ActiveSpec::kEmbd <= 2048) return false;   // 35B TP=2 is 100% VRAM; TP=1 is 99% ovf
    if (!g_cpu_moe_cold) return false;
    if (g_pool[0].nhost_total <= 0 && g_pool[1].nhost_total <= 0) return false;
    if (g_adapt_every_set && g_adapt_every == 0) return false;   // honor explicit CLI --adapt-every 0
    static const int env_mode = [] {
        const char* e = std::getenv("GX_DET_ADAPT");
        if (!e || !*e) return -1;
        return (e[0] == '0') ? 0 : 1;
    }();
    if (env_mode >= 0) return env_mode != 0;
    // §50.5 Wave 2b: With zero-stall async pre-staging ON (~0.06 ms/step), enable on BOTH Arm A & Arm B!
    if (det_async_on()) return true;
    const PoolInfo& P0 = g_pool[0];
    const int tot = P0.nlayers * kLocExp;
    if (tot > 0) {
        const int res = tot - P0.nhost_total + P0.ovf_n_total;
        if (res * 100 >= tot * 80) return false;
    }
    return true;
}

static bool pool_is_high_res() {
    const PoolInfo& P0 = g_pool[0];
    const int tot = P0.nlayers * kLocExp;
    if (tot <= 0) return false;
    const int res = tot - P0.nhost_total + P0.ovf_n_total;
    return (res * 100 >= tot * 80);
}

static void pool_det_drain() {
    for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
        PoolInfo& P = g_pool[r];
        if (P.det_in_flight) {
            if (P.det_thread.joinable()) P.det_thread.join();
            P.det_in_flight = false;
        }
        if (!P.det_pending.empty()) {
            for (const auto& op : P.det_pending) {
                P.free_vram[op.L].push_back(op.dst_vram);
                if (op.need_d2h && !P.host_mmap) P.free_host[op.L].push_back(op.dst_hs);
            }
            P.det_pending.clear();
        }
    }
}

static void pool_det_kick_async_rank(int r, int budget_per_card, bool initial_pf_only, int k_keep_max) {
    PoolInfo& P = g_pool[r];
    if (P.det_in_flight || !P.det_pending.empty()) return;
    if (!P.vram || P.nhost_total <= 0 || !P.loc_pin || P.dev < 0) return;
    hipStream_t dma_st = prefill::pfch::pf_get_dma_stream(r);
    if (!dma_st) return;
    const size_t n = (size_t)P.nlayers * kLocExp;
    if (P.det_score.size() != n) P.det_score.assign(n, 0.0);
    if (P.comm_hits.size() != n) P.comm_hits.assign(n, 0u);
    if (P.cal_prior_w.size() != n) P.cal_prior_w.assign(n, 0.0);

    struct AsyncCand {
        double prio;
        double gain;
        int L, cold, hot, cold_vram, hot_hs;
        bool is_pure_fill;
        bool need_d2h;
    };
    std::vector<AsyncCand> cands;
    cands.reserve(512);
    for (int L = 0; L < P.nlayers && L < 64; ++L) {
        if (P.nhost_l[L] <= 0 || P.free_vram[L].empty()) continue;
        const size_t base = (size_t)L * kLocExp;
        const bool is_arm_b = (P.stride_max > (3ll << 20));
        const int max_k_l = is_arm_b
            ? ((P.ovf_n_l[L] >= 4) ? 2 : (P.ovf_n_l[L] >= 2 ? 1 : 0))
            : ((P.ovf_n_l[L] >= 8) ? 3 : ((P.ovf_n_l[L] >= 4) ? 2 : (P.ovf_n_l[L] >= 2 ? 1 : 0)));
        const int k_keep = std::min(k_keep_max, max_k_l);
        const int extra_free = std::max(0, (int)P.free_vram[L].size() - k_keep);
        std::vector<int> hostv, resv;
        for (int li = 0; li < kLocExp; ++li) {
            const int lv = P.loc_pin[base + (size_t)li];
            const double sc = P.det_score[base + (size_t)li];
            if (lv >= 0) {
                resv.push_back(li);
            } else {
                if (extra_free > 0) {
                    hostv.push_back(li);
                } else if (initial_pf_only) {
                    if (sc >= 0.10) hostv.push_back(li);
                } else {
                    if (P.comm_hits[base + (size_t)li] >= 1u && sc >= (is_arm_b ? 0.30 : 0.40))
                        hostv.push_back(li);
                }
            }
        }
        if (hostv.empty()) continue;
        std::sort(hostv.begin(), hostv.end(), [&](int a, int b) {
            const double sa = P.det_score[base + (size_t)a];
            const double sb = P.det_score[base + (size_t)b];
            if (sa != sb) return sa > sb;
            const double ca = P.cal_prior_w[base + (size_t)a];
            const double cb = P.cal_prior_w[base + (size_t)b];
            if (ca != cb) return ca > cb;
            return a < b;
        });
        size_t h_idx = 0;
        // 1) Pure zero-eviction promotions into surplus free_vram slots (guarantees 100.0% VRAM occupancy!)
        for (int ef = 0; ef < extra_free && h_idx < hostv.size(); ++ef, ++h_idx) {
            const int hot = hostv[h_idx];
            const double sh = P.det_score[base + (size_t)hot];
            cands.push_back({sh * 4.0 + 10.0, sh, L, -1, hot, -1, ~P.loc_pin[base + (size_t)hot], true, false});
        }
        // 2) Evicting replacements (1-way backed ovf preferred, plus cal-protected cold base swaps!)
        if (h_idx < hostv.size() && !resv.empty() && ((int)P.free_vram[L].size() - extra_free) > 0) {
            std::sort(resv.begin(), resv.end(), [&](int a, int b) {
                const bool ba = (base + (size_t)a < P.ovf_host_slot.size() && P.ovf_host_slot[base + (size_t)a] >= 0);
                const bool bb = (base + (size_t)b < P.ovf_host_slot.size() && P.ovf_host_slot[base + (size_t)b] >= 0);
                const double sa = P.det_score[base + (size_t)a] + (ba ? -0.15 : P.cal_prior_w[base + (size_t)a]);
                const double sb = P.det_score[base + (size_t)b] + (bb ? -0.15 : P.cal_prior_w[base + (size_t)b]);
                if (sa != sb) return sa < sb;
                if (ba != bb) return ba;
                return a > b;
            });
            const int lim_swap = std::min((int)P.free_vram[L].size() - extra_free,
                                          std::min((int)resv.size(), (int)(hostv.size() - h_idx)));
            for (int q = 0; q < lim_swap; ++q) {
                const int cold = resv[(size_t)q];
                const int hot  = hostv[h_idx + (size_t)q];
                if (!initial_pf_only && P.comm_hits[base + (size_t)hot] < 1u) continue;
                const bool has_bk = (base + (size_t)cold < P.ovf_host_slot.size() &&
                                     P.ovf_host_slot[base + (size_t)cold] >= 0);
                const double sc = P.det_score[base + (size_t)cold] + (has_bk ? 0.0 : P.cal_prior_w[base + (size_t)cold]);
                const double sh = P.det_score[base + (size_t)hot];
                const double gain = sh - sc;
                const double thr = initial_pf_only ? 0.10 : (is_arm_b ? 0.15 : 0.25);
                if (gain <= thr) break;
                const double prio = has_bk ? (gain * 1.3) : gain;
                cands.push_back({prio, gain, L, cold, hot, P.loc_pin[base + (size_t)cold],
                                 ~P.loc_pin[base + (size_t)hot], false, !has_bk});
            }
        }
    }
    if (cands.empty()) return;
    std::sort(cands.begin(), cands.end(), [](const AsyncCand& a, const AsyncCand& b) {
        if (a.prio != b.prio) return a.prio > b.prio;
        if (a.gain != b.gain) return a.gain > b.gain;
        if (a.L != b.L) return a.L < b.L;
        return a.hot < b.hot;
    });

    int took = 0;
    for (const auto& c : cands) {
        if (took >= budget_per_card) break;
        if (P.free_vram[c.L].empty()) continue;
        int dst_hs = -1;
        if (!c.is_pure_fill) {
            if (!c.need_d2h) {
                dst_hs = P.ovf_host_slot[(size_t)c.L * kLocExp + (size_t)c.cold];
                if (dst_hs < 0) continue;
            } else if (P.host_mmap) {
                // Stage 3A: read-only GGUF mmap needs 0 D2H & 0 host_pad_l; cold reuses vacated hot_hs!
                dst_hs = c.hot_hs;
            } else {
                if (P.free_host[c.L].empty()) continue;
                dst_hs = P.free_host[c.L].back();
                P.free_host[c.L].pop_back();
            }
        }
        const int dst_vram = P.free_vram[c.L].back();
        P.free_vram[c.L].pop_back();
        P.det_pending.push_back({c.L, c.cold, c.hot, c.cold_vram, dst_vram, c.hot_hs, dst_hs, c.need_d2h});
        ++took;
    }
    if (P.det_pending.empty()) return;

    GXH(hipSetDevice(P.dev));
    pool_ensure_bounce4(P);
    for (int k = 0; k < 4; ++k) {
        if (!P.swap_ev[k]) GXH(hipEventCreateWithFlags(&P.swap_ev[k], hipEventDisableTiming));
    }
    P.det_in_flight = true;
    P.det_thread = std::thread([r, dma_st]() {
        gx::pin_aux_thread_if_isolated();
        PoolInfo& Pr = g_pool[r];
        (void)hipSetDevice(Pr.dev);
        void* pins[4] = {Pr.swap_pin, Pr.swap_pin2, Pr.swap_pin3, Pr.swap_pin4};
        const bool use_bounce = (Pr.host_cpu != nullptr) || Pr.host_mmap;
        int nslots = 0;
        if (use_bounce) {
            for (int k = 0; k < 4; ++k) if (pins[k]) pins[nslots++] = pins[k];
        }
        bool ev_armed[4] = {false, false, false, false};
        int cidx = 0;
        uint8_t* hbase_all = (uint8_t*)(Pr.host_cpu ? Pr.host_cpu : Pr.host);
        auto vram_ptr = [&](int L, int slot) -> uint8_t* {
            const int64_t st = Pr.stride[L];
            if (slot >= 256) return (uint8_t*)Pr.lay_ovf_snap[L] + (int64_t)(slot - 256) * st;
            return (uint8_t*)Pr.vram + Pr.vram_off[L] + (int64_t)slot * st;
        };
        // Phase A: Pipelined H2D of all hot experts into currently-unused dst_vram slots
        for (const auto& op : Pr.det_pending) {
            const int64_t st = Pr.stride[op.L];
            uint8_t* vdst = vram_ptr(op.L, op.dst_vram);
            if (use_bounce && nslots > 0) {
                const int sl = cidx % nslots;
                if (ev_armed[sl]) (void)hipEventSynchronize(Pr.swap_ev[sl]);
                if (Pr.host_mmap) {
                    pool_read_mmap_expert(Pr, op.L, pool_ge_of_local(r, op.L, op.hot), pins[sl]);
                } else {
                    const uint8_t* hsrc = hbase_all + Pr.host_off[op.L] + (int64_t)op.hot_hs * st;
                    std::memcpy(pins[sl], hsrc, (size_t)st);
                }
                (void)hipMemcpyAsync(vdst, pins[sl], (size_t)st, hipMemcpyHostToDevice, dma_st);
                (void)hipEventRecord(Pr.swap_ev[sl], dma_st);
                ev_armed[sl] = true;
                ++cidx;
            } else {
                const uint8_t* hsrc = hbase_all + Pr.host_off[op.L] + (int64_t)op.hot_hs * st;
                (void)hipMemcpyAsync(vdst, hsrc, (size_t)st, hipMemcpyHostToDevice, dma_st);
            }
        }
        // Phase B: Pipelined D2H of virgin base cold experts (0 D2H in Stage 3A read-only mmap mode!)
        std::vector<int> d2h_idx;
        if (!Pr.host_mmap) {
            d2h_idx.reserve(Pr.det_pending.size());
            for (int i = 0; i < (int)Pr.det_pending.size(); ++i) {
                if (Pr.det_pending[(size_t)i].need_d2h) d2h_idx.push_back(i);
            }
        }
        if (!d2h_idx.empty()) {
            if (Pr.host_cpu && nslots > 0) {
                const int nq = (int)d2h_idx.size();
                int slot_op[4] = {-1, -1, -1, -1};
                for (int i = 0; i < nq; ++i) {
                    const int sl = i % nslots;
                    if (ev_armed[sl]) {
                        (void)hipEventSynchronize(Pr.swap_ev[sl]);
                        ev_armed[sl] = false;
                        if (slot_op[sl] >= 0) {
                            const auto& prev = Pr.det_pending[(size_t)slot_op[sl]];
                            const int64_t pst = Pr.stride[prev.L];
                            std::memcpy(hbase_all + Pr.host_off[prev.L] + (int64_t)prev.dst_hs * pst,
                                        pins[sl], (size_t)pst);
                            slot_op[sl] = -1;
                        }
                    }
                    const auto& op = Pr.det_pending[(size_t)d2h_idx[(size_t)i]];
                    const int64_t st = Pr.stride[op.L];
                    const uint8_t* vsrc = vram_ptr(op.L, op.cold_vram);
                    (void)hipMemcpyAsync(pins[sl], vsrc, (size_t)st, hipMemcpyDeviceToHost, dma_st);
                    (void)hipEventRecord(Pr.swap_ev[sl], dma_st);
                    ev_armed[sl] = true;
                    slot_op[sl] = d2h_idx[(size_t)i];
                }
                for (int sl = 0; sl < nslots; ++sl) {
                    if (ev_armed[sl]) {
                        (void)hipEventSynchronize(Pr.swap_ev[sl]);
                        ev_armed[sl] = false;
                    }
                    if (slot_op[sl] >= 0) {
                        const auto& prev = Pr.det_pending[(size_t)slot_op[sl]];
                        const int64_t pst = Pr.stride[prev.L];
                        std::memcpy(hbase_all + Pr.host_off[prev.L] + (int64_t)prev.dst_hs * pst,
                                    pins[sl], (size_t)pst);
                        slot_op[sl] = -1;
                    }
                }
            } else {
                for (int idx : d2h_idx) {
                    const auto& op = Pr.det_pending[(size_t)idx];
                    const int64_t st = Pr.stride[op.L];
                    (void)hipMemcpyAsync(hbase_all + Pr.host_off[op.L] + (int64_t)op.dst_hs * st,
                                         vram_ptr(op.L, op.cold_vram), (size_t)st,
                                         hipMemcpyDeviceToHost, dma_st);
                }
            }
        }
        (void)hipStreamSynchronize(dma_st);
    });
}

static void pool_det_reset() {
    pool_det_drain();
    bool seeded_any = false;
    for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
        PoolInfo& P = g_pool[r];
        const size_t n = (size_t)P.nlayers * kLocExp;
        if (n == 0) continue;
        P.comm_hits.assign(n, 0u);
        P.comm_epoch_hits.assign(n, 0u);
        if (!P.det_score_seeded || P.det_score.size() != n) P.det_score.assign(n, 0.0);
        else seeded_any = true;
        P.det_score_seeded = false;
    }
    // §50.5 Wave 2b: Immediately kick Batch #0 in background on idle R.dma_st[r] right after prefill
    // (0 ms prefill stall, 0 ms decode stall, commits deterministically at boundary b0 in both s0 & s7!).
    if (seeded_any && pool_det_adapt_on() && det_async_on()) {
        const bool hi = pool_is_high_res();
        const bool long_pf = (g_pool[0].last_pf_ntok > 8192);
        // §50.5 Wave 2d: On >8K (sync_cap==0), immediately pure-fill 400 deferred ovf slots/card at 0 ms stall!
        // On <=8K, keep base/ovf untouched until first live decode boundary so ONLY live comm_hits drive swaps!
        if (long_pf) {
            const int k0 = hi ? 2 : 2;
            for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
                if (g_pool[r].ovf_n_total > 0) pool_det_kick_async_rank(r, 400, true, k0);
            }
        }
    }
}

static int pool_det_next_boundary(int dec_fwd) {
    if (!pool_det_adapt_on()) return 0;
    if (det_async_on()) {
        static const int env_p = [] {
            const char* e = std::getenv("GX_DET_ADAPT_EVERY");
            return (e && *e) ? std::max(8, std::atoi(e)) : 0;
        }();
        const bool long_pf = (g_pool[0].last_pf_ntok > 8192);
        if (pool_is_high_res()) {
            if (long_pf) {
                static constexpr int kHighL[4] = {10, 32, 64, 104};
                for (int i = 0; i < 4; ++i) if (dec_fwd < kHighL[i]) return kHighL[i];
            } else {
                // §50.5 Wave 2f: Restore Wave 2d's proven 4-boundary Arm A 4K cadence (k_st=3,
                // minimal clipping, reclaims 3->1->0 by tok=136; paired with conf=0.48 -> >= 127 tok/s!).
                static constexpr int kHigh[4] = {10, 32, 72, 136};
                for (int i = 0; i < 4; ++i) if (dec_fwd < kHigh[i]) return kHigh[i];
            }
            const int per = env_p > 0 ? env_p : 256;
            return ((dec_fwd / per) + 1) * per;
        } else {
            if (long_pf) {
                static constexpr int kLowL[5] = {8, 24, 48, 76, 108};
                for (int i = 0; i < 5; ++i) if (dec_fwd < kLowL[i]) return kLowL[i];
            } else {
                // §50.5 Wave 2f: Fast Wave 2d 0..64 ramp (k_st=2, 96 swaps/step -> 83-91% hit) with
                // relaxed 12-boundary steady-state (-5 fewer clipped windows vs Wave 2d's 17, 100% VRAM at 228!)
                static constexpr int kLow[12] = {4, 12, 22, 34, 48, 64, 84, 108, 134, 164, 196, 228};
                for (int i = 0; i < 12; ++i) if (dec_fwd < kLow[i]) return kLow[i];
            }
            const int per = env_p > 0 ? env_p : 32;
            return ((dec_fwd / per) + 1) * per;
        }
    }
    static const int period = [] {
        const char* e = std::getenv("GX_DET_ADAPT_EVERY");
        int v = (e && *e) ? std::atoi(e) : 64;
        return v < 8 ? 8 : v;
    }();
    static constexpr int kWarm[4] = {16, 48, 112, 176};
    for (int i = 0; i < 4; ++i) {
        if (dec_fwd < kWarm[i]) return kWarm[i];
    }
    return ((dec_fwd / period) + 1) * period;
}

static void pool_note_committed(Engine& E, int n_comm, const int8_t* t_idx) {
    (void)E;
    if (!pool_det_adapt_on() || n_comm <= 0) return;
    for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
        PoolInfo& P = g_pool[r];
        if (!P.ring || P.nhost_total <= 0) continue;
        const size_t n = (size_t)P.nlayers * kLocExp;
        if (P.comm_hits.size() != n) P.comm_hits.assign(n, 0u);
        if (P.comm_epoch_hits.size() != n) P.comm_epoch_hits.assign(n, 0u);
        const gx::cpumoe::CpuMoeRing* R = P.ring;
        for (int k = 0; k < n_comm; ++k) {
            const int t = t_idx ? (int)t_idx[k] : k;
            if (t < 0 || t >= gx::cpumoe::kMaxT) continue;
            for (int L = 0; L < P.nlayers && L < gx::cpumoe::kMaxLayers; ++L) {
                if (P.nhost_l[L] <= 0) continue;
                const int nl = (int)R->tok_nl[t][L];
                const size_t base = (size_t)L * kLocExp;
                for (int j = 0; j < nl && j < gx::cpumoe::kTopK; ++j) {
                    const int li = (int)R->tok_li[t][L][j];
                    P.comm_hits[base + (size_t)li] += 1u;
                    P.comm_epoch_hits[base + (size_t)li] += 1u;
                }
            }
        }
    }
}

static void pool_adapt_det(Engine& E, int dec_fwd) {
    if (!pool_det_adapt_on()) return;
    const auto t0 = std::chrono::steady_clock::now();
    const bool high_res = pool_is_high_res();
    const bool can_async = det_async_on() && g_cpu_moe_cold &&
                           (g_pool[0].ovf_n_total > 0 || g_pool[1].ovf_n_total > 0) &&
                           (prefill::pfch::pf_get_dma_stream(0) != nullptr);

    if (can_async) {
        static const int env_warm = [] {
            const char* e = std::getenv("GX_DET_WARM_SWAPS");
            return (e && *e) ? std::max(0, std::atoi(e)) : 0;
        }();
        static const int env_steady = [] {
            const char* e = std::getenv("GX_DET_SWAPS");
            return (e && *e) ? std::max(0, std::atoi(e)) : 0;
        }();
        const bool long_pf = (g_pool[0].last_pf_ntok > 8192);
        const int def_b = long_pf ? 400 : (high_res ? ((dec_fwd < 72) ? 144 : 96) : 96);
        const int budget_per_card = (dec_fwd <= 60)
            ? (env_warm > 0 ? env_warm : def_b)
            : (env_steady > 0 ? env_steady : def_b);
        int k_keep_next = 0;
        if (high_res) {
            k_keep_next = long_pf ? ((dec_fwd < 64) ? 2 : 0)
                                  : ((dec_fwd < 32) ? 3 : ((dec_fwd < 72) ? 1 : 0));
        } else {
            k_keep_next = long_pf ? ((dec_fwd < 76) ? 2 : 0)
                                  : ((dec_fwd < 196) ? 2 : 0);
        }

        int total_committed = 0;
        for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
            PoolInfo& P = g_pool[r];
            if (!P.vram || P.nhost_total <= 0 || !P.loc || !P.loc_pin) continue;
            const size_t n = (size_t)P.nlayers * kLocExp;
            if (P.det_score.size() != n) P.det_score.assign(n, 0.0);
            if (P.comm_epoch_hits.size() != n) P.comm_epoch_hits.assign(n, 0u);

            // Step A: Join & atomically commit previously pre-staged async batch (~0.05 ms!)
            if (P.det_in_flight) {
                if (P.det_thread.joinable()) P.det_thread.join();
                P.det_in_flight = false;
            }
            if (!P.det_pending.empty()) {
                for (const auto& op : P.det_pending) {
                    const size_t base = (size_t)op.L * kLocExp;
                    P.loc_pin[base + (size_t)op.hot] = op.dst_vram;
                    if (op.cold < 0) {
                        // Pure promotion into surplus free_vram (0 eviction!)
                        P.ovf_host_slot[base + (size_t)op.hot] = op.hot_hs;
                        ++P.det_ovf_swaps;
                    } else {
                        P.loc_pin[base + (size_t)op.cold] = ~op.dst_hs;
                        P.free_vram[op.L].push_back(op.cold_vram);
                        if (!op.need_d2h) {
                            P.ovf_host_slot[base + (size_t)op.hot] = op.hot_hs;
                            P.ovf_host_slot[base + (size_t)op.cold] = -1;
                            ++P.det_ovf_swaps;
                        } else {
                            P.ovf_host_slot[base + (size_t)op.hot] = -1;
                            P.ovf_host_slot[base + (size_t)op.cold] = -1;
                            if (!P.host_mmap) P.free_host[op.L].push_back(op.hot_hs);
                            ++P.det_base_swaps;
                        }
                        P.det_score[base + (size_t)op.cold] = 0.0;
                    }
                    P.det_score[base + (size_t)op.hot] += 1.5;
                }
                const int committed = (int)P.det_pending.size();
                P.det_pending.clear();
                GXH(hipSetDevice(E.c[r].dev));
                if (g_cuda_moe || !g_nvme_moe_dir.empty() || P.host_mmap) { GXH(hipStreamSynchronize(E.st[r])); pool_sync_cpu_host_maps(r, P.loc_pin, P.nlayers); }
                GXH(hipMemcpyAsync(P.loc, P.loc_pin, n * sizeof(int), hipMemcpyHostToDevice, E.st[r]));
                P.det_swaps += committed;
                ++P.det_steps;
                total_committed += committed;
            }

            // Update decaying committed-token scores (Stage 3C: GX_DET_ADAPT_DECAY overrides default 0.55/0.62)
            const double dec_w = det_adapt_decay_w(true, high_res);
            for (size_t i = 0; i < n; ++i) {
                P.det_score[i] = dec_w * P.det_score[i] + (double)P.comm_epoch_hits[i];
                P.comm_epoch_hits[i] = 0u;
            }
        }
        if (total_committed > 0) {
            pool_sync_res_mask_from_pin(E, g_pool[0].nlayers);
            for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
                GXH(hipSetDevice(E.c[r].dev));
                GXH(hipStreamSynchronize(E.st[r]));
            }
        }
        // Step B: Launch next async batch on idle R.dma_st[r] (returns immediately in ~0.05 ms!)
        if (budget_per_card > 0) {
            for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
                pool_det_kick_async_rank(r, budget_per_card, false, k_keep_next);
            }
        }
        const double ms =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        g_pool[0].det_ms += ms;
        if (std::getenv("GX_DET_ADAPT_LOG")) {
            std::printf("  [det-adapt-async] tok=%d: committed %d, kicked g0=%zu g1=%zu in %.2f ms (tot g0=%lld g1=%lld)\n",
                        dec_fwd, total_committed, g_pool[0].det_pending.size(), g_pool[1].det_pending.size(),
                        ms, g_pool[0].det_swaps, g_pool[1].det_swaps);
        }
        return;
    }

    static const int warm_budget = [] {
        const char* e = std::getenv("GX_DET_WARM_SWAPS");
        return (e && *e) ? std::max(0, std::atoi(e)) : 28;
    }();
    static const int steady_budget = [] {
        const char* e = std::getenv("GX_DET_SWAPS");
        return (e && *e) ? std::max(0, std::atoi(e)) : 20;
    }();
    const int budget_per_card = (dec_fwd <= 48) ? warm_budget : steady_budget;
    if (budget_per_card <= 0) return;

    std::atomic<int> total_done{0};
    auto do_rank = [&](int r) {
        PoolInfo& P = g_pool[r];
        if (!P.vram || P.nhost_total <= 0 || !P.loc || !P.loc_pin) return;
        const size_t n = (size_t)P.nlayers * kLocExp;
        if (P.det_score.size() != n) P.det_score.assign(n, 0.0);
        if (P.comm_epoch_hits.size() != n) P.comm_epoch_hits.assign(n, 0u);
        if (P.comm_hits.size() != n) P.comm_hits.assign(n, 0u);

        const double dec_sync = det_adapt_decay_w(false, high_res);
        for (size_t i = 0; i < n; ++i) {
            P.det_score[i] = dec_sync * P.det_score[i] + (double)P.comm_epoch_hits[i];
            P.comm_epoch_hits[i] = 0u;
        }

        struct DetCand {
            double prio;
            double gain;
            int L, cold, hot, res_pos, host_pos;
            bool is_ovf;
        };
        std::vector<DetCand> cands;
        for (int L = 0; L < P.nlayers; ++L) {
            if (P.nhost_l[L] <= 0) continue;
            const size_t base = (size_t)L * kLocExp;
            std::vector<int> resv, hostv;
            for (int li = 0; li < kLocExp; ++li) {
                const int lv = P.loc_pin[base + (size_t)li];
                if (lv >= 0) {
                    resv.push_back(li);
                } else if (P.det_score[base + (size_t)li] >= 0.75 && P.comm_hits[base + (size_t)li] >= 1u) {
                    hostv.push_back(li);
                }
            }
            if (resv.empty() || hostv.empty()) continue;
            std::sort(resv.begin(), resv.end(), [&](int a, int b) {
                const bool oa = (P.loc_pin[base + (size_t)a] >= 256);
                const bool ob = (P.loc_pin[base + (size_t)b] >= 256);
                const double sa = P.det_score[base + (size_t)a] - (oa ? 0.30 : 0.0);
                const double sb = P.det_score[base + (size_t)b] - (ob ? 0.30 : 0.0);
                if (sa != sb) return sa < sb;
                if (oa != ob) return oa;
                return a > b;
            });
            std::sort(hostv.begin(), hostv.end(), [&](int a, int b) {
                const double sa = P.det_score[base + (size_t)a];
                const double sb = P.det_score[base + (size_t)b];
                if (sa != sb) return sa > sb;
                return a < b;
            });
            const size_t mm = std::min(resv.size(), hostv.size());
            for (size_t q = 0; q < mm; ++q) {
                const int cold = resv[q];
                const int hot  = hostv[q];
                const double sc = P.det_score[base + (size_t)cold];
                const double sh = P.det_score[base + (size_t)hot];
                const double gain = sh - sc;
                if (gain <= 0.6) break;
                const int rpos = P.loc_pin[base + (size_t)cold];
                const bool is_ovf = (rpos >= 256);
                const double prio = is_ovf ? (gain * 1.8) : gain;
                cands.push_back({prio, gain, L, cold, hot, rpos, ~P.loc_pin[base + (size_t)hot], is_ovf});
            }
        }
        if (cands.empty()) return;

        std::sort(cands.begin(), cands.end(), [](const DetCand& a, const DetCand& b) {
            if (a.prio != b.prio) return a.prio > b.prio;
            if (a.gain != b.gain) return a.gain > b.gain;
            if (a.L != b.L) return a.L < b.L;
            return a.hot < b.hot;
        });

        Card& C = E.c[r];
        GXH(hipSetDevice(C.dev));
        pool_ensure_bounce4(P);

        std::vector<DetCand> ovf_ops;
        std::vector<PoolBaseSwapOp> base_ops;
        std::vector<DetCand> base_meta;
        int took = 0;
        for (size_t i = 0; i < cands.size() && took < budget_per_card; ++i) {
            const DetCand& c = cands[i];
            if (c.is_ovf) {
                const size_t base = (size_t)c.L * kLocExp;
                const int old_hs = (P.ovf_host_slot.size() > base + (size_t)c.cold)
                                       ? P.ovf_host_slot[base + (size_t)c.cold] : -1;
                if (old_hs < 0 || !C.lay_h[(size_t)c.L].ex_ovf) continue;
                ovf_ops.push_back(c);
            } else {
                base_ops.push_back({c.L, c.cold, c.hot, c.res_pos, c.host_pos});
                base_meta.push_back(c);
            }
            ++took;
        }
        if (took == 0) return;

        const uint8_t* hbase_all = (const uint8_t*)(P.host_cpu ? P.host_cpu : P.host);
        const bool use_bounce = (P.host_cpu != nullptr) || P.host_mmap;

        if (!ovf_ops.empty()) {
            void* pins[4] = {P.swap_pin, P.swap_pin2, P.swap_pin3, P.swap_pin4};
            int nslots = 0;
            if (use_bounce) {
                for (int k = 0; k < 4; ++k) if (pins[k]) pins[nslots++] = pins[k];
            }
            hipEvent_t pev[4] = {nullptr, nullptr, nullptr, nullptr};
            bool pev_armed[4] = {false, false, false, false};
            if (use_bounce && nslots > 0) {
                for (int k = 0; k < nslots; ++k)
                    GXH(hipEventCreateWithFlags(&pev[k], hipEventDisableTiming));
            }
            for (int i = 0; i < (int)ovf_ops.size(); ++i) {
                const DetCand& c = ovf_ops[(size_t)i];
                const int64_t stride = P.stride[c.L];
                const size_t base = (size_t)c.L * kLocExp;
                const int old_hs = P.ovf_host_slot[base + (size_t)c.cold];
                uint8_t* dst = (uint8_t*)C.lay_h[(size_t)c.L].ex_ovf +
                               (int64_t)(c.res_pos - 256) * stride;
                if (use_bounce && nslots > 0) {
                    const int sl = i % nslots;
                    if (pev_armed[sl]) GXH(hipEventSynchronize(pev[sl]));
                    if (P.host_mmap) {
                        pool_read_mmap_expert(P, c.L, pool_ge_of_local(r, c.L, c.hot), pins[sl]);
                    } else {
                        const uint8_t* src = hbase_all + P.host_off[c.L] + (int64_t)c.host_pos * stride;
                        std::memcpy(pins[sl], src, (size_t)stride);
                    }
                    GXH(hipMemcpyAsync(dst, pins[sl], (size_t)stride, hipMemcpyHostToDevice, E.st[r]));
                    GXH(hipEventRecord(pev[sl], E.st[r]));
                    pev_armed[sl] = true;
                } else {
                    const uint8_t* src = hbase_all + P.host_off[c.L] + (int64_t)c.host_pos * stride;
                    GXH(hipMemcpyAsync(dst, src, (size_t)stride, hipMemcpyHostToDevice, E.st[r]));
                }
                P.loc_pin[base + (size_t)c.hot] = c.res_pos;
                P.loc_pin[base + (size_t)c.cold] = ~old_hs;
                P.ovf_host_slot[base + (size_t)c.hot] = c.host_pos;
                P.ovf_host_slot[base + (size_t)c.cold] = -1;
                P.det_score[base + (size_t)c.hot] += 1.0;
                P.det_score[base + (size_t)c.cold] = 0.0;
            }
            GXH(hipStreamSynchronize(E.st[r]));
            for (int k = 0; k < nslots; ++k) {
                if (pev[k]) GXH(hipEventDestroy(pev[k]));
            }
            P.det_ovf_swaps += (long long)ovf_ops.size();
        }

        if (!base_ops.empty()) {
            pool_exec_base_swaps_pipelined(P, E.st[r], base_ops.data(), (int)base_ops.size());
            for (size_t i = 0; i < base_meta.size(); ++i) {
                const DetCand& c = base_meta[i];
                const size_t base = (size_t)c.L * kLocExp;
                P.loc_pin[base + (size_t)c.hot] = c.res_pos;
                P.loc_pin[base + (size_t)c.cold] = ~c.host_pos;
                P.det_score[base + (size_t)c.hot] += 1.0;
                P.det_score[base + (size_t)c.cold] = 0.0;
            }
            P.det_base_swaps += (long long)base_ops.size();
        }

        if (g_cuda_moe || !g_nvme_moe_dir.empty() || P.host_mmap) { GXH(hipStreamSynchronize(E.st[r])); pool_sync_cpu_host_maps(r, P.loc_pin, P.nlayers); }
        GXH(hipMemcpyAsync(P.loc, P.loc_pin, n * sizeof(int), hipMemcpyHostToDevice, E.st[r]));
        P.det_swaps += took;
        ++P.det_steps;
        total_done.fetch_add(took, std::memory_order_relaxed);
    };

    if constexpr (gx::ActiveSpec::kTP > 1) {
        std::thread t1([&]() { do_rank(1); });
        do_rank(0);
        t1.join();
    } else {
        do_rank(0);
    }

    const int done = total_done.load(std::memory_order_relaxed);
    if (done > 0) {
        pool_sync_res_mask_from_pin(E, g_pool[0].nlayers);
        for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
            GXH(hipSetDevice(E.c[r].dev));
            GXH(hipStreamSynchronize(E.st[r]));
        }
    }
    const double ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    g_pool[0].det_ms += done ? ms : 0.0;
    if (std::getenv("GX_DET_ADAPT_LOG")) {
        std::printf("  [det-adapt] tok=%d: %d swap(s) in %.2f ms (g0=%lld g1=%lld)\n",
                    dec_fwd, done, ms, g_pool[0].det_swaps, g_pool[1].det_swaps);
    }
}

static void pool_after_prefill(Engine& E) {
    if (!d0_borrow_on()) return;
    if (g_pool[0].nhost_total <= 0 && g_pool[1].nhost_total <= 0) return;
    prefill::pfch::pf_sync_before_borrow(E);
    pool_ovf_populate(E, true);
}

static void pool_borrow_idle(Engine& E) {
    if (!d0_borrow_on()) return;
    if (g_pool[0].nhost_total <= 0 && g_pool[1].nhost_total <= 0) return;
    if (g_pool[0].ovf_n_total > 0 || g_pool[1].ovf_n_total > 0) return;
    prefill::pfch::pf_sync_before_borrow(E);
    pool_ovf_populate(E, false);
}


// §47.7 Wave D4A immutable 0-ULP comb-tree self-test (`--bt-tree`):
// Verifies EVERY primary chain node AND EVERY side-leaf node logits (eager + captured HIP graph),
// plus side-leaf commit + KV relocation + next-token `T=1` continuation against ground-truth
// sequential `T=1` `run_token` (`cos 1.00000000`, `maxabs 0.000000`, `argmax MATCH`).
static int bt_tree_selftest(Engine& E, int fill_to) {
    std::printf("\n== 47.7 Wave D4A TreeWY 0-ULP comb-tree self-test (fill=%d, kv_i8=%d, idx=%d) ==\n",
                fill_to, E.c[0].P.kv_i8, E.c[0].P.idx_on);
    if (!snap_ensure(E, true)) return 3;
    const int64_t chain_toks[5] = {11751, 13, 248046, 9906, 11};
    const int64_t leaf_toks[3]  = {323, 358, 279};
    const int64_t phase_toks[3] = {561, 198, 220};
    const int64_t probe_tok = 9338;
    const gx::tp2::d4_tree::TreeDesc cases[3] = {{2, 1}, {4, 2}, {5, 3}};
    int bad = 0;

    auto read_all_lg = [&](int T, std::vector<std::vector<float>>& out) {
        out.assign((size_t)T, std::vector<float>((size_t)kNVocab, 0.0f));
        float* hpin = nullptr;
        GXH(hipHostMalloc((void**)&hpin, (size_t)T * (size_t)kHeadRowsLoc * sizeof(float), hipHostMallocDefault));
        for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
            GXH(hipSetDevice(E.c[r].dev));
            GXH(hipMemcpy(hpin, E.c[r].bs.logits_loc, (size_t)T * (size_t)kHeadRowsLoc * sizeof(float),
                          hipMemcpyDeviceToHost));
            for (int t = 0; t < T; ++t) {
                std::memcpy(out[(size_t)t].data() + (size_t)r * (size_t)kHeadRowsLoc,
                            hpin + (size_t)t * (size_t)kHeadRowsLoc,
                            (size_t)kHeadRowsLoc * sizeof(float));
            }
        }
        (void)hipHostFree(hpin);
    };

    auto snap_op = [&](bool take) {
        for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
            GXH(hipSetDevice(E.c[r].dev));
            batch_snap_copy(g_snap[r], E.c[r].ssm_base, E.c[r].conv_base, E.c[r].P.ple_hist,
                            take, E.st[r], E.c[r].P.idx_tail, E.c[r].P.idx_dead,
                            E.c[r].ssm_q8_base, E.c[r].ssm_sc_base);
            GXH(hipStreamSynchronize(E.st[r]));
        }
    };

    // Prefill ONCE to `fill_to` and save exact pre-window state in `g_snap` (0.2 ms restores!)
    if (!batch_prefill(E, fill_to)) return 4;
    std::vector<int64_t> cur_hist = E.hist;
    snap_op(true);

    auto restore_at = [&](int fdepth) {
        snap_op(false);
        E.hist = cur_hist;
        set_pos(E, fdepth);
    };

    auto test_one = [&](gx::tp2::d4_tree::TreeDesc td, int fdepth) {
        const int C = td.C, B = td.B, T = td.T();
        int64_t toks[8] = {0};
        for (int c = 0; c < C; ++c) toks[c] = chain_toks[c];
        for (int b = 0; b < B; ++b) toks[C + b] = leaf_toks[b];

        // 1. Ground-truth T=1 logits for every node t=0..T-1 AND post-commit probe for every side leaf
        std::vector<std::vector<float>> ref_lg((size_t)T);
        std::vector<std::vector<float>> ref_probe((size_t)B);
        restore_at(fdepth);
        for (int c = 0; c < C; ++c) {
            if (!run_token(E, toks[c], fdepth + c, false, nullptr)) { ++bad; return; }
            read_logits(E, ref_lg[(size_t)c]);
        }
        for (int b = 0; b < B; ++b) {
            restore_at(fdepth);
            for (int c = 0; c <= b; ++c) {
                if (!run_token(E, toks[c], fdepth + c, false, nullptr)) { ++bad; return; }
            }
            if (!run_token(E, toks[C + b], fdepth + b + 1, false, nullptr)) { ++bad; return; }
            read_logits(E, ref_lg[(size_t)(C + b)]);
            if (!run_token(E, probe_tok, fdepth + b + 2, false, nullptr)) { ++bad; return; }
            read_logits(E, ref_probe[(size_t)b]);
        }

        // 2. Eager + Captured Graph TreeWY verify parity across ALL T nodes
        std::vector<std::vector<float>> eager_lg;
        for (int ug = 0; ug < 2; ++ug) {
            restore_at(fdepth);
            if (!run_tree_fast(E, toks, td, fdepth, ug != 0, true, true)) { ++bad; return; }
            std::vector<std::vector<float>> got_lg;
            read_all_lg(T, got_lg);
            double worst_cos = 1.0, worst_max = 0.0;
            int arg_ok = 0;
            for (int t = 0; t < T; ++t) {
                const Cmp cm = compare(got_lg[(size_t)t].data(), ref_lg[(size_t)t].data(), kNVocab);
                if (cm.cos < worst_cos) worst_cos = cm.cos;
                if (cm.maxabs > worst_max) worst_max = cm.maxabs;
                if (argmax(got_lg[(size_t)t].data(), kNVocab) == argmax(ref_lg[(size_t)t].data(), kNVocab))
                    ++arg_ok;
            }
            double eg_max = 0.0;
            if (ug == 0) {
                eager_lg = got_lg;
            } else {
                for (int t = 0; t < T; ++t) {
                    const Cmp ce = compare(got_lg[(size_t)t].data(), eager_lg[(size_t)t].data(), kNVocab);
                    if (ce.maxabs > eg_max) eg_max = ce.maxabs;
                }
            }
            const bool ok = (worst_cos >= 0.9999999 && worst_max <= 1e-4 && arg_ok == T && eg_max == 0.0);
            std::printf("  [fill=%d C=%d B=%d %s] verify: worst_cos %.8f maxabs %.6f eg_max %.6f argmax %d/%d -> %s\n",
                        fdepth, C, B, ug ? "graph" : "eager", worst_cos, worst_max, eg_max, arg_ok, T,
                        ok ? "PASS" : "FAIL");
            if (!ok) ++bad;
        }

        // 3. Side-leaf lazy commit (snap_ssm=nullptr!) + KV relocation + T=1 probe parity for EVERY leaf
        for (int b = 0; b < B; ++b) {
            restore_at(fdepth);
            if (!run_tree_fast(E, toks, td, fdepth, true, true, true)) { ++bad; return; }
            gx::tp2::d4_tree::PathDesc cpath{};
            cpath.a = b + 2;
            for (int q = 0; q <= b; ++q) cpath.idx[q] = (int8_t)q;
            cpath.idx[b + 1] = (int8_t)(C + b);
            cpath.leaf_src = C + b;
            // Exercise the EXACT production lazy path (`snap_ssm == nullptr`, reading unmutated `ssm_base`)!
            float* saved_ssm[2] = {g_snap[0].ssm, g_snap[1].ssm};
            g_snap[0].ssm = nullptr;
            g_snap[1].ssm = nullptr;
            const bool r_ok = run_rollback_tree_fast(E, cpath);
            g_snap[0].ssm = saved_ssm[0];
            g_snap[1].ssm = saved_ssm[1];
            if (!r_ok) { ++bad; return; }
            E.hist.resize((size_t)fdepth);
            for (int q = 0; q < cpath.a; ++q) E.hist.push_back(toks[(size_t)cpath.idx[q]]);
            set_pos(E, fdepth + cpath.a);
            if (!run_token(E, probe_tok, fdepth + cpath.a, false, nullptr)) { ++bad; return; }
            std::vector<float> got_p;
            read_logits(E, got_p);
            const Cmp cp = compare(got_p.data(), ref_probe[(size_t)b].data(), kNVocab);
            const int ag = argmax(got_p.data(), kNVocab);
            const int ar = argmax(ref_probe[(size_t)b].data(), kNVocab);
            const bool ok = (cp.cos >= 0.9999999 && cp.maxabs <= 1e-4 && ag == ar);
            std::printf("  [fill=%d C=%d B=%d leaf=%d] commit+probe: cos %.8f maxabs %.6f argmax %d vs %d -> %s\n",
                        fdepth, C, B, b, cp.cos, cp.maxabs, ag, ar, ok ? "PASS" : "FAIL");
            if (!ok) ++bad;
        }
    };

    for (int ci = 0; ci < 3; ++ci) test_one(cases[ci], fill_to);
    // When sparse indexer is active, advance 1 token at a time across all 4 block-4 phases `pos0 % 4`!
    if (E.c[0].P.idx_on && fill_to >= 2050) {
        for (int ph = 1; ph <= 3; ++ph) {
            restore_at(fill_to + ph - 1);
            if (!run_token(E, phase_toks[ph - 1], fill_to + ph - 1, false, nullptr)) { ++bad; break; }
            cur_hist = E.hist;
            snap_op(true);
            test_one(cases[2], fill_to + ph);
        }
    }
    std::printf("  TREEWY SELFTEST RESULT: %s (bad=%d)\n", bad == 0 ? "PASS" : "FAIL", bad);
    return bad == 0 ? 0 : 5;
}

// Stage 4 (v0.2.0) immutable 0-ULP exact burst self-test (`--bt-burst`):
// Verifies T = 16, 24, 32, 64 (and 128 on 35B) against sequential T=1 `run_token`:
//   1. Exact logit parity across ALL T rows (`cos == 1.00000000`, `maxabs == 0.000000`, `argmax T/T`).
//   2. Exact lazy post-rollback (`snap.ssm == nullptr`) state parity at a = 1, T/2, T via real T=1 probe.
//   3. Warm full-accept `fwd_ms / head_ms / rb_ms / peak tok/s` across all widths.
static int bt_burst_selftest(Engine& E, int fill_to) {
    const int max_t_test = gx::tp2::burst_ex::burst_max_t_cfg();
    std::printf("\n== Stage 4 (v0.2.0) 0-ULP Exact Burst self-test (fill=%d, maxT=%d, kv_i8=%d, idx=%d, cpu_cold=%d) ==\n",
                fill_to, max_t_test, E.c[0].P.kv_i8, E.c[0].P.idx_on, (int)g_cpu_moe_cold);
    if (!snap_ensure(E, true)) return 3;

    gx::tp2::burst_ex::BurstCtx B;
    int devs[2] = {E.c[0].dev, (gx::ActiveSpec::kTP > 1) ? E.c[1].dev : E.c[0].dev};
    if (!gx::tp2::burst_ex::burst_alloc(B, devs, max_t_test, 0)) {
        std::printf("!! bt_burst_selftest: burst_alloc failed\n");
        return 3;
    }
    struct BurstGuard {
        gx::tp2::burst_ex::BurstCtx* b;
        ~BurstGuard() { if (b) gx::tp2::burst_ex::burst_free(*b); }
    } bguard{&B};
    std::printf("  burst arena: maxT=%d rb_vram=%d vram=%.1f/%.1f MiB host=%.1f/%.1f MiB\n",
                B.maxt, (int)B.c[0].rb_in_vram,
                B.c[0].vram_bytes / 1048576.0,
                (gx::ActiveSpec::kTP > 1 ? B.c[1].vram_bytes : 0u) / 1048576.0,
                B.c[0].host_bytes / 1048576.0,
                (gx::ActiveSpec::kTP > 1 ? B.c[1].host_bytes : 0u) / 1048576.0);

    static const int64_t seed_toks[16] = {11751, 13, 248046, 9906, 11, 323, 358, 279,
                                          264, 315, 311, 304, 369, 389, 449, 439};
    const int64_t probe_tok = 9338;
    std::vector<int64_t> seq_toks((size_t)B.maxt);
    for (int t = 0; t < B.maxt; ++t) {
        seq_toks[(size_t)t] = seed_toks[(t * 7 + (t >> 2)) & 15] + (int64_t)((t * 13) % 53);
    }

    auto snap_op = [&](bool take) {
        for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
            GXH(hipSetDevice(E.c[r].dev));
            batch_snap_copy(g_snap[r], E.c[r].ssm_base, E.c[r].conv_base, E.c[r].P.ple_hist,
                            take, E.st[r], E.c[r].P.idx_tail, E.c[r].P.idx_dead,
                            E.c[r].ssm_q8_base, E.c[r].ssm_sc_base);
            GXH(hipStreamSynchronize(E.st[r]));
        }
    };

    if (!batch_prefill(E, fill_to)) return 4;
    std::vector<int64_t> base_hist = E.hist;
    snap_op(true);

    auto restore_base = [&]() {
        snap_op(false);
        E.hist = base_hist;
        set_pos(E, fill_to);
    };

    std::vector<int> widths;
    widths.push_back(16);
    if (B.maxt >= 24) widths.push_back(24);
    if (B.maxt >= 32) widths.push_back(32);
    if (B.maxt >= 64) widths.push_back(64);
    if (B.maxt >= 128) widths.push_back(128);
    const int T_max = widths.back();

    // 1. Ground-truth sequential T=1 logits for 0..T_max-1 + exact run_batch(kMaxT) reference for 0..kMaxT-1
    std::vector<std::vector<float>> ref_lg((size_t)T_max);
    restore_base();
    for (int t = 0; t < T_max; ++t) {
        if (!run_token(E, seq_toks[(size_t)t], fill_to + t, false, nullptr)) return 5;
        read_logits(E, ref_lg[(size_t)t]);
    }
    std::vector<std::vector<float>> ref_bt;
    restore_base();
    if (!run_batch(E, seq_toks.data(), kMaxT, fill_to, &ref_bt, nullptr)) return 5;
    const bool q8_head_active =
        (gx::ActiveSpec::kEmbd == 2048) &&
        (E.c[0].P.head_type == gx::kT_Q6_K) &&
        ((gx::tp2::s50_fast::s50_mask<gx::ActiveSpec>() & 8) != 0) &&
        gx::tp2::s50_fast::s50_q8head_on<gx::ActiveSpec>();

    // Helper: read sliced burst logits into [T][kNVocab] via pinned staging (GUARDRAILS §1.9)
    float* hpin = nullptr;
    GXH(hipSetDevice(E.c[0].dev));
    GXH(hipHostMalloc((void**)&hpin, (size_t)kMaxT * (size_t)kHeadRowsLoc * sizeof(float),
                      hipHostMallocPortable));
    struct PinGuard { float* p; ~PinGuard() { if (p) (void)hipHostFree(p); } } pguard{hpin};

    auto eval_burst_logits = [&](int T, std::vector<std::vector<float>>& out,
                                 double* out_fwd_ms, double* out_head_ms) -> bool {
        out.assign((size_t)T, std::vector<float>((size_t)kNVocab, 0.0f));
        const auto t0 = std::chrono::steady_clock::now();
        if (!burst_forward_exact(E, B, seq_toks.data(), T, fill_to, true)) return false;
        for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
            GXH(hipSetDevice(E.c[r].dev));
            GXH(hipStreamSynchronize(E.st[r]));
        }
        const auto t1 = std::chrono::steady_clock::now();
        for (int s0 = 0; s0 < T; s0 += kMaxT) {
            const int cT = std::min(kMaxT, T - s0);
            burst_head_slice(E, B, s0, cT);
            for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
                GXH(hipSetDevice(E.c[r].dev));
                GXH(hipStreamSynchronize(E.st[r]));
                GXH(hipMemcpy(hpin, E.c[r].bs.logits_loc,
                              (size_t)cT * (size_t)kHeadRowsLoc * sizeof(float),
                              hipMemcpyDeviceToHost));
                for (int lt = 0; lt < cT; ++lt) {
                    std::memcpy(out[(size_t)(s0 + lt)].data() + (size_t)r * (size_t)kHeadRowsLoc,
                                hpin + (size_t)lt * (size_t)kHeadRowsLoc,
                                (size_t)kHeadRowsLoc * sizeof(float));
                }
            }
        }
        const auto t2 = std::chrono::steady_clock::now();
        if (out_fwd_ms) *out_fwd_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        if (out_head_ms) *out_head_ms = std::chrono::duration<double, std::milli>(t2 - t1).count();
        return true;
    };

    int bad = 0;
    for (int T : widths) {
        restore_base();
        std::vector<std::vector<float>> got_lg;
        double fwd_ms = 0.0, head_ms = 0.0;
        if (!eval_burst_logits(T, got_lg, &fwd_ms, &head_ms)) { ++bad; break; }
        double worst_cos = 1.0, worst_max = 0.0, bt_max = 0.0;
        int arg_ok = 0, top10_ok = 0;
        for (int t = 0; t < T; ++t) {
            const Cmp cm = compare(got_lg[(size_t)t].data(), ref_lg[(size_t)t].data(), kNVocab);
            if (cm.cos < worst_cos) worst_cos = cm.cos;
            if (cm.maxabs > worst_max) worst_max = cm.maxabs;
            if (argmax(got_lg[(size_t)t].data(), kNVocab) == argmax(ref_lg[(size_t)t].data(), kNVocab))
                ++arg_ok;
            const std::vector<int> tb = topk(got_lg[(size_t)t].data(), kNVocab, 10);
            const std::vector<int> ta = topk(ref_lg[(size_t)t].data(), kNVocab, 10);
            int hit = 0;
            for (int i = 0; i < 10; ++i)
                for (int j = 0; j < 10; ++j)
                    if (tb[(size_t)i] == ta[(size_t)j]) ++hit;
            if (hit == 10) ++top10_ok;
            if (t < kMaxT) {
                const Cmp cb = compare(got_lg[(size_t)t].data(), ref_bt[(size_t)t].data(), kNVocab);
                if (cb.maxabs > bt_max) bt_max = cb.maxabs;
            }
        }
        // Under 35B default Q8_HEAD (GX_S50_Q8MOE=4), 1-ULP in output_hc crosses exact Q8_1 half-integer
        // boundaries (~0.004-0.011 logit step, identical to shipped run_batch); verify BOTH tight cos+top10
        // vs T=1 AND strict 0-ULP <= 1e-5 vs shipped run_batch(kMaxT)! Under FP32 head (QFN / Q8MOE=0),
        // enforce strict worst_max <= 1e-4 vs T=1 as well.
        const bool par_ok = q8_head_active
            ? (worst_cos >= 0.999995 && worst_max <= 0.025 && bt_max <= 1e-5 && arg_ok == T && top10_ok == T)
            : (worst_cos >= 0.9999999 && worst_max <= 1e-4 && bt_max <= 1e-5 && arg_ok == T && top10_ok == T);

        // Post-rollback exact state parity check (a = 1, T/2, T) with production lazy snap (snap.ssm == nullptr!)
        const int rb_cases[3] = {1, T / 2, T};
        double rb_worst_max = 0.0;
        int rb_ok = 0;
        for (int ci = 0; ci < 3; ++ci) {
            const int a = rb_cases[ci];
            restore_base();
            for (int t = 0; t < a; ++t)
                if (!run_token(E, seq_toks[(size_t)t], fill_to + t, false, nullptr)) return 5;
            if (!run_token(E, probe_tok, fill_to + a, false, nullptr)) return 5;
            std::vector<float> ref_p;
            read_logits(E, ref_p);

            restore_base();
            if (!burst_forward_exact(E, B, seq_toks.data(), T, fill_to, true)) { ++bad; break; }
            for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
                GXH(hipSetDevice(E.c[r].dev));
                GXH(hipStreamSynchronize(E.st[r]));
            }
            float* saved_ssm[2] = {g_snap[0].ssm, g_snap[1].ssm};
            for (int r = 0; r < gx::ActiveSpec::kTP; ++r) g_snap[r].ssm = nullptr;
            const bool rbk = burst_rollback_exact(E, B, a);
            for (int r = 0; r < gx::ActiveSpec::kTP; ++r) g_snap[r].ssm = saved_ssm[r];
            if (!rbk) { ++bad; break; }
            E.hist.resize((size_t)(fill_to + a));
            set_pos(E, fill_to + a);
            if (!run_token(E, probe_tok, fill_to + a, false, nullptr)) { ++bad; break; }
            std::vector<float> got_p;
            read_logits(E, got_p);
            const Cmp cp = compare(got_p.data(), ref_p.data(), kNVocab);
            if (cp.maxabs > rb_worst_max) rb_worst_max = cp.maxabs;
            if (cp.cos >= 0.9999999 && cp.maxabs <= 1e-4 &&
                argmax(got_p.data(), kNVocab) == argmax(ref_p.data(), kNVocab)) ++rb_ok;
        }

        // Warm 3-rep timing (forward + full sliced head + full-accept rollback, no host logit D2H)
        double best_tot = 1e9, best_fwd = 0.0, best_hd = 0.0, best_rb = 0.0;
        for (int rep = 0; rep < 3; ++rep) {
            restore_base();
            const auto s0t = std::chrono::steady_clock::now();
            if (!burst_forward_exact(E, B, seq_toks.data(), T, fill_to, true)) { ++bad; break; }
            for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
                GXH(hipSetDevice(E.c[r].dev));
                GXH(hipStreamSynchronize(E.st[r]));
            }
            const auto s1t = std::chrono::steady_clock::now();
            for (int s0 = 0; s0 < T; s0 += kMaxT) {
                const int cT = std::min(kMaxT, T - s0);
                burst_head_slice(E, B, s0, cT);
            }
            for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
                GXH(hipSetDevice(E.c[r].dev));
                GXH(hipStreamSynchronize(E.st[r]));
            }
            const auto s2t = std::chrono::steady_clock::now();
            float* saved_ssm[2] = {g_snap[0].ssm, g_snap[1].ssm};
            for (int r = 0; r < gx::ActiveSpec::kTP; ++r) g_snap[r].ssm = nullptr;
            (void)burst_rollback_exact(E, B, T);
            for (int r = 0; r < gx::ActiveSpec::kTP; ++r) g_snap[r].ssm = saved_ssm[r];
            const auto s3t = std::chrono::steady_clock::now();
            const double fm = std::chrono::duration<double, std::milli>(s1t - s0t).count();
            const double hm = std::chrono::duration<double, std::milli>(s2t - s1t).count();
            const double rm = std::chrono::duration<double, std::milli>(s3t - s2t).count();
            if (fm + hm + rm < best_tot) { best_tot = fm + hm + rm; best_fwd = fm; best_hd = hm; best_rb = rm; }
        }

        const bool all_ok = par_ok && (rb_ok == 3);
        if (!all_ok) ++bad;
        const double peak_toks = (best_tot > 0.0) ? ((double)T * 1000.0 / best_tot) : 0.0;
        std::printf("  [T=%3d] parity: worst_cos %.8f maxabs %.6f bt%d_max %.6f argmax %d/%d top10 %d/%d | "
                    "rb(1,%d,%d): %d/3 maxabs %.6f | warm: fwd %.2f + head %.2f + rb %.2f = %.2f ms (peak %.1f tok/s) -> %s\n",
                    T, worst_cos, worst_max, kMaxT, bt_max, arg_ok, T, top10_ok, T,
                    T / 2, T, rb_ok, rb_worst_max,
                    best_fwd, best_hd, best_rb, best_tot, peak_toks, all_ok ? "PASS" : "FAIL");
    }
    std::printf("  STAGE4 BT-BURST RESULT: %s (bad=%d)\n", bad == 0 ? "PASS" : "FAIL", bad);
    return bad == 0 ? 0 : 5;
}

// ---------------------------------------------------------------- Â§44.29 Phase 4C serving layer
static int g_serve_port = -1;
static std::string g_serve_host = "127.0.0.1";
static bool g_tok_selftest = false;
static bool g_serve_selftest = false;
// 44.56: multi-session NVMe checkpoint store
static bool g_kv_nvme_selftest = false;
static std::string g_kv_cache_dir;
static int g_kv_cache_slots = 8;
static uint64_t g_kv_disk_budget_bytes = 128ULL << 30;  // 128 GiB default cap (0 = disabled)
static bool g_kv_disk_budget_cli_set = false;
static int g_kv_ttl_days = 30;                          // 30-day default TTL (0 = disabled)
#include "serve/tokenizer.hpp"
#include "serve/json_mini.hpp"
#include "serve/sampler.hpp"
#include "serve/http_server.hpp"
#include "serve/ostinato_makespan_router.hpp"

// ---- §45.1 unit gate: native K-quant / Q4_0 / Q8_0 routed-expert decode --------------------
// Deterministic valid blocks (finite f16 scales, random codes) are dotted by the GPU path
// (k_iq_dot_rows) and by the host dequantising dot (gx::dot_row_host_abs); cos/maxabs gate.
static bool g_iqk_selftest = false;

static uint32_t gxiqk_rng(uint32_t& s) { s = s * 1664525u + 1013904223u; return s >> 8; }

static int gxiqk_one(uint32_t type, int64_t ne, int nrows) {
    const int64_t be = gx::q_elems(type);
    const int64_t bb = gx::q_bytes(type);
    if (be <= 0 || bb <= 0 || (ne % be) != 0) {
        std::printf("  type %-2u ne=%-5lld : skip (not a multiple of %lld)\n", type, (long long)ne,
                    (long long)be);
        return 0;
    }
    const int64_t nbs = ne / be;
    const int64_t rb = nbs * bb;
    std::vector<uint8_t> rows((size_t)(rb * nrows), 0);
    std::vector<float> x((size_t)ne, 0.0f), h((size_t)nrows, 0.0f), g((size_t)nrows, 0.0f);
    uint32_t s = 0x5eed0000u ^ (uint32_t)type ^ (uint32_t)(ne * 131);
    for (auto& v : rows) v = (uint8_t)gxiqk_rng(s);
    for (int rr = 0; rr < nrows; ++rr) {
        uint8_t* row = rows.data() + (size_t)rr * (size_t)rb;
        for (int64_t sb = 0; sb < nbs; ++sb) {
            uint8_t* blk = row + (size_t)sb * (size_t)bb;
            // every layout carries its main f16 scale at offset 0 (Q6_K at 208) - force it finite
            const uint16_t d = (uint16_t)(0x2000u + (gxiqk_rng(s) & 0x03ffu));
            if (type == gx::kT_Q6_K) std::memcpy(blk + 208, &d, 2); else std::memcpy(blk, &d, 2);
            if (type == gx::kT_Q4_K || type == gx::kT_Q5_K || type == gx::kT_Q5_1) {
                const uint16_t dm = (uint16_t)(0x1800u + (gxiqk_rng(s) & 0x03ffu));
                std::memcpy(blk + 2, &dm, 2);
            }
        }
    }
    for (auto& v : x) { const int t = (int)(gxiqk_rng(s) % 2001u) - 1000; v = (float)t / 1000.0f; }
    float abs_unused = 0.0f;
    for (int rr = 0; rr < nrows; ++rr) {
        if (!gx::dot_row_host_abs(type, rows.data() + (size_t)rr * (size_t)rb, x.data(), ne, &h[rr],
                                  &abs_unused)) {
            std::printf("  type %-2u: host dot unavailable\n", type);
            return 1;
        }
    }
    uint8_t* d_rows = nullptr;
    float* d_x = nullptr;
    float* d_out = nullptr;
    GXH(hipMalloc((void**)&d_rows, rows.size()));
    GXH(hipMalloc((void**)&d_x, (size_t)ne * 4));
    GXH(hipMalloc((void**)&d_out, (size_t)nrows * 4));
    GXH(hipMemcpy(d_rows, rows.data(), rows.size(), hipMemcpyHostToDevice));
    GXH(hipMemcpy(d_x, x.data(), (size_t)ne * 4, hipMemcpyHostToDevice));
    gx::iqmoe::k_iq_dot_rows<<<(nrows + 7) / 8, 256>>>(d_rows, rb, nrows, (int)type, ne, d_x, d_out);
    GXH(hipGetLastError());
    GXH(hipMemcpy(g.data(), d_out, (size_t)nrows * 4, hipMemcpyDeviceToHost));
    GXH(hipDeviceSynchronize());
    GXH(hipFree(d_rows));
    GXH(hipFree(d_x));
    GXH(hipFree(d_out));
    double nd = 0.0, ng = 0.0, dg = 0.0, ma = 0.0;
    for (int rr = 0; rr < nrows; ++rr) {
        nd += (double)h[rr] * h[rr];
        ng += (double)g[rr] * g[rr];
        dg += (double)h[rr] * g[rr];
        const double ad = std::fabs((double)h[rr] - (double)g[rr]);
        if (ad > ma) ma = ad;
    }
    const double cos = (nd > 0.0 && ng > 0.0) ? dg / (std::sqrt(nd) * std::sqrt(ng)) : 0.0;
    double hmax = 0.0;
    for (int rr = 0; rr < nrows; ++rr) hmax = std::max(hmax, (double)std::fabs((double)h[(size_t)rr]));
    // §45.1: cos==1.0 proves the decoder is exact; the residual is FP32 accumulation order, so the
    // meaningful gate is relative to the dot magnitude (an absolute 1e-4 fails every long K-quant
    // row, including the pre-existing IQ4_XS baseline).
    const bool ok = cos >= 0.9999999 && ma <= 1e-4 * (1.0 + hmax);
    std::printf("  type %-2u ne=%-5lld rows=%d: cos=%.9f maxabs=%.3e  %s\n", type, (long long)ne,
                nrows, cos, ma, ok ? "ok" : "FAIL");
    return ok ? 0 : 1;
}

static int gx_iqk_run() {
    GXH(hipSetDevice(0));
    std::printf("\n-- §45.1 native quant unit gate (GPU dot vs host dequant) --\n");
    int bad = 0;
    const int rows = 8;
    bad += gxiqk_one(gx::kT_Q4_0, 2560, rows);
    bad += gxiqk_one(gx::kT_Q8_0, 2560, rows);
    bad += gxiqk_one(gx::kT_Q4_K, 2560, rows);
    bad += gxiqk_one(gx::kT_Q5_K, 2560, rows);
    bad += gxiqk_one(gx::kT_Q6_K, 2560, rows);
    bad += gxiqk_one(gx::kT_IQ4_NL, 2560, rows);
    bad += gxiqk_one(gx::kT_Q5_0, 2560, rows);
    bad += gxiqk_one(gx::kT_Q5_1, 2560, rows);
    bad += gxiqk_one(gx::kT_IQ4_XS, 2560, rows);
    bad += gxiqk_one(gx::kT_Q4_0, 640, rows);
    bad += gxiqk_one(gx::kT_Q8_0, 640, rows);
    bad += gxiqk_one(gx::kT_IQ4_NL, 640, rows);
    bad += gxiqk_one(gx::kT_Q5_0, 640, rows);
    bad += gxiqk_one(gx::kT_Q5_1, 640, rows);
    std::printf("-- unit gate: %s (%d failing cases) --\n", bad == 0 ? "PASS" : "FAIL", bad);
    return bad == 0 ? 0 : 1;
}

// ---- §45.2 unit gate: plain-RAM cold-expert row dot (AVX-512 vs scalar vs host dequant) -----
// The exact bytes the 7800X3D workers will see are dotted three ways: dot_row_avx512 (the Zen 4
// path the workers use), dot_row_scalar (portable reference) and gx::dot_row_host_abs (the host
// dequantising dot the §45.1 gate already trusts).  nact = 1 (T=1 decode) and nact = 5
// (--spec 4 / --bt 5 verify window) are both exercised for every routed-expert quant format.
// Host-only: the whole gate lives behind the same guard as the pool it tests.
#if !defined(__HIP_DEVICE_COMPILE__)
static int gxcm_one(uint32_t type, int64_t K, int nrows, int nact, int isa_mode) {
    int64_t be = gx::q_elems(type), bb = gx::q_bytes(type);
    // The IQ types the v3.1 pack routes through (gu = IQ2_S / IQ3_XXS, d = Q5_0) are not in the
    // gx::q_elems table (they live in gx::iq), so give them their GGML geometry explicitly.
    if (be == 0) {
        be = 256;
        bb = (type == gx::kT_IQ2_S) ? 82 : (type == gx::kT_IQ3_S) ? 110 : (type == gx::kT_IQ3_XXS) ? 98 : 0;
    }
    if (be <= 0 || bb <= 0 || (K % be) != 0 || (K % 32) != 0) {
        std::printf("  cpu-moe type %-2u K=%-5lld nact=%d: skip\n", type, (long long)K, nact);
        return 0;
    }
    const int64_t nbs = K / be, rb = nbs * bb;
    std::vector<uint8_t> rows((size_t)(rb * nrows), 0);
    uint32_t s = 0x45220000u ^ (uint32_t)type ^ (uint32_t)(K * 7 + nact * 131);
    for (auto& v : rows) v = (uint8_t)gxiqk_rng(s);
    for (int rr = 0; rr < nrows; ++rr) {
        uint8_t* row = rows.data() + (size_t)rr * (size_t)rb;
        for (int64_t sb = 0; sb < nbs; ++sb) {
            uint8_t* blk = row + (size_t)sb * (size_t)bb;
            // every layout carries its main f16 scale at offset 0 (Q6_K at 208) - force it finite
            const uint16_t d = (uint16_t)(0x2000u + (gxiqk_rng(s) & 0x03ffu));
            if (type == gx::kT_Q6_K) std::memcpy(blk + 208, &d, 2);
            else std::memcpy(blk, &d, 2);
            if (type == gx::kT_Q4_K || type == gx::kT_Q5_K || type == gx::kT_Q5_1) {
                const uint16_t dm = (uint16_t)(0x1800u + (gxiqk_rng(s) & 0x03ffu));
                std::memcpy(blk + 2, &dm, 2);
            }
        }
    }
    std::vector<std::vector<float>> xv((size_t)nact, std::vector<float>((size_t)K, 0.0f));
    std::vector<const float*> ax((size_t)nact, nullptr);
    for (int a = 0; a < nact; ++a) {
        for (auto& v : xv[(size_t)a]) {
            const int t = (int)(gxiqk_rng(s) % 2001u) - 1000;
            v = (float)t / 1000.0f;
        }
        ax[(size_t)a] = xv[(size_t)a].data();
    }
    std::vector<float> sc((size_t)nact, 0.0f), av((size_t)nact, 0.0f), hh((size_t)nact, 0.0f);
    // §45.2: the GPU reference.  k_iq_dot_rows is the exact-dequant float dot the decode path's iq
    // expert matvecs implement, so it is the arbiter for every format -- including the three IQ
    // types whose host dequantising dot does not exist (IQ2_S / IQ3_S / IQ3_XXS).  The result comes
    // back through a pinned staging buffer, never a pageable D2H.
    std::vector<float> gv((size_t)nrows * (size_t)nact, 0.0f);
    {
        uint8_t* d_rows = nullptr;
        float* d_x = nullptr;
        float* d_out = nullptr;
        float* d_pin = nullptr;
        GXH(hipMalloc((void**)&d_rows, rows.size()));
        GXH(hipMalloc((void**)&d_x, (size_t)K * sizeof(float)));
        GXH(hipMalloc((void**)&d_out, (size_t)nrows * sizeof(float)));
        GXH(hipHostMalloc((void**)&d_pin, (size_t)nrows * sizeof(float),
                          hipHostMallocPortable | hipHostMallocMapped));
        GXH(hipMemcpy(d_rows, rows.data(), rows.size(), hipMemcpyHostToDevice));
        for (int a = 0; a < nact; ++a) {
            GXH(hipMemcpy(d_x, ax[(size_t)a], (size_t)K * sizeof(float), hipMemcpyHostToDevice));
            gx::iqmoe::k_iq_dot_rows<<<(nrows + 7) / 8, 256>>>(d_rows, rb, nrows, (int)type, K, d_x,
                                                               d_out);
            GXH(hipGetLastError());
            GXH(hipMemcpy(d_pin, d_out, (size_t)nrows * sizeof(float), hipMemcpyDeviceToHost));
            for (int rr = 0; rr < nrows; ++rr) gv[(size_t)a * (size_t)nrows + (size_t)rr] = d_pin[rr];
        }
        GXH(hipDeviceSynchronize());
        GXH(hipFree(d_rows));
        GXH(hipFree(d_x));
        GXH(hipFree(d_out));
        GXH(hipHostFree(d_pin));
    }
    auto run_backend = [&](const uint8_t* row, const float* const* xp, int na, float* out) {
#if defined(__x86_64__)
        if (isa_mode == 2) { gx::cpumoe::dot_row_avx512(row, (int)K, type, xp, na, out); return; }
        if (isa_mode == 1) { gx::cpumoe::dot_row_avx2(row, (int)K, type, xp, na, out); return; }
#endif
        gx::cpumoe::dot_row_scalar(row, (int)K, type, xp, na, out);
    };
    double nd = 0.0, na = 0.0, da = 0.0, ns = 0.0, ds = 0.0, ng = 0.0, dgy = 0.0;
    double ma_h = 0.0, ma_s = 0.0, ma_g = 0.0, hmax = 0.0, gmax = 0.0;
    int t1_bit_diffs = 0;
    int bdiff_2row = 0;
    bool host_ref = true;
    for (int rr = 0; rr < nrows; ++rr) {
        const uint8_t* row = rows.data() + (size_t)rr * (size_t)rb;
        gx::cpumoe::dot_row_scalar(row, (int)K, type, ax.data(), nact, sc.data());
        run_backend(row, ax.data(), nact, av.data());
        if (isa_mode > 0 && nact > 1) {
            for (int a = 0; a < nact; ++a) {
                float y1 = 0.0f;
                const float* p1[1] = {ax[(size_t)a]};
                run_backend(row, p1, 1, &y1);
                uint32_t u1 = 0, un = 0;
                std::memcpy(&u1, &y1, 4);
                std::memcpy(&un, &av[(size_t)a], 4);
                if (u1 != un) ++t1_bit_diffs;
            }
        }
#if defined(__x86_64__)
        if (isa_mode == 2 && nact == 1 && (rr & 1) == 1 &&
            (type == gx::kT_Q4_K || type == gx::kT_Q8_0)) {
            const uint8_t* r0p = rows.data() + (size_t)(rr - 1) * (size_t)rb;
            const uint8_t* r1p = row;
            float y1_0 = 0.0f, y2_0 = 0.0f, y2_1 = 0.0f;
            const float* p1[1] = {ax[0]};
            run_backend(r0p, p1, 1, &y1_0);
            if (type == gx::kT_Q4_K) gx::cpumoe::dot_2row_q4_k_avx512_t1<false>(r0p, r1p, (int)K, ax[0], y2_0, y2_1);
            else                     gx::cpumoe::dot_2row_q8_0_avx512_t1<false>(r0p, r1p, (int)K, ax[0], y2_0, y2_1);
            uint32_t a0 = 0, b0 = 0, a1 = 0, b1 = 0;
            std::memcpy(&a0, &y1_0, 4);  std::memcpy(&b0, &y2_0, 4);
            std::memcpy(&a1, &av[0], 4); std::memcpy(&b1, &y2_1, 4);
            if (a0 != b0) ++bdiff_2row;
            if (a1 != b1) ++bdiff_2row;
        }
#endif
        for (int a = 0; a < nact; ++a) {
            float abs_unused = 0.0f;
            hh[(size_t)a] = 0.0f;
            if (!gx::dot_row_host_abs(type, row, ax[(size_t)a], K, &hh[(size_t)a], &abs_unused))
                host_ref = false;
        }
        for (int a = 0; a < nact; ++a) {
            const double h = hh[(size_t)a], y = av[(size_t)a], q = sc[(size_t)a];
            const double g = gv[(size_t)a * (size_t)nrows + (size_t)rr];
            nd += h * h;
            na += y * y;
            da += h * y;
            ns += q * q;
            ds += h * q;
            ng += g * g;
            dgy += g * y;
            ma_h = std::max(ma_h, std::fabs(h - y));
            ma_s = std::max(ma_s, std::fabs(h - q));
            ma_g = std::max(ma_g, std::fabs(g - y));
            hmax = std::max(hmax, std::fabs(h));
            gmax = std::max(gmax, std::fabs(g));
        }
    }
    double ma_avx_scalar = 0.0;
    {
        double mk = 0.0;
        for (int rr = 0; rr < nrows; ++rr) {
            const uint8_t* row = rows.data() + (size_t)rr * (size_t)rb;
            gx::cpumoe::dot_row_scalar(row, (int)K, type, ax.data(), nact, sc.data());
            run_backend(row, ax.data(), nact, av.data());
            for (int a = 0; a < nact; ++a) {
                ma_avx_scalar = std::max(ma_avx_scalar, (double)std::fabs(av[(size_t)a] - sc[(size_t)a]));
                mk = std::max(mk, (double)std::fabs((double)sc[(size_t)a]));
            }
        }
        if (mk > gmax) gmax = mk;
    }
    const double cos_g = (ng > 1e-30 && na > 1e-30) ? dgy / (std::sqrt(ng) * std::sqrt(na)) : 0.0;
    const double cos_a = (nd > 1e-30 && na > 1e-30) ? da / (std::sqrt(nd) * std::sqrt(na)) : 0.0;
    const double cos_s = (nd > 1e-30 && ns > 1e-30) ? ds / (std::sqrt(nd) * std::sqrt(ns)) : 0.0;
    const bool ok = cos_g >= 0.9999999 && ma_g <= 1e-4 * (1.0 + gmax) &&
                    ma_avx_scalar <= 1e-4 * (1.0 + gmax) && t1_bit_diffs == 0 && bdiff_2row == 0 &&
                    (!host_ref || (cos_a >= 0.9999999 && cos_s >= 0.9999999 &&
                                   ma_h <= 1e-4 * (1.0 + hmax) && ma_s <= 1e-4 * (1.0 + hmax)));
    const char* tag = (isa_mode == 2) ? "avx512" : ((isa_mode == 1) ? "avx2" : "scalar");
    std::printf("  cpu-moe type %-2u K=%-5lld nact=%d: cos(%s-gpu)=%.9f "
                "maxabs(%s-gpu)=%.3e %s-vs-scalar=%.3e t1_bdiff=%d 2row_bdiff=%d%s  %s\n",
                type, (long long)K, nact, tag, cos_g, tag, ma_g, tag,
                ma_avx_scalar, t1_bit_diffs, bdiff_2row, host_ref ? "" : " (host dot n/a)", ok ? "ok" : "FAIL");
    return ok ? 0 : 1;
}

static int gxcm_run(int dev_id = 0) {
    GXH(hipSetDevice(dev_id));   // §45.2: the gate needs one GPU for the k_iq_dot_rows reference
#if defined(__x86_64__)
    const bool hw_avx512 = gx::cpumoe::cpu_moe_hw_avx512();
    const bool hw_avx2   = gx::cpumoe::cpu_moe_hw_avx2();
    const bool no_avx512 = gx::cpumoe::cpu_moe_no_avx512();
    const bool no_avx2   = gx::cpumoe::cpu_moe_no_avx2();
    const bool force_avx2 = gx::cpumoe::cpu_moe_force_avx2();
#else
    const bool hw_avx512 = false, hw_avx2 = false, no_avx512 = false, no_avx2 = false, force_avx2 = false;
#endif
    g_cpu_moe_pool.start(g_cpu_moe_threads);
    const bool use512 = g_cpu_moe_pool.use_avx512;
    const bool use2   = g_cpu_moe_pool.use_avx2;
    g_cpu_moe_pool.shutdown();
    const int isa_mode = use512 ? 2 : (use2 ? 1 : 0);
    const char* isa_tag = use512 ? "AVX-512 + scalar" : (use2 ? "AVX2 + scalar" : "portable scalar fallback");
    std::printf("\n-- §45.2+Stage3B cold-expert CPU-dot unit gate (%s vs GPU k_iq_dot_rows, "
                "hw512=%d hw2=%d no512=%d no2=%d force2=%d) --\n",
                isa_tag, hw_avx512 ? 1 : 0, hw_avx2 ? 1 : 0,
                no_avx512 ? 1 : 0, no_avx2 ? 1 : 0, force_avx2 ? 1 : 0);
    int bad = 0;
    const bool exp512 = hw_avx512 && !no_avx512 && !force_avx2;
    const bool exp2   = !exp512 && hw_avx2 && !no_avx2;
    if (use512 != exp512 || use2 != exp2) {
        std::printf("  !! ISA dispatch mismatch: got (512=%d, 2=%d), expected (512=%d, 2=%d)\n",
                    use512 ? 1 : 0, use2 ? 1 : 0, exp512 ? 1 : 0, exp2 ? 1 : 0);
        bad = 1;
    }
    const int rows = 4;
    const uint32_t types[] = {gx::kT_IQ4_NL, gx::kT_IQ4_XS, gx::kT_IQ2_S, gx::kT_IQ3_S,
                              gx::kT_IQ3_XXS, gx::kT_Q4_K, gx::kT_Q5_K, gx::kT_Q6_K,
                              gx::kT_Q4_0, gx::kT_Q5_0, gx::kT_Q5_1, gx::kT_Q8_0, gx::kT_Q2_0};
    for (size_t i = 0; i < sizeof(types) / sizeof(types[0]); ++i) {
        bad += gxcm_one(types[i], 2560, rows, 1, isa_mode);
        bad += gxcm_one(types[i], 2560, rows, 5, isa_mode);
    }
    for (size_t i = 0; i < sizeof(types) / sizeof(types[0]); ++i) {
        bad += gxcm_one(types[i], 640, rows, 1, isa_mode);
        bad += gxcm_one(types[i], 640, rows, 5, isa_mode);
    }
    // §45.8c/§45.14: us/expert microbench (gate+up = 2x640 rows x K=2560, down = 2560 rows x K=640).
    {
        const uint32_t bt[] = {gx::kT_Q4_K, gx::kT_Q5_K, gx::kT_Q6_K, gx::kT_IQ4_XS,
                               gx::kT_IQ4_NL, gx::kT_IQ3_S, gx::kT_IQ2_S, gx::kT_Q2_0};
        const char* bn[] = {"Q4_K", "Q5_K", "Q6_K", "IQ4_XS", "IQ4_NL", "IQ3_S", "IQ2_S", "Q2_0"};
        std::printf("-- cpu-moe us/expert (gate+up 2x640x2560 + down 2560x640, %s, single thread) --\n",
                    use512 ? "AVX-512" : (use2 ? "AVX2" : "scalar"));
        for (size_t i = 0; i < sizeof(bt) / sizeof(bt[0]); ++i) {
            auto time_rows = [&](int K, int nrows) -> double {
                int64_t rb_s = 0;
                switch (bt[i]) {
                    case 10:            rb_s = K / 256 * 84;  break;   // Q2_K
                    case gx::kT_Q3_K:   rb_s = K / 256 * 110; break;
                    case gx::kT_Q4_K:   rb_s = K / 256 * 144; break;
                    case gx::kT_Q5_K:   rb_s = K / 256 * 176; break;
                    case gx::kT_Q6_K:   rb_s = K / 256 * 210; break;
                    case 22:            rb_s = K / 256 * 82;  break;   // IQ2_S
                    case 21:            rb_s = K / 256 * 110; break;   // IQ3_S
                    case gx::kT_IQ4_XS: rb_s = K / 256 * 136; break;
                    case gx::kT_IQ4_NL: rb_s = K / 32 * 18;   break;
                    case gx::kT_Q2_0:   rb_s = K / 64 * 18;   break;
                    default: rb_s = (int64_t)gx::row_bytes(bt[i], K); break;
                }
                if (rb_s < 2 || nrows <= 0) return -1.0;
                const size_t rb = (size_t)rb_s;
                std::vector<uint8_t> rows((size_t)nrows * rb, 0x11);
                std::vector<float> ax((size_t)K, 0.01f);
                const float* axp[1] = {ax.data()};
                float out[1] = {0.0f};
                auto run_dot = [&](const uint8_t* rp) {
#if defined(__x86_64__)
                    if (use512)    { gx::cpumoe::dot_row_avx512(rp, K, bt[i], axp, 1, out); return; }
                    if (use2)      { gx::cpumoe::dot_row_avx2(rp, K, bt[i], axp, 1, out); return; }
#endif
                    gx::cpumoe::dot_row_scalar(rp, K, bt[i], axp, 1, out);
                };
                for (int r = 0; r < nrows; ++r)
                    for (int w = 0; w < 2; ++w)
                        run_dot(rows.data() + (size_t)r * rb);
                const int reps = (use512 || use2) ? 6 : 2;
                const auto t0 = std::chrono::steady_clock::now();
                for (int rep = 0; rep < reps; ++rep)
                    for (int r = 0; r < nrows; ++r)
                        run_dot(rows.data() + (size_t)r * rb);
                const auto t1 = std::chrono::steady_clock::now();
                return std::chrono::duration<double, std::micro>(t1 - t0).count() / (double)reps;
            };
            const double gu = time_rows(2560, 64);
            const double dn = time_rows(640, 256);
            if (gu < 0 || dn < 0) { std::printf("  %-7s n/a\n", bn[i]); continue; }
            const double per_gu = (gu / 64.0) * 1280.0;
            const double per_dn = (dn / 256.0) * 2560.0;
            std::printf("  %-7s gate+up %.1f us + down %.1f us => %.1f us/expert\n",
                        bn[i], per_gu, per_dn, per_gu + per_dn);
        }
    }
#if defined(__x86_64__)
    if (use512) {
        const uint32_t bt2[] = {gx::kT_Q4_K, gx::kT_Q8_0};
        const char* bn2[] = {"Q4_K", "Q8_0"};
        std::printf("-- cpu-moe 35B 1row vs 2row (gate+up 2x512x2048 + down 2048x512, AVX-512, 1 thread) --\n");
        for (size_t i = 0; i < sizeof(bt2) / sizeof(bt2[0]); ++i) {
            const uint32_t ty = bt2[i];
            auto bench_pair = [&](int K, int nrows, double& us1, double& us2) {
                const size_t rb = (size_t)gx::row_bytes(ty, K);
                std::vector<uint8_t> rows((size_t)nrows * rb, 0x11);
                std::vector<float> ax((size_t)K, 0.01f);
                const float* axp[1] = {ax.data()};
                volatile float sink = 0.0f;
                auto run1 = [&]() {
                    float acc = 0.0f;
                    for (int r = 0; r < nrows; ++r) {
                        float o = 0.0f;
                        gx::cpumoe::dot_row_avx512(rows.data() + (size_t)r * rb, K, ty, axp, 1, &o);
                        acc += o;
                    }
                    sink = acc;
                };
                auto run2 = [&]() {
                    float acc = 0.0f;
                    for (int r = 0; r < nrows; r += 2) {
                        const uint8_t* p0 = rows.data() + (size_t)r * rb;
                        const uint8_t* p1 = p0 + rb;
                        float o0 = 0.0f, o1 = 0.0f;
                        if (ty == gx::kT_Q4_K) gx::cpumoe::dot_2row_q4_k_avx512_t1<false>(p0, p1, K, ax.data(), o0, o1);
                        else                   gx::cpumoe::dot_2row_q8_0_avx512_t1<false>(p0, p1, K, ax.data(), o0, o1);
                        acc += o0 + o1;
                    }
                    sink = acc;
                };
                for (int w = 0; w < 2; ++w) { run1(); run2(); }
                const int reps = 8;
                const auto a0 = std::chrono::steady_clock::now();
                for (int rep = 0; rep < reps; ++rep) run1();
                const auto a1 = std::chrono::steady_clock::now();
                for (int rep = 0; rep < reps; ++rep) run2();
                const auto a2 = std::chrono::steady_clock::now();
                (void)sink;
                us1 = std::chrono::duration<double, std::micro>(a1 - a0).count() / (double)reps;
                us2 = std::chrono::duration<double, std::micro>(a2 - a1).count() / (double)reps;
            };
            double gu1 = 0.0, gu2 = 0.0, dn1 = 0.0, dn2 = 0.0;
            bench_pair(2048, 128, gu1, gu2);
            bench_pair(512, 256, dn1, dn2);
            const double pgu1 = (gu1 / 128.0) * 1024.0, pgu2 = (gu2 / 128.0) * 1024.0;
            const double pdn1 = (dn1 / 256.0) * 2048.0, pdn2 = (dn2 / 256.0) * 2048.0;
            std::printf("  %-5s GU: 1row %5.1f -> 2row %5.1f us (%+.1f%%) | DN: 1row %5.1f -> 2row %5.1f us (%+.1f%%)\n",
                        bn2[i], pgu1, pgu2, 100.0 * (pgu2 - pgu1) / pgu1,
                        pdn1, pdn2, 100.0 * (pdn2 - pdn1) / pdn1);
        }
    }
#endif
    std::printf("-- cpu-moe unit gate: %s (%d failing cases) --\n", bad == 0 ? "PASS" : "FAIL", bad);
    return bad == 0 ? 0 : 1;
}
#else
static int gxcm_run(int = 0) { return 0; }   // device pass: the host-only gate is not compiled
#endif  // !__HIP_DEVICE_COMPILE__

// ---------------------------------------------------------------- §45.1 calibration runners
static int s45_cal_run(Engine& E, const std::string& path, int maxtok, gx::ost::CalStats& cal) {
    std::ifstream in(path.c_str(), std::ios::binary);
    if (!in) { std::printf("!! cannot read %s\n", path.c_str()); return 2; }
    const std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    std::vector<int64_t> ids = gxsrv::g_tok.encode(text, true);
    if (maxtok > 0 && (int)ids.size() > maxtok) ids.resize((size_t)maxtok);
    if (ids.empty()) { std::printf("!! calibration text tokenized to 0 ids\n"); return 2; }
    cal.init(g_nlayers);
    prefill::pfch::pf_set_cal(&cal);
    double ms = 0.0;
    const int rc = prefill::pfch::pf_chunk_run_at(E, ids.data(), (int)ids.size(), g_prefill_chunk, 0, &ms);
    prefill::pfch::pf_set_cal(nullptr);
    if (rc) { std::printf("!! calibration prefill rc=%d\n", rc); return 3; }
    int nz = 0;
    for (size_t k = 0; k < cal.hits.size(); ++k) nz += cal.hits[k] != 0;
    std::printf("calibration: %zu tokens, %d layers, %d nonzero experts, %.2f s (%.1f tok/s)\n",
                ids.size(), cal.nlayers, nz, ms / 1000.0,
                ms > 0 ? 1000.0 * (double)ids.size() / ms : 0.0);
    return 0;
}

// Live held-out E[max(n0,n1)] under both the parity and the active (Max-Cut) ownership.
// 45.1-fix: the metric is per token: for every (token, layer) sample, n0 = #selected experts on
// GPU0, and the routing cost is max(n0, 10-n0) -- not max(summed hits per layer).
static std::vector<int> g_bal_lay;   // one entry per stored token
static std::vector<int> g_bal_ids;   // kTopK global expert ids per stored token
static void s45_bal_tap(int L, const int* ids, int nt) {
    constexpr int K = gx::ActiveSpec::kTopK;
    for (int t = 0; t < nt; ++t) {
        g_bal_lay.push_back(L);
        for (int k = 0; k < K; ++k) g_bal_ids.push_back(ids[(size_t)t * K + (size_t)k]);
    }
}
static void s45_balance_print(const gx::ost::CalStats& cal) {
    (void)cal;
    constexpr int K = gx::ActiveSpec::kTopK;
    const size_t ntok = g_bal_lay.size();
    double sp = 0.0, sm = 0.0;
    int wp = 0, wm = 0;
    for (size_t i = 0; i < ntok; ++i) {
        const int L = g_bal_lay[i];
        int n0p = 0, n0m = 0;
        for (int k = 0; k < K; ++k) {
            const int e = g_bal_ids[i * K + (size_t)k];
            if ((e & 1) == 0) ++n0p;
            const int m = g_ep2.use_maxcut
                              ? (int)g_ep2.ex_map[(size_t)L * gx::ost::kNExperts + (size_t)e]
                              : e;
            if ((m & 1) == 0) ++n0m;
        }
        const int mp = std::max(n0p, K - n0p);
        const int mm = std::max(n0m, K - n0m);
        sp += (double)mp;
        sm += (double)mm;
        wp = std::max(wp, mp);
        wm = std::max(wm, mm);
    }
    const size_t nlay = (size_t)std::max(1, g_nlayers);
    std::printf("held-out balance (per token): %zu samples over %zu tokens, "
                "mean E[max(n0,n1)] parity %.3f -> maxcut %.3f, worst %d -> %d\n",
                ntok, ntok / nlay, ntok ? sp / (double)ntok : 0.0, ntok ? sm / (double)ntok : 0.0,
                wp, wm);
}


// ============================================================================
// Wave 7D (§52): Public Portability Helpers, --model Auto-Discovery & Preflight
// ============================================================================
static std::string gx_basename(const std::string& p) {
    const size_t sl = p.find_last_of('/');
    return (sl == std::string::npos) ? p : p.substr(sl + 1);
}

static std::string gx_dirname(const std::string& p) {
    const size_t sl = p.find_last_of('/');
    if (sl == std::string::npos) return ".";
    if (sl == 0) return "/";
    return p.substr(0, sl);
}

static void gx_print_usage(const char* argv0) {
    const char* name = argv0 ? argv0 : "gfx11-engine";
    std::printf(
        "gfx11-engine v0.1.2 (RDNA3 gfx1100/gfx1101/gfx1102 dGPU lossless engine, TP=%d, layers=%d)\n"
        "Usage:\n"
        "  %s --model <path-to-gguf-or-dir> [options]\n\n"
        "Model & Drafter options:\n"
        "  --model <path>         Path to GGUF file, shard-1 (*-00001-of-0000N.gguf), or model directory\n"
        "  --ngram <path>         Optional separate PLE/n-gram GGUF shard\n"
        "  --dflash2 <path>       Optional DFlash-2 speculative drafter (.gguf / .safetensors)\n"
        "  --ostinato <path>      Optional Ostinato calibrated expert residency (.cal; ECL1/STRP)\n"
        "  --cal-merge <path>     Merge additional calibration/session .cal file (repeatable)\n"
        "  --cal-merge-weight <f> Weight for --cal-merge profiles (default 1.0)\n"
        "  --cal-save-session <p> Save post-run committed-token hit profile (.cal STRP) to path\n"
        "  --mtp <dir>            Optional MTP draft pack directory\n"
        "  --spec <K>             Speculative draft depth (0..%d)\n"
        "  --burst, --burst-exact Enable opt-in 0-ULP exact wide-burst verification (env: GX_BURST_EXACT=1)\n"
        "  --no-burst             Disable 0-ULP exact wide-burst verification (default)\n"
        "  --pack <name>          Legacy local benchmark shortcut (q2_0|iq3s|q4_35b_q4|q4_35b_q8|qfn_udq4|...)\n\n"
        "Hardware, Memory & Serving options:\n"
        "  --device <id[,id2]>    HIP device index (TP=1) or comma-separated pair (TP=2); honors HIP_VISIBLE_DEVICES\n"
        "  --threads <N>          Host CPU thread count override (default: auto physical cores = %d)\n"
        "  --cpu-moe-cold         Enable plain-RAM cold expert offload (AVX-512 / AVX2 / scalar)\n"
        "  --cpu-moe-mmap         Use zero-copy read-only GGUF mmap for static cold experts (default when --adapt-every 0)\n"
        "  --no-cpu-moe-mmap      Force mutable anonymous host-RAM copy for cold experts\n"
        "  --cpu-moe-skip-core0   Reserve physical Core 0 for OS/HIP/session threads (env: GX_CPU_MOE_SKIP_CORE0=1)\n"
        "  --kv <fp16|int8|nvfp4> KV cache precision (nvfp4 for Qwen4-35B)\n"
        "  --max-context <N>      Maximum context length (tokens)\n"
        "  --kv-resident <N>      VRAM-resident KV tokens (default: auto-sized to free VRAM w/ expert-floor guard)\n"
        "  --kv-auto <dir>        Auto VRAM -> unpaged DRAM -> NVMe KV tiering (0 SSD wear while VRAM/DRAM fits)\n"
        "  --kv-nvme-tier <dir>   Alias for --kv-auto <dir>\n"
        "  --kv-dram-only         VRAM + unpaged Tier-2 DRAM KV (0 SSD wear; bounded DramLru if small --kv-dram-mib)\n"
        "  --kv-dram-mib <M>      Per-card DRAM-LRU capacity in MiB (auto-sized from MemAvailable when omitted)\n"
        "  --kv-dc-box            Enable opt-in DC-Box exact bounding-box KV indexer when QSAIndexer is off (env: GX_KV_DC_BOX=1)\n"
        "  --no-kv-dc-box         Disable DC-Box KV indexer (default)\n"
        "  --kv-cache-dir <dir>   Persistent multi-session NVMe KV store dir (coexists with pager)\n"
        "  --kv-disk-budget-gib <G> Hard disk cap for --kv-cache-dir in GiB (default 128, 0 = disabled)\n"
        "  --kv-ttl-days <D>      Auto-prune inactive cached sessions older than D days (default 30, 0 = disabled)\n"
        "  --kv-ram-cache-gib <G> In-RAM hot multi-session LRU budget in GiB (0 = disk-only)\n"
        "  --kv-ram-cache-mib <M> In-RAM hot multi-session LRU budget in MiB (0 = disk-only)\n"
        "  --serve [host:]port    Start OpenAI-compatible HTTP server\n"
        "  --max-batch <B>        Max concurrent continuous-batching slots (1..8, default 1)\n"
        "  --prefill-batch-chunk <C> Chunked-prefill interleave size for --max-batch > 1 (default 512)\n\n"
        "Diagnostics & Selftests:\n"
        "  --batch-selftest       Verify B=4 continuous batching DIFF==0 vs B=1 + B=1,2,4,8 scaling\n"
        "  --bt-burst             Verify 0-ULP exact burst (T=16..128/64) logit + rollback parity & timing\n"
        "  --cpu-moe-selftest     Verify cold-expert CPU kernels (AVX-512 / AVX2 / scalar)\n"
        "  --cuda-moe             Enable RTX 4070 Ti Tier-2 static CUDA expert pool (dlopen libgx_cuda_moe.so)\n"
        "  --cuda-moe-device N    CUDA device index for --cuda-moe (default 0)\n"
        "  --cuda-moe-gib F       VRAM budget in GiB for --cuda-moe (default 0 = auto free - 0.8 GiB)\n"
        "  --cuda-moe-selftest    Initialize CUDA MoE bridge, print device/spill info, and exit\n"
        "  --hip-moe              Enable non-P2P secondary AMD GPU Tier-2 static HIP expert pool (dlopen libgx_hip_moe.so)\n"
        "  --hip-moe-device N     HIP device index for --hip-moe (default -1 = auto first unused HIP GPU)\n"
        "  --hip-moe-gib F        VRAM budget in GiB for --hip-moe (default 0 = auto free - 0.8 GiB)\n"
        "  --hip-moe-selftest     Initialize HIP MoE sidecar bridge, print device/spill info, and exit\n"
        "  --nvme-moe <dir>       Enable Tier-4 NVMe-to-VRAM HipFile P2P cold-expert streaming (OS-guarded)\n"
        "  --nvme-moe-ddr5-gib F  Tier-3 DDR5 cold-expert budget in GiB (<0 auto MemAvail-8GiB, 0=all T4)\n"
        "  --nvme-moe-rebuild     Force repack of cached Tier-4 .gxnvme stores in --nvme-moe dir\n"
        "  --kv-guard-selftest    Verify dynamic whole-disk OS-drive & FS-type NVMe KV safety guards\n"
        "  --kv-nvme-selftest     Verify multi-session RAM/NVMe checkpoint parity & switch latency\n"
        "  --nvme-p2p-selftest <d> Verify Stage 6 HipFile P2P / io_uring / coalescing / MakespanRouter\n"
        "  --iq-kquant-selftest   Verify GPU native quant kernels\n"
        "  --serve-selftest       Verify HTTP server & Tail-Replay prefix reuse\n"
        "  --help, -h             Show this message\n",
        gx::ActiveSpec::kTP, gx::ActiveSpec::kLayers, name, gx::tp2::kMaxT - 1,
        gx::host_physical_cores());
}

static bool gx_mem_available_bytes(uint64_t& out_bytes) {
    if (const char* sim = std::getenv("GX_PREFLIGHT_SIM_MEMAVAIL_MIB")) {
        if (*sim) {
            const long long mb = std::atoll(sim);
            out_bytes = (mb > 0) ? ((uint64_t)mb << 20) : 0ULL;
            return true;
        }
    }
    FILE* f = std::fopen("/proc/meminfo", "r");
    if (!f) return false;
    char line[256];
    uint64_t mem_avail_kb = 0;
    uint64_t mem_free_kb = 0;
    bool got_avail = false, got_free = false;
    while (std::fgets(line, sizeof(line), f)) {
        unsigned long long kb = 0;
        if (std::sscanf(line, "MemAvailable: %llu kB", &kb) == 1) {
            mem_avail_kb = (uint64_t)kb;
            got_avail = true;
            break;
        }
        if (std::sscanf(line, "MemFree: %llu kB", &kb) == 1) {
            mem_free_kb = (uint64_t)kb;
            got_free = true;
        }
    }
    std::fclose(f);
    if (got_avail) { out_bytes = mem_avail_kb * 1024ULL; return true; }
    if (got_free) { out_bytes = mem_free_kb * 1024ULL; return true; }
    return false;
}

static bool gx_parse_shard_pattern(const std::string& path, std::string& prefix, int& idx, int& total) {
    // Matches trailing "-XXXXX-of-YYYYY.gguf" (20 chars before end).
    static constexpr size_t kSufLen = 20;
    if (path.size() <= kSufLen) return false;
    const size_t base = path.size() - kSufLen;
    if (path[base] != '-' || path.compare(base + 6, 4, "-of-") != 0 ||
        path.compare(base + 15, 5, ".gguf") != 0) {
        return false;
    }
    auto parse5 = [&](size_t off, int& out) -> bool {
        int v = 0;
        for (int k = 0; k < 5; ++k) {
            const char c = path[off + (size_t)k];
            if (c < '0' || c > '9') return false;
            v = v * 10 + (c - '0');
        }
        out = v;
        return true;
    };
    if (!parse5(base + 1, idx) || !parse5(base + 10, total)) return false;
    if (total < 1 || total > 8 || idx < 1 || idx > total) return false;
    prefix = path.substr(0, base);
    return true;
}

static bool gx_discover_model_shards(const std::string& model_arg, std::vector<std::string>& out,
                                     std::string& err) {
    out.clear();
    struct stat st{};
    if (::stat(model_arg.c_str(), &st) != 0) {
        err = "model path not found: " + model_arg + " (" + std::strerror(errno) + ")";
        return false;
    }
    std::string seed = model_arg;
    if (S_ISDIR(st.st_mode)) {
        std::vector<std::string> all_gguf, shard1_gguf, main_gguf;
        DIR* dp = ::opendir(model_arg.c_str());
        if (!dp) {
            err = "cannot open model directory: " + model_arg;
            return false;
        }
        while (struct dirent* de = ::readdir(dp)) {
            std::string nm(de->d_name);
            if (nm.size() <= 5 || nm.compare(nm.size() - 5, 5, ".gguf") != 0) continue;
            std::string full = model_arg;
            if (!full.empty() && full.back() != '/') full.push_back('/');
            full += nm;
            all_gguf.push_back(full);
            if (nm.find("-00001-of-") != std::string::npos) shard1_gguf.push_back(full);
            if (nm.find("ngram") == std::string::npos && nm.find("dflash") == std::string::npos) {
                main_gguf.push_back(full);
            }
        }
        ::closedir(dp);
        std::sort(shard1_gguf.begin(), shard1_gguf.end());
        std::sort(main_gguf.begin(), main_gguf.end());
        if (shard1_gguf.size() == 1) {
            seed = shard1_gguf[0];
        } else if (main_gguf.size() == 1) {
            seed = main_gguf[0];
        } else {
            err = "ambiguous or empty model directory '" + model_arg +
                  "'; pass the exact .gguf or -00001-of-0000N.gguf file to --model";
            return false;
        }
    }

    std::string pfx;
    int idx = 0, total = 0;
    if (gx_parse_shard_pattern(seed, pfx, idx, total)) {
        for (int s = 1; s <= total; ++s) {
            char buf[32];
            std::snprintf(buf, sizeof(buf), "-%05d-of-%05d.gguf", s, total);
            const std::string sp = pfx + buf;
            if (::access(sp.c_str(), R_OK) != 0) {
                err = "auto-discovered shard missing or unreadable: " + sp;
                return false;
            }
            out.push_back(sp);
        }
        return true;
    }
    if (::access(seed.c_str(), R_OK) != 0) {
        err = "model file unreadable: " + seed;
        return false;
    }
    out.push_back(seed);
    return true;
}

static std::string gx_find_sibling_ngram(const std::string& model_shard) {
    const std::string dir = gx_dirname(model_shard);
    DIR* dp = ::opendir(dir.c_str());
    if (!dp) return "";
    std::vector<std::string> hits;
    while (struct dirent* de = ::readdir(dp)) {
        std::string nm(de->d_name);
        if (nm.size() > 5 && nm.compare(nm.size() - 5, 5, ".gguf") == 0 &&
            nm.find("ngram") != std::string::npos) {
            hits.push_back((dir == "/" ? "/" : dir + "/") + nm);
        }
    }
    ::closedir(dp);
    std::sort(hits.begin(), hits.end());
    return (hits.size() == 1) ? hits[0] : std::string();
}

static bool gx_probe_odirect_dir(const std::string& dir, std::string& err) {
    const std::string anc = gxt3::find_existing_ancestor(dir);
    struct statfs sf{};
    if (::statfs(anc.c_str(), &sf) == 0) {
        const unsigned long ft = (unsigned long)sf.f_type;
        if (ft == 0x01021994UL || ft == 0x858458f6UL) {
            err = "filesystem at '" + anc +
                  "' is RAM-backed tmpfs/ramfs (not a dedicated NVMe block filesystem); "
                  "stage NVMe KV on a dedicated ext4/xfs NVMe mount";
            return false;
        }
    }
#if defined(O_TMPFILE)
    const int fd = ::open(anc.c_str(), O_TMPFILE | O_RDWR | O_DIRECT, 0600);
    if (fd >= 0) {
        void* pbuf = nullptr;
        bool wok = true;
        int werr = 0;
        if (::posix_memalign(&pbuf, 4096, 4096) == 0 && pbuf) {
            std::memset(pbuf, 0, 4096);
            const ssize_t nw = ::pwrite(fd, pbuf, 4096, 0);
            if (nw != 4096) { wok = false; werr = errno; }
            std::free(pbuf);
        }
        ::close(fd);
        if (!wok && werr == EINVAL) {
            err = "filesystem at '" + anc +
                  "' rejected 4 KiB O_DIRECT pwrite (EINVAL); "
                  "stage NVMe KV on a dedicated ext4/xfs NVMe mount";
            return false;
        }
        return true;
    }
    if (errno == EINVAL) {
        err = "filesystem at '" + anc +
              "' does not support O_DIRECT (e.g. tmpfs/FUSE/overlayfs); "
              "stage NVMe KV on a dedicated ext4/xfs NVMe mount";
        return false;
    }
    // EOPNOTSUPP / EISDIR / EACCES: O_TMPFILE may not be supported on some kernels/FSes;
    // do not create any directory entry during preflight.
#endif
    return true;
}

static int gx_kv_guard_selftest(const std::string& allow_dir) {
    std::printf("\n-- Wave 7D (§52) dynamic whole-disk OS-drive & FS-type KV guard selftest --\n");
    int fail = 0;
    auto chk = [&](bool cond, const char* name, const std::string& detail) {
        std::printf("  [%s] %-48s %s\n", cond ? "PASS" : "FAIL", name, detail.c_str());
        if (!cond) ++fail;
    };

    struct stat st_root{};
    const bool root_ok = (::stat("/", &st_root) == 0);
    const std::string root_disk = root_ok ? gxt3::resolve_block_disk(st_root.st_dev) : std::string();
    chk(root_ok && !root_disk.empty(), "resolve '/' whole-disk via /sys/dev/block",
        "root_disk=" + root_disk);

    // 1. Live refusals on BOTH kv_tier3_pager and kv_nvme_store (0 files/dirs created).
    const char* home_env = std::getenv("HOME");
    const std::string home_base = (home_env && *home_env) ? std::string(home_env) : std::string("/home");
    const std::string home_probe = home_base + "/gx_kv_guard_must_not_exist";
    const char* bad_paths[] = {"/", "/home", home_probe.c_str(), "/boot/efi", "/boot/efi/sub",
                               "/var/../etc"};
    for (const char* bp : bad_paths) {
        std::string e1, e2;
        const bool ok1 = gxt3::kv_dir_is_safe(bp, false, e1, false);
        const bool ok2 = gxnvme::kv_dir_is_safe(bp, false, e2, false);
        chk(!ok1 && !ok2, (std::string("reject ") + bp).c_str(), e1);
    }
    struct stat st_chk{};
    chk(::stat(home_probe.c_str(), &st_chk) != 0, "0 files/dirs created on refusal",
        home_probe + " absent");

    // 2. Policy unit tests: OS whole-disk sibling partition refusal & separate nvme0n1 acceptance.
    {
        const std::string os_disk = "/sys/devices/pci0/nvme/nvme1/nvme1n1";
        const std::string os_p2   = os_disk + "/nvme1n1p2";
        const std::string os_p3   = os_disk + "/nvme1n1p3";
        const std::string os_efi  = os_disk + "/nvme1n1p1";
        const std::string sc_disk = "/sys/devices/pci1/nvme/nvme0/nvme0n1";
        const std::string sc_p2   = sc_disk + "/nvme0n1p2";
        std::string e1, e2;
        const bool sib1 = gxt3::kv_dev_policy_check(
            makedev(259, 3), os_p3, os_disk,
            makedev(259, 2), os_p2, os_disk,
            true, makedev(259, 2), os_p2, os_disk,
            true, makedev(259, 1), os_efi, os_disk,
            false, "/mnt/os_sibling", e1);
        const bool sib2 = gxnvme::kv_dev_policy_check(
            makedev(259, 3), os_p3, os_disk,
            makedev(259, 2), os_p2, os_disk,
            true, makedev(259, 2), os_p2, os_disk,
            true, makedev(259, 1), os_efi, os_disk,
            false, "/mnt/os_sibling", e2);
        chk(!sib1 && !sib2, "reject sibling partition on OS whole-disk", e1);

        std::string e3, e4;
        const bool sep1 = gxt3::kv_dev_policy_check(
            makedev(259, 8), sc_p2, sc_disk,
            makedev(259, 2), os_p2, os_disk,
            true, makedev(259, 2), os_p2, os_disk,
            true, makedev(259, 1), os_efi, os_disk,
            false, "/mnt/nvme_scratch", e3);
        const bool sep2 = gxnvme::kv_dev_policy_check(
            makedev(259, 8), sc_p2, sc_disk,
            makedev(259, 2), os_p2, os_disk,
            true, makedev(259, 2), os_p2, os_disk,
            true, makedev(259, 1), os_efi, os_disk,
            false, "/mnt/nvme_scratch", e4);
        chk(sep1 && sep2, "permit separate nvme0n1 scratch disk", sc_disk + " != " + os_disk);
    }

    // 3. Forbidden FS magics (NTFS, NTFS3, FUSE, VFAT) vs ext4 acceptance.
    {
        const struct { unsigned long m; const char* n; bool forbid; } cases[] = {
            {0x5346544eUL, "NTFS", true},
            {0x7366746eUL, "NTFS3", true},
            {0x65735546UL, "FUSE/NTFS", true},
            {0x4d44UL,     "VFAT/FAT32", true},
            {0xEF53UL,     "EXT4", false},
        };
        for (const auto& c : cases) {
            std::string f1, f2;
            const bool r1 = gxt3::is_forbidden_fs_magic(c.m, f1);
            const bool r2 = gxnvme::is_forbidden_fs_magic(c.m, f2);
            chk(r1 == c.forbid && r2 == c.forbid,
                (std::string(c.forbid ? "reject fs magic " : "permit fs magic ") + c.n).c_str(),
                r1 ? ("blocked=" + f1) : "allowed");
        }
    }

    // 4. Live separate scratch disk check (default /mnt/nvme_scratch if present).
    std::string live_ok = allow_dir;
    if (live_ok.empty() && ::access("/mnt/nvme_scratch", R_OK) == 0) live_ok = "/mnt/nvme_scratch";
    if (!live_ok.empty()) {
        struct stat st_sc{};
        const bool st_ok = (::stat(live_ok.c_str(), &st_sc) == 0);
        const std::string sc_disk = st_ok ? gxt3::resolve_block_disk(st_sc.st_dev) : std::string();
        std::string e1, e2, e3;
        const bool ok1 = gxt3::kv_dir_is_safe(live_ok, false, e1, false);
        const bool ok2 = gxnvme::kv_dir_is_safe(live_ok, false, e2, false);
        const bool od  = gx_probe_odirect_dir(live_ok, e3);
        chk(ok1 && ok2 && od && sc_disk != root_disk,
            ("permit live scratch " + live_ok).c_str(),
            "disk=" + sc_disk + (ok1 && ok2 && od ? " (O_DIRECT ok)" : (" err=" + e1 + e2 + e3)));
    }

    std::printf("-- kv-guard selftest: %s (%d failing checks) --\n", fail == 0 ? "PASS" : "FAIL", fail);
    return fail == 0 ? 0 : 1;
}

// Stage 6 Wave 6.2: Self-contained hardware certification gate for unified NVMe transport
// (Branch B HipFileP2pTransport + Branch A IoUringBounceTransport + IoUringBulkDirect +
// HKV-inspired lossless coalesce_page_runs + OstinatoMakespanRouter + NvmeIoArbiter).
static int gx_nvme_p2p_selftest(const std::string& dir_arg, int req_dev0, int req_dev1) {
#if !defined(__HIP_DEVICE_COMPILE__) && defined(__linux__)
    int fail = 0;
    auto chk = [&](bool ok, const char* what, const std::string& detail) {
        std::printf("  [%s] %-42s : %s\n", ok ? "PASS" : "FAIL", what, detail.c_str());
        if (!ok) ++fail;
    };

    const std::string dir = dir_arg.empty() ? std::string("/mnt/nvme_scratch/tmp_nvme_p2p_selftest") : dir_arg;
    std::printf("=== Stage 6 Wave 6.2 NVMe P2P / io_uring / MakespanRouter Selftest ===\n");
    std::printf("  dir: %s\n", dir.c_str());

    // 1. OS-drive refusal + scratch dir acceptance
    {
        std::string e_root, e_dir;
        const bool root_refused = !gx::nvme::nvme_dir_is_safe("/", false, e_root, false, false);
        const bool dir_ok = gx::nvme::nvme_dir_is_safe(dir, false, e_dir, true, true);
        chk(root_refused, "refuse OS root '/'", root_refused ? e_root : "UNEXPECTED ALLOW");
        chk(dir_ok, "permit scratch dir (O_DIRECT)", dir_ok ? "ok" : e_dir);
        if (!dir_ok) return 1;
    }

    // 2. Lossless sparse page run coalescing (HKV-inspired)
    {
        std::vector<gx::nvme::SparsePageReq> reqs = {
            {42, 3}, {10, 0}, {11, 1}, {13, 2}, {13, 5}, {16, 4}, {40, 6}, {41, 7}
        };
        auto runs = gx::nvme::coalesce_page_runs(reqs, 4096u, /*max_gap_pages=*/1u, 512u * 1024u);
        // Expected runs: [10..13] (4 pg, 1 gap at 12, 3 valid, 4 reqs incl dup 13), [16..16] (1 pg), [40..42] (3 pg, 0 gap)
        const bool c_ok = (runs.size() == 3u &&
                           runs[0].start_page == 10u && runs[0].num_pages == 4u && runs[0].gap_pages == 1u && runs[0].req_count == 4u &&
                           runs[1].start_page == 16u && runs[1].num_pages == 1u && runs[1].gap_pages == 0u &&
                           runs[2].start_page == 40u && runs[2].num_pages == 3u && runs[2].gap_pages == 0u);
        chk(c_ok, "coalesce_page_runs (1-pg bridge + dup)",
            "runs=" + std::to_string(runs.size()) + " r0=[" + std::to_string(runs[0].start_page) + "+" +
            std::to_string(runs[0].num_pages) + ",gap=" + std::to_string(runs[0].gap_pages) + "]");

        // Verify 512 KiB max-run cap splits 200 contiguous 4 KiB pages into 128 + 72
        std::vector<gx::nvme::SparsePageReq> big;
        big.reserve(200);
        for (uint32_t p = 0; p < 200u; ++p) big.push_back({p, p});
        auto bruns = gx::nvme::coalesce_page_runs(big, 4096u, 1u, 512u * 1024u);
        const bool b_ok = (bruns.size() == 2u && bruns[0].num_pages == 128u && bruns[1].num_pages == 72u);
        chk(b_ok, "coalesce_page_runs (512 KiB split cap)",
            "runs=" + std::to_string(bruns.size()) + " sizes=" +
            (bruns.size() >= 2 ? (std::to_string(bruns[0].num_pages) + "+" + std::to_string(bruns[1].num_pages)) : "bad"));
    }

    // 3. OstinatoMakespanRouter + NvmeIoArbiter shared T710 queue-credit check
    {
        gx::nvme_router::OstinatoMakespanRouter rt_b(gx::nvme_router::HardwareProfile::default_backend_b_p2p());
        gx::nvme_router::OstinatoMakespanRouter rt_a(gx::nvme_router::HardwareProfile::default_backend_a_bounce(false));
        gx::nvme_router::LayerDemand d{};
        d.layer = 0; d.T = 4; d.quant_type = 21u;  // IQ3_S
        d.expert_bytes = 4ULL << 20;
        d.n_t1 = 12; d.n_t2 = 4; d.n_t3 = 6; d.n_t4 = 8;
        auto pb = rt_b.plan_layer(d);
        auto pa = rt_a.plan_layer(d);

        gx::nvme::NvmeIoArbiter arb;
        arb.begin_kv(8u);
        arb.begin_moe(4u);
        const double kv_sh = arb.kv_bw_share();
        rt_b.set_kv_nvme_pressure(kv_sh);
        auto pb_kv = rt_b.plan_layer(d);
        arb.end_kv(8u, 32768u);
        arb.end_moe(4u, 4ULL << 20);
        rt_b.set_kv_nvme_pressure(arb.kv_bw_share());

        gx::nvme_router::SpecWidthQuery sq{};
        sq.alpha_accept = 0.65; sq.max_K = 7; sq.p_t1 = 0.25; sq.p_t2 = 0.08; sq.p_t3 = 0.32; sq.p_t4 = 0.35;
        auto kd = rt_b.recommend_spec_width(sq);

        const bool r_ok = (pb.n_p1 >= pa.n_p1 && pb.makespan_us > 0.0 &&
                           kv_sh > 0.40 && pb_kv.t_nvme_io_us > pb.t_nvme_io_us &&
                           arb.kv_bw_share() == 0.0 && kd.throttled_by_nvme && kd.recommended_K < sq.max_K);
        char rbuf[256];
        std::snprintf(rbuf, sizeof(rbuf), "P2P n_p1=%d/%d mk=%.0fus vs bounce n_p1=%d mk=%.0fus | kv_sh=%.2f mk=%.0fus | K*=%d",
                      pb.n_p1, d.n_t4, pb.makespan_us, pa.n_p1, pa.makespan_us, kv_sh, pb_kv.makespan_us, kd.recommended_K);
        chk(r_ok, "OstinatoMakespanRouter + NvmeIoArbiter", rbuf);
    }

    // 4. Write temporary 256 MiB Tier-4 NvmeExpertStore (64 x 4 MiB experts w/ IEEE CRC32)
    const std::string pack_name = "selftest_exp_256m.gxne";
    const std::string pack_path = dir + "/" + pack_name;
    const std::string wr_path   = dir + "/selftest_p2p_wr_64m.bin";
    const std::string bulk_path = dir + "/selftest_bulk_64m.bin";
    auto cleanup_files = [&]() {
        ::unlink(pack_path.c_str());
        ::unlink(wr_path.c_str());
        ::unlink(bulk_path.c_str());
    };

    const uint32_t kNExp = 64u;
    const size_t kExpBytes = 4ULL << 20;  // 4 MiB/expert -> 256 MiB pack
    std::vector<uint32_t> expect_crc(kNExp, 0u);
    {
        // Build 64 distinct deterministic 4 MiB expert payloads in a 256 MiB anon mmap buffer, write atomically, then unmap.
        const size_t total_raw = (size_t)kNExp * kExpBytes;
        void* raw = ::mmap(nullptr, total_raw, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (raw == MAP_FAILED) {
            chk(false, "alloc 256 MiB writer buf", "mmap failed");
            return 1;
        }
        std::vector<gx::nvme::ExpertWriteSpec> specs(kNExp);
        const size_t gb = (1ULL << 20), ub = (1ULL << 20), db = (2ULL << 20);
        for (uint32_t i = 0; i < kNExp; ++i) {
            uint8_t* ep = static_cast<uint8_t*>(raw) + (size_t)i * kExpBytes;
            uint32_t* u32 = reinterpret_cast<uint32_t*>(ep);
            const uint32_t seed = 0x5A3C0001u ^ (i * 2654435761u);
            for (size_t w = 0; w < kExpBytes / 4u; ++w) {
                u32[w] = seed ^ static_cast<uint32_t>(w * 2246822519u);
            }
            specs[i].layer      = i / 16u;
            specs[i].local_exp  = i % 16u;
            specs[i].gate_raw   = ep;            specs[i].gate_bytes = (uint32_t)gb; specs[i].gate_type = 12u; specs[i].gate_rb = 1024u;
            specs[i].up_raw     = ep + gb;       specs[i].up_bytes   = (uint32_t)ub; specs[i].up_type   = 12u; specs[i].up_rb   = 1024u;
            specs[i].down_raw   = ep + gb + ub;  specs[i].down_bytes = (uint32_t)db; specs[i].down_type = 12u; specs[i].down_rb = 1024u;
        }
        gx::nvme::NvmeStoreModelMeta meta{};
        meta.rank = 0; meta.n_layers = 4; meta.n_loc_exp = 16;
        meta.embd = 2560; meta.moe_inter = 1280; meta.top_k = 8;
        meta.model_tag = "stage6_selftest";
        std::string werr;
        std::vector<gx::nvme::NvmeExpertDesc> out_descs;
        const bool wok = gx::nvme::NvmeExpertStoreWriter::write_store(
            dir, pack_name, meta, specs, /*compute_crc=*/true, /*allow_tmp_selftest=*/false, werr, &out_descs);
        ::munmap(raw, total_raw);
        if (wok && out_descs.size() == kNExp) {
            for (uint32_t i = 0; i < kNExp; ++i) expect_crc[i] = out_descs[i].crc32;
        }
        chk(wok && out_descs.size() == kNExp, "NvmeExpertStoreWriter (256 MiB pack)",
            wok ? "64 x 4 MiB atomic" : werr);
        if (!wok) { cleanup_files(); return 1; }
    }

    gx::nvme::NvmeExpertStore store;
    std::string serr;
    const bool s_open = store.open(pack_path, /*require_odirect=*/true, serr);
    chk(s_open && store.num_experts() == kNExp, "NvmeExpertStore::open (O_DIRECT)",
        s_open ? ("experts=" + std::to_string(store.num_experts()) + " odirect=" + (store.is_odirect() ? "1" : "0")) : serr);
    if (!s_open) { cleanup_files(); return 1; }

    // 5. Branch A: IoUringBounceTransport (SQPOLL=true, plain anon mmap, 0 B GPU-pinned RAM)
    {
        gx::nvme::IoUringBounceConfig ucfg{};
        ucfg.num_slots = 16u; ucfg.slot_bytes = 4ULL << 20;
        ucfg.chunk_bytes = 512u * 1024u; ucfg.enable_sqpoll = true;
        gx::nvme::IoUringBounceTransport ut(ucfg);
        std::string uerr;
        bool uok = ut.open_store(store.fd(), store.file_size(), uerr);
        uint32_t crc_bad = 0u;
        double gbs = 0.0;
        if (uok) {
            std::vector<gx::nvme::NvmeReadReq> reqs(kNExp);
            for (uint32_t i = 0; i < kNExp; ++i) {
                reqs[i] = store.make_read_req((int32_t)i, i, i);
            }
            // Timed pure I/O pass (CRC verified in separate pass outside timed loop)
            const uint64_t t0 = gx::nvme::mono_now_ns();
            uint32_t sub = 0u, done = 0u;
            std::vector<gx::nvme::NvmeReadCompletion> comps(16);
            while (done < kNExp) {
                if (sub < kNExp) {
                    int e = 0;
                    int n = ut.submit_batch(reqs.data() + sub, (int)std::min<uint32_t>(8u, kNExp - sub), e);
                    if (n < 0) { uok = false; break; }
                    sub += (uint32_t)n;
                }
                int e = 0;
                int nc = ut.poll_completions(comps.data(), (int)comps.size(), 1, e);
                if (nc < 0) { uok = false; break; }
                for (int c = 0; c < nc; ++c) {
                    if (comps[c].err_no != 0) uok = false;
                    ut.release_slot(comps[c].slot_idx);
                    ++done;
                }
            }
            const double sec = (double)(gx::nvme::mono_now_ns() - t0) * 1e-9;
            gbs = (sec > 1e-6) ? ((double)(kNExp * kExpBytes) / (sec * 1e9)) : 0.0;

            // Separate CRC verification pass over all 64 experts
            sub = 0u; done = 0u;
            while (uok && done < kNExp) {
                if (sub < kNExp) {
                    int e = 0;
                    int n = ut.submit_batch(reqs.data() + sub, (int)std::min<uint32_t>(8u, kNExp - sub), e);
                    if (n < 0) { uok = false; break; }
                    sub += (uint32_t)n;
                }
                int e = 0;
                int nc = ut.poll_completions(comps.data(), (int)comps.size(), 1, e);
                if (nc < 0) { uok = false; break; }
                for (int c = 0; c < nc; ++c) {
                    const uint32_t idx = (uint32_t)comps[c].user_tag;
                    const uint32_t got = gx::nvme::crc32_ieee(comps[c].host_ptr, kExpBytes);
                    if (comps[c].err_no != 0 || got != expect_crc[idx]) ++crc_bad;
                    ut.release_slot(comps[c].slot_idx);
                    ++done;
                }
            }
        }
        auto caps = ut.caps();
        ut.shutdown();
        char buf[160];
        std::snprintf(buf, sizeof(buf), "%.2f GB/s (256 MiB, sqpoll=%d, regbuf=%d, crc_bad=%u, 0 B gpu-pin)",
                      gbs, caps.uses_sqpoll ? 1 : 0, caps.uses_registered_bufs ? 1 : 0, crc_bad);
        chk(uok && crc_bad == 0u, "Branch A IoUringBounceTransport", buf);
    }

    // 6. Branch B: HipFileP2pTransport (strict P2P RD + WR on GPU 0 [& GPU 1 if TP=2], 0 B POSIX)
    {
        std::string ais_reason;
        const bool ais_ok = gx::nvme::HipFileP2pTransport::kernel_ais_ready(ais_reason);
        if (!ais_ok) {
            chk(true, "Branch B HipFileP2pTransport (skipped)", ais_reason);
        } else {
            int ndev = 0;
            GXH(hipGetDeviceCount(&ndev));
            std::vector<int> gpus;
            gpus.push_back((req_dev0 >= 0 && req_dev0 < ndev) ? req_dev0 : 0);
            if constexpr (gx::ActiveSpec::kTP > 1) {
                const int d1 = (req_dev1 >= 0 && req_dev1 < ndev) ? req_dev1 : 1;
                if (d1 < ndev && d1 != gpus[0]) gpus.push_back(d1);
            }

            const size_t kVramBuf = 64ULL << 20;  // 16 x 4 MiB
            void* pin_chk = nullptr;
            GXH(hipHostMalloc(&pin_chk, kVramBuf, hipHostMallocPortable));

            gx::nvme::HipFileP2pConfig hcfg{};
            hcfg.strict_p2p = true; hcfg.prefer_batch_api = true; hcfg.max_batch_nr = 32u;
            gx::nvme::HipFileP2pTransport ht(hcfg);
            std::string herr;
            bool hok = ht.open_store(store.fd(), store.file_size(), herr);
            uint32_t rd_bad = 0u, wr_bad = 0u;

            for (int dev : gpus) {
                if (!hok) break;
                GXH(hipSetDevice(dev));
                void* dvram = nullptr;
                GXH(hipMalloc(&dvram, kVramBuf));
                if (!ht.register_vram_buffer(dvram, kVramBuf, herr)) {
                    (void)hipFree(dvram);
                    hok = false;
                    break;
                }
                // Direct NVMe -> VRAM kBatchRead across all 64 experts (4 x 64 MiB rounds)
                const uint64_t t0 = gx::nvme::mono_now_ns();
                for (uint32_t r0 = 0; hok && r0 < kNExp; r0 += 16u) {
                    gx::nvme::NvmeReadReq bq[16];
                    for (uint32_t k = 0; k < 16u; ++k) {
                        bq[k] = store.make_read_req((int32_t)(r0 + k), r0 + k, r0 + k, dev,
                                                    dvram, (int64_t)((size_t)k * kExpBytes));
                    }
                    int e = 0;
                    int ns = ht.submit_batch(bq, 16, e);
                    if (ns != 16) { hok = false; break; }
                    int got = 0;
                    gx::nvme::NvmeReadCompletion cs[16];
                    while (got < 16) {
                        int nc = ht.poll_completions(cs, 16, 1, e);
                        if (nc < 0) { hok = false; break; }
                        for (int i = 0; i < nc; ++i) if (cs[i].err_no != 0) hok = false;
                        got += nc;
                    }
                }
                const double rd_sec = (double)(gx::nvme::mono_now_ns() - t0) * 1e-9;
                const double rd_gbs = (rd_sec > 1e-6) ? ((double)(kNExp * kExpBytes) / (rd_sec * 1e9)) : 0.0;

                // Verify last 16 experts (48..63) via pinned D2H (GUARDRAILS §1.9)
                GXH(hipMemcpy(pin_chk, dvram, kVramBuf, hipMemcpyDeviceToHost));
                for (uint32_t k = 0; k < 16u; ++k) {
                    const uint32_t got = gx::nvme::crc32_ieee(static_cast<const uint8_t*>(pin_chk) + (size_t)k * kExpBytes, kExpBytes);
                    if (got != expect_crc[48u + k]) ++rd_bad;
                }

                // Direct VRAM -> NVMe striped write (64 MiB @ 4 MiB x QD=16) + readback check
                int wfd = ::open(wr_path.c_str(), O_CREAT | O_TRUNC | O_RDWR | O_DIRECT, 0644);
                gx::nvme::hipfile_abi::Handle wfh = nullptr;
                double wr_gbs = 0.0;
                if (wfd < 0 || !ht.register_fd(wfd, wfh, herr)) {
                    hok = false;
                } else {
                    int we = 0;
                    const uint64_t tw0 = gx::nvme::mono_now_ns();
                    bool w_ok = ht.p2p_xfer_vram_striped(wfh, dvram, 0, 0, kVramBuf, /*is_write=*/true,
                                                         4ULL << 20, 16u, we);
                    const double wr_sec = (double)(gx::nvme::mono_now_ns() - tw0) * 1e-9;
                    wr_gbs = (wr_sec > 1e-6) ? ((double)kVramBuf / (wr_sec * 1e9)) : 0.0;
                    if (!w_ok) hok = false;
                    // Clear VRAM and read back via direct P2P to prove zero corruption
                    GXH(hipMemset(dvram, 0, kVramBuf));
                    GXH(hipDeviceSynchronize());
                    if (hok && !ht.p2p_xfer_vram_striped(wfh, dvram, 0, 0, kVramBuf, /*is_write=*/false,
                                                         4ULL << 20, 16u, we))
                        hok = false;
                    GXH(hipMemcpy(pin_chk, dvram, kVramBuf, hipMemcpyDeviceToHost));
                    for (uint32_t k = 0; k < 16u; ++k) {
                        const uint32_t got = gx::nvme::crc32_ieee(static_cast<const uint8_t*>(pin_chk) + (size_t)k * kExpBytes, kExpBytes);
                        if (got != expect_crc[48u + k]) ++wr_bad;
                    }
                    ht.deregister_fd(wfh);
                }
                if (wfd >= 0) ::close(wfd);
                ht.deregister_vram_buffer(dvram);
                GXH(hipFree(dvram));

                char gbuf[180];
                std::snprintf(gbuf, sizeof(gbuf), "GPU%d RD %.2f GB/s (crc_bad=%u) | WR %.2f GB/s (crc_bad=%u)",
                              dev, rd_gbs, rd_bad, wr_gbs, wr_bad);
                chk(hok && rd_bad == 0u && wr_bad == 0u, "Branch B HipFileP2pTransport RD/WR", gbuf);
            }

            uint64_t r_nvfs = 0, r_pos = 0, w_nvfs = 0, w_pos = 0;
            const bool l3_ok = hok && ht.verify_strict_p2p_rw_stats(r_nvfs, r_pos, w_nvfs, w_pos) &&
                               (r_nvfs > 0u && w_nvfs > 0u && r_pos == 0u && w_pos == 0u);
            char lbuf[160];
            std::snprintf(lbuf, sizeof(lbuf), "n_nvfs_rd=%llu n_posix_rd=%llu | n_nvfs_wr=%llu n_posix_wr=%llu",
                          (unsigned long long)r_nvfs, (unsigned long long)r_pos,
                          (unsigned long long)w_nvfs, (unsigned long long)w_pos);
            chk(l3_ok, "HipFile L3 strict P2P (0 POSIX)", lbuf);

            ht.shutdown();
            GXH(hipHostFree(pin_chk));
        }
    }

    // 7. IoUringBulkDirect (SessionStore .kvdat engine): 64 MiB striped O_DIRECT WR + RD
    {
        const size_t kBulk = 64ULL << 20;
        void* abuf = nullptr;
        void* bbuf = nullptr;
        bool ok = (::posix_memalign(&abuf, 4096u, kBulk) == 0 && ::posix_memalign(&bbuf, 4096u, kBulk) == 0);
        double wr_gbs = 0.0, rd_gbs = 0.0;
        uint32_t crc_bad = 0u;
        bool sqp = false;
        if (ok) {
            uint32_t* u = static_cast<uint32_t*>(abuf);
            for (size_t i = 0; i < kBulk / 4u; ++i) u[i] = static_cast<uint32_t>(i * 2654435761u ^ 0x13579BDFu);
            const uint32_t exp = gx::nvme::crc32_ieee(abuf, kBulk);
            int fd = ::open(bulk_path.c_str(), O_CREAT | O_TRUNC | O_RDWR | O_DIRECT, 0644);
            if (fd < 0) {
                ok = false;
            } else {
                gx::nvme::IoUringBulkDirect ubulk;
                (void)ubulk.init(true, 512u * 1024u, 16u);
                sqp = ubulk.sqpoll_active();
                const uint64_t tw0 = gx::nvme::mono_now_ns();
                ok = ubulk.write_all(fd, abuf, kBulk, 0, true);
                const double wsec = (double)(gx::nvme::mono_now_ns() - tw0) * 1e-9;
                wr_gbs = (wsec > 1e-6) ? ((double)kBulk / (wsec * 1e9)) : 0.0;
                if (ok) {
                    const uint64_t tr0 = gx::nvme::mono_now_ns();
                    ok = ubulk.read_all(fd, bbuf, kBulk, 0, true);
                    const double rsec = (double)(gx::nvme::mono_now_ns() - tr0) * 1e-9;
                    rd_gbs = (rsec > 1e-6) ? ((double)kBulk / (rsec * 1e9)) : 0.0;
                }
                if (ok && gx::nvme::crc32_ieee(bbuf, kBulk) != exp) crc_bad = 1u;
                ubulk.shutdown();
                ::close(fd);
            }
        }
        if (abuf) std::free(abuf);
        if (bbuf) std::free(bbuf);
        char buf[160];
        std::snprintf(buf, sizeof(buf), "WR %.2f GB/s | RD %.2f GB/s (64 MiB, sqpoll=%d, crc_bad=%u)",
                      wr_gbs, rd_gbs, sqp ? 1 : 0, crc_bad);
        chk(ok && crc_bad == 0u, "IoUringBulkDirect (SessionStore .kvdat)", buf);
    }

    store.close();
    cleanup_files();
    std::printf("-- nvme-p2p selftest: %s (%d failing checks) --\n", fail == 0 ? "PASS" : "FAIL", fail);
    return fail == 0 ? 0 : 1;
#else
    (void)dir_arg; (void)req_dev0; (void)req_dev1;
    std::printf("nvme-p2p selftest: Linux host only\n");
    return 0;
#endif
}

static bool gx_startup_preflight(Engine& E, int req_dev0, int req_dev1) {
    int ndev = 0;
    const hipError_t ec = hipGetDeviceCount(&ndev);
    if (ec != hipSuccess || ndev <= 0) {
        std::printf("!! [preflight] HIP device enumeration failed (%s, found %d GPU(s)).\n"
                    "   Remediation: verify ROCm KFD driver, HIP_VISIBLE_DEVICES, and video/render group membership.\n",
                    hipGetErrorString(ec), ndev);
        return false;
    }
    if (ndev < gx::ActiveSpec::kTP) {
        std::printf("!! [preflight] this binary requires %d RDNA3 dGPU(s) (TP=%d), found %d visible HIP device(s).\n"
                    "   Remediation: check HIP_VISIBLE_DEVICES or use gfx11-35b-tp1 for single-GPU mode.\n",
                    gx::ActiveSpec::kTP, gx::ActiveSpec::kTP, ndev);
        return false;
    }
    int devs[2] = {0, 1};
    if constexpr (gx::ActiveSpec::kTP == 1) {
        int d0 = req_dev0;
        if (d0 < 0) {
            if (const char* de = std::getenv("GX_TP1_DEV")) d0 = std::atoi(de);
            else d0 = 0;
        }
        if (d0 < 0 || d0 >= ndev) {
            std::printf("!! [preflight] invalid --device %d (visible HIP devices: 0..%d)\n", d0, ndev - 1);
            return false;
        }
        devs[0] = d0;
    } else {
        devs[0] = (req_dev0 >= 0) ? req_dev0 : 0;
        devs[1] = (req_dev1 >= 0) ? req_dev1 : 1;
        if (devs[0] < 0 || devs[0] >= ndev || devs[1] < 0 || devs[1] >= ndev || devs[0] == devs[1]) {
            std::printf("!! [preflight] invalid TP=2 --device %d,%d (need two distinct devices in 0..%d)\n",
                        devs[0], devs[1], ndev - 1);
            return false;
        }
    }
    E.c[0].rank = 0;
    E.c[0].dev = devs[0];
    if constexpr (gx::ActiveSpec::kTP > 1) {
        E.c[1].rank = 1;
        E.c[1].dev = devs[1];
    }

    // 1. ISA & dGPU gate: accept ONLY gfx1100 / gfx1101 / gfx1102 dGPUs.
    const char* sim_arch = std::getenv("GX_PREFLIGHT_SIM_ARCH");
    for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
        const int dev = E.c[r].dev;
        hipDeviceProp_t prop{};
        const hipError_t ep = hipGetDeviceProperties(&prop, dev);
        if (ep != hipSuccess) {
            std::printf("!! [preflight] hipGetDeviceProperties(dev=%d) failed: %s\n",
                        dev, hipGetErrorString(ep));
            return false;
        }
        std::string arch = (sim_arch && *sim_arch) ? std::string(sim_arch) : std::string(prop.gcnArchName);
        const size_t colon = arch.find(':');
        if (colon != std::string::npos) arch.resize(colon);

        if (arch == "gfx1036") {
            std::printf("!! [preflight] HIP device %d is an integrated Radeon iGPU (gfx1036: %s), not a supported RDNA3 dGPU.\n"
                        "   Remediation: hide the iGPU with HIP_VISIBLE_DEVICES=0,1 (or pass --device) to select your RX 7000 dGPU(s).\n",
                        dev, prop.name);
            return false;
        }
        if (arch.rfind("gfx1103", 0) == 0 || arch.rfind("gfx115", 0) == 0 || prop.integrated != 0) {
            std::printf("!! [preflight] HIP device %d is an integrated APU (%s: %s), which is out of scope for v0.3.0.\n"
                        "   Supported GPUs: discrete RDNA3 gfx1100 (RX 7900), gfx1101 (RX 7800/7700), gfx1102 (RX 7600).\n",
                        dev, arch.c_str(), prop.name);
            return false;
        }
        if (arch != "gfx1100" && arch != "gfx1101" && arch != "gfx1102") {
            std::printf("!! [preflight] HIP device %d has unsupported ISA '%s' (%s).\n"
                        "   Supported GPUs (v0.3.0): discrete RDNA3 gfx1100, gfx1101, gfx1102 only.\n"
                        "   Remediation: set HIP_VISIBLE_DEVICES or --device to select supported RDNA3 dGPU(s).\n",
                        dev, arch.c_str(), prop.name);
            return false;
        }
        GXH(hipSetDevice(dev));
        size_t fr = 0, tot = 0;
        GXH(hipMemGetInfo(&fr, &tot));
        const int cu = gx::rdna3_cu_count(dev);
        std::printf("  [preflight] rank %d -> HIP dev %d: %s (%s, %d CUs / %d WGPs, %.2f / %.2f GiB VRAM free, LargeBAR=%d)\n",
                    r, dev, prop.name, arch.c_str(), cu, prop.multiProcessorCount,
                    (double)fr / (1024.0 * 1024.0 * 1024.0),
                    (double)tot / (1024.0 * 1024.0 * 1024.0), prop.isLargeBar);
    }

    // 2. TP=2 PCIe P2P gate (fail-fast BEFORE weight upload).
    if constexpr (gx::ActiveSpec::kTP > 1) {
        const int d0 = E.c[0].dev;
        const int d1 = E.c[1].dev;
        const char* sim_nop2p = std::getenv("GX_PREFLIGHT_SIM_NO_P2P");
        int can01 = 0, can10 = 0;
        hipError_t e01 = hipSuccess, e10 = hipSuccess;
        if (sim_nop2p && sim_nop2p[0] != '\0' && sim_nop2p[0] != '0') {
            can01 = 0;
            can10 = 0;
        } else {
            GXH(hipSetDevice(d0));
            GXH(hipDeviceCanAccessPeer(&can01, d0, d1));
            if (can01) {
                e01 = hipDeviceEnablePeerAccess(d1, 0);
                if (e01 == hipErrorPeerAccessAlreadyEnabled) { (void)hipGetLastError(); e01 = hipSuccess; }
            }
            GXH(hipSetDevice(d1));
            GXH(hipDeviceCanAccessPeer(&can10, d1, d0));
            if (can10) {
                e10 = hipDeviceEnablePeerAccess(d0, 0);
                if (e10 == hipErrorPeerAccessAlreadyEnabled) { (void)hipGetLastError(); e10 = hipSuccess; }
            }
        }
        if (!can01 || !can10 || e01 != hipSuccess || e10 != hipSuccess) {
            std::printf("!! [preflight] TP=2 PCIe peer-to-peer access unavailable between HIP dev %d and dev %d "
                        "(can %d->%d=%d [%s], %d->%d=%d [%s]).\n"
                        "   Remediation:\n"
                        "     1. Enable 'Above 4G Decoding' and 'Resizable BAR (ReBAR)' in motherboard BIOS.\n"
                        "     2. Boot Linux with 'iommu=pt' (and disable PCIe ACS isolation if on HEDT/server).\n"
                        "     3. Ensure both GPUs sit on PCIe slots with direct P2P routing (non-P2P TP=2 all-reduce is out of scope for v0.3.0; use gfx11-35b-tp1 with optional --hip-moe for a non-P2P secondary AMD GPU).\n",
                        d0, d1, d0, d1, can01, hipGetErrorString(e01),
                        d1, d0, can10, hipGetErrorString(e10));
            return false;
        }
    }

    // 3. hipHostMalloc / memlock (ulimit -l) preflight.
    {
        struct rlimit rl{};
        const bool got_rl = (::getrlimit(RLIMIT_MEMLOCK, &rl) == 0);
        const char* sim_ml = std::getenv("GX_PREFLIGHT_SIM_MEMLOCK");
        void* p = nullptr;
        const unsigned flags = (gx::ActiveSpec::kTP > 1)
                                   ? (hipHostMallocCoherent | hipHostMallocMapped)
                                   : (hipHostMallocPortable | hipHostMallocMapped);
        GXH(hipSetDevice(E.c[0].dev));
        const hipError_t eh = (sim_ml && sim_ml[0] != '\0' && sim_ml[0] != '0')
                                  ? hipErrorOutOfMemory
                                  : hipHostMalloc(&p, 65536u, flags);
        if (eh != hipSuccess || !p) {
            std::printf("!! [preflight] hipHostMalloc pinned-host allocation failed (%s).\n",
                        hipGetErrorString(eh));
            if (got_rl) {
                if (rl.rlim_cur == RLIM_INFINITY) {
                    std::printf("   Current ulimit -l (RLIMIT_MEMLOCK): unlimited\n");
                } else {
                    std::printf("   Current ulimit -l (RLIMIT_MEMLOCK): %llu KiB\n",
                                (unsigned long long)(rl.rlim_cur / 1024ull));
                }
            }
            std::printf("   Remediation: raise memlock limit ('ulimit -l unlimited' or '/etc/security/limits.conf' "
                        "'* soft/hard memlock unlimited') and verify KFD /dev/kfd permissions.\n");
            return false;
        }
        (void)hipHostFree(p);
    }
    return true;
}

int main(int argc, char** argv) {
    std::string model_arg;
    std::string ngram_arg;
    std::string oracle_arg;
    std::string kv_guard_allow_arg;
    bool kv_guard_selftest = false;
    std::string nvme_p2p_dir_arg;
    bool nvme_p2p_selftest = false;
    bool pack_explicit = false;
    int req_dev0 = -1, req_dev1 = -1;
    int cli_threads_arg = 0;

    int nlayers = gx::ActiveSpec::kLayers, ntokens = 128;
    bool do_a = true, do_c = true;
    // §44.29 / §52: pull portable release CLI & selftest flags before legacy parser walks argv
    {
        int keep = 1;
        for (int i = 1; i < argc; ++i) {
            if (!std::strcmp(argv[i], "--help") || !std::strcmp(argv[i], "-h")) {
                gx_print_usage(argv[0]);
                return 0;
            }
            if (!std::strcmp(argv[i], "--model") && i + 1 < argc) { model_arg = argv[++i]; continue; }
            if (!std::strcmp(argv[i], "--ngram") && i + 1 < argc) { ngram_arg = argv[++i]; continue; }
            if (!std::strcmp(argv[i], "--oracle") && i + 1 < argc) { oracle_arg = argv[++i]; continue; }
            if (!std::strcmp(argv[i], "--threads") && i + 1 < argc) {
                cli_threads_arg = std::atoi(argv[++i]);
                continue;
            }
            if (!std::strcmp(argv[i], "--device") && i + 1 < argc) {
                const char* ds = argv[++i];
                const char* comma = std::strchr(ds, ',');
                req_dev0 = std::atoi(ds);
                if (comma) req_dev1 = std::atoi(comma + 1);
                continue;
            }
            if (!std::strcmp(argv[i], "--kv-guard-selftest")) { kv_guard_selftest = true; continue; }
            if (!std::strcmp(argv[i], "--kv-guard-selftest-allow") && i + 1 < argc) {
                kv_guard_allow_arg = argv[++i];
                continue;
            }
            if (!std::strcmp(argv[i], "--nvme-p2p-selftest")) {
                nvme_p2p_selftest = true;
                if (i + 1 < argc && argv[i + 1][0] != '-') nvme_p2p_dir_arg = argv[++i];
                continue;
            }
            if (!std::strcmp(argv[i], "--tok-selftest")) { g_tok_selftest = true; continue; }
            if (!std::strcmp(argv[i], "--serve-selftest")) { g_serve_selftest = true; continue; }
            if (!std::strcmp(argv[i], "--batch-selftest")) { g_batch_selftest = true; continue; }
            if (!std::strcmp(argv[i], "--max-batch") && i + 1 < argc) {
                g_max_batch = std::atoi(argv[++i]);
                continue;
            }
            if (!std::strcmp(argv[i], "--prefill-batch-chunk") && i + 1 < argc) {
                g_prefill_batch_chunk = std::atoi(argv[++i]);
                continue;
            }
            if (!std::strcmp(argv[i], "--kv-nvme-selftest")) { g_kv_nvme_selftest = true; continue; }
            if (!std::strcmp(argv[i], "--iq-kquant-selftest")) { g_iqk_selftest = true; continue; }
            // §45.2 + §52.2 + Stage 3A: zero-copy GGUF mmap / plain-CPU-RAM cold experts
            if (!std::strcmp(argv[i], "--cpu-moe-cold")) { g_cpu_moe_cold = true; continue; }
            if (!std::strcmp(argv[i], "--cpu-moe-mmap")) { g_cpu_moe_mmap = 1; continue; }
            if (!std::strcmp(argv[i], "--no-cpu-moe-mmap")) { g_cpu_moe_mmap = 0; continue; }
            if (!std::strcmp(argv[i], "--cpu-moe-skip-core0")) {
                g_cpu_moe_skip_core0 = true;
                gx::set_cli_cpu_moe_skip_core0(true);
                continue;
            }
            if (!std::strcmp(argv[i], "--cpu-moe-selftest")) { g_cpu_moe_selftest = true; continue; }
            if (!std::strcmp(argv[i], "--cuda-moe")) { g_cuda_moe = true; g_cuda_moe_cli = true; g_cpu_moe_cold = true; continue; }
            if (!std::strcmp(argv[i], "--cuda-moe-device") && i + 1 < argc) { g_cuda_moe_device = std::atoi(argv[++i]); continue; }
            if (!std::strcmp(argv[i], "--cuda-moe-gib") && i + 1 < argc) { g_cuda_moe_gib = (float)std::atof(argv[++i]); continue; }
            if (!std::strcmp(argv[i], "--cuda-moe-selftest")) { g_cuda_moe_selftest = true; continue; }
            if (!std::strcmp(argv[i], "--hip-moe")) { g_hip_moe = true; g_cuda_moe = true; g_cpu_moe_cold = true; continue; }
            if (!std::strcmp(argv[i], "--hip-moe-device") && i + 1 < argc) { g_hip_moe_device = std::atoi(argv[++i]); continue; }
            if (!std::strcmp(argv[i], "--hip-moe-gib") && i + 1 < argc) { g_cuda_moe_gib = (float)std::atof(argv[++i]); continue; }
            if (!std::strcmp(argv[i], "--hip-moe-selftest")) { g_hip_moe_selftest = true; continue; }
            if (!std::strcmp(argv[i], "--nvme-moe") && i + 1 < argc) { g_nvme_moe_dir = argv[++i]; g_cpu_moe_cold = true; continue; }
            if (!std::strcmp(argv[i], "--nvme-moe-ddr5-gib") && i + 1 < argc) { g_nvme_moe_ddr5_gib = (float)std::atof(argv[++i]); continue; }
            if (!std::strcmp(argv[i], "--nvme-moe-rebuild")) { g_nvme_moe_rebuild = true; continue; }
            if (!std::strcmp(argv[i], "--cpu-moe-threads") && i + 1 < argc) {
                g_cpu_moe_threads = std::atoi(argv[++i]);
                continue;
            }
            if (!std::strcmp(argv[i], "--kv-cache-dir") && i + 1 < argc) { g_kv_cache_dir = argv[++i]; continue; }
            if (!std::strcmp(argv[i], "--kv-cache-slots") && i + 1 < argc) { g_kv_cache_slots = std::atoi(argv[++i]); continue; }
            if ((!std::strcmp(argv[i], "--kv-disk-budget-gib") ||
                 !std::strcmp(argv[i], "--kv-cache-max-gib")) &&
                i + 1 < argc) {
                const char* val = argv[++i];
                if (std::strchr(val, '.') != nullptr) {
                    const double gb = std::atof(val);
                    g_kv_disk_budget_bytes =
                        (gb > 0.0) ? (uint64_t)(gb * 1024.0 * 1024.0 * 1024.0) : 0ULL;
                } else {
                    const long long gb = std::atoll(val);
                    g_kv_disk_budget_bytes = (gb > 0) ? ((uint64_t)gb << 30) : 0ULL;
                }
                g_kv_disk_budget_cli_set = true;
                continue;
            }
            if (!std::strcmp(argv[i], "--kv-ttl-days") && i + 1 < argc) {
                const int d = std::atoi(argv[++i]);
                g_kv_ttl_days = (d > 0) ? d : 0;
                continue;
            }
            if (!std::strcmp(argv[i], "--kv-ram-cache-gib") && i + 1 < argc) {
                const double gb = std::atof(argv[++i]);
                g_kv_ram_cache_bytes =
                    (gb > 0.0) ? (uint64_t)(gb * 1024.0 * 1024.0 * 1024.0) : 0ULL;
                continue;
            }
            if (!std::strcmp(argv[i], "--kv-ram-cache-mib") && i + 1 < argc) {
                const long long mb = std::atoll(argv[++i]);
                g_kv_ram_cache_bytes = (mb > 0) ? ((uint64_t)mb << 20) : 0ULL;
                continue;
            }
            if (!std::strcmp(argv[i], "--serve")) {
                std::string a = (i + 1 < argc) ? std::string(argv[++i]) : std::string("8090");
                const size_t c = a.rfind(':');
                if (c == std::string::npos) {
                    g_serve_port = std::atoi(a.c_str());
                } else {
                    g_serve_host = a.substr(0, c);
                    g_serve_port = std::atoi(a.c_str() + c + 1);
                }
                continue;
            }
            argv[keep++] = argv[i];
        }
        argc = keep;
    }
    if (cli_threads_arg > 0) {
        gx::set_cli_threads(cli_threads_arg);
        if (g_cpu_moe_threads <= 0) g_cpu_moe_threads = cli_threads_arg;
    }
    if (kv_guard_selftest) {
        const int krc = gx_kv_guard_selftest(kv_guard_allow_arg);
        std::printf("\nRESULT: %s (dynamic OS-drive KV guard selftest)\n", krc == 0 ? "PASS" : "FAIL");
        return krc;
    }
    if (nvme_p2p_selftest) {
        const int nrc = gx_nvme_p2p_selftest(nvme_p2p_dir_arg, req_dev0, req_dev1);
        std::printf("\nRESULT: %s (Stage 6 NVMe P2P / io_uring / MakespanRouter selftest)\n", nrc == 0 ? "PASS" : "FAIL");
        return nrc;
    }
    if (g_iqk_selftest) {   // §45.1: unit gate needs only one GPU, no weights
        const int d0 = (req_dev0 >= 0) ? req_dev0 : 0;
        GXH(hipSetDevice(d0));
        const int irc = gx_iqk_run();
        std::printf("\nRESULT: %s (native quant unit gate)\n", irc == 0 ? "PASS" : "FAIL");
        return irc;
    }
    if (g_cpu_moe_selftest) {   // §45.2 / §52: unit gate needs only one GPU + host CPU, no weights
        const int d0 = (req_dev0 >= 0) ? req_dev0 : 0;
        const int crc = gxcm_run(d0);
        std::printf("\nRESULT: %s (cold-expert CPU-dot unit gate)\n", crc == 0 ? "PASS" : "FAIL");
        return crc;
    }
#if !defined(__HIP_DEVICE_COMPILE__)
    if (g_cuda_moe_cli && g_hip_moe) {
        std::fprintf(stderr, "ERROR: --cuda-moe and --hip-moe are mutually exclusive\n");
        return 2;
    }
    if (g_cuda_moe_selftest) {
        GxCuModelDesc desc{gx::ActiveSpec::kLayers, gx::ActiveSpec::kEmbd, gx::ActiveSpec::kFfn, gx::ActiveSpec::kTopK, gx::cpumoe::kMaxT};
        uint64_t budget = (g_cuda_moe_gib > 0.0f) ? (uint64_t)(g_cuda_moe_gib * 1073741824.0) : 0ull;
        std::string err;
        if (!g_cu_moe_bridge.load_and_init(g_cuda_moe_device, budget, desc, err, false)) {
            std::fprintf(stderr, "CUDA_MOE_SELFTEST: FAIL (%s)\n", err.c_str());
            return 2;
        }
        g_cu_moe_bridge.print_stats("selftest", 0);
        g_cu_moe_bridge.shutdown();
        std::printf("CUDA_MOE_SELFTEST: PASS\n");
        return 0;
    }
    if (g_hip_moe_selftest) {
        GxCuModelDesc desc{gx::ActiveSpec::kLayers, gx::ActiveSpec::kEmbd, gx::ActiveSpec::kFfn, gx::ActiveSpec::kTopK, gx::cpumoe::kMaxT};
        uint64_t budget = (g_cuda_moe_gib > 0.0f) ? (uint64_t)(g_cuda_moe_gib * 1073741824.0) : 0ull;
        const int dev = (g_hip_moe_device >= 0) ? g_hip_moe_device : 0;
        std::string err;
        if (!g_cu_moe_bridge.load_and_init(dev, budget, desc, err, true)) {
            std::fprintf(stderr, "HIP_MOE_SELFTEST: FAIL (%s)\n", err.c_str());
            return 2;
        }
        g_cu_moe_bridge.print_stats("selftest", 0);
        g_cu_moe_bridge.shutdown();
        std::printf("HIP_MOE_SELFTEST: PASS\n");
        return 0;
    }
#endif
    for (int i = 1; i < argc; ++i) {
        if (!std::strcmp(argv[i], "--dbg")) { g_dbg = true; gx::tp2::gx_tp2_dbg_gdn = true; }
        else if (!std::strcmp(argv[i], "--stage")) { g_stage = true; }
        else if (!std::strcmp(argv[i], "--stage-only")) { g_stage = true; g_stage_only = true; }
        if (!std::strcmp(argv[i], "--layers") && i + 1 < argc) nlayers = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--tokens") && i + 1 < argc) ntokens = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--ctx") && i + 1 < argc) g_ctx_tokens = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--gdn-i8")) g_gdn_i8 = 1;
        else if (!std::strcmp(argv[i], "--kv") && i + 1 < argc) {
            const char* m = argv[++i];
            if (!std::strcmp(m, "fp16")) g_kv_i8 = 0;
            else if (!std::strcmp(m, "int8")) g_kv_i8 = 1;
            else if (!std::strcmp(m, "nvfp4")) g_kv_i8 = 2;
            else { std::printf("unknown --kv %s (fp16|int8|nvfp4)\n", m); return 2; }
        }
        else if (!std::strcmp(argv[i], "--max-context") && i + 1 < argc) g_max_ctx = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--kv-resident") && i + 1 < argc) g_kv_res = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--kv-dram-only")) g_kv_dram_only = true;
        else if ((!std::strcmp(argv[i], "--kv-auto") || !std::strcmp(argv[i], "--kv-nvme-tier")) &&
                 i + 1 < argc)
            g_kv_nvme_tier = argv[++i];
        else if (!std::strcmp(argv[i], "--kv-dram-mib") && i + 1 < argc) {
            g_kv_dram_mib = std::atoi(argv[++i]);
            g_kv_dram_mib_explicit = true;
        }
        else if (!std::strcmp(argv[i], "--qsa-indexer") && i + 1 < argc) {
            const int v = std::atoi(argv[++i]);
            if (v != 0 && v != 1) { std::printf("unknown --qsa-indexer %d (0|1)\n", v); return 2; }
            g_idx_on = v;
        }
        else if (!std::strcmp(argv[i], "--kv-dc-box")) gx::tp2::dc_box::set_cli_flag(1);
        else if (!std::strcmp(argv[i], "--no-kv-dc-box")) gx::tp2::dc_box::set_cli_flag(0);
        else if (!std::strcmp(argv[i], "--no-gate-a")) do_a = false;
        else if (!std::strcmp(argv[i], "--no-gate-c")) do_c = false;
        else if (!std::strcmp(argv[i], "--no-oracle")) g_no_oracle = true;
        else if (!std::strcmp(argv[i], "--hc-quant") && i + 1 < argc) {
            const char* q = argv[++i];
            g_hc_quant = std::strcmp(q, "q4") ? (std::strcmp(q, "q8") ? 0 : 8) : 4;
        }
        // Â§44.9 fast mode: Q4_0 SoA repack of the dense half-width projections.
        // 44.11 --mode sdot4: universal weight-lossless I8SoA dense + shared projections.
        else if (!std::strcmp(argv[i], "--mode") && i + 1 < argc) {
            const char* q = argv[++i];
            g_i8soa = std::strcmp(q, "sdot4") ? (std::strcmp(q, "sdot4hc") ? 0 : 3) : 2;   // 2 = dense + HC I8SoA
        }
        else if (!std::strcmp(argv[i], "--gdn-q4")) g_fast_q4 |= 1;
        else if (!std::strcmp(argv[i], "--qsa-q4")) g_fast_q4 |= 2;
        else if (!std::strcmp(argv[i], "--fast-q4")) g_fast_q4 |= 3;
        else if (!std::strcmp(argv[i], "--eval-file") && i + 1 < argc) g_eval_file = argv[++i];
        else if (!std::strcmp(argv[i], "--eval-out") && i + 1 < argc) g_eval_out = argv[++i];
        else if (!std::strcmp(argv[i], "--eval-gen") && i + 1 < argc) g_eval_gen = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--kl-dump") && i + 1 < argc) g_kl_dump = argv[++i];
        else if (!std::strcmp(argv[i], "--kl-tokens") && i + 1 < argc) g_kl_tokens = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--pad") && i + 1 < argc) g_pad = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--pack") && i + 1 < argc) {
            const char* p = argv[++i];
            pack_explicit = true;
            if (!std::strcmp(p, "q2_0")) { g_pack_id = 0; g_pack_iq3 = 0; }
            else if (!std::strcmp(p, "iq3xxs")) { g_pack_id = 1; g_pack_iq3 = 1; }
            else if (!std::strcmp(p, "iq3s")) { g_pack_id = 2; g_pack_iq3 = 1; }
            else if (!std::strcmp(p, "v31")) { g_pack_id = 3; g_pack_iq3 = 1; }
            else if (!std::strcmp(p, "q4_35b_q4")) { g_pack_id = 4; g_pack_iq3 = 1; }
            else if (!std::strcmp(p, "q4_35b_q8")) { g_pack_id = 5; g_pack_iq3 = 1; }
            else if (!std::strcmp(p, "q4_35b_iq3s")) { g_pack_id = 6; g_pack_iq3 = 1; }
            else if (!std::strcmp(p, "qfn_udq4")) { g_pack_id = 7; g_pack_iq3 = 1; }
            else { std::printf("unknown --pack %s\n", p); return 2; }   // never guess a format
        }
        else if (!std::strcmp(argv[i], "--adapt-every") && i + 1 < argc) {
            g_adapt_every = std::atoi(argv[++i]);
            g_adapt_every_set = true;
        }
        else if (!std::strcmp(argv[i], "--adapt-swaps") && i + 1 < argc)
            g_adapt_swaps = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--expert-reserve") && i + 1 < argc)
            g_res_mib = std::atoi(argv[++i]);
        // Â§44.18: batched T=2..8 verify window (parity vs sequential T=1 + timing).
        else if (!std::strcmp(argv[i], "--bt") && i + 1 < argc) g_bt = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--bt-fill") && i + 1 < argc) g_bt_fill = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--batch-only")) g_bt_only = true;
        else if (!std::strcmp(argv[i], "--bt-dbg")) g_bt_dbg = true;
        else if (!std::strcmp(argv[i], "--bt-accept") && i + 1 < argc) g_bt_accept = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--bt-rb-diag") && i + 1 < argc) g_bt_diag_a = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--bt-graph")) g_bt_graph = true;
        else if (!std::strcmp(argv[i], "--bt-all")) g_bt_all = true;
        else if (!std::strcmp(argv[i], "--bt-multi") && i + 1 < argc) {
            const char* pm = argv[++i];
            while (*pm) {
                const int v = std::atoi(pm);
                if (v >= 2 && v <= gx::tp2::kMaxT) g_bt_multi.push_back(v);
                while (*pm && *pm != ',') ++pm;
                if (*pm == ',') ++pm;
            }
        }
        else if (!std::strcmp(argv[i], "--bt-reps")) {
            g_bt_reps = std::atoi(argv[++i]);
            if (g_bt_reps < 1) g_bt_reps = 1;
        }
        else if (!std::strcmp(argv[i], "--bt-extra") && i + 1 < argc) g_bt_extra = std::atoi(argv[++i]);
        // Â§44.21 Phase 4A-4: MTP draft layer + greedy speculative decode.
        else if (!std::strcmp(argv[i], "--mtp") && i + 1 < argc) g_mtp_dir = argv[++i];
        else if (!std::strcmp(argv[i], "--dflash2") && i + 1 < argc) g_df2_path = argv[++i];
        else if (!std::strcmp(argv[i], "--mtp-selftest")) g_mtp_selftest = true;
        else if (!std::strcmp(argv[i], "--spec") && i + 1 < argc) {
            g_spec = std::atoi(argv[++i]);
            if (g_spec < 0 || g_spec >= gx::tp2::kMaxT) {
                std::printf("--spec must be 0..%d\n", gx::tp2::kMaxT - 1);
                return 2;
            }
        }
        else if (!std::strcmp(argv[i], "--spec-min-p") && i + 1 < argc) g_spec_min_p = (float)std::atof(argv[++i]);
        // §47.5 Wave D3B: DICE stochastic sampling + opt-in trimmed draft vocab
        else if (!std::strcmp(argv[i], "--temp") && i + 1 < argc) g_dice_cfg.temp = (float)std::atof(argv[++i]);
        else if (!std::strcmp(argv[i], "--top-k") && i + 1 < argc) g_dice_cfg.top_k = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--top-p") && i + 1 < argc) g_dice_cfg.top_p = (float)std::atof(argv[++i]);
        else if (!std::strcmp(argv[i], "--min-p") && i + 1 < argc) g_dice_cfg.min_p = (float)std::atof(argv[++i]);
        else if (!std::strcmp(argv[i], "--seed") && i + 1 < argc) g_dice_cfg.seed = (uint64_t)std::strtoull(argv[++i], nullptr, 10);
        else if (!std::strcmp(argv[i], "--draft-vocab") && i + 1 < argc) g_draft_vocab_path = argv[++i];
        // §47.7 Wave D4A: TreeWY 0-ULP top-2 comb-tree speculative verify + self-test
        else if (!std::strcmp(argv[i], "--treewy")) g_treewy = true;
        else if (!std::strcmp(argv[i], "--bt-tree")) g_bt_tree = true;
        // Stage 4 (v0.2.0): Lossless 0-ULP exact burst verification (opt-in) + self-test
        else if (!std::strcmp(argv[i], "--burst") || !std::strcmp(argv[i], "--burst-exact")) g_burst_cli = 1;
        else if (!std::strcmp(argv[i], "--no-burst")) g_burst_cli = 0;
        else if (!std::strcmp(argv[i], "--bt-burst")) g_bt_burst = true;
        // §45.1 + Stage 3C Ostinato / Max-Cut EP2 / calibration (ECL1 & STRP auto-detect + merge)
        else if (!std::strcmp(argv[i], "--ostinato") && i + 1 < argc) { g_ost_path = argv[++i]; g_ost_on = true; }
        else if (!std::strcmp(argv[i], "--cal-load") && i + 1 < argc) g_cal_load_path = argv[++i];
        else if (!std::strcmp(argv[i], "--cal-merge") && i + 1 < argc) g_cal_merge_paths.push_back(argv[++i]);
        else if (!std::strcmp(argv[i], "--cal-merge-weight") && i + 1 < argc) g_cal_merge_weight = std::atof(argv[++i]);
        else if (!std::strcmp(argv[i], "--cal-save-session") && i + 1 < argc) g_cal_save_session = argv[++i];
        else if (!std::strcmp(argv[i], "--ep-maxcut")) g_ep_maxcut = true;
        else if (!std::strcmp(argv[i], "--cal-text") && i + 1 < argc) g_cal_text = argv[++i];
        else if (!std::strcmp(argv[i], "--cal-tokens") && i + 1 < argc) g_cal_tokens = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--cal-experts") && i + 1 < argc) g_cal_out = argv[++i];
        else if (!std::strcmp(argv[i], "--ep-balance-eval") && i + 1 < argc) g_bal_text = argv[++i];
    else if (!std::strcmp(argv[i], "--prefill-chunk") && i + 1 < argc) g_prefill_chunk = std::atoi(argv[++i]);
    else if (!std::strcmp(argv[i], "--prefill-bench") && i + 1 < argc) g_prefill_bench = std::atoi(argv[++i]);
    else if (!std::strcmp(argv[i], "--prefill-parity") && i + 1 < argc) g_prefill_parity = std::atoi(argv[++i]);
    else if (!std::strcmp(argv[i], "--prefill-gemm-test") && i + 1 < argc) g_prefill_gemm_test = std::atoi(argv[++i]);
    else if (!std::strcmp(argv[i], "--pf-stage-test") && i + 1 < argc) g_pf_stage_test = std::atoi(argv[++i]);
    else if (!std::strcmp(argv[i], "--pf-shexp-test") && i + 1 < argc) g_pf_shexp_test = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--mtp-parity") && i + 1 < argc) g_mtp_parity = std::atoi(argv[++i]);
    }
    // Â§44.21: the batched verify forward (tp2_layer_phase_b) only reads the I8SoA weight blobs, so
    // `--spec K>0` is meaningless without --mode sdot4 -- forcing it here keeps the spec path
    // bit-exact instead of silently verifying against the wrong gemv dispatch.
    if (g_spec > 0 && !g_i8soa) {
        g_i8soa = 1;
        std::printf("spec: forcing --mode sdot4 (the batched verify path needs the I8SoA blobs)\n");
    }
    if (g_batch_selftest && g_max_batch < 8) g_max_batch = 8;
    if (g_max_batch < 1 || g_max_batch > gx::tp2::kMaxBatchSlots) {
        std::printf("!! --max-batch must be 1..%d (got %d)\n", gx::tp2::kMaxBatchSlots, g_max_batch);
        return 2;
    }
    if (g_prefill_batch_chunk < 64) g_prefill_batch_chunk = 64;
    if (g_prefill_batch_chunk > 2048) g_prefill_batch_chunk = 2048;
    if (g_max_batch > 1) {
        if (g_gdn_i8) {
            std::printf("!! --max-batch > 1 does not support --gdn-i8 (use FP32 GDN state)\n");
            return 2;
        }
        if (!g_i8soa) {
            g_i8soa = 2;
            std::printf("batch: forcing --mode sdot4 (continuous batching requires I8SoA weights)\n");
        }
    }
    // §50.4 Phase B.2: With --ostinato calibrated residency (and no explicit --adapt-every),
    // default to static residency (GUARDRAILS §3.5) so s0 and speculative s7 share identical
    // GPU/CPU expert placement (DIFF=0) and avoid 29 ms/32-tok adapt stalls.
    if (g_ost_on && !g_adapt_every_set) {
        g_adapt_every = 0;
    }
    // Â§44.15: the UD-IQ3_XXS checkpoint is split over three files (shard 1 is metadata only), so
    // the layer tensors live in shard 2 for the head layers and shard 3 for the tail.
    // Â§44.17: `paths` is the ordered shard list the ShardSet resolves every lookup through, so a
    // checkpoint split over any number of files (IQ3_S: 2, v3.1: 4) needs no special casing.
    // Fail-fast KV guard, DRAM MemAvailable preflight & O_DIRECT preflight BEFORE opening shards or GPU uploads.
    if (g_kv_dram_only && !g_kv_nvme_tier.empty()) {
        std::printf("!! --kv-dram-only and --kv-auto/--kv-nvme-tier are mutually exclusive\n");
        return 2;
    }
    if (g_kv_dram_only && g_kv_i8 == 0) {
        std::printf("!! --kv-dram-only requires --kv int8 or --kv nvfp4\n");
        return 2;
    }
    if (g_kv_dram_mib_explicit && g_kv_dram_mib <= 0) {
        std::printf("!! --kv-dram-mib must be > 0 (got %d)\n", g_kv_dram_mib);
        return 2;
    }
#if !defined(__HIP_DEVICE_COMPILE__) && defined(__linux__)
    if (!g_nvme_moe_dir.empty()) {
        std::string nerr;
        if (!gx::nvme::nvme_dir_is_safe(g_nvme_moe_dir, /*allow_tmp_selftest=*/false, nerr,
                                        /*create_dir=*/true, /*verify_odirect=*/true)) {
            std::printf("!! --nvme-moe dir rejected (%s): %s\n", g_nvme_moe_dir.c_str(), nerr.c_str());
            return 2;
        }
    }
#endif
    {
        uint64_t mem_avail = 0;
        const bool have_mem = gx_mem_available_bytes(mem_avail);
        if (!g_kv_dram_mib_explicit && have_mem) {
            // Safe write-back / unpaged-DRAM auto-sizing: reserve >= 4 GiB + session RAM cache for OS/cold-MoE headroom.
            const uint64_t auto_reserve = (4ULL << 30) + g_kv_ram_cache_bytes;
            const uint64_t usable = (mem_avail > auto_reserve) ? (mem_avail - auto_reserve) : 0ULL;
            g_kv_auto_dram_cap_card =
                std::max<uint64_t>(64ULL << 20, (usable / 2ULL) / (uint64_t)gx::ActiveSpec::kTP);
        }
        const bool check_explicit_wb = (!g_kv_nvme_tier.empty() && g_kv_dram_mib_explicit);
        if ((g_kv_dram_only || g_kv_ram_cache_bytes > 0 || check_explicit_wb) && have_mem) {
            uint64_t need_bytes = g_kv_ram_cache_bytes;
            if (g_kv_dram_only || check_explicit_wb) {
                int est_max = (g_max_ctx > 0) ? g_max_ctx : (int)gx::tp2::kMaxPos;
                if (g_ctx_tokens + 4096 > est_max) est_max = g_ctx_tokens + 4096;
                const int pf_need = (g_prefill_bench > g_prefill_parity ? g_prefill_bench
                                                                        : g_prefill_parity) + 4096;
                if (pf_need > est_max && pf_need > 0) est_max = pf_need;
                const int est_pages = (est_max + gxt3::kPageToks - 1) / gxt3::kPageToks;
                const bool use_nvfp4 = (gx::ActiveSpec::kEmbd <= 2048) && (g_kv_i8 == 2);
                const size_t code_stride = use_nvfp4 ? (gxt3::kHeadDim >> 1) : gxt3::kHeadDim;
                const size_t active_bytes =
                    2u * (size_t)gxt3::kPageToks * (size_t)gxt3::kLocKvHeads * code_stride;
                const uint64_t b_mult = (uint64_t)std::max(1, g_max_batch);
                const uint64_t per_card_lru =
                    g_kv_dram_mib_explicit
                        ? ((uint64_t)g_kv_dram_mib << 20)
                        : (b_mult * (uint64_t)std::max(64, gxt3::kQsaLayers * est_pages) * (uint64_t)active_bytes);
                const uint64_t per_card_total = per_card_lru + (uint64_t)sizeof(gxt3::CoherentDoorbell);
                need_bytes += (uint64_t)gx::ActiveSpec::kTP * per_card_total;
            }
            const uint64_t reserve_bytes = 2ULL << 30;  // Keep >= 2 GiB host headroom to prevent kswapd thrash
            if (need_bytes + reserve_bytes > mem_avail) {
                std::printf("!! [kv-dram] insufficient host RAM: requested %.1f MiB + %.1f MiB reserve "
                            "= %.1f MiB > MemAvailable %.1f MiB\n"
                            "   Remediation: lower --max-context / --kv-dram-mib / --kv-ram-cache-gib, "
                            "or switch live KV overflow to --kv-auto <dedicated-nvme-dir>.\n",
                            (double)need_bytes / (1024.0 * 1024.0),
                            (double)reserve_bytes / (1024.0 * 1024.0),
                            (double)(need_bytes + reserve_bytes) / (1024.0 * 1024.0),
                            (double)mem_avail / (1024.0 * 1024.0));
                return 2;
            }
        }
    }
    if (!g_kv_nvme_tier.empty()) {
        std::string serr;
        if (!gxt3::kv_dir_is_safe(g_kv_nvme_tier, /*allow_tmp_selftest=*/false, serr,
                                  /*create_dir=*/false)) {
            std::printf("!! [kv-t3] unsafe dir '%s': %s\n", g_kv_nvme_tier.c_str(), serr.c_str());
            return 2;
        }
        if (!gx_probe_odirect_dir(g_kv_nvme_tier, serr)) {
            std::printf("!! [kv-t3] O_DIRECT preflight failed for '%s': %s\n", g_kv_nvme_tier.c_str(), serr.c_str());
            return 2;
        }
    }
    if (!g_kv_cache_dir.empty()) {
        std::string serr;
        if (!gxnvme::kv_dir_is_safe(g_kv_cache_dir, g_kv_nvme_selftest, serr,
                                    /*create_dir=*/false)) {
            std::printf("!! [kv-nvme] unsafe dir '%s': %s\n", g_kv_cache_dir.c_str(), serr.c_str());
            return 2;
        }
        if (!g_kv_nvme_selftest && !gx_probe_odirect_dir(g_kv_cache_dir, serr)) {
            std::printf("!! [kv-nvme] O_DIRECT preflight failed for '%s': %s\n", g_kv_cache_dir.c_str(), serr.c_str());
            return 2;
        }
    }

    // Resolve oracle path portably (--oracle -> GX_ORACLE_DIR -> ./oracle/q2_0 -> <exe>/../oracle/q2_0).
    std::string oracle_dir = oracle_arg;
    if (oracle_dir.empty()) {
        if (const char* oe = std::getenv("GX_ORACLE_DIR")) oracle_dir = oe;
    }
    if (oracle_dir.empty()) {
        if (::access("oracle/q2_0/manifest.json", R_OK) == 0) {
            oracle_dir = "oracle/q2_0";
        } else {
            char exep[PATH_MAX];
            const ssize_t elen = ::readlink("/proc/self/exe", exep, sizeof(exep) - 1);
            if (elen > 0) {
                exep[elen] = '\0';
                const std::string cand = gx_dirname(gx_dirname(std::string(exep))) + "/oracle/q2_0";
                if (::access((cand + "/manifest.json").c_str(), R_OK) == 0) oracle_dir = cand;
            }
        }
    }
    const char* oracle = oracle_dir.empty() ? "oracle/q2_0" : oracle_dir.c_str();

    // Portable model resolution: --model <path> (auto-discovers multi-shard GGUFs + optional --ngram),
    // backward-compatible --pack shortcuts, or GX_MODEL_S1/S2 overrides.
    std::vector<std::string> paths;
    const char* env_s1 = std::getenv("GX_MODEL_S1");
    const char* env_s2 = std::getenv("GX_MODEL_S2");
    if (!model_arg.empty()) {
        std::string merr;
        if (!gx_discover_model_shards(model_arg, paths, merr)) {
            std::printf("!! [model] %s\n", merr.c_str());
            return 2;
        }
        if (!ngram_arg.empty()) {
            if (::access(ngram_arg.c_str(), R_OK) != 0) {
                std::printf("!! [model] --ngram file unreadable: %s\n", ngram_arg.c_str());
                return 2;
            }
            if (std::find(paths.begin(), paths.end(), ngram_arg) == paths.end())
                paths.push_back(ngram_arg);
        }
        if (oracle_arg.empty() && std::getenv("GX_ORACLE_DIR") == nullptr) g_no_oracle = true;
    } else if (pack_explicit) {
        std::printf("error: --pack is a legacy shortcut disabled in public builds; pass --model <path-to-gguf> instead\n");
        return 2;
    } else if (env_s1 && *env_s1) {
        paths.push_back(env_s1);
        if (env_s2 && *env_s2) paths.push_back(env_s2);
        if (!ngram_arg.empty()) paths.push_back(ngram_arg);
    } else {
        std::printf("error: missing required --model <path-to-gguf> (pass --help for usage)\n");
        return 2;
    }
    if constexpr (gx::ActiveSpec::kLayers != 48) g_no_oracle = true;

    // Â§44.29: the tokenizer selftest only needs GGUF metadata, so it runs before the weights load
    if (g_tok_selftest) {
        std::string mp = paths.empty() ? std::string() : paths[0];
        const size_t f2 = mp.find("-00002-of-");
        if (f2 != std::string::npos)
            mp = mp.substr(0, f2) + "-00001-of-" + mp.substr(f2 + 12);
        std::string terr;
        if (!gxsrv::g_tok.load_from_meta(mp, terr)) {
            std::printf("!! tokenizer load failed (%s): %s\n", mp.c_str(), terr.c_str());
            return 4;
        }
        std::printf("tokenizer: %d tokens, eos %d, bos %d, im_end %d, from %s\n", gxsrv::g_tok.n_vocab,
                    gxsrv::g_tok.eos_id, gxsrv::g_tok.bos_id, gxsrv::g_tok.im_end_id, mp.c_str());
        const int tsrc = gxsrv::tok_selftest();
        std::printf("tok selftest rc=%d\n", tsrc);
        return tsrc;
    }
    g_kl_meta = paths.empty() ? std::string() : paths[0];
    {
        const size_t f2 = g_kl_meta.find("-00002-of-");
        if (f2 != std::string::npos)
            g_kl_meta = g_kl_meta.substr(0, f2) + "-00001-of-" + g_kl_meta.substr(f2 + 12);
    }
    setvbuf(stdout, nullptr, _IONBF, 0);
    std::printf("== ??44.5 TP2 fast decode: layers %d, tokens %d ==\n", nlayers, ntokens);
    g_nlayers = nlayers;
    if (const char* nl = getenv("GX_NL")) { const int v = atoi(nl); if (v > 0 && v < g_nlayers) g_nlayers = v; }
    const char* ev = std::getenv("GX_EVIDENCE");
    const std::string evdir = ev ? ev : "./evidence";
    if (ev || g_dbg || g_stage) std::printf("evidence: %s\n", evdir.c_str());

    if (!g_gdn_i8) {
        const char* ge = std::getenv("GX_GDN_I8");
        if (ge && ge[0] == '1') g_gdn_i8 = 1;
    }
    if (g_gdn_i8 && (g_serve_port > 0 || !g_kv_cache_dir.empty() || g_serve_selftest || g_kv_nvme_selftest)) {
        std::printf("!! --gdn-i8 is not yet wired for --serve / --kv-cache-dir\n");
        return 2;
    }
    if (g_kv_i8 == 2) {
        if constexpr (!gx::tp2::kAllowNvfp4Kv) {
            std::printf("!! --kv nvfp4 is only supported on Qwen4-35B (kEmbd <= 2048); --kv int8 is the hard floor on QFN\n");
            return 2;
        }
    }

    static Engine E;
    struct EngineTeardownGuard {
        Engine& eng;
        ~EngineTeardownGuard() {
            pool_det_drain();
            kv_pager_shutdown_all();
            ms_graphs_free(eng);
            slot_free_extra(eng);
            df2::df2_free(eng, g_df2);
            for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
                if (eng.c[r].P.bp4 || eng.c[r].bp4.ready) {
                    (void)hipSetDevice(eng.c[r].dev);
                    gx_bp4::bp4_free(eng.c[r].bp4);
                    eng.c[r].P.bp4 = nullptr;
                }
            }
            gxsrv::serve_snap_free(eng);
            gxsrv::serve_R_pin_free();
            gxsrv::TailReplayCache::inst().release_pin();
        }
    } engine_teardown_guard{E};

    // Wave 7D (§52): Fail-fast GPU ISA + TP=2 P2P + hipHostMalloc preflight BEFORE shard open/upload.
    if (!gx_startup_preflight(E, req_dev0, req_dev1)) return 2;
#if !defined(__HIP_DEVICE_COMPILE__)
    if (g_hip_moe) {
        int ndev = 0;
        const hipError_t ec = hipGetDeviceCount(&ndev);
        if (ec != hipSuccess || ndev <= 0) {
            std::fprintf(stderr, "ERROR: --hip-moe failed to enumerate HIP devices (%s)\n", hipGetErrorString(ec));
            return 2;
        }
        auto is_primary = [&](int d) -> bool {
            for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
                if (E.c[r].dev == d) return true;
            }
            return false;
        };
        int resolved = g_hip_moe_device;
        if (resolved < 0) {
            for (int d = 0; d < ndev; ++d) {
                if (!is_primary(d)) { resolved = d; break; }
            }
            if (resolved < 0) {
                std::fprintf(stderr, "ERROR: --hip-moe requires an additional HIP GPU not used by primary rank(s) "
                                     "(found %d HIP device(s), kTP=%d)\n", ndev, gx::ActiveSpec::kTP);
                return 2;
            }
        } else {
            if (resolved >= ndev) {
                std::fprintf(stderr, "ERROR: --hip-moe-device %d out of range (0..%d)\n", resolved, ndev - 1);
                return 2;
            }
            if (is_primary(resolved)) {
                std::fprintf(stderr, "ERROR: --hip-moe-device %d collides with active primary HIP rank\n", resolved);
                return 2;
            }
        }
        g_cuda_moe_device = resolved;
        std::printf("  [hip-moe] selected sidecar HIP dev %d (non-P2P static Tier-2 expert pool)\n", resolved);
    }
#endif

    std::string err;
    if (paths.size() > 8) { std::printf("too many shards (%d, max 8)\n", (int)paths.size()); return 2; }
    for (size_t i = 0; i < paths.size(); ++i) {
        if (!E.ss[i].open(paths[i], err)) {
            std::printf("open shard %s: %s\n", paths[i].c_str(), err.c_str());
            return 2;
        }
        E.shards.add(&E.ss[i]);
    }
    const GgufTensor* tp = E.shards.find("per_layer_token_embd.weight");
    if (!tp && !paths.empty() && paths.size() < 8) {
        const std::string sib = gx_find_sibling_ngram(paths[0]);
        if (!sib.empty() && std::find(paths.begin(), paths.end(), sib) == paths.end()) {
            const size_t idx = paths.size();
            if (E.ss[idx].open(sib, err)) {
                paths.push_back(sib);
                E.shards.add(&E.ss[idx]);
                std::printf("  auto-discovered ngram shard: %s\n", sib.c_str());
                tp = E.shards.find("per_layer_token_embd.weight");
            }
        }
    }
    std::printf("shards: %d\n", E.shards.n);
    E.tok_emb = ref(E.shards, "token_embd.weight", &err);
    if (!E.tok_emb.ok()) { std::printf("no token_embd: %s\n", err.c_str()); return 2; }
    const gx::Shard* ple_sh = E.shards.owner("per_layer_token_embd.weight");
    if (!tp) {
        std::printf("no PLE table (per_layer_token_embd.weight); pass --ngram <path-to-ngram.gguf>\n");
        return 2;
    }
    E.ple_off = ple_sh->data_offset() + tp->offset;
    E.ple_fd = ple_sh->fd();
    E.ple_type = tp->type;
    E.ple_row_bytes = (int)gx::row_bytes(E.ple_type, ple::kHeadDim);
    if (E.ple_row_bytes <= 0 || E.ple_row_bytes > 512) {
        std::printf("unsupported PLE type %u row_bytes %d (head_dim %d)\n", E.ple_type, E.ple_row_bytes, ple::kHeadDim);
        return 2;
    }
    ple::load_heads_from_gguf(paths[0], E.heads);
    std::printf("PLE table: type %u, head_dim %d, row_bytes %d, total_rows %lld\n",
                E.ple_type, ple::kHeadDim, E.ple_row_bytes, (long long)tp->dims[1]);
    E.emb_host.resize(kD);
    E.ple_raw.resize((size_t)ple::kHeads * (size_t)E.ple_row_bytes);
    E.ple_emb.resize(kEmbd);
    E.max_batch = g_max_batch;
    for (int r = 0; r < gx::ActiveSpec::kTP; ++r) { E.c[r].P.hc_quant = g_hc_quant; E.c[r].P.i8soa = g_i8soa; }
    // ---- host load + upload per rank (Wave 6D.3: upload & free rank 0 host blobs BEFORE
    // packing rank 1 so Q2_0 peak RSS stays ~32 GB instead of 61.4 GB kswapd thrash on 62 GB RAM!)
    for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
        Card& C = E.c[r];
        C.lay.resize(gx::ActiveSpec::kLayers);
        for (int L = 0; L < nlayers; ++L)
            if (!load_layer(E.shards, L, r, C.lay[(size_t)L], err, g_hc_quant, g_fast_q4)) {
                std::printf("load_layer %d rank %d: %s\n", L, r, err.c_str()); return 2;
            }
        for (int L = nlayers; L < gx::ActiveSpec::kLayers; ++L) C.lay[(size_t)L].is_qsa = ((L % 4) == 3) ? 1 : 0;
        if (!load_ple(E.shards, C.ple, err)) { std::printf("load_ple: %s\n", err.c_str()); return 2; }
        if (!load_global(E.shards, r, C.g, err)) { std::printf("load_global: %s\n", err.c_str()); return 2; }
        std::printf("  rank %d packed\n", r);
        drop_shard_pages(E);
        const auto t0 = std::chrono::steady_clock::now();
        if (!upload_card(E, E.c[r], nlayers)) return 2;
        size_t fr = 0, tot = 0;
        GXH(hipMemGetInfo(&fr, &tot));
        const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::printf("  rank %d uploaded in %.1f s, free %.2f / %.2f GiB\n", r, s,
                    fr / 1073741824.0, tot / 1073741824.0);
        for (int L = 0; L < nlayers; ++L) E.c[r].lay[(size_t)L].release_host();
        drop_shard_pages(E);
        {
            std::ifstream st("/proc/self/status");
            std::string ln;
            while (std::getline(st, ln))
                if (ln.rfind("VmRSS", 0) == 0) { std::printf("  after rank %d: %s\n", r, ln.c_str()); break; }
        }
    }
    // Â§44.21 Phase 4A-4 RULE 5: the MTP draft layer (weights + own KV cache + scratch, ~470 MB/card)
    // is made resident BEFORE the expert pools are sized, so expert_pool()'s budget/(stride_sum)
    // already excludes it and nres lands with the exact 640 MiB reserve and zero GCVM.
    if (g_mtp_dir) {
        std::string merr;
        if (!mtp::mtp_init(E, g_mtp, g_mtp_dir, &merr)) {
            std::printf("!! mtp init failed: %s\n", merr.c_str());
            return 2;
        }
        for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
            size_t fr = 0, tot = 0;
            GXH(hipSetDevice(E.c[r].dev));
            GXH(hipMemGetInfo(&fr, &tot));
            std::printf("  card %d after mtp: free %.2f / %.2f GiB (mtp %.1f MB)\n", r,
                        fr / 1073741824.0, tot / 1073741824.0, (double)(g_mtp.c[r].vram >> 20));
        }
    }
    if (g_df2_path) {
        std::string derr;
        if (!df2::df2_init(E, g_df2, g_df2_path, &derr)) {
            std::printf("!! dflash2 init failed: %s\n", derr.c_str());
            return 2;
        }
        for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
            size_t fr = 0, tot = 0;
            GXH(hipSetDevice(E.c[r].dev));
            GXH(hipMemGetInfo(&fr, &tot));
            std::printf("  card %d after dflash2: free %.2f / %.2f GiB (df2 %.1f MB)\n", r,
                        fr / 1073741824.0, tot / 1073741824.0,
                        (double)((r == 0 ? g_df2.vram_c0 : g_df2.vram_c1) >> 20));
        }
    }
    // Compute TP-independent GGUF calibration fingerprint before loading/saving .cal files.
    g_model_gguf_fp = compute_model_gguf_fingerprint(E, nlayers, &g_model_shard0_bytes);
    // Â§44.15: expert pools are built once the dense half is resident, so the budget is real.
    // §45.1: Ostinato / Max-Cut planning must precede the pools (they are sized by it)
    {
        const std::string cpath = g_ost_on ? g_ost_path : g_cal_load_path;
        if (!cpath.empty()) {
            bool is_strp = false;
            if (!g_ost_cal.load(cpath, &is_strp)) {
                std::printf("!! calibration load failed: %s\n", cpath.c_str());
                return 2;
            }
            std::printf("calibration (%s): %d layers, %llu %s from %s\n",
                        is_strp ? "STRP" : "ECL1", g_ost_cal.nlayers,
                        (unsigned long long)g_ost_cal.tokens,
                        is_strp ? "ranked pairs" : "routed tokens", cpath.c_str());
            report_cal_gguf_fp("primary", cpath, g_ost_cal);
            for (const auto& mp : g_cal_merge_paths) {
                gx::ost::CalStats extra;
                bool ex_strp = false;
                if (!extra.load(mp, &ex_strp)) {
                    std::printf("!! calibration merge load failed: %s\n", mp.c_str());
                    return 2;
                }
                report_cal_gguf_fp("merge", mp, extra);
                if (!g_ost_cal.merge_from(extra, g_cal_merge_weight)) {
                    std::printf("!! calibration merge mismatch: %s\n", mp.c_str());
                    return 2;
                }
                std::printf("calibration merged (%s, w=%.2f): %s\n",
                            ex_strp ? "STRP" : "ECL1", g_cal_merge_weight, mp.c_str());
            }
        }
        if (g_ep_maxcut) {
            if (!g_ost_cal.valid()) {
                std::printf("!! --ep-maxcut needs --ostinato <cal> or --cal-load <cal>\n");
                return 2;
            }
            g_ep2 = gx::ost::solve_ep2_maxcut(g_ost_cal, g_ost_on);
            std::printf("max-cut EP2: cut %.3f -> %.3f (rms imbalance %.2f%% -> %.2f%%), hot-first=%d\n",
                        g_ep2.parity_cut_frac, g_ep2.maxcut_cut_frac, g_ep2.parity_rms_imbal,
                        g_ep2.maxcut_rms_imbal, (int)g_ost_on);
        }
    }
    // §44.15: expert pools are built once the dense half is resident, so the budget is real.
    // §45.1: --ostinato without --ep-maxcut uses the identity EP2 (inv_map must be populated)
    if (g_ost_on && !g_ep_maxcut) g_ep2 = gx::ost::make_identity_ep2(nlayers);
    // 45.8b: single-pass sequential pread pool loader by default; GX_POOL_OLD_MMAP=1 restores
    // the historical card-by-card mmap path byte-for-byte.
    if (std::getenv("GX_POOL_OLD_MMAP") == nullptr) {
        if (!expert_pool_both(E, nlayers)) return 2;
        GXH(hipDeviceSynchronize());
        drop_shard_pages(E);
        std::printf("  dropped shard pages after the both-card pool\n");
    } else {
        for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
            if (!expert_pool(E, E.c[r], nlayers)) return 2;
            // 44.49: expert_pool() just read every expert tensor byte.  Sync first, otherwise the
            // in-flight H2D copies re-fault the pages right after madvise() drops them.
            GXH(hipDeviceSynchronize());
            drop_shard_pages(E);
            std::printf("  rank %d: dropped shard pages after the pool\n", r);
        }
    }
    pool_sync_res_mask(E, nlayers);
    // v0.3.0 Phase 2B: MoE-first RAM guard (cap auto KV DramLru <= 3.0 GiB total when nhost > 0).
    if (gxt3_v03::p1_nvme_kv_enabled() && !g_kv_dram_mib_explicit) {
        int nhost_tot = 0;
        for (int r = 0; r < gx::ActiveSpec::kTP; ++r) nhost_tot += g_pool[r].nhost_total;
        const uint64_t prev_cap = g_kv_auto_dram_cap_card;
        const uint64_t new_cap = gxt3_v03::compute_moe_first_kv_dram_cap_card(
            prev_cap, nhost_tot, gx::ActiveSpec::kTP, g_kv_dram_mib_explicit,
            gxt3_v03::p1_moe_first_env_gib());
        if (nhost_tot > 0 && new_cap > 0ULL && (prev_cap == 0ULL || new_cap < prev_cap)) {
            g_kv_auto_dram_cap_card = new_cap;
            int shrunk = 0;
            for (int r = 0; r < gx::ActiveSpec::kTP; ++r)
                if (g_kv_pager[r] != nullptr && g_kv_pager[r]->apply_auto_dram_cap(new_cap)) ++shrunk;
            std::printf("  [kv-p2] MoE-first RAM guard: nhost=%d -> auto KV DramLru cap %.2f GiB total "
                        "(%.2f GiB/card, prev %.2f GiB/card, resized=%d/%d)\n",
                        nhost_tot, (double)(new_cap * (uint64_t)gx::ActiveSpec::kTP) / 1073741824.0,
                        (double)new_cap / 1073741824.0, (double)prev_cap / 1073741824.0,
                        shrunk, gx::ActiveSpec::kTP);
        }
    }
    // §45.2 + §47.1 Wave D0: release the ~50 MB co-activation matrix, but keep the 192 KB
    // per-layer hit prior (g_ost_cal.hits) alive for Tier-2 CUDA packing & two-zone overflow fill.
    g_ost_cal.coact.clear();
    g_ost_cal.coact.shrink_to_fit();
    g_bp4_disable_serve = (g_serve_port > 0 || g_serve_selftest || g_kv_nvme_selftest || g_batch_selftest);
    // Wave 7A.2 + §50.4 Phase B.2: pack provably 0-ULP Q8_0 bit-plane greedy lm_head AFTER
    // expert_pool_both() ONLY when experts are 100% VRAM-resident (nhost_total == 0); on
    // VRAM-starved --cpu-moe-cold packs (e.g. QFN-UD-Q4_K_XL), keep the 325 MiB/card for
    // LM prefill + ~110 more hot experts/card!
    if (gx_bp4::bp4_enabled() && !g_bp4_disable_serve && E.c[0].P.head_type == gx::kT_Q8_0 &&
        g_pool[0].nhost_total == 0) {
        const size_t res_mib = (gx::ActiveSpec::kTP > 1) ? 1024u : 2048u;
        bool all_bp4 = true;
        for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
            if (!gx_bp4::bp4_init_from_host_q8(E.c[r].bp4, E.c[r].g.head_rows.data(),
                                               (int)kHeadRowsLoc, (int)kEmbd, E.c[r].dev, res_mib)) {
                all_bp4 = false;
                break;
            }
            E.c[r].P.bp4 = &E.c[r].bp4;
        }
        if (!all_bp4) {
            for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
                (void)hipSetDevice(E.c[r].dev);
                gx_bp4::bp4_free(E.c[r].bp4);
                E.c[r].P.bp4 = nullptr;
            }
        }
    }
    for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
        std::vector<uint8_t>().swap(E.c[r].g.head_rows);
    }
    {   // 44.50: sticky drop.  The per-rank drop above runs right after each pool, but v3.1 still
        // drifted back to ~59 GB by the print below because the pools' remaining host-side copy
        // work re-faulted the pages.  Sync BOTH devices and drop once more, immediately before
        // the measurement, so the printed number is the real resident footprint.
        for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
            GXH(hipSetDevice(E.c[r].dev));
            GXH(hipDeviceSynchronize());
        }
        drop_shard_pages(E);
        // 44.50: measure inside the drop block.  A pool H2D that is still in flight re-faults
        // the pages microseconds after madvise(), so the number must be read right here.
        std::ifstream st2("/proc/self/status");
        std::string ln2;
        while (std::getline(st2, ln2))
            if (ln2.rfind("VmRSS", 0) == 0) { std::printf("  after expert_pool: %s\n", ln2.c_str()); break; }
    }
    {   // 44.49: prove the pool copies no longer pin the dead file pages
        std::ifstream st("/proc/self/status");
        std::string ln;
        while (std::getline(st, ln))
            if (ln.rfind("VmRSS", 0) == 0) { std::printf("  after expert_pool: %s\n", ln.c_str()); break; }
    }
    // 44.48/§45.1: tell the prefill stager how many host-resident experts each card has, per layer.
    for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
        prefill::pfch::pf_set_ex_host(r, g_pool[r].nhost, g_pool[r].stride_max);
        prefill::pfch::pf_set_ex_host_layers(r, g_pool[r].nhost_l, g_pool[r].nlayers);
        // §45.2: with --cpu-moe-cold the prefill stager must source the layer block from the plain
        // RAM pool (H2D from anonymous memory is legal and never faults `gcvm`).
        prefill::pfch::pf_set_ex_cpu_host(r, g_pool[r].host_cpu, g_pool[r].host_off,
                                          g_pool[r].nlayers);
        prefill::pfch::pf_set_ex_cpu_mmap(r, g_pool[r].host_mmap, g_pool[r].mmap_lay,
                                          &g_pool[r].mmap_slot_ge[0][0], g_pool[r].nlayers);
    }
    prefill::pfch::pf_set_pre_alloc_cb(pool_ovf_release);
    for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
        GXH(hipSetDevice(E.c[r].dev));
        GXH(hipStreamCreate(&E.st[r]));
        E.od[r] = std::make_unique<gx::OwnDispatch>(E.c[r].dev, E.st[r]);
    }
    wire_peers(E);
    ar_selftest(E);
    if (g_prefill_chunk > 1 && !std::getenv("GX_PF_NO_PREALLOC") &&
        g_cal_text.empty() && g_bal_text.empty() &&
        !g_tok_selftest && !g_serve_selftest && !g_kv_nvme_selftest && !g_batch_selftest &&
        !g_prefill_parity && !g_prefill_gemm_test && !g_pf_stage_test) {
        prefill::pfch::pf_prealloc(E, g_prefill_chunk);
    }
    // §45.2 + §53: Populate Tier-2 CUDA VRAM (after pf_prealloc so d0-borrow overflow segments are
    // known) and start the shared 7800X3D worker pool once.
#if !defined(__HIP_DEVICE_COMPILE__)
    if (g_cpu_moe_cold) {
        int nhost_any = 0;
        for (int r = 0; r < gx::ActiveSpec::kTP; ++r) nhost_any += g_pool[r].nhost_total;
        if (g_cuda_moe && nhost_any > 0) {
            const char* tier2_flag = g_hip_moe ? "--hip-moe" : "--cuda-moe";
            const char* tier2_tag  = g_hip_moe ? "hip-moe" : "cuda-moe";
            const char* tier2_kind = g_hip_moe ? "HIP" : "CUDA";
            GxCuModelDesc desc{nlayers, gx::ActiveSpec::kEmbd, gx::ActiveSpec::kFfn, gx::ActiveSpec::kTopK, gx::cpumoe::kMaxT};
            uint64_t budget = (g_cuda_moe_gib > 0.0f) ? (uint64_t)(g_cuda_moe_gib * 1073741824.0) : 0ull;
            std::string err;
            if (!g_cu_moe_bridge.load_and_init(g_cuda_moe_device, budget, desc, err, g_hip_moe)) {
                std::fprintf(stderr, "ERROR: %s init failed: %s\n", tier2_flag, err.c_str());
                return 2;
            }
            g_cu_moe_bridge.cpu_fallback_ptr = &g_cpu_moe_pool.cpu_fallbacks;

            // Read initial P.loc per rank so we record immutable cu_slot_by_exp[li] for det-adapt consistency.
            std::vector<int> init_exp_of_hs[2][gx::cpumoe::kMaxLayers];
            std::vector<uint8_t> ovf_shadow[2][gx::cpumoe::kMaxLayers];
            int max_nhost = 0;
            for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
                PoolInfo& P = g_pool[r];
                const size_t nloc = (size_t)nlayers * gx::ActiveSpec::kLocExp;
                GXH(hipSetDevice(E.c[r].dev));
                GXH(hipMemcpy(P.loc_pin, P.loc, nloc * sizeof(int), hipMemcpyDeviceToHost));
                for (int L = 0; L < nlayers && L < gx::cpumoe::kMaxLayers; ++L) {
                    const int nh = P.nhost_l[L];
                    const int nh_cap = nh + P.host_pad_l[L];
                    auto& m = g_cpu_moe_pool.card[r].lay[L];
                    m.cu_slot.assign((size_t)nh_cap, -1);
                    m.tier.assign((size_t)nh_cap, (uint8_t)3);
                    for (int li = 0; li < gx::ActiveSpec::kLocExp; ++li) m.cu_slot_by_exp[li] = -1;
                    init_exp_of_hs[r][L].assign((size_t)nh_cap, -1);
                    ovf_shadow[r][L].assign((size_t)nh_cap, 0);
                    const int* loc_l = P.loc_pin + (size_t)L * gx::ActiveSpec::kLocExp;
                    for (int li = 0; li < gx::ActiveSpec::kLocExp; ++li) {
                        if (loc_l[li] < 0) {
                            const int hs = ~loc_l[li];
                            if (hs >= 0 && hs < nh_cap) init_exp_of_hs[r][L][(size_t)hs] = li;
                        }
                    }
                    if (nh > max_nhost) max_nhost = nh;
                }
            }

            const bool have_cal = (g_ost_cal.nlayers == nlayers && !g_ost_cal.hits.empty());
            auto cal_raw = [&](int r, int L, int li) -> double {
                if (!have_cal || li < 0 || li >= gx::ActiveSpec::kLocExp) return 0.0;
                const size_t base = (size_t)L * gx::ActiveSpec::kLocExp;
                const int e = (gx::ActiveSpec::kTP > 1)
                                  ? (g_ep2.use_maxcut ? g_ep2.inv_map[r][base + (size_t)li] : (2 * li + r))
                                  : li;
                if (e >= 0 && e < gx::ost::kNExperts)
                    return (double)g_ost_cal.hits[(size_t)L * gx::ost::kNExperts + (size_t)e];
                return 0.0;
            };

            // Predict XTX d0-borrow overflow set (exact match to pool_ovf_populate's .cal order +
            // FFD bin-packing) so Pass 0 places the unshadowed DDR5 frontier first while preserving
            // strict DIFF=0 between --cuda-moe ON and OFF. Pass 1 still fills shadowed experts when
            // VRAM headroom remains (e.g. 100% of QFN IQ3_S).
            int ovf_shadow_cnt = 0;
            if (have_cal && d0_borrow_on() && !cuda_moe_ovf_aware()) {
                for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
                    PoolInfo& P = g_pool[r];
                    if (P.nhost_total <= 0) continue;
                    prefill::pfch::PfBorrowSeg segs[36];
                    const int nsegs = prefill::pfch::pf_get_borrow_segs(r, segs, 36);
                    if (nsegs <= 0) continue;
                    int64_t total_cap = 0;
                    for (int k = 0; k < nsegs; ++k) total_cap += (int64_t)segs[k].bytes;
                    if (total_cap < P.stride_max) continue;

                    struct SimOvf { double cal_d; int L; int li; int hs; };
                    std::vector<SimOvf> sc;
                    sc.reserve((size_t)P.nhost_total);
                    for (int L = 0; L < nlayers && L < gx::cpumoe::kMaxLayers; ++L) {
                        const double inv_s = 1.0 / (double)P.stride[L];
                        const int* loc_l = P.loc_pin + (size_t)L * gx::ActiveSpec::kLocExp;
                        for (int li = 0; li < gx::ActiveSpec::kLocExp; ++li) {
                            const int lv = loc_l[li];
                            if (lv >= 0) continue;
                            sc.push_back({cal_raw(r, L, li) * inv_s, L, li, ~lv});
                        }
                    }
                    std::sort(sc.begin(), sc.end(), [](const SimOvf& a, const SimOvf& b) {
                        if (a.cal_d != b.cal_d) return a.cal_d > b.cal_d;
                        return (a.L != b.L) ? (a.L < b.L) : (a.li < b.li);
                    });

                    int cnt_l[64] = {0};
                    bool layer_full[64] = {false};
                    void* lay_ptr[64] = {nullptr};
                    int64_t used = 0;
                    std::vector<size_t> placed;
                    placed.reserve(sc.size());
                    size_t scan_pos = 0;
                    for (; scan_pos < sc.size(); ++scan_pos) {
                        const SimOvf& c = sc[scan_pos];
                        if (cnt_l[c.L] >= 255) continue;
                        if (used + P.stride[c.L] > total_cap) break;
                        ++cnt_l[c.L];
                        used += P.stride[c.L];
                        placed.push_back(scan_pos);
                    }
                    while (!placed.empty() && !pool_pack_ovf_segs(nlayers, cnt_l, P.stride, segs, nsegs, lay_ptr)) {
                        const size_t ci = placed.back();
                        placed.pop_back();
                        const SimOvf& c = sc[ci];
                        --cnt_l[c.L];
                        used -= P.stride[c.L];
                        layer_full[c.L] = true;
                        if (ci < scan_pos) scan_pos = ci;
                    }
                    if (!placed.empty()) {
                        for (size_t ci = scan_pos; ci < sc.size(); ++ci) {
                            const SimOvf& c = sc[ci];
                            if (layer_full[c.L] || cnt_l[c.L] >= 255) continue;
                            if (used + P.stride[c.L] > total_cap) continue;
                            ++cnt_l[c.L];
                            void* try_ptr[64] = {nullptr};
                            if (pool_pack_ovf_segs(nlayers, cnt_l, P.stride, segs, nsegs, try_ptr)) {
                                used += P.stride[c.L];
                                placed.push_back(ci);
                            } else {
                                --cnt_l[c.L];
                                layer_full[c.L] = true;
                            }
                        }
                    }
                    for (size_t ci : placed) {
                        const SimOvf& c = sc[ci];
                        if (c.hs >= 0 && (size_t)c.hs < ovf_shadow[r][c.L].size()) {
                            ovf_shadow[r][c.L][(size_t)c.hs] = 1;
                            ++ovf_shadow_cnt;
                        }
                    }
                }
            }

            int uploaded = 0;
            bool layer_oom[gx::cpumoe::kMaxLayers] = {false};
            auto align256 = [](uint64_t x) -> uint64_t { return (x + 255ull) & ~255ull; };
            std::vector<uint8_t> cu_stage;
            if (g_pool[0].host_mmap && g_pool[0].stride_max > 0)
                cu_stage.resize((size_t)g_pool[0].stride_max);
            auto try_upload = [&](int r, int L, int hs, bool& io_err) -> bool {
                auto& m = g_cpu_moe_pool.card[r].lay[L];
                const uint8_t* gp = nullptr;
                const uint8_t* up = nullptr;
                const uint8_t* dp = nullptr;
                if (g_pool[r].host_mmap) {
                    const int li_u = init_exp_of_hs[r][L][(size_t)hs];
                    const int ge_u = (li_u >= 0) ? pool_ge_of_local(r, L, li_u) : (int)m.mmap_slot_ge[hs];
                    if (cu_stage.size() < (size_t)m.stride) cu_stage.resize((size_t)m.stride);
                    pool_read_mmap_expert(g_pool[r], L, ge_u, cu_stage.data());
                    gp = cu_stage.data();
                    up = cu_stage.data() + m.ex_gb;
                    dp = cu_stage.data() + m.ex_gb + m.ex_ub;
                } else {
                    const uint8_t* ex = m.host_base + (int64_t)hs * m.stride;
                    gp = ex;
                    up = ex + m.ex_gb;
                    dp = ex + m.ex_gb + m.ex_ub;
                }
                int32_t slot = -1;
                const int rc = g_cu_moe_bridge.alloc_expert_slot(
                    L,
                    gp, (size_t)m.ex_gb, (int)m.ex_gt, (int)m.ex_rbg,
                    up, (size_t)m.ex_ub, (int)m.ex_ut, (int)m.ex_rbu,
                    dp, (size_t)m.ex_db, (int)m.ex_dt, (int)m.ex_rbd,
                    &slot);
                if (rc == 0 && slot >= 0) {
                    m.cu_slot[(size_t)hs] = slot;
                    m.tier[(size_t)hs] = (uint8_t)2;
                    const int li = init_exp_of_hs[r][L][(size_t)hs];
                    if (li >= 0 && li < gx::ActiveSpec::kLocExp) m.cu_slot_by_exp[li] = slot;
                    ++uploaded;
                    return true;
                }
                if (rc == ENOMEM) {
                    // Slack-fill: larger-stride layers (e.g. L2 3.81 MiB) hitting ENOMEM must not
                    // abort smaller-stride layers (2.93 MiB) that still fit in remaining VRAM.
                    layer_oom[L] = true;
                } else {
                    std::fprintf(stderr, "WARN: %s alloc_expert_slot rc=%d at L%d r%d hs%d\n", tier2_flag, rc, L, r, hs);
                    io_err = true;
                }
                return false;
            };

            bool io_err = false;
            if (have_cal) {
                // Closed-form makespan-aware .cal packer:
                //   score = (h + 0.25) * sqrt(rem_mass[L]) * (stride[L] / cu_bytes[L])
                // Eliminates Ostinato's size bias against heavy layers (L2/L4/L30/L46/L47), shaves
                // worst DDR5 straggler layers first, and places Pass 0 (unshadowed frontier) before
                // Pass 1 (d0-borrow shadowed experts).
                struct CuCand { double h; int r; int li; int hs; };
                const int npass = (ovf_shadow_cnt > 0) ? 2 : 1;
                for (int pass = 0; pass < npass && !io_err; ++pass) {
                    std::vector<CuCand> stacks[gx::cpumoe::kMaxLayers];
                    size_t cur_idx[gx::cpumoe::kMaxLayers] = {0};
                    double rem_mass[gx::cpumoe::kMaxLayers] = {0.0};
                    double stride_ratio[gx::cpumoe::kMaxLayers] = {0.0};
                    for (int L = 0; L < nlayers && L < gx::cpumoe::kMaxLayers; ++L) {
                        if (layer_oom[L]) continue;
                        double mass = 0.0;
                        double ratio = 1.0;
                        for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
                            const int nh = g_pool[r].nhost_l[L];
                            const auto& m = g_cpu_moe_pool.card[r].lay[L];
                            if (nh > 0) {
                                const uint64_t cb = align256((uint64_t)m.ex_gb) +
                                                    align256((uint64_t)m.ex_ub) +
                                                    align256((uint64_t)m.ex_db);
                                if (cb > 0) ratio = (double)m.stride / (double)cb;
                            }
                            for (int hs = 0; hs < nh; ++hs) {
                                const bool is_sh = (ovf_shadow[r][L][(size_t)hs] != 0);
                                if ((pass == 0 && is_sh) || (pass == 1 && !is_sh)) continue;
                                const int li = init_exp_of_hs[r][L][(size_t)hs];
                                const double h = cal_raw(r, L, li);
                                stacks[L].push_back({h, r, li, hs});
                                mass += (h + 0.5) * (double)m.stride;
                            }
                        }
                        std::sort(stacks[L].begin(), stacks[L].end(), [](const CuCand& a, const CuCand& b) {
                            if (a.h != b.h) return a.h > b.h;
                            if (a.r != b.r) return a.r < b.r;
                            return a.li < b.li;
                        });
                        rem_mass[L] = std::max(1.0, mass);
                        stride_ratio[L] = ratio;
                    }
                    while (!io_err) {
                        int best_L = -1;
                        double best_sc = -1.0;
                        double best_h = -1.0;
                        for (int L = 0; L < nlayers && L < gx::cpumoe::kMaxLayers; ++L) {
                            if (layer_oom[L] || cur_idx[L] >= stacks[L].size()) continue;
                            const double h = stacks[L][cur_idx[L]].h;
                            const double sc = (h + 0.25) * std::sqrt(rem_mass[L]) * stride_ratio[L];
                            if (best_L < 0 || sc > best_sc || (sc == best_sc && h > best_h)) {
                                best_L = L;
                                best_sc = sc;
                                best_h = h;
                            }
                        }
                        if (best_L < 0) break;
                        const CuCand& c = stacks[best_L][cur_idx[best_L]];
                        if (try_upload(c.r, best_L, c.hs, io_err)) {
                            ++cur_idx[best_L];
                            const double dm = (c.h + 0.5) * (double)g_cpu_moe_pool.card[c.r].lay[best_L].stride;
                            rem_mass[best_L] = std::max(1.0, rem_mass[best_L] - dm);
                        }
                    }
                }
            } else {
                // Fallback without .cal: round-robin with ENOMEM slack-fill across layers.
                for (int hs = 0; hs < max_nhost && !io_err; ++hs) {
                    bool any_left = false;
                    for (int L = 0; L < nlayers && L < gx::cpumoe::kMaxLayers && !io_err; ++L) {
                        if (layer_oom[L]) continue;
                        for (int r = 0; r < gx::ActiveSpec::kTP && !io_err; ++r) {
                            if (hs >= g_pool[r].nhost_l[L] || layer_oom[L]) continue;
                            any_left = true;
                            (void)try_upload(r, L, hs, io_err);
                        }
                    }
                    if (!any_left) break;
                }
            }

            if (g_cu_moe_bridge.finalize_uploads() != 0) {
                std::fprintf(stderr, "ERROR: %s finalize_uploads failed\n", tier2_flag);
                return 2;
            }
            g_cpu_moe_pool.cu_bridge = &g_cu_moe_bridge;
            std::printf("  [%s] populated %d/%d cold experts (%.1f%%) into Tier-2 %s VRAM "
                        "(mode=%s, ovf_skip=%d, ovf_aware=%d)\n",
                        tier2_tag, uploaded, nhost_any, nhost_any ? (100.0 * uploaded / nhost_any) : 0.0,
                        tier2_kind,
                        have_cal ? "cal-makespan" : "rr-fallback",
                        ovf_shadow_cnt, cuda_moe_ovf_aware() ? 1 : 0);
            g_cu_moe_bridge.print_stats("init", 0);
        }
#if defined(__linux__)
        if (!g_nvme_moe_dir.empty() && nhost_any > 0) {
            // Stage 6.5: Partition coldest remaining Tier-3 experts into Tier-4 O_DIRECT HipFile P2P stores.
            std::vector<int> t4_exp_of_hs[2][gx::cpumoe::kMaxLayers];
            for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
                PoolInfo& P = g_pool[r];
                const size_t nloc = (size_t)nlayers * gx::ActiveSpec::kLocExp;
                GXH(hipSetDevice(E.c[r].dev));
                GXH(hipMemcpy(P.loc_pin, P.loc, nloc * sizeof(int), hipMemcpyDeviceToHost));
                for (int L = 0; L < nlayers && L < gx::cpumoe::kMaxLayers; ++L) {
                    const int nh_cap = P.nhost_l[L] + P.host_pad_l[L];
                    auto& m = g_cpu_moe_pool.card[r].lay[L];
                    if (m.tier.size() < (size_t)nh_cap) m.tier.assign((size_t)nh_cap, (uint8_t)3);
                    m.nvme_slot.assign((size_t)nh_cap, -1);
                    for (int li = 0; li < gx::ActiveSpec::kLocExp; ++li) m.nvme_slot_by_exp[li] = -1;
                    t4_exp_of_hs[r][L].assign((size_t)nh_cap, -1);
                    const int* loc_l = P.loc_pin + (size_t)L * gx::ActiveSpec::kLocExp;
                    for (int li = 0; li < gx::ActiveSpec::kLocExp; ++li) {
                        if (loc_l[li] < 0) {
                            const int hs = ~loc_l[li];
                            if (hs >= 0 && hs < nh_cap) t4_exp_of_hs[r][L][(size_t)hs] = li;
                        }
                    }
                }
            }

            const bool have_cal = (g_ost_cal.nlayers == nlayers && !g_ost_cal.hits.empty());
            auto cal_hits_of = [&](int r, int L, int li) -> uint64_t {
                if (!have_cal || li < 0 || li >= gx::ActiveSpec::kLocExp) return 0ull;
                const size_t base = (size_t)L * gx::ActiveSpec::kLocExp;
                const int e = (gx::ActiveSpec::kTP > 1)
                                  ? (g_ep2.use_maxcut ? g_ep2.inv_map[r][base + (size_t)li] : (2 * li + r))
                                  : li;
                if (e >= 0 && e < gx::ost::kNExperts)
                    return g_ost_cal.hits[(size_t)L * gx::ost::kNExperts + (size_t)e];
                return 0ull;
            };

            using T4Cand = gx::nv1::ShadowCand;
            std::vector<T4Cand> cands;
            uint64_t total_t3_bytes = 0ull;
            for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
                for (int L = 0; L < nlayers && L < gx::cpumoe::kMaxLayers; ++L) {
                    const auto& m = g_cpu_moe_pool.card[r].lay[L];
                    const int nh = g_pool[r].nhost_l[L];
                    for (int hs = 0; hs < nh; ++hs) {
                        if ((size_t)hs < m.tier.size() && m.tier[(size_t)hs] == (uint8_t)2) continue;
                        const int li = t4_exp_of_hs[r][L][(size_t)hs];
                        if (li < 0) continue;
                        const uint64_t b = (uint64_t)m.stride;
                        total_t3_bytes += b;
                        cands.push_back({cal_hits_of(r, L, li), r, L, li, hs, b});
                    }
                }
            }

            const bool nv1_on = gx::nv1::nv1_alloc_enabled();
            const bool nvw2_on = gx::nvmemoe::nvw2_enabled();
            uint64_t mem_avail = 0ull;
            const bool have_mem_avail = gx_mem_available_bytes(mem_avail);
            constexpr uint64_t kOsFloorBytes = 4ull << 30;  // 4.0 GiB OS/page-cache safety floor (legacy/NV-W2)
            uint64_t ddr5_budget_bytes = 0ull;
            uint64_t t35_budget_total = 0ull;
            std::vector<T4Cand> t4_sel[2];
            uint64_t rem_t3_bytes = total_t3_bytes;
            uint64_t t4_bytes = 0ull;

            if (nv1_on) {
                // Phase 1 (v0.3.0-NV1): 1A RssAnon-anchored DDR5 budgeting + 1C Shadow-Under-DDR5 packer.
                gx::nv1::Nv1BudgetInput bi{};
                bi.have_mem_total  = gx::nv1::read_mem_total_bytes(bi.mem_total_bytes);
                bi.have_rss_anon   = gx::nv1::read_self_rss_anon_bytes(bi.rss_anon_bytes);
                bi.have_mem_avail  = have_mem_avail;
                bi.mem_avail_bytes = mem_avail;
                uint64_t kv_res = g_kv_ram_cache_bytes;
                uint64_t kv_lru_tot = 0ull;
                for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
                    if (g_kv_pager[r] != nullptr) {
                        kv_lru_tot += (uint64_t)g_kv_pager[r]->lru.cap_pages *
                                      (uint64_t)g_kv_pager[r]->lru.entry_bytes;
                    }
                }
                if (!g_kv_dram_mib_explicit && kv_lru_tot > (3ull << 30)) kv_lru_tot = (3ull << 30);
                bi.kv_ram_reserve_bytes = gx::nv1::sat_add_u64(kv_res, kv_lru_tot);
                bi.headroom_gib = 3.0;
                if (const char* he = std::getenv("GX_NVME_MOE_HEADROOM_GIB"); he && *he) {
                    const double v = std::atof(he);
                    if (v >= 1.0 && v <= 48.0) bi.headroom_gib = v;
                }
                bi.os_floor_gib = 2.5;
                bi.max_t35_gib  = 2.5;
                if (const char* te = std::getenv("GX_NVME_T35_GIB"); te && *te) {
                    const double v = std::atof(te);
                    bi.max_t35_gib = (v <= 0.0) ? 0.0 : ((v > 2.5) ? 2.5 : v);
                }
                const auto br = gx::nv1::compute_nv1_ddr5_budget(bi);
                if (g_nvme_moe_ddr5_gib >= 0.0f) {
                    ddr5_budget_bytes = (uint64_t)((double)g_nvme_moe_ddr5_gib * 1073741824.0);
                } else {
                    ddr5_budget_bytes = br.ddr5_budget_bytes;
                }
                int t4_layers_touched = 0;
                if (have_cal) {
                    auto sr = gx::nv1::pack_shadow_under_ddr5(
                        cands, nlayers, ddr5_budget_bytes, g_ost_cal.tokens);
                    t4_sel[0]         = std::move(sr.t4_sel[0]);
                    t4_sel[1]         = std::move(sr.t4_sel[1]);
                    rem_t3_bytes      = sr.rem_t3_bytes;
                    t4_bytes          = sr.t4_bytes;
                    t4_layers_touched = sr.t4_layers_touched;
                } else {
                    std::sort(cands.begin(), cands.end(), [](const T4Cand& a, const T4Cand& b) {
                        if (a.hits != b.hits) return a.hits < b.hits;
                        if (a.L != b.L) return a.L > b.L;
                        if (a.r != b.r) return a.r < b.r;
                        return a.li > b.li;
                    });
                    std::vector<uint8_t> touched((size_t)nlayers, 0u);
                    for (const auto& c : cands) {
                        if (rem_t3_bytes <= ddr5_budget_bytes) break;
                        t4_sel[c.r].push_back(c);
                        rem_t3_bytes -= c.bytes;
                        t4_bytes += c.bytes;
                        if (c.L >= 0 && c.L < nlayers && !touched[(size_t)c.L]) {
                            touched[(size_t)c.L] = 1u;
                            ++t4_layers_touched;
                        }
                    }
                }
                t35_budget_total = gx::nv1::compute_nv1_t35_budget(bi, br, rem_t3_bytes, t4_bytes, nvw2_on);
                std::printf("  [nvme-moe] nv1-alloc: mem_total=%.2f rss_anon=%.2f kv_res=%.2f hr=%.2f -> budget=%.2f GiB | t4_layers=%d/%d\n",
                            (double)bi.mem_total_bytes / 1073741824.0,
                            (double)bi.rss_anon_bytes / 1073741824.0,
                            (double)bi.kv_ram_reserve_bytes / 1073741824.0,
                            bi.headroom_gib,
                            (double)ddr5_budget_bytes / 1073741824.0,
                            t4_layers_touched, nlayers);
            } else {
                // Sort coldest first (ascending Ostinato hit count; deterministic tie-break).
                std::sort(cands.begin(), cands.end(), [](const T4Cand& a, const T4Cand& b) {
                    if (a.hits != b.hits) return a.hits < b.hits;
                    if (a.L != b.L) return a.L > b.L;
                    if (a.r != b.r) return a.r < b.r;
                    return a.li > b.li;
                });
                if (g_nvme_moe_ddr5_gib >= 0.0f) {
                    ddr5_budget_bytes = (uint64_t)((double)g_nvme_moe_ddr5_gib * 1073741824.0);
                } else {
                    double hr_gib = nvw2_on ? 5.5 : 8.0;
                    if (const char* he = std::getenv("GX_NVME_MOE_HEADROOM_GIB"); he && *he) {
                        const double v = std::atof(he);
                        if (v >= 1.0 && v <= 48.0) hr_gib = v;
                    }
                    const uint64_t hr_bytes = (uint64_t)(hr_gib * 1073741824.0);
                    if (have_mem_avail && mem_avail > hr_bytes &&
                        (!nvw2_on || mem_avail > kOsFloorBytes)) {
                        ddr5_budget_bytes = mem_avail - hr_bytes;
                    }
                }
                for (const auto& c : cands) {
                    if (rem_t3_bytes <= ddr5_budget_bytes) break;
                    t4_sel[c.r].push_back(c);
                    rem_t3_bytes -= c.bytes;
                    t4_bytes += c.bytes;
                }
                if (nvw2_on && t4_bytes > 0ull && have_mem_avail &&
                    mem_avail > (kOsFloorBytes + rem_t3_bytes)) {
                    const uint64_t safe_slack = mem_avail - kOsFloorBytes - rem_t3_bytes;
                    double want_t35_gib = 2.5;
                    if (const char* te = std::getenv("GX_NVME_T35_GIB"); te && *te) {
                        const double v = std::atof(te);
                        want_t35_gib = (v <= 0.0) ? 0.0 : ((v > 2.5) ? 2.5 : v);
                    }
                    const uint64_t cap_bytes = (uint64_t)(want_t35_gib * 1073741824.0);
                    const uint64_t cand_t35 = std::min(safe_slack, std::min(cap_bytes, t4_bytes));
                    if (cand_t35 >= (256ull << 20)) t35_budget_total = cand_t35;
                }
            }
            g_nvme_moe_bridge.set_t35_budget_per_card(t35_budget_total / (uint64_t)gx::ActiveSpec::kTP);
            const size_t n_t4_tot = t4_sel[0].size() + t4_sel[1].size();
            const size_t n_t3_tot = cands.size() - n_t4_tot;
            const double t4_frac = cands.empty() ? 0.0 : ((double)n_t4_tot / (double)cands.size());
            std::printf("  [nvme-moe] partition: t3_ddr5=%zu (%.2f GiB <= budget %.2f GiB), t4_nvme=%zu (%.2f GiB, %.1f%% of cold)\n",
                        n_t3_tot, (double)rem_t3_bytes / 1073741824.0, (double)ddr5_budget_bytes / 1073741824.0,
                        n_t4_tot, (double)t4_bytes / 1073741824.0, 100.0 * t4_frac);

            if (n_t4_tot > 0u) {
                std::string mtag = "gfx11_model";
                uint64_t shard0_sz = 0ull;
                if (!paths.empty()) {
                    const std::string& p0 = paths[0];
                    const size_t sl = p0.find_last_of('/');
                    mtag = (sl != std::string::npos) ? p0.substr(sl + 1) : p0;
                    if (mtag.size() > 60u) mtag.resize(60u);
                    struct stat st0{};
                    if (::stat(p0.c_str(), &st0) == 0) shard0_sz = (uint64_t)st0.st_size;
                }
                for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
                    if (t4_sel[r].empty()) continue;
                    // Sort deterministically by (L, li) for cacheable fingerprint & sequential disk layout.
                    std::sort(t4_sel[r].begin(), t4_sel[r].end(), [](const T4Cand& a, const T4Cand& b) {
                        return (a.L != b.L) ? (a.L < b.L) : (a.li < b.li);
                    });
                    PoolInfo& P = g_pool[r];
                    std::vector<gx::nvme::ExpertWriteSpec> specs;
                    specs.reserve(t4_sel[r].size());
                    uint64_t fp = 14695981039346656037ull;
                    fp = gx::nvmemoe::NvmeMoeBridge::fnv1a_step(fp, (uint64_t)r);
                    fp = gx::nvmemoe::NvmeMoeBridge::fnv1a_step(fp, (uint64_t)nlayers);
                    fp = gx::nvmemoe::NvmeMoeBridge::fnv1a_step(fp, (uint64_t)gx::ActiveSpec::kLocExp);
                    fp = gx::nvmemoe::NvmeMoeBridge::fnv1a_step(fp, (uint64_t)gx::ActiveSpec::kEmbd);
                    fp = gx::nvmemoe::NvmeMoeBridge::fnv1a_step(fp, (uint64_t)gx::ActiveSpec::kFfn);
                    fp = gx::nvmemoe::NvmeMoeBridge::fnv1a_step(fp, shard0_sz);
                    for (char ch : mtag) fp = gx::nvmemoe::NvmeMoeBridge::fnv1a_step(fp, (uint64_t)(uint8_t)ch);
                    for (const auto& c : t4_sel[r]) {
                        const auto& m = g_cpu_moe_pool.card[r].lay[c.L];
                        gx::nvme::ExpertWriteSpec ws{};
                        ws.layer     = (uint32_t)c.L;
                        ws.local_exp = (uint32_t)c.li;
                        if (P.host_mmap) {
                            const int ge = pool_ge_of_local(r, c.L, c.li);
                            ws.gate_raw = P.mmap_lay[c.L].g_ptr + (size_t)ge * (size_t)m.ex_gb;
                            ws.up_raw   = P.mmap_lay[c.L].u_ptr + (size_t)ge * (size_t)m.ex_ub;
                            ws.down_raw = P.mmap_lay[c.L].d_ptr + (size_t)ge * (size_t)m.ex_db;
                        } else {
                            const uint8_t* ex = m.host_base + (int64_t)c.hs * m.stride;
                            ws.gate_raw = ex;
                            ws.up_raw   = ex + m.ex_gb;
                            ws.down_raw = ex + m.ex_gb + m.ex_ub;
                        }
                        ws.gate_bytes = (uint32_t)m.ex_gb; ws.gate_type = m.ex_gt; ws.gate_rb = (uint32_t)m.ex_rbg;
                        ws.up_bytes   = (uint32_t)m.ex_ub; ws.up_type   = m.ex_ut; ws.up_rb   = (uint32_t)m.ex_rbu;
                        ws.down_bytes = (uint32_t)m.ex_db; ws.down_type = m.ex_dt; ws.down_rb = (uint32_t)m.ex_rbd;
                        specs.push_back(ws);
                        fp = gx::nvmemoe::NvmeMoeBridge::fnv1a_step(fp, ((uint64_t)c.L << 32) | (uint64_t)c.li);
                        fp = gx::nvmemoe::NvmeMoeBridge::fnv1a_step(fp, ((uint64_t)ws.gate_type << 32) | ws.gate_bytes);
                        fp = gx::nvmemoe::NvmeMoeBridge::fnv1a_step(fp, ((uint64_t)ws.down_type << 32) | ws.down_bytes);
                    }
                    char fname[128];
                    std::snprintf(fname, sizeof(fname), "t4_r%d_%016llx.gxnvme", r, (unsigned long long)fp);
                    gx::nvme::NvmeStoreModelMeta smeta{};
                    smeta.rank      = (uint32_t)r;
                    smeta.n_layers  = (uint32_t)nlayers;
                    smeta.n_loc_exp = (uint32_t)gx::ActiveSpec::kLocExp;
                    smeta.embd      = (uint32_t)gx::ActiveSpec::kEmbd;
                    smeta.moe_inter = (uint32_t)gx::ActiveSpec::kFfn;
                    smeta.top_k     = (uint32_t)gx::ActiveSpec::kTopK;
                    smeta.model_tag = mtag;
                    std::string nerr;
                    if (!g_nvme_moe_bridge.init_card(r, E.c[r].dev, g_nvme_moe_dir, fname, smeta, specs,
                                                     g_nvme_moe_rebuild, t4_frac, nerr)) {
                        std::fprintf(stderr, "ERROR: --nvme-moe rank %d init failed: %s\n", r, nerr.c_str());
                        g_nvme_moe_bridge.shutdown();
                        return 2;
                    }
                    // Populate LayerMeta nvme_slot + drop Tier-4 GGUF mmap pages from Linux page cache.
                    const auto& cs = g_nvme_moe_bridge.card[r];
                    for (const auto& c : t4_sel[r]) {
                        auto& m = g_cpu_moe_pool.card[r].lay[c.L];
                        const int32_t nsl = cs.store.find_slot((uint32_t)c.L, (uint32_t)c.li);
                        if (nsl >= 0) {
                            m.nvme_slot[(size_t)c.hs] = nsl;
                            m.nvme_slot_by_exp[c.li] = nsl;
                            m.tier[(size_t)c.hs] = (uint8_t)4;
                        }
                        if (P.host_mmap) {
                            auto drop_slice = [](const uint8_t* ptr, size_t len) {
                                const uintptr_t p0 = ((uintptr_t)ptr + 4095u) & ~(uintptr_t)4095u;
                                const uintptr_t p1 = ((uintptr_t)ptr + len) & ~(uintptr_t)4095u;
                                if (p1 > p0) (void)::madvise((void*)p0, (size_t)(p1 - p0), MADV_DONTNEED);
                            };
                            const int ge = pool_ge_of_local(r, c.L, c.li);
                            drop_slice(P.mmap_lay[c.L].g_ptr + (size_t)ge * (size_t)m.ex_gb, (size_t)m.ex_gb);
                            drop_slice(P.mmap_lay[c.L].u_ptr + (size_t)ge * (size_t)m.ex_ub, (size_t)m.ex_ub);
                            drop_slice(P.mmap_lay[c.L].d_ptr + (size_t)ge * (size_t)m.ex_db, (size_t)m.ex_db);
                        }
                    }
                    if (P.ring && cs.p2p_active) {
                        P.ring->t4_ring       = cs.h_ring;
                        P.ring->t4_vram_uc    = cs.d_vram_uc;
                        P.ring->t4_hbuf       = cs.d_hbuf;
                        P.ring->t4_cap        = cs.slot_cap;
                        P.ring->t4_layer_mask = cs.layer_mask;
                    }
                }
                g_nvme_moe_bridge.mark_active();
                g_cpu_moe_pool.nvme_bridge = &g_nvme_moe_bridge;
            }
        }
#endif
        if (nhost_any > 0) g_cpu_moe_pool.start(g_cpu_moe_threads);
    }
#endif
    if (g_batch_selftest) {
        const int brc = run_batch_selftest(E);
        kv_pager_shutdown_all();
#if !defined(__HIP_DEVICE_COMPILE__)
        cpu_moe_teardown_all("batch-selftest");
#endif
        return brc;
    }
    // §45.1: calibration / held-out balance runs (tokenizer needed, so after ar_selftest)
    if (!g_cal_text.empty() || !g_bal_text.empty()) {
        std::string metapath = paths.empty() ? std::string() : paths[0];
        const size_t f2 = metapath.find("-00002-of-");
        if (f2 != std::string::npos)
            metapath = metapath.substr(0, f2) + "-00001-of-" + metapath.substr(f2 + 12);
        std::string terr;
        if (!gxsrv::g_tok.load_from_meta(metapath, terr)) {
            std::printf("!! tokenizer load failed (%s): %s\n", metapath.c_str(), terr.c_str());
            return 4;
        }
        if (!g_cal_text.empty()) {
            gx::ost::CalStats cal;
            const int rc = s45_cal_run(E, g_cal_text, g_cal_tokens, cal);
            if (rc) return rc;
            if constexpr (gx::ActiveSpec::kTP > 1) {
                const gx::ost::Ep2Plan mc = gx::ost::solve_ep2_maxcut(cal, true);
                std::printf("  cal ep2: cut %.3f (parity %.3f), rms imbalance %.2f%% -> %.2f%%\n",
                            mc.maxcut_cut_frac, mc.parity_cut_frac, mc.parity_rms_imbal, mc.maxcut_rms_imbal);
            } else {
                std::printf("  cal tp1: %d layers, %llu routed tokens (single-card identity EP)\n",
                            cal.nlayers, (unsigned long long)cal.tokens);
            }
            if (!g_cal_out.empty()) {
                if (g_model_gguf_fp != 0ull) {
                    cal.has_gguf_fp = true;
                    cal.gguf_fp = g_model_gguf_fp;
                    cal.shard0_bytes = g_model_shard0_bytes;
                }
                if (!cal.save(g_cal_out)) {
                    std::printf("!! calibration save failed: %s\n", g_cal_out.c_str());
                    return 2;
                }
                std::printf("  calibration saved: %s (gguf_fp=0x%016llx, shard0=%llu B)\n",
                            g_cal_out.c_str(), (unsigned long long)cal.gguf_fp,
                            (unsigned long long)cal.shard0_bytes);
            }
            return 0;
        }
        gx::ost::CalStats bal;
        g_bal_lay.clear();
        g_bal_ids.clear();
        prefill::pfch::pf_set_bal_tap(s45_bal_tap);
        const int rc = s45_cal_run(E, g_bal_text, 2048, bal);
        prefill::pfch::pf_set_bal_tap(nullptr);
        if (rc) return rc;
        if (g_ep_maxcut) g_ep2 = gx::ost::solve_ep2_maxcut(bal, true);
        s45_balance_print(bal);
    }
    // §44.29 Phase 4C: tokenizer / serve selftests and the OpenAI-compatible server    // Â§44.29 Phase 4C: tokenizer / serve selftests and the OpenAI-compatible server
    if (g_tok_selftest || g_serve_selftest || g_kv_nvme_selftest || g_serve_port > 0) {
        std::string metapath = paths.empty() ? std::string() : paths[0];
        const size_t f2 = metapath.find("-00002-of-");
        if (f2 != std::string::npos)
            metapath = metapath.substr(0, f2) + "-00001-of-" + metapath.substr(f2 + 12);
        std::string terr;
        if (!gxsrv::g_tok.load_from_meta(metapath, terr)) {
            std::printf("!! tokenizer load failed (%s): %s\n", metapath.c_str(), terr.c_str());
            return 4;
        }
        if (!model_arg.empty()) {
            gxsrv::g_cfg.pack = gx_basename(paths.empty() ? model_arg : paths[0]);
        } else {
            gxsrv::g_cfg.pack = (g_pack_id == 0) ? "Q2_0"
                                : (g_pack_id == 1) ? "UD-IQ3_XXS"
                                : (g_pack_id == 2) ? "IQ3_S"
                                : (g_pack_id == 4) ? "Qwen4-35B-UD-Q4_K_XL"
                                : (g_pack_id == 5) ? "Qwen4-35B-Q8_0"
                                : (g_pack_id == 6) ? "Qwen4-35B-IQ3_S"
                                : (g_pack_id == 7) ? "UD-Q4_K_XL" : "v3.1";
        }
        std::printf("tokenizer: %d tokens, eos %d, bos %d, im_end %d, from %s\n", gxsrv::g_tok.n_vocab,
                    gxsrv::g_tok.eos_id, gxsrv::g_tok.bos_id, gxsrv::g_tok.im_end_id, metapath.c_str());
        std::fflush(stdout);
        if (g_tok_selftest) {
            const int rc = gxsrv::tok_selftest();
            std::printf("tok selftest rc=%d\n", rc);
            return rc;
        }
        if (!g_kv_disk_budget_cli_set) {
            if (const char* env_gb = std::getenv("GX_KV_CACHE_MAX_GIB")) {
                if (*env_gb) {
                    const long long gb = std::atoll(env_gb);
                    g_kv_disk_budget_bytes = (gb > 0) ? ((uint64_t)gb << 30) : 0ULL;
                }
            }
        }
        gxsrv::serve_set_kv_cache(g_kv_cache_dir, g_kv_cache_slots, g_kv_disk_budget_bytes,
                                  g_kv_ram_cache_bytes, g_kv_ttl_days);
        if (g_kv_nvme_selftest) {
            const int rc = gxsrv::serve_nvme_selftest(E, g_kv_cache_dir);
            std::printf("kv nvme selftest rc=%d\n", rc);
            kv_pager_shutdown_all();
            return rc;
        }
        if (g_serve_selftest) {
            const int rc = gxsrv::serve_selftest(E);
            std::printf("serve selftest rc=%d\n", rc);
            kv_pager_shutdown_all();
            return rc;
        }
        const int src = gxsrv::serve_main(E, g_serve_host, g_serve_port);
        pool_save_session_cal(nlayers);
        kv_pager_shutdown_all();
#if !defined(__HIP_DEVICE_COMPILE__)
        cpu_moe_teardown_all("serve");
#endif
        return src;
    }

    // ---------------------------------------------------------------- Â§44.23 prefill gates
    if (g_pf_stage_test > 0) {
        const int prc = prefill::pf_stage_test(E, g_pf_stage_test);
        std::printf("prefill stage test: rc=%d\n", prc);
        return prc;
    }
    if (g_pf_shexp_test > 0) {
        const int prc = prefill::pf_shexp_test(E, g_pf_shexp_test);
        std::printf("prefill shexp stage test: rc=%d\n", prc);
        return prc;
    }
    if (g_prefill_gemm_test > 0) {
        const int prc = prefill::pf_selftest(E, g_prefill_gemm_test);
        std::printf("prefill gemm test: rc=%d\n", prc);
        return prc;
    }
    if (g_prefill_bench > 0 || g_prefill_parity > 0) {
        const int64_t prose[] = {760, 2235, 324, 55965, 51624, 42942, 279, 30129, 1396,
                                 11129, 11, 24217, 1754, 2923, 430, 551, 995, 364, 34227, 1578, 13};
        const int np = (int)(sizeof(prose) / sizeof(prose[0]));
        const int N = g_prefill_bench > 0 ? g_prefill_bench : g_prefill_parity;
        std::vector<int64_t> pids;
        pids.reserve((size_t)N);
        for (int i = 0; i < N; ++i) pids.push_back(prose[i % np]);
        if (g_prefill_parity > 0)
            return prefill_parity(E, pids, g_prefill_chunk > 1 ? g_prefill_chunk : 8);
        reset_state(E);
        double pms = 0.0;
        if (!prefill_chunked_timed(E, pids, g_prefill_chunk, &pms)) return 3;
        size_t fr = 0, tot = 0;
        if (hipSetDevice(E.c[0].dev) == hipSuccess) hipMemGetInfo(&fr, &tot);
        std::printf("\n  prefill %d tok in %.3f s = %.1f tok/s (chunk %d, %s, %s) | free %.2f / %.2f GiB\n",
                    N, pms / 1000.0, (double)N / (pms / 1000.0),
                    g_prefill_chunk > 1 ? (g_prefill_chunk > (int)gx::tp2::kMaxT ? (int)gx::tp2::kMaxT
                                                                               : g_prefill_chunk)
                                        : 1,
                    (g_kv_i8 == 2) ? "kv nvfp4" : (g_kv_i8 ? "kv int8" : "kv fp16"), g_idx_on ? "indexer 1" : "indexer 0",
                    (double)fr / 1073741824.0, (double)tot / 1073741824.0);
        return 0;
    }
    ar_prof_setup(E);
// ---------------------------------------------------------------- stage diag
    if (g_stage) {
        std::printf("\n-- stage diag: L0 per-stage taps (both cards) --\n");
        reset_state(E);
        push_token(E, 760, true);
        auto sync_all = [&]() {
            for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
                GXH(hipSetDevice(E.c[r].dev));
                GXH(hipStreamSynchronize(E.st[r]));
            }
        };
        auto dumpf = [&](int r, float* d, int64_t n, const char* nm) {
            std::vector<float> h((size_t)n, 0.f);
            GXH(hipSetDevice(E.c[r].dev));
            GXH(hipMemcpy(h.data(), d, (size_t)n * 4, hipMemcpyDeviceToHost));
            write_file(evdir + "/" + nm, h.data(), (size_t)n * 4u);
        };
        auto run_phase = [&](int L, int ph) {
            for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
                Card& C = E.c[r];
                GXH(hipSetDevice(C.dev));
                gx::tp2::tp2_layer_phase(C.P, C.lay_dev, C.lay_h.data(), C.conv_base, C.ssm_base,
                                         L, ph, E.st[r], nullptr);
            }
            sync_all();
        };
        // ---- L0 phase 0: HC read (attn) + GDN
        run_phase(0, 0);
        for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
            char b[64];
            std::snprintf(b, sizeof b, "c%d_at_xn.f32", r); dumpf(r, E.c[r].P.xn, gx::tp2::kD, b);
            std::snprintf(b, sizeof b, "c%d_at_lo.f32", r); dumpf(r, E.c[r].P.lo, gx::tp2::kLR, b);
            std::snprintf(b, sizeof b, "c%d_at_gate.f32", r); dumpf(r, E.c[r].P.gate, gx::tp2::kD, b);
            std::snprintf(b, sizeof b, "c%d_at_gated.f32", r); dumpf(r, E.c[r].P.gated, gx::tp2::kD, b);
            std::snprintf(b, sizeof b, "c%d_at_mixed.f32", r); dumpf(r, E.c[r].P.mixed, gx::tp2::kEmbd, b);
            std::snprintf(b, sizeof b, "c%d_at_inject.f32", r); dumpf(r, E.c[r].P.inject, gx::tp2::kHc, b);
            std::snprintf(b, sizeof b, "c%d_gd_qkv.f32", r); dumpf(r, E.c[r].P.qkv, gx::tp2::kGdnQkvLoc, b);
            std::snprintf(b, sizeof b, "c%d_gd_y.f32", r); dumpf(r, E.c[r].P.y, gx::tp2::kGdnQkvLoc, b);
            std::snprintf(b, sizeof b, "c%d_gd_ssmo.f32", r); dumpf(r, E.c[r].P.ssm_o, gx::tp2::kGdnGateLoc, b);
            std::snprintf(b, sizeof b, "c%d_gd_z.f32", r); dumpf(r, E.c[r].P.z, gx::tp2::kGdnGateLoc, b);
            std::snprintf(b, sizeof b, "c%d_gd_partial.f32", r); dumpf(r, E.c[r].P.block_out, gx::tp2::kEmbd, b);
        }
        // ---- AR, then phase 1: hc_write + HC read (ffn) + MoE
        ar2(E);
        sync_all();
        for (int r = 0; r < gx::ActiveSpec::kTP; ++r)
            { char b[64]; std::snprintf(b, sizeof b, "c%d_gd_ar.f32", r);
              dumpf(r, E.c[r].P.block_out, gx::tp2::kEmbd, b); }
        run_phase(0, 1);
        for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
            char b[64];
            std::snprintf(b, sizeof b, "c%d_R_attn.f32", r); dumpf(r, E.c[r].P.R, gx::tp2::kD, b);
            std::snprintf(b, sizeof b, "c%d_ff_mixed.f32", r); dumpf(r, E.c[r].P.mixed, gx::tp2::kEmbd, b);
            std::snprintf(b, sizeof b, "c%d_ff_inject.f32", r); dumpf(r, E.c[r].P.inject, gx::tp2::kHc, b);
            std::snprintf(b, sizeof b, "c%d_ff_rlogits.f32", r); dumpf(r, E.c[r].P.router_logits, 512, b);
            std::snprintf(b, sizeof b, "c%d_ff_routed.f32", r); dumpf(r, E.c[r].P.routed, gx::tp2::kEmbd, b);
        }
        // ---- MoE needs its own AR (partial experts + shared), then phase 2: hc_write(ffn)
        ar2(E);
        sync_all();
        for (int r = 0; r < gx::ActiveSpec::kTP; ++r)
            { char b[64]; std::snprintf(b, sizeof b, "c%d_ff_ar.f32", r);
              dumpf(r, E.c[r].P.block_out, gx::tp2::kEmbd, b); }
        run_phase(0, 2);
        for (int r = 0; r < gx::ActiveSpec::kTP; ++r)
            { char b[64]; std::snprintf(b, sizeof b, "c%d_R_ffn.f32", r);
              dumpf(r, E.c[r].P.R, gx::tp2::kD, b); }
        // ---- L1 phase 0: PLE (L1 only) run stage-by-stage for taps, then HC read + GDN
        for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
            Card& C = E.c[r];
            GXH(hipSetDevice(C.dev));
            Args& P = C.P;
            hipStream_t st = E.st[r];
            char b[64];
            std::snprintf(b, sizeof b, "c%d_ple_emb.f32", r); dumpf(r, P.ple_emb, gx::tp2::kEmbd, b);
            gx::tp2::k_ple_key<<<gx::tp2::grd(gx::tp2::kD, 8), 256, 0, st>>>(P);
            GXH(hipGetLastError());
            std::snprintf(b, sizeof b, "c%d_ple_key_raw.f32", r); dumpf(r, P.ple_key_out, gx::tp2::kD, b);
            gx::tp2::k_ple_value<<<gx::tp2::grd(gx::tp2::kEmbd, 8), 256, 0, st>>>(P);
            GXH(hipGetLastError());
            std::snprintf(b, sizeof b, "c%d_ple_value.f32", r); dumpf(r, P.ple_value_out, gx::tp2::kEmbd, b);
            gx::tp2::k_ple_norm_to<<<gx::tp2::kHc, 256, 0, st>>>(P.R, (const float*)P.ple_nq, P.gated);
            GXH(hipGetLastError());
            std::snprintf(b, sizeof b, "c%d_ple_q.f32", r); dumpf(r, P.gated, gx::tp2::kD, b);
            gx::tp2::k_ple_norm<<<gx::tp2::kHc, 256, 0, st>>>(P.ple_key_out, (const float*)P.ple_nk);
            GXH(hipGetLastError());
            std::snprintf(b, sizeof b, "c%d_ple_k.f32", r); dumpf(r, P.ple_key_out, gx::tp2::kD, b);
            gx::tp2::k_ple_score<<<gx::tp2::kHc, 256, 0, st>>>(P);
            GXH(hipGetLastError());
            std::snprintf(b, sizeof b, "c%d_ple_score.f32", r); dumpf(r, P.ple_score, gx::tp2::kHc, b);
            gx::tp2::k_ple_gate<<<1, 32, 0, st>>>(P);
            GXH(hipGetLastError());
            std::snprintf(b, sizeof b, "c%d_ple_gate_t.f32", r); dumpf(r, P.ple_gate, gx::tp2::kHc, b);
            gx::tp2::k_ple_broadcast<<<gx::tp2::grd(gx::tp2::kD, 256), 256, 0, st>>>(P);
            GXH(hipGetLastError());
            std::snprintf(b, sizeof b, "c%d_ple_bcast.f32", r); dumpf(r, P.gated, gx::tp2::kD, b);
            gx::tp2::k_ple_norm_to<<<gx::tp2::kHc, 256, 0, st>>>(P.gated, (const float*)P.ple_nc, P.xn);
            GXH(hipGetLastError());
            std::snprintf(b, sizeof b, "c%d_ple_xn.f32", r); dumpf(r, P.xn, gx::tp2::kD, b);
            gx::tp2::k_ple_conv<<<gx::tp2::grd(gx::tp2::kD, 64), 64, 0, st>>>(P);
            GXH(hipGetLastError());
            std::snprintf(b, sizeof b, "c%d_ple_R.f32", r); dumpf(r, P.R, gx::tp2::kD, b);
            // continue the layer exactly as phase 0 would (state pointers must be advanced
            // to layer 1 first Ã¢â‚¬â€ tp2_gdn reads P.conv_st / P.ssm_st / P.lay)
            P.lay = E.c[r].lay_dev + 1;
            P.conv_st = E.c[r].conv_base + (int64_t)1 * gx::tp2::kGdnQkvLoc * 4;
            P.ssm_st = E.c[r].ssm_base + (int64_t)1 * gx::tp2::kLocVHeads * 128 * 128;
            gx::tp2::tp2_hc_read(P, C.lay_h[1], 0, st);
            gx::tp2::tp2_gdn(P, C.lay_h[1], st);
        }
        sync_all();
        for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
            GXH(hipSetDevice(E.c[r].dev));
            char b[64];
            std::snprintf(b, sizeof b, "c%d_l1_at_xn.f32", r); dumpf(r, E.c[r].P.xn, gx::tp2::kD, b);
            std::snprintf(b, sizeof b, "c%d_l1_at_lo.f32", r); dumpf(r, E.c[r].P.lo, gx::tp2::kLR, b);
            std::snprintf(b, sizeof b, "c%d_l1_at_gate.f32", r); dumpf(r, E.c[r].P.gate, gx::tp2::kD, b);
            std::snprintf(b, sizeof b, "c%d_l1_at_gated.f32", r); dumpf(r, E.c[r].P.gated, gx::tp2::kD, b);
            std::snprintf(b, sizeof b, "c%d_l1_at_mixed.f32", r); dumpf(r, E.c[r].P.mixed, gx::tp2::kEmbd, b);
        }
        for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
            GXH(hipSetDevice(E.c[r].dev));
            gx::tp2::Args& P = E.c[r].P;
            char b[64];
            std::snprintf(b, sizeof b, "c%d_l1_gd_qkv.f32", r); dumpf(r, P.qkv, gx::tp2::kGdnQkvLoc, b);
            std::snprintf(b, sizeof b, "c%d_l1_gd_y.f32", r); dumpf(r, P.y, gx::tp2::kGdnQkvLoc, b);
            std::snprintf(b, sizeof b, "c%d_l1_gd_ssmo.f32", r); dumpf(r, P.ssm_o, gx::tp2::kGdnGateLoc, b);
            std::snprintf(b, sizeof b, "c%d_l1_gd_z.f32", r); dumpf(r, P.z, gx::tp2::kGdnGateLoc, b);
            std::snprintf(b, sizeof b, "c%d_l1_gd_partial.f32", r); dumpf(r, P.block_out, gx::tp2::kEmbd, b);
        }
        ar2(E);
        sync_all();
        for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
            GXH(hipSetDevice(E.c[r].dev));
            char b[64];
            std::snprintf(b, sizeof b, "c%d_l1_gd_ar.f32", r); dumpf(r, E.c[r].P.block_out, gx::tp2::kEmbd, b);
        }
        run_phase(1, 1);   // k_hc_write -> hc_read(1) -> moe  (no PLE re-run)
        sync_all();
        for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
            GXH(hipSetDevice(E.c[r].dev));
            gx::tp2::Args& P = E.c[r].P;
            char b[64];
            std::snprintf(b, sizeof b, "c%d_l1_R_attn.f32", r); dumpf(r, P.R, gx::tp2::kD, b);
            std::snprintf(b, sizeof b, "c%d_l1_ff_mixed.f32", r); dumpf(r, P.mixed, gx::tp2::kEmbd, b);
            std::snprintf(b, sizeof b, "c%d_l1_ff_inject.f32", r); dumpf(r, P.inject, gx::tp2::kHc, b);
        }
        // ---- compare the full-width (replicated) stages against the Â§44.4 oracle taps
        struct Pair { const char* mine; const char* ref; int64_t n; };
        const Pair pairs[] = {
            {"c0_at_xn.f32", "L0_at_xn.f32", gx::tp2::kD},
            {"c0_at_lo.f32", "L0_at_lo.f32", gx::tp2::kLR},
            {"c0_at_gate.f32", "L0_at_gate.f32", gx::tp2::kD},
            {"c0_at_gated.f32", "L0_at_gated.f32", gx::tp2::kD},
            {"c0_at_mixed.f32", "L0_at_mixed.f32", gx::tp2::kEmbd},
            {"c0_at_inject.f32", "L0_at_inject.f32", gx::tp2::kHc},
            {"c0_R_attn.f32", "L0_R_attn.f32", gx::tp2::kD},
            {"c0_ff_mixed.f32", "L0_ff_mixed.f32", gx::tp2::kEmbd},
            {"c0_ff_inject.f32", "L0_ff_inject.f32", gx::tp2::kHc},
            {"c0_R_ffn.f32", "L0_R_ffn.f32", gx::tp2::kD},
            {"c0_ple_emb.f32", "L1_ple_emb.p0", gx::tp2::kEmbd},
            {"c0_ple_key_raw.f32", "L1_ple_key_raw.p0", gx::tp2::kD},
            {"c0_ple_value.f32", "L1_ple_value.p0", gx::tp2::kEmbd},
            {"c0_ple_q.f32", "L1_ple_q.p0", gx::tp2::kD},
            {"c0_ple_k.f32", "L1_ple_k.p0", gx::tp2::kD},
            {"c0_ple_score.f32", "L1_ple_score.p0", gx::tp2::kHc},
            {"c0_ple_gate_t.f32", "L1_ple_gate_t.p0", gx::tp2::kHc},
            {"c0_ple_bcast.f32", "L1_ple_bcast.p0", gx::tp2::kD},
            {"c0_ple_xn.f32", "L1_ple_xn.p0", gx::tp2::kD},
            {"c0_ple_R.f32", "L1_ple_R.p0", gx::tp2::kD},
            {"c0_l1_at_xn.f32", "L1_at_xn.f32", gx::tp2::kD},
            {"c0_l1_at_gate.f32", "L1_at_gate.f32", gx::tp2::kD},
            {"c0_l1_at_mixed.f32", "L1_at_mixed.f32", gx::tp2::kEmbd},
            {"c0_l1_gd_ar.f32", "L1_blk_out.f32", gx::tp2::kEmbd},
            {"c0_l1_R_attn.f32", "L1_R_attn.f32", gx::tp2::kD},
            {"c0_l1_ff_mixed.f32", "L1_ff_mixed.f32", gx::tp2::kEmbd},
            {"c0_l1_ff_inject.f32", "L1_ff_inject.f32", gx::tp2::kHc},
        };
        const char* tdir_env = std::getenv("GX_TAPS");
        const std::string tapdir = tdir_env ? std::string(tdir_env) : (evdir + "/oracle_taps");
        for (const Pair& pr : pairs) {
            std::vector<uint8_t> a, bb;
            if (!read_file(evdir + "/" + pr.mine, a)) { std::printf("  (missing %s)\n", pr.mine); continue; }
            if (!read_file(tapdir + "/" + pr.ref, bb)) { std::printf("  (missing %s)\n", pr.ref); continue; }
            const Cmp c = compare((const float*)a.data(), (const float*)bb.data(), pr.n);
            std::printf("  %-20s cos %.8f  maxabs %.6f  |mine| %.4f  |ref| %.4f\n", pr.mine, c.cos,
                        c.maxabs, c.l2a, c.l2b);
            gate(c.cos >= 0.9995, pr.mine, "cos " + std::to_string(c.cos));
        }        if (g_stage_only) return g_fail ? 1 : 0;
    }

// ---------------------------------------------------------------- Â§44.18 batched T window
    if (g_bt_burst) {
        const int fill = g_bt_fill > 4 ? g_bt_fill : 5;
        const int rc = bt_burst_selftest(E, fill);
        kv_pager_shutdown_all();
#if !defined(__HIP_DEVICE_COMPILE__)
        cpu_moe_teardown_all("bt-burst");
#endif
        return rc;
    }
    if (g_bt_tree) {
        const int fill = g_bt_fill > 4 ? g_bt_fill : 5;
        return bt_tree_selftest(E, fill);
    }
    if (g_bt > 0 || !g_bt_multi.empty()) {
        static const int64_t cont[16] = {11751, 13, 248046, 9906, 11, 323, 358, 279,
                                         264, 315, 311, 304, 369, 389, 449, 439};
        const int fill = g_bt_fill > 4 ? g_bt_fill : 5;
        if (!g_bt_multi.empty()) {
            // one process, every width: parity -> graph -> rollback sweep
            for (size_t wi = 0; wi < g_bt_multi.size(); ++wi) {
                const int W = g_bt_multi[wi];
                std::printf("\n######## T=%d ########\n", W);
                if (!batch_parity(E, cont, W, fill)) return 3;
                if (!g_bt_only && !batch_graph_check(E, cont, W, fill)) return 3;
                if (!g_bt_only)
                    for (int a = 1; a < W; ++a)
                        if (!batch_rollback(E, cont, W, a, fill, g_bt_extra)) return 3;
            }
        } else if (g_bt_reps > 0) {
            if (!batch_stress(E, cont, g_bt, fill, g_bt_reps)) return 3;
        } else if (g_bt_diag_a >= 0) {
            if (!batch_rb_diag(E, cont, g_bt, g_bt_diag_a, fill)) return 3;
        } else if (g_bt_graph) {
            if (!batch_graph_check(E, cont, g_bt, fill)) return 3;
        } else if (g_bt_all) {
            if (!batch_parity(E, cont, g_bt, fill)) return 3;
            if (!batch_graph_check(E, cont, g_bt, fill)) return 3;
            for (int a = 1; a < g_bt; ++a)
                if (!batch_rollback(E, cont, g_bt, a, fill, g_bt_extra)) return 3;
        } else if (g_bt_accept < 0) {
            if (!batch_parity(E, cont, g_bt, fill)) return 3;
        } else {
            if (g_bt_accept == 0) {   // sweep every accept count 1..T-1
                for (int a = 1; a < g_bt; ++a)
                    if (!batch_rollback(E, cont, g_bt, a, fill, g_bt_extra)) return 3;
            } else if (!batch_rollback(E, cont, g_bt, g_bt_accept, fill, g_bt_extra)) {
                return 3;
            }
        }
        if (g_bt_only) {
            std::printf("\n=== batch-only: %s ===\n", g_fail ? "FAIL" : "PASS");
            return g_fail ? 1 : 0;
        }
    }

// ---------------------------------------------------------------- Â§44.36 KL dump
    if (!g_kl_dump.empty()) {
        const std::string ids_path = g_kl_dump + ".ids";
        std::vector<int64_t> ids;
        {
            FILE* fi = std::fopen(ids_path.c_str(), "rb");
            if (fi) {
                long long v = 0;
                while (std::fscanf(fi, "%lld", &v) == 1) ids.push_back((int64_t)v);
                std::fclose(fi);
                std::printf("kl: loaded %zu ids from %s\n", ids.size(), ids_path.c_str());
            }
        }
        if (ids.empty()) {
            std::string terr;
            if (g_kl_meta.empty() || !gxsrv::g_tok.load_from_meta(g_kl_meta, terr)) {
                std::printf("!! kl: tokenizer load failed (%s): %s\n", g_kl_meta.c_str(), terr.c_str());
                return 4;
            }
            const char* fl[2] = {
                g_eval_file.empty() ? "src/serve/http_server.hpp" : g_eval_file.c_str(),
                "src/kernels/tp2_tier2_t1.hip"};
            std::string corpus;
            for (int q = 0; q < 2; ++q) {
                FILE* f = std::fopen(fl[q], "rb");
                if (!f) continue;
                char buf[65536];
                size_t got = 0;
                while ((got = std::fread(buf, 1, sizeof buf, f)) > 0) corpus.append(buf, got);
                std::fclose(f);
            }
            ids = gxsrv::g_tok.encode(corpus, false);
            std::printf("kl: corpus %zu bytes -> %zu ids (want %d)\n", corpus.size(), ids.size(),
                        g_kl_tokens);
            if (ids.empty()) {
                std::printf("!! kl: empty corpus\n");
                return 4;
            }
            if ((int)ids.size() > g_kl_tokens) ids.resize((size_t)g_kl_tokens);
            while ((int)ids.size() < g_kl_tokens) ids.push_back(ids[0]);
            FILE* fids = std::fopen(ids_path.c_str(), "wb");
            if (fids) {
                for (size_t q = 0; q < ids.size(); ++q) std::fprintf(fids, "%lld\n", (long long)ids[q]);
                std::fclose(fids);
            }
        }
        reset_state(E);
        E.hist.clear();
        FILE* fo = std::fopen(g_kl_dump.c_str(), "wb");
        if (!fo) {
            std::printf("!! kl: cannot write %s\n", g_kl_dump.c_str());
            return 4;
        }
        std::vector<float> kl_lg;
        for (int ti = 0; ti < (int)ids.size(); ++ti) {
            // §50.1 Pass 3 rev3: pass nullptr so --kl-dump exercises production hook==nullptr
            // (A8HC + fused AR), reading logits via pinned g_logits_pin (GUARDRAILS §1.9).
            if (!run_token(E, ids[ti], ti, true, nullptr)) {
                std::fclose(fo);
                std::printf("!! kl: run_token failed at token %d\n", ti);
                return 3;
            }
            read_logits(E, kl_lg);
            if (kl_lg.size() != (size_t)kNVocab) {
                std::fclose(fo);
                std::printf("!! kl: logits %zu != %d\n", kl_lg.size(), kNVocab);
                return 4;
            }
            std::fwrite(kl_lg.data(), sizeof(float), kl_lg.size(), fo);
        }
        std::fclose(fo);
        std::printf("kl: wrote %zu tokens x %d f32 -> %s\n", ids.size(), kNVocab,
                    g_kl_dump.c_str());
        return 0;
    }

// ---------------------------------------------------------------- Gate A
    if (!g_eval_file.empty()) {
        if (g_mtp_parity > 0) {
            if (!mtp::mtp_ready(g_mtp)) {
                std::printf("!! --mtp-parity needs --mtp DIR\n");
                return 2;
            }
            const int rc = mtp::spec_parity_file(E, g_mtp, g_eval_file.c_str(), g_mtp_parity,
                                                 g_spec > 0 ? g_spec : 4, g_spec_min_p);
#if !defined(__HIP_DEVICE_COMPILE__)
            cpu_moe_teardown_all("mtp parity");
#endif
            std::printf("=== mtp parity exit %d ===\n", rc);
            return rc;
        }
        const int rc = run_eval(E, g_eval_file.c_str(), g_eval_out.c_str(), g_eval_gen);
        pool_save_session_cal(nlayers);
        if (const char* cd = std::getenv("GX_CAL_DUMP")) gx::tp2::cal_dump(cd);
        kv_pager_shutdown_all();
#if !defined(__HIP_DEVICE_COMPILE__)
        cpu_moe_teardown_all("eval");
#endif
        std::printf("=== eval mode exit %d ===\n", rc);
        return rc;
    }
    std::vector<int> chain;
    // Â§44.16: the oracle taps are Q2_0, so `--pack iq3xxs` compares TWO DIFFERENT quantizations of
    // the same checkpoint.  Their activations cannot match bit-for-bit (L0 moein cos is 0.9946
    // before any engine error), so the cross-quantization ("xo") gates use a looser cosine and do
    // not demand the oracle's exact greedy chain -- correctness for IQ3 is proven by argmax 11751,
    // rank parity, Gate B and tools/qeval_gx.py (20/20).
    const bool xo = g_pack_iq3 != 0;
    const double g_moein = xo ? 0.92 : 0.99;
    const double g_rall = xo ? 0.95 : 0.995;
    const double g_logits = xo ? 0.92 : 0.995;
    if (do_a) {
        std::printf("\n-- Gate A: un-captured TP2 oracle parity --%s\n",
                    xo ? " (cross-quantization: IQ3 vs Q2_0 taps)" : "");
        reset_state(E);
        static RunOut out;
        out.tap.assign((size_t)48 * 4 * kEmbd, 0.f);
        out.ids.assign((size_t)48 * 4 * 10, 0);
        out.r_all.assign((size_t)4 * kD, 0.f);
        const int64_t prompt[4] = {760, 6511, 314, 9338};
        for (int p = 0; p < 4; ++p) {
            if (!run_token(E, prompt[p], p, false, &out)) return 3;
            read_R(E, out.r_all.data() + (size_t)p * kD);
        }
        // per-layer moein + router-id gates
        double worst = 1.0, sum = 0.0;
        int worstL = -1, idhit = 0, idtot = 0;
        for (int L = 0; L < nlayers; ++L) {
            MoeIn m;
            if (!load_moein(oracle, L, m)) { std::printf("  no moein L%d\n", L); break; }
            const Cmp c = compare(out.tap.data() + (size_t)L * 4 * kEmbd, m.x.data(),
                                  (int64_t)4 * kEmbd);
            int hit = 0;
            for (int i = 0; i < 40; ++i)
                if (out.ids[(size_t)L * 40 + i] == m.ids[(size_t)i]) ++hit;
            idhit += hit; idtot += 40;
            sum += c.cos;
            if (c.cos < worst) { worst = c.cos; worstL = L; }
            // Â§44.16: every layer printed (the ladder needs the full 48-layer curve, not L%4).
            std::printf("  L%-2d cos %.6f  ids %2d/40  maxabs %.5f  l2 %.4f (ref %.4f)\n", L,
                        c.cos, hit, c.maxabs, c.l2a, c.l2b);
            if (!g_no_oracle)
                gate(c.cos >= g_moein, xo ? "gate 4a moein (iq3 >= 0.92)"
                                          : "gate 4a per-layer moein",
                     "L" + std::to_string(L));
            if (L < 4) {
                for (int p = 0; p < 4; ++p) {
                    const Cmp cp = compare(out.tap.data() + (size_t)L * 4 * kEmbd + (size_t)p * kEmbd,
                                           m.x.data() + (size_t)p * kEmbd, kEmbd);
                    std::printf("       L%d pos %d cos %.6f maxabs %.5f\n", L, p, cp.cos, cp.maxabs);
                    if (L < 2 && p < 2) {
                        std::printf("         ids mine:");
                        for (int k = 0; k < 10; ++k) std::printf(" %d", out.ids[(size_t)L * 40 + p * 10 + k]);
                        std::printf("  ref:");
                        for (int k = 0; k < 10; ++k) std::printf(" %d", m.ids[(size_t)p * 10 + k]);
                        std::printf("\n");
                    }
                }
            }
            if (L < 2) dump_tap(out, L, m);
        }
        std::printf("  moein cos: min %.6f (L%d), mean %.6f, router ids %d/%d\n", worst, worstL,
                    sum / std::max(1, nlayers), idhit, idtot);
        if (!g_no_oracle) {
            gate(worst >= g_moein, "Gate 4a all 48 moein taps",
                 "min cos " + std::to_string(worst) + (xo ? " (iq3)" : ""));
            // Cross-quantization id agreement is a NEAR-TIE statistic, not an accuracy one: the tap
            // ladder shows router logits at cos 0.99997 yet the 10/11 boundary flips often
            // (800/1920 on iq3). Assert only that routing is not systematically different.
            gate(idhit >= (int)((xo ? 0.35 : 0.875) * idtot), "Gate 4a router ids",
                 std::to_string(idhit) + "/" + std::to_string(idtot) +
                     (xo ? " (iq3 near-tie flips, rlogits cos ~0.99997)" : ""));
        }
        // r_all
        std::vector<float> rref;
        if (!g_no_oracle && load_r_all(oracle, rref)) {
            const Cmp c = compare(out.r_all.data(), rref.data(), (int64_t)4 * kD);
            std::printf("  r_all cos %.6f  l2 %.4f (ref %.4f)\n", c.cos, c.l2a, c.l2b);
            gate(c.cos >= g_rall, "Gate A r_all", "cos " + std::to_string(c.cos));
        }
        // rank parity: both cards must hold bit-identical (fully replicated) residuals
        if constexpr (gx::ActiveSpec::kTP > 1)
        {
            std::vector<float> r0(kD), r1(kD);
            GXH(hipSetDevice(E.c[0].dev));
            GXH(hipMemcpy(r0.data(), E.c[0].P.R, (size_t)kD * 4, hipMemcpyDeviceToHost));
            GXH(hipSetDevice(E.c[1].dev));
            GXH(hipMemcpy(r1.data(), E.c[1].P.R, (size_t)kD * 4, hipMemcpyDeviceToHost));
            int diffs = 0;
            for (int i = 0; i < kD; ++i) if (r0[i] != r1[i]) ++diffs;
            std::printf("  rank parity: %d/%d residual diffs (L47 R)\n", diffs, kD);
            gate(diffs == 0, "Gate A GPU0==GPU1 residual parity",
                 std::to_string(diffs) + "/" + std::to_string(kD));
        }
        // step 0 logits: the 5th prompt token
        static RunOut out2;
        out2.logits.assign(kNVocab, 0.f);
        if (!run_token(E, 369, 4, false, &out2)) return 3;
        std::vector<LogitRec> recs;
        if (!g_no_oracle && load_logits_tap(oracle, recs)) {
            const LogitRec* r0 = nullptr;
            for (const auto& r : recs) if (r.pos == 4) { r0 = &r; break; }
            if (r0) {
                const Cmp c = compare(out2.logits.data(), r0->x.data(), kNVocab);
                const int am = argmax(out2.logits.data(), kNVocab);
                const int ao = argmax(r0->x.data(), kNVocab);
                const auto ta = topk(out2.logits.data(), kNVocab, 10);
                const auto tb = topk(r0->x.data(), kNVocab, 10);
                int ov = 0;
                for (int i = 0; i < 10; ++i) for (int j = 0; j < 10; ++j) if (ta[i] == tb[j]) ++ov;
                std::printf("  logits cos %.6f  argmax %d (ref %d)  top10 %d/10  maxabs %.4f\n",
                            c.cos, am, ao, ov, c.maxabs);
                gate(am == ao && ov >= (xo ? 7 : 9) && c.cos >= g_logits, "Gate A step-0 logits",
                     "argmax " + std::to_string(am) + " cos " + std::to_string(c.cos));
                {
                    std::string p = evdir + "/logits_step0.f32";
                    FILE* f = std::fopen(p.c_str(), "wb");
                    if (f) { std::fwrite(out2.logits.data(), 4, kNVocab, f); std::fclose(f); }
                }
            }
        }
        // greedy chain
        chain.push_back(argmax(out2.logits.data(), kNVocab));
        for (int step = 0; step < 2; ++step) {
            static RunOut outn;
            outn.logits.assign(kNVocab, 0.f);
            if (!run_token(E, chain.back(), 5 + step, false, &outn)) return 3;
            chain.push_back(argmax(outn.logits.data(), kNVocab));
        }
        std::printf("  greedy chain %d -> %d -> %d\n", chain[0], chain[1], chain[2]);
        if (!g_no_oracle)
            gate(chain.size() == 3 &&
                     (xo ? (chain[0] == 11751)      // same argmax, own continuation
                         : (chain[0] == 11751 && chain[1] == 13 && chain[2] == 248046)),
                 xo ? "Gate A greedy chain (iq3: argmax 11751)" : "Gate A greedy chain 11751 -> 13 -> 248046",
                 std::to_string(chain[0]) + " " + std::to_string(chain[1]) + " " +
                     std::to_string(chain[2]));
        else
            gate(chain.size() == 3, "Gate A greedy chain (no oracle: length only)",
                 std::to_string(chain[0]) + " " + std::to_string(chain[1]) + " " +
                     std::to_string(chain[2]));
    }

    // ---------------------------------------------------------------- Gate B/C
    // capture one graph per card
    // A per-card HIP graph cannot contain the cross-device peer copy (the exchange is a
    // host-issued peer DMA plus a stream wait on an event owned by the other device), so
    // graph capture is not available for this transport.  Gate B therefore proves
    // run-to-run determinism of the whole two-card step instead of graph bit-identity.
    std::printf("  graph capture: SKIPPED (cross-device peer copy is not graph-capturable)\n");
    std::printf("\n-- Gate B: captured graph parity --\n");
    std::vector<int> cap_ids, unc_ids;
    {
        reset_state(E);
        static RunOut o;
        const int64_t prompt[5] = {760, 6511, 314, 9338, 369};
        for (int p = 0; p < 5; ++p) if (!run_token(E, prompt[p], p, false, nullptr)) return 3;
        {
            int t = pick_tok(E);
            for (int i = 0; i < 16; ++i) {
                unc_ids.push_back(t);
                if (!run_token(E, t, 5 + i, false, nullptr)) return 3;
                t = pick_tok(E);
            }
        }
        // captured path: one HIP graph per card, the in-stream k_ar does the 96 exchanges
        reset_state(E);
        if (!p2p_capture(E)) return 3;
        for (int p = 0; p < 5; ++p)
            if (!run_token_graph(E, prompt[p], p, nullptr)) return 3;
        std::vector<int> chain;
        int tok = pick_tok(E);
        for (int i = 0; i < 16; ++i) {
            chain.push_back(tok);
            cap_ids.push_back(tok);
            if (!run_token_graph(E, tok, 5 + i, nullptr)) return 3;
            tok = pick_tok(E);
        }
        int diff = 0;
        for (size_t i = 0; i < cap_ids.size(); ++i) if (cap_ids[i] != unc_ids[i]) ++diff;
        gate(diff == 0, "Gate B graph == un-captured (16 tokens)",
             std::to_string(diff) + " token diffs");
        if (g_no_oracle)  // no oracle for this checkpoint: require graph == eager identity
            gate(diff == 0, "Gate B deterministic chain (graph == eager)",
                 std::to_string(chain[0]) + " " + std::to_string(chain[1]) + " " +
                     std::to_string(chain[2]));
        else
            gate(chain.size() >= 3 &&
                     (xo ? (chain[0] == 11751)
                         : (chain[0] == 11751 && chain[1] == 13 && chain[2] == 248046)),
                 "Gate B graph greedy chain", std::to_string(chain[0]) + " " +
                     std::to_string(chain[1]) + " " + std::to_string(chain[2]));
        std::printf("  captured ids:");
        for (int t : cap_ids) std::printf(" %d", t);
        std::printf("\n");
    }

    if (do_c) {
        std::printf("\n-- Gate C: real-weight T=1 decode speed --\n");
        auto bench = [&](int ctx_tokens, int ngen, bool graph,
                         std::vector<int>* seq = nullptr, int nwarm = 20) -> double {
            reset_state(E);
            g_p2p_mode = 31;
            auto step = [&](int64_t t, int p) {
                return graph ? run_token_graph(E, t, p, nullptr) : run_token(E, t, p, false, nullptr);
            };
            if (graph && !p2p_capture(E)) return 0.0;
            const int64_t prompt[5] = {760, 6511, 314, 9338, 369};
            for (int p = 0; p < 5; ++p) if (!step(prompt[p], p)) return 0.0;
            int pos = 5;
            if (ctx_tokens > 0) {
                // synthetic KV depth: only the attention cost is being measured here
                for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
                    GXH(hipSetDevice(E.c[r].dev));
                    std::vector<__half> h((size_t)ctx_tokens * kHeadDim);
                    for (size_t i = 0; i < h.size(); ++i)
                        h[i] = __float2half((float)((i * 2654435761u) % 1024) / 512.0f - 1.0f);
                    // kv cache is per-QSA-layer and per-rank: fill every layer slot
                    if (!E.c[r].P.kv_i8) {
                        for (int kvh = 0; kvh < gx::tp2::kLocKvHeads; ++kvh) {
                            const size_t kvoff = (size_t)((gx::tp2::kLocKvHeads == 1) ? E.c[r].rank : kvh) * kMaxPos * kHeadDim;
                            for (int sl = 0; sl < gx::tp2::kQsaSlots; ++sl) {
                                GXH(hipMemcpy(E.c[r].P.kc + (int64_t)sl * gx::tp2::kKvSlotElems + kvoff,
                                              h.data(), h.size() * 2, hipMemcpyHostToDevice));
                                GXH(hipMemcpy(E.c[r].P.vc + (int64_t)sl * gx::tp2::kKvSlotElems + kvoff,
                                              h.data(), h.size() * 2, hipMemcpyHostToDevice));
                            }
                        }
                    } else if (E.c[r].P.kv_page_slot != nullptr) {
                        // 44.57 Phase 4B-2: paged jump - seed whole pages through the Tier-2 LRU so
                        // the Tier-1 slots hold well-defined data (timing-only, like the 2-tier fill).
                        const int npg = std::min((int)((ctx_tokens + 7) >> 3),
                                                 (int)E.c[r].P.kv_pager.max_pages);
                        g_kv_pager[r]->reset_device_tables();
                        const size_t pgb = g_kv_pager[r]->page_bytes;
                        const size_t hpb = g_kv_pager[r]->half_page_bytes;
                        std::vector<uint8_t> pages((size_t)npg * pgb, 0u);
                        for (int pg = 0; pg < npg; ++pg) {
                            uint8_t* page = pages.data() + (size_t)pg * pgb;
                            for (size_t i = 0; i < hpb; ++i) {
                                const size_t cell = (size_t)pg * 8 + i / (hpb / 8);
                                const size_t j = i % (hpb / 8);
                                const int8_t v = (int8_t)((int)(((unsigned)((cell * 128 + j) * 2654435761u)) % 254) - 127);
                                page[i] = (uint8_t)v;
                                page[hpb + i] = (uint8_t)v;
                            }
                        }
                        for (int sl = 0; sl < gx::tp2::kQsaSlots; ++sl) {
                            g_kv_pager[r]->host_put_pages_batch(
                                (uint32_t)sl, 0, pages.data(), npg,
                                (sl == 0) || g_kv_pager[r]->dram_only);
                        }
                        g_kv_pager[r]->set_committed_pos(npg * 8);
                        {
                            const size_t ksh = gx::tp2::kv_sc_halves(E.c[r].P.kv_i8);
                            const size_t sc_cnt = (size_t)E.c[r].P.kv_max * gx::tp2::kLocKvHeads * ksh;
                            std::vector<__half> scf(sc_cnt, __float2half(1.0f / 64.0f));
                            for (int sl = 0; sl < gx::tp2::kQsaSlots; ++sl) {
                                GXH(hipMemcpy(E.c[r].P.ks + (int64_t)sl * (int64_t)sc_cnt,
                                              scf.data(), scf.size() * 2, hipMemcpyHostToDevice));
                                GXH(hipMemcpy(E.c[r].P.vs + (int64_t)sl * (int64_t)sc_cnt,
                                              scf.data(), scf.size() * 2, hipMemcpyHostToDevice));
                            }
                        }
                        if (E.c[r].P.idx_pool) {
                            const int nbi = E.c[r].P.idx_blocks;
                            std::vector<__half> hp((size_t)nbi * 128);
                            for (size_t i = 0; i < hp.size(); ++i)
                                hp[i] = __float2half((float)((i * 2246822519u) % 2000) / 1000.0f - 1.0f);
                            for (int sl = 0; sl < gx::tp2::kQsaSlots; ++sl) {
                                GXH(hipMemcpy(E.c[r].P.idx_pool + (int64_t)sl * (nbi + 1) * 128,
                                              hp.data(), hp.size() * 2, hipMemcpyHostToDevice));
                                GXH(hipMemset(E.c[r].P.idx_nsel + sl, 0, sizeof(int)));
                            }
                        }
                    } else {
                        // Â§44.22: jump path for int8 â€” fill the resident tier with a deterministic
                        // code pattern (scale 1/64), and the mapped-host tier with zeros. Timing-only
                        // depths (the bench measures, it does not judge the logits).
                        const int nres = std::min(ctx_tokens, E.c[r].P.kv_res);
                        const size_t kcs = gx::tp2::kv_code_stride(E.c[r].P.kv_i8);
                        const size_t ksh = gx::tp2::kv_sc_halves(E.c[r].P.kv_i8);
                        const size_t nvec = (size_t)nres * gx::tp2::kLocKvHeads;
                        std::vector<int8_t> q8(nvec * kcs);
                        for (size_t i = 0; i < q8.size(); ++i) q8[i] = (int8_t)((int)((i * 2654435761u) % 254) - 127);
                        std::vector<__half> sc(nvec * ksh, __float2half(1.0f / 64.0f));
                        if (E.c[r].P.kv_i8 == 2) {
                            const float gsc = 1.0f / 64.0f;
                            for (size_t v = 0; v < nvec; ++v) {
                                uint8_t* dst = reinterpret_cast<uint8_t*>(sc.data() + v * 10u);
                                std::memset(dst, 0x38, 16);   // UE4M3 1.0f
                                std::memcpy(dst + 16, &gsc, 4);
                            }
                        }
                        for (int sl = 0; sl < gx::tp2::kQsaSlots; ++sl) {
                            GXH(hipMemcpy(E.c[r].P.k8 + (int64_t)sl * E.c[r].P.kv_res * gx::tp2::kLocKvHeads * kcs,
                                          q8.data(), q8.size(), hipMemcpyHostToDevice));
                            GXH(hipMemcpy(E.c[r].P.v8 + (int64_t)sl * E.c[r].P.kv_res * gx::tp2::kLocKvHeads * kcs,
                                          q8.data(), q8.size(), hipMemcpyHostToDevice));
                            GXH(hipMemcpy(E.c[r].P.ks + (int64_t)sl * E.c[r].P.kv_res * gx::tp2::kLocKvHeads * ksh,
                                          sc.data(), sc.size() * 2, hipMemcpyHostToDevice));
                            GXH(hipMemcpy(E.c[r].P.vs + (int64_t)sl * E.c[r].P.kv_res * gx::tp2::kLocKvHeads * ksh,
                                          sc.data(), sc.size() * 2, hipMemcpyHostToDevice));
                        }
                        if (E.c[r].P.idx_pool) {
                            // Â§44.22: give the sparse indexer real (deterministic) pooled keys so the
                            // selection is non-degenerate at long ctx; timing-only, like the KV fill.
                            const int nbi = E.c[r].P.idx_blocks;
                            std::vector<__half> hp((size_t)nbi * 128);
                            for (size_t i = 0; i < hp.size(); ++i)
                                hp[i] = __float2half((float)((i * 2246822519u) % 2000) / 1000.0f - 1.0f);
                            for (int sl = 0; sl < gx::tp2::kQsaSlots; ++sl) {
                                GXH(hipMemcpy(E.c[r].P.idx_pool + (int64_t)sl * (nbi + 1) * 128,
                                              hp.data(), hp.size() * 2, hipMemcpyHostToDevice));
                                GXH(hipMemset(E.c[r].P.idx_nsel + sl, 0, sizeof(int)));
                            }
                        }
                        if (E.c[r].P.k8h)
                            kv_host_zero_impl(E.c[r].P.rank, E.c[r].P.kv_max, E.c[r].P.kv_res);
                    }
                    GXH(hipMemcpy(E.c[r].P.cur_pos, &ctx_tokens, 4, hipMemcpyHostToDevice));
                }
                pos = ctx_tokens;
            }
            int tok = 11751;
            std::vector<int> gen;
            for (int i = 0; i < nwarm; ++i) {
                if (!step(tok, pos + i)) return 0.0;
                gen.push_back(tok);
                tok = pick_tok(E);
            }
            const auto t0 = std::chrono::steady_clock::now();
            for (int i = 0; i < ngen; ++i) {
                pool_adapt(E, i + 1);   // Â§44.16: between-token LRU/LFU exchange (no re-capture)
                gen.push_back(tok);
                if (!step(tok, pos + nwarm + i)) return 0.0;
                tok = pick_tok(E);
            }
            const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            std::printf("  [bench] ctx %d %s %d tok: %.3f ms/tok\n", ctx_tokens,
                        graph ? "graph" : "host", ngen, s * 1000.0 / ngen);
            pool_window(E, graph ? "graph window" : "host window", ngen);
            if (seq) *seq = gen;
            return s * 1000.0 / ngen;
        };
        const double ms_short = bench(0, ntokens, false);
        std::printf("  short ctx  host  : %.3f ms/token = %.1f tok/s\n", ms_short,
                    1000.0 / ms_short);
        const double ms_shortg = bench(0, ntokens, true);
        std::printf("  short ctx  graph : %.3f ms/token = %.1f tok/s\n", ms_shortg,
                    1000.0 / ms_shortg);
        const double ms_long = bench(g_ctx_tokens, ntokens, false);
        std::printf("  ctx %d   host  : %.3f ms/token = %.1f tok/s\n", g_ctx_tokens, ms_long, 1000.0 / ms_long);
        const double ms_longg = bench(g_ctx_tokens, ntokens, true);
        std::printf("  ctx %d   graph : %.3f ms/token = %.1f tok/s\n", g_ctx_tokens, ms_longg,
                    1000.0 / ms_longg);
        // Â§44.22 Gate B at long context: the captured graph must emit the same token ids as the
        // eager path at the SAME synthetic depth (skipped at 1M: two extra 1M fills is minutes
        // of fill for no extra information).
        if (g_ctx_tokens > 0 && g_ctx_tokens <= 262144) {
            // Four arms from the identical filled state (nwarm = 0) so greedy feedback cannot
            // amplify a single early deviation: eager twice, graph twice, then cross-compare.
            std::vector<int> lh, lg, lh2, lg2;
            const int ncmp = ntokens < 32 ? ntokens : 32;
            bench(g_ctx_tokens, ncmp, false, &lh, 0);
            bench(g_ctx_tokens, ncmp, true, &lg, 0);
            bench(g_ctx_tokens, ncmp, false, &lh2, 0);
            bench(g_ctx_tokens, ncmp, true, &lg2, 0);
            auto nd = [](const std::vector<int>& a, const std::vector<int>& b) {
                int d = 0;
                const size_t n = a.size() < b.size() ? a.size() : b.size();
                for (size_t i = 0; i < n; ++i) if (a[i] != b[i]) ++d;
                return d + (int)(a.size() > n ? a.size() - n : b.size() - n);
            };
            const int d_ee = nd(lh, lh2), d_gg = nd(lg, lg2), d_eg = nd(lh, lg);
            std::printf("  [long-ctx ids] ctx %d: eager-vs-eager %d | graph-vs-graph %d | "
                        "eager-vs-graph %d (over %d ids)\n", g_ctx_tokens, d_ee, d_gg, d_eg, ncmp);
            gate(d_ee == 0 && d_gg == 0 && d_eg == 0, "Gate B long ctx graph == host (ids)",
                 "ctx " + std::to_string(g_ctx_tokens) + ": ee " + std::to_string(d_ee) +
                     " gg " + std::to_string(d_gg) + " eg " + std::to_string(d_eg));
        }
        // Â§44.16: with the swapper enabled the resident set carries over between windows (only the
        // KV/position state is reset), so the second and third windows are the WARM measurements.
        if (g_adapt_every > 0) {
            for (int w = 0; w < 2; ++w) {
                const double mw = bench(0, ntokens, true);
                std::printf("  short ctx  graph warm%d : %.3f ms/token = %.1f tok/s\n", w + 1, mw,
                            1000.0 / mw);
            }
        }
        // ---- per-phase breakdown: capture reduced graphs and time each one ----
        std::printf("  per-phase breakdown (48 layers, same warm-up):\n");
        auto time_mode = [&](int mode, int ntok) {
            reset_state(E);
            g_p2p_mode = mode;
            if (!p2p_capture(E)) return 0.0;
            const int64_t prompt[5] = {760, 6511, 314, 9338, 369};
            for (int p = 0; p < 5; ++p)
                if (!run_token_graph(E, prompt[p], p, nullptr)) return 0.0;
            const int pos = 5;
            const int64_t tok = 11751;
            for (int i = 0; i < 8; ++i)
                if (!run_token_graph(E, tok, pos + i, nullptr)) return 0.0;
            const auto t0 = std::chrono::steady_clock::now();
            for (int i = 0; i < ntok; ++i)
                if (!run_token_graph(E, tok, pos + 8 + i, nullptr)) return 0.0;
            const double s =
                std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            return s * 1000.0 / ntok;
        };
        const int nbk = 16;
        const double t_p0 = time_mode(1, nbk);
        const double t_ar = time_mode(3, nbk);
        const double t_p1 = time_mode(7, nbk);
        const double t_p2 = time_mode(15, nbk);
        const double t_full = time_mode(31, nbk);
        std::printf("    phase0  hc_read+GDN/QSA   %8.3f ms\n", t_p0);
        std::printf("    +96 AR                    %8.3f ms (AR %.3f)\n", t_ar, t_ar - t_p0);
        std::printf("    +phase1 hc_w+read+MoE     %8.3f ms (MoE+read %.3f)\n", t_p1, t_p1 - t_ar);
        std::printf("    +phase2 hc_write          %8.3f ms (hc_write %.3f)\n", t_p2, t_p2 - t_p1);
        std::printf("    +head (Q5_K vocab)        %8.3f ms (head %.3f)\n", t_full, t_full - t_p2);
        {
            // same full token, but host-launched (copy-engine ar2) instead of captured graphs
            reset_state(E);
            const int64_t prompt[5] = {760, 6511, 314, 9338, 369};
            for (int p = 0; p < 5; ++p)
                if (!run_token(E, prompt[p], p, false, nullptr)) return 3;
            int64_t t = pick_tok(E);
            for (int i = 0; i < 8; ++i) {
                if (!run_token(E, t, 5 + i, false, nullptr)) return 3;
                t = pick_tok(E);
            }
            const auto t0 = std::chrono::steady_clock::now();
            for (int i = 0; i < nbk; ++i) {
                if (!run_token(E, t, 13 + i, false, nullptr)) return 3;
                t = pick_tok(E);
            }
            const double s =
                std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            std::printf("    host-launched full token  %8.3f ms\n", s * 1000.0 / nbk);
        }
        // ---- per-kernel-group attribution (host path, no capture, real weights) ----
        {
            reset_state(E);
            const int64_t prompt[5] = {760, 6511, 314, 9338, 369};
            for (int p = 0; p < 5; ++p)
                if (!run_token(E, prompt[p], p, false, nullptr)) return 3;
            const int reps = 4;
            auto sweep = [&](int which) -> double {
                const auto t0 = std::chrono::steady_clock::now();
                for (int i = 0; i < reps; ++i) {
                    for (int L = 0; L < g_nlayers; ++L) {
                        const bool is_qsa = (L % 4) == 3;
                        for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
                            auto& C = E.c[r];
                            GXH(hipSetDevice(C.dev));
                            C.P.lay = C.lay_dev + L;
                            C.P.conv_st = C.conv_base + (int64_t)L * gx::tp2::kGdnQkvLoc * 4;
                            uint32_t* const sq8_0 = C.P.ssm_q8;
                            uint16_t* const ssc_0 = C.P.ssm_sc;
                            C.P.ssm_st = C.P.gdn_i8 ? C.ssm_base : (C.ssm_base + (int64_t)L * gx::tp2::kLocVHeads * 128 * 128);
                            if (C.P.gdn_i8) {
                                using SqL = gx::tp2::sq_gdn::SqLayout<gx::ActiveSpec>;
                                C.P.ssm_q8 = sq8_0 + (int64_t)L * (int64_t)SqL::kQ8LayerU32;
                                C.P.ssm_sc = ssc_0 + (int64_t)L * (int64_t)SqL::kScLayerU16;
                            }
                            __half* const kc0 = C.P.kc;
                            __half* const vc0 = C.P.vc;
                            C.P.kc = kc0 + (int64_t)(L >> 2) * gx::tp2::kKvSlotElems;
                            C.P.vc = vc0 + (int64_t)(L >> 2) * gx::tp2::kKvSlotElems;
                            switch (which) {
                                case 0: gx::tp2::tp2_hc_read(C.P, C.lay_h[L], 0, E.st[r]); break;
                                case 1:
                                    if (!is_qsa) gx::tp2::tp2_gdn(C.P, C.lay_h[L], E.st[r]);
                                    break;
                                case 2:
                                    if (is_qsa) gx::tp2::tp2_qsa(C.P, C.lay_h[L], E.st[r]);
                                    break;
                                case 3: gx::tp2::tp2_moe(C.P, C.lay_h[L], E.st[r]); break;
                                case 4:
                                    if (L == 1) gx::tp2::tp2_ple(C.P, E.st[r]);
                                    break;
                                default: break;
                            }
                            C.P.kc = kc0;
                            C.P.vc = vc0;
                            C.P.ssm_q8 = sq8_0;
                            C.P.ssm_sc = ssc_0;
                        }
                    }
                }
                for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
                    GXH(hipSetDevice(E.c[r].dev));
                    GXH(hipStreamSynchronize(E.st[r]));
                }
                const double s =
                    std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                return s * 1000.0 / reps;
            };
            std::printf("  per-kernel-group attribution (host path, 48 layers x 2 cards):\n");
            std::printf("    hc_read site0            %8.3f ms\n", sweep(0));
            std::printf("    gdn  (36 layers)         %8.3f ms\n", sweep(1));
            std::printf("    qsa  (12 layers)         %8.3f ms\n", sweep(2));
            // 45.2: the moe sweep calls tp2_moe directly (no cold dispatch), so with a
            // --cpu-moe-cold pool the routed kernels would index the ~host_slot entries in
            // ex_loc and fault.  Benchmark-only diagnostic -> skip it when the pool is on.
            if (g_cpu_moe_cold)
                std::printf("    moe  (48 layers)         %8.3f ms  (skipped: --cpu-moe-cold)\n", 0.0);
            else
                std::printf("    moe  (48 layers)         %8.3f ms\n", sweep(3));
            std::printf("    ple  (1 layer)           %8.3f ms\n", sweep(4));
            {
                const auto t0 = std::chrono::steady_clock::now();
                for (int i = 0; i < reps; ++i)
                    for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
                        GXH(hipSetDevice(E.c[r].dev));
                        gx::tp2::tp2_head(E.c[r].P, E.st[r]);
                    }
                for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
                    GXH(hipSetDevice(E.c[r].dev));
                    GXH(hipStreamSynchronize(E.st[r]));
                }
                const double s = std::chrono::duration<double>(
                                     std::chrono::steady_clock::now() - t0).count();
                std::printf("    head (per site)          %8.3f ms\n", s * 1000.0 / reps);
            }
        }
        // AR microbenchmark: 96 exchanges back to back
        {
            reset_state(E);
            std::vector<float> dummy((size_t)kEmbd, 0.5f);
            float* d = E.c[0].P.block_out;
            GXH(hipSetDevice(E.c[0].dev));
            GXH(hipMemcpy(d, dummy.data(), (size_t)kEmbd * 4, hipMemcpyHostToDevice));
            const int nrounds = 8, per = 96;
            const auto t0 = std::chrono::steady_clock::now();
            for (int r = 0; r < nrounds; ++r) {
                for (int r2 = 0; r2 < 2; ++r2) {
                    GXH(hipSetDevice(E.c[r2].dev));
                    for (int i = 0; i < per; ++i)
                        tp2_ar(E.c[r2].P, E.c[r2].P.block_out, E.c[r2].P.block_out, kEmbd,
                               0, 0, E.st[r2]);
                }
                for (int r2 = 0; r2 < 2; ++r2) {
                    GXH(hipSetDevice(E.c[r2].dev));
                    GXH(hipStreamSynchronize(E.st[r2]));
                }
            }
            const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            std::printf("  96 peer exchanges: %.3f ms/token (%.2f us each)\n",
                        s * 1000.0 / nrounds, s * 1e6 / (nrounds * per));
            std::printf("  effective pair GB/s (weights only, approx): %.1f\n",
                        2.0 * 1.86e9 / (ms_short * 1e-3) / 1e9);
        }
        {
            std::string p = evdir + "/gate_c.txt";
            FILE* f = std::fopen(p.c_str(), "wb");
            if (f) {
                std::fprintf(f, "short_ms_per_token %.4f\nlong_ms_per_token %.4f\nntokens %d\n",
                             ms_short, ms_long, ntokens);
                std::fclose(f);
            }
        }
    }

    // ---------------------------------------------------------------- decode text
    {
        reset_state(E);
        static RunOut o;
        std::vector<int64_t> prompt = {760, 6511, 314, 9338, 369};
        if (const char* pe = std::getenv("GX_PROMPT_IDS")) {
            if (*pe) {
                prompt.clear();
                const char* q = pe;
                while (*q) {
                    char* end = nullptr;
                    const long long v = std::strtoll(q, &end, 10);
                    if (end == q) break;
                    prompt.push_back((int64_t)v);
                    q = end;
                    while (*q == ',' || *q == ' ') ++q;
                }
            }
        }
        const int ngen = std::getenv("GX_GEN") ? std::atoi(std::getenv("GX_GEN")) : 40;
        const bool eos_stop = (std::getenv("GX_IGNORE_EOS") == nullptr);
        for (size_t p2 = 0; p2 < prompt.size(); ++p2)
            if (!run_token(E, prompt[p2], (int)p2, true, nullptr)) return 3;
        std::vector<int> ids;
        if (g_spec > 0 && (df2::df2_ready(g_df2) || mtp::mtp_ready(g_mtp))) {
            std::vector<int32_t> gotv;
            mtp::SpecStats sst;
            const bool sok = df2::df2_ready(g_df2)
                                 ? df2::df2_spec_decode(E, g_df2, prompt, ngen, g_spec, g_spec_min_p, &gotv, &sst)
                                 : mtp::spec_decode(E, g_mtp, prompt, ngen, g_spec, g_spec_min_p, &gotv, &sst);
            if (!sok) return 3;
            for (size_t i = 0; i < gotv.size(); ++i) {
                if (gotv[i] == 248046 && eos_stop) break;
                ids.push_back(gotv[i]);
            }
            const double w = sst.win ? (double)sst.win : 1.0;
            const double tot_ms = sst.draft_ms + sst.verify_ms + sst.snap_ms + sst.rollback_ms + sst.catch_ms + sst.other_ms;
            const double dec_n = (double)(gotv.size() > 1 ? gotv.size() - 1 : 1);
            std::printf("\n  spec --spec %d --spec-min-p %.2f: %ld win, %.2f drafted/win, %.2f "
                        "tok/win (draft_acc %.1f%%), draft %.2f verify %.2f rollback %.2f catch %.2f "
                        "other %.2f ms/win | %.3f ms/tok (%.1f tok/s)\n",
                        g_spec, g_spec_min_p, sst.win,
                        (double)sst.drafted / w,
                        (double)sst.accepted / w,
                        sst.drafted ? 100.0 * ((double)sst.accepted - (double)sst.win) / (double)sst.drafted : 0.0,
                        sst.draft_ms / w, sst.verify_ms / w, sst.rollback_ms / w, sst.catch_ms / w,
                        sst.other_ms / w, tot_ms / dec_n, tot_ms > 0.0 ? dec_n * 1000.0 / tot_ms : 0.0);
        } else {
            int tok = pick_tok(E);
            const int pbase = (int)prompt.size();
            for (int i = 0; i < ngen && (tok != 248046 || !eos_stop); ++i) {
                ids.push_back(tok);
                if (!run_token(E, tok, pbase + i, true, nullptr)) return 3;
                tok = pick_tok(E);
            }
        }
        std::string p = evdir + "/decode_ids.txt";
        FILE* f = std::fopen(p.c_str(), "wb");
        if (f) {
            for (size_t i = 0; i < prompt.size(); ++i)
                std::fprintf(f, "%s%lld", i ? " " : "", (long long)prompt[i]);
            for (int t : ids) std::fprintf(f, " %d", t);
            std::fprintf(f, "\n");
            std::fclose(f);
        }
        std::printf("\n  generated %zu ids -> %s\n", ids.size(), p.c_str());

        // ---- Â§44.21 Phase 4A-4 STEP 1 unit gate: standalone MTP quality --------------
        if (g_mtp_selftest) {
            if (!mtp::mtp_ready(g_mtp)) {
                std::printf("!! --mtp-selftest needs --mtp DIR\n");
                return 2;
            }
            const int probe_tok = std::getenv("GX_PROBE_TOK") ? std::atoi(std::getenv("GX_PROBE_TOK")) : 11751;
            const int probe_exp = std::getenv("GX_PROBE_EXPECT") ? std::atoi(std::getenv("GX_PROBE_EXPECT")) : 13;
            const int sgen = std::getenv("GX_SELFTEST_GEN") ? std::atoi(std::getenv("GX_SELFTEST_GEN")) : 32;
            std::printf("\n-- mtp selftest (probe tok %d, expect %d, %d greedy tokens) --\n", probe_tok,
                        probe_exp, sgen);
            if (!mtp::mtp_selftest(E, g_mtp, prompt, sgen, probe_tok, probe_exp)) {
                std::printf("!! mtp selftest failed\n");
                return 3;
            }
        }

        // ---- Â§44.21 STEP 2 gate: greedy (--spec 0) vs speculative over --eval-file ----------
        if (g_mtp_parity > 0) {
            if (!mtp::mtp_ready(g_mtp)) {
                std::printf("!! --mtp-parity needs --mtp DIR\n");
                return 2;
            }
            if (g_eval_file.empty()) {
                std::printf("!! --mtp-parity needs --eval-file\n");
                return 2;
            }
            const int rc = mtp::spec_parity_file(E, g_mtp, g_eval_file.c_str(), g_mtp_parity, g_spec,
                                                 g_spec_min_p);
            if (rc != 0) return rc;
        }
    }

    ar_prof_dump(E);
    pool_report(E, "whole run");
    // 44.59c: 3-tier KV traffic accounting at teardown (previously only reachable from the
    // 44.23 chunked-prefill parity gate, so bench runs never reported the pager counters).
    kv_pager_shutdown_all();
    // §45.2: cold-expert pool stats + clean thread join before the RESULT line.
#if !defined(__HIP_DEVICE_COMPILE__)
    cpu_moe_teardown_all("whole run");
#endif
    std::printf("\nRESULT: %s (%d failing gates)\n", g_fail == 0 ? "PASS" : "FAIL", g_fail);
    return g_fail == 0 ? 0 : 1;
}
