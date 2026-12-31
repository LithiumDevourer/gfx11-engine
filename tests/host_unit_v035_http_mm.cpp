// tests/host_unit_v035_http_mm.cpp — Offline Pure-CPU Host Unit Oracle for v0.3.5 Vision Serve/HTTP/CLI
//
// Compile & run (strictly offline, pure host C++20, zero warnings):
//   g++ -O3 -std=c++20 -march=x86-64-v3 -Wall -Wextra -Werror -I src tests/host_unit_v035_http_mm.cpp -o /tmp/host_unit_v035_http_mm && /tmp/host_unit_v035_http_mm
//
// Verifies directly against production headers (`src/vision/vis_types.hpp`, `src/serve/tokenizer.hpp`,
// `src/serve/json_mini.hpp`, `src/serve/http_server.hpp`):
//   1. OpenAI multimodal JSON parsing (`content` string vs interleaved `text` + `image_url` arrays,
//      `data:image/<fmt>;base64,...`, `file://`, absolute local paths, remote `http://`/`https://`
//      clean rejection, missing `--mmproj` clean rejection, multi-turn + tools + thinking, CLI `<image>`).
//   2. Direct `Tokenizer::append_image_span()` (`248053`, `n_llm` x `248056`, `248054`) + exact `VisSpanKey`
//      offsets + bit-identical equivalence to literal special-token encoding + GGUF special-token loading.
//   3. Prefix-cache collision immunity (`lcp_len_vis`, `select_uncached_vis_spans`, `vis_pos_is_mid_image`,
//      `vis_spans_equal`, `VisPrefillView::find_emb_row`):
//      - Two distinct same-resolution images produce identical `ids[]` yet `lcp_len_vis` clamps strictly
//        before the differing image (`0` false reuse).
//      - Identical image repeated in Turn 2 gets 100% prefix reuse and completely skips Phase-0 re-encode
//        of Turn 1's image while rebasing Turn 2's new image `emb_row0` to 0.
//      - Mid-image truncation clamps cleanly to `tok_start`.
//   4. Arbitrary mid-conversation rewind `mrope_state_at_prefix()` across multi-image prompts and all
//      `P % 4` phases (`0, 1, 2, 3`), including straddling `QSAIndexer` open groups across all 32 NEOX pairs.
//   5. `ContBatchMropeTracker` per-slot `mrope_delta` / `mrope_open` isolation across mixed text-only
//      and multimodal slots, open-group closure on decode advance, and clean reset on `on_slot_retire()`.

#define GX_HTTP_SERVER_MM_HOST_UNIT 1

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <unistd.h>
#include <vector>

#include "serve/http_server.hpp"

namespace {

static int g_fails = 0;
static int g_checks = 0;

#define CHECK(cond, fmt, ...)                                                                   \
    do {                                                                                        \
        ++g_checks;                                                                             \
        if (!(cond)) {                                                                          \
            std::fprintf(stderr, "FAIL [%s:%d]: " fmt "\n", __FILE__, __LINE__, ##__VA_ARGS__); \
            ++g_fails;                                                                          \
        }                                                                                       \
    } while (0)

// Build a deterministic in-memory Tokenizer covering ASCII bytes, ChatML specials, and vision specials.
static gxsrv::Tokenizer make_synthetic_tokenizer() {
    gxsrv::Tokenizer tok;
    const gxsrv::ByteMap& bm = gxsrv::byte_map();
    // Reserve 248100 slots so verified Qwen4/QFN IDs (248044..248057) live at their real indices!
    tok.n_vocab = 248100;
    tok.id2raw.resize((size_t)tok.n_vocab);
    tok.id_is_special.assign((size_t)tok.n_vocab, 0);
    for (int b = 0; b < 256; ++b) {
        std::string raw(1, (char)b);
        tok.id2raw[(size_t)b] = raw;
        tok.raw2id[raw] = b;
        (void)bm;
    }
    auto add_word = [&](int id, const char* w) {
        tok.id2raw[(size_t)id] = w;
        tok.raw2id[w] = id;
    };
    add_word(300, "user");
    add_word(301, "assistant");
    add_word(302, "system");
    add_word(303, "Hello");
    add_word(304, " world");

    auto add_spec = [&](int id, const char* s) {
        tok.id2raw[(size_t)id] = s;
        tok.raw2id[s] = id;
        tok.id_is_special[(size_t)id] = 1;
        tok.specials.emplace_back(s, id);
    };
    add_spec(248043, "<|endoftext|>");
    add_spec(248044, "<|im_start|>");
    add_spec(248046, "<|im_end|>");
    add_spec(248050, "<think>");
    add_spec(248051, "</think>");
    add_spec(gx::vis::kTokVisionStart, "<|vision_start|>");
    add_spec(gx::vis::kTokVisionEnd,   "<|vision_end|>");
    add_spec(gx::vis::kTokImagePad,    "<|image_pad|>");
    add_spec(gx::vis::kTokVideoPad,    "<|video_pad|>");
    std::sort(tok.specials.begin(), tok.specials.end(),
              [](const std::pair<std::string, int>& a, const std::pair<std::string, int>& b) {
                  return a.first.size() > b.first.size();
              });
    tok.endoftext_id    = 248043;
    tok.eos_id          = 248043;
    tok.im_start_id     = 248044;
    tok.im_end_id       = 248046;
    tok.vision_start_id = gx::vis::kTokVisionStart;
    tok.vision_end_id   = gx::vis::kTokVisionEnd;
    tok.image_pad_id    = gx::vis::kTokImagePad;
    tok.video_pad_id    = gx::vis::kTokVideoPad;
    return tok;
}

static gx::vis::PreprocImage make_fake_img(int32_t h_m, int32_t w_m,
                                           uint64_t hash_lo, uint64_t hash_hi) {
    gx::vis::PreprocImage im{};
    im.orig_h  = h_m * 32;
    im.orig_w  = w_m * 32;
    im.h_px    = h_m * 32;
    im.w_px    = w_m * 32;
    im.h_grid  = h_m * 2;
    im.w_grid  = w_m * 2;
    im.h_m     = h_m;
    im.w_m     = w_m;
    im.n_raw   = im.h_grid * im.w_grid;
    im.n_llm   = h_m * w_m;
    im.hash_lo = hash_lo;
    im.hash_hi = hash_hi;
    return im;
}

// Write a minimal valid GGUF v3 file whose vision tokens have token_type == 1 (non-special),
// verifying Tokenizer::load_from_meta() still registers all 4 vision tokens as explicit specials!
static bool write_tiny_gguf_vocab(const std::string& path) {
    std::ofstream f(path, std::ios::binary);
    if (!f) return false;
    auto w_u32 = [&](uint32_t v) { f.write(reinterpret_cast<const char*>(&v), 4); };
    auto w_u64 = [&](uint64_t v) { f.write(reinterpret_cast<const char*>(&v), 8); };
    auto w_str = [&](const std::string& s) {
        w_u64((uint64_t)s.size());
        f.write(s.data(), (std::streamsize)s.size());
    };

    const std::vector<std::string> toks = {
        "a", "b", "<|im_start|>", "<|im_end|>", "<|endoftext|>",
        "<|vision_start|>", "<|vision_end|>", "<|image_pad|>", "<|video_pad|>"
    };
    const std::vector<uint32_t> tys = {
        1, 1, 3, 3, 3,
        1, 1, 1, 1   // deliberately mark vision tokens as normal type=1!
    };

    f.write("GGUF", 4);
    w_u32(3);          // version
    w_u64(0);          // n_tensors
    w_u64(2);          // n_kv: tokens + token_type

    // KV 0: tokenizer.ggml.tokens (kArray = 9, elem = kString = 8)
    w_str("tokenizer.ggml.tokens");
    w_u32(9);
    w_u32(8);
    w_u64((uint64_t)toks.size());
    for (const auto& t : toks) w_str(t);

    // KV 1: tokenizer.ggml.token_type (kArray = 9, elem = kI32 = 5)
    w_str("tokenizer.ggml.token_type");
    w_u32(9);
    w_u32(5);
    w_u64((uint64_t)tys.size());
    for (uint32_t ty : tys) w_u32(ty);

    return f.good();
}

// ============================================================================
// Test 1: OpenAI Multimodal JSON Parsing, URL Validation & Interleaved Expansion
// ============================================================================
static void test_openai_mm_parsing_and_expansion() {
    std::printf("[1/5] OpenAI multimodal JSON parsing & URL validation...\n");
    const gxsrv::Tokenizer tok = make_synthetic_tokenizer();

    // 1a. URL classification matrix
    {
        gxsrv::ImageUrlKind k = gxsrv::ImageUrlKind::kInvalid;
        std::string out, err;

        CHECK(gxsrv::classify_image_url("data:image/png;base64,iVBORw0KGgo=", k, out, err),
              "data:image/png;base64 should pass (%s)", err.c_str());
        CHECK(k == gxsrv::ImageUrlKind::kDataBase64 && out == "iVBORw0KGgo=",
              "data URI payload mismatch");

        CHECK(gxsrv::classify_image_url("DATA:IMAGE/JPEG;BASE64,/9j/4AAQ", k, out, err),
              "uppercase data URI should pass");
        CHECK(k == gxsrv::ImageUrlKind::kDataBase64 && out == "/9j/4AAQ",
              "uppercase data URI payload mismatch");

        CHECK(gxsrv::classify_image_url("file:///tmp/screenshot_01.png", k, out, err),
              "file:/// should pass");
        CHECK(k == gxsrv::ImageUrlKind::kLocalFile && out == "/tmp/screenshot_01.png",
              "file:/// path mismatch (%s)", out.c_str());

        CHECK(gxsrv::classify_image_url("file://localhost/var/tmp/a.jpg", k, out, err),
              "file://localhost/ should pass");
        CHECK(k == gxsrv::ImageUrlKind::kLocalFile && out == "/var/tmp/a.jpg",
              "file://localhost/ path mismatch (%s)", out.c_str());

        CHECK(gxsrv::classify_image_url("/mnt/nvme_scratch/eval_vision/card.png", k, out, err),
              "absolute local path should pass");
        CHECK(k == gxsrv::ImageUrlKind::kLocalFile && out == "/mnt/nvme_scratch/eval_vision/card.png",
              "absolute path mismatch");

        // Reject remote http / https cleanly
        CHECK(!gxsrv::classify_image_url("http://example.com/a.png", k, out, err),
              "http:// must be rejected");
        CHECK(k == gxsrv::ImageUrlKind::kRemoteHttp && !err.empty(),
              "http:// must classify as kRemoteHttp with error");

        CHECK(!gxsrv::classify_image_url("HTTPS://cdn.example.org/img.webp", k, out, err),
              "https:// must be rejected");
        CHECK(k == gxsrv::ImageUrlKind::kRemoteHttp && !err.empty(),
              "https:// must classify as kRemoteHttp");

        // Reject malformed data: / relative / empty
        CHECK(!gxsrv::classify_image_url("", k, out, err), "empty url must fail");
        CHECK(!gxsrv::classify_image_url("data:text/plain;base64,SGVsbG8=", k, out, err),
              "non-image data URI must fail");
        CHECK(!gxsrv::classify_image_url("data:image/png,rawdata", k, out, err),
              "non-base64 data URI must fail");
        CHECK(!gxsrv::classify_image_url("data:image/png;base64,", k, out, err),
              "empty base64 payload must fail");
        CHECK(!gxsrv::classify_image_url("relative/path.png", k, out, err),
              "relative path must fail");
        CHECK(!gxsrv::classify_image_url("file://remote-host/share/a.png", k, out, err),
              "non-local file:// host must fail");
    }

    // 1b. Interleaved OpenAI chat JSON with 2 images + text around them
    const std::string body = R"({
        "model": "qwen4-35b",
        "messages": [
            {"role": "system", "content": "You are a visual assistant."},
            {"role": "user", "content": [
                {"type": "text", "text": "Compare "},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,QUFB"}},
                {"type": "text", "text": " with "},
                {"type": "image_url", "image_url": {"url": "file:///tmp/img_b.png"}},
                {"type": "text", "text": " carefully."}
            ]}
        ]
    })";
    gxsrv::JValue root;
    std::string err;
    CHECK(gxsrv::json_parse(body, root, err), "JSON parse failed: %s", err.c_str());

    auto mock_resolver = [](const std::string& url, gx::vis::PreprocImage& out, std::string& e) -> bool {
        if (url.find("QUFB") != std::string::npos) {
            out = make_fake_img(2, 3, 0x1111ull, 0x2222ull);   // 6 llm tokens
            return true;
        }
        if (url.find("img_b.png") != std::string::npos) {
            out = make_fake_img(3, 4, 0x3333ull, 0x4444ull);   // 12 llm tokens
            return true;
        }
        e = "unexpected url: " + url;
        return false;
    };

    // Must fail cleanly when --mmproj is NOT loaded
    {
        std::vector<int64_t> ids;
        std::vector<gx::vis::PreprocImage> imgs;
        std::vector<gx::vis::VisSpanKey> spans;
        int skip_tail = 0;
        bool thinking = false;
        std::string e;
        CHECK(!gxsrv::expand_multimodal_prompt(tok, root, /*mmproj_loaded=*/false, mock_resolver,
                                               ids, imgs, spans, skip_tail, thinking, e),
              "image_url without --mmproj must be rejected");
        CHECK(e.find("--mmproj") != std::string::npos,
              "error should mention --mmproj (got: %s)", e.c_str());
    }

    // Must succeed when --mmproj IS loaded and match literal special-token encoding bit-for-bit!
    {
        std::vector<int64_t> ids;
        std::vector<gx::vis::PreprocImage> imgs;
        std::vector<gx::vis::VisSpanKey> spans;
        int skip_tail = 0;
        bool thinking = false;
        std::string e;
        CHECK(gxsrv::expand_multimodal_prompt(tok, root, /*mmproj_loaded=*/true, mock_resolver,
                                              ids, imgs, spans, skip_tail, thinking, e),
              "multimodal expand failed: %s", e.c_str());
        CHECK(imgs.size() == 2 && spans.size() == 2,
              "expected 2 images & 2 spans (got %zu, %zu)", imgs.size(), spans.size());
        CHECK(spans[0].h_m == 2 && spans[0].w_m == 3 && spans[0].tok_len == 6 && spans[0].emb_row0 == 0,
              "span[0] metadata mismatch");
        CHECK(spans[1].h_m == 3 && spans[1].w_m == 4 && spans[1].tok_len == 12 && spans[1].emb_row0 == 6,
              "span[1] metadata mismatch");
        CHECK(spans[0].tok_start + spans[0].tok_len < spans[1].tok_start,
              "spans must be strictly ordered and separated by interleaved text");
        CHECK(ids[(size_t)(spans[0].tok_start - 1)] == gx::vis::kTokVisionStart,
              "span[0] missing vision_start");
        CHECK(ids[(size_t)(spans[0].tok_start + spans[0].tok_len)] == gx::vis::kTokVisionEnd,
              "span[0] missing vision_end");
        CHECK(ids[(size_t)(spans[1].tok_start - 1)] == gx::vis::kTokVisionStart,
              "span[1] missing vision_start");
        CHECK(ids[(size_t)(spans[1].tok_start + spans[1].tok_len)] == gx::vis::kTokVisionEnd,
              "span[1] missing vision_end");
        CHECK(skip_tail > 0 && spans[1].tok_start + spans[1].tok_len < (int)ids.size() - skip_tail,
              "snap_skip_tail must lie strictly after all image spans");

        // Compare against slow string-literal encoding to prove 100% bit-exact token equivalence!
        std::string lit_img0 = "<|vision_start|>";
        for (int i = 0; i < 6; ++i) lit_img0 += "<|image_pad|>";
        lit_img0 += "<|vision_end|>";
        std::string lit_img1 = "<|vision_start|>";
        for (int i = 0; i < 12; ++i) lit_img1 += "<|image_pad|>";
        lit_img1 += "<|vision_end|>";
        const std::string ref_txt = tok.format_chat(
            {{"system", "You are a visual assistant.", ""},
             {"user", "Compare " + lit_img0 + " with " + lit_img1 + " carefully.", ""}},
            true, false);
        const std::vector<int64_t> ref_ids = tok.encode(ref_txt, true);
        CHECK(ids == ref_ids, "direct append_image_span ids must be 100%% identical to literal encode (got %zu vs %zu)",
              ids.size(), ref_ids.size());
    }

    // 1c. Remote http:// inside OpenAI request must be rejected cleanly
    {
        const std::string remote_body = R"({
            "messages": [{"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": "https://evil.invalid/hang.png"}}
            ]}]
        })";
        gxsrv::JValue r2;
        CHECK(gxsrv::json_parse(remote_body, r2, err), "remote JSON parse");
        std::vector<int64_t> ids;
        std::vector<gx::vis::PreprocImage> imgs;
        std::vector<gx::vis::VisSpanKey> spans;
        int skip_tail = 0;
        bool thinking = false;
        std::string e;
        CHECK(!gxsrv::expand_multimodal_prompt(tok, r2, true, mock_resolver,
                                               ids, imgs, spans, skip_tail, thinking, e),
              "remote https image_url must be rejected");
        CHECK(e.find("http") != std::string::npos, "error should mention http (%s)", e.c_str());
    }

    // 1d. Text-only OpenAI request still works when mmproj_loaded == false!
    {
        const std::string text_body = R"({
            "messages": [{"role": "user", "content": "Hello world"}]
        })";
        gxsrv::JValue r3;
        CHECK(gxsrv::json_parse(text_body, r3, err), "text JSON parse");
        std::vector<int64_t> ids;
        std::vector<gx::vis::PreprocImage> imgs;
        std::vector<gx::vis::VisSpanKey> spans;
        int skip_tail = 0;
        bool thinking = false;
        std::string e;
        CHECK(gxsrv::expand_multimodal_prompt(tok, r3, false, nullptr,
                                              ids, imgs, spans, skip_tail, thinking, e),
              "text-only request with mmproj off must succeed (%s)", e.c_str());
        CHECK(imgs.empty() && spans.empty() && !ids.empty(), "text-only output sanity");
    }

    // 1e. CLI `--prompt` + `--image` expansion (<image> placement + auto-prepend)
    {
        std::vector<gx::vis::PreprocImage> imgs = {
            make_fake_img(2, 2, 0xA1ull, 0xB1ull),
            make_fake_img(2, 3, 0xA2ull, 0xB2ull),
        };
        std::vector<int64_t> ids1, ids2;
        std::vector<gx::vis::VisSpanKey> sp1, sp2;
        // Case A: explicit <image> tags
        gxsrv::expand_cli_multimodal_prompt(tok, "A:<image> B:<image>?", imgs, false, ids1, sp1);
        CHECK(sp1.size() == 2 && sp1[0].tok_len == 4 && sp1[1].tok_len == 6 &&
              sp1[0].emb_row0 == 0 && sp1[1].emb_row0 == 4,
              "CLI explicit <image> span check");
        // Case B: no <image> tags -> both auto-prepended in order
        gxsrv::expand_cli_multimodal_prompt(tok, "Describe both.", imgs, false, ids2, sp2);
        CHECK(sp2.size() == 2 && sp2[0].tok_len == 4 && sp2[1].tok_len == 6 &&
              sp2[1].tok_start == sp2[0].tok_start + sp2[0].tok_len + 2,
              "CLI auto-prepend adjacent vision spans check");
    }
}

// ============================================================================
// Test 2: Tokenizer::append_image_span() & Explicit Vision Special-Token Loading
// ============================================================================
static void test_tokenizer_vision_spans() {
    std::printf("[2/5] Tokenizer::append_image_span() & GGUF special-token loading...\n");
    const gxsrv::Tokenizer tok = make_synthetic_tokenizer();

    // Test both std::vector<int> AND std::vector<int64_t>
    {
        std::vector<int> ids = {248044, 300, 10};
        std::vector<gx::vis::VisSpanKey> spans;
        tok.append_image_span(ids, 4, 5, 0xDEADBEEFull, 0xCAFEBABEull, 0, spans);
        CHECK(spans.size() == 1, "expected 1 span");
        CHECK(ids.size() == 3u + 1u + 20u + 1u, "expected 25 tokens (got %zu)", ids.size());
        CHECK(ids[3] == 248053, "vision_start_id == 248053");
        CHECK(spans[0].tok_start == 4 && spans[0].tok_len == 20 &&
              spans[0].h_m == 4 && spans[0].w_m == 5 && spans[0].emb_row0 == 0 &&
              spans[0].hash_lo == 0xDEADBEEFull && spans[0].hash_hi == 0xCAFEBABEull,
              "VisSpanKey fields exact");
        for (int k = 0; k < 20; ++k) {
            CHECK(ids[(size_t)(4 + k)] == 248056, "image_pad[%d] == 248056", k);
        }
        CHECK(ids[24] == 248054, "vision_end_id == 248054");
    }

    // Test GGUF load_from_meta() promotes type=1 vision tokens into specials & resolves cached IDs
    {
        const std::string gguf_path = "/tmp/gx_test_vis_tok_" + std::to_string(::getpid()) + ".gguf";
        CHECK(write_tiny_gguf_vocab(gguf_path), "write synthetic GGUF vocab");
        gxsrv::Tokenizer loaded;
        std::string err;
        CHECK(loaded.load_from_meta(gguf_path, err), "load_from_meta failed: %s", err.c_str());
        ::unlink(gguf_path.c_str());

        CHECK(loaded.vision_start_id == 5 && loaded.vision_end_id == 6 &&
              loaded.image_pad_id == 7 && loaded.video_pad_id == 8,
              "loaded vision IDs mismatch (%d,%d,%d,%d)",
              loaded.vision_start_id, loaded.vision_end_id, loaded.image_pad_id, loaded.video_pad_id);
        const std::vector<int64_t> enc = loaded.encode("a<|vision_start|><|image_pad|><|vision_end|>b", true);
        const std::vector<int64_t> want = {0, 5, 7, 6, 1};
        CHECK(enc == want, "type=1 vision tokens must still tokenize as single special IDs");
    }
}

// ============================================================================
// Test 3: Prefix-Cache Collision Immunity (`lcp_len_vis`) & Uncached Skip
// ============================================================================
static void test_prefix_cache_collision_immunity() {
    std::printf("[3/5] Prefix-cache collision immunity & Turn-2 image skip...\n");
    const gxsrv::Tokenizer tok = make_synthetic_tokenizer();

    auto build_single_img_turn = [&](uint64_t hlo, uint64_t hhi, const std::string& q,
                                     std::vector<int64_t>& ids,
                                     std::vector<gx::vis::PreprocImage>& imgs,
                                     std::vector<gx::vis::VisSpanKey>& spans) {
        imgs = {make_fake_img(8, 8, hlo, hhi)};   // 64 pads
        gxsrv::expand_cli_multimodal_prompt(tok, q, imgs, false, ids, spans);
    };

    std::vector<int64_t> idsA, idsB;
    std::vector<gx::vis::PreprocImage> imgsA, imgsB;
    std::vector<gx::vis::VisSpanKey> visA, visB;
    build_single_img_turn(0xAAAA1111ull, 0xBBBB2222ull, "What is on screen?", idsA, imgsA, visA);
    build_single_img_turn(0xCCCC3333ull, 0xDDDD4444ull, "What is on screen?", idsB, imgsB, visB);

    // 3a. Same-resolution distinct images MUST have byte-identical ids[] yet ZERO false reuse!
    CHECK(idsA == idsB, "same-resolution distinct images produce identical token IDs");
    const size_t lcp_diff = gx::vis::lcp_len_vis(idsA, visA, idsB, visB);
    CHECK(lcp_diff == (size_t)visA[0].tok_start,
          "lcp_len_vis must clamp strictly to tok_start=%d on differing image hash (got %zu)",
          visA[0].tok_start, lcp_diff);
    CHECK(lcp_diff < idsA.size(), "must never reuse across differing image");

    // 3b. Turn 2 repeats identical Image A + adds new Image C -> 100% Turn-1 reuse & skip re-encode of Image A!
    std::vector<int64_t> turn2_ids = idsA;
    // Append simulated Turn-1 assistant answer + Turn-2 user message with Image C
    const std::vector<int64_t> mid_txt = tok.encode("Button at (10,20).<|im_end|>\n<|im_start|>user\n", true);
    turn2_ids.insert(turn2_ids.end(), mid_txt.begin(), mid_txt.end());
    std::vector<gx::vis::PreprocImage> turn2_imgs = imgsA;
    std::vector<gx::vis::VisSpanKey> turn2_vis = visA;
    const auto imgC = make_fake_img(6, 8, 0xEEEE5555ull, 0xFFFF6666ull);   // 48 pads
    tok.append_image_span(turn2_ids, imgC.h_m, imgC.w_m, imgC.hash_lo, imgC.hash_hi,
                          /*emb_row0=*/64, turn2_vis);
    turn2_imgs.push_back(imgC);
    const std::vector<int64_t> end_txt = tok.encode("Next step?<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n", true);
    turn2_ids.insert(turn2_ids.end(), end_txt.begin(), end_txt.end());

    const size_t reused = gx::vis::lcp_len_vis(idsA, visA, turn2_ids, turn2_vis);
    CHECK(reused == idsA.size(),
          "identical Image A in Turn 2 must achieve 100%% prefix reuse (got %zu vs %zu)",
          reused, idsA.size());

    std::vector<gx::vis::PreprocImage> uncached_imgs;
    std::vector<gx::vis::VisSpanKey> uncached_spans;
    int32_t uncached_llm = 0;
    gxsrv::select_uncached_vis_spans(turn2_imgs, turn2_vis, (int)reused, (int)turn2_ids.size(),
                                     uncached_imgs, uncached_spans, uncached_llm);
    CHECK(uncached_imgs.size() == 1 && uncached_spans.size() == 1,
          "must skip already-cached Image A and encode ONLY Image C (got %zu)", uncached_imgs.size());
    CHECK(uncached_imgs[0].hash_lo == imgC.hash_lo && uncached_spans[0].emb_row0 == 0 &&
          uncached_llm == 48,
          "Image C must be rebased to emb_row0=0, total_llm=48 (got row0=%d, llm=%d)",
          uncached_spans[0].emb_row0, uncached_llm);

    // Verify VisPrefillView::find_emb_row on rebased view
    std::vector<float> dummy_emb((size_t)uncached_llm * 8u, 1.0f);
    gx::vis::VisPrefillView view{};
    view.emb_f32   = dummy_emb.data();
    view.total_llm = uncached_llm;
    view.emb_dim   = 8;
    view.spans     = uncached_spans.data();
    view.n_spans   = (int32_t)uncached_spans.size();
    CHECK(view.find_emb_row(visA[0].tok_start) == -1, "cached Image A must not map in Turn-2 view");
    CHECK(view.find_emb_row(uncached_spans[0].tok_start) == 0, "Image C first pad -> row 0");
    CHECK(view.find_emb_row(uncached_spans[0].tok_start + 47) == 47, "Image C last pad -> row 47");
    CHECK(view.find_emb_row(uncached_spans[0].tok_start + 48) == -1, "after Image C -> -1");

    // 3c. Mid-image truncation clamps cleanly to tok_start
    {
        std::vector<int64_t> trunc_ids(idsA.begin(), idsA.begin() + visA[0].tok_start + 17);
        const size_t lcp_mid = gx::vis::lcp_len_vis(idsA, visA, trunc_ids, {});
        CHECK(lcp_mid == (size_t)visA[0].tok_start,
              "mid-image truncation must clamp to tok_start (got %zu vs %d)",
              lcp_mid, visA[0].tok_start);
        CHECK(!gxsrv::vis_pos_is_mid_image(visA, visA[0].tok_start),
              "tok_start is not mid-image");
        CHECK(gxsrv::vis_pos_is_mid_image(visA, visA[0].tok_start + 1),
              "tok_start+1 IS mid-image");
        CHECK(gxsrv::vis_pos_is_mid_image(visA, visA[0].tok_start + visA[0].tok_len - 1),
              "tok_end-1 IS mid-image");
        CHECK(!gxsrv::vis_pos_is_mid_image(visA, visA[0].tok_start + visA[0].tok_len),
              "tok_end is not mid-image");
    }

    // 3d. Asymmetric text-only literal 248056 tokens vs real image must never collide
    {
        const std::vector<gx::vis::VisSpanKey> empty_vis;
        const size_t lcp_asym = gx::vis::lcp_len_vis(idsA, visA, idsA, empty_vis);
        CHECK(lcp_asym == (size_t)visA[0].tok_start,
              "asymmetric image vs raw-text pads must clamp to tok_start (got %zu)", lcp_asym);
        CHECK(!gxsrv::vis_spans_equal(visA, visB), "different hashes must not be equal");
        CHECK(gxsrv::vis_spans_equal(visA, visA), "identical spans must be equal");
    }
}

// ============================================================================
// Test 4: Arbitrary Mid-Conversation Rewind `mrope_state_at_prefix()`
// ============================================================================
static void test_mrope_arbitrary_rewind() {
    std::printf("[4/5] Arbitrary mid-conversation M-RoPE rewind across multi-image prompts...\n");
    // Prompt layout:
    //   [0..3]   : 4 text tokens (incl. vision_start at 3)
    //   [4..27]  : Image 0 (h_m=4, w_m=6 -> 24 tokens; delta contribution = 6 - 24 = -18)
    //   [28..36] : 9 text tokens (vision_end + text + vision_start at 36)
    //   [37..51] : Image 1 (h_m=5, w_m=3 -> 15 tokens; delta contribution = 5 - 15 = -10)
    //   [52..62] : 11 text tokens (covers all P % 4 phases after Image 1)
    const int total_len = 63;
    std::vector<gx::vis::VisSpanKey> spans;
    {
        gx::vis::VisSpanKey s0{};
        s0.tok_start = 4; s0.tok_len = 24; s0.h_m = 4; s0.w_m = 6; s0.emb_row0 = 0;
        s0.hash_lo = 1; s0.hash_hi = 2;
        spans.push_back(s0);

        gx::vis::VisSpanKey s1{};
        s1.tok_start = 37; s1.tok_len = 15; s1.h_m = 5; s1.w_m = 3; s1.emb_row0 = 24;
        s1.hash_lo = 3; s1.hash_hi = 4;
        spans.push_back(s1);
    }

    std::vector<gx::vis::MropePos3D> full_pos;
    int32_t full_delta = 0;
    gx::vis::MropeOpenGrp full_open = gx::vis::kInactiveOpenGrp;
    gx::vis::build_mrope_positions(0, total_len, spans, 0, gx::vis::kInactiveOpenGrp,
                                   full_pos, full_delta, full_open);
    CHECK(full_delta == -28, "expected total delta -28 (got %d)", full_delta);
    CHECK(full_open.blk == -1, "at len 63, block 15 starts at tok 60 (pure text after Image 1) -> inactive open_grp");

    // Exhaustively test EVERY legal non-mid-image rewind point L in [0 .. total_len]!
    int straddling_tested = 0;
    for (int L = 0; L <= total_len; ++L) {
        if (gxsrv::vis_pos_is_mid_image(spans, L)) continue;

        const auto pref_spans = gxsrv::vis_spans_for_prefix(spans, (size_t)L);
        int32_t rew_delta = 0;
        gx::vis::MropeOpenGrp rew_open = gx::vis::kInactiveOpenGrp;
        gx::vis::mrope_state_at_prefix((size_t)L, pref_spans, rew_delta, rew_open);

        // Verify straddling QSAIndexer open group matches ground-truth full_pos[4 * blk] across ALL 32 NEOX pairs!
        if ((L & 3) != 0) {
            const int32_t blk = L >> 2;
            const gx::vis::MropePos3D& grp_start = full_pos[(size_t)(4 * blk)];
            for (int i_pair = 0; i_pair < 32; ++i_pair) {
                const int32_t got = gx::vis::mrope_idx_grp_pos(blk, i_pair, rew_delta, rew_open);
                const int32_t want = gx::vis::mrope_coord(grp_start, i_pair);
                CHECK(got == want,
                      "rewind L=%d blk=%d pair=%d: idx_grp_pos got %d != want %d",
                      L, blk, i_pair, got, want);
            }
            if (rew_open.blk >= 0) ++straddling_tested;
        }

        // Continue incrementally from L .. total_len and verify 100% exact pos3d + final (delta, open)
        if (L < total_len) {
            std::vector<gx::vis::MropePos3D> inc_pos;
            int32_t inc_delta = 0;
            gx::vis::MropeOpenGrp inc_open = gx::vis::kInactiveOpenGrp;
            gx::vis::build_mrope_positions(L, total_len - L, spans, rew_delta, rew_open,
                                           inc_pos, inc_delta, inc_open);
            CHECK(inc_delta == full_delta, "rewind L=%d final delta mismatch (%d vs %d)", L, inc_delta, full_delta);
            CHECK(inc_open.blk == full_open.blk && inc_open.pos_t == full_open.pos_t &&
                  inc_open.pos_h == full_open.pos_h && inc_open.pos_w == full_open.pos_w,
                  "rewind L=%d final open_grp mismatch", L);
            for (int k = 0; k < total_len - L; ++k) {
                const auto& a = inc_pos[(size_t)k];
                const auto& b = full_pos[(size_t)(L + k)];
                CHECK(a.t == b.t && a.h == b.h && a.w == b.w,
                      "rewind L=%d tok=%d pos3d mismatch (%d,%d,%d vs %d,%d,%d)",
                      L, L + k, a.t, a.h, a.w, b.t, b.h, b.w);
            }
        }
    }
    // At L=53, 54, 55: block 13 starts at tok 52 (text), wait — Image 1 ends at 52 (52%4==0)!
    // Let's also explicitly test an image ending at a non-multiple-of-4 boundary (e.g. tok_end = 53 -> L=54,55 straddles!).
    {
        gx::vis::VisSpanKey s_odd{};
        s_odd.tok_start = 4; s_odd.tok_len = 15; s_odd.h_m = 5; s_odd.w_m = 3; // ends at tok 19 (19%4==3!)
        std::vector<gx::vis::VisSpanKey> sp_odd = {s_odd};
        std::vector<gx::vis::MropePos3D> pos_odd;
        int32_t d_odd = 0;
        gx::vis::MropeOpenGrp og_odd = gx::vis::kInactiveOpenGrp;
        gx::vis::build_mrope_positions(0, 19, sp_odd, 0, gx::vis::kInactiveOpenGrp,
                                       pos_odd, d_odd, og_odd);
        // Block 4 starts at tok 16 (inside image: idx = 12 -> mr=4, mc=0 -> {4, 8, 4})!
        CHECK(og_odd.blk == 4 && og_odd.pos_t == 4 && og_odd.pos_h == 8 && og_odd.pos_w == 4,
              "straddling open_grp at L=19 mismatch (blk=%d, %d,%d,%d)",
              og_odd.blk, og_odd.pos_t, og_odd.pos_h, og_odd.pos_w);
        int32_t rd = 0;
        gx::vis::MropeOpenGrp rog = gx::vis::kInactiveOpenGrp;
        gx::vis::mrope_state_at_prefix(19, sp_odd, rd, rog);
        CHECK(rd == d_odd && rog.blk == og_odd.blk && rog.pos_t == og_odd.pos_t &&
              rog.pos_h == og_odd.pos_h && rog.pos_w == og_odd.pos_w,
              "mrope_state_at_prefix(19) must match build_mrope_positions(0,19) exactly");
        for (int i_pair = 0; i_pair < 32; ++i_pair) {
            CHECK(gx::vis::mrope_idx_grp_pos(4, i_pair, rd, rog) ==
                  gx::vis::mrope_coord(pos_odd[16], i_pair),
                  "straddling blk 4 pair %d mismatch", i_pair);
        }
        ++straddling_tested;
    }
    CHECK(straddling_tested >= 1, "must exercise at least one active straddling open_grp");
}

// ============================================================================
// Test 5: ContBatchScheduler Per-Slot M-RoPE Isolation & Retire Reset
// ============================================================================
static void test_contbatch_slot_mrope_isolation() {
    std::printf("[5/5] ContBatchScheduler per-slot M-RoPE isolation & retire reset...\n");
    gxsrv::ContBatchMropeTracker trk;

    // Admit 4 mixed concurrent slots:
    //   Slot 0: multimodal, delta=-40, straddling open_grp at blk=13 (toks 52..55, P=54)
    //   Slot 1: text-only,  delta=0,   inactive open_grp
    //   Slot 2: multimodal, delta=-112, straddling open_grp at blk=40 (toks 160..163, P=161)
    //   Slot 3: multimodal, delta=-20, inactive open_grp (P % 4 == 0)
    for (int s = 0; s < 4; ++s) trk.on_slot_admit(s);
    const gx::vis::MropeOpenGrp og0{13, 10, 15, 16};
    const gx::vis::MropeOpenGrp og2{40, 20, 22, 23};
    trk.on_slot_mrope_update(0, -40, og0);
    trk.on_slot_mrope_update(1, 0, gx::vis::kInactiveOpenGrp);
    trk.on_slot_mrope_update(2, -112, og2);
    trk.on_slot_mrope_update(3, -20, gx::vis::kInactiveOpenGrp);

    // Check strict per-slot isolation
    CHECK(trk.state.slot_delta[0] == -40 && trk.state.slot_open[0].blk == 13, "slot 0 isolated");
    CHECK(trk.state.slot_delta[1] == 0   && trk.state.slot_open[1].blk == -1, "slot 1 text-only untouched");
    CHECK(trk.state.slot_delta[2] == -112 && trk.state.slot_open[2].blk == 40, "slot 2 isolated");
    CHECK(trk.state.slot_delta[3] == -20 && trk.state.slot_open[3].blk == -1, "slot 3 isolated");

    // bind_single_slot switches active T=1 globals cleanly without altering other slots
    trk.bind_single_slot(2);
    CHECK(trk.state.delta == -112 && trk.state.open_grp.blk == 40 &&
          trk.state.open_grp.pos_h == 22, "bind_single_slot(2)");
    trk.bind_single_slot(1);
    CHECK(trk.state.delta == 0 && trk.state.open_grp.blk == -1, "bind_single_slot(1) text-only");
    CHECK(trk.state.slot_delta[0] == -40 && trk.state.slot_delta[2] == -112,
          "bind_single_slot must not clobber slot arrays");

    // Decode advance on Slot 0: P=54 -> 55 (blk=13 still open) -> 56 (blk=14 > 13 -> closed!)
    trk.on_slot_decode_advance(0, 55);
    CHECK(trk.state.slot_open[0].blk == 13, "slot 0 open_grp stays active at pos=55");
    trk.on_slot_decode_advance(0, 56);
    CHECK(trk.state.slot_open[0].blk == -1, "slot 0 open_grp clears once pos crosses 56");
    CHECK(trk.state.slot_delta[0] == -40, "slot 0 delta remains -40 after open_grp closes");
    CHECK(trk.state.slot_open[2].blk == 40, "slot 2 open_grp untouched by slot 0 advance");

    // Retire Slot 0 and Slot 2 -> must zero cleanly while Slots 1 and 3 remain intact!
    trk.on_slot_retire(0);
    trk.on_slot_retire(2);
    CHECK(trk.state.slot_delta[0] == 0 && trk.state.slot_open[0].blk == -1, "slot 0 cleared on retire");
    CHECK(trk.state.delta == 0 && trk.state.open_grp.blk == -1, "active T=1 globals cleared on slot 0 retire");
    CHECK(trk.state.slot_delta[2] == 0 && trk.state.slot_open[2].blk == -1, "slot 2 cleared on retire");
    CHECK(trk.state.slot_delta[1] == 0 && trk.state.slot_delta[3] == -20,
          "slots 1 and 3 intact after retiring 0 and 2");

    // Re-admit fresh text job in Slot 0 -> zero stale leakage
    trk.on_slot_admit(0);
    trk.bind_single_slot(0);
    CHECK(trk.state.delta == 0 && trk.state.open_grp.blk == -1 &&
          trk.state.slot_delta[0] == 0 && trk.state.slot_open[0].blk == -1,
          "fresh text job in retired slot 0 has zero M-RoPE leakage");
}

// ============================================================================
// Test 6: ContBatchVisPrefillPlan Multi-Chunk Image Splitting & QSAIndexer Alignment
// ============================================================================
static void test_contbatch_multichunk_image_split() {
    std::printf("[6/6] ContBatchVisPrefillPlan multi-chunk image splitting (512 / 64 / 13)...\n");

    // Two large images:
    //   Image 0: 32x32 = 1024 tokens starting at tok 10 (spans 512 and 1024 boundaries!)
    //   Image 1: 25x19 = 475 tokens starting at tok 1045 (ends at 1520, non-4-aligned start!)
    //   Trailing text: 1520..1537 -> pf_body = 1537 (1537 % 4 == 1)
    gx::vis::VisSpanKey s0{};
    s0.tok_start = 10; s0.tok_len = 1024; s0.h_m = 32; s0.w_m = 32; s0.emb_row0 = 0;
    s0.hash_lo = 0x1111ull; s0.hash_hi = 0x2222ull;
    gx::vis::VisSpanKey s1{};
    s1.tok_start = 1045; s1.tok_len = 475; s1.h_m = 25; s1.w_m = 19; s1.emb_row0 = 1024;
    s1.hash_lo = 0x3333ull; s1.hash_hi = 0x4444ull;
    const std::vector<gx::vis::VisSpanKey> spans = {s0, s1};
    const int32_t pf_body = 1537;
    const int32_t emb_dim = 16;
    std::vector<float> vis_emb((size_t)(1024 + 475) * (size_t)emb_dim, 1.0f);

    // Monolithic ground truth over [0 .. pf_body)
    std::vector<gx::vis::MropePos3D> ref_pos;
    int32_t ref_delta = 0;
    gx::vis::MropeOpenGrp ref_open = gx::vis::kInactiveOpenGrp;
    gx::vis::build_mrope_positions(0, pf_body, spans, 0, gx::vis::kInactiveOpenGrp,
                                   ref_pos, ref_delta, ref_open);

    gxsrv::ContBatchVisPrefillPlan plan;
    plan.init(pf_body, spans);
    CHECK(plan.built && (int32_t)plan.pos3d_body.size() == pf_body, "plan built size");
    CHECK(plan.body_end_delta == ref_delta, "plan body_end_delta");
    CHECK(plan.body_end_open.blk == ref_open.blk && plan.body_end_open.pos_t == ref_open.pos_t &&
          plan.body_end_open.pos_h == ref_open.pos_h && plan.body_end_open.pos_w == ref_open.pos_w,
          "plan body_end_open");

    // Simulate pf_mrope_pos() lookup identically to tp2_prefill.hip across chunk sizes 512, 64, 13!
    auto sim_pf_mrope = [](const gx::vis::VisPrefillView& v, int32_t lpos, int i_pair) -> int32_t {
        if (v.pos3d && lpos >= v.pos3d_base && lpos < v.pos3d_base + v.n_pos3d) {
            return gx::vis::mrope_coord(v.pos3d[lpos - v.pos3d_base], i_pair);
        }
        if (v.prev_open.blk >= 0 && (lpos >> 2) == v.prev_open.blk && (lpos & 3) == 0) {
            const int ax = gx::vis::mrope_axis_for_pair(i_pair);
            return (ax == 0) ? v.prev_open.pos_t : ((ax == 1) ? v.prev_open.pos_h : v.prev_open.pos_w);
        }
        return lpos + v.prev_delta;
    };

    for (int32_t chunk_sz : {512, 64, 13}) {
        int32_t pf_done = 0;
        int32_t img_rows_seen = 0;
        while (pf_done < pf_body) {
            const int32_t take = std::min(chunk_sz, pf_body - pf_done);
            bool chunk_has_imgs = false;
            const gx::vis::VisPrefillView view =
                plan.make_chunk_view(pf_done, take, vis_emb, emb_dim, spans, chunk_has_imgs);

            for (int32_t t = 0; t < take; ++t) {
                const int32_t gpos = pf_done + t;
                // Check Q/K 3D M-RoPE across all 32 NEOX pairs (spot-check all 3 axes 0,1,2,30,31)
                for (int ip : {0, 1, 2, 15, 30, 31}) {
                    const int32_t got = sim_pf_mrope(view, gpos, ip);
                    const int32_t want = gx::vis::mrope_coord(ref_pos[(size_t)gpos], ip);
                    CHECK(got == want, "chunk=%d gpos=%d pair=%d got %d != %d",
                          chunk_sz, gpos, ip, got, want);
                }
                // Check QSAIndexer 4-token group completion (4 * blk) even when straddling chunk boundary!
                if (gpos > 0 && (gpos & 3) == 3) {
                    const int32_t blk_start = gpos & ~3;
                    for (int ip : {0, 1, 2, 30, 31}) {
                        const int32_t got = sim_pf_mrope(view, blk_start, ip);
                        const int32_t want = gx::vis::mrope_coord(ref_pos[(size_t)blk_start], ip);
                        CHECK(got == want, "chunk=%d idx blk_start=%d pair=%d got %d != %d",
                              chunk_sz, blk_start, ip, got, want);
                    }
                }
                // Check Layer-0 embedding row lookup
                const int32_t row = view.find_emb_row(gpos);
                if (row >= 0) {
                    CHECK(chunk_has_imgs, "chunk=%d gpos=%d had emb row %d but chunk_has_imgs=false",
                          chunk_sz, gpos, row);
                    ++img_rows_seen;
                }
            }
            // If pure text chunk outside images, verify mrope_state_at_prefix matches ref_pos cleanly
            if (!chunk_has_imgs && !gxsrv::vis_pos_is_mid_image(spans, pf_done)) {
                int32_t td = 0;
                gx::vis::MropeOpenGrp tog = gx::vis::kInactiveOpenGrp;
                gx::vis::mrope_state_at_prefix((size_t)pf_done, spans, td, tog);
                CHECK(pf_done + td == ref_pos[(size_t)pf_done].t,
                      "chunk=%d text-only fallback delta mismatch at %d", chunk_sz, pf_done);
            }
            pf_done += take;
        }
        CHECK(img_rows_seen == 1024 + 475, "chunk=%d saw %d img rows != %d",
              chunk_sz, img_rows_seen, 1024 + 475);
    }
    plan.clear();
    CHECK(!plan.built && plan.pos3d_body.empty(), "plan clear releases memory");
}

}  // namespace

int main() {
    test_openai_mm_parsing_and_expansion();
    test_tokenizer_vision_spans();
    test_prefix_cache_collision_immunity();
    test_mrope_arbitrary_rewind();
    test_contbatch_slot_mrope_isolation();
    test_contbatch_multichunk_image_split();

    if (g_fails == 0) {
        std::printf("PASS: host_unit_v035_http_mm (%d checks, 0 failures)\n", g_checks);
        return 0;
    }
    std::fprintf(stderr, "FAIL: host_unit_v035_http_mm (%d failures out of %d checks)\n",
                 g_fails, g_checks);
    return 1;
}
