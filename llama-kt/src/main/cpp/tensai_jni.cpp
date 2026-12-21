/**
 * tensai_jni.cpp — JNI bridge for com.tensai.llamakt.LlamaEngine
 *
 * Entry points:
 *   nativeLoadModel, nativeFree, nativeCompletion, nativePrefill,
 *   nativeFormatChat, nativeChatResult, nativeTokenize, nativeKvCacheUsedCells,
 *   nativeInterrupt, nativeSaveSession, nativeLoadSession,
 *   nativeListBackends, nativeActiveBackend,
 *   nativeReadGgufMetadata, nativeKvShapeVersion, nativeSystemInfo
 *
 * KV used-cells strategy: this version of llama.cpp (b9769) exposes no
 * public llama_kv_self_used_cells() or llama_kv_self_n_tokens(). The
 * closest public measure is llama_memory_seq_pos_max(mem, 0) + 1, which
 * equals n_past for sequence 0. We prefer completion->n_past directly
 * when available (always alive after loadModel succeeds).
 */

#include <jni.h>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <map>
#include <memory>
#include <optional>
#include <random>
#include <mutex>
#include <string>
#include <vector>
#include <android/log.h>

#include "rn-llama.h"
#include "rn-completion.h"
#include "rn-common.hpp"
#include "common/common.h"
#include "common/chat.h"
#include "llama.h"
#include "ggml-backend.h"
#include "gguf.h"
#include "llama-arch.h"
#include "tensai_completion_result.h"
#include "tensai_input_ranges.h"
#include "tensai_tool_grammar.h"
#include "tensai_utf.h"
#include "tensai_chat_templates.hpp"

#include <sys/stat.h>

#define LOG_TAG "TensaiJNI"
#define LOGI(...) __android_log_print(ANDROID_LOG_INFO,  LOG_TAG, __VA_ARGS__)
#define LOGW(...) __android_log_print(ANDROID_LOG_WARN,  LOG_TAG, __VA_ARGS__)
#define LOGE(...) __android_log_print(ANDROID_LOG_ERROR, LOG_TAG, __VA_ARGS__)

// ---------------------------------------------------------------------------
// KV-cache shape derivation version
// ---------------------------------------------------------------------------
// Stamped onto every kv_full_elements_per_token / kv_swa_elements_per_token /
// sliding_window triple this file derives (see the "KV-cache shape" block in
// nativeReadGgufMetadata), and readable on its own through
// nativeKvShapeVersion() without a file to read.
//
// It exists so a caller that *persists* those numbers can tell which
// derivation produced the ones it already has. The formula lives here, so this
// file is the only thing that knows when it changed — a version constant on
// the Kotlin or app side would be a number somebody has to remember to bump
// while editing C++ in a submodule, and forgetting once means the stale
// numbers are never noticed.
//
// **Bump this whenever the derivation below changes in a way that can move a
// number**, including a fix that only affects some architectures. Callers are
// expected to compare, not to interpret: any difference means "re-read", so an
// unrecognised (e.g. newer) version must stay a normal case for them.
//
//   1 — first derivation (per-layer n_head_kv * head dim, both halves).
//   2 — the V half charged at n_embd_v_gqa_max() for every layer, on the
//       belief that llama.cpp transposes the V cache whenever flash attention
//       is off. It does, but the cache is built before the AUTO setting is
//       resolved, so the load path this file serves never lands there — see
//       version 3.
//   3 — the V half charged back at the layer's own n_embd_v_gqa(il), and
//       gemma3n's twenty cache-owning layers honoured the way gemma4's
//       already were. Version 2 over-counted the windowed half of every
//       model with a smaller SWA head dimension than its full-attention one
//       (Gemma 4: 9216 elements/token instead of 6144), and versions 1 and 2
//       both charged gemma3n for all of its blocks instead of the first 20.
// Versions 1 and 2 both shipped before this constant existed, so neither was
// ever reported; a caller holding numbers with no version recorded cannot
// tell which of the two it has and must re-read.
#define TENSAI_KV_SHAPE_VERSION 3

// ---------------------------------------------------------------------------
// Log redirection — llama.cpp/ggml log to stderr by default, which is lost on
// Android. Forward everything (including GGML_ABORT/assert messages) to
// logcat so native crashes are diagnosable from `adb logcat`.
// ---------------------------------------------------------------------------

// First ERROR line llama.cpp logged since the current load started (TEN-167), so the app can say
// why a load failed ("unknown model architecture: 'x'", "wrong number of tensors; ...") instead of
// a generic dialog. The first one, not the last: the last is always the unhelpful
// "failed to load model". Cleared at the start of every load; loads are serialised by the caller.
static std::mutex g_load_error_mutex;
static std::string g_load_error;
static bool g_load_error_set = false;

static void load_error_reset() {
    std::lock_guard<std::mutex> lock(g_load_error_mutex);
    g_load_error.clear();
    g_load_error_set = false;
}

static void load_error_note(const char* text) {
    std::lock_guard<std::mutex> lock(g_load_error_mutex);
    if (g_load_error_set) return;
    g_load_error_set = true;
    // No exception may leave a C callback: on bad_alloc the error is simply not kept.
    try {
        g_load_error.assign(text);
        while (!g_load_error.empty() && (g_load_error.back() == '\n' || g_load_error.back() == '\r')) {
            g_load_error.pop_back();
        }
        if (g_load_error.size() > 512) g_load_error.resize(512);
    } catch (...) {
        g_load_error.clear();
    }
}

static void tensai_log_callback(lm_ggml_log_level level, const char* text, void* /* user_data */) {
    // DEBUG lines are dropped, with the CONT lines that carry on one: some
    // quote generated text (the lazy grammar logs every piece and the whole
    // tool call it constrains, LKT-48), and logcat reaches release builds.
    // Same policy as patch 0010. Per thread, like the lines it follows.
    static thread_local bool in_debug = false;
    if (level != LM_GGML_LOG_LEVEL_CONT) in_debug = level == LM_GGML_LOG_LEVEL_DEBUG;
    if (in_debug) return;
    if (level == LM_GGML_LOG_LEVEL_ERROR) load_error_note(text);
    int prio;
    switch (level) {
        case LM_GGML_LOG_LEVEL_ERROR: prio = ANDROID_LOG_ERROR; break;
        case LM_GGML_LOG_LEVEL_WARN:  prio = ANDROID_LOG_WARN;  break;
        default:                      prio = ANDROID_LOG_INFO;  break;
    }
    __android_log_print(prio, "llama.cpp", "%s", text);
}

// GGML_ABORT/GGML_ASSERT bypass the log callback and print to stderr before
// calling abort() — hook the abort callback so the assert message (file:line)
// reaches logcat before the process dies.
static void tensai_abort_callback(const char* message) {
    __android_log_print(ANDROID_LOG_FATAL, "llama.cpp", "GGML ABORT: %s", message);
}

extern "C" JNIEXPORT jint JNICALL
JNI_OnLoad(JavaVM* /* vm */, void* /* reserved */) {
    llama_log_set(tensai_log_callback, nullptr);
    lm_ggml_log_set(tensai_log_callback, nullptr);
    lm_ggml_set_abort_callback(tensai_abort_callback);
    return JNI_VERSION_1_6;
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

// e.what() fit for logcat. nlohmann parse errors end in "; last read: '...'",
// the text being lexed: generated tool-call arguments (chat parse) or a chat
// message (template rendering). Cut there; logcat reaches release builds.
static std::string loggable_what(const std::exception& e) {
    std::string what = e.what();
    const size_t cut = what.find("; last read");
    if (cut != std::string::npos) what.resize(cut);
    return what;
}

// C++ exception barrier for the JNI boundary (TEN-91).
//
// A C++ exception is not a Java exception. Unwinding out of a native frame
// into the JVM's has no handler to land in, so it runs off the top and
// std::terminate() kills the process — no stack trace, no logcat line of our
// own, nothing a Kotlin `try` or `runCatching` can see, because there is no
// Throwable to catch. The app is simply gone.
//
// Nearly everything below can throw. nlohmann::json's default error handler
// raises type_error.316 on any string that isn't valid UTF-8, and the GGUF
// reader does not validate the strings it hands out (gguf.cpp reads a length
// and that many bytes, no more), so a corrupted `general.name` in a header was
// enough to take the process down from nativeReadGgufMetadata — including on
// the start-up path that re-reads every stored model, which turned one damaged
// file into a crash on every launch. llama.cpp's loaders throw
// std::runtime_error, and every std::string/std::vector here can throw
// std::bad_alloc.
//
// So each entry point that can allocate or call into llama.cpp is a thin
// wrapper: the work lives in a `*_impl` and the exported symbol runs it inside
// jni_guard(), which logs the escape and answers with the failure value the
// Kotlin side already handles — nullptr, 0, -1, "". Deliberately no new Java
// exception class: the callers that already treat "the native side said no" as
// recoverable now cover "the native side threw" for free, with no new catch to
// add and no contract to change.
//
// The three that are not wrapped read a field and return it —
// nativeKvShapeVersion (a compile-time constant), nativeKvCacheUsedCells and
// nativeInterrupt. Nothing in them allocates, so there is nothing to catch;
// anything added to one of them wants a wrapper.
//
// `on_throw` is a callable, not a value, so a fallback may itself be a JNI call
// (NewStringUTF, NewIntArray) rather than only a scalar. It must return the
// same type as `body`.
template <typename F, typename G>
static auto jni_guard(const char* fn, F&& body, G&& on_throw) -> decltype(body()) {
    try {
        return body();
    } catch (const std::exception& e) {
        LOGE("%s: C++ exception at the JNI boundary: %s", fn, loggable_what(e).c_str());
    } catch (...) {
        LOGE("%s: unknown C++ exception at the JNI boundary", fn);
    }
    return on_throw();
}

static rnllama::llama_rn_context* to_ctx(jlong h) {
    return reinterpret_cast<rnllama::llama_rn_context*>(static_cast<uintptr_t>(h));
}

// TEN-70: Java strings cross this boundary as UTF-16 and are converted by hand
// (tensai_utf.h), never through GetStringUTFChars/NewStringUTF. The JNI spec
// says those speak *modified* UTF-8, where an emoji is a 6-byte CESU-8
// surrogate pair. ART does not follow the spec there: it emits and accepts
// 4-byte UTF-8 for supplementary characters, which is why the old code
// tokenized emojis correctly on device (measured 2026-10-05: the old
// conversion passes JniUtf8BoundaryTest too). What the hand conversion still
// buys: no reliance on that ART behaviour, invalid UTF-8 from llama.cpp turned
// into U+FFFD instead of a CheckJNI abort, and embedded NULs that survive.
// NewStringUTF stays only for ASCII literals, where every encoding agrees.
static std::string jstring_to_std(JNIEnv* env, jstring js) {
    if (js == nullptr) return "";
    const jsize len = env->GetStringLength(js);
    const jchar* chars = env->GetStringChars(js, nullptr);
    if (chars == nullptr) return "";  // OOM, an exception is pending
    std::string result;
    try {
        result = tensai_utf::utf16_to_utf8(
            reinterpret_cast<const char16_t*>(chars), static_cast<size_t>(len));
    } catch (...) {
        // bad_alloc is the only realistic throw; release before jni_guard
        // sees it, or the pinned chars leak.
        env->ReleaseStringChars(js, chars);
        throw;
    }
    env->ReleaseStringChars(js, chars);
    return result;
}

// Invalid UTF-8 in `s` comes out as U+FFFD (see tensai_utf::utf8_to_utf16),
// so unlike NewStringUTF this never aborts the VM, whatever the bytes.
static jstring std_to_jstring(JNIEnv* env, const std::string& s) {
    const std::u16string u = tensai_utf::utf8_to_utf16(s.data(), s.size());
    return env->NewString(reinterpret_cast<const jchar*>(u.data()),
                          static_cast<jsize>(u.size()));
}

// A llama.cpp token can end mid-way through a multi-byte UTF-8 character
// (one visible char can span several tokens: emoji, accents, CJK).
// Converting those partial bytes on their own would turn the character into
// U+FFFD replacement characters (std_to_jstring) instead of the character
// itself once its next token arrives.
//
// Splits buf into an emittable part (complete, valid sequences only —
// stray invalid bytes are dropped) and leaves the trailing incomplete
// sequence in buf, to be completed by the next token.
static std::string utf8_take_complete(std::string& buf) {
    const size_t n = buf.size();
    std::string out;
    out.reserve(n);
    size_t i = 0;
    size_t tail_start = n;  // start of the trailing incomplete sequence
    while (i < n) {
        const unsigned char c = buf[i];
        size_t len;
        if      (c < 0x80)           len = 1;
        else if ((c & 0xE0) == 0xC0) len = 2;
        else if ((c & 0xF0) == 0xE0) len = 3;
        else if ((c & 0xF8) == 0xF0) len = 4;
        else { i++; continue; }      // invalid lead byte — drop it
        if (i + len > n) { tail_start = i; break; }  // incomplete tail — hold back
        bool ok = true;
        for (size_t k = 1; k < len; k++) {
            if ((static_cast<unsigned char>(buf[i + k]) & 0xC0) != 0x80) { ok = false; break; }
        }
        if (!ok) { i++; continue; }  // invalid continuation — drop lead byte, rescan
        out.append(buf, i, len);
        i += len;
    }
    buf.erase(0, tail_start);
    return out;
}

// Non-destructive variant of utf8_take_complete(), for text that is *not* a
// stream tail we own: returns a copy stripped of any trailing incomplete
// sequence (and of stray invalid bytes). Needed because the chat parser hands
// back slices of the raw generated text, which during a partial parse can end
// mid multi-byte character (which would surface as U+FFFD on the Kotlin side).
static std::string utf8_sanitized_copy(const std::string& s) {
    std::string buf = s;
    return utf8_take_complete(buf);
}

// ---------------------------------------------------------------------------
// Chat parse state (TEN-47)
// ---------------------------------------------------------------------------
// llama.cpp's chat layer already knows every reasoning convention there is
// (<think>…</think>, gpt-oss/harmony <|channel|>…, Gemma…): applying a chat
// template with common_chat_templates_apply() returns, besides the prompt, the
// detected format plus a serialized PEG parser able to split the model's reply
// into content / reasoning_content / tool_calls. rn-completion's
// parseChatOutput() wraps that, but only works if beginCompletion() was handed
// those three values first.
//
// nativeFormatChat() (which is where the template is applied) and
// nativeCompletion() (which is where they're needed) are two separate JNI
// calls, so the values have to survive in between. They can't live on the
// completion object — rewind()/beginCompletion() own those fields — so they're
// parked here, keyed by native context, and dropped in nativeFree().
struct chat_parse_state {
    // false when the prompt came from the legacy (non-jinja) fallback: no
    // common_chat_params, hence no format and no parser. Parsing is then
    // skipped entirely rather than run against a do-nothing parser, so the
    // caller can tell "the engine has nothing to say about this reply" from
    // "the engine says the reply is all content".
    bool                    parsable = false;
    int                     format = COMMON_CHAT_FORMAT_CONTENT_ONLY;
    common_reasoning_format reasoning_format = COMMON_REASONING_FORMAT_NONE;
    // Assistant prefix the template appended. common_chat_peg_parse() expects
    // it prepended to the model output, and the generated parser matches it.
    std::string             generation_prompt;
    // Serialized PEG arena (common_chat_params::parser). Empty for the
    // non-PEG formats, where common_chat_parse() falls back to a pure-content
    // parser on its own.
    std::string             parser;
    // Reasoning delimiters the same template resolution produced (TEN-85):
    // "<think>"/"</think>" for Qwen3, "<|channel>thought"/"<channel|>" for
    // Gemma-4, and so on. Both empty when the template has no notion of
    // reasoning, or when thinking was turned off for this prompt. Kept here
    // for the same reason as everything else in this struct: the template is
    // applied in nativeFormatChat() and they are needed in nativeCompletion().
    // Several end tags since llama.cpp b11960 (a template can close the block more than one
    // way); the first is the one a budget forces.
    std::string              thinking_start_tag;
    std::vector<std::string> thinking_end_tags;
    // The prompt this state describes. nativeCompletion() is free to be called
    // with any string (see the raw `decode()` path in LlamaEngineFlow), so the
    // state is only trusted when the prompt matches the one it came from —
    // parsing an arbitrary completion with a chat template's parser would at
    // best produce nonsense.
    std::string             prompt;

    // Tool calling (TEN-171). tools_ignored: tools were passed to nativeFormatChat() but the
    // template cannot render them, so the prompt was built without. Read back by
    // nativeChatResult() together with the outcome of the last completion on this prompt.
    bool                    tools_ignored = false;
    // Tools made it into the prompt: the streaming parse then also reports the calls being
    // written (ChatParseCallback.toolCalls), and says so even before it has anything to show.
    bool                    has_tools = false;
    // Grammar of the tool-call syntax the same template resolution produced (LKT-48), empty
    // without tools. Installed by nativeCompletion() unless the caller turned it off.
    tensai_tool_grammar::tool_grammar tool_grammar;
    bool                    has_result = false;
    bool                    tool_parse_failed = false;
    bool                    truncated = false;
    std::string             result_content;
    std::string             result_reasoning;
    std::vector<common_chat_tool_call> result_tool_calls;
};

static std::mutex                                   g_chat_state_mu;
static std::map<const void*, chat_parse_state>      g_chat_state;

static void chat_state_put(const void* key, chat_parse_state state) {
    std::lock_guard<std::mutex> lock(g_chat_state_mu);
    g_chat_state[key] = std::move(state);
}

static chat_parse_state chat_state_get(const void* key) {
    std::lock_guard<std::mutex> lock(g_chat_state_mu);
    auto it = g_chat_state.find(key);
    return it == g_chat_state.end() ? chat_parse_state{} : it->second;
}

static void chat_state_erase(const void* key) {
    std::lock_guard<std::mutex> lock(g_chat_state_mu);
    g_chat_state.erase(key);
}

// No-op when no state is recorded for `key` (legacy template path).
static void chat_state_set_prompt(const void* key, std::string prompt) {
    std::lock_guard<std::mutex> lock(g_chat_state_mu);
    auto it = g_chat_state.find(key);
    if (it != g_chat_state.end()) it->second.prompt = std::move(prompt);
}

// Dropped at the start of every completion: a result only describes the completion that
// produced it, never an earlier one on the same prompt.
static void chat_state_clear_result(const void* key) {
    std::lock_guard<std::mutex> lock(g_chat_state_mu);
    auto it = g_chat_state.find(key);
    if (it == g_chat_state.end()) return;
    it->second.has_result = false;
    it->second.tool_parse_failed = false;
    it->second.truncated = false;
    it->second.result_content.clear();
    it->second.result_reasoning.clear();
    it->second.result_tool_calls.clear();
}

static void chat_state_set_result(const void* key, bool parse_failed, bool truncated, std::string content,
                                  std::string reasoning, std::vector<common_chat_tool_call> calls) {
    std::lock_guard<std::mutex> lock(g_chat_state_mu);
    auto it = g_chat_state.find(key);
    if (it == g_chat_state.end()) return;
    auto& s = it->second;
    s.has_result        = true;
    s.tool_parse_failed = parse_failed;
    s.truncated         = truncated;
    s.result_content    = std::move(content);
    s.result_reasoning  = std::move(reasoning);
    s.result_tool_calls = std::move(calls);
}

// TEN-218: the input ranges (tensai_input_ranges.h) of the last few prompts nativeFormatChat()
// produced, per native context. Under g_chat_state_mu.
static std::map<const void*, tensai_input::RecentPrompts> g_input_ranges;

static void input_ranges_put(const void* key, std::string prompt, std::vector<tensai_input::Range> ranges) {
    std::lock_guard<std::mutex> lock(g_chat_state_mu);
    g_input_ranges[key].put(std::move(prompt), std::move(ranges));
}

static std::vector<tensai_input::Range> input_ranges_for(const void* key, const std::string& text) {
    std::lock_guard<std::mutex> lock(g_chat_state_mu);
    auto it = g_input_ranges.find(key);
    if (it == g_input_ranges.end()) return {};
    bool matched = false;
    auto ranges = it->second.for_text(text, &matched);
    if (!matched && it->second.resembles(text)) {
        // A formatted prompt changed between nativeFormatChat() and here: its ranges are lost and
        // it is tokenized with special tokens parsed everywhere. Counts only, never the text.
        LOGW("input ranges: no recorded prompt matches this %zu-byte text that starts like one, parsed as before",
             text.size());
    }
    return ranges;
}

// The texts of the special tokens the tokenizer matches in raw text (CONTROL, USER_DEFINED and
// UNKNOWN, as llama_vocab builds cache_special_tokens), built once on first use and kept on the
// completion object, which lives as long as the model. Engine thread only, like its callers.
static const std::vector<std::string>& special_texts(rnllama::llama_rn_context* rnctx) {
    static const std::vector<std::string> none;
    if (rnctx->completion == nullptr) return none;
    auto& texts = rnctx->completion->special_texts;
    if (!rnctx->completion->special_texts_ready) {
        rnctx->completion->special_texts_ready = true;
        const llama_vocab* vocab = llama_model_get_vocab(rnctx->model);
        const int32_t n = llama_vocab_n_tokens(vocab);
        for (llama_token id = 0; id < n; id++) {
            const auto attr = llama_vocab_get_attr(vocab, id);
            if (attr & (LLAMA_TOKEN_ATTR_CONTROL | LLAMA_TOKEN_ATTR_USER_DEFINED | LLAMA_TOKEN_ATTR_UNKNOWN)) {
                texts.emplace_back(llama_vocab_get_text(vocab, id));
            }
        }
        LOGI("input ranges: %zu special token texts", texts.size());
    }
    return texts;
}

static void input_ranges_erase(const void* key) {
    std::lock_guard<std::mutex> lock(g_chat_state_mu);
    g_input_ranges.erase(key);
}

// Some parsers (Hermes-style JSON, for one) leave the call id empty. The app matches a tool
// result to its call by id, so an empty one is replaced by a fresh "call_xxxxxxxx".
static std::string gen_tool_call_id() {
    static const char alphabet[] = "abcdefghijklmnopqrstuvwxyz0123456789";
    static std::mutex mu;
    static std::mt19937 rng{std::random_device{}()};
    std::lock_guard<std::mutex> lock(mu);
    std::string id = "call_";
    for (int i = 0; i < 8; i++) id += alphabet[rng() % (sizeof(alphabet) - 1)];
    return id;
}

// ---------------------------------------------------------------------------
// nativeListBackends  (static — no model required)
// ---------------------------------------------------------------------------
// Returns a JSON array describing all available ggml backend devices.
// Uses the existing backend_devices_info() from rn-common.hpp which
// enumerates lm_ggml_backend_dev_count() devices and collects:
//   backend  — backend registry name (e.g. "Vulkan", "CPU", "OpenCL")
//   type     — "cpu" | "gpu" | "igpu" | "accel"
//   deviceName - ggml device id (e.g. "Vulkan0"), not a hardware name
//   deviceDescription - driver-reported hardware name (e.g. "Mali-G68 MC4"), may be empty

// backend_devices_info() returns a nlohmann::json array since llama.rn 0.13
// (a dumped string before): assigning it to a std::string compiles but throws
// type_error 302 at runtime, so dump() it explicitly. dump() throws on the
// same UTF-8 rule as everything else for driver-supplied device names: the
// fallback is an empty JSON array, which availableBackends() parses into an
// empty list rather than a null it doesn't expect.
//
// llama.rn 0.13 also dropped deviceDescription, so it is filled here from the
// device whose name matches deviceName.
static jstring listBackends_impl(JNIEnv* env)
{
    auto devices = rnllama::backend_devices_info();
    const size_t dev_count = lm_ggml_backend_dev_count();
    for (auto& device : devices) {
        std::string description;
        const std::string name = device.value("deviceName", "");
        for (size_t i = 0; i < dev_count; i++) {
            lm_ggml_backend_dev_t dev = lm_ggml_backend_dev_get(i);
            if (dev == nullptr) continue;
            const char* dev_name = lm_ggml_backend_dev_name(dev);
            if (dev_name == nullptr || name != dev_name) continue;
            const char* dev_description = lm_ggml_backend_dev_description(dev);
            description = dev_description ? dev_description : "";
            break;
        }
        device["deviceDescription"] = description;
    }
    std::string info = devices.dump();
    LOGI("nativeListBackends: %s", info.c_str());
    return std_to_jstring(env, info);
}

extern "C" JNIEXPORT jstring JNICALL
Java_com_tensai_llamakt_LlamaEngine_nativeListBackends(
        JNIEnv* env,
        jobject /* thiz */)
{
    return jni_guard("nativeListBackends",
                     [&] { return listBackends_impl(env); },
                     [&] { return env->NewStringUTF("[]"); });
}

// ---------------------------------------------------------------------------
// nativeActiveBackend  (requires loaded model handle)
// ---------------------------------------------------------------------------
// Determines which backend is actually being used for inference.
// Approach: if n_gpu_layers > 0, find the first GPU/iGPU device in the
// ggml device registry — that device is what llama.cpp selected for
// offloading. If n_gpu_layers == 0, it's CPU.
// This is a deduction rather than a direct query because llama.cpp does
// not expose a "which backend is my context using" API at the public level.
// Returns a string like "Vulkan: Mali-G68 MC4" or "CPU: ARM CPU".

static jstring activeBackend_impl(JNIEnv* env, jlong h)
{
    if (h == 0L) {
        return env->NewStringUTF("CPU (no model loaded)");
    }
    auto* rnctx = to_ctx(h);

    const bool gpu_offload = (rnctx->params.n_gpu_layers != 0);

    if (!gpu_offload) {
        // Find CPU device name
        const size_t dev_count = lm_ggml_backend_dev_count();
        for (size_t i = 0; i < dev_count; i++) {
            lm_ggml_backend_dev_t dev = lm_ggml_backend_dev_get(i);
            if (dev == nullptr) continue;
            if (lm_ggml_backend_dev_type(dev) == LM_GGML_BACKEND_DEVICE_TYPE_CPU) {
                const char* name = lm_ggml_backend_dev_name(dev);
                std::string result = std::string("CPU: ") + (name ? name : "ARM CPU");
                LOGI("nativeActiveBackend: %s", result.c_str());
                return std_to_jstring(env, result);
            }
        }
        return env->NewStringUTF("CPU");
    }

    // GPU offload — find first GPU or iGPU device
    const size_t dev_count = lm_ggml_backend_dev_count();
    for (size_t i = 0; i < dev_count; i++) {
        lm_ggml_backend_dev_t dev = lm_ggml_backend_dev_get(i);
        if (dev == nullptr) continue;
        enum lm_ggml_backend_dev_type dtype = lm_ggml_backend_dev_type(dev);
        if (dtype == LM_GGML_BACKEND_DEVICE_TYPE_GPU ||
            dtype == LM_GGML_BACKEND_DEVICE_TYPE_IGPU) {
            lm_ggml_backend_reg_t reg = lm_ggml_backend_dev_backend_reg(dev);
            const char* backend_name = reg ? lm_ggml_backend_reg_name(reg) : "GPU";
            const char* dev_name = lm_ggml_backend_dev_name(dev);
            std::string result = std::string(backend_name ? backend_name : "GPU")
                               + ": " + (dev_name ? dev_name : "unknown");
            LOGI("nativeActiveBackend: %s", result.c_str());
            return std_to_jstring(env, result);
        }
    }

    // GPU requested but no GPU device found — fell back to CPU
    LOGI("nativeActiveBackend: GPU requested but no GPU device in registry, likely CPU fallback");
    return env->NewStringUTF("CPU (GPU requested but unavailable)");
}

extern "C" JNIEXPORT jstring JNICALL
Java_com_tensai_llamakt_LlamaEngine_nativeActiveBackend(
        JNIEnv* env,
        jobject /* thiz */,
        jlong h)
{
    return jni_guard("nativeActiveBackend",
                     [&] { return activeBackend_impl(env, h); },
                     [&] { return env->NewStringUTF("unknown"); });
}

// ---------------------------------------------------------------------------
// nativeReadGgufMetadata  (static — reads the GGUF header only, no weights)
// ---------------------------------------------------------------------------
// Returns a JSON string with architecture, name, file_type, context_length,
// embedding_length, block_count, param_count, vocab_size, file_size_bytes,
// plus the attention/KV-cache shape (head_count, head_count_kv,
// kv_full_elements_per_token, kv_swa_elements_per_token, sliding_window) —
// see the "KV-cache shape" block below for how those last three are derived.
// no_alloc=true → only the key-value header and tensor infos are read; a
// multi-GB model is inspected in milliseconds. Returns nullptr on failure.

static jstring readGgufMetadata_impl(JNIEnv* env, jstring path)
{
    const std::string fpath = jstring_to_std(env, path);

    lm_gguf_init_params ip{};
    ip.no_alloc = true;
    ip.ctx = nullptr;

    lm_gguf_context* gctx = lm_gguf_init_from_file(fpath.c_str(), ip);
    if (gctx == nullptr) {
        LOGE("nativeReadGgufMetadata: failed to open %s", fpath.c_str());
        return nullptr;
    }
    // Everything between here and lm_gguf_free() can throw (std::string and
    // nlohmann::json both allocate), and jni_guard() around this function
    // catches but cannot free a raw pointer it never saw. The context is owned
    // for the rest of the body so an escape on any of those paths is a caught
    // failure rather than a leak.
    const std::unique_ptr<lm_gguf_context, decltype(&lm_gguf_free)>
        gctx_owner(gctx, &lm_gguf_free);

    auto get_str = [&](const std::string& key) -> std::string {
        int64_t i = lm_gguf_find_key(gctx, key.c_str());
        return (i >= 0 && lm_gguf_get_kv_type(gctx, i) == LM_GGUF_TYPE_STRING)
             ? lm_gguf_get_val_str(gctx, i) : "";
    };
    // Integer keys vary between u32/u64 across models — handle both.
    auto get_uint = [&](const std::string& key) -> uint64_t {
        int64_t i = lm_gguf_find_key(gctx, key.c_str());
        if (i < 0) return 0;
        switch (lm_gguf_get_kv_type(gctx, i)) {
            case LM_GGUF_TYPE_UINT32: return lm_gguf_get_val_u32(gctx, i);
            case LM_GGUF_TYPE_UINT64: return lm_gguf_get_val_u64(gctx, i);
            default: return 0;
        }
    };

    // Some attention keys are per-layer arrays rather than scalars (Gemma 4's
    // attention.head_count_kv is [8, 8, 8, 8, 8, 2, …] — see llama-model.cpp's
    // get_key_or_arr for head_count/head_count_kv). Fills all `n` entries of
    // `out`: a scalar is broadcast, an array of exactly `n` entries is copied.
    // Returns false when the key is missing, is an array of some other length,
    // or holds anything that isn't a plain unsigned count — callers must then
    // keep their own default rather than act on a value that isn't the one
    // llama.cpp would use, and must not read `out`, which a rejected array may
    // have partially written.
    auto get_uint_per_layer = [&](const std::string& key, std::vector<uint64_t>& out, size_t n) -> bool {
        int64_t i = lm_gguf_find_key(gctx, key.c_str());
        if (i < 0) return false;

        const enum lm_gguf_type kv_type = lm_gguf_get_kv_type(gctx, i);
        if (kv_type != LM_GGUF_TYPE_ARRAY) {
            const uint64_t scalar = get_uint(key);
            if (scalar == 0) return false;
            std::fill(out.begin(), out.begin() + n, scalar);
            return true;
        }

        if (lm_gguf_get_arr_n(gctx, i) != n) return false;

        const void* data = lm_gguf_get_arr_data(gctx, i);
        switch (lm_gguf_get_arr_type(gctx, i)) {
            case LM_GGUF_TYPE_UINT32:
                for (size_t il = 0; il < n; il++) out[il] = static_cast<const uint32_t*>(data)[il];
                return true;
            case LM_GGUF_TYPE_INT32:
                for (size_t il = 0; il < n; il++) {
                    const int32_t v = static_cast<const int32_t*>(data)[il];
                    if (v < 0) return false;
                    out[il] = static_cast<uint64_t>(v);
                }
                return true;
            default:
                return false;
        }
    };

    // Bool arrays are stored as int8 (see gguf.h). Same all-or-nothing contract
    // as get_uint_per_layer: a length mismatch or any other type reads as "not
    // available" rather than as a partial answer.
    auto get_bool_per_layer = [&](const std::string& key, std::vector<uint8_t>& out, size_t n) -> bool {
        int64_t i = lm_gguf_find_key(gctx, key.c_str());
        if (i < 0) return false;
        if (lm_gguf_get_kv_type(gctx, i) != LM_GGUF_TYPE_ARRAY) return false;
        if (lm_gguf_get_arr_type(gctx, i) != LM_GGUF_TYPE_BOOL) return false;
        if (lm_gguf_get_arr_n(gctx, i) != n) return false;

        const auto* data = static_cast<const int8_t*>(lm_gguf_get_arr_data(gctx, i));
        for (size_t il = 0; il < n; il++) out[il] = data[il] != 0 ? 1 : 0;
        return true;
    };

    const std::string arch = get_str("general.architecture");

    // Parameter count: sum of elements over all tensor infos
    uint64_t n_params = 0;
    const int64_t n_tensors = lm_gguf_get_n_tensors(gctx);
    for (int64_t i = 0; i < n_tensors; i++) {
        const enum lm_ggml_type t = lm_gguf_get_tensor_type(gctx, i);
        const size_t sz = lm_gguf_get_tensor_size(gctx, i);
        n_params += sz / lm_ggml_type_size(t) * lm_ggml_blck_size(t);
    }

    // Vocab size = length of the tokenizer tokens array
    uint64_t vocab = 0;
    {
        int64_t i = lm_gguf_find_key(gctx, "tokenizer.ggml.tokens");
        if (i >= 0) vocab = lm_gguf_get_arr_n(gctx, i);
    }

    // Thinking capability: no dedicated GGUF key — detect from the chat
    // template (jinja string in the header). Thinking-capable templates
    // reference enable_thinking (Qwen3) or emit <think> blocks.
    // A separate named template for tool use is how many models ship tool support.
    const bool has_tool_use_template =
        lm_gguf_find_key(gctx, "tokenizer.chat_template.tool_use") >= 0;
    // The raw template is also returned so the caller can apply its own
    // capability rules (tools) with one shared implementation.
    const std::string chat_template = get_str("tokenizer.chat_template");
    bool supports_thinking = false;
    {
        const std::string& tmpl = chat_template;
        supports_thinking = tmpl.find("enable_thinking") != std::string::npos
                         || tmpl.find("<think>") != std::string::npos;
    }

    const uint64_t n_layer = get_uint(arch + ".block_count");
    const uint64_t n_embd  = get_uint(arch + ".embedding_length");

    // -----------------------------------------------------------------
    // KV-cache shape
    //
    // llama_kv_cache allocates, per layer that owns a cache, a K tensor of
    // n_embd_k_gqa(il) * kv_size elements and a V tensor of n_embd_v_gqa(il) *
    // kv_size, where n_embd_k_gqa(il) = n_embd_head_k(il) * n_head_kv(il)
    // (llama-hparams.cpp). Summing that over the layers gives the elements per
    // context token — the number a caller needs to size a load, and one that
    // n_embd * n_layer only matches for plain multi-head attention.
    //
    // The V half looks like an exception and isn't: at [TAG_V_CACHE_VARIABLE]
    // in llama-kv-cache.cpp a layer's V tensor is sized at n_embd_v_gqa_max(),
    // the largest any layer needs, rather than at its own n_embd_v_gqa(il)
    // whenever v_trans, and v_trans = !cparams.flash_attn (llama-model.cpp).
    // But cparams.flash_attn is still just `flash_attn_type != DISABLED` at
    // that point: llama_context's constructor calls create_memory() well
    // before the `if (cparams.auto_fa)` block that turns AUTO into a real
    // answer, and never rebuilds the cache afterwards. So AUTO and ENABLED
    // both build it with v_trans = false, and only an explicit "off" gets the
    // padding. The load path leaves the type on AUTO unless a caller says
    // otherwise, and an "off" caller cannot ask for a quantised V cache at all
    // (llama-context.cpp rejects that pair), so the V half is charged per
    // layer. That under-counts a load that explicitly disables flash
    // attention, by the spread between the largest V row and the smaller ones
    // — nothing at all on a model with uniform head counts, and bounded by the
    // windowed half on a Gemma, whose windowed cache is a few hundred cells.
    //
    // Two buckets, because llama_kv_cache_iswa allocates two caches: the
    // full-attention layers at kv_size = n_ctx, and the sliding-window layers
    // at kv_size = pad256(min(n_ctx, sliding_window + one ubatch)) instead.
    // Both kv_size values are whole multiples of 256 cells — llama_context
    // pads n_ctx itself before any cache is built — so a caller multiplying
    // these counts by a raw n_ctx under-estimates unless it pads first.
    // Callers that don't care about the second bucket can just add the two and
    // treat both as growing with n_ctx — that over-estimates, which is the
    // safe direction.
    //
    // Every read here fails closed: a key that is missing, the wrong type or
    // the wrong length leaves the layer in the full-attention bucket at the
    // larger of its two head dimensions, and a model whose head counts can't
    // be read at all reports 0 so the caller knows to fall back to its own
    // estimate. Over-estimating a KV cache costs context; under-estimating it
    // costs an out-of-memory kill at load time.
    // -----------------------------------------------------------------
    uint64_t kv_full_elements = 0;  // elements per token in layers sized by n_ctx
    uint64_t kv_swa_elements  = 0;  // elements per token in sliding-window layers
    uint64_t sliding_window   = 0;  // 0 unless kv_swa_elements > 0
    uint64_t head_count       = 0;
    uint64_t head_count_kv    = 0;

    if (n_layer > 0 && n_embd > 0) {
        std::vector<uint64_t> n_head   (n_layer, 0);
        std::vector<uint64_t> n_head_kv(n_layer, 0);

        const bool have_head    = get_uint_per_layer(arch + ".attention.head_count",    n_head,    n_layer);
        const bool have_head_kv = get_uint_per_layer(arch + ".attention.head_count_kv", n_head_kv, n_layer);

        if (have_head && have_head_kv) {
            head_count    = *std::max_element(n_head.begin(),    n_head.end());
            head_count_kv = *std::max_element(n_head_kv.begin(), n_head_kv.end());

            // llama.cpp defaults the head dimensions to n_embd / n_head() —
            // n_head() being layer 0's head count — and overrides them with
            // attention.key_length / .value_length when those are present.
            const uint64_t head_dim_default = n_head[0] > 0 ? n_embd / n_head[0] : 0;

            uint64_t k_full = get_uint(arch + ".attention.key_length");
            uint64_t v_full = get_uint(arch + ".attention.value_length");
            if (k_full == 0) k_full = head_dim_default;
            if (v_full == 0) v_full = head_dim_default;

            uint64_t k_swa = get_uint(arch + ".attention.key_length_swa");
            uint64_t v_swa = get_uint(arch + ".attention.value_length_swa");
            if (k_swa == 0) k_swa = k_full;
            if (v_swa == 0) v_swa = v_full;

            // Layers from this index on reuse an earlier layer's cache rather
            // than owning one: llama_kv_cache's constructor skips every layer
            // for which hparams.has_kv(il) is false before it allocates
            // anything, and the layer_reuse_cb in llama-model.cpp then points
            // those layers at a cache that already exists. has_kv(il) is
            // `il < n_layer_kv_from_start` (llama-hparams.cpp), so the
            // cache-owning layers are always a prefix.
            //
            // Only the architectures whose loader in this tree sets
            // n_layer_kv_from_start have one: gemma4 derives it from
            // attention.shared_kv_layers (models/gemma4.cpp) and gemma3n
            // hardcodes twenty regardless of what the file says
            // (models/gemma3n.cpp). Every other architecture leaves it at -1
            // and keeps all n_layer caches, even if it happens to carry the
            // key.
            uint64_t n_layer_kv = n_layer;
            if (arch == "gemma4" || arch == "gemma4-assistant") {
                const uint64_t shared = get_uint(arch + ".attention.shared_kv_layers");
                if (shared < n_layer) n_layer_kv = n_layer - shared;
            } else if (arch == "gemma3n") {
                n_layer_kv = std::min<uint64_t>(20, n_layer);
            }

            // Which layers are windowed, taken only from an explicit per-layer
            // bool array of exactly n_layer entries, and only for the
            // architectures that feed that array straight into
            // hparams.is_swa_impl (models/gemma4.cpp again). The key's scalar
            // form is a *period* whose phase varies per architecture
            // (llama_hparams::set_swa_pattern's dense_first), so it is
            // deliberately not interpreted: reading it wrong would mark a
            // full-attention layer as windowed and under-estimate the cache.
            std::vector<uint8_t> is_swa(n_layer, 0);
            const uint64_t n_swa = get_uint(arch + ".attention.sliding_window");
            const bool have_swa = n_swa > 0
                && (arch == "gemma4" || arch == "gemma4-assistant")
                && get_bool_per_layer(arch + ".attention.sliding_window_pattern", is_swa, n_layer);

            if (!have_swa) {
                // No idea which layers are windowed, so every layer is charged
                // at whichever of the two head dimensions is larger.
                k_full = std::max(k_full, k_swa);
                v_full = std::max(v_full, v_swa);
            }

            // n_embd_k_gqa(il) + n_embd_v_gqa(il), summed over the layers that
            // own a cache and split by the bucket llama_kv_cache_iswa's two
            // filters would put each one in (llama-kv-cache-iswa.cpp: the base
            // cache takes !is_swa(il), the SWA cache takes is_swa(il)).
            for (uint64_t il = 0; il < n_layer_kv; il++) {
                const bool swa = have_swa && is_swa[il];
                const uint64_t elements = n_head_kv[il]
                    * ((swa ? k_swa : k_full) + (swa ? v_swa : v_full));

                if (swa) {
                    kv_swa_elements += elements;
                } else {
                    kv_full_elements += elements;
                }
            }

            if (kv_swa_elements > 0) sliding_window = n_swa;
        }
    }

    struct stat st{};
    const uint64_t file_size = (stat(fpath.c_str(), &st) == 0)
        ? static_cast<uint64_t>(st.st_size) : 0;

    nlohmann::json j = {
        {"architecture",     arch},
        {"name",             get_str("general.name")},
        {"file_type",        get_uint("general.file_type")},
        {"context_length",   get_uint(arch + ".context_length")},
        {"embedding_length", n_embd},
        {"block_count",      n_layer},
        {"param_count",      n_params},
        {"vocab_size",       vocab},
        {"file_size_bytes",  file_size},
        {"supports_thinking", supports_thinking},
        {"chat_template",    chat_template},
        {"tool_use_template", has_tool_use_template},
        {"head_count",              head_count},
        {"head_count_kv",           head_count_kv},
        {"kv_full_elements_per_token", kv_full_elements},
        {"kv_swa_elements_per_token",  kv_swa_elements},
        {"sliding_window",             sliding_window},
        {"kv_shape_version",           TENSAI_KV_SHAPE_VERSION},
    };

    // `replace`, not the default `strict` handler. `architecture` and `name`
    // come raw out of the GGUF header, which is a length followed by that many
    // bytes with nothing checking them (gguf.cpp): a truncated download or a
    // file that was never a GGUF puts arbitrary bytes in a std::string here.
    // The strict handler answers that with type_error.316, which under the old
    // code left this function as a C++ exception and killed the process.
    //
    // Replacing each bad byte with U+FFFD keeps a model whose name is merely
    // mis-encoded importable — the name renders with a few replacement
    // characters instead of the whole file being refused. (std_to_jstring below
    // would map bad bytes to U+FFFD on its own too; replacing them here first
    // is what keeps nlohmann from throwing.)
    const std::string out = j.dump(-1, ' ', false,
                                   nlohmann::json::error_handler_t::replace);
    // The template is kilobytes of Jinja: log its size, not its text.
    nlohmann::json logged = j;
    logged.erase("chat_template");
    logged["chat_template_len"] = chat_template.size();
    LOGI("nativeReadGgufMetadata: %s",
         logged.dump(-1, ' ', false, nlohmann::json::error_handler_t::replace).c_str());
    return std_to_jstring(env, out);
}

extern "C" JNIEXPORT jstring JNICALL
Java_com_tensai_llamakt_LlamaEngine_nativeReadGgufMetadata(
        JNIEnv* env,
        jclass /* clazz */,
        jstring path)
{
    // nullptr is this function's documented "not a readable GGUF" answer, and
    // both callers already handle it: readMetadata() turns it into a
    // ModelLoadException the import screen reports, and KvCacheShapeBackfill
    // skips the row.
    return jni_guard("nativeReadGgufMetadata",
                     [&] { return readGgufMetadata_impl(env, path); },
                     [] { return (jstring) nullptr; });
}

// ---------------------------------------------------------------------------
// nativeKvShapeVersion  (static — no model, no file)
// ---------------------------------------------------------------------------
// The same TENSAI_KV_SHAPE_VERSION that nativeReadGgufMetadata stamps into
// every result, answerable without a GGUF to read. A caller holding persisted
// KV shapes needs it to decide *which* of them are stale before it opens
// anything — see the constant's comment at the top of this file.

extern "C" JNIEXPORT jlong JNICALL
Java_com_tensai_llamakt_LlamaEngine_nativeKvShapeVersion(
        JNIEnv* /* env */,
        jclass /* clazz */)
{
    return static_cast<jlong>(TENSAI_KV_SHAPE_VERSION);
}

// ---------------------------------------------------------------------------
// nativeSupportedArchitectures / nativeLastLoadError  (static, TEN-167)
// ---------------------------------------------------------------------------
// The architecture names (general.architecture values) the embedded llama.cpp can build, one per
// line, straight from its own LLM_ARCH_NAMES table: it cannot drift from what a load accepts.
// And the first ERROR line of the most recent load, "" when it logged none.

extern "C" JNIEXPORT jstring JNICALL
Java_com_tensai_llamakt_LlamaEngine_nativeSupportedArchitectures(
        JNIEnv* env,
        jclass /* clazz */)
{
    return jni_guard("nativeSupportedArchitectures",
                     [&] {
                         std::string out;
                         for (const llm_arch arch : llm_arch_all()) {
                             // CLIP is a dummy entry (llama-quantize only): llama-model.cpp throws "unsupported model
                             // architecture" for it. Other entries it cannot build are not filtered (no cheap list).
                             if (arch == LLM_ARCH_UNKNOWN || arch == LLM_ARCH_CLIP) continue;
                             if (!out.empty()) out += '\n';
                             out += llm_arch_name(arch);
                         }
                         return std_to_jstring(env, out);
                     },
                     [&] { return env->NewStringUTF(""); });
}

extern "C" JNIEXPORT jstring JNICALL
Java_com_tensai_llamakt_LlamaEngine_nativeLastLoadError(
        JNIEnv* env,
        jclass /* clazz */)
{
    return jni_guard("nativeLastLoadError",
                     [&] {
                         std::string copy;
                         {
                             std::lock_guard<std::mutex> lock(g_load_error_mutex);
                             copy = g_load_error;
                         }
                         return std_to_jstring(env, copy);
                     },
                     [&] { return env->NewStringUTF(""); });
}

// ---------------------------------------------------------------------------
// nativeSystemInfo  (static, no model required)
// ---------------------------------------------------------------------------
// llama_print_system_info(): one line per registered backend, "CPU : NEON = 1 |
// ARM_FMA = 1 | DOTPROD = 1 | ...". What ggml-cpu was compiled with and found
// at runtime, which is the answer to "will this device use the fast kernels".
// Plain text; the caller parses it.

extern "C" JNIEXPORT jstring JNICALL
Java_com_tensai_llamakt_LlamaEngine_nativeSystemInfo(
        JNIEnv* env,
        jclass /* clazz */)
{
    return jni_guard("nativeSystemInfo",
                     [&] { return std_to_jstring(env, std::string(llama_print_system_info())); },
                     [&] { return env->NewStringUTF(""); });
}

// ---------------------------------------------------------------------------
// nativeLoadModel
// ---------------------------------------------------------------------------

// Model-loading progress trampoline. The callback fires synchronously on the
// thread executing nativeLoadModel, so the JNIEnv* and local refs in the
// holder stay valid for the whole load. Returning false aborts the load.
struct LoadProgressHolder {
    JNIEnv*   env;
    jobject   cb;
    jmethodID onProgress;
    jmethodID onStage;   // nullptr when the callback predates stages: no stage events
};

// Stage ids sent to LoadProgressCallback.onStage. Values 0..2 are common_load_stage
// (common.h); READY is ours, emitted once nativeLoadModel has a usable context.
// Mirrored by LoadStage in LlamaEngine.kt, keep them in sync.
static constexpr int LOAD_STAGE_READY = 3;

static void emit_load_stage(LoadProgressHolder* h, int stage) {
    if (h == nullptr || h->onStage == nullptr) return;
    h->env->CallVoidMethod(h->cb, h->onStage, (jint) stage);
    if (h->env->ExceptionCheck()) {
        // A stage is informational: a throwing listener must not fail the load.
        h->env->ExceptionClear();
        LOGE("load stage callback threw, ignored");
    }
}

static void load_stage_trampoline(int stage, void* user_data) {
    emit_load_stage(static_cast<LoadProgressHolder*>(user_data), stage);
}

static bool load_progress_trampoline(float progress, void* user_data) {
    auto* h = static_cast<LoadProgressHolder*>(user_data);
    jboolean keep_going = h->env->CallBooleanMethod(h->cb, h->onProgress, (jfloat) progress);
    if (h->env->ExceptionCheck()) {
        h->env->ExceptionClear();
        LOGE("load progress callback threw — aborting load");
        return false;
    }
    return keep_going == JNI_TRUE;
}

static jlong loadModel_impl(
        JNIEnv* env,
        jstring path,
        jint nGpuLayers,
        jint nCtx,
        jint nThreads,
        jint nThreadsBatch,
        jobject progressCb,
        jstring kvCacheType,
        jstring flashAttn,
        jstring chatTemplate,
        jint nBatch,
        jint nUbatch,
        jstring typeK,
        jstring typeV)
{
    // Owned rather than raw: loadModel() below runs llama.cpp's whole model
    // loader, which throws on a file it can't make sense of, and the context
    // would otherwise leak past jni_guard() — a leak measured in the model's
    // own footprint, not in bytes.
    load_error_reset();
    auto rnctx_owner = std::make_unique<rnllama::llama_rn_context>();
    auto* rnctx = rnctx_owner.get();

    common_params p;
    p.model.path   = jstring_to_std(env, path);
    p.n_gpu_layers = static_cast<int32_t>(nGpuLayers);
    p.n_ctx        = static_cast<int32_t>(nCtx > 0 ? nCtx : 4096);
    if (p.n_batch <= 0) p.n_batch = 512;
    // Overrides (VulkanTuning): <= 0 keeps the common_params defaults.
    if (nBatch > 0)  p.n_batch  = static_cast<int32_t>(nBatch);
    if (nUbatch > 0) p.n_ubatch = static_cast<int32_t>(nUbatch);

    // A CPU load keeps every GPU out of the context (TEN-182). llama.cpp lists all GPU devices
    // whatever n_gpu_layers is, so the Vulkan backend was still in the scheduler and its op offload
    // sent each prefill matmul with weights in host memory to the Mali (368 graph splits per 512
    // tokens, weights re-uploaded each time): prefill ran at decode speed, ~6 tok/s, and a ~400 MiB
    // Vulkan compute buffer was reserved for nothing. A null-terminated list holding only the
    // terminator is "no GPU device"; the CPU backend is added separately. With layers offloaded the
    // defaults stay.
    const bool cpu_only = p.n_gpu_layers == 0;
    if (cpu_only) {
        p.devices.push_back(nullptr);
        p.no_op_offload = true;
    }

    // nThreads <= 0 → keep llama.cpp auto-detect. On big.LITTLE SoCs fewer
    // threads on big cores can beat auto across all cores. nThreadsBatch sizes
    // the batch (prefill) pool on its own, and follows nThreads when it is not
    // given.
    if (nThreads > 0) {
        p.cpuparams.n_threads       = static_cast<int32_t>(nThreads);
        p.cpuparams_batch.n_threads = static_cast<int32_t>(nThreads);
    }
    if (nThreadsBatch > 0) {
        p.cpuparams_batch.n_threads = static_cast<int32_t>(nThreadsBatch);
    }

    // KV cache quantization — empty/invalid falls back to f16 inside
    // kv_cache_type_from_str. Applied to both K and V.
    const std::string kv_type = jstring_to_std(env, kvCacheType);
    if (!kv_type.empty()) {
        p.cache_type_k = rnllama::kv_cache_type_from_str(kv_type);
        p.cache_type_v = rnllama::kv_cache_type_from_str(kv_type);
    }

    // Per-side KV types win over the shared kvCacheType above.
    const std::string type_k = jstring_to_std(env, typeK);
    const std::string type_v = jstring_to_std(env, typeV);
    if (!type_k.empty()) p.cache_type_k = rnllama::kv_cache_type_from_str(type_k);
    if (!type_v.empty()) p.cache_type_v = rnllama::kv_cache_type_from_str(type_v);

    // Flash attention: "on"/"off"; anything else keeps AUTO
    const std::string fa = jstring_to_std(env, flashAttn);
    if (!fa.empty()) {
        p.flash_attn_type = rnllama::flash_attn_type_from_str(fa);
    }

    // Forced chat template (TEN-159): a name from tensai_chat_templates.hpp, empty keeps the
    // GGUF's own. common_chat_templates_init() reads it from params.chat_template at load.
    const std::string forced_template = jstring_to_std(env, chatTemplate);
    if (!forced_template.empty()) {
        p.chat_template = tensai::resolve_chat_template(forced_template);
    }

    LOGI("loadModel: path=%s n_gpu_layers=%d n_ctx=%d n_batch=%d n_threads=%d n_threads_batch=%d progress_cb=%d kv_cache=%s",
         p.model.path.c_str(), p.n_gpu_layers, p.n_ctx, p.n_batch,
         nThreads > 0 ? nThreads : -1,
         p.cpuparams_batch.n_threads > 0 ? p.cpuparams_batch.n_threads : -1, progressCb != nullptr,
         kv_type.empty() ? "f16(default)" : kv_type.c_str());

    LoadProgressHolder holder{};
    jclass cbClass = nullptr;
    if (progressCb != nullptr) {
        cbClass = env->GetObjectClass(progressCb);
        holder.env = env;
        holder.cb = progressCb;
        holder.onProgress = env->GetMethodID(cbClass, "onProgress", "(F)Z");
        if (holder.onProgress == nullptr) env->ExceptionClear();
        if (holder.onProgress != nullptr) {
            p.load_progress_callback = load_progress_trampoline;
            p.load_progress_callback_user_data = &holder;
        } else {
            LOGE("loadModel: onProgress(F)Z not found, progress disabled");
        }
        // Optional, like onProgress: a callback implementation without onStage(I)V just gets
        // no stage events. The failed lookup leaves a NoSuchMethodError pending, clear it.
        holder.onStage = env->GetMethodID(cbClass, "onStage", "(I)V");
        if (holder.onStage != nullptr) {
            p.load_stage_callback = load_stage_trampoline;
            p.load_stage_callback_user_data = &holder;
        } else {
            env->ExceptionClear();
        }
    }

    const auto load_t0 = std::chrono::steady_clock::now();
    const bool ok = rnctx->loadModel(p);
    const double load_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - load_t0).count();
    // rnctx keeps a copy of p: drop the pointers into this stack frame.
    rnctx->params.load_progress_callback = nullptr;
    rnctx->params.load_progress_callback_user_data = nullptr;
    rnctx->params.load_stage_callback = nullptr;
    rnctx->params.load_stage_callback_user_data = nullptr;
    if (ok) emit_load_stage(&holder, LOAD_STAGE_READY);
    if (cbClass != nullptr) env->DeleteLocalRef(cbClass);

    if (!ok) {
        LOGE("loadModel failed (or aborted by progress callback)");
        return 0L;
    }

    LOGI("loadModel OK, ptr=%p load_ms=%.0f", rnctx, load_ms);
    LOGI("load params: n_batch=%u n_ubatch=%u flash_attn=%s type_k=%s type_v=%s n_gpu_layers=%d load_ms=%.0f",
         llama_n_batch(rnctx->ctx), llama_n_ubatch(rnctx->ctx),
         llama_flash_attn_type_name(rnctx->params.flash_attn_type),
         lm_ggml_type_name(rnctx->params.cache_type_k), lm_ggml_type_name(rnctx->params.cache_type_v),
         p.n_gpu_layers, load_ms);
    // What the context really got (not what was asked) and what the CPU backend can use: a Q4_K
    // prefill that runs far below the expected tok/s is a build without dotprod/repack, or threads
    // that never reached the context (TEN-182).
    LOGI("loadModel: devices=%s op_offload=%s", cpu_only ? "cpu-only" : "all (gpu layers offloaded)", p.no_op_offload ? "off" : "on");
    LOGI("loadModel: context n_threads=%d n_threads_batch=%d n_batch=%u n_ubatch=%u", llama_n_threads(rnctx->ctx), llama_n_threads_batch(rnctx->ctx), llama_n_batch(rnctx->ctx), llama_n_ubatch(rnctx->ctx));
    LOGI("loadModel: system_info %s", llama_print_system_info());
    // Ownership moves to the Kotlin side, which gives it back in nativeFree().
    return static_cast<jlong>(reinterpret_cast<uintptr_t>(rnctx_owner.release()));
}

extern "C" JNIEXPORT jlong JNICALL
Java_com_tensai_llamakt_LlamaEngine_nativeLoadModel(
        JNIEnv* env,
        jobject /* thiz */,
        jstring path,
        jint nGpuLayers,
        jint nCtx,
        jint nThreads,
        jint nThreadsBatch,
        jobject progressCb,
        jstring kvCacheType,
        jstring flashAttn,
        jstring chatTemplate,
        jint nBatch,
        jint nUbatch,
        jstring typeK,
        jstring typeV)
{
    // 0 is the handle value the Kotlin side already reads as "load failed".
    return jni_guard("nativeLoadModel",
                     [&] {
                         return loadModel_impl(env, path, nGpuLayers, nCtx, nThreads, nThreadsBatch,
                                               progressCb, kvCacheType, flashAttn, chatTemplate,
                                               nBatch, nUbatch, typeK, typeV);
                     },
                     [] { return (jlong) 0; });
}

// ---------------------------------------------------------------------------
// nativeSetEnv  (static)
// ---------------------------------------------------------------------------
// setenv() for "K=V" entries. ggml-vulkan reads its LM_GGML_VK_* variables when the backend
// registry first initialises (instance and device init), so this must run before any other native
// call that touches the registry; later changes are not seen.

extern "C" JNIEXPORT void JNICALL
Java_com_tensai_llamakt_LlamaEngine_nativeSetEnv(
        JNIEnv* env,
        jclass /* clazz */,
        jobjectArray entries)
{
    if (entries == nullptr) return;
    const jsize n = env->GetArrayLength(entries);
    for (jsize i = 0; i < n; i++) {
        auto js = static_cast<jstring>(env->GetObjectArrayElement(entries, i));
        const std::string kv = jstring_to_std(env, js);
        env->DeleteLocalRef(js);
        const auto eq = kv.find('=');
        if (eq == std::string::npos || eq == 0) continue;
        setenv(kv.substr(0, eq).c_str(), kv.substr(eq + 1).c_str(), 1);
        LOGI("vk env: %s", kv.c_str());
    }
}

// ---------------------------------------------------------------------------
// nativeFree
// ---------------------------------------------------------------------------

static void free_impl(jlong h)
{
    if (h == 0L) return;
    auto* rnctx = to_ctx(h);
    LOGI("nativeFree ptr=%p", rnctx);
    chat_state_erase(rnctx);
    input_ranges_erase(rnctx);
    delete rnctx;
}

extern "C" JNIEXPORT void JNICALL
Java_com_tensai_llamakt_LlamaEngine_nativeFree(
        JNIEnv* /* env */,
        jobject /* thiz */,
        jlong h)
{
    // Nothing to answer with — close() is the one call the app makes while
    // shutting an engine down, and a throw here must not be what stops it.
    jni_guard("nativeFree", [&] { free_impl(h); }, [] {});
}

// ---------------------------------------------------------------------------
// nativeCompletion
// ---------------------------------------------------------------------------
// Kotlin interface attendue : interface TokenCallback { fun onToken(token: String) }
// cbChat (nullable) : interface ChatParseCallback {
//     fun onChatParse(content: String, reasoningContent: String, toolCalls: Array<String>) }
//
// Returns the number of tokens the decode actually sampled
// (completion->num_tokens_predicted), which is the only figure that can be
// compared against n_predict to tell "the model ended its turn" from "the
// model ran out of budget". Counting onToken() calls on the Kotlin side is
// not that figure and never was (TEN-79): `emit` below holds tokens back —
// for an incomplete UTF-8 sequence (any accented character split across two
// tokens), and for a partial stop-sequence match — so a callback can cover
// several tokens, or none. Under-counting there reads as a Complete reply on
// a decode that was cut off mid-sentence. Zero on every early exit: nothing
// was generated. -1 when llama_decode() failed mid-way (tensai_completion_result.h).

// One line with llama.cpp's own timing of the decode that just ended: prompt eval (prefill) and
// token generation, each as tokens and tokens/s. n_p_eval counts the tokens actually decoded, so
// a prompt served from the KV cache reads small (TEN-182: prefill measured at ~6 tok/s).
static void log_perf(const char* where, rnllama::llama_rn_context* rnctx) {
    if (rnctx == nullptr || rnctx->ctx == nullptr) return;
    // llama.cpp adds a decode to the counters only at its next synchronize (LKT-53): a prefill
    // reads no logits, so without this its counters were still empty ("1 tok in 0 ms").
    llama_synchronize(rnctx->ctx);
    const llama_perf_context_data d = llama_perf_context(rnctx->ctx);
    LOGI("%s: perf prompt_eval %d tok in %.0f ms (%.1f tok/s), eval %d tok in %.0f ms (%.1f tok/s), "
         "n_threads=%d n_threads_batch=%d n_ubatch=%u",
         where,
         d.n_p_eval, d.t_p_eval_ms, d.t_p_eval_ms > 0 ? 1e3 * d.n_p_eval / d.t_p_eval_ms : 0.0,
         d.n_eval, d.t_eval_ms, d.t_eval_ms > 0 ? 1e3 * d.n_eval / d.t_eval_ms : 0.0,
         llama_n_threads(rnctx->ctx), llama_n_threads_batch(rnctx->ctx), llama_n_ubatch(rnctx->ctx));
}

// Invariant (TEN-114, generalising TEN-92): whenever a completion or a prefill
// is left, for any reason, embd holds exactly the tokens decoded into seq 0 of
// the KV, ie n_past. Anything beyond it is a sampled-but-undecoded last token
// or an aborted prompt tail, and the next loadPrompt() would take its common
// prefix over cells that do not exist. Trimming is the harmless direction: the
// next loadPrompt() seq_rm()s whatever undeclared cells remain.
static void trim_embd_to_n_past(rnllama::llama_rn_context_completion* comp) {
    if (comp->n_past < static_cast<llama_pos>(comp->embd.size())) {
        comp->embd.resize(static_cast<size_t>(comp->n_past));
    }
}

static jint completion_impl(
        bool&   prompt_started,
        JNIEnv* env,
        jlong   h,
        jstring prompt,
        jint    nPredict,
        jint    reasoningBudgetTokens,
        jfloat  temperature,
        jint    topK,
        jfloat  topP,
        jfloat  minP,
        jfloat  repeatPenalty,
        jint    repeatLastN,
        jobjectArray stopSequences,
        jboolean constrainToolCalls,
        jobject cb,
        jobject cbChat)
{
    // First thing, before every early return: a result only describes the completion that
    // produced it (TEN-171), and a completion that dies early produced none.
    if (h != 0L) chat_state_clear_result(to_ctx(h));

    if (h == 0L) return 0;
    auto* rnctx = to_ctx(h);

    if (rnctx->completion == nullptr) {
        LOGE("nativeCompletion: completion context is null");
        return 0;
    }

    // Resolve callback method once
    jclass cbClass = env->GetObjectClass(cb);
    jmethodID onToken = env->GetMethodID(cbClass, "onToken", "(Ljava/lang/String;)V");
    if (onToken == nullptr) {
        LOGE("nativeCompletion: onToken method not found");
        env->DeleteLocalRef(cbClass);
        return 0;
    }

    jclass    chatCbClass = nullptr;
    jmethodID onChatParse = nullptr;
    if (cbChat != nullptr) {
        chatCbClass = env->GetObjectClass(cbChat);
        onChatParse = env->GetMethodID(chatCbClass, "onChatParse",
                                       "(Ljava/lang/String;Ljava/lang/String;[Ljava/lang/String;)V");
        if (onChatParse == nullptr) {
            LOGE("nativeCompletion: onChatParse method not found");
            env->DeleteLocalRef(chatCbClass);
            chatCbClass = nullptr;
        }
    }

    // Set prompt, n_predict cap, and rewind completion state
    rnctx->params.prompt = jstring_to_std(env, prompt);
    rnctx->params.n_predict = static_cast<int32_t>(nPredict > 0 ? nPredict : 512);

    // Sampling parameters — read by common_sampler_init() inside initSampling().
    // temp <= 0 → greedy decoding; topK 0 / topP 1.0 / minP 0 disable those filters.
    rnctx->params.sampling.temp  = static_cast<float>(temperature);
    rnctx->params.sampling.top_k = static_cast<int32_t>(topK);
    rnctx->params.sampling.top_p = static_cast<float>(topP);
    rnctx->params.sampling.min_p = static_cast<float>(minP);
    // penalty_repeat 1.0 = disabled. The penalties sampler is first in the chain (before
    // top_k/top_p/min_p/temp) and its window only sees tokens the sampler accepted, ie the
    // generated ones (reasoning included), not the prompt. llama.cpp semantics, kept as is.
    rnctx->params.sampling.penalty_repeat = static_cast<float>(repeatPenalty);
    rnctx->params.sampling.penalty_last_n = static_cast<int32_t>(repeatLastN);
    LOGI("nativeCompletion: n_predict=%d temp=%.2f top_k=%d top_p=%.2f min_p=%.2f repeat_penalty=%.2f last_n=%d",
         rnctx->params.n_predict, rnctx->params.sampling.temp,
         rnctx->params.sampling.top_k, rnctx->params.sampling.top_p,
         rnctx->params.sampling.min_p, rnctx->params.sampling.penalty_repeat,
         rnctx->params.sampling.penalty_last_n);

    auto* comp = rnctx->completion;
    comp->rewind();  // clears params.antiprompt — set stop sequences after this

    // Stop sequences → antiprompt, checked via findStoppingStrings() below
    const jsize n_stops = stopSequences ? env->GetArrayLength(stopSequences) : 0;
    for (jsize i = 0; i < n_stops; i++) {
        auto js = (jstring) env->GetObjectArrayElement(stopSequences, i);
        std::string s = jstring_to_std(env, js);
        env->DeleteLocalRef(js);
        if (!s.empty()) rnctx->params.antiprompt.push_back(std::move(s));
    }
    const bool has_stops = !rnctx->params.antiprompt.empty();
    if (has_stops) {
        LOGI("nativeCompletion: %d stop sequences", (int) rnctx->params.antiprompt.size());
    }

    // TEN-47: what nativeFormatChat() resolved from the model's chat template.
    // Read here rather than after loadPrompt() (where it used to be) because
    // the reasoning budget below has to be in params *before* initSampling():
    // common_sampler_init() is what builds the budget sampler out of them, and
    // setting them afterwards would build nothing and drop the budget silently.
    const chat_parse_state chat_state = chat_state_get(rnctx);
    const bool chat_state_applies = chat_state.parsable
                                 && chat_state.prompt == rnctx->params.prompt;

    // -----------------------------------------------------------------------
    // Reasoning budget (TEN-85)
    // -----------------------------------------------------------------------
    // A cap on how many tokens the model may spend *inside* its reasoning
    // block. On exhaustion common/reasoning-budget.cpp forces the template's
    // own end tag out token by token (every other logit to -inf, waiting for a
    // multi-byte character to finish first) and then steps aside: the model
    // goes on to write its answer. That is the whole point — the caller used to
    // have to interrupt the decode instead, which left the user with reasoning
    // and no reply.
    //
    // Deliberately derived from the chat template rather than from a hardcoded
    // "<think>": the tags are whatever common_chat_templates_apply() resolved
    // for this model (see chat_parse_state), which is the same source TEN-47's
    // reply parser comes from. A model whose template knows nothing about
    // reasoning gets no sampler and generates exactly as before.
    //
    // rewind() clears antiprompt and the grammar fields but not these, and
    // params outlive the call, so a completion asking for no budget has to
    // clear what the last one left behind or it inherits its cap.
    rnctx->params.sampling.reasoning_budget_tokens = -1;
    rnctx->params.sampling.reasoning_budget_start.clear();
    rnctx->params.sampling.reasoning_budget_end.clear();
    rnctx->params.sampling.reasoning_budget_forced.clear();

    // LKT-48: the tool-call grammar, see tensai_tool_grammar.h. Decided first
    // because a lazy one needs the reasoning sampler below even without a
    // budget. rewind() has just cleared the grammar fields.
    const llama_vocab* grammar_vocab = llama_model_get_vocab(rnctx->model);
    const bool grammar_installed = constrainToolCalls == JNI_TRUE && chat_state_applies
        && tensai_tool_grammar::install(rnctx->params.sampling, chat_state.tool_grammar,
                                        chat_state.generation_prompt,
                                        [&](const std::string& word, std::string& piece) {
                                            return tensai_tool_grammar::leading_added_token(grammar_vocab, word, piece);
                                        });
    const bool lazy_grammar = grammar_installed && rnctx->params.sampling.grammar_lazy;
    if (grammar_installed) {
        const auto& triggers = rnctx->params.sampling.grammar_triggers;
        const auto n_token = std::count_if(triggers.begin(), triggers.end(), [](const common_grammar_trigger& t) {
            return t.type == COMMON_GRAMMAR_TRIGGER_TYPE_TOKEN;
        });
        LOGI("nativeCompletion: tool-call grammar installed, lazy=%d triggers=%zu (%d token) grammar=%zu chars",
             lazy_grammar, triggers.size(), (int) n_token,
             chat_state.tool_grammar.grammar.size());
    } else if (chat_state_applies && !chat_state.tool_grammar.grammar.empty()) {
        LOGI("nativeCompletion: tool-call grammar not installed (%s)",
             constrainToolCalls == JNI_TRUE ? "lazy without trigger" : "turned off by the caller");
    }

    if (tensai_tool_grammar::needs_reasoning_sampler(reasoningBudgetTokens, lazy_grammar)) {
        // Both tags are needed: without an end tag there is nothing to force,
        // and common_sampler_init() skips the sampler outright without a start
        // sequence to arm on.
        if (chat_state_applies && !chat_state.thinking_start_tag.empty()
                               && !chat_state.thinking_end_tags.empty()) {
            const llama_vocab* vocab = llama_model_get_vocab(rnctx->model);
            auto& sp = rnctx->params.sampling;
            // -1 when only the lazy grammar asked for the sampler:
            // common_sampler_init() still builds it for a lazy grammar, with an
            // unlimited budget, so it tracks the block and never forces it shut.
            sp.reasoning_budget_tokens = static_cast<int32_t>(reasoningBudgetTokens);
            sp.reasoning_budget_start  = common_tokenize(vocab, chat_state.thinking_start_tag, false, true);
            sp.reasoning_budget_end.clear();
            for (const auto& tag : chat_state.thinking_end_tags) {
                sp.reasoning_budget_end.push_back(common_tokenize(vocab, tag, false, true));
            }
            // No budget message prepended to the forced sequence: any text
            // injected here would land in the reasoning the user reads,
            // attributed to a model that never wrote it.
            sp.reasoning_budget_forced = sp.reasoning_budget_end.front();
            // The assistant prefix the template already appended to the prompt.
            // common_sampler_init() replays it through the sampler, so a
            // template that opens the reasoning block itself (the prefix ends
            // in the start tag) starts out counting rather than waiting for a
            // tag the model has no reason to emit — the state the sampler's
            // REASONING_BUDGET_COUNTING initial state exists for, reached here
            // by the general route instead of by guessing per model.
            sp.generation_prompt = chat_state.generation_prompt;
            LOGI("nativeCompletion: reasoning budget=%d tokens, start='%s' (%zu tok), end='%s' (%zu tok, %zu end tags)",
                 sp.reasoning_budget_tokens,
                 chat_state.thinking_start_tag.c_str(), sp.reasoning_budget_start.size(),
                 chat_state.thinking_end_tags.front().c_str(), sp.reasoning_budget_forced.size(),
                 chat_state.thinking_end_tags.size());
        } else if (reasoningBudgetTokens >= 0) {
            LOGI("nativeCompletion: reasoning budget=%d ignored, this prompt has no reasoning delimiters",
                 (int) reasoningBudgetTokens);
        }
    }

    // A grammar that does not build must not cost the turn: the reply parser
    // still reads a call without it, so log and sample unconstrained. Without a
    // grammar a throw goes to jni_guard as before.
    bool sampling_ok = false;
    try {
        sampling_ok = comp->initSampling();
    } catch (const std::exception& e) {
        if (!grammar_installed) throw;
        LOGE("nativeCompletion: initSampling threw (%s)", e.what());
    }
    if (!sampling_ok && grammar_installed) {
        LOGE("nativeCompletion: tool-call grammar rejected, sampling without it");
        tensai_tool_grammar::clear(rnctx->params.sampling);
        sampling_ok = comp->initSampling();
    }
    if (!sampling_ok) {
        LOGE("nativeCompletion: initSampling failed");
        env->DeleteLocalRef(cbClass);
        if (chatCbClass != nullptr) env->DeleteLocalRef(chatCbClass);
        return 0;
    }

    // Tokenise and load prompt (no media)
    // From here embd is rewritten, so the end-of-completion trim applies. Before it
    // (early exits after rewind()) embd still describes the warm cache and n_past
    // is a meaningless 0: trimming then would wipe a valid cache.
    prompt_started = true;
    comp->input_ranges = input_ranges_for(rnctx, rnctx->params.prompt);
    special_texts(rnctx);
    comp->loadPrompt({});

    // TEN-47: hand the chat format / reasoning format / generation prompt /
    // PEG parser that nativeFormatChat() detected to the completion, which is
    // what makes parseChatOutput() below able to split reasoning from content.
    // Without them beginCompletion() defaults to CONTENT_ONLY + reasoning NONE
    // and every reasoning marker the model emits stays in the content.
    // (chat_state / chat_state_applies are resolved above, before sampling.)
    // Parsed even without a callback: the final parse is what yields the tool calls (TEN-171).
    // Per-token partial parses stay tied to the callback, they only feed it.
    const bool parse_chat = chat_state_applies;

    if (chat_state_applies) {
        comp->beginCompletion(chat_state.format, chat_state.reasoning_format,
                              chat_state.generation_prompt, chat_state.parser);
    } else {
        // Raw (non-chat) completion, or a prompt this context never formatted:
        // the pre-TEN-47 behaviour, everything is content.
        comp->beginCompletion();
    }

    // Cumulative content / reasoning last handed to onChatParse — the callback
    // is skipped when a token changes neither (the parser holds text back
    // while a marker is still ambiguous), so the Kotlin side never sees a
    // no-op update and never allocates a String for one.
    std::string last_content;
    std::string last_reasoning;
    std::vector<std::string> last_names;
    bool chat_signalled = false;
    bool parse_failed_logged = false;
    // Outcome of the latest parse, read after the final one (TEN-171).
    bool parse_ok = false;
    rnllama::completion_chat_output last_out;

    // Re-parses the whole reply so far. Deliberately: llama.cpp's chat parser
    // is not incremental, and a partial parse can *retract* text (bytes that
    // read as content become part of a marker once the next token lands), so
    // there is no correct way to emit deltas from it without reimplementing
    // the reconciliation. Cost measured off-device on the parser shape a
    // tag-based reasoning template generates: ~6 µs per KB of accumulated
    // reply, ~56 ms in total for a whole 2048-token generation parsed on every
    // single token (x86; call it 3-5× that on a mid-range Cortex-A78, so a few
    // hundred ms) — against a generation that takes minutes on the same core.
    // Well under a percent of wall time, so no throttling: the alternative
    // (parse every N tokens) would trade an always-correct stream for a
    // saving that does not exist.
    // A Kotlin callback that throws would leave the exception pending across the next JNI call,
    // which is undefined behaviour. Describe it, clear it and stop the decode instead.
    auto jni_failed = [&](const char* what) {
        if (!env->ExceptionCheck()) return false;
        LOGE("nativeCompletion: exception in %s, interrupting", what);
        env->ExceptionDescribe();
        env->ExceptionClear();
        comp->is_interrupted = true;
        return true;
    };
    // java/lang/String, resolved once for the names array of every chat callback; deleted at exit.
    jclass stringClass = nullptr;

    auto emit_parse = [&](bool is_partial, bool is_final = false) {
        if (!parse_chat) return;
        if (is_partial && !is_final && onChatParse == nullptr) return;
        rnllama::completion_chat_output out;
        try {
            out = comp->parseChatOutput(is_partial);
        } catch (const std::exception& e) {
            parse_ok = false;
            // common_chat_parse() throws when the reply does not match the
            // format the template advertised. Not fatal — the raw token
            // stream is unaffected, the caller just gets no split for this
            // reply and falls back to whatever it does without one.
            if (!parse_failed_logged) {
                LOGE("nativeCompletion: chat parse failed (%s), reasoning split unavailable", loggable_what(e).c_str());
                parse_failed_logged = true;
            }
            return;
        }
        parse_ok = true;
        if (is_final) last_out = out;
        if (onChatParse == nullptr) return;
        // Names of the calls the parser has seen so far, the last one possibly still being
        // written (its name can be cut short, or empty). Only for a prompt that carries tools.
        std::vector<std::string> names;
        if (chat_state.has_tools) {
            for (const auto& tc : out.tool_calls) names.push_back(tc.name);
        }
        const bool nothing = out.content.empty() && out.reasoning_content.empty() && names.empty();
        // A prompt with tools gets one callback even with nothing resolved yet, the first time:
        // a reply that opens on a call marker holds everything back, and the caller must be
        // able to tell "the parser is on it, show nothing" from "no parser".
        if (nothing && !(chat_state.has_tools && !chat_signalled)) return;
        if (chat_signalled && out.content == last_content && out.reasoning_content == last_reasoning
            && names == last_names) return;
        chat_signalled = true;
        last_content   = out.content;
        last_reasoning = out.reasoning_content;
        last_names     = names;

        // Both can end mid multi-byte character on a partial parse.
        const std::string safe_content   = utf8_sanitized_copy(last_content);
        const std::string safe_reasoning = utf8_sanitized_copy(last_reasoning);
        jstring jcontent   = std_to_jstring(env, safe_content);
        jstring jreasoning = std_to_jstring(env, safe_reasoning);
        if (stringClass == nullptr) stringClass = env->FindClass("java/lang/String");
        jobjectArray jnames = stringClass == nullptr ? nullptr
            : env->NewObjectArray((jsize) names.size(), stringClass, nullptr);
        if (jni_failed("NewObjectArray")) jnames = nullptr;
        if (jnames != nullptr) {
            for (size_t i = 0; i < names.size(); i++) {
                jstring jn = std_to_jstring(env, utf8_sanitized_copy(names[i]));
                if (jn != nullptr) {
                    env->SetObjectArrayElement(jnames, (jsize) i, jn);
                    env->DeleteLocalRef(jn);
                }
            }
        }
        if (jcontent != nullptr && jreasoning != nullptr && jnames != nullptr) {
            env->CallVoidMethod(cbChat, onChatParse, jcontent, jreasoning, jnames);
            jni_failed("onChatParse");
        }
        if (jcontent   != nullptr) env->DeleteLocalRef(jcontent);
        if (jreasoning != nullptr) env->DeleteLocalRef(jreasoning);
        if (jnames     != nullptr) env->DeleteLocalRef(jnames);
    };

    // UTF-8 holdback buffer: only complete sequences ever reach std_to_jstring.
    std::string utf8_buf;
    auto emit = [&](const std::string& s) {
        if (s.empty()) return;
        utf8_buf += s;
        const std::string ready = utf8_take_complete(utf8_buf);
        if (ready.empty()) return;
        jstring jtok = std_to_jstring(env, ready);
        env->CallVoidMethod(cb, onToken, jtok);
        jni_failed("onToken");
        env->DeleteLocalRef(jtok);
    };

    // With stop sequences, tokens are staged in `pending` and only emitted
    // once they can no longer be part of a stop word (a stop can span
    // several tokens). On a full match, everything from the match start
    // is dropped so the stream never contains the stop sequence.
    std::string pending;

    // Offset in generated_text where a matched stop word starts, so the final
    // parse can be run on the reply without it (findStoppingStrings() does not
    // truncate generated_text itself).
    size_t stop_trim_pos = std::string::npos;

    // A stop that landed after the caller's nativeResetInterrupt, the prompt copy and
    // tokenisation included: the flag is no longer cleared on entry, so it holds here.
    if (comp->is_interrupted) {
        LOGI("nativeCompletion: interrupted before the first decode, nothing generated");
    }

    // LKT-48: once fired, the grammar is fed the tokens that matched its trigger
    // again, whole, and llama_grammar_accept_token() throws when one carries
    // something the grammar does not allow ("\n```" after "<tool_call>").
    // That throw lands in nextToken() between sampling and accepting, before
    // the token reaches embd or generated_text, so the decode can go on: drop
    // the grammar, rebuild the sampler and sample that step again, instead of
    // ending the turn as an error. Once only, and not on the MTP path, whose
    // drafts are already decoded by then. e.what() quotes the token: not logged.
    bool grammar_live = grammar_installed;

    while (comp->has_next_token && !comp->is_interrupted) {
        const size_t generated_before = comp->generated_text.size();
        rnllama::completion_token_output tok_out;
        try {
            tok_out = comp->doCompletion();
        } catch (const std::runtime_error&) {
            if (!grammar_live || comp->shouldUseMTP()) throw;
            grammar_live = false;
            LOGE("nativeCompletion: tool grammar: dropped mid-decode");
            auto& sp = rnctx->params.sampling;
            tensai_tool_grammar::clear(sp);
            // The trigger only fires outside the reasoning block, so the decode
            // is past it: a rebuilt reasoning sampler would restart from the
            // generation prompt and could count the answer against the budget.
            sp.reasoning_budget_tokens = -1;
            sp.reasoning_budget_start.clear();
            sp.reasoning_budget_end.clear();
            sp.reasoning_budget_forced.clear();
            if (!comp->initSampling()) throw std::runtime_error("initSampling failed after dropping the tool grammar");
            continue;
        }

        if (tok_out.tok == -1) {
            break;
        }

        // What this token added to generated_text, not tok_out.text. Since
        // llama.rn v0.12.6 doCompletion() appends through utf8_stream_gate,
        // which holds back an incomplete multi-byte sequence until the next
        // token and turns an invalid byte into U+FFFD, so the raw piece and
        // the appended text can differ by 1 to 3 bytes. stop_pos below is an
        // offset into generated_text: staging the raw piece in `pending` made
        // the cut land that many bytes off, leaking part of the stop word or
        // eating content before it (TEN-102). One source for both, and it is
        // the one the final parse reads.
        const std::string text = comp->generated_text.substr(generated_before);

        if (!has_stops) {
            emit(text);
            emit_parse(/* is_partial */ true);
            continue;
        }

        pending += text;

        // Full stop word in the generated text? (doCompletion already
        // appended `text` to comp->generated_text.)
        size_t stop_pos = comp->findStoppingStrings(comp->generated_text, text.size(), rnllama::STOP_FULL);
        if (comp->stopped_word) {
            const size_t tail_after_stop = comp->generated_text.size() - stop_pos;
            if (pending.size() >= tail_after_stop) {
                emit(pending.substr(0, pending.size() - tail_after_stop));
            }
            pending.clear();
            stop_trim_pos = stop_pos;
            break;  // has_next_token was set false by findStoppingStrings
        }

        // Partial stop match at the tail: hold back only the matching suffix
        size_t partial_pos = comp->findStoppingStrings(pending, 0, rnllama::STOP_PARTIAL);
        if (partial_pos == std::string::npos) {
            emit(pending);
            pending.clear();
        } else if (partial_pos > 0) {
            emit(pending.substr(0, partial_pos));
            pending.erase(0, partial_pos);
        }
        emit_parse(/* is_partial */ true);
    }

    // endCompletion() is never called from here, so flush the gate the way it
    // would: a sequence still incomplete at the end becomes U+FFFD instead of
    // silently missing from generated_text and from the stream (TEN-102).
    // After a stop word the tail lies past the cut and is dropped with it.
    if (!comp->stopped_word) {
        const std::string tail = comp->utf8_gate.finish();
        if (!tail.empty()) {
            comp->generated_text += tail;
            if (has_stops) {
                pending += tail;
            } else {
                emit(tail);
            }
        }
    }

    // Generation ended without a stop match (EOS / n_predict / interrupt):
    // flush whatever was held back. Anything still in utf8_buf after this
    // is an incomplete sequence that can never render — dropped by design.
    if (!pending.empty() && !comp->is_interrupted) {
        emit(pending);
    }

    // Final, non-partial parse: the partial parser is lenient (it has to
    // tolerate a marker arriving half-written) where the full one resolves the
    // reply for good. Dropping the stop word first, so it doesn't land in
    // `content` — the token stream never contained it either.
    if (parse_chat) {
        if (stop_trim_pos != std::string::npos && stop_trim_pos <= comp->generated_text.size()) {
            comp->generated_text.erase(stop_trim_pos);
        }
        // An interrupted reply is by definition unfinished — parsing it as
        // complete would only throw on a marker the model never got to close.
        // Cut by the token cap or a full context: unfinished like an interrupt, so parsed leniently
        // (a strict parse would reject the open reasoning block and lose the split).
        const bool truncated = !comp->is_interrupted && !comp->stopped_eos && !comp->stopped_word
                            && (comp->stopped_limit || comp->context_full);
        // A failed decode is unfinished too: no tool calls out of a reply cut by an error.
        const bool unfinished = comp->is_interrupted || truncated || comp->decode_failed;
        emit_parse(/* is_partial */ unfinished, /* is_final */ true);

        // Final outcome for nativeChatResult(). A reply the parser rejects comes back as raw
        // text with the failure flagged, never as an error. An interrupted reply is unfinished:
        // its tool calls would be half-written JSON, so none are reported.
        if (parse_ok) {
            std::vector<common_chat_tool_call> calls;
            if (!unfinished) calls = last_out.tool_calls;
            for (auto& tc : calls) {
                if (tc.id.empty()) tc.id = gen_tool_call_id();
            }
            chat_state_set_result(rnctx, false, truncated, last_out.content, last_out.reasoning_content, std::move(calls));
        } else {
            chat_state_set_result(rnctx, true, truncated, comp->generated_text, "", {});
        }
    }

    // Whatever ended the loop (EOS, stop word, n_predict, interrupt, decode
    // error), embd must not claim more than the KV holds. endCompletion() is
    // never called from here, and it skips n_past == 0 anyway.
    if (!comp->context_full) trim_embd_to_n_past(comp);

    if (stringClass != nullptr) env->DeleteLocalRef(stringClass);
    env->DeleteLocalRef(cbClass);
    if (chatCbClass != nullptr) env->DeleteLocalRef(chatCbClass);

    // Read after the loop, not accumulated alongside it: rewind() zeroes it on
    // entry and doCompletion() is the only thing that raises it, so this is the
    // decode's own count and nothing else's.
    log_perf("nativeCompletion", rnctx);
    // -1 on a failed llama_decode(), for the same reason as the jni_guard fallback below.
    const bool interrupted = comp->is_interrupted;
    if (comp->decode_failed && !interrupted) {
        LOGE("nativeCompletion: llama_decode failed after %zu tokens, reporting a failure",
             comp->num_tokens_predicted);
    }
    return static_cast<jint>(tensai_completion::return_value(
        comp->num_tokens_predicted, comp->decode_failed, interrupted));
}

extern "C" JNIEXPORT jint JNICALL
Java_com_tensai_llamakt_LlamaEngine_nativeCompletion(
        JNIEnv* env,
        jobject /* thiz */,
        jlong   h,
        jstring prompt,
        jint    nPredict,
        jint    reasoningBudgetTokens,
        jfloat  temperature,
        jint    topK,
        jfloat  topP,
        jfloat  minP,
        jfloat  repeatPenalty,
        jint    repeatLastN,
        jobjectArray stopSequences,
        jboolean constrainToolCalls,
        jobject cb,
        jobject cbChat)
{
    // -1, not the 0 the early exits above use. 0 is a truthful count — nothing
    // was sampled — and the Kotlin side reads counts by comparing them against
    // n_predict: `tokensPredicted < nPredict` is StopReason.Complete, so a
    // decode that died on a C++ exception would be told to the user as a reply
    // the model finished on its own. That is a quieter lie than the crash this
    // guard replaced, and this project has spent three tickets removing exactly
    // that kind of lie.
    //
    // A negative count is not a count at all, so it cannot be mistaken for one.
    // LlamaKtEngineImpl.decode() turns it into a DecodeEvent.Error, the same
    // terminal event an OOM or a Kotlin-side exception produces.
    bool prompt_started = false;
    return jni_guard("nativeCompletion",
                     [&] {
                         return completion_impl(prompt_started, env, h, prompt, nPredict,
                                                reasoningBudgetTokens, temperature,
                                                topK, topP, minP,
                                                repeatPenalty, repeatLastN, stopSequences,
                                                constrainToolCalls, cb, cbChat);
                     },
                     [&] {
                         if (prompt_started && h != 0L && to_ctx(h)->completion != nullptr
                             && !to_ctx(h)->completion->context_full) {
                             trim_embd_to_n_past(to_ctx(h)->completion);
                         }
                         return (jint) -1;
                     });
}

// ---------------------------------------------------------------------------
// nativePrefill (TEN-88)
// ---------------------------------------------------------------------------
// Decodes `prompt` into the KV cache and stops there: no sampling, no token
// callback, nothing generated. It is what nativeCompletion() does for its
// prompt, minus everything after it, and it goes through the very same
// rewind() + loadPrompt() pair on purpose: that is where embd / n_past are
// derived from the common prefix with whatever the cache already holds, so a
// cache filled here is bookkept exactly like one filled by a completion, and
// the next real completion reuses it through the same find_common_prefix_length.
//
// Why it exists: the app re-sends the whole history every turn, and the chat
// template renders past assistant turns differently from what the model
// generated (reasoning dropped, empty think block not replayed). The cache
// therefore diverges from the next prompt at the start of the last reply, and
// the whole reply is re-prefilled before the first token of the next turn
// (292 s measured on a 1965-token reply). The app uses this to rewrite that
// part of the cache into the form the next prompt will have, while the user is
// still reading.
//
// How it stops decoding: nextToken() decodes `while (n_past < embd.size())`
// *before* it looks at n_predict, and with n_predict == 0 it then returns
// without sampling and without pushing a token onto embd. So the whole prefill
// is one nextToken() call and there is no decode loop to duplicate here. It is run
// with n_batch lowered to PREFILL_CHUNK_TOKENS so that an interrupt keeps all the
// chunks already decoded.
//
// Interruption: the same is_interrupted flag as a completion (nativeInterrupt),
// checked between n_batch chunks and, on the CPU backend, between graph nodes.
// Sticky, like for a completion: only nativeResetInterrupt clears it, so the
// caller resets before its last cancellation check and any interrupt after that
// point holds, one landing before the first chunk included.
//
// TEN-92's invariant, restated for this entry point: embd must never be ahead
// of n_past when this returns, whatever the way out. Three ways out leave it
// ahead, none of them by anything nextToken() does wrong:
//   - decode_ret == 2 (aborted mid-graph): nextToken() advances neither n_past
//     nor embd, so embd still holds the whole prompt over a cache that holds
//     less, possibly nothing. Trimmed below. endCompletion() would not do it
//     (it skips n_past == 0), and the next loadPrompt() would take the common
//     prefix of an embd that over-declares the cache.
//   - a real decode failure: same shape.
//   - a C++ exception: the jni_guard fallback trims too.
// Trimming to n_past is the harmless direction (the next loadPrompt's
// seq_rm(n_past, -1) drops whatever undeclared cells remain), and it keeps
// every chunk that did complete: an interrupted warm-up leaves a usable prefix.
//
// Declines (returns 0, touches nothing, not even rewind()) when the prompt
// would not fit: loadPrompt() would truncate it or flag context_full and leave
// n_past at 0 over a populated cache, a state a warm-up has no business
// creating. Also declines encoder-decoder models (their prefill is a separate
// encode phase this does not model) and MTP speculation (nextToken() takes
// another path there).
//
// Returns n_past, the number of tokens now resident, which is also the count a
// following nativeSaveSession would write. -1 on failure.

// How many tokens one llama_decode() of a prefill covers (TEN-88). It is the
// abort granularity: an interrupt is only honoured between llama_decode()
// calls, or inside one by the CPU abort callback, and an abort *inside* a call
// rolls back the whole ubatch in flight (llama_decode erases its cells and
// returns 2, and nextToken() then leaves n_past where it was). With the
// default n_batch a reply shorter than one ubatch is a single graph, so an
// interrupted warm-up kept nothing: measured on device, 147 tokens, aborted
// after 22 s, all lost, and the next turn re-decoded them.
//
// nextToken() sizes each call as min(remaining, params.n_batch) and
// llama_decode() splits a call into ubatches of at most n_ubatch, so setting
// n_batch to this bounds the ubatch (128 <= n_ubatch, any n_ubatch worth
// having) and an interrupt costs at most this chunk. The price is throughput:
// smaller graphs amortise the weight reads over fewer tokens, which on a CPU
// is a few percent to low tens of percent against one 512-wide ubatch (to be
// measured on device, the warm-up is background work and a bounded interrupt
// cost is worth that).
static constexpr int32_t PREFILL_CHUNK_TOKENS = 128;

// Sets params.n_batch for the lifetime of the object and puts it back on every
// way out, the jni_guard fallback included (a C++ exception unwinds through
// the destructor): a normal completion must keep its own n_batch.
struct scoped_n_batch {
    rnllama::llama_rn_context* rnctx;
    int32_t saved;
    scoped_n_batch(rnllama::llama_rn_context* c, int32_t n)
        : rnctx(c), saved(c->params.n_batch) { c->params.n_batch = std::min(saved, n); }
    ~scoped_n_batch() { rnctx->params.n_batch = saved; }
};

// Sets comp->checkpoint_each_chunk for the lifetime of the object, same shape as scoped_n_batch.
// TEN-234: an interrupt lands mid-graph and llama_decode() cannot roll the aborted chunk back off
// a recurrent state (its seq_rm fails with n_rs_seq == 0, and the result is ignored), so the cache
// is no longer at n_past and the next loadPrompt() falls back to a snapshot. A snapshot per
// completed chunk makes that one at n_past: the decode resumes there instead of at the first
// message boundary (178 of 1970 tokens measured on LFM3). Only the newest chunk snapshot is kept
// (see nextToken()). Recurrent and hybrid models only.
struct scoped_checkpoint_each_chunk {
    rnllama::llama_rn_context_completion* comp;
    explicit scoped_checkpoint_each_chunk(rnllama::llama_rn_context_completion* c) : comp(c) {
        comp->checkpoint_each_chunk = true;
        comp->chunk_checkpoint_pos = -1;
    }
    ~scoped_checkpoint_each_chunk() {
        comp->checkpoint_each_chunk = false;
        comp->chunk_checkpoint_pos = -1;
    }
};

static jint prefill_impl(
        JNIEnv* env,
        jlong   h,
        jstring prompt)
{
    if (h == 0L) return -1;
    auto* rnctx = to_ctx(h);
    auto* comp = rnctx->completion;
    if (comp == nullptr || rnctx->ctx == nullptr) {
        LOGE("nativePrefill: completion context is null");
        return -1;
    }
    if (llama_model_has_encoder(rnctx->model) || comp->shouldUseMTP()) {
        LOGI("nativePrefill: declined, encoder-decoder / MTP model");
        return 0;
    }

    const std::string text = jstring_to_std(env, prompt);
    {
        // +1 for the BOS loadPrompt() may add on top of this count.
        const size_t n_tokens = rnctx->tokenize(text, {}).tokens.size();
        if (n_tokens + 1 >= static_cast<size_t>(rnctx->n_ctx)) {
            LOGI("nativePrefill: declined, %zu tokens do not fit n_ctx=%d", n_tokens, rnctx->n_ctx);
            return 0;
        }
    }

    rnctx->params.prompt = text;
    rnctx->params.n_predict = 0;  // read by nextToken(): decode the prompt, sample nothing
    comp->rewind();
    comp->input_ranges = input_ranges_for(rnctx, text);
    special_texts(rnctx);
    comp->loadPrompt({});  // logs "Input processed: n_past=..." like a completion does

    const size_t target = comp->embd.size();
    // Restored when this function is left, however it is left. See PREFILL_CHUNK_TOKENS.
    scoped_n_batch chunking(rnctx, PREFILL_CHUNK_TOKENS);
    // Pure attention and SWA-only models roll back in place (seq_rm), they keep today's path.
    const bool recurrent = llama_model_is_recurrent(rnctx->model) || llama_model_is_hybrid(rnctx->model);
    std::optional<scoped_checkpoint_each_chunk> snapshots;
    if (recurrent) snapshots.emplace(comp);
    llama_perf_context_reset(rnctx->ctx);
    // Already interrupted: not even one chunk. The abort callback would end it on the CPU
    // backend, but a GPU backend never consults it and would decode a whole chunk first.
    if (!comp->is_interrupted) comp->nextToken();
    comp->has_next_token = false;
    const bool complete = comp->n_past >= static_cast<llama_pos>(target);
    trim_embd_to_n_past(comp);

    log_perf("nativePrefill", rnctx);
    LOGI("nativePrefill: n_past=%d of %zu tokens (interrupted=%d)",
         comp->n_past, target, comp->is_interrupted ? 1 : 0);
    // An interrupt is an answer, not a failure: the prefix that did land stays.
    if (!complete && !comp->is_interrupted) return -1;
    return static_cast<jint>(comp->n_past);
}

extern "C" JNIEXPORT jint JNICALL
Java_com_tensai_llamakt_LlamaEngine_nativePrefill(
        JNIEnv* env,
        jobject /* thiz */,
        jlong   h,
        jstring prompt)
{
    return jni_guard("nativePrefill",
                     [&] { return prefill_impl(env, h, prompt); },
                     [&] {
                         if (h != 0L && to_ctx(h)->completion != nullptr) {
                             trim_embd_to_n_past(to_ctx(h)->completion);
                         }
                         return (jint) -1;
                     });
}

// ---------------------------------------------------------------------------
// nativeFormatChat
// ---------------------------------------------------------------------------
// Applies the model's built-in chat template (from GGUF metadata) to a JSON
// array of messages: [{"role":"user","content":"..."},...]
// Passing an empty chat_template string uses the template embedded in the GGUF.
// Returns the fully formatted prompt string ready for completion.

static jstring formatChat_impl(
        JNIEnv* env,
        jlong   h,
        jstring messagesJson,
        jboolean enableThinking,
        jstring toolsJson,
        jstring toolChoice,
        jboolean parallelToolCalls)
{
    if (h == 0L) return env->NewStringUTF("");
    auto* rnctx = to_ctx(h);

    std::string msgs = jstring_to_std(env, messagesJson);
    std::string tools = jstring_to_std(env, toolsJson);
    std::string tool_choice = jstring_to_std(env, toolChoice);

    // TEN-171: tools go through the jinja path only. A template that cannot render them (no
    // `tools` variable, no tool-call syntax) would silently drop them and the model would never
    // hear of them, so say so (tools_ignored) and render without. Same variant pick as
    // common_chat_templates_apply(): the tool_use template when the GGUF ships one.
    bool tools_ignored = false;
    if (!tools.empty()) {
        const bool has_tool_use = common_chat_templates_has_variant(rnctx->templates.get(), "tool_use");
        const auto caps = common_chat_templates_get_caps(rnctx->templates.get(), has_tool_use ? "tool_use" : "");
        if (!caps.supports_tools) {
            LOGI("nativeFormatChat: template does not support tools, rendering without");
            tools.clear();
            tool_choice.clear();
            tools_ignored = true;
        }
    }

    std::string formatted;
    std::vector<tensai_input::Range> ranges;
    try {
        // Jinja path: honors enable_thinking (Qwen3 & other thinking models
        // render an empty think block / no think prompt when disabled).
        // Empty chat_template → template stored in the GGUF (rnctx->templates).
        // add_generation_prompt = true appends the assistant prefix.
        //
        // reasoning_format is "auto", not "none": it is not just a post-hoc
        // display setting, it is baked into the parser generated here.
        // common_chat_templates_apply() → autoparser::build_parser() only wires
        // a reasoning rule when reasoning_format != NONE (see
        // chat-auto-parser-generator.cpp), so asking for "none" hands back a
        // parser that can only ever report everything — reasoning markers
        // included — as content. That was TEN-47: Gemma/gpt-oss channel
        // markers rendered raw in the chat.
        const common_chat_params params = rnctx->getFormattedChatWithJinja(
            msgs,
            /* chat_template     */ "",
            /* json_schema       */ "",
            /* tools             */ tools,
            /* parallel_tool_call*/ parallelToolCalls == JNI_TRUE,
            /* tool_choice       */ tool_choice,
            /* enable_thinking   */ enableThinking == JNI_TRUE,
            /* reasoning_format  */ "auto",  // "" throws (Unknown reasoning format)
            /* add_generation_prompt */ true,
            /* now_str           */ "",
            /* chat_template_kwargs */ {},
            /* force_pure_content*/ false
        );
        // The flat string, as rn-llama's own formatter does. The message parts holding
        // special-token text are recorded below and tokenized as text (TEN-218).
        formatted = params.prompt.str();
        {
            std::vector<std::pair<std::string, bool>> parts;
            parts.reserve(params.prompt.parts.size());
            for (const auto& part : params.prompt.parts) parts.emplace_back(part.text, part.is_input);
            ranges = tensai_input::dirty_ranges(parts, special_texts(rnctx));
        }

        chat_parse_state state;
        state.parsable          = true;
        state.tools_ignored     = tools_ignored;
        state.has_tools         = !tools.empty();
        state.format           = static_cast<int>(params.format);
        state.reasoning_format  = COMMON_REASONING_FORMAT_AUTO;
        state.generation_prompt = params.generation_prompt;
        state.parser            = params.parser.save();
        state.tool_grammar      = {params.grammar, params.grammar_lazy, params.grammar_triggers};
        // TEN-85: only meaningful when the template actually reasons — the
        // tags are left over from a previous variant otherwise, and a budget
        // built on them would arm against markers this prompt can't produce.
        if (params.supports_thinking) {
            state.thinking_start_tag = params.thinking_start_tag;
            state.thinking_end_tags  = params.thinking_end_tags;
        }
        // state.prompt is filled in below, from the round-tripped string.
        const size_t state_parser_size = state.parser.size();
        chat_state_put(rnctx, std::move(state));

        // Own try: common_chat_format_name() throws on a format it doesn't
        // know, and a llama.cpp bump adding one must not make a *log line* the
        // thing that silently drops every chat onto the legacy template path.
        const char* format_name = "unknown";
        try {
            format_name = common_chat_format_name(params.format);
        } catch (const std::exception&) { /* keep "unknown" */ }
        LOGI("nativeFormatChat: chat format=%s, parser=%zu bytes, generation_prompt=%zu chars, thinking=%d start='%s' end='%s'",
             format_name, state_parser_size, params.generation_prompt.size(),
             params.supports_thinking, params.thinking_start_tag.c_str(),
             params.thinking_end_tags.empty() ? "" : params.thinking_end_tags.front().c_str());
    } catch (const std::exception& e) {
        // Some templates fail under jinja — fall back to the legacy path
        // (no thinking control there).
        // That renderer does not mark the message parts: no ranges (TEN-218 does not cover it).
        ranges.clear();
        if (!tools.empty()) {
            LOGE("nativeFormatChat: tools rendering failed, tools dropped (legacy renderer has none): %s", loggable_what(e).c_str());
        }
        LOGE("nativeFormatChat: jinja failed (%s), falling back to legacy", loggable_what(e).c_str());
        // No common_chat_params on that path, so nothing to parse the reply
        // with: drop any state a previous call left behind rather than apply a
        // stale parser to this prompt's output.
        chat_state_erase(rnctx);
        if (!tools.empty() || tools_ignored) {
            // The legacy renderer has no tools: say so. Not parsable, so nothing is parsed.
            chat_parse_state legacy;
            legacy.tools_ignored = true;
            chat_state_put(rnctx, std::move(legacy));
        }
        try {
            // Empty template → rnctx->templates, which was built at load from
            // params.chat_template, so a forced template (TEN-159) is kept here too.
            formatted = rnctx->getFormattedChat(msgs, "");
        } catch (const std::exception& e2) {
            LOGE("nativeFormatChat: exception: %s", loggable_what(e2).c_str());
            return env->NewStringUTF("");
        }
    }

    LOGI("nativeFormatChat: formatted %zu chars (thinking=%d, input ranges=%zu)", formatted.size(), enableThinking,
         ranges.size());

    jstring jformatted = std_to_jstring(env, formatted);
    // Record the prompt as nativeCompletion will actually see it, not as it was
    // built here: the equality check that gates chat parsing compares against
    // the string Kotlin hands back, after std_to_jstring + jstring_to_std. For
    // valid UTF-8 (emoji included) that round-trip is the identity (TEN-70), so
    // this is `formatted` byte for byte. It is kept anyway because template
    // output is not guaranteed to be valid UTF-8 (a GGUF-supplied template can
    // emit anything): each ill-formed subpart comes back as U+FFFD, and storing
    // the round-tripped string keeps the check true for that prompt instead of
    // silently disabling the reasoning split.
    std::string round_tripped = jstring_to_std(env, jformatted);
    // The ranges are byte offsets into `formatted`, which only a template emitting ill-formed UTF-8
    // changes on the way (message text is well-formed, lone surrogates already became U+FFFD). Then
    // they cannot be mapped: all of it as text, a broken turn rather than a forged one. Recorded
    // either way, so that a stale entry never answers for this prompt.
    if (round_tripped != formatted && !ranges.empty()) ranges = {{0, round_tripped.size()}};
    input_ranges_put(rnctx, round_tripped, std::move(ranges));
    chat_state_set_prompt(rnctx, std::move(round_tripped));
    return jformatted;
}

extern "C" JNIEXPORT jstring JNICALL
Java_com_tensai_llamakt_LlamaEngine_nativeFormatChat(
        JNIEnv* env,
        jobject /* thiz */,
        jlong   h,
        jstring messagesJson,
        jboolean enableThinking,
        jstring toolsJson,
        jstring toolChoice,
        jboolean parallelToolCalls)
{
    // The two template paths above already catch std::exception, so this only
    // covers what they can't: a throw from chat_state_put/std_to_jstring after
    // them, or something that isn't a std::exception. "" is the empty prompt
    // the h == 0 and legacy-fallback-failed paths return.
    return jni_guard("nativeFormatChat",
                     [&] { return formatChat_impl(env, h, messagesJson, enableThinking, toolsJson, toolChoice, parallelToolCalls); },
                     [&] { return env->NewStringUTF(""); });
}

// ---------------------------------------------------------------------------
// nativeTokenize
// ---------------------------------------------------------------------------

static jintArray tokenize_impl(
        JNIEnv* env,
        jlong   h,
        jstring text)
{
    if (h == 0L) return env->NewIntArray(0);
    auto* rnctx = to_ctx(h);

    std::string txt = jstring_to_std(env, text);
    // No media: plain text tokenisation. A formatted prompt with input ranges counts as
    // loadPrompt() will tokenize it (TEN-218), still without BOS.
    const auto ranges = input_ranges_for(rnctx, txt);
    const llama_vocab* vocab = llama_model_get_vocab(rnctx->model);
    const std::vector<llama_token> tokens = ranges.empty()
        ? rnctx->tokenize(txt, {}).tokens
        : tensai_input::tokenize(txt, ranges, special_texts(rnctx), [&](const std::string& piece, bool parse_special) {
              return common_tokenize(vocab, piece, false, parse_special);
          });

    jintArray arr = env->NewIntArray(static_cast<jsize>(tokens.size()));
    if (arr == nullptr) return env->NewIntArray(0);

    // llama_token is int32_t — safe to reinterpret as jint
    env->SetIntArrayRegion(arr, 0, static_cast<jsize>(tokens.size()),
                           reinterpret_cast<const jint*>(tokens.data()));
    return arr;
}

extern "C" JNIEXPORT jintArray JNICALL
Java_com_tensai_llamakt_LlamaEngine_nativeTokenize(
        JNIEnv* env,
        jobject /* thiz */,
        jlong   h,
        jstring text)
{
    // Kotlin declares this IntArray, not IntArray? — an empty array, the same
    // answer the h == 0 path gives, rather than a null the caller can't hold.
    return jni_guard("nativeTokenize",
                     [&] { return tokenize_impl(env, h, text); },
                     [&] { return env->NewIntArray(0); });
}

// ---------------------------------------------------------------------------
// nativeHasInputRanges (TEN-218)
// ---------------------------------------------------------------------------
// True when `text`, a formatted prompt or the start of one, has message text holding special-token
// text that loadPrompt() tokenizes as text. The prefix cache keys its files on the text alone, so
// such a prefix must neither be saved nor restored: the same bytes from a genuine template would
// get the genuine control tokens back from the file.

extern "C" JNIEXPORT jboolean JNICALL
Java_com_tensai_llamakt_LlamaEngine_nativeHasInputRanges(
        JNIEnv* env,
        jobject /* thiz */,
        jlong   h,
        jstring text)
{
    // On a throw, true: the caller then stays off the cache, the safe side.
    return jni_guard("nativeHasInputRanges",
                     [&] {
                         if (h == 0L) return (jboolean) JNI_FALSE;
                         const bool has = !input_ranges_for(to_ctx(h), jstring_to_std(env, text)).empty();
                         return has ? (jboolean) JNI_TRUE : (jboolean) JNI_FALSE;
                     },
                     [&] { return (jboolean) JNI_TRUE; });
}

// ---------------------------------------------------------------------------
// nativePerf
// ---------------------------------------------------------------------------
// llama.cpp's own timing of the last completion or prefill, what log_perf()
// prints: { n_p_eval, t_p_eval_ms, n_eval, t_eval_ms }. Reset when the next
// one begins, so read it right after the call. llama.cpp reports the counts as
// at least 1; a time of 0 means nothing was measured. Empty without a context.

extern "C" JNIEXPORT jdoubleArray JNICALL
Java_com_tensai_llamakt_LlamaEngine_nativePerf(
        JNIEnv* env,
        jobject /* thiz */,
        jlong   h)
{
    return jni_guard("nativePerf",
                     [&] {
                         auto* rnctx = h == 0L ? nullptr : to_ctx(h);
                         if (rnctx == nullptr || rnctx->ctx == nullptr) return env->NewDoubleArray(0);
                         const llama_perf_context_data d = llama_perf_context(rnctx->ctx);
                         const jdouble values[4] = { static_cast<jdouble>(d.n_p_eval), d.t_p_eval_ms,
                                                     static_cast<jdouble>(d.n_eval), d.t_eval_ms };
                         jdoubleArray arr = env->NewDoubleArray(4);
                         if (arr != nullptr) env->SetDoubleArrayRegion(arr, 0, 4, values);
                         return arr;
                     },
                     [&] { return env->NewDoubleArray(0); });
}

// ---------------------------------------------------------------------------
// nativeKvCacheUsedCells
// ---------------------------------------------------------------------------
// llama.cpp b9769 does not expose llama_kv_self_used_cells() in the public
// C API. Strategy: read completion->n_past which tracks how many tokens have
// been evaluated into the KV cache for sequence 0. This is accurate for the
// single-sequence use case targeted by this bridge.
// Fallback: llama_memory_seq_pos_max(mem, 0) + 1 via public memory API.

extern "C" JNIEXPORT jint JNICALL
Java_com_tensai_llamakt_LlamaEngine_nativeKvCacheUsedCells(
        JNIEnv* /* env */,
        jobject /* thiz */,
        jlong h)
{
    if (h == 0L) return 0;
    auto* rnctx = to_ctx(h);

    if (rnctx->completion != nullptr) {
        return static_cast<jint>(rnctx->completion->n_past);
    }

    // Fallback via public memory API
    if (rnctx->ctx != nullptr) {
        auto* mem = llama_get_memory(rnctx->ctx);
        if (mem != nullptr) {
            llama_pos pos = llama_memory_seq_pos_max(mem, 0);
            if (pos >= 0) return static_cast<jint>(pos + 1);
        }
    }
    return 0;
}

// ---------------------------------------------------------------------------
// nativeInterrupt
// ---------------------------------------------------------------------------

extern "C" JNIEXPORT void JNICALL
Java_com_tensai_llamakt_LlamaEngine_nativeInterrupt(
        JNIEnv* /* env */,
        jobject /* thiz */,
        jlong h)
{
    if (h == 0L) return;
    auto* rnctx = to_ctx(h);
    if (rnctx->completion != nullptr) {
        rnctx->completion->is_interrupted.store(true, std::memory_order_release);
        LOGI("nativeInterrupt: is_interrupted set");
    }
}

// ---------------------------------------------------------------------------
// nativeResetInterrupt
// ---------------------------------------------------------------------------
// The only thing that clears is_interrupted. rewind() used to, on entry to every
// completion and prefill, after the JNI call had started: an interrupt landing
// between the caller's last cancellation check and that rewind() was erased, and
// the decode ran to EOS or n_predict with nobody reading it. The caller resets
// first, then checks for cancellation, then decodes, so an interrupt after the
// check always holds. Called from the engine thread, between two decodes.

extern "C" JNIEXPORT void JNICALL
Java_com_tensai_llamakt_LlamaEngine_nativeResetInterrupt(
        JNIEnv* /* env */,
        jobject /* thiz */,
        jlong h)
{
    if (h == 0L) return;
    auto* rnctx = to_ctx(h);
    if (rnctx->completion != nullptr
        && rnctx->completion->is_interrupted.exchange(false, std::memory_order_acq_rel)) {
        LOGI("nativeResetInterrupt: cleared a pending interrupt");
    }
}

// ---------------------------------------------------------------------------
// nativeSaveSession
// ---------------------------------------------------------------------------
// Wraps llama_state_seq_save_file (b9769 public API), seq 0 only: the file holds
// the KV cells of the one sequence we use, not the logits/embeddings of the last
// batch that llama_state_save_file would add (~1.45 MB of dead weight, and a
// restore never samples from them, see nativeLoadSession).
// rn-llama has no dedicated saveSession() — we call llama.cpp directly on
// rnctx->ctx. Token list = completion->embd, clamped to completion->n_past so
// the file never claims more tokens than the KV cache it ships with actually
// holds (TEN-92, see the block in the body).
// Returns token count saved, or -1 on failure.

static jint saveSession_impl(
        JNIEnv* env,
        jlong   h,
        jstring path)
{
    if (h == 0L) return -1;
    auto* rnctx = to_ctx(h);
    if (rnctx->ctx == nullptr) return -1;

    std::string spath = jstring_to_std(env, path);

    const std::vector<llama_token>* embd =
        (rnctx->completion != nullptr) ? &rnctx->completion->embd : nullptr;

    // -----------------------------------------------------------------
    // Clamp the token list to what the KV cache actually holds (TEN-92)
    // -----------------------------------------------------------------
    // embd is the token *list*; n_past is how many of them were decoded into
    // the cache. llama_state_seq_save_file() writes both the cache and the count
    // it is handed, and never confronts the two — so whatever is passed here
    // is what the file claims, true or not.
    //
    // They diverge, in rn-completion.cpp's nextToken():
    //   ended by EOS         — no gap, it returns before the embd.push_back()
    //   ended by a stop word
    //   or by n_predict      — one token: the last one is sampled and pushed,
    //                          and generation stops before it is ever decoded
    //   aborted mid-graph    — everything left to decode, up to a whole prompt
    //     (decode_ret == 2)    on a cancelled prefill. Since TEN-114 nextToken()
    //                          trims embd to n_past on that branch (and on a
    //                          decode error), and completion_impl() trims at
    //                          the end of every completion, so this clamp is now
    //                          a safety net rather than the only guard
    //
    // Saving the larger number is what corrupts the restore. nativeLoadSession
    // sets n_past = N from the file while the cache holds N-1 cells; the next
    // prefill's find_common_prefix_length() answers N, so
    // llama_memory_seq_rm(kv, 0, N, -1) removes nothing, and
    // llama_batch_get_one() carries no explicit positions — they are derived
    // from seq_pos_max + 1, which is N-1. embd[N-1] drops out of the model's
    // view and everything after it shifts by one. No error, no log, and it
    // compounds with every save.
    //
    // min(), not n_past outright, and not a fix in rn-completion.cpp: that
    // file is vendored, and n_past is the honest floor in all three cases
    // anyway. The decode_ret == 2 comment there says n_past "matches or
    // undershoots what's actually committed", so clamping can leave real cells
    // undeclared — which is the harmless direction, because the next prefill's
    // seq_rm(0, n_past, -1) drops exactly those. Over-declaring is the one that
    // cannot be recovered from.
    size_t n_tokens = embd ? embd->size() : 0;
    if (embd != nullptr) {
        const size_t n_cached = static_cast<size_t>(rnctx->completion->n_past);
        if (n_cached < n_tokens) {
            LOGI("nativeSaveSession: %zu tokens sampled but %zu decoded — saving %zu",
                 n_tokens, n_cached, n_cached);
            n_tokens = n_cached;
        } else if (n_cached > n_tokens) {
            if (rnctx->completion->shouldUseMTP()) {
                // MTP speculation advances n_past (= spec_n_past) over the
                // accepted tokens but keeps embd prompt-only, by design. The
                // file then describes the prompt; the extra cells are dropped
                // by the next loadPrompt() seq_rm(n_past, -1). Not a defect.
            } else {
            // Never observed and no path in rn-completion.cpp produces it:
            // loadPrompt() derives n_past from a prefix of embd, the context
            // shift drops the same count from both, and nativeLoadSession sets
            // them equal. If this fires, the cache is ahead of the token list
            // and the file cannot describe it — a defect of its own, not this
            // one. Saving embd->size() is the conservative read either way.
            LOGE("nativeSaveSession: n_past=%zu exceeds embd=%zu — token list is "
                 "behind the KV cache, saving %zu", n_cached, n_tokens, n_tokens);
            }
        }
    }

    const llama_token* tokens = (n_tokens > 0) ? embd->data() : nullptr;

    // Returns the number of bytes written, 0 on failure.
    const size_t n_written =
        llama_state_seq_save_file(rnctx->ctx, spath.c_str(), /*seq_id=*/0, tokens, n_tokens);
    if (n_written == 0) {
        LOGE("nativeSaveSession: llama_state_seq_save_file failed, path=%s", spath.c_str());
        return -1;
    }
    LOGI("nativeSaveSession: saved %zu tokens to %s", n_tokens, spath.c_str());
    return static_cast<jint>(n_tokens);
}

extern "C" JNIEXPORT jint JNICALL
Java_com_tensai_llamakt_LlamaEngine_nativeSaveSession(
        JNIEnv* env,
        jobject /* thiz */,
        jlong   h,
        jstring path)
{
    // -1 is this call's documented failure value; a session that couldn't be
    // saved is refused, not silently reported as empty.
    return jni_guard("nativeSaveSession",
                     [&] { return saveSession_impl(env, h, path); },
                     [] { return (jint) -1; });
}

// ---------------------------------------------------------------------------
// nativeLoadSession
// ---------------------------------------------------------------------------
// Wraps llama_state_seq_load_file (b9769 public API), seq 0 only.
// Files carry no logits, so after a restore nothing may sample before a decode:
// rn-completion's loadPrompt() backs n_past off by one when the prompt equals the
// cached tokens, and nextToken() decodes while n_past < embd.size() before it
// ever calls the sampler, so the last token is always re-decoded first.
// Returns token count loaded, or -1 on failure.

// Forces the one state that is always consistent after a restore that did not
// finish: empty KV cache, empty embd, so the next prefill is a full one. See
// the long comment at its call site below for why a half-restored cache is
// worse than no cache at all.
static void reset_after_failed_session_load(rnllama::llama_rn_context* rnctx) {
    if (rnctx->completion != nullptr) {
        rnctx->completion->embd.clear();
        rnctx->completion->n_past = 0;
    }
    auto* mem = llama_get_memory(rnctx->ctx);
    if (mem != nullptr) {
        llama_memory_clear(mem, false);
    }
}

static jint loadSession_impl(
        JNIEnv* env,
        jlong   h,
        jstring path)
{
    if (h == 0L) return -1;
    auto* rnctx = to_ctx(h);
    if (rnctx->ctx == nullptr) return -1;

    std::string spath = jstring_to_std(env, path);

    // Allocate buffer sized to full context window
    uint32_t n_ctx = static_cast<uint32_t>(rnctx->n_ctx > 0 ? rnctx->n_ctx : 4096);
    std::vector<llama_token> tokens_out(n_ctx);
    size_t n_token_count = 0;

    // Empty seq 0 before reading. llama_kv_cache::state_read() skips a stream
    // whose cell_count is 0 without ever reaching state_read_meta()'s
    // seq_rm(dest, -1, -1), so a file saved from an empty cache would "succeed"
    // and leave the previous conversation's cells in place under a token list
    // that says otherwise. Other paths already seq_rm inside the load; this
    // makes it unconditional. Only seq 0 is touched, which is all the seq load
    // ever writes. seq_rm can refuse on some recurrent/hybrid setups, then fall
    // back to a full clear.
    if (auto* mem = llama_get_memory(rnctx->ctx); mem != nullptr) {
        if (!llama_memory_seq_rm(mem, 0, -1, -1)) {
            llama_memory_clear(mem, false);
        }
    }

    const size_t n_read = llama_state_seq_load_file(
        rnctx->ctx,
        spath.c_str(),
        /*dest_seq_id=*/0,
        tokens_out.data(),
        tokens_out.size(),
        &n_token_count
    );

    if (n_read == 0) {
        // The seq load returns 0 on every failure: wrong magic/version (this
        // is how old llama_state_save_file files, GGSN, are refused: only
        // GGSQ v4 passes, so GGSQ v2 files saved before llama.cpp b11960 land
        // here too), a truncated file (llama_file throws, caught inside
        // the API), token count over capacity, n_stream mismatch, bad cell
        // data. Where it fails matters for what is left in the cache:
        //   - before state_read_meta (header checks, n_stream mismatch): the
        //     cache was not touched by the load, but our own seq_rm above
        //     already emptied seq 0
        //   - inside it or state_read_data: llama_kv_cache::state_read() and
        //     llama_memory_recurrent::state_read() seq_rm(0, -1, -1) then
        //     throw, so seq 0 is empty again, never half-populated
        // So the cache itself is clean either way; what is stale is embd /
        // n_past, which still describe the previous conversation. The next
        // prefill would trust find_common_prefix_length() over cells that no
        // longer exist: silently wrong attention, no crash, no log. Force the
        // one consistent state: empty cache, empty embd, so the next prefill
        // is a full one, the fallback SessionRepository.restore expects.
        //
        // clear rather than seq_rm: also covers cells of any other sequence
        // and models where seq_rm can report failure. data=false clears
        // metadata only, the data buffers are unreachable once no cell refers
        // to them (same choice rn-completion makes on its own fallback).
        reset_after_failed_session_load(rnctx);

        LOGE("nativeLoadSession: llama_state_seq_load_file failed, path=%s "
             "(KV cache and completion state reset, next prefill will be full)",
             spath.c_str());
        return -1;
    }

    // Sync completion context so nativeKvCacheUsedCells stays accurate
    if (rnctx->completion != nullptr) {
        tokens_out.resize(n_token_count);
        rnctx->completion->embd  = std::move(tokens_out);
        rnctx->completion->n_past = static_cast<llama_pos>(n_token_count);
    }

    LOGI("nativeLoadSession: loaded %zu tokens from %s", n_token_count, spath.c_str());
    return static_cast<jint>(n_token_count);
}

extern "C" JNIEXPORT jint JNICALL
Java_com_tensai_llamakt_LlamaEngine_nativeLoadSession(
        JNIEnv* env,
        jobject /* thiz */,
        jlong   h,
        jstring path)
{
    // A throw out of the seq load (or the clear before it) can leave
    // stale embd/n_past, which the failure branch exists to clean up. Same reset
    // here, or the next prefill would trust cells that describe a conversation
    // nobody is having.
    return jni_guard("nativeLoadSession",
                     [&] { return loadSession_impl(env, h, path); },
                     [&] {
                         if (h != 0L) {
                             auto* rnctx = to_ctx(h);
                             if (rnctx->ctx != nullptr) reset_after_failed_session_load(rnctx);
                         }
                         return (jint) -1;
                     });
}

// ---------------------------------------------------------------------------
// nativeChatResult (TEN-171)
// ---------------------------------------------------------------------------
// JSON the Kotlin side reads as ChatResult:
//   {"tools_ignored":bool, "has_result":bool, "tool_parse_failed":bool,
//    "content":"...", "reasoning_content":"...",
//    "tool_calls":[{"id":"...","name":"...","arguments":"<json string>"}]}
// tools_ignored is known right after nativeFormatChat(); the rest only once a completion on
// that prompt has finished (has_result). The parsed fields are the final, non-partial parse,
// or, when the parser rejected the reply, the raw text with tool_parse_failed set.
// `arguments` stays a string, exactly as the model's parser produced it.

static jstring chatResult_impl(JNIEnv* env, jlong h)
{
    nlohmann::json out = {
        {"tools_ignored", false}, {"has_result", false}, {"tool_parse_failed", false}, {"truncated", false},
        {"content", ""}, {"reasoning_content", ""}, {"tool_calls", nlohmann::json::array()},
    };
    if (h != 0L) {
        const chat_parse_state s = chat_state_get(to_ctx(h));
        out["tools_ignored"]     = s.tools_ignored;
        out["has_result"]        = s.has_result;
        out["tool_parse_failed"] = s.tool_parse_failed;
        out["truncated"]         = s.truncated;
        out["content"]           = s.result_content;
        out["reasoning_content"] = s.result_reasoning;
        for (const auto& tc : s.result_tool_calls) {
            out["tool_calls"].push_back({{"id", tc.id}, {"name", tc.name}, {"arguments", tc.arguments}});
        }
    }
    // error_handler_t::replace: model output is not guaranteed to be valid UTF-8 and the
    // default handler throws on it.
    return std_to_jstring(env, out.dump(-1, ' ', false, nlohmann::json::error_handler_t::replace));
}

extern "C" JNIEXPORT jstring JNICALL
Java_com_tensai_llamakt_LlamaEngine_nativeChatResult(
        JNIEnv* env,
        jobject /* thiz */,
        jlong   h)
{
    return jni_guard("nativeChatResult",
                     [&] { return chatResult_impl(env, h); },
                     [&] { return env->NewStringUTF("{}"); });
}
