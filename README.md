<p align="center">
  <img src="https://raw.githubusercontent.com/tensai-app/.github/main/profile/tensai-mark.png" width="80" alt="tensai">
</p>

<h1 align="center">llama.kt</h1>

<p align="center">
  <a href="https://github.com/tensai-app/llama.kt/actions/workflows/ci.yml"><img src="https://github.com/tensai-app/llama.kt/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <a href="LICENSE"><img src="https://img.shields.io/github/license/tensai-app/llama.kt?label=license" alt="License"></a>
  <a href="https://github.com/ggml-org/llama.cpp/releases/tag/b11960"><img src="https://img.shields.io/badge/llama.cpp-b11960-7c5cff" alt="llama.cpp b11960"></a>
  <img src="https://img.shields.io/badge/android-10%2B-3ddc84" alt="Android 10+">
  <img src="https://img.shields.io/badge/abi-arm64--v8a-555" alt="arm64-v8a">
  <a href="https://hub.xerj.org/contributors/hokanosekai"><img src="https://hub.xerj.org/contributors/hokanosekai/badge.svg" alt="XERJ Corpus Hub contributor"></a>
</p>

<p align="center"><b>Kotlin/Android JNI binding for llama.cpp.</b><br>Load any GGUF model and run inference on the phone. No server, no cloud.</p>

<p align="center">
  <a href="https://tensai.page/llama-kt/">Overview</a> |
  <a href="https://github.com/tensai-app/tensai">tensai app</a> |
  <a href="https://tensai.page">tensai.page</a> |
  <a href="https://github.com/ggml-org/llama.cpp">llama.cpp</a>
</p>

---

Kotlin/Android JNI binding for [llama.cpp](https://github.com/ggml-org/llama.cpp). Loads any GGUF model and runs inference on-device, with no server and no cloud. The native C++ engine is extracted from [llama.rn](https://github.com/mybigday/llama.rn) (React Native binding), stripped of the RN layer and re-exposed through a plain Kotlin API.

Built as the inference layer for [tensai](https://github.com/tensai-app/tensai) (open-source Android app, [tensai.page](https://tensai.page)), but usable standalone. Overview, measurements and patch status: [tensai.page/llama-kt](https://tensai.page/llama-kt/).

## Status

Working. Validated on-device (OPPO / MediaTek Dimensity 900, arm64): loads a GGUF, applies the model's chat template, streams tokens, stops on EOS. ~20 tok/s CPU on Qwen2.5-0.5B (q4_K_M).

| Backend | Status |
|---|---|
| CPU (arm64, `armv8.2-a+dotprod`) | ✅ works everywhere |
| OpenCL (Adreno 700+, Snapdragon) | ✅ compiled in — untested on Adreno hardware yet |
| Vulkan (Mali, Xclipse, any Vulkan 1.2+ GPU) | ✅ works — validated on Mali-G68 (Dimensity 900), includes a local UMA fix (see below) |
| CPU per-feature dispatch (i8mm/SVE on capable cores) | ⏳ planned — currently a single conservative variant |

Multimodal (vision via `mtmd`) is vendored but not yet wired through the Kotlin API.

**Vulkan UMA fix.** Mobile drivers (Mali, Adreno, CIX) report `maxComputeWorkGroupCount = UINT32_MAX`, which overflows a 32-bit `CEIL_DIV` in `ggml_vk_matmul` and under-requests descriptor sets — batched matmuls (Gemma 3n and others) then abort at model load ([upstream #23057](https://github.com/ggml-org/llama.cpp/issues/23057)). The overflow-safe `CEIL_DIV` was first carried here as a local patch, validated on Mali-G68, and landed upstream as [#25245](https://github.com/ggml-org/llama.cpp/pull/25245); the pinned llama.cpp includes it, so no local patch is needed any more.

**CPU threads.** `load()` defaults to pinning inference threads to the big cores (detected via `cpuinfo_max_freq`). On big.LITTLE SoCs this measured up to 6× faster than llama.cpp's auto-detect, which lets efficiency cores drag the pool down.

## Measured performance

OPPO CPH2251 — MediaTek Dimensity 900 (2×A78@2.4GHz + 6×A55@2.0GHz, Mali-G68 MC4, LPDDR4X), Android 13. nCtx 4096, temp 0, ~20-token prompt, CPU = 2 big-core threads (lib default), llama.cpp b9769 + the UMA fix. pp = prompt processing, tg = generation, both tok/s.

| Model | Quant | Backend | pp | tg |
|---|---|---|---|---|
| Qwen2.5-0.5B-Instruct | Q4_K_M | **CPU** | 29.5 | **15.0** |
| | | Vulkan | 7.0 | 9.0 |
| Gemma-3-1B-it | Q4_K_M | **CPU** | 10.9 | **6.0** |
| | | Vulkan | 3.7 | 5.4 |
| Qwen3-1.7B (thinking) | Q4_K_M | **CPU** | 8.6 | **5.9** |
| | | Vulkan | 2.1 | 4.2 |
| Llama-3.2-3B-Instruct | Q4_K_M | **CPU** | 6.0 | **3.9** |
| | | Vulkan | 1.2 | 2.9 |
| Phi-4-mini (3.8B) | Q4_K_M | CPU | 3.9 | 1.7 |
| | | **Vulkan** | 0.8 | **2.3** |
| Gemma-3n-E2B-it | Q4_K_M | CPU | 1.9 | 1.1 |
| | Q4_K_M | Vulkan | 1.8 | 1.9 |
| | Q4_0 | **Vulkan + KV q8_0** | 1.8 | **2.1** |
| Gemma-4-E2B-it | Q4_K_M | CPU | — | unusable (>420s) |
| | Q4_K_M | **Vulkan** | 1.7 | **2.1** |
| Qwen2.5-7B-Instruct | Q4_K_M | CPU | 1.4 | 0.2 |

What the numbers say for this device class (UMA, no GPU matrix cores):

- **Dense models run fastest on the big CPU cores.** The Vulkan backend loses on both prefill and decode — Mali has no cooperative-matrix path, so the GPU is bandwidth-bound through generic shaders.
- **Gemma 3n and Gemma 4 are the exception**: their llama.cpp CPU path is disproportionately slow (per-layer embeddings — Gemma 4 E2B is outright unusable on CPU), so full GPU offload wins. Prefill stays ~1.8 tok/s on every backend — a structural upstream limitation of the PLE graph path, not a tuning problem. Output verified coherent on both generations.
- **Partial GPU offload always loses** on UMA: every tested split (8/16/24 of 30 layers) was slower than either full CPU or full GPU, because graph-split synchronization costs more than the shared-memory GPU brings.
- **The CPU rule has exceptions** — Phi-4-mini runs better on the GPU (2.3 vs 1.7), like Gemma 3n. Backend choice needs a per-architecture table, not a blanket rule.
- **The practical size ceiling is memory pressure, not OOM — and it is backend-dependent.** A 7B Q4 (4.4GB) on CPU loads and survives but decodes at 0.2 tok/s: mmap'd weights are file-backed and evictable, so the kernel thrashes instead of killing. The same model on Vulkan gets hard-killed at load: weights are copied into Vulkan buffers (anonymous, unevictable, same physical RAM on UMA), and nothing can be reclaimed. On 8GB-class devices, ~4B quantized is the usable ceiling, and the GPU ceiling is stricter than the CPU one.
- **KV cache q8_0** helps decode on the bandwidth-bound GPU for Gemma (+7%), costs ~13% on CPU, and is neutral-to-negative elsewhere. It requires flash attention (quantized V cache), so never combine it with `flashAttn = "off"`.

**Reference point — Google AI Edge Gallery** (LiteRT-LM, same device, same prompt, Gemma 3n E2B-it, runtime-selected CPU): ~2.4–3.0 tok/s estimated from the on-screen timer and word counts (the app does not report tok/s; timer includes prefill, token counts estimated, int4 LiteRT quant vs our Q4). Google's vertical stack for its own model family runs ~1.3× our best GGUF config on this hardware — the price of running arbitrary GGUFs instead of one compiled model format.

## Requirements

- Android NDK r27+, `arm64-v8a` (only ABI targeted)
- `minSdk 29` (Android 10 — the whole point is on-device; older ABIs untargeted)
- JDK 21, Android SDK platform 35

## Install (git submodule)

```bash
git submodule add https://github.com/tensai-app/llama.kt libs/llama.kt
git -C libs/llama.kt submodule update --init --recursive
bash libs/llama.kt/scripts/bootstrap.sh        # vendors llama.cpp sources (required before first build)
```

`settings.gradle.kts`:
```kotlin
include(":llama-kt")
project(":llama-kt").projectDir = file("libs/llama.kt/llama-kt")
```

`build.gradle.kts`:
```kotlin
dependencies { implementation(project(":llama-kt")) }
```

(Maven Central publishing may come later; submodule is the supported path for now.)

## Quick start

```kotlin
import com.tensai.llamakt.*

val engine = LlamaEngine()
engine.load(path = "/path/to/model.gguf", nGpuLayers = 0, nCtx = 4096)

val messages = listOf(ChatMessage("user", "Who are you?"))
engine.chat(messages).collect { token -> print(token) }   // streams, stops on EOS

engine.free()
```

`chat()` applies the model's built-in chat template (read from the GGUF), so it works with any instruct model without hardcoding a format.

## API

```kotlin
class LlamaEngine {
    // nThreads: 0 = pin to big cores (default), -1 = llama.cpp auto, >0 = explicit
    // onProgress: loading progress 0.0-1.0, return false to abort the load
    // kvCacheType: null = f16, "q8_0" halves KV memory (~13% decode cost measured)
    // flashAttn: null = auto, "on", "off" (never "off" with a quantized KV cache)
    fun load(path: String, nGpuLayers: Int = 0, nCtx: Int = 4096, nThreads: Int = 0,
             onProgress: LoadProgressCallback? = null, kvCacheType: String? = null,
             flashAttn: String? = null)
    // chatParseCallback (optional, best-effort): reply already split into answer/reasoning by
    // llama.cpp's own chat parser — only fires when `prompt` came from formatChat() below
    // Returns tokens sampled — compare against params.nPredict to tell a finished reply from a
    // truncated one. Not the number of TokenCallback calls: tokens are held back mid-UTF-8.
    fun completion(prompt: String, params: SamplingParams = SamplingParams(), callback: TokenCallback,
                   chatParseCallback: ChatParseCallback? = null): Int
    // enableThinking=false renders thinking models (Qwen3…) with reasoning disabled:
    // measured 512 tokens / 106s -> 18 tokens / 7s on the same arithmetic prompt
    // Also records the chat format + parser llama.cpp derived from the template, for the above.
    fun formatChat(messages: List<ChatMessage>, enableThinking: Boolean = true): String
    fun tokenize(text: String): IntArray
    fun kvUsed(): Int                 // KV cache cells used = context budget
    fun interrupt()                   // cancels an in-flight generation (incl. prefill); sticky
    fun resetInterrupt()              // clears it: call before every direct completion()/prefill()
    fun saveSession(path: String): Int
    fun loadSession(path: String): Int
    fun availableBackends(): List<BackendInfo>   // static device enumeration
    fun activeBackend(): String                  // backend actually used by the loaded model
    fun free()

    companion object {
        fun detectBigCoreCount(): Int  // cores with cpuinfo_max_freq >= 85% of the fastest
        fun readMetadata(path: String): GgufMetadata?  // header only — milliseconds, no load
    }
}

// GGUF header inspection without loading the weights: architecture, quant,
// real parameter count (summed from tensor infos), trained context length,
// vocab size, file size. Feed this to an import screen / compatibility check.
data class GgufMetadata(
    val architecture: String, val name: String,
    val fileType: Int, val quantLabel: String,
    val contextLength: Long, val embeddingLength: Long, val blockCount: Long,
    val paramCount: Long, val vocabSize: Long, val fileSizeBytes: Long,
    val supportsThinking: Boolean,  // detected from the chat template markers
    val chatTemplate: String,       // raw Jinja chat template, "" when absent
    val hasToolUseTemplate: Boolean, // separate tokenizer.chat_template.tool_use present
)

fun interface LoadProgressCallback { fun onProgress(progress: Float): Boolean }

data class SamplingParams(
    val nPredict: Int = 512,       // hard cap on generated tokens
    val temperature: Float = 0.8f, // 0 = greedy/deterministic
    val topK: Int = 40,            // 0 = disabled
    val topP: Float = 0.95f,       // 1.0 = disabled
    val minP: Float = 0.05f,       // 0 = disabled
    val stopSequences: List<String> = emptyList(),  // never emitted to the stream
    val repeatPenalty: Float = 1.0f,  // 1.0 = disabled; generated tokens only, applied before top_k/top_p/min_p/temp
    val repeatLastN: Int = 64,       // window for repeatPenalty (0 or negative = off)
    val constrainToolCalls: Boolean = true, // a tool call the model opens must fit the offered tools' schemas (lazy grammar)
)

data class ChatMessage(val role: String, val content: String)
data class BackendInfo(val name: String, val description: String, val type: String)
fun interface TokenCallback { fun onToken(token: String) }

// Cumulative (not deltas), fires at most once per sampled token. Covers every reasoning
// convention the model's chat template can express — <think>…</think>, gpt-oss/harmony
// <|channel|>…, Gemma's — because the parser is generated from that template, not hardcoded.
// Never fires for a raw completion, for a template jinja could not render, or for a reply
// that does not match the format its template advertised: always keep a fallback.
fun interface ChatParseCallback { fun onChatParse(content: String, reasoningContent: String) }

// extensions (Flow)
fun LlamaEngine.chat(messages: List<ChatMessage>, params: SamplingParams = SamplingParams(),
                     enableThinking: Boolean = true): Flow<String>
fun LlamaEngine.decode(prompt: String, params: SamplingParams = SamplingParams()): Flow<String>   // raw, no template
```

Generation stops on the model's EOS token or after `SamplingParams.nPredict` tokens (hard cap against runaway generation). Sampling defaults match llama.cpp; `temperature = 0` gives reproducible greedy output. Flows run on `Dispatchers.Default`; collecting on the main thread is safe.

**Cancellation**: `interrupt()` is sticky. It stays pending until `resetInterrupt()`, so it also stops a call that has not started decoding yet, and every call after it. `decode()` / `chat()` handle it: they reset before starting, cancelling the collector interrupts the decode in flight, and a flow that ends on its own leaves nothing pending. When calling `completion()` or `prefill()` directly: reset first, then do your own last cancellation check, then call: an interrupt anywhere after the reset then stops that call.

Native llama.cpp/ggml logs (including `GGML_ABORT` assert messages) are forwarded to logcat under the `llama.cpp` tag, so native crashes are diagnosable from `adb logcat`.

**Multi-turn chat**: call `chat()` with the full growing message list every turn — the engine reuses the evaluated history from its KV cache (common-prefix matching) and only decodes the new suffix. Measured over 4 dependent turns (history 0 → 529 tokens): TTFT stays 1.7–2.4s where a full re-prefill would take ~48s. No manual cache management needed. The token stream is UTF-8 safe: multi-byte characters split across tokens (emoji, accents, CJK) are held back until complete.

Context budget: `kvUsed()` returns cells used, compare against your `nCtx` to show a fill bar. Persist a conversation's KV with `saveSession`/`loadSession` (restore requires the same model + context params) — restoring skips the prompt re-evaluation entirely (measured TTFT 10.7s → 82ms across a process kill on a 171-token prompt). Note that a model reload (any load-time param change) wipes the KV cache: the next turn silently re-prefills the whole history unless you saved a session first.

## Example

[`example/`](example/) is a Compose bench app — the reference integration. Pick a GGUF (shows a persistent model card from the header metadata), choose backend (CPU/GPU), threads, context size and KV cache type, tune sampling (max tokens, temperature, top-k, top-p, min-p, stop sequences, thinking toggle on capable models), generate with live stats (tok/s, KV, RAM, CPU, collapsible graphs). A **Chat** chip switches to conversational mode: each Generate appends a turn and resends the full history. Save/Load session buttons persist the KV to the app cache.

It is also drivable headless from adb for benches and crash repros:

```bash
# put a model in the app cache (SAF picking is not adb-scriptable)
adb shell 'cat /sdcard/Download/model.gguf | run-as com.tensai.llamakt.example sh -c "cat > cache/model.gguf"'

# load + generate automatically, results logged as "LlamaKtBench: bench: ..."
adb shell am start -n com.tensai.llamakt.example/.MainActivity \
  --ez autorun true --ez gpu true --es prompt "Hello"
```

Autorun extras: `gpu` (bool), `ngl` (int, explicit layer count), `prompt` (string), `temp` (float), `kv` (`q8_0`), `fa` (`on`/`off`), `think` (bool), `stops` (string array), `save`/`load` (bool, session round-trip), `turns` (string array — multi-turn conversation with per-turn TTFT logging).

## Building from source

`scripts/bootstrap.sh` copies llama.cpp sources from the pinned submodule into `llama-kt/src/main/cpp/` and rewrites symbols (`ggml_` → `lm_ggml_`) to avoid collisions. It also pulls the `rn-*` glue and the inherited patches from llama.rn, cloned on demand at the revision in [`scripts/llama.rn.rev`](scripts/llama.rn.rev) (default `/tmp/llama.rn-ref`, override with `LLAMA_RN_REF_DIR`): llama.rn's `scripts/patches/llama.cpp/` go on an export of the submodule before anything is copied. `rn-tts.cpp` is not vendored (since llama.rn 0.13 it needs codec.cpp, for text-to-speech llama.kt does not expose); `tensai_tts_stub.cpp` stands in for it. `scripts/build-opencl.sh` builds the `libOpenCL.so` ICD stub from the Khronos submodules. Both run against the `third_party/` submodules: init them first.

```bash
git submodule update --init --recursive
bash scripts/bootstrap.sh
bash scripts/build-opencl.sh
./gradlew :example:assembleDebug
```

## Upstream tracking

The native engine mirrors llama.rn's `cpp/rn-llama.*`, `rn-completion.*`, `rn-mtmd.hpp` + the `ggml-opencl/` backend. We extract files, not fork the repo (avoids merge conflicts from the JS side). To pull upstream changes: bump the `third_party/llama.cpp` submodule deliberately (breaking API changes are frequent), re-run `bootstrap.sh`, port relevant `rn-*` changes from a fresh llama.rn checkout, rebuild. The `cpp/jsi/` React Native adapter is intentionally dropped.

**Both upstreams are pinned.** llama.cpp by its submodule sha, llama.rn by `scripts/llama.rn.rev`. It used to be a `--depth 1` clone of a moving default branch used to decide what landed in `cpp/`, so two runs a fortnight apart produced different sources with nothing in the repo to say which. `bootstrap.sh` now checks out that sha and aborts if the checkout doesn't match or has been edited in place. The two pins are coupled: the inherited patches are written against the llama.cpp commit in llama.rn's `vendor/VERSIONS`, and `bootstrap.sh` refuses a submodule at any other commit. Bump them together.

**Local patches on vendored code** live in [`patches/`](patches/) and are applied automatically at the end of `bootstrap.sh`. Unlike the inherited llama.rn patches, a local patch that no longer applies aborts the bootstrap: after a submodule bump, update the patch deliberately instead of losing the fix silently. Current patches (0004 and 0013 were dropped at b11960, llama.rn 0.13 carries both fixes):
- `0002-abort-callback-mid-graph-cancel.patch`: ggml abort callback checked per graph node, so cancelling a long prefill does not wait for the whole batch (TEN-17). Targets `rn-llama.cpp`, `rn-completion.h`, `rn-completion.cpp`.
- `0003-vulkan-device-dispatcher-init.patch`: loads device-level Vulkan function pointers after `createDevice` (the Android loader only fills instance-level ones), and turns off `buffer_device_address` when the driver advertises it without exposing `vkGetBufferDeviceAddress` (Mali).
- `0005-load-stage-callback.patch`: `common.{h,cpp}` gain `common_params::load_stage_callback`, fired at WEIGHTS / CONTEXT / WARMUP inside `common_init_from_params`; `tensai_jni.cpp` turns it into `LoadProgressCallback.onStage` (TEN-123).
- `0006-kv-reuse-past-divergence.patch`: `rn-completion.cpp` keeps the KV cache up to the point where a new prompt diverges from the cached one, instead of dropping it, so a follow-up after a removed reasoning block does not re-prefill the whole history.
- `0007-vulkan-submit-mflops-env.patch`: `ggml-vulkan.cpp` reads `LM_GGML_VK_SUBMIT_MFLOPS` to pin the work per Vulkan submit (in MFLOP), instead of the stock doubling.
- `0008-vulkan-queue-priority.patch`: `ggml-vulkan.cpp` reads `LM_GGML_VK_QUEUE_PRIORITY=low|medium|high|realtime` and sets the global priority of the compute queue, so a low-priority prefill leaves the GPU to the compositor.
- `0009-vulkan-matmul-split.patch`: `ggml-vulkan.cpp` reads `LM_GGML_VK_MATMUL_SPLIT_MFLOPS` and splits large matmuls along M into dispatches of that size, so the compositor can run between them on mobile GPUs that only preempt between dispatches. Off when unset or 0; results are identical to the unsplit path.
- `0010-no-prompt-token-log.patch`: `rn-completion.cpp` no longer logs every prompt token id at INFO. The ids decode back to the prompt with the model's vocabulary, and the line reached logcat in release builds.
- `0011-sticky-interrupt-decode-failed.patch`: `rn-completion.{h,cpp}`: `is_interrupted` becomes a `std::atomic<bool>` that `rewind()` no longer clears (only `nativeResetInterrupt` does, so a stop landing before the decode starts is not erased), and a `llama_decode()` error sets `decode_failed`, which `nativeCompletion` reports as -1 instead of a finished reply. On the MTP path an abort (`ret == 2`) ends the completion like an interrupt and any other error sets `decode_failed`, instead of throwing.
- `0012-kv-reuse-shift-failure.patch`: `rn-completion.cpp` checks that the K-shift of a KV reuse (0006) really ran: when it failed (a Stop aborts its graph, or it could not be allocated), the moved cells are dropped and re-prefilled instead of being kept with their new positions and unrotated K.
- `0014-no-prompt-text-decode-failure-log.patch`: `rn-completion.cpp`'s "failed to eval" error logs counters (return code, n_eval, n_past, embd size) instead of the remaining prompt as text, which reached logcat in release builds. Same policy as 0010.
- `0015-input-text-without-special-tokens.patch`: `rn-completion.{h,cpp}`'s `loadPrompt()` tokenizes the byte ranges in `input_ranges` as text: cut through every special token's text (USER_DEFINED tokens match even without special parsing), then tokenized without special parsing. `tensai_jni.cpp` sets them to the runs of message text in a formatted prompt that hold a special token's text (`tensai_input_ranges.h`), so a message carrying turn markers cannot forge turns (TEN-218). No range keeps the single tokenize call, so clean prompts tokenize as before.
- `0016-vulkan-null-queue-fallback.patch`: `ggml-vulkan.cpp` retries with the Vulkan 1.0 `getQueue()` when `getQueue2()` returns a null queue (some Mali drivers), instead of failing.
- `0017-prefill-chunk-checkpoints.patch`: `rn-completion.{h,cpp}`: with `checkpoint_each_chunk` set (`nativePrefill` on a recurrent or hybrid model), `nextToken()` snapshots the recurrent state after each completed chunk and keeps only the newest, so a prefill interrupted mid-graph resumes at `n_past` instead of the first message boundary (TEN-234).
- `0018-count-every-sampled-token.patch`: `rn-completion.cpp`'s `nextToken()` counts the first token sampled after a prefill of more than one token, which llama.rn leaves out of `num_tokens_predicted`: a one-token reply counted 0, and a reply cut at `n_predict` counted one short of it, so it read as finished.

## Roadmap

See [ROADMAP.md](ROADMAP.md). Next up (v1.1): published AAR on Maven Central, CPU per-feature dispatch, runtime backend auto-selection, multimodal (`mtmd`).

## License

Apache 2.0 — see [LICENSE](LICENSE). Third-party notices in [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md): llama.rn (MIT), llama.cpp (MIT), OpenCL-ICD-Loader (Apache 2.0).
