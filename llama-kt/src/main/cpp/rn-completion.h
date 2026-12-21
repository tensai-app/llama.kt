#ifndef RN_COMPLETION_H
#define RN_COMPLETION_H

#include "common.h"
#include "llama.h"
#include "rn-llama.h"
#include "sampling.h"
#include "nlohmann/json.hpp"
#include "chat.h"
#include "speculative.h"
#include "tensai_input_ranges.h"
#include <atomic>
#include <deque>

using json = nlohmann::ordered_json;

namespace rnllama {

// Utility functions
static inline void llama_batch_clear(llama_batch *batch) {
    batch->n_tokens = 0;
}

// Forward declarations
struct llama_rn_context;

// A snapshot of the non-rollbackable memory state (recurrent/SWA cells,
// PARTIAL_ONLY) at a token boundary.
struct rn_state_checkpoint {
    // Exact token sequence the snapshot represents (memory positions [0, n)).
    std::vector<llama_token> tokens;
    // PARTIAL_ONLY per-sequence state blob for seq_id 0.
    std::vector<uint8_t> data;

    size_t n_tokens() const { return tokens.size(); }
    size_t size_bytes() const {
        return data.size() + tokens.size() * sizeof(llama_token);
    }
};

// Types defined in rn-llama.h (needed here for compilation)
enum stop_type
{
    STOP_FULL,
    STOP_PARTIAL,
};

struct completion_token_output
{
    struct token_prob
    {
        llama_token tok;
        float prob;
    };

    std::vector<token_prob> probs;
    llama_token tok;
    std::string text;  // Token text (decoded)
    int32_t request_id = -1;  // Request ID for parallel processing
};

// Top-n token probabilities for a decoded position, taken from the sampler
// chain's candidates (post_sampling = true, i.e. after top_k / min_p / grammar
// / ... have been applied and renormalised) or from a plain softmax over the
// raw logits at batch index `idx` (post_sampling = false).
std::vector<completion_token_output::token_prob> get_token_probabilities(
    llama_context *ctx, common_sampler *sampler, int idx, int n_probs, bool post_sampling);

struct completion_chat_output
{
  std::string content;
  std::string reasoning_content;
  std::vector<common_chat_tool_call> tool_calls;
  std::string accumulated_text;
};

// Completion context class
struct llama_rn_context_completion {
    // Reference to parent context
    llama_rn_context* parent_ctx;

    // Completion state fields
    bool is_predicting = false;
    // Written by nativeInterrupt from any thread, read on the decode thread and by
    // abortCallback() from the ggml CPU workers: atomic, not a plain bool. Sticky:
    // rewind() no longer clears it, only nativeResetInterrupt does, which the caller
    // runs before its last cancellation check. Cleared on entry, an interrupt landing
    // between that check and the native call was erased and the decode ran to the end.
    std::atomic<bool> is_interrupted{false};
    bool has_next_token = false;
    // llama_decode() failed for a reason other than an abort (nextToken()). Reset by
    // rewind(). Without it a failed decode ended like an EOS and read as a finished reply.
    bool decode_failed = false;
    // Bytes of params.prompt that came from the messages and hold special-token text
    // (TEN-218, tensai_input_ranges.h): loadPrompt() tokenizes them as text. Set by
    // the caller before each loadPrompt(); empty keeps the single tokenize call.
    std::vector<tensai_input::Range> input_ranges;
    // The texts of the model's special tokens, the ones the ranges are cut through.
    // Filled by the caller once per model; special_texts_ready says it was, even when
    // the vocabulary has none.
    std::vector<std::string> special_texts;
    bool special_texts_ready = false;
    std::string prefill_text;
    std::string generated_text;
    std::vector<float> embeddings;
    int embedding_dim = 0;
    utf8_stream_gate utf8_gate;
    std::vector<completion_token_output> generated_token_probs;
    size_t num_draft_tokens = 0;
    size_t num_draft_tokens_accepted = 0;
    size_t num_prompt_tokens = 0;
    size_t num_tokens_predicted = 0;
    int64_t t_start_generation = 0;
    double t_token_generation = 0.0;
    llama_pos n_past = 0;
    size_t n_remain = 0;
    std::vector<llama_token> embd;

    // --- Prompt state cache (recurrent / hybrid / SWA prefix reuse) ----------
    // Saved snapshots, oldest first; empty for pure-attention models (seq_rm
    // already reuses the prefix for free).
    std::vector<rn_state_checkpoint> state_checkpoints;
    bool state_cache_enabled = false;   // set once, from the model architecture
    bool state_cache_probed = false;    // whether we've inspected the model yet
    bool prompt_checkpoint_pending = false; // prompt-region snapshots armed for this ingest
    // Snapshot after every chunk nextToken() decodes of a prompt, not only at boundaries. Set by
    // the caller of a chunked prefill (nativePrefill): an interrupt aborts the chunk in flight and
    // a recurrent state cannot be rolled back over it (llama_memory_recurrent::seq_rm), so the next
    // loadPrompt() needs a snapshot at n_past to resume from, not an earlier boundary.
    bool checkpoint_each_chunk = false;
    // Position of the one chunk snapshot kept while checkpoint_each_chunk is set, -1 for none.
    llama_pos chunk_checkpoint_pos = -1;
    // embedding()/rerank() run throwaway prompts through this path; they must
    // not capture into the chat's cache. Set per loadPrompt.
    bool state_cache_capture_allowed = true;
    // Bounds, copied from the host-set config at probeStateCache() time. The
    // byte budget is the real limiter (snapshots are tens of KiB to ~22 MiB
    // per model, fixed in the token count).
    size_t state_cache_max_checkpoints = 8;
    size_t state_cache_budget_bytes = (size_t) 160 * 1024 * 1024;
    // Minimum spacing between message-boundary restore points on a COLD ingest:
    // a boundary less than this far past the previous one saves less reprocess
    // than a full-state snapshot costs (see computeMessageBoundaries).
    llama_pos state_ckpt_min_gap = 64;
    // Fallback snapshot interval during a COLD prompt ingest (0 disables); used
    // only when the prompt exposes no message boundaries (base models, multimodal).
    size_t state_ckpt_prefill_interval = 256;
    // Message-boundary snapshot positions for the current prompt, ascending
    // (see computeMessageBoundaries). Computed per loadPrompt.
    std::vector<llama_pos> boundary_ckpts;
    bool incomplete = false;
    bool context_full = false;
    bool truncated = false;
    bool stopped_eos = false;
    bool stopped_word = false;
    bool stopped_limit = false;
    std::string stopping_word;
    // Current completion parameters for chat parsing
    int current_chat_format = COMMON_CHAT_FORMAT_CONTENT_ONLY;
    common_reasoning_format current_reasoning_format = COMMON_REASONING_FORMAT_NONE;
    std::string current_generation_prompt;
    std::string current_chat_parser;  // Serialized PEG parser for chat output parsing

    // Sampling context
    common_sampler *ctx_sampling = nullptr;

    // Speculative decoding context (MTP or classic draft-simple).
    common_speculative *spec = nullptr;
    llama_context_ptr spec_ctx;
    common_batch spec_batch;
    llama_tokens spec_prompt;
    llama_token spec_id_last = LLAMA_TOKEN_NULL;
    llama_pos spec_n_past = 0;
    llama_tokens spec_draft;
    std::deque<completion_token_output> spec_pending_tokens;
    // Number of prompt tokens the last MTP prompt eval actually decoded (vs.
    // reused from the cache). Instrumentation for the reuse tests.
    size_t mtp_prompt_reprocessed = 0;
    // Set once a mem-shared MTP draft (ctx_other == target) is detected: the
    // checkpoint cache is disabled for it, since upstream state save/restore is
    // a no-op on shared-cell caches (TAG_KV_CACHE_SHARE_CELLS). Test-visible.
    bool mtp_draft_mem_shared = false;

    // Constructor
    llama_rn_context_completion(llama_rn_context* parent);

    // Destructor
    ~llama_rn_context_completion();

    // Abort callback wired via llama_set_abort_callback() in
    // llama_rn_context::loadModel(), with `this` as the callback data.
    // ggml checks this after every graph node it executes on the CPU
    // backend (ggml-cpu.c, ggml_graph_compute_thread()), so it gives
    // sub-batch abort latency instead of only between llama_decode()
    // calls (TEN-17: the previous is_interrupted check in nextToken()
    // only ran between chunks, so a single large prefill batch could
    // not be cancelled until it finished entirely).
    // NOTE: only the CPU ggml backend implements
    // ggml_backend_set_abort_callback (Vulkan/OpenCL do not), so on a
    // GPU-offloaded context (n_gpu_layers > 0) this callback is not
    // consulted for the ops that actually run on the GPU backend. It
    // still helps for whatever falls back to CPU in a mixed schedule,
    // and is a no-op regression risk otherwise (see nextToken()).
    static bool abortCallback(void *data);

    // Completion processing methods
    void rewind();
    bool initSampling();

    // Prompt state cache helpers (see rn_state_checkpoint).
    void probeStateCache();                       // detect whether the model needs it
    void captureStateCheckpoint();                // snapshot memory at current n_past (embd)
    // Snapshot at position n, tagged with seq[0, n) (MTP path uses spec_prompt).
    void captureStateCheckpoint(const std::vector<llama_token> &seq, size_t n);
    int  findStateCheckpoint(const std::vector<llama_token> &target, size_t max_len) const;
    bool restoreStateCheckpoint(size_t index);    // restore snapshot into seq 0
    // Restore the longest snapshot prefixing `target` (length <= max_reuse,
    // < total_tokens) and truncate the live prefix to it. Sets n_past_out.
    bool recoverStateCheckpoint(const std::vector<llama_token> &target, size_t max_reuse,
                                size_t total_tokens, llama_pos &n_past_out);
    void evictStateCheckpoints();                 // enforce count / byte bounds
    void clearStateCheckpoints();                 // drop all snapshots
    void eraseStateCheckpointAt(size_t n_tokens); // drop the snapshot at a boundary
    // Drop snapshots whose state includes tokens after this position. A
    // checkpoint exactly at n_tokens represents [0, n_tokens) and stays valid.
    void eraseStateCheckpointsAfter(size_t n_tokens);
    void truncatePrompt(std::vector<llama_token> &prompt_tokens);
    void loadPrompt(const std::vector<std::string> &media_paths, bool allow_state_cache = true);
    // Ascending message-boundary positions: the first content token after each
    // run of chat-template delimiter tokens (CONTROL/USER_DEFINED). Boundaries
    // closer than min_gap to the previous one are dropped (min_gap == 1 keeps
    // all — used to recover the last boundary as the cold-ingest frontier).
    std::vector<llama_pos> computeMessageBoundaries(const std::vector<llama_token> &tokens,
                                                    llama_pos min_gap) const;
    void beginCompletion();
    void beginCompletion(int chat_format, common_reasoning_format reasoning_format, const std::string &generation_prompt = "", const std::string &chat_parser = "");
    void endCompletion();
    void resetGenerationTimings();
    void startGenerationTiming();
    void updateGenerationTiming();
    completion_token_output nextToken();
    bool shouldUseMTP() const;
    void resetSpeculative();
    void initMTP();
    void evalMTPPrompt();
    bool refillMTPTokens();
    completion_token_output nextTokenMTP();
    size_t findStoppingStrings(const std::string &text, const size_t last_token_size, const stop_type type);
    completion_token_output doCompletion();
    completion_chat_output parseChatOutput(bool is_partial);

    // Embedding methods
    std::vector<float> embedding(common_params &embd_params);
    std::vector<float> rerank(const std::string &query, const std::vector<std::string> &documents);

    // Benchmarking methods
    json bench(int pp, int tg, int pl, int nr);

    // Multimodal processing methods
    void processMedia(
      const std::string &prompt,
      const std::vector<std::string> &media_paths
    );
};

} // namespace rnllama

#endif /* RN_COMPLETION_H */
