// Host-side test of the count of sampled tokens in rn-completion (LKT-56). Run via
// scripts/test-token-count.sh.
//
// The count is what nativeCompletion returns and Kotlin compares against n_predict, so every
// token sampled has to be in it, the first one out of the prefill included, and no end token.
// The model is a one-layer llama of all zeros written here: what it samples comes from the
// grammar, "a" for as long as the grammar allows one, then the end token.
#include <cstdio>
#include <string>
#include <vector>

#include "ggml.h"
#include "gguf.h"
#include "rn-completion.h"
#include "rn-llama.h"
#include "tensai_completion_result.h"

static int failures = 0;

#define CHECK_EQ(got, want)                                                                  \
    do {                                                                                     \
        const long long g_ = (long long) (got), w_ = (long long) (want);                     \
        if (g_ != w_) {                                                                      \
            std::printf("  FAIL %s:%d: %s = %lld, want %lld\n", __FILE__, __LINE__, #got, g_, w_); \
            failures++;                                                                      \
        }                                                                                    \
    } while (0)

static void write_model(const char * path) {
    // SPM vocabulary: <unk> <s> </s>, the 256 byte tokens, the space mark and the letters.
    std::vector<std::string> pieces = {"<unk>", "<s>", "</s>"};
    std::vector<int32_t> types = {2, 3, 3};
    for (int b = 0; b < 256; b++) {
        char name[8];
        std::snprintf(name, sizeof(name), "<0x%02X>", b);
        pieces.push_back(name);
        types.push_back(6);
    }
    pieces.push_back("\xe2\x96\x81");
    types.push_back(1);
    for (char c = 'a'; c <= 'z'; c++) {
        pieces.push_back(std::string(1, c));
        types.push_back(1);
    }
    const int n_vocab = (int) pieces.size();
    const int n_embd = 8;
    std::vector<const char *> tokens;
    for (const auto & p : pieces) tokens.push_back(p.c_str());
    const std::vector<float> scores(n_vocab, 0.0f);

    lm_gguf_context * gguf = lm_gguf_init_empty();
    lm_gguf_set_val_str(gguf, "general.architecture", "llama");
    lm_gguf_set_val_u32(gguf, "llama.context_length", 256);
    lm_gguf_set_val_u32(gguf, "llama.embedding_length", n_embd);
    lm_gguf_set_val_u32(gguf, "llama.block_count", 1);
    lm_gguf_set_val_u32(gguf, "llama.feed_forward_length", n_embd);
    lm_gguf_set_val_u32(gguf, "llama.attention.head_count", 2);
    lm_gguf_set_val_f32(gguf, "llama.attention.layer_norm_rms_epsilon", 1e-5f);
    lm_gguf_set_val_str(gguf, "tokenizer.ggml.model", "llama");
    lm_gguf_set_arr_str(gguf, "tokenizer.ggml.tokens", tokens.data(), n_vocab);
    lm_gguf_set_arr_data(gguf, "tokenizer.ggml.scores", LM_GGUF_TYPE_FLOAT32, scores.data(), n_vocab);
    lm_gguf_set_arr_data(gguf, "tokenizer.ggml.token_type", LM_GGUF_TYPE_INT32, types.data(), n_vocab);
    lm_gguf_set_val_u32(gguf, "tokenizer.ggml.bos_token_id", 1);
    lm_gguf_set_val_u32(gguf, "tokenizer.ggml.eos_token_id", 2);

    lm_ggml_init_params ip = {1 << 20, nullptr, false};
    lm_ggml_context * data = lm_ggml_init(ip);
    auto add = [&](const char * name, int64_t ne0, int64_t ne1) {
        lm_ggml_tensor * t = ne1 > 0 ? lm_ggml_new_tensor_2d(data, LM_GGML_TYPE_F32, ne0, ne1)
                                  : lm_ggml_new_tensor_1d(data, LM_GGML_TYPE_F32, ne0);
        lm_ggml_set_name(t, name);
        lm_ggml_set_zero(t);
        lm_gguf_add_tensor(gguf, t);
    };
    add("token_embd.weight", n_embd, n_vocab);
    add("blk.0.attn_norm.weight", n_embd, 0);
    add("blk.0.attn_q.weight", n_embd, n_embd);
    add("blk.0.attn_k.weight", n_embd, n_embd);
    add("blk.0.attn_v.weight", n_embd, n_embd);
    add("blk.0.attn_output.weight", n_embd, n_embd);
    add("blk.0.ffn_norm.weight", n_embd, 0);
    add("blk.0.ffn_gate.weight", n_embd, n_embd);
    add("blk.0.ffn_down.weight", n_embd, n_embd);
    add("blk.0.ffn_up.weight", n_embd, n_embd);
    add("output_norm.weight", n_embd, 0);
    add("output.weight", n_embd, n_vocab);
    lm_gguf_write_to_file(gguf, path, false);
    lm_gguf_free(gguf);
    lm_ggml_free(data);
}

struct Run {
    size_t count;
    std::string text;
    bool eos, limit, word, full;
    size_t to_decode;  // tokens left to decode before the first sample
};

// The decode loop of nativeCompletion, without JNI.
static Run complete(rnllama::llama_rn_context & rn, const std::string & grammar, int n_predict,
                    const std::string & stop = "", int interrupt_after = 0, bool warm = false) {
    auto * comp = rn.completion;
    if (!warm) {
        llama_memory_clear(llama_get_memory(rn.ctx), true);
        comp->embd.clear();
    }
    rn.params.prompt = "hello world";
    rn.params.n_predict = n_predict;
    comp->rewind();
    comp->is_interrupted = false;
    rn.params.sampling.grammar = common_grammar(COMMON_GRAMMAR_TYPE_USER, grammar);
    if (!stop.empty()) rn.params.antiprompt.push_back(stop);
    if (!comp->initSampling()) throw std::runtime_error("initSampling");
    comp->loadPrompt({});
    comp->beginCompletion();
    const size_t to_decode = comp->embd.size() - (size_t) comp->n_past;

    int n = 0;
    while (comp->has_next_token && !comp->is_interrupted) {
        const size_t before = comp->generated_text.size();
        if (comp->doCompletion().tok == -1) break;
        if (++n == interrupt_after) comp->is_interrupted = true;
        if (!stop.empty()) {
            comp->findStoppingStrings(comp->generated_text, comp->generated_text.size() - before, rnllama::STOP_FULL);
        }
    }
    const Run run = {comp->num_tokens_predicted, comp->generated_text,
                     comp->stopped_eos, comp->stopped_limit, comp->stopped_word, comp->context_full, to_decode};
    comp->endCompletion();
    return run;
}

#define REPORT(name, r) \
    std::printf("%-40s count=%zu sampled=%zu eos=%d limit=%d word=%d full=%d\n", name, (r).count, (r).text.size(), \
                (r).eos, (r).limit, (r).word, (r).full)

int main(int argc, char ** argv) {
    if (argc != 2) return 2;
    write_model(argv[1]);

    rnllama::llama_rn_context rn;
    common_params params;
    params.model.path = argv[1];
    params.n_ctx = 256;
    params.n_batch = 64;
    params.n_gpu_layers = 0;
    params.n_parallel = 1;
    params.warmup = false;
    params.fit_params = false;
    params.cpuparams.n_threads = 1;
    if (!rn.loadModel(params)) return 2;

    const std::string one = "root ::= \"a\"";
    const std::string three = "root ::= \"a\"{3}";
    const std::string many = "root ::= \"a\"{40}";

    // A reply of one token.
    Run r = complete(rn, one, 8);
    REPORT("one token, then EOS", r);
    CHECK_EQ(r.text.size(), 1);
    CHECK_EQ(r.count, 1);
    CHECK_EQ(r.eos, true);

    r = complete(rn, many, 1);
    REPORT("cap of 1", r);
    CHECK_EQ(r.text.size(), 1);
    CHECK_EQ(r.count, 1);
    CHECK_EQ(r.limit, true);

    r = complete(rn, many, 8);
    REPORT("cap of 8 spent", r);
    CHECK_EQ(r.text.size(), 8);
    CHECK_EQ(r.count, 8);
    CHECK_EQ(r.limit, true);
    CHECK_EQ(tensai_completion::return_value(r.count, false, false), 8);

    // The end token is the last one allowed: not counted, the reply stays short of the cap.
    r = complete(rn, three, 4);
    REPORT("EOS on the last allowed", r);
    CHECK_EQ(r.count, 3);
    CHECK_EQ(r.eos, true);
    CHECK_EQ(r.limit, false);

    r = complete(rn, three, 3);
    REPORT("cap before the EOS", r);
    CHECK_EQ(r.count, 3);
    CHECK_EQ(r.eos, false);
    CHECK_EQ(r.limit, true);

    r = complete(rn, many, 8, "aaa");
    REPORT("stop sequence", r);
    CHECK_EQ(r.count, 3);
    CHECK_EQ(r.word, true);
    CHECK_EQ(r.limit, false);

    r = complete(rn, many, 8, "", 2);
    REPORT("interrupt after 2", r);
    CHECK_EQ(r.count, 2);

    // Same prompt again on a warm cache: one token left to decode before the first sample.
    r = complete(rn, many, 4, "", 0, true);
    REPORT("warm cache, cap of 4", r);
    CHECK_EQ(r.to_decode, 1);
    CHECK_EQ(r.count, 4);

    // The cap falls on the first byte of "é": one more token is sampled to finish the character.
    r = complete(rn, "root ::= \"a\" \"\xc3\xa9\" \"a\"{8}", 2);
    REPORT("cap inside a character, count passes it", r);
    CHECK_EQ(r.text == "a\xc3\xa9", true);
    CHECK_EQ(r.count, 3);
    CHECK_EQ(r.limit, true);

    // A context with room for three tokens after the prompt.
    complete(rn, many, 1);
    const int n_ctx = rn.params.n_ctx;
    rn.params.n_ctx = (int) rn.completion->num_prompt_tokens + 3;
    r = complete(rn, many, 100);
    rn.params.n_ctx = n_ctx;
    REPORT("context full before the cap", r);
    CHECK_EQ(r.full, true);
    CHECK_EQ(r.text.size(), 3);
    CHECK_EQ(r.count, 3);

    if (failures != 0) {
        std::printf("%d failure(s)\n", failures);
        return 1;
    }
    std::printf("ok\n");
    return 0;
}
