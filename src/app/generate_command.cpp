#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <memory>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "commands.h"
#include "engine/kv/cache_size.h"
#include "engine/tokenizer/chat.h"
#include "engine/tokenizer/text_stream.h"
#include "engine/tokenizer/tokenizer.h"

#if ENGINE_HAS_CUDA
#include "engine/core/clock.h"
#include "engine/runtime/device_buffer.h"
#include "engine/runtime/draft_model.h"
#include "engine/runtime/generate.h"
#include "engine/runtime/kv_cache.h"
#include "engine/runtime/model_runner.h"
#include "engine/runtime/paged_runner.h"
#include "engine/runtime/sampler.h"
#include "engine/runtime/serve.h"
#include "engine/runtime/weights.h"
#include "engine/sched/scheduler.h"
#endif

namespace engine::app {

namespace {

struct Options {
    std::filesystem::path model;
    std::string prompt;
    std::string system;
    int max_new_tokens = 256;
    float temperature = 0.0f;
    int top_k = 0;
    float top_p = 1.0f;
    std::optional<uint64_t> seed;
    int speculate = 0;
    bool speculate_adaptive = false;
    std::filesystem::path draft_model;
    int tensor_parallel = 0;
    DType kv_dtype = DType::BF16;
    DType weight_dtype = DType::BF16;
};

#if ENGINE_HAS_CUDA
void run(const Options& o) {
    if (o.tensor_parallel > 0 && o.speculate > 0)
        throw std::invalid_argument("--tensor-parallel cannot be combined with --speculate");
    if (o.tensor_parallel > 0 && o.kv_dtype != DType::BF16)
        throw std::invalid_argument("--tensor-parallel cannot be combined with --kv-dtype fp8");
    if (o.tensor_parallel > 0 && o.weight_dtype != DType::BF16)
        throw std::invalid_argument("--tensor-parallel cannot be combined with --weight-dtype fp8");
    std::random_device entropy;
    const SamplingParams sampling{
        o.temperature, o.seed.value_or(uint64_t(entropy()) << 32 | entropy()), o.top_k, o.top_p};
    validate(sampling);

    const Tokenizer tokenizer(tokenizer_file(o.model));
    std::vector<ChatMessage> messages;
    if (!o.system.empty()) messages.push_back({"system", o.system});
    messages.push_back({"user", o.prompt});
    const auto prompt =
        tokenizer.encode(chat_prompt(messages, true, tokenizer.chat_template()), false);

    const DeviceWeights w = o.tensor_parallel > 0
                                ? load_shard_weights(o.model, 0, o.tensor_parallel, nullptr)
                                : load_weights(o.model, nullptr, o.weight_dtype);
    const auto prompt_len = int64_t(prompt.size());
    const int64_t context =
        std::min<int64_t>(prompt_len + o.max_new_tokens, w.config.max_positions);
    if (prompt_len >= context)
        throw std::runtime_error("the prompt has " + std::to_string(prompt_len) +
                                 " tokens; the context is " +
                                 std::to_string(w.config.max_positions));
    TextStream text(tokenizer);
    const auto start = Clock::now();
    Clock::time_point first;
    const auto emit = [&](int32_t token) {
        if (first == Clock::time_point{}) first = Clock::now();
        const std::string piece = text.push(token);
        std::fwrite(piece.data(), 1, piece.size(), stdout);
        std::fflush(stdout);
    };
    if (!o.draft_model.empty() && o.speculate < 1)
        throw std::invalid_argument("--draft-model needs --speculate of at least 1");
    const int max_new = int(context - prompt_len);
    std::vector<int32_t> out;
    ServeStats stats;
    if (o.speculate > 0 || o.kv_dtype != DType::BF16 || o.weight_dtype != DType::BF16) {
        const int rows = o.speculate + 1;
        const int max_prefill = int(std::max<int64_t>(context, 2048));
        const int num_blocks = int(context / kKvBlockSize) + 2;
        Scheduler scheduler({.num_blocks = num_blocks,
                             .block_size = kKvBlockSize,
                             .max_batch = rows,
                             .max_prefill_tokens = max_prefill,
                             .max_context = int(context),
                             .eos_id = w.config.eos_id,
                             .max_draft = o.speculate,
                             .adaptive_draft = o.speculate_adaptive});
        KvCache cache(w.config, num_blocks, kKvBlockSize, o.kv_dtype);
        PagedRunner runner(w.config, w.weights, cache, max_prefill, rows, context, nullptr);
        Sampler sampler(rows);
        DeviceBuffer next(size_t(rows) * sizeof(int32_t));
        std::optional<DeviceWeights> draft_weights;
        std::optional<DraftModel> draft;
        if (!o.draft_model.empty()) {
            draft_weights.emplace(load_weights(o.draft_model, nullptr));
            if (draft_weights->config.vocab != w.config.vocab)
                throw std::invalid_argument("--draft-model must have the vocabulary of --model");
            draft.emplace(*draft_weights, int(context), 1, nullptr);
            scheduler.set_draft_source([&](SeqId id, std::span<const int32_t> tokens, int want) {
                return draft->propose(id, tokens, want);
            });
        }
        scheduler.submit(Request{.id = 0,
                                 .prompt = prompt,
                                 .max_new_tokens = max_new,
                                 .params = sampling,
                                 .arrived = start});
        std::vector<Request> finished;
        while (finished.empty()) {
            finished = serve_step(scheduler, runner, sampler, next, &stats);
            const Request& r = finished.empty() ? scheduler.request(0) : finished.front();
            for (size_t i = out.size(); i < r.output.size(); ++i) emit(r.output[i]);
            out = r.output;
        }
    } else if (o.tensor_parallel > 0) {
        std::vector<DeviceWeights> others;
        others.reserve(size_t(o.tensor_parallel));
        std::vector<ModelWeights> ranks{w.weights};
        for (int r = 1; r < o.tensor_parallel; ++r)
            ranks.push_back(
                others.emplace_back(load_shard_weights(o.model, r, o.tensor_parallel, nullptr))
                    .weights);
        ShardedRunner runner(load_config(o.model / "config.json"), std::move(ranks), prompt_len,
                             context, nullptr);
        out = generate(runner, prompt, max_new, w.config.eos_id, sampling, emit);
    } else {
        ModelRunner runner(w.config, w.weights, prompt_len, context, nullptr);
        out = generate(runner, prompt, max_new, w.config.eos_id, sampling, emit);
    }
    const auto end = Clock::now();
    const double prefill = std::chrono::duration<double>(first - start).count();
    const double decode = std::chrono::duration<double>(end - first).count();
    std::printf("\n");
    std::fflush(stdout);
    if (sampling.temperature > 0)
        std::fprintf(stderr, "temperature %g, top-k %d, top-p %g, seed %llu\n",
                     double(sampling.temperature), sampling.top_k, double(sampling.top_p),
                     static_cast<unsigned long long>(sampling.seed));
    std::fprintf(stderr,
                 "%lld prompt tokens, %zu generated; first token after %.1f ms, then %.1f "
                 "tokens/s\n",
                 static_cast<long long>(prompt_len), out.size(), prefill * 1e3,
                 out.size() > 1 ? double(out.size() - 1) / decode : 0.0);
    if (o.speculate > 0)
        std::fprintf(stderr, "%d steps; %lld draft tokens, %lld accepted\n", stats.steps,
                     static_cast<long long>(stats.drafted), static_cast<long long>(stats.accepted));
}
#else
void run(const Options&) {
    throw std::runtime_error("generate needs a CUDA build");
}
#endif

}  // namespace

void add_generate_command(CLI::App& app) {
    auto opts = std::make_shared<Options>();
    CLI::App* cmd = app.add_subcommand("generate", "Answer one chat message");
    cmd->add_option("--model", opts->model,
                    "BF16 .gguf file, or model directory with config.json, model.safetensors and "
                    "tokenizer.model "
                    "or tokenizer.json")
        ->required()
        ->check(CLI::ExistingPath);
    cmd->add_option("--prompt", opts->prompt, "The user message")->required();
    cmd->add_option("--system", opts->system, "An optional system message");
    cmd->add_option("--max-new-tokens", opts->max_new_tokens,
                    "Stop after this many tokens unless EOS comes first")
        ->capture_default_str()
        ->check(CLI::PositiveNumber);
    cmd->add_option("--temperature", opts->temperature,
                    "Sample from softmax(logits / temperature); 0 decodes greedily")
        ->capture_default_str()
        ->check(CLI::NonNegativeNumber);
    cmd->add_option("--top-k", opts->top_k,
                    "When sampling, draw only from the k most likely tokens and ties with the "
                    "k-th; 0 keeps every token")
        ->capture_default_str()
        ->check(CLI::NonNegativeNumber);
    cmd->add_option("--top-p", opts->top_p,
                    "When sampling, draw only from the most likely tokens whose probability "
                    "reaches p, in (0, 1]; 1 keeps every token")
        ->capture_default_str()
        ->check(CLI::Range(0.0f, 1.0f));
    cmd->add_option("--seed", opts->seed,
                    "Seed for sampling; the same seed repeats the answer (default: random, "
                    "printed)");
    cmd->add_option("--speculate", opts->speculate,
                    "Speculative decoding by prompt lookup: guess up to this many next tokens "
                    "from an earlier place in the context and check them in the same step; 0 is "
                    "off")
        ->capture_default_str()
        ->check(CLI::NonNegativeNumber);
    cmd->add_option("--draft-model", opts->draft_model,
                    "With --speculate: take the guesses from this smaller model with the same "
                    "vocabulary (a model directory) instead of from the context")
        ->check(CLI::ExistingDirectory);
    cmd->add_flag("--speculate-adaptive", opts->speculate_adaptive,
                  "With --speculate: halve the draft limit after a step that rejects a guess and "
                  "double it back after a step that accepts them all");
    cmd->add_option("--tensor-parallel", opts->tensor_parallel,
                    "Tensor parallelism: cut the weights into this many shards (ranks) and run "
                    "them all on this GPU, summing their partial results twice per layer; it "
                    "checks the split and cannot be faster than one model; 0 is off")
        ->capture_default_str()
        ->check(CLI::NonNegativeNumber);
    cmd->add_option_function<std::string>(
           "--kv-dtype",
           [opts](const std::string& name) { opts->kv_dtype = kStorageDtypes.at(name); },
           "Type of the cached keys and values: bf16, or fp8 for half the bytes and twice "
           "the cached tokens, with slower prefill and slightly different logits")
        ->default_str("bf16")
        ->check(CLI::IsMember({"bf16", "fp8"}));
    cmd->add_option_function<std::string>(
           "--weight-dtype",
           [opts](const std::string& name) { opts->weight_dtype = kStorageDtypes.at(name); },
           "Type of the weight matrices: bf16, or fp8 for half the bytes per decoded token, "
           "with slower prefill and large batches and slightly different logits")
        ->default_str("bf16")
        ->check(CLI::IsMember({"bf16", "fp8"}));
    cmd->callback([opts] { run(*opts); });
}

}  // namespace engine::app
