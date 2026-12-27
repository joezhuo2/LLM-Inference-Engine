#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <filesystem>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "commands.h"
#include "engine/kv/cache_size.h"
#include "engine/server/chat_api.h"
#include "engine/server/cors.h"

#if ENGINE_HAS_CUDA
#include "engine/core/clock.h"
#include "engine/core/version.h"
#include "engine/runtime/kv_cache.h"
#include "engine/runtime/weights.h"
#include "engine/sched/scheduler.h"
#include "engine/server/gpu_backend.h"
#include "engine/server/http_server.h"
#include "engine/server/serving_loop.h"
#include "engine/tokenizer/tokenizer.h"
#endif

namespace engine::app {

namespace {

struct Options {
    std::filesystem::path model;
    std::string host = "127.0.0.1";
    int port = 8000;
    int max_batch = 16;
    int max_queue = 256;
    bool graphs = false;
    int graph_steps = 2;
    std::optional<int> token_budget;
    int speculate = 0;
    bool speculate_adaptive = false;
    bool no_prefix_cache = false;
    int layer_times = 0;
    double gpu_memory_utilization = 0.0;
    DType kv_dtype = DType::BF16;
    DType weight_dtype = DType::BF16;
    std::vector<std::string> cors_origins = server::kDefaultCorsOrigins;
    std::vector<std::string> allow_hosts;
    server::SamplingDefaults defaults{};
};

#if ENGINE_HAS_CUDA
std::string model_name(const std::filesystem::path& model) {
    return model.filename().empty() ? model.parent_path().filename().string()
                                    : model.filename().string();
}

bool is_loopback(const std::string& host) {
    return host == "127.0.0.1" || host == "localhost" || host == "::1";
}

std::string joined(const std::vector<std::string>& items) {
    std::string out;
    for (const std::string& item : items) out += (out.empty() ? "" : ", ") + item;
    return out;
}

std::vector<std::string> allowed_hosts(const Options& o) {
    std::vector<std::string> hosts = server::kLoopbackHosts;
    hosts.push_back(o.host.find(':') == std::string::npos ? o.host : "[" + o.host + "]");
    for (const std::string& host : o.allow_hosts) hosts.push_back(server::host_name(host));
    return hosts;
}

server::HttpOptions http_options(const Options& o, const ModelConfig& config,
                                 ChatTemplate chat_template) {
    nlohmann::ordered_json meta = {
        {"engine_version", std::string(version())},
        {"gpu", server::gpu_name()},
        {"model", model_name(o.model)},
        {"max_batch", o.max_batch},
        {"max_queue", o.max_queue},
        {"graphs", o.graphs},
        {"graph_steps", o.graphs ? o.graph_steps : 0},
        {"token_budget", token_budget_or_default(o.token_budget, o.max_batch)},
        {"speculate", o.speculate},
        {"speculate_adaptive", o.speculate_adaptive},
        {"prefix_cache", !o.no_prefix_cache},
        {"layer_times", o.layer_times},
        {"layers", config.layers}};
    return {.cors_origins = o.cors_origins,
            .allowed_hosts = allowed_hosts(o),
            .defaults = o.defaults,
            .model = model_name(o.model),
            .meta = std::move(meta),
            .chat_template = chat_template,
            .max_context = std::min(config.max_positions, server::kMaxServedContext),
            .vocab = config.vocab};
}

void run(const Options& o) {
    validate(SamplingParams{o.defaults.temperature, 0, o.defaults.top_k, o.defaults.top_p});
    for (const std::string& origin : o.cors_origins) server::validate_origin(origin);
    if (!is_loopback(o.host))
        std::fprintf(stderr,
                     "warning: listening on %s; the server has no authentication, so anyone who "
                     "can reach this address can use the GPU\n",
                     o.host.c_str());

    using Seconds = std::chrono::duration<double>;
    const auto started = Clock::now();
    const size_t free_at_start = device_free_bytes();
    const Tokenizer tokenizer(tokenizer_file(o.model));
    const DeviceWeights w = load_weights(o.model, nullptr, o.weight_dtype);
    const auto loaded = Clock::now();
    std::fprintf(stderr, "loaded weights in %.2f s\n", Seconds(loaded - started).count());
    const auto backend = server::make_gpu_backend(
        w, {.max_batch = o.max_batch,
            .graphs = o.graphs,
            .graph_steps = o.graph_steps,
            .token_budget = token_budget_or_default(o.token_budget, o.max_batch),
            .speculate = o.speculate,
            .speculate_adaptive = o.speculate_adaptive,
            .prefix_cache = !o.no_prefix_cache,
            .gpu_memory_utilization = o.gpu_memory_utilization,
            .free_at_start = free_at_start,
            .kv_dtype = o.kv_dtype,
            .layer_times = o.layer_times});
    std::fprintf(stderr, "built the KV cache, runner and graphs in %.2f s\n",
                 Seconds(Clock::now() - loaded).count());
    server::ServingLoop loop(
        *backend, [&](std::span<const int32_t> ids) { return tokenizer.decode(ids); },
        w.config.eos_id, o.max_batch + o.max_queue);
    server::HttpServer http(
        loop, [&](const std::string& text) { return tokenizer.encode(text, false); },
        http_options(o, w.config, tokenizer.chat_template()));
    const int port = http.bind(o.host, o.port);

    std::exception_ptr failure;
    std::jthread engine([&](std::stop_token stop) {
        try {
            loop.run(stop);
        } catch (...) {
            failure = std::current_exception();
            http.stop();
        }
    });
    std::fprintf(stderr, "serving %s on http://%s:%d with %d KV blocks; CORS origins: %s\n",
                 model_name(o.model).c_str(), o.host.c_str(), port, backend->num_blocks(),
                 joined(o.cors_origins).c_str());
    http.listen();
    engine.request_stop();
    engine.join();
    if (failure) std::rethrow_exception(failure);
}
#else
void run(const Options&) {
    throw std::runtime_error("serve needs a CUDA build");
}
#endif

}  // namespace

void add_serve_command(CLI::App& app) {
    auto opts = std::make_shared<Options>();
    CLI::App* cmd = app.add_subcommand(
        "serve", "Serve the OpenAI-compatible chat API, metrics and the step stream over HTTP");
    cmd->add_option("--model", opts->model,
                    "BF16 .gguf file, or model directory with config.json, model.safetensors and "
                    "tokenizer.model "
                    "or tokenizer.json")
        ->required()
        ->check(CLI::ExistingPath);
    cmd->add_option("--host", opts->host,
                    "Address to listen on; keep the loopback default, the server has no "
                    "authentication")
        ->capture_default_str();
    cmd->add_option("--port", opts->port, "Port to listen on")
        ->capture_default_str()
        ->check(CLI::Range(1, 65535));
    cmd->add_option("--max-batch", opts->max_batch, "Most sequences decoded together")
        ->capture_default_str()
        ->check(CLI::PositiveNumber);
    cmd->add_flag("--graphs", opts->graphs,
                  "Replay CUDA Graphs of the decode step (one per bucket of batch sizes up to "
                  "--max-batch, see --graph-steps)");
    cmd->add_option("--graph-steps", opts->graph_steps,
                    "Graph buckets per power of two of batch size, a power of two; 2 captures "
                    "1, 2, 3, 4, 6, 8, 12 and so on plus --max-batch, 1 only the powers of two")
        ->capture_default_str()
        ->check(CLI::PositiveNumber);
    cmd->add_option("--max-queue", opts->max_queue,
                    "Most requests waiting beyond --max-batch; past that a new request gets 429 "
                    "with Retry-After instead of a place in the queue")
        ->capture_default_str()
        ->check(CLI::Range(0, 4096));
    cmd->add_option("--token-budget", opts->token_budget,
                    "Chunked prefill: at most this many tokens per step, decode rows first and "
                    "prompts split across steps; at least --max-batch; 0 keeps whole-prompt "
                    "prefill steps (default: 512, or --max-batch if that is larger)")
        ->check(CLI::NonNegativeNumber);
    cmd->add_option("--speculate", opts->speculate,
                    "Speculative decoding by prompt lookup: guess up to this many next tokens per "
                    "sequence from an earlier place in its context and check them in the same "
                    "step, using only batch rows no sequence needs; the output does not change; "
                    "0 is off")
        ->capture_default_str()
        ->check(CLI::NonNegativeNumber);
    cmd->add_flag("--speculate-adaptive", opts->speculate_adaptive,
                  "With --speculate: each sequence starts at that many draft tokens, halves its "
                  "limit after a step that rejects one and doubles it back after a step that "
                  "accepts them all");
    cmd->add_flag("--no-prefix-cache", opts->no_prefix_cache,
                  "Turn off prefix caching: by default a request whose prompt starts with whole "
                  "blocks of tokens that are still in the KV cache reuses their keys and values "
                  "and prefills only the rest; the output does not change");
    cmd->add_option("--layer-times", opts->layer_times,
                    "Time every kernel of every layer on the GPU in one step out of this many and "
                    "send the times with that step on /v1/steps, for the dashboard's X-ray; a "
                    "timed step launches its kernels one by one instead of as a CUDA Graph; 0 is "
                    "off")
        ->capture_default_str()
        ->check(CLI::NonNegativeNumber);
    cmd->add_option("--gpu-memory-utilization", opts->gpu_memory_utilization,
                    "Share of the GPU's total memory this process may use, as in vLLM: the KV "
                    "cache gets the share minus what the process already holds after loading "
                    "the weights; 0 gives the KV cache 90% of the memory free after loading")
        ->capture_default_str()
        ->check(CLI::Range(0.0, 1.0));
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
    cmd->add_option("--cors-origin", opts->cors_origins,
                    "Origin allowed to call the server from a browser, such as "
                    "https://example.vercel.app; repeat for several (default: "
                    "http://localhost:3000 and https://llm-inference-engine-jz.vercel.app)");
    cmd->add_option("--allow-host", opts->allow_hosts,
                    "Extra name the server answers to in the Host header, on top of the loopback "
                    "names and --host; repeat for several. Any other name gets 403, which stops "
                    "DNS rebinding");
    cmd->add_option("--temperature", opts->defaults.temperature,
                    "Default temperature when a request sets none; 0 decodes greedily")
        ->capture_default_str()
        ->check(CLI::NonNegativeNumber);
    cmd->add_option("--top-k", opts->defaults.top_k,
                    "Default top-k when a request sets none; 0 is off")
        ->capture_default_str()
        ->check(CLI::NonNegativeNumber);
    cmd->add_option("--top-p", opts->defaults.top_p,
                    "Default top-p when a request sets none; 1 is off")
        ->capture_default_str()
        ->check(CLI::Range(0.0f, 1.0f));
    cmd->add_option("--max-tokens", opts->defaults.max_tokens,
                    "Default max_tokens when a request sets none, clamped to the context left")
        ->capture_default_str()
        ->check(CLI::PositiveNumber);
    cmd->callback([opts] { run(*opts); });
}

}  // namespace engine::app
