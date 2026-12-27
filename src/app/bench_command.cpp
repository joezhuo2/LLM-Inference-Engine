#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <map>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "commands.h"
#include "engine/bench/chat_prompts.h"
#include "engine/bench/csv.h"
#include "engine/bench/metrics.h"
#include "engine/bench/trace.h"
#include "engine/bench/workload.h"
#include "engine/core/version.h"
#include "engine/kv/cache_size.h"
#include "engine/model/config.h"
#include "engine/tokenizer/text_stream.h"
#include "engine/tokenizer/tokenizer.h"

#if ENGINE_HAS_CUDA
#include <cuda_profiler_api.h>
#include <cuda_runtime.h>

#include "engine/runtime/bench.h"
#include "engine/runtime/decode_graphs.h"
#include "engine/runtime/draft_model.h"
#include "engine/runtime/kv_cache.h"
#include "engine/runtime/model_runner.h"
#include "engine/runtime/paged_runner.h"
#include "engine/runtime/sampler.h"
#include "engine/runtime/weights.h"
#include "engine/sched/graph_buckets.h"
#include "engine/sched/scheduler.h"
#endif

namespace engine::app {

namespace {

struct Options {
    std::filesystem::path model;
    int num_requests = 64;
    std::string prompt_len = "128";
    int shared_prefix = 0;
    std::string output_len = "256";
    double request_rate = 0.0;
    int max_batch = 0;
    bool graphs = false;
    int graph_steps = 2;
    std::optional<int> token_budget;
    int speculate = 0;
    bool speculate_adaptive = false;
    bool no_prefix_cache = false;
    std::filesystem::path draft_model;
    std::string prefill_attention = "flash";
    DType kv_dtype = DType::BF16;
    DType weight_dtype = DType::BF16;
    int warmup = 3;
    uint64_t seed = 0;
    float temperature = 0.0f;
    int top_k = 0;
    float top_p = 1.0f;
    bool stop_at_eos = false;
    bool profile = false;
    std::filesystem::path out;
    std::filesystem::path summary;
    std::filesystem::path trace;
    std::filesystem::path prompts;
};

#if ENGINE_HAS_CUDA
std::string format_range(LengthRange r) {
    return r.min == r.max ? std::to_string(r.min)
                          : std::to_string(r.min) + ":" + std::to_string(r.max);
}

struct OwnedStream {
    cudaStream_t stream = nullptr;

    OwnedStream() {
        if (cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) != cudaSuccess)
            throw std::runtime_error("cannot create a CUDA stream");
    }
    ~OwnedStream() { cudaStreamDestroy(stream); }
    OwnedStream(const OwnedStream&) = delete;
    OwnedStream& operator=(const OwnedStream&) = delete;
};

std::string utc_now() {
    const std::time_t now = std::time(nullptr);
    std::tm tm{};
    gmtime_r(&now, &tm);
    char buf[32];
    std::strftime(buf, sizeof buf, "%Y-%m-%dT%H:%M:%SZ", &tm);
    return buf;
}

std::ofstream open_csv(const std::filesystem::path& path) {
    if (path.has_parent_path()) std::filesystem::create_directories(path.parent_path());
    std::ofstream file(path);
    if (!file) throw std::runtime_error("cannot write " + path.string());
    return file;
}

std::string gpu_name() {
    int device = 0;
    cudaDeviceProp prop{};
    if (cudaGetDevice(&device) != cudaSuccess ||
        cudaGetDeviceProperties(&prop, device) != cudaSuccess)
        return "unknown";
    return prop.name;
}

void run(const Options& o) {
    if (std::string_view(ENGINE_BUILD_TYPE) != "Release")
        std::fprintf(stderr, "warning: this is a %s build; benchmark the release preset\n",
                     ENGINE_BUILD_TYPE);
    const ModelConfig config = load_model_config(o.model);
    WorkloadConfig wc{.num_requests = o.num_requests,
                      .prompt_len = parse_length_range(o.prompt_len),
                      .output_len = parse_length_range(o.output_len),
                      .vocab = config.vocab,
                      .bos_id = config.bos_id,
                      .eos_id = config.eos_id,
                      .request_rate = o.request_rate,
                      .seed = o.seed,
                      .params = {o.temperature, o.seed, o.top_k, o.top_p},
                      .shared_prefix = o.shared_prefix};
    std::optional<Tokenizer> tokenizer;
    if (!o.prompts.empty() || !o.trace.empty()) tokenizer.emplace(tokenizer_file(o.model));
    if (!o.prompts.empty()) {
        wc.prompts = load_chat_prompts(o.prompts, *tokenizer);
        const auto [shortest, longest] =
            std::minmax_element(wc.prompts.begin(), wc.prompts.end(),
                                [](const auto& a, const auto& b) { return a.size() < b.size(); });
        wc.prompt_len = {int(shortest->size()), int(longest->size())};
    }
    Workload workload = make_workload(wc);
    const int64_t longest_prompt = int64_t(wc.shared_prefix) + wc.prompt_len.max;
    const int64_t context = longest_prompt + wc.output_len.max - 1;
    if (context > config.max_positions)
        throw std::invalid_argument("the longest prompt plus output needs " +
                                    std::to_string(context) + " tokens of context; the model has " +
                                    std::to_string(config.max_positions));
    const auto summary_path =
        o.summary.empty() ? o.out.parent_path() /
                                (o.out.stem().string() + "_summary" + o.out.extension().string())
                          : o.summary;
    std::ofstream out = open_csv(o.out);
    std::ofstream summary_out = open_csv(summary_path);

    const DeviceWeights w = load_weights(o.model, nullptr, o.weight_dtype);
    const int32_t eos_id = o.stop_at_eos ? w.config.eos_id : -1;
    const bool batched = o.max_batch > 0;
    const int token_budget = token_budget_or_default(o.token_budget, o.max_batch);
    if (o.graphs && !batched)
        throw std::invalid_argument("--graphs needs --max-batch of at least 1");
    if (!o.trace.empty() && !batched)
        throw std::invalid_argument("--trace needs --max-batch of at least 1");
    if (token_budget > 0 && !batched)
        throw std::invalid_argument("--token-budget needs --max-batch of at least 1");
    if (token_budget > 0 && token_budget < o.max_batch)
        throw std::invalid_argument("--token-budget must be at least --max-batch");
    if (o.speculate > 0 && !batched)
        throw std::invalid_argument("--speculate needs --max-batch of at least 1");
    if (!o.draft_model.empty() && o.speculate < 1)
        throw std::invalid_argument("--draft-model needs --speculate of at least 1");
    if (o.prefill_attention != "flash" && !batched)
        throw std::invalid_argument("--prefill-attention needs --max-batch of at least 1");
    if (o.kv_dtype != DType::BF16 && !batched)
        throw std::invalid_argument("--kv-dtype needs --max-batch of at least 1");
    if (o.weight_dtype != DType::BF16 && !batched)
        throw std::invalid_argument("--weight-dtype needs --max-batch of at least 1");
    if (o.graph_steps < 1 || (o.graph_steps & (o.graph_steps - 1)) != 0)
        throw std::invalid_argument("--graph-steps must be a power of two");

    int num_blocks = 0;
    ServeStats stats;
    std::optional<ModelRunner> one_runner;
    std::optional<OwnedStream> owned_stream;
    std::optional<KvCache> cache;
    std::optional<PagedRunner> paged_runner;
    std::optional<Sampler> sampler;
    std::optional<DecodeGraphs> graphs;
    SchedulerConfig sc;
    std::optional<DeviceWeights> draft_weights;
    std::optional<DraftModel> draft;
    if (!o.draft_model.empty()) {
        draft_weights.emplace(load_weights(o.draft_model, nullptr));
        if (draft_weights->config.vocab != w.config.vocab)
            throw std::invalid_argument("--draft-model must have the vocabulary of --model");
        draft.emplace(*draft_weights, int(context), o.max_batch, nullptr);
    }
    if (batched) {
        num_blocks = kv_cache_blocks(w.config, kKvBlockSize, device_free_bytes(), kKvCacheFraction,
                                     o.kv_dtype);
        const int64_t max_prefill = std::max<int64_t>(longest_prompt, 2048);
        sc = {.num_blocks = num_blocks,
              .block_size = kKvBlockSize,
              .max_batch = o.max_batch,
              .max_prefill_tokens = int(max_prefill),
              .max_context = int(context),
              .eos_id = eos_id,
              .max_draft = o.speculate,
              .adaptive_draft = o.speculate_adaptive,
              .prefix_cache = !o.no_prefix_cache};
        if (o.graphs) owned_stream.emplace();
        cache.emplace(w.config, num_blocks, kKvBlockSize, o.kv_dtype);
        paged_runner.emplace(w.config, w.weights, *cache,
                             std::max<int64_t>(max_prefill, token_budget), o.max_batch, context,
                             o.graphs ? owned_stream->stream : nullptr);
        paged_runner->set_flash_prefill(o.prefill_attention == "flash" &&
                                        o.kv_dtype == DType::BF16);
        sampler.emplace(o.max_batch);
        if (o.graphs)
            graphs.emplace(*paged_runner, decode_graph_buckets(o.max_batch, o.graph_steps));
    } else {
        one_runner.emplace(w.config, w.weights, longest_prompt, context, nullptr);
    }
    std::vector<StepTrace> steps;
    const auto drive = [&](Workload& load, Clock::time_point start, bool timed) {
        if (!batched) {
            run_one_at_a_time(*one_runner, load, eos_id, start);
            return ServeStats{};
        }
        Scheduler scheduler(sc);
        if (draft)
            scheduler.set_draft_source([&](SeqId id, std::span<const int32_t> tokens, int want) {
                return draft->propose(id, tokens, want);
            });
        return run_batched(scheduler, *paged_runner, *sampler, load, start,
                           graphs ? &*graphs : nullptr,
                           timed && !o.trace.empty() ? &steps : nullptr, token_budget);
    };
    if (o.warmup > 0) {
        WorkloadConfig warm = wc;
        warm.num_requests = o.warmup;
        warm.request_rate = 0.0;
        warm.seed = o.seed + 1;
        Workload warmup = make_workload(warm);
        drive(warmup, Clock::now(), false);
    }

    if (o.profile) cudaProfilerStart();
    const auto start = Clock::now();
    stats = drive(workload, start, true);
    if (o.profile) {
        cudaDeviceSynchronize();
        cudaProfilerStop();
    }
    Clock::time_point end = start;
    std::vector<RequestMetrics> metrics;
    int64_t preemptions = 0;
    for (const auto& r : workload.requests) {
        metrics.push_back(request_metrics(r, start));
        preemptions += r.preemptions;
        end = std::max(end, r.finished);
    }
    const Summary s = summarize(metrics, std::chrono::duration<double>(end - start).count());
    const uint64_t weight_bytes =
        w.stats.bytes -
        (w.weights.embed.data == w.weights.lm_head.data ? 0 : w.weights.embed.bytes());
    const double bandwidth = double(weight_bytes) / s.tpot_s.p50 / 1e9;
    const double hit_rate =
        stats.prefix.prefill > 0 ? double(stats.prefix.cached) / double(stats.prefix.prefill) : 0.0;

    write_request_csv(out, metrics);
    CsvFields fields = {
        {"version", std::string(version())},
        {"date", utc_now()},
        {"gpu", gpu_name()},
        {"build", ENGINE_BUILD_TYPE},
        {"model", o.model.filename().empty() ? o.model.parent_path().filename().string()
                                             : o.model.filename().string()},
        {"driver", !batched   ? "one_at_a_time"
                   : o.graphs ? "batched_graphs"
                              : "batched"},
        {"max_batch", std::to_string(batched ? o.max_batch : 1)},
        {"num_requests", std::to_string(o.num_requests)},
        {"prompt_len", format_range(wc.prompt_len)},
        {"output_len", format_range(wc.output_len)},
        {"request_rate", csv_number(o.request_rate)},
        {"warmup", std::to_string(o.warmup)},
        {"seed", std::to_string(o.seed)},
        {"temperature", csv_number(o.temperature)},
        {"top_k", std::to_string(o.top_k)},
        {"top_p", csv_number(o.top_p)},
        {"stop_at_eos", o.stop_at_eos ? "1" : "0"},
        {"shared_prefix", std::to_string(wc.shared_prefix)},
    };
    for (auto& field : summary_fields(s)) fields.push_back(std::move(field));
    if (batched) {
        fields.emplace_back("kv_blocks", std::to_string(num_blocks));
        fields.emplace_back("peak_kv_blocks", std::to_string(num_blocks - stats.min_free_blocks));
        fields.emplace_back("steps", std::to_string(stats.steps));
        fields.emplace_back("prefill_steps", std::to_string(stats.prefill_steps));
        fields.emplace_back("preemptions", std::to_string(preemptions));
        fields.emplace_back("token_budget", std::to_string(token_budget));
        fields.emplace_back("graph_steps", std::to_string(o.graphs ? o.graph_steps : 0));
        fields.emplace_back("prefill_attention", paged_runner->flash_prefill() ? "flash" : "paged");
        fields.emplace_back("kv_dtype", o.kv_dtype == DType::BF16 ? "bf16" : "fp8");
        fields.emplace_back("weight_dtype", o.weight_dtype == DType::BF16 ? "bf16" : "fp8");
        fields.emplace_back("speculate", std::to_string(o.speculate));
        fields.emplace_back("speculate_adaptive", o.speculate_adaptive ? "1" : "0");
        fields.emplace_back("draft_model", o.draft_model.filename().string());
        fields.emplace_back("drafted", std::to_string(stats.drafted));
        fields.emplace_back("draft_accepted", std::to_string(stats.accepted));
        fields.emplace_back("prefix_cache", o.no_prefix_cache ? "0" : "1");
        fields.emplace_back("prefill_tokens", std::to_string(stats.prefix.prefill));
        fields.emplace_back("cached_tokens", std::to_string(stats.prefix.cached));
        fields.emplace_back("prefix_hit_rate", csv_number(hit_rate));
        fields.emplace_back("decode_weight_bytes", std::to_string(weight_bytes));
    } else {
        fields.emplace_back("decode_weight_bytes", std::to_string(weight_bytes));
        fields.emplace_back("bandwidth_gb_s", csv_number(bandwidth));
    }
    write_csv_row(summary_out, fields);
    if (!o.trace.empty()) {
        nlohmann::ordered_json meta;
        for (const auto& [key, value] : fields) {
            if (key == "version")
                meta["engine_version"] = value;
            else if (key == "date" || key == "gpu" || key == "build" || key == "model" ||
                     key == "prompt_len" || key == "output_len")
                meta[key] = value;
        }
        meta["max_batch"] = o.max_batch;
        meta["graphs"] = o.graphs;
        meta["graph_steps"] = o.graphs ? o.graph_steps : 0;
        meta["token_budget"] = token_budget;
        meta["speculate"] = o.speculate;
        meta["speculate_adaptive"] = o.speculate_adaptive;
        meta["draft_model"] = o.draft_model.filename().string();
        meta["prefix_cache"] = !o.no_prefix_cache;
        meta["shared_prefix"] = wc.shared_prefix;
        meta["kv_blocks"] = num_blocks;
        meta["block_size"] = kKvBlockSize;
        meta["num_requests"] = o.num_requests;
        meta["request_rate"] = o.request_rate;
        meta["temperature"] = o.temperature;
        meta["top_k"] = o.top_k;
        meta["top_p"] = o.top_p;
        meta["seed"] = o.seed;
        meta["prompts"] = o.prompts.empty() ? "random" : o.prompts.filename().string();
        std::map<SeqId, TextStream> streams;
        const auto text = [&](SeqId seq, int32_t token) {
            if (token == w.config.eos_id) return std::string();
            return streams.try_emplace(seq, *tokenizer).first->second.push(token);
        };
        std::ofstream trace_out = open_csv(o.trace);
        trace_out << trace_json(std::move(meta), workload.requests, steps, start, text).dump()
                  << '\n';
        trace_out.close();
        if (!trace_out) throw std::runtime_error("writing " + o.trace.string() + " failed");
    }
    out.close();
    summary_out.close();
    if (!out || !summary_out) throw std::runtime_error("writing the CSV files failed");

    std::fprintf(stderr,
                 "%lld requests, %lld output tokens in %.2f s: %.1f tokens/s\n"
                 "TTFT p50 %.1f ms, p90 %.1f ms; TPOT p50 %.2f ms (%.1f tokens/s per request)\n",
                 static_cast<long long>(s.requests), static_cast<long long>(s.output_tokens),
                 s.wall_s, s.output_throughput, s.ttft_s.p50 * 1e3, s.ttft_s.p90 * 1e3,
                 s.tpot_s.p50 * 1e3, 1.0 / s.tpot_s.p50);
    if (batched)
        std::fprintf(stderr, "peak KV blocks %d of %d, %lld preemptions\n",
                     num_blocks - stats.min_free_blocks, num_blocks,
                     static_cast<long long>(preemptions));
    if (batched && o.speculate > 0)
        std::fprintf(
            stderr, "%d steps; %lld draft tokens, %lld accepted (%.1f%%); %.2f tokens per step\n",
            stats.steps, static_cast<long long>(stats.drafted),
            static_cast<long long>(stats.accepted),
            stats.drafted > 0 ? 100.0 * double(stats.accepted) / double(stats.drafted) : 0.0,
            double(s.output_tokens) / double(stats.steps));
    if (batched && !o.no_prefix_cache)
        std::fprintf(stderr, "prefix cache: %lld of %lld prefill tokens cached (%.1f%%)\n",
                     static_cast<long long>(stats.prefix.cached),
                     static_cast<long long>(stats.prefix.prefill), 100.0 * hit_rate);
    if (!batched) std::fprintf(stderr, "%.1f GB/s of weights\n", bandwidth);
    std::fprintf(stderr, "wrote %s and %s\n", o.out.c_str(), summary_path.c_str());
    if (!o.trace.empty())
        std::fprintf(stderr, "wrote %zu steps to %s\n", steps.size(), o.trace.c_str());
}
#else
void run(const Options&) {
    throw std::runtime_error("bench needs a CUDA build");
}
#endif

}  // namespace

void add_bench_command(CLI::App& app) {
    auto opts = std::make_shared<Options>();
    CLI::App* cmd = app.add_subcommand(
        "bench", "Serve a synthetic workload and write per-request and summary CSVs");
    cmd->add_option("--model", opts->model,
                    "BF16 .gguf file, or model directory with config.json, model.safetensors and "
                    "tokenizer.model "
                    "or tokenizer.json")
        ->required()
        ->check(CLI::ExistingPath);
    cmd->add_option("--max-batch", opts->max_batch,
                    "Serve through the paged runner with at most this many concurrent sequences; "
                    "0 runs requests one at a time on the contiguous runner")
        ->capture_default_str()
        ->check(CLI::NonNegativeNumber);
    cmd->add_flag("--graphs", opts->graphs,
                  "Replay CUDA Graphs of the decode step (one per bucket of batch sizes up to "
                  "--max-batch, see --graph-steps); needs --max-batch");
    cmd->add_option("--graph-steps", opts->graph_steps,
                    "Graph buckets per power of two of batch size, a power of two; 2 captures "
                    "1, 2, 3, 4, 6, 8, 12 and so on plus --max-batch, 1 only the powers of two")
        ->capture_default_str()
        ->check(CLI::PositiveNumber);
    cmd->add_option("--token-budget", opts->token_budget,
                    "Chunked prefill: at most this many tokens per step, decode rows first and "
                    "prompts split across steps; at least --max-batch; 0 keeps whole-prompt "
                    "prefill steps (default: 512, or --max-batch if that is larger)")
        ->check(CLI::NonNegativeNumber);
    cmd->add_option("--speculate", opts->speculate,
                    "Speculative decoding by prompt lookup: guess up to this many next tokens per "
                    "sequence from an earlier place in its context and check them in the same "
                    "step, using only batch rows no sequence needs; the output does not change; "
                    "0 is off; needs --max-batch")
        ->capture_default_str()
        ->check(CLI::NonNegativeNumber);
    cmd->add_option("--draft-model", opts->draft_model,
                    "With --speculate: take the guesses from this smaller model with the same "
                    "vocabulary (a model directory) instead of from the context")
        ->check(CLI::ExistingDirectory);
    cmd->add_flag("--speculate-adaptive", opts->speculate_adaptive,
                  "With --speculate: each sequence starts at that many draft tokens, halves its "
                  "limit after a step that rejects one and doubles it back after a step that "
                  "accepts them all");
    cmd->add_flag("--no-prefix-cache", opts->no_prefix_cache,
                  "Turn off prefix caching (with --max-batch): by default a request whose prompt "
                  "starts with whole blocks of tokens that are still in the KV cache reuses their "
                  "keys and values and prefills only the rest");
    cmd->add_option("--prefill-attention", opts->prefill_attention,
                    "Attention kernel for prefill rows: flash runs them through "
                    "flash_attention_prefill, paged through the per-row decode kernels as before "
                    "2026-11-10; paged needs --max-batch")
        ->capture_default_str()
        ->check(CLI::IsMember({"paged", "flash"}));
    cmd->add_option_function<std::string>(
           "--kv-dtype",
           [opts](const std::string& name) { opts->kv_dtype = kStorageDtypes.at(name); },
           "Type of the cached keys and values: bf16, or fp8 for half the bytes and twice "
           "the cached tokens, with slower prefill and slightly different logits; needs "
           "--max-batch")
        ->default_str("bf16")
        ->check(CLI::IsMember({"bf16", "fp8"}));
    cmd->add_option_function<std::string>(
           "--weight-dtype",
           [opts](const std::string& name) { opts->weight_dtype = kStorageDtypes.at(name); },
           "Type of the weight matrices: bf16, or fp8 for half the bytes per decoded token, "
           "with slower prefill and large batches and slightly different logits")
        ->default_str("bf16")
        ->check(CLI::IsMember({"bf16", "fp8"}));
    cmd->add_option("--num-requests", opts->num_requests, "Requests to time")
        ->capture_default_str()
        ->check(CLI::PositiveNumber);
    cmd->add_option("--prompt-len", opts->prompt_len,
                    "Prompt tokens, BOS included: N, or MIN:MAX drawn uniformly per request")
        ->capture_default_str();
    cmd->add_option("--shared-prefix", opts->shared_prefix,
                    "Start every random prompt with the same N tokens (BOS and N - 1 random ones, "
                    "like a shared system prompt) followed by its own --prompt-len random tokens")
        ->capture_default_str()
        ->check(CLI::NonNegativeNumber);
    cmd->add_option(
           "--prompts", opts->prompts,
           "Chat prompts JSON in the format of scripts/prompts.json; request i uses prompt "
           "i modulo their number, and --prompt-len is ignored")
        ->check(CLI::ExistingFile);
    cmd->add_option("--output-len", opts->output_len,
                    "Tokens to generate: N, or MIN:MAX drawn uniformly per request")
        ->capture_default_str();
    cmd->add_option("--request-rate", opts->request_rate,
                    "Poisson arrivals per second; 0 submits every request at once")
        ->capture_default_str()
        ->check(CLI::NonNegativeNumber);
    cmd->add_option("--warmup", opts->warmup, "Untimed requests to run first")
        ->capture_default_str()
        ->check(CLI::NonNegativeNumber);
    cmd->add_option("--seed", opts->seed,
                    "Seed for the prompts, lengths and arrivals; request i samples with seed + i")
        ->capture_default_str();
    cmd->add_option("--temperature", opts->temperature,
                    "Sample from softmax(logits / temperature); 0 decodes greedily")
        ->capture_default_str()
        ->check(CLI::NonNegativeNumber);
    cmd->add_option("--top-k", opts->top_k,
                    "When sampling, keep the k most likely tokens; 0 is off")
        ->capture_default_str()
        ->check(CLI::NonNegativeNumber);
    cmd->add_option("--top-p", opts->top_p,
                    "When sampling, keep the most likely tokens whose probability reaches p; 1 is "
                    "off")
        ->capture_default_str()
        ->check(CLI::Range(0.0f, 1.0f));
    cmd->add_flag("--stop-at-eos", opts->stop_at_eos,
                  "End a request at EOS instead of always generating its full output length");
    cmd->add_flag("--profile", opts->profile,
                  "Call cudaProfilerStart and cudaProfilerStop around the timed run, for nsys "
                  "--capture-range=cudaProfilerApi and ncu --profile-from-start off");
    cmd->add_option("--out", opts->out, "Per-request CSV to write, for example results/b1.csv")
        ->required();
    cmd->add_option("--summary", opts->summary,
                    "Summary CSV to write (default: the --out name with _summary added)");
    cmd->add_option("--trace", opts->trace,
                    "Trace JSON of every step of the timed run (docs/api.md); needs --max-batch");
    cmd->callback([opts] { run(*opts); });
}

}  // namespace engine::app
