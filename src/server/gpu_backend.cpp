#include "engine/server/gpu_backend.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <optional>
#include <stdexcept>
#include <utility>
#include <vector>

#include "engine/core/clock.h"
#include "engine/kv/cache_size.h"
#include "engine/runtime/decode_graphs.h"
#include "engine/runtime/device_buffer.h"
#include "engine/runtime/kv_cache.h"
#include "engine/runtime/op_timer.h"
#include "engine/runtime/paged_runner.h"
#include "engine/runtime/sampler.h"
#include "engine/runtime/serve.h"
#include "engine/sched/graph_buckets.h"

namespace engine::server {

namespace {

struct OwnedStream {
    cudaStream_t stream = nullptr;

    explicit OwnedStream(bool create) {
        if (create && cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) != cudaSuccess)
            throw std::runtime_error("cannot create a CUDA stream");
    }
    ~OwnedStream() {
        if (stream) cudaStreamDestroy(stream);
    }
    OwnedStream(const OwnedStream&) = delete;
    OwnedStream& operator=(const OwnedStream&) = delete;
};

SchedulerConfig scheduler_config(const ModelConfig& config, int num_blocks, int max_batch,
                                 int max_draft, bool adaptive_draft, bool prefix_cache) {
    return {.num_blocks = num_blocks,
            .block_size = kKvBlockSize,
            .max_batch = max_batch,
            .max_prefill_tokens = kMaxServedContext,
            .max_context = std::min(config.max_positions, kMaxServedContext),
            .eos_id = config.eos_id,
            .max_draft = max_draft,
            .adaptive_draft = adaptive_draft,
            .prefix_cache = prefix_cache};
}

int kv_blocks(const ModelConfig& config, const GpuBackendOptions& o) {
    if (o.gpu_memory_utilization <= 0.0)
        return kv_cache_blocks(config, kKvBlockSize, device_free_bytes(), kKvCacheFraction,
                               o.kv_dtype);
    size_t free = 0, total = 0;
    if (cudaMemGetInfo(&free, &total) != cudaSuccess)
        throw std::runtime_error("cannot read the GPU's memory");
    const double held = double(o.free_at_start) - double(free);
    const double budget = o.gpu_memory_utilization * double(total) - held;
    return kv_cache_blocks(config, kKvBlockSize, size_t(std::max(budget, 0.0)), 1.0, o.kv_dtype);
}

class GpuBackend final : public Backend {
public:
    GpuBackend(const DeviceWeights& w, const GpuBackendOptions& o)
        : config_(scheduler_config(w.config, kv_blocks(w.config, o), o.max_batch, o.speculate,
                                   o.speculate_adaptive, o.prefix_cache)),
          scheduler_(config_),
          stream_(o.graphs),
          cache_(w.config, config_.num_blocks, kKvBlockSize, o.kv_dtype),
          runner_(w.config, w.weights, cache_, std::max(config_.max_prefill_tokens, o.token_budget),
                  o.max_batch, config_.max_context, stream_.stream),
          sampler_(o.max_batch),
          next_(size_t(o.max_batch) * sizeof(int32_t)),
          token_budget_(o.token_budget),
          layer_times_(o.layer_times),
          timer_(stream_.stream) {
        if (!o.graphs) return;
        const auto start = Clock::now();
        const auto buckets = decode_graph_buckets(o.max_batch, o.graph_steps);
        graphs_.emplace(runner_, buckets);
        std::fprintf(stderr, "captured CUDA Graphs for %zu batch sizes in %.2f s\n", buckets.size(),
                     std::chrono::duration<double>(Clock::now() - start).count());
    }

    Scheduler& scheduler() override { return scheduler_; }
    int num_blocks() const override { return config_.num_blocks; }

    StepResult step() override {
        std::vector<StepTrace> trace;
        const bool timed = layer_times_ > 0 && steps_++ % layer_times_ == 0;
        StepResult result;
        result.finished =
            serve_step(scheduler_, runner_, sampler_, next_, nullptr, graphs_ ? &*graphs_ : nullptr,
                       &trace, token_budget_, timed ? &timer_ : nullptr);
        result.trace = std::move(trace.back());
        return result;
    }

private:
    SchedulerConfig config_;
    Scheduler scheduler_;
    OwnedStream stream_;
    KvCache cache_;
    PagedRunner runner_;
    Sampler sampler_;
    DeviceBuffer next_;
    std::optional<DecodeGraphs> graphs_;
    int token_budget_;
    int layer_times_;
    int64_t steps_ = 0;
    OpTimer timer_;
};

}  // namespace

std::unique_ptr<Backend> make_gpu_backend(const DeviceWeights& weights,
                                          const GpuBackendOptions& options) {
    if (options.max_batch < 1) throw std::invalid_argument("serve: --max-batch must be at least 1");
    if (options.token_budget > 0 && options.token_budget < options.max_batch)
        throw std::invalid_argument("serve: --token-budget must be at least --max-batch");
    if (options.graph_steps < 1 || (options.graph_steps & (options.graph_steps - 1)) != 0)
        throw std::invalid_argument("serve: --graph-steps must be a power of two");
    if (options.speculate < 0) throw std::invalid_argument("serve: --speculate must be at least 0");
    if (options.layer_times < 0)
        throw std::invalid_argument("serve: --layer-times must be at least 0");
    return std::make_unique<GpuBackend>(weights, options);
}

std::string gpu_name() {
    int device = 0;
    cudaDeviceProp prop{};
    if (cudaGetDevice(&device) != cudaSuccess ||
        cudaGetDeviceProperties(&prop, device) != cudaSuccess)
        return "unknown";
    return prop.name;
}

}  // namespace engine::server
