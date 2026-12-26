#pragma once

#include <cstddef>
#include <memory>
#include <string>

#include "engine/runtime/weights.h"
#include "engine/server/backend.h"

namespace engine::server {

inline constexpr int kMaxServedContext = 2048;

struct GpuBackendOptions {
    int max_batch = 16;
    bool graphs = false;
    int graph_steps = 2;
    int token_budget = 0;
    int speculate = 0;
    bool speculate_adaptive = false;
    bool prefix_cache = false;
    double gpu_memory_utilization = 0.0;
    size_t free_at_start = 0;
    DType kv_dtype = DType::BF16;
    int layer_times = 0;
};

std::unique_ptr<Backend> make_gpu_backend(const DeviceWeights& weights,
                                          const GpuBackendOptions& options);

std::string gpu_name();

}  // namespace engine::server
