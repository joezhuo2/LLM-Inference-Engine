#pragma once

#include <cstdint>
#include <vector>

#include "engine/loader/gguf.h"

namespace engine {

struct DeepseekConfig {
    int hidden = 0;
    int layers = 0;
    int vocab = 0;
    int max_positions = 0;
    double rms_eps = 0.0;
    int bos_id = 0;
    int eos_id = 0;

    int heads = 0;
    int head_dim = 0;
    int q_rank = 0;
    int o_rank = 0;
    int o_groups = 0;
    int window = 0;

    int rope_dim = 0;
    double rope_theta = 0.0;
    double compressed_rope_theta = 0.0;
    double yarn_factor = 0.0;
    double yarn_beta_fast = 0.0;
    double yarn_beta_slow = 0.0;
    int yarn_original_positions = 0;

    std::vector<int> compress_ratios;
    std::vector<int> kv_source_layers;
    std::vector<int> index_source_layers;
    int index_heads = 0;
    int index_head_dim = 0;
    int index_top_k = 0;
    int candidate_source_layer = 0;
    int candidate_top_k_blocks = 0;
    int candidate_block_size = 0;

    int experts = 0;
    int experts_per_token = 0;
    int shared_experts = 0;
    int expert_intermediate = 0;
    double expert_scale = 0.0;
    double swiglu_limit = 0.0;

    int hyper_connections = 0;
    int sinkhorn_iterations = 0;
    double hyper_connection_eps = 0.0;

    std::vector<int> engram_layers;
    int engram_max_ngram = 0;
    int engram_heads = 0;
    int engram_head_dim = 0;
    int engram_pad_id = 0;
    std::vector<int64_t> engram_multipliers;
    std::vector<int64_t> engram_head_offsets;
    std::vector<int64_t> engram_head_sizes;
    std::vector<int> engram_token_map;
};

DeepseekConfig parse_deepseek_config(const GgufMetadata& metadata);

}  // namespace engine
