#include "engine/model/deepseek_config.h"

#include <algorithm>
#include <functional>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>

namespace engine {

namespace {

constexpr int64_t kSqrtSoftplusGating = 4;

[[noreturn]] void fail(const std::string& what) {
    throw std::runtime_error("config: " + what);
}

std::string full(const char* key) {
    return std::string("deepseek41.") + key;
}

int to_int(int64_t value, int64_t low, const std::string& key) {
    if (value < low || value > std::numeric_limits<int>::max())
        fail("'" + key + "' is out of range");
    return int(value);
}

class Fields {
public:
    explicit Fields(const GgufMetadata& metadata) : metadata_(metadata) {}

    int positive(const char* key) const {
        return to_int(metadata_.get<int64_t>(full(key)), 1, full(key));
    }

    double positive_real(const char* key) const {
        const double value = metadata_.get<double>(full(key));
        if (!(value > 0.0)) fail("'" + full(key) + "' must be positive");
        return value;
    }

    std::vector<int> list(const char* key) const {
        std::vector<int> out;
        for (const int64_t v : integers(key)) out.push_back(to_int(v, 0, full(key)));
        return out;
    }

    const std::vector<int64_t>& integers(const char* key) const {
        return metadata_.get<std::vector<int64_t>>(full(key));
    }

    std::vector<int> layer_list(const char* key, int layers) const {
        std::vector<int> out = list(key);
        if (out.empty() ||
            std::adjacent_find(out.begin(), out.end(), std::greater_equal<>()) != out.end())
            fail("'" + full(key) + "' must be increasing layers");
        if (out.back() >= layers) fail("'" + full(key) + "' names a layer the model lacks");
        return out;
    }

    template <typename T>
    void require(const char* key, const T& expected) const {
        if (metadata_.get<T>(full(key)) != expected)
            fail("unsupported value for '" + full(key) + "'");
    }

private:
    const GgufMetadata& metadata_;
};

int token_id(const GgufMetadata& metadata, const std::string& key, int vocab) {
    const int id = to_int(metadata.get<int64_t>(key), 0, key);
    if (id >= vocab) fail("'" + key + "' is outside the vocabulary");
    return id;
}

double uniform_limit(const GgufMetadata& metadata, int layers) {
    const auto& experts = metadata.get<std::vector<double>>(full("swiglu_clamp_exp"));
    const auto& shared = metadata.get<std::vector<double>>(full("swiglu_clamp_shexp"));
    if (experts.size() != size_t(layers) || shared != experts || !(experts.front() > 0.0) ||
        std::count(experts.begin(), experts.end(), experts.front()) != layers)
        fail("the SwiGLU limits must be one positive value for every layer");
    return experts.front();
}

}  // namespace

DeepseekConfig parse_deepseek_config(const GgufMetadata& metadata) {
    if (metadata.get<std::string_view>("general.architecture") != "deepseek41")
        fail("only the architecture 'deepseek41' is supported");
    const Fields f(metadata);
    f.require<int64_t>("attention.head_count_kv", 1);
    f.require<std::string_view>("rope.scaling.type", "yarn");
    f.require<int64_t>("expert_gating_func", kSqrtSoftplusGating);
    f.require("expert_weights_norm", true);
    f.require<int64_t>("hash_layer_count", 0);

    DeepseekConfig c;
    c.hidden = f.positive("embedding_length");
    c.layers = f.positive("block_count");
    c.vocab = int(metadata.get<std::vector<std::string_view>>("tokenizer.ggml.tokens").size());
    c.max_positions = f.positive("context_length");
    c.rms_eps = f.positive_real("attention.layer_norm_rms_epsilon");
    c.bos_id = token_id(metadata, "tokenizer.ggml.bos_token_id", c.vocab);
    c.eos_id = token_id(metadata, "tokenizer.ggml.eos_token_id", c.vocab);

    c.heads = f.positive("attention.head_count");
    c.head_dim = f.positive("attention.key_length");
    f.require<int64_t>("attention.value_length", c.head_dim);
    c.q_rank = f.positive("attention.q_lora_rank");
    c.o_rank = f.positive("attention.output_lora_rank");
    c.o_groups = f.positive("attention.output_group_count");
    if (c.heads % c.o_groups != 0) fail("the output groups must divide the heads");
    c.window = f.positive("attention.sliding_window");

    c.rope_dim = f.positive("rope.dimension_count");
    if (c.rope_dim % 2 != 0 || c.rope_dim > c.head_dim)
        fail("'deepseek41.rope.dimension_count' must be even and fit in a head");
    c.rope_theta = f.positive_real("rope.freq_base");
    c.compressed_rope_theta = f.positive_real("attention.compress_rope_freq_base");
    c.yarn_factor = f.positive_real("rope.scaling.factor");
    c.yarn_beta_fast = f.positive_real("rope.scaling.yarn_beta_fast");
    c.yarn_beta_slow = f.positive_real("rope.scaling.yarn_beta_slow");
    c.yarn_original_positions = f.positive("rope.scaling.original_context_length");

    c.compress_ratios = f.list("attention.compress_ratios");
    if (c.compress_ratios.size() < size_t(c.layers))
        fail("'deepseek41.attention.compress_ratios' must cover every layer");
    c.compress_ratios.resize(size_t(c.layers));
    c.kv_source_layers = f.layer_list("attention.kv_source_layers", c.layers);
    c.index_source_layers = f.layer_list("attention.indexer.source_layers", c.layers);
    for (const auto& sources : {c.kv_source_layers, c.index_source_layers})
        for (const int layer : sources)
            if (c.compress_ratios[size_t(layer)] == 0)
                fail("source layer " + std::to_string(layer) + " does not compress its KV");
    c.index_heads = f.positive("attention.indexer.head_count");
    c.index_head_dim = f.positive("attention.indexer.key_length");
    c.index_top_k = f.positive("attention.indexer.top_k");
    c.candidate_source_layer = f.positive("attention.indexer.candidate_source_layer");
    if (c.candidate_source_layer >= c.layers) fail("the candidate source layer does not exist");
    c.candidate_top_k_blocks = f.positive("attention.indexer.candidate_top_k_blocks");
    c.candidate_block_size = f.positive("attention.indexer.candidate_block_size");

    c.experts = f.positive("expert_count");
    c.experts_per_token = f.positive("expert_used_count");
    if (c.experts_per_token > c.experts) fail("a token cannot use more experts than there are");
    c.shared_experts = f.positive("expert_shared_count");
    c.expert_intermediate = f.positive("expert_feed_forward_length");
    c.expert_scale = f.positive_real("expert_weights_scale");
    c.swiglu_limit = uniform_limit(metadata, c.layers);

    c.hyper_connections = f.positive("hyper_connection.count");
    c.sinkhorn_iterations = f.positive("hyper_connection.sinkhorn_iterations");
    c.hyper_connection_eps = f.positive_real("hyper_connection.epsilon");

    c.engram_layers = f.layer_list("ple.layers", c.layers);
    c.engram_max_ngram = f.positive("ple.ngram_size");
    if (c.engram_max_ngram < 2) fail("'deepseek41.ple.ngram_size' must be at least 2");
    c.engram_heads = f.positive("ple.heads_per_ngram");
    c.engram_head_dim = f.positive("embedding_length_per_layer_input");
    c.engram_pad_id = token_id(metadata, full("engram.pad_token_id"), c.vocab);
    c.engram_multipliers = f.integers("ple.layer_multipliers");
    c.engram_head_offsets = f.integers("ple.head_offsets");
    c.engram_head_sizes = f.integers("ple.head_vocab_sizes");
    c.engram_token_map = f.list("engram.token_map");
    const size_t ngrams = c.engram_layers.size() * size_t(c.engram_max_ngram);
    const size_t tables =
        c.engram_layers.size() * size_t(c.engram_max_ngram - 1) * size_t(c.engram_heads);
    if (c.engram_multipliers.size() != ngrams || c.engram_head_offsets.size() != tables ||
        c.engram_head_sizes.size() != tables || c.engram_token_map.size() != size_t(c.vocab))
        fail("the engram tables do not match the layers, n-grams, heads and vocabulary");
    if (std::any_of(c.engram_head_sizes.begin(), c.engram_head_sizes.end(),
                    [](int64_t n) { return n < 2; }))
        fail("'deepseek41.ple.head_vocab_sizes' must be at least 2");
    return c;
}

}  // namespace engine
