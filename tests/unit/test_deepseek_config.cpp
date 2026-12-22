#include <gtest/gtest.h>

#include <functional>
#include <map>
#include <stdexcept>
#include <string>

#include "engine/model/deepseek_config.h"

using engine::DeepseekConfig;
using engine::GgufMetadata;
using engine::GgufValue;
using engine::parse_deepseek_config;

namespace {

using Values = std::map<std::string, GgufValue>;
using Ints = std::vector<int64_t>;
using Reals = std::vector<double>;

Values small_model() {
    const auto n = [](int64_t v) { return GgufValue(v); };
    const auto s = [](std::string_view v) { return GgufValue(v); };
    Values v{
        {"embedding_length", n(64)},
        {"block_count", n(4)},
        {"context_length", n(1024)},
        {"attention.layer_norm_rms_epsilon", 1e-20},
        {"attention.head_count", n(8)},
        {"attention.head_count_kv", n(1)},
        {"attention.key_length", n(16)},
        {"attention.value_length", n(16)},
        {"attention.q_lora_rank", n(12)},
        {"attention.output_lora_rank", n(10)},
        {"attention.output_group_count", n(2)},
        {"attention.sliding_window", n(128)},
        {"rope.dimension_count", n(8)},
        {"rope.freq_base", 1e4},
        {"attention.compress_rope_freq_base", 1.6e5},
        {"rope.scaling.type", s("yarn")},
        {"rope.scaling.factor", 16.0},
        {"rope.scaling.yarn_beta_fast", 32.0},
        {"rope.scaling.yarn_beta_slow", 1.0},
        {"rope.scaling.original_context_length", n(256)},
        {"attention.compress_ratios", Ints{0, 2, 2, 1, 0}},
        {"attention.kv_source_layers", Ints{1, 3}},
        {"attention.indexer.source_layers", Ints{1, 3}},
        {"attention.indexer.head_count", n(4)},
        {"attention.indexer.key_length", n(6)},
        {"attention.indexer.top_k", n(7)},
        {"attention.indexer.candidate_source_layer", n(3)},
        {"attention.indexer.candidate_top_k_blocks", n(20)},
        {"attention.indexer.candidate_block_size", n(9)},
        {"expert_count", n(32)},
        {"expert_used_count", n(3)},
        {"expert_shared_count", n(1)},
        {"expert_gating_func", n(4)},
        {"expert_weights_norm", true},
        {"expert_weights_scale", 1.5},
        {"expert_feed_forward_length", n(24)},
        {"swiglu_clamp_exp", Reals(4, 10.0)},
        {"swiglu_clamp_shexp", Reals(4, 10.0)},
        {"hash_layer_count", n(0)},
        {"hyper_connection.count", n(4)},
        {"hyper_connection.sinkhorn_iterations", n(20)},
        {"hyper_connection.epsilon", 1e-6},
        {"ple.layers", Ints{1}},
        {"ple.ngram_size", n(3)},
        {"ple.heads_per_ngram", n(2)},
        {"embedding_length_per_layer_input", n(5)},
        {"ple.layer_multipliers", Ints{3, 5, 7}},
        {"ple.head_offsets", Ints{0, 11, 24, 41}},
        {"ple.head_vocab_sizes", Ints{11, 13, 17, 19}},
        {"engram.pad_token_id", n(2)},
        {"engram.token_map", Ints{0, 1, 2}},
    };
    Values out{{"general.architecture", s("deepseek41")},
               {"tokenizer.ggml.tokens", std::vector<std::string_view>{"a", "b", "c"}},
               {"tokenizer.ggml.bos_token_id", n(0)},
               {"tokenizer.ggml.eos_token_id", n(1)}};
    for (auto& [key, value] : v) out.emplace("deepseek41." + key, std::move(value));
    return out;
}

DeepseekConfig parse(const Values& values) {
    GgufMetadata metadata;
    for (const auto& [key, value] : values) metadata.add(key, value);
    return parse_deepseek_config(metadata);
}

}  // namespace

TEST(DeepseekConfig, ReadsEveryField) {
    const DeepseekConfig c = parse(small_model());
    EXPECT_EQ(c.hidden, 64);
    EXPECT_EQ(c.layers, 4);
    EXPECT_EQ(c.vocab, 3);
    EXPECT_EQ(c.eos_id, 1);
    EXPECT_EQ(c.head_dim, 16);
    EXPECT_EQ(c.q_rank, 12);
    EXPECT_EQ(c.o_rank, 10);
    EXPECT_EQ(c.o_groups, 2);
    EXPECT_EQ(c.rope_dim, 8);
    EXPECT_EQ(c.compressed_rope_theta, 1.6e5);
    EXPECT_EQ(c.yarn_original_positions, 256);
    EXPECT_EQ(c.compress_ratios, (std::vector<int>{0, 2, 2, 1}));
    EXPECT_EQ(c.index_head_dim, 6);
    EXPECT_EQ(c.candidate_block_size, 9);
    EXPECT_EQ(c.expert_intermediate, 24);
    EXPECT_EQ(c.swiglu_limit, 10.0);
    EXPECT_EQ(c.engram_head_dim, 5);
    EXPECT_EQ(c.engram_head_sizes, (Ints{11, 13, 17, 19}));
}

TEST(DeepseekConfig, NamesAMissingOrMistypedKey) {
    for (const auto& [key, value] : small_model()) {
        Values missing = small_model(), mistyped = small_model();
        missing.erase(key);
        mistyped[key] = std::vector<bool>{true};
        for (const Values& values : {missing, mistyped}) {
            try {
                parse(values);
                ADD_FAILURE() << key << " was accepted";
            } catch (const std::runtime_error& e) {
                EXPECT_NE(std::string(e.what()).find(key), std::string::npos) << e.what();
            }
        }
    }
}

TEST(DeepseekConfig, RejectsWhatTheEngineCannotRun) {
    const std::pair<const char*, GgufValue> cases[] = {
        {"general.architecture", std::string_view("deepseek4")},
        {"tokenizer.ggml.eos_token_id", int64_t{3}},
        {"deepseek41.embedding_length", int64_t{0}},
        {"deepseek41.embedding_length", int64_t{1} << 40},
        {"deepseek41.attention.head_count_kv", int64_t{2}},
        {"deepseek41.attention.value_length", int64_t{8}},
        {"deepseek41.attention.output_group_count", int64_t{3}},
        {"deepseek41.rope.dimension_count", int64_t{7}},
        {"deepseek41.rope.dimension_count", int64_t{18}},
        {"deepseek41.rope.freq_base", 0.0},
        {"deepseek41.rope.scaling.type", std::string_view("linear")},
        {"deepseek41.attention.compress_ratios", Ints{0, 2, 2}},
        {"deepseek41.attention.kv_source_layers", Ints{0, 3}},
        {"deepseek41.attention.kv_source_layers", Ints{3, 1}},
        {"deepseek41.attention.kv_source_layers", Ints{}},
        {"deepseek41.attention.indexer.source_layers", Ints{1, 4}},
        {"deepseek41.attention.indexer.candidate_source_layer", int64_t{4}},
        {"deepseek41.expert_gating_func", int64_t{2}},
        {"deepseek41.expert_weights_norm", false},
        {"deepseek41.expert_used_count", int64_t{33}},
        {"deepseek41.swiglu_clamp_exp", Reals{10.0, 10.0, 10.0, 9.0}},
        {"deepseek41.swiglu_clamp_shexp", Reals(4, 9.0)},
        {"deepseek41.hash_layer_count", int64_t{1}},
        {"deepseek41.ple.layer_multipliers", Ints{3, 5}},
        {"deepseek41.ple.head_offsets", Ints{0}},
        {"deepseek41.ple.head_vocab_sizes", Ints{11, 13, 17, 0}},
        {"deepseek41.engram.token_map", Ints{0, 1}},
    };
    for (const auto& [key, value] : cases) {
        Values values = small_model();
        values[key] = value;
        EXPECT_THROW(parse(values), std::runtime_error) << key;
    }
}
