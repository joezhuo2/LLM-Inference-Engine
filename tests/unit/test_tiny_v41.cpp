#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <map>
#include <string>
#include <vector>

#include "engine/loader/gguf.h"
#include "engine/model/deepseek_config.h"
#include "support/bf16.h"
#include "support/safetensors_file.h"

using Shape = std::vector<int64_t>;

namespace {

std::filesystem::path data_dir() {
    return std::filesystem::path(ENGINE_GOLDEN_DIR).parent_path() / "data";
}

bool contains(const std::vector<int>& layers, int layer) {
    return std::find(layers.begin(), layers.end(), layer) != layers.end();
}

std::map<std::string, Shape> expected_tensors(const engine::DeepseekConfig& c) {
    const int64_t hidden = c.hidden, heads = c.heads * c.head_dim, streams = c.hyper_connections;
    const int64_t mixes = streams * streams + 2 * streams;
    const int64_t engram = (c.engram_max_ngram - 1) * c.engram_heads * c.engram_head_dim;
    const int64_t index = c.index_heads * c.index_head_dim;
    const int64_t shared = c.shared_experts * c.expert_intermediate;
    std::map<std::string, Shape> t{
        {"token_embd.weight", {c.vocab, hidden}},
        {"output_norm.weight", {hidden}},
        {"output.weight", {c.vocab, hidden}},
        {"per_layer_token_embd.weight",
         {c.engram_head_offsets.back() + c.engram_head_sizes.back(), c.engram_head_dim}}};
    for (int i = 0; i < c.layers; ++i) {
        const std::string b = "blk." + std::to_string(i) + ".";
        t[b + "attn_norm.weight"] = {hidden};
        t[b + "attn_sinks.weight"] = {c.heads};
        t[b + "attn_q_a.weight"] = {c.q_rank, hidden};
        t[b + "attn_q_a_norm.weight"] = {c.q_rank};
        t[b + "attn_q_b.weight"] = {heads, c.q_rank};
        t[b + "attn_kv.weight"] = {c.head_dim, hidden};
        t[b + "attn_kv_a_norm.weight"] = {c.head_dim};
        t[b + "attn_output_a.weight"] = {c.o_groups * c.o_rank, heads / c.o_groups};
        t[b + "attn_output_b.weight"] = {hidden, c.o_groups * c.o_rank};
        for (const std::string part : {"attn", "ffn"}) {
            t[b + "hc_" + part + "_fn.weight"] = {mixes, streams * hidden};
            t[b + "hc_" + part + "_base.weight"] = {mixes};
            t[b + "hc_" + part + "_scale.weight"] = {3};
        }
        if (contains(c.kv_source_layers, i)) {
            t[b + "attn_compressor_kv.weight"] = {c.head_dim, hidden};
            t[b + "attn_compressor_norm.weight"] = {c.head_dim};
            if (c.compress_ratios[size_t(i)] > 1)
                t[b + "attn_compressor_gate.weight"] = {c.head_dim, hidden};
            t[b + "indexer.attn_k.weight"] = {c.index_head_dim, c.head_dim};
            t[b + "indexer.k_norm.weight"] = {c.index_head_dim};
        }
        if (contains(c.index_source_layers, i)) {
            t[b + "indexer.attn_q_b.weight"] = {index, c.q_rank};
            t[b + "indexer.proj.weight"] = {c.index_heads, hidden};
        }
        if (contains(c.engram_layers, i)) {
            t[b + "engram_kv.weight"] = {hidden * (streams + 1), engram};
            t[b + "engram_gate.weight"] = {streams, hidden};
        }
        t[b + "ffn_norm.weight"] = {hidden};
        t[b + "ffn_gate_inp.weight"] = {c.experts, hidden};
        t[b + "exp_probs_b.bias"] = {c.experts};
        t[b + "ffn_gate_exps.weight"] = {c.experts, c.expert_intermediate, hidden};
        t[b + "ffn_up_exps.weight"] = {c.experts, c.expert_intermediate, hidden};
        t[b + "ffn_down_exps.weight"] = {c.experts, hidden, c.expert_intermediate};
        t[b + "ffn_gate_shexp.weight"] = {shared, hidden};
        t[b + "ffn_up_shexp.weight"] = {shared, hidden};
        t[b + "ffn_down_shexp.weight"] = {hidden, shared};
    }
    return t;
}

class TinyV41 : public ::testing::Test {
protected:
    template <typename T>
    std::vector<T> weights(const std::string& name) const {
        const auto bytes = model.data(model.tensor(name));
        std::vector<T> out(bytes.size() / sizeof(T));
        std::memcpy(out.data(), bytes.data(), bytes.size());
        return out;
    }

    const engine::GgufModel model{data_dir() / "tiny-v41.gguf"};
    const engine::test::SafetensorsFile layers{data_dir() / "tiny-v41.layers.safetensors"};
    const engine::DeepseekConfig c = engine::parse_deepseek_config(model.metadata());
};

}  // namespace

TEST_F(TinyV41, HasEveryTensorOfTheConfig) {
    std::map<std::string, Shape> actual;
    for (const auto& [name, tensor] : model.tensors()) actual[name] = tensor.shape;
    EXPECT_EQ(actual, expected_tensors(c));
}

TEST_F(TinyV41, HasEveryLayerFromLlamaCpp) {
    const int64_t tokens = layers.entry("input_ids").shape.at(0);
    EXPECT_GT(tokens, c.window);
    const auto check = [&](const std::string& name, const Shape& shape) {
        SCOPED_TRACE(name);
        ASSERT_EQ(layers.entry(name).shape, shape);
        const auto values = layers.read<float>(name);
        EXPECT_TRUE(
            std::all_of(values.begin(), values.end(), [](float x) { return std::isfinite(x); }));
    };
    for (int i = 0; i < c.layers; ++i) {
        const std::string layer = "-" + std::to_string(i);
        for (const std::string name :
             {"attn_norm", "attn_out", "ffn_norm", "ffn_moe_out", "ffn_shexp"})
            check(name + layer, {tokens, c.hidden});
        check("ffn_moe_logits" + layer, {tokens, c.experts});
        check("l_out" + layer, {tokens, c.hyper_connections, c.hidden});
        if (!contains(c.engram_layers, i)) continue;
        check("engram_rows" + layer,
              {tokens, (c.engram_max_ngram - 1) * c.engram_heads * c.engram_head_dim});
        check("engram_out" + layer, {tokens, c.hyper_connections, c.hidden});
    }
}

TEST_F(TinyV41, EmbeddingsAndLogitsFollowFromTheWeights) {
    const auto ids = layers.read<int32_t>("input_ids");
    const auto table = weights<float>("token_embd.weight");
    const auto output = weights<uint16_t>("output.weight");
    const auto embd = layers.read<float>("embd");
    const auto norm = layers.read<float>("result_norm");
    const auto logits = layers.read<float>("result_output");
    const auto hidden = size_t(c.hidden), vocab = size_t(c.vocab);
    ASSERT_EQ(embd.size(), ids.size() * hidden);
    ASSERT_EQ(norm.size(), ids.size() * hidden);
    ASSERT_EQ(logits.size(), ids.size() * vocab);
    for (size_t t = 0; t < ids.size(); ++t) {
        for (size_t h = 0; h < hidden; ++h)
            ASSERT_EQ(embd[t * hidden + h], table[size_t(ids[t]) * hidden + h]) << t << ", " << h;
        for (size_t v = 0; v < vocab; ++v) {
            double sum = 0.0;
            for (size_t h = 0; h < hidden; ++h)
                sum += double(engine::test::from_bf16(output[v * hidden + h])) *
                       engine::test::round_bf16(norm[t * hidden + h]);
            ASSERT_NEAR(logits[t * vocab + v], sum, 1e-5) << t << ", " << v;
        }
    }
}
