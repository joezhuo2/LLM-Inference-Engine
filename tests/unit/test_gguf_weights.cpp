#include <gtest/gtest.h>

#include <cstring>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

#include "engine/loader/gguf_weights.h"
#include "engine/loader/weight_layout.h"
#include "engine/model/config.h"
#include "support/bf16.h"
#include "support/gguf_bytes.h"
#include "support/temp_file.h"

using engine::GgmlType;
using engine::GgufModel;
using engine::GgufWeights;
using engine::ModelConfig;
using engine::test::GgufBytes;
using engine::test::raw;
using engine::test::TempFile;

namespace {

using Dims = std::vector<uint64_t>;

struct SmallTensor {
    Dims ggml_dims;
    GgmlType type = GgmlType::BF16;
};
using Tensors = std::map<std::string, SmallTensor>;
using Integers = std::map<std::string, uint32_t>;

constexpr uint64_t kHidden = 8, kKv = 4, kFf = 6, kVocab = 5, kExperts = 3;

Tensors tensors_of(bool experts) {
    Tensors t{
        {"token_embd.weight", {{kHidden, kVocab}}},
        {"output_norm.weight", {{kHidden}, GgmlType::F32}},
        {"output.weight", {{kHidden, kVocab}}},
        {"blk.0.attn_norm.weight", {{kHidden}, GgmlType::F32}},
        {"blk.0.attn_q.weight", {{kHidden, kHidden}}},
        {"blk.0.attn_k.weight", {{kHidden, kKv}}},
        {"blk.0.attn_v.weight", {{kHidden, kKv}}},
        {"blk.0.attn_output.weight", {{kHidden, kHidden}}},
        {"blk.0.ffn_norm.weight", {{kHidden}, GgmlType::F32}},
    };
    if (experts) {
        t["blk.0.attn_q_norm.weight"] = {{kHidden}, GgmlType::F32};
        t["blk.0.attn_k_norm.weight"] = {{kKv}, GgmlType::F32};
        t["blk.0.ffn_gate_inp.weight"] = {{kHidden, kExperts}, GgmlType::F32};
        t["blk.0.ffn_gate_exps.weight"] = {{kHidden, kFf, kExperts}};
        t["blk.0.ffn_up_exps.weight"] = {{kHidden, kFf, kExperts}};
        t["blk.0.ffn_down_exps.weight"] = {{kFf, kHidden, kExperts}};
    } else {
        t["blk.0.ffn_gate.weight"] = {{kHidden, kFf}};
        t["blk.0.ffn_up.weight"] = {{kHidden, kFf}};
        t["blk.0.ffn_down.weight"] = {{kFf, kHidden}};
    }
    return t;
}

Integers integers_of(bool experts) {
    Integers v{{"embedding_length", kHidden}, {"block_count", 1},
               {"attention.head_count", 2},   {"attention.head_count_kv", 1},
               {"feed_forward_length", kFf},  {"context_length", 32}};
    if (experts) v.insert({{"expert_count", kExperts}, {"expert_used_count", 2}});
    return v;
}

TempFile file_of(const std::string& arch, const Tensors& tensors, const Integers& integers) {
    GgufBytes g;
    g.string("general.architecture", arch)
        .strings("tokenizer.ggml.tokens", std::vector<std::string>(kVocab, "x"))
        .u32("tokenizer.ggml.bos_token_id", 1)
        .u32("tokenizer.ggml.eos_token_id", 2)
        .add(arch + ".attention.layer_norm_rms_epsilon", 6, raw(1e-5f));
    for (const auto& [key, value] : integers) g.u32(arch + "." + key, value);
    std::string data;
    uint16_t next = 0;
    for (const auto& [name, t] : tensors) {
        g.tensor(name, t.ggml_dims, t.type, data.size());
        const auto block = engine::ggml_block(t.type);
        uint64_t elements = 1;
        for (const uint64_t d : t.ggml_dims) elements *= d;
        for (uint64_t i = 0; i < elements / uint64_t(block.elements); ++i) {
            if (t.type == GgmlType::F32)
                data += raw(uint32_t(0x3F80 + next++) << 16);
            else if (t.type == GgmlType::BF16)
                data += raw(uint16_t(0x3F80 + next++));
            else
                data += std::string(size_t(block.bytes), 'q');
        }
        data.resize((data.size() + 31) / 32 * 32);
    }
    return TempFile(g.bytes(data), ".gguf");
}

struct Loaded {
    ModelConfig config;
    GgufWeights weights;
    std::vector<uint16_t> values(const std::string& name) const {
        const auto& t = weights.header.tensors.at(name);
        const auto bytes = t.offset < weights.converted_offset
                               ? file.subspan(t.offset, t.bytes)
                               : std::span(weights.converted)
                                     .subspan(t.offset - weights.converted_offset, t.bytes);
        std::vector<uint16_t> out(t.bytes / 2);
        std::memcpy(out.data(), bytes.data(), t.bytes);
        return out;
    }
    std::span<const std::byte> file;
};

Loaded load(const GgufModel& model) {
    Loaded l;
    l.config = engine::parse_gguf_config(model);
    l.weights = engine::map_gguf_weights(model, l.config);
    l.file = model.file(0);
    return l;
}

std::vector<uint16_t> stored(const GgufModel& model, const char* name) {
    const auto bytes = model.data(model.tensor(name));
    std::vector<uint16_t> out(bytes.size() / 2);
    std::memcpy(out.data(), bytes.data(), bytes.size());
    return out;
}

}  // namespace

TEST(GgufWeights, FillsTheLayoutOfADenseModel) {
    const auto file = file_of("llama", tensors_of(false), integers_of(false));
    const GgufModel model(file.path());
    const Loaded l = load(model);
    EXPECT_EQ(l.config.experts, 0);
    EXPECT_FALSE(l.config.tie_embeddings);
    EXPECT_EQ(l.config.rope_theta, 10000.0);
    EXPECT_EQ(l.weights.header.tensors.size(), 12u);
    EXPECT_NO_THROW(engine::plan_weight_layout(l.config, l.weights.header));
    EXPECT_EQ(l.values("model.layers.0.self_attn.v_proj.weight"),
              stored(model, "blk.0.attn_v.weight"));
}

TEST(GgufWeights, UndoesTheRotaryPairsOfLlama) {
    const auto file = file_of("llama", tensors_of(false), integers_of(false));
    const GgufModel model(file.path());
    const auto q = load(model).values("model.layers.0.self_attn.q_proj.weight");
    const auto from = stored(model, "blk.0.attn_q.weight");
    const int source[] = {0, 2, 1, 3, 4, 6, 5, 7};
    for (size_t row = 0; row < kHidden; ++row)
        for (size_t i = 0; i < kHidden; ++i)
            EXPECT_EQ(q[row * kHidden + i], from[size_t(source[row]) * kHidden + i]) << row;
}

TEST(GgufWeights, SplitsTheExpertsOfOlmoe) {
    const auto file = file_of("olmoe", tensors_of(true), integers_of(true));
    const GgufModel model(file.path());
    const Loaded l = load(model);
    EXPECT_EQ(l.config.experts, int(kExperts));
    EXPECT_EQ(l.config.experts_per_token, 2);
    EXPECT_TRUE(l.config.qk_norm);
    const auto layout = engine::plan_weight_layout(l.config, l.weights.header);
    ASSERT_EQ(layout.layers[0].experts.size(), kExperts);
    EXPECT_EQ(layout.layers[0].wgu.bytes, 0u);
    EXPECT_EQ(layout.layers[0].experts[1].wgu.shape, (std::vector<int64_t>{2 * kFf, kHidden}));
    EXPECT_EQ(layout.layers[0].router.shape, (std::vector<int64_t>{kExperts, kHidden}));

    EXPECT_EQ(l.values("model.layers.0.self_attn.q_proj.weight"),
              stored(model, "blk.0.attn_q.weight"));
    const auto down = stored(model, "blk.0.ffn_down_exps.weight");
    for (size_t e = 0; e < kExperts; ++e)
        EXPECT_EQ(l.values("model.layers.0.mlp.experts." + std::to_string(e) + ".down_proj.weight"),
                  (std::vector<uint16_t>(down.begin() + int64_t(e * kFf * kHidden),
                                         down.begin() + int64_t((e + 1) * kFf * kHidden))));
}

TEST(GgufWeights, RoundsF32ToTheNearestBf16) {
    for (const auto& [bits, expected] : {std::pair<uint32_t, uint16_t>{0x3F800000, 0x3F80},
                                         {0x3F808000, 0x3F80},
                                         {0x3F818000, 0x3F82},
                                         {0x3F808001, 0x3F81},
                                         {0xBF80FFFF, 0xBF81},
                                         {0x7F7FFFFF, 0x7F80},
                                         {0x80000000, 0x8000}}) {
        const TempFile file = [&] {
            GgufBytes g;
            g.string("general.architecture", "olmoe")
                .tensor("output_norm.weight", {1}, GgmlType::F32, 0);
            return TempFile(g.bytes(raw(bits)), ".gguf");
        }();
        const GgufModel model(file.path());
        const auto w = engine::map_gguf_weights(model, {});
        uint16_t value;
        std::memcpy(&value, w.converted.data(), 2);
        EXPECT_EQ(value, expected) << std::hex << bits;
    }
}

TEST(GgufWeights, RejectsWhatTheEngineCannotRun) {
    const auto rejects = [](const std::string& arch, const Tensors& tensors,
                            const Integers& integers) {
        const auto file = file_of(arch, tensors, integers);
        const GgufModel model(file.path());
        try {
            const Loaded l = load(model);
            engine::plan_weight_layout(l.config, l.weights.header);
        } catch (const std::runtime_error&) {
            return true;
        }
        return false;
    };
    const Tensors good = tensors_of(true);
    const Integers sizes = integers_of(true);
    ASSERT_FALSE(rejects("olmoe", good, sizes));
    EXPECT_TRUE(rejects("qwen2", good, sizes)) << "architecture";
    EXPECT_TRUE(rejects("llama", good, sizes)) << "experts in a llama file";
    for (const auto& [name, tensor] : good) {
        if (name == "output.weight") continue;
        Tensors missing = good;
        missing.erase(name);
        EXPECT_TRUE(rejects("olmoe", missing, sizes)) << "without " << name;
    }
    Tensors quantized = good;
    quantized["blk.0.ffn_up_exps.weight"] = {{256, kFf, kExperts}, GgmlType::Q2_K};
    EXPECT_TRUE(rejects("olmoe", quantized, sizes)) << "quantized";
    Tensors extra = good;
    extra["blk.0.attn_q.bias"] = {{kHidden}};
    EXPECT_TRUE(rejects("olmoe", extra, sizes)) << "unknown tensor";
    for (const auto& [key, value] :
         std::vector<std::pair<std::string, uint32_t>>{{"expert_count", 0},
                                                       {"expert_count", 4},
                                                       {"expert_used_count", 4},
                                                       {"expert_used_count", 0},
                                                       {"attention.key_length", 5},
                                                       {"block_count", 2}}) {
        Integers changed = sizes;
        changed[key] = value;
        EXPECT_TRUE(rejects("olmoe", good, changed)) << key << " = " << value;
    }
}
