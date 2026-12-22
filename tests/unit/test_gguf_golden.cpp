#include <gtest/gtest.h>

#include <cstdio>
#include <filesystem>
#include <fstream>
#include <nlohmann/json.hpp>
#include <string>
#include <vector>

#include "engine/loader/gguf.h"
#include "engine/model/deepseek_config.h"
#include "engine/tokenizer/tokenizer.h"
#include "support/paths.h"
#include "support/reference.h"
#include "support/safetensors_file.h"
#include "support/tokenizer_golden.h"

using nlohmann::json;

class V41Golden : public ::testing::Test {
protected:
    static void SetUpTestSuite() {
        if (std::filesystem::exists(engine::test::v41_gguf()))
            model = std::make_unique<engine::GgufModel>(engine::test::v41_gguf());
    }
    static void TearDownTestSuite() { model.reset(); }
    void SetUp() override {
        if (!model) GTEST_SKIP() << engine::test::v41_gguf() << " not found";
    }

    static std::filesystem::path golden(const char* name) {
        return engine::test::golden_dir() / "v41" / name;
    }

    static inline std::unique_ptr<engine::GgufModel> model;
};

TEST_F(V41Golden, FindsTheTensorsLlamaCppFinds) {
    if (!std::filesystem::exists(golden("gguf.json")))
        GTEST_SKIP() << golden("gguf.json") << " not found, run scripts/gguf_golden.py";
    const auto expected = json::parse(std::ifstream(golden("gguf.json"))).at("tensors");
    ASSERT_EQ(model->tensors().size(), expected.size());
    for (const auto& e : expected) {
        const auto name = e.at("name").get<std::string>();
        const auto& t = model->tensor(name);
        EXPECT_EQ(uint32_t(t.type), e.at("type").get<uint32_t>()) << name;
        EXPECT_EQ(t.shape, e.at("shape").get<std::vector<int64_t>>()) << name;
        EXPECT_EQ(t.file, e.at("file").get<size_t>()) << name;
        EXPECT_EQ(t.offset, e.at("offset").get<uint64_t>()) << name;
        EXPECT_EQ(t.bytes, e.at("bytes").get<uint64_t>()) << name;
        std::string head;
        for (const std::byte b : model->data(t).first(std::min<size_t>(16, t.bytes))) {
            char hex[3];
            std::snprintf(hex, sizeof(hex), "%02x", unsigned(b));
            head += hex;
        }
        EXPECT_EQ(head, e.at("head").get<std::string>()) << name;
    }
}

TEST_F(V41Golden, ReadsTheConfig) {
    const auto c = engine::parse_deepseek_config(model->metadata());
    EXPECT_EQ(c.hidden, 5120);
    EXPECT_EQ(c.layers, 40);
    EXPECT_EQ(c.vocab, 129280);
    EXPECT_EQ(c.heads, 64);
    EXPECT_EQ(c.head_dim, 512);
    EXPECT_EQ(c.experts, 384);
    EXPECT_EQ(c.experts_per_token, 6);
    EXPECT_EQ(c.compress_ratios.size(), 40u);
    EXPECT_EQ(c.index_source_layers, (std::vector<int>{2, 8, 14, 20, 24, 28, 32, 36}));
    EXPECT_EQ(c.engram_layers, (std::vector<int>{1, 14}));
    const int64_t rows = c.engram_head_offsets.back() + c.engram_head_sizes.back();
    EXPECT_EQ(model->tensor("per_layer_token_embd.weight").shape,
              (std::vector<int64_t>{rows, c.engram_head_dim}));
    EXPECT_EQ(model->tensor("blk.0.ffn_gate_exps.weight").shape,
              (std::vector<int64_t>{c.experts, c.expert_intermediate, c.hidden}));
}

TEST_F(V41Golden, TokenizesLikeHuggingFace) {
    if (!std::filesystem::exists(golden("tokenizer.json")))
        GTEST_SKIP() << golden("tokenizer.json") << " not found, run scripts/tokenizer_golden.py";
    engine::test::expect_tokenizer_golden(engine::Tokenizer(*model), golden("tokenizer.json"),
                                          {"<｜System｜>", "<｜User｜>", "<｜Assistant｜>"});
}

TEST_F(V41Golden, RendersPromptsLikeTheTemplate) {
    if (!std::filesystem::exists(golden("gguf.json")))
        GTEST_SKIP() << golden("gguf.json") << " not found, run scripts/gguf_golden.py";
    const engine::Tokenizer tok(*model);
    ASSERT_EQ(tok.chat_template(), engine::ChatTemplate::deepseek41);
    EXPECT_EQ(tok.bos_id(), 0);
    EXPECT_EQ(tok.eos_id(), 1);
    const auto cases = json::parse(std::ifstream(golden("gguf.json"))).at("chat");
    ASSERT_FALSE(cases.empty());
    for (const auto& c : cases) {
        std::vector<engine::ChatMessage> messages;
        for (const auto& m : c.at("messages")) messages.push_back({m.at("role"), m.at("content")});
        const std::string text = engine::chat_prompt(
            messages, c.at("add_generation_prompt"), tok.chat_template(),
            {.thinking = c.at("thinking"), .reasoning_effort = c.at("reasoning_effort")});
        EXPECT_EQ(text, c.at("text").get<std::string>());
        EXPECT_EQ(tok.encode(text, true).front(), tok.bos_id());
    }
}

TEST(OlmoeGguf, TokenizesLikeHuggingFace) {
    const auto gguf = engine::test::models_dir() / "tiny-olmoe-bf16.gguf";
    const auto golden = engine::test::golden_dir() / "olmoe" / "tokenizer.json";
    for (const auto& path : {gguf, golden})
        if (!std::filesystem::exists(path)) GTEST_SKIP() << path << " not found";
    const engine::Tokenizer tok(gguf);
    EXPECT_EQ(tok.chat_template(), engine::ChatTemplate::olmoe);
    EXPECT_EQ(tok.vocab_size(), 50304);
    EXPECT_EQ(tok.eos_id(), 50279);
    EXPECT_EQ(tok.bos_id(), 50279);
    engine::test::expect_tokenizer_golden(tok, golden);
}

TEST(OlmoeGguf, RendersPromptsLikeHuggingFace) {
    const auto model = engine::test::tiny_olmoe_model();
    if (const auto why = engine::test::reference_skip_reason(model); !why.empty())
        GTEST_SKIP() << why;
    const engine::Tokenizer tok(engine::tokenizer_file(model.dir));
    for (const auto& p : engine::test::load_reference_manifest(model)) {
        auto ids = engine::test::SafetensorsFile(p.file).read<int32_t>("input_ids");
        ids.resize(size_t(p.prompt_len));
        const auto text = engine::chat_prompt(p.messages, true, tok.chat_template());
        EXPECT_EQ(tok.encode(text, false), ids) << p.name;
    }
}
