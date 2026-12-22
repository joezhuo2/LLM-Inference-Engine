#include <gtest/gtest.h>

#include <filesystem>
#include <string>

#include "engine/tokenizer/tokenizer.h"
#include "support/paths.h"
#include "support/tokenizer_golden.h"

class TokenizerGolden : public ::testing::TestWithParam<engine::test::TestModel> {};

TEST_P(TokenizerGolden, MatchesHuggingFace) {
    const auto model = engine::tokenizer_file(GetParam().dir);
    const auto golden = GetParam().golden / "tokenizer.json";
    if (!std::filesystem::exists(model)) GTEST_SKIP() << model << " not found";
    if (!std::filesystem::exists(golden))
        GTEST_SKIP() << golden << " not found, run scripts/tokenizer_golden.py";

    const engine::Tokenizer tok(model);
    engine::test::expect_tokenizer_golden(tok, golden);
}

INSTANTIATE_TEST_SUITE_P(Models, TokenizerGolden,
                         ::testing::Values(engine::test::tinyllama_model(),
                                           engine::test::qwen_model(),
                                           engine::test::tiny_olmoe_model()),
                         [](const auto& info) { return std::string(info.param.name); });
