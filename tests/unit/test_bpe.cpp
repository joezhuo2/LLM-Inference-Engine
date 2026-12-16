#include <gtest/gtest.h>

#include <cstdint>
#include <filesystem>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "engine/tokenizer/bpe.h"
#include "engine/tokenizer/chat.h"
#include "engine/tokenizer/tokenizer.h"
#include "support/paths.h"
#include "support/temp_file.h"

using engine::ChatMessage;
using engine::ChatTemplate;
using engine::replace_invalid_utf8;
using engine::split_for_bpe;
using engine::Tokenizer;
using Ids = std::vector<int32_t>;
using Words = std::vector<std::string_view>;

namespace {

class QwenTokenizerTest : public ::testing::Test {
protected:
    void SetUp() override {
        const auto path = engine::test::qwen_dir() / "tokenizer.json";
        if (!std::filesystem::exists(path)) GTEST_SKIP() << path << " not found";
        tok.emplace(path);
    }

    std::optional<Tokenizer> tok;
};

}  // namespace

TEST(SplitForBpe, FollowsTheQwenPattern) {
    EXPECT_EQ(split_for_bpe("Hello world"), (Words{"Hello", " world"}));
    EXPECT_EQ(split_for_bpe("I'll don'T"), (Words{"I", "'ll", " don", "'T"}));
    EXPECT_EQ(split_for_bpe("1234"), (Words{"1", "2", "3", "4"}));
    EXPECT_EQ(split_for_bpe(" 12"), (Words{" ", "1", "2"}));
    EXPECT_EQ(split_for_bpe("a  b"), (Words{"a", " ", " b"}));
    EXPECT_EQ(split_for_bpe("a \n\n  b"), (Words{"a", " \n\n", " ", " b"}));
    EXPECT_EQ(split_for_bpe("x; \n"), (Words{"x", ";", " \n"}));
    EXPECT_EQ(split_for_bpe(" {}\n\ny"), (Words{" {}\n\n", "y"}));
    EXPECT_EQ(split_for_bpe("(abc"), (Words{"(abc"}));
    EXPECT_EQ(split_for_bpe("  "), (Words{"  "}));
    EXPECT_TRUE(split_for_bpe("").empty());
}

TEST(SplitForBpe, RejectsInvalidUtf8) {
    EXPECT_THROW(split_for_bpe("a\xFF"), std::invalid_argument);
}

TEST(ReplaceInvalidUtf8, ReplacesEachMaximalInvalidPart) {
    const std::string r = "\xEF\xBF\xBD";
    EXPECT_EQ(replace_invalid_utf8("日本 🙂"), "日本 🙂");
    EXPECT_EQ(replace_invalid_utf8("a\xF0\x9F\x99"), "a" + r);
    EXPECT_EQ(replace_invalid_utf8("\xE6\x97 b"), r + " b");
    EXPECT_EQ(replace_invalid_utf8("\x80\x80"), r + r);
    EXPECT_EQ(replace_invalid_utf8("\xED\xA0\x80"), r + r + r);
    EXPECT_EQ(replace_invalid_utf8("\xC0\xAF"), r + r);
}

TEST(BpeTokenizer, RejectsFilesItCannotServe) {
    EXPECT_THROW(Tokenizer("/nonexistent/tokenizer.json"), std::runtime_error);
    for (const char* text :
         {"{", "{}", R"({"model": {"type": "WordPiece"}})",
          R"({"model": {"type": "BPE"}, "normalizer": null, "pre_tokenizer": null})"}) {
        const engine::test::TempFile file(text, ".json");
        EXPECT_THROW(Tokenizer{file.path()}, std::runtime_error) << text;
    }
}

TEST_F(QwenTokenizerTest, SpecialIdsAndTemplate) {
    EXPECT_EQ(tok->vocab_size(), 151665);
    EXPECT_EQ(tok->eos_id(), 151645);
    EXPECT_EQ(tok->bos_id(), -1);
    EXPECT_EQ(tok->chat_template(), ChatTemplate::chatml);
}

TEST_F(QwenTokenizerTest, EncodesLikeHuggingFace) {
    EXPECT_EQ(tok->encode("Hello world", true), (Ids{9707, 1879}));
    EXPECT_EQ(tok->encode("<|im_start|>a<|im_end|>", false), (Ids{151644, 64, 151645}));
    EXPECT_TRUE(tok->encode("", true).empty());
}

TEST_F(QwenTokenizerTest, DecodeSkipsSpecialAndUnusedIds) {
    EXPECT_EQ(tok->decode(Ids{151644, 9707, 151645, 151900, 1879}), "Hello world");
}

TEST_F(QwenTokenizerTest, ALongRunOfOneLetterStaysFast) {
    const std::string text(1 << 20, 'a');
    EXPECT_EQ(tok->decode(tok->encode(text, false)), text);
}

TEST_F(QwenTokenizerTest, StartsTheChatWithTheDefaultSystemMessage) {
    const std::vector<ChatMessage> m{{"user", "Hi"}};
    const std::string text = engine::chat_prompt(m, true, tok->chat_template());
    EXPECT_EQ(text,
              "<|im_start|>system\nYou are Qwen, created by Alibaba Cloud. You are a helpful "
              "assistant.<|im_end|>\n<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n");
    const Ids ids = tok->encode(text, false);
    EXPECT_EQ(ids.front(), 151644);
    EXPECT_EQ((Ids{ids.end() - 3, ids.end()}), (Ids{151644, 77091, 198}));
}
