#include <gtest/gtest.h>

#include <cstdint>
#include <filesystem>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "engine/tokenizer/bpe.h"
#include "engine/tokenizer/chat.h"
#include "engine/tokenizer/tokenizer.h"
#include "support/gguf_bytes.h"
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

TEST(SplitForBpe, DeepseekPattern) {
    const auto split = [](std::string_view text) {
        const auto words = engine::split_for_bpe(text, engine::BpeSplit::deepseek);
        return std::vector<std::string>(words.begin(), words.end());
    };
    using Words = std::vector<std::string>;
    EXPECT_EQ(split("12345 a1b"), (Words{"123", "45", " a", "1", "b"}));
    EXPECT_EQ(split("I'll #include x_y"), (Words{"I", "'ll", " #", "include", " x", "_y"}));
    EXPECT_EQ(split("a漢字カb"), (Words{"a", "漢字カ", "b"}));
    EXPECT_EQ(split("か・な"), (Words{"か", "・", "な"}));
    EXPECT_EQ(split("a  漢"), (Words{"a", "  ", "漢"}));
    EXPECT_EQ(split("a  b\n\n c ..\n"), (Words{"a", " ", " b", "\n\n", " c", " ..\n"}));
    EXPECT_EQ(split("\x01\x02 a"), (Words{"\x01\x02", " a"}));
    EXPECT_EQ(split("\x01"
                    "a"),
              Words{"\x01"
                    "a"});
    EXPECT_TRUE(split("").empty());
}

TEST(SplitForBpe, Gpt2Pattern) {
    const auto split = [](std::string_view text) {
        const auto words = engine::split_for_bpe(text, engine::BpeSplit::gpt2);
        return std::vector<std::string>(words.begin(), words.end());
    };
    using Words = std::vector<std::string>;
    EXPECT_EQ(split("I'll SAY'S 1234 a1b"),
              (Words{"I", "'ll", " SAY", "'", "S", " 1234", " a", "1", "b"}));
    EXPECT_EQ(split("a  b\n\n c ..!\n"), (Words{"a", " ", " b", "\n\n", " c", " ..!", "\n"}));
    EXPECT_EQ(split("a \t"), (Words{"a", " \t"}));
    EXPECT_EQ(split(" "), Words{" "});
    EXPECT_TRUE(split("").empty());
}

TEST(BpeTokenizer, ReadsTheVocabularyOfAGguf) {
    std::vector<std::string> tokens;
    std::vector<int32_t> types;
    int next = 256;
    for (int b = 0; b < 256; ++b) {
        const bool printable =
            (b >= '!' && b <= '~') || (b >= 0xA1 && b <= 0xAC) || (b >= 0xAE && b <= 0xFF);
        const int code = printable ? b : next++;
        tokens.push_back(code < 0x80
                             ? std::string(1, char(code))
                             : std::string{char(0xC0 | code >> 6), char(0x80 | (code & 63))});
        types.push_back(1);
    }
    for (const auto& [text, type] :
         {std::pair{"hi", 1}, {"\u0120hi", 1}, {"<end>", 3}, {"<think>", 4}}) {
        tokens.emplace_back(text);
        types.push_back(type);
    }
    const auto file = [&](const char* pre, uint32_t eos, const std::vector<int32_t>& t) {
        return engine::test::TempFile(engine::test::GgufBytes()
                                          .string("general.architecture", "deepseek41")
                                          .string("tokenizer.ggml.model", "gpt2")
                                          .string("tokenizer.ggml.pre", pre)
                                          .strings("tokenizer.ggml.tokens", tokens)
                                          .i32s("tokenizer.ggml.token_type", t)
                                          .strings("tokenizer.ggml.merges", {"h i", "\u0120 hi"})
                                          .u32("tokenizer.ggml.bos_token_id", 258)
                                          .u32("tokenizer.ggml.eos_token_id", eos)
                                          .bytes(),
                                      ".gguf");
    };
    const auto load = [](const engine::test::TempFile& f) {
        return Tokenizer(engine::GgufModel(f.path()));
    };
    const Tokenizer tok = load(file("joyai-llm", 258, types));
    EXPECT_EQ(tok.encode("hi hi<think><end>", true), (std::vector<int32_t>{256, 257, 259, 258}));
    EXPECT_EQ(tok.decode(std::vector<int32_t>{256, 257, 259, 258}), "hi hi<think>");
    EXPECT_EQ(tok.eos_id(), 258);
    EXPECT_EQ(tok.chat_template(), ChatTemplate::deepseek41);

    EXPECT_THROW(load(file("qwen2", 258, types)), std::runtime_error);
    EXPECT_THROW(load(file("joyai-llm", 260, types)), std::runtime_error);
    const std::string never_in_utf8 = std::exchange(tokens[0xFF], "hihi");
    EXPECT_EQ(load(file("joyai-llm", 258, types)).encode("hi", false), Ids{256});
    tokens[0xFF] = never_in_utf8;
    const std::string letter = std::exchange(tokens['a'], "hihi");
    EXPECT_THROW(load(file("joyai-llm", 258, types)), std::runtime_error);
    tokens['a'] = letter;
    auto unused = types;
    unused.back() = 5;
    EXPECT_EQ(load(file("joyai-llm", 258, unused)).decode(std::vector<int32_t>{256, 259}), "hi");
    unused.back() = 6;
    EXPECT_THROW(load(file("joyai-llm", 258, unused)), std::runtime_error);
    unused.pop_back();
    EXPECT_THROW(load(file("joyai-llm", 258, unused)), std::runtime_error);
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
