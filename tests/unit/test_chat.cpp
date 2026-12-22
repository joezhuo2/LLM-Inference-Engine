#include <gtest/gtest.h>

#include <stdexcept>
#include <vector>

#include "engine/tokenizer/chat.h"

using engine::chat_prompt;
using engine::ChatMessage;

TEST(ChatPrompt, MatchesTheTinyLlamaTemplate) {
    const std::vector<ChatMessage> m{{"system", "You are a friendly chatbot."},
                                     {"user", "Explain KV caching"}};
    EXPECT_EQ(chat_prompt(m, true),
              "<|system|>\nYou are a friendly chatbot.</s>\n<|user|>\nExplain KV "
              "caching</s>\n<|assistant|>\n");
}

TEST(ChatPrompt, WithoutGenerationPrompt) {
    const std::vector<ChatMessage> m{{"user", "Hi"}};
    EXPECT_EQ(chat_prompt(m, false), "<|user|>\nHi</s>\n");
}

TEST(ChatPrompt, AssistantTurnsEndWithEos) {
    const std::vector<ChatMessage> m{{"user", "Hi"}, {"assistant", "Hello!"}};
    EXPECT_EQ(chat_prompt(m, false), "<|user|>\nHi</s>\n<|assistant|>\nHello!</s>\n");
}

TEST(ChatPrompt, NoMessagesGivesAnEmptyPrompt) {
    EXPECT_EQ(chat_prompt({}, true), "");
}

TEST(ChatPrompt, RejectsUnknownRoles) {
    const std::vector<ChatMessage> m{{"tool", "x"}};
    EXPECT_THROW(chat_prompt(m, true), std::invalid_argument);
}

TEST(ChatPrompt, DeepseekPutsTheReasoningEffortFirst) {
    const std::vector<ChatMessage> m{{"system", "Be brief."}, {"user", "Hi"}};
    EXPECT_EQ(
        chat_prompt(m, true, engine::ChatTemplate::deepseek41),
        "<｜begin▁of▁sentence｜><｜System｜>Reasoning Effort: 75 (range 1-100, the higher the "
        "value, the more thorough the reasoning)\n\nBe brief.<｜User｜>Hi<｜Assistant｜><think>");
    EXPECT_EQ(chat_prompt(m, true, engine::ChatTemplate::deepseek41, {.thinking = false}),
              "<｜begin▁of▁sentence｜><｜System｜>Be brief.<｜User｜>Hi<｜Assistant｜></think>");
}

TEST(ChatPrompt, DeepseekOnlyThinksAfterTheLastQuestion) {
    const std::vector<ChatMessage> m{
        {"user", "a"}, {"user", "b"}, {"assistant", "c"}, {"user", "d"}, {"assistant", "e"}};
    const std::string text = chat_prompt(m, true, engine::ChatTemplate::deepseek41);
    EXPECT_EQ(
        text.substr(text.find("<｜User｜>")),
        "<｜User｜>a\n\nb<｜Assistant｜></think>c<｜end▁of▁sentence｜><｜User｜>d<｜Assistant｜>"
        "<think></think>e<｜end▁of▁sentence｜>");
}

TEST(ChatPrompt, DeepseekRejectsBadInput) {
    const std::vector<ChatMessage> tool{{"tool", "x"}}, user{{"user", "x"}};
    EXPECT_THROW(chat_prompt(tool, true, engine::ChatTemplate::deepseek41), std::invalid_argument);
    for (const int effort : {0, 101})
        EXPECT_THROW(
            chat_prompt(user, true, engine::ChatTemplate::deepseek41, {.reasoning_effort = effort}),
            std::invalid_argument);
}

TEST(ChatPrompt, OlmoeEndsOnlyAssistantTurns) {
    const std::vector<ChatMessage> m{{"system", "s"}, {"user", "a"}, {"assistant", "b"}};
    const std::string text =
        "|||IP_ADDRESS|||<|system|>\ns\n<|user|>\na\n<|assistant|>\nb|||IP_ADDRESS|||";
    EXPECT_EQ(chat_prompt(m, false, engine::ChatTemplate::olmoe), text);
    EXPECT_EQ(chat_prompt(std::span(m).first(2), true, engine::ChatTemplate::olmoe),
              "|||IP_ADDRESS|||<|system|>\ns\n<|user|>\na\n<|assistant|>\n");
}
