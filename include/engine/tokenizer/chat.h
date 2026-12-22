#pragma once

#include <span>
#include <string>

namespace engine {

struct ChatMessage {
    std::string role;
    std::string content;
};

enum class ChatTemplate { zephyr, chatml, deepseek41, olmoe };

struct ChatOptions {
    bool thinking = true;
    int reasoning_effort = 75;
};

std::string chat_prompt(std::span<const ChatMessage> messages, bool add_generation_prompt,
                        ChatTemplate format = ChatTemplate::zephyr, ChatOptions options = {});

}  // namespace engine
