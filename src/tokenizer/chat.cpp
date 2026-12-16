#include "engine/tokenizer/chat.h"

#include <stdexcept>

namespace engine {

namespace {

constexpr const char* kQwenSystem =
    "<|im_start|>system\nYou are Qwen, created by Alibaba Cloud. You are a helpful "
    "assistant.<|im_end|>\n";

}  // namespace

std::string chat_prompt(std::span<const ChatMessage> messages, bool add_generation_prompt,
                        ChatTemplate format) {
    if (messages.empty()) return {};
    const bool chatml = format == ChatTemplate::chatml;
    const std::string open = chatml ? "<|im_start|>" : "<|";
    const std::string header_end = chatml ? "\n" : "|>\n";
    const std::string close = chatml ? "<|im_end|>\n" : "</s>\n";
    std::string out;
    if (chatml && messages.front().role != "system") out += kQwenSystem;
    for (const ChatMessage& m : messages) {
        if (m.role != "system" && m.role != "user" && m.role != "assistant")
            throw std::invalid_argument("chat: unsupported role '" + m.role + "'");
        out += open + m.role + header_end + m.content + close;
    }
    if (add_generation_prompt) out += open + "assistant" + header_end;
    return out;
}

}  // namespace engine
