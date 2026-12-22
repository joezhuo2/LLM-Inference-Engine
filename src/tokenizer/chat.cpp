#include "engine/tokenizer/chat.h"

#include <stdexcept>
#include <vector>

namespace engine {

namespace {

constexpr const char* kQwenSystem =
    "<|im_start|>system\nYou are Qwen, created by Alibaba Cloud. You are a helpful "
    "assistant.<|im_end|>\n";

void require_role(const ChatMessage& m) {
    if (m.role != "system" && m.role != "user" && m.role != "assistant")
        throw std::invalid_argument("chat: unsupported role '" + m.role + "'");
}

std::string olmoe_prompt(std::span<const ChatMessage> messages, bool add_generation_prompt) {
    const std::string end = "|||IP_ADDRESS|||";
    std::string out = end;
    for (size_t i = 0; i < messages.size(); ++i) {
        const ChatMessage& m = messages[i];
        require_role(m);
        out += "<|" + m.role + "|>\n" + m.content;
        if (m.role == "assistant") out += end;
        if (m.role != "assistant" || i + 1 < messages.size()) out += "\n";
    }
    if (add_generation_prompt) out += "<|assistant|>\n";
    return out;
}

std::string deepseek41_prompt(std::span<const ChatMessage> messages, bool add_generation_prompt,
                              ChatOptions options) {
    if (options.reasoning_effort < 1 || options.reasoning_effort > 100)
        throw std::invalid_argument("chat: the reasoning effort must be from 1 to 100");
    std::vector<ChatMessage> turns;
    for (const ChatMessage& m : messages) {
        require_role(m);
        if (m.role == "user" && !turns.empty() && turns.back().role == "user")
            turns.back().content += "\n\n" + m.content;
        else
            turns.push_back(m);
    }
    const auto asks = [&](size_t i) {
        return turns[i].role == "user" || (turns[i].role == "system" && i > 0);
    };
    size_t thinks_from = 0;
    for (size_t i = 0; i < turns.size(); ++i)
        if (asks(i)) thinks_from = i;

    std::string out = "<｜begin▁of▁sentence｜>";
    if (options.thinking || turns.front().role == "system") out += "<｜System｜>";
    if (options.thinking)
        out += "Reasoning Effort: " + std::to_string(options.reasoning_effort) +
               " (range 1-100, the higher the value, the more thorough the reasoning)\n\n";
    for (size_t i = 0; i < turns.size(); ++i) {
        const bool thinks = options.thinking && i >= thinks_from;
        if (turns[i].role == "assistant") {
            if (thinks) out += "</think>";
            out += turns[i].content + "<｜end▁of▁sentence｜>";
            continue;
        }
        if (turns[i].role == "user") out += "<｜User｜>";
        if (turns[i].role == "system" && i > 0) out += "<｜System｜>";
        out += turns[i].content;
        const bool last = i + 1 == turns.size();
        if (asks(i) && (last ? add_generation_prompt : turns[i + 1].role == "assistant"))
            out += thinks ? "<｜Assistant｜><think>" : "<｜Assistant｜></think>";
    }
    return out;
}

}  // namespace

std::string chat_prompt(std::span<const ChatMessage> messages, bool add_generation_prompt,
                        ChatTemplate format, ChatOptions options) {
    if (messages.empty()) return {};
    if (format == ChatTemplate::deepseek41)
        return deepseek41_prompt(messages, add_generation_prompt, options);
    if (format == ChatTemplate::olmoe) return olmoe_prompt(messages, add_generation_prompt);
    const bool chatml = format == ChatTemplate::chatml;
    const std::string open = chatml ? "<|im_start|>" : "<|";
    const std::string header_end = chatml ? "\n" : "|>\n";
    const std::string close = chatml ? "<|im_end|>\n" : "</s>\n";
    std::string out;
    if (chatml && messages.front().role != "system") out += kQwenSystem;
    for (const ChatMessage& m : messages) {
        require_role(m);
        out += open + m.role + header_end + m.content + close;
    }
    if (add_generation_prompt) out += open + "assistant" + header_end;
    return out;
}

}  // namespace engine
