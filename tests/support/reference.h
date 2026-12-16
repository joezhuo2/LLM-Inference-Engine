#pragma once

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string>
#include <vector>

#include "engine/tokenizer/chat.h"
#include "support/paths.h"

namespace engine::test {

struct ReferencePrompt {
    std::string name;
    std::filesystem::path file;
    std::vector<ChatMessage> messages;
    int prompt_len = 0;
    int total_len = 0;
    std::vector<int32_t> generated_ids;
    bool trace = false;
};

inline std::filesystem::path reference_dir(const TestModel& model = tinyllama_model()) {
    return model.golden / "reference";
}

inline std::vector<ReferencePrompt> load_reference_manifest(
    const TestModel& model = tinyllama_model()) {
    const auto dir = reference_dir(model);
    const auto j = nlohmann::json::parse(std::ifstream(dir / "manifest.json"));
    std::vector<ReferencePrompt> out;
    for (const auto& p : j.at("prompts")) {
        ReferencePrompt r;
        r.name = p.at("name").get<std::string>();
        r.file = dir / p.at("file").get<std::string>();
        for (const auto& m : p.at("messages"))
            r.messages.push_back(
                {m.at("role").get<std::string>(), m.at("content").get<std::string>()});
        r.prompt_len = p.at("prompt_len").get<int>();
        r.total_len = p.at("total_len").get<int>();
        r.generated_ids = p.at("generated_ids").get<std::vector<int32_t>>();
        r.trace = p.at("trace").get<bool>();
        out.push_back(std::move(r));
    }
    return out;
}

inline std::string reference_skip_reason(const TestModel& model = tinyllama_model()) {
    const auto weights = model.dir / "model.safetensors";
    if (!std::filesystem::exists(weights)) return weights.string() + " not found";
    const auto manifest = reference_dir(model) / "manifest.json";
    if (!std::filesystem::exists(manifest))
        return manifest.string() + " not found, run scripts/dump_reference.py";
    return {};
}

inline ReferencePrompt traced_reference_prompt() {
    for (auto& p : load_reference_manifest())
        if (p.trace) return p;
    throw std::runtime_error("reference manifest has no traced prompt");
}

}  // namespace engine::test
