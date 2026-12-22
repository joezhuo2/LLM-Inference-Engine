#pragma once

#include <cstdlib>
#include <filesystem>
#include <ostream>

namespace engine::test {

inline std::filesystem::path model_dir() {
    if (const char* env = std::getenv("ENGINE_MODEL_DIR")) return env;
    return ENGINE_MODEL_DIR;
}

inline std::filesystem::path qwen_dir() {
    if (const char* env = std::getenv("ENGINE_QWEN_DIR")) return env;
    return ENGINE_QWEN_DIR;
}

inline std::filesystem::path models_dir() {
    return qwen_dir().parent_path();
}

inline std::filesystem::path v41_gguf() {
    if (const char* env = std::getenv("ENGINE_V41_GGUF")) return env;
    return ENGINE_V41_GGUF;
}

inline std::filesystem::path golden_dir() {
    if (const char* env = std::getenv("ENGINE_GOLDEN_DIR")) return env;
    return ENGINE_GOLDEN_DIR;
}

struct TestModel {
    const char* name;
    std::filesystem::path dir;
    std::filesystem::path golden;
    double argmax_match;
    double mean_abs_logit_error;
    double relative_l2;
    int near_tie_ulps;

    friend void PrintTo(const TestModel& m, std::ostream* out) { *out << m.name; }
};

inline TestModel tinyllama_model() {
    return {"TinyLlama", model_dir(), golden_dir(), 0.99, 0.05, 0.05, 0};
}

inline TestModel qwen_model() {
    return {"Qwen", qwen_dir(), golden_dir() / "qwen", 0.975, 0.1, 0.08, 2};
}

inline TestModel tiny_olmoe_model() {
    return {"TinyOlmoe", models_dir() / "tiny-olmoe", golden_dir() / "olmoe", 0.9, 0.05, 0.05, 1};
}

}  // namespace engine::test
