#include <gtest/gtest.h>

#include <cstdint>
#include <filesystem>
#include <string>
#include <utility>

#include "engine/runtime/weights.h"
#include "support/device.h"
#include "support/paths.h"

using engine::test::download;

class GgufLoad : public ::testing::TestWithParam<std::pair<const char*, const char*>> {};

TEST_P(GgufLoad, GivesTheSameWeightsAsTheSafetensorsFile) {
    const auto models = engine::test::models_dir();
    const auto dir = models / GetParam().first, gguf = models / GetParam().second;
    for (const auto& path : {dir / "model.safetensors", gguf})
        if (!std::filesystem::exists(path)) GTEST_SKIP() << path << " not found";
    const auto expected = engine::load_weights(dir, nullptr);
    const auto actual = engine::load_weights(gguf, nullptr);
    EXPECT_EQ(actual.stats.bytes, expected.stats.bytes);
    EXPECT_TRUE(download<uint8_t>(actual.buffer) == download<uint8_t>(expected.buffer));

    const auto &a = actual.config, &e = expected.config;
    EXPECT_EQ(a.hidden, e.hidden);
    EXPECT_EQ(a.layers, e.layers);
    EXPECT_EQ(a.heads, e.heads);
    EXPECT_EQ(a.kv_heads, e.kv_heads);
    EXPECT_EQ(a.head_dim, e.head_dim);
    EXPECT_EQ(a.intermediate, e.intermediate);
    EXPECT_EQ(a.vocab, e.vocab);
    EXPECT_EQ(a.max_positions, e.max_positions);
    EXPECT_EQ(a.rope_theta, e.rope_theta);
    EXPECT_EQ(float(a.rms_eps), float(e.rms_eps));
    EXPECT_EQ(a.bos_id, e.bos_id);
    EXPECT_EQ(a.eos_id, e.eos_id);
    EXPECT_EQ(a.experts, e.experts);
    EXPECT_EQ(a.experts_per_token, e.experts_per_token);
    EXPECT_EQ(a.qk_norm, e.qk_norm);
}

INSTANTIATE_TEST_SUITE_P(Models, GgufLoad,
                         ::testing::Values(std::pair{"tinyllama", "tinyllama-bf16.gguf"},
                                           std::pair{"tiny-olmoe", "tiny-olmoe-bf16.gguf"}),
                         [](const auto& info) {
                             return std::string(info.index == 0 ? "TinyLlama" : "TinyOlmoe");
                         });
