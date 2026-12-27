#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <stdexcept>
#include <vector>

#include "engine/runtime/quantize.h"
#include "engine/runtime/weights.h"
#include "support/bf16.h"
#include "support/device.h"
#include "support/fp8.h"
#include "support/paths.h"

using engine::DType;
using engine::Tensor;
using engine::test::from_bf16;
using engine::test::from_fp8;
using engine::test::to_bf16;

namespace {

template <typename T>
std::vector<T> read(const Tensor& t, int64_t count) {
    std::vector<T> out(static_cast<size_t>(count));
    CUDA_CHECK(cudaMemcpy(out.data(), t.data, out.size() * sizeof(T), cudaMemcpyDeviceToHost));
    return out;
}

void expect_close(const std::vector<uint16_t>& bf16, const std::vector<uint8_t>& fp8,
                  const std::vector<float>& scale, int64_t cols) {
    size_t outside = 0;
    for (size_t i = 0; i < bf16.size(); ++i) {
        const float s = scale[i / size_t(cols)];
        const float want = from_bf16(bf16[i]), got = from_fp8(fp8[i]) * s;
        outside +=
            !(std::fabs(got - want) <= std::max(std::fabs(want) / 16.0f, s * 0x1p-10f) * 1.0001f);
    }
    EXPECT_EQ(outside, 0u);
}

}  // namespace

TEST(QuantizeRowsFp8, UsesTheWholeRangeOfEveryRow) {
    const std::vector<float> values{1.0f, -0.5f, 0.0f, 0.25f, -1e-3f, 2e-3f, 0.0f, 1e-3f,
                                    0.0f, 0.0f,  0.0f, 0.0f,  -7.0f,  3.5f,  1.0f, 0.875f};
    std::vector<uint16_t> bf16;
    for (const float v : values) bf16.push_back(to_bf16(v));
    std::vector<uint8_t> fp8(16);
    std::vector<float> scale(4);
    engine::quantize_rows_fp8(bf16.data(), 4, 4, fp8.data(), scale.data());

    EXPECT_FLOAT_EQ(scale[0], 1.0f / 448.0f);
    EXPECT_FLOAT_EQ(scale[2], 1.0f);
    EXPECT_FLOAT_EQ(scale[3], 7.0f / 448.0f);
    EXPECT_FLOAT_EQ(from_fp8(fp8[0]), 448.0f);
    EXPECT_FLOAT_EQ(from_fp8(fp8[5]), 448.0f);
    EXPECT_FLOAT_EQ(from_fp8(fp8[12]), -448.0f);
    for (int i = 8; i < 12; ++i) EXPECT_EQ(from_fp8(fp8[size_t(i)]), 0.0f);
    expect_close(bf16, fp8, scale, 4);
}

TEST(QuantizeRowsFp8, RoundsEveryValueLikeCudaFp8) {
    std::vector<uint16_t> bf16;
    for (uint32_t bits = 0; bits < 0x10000; ++bits)
        if (std::fabs(from_bf16(uint16_t(bits))) <= 448.0f) bf16.push_back(uint16_t(bits));
    std::vector<uint8_t> fp8(bf16.size());
    float scale = 0.0f;
    engine::quantize_rows_fp8(bf16.data(), 1, int64_t(bf16.size()), fp8.data(), &scale);
    ASSERT_EQ(scale, 1.0f);
    for (size_t i = 0; i < bf16.size(); ++i)
        ASSERT_EQ(fp8[i], engine::test::to_fp8(from_bf16(bf16[i]))) << from_bf16(bf16[i]);
}

TEST(LoadWeights, Fp8MatricesStandForTheBf16Ones) {
    const auto dir = engine::test::tinyllama_model().dir;
    if (!std::filesystem::exists(dir / "model.safetensors")) GTEST_SKIP() << dir << " not found";
    const auto bf16 = engine::load_weights(dir, nullptr);
    const auto fp8 = engine::load_weights(dir, nullptr, DType::F8E4M3);

    const uint64_t embed = bf16.weights.embed.bytes();
    EXPECT_NEAR(double(fp8.stats.bytes - embed), double(bf16.stats.bytes - embed) / 2, 2e6);
    EXPECT_EQ(fp8.buffer.size(), fp8.stats.bytes);
    EXPECT_EQ(read<uint16_t>(fp8.weights.embed, bf16.weights.embed.numel()),
              read<uint16_t>(bf16.weights.embed, bf16.weights.embed.numel()));

    const auto same = [&](const Tensor& a, const Tensor& b, const Tensor& scale) {
        ASSERT_EQ(b.dtype, DType::F8E4M3);
        ASSERT_EQ(b.shape, a.shape);
        ASSERT_EQ(scale.shape[0], a.shape[0]);
        EXPECT_EQ(reinterpret_cast<uintptr_t>(b.data) % 256, 0u);
        expect_close(read<uint16_t>(a, a.numel()), read<uint8_t>(b, b.numel()),
                     read<float>(scale, a.shape[0]), a.shape[1]);
    };
    const auto &a = bf16.weights.layers[21], &b = fp8.weights.layers[21];
    same(a.wqkv, b.wqkv, b.wqkv_scale);
    same(a.wo, b.wo, b.wo_scale);
    same(a.wgu, b.wgu, b.wgu_scale);
    same(a.wdown, b.wdown, b.wdown_scale);
    same(bf16.weights.lm_head, fp8.weights.lm_head, fp8.weights.lm_head_scale);
    EXPECT_EQ(read<uint16_t>(b.ln2, a.ln2.numel()), read<uint16_t>(a.ln2, a.ln2.numel()));
    EXPECT_THROW(engine::load_weights(dir, nullptr, DType::F16), std::invalid_argument);
}
