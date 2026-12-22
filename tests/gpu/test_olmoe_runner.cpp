#include <gtest/gtest.h>

#include <cstdint>
#include <filesystem>
#include <stdexcept>
#include <vector>

#include "engine/kernels/rmsnorm.h"
#include "engine/runtime/decode_graphs.h"
#include "engine/runtime/kv_cache.h"
#include "engine/runtime/paged_runner.h"
#include "engine/runtime/qk_norm.h"
#include "engine/runtime/weights.h"
#include "support/bf16.h"
#include "support/device.h"
#include "support/paths.h"

using engine::DType;
using engine::Tensor;
using engine::test::CudaStream;
using engine::test::download;
using engine::test::upload;

TEST(QkNorm, NormalizesQueriesAndKeysAndLeavesValues) {
    engine::ModelConfig c;
    c.heads = 4;
    c.kv_heads = 2;
    c.head_dim = 6;
    c.rms_eps = 1e-5;
    const int64_t rows = 5, q = c.q_dim(), kv = c.kv_dim(), all = c.qkv_dim();
    const auto host = engine::test::random_bf16(size_t(rows * all), 1);
    const auto q_host = engine::test::random_bf16(size_t(q), 2);
    const auto k_host = engine::test::random_bf16(size_t(kv), 3);
    auto qkv = upload(host), q_norm = upload(q_host), k_norm = upload(k_host);
    engine::DeviceBuffer in(size_t(rows * q) * 2), out(size_t(rows * q) * 2);
    engine::LayerWeights w;
    w.q_norm = Tensor(q_norm.data(), DType::BF16, {q});
    w.k_norm = Tensor(k_norm.data(), DType::BF16, {kv});
    CudaStream stream;
    engine::normalize_qk(Tensor(qkv.data(), DType::BF16, {rows, all}), w, c,
                         Tensor(in.data(), DType::BF16, {rows, q}),
                         Tensor(out.data(), DType::BF16, {rows, q}), stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    const auto actual = download<uint16_t>(qkv);

    const auto part = [&](const std::vector<uint16_t>& from, int64_t begin, int64_t width) {
        std::vector<uint16_t> p;
        for (int64_t r = 0; r < rows; ++r)
            p.insert(p.end(), from.begin() + r * all + begin,
                     from.begin() + r * all + begin + width);
        return p;
    };
    const auto normalized = [&](int64_t begin, int64_t width, const Tensor& weight) {
        auto x = upload(part(host, begin, width));
        engine::DeviceBuffer y(x.size());
        engine::naive::rmsnorm(Tensor(y.data(), DType::BF16, {rows, width}),
                               Tensor(x.data(), DType::BF16, {rows, width}), weight, 1e-5f, stream);
        CUDA_CHECK(cudaStreamSynchronize(stream));
        return download<uint16_t>(y);
    };
    EXPECT_EQ(part(actual, 0, q), normalized(0, q, w.q_norm));
    EXPECT_EQ(part(actual, q, kv), normalized(q, kv, w.k_norm));
    EXPECT_EQ(part(actual, q + kv, kv), part(host, q + kv, kv));
}

TEST(Olmoe, RefusesCudaGraphs) {
    const auto dir = engine::test::models_dir() / "tiny-olmoe";
    if (!std::filesystem::exists(dir / "model.safetensors")) GTEST_SKIP() << dir << " not found";
    const auto w = engine::load_weights(dir, nullptr);
    CudaStream stream;
    engine::KvCache cache(w.config, 8, 16);
    engine::PagedRunner runner(w.config, w.weights, cache, 32, 2, 64, stream);
    EXPECT_THROW(engine::DecodeGraphs(runner, {1, 2}), std::invalid_argument);
}
