#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "engine/kernels/attention.h"
#include "engine/kernels/paged_attention_split.h"
#include "engine/kernels/rope.h"
#include "engine/model/config.h"
#include "kernels/cuda_check.h"
#include "support/bf16.h"
#include "support/device.h"
#include "support/paged_attention_harness.h"
#include "support/paths.h"
#include "support/reference.h"
#include "support/safetensors_file.h"

using engine::DeviceBuffer;
using engine::DType;
using engine::paged_attention_decode_split;
using engine::Tensor;
using engine::test::compare_bf16;
using engine::test::CudaStream;
using engine::test::download;
using engine::test::from_bf16;
using engine::test::random_bf16;
using engine::test::to_bf16;
using engine::test::upload;

namespace {
using namespace engine::test::pa;

int g_splits = 1;
bool g_poison = false;

void split_kernel(const Tensor& out, const Tensor& qkv, const Tensor& k, const Tensor& v,
                  const Tensor& tables, const Tensor& lens, engine::Stream stream) {
    const int64_t batch = out.shape[0];
    const int64_t head_dim = k.shape[3];
    const int64_t heads = out.shape[1] / head_dim;
    const int64_t floats = batch * heads * g_splits * (head_dim + 2);
    DeviceBuffer scratch(size_t(floats) * sizeof(float) + 16);
    CUDA_CHECK(cudaMemsetAsync(scratch.data(), g_poison ? 0xFF : 0, scratch.size(), stream));
    paged_attention_decode_split(
        out, qkv, k, v, tables, lens,
        Tensor(scratch.data(), DType::F32, {batch, heads, g_splits, head_dim + 2}), stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));
}

std::vector<uint16_t> run_paged(const Batch& b, uint32_t seed) {
    return run_kernel(&split_kernel, b, seed);
}

void check(const Batch& b, uint32_t seed) {
    check_kernel(&split_kernel, b, seed);
}

class PagedSplitTest : public ::testing::TestWithParam<int> {
protected:
    void SetUp() override {
        g_splits = GetParam();
        g_poison = false;
    }
};

class PagedLayoutSplitTest : public ::testing::TestWithParam<std::tuple<Layout, int>> {
protected:
    void SetUp() override {
        g_splits = std::get<1>(GetParam());
        g_poison = false;
    }
};

}  // namespace

TEST_P(PagedSplitTest, OneSequenceThroughAShuffledBlockTable) {
    check(make_batch(kTinyLlama, {37}, 1), 2);
}

TEST_P(PagedSplitTest, ContextLengthsAroundBlockBoundaries) {
    for (const int32_t len : {1, 2, 15, 16, 17, 31, 32, 33}) {
        SCOPED_TRACE("context " + std::to_string(len));
        check(make_batch(kTinyLlama, {len}, 3 + uint32_t(len)), 4);
    }
    check(make_batch(kTinyLlama, {1, 2, 15, 16, 17, 31, 32, 33}, 5), 6);
}

TEST_P(PagedSplitTest, FullContextLength) {
    check(make_batch(kTinyLlama, {kMaxContext}, 7, kMaxContext / 16), 8);
    check(make_batch(kTinyLlama, {kMaxContext - 1, 1, kMaxContext}, 9, kMaxContext / 16), 10);
}

TEST_P(PagedSplitTest, DecodeBatchOfSixteenSequences) {
    std::mt19937 rng(11);
    std::vector<int32_t> lens{1, 15, 16, 17, kMaxContext};
    while (lens.size() < 16) lens.push_back(1 + int32_t(rng() % kMaxContext));
    std::shuffle(lens.begin(), lens.end(), rng);
    check(make_batch(kTinyLlama, lens, 12, kMaxContext / 16), 13);
}

TEST_P(PagedSplitTest, PaddingRowsAreNotWritten) {
    check(make_batch(kTinyLlama, {0, 20, 0, 0, 1, 16, 0}, 14), 15);
    check(make_batch(kTinyLlama, {0, 0, 0}, 16), 17);
}

TEST_P(PagedSplitTest, LargeCloseScoresKeepTheirDifferences) {
    Batch b = make_batch(kQwen, {2, 17, 300}, 61);
    make_scores_large_and_close(b.l, b.qkv, b.k, 62);
    check(b, 63);
}

TEST_P(PagedSplitTest, LargeScoresDoNotOverflow) {
    Batch b = make_batch(kTinyLlama, {1, 17, 300}, 18);
    std::mt19937 rng(19);
    const auto pick = [&] { return rng() % 10 ? to_bf16(4.0f) : uint16_t(0); };
    for (int64_t r = 0; r < b.rows(); ++r)
        for (int64_t c = 0; c < b.l.q_width(); ++c) b.qkv[size_t(r * b.l.width() + c)] = pick();
    for (auto& x : b.k) x = pick();
    check(b, 20);
}

TEST_P(PagedSplitTest, ASingleTokenAttendsOnlyToItsOwnValue) {
    const Batch b = make_batch(kTinyLlama, {1, 1, 1}, 21);
    const auto out = run_paged(b, 22);
    const int group = b.l.heads / b.l.kv_heads;
    for (int64_t r = 0; r < b.rows(); ++r)
        for (int h = 0; h < b.l.heads; ++h)
            for (int d = 0; d < b.l.head_dim; ++d)
                ASSERT_EQ(out[size_t(r * b.l.q_width() + h * b.l.head_dim + d)],
                          b.v[size_t(b.cell(r, 0, h / group, d))])
                    << "row " << r << ", head " << h << ", dim " << d;
}

TEST_P(PagedSplitTest, OutputDependsOnlyOnTheContext) {
    const Batch b = make_batch(kTinyLlama, {1, 15, 16, 17, 33, 0, 100}, 23);
    const auto clean = run_paged(b, 24);
    expect_close(clean, reference(b));
    const auto used = b.reached();

    Batch nan = b;
    for (size_t i = 0; i < used.size(); ++i)
        if (!used[i]) nan.k[i] = nan.v[i] = kNan;
    for (int64_t r = 0; r < b.rows(); ++r)
        std::fill(nan.qkv.begin() + r * b.l.width() + b.l.q_width(),
                  nan.qkv.begin() + (r + 1) * b.l.width(), kNan);
    EXPECT_EQ(run_paged(nan, 24), clean) << "NaN outside the context reached the output";

    Batch huge = b;
    for (size_t i = 0; i < used.size(); ++i)
        if (!used[i]) {
            huge.k[i] = to_bf16(i % 2 ? 30000.0f : -30000.0f);
            huge.v[i] = to_bf16(30000.0f);
        }
    for (int64_t r = 0; r < b.rows(); ++r)
        for (int j = blocks_for(b.lens[size_t(r)], b.l.block_size); j < b.table_width; ++j)
            huge.tables[size_t(r * b.table_width + j)] = -1;
    EXPECT_EQ(run_paged(huge, 24), clean) << "huge values outside the context reached the output";
}

TEST_P(PagedSplitTest, ARowDoesNotDependOnTheRestOfTheBatch) {
    std::mt19937 rng(27);
    std::vector<int32_t> lens{0, 1, 16, 17, kMaxContext};
    while (lens.size() < 16) lens.push_back(1 + int32_t(rng() % kMaxContext));
    const Batch b = make_batch(kTinyLlama, lens, 28, kMaxContext / 16);
    const auto together = run_paged(b, 29);
    EXPECT_EQ(run_paged(b, 29), together) << "two identical calls differ";
    for (int64_t r = 0; r < b.rows(); ++r) {
        if (b.lens[size_t(r)] == 0) continue;
        const auto alone = run_paged(single_row(b, r), 31);
        EXPECT_TRUE(std::equal(alone.begin(), alone.end(), together.begin() + r * b.l.q_width()))
            << "row " << r << " alone differs from the same row in the batch";
    }
}

TEST_P(PagedSplitTest, RowsSharingABlockTableServeAPrefill) {
    check(make_prefill(kTinyLlama, 40, 32), 33);
}

TEST_P(PagedLayoutSplitTest, MatchesNaiveAttention) {
    const Layout l = std::get<0>(GetParam());
    std::vector<int32_t> lens{1, l.block_size, l.block_size + 1, 3 * l.block_size - 1, 0, 70};
    check(make_batch(l, lens, 34), 35);
    check(make_prefill(l, 23, 36), 37);
}

INSTANTIATE_TEST_SUITE_P(
    LayoutsSplit, PagedLayoutSplitTest,
    ::testing::Combine(::testing::Values(Layout{4, 2, 8, 5}, Layout{3, 3, 16, 1},
                                         Layout{6, 1, 4, 3}, Layout{6, 3, 6, 7},
                                         Layout{8, 2, 128, 16}, Layout{32, 4, 64, 32}),
                       ::testing::Values(1, 3, 16, 64)),
    [](const auto& info) {
        const Layout& l = std::get<0>(info.param);
        return "heads" + std::to_string(l.heads) + "_kv" + std::to_string(l.kv_heads) + "_dim" +
               std::to_string(l.head_dim) + "_block" + std::to_string(l.block_size) + "_splits" +
               std::to_string(std::get<1>(info.param));
    });

INSTANTIATE_TEST_SUITE_P(Splits, PagedSplitTest, ::testing::Values(1, 3, 16, 64),
                         [](const auto& info) { return "splits" + std::to_string(info.param); });

TEST(PagedAttentionDecodeSplit, NoRowsIsANoOp) {
    DeviceBuffer buf(2 * 4 * 16 * 64 * sizeof(uint16_t));
    CudaStream stream;
    const Tensor cache(buf.data(), DType::BF16, {2, 4, 16, 64});
    paged_attention_decode_split(
        Tensor(nullptr, DType::BF16, {0, 2048}), Tensor(nullptr, DType::BF16, {0, 2560}), cache,
        cache, Tensor(nullptr, DType::I32, {0, 128}), Tensor(nullptr, DType::I32, {0}),
        Tensor(nullptr, DType::F32, {0, 32, 4, 66}), stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));
}

TEST_P(PagedSplitTest, MatchesHuggingFaceAttnOnEveryTracedLayer) {
    if (const auto why = engine::test::reference_skip_reason(); !why.empty()) GTEST_SKIP() << why;
    const auto config = engine::load_config(engine::test::model_dir() / "config.json");
    const engine::test::SafetensorsFile ref(engine::test::traced_reference_prompt().file);
    const Layout l{config.heads, config.kv_heads, config.head_dim, 16};
    const auto tokens = int(ref.entry("input_ids").shape[0]);
    std::vector<int32_t> positions(static_cast<size_t>(tokens));
    std::iota(positions.begin(), positions.end(), 0);
    CudaStream stream;
    DeviceBuffer dpos = upload(positions);
    for (int layer = 0; layer < config.layers; ++layer) {
        SCOPED_TRACE("layer " + std::to_string(layer));
        const std::string name = "layers." + std::to_string(layer) + ".";
        const auto q = ref.read<uint16_t>(name + "q");
        const auto k = ref.read<uint16_t>(name + "k");
        const auto v = ref.read<uint16_t>(name + "v");
        std::vector<uint16_t> qkv;
        for (int64_t t = 0; t < tokens; ++t) {
            qkv.insert(qkv.end(), q.begin() + t * l.q_width(), q.begin() + (t + 1) * l.q_width());
            qkv.insert(qkv.end(), k.begin() + t * l.kv_width(), k.begin() + (t + 1) * l.kv_width());
            qkv.insert(qkv.end(), v.begin() + t * l.kv_width(), v.begin() + (t + 1) * l.kv_width());
        }
        DeviceBuffer dqkv = upload(qkv);
        engine::naive::rope(Tensor(dqkv.data(), DType::BF16, {tokens, l.width()}),
                            Tensor(dpos.data(), DType::I32, {tokens}), l.heads, l.kv_heads,
                            float(config.rope_theta), stream);
        CUDA_CHECK(cudaStreamSynchronize(stream));

        Batch b = make_prefill(l, tokens, 38 + uint32_t(layer));
        b.qkv = download<uint16_t>(dqkv);
        for (int64_t t = 0; t < tokens; ++t)
            for (int h = 0; h < l.kv_heads; ++h)
                for (int d = 0; d < l.head_dim; ++d) {
                    const auto col = size_t(t * l.width() + l.q_width() + h * l.head_dim + d);
                    b.k[size_t(b.cell(tokens - 1, t, h, d))] = b.qkv[col];
                    b.v[size_t(b.cell(tokens - 1, t, h, d))] = b.qkv[col + size_t(l.kv_width())];
                }
        const auto actual = run_paged(b, 60);
        const auto expected = ref.read<uint16_t>(name + "attn");
        EXPECT_EQ(outside_value_scale(actual, expected, v, l.heads, l.kv_heads, l.head_dim), 0u)
            << compare_bf16(actual, expected);
    }
}

TEST(PagedAttentionDecodeSplit, RejectsBadArguments) {
    DeviceBuffer buf(1 << 16);
    void* p = buf.data();
    const Tensor out(p, DType::BF16, {3, 32});
    const Tensor qkv(p, DType::BF16, {3, 64});
    const Tensor cache(p, DType::BF16, {5, 2, 4, 8});
    const Tensor tables(p, DType::I32, {3, 4});
    const Tensor lens(p, DType::I32, {3});
    const Tensor scratch(p, DType::F32, {3, 4, 5, 10});
    const engine::Stream s = nullptr;
    const auto call = [&](const Tensor& o, const Tensor& x, const Tensor& k, const Tensor& v,
                          const Tensor& t, const Tensor& c) {
        paged_attention_decode_split(o, x, k, v, t, c, scratch, s);
    };
    const auto call_scratch = [&](const Tensor& w) {
        paged_attention_decode_split(out, qkv, cache, cache, tables, lens, w, s);
    };

    EXPECT_THROW(call_scratch(Tensor(p, DType::BF16, {3, 4, 5, 10})), std::invalid_argument);
    EXPECT_THROW(call_scratch(Tensor(p, DType::F32, {3, 4, 50})), std::invalid_argument);
    EXPECT_THROW(call_scratch(Tensor(p, DType::F32, {3, 4, 5, 10, 1})), std::invalid_argument);
    EXPECT_THROW(call_scratch(Tensor(p, DType::F32, {2, 4, 5, 10})), std::invalid_argument);
    EXPECT_THROW(call_scratch(Tensor(p, DType::F32, {3, 2, 5, 10})), std::invalid_argument);
    EXPECT_THROW(call_scratch(Tensor(p, DType::F32, {3, 4, 0, 10})), std::invalid_argument);
    EXPECT_THROW(call_scratch(Tensor(p, DType::F32, {3, 4, 5, 8})), std::invalid_argument);
    EXPECT_THROW(call_scratch(Tensor(p, DType::F32, {3, 4, 5, 9})), std::invalid_argument);

    EXPECT_THROW(call(Tensor(p, DType::F32, {3, 32}), qkv, cache, cache, tables, lens),
                 std::invalid_argument);
    EXPECT_THROW(call(Tensor(p, DType::BF16, {96}), qkv, cache, cache, tables, lens),
                 std::invalid_argument);
    EXPECT_THROW(call(Tensor(p, DType::BF16, {2, 32}), qkv, cache, cache, tables, lens),
                 std::invalid_argument);
    EXPECT_THROW(call(Tensor(p, DType::BF16, {3, 24}), Tensor(p, DType::BF16, {3, 56}), cache,
                      cache, tables, lens),
                 std::invalid_argument);
    EXPECT_THROW(call(Tensor(p, DType::BF16, {3, 28}), Tensor(p, DType::BF16, {3, 60}), cache,
                      cache, tables, lens),
                 std::invalid_argument);
    EXPECT_THROW(call(out, Tensor(p, DType::F32, {3, 64}), cache, cache, tables, lens),
                 std::invalid_argument);
    EXPECT_THROW(call(out, Tensor(p, DType::BF16, {192}), cache, cache, tables, lens),
                 std::invalid_argument);
    EXPECT_THROW(call(out, Tensor(p, DType::BF16, {3, 48}), cache, cache, tables, lens),
                 std::invalid_argument);
    EXPECT_THROW(call(out, Tensor(p, DType::BF16, {4, 64}), cache, cache, tables, lens),
                 std::invalid_argument);
    EXPECT_THROW(call(out, qkv, Tensor(p, DType::F16, {5, 2, 4, 8}), cache, tables, lens),
                 std::invalid_argument);
    EXPECT_THROW(call(out, qkv, cache, Tensor(p, DType::F32, {5, 2, 4, 8}), tables, lens),
                 std::invalid_argument);
    EXPECT_THROW(call(out, qkv, Tensor(p, DType::BF16, {5, 8, 8}), cache, tables, lens),
                 std::invalid_argument);
    EXPECT_THROW(call(out, qkv, cache, Tensor(p, DType::BF16, {5, 2, 8, 4}), tables, lens),
                 std::invalid_argument);
    EXPECT_THROW(call(out, qkv, cache, Tensor(p, DType::BF16, {4, 2, 4, 8}), tables, lens),
                 std::invalid_argument);
    EXPECT_THROW(call(out, qkv, Tensor(p, DType::BF16, {5, 4, 4, 8}),
                      Tensor(p, DType::BF16, {5, 4, 4, 8}), tables, lens),
                 std::invalid_argument);
    EXPECT_THROW(call(out, qkv, cache, cache, Tensor(p, DType::I64, {3, 4}), lens),
                 std::invalid_argument);
    EXPECT_THROW(call(out, qkv, cache, cache, Tensor(p, DType::I32, {12}), lens),
                 std::invalid_argument);
    EXPECT_THROW(call(out, qkv, cache, cache, Tensor(p, DType::I32, {2, 4}), lens),
                 std::invalid_argument);
    EXPECT_THROW(call(out, qkv, cache, cache, Tensor(p, DType::I32, {3, 0}), lens),
                 std::invalid_argument);
    EXPECT_THROW(call(out, qkv, cache, cache, tables, Tensor(p, DType::I64, {3})),
                 std::invalid_argument);
    EXPECT_THROW(call(out, qkv, cache, cache, tables, Tensor(p, DType::I32, {3, 1})),
                 std::invalid_argument);
    EXPECT_THROW(call(out, qkv, cache, cache, tables, Tensor(p, DType::I32, {4})),
                 std::invalid_argument);
}

TEST_P(PagedSplitTest, ContextsLongerThanV1Allowed) {
    check(make_batch(kTinyLlama, {4096}, 40, 4096 / 16), 41);
    check(make_batch(kTinyLlama, {8192}, 42, 8192 / 16), 43);
    check(make_batch(kTinyLlama, {8192, 1, 4097, 17, 2049}, 44, 8192 / 16), 45);
}

TEST_P(PagedSplitTest, ContextLengthsAroundPowersOfTwo) {
    for (const int32_t len : {255, 256, 257, 511, 512, 513, 1023, 1024, 1025, 2047}) {
        SCOPED_TRACE("context " + std::to_string(len));
        check(make_batch(kTinyLlama, {len}, 46 + uint32_t(len), 2048 / 16), 47);
    }
}

TEST_P(PagedSplitTest, TheRunningMaximumMovesOnEveryTokenOrNever) {
    constexpr int kLen = 600;
    for (const int shape : {0, 1, 2}) {
        SCOPED_TRACE(shape == 0   ? "ascending scores"
                     : shape == 1 ? "descending scores"
                                  : "one spike in the middle");
        Batch b = make_batch(kTinyLlama, {kLen}, 48 + uint32_t(shape));
        for (int c = 0; c < b.l.q_width(); ++c) b.qkv[size_t(c)] = to_bf16(1.0f);
        for (int j = 0; j < kLen; ++j) {
            const float level = shape == 0   ? 0.01f * float(j)
                                : shape == 1 ? 0.01f * float(kLen - 1 - j)
                                             : (j == kLen / 2 ? 0.5f : 0.0f);
            for (int h = 0; h < b.l.kv_heads; ++h)
                for (int d = 0; d < b.l.head_dim; ++d)
                    b.k[size_t(b.cell(0, j, h, d))] = to_bf16(level);
        }
        check(b, 51);
    }
}

TEST_P(PagedSplitTest, ALongRowDoesNotDependOnTheRestOfTheBatch) {
    const Batch b = make_batch(kTinyLlama, {8192, 1, 4097, 0, 16, 2048}, 52, 8192 / 16);
    const auto together = run_paged(b, 53);
    EXPECT_EQ(run_paged(b, 53), together) << "two identical calls differ";
    for (int64_t r = 0; r < b.rows(); ++r) {
        if (b.lens[size_t(r)] == 0) continue;
        const auto alone = run_paged(single_row(b, r), 54);
        EXPECT_TRUE(std::equal(alone.begin(), alone.end(), together.begin() + r * b.l.q_width()))
            << "row " << r << " alone differs from the same row in the batch";
    }
}

TEST_P(PagedSplitTest, TheScratchBufferContentsDoNotMatter) {
    const Batch b = make_batch(kTinyLlama, {1, 17, 300, 0, 1025}, 56, 1100 / 16);
    g_poison = false;
    const auto zeroed = run_paged(b, 57);
    g_poison = true;
    EXPECT_EQ(run_paged(b, 57), zeroed) << "garbage in the scratch buffer reached the output";
    g_poison = false;
}

TEST_P(PagedSplitTest, TheGlobalMaximumCanSitInAnySplit) {
    constexpr int kLen = 640;
    for (const int spike : {0, 1, kLen / 3, kLen / 2, kLen - 2, kLen - 1}) {
        SCOPED_TRACE("spike at " + std::to_string(spike));
        Batch b = make_batch(kTinyLlama, {kLen}, 58 + uint32_t(spike));
        for (int c = 0; c < b.l.q_width(); ++c) b.qkv[size_t(c)] = to_bf16(1.0f);
        for (int j = 0; j < kLen; ++j)
            for (int h = 0; h < b.l.kv_heads; ++h)
                for (int d = 0; d < b.l.head_dim; ++d)
                    b.k[size_t(b.cell(0, j, h, d))] = to_bf16(j == spike ? 2.0f : 0.0f);
        check(b, 59);
    }
}
