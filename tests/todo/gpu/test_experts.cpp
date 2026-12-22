#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

#include "engine/kernels/experts.h"
#include "kernels/cuda_check.h"
#include "support/bf16.h"
#include "support/device.h"
#include "support/guarded.h"

using engine::DeviceBuffer;
using engine::DType;
using engine::Tensor;
using engine::test::bf16_ulps;
using engine::test::CudaStream;
using engine::test::download;
using engine::test::from_bf16;
using engine::test::GuardedBf16;
using engine::test::random_bf16;
using engine::test::to_bf16;
using engine::test::upload;

namespace {

constexpr int32_t kIdSentinel = -77;
constexpr size_t kIdGuard = 32;

template <typename F>
void expect_rejected(const char* name, F&& call) {
    try {
        call();
        ADD_FAILURE() << "accepted";
    } catch (const std::invalid_argument& e) {
        EXPECT_EQ(std::string(e.what()).rfind(name, 0), 0u) << e.what();
    }
}

struct Routed {
    std::vector<int32_t> ids;
    std::vector<uint16_t> weights;
};

Routed route(const std::vector<uint16_t>& logits, int64_t t, int64_t e, int64_t k) {
    CudaStream stream;
    GuardedBf16 in(logits, 1, false);
    GuardedBf16 weights(std::vector<uint16_t>(size_t(t * k)), 1, true);
    auto ids = upload(std::vector<int32_t>(size_t(t * k) + 2 * kIdGuard, kIdSentinel));
    engine::route_topk(Tensor(static_cast<int32_t*>(ids.data()) + kIdGuard, DType::I32, {t, k}),
                       weights.tensor({t, k}), in.tensor({t, e}), stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    const auto all = download<int32_t>(ids);
    for (size_t i = 0; i < kIdGuard; ++i) {
        EXPECT_EQ(all[i], kIdSentinel);
        EXPECT_EQ(all[all.size() - 1 - i], kIdSentinel);
    }
    EXPECT_TRUE(weights.guards_intact());
    EXPECT_EQ(in.values(), logits);
    return {{all.begin() + kIdGuard, all.end() - kIdGuard}, weights.values()};
}

void expect_routing(const std::vector<uint16_t>& logits, int64_t t, int64_t e, int64_t k) {
    const Routed actual = route(logits, t, e, k);
    for (int64_t row = 0; row < t; ++row) {
        std::vector<double> l;
        for (int64_t i = 0; i < e; ++i) l.push_back(from_bf16(logits[size_t(row * e + i)]));
        std::vector<int32_t> order(static_cast<size_t>(e));
        std::iota(order.begin(), order.end(), 0);
        std::stable_sort(order.begin(), order.end(),
                         [&](int32_t a, int32_t b) { return l[size_t(a)] > l[size_t(b)]; });
        const double top = l[size_t(order[0])];
        double sum = 0.0;
        for (const double v : l) sum += std::exp(v - top);
        for (int64_t j = 0; j < k; ++j) {
            const size_t at = size_t(row * k + j);
            ASSERT_EQ(actual.ids[at], order[size_t(j)]) << "row " << row << " choice " << j;
            const auto p = to_bf16(float(std::exp(l[size_t(order[size_t(j)])] - top) / sum));
            ASSERT_LE(bf16_ulps(actual.weights[at], p), 2)
                << "row " << row << " choice " << j << ": " << from_bf16(actual.weights[at])
                << ", expected " << from_bf16(p);
        }
    }
}

std::vector<uint16_t> gather(const std::vector<uint16_t>& x, int64_t t, int64_t h,
                             const std::vector<int32_t>& rows, size_t shift) {
    CudaStream stream;
    const auto n = int64_t(rows.size());
    GuardedBf16 in(x, shift, false), out(std::vector<uint16_t>(size_t(n * h)), shift, true);
    auto index = upload(rows);
    engine::gather_rows(out.tensor({n, h}), in.tensor({t, h}),
                        Tensor(index.data(), DType::I32, {n}), stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    EXPECT_TRUE(out.guards_intact());
    EXPECT_EQ(in.values(), x);
    return out.values();
}

struct Combine {
    int64_t t, k, n, h;
    std::vector<uint16_t> expert_out, weights;
    std::vector<int32_t> slots;
};

std::vector<uint16_t> combine(const Combine& c, size_t shift = 0) {
    CudaStream stream;
    GuardedBf16 in(c.expert_out, shift, false), weights(c.weights, 0, false),
        out(std::vector<uint16_t>(size_t(c.t * c.h)), shift, true);
    auto slots = upload(c.slots);
    engine::combine_experts(out.tensor({c.t, c.h}), in.tensor({c.n, c.h}),
                            Tensor(slots.data(), DType::I32, {c.t, c.k}),
                            weights.tensor({c.t, c.k}), stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    EXPECT_TRUE(out.guards_intact());
    EXPECT_EQ(in.values(), c.expert_out);
    EXPECT_EQ(weights.values(), c.weights);
    EXPECT_EQ(download<int32_t>(slots), c.slots);
    return out.values();
}

void expect_combined(const Combine& c, const std::vector<uint16_t>& actual) {
    for (int64_t t = 0; t < c.t; ++t)
        for (int64_t h = 0; h < c.h; ++h) {
            double sum = 0.0, size = 0.0;
            for (int64_t j = 0; j < c.k; ++j) {
                const auto slot = c.slots[size_t(t * c.k + j)];
                const double p = double(from_bf16(c.weights[size_t(t * c.k + j)])) *
                                 double(from_bf16(c.expert_out[size_t(slot * c.h + h)]));
                sum += p;
                size += std::abs(p);
            }
            const double got = from_bf16(actual[size_t(t * c.h + h)]);
            ASSERT_NEAR(got, sum, std::abs(sum) / 128 + 1e-5 * size) << "row " << t << " col " << h;
        }
}

Combine random_combine(int64_t t, int64_t k, int64_t n, int64_t h, uint32_t seed) {
    Combine c{t, k, n, h, random_bf16(size_t(n * h), seed), random_bf16(size_t(t * k), seed + 1),
              {}};
    std::mt19937 rng(seed + 2);
    for (int64_t i = 0; i < t * k; ++i) c.slots.push_back(int32_t(rng() % uint32_t(n)));
    return c;
}

}  // namespace

class RouteTopk : public ::testing::TestWithParam<std::tuple<int, int, int>> {};

TEST_P(RouteTopk, MatchesASortOnTheHost) {
    const auto [t, e, k] = GetParam();
    expect_routing(random_bf16(size_t(t * e), 7, -6.0f, 6.0f), t, e, k);
}

INSTANTIATE_TEST_SUITE_P(Shapes, RouteTopk,
                         ::testing::Values(std::tuple{1, 64, 8}, std::tuple{33, 64, 8},
                                           std::tuple{700, 64, 8}, std::tuple{5, 10, 3},
                                           std::tuple{4, 384, 6}, std::tuple{9, 7, 7},
                                           std::tuple{3, 1, 1}, std::tuple{17, 65, 1}));

TEST(RouteTopk, GivesTiesToTheLowerExpert) {
    std::mt19937 rng(3);
    std::vector<uint16_t> logits;
    for (int i = 0; i < 40 * 64; ++i) logits.push_back(to_bf16(float(int(rng() % 4)) - 2.0f));
    expect_routing(logits, 40, 64, 8);
    expect_routing(std::vector<uint16_t>(3 * 10, to_bf16(1.5f)), 3, 10, 4);
}

TEST(RouteTopk, SurvivesLargeAndInfiniteLogits) {
    const float inf = std::numeric_limits<float>::infinity();
    std::vector<uint16_t> logits;
    for (const float v : {1000.0f, 999.0f, -1000.0f, 998.0f, -inf, 0.0f, -inf, -inf})
        logits.push_back(to_bf16(v));
    expect_routing(logits, 1, 8, 3);
    expect_routing(logits, 2, 4, 4);
}

TEST(RouteTopk, WeightsAreASoftmaxOverEveryExpert) {
    const auto r = route(std::vector<uint16_t>(8, to_bf16(0.25f)), 1, 8, 2);
    EXPECT_EQ(r.ids, (std::vector<int32_t>{0, 1}));
    EXPECT_EQ(r.weights, std::vector<uint16_t>(2, to_bf16(0.125f)));
}

TEST(RouteTopk, NoRowsIsANoOp) {
    CudaStream stream;
    engine::route_topk(Tensor(nullptr, DType::I32, {0, 2}), Tensor(nullptr, DType::BF16, {0, 2}),
                       Tensor(nullptr, DType::BF16, {0, 8}), stream);
}

TEST(RouteTopk, RejectsBadTensors) {
    CudaStream stream;
    DeviceBuffer b(4096);
    const auto call = [&](std::initializer_list<int64_t> ids, std::initializer_list<int64_t> w,
                          std::initializer_list<int64_t> l, DType it = DType::I32,
                          DType wt = DType::BF16, DType lt = DType::BF16) {
        expect_rejected("route_topk", [&] {
            engine::route_topk(Tensor(b.data(), it, ids), Tensor(b.data(), wt, w),
                               Tensor(b.data(), lt, l), stream);
        });
    };
    call({2}, {2, 2}, {2, 8});
    call({2, 2}, {4}, {2, 8});
    call({2, 2}, {2, 2}, {16});
    call({2, 2}, {2, 2}, {2, 8}, DType::F32);
    call({2, 2}, {2, 2}, {2, 8}, DType::I32, DType::F32);
    call({2, 2}, {2, 2}, {2, 8}, DType::I32, DType::BF16, DType::F32);
    call({3, 2}, {2, 2}, {2, 8});
    call({2, 2}, {2, 3}, {2, 8});
    call({3, 2}, {3, 2}, {2, 8});
    call({2, 9}, {2, 9}, {2, 8});
    call({2, 0}, {2, 0}, {2, 8});
}

class GatherRows : public ::testing::TestWithParam<std::tuple<int, int, int>> {};

TEST_P(GatherRows, CopiesRowsBitForBit) {
    const auto [t, n, h] = GetParam();
    std::mt19937 rng(11);
    std::vector<uint16_t> x(size_t(t * h));
    for (auto& v : x) v = uint16_t(rng());
    std::vector<int32_t> rows(static_cast<size_t>(n));
    for (auto& r : rows) r = int32_t(rng() % uint32_t(t));
    rows.front() = t - 1;
    rows.back() = t - 1;
    std::vector<uint16_t> expected;
    for (const int32_t r : rows)
        expected.insert(expected.end(), x.begin() + int64_t(r) * h, x.begin() + int64_t(r + 1) * h);
    for (const size_t shift : {0, 1})
        EXPECT_TRUE(gather(x, t, h, rows, shift) == expected) << shift;
}

INSTANTIATE_TEST_SUITE_P(Shapes, GatherRows,
                         ::testing::Values(std::tuple{4, 32, 2048}, std::tuple{100, 800, 64},
                                           std::tuple{9, 3, 7}, std::tuple{5, 11, 1},
                                           std::tuple{3, 5, 13}, std::tuple{1, 1, 2049}));

TEST(GatherRows, NothingToGatherIsANoOp) {
    CudaStream stream;
    engine::gather_rows(Tensor(nullptr, DType::BF16, {0, 8}), Tensor(nullptr, DType::BF16, {0, 8}),
                        Tensor(nullptr, DType::I32, {0}), stream);
}

TEST(GatherRows, RejectsBadTensors) {
    CudaStream stream;
    DeviceBuffer b(4096);
    const auto call = [&](std::initializer_list<int64_t> out, std::initializer_list<int64_t> x,
                          std::initializer_list<int64_t> rows, DType ot = DType::BF16,
                          DType xt = DType::BF16, DType rt = DType::I32) {
        expect_rejected("gather_rows", [&] {
            engine::gather_rows(Tensor(b.data(), ot, out), Tensor(b.data(), xt, x),
                                Tensor(b.data(), rt, rows), stream);
        });
    };
    call({24}, {4, 8}, {3});
    call({3, 8}, {32}, {3});
    call({3, 8}, {4, 8}, {3, 1});
    call({3, 8}, {4, 8}, {3}, DType::F32);
    call({3, 8}, {4, 8}, {3}, DType::BF16, DType::F16);
    call({3, 8}, {4, 8}, {3}, DType::BF16, DType::BF16, DType::I64);
    call({2, 8}, {4, 8}, {3});
    call({3, 7}, {4, 8}, {3});
    call({3, 8}, {0, 8}, {3});
}

class CombineExperts : public ::testing::TestWithParam<std::tuple<int, int, int, int>> {};

TEST_P(CombineExperts, MatchesADoublePrecisionSum) {
    const auto [t, k, n, h] = GetParam();
    const Combine c = random_combine(t, k, n, h, 21);
    for (const size_t shift : {0, 1}) expect_combined(c, combine(c, shift));
}

INSTANTIATE_TEST_SUITE_P(Shapes, CombineExperts,
                         ::testing::Values(std::tuple{4, 8, 32, 2048}, std::tuple{100, 3, 300, 64},
                                           std::tuple{1, 8, 8, 2048}, std::tuple{5, 2, 40, 7},
                                           std::tuple{6, 6, 3, 13}, std::tuple{3, 1, 3, 1},
                                           std::tuple{1, 1, 1, 2049}));

TEST(CombineExperts, RoundsOnlyOnceAtTheEnd) {
    Combine c{1, 3, 3, 1, {}, {}, {0, 1, 2}};
    for (const float v : {1.0f, 0.00390625f, 0.00390625f}) c.expert_out.push_back(to_bf16(v));
    c.weights.assign(3, to_bf16(1.0f));
    EXPECT_EQ(from_bf16(combine(c)[0]), 1.0078125f);
    c.weights = {to_bf16(1.0078125f), to_bf16(1.0f), to_bf16(0.0f)};
    c.expert_out = {to_bf16(1.0078125f), to_bf16(-1.015625f), to_bf16(5.0f)};
    EXPECT_EQ(from_bf16(combine(c)[0]), 0.00006103515625f);
}

TEST(CombineExperts, RoundsHalfwayToEven) {
    Combine c{2, 2, 4, 1, {}, std::vector<uint16_t>(4, to_bf16(1.0f)), {0, 1, 2, 3}};
    for (const float v : {1.0f, 0.00390625f, 1.0078125f, 0.00390625f})
        c.expert_out.push_back(to_bf16(v));
    const auto out = combine(c);
    EXPECT_EQ(from_bf16(out[0]), 1.0f);
    EXPECT_EQ(from_bf16(out[1]), 1.015625f);
}

TEST(CombineExperts, AWeightOfOneIsACopy) {
    Combine c = random_combine(9, 1, 9, 31, 5);
    c.weights.assign(9, to_bf16(1.0f));
    const auto out = combine(c);
    for (size_t t = 0; t < 9; ++t)
        for (size_t h = 0; h < 31; ++h)
            EXPECT_EQ(out[t * 31 + h], c.expert_out[size_t(c.slots[t]) * 31 + h]);
}

TEST(CombineExperts, GivesTheSameBitsOnEveryRun) {
    const Combine c = random_combine(64, 8, 512, 256, 8);
    const auto first = combine(c);
    for (int i = 0; i < 5; ++i) EXPECT_TRUE(combine(c) == first);
}

TEST(CombineExperts, NoRowsIsANoOp) {
    CudaStream stream;
    engine::combine_experts(
        Tensor(nullptr, DType::BF16, {0, 8}), Tensor(nullptr, DType::BF16, {0, 8}),
        Tensor(nullptr, DType::I32, {0, 2}), Tensor(nullptr, DType::BF16, {0, 2}), stream);
}

TEST(CombineExperts, RejectsBadTensors) {
    CudaStream stream;
    DeviceBuffer b(4096);
    const auto call = [&](std::initializer_list<int64_t> out, std::initializer_list<int64_t> x,
                          std::initializer_list<int64_t> slots, std::initializer_list<int64_t> w,
                          DType ot = DType::BF16, DType xt = DType::BF16, DType st = DType::I32,
                          DType wt = DType::BF16) {
        expect_rejected("combine_experts", [&] {
            engine::combine_experts(Tensor(b.data(), ot, out), Tensor(b.data(), xt, x),
                                    Tensor(b.data(), st, slots), Tensor(b.data(), wt, w), stream);
        });
    };
    call({24}, {6, 8}, {3, 2}, {3, 2});
    call({3, 8}, {48}, {3, 2}, {3, 2});
    call({3, 8}, {6, 8}, {6}, {3, 2});
    call({3, 8}, {6, 8}, {3, 2}, {6});
    call({3, 8}, {6, 8}, {3, 2}, {3, 2}, DType::F32);
    call({3, 8}, {6, 8}, {3, 2}, {3, 2}, DType::BF16, DType::F32);
    call({3, 8}, {6, 8}, {3, 2}, {3, 2}, DType::BF16, DType::BF16, DType::F32);
    call({3, 8}, {6, 8}, {3, 2}, {3, 2}, DType::BF16, DType::BF16, DType::I32, DType::F32);
    call({3, 8}, {6, 8}, {3, 2}, {3, 1});
    call({3, 8}, {6, 8}, {3, 2}, {2, 2});
    call({2, 8}, {6, 8}, {3, 2}, {3, 2});
    call({3, 7}, {6, 8}, {3, 2}, {3, 2});
    call({3, 8}, {6, 8}, {3, 0}, {3, 0});
}
