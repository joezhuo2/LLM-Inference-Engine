#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

#include "engine/kernels/gemm_quant.h"
#include "kernels/cuda_check.h"
#include "support/bf16.h"
#include "support/device.h"
#include "support/ggml_quants.h"

using engine::DeviceBuffer;
using engine::DType;
using engine::gemm_quant;
using engine::ggml_block;
using engine::GgmlType;
using engine::QuantMatrix;
using engine::Tensor;
using engine::test::CudaStream;
using engine::test::download;
using engine::test::f16_offsets;
using engine::test::from_bf16;
using engine::test::quant_weight;
using engine::test::QuantWeight;
using engine::test::random_bf16;
using engine::test::random_blocks;
using engine::test::to_bf16;
using engine::test::upload;

namespace {

constexpr int64_t kGuard = 256;

struct Problem {
    GgmlType type;
    int64_t b, rows, cols;
    std::vector<uint16_t> x;
    std::vector<uint8_t> w;
};

std::string type_name(GgmlType type) {
    switch (type) {
        case GgmlType::Q8_0:
            return "Q8_0";
        case GgmlType::Q2_K:
            return "Q2_K";
        case GgmlType::Q3_K:
            return "Q3_K";
        case GgmlType::Q4_K:
            return "Q4_K";
        default:
            return "Q5_K";
    }
}

int64_t blocks_of(GgmlType type, int64_t rows, int64_t cols) {
    return rows * (cols / ggml_block(type).elements);
}

Problem random_problem(GgmlType type, int64_t b, int64_t rows, int64_t cols, uint32_t seed) {
    return {type,
            b,
            rows,
            cols,
            random_bf16(size_t(b * cols), seed),
            random_blocks(type, blocks_of(type, rows, cols), seed + 1)};
}

std::vector<uint16_t> run(const Problem& p, uint32_t seed = 99) {
    const int64_t n = p.b * p.rows;
    const auto init = random_bf16(size_t(n + 2 * kGuard), seed);
    DeviceBuffer y = upload(init);
    DeviceBuffer x = upload(p.x.empty() ? std::vector<uint16_t>{0} : p.x);
    DeviceBuffer w = upload(p.w);

    CudaStream stream;
    gemm_quant(Tensor(static_cast<uint16_t*>(y.data()) + kGuard, DType::BF16, {p.b, p.rows}),
               Tensor(x.data(), DType::BF16, {p.b, p.cols}), {w.data(), p.type, p.rows, p.cols},
               stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));

    if (!p.x.empty()) {
        EXPECT_EQ(download<uint16_t>(x), p.x) << "x was modified";
    }
    EXPECT_EQ(download<uint8_t>(w), p.w) << "w was modified";
    const auto after = download<uint16_t>(y);
    for (int64_t i = 0; i < kGuard; ++i) {
        EXPECT_EQ(after[size_t(i)], init[size_t(i)]) << "write before y at " << i - kGuard;
        EXPECT_EQ(after[size_t(kGuard + n + i)], init[size_t(kGuard + n + i)])
            << "write after y at " << i;
    }
    return {after.begin() + kGuard, after.begin() + kGuard + n};
}

void check(const Problem& p) {
    const auto y = run(p);
    const auto block = ggml_block(p.type);
    std::vector<QuantWeight> row(static_cast<size_t>(p.cols));
    size_t outside = 0;
    int64_t first_row = -1, first_col = -1;
    for (int64_t r = 0; r < p.rows; ++r) {
        const uint8_t* blocks = &p.w[size_t(r * (p.cols / block.elements) * block.bytes)];
        for (int64_t c = 0; c < p.cols; ++c)
            row[size_t(c)] = quant_weight(p.type, blocks + c / block.elements * block.bytes,
                                          int(c % block.elements));
        for (int64_t i = 0; i < p.b; ++i) {
            double ref = 0.0, spread = 0.0;
            for (int64_t c = 0; c < p.cols; ++c) {
                const double x = from_bf16(p.x[size_t(i * p.cols + c)]);
                const QuantWeight& q = row[size_t(c)];
                ref += x * (double(q.scaled) - double(q.min));
                spread += std::fabs(x) * (std::fabs(double(q.scaled)) + std::fabs(double(q.min)));
            }
            const double tol = 0x1p-7 * std::fabs(ref) + 1e-4 * spread + 1e-6;
            const double got = from_bf16(y[size_t(i * p.rows + r)]);
            if (!(std::fabs(got - ref) <= tol) && outside++ == 0) {
                first_row = i;
                first_col = r;
            }
        }
    }
    EXPECT_EQ(outside, 0u) << "first at row " << first_row << ", col " << first_col;
}

void set_f16(std::vector<uint8_t>& blocks, size_t at, uint16_t bits) {
    std::memcpy(&blocks[at], &bits, sizeof bits);
}

struct Shape {
    int64_t b, rows, cols;
};

class GemmQuantTypeTest : public ::testing::TestWithParam<GgmlType> {};
class GemmQuantShapeTest : public ::testing::TestWithParam<std::tuple<GgmlType, Shape>> {};

const auto kTypes = ::testing::Values(GgmlType::Q8_0, GgmlType::Q2_K, GgmlType::Q3_K,
                                      GgmlType::Q4_K, GgmlType::Q5_K);

}  // namespace

TEST_P(GemmQuantTypeTest, UnitVectorsReadEveryWeight) {
    constexpr int64_t kCols = 512;
    Problem p = random_problem(GetParam(), kCols, 3, kCols, 21);
    p.x.assign(size_t(kCols * kCols), to_bf16(0.0f));
    for (int64_t i = 0; i < kCols; ++i) p.x[size_t(i * kCols + i)] = to_bf16(1.0f);
    check(p);
}

TEST_P(GemmQuantTypeTest, PowerOfTwoScalesAreExact) {
    const auto block = ggml_block(GetParam());
    constexpr uint16_t kOne = 0x3C00, kMinusTwo = 0xC000;
    Problem p = random_problem(GetParam(), 256, 2, 256, 22);
    for (size_t at = 0; at < p.w.size(); at += size_t(block.bytes)) {
        uint16_t bits = kOne;
        for (const size_t offset : f16_offsets(p.type)) {
            set_f16(p.w, at + offset, bits);
            bits = kMinusTwo;
        }
    }
    p.x.assign(256 * 256, to_bf16(0.0f));
    for (size_t i = 0; i < 256; ++i) p.x[i * 256 + i] = to_bf16(1.0f);

    const auto got = run(p);
    for (int64_t r = 0; r < 2; ++r)
        for (int64_t c = 0; c < 256; ++c) {
            const int64_t at = (r * 256 + c) / block.elements * block.bytes;
            const float want =
                quant_weight(p.type, &p.w[size_t(at)], int(c % block.elements)).value();
            EXPECT_EQ(from_bf16(got[size_t(c * 2 + r)]), from_bf16(to_bf16(want)))
                << "row " << r << ", col " << c;
        }
}

TEST_P(GemmQuantTypeTest, SubnormalScales) {
    Problem p{GetParam(), 4,  16,
              512,        {}, random_blocks(GetParam(), blocks_of(GetParam(), 16, 512), 23, 0, 0)};
    for (int i = 0; i < 4 * 512; ++i) p.x.push_back(to_bf16(float((i * 37) % 256 - 128)));
    check(p);
}

TEST_P(GemmQuantTypeTest, ZeroScalesGiveZero) {
    Problem p = random_problem(GetParam(), 2, 5, 256, 24);
    for (size_t at = 0; at < p.w.size(); at += size_t(ggml_block(p.type).bytes))
        for (const size_t offset : f16_offsets(p.type)) set_f16(p.w, at + offset, 0);
    for (const uint16_t v : run(p)) EXPECT_EQ(from_bf16(v), 0.0f);
}

TEST_P(GemmQuantTypeTest, ARowDoesNotDependOnItsBatch) {
    const Problem p = random_problem(GetParam(), 7, 33, 768, 25);
    const auto all = run(p);
    EXPECT_EQ(run(p), all);
    for (const int64_t b : {0, 3, 6}) {
        const Problem alone{
            p.type, 1, p.rows, p.cols, {p.x.begin() + b * p.cols, p.x.begin() + (b + 1) * p.cols},
            p.w};
        EXPECT_EQ(run(alone),
                  std::vector<uint16_t>(all.begin() + b * p.rows, all.begin() + (b + 1) * p.rows));
    }
}

TEST_P(GemmQuantTypeTest, NoRowsOfXIsANoOp) {
    Problem p = random_problem(GetParam(), 1, 8, 256, 26);
    p.b = 0;
    p.x.clear();
    EXPECT_TRUE(run(p).empty());
    EXPECT_NO_THROW(gemm_quant(Tensor(nullptr, DType::BF16, {0, 8}),
                               Tensor(nullptr, DType::BF16, {0, 256}),
                               {nullptr, GetParam(), 8, 256}, nullptr));
}

TEST_P(GemmQuantTypeTest, RejectsBadArguments) {
    DeviceBuffer buf(4096);
    void* p = buf.data();
    const GgmlType type = GetParam();
    const Tensor y(p, DType::BF16, {2, 5});
    const Tensor x(p, DType::BF16, {2, 256});
    const QuantMatrix w{p, type, 5, 256};
    const engine::Stream s = nullptr;

    EXPECT_THROW(gemm_quant(Tensor(p, DType::F32, {2, 5}), x, w, s), std::invalid_argument);
    EXPECT_THROW(gemm_quant(Tensor(p, DType::BF16, {10}), x, w, s), std::invalid_argument);
    EXPECT_THROW(gemm_quant(Tensor(p, DType::BF16, {2, 4}), x, w, s), std::invalid_argument);
    EXPECT_THROW(gemm_quant(Tensor(p, DType::BF16, {3, 5}), x, w, s), std::invalid_argument);
    EXPECT_THROW(gemm_quant(y, Tensor(p, DType::F32, {2, 256}), w, s), std::invalid_argument);
    EXPECT_THROW(gemm_quant(y, Tensor(p, DType::BF16, {512}), w, s), std::invalid_argument);
    EXPECT_THROW(gemm_quant(y, x, {p, type, 5, 512}, s), std::invalid_argument);
    EXPECT_THROW(gemm_quant(y, x, {nullptr, type, 5, 256}, s), std::invalid_argument);
    EXPECT_THROW(gemm_quant(y, x, {p, GgmlType::BF16, 5, 256}, s), std::invalid_argument);
    EXPECT_THROW(gemm_quant(y, x, {p, GgmlType::IQ4_NL, 5, 256}, s), std::invalid_argument);
    EXPECT_THROW(gemm_quant(Tensor(p, DType::BF16, {2, 0}), x, {p, type, 0, 256}, s),
                 std::invalid_argument);
    EXPECT_THROW(gemm_quant(y, Tensor(p, DType::BF16, {2, 0}), {p, type, 5, 0}, s),
                 std::invalid_argument);
    EXPECT_THROW(gemm_quant(y, Tensor(p, DType::BF16, {2, 240}), {p, type, 5, 240}, s),
                 std::invalid_argument);
}

INSTANTIATE_TEST_SUITE_P(Types, GemmQuantTypeTest, kTypes,
                         [](const auto& info) { return type_name(info.param); });

TEST_P(GemmQuantShapeTest, MatchesCpuReference) {
    const auto& [type, s] = GetParam();
    check(random_problem(type, s.b, s.rows, s.cols, 1234));
}

INSTANTIATE_TEST_SUITE_P(
    Shapes, GemmQuantShapeTest,
    ::testing::Combine(kTypes,
                       ::testing::Values(Shape{1, 1, 256}, Shape{3, 7, 512}, Shape{17, 65, 768},
                                         Shape{1, 1280, 5120}, Shape{2, 2304, 5120},
                                         Shape{5, 5120, 2304}, Shape{64, 48, 2048})),
    [](const auto& info) {
        const Shape& s = std::get<1>(info.param);
        return type_name(std::get<0>(info.param)) + "_B" + std::to_string(s.b) + "_rows" +
               std::to_string(s.rows) + "_cols" + std::to_string(s.cols);
    });
