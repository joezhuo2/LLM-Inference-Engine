#include <gtest/gtest.h>

#include <algorithm>
#include <cstdint>
#include <random>
#include <stdexcept>
#include <vector>

#include "engine/kernels/patch_token_ids.h"
#include "kernels/cuda_check.h"
#include "support/device.h"

using engine::DeviceBuffer;
using engine::DType;
using engine::patch_token_ids;
using engine::Tensor;
using engine::test::CudaStream;
using engine::test::download;
using engine::test::upload;

namespace {

constexpr int64_t kGuard = 64;

std::vector<int32_t> run(const std::vector<int32_t>& ids, const std::vector<int32_t>& sampled,
                         const std::vector<int32_t>& rows) {
    const auto t = int64_t(ids.size());
    std::vector<int32_t> guarded(size_t(t + 2 * kGuard), -77);
    std::copy(ids.begin(), ids.end(), guarded.begin() + kGuard);
    DeviceBuffer out = upload(guarded);
    DeviceBuffer from = upload(sampled.empty() ? std::vector<int32_t>{0} : sampled);
    DeviceBuffer source = upload(rows);

    CudaStream stream;
    patch_token_ids(Tensor(static_cast<int32_t*>(out.data()) + kGuard, DType::I32, {t}),
                    Tensor(from.data(), DType::I32, {int64_t(sampled.size())}),
                    Tensor(source.data(), DType::I32, {t}), stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));

    if (!sampled.empty()) {
        EXPECT_EQ(download<int32_t>(from), sampled) << "sampled was modified";
    }
    EXPECT_EQ(download<int32_t>(source), rows) << "source_rows was modified";
    const auto after = download<int32_t>(out);
    for (size_t i = 0; i < size_t(kGuard); ++i) {
        EXPECT_EQ(after[i], -77) << "write before ids";
        EXPECT_EQ(after[size_t(kGuard + t) + i], -77) << "write after ids";
    }
    return {after.begin() + kGuard, after.begin() + kGuard + t};
}

using Ints = std::vector<int32_t>;

}  // namespace

TEST(PatchTokenIds, CopiesTheTokenOfTheSourceRow) {
    EXPECT_EQ(run({0, 0, 0}, {11, 12, 13, 14}, {3, 0, 2}), (Ints{14, 11, 13}));
}

TEST(PatchTokenIds, NegativeRowsKeepTheirToken) {
    EXPECT_EQ(run({5, 6, 7, 8}, {11, 12}, {-1, 1, -1, 0}), (Ints{5, 12, 7, 11}));
}

TEST(PatchTokenIds, NothingSampled) {
    EXPECT_EQ(run({5, 6}, {}, {-1, -1}), (Ints{5, 6}));
}

TEST(PatchTokenIds, NoRowsIsANoOp) {
    EXPECT_NO_THROW(patch_token_ids(Tensor(nullptr, DType::I32, {0}),
                                    Tensor(nullptr, DType::I32, {0}),
                                    Tensor(nullptr, DType::I32, {0}), nullptr));
}

TEST(PatchTokenIds, MatchesAHostLoopAtEverySize) {
    std::mt19937 rng(5);
    for (const int t : {1, 2, 3, 15, 16, 17, 63, 64, 65, 255, 256, 257, 1000}) {
        const int s = 1 + int(rng() % 1200);
        Ints ids(size_t(t), 0), sampled(size_t(s), 0), rows(size_t(t), 0);
        for (int32_t& v : ids) v = int32_t(rng() % 32000);
        for (int32_t& v : sampled) v = int32_t(rng() % 32000);
        for (int32_t& v : rows) v = rng() % 4 == 0 ? -1 : int32_t(rng() % uint32_t(s));
        Ints want = ids;
        for (size_t i = 0; i < want.size(); ++i)
            if (rows[i] >= 0) want[i] = sampled[size_t(rows[i])];
        EXPECT_EQ(run(ids, sampled, rows), want) << "T = " << t;
    }
}

TEST(PatchTokenIds, RejectsBadArguments) {
    DeviceBuffer buf(4096);
    void* p = buf.data();
    const Tensor ids(p, DType::I32, {4}), sampled(p, DType::I32, {3}), rows(p, DType::I32, {4});
    const engine::Stream s = nullptr;

    EXPECT_THROW(patch_token_ids(Tensor(p, DType::F32, {4}), sampled, rows, s),
                 std::invalid_argument);
    EXPECT_THROW(patch_token_ids(Tensor(p, DType::I32, {4, 1}), sampled, rows, s),
                 std::invalid_argument);
    EXPECT_THROW(patch_token_ids(Tensor(p, DType::I32, {3}), sampled, rows, s),
                 std::invalid_argument);
    EXPECT_THROW(patch_token_ids(ids, Tensor(p, DType::I64, {3}), rows, s), std::invalid_argument);
    EXPECT_THROW(patch_token_ids(ids, Tensor(p, DType::I32, {3, 1}), rows, s),
                 std::invalid_argument);
    EXPECT_THROW(patch_token_ids(ids, sampled, Tensor(p, DType::I64, {4}), s),
                 std::invalid_argument);
    EXPECT_THROW(patch_token_ids(ids, sampled, Tensor(p, DType::I32, {4, 1}), s),
                 std::invalid_argument);
    EXPECT_THROW(patch_token_ids(ids, sampled, Tensor(p, DType::I32, {5}), s),
                 std::invalid_argument);
}
