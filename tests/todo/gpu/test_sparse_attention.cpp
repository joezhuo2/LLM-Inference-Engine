#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "engine/kernels/sparse_attention.h"
#include "kernels/cuda_check.h"
#include "support/bf16.h"
#include "support/device.h"

using engine::compress_kv;
using engine::DeviceBuffer;
using engine::DType;
using engine::index_scores;
using engine::sparse_attention;
using engine::Tensor;
using engine::top_blocks;
using engine::top_rows;
using engine::test::CudaStream;
using engine::test::download;
using engine::test::from_bf16;
using engine::test::random_bf16;
using engine::test::to_bf16;
using engine::test::upload;

namespace {

using Bf16s = std::vector<uint16_t>;
using Floats = std::vector<float>;
using Ints = std::vector<int32_t>;

constexpr size_t kGuard = 128;
constexpr float kInf = std::numeric_limits<float>::infinity();
constexpr uint16_t kNan = 0x7FC1;

template <typename T>
class Output {
public:
    Output(size_t n, T filler) : n_(n), filler_(filler), buffer_(upload(filled())) {}

    T* data() { return static_cast<T*>(buffer_.data()) + kGuard; }

    std::vector<T> read() const {
        const auto all = download<T>(buffer_);
        for (size_t i = 0; i < kGuard; ++i) {
            EXPECT_EQ(all[i], filler_) << "write before the output";
            EXPECT_EQ(all[kGuard + n_ + i], filler_) << "write after the output";
        }
        return {all.begin() + kGuard, all.begin() + std::ptrdiff_t(kGuard + n_)};
    }

private:
    std::vector<T> filled() const { return std::vector<T>(n_ + 2 * kGuard, filler_); }

    size_t n_;
    T filler_;
    DeviceBuffer buffer_;
};

template <typename T>
class Input {
public:
    explicit Input(const std::vector<T>& host)
        : host_(host.empty() ? std::vector<T>(1) : host), buffer_(upload(host_)) {}

    void* data() const { return const_cast<void*>(static_cast<const void*>(buffer_.data())); }

    void expect_unchanged(const char* name) const {
        const auto now = download<T>(buffer_);
        EXPECT_EQ(std::memcmp(now.data(), host_.data(), host_.size() * sizeof(T)), 0)
            << name << " was modified";
    }

private:
    std::vector<T> host_;
    DeviceBuffer buffer_;
};

Bf16s bf16s(const Floats& v) {
    Bf16s out;
    for (const float f : v) out.push_back(to_bf16(f));
    return out;
}

Floats floats(const Bf16s& v) {
    Floats out;
    for (const uint16_t b : v) out.push_back(from_bf16(b));
    return out;
}

Bf16s run_compress(int64_t g, int64_t r, int64_t d, const Bf16s& values, const Bf16s& scores) {
    Output<uint16_t> out(size_t(g * d), 0xA5A5);
    const Input<uint16_t> v(values), s(scores);
    CudaStream stream;
    compress_kv(Tensor(out.data(), DType::BF16, {g, d}), Tensor(v.data(), DType::BF16, {g, r, d}),
                Tensor(s.data(), DType::BF16, {g, r, d}), stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    v.expect_unchanged("values");
    s.expect_unchanged("scores");
    return out.read();
}

Floats run_index(int64_t t, int64_t h, int64_t d, int64_t c, const Bf16s& q, const Bf16s& weights,
                 const Bf16s& keys, const Ints& visible) {
    Output<float> out(size_t(t * c), 12345.0f);
    const Input<uint16_t> qd(q), wd(weights), kd(keys);
    const Input<int32_t> vd(visible);
    CudaStream stream;
    index_scores(Tensor(out.data(), DType::F32, {t, c}), Tensor(qd.data(), DType::BF16, {t, h, d}),
                 Tensor(wd.data(), DType::BF16, {t, h}), Tensor(kd.data(), DType::BF16, {c, d}),
                 Tensor(vd.data(), DType::I32, {t}), stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    qd.expect_unchanged("q");
    kd.expect_unchanged("keys");
    return out.read();
}

Ints run_top_blocks(int64_t t, int64_t c, int64_t k, int64_t block, const Floats& scores,
                    const Ints& visible) {
    Output<int32_t> out(size_t(t * k), -77);
    const Input<float> sd(scores);
    const Input<int32_t> vd(visible);
    CudaStream stream;
    top_blocks(Tensor(out.data(), DType::I32, {t, k}), Tensor(sd.data(), DType::F32, {t, c}),
               Tensor(vd.data(), DType::I32, {t}), block, stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    sd.expect_unchanged("scores");
    return out.read();
}

Ints run_top_rows(int64_t t, int64_t c, int64_t k, const Floats& scores, const Ints& blocks = {},
                  int64_t per_token = 0, int64_t block = 0) {
    Output<int32_t> out(size_t(t * k), -77);
    const Input<float> sd(scores);
    const Input<int32_t> bd(blocks);
    CudaStream stream;
    top_rows(Tensor(out.data(), DType::I32, {t, k}), Tensor(sd.data(), DType::F32, {t, c}),
             per_token > 0 ? Tensor(bd.data(), DType::I32, {t, per_token}) : Tensor(), block,
             stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    sd.expect_unchanged("scores");
    return out.read();
}

Ints best(std::vector<std::pair<float, int32_t>> candidates, size_t k) {
    std::ranges::sort(candidates, [](const auto& a, const auto& b) {
        return a.first != b.first ? a.first > b.first : a.second < b.second;
    });
    candidates.resize(std::min(candidates.size(), k));
    Ints ids;
    for (const auto& [score, id] : candidates) ids.push_back(id);
    std::ranges::sort(ids);
    ids.resize(k, -1);
    return ids;
}

Ints expected_blocks(int64_t c, int64_t k, int64_t block, const float* scores, int32_t visible) {
    if (visible == 0) return Ints(size_t(k), -1);
    std::vector<std::pair<float, int32_t>> candidates;
    const int32_t newest = int32_t((visible - 1) / block);
    for (int32_t b = 0; b <= newest; ++b) {
        float top = -kInf;
        for (int64_t i = b * block; i < std::min((b + 1) * block, c); ++i)
            top = std::max(top, scores[i]);
        candidates.emplace_back(b == newest ? kInf : top, b);
    }
    return best(candidates, size_t(k));
}

Ints expected_rows(int64_t c, int64_t k, const float* scores, const int32_t* blocks,
                   int64_t per_token, int64_t block) {
    std::vector<std::pair<float, int32_t>> candidates;
    for (int32_t i = 0; i < c; ++i) {
        const bool allowed = blocks == nullptr ||
                             std::find(blocks, blocks + per_token, i / block) != blocks + per_token;
        if (allowed && scores[i] != -kInf) candidates.emplace_back(scores[i], i);
    }
    return best(candidates, size_t(k));
}

Floats tied_scores(int64_t t, int64_t c, const Ints& visible, uint32_t seed, int levels) {
    std::mt19937 rng(seed);
    Floats out(size_t(t * c), -kInf);
    for (int64_t i = 0; i < t; ++i)
        for (int64_t j = 0; j < visible[size_t(i)]; ++j)
            out[size_t(i * c + j)] = float(int(rng() % uint32_t(levels)) - levels / 2) * 0.125f;
    return out;
}

struct Problem {
    int64_t t = 1, h = 4, d = 32, n = 40, window = 16, c = 50, k = 12;
    Bf16s q, window_kv, compressed;
    Ints positions, rows;
    Floats sinks;
};

Problem problem(int64_t t, int64_t h, int64_t d, int64_t n, int64_t window, int64_t c, int64_t k,
                int32_t first, uint32_t seed) {
    std::mt19937 rng(seed);
    Problem p{t, h, d, n, window, c, k, {}, {}, {}, {}, {}, {}};
    p.q = random_bf16(size_t(t * h * d), seed + 1, -2.0f, 2.0f);
    p.window_kv = random_bf16(size_t(n * d), seed + 2);
    p.compressed = random_bf16(size_t(c * d), seed + 3);
    for (int32_t i = 0; i < t; ++i) p.positions.push_back(first + i);
    for (int64_t i = 0; i < t; ++i) {
        Ints ids(static_cast<size_t>(c));
        for (size_t j = 0; j < ids.size(); ++j) ids[j] = int32_t(j);
        std::ranges::shuffle(ids, rng);
        ids.resize(k > 0 ? std::min(ids.size(), size_t(rng() % uint32_t(k + 1))) : 0);
        std::ranges::sort(ids);
        ids.resize(size_t(k), -1);
        p.rows.insert(p.rows.end(), ids.begin(), ids.end());
    }
    for (int64_t i = 0; i < h; ++i) p.sinks.push_back(float(int(rng() % 9) - 4) * 0.5f);
    return p;
}

Bf16s run(const Problem& p) {
    Output<uint16_t> out(size_t(p.t * p.h * p.d), 0xA5A5);
    const Input<uint16_t> q(p.q), w(p.window_kv), c(p.compressed);
    const Input<int32_t> pos(p.positions), rows(p.rows);
    const Input<float> sinks(p.sinks);
    const bool dense = p.c == 0 || p.k == 0;
    CudaStream stream;
    sparse_attention(Tensor(out.data(), DType::BF16, {p.t, p.h, p.d}),
                     Tensor(q.data(), DType::BF16, {p.t, p.h, p.d}),
                     Tensor(w.data(), DType::BF16, {p.n, p.d}),
                     Tensor(pos.data(), DType::I32, {p.t}), p.window,
                     Tensor(dense ? nullptr : c.data(), DType::BF16, {p.c, p.d}),
                     Tensor(dense ? nullptr : rows.data(), DType::I32, {p.t, p.k}),
                     Tensor(sinks.data(), DType::F32, {p.h}), stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    q.expect_unchanged("q");
    w.expect_unchanged("window_kv");
    c.expect_unchanged("compressed_kv");
    rows.expect_unchanged("rows");
    return out.read();
}

void check(const Problem& p) {
    const Floats q = floats(p.q), window = floats(p.window_kv), compressed = floats(p.compressed);
    const Bf16s got = run(p);
    size_t outside = 0;
    std::string first;
    for (int64_t t = 0; t < p.t; ++t) {
        std::vector<const float*> keys;
        const int64_t pos = p.positions[size_t(t)];
        for (int64_t j = std::max<int64_t>(0, pos - p.window + 1); j <= pos; ++j)
            keys.push_back(&window[size_t(j % p.n * p.d)]);
        for (int64_t k = 0; k < p.k; ++k) {
            const int32_t row = p.rows[size_t(t * p.k + k)];
            if (row < 0) break;
            keys.push_back(&compressed[size_t(row * p.d)]);
        }
        for (int64_t h = 0; h < p.h; ++h) {
            const float* query = &q[size_t((t * p.h + h) * p.d)];
            std::vector<double> scores;
            double top = double(p.sinks[size_t(h)]);
            for (const float* key : keys) {
                double dot = 0.0;
                for (int64_t d = 0; d < p.d; ++d) dot += double(query[d]) * double(key[d]);
                scores.push_back(dot / std::sqrt(double(p.d)));
                top = std::max(top, scores.back());
            }
            double total = std::exp(double(p.sinks[size_t(h)]) - top);
            for (double& s : scores) total += s = std::exp(s - top);
            for (int64_t d = 0; d < p.d; ++d) {
                double want = 0.0, spread = 0.0;
                for (size_t j = 0; j < keys.size(); ++j) {
                    want += scores[j] / total * double(keys[j][d]);
                    spread += scores[j] / total * std::fabs(double(keys[j][d]));
                }
                const double value = from_bf16(got[size_t((t * p.h + h) * p.d + d)]);
                if (!(std::fabs(value - want) <= (spread + std::fabs(want)) / 64.0 + 1e-12) &&
                    outside++ == 0)
                    first = "token " + std::to_string(t) + ", head " + std::to_string(h) +
                            ", channel " + std::to_string(d) + ": " + std::to_string(value) +
                            " instead of " + std::to_string(want);
            }
        }
    }
    EXPECT_EQ(outside, 0u) << first;
}

const engine::Stream kNoStream = nullptr;

}  // namespace

TEST(CompressKv, HandExample) {
    const Floats values{1, 2, 3, 6, 10, 20, 30, 40};
    const Floats scores{0, 5, 0, 5, 100, -100, -100, 100};
    EXPECT_EQ(run_compress(2, 2, 2, bf16s(values), bf16s(scores)), bf16s({2, 4, 10, 40}));
}

TEST(CompressKv, OneTokenPerGroupIsACopy) {
    Bf16s values = random_bf16(5 * 33, 3);
    values[7] = 0x8000;
    EXPECT_EQ(run_compress(5, 1, 33, values, random_bf16(5 * 33, 4, -9.0f, 9.0f)), values);
}

TEST(CompressKv, MatchesCpuReference) {
    for (const auto& [g, r, d] : {std::array<int64_t, 3>{1, 2, 512},
                                  {7, 2, 512},
                                  {64, 2, 512},
                                  {3, 4, 33},
                                  {130, 2, 5},
                                  {1, 2, 1}}) {
        for (const float reach : {3.0f, 1e30f}) {
            const Bf16s values = random_bf16(size_t(g * r * d), 5);
            const Bf16s scores = random_bf16(size_t(g * r * d), 6, -reach, reach);
            const Bf16s got = run_compress(g, r, d, values, scores);
            size_t outside = 0;
            for (int64_t i = 0; i < g; ++i)
                for (int64_t c = 0; c < d; ++c) {
                    const auto at = [&](const Bf16s& v, int64_t j) {
                        return double(from_bf16(v[size_t((i * r + j) * d + c)]));
                    };
                    double top = -INFINITY, total = 0.0, want = 0.0, spread = 0.0;
                    for (int64_t j = 0; j < r; ++j) top = std::max(top, at(scores, j));
                    for (int64_t j = 0; j < r; ++j) total += std::exp(at(scores, j) - top);
                    for (int64_t j = 0; j < r; ++j) {
                        const double term = std::exp(at(scores, j) - top) / total * at(values, j);
                        want += term;
                        spread += std::fabs(term);
                    }
                    const double value = from_bf16(got[size_t(i * d + c)]);
                    const double tol = 0x1p-7 * std::fabs(want) + 1e-5 * spread + 1e-30;
                    outside += !(std::fabs(value - want) <= tol);
                }
            EXPECT_EQ(outside, 0u) << g << " groups of " << r << " by " << d;
        }
    }
}

TEST(CompressKv, NoGroupsAndBadArguments) {
    EXPECT_NO_THROW(compress_kv(Tensor(nullptr, DType::BF16, {0, 8}),
                                Tensor(nullptr, DType::BF16, {0, 2, 8}),
                                Tensor(nullptr, DType::BF16, {0, 2, 8}), kNoStream));
    DeviceBuffer buf(4096);
    void* p = buf.data();
    const Tensor out(p, DType::BF16, {3, 8}), in(p, DType::BF16, {3, 2, 8});
    EXPECT_THROW(compress_kv(Tensor(p, DType::F32, {3, 8}), in, in, kNoStream),
                 std::invalid_argument);
    EXPECT_THROW(compress_kv(Tensor(p, DType::BF16, {3, 7}), in, in, kNoStream),
                 std::invalid_argument);
    EXPECT_THROW(compress_kv(Tensor(p, DType::BF16, {2, 8}), in, in, kNoStream),
                 std::invalid_argument);
    EXPECT_THROW(compress_kv(Tensor(p, DType::BF16, {24}), in, in, kNoStream),
                 std::invalid_argument);
    EXPECT_THROW(compress_kv(out, Tensor(p, DType::BF16, {6, 8}), in, kNoStream),
                 std::invalid_argument);
    EXPECT_THROW(compress_kv(out, in, Tensor(p, DType::F32, {3, 2, 8}), kNoStream),
                 std::invalid_argument);
    EXPECT_THROW(compress_kv(out, in, Tensor(p, DType::BF16, {3, 3, 8}), kNoStream),
                 std::invalid_argument);
    EXPECT_THROW(compress_kv(out, Tensor(p, DType::BF16, {3, 0, 8}),
                             Tensor(p, DType::BF16, {3, 0, 8}), kNoStream),
                 std::invalid_argument);
}

TEST(IndexScores, HandExample) {
    const Floats q{1, 0, 0, 1, 2, 2, -1, 0};
    const Floats weights{3, -2, 0.5f, 10};
    const Floats keys{1, 1, -4, 2, 5, -1};
    EXPECT_EQ(run_index(2, 2, 2, 3, bf16s(q), bf16s(weights), bf16s(keys), {3, 2}),
              (Floats{1, -4, 15, 2, 40, -kInf}));
}

TEST(IndexScores, RowsThatAreNotVisibleAreNeverRead) {
    Bf16s keys = random_bf16(20 * 16, 8);
    std::fill(keys.begin() + 11 * 16, keys.end(), kNan);
    const Floats got =
        run_index(3, 2, 16, 20, random_bf16(3 * 2 * 16, 9), random_bf16(6, 10), keys, {0, 11, 4});
    for (size_t t = 0; t < 3; ++t)
        for (size_t c = 0; c < 20; ++c) {
            const float s = got[t * 20 + c];
            if (c < std::array<size_t, 3>{0, 11, 4}[t])
                EXPECT_TRUE(std::isfinite(s)) << t << ", " << c;
            else
                EXPECT_EQ(s, -kInf) << t << ", " << c;
        }
}

TEST(IndexScores, MatchesCpuReference) {
    for (const auto& [t, h, d, c] : {std::array<int64_t, 4>{1, 32, 128, 3000},
                                     {5, 32, 128, 257},
                                     {33, 3, 20, 65},
                                     {1, 1, 1, 1}}) {
        const Bf16s q = random_bf16(size_t(t * h * d), 11), k = random_bf16(size_t(c * d), 12);
        const Bf16s w = random_bf16(size_t(t * h), 13);
        const Floats got = run_index(t, h, d, c, q, w, k, Ints(size_t(t), int32_t(c)));
        const Floats qf = floats(q), kf = floats(k), wf = floats(w);
        size_t outside = 0;
        for (int64_t i = 0; i < t; ++i)
            for (int64_t j = 0; j < c; ++j) {
                double want = 0.0, spread = 0.0;
                for (int64_t head = 0; head < h; ++head) {
                    const double weight = wf[size_t(i * h + head)];
                    double dot = 0.0;
                    for (int64_t x = 0; x < d; ++x) {
                        const double term = double(qf[size_t((i * h + head) * d + x)]) *
                                            double(kf[size_t(j * d + x)]);
                        dot += term;
                        spread += std::fabs(term * weight);
                    }
                    want += std::max(dot, 0.0) * weight;
                }
                outside += !(std::fabs(got[size_t(i * c + j)] - want) <= 1e-4 * spread + 1e-6);
            }
        EXPECT_EQ(outside, 0u) << t << " tokens, " << c << " rows";
    }
}

TEST(IndexScores, NothingToDoAndBadArguments) {
    const auto bf = [](void* p, std::initializer_list<int64_t> s) {
        return Tensor(p, DType::BF16, s);
    };
    const auto i32 = [](void* p, std::initializer_list<int64_t> s) {
        return Tensor(p, DType::I32, s);
    };
    EXPECT_NO_THROW(index_scores(Tensor(nullptr, DType::F32, {0, 5}), bf(nullptr, {0, 2, 4}),
                                 bf(nullptr, {0, 2}), bf(nullptr, {5, 4}), i32(nullptr, {0}),
                                 kNoStream));
    EXPECT_NO_THROW(index_scores(Tensor(nullptr, DType::F32, {3, 0}), bf(nullptr, {3, 2, 4}),
                                 bf(nullptr, {3, 2}), bf(nullptr, {0, 4}), i32(nullptr, {3}),
                                 kNoStream));
    DeviceBuffer buf(4096);
    void* p = buf.data();
    const Tensor s(p, DType::F32, {3, 5}), q = bf(p, {3, 2, 4}), w = bf(p, {3, 2}),
                                           k = bf(p, {5, 4}), v = i32(p, {3});
    const auto rejects = [&](const Tensor& a, const Tensor& b, const Tensor& c, const Tensor& d,
                             const Tensor& e) {
        EXPECT_THROW(index_scores(a, b, c, d, e, kNoStream), std::invalid_argument);
    };
    rejects(bf(p, {3, 5}), q, w, k, v);
    rejects(Tensor(p, DType::F32, {3, 4}), q, w, k, v);
    rejects(Tensor(p, DType::F32, {2, 5}), q, w, k, v);
    rejects(s, bf(p, {3, 8}), w, k, v);
    rejects(s, q, bf(p, {3, 3}), k, v);
    rejects(s, q, bf(p, {2, 2}), k, v);
    rejects(s, q, w, bf(p, {5, 3}), v);
    rejects(s, q, w, Tensor(p, DType::F32, {5, 4}), v);
    rejects(s, q, w, k, i32(p, {2}));
    rejects(s, q, w, k, Tensor(p, DType::F32, {3}));
}

TEST(TopBlocks, HandExamples) {
    const Floats scores{1, 9, 2, 3, 8, 0, -5, 4, 4, -kInf};
    EXPECT_EQ(run_top_blocks(1, 10, 3, 2, scores, {9}), (Ints{0, 2, 4}));
    EXPECT_EQ(run_top_blocks(1, 10, 1, 2, scores, {9}), (Ints{4}));
    EXPECT_EQ(run_top_blocks(1, 10, 7, 2, scores, {9}), (Ints{0, 1, 2, 3, 4, -1, -1}));
    EXPECT_EQ(run_top_blocks(1, 10, 2, 2, scores, {0}), (Ints{-1, -1}));
}

TEST(TopBlocks, TheNewestBlockIsAlwaysKept) {
    Floats scores(24, 5.0f);
    scores[20] = -100.0f;
    std::fill(scores.begin() + 21, scores.end(), -kInf);
    EXPECT_EQ(run_top_blocks(1, 24, 2, 4, scores, {21}), (Ints{0, 5}));
}

TEST(TopBlocks, MatchesAHostSortWithTies) {
    for (const auto& [t, c, k, block] : {std::array<int64_t, 4>{1, 20000, 2048, 8},
                                         {6, 1003, 40, 8},
                                         {40, 65, 9, 3},
                                         {3, 5, 8, 8},
                                         {2, 4096, 512, 1}}) {
        Ints visible;
        for (int64_t i = 0; i < t; ++i) visible.push_back(int32_t(c - (i * 37) % (c + 1)));
        for (const int levels : {4, 100000}) {
            const Floats scores = tied_scores(t, c, visible, 21, levels);
            Ints want;
            for (int64_t i = 0; i < t; ++i) {
                const Ints row =
                    expected_blocks(c, k, block, &scores[size_t(i * c)], visible[size_t(i)]);
                want.insert(want.end(), row.begin(), row.end());
            }
            EXPECT_EQ(run_top_blocks(t, c, k, block, scores, visible), want)
                << t << " tokens, " << c << " rows, " << levels << " levels";
        }
    }
}

TEST(TopBlocks, NothingToDoAndBadArguments) {
    EXPECT_EQ(run_top_blocks(2, 0, 3, 8, {}, {0, 0}), Ints(6, -1));
    EXPECT_NO_THROW(top_blocks(Tensor(nullptr, DType::I32, {0, 4}),
                               Tensor(nullptr, DType::F32, {0, 9}),
                               Tensor(nullptr, DType::I32, {0}), 8, kNoStream));
    DeviceBuffer buf(4096);
    void* p = buf.data();
    const Tensor b(p, DType::I32, {2, 4}), s(p, DType::F32, {2, 9}), v(p, DType::I32, {2});
    const auto rejects = [&](const Tensor& x, const Tensor& y, const Tensor& z, int64_t size) {
        EXPECT_THROW(top_blocks(x, y, z, size, kNoStream), std::invalid_argument);
    };
    rejects(Tensor(p, DType::F32, {2, 4}), s, v, 8);
    rejects(Tensor(p, DType::I32, {3, 4}), s, v, 8);
    rejects(Tensor(p, DType::I32, {2, 0}), s, v, 8);
    rejects(b, Tensor(p, DType::BF16, {2, 9}), v, 8);
    rejects(b, Tensor(p, DType::F32, {18}), v, 8);
    rejects(b, s, Tensor(p, DType::I32, {3}), 8);
    rejects(b, s, v, 0);
}

TEST(TopRows, HandExamples) {
    const Floats scores{1, 9, 2, 3, 9, 0, -5, 4, -kInf, -kInf};
    EXPECT_EQ(run_top_rows(1, 10, 3, scores), (Ints{1, 4, 7}));
    EXPECT_EQ(run_top_rows(1, 10, 1, scores), (Ints{1}));
    EXPECT_EQ(run_top_rows(1, 10, 10, scores), (Ints{0, 1, 2, 3, 4, 5, 6, 7, -1, -1}));
    EXPECT_EQ(run_top_rows(1, 10, 12, scores), (Ints{0, 1, 2, 3, 4, 5, 6, 7, -1, -1, -1, -1}));
}

TEST(TopRows, OnlyRowsInsideTheBlocks) {
    const Floats scores{1, 9, 2, 3, 9, 0, -5, 4, -kInf};
    EXPECT_EQ(run_top_rows(1, 9, 2, scores, {1, 3, -1}, 3, 2), (Ints{3, 7}));
    EXPECT_EQ(run_top_rows(1, 9, 6, scores, {1, 3, 4}, 3, 2), (Ints{2, 3, 6, 7, -1, -1}));
    EXPECT_EQ(run_top_rows(1, 9, 2, scores, {-1, -1, -1}, 3, 2), (Ints{-1, -1}));
}

TEST(TopRows, MatchesAHostSortWithTies) {
    for (const auto& [t, c, k] : {std::array<int64_t, 3>{1, 65536, 512},
                                  {4, 5000, 512},
                                  {37, 300, 64},
                                  {5, 63, 100},
                                  {2, 1, 1}}) {
        Ints visible;
        for (int64_t i = 0; i < t; ++i) visible.push_back(int32_t(c - (i * 41) % (c + 1)));
        for (const int levels : {4, 100000}) {
            const Floats scores = tied_scores(t, c, visible, 31, levels);
            for (const bool restricted : {false, true}) {
                const int64_t per_token = 20, block = 8;
                Ints blocks, want;
                for (int64_t i = 0; i < t; ++i) {
                    const float* row = &scores[size_t(i * c)];
                    const Ints b = expected_blocks(c, per_token, block, row, visible[size_t(i)]);
                    blocks.insert(blocks.end(), b.begin(), b.end());
                    const Ints r =
                        expected_rows(c, k, row, restricted ? b.data() : nullptr, per_token, block);
                    want.insert(want.end(), r.begin(), r.end());
                }
                EXPECT_EQ(restricted ? run_top_rows(t, c, k, scores, blocks, per_token, block)
                                     : run_top_rows(t, c, k, scores),
                          want)
                    << t << " tokens, " << c << " rows, " << levels << " levels";
            }
        }
    }
}

TEST(TopRows, NothingToDoAndBadArguments) {
    EXPECT_EQ(run_top_rows(2, 0, 3, {}), Ints(6, -1));
    EXPECT_NO_THROW(top_rows(Tensor(nullptr, DType::I32, {0, 4}),
                             Tensor(nullptr, DType::F32, {0, 9}), Tensor(), 0, kNoStream));
    DeviceBuffer buf(4096);
    void* p = buf.data();
    const Tensor r(p, DType::I32, {2, 4}), s(p, DType::F32, {2, 9}), b(p, DType::I32, {2, 3});
    const auto rejects = [&](const Tensor& x, const Tensor& y, const Tensor& z, int64_t size) {
        EXPECT_THROW(top_rows(x, y, z, size, kNoStream), std::invalid_argument);
    };
    rejects(Tensor(p, DType::F32, {2, 4}), s, b, 8);
    rejects(Tensor(p, DType::I32, {3, 4}), s, b, 8);
    rejects(Tensor(p, DType::I32, {2, 0}), s, b, 8);
    rejects(r, Tensor(p, DType::BF16, {2, 9}), b, 8);
    rejects(r, Tensor(p, DType::F32, {18}), b, 8);
    rejects(r, s, Tensor(p, DType::I32, {3, 3}), 8);
    rejects(r, s, Tensor(p, DType::F32, {2, 3}), 8);
    rejects(r, s, Tensor(p, DType::I32, {6}), 8);
    rejects(r, s, b, 0);
}

TEST(SparseAttention, OneKeyAndASink) {
    Problem p{1, 1, 4, 1, 1, 0, 0, bf16s({0, 0, 0, 0}), bf16s({8, -4, 2, 1}), {}, {0}, {}, {0.0f}};
    EXPECT_EQ(run(p), bf16s({4, -2, 1, 0.5f}));
    p.sinks = {-kInf};
    EXPECT_EQ(run(p), bf16s({8, -4, 2, 1}));
    p.sinks = {200.0f};
    for (const float v : floats(run(p))) EXPECT_NEAR(v, 0.0f, 1e-30f);
}

TEST(SparseAttention, MatchesCpuReference) {
    check(problem(1, 64, 512, 256, 128, 700, 512, 5000, 41));
    check(problem(5, 4, 32, 40, 16, 50, 12, 95, 42));
    check(problem(33, 2, 48, 64, 32, 20, 20, 0, 43));
    check(problem(3, 3, 7, 18, 16, 9, 4, 17, 44));
    check(problem(2, 5, 64, 2, 1, 6, 6, 3, 45));
}

TEST(SparseAttention, WindowOnly) {
    check(problem(4, 4, 32, 140, 128, 0, 0, 0, 51));
    check(problem(4, 4, 32, 140, 128, 10, 0, 300, 52));
    check(problem(1, 4, 32, 128, 128, 0, 0, 127, 53));
    check(problem(1, 4, 32, 128, 128, 0, 0, 128, 54));
}

TEST(SparseAttention, LargeScoresDoNotOverflow) {
    Problem p = problem(2, 4, 32, 40, 16, 50, 12, 60, 61);
    p.q = random_bf16(p.q.size(), 62, -3000.0f, 3000.0f);
    check(p);
    p.sinks.assign(p.sinks.size(), 5000.0f);
    check(p);
}

TEST(SparseAttention, CellsOutsideTheKeysAreNeverRead) {
    const Problem clean = problem(3, 4, 32, 40, 16, 50, 12, 70, 71);
    const Bf16s want = run(clean);
    Problem p = clean;
    std::vector<bool> used(40, false), chosen(50, false);
    for (int64_t pos = 70 - 15; pos <= 72; ++pos) used[size_t(pos % 40)] = true;
    for (const int32_t r : p.rows)
        if (r >= 0) chosen[size_t(r)] = true;
    for (size_t i = 0; i < p.window_kv.size(); ++i)
        if (!used[i / 32]) p.window_kv[i] = kNan;
    for (size_t i = 0; i < p.compressed.size(); ++i)
        if (!chosen[i / 32]) p.compressed[i] = kNan;
    EXPECT_EQ(run(p), want);

    p = clean;
    std::fill_n(p.window_kv.begin() + (70 - 15) % 40 * 32, 32, kNan);
    const Bf16s poisoned = run(p);
    EXPECT_TRUE(std::isnan(from_bf16(poisoned[0]))) << "token 0 must read its oldest position";
    EXPECT_TRUE(std::equal(want.begin() + 4 * 32, want.end(), poisoned.begin() + 4 * 32))
        << "token 1 must not read a position that left its window";
}

TEST(SparseAttention, ATokenDoesNotDependOnTheOthers) {
    const Problem all = problem(6, 4, 32, 40, 16, 50, 12, 80, 81);
    const Bf16s want = run(all);
    EXPECT_EQ(run(all), want);
    for (const int64_t t : {0, 5}) {
        Problem one = all;
        one.t = 1;
        one.q = {all.q.begin() + t * 128, all.q.begin() + (t + 1) * 128};
        one.positions = {all.positions[size_t(t)]};
        one.rows = {all.rows.begin() + t * 12, all.rows.begin() + (t + 1) * 12};
        EXPECT_EQ(run(one), Bf16s(want.begin() + t * 128, want.begin() + (t + 1) * 128));
    }
}

TEST(SparseAttention, NothingToDoAndBadArguments) {
    const auto bf = [](void* p, std::initializer_list<int64_t> s) {
        return Tensor(p, DType::BF16, s);
    };
    const auto i32 = [](void* p, std::initializer_list<int64_t> s) {
        return Tensor(p, DType::I32, s);
    };
    DeviceBuffer buf(4096);
    void* p = buf.data();
    const Tensor sinks(p, DType::F32, {4});
    EXPECT_NO_THROW(sparse_attention(bf(nullptr, {0, 4, 8}), bf(nullptr, {0, 4, 8}), bf(p, {16, 8}),
                                     i32(nullptr, {0}), 16, bf(p, {5, 8}), i32(nullptr, {0, 2}),
                                     sinks, kNoStream));
    const Tensor o = bf(p, {2, 4, 8}), w = bf(p, {17, 8}), pos = i32(p, {2}), c = bf(p, {5, 8}),
                 r = i32(p, {2, 3});
    const auto rejects = [&](const Tensor& out, const Tensor& q, const Tensor& win,
                             const Tensor& at, int64_t size, const Tensor& comp, const Tensor& rows,
                             const Tensor& sink) {
        EXPECT_THROW(sparse_attention(out, q, win, at, size, comp, rows, sink, kNoStream),
                     std::invalid_argument);
    };
    rejects(Tensor(p, DType::F32, {2, 4, 8}), o, w, pos, 16, c, r, sinks);
    rejects(bf(p, {2, 4, 7}), o, w, pos, 16, c, r, sinks);
    rejects(o, bf(p, {2, 32}), w, pos, 16, c, r, sinks);
    rejects(o, o, bf(p, {17, 7}), pos, 16, c, r, sinks);
    rejects(o, o, bf(p, {16, 8}), pos, 16, c, r, sinks);
    rejects(o, o, w, i32(p, {3}), 16, c, r, sinks);
    rejects(o, o, w, pos, 0, c, r, sinks);
    rejects(o, o, w, pos, 16, bf(p, {5, 7}), r, sinks);
    rejects(o, o, w, pos, 16, c, i32(p, {3, 3}), sinks);
    rejects(o, o, w, pos, 16, c, Tensor(p, DType::F32, {2, 3}), sinks);
    rejects(o, o, w, pos, 16, c, r, Tensor(p, DType::F32, {3}));
    rejects(o, o, w, pos, 16, c, r, bf(p, {4}));
}

TEST(SparsePipeline, ScoresPickBlocksThatPickRowsThatAreRead) {
    constexpr int64_t kT = 3, kC = 900, kD = 32, kH = 4, kBlocks = 24, kRows = 40;
    const Ints visible{850, 851, 851};
    const Floats scores = run_index(kT, 8, 16, kC, random_bf16(kT * 8 * 16, 91),
                                    random_bf16(kT * 8, 92), random_bf16(kC * 16, 93), visible);
    const Ints blocks = run_top_blocks(kT, kC, kBlocks, 8, scores, visible);
    const Ints rows = run_top_rows(kT, kC, kRows, scores, blocks, kBlocks, 8);
    for (int64_t t = 0; t < kT; ++t) {
        const Ints want = expected_rows(kC, kRows, &scores[size_t(t * kC)],
                                        &blocks[size_t(t * kBlocks)], kBlocks, 8);
        EXPECT_EQ(Ints(rows.begin() + t * kRows, rows.begin() + (t + 1) * kRows), want);
        EXPECT_GE(want.back(), 0);
    }
    Problem p = problem(kT, kH, kD, 64, 32, kC, kRows, 1700, 94);
    p.rows = rows;
    check(p);
}
