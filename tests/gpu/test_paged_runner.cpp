#include <gtest/gtest.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <memory>
#include <span>
#include <stdexcept>
#include <vector>

#include "engine/runtime/kv_cache.h"
#include "engine/runtime/model_runner.h"
#include "engine/runtime/paged_runner.h"
#include "engine/sched/paged_batch.h"
#include "support/bf16.h"
#include "support/device.h"
#include "support/logits.h"
#include "support/model.h"
#include "support/reference.h"
#include "support/safetensors_file.h"

using engine::KvCache;
using engine::ModelRunner;
using engine::PagedRunner;
using engine::Request;
using engine::Scheduler;
using engine::SchedulerConfig;
using engine::Tensor;
using engine::test::argmax_rows;
using engine::test::CudaStream;
using engine::test::relative_l2;

namespace {

constexpr int kBlockSize = 16;
constexpr int kMaxContext = 128;
constexpr double kFp8ArgmaxMatch = 0.95;
constexpr double kFp8MeanAbsLogitError = 0.35;
constexpr double kFp8WeightArgmaxMatch = 0.94;

std::vector<uint16_t> to_host(const Tensor& t) {
    std::vector<uint16_t> out(size_t(t.numel()));
    CUDA_CHECK(cudaMemcpy(out.data(), t.data, t.bytes(), cudaMemcpyDeviceToHost));
    return out;
}

std::vector<int32_t> prompt_of(int64_t id, int length, int vocab) {
    std::vector<int32_t> p;
    for (int i = 0; i < length; ++i)
        p.push_back(int32_t(1 + (id * 7919 + i * 104729) % (vocab - 1)));
    return p;
}

class PagedRunnerTest : public ::testing::TestWithParam<engine::test::TestModel> {
protected:
    void SetUp() override {
        const auto file = GetParam().dir / "model.safetensors";
        if (!std::filesystem::exists(file)) GTEST_SKIP() << file << " not found";
    }

    const engine::DeviceWeights& w() const { return engine::test::weights_of(GetParam()); }
    int64_t vocab() const { return w().config.vocab; }

    void teacher_force(const engine::DeviceWeights& weights, engine::DType dtype, int budget,
                       double* match_rate, double* mean_abs);

    CudaStream stream;
};

void PagedRunnerTest::teacher_force(const engine::DeviceWeights& weights, engine::DType dtype,
                                    int budget, double* match_rate, double* mean_abs) {
    struct Item {
        std::vector<int32_t> ids;
        std::vector<uint16_t> logits;
        int prompt_len;
    };
    std::vector<Item> items;
    for (const auto& prompt : engine::test::load_reference_manifest(GetParam())) {
        const engine::test::SafetensorsFile ref(prompt.file);
        items.push_back(
            {ref.read<int32_t>("input_ids"), ref.read<uint16_t>("logits"), prompt.prompt_len});
    }
    ASSERT_FALSE(items.empty());

    constexpr int kMaxBatch = 16;
    constexpr int kContext = 2048;
    const int num_blocks = 1024;
    KvCache cache(w().config, num_blocks, kBlockSize, dtype);
    PagedRunner runner(w().config, weights.weights, cache, kContext, kMaxBatch, kContext, stream);
    Scheduler scheduler(SchedulerConfig{.num_blocks = num_blocks,
                                        .block_size = kBlockSize,
                                        .max_batch = kMaxBatch,
                                        .max_prefill_tokens = kContext,
                                        .max_context = kContext});
    for (size_t i = 0; i < items.size(); ++i) {
        const Item& item = items[i];
        Request r{.id = int64_t(i), .max_new_tokens = int(item.ids.size()) - item.prompt_len + 1};
        r.prompt.assign(item.ids.begin(), item.ids.begin() + item.prompt_len);
        scheduler.submit(r);
    }

    size_t positions = 0, matches = 0;
    double abs_error = 0.0;
    int max_running = 0;
    while (scheduler.num_waiting() + scheduler.num_running() > 0) {
        std::vector<engine::SeqId> sampled;
        engine::PagedBatch batch;
        if (budget > 0) {
            const auto step = scheduler.schedule_chunked(budget);
            ASSERT_FALSE(step.empty());
            sampled = step.sampled;
            batch = engine::build_chunked_batch(step, scheduler, int(runner.max_blocks()));
        } else {
            const auto step = scheduler.schedule();
            ASSERT_FALSE(step.seqs.empty());
            sampled = step.seqs;
            batch = engine::build_paged_batch(step, scheduler, int(runner.max_blocks()));
        }
        max_running = std::max(max_running, scheduler.num_running());
        const auto logits = to_host(runner.forward(batch));
        std::vector<int32_t> tokens;
        for (size_t i = 0; i < sampled.size(); ++i) {
            const Item& item = items[size_t(sampled[i])];
            const size_t generated = scheduler.request(sampled[i]).output.size();
            const size_t row = size_t(item.prompt_len) - 1 + generated;
            ASSERT_LT(row, item.ids.size());
            const std::vector<uint16_t> ours(logits.begin() + int64_t(i) * vocab(),
                                             logits.begin() + int64_t(i + 1) * vocab());
            const std::vector<uint16_t> theirs(item.logits.begin() + int64_t(row) * vocab(),
                                               item.logits.begin() + int64_t(row + 1) * vocab());
            matches += argmax_rows(ours, vocab())[0] == argmax_rows(theirs, vocab())[0];
            abs_error += engine::test::mean_abs_diff(ours, theirs);
            ++positions;
            tokens.push_back(row + 1 < item.ids.size() ? item.ids[row + 1] : 0);
        }
        scheduler.update(tokens);
        if (budget > 0) scheduler.take_finished();
    }
    *match_rate = double(matches) / double(positions);
    *mean_abs = abs_error / double(positions);
    std::printf(
        "paged teacher-forced argmax %zu/%zu (%.2f%%), mean |dlogit| %.4f, up to %d running\n",
        matches, positions, 100.0 * *match_rate, *mean_abs, max_running);
}

}  // namespace

TEST_P(PagedRunnerTest, MatchesTheContiguousRunnerOnAMixedBatchOverSeveralSteps) {
    const std::vector<int> lengths = {6, 20, 1, 33};
    constexpr int kSteps = 8;
    KvCache cache(w().config, 64, kBlockSize);
    PagedRunner runner(w().config, w().weights, cache, 128, 4, kMaxContext, stream);
    Scheduler scheduler(SchedulerConfig{.num_blocks = 64,
                                        .block_size = kBlockSize,
                                        .max_batch = 4,
                                        .max_prefill_tokens = kMaxContext,
                                        .max_context = kMaxContext});
    std::vector<std::unique_ptr<ModelRunner>> solo;
    for (size_t i = 0; i < lengths.size(); ++i) {
        solo.push_back(
            std::make_unique<ModelRunner>(w().config, w().weights, 64, kMaxContext, stream));
        Request r{.id = int64_t(i), .max_new_tokens = kSteps};
        r.prompt = prompt_of(int64_t(i), lengths[i], int(vocab()));
        scheduler.submit(r);
    }

    double worst = 0.0;
    for (int step_no = 0; step_no < kSteps; ++step_no) {
        const auto step = scheduler.schedule();
        ASSERT_EQ(step.prefill, step_no == 0);
        ASSERT_EQ(step.seqs.size(), lengths.size());
        const auto batch = engine::build_paged_batch(step, scheduler, int(runner.max_blocks()));
        const auto paged = to_host(runner.forward(batch));
        std::vector<int32_t> tokens;
        for (size_t i = 0; i < step.seqs.size(); ++i) {
            SCOPED_TRACE("step " + std::to_string(step_no) + " seq " + std::to_string(i));
            const Request& r = scheduler.request(step.seqs[i]);
            ModelRunner& m = *solo[size_t(step.seqs[i])];
            const std::vector<int32_t> feed =
                step.prefill ? r.prompt : std::vector<int32_t>{r.output.back()};
            const auto expected = to_host(m.forward(feed));
            const std::vector<uint16_t> row(paged.begin() + int64_t(i) * vocab(),
                                            paged.begin() + int64_t(i + 1) * vocab());
            const double rel = relative_l2(row, expected);
            worst = std::max(worst, rel);
            EXPECT_LE(rel, GetParam().relative_l2);
            tokens.push_back(argmax_rows(expected, vocab())[0]);
        }
        scheduler.update(tokens);
    }
    std::printf("worst relative L2 of paged logits against the contiguous runner: %g\n", worst);
}

TEST_P(PagedRunnerTest, ChunkedStepsMatchTheContiguousRunner) {
    const std::vector<int> lengths = {33, 6, 20, 1};
    constexpr int kNewTokens = 6;
    constexpr int kBudget = 8;
    KvCache cache(w().config, 64, kBlockSize);
    PagedRunner runner(w().config, w().weights, cache, kBudget, 4, kMaxContext, stream);
    Scheduler scheduler(SchedulerConfig{.num_blocks = 64,
                                        .block_size = kBlockSize,
                                        .max_batch = 4,
                                        .max_prefill_tokens = kMaxContext,
                                        .max_context = kMaxContext});
    std::vector<std::unique_ptr<ModelRunner>> solo;
    for (size_t i = 0; i < lengths.size(); ++i) {
        solo.push_back(
            std::make_unique<ModelRunner>(w().config, w().weights, 64, kMaxContext, stream));
        Request r{.id = int64_t(i), .max_new_tokens = kNewTokens};
        r.prompt = prompt_of(int64_t(i), lengths[i], int(vocab()));
        scheduler.submit(r);
    }

    double worst = 0.0;
    int chunk_only = 0, mixed = 0;
    while (scheduler.num_waiting() + scheduler.num_running() > 0) {
        const auto step = scheduler.schedule_chunked(kBudget);
        ASSERT_FALSE(step.empty());
        chunk_only += step.sampled.empty();
        mixed += !step.decode.empty() && !step.prefill.empty();
        const auto batch = engine::build_chunked_batch(step, scheduler, int(runner.max_blocks()));
        const Tensor logits = runner.forward(batch);
        ASSERT_EQ(logits.shape[0], int64_t(step.sampled.size()));
        const auto paged = to_host(logits);
        std::vector<int32_t> tokens;
        for (size_t i = 0; i < step.sampled.size(); ++i) {
            const Request& r = scheduler.request(step.sampled[i]);
            SCOPED_TRACE("seq " + std::to_string(r.id) + " token " +
                         std::to_string(r.output.size()));
            const std::vector<int32_t> feed =
                r.output.empty() ? r.prompt : std::vector<int32_t>{r.output.back()};
            const auto expected = to_host(solo[size_t(r.id)]->forward(feed));
            const std::vector<uint16_t> row(paged.begin() + int64_t(i) * vocab(),
                                            paged.begin() + int64_t(i + 1) * vocab());
            const double rel = relative_l2(row, expected);
            worst = std::max(worst, rel);
            EXPECT_LE(rel, GetParam().relative_l2);
            tokens.push_back(argmax_rows(expected, vocab())[0]);
        }
        scheduler.update(tokens);
        scheduler.take_finished();
    }
    EXPECT_GT(chunk_only, 0);
    EXPECT_GT(mixed, 0);
    std::printf("worst relative L2 of chunked logits against the contiguous runner: %g\n", worst);
}

TEST_P(PagedRunnerTest, LongContextsMatchTheContiguousRunnerThroughTheSplitKernel) {
    constexpr int kLongContext = 2048;
    const std::vector<int> lengths = {1100, 520};
    constexpr int kSteps = 4;
    ASSERT_EQ(engine::attention_splits(1, w().config.heads, lengths[0]), 4);
    ASSERT_EQ(engine::attention_splits(2, w().config.heads, lengths[0]), 4);
    const int blocks = 2 * kLongContext / kBlockSize;
    KvCache cache(w().config, blocks, kBlockSize);
    PagedRunner runner(w().config, w().weights, cache, kLongContext, 2, kLongContext, stream);
    Scheduler scheduler(SchedulerConfig{.num_blocks = blocks,
                                        .block_size = kBlockSize,
                                        .max_batch = 2,
                                        .max_prefill_tokens = kLongContext,
                                        .max_context = kLongContext});
    std::vector<std::unique_ptr<ModelRunner>> solo;
    for (size_t i = 0; i < lengths.size(); ++i) {
        solo.push_back(std::make_unique<ModelRunner>(w().config, w().weights, kLongContext,
                                                     kLongContext, stream));
        Request r{.id = int64_t(i), .max_new_tokens = kSteps + 1};
        r.prompt = prompt_of(int64_t(i), lengths[i], int(vocab()));
        scheduler.submit(r);
    }

    double worst = 0.0;
    int decode_steps = 0;
    while (decode_steps < kSteps) {
        const auto step = scheduler.schedule();
        ASSERT_FALSE(step.seqs.empty());
        if (!step.prefill) ++decode_steps;
        const auto batch = engine::build_paged_batch(step, scheduler, int(runner.max_blocks()));
        const auto paged = to_host(runner.forward(batch));
        std::vector<int32_t> tokens;
        for (size_t i = 0; i < step.seqs.size(); ++i) {
            SCOPED_TRACE("decode step " + std::to_string(decode_steps) + " seq " +
                         std::to_string(step.seqs[i]));
            const Request& r = scheduler.request(step.seqs[i]);
            ModelRunner& m = *solo[size_t(step.seqs[i])];
            const std::vector<int32_t> feed =
                step.prefill ? r.prompt : std::vector<int32_t>{r.output.back()};
            const auto expected = to_host(m.forward(feed));
            const std::vector<uint16_t> row(paged.begin() + int64_t(i) * vocab(),
                                            paged.begin() + int64_t(i + 1) * vocab());
            const double rel = relative_l2(row, expected);
            worst = std::max(worst, rel);
            EXPECT_LE(rel, GetParam().relative_l2);
            tokens.push_back(argmax_rows(expected, vocab())[0]);
        }
        scheduler.update(tokens);
    }
    std::printf("worst relative L2 of split-attention logits against the contiguous runner: %g\n",
                worst);
}

TEST_P(PagedRunnerTest, AttentionPlanPicksTheGroupedKernelForWideBatchesOfSimilarContexts) {
    KvCache cache(w().config, 64, kBlockSize);
    PagedRunner runner(w().config, w().weights, cache, 64, 16, kMaxContext, stream);
    const auto plan = [&](std::vector<int32_t> lens) { return runner.attention_plan(lens); };
    EXPECT_TRUE(plan(std::vector<int32_t>(16, 40)).grouped);
    EXPECT_EQ(plan(std::vector<int32_t>(16, 40)).splits, 1);
    EXPECT_FALSE(plan(std::vector<int32_t>(8, 40)).grouped);
    std::vector<int32_t> skewed(16, 8);
    skewed[5] = 128;
    EXPECT_FALSE(plan(skewed).grouped);
    EXPECT_FALSE(plan({}).grouped);
    EXPECT_EQ(plan({}).splits, 1);
}

TEST_P(PagedRunnerTest, SixteenSequencesMatchTheContiguousRunnerThroughTheGroupedKernel) {
    constexpr int kSeqs = 16;
    constexpr int kPrompt = 40;
    constexpr int kSteps = 4;
    const int blocks = kSeqs * kMaxContext / kBlockSize;
    KvCache cache(w().config, blocks, kBlockSize);
    PagedRunner runner(w().config, w().weights, cache, kSeqs * kPrompt, kSeqs, kMaxContext, stream);
    Scheduler scheduler(SchedulerConfig{.num_blocks = blocks,
                                        .block_size = kBlockSize,
                                        .max_batch = kSeqs,
                                        .max_prefill_tokens = kSeqs * kPrompt,
                                        .max_context = kMaxContext});
    std::vector<std::unique_ptr<ModelRunner>> solo;
    for (int i = 0; i < kSeqs; ++i) {
        solo.push_back(std::make_unique<ModelRunner>(w().config, w().weights, kMaxContext,
                                                     kMaxContext, stream));
        Request r{.id = int64_t(i), .max_new_tokens = kSteps + 1};
        r.prompt = prompt_of(int64_t(i), kPrompt, int(vocab()));
        scheduler.submit(r);
    }

    double worst = 0.0;
    int decode_steps = 0;
    while (decode_steps < kSteps) {
        const auto step = scheduler.schedule();
        ASSERT_FALSE(step.seqs.empty());
        const auto batch = engine::build_paged_batch(step, scheduler, int(runner.max_blocks()));
        if (!step.prefill) {
            ++decode_steps;
            ASSERT_EQ(batch.num_seqs, kSeqs);
            ASSERT_TRUE(runner.attention_plan(batch.context_lens).grouped);
        }
        const auto paged = to_host(runner.forward(batch));
        std::vector<int32_t> tokens;
        for (size_t i = 0; i < step.seqs.size(); ++i) {
            SCOPED_TRACE("decode step " + std::to_string(decode_steps) + " seq " +
                         std::to_string(step.seqs[i]));
            const Request& r = scheduler.request(step.seqs[i]);
            ModelRunner& m = *solo[size_t(step.seqs[i])];
            const std::vector<int32_t> feed =
                step.prefill ? r.prompt : std::vector<int32_t>{r.output.back()};
            const auto expected = to_host(m.forward(feed));
            const std::vector<uint16_t> row(paged.begin() + int64_t(i) * vocab(),
                                            paged.begin() + int64_t(i + 1) * vocab());
            const double rel = relative_l2(row, expected);
            worst = std::max(worst, rel);
            EXPECT_LE(rel, GetParam().relative_l2);
            tokens.push_back(argmax_rows(expected, vocab())[0]);
        }
        scheduler.update(tokens);
    }
    std::printf("worst relative L2 of grouped-attention logits against the contiguous runner: %g\n",
                worst);
}

TEST_P(PagedRunnerTest, ASingleTokenPromptIsBitIdenticalToTheContiguousRunner) {
    KvCache cache(w().config, 16, kBlockSize);
    PagedRunner runner(w().config, w().weights, cache, 16, 1, kMaxContext, stream);
    Scheduler scheduler(SchedulerConfig{.num_blocks = 16,
                                        .block_size = kBlockSize,
                                        .max_batch = 1,
                                        .max_prefill_tokens = kMaxContext,
                                        .max_context = kMaxContext});
    Request r{.id = 1, .max_new_tokens = 2};
    r.prompt = {1};
    scheduler.submit(r);
    const auto paged = to_host(runner.forward(
        engine::build_paged_batch(scheduler.schedule(), scheduler, int(runner.max_blocks()))));
    ModelRunner solo(w().config, w().weights, 16, kMaxContext, stream);
    EXPECT_EQ(paged, to_host(solo.forward(r.prompt)));
}

TEST_P(PagedRunnerTest, AStepDoesNotDisturbTheOtherSequencesBlocks) {
    KvCache cache(w().config, 32, kBlockSize);
    PagedRunner runner(w().config, w().weights, cache, 64, 2, kMaxContext, stream);
    Scheduler scheduler(SchedulerConfig{.num_blocks = 32,
                                        .block_size = kBlockSize,
                                        .max_batch = 2,
                                        .max_prefill_tokens = kMaxContext,
                                        .max_context = kMaxContext});
    Request a{.id = 1, .max_new_tokens = 2};
    a.prompt = prompt_of(1, 20, int(vocab()));
    scheduler.submit(a);
    const auto step = scheduler.schedule();
    const auto first = to_host(
        runner.forward(engine::build_paged_batch(step, scheduler, int(runner.max_blocks()))));
    scheduler.update(std::vector<int32_t>{argmax_rows(first, vocab())[0]});

    Request b{.id = 2, .max_new_tokens = 2};
    b.prompt = prompt_of(2, 25, int(vocab()));
    scheduler.submit(b);
    const auto admit = scheduler.schedule();
    ASSERT_TRUE(admit.prefill);
    ASSERT_EQ(admit.seqs, std::vector<int64_t>{2});
    runner.forward(engine::build_paged_batch(admit, scheduler, int(runner.max_blocks())));
    scheduler.update(std::vector<int32_t>{5});

    ModelRunner solo(w().config, w().weights, 64, kMaxContext, stream);
    solo.forward(a.prompt);
    const auto expected =
        to_host(solo.forward(std::vector<int32_t>{argmax_rows(first, vocab())[0]}));
    const auto decode = scheduler.schedule();
    ASSERT_FALSE(decode.prefill);
    ASSERT_EQ(decode.seqs.size(), 2u);
    const auto paged = to_host(
        runner.forward(engine::build_paged_batch(decode, scheduler, int(runner.max_blocks()))));
    const std::vector<uint16_t> row(paged.begin(), paged.begin() + vocab());
    EXPECT_LE(relative_l2(row, expected), GetParam().relative_l2);
}

TEST_P(PagedRunnerTest, RejectsBadArguments) {
    KvCache cache(w().config, 32, kBlockSize);
    EXPECT_THROW(PagedRunner(w().config, w().weights, cache, 16, 17, kMaxContext, stream),
                 std::invalid_argument);
    EXPECT_THROW(PagedRunner(w().config, w().weights, cache, 16, 0, kMaxContext, stream),
                 std::invalid_argument);
    EXPECT_THROW(PagedRunner(w().config, w().weights, cache, 16, 4, 0, stream),
                 std::invalid_argument);

    PagedRunner runner(w().config, w().weights, cache, 16, 4, kMaxContext, stream);
    engine::PagedBatch batch;
    EXPECT_THROW(runner.forward(batch), std::invalid_argument);
    batch.num_seqs = 1;
    batch.max_blocks = runner.max_blocks();
    batch.token_ids = {1, 2};
    batch.positions = {0, 1};
    batch.slot_mapping = {16, 17};
    batch.context_lens = {1, 2};
    batch.logit_rows = {1};
    batch.block_tables.assign(size_t(2 * runner.max_blocks()), 0);
    batch.block_tables[0] = batch.block_tables[size_t(runner.max_blocks())] = 1;
    batch.logit_rows = {2};
    EXPECT_THROW(runner.forward(batch), std::invalid_argument);
    batch.logit_rows = {1};
    batch.max_blocks = runner.max_blocks() + 1;
    EXPECT_THROW(runner.forward(batch), std::invalid_argument);
    batch.max_blocks = runner.max_blocks();
    batch.positions.pop_back();
    EXPECT_THROW(runner.forward(batch), std::invalid_argument);
}

TEST_P(PagedRunnerTest, FlashPrefillMatchesPagedPrefillOnWholeAndChunkedPrompts) {
    const std::vector<int> lengths = {33, 6, 20, 1};
    constexpr int kNewTokens = 4;
    for (const int budget : {0, 8}) {
        SCOPED_TRACE("budget " + std::to_string(budget));
        std::vector<std::vector<uint16_t>> logits[2];
        int prefill_steps = 0;
        for (const bool flash : {false, true}) {
            KvCache cache(w().config, 64, kBlockSize);
            PagedRunner runner(w().config, w().weights, cache, 64, 4, kMaxContext, stream);
            runner.set_flash_prefill(flash);
            ASSERT_EQ(runner.flash_prefill(), flash);
            Scheduler scheduler(SchedulerConfig{.num_blocks = 64,
                                                .block_size = kBlockSize,
                                                .max_batch = 4,
                                                .max_prefill_tokens = kMaxContext,
                                                .max_context = kMaxContext});
            for (size_t i = 0; i < lengths.size(); ++i) {
                Request r{.id = int64_t(i), .max_new_tokens = kNewTokens};
                r.prompt = prompt_of(int64_t(i), lengths[i], int(vocab()));
                scheduler.submit(r);
            }
            while (scheduler.num_waiting() + scheduler.num_running() > 0) {
                engine::PagedBatch batch;
                size_t sampled = 0;
                if (budget > 0) {
                    const auto step = scheduler.schedule_chunked(budget);
                    batch = engine::build_chunked_batch(step, scheduler, int(runner.max_blocks()));
                    sampled = step.sampled.size();
                } else {
                    const auto step = scheduler.schedule();
                    batch = engine::build_paged_batch(step, scheduler, int(runner.max_blocks()));
                    sampled = step.seqs.size();
                }
                prefill_steps += flash && batch.prefill;
                ASSERT_EQ(batch.prefill, batch.num_chunks() > 0);
                const auto rows = to_host(runner.forward(batch));
                logits[flash].push_back(rows);
                std::vector<int32_t> tokens;
                for (size_t i = 0; i < sampled; ++i)
                    tokens.push_back(int32_t(1 + (logits[flash].size() * 31 + i * 17) % 1000));
                scheduler.update(tokens);
                scheduler.take_finished();
            }
        }
        EXPECT_GT(prefill_steps, budget > 0 ? 3 : 0);
        ASSERT_EQ(logits[0].size(), logits[1].size());
        double worst = 0.0;
        size_t identical = 0;
        for (size_t i = 0; i < logits[0].size(); ++i) {
            ASSERT_EQ(logits[0][i].size(), logits[1][i].size());
            if (logits[0][i].empty()) continue;
            identical += logits[0][i] == logits[1][i];
            const double rel = relative_l2(logits[1][i], logits[0][i]);
            worst = std::max(worst, rel);
            EXPECT_LE(rel, GetParam().relative_l2) << "step " << i;
            const auto flash = argmax_rows(logits[1][i], vocab());
            const auto paged = argmax_rows(logits[0][i], vocab());
            for (size_t r = 0; r < paged.size(); ++r) {
                const uint16_t* row = logits[0][i].data() + int64_t(r) * vocab();
                EXPECT_LE(engine::test::bf16_ulps(row[flash[r]], row[paged[r]]),
                          GetParam().near_tie_ulps)
                    << "step " << i << " row " << r;
            }
        }
        std::printf(
            "budget %d: worst relative L2 of flash against paged prefill %g, %zu of %zu "
            "steps bit-identical\n",
            budget, worst, identical, logits[0].size());
    }
}

TEST_P(PagedRunnerTest, RejectsBadPrefillChunks) {
    KvCache cache(w().config, 32, kBlockSize);
    PagedRunner runner(w().config, w().weights, cache, 16, 2, kMaxContext, stream);
    engine::PagedBatch good;
    good.prefill = true;
    good.num_seqs = 1;
    good.max_blocks = runner.max_blocks();
    good.token_ids = {1, 2, 3};
    good.positions = {0, 1, 2};
    good.slot_mapping = {16, 17, 18};
    good.context_lens = {1, 2, 3};
    good.logit_rows = {2};
    good.block_tables.assign(size_t(3 * runner.max_blocks()), 0);
    for (size_t row = 0; row < 3; ++row) good.block_tables[row * size_t(runner.max_blocks())] = 1;
    good.chunk_starts = {0, 3};
    good.cached_lens = {0};
    EXPECT_TRUE(runner.flash_prefill());
    EXPECT_NO_THROW(runner.forward(good));

    const auto rejected = [&](const auto& edit) {
        engine::PagedBatch bad = good;
        edit(bad);
        EXPECT_THROW(runner.forward(bad), std::invalid_argument);
        runner.set_flash_prefill(false);
        EXPECT_NO_THROW(runner.forward(bad));
        runner.set_flash_prefill(true);
    };
    rejected([](engine::PagedBatch& b) { b.chunk_starts = {0, 2}; });
    rejected([](engine::PagedBatch& b) { b.chunk_starts = {0}; });
    rejected([](engine::PagedBatch& b) { b.chunk_starts = {-1, 3}; });
    rejected([](engine::PagedBatch& b) { b.cached_lens = {1}; });
    rejected([](engine::PagedBatch& b) {
        b.chunk_starts = {0, 0, 3};
        b.cached_lens = {0, 0};
    });
    rejected([](engine::PagedBatch& b) {
        b.chunk_starts = {0, 1, 2, 3};
        b.cached_lens = {0, 1, 2};
    });
}

TEST_P(PagedRunnerTest, ConcurrentSequencesMatchHuggingFaceTeacherForced) {
    if (const auto why = engine::test::reference_skip_reason(GetParam()); !why.empty())
        GTEST_SKIP() << why;
    double match_rate = 0.0, mean_abs = 0.0;
    ASSERT_NO_FATAL_FAILURE(teacher_force(w(), engine::DType::BF16, 0, &match_rate, &mean_abs));
    EXPECT_GE(match_rate, GetParam().argmax_match);
    EXPECT_LT(mean_abs, GetParam().mean_abs_logit_error);
}

TEST_P(PagedRunnerTest, AnFp8CacheStaysCloseToHuggingFaceTeacherForced) {
    if (const auto why = engine::test::reference_skip_reason(GetParam()); !why.empty())
        GTEST_SKIP() << why;
    double match_rate = 0.0, mean_abs = 0.0;
    for (const int budget : {0, 40}) {
        SCOPED_TRACE("token budget " + std::to_string(budget));
        ASSERT_NO_FATAL_FAILURE(
            teacher_force(w(), engine::DType::F8E4M3, budget, &match_rate, &mean_abs));
        EXPECT_GE(match_rate, kFp8ArgmaxMatch);
        EXPECT_LT(mean_abs, kFp8MeanAbsLogitError);
    }
}

TEST_P(PagedRunnerTest, Fp8WeightsStayCloseToHuggingFaceTeacherForced) {
    if (const auto why = engine::test::reference_skip_reason(GetParam()); !why.empty())
        GTEST_SKIP() << why;
    const auto fp8 = engine::load_weights(GetParam().dir, stream, engine::DType::F8E4M3);
    double match_rate = 0.0, mean_abs = 0.0;
    for (const int budget : {0, 40}) {
        SCOPED_TRACE("token budget " + std::to_string(budget));
        ASSERT_NO_FATAL_FAILURE(
            teacher_force(fp8, engine::DType::BF16, budget, &match_rate, &mean_abs));
        EXPECT_GE(match_rate, kFp8WeightArgmaxMatch);
        EXPECT_LT(mean_abs, kFp8MeanAbsLogitError);
    }
}

TEST_P(PagedRunnerTest, AnFp8CacheRunsWithoutFlashPrefillAndTheOtherDecodeKernels) {
    KvCache cache(w().config, 32, kBlockSize, engine::DType::F8E4M3);
    PagedRunner runner(w().config, w().weights, cache, 32, 32, kMaxContext, stream);
    EXPECT_FALSE(runner.flash_prefill());
    EXPECT_THROW(runner.set_flash_prefill(true), std::invalid_argument);
    const std::vector<int32_t> contexts(32, 100);
    EXPECT_FALSE(runner.attention_plan(contexts).grouped);
    EXPECT_EQ(runner.attention_plan(contexts).splits, 1);
}

TEST_P(PagedRunnerTest, StagingAndRunningADecodeBatchIsBitIdenticalToForward) {
    constexpr int kSeqs = 3;
    KvCache cache(w().config, 64, kBlockSize);
    PagedRunner runner(w().config, w().weights, cache, 64, 8, kMaxContext, stream);
    Scheduler scheduler(SchedulerConfig{.num_blocks = 64,
                                        .block_size = kBlockSize,
                                        .max_batch = 8,
                                        .max_prefill_tokens = kMaxContext,
                                        .max_context = kMaxContext});
    for (int i = 0; i < kSeqs; ++i) {
        Request r{.id = i, .max_new_tokens = 4};
        r.prompt = prompt_of(i, 5 + 3 * i, int(vocab()));
        scheduler.submit(r);
    }
    const auto prefill = scheduler.schedule();
    const auto logits = to_host(
        runner.forward(engine::build_paged_batch(prefill, scheduler, int(runner.max_blocks()))));
    scheduler.update(argmax_rows(logits, vocab()));

    const auto step = scheduler.schedule();
    ASSERT_FALSE(step.prefill);
    const auto batch = engine::build_paged_batch(step, scheduler, int(runner.max_blocks()));
    const auto eager = to_host(runner.forward(batch));
    runner.stage(batch);
    const auto staged = to_host(runner.run_staged(kSeqs, kSeqs));
    EXPECT_EQ(staged, eager);
}

TEST_P(PagedRunnerTest, RunStagedRejectsInconsistentCounts) {
    KvCache cache(w().config, 16, kBlockSize);
    PagedRunner runner(w().config, w().weights, cache, 16, 4, kMaxContext, stream);
    EXPECT_THROW(runner.run_staged(0, 0), std::invalid_argument);
    EXPECT_THROW(runner.run_staged(17, 4), std::invalid_argument);
    EXPECT_THROW(runner.run_staged(4, 5), std::invalid_argument);
    EXPECT_THROW(runner.run_staged(4, 2), std::invalid_argument);
    const std::vector<int32_t> rows = {0, 3};
    EXPECT_THROW(runner.run_staged(4, 3, rows), std::invalid_argument);
    const std::vector<int32_t> outside = {0, 4};
    EXPECT_THROW(runner.run_staged(4, 2, outside), std::invalid_argument);
}

INSTANTIATE_TEST_SUITE_P(Models, PagedRunnerTest,
                         ::testing::Values(engine::test::tinyllama_model(),
                                           engine::test::qwen_model()),
                         [](const auto& info) { return std::string(info.param.name); });
