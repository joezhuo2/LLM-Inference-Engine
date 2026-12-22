#include <gtest/gtest.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <string>
#include <vector>

#include "engine/runtime/kv_cache.h"
#include "engine/runtime/model_runner.h"
#include "engine/runtime/paged_runner.h"
#include "engine/sched/paged_batch.h"
#include "engine/sched/scheduler.h"
#include "support/device.h"
#include "support/logits.h"
#include "support/model.h"
#include "support/reference.h"
#include "support/safetensors_file.h"

using engine::ModelRunner;
using engine::Request;
using engine::Tensor;
using engine::test::CudaStream;
using engine::test::relative_l2;

namespace {

std::vector<uint16_t> to_host(const Tensor& t) {
    std::vector<uint16_t> out(size_t(t.numel()));
    CUDA_CHECK(cudaMemcpy(out.data(), t.data, t.bytes(), cudaMemcpyDeviceToHost));
    return out;
}

class TinyOlmoe : public ::testing::Test {
protected:
    void SetUp() override {
        if (const auto why = engine::test::reference_skip_reason(model); !why.empty())
            GTEST_SKIP() << why;
    }

    const engine::DeviceWeights& w() const { return engine::test::weights_of(model); }

    engine::test::TestModel model = engine::test::tiny_olmoe_model();
    CudaStream stream;
};

}  // namespace

TEST_F(TinyOlmoe, EveryLayerMatchesHuggingFace) {
    const int64_t vocab = w().config.vocab;
    ModelRunner runner(w().config, w().weights, 512, 2048, stream);
    size_t positions = 0, matches = 0;
    double worst = 0.0;
    for (const auto& prompt : engine::test::load_reference_manifest(model)) {
        SCOPED_TRACE(prompt.name);
        const engine::test::SafetensorsFile ref(prompt.file);
        const auto ids = ref.read<int32_t>("input_ids");
        runner.reset();
        const auto logits = to_host(runner.forward(ids, true, [&](int layer, const Tensor& x) {
            const double rel = relative_l2(
                to_host(x), ref.read<uint16_t>("layers." + std::to_string(layer) + ".out"));
            EXPECT_LE(rel, model.relative_l2) << "layer " << layer;
            worst = std::max(worst, rel);
        }));
        const auto expected = ref.read<uint16_t>("logits");
        matches += engine::test::count_equal(engine::test::argmax_rows(logits, vocab),
                                             engine::test::argmax_rows(expected, vocab));
        positions += ids.size();
        EXPECT_LE(relative_l2(logits, expected), model.relative_l2);
    }
    std::printf("argmax %zu/%zu, worst relative L2 %.4f\n", matches, positions, worst);
    EXPECT_GE(double(matches) / double(positions), model.argmax_match);
}

TEST_F(TinyOlmoe, PagedBatchesMatchTheContiguousRunner) {
    constexpr int kSteps = 6, kBlocks = 64, kBlockSize = 16, kContext = 128;
    const std::vector<int> lengths = {6, 20, 1, 33};
    const auto& c = w().config;
    engine::KvCache cache(c, kBlocks, kBlockSize);
    engine::PagedRunner runner(c, w().weights, cache, 128, 4, kContext, stream);
    engine::Scheduler scheduler(engine::SchedulerConfig{.num_blocks = kBlocks,
                                                        .block_size = kBlockSize,
                                                        .max_batch = 4,
                                                        .max_prefill_tokens = kContext,
                                                        .max_context = kContext});
    std::vector<std::unique_ptr<ModelRunner>> solo;
    for (size_t i = 0; i < lengths.size(); ++i) {
        solo.push_back(std::make_unique<ModelRunner>(c, w().weights, 64, kContext, stream));
        Request r{.id = int64_t(i), .max_new_tokens = kSteps};
        for (int j = 0; j < lengths[i]; ++j)
            r.prompt.push_back(int32_t(2 + (int64_t(i) * 7919 + j * 104729) % 50000));
        scheduler.submit(r);
    }
    std::vector<uint16_t> all_paged, all_solo;
    for (int s = 0; s < kSteps; ++s) {
        const auto step = scheduler.schedule();
        ASSERT_EQ(step.seqs.size(), lengths.size());
        const auto paged = to_host(
            runner.forward(engine::build_paged_batch(step, scheduler, int(runner.max_blocks()))));
        std::vector<int32_t> tokens;
        for (size_t i = 0; i < step.seqs.size(); ++i) {
            const Request& r = scheduler.request(step.seqs[i]);
            const auto expected = to_host(solo[size_t(step.seqs[i])]->forward(
                step.prefill ? r.prompt : std::vector<int32_t>{r.output.back()}));
            all_paged.insert(all_paged.end(), paged.begin() + int64_t(i) * c.vocab,
                             paged.begin() + int64_t(i + 1) * c.vocab);
            all_solo.insert(all_solo.end(), expected.begin(), expected.end());
            tokens.push_back(engine::test::argmax_rows(expected, c.vocab)[0]);
        }
        scheduler.update(tokens);
    }
    const double rel = relative_l2(all_paged, all_solo);
    std::printf("relative L2 %.4f\n", rel);
    EXPECT_LE(rel, model.relative_l2);
}
