#include <gtest/gtest.h>

#include <algorithm>
#include <cstdint>
#include <map>
#include <random>
#include <span>
#include <stdexcept>
#include <vector>

#include "engine/sched/scheduler.h"

using engine::ChunkedStep;
using engine::PrefillChunk;
using engine::Request;
using engine::RequestState;
using engine::Scheduler;
using engine::SchedulerConfig;
using engine::SeqId;
using engine::Step;

namespace {

constexpr int kBlock = 16;
constexpr int32_t kEos = 2;

Request make(SeqId id, int prompt_len, int max_new_tokens) {
    Request r{.id = id, .max_new_tokens = max_new_tokens};
    for (int i = 0; i < prompt_len; ++i) r.prompt.push_back(int32_t(3 + (id * 131 + i * 17) % 997));
    return r;
}

SchedulerConfig pool(int usable_blocks, int max_context) {
    return {.num_blocks = usable_blocks + 1,
            .block_size = kBlock,
            .max_batch = 16,
            .max_prefill_tokens = 4096,
            .max_context = max_context};
}

int32_t model_next(std::span<const int32_t> context) {
    uint64_t h = 1469598103934665603ull;
    for (const int32_t t : context) h = (h ^ uint64_t(t)) * 1099511628211ull;
    h ^= h >> 29;
    return h % 41 == 0 ? kEos : int32_t(3 + h % 997);
}

std::vector<int32_t> solo(const Request& r, int32_t eos_id) {
    std::vector<int32_t> context = r.prompt, out;
    while (int(out.size()) < r.max_new_tokens) {
        out.push_back(model_next(context));
        context.push_back(out.back());
        if (out.back() == eos_id) break;
    }
    return out;
}

struct Outcome {
    std::map<SeqId, std::vector<int32_t>> outputs;
    int64_t rows = 0;
    int64_t needed = 0;
    int64_t recomputed = 0;
    int preemptions = 0;
    int widest = 0;
};

std::vector<int32_t> rows_for(const Scheduler& s, std::span<const SeqId> sampled,
                              std::span<const std::vector<int32_t>> drafts) {
    std::vector<int32_t> tokens;
    for (size_t i = 0; i < sampled.size(); ++i) {
        const Request& r = s.request(sampled[i]);
        std::vector<int32_t> context = r.prompt;
        context.insert(context.end(), r.output.begin(), r.output.end());
        tokens.push_back(model_next(context));
        if (i >= drafts.size()) continue;
        for (const int32_t d : drafts[i]) {
            context.push_back(d);
            tokens.push_back(model_next(context));
        }
    }
    return tokens;
}

Outcome serve(const SchedulerConfig& config, const std::vector<Request>& requests, int budget) {
    Scheduler s(config);
    for (const Request& r : requests) s.submit(r);
    Outcome out;
    std::map<SeqId, int64_t> first_cached;
    for (int step = 0; s.num_waiting() + s.num_running() > 0; ++step) {
        if (step > 200'000) {
            ADD_FAILURE() << "the run does not end: " << s.num_waiting() << " waiting";
            return out;
        }
        std::vector<int32_t> tokens;
        if (budget > 0) {
            const ChunkedStep plan = s.schedule_chunked(budget);
            if (plan.empty()) {
                ADD_FAILURE() << "an empty step with work left";
                return out;
            }
            out.rows += plan.num_tokens();
            tokens = rows_for(s, plan.sampled, plan.drafts);
        } else {
            const Step plan = s.schedule();
            if (plan.seqs.empty()) {
                ADD_FAILURE() << "an empty step with work left";
                return out;
            }
            for (size_t i = 0; i < plan.seqs.size(); ++i) {
                if (!plan.prefill) {
                    ++out.rows;
                    continue;
                }
                out.rows += s.request(plan.seqs[i]).length() - plan.cached[i];
                first_cached.try_emplace(plan.seqs[i], plan.cached[i]);
            }
            tokens = rows_for(s, plan.seqs, plan.drafts);
        }
        out.widest = std::max(out.widest, s.num_running());
        s.update(tokens);
        for (const Request& r : s.take_finished()) {
            out.outputs[r.id] = r.output;
            out.preemptions += r.preemptions;
            out.needed += r.length() - 1;
        }
    }
    for (const auto& [id, cached] : first_cached) out.needed -= cached;
    EXPECT_EQ(s.blocks().num_free(), config.num_blocks - 1);
    out.recomputed = s.recomputed_tokens();
    return out;
}

std::vector<Request> mixed_requests(int count, uint32_t seed) {
    std::mt19937 rng(seed);
    std::vector<Request> requests;
    for (int i = 0; i < count; ++i) {
        const int prompt = 1 + int(rng() % 90);
        const int fresh = 1 + int(rng() % 70);
        requests.push_back(make(i + 1, prompt, fresh));
    }
    return requests;
}

void expect_solo_outputs(const Outcome& got, const std::vector<Request>& requests, int32_t eos_id) {
    ASSERT_EQ(got.outputs.size(), requests.size());
    for (const Request& r : requests)
        EXPECT_EQ(got.outputs.at(r.id), solo(r, eos_id)) << "request " << r.id;
}

std::vector<SeqId> admitted(Scheduler& s, bool chunked) {
    if (!chunked) {
        const Step step = s.schedule();
        return step.prefill ? step.seqs : std::vector<SeqId>{};
    }
    std::vector<SeqId> ids;
    for (const PrefillChunk& chunk : s.schedule_chunked(4096).prefill) ids.push_back(chunk.id);
    return ids;
}

using Ids = std::vector<SeqId>;

class AdmissionBothModes : public ::testing::TestWithParam<bool> {};

}  // namespace

TEST_P(AdmissionBothModes, WatermarkKeepsThatManyBlocksFree) {
    SchedulerConfig config = pool(10, 128);
    config.watermark_blocks = 3;
    Scheduler s(config);
    s.submit(make(1, 64, 1));
    s.submit(make(2, 48, 1));
    s.submit(make(3, 1, 1));
    EXPECT_EQ(admitted(s, GetParam()), (Ids{1, 2}));
    EXPECT_EQ(s.blocks().num_free(), 3);
    EXPECT_EQ(s.num_waiting(), 1);
}

TEST_P(AdmissionBothModes, OneBlockBelowTheWatermarkWaits) {
    SchedulerConfig config = pool(10, 128);
    config.watermark_blocks = 4;
    Scheduler s(config);
    s.submit(make(1, 64, 1));
    s.submit(make(2, 48, 1));
    EXPECT_EQ(admitted(s, GetParam()), (Ids{1}));
}

TEST_P(AdmissionBothModes, WatermarkIsIgnoredWhenNothingRuns) {
    SchedulerConfig config = pool(8, 128);
    config.watermark_blocks = 1000;
    Scheduler s(config);
    s.submit(make(1, 128, 1));
    s.submit(make(2, 1, 1));
    EXPECT_EQ(admitted(s, GetParam()), (Ids{1}));
    s.update(std::vector<int32_t>{7});
    EXPECT_EQ(admitted(s, GetParam()), (Ids{2}));
}

TEST_P(AdmissionBothModes, NothingOvertakesARequestThatWaits) {
    SchedulerConfig config = pool(10, 160);
    config.watermark_blocks = 2;
    Scheduler s(config);
    s.submit(make(1, 64, 1));
    s.submit(make(2, 80, 1));
    s.submit(make(3, 16, 1));
    EXPECT_EQ(admitted(s, GetParam()), (Ids{1}));

    SchedulerConfig reserved = pool(10, 160);
    reserved.reserve_output = true;
    Scheduler r(reserved);
    r.submit(make(1, 16, 97));
    r.submit(make(2, 16, 49));
    r.submit(make(3, 16, 1));
    EXPECT_EQ(admitted(r, GetParam()), (Ids{1}));
}

TEST_P(AdmissionBothModes, ReservationCountsEveryTokenThatMayCome) {
    SchedulerConfig config = pool(4, 64);
    config.reserve_output = true;
    Scheduler exact(config);
    for (SeqId id = 1; id <= 3; ++id) exact.submit(make(id, 16, 17));
    EXPECT_EQ(admitted(exact, GetParam()), (Ids{1, 2}));

    Scheduler one_more(config);
    for (SeqId id = 1; id <= 3; ++id) one_more.submit(make(id, 16, 18));
    EXPECT_EQ(admitted(one_more, GetParam()), (Ids{1}));
}

TEST_P(AdmissionBothModes, ReservationRoundsEverySequenceUp) {
    SchedulerConfig config = pool(4, 64);
    config.reserve_output = true;
    Scheduler s(config);
    for (SeqId id = 1; id <= 5; ++id) s.submit(make(id, 5, 5));
    EXPECT_EQ(admitted(s, GetParam()), (Ids{1, 2, 3, 4}));
}

TEST_P(AdmissionBothModes, ReservationDoesNotShrinkAsTokensAreGenerated) {
    SchedulerConfig config = pool(5, 80);
    config.reserve_output = true;
    Scheduler s(config);
    s.submit(make(1, 16, 49));
    EXPECT_EQ(admitted(s, GetParam()), (Ids{1}));
    for (int i = 0; i < 20; ++i) {
        s.update(std::vector<int32_t>{7});
        EXPECT_EQ(admitted(s, GetParam()), Ids{});
    }
    s.update(std::vector<int32_t>{7});
    s.submit(make(2, 16, 2));
    EXPECT_EQ(admitted(s, GetParam()), Ids{});
    s.update(std::vector<int32_t>{7});
    s.submit(make(3, 16, 1));
    EXPECT_EQ(admitted(s, GetParam()), Ids{});
}

TEST_P(AdmissionBothModes, BothRulesMustPass) {
    SchedulerConfig config = pool(8, 128);
    config.reserve_output = true;
    config.watermark_blocks = 5;
    Scheduler watermark_binds(config);
    for (SeqId id = 1; id <= 4; ++id) watermark_binds.submit(make(id, 16, 1));
    EXPECT_EQ(admitted(watermark_binds, GetParam()), (Ids{1, 2, 3}));

    config.watermark_blocks = 1;
    Scheduler reservation_binds(config);
    for (SeqId id = 1; id <= 4; ++id) reservation_binds.submit(make(id, 16, 33));
    EXPECT_EQ(admitted(reservation_binds, GetParam()), (Ids{1, 2}));
}

INSTANTIATE_TEST_SUITE_P(Admission, AdmissionBothModes, ::testing::Bool(),
                         [](const auto& info) { return info.param ? "Chunked" : "Whole"; });

TEST(Admission, WatermarkSeesTheSlotsThatDecodingTookInAChunkedStep) {
    SchedulerConfig config = pool(4, 64);
    config.watermark_blocks = 2;
    for (const bool chunked : {false, true}) {
        Scheduler s(config);
        s.submit(make(1, 16, 20));
        ASSERT_EQ(admitted(s, chunked), (Ids{1}));
        s.update(std::vector<int32_t>{7});
        s.submit(make(2, 16, 1));
        EXPECT_EQ(admitted(s, chunked), chunked ? Ids{} : Ids{2});
    }
}

TEST(Admission, RejectsANegativeWatermark) {
    SchedulerConfig config = pool(10, 128);
    config.watermark_blocks = -1;
    EXPECT_THROW(Scheduler{config}, std::invalid_argument);
}

TEST(Admission, NothingIsRecomputedWithoutPreemption) {
    const auto requests = mixed_requests(20, 3);
    const Outcome run = serve(pool(400, 160), requests, 0);
    ASSERT_EQ(run.preemptions, 0);
    EXPECT_EQ(run.recomputed, 0);
    EXPECT_EQ(run.rows, run.needed);
}

TEST(Admission, RecomputedTokensOfOnePreemption) {
    Scheduler s(pool(4, 64));
    s.submit(make(1, 16, 40));
    s.submit(make(2, 30, 10));
    std::vector<int32_t> tokens{7, 7};
    ASSERT_EQ(s.schedule().seqs.size(), 2u);
    s.update(tokens);
    while (s.request(2).preemptions == 0) {
        tokens.assign(s.schedule().seqs.size(), 7);
        if (s.request(2).preemptions == 0) s.update(tokens);
    }
    const int64_t thrown_away = s.request(2).length() - 1;
    EXPECT_EQ(s.recomputed_tokens(), 0) << "counted before the request came back";
    s.update(tokens);
    while (s.request(2).state == RequestState::Waiting) {
        tokens.assign(s.schedule().seqs.size(), 7);
        s.update(tokens);
    }
    EXPECT_EQ(s.recomputed_tokens(), thrown_away);
}

TEST(Admission, RecomputedTokensAreTheRowsBeyondTheNeededOnes) {
    for (const uint32_t seed : {1u, 2u, 3u, 4u}) {
        const auto requests = mixed_requests(40, seed);
        for (const int budget : {0, 16, 40, 512}) {
            const Outcome run = serve(pool(12, 160), requests, budget);
            ASSERT_GT(run.preemptions, 0) << "seed " << seed << ", budget " << budget;
            EXPECT_EQ(run.recomputed, run.rows - run.needed)
                << "seed " << seed << ", budget " << budget;
            expect_solo_outputs(run, requests, -1);
        }
    }
}

TEST(Admission, TokensThePrefixCacheReturnsAreNotRecomputed) {
    SchedulerConfig config = pool(12, 160);
    config.prefix_cache = true;
    int64_t with_cache = 0, without = 0;
    for (const uint32_t seed : {5u, 6u, 7u}) {
        const auto requests = mixed_requests(40, seed);
        const Outcome run = serve(config, requests, 0);
        ASSERT_GT(run.preemptions, 0);
        EXPECT_EQ(run.recomputed, run.rows - run.needed) << "seed " << seed;
        with_cache += run.recomputed;
        without += serve(pool(12, 160), requests, 0).recomputed;
    }
    EXPECT_LT(with_cache, without);
}

TEST(Admission, ReservationNeverPreempts) {
    for (const uint32_t seed : {11u, 12u, 13u}) {
        const auto requests = mixed_requests(60, seed);
        for (const int budget : {0, 16, 64}) {
            for (const int max_draft : {0, 3}) {
                SchedulerConfig config = pool(12, 160);
                config.eos_id = kEos;
                config.max_draft = max_draft;
                ASSERT_GT(serve(config, requests, budget).preemptions, 0);
                config.reserve_output = true;
                const Outcome run = serve(config, requests, budget);
                EXPECT_EQ(run.preemptions, 0) << "seed " << seed << ", budget " << budget;
                EXPECT_EQ(run.recomputed, 0);
                EXPECT_GT(run.widest, 1);
                expect_solo_outputs(run, requests, kEos);
            }
        }
    }
}

TEST(Admission, AWatermarkRecomputesLessAndEveryRequestStillFinishes) {
    int64_t before = 0, after = 0;
    for (const uint32_t seed : {21u, 22u, 23u}) {
        const auto requests = mixed_requests(60, seed);
        for (const int budget : {0, 32}) {
            SchedulerConfig config = pool(12, 160);
            before += serve(config, requests, budget).recomputed;
            config.watermark_blocks = 4;
            const Outcome run = serve(config, requests, budget);
            expect_solo_outputs(run, requests, -1);
            after += run.recomputed;
            config.watermark_blocks = 100;
            const Outcome one_at_a_time = serve(config, requests, budget);
            EXPECT_EQ(one_at_a_time.widest, 1);
            expect_solo_outputs(one_at_a_time, requests, -1);
        }
    }
    EXPECT_LT(after, before);
}
