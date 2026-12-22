#include <gtest/gtest.h>

#include <algorithm>
#include <cstdint>
#include <map>
#include <random>
#include <span>
#include <stdexcept>
#include <vector>

#include "engine/sched/scheduler.h"

using engine::AheadStep;
using engine::ChunkedStep;
using engine::PrefillChunk;
using engine::Request;
using engine::RequestState;
using engine::Scheduler;
using engine::SchedulerConfig;
using engine::SeqId;
using engine::Step;

namespace {

constexpr int kBlock = 4;
constexpr int32_t kEos = 2;

using Ids = std::vector<SeqId>;
using Ints = std::vector<int32_t>;

Request make(SeqId id, int prompt_len, int max_new_tokens) {
    Request r{.id = id, .max_new_tokens = max_new_tokens};
    for (int i = 0; i < prompt_len; ++i) r.prompt.push_back(int32_t(3 + (id * 131 + i * 17) % 997));
    return r;
}

SchedulerConfig config(int usable_blocks, int max_batch = 16, int max_context = 32) {
    return {.num_blocks = usable_blocks + 1,
            .block_size = kBlock,
            .max_batch = max_batch,
            .max_prefill_tokens = 4096,
            .max_context = max_context,
            .eos_id = kEos};
}

int32_t model_next(std::span<const int32_t> context) {
    uint64_t h = 1469598103934665603ull;
    for (const int32_t t : context) h = (h ^ uint64_t(t)) * 1099511628211ull;
    h ^= h >> 29;
    return h % 13 == 0 ? kEos : int32_t(3 + h % 997);
}

Ints solo(const Request& r) {
    Ints context = r.prompt, out;
    while (int(out.size()) < r.max_new_tokens) {
        out.push_back(model_next(context));
        context.push_back(out.back());
        if (out.back() == kEos) break;
    }
    return out;
}

Ids submit_and_prefill(Scheduler& s, const std::vector<Request>& requests) {
    for (const Request& r : requests) s.submit(r);
    const Step step = s.schedule();
    EXPECT_TRUE(step.prefill);
    EXPECT_EQ(step.seqs.size(), requests.size());
    return step.seqs;
}

class FakeGpu {
public:
    explicit FakeGpu(const SchedulerConfig& config)
        : block_size_(config.block_size),
          cache_(size_t(config.num_blocks) * size_t(config.block_size), -1) {}

    struct Row {
        std::vector<int> table;
        int length = 0;
        int first = 0;
        Ints tokens;
        int32_t source = -1;
        bool sampled = true;
    };

    static Row row(const Scheduler& s, SeqId id, int first, int count, bool sampled = true) {
        Row r{s.blocks().table(id), first + count, first, {}, -1, sampled};
        for (int pos = first; pos < first + count; ++pos)
            r.tokens.push_back(s.request(id).token(pos));
        return r;
    }

    static std::vector<Row> rows(const Scheduler& s, const Step& step) {
        std::vector<Row> out;
        for (size_t i = 0; i < step.seqs.size(); ++i) {
            const int length = int(s.request(step.seqs[i]).length());
            const int first = step.prefill ? step.cached[i] : length - 1;
            out.push_back(row(s, step.seqs[i], first, length - first));
        }
        return out;
    }

    static std::vector<Row> rows(const Scheduler& s, const ChunkedStep& step) {
        std::vector<Row> out;
        for (const SeqId id : step.decode)
            out.push_back(row(s, id, int(s.request(id).length()) - 1, 1));
        for (const PrefillChunk& c : step.prefill)
            out.push_back(row(s, c.id, c.first, c.count,
                              std::ranges::find(step.sampled, c.id) != step.sampled.end()));
        return out;
    }

    static std::vector<Row> rows(const Scheduler& s, const AheadStep& step) {
        std::vector<Row> out;
        for (size_t i = 0; i < step.seqs.size(); ++i) {
            const SeqId id = step.seqs[i];
            const int length = s.blocks().length(id);
            Row r{s.blocks().table(id), length, length - 1, {-1}, step.source_rows[i], true};
            if (r.source < 0) r.tokens[0] = s.request(id).token(length - 1);
            out.push_back(r);
        }
        return out;
    }

    Ints run(const std::vector<Row>& rows, const Ints& previous) {
        for (const Row& r : rows)
            for (int i = 0; i < int(r.tokens.size()); ++i)
                cell(r, r.first + i) =
                    r.source >= 0 ? previous.at(size_t(r.source)) : r.tokens[size_t(i)];
        Ints out;
        for (const Row& r : rows) {
            if (!r.sampled) continue;
            Ints context;
            for (int pos = 0; pos < r.length; ++pos) context.push_back(cell(r, pos));
            out.push_back(model_next(context));
        }
        return out;
    }

private:
    int32_t& cell(const Row& r, int pos) {
        const int block = r.table.at(size_t(pos / block_size_));
        return cache_.at(size_t(block * block_size_ + pos % block_size_));
    }

    int block_size_;
    Ints cache_;
};

struct Outcome {
    std::map<SeqId, Ints> outputs;
    std::vector<SeqId> cancelled;
    int ahead_steps = 0;
    int serial_steps = 0;
    int unneeded_rows = 0;
    int preemptions = 0;
};

Outcome serve_overlapped(const SchedulerConfig& config, const std::vector<Request>& requests,
                         int budget, uint32_t cancel_seed = 0) {
    Scheduler s(config);
    FakeGpu gpu(config);
    std::mt19937 rng(cancel_seed);
    Outcome out;
    size_t next = 0;
    Ints previous;
    for (int step = 0; next < requests.size() || s.num_waiting() + s.num_running() > 0; ++step) {
        if (step > 20'000) {
            ADD_FAILURE() << "the run does not end";
            return out;
        }
        while (next < requests.size() && s.num_waiting() < 3) s.submit(requests[next++]);

        std::vector<FakeGpu::Row> rows;
        Ids sampled;
        if (budget > 0) {
            const ChunkedStep plan = s.schedule_chunked(budget);
            rows = FakeGpu::rows(s, plan);
            sampled = plan.sampled;
        } else {
            const Step plan = s.schedule();
            rows = FakeGpu::rows(s, plan);
            sampled = plan.seqs;
        }
        if (rows.empty()) {
            ADD_FAILURE() << "an empty step with work left";
            return out;
        }
        ++out.serial_steps;
        while (true) {
            const AheadStep ahead = s.schedule_ahead();
            if (ahead.source_rows.size() != ahead.seqs.size()) {
                ADD_FAILURE() << "source_rows must have one entry per row";
                return out;
            }
            const auto ahead_rows = FakeGpu::rows(s, ahead);
            previous = gpu.run(rows, previous);
            s.update(previous);
            for (const Request& r : s.take_finished()) {
                out.outputs[r.id] = r.output;
                out.preemptions += r.preemptions;
                out.unneeded_rows += int(std::ranges::count(ahead.seqs, r.id));
            }
            if (ahead.empty()) break;
            ++out.ahead_steps;
            rows = ahead_rows;
            if (cancel_seed != 0 && rng() % 6 == 0) {
                Ids running;
                for (const SeqId id : ahead.seqs)
                    if (!out.outputs.contains(id) &&
                        std::ranges::find(out.cancelled, id) == out.cancelled.end())
                        running.push_back(id);
                if (!running.empty()) {
                    out.cancelled.push_back(running[rng() % running.size()]);
                    s.cancel(out.cancelled.back());
                }
            }
        }
    }
    EXPECT_EQ(s.blocks().num_free(), config.num_blocks - 1);
    return out;
}

std::vector<Request> mixed_requests(int count, uint32_t seed) {
    std::mt19937 rng(seed);
    std::vector<Request> requests;
    for (int i = 0; i < count; ++i) {
        const int prompt = 1 + int(rng() % 12);
        const int fresh = 1 + int(rng() % 20);
        requests.push_back(make(i + 1, prompt, fresh));
    }
    return requests;
}

}  // namespace

TEST(ScheduleAhead, PlansTheDecodeStepAfterAPrefill) {
    Scheduler s(config(20));
    submit_and_prefill(s, {make(1, 5, 8), make(2, 4, 8)});
    const int free_before = s.blocks().num_free();
    const AheadStep ahead = s.schedule_ahead();
    EXPECT_EQ(ahead.seqs, (Ids{1, 2}));
    EXPECT_EQ(ahead.source_rows, (Ints{0, 1}));
    EXPECT_EQ(s.blocks().length(1), 6);
    EXPECT_EQ(s.blocks().length(2), 5);
    EXPECT_EQ(s.blocks().num_free(), free_before - 1);
    EXPECT_TRUE(s.request(1).output.empty());

    s.update(Ints{7, 8});
    EXPECT_EQ(s.request(1).output, (Ints{7}));
    EXPECT_EQ(s.request(2).output, (Ints{8}));
    s.update(Ints{9, 10});
    EXPECT_EQ(s.request(1).output, (Ints{7, 9}));
    EXPECT_EQ(s.request(2).output, (Ints{8, 10}));
    EXPECT_EQ(s.schedule().seqs, (Ids{1, 2}));
    EXPECT_EQ(s.blocks().length(1), 7);
}

TEST(ScheduleAhead, ASequenceOutsideThePendingStepHasNoSourceRow) {
    Scheduler s(config(20));
    submit_and_prefill(s, {make(1, 5, 2)});
    s.update(Ints{7});
    submit_and_prefill(s, {make(2, 4, 8), make(3, 4, 8)});
    const AheadStep ahead = s.schedule_ahead();
    EXPECT_EQ(ahead.seqs, (Ids{1, 2, 3}));
    EXPECT_EQ(ahead.source_rows, (Ints{-1, 0, 1}));
    s.update(Ints{20, 30});
    s.update(Ints{8, 21, 31});
    EXPECT_EQ(s.request(1).output, (Ints{7, 8}));
    EXPECT_EQ(s.request(3).output, (Ints{30, 31}));
}

TEST(ScheduleAhead, StepsCanFollowEachOther) {
    Scheduler s(config(20));
    submit_and_prefill(s, {make(1, 3, 8), make(2, 3, 8)});
    for (int32_t i = 0; i < 5; ++i) {
        const AheadStep ahead = s.schedule_ahead();
        EXPECT_EQ(ahead.seqs, (Ids{1, 2}));
        EXPECT_EQ(ahead.source_rows, (Ints{0, 1}));
        s.update(Ints{10 + i, 20 + i});
    }
    s.update(Ints{15, 25});
    EXPECT_EQ(s.request(1).output, (Ints{10, 11, 12, 13, 14, 15}));
    EXPECT_EQ(s.request(2).output, (Ints{20, 21, 22, 23, 24, 25}));
}

TEST(ScheduleAhead, FollowsAChunkedStep) {
    Scheduler s(config(20));
    s.submit(make(1, 5, 8));
    s.submit(make(2, 6, 8));
    ASSERT_EQ(s.schedule_chunked(16).sampled, (Ids{1, 2}));
    const AheadStep ahead = s.schedule_ahead();
    EXPECT_EQ(ahead.seqs, (Ids{1, 2}));
    EXPECT_EQ(ahead.source_rows, (Ints{0, 1}));
}

TEST(ScheduleAhead, LeavesOutSequencesThatEndByLength) {
    Scheduler s(config(20));
    submit_and_prefill(s, {make(1, 3, 1), make(2, 3, 2), make(3, 3, 1), make(4, 3, 3)});
    const AheadStep ahead = s.schedule_ahead();
    EXPECT_EQ(ahead.seqs, (Ids{2, 4}));
    EXPECT_EQ(ahead.source_rows, (Ints{1, 3}));
    s.update(Ints{11, 12, 13, 14});
    EXPECT_EQ(s.take_finished().size(), 2u);
    const AheadStep last = s.schedule_ahead();
    EXPECT_EQ(last.seqs, (Ids{4}));
    EXPECT_EQ(last.source_rows, (Ints{1}));
    s.update(Ints{22, 24});
    EXPECT_EQ(s.take_finished().size(), 1u);
    EXPECT_TRUE(s.schedule_ahead().empty());
    s.update(Ints{34});
    EXPECT_EQ(s.num_running(), 0);
}

TEST(ScheduleAhead, DeclinesWhenARequestCouldBeAdmitted) {
    Scheduler s(config(20, 2));
    submit_and_prefill(s, {make(1, 3, 8)});
    s.submit(make(2, 3, 8));
    const int free_before = s.blocks().num_free();
    EXPECT_TRUE(s.schedule_ahead().empty());
    EXPECT_EQ(s.blocks().num_free(), free_before);
    EXPECT_EQ(s.blocks().length(1), 3);
    s.update(Ints{7});
    const Step next = s.schedule();
    EXPECT_TRUE(next.prefill);
    EXPECT_EQ(next.seqs, (Ids{2}));

    s.submit(make(3, 3, 8));
    EXPECT_EQ(s.schedule_ahead().seqs, (Ids{1, 2})) << "the batch is full, so nobody can join";
}

TEST(ScheduleAhead, ARequestThatDoesNotFitDoesNotStopIt) {
    Scheduler s(config(8));
    submit_and_prefill(s, {make(1, 5, 8)});
    s.submit(make(2, 25, 1));
    EXPECT_EQ(s.schedule_ahead().seqs, (Ids{1}));
}

TEST(ScheduleAhead, DeclinesWhenTheBlocksDoNotSuffice) {
    Scheduler enough(config(10, 3));
    submit_and_prefill(enough, {make(1, 16, 8), make(2, 16, 8)});
    EXPECT_EQ(enough.schedule_ahead().seqs, (Ids{1, 2}));
    EXPECT_EQ(enough.blocks().num_free(), 0);

    Scheduler short_of_one(config(9, 3));
    submit_and_prefill(short_of_one, {make(1, 16, 8), make(2, 16, 8)});
    EXPECT_TRUE(short_of_one.schedule_ahead().empty());
    EXPECT_EQ(short_of_one.blocks().num_free(), 1);
    EXPECT_EQ(short_of_one.blocks().length(1), 16);
    EXPECT_EQ(short_of_one.blocks().length(2), 16);
    short_of_one.update(Ints{7, 8});
    EXPECT_EQ(short_of_one.schedule().seqs, (Ids{1}));
    EXPECT_EQ(short_of_one.request(2).preemptions, 1);
}

TEST(ScheduleAhead, DeclinesWithDraftsAndInTheMiddleOfAPrefill) {
    SchedulerConfig drafting = config(20);
    drafting.max_draft = 2;
    Scheduler d(drafting);
    submit_and_prefill(d, {make(1, 3, 8)});
    EXPECT_TRUE(d.schedule_ahead().empty());

    Scheduler s(config(20, 4));
    s.submit(make(1, 3, 8));
    s.submit(make(2, 12, 8));
    const ChunkedStep step = s.schedule_chunked(8);
    ASSERT_EQ(step.sampled, (Ids{1}));
    EXPECT_TRUE(s.schedule_ahead().empty());
    s.update(Ints{7});
    ASSERT_EQ(s.schedule_chunked(8).sampled, (Ids{1, 2}));
    EXPECT_EQ(s.schedule_ahead().source_rows, (Ints{0, 1}));
}

TEST(ScheduleAhead, OneStepAtATimeIsPending) {
    Scheduler s(config(20));
    EXPECT_THROW(s.schedule_ahead(), std::invalid_argument);
    submit_and_prefill(s, {make(1, 3, 8)});
    ASSERT_FALSE(s.schedule_ahead().empty());
    EXPECT_THROW(s.schedule_ahead(), std::invalid_argument);
    EXPECT_THROW(s.schedule(), std::invalid_argument);
    s.update(Ints{7});
    EXPECT_THROW(s.schedule(), std::invalid_argument);
    EXPECT_THROW(s.schedule_chunked(64), std::invalid_argument);
    EXPECT_THROW(s.update(Ints{8, 9}), std::invalid_argument);
    s.update(Ints{8});
    EXPECT_THROW(s.update(Ints{9}), std::invalid_argument);
    EXPECT_THROW(s.schedule_ahead(), std::invalid_argument);
    EXPECT_EQ(s.schedule().seqs, (Ids{1}));
}

TEST(ScheduleAhead, TheRowOfASequenceThatEndedIsIgnored) {
    Scheduler s(config(20));
    submit_and_prefill(s, {make(1, 3, 8), make(2, 3, 8), make(3, 3, 8)});
    ASSERT_EQ(s.schedule_ahead().seqs, (Ids{1, 2, 3}));
    s.update(Ints{10, kEos, 30});
    const auto finished = s.take_finished();
    ASSERT_EQ(finished.size(), 1u);
    EXPECT_EQ(finished[0].output, (Ints{kEos}));
    EXPECT_EQ(s.num_running(), 2);

    const AheadStep ahead = s.schedule_ahead();
    EXPECT_EQ(ahead.seqs, (Ids{1, 3}));
    EXPECT_EQ(ahead.source_rows, (Ints{0, 2}));
    s.update(Ints{11, 99, 31});
    EXPECT_TRUE(s.take_finished().empty());
    s.update(Ints{12, 32});
    EXPECT_EQ(s.request(1).output, (Ints{10, 11, 12}));
    EXPECT_EQ(s.request(3).output, (Ints{30, 31, 32}));
}

TEST(ScheduleAhead, OnlyRowsNobodyNeedsAreLeft) {
    Scheduler s(config(20));
    submit_and_prefill(s, {make(1, 3, 8)});
    ASSERT_EQ(s.schedule_ahead().seqs, (Ids{1}));
    s.update(Ints{kEos});
    EXPECT_EQ(s.num_running(), 0);
    EXPECT_EQ(s.blocks().num_free(), 20);
    EXPECT_TRUE(s.schedule_ahead().empty());
    EXPECT_THROW(s.schedule(), std::invalid_argument);
    s.update(Ints{55});
    EXPECT_EQ(s.take_finished().size(), 1u);
    EXPECT_TRUE(s.schedule().seqs.empty());
}

TEST(ScheduleAhead, AReusedIdDoesNotGetTheOldRowsToken) {
    Scheduler s(config(20, 2));
    submit_and_prefill(s, {make(1, 3, 8), make(2, 3, 8)});
    ASSERT_EQ(s.schedule_ahead().seqs, (Ids{1, 2}));
    s.update(Ints{kEos, 20});
    s.take_finished();
    s.submit(make(1, 4, 8));
    s.update(Ints{99, 21});
    EXPECT_TRUE(s.request(1).output.empty());
    EXPECT_EQ(s.request(1).state, RequestState::Waiting);
    EXPECT_EQ(s.request(2).output, (Ints{20, 21}));
}

TEST(ScheduleAhead, CancelWhileAnAheadStepIsPending) {
    Scheduler s(config(20, 2));
    submit_and_prefill(s, {make(1, 3, 8), make(2, 3, 8)});
    EXPECT_THROW(s.cancel(1), std::invalid_argument);
    ASSERT_EQ(s.schedule_ahead().seqs, (Ids{1, 2}));
    EXPECT_THROW(s.cancel(1), std::invalid_argument);
    s.update(Ints{10, 20});
    s.cancel(1);
    EXPECT_EQ(s.num_running(), 1);
    EXPECT_EQ(s.blocks().num_free(), 19);
    s.submit(make(1, 4, 8));
    const AheadStep ahead = s.schedule_ahead();
    EXPECT_TRUE(ahead.empty()) << "request 1 can be admitted again";
    s.update(Ints{99, 21});
    EXPECT_TRUE(s.request(1).output.empty());
    EXPECT_EQ(s.request(2).output, (Ints{20, 21}));
    EXPECT_TRUE(s.take_finished().empty());
    EXPECT_EQ(s.schedule().seqs, (Ids{1}));
}

TEST(ScheduleAhead, EveryRequestGetsTheOutputItGetsAlone) {
    int unneeded_rows = 0;
    for (const uint32_t seed : {1u, 2u, 3u}) {
        const auto requests = mixed_requests(150, seed);
        for (const int budget : {0, 6, 24}) {
            for (const bool prefix_cache : {false, true}) {
                for (const int blocks : {10, 60}) {
                    SchedulerConfig c = config(blocks, 6);
                    c.prefix_cache = prefix_cache;
                    const Outcome run = serve_overlapped(c, requests, budget);
                    ASSERT_EQ(run.outputs.size(), requests.size());
                    for (const Request& r : requests)
                        ASSERT_EQ(run.outputs.at(r.id), solo(r))
                            << "request " << r.id << ", seed " << seed << ", budget " << budget;
                    EXPECT_GT(run.ahead_steps, 0);
                    unneeded_rows += run.unneeded_rows;
                    if (blocks == 10) {
                        EXPECT_GT(run.preemptions, 0);
                    }
                }
            }
        }
    }
    EXPECT_GT(unneeded_rows, 100);
}

TEST(ScheduleAhead, MostStepsOfALoneRequestRunAhead) {
    SchedulerConfig c = config(20);
    c.eos_id = -1;
    const Outcome run = serve_overlapped(c, {make(1, 4, 20)}, 0);
    EXPECT_EQ(run.serial_steps, 1);
    EXPECT_EQ(run.ahead_steps, 19);
}

TEST(ScheduleAhead, CancelledRequestsDoNotDisturbTheOthers) {
    for (const uint32_t seed : {4u, 5u, 6u}) {
        const auto requests = mixed_requests(150, seed);
        for (const int budget : {0, 24}) {
            const Outcome run = serve_overlapped(config(14, 6), requests, budget, seed);
            EXPECT_GT(run.cancelled.size(), 5u);
            ASSERT_EQ(run.outputs.size() + run.cancelled.size(), requests.size());
            for (const Request& r : requests) {
                if (std::ranges::find(run.cancelled, r.id) == run.cancelled.end()) {
                    ASSERT_EQ(run.outputs.at(r.id), solo(r)) << "request " << r.id;
                }
            }
        }
    }
}
