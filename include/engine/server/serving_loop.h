#pragma once

#include <condition_variable>
#include <cstdint>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <stop_token>
#include <string>
#include <vector>

#include "engine/server/backend.h"
#include "engine/server/broadcaster.h"
#include "engine/server/channel.h"
#include "engine/server/chat_api.h"
#include "engine/server/metrics_window.h"
#include "engine/server/stop_matcher.h"
#include "engine/tokenizer/text_stream.h"

namespace engine::server {

inline constexpr int kDefaultMaxInFlight = 256;

struct Submission {
    std::vector<int32_t> prompt{};
    int max_tokens = 1;
    SamplingParams params{};
    std::vector<std::string> stop{};
    bool ignore_eos = false;
    bool token_events = false;
};

struct TokenEvent {
    std::string text{};
    int64_t step = 0;
    std::optional<FinishReason> finish{};
    int completion_tokens = 0;
};

using Events = Channel<TokenEvent>;

struct Ticket {
    SeqId id = 0;
    std::shared_ptr<Events> events{};
};

struct Counters {
    int waiting = 0;
    int running = 0;
    int blocks_free = 0;
    int64_t finished_total = 0;
    int64_t cancelled_total = 0;
    int64_t rejected_total = 0;
    int64_t preemptions_total = 0;
    int64_t output_total = 0;
    int64_t steps_total = 0;
    int64_t drafted_total = 0;
    int64_t draft_accepted_total = 0;
    int64_t prefill_total = 0;
    int64_t cached_total = 0;
};

struct MetricsSnapshot {
    double time_s = 0.0;
    Counters counters{};
    int blocks_total = 0;
    double output_per_s = 0.0;
    std::optional<Percentiles> ttft_s{}, tpot_s{};
    Histogram ttft{}, tpot{};
};

class ServingLoop {
public:
    ServingLoop(Backend& backend, Decode decode, int32_t eos_id,
                int max_in_flight = kDefaultMaxInFlight);
    ~ServingLoop();
    ServingLoop(const ServingLoop&) = delete;
    ServingLoop& operator=(const ServingLoop&) = delete;

    Ticket submit(Submission submission);
    void cancel(SeqId id);

    bool run_once();
    void run(std::stop_token stop);

    MetricsSnapshot metrics();
    int max_in_flight() const { return max_in_flight_; }
    StepBroadcaster& steps() { return steps_; }
    Clock::time_point start() const { return start_; }

private:
    struct Pending {
        SeqId id;
        Submission submission;
        std::shared_ptr<Events> events;
        Clock::time_point arrived;
    };

    struct Live {
        std::shared_ptr<Events> events;
        TextStream text;
        StopMatcher stop;
        Clock::time_point arrived{}, first_token{};
        int generated = 0;
        int delivered = 0;
        bool token_events = false;
        bool done = false;
    };

    Backend& backend_;
    Decode decode_;
    int32_t eos_id_;
    int max_in_flight_;
    Clock::time_point start_;

    std::mutex inbox_mutex_;
    std::condition_variable inbox_ready_;
    std::vector<Pending> submissions_;
    std::vector<SeqId> cancels_;
    SeqId next_id_ = 0;
    int in_flight_ = 0;

    std::map<SeqId, Live> live_;

    std::mutex metrics_mutex_;
    Counters counters_;
    MetricsWindow window_;
    Histogram ttft_{{0.01, 0.025, 0.05, 0.075, 0.1, 0.15, 0.2, 0.3, 0.5, 0.75, 1, 2.5, 5, 10, 30}};
    Histogram tpot_{{0.005, 0.0075, 0.01, 0.0125, 0.015, 0.02, 0.025, 0.03, 0.04, 0.05, 0.1, 0.2}};

    StepBroadcaster steps_;

    double seconds(Clock::time_point t) const;
    void take_inbox();
    void admit(Pending pending);
    void drop(SeqId id);
    void release(SeqId id);
    void forget(SeqId id);
    void leave();
    void handle(const StepResult& result);
    std::vector<std::string> step_texts(const StepTrace& trace);
    bool deliver(Live& live, const std::string& text, int64_t step, Clock::time_point when);
    void finish(Live& live, FinishReason reason, int64_t step, Clock::time_point when);
    void record_step(const StepTrace& trace, int preemptions);
    void record_queues();
};

}  // namespace engine::server
