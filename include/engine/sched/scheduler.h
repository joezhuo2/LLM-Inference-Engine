#pragma once

#include <algorithm>
#include <cstdint>
#include <deque>
#include <functional>
#include <optional>
#include <span>
#include <unordered_map>
#include <vector>

#include "engine/kv/block_manager.h"
#include "engine/kv/cache_size.h"
#include "engine/sched/request.h"

namespace engine {

inline constexpr int kDefaultTokenBudget = 512;

constexpr int token_budget_or_default(std::optional<int> asked, int max_batch) {
    if (asked) return *asked;
    return max_batch > 0 ? std::max(kDefaultTokenBudget, max_batch) : 0;
}

struct SchedulerConfig {
    int num_blocks = 0;
    int block_size = kKvBlockSize;
    int max_batch = 16;
    int max_prefill_tokens = 2048;
    int max_context = 2048;
    int32_t eos_id = -1;
    int max_draft = 0;
    int max_ngram = 3;
    bool adaptive_draft = false;
    bool prefix_cache = false;
    int watermark_blocks = 0;
    bool reserve_output = false;
};

struct Step {
    bool prefill = false;
    std::vector<SeqId> seqs{};
    std::vector<std::vector<int32_t>> drafts{};
    std::vector<int> cached{};
};

struct PrefillChunk {
    SeqId id = 0;
    int first = 0;
    int count = 0;
};

struct ChunkedStep {
    std::vector<SeqId> decode{};
    std::vector<PrefillChunk> prefill{};
    std::vector<SeqId> sampled{};
    std::vector<std::vector<int32_t>> drafts{};

    bool empty() const { return decode.empty() && prefill.empty(); }
    int num_tokens() const {
        int tokens = int(decode.size());
        for (const PrefillChunk& chunk : prefill) tokens += chunk.count;
        for (const std::vector<int32_t>& draft : drafts) tokens += int(draft.size());
        return tokens;
    }
};

struct AheadStep {
    std::vector<SeqId> seqs{};
    std::vector<int32_t> source_rows{};

    bool empty() const { return seqs.empty(); }
};

using DraftSource =
    std::function<std::vector<int32_t>(SeqId id, std::span<const int32_t> context, int want)>;

struct DraftCounts {
    int64_t proposed = 0;
    int64_t accepted = 0;
};

struct PrefixCounts {
    int64_t prefill = 0;
    int64_t cached = 0;
};

class Scheduler {
public:
    explicit Scheduler(const SchedulerConfig& config);

    void submit(Request request);
    Step schedule();
    ChunkedStep schedule_chunked(int token_budget);
    AheadStep schedule_ahead();
    void update(std::span<const int32_t> tokens);
    std::vector<Request> take_finished();
    void cancel(SeqId id);

    const Request& request(SeqId id) const;
    const BlockManager& blocks() const;
    int num_waiting() const;
    int num_running() const;
    const DraftCounts& draft_counts() const;
    const PrefixCounts& prefix_counts() const;
    int64_t recomputed_tokens() const;
    void set_draft_source(DraftSource source);

private:
    std::vector<std::vector<int32_t>> reserve_drafts(std::span<const SeqId> decode, int spare_rows);
    bool can_admit(std::span<const int32_t> tokens) const;
    int admit(SeqId id, std::span<const int32_t> tokens);

    SchedulerConfig config_;
    BlockManager block_manager_;
    std::deque<SeqId> waiting_queue_;
    std::vector<SeqId> running_list_;
    std::vector<Request> finished_list_;
    std::unordered_map<SeqId, Request> requests_;
    bool pending_step_ = false;
    Step pending_step_obj_;
    std::unordered_map<SeqId, int> prefill_progress_;
    std::vector<SeqId> pending_sampled_seqs_;
    std::vector<std::vector<int32_t>> pending_drafts_;
    std::unordered_map<SeqId, int> draft_limit_;
    DraftCounts draft_counts_;
    DraftSource draft_source_;
    PrefixCounts prefix_counts_;
    size_t pending_decodes_ = 0;
};

}  // namespace engine
