#include "engine/sched/scheduler.h"

#include <algorithm>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "engine/kv/block_manager.h"
#include "engine/sched/request.h"
#include "engine/sched/speculative.h"

namespace engine {

namespace {

std::vector<int32_t> tokens_of(const Request& request) {
    std::vector<int32_t> tokens = request.prompt;
    tokens.insert(tokens.end(), request.output.begin(), request.output.end());
    return tokens;
}

}  // namespace

Scheduler::Scheduler(const SchedulerConfig& config)
    : config_(config), block_manager_(config.num_blocks, config.block_size) {
    if (config.max_batch < 1) {
        throw std::invalid_argument("[SchedulerConfig] max_batch must be >= 1");
    }

    if (config.max_context < 1) {
        throw std::invalid_argument("[SchedulerConfig] max_context must be >= 1");
    }

    if (config.max_draft < 0 || config.max_ngram < 1) {
        throw std::invalid_argument("[SchedulerConfig] max_draft must be >= 0 and max_ngram >= 1");
    }

    if (config.max_prefill_tokens < config.max_context) {
        throw std::invalid_argument("[SchedulerConfig] max_prefill_tokens must be >= max_context");
    }

    int req_blocks = (config.max_context + config.block_size - 1) / config.block_size;

    if (config.num_blocks - 1 < req_blocks) {
        throw std::invalid_argument(
            "[SchedulerConfig] num_blocks - 1 must be >= ceil(max_context / block_size)");
    }

    if (config.watermark_blocks != 0 || config.reserve_output) {
        throw std::logic_error("unimplemented: admission under memory pressure");
    }
}

void Scheduler::submit(Request request) {
    validate(request, config_.max_context);

    if (requests_.count(request.id)) {
        throw std::invalid_argument("[Scheduler] request id already held");
    }

    request.state = RequestState::Waiting;
    request.preemptions = 0;
    request.arrived = Clock::now();

    request.first_token = Clock::time_point{};
    request.finished = Clock::time_point{};

    requests_[request.id] = request;
    waiting_queue_.push_back(request.id);
}

Step Scheduler::schedule() {
    if (pending_step_) {
        throw std::invalid_argument("[Scheduler] previous non-empty step has not been updated");
    }

    std::vector<SeqId> admitted_seqs;
    std::vector<int> admitted_cached;
    int tokens_admitted = 0;

    while (!waiting_queue_.empty() &&
           running_list_.size() + admitted_seqs.size() < size_t(config_.max_batch)) {
        SeqId front_id = waiting_queue_.front();
        const std::vector<int32_t> tokens = tokens_of(requests_.at(front_id));
        const int req_length = int(tokens.size());
        const int cached = config_.prefix_cache ? block_manager_.match_prefix(tokens) : 0;

        if (!can_admit(tokens)) {
            break;
        }

        if (tokens_admitted + req_length - cached > config_.max_prefill_tokens) {
            break;
        }

        waiting_queue_.pop_front();
        admitted_cached.push_back(admit(front_id, tokens));
        admitted_seqs.push_back(front_id);
        tokens_admitted += req_length - cached;
    }

    if (!admitted_seqs.empty()) {
        running_list_.insert(running_list_.end(), admitted_seqs.begin(), admitted_seqs.end());
        Step step{true, admitted_seqs, {}, admitted_cached};
        pending_step_ = true;
        pending_step_obj_ = step;
        pending_sampled_seqs_ = admitted_seqs;
        pending_decodes_ = 0;
        return step;
    }

    if (running_list_.empty()) {
        return Step{};
    }

    std::vector<SeqId> decode_seqs;
    size_t idx = 0;

    while (idx < running_list_.size()) {
        SeqId s = running_list_[idx];
        std::vector<SeqId> preempted_this_step_for_s;

        while (!block_manager_.can_append(s)) {
            if (running_list_.empty()) {
                break;
            }

            SeqId victim = running_list_.back();
            running_list_.pop_back();

            block_manager_.free(victim);
            prefill_progress_.erase(victim);
            Request& v_req = requests_.at(victim);
            v_req.preemptions++;
            v_req.state = RequestState::Waiting;
            preempted_this_step_for_s.push_back(victim);

            if (victim == s) {
                break;
            }
        }

        for (SeqId v : preempted_this_step_for_s) {
            waiting_queue_.push_front(v);
        }

        bool s_preempted = false;
        for (SeqId v : preempted_this_step_for_s) {
            if (v == s) {
                s_preempted = true;
                break;
            }
        }

        if (!s_preempted) {
            block_manager_.append_slot(s);
            decode_seqs.push_back(s);
            idx++;
        }
    }

    Step step{false, decode_seqs, {}};
    step.drafts = reserve_drafts(decode_seqs, config_.max_batch - int(decode_seqs.size()));
    pending_step_ = true;
    pending_step_obj_ = step;
    pending_sampled_seqs_ = decode_seqs;
    pending_drafts_ = step.drafts;
    pending_decodes_ = decode_seqs.size();
    return step;
}

bool Scheduler::can_admit(std::span<const int32_t> tokens) const {
    return config_.prefix_cache ? block_manager_.can_allocate_tokens(tokens)
                                : block_manager_.can_allocate(int(tokens.size()));
}

int Scheduler::admit(SeqId id, std::span<const int32_t> tokens) {
    int cached = 0;
    if (config_.prefix_cache) {
        cached = block_manager_.allocate_tokens(id, tokens);
    } else {
        block_manager_.allocate(id, int(tokens.size()));
    }
    prefix_counts_.prefill += int64_t(tokens.size());
    prefix_counts_.cached += cached;
    requests_.at(id).state = RequestState::Running;
    return cached;
}

std::vector<std::vector<int32_t>> Scheduler::reserve_drafts(std::span<const SeqId> decode,
                                                            int spare_rows) {
    if (config_.max_draft < 1) {
        return {};
    }

    std::vector<std::vector<int32_t>> drafts(decode.size());

    for (size_t i = 0; i < decode.size() && spare_rows > 0; ++i) {
        const SeqId s = decode[i];
        const Request& req = requests_.at(s);

        const int left = req.max_new_tokens - int(req.output.size()) - 1;
        const int limit = config_.adaptive_draft
                              ? draft_limit_.try_emplace(s, config_.max_draft).first->second
                              : config_.max_draft;
        const int want = std::min({limit, spare_rows, left});
        if (want < 1) {
            continue;
        }

        const std::vector<int32_t> context = tokens_of(req);
        std::vector<int32_t> draft = draft_source_
                                         ? draft_source_(s, context, want)
                                         : propose_prompt_lookup(context, config_.max_ngram, want);
        if (draft.size() > size_t(want)) {
            draft.resize(size_t(want));
        }

        size_t kept = 0;
        while (kept < draft.size() && block_manager_.can_append(s)) {
            block_manager_.append_slot(s);
            ++kept;
        }
        draft.resize(kept);

        spare_rows -= int(kept);
        drafts[i] = std::move(draft);
    }

    return drafts;
}

ChunkedStep Scheduler::schedule_chunked(int token_budget) {
    if (token_budget < config_.max_batch) {
        throw std::invalid_argument("[Scheduler] token_budget must be >= max_batch");
    }

    if (pending_step_) {
        throw std::invalid_argument("[Scheduler] previous step has not been updated");
    }

    std::vector<SeqId> decode_seqs;
    std::vector<PrefillChunk> prefill_chunks;
    std::vector<SeqId> sampled_seqs;

    int budget_remaining = token_budget;

    size_t idx = 0;
    while (idx < running_list_.size()) {
        SeqId s = running_list_[idx];

        if (prefill_progress_.count(s)) {
            idx++;
            continue;
        }

        std::vector<SeqId> preempted_this_step;
        while (!block_manager_.can_append(s)) {
            if (running_list_.empty()) {
                break;
            }

            SeqId victim = running_list_.back();
            running_list_.pop_back();

            block_manager_.free(victim);
            prefill_progress_.erase(victim);
            Request& v_req = requests_.at(victim);
            v_req.preemptions++;
            v_req.state = RequestState::Waiting;

            preempted_this_step.push_back(victim);

            if (victim == s) {
                break;
            }
        }

        for (SeqId v : preempted_this_step) {
            waiting_queue_.push_front(v);
        }

        if (std::find(preempted_this_step.begin(), preempted_this_step.end(), s) ==
            preempted_this_step.end()) {
            block_manager_.append_slot(s);
            decode_seqs.push_back(s);
            sampled_seqs.push_back(s);
            budget_remaining--;
            idx++;
        }
    }

    for (auto it = running_list_.rbegin(); it != running_list_.rend(); ++it) {
        SeqId s = *it;
        auto progress = prefill_progress_.find(s);

        if (progress != prefill_progress_.end() && budget_remaining > 0) {
            int total = static_cast<int>(requests_.at(s).length());
            int cur_progress = progress->second;
            int chunk_size = std::min(budget_remaining, total - cur_progress);

            prefill_chunks.push_back(PrefillChunk{s, cur_progress, chunk_size});
            budget_remaining -= chunk_size;

            if (cur_progress + chunk_size == total) {
                prefill_progress_.erase(progress);
                sampled_seqs.push_back(s);
            } else {
                progress->second += chunk_size;
            }

            break;
        }
    }

    while (!waiting_queue_.empty() &&
           running_list_.size() < static_cast<size_t>(config_.max_batch) && budget_remaining > 0) {
        SeqId front_id = waiting_queue_.front();
        const std::vector<int32_t> tokens = tokens_of(requests_.at(front_id));
        const int req_length = int(tokens.size());

        if (!can_admit(tokens)) {
            break;
        }

        waiting_queue_.pop_front();
        const int cached = admit(front_id, tokens);
        running_list_.push_back(front_id);

        int chunk_size = std::min(budget_remaining, req_length - cached);
        prefill_chunks.push_back(PrefillChunk{front_id, cached, chunk_size});
        budget_remaining -= chunk_size;

        if (cached + chunk_size == req_length) {
            sampled_seqs.push_back(front_id);
        } else {
            prefill_progress_[front_id] = cached + chunk_size;
            break;
        }
    }

    ChunkedStep step{decode_seqs, prefill_chunks, sampled_seqs, {}};

    if (decode_seqs.empty() && prefill_chunks.empty()) {
        return step;
    }

    const int spare_rows = std::min(budget_remaining, config_.max_batch - int(sampled_seqs.size()));
    step.drafts = reserve_drafts(decode_seqs, spare_rows);

    pending_step_ = true;
    pending_sampled_seqs_ = sampled_seqs;
    pending_drafts_ = step.drafts;
    pending_decodes_ = decode_seqs.size();
    return step;
}

/*
TODO(JOE): plan the next decode step while the last one still runs (Scheduler::schedule_ahead)

Purpose. Issue #122. Between two steps the GPU waits for the host: it reads the sampled tokens, updates the scheduler, plans, builds the batch and uploads it, about 0.8 ms of a 7.8 ms token at batch 1. None of that needs to wait except for one thing, the tokens themselves. Every running sequence will almost certainly decode again, one position further, so the step after the pending one can be planned, built and queued while the pending one runs. The one unknown, which token each row feeds, never has to reach the host in time: it is already on the GPU, in the output of the sampler, and patch_token_ids (src/kernels/patch_token_ids.cu) copies it into the next input.

Interface. Declared in include/engine/sched/scheduler.h. AheadStep schedule_ahead() is called while a step is pending and returns the decode step that follows it. seqs are its rows. source_rows has one entry per row: the row of the pending step whose sampled token this row feeds, or -1 when the host already knows the token. Rows of the pending step are counted the way update takes their tokens: Step::seqs, ChunkedStep::sampled, or AheadStep::seqs. After it there are two steps pending. update(tokens) always completes the older one, and the ahead step is then the pending step: the next calls are update for it, or schedule_ahead again.

The rows. All running sequences, in running order, except the ones the pending step will finish whatever it samples because that token is their max_new_tokens-th. Each row takes its slot (append_slot) during the call. A running sequence that has no row in the pending step gets a row too: this happens when the pending step is a prefill step of schedule().

When it declines. It returns an empty step and changes nothing when: the config drafts (max_draft above 0), since the number of accepted tokens is not known; a sequence is still in the middle of a chunked prefill after the pending step; the request at the front of the queue could be admitted right now (the running count is below max_batch and its blocks are free, by the same rules schedule uses), because an admission goes first; no row would be left; or the rows need more new blocks than are free, because a preemption needs the truth about who has finished. The caller then finishes the pending step and calls schedule or schedule_chunked as today.

The row nobody needs. When update finds that a sequence sampled the end token, that sequence is finished like always: its blocks are free, take_finished returns it, and it leaves the running list. If the ahead step already has a row for it, the row stays in the step, since the GPU may be running it. update for the ahead step still takes one token per row, that row included, and ignores the token of such a row: no request changes. schedule_ahead gives it no further row, but it still counts when rows are numbered for source_rows. Freeing the blocks before the GPU has written that last slot is safe, because every step that could reuse them is queued behind it on the same stream.

Cancelling. cancel still throws while a step that schedule or schedule_chunked returned is pending, or while two steps are. When the only pending step is an ahead step it is allowed, and a row of the cancelled request becomes a row nobody needs. After either ending the id may be submitted again, and the old row's token must not reach the new request.

Errors. schedule_ahead throws std::invalid_argument when no step is pending or when two are. schedule and schedule_chunked keep throwing while any step is pending. update keeps checking the number of tokens, now against the step it completes.

Edge cases. A sequence admitted by the pending step whose first token comes from it (max_new_tokens 1: no row). Every row of the pending step ending by length. A row that ends by the end token in the pending step while its ahead row is the only one: the ahead step then has nothing but a row nobody needs, and the scheduler has no work left but still a step pending. A sequence whose next slot starts a new block, with exactly enough free blocks and with one too few. A prefix cache: what update publishes does not change.

What to compare against. The tests run every step on a fake KV cache, the ahead steps with only what a GPU would have (the tables as they were when the step was planned, and the previous step's tokens), and compare the output of every request with the request run alone.

What is not here. Building a PagedBatch for an ahead step (positions come from the block manager's length, one more than the request's), a serve_step that keeps two steps in flight, reading the tokens back with an event instead of a full synchronize, and the CUDA Graph path: Part B, once the tests pass. So is measuring the gap before and after with the NVTX ranges. Drafts and mixed prefill in an ahead step are left out on purpose.

Tests that prove it. tests/todo/unit/test_schedule_ahead.cpp (target todo_unit_tests, label todo_joe), ScheduleAhead.*, checked against a throwaway implementation and mutants of it. Run them with ctest --preset debug -L todo_joe -R ScheduleAhead. When all pass, move the file to tests/unit/ and add it to unit_tests.
*/
AheadStep Scheduler::schedule_ahead() {
    throw std::logic_error("unimplemented: Scheduler::schedule_ahead");
}

void Scheduler::update(std::span<const int32_t> tokens) {
    if (!pending_step_) {
        throw std::invalid_argument("[Scheduler] no pending step");
    }

    size_t expected = pending_sampled_seqs_.size();
    for (const std::vector<int32_t>& draft : pending_drafts_) {
        expected += draft.size();
    }

    if (tokens.size() != expected) {
        throw std::invalid_argument(
            "[Scheduler] tokens size does not match the rows sampled by the pending step");
    }

    size_t row = 0;
    for (size_t i = 0; i < pending_sampled_seqs_.size(); ++i) {
        SeqId s_id = pending_sampled_seqs_[i];

        auto it = requests_.find(s_id);
        if (it == requests_.end()) {
            throw std::invalid_argument("[Scheduler] sequence id not found");
        }

        const std::span<const int32_t> draft = i < pending_drafts_.size()
                                                   ? std::span<const int32_t>(pending_drafts_[i])
                                                   : std::span<const int32_t>();
        const std::span<const int32_t> sampled = tokens.subspan(row, draft.size() + 1);
        row += sampled.size();

        const int agreed = count_accepted(draft, sampled);

        Request& req = it->second;
        bool finished = false;
        int emitted = 0;

        while (emitted <= agreed && !finished) {
            const int32_t token_val = sampled[size_t(emitted)];
            req.output.push_back(token_val);
            ++emitted;

            if (req.output.size() == 1 && req.first_token == Clock::time_point{}) {
                req.first_token = Clock::now();
            }

            finished = (!req.ignore_eos && config_.eos_id != -1 && token_val == config_.eos_id) ||
                       (req.output.size() >= size_t(req.max_new_tokens));
        }

        draft_counts_.proposed += int64_t(draft.size());
        draft_counts_.accepted += emitted - 1;

        if (config_.adaptive_draft && !draft.empty()) {
            int& limit = draft_limit_[s_id];
            limit = size_t(agreed) == draft.size() ? std::min(config_.max_draft, limit * 2)
                                                   : std::max(1, limit / 2);
        }

        if (!finished && size_t(agreed) < draft.size()) {
            const int wasted = int(draft.size()) - agreed;
            block_manager_.truncate(s_id, block_manager_.length(s_id) - wasted);
        }

        const int written = int(req.length()) - 1;
        const int block = config_.block_size;
        if (config_.prefix_cache &&
            (i >= pending_decodes_ || written / block > (written - emitted) / block)) {
            const std::vector<int32_t> tokens = tokens_of(req);
            block_manager_.publish(s_id, std::span(tokens).first(size_t(written)));
        }

        if (finished) {
            block_manager_.free(s_id);
            prefill_progress_.erase(s_id);
            draft_limit_.erase(s_id);
            req.state = RequestState::Finished;
            req.finished = Clock::now();

            auto r_it = std::find(running_list_.begin(), running_list_.end(), s_id);
            if (r_it != running_list_.end()) {
                running_list_.erase(r_it);
            }

            finished_list_.push_back(req);
        }
    }

    pending_step_ = false;
    pending_step_obj_ = Step{};
    pending_sampled_seqs_.clear();
    pending_drafts_.clear();
}

std::vector<Request> Scheduler::take_finished() {
    std::vector<Request> res = std::move(finished_list_);
    finished_list_.clear();

    for (const auto& req : res) {
        requests_.erase(req.id);
    }

    return res;
}

const Request& Scheduler::request(SeqId id) const {
    auto it = requests_.find(id);

    if (it == requests_.end()) {
        throw std::invalid_argument("[Scheduler] request id not held");
    }

    return it->second;
}

const BlockManager& Scheduler::blocks() const {
    return block_manager_;
}

int Scheduler::num_waiting() const {
    return static_cast<int>(waiting_queue_.size());
}

int Scheduler::num_running() const {
    return static_cast<int>(running_list_.size());
}

void Scheduler::set_draft_source(DraftSource source) {
    draft_source_ = std::move(source);
}

const DraftCounts& Scheduler::draft_counts() const {
    return draft_counts_;
}

const PrefixCounts& Scheduler::prefix_counts() const {
    return prefix_counts_;
}

/*
TODO(JOE): admission under memory pressure (SchedulerConfig::watermark_blocks, SchedulerConfig::reserve_output, Scheduler::recomputed_tokens)

Purpose. Issue #125. A request is admitted as soon as its prompt fits in the free blocks, even if that takes the last one. The running sequences then need a new block every block_size tokens, find none, and the newest is preempted: its blocks are freed, it goes back to the front of the queue, and it is admitted again as soon as it fits, which is often one step later. Every round trip runs its prompt and everything it generated through the model again. Two admission rules, each off by default, hold requests back before that happens, and one counter shows what the preemptions cost.

Interface. Declared in include/engine/sched/scheduler.h. Two new fields of SchedulerConfig, watermark_blocks (0 turns the rule off) and reserve_output (false turns it off), and one method, int64_t recomputed_tokens() const. The constructor throws unimplemented while either rule is asked for, and so does the method; with both off nothing changes. The rules apply to every admission: new requests and preempted ones, in schedule() and in schedule_chunked().

The watermark. The request at the front of the queue is admitted only if at least watermark_blocks blocks are still free after its own have been allocated, counted the way BlockManager::num_free counts (blocks that only the prefix cache still holds are free). In schedule_chunked the running sequences have already taken their slots for the step when the rule is checked. The rule is ignored when no sequence is running and none was admitted earlier in the same call, because otherwise a request larger than the pool minus the watermark would wait forever.

The reservation. A sequence with a prompt of P tokens and max_new_tokens M never holds more than P + M - 1 slots, since the last token it produces is never fed back. With reserve_output the front request is admitted only if the blocks for that many slots, each sequence rounded up to whole blocks, summed over the running sequences and the request itself, fit in the num_blocks - 1 usable blocks. What a sequence has generated so far does not change its share. Blocks shared through the prefix cache are counted once per sequence, which only makes the rule stricter. With this rule on nothing is ever preempted, with drafts too, because a draft never goes past max_new_tokens.

Both rules. When both are on a request must pass both. The limits that exist today (max_batch, max_prefill_tokens, the token budget, room for the prompt) still apply. The queue stays first in, first out: when the front request has to wait, nothing behind it is admitted, even if it would fit.

The counter. recomputed_tokens() is the number of positions whose keys and values had been in the cache before a preemption and were computed again, summed since construction. It grows when a preempted request is admitted again, by what the preemption threw away minus the tokens the prefix cache returns at that admission, and never by less than 0. What was thrown away is the positions already run: all but the newest token for a sequence that was decoding, and only the chunks already scheduled for one that was still in prefill. A request preempted twice counts twice. With the rules off it must already work, since the comparison before and after needs it.

Errors. The constructor throws std::invalid_argument when watermark_blocks is negative. Any other value is accepted, also one above the size of the pool: requests then run one at a time.

Edge cases. Leaving exactly watermark_blocks blocks free is enough; one fewer is not. P + M - 1 that is an exact multiple of the block size, and one more. A request admitted alone although it breaks the watermark, and the next one that must not follow it in the same call. A preempted request at the front that no longer passes the watermark although it did the first time, because it has grown. A victim that was in the middle of a chunked prefill. A cancelled request.

What to compare against. Without preemption every request costs P + G - 1 rows of the model, where G is the number of tokens it generated. Everything a run spends beyond that is recomputed_tokens(), so the tests add up the rows of every step and compare. The output of every request must not depend on the rules.

What is not here. The flags on engine bench and serve, a flag for a small pool to force the pressure, the counter in the summaries and in /metrics, and the goodput and p99 comparison: Part A, once the tests pass. Choosing another victim than the newest sequence, and swapping blocks to host memory instead of recomputing them, are different policies.

Tests that prove it. tests/todo/unit/test_admission.cpp (target todo_unit_tests, label todo_joe), Admission.*, checked against a throwaway implementation and mutants of it. Run them with ctest --preset debug -L todo_joe -R Admission. When all pass, move the file to tests/unit/ and add it to unit_tests.
*/
int64_t Scheduler::recomputed_tokens() const {
    throw std::logic_error("unimplemented: Scheduler::recomputed_tokens");
}

void Scheduler::cancel(SeqId id) {
    const std::string name = std::to_string(id);

    if (pending_step_) {
        throw std::invalid_argument("[Scheduler] cannot cancel request " + name +
                                    " while a step is pending");
    }

    auto it = requests_.find(id);
    if (it == requests_.end()) {
        throw std::invalid_argument("[Scheduler] request " + name + " not held");
    }

    if (it->second.state == RequestState::Finished) {
        throw std::invalid_argument("[Scheduler] request " + name + " already finished");
    }

    if (it->second.state == RequestState::Waiting) {
        waiting_queue_.erase(std::find(waiting_queue_.begin(), waiting_queue_.end(), id));
    } else {
        block_manager_.free(id);
        running_list_.erase(std::find(running_list_.begin(), running_list_.end(), id));
    }

    requests_.erase(it);
    prefill_progress_.erase(id);
    draft_limit_.erase(id);
}

}  // namespace engine
