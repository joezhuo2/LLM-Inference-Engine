#pragma once

#include <cstdint>
#include <span>
#include <vector>

#include "engine/sampling/sample.h"
#include "engine/sched/scheduler.h"

namespace engine {

inline constexpr int64_t kSplitAttentionBlocks = 256;
inline constexpr int64_t kGroupedAttentionRatio = 12;

struct PagedBatch {
    bool prefill = false;
    int64_t num_seqs = 0;
    int64_t max_blocks = 0;
    std::vector<int32_t> token_ids{};
    std::vector<int32_t> positions{};
    std::vector<int32_t> slot_mapping{};
    std::vector<int32_t> context_lens{};
    std::vector<int32_t> logit_rows{};
    std::vector<int32_t> block_tables{};
    std::vector<int32_t> chunk_starts{};
    std::vector<int32_t> cached_lens{};

    int64_t num_tokens() const { return int64_t(token_ids.size()); }
    int64_t num_chunks() const { return int64_t(cached_lens.size()); }
    int64_t decode_rows() const {
        return chunk_starts.empty() ? num_tokens() : chunk_starts.front();
    }
    int64_t longest_context() const;
    int64_t longest_decode_context() const;
};

PagedBatch build_paged_batch(const Step& step, const Scheduler& scheduler, int max_blocks);

PagedBatch build_chunked_batch(const ChunkedStep& step, const Scheduler& scheduler, int max_blocks);

PagedBatch pad_decode_batch(const PagedBatch& batch, int64_t rows);

int64_t attention_splits(int64_t rows, int64_t heads, int64_t longest_context);

bool use_grouped_attention(std::span<const int32_t> context_lens);

std::vector<SampleRow> sample_rows(std::span<const SeqId> seqs, const Scheduler& scheduler,
                                   std::span<const std::vector<int32_t>> drafts = {});

}  // namespace engine
