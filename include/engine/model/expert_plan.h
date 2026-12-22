#pragma once

#include <cstdint>
#include <span>
#include <vector>

namespace engine {

struct ExpertPlan {
    std::vector<int32_t> rows;
    std::vector<int32_t> slots;
    std::vector<int64_t> begin;
};

ExpertPlan plan_experts(std::span<const int32_t> expert_ids, int64_t experts_per_token,
                        int64_t experts);

}  // namespace engine
