#pragma once

#include <cstdint>
#include <span>
#include <vector>

#include "engine/model/expert_plan.h"

namespace engine {

struct ExpertLoad {
    int32_t expert = 0;
    int32_t slot = 0;

    bool operator==(const ExpertLoad&) const = default;
};

struct ExpertPass {
    std::vector<ExpertLoad> loads{};
    std::vector<ExpertLoad> runs{};

    bool operator==(const ExpertPass&) const = default;
};

std::vector<ExpertPass> plan_expert_passes(const ExpertPlan& plan,
                                           std::span<const int32_t> slot_expert);

}  // namespace engine
