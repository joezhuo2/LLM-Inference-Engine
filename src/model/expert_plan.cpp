#include "engine/model/expert_plan.h"

#include <stdexcept>

namespace engine {

ExpertPlan plan_experts(std::span<const int32_t> expert_ids, int64_t experts_per_token,
                        int64_t experts) {
    if (experts_per_token < 1 || experts < 1 || int64_t(expert_ids.size()) % experts_per_token != 0)
        throw std::invalid_argument("plan_experts: expected experts_per_token ids for every row");
    ExpertPlan plan;
    plan.rows.resize(expert_ids.size());
    plan.slots.resize(expert_ids.size());
    plan.begin.assign(size_t(experts) + 1, 0);
    for (const int32_t e : expert_ids) {
        if (e < 0 || e >= experts)
            throw std::runtime_error("plan_experts: a token was routed to an unknown expert");
        ++plan.begin[size_t(e) + 1];
    }
    for (size_t e = 0; e < size_t(experts); ++e) plan.begin[e + 1] += plan.begin[e];
    std::vector<int64_t> next(plan.begin.begin(), plan.begin.end() - 1);
    for (size_t i = 0; i < expert_ids.size(); ++i) {
        const int64_t slot = next[size_t(expert_ids[i])]++;
        plan.rows[size_t(slot)] = int32_t(int64_t(i) / experts_per_token);
        plan.slots[i] = int32_t(slot);
    }
    return plan;
}

}  // namespace engine
