#include <gtest/gtest.h>

#include <stdexcept>
#include <vector>

#include "engine/model/expert_plan.h"

using engine::plan_experts;
using Ids = std::vector<int32_t>;

TEST(ExpertPlan, GroupsTheRowsOfEachExpertInTokenOrder) {
    const auto plan = plan_experts(Ids{3, 0, 0, 1, 3, 1}, 2, 5);
    EXPECT_EQ(plan.rows, (Ids{0, 1, 1, 2, 0, 2}));
    EXPECT_EQ(plan.begin, (std::vector<int64_t>{0, 2, 4, 4, 6, 6}));
    EXPECT_EQ(plan.slots, (Ids{4, 0, 1, 2, 5, 3}));
}

TEST(ExpertPlan, EverySlotHoldsTheRowOfItsToken) {
    Ids ids;
    for (int t = 0; t < 57; ++t)
        for (int j = 0; j < 8; ++j) ids.push_back((t * 13 + j * 7) % 64);
    const auto plan = plan_experts(ids, 8, 64);
    std::vector<int> seen(ids.size(), 0);
    for (size_t i = 0; i < ids.size(); ++i) {
        const auto slot = plan.slots[i];
        ++seen[size_t(slot)];
        EXPECT_EQ(plan.rows[size_t(slot)], int32_t(i / 8));
        EXPECT_GE(slot, plan.begin[size_t(ids[i])]);
        EXPECT_LT(slot, plan.begin[size_t(ids[i]) + 1]);
    }
    EXPECT_EQ(seen, std::vector<int>(ids.size(), 1));
}

TEST(ExpertPlan, NoTokensIsAnEmptyPlan) {
    const auto plan = plan_experts({}, 2, 3);
    EXPECT_TRUE(plan.rows.empty());
    EXPECT_EQ(plan.begin, (std::vector<int64_t>{0, 0, 0, 0}));
}

TEST(ExpertPlan, RejectsBadIds) {
    EXPECT_THROW(plan_experts(Ids{0, 1, 2}, 2, 3), std::invalid_argument);
    EXPECT_THROW(plan_experts(Ids{0, 1}, 0, 3), std::invalid_argument);
    EXPECT_THROW(plan_experts(Ids{0, 3}, 2, 3), std::runtime_error);
    EXPECT_THROW(plan_experts(Ids{-1, 0}, 2, 3), std::runtime_error);
}
