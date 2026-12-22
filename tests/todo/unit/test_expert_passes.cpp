#include <gtest/gtest.h>

#include <algorithm>
#include <cstdint>
#include <list>
#include <random>
#include <set>
#include <stdexcept>
#include <vector>

#include "engine/model/expert_passes.h"
#include "engine/model/expert_plan.h"

using engine::ExpertPass;
using engine::ExpertPlan;
using engine::plan_expert_passes;
using engine::plan_experts;

namespace {

using Ints = std::vector<int32_t>;
using Passes = std::vector<ExpertPass>;

ExpertPlan needing(const Ints& experts, int64_t total) {
    return plan_experts(experts, 1, total);
}

Ints routed(int tokens, int per_token, int experts, uint32_t seed) {
    std::mt19937 rng(seed);
    Ints ids;
    for (int t = 0; t < tokens; ++t) {
        std::set<int32_t> chosen;
        while (int(chosen.size()) < per_token) {
            const uint32_t a = rng() % uint32_t(experts), b = rng() % uint32_t(experts);
            chosen.insert(int32_t(std::min(a, b)));
        }
        ids.insert(ids.end(), chosen.begin(), chosen.end());
    }
    return ids;
}

int check(const ExpertPlan& plan, Ints cache) {
    const Ints before = cache;
    const auto needed = [&](int32_t e) {
        return e >= 0 && plan.begin[size_t(e) + 1] > plan.begin[size_t(e)];
    };
    std::set<int32_t> ran, loaded;
    for (const ExpertPass& pass : plan_expert_passes(plan, cache)) {
        EXPECT_FALSE(pass.runs.empty()) << "a pass that runs nothing";
        std::set<int32_t> slots;
        for (const auto& [expert, slot] : pass.loads) {
            EXPECT_TRUE(needed(expert)) << "loaded expert " << expert << " for nobody";
            EXPECT_TRUE(loaded.insert(expert).second) << "loaded expert " << expert << " twice";
            EXPECT_EQ(std::ranges::count(before, expert), 0) << expert << " was in the cache";
            EXPECT_TRUE(slots.insert(slot).second) << "slot " << slot << " loaded twice in a pass";
            const int32_t old = cache.at(size_t(slot));
            EXPECT_TRUE(!needed(old) || ran.contains(old)) << "expert " << old << " never ran";
            cache[size_t(slot)] = expert;
        }
        for (const auto& [expert, slot] : pass.runs) {
            EXPECT_EQ(cache.at(size_t(slot)), expert) << "slot " << slot << " holds another expert";
            EXPECT_TRUE(ran.insert(expert).second) << "expert " << expert << " ran twice";
        }
    }
    for (int32_t e = 0; e + 1 < int32_t(plan.begin.size()); ++e)
        EXPECT_EQ(ran.contains(e), needed(e)) << "expert " << e;
    return int(loaded.size());
}

int loads_token_by_token(const Ints& ids, size_t slots) {
    std::list<int32_t> recent;
    int loads = 0;
    for (const int32_t e : ids) {
        const auto it = std::ranges::find(recent, e);
        if (it != recent.end())
            recent.erase(it);
        else
            ++loads;
        recent.push_front(e);
        if (recent.size() > slots) recent.pop_back();
    }
    return loads;
}

}  // namespace

TEST(ExpertPasses, CachedExpertsRunFirstThenTheOthersAreLoaded) {
    EXPECT_EQ(
        plan_expert_passes(needing({5, 1, 3, 1, 7, 0}, 8), Ints{7, 2, 1}),
        (Passes{{{}, {{1, 2}, {7, 0}}}, {{{0, 1}, {3, 0}, {5, 2}}, {{0, 1}, {3, 0}, {5, 2}}}}));
}

TEST(ExpertPasses, EmptySlotsAreFilledBeforeAnythingIsThrownOut) {
    EXPECT_EQ(plan_expert_passes(needing({4, 6, 0, 2}, 8), Ints{4, 3, -1, 5, -1}),
              (Passes{{{}, {{4, 0}}}, {{{0, 2}, {2, 4}, {6, 1}}, {{0, 2}, {2, 4}, {6, 1}}}}));
}

TEST(ExpertPasses, SeveralPassesWhenTheCacheIsSmall) {
    EXPECT_EQ(plan_expert_passes(needing({0, 1, 2, 3, 4}, 6), Ints{-1, 5}),
              (Passes{{{{0, 0}, {1, 1}}, {{0, 0}, {1, 1}}},
                      {{{2, 0}, {3, 1}}, {{2, 0}, {3, 1}}},
                      {{{4, 0}}, {{4, 0}}}}));
    EXPECT_EQ(plan_expert_passes(needing({0, 1, 2, 3, 4}, 6), Ints{0, 5, -1}),
              (Passes{{{}, {{0, 0}}},
                      {{{1, 2}, {2, 1}, {3, 0}}, {{1, 2}, {2, 1}, {3, 0}}},
                      {{{4, 0}}, {{4, 0}}}}));
    EXPECT_EQ(plan_expert_passes(needing({2, 0}, 3), Ints{1}),
              (Passes{{{{0, 0}}, {{0, 0}}}, {{{2, 0}}, {{2, 0}}}}));
}

TEST(ExpertPasses, NothingToLoad) {
    EXPECT_EQ(plan_expert_passes(needing({3, 1}, 4), Ints{0, 1, 2, 3}),
              (Passes{{{}, {{1, 1}, {3, 3}}}}));
    EXPECT_TRUE(plan_expert_passes(needing({}, 4), Ints{0, -1}).empty());
    EXPECT_TRUE(plan_expert_passes(needing({}, 4), Ints{}).empty());
}

TEST(ExpertPasses, RejectsBadArguments) {
    const ExpertPlan plan = needing({0, 2}, 3);
    EXPECT_THROW(plan_expert_passes(ExpertPlan{}, Ints{-1}), std::invalid_argument);
    EXPECT_THROW(plan_expert_passes(plan, Ints{}), std::invalid_argument);
    EXPECT_THROW(plan_expert_passes(plan, Ints{-2}), std::invalid_argument);
    EXPECT_THROW(plan_expert_passes(plan, Ints{3}), std::invalid_argument);
    EXPECT_THROW(plan_expert_passes(plan, Ints{1, -1, 1}), std::invalid_argument);
}

TEST(ExpertPasses, EveryRuleHoldsOnRandomChunks) {
    std::mt19937 rng(17);
    for (int round = 0; round < 400; ++round) {
        const int experts = 1 + int(rng() % 40);
        const int per_token = 1 + int(rng() % uint32_t(std::min(experts, 6)));
        const int tokens = int(rng() % 20);
        const uint32_t seed = rng();
        const ExpertPlan plan =
            plan_experts(routed(tokens, per_token, experts, seed), per_token, experts);
        Ints cache(size_t(experts), -1);
        for (int32_t e = 0; e < experts; ++e)
            if (rng() % 3 != 0) cache[size_t(e)] = e;
        std::ranges::shuffle(cache, rng);
        cache.resize(1 + rng() % uint32_t(experts));
        check(plan, cache);
    }
}

TEST(ExpertPasses, AChunkReadsFarLessThanItsTokensOneByOne) {
    constexpr int kExperts = 384, kPerToken = 6;
    const Ints ids = routed(512, kPerToken, kExperts, 23);
    const ExpertPlan plan = plan_experts(ids, kPerToken, kExperts);
    const int needed = int(std::set<int32_t>(ids.begin(), ids.end()).size());
    const int chunked = check(plan, Ints(32, -1));
    EXPECT_EQ(chunked, needed);
    EXPECT_GT(loads_token_by_token(ids, 32), 5 * chunked);
}
