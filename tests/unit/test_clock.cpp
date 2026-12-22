#include <gtest/gtest.h>
#include <time.h>

#include <chrono>
#include <type_traits>

#include "engine/core/clock.h"

using engine::Clock;

static_assert(Clock::is_steady);
static_assert(std::is_same_v<decltype(Clock::now()), std::chrono::time_point<Clock>>);
static_assert(std::is_same_v<Clock::duration, std::chrono::duration<Clock::rep, Clock::period>>);

TEST(Clock, ReadsTheRawMonotonicClock) {
    timespec ts{};
    const Clock::time_point before = Clock::now();
    clock_gettime(CLOCK_MONOTONIC_RAW, &ts);
    const Clock::time_point after = Clock::now();
    const Clock::time_point raw(std::chrono::seconds(ts.tv_sec) +
                                std::chrono::nanoseconds(ts.tv_nsec));
    EXPECT_LE(before, raw);
    EXPECT_LE(raw, after);
}
