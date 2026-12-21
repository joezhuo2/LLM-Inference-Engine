#include <gtest/gtest.h>
#include <time.h>

#include <chrono>

#include "engine/core/clock.h"

using engine::Clock;

static_assert(std::chrono::is_clock_v<Clock>);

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
