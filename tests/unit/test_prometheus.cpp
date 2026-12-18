#include <gtest/gtest.h>

#include <string>

#include "engine/server/prometheus.h"

using engine::server::Histogram;
using engine::server::MetricsSnapshot;
using engine::server::prometheus_text;
using engine::server::wants_prometheus;

TEST(Prometheus, HistogramBucketsAreCumulativeAndIncludeTheirBound) {
    MetricsSnapshot m{.ttft = Histogram{{0.1, 0.5}}, .tpot = Histogram{{0.01}}};
    for (const double v : {0.05, 0.1, 0.3, 2.0}) m.ttft.add(v);
    const std::string text = prometheus_text(m);
    const std::string expected =
        "# HELP llmie_time_to_first_token_seconds Time from receiving a request to its first "
        "token.\n"
        "# TYPE llmie_time_to_first_token_seconds histogram\n"
        "llmie_time_to_first_token_seconds_bucket{le=\"0.1\"} 2\n"
        "llmie_time_to_first_token_seconds_bucket{le=\"0.5\"} 3\n"
        "llmie_time_to_first_token_seconds_bucket{le=\"+Inf\"} 4\n"
        "llmie_time_to_first_token_seconds_sum 2.45\n"
        "llmie_time_to_first_token_seconds_count 4\n";
    EXPECT_NE(text.find(expected), std::string::npos) << text;
    EXPECT_NE(text.find("llmie_time_per_output_token_seconds_count 0\n"), std::string::npos);
}

TEST(Prometheus, LargeCountersKeepEveryDigit) {
    MetricsSnapshot m;
    m.counters.output_total = 123456789012;
    EXPECT_NE(prometheus_text(m).find("llmie_output_tokens_total 123456789012\n"),
              std::string::npos);
}

TEST(Prometheus, OnlyAScraperGetsTheTextFormat) {
    EXPECT_TRUE(wants_prometheus("text/plain;version=0.0.4;q=0.3,*/*;q=0.1"));
    EXPECT_TRUE(wants_prometheus("application/openmetrics-text;version=1.0.0"));
    EXPECT_FALSE(wants_prometheus("*/*"));
    EXPECT_FALSE(wants_prometheus(""));
    EXPECT_FALSE(wants_prometheus("text/html,application/xhtml+xml,*/*;q=0.8"));
}
