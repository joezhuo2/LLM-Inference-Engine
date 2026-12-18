#pragma once

#include <string>
#include <string_view>

#include "engine/server/serving_loop.h"

namespace engine::server {

inline constexpr const char* kPrometheusType = "text/plain; version=0.0.4; charset=utf-8";

bool wants_prometheus(std::string_view accept);
std::string prometheus_text(const MetricsSnapshot& m);

}  // namespace engine::server
