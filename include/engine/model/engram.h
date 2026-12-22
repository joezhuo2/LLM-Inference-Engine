#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

#include "engine/model/deepseek_config.h"

namespace engine {

std::vector<int64_t> engram_rows(const DeepseekConfig& config, int module,
                                 std::span<const int32_t> tokens, int64_t first);

void decode_iq4_nl(std::span<const std::byte> blocks, std::span<float> out);

void read_engram_rows(std::span<const std::byte> table, int64_t row_elements,
                      std::span<const int64_t> rows, std::span<float> out);

}  // namespace engine
