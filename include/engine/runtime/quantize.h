#pragma once

#include <cstdint>

#include "engine/core/stream.h"

namespace engine {

struct DeviceWeights;

void quantize_rows_fp8(const uint16_t* bf16, int64_t rows, int64_t cols, uint8_t* fp8,
                       float* row_scale);

void quantize_matrices(DeviceWeights& weights, Stream stream);

}  // namespace engine
