#pragma once

#include "engine/core/stream.h"
#include "engine/core/tensor.h"

namespace engine::naive {

void broadcast_row(const Tensor& out, const Tensor& row, Stream stream);

}  // namespace engine::naive
