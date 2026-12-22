#pragma once

#include "engine/core/stream.h"
#include "engine/core/tensor.h"
#include "engine/model/config.h"
#include "engine/model/weights.h"

namespace engine {

void normalize_qk(const Tensor& qkv, const LayerWeights& weights, const ModelConfig& config,
                  const Tensor& in, const Tensor& out, Stream stream);

}  // namespace engine
