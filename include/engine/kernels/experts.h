#pragma once

#include "engine/core/stream.h"
#include "engine/core/tensor.h"

namespace engine {

void route_topk(const Tensor& ids, const Tensor& weights, const Tensor& logits, Stream stream);

void gather_rows(const Tensor& out, const Tensor& x, const Tensor& rows, Stream stream);

void combine_experts(const Tensor& out, const Tensor& expert_out, const Tensor& slots,
                     const Tensor& weights, Stream stream);

}  // namespace engine
