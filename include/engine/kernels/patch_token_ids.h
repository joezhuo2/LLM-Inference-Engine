#pragma once

#include "engine/core/stream.h"
#include "engine/core/tensor.h"

namespace engine {

void patch_token_ids(const Tensor& ids, const Tensor& sampled, const Tensor& source_rows,
                     Stream stream);

}  // namespace engine
