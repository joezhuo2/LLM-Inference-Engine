#pragma once

#include <cstdint>

#include "engine/core/stream.h"
#include "engine/core/tensor.h"
#include "engine/loader/gguf.h"

namespace engine {

struct QuantMatrix {
    const void* data = nullptr;
    GgmlType type = GgmlType::Q8_0;
    int64_t rows = 0;
    int64_t cols = 0;
};

void gemm_quant(const Tensor& y, const Tensor& x, const QuantMatrix& w, Stream stream);

}  // namespace engine
