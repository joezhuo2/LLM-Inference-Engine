#pragma once

#include <cstdint>

#include "engine/core/stream.h"
#include "engine/core/tensor.h"

namespace engine {

void compress_kv(const Tensor& out, const Tensor& values, const Tensor& scores, Stream stream);

void index_scores(const Tensor& scores, const Tensor& q, const Tensor& head_weights,
                  const Tensor& keys, const Tensor& visible, Stream stream);

void top_blocks(const Tensor& blocks, const Tensor& scores, const Tensor& visible,
                int64_t block_size, Stream stream);

void top_rows(const Tensor& rows, const Tensor& scores, const Tensor& blocks, int64_t block_size,
              Stream stream);

void sparse_attention(const Tensor& out, const Tensor& q, const Tensor& window_kv,
                      const Tensor& positions, int64_t window, const Tensor& compressed_kv,
                      const Tensor& rows, const Tensor& sinks, Stream stream);

}  // namespace engine
