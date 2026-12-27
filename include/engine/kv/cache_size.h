#pragma once

#include <cstddef>
#include <cstdint>
#include <map>
#include <string>

#include "engine/core/tensor.h"
#include "engine/model/config.h"

namespace engine {

constexpr int kKvBlockSize = 16;
constexpr double kKvCacheFraction = 0.9;

inline const std::map<std::string, DType> kStorageDtypes{{"bf16", DType::BF16},
                                                         {"fp8", DType::F8E4M3}};

int64_t kv_block_bytes(const ModelConfig& config, int block_size, DType dtype = DType::BF16);
int kv_cache_blocks(const ModelConfig& config, int block_size, size_t free_bytes,
                    double fraction = kKvCacheFraction, DType dtype = DType::BF16);

}  // namespace engine
