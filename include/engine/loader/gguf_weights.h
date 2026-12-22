#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include "engine/loader/gguf.h"
#include "engine/loader/safetensors.h"
#include "engine/model/config.h"

namespace engine {

struct GgufWeights {
    SafetensorsHeader header;
    uint64_t converted_offset = 0;
    std::vector<std::byte> converted;
};

GgufWeights map_gguf_weights(const GgufModel& model, const ModelConfig& config);

}  // namespace engine
