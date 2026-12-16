#pragma once

#include <filesystem>
#include <memory>

#include "engine/runtime/weights.h"
#include "support/paths.h"

namespace engine::test {

inline const DeviceWeights& weights_of(const TestModel& model) {
    static std::filesystem::path dir = model.dir;
    static auto weights = std::make_unique<DeviceWeights>(load_weights(dir, nullptr));
    if (dir != model.dir) {
        weights.reset();
        weights = std::make_unique<DeviceWeights>(load_weights(model.dir, nullptr));
        dir = model.dir;
    }
    return *weights;
}

inline const DeviceWeights& tinyllama() {
    return weights_of(tinyllama_model());
}

}  // namespace engine::test
