#pragma once

#include <cstdint>

#include "engine/core/stream.h"
#include "engine/core/tensor.h"
#include "engine/model/config.h"
#include "engine/model/weights.h"
#include "engine/runtime/device_buffer.h"
#include "engine/runtime/pinned_buffer.h"

namespace engine {

class Blas;

class ExpertMlp {
public:
    ExpertMlp() = default;
    ExpertMlp(const ModelConfig& config, int64_t max_tokens);

    void forward(const Tensor& out, const Tensor& x, const LayerWeights& weights, Blas& blas,
                 Stream stream);

private:
    int64_t hidden_ = 0;
    int64_t intermediate_ = 0;
    int64_t experts_ = 0;
    int64_t per_token_ = 0;
    PinnedBuffer host_ids_, host_plan_;
    DeviceBuffer logits_, ids_, weights_, plan_, in_, gate_up_, act_, out_;
};

}  // namespace engine
