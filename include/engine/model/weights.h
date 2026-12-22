#pragma once

#include <vector>

#include "engine/core/tensor.h"
#include "engine/loader/weight_layout.h"

namespace engine {

struct ExpertWeights {
    Tensor wgu, wdown;
};

struct LayerWeights {
    Tensor ln1, wqkv, wo, ln2, wgu, wdown, bqkv, q_norm, k_norm, router;
    std::vector<ExpertWeights> experts;
};

struct ModelWeights {
    Tensor embed, final_norm, lm_head;
    std::vector<LayerWeights> layers;
};

ModelWeights bind_weights(const WeightLayout& layout, void* base);

}  // namespace engine
