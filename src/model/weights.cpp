#include "engine/model/weights.h"

#include <algorithm>
#include <cstddef>

namespace engine {

namespace {

Tensor view(const Region& r, void* base) {
    Tensor t;
    if (r.bytes == 0) return t;
    t.data = static_cast<std::byte*>(base) + r.offset;
    t.dtype = DType::BF16;
    t.ndim = int(r.shape.size());
    std::copy(r.shape.begin(), r.shape.end(), t.shape.begin());
    return t;
}

}  // namespace

ModelWeights bind_weights(const WeightLayout& layout, void* base) {
    ModelWeights w;
    w.embed = view(layout.embed, base);
    w.final_norm = view(layout.final_norm, base);
    w.lm_head = view(layout.lm_head, base);
    for (const LayerLayout& l : layout.layers) {
        LayerWeights& layer = w.layers.emplace_back(LayerWeights{view(l.ln1, base),
                                                                 view(l.wqkv, base),
                                                                 view(l.wo, base),
                                                                 view(l.ln2, base),
                                                                 view(l.wgu, base),
                                                                 view(l.wdown, base),
                                                                 view(l.bqkv, base),
                                                                 view(l.q_norm, base),
                                                                 view(l.k_norm, base),
                                                                 view(l.router, base),
                                                                 {}});
        for (const ExpertLayout& e : l.experts)
            layer.experts.push_back({view(e.wgu, base), view(e.wdown, base)});
    }
    return w;
}

}  // namespace engine
