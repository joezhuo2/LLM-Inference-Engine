#include <cuda.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>

#include "engine/kernels/paged_attention_grouped.h"

namespace engine {

void paged_attention_decode_grouped(const Tensor&, const Tensor&, const Tensor&, const Tensor&,
                                    const Tensor&, const Tensor&, Stream) {
    throw std::logic_error("unimplemented: paged_attention_decode_grouped");
}

}  // namespace engine
