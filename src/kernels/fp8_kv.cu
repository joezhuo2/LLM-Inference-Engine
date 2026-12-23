#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>

#include "engine/kernels/fp8_kv.h"
#include "helpers.cuh"
#include "kernels/cuda_check.h"

namespace engine {

void write_kv_fp8(const Tensor&, const Tensor&, const Tensor&, const Tensor&, float, float,
                  Stream) {
    throw std::logic_error("unimplemented: write_kv_fp8");
}

void paged_attention_decode_fp8(const Tensor&, const Tensor&, const Tensor&, const Tensor&,
                                const Tensor&, const Tensor&, float, float, Stream) {
    throw std::logic_error("unimplemented: paged_attention_decode_fp8");
}

}  // namespace engine
