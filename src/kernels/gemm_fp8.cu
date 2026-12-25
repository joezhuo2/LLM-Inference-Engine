#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <string_view>

#include "engine/kernels/gemm_fp8.h"
#include "helpers.cuh"
#include "kernels/cuda_check.h"

namespace engine {

void gemm_fp8(const Tensor&, const Tensor&, const Tensor&, const Tensor&, Stream) {
    throw std::logic_error("unimplemented: gemm_fp8");
}

}  // namespace engine
