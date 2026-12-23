#include <__clang_cuda_runtime_wrapper.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <string_view>

#include "engine/kernels/fp8_kv.h"
#include "helpers.cuh"
#include "kernels/cuda_check.h"

namespace engine {
    
namespace {

constexpr int kDecodeWarps = 8;
constexpr int kDecodeThreads = kDecodeWarps * fast::kWarpSize;

constexpr std::string_view kWriteName = "write_kv_fp8";
constexpr std::string_view kDecodeName = "paged_attention_decode_fp8";

__device__ __forceinline__ float fp8_e4m3_to_float(__nv_fp8_storage_t byte) {
    __nv_fp8_e4m3 val;
    
    val.__x = byte;
    
    return static_cast<float>(val);
}

}

void write_kv_fp8(const Tensor&, const Tensor&, const Tensor&, const Tensor&, float, float,
                  Stream) {
    throw std::logic_error("unimplemented: write_kv_fp8");
}

void paged_attention_decode_fp8(const Tensor&, const Tensor&, const Tensor&, const Tensor&,
                                const Tensor&, const Tensor&, float, float, Stream) {
    throw std::logic_error("unimplemented: paged_attention_decode_fp8");
}

}  // namespace engine
