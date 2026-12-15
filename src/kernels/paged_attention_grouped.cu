#include <cuda.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>

#include "cuda_check.h"
#include "engine/kernels/paged_attention_grouped.h"

namespace engine {

namespace {

constexpr int kTileTokens = 16;
constexpr int kMaxHeadDim = 128;
constexpr int kSemStride = kMaxHeadDim + 8;
constexpr int kBlockThreads = 128;
constexpr int kWarpsPerBlock = kBlockThreads / 32;

[[noreturn]] void throw_invalid(const std::string msg) {
    throw std::invalid_argument("[paged_attention_decode_grouped] " + msg);
}

__device__ __forceinline__ float warp_reduce_sum(float val) {
    val += __shfl_xor_sync(0xffffffff, val, 16);
    val += __shfl_xor_sync(0xffffffff, val, 8);
    val += __shfl_xor_sync(0xffffffff, val, 4);
    val += __shfl_xor_sync(0xffffffff, val, 2);
    val += __shfl_xor_sync(0xffffffff, val, 1);

    return val;
}

}  // namespace

void paged_attention_decode_grouped(const Tensor&, const Tensor&, const Tensor&, const Tensor&,
                                    const Tensor&, const Tensor&, Stream) {
    throw std::logic_error("unimplemented: paged_attention_decode_grouped");
}

}  // namespace engine
