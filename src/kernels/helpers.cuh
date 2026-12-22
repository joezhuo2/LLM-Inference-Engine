#pragma once

#include <cuda_runtime.h>

#include <cstdint>
#include <stdexcept>
#include <string>
#include <string_view>

namespace engine::fast {

constexpr int kWarpSize = 32;

__device__ __forceinline__ float warpReduceSum(float val) {
    for (int mask = kWarpSize / 2; mask > 0; mask /= 2) {
        val += __shfl_down_sync(0xffffffff, val, mask);
    }

    return val;
}

__device__ __forceinline__ float warpAllReduceSum(float val) {
    for (int mask = kWarpSize / 2; mask > 0; mask /= 2) {
        val += __shfl_xor_sync(0xffffffff, val, mask);
    }

    return val;
}

__device__ __forceinline__ float blockReduceSum(float val) {
    static __shared__ float shared[32];
    int lane = threadIdx.x % kWarpSize;
    int warp_id = threadIdx.x / kWarpSize;

    val = warpReduceSum(val);

    if (lane == 0) {
        shared[warp_id] = val;
    }

    __syncthreads();

    int num_warps = blockDim.x / kWarpSize;
    val = (lane < num_warps) ? shared[lane] : 0.0f;

    if (warp_id == 0) {
        val = warpReduceSum(val);
    }
    return val;
}

__device__ __forceinline__ float blockAllReduceSum(float val) {
    __shared__ float shared[kWarpSize];
    const int lane = threadIdx.x % kWarpSize;
    const int warp_id = threadIdx.x / kWarpSize;

    val = warpAllReduceSum(val);

    if (lane == 0) shared[warp_id] = val;
    __syncthreads();

    val = (lane < blockDim.x / kWarpSize) ? shared[lane] : 0.0f;
    return warpAllReduceSum(val);
}

inline bool aligned16(const void* p) {
    return reinterpret_cast<uintptr_t>(p) % 16 == 0;
}

}  // namespace engine::fast

namespace engine {

[[noreturn]] inline void fail(std::string_view kernel, std::string_view msg) {
    std::string full;
    full.reserve(kernel.size() + msg.size() + 3);
    full += '[';
    full += kernel;
    full += "] ";
    full += msg;
    throw std::invalid_argument(full);
}

inline void check(bool cond, std::string_view kernel, std::string_view msg) {
    if (!cond) fail(kernel, msg);
}

}  // namespace engine