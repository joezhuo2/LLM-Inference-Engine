#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <string_view>

#include "engine/kernels/gemm_fp8.h"
#include "helpers.cuh"
#include "kernels/cuda_check.h"

namespace engine {

namespace {

constexpr int kWarpsPerBlock = 8;
constexpr int kThreadsPerBlock = kWarpsPerBlock * fast::kWarpSize;
constexpr int kInTileSingle = 1024;
constexpr int kBatchTile = 16;
constexpr int kInTileBatched = 256;
constexpr std::string_view kGemmFp8Name = "gemm_fp8";

__device__ __forceinline__ float fp8_e4m3_to_float(__nv_fp8_storage_t byte) {
    __nv_fp8_e4m3 val;

    val.__x = byte;

    return static_cast<float>(val);
}

__device__ __forceinline__ float4 fp8x4_e4m3_to_float4(__nv_fp8x4_storage_t packed4) {
    __nv_fp8x4_e4m3 val;

    val.__x = packed4;

    return static_cast<float4>(val);
}

__global__ void gemm_fp8_kernel(__nv_bfloat16* __restrict__ y, const __nv_bfloat16* __restrict__ x,
                                const __nv_fp8_storage_t* __restrict__ w,
                                const float* __restrict__ row_scale, int64_t in_cols,
                                int64_t out_rows, bool use_vec16) {
    __shared__ float smem_x[kInTileSingle];

    const int warp_id = threadIdx.x / fast::kWarpSize;
    const int lane_id = threadIdx.x % fast::kWarpSize;

    const int64_t out_row =
        (static_cast<int64_t>(blockIdx.x) * kWarpsPerBlock) + static_cast<int64_t>(warp_id);

    const __nv_fp8_storage_t* weight_row =
        (out_row < out_rows) ? (w + (out_row * in_cols)) : nullptr;

    float partial_dot = 0.0f;

    for (int64_t col_start = 0; col_start < in_cols; col_start += kInTileSingle) {
        const int64_t remaining_cols = in_cols - col_start;
        const int64_t chunk_width =
            (remaining_cols < kInTileSingle) ? remaining_cols : kInTileSingle;

        for (int64_t col_offset = threadIdx.x; col_offset < chunk_width;
             col_offset += kThreadsPerBlock) {
            smem_x[col_offset] = __bfloat162float(x[col_start + col_offset]);
        }
        
        __syncthreads();
    }
}

}  // namespace

void gemm_fp8(const Tensor&, const Tensor&, const Tensor&, const Tensor&, Stream) {
    throw std::logic_error("unimplemented: gemm_fp8");
}

}  // namespace engine
