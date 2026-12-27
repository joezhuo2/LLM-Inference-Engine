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

__global__ void gemv_fp8_single_kernel(__nv_bfloat16* __restrict__ y,
                                       const __nv_bfloat16* __restrict__ x,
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

        if (out_row < out_rows) {
            if (use_vec16) {
                const int64_t num_packs = chunk_width / 16;
                const uint4* weight_packs = reinterpret_cast<const uint4*>(weight_row + col_start);

                for (int64_t pack_idx = lane_id; pack_idx < num_packs;
                     pack_idx += fast::kWarpSize) {
                    const uint4 packed_weights = weight_packs[pack_idx];

                    const float4 weights_0 = fp8x4_e4m3_to_float4(packed_weights.x);
                    const float4 weights_1 = fp8x4_e4m3_to_float4(packed_weights.y);
                    const float4 weights_2 = fp8x4_e4m3_to_float4(packed_weights.z);
                    const float4 weights_3 = fp8x4_e4m3_to_float4(packed_weights.w);

                    const float* smem_x_pack = smem_x + (pack_idx * 16);

                    partial_dot += (smem_x_pack[0] * weights_0.x) + (smem_x_pack[1] * weights_0.y) +
                                   (smem_x_pack[2] * weights_0.z) + (smem_x_pack[3] * weights_0.w);
                    partial_dot += (smem_x_pack[4] * weights_1.x) + (smem_x_pack[5] * weights_1.y) +
                                   (smem_x_pack[6] * weights_1.z) + (smem_x_pack[7] * weights_1.w);
                    partial_dot += (smem_x_pack[8] * weights_2.x) + (smem_x_pack[9] * weights_2.y) +
                                   (smem_x_pack[10] * weights_2.z) +
                                   (smem_x_pack[11] * weights_2.w);
                    partial_dot +=
                        (smem_x_pack[12] * weights_3.x) + (smem_x_pack[13] * weights_3.y) +
                        (smem_x_pack[14] * weights_3.z) + (smem_x_pack[15] * weights_3.w);
                }
            } else {
                const __nv_fp8_storage_t* weight_chunk = weight_row + col_start;

                for (int64_t col_offset = lane_id; col_offset < chunk_width;
                     col_offset += fast::kWarpSize) {
                    const float w_val = fp8_e4m3_to_float(weight_chunk[col_offset]);

                    partial_dot += smem_x[col_offset] * w_val;
                }
            }
        }

        __syncthreads();
    }

    if (out_row < out_rows) {
        const float row_dot_sum = fast::warpReduceSum(partial_dot);

        if (lane_id == 0) {
            y[out_row] = __float2bfloat16(row_dot_sum * row_scale[out_row]);
        }
    }
}

__global__ void gemm_fp8_batch_kernel(__nv_bfloat16* __restrict__ y,
                                      const __nv_bfloat16* __restrict__ x,
                                      const __nv_fp8_storage_t* __restrict__ w,
                                      const float* __restrict__ row_scale, int64_t batch_rows,
                                      int64_t in_cols, int64_t out_rows, bool use_vec16) {
    __shared__ float smem_x[kBatchTile][kInTileBatched];

    const int warp_id = threadIdx.x / fast::kWarpSize;
    const int lane_id = threadIdx.x % fast::kWarpSize;

    const int64_t out_row =
        (static_cast<int64_t>(blockIdx.x) * kWarpsPerBlock) + static_cast<int64_t>(warp_id);

    const int64_t batch_start = static_cast<int64_t>(blockIdx.y) * kBatchTile;
    const int64_t remaining_batch = batch_rows - batch_start;
    const int batch_chunk =
        static_cast<int>((remaining_batch < kBatchTile) ? remaining_batch : kBatchTile);

    const __nv_fp8_storage_t* weight_row =
        (out_row < out_rows) ? (w + (out_row * in_cols)) : nullptr;

    float partial_dots[kBatchTile];
    for (int r = 0; r < kBatchTile; ++r) {
        partial_dots[r] = 0.0f;
    }

    for (int64_t col_start = 0; col_start < in_cols; col_start += kInTileBatched) {
        const int64_t remaining_cols = in_cols - col_start;
        const int64_t chunk_width =
            (remaining_cols < kInTileBatched) ? remaining_cols : kInTileBatched;
        const int64_t total_tile_elems = static_cast<int64_t>(batch_chunk) * chunk_width;

        for (int64_t flat_idx = threadIdx.x; flat_idx < total_tile_elems;
             flat_idx += kThreadsPerBlock) {
            const int local_batch = static_cast<int>(flat_idx / chunk_width);
            const int64_t col_offset = flat_idx % chunk_width;
            const int64_t global_x_idx =
                ((batch_start + local_batch) * in_cols) + col_start + col_offset;

            smem_x[local_batch][col_offset] = __bfloat162float(x[global_x_idx]);
        }

        __syncthreads();

        if (out_row < out_rows) {
            if (use_vec16) {
                const int64_t num_packs = chunk_width / 16;
                const uint4* weight_packs = reinterpret_cast<const uint4*>(weight_row + col_start);

                for (int64_t pack_idx = lane_id; pack_idx < num_packs;
                     pack_idx += fast::kWarpSize) {
                    const uint4 packed_weights = weight_packs[pack_idx];

                    const float4 weights_0 = fp8x4_e4m3_to_float4(packed_weights.x);
                    const float4 weights_1 = fp8x4_e4m3_to_float4(packed_weights.y);
                    const float4 weights_2 = fp8x4_e4m3_to_float4(packed_weights.z);
                    const float4 weights_3 = fp8x4_e4m3_to_float4(packed_weights.w);

                    const int64_t base_col = pack_idx * 16;

                    for (int r = 0; r < batch_chunk; ++r) {
                        const float* smem_x_pack = &smem_x[r][base_col];

                        partial_dots[r] +=
                            (smem_x_pack[0] * weights_0.x) + (smem_x_pack[1] * weights_0.y) +
                            (smem_x_pack[2] * weights_0.z) + (smem_x_pack[3] * weights_0.w);
                        partial_dots[r] +=
                            (smem_x_pack[4] * weights_1.x) + (smem_x_pack[5] * weights_1.y) +
                            (smem_x_pack[6] * weights_1.z) + (smem_x_pack[7] * weights_1.w);
                        partial_dots[r] +=
                            (smem_x_pack[8] * weights_2.x) + (smem_x_pack[9] * weights_2.y) +
                            (smem_x_pack[10] * weights_2.z) + (smem_x_pack[11] * weights_2.w);
                        partial_dots[r] +=
                            (smem_x_pack[12] * weights_3.x) + (smem_x_pack[13] * weights_3.y) +
                            (smem_x_pack[14] * weights_3.z) + (smem_x_pack[15] * weights_3.w);
                    }
                }
            } else {
                const __nv_fp8_storage_t* weight_chunk = weight_row + col_start;

                for (int64_t col_offset = lane_id; col_offset < chunk_width;
                     col_offset += fast::kWarpSize) {
                    const float w_val = fp8_e4m3_to_float(weight_chunk[col_offset]);

                    for (int r = 0; r < batch_chunk; ++r) {
                        partial_dots[r] += smem_x[r][col_offset] * w_val;
                    }
                }
            }
        }

        __syncthreads();
    }

    if (out_row < out_rows) {
        const float scale = row_scale[out_row];

        for (int r = 0; r < batch_chunk; ++r) {
            const float row_dot_sum = fast::warpReduceSum(partial_dots[r]);

            if (lane_id == 0) {
                y[((batch_start + r) * out_rows) + out_row] = __float2bfloat16(row_dot_sum * scale);
            }
        }
    }
}

}  // namespace

void gemm_fp8(const Tensor& y, const Tensor& x, const Tensor& w, const Tensor& row_scale,
              Stream stream) {
    check(x.ndim == 2 && y.ndim == 2 && w.ndim == 2, kGemmFp8Name, "x, y and w must be 2-D");
    check(row_scale.ndim == 1, kGemmFp8Name, "row_scale must be 1-D");

    check(x.dtype == DType::BF16 && y.dtype == DType::BF16, kGemmFp8Name, "x and y must be BF16");
    check(w.dtype == DType::F8E4M3, kGemmFp8Name, "w must be F8E4M3");
    check(row_scale.dtype == DType::F32, kGemmFp8Name, "row_scale must be F32");

    const int64_t batch_rows = x.shape[0];
    const int64_t in_cols = x.shape[1];
    const int64_t out_rows = w.shape[0];

    check(batch_rows >= 0, kGemmFp8Name, "batch size must be non-negative");
    check(in_cols > 0 && out_rows > 0, kGemmFp8Name, "in and out dimensions must be positive");
    check(w.shape[1] == in_cols, kGemmFp8Name, "x.shape[1] must match w.shape[1]");
    check(y.shape[0] == batch_rows && y.shape[1] == out_rows, kGemmFp8Name,
          "y must have shape [x.shape[0], w.shape[0]]");
    check(row_scale.shape[0] == out_rows, kGemmFp8Name, "row_scale must have w.shape[0] elements");

    if (batch_rows == 0) {
        return;
    }

    check(y.data != nullptr && x.data != nullptr && w.data != nullptr && row_scale.data != nullptr,
          kGemmFp8Name, "tensor data pointers must be non-null when B > 0");

    const bool use_vec16 = ((in_cols % 16) == 0) && fast::aligned16(w.data);

    const unsigned int grid_x =
        static_cast<unsigned int>((out_rows + kWarpsPerBlock - 1) / kWarpsPerBlock);

    auto* y_ptr = static_cast<__nv_bfloat16*>(y.data);
    const auto* x_ptr = static_cast<const __nv_bfloat16*>(x.data);
    const auto* w_ptr = static_cast<const __nv_fp8_storage_t*>(w.data);
    const auto* scale_ptr = static_cast<const float*>(row_scale.data);

    if (batch_rows == 1) {
        gemv_fp8_single_kernel<<<grid_x, kThreadsPerBlock, 0, stream>>>(
            y_ptr, x_ptr, w_ptr, scale_ptr, in_cols, out_rows, use_vec16);
    } else {
        const unsigned int grid_y = static_cast<unsigned int>((batch_rows + kBatchTile - 1) / kBatchTile);
        const dim3 grid(grid_x, grid_y);
        
        gemm_fp8_batch_kernel<<<grid, kThreadsPerBlock, 0, stream>>>(
            y_ptr, x_ptr, w_ptr, scale_ptr, batch_rows, in_cols, out_rows, use_vec16);
    }
    
    CUDA_CHECK(cudaGetLastError());
}

}  // namespace engine
