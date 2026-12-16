#include <cuda_bf16.h>

#include <cstdint>

#include "cuda_check.h"
#include "engine/kernels/broadcast.h"
#include "require.h"

namespace engine::naive {

namespace {

constexpr int kThreads = 256;

__global__ void broadcast_row_kernel(__nv_bfloat16* out, const __nv_bfloat16* row, int64_t cols,
                                     int64_t n) {
    const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) out[i] = row[i % cols];
}

}  // namespace

void broadcast_row(const Tensor& out, const Tensor& row, Stream stream) {
    require(out.dtype == DType::BF16 && row.dtype == DType::BF16, "broadcast_row",
            "out and row must be BF16");
    require(out.ndim == 2 && row.ndim == 1 && out.shape[1] == row.shape[0], "broadcast_row",
            "out must be [B, n] and row [n]");
    const int64_t n = out.numel();
    if (n == 0) return;
    broadcast_row_kernel<<<unsigned((n + kThreads - 1) / kThreads), kThreads, 0, stream>>>(
        static_cast<__nv_bfloat16*>(out.data), static_cast<const __nv_bfloat16*>(row.data),
        row.shape[0], n);
    KERNEL_CHECK(stream);
}

}  // namespace engine::naive
