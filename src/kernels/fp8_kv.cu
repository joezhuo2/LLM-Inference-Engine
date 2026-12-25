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

__global__ void write_kv_fp8_kernel(__nv_fp8_storage_t* __restrict__ k_cache,
                                    __nv_fp8_storage_t* __restrict__ v_cache,
                                    const __nv_bfloat16* __restrict__ qkv,
                                    const int32_t* __restrict__ slot_mapping, int64_t num_tokens,
                                    int64_t kv_heads, int64_t block_size, int64_t head_dim,
                                    int64_t qkv_width, int64_t kv_width, float k_scale,
                                    float v_scale) {
    const int64_t idx = (static_cast<int64_t>(blockIdx.x) * blockDim.x) + threadIdx.x;
    const int64_t total_elems = num_tokens * kv_width;

    if (idx >= total_elems) return;

    const int64_t dim_idx = idx % head_dim;
    const int64_t token_head_rem = idx / head_dim;
    const int64_t kv_head_idx = token_head_rem % kv_heads;
    const int64_t token_idx = token_head_rem / kv_heads;
    const int32_t physical_slot = slot_mapping[token_idx];

    if (physical_slot < 0) return;

    const int64_t block_idx = static_cast<int64_t>(physical_slot) / block_size;
    const int64_t block_os = static_cast<int64_t>(physical_slot) % block_size;

    const __nv_bfloat16* qkv_row = qkv + (token_idx * qkv_width);

    const int64_t col_k = qkv_width - (2 * kv_width) + (kv_head_idx * head_dim) + dim_idx;
    const int64_t col_v = qkv_width - kv_width + (kv_head_idx * head_dim) + dim_idx;

    const float k_f32 = __bfloat162float(qkv_row[col_k]);
    const float v_f32 = __bfloat162float(qkv_row[col_v]);

    const int64_t cache_idx =
        (((((block_idx * kv_heads) + kv_head_idx) * block_size) + block_os) * head_dim) + dim_idx;

    k_cache[cache_idx] = __nv_cvt_float_to_fp8(k_f32 / k_scale, __NV_SATFINITE, __NV_E4M3);
    v_cache[cache_idx] = __nv_cvt_float_to_fp8(v_f32 / v_scale, __NV_SATFINITE, __NV_E4M3);
}

__global__ void paged_attention_decode_fp8_kernel(
    __nv_bfloat16* __restrict__ out, const __nv_bfloat16* __restrict__ qkv,
    const __nv_fp8_storage_t* __restrict__ k_cache, const __nv_fp8_storage_t* __restrict__ v_cache,
    const int32_t* __restrict__ block_tables, const int32_t* __restrict__ context_lens,
    int64_t qkv_stride, int64_t out_stride, int64_t block_table_stride, int64_t kv_heads,
    int64_t group_size, int64_t block_size, int64_t head_dim, float inv_sqrt_head_dim,
    float k_scale, float v_scale) {
    extern __shared__ float smem[];

    const int64_t q_head = blockIdx.x;
    const int64_t row = blockIdx.y;

    const int32_t ctx_len = context_lens[row];

    if (ctx_len <= 0) return;

    const int64_t kv_head = q_head / group_size;

    const int warp_id = threadIdx.x / fast::kWarpSize;
    const int lane_id = threadIdx.x % fast::kWarpSize;

    float* smem_q = smem;
    float* smem_max = smem_q + head_dim;
    float* smem_exp = smem_max + kDecodeWarps;
    float* smem_acc = smem_exp + kDecodeWarps;

    const __nv_bfloat16* q_ptr = qkv + (row * qkv_stride) + (q_head * head_dim);

    float* own_acc = smem_acc + (warp_id * head_dim);

    for (int64_t dim_idx = threadIdx.x; dim_idx < head_dim; dim_idx += kDecodeThreads) {
        smem_q[dim_idx] = __bfloat162float(q_ptr[dim_idx]);
    }

    for (int64_t idx = threadIdx.x; idx < kDecodeWarps * head_dim; idx += kDecodeThreads) {
        smem_acc[idx] = 0.0f;
    }

    __syncthreads();

    const int32_t* row_block_table = block_tables + (row * block_table_stride);

    float running_max = -INFINITY;
    float running_softmax = 0.0f;

    for (int32_t tok_pos = static_cast<int32_t>(warp_id); tok_pos < ctx_len;
         tok_pos += kDecodeWarps) {
        const int64_t physical_block =
            static_cast<int64_t>(row_block_table[static_cast<int64_t>(tok_pos) / block_size]);

        const int64_t block_os = static_cast<int64_t>(tok_pos) % block_size;

        const int64_t kv_base =
            ((((physical_block * kv_heads) + kv_head) * block_size) + block_os) * head_dim;

        float partial_dot = 0.0f;

        for (int64_t dim_idx = lane_id; dim_idx < head_dim; dim_idx += fast::kWarpSize) {
            const float k_val = fp8_e4m3_to_float(k_cache[kv_base + dim_idx]) * k_scale;

            partial_dot += smem_q[dim_idx] * k_val;
        }

        const float score = fast::warpAllReduceSum(partial_dot) * inv_sqrt_head_dim;

        const float new_max = (score > running_max) ? score : running_max;
        const float alpha = (running_max == -INFINITY) ? 0.0f : expf(running_max - new_max);
        const float beta = expf(score - new_max);

        running_softmax = (running_softmax * alpha) + beta;
        running_max = new_max;

        for (int64_t dim_idx = lane_id; dim_idx < head_dim; dim_idx += fast::kWarpSize) {
            const float v_val = fp8_e4m3_to_float(v_cache[kv_base + dim_idx]) * v_scale;

            own_acc[dim_idx] = (own_acc[dim_idx] * alpha) + (beta * v_val);
        }
    }

    if (lane_id == 0) {
        smem_max[warp_id] = running_max;
        smem_exp[warp_id] = running_softmax;
    }

    __syncthreads();

    float global_max = -INFINITY;

    for (int warp = 0; warp < kDecodeWarps; ++warp) {
        if (smem_max[warp] > global_max) {
            global_max = smem_max[warp];
        }
    }

    float global_sum = 0.0f;
    float warp_scale[kDecodeWarps];

    for (int warp = 0; warp < kDecodeWarps; ++warp) {
        if (smem_exp[warp] == 0.0f) {
            warp_scale[warp] = 0.0f;
        } else {
            warp_scale[warp] = expf(smem_max[warp] - global_max);

            global_sum += smem_exp[warp] * warp_scale[warp];
        }
    }

    __nv_bfloat16* out_ptr = out + (row * out_stride) + (q_head * head_dim);

    for (int64_t dim_idx = threadIdx.x; dim_idx < head_dim; dim_idx += kDecodeThreads) {
        float out_val = 0.0f;

        for (int warp = 0; warp < kDecodeWarps; ++warp) {
            if (warp_scale[warp] != 0.0f) {
                out_val += smem_acc[(warp * head_dim) + dim_idx] * warp_scale[warp];
            }
        }

        out_ptr[dim_idx] = __float2bfloat16(out_val / global_sum);
    }
}

void validate_caches_and_scales(std::string_view fn_name, const Tensor& k_cache,
                                const Tensor& v_cache, float k_scale, float v_scale) {
    check(k_cache.dtype == DType::F8E4M3 && v_cache.dtype == DType::F8E4M3, fn_name,
          "k_cache and v_cache must be F8E4M3");

    check(k_cache.ndim == 4 && v_cache.ndim == 4, fn_name,
          "k_cache and v_cache must be 4-dimensional");

    for (int i = 0; i < Tensor::kMaxDims; ++i) {
        // Verify shape[i] matches between k_cache and v_cache.
        check(k_cache.shape[i] == v_cache.shape[i], fn_name,
              "k_cache and v_cache shapes must match");

        check(k_cache.shape[i] > 0, fn_name, "cache dimensions must be positive");
    }

    check(std::isfinite(k_scale) && k_scale > 0.0f && std::isfinite(v_scale) && v_scale > 0.0f,
          fn_name, "k_scale and v_scale must be finite and above 0");
}

int64_t validate_qkv_heads(std::string_view fn_name, const Tensor& qkv, int64_t kv_heads,
                           int64_t head_dim) {
    check(qkv.dtype == DType::BF16 && qkv.ndim == 2, fn_name, "qkv must be BF16 and 2-dimensional");

    check(qkv.shape[0] >= 0, fn_name, "qkv rows must be non-negative");

    const int64_t two_kv_width = 2 * kv_heads * head_dim;

    check(qkv.shape[1] > two_kv_width, fn_name, "qkv width must be above 2 * kv_heads * head_dim");

    const int64_t q_width = qkv.shape[1] - two_kv_width;

    check(q_width % head_dim == 0, fn_name, "qkv query width must be a multiple of head_dim");

    const int64_t heads = q_width / head_dim;

    check(heads % kv_heads == 0, fn_name, "number of heads must be a multiple of kv_heads");

    return heads;
}

}  // namespace

void write_kv_fp8(const Tensor& k_cache, const Tensor& v_cache, const Tensor& qkv,
                  const Tensor& slot_mapping, float k_scale, float v_scale, Stream stream) {
    validate_caches_and_scales(kWriteName, k_cache, v_cache, k_scale, v_scale);

    const int64_t kv_heads = k_cache.shape[1];
    const int64_t block_size = k_cache.shape[2];
    const int64_t head_dim = k_cache.shape[3];

    (void)validate_qkv_heads(kWriteName, qkv, kv_heads, head_dim);

    check(slot_mapping.dtype == DType::I32 && slot_mapping.ndim == 1, kWriteName,
          "slot_mapping must be I32 and 1-dimensional");

    const int64_t num_tokens = qkv.shape[0];

    check(slot_mapping.shape[0] == num_tokens, kWriteName,
          "slot_mapping must have one entry per row of qkv");

    if (num_tokens == 0) return;

    check(k_cache.data != nullptr && v_cache.data != nullptr && qkv.data != nullptr &&
              slot_mapping.data != nullptr,
          kWriteName, "tensor data must not be null when num_tokens > 0");

    const int64_t width = qkv.shape[1];
    const int64_t kv_width = kv_heads * head_dim;

    const int64_t total_elements = num_tokens * kv_width;
    constexpr int kThreadsPerBlock = 256;
    const unsigned int grid_blocks =
        static_cast<unsigned int>((total_elements + kThreadsPerBlock - 1) / kThreadsPerBlock);

    write_kv_fp8_kernel<<<grid_blocks, kThreadsPerBlock, 0, stream>>>(
        static_cast<__nv_fp8_storage_t*>(k_cache.data),
        static_cast<__nv_fp8_storage_t*>(v_cache.data), static_cast<const __nv_bfloat16*>(qkv.data),
        static_cast<const int32_t*>(slot_mapping.data), num_tokens, kv_heads, block_size, head_dim,
        width, kv_width, k_scale, v_scale);

    KERNEL_CHECK(stream);
}

void paged_attention_decode_fp8(const Tensor& out, const Tensor& qkv, const Tensor& k_cache,
                                const Tensor& v_cache, const Tensor& block_tables,
                                const Tensor& context_lens, float k_scale, float v_scale,
                                Stream stream) {
    validate_caches_and_scales(kDecodeName, k_cache, v_cache, k_scale, v_scale);

    const int64_t kv_heads = k_cache.shape[1];
    const int64_t block_size = k_cache.shape[2];
    const int64_t head_dim = k_cache.shape[3];

    const int64_t heads = validate_qkv_heads(kDecodeName, qkv, kv_heads, head_dim);

    check(out.dtype == DType::BF16 && out.ndim == 2, kDecodeName,
          "out must be BF16 and 2-dimensional");

    check(out.shape[1] == heads * head_dim, kDecodeName, "out width must equal heads * head_dim");

    check(block_tables.dtype == DType::I32 && block_tables.ndim == 2, kDecodeName,
          "block_tables must be I32 and 2-dimensional");

    check(block_tables.shape[1] > 0, kDecodeName, "block_tables must have at least one column");

    check(context_lens.dtype == DType::I32 && context_lens.ndim == 1, kDecodeName,
          "context_lens must be I32 and 1-dimensional");

    const int64_t batch_size = qkv.shape[0];

    check(out.shape[0] == batch_size && block_tables.shape[0] == batch_size &&
              context_lens.shape[0] == batch_size,
          kDecodeName, "rows of out, qkv, block_tables, and context_lens must match");

    if (batch_size == 0) return;

    check(out.data != nullptr && qkv.data != nullptr && k_cache.data != nullptr &&
              v_cache.data != nullptr && block_tables.data != nullptr &&
              context_lens.data != nullptr,
          kDecodeName, "tensor data must not be null when batch_size > 0");

    const int64_t group_size = heads / kv_heads;

    const float inv_sqrt_head_dim = 1.0f / std::sqrt(static_cast<float>(head_dim));

    const size_t smem_bytes =
        static_cast<size_t>(head_dim + (2 * kDecodeWarps) + (kDecodeWarps * head_dim)) *
        sizeof(float);

    if (smem_bytes > 48 * 1024) {
        CUDA_CHECK(cudaFuncSetAttribute(paged_attention_decode_fp8_kernel,
                                        cudaFuncAttributeMaxDynamicSharedMemorySize,
                                        static_cast<int>(smem_bytes)));
    }
    
    const dim3 grid(static_cast<unsigned int>(heads), static_cast<unsigned int>(batch_size));
    const dim3 block(static_cast<unsigned int>(kDecodeThreads));
    
    paged_attention_decode_fp8_kernel<<<grid, block, smem_bytes, stream>>>(
        static_cast<__nv_bfloat16*>(out.data), static_cast<const __nv_bfloat16*>(qkv.data),
        static_cast<const __nv_fp8_storage_t*>(k_cache.data),
        static_cast<const __nv_fp8_storage_t*>(v_cache.data),
        static_cast<const int32_t*>(block_tables.data),
        static_cast<const int32_t*>(context_lens.data), qkv.shape[1], out.shape[1],
        block_tables.shape[1], kv_heads, group_size, block_size, head_dim, inv_sqrt_head_dim,
        k_scale, v_scale);

    KERNEL_CHECK(stream);
}

}  // namespace engine
