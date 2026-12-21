#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <string_view>

#include "cuda_check.h"
#include "engine/kernels/paged_attention_grouped.h"
#include "helpers.cuh"

namespace engine {

namespace {

constexpr int kTileTokens = 16;
constexpr int kMaxElemsPerLane = 4;

constexpr std::string_view kName = "paged_attention_decode_grouped";

__device__ __forceinline__ float warp_reduce_sum(float val) {
    val += __shfl_xor_sync(0xffffffff, val, 16);
    val += __shfl_xor_sync(0xffffffff, val, 8);
    val += __shfl_xor_sync(0xffffffff, val, 4);
    val += __shfl_xor_sync(0xffffffff, val, 2);
    val += __shfl_xor_sync(0xffffffff, val, 1);

    return val;
}

__global__ void paged_attention_decode_grouped_kernel(
    __nv_bfloat16* __restrict__ out, const __nv_bfloat16* __restrict__ qkv,
    const __nv_bfloat16* __restrict__ k_cache, const __nv_bfloat16* __restrict__ v_cache,
    const int32_t* __restrict__ block_tables, const int32_t* __restrict__ context_lens, int heads,
    int kv_heads, int group_size, int block_size, int head_dim, int max_blocks_per_seq,
    int qkv_stride, float scale) {
    const int kv_head = blockIdx.x;
    const int row = blockIdx.y;

    const int ctx_len = context_lens[row];

    if (ctx_len <= 0) {
        return;
    }

    extern __shared__ __nv_bfloat16 smem[];

    __nv_bfloat16* smem_k = smem;
    __nv_bfloat16* smem_v = smem + (kTileTokens * head_dim);

    const int tid = threadIdx.x;
    const int warp_id = tid / 32;
    const int lane_id = tid % 32;

    const int q_head = kv_head * group_size + warp_id;

    float q_reg[kMaxElemsPerLane];
    float acc[kMaxElemsPerLane];

    const __nv_bfloat16* q_ptr =
        qkv + static_cast<size_t>(row) * qkv_stride + static_cast<size_t>(q_head) * head_dim;

#pragma unroll
    for (int i = 0; i < kMaxElemsPerLane; ++i) {
        const int dim_idx = lane_id + (i * 32);

        q_reg[i] = (dim_idx < head_dim) ? __bfloat162float(q_ptr[dim_idx]) : 0.0f;

        acc[i] = 0.0f;
    }

    float running_max = -INFINITY;
    float running_sum = 0.0f;

    const int32_t* row_block_table = block_tables + static_cast<size_t>(row) * max_blocks_per_seq;
    const int vecs_per_tok = head_dim / 8;

    for (int t_start = 0; t_start < ctx_len; t_start += kTileTokens) {
        const int valid_toks =
            (t_start + kTileTokens <= ctx_len) ? kTileTokens : (ctx_len - t_start);
        const int total_vecs = valid_toks * vecs_per_tok;

        for (int idx = tid; idx < total_vecs; idx += blockDim.x) {
            const int t = idx / vecs_per_tok;
            const int v = idx % vecs_per_tok;

            const int tok_pos = t_start + t;

            const int block_id = row_block_table[tok_pos / block_size];
            const int block_os = tok_pos % block_size;

            const size_t cache_tok_idx =
                (((static_cast<size_t>(block_id) * kv_heads) + kv_head) * block_size) + block_os;

            const uint4* k_src =
                reinterpret_cast<const uint4*>(k_cache + (cache_tok_idx * head_dim));
            const uint4* v_src =
                reinterpret_cast<const uint4*>(v_cache + (cache_tok_idx * head_dim));

            reinterpret_cast<uint4*>(smem_k + (t * head_dim))[v] = k_src[v];
            reinterpret_cast<uint4*>(smem_v + (t * head_dim))[v] = v_src[v];
        }

        __syncthreads();

        for (int tok = 0; tok < valid_toks; ++tok) {
            const __nv_bfloat16* k_tok = smem_k + (tok * head_dim);
            const __nv_bfloat16* v_tok = smem_v + (tok * head_dim);

            float dot = 0.0f;

#pragma unroll
            for (int i = 0; i < kMaxElemsPerLane; ++i) {
                const int dim_idx = lane_id + (i * 32);

                if (dim_idx < head_dim) {
                    dot += q_reg[i] * __bfloat162float(k_tok[dim_idx]);
                }
            }

            dot = warp_reduce_sum(dot);

            float score = __bfloat162float(__float2bfloat16(dot));
            score = __bfloat162float(__float2bfloat16(score * scale));

            const float new_max = fmaxf(running_max, score);
            const float alpha = (running_max == -INFINITY) ? 0.0f : expf(running_max - new_max);
            const float unnormalized_weight = expf(score - new_max);

            running_sum = (running_sum * alpha) + unnormalized_weight;
            running_max = new_max;

#pragma unroll
            for (int i = 0; i < kMaxElemsPerLane; ++i) {
                const int dim_idx = lane_id + (i * 32);

                if (dim_idx < head_dim) {
                    acc[i] =
                        (acc[i] * alpha) + (unnormalized_weight * __bfloat162float(v_tok[dim_idx]));
                }
            }
        }

        __syncthreads();
    }

    const float inv_sum = 1.0f / running_sum;

    __nv_bfloat16* out_ptr =
        out + ((static_cast<size_t>(row) * heads) + static_cast<size_t>(q_head)) * head_dim;

#pragma unroll
    for (int i = 0; i < kMaxElemsPerLane; ++i) {
        const int dim_idx = lane_id + (i * 32);

        if (dim_idx < head_dim) {
            out_ptr[dim_idx] = __float2bfloat16(acc[i] * inv_sum);
        }
    }
}

}  // namespace

void paged_attention_decode_grouped(const Tensor& out, const Tensor& qkv, const Tensor& k_cache,
                                    const Tensor& v_cache, const Tensor& block_tables,
                                    const Tensor& context_lens, Stream stream) {
    check(out.dtype == DType::BF16 && qkv.dtype == DType::BF16 && k_cache.dtype == DType::BF16 &&
              v_cache.dtype == DType::BF16,
          kName, "out, qkv, k_cache, and v_cache must be BF16");

    check(block_tables.dtype == DType::I32 && context_lens.dtype == DType::I32, kName,
          "block_tables and context_lens must be I32");

    check(out.ndim == 2 && qkv.ndim == 2 && k_cache.ndim == 4 && v_cache.ndim == 4 &&
              block_tables.ndim == 2 && context_lens.ndim == 1,
          kName, "invalid tensor ranks");

    for (int i = 0; i < 4; ++i) {
        check(k_cache.shape[i] == v_cache.shape[i], kName, "k_cache and v_cache shapes must match");
    }

    const int64_t batch_size = out.shape[0];

    check(qkv.shape[0] == batch_size && block_tables.shape[0] == batch_size &&
              context_lens.shape[0] == batch_size,
          kName, "batch size mismatch across out, qkv, block_tables, and context_lens");

    const int64_t kv_heads = k_cache.shape[1];
    const int64_t block_size = k_cache.shape[2];
    const int64_t head_dim = k_cache.shape[3];
    const int64_t max_blocks_per_seq = block_tables.shape[1];

    check(max_blocks_per_seq > 0, kName, "block_tables must have at least 1 column");

    check(kv_heads > 0 && block_size > 0, kName, "kv_heads and block_size must be positive");

    check(head_dim > 0 && head_dim <= 128 && (head_dim % 16) == 0, kName,
          "head_dim must be a multiple of 16 and <= 128");

    check(out.shape[1] > 0 && (out.shape[1] % head_dim) == 0, kName,
          "out width must be a positive multiple of head_dim");

    const int64_t heads = out.shape[1] / head_dim;
    check((heads % kv_heads) == 0, kName, "heads must be a multiple of kv_heads");

    const int64_t group_size = heads / kv_heads;
    check(group_size <= 32, kName, "group_size (heads / kv_heads) must be <= 32");

    const int64_t expected_qkv_width = (heads + (2 * kv_heads)) * head_dim;
    check(qkv.shape[1] == expected_qkv_width, kName,
          "qkv width does not match (heads + (2 * kv_heads)) * head_dim");

    if (batch_size == 0) return;

    const dim3 grid(static_cast<unsigned int>(kv_heads), static_cast<unsigned int>(batch_size));
    const dim3 block(static_cast<unsigned int>(group_size * 32));

    const size_t smem_bytes =
        static_cast<size_t>(2 * kTileTokens * head_dim) * sizeof(__nv_bfloat16);
    const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));

    paged_attention_decode_grouped_kernel<<<grid, block, smem_bytes, stream>>>(
        static_cast<__nv_bfloat16*>(out.data), static_cast<const __nv_bfloat16*>(qkv.data),
        static_cast<const __nv_bfloat16*>(k_cache.data),
        static_cast<const __nv_bfloat16*>(v_cache.data),
        static_cast<const int32_t*>(block_tables.data),
        static_cast<const int32_t*>(context_lens.data), static_cast<int>(heads),
        static_cast<int>(kv_heads), static_cast<int>(group_size), static_cast<int>(block_size),
        static_cast<int>(head_dim), static_cast<int>(max_blocks_per_seq),
        static_cast<int>(expected_qkv_width), scale);

    KERNEL_CHECK(stream);
}

}  // namespace engine
