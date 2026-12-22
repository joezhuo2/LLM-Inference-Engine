## Launch gaps per forward step

- decode: 63 steps, 224 kernels, median span 7873 us, median busy 6998 us, median idle 10.6% of the span, 22 gaps over 5 us per step
- prefill: 1 steps, 224 kernels, median span 73802 us, median busy 72554 us, median idle 1.7% of the span, 98 gaps over 5 us per step

## GPU time per op in a decode step

| op | kernels/step | GPU us/step | % of kernel time |
| --- | --- | --- | --- |
| gate_up | 22.0 | 2880.0 | 41.1 |
| down | 22.0 | 1542.8 | 22.0 |
| attention | 22.0 | 763.2 | 10.9 |
| qkv | 22.0 | 705.9 | 10.1 |
| o_proj | 22.0 | 563.5 | 8.0 |
| lm_head | 1.0 | 362.9 | 5.2 |
| rope | 22.0 | 48.6 | 0.7 |
| swiglu | 22.0 | 36.5 | 0.5 |
| add2_norm1 | 21.0 | 36.0 | 0.5 |
| add1_norm2 | 22.0 | 36.0 | 0.5 |
| write_kv | 22.0 | 28.9 | 0.4 |
| norm1 | 1.0 | 4.3 | 0.1 |
| final_norm | 1.0 | 4.2 | 0.1 |
| embedding | 1.0 | 1.4 | 0.0 |
| add2 | 1.0 | 1.1 | 0.0 |

## Top 12 kernels

| kernel | count | total ms | avg us | % |
| --- | --- | --- | --- | --- |
| void cutlass::Kernel2<cutlass_80_wmma_tensorop_bf16_s161616gemm_bf16_16x16_12... | 2836 | 249.1 | 87.9 | 48.4 |
| void cutlass::Kernel2<cutlass_80_wmma_tensorop_bf16_s161616gemm_bf16_16x16_12... | 2772 | 132.7 | 47.9 | 25.8 |
| void cutlass::Kernel2<cutlass_80_tensorop_bf16_s16816gemm_relu_bf16_64x64_32x... | 88 | 67.3 | 764.4 | 13.1 |
| engine::<unnamed>::paged_attention_decode_grouped_kernel(__nv_bfloat16 *, con... | 1386 | 48.1 | 34.7 | 9.3 |
| engine::fast::add_rmsnorm_vec_kernel(__nv_bfloat16 *, __nv_bfloat16 *, const ... | 2752 | 5.4 | 1.9 | 1.0 |
| engine::fast::swiglu_vec_kernel(__nv_bfloat16 *, const __nv_bfloat16 *, long,... | 1408 | 3.5 | 2.5 | 0.7 |
| engine::fast::rope_kernel(__nv_bfloat16 *, const int *, int, int, int, engine... | 1408 | 3.4 | 2.4 | 0.7 |
| void engine::<unnamed>::flash_attention_prefill_kernel<(int)64>(__nv_bfloat16... | 22 | 2.3 | 102.8 | 0.4 |
| engine::write_kv_kernel(const __nv_bfloat16 *, const int *, __nv_bfloat16 *, ... | 1408 | 2.0 | 1.4 | 0.4 |
| engine::<unnamed>::sample_kernel(int *, const __nv_bfloat16 *, int, const eng... | 64 | 0.8 | 12.2 | 0.2 |
| engine::naive::<unnamed>::rmsnorm_kernel(__nv_bfloat16 *, const __nv_bfloat16... | 128 | 0.6 | 4.4 | 0.1 |
| engine::naive::<unnamed>::add_kernel(__nv_bfloat16 *, const __nv_bfloat16 *, ... | 64 | 0.1 | 1.7 | 0.0 |

## Decode bandwidth

- max_batch 16, median TPOT 8.10 ms
- weights read per token / TPOT: 255.4 GB/s = 78.9% of the 323.6 GB/s peak (target 60%)
- GPU kernel busy time in a decode step: 7.00 ms (86% of TPOT)
- weights / kernel busy time: 295.7 GB/s (what the kernels would reach with no launch gaps)

