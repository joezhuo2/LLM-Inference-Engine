## Launch gaps per forward step

- decode: 252 steps, 224 kernels, median span 7115 us, median busy 6402 us, median idle 9.4% of the span, 22 gaps over 5 us per step
- prefill: 4 steps, 224 kernels, median span 8783 us, median busy 8001 us, median idle 8.9% of the span, 42 gaps over 5 us per step

## GPU time per op in a decode step

| op | kernels/step | GPU us/step | % of kernel time |
| --- | --- | --- | --- |
| gate_up | 22.0 | 3079.2 | 44.1 |
| down | 22.0 | 1687.8 | 24.2 |
| qkv | 22.0 | 744.1 | 10.7 |
| o_proj | 22.0 | 604.8 | 8.7 |
| lm_head | 1.0 | 392.2 | 5.6 |
| attention | 22.0 | 294.0 | 4.2 |
| rope | 22.0 | 55.7 | 0.8 |
| add1_norm2 | 22.0 | 34.7 | 0.5 |
| add2_norm1 | 21.0 | 31.2 | 0.4 |
| write_kv | 22.0 | 28.9 | 0.4 |
| swiglu | 22.0 | 21.9 | 0.3 |
| final_norm | 1.0 | 3.0 | 0.0 |
| norm1 | 1.0 | 3.0 | 0.0 |
| embedding | 1.0 | 1.3 | 0.0 |
| add2 | 1.0 | 0.8 | 0.0 |

## Top 12 kernels

| kernel | count | total ms | avg us | % |
| --- | --- | --- | --- | --- |
| std::enable_if<!T7, void>::type internal::gemvx::kernel<int, int, __nv_bfloat... | 22432 | 1641.6 | 73.2 | 91.5 |
| engine::paged_attention_decode_v2_kernel(__nv_bfloat16 *, const __nv_bfloat16... | 5544 | 74.1 | 13.4 | 4.1 |
| void cutlass::Kernel2<cutlass_80_tensorop_bf16_s16816gemm_relu_bf16_64x64_32x... | 176 | 21.0 | 119.1 | 1.2 |
| engine::fast::add_rmsnorm_vec_kernel(__nv_bfloat16 *, __nv_bfloat16 *, const ... | 11008 | 17.0 | 1.5 | 0.9 |
| engine::fast::rope_kernel(__nv_bfloat16 *, const int *, int, int, int, engine... | 5632 | 14.3 | 2.5 | 0.8 |
| engine::write_kv_kernel(const __nv_bfloat16 *, const int *, __nv_bfloat16 *, ... | 5632 | 7.4 | 1.3 | 0.4 |
| engine::fast::swiglu_kernel(__nv_bfloat16 *, const __nv_bfloat16 *, long, long) | 5544 | 5.5 | 1.0 | 0.3 |
| nvjet_sm120_tst_mma_80x64x64_5_80x8x64_tmaAB_alignCD4_bz_TNNN | 88 | 3.4 | 38.8 | 0.2 |
| nvjet_sm120_tst_mma_112x64x64_4_112x8x64_tmaAB_alignCD4_bz_TNNN | 88 | 3.4 | 38.1 | 0.2 |
| engine::<unnamed>::sample_kernel(int *, const __nv_bfloat16 *, int, const eng... | 256 | 2.4 | 9.5 | 0.1 |
| engine::naive::<unnamed>::rmsnorm_kernel(__nv_bfloat16 *, const __nv_bfloat16... | 512 | 1.5 | 3.0 | 0.1 |
| void engine::<unnamed>::flash_attention_prefill_kernel<(int)64>(__nv_bfloat16... | 88 | 1.4 | 15.6 | 0.1 |

## Decode bandwidth

- max_batch 1, median TPOT 7.74 ms
- weights read per token / TPOT: 267.4 GB/s = 82.6% of the 323.6 GB/s peak (target 60%)
- GPU kernel busy time in a decode step: 6.40 ms (83% of TPOT)
- weights / kernel busy time: 323.2 GB/s (what the kernels would reach with no launch gaps)

