## Launch gaps per forward step

- decode: 252 steps, 224 kernels, median span 6497 us, median busy 6398 us, median idle 1.6% of the span, 3 gaps over 5 us per step
- prefill: 4 steps, 224 kernels, median span 8165 us, median busy 7383 us, median idle 9.6% of the span, 34 gaps over 5 us per step

## GPU time per op in a decode step

| op | kernels/step | GPU us/step | % of kernel time |
| --- | --- | --- | --- |
| forward_decode | 224.0 | 6721.7 | 100.0 |

## Top 12 kernels

| kernel | count | total ms | avg us | % |
| --- | --- | --- | --- | --- |
| std::enable_if<!T7, void>::type internal::gemvx::kernel<int, int, __nv_bfloat... | 22432 | 1563.0 | 69.7 | 90.2 |
| engine::paged_attention_decode_v2_kernel(__nv_bfloat16 *, const __nv_bfloat16... | 5544 | 85.5 | 15.4 | 4.9 |
| void cutlass::Kernel2<cutlass_80_tensorop_bf16_s16816gemm_relu_bf16_64x64_32x... | 176 | 23.1 | 131.4 | 1.3 |
| engine::fast::add_rmsnorm_vec_kernel(__nv_bfloat16 *, __nv_bfloat16 *, const ... | 11008 | 17.7 | 1.6 | 1.0 |
| engine::fast::rope_kernel(__nv_bfloat16 *, const int *, int, int, int, engine... | 5632 | 14.8 | 2.6 | 0.9 |
| engine::write_kv_kernel(const __nv_bfloat16 *, const int *, __nv_bfloat16 *, ... | 5632 | 7.9 | 1.4 | 0.5 |
| engine::fast::swiglu_kernel(__nv_bfloat16 *, const __nv_bfloat16 *, long, long) | 5544 | 5.4 | 1.0 | 0.3 |
| nvjet_sm120_tst_mma_80x64x64_5_80x8x64_tmaAB_alignCD4_bz_TNNN | 88 | 4.0 | 45.7 | 0.2 |
| nvjet_sm120_tst_mma_112x64x64_4_112x8x64_tmaAB_alignCD4_bz_TNNN | 88 | 3.8 | 43.3 | 0.2 |
| engine::<unnamed>::sample_kernel(int *, const __nv_bfloat16 *, int, const eng... | 256 | 2.8 | 11.1 | 0.2 |
| void engine::<unnamed>::flash_attention_prefill_kernel<(int)64>(__nv_bfloat16... | 88 | 1.8 | 19.9 | 0.1 |
| engine::naive::<unnamed>::rmsnorm_kernel(__nv_bfloat16 *, const __nv_bfloat16... | 512 | 1.7 | 3.3 | 0.1 |

## Decode bandwidth

- max_batch 1, median TPOT 6.97 ms
- weights read per token / TPOT: 297.0 GB/s = 91.8% of the 323.6 GB/s peak (target 60%)
- GPU kernel busy time in a decode step: 6.40 ms (92% of TPOT)
- weights / kernel busy time: 323.4 GB/s (what the kernels would reach with no launch gaps)

