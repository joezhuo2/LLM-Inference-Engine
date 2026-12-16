## Launch gaps per forward step

- decode: 252 steps, 312 kernels, median span 12444 us, median busy 11261 us, median idle 9.6% of the span, 45 gaps over 5 us per step
- prefill: 4 steps, 312 kernels, median span 13991 us, median busy 12757 us, median idle 8.7% of the span, 52 gaps over 5 us per step

## GPU time per op in a decode step

| op | kernels/step | GPU us/step | % of kernel time |
| --- | --- | --- | --- |
| gate_up | 28.0 | 5250.0 | 45.5 |
| down | 28.0 | 2554.8 | 22.2 |
| lm_head | 1.0 | 1561.2 | 13.5 |
| qkv | 56.0 | 724.0 | 6.3 |
| attention | 28.0 | 656.2 | 5.7 |
| o_proj | 28.0 | 536.9 | 4.7 |
| rope | 28.0 | 69.9 | 0.6 |
| add1_norm2 | 28.0 | 49.3 | 0.4 |
| add2_norm1 | 27.0 | 44.3 | 0.4 |
| write_kv | 28.0 | 42.8 | 0.4 |
| swiglu | 28.0 | 32.9 | 0.3 |
| final_norm | 1.0 | 3.4 | 0.0 |
| norm1 | 1.0 | 3.3 | 0.0 |
| embedding | 1.0 | 1.6 | 0.0 |
| add2 | 1.0 | 0.9 | 0.0 |

## Top 12 kernels

| kernel | count | total ms | avg us | % |
| --- | --- | --- | --- | --- |
| std::enable_if<!T7, void>::type internal::gemvx::kernel<int, int, __nv_bfloat... | 21424 | 2033.7 | 94.9 | 68.5 |
| std::enable_if<!T7, void>::type internal::gemvx::kernel<int, int, __nv_bfloat... | 7056 | 643.8 | 91.2 | 21.7 |
| engine::paged_attention_decode_v2_kernel(__nv_bfloat16 *, const __nv_bfloat16... | 7056 | 165.4 | 23.4 | 5.6 |
| engine::fast::add_rmsnorm_vec_kernel(__nv_bfloat16 *, __nv_bfloat16 *, const ... | 14080 | 24.1 | 1.7 | 0.8 |
| void cutlass::Kernel2<cutlass_80_tensorop_bf16_s16816gemm_relu_bf16_64x64_32x... | 112 | 23.0 | 205.5 | 0.8 |
| engine::fast::rope_kernel(__nv_bfloat16 *, const int *, int, int, int, engine... | 7168 | 18.0 | 2.5 | 0.6 |
| nvjet_sm120_tst_mma_128x32x64_4_32x16x64_tmaAB_alignCD4_bz_TNNN | 224 | 14.3 | 63.9 | 0.5 |
| engine::write_kv_kernel(const __nv_bfloat16 *, const int *, __nv_bfloat16 *, ... | 7168 | 11.0 | 1.5 | 0.4 |
| engine::<unnamed>::sample_kernel(int *, const __nv_bfloat16 *, int, const eng... | 256 | 10.7 | 41.8 | 0.4 |
| engine::fast::swiglu_kernel(__nv_bfloat16 *, const __nv_bfloat16 *, long, long) | 7056 | 8.3 | 1.2 | 0.3 |
| engine::naive::<unnamed>::broadcast_row_kernel(__nv_bfloat16 *, const __nv_bf... | 7168 | 7.3 | 1.0 | 0.2 |
| nvjet_sm120_tst_mma_80x64x64_5_80x8x64_tmaAB_alignCD4_bx_TNNN | 112 | 4.0 | 35.9 | 0.1 |

## Decode bandwidth

- max_batch 1, median TPOT 13.02 ms
- weights read per token / TPOT: 237.1 GB/s = 73.3% of the 323.6 GB/s peak (target 60%)
- GPU kernel busy time in a decode step: 11.26 ms (86% of TPOT)
- weights / kernel busy time: 274.2 GB/s (what the kernels would reach with no launch gaps)

