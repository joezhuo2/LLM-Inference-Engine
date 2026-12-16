## Launch gaps per forward step

- decode: 252 steps, 312 kernels, median span 11391 us, median busy 11211 us, median idle 1.4% of the span, 8 gaps over 5 us per step
- prefill: 4 steps, 312 kernels, median span 14111 us, median busy 12826 us, median idle 9.1% of the span, 46 gaps over 5 us per step

## GPU time per op in a decode step

| op | kernels/step | GPU us/step | % of kernel time |
| --- | --- | --- | --- |
| forward_decode | 312.0 | 11624.8 | 100.0 |

## Top 12 kernels

| kernel | count | total ms | avg us | % |
| --- | --- | --- | --- | --- |
| std::enable_if<!T7, void>::type internal::gemvx::kernel<int, int, __nv_bfloat... | 21424 | 2050.4 | 95.7 | 68.4 |
| std::enable_if<!T7, void>::type internal::gemvx::kernel<int, int, __nv_bfloat... | 7056 | 649.5 | 92.1 | 21.7 |
| engine::paged_attention_decode_v2_kernel(__nv_bfloat16 *, const __nv_bfloat16... | 7056 | 171.2 | 24.3 | 5.7 |
| void cutlass::Kernel2<cutlass_80_tensorop_bf16_s16816gemm_relu_bf16_64x64_32x... | 112 | 25.3 | 226.1 | 0.8 |
| engine::fast::add_rmsnorm_vec_kernel(__nv_bfloat16 *, __nv_bfloat16 *, const ... | 14080 | 22.3 | 1.6 | 0.7 |
| engine::fast::rope_kernel(__nv_bfloat16 *, const int *, int, int, int, engine... | 7168 | 17.3 | 2.4 | 0.6 |
| nvjet_sm120_tst_mma_128x32x64_4_32x16x64_tmaAB_alignCD4_bz_TNNN | 224 | 16.0 | 71.4 | 0.5 |
| engine::<unnamed>::sample_kernel(int *, const __nv_bfloat16 *, int, const eng... | 256 | 11.1 | 43.3 | 0.4 |
| engine::write_kv_kernel(const __nv_bfloat16 *, const int *, __nv_bfloat16 *, ... | 7168 | 10.4 | 1.4 | 0.3 |
| engine::fast::swiglu_kernel(__nv_bfloat16 *, const __nv_bfloat16 *, long, long) | 7056 | 7.6 | 1.1 | 0.3 |
| engine::naive::<unnamed>::broadcast_row_kernel(__nv_bfloat16 *, const __nv_bf... | 7168 | 6.5 | 0.9 | 0.2 |
| nvjet_sm120_tst_mma_80x64x64_5_80x8x64_tmaAB_alignCD4_bx_TNNN | 112 | 4.6 | 40.7 | 0.2 |

## Decode bandwidth

- max_batch 1, median TPOT 12.37 ms
- weights read per token / TPOT: 249.5 GB/s = 77.1% of the 323.6 GB/s peak (target 60%)
- GPU kernel busy time in a decode step: 11.21 ms (91% of TPOT)
- weights / kernel busy time: 275.4 GB/s (what the kernels would reach with no launch gaps)

