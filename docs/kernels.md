# Kernels

Every CUDA kernel in the engine and what it does. [architecture.md](../architecture.md) explains the design behind them, [results.md](../results.md) has their timings, and the [site](https://llm-inference-engine-jz.vercel.app/kernels) tells the story of each one.

## The forward pass

In the order a token meets them:

- [`embedding`](../src/kernels/embedding.cu) / [`embedding_fast`](../src/kernels/embedding_fast.cu): look up each token ID's row in the embedding table; the fast one copies 16 bytes at a time.
- [`rmsnorm`](../src/kernels/rmsnorm.cu): scale each row by one over its root mean square, then by a learned weight.
- [`add_rmsnorm`](../src/kernels/add_rmsnorm.cu): add the residual and normalize in one pass, reading the row once.
- [`gemm`](../src/kernels/gemm.cpp): every matrix multiply (QKV, output projection, gate/up, down, logits) through cuBLAS.
- [`gemm_fp8`](../src/kernels/gemm_fp8.cu): the same product reading FP8 weights, one byte each and one scale per output row (`--weight-dtype fp8`); one kernel for a single row, one for a batch.
- [`rope`](../src/kernels/rope.cu) / [`rope_fast`](../src/kernels/rope_fast.cu): rotate pairs of query and key values by an angle set by the token's position.
- [`write_kv`](../src/kernels/write_kv.cu): copy each new token's keys and values into its cache block through a slot map.
- [`swiglu`](../src/kernels/swiglu.cu) / [`swiglu_fast`](../src/kernels/swiglu_fast.cu): compute `silu(gate) * up`, the feed-forward activation.
- [`add`](../src/kernels/add.cu): add the residual back after attention or the feed-forward layer.

## Attention

- [`attention`](../src/kernels/attention.cu): the simple reference over a plain, unpaged KV cache.
- [`paged_attention`](../src/kernels/paged_attention.cu): decode attention over the block-table cache, scores kept in shared memory (v1).
- [`paged_attention_v2`](../src/kernels/paged_attention_v2.cu): online softmax with 8 lanes per key, no context limit, 1.4x to 3.6x faster than v1.
- [`paged_attention_split`](../src/kernels/paged_attention_split.cu): one long context cut across several blocks, partial results merged at the end.
- [`paged_attention_grouped`](../src/kernels/paged_attention_grouped.cu): one block per KV head that reads its keys and values once for the 8 query heads sharing them, 1.3x to 2.1x faster than v2 from 16 rows up.
- [`fp8_kv`](../src/kernels/fp8_kv.cu): the write and the decode attention of a cache stored in FP8, one byte per value and twice the tokens (`--kv-dtype fp8`).
- [`flash_prefill`](../src/kernels/flash_prefill.cu): tiled attention for prompt tokens that never stores the full score matrix.

## Sampling and multi-GPU

- [`argmax`](../src/sampling/argmax.cuh) / [`greedy`](../src/sampling/greedy.cu): pick the token with the highest logit.
- [`sample`](../src/sampling/sample.cu): draw a token after temperature, top-k and top-p.
- [`all_reduce`](../src/kernels/all_reduce.cu): sum the partial outputs of the tensor-parallel ranks.
