# Performance

What the engine set out to do, how close it came, how it compares with other engines, and what each optimization step bought. The raw values, the per-kernel tables and the caveats are in [results.md](results.md); how they were measured is in [profiling.md](profiling.md) and [baselines.md](baselines.md).

## Features and their runs

Each feature with one measured number and the run it comes from.

| Feature | Number | Measured |
| --- | --- | --- |
| Matches HuggingFace (BF16, same weights) | 99.57% of argmax tokens over 1,842 positions, teacher forced | commit eaddcb7, Nov 16 |
| Paged KV cache and continuous batching | 1,739 tok/s at 16 concurrent requests, 12.0x batch 1 | commit eaddcb7, Nov 16 |
| CUDA Graphs for the decode step | 7.71 → 6.86 ms per token at batch 1 | commit eaddcb7, Nov 16 |
| Batch-1 decode near the bandwidth roof (fused add + RMSNorm, RoPE and SwiGLU kernels, cuBLAS GEMVs) | 302 GB/s of weights per token at batch 1, 93% of the measured 323.6 | commit eaddcb7, Nov 16 |
| Split decode attention for long contexts | 14.05 → 9.13 ms per token at a 1,984-token prompt, batch 1, graphs | [profiling.md](profiling.md), Oct 23 |
| FlashAttention-style prefill on the tensor cores | 1,508 → 203 ms to the first token of a 2,048-token prompt (llama.cpp: 231) | measured together on Nov 10, median of 5 |
| Chunked prefill (a token budget per step) | longest wait between two tokens 211 → 61 ms when a 1,917-token prompt arrives, at the default budget of 512 | commit 551adee, Dec 15 |
| Batches past 16 | 3,146 tok/s at max batch 256 | commit 434e99d, Nov 9 |
| Speculative decoding (prompt lookup or a draft model) | 1.92x tokens/s on prompts the answer repeats, batch 1 | commit 2209da5, Nov 12 |
| Prefix caching | 127 → 24 ms to the first token with a shared 1,024-token prefix | commit 23cce91, Nov 22 |
| Tensor parallelism, every rank on this one GPU | 2 ranks give the same greedy tokens, logits within 0.75 (a check, not a speedup: 11.21 against 8.27 ms) | commit 284c886, Nov 14 |
| Second model, Qwen2.5-1.5B (3.09 GB of weights) | 85.4 tokens/s at batch 1, 264 GB/s = 82% of peak; 1,008 at batch 16; 98.95% argmax match with HF | commit 73e070b, Dec 16 |
| HTTP server with streaming (`engine serve`) | goodput 4.32 req/s at 6 requests/s, against vLLM 0.32.0's 6.30 | commit 1feaba9, Nov 11 |
| Cost on real chat traffic, with at most 15 ms per token for 90% of requests | $0.083 per million output tokens on a GPU rented at $0.10 an hour, against $0.010 on vLLM and SGLang ([docs/comparison.md](docs/comparison.md)) | commit 1a7968b, Dec 18 |

The rows on commit eaddcb7 come from one run of `scripts/reproduce.sh`, release build: 32 requests of 64 prompt and 64 output tokens, greedy, EOS ignored, all submitted at once, median of 3 runs. The other rows each name the commit of their own section in `results.md` (the cost row: `docs/comparison.md`), which also gives their workloads.

## Hardware

Developed on an RTX 5060 Laptop GPU (Blackwell, compute capability 12.0, 8 GB GDDR7, 26 SMs) under WSL2 with Ubuntu 24.04, CUDA 13.3 and GCC 13. Its measured memory bandwidth, 323.6 GB/s (about 84% of the theoretical peak), is the denominator for every "% of peak" figure. On another GPU, measure its ceilings first ([reproduce.md](reproduce.md#reproducing-the-results)). [hardware.md](hardware.md) has its measured properties.

## Why decode is memory bound

TinyLlama is a plain Llama: 22 layers, hidden size 2048, 32 query heads and 4 KV heads of width 64 (grouped-query attention with a group size of 8), an MLP of width 5632, a 32,000-token vocabulary and no RoPE scaling. That is about 1.1B parameters, 2.2 GB in BF16.

Decoding one token at batch 1 reads every weight except all but one row of the embedding table, about 2.07 GB, while doing only about two FLOPs per weight. At the measured 323.6 GB/s that is a floor of about 6.4 ms per token, however fast the arithmetic is. Batch-1 decode is therefore a bandwidth problem, and batching is what turns it into a compute problem: the same weight reads serve every sequence in the batch.

## Goals

1. **Correct:** with teacher forcing on 20 fixed prompts, the engine's argmax token matches HuggingFace at 99%+ of positions with a mean absolute logit error under 0.05, and free-running greedy output for the first 64 tokens either matches HF exactly or first differs where HF's own logits for the two tokens are at most 2 BF16 ulps apart, on all 20 prompts.
2. **Fast at batch 1:** decode reaches at least 60% of the GPU's measured DRAM bandwidth.
3. **Fast at batch N:** with 16 concurrent requests, total throughput is at least 5x the batch-1 throughput.
4. **Explained:** every kernel has before and after Nsight Compute numbers, and a results page with plots explains them.
5. **Reproducible:** a build plus one script reproduces every number in the README and on this page from a clean clone.

Correct came first: nothing was optimized until the naive engine produced the same text as HuggingFace, and the naive kernels stay in the repo as the oracles the fast kernels are tested against.

## Measured

Measured on the RTX 5060 Laptop GPU on 2026-11-16 (commit eaddcb7, release build): 32 requests of 64 prompt and 64 output tokens, greedy, EOS ignored, all submitted at once, median of 3 runs (HuggingFace: one run). `scripts/reproduce.sh` regenerates all of it in `results.md`, with the per-kernel table, the decode-step profiles and the caveats.

| # | Goal | Measured | |
| --- | --- | --- | --- |
| 1 | Correct | teacher forced: 99.57% argmax over 1,842 positions, mean absolute logit error 0.0285; free running: 15 of 20 prompts exact for 64 tokens, the other 5 first differ at a near tie of at most 2 BF16 ulps in HF's own logits | met |
| 2 | Fast at batch 1 | 302 GB/s of weights per token = 93% of the measured 323.6 GB/s (TPOT 6.86 ms) | met |
| 3 | Fast at batch N | 1,739 tokens/s at 16 concurrent requests against 145 at batch 1 = 12.0x | met |
| 4 | Explained | Nsight Compute before and after for paged attention (v1, v2, split), add + RMSNorm, RoPE and SwiGLU, and Nsight Systems launch gaps before and after CUDA Graphs, in `profiling.md` | met |
| 5 | Reproducible | `scripts/reproduce.sh` rebuilds, tests and re-measures everything on this page | met |

Output tokens per second against the maximum number of concurrent requests, all from that one run:

| system | batch 1 | batch 4 | batch 16 | TPOT at batch 1 | runs |
| --- | --- | --- | --- | --- | --- |
| engine + CUDA Graphs | 144.9 | 549.6 | 1,738.5 | 6.86 ms | 3 |
| engine, eager | 128.2 | 490.6 | 1,544.9 | 7.71 ms | 3 |
| llama.cpp b11870 (CUDA, same BF16 weights) | 125.8 | 424.6 | 1,483.8 | 7.78 ms | 3 |
| HF transformers 5.17 (BF16, `sdpa`, static batches) | 25.5 | 88.8 | 318.2 | 38.85 ms | 1 |

![Throughput against concurrency](results/plots/throughput_vs_batch.png)

With CUDA Graphs the engine is ahead of llama.cpp at every batch size: 1.15x at batch 1, 1.29x at 4 and 1.17x at 16 on the medians; llama.cpp's three batch-16 runs spread from 1,387 to 1,486 tokens/s, so against its best run the margin at 16 is also 1.17x. The baselines run static batches of identical requests, which favors them over the engine's continuous batching; `baselines.md` lists what is and is not comparable. HuggingFace is an eager Python loop that is bound by the CPU, so its runs spread more than the others: it ran once in this run, and over every run of this same workload so far its batch-16 throughput has been 318 to 548 tokens/s (318 is this run, the lowest; 548 is from a rerun on 2026-11-23 on a power-capped GPU that was not committed). Against the engine's 1,738.5 that is 3.2x to 5.5x, so read the HuggingFace column as about 3x to 5x slower, not as an exact ratio.

![Decode ops and whole decode steps against the measured bandwidth and compute ceilings](results/plots/roofline.png)

Decode is bandwidth bound at every batch size here: every point sits left of the 107 FLOP/byte ridge (measured 34.5 TFLOP/s BF16 GEMM peak over 323.6 GB/s). At batch 1, decoding a token reads about 2.07 GB of weights, a floor of 6.4 ms per token at 323.6 GB/s; the engine's 6.86 ms is 93% of that roof because CUDA Graphs leave the GPU almost no idle time between kernels and the cuBLAS GEMVs read at 99% to 110% of the measured copy bandwidth. At batch 16 the same GEMMs take the same time for 16 times the FLOPs, and attention, which reads each sequence's own KV cache, is the largest remaining cost.

Other batch-1 times on the site come from other runs: 8.51 ms is from Oct 17 (commit 6b170a5), before the faster attention and norm kernels, and 8.27 ms is the tensor-parallel baseline, the contiguous `ModelRunner` with the naive kernels and no CUDA Graphs (commit 284c886). The batch sweep reads 1,424 tokens/s at max batch 16 for this same workload: it ran a week earlier (Nov 9, commit 434e99d, before the FlashAttention prefill kernel became the default) with a headless Chrome using about 6 CPU cores, and it has not been rerun on eaddcb7, so the 18% gap has no single measured cause.

All numbers are from this one laptop GPU, whose clocks move by 10% to 20% between runs; a cloud GPU run has not been done.

## Step by step

Output tokens per second at max batch 16 after each step, every commit built and run in one session on 2026-12-02 by `scripts/step_sweep.sh`: the workload above, CUDA Graphs from the commit that added them on, median of 3 runs taken round-robin over the commits.

| step | commit | date | tokens/s at batch 16 | change |
| --- | --- | --- | --- | --- |
| Naive kernels, paged KV cache, continuous batching | d5debf7 | Oct 15 | 1,054.0 | |
| CUDA Graphs for the decode step | 7ce15d4 | Oct 17 | 1,114.5 | +5.7% |
| Fused add + RMSNorm, RoPE and SwiGLU kernels | 7fd2390 | Oct 19 | 1,117.6 | +0.3% |
| Paged attention v2 (online softmax, 8 lanes per key) | 908e0eb | Oct 20 | 1,455.7 | +30.3% |
| Tuned fused norm | cded25e | Oct 20 | 1,480.1 | +1.7% |
| Split attention for long contexts | b4fcb71 | Oct 24 | 1,474.8 | -0.4% |
| Chunked prefill (token budget, off by default until Dec 15) | 5aa09a4 | Nov 5 | 1,476.2 | +0.1% |
| Graph buckets between the powers of two | 25b3511 | Nov 9 | 1,470.5 | -0.4% |
| FlashAttention-style prefill | 1feaba9 | Nov 10 | 1,555.7 | +5.8% |
| The run behind this README | eaddcb7 | Nov 16 | 1,551.4 | -0.3% |

From the first step to the last is 1.47x. Split attention, chunked prefill and graph buckets target long contexts and latency, not this short workload, so they leave it flat. The last row is the same commit as the 1,738.5 above, 11% lower here: the GPU's power limit read 60 W in this session, and the Nov 16 run did not record its limit. Compare the rows with each other, not with the table above.

Two numbers from the first commit, d5debf7, by the same script:

- **Paged KV cache:** the pool holds 12,915 blocks of 16 tokens (206,640 tokens, 4.3 GiB). Reserving a full 2,048-token slot per request fits 100 requests; 16 requests of 64 + 64 tokens peaked at 129 blocks, so paged blocks fit about 1,600 of them, 16x more.
- **Continuous batching:** with 16 requests submitted at once, the median time to the first token falls from 4,015 ms one request at a time (`--max-batch 0`, p90 7,296 ms) to 126 ms with all 16 in the batch (p90 126 ms), 32x.
