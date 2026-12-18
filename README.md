<p align="center">
    <img src="assets/homepage.gif" alt="" /></br>
    <em>The site's homepage: decoded tokens rain down one column per sequence in the batch</em>
</p>

<p align="center">
<img alt="C++20" src="https://img.shields.io/badge/C%2B%2B-20-00599C?logo=cplusplus&logoColor=white">
<img alt="CUDA 12.8+" src="https://img.shields.io/badge/CUDA-12.8%2B-76B900?logo=nvidia&logoColor=white">
<img alt="GPU: RTX 5060 Laptop (sm_120)" src="https://img.shields.io/badge/GPU-RTX%205060%20Laptop%20(sm__120)-76B900">
<img alt="Models: TinyLlama 1.1B and Qwen2.5 1.5B, BF16" src="https://img.shields.io/badge/models-TinyLlama%201.1B%20%7C%20Qwen2.5%201.5B%20(BF16)-informational">
</p>

<p align="center"><a href="#what-it-does">What it does</a> • <a href="#kernels">Kernels</a> • <a href="#results">Results</a> • <a href="#quick-start">Quick start</a> • <a href="#the-site">Site</a> • <a href="#documentation">Docs</a></p>

A single-GPU LLM inference engine written from scratch in C++20 and CUDA. It serves [TinyLlama-1.1B-Chat](https://huggingface.co/TinyLlama/TinyLlama-1.1B-Chat-v1.0) and [Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct) in BF16, matches HuggingFace token for token, and runs 16 requests at once about 12 times faster than one.

The goal is not to beat vLLM. It is a small engine in which every design decision is measured and explained, and every number comes from a script in this repo that anyone can rerun. [The site](https://llm-inference-engine-jz.vercel.app) turns those measurements into stories, a book and a live dashboard.

## What it does

A request goes in as text and comes back as a stream of tokens. On the way, the engine:

- **loads the weights** with its own safetensors parser and **tokenizes** with SentencePiece or byte-level BPE and the model's chat template;
- **stores keys and values in a paged KV cache**, fixed-size blocks handed out as sequences grow, so memory goes to tokens that exist rather than to 2,048-token slots;
- **batches continuously**: a scheduler adds and retires requests every step instead of waiting for a batch to finish;
- **runs hand-written CUDA kernels**: fused add + RMSNorm, RoPE and SwiGLU, paged and split decode attention, and FlashAttention-style prefill on the tensor cores, with cuBLAS for the matrix multiplies;
- **replays the decode step as a CUDA Graph**, so the GPU stops waiting on the CPU between kernels;
- **serves over HTTP** with streaming, OpenAI-style (`engine serve`).

Long prompts are prefilled in chunks that share each step with decoding (a budget of 512 tokens per step, on by default), so they do not stop the sequences already running. It also does prefix caching, speculative decoding (prompt lookup or a draft model) and tensor parallelism checked on one GPU. [architecture.md](architecture.md) walks through the decode loop and why each piece is built the way it is.

## Kernels

In the order a token meets them:

- [`embedding`](src/kernels/embedding.cu) / [`embedding_fast`](src/kernels/embedding_fast.cu): look up each token ID's row in the embedding table; the fast one copies 16 bytes at a time.
- [`rmsnorm`](src/kernels/rmsnorm.cu): scale each row by one over its root mean square, then by a learned weight.
- [`add_rmsnorm`](src/kernels/add_rmsnorm.cu): add the residual and normalize in one pass, reading the row once.
- [`gemm`](src/kernels/gemm.cpp): every matrix multiply (QKV, output projection, gate/up, down, logits) through cuBLAS.
- [`rope`](src/kernels/rope.cu) / [`rope_fast`](src/kernels/rope_fast.cu): rotate pairs of query and key values by an angle set by the token's position.
- [`write_kv`](src/kernels/write_kv.cu): copy each new token's keys and values into its cache block through a slot map.
- [`swiglu`](src/kernels/swiglu.cu) / [`swiglu_fast`](src/kernels/swiglu_fast.cu): compute `silu(gate) * up`, the feed-forward activation.
- [`add`](src/kernels/add.cu): add the residual back after attention or the feed-forward layer.

Attention:

- [`attention`](src/kernels/attention.cu): the simple reference over a plain, unpaged KV cache.
- [`paged_attention`](src/kernels/paged_attention.cu): decode attention over the block-table cache, scores kept in shared memory (v1).
- [`paged_attention_v2`](src/kernels/paged_attention_v2.cu): online softmax with 8 lanes per key, no context limit, 1.4x to 3.6x faster than v1.
- [`paged_attention_split`](src/kernels/paged_attention_split.cu): one long context cut across several blocks, partial results merged at the end.
- [`flash_prefill`](src/kernels/flash_prefill.cu): tiled attention for prompt tokens that never stores the full score matrix.

Sampling and multi-GPU:

- [`argmax`](src/sampling/argmax.cuh) / [`greedy`](src/sampling/greedy.cu): pick the token with the highest logit.
- [`sample`](src/sampling/sample.cu): draw a token after temperature, top-k and top-p.
- [`all_reduce`](src/kernels/all_reduce.cu): sum the partial outputs of the tensor-parallel ranks.

Not implemented yet: [`gemm_fp8`](src/kernels/gemm_fp8.cu), [`fp8_kv`](src/kernels/fp8_kv.cu) and [`paged_attention_grouped`](src/kernels/paged_attention_grouped.cu).

## Results

Output tokens per second on an RTX 5060 Laptop GPU, 32 requests of 64 prompt and 64 output tokens, median of 3 runs (commit eaddcb7, Nov 16):

| system | batch 1 | batch 16 |
| --- | --- | --- |
| **this engine** (CUDA Graphs) | **144.9** | **1,738.5** |
| llama.cpp (CUDA, same BF16 weights) | 125.8 | 1,483.8 |
| HuggingFace transformers (one run; 318 to 548 over all runs) | 25.5 | 318.2 |

![Throughput against concurrency](results/plots/throughput_vs_batch.png)

- **Correct:** 99.57% of argmax tokens match HuggingFace over 1,842 teacher-forced positions (98.95% on Qwen2.5).
- **A second model:** Qwen2.5-1.5B runs on the same kernels at 85.4 tokens/s alone and 1,008 at batch 16 (commit 73e070b, Dec 16, a slower session than the table).
- **What a token costs:** on real chat traffic, with at most 15 ms per token for 90% of requests, a million output tokens cost $0.083 on a GPU rented at $0.10 an hour, against $0.010 on vLLM and SGLang ([docs/comparison.md](docs/comparison.md), commit 1a7968b, Dec 18). The engine's decode step slows down most at large batches.
- **Near the hardware:** batch-1 decode reads weights at 302 GB/s, 93% of the GPU's measured bandwidth.
- **Each step measured:** from the first working version to the last, batch-16 throughput grew 1.47x; the faster attention kernel alone gave 30%.

[performance.md](performance.md) has the goals, every feature's number and the run it came from, the comparison in detail and the step-by-step history. [results.md](results.md) has the raw values.

## Quick start

Needs an NVIDIA GPU, CUDA 12.8 or newer, CMake 3.28+, Ninja and a C++20 compiler. The other libraries are found on the system or fetched.

```bash
hf download TinyLlama/TinyLlama-1.1B-Chat-v1.0 --local-dir ~/models/tinyllama
```

or Qwen2.5 (then pass `--model models/qwen2.5-1.5b-instruct` below):

```bash
hf download Qwen/Qwen2.5-1.5B-Instruct --local-dir ~/models/qwen2.5-1.5b-instruct
```

```bash
ln -s ~/models models
```

```bash
cmake --preset release && cmake --build --preset release
```

```bash
./build/release/bin/engine generate --model models/tinyllama --prompt "Write a haiku about GPUs."
```

Run the tests with `ctest --preset release -LE todo_joe`; the `cpu` preset builds only the pure C++ parts. [reproduce.md](reproduce.md) covers the benchmark, the HTTP server and the one script that measures every number again. The server has no authentication, so keep it on loopback ([SECURITY.md](SECURITY.md)).

## The site

[The site](https://llm-inference-engine-jz.vercel.app) (`web/`) is a static Next.js export built from the files in this repo, so its numbers cannot drift from the results above: the build fails if the CSV medians disagree with `results.md`. Run it with `cd web && npm ci && npm run dev`; `web/README.md` covers deploying it on Vercel.

**`/results`** walks through every measurement as a scroll story, with exact values on hover or by keyboard and, on each chart, the GPU, commit, date and command that produced it.

![The results page: tokens per second against max batch, beside the text explaining it](assets/results.png)

**`/kernels`** has a story page for each kernel and engine technique, including the dead ends, each drawn from recorded data with before and after numbers and links to the source. **`/every-byte`** is the same material as a book you page through, with a review at the end of each chapter, and **`/exercises`** lists the stubs to write yourself against the tests in this repo.

![The paged KV story: a request's block table pointing into the shared pool](assets/kernel-story.png)

**`/dashboard`** shows the engine serving requests one scheduler step at a time: metric tiles, a batch timeline, the KV block pool and each request's text. By default it replays a recorded run of 24 chat requests; its live mode connects to `engine serve` on your own machine and adds a chat playground.

![The dashboard replaying the recorded run](assets/dashboard-replay.png)

## Documentation

- [architecture.md](architecture.md): the decode loop and the design decisions
- [performance.md](performance.md): goals, results, comparisons and the step-by-step history
- [reproduce.md](reproduce.md): running the engine and reproducing every number
- [results.md](results.md), [profiling.md](profiling.md), [baselines.md](baselines.md), [hardware.md](hardware.md): the raw measurements, how they were taken, against what and on what
- [docs/api.md](docs/api.md): the HTTP API
- [ownership.md](ownership.md) and [changelog.md](changelog.md): who wrote what, and every change by branch

## Repository layout

```
include/engine/   public headers
src/              the engine libraries (core, CUDA kernels, runtime, server) and the CLI
tests/            unit and GPU tests, golden data from HuggingFace
scripts/          reference, benchmark, profiling and baseline scripts
results/          benchmark CSVs, profiles and plots
web/              the project site (static Next.js export)
docs/             the API contract, exercises and working notes
```

## What's next

Decode attention that loads each KV head once for the 8 query heads sharing it, FP8 for the KV cache and the matrix multiplies, then Llama-3.2-1B and other models.

## Ownership

Joe Zhuo's project, built with Claude as tutor, reviewer and writer of supporting code. The core (kernels, paged attention, the KV block manager, the scheduler, CUDA Graph capture and the safetensors parser) is written by hand; [ownership.md](ownership.md) records who wrote what. MIT licensed ([LICENSE](LICENSE)).
