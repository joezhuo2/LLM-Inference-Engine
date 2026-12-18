<h1 align="center">LLM Inference Engine</h1>

<p align="center">
    A single-GPU LLM inference engine, written from scratch in C++20 and CUDA.
</p>

<p align="center">
<img alt="C++20" src="https://img.shields.io/badge/C%2B%2B-20-00599C?logo=cplusplus&logoColor=white">
<img alt="CUDA 12.8+" src="https://img.shields.io/badge/CUDA-12.8%2B-76B900?logo=nvidia&logoColor=white">
<a href="LICENSE"><img alt="License: MIT" src="https://img.shields.io/badge/license-MIT-informational"></a>
</p>

<p align="center">
    <b><a href="https://llm-inference-engine-jz.vercel.app">Live site</a></b> •
    <a href="#results">Results</a> •
    <a href="#quick-start">Quick start</a> •
    <a href="#documentation">Docs</a>
</p>

<p align="center">
    <a href="https://llm-inference-engine-jz.vercel.app"><img src="assets/homepage.gif" alt="The site's homepage: decoded tokens rain down, one column per sequence in the batch"></a>
</p>

It serves [TinyLlama 1.1B](https://huggingface.co/TinyLlama/TinyLlama-1.1B-Chat-v1.0) and [Qwen2.5 1.5B](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct), checks its output against HuggingFace, and runs 16 requests at once with 12 times the throughput of one.

## Highlights

- **Custom CUDA kernels** for attention, normalization, RoPE and SwiGLU ([all kernels](docs/kernels.md))
- **Paged KV cache** that gives out GPU memory in small blocks as sequences grow
- **Continuous batching** with chunked prefill, so new requests join without stalling running ones
- **CUDA Graphs** that replay the decode step and keep the GPU busy between kernels
- **Prefix caching and speculative decoding**
- **OpenAI-style HTTP server** with streaming

> [!NOTE]
> This is a learning project. The goal is not to beat vLLM but to measure and explain every design decision, and scripts in this repo reproduce the benchmarks.

## Results

Output tokens per second on an RTX 5060 Laptop GPU (TinyLlama, BF16):

| System | 1 request | 16 requests |
| --- | --- | --- |
| **This engine** | **144.9** | **1,738.5** |
| llama.cpp | 125.8 | 1,483.8 |
| HuggingFace transformers | 25.5 | 318.2 |

- **Correct:** 99.57% of next-token picks match HuggingFace.
- **Near the hardware limit:** decoding one request uses 93% of the GPU's measured memory bandwidth.

> [!IMPORTANT]
> vLLM and SGLang are still faster with many requests at once: 18% and 15% more tokens per second at 16 over HTTP, and the gap grows from there. See the [full comparison](docs/comparison.md), and [performance.md](performance.md) for how the table was measured.

## Quick start

You need an NVIDIA GPU, CUDA 12.8+, CMake 3.28+, Ninja and a C++20 compiler.

```bash
hf download TinyLlama/TinyLlama-1.1B-Chat-v1.0 --local-dir models/tinyllama
cmake --preset release && cmake --build --preset release
./build/release/bin/engine generate --model models/tinyllama --prompt "Write a haiku about GPUs."
```

Start the HTTP server:

```bash
./build/release/bin/engine serve --model models/tinyllama --graphs
```

> [!WARNING]
> The server has no authentication. Keep it on your own machine ([SECURITY.md](SECURITY.md)).

> [!TIP]
> No GPU? The `cpu` preset builds and tests the pure C++ parts, and the [live dashboard](https://llm-inference-engine-jz.vercel.app/dashboard) replays a recorded run in your browser.

Run the tests with `ctest --preset release -LE todo_joe`. [reproduce.md](reproduce.md) covers Qwen2.5, every option and the benchmarks.

## Documentation

| Read | For |
| --- | --- |
| [architecture.md](architecture.md) | How the engine works, why, and what's next |
| [docs/kernels.md](docs/kernels.md) | Every CUDA kernel, with links to the source |
| [performance.md](performance.md) | Goals, results and what each optimization bought |
| [docs/comparison.md](docs/comparison.md) | Tests against vLLM and SGLang |
| [reproduce.md](reproduce.md) | Running the engine and repeating the measurements |
| [docs/api.md](docs/api.md) | The HTTP API |
| [web/README.md](web/README.md) | The project site |

Raw data: [results.md](results.md), [profiling.md](profiling.md), [baselines.md](baselines.md), [hardware.md](hardware.md). History: [changelog.md](changelog.md).

## Credits

Built by Joe Zhuo, with Claude as tutor, reviewer and writer of supporting code. Joe wrote most of the core, including paged attention, the KV cache, the scheduler and CUDA Graph capture; [ownership.md](ownership.md) records who wrote each part. [MIT licensed](LICENSE).
