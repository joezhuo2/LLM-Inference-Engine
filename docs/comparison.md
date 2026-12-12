# The engine against vLLM and SGLang

Seven tests that put this engine next to vLLM and SGLang on the same laptop, the same model and the same memory share. `scripts/compare.py run` measures them and `scripts/compare.py report` fills the tables below from `results/compare/raw/`, writes `results/compare/summary.json` (read by the website's results page) and stamps each table with its date, commit and versions.

```bash
scripts/setup_vllm.sh && scripts/setup_sglang.sh
cmake --preset release && cmake --build --preset release
~/.venvs/llmie-vllm/bin/python scripts/compare.py run        # about 2.5 hours
~/.venvs/llmie-vllm/bin/python scripts/compare.py report
```

`run` resumes: a test whose raw file exists is skipped, so an interrupted run continues where it stopped (`--no-resume` measures again). `--systems`, `--tests` and `--runs` narrow it; `--quick` is a smoke run into `build/compare-quick`.

## How the comparison is set up

**One client for all three.** Every number comes from the same Python client (`aiohttp`, streaming `/v1/completions`), which sends token ids, asks for greedy sampling with `ignore_eos` so each request produces exactly its output length, and times tokens as they arrive by the `usage.completion_tokens` of each stream chunk. The engine serves these through `engine serve`'s token-id `/v1/completions` route, so it pays the same HTTP, JSON and client costs as vLLM and SGLang. That is the difference from `results.md`, where the engine's numbers come from `engine bench` inside the process.

**The same work.** Prompts and output lengths come from `scripts/bench_workload.py` with fixed seeds (one seed per run and test, the same for every system), random tokens after BOS, so no two requests share a cached block unless a test asks for it. Each test, and each concurrency level or rate inside one, runs 3 warmup requests first, with prompts of their own: no prompt is sent twice to a server, so a prefix cache only helps where test 4 means it to.

**The same limits.** TinyLlama 1.1B Chat in BF16, context 2,048, at most 64 sequences at once (256 in test 6), and a memory share of 0.7 of the GPU's 8 GB for each system:

| | engine | vLLM | SGLang |
|---|---|---|---|
| memory share | `--gpu-memory-utilization 0.7` | `--gpu-memory-utilization 0.7` | `--mem-fraction-static 0.7` |
| sequences | `--max-batch 64` | `--max-num-seqs 64` | `--max-running-requests 64` |
| CUDA Graphs | `--graphs` (decode, up to 64) | default (`torch.compile` and graphs) | `--cuda-graph-max-bs-decode 64` |
| prefix cache off (test 4) | `--no-prefix-cache` | `--no-enable-prefix-caching` | `--disable-radix-cache` |
| token budget (test 5) | `--token-budget 512` | `--max-num-batched-tokens 512` | `--chunked-prefill-size 512` |

The three shares are not quite the same thing. vLLM's 0.7 caps everything its process holds; SGLang's static fraction covers weights and the KV pool, with activations and graphs outside it; the engine's flag (added for this comparison) gives the KV cache 0.7 of the total minus what the process has allocated since its CUDA context was made (the weights; the context itself, about 300 MB, is not counted, and the graphs and buffers come after the KV cache). So test 6 and test 7 also report the VRAM each server really took (`nvidia-smi` before launch and after the first request).

**Defaults otherwise.** Apart from the table, each system runs as shipped: vLLM and SGLang chunk prefills by their defaults (2,048 tokens per step on this GPU) and the engine prefills whole prompts, except in test 5, where all three use a budget of 512.

**Runs.** Three runs, interleaved: run 1 goes engine, vLLM, SGLang, run 2 starts with vLLM, run 3 with SGLang, so a slow stretch of the laptop does not land on one system. Each system gets four fresh servers per run (default, prefix cache off, budget 512, 256 sequences); every server is launched once before run 1 so compile caches are warm. Tables show the median of the three runs with the smallest and largest in brackets. Laptop on the Balanced power plan, plugged in, nothing else running.

## 1. Throughput at concurrency 1, 4, 16 and 64

64 prompt tokens and 64 output tokens per request; the client keeps exactly C requests in flight (a finished one is replaced at once), with max(32, 4C) requests in all. Output tokens per second over the whole run, as in the headline table of `README.md` (there: 144.9 at batch 1 and 1,738.5 at 16, in-process).

<!-- auto:compare-t1 -->
Not measured yet.
<!-- /auto:compare-t1 -->

## 2. Serving under load

120 requests per rate, Poisson arrivals at 1, 2, 4, 6 and 8 per second, prompts of 16 to 512 tokens and outputs of 16 to 256 (the workload of `results.md`, "Under load"). TTFT counts from the scheduled arrival. Goodput is the requests per second that meet the SLO of TTFT at most 500 ms and TPOT at most 50 ms. The current numbers in `README.md` (goodput 4.32 at 6 requests per second against vLLM's 6.30) were taken at 16 sequences; these use 64.

<!-- auto:compare-t2 -->
Not measured yet.
<!-- /auto:compare-t2 -->

## 3. A long prompt

One request at a time, a 2,040-token prompt and one output token (SGLang refuses inputs over 2,041 tokens at a context of 2,048, so 2,040 is the longest prompt all three accept), so TTFT is the prefill. Each run times 5 requests with different prompts after 2 warmups of the same length and keeps their median. `README.md`: 203 ms for 2,048 tokens in-process.

<!-- auto:compare-t3 -->
Not measured yet.
<!-- /auto:compare-t3 -->

## 4. A shared system prompt

32 requests at 2 per second, each a 1,024-token prefix shared by all of them (new in each run, so the first request is cold) followed by 64 tokens of its own, 32 output tokens. The engine's prefix cache hashes whole blocks of 16 tokens; vLLM's does the same; SGLang keeps a radix tree of tokens (RadixAttention). Each runs with its cache on and, on a separate server, off. `README.md`: 127 to 24 ms.

<!-- auto:compare-t4 -->
Not measured yet.
<!-- /auto:compare-t4 -->

## 5. A long prompt arriving mid-answer

15 short requests (32 to 256 prompt tokens, 128 output tokens) arrive 1/16 s apart; 0.2 s after the last one (while all 15 decode) a 1,917-token prompt arrives (also 128 output tokens) while they are decoding. The gaps are the times between consecutive tokens of the 15 short requests, seen by the client. All three use a token budget of 512 per step, so the long prompt is split into chunks that share steps with the decoding requests. `README.md`: longest gap 241 to 38 ms in-process.

<!-- auto:compare-t5 -->
Not measured yet.
<!-- /auto:compare-t5 -->

## 6. How many requests fit at the same memory share

192 requests arrive at once, each 1,536 prompt tokens and 256 output tokens, with room for 256 sequences, so the KV cache, not the sequence limit, decides how many run together. The client reads each server's running count from its metrics every 0.1 s (`requests.running`, `vllm:num_requests_running`, `sglang:num_running_reqs`) and keeps the peak; preemptions are the engine's and vLLM's preemptions and SGLang's retractions. KV cache tokens are what each server reports at start.

<!-- auto:compare-t6 -->
Not measured yet.
<!-- /auto:compare-t6 -->

## 7. Startup

From launching the server to its first answered request (the health check passing, then a one-token completion), on the default server of each run with warm compile caches. Weights, graphs and compile times are read from each server's own log: the engine's `loaded weights` and `captured CUDA Graphs` lines, vLLM's `Loading weights took`, `torch.compile takes` and `Graph capturing finished`, SGLang's `Engine startup timings` (its prefill and decode graphs). The first launch of vLLM and SGLang after installing takes minutes longer (compiling kernels); that cold start is not in the table.

<!-- auto:compare-t7 -->
Not measured yet.
<!-- /auto:compare-t7 -->

## What these numbers do not say

- One model, one small GPU. TinyLlama's decode is bound by reading 2.2 GB of weights per step; a larger model or a server GPU changes the balance between kernels, scheduling and Python overhead.
- The laptop's clocks move by 10 to 20% between runs; the brackets show how far.
- vLLM and SGLang are tuned for many GPUs and larger models; their defaults here are what a user gets on this laptop, not their best possible configuration.
