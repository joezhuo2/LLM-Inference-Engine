# The engine against vLLM and SGLang

Seven tests that put this engine next to vLLM and SGLang on the same laptop, the same model and the same memory share. `scripts/compare.py run` measures them and `scripts/compare.py report` fills the tables below from `results/compare/raw/`, writes `results/compare/summary.json` (read by the website's results page) and stamps each table with its date, commit and versions.

```bash
scripts/setup_vllm.sh && scripts/setup_sglang.sh
cmake --preset release && cmake --build --preset release
~/.venvs/llmie-vllm/bin/python scripts/compare.py run        # about 2 hours
~/.venvs/llmie-vllm/bin/python scripts/compare.py report
```

`run` resumes: a test whose raw file exists is skipped, so an interrupted run continues where it stopped (`--no-resume` measures again). `--systems`, `--tests` and `--runs` narrow it; `--quick` is a smoke run into `build/compare-quick`.

## In short

- **One at a time the engine keeps up.** At concurrency 1 and 4 it matches or slightly beats both (134 and 486 tokens/s against 130 and 486 for vLLM), and on a 2,040-token prompt it is within 5% (206 against 197 ms).
- **With many requests it falls behind.** At 16 in flight vLLM and SGLang produce 18% and 16% more tokens per second; at 64 they produce 55% and 44% more (3,959 and 3,670 against 2,547). The engine's decode step grows faster with the batch: 10.3 ms per token at 16 against about 8, the same gap `results.md` ("Batch size past 16") measures in-process.
- **Under live load the engine answers first but streams slower.** It has the lowest time to first token at every rate (32 to 43 ms at the median against 44 to 60), because it prefills whole prompts at once, and the highest time per token, which at 8 requests/s is 24 ms against 10 to 11.
- **Its prefix cache is the fastest of the three** on a shared 1,024-token system prompt: 22 ms to the first token against 30 for vLLM and 40 for SGLang, all three from about 100 to 120 ms with the cache off.
- **It holds the most requests at the same share** (109 at once against 90 and 71) because it hands the KV cache more of the memory, but it serves them slowest.
- **It starts in 3 seconds** against about a minute for both.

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
Measured 2026-12-12T16:08:33Z at commit 54044c8 on NVIDIA GeForce RTX 5060 Laptop GPU, 591.84, 8151 MiB, Windows power plan Balanced; vLLM 0.32.0 2.13.0, SGLang 1.0.0 2.14.1; median of 3 runs (min to max in brackets).

| system | conc. 1 tok/s | conc. 4 tok/s | conc. 16 tok/s | conc. 64 tok/s | TPOT p50 ms at 16 |
|---|---|---|---|---|---|
| engine | 134.3 (130.3 to 136.4) | 486.4 (467.7 to 493.5) | 1,387.4 (1,341.5 to 1,422.3) | 2,547.4 (2,507.9 to 2,735.9) | 10.26 |
| vLLM | 130.0 (127.6 to 130.9) | 485.9 (479.3 to 488.2) | 1,635.2 (1,621.4 to 1,657.5) | 3,958.7 (3,876.7 to 3,971.9) | 8.05 |
| SGLang | 129.8 (129.7 to 132.1) | 480.5 (479.6 to 484.2) | 1,613.8 (1,605.7 to 1,614.8) | 3,670.1 (3,659.0 to 3,793.0) | 7.92 |
<!-- /auto:compare-t1 -->

Reading it. The three are level until the batch matters: at 1 and 4 requests decode is bound by reading the 2.2 GB of weights, and the engine's kernels read them as fast as theirs. From 16 up the engine's step grows more per row (its attention and the small GEMMs at M = 16 to 64 are not yet as good as FlashAttention's and cuBLAS's tuned paths in vLLM and SGLang), so at 64 it reaches 2,547 tokens/s where vLLM reaches 3,959. In-process the engine made 2,773 at batch 64 (`results.md`), so this run is about 8% below that (a different arrival pattern and the HTTP path).

## 2. Serving under load

120 requests per rate, Poisson arrivals at 1, 2, 4, 6 and 8 per second, prompts of 16 to 512 tokens and outputs of 16 to 256 (the workload of `results.md`, "Under load"). TTFT counts from the scheduled arrival. Goodput is the requests per second that meet the SLO of TTFT at most 500 ms and TPOT at most 50 ms. The current numbers in `README.md` (goodput 4.32 at 6 requests per second against vLLM's 6.30) were taken at 16 sequences; these use 64.

<!-- auto:compare-t2 -->
Measured 2026-12-12T16:08:33Z at commit 54044c8 on NVIDIA GeForce RTX 5060 Laptop GPU, 591.84, 8151 MiB, Windows power plan Balanced; vLLM 0.32.0 2.13.0, SGLang 1.0.0 2.14.1; median of 3 runs (min to max in brackets).

| system | req/s | output tok/s | TTFT p50 ms | TTFT p99 ms | TPOT p50 ms | TPOT p99 ms | SLO met | goodput req/s | preemptions |
|---|---|---|---|---|---|---|---|---|---|
| engine | 1 | 130.4 | 32 | 112 | 8.8 | 11.2 | 100% | 0.99 (0.89 to 1.03) | 0 |
| vLLM | 1 | 130.5 | 44 | 77 | 7.8 | 8.9 | 100% | 0.99 (0.89 to 1.03) | 0 |
| SGLang | 1 | 130.7 | 46 | 84 | 7.7 | 8.6 | 100% | 0.99 (0.89 to 1.03) | 0 |
| engine | 2 | 283.0 | 33 | 66 | 9.3 | 12.5 | 100% | 2.00 (1.87 to 2.38) | 0 |
| vLLM | 2 | 283.7 | 46 | 81 | 8.1 | 9.4 | 100% | 2.01 (1.88 to 2.39) | 0 |
| SGLang | 2 | 283.8 | 47 | 80 | 8.1 | 9.6 | 100% | 2.01 (1.88 to 2.39) | 0 |
| engine | 4 | 632.1 | 36 | 70 | 12.6 | 16.4 | 100% | 4.66 (3.40 to 4.88) | 0 |
| vLLM | 4 | 645.4 | 51 | 102 | 8.7 | 10.6 | 100% | 4.87 (3.43 to 4.98) | 0 |
| SGLang | 4 | 645.1 | 52 | 103 | 9.1 | 11.8 | 100% | 4.88 (3.43 to 4.98) | 0 |
| engine | 6 | 757.5 | 39 | 79 | 14.5 | 18.4 | 100% | 5.67 (5.32 to 5.95) | 0 |
| vLLM | 6 | 782.0 | 56 | 110 | 9.0 | 11.1 | 100% | 5.88 (5.44 to 6.07) | 0 |
| SGLang | 6 | 783.2 | 56 | 104 | 9.5 | 12.4 | 100% | 5.89 (5.45 to 6.08) | 0 |
| engine | 8 | 930.9 | 43 | 90 | 23.7 | 26.7 | 100% | 6.59 (6.28 to 7.46) | 0 |
| vLLM | 8 | 1,014.0 | 60 | 111 | 9.9 | 13.1 | 100% | 7.18 (6.48 to 7.93) | 0 |
| SGLang | 8 | 1,014.4 | 58 | 102 | 10.6 | 14.6 | 100% | 7.18 (6.49 to 7.95) | 0 |
<!-- /auto:compare-t2 -->

Reading it. Every system met the SLO for every request at every rate (TTFT under 500 ms, TPOT under 50 ms), so goodput only follows the arrivals and the last request's finish; it does not separate them on this workload, and a tighter SLO (for example TPOT at most 15 ms) would. What does separate them: the engine's TTFT p50 is 12 to 17 ms lower at every rate, since a new prompt gets a whole prefill step of its own at once, and its TPOT climbs from 8.8 to 23.7 ms between 1 and 8 requests/s while vLLM's goes from 7.8 to 9.9. Those whole-prompt steps are the reason: each one stalls every running request, and at 8 requests/s they come often. vLLM and SGLang chunk prompts into steps they share with decoding, which costs the new request a little TTFT and protects everyone else's TPOT.

## 3. A long prompt

One request at a time, a 2,040-token prompt and one output token (SGLang refuses inputs over 2,041 tokens at a context of 2,048, so 2,040 is the longest prompt all three accept), so TTFT is the prefill. Each run times 5 requests with different prompts after 2 warmups of the same length and keeps their median. `README.md`: 203 ms for 2,048 tokens in-process.

<!-- auto:compare-t3 -->
Measured 2026-12-12T16:08:33Z at commit 54044c8 on NVIDIA GeForce RTX 5060 Laptop GPU, 591.84, 8151 MiB, Windows power plan Balanced; vLLM 0.32.0 2.13.0, SGLang 1.0.0 2.14.1; median of 3 runs (min to max in brackets).

| system | TTFT ms, 2,040-token prompt |
|---|---|
| engine | 206.3 (203.7 to 207.2) |
| vLLM | 197.4 (197.1 to 200.2) |
| SGLang | 196.9 (195.5 to 197.3) |
<!-- /auto:compare-t3 -->

Reading it. All three are compute bound on the tensor cores here (a 2,040-token prefill is about 4.5 TFLOP), and they land within 5% of each other; the engine's own FlashAttention-style prefill kernel is the slowest by 9 ms.

## 4. A shared system prompt

32 requests at 2 per second, each a 1,024-token prefix shared by all of them (new in each run, so the first request is cold) followed by 64 tokens of its own, 32 output tokens. The engine's prefix cache hashes whole blocks of 16 tokens; vLLM's does the same; SGLang keeps a radix tree of tokens (RadixAttention). Each runs with its cache on and, on a separate server, off. `README.md`: 127 to 24 ms.

<!-- auto:compare-t4 -->
Measured 2026-12-12T16:08:33Z at commit 54044c8 on NVIDIA GeForce RTX 5060 Laptop GPU, 591.84, 8151 MiB, Windows power plan Balanced; vLLM 0.32.0 2.13.0, SGLang 1.0.0 2.14.1; median of 3 runs (min to max in brackets).

| system | cache off: TTFT p50 ms | cache on: TTFT p50 ms | cache on: first request ms | cache on: later requests p50 ms |
|---|---|---|---|---|
| engine | 97.9 (96.1 to 102.2) | 21.6 (21.0 to 23.6) | 101 | 21.5 |
| vLLM | 110.5 (101.8 to 112.4) | 30.3 (30.0 to 34.5) | 103 | 30.0 |
| SGLang | 118.8 (115.4 to 123.5) | 40.0 (39.2 to 42.3) | 122 | 39.8 |
<!-- /auto:compare-t4 -->

Reading it. All three caches turn a 1,088-token prefill into a 64-token one; what is left is that prefill plus each server's fixed cost per request, and the engine's is the smallest. The first request of each run is cold in all three (about 100 to 120 ms, the same as with the cache off). SGLang's radix tree can match a prefix to the token, where the engine and vLLM match whole blocks of 16; with a prefix of exactly 64 blocks that does not matter here.

## 5. A long prompt arriving mid-answer

15 short requests (32 to 256 prompt tokens, 128 output tokens) arrive 1/16 s apart; 0.2 s after the last one (while all 15 decode) a 1,917-token prompt arrives (also 128 output tokens) while they are decoding. The gaps are the times between consecutive tokens of the 15 short requests, seen by the client. All three use a token budget of 512 per step, so the long prompt is split into chunks that share steps with the decoding requests. `README.md`: longest gap 241 to 38 ms in-process.

<!-- auto:compare-t5 -->
Measured 2026-12-12T16:08:33Z at commit 54044c8 on NVIDIA GeForce RTX 5060 Laptop GPU, 591.84, 8151 MiB, Windows power plan Balanced; vLLM 0.32.0 2.13.0, SGLang 1.0.0 2.14.1; median of 3 runs (min to max in brackets).

| system | decoding when it arrives | long prompt TTFT ms | gap p50 ms | gap p99 ms | largest gap ms |
|---|---|---|---|---|---|
| engine | 15 | 232 (223 to 232) | 14.3 | 57.4 (56.9 to 58.2) | 59 (58 to 60) |
| vLLM | 15 | 223 (218 to 225) | 8.4 | 50.4 (49.1 to 51.0) | 52 (51 to 52) |
| SGLang | 15 | 210 (201 to 226) | 8.1 | 26.4 (25.3 to 32.1) | 178 (168 to 179) |
<!-- /auto:compare-t5 -->

Reading it. With a budget of 512 the engine and vLLM split the long prompt into 4 chunks and run each in a step together with the 15 decoding requests, so the worst gap is one such step (59 and 52 ms). SGLang has the best typical gap (p99 26 ms) but the worst single one, 178 ms: by default it does not mix prefill chunks with decode (`enable_mixed_chunk` is false in its log), so the decoding requests wait while it runs the 4 chunks back to back. `--enable-mixed-chunk` would change that; the comparison keeps defaults.

## 6. How many requests fit at the same memory share

192 requests arrive at once, each 1,536 prompt tokens and 256 output tokens, with room for 256 sequences, so the KV cache, not the sequence limit, decides how many run together. The client reads each server's running count from its metrics every 0.1 s (`requests.running`, `vllm:num_requests_running`, `sglang:num_running_reqs`) and keeps the peak; preemptions are the engine's and vLLM's preemptions and SGLang's retractions. KV cache tokens are what each server reports at start.

<!-- auto:compare-t6 -->
Measured 2026-12-12T16:08:33Z at commit 54044c8 on NVIDIA GeForce RTX 5060 Laptop GPU, 591.84, 8151 MiB, Windows power plan Balanced; vLLM 0.32.0 2.13.0, SGLang 1.0.0 2.14.1; median of 3 runs (min to max in brackets).

| system | KV cache tokens | measured VRAM GiB | peak running requests | preemptions | output tok/s |
|---|---|---|---|---|---|
| engine | 167,808 | 5.90 | 109 | 16 | 492 |
| vLLM | 143,040 | 5.57 | 90 | 20 | 875 |
| SGLang | 127,678 | 6.12 | 71 | 0 | 1,167 |
<!-- /auto:compare-t6 -->

Reading it. The peak follows the KV cache size: 167,808 / 109 = 1,540 tokens per running request for the engine, 1,589 for vLLM and 1,798 for SGLang, which looks like room for the 256 output tokens reserved when it admits a request, so it never preempted (vLLM and the engine preempted 20 and 16 requests and recomputed them). The engine runs the most requests at once because its flag leaves the KV cache more memory than vLLM's (it took 5.90 GiB against vLLM's 5.57; SGLang took 6.12 GiB with the smallest cache, its activations and graphs being outside its share). But holding requests is not serving them: with up to 109 rows its decode step is slow enough that it finishes the 192 requests at 492 tokens/s, against 875 for vLLM and 1,167 for SGLang.

## 7. Startup

From launching the server to its first answered request (the health check passing, then a one-token completion), on the default server of each run with warm compile caches. Weights, graphs and compile times are read from each server's own log: the engine's `loaded weights` and `captured CUDA Graphs` lines, vLLM's `Loading weights took`, `torch.compile takes` and `Graph capturing finished`, SGLang's `Engine startup timings` (its prefill and decode graphs). The first launch of vLLM and SGLang after installing takes minutes longer (compiling kernels); that cold start is not in the table.

<!-- auto:compare-t7 -->
Measured 2026-12-12T16:08:33Z at commit 54044c8 on NVIDIA GeForce RTX 5060 Laptop GPU, 591.84, 8151 MiB, Windows power plan Balanced; vLLM 0.32.0 2.13.0, SGLang 1.0.0 2.14.1; median of 3 runs (min to max in brackets).

| system | ready s | weights s | graphs and compile s | VRAM GiB |
|---|---|---|---|---|
| engine | 3.1 (3.1 to 3.1) | 1.8 | 0.4 | 5.89 |
| vLLM | 61.1 (59.9 to 62.5) | 6.5 | 3.3 | 5.56 |
| SGLang | 64.9 (64.0 to 66.1) | 0.8 | 11.0 | 5.84 |
<!-- /auto:compare-t7 -->

Reading it. The engine is a single native binary: it maps the safetensors file, uploads 2.2 GB, captures decode graphs for 12 batch sizes and listens, in 3.1 s. vLLM and SGLang spend most of their minute starting Python processes, importing torch and their kernels, profiling memory and (SGLang) capturing prefill graphs as well as decode graphs; their compile caches were warm, and a cold first start took several minutes.

## Found while preparing this

The first full run of this comparison measured the engine with the client's connections kept alive, and its throughput at 64 requests came out at 1,457 tokens/s. The cause was in `engine serve`: it never set `TCP_NODELAY`, so Nagle's algorithm held back its small stream writes on a kept-alive connection, about 20 ms per request (256 requests at 64 at once took 11.3 s instead of 5.9). The server now sets it, and its HTTP worker threads went from 128 to 512, since 192 open streams had filled them in test 6. Every number above was measured after both fixes, with the client opening one connection per request for all three servers (kept-alive connections also hit two connection resets from vLLM's and SGLang's servers in that first run). The first run's data is not used.

## What these numbers do not say

- One model, one small GPU. TinyLlama's decode is bound by reading 2.2 GB of weights per step; a larger model or a server GPU changes the balance between kernels, scheduling and Python overhead.
- The laptop's clocks move by 10 to 20% between runs; the brackets show how far.
- vLLM and SGLang are tuned for many GPUs and larger models; their defaults here are what a user gets on this laptop, not their best possible configuration (SGLang's `--enable-mixed-chunk`, for one, would change test 5).
- The SLO of test 2 is loose enough that every system meets it everywhere; goodput does not rank them here.
