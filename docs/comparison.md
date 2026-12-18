# The engine against vLLM and SGLang

Eight tests that put this engine next to vLLM and SGLang on the same laptop, the same model and the same memory share. `scripts/compare.py run` measures them and `scripts/compare.py report` fills the tables below from `results/compare/raw/`, writes `results/compare/summary.json` (read by the website's results page) and stamps each table with its date, commit and versions.

```bash
scripts/setup_vllm.sh && scripts/setup_sglang.sh
cmake --preset release && cmake --build --preset release
~/.venvs/llmie-vllm/bin/python scripts/compare.py run        # about 3 hours
~/.venvs/llmie-vllm/bin/python scripts/compare.py report
```

`run` resumes: a test whose raw file exists is skipped, so an interrupted run continues where it stopped (`--no-resume` measures again). `--systems`, `--tests` and `--runs` narrow it; `--quick` is a smoke run into `build/compare-quick`.

## In short

- **One at a time the engine keeps up.** At concurrency 1 and 4 it is slightly ahead of both (130 and 475 tokens/s against 124 and 466 for vLLM); on a 2,040-token prompt it is 9% behind (226 against 207 ms).
- **With many requests it falls behind.** At 16 in flight vLLM and SGLang produce 16% and 12% more tokens per second; at 64 they produce 41% and 38% more (3,832 and 3,729 against 2,709). The engine's decode step grows faster with the batch: 10.7 ms per token at 16 against about 8, the same gap `results.md` ("Batch size past 16") measures in-process.
- **Under live load the engine answers first but streams slower.** It has the lowest median time to first token at every rate (36 to 55 ms against 47 to 62), and the highest time per token, which at 8 requests/s is 21 ms against 10 to 11.
- **Its prefix cache is the fastest of the three** on a shared 1,024-token system prompt: 24 ms to the first token against 34 for vLLM and 42 for SGLang. With the cache off it is the slowest (132 against 111 and 123 ms).
- **Chunked prefill, now the default, fixes the stall and not the decode step.** When a long prompt arrives, the longest wait between two tokens falls from 211 to 61 ms. Time per token under load falls by only about 8% at 8 requests/s, so most of the distance to vLLM is the decode step itself.
- **At the same memory share it serves the slowest**: 472 tokens/s on 192 long requests at once, against 852 and 1,128.
- **It starts in 3 seconds** against about a minute for both.

## How the comparison is set up

**One client for all three.** Every number comes from the same Python client (`aiohttp`, streaming `/v1/completions`), which sends token ids, asks for greedy sampling with `ignore_eos` so each request produces exactly its output length, and times tokens as they arrive by the `usage.completion_tokens` of each stream chunk. The engine serves these through `engine serve`'s token-id `/v1/completions` route, so it pays the same HTTP, JSON and client costs as vLLM and SGLang. That is the difference from `results.md`, where the engine's numbers come from `engine bench` inside the process.

**The same work.** Prompts and output lengths come from `scripts/bench_workload.py` with fixed seeds (one seed per run and test, the same for every system), random tokens after BOS, so no two requests share a cached block unless a test asks for it. Test 8 uses real conversations instead. Each test, and each concurrency level or rate inside one, runs 3 warmup requests first, with prompts of their own: no prompt is sent twice to a server, so a prefix cache only helps where test 4 means it to.

**The same limits.** TinyLlama 1.1B Chat in BF16, context 2,048, at most 64 sequences at once (256 in test 6), and a memory share of 0.7 of the GPU's 8 GB for each system:

| | engine | vLLM | SGLang |
|---|---|---|---|
| memory share | `--gpu-memory-utilization 0.7` | `--gpu-memory-utilization 0.7` | `--mem-fraction-static 0.7` |
| sequences | `--max-batch 64` | `--max-num-seqs 64` | `--max-running-requests 64` |
| CUDA Graphs | `--graphs` (decode, up to 64) | default (`torch.compile` and graphs) | `--cuda-graph-max-bs-decode 64` |
| prefix cache off (test 4) | `--no-prefix-cache` | `--no-enable-prefix-caching` | `--disable-radix-cache` |
| token budget (test 5) | `--token-budget 512` | `--max-num-batched-tokens 512` | `--chunked-prefill-size 512` |

The three shares are not quite the same thing. vLLM's 0.7 caps everything its process holds; SGLang's static fraction covers weights and the KV pool, with activations and graphs outside it; the engine's flag (added for this comparison) gives the KV cache 0.7 of the total minus what the process has allocated since its CUDA context was made (the weights; the context itself, about 300 MB, is not counted, and the graphs and buffers come after the KV cache). So test 6 and test 7 also report the VRAM each server really took (`nvidia-smi` before launch and after the first request).

**Defaults otherwise.** Apart from the table, each system runs as shipped: all three chunk prefills, vLLM and SGLang with 2,048 tokens per step on this GPU and the engine with 512, its default since 2026-12-15. In test 5 all three use 512. The engine also runs tests 1, 2, 3 and 5 on a fifth server with `--token-budget 0`, the whole-prompt steps that were its default before ("Whole prompts against chunks" below).

**Runs.** Three runs, interleaved: run 1 goes engine, vLLM, SGLang, run 2 starts with vLLM, run 3 with SGLang, so a slow stretch of the laptop does not land on one system. Each system gets four fresh servers per run (default, prefix cache off, budget 512, 256 sequences) and the engine a fifth (whole prompts); every server is launched once before run 1 so compile caches are warm. Tables show the median of the three runs with the smallest and largest in brackets. Laptop on the Balanced power plan, plugged in, nothing else running. Run 3 was measured twice: in the first attempt other work on the laptop disturbed all three systems (SGLang's median time per token at 4 and 6 requests/s read 69 and 87 ms against about 10 in the other runs, and vLLM took 178 s to start), so the whole run was repeated for all three with the laptop idle, and the first attempt is not used. These tables replace the ones of 2026-12-12 (commit 54044c8), when the engine still prefilled whole prompts; compare rows within a table, not across the two dates.

## 1. Throughput at concurrency 1, 4, 16 and 64

64 prompt tokens and 64 output tokens per request; the client keeps exactly C requests in flight (a finished one is replaced at once), with max(32, 4C) requests in all. Output tokens per second over the whole run, as in the headline table of `README.md` (there: 144.9 at batch 1 and 1,738.5 at 16, in-process).

<!-- auto:compare-t1 -->
Measured 2026-12-15T20:06:18Z at commit 551adee on NVIDIA GeForce RTX 5060 Laptop GPU, 591.84, 8151 MiB, Windows power plan Balanced; vLLM 0.32.0 2.13.0, SGLang 1.0.0 2.14.1; median of 3 runs (min to max in brackets).

| system | conc. 1 tok/s | conc. 4 tok/s | conc. 16 tok/s | conc. 64 tok/s | TPOT p50 ms at 16 |
|---|---|---|---|---|---|
| engine | 130.2 (129.5 to 134.4) | 474.9 (473.3 to 489.1) | 1,371.5 (1,365.8 to 1,398.7) | 2,708.7 (2,687.2 to 2,740.1) | 10.69 |
| vLLM | 124.3 (123.7 to 125.1) | 465.9 (447.8 to 472.6) | 1,588.5 (1,567.6 to 1,611.4) | 3,832.3 (3,711.1 to 3,916.8) | 8.35 |
| SGLang | 125.6 (125.1 to 125.7) | 457.6 (448.6 to 465.1) | 1,538.9 (1,433.2 to 1,570.5) | 3,728.6 (2,858.4 to 3,789.9) | 8.18 |
<!-- /auto:compare-t1 -->

Reading it. The three are level until the batch matters: at 1 and 4 requests decode is bound by reading the 2.2 GB of weights, and the engine's kernels read them as fast as theirs. From 16 up the engine's step grows more per row, so at 64 it reaches 2,709 tokens/s where vLLM reaches 3,832. A profile of a batch-64 decode step (`scripts/profile.sh nsys`, eager, 64 prompt and 64 output tokens, commit 551adee) says where: attention takes 5.6 of 12.8 ms of GPU time and the matrix multiplies 7.2, close to the 6.4 ms it takes just to read the weights, so attention is the part with room. With 512-token prompts attention takes 12.7 of 20.7 ms. In-process the engine made 2,773 at batch 64 (`results.md`), 2% above this run.

## 2. Serving under load

120 requests per rate, Poisson arrivals at 1, 2, 4, 6 and 8 per second, prompts of 16 to 512 tokens and outputs of 16 to 256 (the workload of `results.md`, "Under load"). TTFT counts from the scheduled arrival. Goodput is the requests per second that meet the SLO of TTFT at most 500 ms and TPOT at most 15 ms. Until 2026-12-15 the limit was 50 ms, which every system met at every rate. The current numbers in `README.md` (goodput 4.32 at 6 requests per second against vLLM's 6.30) were taken at 16 sequences; these use 64.

<!-- auto:compare-t2 -->
Measured 2026-12-15T20:06:18Z at commit 551adee on NVIDIA GeForce RTX 5060 Laptop GPU, 591.84, 8151 MiB, Windows power plan Balanced; vLLM 0.32.0 2.13.0, SGLang 1.0.0 2.14.1; median of 3 runs (min to max in brackets).

| system | req/s | output tok/s | TTFT p50 ms | TTFT p99 ms | TPOT p50 ms | TPOT p99 ms | SLO met | goodput req/s | preemptions |
|---|---|---|---|---|---|---|---|---|---|
| engine | 1 | 130.3 | 36 | 104 | 8.8 | 10.5 | 100% | 0.99 (0.89 to 1.03) | 0 |
| vLLM | 1 | 130.3 | 47 | 128 | 8.1 | 9.2 | 100% | 0.99 (0.89 to 1.03) | 0 |
| SGLang | 1 | 130.5 | 49 | 157 | 8.1 | 9.4 | 100% | 0.99 (0.89 to 1.03) | 0 |
| engine | 2 | 282.7 | 36 | 79 | 9.6 | 12.5 | 100% | 2.00 (1.87 to 2.37) | 0 |
| vLLM | 2 | 283.2 | 49 | 88 | 8.5 | 10.1 | 100% | 2.01 (1.88 to 2.38) | 0 |
| SGLang | 2 | 283.2 | 53 | 93 | 8.8 | 10.7 | 100% | 2.01 (1.88 to 2.38) | 0 |
| engine | 4 | 633.1 | 41 | 90 | 12.1 | 14.4 | 100% | 4.66 (3.39 to 4.88) | 0 |
| vLLM | 4 | 643.1 | 54 | 104 | 9.3 | 11.2 | 100% | 4.86 (3.42 to 4.96) | 0 |
| SGLang | 4 | 642.5 | 56 | 110 | 9.6 | 12.3 | 100% | 4.86 (3.41 to 4.96) | 0 |
| engine | 6 | 755.3 | 46 | 95 | 14.3 | 17.8 | 100% | 5.65 (5.30 to 5.96) | 0 |
| vLLM | 6 | 778.4 | 57 | 103 | 9.7 | 11.9 | 100% | 5.85 (5.42 to 6.05) | 0 |
| SGLang | 6 | 778.4 | 58 | 126 | 10.1 | 13.1 | 100% | 5.85 (5.42 to 6.05) | 0 |
| engine | 8 | 954.8 | 55 | 109 | 21.2 | 23.9 | 100% | 6.76 (6.26 to 7.41) | 0 |
| vLLM | 8 | 1,004.4 | 62 | 113 | 10.4 | 13.5 | 100% | 7.11 (6.45 to 7.88) | 0 |
| SGLang | 8 | 1,005.7 | 60 | 115 | 11.3 | 15.6 | 100% | 7.12 (6.44 to 7.89) | 0 |
<!-- /auto:compare-t2 -->

Reading it. Every system met the SLO for every request at every rate (TTFT under 500 ms, TPOT under 50 ms), so goodput only follows the arrivals and the last request's finish; it does not separate them on this workload, and a tighter SLO (for example TPOT at most 15 ms) would. What does separate them: the engine's TTFT p50 is 5 to 17 ms lower than theirs at every rate, and its TPOT climbs from 8.8 to 21.2 ms between 1 and 8 requests/s while vLLM's goes from 8.1 to 10.4. An earlier version of this page blamed whole-prompt prefill steps for that climb. With chunks the climb is nearly the same ("Whole prompts against chunks" below), so most of it is the decode step growing with the number of running requests.

## 3. A long prompt

One request at a time, a 2,040-token prompt and one output token (SGLang refuses inputs over 2,041 tokens at a context of 2,048, so 2,040 is the longest prompt all three accept), so TTFT is the prefill. Each run times 5 requests with different prompts after 2 warmups of the same length and keeps their median. `README.md`: 203 ms for 2,048 tokens in-process.

<!-- auto:compare-t3 -->
Measured 2026-12-15T20:06:18Z at commit 551adee on NVIDIA GeForce RTX 5060 Laptop GPU, 591.84, 8151 MiB, Windows power plan Balanced; vLLM 0.32.0 2.13.0, SGLang 1.0.0 2.14.1; median of 3 runs (min to max in brackets).

| system | TTFT ms, 2,040-token prompt |
|---|---|
| engine | 226.2 (225.0 to 228.6) |
| vLLM | 206.7 (205.7 to 207.4) |
| SGLang | 206.5 (205.1 to 217.9) |
<!-- /auto:compare-t3 -->

Reading it. All three are compute bound on the tensor cores here (a 2,040-token prefill is about 4.5 TFLOP). The engine is 9% behind, and part of that is the new default: it runs the prompt as 4 chunks of at most 512 tokens, 226 ms, where one whole-prompt step took 213 in the same runs. vLLM and SGLang run it as one step, since their default budget is 2,048.

## 4. A shared system prompt

32 requests at 2 per second, each a 1,024-token prefix shared by all of them (new in each run, so the first request is cold) followed by 64 tokens of its own, 32 output tokens. The engine's prefix cache hashes whole blocks of 16 tokens; vLLM's does the same; SGLang keeps a radix tree of tokens (RadixAttention). Each runs with its cache on and, on a separate server, off. `README.md`: 127 to 24 ms.

<!-- auto:compare-t4 -->
Measured 2026-12-15T20:06:18Z at commit 551adee on NVIDIA GeForce RTX 5060 Laptop GPU, 591.84, 8151 MiB, Windows power plan Balanced; vLLM 0.32.0 2.13.0, SGLang 1.0.0 2.14.1; median of 3 runs (min to max in brackets).

| system | cache off: TTFT p50 ms | cache on: TTFT p50 ms | cache on: first request ms | cache on: later requests p50 ms |
|---|---|---|---|---|
| engine | 131.7 (128.0 to 138.8) | 24.4 (23.8 to 26.9) | 118 | 24.3 |
| vLLM | 111.0 (109.1 to 116.3) | 33.9 (33.3 to 36.1) | 106 | 33.6 |
| SGLang | 123.1 (121.1 to 126.3) | 42.2 (40.0 to 52.8) | 127 | 41.9 |
<!-- /auto:compare-t4 -->

Reading it. All three caches turn a 1,088-token prefill into a 64-token one; what is left is that prefill plus each server's fixed cost per request, and the engine's is the smallest. With the cache off the engine is the slowest of the three. Its budget of 512 splits each 1,088-token prompt over three steps that also carry the decoding requests, which is the likely reason; this test was not run with whole prompts in the same session. SGLang's radix tree can match a prefix to the token, where the engine and vLLM match whole blocks of 16; with a prefix of exactly 64 blocks that does not matter here.

## 5. A long prompt arriving mid-answer

15 short requests (32 to 256 prompt tokens, 128 output tokens) arrive 1/16 s apart; 0.2 s after the last one (while all 15 decode) a 1,917-token prompt arrives (also 128 output tokens) while they are decoding. The gaps are the times between consecutive tokens of the 15 short requests, seen by the client. All three use a token budget of 512 per step, so the long prompt is split into chunks that share steps with the decoding requests. `README.md`: longest gap 241 to 38 ms in-process.

<!-- auto:compare-t5 -->
Measured 2026-12-15T20:06:18Z at commit 551adee on NVIDIA GeForce RTX 5060 Laptop GPU, 591.84, 8151 MiB, Windows power plan Balanced; vLLM 0.32.0 2.13.0, SGLang 1.0.0 2.14.1; median of 3 runs (min to max in brackets).

| system | decoding when it arrives | long prompt TTFT ms | gap p50 ms | gap p99 ms | largest gap ms |
|---|---|---|---|---|---|
| engine | 15 | 237 (211 to 239) | 15.1 | 59.7 (54.0 to 59.8) | 61 (55 to 62) |
| vLLM | 15 | 225 (210 to 236) | 9.0 | 52.1 (47.6 to 54.1) | 54 (49 to 55) |
| SGLang | 15 | 214 (201 to 217) | 8.9 | 26.4 (25.5 to 37.0) | 180 (166 to 186) |
<!-- /auto:compare-t5 -->

Reading it. With a budget of 512 the engine and vLLM split the long prompt into 4 chunks and run each in a step together with the 15 decoding requests, so the worst gap is one such step (61 and 54 ms). SGLang has the lowest p99 (26 ms) but the worst single gap, 180 ms: by default it does not mix prefill chunks with decode (`enable_mixed_chunk` is false in its log), so the decoding requests wait while it runs the 4 chunks back to back. `--enable-mixed-chunk` would change that; the comparison keeps defaults.

## 6. How many requests fit at the same memory share

192 requests arrive at once, each 1,536 prompt tokens and 256 output tokens, with room for 256 sequences, so the KV cache, not the sequence limit, decides how many run together. The client reads each server's running count from its metrics every 0.1 s (`requests.running`, `vllm:num_requests_running`, `sglang:num_running_reqs`) and keeps the peak; preemptions are the engine's and vLLM's preemptions and SGLang's retractions. KV cache tokens are what each server reports at start.

<!-- auto:compare-t6 -->
Measured 2026-12-15T20:06:18Z at commit 551adee on NVIDIA GeForce RTX 5060 Laptop GPU, 591.84, 8151 MiB, Windows power plan Balanced; vLLM 0.32.0 2.13.0, SGLang 1.0.0 2.14.1; median of 3 runs (min to max in brackets).

| system | KV cache tokens | measured VRAM GiB | peak running requests | preemptions | output tok/s |
|---|---|---|---|---|---|
| engine | 167,808 | 5.90 | 80 | 0 | 472 |
| vLLM | 143,040 | 5.57 | 90 | 20 | 852 |
| SGLang | 127,678 | 6.12 | 71 | 0 | 1,128 |
<!-- /auto:compare-t6 -->

Reading it. For vLLM and SGLang the peak follows the KV cache size: 1,589 and 1,798 tokens per running request, the second of which looks like room for the 256 output tokens reserved when it admits a request, so it never preempted (vLLM preempted 20 requests and recomputed them). The engine no longer fills its cache. On 2026-12-12, with whole prompts, it ran 109 requests at once and preempted 16; with 512 tokens per step, about 80 of them decode rows, a 1,536-token prompt takes 3 to 4 steps to enter, and a request leaves after 256 more, so about 80 run together (calculated: 256 / 3.6 = 71, plus the ones still prefilling) and none is preempted. Its throughput is the lowest either way, 472 tokens/s against 852 for vLLM and 1,128 for SGLang: the decode step is the limit, not the memory.

## 7. Startup

From launching the server to its first answered request (the health check passing, then a one-token completion), on the default server of each run with warm compile caches. Weights, graphs and compile times are read from each server's own log: the engine's `loaded weights` and `captured CUDA Graphs` lines, vLLM's `Loading weights took`, `torch.compile takes` and `Graph capturing finished`, SGLang's `Engine startup timings` (its prefill and decode graphs). The first launch of vLLM and SGLang after installing takes minutes longer (compiling kernels); that cold start is not in the table.

<!-- auto:compare-t7 -->
Measured 2026-12-15T20:06:18Z at commit 551adee on NVIDIA GeForce RTX 5060 Laptop GPU, 591.84, 8151 MiB, Windows power plan Balanced; vLLM 0.32.0 2.13.0, SGLang 1.0.0 2.14.1; median of 3 runs (min to max in brackets).

| system | ready s | weights s | graphs and compile s | VRAM GiB |
|---|---|---|---|---|
| engine | 3.1 (3.1 to 6.3) | 1.4 | 0.4 | 5.89 |
| vLLM | 60.3 (60.1 to 91.4) | 6.4 | 3.4 | 5.56 |
| SGLang | 65.6 (64.5 to 112.7) | 0.8 | 11.3 | 5.84 |
<!-- /auto:compare-t7 -->

Reading it. The engine is a single native binary: it maps the safetensors file, uploads 2.2 GB, captures decode graphs for 12 batch sizes and listens, in 3.1 s. vLLM and SGLang spend most of their minute starting Python processes, importing torch and their kernels, profiling memory and (SGLang) capturing prefill graphs as well as decode graphs; their compile caches were warm, and a cold first start took several minutes.

## 8. Real chat traffic, and what a token costs

Random tokens with uniform lengths are easy to repeat but nobody sends them. This test replays ShareGPT, conversations people shared from ChatGPT and the set vLLM's own serving benchmark uses: the first message of a randomly picked conversation, in TinyLlama's chat template, is the prompt, and the length of the recorded answer is how many tokens each system must produce. Conversations with under 4 tokens on either side, over 1,024 prompt tokens or over 2,040 in all are skipped, and none is sent twice in a rate. Arrivals are Poisson at 1 to 10 per second for about 60 seconds per rate. `scripts/chat_workload.py` downloads the file (673 MB, pinned by revision and SHA-256) on the first run; it is not part of this repository.

The target is the SLO of test 2: first token within 500 ms and at most 15 ms per token after it. "Met at 50 ms" counts the same requests against the old, loose limit.

<!-- auto:compare-t8 -->

<!-- /auto:compare-t8 -->

**Business numbers.** A server is only worth what it produces while its users are happy, so this takes, per system, the highest throughput among the rates where at least 90% of requests met the target. Dollars per million output tokens is the price of a GPU hour divided by the output tokens made in that hour; prompt tokens are served in the same hour and not billed separately.

<!-- auto:compare-business -->

<!-- /auto:compare-business -->

The prices are inputs, not measurements: `scripts/compare.py report --gpu-hour USD --kwh USD`. The defaults are $0.10 per GPU hour, the lowest [Vast.ai offer for a desktop RTX 5060](https://gpueconomy.com/providers/vast-ai) on 2026-12-09 (nobody rents out the laptop version, and the desktop card has a higher power limit), and $0.1817 per kWh, the [average US residential price](https://www.eia.gov/electricity/monthly/epm_table_grapher.php?t=epmt_5_6_a) in September 2026. The electricity column is the GPU alone, from the median of one `nvidia-smi` power reading per second during the run; the rest of the laptop is not in it. The rates step by 1 to 2 requests per second, so the true limit of a system lies between its rate and the next one.

## Whole prompts against chunks

The engine against itself, measured in the same runs as the tables above: steps that are all prefill or all decode (`--token-budget 0`, the default until 2026-12-15) and the default since, at most 512 tokens per step with decode rows first and prompts in chunks beside them.

<!-- auto:compare-prefill -->
Measured 2026-12-15T20:06:18Z at commit 551adee on NVIDIA GeForce RTX 5060 Laptop GPU, 591.84, 8151 MiB, Windows power plan Balanced; vLLM 0.32.0 2.13.0, SGLang 1.0.0 2.14.1; median of 3 runs (min to max in brackets).

| engine | whole prompts (`--token-budget 0`) | chunked, the default (512) |
|---|---|---|
| output tok/s, 1 in flight | 131.1 (129.6 to 135.9) | 130.2 (129.5 to 134.4) |
| output tok/s, 4 in flight | 475.0 (468.9 to 498.3) | 474.9 (473.3 to 489.1) |
| output tok/s, 16 in flight | 1,386.0 (1,367.9 to 1,388.3) | 1,371.5 (1,365.8 to 1,398.7) |
| output tok/s, 64 in flight | 2,552.7 (2,551.5 to 2,797.5) | 2,708.7 (2,687.2 to 2,740.1) |
| TTFT p50 ms at 1 req/s | 34 (33 to 35) | 36 (36 to 36) |
| TTFT p99 ms at 1 req/s | 115 (66 to 134) | 104 (75 to 114) |
| TPOT p50 ms at 1 req/s | 9.0 (8.8 to 9.1) | 8.8 (8.8 to 9.0) |
| TPOT p99 ms at 1 req/s | 10.4 (10.4 to 11.4) | 10.5 (10.5 to 10.9) |
| TTFT p50 ms at 2 req/s | 33 (33 to 34) | 36 (33 to 38) |
| TTFT p99 ms at 2 req/s | 71 (54 to 79) | 79 (57 to 81) |
| TPOT p50 ms at 2 req/s | 9.8 (9.6 to 10.3) | 9.6 (9.3 to 10.2) |
| TPOT p99 ms at 2 req/s | 13.0 (11.2 to 13.5) | 12.5 (11.3 to 12.9) |
| TTFT p50 ms at 4 req/s | 35 (35 to 38) | 41 (37 to 44) |
| TTFT p99 ms at 4 req/s | 87 (65 to 122) | 90 (80 to 129) |
| TPOT p50 ms at 4 req/s | 12.9 (11.5 to 12.9) | 12.1 (10.7 to 12.6) |
| TPOT p99 ms at 4 req/s | 16.9 (14.9 to 20.2) | 14.4 (13.3 to 18.5) |
| TTFT p50 ms at 6 req/s | 38 (37 to 39) | 46 (43 to 47) |
| TTFT p99 ms at 6 req/s | 85 (68 to 102) | 95 (90 to 108) |
| TPOT p50 ms at 6 req/s | 14.8 (14.6 to 15.9) | 14.3 (14.0 to 14.4) |
| TPOT p99 ms at 6 req/s | 18.3 (18.1 to 20.0) | 17.8 (16.5 to 17.8) |
| TTFT p50 ms at 8 req/s | 43 (41 to 45) | 55 (51 to 62) |
| TTFT p99 ms at 8 req/s | 88 (80 to 114) | 109 (102 to 139) |
| TPOT p50 ms at 8 req/s | 23.0 (16.9 to 27.8) | 21.2 (15.8 to 25.5) |
| TPOT p99 ms at 8 req/s | 28.1 (22.5 to 34.5) | 23.9 (20.7 to 31.3) |
| TTFT ms, 2,040-token prompt alone | 212.8 (208.7 to 216.1) | 226.2 (225.0 to 228.6) |
| long prompt TTFT ms, mid-answer | 198 (184 to 204) | 237 (211 to 239) |
| gap p99 ms, mid-answer | 33.5 (31.1 to 35.8) | 59.7 (54.0 to 59.8) |
| largest gap ms, mid-answer | 211 (195 to 216) | 61 (55 to 62) |
<!-- /auto:compare-prefill -->

Reading it. Chunking does what it is for: when a long prompt arrives while 15 requests decode, the longest wait between two tokens falls from 211 to 61 ms. The p99 gap goes the other way, from 34 to 60 ms, because one long stall becomes several medium ones, and the long prompt's own first token comes later (237 against 198 ms; 226 against 213 alone). Under load the median time per token is lower with chunks in every run from 2 requests/s up, by about 8% at 8 requests/s (23.0 to 21.2 ms), and the first token comes 3 to 12 ms later. Throughput is unchanged up to 16 in flight; at 64 the median is 6% higher, with overlapping ranges. So the default trades a little TTFT for no long stalls. It does not close the distance to vLLM's 10.4 ms at 8 requests/s.

## Found while preparing this

The first full run of this comparison measured the engine with the client's connections kept alive, and its throughput at 64 requests came out at 1,457 tokens/s. The cause was in `engine serve`: it never set `TCP_NODELAY`, so Nagle's algorithm held back its small stream writes on a kept-alive connection, about 20 ms per request (256 requests at 64 at once took 11.3 s instead of 5.9). The server now sets it, and its HTTP worker threads went from 128 to 512, since 192 open streams had filled them in test 6. Every number above was measured after both fixes, with the client opening one connection per request for all three servers (kept-alive connections also hit two connection resets from vLLM's and SGLang's servers in that first run). The first run's data is not used.

## What these numbers do not say

- One model, one small GPU. TinyLlama's decode is bound by reading 2.2 GB of weights per step; a larger model or a server GPU changes the balance between kernels, scheduling and Python overhead.
- The laptop's clocks move by 10 to 20% between runs; the brackets show how far.
- vLLM and SGLang are tuned for many GPUs and larger models; their defaults here are what a user gets on this laptop, not their best possible configuration (SGLang's `--enable-mixed-chunk`, for one, would change test 5).
- The SLO of test 2 is loose enough that every system meets it everywhere; goodput does not rank them here.
