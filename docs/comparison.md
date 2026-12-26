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

- **One at a time the engine keeps up.** At concurrency 1 and 4 it is slightly ahead of both (137 and 495 tokens/s against 130 and 489 for vLLM); on a 2,040-token prompt it is 11% behind vLLM (217 against 196 ms).
- **With many requests it falls behind, by less than before.** At 16 in flight vLLM and SGLang produce 7% and 4% more tokens per second; at 64 they produce 26% and 16% more (3,981 and 3,659 against 3,157). On 2026-12-18, before the grouped decode attention kernel (#94), those gaps were 18% and 15% at 16 and 53% and 45% at 64. The engine still takes 9.5 ms per token at 16 against about 8.0. In-process a 64-row step is now 76% matrix multiplies that run close to the time it takes to read the weights (`results.md`, "Batch size past 16"), so what is left is mostly host time per step; it was not isolated.
- **Under live load the engine answers first but streams slower.** It has the lowest median time to first token at every rate of test 2 (32 to 47 ms against 43 to 57 for vLLM), and the highest time per token at every rate but 2 requests/s, which at 8 requests/s is 17 ms against 10 for vLLM and 11 for SGLang. With the target at 15 ms per token, 30% of its requests meet it there; nearly all of vLLM's and SGLang's do.
- **On real chat traffic that gap costs the most.** Answers of about 320 tokens keep many requests running at once. The engine keeps 90% of requests inside the target up to 2 requests/s, vLLM and SGLang up to 10, the highest rate tried here. A later run puts vLLM's limit there: at 12 only 39% of its requests stay inside. At a rented GPU's price, a million output tokens inside the target cost $0.047 on the engine and $0.010 on the other two.
- **Its prefix cache is the fastest of the three** on a shared 1,024-token system prompt: 21 ms to the first token against 30 for vLLM and 42 for SGLang. With the cache off the three are close (116 against 115 and 121 ms).
- **Chunked prefill, now the default, fixes the stall and not the time per token.** When a long prompt arrives, the longest wait between two tokens falls from 199 to 59 ms. Time per token under load falls by only about 6% at 8 requests/s, so most of the distance to vLLM is in the time of each step, not in prefill stalls.
- **At the same memory share it serves the slowest**: 686 tokens/s on 192 long requests at once, against 843 and 1,175.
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

**Runs.** Three runs, interleaved: run 1 goes engine, vLLM, SGLang, run 2 starts with vLLM, run 3 with SGLang, so a slow stretch of the laptop does not land on one system. Each system gets four fresh servers per run (default, prefix cache off, budget 512, 256 sequences) and the engine a fifth (whole prompts); every server is launched once before run 1 so compile caches are warm. Tables show the median of the three runs with the smallest and largest in brackets. Laptop on the Balanced power plan with the CPU boost off, plugged in, nothing else running. The client reads the raw hardware clock (`CLOCK_MONOTONIC_RAW`), because WSL adjusts the speed of the normal one: on 2026-12-17 it ran 8.3% fast, and a full run timed with it was thrown away. These tables replace the ones of 2026-12-18 (commit 1a7968b), measured with the same client and the same vLLM and SGLang before the grouped decode attention kernel (#94). Those replaced the ones of 2026-12-15 (commit 551adee), measured before the second model (#236), with the normal clock, a looser target and without test 8; compare rows within a table, not across dates.

## 1. Throughput at concurrency 1, 4, 16 and 64

64 prompt tokens and 64 output tokens per request; the client keeps exactly C requests in flight (a finished one is replaced at once), with max(32, 4C) requests in all. Output tokens per second over the whole run, as in the headline table of `README.md` (there: 139.2 at batch 1 and 1,689.7 at 16, in-process, measured the same evening with the CPU boost on).

<!-- auto:compare-t1 -->
Measured 2026-12-21T13:56:37Z at commit 05c1f81d on NVIDIA GeForce RTX 5060 Laptop GPU, 591.84, 8151 MiB, Windows power plan Balanced; vLLM 0.32.0 2.13.0, SGLang 1.0.0 2.14.1; median of 3 runs (min to max in brackets).

| system | conc. 1 tok/s | conc. 4 tok/s | conc. 16 tok/s | conc. 64 tok/s | TPOT p50 ms at 16 |
|---|---|---|---|---|---|
| engine | 136.6 (136.4 to 147.2) | 495.2 (491.4 to 532.6) | 1,539.7 (1,513.0 to 1,585.7) | 3,157.1 (2,966.7 to 3,344.8) | 9.52 |
| vLLM | 130.2 (129.7 to 139.0) | 489.4 (487.1 to 519.9) | 1,644.5 (1,644.2 to 1,721.7) | 3,981.1 (3,924.5 to 4,136.1) | 7.94 |
| SGLang | 125.2 (123.5 to 130.5) | 458.2 (457.3 to 482.8) | 1,597.2 (1,463.3 to 1,623.0) | 3,659.3 (2,986.1 to 3,897.2) | 8.09 |
<!-- /auto:compare-t1 -->

Reading it. The three are level until the batch matters: at 1 and 4 requests decode is bound by reading the 2.2 GB of weights, and the engine's kernels read them as fast as theirs. From 16 up the engine falls behind, so at 64 it reaches 3,157 tokens/s where vLLM reaches 3,981. A profile of a batch-64 decode step (`scripts/profile.sh nsys`, eager, 64 prompt and 64 output tokens, commit 1b3ea87, `results.md` "Batch size past 16") says where the GPU time goes: attention takes 2.5 of 9.4 ms and the matrix multiplies 7.2, 13% above the 6.4 ms it takes just to read the weights, so at short contexts the GPU time has little room left. With 512-token prompts attention still takes 7.0 of 13.3 ms. In-process the engine made 3,824 at batch 64 with graphs and every request submitted at once (`results.md`), 21% above this run (calculated, and from another session of the same day with other power settings), so part of what it loses here is outside the GPU step: host time per step and the serving path, not isolated.

## 2. Serving under load

120 requests per rate, Poisson arrivals at 1, 2, 4, 6 and 8 per second, prompts of 16 to 512 tokens and outputs of 16 to 256 (the workload of `results.md`, "Under load"). TTFT counts from the scheduled arrival. Goodput is the requests per second that meet the SLO of TTFT at most 500 ms and TPOT at most 15 ms. Until 2026-12-15 the limit was 50 ms, which every system met at every rate. The numbers in `results.md`, "Under load" (goodput 4.32 at 6 requests per second against vLLM's 6.30) were taken at 16 sequences; these use 64.

<!-- auto:compare-t2 -->
Measured 2026-12-21T13:56:37Z at commit 05c1f81d on NVIDIA GeForce RTX 5060 Laptop GPU, 591.84, 8151 MiB, Windows power plan Balanced; vLLM 0.32.0 2.13.0, SGLang 1.0.0 2.14.1; median of 3 runs (min to max in brackets).

| system | req/s | output tok/s | TTFT p50 ms | TTFT p99 ms | TPOT p50 ms | TPOT p99 ms | SLO met | goodput req/s | preemptions |
|---|---|---|---|---|---|---|---|---|---|
| engine | 1 | 130.4 | 33 | 77 | 8.5 | 9.8 | 100% | 0.99 (0.89 to 1.03) | 0 |
| vLLM | 1 | 130.2 | 45 | 122 | 7.7 | 8.6 | 100% | 0.99 (0.89 to 1.03) | 0 |
| SGLang | 1 | 130.4 | 79 | 217 | 7.8 | 9.7 | 100% | 0.89 (0.89 to 1.03) | 0 |
| engine | 2 | 283.8 | 32 | 61 | 9.0 | 11.2 | 100% | 2.01 (1.88 to 2.38) | 0 |
| vLLM | 2 | 284.3 | 43 | 73 | 7.9 | 9.1 | 100% | 2.01 (1.88 to 2.38) | 0 |
| SGLang | 2 | 282.9 | 92 | 184 | 9.1 | 11.9 | 100% | 1.88 (1.09 to 2.00) | 0 |
| engine | 4 | 636.5 | 39 | 79 | 11.3 | 13.2 | 100% | 3.92 (3.40 to 4.91) | 0 |
| vLLM | 4 | 645.0 | 51 | 92 | 8.8 | 10.8 | 100% | 4.89 (3.43 to 4.98) | 0 |
| SGLang | 4 | 644.6 | 67 | 134 | 10.2 | 12.9 | 100% | 4.89 (3.42 to 4.89) | 0 |
| engine | 6 | 762.9 | 43 | 90 | 13.0 | 16.4 | 94% | 5.38 (5.31 to 5.63) | 0 |
| vLLM | 6 | 782.5 | 53 | 101 | 9.1 | 11.2 | 100% | 5.89 (5.45 to 5.99) | 0 |
| SGLang | 6 | 783.4 | 69 | 123 | 10.2 | 12.8 | 100% | 5.90 (5.19 to 6.00) | 0 |
| engine | 8 | 974.6 | 47 | 105 | 17.3 | 19.4 | 30% | 2.07 (0.96 to 5.83) | 0 |
| vLLM | 8 | 1,016.7 | 57 | 99 | 9.7 | 12.3 | 100% | 7.20 (6.50 to 7.63) | 0 |
| SGLang | 8 | 1,017.5 | 80 | 124 | 11.0 | 15.0 | 98% | 7.21 (6.35 to 7.53) | 0 |
<!-- /auto:compare-t2 -->

Reading it. Up to 4 requests/s every system keeps every request inside the target in the median run. At 6 the engine drops to 94% and at 8 to 30%, while vLLM stays at 100% and SGLang at 100% and 98%; with the old limit of 50 ms all three had a perfect score everywhere, so goodput said nothing. The engine's TTFT p50 is the lowest at every rate, and its TPOT climbs from 8.5 to 17.3 ms between 1 and 8 requests/s while vLLM's goes from 7.7 to 9.7. An earlier version of this page blamed whole-prompt prefill steps for that climb. With chunks the climb is nearly the same ("Whole prompts against chunks" below), so how prompts are scheduled is not the cause. In-process a step of 16 decode rows takes 8.3 ms with graphs (`results.md`), and at 8 requests/s about 17 requests run at once here (calculated: output tokens/s x time per token), so most of the climb is outside the decode kernels of a step that size; which part was not isolated. The engine's shares move a lot between runs near the limit (92, 13 and 30% at 8 requests/s), because each run draws its own arrivals. Its median goodput at 4 requests/s, 3.92, comes from the one run where it kept only 83% inside the target.

## 3. A long prompt

One request at a time, a 2,040-token prompt and one output token (SGLang refuses inputs over 2,041 tokens at a context of 2,048, so 2,040 is the longest prompt all three accept), so TTFT is the prefill. Each run times 5 requests with different prompts after 2 warmups of the same length and keeps their median. `performance.md`: 203 ms for 2,048 tokens in-process.

<!-- auto:compare-t3 -->
Measured 2026-12-21T13:56:37Z at commit 05c1f81d on NVIDIA GeForce RTX 5060 Laptop GPU, 591.84, 8151 MiB, Windows power plan Balanced; vLLM 0.32.0 2.13.0, SGLang 1.0.0 2.14.1; median of 3 runs (min to max in brackets).

| system | TTFT ms, 2,040-token prompt |
|---|---|
| engine | 217.0 (184.2 to 217.6) |
| vLLM | 196.0 (167.4 to 196.8) |
| SGLang | 194.2 (192.8 to 194.6) |
<!-- /auto:compare-t3 -->

Reading it. All three are compute bound on the tensor cores here (a 2,040-token prefill is about 4.5 TFLOP). The engine is 11% behind vLLM and 12% behind SGLang, and part of that is its default: it runs the prompt as 4 chunks of at most 512 tokens, 217 ms, where one whole-prompt step took 202 in the same runs. vLLM and SGLang run it as one step, since their default budget is 2,048.

## 4. A shared system prompt

32 requests at 2 per second, each a 1,024-token prefix shared by all of them (new in each run, so the first request is cold) followed by 64 tokens of its own, 32 output tokens. The engine's prefix cache hashes whole blocks of 16 tokens; vLLM's does the same; SGLang keeps a radix tree of tokens (RadixAttention). Each runs with its cache on and, on a separate server, off. In-process (`results.md`, "Prefix caching"): 127 to 24 ms.

<!-- auto:compare-t4 -->
Measured 2026-12-21T13:56:37Z at commit 05c1f81d on NVIDIA GeForce RTX 5060 Laptop GPU, 591.84, 8151 MiB, Windows power plan Balanced; vLLM 0.32.0 2.13.0, SGLang 1.0.0 2.14.1; median of 3 runs (min to max in brackets).

| system | cache off: TTFT p50 ms | cache on: TTFT p50 ms | cache on: first request ms | cache on: later requests p50 ms |
|---|---|---|---|---|
| engine | 116.5 (104.9 to 123.0) | 20.8 (19.9 to 43.6) | 110 | 20.6 |
| vLLM | 115.0 (93.3 to 143.0) | 30.2 (29.8 to 31.7) | 101 | 29.9 |
| SGLang | 120.8 (112.9 to 128.4) | 41.5 (37.7 to 43.5) | 118 | 40.7 |
<!-- /auto:compare-t4 -->

Reading it. All three caches turn a 1,088-token prefill into a 64-token one; what is left is that prefill plus each server's fixed cost per request, and the engine's is the smallest. With the cache off the three are within 5% of each other (115 to 121 ms, the engine at 116), and the runs spread more than that (vLLM's from 93 to 143 ms), so their order is not settled. The engine's budget of 512 splits each 1,088-token prompt over three steps that also carry the decoding requests; this test was not run with whole prompts in the same session, so what that costs here was not isolated. SGLang's radix tree can match a prefix to the token, where the engine and vLLM match whole blocks of 16; with a prefix of exactly 64 blocks that does not matter here.

## 5. A long prompt arriving mid-answer

15 short requests (32 to 256 prompt tokens, 128 output tokens) arrive 1/16 s apart; 0.2 s after the last one (while all 15 decode) a 1,917-token prompt arrives (also 128 output tokens) while they are decoding. The gaps are the times between consecutive tokens of the 15 short requests, seen by the client. All three use a token budget of 512 per step, so the long prompt is split into chunks that share steps with the decoding requests. In-process (`results.md`, "Under load"): the longest gap falls from 241 to 67 ms at the same budget of 512.

<!-- auto:compare-t5 -->
Measured 2026-12-21T13:56:37Z at commit 05c1f81d on NVIDIA GeForce RTX 5060 Laptop GPU, 591.84, 8151 MiB, Windows power plan Balanced; vLLM 0.32.0 2.13.0, SGLang 1.0.0 2.14.1; median of 3 runs (min to max in brackets).

| system | decoding when it arrives | long prompt TTFT ms | gap p50 ms | gap p99 ms | largest gap ms |
|---|---|---|---|---|---|
| engine | 15 | 223 (195 to 231) | 14.3 | 57.4 (49.6 to 58.0) | 59 (52 to 59) |
| vLLM | 15 | 216 (189 to 224) | 8.3 | 49.9 (41.4 to 51.1) | 51 (42 to 52) |
| SGLang | 15 | 212 (206 to 217) | 8.0 | 30.1 (27.5 to 37.5) | 175 (170 to 180) |
<!-- /auto:compare-t5 -->

Reading it. With a budget of 512 the engine and vLLM split the long prompt into 4 chunks and run each in a step together with the 15 decoding requests, so the worst gap is one such step (59 and 51 ms). SGLang has the lowest p99 (30 ms) but the worst single gap, 175 ms: by default it does not mix prefill chunks with decode (`enable_mixed_chunk` is false in its log), so the decoding requests wait while it runs the 4 chunks back to back. `--enable-mixed-chunk` would change that; the comparison keeps defaults.

## 6. How many requests fit at the same memory share

192 requests arrive at once, each 1,536 prompt tokens and 256 output tokens, with room for 256 sequences, so the KV cache, not the sequence limit, decides how many run together. The client reads each server's running count from its metrics every 0.1 s (`requests.running`, `vllm:num_requests_running`, `sglang:num_running_reqs`) and keeps the peak; preemptions are the engine's and vLLM's preemptions and SGLang's retractions. KV cache tokens are what each server reports at start.

<!-- auto:compare-t6 -->
Measured 2026-12-21T13:56:37Z at commit 05c1f81d on NVIDIA GeForce RTX 5060 Laptop GPU, 591.84, 8151 MiB, Windows power plan Balanced; vLLM 0.32.0 2.13.0, SGLang 1.0.0 2.14.1; median of 3 runs (min to max in brackets).

| system | KV cache tokens | measured VRAM GiB | peak running requests | preemptions | output tok/s |
|---|---|---|---|---|---|
| engine | 167,808 | 5.91 | 80 | 0 | 686 |
| vLLM | 143,040 | 5.57 | 90 | 20 | 843 |
| SGLang | 127,678 | 6.12 | 71 | 0 | 1,175 |
<!-- /auto:compare-t6 -->

Reading it. For vLLM and SGLang the peak follows the KV cache size: 1,589 and 1,798 tokens per running request, the second of which looks like room for the 256 output tokens reserved when it admits a request, so it never preempted (vLLM preempted 20 requests and recomputed them). The engine no longer fills its cache. On 2026-12-12, with whole prompts, it ran 109 requests at once and preempted 16; with 512 tokens per step, about 80 of them decode rows, a 1,536-token prompt takes 3 to 4 steps to enter, and a request leaves after 256 more, so about 80 run together (calculated: 256 / 3.6 = 71, plus the ones still prefilling) and none is preempted. Its throughput is the lowest either way, 686 tokens/s against 843 for vLLM and 1,175 for SGLang: it runs more requests at once than SGLang and still makes less, so the time per step is the limit, not the memory; which part of the step was not isolated in this test.

## 7. Startup

From launching the server to its first answered request (the health check passing, then a one-token completion), on the default server of each run with warm compile caches. Weights, graphs and compile times are read from each server's own log: the engine's `loaded weights` and `captured CUDA Graphs` lines, vLLM's `Loading weights took`, `torch.compile takes` and `Graph capturing finished`, SGLang's `Engine startup timings` (its prefill and decode graphs). The first launch of vLLM and SGLang after installing takes minutes longer (compiling kernels); that cold start is not in the table.

<!-- auto:compare-t7 -->
Measured 2026-12-21T13:56:37Z at commit 05c1f81d on NVIDIA GeForce RTX 5060 Laptop GPU, 591.84, 8151 MiB, Windows power plan Balanced; vLLM 0.32.0 2.13.0, SGLang 1.0.0 2.14.1; median of 3 runs (min to max in brackets).

| system | ready s | weights s | graphs and compile s | VRAM GiB |
|---|---|---|---|---|
| engine | 3.1 (2.9 to 6.3) | 1.3 | 0.7 | 5.89 |
| vLLM | 63.1 (57.3 to 77.8) | 6.3 | 3.5 | 5.56 |
| SGLang | 68.6 (63.8 to 87.5) | 0.9 | 12.3 | 5.84 |
<!-- /auto:compare-t7 -->

Reading it. The engine is a single native binary: it maps the safetensors file, uploads 2.2 GB, captures decode graphs for 12 batch sizes and listens, in 3.1 s. vLLM and SGLang spend most of their minute starting Python processes, importing torch and their kernels, profiling memory and (SGLang) capturing prefill graphs as well as decode graphs; their compile caches were warm, and a cold first start took several minutes.

## 8. Real chat traffic, and what a token costs

Random tokens with uniform lengths are easy to repeat but nobody sends them. This test replays ShareGPT, conversations people shared from ChatGPT and the set vLLM's own serving benchmark uses: the first message of a randomly picked conversation, in TinyLlama's chat template, is the prompt, and the length of the recorded answer is how many tokens each system must produce. Conversations with under 4 tokens on either side, over 1,024 prompt tokens or over 2,040 in all are skipped, and none is sent twice in a rate. Arrivals are Poisson at 1 to 10 per second for about 60 seconds per rate. `scripts/chat_workload.py` downloads the file (673 MB, pinned by revision and SHA-256) on the first run; it is not part of this repository.

The target is the SLO of test 2: first token within 500 ms and at most 15 ms per token after it. "Met at 50 ms" counts the same requests against the old, loose limit.

<!-- auto:compare-t8 -->
Measured 2026-12-21T13:56:37Z at commit 05c1f81d on NVIDIA GeForce RTX 5060 Laptop GPU, 591.84, 8151 MiB, Windows power plan Balanced; vLLM 0.32.0 2.13.0, SGLang 1.0.0 2.14.1; median of 3 runs (min to max in brackets).

| system | req/s | output tok/s | TTFT p50 ms | TTFT p99 ms | TPOT p50 ms | TPOT p99 ms | SLO met | met at 50 ms | goodput req/s | GPU W |
|---|---|---|---|---|---|---|---|---|---|---|
| engine | 1 | 336 | 21 | 91 | 10.1 | 12.4 | 100% | 100% | 1.10 (0.82 to 1.10) | 60 |
| vLLM | 1 | 336 | 33 | 96 | 7.7 | 7.9 | 100% | 100% | 1.09 (0.83 to 1.11) | 60 |
| SGLang | 1 | 336 | 48 | 112 | 7.9 | 8.4 | 100% | 100% | 1.10 (0.83 to 1.10) | 60 |
| engine | 2 | 592 | 24 | 105 | 11.7 | 15.7 | 97 (70 to 100)% | 100% | 1.52 (1.32 to 1.85) | 59 |
| vLLM | 2 | 617 | 33 | 106 | 8.0 | 8.7 | 100% | 100% | 1.99 (1.57 to 2.00) | 60 |
| SGLang | 2 | 613 | 51 | 164 | 8.5 | 10.2 | 100 (99 to 100)% | 100% | 1.97 (1.58 to 2.00) | 60 |
| engine | 3 | 823 | 32 | 108 | 15.7 | 20.5 | 42 (42 to 47)% | 100% | 1.08 (1.06 to 1.24) | 58 |
| vLLM | 3 | 846 | 34 | 96 | 8.1 | 9.4 | 100% | 100% | 2.69 (2.62 to 2.84) | 60 |
| SGLang | 3 | 832 | 65 | 178 | 9.0 | 13.5 | 100 (92 to 100)% | 100% | 2.69 (2.35 to 2.77) | 60 |
| engine | 4 | 1,087 | 47 | 135 | 25.5 | 30.6 | 11 (5 to 18)% | 100% | 0.38 (0.18 to 0.57) | 53 |
| vLLM | 4 | 1,259 | 39 | 110 | 8.9 | 10.3 | 100 (45 to 100)% | 100% | 3.70 (1.59 to 4.07) | 60 |
| SGLang | 4 | 1,263 | 59 | 129 | 9.5 | 13.2 | 100 (100 to 100)% | 100% | 3.77 (3.71 to 4.04) | 59 |
| engine | 6 | 1,437 | 84 | 9,069 | 33.0 | 39.3 | 3 (1 to 4)% | 59% | 0.13 (0.04 to 0.16) | 48 |
| vLLM | 6 | 1,862 | 47 | 131 | 10.2 | 14.2 | 99 (28 to 100)% | 100% | 5.63 (1.46 to 5.91) | 59 |
| SGLang | 6 | 1,859 | 83 | 172 | 10.9 | 15.7 | 98 (98 to 99)% | 100% | 5.55 (5.50 to 5.92) | 59 |
| engine | 8 | 1,590 | 8,283 | 22,435 | 35.5 | 40.6 | 2 (2 to 2)% | 26% | 0.08 (0.08 to 0.10) | 48 |
| vLLM | 8 | 2,410 | 53 | 135 | 11.0 | 15.3 | 99 (2 to 100)% | 100% | 7.40 (0.13 to 7.46) | 59 |
| SGLang | 8 | 2,403 | 72 | 159 | 11.2 | 15.2 | 99 (0 to 99)% | 100% | 7.32 (0.00 to 7.47) | 59 |
| engine | 10 | 1,636 | 14,298 | 39,931 | 35.4 | 39.5 | 2 (0 to 2)% | 16% | 0.08 (0.00 to 0.10) | 48 |
| vLLM | 10 | 2,834 | 60 | 158 | 12.1 | 16.6 | 96 (6 to 100)% | 100% | 8.52 (0.52 to 9.27) | 59 |
| SGLang | 10 | 2,842 | 70 | 141 | 12.9 | 16.6 | 95 (88 to 96)% | 100% | 8.55 (7.99 to 8.79) | 59 |
<!-- /auto:compare-t8 -->

**Business numbers.** A server is only worth what it produces while its users are happy, so this takes, per system, the highest throughput among the rates where at least 90% of requests met the target. Dollars per million output tokens is the price of a GPU hour divided by the output tokens made in that hour; prompt tokens are served in the same hour and not billed separately.

<!-- auto:compare-business -->
Measured 2026-12-21T13:56:37Z at commit 05c1f81d on NVIDIA GeForce RTX 5060 Laptop GPU, 591.84, 8151 MiB, Windows power plan Balanced; vLLM 0.32.0 2.13.0, SGLang 1.0.0 2.14.1; median of 3 runs (min to max in brackets).

| system | highest rate inside the target | output tok/s per GPU | $ per 1M output tokens, rented GPU | $ per 1M output tokens, electricity only |
|---|---|---|---|---|
| engine | 2 req/s | 592 (459 to 624) | 0.0469 | 0.0051 |
| vLLM | 10 req/s | 2,834 (2,635 to 2,933) | 0.0098 | 0.0011 |
| SGLang | 10 req/s | 2,842 (2,830 to 2,871) | 0.0098 | 0.0011 |
<!-- /auto:compare-business -->

Reading it. ShareGPT's answers are long (about 320 tokens against 136 in test 2), so requests overlap more, and that is where the engine's slower time per token hurts. It feeds itself: a slower step keeps each request longer, which makes the next batch larger and the step slower still. At 4 requests/s the engine streams at 26 ms per token where vLLM needs 8.9, which works out to about 33 requests running at once against 11 (calculated: rate x tokens x time per token). From 6 requests/s up the engine cannot keep up at all: it tops out near 1,640 tokens/s, and at 8 and 10 requests/s the median first token waits 8 and 14 seconds. Its GPU power falls from 60 to 48 W at the same time, so the chip is not working at its limit; with attention cut by the grouped kernel (#94), host time per step is the likely reason, but it was not isolated. At 1 request/s the engine met the target for every request in all three runs; at 2 its median is 97%, with 70 to 100% between runs.

Inside the target the engine makes 592 tokens/s, so a million tokens cost 4.8 times what they cost on vLLM and SGLang. Without a target, at its full 1,636 tokens/s, they would cost $0.017 (calculated), 1.7 times their price. The gap is a latency gap first. For SGLang the throughput is a floor and the cost a ceiling, since 10 requests/s was the highest rate tried and it still met the target there; for vLLM the next section finds the limit.

The prices are inputs, not measurements: `scripts/compare.py report --gpu-hour USD --kwh USD`. The defaults are $0.10 per GPU hour, the lowest [Vast.ai offer for a desktop RTX 5060](https://gpueconomy.com/providers/vast-ai) on 2026-12-09 (nobody rents out the laptop version, and the desktop card has a higher power limit), and $0.1817 per kWh, the [average US residential price](https://www.eia.gov/electricity/monthly/epm_table_grapher.php?t=epmt_5_6_a) in September 2026. The electricity column is the GPU alone, from the median of one `nvidia-smi` power reading per second during the run; the rest of the laptop is not in it. The rates step by 1 to 2 requests per second, so the true limit of a system lies between its rate and the next one.

### Where vLLM stops

One run on 2026-12-26 with the same client, limits and target, 60 seconds per rate (`load_check.py vllm --rates 10,12,14,16,18,20 --seconds 60`, raw numbers in `results/compare/vllm_limit.json`).

| req/s | inside the target | TTFT p50 ms | TTFT p99 ms | TPOT p50 ms | TPOT p99 ms | output tok/s |
|---|---|---|---|---|---|---|
| 10 | 98% | 49 | 122 | 11.8 | 15.7 | 2,496 |
| 12 | 39% | 99 | 1,110 | 15.5 | 19.9 | 3,404 |
| 14 | 12% | 4,513 | 9,183 | 16.2 | 20.1 | 3,487 |
| 16 | 6% | 10,396 | 19,748 | 16.6 | 20.4 | 3,552 |
| 18 | 4% | 10,979 | 25,381 | 16.3 | 21.1 | 3,622 |
| 20 | 3% | 19,850 | 37,653 | 16.3 | 21.3 | 3,645 |

vLLM's limit is 10 requests/s, with the next rate tried at 12. There its median time per token is 15.5 ms, just over the 15 ms target. From 14 up requests arrive faster than it finishes them, so the median first token waits 4.5 seconds or more while throughput levels off near 3,600 tokens/s. This is one run, not the median of three as in the table above.

## The quick check after a change

`compare.py` takes hours. To see whether a change helps under real chat traffic, `scripts/load_check.py` replays ShareGPT at 2, 4, 6 and 8 requests/s for 45 seconds each against two engine builds and prints one table with before and after. It uses the client, limits and target of test 8, sends both builds the same requests, and swaps which build goes first at every rate.

```bash
~/.venvs/llmie-vllm/bin/python scripts/load_check.py before=../main/build/release/bin/engine after=build/release/bin/engine
```

It took 8.7 minutes on 2026-12-26 with the same binary on both sides, which shows how far two equal builds land apart (`results/compare/load_check_noise.json`):

| req/s | inside the target | TTFT p50 ms | TTFT p99 ms | TPOT p50 ms | TPOT p99 ms | output tok/s | GPU W |
|---|---|---|---|---|---|---|---|
| 2 | 100% → 100% | 26 → 25 (-5%) | 106 → 104 (-2%) | 12.0 → 12.1 (+1%) | 14.5 → 13.6 (-6%) | 591 → 597 (+1%) | 60 → 60 (+0%) |
| 4 | 19% → 22% | 35 → 32 (-9%) | 121 → 116 (-4%) | 19.2 → 18.0 (-6%) | 21.6 → 21.7 (+1%) | 984 → 986 (+0%) | 59 → 59 (+0%) |
| 6 | 7% → 7% | 44 → 44 (+0%) | 276 → 271 (-2%) | 23.0 → 22.7 (-1%) | 26.4 → 26.2 (-1%) | 1,631 → 1,637 (+0%) | 59 → 59 (+0%) |
| 8 | 4% → 4% | 120 → 99 (-18%) | 4,928 → 4,460 (-9%) | 24.7 → 23.8 (-4%) | 27.9 → 26.9 (-4%) | 1,993 → 2,012 (+1%) | 56 → 57 (+2%) |

A change is worth believing when it moves a number by more than that. The time to first token at 8 requests/s is the least reliable, because the engine is past its limit there and a queue builds up. Numbers for `results.md` still come from `compare.py`, three runs each.

## Whole prompts against chunks

The engine against itself, measured in the same runs as the tables above: steps that are all prefill or all decode (`--token-budget 0`, the default until 2026-12-15) and the default since, at most 512 tokens per step with decode rows first and prompts in chunks beside them.

<!-- auto:compare-prefill -->
Measured 2026-12-21T13:56:37Z at commit 05c1f81d on NVIDIA GeForce RTX 5060 Laptop GPU, 591.84, 8151 MiB, Windows power plan Balanced; vLLM 0.32.0 2.13.0, SGLang 1.0.0 2.14.1; median of 3 runs (min to max in brackets).

| engine | whole prompts (`--token-budget 0`) | chunked, the default (512) |
|---|---|---|
| output tok/s, 1 in flight | 137.0 (136.7 to 148.7) | 136.6 (136.4 to 147.2) |
| output tok/s, 4 in flight | 494.7 (494.5 to 535.0) | 495.2 (491.4 to 532.6) |
| output tok/s, 16 in flight | 1,538.1 (1,534.4 to 1,601.1) | 1,539.7 (1,513.0 to 1,585.7) |
| output tok/s, 64 in flight | 3,165.7 (3,127.7 to 3,170.4) | 3,157.1 (2,966.7 to 3,344.8) |
| TTFT p50 ms at 1 req/s | 30 (28 to 32) | 33 (30 to 52) |
| TTFT p99 ms at 1 req/s | 93 (67 to 103) | 77 (52 to 113) |
| TPOT p50 ms at 1 req/s | 8.6 (8.0 to 8.6) | 8.5 (8.0 to 8.6) |
| TPOT p99 ms at 1 req/s | 10.6 (9.2 to 10.7) | 9.8 (8.8 to 11.4) |
| TTFT p50 ms at 2 req/s | 30 (29 to 31) | 32 (31 to 39) |
| TTFT p99 ms at 2 req/s | 58 (47 to 69) | 61 (54 to 80) |
| TPOT p50 ms at 2 req/s | 9.1 (8.9 to 10.3) | 9.0 (8.8 to 9.4) |
| TPOT p99 ms at 2 req/s | 11.9 (10.8 to 13.2) | 11.2 (10.5 to 11.6) |
| TTFT p50 ms at 4 req/s | 33 (29 to 36) | 39 (33 to 45) |
| TTFT p99 ms at 4 req/s | 69 (63 to 116) | 79 (67 to 131) |
| TPOT p50 ms at 4 req/s | 11.8 (10.1 to 12.2) | 11.3 (9.8 to 11.7) |
| TPOT p99 ms at 4 req/s | 14.3 (11.8 to 18.2) | 13.2 (11.3 to 18.0) |
| TTFT p50 ms at 6 req/s | 34 (34 to 38) | 43 (40 to 57) |
| TTFT p99 ms at 6 req/s | 76 (64 to 80) | 90 (88 to 120) |
| TPOT p50 ms at 6 req/s | 13.7 (12.9 to 14.1) | 13.0 (12.3 to 13.3) |
| TPOT p99 ms at 6 req/s | 18.0 (15.1 to 18.1) | 16.4 (14.2 to 16.8) |
| TTFT p50 ms at 8 req/s | 40 (34 to 41) | 47 (42 to 50) |
| TTFT p99 ms at 8 req/s | 82 (63 to 106) | 105 (73 to 114) |
| TPOT p50 ms at 8 req/s | 18.5 (14.0 to 19.4) | 17.3 (13.0 to 17.6) |
| TPOT p99 ms at 8 req/s | 22.3 (18.4 to 27.5) | 19.4 (16.5 to 23.3) |
| TTFT ms, 2,040-token prompt alone | 201.7 (171.6 to 202.1) | 217.0 (184.2 to 217.6) |
| long prompt TTFT ms, mid-answer | 187 (160 to 187) | 223 (195 to 231) |
| gap p99 ms, mid-answer | 32.6 (29.0 to 33.2) | 57.4 (49.6 to 58.0) |
| largest gap ms, mid-answer | 199 (164 to 200) | 59 (52 to 59) |
<!-- /auto:compare-prefill -->

Reading it. Chunking does what it is for: when a long prompt arrives while 15 requests decode, the longest wait between two tokens falls from 199 to 59 ms. The p99 gap goes the other way, from 33 to 57 ms, because one long stall becomes several medium ones, and the long prompt's own first token comes later (223 against 187 ms; 217 against 202 alone). Under load the median time per token is lower with chunks at every rate, by 0.1 to 0.2 ms at 1 and 2 requests/s and by about 6% at 8 requests/s (18.5 to 17.3 ms), and the first token comes up to 9 ms later. Throughput is the same at every concurrency. So the default trades a little TTFT for no long stalls. It does not close the distance to vLLM's 9.7 ms at 8 requests/s.

## Found while preparing this

The first full run of this comparison measured the engine with the client's connections kept alive, and its throughput at 64 requests came out at 1,457 tokens/s. The cause was in `engine serve`: it never set `TCP_NODELAY`, so Nagle's algorithm held back its small stream writes on a kept-alive connection, about 20 ms per request (256 requests at 64 at once took 11.3 s instead of 5.9). The server now sets it, and its HTTP worker threads went from 128 to 512, since 192 open streams had filled them in test 6. Every number above was measured after both fixes, with the client opening one connection per request for all three servers (kept-alive connections also hit two connection resets from vLLM's and SGLang's servers in that first run). The first run's data is not used.

## What these numbers do not say

- One model, one small GPU. TinyLlama's decode is bound by reading 2.2 GB of weights per step; a larger model or a server GPU changes the balance between kernels, scheduling and Python overhead.
- The laptop's clocks move between runs. Outside two stretches the runs of tests 1 and 3 agree within about 7%; test 4, with 32 requests, spreads more. In run 1 the engine and vLLM ran fast: the GPU drew up to 75 W for the engine and 94 W for vLLM in test 8, against about 60 W in the other runs. In run 2 vLLM and SGLang ran slow: vLLM's time per token in test 8 nearly doubled from 4 requests/s up, and SGLang made 18% less than its median at 64 in flight in test 1 (calculated) and met the target for none of its requests at 8 requests/s in test 8. The brackets show how far.
- vLLM and SGLang are tuned for many GPUs and larger models; their defaults here are what a user gets on this laptop, not their best possible configuration (SGLang's `--enable-mixed-chunk`, for one, would change test 5).
- The cost figures are only as good as the price. They compare the three systems on one GPU; they are not what a service would pay, which also covers idle hours, redundancy and the machine around the GPU.
