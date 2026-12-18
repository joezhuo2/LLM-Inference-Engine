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

- **One at a time the engine keeps up.** At concurrency 1 and 4 it is slightly ahead of both (137 and 497 tokens/s against 131 and 493 for vLLM); on a 2,040-token prompt it is 10% behind vLLM (216 against 196 ms).
- **With many requests it falls behind.** At 16 in flight vLLM and SGLang produce 18% and 15% more tokens per second; at 64 they produce 53% and 45% more (4,027 and 3,810 against 2,627). The engine's decode step grows faster with the batch: 10.2 ms per token at 16 against about 7.8, the same gap `results.md` ("Batch size past 16") measures in-process.
- **Under live load the engine answers first but streams slower.** It has the lowest median time to first token at every rate of test 2 (32 to 52 ms against 44 to 58 for vLLM), and the highest time per token, which at 8 requests/s is 20 ms against about 10. With the target at 15 ms per token, 28% of its requests meet it there; nearly all of vLLM's and SGLang's do.
- **On real chat traffic that gap costs the most.** Answers of about 320 tokens keep many requests running at once. The engine keeps 90% of requests inside the target up to 1 request/s, vLLM and SGLang up to 10, the highest rate tried. At a rented GPU's price, a million output tokens inside the target cost $0.083 on the engine and $0.010 on the other two.
- **Its prefix cache is the fastest of the three** on a shared 1,024-token system prompt: 21 ms to the first token against 31 for vLLM and 38 for SGLang. With the cache off it is the slowest (119 against 104 and 114 ms).
- **Chunked prefill, now the default, fixes the stall and not the decode step.** When a long prompt arrives, the longest wait between two tokens falls from 200 to 59 ms. Time per token under load falls by only about 7% at 8 requests/s, so most of the distance to vLLM is the decode step itself.
- **At the same memory share it serves the slowest**: 496 tokens/s on 192 long requests at once, against 890 and 1,190.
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

**Runs.** Three runs, interleaved: run 1 goes engine, vLLM, SGLang, run 2 starts with vLLM, run 3 with SGLang, so a slow stretch of the laptop does not land on one system. Each system gets four fresh servers per run (default, prefix cache off, budget 512, 256 sequences) and the engine a fifth (whole prompts); every server is launched once before run 1 so compile caches are warm. Tables show the median of the three runs with the smallest and largest in brackets. Laptop on the Balanced power plan, plugged in, nothing else running. The client reads the raw hardware clock (`CLOCK_MONOTONIC_RAW`), because WSL adjusts the speed of the normal one: on 2026-12-17 it ran 8.3% fast, and a full run timed with it was thrown away. These tables replace the ones of 2026-12-15 (commit 551adee), measured before the second model (#236), with the normal clock, a looser target and without test 8; compare rows within a table, not across dates.

## 1. Throughput at concurrency 1, 4, 16 and 64

64 prompt tokens and 64 output tokens per request; the client keeps exactly C requests in flight (a finished one is replaced at once), with max(32, 4C) requests in all. Output tokens per second over the whole run, as in the headline table of `README.md` (there: 144.9 at batch 1 and 1,738.5 at 16, in-process).

<!-- auto:compare-t1 -->
Measured 2026-12-18T13:19:19Z at commit 1a7968b on NVIDIA GeForce RTX 5060 Laptop GPU, 591.84, 8151 MiB, Windows power plan Balanced; vLLM 0.32.0 2.13.0, SGLang 1.0.0 2.14.1; median of 3 runs (min to max in brackets).

| system | conc. 1 tok/s | conc. 4 tok/s | conc. 16 tok/s | conc. 64 tok/s | TPOT p50 ms at 16 |
|---|---|---|---|---|---|
| engine | 137.1 (136.9 to 137.2) | 496.7 (496.1 to 496.8) | 1,428.6 (1,424.7 to 1,434.9) | 2,627.4 (2,490.0 to 2,810.8) | 10.24 |
| vLLM | 131.2 (131.0 to 131.5) | 492.8 (487.8 to 495.7) | 1,680.8 (1,661.4 to 1,687.0) | 4,027.2 (4,015.4 to 4,053.7) | 7.89 |
| SGLang | 128.5 (128.0 to 132.6) | 483.0 (474.1 to 489.6) | 1,638.2 (1,626.7 to 1,640.7) | 3,809.8 (3,741.2 to 3,847.3) | 7.79 |
<!-- /auto:compare-t1 -->

Reading it. The three are level until the batch matters: at 1 and 4 requests decode is bound by reading the 2.2 GB of weights, and the engine's kernels read them as fast as theirs. From 16 up the engine's step grows more per row, so at 64 it reaches 2,627 tokens/s where vLLM reaches 4,027. A profile of a batch-64 decode step (`scripts/profile.sh nsys`, eager, 64 prompt and 64 output tokens, commit 551adee) says where: attention takes 5.6 of 12.8 ms of GPU time and the matrix multiplies 7.2, close to the 6.4 ms it takes just to read the weights, so attention is the part with room. With 512-token prompts attention takes 12.7 of 20.7 ms. In-process the engine made 2,773 at batch 64 (`results.md`), 6% above this run.

## 2. Serving under load

120 requests per rate, Poisson arrivals at 1, 2, 4, 6 and 8 per second, prompts of 16 to 512 tokens and outputs of 16 to 256 (the workload of `results.md`, "Under load"). TTFT counts from the scheduled arrival. Goodput is the requests per second that meet the SLO of TTFT at most 500 ms and TPOT at most 15 ms. Until 2026-12-15 the limit was 50 ms, which every system met at every rate. The current numbers in `README.md` (goodput 4.32 at 6 requests per second against vLLM's 6.30) were taken at 16 sequences; these use 64.

<!-- auto:compare-t2 -->
Measured 2026-12-18T13:19:19Z at commit 1a7968b on NVIDIA GeForce RTX 5060 Laptop GPU, 591.84, 8151 MiB, Windows power plan Balanced; vLLM 0.32.0 2.13.0, SGLang 1.0.0 2.14.1; median of 3 runs (min to max in brackets).

| system | req/s | output tok/s | TTFT p50 ms | TTFT p99 ms | TPOT p50 ms | TPOT p99 ms | SLO met | goodput req/s | preemptions |
|---|---|---|---|---|---|---|---|---|---|
| engine | 1 | 130.6 | 32 | 104 | 8.5 | 10.3 | 100% | 0.99 (0.89 to 1.03) | 0 |
| vLLM | 1 | 130.6 | 44 | 114 | 7.7 | 8.9 | 100% | 0.99 (0.89 to 1.03) | 0 |
| SGLang | 1 | 130.5 | 49 | 165 | 7.8 | 9.4 | 100% | 0.99 (0.89 to 1.03) | 0 |
| engine | 2 | 283.1 | 33 | 66 | 9.2 | 11.8 | 100% | 2.01 (1.88 to 2.38) | 0 |
| vLLM | 2 | 283.8 | 47 | 77 | 7.9 | 9.5 | 100% | 2.01 (1.88 to 2.38) | 0 |
| SGLang | 2 | 283.6 | 57 | 121 | 8.1 | 9.5 | 100% | 2.01 (1.88 to 2.39) | 0 |
| engine | 4 | 637.4 | 39 | 81 | 11.2 | 13.1 | 100% | 3.80 (3.40 to 4.92) | 0 |
| vLLM | 4 | 646.3 | 49 | 102 | 8.6 | 10.4 | 100% | 4.89 (3.43 to 4.99) | 0 |
| SGLang | 4 | 646.0 | 53 | 139 | 8.9 | 11.6 | 100% | 4.88 (3.41 to 4.98) | 0 |
| engine | 6 | 760.9 | 42 | 90 | 13.0 | 15.8 | 96% | 5.48 (5.11 to 5.70) | 0 |
| vLLM | 6 | 783.7 | 55 | 106 | 9.1 | 11.1 | 100% | 5.89 (5.45 to 6.08) | 0 |
| SGLang | 6 | 783.0 | 53 | 101 | 9.5 | 12.3 | 100% | 5.89 (5.44 to 6.09) | 0 |
| engine | 8 | 969.7 | 52 | 96 | 19.8 | 23.1 | 28% | 1.95 (0.63 to 4.52) | 0 |
| vLLM | 8 | 1,017.8 | 58 | 103 | 9.6 | 12.2 | 100% | 7.21 (6.49 to 7.45) | 0 |
| SGLang | 8 | 1,015.0 | 58 | 101 | 10.2 | 14.2 | 100% | 7.19 (6.47 to 7.63) | 0 |
<!-- /auto:compare-t2 -->

Reading it. Up to 4 requests/s every system keeps every request inside the target in the median run. At 6 the engine drops to 96% and at 8 to 28%, while vLLM and SGLang stay at 100%; with the old limit of 50 ms all three had a perfect score everywhere, so goodput said nothing. The engine's TTFT p50 is the lowest at every rate, and its TPOT climbs from 8.5 to 19.8 ms between 1 and 8 requests/s while vLLM's goes from 7.7 to 9.6. An earlier version of this page blamed whole-prompt prefill steps for that climb. With chunks the climb is nearly the same ("Whole prompts against chunks" below), so most of it is the decode step growing with the number of running requests. The engine's shares move a lot between runs near the limit (72, 8 and 28% at 8 requests/s), because each run draws its own arrivals. Its median goodput at 4 requests/s, 3.80, comes from the one run where it kept only 82% inside the target.

## 3. A long prompt

One request at a time, a 2,040-token prompt and one output token (SGLang refuses inputs over 2,041 tokens at a context of 2,048, so 2,040 is the longest prompt all three accept), so TTFT is the prefill. Each run times 5 requests with different prompts after 2 warmups of the same length and keeps their median. `README.md`: 203 ms for 2,048 tokens in-process.

<!-- auto:compare-t3 -->
Measured 2026-12-18T13:19:19Z at commit 1a7968b on NVIDIA GeForce RTX 5060 Laptop GPU, 591.84, 8151 MiB, Windows power plan Balanced; vLLM 0.32.0 2.13.0, SGLang 1.0.0 2.14.1; median of 3 runs (min to max in brackets).

| system | TTFT ms, 2,040-token prompt |
|---|---|
| engine | 216.1 (214.6 to 216.6) |
| vLLM | 196.1 (194.9 to 196.7) |
| SGLang | 192.9 (192.5 to 193.5) |
<!-- /auto:compare-t3 -->

Reading it. All three are compute bound on the tensor cores here (a 2,040-token prefill is about 4.5 TFLOP). The engine is 10% behind vLLM and 12% behind SGLang, and part of that is its default: it runs the prompt as 4 chunks of at most 512 tokens, 216 ms, where one whole-prompt step took 201 in the same runs. vLLM and SGLang run it as one step, since their default budget is 2,048.

## 4. A shared system prompt

32 requests at 2 per second, each a 1,024-token prefix shared by all of them (new in each run, so the first request is cold) followed by 64 tokens of its own, 32 output tokens. The engine's prefix cache hashes whole blocks of 16 tokens; vLLM's does the same; SGLang keeps a radix tree of tokens (RadixAttention). Each runs with its cache on and, on a separate server, off. `README.md`: 127 to 24 ms.

<!-- auto:compare-t4 -->
Measured 2026-12-18T13:19:19Z at commit 1a7968b on NVIDIA GeForce RTX 5060 Laptop GPU, 591.84, 8151 MiB, Windows power plan Balanced; vLLM 0.32.0 2.13.0, SGLang 1.0.0 2.14.1; median of 3 runs (min to max in brackets).

| system | cache off: TTFT p50 ms | cache on: TTFT p50 ms | cache on: first request ms | cache on: later requests p50 ms |
|---|---|---|---|---|
| engine | 118.6 (117.8 to 124.0) | 20.5 (18.9 to 23.7) | 112 | 20.2 |
| vLLM | 104.1 (99.8 to 108.9) | 30.7 (28.6 to 30.9) | 101 | 30.5 |
| SGLang | 114.0 (111.6 to 115.3) | 38.1 (37.6 to 92.4) | 117 | 37.5 |
<!-- /auto:compare-t4 -->

Reading it. All three caches turn a 1,088-token prefill into a 64-token one; what is left is that prefill plus each server's fixed cost per request, and the engine's is the smallest. With the cache off the engine is the slowest of the three. Its budget of 512 splits each 1,088-token prompt over three steps that also carry the decoding requests, which is the likely reason; this test was not run with whole prompts in the same session. SGLang's radix tree can match a prefix to the token, where the engine and vLLM match whole blocks of 16; with a prefix of exactly 64 blocks that does not matter here.

## 5. A long prompt arriving mid-answer

15 short requests (32 to 256 prompt tokens, 128 output tokens) arrive 1/16 s apart; 0.2 s after the last one (while all 15 decode) a 1,917-token prompt arrives (also 128 output tokens) while they are decoding. The gaps are the times between consecutive tokens of the 15 short requests, seen by the client. All three use a token budget of 512 per step, so the long prompt is split into chunks that share steps with the decoding requests. `README.md`: longest gap 241 to 38 ms in-process.

<!-- auto:compare-t5 -->
Measured 2026-12-18T13:19:19Z at commit 1a7968b on NVIDIA GeForce RTX 5060 Laptop GPU, 591.84, 8151 MiB, Windows power plan Balanced; vLLM 0.32.0 2.13.0, SGLang 1.0.0 2.14.1; median of 3 runs (min to max in brackets).

| system | decoding when it arrives | long prompt TTFT ms | gap p50 ms | gap p99 ms | largest gap ms |
|---|---|---|---|---|---|
| engine | 15 | 230 (229 to 230) | 14.1 | 57.7 (56.9 to 58.2) | 59 (58 to 59) |
| vLLM | 15 | 220 (213 to 246) | 8.3 | 49.5 (48.1 to 49.6) | 50 (50 to 51) |
| SGLang | 15 | 201 (198 to 205) | 8.1 | 25.4 (23.7 to 27.8) | 171 (169 to 176) |
<!-- /auto:compare-t5 -->

Reading it. With a budget of 512 the engine and vLLM split the long prompt into 4 chunks and run each in a step together with the 15 decoding requests, so the worst gap is one such step (59 and 50 ms). SGLang has the lowest p99 (25 ms) but the worst single gap, 171 ms: by default it does not mix prefill chunks with decode (`enable_mixed_chunk` is false in its log), so the decoding requests wait while it runs the 4 chunks back to back. `--enable-mixed-chunk` would change that; the comparison keeps defaults.

## 6. How many requests fit at the same memory share

192 requests arrive at once, each 1,536 prompt tokens and 256 output tokens, with room for 256 sequences, so the KV cache, not the sequence limit, decides how many run together. The client reads each server's running count from its metrics every 0.1 s (`requests.running`, `vllm:num_requests_running`, `sglang:num_running_reqs`) and keeps the peak; preemptions are the engine's and vLLM's preemptions and SGLang's retractions. KV cache tokens are what each server reports at start.

<!-- auto:compare-t6 -->
Measured 2026-12-18T13:19:19Z at commit 1a7968b on NVIDIA GeForce RTX 5060 Laptop GPU, 591.84, 8151 MiB, Windows power plan Balanced; vLLM 0.32.0 2.13.0, SGLang 1.0.0 2.14.1; median of 3 runs (min to max in brackets).

| system | KV cache tokens | measured VRAM GiB | peak running requests | preemptions | output tok/s |
|---|---|---|---|---|---|
| engine | 167,808 | 5.90 | 80 | 0 | 496 |
| vLLM | 143,040 | 5.57 | 90 | 20 | 890 |
| SGLang | 127,678 | 6.12 | 71 | 0 | 1,190 |
<!-- /auto:compare-t6 -->

Reading it. For vLLM and SGLang the peak follows the KV cache size: 1,589 and 1,798 tokens per running request, the second of which looks like room for the 256 output tokens reserved when it admits a request, so it never preempted (vLLM preempted 20 requests and recomputed them). The engine no longer fills its cache. On 2026-12-12, with whole prompts, it ran 109 requests at once and preempted 16; with 512 tokens per step, about 80 of them decode rows, a 1,536-token prompt takes 3 to 4 steps to enter, and a request leaves after 256 more, so about 80 run together (calculated: 256 / 3.6 = 71, plus the ones still prefilling) and none is preempted. Its throughput is the lowest either way, 496 tokens/s against 890 for vLLM and 1,190 for SGLang: the decode step is the limit, not the memory.

## 7. Startup

From launching the server to its first answered request (the health check passing, then a one-token completion), on the default server of each run with warm compile caches. Weights, graphs and compile times are read from each server's own log: the engine's `loaded weights` and `captured CUDA Graphs` lines, vLLM's `Loading weights took`, `torch.compile takes` and `Graph capturing finished`, SGLang's `Engine startup timings` (its prefill and decode graphs). The first launch of vLLM and SGLang after installing takes minutes longer (compiling kernels); that cold start is not in the table.

<!-- auto:compare-t7 -->
Measured 2026-12-18T13:19:19Z at commit 1a7968b on NVIDIA GeForce RTX 5060 Laptop GPU, 591.84, 8151 MiB, Windows power plan Balanced; vLLM 0.32.0 2.13.0, SGLang 1.0.0 2.14.1; median of 3 runs (min to max in brackets).

| system | ready s | weights s | graphs and compile s | VRAM GiB |
|---|---|---|---|---|
| engine | 3.0 (3.0 to 3.1) | 1.7 | 0.5 | 5.89 |
| vLLM | 59.2 (57.0 to 59.8) | 6.5 | 2.4 | 5.56 |
| SGLang | 62.0 (61.9 to 66.3) | 0.7 | 11.0 | 5.84 |
<!-- /auto:compare-t7 -->

Reading it. The engine is a single native binary: it maps the safetensors file, uploads 2.2 GB, captures decode graphs for 12 batch sizes and listens, in 3.0 s. vLLM and SGLang spend most of their minute starting Python processes, importing torch and their kernels, profiling memory and (SGLang) capturing prefill graphs as well as decode graphs; their compile caches were warm, and a cold first start took several minutes.

## 8. Real chat traffic, and what a token costs

Random tokens with uniform lengths are easy to repeat but nobody sends them. This test replays ShareGPT, conversations people shared from ChatGPT and the set vLLM's own serving benchmark uses: the first message of a randomly picked conversation, in TinyLlama's chat template, is the prompt, and the length of the recorded answer is how many tokens each system must produce. Conversations with under 4 tokens on either side, over 1,024 prompt tokens or over 2,040 in all are skipped, and none is sent twice in a rate. Arrivals are Poisson at 1 to 10 per second for about 60 seconds per rate. `scripts/chat_workload.py` downloads the file (673 MB, pinned by revision and SHA-256) on the first run; it is not part of this repository.

The target is the SLO of test 2: first token within 500 ms and at most 15 ms per token after it. "Met at 50 ms" counts the same requests against the old, loose limit.

<!-- auto:compare-t8 -->
Measured 2026-12-18T13:19:19Z at commit 1a7968b on NVIDIA GeForce RTX 5060 Laptop GPU, 591.84, 8151 MiB, Windows power plan Balanced; vLLM 0.32.0 2.13.0, SGLang 1.0.0 2.14.1; median of 3 runs (min to max in brackets).

| system | req/s | output tok/s | TTFT p50 ms | TTFT p99 ms | TPOT p50 ms | TPOT p99 ms | SLO met | met at 50 ms | goodput req/s | GPU W |
|---|---|---|---|---|---|---|---|---|---|---|
| engine | 1 | 336 | 20 | 84 | 10.0 | 12.8 | 100 (93 to 100)% | 100% | 1.02 (0.82 to 1.10) | 60 |
| vLLM | 1 | 335 | 34 | 103 | 7.7 | 8.0 | 100% | 100% | 1.09 (0.83 to 1.10) | 60 |
| SGLang | 1 | 336 | 40 | 94 | 7.8 | 8.2 | 100% | 100% | 1.10 (0.83 to 1.10) | 60 |
| engine | 2 | 592 | 26 | 104 | 11.7 | 17.2 | 89 (72 to 100)% | 100% | 1.52 (1.35 to 1.71) | 59 |
| vLLM | 2 | 615 | 38 | 102 | 7.9 | 8.7 | 100% | 100% | 1.99 (1.58 to 2.00) | 60 |
| SGLang | 2 | 614 | 41 | 107 | 8.1 | 9.5 | 100% | 100% | 1.99 (1.57 to 2.00) | 60 |
| engine | 3 | 827 | 31 | 111 | 15.3 | 21.2 | 47 (36 to 47)% | 100% | 1.21 (0.94 to 1.21) | 58 |
| vLLM | 3 | 863 | 33 | 113 | 8.1 | 9.8 | 100 (99 to 100)% | 100% | 2.69 (2.67 to 2.81) | 60 |
| SGLang | 3 | 865 | 41 | 106 | 8.4 | 9.7 | 100% | 100% | 2.69 (2.67 to 2.83) | 60 |
| engine | 4 | 1,095 | 46 | 149 | 26.4 | 34.3 | 11 (8 to 18)% | 100% | 0.37 (0.26 to 0.54) | 52 |
| vLLM | 4 | 1,260 | 39 | 109 | 8.7 | 10.2 | 100 (100 to 100)% | 100% | 3.77 (3.71 to 4.07) | 60 |
| SGLang | 4 | 1,259 | 42 | 103 | 9.1 | 11.4 | 100 (100 to 100)% | 100% | 3.78 (3.70 to 4.04) | 60 |
| engine | 6 | 1,307 | 208 | 17,128 | 39.3 | 47.8 | 3 (1 to 4)% | 54% | 0.11 (0.04 to 0.14) | 49 |
| vLLM | 6 | 1,879 | 46 | 130 | 9.9 | 13.0 | 99 (99 to 100)% | 100% | 5.67 (5.61 to 5.92) | 59 |
| SGLang | 6 | 1,881 | 47 | 119 | 10.2 | 13.6 | 99 (99 to 100)% | 100% | 5.68 (5.60 to 5.91) | 59 |
| engine | 8 | 1,376 | 13,559 | 36,134 | 42.6 | 48.3 | 2 (2 to 2)% | 24% | 0.08 (0.07 to 0.09) | 48 |
| vLLM | 8 | 2,416 | 53 | 135 | 11.0 | 15.1 | 99 (99 to 99)% | 100% | 7.28 (7.14 to 7.48) | 59 |
| SGLang | 8 | 2,421 | 50 | 117 | 11.2 | 14.9 | 99 (99 to 100)% | 100% | 7.35 (7.13 to 7.47) | 59 |
| engine | 10 | 1,421 | 20,771 | 53,128 | 41.9 | 45.7 | 2 (1 to 2)% | 17% | 0.08 (0.04 to 0.09) | 48 |
| vLLM | 10 | 2,851 | 64 | 150 | 12.0 | 16.3 | 96 (89 to 98)% | 100% | 8.45 (8.17 to 9.15) | 59 |
| SGLang | 10 | 2,859 | 56 | 116 | 12.2 | 15.7 | 97 (95 to 98)% | 100% | 8.83 (8.61 to 9.18) | 59 |
<!-- /auto:compare-t8 -->

**Business numbers.** A server is only worth what it produces while its users are happy, so this takes, per system, the highest throughput among the rates where at least 90% of requests met the target. Dollars per million output tokens is the price of a GPU hour divided by the output tokens made in that hour; prompt tokens are served in the same hour and not billed separately.

<!-- auto:compare-business -->
Measured 2026-12-18T13:19:19Z at commit 1a7968b on NVIDIA GeForce RTX 5060 Laptop GPU, 591.84, 8151 MiB, Windows power plan Balanced; vLLM 0.32.0 2.13.0, SGLang 1.0.0 2.14.1; median of 3 runs (min to max in brackets).

| system | highest rate inside the target | output tok/s per GPU | $ per 1M output tokens, rented GPU | $ per 1M output tokens, electricity only |
|---|---|---|---|---|
| engine | 1 req/s | 336 (234 to 381) | 0.0827 | 0.0089 |
| vLLM | 10 req/s | 2,851 (2,834 to 2,901) | 0.0097 | 0.0011 |
| SGLang | 10 req/s | 2,859 (2,839 to 2,916) | 0.0097 | 0.0010 |
<!-- /auto:compare-business -->

Reading it. ShareGPT's answers are long (about 320 tokens against 136 in test 2), so requests overlap more, and that is where the engine's growing decode step hurts. It feeds itself: a slower step keeps each request longer, which makes the next batch larger and the step slower still. At 4 requests/s the engine streams at 26 ms per token where vLLM needs 8.7, which works out to about 34 requests running at once against 11 (calculated: rate x tokens x time per token). From 6 requests/s up the engine cannot keep up at all: it tops out near 1,420 tokens/s, and at 8 and 10 requests/s the median first token waits 14 and 21 seconds. Its GPU power falls from 60 to 48 W at the same time, so the chip is not working at its limit; the likely reason is the attention kernel, which spends its time on small loads and synchronization (issue #94). At 1 request/s the engine met the target for all requests in two runs and for 93% in the first; at 2 its median is 89%, just under the 90% line, with 72 to 100% between runs.

Inside the target the engine makes 336 tokens/s, so a million tokens cost 8.5 times what they cost on vLLM and SGLang. Without a target, at its full 1,421 tokens/s, they would cost $0.020 (calculated), twice their price. The gap is a latency gap first. Their throughput is a floor and their cost a ceiling, since 10 requests/s was the highest rate tried and both still met the target there.

The prices are inputs, not measurements: `scripts/compare.py report --gpu-hour USD --kwh USD`. The defaults are $0.10 per GPU hour, the lowest [Vast.ai offer for a desktop RTX 5060](https://gpueconomy.com/providers/vast-ai) on 2026-12-09 (nobody rents out the laptop version, and the desktop card has a higher power limit), and $0.1817 per kWh, the [average US residential price](https://www.eia.gov/electricity/monthly/epm_table_grapher.php?t=epmt_5_6_a) in September 2026. The electricity column is the GPU alone, from the median of one `nvidia-smi` power reading per second during the run; the rest of the laptop is not in it. The rates step by 1 to 2 requests per second, so the true limit of a system lies between its rate and the next one.

## Whole prompts against chunks

The engine against itself, measured in the same runs as the tables above: steps that are all prefill or all decode (`--token-budget 0`, the default until 2026-12-15) and the default since, at most 512 tokens per step with decode rows first and prompts in chunks beside them.

<!-- auto:compare-prefill -->
Measured 2026-12-18T13:19:19Z at commit 1a7968b on NVIDIA GeForce RTX 5060 Laptop GPU, 591.84, 8151 MiB, Windows power plan Balanced; vLLM 0.32.0 2.13.0, SGLang 1.0.0 2.14.1; median of 3 runs (min to max in brackets).

| engine | whole prompts (`--token-budget 0`) | chunked, the default (512) |
|---|---|---|
| output tok/s, 1 in flight | 137.1 (137.0 to 137.3) | 137.1 (136.9 to 137.2) |
| output tok/s, 4 in flight | 496.7 (496.6 to 496.9) | 496.7 (496.1 to 496.8) |
| output tok/s, 16 in flight | 1,433.1 (1,430.8 to 1,441.6) | 1,428.6 (1,424.7 to 1,434.9) |
| output tok/s, 64 in flight | 2,631.7 (2,611.5 to 2,640.5) | 2,627.4 (2,490.0 to 2,810.8) |
| TTFT p50 ms at 1 req/s | 31 (29 to 32) | 32 (30 to 33) |
| TTFT p99 ms at 1 req/s | 99 (66 to 136) | 104 (58 to 105) |
| TPOT p50 ms at 1 req/s | 8.6 (8.5 to 8.6) | 8.5 (8.4 to 8.6) |
| TPOT p99 ms at 1 req/s | 10.0 (9.9 to 11.0) | 10.3 (10.3 to 10.3) |
| TTFT p50 ms at 2 req/s | 30 (30 to 33) | 33 (31 to 35) |
| TTFT p99 ms at 2 req/s | 63 (62 to 64) | 66 (65 to 77) |
| TPOT p50 ms at 2 req/s | 9.3 (9.1 to 9.6) | 9.2 (9.0 to 9.5) |
| TPOT p99 ms at 2 req/s | 12.1 (10.8 to 12.4) | 11.8 (10.7 to 13.4) |
| TTFT p50 ms at 4 req/s | 35 (34 to 40) | 39 (36 to 39) |
| TTFT p99 ms at 4 req/s | 93 (64 to 121) | 81 (69 to 125) |
| TPOT p50 ms at 4 req/s | 11.6 (10.4 to 12.1) | 11.2 (10.2 to 11.6) |
| TPOT p99 ms at 4 req/s | 14.1 (13.0 to 18.2) | 13.1 (11.9 to 18.0) |
| TTFT p50 ms at 6 req/s | 36 (35 to 38) | 42 (40 to 45) |
| TTFT p99 ms at 6 req/s | 71 (63 to 98) | 90 (78 to 105) |
| TPOT p50 ms at 6 req/s | 13.8 (13.7 to 14.1) | 13.0 (13.0 to 13.2) |
| TPOT p99 ms at 6 req/s | 17.9 (16.7 to 18.0) | 15.8 (15.2 to 16.5) |
| TTFT p50 ms at 8 req/s | 42 (40 to 43) | 52 (50 to 55) |
| TTFT p99 ms at 8 req/s | 83 (75 to 106) | 96 (91 to 120) |
| TPOT p50 ms at 8 req/s | 21.3 (15.3 to 24.2) | 19.8 (14.2 to 21.5) |
| TPOT p99 ms at 8 req/s | 25.7 (20.2 to 31.1) | 23.1 (18.5 to 27.6) |
| TTFT ms, 2,040-token prompt alone | 201.1 (200.2 to 201.8) | 216.1 (214.6 to 216.6) |
| long prompt TTFT ms, mid-answer | 193 (188 to 195) | 230 (229 to 230) |
| gap p99 ms, mid-answer | 32.0 (31.6 to 33.5) | 57.7 (56.9 to 58.2) |
| largest gap ms, mid-answer | 200 (198 to 200) | 59 (58 to 59) |
<!-- /auto:compare-prefill -->

Reading it. Chunking does what it is for: when a long prompt arrives while 15 requests decode, the longest wait between two tokens falls from 200 to 59 ms. The p99 gap goes the other way, from 32 to 58 ms, because one long stall becomes several medium ones, and the long prompt's own first token comes later (230 against 193 ms; 216 against 201 alone). Under load the median time per token is lower with chunks from 4 requests/s up, by about 7% at 8 requests/s (21.3 to 19.8 ms), and the first token comes up to 10 ms later. Throughput is the same at every concurrency. So the default trades a little TTFT for no long stalls. It does not close the distance to vLLM's 9.6 ms at 8 requests/s.

## Found while preparing this

The first full run of this comparison measured the engine with the client's connections kept alive, and its throughput at 64 requests came out at 1,457 tokens/s. The cause was in `engine serve`: it never set `TCP_NODELAY`, so Nagle's algorithm held back its small stream writes on a kept-alive connection, about 20 ms per request (256 requests at 64 at once took 11.3 s instead of 5.9). The server now sets it, and its HTTP worker threads went from 128 to 512, since 192 open streams had filled them in test 6. Every number above was measured after both fixes, with the client opening one connection per request for all three servers (kept-alive connections also hit two connection resets from vLLM's and SGLang's servers in that first run). The first run's data is not used.

## What these numbers do not say

- One model, one small GPU. TinyLlama's decode is bound by reading 2.2 GB of weights per step; a larger model or a server GPU changes the balance between kernels, scheduling and Python overhead.
- The laptop's clocks move by 10 to 20% between runs; the brackets show how far.
- vLLM and SGLang are tuned for many GPUs and larger models; their defaults here are what a user gets on this laptop, not their best possible configuration (SGLang's `--enable-mixed-chunk`, for one, would change test 5).
- The cost figures are only as good as the price. They compare the three systems on one GPU; they are not what a service would pay, which also covers idle hours, redundancy and the machine around the GPU.
