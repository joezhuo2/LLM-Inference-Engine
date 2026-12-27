# Reproduce

How to run the engine and how to measure everything [results.md](results.md) reports again. Build first: see [Quick start](README.md#quick-start).

## Running

To run Qwen2.5-1.5B instead of TinyLlama, download it and pass `--model models/qwen2.5-1.5b-instruct` to any command below:

```bash
hf download Qwen/Qwen2.5-1.5B-Instruct --local-dir models/qwen2.5-1.5b-instruct
```

```bash
./build/release/bin/engine generate --model models/tinyllama --prompt "Write a haiku about GPUs."
```

The answer streams to stdout as it decodes, followed on stderr by the prompt and generated token counts, the time to the first token and the decode rate. `--system` adds a system message and `--max-new-tokens` (default 256) caps the answer. Decoding is greedy by default; `--temperature 0.7` samples from `softmax(logits / 0.7)` on the GPU with the Gumbel-max trick, `--top-k K` and `--top-p P` then restrict each draw to the K most likely tokens or to the most likely tokens whose probability reaches P (applied in that order after the temperature, as in Hugging Face), and `--seed N` makes the answer repeatable (without it the seed is random and printed on stderr). `generate` serves one request through the contiguous `ModelRunner`, the naive-kernel engine the correctness tests use as their oracle, not through the paged runner and fast kernels that `bench --max-batch` serves: 125 to 135 tokens/s on the RTX 5060, greedy or sampled, with or without top-k and top-p. `--speculate N` (with `--speculate-adaptive` and `--draft-model DIR`, as on `bench`) decodes speculatively: the request then runs through the scheduler and the paged cache with N + 1 rows per step, and stderr also gives the steps and the draft tokens kept. `--tensor-parallel N` cuts the weights into N shards and runs them all on this GPU through `ShardedRunner`, summing their partial results twice per layer; it checks the split and cannot be faster than one model (`results.md`, "Tensor parallelism: a forward pass on the shards").

```bash
./build/release/bin/engine bench --model models/tinyllama --num-requests 64 --prompt-len 128 --output-len 256 --out results/laptop_b1.csv
```

`bench` serves a synthetic workload and writes two CSVs: one row per request (`--out`: prompt and output tokens, preemptions, arrival time, TTFT, TPOT and latency in seconds) and one summary row (`results/laptop_b1_summary.csv`, or `--summary`) with the run's settings, the GPU, the build type, throughput, the mean, p50, p90 and p99 of TTFT, TPOT and latency, and the achieved bandwidth (the 2.07 GB of weights a decode step reads, divided by the median TPOT). Prompts are random token ids after BOS, or with `--prompts scripts/prompts.json` the chat prompts of that file in turn (rendered with the chat template; `--prompt-len` is then ignored); `--prompt-len` and `--output-len` take a length `N` or a range `MIN:MAX` drawn per request, `--shared-prefix N` starts every random prompt with the same N tokens (BOS and N - 1 random ones, like a shared system prompt) before its own `--prompt-len` tokens and is recorded as `shared_prefix`, `--seed` fixes the prompts, and `--request-rate R` spreads arrivals as a Poisson process at R requests per second instead of submitting all of them at once. Every request generates its full output length unless `--stop-at-eos` is given, and `--warmup` (default 3) untimed requests run first. `--max-batch N` serves through the paged runner with up to N concurrent sequences and `--graphs` (with `--max-batch`) replays CUDA Graphs for the decode steps, with `--graph-steps` (a power of two, default 2) graph sizes per power of two of batch size; the summary records it as `graph_steps` (0 without graphs). With `--max-batch` prefill is chunked and shares steps with decoding: a step holds at most `--token-budget N` tokens (default 512, or the max batch if that is larger; at least the max batch), every decoding sequence gets its row first and the rest goes to prompts, which split across steps when they do not fit; 0 keeps whole-prompt prefill steps, and the summary records the value as `token_budget`. `--speculate N` (with `--max-batch`) turns on speculative decoding by prompt lookup with up to N guessed tokens per sequence and step; the summary records it as `speculate`, with the guessed tokens of the run in `drafted` and the ones the model agreed with in `draft_accepted`; `--speculate-adaptive` lets each sequence halve and double its own limit, and `--draft-model DIR` takes the guesses from a smaller model with the same vocabulary. With `--max-batch` the scheduler caches prefixes: a request whose prompt starts with whole 16-token blocks whose keys and values an earlier request has written, and which are still in the KV cache, reuses those blocks and prefills only the rest; `--no-prefix-cache` turns it off, and the summary records it as `prefix_cache`, with the tokens of every admitted sequence in `prefill_tokens`, the ones found in the cache in `cached_tokens` and the ratio in `prefix_hit_rate`. Prompt rows go through `flash_attention_prefill`; `--prefill-attention paged` (with `--max-batch`) keeps the per-row decode kernels, and the summary records the choice as `prefill_attention`. `--trace FILE` (with `--max-batch`) writes every step of the timed run as JSON in the format of `docs/api.md`, and `--profile` brackets the timed run with `cudaProfilerStart` and `cudaProfilerStop` for Nsight (`profiling.md`). Sampling takes the same `--temperature`, `--top-k` and `--top-p` as `generate`, with seed `seed + i` for request `i`. `--kv-dtype fp8` (with `--max-batch`, and on `generate` and `serve`) stores the KV cache in FP8: twice the cached tokens, slower prefill, slightly different logits (`results.md`, "FP8 KV cache"). `--weight-dtype fp8`, on the same commands, stores the weight matrices in FP8: faster tokens for one request, much slower prompts and batches (`results.md`, "FP8 weights"). Without `--max-batch` requests run one at a time through the contiguous `ModelRunner`. With every request submitted at once, the TTFT includes the time a request waits behind the earlier ones, which is why the batch-1 TTFT in the results is several seconds. Benchmark only the `release` preset (the command warns otherwise), plugged in and in maximum performance mode. The laptop's clocks move by 10% to 20% between runs, which is why every summary records its date and settings and `scripts/reproduce.sh` reports the median of several runs.

```bash
./build/release/bin/engine serve --model models/tinyllama --graphs
curl -N localhost:8000/v1/chat/completions -H 'Content-Type: application/json' -d '{"messages":[{"role":"user","content":"Write a haiku about GPUs."}],"max_tokens":64,"stream":true}'
```

`serve` loads the model and answers on `127.0.0.1:8000` (`--host`, `--port`): an OpenAI-compatible `POST /v1/chat/completions`, streamed or not, `GET /health`, `GET /metrics`, and `GET /v1/steps`, a Server-Sent Events stream of every scheduler step in the format of the trace files. One engine thread runs the scheduler while HTTP threads add requests between steps. `--max-queue` (default 256) bounds how many requests may wait beyond `--max-batch` before new ones get 429. `--max-batch` (default 16), `--graphs`, `--graph-steps`, `--token-budget`, `--speculate`, `--speculate-adaptive` and `--no-prefix-cache` are those of `bench` (`serve` has no `--draft-model`); `--temperature`, `--top-k`, `--top-p` and `--max-tokens` are the defaults for requests that do not set them; `--cors-origin`, repeatable, lists the browser origins allowed to call it (default `http://localhost:3000` and the deployed site), which is what the site's dashboard needs in live mode; `--allow-host`, repeatable, adds names to the `Host` check below. `docs/api.md` is the contract.

**Security:** the server has no authentication and no limit per client (`--max-queue` only bounds the total). It binds to loopback by default for that reason: never expose it publicly, forward its port or tunnel it, since anyone who can reach it can use the GPU and read every prompt's answers through `/v1/steps`. A client that disconnects, streaming or not, cancels its request, and its blocks come back before the next step. Requests whose `Host` header is not a loopback name, the `--host` address or an `--allow-host` name get 403, which stops DNS rebinding.

## Reproducing the results

From a clean clone, after the build above. The Python scripts (golden data, the HuggingFace baseline, plots) need the pinned packages in a virtual environment, which `scripts/reproduce.sh` looks for at `~/.venvs/llmie` (or set `PYTHON`):

```bash
python3 -m venv ~/.venvs/llmie && ~/.venvs/llmie/bin/pip install -r scripts/requirements.txt
```

The golden data the correctness tests compare against is generated from the model, not committed (`tests/golden/` is gitignored):

```bash
~/.venvs/llmie/bin/python scripts/checksum.py --model models/tinyllama --out tests/golden/checksums.json
```

```bash
~/.venvs/llmie/bin/python scripts/tokenizer_golden.py --model models/tinyllama --out tests/golden/tokenizer.json
```

```bash
~/.venvs/llmie/bin/python scripts/dump_reference.py --model models/tinyllama --out tests/golden/reference
```

The golden tests also run on Qwen2.5-1.5B-Instruct when `models/qwen2.5-1.5b-instruct` (or `ENGINE_QWEN_DIR`) and its golden data exist, and skip otherwise:

```bash
~/.venvs/llmie/bin/python scripts/tokenizer_golden.py --model models/qwen2.5-1.5b-instruct --out tests/golden/qwen/tokenizer.json
```

```bash
~/.venvs/llmie/bin/python scripts/dump_reference.py --model models/qwen2.5-1.5b-instruct --out tests/golden/qwen/reference
```

The llama.cpp baseline is a pinned release (b11870) built outside the repo, plus a BF16 GGUF of the same weights; without it `reproduce.sh` skips the llama.cpp rows. On a GPU other than the RTX 5060 set `LLAMA_CUDA_ARCH` (89 for an L4 or an RTX 4090):

```bash
scripts/setup_llamacpp.sh
```

DeepSeek V4.1 Flash has its own llama.cpp build, a newer release (b13591) beside the pinned one, because the pinned one lacks later fixes for that model:

```bash
LLAMA_CPP_DIR=~/.cache/llmie/llama.cpp-v41 LLAMA_CPP_REF=b13591 LLAMA_TARGETS="llama-server llama-tokenize" scripts/setup_llamacpp.sh
```

`scripts/llamacpp_layers.py` compiles a small program against that build, runs a GGUF model once on the CPU and saves the output of every layer. The engine is compared with it layer by layer on TinyLlama; without the file that test skips:

```bash
~/.venvs/llmie/bin/python scripts/llamacpp_layers.py --model models/tinyllama-bf16.gguf --reference tests/golden/reference --out tests/golden/llamacpp/tinyllama.safetensors
```

The goldens for its GGUF loader, prompt format and tokenizer need the 304 GB model in `models/DeepSeek-V4.1-Flash-1214-Uncensored-Q2_K-Fast` and DeepSeek's `tokenizer.json`, `tokenizer_config.json` and `config.json` in `models/deepseek-v4.1-flash-hf`; without them those tests skip:

```bash
V41=models/DeepSeek-V4.1-Flash-1214-Uncensored-Q2_K-Fast/DeepSeek-V4.1-Flash-1214-GSQ-RCO-Q2_K-Fast-00001-of-00007.gguf
~/.venvs/llmie/bin/python scripts/gguf_golden.py --model $V41 --gguf-py ~/.cache/llmie/llama.cpp-v41/gguf-py --out tests/golden/v41/gguf.json
~/.venvs/llmie/bin/python scripts/tokenizer_golden.py --model models/deepseek-v4.1-flash-hf --out tests/golden/v41/tokenizer.json
```

CI has neither that model nor a GPU, so `tests/data` holds a 737 KB model with random weights and the same architecture, and its layers from llama.cpp. Both files are committed; these commands write them again:

```bash
~/.venvs/llmie/bin/python scripts/make_tiny_v41.py
~/.venvs/llmie/bin/python scripts/llamacpp_layers.py --model tests/data/tiny-v41.gguf --ids $(seq 6 5 241) --names embd engram_rows engram_out attn_norm attn_out ffn_norm ffn_moe_logits ffn_moe_out ffn_shexp l_out result_norm result_output --out tests/data/tiny-v41.layers.safetensors
```

The layers of the real V4.1 file, for the prompt `arithmetic`, take about five minutes. `--gpu` keeps the experts on disk; without it llama.cpp reads the whole file first:

```bash
systemd-run --user --scope -p MemoryMax=12500M -p MemorySwapMax=0 \
    ~/.venvs/llmie/bin/python scripts/llamacpp_layers.py --gpu --model $V41 --ids 0 128803 3085 344 223 736 12 736 33 9361 418 270 1167 1353 16 128804 128822 --names embd engram_rows engram_out attn_out ffn_moe_logits ffn_out l_out result_norm result_output --out tests/golden/v41/layers.safetensors
```

The mixture-of-experts tests use a small OLMoE checkpoint with random weights, because the real one needs 13.8 GB in BF16. Its config and tokenizer come from OLMoE-1B-7B-0125-Instruct; without the files those tests skip, and the two whole-model tests also need the three kernels of `src/kernels/experts.cu`:

```bash
HF=models/olmoe-1b-7b-0125-instruct-hf
~/.venvs/llmie/bin/hf download allenai/OLMoE-1B-7B-0125-Instruct config.json tokenizer.json tokenizer_config.json --local-dir $HF
~/.venvs/llmie/bin/python scripts/make_tiny_olmoe.py --config-from $HF --out models/tiny-olmoe
~/.venvs/llmie/bin/python ~/.cache/llmie/llama.cpp-v41/convert_hf_to_gguf.py models/tiny-olmoe --outtype bf16 --outfile models/tiny-olmoe-bf16.gguf
~/.venvs/llmie/bin/python scripts/tokenizer_golden.py --model models/tiny-olmoe --out tests/golden/olmoe/tokenizer.json
~/.venvs/llmie/bin/python scripts/dump_reference.py --model models/tiny-olmoe --out tests/golden/olmoe/reference
```

The llama.cpp baseline on V4.1 Flash saves greedy tokens for five fixed prompts with the time to the first token, tokens per second, disk reads and peak memory. It takes most of the laptop's memory and disk bandwidth, so run it with everything else closed:

```bash
systemd-run --user --scope -p MemoryMax=12500M -p MemorySwapMax=0 \
    ~/.venvs/llmie/bin/python scripts/baseline_v41.py --model $V41 --out results/llamacpp_v41.json
```

The memory cap is for a 32 GB laptop: without it WSL's page cache can grow to 24 GB and leave Windows with almost nothing.

The vLLM baseline of the load runs is a pinned release (0.32.0) in its own virtual environment, `~/.venvs/llmie-vllm`; without it `reproduce.sh` skips the vLLM rows:

```bash
scripts/setup_vllm.sh
```

Then one script rebuilds the release preset, runs the tests and the HF comparison, benchmarks the engine (eager at max batch 1, 2, 4, 8, 16 and with CUDA Graphs at 1, 4, 16), HuggingFace and llama.cpp, runs vLLM's server and the engine under Poisson arrivals of 1 to 8 requests per second (whole-prompt prefill and token budgets of 256, 512 and 2,048) with the long-prompt stall probe, measures the time to the first token against prompt length, profiles batch-1 and batch-16 decode steps with Nsight Systems when `nsys` is installed, runs the on-chip memory microbenchmarks, draws the plots and the roofline, and rewrites the measured blocks of `results.md`. Plug the laptop in, use maximum performance mode and close other GPU programs first. A full run takes about 10 minutes; `--quick` is a smoke run, and `--skip-tests`, `--skip-hf`, `--skip-llamacpp`, `--skip-vllm`, `--skip-load`, `--skip-prefill` and `--skip-onchip` leave those parts out:

```bash
scripts/reproduce.sh
```

The "% of peak" figures and the roofline use measured ceilings, not datasheet ones: 323.6 GB/s and 34.5 TFLOP/s on the laptop (`hardware.md`). On another GPU measure both and pass them as `PEAK_GB_S` and `PEAK_TFLOPS`:

```bash
nvcc -O3 -arch=native src/practice/bandwith_test.cu -o /tmp/bandwidth_test && /tmp/bandwidth_test
```

```bash
nvcc -std=c++20 -arch=native scripts/gemm_peak.cu -lcublas -o /tmp/gemm_peak && /tmp/gemm_peak
```

The `results/` files and `results.md` are committed right after the code they measured, and `results/environment.txt` records the commit, GPU, driver, CUDA version and date of the run.
