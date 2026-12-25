# TODO

The order of the open issues, set on 2026-12-21 and updated on 2026-12-25, and who does each one. Joe writes kernels, the scheduler and the KV cache by hand; Claude writes loaders, config, wiring, benchmarks and accuracy runs, and Joe reviews them.

## Order

Joe and Claude work in two lanes at the same time. Every issue in Joe's lane has a stub on `main` since 2026-12-22: the spec sits above the stub, and the tests are in `tests/todo/` (`ctest --preset debug -L todo_joe -R <suite>`).

| When | Joe (by hand) | Claude (Joe reviews) |
|---|---|---|
| Now | #125 preemption under memory pressure: free-block watermark at admission, output reservation | |
| Next | #244 quantized GEMM kernels, and the three #233 kernels (`route_topk`, `gather_rows`, `combine_experts`) | Rest of #233 once those kernels exist: load quantized OLMoE, then measure speed and accuracy against llama.cpp |
| After #233 | #122 overlap host work with GPU work | #237 and #238 in one rented multi-GPU session |
| Decision | Decide again whether V4.1 is worth it once OLMoE streaming works | |
| V4.1 | #247 compressed KV cache and sparse attention, #248 engram lookup, #252 chunked prefill for MoE | #245 expert streaming, #253 runner at batch size 1, #249 per-token profile, then #250 hot expert cache and #251 expert prefetch |
| Optional, any time | #104 FP8/INT8 GEMM; an FP8 prefill reader and a grouped FP8 kernel, only if a model needs the room | Accuracy and benchmark runs for each |

## Notes per issue
- #125: `Scheduler::schedule` and its watermark, in `src/sched/scheduler.cpp`.
- #244: `gemm_quant` covers Q2_K, Q3_K, Q4_K, Q5_K and Q8_0. The V4.1 file has one layer with Q4_K tensors, which the issue does not mention. The one IQ4_NL tensor is the Engram table, decoded in #248. Test on TinyLlama quantized to those types with `llama-quantize`.
- #233: the BF16 loader, tokenizer, prompt format and runner wiring are merged (#258). The three kernels are stubs with specs, and their tests are in `tests/todo/gpu/`; they can be written and tested before #244. The full OLMoE (13.8 GB) does not fit in 8 GB of VRAM, so running it needs #244 (or #104) first.
- #122: `Scheduler::schedule_ahead` and the `patch_token_ids` kernel. It removes the 0.8 ms host gap (about 10%) at batch 1 on TinyLlama. It gains nothing on V4.1, which is bound by disk reads; #251 is what hides that.
- #126 is done, off by default (`--kv-dtype fp8`): twice the tokens, slower attention and prefill (`results.md`, "FP8 KV cache"). #104: once #244 exists, #104 is not needed for OLMoE and only speeds up TinyLlama.
- #237 and #238: one rental covers both; #237 goes after #233 and before the V4.1 issues. Rentals cost money, so Claude asks Joe before starting one.
- #247, #248, #252: five attention kernels in `src/kernels/sparse_attention.cu`, three host functions in `src/model/engram.cpp`, and `plan_expert_passes` in `src/model/expert_passes.cpp`. Their interfaces may change once the runner (#253) calls them.
- V4.1: output cannot fully match llama.cpp until #247 and #248 are done, so check #253 one piece at a time, and profile (#249) before the speed work (#250, #251, #252). The result worth showing is beating llama.cpp on the same laptop (about 1 token per second, `baselines.md`) with a profile that explains why.

## What each issue has to update

The site, the README and the comparison are all measured on TinyLlama, so a full re-measure is only needed when an issue changes TinyLlama's default speed or output. An issue that adds a new path gets its own results section, tests and timeline entry instead.

| Issue | Update |
|---|---|
| #122 overlap host work | Full: every TinyLlama step changes, so `reproduce.sh`, the batch sweep, the step sweep and `compare.py` (about 3 hours) all run again, and every page that reads them is checked |
| #104 FP8 weights | Full only if FP8 becomes the default; otherwise a kernel page, profiling, accuracy runs and their own results section |
| #125 preemption watermark | Targeted: scheduler and serve tests, the comparison's memory test (test 6) and a soak; throughput tables only if admission changes at normal load |
| #244 quantized GEMM | Kernel-page style (tests, Nsight Compute, accuracy, site chapter, own section) without the comparison rerun: the BF16 TinyLlama numbers do not move |
| #233 OLMoE, the V4.1 issues, Muse Glimmer | New-model sections like Qwen2.5 (own results, accuracy, timeline); TinyLlama tables stay |
| #237, #238 multi-GPU | One new section from the rental session |

Since 2026-12-21 every benchmark times with `CLOCK_MONOTONIC_RAW`, so reruns no longer carry WSL's clock error; sections measured before that are listed in `results.md`, "The clock under older results".

## Skipped

- #232 LoRA adapters: only needed to serve fine-tunes. V4.1 runs without them; its low-rank compressed KV is part of the base weights and belongs to #247.

## Side quest: Muse Glimmer 1.5 (after #244)

The file is `~/models/Muse-Glimmer-1.5-30B-Uncensored/Muse-Glimmer-1.5-30B-Uncensored-IQ4_XS.gguf` (15.2 GB, IQ4_XS with Q5_K and Q6_K tensors).

- It is a dense 28B model: 52 layers, width 6656, 32 query heads over 2 KV heads, head size 128, FFN 19968.
- New pieces only this model needs: a per-layer sliding-window pattern (window 2048), a gate on the attention output, q and k norms, post-attention and post-FFN norms, final logit softcapping (20.0) and a logit scale, and a Llama-4-style BPE tokenizer with 202,048 tokens.
- Little of it carries over to V4.1: IQ4_XS is not in the V4.1 file; only the GGUF loader and Q5_K are shared.

Ceilings from bandwidth for one user, not measurements (GPU 324 GB/s measured in `hardware.md`, CPU RAM about 60 GB/s guessed, PCIe 4.0 x16 about 25 GB/s):

| Path | Weight bytes read per token | Ceiling | Realistic |
|---|---|---|---|
| About 2-bit (IQ2_XXS), all on the GPU, embedding table on the CPU | about 7 GB on the GPU | about 45 tok/s | about 25 to 35 tok/s, if it fits |
| IQ4_XS split between GPU and CPU | 6.5 GB GPU, 7.7 GB CPU RAM | about 7 tok/s | about 4 to 5 tok/s |
| About 3-bit (IQ3_XXS) split | 3.7 GB CPU RAM | about 12 tok/s | about 8 tok/s |
| IQ4_XS streamed over PCIe | 7.7 GB over PCIe | about 3 tok/s | lower |

- Only the 2-bit file in VRAM passes 10 tok/s without help. It is tight in 8 GB, loses quality, and needs a downloaded IQ2 GGUF; requantizing the IQ4_XS file would stack two rounds of rounding loss.
- The engine already has speculative decoding and prompt lookup. Verifying k drafted tokens reads the weights about once, so it could lift the 3-bit split to about 15 tok/s or more, given a draft model with the same 202,048-token tokenizer.
- The split paths need a CPU matmul backend, which the engine does not have. The 2-bit path only needs IQ2 kernels in #244 and the new layers above.
- Batched serving passes 10 tok/s in total even with IQ4_XS, since each step reads the weights once for every sequence.
- Fine-tuning a 28B model does not fit in 8 GB.
