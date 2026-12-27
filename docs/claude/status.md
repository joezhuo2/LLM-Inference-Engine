# Status

This file is a log, oldest first: the dated notes below, then `## Snapshot` sections. Read the last snapshot first. Since #220 `results.md`, `profiling.md`, `baselines.md`, `hardware.md` and `ownership.md` are at the repo root, so older entries that say `docs/results.md` and so on mean those. Always confirm against git (`git fetch`, `git log --oneline origin/main`, `git branch -vv`, `gh pr list --state all -L 5`) before acting; this file may be behind.


2026-10-11: branch 19 has since merged (main 135b3bd). Joe's `kv/block-manager-impl` (main checkout) now holds his BlockManager (c27b0b5, 034de07) plus 6 Claude fix commits (17184c8..d90b5c7: format, allocate loop, slot formula, invalid_argument everywhere, constructor validation, tests moved to `tests/unit/`). All 15 BlockManager tests pass (also under ASan and UBSan), gate green with GPU. Not pushed. The gate copy for the main checkout is `~/.cache/llmie-claude/verify-main.sh`.
2026-10-11 (later): #29 merged (main 37a4712, main checkout fast-forwarded). Branch 21 `tools/bench` done locally in the worktree, 4 commits (cfafce5..523de4f), not pushed: workloads (engine_core), metrics and CSV (engine_core), `run_one_at_a_time` driver (engine_runtime, GPU tests), `engine bench` command. Batch 1 only until branch 20; `--max-batch`, `--graphs` and peak KV blocks are deferred to then. Joe confirmed all decisions (separate `_summary.csv`, EOS ignored by default, warmup 3, seed `seed + i`, batch 1 until branch 20); recorded in `m3_plan.md`. PR summary in `branch21_summary.md`.
2026-10-12: Joe's `paged_attention_decode` (branch `kernel/paged-attention-impl`, main checkout, 8 local commits on f840222, not pushed). Joe's draft was committed as-is (219d121), then Claude fixed it one issue per commit: clang-format, shared memory layout and the host read of the device `context_lens` (the segfault), 2-D `out` and head derivation, full argument validation, unused code. All 19 tests pass, compute-sanitizer memcheck 0 errors, tests moved to `tests/gpu/test_paged_attention.cpp` and `todo_gpu_tests` deleted, gate green (329 debug, 159 cpu), learning log terms added blank. The first commit does not pass the format gate alone (rebase-merge: squash or accept). Only the `Scheduler` Part C stub remains for M3; next is branch 20 `model/paged-runner`.
2026-10-14: PRs #30 to #33 merged (main 9a628be): bench, write_kv, paged attention, scheduler are all Joe's real implementations now. Branch 20 `model/paged-runner` done locally in the worktree, 3 commits on 9a628be (32aae16, b729bc4, 62837ba), not pushed, gate green with GPU (debug 364, cpu 186): `PagedBatch`/`build_paged_batch`/`sample_rows` (engine_core, CPU tests), `PagedRunner` (engine_runtime; HF teacher-forced 99.66% argmax, mean |dlogit| 0.025 with 16 concurrent; one-token prompt bit-identical to `ModelRunner`), `serve()` loop and `tests/gpu/test_serve.cpp`. M3 exit criterion met on the real model: 16 concurrent greedy requests identical to 16 solo runs, forced preemption (6 preemptions) keeps greedy and sampled outputs; sampled concurrent vs solo agrees for 12 of 16 requests fully and for at least 27 of 48 tokens (batch 16 vs batch 1 cuBLAS rounding). Prefill uses the decode kernel one row per prompt token (context length position + 1). `ModelRunner` stays as the contiguous oracle. Next: branch 22 M4 stubs for Joe, branch 23 batched bench (`--max-batch` through `serve`, peak KV blocks), then Joe's M4 kernels.
2026-10-15: #34 merged (main f552fd2). Branch 22 `kernel/m4-stubs` done locally in the worktree, 6 commits (913752b..c1cdb9c), not pushed, gate green with GPU (debug 368, cpu 188): Part C stubs `fast::add_rmsnorm`, `fast::rope`, `fast::swiglu`, `DecodeGraphs` with specs and todo_joe tests, plus Part B `pad_decode_batch`, `PagedRunner::stage`/`run_staged`/`logits`. Summary in `branch22_summary.md`. Next: Joe implements the four; then branch 23 (wire fast kernels and graphs into the runner and serve, `engine bench --max-batch --graphs`, peak KV blocks).
2026-10-15: PRs #34 to #36 merged (main 231d886: paged runner, M4 stubs, batched bench). Branch 28 `tools/profiling` done locally in the worktree, 5 commits on 231d886 (536f945..1f124e5), not pushed, gate green with GPU (debug 375, cpu 189): NVTX ranges in `PagedRunner::run_staged` and `serve_step`, `engine bench --profile` (cudaProfilerStart/Stop around the timed run), `scripts/profile_report.py` (launch gaps, per-op GPU time, top kernels, bandwidth; 9 python tests as ctest `PythonScripts.ProfileReport`), `scripts/profile.sh nsys|ncu`, `docs/profiling.md`. First measurement with naive kernels at batch 1: median TPOT 8.4 to 10.4 ms (laptop clocks vary), 199 to 233 GB/s of weights = 61 to 72% of 323.6 GB/s, so MVP criterion 2 (60%) is already met or borderline; kernel busy time 7.2 to 7.6 ms (273 to 289 GB/s), gate_up GEMV 42% and down 23% of kernel time, 11% idle gaps, 267 kernels per step.

2026-10-15 (later): #37 merged (profiling). Branch 29 `tools/baselines` done locally in the worktree, 4 commits on 9d2680b (40a1d18, a851d72, cff8bd4 and the plot commit), not pushed, gate green with GPU: `scripts/bench_workload.py` + `bench_csv.py` (Python port of the C++ workload, pinned tokens), `baseline_hf.py` (sequential and static batches), `baseline_llamacpp.py` (llama-bench JSON, NOT run against a real binary, llama.cpp not installed), `plot.py`, `docs/baselines.md`. Measured (32 requests, 64 prompt, 64 output, release): engine 108.7 / 399.7 / 1013.8 tok/s at max batch 1 / 4 / 16 (9.3x batch 1, MVP criterion 3 met), HF static batches 36.2 / 134.7 / 531.9; batch-1 weight bandwidth engine 227 GB/s (70% of 323.6), HF 76 GB/s.

2026-10-15 (evening): Joe's `fast::add_rmsnorm` on `kernel/add-rmsnorm-impl` (main checkout, 3 Claude commits on top of Joe's 5, not pushed): 25 tests pass and moved to `tests/gpu/`, memcheck 0 errors, formatted, ncu comparison recorded in `docs/profiling.md` (fused 11.4 to 11.8 us vs naive pair 11.9 to 14.5 us at 1/16/64 rows, 2/3 of the DRAM bytes, latency bound). Gate (format, debug and cpu builds, CPU tests) green; the GPU went down during the gate, so the GPU tests were last run before the format-only commit. Re-run `ctest --preset debug -R AddRmsnorm` when the GPU is back. Remaining Part C: rope, swiglu, DecodeGraphs.

2026-10-15 (night): Joe's `fast::rope` on `kernel/rope-vec-impl` (main checkout, 5 Claude commits 30960dd..ca090f6 on Joe's 71756b0, not pushed): host `inv_freq` table (device `__powf` and `powf` both broke bit identity, 3 of 9 tests), dead block removed, parallelized over pairs and head groups, tests moved to `tests/gpu/`, memcheck 0 errors, ncu in `docs/profiling.md` (6.5 to 7.0 us vs naive 9.0 to 10.5 at 1/16/64 tokens, 17.9 vs 36.1 at 512). Gate green with GPU (debug 409, cpu 189). The move commit has no changelog entry of its own (it landed with the profiling commit). Remaining Part C: swiglu, DecodeGraphs.

2026-10-16: #38 to #40 merged (baselines, add_rmsnorm, fast rope; main 15569cd). Branch 30 `docs/results` done locally in the worktree, 5 commits on 15569cd (9b8642e, 58f04f4, d5debf7, 13ec51c plus this note), not pushed, gate green (debug 409, cpu 189): `scripts/make_results.py`, `scripts/reproduce.sh` (full run about 10 minutes, `--quick`, `--skip-tests`, `--skip-hf`), `docs/results.md` (auto blocks for environment, scoreboard, table, decode-step profile; hand-written kernel table), the first measured data in `results/` and `results/plots/`. Scoreboard on commit d5debf7 with naive kernels still wired: 1a met (99.57%, 0.0285), 1b NOT met as exact match (15 of 20, rest are near ties of at most 2 ulps), 2 met (225 GB/s = 69%), 3 met (9.4x). RULE from Joe: every cleanup after his impl must also refresh docs/results.md (wire the kernel, rerun reproduce.sh, update the Kernels row, add the ncu section, commit results/ with the code). Fast add_rmsnorm and fast rope exist and are NOT wired into PagedRunner yet (branch 27b); fast swiglu, paged attention v2 and DecodeGraphs are still open.

2026-10-17: Joe's `DecodeGraphs` on `runtime/cuda-graphs-impl` (main checkout, 6 Claude commits on Joe's e13231e, not pushed, gate green with GPU: debug 447, cpu 189): tidy (exec graph only, 3-argument `cudaGraphInstantiate`, dead branch and includes removed), tests moved to `tests/gpu/` and `todo_gpu_tests` deleted, CUDA kept out of the public header (`CUgraphExec_st` forward declaration), wiring (`serve`, `serve_step`, `run_batched` take a `DecodeGraphs*`; `engine bench --graphs`; two serve tests; `engine + graphs` plot series), a bench fix (`--graphs` needs a created stream, the legacy default stream cannot be captured; found only in release because the tests use a created stream), the graphs series in `reproduce.sh` and `make_results.py`, and the measurements. memcheck on the 8 tests: 0 errors, 0 leaks. Batch-1 decode step: idle 11.3% to 0.9%, 17 gaps to 0, TPOT 9.49 to 8.51 ms, 218 to 243 GB/s (75% of peak); bench tokens/s at max batch 1/4/16: 105/391/998 to 117/418/1057. Scoreboard: 2 met (75%), 3 met (9.1x), 1b still not met (15 of 20). Fast add_rmsnorm, rope and swiglu are still NOT wired into PagedRunner (branch 27b); paged attention v2 is open. Next: wire the fast kernels (rerun reproduce.sh, update the Kernels rows), then M4 closes on paged attention v2.

2026-10-19: #44 merged (cuda graphs, main 7ce15d4). Two branches done locally in the worktree. (1) `kernel/paged-attention-v2-stub` (2 commits 937ba81, c356ce9; Joe pushed it, origin has it): the paged attention test harness moved to `tests/support/paged_attention_harness.h` (kernel function pointer, 40 v1 tests unchanged), the `paged_attention_decode_v2` Part C stub with TODO(JOE) spec (same arguments as v1, online softmax, BF16 score rounding kept, no table-capacity cap, tested to 8192 tokens), 18 todo_joe tests in `tests/todo/gpu/test_paged_attention_v2.cpp` (the v1 suite plus 4096 and 8192 contexts, contexts around 256/512/1024, rising/falling/spike running maximum, batch of an 8192-token row with short and padding rows); validated against a throwaway online-softmax kernel (23 of 23 pass) and 8 mutants (all caught: unrounded scores, stale max, 2048 cap, wrong kv head, output offset, writing padding rows, off by one, reading past the context); `todo_gpu_tests` target is back. (2) `runtime/wire-fast-kernels` (branch 36, commits a0bfdd9, e07c022 and the results commit): `PagedRunner` runs `fast::rope`, `fast::swiglu` and `fast::add_rmsnorm` (add1+norm2 and add2+next norm1 fused; 267 to 224 kernels per decode step); `fast::add_rmsnorm` is NOT bit-identical to naive add + rmsnorm (reduction order), so paged HF teacher-forced moved from 99.66% / 0.025 to 99.57% / 0.0247 and request 6 of the 16-request greedy serve test now leaves its solo run at an exact BF16 tie (15.625 both, found with a temporary oracle diagnostic); the serve tests now accept ties within 2 ulps by the ModelRunner oracle and the sampled test needs 10 of 16 identical (was 12) instead of a 16-token shortest prefix. Measured gain 1% to 2% (within clock noise): rope 96.7 to 56.1 us/step, fused add+norm 4.8 us/launch vs 4.1 for the naive pair in place (the fusion saves launches, not kernel time, worth for Joe to look at), eager TPOT 9.53 to 9.30 ms, graphs 8.49 to 8.37 ms, bench batch 16 graphs 1060 to 1075 tokens/s. Scoreboard: 2 met (76%), 3 met (9.1x), 1b not met (15 of 20). Next for Joe: implement paged attention v2 (stub on the stub branch); then wire v2 and rerun reproduce.sh. Lesson: Joe switched the worktree from wire-fast-kernels to the stub branch at 09:03 while edits were pending; the branch guard in my scripts catches it.

## Milestones

| Milestone | Due | State |
| --- | --- | --- |
| M1 Foundations | Oct 4, moved to Oct 7 (solo) | **Closed Oct 9.** All four exit criteria passed on Joe's GPU (details below). |
| M2 Correct naive engine | Oct 18 | **Closed Oct 9.** Branches 10 to 14 merged (#19 to #23). Free-running criterion: option 1 (near ties), confirmed by Joe. Plan in `m2_plan.md`. |
| M3 Paged KV and batching | Nov 1 | **Started Oct 9.** Branches 15 to 18 merged (#24 to #27); branch 19 (Request, scheduler stub and tests) done locally. Order confirmed by Joe Oct 10. Plan in `m3_plan.md`. |
| M4 Fast | Nov 8 | Not started. |
| M5 Shipped | Nov 15 | Not started. If behind at M3, push the MVP to early December rather than cut the core. |

## Merged to main (#6 to #13 squash-merged; from #14 on, rebase and merge)

| PR | Branch | Content |
| --- | --- | --- |
| #6 | build/m1-scaffolding | CLI11 and subcommand CLI, json dependency rename, CI `-LE todo_joe` and Python syntax job, clangd compile database, `scripts/requirements.txt` |
| #7 | core/tensor-and-buffers | changelog, DType and Tensor, `ReflowComments: false`, `engine::Stream`, CUBLAS_CHECK and KERNEL_CHECK, `engine_runtime` with DeviceBuffer, PinnedBuffer, comments moved to the learning log |
| #8 | kernel/cublas-gemm | BF16 test helpers, `Blas` handle (stream plus fixed workspace), `gemm` with the row-major trick and tests (Part B) |
| #9 | model/config | `ModelConfig`, `parse_config`, `load_config`, `tests/support/paths.h` |
| #10 | loader/safetensors-stub | `MappedFile`, the `parse_safetensors_header` Part C stub with spec, 28 todo_joe tests, macOS most-vexing-parse fix |
| #11 | build/ci-timeouts | CI job timeouts, apt retries, conditional clang-format install |
| #12 | loader/weight-upload | Branch 6: weight layout planner, ModelWeights, double-buffered pinned upload, `load_weights` |
| #13 | docs/ignore-claude-notes | `docs/claude/` gitignored |
| #14 | loader/safetensors-parser | Joe's `parse_safetensors_header` (Part C), Claude's cleanup, tests moved into `unit_tests` |
| #15 | tools/checksum | Branch 7: `dtype_name`, `checksum_bf16`/`checksum_file`/JSON, `CopyOp.shape`, `checksum_device`, `engine checksum`, `scripts/checksum.py`, golden tests |
| #16, #17 | docs/m1-readme | Branch 8: `docs/ownership.md`, the README (first as a status page, then rewritten as a project overview at Joe's request) |
| #19 | tokenizer/sentencepiece | Branch 10: SentencePiece dependency, `Tokenizer`, `chat_prompt`, tokenizer golden, `prompts.json`, `dump_reference.py`, reference self-check |
| #20 | kernel/naive-oracles | Branch 11: naive embedding, RMSNorm (with the summation-order tolerance), add, RoPE, SwiGLU, test support (`device.h`, `safetensors_file.h`, `compare_bf16`) |
| #18 | build/repo-housekeeping | Branch 9: untracked the machine-specific `models` symlink (each machine runs `ln -s ~/models models`) and the compiled `src/practice/bandwith_test` |
| #21 | kernel/naive-attention | Branch 12: `store_kv`, naive causal GQA attention, HF `attn` check on all 22 layers, nvcr.io CI container |
| #22 | model/forward | Branch 13: `greedy`, `ModelRunner`, teacher-forced golden harness, `generate_greedy` and the free-running check, `TextStream`, `engine generate` |
| #24 | kv/block-manager | Branch 15: `BlockManager` Part C stub, spec, 15 todo_joe tests |
| #25 | kv/paged-cache | Branch 16 (squashed by Joe into b67a037): `kv_cache_blocks`, `KvCache`, `device_free_bytes`, `write_kv` Part C stub with 8 todo_joe tests |
| #26 | kernel/paged-decode-attention | Branch 17 (Joe recommitted it as 8a3840e, fe22686): `paged_attention_decode` Part C stub with spec, 19 todo_joe tests |
| #27 | sampling/batched | Branch 18: `SamplingParams` in engine_core with `validate`, per-row `SampleRow` sampling (noise without the batch row), `Sampler`, top-k and top-p by threshold search, `--top-k`/`--top-p` |
| #23 | sampling/temperature | Branch 14: shared `block_argmax`, Gumbel-max `sample` (Philox, double logs), `generate` with `SamplingParams`, `--temperature`/`--seed`, README criterion |

`main` is now `2f91aae` (#27). PR #17 needed a rebase: it was the already-merged #16 branch plus a "Merge branch 'main'" commit from GitHub's "Update branch" button, so GitHub reported `rebaseable: false`; Joe reset it to main plus the one new commit and force-pushed. Lesson: after a PR merges, start a new branch from `origin/main`; never use "Update branch" on PRs that will be rebase-merged.

## M1 verification (Joe's run, Oct 9, in the Claude worktree)

`scripts/checksum.py` wrote `tests/golden/checksums.json`; `ctest --preset debug -LE todo_joe` passed 119 of 119 (36 gpu, including `ChecksumGolden.DeviceWeightsMatchPyTorch`, `LoadWeights.RealTinyLlamaLandsOnTheDevice`, `ChecksumDevice.MatchesTheFileAfterUpload` and all four upload chunk sizes); compute-sanitizer memcheck with leak check: 0 errors, 0 bytes leaked; `engine checksum` loaded 2.20 GB in 0.259 s (8.50 GB/s) and printed 201 tensors identical to PyTorch. The 8.5 GB/s upload is well under PCIe peak (likely page-cache reads and single-threaded memcpy into pinned memory); not a blocker, worth an nsys look in M4.

## Done but not merged

`sched/scheduler` (branch 19, Part A plus a Part C stub), 3 commits on `2f91aae`, not pushed, each gated with the GPU available (debug 258 of 258, cpu 121 of 121):

1. 25d5870 `Request` (`include/engine/sched/request.h`, `src/sched/request.cpp`) with `length()`, `token(pos)` and `validate(request, max_context)`; CPU tests in `tests/unit/test_request.cpp` (Part A).
2. 706ad6f `Scheduler` Part C stub with the TODO(JOE) spec (`include/engine/sched/scheduler.h`, `src/sched/scheduler.cpp`), `SchedulerConfig`, `Step`.
3. cadbaac 21 todo_joe tests in `tests/todo/unit/test_scheduler.cpp` (all fail against the stub; they also need Joe's `BlockManager`). Validated against a throwaway (all pass, ASan and UBSan clean) and 22 mutants (all caught).

Joe's earlier open questions on branch 18 (top-p tie rule, noise without the batch row) were merged as recommended in #27.

## Next steps for Claude

1. Joe reviews and pushes branch 19 (decisions in `m3_plan.md`, notes in `review_notes.md`), and implements `BlockManager`, `write_kv`, `paged_attention_decode` and `Scheduler`; when a todo file passes, move it to `tests/unit/` or `tests/gpu/` and delete the empty todo target.
2. Branch 20 `model/paged-runner` (Part B): `ModelRunner` on the paged cache with batched inputs built from a scheduler `Step`, plus the real-model M3 check (16 concurrent vs 16 solo runs, with and without forced preemption). Needs Joe's `write_kv` and paged attention to pass; decide with Joe how prefill attends (paged prefill kernel or the decode kernel per prompt row). Start from `origin/main`.

## Part C stubs that exist

- `BlockManager` (branch 15, merged): `src/kv/block_manager.cpp`, tests in `tests/todo/unit/test_block_manager.cpp`.
- `write_kv` (branch 16, merged): `src/kernels/write_kv.cu`, tests in `tests/todo/gpu/test_write_kv.cpp`.
- `paged_attention_decode` (branch 17, merged #26; implemented on `kernel/paged-attention-impl`, unpushed): `src/kernels/paged_attention.cu`, tests in `tests/gpu/test_paged_attention.cpp`.
- `Scheduler` (branch 19, local): `src/sched/scheduler.cpp`, tests in `tests/todo/unit/test_scheduler.cpp`.

Still to come in M3: paged prefill attention (or the decode kernel per prompt row, decided in branch 20); in M4 the fused or vectorized kernels and CUDA Graphs.

## Open items and notes

- `docs/exercises/learning_log.md` and `changelog.md` conflict between parallel branches at the end of the log and the top of the changelog; keep both sides.
- Leave `src/practice/` untouched (Joe's exercises); the bandwidth test that satisfied M1 is `src/practice/bandwith_test.cu` (323.6 GB/s).
- Joe fixed his `cudaMalloc`/`cudaFree` definitions himself (049b3a4). Still worth a look when he next edits the log: warp shuffle exchanges registers without going through shared memory.
2026-10-15 (later): branch 23 `bench/batched` done locally in the worktree, 3 commits (b24a911, 2f77b05, 899846a) on d611069, not pushed, gate green with GPU (debug 374, cpu 188): `serve_step`/`ServeStats`, `run_batched` (arrivals, peak KV blocks), `engine bench --max-batch N` (0 keeps the one-at-a-time ModelRunner path). Independent of Joe's branches 24-26; `--graphs` and wiring fast kernels into PagedRunner come after those merge.

2026-10-20: #47 merged (paged attention v2 impl, Joe's; main 2df22f6; his numbering: v2 impl is Branch 37). Branch 38 `runtime/wire-attention-v2` done locally in the worktree, 3 commits on 2df22f6 (0b1fc83 sampled preemption test tolerance 14 of 16, 79c1f91 PagedRunner calls `paged_attention_decode_v2`, 334736d results + profiling.md + results/ refreshed on 79c1f91), not pushed; gate green with GPU (debug 470, cpu 189) for the first two, the results commit is docs/data only. Attention 883 to 272 us per decode step; graphs TPOT 8.43 to 7.96 ms (260 GB/s = 80%); bench with graphs at max batch 1/4/16: 124/468/1386 tok/s (11.1x). The eager profile of that run was noisy (24% idle, HF rows slower). Joe said "branch 27" but the repo numbering says this is 38. Next: split the context across blocks for attention (needs a scratch buffer, signature change), then M5 (cloud benchmark, llama.cpp baseline, README, demo).

2026-10-20 (later): `kernel/add-rmsnorm-tune` (branch 39 in the changelog numbering; Joe will say when to do the attention stub, which is then 40) done locally in the worktree, STACKED on `runtime/wire-attention-v2` (needs a rebase onto main after that PR merges), 2 commits: 1aa5e88 (vectorized `add_rmsnorm_vec_kernel`, 3 new test shapes, gate green debug 473 / cpu 189, memcheck 0 errors) and f701cd2 (docs/profiling.md section, `scripts/add_rmsnorm_bench.cu`, results refreshed with `--skip-hf`). Fused kernel 10.9/10.7/11.1 us to 4.0/4.3/5.3 us at 1/16/64 tokens; 177 to 73 us per decode step; end-to-end gain inside noise (graphs TPOT 7.96 to 7.83 ms, 82%).

2026-10-20 (evening): branch 40 `kernel/paged-attention-split-stub` done locally in the worktree, 3 commits on cded25e (98405ea harness takes a `std::function`, e809b98 `paged_attention_decode_split` Part C stub with TODO(JOE) spec, 5ac2bb0 94 todo_joe tests in `tests/todo/gpu/test_paged_attention_split.cpp`, `todo_gpu_tests` target is back), not pushed. Signature = v2 args + F32 scratch `[B, heads, num_splits, head_dim + 2]` (num_splits is its 3rd dim), deterministic merge in split order, empty splits neutral. Gate green WITHOUT the GPU (it was down all session; cpu 189, debug 189 with gpu skipped). NOT yet validated: the new tests against a throwaway implementation (saved at `~/.cache/llmie-claude/split_throwaway.cu`; copy over `src/kernels/paged_attention_split.cu`, run `ctest --preset debug -L todo_joe`, restore the stub, no mutants run) and the harness change against the v1/v2 GPU suites (`ctest --preset debug -R PagedAttention`). Next: Joe implements it, then wiring branch (PagedRunner owns the scratch, rule for choosing num_splits) and reproduce.sh.

2026-10-22: #50 merged (split stub; main e2a6214). Branch 41 `kernel/paged-attention-split-impl` done locally in the worktree at Joe's request (he reads the code to learn it instead of writing it), 3 commits on e2a6214 (impl, tests moved to tests/gpu + todo_gpu_tests deleted, timings + bench script), not pushed, gate green with GPU (debug 567, cpu 189). Impl = v2 partial kernel on a (split, head, row) grid + merge kernel, split on block boundaries. All 94 tests pass, 3 mutants caught, memcheck 0 errors on 82 tests (8192/long-row/HF excluded). Batch 1: 8 splits give 2.8x at 2048 and 8192 tokens; batch 16 ties or loses except 8192 (1.2x). Rule for num_splits in docs/profiling.md. Next: wiring branch (PagedRunner owns scratch, picks num_splits, CUDA Graphs capture needs a fixed num_splits per captured batch size), reproduce.sh, update docs/results.md.

2026-10-24: #51 merged (split impl; main b597d93). Branch 42 `runtime/wire-attention-split` done locally in the worktree, 3 commits on b597d93 (cde3aa1 `attention_splits` rule + `PagedBatch::longest_context` with CPU tests, e298faf PagedRunner calls the split kernel when the rule gives more than 1 split, owns a 66 KB scratch, new long-context GPU test with a caught mutant, 3eb9f4f profiling/results/README), not pushed, each gated with GPU (debug 570/571/571, cpu 192). Eager batch-1 TPOT at a 1,984-token prompt 14.7 to 10.2/10.9 ms; short contexts and graphs unchanged (reproduce.sh workload never splits, so results.md measured blocks untouched). Graph replays keep v2 because DecodeGraphs captures on a context-0 dummy; the fix (one graph per bucket and split count) is Part C, proposed to Joe in `branch42_summary.md`. Next: Joe decides on that DecodeGraphs change, then M5.

2026-10-24 (later): #52 merged (main eab6655). Branch 43 `runtime/graphs-split-attention` done locally in the worktree at Joe's request (Claude implements the Part C DecodeGraphs change, Joe reads it), 3 commits on eab6655 (7770e78 one graph per (bucket, split count) + `covers` rejects contexts past max context, a5a7016 four long-context GPU tests with a caught mutant, 3979f78 docs), not pushed, gated with GPU (debug 575, cpu 192), memcheck 0 errors on 12 graph tests. Graphs batch-1 TPOT at a 1,984-token prompt 14.0 to 9.1 ms; graphs beat eager at every length again. Summary in `branch43_summary.md`. Next: M5 (llama.cpp baseline on a real binary, cloud GPU run, roofline plot, README results, demo GIF).

2026-10-25: Branch 44 `tools/llamacpp-baseline` done locally in the worktree, 6 commits on eab6655 (83d51d1 setup script, 784b219 llama-bench wrapped samples, 6dd9ace batched-bench curve + reproduce.sh, eafb664 queueing over 32 requests, then the plot label fix and the results commit), not pushed, each gated with GPU (debug 571, cpu 192). llama.cpp b11870 built in `~/.cache/llmie/llama.cpp`, GGUF at `models/tinyllama-bf16.gguf`. Engine + graphs beats llama.cpp at every batch size (1.16x / 1.21x / 1.09x at 1 / 4 / 16). Branch 43 is still unmerged (changelog/learning log conflict: keep both). Summary in `branch44_summary.md`. Next M5: cloud GPU run (setup script takes `LLAMA_CUDA_ARCH=89`), roofline plot, README results, demo GIF.

2026-10-25 (later): #54 merged (llama.cpp baseline; main 1ad25fa, a merge commit). Branch 45 `tools/roofline` done locally in the worktree, 5 commits on 1ad25fa (d98bce3 `scripts/gemm_peak.cu` measured BF16 GEMM peak 34.5 TFLOP/s in docs/hardware.md, 0a6a92c `scripts/roofline.py` + 13 tests, 7d60861 reproduce.sh batch-16 nsys profile + roofline + `auto:roofline` block + PEAK_TFLOPS env, f0396c2 label fix, b4b79bc results from reproduce.sh on 7d60861), not pushed, first four gated with GPU (debug 575, cpu 192). Findings: batch-1 GEMVs at 91 to 102% of the 323.6 GB/s roof; at batch 16 GEMMs take the same time (16 FLOP/byte, 5.2 TFLOP/s) and attention grows 333 to 1,631 us/step (19% of kernel time, 7% of its roof, v2 because 5+ rows never split): the biggest remaining target. Whole step with graphs 82% of roof at batch 1, 68% at 16. llama.cpp batch-16 runs were noisy (953 to 1271). Summary in `branch45_summary.md`. Next M5: cloud GPU run (set PEAK_GB_S and PEAK_TFLOPS from bandwith_test and gemm_peak there), README results, demo GIF; possible Part C: attention at batch 16.
2026-10-25: web site plan written to docs/claude/web_plan.md (restrained terminal theme, Next.js in web/, Claude builds, Joe reviews); first branch docs/api-contract.

2026-10-25 (evening): Branch 46 `docs/m5-readme` done locally in the worktree, STACKED on `tools/roofline` (PR #55 open; rebase onto main after it merges), 3 commits (bc393fb Results section: goals table, tok/s table, throughput + roofline plots, llama.cpp margin, roofline reading; 277a89b clean-clone reproduce steps: venv, golden data scripts, setup_llamacpp.sh, reproduce.sh, PEAK_GB_S/PEAK_TFLOPS commands verified with -arch=native; 45e9637 stale running/hardware/layout text), not pushed, each gated with GPU (debug 575, cpu 192). Cloud branch skipped by Joe; README says laptop only. Open for Joe: README goal 1 accepts near ties (so 1b is met), but make_results.py scores 1b as "not met" against "exact on at least 18 of 20"; one of the two should change. No learning log terms (docs only). Remaining M5: demo GIF, resume bullets.
2026-10-25 (night): 4th commit on docs/m5-readme f9613c0: make_results.py scores 1b by the near-tie rule (TARGET_TIE_ULPS 2, every unmatched prompt needs a tie line); results.md scoreboard regenerated, 1b met; gate green with GPU.

2026-10-25 (later): branch 48 `docs/api-contract` done in a SECOND worktree `~/code/llm-inference-engine-api` (another agent had docs/m5-readme in the usual one), 4 commits on 1172a22 (7727068 api.md, a8e5a7f trace writer, 82a12bf bench --trace + GPU test, 7175e48 recorded trace), not pushed. Summary in `branch48_summary.md`. Next web branch: `web/scaffold` (see `web_plan.md`); worth adding `bench --prompts` for readable rain text first.

2026-10-25 (late): #58 merged (main 0d11053). Branch 49 `bench/chat-prompts` (api worktree: 8f0f317, e1ec9e7) and branch 50 `web/scaffold` (new worktree ~/code/llm-inference-engine-web: bbbee34, 08df170, d5d50f6) done locally, not pushed; summary in `branch49_50_summary.md`. Next web branch: `web/prototypes` (rain, tiles, story layout, charts pickers; stop for Joe's choices).

2026-10-25 (late): branch 51 `web/prototypes` done in the web worktree, 5 commits stacked on web/scaffold (66eac99..1faf8ab), not pushed; summary in `branch51_summary.md`. Waiting on Joe's picks for rain, tiles, story layout and charts.

2026-10-25 (night): branch 52 `web/overview` done in the web worktree, 4 commits stacked on web/prototypes (093534d..c24769c), not pushed: full-screen Cascade rain hero (seamless loop), scroll timeline of the build below it. Summary in `branch52_summary.md`. Still waiting on picks for tiles, story layout, charts.

2026-10-25 (night): kernels section plan in `kernels_plan.md` (7 pages, sticky animated scroll-through, timeline with authorship tags, controls in the last step); Joe answered the design questions. Next: branch `web/kernels-data`.

2026-10-26: branches 53 web/kernels-data and 54 web/kernels-template done (stacked on web/overview, unpushed): kernels index + paged attention story. Summary in `branch53_54_summary.md`. Next per kernels_plan.md: add-rmsnorm, rope, swiglu pages.

## Snapshot 2026-10-26 (end of the web overview + first kernel story session)

Read this block first; the dated lines above it are history.

Merged: #59 bench/chat-prompts, #60 web/overview (a merge commit that also brought in branch 50 web/scaffold and branch 51 web/prototypes, hashes preserved; main 9bbdee6).

Done locally in the web worktree `~/code/llm-inference-engine-web`, not pushed, each commit gated:
- Branch 53 `web/kernels-data` (75b8959, fe6e485) and branch 54 `web/kernels-template` (4897392, f9e8353, f724d0d, 2d01c42), stacked on 6ddd70f which is already in main, so a PR of `web/kernels-template` against main shows only these 6 commits (no rebase needed). Summary in `branch53_54_summary.md`.

What the site has now (all in `web/`):
- `/`: intro loader (2.4 s, crypto-style hex line, plays on every full load, hidden with reduced motion or no JS), then the full-screen Cascade token rain (seamless loop) with the title and four numbers unscrambling, and the "built from scratch" timeline (25 entries, 45 PRs, M0 to M5). Details in `branch52_summary.md`.
- `/kernels`: layer map (ten kernels of one layer, share of the decode step from results/decode_step*.md, batch 1/16 toggle with eased bars and NumberFlow), cards for the 7 planned pages.
- `/kernels/paged-attention`: the first kernel story (sticky animated scroll-through in 9 steps, timeline with author tags, profiling tables with commands, testing, code excerpts). Plan for the rest in `kernels_plan.md`.
- All page titles unscramble; new pages open at the top; the prototypes for tiles, story and charts still exist under `/prototypes/*` (story can be deleted once the kernel pages are done).

Joe's decisions this session (also in `web_plan.md` and `kernels_plan.md`): rain = Cascade, full screen, no panel; loader like waterloo-crypto-v01.vercel.app; titles and hero numbers unscramble; story layout = Sticky with animations of the kernel at work; kernel pages = core six + paged KV (no sampling); scroll + a few controls; timeline entries tagged with author; hover polish (1.03x over 320 ms, underline on the GitHub link).

Still waiting on Joe:
- Picks for the tiles and charts prototypes (the charts pick decides how the kernel measurement tables become charts).
- `web/AGENTS.md` (written by `next dev`): commit it or set `agentRules: false`. Still untracked; never commit it without his answer.
- Review of the copy (landing timeline, paged attention steps and timeline).
- If the batch toggle still looks instant on his machine, ask whether the intro loader shows: if it does not, Windows "Animation effects" is off, Chrome reports prefers-reduced-motion, and the site drops movement on purpose.

Next for Claude: per `kernels_plan.md`, branch `web/kernel-rope-swiglu` (RoPE and SwiGLU pages on the same template), then GEMM + CUDA Graphs, then paged KV, then polish (phone figure layout: SVG text is small at 390 px).

## Snapshot 2026-10-26 (later): fused add + RMSNorm page

#61 merged (main c3e86c3). Branch 55 `web/kernel-add-rmsnorm` done in the web worktree from origin/main (abdcb20, 22b485d, ea1907f, 569af6c, 0aef771, unpushed, each commit gated): the second kernel story, `/kernels/add-rmsnorm`, 7 animated steps plus timeline, tables, testing, excerpts. Summary and open review points in `branch55_summary.md`. Still waiting on Joe: everything in the block above (tiles/charts picks, `web/AGENTS.md`, copy review). Next: `web/kernel-rope-swiglu`.

## Snapshot 2026-10-26 (evening): RoPE page

#62 merged (main e379ad1, includes Joe's "color update" 9c5121f). Branch 56 `web/kernel-rope` done in the web worktree from origin/main (561c913, 94d0441, unpushed, each gated): the third kernel story, `/kernels/rope`, 6 animated steps plus timeline, tables, testing, excerpts. Joe asked for the RoPE story, so SwiGLU gets its own branch (`web/kernel-swiglu`) next. Summary and open review points in `branch56_summary.md` (including a factual slip in docs/profiling.md "Fast RoPE" prose). Still waiting on Joe: tiles/charts picks, `web/AGENTS.md`, copy review of all three kernel pages.


## Snapshot 2026-10-26 (night): SwiGLU page

#63 merged (main a19dd6e). Branch 57 `web/kernel-swiglu` done in the web worktree from origin/main (15f32a2, one commit, unpushed, gated): the fourth kernel story, `/kernels/swiglu`, 6 animated steps plus timeline, tables, testing, excerpts. Summary and open review points in `branch57_summary.md`. Still waiting on Joe: tiles/charts picks, `web/AGENTS.md`, copy review of all four kernel pages. Next: `web/kernel-gemm-graphs` per kernels_plan.md.


## Snapshot 2026-10-26 (late night): GEMM page

#64 merged (main 7e8df6b). Branch 58 `web/kernel-gemm` done in the web worktree from origin/main (3ea813d, cb6ddcc, unpushed, each gated): the fifth kernel story, `/kernels/gemm` (cuBLAS, row-major trick, GEMV at the roof, roofline toggle), plus build-time parsing of docs/results.md. Summary and open review points in `branch58_summary.md`. Still waiting on Joe: tiles/charts picks, `web/AGENTS.md`, copy review of all five kernel pages. Next: `web/kernel-cuda-graphs`, then `web/kernel-paged-kv`, then polish.


## Snapshot 2026-10-26 (after midnight): CUDA Graphs page

#65 merged (main 03fefac). Branch 59 `web/kernel-cuda-graphs` done in the web worktree from origin/main (aa94c31, d7a0187, unpushed, each gated): the sixth story, `/kernels/cuda-graphs`, the first two steps drawn from the real Nsight Systems timeline. The trace shows the eager idle time is a ~3 µs gap before every kernel with the CPU 1.7 ms ahead, which contradicts part of the Branch 34 "Reading it" in docs/profiling.md (proposed fix in `branch59_summary.md`). Still waiting on Joe: tiles/charts picks, `web/AGENTS.md`, copy review of all six kernel pages. Next: `web/kernel-paged-kv`, then polish.

## Snapshot 2026-10-26 (later still): Branch 34 reading corrected

#66 merged (main df5324c, CUDA Graphs page). Branch 60 `docs/graphs-gap-reading` done in the Claude worktree `~/code/llm-inference-engine-claude` from origin/main (615dd6f + results.md fix, two commits, unpushed, gated with the web gate in a temporary worktree since it is docs only and the site parses profiling.md): the "Reading it" paragraph of "Decode CUDA Graphs (Branch 34)" now says the idle time is a per-kernel GPU gap (median 3.3 us eager, 0.28 us replayed, computed from the Oct 17 exports `~/code/llm-inference-engine/results/profile/decode_eager.sqlite` and `decode_graphs.sqlite`, the run behind that table) with the CPU 1.1 ms ahead, and why the throughput gain shrinks with the batch (longer steps, ungraphed prefills), not CPU speed. Second commit fixes the same misreading in docs/results.md (line 171) at Joe's request. Still stale there, not touched: "24% idle time and 39 gaps per step against 10% and 15" in the same paragraph no longer matches the profile blocks above it (11.5%, 17). Script used: `~/.cache/llmie-web/gapstats.py <sqlite>...`. Next: `web/kernel-paged-kv`.
Update (same night): Joe asked to update all remaining out-of-date results, one commit per item. Seven more commits on `docs/graphs-gap-reading` (f0cfbd1..12107fd, 9 total, unpushed, each gated alone with `~/.cache/llmie-claude/docgate.sh`, which runs the web gate on the staged diff in a temporary worktree): graph paragraph idle/gaps (11.5% to 0.8%, 17 to 0), its TPOT and bandwidth (8.85 to 7.79 ms, 234 to 266 GB/s), attention share 4.6%, the slow-host sentence dropped, roofline gate/up + down 4,888 vs 4,863 us, the DecodeGraphs Kernels row (per split count, 11 graphs), and the paged runner HF figure re-measured on the GPU (1168/1171, 99.74%, 0.0248, release build, two identical runs). README checked: its numbers match the committed results. docs/profiling.md sections are dated per branch and left as historical.

## Snapshot 2026-10-26 (paged KV page)

#67 merged (main c3b23fb). Branch 61 `web/kernel-paged-kv` done in the web worktree from origin/main (14f603c, 1c6e9e7, unpushed, each gated): build-time replay of the recorded chat trace through a BlockManager model (fails the build if any step's free count differs from the trace) and the seventh story, `/kernels/paged-kv`, with an interactive replay of the run. All seven kernel pages now exist. Summary and open points in `branch61_summary.md`. Still waiting on Joe: tiles/charts picks, `web/AGENTS.md`, copy review of the kernel pages. Next: `web/kernels-polish` (phone figure layout, reduced-motion stills pass, break-ui pass, delete the story prototype).

## Snapshot 2026-10-27 (kernels polish)

#68 merged (main d058be3). Branch 62 `web/kernels-polish` done in the web worktree from origin/main (b6c26c3..49ece36, 6 commits, unpushed, each gated alone): phone step sync, phone nav, story prototype deleted, reduced-motion stills pass (one fix), figure box grows/caps, toggles wrap. Summary, break-ui findings and open points in `branch62_summary.md`. Still waiting on Joe: tiles/charts picks, `web/AGENTS.md`, copy review of the kernel pages, the two proposals in branch62 (phone label scale, toggle arrow keys). Next per web_plan: `web/results-page` or whatever Joe picks after kernels.


## Snapshot 2026-10-27 (web polish)

#69 merged (main 1f5d259). Branch 63 `web/polish` done in the web worktree from origin/main (646e083..6ef3b3c, 7 commits, unpushed, each gated alone): social cards (/og/*.png), layer map bars gray (Joe's request), favicon + 404, paper-theme contrast to AA, skip link + focus ring + radio arrow keys, footer pinned on short pages, empty-results states. Lighthouse not run (npx blocked); CDP a11y pass instead. Animation review table, rain profiling result and open points in `branch63_summary.md`. Next: Joe runs Lighthouse + rain profile; then web/results-page or dashboard-replay.

## Snapshot 2026-10-31 (extra pages, branch 65 sampling bench)

Read this block first. main is b10575c (#96 docs/write-kv-profile merged; #70 to #96 happened without status updates here, incl. web/coming-soon which hid /results and /dashboard). The separate web worktree `~/code/llm-inference-engine-web` no longer exists; all work now happens in `~/code/llm-inference-engine-claude` (it has web/node_modules; docgate.sh now points there).

Joe asked for five more story pages; his decisions are in `kernels_plan.md` ("Extra pages"). Branch order: tools/sample-bench, web/kernel-split-attention, web/kernel-attention-v2, web/layer-map-embedding, web/kernel-sampling, web/dead-ends; stop for review after each.

Done: branch 65 `tools/sample-bench` (289d73a script, cf333ce profiling.md "Sampling" section; unpushed, gated with GPU: debug 586, cpu 202, web gate ok). Finding: temperature-only sampling costs ~425 us per call because `gumbel()` in src/sampling/sample.cu uses double-precision log for all 32,000 tokens (FP64 pipe 84% busy); top-k by binary search ~120 us beats a full CUB sort alone (~240 to 280 us); top-p 0.9 ~330 us. A float/__logf throwaway copy (~/.cache/llmie-claude/sample_throwaway/) gives 65 to 95 us but changes sampled tokens and oddly slows top-k; Joe's call whether to change it.

Note: the Claude worktree's reflog shows 1bb0d82 "Draw the token rain from a shared sprite sheet" was reset off web/rain-sheet (not by this session); left untouched.
2026-10-31 (later): #105 merged (main 19e3d13, sample bench). Branch 66 `web/kernel-split-attention` done in the Claude worktree (b92b464 occupancy profiling section, 8f4bad8 story page, c10d8a2 paged attention trim; unpushed, each gated alone with docgate.sh). New Nsight data: 6 blocks/SM, 156 per wave; waves 0.21/0.41/0.82/1.64 and partial kernel 361/186/107/102 us for 1/2/4/8 splits. Joe's `next dev` on 3000 runs from the Claude worktree. Next: web/kernel-attention-v2.
2026-10-31 (evening): #106 merged (main 2844d25). Branch 67 `web/kernel-attention-v2` done in the Claude worktree (a8aede5 shared-memory profiling section, bfbdfc6 story page, 9a23076 paged attention trim to 4 steps; unpushed, each gated alone). Correction recorded: v1's 2,048 cap is the host `kMaxContext` check (9,344 B at the cap, 19% of 48 KB), not full shared memory; the old Branch 37 sentence is left as history. Shared-memory bytes are computed from launch code; GPU was down (cudaErrorInsufficientDriver), so confirming with ncu `launch__shared_mem_per_block_dynamic` is still open. Next: web/layer-map-embedding.
2026-10-31 (night): #107 merged (main 3f64863). Branch 68 `web/layer-map-embedding` done in the Claude worktree (1f0eb71 OG cards draw → as -> since the embedded JetBrains Mono latin subset lacks it and Satori fetched a font offline; bc2196b embedding + final norm/LM head cards in the layer map; unpushed, each gated alone). A background subagent is polling the GPU to confirm the attention shared-memory bytes with ncu. Next: web/kernel-sampling.
2026-10-31 (late): #108 merged (main 2ae4481). Branch 69 `web/kernel-sampling` done in the Claude worktree (b1e24f5 profiling tables for the Nsight launch and Gumbel variants, ac666cd /kernels/sampling story; unpushed, each gated alone). GPU still unreachable; subagent polling. Next: web/dead-ends (last of the five extra pages).
2026-10-31 (end): #109 merged (main c154271, sampling page). Branch 70 `web/dead-ends` done (a7c4944, unpushed, gated): /kernels/dead-ends with 10 entries, filters, OG card. All five extra pages are built. Open: Nsight confirmation of the attention shared-memory bytes (GPU unreachable from Claude's process all session; subagent polling); Joe's call on float Gumbel noise.
2026-10-31: #110 merged (dead-ends page); all five extra pages merged.

2026-10-31 (issue #75): Branch 71 `web/story-nav` done in the Claude worktree (294e42c, unpushed, gated): prev / all kernels / next buttons at the bottom of every story page and dead-ends, order from kernelCards.

2026-11-01 (issue #76): Branch 72 `web/kv-visualizer` done in the Claude worktree (c9e0878 scripts/kv_demo.py + results/kv_demo.json, engine gate green with GPU 586/202; 7527342 "allocate it yourself" section on /kernels/paged-kv, web gate ok; unpushed). Canvas 2D isometric pool of 64 blocks, TS model of BlockManager + scheduler, paged/contiguous toggle (prompt + 256 reserved first-fit), hover/focus tooltips with tokens and K/V offsets in the 12,915-block pool. Token ids are HF greedy, accepted only when counts and text match `engine generate`. Not yet measured: animation smoothness/frame cost in Joe's GPU Chrome.

## Snapshot 2026-11-01 (issues #91, #92, #95, #97 in progress)

main 6ba8e13 (#112 kv visualizer merged). Joe's design answers: results page (#92) in story style (sticky scroll, morphing figure), interactive hand-built SVG charts; dashboard (#91/#97) "grid + KV pool" (tiles, batch timeline | 2D KV pool | requests/playground, replay controls) with BOTH replay and live connect mode, so server/http (#95) is built now too. Three Claude subagents run in parallel, each in its own worktree, rules in ~/.cache/llmie-claude/subagent_rules.md: Branch 73 `server/http` in ~/code/llm-inference-engine-server (gate ~/.cache/llmie-server/verify.sh), Branch 74 `web/results` in ~/code/llm-inference-engine-claude (gate ~/.cache/llmie-results/verify-web.sh), Branch 75 `web/dashboard` in ~/code/llm-inference-engine-dash (gate ~/.cache/llmie-dash/verify-web.sh, mock server on 8001). Each writes branch7N_summary.md here when done. Still open after they finish: end-to-end check of the dashboard connect mode against the real `engine serve`.
2026-11-01 (merging): Joe asked to merge everything onto main with merge commits (not rebase). #114 web/results and #115 web/dashboard opened with auto-merge (merge method); web/dashboard includes a merge of web/results (57123b0, gated). server/http (Branch 73) still being built by its agent; merge it when it reports, then run the dashboard live check against the real `engine serve`.
2026-11-01 (merging, later): Branch 73 server/http finished (12caf35; Scheduler::cancel is a Part C stub with 11 todo_joe tests). #114 and #115 went BEHIND after Joe's 0fbdbd1, so server/http now merges web/dashboard, web/results and main (1aa8e9a; combined gate GPU up, debug 651, cpu 266, web ok) and #116 carries all three with auto-merge (merge method); #114 and #115 should show merged when it lands. #95 stays open for the HTTPS site to localhost check. Open for Joe (branch73_summary.md): Vercel domain for kDefaultCorsOrigins, Scheduler::cancel, Host header check for DNS rebinding, bench --prompts BOS, startup warmup. Open from branch 75: slower replay speeds, prompt_tokens in the step object, meta.commit in traces, chat highlight.

## Snapshot 2026-11-02 (cancel, Host check, README)

#114, #115, #116 merged. Branch 76 `server/cancel-host` in ~/code/llm-inference-engine-server, 4 local commits, unpushed: Scheduler::cancel implemented by Claude at Joe's request (changelog "Part C, drafted by Claude"), Host header check with --allow-host, shallow-clone trace label fix, README with assets/ screenshots and Vercel steps in web/README.md. Gate: GPU, debug 669, cpu 284, web ok. Real model: an 800-token request disconnected at 0.8 s stopped at 103 steps with all blocks free at once; stop string frees at once; cancelling 3 of 6 leaves the other 3 correct; bad Host gets 403. Gate bug found and fixed: under pipefail, `if cmake ... | grep` let build ERRORS through (the build failed, the if was false, the old binaries got tested and VERIFY OK printed); fixed in every ~/.cache/llmie-*/verify*.sh. Open for Joe: run Vercel steps (#90), give the domain for kDefaultCorsOrigins, test HTTPS to localhost (#95), bench --prompts BOS, startup warmup; dashboard: slower replay speeds, prompt_tokens in the step object (removes gray blocks in live mode), meta.commit in traces, chat highlight.
2026-11-02 (later): #117 server/cancel-host opened with auto-merge (merge method) at Joe's request.
2026-11-02 (later): #117 merged (main 114fd03), site live at https://llm-inference-engine-jz.vercel.app/. Branch 77 `server/vercel-origin` (4d77733, unpushed, gate GPU 669/284): domain in kDefaultCorsOrigins. Chrome 156 headless: deployed dashboard to local engine blocked without the permission, chat streams with loopbackNetwork granted over CDP; prompt itself still for Joe to see. #90 and #95 can close after that.

## Snapshot 2026-11-03 (Part A issues from the outside review)

Joe asked for the four Part A only issues on separate branches, committed, pushed, PRed and merged, with `Co-Authored-By: Claude <noreply@anthropic.com>`, small commits, subagents and worktrees as needed. All merged with merge commits, issues closed: #128 (#119 README attention v2 wording), #130 (#120 prefill TTFT, `results/prefill/`), #131 (#123 QPS sweep, `scripts/load_sweep.sh`, `scripts/load_report.py`, `results/load/`), #132 (#124 vLLM baseline, `scripts/setup_vllm.sh`, `scripts/baseline_vllm.py`, venv `~/.venvs/llmie-vllm`). main 06050f8; its CI was still running at the last check.

Findings: engine prefill is about 6x slower than llama.cpp at 2,048 tokens and level at 128 (cause not profiled; #103). Under load vLLM 0.32.0 clearly beats the engine with the same token ids, arrivals and limit of 16 sequences: goodput 6.1 against 3.2 req/s at TTFT 500 ms and TPOT 50 ms, TTFT p99 at 4 QPS 43 against 1,653 ms. Prefill stalls are the likely cause, not measured on their own (#101).

Lessons: run GPU series under `flock ~/.cache/llmie-bench/gpu.lock`. The first QPS sweep was discarded because 2 of 21 runs took over twice as long as their repeats while a subagent was busy on the machine, so CPU load matters as well as GPU use. CI has no matplotlib and `~/.venvs/llmie` has no pytest: run `python3 -m unittest discover -s tests/python` as well as the venv's python, and guard plot tests. New summaries must stay out of top-level `results/`. Not run: a full `reproduce.sh` end to end with the new sections, and the C++ gate on the Python-only branches. The prebuilt bench engine is `~/.cache/llmie-bench/bin/engine` (2fec1f3). Open: `-dash` and `-server` worktrees are clean and merged; Joe to decide on removing them and the merged remote branches.

Top remaining picks: #94 (Part C, profile first), #101 (Part C, now the likely serving fix), #121 (A then C).

2026-11-04 (issue #101): Branch 82 `sched/chunked-prefill-stub` done in the Claude worktree from origin/main (98b96a2, d7b776c, unpushed): Part C stub `Scheduler::schedule_chunked(int token_budget)`, `PrefillChunk`, `ChunkedStep`, TODO(JOE) spec, 25 todo_joe tests in tests/todo/unit/test_scheduler_chunked.cpp, validated on a throwaway and 14 mutants. Gate CPU only, GPU down. Next after Joe implements: Part B builder for mixed steps, serve_step, sampler, CLI flag. PagedRunner::stage and run_staged reject zero sequences, which is what a chunk-only step gives; DecodeGraphs::covers takes only pure decode. Trailer used: Co-Authored-By Claude, to be confirmed by Joe. Priority order given to Joe: #101, #121, #94, #103, #99, #127, #122, #104, #125, #98, #93, #126, #100, #102, #129.

2026-11-06 (issue #121): Branch 120 `runtime/graph-buckets-stub` in worktree ~/code/llm-inference-engine-buckets (gate ~/.cache/llmie-buckets/verify.sh): Part C stub `decode_graph_buckets(max_batch, steps_per_octave)` in engine_core with TODO(JOE) spec, 18 todo_joe tests in tests/todo/unit/test_graph_buckets.cpp (target todo_unit_tests recreated), validated on a throwaway and 9 mutants (one equivalent). Both commits gated with GPU (debug 701, cpu 313). Pushed, PR #176 opened with auto-merge (merge commit) at Joe's request. Next after Joe implements: Part B wiring (replace graph_buckets in bench_command.cpp and gpu_backend.cpp, --graph-steps), then the Part A 32 to 256 sweep.

2026-11-09 (issue #121): Joe implemented `decode_graph_buckets` on branch `runtime/graph-buckets-impl` in the main checkout (3eaae46). Claude moved the 18 tests to unit_tests and deleted todo_unit_tests (no todo targets remain). Gate ~/.cache/llmie-main/verify.sh. Unpushed. Next: Part B wiring (replace graph_buckets in bench_command.cpp:86 and gpu_backend.cpp:40, add --graph-steps default 1), then the Part A 32 to 256 sweep.

2026-11-09 (issue #103): Branch 128 `kernel/flash-prefill-stub` in worktree ~/code/llm-inference-engine-flash (gate ~/.cache/llmie-flash/verify.sh), e1da5d8, unpushed: Part C stub `flash_attention_prefill(out, qkv, k_cache, v_cache, block_tables [C, max_blocks], chunk_starts [C+1], cached_lens [C], stream)` with TODO(JOE) spec (prefix from paged cache, chunk K/V from qkv, mma tiles + online softmax, head_dim multiple of 16 up to 128, graph capturable), 24 todo_joe tests in tests/todo/gpu/test_flash_prefill.cpp (new target todo_gpu_tests, labels todo_joe;gpu). Validated on a throwaway per-row kernel (~/.cache/llmie-flash/throwaway) and 10 mutants, all killed. Gate GPU up, debug 701, cpu 313. Next after Joe implements: Part B wiring in PagedRunner/build_chunked_batch, then rerun the prefill TTFT section.

2026-11-09 (issues #121, #98): Joe asked to implement both on separate branches, PR and merge. #121: branch `runtime/graph-buckets-wiring` (worktree ~/code/llm-inference-engine-sweep, gate ~/.cache/llmie-sweep/verify.sh), PR #187 with auto-merge (merge commit): `--graph-steps` in bench and serve (Part B), `scripts/batch_sweep.sh`, `scripts/batch_report.py`, `results/batch/`, docs/results.md "Batch size past 16" (graphs 1,424 / 1,949 / 2,773 / 2,990 / 3,146 tok/s at 16-256; attention half the step from 64; GEMMs past the floor at 128; padding 17 to 32 costs ~14%, 2 buckets per octave enough, steps 8 slower unexplained; default left at 1, Joe to decide on 2). #98: branch `kernel/embedding-lookup` (worktree -embed, gate ~/.cache/llmie-embed/verify.sh), PR #188: `fast::embedding` (uint4, Part C written by Claude at Joe's request) in PagedRunner, 18 tests, decode launch 4.5 to 1.5 us, no end-to-end change; it merges runtime/graph-buckets-wiring so it lands after #187. A Playwright headless Chrome (not Claude's) used ~6 cores during the benchmarks.
2026-11-09 (later): #187 and #188 merged. Joe chose --graph-steps 2 as the default: branch `runtime/graph-steps-default` (worktree -sweep), PR #190 with auto-merge (merge commit), gate on the merge with main debug 739, cpu 331.

2026-11-10 (issue #103, flash prefill, and Nov 10 web pages): Joe asked for graph buckets, flash prefill, embedding lookup and the batch sweep on the overview timeline, the kernels stories and Every Byte; then "wire and measure first", then "write tiled kernel, then re measure, but also add honest chapter", subagents on separate worktrees, and "merge the 3 subagent branches onto main, one at a time".
Engine: branch `runtime/flash-prefill-wiring` (worktree ~/code/llm-inference-engine-flashwire, gate ~/.cache/llmie-flashwire/verify.sh, Branch 136), 4 commits, each gated with GPU (debug 765, cpu 331), LOCAL ONLY, not pushed: 544cd6e wiring (PagedBatch chunk_starts/cached_lens, PagedRunner routes chunk rows to flash, `engine bench --prefill-attention paged|flash`), 9cff334 tests moved to gpu_tests (no todo targets remain), 8297921 tiled kernel (Part C written by Claude at Joe's request: one warp = 16 query rows of one head, keys 16 at a time through inline-PTX mma.sync m16n8k16, online softmax per row, no shared memory, template on head_dim; all 24 tests passed first build), e0d087f flash default + results. Measured same session: TTFT at 2,048 tokens paged 1,507.9, first kernel (#185) 1,638.2, tiled 203.1 ms, llama.cpp 231.4; engine ahead at every length. Not done: ncu on the kernel, memcheck, rerun of "Under load" and the stall section, the 8 heads of a kv head still reread K and V, budget 256 alone now costs 25% at 2,048. `~/.cache/llmie-flashwire/engine-v1` is a release binary with the first kernel.
Web, merged with merge commits: #194 web/graph-buckets-sweep (CUDA Graphs steps, TS port of the bucket rule), #195 web/embedding-timeline (layer map card, foundations step, M6 timeline entries, animated scenes buckets/sweep/lookup), #196 web/book-link-hover (dotted hover underline in Every Byte) opened. `web/kernels-nov10` (worktree ~/code/llmie-web-nov10) was a trial merge of the three and is now redundant. Flash chapter: subagent on `web/flash-prefill` (worktree ~/code/llmie-web-flash, stacked on the engine branch), still to add: overview timeline entry for flash (lead), changelog and learning log.
Lessons: never start a gate with `&` inside a Bash call (it kept running and two gates overlapped in one build dir, giving a false failure); a gate takes about 20 minutes with the GPU suite. The session died once mid `git worktree add`: 11 empty object files and a ref to one of them; fix was to move the empty objects and the ref aside and `git worktree prune`, fsck clean after. The main checkout's web/node_modules has no `three`; run `npm ci` in new web worktrees.

2026-11-10 (later): #196 web/book-link-hover merged (main eac5918). Engine branch `runtime/flash-prefill-wiring` pushed at Joe's request as PR #197 (open, CI green, NOT merged; Joe has not asked for the merge): on top of the four commits a merge with main (5ff5ed8, 765 GPU-build tests pass) and 1d900bb, a fallback for GPUs below sm_80 (CI compiles for sm_120, 89 and 75; mma m16n8k16 with BF16 needs sm_80): the same fragments multiplied with warp shuffles and explicit `__fmaf_rn`, forced with `ENGINE_FLASH_EMULATE_MMA` for testing (24 kernel tests pass; without explicit fma the bit-identity test failed, because the compiler contracted rows g and g + 8 differently). Flash chapter done by a subagent on `web/flash-prefill` (worktree ~/code/llmie-web-flash, tip dfe887d, LOCAL, unpushed, stacked on the engine branch as of 5ff5ed8): /kernels/flash-prefill, Every Byte chapter 13 with two 3D exhibits, review, glossary, fixes to GEMM / chunked prefill / paged attention / results / start here claims, plus the lead's overview timeline entry (scene "tiles", prs 184 185 197), changelog and learning log (Branch 140); tip gated VERIFY WEB OK, single commits not gated alone. Next: Joe decides on merging #197, then merge main into web/flash-prefill, gate, PR. Not checked by eye in the chapter: timeline section, phone and reduced-motion panels one by one, exhibit close-up beats, rail drags. Source links for flash_prefill.cu point at blob/main and show the old file until #197 merges.
Lessons: the session ended three times in this turn (twice mid-wait); long foreground waits are fine but commit before them. After a restart the GPU can be down: a gate then silently skips the gpu label (765 becomes 331), so read the first line of the gate log before quoting a test count. `gh pr edit` fails on this repo with a Projects (classic) GraphQL error; use `gh api -X PATCH repos/joezhuo2/LLM-Inference-Engine/pulls/<n> -F body=@file`.

2026-11-10 (end): #197 merged at Joe's request (main 92860ea, merge commit): flash prefill is the default on main. `web/flash-prefill` merged with main (gated VERIFY WEB OK), pushed and opened as a PR; Joe asked for "merge, then chapter PR", so the chapter PR is open and NOT merged. Worktrees left for Joe to decide on: -flashwire, llmie-web-buckets, -embed, -linkhover, -nov10 (redundant trial merge), -flash.

2026-11-10 (end, later): #198 web/flash-prefill merged at Joe's request (merge commit). All of the Nov 10 work is on main: #194, #195, #196, #197, #198. Worktrees -flashwire, llmie-web-buckets, -embed, -linkhover, -nov10 and -flash are all merged or redundant; Joe decides on removing them.
2026-11-10 (cleanup): at Joe's request the six worktrees (-flashwire, llmie-web-buckets, -embed, -linkhover, -nov10, -flash) were removed with `git worktree remove`; all were clean. Local branches kept, including the unmerged, redundant `web/kernels-nov10`. Only the main checkout remains (on kernel/flash-prefill-impl, behind main). `~/.cache/llmie-flashwire/engine-v1` (release binary with the first flash kernel) is kept.

2026-11-10 (book round "idea first", local, unpushed): branch `web/idea-first` in worktree ~/code/llmie-idea, 28 commits on main 1feaba9, tip gated VERIFY WEB OK (single commits not gated alone). Joe's three critiques and five proposals: a `group` field on story steps ("how it got built", "measured"); all 13 chapters reordered idea first with lesson titles; new chapter 13 "how many requests fit" (serving, Part IV: scheduler story, KV visualizer and dashboard replay moved in); FlashAttention prefill moved to Part II (chapter 8) and ends on "your turn" (16 to 128 FLOP per byte loaded against a ridge of 107, calculated, with an open exercise and an estimate); closing chapter 15 "where the time went" (Part V); "beyond this engine" spread and /kernels/beyond; one-hour path (/kernels/short-path, `?path=hour`, 8 chapters, 51 spreads, about 55 minutes; recount with `npm run build && node scripts/short-path.mjs` after chapter changes); links live as soon as a turned leaf lands (waitForCamera waited a second full 1.9 s). Joe's decisions: do not rename "attention v2"/"split attention"; subagents must be Opus. Not checked by eye: light theme beyond the serving lead, most book spreads of the reordered chapters, reduced-motion riffles in path mode, the hydration warning an agent saw on /kernels/rope. Subagent worktrees ~/code/llmie-idea-{serving,flash,e1,e2,e3,closing,beyond} are fully picked and can be removed. Load sweep rerun (branch `bench/load-sweep-flash`, worktree ~/code/llm-inference-engine-loadsweep): runner ~/.cache/llmie-loadsweep/run_all.sh waits for AC power, the GPU and a load average below 1.5 before each run and keeps finished runs in ~/.cache/llmie-loadsweep/out; after it, results.md "Under load" prose and the book's sweep-dependent sentences (serving, chunked prefill stall step, flashSweepsNote, closing chapter) still need a read.

## Snapshot 2026-11-11 (idea first and the flash load sweep, merged)

- Main is at abef434. PR #206 (bench/load-sweep-flash) and PR #207 (web/idea-first) are merged.
- Load sweep rerun at 1feaba9 with flash prefill as the default, engine and vLLM in one boot. Goodput did not move (4.45 to 4.54 against vLLM's 7.49); stalls are about half as long; the traces put the rest of the gap in the decode step at a batch of 16 (11.9 ms against vLLM's 9.2 ms TPOT).
- The machine was about 8% slower after a reboot; never compare engine and vLLM across boots. Runner: ~/.cache/llmie-loadsweep/run_all.sh.
- `web/scripts/sync-data.mjs` parses the trace sentence of "Under load" in docs/results.md by regex; keep its wording.
- Open: decode step at batch 16 against vLLM, K/V shared across 8 query heads, a sweep past 16 sequences under load.
- Not checked by eye: light theme and most spreads of the reordered chapters; the "beyond this engine" spread predates the Part C stubs of #203 to #205 (still true while they are stubs).
- The round's worktrees are removed; their branches remain. Step traces of the sweep: ~/.cache/llmie-loadsweep/traces_2026-11-11.

## Snapshot 2026-11-11 (later: one token end to end, the memory budget)

Branch `web/token-journey` in the worktree `~/code/llm-inference-engine-journey`, from main abef434, local and unpushed, Branch 148 in the learning log. Two new book chapters from an outside review's two requests, both with the full chapter structure (content file, scroll story with 2D figures, "what it is" lead-in, 3D exhibits with a drag rail, review):

- `one-token` ("one token, end to end") is now chapter 1, before foundations. It follows the token "Ott" of the recorded capital answer from text to ID 13476. Host stage times come from the new `scripts/tokenizer_bench.cpp` and its section in `docs/profiling.md` (Tokenizer on the host); GPU stage times from `results/decode_step.md`.
- `memory-budget` ("the memory budget") is chapter 14, the first of Part IV, before serving. Weights, KV pool, kept free and the rest against 8.52 GB; batch times context against the pool; four models in the same memory (TinyLlama measured, Llama 3 8B and Llama 2 7B calculated from the published shapes that moved to `web/src/content/published.ts`).
- Shared 3D helper: `web/src/components/book/chapters/segments.ts` (a to-scale segmented bar with a picker and a readout card, and `joinParts`).
- Not done: neither chapter is on the one-hour path, neither has a sandbox, a prediction or an exercise, and no glossary term was added. Checked in headless Chrome only (light, dark, 390 px for one spread, one real-mouse drag).
- Helpers: engine gate copy `~/.cache/llmie-journey/verify.sh`, registry split script `~/.cache/llmie-journey/registries.py`, screenshots `~/.cache/llmie-web/journey/`.

2026-11-11 (end): #208 merged at Joe's request (merge commit, main d6f7c6c). CI's CUDA compile job failed three times in its apt step: the job container could not resolve `archive.ubuntu.com`, then could not reach the Azure mirror on port 80, while the runner around it could. It now runs the CUDA image itself with `docker run --network host` and the Azure mirror (`.github/workflows/ci.yml`). Auto-merge was set but did not fire with every check green, so the PR was merged with `gh pr merge --merge`. The worktree `~/code/llm-inference-engine-journey` was removed at Joe's request (clean, merged); the local branch `web/token-journey` is kept.

## Snapshot 2026-11-12 (speculative decoding wired, measured, and a chapter)

Branch `sched/speculative-wire` in the worktree `~/code/llm-inference-engine-spec`, stacked on Joe's local branch `sched/speculative-impl` (his three commits: the lookup, the accept count, truncate), local and unpushed, Branch 150 in the learning log. Five commits, each gated.

- 233c78c: Joe's 24 tests moved from `tests/todo/unit/` into `unit_tests`.
- 621ad6e: the wiring, Part C written by Claude at Joe's request (`docs/ownership.md` has the row). `SchedulerConfig::max_draft` and `max_ngram`; `Scheduler::reserve_drafts`; `Step::drafts` and `ChunkedStep::drafts`; `update` takes one token per sampled row. Drafts take only rows no sequence needs (sampled rows never pass `max_batch`), only budget prefill left over, never a preemption, never past `max_new_tokens`. The runner did not change: draft rows are decode rows with their own context length, and a decode step with drafts replays the CUDA Graph of its row count.
- 2209da5: `--speculate N` on `engine bench` and `engine serve`, summary and `/metrics` fields, docs.
- 306d959: the sweep (`scripts/speculative_sweep.sh`, `_report.py`, `_ties.py`, `_example.py`, `scripts/prompts_repeat.json`) and `docs/results.md`, "Speculative decoding". One request at a time, up to 8 drafts: repeat prompts 7.90 to 4.12 ms per token (1.92x), chat prompts 7.71 to 6.01 ms (1.28x).
- b680ca2: the book chapter `speculative-decoding` (chapter 14, end of Part III), four 3D exhibits, three glossary terms, the "beyond" page reworded, the dashboard's step tokens keyed by row.

Things to know:

- The output is not always token for token the plain output. 4 of 10 prompts differ, each first at a token whose two best BF16 logits are 0 or 1 BF16 steps apart (checked against HuggingFace by `scripts/speculative_ties.py`). The cause is the row count of the step, the same as a change of batch size; the GPU tests compare up to ties. The chapter and `docs/results.md` say so.
- The Python scripts that need transformers run with `~/code/llm-inference-engine/.venv/bin/python`. `bench` counts BOS in the prompt tokens; `apply_chat_template` does not add it.
- A step's trace lists a sequence once per token it wrote. `StepTrace` has `drafted` and `accepted`.
- Once prefix caching (#99) lands, `BlockManager::truncate` must lower block counts through the same path as `free`, not call `free_block` directly.

Not done: no measurement between 2 and 15 running sequences or under load; greedy only in the sweep; no adaptive draft length; no draft model; `engine generate` has no flag (it does not use the scheduler). The chapter has no sandbox, prediction or exercise and is not on the one-hour path. Web checked in headless Chrome only (dark, light for two spreads, 390 px for two spreads, one real-mouse drag); motion timing was not measured.

Helpers: engine gate `~/.cache/llmie-spec/verify.sh`, web gate `~/.cache/llmie-spec/verify-web.sh`, screenshots `~/.cache/llmie-spec/shots/`, the near-tie check of one prompt `~/.cache/llmie-spec/tie/`.

## Snapshot 2026-11-12 (later: the "not done" list of speculative decoding, done)

Same branch and worktree (`sched/speculative-wire`, `~/code/llm-inference-engine-spec`), nothing pushed. Commits after the first snapshot, each gated:

- 44e7f39: `SchedulerConfig::adaptive_draft` and `--speculate-adaptive` on bench and serve (halve the limit after a rejection, double after a full accept). Gated without the GPU, which was down.
- 28140d6: kernel cards numbered by list position (00 bottom to 19 top).
- 0eb169d: the chapter's sandbox (`speculative-decoding/sandbox.tsx`, `lookup.ts`), a prediction in the last step, the open exercise "find where guessing stops paying", a workbench page in the book. Motion measured over CDP (column 0.7 s, prediction 0.5 s).
- 19e069b: `engine generate --speculate N [--speculate-adaptive] [--draft-model DIR]`; a draft model (`include/engine/runtime/draft_model.h`, `Scheduler::set_draft_source`, `--draft-model` on bench and generate, not on serve). Full gate with the GPU: debug 812 of 812, cpu 374 of 374.
- Then two commits (see `git log`): the extra sweep with its results and `docs/results.md` tables, and the site text that follows from them (last step of the chapter, the Beyond page, `more` in `web/src/content/kernels/speculative-decoding.ts`, which reads tables 4 to 7 of the section and throws when a claim stops holding).

Draft model: `~/models/stories110m` (nickypro/tinyllama-110M, MIT, TinyStories, same 32,000 vocabulary, converted to BF16 safetensors; `~/models/stories110m-src` is the download; `models/stories110m` in the worktree points at it). The loader refuses tied embeddings, so the file carries `lm_head.weight` as a copy and its config says untied.

What the sweep found (`docs/results.md`, "Speculative decoding"): the fixed limit falls from 3.04x with one repeat request to 1.15x with 16 and loses on chat from 8 requests on; the adaptive limit never loses and helps under load at every rate; sampling keeps the gain on chat; the draft model makes decoding slower (0.80x with 2 guesses).

Open:

- One sweep run (12 repeat requests, `--speculate 8`, round 3) spun on the CPU for 81 minutes with the GPU idle and was killed. The same command then ended 60 times out of 60 under gdb (`~/.cache/llmie-spec/hang/try.sh`). No stack was taken (ptrace_scope 1). The journal showed "Time jumped backwards" lines around it, and WSL restarted by itself later in the sweep. `run_batched` (`src/runtime/bench.cpp`) reads `arrival(submitted)` past the end if a request is ever lost, which would spin just like this; not shown to be the cause.
- `--draft-model` is not on `engine serve`; the draft model was not measured with sampling, several requests or load; the keep-with-probability rule of the paper is not implemented.
- The chapter is not on the one-hour path. The new site text was built and checked in headless Chrome only.

Helpers: `~/.cache/llmie-spec/static.mjs` (static server for `web/out` on 4317), `cdp-motion.mjs` (samples a value per frame after a trigger), `verify.sh` and `verify-web.sh` (the gates).

## Snapshot 2026-11-14 (tensor parallelism: the layout of one rank, finished and measured)

Branch `loader/tensor-parallel-wire` (Branch 151, worktree `~/code/llm-inference-engine-tp`), stacked on Joe's `loader/tensor-parallel-impl` (his `plan_shard_layout`, #202). Local only, not pushed. Four commits on top of his:

- 51fb62c: the rejections carry the messages of `plan_weight_layout`, the unused data offset is gone from the helpers, `total_bytes` is the end of the last region; the 15 tests moved to `tests/unit/test_tensor_parallel.cpp`. Full gate with the GPU: debug 828 of 828, cpu 389 of 389.
- 02e2917: `WeightUpload.AShardUploadsThroughTheSameCopies` (GPU).
- 587904e: `scripts/shard_load_bench.cu`, `docs/results.md` "Tensor parallelism: the weights of one rank", `results/tensor_parallel/shard_load.md`.
- b678815: the Beyond page and spread (`web/src/content/beyond.ts` reads the new table and throws when its claims stop holding).

Later the same day, three more commits:

- fdeb8ca: `upload_weights` packs the copies of one tensor into one staging chunk when their destinations follow each other (no strided `CopyOp`; the copy list is unchanged). Full gate with the GPU: debug 828 of 828, cpu 389 of 389. The first gate run failed once on `Splits/PagedSplitTest.LargeScoresDoNotOverflow/splits16` with `cudaErrorInvalidValue` from `cudaStreamCreate` (`tests/support/device.h:12`); the test passed 5 times out of 5 alone and in two full gates after, and does not touch the upload.
- 101ab18: the bench runs one layout per process and the results section is rewritten around the new numbers.
- 46e937d: the Beyond text follows.

What the measurement found: a rank of 2 is 1,174.2 MiB (56% of the model), a rank of 4 is 712.2 MiB (34%), because the embedding and the LM head stay whole in every rank. With one upload call per copy a rank loaded in 4.5 to 5.0 s against 0.22 s for the full model (90,269 copies in place of 201, about 50 us each); packed, a rank of 2 loads in 139 ms and a rank of 4 in 88 ms against 228 ms. Packing across tensors too made the full model 10% slower (227 against 205 ms, A/B in one session), so a tensor starts a new chunk.

Open:

- From about the eleventh `upload_weights` call in one process, some calls take 130 to 180 ms more inside the CUDA calls (the host copies keep their time). Not explained; every call allocates and frees two 64 MiB pinned buffers, which is the first thing to look at. A real load does one call per rank. `~/.cache/llmie-tp/ab/` has the A/B programs (`ab.cu`, `host.cu`).
- Planning a rank costs 34 ms against 0.2 (90,269 copies with a name and a shape each).
- Everything after the layout, each its own branch (see the spec text in the stub commit 789f5b1): a config for a shard, a runner and a KV cache per rank, the all-reduce, which rank embeds and samples, a flag on generate and bench, and the logits of the sharded forward against the unsharded one.
- The book spread was checked in headless Chrome only (light theme, 1600 by 1000).

Helpers: `~/.cache/llmie-tp/verify.sh` and `verify-web.sh` (the gates), `shard_load_bench` (the built bench), `bench_run1.md` to `bench_run3.md`.

## Snapshot 2026-11-14 (tensor parallelism: a forward pass on the shards, built, tested and measured)

Branch `runtime/tensor-parallel-forward` (Branch 152, worktree `~/code/llm-inference-engine-tp`), on origin/main b6f2480. Local only, not pushed. An earlier session had written the code uncommitted and never built it; this one built it, reviewed it, tested it and measured it. Five commits, each through the full gate with the GPU:

- b6be02d: `shard_config` and `ModelConfig::q_dim()`, two unit tests; the three whole tensors of `plan_shard_layout` held by value, which ends three GCC `-Wdangling-reference` warnings in the cpu preset. Gate: debug 817 of 817, cpu 391 of 391.
- 1f5fbba: `all_reduce_add` (`src/kernels/all_reduce.cu`) and `tests/gpu/test_all_reduce.cpp`, bit for bit against a host sum. Gate: debug 819, cpu 391.
- f8e3526: `load_shard_weights`, `ShardedRunner` and `sharded_layer`, `generate` for a `ShardedRunner`, `tests/gpu/test_sharded_runner.cpp` (1, 2 and 4 ranks against `ModelRunner`, rejections). Gate: debug 826, cpu 391.
- 284c886: `generate --tensor-parallel N`, rejected with `--speculate` before anything loads; `tests/gpu/test_generate_command.cpp` runs the built `engine` (new: `ENGINE_BINARY` and `add_dependencies(gpu_tests engine)`). Gate: debug 828, cpu 391.
- 321ebdb: `scripts/sharded_forward_bench.cu`, `docs/results.md` "Tensor parallelism: a forward pass on the shards", `results/tensor_parallel/sharded_forward.md`. Gate: debug 828, cpu 391.

What review found in the inherited code: the shapes, the layout and the two reductions per layer were right; one rank gives the logits of `ModelRunner` bit for bit. Fixed: the `--speculate` rejection ran after the tokenizer loaded (moved to the start of `run`); an unused include. Not changed: rank 0 alone embeds and makes the logits, yet every rank still holds the embedding and the LM head.

Measured (release, RTX 5060 Laptop GPU, commit 284c886, three runs): largest logit difference against the whole model 0 for one rank, 0.75 for 2 and 0.64 for 4 over three prompts and 64 decode steps each; greedy tokens 192 of 192 for every rank count; device memory of all ranks 2,222, 2,474 and 2,978 MiB against 2,222 for `ModelRunner`; ms per decode step 8.34, 11.21 and 17.89 against 8.27 (run medians within 0.5 ms). The ranks run one after another on one GPU, so this is a check, not a speedup. The GPU test allows 1.0 and sees 0, 0.25 and 0.64.

Open:

- The Beyond page (`web/src/content/beyond.ts`, line 78) still says no forward pass runs on the shares; web/ was not touched on this branch.
- `all_reduce_add` and `ShardedRunner` are Part B drafts for Joe to read.
- Not wired: `bench --tensor-parallel`, `serve`, sampling with a temperature through the sharded runner (only greedy is tested), dropping the embedding and the LM head from ranks other than 0, and anything between two devices.

Helpers: `~/.cache/llmie-tp/verify.sh` (the gate), `gate_fwd_1.log` to `gate_fwd_6.log`, `sharded_forward_bench` (the built bench), `fwd_run1.md` to `fwd_run3.md`, `final/code.tar` (the code as finished before it was split into commits).

## Snapshot 2026-11-15 (tensor parallelism: late uploads explained, a chapter, the timeline and Beyond)

Branch `runtime/tensor-parallel-forward` now also carries, cherry-picked on top of f21833b, the work of two subagents and the web follow-up. Local only, not pushed.

- Late upload calls (from `loader/upload-late-calls`, worktree `~/code/llm-inference-engine-tpup`, Branch 154, docs only): the cause is the GPU lowering its clocks (P5) when a process mostly waits on `cudaMallocHost` and `cudaFreeHost` (about 265 ms per call) for 6 to 10 s; H2D falls from 14.5 to 3.7 GB/s. No engine change. `docs/results.md` "Late uploads in one process: the GPU lowers its clocks". Side finding, not changed: the time `upload_weights` reports starts after the pinned staging is allocated, so the published load times leave out about 265 ms per call. Programs and logs in `~/.cache/llmie-tpup`.
- The chapter `tensor-parallelism` (from `web/tensor-parallel-chapter-b153`, worktree `~/code/llm-inference-engine-tpweb`, Branch 153): chapter 15, after speculative decoding; scroll page, every byte spreads, sandbox, review, exercise, five glossary terms. Its forward pass numbers read the new results table (`shardedForward()` in `web/src/content/kernels/tensor-parallelism.ts`, throws when the claims stop holding).
- The main timeline (`web/src/content/build-log.ts`) has speculative decoding (#210, #211), the layout of one rank (#212) and the forward pass with the upload finding (PR #213, pushed 2026-11-15). Beyond says the split runs on one GPU.

Gates: the six engine commits each passed the full gate with the GPU; the three chapter commits each passed the web gate in their own worktree; the tip passed the web gate after the merge. The cherry-picked commits were not gated one by one here.

Open:

- Not looked at in the chapter: close-up camera views, phone width, light theme for spreads 3 to 7, the review and exercise pages, motion timing, a settled 3D view at deviceScaleFactor 2.
- The staging allocation left out of the reported upload time; whether native Linux lowers the clocks the same way.
- A stray worktree `~/code/llm-inference-engine-beyond` holds the branch name `web/tensor-parallel-chapter` with broken metadata; not touched.
- Everything listed as not wired in the snapshot above.

## Snapshot 2026-11-16 (results refresh and site audit fixes)

Branch `results/refresh-2026-11-16`, worktree `~/code/llm-inference-engine-refresh`, from main 78d9f2f, nothing pushed. Commits, each with its changelog entry:

- 05c3749: `make_results.py` adds "(CUDA Graphs)" to the graph profile headings, so `docs/results.md` has no duplicate section ids.
- bcf4cf8, 98bf71e, eaddcb7: site errors from the audit: duplicate React keys in the foundations figure; `/kernels` ordered and numbered by `bookOrder` (01 to 19, beyond 20, dead ends 21); the overview counts the weeks from the timeline.
- c81fcd0: `scripts/reproduce.sh` minus load, vLLM and on-chip (driver `~/.cache/llmie-refresh/run.sh`, which also drops the `load_report.py` call so the 2026-11-11 load results keep their commit, and re-records the chat trace). Measured at eaddcb7: graphs batch 1 144.9 tok/s (302 GB/s, 93%), batch 16 1738.5 (12.0x); prefill 2,048 tokens 164.3 ms against llama.cpp 186.0. llama.cpp and HF moved too (driver 591.84, was 617.42); the DRAM copy test still reads 323 GB/s. Hand text of results.md, README and docs/api.md rewritten to the new numbers.
- e873777: step-history.json regenerated, dashboard label "max batch 16, 8 reached", prefill charts kept to one session (llama.cpp row added to the 2026-11-10 kernel table), captions median of 3.
- a19a859: stub exercises for Scheduler::cancel, decode_graph_buckets, flash_attention_prefill, prompt lookup, plan_shard_layout.

Not done: the results page still lacks the batch sweep past 16, the prefill curve, speculative decoding and tensor parallelism; no graphs profile at batch 16; prefix caching exercise waits for Joe's implementation; the exercise commands at the five new start commits were not run; the engine gate (verify.sh) was not run (no engine code changed besides `scripts/make_results.py`, whose unit tests pass). `next build` printed Next.js 16.4.3's security upgrade recommendation.

## Snapshot 2026-11-17 (Part C stubs for #126, #104 and #94; ten glossary terms)

Branch 161 `kernel/fp8-batch16-stubs` (worktree ~/code/llm-inference-engine-fp8, gate ~/.cache/llmie-fp8/verify.sh), four commits, each gated with the GPU available:
- `DType::F8E4M3` (Part A).
- #126: `write_kv_fp8` and `paged_attention_decode_fp8` (`src/kernels/fp8_kv.cu`), 33 todo_joe tests. One FP32 scale for the keys and one for the values; the byte is what `__nv_cvt_float_to_fp8(x / scale, __NV_SATFINITE, __NV_E4M3)` gives.
- #104: `gemm_fp8` (`src/kernels/gemm_fp8.cu`), 29 todo_joe tests. FP8 weights with a scale per output row, BF16 activations, no tensor cores required.
- #94: `paged_attention_decode_grouped` (`src/kernels/paged_attention_grouped.cu`), 28 todo_joe tests: the v2 tests with head dims that are multiples of 16.

The tests were checked against throwaway implementations (in ~/.cache/llmie-fp8/throwaway, never committed) and mutants of them: 8 for the cache (7 caught), 5 for the product, 1 for grouped attention. The one that passed multiplies by 1 / scale in place of dividing; with BF16 inputs the bytes came out the same for every scale tried, so the spec only defines the division. Branch 160 `web/glossary-terms`: floor, knee, shard, oracle, free list, SLO, SSE, safetensors, pinned memory, causal mask.

Not done: no quantizer, no wiring, no accuracy or speed numbers (each spec lists them under What is not here); the PTX and cuBLASLt remarks in the gemm_fp8 spec come from the manuals, nothing was run; the hover cards of the new terms were not looked at in a browser.


## Snapshot 2026-11-18 (markdown audit)

Branch `docs/md-audit` (worktree ~/code/llm-inference-engine-mdaudit). Brought the markdown files up to the code on main 78780b2: README (what is built since the MVP, what is stubbed next, `/every-byte` and `/exercises`, SentencePiece), `reproduce.md` (the flags `generate`, `bench` and `serve` have now, vLLM setup, everything `reproduce.sh` runs and its skip flags), `ownership.md` (the planned table became what landed and who wrote it, from the changelog tags), `web/README.md`, and this folder's `README.md` and `working_rules.md` (tracked since c7c6633, per-branch worktrees, root paths).

Not touched: the plans, `review_notes.md`, `technical_notes.md`, the branch summaries and the older entries here still name `docs/results.md` and the like; they are records of their day. The "about 10 minutes" of a full `reproduce.sh` run in `reproduce.md` and `results.md` predates the load, vLLM, prefill and on-chip parts and was not timed again. Joe's branch `kv/prefix-cache-impl` is in the main checkout with prefix caching in progress.


## Snapshot 2026-11-19 (Every Byte for beginners: audit, fixes, new pages, new kernels index)

Branch 162 `web/every-byte-audit` (worktree ~/code/llm-inference-engine-ebaudit), web and docs only, gated at the tip, not pushed. Joe asked for an audit of Every Byte as a tool for a beginner (`docs/claude/every_byte_audit.md`), then for everything under "needs fixing" and "good to have", a book icon in the top bar, an ideas-only toggle, and his prototype `Documents/gpu-animation` as the new `/kernels` index. Fourteen Claude subagents built it in their own worktrees (`~/code/llmie-eb-*`); the lead cherry-picked each commit and added the changelog and learning-log lines. Only the tip and a few points on the way were gated, not every commit alone.

What is in it:
- Top bar: a book icon left of GitHub with a themed hover text; a click sweeps the desk colour out from the icon and hands over to the cover opening on "start here".
- Book: an ideas-only toggle in the action bar (`?view=ideas`, skips "how it got built", marks those steps as deep dives), the spread in the URL (`?at=`), the last spread saved and offered on the cover, the tab title follows the chapter.
- Content: the attention primer moved to chapter 1; the nine "needs fixing" items; prose numbers rounded in 19 chapters with `web/src/lib/round.ts` (exact values stay in captions); "on a bigger model" steps for Llama 3 8B on an H100 from `web/src/content/scale.ts` in one-token, foundations, gemm, paged-kv, paged-attention, serving and where-the-time-went, and a sentence in add-rmsnorm and cuda-graphs; sandbox controls mirrored on their readout spreads (`kernels/mirror.tsx`).
- New: chapter 20, quantization, calculated only because the FP8 kernels are stubs; three NumPy exercises (decode step, CPU bandwidth, Gumbel-max); a glossary page and glossary spreads; search on the kernels page; "where this lives in other engines" (vLLM v0.34.0, llama.cpp v1.0.0, every cell opened at the tag) on `/kernels/beyond`, on each chapter page and in the book.
- `/kernels`: Joe's scroll-assembled machine ported into `web/src/components/kernels/machine.ts` and `atlas.tsx`, inked from the site's tokens in both themes, stories from the site's data (22), the old layer map and kernel cards removed. Ported from the prototype as it stood at 23:44 on 2026-11-18; later edits there are not in.

Generated files: after a chapter's text changes, rebuild and run `node scripts/short-path.mjs` and `node scripts/search-index.mjs` in `web/`.

Not done or not right yet:
- At 390x844 the sandbox spreads of sampling (draw), chunked prefill (predict) and paged attention (step, check) still scroll inside the page; the mirrors added height. Needs a layout decision.
- The quantization chapter's prose is not rounded. The book has no search. The NumPy bandwidth exercise and the engines map notes state a few facts from general knowledge (listed in the agents' reports under `~/.cache/llmie-web/agents/audit-*`).
- RoPE's 3D exhibit says "fast kernel, one token 2.5 µs" where the prose and caption say 6.5 µs (two data columns); it was there before this round.
- Not looked at by eye by the lead: glossary spreads, the quantization chapter, most rounded spreads, dark-theme book spreads. Nothing was checked in a real browser with a GPU: all checks ran in headless Chrome with software WebGL.
- `next build` and `next dev` stop now and then with the Next.js 16.4.3 security notice and pass on the next run; the fix is the upgrade to 16.4.6.

## Snapshot 2026-11-21: kv/prefix-cache-impl (Branch 164)

Joe wrote prefix caching on `BlockManager` (issue #99) on `kv/prefix-cache-impl`. Claude's review found two bugs (the room check in `allocate_tokens` compared against the matched blocks instead of the blocks to take; `publish` refused fewer tokens than the sequence length); Joe fixed both in c932364. Then Claude merged `origin/main` into the branch, removed the second `BlockManager::truncate` that main had in `src/sched/speculative.cpp` (the branch defines it in `block_manager.cpp`; the two linked twice), moved the tests to `tests/unit/test_prefix_cache.cpp`, removed `todo_unit_tests`, and updated the changelog, learning log, `README.md` and `ownership.md`.

Open:
- `truncate` to a length inside a published block leaves the block published, and the next `append_slot` writes into it. Nothing calls `publish` yet, so nothing breaks today; the scheduler branch must either never publish past what a rollback can reach or unpublish on truncate. No test covers it.
- The scheduler side (admission through `can_allocate_tokens` and `allocate_tokens`, prefill from the returned count, `publish` after a step) is not started. The site still says prefix caching is not implemented in the engine, which stays true until then.

## Snapshot 2026-11-21: prefix caching wired

Branch `kv/prefix-cache-impl` (Branch 164), in the main checkout at Joe's request, nothing pushed. Claude wired Joe's `BlockManager` prefix cache into the engine (the scheduler and `truncate` are Part C written by Claude at Joe's request, the rest Part A). Commits, each with its changelog and learning-log lines:

- 94816d5: `BlockManager::truncate` to a length inside a published block takes that block out of the prefix map, and inside a block another sequence holds it throws and changes nothing; two tests in `tests/unit/test_prefix_cache.cpp` fail without it.
- 83fe8f5: with `SchedulerConfig::prefix_cache` (off in the library, so existing callers and tests are unchanged) admission goes through `can_allocate_tokens` and `allocate_tokens`, a prefill step starts at the cached count (`Step::cached`, `PrefillChunk::first`; plain, flash and chunked prefill), only uncached rows count against `max_prefill_tokens`, and `update` publishes every token whose keys and values the finished step wrote (all but the last sampled token, after the draft rollback), only when the step completed a prefill or filled a block; `prefix_counts()`. CPU tests with a fake model that checks every key each row reads; GPU tests: reused keys and values bit-identical to recomputed ones, greedy outputs equal up to a 3-ulp near tie.
- 10f68f8: on by default in `serve` and `bench`, `--no-prefix-cache`; `/metrics` `tokens.prefill_total`, `cached_total`, `prefix_hit_rate`; bench summary `prefix_cache`, `prefill_tokens`, `cached_tokens`, `prefix_hit_rate`.
- 0bb158f: `bench --shared-prefix N`.
- 23cce91: `scripts/prefix_cache_sweep.sh` and `scripts/prefix_cache_report.py`.
- The commit with this snapshot: `results.md` "Prefix caching" (measured at 23cce91), `results/prefix/`, the chat trace re-recorded with the cache on, README, architecture, ownership and api text.

Rules worth keeping: a block is published only after the step that wrote it finished and only up to the tokens whose keys and values are written, so a speculative rollback (which only reaches rows of the current step) never touches a published block; a sequence writes only into its last, partial block, which is never published or shared; `truncate` is the guard if either ever changes.

Gates: 94816d5 with the GPU suite (870 and 420 tests). The GPU dropped during the gate of 83fe8f5 (that run passed tests 1 to 828 of 886, the new GPU tests among them, then every test failed with the device gone), so 83fe8f5 to 23cce91 were gated without it (429 to 432 tests); the GPU came back and the commit with this snapshot passed the full suite with the gpu label.

Open:
- `web/` is not updated: the site still says prefix caching is not wired in. `web/scripts/kv-replay.mjs` models no sharing; the new chat trace passes its free-block check only because its 5 reused blocks belonged to requests that had finished, and a trace where two live requests share blocks would fail it. The block ids it draws also differ from the engine's now, since freed published blocks stay cached instead of going blank.
- Greedy outputs with the cache on and off agree only up to near ties (52 of 58 identical in the tests), the same as chunked prefill; bit-identical outputs would need GEMMs whose rows do not depend on how many rows a step holds.
- At a 1,024-token prefix the cold first request measured about 25 ms faster with the cache on than off although it does the same work; not explained.
- No per-request cached count in `/v1/steps` or in the chat completion's `usage`; no copy-on-write (n > 1 sampling); the sweep has no eviction and no HTTP.
- 94816d5's subject is 77 characters, over the 72 of `working_rules.md`.

## Snapshot 2026-11-22: prefix caching on the site

Branch `kv/prefix-cache-impl` (Branch 164), main checkout, web and docs only, nothing pushed. Claude added prefix caching to the site as chapter 19, after chunked prefill (Part IV, many requests), and fixed every place that said it was not implemented. Seventeen commits, 57a1bcc to this one; each passed the web gate on the working tree at its time (other uncommitted work set aside with `git stash` where it could matter), none was rebuilt alone in a detached worktree. A `git pull` started a rebase in this checkout at 21:01 on 2026-11-21 (not Claude's); it was aborted and nothing was lost.

Done:
- Data: `web/scripts/prefix-runs.mjs` (tests `prefix-runs.test.mjs`) reads `results/prefix/*_summary.csv` and the request CSVs into `src/data/prefix.json` with the medians of `scripts/prefix_cache_report.py`; `sync-data.mjs` also takes the same-output counts (52 of 58, 3 ulps, 22 layers) and the 2,048-token prefill budget from the `results.md` text. `content/kernels/prefix-caching.ts` checks the `results.md` table against `results/prefix/` and throws when they disagree or a claim stops holding (a hit lowers the later TTFT and raises the all-at-once tokens per second at every length, the cold first request is faster with the cache on, the sandbox arithmetic equals the cached tokens of every run).
- `/kernels/prefix-caching`: the idea, eight steps with their own figures, a prediction, the DOM sandbox (`share.ts`, tests `prefix-share.test.mjs`), excerpts of `match_blocks`, `allocate_tokens` and the publish rule, a timeline from the stub (#203), review, six glossary terms, an engines map row (vLLM `KVCacheManager.get_computed_blocks`, llama.cpp `pre_decode`, read at the tags), two exercises (the stub at 703bac4, an open one off a block edge).
- `/every-byte/prefix-caching`: lead-in with a 3D exhibit, a spread per step (3D pool and measured-bar exhibits, flat figures for the rest), a 3D sandbox spread with four rails (shared start, requests, pool, what happens) on a TypeScript port of the block manager (`pool.ts`, tests `prefix-pool.test.mjs`), the DOM sandbox as the workbench, review and exercises.
- Registries: `bookOrder`, `kernelStories`, `bookChapters`, `story-view.tsx`, reviews, glossary, engines map, kernels atlas, machine stage test, main timeline (Nov 21, scene "prefix"), exercises and specs, search index and one-hour path counts.
- Fixed: Beyond (intro, topic "prefix caching, past whole blocks", figure, card, description, atlas line), the serving admission excerpt (it broke the static build after 83fe8f5), the admission glossary term, the KV replay copy (paged KV chapter, review, serving workbench), the dashboard label.
- Every Byte: the contents takes two spreads (Parts I to III, then IV, V and the back of the book; rows 100 units with 50-unit titles, were 52 and 26); on phones the bar hides its caption and beat dots so the contents and other buttons fit.
- Text fit measured over CDP (canvas `fillText` hooked for text off its canvas, overlapping or shrunk by a card; DOM scroll size against client size; SVG text against its viewBox), dark and light, 1440 and 390 px, on all chapter spreads, both contents spreads, the touched paged KV, serving and Beyond spreads, nine scroll pages, both sandboxes at their extremes. Checkers in `~/.cache/llmie-main/` (`fitcheck.mjs`, `canvas-hook.js`, `fitall.sh`, `fitsum.py`).

Decided and left: `web/scripts/kv-replay.mjs` and the KV visualizer still model the block manager without sharing. The trace has no prompt tokens and no per-request cached counts, so the replay cannot know which blocks a request shared; it passes its free-block check because cached blocks count as free, a trace where two live requests share blocks would fail it, and its block ids are not the engine's. Modelling it needs cached counts or prompt tokens in the trace.

Open:
- No PR for the implementation yet: the timeline entry and the stub exercise have none, and the exercise diffs c932364 against the stub. Add the PR when it exists.
- Left as found: book titles that `fitFont` shrinks (this chapter's now 81% or more; Beyond's "speculative decoding with a draft model" 73%), paged KV 3D cards that `createCard` shrinks (down to 75%), two overlapping labels in the serving visualizer, the dashboard tiles that wrap and clip at 390 px, the timeline's "rank of 2, one call per copy" label truncated at 390 px, and the engines map's chunked-prefill row naming `update_slots` for a line inside `pre_decode` at llama.cpp v1.0.0.
- Not checked in a real browser with a GPU; motion and the 3D sandbox drags were checked in headless Chrome with software WebGL only.

## Snapshot, 2026-12-16: a second model, Qwen2.5-1.5B (#127, worktree `llm-inference-engine-qwen`)

Landed through #236, opened and merged by Claude at Joe's request.

- The engine runs Qwen2.5-1.5B-Instruct: `qwen2` config, fused QKV bias, tied embeddings, byte-level BPE from `tokenizer.json`, ChatML. Llama-3.2-1B would still need `rope_scaling`.
- The attention scores stay in FP32 in naive, v2, split and flash (Part C edit by Claude at Joe's request, only those lines). The reference is HF `sdpa`. Goldens made before this must be regenerated with `scripts/dump_reference.py`; `scripts/tokenizer_golden.py` has more cases too.
- v1 (`paged_attention.cu`, not called by the engine) still rounds its scores; its HF test allows 1 element in 10,000 outside the value-scale bound. The specs of the grouped and FP8 stubs now ask for FP32 scores.
- Numbers: `results.md`, "A second model: Qwen2.5-1.5B", raw files in `results/qwen/`. Engine only, no vLLM, SGLang, llama.cpp or HF run on Qwen. The TinyLlama tables elsewhere were not measured again; a before and after run in the same session shows no change.
- Site: timeline M8 with a score rounding figure, a results step, a dead end (also in the book's errata), and small text fixes in the one-token, flash prefill, attention v2 and Beyond texts. The book still follows TinyLlama.
- Gate: one run of commit 5620b4a failed once with `cudaErrorInvalidValue` from `cudaStreamCreate` in a SwiGLU test, the WSL failure seen before; it passed on the rerun and 60 repeats.

Open:
- Joe has not read the Part B code (`broadcast_row`, the `gemm` bias, the runner calls) line by line.
- One end token per model, the 2,048-token served context, and tensor parallelism refusing tied embeddings.

## Snapshot, 2026-12-18: what a token costs (#239) and server hardening (#234)

#240 (timeline M8 folded into M7), #241 (#239, worktree `llm-inference-engine-m7`) and the pull request of this snapshot (#234, worktree `llm-inference-engine-hardening`), all opened and merged by Claude at Joe's request. Each adds its entry to the timeline's M7. #232 (LoRA) is skipped for now, Joe's decision.

- `docs/comparison.md` was measured again for all three systems at commit 1a7968b, with a 15 ms target per token and test 8, ShareGPT chat traffic. At 90% of requests inside the target the engine holds 1 request per second, vLLM and SGLang 10, the highest rate tried: $0.083 against $0.010 per million output tokens at $0.10 per GPU hour. The two GPU and electricity prices are inputs of `scripts/compare.py report`.
- `engine serve`: a non-streaming client that leaves frees its request, `--max-queue` (256) refuses with 429 and `Retry-After`, `/metrics` speaks Prometheus when asked through `Accept`. `scripts/soak.py` ran 49,600 chat requests over 3 h 42 min with no failure and no leak (`results.md`, "Hours of chat traffic").
- WSL can run `CLOCK_MONOTONIC` at the wrong speed: 8.3% fast on 2026-12-17, normal after a WSL restart. `scripts/compare.py` and `scripts/soak.py` read `CLOCK_MONOTONIC_RAW`.
- Measure on an idle laptop: other CPU work takes power from the GPU (59 W down to 35 to 40 W) and can double the time per token. `nvidia-smi -lms` returns wrong power readings on this driver; single calls are right.

Open:
- `engine bench` and the other scripts still use the adjustable clock, and older results were not checked for the wrong speed (both done on 2026-12-21, below).
- The engine's step time at large batches is what costs the most on chat traffic; the grouped attention kernel (#94) was the next lever (done on 2026-12-21, below).
- vLLM and SGLang were not pushed past 10 requests per second, and the soak did not run on either.

## Snapshot, 2026-12-21: grouped decode attention (#94, worktree `llm-inference-engine-grouped`)

PR #256, branch `kernels/paged-attention-grouped`: Joe's `paged-attention-grouped-impl` rebased onto `main` by hand (a `-X theirs` rebase silently dropped main's changes and was redone), then Claude's commits on top. Pushed, opened and merged by Claude at Joe's request.

- Joe's kernel `paged_attention_decode_grouped` passes its 28 tests (moved out of todo) and compute-sanitizer memcheck. Part B: `PagedRunner::attention_plan` runs it when the decode contexts add up to at least 12 times the longest (`use_grouped_attention`, `kGroupedAttentionRatio`); `DecodeGraphs` keys graphs by (bucket, splits, grouped).
- The grouped kernel and v2 add in a different order, so a step can change a logit by rounding depending on which kernel the batch shape picks: under forced preemption 14 of 16 greedy outputs stay exact, the 2 others diverge at near ties (within 2 BF16 steps). The serve tests compare up to a tie and `kMinIdenticalSampled` is 8 (was 10).
- Numbers: `profiling.md` "Grouped decode attention (Branch 168)", `results.md` "Batch size past 16" (re-measured with main and the branch run in turn), `performance.md` "Step by step" (12 rows), `docs/comparison.md` and the measured blocks of `results.md` measured again at the branch commit.
- Clock: the engine, the script benchmarks and the Python baselines time with `CLOCK_MONOTONIC_RAW` (`engine::Clock`). `results.md`, "The clock under older results", lists how fast the old clock ran per session. systemd-timesyncd is now disabled in this WSL install and the kernel tick was reset to 10,000; right after the reset the tick once read 9,583 for a moment with no known cause, so check `python3 scripts/clock_rate.py` before a run.
- A run is only good on an idle laptop: on 2026-12-21 a whole session was thrown away because Rust builds on the Windows side ran beside it (batch 1 between 88 and 124 tokens/s). The CPU boost was off for the vLLM and SGLang comparison of that morning and on for the sweeps and the headline run of the evening. The GPU's enforced power limit also moves (about 48 W for the first minute of a load, then 59 to 60 W; the evening before it was higher), so profile two builds in pairs and check that kernels they share take the same time.
- Site: new chapter `grouped-attention` (story, book chapter with 3D models, review, exercise), timeline M7 entry, and the where-the-time-went, results, cuda-graphs, split-attention and attention texts no longer call attention the part with room.

Open:
- The kernel is instruction bound (13% of DRAM peak at 64 rows): the spec's tensor-core path (`mma.sync`) is not built.
- Below about 39 rows its grid does not fill the GPU, below 12 rows it loses to v2, and a skewed batch keeps v2; splitting the context across blocks would cover both.
- The GEMMs are 76% of a 64-row step and near the weight-read floor: FP8 weights (#104) is the next lever for the step; host overhead (#122) next for TPOT.
- Joe has not read the Part B wiring line by line; his `docs/learning/` note for the kernel is not written.
- Qwen2.5 was not benchmarked end to end with the grouped kernel (only its shape in the micro-benchmark).

## Snapshot, 2026-12-21: GGUF loader (#243) and the V4.1 baseline script (#255), worktree `llm-inference-engine-gguf`

PR #257, branch `loader/gguf`, opened and merged by Claude at Joe's request.

- #243 is done for text: `GgufModel`, `parse_deepseek_config`, `Tokenizer(const GgufModel&)`, `ChatTemplate::deepseek41`. Checked against the real 304 GB file: 1,043 tensors against llama.cpp's gguf-py (type, shape, file, offset, size, first 16 bytes), 5,042 tokenizer cases against DeepSeek's `tokenizer.json`, 128 prompts against the file's own template. The 64 of those prompts that ask for a reply were also compared once with DeepSeek's `encoding.py`, with no difference.
- The GGUF marks `<｜System｜>`, `<｜User｜>` and `<｜Assistant｜>` as control tokens and Hugging Face does not, so the engine's `decode` drops them and Hugging Face's prints them. Encoding is the same.
- `compress_ratios` has 43 entries for 40 layers; the last 3 belong to the draft layers and are dropped.
- No command loads a GGUF yet: `engine generate` and `engine serve` still take a safetensors directory. The runner is #253.

Open:
- #255 ran on 2026-12-22, see the last snapshot.
- Tools, images and reasoning text of earlier turns are not in the prompt format.

## Snapshot, 2026-12-21: OLMoE without its kernels (#233), worktree `llm-inference-engine-olmoe`

PR #258, branch `model/olmoe`, opened and merged by Claude at Joe's request. Joe chose to write the three kernels himself; everything around them is in.

- A BF16 GGUF runs like a model directory. TinyLlama's GGUF and its safetensors file give identical bytes on the GPU, which is the check #243 still lacked.
- `route_topk`, `gather_rows` and `combine_experts` are stubs. The todo tests and `engine generate` and `serve` were run once with a throwaway implementation kept outside the repo: 36 of 36 pass, and nine deliberate mistakes in it each fail at least one test.
- The whole-model tests use `models/tiny-olmoe` (random weights). Its logits are sensitive to rounding: against Hugging Face the worst prompt is 3.6% off and 95% of the top tokens agree, so its limits are looser than TinyLlama's. With fixed routing the paged and contiguous runners agree within the normal limit, so the rest is near-ties in the router.

Open:
- Joe's three kernels, then the todo tests move to `tests/gpu/`.
- The real OLMoE needs 13.8 GB in BF16 and cannot run on the laptop before the quantized GEMM kernels (#244).
- No speed, accuracy or llama.cpp comparison for OLMoE yet, and one GEMM per expert has not been measured.

## Snapshot, 2026-12-22: V4.1 baseline measured (#255), worktree `llm-inference-engine-v41`

PR #259, branch `bench/llamacpp-v41`, opened and merged by Claude at Joe's request. llama.cpp gives sensible text on the 304 GB file at about 1 token per second; numbers and settings in `baselines.md`.

- `--moe-cache-fit` gives up on an 8 GB GPU and falls back to 0.08 tokens/s without failing. Pass the cache size by hand.
- WSL's page cache can grow to 24 GB, so the run needs a memory cap (`systemd-run`, in `reproduce.md`). Pages that an earlier run left cached do not count towards the next run's cap.
- Greedy tokens repeat with the same settings and change with the batch size or cache size.

Open:
- Each number is one run. The settings table compares single runs of one prompt.

## Snapshot, 2026-12-22: the missing stubs, worktree `llm-inference-engine-stubs`

One branch and PR per issue, opened and merged by Claude at Joe's request: #125 (PR #260), #244 (#261), #122 (#262), #247 (#263), #248 (#264) and #252 (branch `sched/expert-passes`). Every open issue that Joe writes now has a stub with its spec, and todo tests. None of the bodies is written and the issues stay open.

- Host-only stubs have their own target, `todo_unit_tests` (`tests/todo/unit/`), which also builds without CUDA.
- Every todo test was run against a throwaway implementation kept outside the repo and against deliberate mistakes in it.
- The V4.1 file stores the `ffn_down_exps` of one layer in Q4_K, which #244 does not mention. `gemm_quant` covers it.
- The interfaces of #247, #248 and #252 were designed without a runner to call them and may change with #253.

Open:
- The flags, measurements and wiring that follow each stub are listed at the end of its spec.

## Snapshot, 2026-12-23: layer references from llama.cpp (#246), worktree `llm-inference-engine-layers`

Branch `tests/llamacpp-layers`, opened and merged by Claude at Joe's request.

- `scripts/llamacpp_layers.py` saves any named tensor of every layer from llama.cpp (b13591), on the CPU unless `--gpu` is given. The names are llama.cpp's own graph names, without the layer number.
- `llama_batch_ext_add_token` leaves the position unset. Without `llama_batch_ext_set_pos` every layer is wrong and nothing fails.
- V4.1 Flash needs `--gpu`: with no GPU layer llama.cpp reads the whole file first, and with `use_extra_bufts` on it tries to copy 145 GB of weights into memory. The layers of the prompt `arithmetic` are in `~/.cache/llmie-golden/v41/layers.safetensors`, and their next token is the one the baseline saved.
- `tests/data/tiny-v41.gguf` covers what the real file has: both compress ratios, an index source without its own KV, the candidate blocks, two Engram layers and an IQ4_NL table. Its other weights are BF16 and F32, so it does not test the K-quants. Eleven settings were changed one at a time and each one changed the layers, starting at the first layer that uses it.

Open:
- CI has no GPU, so it checks the tiny model's config, shapes, embeddings and logits, not the engine's layers. The runner (#253) has to add that comparison as a GPU test.

## Snapshot 2026-12-25 (FP8 KV cache, #126)

- Branch 179 `kernels/fp8-kv-cache`, on top of Joe's `fp8_kv-impl`: Joe's two FP8 kernels, the cache dtype and runner wiring, `--kv-dtype fp8` (off by default), `results.md` "FP8 KV cache", the quantization chapter and a timeline entry with no PR number yet.
- Result: twice the blocks, slower attention (1.3 to 1.7 times v2 from 8 rows up) and slower prefill, which runs one row per token through the decode kernel. TinyLlama never fills the BF16 pool, so BF16 stays the default and the full benchmark set was not rerun.
- Left if a model needs the room: an FP8 reader for `flash_attention_prefill` and a grouped FP8 kernel, both Part C.

## Snapshot 2026-12-25 (the timeline is one engine)

- Branch 180 `web/engine-timeline`: the timeline Joe designed in the premium-feel folder replaces the separate figures, with the FP8 cache (#268) added as its newest step. Joe asked Claude to open and merge this pull request, which is an exception to the usual rule.
- Shadows are drawn in every second frame. Reduced motion draws one frame per step, so it draws them every time; otherwise three.js keeps the old positions of the instanced parts on screen.
- Speed on the laptop's integrated GPU at 1440 by 900: about 120 frames per second at rest and 81 while scrolling, against 34 to 110 and 43 before the tuning. Screenshots of all 55 stops in both themes match the untuned page apart from single edge pixels.

## Snapshot 2026-12-26 (timeline dates, quick load check, X-ray)

- #279 (PR 280): M7 runs to Dec 25 and the V4.1 entries say on hold. Joe still plans to do V4.1 for fun, just not soon. The issue stays open until #104 lands: then its entry, closing M7, and M8 starting with #275.
- #274 (PR 281): `scripts/load_check.py`, and vLLM's limit of 10 requests/s in `docs/comparison.md`.
- #270 (PR 282): the 3D X-ray on `/dashboard` and `serve --layer-times`. Part 3 (attention heatmaps) was skipped by Joe. A new nsys run needs `scripts/profile.sh nsys layers ...` and `scripts/layer_times.py`, both in `profiling.md`.
- The README picture `assets/dashboard-replay.png` still shows the charts view.
- Joe asked Claude to open and merge these three pull requests, an exception to the usual rule.

## Snapshot 2026-12-27 (FP8 weights, #104)

- Joe wrote `gemm_fp8`. Claude moved its tests, wrote the quantizer (`src/runtime/quantize.cpp`), the `--weight-dtype fp8` flag, the measurements and the site. PR 283, branch `kernels/fp8-weights`, worktree `llm-inference-engine-fp8w`. Joe asked Claude to open and merge it.
- FP8 weights are off by default. They help one decode row only (7.21 to 5.09 ms per token). The batch kernel does about 0.7 TFLOP/s, so prompts and batches from 2 rows are much slower. `profiling.md`, "FP8 weights", lists what holds it back, for Joe to fix if he wants to.
- After a faster batch kernel: run `scripts/gemm_fp8_bench.cu` and `engine bench` again, then replace the tables in `results.md`, "FP8 weights". The site reads them at build time, and its text says that BF16 wins from batch 1 with 128-token prompts.
- The timeline's last M7 entry is this one (#279). M8 starts with #275, whose entry goes up when it is done.
