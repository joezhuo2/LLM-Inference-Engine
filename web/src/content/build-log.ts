import { measured as tableValue } from "@/content/kernels/types";
import { cellNumber, embeddingLaunch, environment, graphRule, hardware, medianOf, modelShape, profilingTable, timelineScenes } from "@/lib/data";
import { more as specMore, spec, specFmt } from "./kernels/speculative-decoding";
import { shardedForward } from "./kernels/tensor-parallelism";
import { pcFmt, prefix } from "./kernels/prefix-caching";
import { cell, compare, insideTarget, prefillMs } from "./compare";

export type Bar = { label: string; value: number; highlight?: boolean };

export type Metric =
  | { kind: "value"; value: string; label: string }
  | { kind: "bars"; label: string; unit: string; digits: number; bars: Bar[] };

export type Entry = {
  date: string;
  prs: number[];
  branch: string;
  title: string;
  text: string;
  metric?: Metric;
};

export type Milestone = { id: string; name: string; dates: string; goal: string; entries: Entry[] };

export const repoUrl = "https://github.com/joezhuo2/LLM-Inference-Engine";

function measured(system: string, batch: number) {
  return medianOf(system, batch, "output_throughput") ?? 0;
}

function largestGap(system: string) {
  return tableValue("under-load", { system, QPS: "4" }, "largest gap ms", 1, "results");
}

function goodputAt(system: string, qps: string) {
  return tableValue("under-load", { system, QPS: qps }, "goodput req/s", 0, "results");
}

const sweep = "batch-size-past-16";

const secondModel = "a-second-model-qwen2-5-1-5b";
const fp8Match = (cache: string) => tableValue("fp8-kv-cache", { model: "TinyLlama 1.1B", cache }, "argmax match %", 0, "results");
const fp8Run = (run: string, cache: string) => tableValue("fp8-kv-cache", { run }, cache, 2, "results");
const fp8Blocks = (cache: string) => fp8Run("KV blocks in the pool", cache);
const fp8WeightRun = (run: string) => {
  const of = (weights: string) => tableValue("fp8-weights", { run }, weights, 2, "results");
  return { bf16: of("BF16"), fp8: of("FP8") };
};
export const fp8WeightScene = { token: fp8WeightRun("ms per token, max batch 1"), many: fp8WeightRun("tokens/s, max batch 64") };
export const fp8Scene = { bf16: fp8Run("tokens/s, max batch 16", "BF16"), fp8: fp8Run("tokens/s, max batch 16", "FP8") };
const qwenTokens = (batch: string) => tableValue(secondModel, { "max batch": batch }, "graphs tokens/s", 0, "results");
const qwenNoise = (column: string) => tableValue(secondModel, { model: "Qwen2.5-1.5B" }, column, 4, "results");
const qwenMatch = qwenNoise("argmax match %");

const soak = (column: string) => tableValue("hours-of-chat-traffic", {}, column, 0, "results");
const soakMemory = (column: string) => tableValue("hours-of-chat-traffic", { "": "server memory (MiB)" }, column, 1, "results");

const chat = { engine: insideTarget("engine"), vllm: insideTarget("vllm"), sglang: insideTarget("sglang") };
const chatRates = Object.keys(compare?.t8.engine ?? {});
export const costScene = {
  rates: chatRates.map(Number),
  target: 100 * (compare?.slo.target_attainment ?? 0),
  ttftMs: compare?.slo.ttft_ms ?? 0,
  tpotMs: compare?.slo.tpot_ms ?? 0,
  gpuHour: (compare?.price.gpu_hour_usd ?? 0).toFixed(2),
  systems: ([["engine", "engine"], ["vllm", "vLLM"], ["sglang", "SGLang"]] as const).map(([id, label]) => ({
    id,
    label,
    own: id === "engine",
    best: chat[id].rate,
    mtokPerHour: (chat[id].tokens * 3600) / 1e6,
    points: chatRates.map((rate) => ({ rate: Number(rate), pct: cell(compare?.t8[id][rate].attainment, 100) ?? 0 })),
  })),
};
const perSecond = (rate: number) => `${rate} request${rate === 1 ? "" : "s"} per second`;

function sweepTokens(maxBatch: string) {
  return tableValue(sweep, { "max batch": maxBatch }, "v2 tokens/s", 4, "results");
}

const groupedAt = (maxBatch: string) => ({ tokens: tableValue(sweep, { "max batch": maxBatch }, "grouped tokens/s", 4, "results"), v2Us: tableValue(sweep, { "max batch": maxBatch }, "v2 attention µs", 5, "results"), groupedUs: tableValue(sweep, { "max batch": maxBatch }, "grouped attention µs", 5, "results"), v2Share: tableValue(sweep, { "max batch": maxBatch }, "v2 share", 5, "results"), groupedShare: tableValue(sweep, { "max batch": maxBatch }, "grouped share", 5, "results"), gemmPct: Math.round((100 * tableValue(sweep, { "max batch": maxBatch }, "GEMMs µs", 1, "results")) / tableValue(sweep, { "max batch": maxBatch }, "busy µs", 1, "results")) });

function padding(steps: string, column: string) {
  return tableValue(sweep, { "graph steps": steps }, column, 2, "results");
}

function graphBuckets(maxBatch: number, steps: number) {
  const sizes: number[] = [];
  for (let lo = 1; lo < maxBatch; lo *= 2) for (let b = lo; b < Math.min(2 * lo, maxBatch); b += Math.max(1, lo / steps)) sizes.push(b);
  return [...sizes, maxBatch];
}

const whole = (n: number) => n.toLocaleString("en-US");
const sweepBatches = profilingTable(sweep, 4, "results").rows.map((r) => r[0]);
const sweepGain = sweepBatches.map((b, i) => (i ? sweepTokens(b) / sweepTokens(sweepBatches[i - 1]) : 0));
const knee = sweepBatches.slice(1, -1).reduce((best, b) => (sweepGain[sweepBatches.indexOf(b)] - sweepGain[sweepBatches.indexOf(b) + 1] > sweepGain[sweepBatches.indexOf(best)] - sweepGain[sweepBatches.indexOf(best) + 1] ? b : best));
const afterKnee = sweepBatches.slice(sweepBatches.indexOf(knee) + 1);
const bucketColumn = profilingTable(sweep, 2, "results").header.find((h) => h.startsWith("bucket for")) ?? "";
const paddedRows = cellNumber(bucketColumn.replace("bucket for", ""));
const graphSteps = profilingTable(sweep, 2, "results").rows.map((r) => r[0]);
const defaultSteps = 2;
const bucket = (steps: string) => padding(steps, bucketColumn);
const padded = { coarse: padding("1", "TPOT p50 (ms)"), fine: padding(String(defaultSteps), "TPOT p50 (ms)") };
const ladderMax = bucket("1");

function ladder(steps: number) {
  const sizes = graphBuckets(ladderMax, steps);
  const size = bucket(String(steps));
  if (paddedRows === undefined || sizes.find((b) => b >= paddedRows) !== size) throw new Error(`results.md Batch size past 16: the padding table puts ${paddedRows} rows in the graph for ${size} at ${steps} graph steps, the bucket rule does not`);
  return { steps, sizes, size, ms: padding(String(steps), "TPOT p50 (ms)") };
}

export const bucketScene = { rows: paddedRows ?? 0, maxBatch: ladderMax, ladders: [ladder(1), ladder(defaultSteps)], costPct: (100 * (padded.coarse - padded.fine)) / padded.fine };

const profiledBatches = profilingTable(sweep, 5, "results").rows.map((r) => r[0]);

export const sweepScene = { knee, points: sweepBatches.map((b) => ({ batch: b, tokens: sweepTokens(b), share: profiledBatches.includes(b) ? tableValue(sweep, { "max batch": b }, "v2 share", 5, "results") : undefined })), gains: sweepBatches.map((_, i) => sweepGain[i]), toKnee: sweepTokens(knee) / sweepTokens(sweepBatches[0]) };

const wide = String(knee);
const grouped = groupedAt(wide);
const shape = modelShape();
const groupSize = shape.heads / shape.kv_heads;
const groupedRows = graphRule().grouped_ratio;

const facts = timelineScenes();
export const soakScene = { sent: facts.soak.sent, finished: facts.soak.finished, quit: facts.soak.quit, rejected: facts.soak.rejected, failed: facts.soak.failed, blocksLeft: facts.soak.blocks_left, maxQueue: facts.soak.max_queue, rss: facts.soak.rss, bursts: facts.soak.bursts, burst: facts.soak.burst, length: `${facts.soak.hours} h ${facts.soak.minutes} min` };
export const groupedScene = { groupSize, kvHeads: shape.kv_heads, tile: facts.grouped_tile, rows: wide, v2Us: grouped.v2Us, groupedUs: grouped.groupedUs, v2Share: grouped.v2Share, groupedShare: grouped.groupedShare };
export const mappedScene = { gb: facts.v41.gb, files: facts.v41.files, vramGb: hardware().vram_gb };
export const expertsScene = { experts: facts.olmoe.experts, perToken: facts.olmoe.per_token };
export const streamedScene = { experts: facts.v41.experts, perToken: facts.v41.per_token, gb: facts.v41.gb, cacheMib: facts.v41.cache_mib, without: facts.v41.tokens_per_s.without, cached: facts.v41.tokens_per_s.cached, readGib: facts.v41.reply.read_gib, replyTokens: facts.v41.reply.tokens };
export const layersScene = { layers: shape.layers, firstPct: 100 * facts.layer_checks.first_limit, pct: 100 * facts.layer_checks.limit, tinyKb: facts.layer_checks.tiny_kb, gb: facts.v41.gb };

export const lookup = embeddingLaunch();

const longPrompt = "2,048";

function prefillPath(path: string) {
  return tableValue("flashattention-prefill-kernels", { "prefill attention": path }, longPrompt, 0, "results");
}

export const tilesScene = { prompt: longPrompt, paged: prefillPath("paged decode kernels"), first: prefillPath("flash, first kernel"), tiled: prefillPath("flash, tiled kernel"), llama: prefillPath("llama.cpp -ub 512") };

const shards = "tensor-parallelism-the-weights-of-one-rank";

function shardValue(layout: string, column: string, table = 0) {
  return tableValue(shards, { layout }, column, table, "results");
}

const shareOf = (layout: string) => Math.round((100 * shardValue(layout, "MiB on the device")) / shardValue("full model", "MiB on the device"));
const forward = shardedForward();

export const rankScene = { n: 2, pct: shareOf("rank 0 of 2") };
const unpackedColumn = profilingTable(shards, 1, "results").header[1];

export const milestones: Milestone[] = [
  {
    id: "M0",
    name: "practice",
    dates: "Sep 24 to Oct 3",
    goal: "Learn the GPU before writing the engine.",
    entries: [
      {
        date: "Sep 30",
        prs: [2],
        branch: "exercises",
        title: "Measure the hardware first",
        text: "A bandwidth benchmark sets the number every later kernel is judged against: how fast this laptop GPU can read its own memory.",
        metric: { kind: "value", value: "323.6 GB/s", label: "measured DRAM bandwidth, RTX 5060 laptop" },
      },
      {
        date: "Oct 1",
        prs: [3],
        branch: "practice/reduction",
        title: "Three ways to sum a vector",
        text: "The same reduction with global atomics, then shared memory, then warp shuffles: the building block of RMSNorm and softmax later on.",
      },
      {
        date: "Oct 3",
        prs: [4, 5],
        branch: "practice/tinyllama",
        title: "TinyLlama in Python, by hand",
        text: "The whole model written out in PyTorch without the transformers library, then a KV cache and a generation loop checked against Hugging Face. The C++ engine is built to match it.",
      },
    ],
  },
  {
    id: "M1",
    name: "foundations",
    dates: "Oct 4 to Oct 9",
    goal: "Get the weights onto the GPU, bit for bit.",
    entries: [
      {
        date: "Oct 4",
        prs: [6, 7],
        branch: "build/m1-scaffolding",
        title: "Scaffolding and core types",
        text: "CMake presets, a subcommand CLI and CI, then the types everything else stands on: DType, Tensor, DeviceBuffer, pinned host buffers and error-checking macros.",
      },
      {
        date: "Oct 5",
        prs: [8],
        branch: "kernel/cublas-gemm",
        title: "BF16 matrix multiply",
        text: "cuBLAS is column-major and the model is row-major, so the engine asks it for the transposed product instead of copying anything.",
      },
      {
        date: "Oct 9",
        prs: [10, 12, 14],
        branch: "loader/safetensors-parser",
        title: "Loading 2.2 GB without a library",
        text: "Memory-map the safetensors file, parse its JSON header, and upload through two pinned buffers so reading the next chunk overlaps copying the last one.",
        metric: { kind: "value", value: "0.26 s", label: "to put 2.20 GB of weights on the GPU" },
      },
      {
        date: "Oct 9",
        prs: [15],
        branch: "tools/checksum",
        title: "Prove the weights arrived intact",
        text: "Checksum every tensor on the device and compare with the same checksum computed by PyTorch.",
        metric: { kind: "value", value: "201 / 201", label: "tensors identical to PyTorch" },
      },
    ],
  },
  {
    id: "M2",
    name: "a correct naive engine",
    dates: "Oct 9 to Oct 10",
    goal: "Generate the same text as Hugging Face, with simple kernels.",
    entries: [
      {
        date: "Oct 9",
        prs: [19],
        branch: "tokenizer/sentencepiece",
        title: "Tokenizer and chat template",
        text: "SentencePiece and TinyLlama's chat template, checked token for token against the Hugging Face tokenizer.",
      },
      {
        date: "Oct 9",
        prs: [20, 21],
        branch: "kernel/naive-oracles",
        title: "One plain kernel per operation",
        text: "Embedding, RMSNorm, RoPE, SwiGLU, residual add and causal grouped-query attention, the attention checked against Hugging Face on all 22 layers. Slow on purpose: every fast kernel later must match them.",
      },
      {
        date: "Oct 9",
        prs: [22],
        branch: "model/forward",
        title: "First text out of the engine",
        text: "The forward pass, greedy decoding and engine generate, held to Hugging Face's logits on 20 reference prompts.",
      },
      {
        date: "Oct 10",
        prs: [23],
        branch: "sampling/temperature",
        title: "Sampling",
        text: "Temperature sampling with the Gumbel-max trick and Philox random numbers, so a seed reproduces a run exactly.",
      },
    ],
  },
  {
    id: "M3",
    name: "paged KV cache and batching",
    dates: "Oct 10 to Oct 15",
    goal: "Serve many requests at once without wasting memory.",
    entries: [
      {
        date: "Oct 11",
        prs: [24, 25, 29],
        branch: "kv/block-manager",
        title: "KV cache in fixed-size blocks",
        text: "Like pages of virtual memory: a block manager hands out blocks from one pool on the GPU, so a request only holds the memory its tokens use.",
      },
      {
        date: "Oct 13",
        prs: [26, 31, 32],
        branch: "kernel/paged-attention-impl",
        title: "Paged attention",
        text: "Writing each new key and value into its request's block, and a decode attention kernel that follows a block table to find them wherever they sit in the pool.",
      },
      {
        date: "Oct 14",
        prs: [28, 33],
        branch: "sched/scheduler-impl",
        title: "Continuous batching",
        text: "Requests join and leave the batch at every step instead of waiting for the slowest one; when the cache runs out, the newest request is preempted and recomputed later.",
      },
      {
        date: "Oct 15",
        prs: [34],
        branch: "model/paged-runner",
        title: "Everything wired together",
        text: "16 concurrent requests produce the same text as 16 runs on their own, including with forced preemptions.",
        metric: { kind: "value", value: "16 / 16", label: "concurrent requests identical to their solo runs" },
      },
      {
        date: "Oct 15",
        prs: [36, 38],
        branch: "tools/baselines",
        title: "Benchmark and a baseline",
        text: "A workload of 32 requests of 64 prompt and 64 output tokens, run by the engine and by Hugging Face transformers on the same GPU. These are the first results, with the naive kernels still in the forward pass.",
        metric: {
          kind: "bars",
          label: "measured output tokens per second, commit d5debf7, Oct 15: engine median of 3 runs, HF one run",
          unit: "tok/s",
          digits: 0,
          bars: [
            { label: "engine, batch 1", value: 107.6 },
            { label: "HF, batch 16", value: 427.6 },
            { label: "engine, batch 16", value: 1014.2, highlight: true },
          ],
        },
      },
    ],
  },
  {
    id: "M4",
    name: "fast",
    dates: "Oct 15 to Oct 25",
    goal: "Close the gap to the memory bandwidth roof.",
    entries: [
      {
        date: "Oct 15",
        prs: [37],
        branch: "tools/profiling",
        title: "Profile before optimizing",
        text: "NVTX ranges and Nsight Systems on one decode step. Even the naive kernels read the weights at 61 to 72% of peak; the rest goes to idle gaps between hundreds of small launches.",
        metric: { kind: "value", value: "267", label: "kernel launches per decode step" },
      },
      {
        date: "Oct 16",
        prs: [39, 40, 42, 46],
        branch: "runtime/wire-fast-kernels",
        title: "Fused and vectorized kernels",
        text: "Residual add fused into RMSNorm, RoPE and SwiGLU rewritten with 16-byte loads, each tested against its naive oracle before it replaced it.",
        metric: {
          kind: "bars",
          label: "kernel launches per decode step",
          unit: "",
          digits: 0,
          bars: [
            { label: "naive", value: 267 },
            { label: "fused", value: 224, highlight: true },
          ],
        },
      },
      {
        date: "Oct 17",
        prs: [44],
        branch: "runtime/cuda-graphs-impl",
        title: "CUDA Graphs",
        text: "The whole decode step is captured once per batch size and replayed with a single launch, so the GPU stops waiting on the CPU. Time per token at batch 1 went from 9.49 to 8.51 ms (measured on commit 6b170a5, Oct 17, before the faster attention and norm kernels below).",
        metric: {
          kind: "bars",
          label: "GPU idle during a decode step",
          unit: "%",
          digits: 1,
          bars: [
            { label: "eager", value: 11.3 },
            { label: "graphs", value: 0.9, highlight: true },
          ],
        },
      },
      {
        date: "Oct 20",
        prs: [45, 47, 48],
        branch: "kernel/paged-attention-v2-impl",
        title: "Attention with an online softmax",
        text: "One pass over the keys with a running maximum: scores no longer sit in shared memory, so contexts are no longer capped, and the values are summed by every thread instead of a few.",
        metric: {
          kind: "bars",
          label: "attention time per decode step",
          unit: "µs",
          digits: 0,
          bars: [
            { label: "v1", value: 883 },
            { label: "v2", value: 272, highlight: true },
          ],
        },
      },
      {
        date: "Oct 20",
        prs: [49],
        branch: "kernel/add-rmsnorm-tune",
        title: "Tuning the fused norm",
        text: "128-bit loads and the row kept in registers between the sum of squares and the scaling.",
        metric: {
          kind: "bars",
          label: "add + RMSNorm time per decode step",
          unit: "µs",
          digits: 0,
          bars: [
            { label: "fused", value: 177 },
            { label: "tuned", value: 73, highlight: true },
          ],
        },
      },
      {
        date: "Oct 23",
        prs: [50, 51, 52, 53],
        branch: "runtime/graphs-split-attention",
        title: "Splitting one long context",
        text: "At batch 1 each attention head walked its whole context in one thread block. Now a long context is cut across blocks and the partial softmaxes are merged, with one CUDA graph per split count.",
        metric: {
          kind: "bars",
          label: "ms per token at a 1,984-token prompt, batch 1, graphs",
          unit: "ms",
          digits: 1,
          bars: [
            { label: "v2", value: 14.0 },
            { label: "split", value: 9.1, highlight: true },
          ],
        },
      },
    ],
  },
  {
    id: "M5",
    name: "shipped",
    dates: "Oct 25",
    goal: "Measure it against the tools people actually use.",
    entries: [
      {
        date: "Oct 25",
        prs: [54],
        branch: "tools/llamacpp-baseline",
        title: "Against llama.cpp",
        text: "llama.cpp built from source for the same GPU, on BF16 GGUF weights and the same workload. The engine is ahead at every batch size.",
        metric: {
          kind: "bars",
          label: `measured output tokens per second at batch 16, current results: commit ${environment.commit}, ${String(environment.date).slice(0, 10)}, ${environment.workload}`,
          unit: "tok/s",
          digits: 0,
          bars: [
            { label: "HuggingFace", value: measured("hf", 16) },
            { label: "llama.cpp", value: measured("llamacpp", 16) },
            { label: "engine + graphs", value: measured("engine_graphs", 16), highlight: true },
          ],
        },
      },
      {
        date: "Oct 25",
        prs: [55],
        branch: "tools/roofline",
        title: "How close to the hardware",
        text: "A roofline from the measured peaks (323.6 GB/s, 34.5 TFLOP/s). At batch 1 the matrix-vector products run at 91 to 102% of the bandwidth roof; at batch 16 attention is what is left.",
        metric: { kind: "value", value: "82%", label: "of the bandwidth roof for a whole batch-1 step, measured Oct 25 (results commit b4b79bc), before later kernel work" },
      },
      {
        date: "Oct 25",
        prs: [58, 59],
        branch: "bench/chat-prompts",
        title: "A recording for this page",
        text: "A trace format for every scheduler step, and a run of 24 chat requests arriving four per second. It is the rain at the top of this page.",
      },
    ],
  },
  {
    id: "M6",
    name: "refinements",
    dates: "Nov 4 to 21",
    goal: "Refine how the engine serves requests now that it has shipped, and take a first step past one GPU.",
    entries: [
      {
        date: "Nov 5",
        prs: [133, 134, 149],
        branch: "bench/chunked-prefill",
        title: "A token budget for every step",
        text: `Every step used to be all prefill or all decode, so one long prompt stopped every running sequence. Now a step has a token budget: decode rows first, the rest for prompts in chunks. Joe wrote the scheduler, and engine bench and engine serve take the budget as a flag. Under Poisson arrivals a budget of 256 lifts goodput at 6 requests per second from ${goodputAt("engine + graphs", "6").toFixed(2)} to ${goodputAt("engine + graphs, budget 256", "6").toFixed(2)}. vLLM, at ${goodputAt("vLLM", "6").toFixed(2)}, is still ahead.`,
        metric: {
          kind: "bars",
          label: "longest wait between two tokens of a request at 4 requests/s",
          unit: "ms",
          digits: 0,
          bars: [
            { label: "whole prompts", value: largestGap("engine + graphs") },
            { label: "budget 2,048", value: largestGap("engine + graphs, budget 2048") },
            { label: "budget 256", value: largestGap("engine + graphs, budget 256"), highlight: true },
          ],
        },
      },
      {
        date: "Nov 10",
        prs: [176, 183, 187, 190],
        branch: "runtime/graph-steps-default",
        title: "Graphs between the powers of two",
        text: `A CUDA Graph is captured for a fixed number of rows, so a step with ${paddedRows} sequences used to replay the graph for ${bucket("1")} and pay for the padding. Joe wrote decode_graph_buckets, and engine bench and engine serve take --graph-steps: at ${defaultSteps}, now the default, max batch ${sweepBatches[0]} gets graphs at ${graphBuckets(Number(sweepBatches[0]), defaultSteps).join(", ")} where it had only the powers of two. Padding ${paddedRows} rows to ${bucket("1")} cost about ${bucketScene.costPct.toFixed(0)}% per token against the graph for ${bucket(String(defaultSteps))} (calculated from the bars). Finer steps gained nothing.`,
        metric: {
          kind: "bars",
          label: `measured ms per token with ${paddedRows} sequences, by the graph they replay`,
          unit: "ms",
          digits: 2,
          bars: graphSteps.map((steps) => ({ label: `graph for ${bucket(steps)}`, value: padding(steps, "TPOT p50 (ms)"), highlight: steps === String(defaultSteps) })),
        },
      },
      {
        date: "Nov 10",
        prs: [187],
        branch: "runtime/graph-buckets-wiring",
        title: `Batch size past ${sweepBatches[0]}`,
        text: `Every earlier result stopped at max batch ${sweepBatches[0]}. A sweep up to ${sweepBatches[sweepBatches.length - 1]} shows where batching stops paying on this GPU: with the v2 attention kernel of the time, throughput with graphs climbs from ${whole(sweepTokens(sweepBatches[0]))} to ${whole(sweepTokens(knee))} tok/s at max batch ${knee}, then flattens to ${afterKnee.map((b) => whole(sweepTokens(b))).join(" and ")}. Past ${knee} the step time nearly doubles with the rows: at ${afterKnee[0]} attention is ${tableValue(sweep, { "max batch": afterKnee[0] }, "v2 share", 5, "results")}% of a step's GPU time and the GEMMs have turned compute bound.`,
        metric: {
          kind: "bars",
          label: "measured output tokens per second with graphs and v2 attention, by max batch, twice as many requests as the max batch: main, measured again on Dec 21 beside the grouped kernel on an idle laptop; the first sweep, on Nov 9, ran beside a busy CPU and read lower",
          unit: "tok/s",
          digits: 0,
          bars: sweepBatches.map((b) => ({ label: `max batch ${b}`, value: sweepTokens(b), highlight: b === knee })),
        },
      },
      {
        date: "Nov 10",
        prs: [188],
        branch: "kernel/embedding-lookup",
        title: "A faster kernel that moved nothing",
        text: `The embedding lookup copies one row of a table per token. Claude rewrote it at Joe's request: one thread per ${lookup.bytesPerThread} bytes over all the rows at once, where the naive kernel gave every token its own block and copied ${lookup.bytesPerThread / lookup.valuesPerLoad} bytes at a time. The output is bit-identical and a launch is ${(lookup.decodeUs.naive / lookup.decodeUs.fast).toFixed(1)}x faster (calculated). No end-to-end number moved, because the lookup is under ${lookup.underPct}% of a step either way. It was never where the time went.`,
        metric: {
          kind: "bars",
          label: "measured median launch in decode steps",
          unit: "µs",
          digits: 1,
          bars: [
            { label: "naive", value: lookup.decodeUs.naive },
            { label: "fast::embedding", value: lookup.decodeUs.fast, highlight: true },
          ],
        },
      },
      {
        date: "Nov 10",
        prs: [184, 185, 197],
        branch: "runtime/flash-prefill-wiring",
        title: "Prefill in tiles on the tensor cores",
        text: `Prefill ran the decode attention once per prompt token, every row walking its whole context alone, so a ${tilesScene.prompt}-token prompt took about ${(tilesScene.paged / tilesScene.llama).toFixed(1)} times as long as in llama.cpp (calculated). Joe's first FlashAttention kernel read the prompt's keys from a new place but kept that walk, and once wired in it was slower: ${tilesScene.first.toLocaleString("en-US")} against ${tilesScene.paged.toLocaleString("en-US")} ms. The second version, written by Claude at Joe's request, gives each warp 16 query rows and streams the keys past them 16 at a time through the tensor cores. The first token of that prompt now arrives ${(tilesScene.paged / tilesScene.tiled).toFixed(1)} times sooner (calculated), ahead of llama.cpp.`,
        metric: {
          kind: "bars",
          label: `ms to the first token of a ${tilesScene.prompt}-token prompt, measured in one session`,
          unit: "ms",
          digits: 0,
          bars: [
            { label: "per-row attention", value: tilesScene.paged },
            { label: "first flash kernel", value: tilesScene.first },
            { label: "llama.cpp", value: tilesScene.llama },
            { label: "tiled kernel", value: tilesScene.tiled, highlight: true },
          ],
        },
      },
      {
        date: "Nov 12",
        prs: [210, 211],
        branch: "sched/speculative-wire",
        title: "Guess the next tokens in the rows a step has to spare",
        text: `Speculative decoding fills the empty rows of a decode step with guesses of the next tokens, copied from earlier in the context, and keeps the ones the model agrees with. On prompts whose answers repeat them a step yields ${specFmt(spec.best.tokensPerStep, 2)} tokens, ${specFmt(spec.best.speedup, 2)} times the tokens per second (measured). Chat prompts repeat less and gain less, and when the batch is full of requests there are no rows to spare. A draft model can guess anywhere, but the one tried here was too slow to pay: ${specFmt(specMore.draftSpeedup, 2)} times the tokens per second.`,
        metric: { kind: "value", value: `${specFmt(spec.best.speedup, 2)}×`, label: "measured tokens per second on prompts that repeat, against plain decoding" },
      },
      {
        date: "Nov 14",
        prs: [212],
        branch: "loader/tensor-parallel-wire",
        title: "The weights of one GPU out of several",
        text: `Tensor parallelism splits every layer's weights across N GPUs, called ranks. The first step: plan_shard_layout, written by Joe, gives the weights of one rank, and the engine can load them. A rank of 2 holds ${shareOf("rank 0 of 2")}% of the model and not half, and a rank of 4 holds ${shareOf("rank 0 of 4")}% (calculated), because every rank keeps the embedding and the LM head whole. A slice of columns is one copy per row, ${whole(shardValue("rank 0 of 2", "copies"))} copies in place of ${shardValue("full model", "copies")}, so a rank of 2 first took ${(shardValue("rank 0 of 2", unpackedColumn, 1) / 1000).toFixed(1)} s to load. upload_weights now packs the copies of one tensor into one chunk: a rank of 2 loads in ${shardValue("rank 0 of 2", "upload ms").toFixed(0)} ms and a rank of 4 in ${shardValue("rank 0 of 4", "upload ms").toFixed(0)} ms, against ${shardValue("full model", "upload ms").toFixed(0)} ms for the whole model.`,
        metric: {
          kind: "bars",
          label: "measured ms to load the weights",
          unit: "ms",
          digits: 0,
          bars: [
            { label: "rank of 2, one call per copy", value: shardValue("rank 0 of 2", unpackedColumn, 1) },
            { label: "whole model", value: shardValue("full model", "upload ms") },
            { label: "rank of 2, packed", value: shardValue("rank 0 of 2", "upload ms"), highlight: true },
          ],
        },
      },
      {
        date: "Nov 14",
        prs: [213],
        branch: "runtime/tensor-parallel-forward",
        title: "Every rank runs, and the sums give the model back",
        text: `ShardedRunner runs the forward pass on the shards. Every rank has its own weights, K/V cache and scratch buffers, and each layer adds the partial results of the ranks into the residual stream twice. This laptop has one GPU, so the ranks take turns on it: it checks that the split computes the model, and it cannot be faster. One rank gives the whole model's logits bit for bit. With 2 and 4 ranks the logits come within ${forward.maxLogitDiff} and every greedy token is the same (measured). A token takes ${forward.msPerToken[1].toFixed(2)} ms with 2 ranks and ${forward.msPerToken[2].toFixed(2)} with 4, against ${forward.wholeMsPerToken.toFixed(2)} for the whole model. The late upload calls that took 130 to 180 ms more are explained too: when a process mostly waits on pinned memory, the driver lowers the GPU's clocks after some seconds. A real load uploads once, before that. What a second GPU would gain is still not measured.`,
        metric: {
          kind: "bars",
          label: "measured ms per token, ranks taking turns on one GPU: commit 284c886, Nov 14, naive kernels and no CUDA Graphs on both sides, so not the paged runner's time",
          unit: "ms",
          digits: 2,
          bars: [
            { label: "whole model", value: forward.wholeMsPerToken },
            { label: "2 ranks", value: forward.msPerToken[1], highlight: true },
            { label: "4 ranks", value: forward.msPerToken[2] },
          ],
        },
      },
      {
        date: "Nov 21",
        prs: [226],
        branch: "kv/prefix-cache-impl",
        title: "Requests that start the same way share their first blocks",
        text: `Prefix caching keeps the keys and values of every full block a finished step wrote, keyed by all the tokens up to the end of the block. A later request whose prompt starts with those blocks puts the same physical blocks into its own block table and prefills only the rest. Joe wrote it in the block manager: a count of holders per block, a map from keys to blocks and a list of released blocks to evict from, oldest first. Claude wired it into the scheduler at his request, on by default. At a ${pcFmt(prefix.largest.shared)}-token shared prefix a later request's time to the first token fell from ${pcFmt(prefix.largest.quiet.off.later_ttft_ms)} to ${pcFmt(prefix.largest.quiet.on.later_ttft_ms)} ms, and with ${prefix.requests} requests at once the engine wrote ${pcFmt(prefix.speedup(prefix.largest), 1)} times the tokens per second (measured). The reused keys and values are bit-identical; ${prefix.sameOut.same} of ${prefix.sameOut.outputs} greedy outputs are identical and the rest split at near ties, as with chunked prefill.`,
        metric: {
          kind: "bars",
          label: `measured ms to a later request's first token, ${pcFmt(prefix.largest.shared)} shared tokens`,
          unit: "ms",
          digits: 1,
          bars: [
            { label: "cache off", value: prefix.largest.quiet.off.later_ttft_ms },
            { label: "cache on", value: prefix.largest.quiet.on.later_ttft_ms, highlight: true },
          ],
        },
      },
    ],
  },
  {
    id: "M7",
    name: "toward production",
    dates: "Dec 12 to 26",
    goal: "Put the engine next to the servers people use, run a model it was not written around, and close the gaps both show.",
    entries: [
      {
        date: "Dec 12",
        prs: [230, 231],
        branch: "bench/compare-vllm-sglang",
        title: "Seven tests against vLLM and SGLang",
        text: "One client streams the same token ids to all three servers, at the same memory share, three runs each. With 1 to 4 requests in flight the engine keeps up, and its prefix cache gives the fastest first token on a shared prompt. With 64 in flight vLLM makes 55% and SGLang 44% more tokens per second. At 8 requests per second the engine answers first but takes more than twice as long per token.",
        metric: {
          kind: "bars",
          label: "measured output tokens/s with 64 requests in flight: commit 54044c8, Dec 12",
          unit: "tok/s",
          digits: 0,
          bars: [
            { label: "engine", value: 2547.4, highlight: true },
            { label: "SGLang", value: 3670.1 },
            { label: "vLLM", value: 3958.7 },
          ],
        },
      },
      {
        date: "Dec 15",
        prs: [235],
        branch: "sched/chunked-default",
        title: "Chunks and mixed steps by default",
        text: `Chunked prefill had been a flag since November. Now every step holds at most 512 tokens unless told otherwise: decode rows first, prompts in chunks beside them. When a long prompt arrives, the longest wait between two tokens falls from ${Math.round(prefillMs("whole", (p) => p.t5.gap_s_max))} to ${Math.round(prefillMs("chunked", (p) => p.t5.gap_s_max))} ms, and the long prompt's own first token comes ${Math.round(prefillMs("chunked", (p) => p.t5.long_ttft_s) - prefillMs("whole", (p) => p.t5.long_ttft_s))} ms later. Time per token at 8 requests per second only goes from ${prefillMs("whole", (p) => p.t2["8"].tpot_s_p50).toFixed(1)} to ${prefillMs("chunked", (p) => p.t2["8"].tpot_s_p50).toFixed(1)} ms. The rest of the gap to vLLM was the decode step, where attention was the part with room.`,
        metric: {
          kind: "bars",
          label: "longest wait between two tokens when a 1,917-token prompt arrives while 15 requests decode",
          unit: "ms",
          digits: 0,
          bars: [
            { label: "whole prompts", value: prefillMs("whole", (p) => p.t5.gap_s_max) },
            { label: "chunks of up to 512", value: prefillMs("chunked", (p) => p.t5.gap_s_max), highlight: true },
          ],
        },
      },
      {
        date: "Dec 16",
        prs: [236],
        branch: "model/qwen2.5",
        title: "Qwen2.5-1.5B on the same kernels",
        text: `Qwen2.5 ties its output head to the embedding table, adds a bias to the query, key and value projections, and cuts text with byte-level BPE instead of SentencePiece. The loader, one GEMM and the tokenizer learned those; the scheduler and the paged cache did not change. Its first answers were wrong, though: 12 times 12 was 4. The attention kernels rounded every score to BF16, copied from Hugging Face's eager attention, and Qwen's scores are too large for that. With the scores kept in FP32 it answers 144 and matches Hugging Face on ${qwenMatch.toFixed(2)}% of tokens. With CUDA Graphs it makes ${Math.round(qwenTokens("1"))} tokens per second alone and ${Math.round(qwenTokens("16")).toLocaleString("en-US")} at 16 requests.`,
        metric: {
          kind: "bars",
          label: "Qwen2.5: how often Hugging Face's BF16 run picks the FP32 run's token",
          unit: "%",
          digits: 1,
          bars: [
            { label: "scores rounded", value: qwenNoise("HF eager, BF16 against FP32 %") },
            { label: "scores in FP32", value: qwenNoise("HF sdpa, BF16 against FP32 %"), highlight: true },
          ],
        },
      },
      {
        date: "Dec 18",
        prs: [241],
        branch: "bench/business-metrics",
        title: "What a token costs",
        text: `The old target, 50 ms per token, was so loose that all three servers always met it. Now it is ${compare?.slo.tpot_ms} ms, and the requests are real: questions people asked ChatGPT, with answers as long as the ones they got. The engine keeps nine in ten of them inside the target up to ${perSecond(chat.engine.rate)}, vLLM and SGLang up to ${chat.vllm.rate}, the highest rate tried. On a GPU rented at $${compare?.price.gpu_hour_usd.toFixed(2)} an hour, a million tokens inside the target cost ${(chat.engine.usd / chat.vllm.usd).toFixed(1)} times what they cost on vLLM. Long answers overlap more, and the engine's decode step slows down most when many requests run at once.`,
        metric: {
          kind: "bars",
          label: "US cents per million output tokens, at the highest rate where 90% of chat requests meet the target",
          unit: "¢",
          digits: 1,
          bars: [
            { label: "engine", value: 100 * chat.engine.usd, highlight: true },
            { label: "SGLang", value: 100 * chat.sglang.usd },
            { label: "vLLM", value: 100 * chat.vllm.usd },
          ],
        },
      },
      {
        date: "Dec 18",
        prs: [242],
        branch: "server/hardening",
        title: "Nearly four hours of clients that walk away",
        text: `A server also has to survive its clients. A client that gives up now frees its request at the next step, also when it was not streaming; before, the engine wrote the whole answer for nobody. Past 256 waiting requests a new one is told to come back later instead of joining a queue without end, and Prometheus can read the metrics. Then 3 hours and 42 minutes of real chat traffic: ${whole(soak("requests sent"))} requests, ${whole(soak("left by the client"))} of them abandoned midway, with a burst of 400 every 15 minutes that got ${whole(soak("refused with 429"))} turned away. No block of the cache stayed behind, and the server's memory ended ${(soakMemory("at the end") - soakMemory("after 10 minutes")).toFixed(1)} MiB above where it was after ten minutes.`,
        metric: { kind: "value", value: `${soak("failed")} failed`, label: `of ${whole(soak("requests sent"))} chat requests, with none preempted` },
      },
      {
        date: "Dec 21",
        prs: [256],
        branch: "kernels/paged-attention-grouped",
        title: "One read of the cache for a whole group of heads",
        text: `TinyLlama's ${shape.heads} query heads share ${shape.kv_heads} key and value heads, but decode attention gave every query head its own block, so the ${groupSize} heads of a group each read the same keys and values. Joe's grouped kernel gives one block to a row and its key head: the block copies a tile of the cache into shared memory, and its ${groupSize} warps, one per query head, all score from that copy. In a ${wide}-row step attention fell from ${whole(grouped.v2Us)} to ${whole(grouped.groupedUs)} µs, from ${grouped.v2Share}% to ${grouped.groupedShare}% of the GPU time, and the sweep writes ${Math.round(100 * (grouped.tokens / sweepTokens(wide) - 1))}% more tokens per second. Below ${groupedRows} equal rows, or with one long row among short ones, its smaller grid leaves part of the GPU idle, so the engine keeps the old kernels there. The GEMMs are now ${grouped.gemmPct}% of the step and close to one read of the weights, so the next lever is fewer weight bytes, not attention.`,
        metric: {
          kind: "bars",
          label: `measured output tokens per second with graphs at max batch ${wide}, main and the branch run in turn in one session`,
          unit: "tok/s",
          digits: 0,
          bars: [
            { label: "v2", value: sweepTokens(wide) },
            { label: "grouped", value: grouped.tokens, highlight: true },
          ],
        },
      },
      {
        date: "Dec 21",
        prs: [257],
        branch: "loader/gguf",
        title: "Opening a 304 GB model on a laptop",
        text: "DeepSeek V4.1 Flash is a mixture of experts: 384 small MLPs per layer, of which a token uses six. Compressed to about 2 bits it is still 304 GB in seven files, about ten times the laptop's memory. The engine cannot run it yet, but it can now open it: the files are mapped rather than read, so a weight only leaves the disk when something touches it. The loader reads the model's shape and its tokenizer out of the files themselves, and writes prompts the way DeepSeek's own template does. Kernels for the compressed weights and experts streamed from disk would come next, but this work has been on hold since Dec 26. Running the model is still planned, just for fun and not any time soon.",
        metric: { kind: "value", value: "1,043 / 1,043", label: "tensors found where llama.cpp's own reader finds them" },
      },
      {
        date: "Dec 21",
        prs: [258],
        branch: "model/olmoe",
        title: "Everything around a mixture of experts",
        text: "OLMoE is a mixture of experts small enough to learn on: 64 small MLPs per layer, of which a token uses eight. The engine now loads it, reads its tokenizer, and sorts the tokens of a batch by expert so that each expert runs one matrix product over all its tokens. Three kernels are still to be written by hand: picking the experts, gathering their tokens, and adding the results back together. Until then no such model runs. The real one also has to wait for compressed weights, since it needs 13.8 GB and the laptop's GPU has 8.",
        metric: { kind: "value", value: "36", label: "tests waiting for the three kernels" },
      },
      {
        date: "Dec 22",
        prs: [259],
        branch: "bench/llamacpp-v41",
        title: "A 304 GB model at one token per second",
        text: "Before writing a runner for DeepSeek V4.1 Flash, llama.cpp sets the bar on the same laptop: about one token per second, with most experts read from disk as they are needed. A 1 GB cache of experts on the GPU makes the difference; without it the speed is 0.15 tokens per second. The tokens it picks for five fixed prompts are saved, so the engine's own runner can be checked against them. That runner has been on hold since Dec 26: still planned, but not any time soon.",
        metric: { kind: "value", value: "1.0 tok/s", label: "llama.cpp on DeepSeek V4.1 Flash, 8 GB GPU, short prompts" },
      },
      {
        date: "Dec 23",
        prs: [267],
        branch: "tests/llamacpp-layers",
        title: "Checking every layer against llama.cpp",
        text: `A wrong answer at the end of a model does not say where it went wrong. A small program now runs llama.cpp once and saves what comes out of every layer, and a test compares the engine with it after each of TinyLlama's ${layersScene.layers} layers. DeepSeek V4.1 Flash has no runner yet, and work on one has been on hold since Dec 26, but its check is prepared: a ${layersScene.tinyKb} KB model with random weights and the same architecture, saved with its layers from llama.cpp. It is small enough to keep in the repository, and the automatic checks on GitHub read it on every change.`,
        metric: { kind: "value", value: `${layersScene.layers} / ${layersScene.layers}`, label: "TinyLlama layers that agree with llama.cpp within the test's limits" },
      },
      {
        date: "Dec 25",
        prs: [268],
        branch: "kernels/fp8-kv-cache",
        title: "Twice the tokens in the same cache",
        text: `The KV cache can now store each key and value in one byte (FP8) instead of two, so the same memory holds twice the tokens. TinyLlama still picks the same next token as HuggingFace ${fp8Match("FP8")}% of the time, against ${fp8Match("BF16")}% before. It is slower: turning each byte back into a number is extra work, and memory was not what attention was waiting for. So it is off unless asked for.`,
        metric: {
          kind: "bars",
          label: "blocks of 16 tokens the KV cache holds",
          unit: "",
          digits: 0,
          bars: [
            { label: "BF16", value: fp8Blocks("BF16") },
            { label: "FP8", value: fp8Blocks("FP8"), highlight: true },
          ],
        },
      },
      {
        date: "Dec 26",
        prs: [283],
        branch: "kernels/fp8-weights",
        title: "Half the bytes for every word",
        text: `Every token reads all the weights once, and at one request that read is nearly the whole wait. A new kernel reads the weights from one byte each instead of two, so a request on its own now waits ${fp8WeightScene.token.fp8.toFixed(1)} ms for its next token instead of ${fp8WeightScene.token.bf16.toFixed(1)}. TinyLlama picks the same next token as HuggingFace ${tableValue("fp8-weights", { model: "TinyLlama 1.1B", weights: "FP8" }, "argmax match %", 0, "results")}% of the time, against ${tableValue("fp8-weights", { model: "TinyLlama 1.1B", weights: "BF16" }, "argmax match %", 0, "results")}% before. A long prompt or many requests put more rows through the same weights, and then the multiplying takes far longer than the reading: 64 requests get ${Math.round(fp8WeightScene.many.fp8).toLocaleString("en-US")} tokens a second instead of ${Math.round(fp8WeightScene.many.bf16).toLocaleString("en-US")}. So it is off unless asked for.`,
        metric: {
          kind: "bars",
          label: "measured ms per token, one request at a time, with graphs",
          unit: "ms",
          digits: 2,
          bars: [
            { label: "BF16", value: fp8WeightScene.token.bf16 },
            { label: "FP8", value: fp8WeightScene.token.fp8, highlight: true },
          ],
        },
      },
    ],
  },
];

const dayOf = (text: string) => {
  const [month, day] = text.split(" ");
  const m = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"].indexOf(month);
  if (m < 0 || !Number(day)) throw new Error(`build-log: cannot read the date "${text}"`);
  return Date.UTC(2026, m, Number(day));
};

const entryDates = milestones.flatMap((m) => m.entries.map((e) => dayOf(e.date)));
const firstDay = Math.min(dayOf(milestones[0].dates.split(" to ")[0]), ...entryDates);
const weeks = Math.round((Math.max(...entryDates) - firstDay) / (7 * 864e5));
const weekWords = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen"];

export const buildWeeks = `${weekWords[weeks] ?? weeks} ${weeks === 1 ? "week" : "weeks"}`;
