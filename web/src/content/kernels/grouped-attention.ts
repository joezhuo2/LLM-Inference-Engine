import { cellNumber, graphRule, hardware, modelShape, profilingTable } from "@/lib/data";
import { type KernelStory, measured } from "./types";

export const groupedSection = "grouped-decode-attention-branch-168";
export const pastSixteen = "batch-size-past-16";

const shape = modelShape();

export const groupedShape = {
  heads: shape.heads,
  kvHeads: shape.kv_heads,
  group: shape.heads / shape.kv_heads,
  headDim: shape.hidden / shape.heads,
  tile: 16,
  warp: 32,
  ratio: graphRule().grouped_ratio,
  tests: 28,
  layouts: 9,
};

const { heads, kvHeads, group, headDim, tile, ratio, tests, layouts } = groupedShape;

export type GroupedKernel = "v2" | "grouped";

export const loopUs = (rows: string, context: string, column: GroupedKernel | "best split", table = 0) => measured(groupedSection, { rows, context }, column, table);

export function bestSplits(rows: string, context: string) {
  const { header, rows: all } = profilingTable(groupedSection, 0);
  const cell = all.find((r) => r[header.indexOf("rows")] === rows && r[header.indexOf("context")] === context)?.[header.indexOf("best split")];
  const count = /\((\d+)\)/.exec(cell ?? "")?.[1];
  if (!count) throw new Error(`profiling.md ${groupedSection}: no split count in "best split" for ${rows} rows at ${context} tokens`);
  return Number(count);
}

export function speedupRange(table: number, fromRows: number) {
  const { header, rows } = profilingTable(groupedSection, table);
  const picked = rows.filter((r) => Number(r[header.indexOf("rows")]) >= fromRows);
  const ratios = picked.map((r) => loopUs(r[header.indexOf("rows")], r[header.indexOf("context")], "v2", table) / loopUs(r[header.indexOf("rows")], r[header.indexOf("context")], "grouped", table));
  if (ratios.length === 0) throw new Error(`profiling.md ${groupedSection}: table ${table} has no rows from ${fromRows} rows up`);
  return { low: Math.min(...ratios), high: Math.max(...ratios) };
}

export type Counters = { rows: number; context: string; blocks: number; waves: number; warps: number; us: number; dram: number; l2: number; instructions: number };

export function counters(rows: string, context: string, kernel: GroupedKernel): Counters {
  const at = (column: string) => measured(groupedSection, { rows, context, kernel }, column, 2);
  return { rows: Number(rows), context, blocks: at("grid blocks"), waves: at("waves per SM"), warps: at("warps active"), us: at("time (us)"), dram: at("DRAM throughput"), l2: at("L2 sector hits"), instructions: at("instructions (millions)") };
}

const nsightPairs = (() => {
  const { header, rows } = profilingTable(groupedSection, 2);
  const keys = [...new Set(rows.map((r) => `${r[header.indexOf("rows")]}|${r[header.indexOf("context")]}`))];
  if (keys.length === 0) throw new Error(`profiling.md ${groupedSection}: the Nsight Compute table is empty`);
  return keys.map((k) => {
    const [r, c] = k.split("|");
    return { v2: counters(r, c, "v2"), grouped: counters(r, c, "grouped") };
  });
})();

const spread = (values: number[]) => ({ low: Math.min(...values), high: Math.max(...values) });

export const nsightRanges = {
  v2L2: spread(nsightPairs.map((p) => p.v2.l2)),
  groupedL2: spread(nsightPairs.map((p) => p.grouped.l2)),
  dramRatio: spread(nsightPairs.map((p) => p.grouped.dram / p.v2.dram)),
  fewerInstructionsPct: spread(nsightPairs.map((p) => 100 * (1 - p.grouped.instructions / p.v2.instructions))),
};

export const gpuSlots = (() => {
  const v2 = nsightPairs[0].v2;
  const slots = Math.round(v2.blocks / v2.waves);
  const sms = hardware().sms;
  const perSm = slots / sms;
  if (!Number.isInteger(perSm)) throw new Error(`profiling.md ${groupedSection}: ${v2.blocks} blocks in ${v2.waves} waves is ${slots} slots, not a whole number per SM on ${sms} SMs`);
  return { slots, sms, perSm, fillRows: Math.ceil(slots / kvHeads) };
})();

export type Skew = { rows: number; longest: number; others: number; sumOverLongest: number; v2: number; grouped: number; picks: GroupedKernel };

const skewTable = profilingTable(groupedSection, 3);

function skewCell(row: string[], column: string) {
  const at = skewTable.header.indexOf(column);
  if (at < 0) throw new Error(`profiling.md ${groupedSection}: the skewed batch table has no column "${column}"`);
  return row[at];
}

function skewNumber(row: string[], column: string) {
  const value = cellNumber(skewCell(row, column));
  if (value === undefined) throw new Error(`profiling.md ${groupedSection}: the skewed batch table has no number in "${column}"`);
  return value;
}

export const rulePicks = (contexts: number[]): GroupedKernel => {
  const longest = Math.max(...contexts);
  return longest > 0 && contexts.reduce((a, b) => a + b, 0) >= ratio * longest ? "grouped" : "v2";
};

export const skewRows: Skew[] = skewTable.rows.map((r) => {
  const row = { rows: skewNumber(r, "rows"), longest: skewNumber(r, "longest row"), others: skewNumber(r, "other rows"), sumOverLongest: skewNumber(r, "sum / longest"), v2: skewNumber(r, "v2"), grouped: skewNumber(r, "grouped"), picks: skewCell(r, "the rule picks") as GroupedKernel };
  const rule = rulePicks([row.longest, ...Array.from({ length: row.rows - 1 }, () => row.others)]);
  if (rule !== row.picks) throw new Error(`profiling.md ${groupedSection}: the rule (sum at least ${ratio} times the longest) picks ${rule} for ${row.rows} rows, ${row.longest} and ${row.others} tokens, but the table says ${row.picks}`);
  return row;
});

const faster = (r: Skew): GroupedKernel => (r.grouped < r.v2 ? "grouped" : "v2");

export const skewRight = skewRows.filter((r) => faster(r) === r.picks).length;

export const skewMisses = skewRows.filter((r) => faster(r) !== r.picks);

export function skewRow(rows: number, longest: number, others: number) {
  const row = skewRows.find((r) => r.rows === rows && r.longest === longest && r.others === others);
  if (!row) throw new Error(`profiling.md ${groupedSection}: no skewed batch of ${rows} rows with ${longest} and ${others} tokens`);
  return row;
}

export const stepBatches = profilingTable(pastSixteen, 5, "results").rows.map((r) => r[0]);

export type StepRow = { batch: string; v2Us: number; groupedUs: number; v2Share: number; groupedShare: number; v2Tps: number; groupedTps: number };

export function stepAt(batch: string): StepRow {
  const match = { "max batch": batch };
  const attention = (column: string) => measured(pastSixteen, match, column, 5, "results");
  const sweep = (column: string) => measured(pastSixteen, match, column, 4, "results");
  return { batch, v2Us: attention("v2 attention µs"), groupedUs: attention("grouped attention µs"), v2Share: attention("v2 share"), groupedShare: attention("grouped share"), v2Tps: sweep("v2 tokens/s"), groupedTps: sweep("grouped tokens/s") };
}

export const gainPct = (s: StepRow) => Math.round((s.groupedTps / s.v2Tps - 1) * 100);

export const longPromptGains = profilingTable(pastSixteen, 6, "results").rows.map((r) => {
  const match = { "max batch": r[0] };
  const at = (column: string) => measured(pastSixteen, match, column, 6, "results");
  return { batch: r[0], pct: Math.round((at("grouped tokens/s") / at("v2 tokens/s") - 1) * 100) };
});

export const gemmSharePct = (batch: string) => Math.round((100 * measured(pastSixteen, { "max batch": batch }, "GEMMs µs", 1, "results")) / measured(pastSixteen, { "max batch": batch }, "busy µs", 1, "results"));

export const tileBytes = 2 * tile * headDim * 2;

const step64 = stepAt("64");
const v2Wide = counters("64", "2,048", "v2");
const groupedWide = counters("64", "2,048", "grouped");
const skewed = skewRow(16, 2048, 64);
const fewerInstructions = Math.round(100 * (1 - groupedWide.instructions / v2Wide.instructions));
const branch = "kernels/paged-attention-grouped";

export const groupedAttention: KernelStory = {
  slug: "grouped-attention",
  about: true,
  book: true,
  index: 9,
  title: "grouped decode attention",
  short: `With many rows, v2 gives each of the ${group} query heads that share a KV head its own block, and all ${group} read the same keys and values. One block per row and KV head copies each tile into shared memory once, and ${group} warps, one per query head, work from that copy.`,
  formula: `out[h] = softmax(q[h] · Kᵀ / √d) · V, for the ${group} heads h of one KV head`,
  headline: {
    value: `${(step64.v2Us / step64.groupedUs).toFixed(1)}x`,
    label: "less attention time per decode step at max batch 64 (measured)",
  },
  sources: [
    { path: "src/kernels/paged_attention_grouped.cu", label: "the kernel" },
    { path: "src/kernels/helpers.cuh", label: "check, aligned16 and the warp sums" },
    { path: "src/sched/paged_batch.cpp", label: "use_grouped_attention rule" },
    { path: "src/runtime/paged_runner.cpp", label: "attention_plan picks the kernel" },
    { path: "src/runtime/decode_graphs.cpp", label: "one more graph per wide bucket" },
    { path: "scripts/paged_attention_bench.cu", label: "the benchmark" },
  ],
  tests: [
    { path: "tests/gpu/test_paged_attention_grouped.cpp", label: "grouped kernel" },
    { path: "tests/support/paged_attention_harness.h", label: "shared harness" },
    { path: "tests/unit/test_paged_batch.cpp", label: "the rule" },
    { path: "tests/gpu/test_paged_runner.cpp", label: "the runner picks it" },
    { path: "tests/gpu/test_decode_graphs.cpp", label: "the grouped graph" },
    { path: "tests/gpu/test_serve.cpp", label: "outputs compared up to a tie" },
  ],
  testing: `${tests} tests on the shared paged-attention harness, written before the kernel: the tests v2 passes, on head sizes that are multiples of 16. They compare with the naive attention kernel on ${layouts} head layouts, at context lengths around block and tile edges and up to 8,192 tokens, with padding rows and with scores large enough to overflow an unshifted exponential. A row must give the same bits alone and inside a batch, values outside its context must not reach its output, and every traced layer must match Hugging Face's attention output. The runner test checks that wide batches of similar contexts pick the kernel and a skewed batch does not, and that 16 sequences through it match the contiguous runner; the graph test replays the grouped graph bit-identical to the padded eager step. compute-sanitizer memcheck reports 0 errors and 0 bytes leaked on the kernel's tests and on the runner and graph tests that reach it. Under forced preemption the serving tests now compare greedy outputs up to a near tie, because the grouped kernel and v2 add in a different order and a step may run either.`,
  excerpts: [
    {
      file: "src/kernels/paged_attention_grouped.cu",
      from: "const dim3 grid(static_cast<unsigned int>(kv_heads)",
      to: "static_cast<size_t>(2 * kTileTokens * head_dim) * sizeof(__nv_bfloat16);",
      caption: "The launch: a grid of (KV heads, rows), one warp per query head of the group, one tile of keys and one of values in shared memory",
    },
    {
      file: "src/kernels/paged_attention_grouped.cu",
      from: "for (int idx = tid; idx < total_vecs; idx += blockDim.x) {",
      to: "__syncthreads();",
      caption: "The tile copy: 16-byte pieces of K and V from the paged cache into shared memory, then a barrier",
    },
    {
      file: "src/kernels/paged_attention_grouped.cu",
      from: "float dot = 0.0f;",
      to: "running_max = new_max;",
      caption: "One key in one warp: each lane's products, a shuffle sum, then the running maximum and sum in FP32",
    },
    {
      file: "src/sched/paged_batch.cpp",
      from: "bool use_grouped_attention(std::span<const int32_t> context_lens) {",
      to: "return longest > 0 && total >= kGroupedAttentionRatio * longest;",
      caption: "The rule: the contexts of the decode rows against the longest one",
    },
  ],
  measurements: [
    {
      section: groupedSection,
      table: 0,
      caption: "µs per launch, TinyLlama's shape, every row at the full context (loop of 50 after 3 warm-up launches); best split is the fastest of 2, 4, 8 and 16 splits, with its count in brackets",
      command: "nvcc -std=c++20 -arch=sm_120 -Iinclude -Isrc scripts/paged_attention_bench.cu build/release/src/libengine_kernels.a build/release/src/libengine_core.a -o /tmp/pa_bench && /tmp/pa_bench",
    },
    {
      section: groupedSection,
      table: 1,
      caption: "the same with the shape of Qwen2.5-1.5B: 12 query heads, 2 KV heads, head size 128, so 6 warps per block",
      command: "/tmp/pa_bench 12 2 128",
    },
    {
      section: groupedSection,
      table: 2,
      caption: "Nsight Compute on one launch each (clocks locked and caches cold, so slower than the loop)",
      command: 'ncu --kernel-name "regex:^paged_attention_decode_grouped_kernel" --launch-skip 3 --launch-count 1 --metrics launch__grid_size,launch__waves_per_multiprocessor,sm__warps_active.avg.pct_of_peak_sustained_active,gpu__time_duration.sum,dram__throughput.avg.pct_of_peak_sustained_elapsed,lts__t_sector_hit_rate.pct,smsp__inst_executed.sum /tmp/pa_bench 16 2048',
    },
    {
      section: groupedSection,
      table: 3,
      caption: "one long row among short ones, µs per launch, and which kernel the rule picks",
      command: "SHORT_CONTEXT=64 /tmp/pa_bench 16 2048",
    },
    {
      doc: "results",
      section: pastSixteen,
      table: 4,
      caption: "main with v2 and the branch, built side by side and run in turn in one session, with CUDA Graphs, median of 3 runs",
      command: "scripts/batch_sweep.sh && python3 scripts/batch_report.py results/batch",
    },
    {
      doc: "results",
      section: pastSixteen,
      table: 5,
      caption: "attention alone in the decode step on both builds (eager, GPU µs per step and its share of the busy time)",
      command: "scripts/profile.sh nsys batch_b64 --max-batch 64 --num-requests 64 --prompt-len 64 --output-len 64 --warmup 1 (and 16, 32, 128, 256)",
    },
    {
      doc: "results",
      section: pastSixteen,
      table: 6,
      caption: "the same sweep with 512-token prompts, tokens per second with CUDA Graphs, median of 3 runs",
      command: "scripts/batch_sweep.sh with --prompt-len 512 (results/batch_long/)",
    },
  ],
  timeline: [
    {
      date: "Nov 17",
      prs: [221],
      branch: "kernel/fp8-batch16-stubs",
      version: "spec",
      author: "claude",
      title: `Grouped spec: ${tests} tests`,
      text: "A stub that throws, its spec and the tests v2 passes, on head sizes that are multiples of 16. The spec named four ideas and required none of them: tensor cores for the scores, 16-byte loads of the keys and values, the softmax state in registers, and the value sum as a second matrix product. It asked for a profile of v2 before any code.",
    },
    {
      date: "Dec 20",
      prs: [256],
      branch,
      version: "grouped",
      author: "joe",
      title: "The kernel",
      text: `One block per row and KV head, one warp per query head. A tile of ${tile} tokens is copied to shared memory with 16-byte loads, each warp sums its dot product with warp shuffles, and the running maximum, the sum and the output stay in FP32 registers. Setup commits began on Nov 25 and the shared helpers moved into helpers.cuh on Dec 9; the kernel body and its argument checks landed on Dec 20. The tensor core path the spec suggested is not built.`,
      metric: {
        kind: "bars",
        label: "16 rows at 2,048 tokens, µs per launch",
        unit: "µs",
        digits: 1,
        bars: [
          { label: "v2", value: loopUs("16", "2,048", "v2") },
          { label: "grouped", value: loopUs("16", "2,048", "grouped"), highlight: true },
        ],
      },
    },
    {
      date: "Dec 20",
      prs: [256],
      branch,
      version: "grouped",
      author: "claude",
      title: "Out of todo",
      text: `All ${tests} tests pass, so the file moved from the todo target into the main GPU tests, and the ownership notes moved it from the stubs to the written kernels.`,
    },
    {
      date: "Dec 21",
      prs: [256],
      branch,
      version: "grouped",
      author: "claude",
      title: "A profile against v2",
      text: `The benchmark gained the grouped kernel and rows up to 64, and Nsight Compute counted what changed at 64 rows and 2,048 tokens: v2 finds ${v2Wide.l2}% of the L2 sectors it asks for already there, the grouped kernel ${groupedWide.l2}%, and it executes ${fewerInstructions}% fewer instructions.`,
      metric: {
        kind: "bars",
        label: "L2 sector hits, 64 rows at 2,048 tokens",
        unit: "%",
        digits: 1,
        bars: [
          { label: "v2", value: v2Wide.l2 },
          { label: "grouped", value: groupedWide.l2, highlight: true },
        ],
      },
    },
    {
      date: "Dec 21",
      prs: [256],
      branch,
      version: "grouped",
      author: "claude",
      title: "Choosing the kernel per step",
      text: `PagedRunner::attention_plan runs the grouped kernel when the contexts of the decode rows add up to at least ${ratio} times the longest one, and keeps v2 and the split kernel otherwise. DecodeGraphs captures one more graph for every bucket of ${ratio} rows or more. The rule comes from the batch below, one long row among 15 short ones, where ${kvHeads} blocks do all the work of the long row and v2 spreads it over ${heads}.`,
      metric: {
        kind: "bars",
        label: "16 rows, one at 2,048 tokens and 15 at 64, µs per launch",
        unit: "µs",
        digits: 1,
        bars: [
          { label: "v2", value: skewed.v2, highlight: true },
          { label: "grouped", value: skewed.grouped },
        ],
      },
    },
    {
      date: "Dec 21",
      prs: [256],
      branch,
      version: "grouped",
      author: "claude",
      title: "Measured in the whole step",
      text: `main with v2 and the branch were built side by side and run in turn in one session. At max batch 64 attention takes ${(step64.v2Us / step64.groupedUs).toFixed(1)} times less GPU time in the decode step and the engine makes ${gainPct(step64)}% more tokens per second. The GEMMs are now ${gemmSharePct("64")}% of that step.`,
      metric: {
        kind: "bars",
        label: "tokens per second at max batch 64, CUDA Graphs",
        unit: "tok/s",
        digits: 0,
        bars: [
          { label: "v2", value: step64.v2Tps },
          { label: "grouped", value: step64.groupedTps, highlight: true },
        ],
      },
    },
  ],
};
