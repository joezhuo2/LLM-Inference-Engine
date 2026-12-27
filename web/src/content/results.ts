import { measured } from "@/content/kernels/types";
import { cellNumber, decodeSteps, environment, launchGaps, loadRun, medianOf, profilingTable, type GapProfile } from "@/lib/data";

export type Tone = "accent" | "series-2" | "series-3" | "baseline";

export type Series = { id: string; label: string; tone: Tone; dash?: string; values: (number | undefined)[]; notes?: (string | undefined)[] };

export type Provenance = { gpu: string; commit: string; date: string; source: string; command: string };

const gpu = String(environment.gpu ?? "unknown GPU").replace(/^NVIDIA GeForce /, "");

export const benchRun: Provenance = {
  gpu,
  commit: String(environment.commit ?? "unknown"),
  date: String(environment.date ?? "").slice(0, 10),
  source: "results/*_summary.csv, results.md",
  command: "scripts/reproduce.sh",
};

export const workload = String(environment.workload ?? "unknown workload");

export const batchSizes = [1, 2, 4, 8, 16];

const benchSystems: { id: string; doc: string; label: string; tone: Tone; dash?: string }[] = [
  { id: "engine_graphs", doc: "engine + graphs", label: "engine + CUDA Graphs", tone: "accent" },
  { id: "engine", doc: "engine", label: "engine", tone: "series-2" },
  { id: "llamacpp", doc: "llama.cpp", label: "llama.cpp", tone: "baseline", dash: "6 4" },
  { id: "hf", doc: "HF transformers", label: "HuggingFace", tone: "baseline", dash: "2 4" },
];

const benchTable = profilingTable("throughput-and-latency", 0, "results");

function docCell(system: string, batch: number, column: string): number | undefined {
  const col = benchTable.header.indexOf(column);
  const row = benchTable.rows.find((r) => r[0] === system && r[1] === String(batch));
  return row ? cellNumber(row[col]) : undefined;
}

function checkedMedian(system: (typeof benchSystems)[number], batch: number, key: "output_throughput" | "tpot_s_p50"): number | undefined {
  const value = medianOf(system.id, batch, key);
  const column = key === "output_throughput" ? "output tok/s" : "TPOT p50 ms";
  const shown = value === undefined ? undefined : key === "output_throughput" ? Number(value.toFixed(1)) : Number((value * 1e3).toFixed(2));
  if (shown !== docCell(system.doc, batch, column)) throw new Error(`results/ CSVs and results.md disagree on ${system.doc} batch ${batch} ${column}: ${shown} against ${docCell(system.doc, batch, column)}`);
  return shown;
}

function benchSeries(key: "output_throughput" | "tpot_s_p50"): Series[] {
  return benchSystems.map((system) => ({
    id: system.id,
    label: system.label,
    tone: system.tone,
    dash: system.dash,
    values: batchSizes.map((b) => checkedMedian(system, b, key)),
  }));
}

export const throughput = benchSeries("output_throughput");
export const tpot = benchSeries("tpot_s_p50");

export function valueAt(series: Series[], id: string, batch: number): number {
  const v = series.find((s) => s.id === id)?.values[batchSizes.indexOf(batch)];
  if (v === undefined) throw new Error(`no ${id} value at batch ${batch}`);
  return v;
}

export type Criterion = { id: string; name: string; target: string; measured: string; status: string; gauge?: Gauge };

export type Gauge =
  | { kind: "bar"; value: number; target: number; max: number; format: (v: number) => string; higher: boolean }
  | { kind: "cells"; exact: number; ties: number; total: number };

function match(text: string, pattern: RegExp, what: string): number[] {
  const m = pattern.exec(text);
  if (!m) throw new Error(`results.md scoreboard: cannot read ${what} from "${text}"`);
  return m.slice(1).map(Number);
}

function gaugeFor(id: string, target: string, measuredText: string): Gauge | undefined {
  switch (id) {
    case "1a": {
      const [limit] = match(target, /error under ([\d.]+)/, "the error limit");
      const [, , error] = match(measuredText, /([\d.]+)% argmax over (\d+) positions, mean abs logit error ([\d.]+)/, "the teacher-forced result");
      return { kind: "bar", value: error, target: limit, max: limit * 1.2, format: String, higher: false };
    }
    case "1b": {
      const [exact, total, ties] = match(measuredText, /exact on (\d+) of (\d+); the other (\d+)/, "the free-running result");
      return { kind: "cells", exact, ties, total };
    }
    case "2": {
      const [pct] = match(target, /at least (\d+)%/, "the bandwidth target");
      const [, share] = match(measuredText, /(\d+) GB\/s = (\d+)%/, "the bandwidth share");
      return { kind: "bar", value: share, target: pct, max: 100, format: (v) => `${v}%`, higher: true };
    }
    case "3": {
      const [times] = match(target, /at least ([\d.]+)x/, "the throughput target");
      const [, , ratio] = match(measuredText, /(\d+) vs (\d+) tokens\/s = ([\d.]+)x/, "the throughput ratio");
      return { kind: "bar", value: ratio, target: times, max: 12, format: (v) => `${v.toFixed(1)}x`, higher: true };
    }
    default:
      return undefined;
  }
}

export const scoreboard: Criterion[] = [
  ...profilingTable("mvp-scoreboard", 0, "results").rows.map(([id, name, target, measuredText, status]) => ({
    id,
    name,
    target,
    measured: measuredText,
    status,
    gauge: gaugeFor(id, target, measuredText),
  })),
  { id: "4", name: "Nsight Compute before and after per kernel", target: "a number for every optimized kernel", measured: "kernel table in results.md and profiling.md", status: "tracked" },
  { id: "5", name: "Reproducible from a clean clone", target: "one command", measured: "scripts/reproduce.sh", status: "tracked" },
];

export const nearTies = scoreboard.find((c) => c.gauge?.kind === "cells")?.gauge as Extract<Gauge, { kind: "cells" }> | undefined;

export const contextPrompts = [64, 512, 1024, 1984];

const wired = "split-attention-in-the-forward-pass-branch-42";
const graphsSection = "split-attention-in-cuda-graphs-branch-43";

function runs(section: string, prompt: number, column: string): { mean: number; text: string } {
  const { header, rows } = profilingTable(section);
  const row = rows.find((r) => r[header.indexOf("max batch")] === "1" && r[header.indexOf("prompt")] === prompt.toLocaleString("en-US"));
  const cell = row?.[header.indexOf(column)];
  const parts = (cell ?? "").split("/").map((p) => cellNumber(p.trim()));
  if (parts.length !== 2 || parts.some((p) => p === undefined)) throw new Error(`profiling.md ${section}: no two runs for prompt ${prompt} in "${column}"`);
  const [a, b] = parts as number[];
  return { mean: (a + b) / 2, text: `${a.toFixed(2)} / ${b.toFixed(2)}` };
}

function contextSeries(id: string, label: string, tone: Tone, section: string, column: string, dash?: string): Series {
  const cells = contextPrompts.map((p) => runs(section, p, column));
  return { id, label, tone, dash, values: cells.map((c) => Number(c.mean.toFixed(3))), notes: cells.map((c) => `runs ${c.text}`) };
}

export const contextTpot: Series[] = [
  contextSeries("graphs-split", "graphs, one per split count", "accent", graphsSection, "this branch graphs"),
  contextSeries("eager-split", "split, eager", "series-2", graphsSection, "eager"),
  contextSeries("graphs-v2", "graphs, v2 captured", "series-3", graphsSection, "main graphs"),
  contextSeries("eager-v2", "v2, eager", "baseline", wired, "v2 eager", "6 4"),
];

export const splitsAt = contextPrompts.map((p) => measured(graphsSection, { "max batch": "1", prompt: p.toLocaleString("en-US") }, "splits"));

export const contextRun: Provenance = {
  gpu,
  commit: "e298faf (branch 42), 7770e78 (branch 43)",
  date: "2026-10-23 and 24",
  source: "profiling.md, split attention in the forward pass and in CUDA Graphs",
  command: "build/release/bin/engine bench --model models/tinyllama --max-batch 1 --num-requests 1 --prompt-len 1984 --output-len 64 --warmup 1 --graphs",
};

export const profileRun: Provenance = { ...benchRun, source: "results/decode_step.md, decode_step_graphs.md", command: "scripts/profile.sh nsys decode_step --max-batch 1, then with --graphs (both run by scripts/reproduce.sh)" };

export const profileB16Run: Provenance = { ...benchRun, source: "results/decode_step.md, decode_step_b16.md", command: "scripts/profile.sh nsys decode_step_b16 --max-batch 16 (run by scripts/reproduce.sh)" };

export type Segment = { id: string; label: string; group: "gemm" | "attention" | "other" | "idle" | "graph"; us: number; detail: string };

export type StepRow = { id: GapProfile; label: string; span: number; busy: number; idlePct: number; gaps: number; gapUs: number; kernels: number; segments: Segment[] };

const gemmOps: Record<string, string> = { gate_up: "gate/up", down: "down", qkv: "QKV", o_proj: "output", lm_head: "LM head" };

function opSegments(table: NonNullable<(typeof decodeSteps)["b1"]>): Segment[] {
  const col = (name: string) => table.header.indexOf(name);
  const ops = table.rows.map((r) => ({ op: r[0], kernels: r[col("kernels/step")], usText: r[col("GPU us/step")], us: cellNumber(r[col("GPU us/step")]) ?? 0, pct: r[col("% of kernel time")] }));
  const detail = (o: (typeof ops)[number]) => `${o.usText} µs/step, ${o.pct}% of kernel time, ${o.kernels} kernels per step`;
  const big = ops.filter((o) => o.op in gemmOps || o.op === "attention" || o.op === "forward_decode");
  const rest = ops.filter((o) => !big.includes(o));
  const segments: Segment[] = big.map((o) => ({
    id: o.op,
    label: o.op === "forward_decode" ? "one graph replay" : (gemmOps[o.op] ?? o.op),
    group: o.op === "attention" ? "attention" : o.op === "forward_decode" ? "graph" : "gemm",
    us: o.us,
    detail: detail(o),
  }));
  if (rest.length) {
    const us = rest.reduce((s, o) => s + o.us, 0);
    segments.push({
      id: "other",
      label: `${rest.length} other ops`,
      group: "other",
      us,
      detail: rest.map((o) => `${o.op} ${o.usText} µs`).join(", "),
    });
  }
  return segments;
}

function stepRow(id: GapProfile, label: string, table: (typeof decodeSteps)["b1"]): StepRow {
  if (!table) throw new Error(`results/ has no op table for the ${label} profile`);
  const gaps = launchGaps(id);
  const idle = gaps.span_us - gaps.busy_us;
  return {
    id,
    label,
    span: gaps.span_us,
    busy: gaps.busy_us,
    idlePct: gaps.idle_pct,
    gaps: gaps.gaps,
    gapUs: gaps.gap_us,
    kernels: gaps.kernels,
    segments: [
      ...opSegments(table),
      { id: "idle", label: "idle", group: "idle", us: idle, detail: `median span ${gaps.span_us.toLocaleString("en-US")} µs minus median busy ${gaps.busy_us.toLocaleString("en-US")} µs, ${gaps.idle_pct}% of the span, ${gaps.gaps} gaps over ${gaps.gap_us} µs` },
    ],
  };
}

export const stepRows = {
  eager: stepRow("eager", "batch 1, eager", decodeSteps.b1),
  graphs: stepRow("graphs", "batch 1, CUDA Graphs", decodeSteps.graphs),
  b16: stepRow("b16", "batch 16, eager", decodeSteps.b16),
};

export function segmentUs(row: StepRow, id: string): number {
  const s = row.segments.find((x) => x.id === id);
  if (!s) throw new Error(`no ${id} in the ${row.label} profile`);
  return s.us;
}

const roofTable = profilingTable("roofline", 1, "results");
const roofCol = (name: string) => roofTable.header.indexOf(name);
export const roofRows = [1, 2, 4, 8, 16];

function roofSeries({ doc, ...s }: (typeof benchSystems)[number]): Series & { tflops: (number | undefined)[]; intensity: (number | undefined)[] } {
  const rows = roofRows.map((r) => roofTable.rows.find((x) => x[0] === doc && x[1] === String(r)));
  const at = (name: string) => rows.map((r) => (r ? cellNumber(r[roofCol(name)]) : undefined));
  const gbs = at("GB/s");
  const pct = at("% of roof");
  return {
    ...s,
    values: at("TFLOP/s"),
    tflops: at("TFLOP/s"),
    intensity: at("FLOP/byte"),
    notes: rows.map((r, i) => (r ? `${gbs[i]} GB/s, ${pct[i]}% of roof` : undefined)),
  };
}

export const roofline = benchSystems.map(roofSeries);

export const roofIntensity = roofRows.map((_, i) => {
  const x = roofline.map((s) => s.intensity[i]).find((v) => v !== undefined);
  if (x === undefined) throw new Error(`results.md roofline: no point at ${roofRows[i]} rows`);
  return x;
});

export function roofPct(id: string, rows: number): number {
  const v = cellNumber(roofTable.rows.find((x) => x[0] === benchSystems.find((s) => s.id === id)?.doc && x[1] === String(rows))?.[roofCol("% of roof")]);
  if (v === undefined) throw new Error(`results.md roofline: no % of roof for ${id} at ${rows} rows`);
  return v;
}

export const gemmRoofRange = (() => {
  const ops = Object.keys(gemmOps).map((op) => measured("roofline", { op, rows: "1" }, "% of roof", 0, "results"));
  return { min: Math.min(...ops), max: Math.max(...ops) };
})();

export const v2Blocks = measured("split-attention-occupancy-branch-66", { kernel: "v2", splits: "1" }, "grid blocks");
export const v2OverGrouped16 = measured("batch-size-past-16", { "max batch": "16" }, "v2 / grouped", 5, "results");

export function opRank(row: StepRow, id: string): number {
  const ops = row.segments.filter((s) => s.group !== "idle" && s.group !== "other").sort((a, b) => b.us - a.us);
  return ops.findIndex((s) => s.id === id) + 1;
}

const loadSection = "under-load";
const loadTable = profilingTable(loadSection, 0, "results");
const gapTable = profilingTable(loadSection, 1, "results");

export const loadRates = [...new Set(loadTable.rows.map((r) => Number(r[1])))].sort((a, b) => a - b);

export const chunkBudget = 256;

const loadSystems: { id: string; doc: string; label: string; tone: Tone; dash?: string }[] = [
  { id: "chunked", doc: `engine + graphs, budget ${chunkBudget}`, label: `engine, budget ${chunkBudget}`, tone: "accent" },
  { id: "budget-2048", doc: "engine + graphs, budget 2048", label: "engine, budget 2,048", tone: "series-3" },
  { id: "engine", doc: "engine + graphs", label: "engine, whole prompts", tone: "series-2" },
  { id: "vllm", doc: "vLLM", label: "vLLM (budget 2,048)", tone: "baseline", dash: "6 4" },
];

function loadCell(table: typeof loadTable, doc: string, qps: number, column: string): number | undefined {
  const row = table.rows.find((r) => r[0] === doc && r[1] === String(qps));
  return row ? cellNumber(row[table.header.indexOf(column)]) : undefined;
}

function loadSeries(column: string): Series[] {
  if (loadTable.header.indexOf(column) < 0) throw new Error(`results.md under load: no column "${column}"`);
  return loadSystems.map(({ doc, ...s }) => ({ ...s, values: loadRates.map((q) => loadCell(loadTable, doc, q, column)) }));
}

export const goodputSeries = loadSeries("goodput req/s");
export const tpotLoadSeries = loadSeries("TPOT p50 ms");
export const ttftTailSeries = loadSeries("TTFT p99 ms");

export function loadValue(series: Series[], id: string, qps: number): number {
  const v = series.find((s) => s.id === id)?.values[loadRates.indexOf(qps)];
  if (v === undefined) throw new Error(`no ${id} value at ${qps} QPS`);
  return v;
}

export function peakGoodput(id: string): { qps: number; value: number } {
  const values = goodputSeries.find((s) => s.id === id)?.values ?? [];
  const i = values.reduce<number>((best, v, k) => ((v ?? -1) > (values[best] ?? -1) ? k : best), 0);
  if (values[i] === undefined) throw new Error(`no goodput for ${id}`);
  return { qps: loadRates[i], value: values[i] as number };
}

export function largestGap(id: string, qps: number): number {
  const doc = loadSystems.find((s) => s.id === id)?.doc ?? id;
  const v = loadCell(gapTable, doc, qps, "largest gap ms");
  if (v === undefined) throw new Error(`results.md under load: no largest gap for ${doc} at ${qps} QPS`);
  return v;
}

const run = loadRun();

const secondModelSection = "a-second-model-qwen2-5-1-5b";
const secondModelRow = (batch: number, column: string, table: number) => measured(secondModelSection, { "max batch": String(batch) }, column, table, "results");

export const secondModel: Series[] = [
  { id: "qwen", label: "Qwen2.5-1.5B", tone: "accent", values: batchSizes.map((b) => secondModelRow(b, "graphs tokens/s", 0)) },
  { id: "tinyllama", label: "TinyLlama 1.1B", tone: "series-2", values: batchSizes.map((b) => ([1, 4, 16].includes(b) ? secondModelRow(b, "after tokens/s", 1) : undefined)) },
];

const agreement = (model: string, column: string) => measured(secondModelSection, { model }, column, 4, "results");

export const secondModelMatch = { tinyllama: agreement("TinyLlama 1.1B", "argmax match %"), qwen: agreement("Qwen2.5-1.5B", "argmax match %") };
export const scoreRounding = { rounded: agreement("Qwen2.5-1.5B", "HF eager, BF16 against FP32 %"), kept: agreement("Qwen2.5-1.5B", "HF sdpa, BF16 against FP32 %") };

export const secondModelRun: Provenance = {
  gpu,
  commit: "73e070b",
  date: "2026-12-16",
  source: "results/qwen/, results.md (A second model)",
  command: "build/release/bin/engine bench --model models/qwen2.5-1.5b-instruct --num-requests 32 --prompt-len 64 --output-len 64 --max-batch N --graphs",
};

const fp8WeightSection = "fp8-weights";
export const fp8WeightBatches = [1, 2, 4, 8, 16, 64];
const fp8WeightRunOf = (run: string, weights: string) => measured(fp8WeightSection, { run }, weights, 2, "results");
export const fp8WeightRates: Series[] = [
  { id: "fp8", label: "FP8 weights", tone: "accent", values: fp8WeightBatches.map((b) => fp8WeightRunOf(`tokens/s, max batch ${b}`, "FP8")) },
  { id: "bf16", label: "BF16 weights", tone: "series-2", values: fp8WeightBatches.map((b) => fp8WeightRunOf(`tokens/s, max batch ${b}`, "BF16")) },
];
const fp8WeightModel = (weights: string, column: string) => measured(fp8WeightSection, { model: "TinyLlama 1.1B", weights }, column, 0, "results");
export const fp8WeightCost = {
  match: { bf16: fp8WeightModel("BF16", "argmax match %"), fp8: fp8WeightModel("FP8", "argmax match %") },
  perplexity: { bf16: fp8WeightModel("BF16", "perplexity"), fp8: fp8WeightModel("FP8", "perplexity") },
  token: { bf16: fp8WeightRunOf("ms per token, max batch 1", "BF16"), fp8: fp8WeightRunOf("ms per token, max batch 1", "FP8") },
  firstToken: { bf16: fp8WeightRunOf("ms to first token, 2,000-token prompt", "BF16"), fp8: fp8WeightRunOf("ms to first token, 2,000-token prompt", "FP8") },
};

export const fp8WeightProvenance: Provenance = {
  gpu,
  commit: "b8919059",
  date: "2026-12-27",
  source: "results.md (FP8 weights)",
  command: "build/release/bin/engine bench --model models/tinyllama --graphs --weight-dtype fp8 --max-batch N --prompt-len 128 --output-len 64",
};

export const loadProvenance: Provenance = {
  gpu: run.gpu.replace(/^NVIDIA GeForce /, ""),
  commit: run.commit,
  date: run.date,
  source: "results/load/, results.md (Under load)",
  command: `TOKEN_BUDGET=${chunkBudget} scripts/load_sweep.sh, then scripts/load_report.py (scripts/reproduce.sh runs every budget)`,
};
