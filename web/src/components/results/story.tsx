"use client";

import clsx from "clsx";
import { AnimatePresence, motion } from "motion/react";
import Link from "next/link";
import type { ReactNode } from "react";
import { StickyStory, type StoryStep } from "@/components/kernels/sticky-story";
import {
  batchSizes,
  benchRun,
  chunkBudget,
  contextPrompts,
  contextRun,
  contextTpot,
  fp8WeightBatches,
  fp8WeightCost,
  fp8WeightProvenance,
  fp8WeightRates,
  gemmRoofRange,
  goodputSeries,
  largestGap,
  loadProvenance,
  loadRates,
  loadValue,
  nearTies,
  type Provenance,
  type Series,
  profileB16Run,
  profileRun,
  opRank,
  peakGoodput,
  roofIntensity,
  roofline,
  roofPct,
  roofRows,
  scoreboard,
  scoreRounding,
  secondModel,
  secondModelMatch,
  secondModelRun,
  segmentUs,
  splitsAt,
  stepRows,
  throughput,
  tpot,
  ttftTailSeries,
  v2Blocks,
  v2OverGrouped16,
  valueAt,
  workload,
} from "@/content/results";
import { repoUrl } from "@/content/build-log";
import { cell, compare, compareRates, compareRun, compareSeries, compareValue, concurrency, prefillMs } from "@/content/compare";
import { ceilings } from "@/lib/data";
import { usePrefersReducedMotion } from "@/lib/reduced-motion";
import { type Axis, Legend, LineChart, type Stat, Stats } from "./line-chart";
import { BarLegend, RunBars } from "./run-bars";
import { Scoreboard } from "./scoreboard";
import { GroupLegend, StepBars } from "./step-bars";

const peak = ceilings();
const ridge = (peak.tflops * 1000) / peak.gbs;

const tps = (id: string, b: number) => valueAt(throughput, id, b);
const ms = (id: string, b: number) => valueAt(tpot, id, b);
const ctx = (id: string, prompt: number) => {
  const v = contextTpot.find((s) => s.id === id)?.values[contextPrompts.indexOf(prompt)];
  if (v === undefined) throw new Error(`no ${id} TPOT at prompt ${prompt}`);
  return v;
};

const ordinals = ["", "first", "second", "third", "fourth", "fifth", "sixth", "seventh"];

const n = (v: number, digits = 0) => v.toLocaleString("en-US", { minimumFractionDigits: digits, maximumFractionDigits: digits });
const longest = contextPrompts[contextPrompts.length - 1];
const { eager, graphs, b16 } = stepRows;

const batchAxis: Axis = { kind: "log", min: 0.85, max: 19, ticks: batchSizes, format: String, title: "max batch (concurrent requests)" };
function fitAxis(series: Series[], step: number, title: string): Axis {
  const max = Math.ceil(Math.max(...series.flatMap((s) => s.values.filter((v): v is number => v !== undefined))) / step) * step;
  return { kind: "linear", min: 0, max, ticks: Array.from({ length: max / step + 1 }, (_, i) => i * step), format: (v) => n(v), title };
}

const tpsAxis = fitAxis(throughput, 500, "output tokens/s");
const tpotAxis = fitAxis(tpot, 10, "ms per output token (TPOT p50)");
const contextAxis: Axis = { kind: "linear", min: 0, max: 2048, ticks: contextPrompts, format: (v) => n(v), title: "prompt tokens, batch 1" };
const contextY: Axis = { kind: "linear", min: 0, max: 16, ticks: [0, 4, 8, 12, 16], format: String, title: "ms per output token (TPOT p50, mean of 2 runs)" };
const intensityAxis: Axis = { kind: "log", min: 0.5, max: 200, ticks: [1, 10, 100], format: String, title: "FLOP per byte of DRAM traffic" };
const flopsAxis: Axis = { kind: "log", min: 0.01, max: 60, ticks: [0.01, 0.1, 1, 10], format: String, title: "TFLOP/s" };
const qpsAxis: Axis = { kind: "linear", min: 0.5, max: 8.5, ticks: loadRates, format: String, title: "offered load (requests per second, Poisson)" };
const goodputTop = Math.ceil(Math.max(...goodputSeries.flatMap((s) => s.values.filter((v): v is number => v !== undefined))) / 2) * 2;
const goodputAxis: Axis = { kind: "linear", min: 0, max: goodputTop, ticks: Array.from({ length: goodputTop / 2 + 1 }, (_, i) => i * 2), format: String, title: "goodput (requests/s meeting TTFT 500 ms, TPOT 50 ms)" };
const ttftAxis: Axis = { kind: "log", min: 20, max: 20000, ticks: [100, 1000, 10000], format: (v) => n(v), title: "TTFT p99 (ms)" };
const slo = 500;

const chunked = peakGoodput("chunked");
const whole = peakGoodput("engine");
const vllm = peakGoodput("vllm");
const gapAt = 4;

function Roof({ sx, sy }: { sx: (v: number) => number; sy: (v: number) => number }) {
  const slope = (x: number) => (x * peak.gbs) / 1000;
  const labelX = 2;
  const angle = (Math.atan2(sy(slope(10)) - sy(slope(1)), sx(10) - sx(1)) * 180) / Math.PI;
  return (
    <g className="pointer-events-none">
      <path d={`M ${sx(0.5)} ${sy(slope(0.5))} L ${sx(ridge)} ${sy(peak.tflops)} L ${sx(200)} ${sy(peak.tflops)}`} className="fill-none stroke-text" strokeWidth={1.25} />
      <text x={sx(labelX)} y={sy(slope(labelX)) - 8} className="fill-muted text-[11px]" transform={`rotate(${angle.toFixed(1)} ${sx(labelX)} ${sy(slope(labelX)) - 8})`}>
        {`${peak.gbs} GB/s`}
      </text>
      <text x={sx(200)} y={sy(peak.tflops) - 6} textAnchor="end" className="fill-muted text-[11px]">
        {`${peak.tflops} TFLOP/s, ridge at ${Math.round(ridge)}`}
      </text>
    </g>
  );
}

const secondAxis = fitAxis(secondModel, 500, "output tokens/s");
const second = (id: string, batch: number) => valueAt(secondModel, id, batch);
const fp8Axis = fitAxis(fp8WeightRates, 500, "output tokens/s");
const rate = (id: string, batch: number) => {
  const v = fp8WeightRates.find((s) => s.id === id)?.values[fp8WeightBatches.indexOf(batch)];
  if (v === undefined) throw new Error(`no ${id} weights run at max batch ${batch}`);
  return v;
};

const ms1 = (v: number) => `${n(v, 1)} ms`;
const sec = (v: number) => `${n(v, 1)} s`;
const pick3 = (series: Series[], i: number, label: (s: Series) => string, digits: number, suffix: string): Stat[] =>
  series.map((s) => ({ label: label(s), value: compareValue(series, s.id, i), digits, suffix }));

type Chapter = { step: StoryStep; figure: ReactNode };

function compareChapters(): Chapter[] {
  const c = compare;
  if (!c) return [];
  const env = c.environment;
  const group = "vLLM and SGLang";
  const cc = concurrency.map(Number);
  const t1 = compareSeries(
    (sy) => concurrency.map((k) => cell(c.t1[sy][k]?.output_throughput)),
    (sy) => concurrency.map((k) => `TPOT p50 ${n(cell(c.t1[sy][k]?.tpot_s_p50, 1e3) ?? 0, 1)} ms`),
  );
  const t2 = compareSeries(
    (sy) => compareRates.map((q) => cell(c.t2[sy][q].goodput)),
    (sy) => compareRates.map((q) => `TTFT p99 ${n(cell(c.t2[sy][q].ttft_s_p99, 1e3) ?? 0)} ms, TPOT p50 ${n(cell(c.t2[sy][q].tpot_s_p50, 1e3) ?? 0, 1)} ms`),
  );
  const rates = compareRates.map(Number);
  const modes: Series[] = [
    { id: "whole", label: "engine, whole prompts", tone: "series-2", values: compareRates.map((q) => prefillMs("whole", (p) => p.t2[q].tpot_s_p50)) },
    ...compareSeries(
      (sy) => compareRates.map((q) => cell(c.t2[sy][q].tpot_s_p50, 1e3)),
      (sy) => compareRates.map((q) => `TTFT p50 ${n(cell(c.t2[sy][q].ttft_s_p50, 1e3) ?? 0)} ms`),
    ),
  ];
  const t3 = compareSeries((sy) => [cell(c.t3[sy], 1e3)]);
  const t4 = compareSeries((sy) => [cell(c.t4[sy].nocache.ttft_s_p50, 1e3), cell(c.t4[sy].default.ttft_s_p50, 1e3)]);
  const t5 = compareSeries((sy) => [cell(c.t5[sy].long_ttft_s, 1e3), cell(c.t5[sy].gap_s_p99, 1e3), cell(c.t5[sy].gap_s_max, 1e3)]);
  const t6 = compareSeries(
    (sy) => [cell(c.t6[sy].peak_running), cell(c.t6[sy].preemptions)],
    (sy) => {
      const note = `${n(cell(c.t6[sy].kv_tokens) ?? 0)} KV tokens, ${n((cell(c.t6[sy].footprint_mib) ?? 0) / 1024, 2)} GiB`;
      return [note, note];
    },
  );
  const t7 = compareSeries((sy) => [cell(c.t7[sy].ready_s), cell(c.t7[sy].load_s), cell(c.t7[sy].graphs_s)]);
  const kv = compareSeries((sy) => [cell(c.t6[sy].kv_tokens)]);
  const last = cc.length - 1;
  const top = rates.length - 1;
  const at = (series: Series[], id: string, i = 0) => compareValue(series, id, i);
  const bars = (series: Series[], groups: string[], axis: Axis, label: string, value: (v: number) => string, xTitle: string) => (
    <RunBars label={label} groups={groups} xTitle={xTitle} yAxis={axis} series={series} heading={(i) => groups[i]} value={value} />
  );
  return [
    {
      step: {
        id: "vs-throughput",
        group,
        title: "throughput at concurrency 1, 4, 16 and 64",
        body: (
          <>
            <p>
              Seven tests put the engine next to vLLM {env.vllm.split(" ")[0]} and SGLang {env.sglang.split(" ")[0]}: one Python client
              streams token ids to all three servers over HTTP, TinyLlama in BF16, 0.7 of the GPU&apos;s memory each, median of{" "}
              {env.runs} runs. The method, the caveats and an eighth test on real chat traffic are in{" "}
              <a href={`${repoUrl}/blob/main/docs/comparison.md`} className="link-underline text-accent">
                docs/comparison.md
              </a>
              .
            </p>
            <p>
              The first: 64 prompt and 64 output tokens per request, output tokens per second with C requests in flight. With one in
              flight the engine makes <Num>{n(at(t1, "engine"), 1)}</Num> tokens/s against <Num>{n(at(t1, "vllm"), 1)}</Num> for vLLM;
              at 64 it makes <Num>{n(at(t1, "engine", last))}</Num> against <Num>{n(at(t1, "vllm", last))}</Num> and{" "}
              <Num>{n(at(t1, "sglang", last))}</Num> for SGLang.
            </p>
          </>
        ),
      },
      figure: (
        <>
          <Legend series={t1} />
          <LineChart
            view="vs-throughput"
            label="Output tokens per second against requests in flight for the engine, vLLM and SGLang"
            xs={cc}
            xAxis={{ kind: "log", min: 0.8, max: 80, ticks: cc, format: String, title: "requests in flight" }}
            yAxis={fitAxis(t1, 1000, "output tokens/s")}
            series={t1}
            heading={(i) => `${cc[i]} in flight`}
            value={(v) => `${v.toFixed(1)} tok/s`}
          />
          <Stats stats={pick3(t1, last, (s) => `${s.label}, 64 in flight`, 0, " tok/s")} />
        </>
      ),
    },
    {
      step: {
        id: "vs-load",
        group,
        title: "serving under load",
        body: (
          <p>
            Poisson arrivals, 16 to 512 prompt and 16 to 256 output tokens. Goodput counts the requests per second with TTFT at most{" "}
            {c.slo.ttft_ms} ms and TPOT at most {c.slo.tpot_ms} ms; hover a rate for the tail TTFT and the median TPOT. At {rates[top]} requests/s offered the
            engine&apos;s goodput is <Num>{n(at(t2, "engine", top), 2)}</Num>, vLLM&apos;s <Num>{n(at(t2, "vllm", top), 2)}</Num> and
            SGLang&apos;s <Num>{n(at(t2, "sglang", top), 2)}</Num>.
          </p>
        ),
      },
      figure: (
        <>
          <Legend series={t2} />
          <LineChart
            view="vs-load"
            label="Goodput against offered load for the engine, vLLM and SGLang"
            xs={rates}
            xAxis={{ kind: "linear", min: 0.5, max: rates[top] + 0.5, ticks: rates, format: String, title: "offered load (requests per second, Poisson)" }}
            yAxis={fitAxis(t2, 2, `goodput (requests/s meeting TTFT ${c.slo.ttft_ms} ms, TPOT ${c.slo.tpot_ms} ms)`)}
            series={t2}
            heading={(i) => `${rates[i]} requests/s offered`}
            value={(v) => `${v.toFixed(2)} req/s`}
          />
          <Stats stats={pick3(t2, top, (s) => `${s.label}, at ${rates[top]}`, 2, " req/s")} />
        </>
      ),
    },
    {
      step: {
        id: "vs-chunked",
        group,
        title: "whole prompts against chunks",
        body: (
          <>
            <p>
              The same load, the engine against itself. Until Dec 15 a prompt had a step of its own; now a step holds at most 512
              tokens, decode rows first and prompts in chunks beside them.
            </p>
            <p>
              At {rates[top]} requests/s the median time per token goes from <Num>{ms1(at(modes, "whole", top))}</Num> to{" "}
              <Num>{ms1(at(modes, "engine", top))}</Num>, still far from vLLM&apos;s <Num>{ms1(at(modes, "vllm", top))}</Num>: most of that
              distance is the decode step, not the scheduling. What chunks fix is the stall. When a 1,917-token prompt arrives while 15
              requests decode, their longest wait for a token falls from <Num>{n(prefillMs("whole", (p) => p.t5.gap_s_max))} ms</Num> to{" "}
              <Num>{n(prefillMs("chunked", (p) => p.t5.gap_s_max))} ms</Num>, and the long prompt&apos;s own first token comes later,{" "}
              <Num>{n(prefillMs("chunked", (p) => p.t5.long_ttft_s))}</Num> against <Num>{n(prefillMs("whole", (p) => p.t5.long_ttft_s))} ms</Num>.
            </p>
          </>
        ),
      },
      figure: (
        <>
          <Legend series={modes} />
          <LineChart
            view="vs-chunked"
            label="Median time per output token against offered load for the engine with whole prompts and with chunks, vLLM and SGLang"
            xs={rates}
            xAxis={{ kind: "linear", min: 0.5, max: rates[top] + 0.5, ticks: rates, format: String, title: "offered load (requests per second, Poisson)" }}
            yAxis={fitAxis(modes, 5, "TPOT p50 (ms)")}
            series={modes}
            heading={(i) => `${rates[i]} requests/s offered`}
            value={(v) => ms1(v)}
          />
          <Stats
            stats={[
              { label: `whole prompts, at ${rates[top]}`, value: at(modes, "whole", top), digits: 1, suffix: " ms" },
              { label: `chunks, at ${rates[top]}`, value: at(modes, "engine", top), digits: 1, suffix: " ms" },
              { label: `vLLM, at ${rates[top]}`, value: at(modes, "vllm", top), digits: 1, suffix: " ms" },
            ]}
          />
        </>
      ),
    },
    {
      step: {
        id: "vs-long-prompt",
        group,
        title: "a long prompt",
        body: (
          <p>
            Time to the first token of a 2,040-token prompt, one request at a time: all prefill, no batching. The engine takes{" "}
            <Num>{ms1(at(t3, "engine"))}</Num>, vLLM <Num>{ms1(at(t3, "vllm"))}</Num> and SGLang <Num>{ms1(at(t3, "sglang"))}</Num>.
          </p>
        ),
      },
      figure: (
        <>
          <BarLegend series={t3} />
          {bars(t3, ["2,040-token prompt"], fitAxis(t3, 50, "TTFT (ms)"), "Time to first token of a 2,040-token prompt for the engine, vLLM and SGLang", ms1, "one request at a time")}
          <Stats stats={pick3(t3, 0, (s) => s.label, 1, " ms")} />
        </>
      ),
    },
    {
      step: {
        id: "vs-prefix",
        group,
        title: "a shared system prompt",
        body: (
          <p>
            32 requests at 2 per second sharing a 1,024-token prefix, each with 64 tokens of its own, with each server&apos;s prefix cache
            off and on. With the cache on, the median TTFT is <Num>{ms1(at(t4, "engine", 1))}</Num> for the engine,{" "}
            <Num>{ms1(at(t4, "vllm", 1))}</Num> for vLLM and <Num>{ms1(at(t4, "sglang", 1))}</Num> for SGLang, against{" "}
            <Num>{ms1(at(t4, "engine", 0))}</Num>, <Num>{ms1(at(t4, "vllm", 0))}</Num> and <Num>{ms1(at(t4, "sglang", 0))}</Num> without it.
          </p>
        ),
      },
      figure: (
        <>
          <BarLegend series={t4} />
          {bars(t4, ["cache off", "cache on"], fitAxis(t4, 25, "TTFT p50 (ms)"), "Median time to first token with the prefix cache off and on for the engine, vLLM and SGLang", ms1, "prefix cache")}
          <Stats stats={pick3(t4, 1, (s) => `${s.label}, cache on`, 1, " ms")} />
        </>
      ),
    },
    {
      step: {
        id: "vs-mid-answer",
        group,
        title: "a long prompt arriving mid-answer",
        body: (
          <p>
            A 1,917-token prompt arrives while 15 short requests decode, with a token budget of 512 in all three, and the short
            requests&apos; tokens are timed. The largest gap between two of their tokens is <Num>{ms1(at(t5, "engine", 2))}</Num> for the
            engine, <Num>{ms1(at(t5, "vllm", 2))}</Num> for vLLM and <Num>{ms1(at(t5, "sglang", 2))}</Num> for SGLang.
          </p>
        ),
      },
      figure: (
        <>
          <BarLegend series={t5} />
          {bars(t5, ["long prompt TTFT", "gap p99", "largest gap"], fitAxis(t5, 50, "ms"), "Long prompt TTFT and the gaps between the short requests' tokens for the engine, vLLM and SGLang", ms1, "while 15 short requests decode")}
          <Stats stats={pick3(t5, 2, (s) => `${s.label}, largest gap`, 0, " ms")} />
        </>
      ),
    },
    {
      step: {
        id: "vs-running",
        group,
        title: "requests running at once",
        body: (
          <p>
            192 requests of 1,536 prompt and 256 output tokens arrive at once, with room for 256 sequences and 0.7 of the memory. The
            engine fits <Num>{n(at(kv, "engine"))}</Num> KV tokens and runs up to <Num>{n(at(t6, "engine"))}</Num> requests together,
            vLLM <Num>{n(at(kv, "vllm"))}</Num> and <Num>{n(at(t6, "vllm"))}</Num>, SGLang <Num>{n(at(kv, "sglang"))}</Num> and{" "}
            <Num>{n(at(t6, "sglang"))}</Num>. Hover for each one&apos;s VRAM.
          </p>
        ),
      },
      figure: (
        <>
          <BarLegend series={t6} />
          {bars(t6, ["peak running", "preemptions"], fitAxis(t6, 20, "requests"), "Peak running requests and preemptions for the engine, vLLM and SGLang", (v) => n(v), "192 requests at once")}
          <Stats stats={kv.map((s) => ({ label: `${s.label}, KV tokens`, value: compareValue(kv, s.id, 0), digits: 0 }))} />
        </>
      ),
    },
    {
      step: {
        id: "vs-startup",
        group,
        title: "startup",
        body: (
          <p>
            Launch to the first answered request, with warm compile caches; weights and graph times come from each server&apos;s log.
            The engine is ready in <Num>{sec(at(t7, "engine"))}</Num>, vLLM in <Num>{sec(at(t7, "vllm"))}</Num> and SGLang in{" "}
            <Num>{sec(at(t7, "sglang"))}</Num>.
          </p>
        ),
      },
      figure: (
        <>
          <BarLegend series={t7} />
          {bars(t7, ["ready", "weights", "graphs and compile"], fitAxis(t7, 10, "seconds"), "Startup, weight loading and graph capture times for the engine, vLLM and SGLang", sec, "launch to first answer")}
          <Stats stats={pick3(t7, 0, (s) => `${s.label}, ready`, 1, " s")} />
        </>
      ),
    },
  ];
}


const rebuilt = [
  { what: "benchmark CSVs", where: "results/*_summary.csv" },
  { what: "three decode step profiles", where: "eager, CUDA Graphs, batch 16" },
  { what: "the roofline", where: "scripts/roofline.py" },
  { what: "generated parts of results.md", where: "tables and charts" },
];

function benchStats(metric: "tps" | "tpot"): Stat[] {
  if (metric === "tps") {
    return [
      { label: "16 over 1", value: tps("engine_graphs", 16) / tps("engine_graphs", 1), digits: 1, suffix: "x" },
      { label: "over llama.cpp at 16", value: tps("engine_graphs", 16) / tps("llamacpp", 16), digits: 2, suffix: "x" },
      { label: "over HF at 16", value: tps("engine_graphs", 16) / tps("hf", 16), digits: 1, suffix: "x" },
    ];
  }
  return [
    { label: "graphs, batch 1", value: ms("engine_graphs", 1), digits: 2, suffix: " ms" },
    { label: "llama.cpp, batch 1", value: ms("llamacpp", 1), digits: 2, suffix: " ms" },
    { label: "HF, batch 1", value: ms("hf", 1), digits: 2, suffix: " ms" },
  ];
}

function profileStats(second: "graphs" | "b16"): Stat[] {
  if (second === "graphs") {
    return [
      { label: "span, eager", value: eager.span / 1000, digits: 2, suffix: " ms" },
      { label: "span, graphs", value: graphs.span / 1000, digits: 2, suffix: " ms" },
      { label: "idle, graphs", value: graphs.idlePct, digits: 1, suffix: "%" },
    ];
  }
  return [
    { label: "span, batch 16", value: b16.span / 1000, digits: 2, suffix: " ms" },
    { label: "attention, batch 16", value: segmentUs(b16, "attention") / 1000, digits: 2, suffix: " ms" },
    { label: "idle, batch 16", value: b16.idlePct, digits: 1, suffix: "%" },
  ];
}

function SloLine({ sx, sy }: { sx: (v: number) => number; sy: (v: number) => number }) {
  return (
    <g className="pointer-events-none">
      <line x1={sx(0.5)} x2={sx(8.5)} y1={sy(slo)} y2={sy(slo)} className="stroke-muted" strokeWidth={1} strokeDasharray="3 3" />
      <text x={sx(0.5) + 4} y={sy(slo) - 5} className="fill-muted text-[11px]">
        {`SLO ${slo} ms`}
      </text>
    </g>
  );
}

function View({ step }: { step: number }) {
  const chapter = chapters.find((c) => c.step.id === views[step]);
  if (chapter) return chapter.figure;
  switch (views[step]) {
    case "goodput":
      return (
        <>
          <Legend series={goodputSeries} />
          <LineChart
            view="goodput"
            label="Goodput against offered load for the engine with and without a token budget and for vLLM"
            xs={loadRates}
            xAxis={qpsAxis}
            yAxis={goodputAxis}
            series={goodputSeries}
            heading={(i) => `${loadRates[i]} requests/s offered`}
            value={(v) => `${v.toFixed(2)} req/s`}
          />
          <Stats
            stats={[
              { label: "whole prompts, peak", value: whole.value, digits: 2, suffix: " req/s" },
              { label: `budget ${chunkBudget}, peak`, value: chunked.value, digits: 2, suffix: " req/s" },
              { label: "vLLM, peak", value: vllm.value, digits: 2, suffix: " req/s" },
            ]}
          />
        </>
      );
    case "tail":
      return (
        <>
          <Legend series={ttftTailSeries} />
          <LineChart
            view="tail"
            label="Tail time to first token against offered load for the engine with and without a token budget and for vLLM"
            xs={loadRates}
            xAxis={qpsAxis}
            yAxis={ttftAxis}
            series={ttftTailSeries}
            heading={(i) => `${loadRates[i]} requests/s offered`}
            value={(v) => `${n(v)} ms`}
            underlay={(sx, sy) => <SloLine sx={sx} sy={sy} />}
          />
          <Stats
            stats={[
              { label: `largest gap at ${gapAt}, whole`, value: largestGap("engine", gapAt), digits: 0, suffix: " ms" },
              { label: `at ${gapAt}, budget ${chunkBudget}`, value: largestGap("chunked", gapAt), digits: 0, suffix: " ms" },
              { label: `TTFT p99 at ${gapAt}, vLLM`, value: loadValue(ttftTailSeries, "vllm", gapAt), digits: 0, suffix: " ms" },
            ]}
          />
        </>
      );
    case "qwen":
      return (
        <>
          <Legend series={secondModel} />
          <LineChart
            view="qwen"
            label="Output tokens per second against max batch for Qwen2.5-1.5B and TinyLlama, both with CUDA Graphs"
            xs={batchSizes}
            xAxis={batchAxis}
            yAxis={secondAxis}
            series={secondModel}
            heading={(i) => `max batch ${batchSizes[i]}`}
            value={(v) => `${v.toFixed(1)} tok/s`}
          />
          <Stats
            stats={[
              { label: "Qwen2.5, batch 1", value: second("qwen", 1), digits: 1, suffix: " tok/s" },
              { label: "Qwen2.5, batch 16", value: second("qwen", 16), digits: 1, suffix: " tok/s" },
              { label: "argmax match with HF", value: secondModelMatch.qwen, digits: 2, suffix: "%" },
            ]}
          />
        </>
      );
    case "fp8-weights":
      return (
        <>
          <BarLegend series={fp8WeightRates} />
          <RunBars
            label="Output tokens per second against max batch with the weights in FP8 and in BF16"
            groups={fp8WeightBatches.map(String)}
            xTitle="max batch (concurrent requests)"
            yAxis={fp8Axis}
            series={fp8WeightRates}
            heading={(i) => `max batch ${fp8WeightBatches[i]}`}
            value={(v) => `${v.toFixed(1)} tok/s`}
          />
          <Stats
            stats={[
              { label: "per token at batch 1, FP8", value: fp8WeightCost.token.fp8, digits: 2, suffix: " ms" },
              { label: "FP8 over BF16, batch 64", value: rate("fp8", 64) / rate("bf16", 64), digits: 2, suffix: "x" },
              { label: "argmax match with HF, FP8", value: fp8WeightCost.match.fp8, digits: 2, suffix: "%" },
            ]}
          />
        </>
      );
    case "runs":
      return (
        <>
          <BarLegend series={runSeries} />
          <RunBars
            label="Output tokens per second at every max batch for four systems, with the median time per output token of each run"
            groups={batchSizes.map(String)}
            xTitle="max batch (concurrent requests)"
            yAxis={tpsAxis}
            series={runSeries}
            heading={(i) => `max batch ${batchSizes[i]}`}
            value={(v) => `${v.toFixed(1)} tok/s`}
          />
          <Stats
            stats={[
              { label: "graphs, batch 16", value: tps("engine_graphs", 16), digits: 1, suffix: " tok/s" },
              { label: "llama.cpp, batch 16", value: tps("llamacpp", 16), digits: 1, suffix: " tok/s" },
              { label: "HF, batch 16", value: tps("hf", 16), digits: 1, suffix: " tok/s" },
            ]}
          />
        </>
      );
    case "reproduce":
      return (
        <div className="flex h-full flex-col justify-center gap-4 text-[11px]">
          <pre className="rounded border border-border bg-bg p-3 font-mono text-sm text-text">
            <span className="text-muted">$ </span>scripts/reproduce.sh
          </pre>
          <ul className="space-y-2">
            {rebuilt.map((r) => (
              <li key={r.what} className="flex items-baseline justify-between gap-4 border-b border-border pb-2">
                <span className="text-text">{r.what}</span>
                <span className="text-muted">{r.where}</span>
              </li>
            ))}
          </ul>
          <Stats
            stats={[
              { label: "commands", value: 1, digits: 0 },
              { label: "about", value: 10, digits: 0, suffix: " min" },
              { label: "systems measured", value: throughput.length, digits: 0 },
            ]}
          />
        </div>
      );
    case "score":
      return <Scoreboard criteria={scoreboard} />;
    case "bench": {
      const metric = step === 1 ? "tps" : "tpot";
      const series = metric === "tps" ? throughput : tpot;
      return (
        <>
          <Legend series={series} />
          <LineChart
            view={metric}
            label={metric === "tps" ? "Output tokens per second against max batch for four systems" : "Median time per output token against max batch for four systems"}
            xs={batchSizes}
            xAxis={batchAxis}
            yAxis={metric === "tps" ? tpsAxis : tpotAxis}
            series={series}
            heading={(i) => `max batch ${batchSizes[i]}`}
            value={(v) => (metric === "tps" ? `${v.toFixed(1)} tok/s` : `${v.toFixed(2)} ms`)}
          />
          <Stats stats={benchStats(metric)} />
        </>
      );
    }
    case "context":
      return (
        <>
          <Legend series={contextTpot} />
          <LineChart
            view="context"
            label="Time per output token at batch 1 against prompt length, with and without split attention and CUDA Graphs"
            xs={contextPrompts}
            xAxis={contextAxis}
            yAxis={contextY}
            series={contextTpot}
            heading={(i) => `prompt ${n(contextPrompts[i])} tokens, ${splitsAt[i]} ${splitsAt[i] === 1 ? "split" : "splits"}`}
            value={(v) => `${v.toFixed(2)} ms`}
          />
          <Stats
            stats={[
              { label: `graphs, v2, ${n(longest)}`, value: ctx("graphs-v2", longest), digits: 2, suffix: " ms" },
              { label: `graphs, split, ${n(longest)}`, value: ctx("graphs-split", longest), digits: 2, suffix: " ms" },
              { label: "faster", value: ctx("graphs-v2", longest) / ctx("graphs-split", longest), digits: 1, suffix: "x" },
            ]}
          />
        </>
      );
    case "profile": {
      const second = step === 4 ? "graphs" : "b16";
      return (
        <>
          <GroupLegend groups={second === "graphs" ? ["gemm", "attention", "other", "graph", "idle"] : ["gemm", "attention", "other", "idle"]} />
          <StepBars rows={[eager, stepRows[second]]} />
          <Stats stats={profileStats(second)} />
        </>
      );
    }
    default:
      return (
        <>
          <Legend series={roofline} />
          <LineChart
            view="roof"
            label="Whole decode steps of each system on a roofline of the measured bandwidth and compute ceilings"
            xs={roofIntensity}
            xAxis={intensityAxis}
            yAxis={flopsAxis}
            series={roofline}
            heading={(i) => `${roofRows[i]} ${roofRows[i] === 1 ? "row" : "rows"}, ${roofIntensity[i].toFixed(1)} FLOP/byte`}
            value={(v) => `${v.toFixed(2)} TFLOP/s`}
            underlay={(sx, sy) => <Roof sx={sx} sy={sy} />}
          />
          <Stats
            stats={[
              { label: "graphs at 16, % of roof", value: roofPct("engine_graphs", 16), digits: 0, suffix: "%" },
              { label: "llama.cpp, at 16", value: roofPct("llamacpp", 16), digits: 0, suffix: "%" },
              { label: "HF, at 16", value: roofPct("hf", 16), digits: 0, suffix: "%" },
            ]}
          />
        </>
      );
  }
}

function ResultsFigure({ step }: { step: number }) {
  const reduced = usePrefersReducedMotion();
  return (
    <div className="grid h-full">
      <AnimatePresence>
        <motion.div
          key={views[step]}
          data-view={views[step]}
          className="col-start-1 row-start-1 flex min-h-0 min-w-0 flex-col gap-2 tabular-nums text-xs"
          initial={{ opacity: 0 }}
          animate={{ opacity: 1 }}
          exit={{ opacity: 0 }}
          transition={{ duration: reduced ? 0 : 0.35 }}
        >
          <View step={step} />
        </motion.div>
      </AnimatePresence>
    </div>
  );
}

function Source({ p }: { p: Provenance }) {
  const line = "overflow-x-auto whitespace-nowrap md:overflow-visible md:whitespace-normal";
  return (
    <>
      <div className={line}>{`${p.gpu} · commit ${p.commit} · ${p.date}`}</div>
      <div className={line}>{`source: ${p.source}`}</div>
      <div className={clsx(line, "mt-1")}>
        reproduce: <code className="text-text">{p.command}</code>
      </div>
    </>
  );
}


function Story({ to, children }: { to: string; children: ReactNode }) {
  return (
    <Link href={to} className="link-underline text-accent">
      {children}
    </Link>
  );
}

const Num = ({ children }: { children: ReactNode }) => <span className="text-text">{children}</span>;

const chapters = compareChapters();

const views = ["score", "bench", "bench", "context", "profile", "profile", "roof", "goodput", "tail", ...chapters.map((c) => c.step.id), "qwen", "fp8-weights", "runs", "reproduce"];

const sources: Provenance[] = [
  benchRun,
  benchRun,
  benchRun,
  contextRun,
  profileRun,
  profileB16Run,
  { ...benchRun, source: "results.md, Roofline (scripts/roofline.py)" },
  loadProvenance,
  loadProvenance,
  ...chapters.map(() => compareRun ?? benchRun),
  secondModelRun,
  fp8WeightProvenance,
  benchRun,
  benchRun,
];

const runSeries: Series[] = throughput.map((s) => ({
  ...s,
  notes: s.values.map((_, i) => {
    const t = tpot.find((x) => x.id === s.id)?.values[i];
    return t === undefined ? undefined : `${t.toFixed(2)} ms per token`;
  }),
}));

const steps: StoryStep[] = [
  {
    id: "scoreboard",
    title: "the scoreboard",
    body: (
      <>
        <p>
          The engine had five criteria to meet before it counted as done: match HuggingFace&apos;s outputs, read the weights at
          a good share of the memory bandwidth at batch 1, gain at least 5x from serving 16 requests at once, explain every
          kernel with a before and after profile, and rebuild every number here from one command.
        </p>
        <p>
          All four measured criteria are met. The one with a footnote is free-running generation: {nearTies ? `${nearTies.exact} of ${nearTies.total}` : "most"} prompts match HuggingFace token for token, and the
          others part ways at a near tie, where HuggingFace&apos;s own top two logits are at most 2 BF16 ulps apart, so a
          rounding difference picks the other token and the rest of the text follows it.
        </p>
      </>
    ),
  },
  {
    id: "throughput",
    title: "tokens per second",
    body: (
      <>
        <p>
          The benchmark sends {workload.split(",")[0]} and lets each system run at most 1 to 16 of them at a time. At batch 1
          the engine with CUDA Graphs makes <Num>{n(tps("engine_graphs", 1), 1)}</Num> tokens/s; at 16 it makes{" "}
          <Num>{n(tps("engine_graphs", 16), 1)}</Num>, since one read of the weights now serves 16 tokens.
        </p>
        <p>
          llama.cpp is the baseline that matters, a mature engine running the same BF16 weights. It stays close up to
          batch 8 and falls behind at 16 (<Num>{n(tps("llamacpp", 16), 1)}</Num> tokens/s). HuggingFace transformers, a
          plain PyTorch decode loop, is far below both. The engine admits new requests into a running batch
          (see <Story to="/kernels/serving">how many requests fit</Story>); the baselines run static batches, so this compares serving,
          not only kernels.
        </p>
      </>
    ),
  },
  {
    id: "tpot",
    title: "time per token",
    body: (
      <>
        <p>
          The same runs, read as the median time between two output tokens of one request. At batch 1 the engine with
          graphs takes <Num>{n(ms("engine_graphs", 1), 2)} ms</Num> against <Num>{n(ms("llamacpp", 1), 2)} ms</Num> for
          llama.cpp. Each token has to read every weight once, so this number is mostly memory bandwidth.
        </p>
        <p>
          It barely moves with the batch: <Num>{n(ms("engine_graphs", 16), 2)} ms</Num> at 16, because the extra rows add
          arithmetic, not weight reads. CUDA Graphs take <Num>{n(ms("engine", 1) - ms("engine_graphs", 1), 2)} ms</Num> off every token at batch 1 by removing the gaps
          between kernel launches (<Story to="/kernels/cuda-graphs">CUDA Graphs</Story>).
        </p>
      </>
    ),
  },
  {
    id: "context",
    title: "long prompts",
    body: (
      <>
        <p>
          The benchmark above uses 64-token prompts, where attention is a small part of the step. At a{" "}
          {n(longest)}-token prompt it is not: with one block per attention head the GPU runs {v2Blocks} blocks and leaves most of
          its SMs idle, and the time per token rises to <Num>{n(ctx("eager-v2", longest), 2)} ms</Num>.
        </p>
        <p>
          Split attention cuts each row&apos;s context into up to {Math.max(...splitsAt)} parts that run side by side and merges them (
          <Story to="/kernels/split-attention">split attention</Story>). With one CUDA graph captured per split count, the
          time per token at {n(longest)} tokens drops from <Num>{n(ctx("graphs-v2", longest), 2)}</Num> to{" "}
          <Num>{n(ctx("graphs-split", longest), 2)} ms</Num>, close to the short-prompt figure. These runs come from the
          profiling notes, not from the benchmark script.
        </p>
      </>
    ),
  },
  {
    id: "step",
    title: "inside a batch-1 step",
    body: (
      <>
        <p>
          Nsight Systems splits a decode step by op. The five cuBLAS matrix products take most of it; gate/up alone is{" "}
          <Num>{n(segmentUs(eager, "gate_up"), 1)} µs</Num>. They already read memory at {gemmRoofRange.min} to {gemmRoofRange.max}% of the measured peak (
          <Story to="/kernels/gemm">GEMM</Story>), so the place to gain was not the arithmetic.
        </p>
        <p>
          Launched one by one, the GPU sits idle for <Num>{eager.idlePct}%</Num> of the step, in {eager.gaps} gaps over {eager.gapUs} µs.
          Replayed from a CUDA graph, the same {graphs.kernels} kernels run with{" "}
          <Num>{graphs.idlePct}%</Num> idle, and the step shrinks from <Num>{n(eager.span)}</Num> to{" "}
          <Num>{n(graphs.span)} µs</Num>.
        </p>
      </>
    ),
  },
  {
    id: "batch16",
    title: "sixteen rows in one step",
    body: (
      <>
        <p>
          With 16 requests in the step, the matrix products take almost the same time as for one:{" "}
          <Num>{n(segmentUs(b16, "gate_up"), 1)} µs</Num> for gate/up against <Num>{n(segmentUs(eager, "gate_up"), 1)}</Num>. Each
          weight byte is read once and used 16 times.
        </p>
        <p>
          Attention is different: every row reads its own keys and values, so it grows from{" "}
          <Num>{n(segmentUs(eager, "attention"), 1)}</Num> to <Num>{n(segmentUs(b16, "attention"), 1)} µs</Num> and becomes the{" "}
          {ordinals[opRank(b16, "attention")] ?? `number ${opRank(b16, "attention")}`} biggest op, against the{" "}
          {ordinals[opRank(eager, "attention")] ?? `number ${opRank(eager, "attention")}`} at batch 1. With 16 equal rows the
          engine runs the <Story to="/kernels/grouped-attention">grouped kernel</Story>, whose query heads share one read of
          their group&apos;s keys and values; in the sweep past 16 rows, v2 spent <Num>{n(v2OverGrouped16, 1)}</Num> times as
          long in attention for the same 16 rows.
        </p>
      </>
    ),
  },
  {
    id: "roofline",
    title: "against the roof",
    body: (
      <>
        <p>
          A roofline places each whole decode step by FLOPs per byte of memory traffic and by speed, under two ceilings
          measured on this GPU: {peak.gbs} GB/s of bandwidth and {peak.tflops} TFLOP/s of BF16 matrix math. Every system sits
          on the bandwidth slope, far left of the ridge at {Math.round(ridge)} FLOP/byte, so none of them is limited by
          arithmetic.
        </p>
        <p>
          The question is how close each gets to the slope. With graphs the engine reaches{" "}
          <Num>{roofPct("engine_graphs", 1)}%</Num> of it at batch 1 and <Num>{roofPct("engine_graphs", 16)}%</Num> at 16,
          against <Num>{roofPct("llamacpp", 16)}%</Num> for llama.cpp and <Num>{roofPct("hf", 16)}%</Num> for HuggingFace.
          The op by op version is on the <Story to="/kernels/gemm">GEMM</Story> page.
        </p>
      </>
    ),
  },
  {
    id: "load",
    title: "under load",
    body: (
      <>
        <p>
          A real server does not get its requests all at once. Here 120 requests of 16 to 512 prompt tokens arrive as a
          Poisson process at 1 to 8 per second, at most 16 run together, and goodput counts the requests per second whose
          first token came within 500 ms and whose tokens came no more than 50 ms apart on average.
        </p>
        <p>
          With whole-prompt steps the engine peaks at <Num>{n(whole.value, 2)}</Num> requests/s at {whole.qps} offered. A
          token budget of {chunkBudget} (<Story to="/kernels/chunked-prefill">chunked prefill</Story>) lifts that to{" "}
          <Num>{n(chunked.value, 2)}</Num>, and it holds up better past the peak. vLLM, on the same token ids and arrival
          times, reaches <Num>{n(vllm.value, 2)}</Num> at {vllm.qps}.
        </p>
      </>
    ),
  },
  {
    id: "tail",
    title: "the first token, and the wait between tokens",
    body: (
      <>
        <p>
          A prompt in a whole-prompt step holds up every running sequence until it is done: at {gapAt} requests/s the
          longest wait between two tokens of one request is <Num>{n(largestGap("engine", gapAt))} ms</Num>. With at most{" "}
          {chunkBudget} tokens per step, decode rows first and prompts in chunks, it is <Num>{n(largestGap("chunked", gapAt))} ms</Num>, and
          the tail TTFT drops from <Num>{n(loadValue(ttftTailSeries, "engine", gapAt))}</Num> to{" "}
          <Num>{n(loadValue(ttftTailSeries, "chunked", gapAt))} ms</Num>.
        </p>
        <p>
          vLLM&apos;s tail stays at <Num>{n(loadValue(ttftTailSeries, "vllm", gapAt))} ms</Num>. Past its peak the
          engine&apos;s queue grows whatever the budget: chunks move prefill work between steps but do not shrink it, and
          with the <Story to="/kernels/flash-prefill">FlashAttention prefill</Story> kernel prefill is the smaller part of a loaded run. The rest of the gap is the decode step at a batch of 16, not scheduling.
        </p>
      </>
    ),
  },
  ...chapters.map((c) => c.step),
  {
    id: "second-model",
    title: "a second model",
    body: (
      <>
        <p>
          The same engine and kernels running Qwen2.5-1.5B, whose head is 128 wide instead of 64, whose projections have a bias and whose output head
          is the embedding table. It makes <Num>{n(second("qwen", 1), 1)}</Num> tokens/s at batch 1 and{" "}
          <Num>{n(second("qwen", 16), 1)}</Num> at 16, against <Num>{n(second("tinyllama", 1), 1)}</Num> and{" "}
          <Num>{n(second("tinyllama", 16), 1)}</Num> for TinyLlama in the same session: each step has half again as many bytes of weights to read.
        </p>
        <p>
          It also found a mistake. The attention kernels rounded each score to BF16, as HuggingFace&apos;s eager attention does, and
          Qwen&apos;s scores are too large for that. Rounded, HuggingFace&apos;s own BF16 run picks the FP32 run&apos;s token{" "}
          <Num>{n(scoreRounding.rounded, 1)}%</Num> of the time; kept in FP32, <Num>{n(scoreRounding.kept, 1)}%</Num>. The engine
          now keeps them, and matches HuggingFace on <Num>{n(secondModelMatch.qwen, 2)}%</Num> of Qwen&apos;s tokens.
        </p>
      </>
    ),
  },
  {
    id: "fp8-weights",
    title: "weights in one byte",
    body: (
      <>
        <p>
          At batch 1 a token waits for one read of every weight. Stored in FP8 the weights are half the bytes, and each token after the first
          takes <Num>{n(fp8WeightCost.token.fp8, 2)}</Num> ms instead of <Num>{n(fp8WeightCost.token.bf16, 2)}</Num>.
        </p>
        <p>
          More than one row turns it around. The tensor cores do the BF16 products, and the FP8 kernel runs on the ordinary cores. A 2,000-token
          prompt waits <Num>{n(fp8WeightCost.firstToken.fp8)}</Num> ms for its first token, not <Num>{n(fp8WeightCost.firstToken.bf16)}</Num>. The
          bars include 128-token prompts, so BF16 wins every group: <Num>{n(rate("fp8", 1), 1)}</Num> tokens/s against{" "}
          <Num>{n(rate("bf16", 1), 1)}</Num> at batch 1, and <Num>{n(rate("fp8", 64), 1)}</Num> against <Num>{n(rate("bf16", 64), 1)}</Num> at 64.
        </p>
        <p>
          The rounding costs little. TinyLlama picks HuggingFace&apos;s token <Num>{n(fp8WeightCost.match.fp8, 2)}%</Num> of the time instead
          of <Num>{n(fp8WeightCost.match.bf16, 2)}%</Num>, and its perplexity on WikiText-2 is <Num>{n(fp8WeightCost.perplexity.fp8, 2)}</Num> against{" "}
          <Num>{n(fp8WeightCost.perplexity.bf16, 2)}</Num>. BF16 stays the default (<Story to="/kernels/quantization">quantization</Story>).
        </p>
      </>
    ),
  },
  {
    id: "runs",
    title: "every run",
    body: (
      <>
        <p>
          All four systems side by side at every max batch: output tokens per second for each. Hover or focus a batch for its median time per output token too. Workload: {workload}.
        </p>
        <p>
          At batch 16 the engine with CUDA Graphs makes <Num>{n(tps("engine_graphs", 16), 1)}</Num> tokens/s, llama.cpp{" "}
          <Num>{n(tps("llamacpp", 16), 1)}</Num> and HuggingFace <Num>{n(tps("hf", 16), 1)}</Num>.
        </p>
      </>
    ),
  },
  {
    id: "reproduce",
    title: "reproduce",
    body: (
      <>
        <p>
          One script rebuilds the benchmark CSVs, the three decode step profiles, the roofline and the generated parts of
          results.md, in about 10 minutes, plugged in and with no other GPU program running.
        </p>
        <p>
          Every number on this page is read from <code className="font-mono text-text">results/</code> and results.md when
          the site is built, so a fresh run changes the charts with it.
        </p>
      </>
    ),
  },
];

export function ResultsStory() {
  return <StickyStory morph steps={steps} figure={(i) => <ResultsFigure step={i} />} caption={(i) => <Source p={sources[i]} />} />;
}
