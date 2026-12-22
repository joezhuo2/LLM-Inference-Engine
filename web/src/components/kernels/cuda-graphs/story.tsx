"use client";

import { published } from "@/content/published";
import { bigSide, engineSide, scaleQuantities, scaleSources } from "@/content/scale";
import { about, num } from "@/lib/round";
import NumberFlow from "@number-flow/react";
import Link from "next/link";
import { motion } from "motion/react";
import { useState } from "react";
import { chapterNumber } from "@/content/book-order";
import { changeWords, longPrompt, padding, sweepAfterKnee, sweepKnee, sweepOps, sweepOpsAt, sweepPoints, sweepV2Widest, sweepWidest, twoRuns } from "@/content/kernels/cuda-graphs";
import { measured } from "@/content/kernels/types";
import { launchGaps, modelShape } from "@/lib/data";
import { StickyStory, type StoryStep } from "../sticky-story";
import { Toggle } from "../toggle";
import { useLoop } from "../loop";
import trace from "@/content/kernels/cuda-graphs-trace.json";
import { BucketFigure, buckets, CaptureFigure, EagerTimelineFigure, eagerLayer, GapFigure, graphCount, graphLayer, graphMaxBatch, GraphGridFigure, groupedGraphs, groupedRows, layerIndex, splitCounts, StageFigure, stageRequests, stageRows, SweepFigure, thresholds } from "./figures";
import { expectAnswer, type Prediction, Predict } from "../predict";

const eager = launchGaps("eager");
const replay = launchGaps("graphs");

const splitGraphs = "split-attention-in-cuda-graphs-branch-43";
const longRun = {
  before: twoRuns(splitGraphs, longPrompt, "main graphs"),
  after: twoRuns(splitGraphs, longPrompt, "this branch graphs"),
  eager: twoRuns(splitGraphs, longPrompt, "eager"),
};

const tpot = (system: string, batch: string) => measured("throughput-and-latency", { system, "max batch": batch }, "TPOT p50 ms", 0, "results");

const layerUs = (ks: typeof eagerLayer) => ks[ks.length - 1].end;

const W = 560;
const H = 150;
const x0 = 20;
const lane = 520;
const total = Math.ceil(layerUs(eagerLayer) / 10) * 10 + 10;
const px = (t: number) => (lane * t) / total;
const gemm = new Set(["qkv", "o_proj", "gate_up", "down"]);

const fmtUs = (v: number) => Math.round(v).toLocaleString("en-US");
const kernelSaved = eager.busy_us - replay.busy_us;
const gapSaved = eager.span_us - eager.busy_us - (replay.span_us - replay.busy_us);
const prediction: Prediction = expectAnswer({
  question: "Switch the step from eager to graph. What gets shorter?",
  choices: ["mostly the kernels", "mostly the gaps between them", "both about equally"],
  answer: gapSaved > 2 * kernelSaved ? "mostly the gaps between them" : kernelSaved > 2 * gapSaved ? "mostly the kernels" : "both about equally",
  why: `The profiled step is ${fmtUs(eager.span_us - replay.span_us)} µs shorter with the graph (calculated from the two profiles). The kernels are busy for ${Math.abs(kernelSaved) < 0.02 * eager.busy_us ? "about the same time" : kernelSaved > 0 ? "a little less time" : "a little more time"}; the rest is the wait before each kernel, as the idle share in the readout shows.`,
}, "mostly the gaps between them");

export function ReplayPicker() {
  const [mode, setMode] = useState("eager");
  const [batch, setBatch] = useState("1");
  const { reduced } = useLoop(1);
  const ease = { duration: reduced ? 0 : 0.7, ease: "easeInOut" as const };
  const ks = mode === "eager" ? eagerLayer : graphLayer;
  const end = layerUs(ks);
  const stats = [
    { label: `layer ${layerIndex}, µs`, value: end, digits: 0, cls: mode === "eager" ? "text-warn" : "text-accent" },
    { label: "median gap, µs", value: trace[mode === "eager" ? "eager" : "graphs"].gap_us.p50, digits: 2, cls: mode === "eager" ? "text-warn" : "text-accent" },
    { label: "GPU idle, % of step", value: mode === "eager" ? eager.idle_pct : replay.idle_pct, digits: 1, cls: mode === "eager" ? "text-warn" : "text-accent", suffix: "%" },
  ];
  const e = tpot("engine", batch);
  const g = tpot("engine + graphs", batch);
  return (
    <div className="flex h-full flex-col gap-2 tabular-nums text-xs">
      <Predict {...prediction} />
      <div className="flex flex-wrap gap-x-6 gap-y-2">
        <Toggle label="step" choices={["eager", "graph"]} value={mode} onChange={setMode} />
        <Toggle label="batch" choices={["1", "4", "16"]} value={batch} onChange={setBatch} />
      </div>
      <svg viewBox={`0 0 ${W} ${H}`} className="w-full" role="img" aria-label={`Layer ${layerIndex} of a batch-1 decode step, ${mode === "eager" ? "launched kernel by kernel" : "replayed from a CUDA graph"}: ${Math.round(end)} µs`}>
        <text x={x0} y={16} className="fill-muted text-[11px]">{`layer ${layerIndex} of 22, the same ten kernels, from the two profiles`}</text>
        {ks.map((k, i) => {
          const w = Math.max(1.5, px(eagerLayer[i].end - eagerLayer[i].start));
          return (
            <motion.rect
              key={i}
              x={0}
              y={40}
              width={w}
              height={26}
              rx={2}
              className={gemm.has(k.op) ? "fill-baseline" : "fill-accent"}
              style={{ transformBox: "fill-box", originX: 0 }}
              initial={false}
              animate={{ x: x0 + px(k.start), scaleX: Math.max(1.5, px(k.end - k.start)) / w }}
              transition={ease}
            />
          );
        })}
        {eagerLayer.slice(0, -1).map((k, i) => (
          <motion.rect
            key={`g${i}`}
            x={x0 + px(k.end)}
            y={70}
            width={Math.max(1.5, px(eagerLayer[i + 1].start - k.end))}
            height={5}
            className="fill-warn"
            initial={false}
            animate={{ opacity: mode === "eager" ? 1 : 0 }}
            transition={ease}
          />
        ))}
        <motion.g initial={false} animate={{ x: x0 + px(end) }} transition={ease}>
          <line x1={0} x2={0} y1={32} y2={84} className={mode === "eager" ? "stroke-warn" : "stroke-accent"} strokeWidth={1.25} />
        </motion.g>
        <line x1={x0 + px(layerUs(graphLayer))} x2={x0 + px(layerUs(graphLayer))} y1={88} y2={96} className="stroke-accent" />
        <line x1={x0 + px(layerUs(eagerLayer))} x2={x0 + px(layerUs(eagerLayer))} y1={88} y2={96} className="stroke-warn" />
        <text x={x0 + px(layerUs(graphLayer)) - 4} y={110} textAnchor="end" className="fill-accent text-[10px]">
          graph
        </text>
        <text x={x0 + px(layerUs(eagerLayer)) + 4} y={110} className="fill-warn text-[10px]">
          eager
        </text>
        {[0, 100, 200, 300].map((t) => (
          <text key={t} x={x0 + px(t)} y={136} textAnchor={t === 0 ? undefined : "middle"} className="fill-muted text-[10px]">
            {`${t} µs`}
          </text>
        ))}
      </svg>
      <div className="grid grid-cols-3 gap-x-4 border-t border-border pt-2 tabular-nums">
        {stats.map((r) => (
          <div key={r.label}>
            <div className="text-muted">{r.label}</div>
            <div className={r.cls}>
              <NumberFlow value={r.value} suffix={r.suffix} format={{ minimumFractionDigits: r.digits, maximumFractionDigits: r.digits }} />
            </div>
          </div>
        ))}
      </div>
      <div className="mt-auto grid grid-cols-3 gap-x-4 border-t border-border pt-2 tabular-nums">
        {[
          { label: `batch ${batch} eager, ms`, value: e, cls: "text-text" },
          { label: `batch ${batch} graphs, ms`, value: g, cls: "text-accent" },
          { label: "saved per token, ms", value: e - g, cls: "text-accent" },
        ].map((r) => (
          <div key={r.label}>
            <div className="text-muted">{r.label}</div>
            <div className={r.cls}>
              <NumberFlow value={r.value} format={{ minimumFractionDigits: 2, maximumFractionDigits: 2 }} />
            </div>
          </div>
        ))}
      </div>
    </div>
  );
}

const fmt = (v: number, d = 0) => v.toLocaleString("en-US", { minimumFractionDigits: d, maximumFractionDigits: d });
const saved = ["1", "4", "16"].map((b) => Number((tpot("engine", b) - tpot("engine + graphs", b)).toFixed(2)));
const savedShare = Math.round((100 * saved[0]) / tpot("engine", "1"));
const layersAhead = Math.round(trace.eager.cpu_ahead_us / layerUs(eagerLayer));
const shortKernels = eagerLayer.filter((k) => k.end - k.start < 3).length;
const gateUp = eagerLayer.find((k) => k.op === "gate_up");
if (!gateUp) throw new Error("cuda-graphs: no gate_up kernel in the profiled layer");
const gateUpUs = gateUp.end - gateUp.start;
const shape = modelShape();
const l3 = published.llama3;
const walkedTo = thresholds[thresholds.length - 1].context;
const kneePoint = sweepPoints.find((p) => p.batch === sweepKnee);
const lastPoint = sweepPoints[sweepPoints.length - 1];
if (!kneePoint || kneePoint === lastPoint) throw new Error("cuda-graphs: the batch sweep has no size past its knee");
const afterKnee = Math.round(100 * (lastPoint.graphs / kneePoint.graphs - 1));
const kneeOps = sweepOpsAt(sweepKnee);
const doublings = sweepAfterKnee.map((a) => `${a.batch} rows give ${changeWords(a.tokensPct)} tokens per second, each step ${a.stepTimes.toFixed(1)} times as long`).join("; ");
const list = (values: (number | string)[]) => values.join(", ");

const steps: StoryStep[] = [
  {
    id: "launches",
    title: "the CPU keeps up, the GPU still idles",
    body: (
      <>
        <p>
          A decode step of TinyLlama is {eager.kernels} kernels: the same kernels in every layer, plus the embedding, the last
          norm and the LM head. Run eagerly, the CPU hands each one to the GPU with its own cudaLaunchKernel, which costs
          the CPU a dozen or so microseconds under the profiler. The launches queue up on a stream and the GPU runs them in order.
        </p>
        <p>
          The CPU keeps up easily: in the middle of a step it is well ahead, launching
          kernels several layers further on. And still the GPU is idle for{" "}
          <span className="text-warn">{`${about(eager.idle_pct)}%`}</span> of the step.
        </p>
      </>
    ),
  },
  {
    id: "gaps",
    title: "a gap before every kernel adds up",
    body: (
      <>
        <p>
          Zoomed in, the idle time is a few microseconds before every kernel. Between two kernels launched one by one on a
          stream, the GPU lets the first finish completely, then takes the next launch from the queue and sets up its grid
          before its first block runs. The median gap is{" "}
          <span className="text-warn">{`${about(trace.eager.gap_us.p50)} µs`}</span>, whatever the CPU is doing.
        </p>
        <p>
          A few microseconds is nothing next to a long gate/up GEMV, but a step has hundreds of these
          boundaries, and several of the kernels in a layer run for only a few microseconds. Together they come to{" "}
          <span className="text-warn">{`${about(eager.span_us - eager.busy_us)} µs`}</span> per step. Faster kernels
          would not touch it; fewer launches would.
        </p>
      </>
    ),
  },
  {
    id: "capture",
    title: "record the step once, launch it as one",
    body: (
      <>
        <p>
          A CUDA Graph is the whole sequence of launches recorded once and handed to the GPU as one unit. DecodeGraphs
          records it with stream capture: between cudaStreamBeginCapture and cudaStreamEndCapture, the kernels that
          run_staged launches are not run but added to a graph, each one after the one before it.
        </p>
        <p>
          Instantiating the graph checks it and prepares it for launch, once, at startup. From then on a decode step is
          one cudaGraphLaunch. Capture has rules: nothing may allocate memory or wait for the GPU, which is why every
          graph is captured right after one eager run of the same step, when cuBLAS has already picked and loaded its
          kernels; its workspace is memory the engine gave it up front.
        </p>
      </>
    ),
  },
  {
    id: "stage",
    title: "same addresses, new values",
    body: (
      <>
        <p>
          A graph stores each kernel with the arguments it was captured with: the same pointers, the same grid. A replay
          cannot be told &quot;these are this step&apos;s tokens&quot;. So the step&apos;s inputs go where the graph already
          looks: stage copies the token ids, positions, KV slots, context lengths and block tables into one buffer of the
          runner, outside the graph, and the captured kernels read them there.
        </p>
        <p>
          The arrays sit at offsets that depend on the number of rows, and so does every GEMM&apos;s shape. A batch is padded
          up to the next bucket with rows that write nowhere and attend to nothing, so it replays that bucket&apos;s graph.
          Together {buckets.length} buckets cover every decode batch up to {graphMaxBatch} rows.
        </p>
      </>
    ),
  },
  {
    id: "replay",
    title: "a replay cuts the gaps, not the kernels",
    body: (
      <>
        <p>
          Switch the step on the right: the same kernels, from the two profiles, close up. The median gap drops to{" "}
          <span className="text-accent">{`${about(trace.graphs.gap_us.p50)} µs`}</span>,
          and the GPU is idle for far less of the step. The kernels themselves take
          the same time.
        </p>
        <p>
          Without the profiler the saving is{" "}
          <span className="text-accent">{`${about(saved[0])} ms`}</span> per token at batch 1 and{" "}
          {`${about(saved[2])} ms`} at 16: roughly a fixed amount per step, since every step has the same boundaries. It
          is a bigger share of a token from a lone request than of a token in a full batch. Prefill steps are not graphed.
        </p>
        <p>
          Llama 3 8B on an H100 runs the same kernels in each of {l3.layers} layers instead of {shape.layers}, about {num(l3.layers / shape.layers)} times the boundaries, while reading its weights takes about {num(bigSide.readFloorMs)} ms there against about {num(engineSide.readFloorMs)} ms here, since the H100 reads memory about {num(bigSide.bandwidth / engineSide.bandwidth)} times faster. If the gaps were as long there, they would be a larger share of the step, not a smaller one. The floors are calculated from published specs; launch gaps on an H100 were not measured.
        </p>
      </>
    ),
  },
  {
    id: "buckets",
    title: "finer buckets pad fewer rows",
    group: "how it got built",
    body: (
      <>
        <p>
          The padded rows that let a batch replay a bucket&apos;s graph write nothing, but they are not free: every kernel in the graph runs at the bucket&apos;s row count,
          padding included. With one bucket per power of two, a batch of {padding.rows} rows replays the{" "}
          {padding.coarseBucket}-row graph, and{" "}
          <span className="text-warn">{`${padding.coarseBucket - padding.rows}`}</span> of the rows it pays for are padding.
        </p>
        <p>
          So decode_graph_buckets adds sizes in between: it walks from each power of two to the next in equal steps, {padding.steps}{" "}
          of them by default, and ends at the max batch. The same batch now replays the {padding.fineBucket}-row graph.
          Padding it to {padding.coarseBucket} rows instead costs{" "}
          <span className="text-accent">{`${padding.costPct}%`}</span> more time per token (calculated from the two
          measured runs). Finer steps gained nothing more, so the default stays at {padding.steps}.
        </p>
      </>
    ),
  },
  {
    id: "splits",
    title: "the frozen grid froze the split count",
    group: "how it got built",
    body: (
      <>
        <p>
          The frozen grid caught up with the engine once. Split attention cuts a long context across several thread blocks
          per head, and the split count is part of the attention kernel&apos;s grid. The graphs were captured on an empty
          dummy batch, so every replay ran the one-split kernel: at a long prompt eager became faster than the graphs.
        </p>
        <p>
          Now the constructor walks the contexts up to the longest it serves and captures again whenever a bucket&apos;s split count
          changes, so there are more graphs. A replay picks its graph from the batch&apos;s longest context, and at a long
          prompt the time per token falls to <span className="text-accent">{`${about(longRun.after)} ms`}</span>.
        </p>
        <p>
          The grouped attention kernel came later and changes the grid the same way, so every bucket of {groupedRows} rows or
          more gets one more graph with it, for the batches whose rows it serves.
        </p>
      </>
    ),
  },
  {
    id: "sweep",
    title: `past ${sweepKnee} rows, more rows buy little`,
    group: "measured",
    body: (
      <>
        <p>
          Every number so far stops at {graphMaxBatch} rows. Raise the max batch, submit twice that many requests at once,
          and the throughput with graphs keeps climbing up to {sweepKnee} rows:{" "}
          <span className="text-accent">{`${about(kneePoint.graphs)} tok/s`}</span> (measured). After that it nearly stops:{" "}
          {lastPoint.batch / sweepKnee} times the rows add {afterKnee}%.
        </p>
        <p>
          The GEMMs of chapter {chapterNumber("gemm")} are what changes there. At {sweepKnee} rows they are already{" "}
          <span className="text-warn">{`${kneeOps.gemmShare}%`}</span> of the step, about one read of the weights that every row
          shares, and past the ridge they are compute bound, so their time grows with the rows. Attention reads each
          row&apos;s own keys and values and grows with the rows too, but since the{" "}
          <Link href="/kernels/grouped-attention" className="link-underline text-accent">
            grouped kernel
          </Link>{" "}
          it stays at most {`${sweepWidest.share}%`} of the step, where v2 reached {`${sweepV2Widest.share}%`}. From then on a
          bigger batch buys little: {doublings}.
        </p>
      </>
    ),
  },
];

const captions = [
  `one decode step from the batch-1 Nsight Systems profile behind results/decode_step.md (commit ${trace.commit}): real start and end times, layer ${layerIndex} drawn; ${eagerLayer.length} kernels in a layer, ${shape.layers} layers; cudaLaunchKernel median ${fmt(trace.eager.launches.cudaLaunchKernel.median_us)} µs on the CPU; mid-step the CPU is ${fmt(trace.eager.cpu_ahead_us / 1000, 1)} ms ahead, about ${layersAhead} layers; the GPU idles ${eager.idle_pct}% of the step`,
  `gap = start of a kernel minus the end of the one before it, over every decode step of both profiles (web/scripts/step-timeline.py); the gate/up GEMV runs ${fmt(gateUpUs)} µs, median gap ${trace.eager.gap_us.p50} µs; a step has ${eager.kernels - 1} boundaries, ${fmt(eager.span_us - eager.busy_us)} µs of gaps in all, and ${shortKernels} of the ${eagerLayer.length} kernels in a layer run under 3 µs`,
  "one layer of the 224 nodes drawn; the code is capture() in src/runtime/decode_graphs.cpp",
  `the token ids, positions and slots are made up; ${stageRequests} requests pad to ${stageRows.length} rows because the buckets at max batch ${graphMaxBatch} are ${list(buckets)} (calculated from the bucket rule); the layout is PagedRunner::stage's`,
  `layer from the two profiles; median gap ${trace.eager.gap_us.p50} µs eager and ${trace.graphs.gap_us.p50} µs with the graph, idle share ${eager.idle_pct}% against ${replay.idle_pct}% with the graph, from results/decode_step*.md; ms per token from engine bench in results.md (TPOT p50, 3 runs), measured with one bucket per power of two; the saving is ${list(saved.map((v) => v.toFixed(2)))} ms at batch 1, 4 and 16, ${savedShare}% of a batch-1 token (calculated); Llama 3 8B on an H100, calculated: ${l3.layers} layers against ${shape.layers}, read floor ${scaleQuantities.readFloor.text(bigSide.readFloorMs)} against ${scaleQuantities.readFloor.text(engineSide.readFloorMs)}; ${scaleSources.big}`,
  `graph sizes calculated with the rule of decode_graph_buckets in src/sched/graph_buckets.cpp, ${padding.steps} per power of two by default; ${padding.rows} requests at max batch ${padding.maxBatch}, 256 output tokens, TPOT p50, median of 5 short and noisy runs, from results.md, Batch size past 16: ${list(padding.runs.map((r) => r.tpot.toFixed(2)))} ms with ${list(padding.runs.map((r) => r.steps))} sizes per power of two; why 8 was slower was not profiled; the capture time and memory of the extra graphs were not measured`,
  `graph count calculated from the bucket rule, the split rule of attention_splits and the grouped rule of use_grouped_attention in src/sched/paged_batch.cpp: ${graphCount} graphs at max batch ${graphMaxBatch}, split counts ${list(splitCounts)}, grouped graphs for the buckets ${list(groupedGraphs)}, contexts walked up to ${fmt(walkedTo)} tokens; ${longRun.before.toFixed(1)} ms per token before and ${longRun.after.toFixed(1)} after at the ${longPrompt.prompt}-token prompt, from profiling.md, Split attention in CUDA Graphs (engine bench at max batch 1, where there is one bucket, mean of two runs)`,
  `engine bench with twice as many requests as the max batch, all submitted at once (an offline workload, not a serving result), 64 prompt and 64 output tokens, median of 3 runs, from results.md, Batch size past 16, measured with the grouped attention kernel and ${padding.steps} buckets per power of two; ${fmt(kneePoint.graphs)} tok/s at ${sweepKnee} rows; ${sweepKnee} to ${lastPoint.batch} rows add ${afterKnee}% (calculated); GEMMs ${kneeOps.gemmShare}% of the step at ${sweepKnee} rows (calculated); attention at most ${sweepWidest.share}% of the step, at ${sweepWidest.batch} rows, against ${sweepV2Widest.share}% with v2 at ${sweepV2Widest.batch}; step shares are medians per op from eager Nsight Systems profiles, so attention and the GEMMs can add up to slightly more than the step; one workload shape on one GPU`,
];

export const cudaGraphsSteps = steps;
export const cudaGraphsCaptions = captions;
export const cudaGraphsNumbers = {
  kernels: eager.kernels,
  eagerIdle: eager.idle_pct,
  graphIdle: replay.idle_pct,
  spanUs: eager.span_us,
  busyUs: eager.busy_us,
  gapsOver: eager.gaps,
  layersAhead,
  shortKernels,
  saved,
  batches: ["1", "4", "16"],
  longRun,
  graphCount,
};

export function CudaGraphsStory() {
  return (
    <StickyStory
      steps={steps}
      caption={(i) => captions[i]}
      figure={(i) => {
        switch (i) {
          case 0:
            return <EagerTimelineFigure idlePct={eager.idle_pct} kernels={eager.kernels} spanUs={eager.span_us} busyUs={eager.busy_us} />;
          case 1:
            return <GapFigure boundaries={eager.kernels - 1} gapsOver={eager.gaps} idleUs={eager.span_us - eager.busy_us} />;
          case 2:
            return <CaptureFigure kernels={replay.kernels} />;
          case 3:
            return <StageFigure />;
          case 4:
            return <ReplayPicker />;
          case 5:
            return <BucketFigure rows={padding.rows} maxBatch={padding.maxBatch} coarse={padding.coarse} fine={padding.fine} steps={padding.steps} runs={padding.runs} costPct={padding.costPct} />;
          case 6:
            return <GraphGridFigure {...longRun} />;
          default:
            return <SweepFigure points={sweepPoints} ops={sweepOps} knee={sweepKnee} />;
        }
      }}
    />
  );
}
