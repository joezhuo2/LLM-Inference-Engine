"use client";

import NumberFlow from "@number-flow/react";
import { useState } from "react";
import { bestSplits, counters, gemmSharePct, gpuSlots, groupedShape, longPromptGains, loopUs, nsightRanges, rulePicks, skewMisses, skewRight, skewRow, skewRows, speedupRange, stepAt, stepBatches, gainPct, tileBytes } from "@/content/kernels/grouped-attention";
import { attentionSplits } from "@/lib/graph-buckets";
import { about } from "@/lib/round";
import { EasedBar } from "../eased-bar";
import { expectAnswer, type Prediction, Predict } from "../predict";
import { StickyStory, type StoryStep } from "../sticky-story";
import { Toggle } from "../toggle";
import { BlockFigure, CountersFigure, FillFigure, RuleFigure, type RuleBatch, SharedReadsFigure, SoftmaxFigure, StepFigure, TileFigure } from "./figures";

const { heads, kvHeads, group, headDim, tile, warp, ratio } = groupedShape;
const perLane = headDim / warp;
const shuffles = Math.log2(warp);
const threads = group * warp;
const pieces = (tile * headDim * 2) / 16;
const { slots, sms, perSm, fillRows } = gpuSlots;
const fmt = (n: number) => n.toLocaleString("en-US");

const narrow = "16";
const wide = "64";
const long = "2,048";
const v2Narrow = counters(narrow, long, "v2");
const groupedNarrow = counters(narrow, long, "grouped");
const v2Wide = counters(wide, long, "v2");
const groupedWide = counters(wide, long, "grouped");
const wins = speedupRange(0, Number(narrow));
const one = { v2: loopUs("1", long, "v2"), grouped: loopUs("1", long, "grouped"), split: loopUs("1", long, "best split") };

const equalRows = 16;
const equalContext = 512;
const skewed = skewRow(16, 2048, 64);
const ruleBatches: RuleBatch[] = [
  { title: `${equalRows} rows at ${equalContext} tokens`, contexts: Array.from({ length: equalRows }, () => equalContext), sumOverLongest: equalRows, v2: loopUs(String(equalRows), String(equalContext), "v2"), grouped: loopUs(String(equalRows), String(equalContext), "grouped") },
  { title: `${skewed.rows} rows: one at ${fmt(skewed.longest)} tokens, ${skewed.rows - 1} at ${skewed.others}`, contexts: [skewed.longest, ...Array.from({ length: skewed.rows - 1 }, () => skewed.others)], sumOverLongest: skewed.sumOverLongest, v2: skewed.v2, grouped: skewed.grouped },
];
const miss = skewMisses[0];

const stepRows = stepBatches.map(stepAt);
const step64 = stepAt(wide);
const attnRatios = stepRows.map((s) => s.v2Us / s.groupedUs);
const wideGains = stepRows.filter((s) => Number(s.batch) >= Number(wide)).map(gainPct);
const gemm64 = gemmSharePct(wide);
const longGains = longPromptGains.map((g) => g.pct);

const rowsChoices = ["1", "4", "8", "16", "32", "64"];
const contextChoices = ["128", "512", "2,048"];
const options = [
  { column: "v2", label: "v2" },
  { column: "grouped", label: "grouped" },
  { column: "best split", label: "best split" },
] as const;

const prediction: Prediction = expectAnswer(
  {
    question: `One row at ${long} tokens: is the grouped kernel faster than v2?`,
    choices: ["yes", "no"],
    answer: one.grouped < one.v2 ? "yes" : "no",
    why: `It takes ${one.grouped.toFixed(1)} µs, v2 ${one.v2.toFixed(1)} µs. ${kvHeads} blocks walk the whole context while most of the GPU waits, and the split kernel, which cuts that context across many blocks, takes ${one.split.toFixed(1)} µs. Set rows to 1 to see it.`,
  },
  "no",
);

function enginePick(rows: number, context: number) {
  if (rulePicks(Array.from({ length: rows }, () => context)) === "grouped") return { column: "grouped", label: "grouped", blocks: rows * kvHeads, splits: 1 };
  const splits = attentionSplits(rows, context);
  return splits > 1 ? { column: "best split", label: `${splits} splits`, blocks: rows * heads * splits, splits } : { column: "v2", label: "v2", blocks: rows * heads, splits };
}

export function GroupedPicker() {
  const [rows, setRows] = useState<string>(narrow);
  const [context, setContext] = useState<string>(long);
  const times = options.map((o) => ({ ...o, us: loopUs(rows, context, o.column) }));
  const max = Math.max(...times.map((t) => t.us));
  const best = times.reduce((a, b) => (b.us < a.us ? b : a));
  const pick = enginePick(Number(rows), Number(context.replace(",", "")));
  const fastestSplit = bestSplits(rows, context);
  const label = (t: (typeof times)[number]) => (t.column === "best split" ? `${fastestSplit} splits` : t.label);
  const lit = pick.column === "best split" && pick.splits !== fastestSplit ? "" : pick.column;
  return (
    <div className="flex h-full flex-col gap-3 tabular-nums text-xs">
      <Predict {...prediction} />
      <div className="flex flex-wrap gap-x-5 gap-y-2">
        <Toggle label="rows" choices={rowsChoices} value={rows} onChange={setRows} />
        <Toggle label="context" choices={contextChoices} value={context} onChange={setContext} />
      </div>
      <div className="flex-1 space-y-1.5 pt-1">
        {times.map((t) => (
          <div key={t.column} className="grid grid-cols-[4.5rem_1fr_4.5rem] items-center gap-2">
            <span className={t.column === lit ? "text-accent" : "text-muted"}>{label(t)}</span>
            <div className="h-3 min-w-0 rounded-full bg-border">
              <EasedBar fraction={t.us / max} className={t.column === lit ? "bg-accent" : "bg-baseline/70"} />
            </div>
            <span className="text-right tabular-nums text-muted">
              <NumberFlow value={t.us} suffix=" µs" format={{ minimumFractionDigits: 1, maximumFractionDigits: 1 }} />
            </span>
          </div>
        ))}
      </div>
      <div className="space-y-1 border-t border-border pt-2 leading-relaxed">
        <div>
          <span className="text-muted">engine picks </span>
          <span className="text-accent">{pick.label}</span>
          <span className="text-muted">{`, ${fmt(pick.blocks)} blocks for ${slots} slots`}</span>
        </div>
        <div>
          <span className="text-muted">fastest measured </span>
          <span className="text-text">{label(best)}</span>
          <span className="text-muted">{` (${best.us.toFixed(1)} µs)`}</span>
        </div>
      </div>
    </div>
  );
}

const steps: StoryStep[] = [
  {
    id: "shared",
    title: "eight blocks read the same keys and values",
    body: (
      <>
        <p>
          TinyLlama has {heads} query heads but only {kvHeads} heads of keys and values, so each group of {group} query heads shares one. The kernel of the chapter attention v2 launches one thread block per row and query head, and the {group} blocks of a group each load the same keys and values from the cache.
        </p>
        <p>
          Nsight Compute shows where those loads go: <span className="text-accent">{about(v2Narrow.l2)}%</span> of the sectors v2 asks for are already in L2, which is {group - 1} blocks in {group} finding what the first one fetched. DRAM delivers the bytes about once, but every block still issues every load and converts every value for itself.
        </p>
      </>
    ),
  },
  {
    id: "block",
    title: "one block per KV head, one warp per query head",
    body: (
      <>
        <p>
          The grouped kernel launches one block per row and KV head, a grid of {kvHeads} by the number of rows. A block has {group} warps, {threads} threads, and warp w works for query head w of its group.
        </p>
        <p>
          Each lane keeps its part of the query in registers: lane l holds dimension l, l + {warp} and so on, {perLane} of the {headDim}. The query is read once, before the walk along the context starts.
        </p>
      </>
    ),
  },
  {
    id: "tile",
    title: "a tile of keys and values, copied once",
    body: (
      <>
        <p>
          The block walks its row&apos;s context {tile} tokens at a time. All {threads} threads copy the tile&apos;s keys and values from the paged cache into shared memory in 16-byte pieces, {pieces} for the keys and {pieces} for the values, each token found through the row&apos;s block table. Then a barrier, so no warp reads the tile before the copy is complete.
        </p>
        <p>
          Shared memory holds one tile of keys and one of values, <span className="text-accent">{fmt(tileBytes)}</span> bytes. When the {group} warps are done with it, a second barrier frees it for the next tile. A tile past the end of the context copies and scores only its valid tokens, and a padding row returns before it starts.
        </p>
      </>
    ),
  },
  {
    id: "softmax",
    title: "each warp scores its own query, one key at a time",
    body: (
      <>
        <p>
          For each token of the tile a warp multiplies its query with the key: every lane its {perLane} dimensions, then {shuffles} xor shuffles add the {warp} partial sums so every lane holds the dot product. It is scaled by 1/√{headDim} and stays in FP32.
        </p>
        <p>
          Then the online softmax of attention v2, per warp: a running maximum, a running sum and the weighted values, all in registers. When a score raises the maximum, the old sum and values shrink by exp(old − new). There is no array of scores and no reduction through shared memory. After the last tile each lane divides its values by the sum and writes them, rounded to BF16 once.
        </p>
      </>
    ),
  },
  {
    id: "counters",
    title: "nearly every sector read once, with fewer instructions",
    group: "measured",
    body: (
      <>
        <p>
          Nsight Compute on both kernels at {narrow} and {wide} rows: v2&apos;s L2 hits are {Math.round(nsightRanges.v2L2.low)}% to {Math.round(nsightRanges.v2L2.high)}%, the grouped kernel&apos;s {about(nsightRanges.groupedL2.high, 1, "")}% or less. Nearly every sector it asks for comes from DRAM once, with {group} times fewer blocks, so its DRAM throughput is {nsightRanges.dramRatio.low.toFixed(1)} to {nsightRanges.dramRatio.high.toFixed(1)} times v2&apos;s.
        </p>
        <p>
          It also executes {Math.round(nsightRanges.fewerInstructionsPct.low)}% to {Math.round(nsightRanges.fewerInstructionsPct.high)}% fewer instructions: one load and one conversion of each value for the whole group, not one per query head. In the bench loop, with every row at the same context, it is <span className="text-accent">{wins.low.toFixed(1)} to {wins.high.toFixed(1)}</span> times faster than v2 from {narrow} rows up.
        </p>
      </>
    ),
  },
  {
    id: "fill",
    title: `below about ${fillRows} rows the grid leaves SMs empty`,
    group: "measured",
    body: (
      <>
        <p>
          Fewer blocks have a price. The GPU holds {slots} of these blocks at once, {perSm} on each of its {sms} SMs, and at {kvHeads} blocks per row the grid fills that only from about {fillRows} rows up.
        </p>
        <p>
          At {narrow} rows the grouped kernel launches {groupedNarrow.blocks} blocks, {groupedNarrow.waves} of a wave, and <span className="text-accent">{about(groupedNarrow.warps)}%</span> of warp slots are busy against {about(v2Narrow.warps)}% for v2. At {wide} rows it launches {groupedWide.blocks} blocks and {about(groupedWide.warps)}% are busy. With a single row, {kvHeads} blocks walk the whole context alone: {(one.grouped / one.v2).toFixed(1)} times slower than v2 at {long} tokens.
        </p>
      </>
    ),
  },
  {
    id: "rule",
    title: "the sum of the contexts against the longest",
    group: "how it got built",
    body: (
      <>
        <p>
          A block&apos;s time is its own row&apos;s context, so the longest row sets the time of the whole launch. One {fmt(skewed.longest)}-token row beside {skewed.rows - 1} rows of {skewed.others} takes {skewed.grouped.toFixed(1)} µs on the grouped kernel and <span className="text-accent">{skewed.v2.toFixed(1)} µs</span> on v2, whose {heads} blocks for that row spread over the SMs.
        </p>
        <p>
          So the runner picks per step. It runs the grouped kernel when the contexts of the decode rows add up to at least {ratio} times the longest one, which {ratio} equal rows meet and a skewed batch does not, and keeps v2 and the split kernel otherwise. The rule picks the faster kernel in {skewRight} of the {skewRows.length} skewed batches measured
          {miss ? `; the miss is ${miss.rows} rows with one at ${fmt(miss.longest)} tokens and the rest at ${miss.others}, where the grouped kernel would have been ${(miss.v2 / miss.grouped).toFixed(2)} times faster` : ""}. CUDA Graphs capture one more graph for every bucket of {ratio} rows or more.
        </p>
        <p>
          The two kernels add the same numbers in a different order, so which one a step ran can change a logit by a rounding. Under forced preemption a greedy request may now take a different token where its two best are a near tie.
        </p>
      </>
    ),
  },
  {
    id: "step",
    title: "in the whole decode step",
    group: "measured",
    body: (
      <>
        <p>
          main with v2 and this branch were built side by side and run in turn in one session. Attention takes {Math.min(...attnRatios).toFixed(1)} to {Math.max(...attnRatios).toFixed(1)} times less GPU time per decode step at every max batch from {stepRows[0].batch} to {stepRows[stepRows.length - 1].batch}, and at {wide} rows its share of the step falls from {step64.v2Share}% to <span className="text-accent">{step64.groupedShare}%</span>.
        </p>
        <p>
          Tokens per second with CUDA Graphs rise {gainPct(stepRows[0])}% at {stepRows[0].batch} rows and {Math.min(...wideGains)}% to {Math.max(...wideGains)}% from {wide} rows up, because attention was a larger share of the larger steps. With 512-token prompts the gain is {Math.min(...longGains)}% to {Math.max(...longGains)}%. Below {ratio} rows the runner keeps v2 and the split kernel, so small batches do not change.
        </p>
      </>
    ),
  },
  {
    id: "choose",
    title: "what is left",
    group: "measured",
    body: (
      <>
        <p>
          The grouped kernel is not split across blocks, so with a few rows it loses to v2 and badly to the split kernel. A batch with one long row keeps v2. At {wide} rows it reaches only {about(groupedWide.dram)}% of the DRAM peak with {about(groupedWide.warps)}% of warps busy: it is held back by the instructions it runs per key, not by memory. Each value is converted from BF16 one at a time, and every key costs each warp a shuffle sum and two exponentials. The tensor core path of the spec, mma.sync for the scores and for the weighted sum as flash prefill does it, is not built.
        </p>
        <p>
          Attention is no longer the large part of a wide step. At {wide} rows the GEMMs are <span className="text-accent">{gemm64}%</span> of the GPU time, near the floor set by reading every weight once, so the next gain for the step comes from fewer bytes per weight, not from attention. Try rows and contexts on the right.
        </p>
      </>
    ),
  },
];

const captions = [
  `measured with Nsight Compute: ${v2Narrow.l2}% L2 sector hits for v2 at ${narrow} rows × ${long} tokens; which block fetches first is illustrative`,
  `illustrative: one block for TinyLlama's shape, ${group} warps of ${warp} lanes, head size ${headDim}; ${kvHeads} blocks per row against ${heads} for v2, from the launch code`,
  `calculated from the launch code: ${tile} tokens × ${headDim} values × 2 bytes for the keys and again for the values, ${fmt(tileBytes)} bytes; ${pieces} pieces of 16 bytes each; the tiles drawn are illustrative`,
  `illustrative scores; the update is the kernel's: m = max(m, s), l = l · exp(m_old − m) + exp(s − m), the values scaled the same way`,
  `measured with Nsight Compute at ${wide} rows × ${long} tokens, one launch each after 3 warm-up launches, clocks locked and caches cold, so the times are longer than the bench loop's`,
  `measured with Nsight Compute at ${long} tokens; ${slots} slots = ${sms} SMs × ${perSm} blocks, calculated from the grid and the waves it reports; where each block lands is a sketch`,
  `measured µs per launch from the bench loop, TinyLlama's shape; the equal batch is from the table of equal rows, the skewed one from the table of one long row among short ones; the rule's threshold of ${ratio} is kGroupedAttentionRatio`,
  `measured: nsys GPU µs per decode step (eager) and tokens per second with CUDA Graphs (median of 3 runs), main with v2 against this branch in one session, 64-token prompts`,
  `measured µs per launch from the bench loop, every row at the full context, TinyLlama's shape; the engine's pick is calculated from the grouped rule and the split rule; best split is the fastest of 2, 4, 8 and 16`,
];

export const groupedSteps = steps;
export const groupedCaptions = captions;
export const groupedNumbers = { heads, kvHeads, group, headDim, tile, warp, ratio, perLane, shuffles, threads, pieces, slots, sms, perSm, fillRows, v2Narrow, groupedNarrow, v2Wide, groupedWide, wins, one, ruleBatches, stepRows, gemm64 };
export type GroupedNumbers = typeof groupedNumbers;

export function GroupedAttentionStory() {
  return (
    <StickyStory
      steps={steps}
      caption={(i) => captions[i]}
      figure={(i) => {
        switch (steps[i].id) {
          case "shared":
            return <SharedReadsFigure group={group} v2={v2Narrow} />;
          case "block":
            return <BlockFigure group={group} warp={warp} heads={heads} kvHeads={kvHeads} headDim={headDim} />;
          case "tile":
            return <TileFigure tile={tile} group={group} pieces={pieces} smemBytes={tileBytes} />;
          case "softmax":
            return <SoftmaxFigure warp={warp} perLane={perLane} shuffles={shuffles} />;
          case "counters":
            return <CountersFigure v2={v2Wide} grouped={groupedWide} />;
          case "fill":
            return <FillFigure sms={sms} perSm={perSm} states={[{ v2: v2Narrow, grouped: groupedNarrow }, { v2: v2Wide, grouped: groupedWide }]} />;
          case "rule":
            return <RuleFigure ratio={ratio} batches={ruleBatches} />;
          case "step":
            return <StepFigure rows={stepRows} gemm={gemm64} gemmBatch={wide} />;
          default:
            return <GroupedPicker />;
        }
      }}
    />
  );
}
