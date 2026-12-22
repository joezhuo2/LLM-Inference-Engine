"use client";

import { motion } from "motion/react";
import { type Counters, gainPct, type StepRow } from "@/content/kernels/grouped-attention";
import { Frame, Label } from "../frame";
import { useLoop } from "../loop";

const left = 20;
const width = 520;
const fmt = (n: number) => n.toLocaleString("en-US");
const fmt1 = (n: number) => n.toLocaleString("en-US", { minimumFractionDigits: 1, maximumFractionDigits: 1 });

export function SharedReadsFigure({ group, v2 }: { group: number; v2: Counters }) {
  const { on, grow } = useLoop(8);
  const pitch = width / group;
  const share = (group - 1) / group;
  return (
    <Frame label={`v2 launches ${group} blocks for the ${group} query heads of one KV head, and all of them read the same keys and values: ${v2.l2}% of the L2 sectors v2 asks for are already there`}>
      <Label x={left} y={22} className="fill-text">{`v2: ${group} blocks for the ${group} query heads of one KV head`}</Label>
      <rect x={left} y={36} width={width} height={14} rx={2} className="fill-baseline/70" />
      <rect x={left} y={54} width={width} height={14} rx={2} className="fill-baseline/40" />
      <Label x={left} y={86}>the keys (top) and values of that KV head, in the paged cache</Label>
      {Array.from({ length: group }, (_, i) => {
        const x = left + i * pitch;
        const mid = x + (pitch - 8) / 2;
        return (
          <motion.g key={i} {...on(0.06 + i * 0.07)}>
            <line x1={mid} y1={68} x2={mid} y2={120} className={i === 0 ? "stroke-accent" : "stroke-baseline"} strokeWidth={i === 0 ? 2 : 1} strokeDasharray={i === 0 ? undefined : "3 3"} />
            <rect x={x} y={120} width={pitch - 8} height={40} rx={3} className={i === 0 ? "fill-accent/15 stroke-accent" : "fill-surface stroke-border"} />
            <Label x={x + 6} y={144} className="fill-text">{`head ${i}`}</Label>
          </motion.g>
        );
      })}
      <motion.g {...on(0.06)}>
        <Label x={left} y={186} className="fill-accent">block 0 fetches the sectors from DRAM</Label>
      </motion.g>
      <motion.g {...on(0.2)}>
        <Label x={left} y={204}>{`blocks 1 to ${group - 1} ask for the same sectors and find them in L2`}</Label>
      </motion.g>
      <Label x={left} y={250} className="fill-text">L2 sector hits of v2, from Nsight Compute</Label>
      <rect x={left} y={262} width={400} height={14} rx={3} className="fill-border" />
      <motion.rect x={left} y={262} width={(400 * v2.l2) / 100} height={14} rx={3} className="fill-accent" {...grow(0.5, 0.72)} />
      <Label x={left + 410} y={273} className="fill-text">{`${v2.l2}%`}</Label>
      <line x1={left + 400 * share} y1={256} x2={left + 400 * share} y2={284} className="stroke-text" strokeDasharray="3 2" />
      <Label x={left + 400 * share} y={298} anchor="end">{`${group - 1} blocks of ${group}`}</Label>
      <Label x={left} y={340}>{`each of the ${group} blocks still issues every load and converts every value`}</Label>
      <Label x={left} y={372}>{`${v2.rows} rows at ${v2.context} tokens`}</Label>
    </Frame>
  );
}

export function BlockFigure({ group, warp, heads, kvHeads, headDim }: { group: number; warp: number; heads: number; kvHeads: number; headDim: number }) {
  const { on } = useLoop(8);
  const cell = 13;
  const lane = 5;
  const dims = Array.from({ length: headDim / warp }, (_, i) => lane + i * warp);
  const boxes = [
    { x: left, w: 160, text: `${dims.map((d) => `q[${d}]`).join(", ")}: its query` },
    { x: left + 168, w: 160, text: "m and l: the softmax state" },
    { x: left + 336, w: 184, text: `${dims.map((d) => `acc[${d}]`).join(", ")}: its output` },
  ];
  return (
    <Frame label={`One block of the grouped kernel: ${group} warps of ${warp} lanes, one warp per query head of the group; each lane keeps ${dims.length} dimensions of its head's query in registers`}>
      <Label x={left} y={22} className="fill-text">{`one block: ${group} warps × ${warp} lanes = ${group * warp} threads`}</Label>
      {Array.from({ length: group }, (_, w) => (
        <motion.g key={w} {...on(0.04 + w * 0.05)}>
          <Label x={left} y={52 + w * 24}>{`warp ${w}`}</Label>
          {Array.from({ length: warp }, (_, l) => (
            <rect key={l} x={78 + l * cell} y={40 + w * 24} width={cell - 2} height={16} rx={2} className={l === lane ? "fill-accent" : "fill-accent/40"} />
          ))}
          <Label x={78 + warp * cell + 6} y={52 + w * 24}>{`head ${w}`}</Label>
        </motion.g>
      ))}
      <motion.g {...on(0.5)}>
        <Label x={left} y={254} className="fill-text">{`lane ${lane} of every warp, in FP32 registers`}</Label>
        {boxes.map((b) => (
          <g key={b.text}>
            <rect x={b.x} y={264} width={b.w} height={24} rx={3} className="fill-accent/10 stroke-accent" />
            <Label x={b.x + 8} y={280} className="fill-text">{b.text}</Label>
          </g>
        ))}
        <Label x={left} y={318}>{`the ${warp} lanes of a warp together hold the head's ${headDim} values`}</Label>
      </motion.g>
      <Label x={left} y={372}>{`${kvHeads} of these blocks per row, where v2 launched ${heads}`}</Label>
    </Frame>
  );
}

export function TileFigure({ tile, group, pieces, smemBytes }: { tile: number; group: number; pieces: number; smemBytes: number }) {
  const { on, grow } = useLoop(9);
  const tiles = 16;
  const tw = width / tiles;
  const at = 5;
  const from = left + at * tw + (tw - 2) / 2;
  const pitch = width / group;
  return (
    <Frame label={`The block walks its row's context ${tile} tokens at a time. Each tile of keys and values is copied from the paged cache into ${fmt(smemBytes)} bytes of shared memory with 16-byte loads, and all ${group} warps read that one copy`}>
      <Label x={left} y={22} className="fill-text">{`one row's context in the paged cache, ${tile} tokens per tile`}</Label>
      {Array.from({ length: tiles }, (_, k) => (
        <rect key={k} x={left + k * tw} y={34} width={tw - 2} height={18} rx={2} className={k < at ? "fill-accent/30" : "fill-baseline/60"} />
      ))}
      <motion.rect x={left + at * tw} y={34} width={tw - 2} height={18} rx={2} className="fill-accent" {...on(0.04)} />
      <motion.g {...on(0.12)}>
        <line x1={from} y1={52} x2={left + 132} y2={104} className="stroke-accent" />
        <line x1={from} y1={52} x2={left + 388} y2={104} className="stroke-accent" />
      </motion.g>
      <rect x={left} y={72} width={width} height={70} rx={3} className="fill-surface stroke-border" />
      <Label x={left + 10} y={90} className="fill-text">{`shared memory of the block: ${fmt(smemBytes)} bytes`}</Label>
      <rect x={left + 10} y={104} width={245} height={14} rx={2} className="fill-border" />
      <motion.rect x={left + 10} y={104} width={245} height={14} rx={2} className="fill-accent" {...grow(0.14, 0.32)} />
      <Label x={left + 10} y={134}>{`keys of ${tile} tokens`}</Label>
      <rect x={left + 265} y={104} width={245} height={14} rx={2} className="fill-border" />
      <motion.rect x={left + 265} y={104} width={245} height={14} rx={2} className="fill-accent/70" {...grow(0.14, 0.32)} />
      <Label x={left + 265} y={134}>{`values of ${tile} tokens`}</Label>
      {Array.from({ length: group }, (_, w) => {
        const x = left + w * pitch;
        return (
          <motion.g key={w} {...on(0.44 + w * 0.04)}>
            <line x1={x + (pitch - 8) / 2} y1={142} x2={x + (pitch - 8) / 2} y2={164} className="stroke-accent" />
            <rect x={x} y={164} width={pitch - 8} height={26} rx={3} className="fill-accent/10 stroke-accent" />
            <Label x={x + 6} y={181} className="fill-text">{`warp ${w}`}</Label>
          </motion.g>
        );
      })}
      <motion.g {...on(0.14)}>
        <Label x={left} y={222}>{`${pieces} pieces of 16 bytes for the keys and ${pieces} for the values,`}</Label>
        <Label x={left} y={238}>each token found through the row&apos;s block table</Label>
      </motion.g>
      <motion.g {...on(0.36)}>
        <Label x={left} y={266} className="fill-text">barrier: the copy is complete before any warp reads it</Label>
      </motion.g>
      <motion.g {...on(0.44)}>
        <Label x={left} y={292}>{`then all ${group} warps score their own query against the same copy`}</Label>
      </motion.g>
      <Label x={left} y={372}>v2 read each key once per query head; this kernel reads it once per KV head</Label>
    </Frame>
  );
}

export const exampleScores = [1.2, 0.4, 2.6, 1.9, 3.1, 0.8];

export function onlineSoftmax(scores: number[]) {
  let m = -Infinity;
  let l = 0;
  return scores.map((s) => {
    const next = Math.max(m, s);
    const alpha = m === -Infinity ? 0 : Math.exp(m - next);
    const rose = next > m;
    l = l * alpha + Math.exp(s - next);
    m = next;
    return { s, m, alpha, l, rose };
  });
}

export function SoftmaxFigure({ warp, perLane, shuffles }: { warp: number; perLane: number; shuffles: number }) {
  const { on } = useLoop(10);
  const steps = onlineSoftmax(exampleScores);
  return (
    <Frame label={`One warp takes one key at a time: ${warp} lanes multiply ${perLane} dimensions each, ${shuffles} xor shuffles add them up, and the running maximum, the sum and the weighted values are updated in FP32 registers`}>
      <Label x={left} y={22} className="fill-text">one warp, one tile, one key at a time (example scores)</Label>
      <Label x={left} y={44}>{`${warp} lanes × ${perLane} products, then ${shuffles} xor shuffles: the dot product is in every lane`}</Label>
      <Label x={left} y={72}>key</Label>
      <Label x={70} y={72}>score</Label>
      <Label x={200} y={72}>max m</Label>
      <Label x={290} y={72}>old sum times</Label>
      <Label x={420} y={72}>sum l</Label>
      {steps.map((k, i) => {
        const y = 96 + i * 24;
        return (
          <motion.g key={i} {...on(0.06 + i * 0.11)}>
            <Label x={left} y={y}>{`${i}`}</Label>
            <rect x={70} y={y - 9} width={k.s * 24} height={10} rx={2} className={k.rose ? "fill-accent" : "fill-baseline"} />
            <Label x={160} y={y}>{k.s.toFixed(1)}</Label>
            <Label x={200} y={y} className={k.rose ? "fill-accent" : "fill-muted"}>{k.m.toFixed(1)}</Label>
            <Label x={290} y={y}>{i === 0 ? "first key" : k.alpha.toFixed(2)}</Label>
            <Label x={420} y={y} className="fill-text">{k.l.toFixed(2)}</Label>
          </motion.g>
        );
      })}
      <motion.g {...on(0.76)}>
        <Label x={left} y={254} className="fill-text">after the last key: out = acc / l, rounded to BF16 once</Label>
      </motion.g>
      <Label x={left} y={284}>m, l and the weighted values acc stay in FP32; scores are never rounded to BF16</Label>
      <Label x={left} y={302}>{`each lane carries ${perLane} dimensions of acc for its own head`}</Label>
      <Label x={left} y={372}>no array of scores and no reduction through shared memory</Label>
    </Frame>
  );
}

export type RuleBatch = { title: string; contexts: number[]; sumOverLongest: number; v2: number; grouped: number };

export function RuleFigure({ ratio, batches }: { ratio: number; batches: RuleBatch[] }) {
  const { on, grow } = useLoop(10);
  const longest = Math.max(...batches.flatMap((b) => b.contexts));
  const top = Math.max(ratio, ...batches.map((b) => b.sumOverLongest)) * 1.2;
  const mark = 250 + (280 * ratio) / top;
  return (
    <Frame label={`The rule compares the sum of the contexts with the longest one. ${batches.map((b) => `${b.title}: ${b.sumOverLongest.toFixed(1)} times the longest, so ${b.sumOverLongest >= ratio ? "grouped" : "v2"}; v2 ${fmt1(b.v2)} µs, grouped ${fmt1(b.grouped)} µs`).join(". ")}`}>
      {batches.map((b, j) => {
        const y = 24 + j * 172;
        const t = j * 0.42;
        const pick = b.sumOverLongest >= ratio ? "grouped" : "v2";
        return (
          <g key={b.title}>
            <Label x={left} y={y} className="fill-text">{b.title}</Label>
            {b.contexts.map((c, i) => (
              <motion.rect key={i} x={left} y={y + 12 + i * 5} width={Math.max(2, (200 * c) / longest)} height={3.5} rx={1} className="fill-baseline" {...grow(0.03 + t, 0.13 + t)} />
            ))}
            <motion.g {...on(0.15 + t)}>
              <Label x={250} y={y + 24}>{`sum of the contexts / longest = ${b.sumOverLongest.toFixed(1)}`}</Label>
              <rect x={250} y={y + 32} width={280} height={10} rx={2} className="fill-border" />
              <rect x={250} y={y + 32} width={(280 * b.sumOverLongest) / top} height={10} rx={2} className={pick === "grouped" ? "fill-accent" : "fill-baseline"} />
              <line x1={mark} y1={y + 27} x2={mark} y2={y + 47} className="stroke-text" strokeDasharray="3 2" />
              <Label x={mark + 4} y={y + 60}>{`${ratio}`}</Label>
            </motion.g>
            <motion.g {...on(0.25 + t)}>
              <Label x={250} y={y + 84} className={pick === "grouped" ? "fill-accent" : "fill-text"}>{`the rule picks ${pick}`}</Label>
              <Label x={250} y={y + 102}>{`v2 ${fmt1(b.v2)} µs · grouped ${fmt1(b.grouped)} µs`}</Label>
            </motion.g>
          </g>
        );
      })}
      <Label x={left} y={378}>a grouped block walks its own row, so the longest row sets the time of the launch</Label>
    </Frame>
  );
}

export function CountersFigure({ v2, grouped }: { v2: Counters; grouped: Counters }) {
  const { grow } = useLoop(8);
  const rows = [
    { label: "L2 sector hits", unit: "%", a: v2.l2, b: grouped.l2 },
    { label: "instructions executed", unit: " million", a: v2.instructions, b: grouped.instructions },
    { label: "DRAM throughput, share of the peak", unit: "%", a: v2.dram, b: grouped.dram },
    { label: "time of the launch", unit: " µs", a: v2.us, b: grouped.us },
  ];
  return (
    <Frame label={`Nsight Compute at ${v2.rows} rows and ${v2.context} tokens, v2 against grouped: ${rows.map((r) => `${r.label} ${fmt1(r.a)}${r.unit} and ${fmt1(r.b)}${r.unit}`).join("; ")}`}>
      <Label x={left} y={22} className="fill-text">{`Nsight Compute, ${v2.rows} rows at ${v2.context} tokens`}</Label>
      {rows.map((r, k) => {
        const y = 50 + k * 76;
        const max = Math.max(r.a, r.b);
        return (
          <g key={r.label}>
            <Label x={left} y={y} className="fill-text">{r.label}</Label>
            <Label x={left} y={y + 20}>v2</Label>
            <rect x={90} y={y + 10} width={320} height={12} rx={2} className="fill-border" />
            <motion.rect x={90} y={y + 10} width={Math.max(2, (320 * r.a) / max)} height={12} rx={2} className="fill-baseline" {...grow(0.04 + k * 0.1, 0.22 + k * 0.1)} />
            <Label x={420} y={y + 20}>{`${fmt1(r.a)}${r.unit}`}</Label>
            <Label x={left} y={y + 40} className="fill-accent">grouped</Label>
            <rect x={90} y={y + 30} width={320} height={12} rx={2} className="fill-border" />
            <motion.rect x={90} y={y + 30} width={Math.max(2, (320 * r.b) / max)} height={12} rx={2} className="fill-accent" {...grow(0.08 + k * 0.1, 0.26 + k * 0.1)} />
            <Label x={420} y={y + 40} className="fill-text">{`${fmt1(r.b)}${r.unit}`}</Label>
          </g>
        );
      })}
      <Label x={left} y={378}>each pair of bars is scaled to its larger value</Label>
    </Frame>
  );
}

const smH = 62;

function slot(i: number, sms: number, perSm: number) {
  const cols = Math.ceil(sms / 2);
  const sm = i % sms;
  const k = Math.floor(i / sms) % perSm;
  return { x: left + (sm % cols) * 40 + 4 + (k % 2) * 16, y: Math.floor(sm / cols) * (smH + 6) + 8 + Math.floor(k / 2) * 18 };
}

export type Fill = { v2: Counters; grouped: Counters };

export function FillFigure({ sms, perSm, states }: { sms: number; perSm: number; states: Fill[] }) {
  const { on } = useLoop(10);
  const cols = Math.ceil(sms / 2);
  const capacity = sms * perSm;
  const span = 1 / states.length;
  return (
    <Frame label={`The grouped grid against the ${capacity} blocks this GPU holds at once: ${states.map((s) => `${s.grouped.rows} rows launch ${s.grouped.blocks} blocks, ${s.grouped.waves} waves, ${s.grouped.warps}% of warps active against ${s.v2.warps}% for v2`).join("; ")}`}>
      <g transform="translate(0 34)">
        {Array.from({ length: sms }, (_, s) => (
          <g key={s}>
            <rect x={left + (s % cols) * 40} y={Math.floor(s / cols) * (smH + 6)} width={38} height={smH} rx={3} className="fill-surface stroke-border" />
            {Array.from({ length: perSm }, (_, k) => {
              const p = slot(k * sms + s, sms, perSm);
              return <rect key={k} x={p.x} y={p.y} width={14} height={14} rx={2} className="fill-none stroke-border" strokeDasharray="2 2" />;
            })}
          </g>
        ))}
      </g>
      {states.map((s, j) => {
        const g = s.grouped;
        return (
          <motion.g key={g.rows} {...on(j * span + 0.01, (j + 1) * span - 0.01, j === states.length - 1)}>
            <Label x={left} y={22} className="fill-text">{`${g.rows} rows × ${g.blocks / g.rows} KV heads = ${g.blocks} blocks · ${g.waves} waves of ${capacity} slots`}</Label>
            <g transform="translate(0 34)">
              {Array.from({ length: Math.min(g.blocks, capacity) }, (_, i) => {
                const p = slot(i, sms, perSm);
                return <rect key={i} x={p.x} y={p.y} width={14} height={14} rx={2} className="fill-accent" />;
              })}
            </g>
            {g.blocks > capacity ? (
              <>
                {Array.from({ length: g.blocks - capacity }, (_, i) => (
                  <rect key={i} x={left + i * 5.2} y={174} width={3.6} height={9} rx={1} className="fill-none stroke-accent" strokeWidth={0.8} />
                ))}
                <Label x={left} y={200} className="fill-accent">{`${g.blocks - capacity} more blocks wait for a second wave`}</Label>
              </>
            ) : (
              <Label x={left} y={200} className="fill-accent">{`${capacity - g.blocks} of the ${capacity} slots stay empty`}</Label>
            )}
          </motion.g>
        );
      })}
      {states.map((s, i) => {
        const y = 232 + i * 58;
        return (
          <g key={s.grouped.rows}>
            <Label x={left} y={y} className="fill-text">{`${s.grouped.rows} rows: warps active`}</Label>
            <Label x={left} y={y + 18} className="fill-accent">grouped</Label>
            <rect x={90} y={y + 9} width={290} height={10} rx={2} className="fill-border" />
            <rect x={90} y={y + 9} width={(290 * s.grouped.warps) / 100} height={10} rx={2} className="fill-accent" />
            <Label x={390} y={y + 18} className="fill-text">{`${s.grouped.warps}% · ${fmt1(s.grouped.us)} µs`}</Label>
            <Label x={left} y={y + 36}>v2</Label>
            <rect x={90} y={y + 27} width={290} height={10} rx={2} className="fill-border" />
            <rect x={90} y={y + 27} width={(290 * s.v2.warps) / 100} height={10} rx={2} className="fill-baseline" />
            <Label x={390} y={y + 36}>{`${s.v2.warps}% · ${fmt1(s.v2.us)} µs`}</Label>
          </g>
        );
      })}
      <Label x={left} y={378}>{`Nsight Compute, every row at ${states[0].grouped.context} tokens`}</Label>
    </Frame>
  );
}

export function StepFigure({ rows, gemm, gemmBatch }: { rows: StepRow[]; gemm: number; gemmBatch: string }) {
  const { grow, on } = useLoop(9);
  const max = Math.max(...rows.map((r) => r.v2Us));
  return (
    <Frame label={`Attention in the decode step, v2 against grouped, GPU µs per step: ${rows.map((r) => `max batch ${r.batch}: ${fmt(r.v2Us)} and ${fmt(r.groupedUs)} µs, tokens per second ${gainPct(r) >= 0 ? "+" : ""}${gainPct(r)}%`).join("; ")}. At max batch ${gemmBatch} the GEMMs are ${gemm}% of the busy time`}>
      <Label x={left} y={22} className="fill-text">attention, GPU µs per decode step</Label>
      <Label x={540} y={22} anchor="end">tokens/s</Label>
      {rows.map((r, i) => {
        const y = 50 + i * 62;
        const gain = gainPct(r);
        return (
          <g key={r.batch}>
            <Label x={left} y={y + 16} className="fill-text">{`max batch ${r.batch}`}</Label>
            <rect x={120} y={y + 4} width={280} height={10} rx={2} className="fill-border" />
            <motion.rect x={120} y={y + 4} width={(280 * r.v2Us) / max} height={10} rx={2} className="fill-baseline" {...grow(0.04 + i * 0.06, 0.2 + i * 0.06)} />
            <Label x={408} y={y + 13}>{`v2 ${fmt(r.v2Us)}`}</Label>
            <rect x={120} y={y + 20} width={280} height={10} rx={2} className="fill-border" />
            <motion.rect x={120} y={y + 20} width={(280 * r.groupedUs) / max} height={10} rx={2} className="fill-accent" {...grow(0.1 + i * 0.06, 0.26 + i * 0.06)} />
            <Label x={408} y={y + 29} className="fill-text">{`grouped ${fmt(r.groupedUs)}`}</Label>
            <motion.g {...on(0.4 + i * 0.05)}>
              <Label x={540} y={y + 22} anchor="end" className="fill-accent">{`${gain >= 0 ? "+" : ""}${gain}%`}</Label>
            </motion.g>
          </g>
        );
      })}
      <motion.g {...on(0.72)}>
        <Label x={left} y={372} className="fill-text">{`at max batch ${gemmBatch} the GEMMs are now ${gemm}% of the busy time`}</Label>
      </motion.g>
    </Frame>
  );
}
