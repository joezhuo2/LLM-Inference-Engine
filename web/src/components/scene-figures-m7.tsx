"use client";

import { motion } from "motion/react";
import { Frame, Label } from "@/components/kernels/frame";
import { useLoop } from "@/components/kernels/loop";
import { Key } from "@/components/scene-figures";
import { costScene, soakScene } from "@/content/build-log";

const count = (n: number) => n.toLocaleString("en-US");
const indices = (n: number) => Array.from({ length: n }, (_, i) => i);

const rateX = (rate: number) => 72 + ((rate - 1) / (Math.max(...costScene.rates) - 1)) * 430;
const shareY = (pct: number) => 214 - pct * 1.6;

export function CostFigure() {
  const { on, draw } = useLoop(14);
  const { systems, rates, target, ttftMs, tpotMs, gpuHour } = costScene;
  return (
    <Frame label={`Share of chat requests inside the target against requests per second. The target is ${target}% of them; ${systems.map((s) => `${s.label} holds it up to ${s.best}`).join(", ")}. A GPU hour costs $${gpuHour} whatever it makes: ${systems.map((s) => `${s.label} ${s.mtokPerHour.toFixed(1)} million tokens`).join(", ")} at those rates`}>
      <Key x={20} y={22}>chat requests that meet the target</Key>
      <Key size={12} x={20} y={40} className="fill-muted">{`first token in ${ttftMs} ms, then ${tpotMs} ms per token`}</Key>
      {[0, 50, 100].map((pct) => (
        <g key={pct}>
          <line x1={72} x2={502} y1={shareY(pct)} y2={shareY(pct)} className="stroke-border" />
          <Label x={64} y={shareY(pct) + 4} anchor="end">{`${pct}%`}</Label>
        </g>
      ))}
      {rates.map((r) => (
        <Key key={r} size={12} x={rateX(r)} y={232} anchor="middle" className={systems.some((s) => s.best === r) ? "fill-text" : "fill-muted"}>{r}</Key>
      ))}
      <Label x={72} y={248}>{`${Math.max(...rates)} is the highest rate tried`}</Label>
      <Label x={502} y={248} anchor="end">requests per second</Label>
      <line x1={72} x2={502} y1={shareY(target)} y2={shareY(target)} strokeDasharray="4 4" className="stroke-warn" />
      <Key size={12} x={502} y={shareY(target) + 17} anchor="end" className="fill-warn">{`at least ${target}% must`}</Key>
      {systems.map((s) => (
        <motion.path key={s.id} d={s.points.map((p, i) => `${i ? "L" : "M"}${rateX(p.rate)},${shareY(p.pct)}`).join(" ")} fill="none" strokeWidth={2} strokeLinejoin="round" className={s.own ? "stroke-accent" : "stroke-baseline"} {...draw(0.04, 0.34)} />
      ))}
      <motion.g {...on(0.2)}>
        <Key x={rateX(3) + 14} y={shareY(42)} className="fill-accent">engine</Key>
        <Key x={502} y={shareY(100) - 10} anchor="end">{systems.filter((s) => !s.own).map((s) => s.label).join(" and ")}</Key>
      </motion.g>
      {systems.map((s) => (
        <motion.g key={s.id} {...on(0.38)}>
          <line x1={rateX(s.best)} x2={rateX(s.best)} y1={shareY(target)} y2={214} strokeDasharray="3 4" className={s.own ? "stroke-accent" : "stroke-baseline"} />
          <circle cx={rateX(s.best)} cy={shareY(s.points.find((p) => p.rate === s.best)?.pct ?? 0)} r={5} className={s.own ? "fill-accent" : "fill-baseline"} />
        </motion.g>
      ))}
      <Key x={20} y={280}>{`what one $${gpuHour} GPU hour makes at that rate`}</Key>
      {systems.map((s, k) => {
        const y = 292 + k * 26;
        const t = 0.46 + k * 0.1;
        return (
          <g key={s.id}>
            <Key size={12} x={20} y={y + 14} className={s.own ? "fill-accent" : "fill-text"}>{s.label}</Key>
            {indices(Math.ceil(s.mtokPerHour)).map((i) => (
              <motion.rect key={i} x={84 + i * 33} y={y} width={29 * Math.min(1, s.mtokPerHour - i)} height={18} rx={2} className={s.own ? "fill-accent" : "fill-baseline"} {...on(t + i * 0.012)} />
            ))}
            <motion.g {...on(t + 0.14)}>
              <Key size={12} x={92 + s.mtokPerHour * 33} y={y + 14} className={s.own ? "fill-accent" : "fill-text"}>{`${s.mtokPerHour.toFixed(1)} million`}</Key>
            </motion.g>
          </g>
        );
      })}
      <Label x={20} y={388}>one square: a million tokens, calculated from the measured tokens per second</Label>
    </Frame>
  );
}

const stepX = (step: number) => 20 + step * 22;
const leaves = 5;
const memoryTop = 750;
const memoryY = (mib: number) => 358 - (mib / memoryTop) * 112;

export function SoakFigure() {
  const { on, draw } = useLoop(16);
  const { sent, finished, quit, rejected, failed, blocksLeft, maxQueue, rss, bursts, burst, length } = soakScene;
  const outcomes = [
    { n: finished, what: "finished", tone: "fill-accent", x: 20 },
    { n: quit, what: "client left", tone: "fill-baseline", x: 200 },
    { n: rejected, what: "told to wait", tone: "fill-warn", x: 380 },
  ];
  const line = rss.series.map((v, i) => `${i ? "L" : "M"}${(20 + (520 * i) / (rss.series.length - 1)).toFixed(1)},${memoryY(v).toFixed(1)}`).join(" ");
  return (
    <Frame label={`When a client leaves, its row goes to the next request at the next step. When ${maxQueue} requests wait, the next ones are answered 429. Of ${count(sent)} chat requests ${count(finished)} finished, ${count(quit)} were left by the client, ${count(rejected)} were refused and ${failed} failed. Server memory stayed level over ${length}: ${rss.settled} MiB after ten minutes, ${rss.last} at the end, with ${blocksLeft} cache blocks left behind`}>
      <Key x={20} y={22}>a client leaves: its row is free</Key>
      {[0, 1, 2].map((row) =>
        indices(11).map((step) => (
          <motion.rect key={`${row}-${step}`} x={stepX(step)} y={52 + row * 22} width={19} height={17} rx={2} className={row !== 1 ? "fill-baseline/50" : step < leaves ? "fill-accent" : "fill-series-2"} {...on(0.03 + step * 0.03)} />
        )),
      )}
      <Label x={20} y={44}>steps of the batch</Label>
      <motion.g {...on(0.03 + leaves * 0.03)}>
        <line x1={stepX(leaves) - 1.5} x2={stepX(leaves) - 1.5} y1={46} y2={120} strokeDasharray="3 3" className="stroke-text" />
        <Key size={12} x={stepX(leaves) - 8} y={132} anchor="end">client leaves</Key>
        <Key size={12} x={stepX(leaves) + 4} y={132}>next request</Key>
      </motion.g>
      <Key x={300} y={22}>{`${maxQueue} wait, the rest get a 429`}</Key>
      <Label x={300} y={44}>the waiting queue in a burst</Label>
      {indices(maxQueue / 8).map((col) => (
        <motion.g key={col} {...on(0.04 + col * 0.011)}>
          {indices(8).map((row) => (
            <rect key={row} x={300 + col * 6.7} y={52 + row * 7.6} width={5.2} height={6} rx={1} className="fill-baseline" />
          ))}
        </motion.g>
      ))}
      {indices(8).map((i) => (
        <motion.rect key={i} x={522} y={52 + i * 7.6} width={5.2} height={6} rx={1} className="fill-warn" {...on(0.42 + i * 0.012)} />
      ))}
      <motion.g {...on(0.44)}>
        <Key size={12} x={528} y={132} anchor="end" className="fill-warn">come back later</Key>
      </motion.g>
      <Key x={20} y={168}>{`${count(sent)} chat requests, ${failed} failed`}</Key>
      {outcomes.map((o, i) => {
        const before = outcomes.slice(0, i).reduce((a, b) => a + b.n, 0);
        return (
          <g key={o.what}>
            <motion.rect x={20 + (520 * before) / sent} y={178} width={(520 * o.n) / sent - 1} height={14} className={o.tone} {...on(0.52 + i * 0.04)} />
            <rect x={o.x} y={202} width={10} height={10} rx={2} className={o.tone} />
            <Key size={12} x={o.x + 16} y={212}>{`${count(o.n)} ${o.what}`}</Key>
          </g>
        );
      })}
      <Key x={20} y={242}>{`server memory over ${length}`}</Key>
      <line x1={20} x2={540} y1={358} y2={358} className="stroke-border" />
      <motion.path d={`${line} L540,358 L20,358 Z`} className="fill-accent/15" {...on(0.86)} />
      <motion.path d={line} fill="none" strokeWidth={1.5} strokeLinejoin="round" className="stroke-accent" {...draw(0.6, 0.86)} />
      {bursts.map((at) => (
        <motion.line key={at} x1={20 + 520 * at} x2={20 + 520 * at} y1={352} y2={364} strokeWidth={2} className="stroke-warn" {...on(0.6 + at * 0.26)} />
      ))}
      <motion.g {...on(0.86)}>
        <Key size={12} x={30} y={290}>{`${rss.settled} MiB after ten minutes`}</Key>
        <Key size={12} x={530} y={290} anchor="end">{`${rss.last} MiB at the end`}</Key>
        <Key size={12} x={530} y={310} anchor="end" className="fill-accent">{`${blocksLeft} cache blocks left behind`}</Key>
      </motion.g>
      <Key size={12} x={20} y={377} className="fill-warn">{`marks: ${bursts.length} bursts of ${burst} requests`}</Key>
      <Label x={20} y={394}>the top row shows the idea; the counts and the curve are measured</Label>
    </Frame>
  );
}
