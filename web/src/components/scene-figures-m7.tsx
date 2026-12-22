"use client";

import { motion } from "motion/react";
import { Frame, Label } from "@/components/kernels/frame";
import { useLoop } from "@/components/kernels/loop";
import { Key } from "@/components/scene-figures";
import { costScene } from "@/content/build-log";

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
