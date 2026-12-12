"use client";

import clsx from "clsx";
import { motion } from "motion/react";
import { type KeyboardEvent, type PointerEvent, useRef, useState } from "react";
import type { Series } from "@/content/results";
import { usePrefersReducedMotion } from "@/lib/reduced-motion";
import { type Axis, pad, Readout, type Row, scale, stepKey, svgX, useChartWidth } from "./line-chart";
import { easeInOut, fillOf, strokeOf } from "./tones";

const opacityOf = (s: Series) => (s.dash === "6 4" ? 0.55 : s.dash ? 0.25 : 1);

type Props = {
  label: string;
  groups: string[];
  xTitle: string;
  yAxis: Axis;
  series: Series[];
  heading: (i: number) => string;
  value: (v: number) => string;
};

export function RunBars({ label, groups, xTitle, yAxis, series, heading, value }: Props) {
  const reduced = usePrefersReducedMotion();
  const svg = useRef<SVGSVGElement>(null);
  const { ref, width: W } = useChartWidth();
  const H = Math.round(W * 0.54);
  const [hover, setHover] = useState<number | null>(null);
  const sy = scale(yAxis, H - pad.b, pad.t);
  const band = (W - pad.l - pad.r) / groups.length;
  const bar = Math.min((band * 0.8) / series.length, 56);
  const cx = (i: number) => pad.l + band * (i + 0.5);

  const pick = (e: PointerEvent) => {
    const x = svgX(svg.current, e.clientX);
    if (x === null) return;
    setHover(Math.max(0, Math.min(groups.length - 1, Math.floor((x - pad.l) / band))));
  };

  const onKey = (e: KeyboardEvent) => {
    const next = stepKey(e, hover, groups.length);
    if (next === undefined) return;
    e.preventDefault();
    setHover(next);
  };

  const rows: Row[] =
    hover === null
      ? []
      : series
          .flatMap((s) => {
            const v = s.values[hover];
            return v === undefined ? [] : [{ s, v, text: `${value(v)}  ${s.label}`, note: s.notes?.[hover] }];
          })
          .sort((a, b) => b.v - a.v);

  return (
    <div ref={ref} className="relative min-h-0 flex-1">
      <svg
        key={W}
        ref={svg}
        viewBox={`0 0 ${W} ${H}`}
        className="h-full w-full touch-pan-y tabular-nums"
        role="img"
        aria-label={`${label}. Focus and use the arrow keys to read the values.`}
        tabIndex={0}
        onKeyDown={onKey}
        onFocus={() => setHover((h) => h ?? 0)}
        onBlur={() => setHover(null)}
      >
        {yAxis.ticks.map((t) => (
          <g key={t}>
            <line x1={pad.l} x2={W - pad.r} y1={sy(t)} y2={sy(t)} className="stroke-border" strokeWidth={1} />
            <text x={pad.l - 8} y={sy(t) + 4} textAnchor="end" className="fill-muted text-[11px] tabular-nums">
              {yAxis.format(t)}
            </text>
          </g>
        ))}
        <text x={pad.l} y={pad.t - 10} className="fill-muted text-[11px]">
          {yAxis.title}
        </text>
        {groups.map((g, i) => (
          <text key={g} x={cx(i)} y={H - pad.b + 16} textAnchor="middle" className="fill-muted text-[11px] tabular-nums">
            {g}
          </text>
        ))}
        <text x={W - pad.r} y={H - 4} textAnchor="end" className="fill-muted text-[11px]">
          {xTitle}
        </text>
        {hover !== null && <rect x={pad.l + band * hover} y={pad.t} width={band} height={H - pad.t - pad.b} className="fill-border" opacity={0.35} />}
        {series.map((s, k) =>
          s.values.map((v, i) => {
            if (v === undefined) return null;
            const x = cx(i) - (bar * series.length) / 2 + bar * k;
            const top = sy(Math.min(v, yAxis.max));
            return (
              <motion.rect
                key={`${s.id}-${i}`}
                data-bar={`${s.id}-${i}`}
                x={x + 1}
                width={Math.max(1, bar - 2)}
                className={clsx(fillOf[s.tone], strokeOf[s.tone])}
                fillOpacity={opacityOf(s)}
                strokeWidth={s.dash ? 1 : 0}
                initial={{ y: H - pad.b, height: 0 }}
                animate={{ y: top, height: H - pad.b - top }}
                transition={{ duration: reduced ? 0 : 0.8, delay: reduced ? 0 : 0.15 + i * 0.08 + k * 0.04, ease: easeInOut }}
              />
            );
          }),
        )}
        <rect x={pad.l} y={pad.t} width={W - pad.l - pad.r} height={H - pad.t - pad.b} fill="transparent" onPointerMove={pick} onPointerDown={pick} onPointerLeave={() => setHover(null)} />
        {hover !== null && <Readout x={cx(hover) + band / 2} W={W} heading={heading(hover)} rows={rows} />}
      </svg>
      <p className="sr-only" aria-live="polite">
        {hover === null ? "" : `${heading(hover)}: ${rows.map((r) => (r.note ? `${r.text}, ${r.note}` : r.text)).join("; ")}`}
      </p>
    </div>
  );
}

export function BarLegend({ series }: { series: Series[] }) {
  return (
    <ul className="flex flex-wrap gap-x-4 gap-y-1 text-[11px] text-muted">
      {series.map((s) => (
        <li key={s.id} className="flex items-center gap-1.5">
          <svg width="10" height="10" aria-hidden="true">
            <rect x="0.5" y="0.5" width="9" height="9" className={clsx(fillOf[s.tone], strokeOf[s.tone])} fillOpacity={opacityOf(s)} strokeWidth={s.dash ? 1 : 0} />
          </svg>
          {s.label}
        </li>
      ))}
    </ul>
  );
}
