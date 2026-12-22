"use client";

import { motion } from "motion/react";
import { groupedShape } from "@/content/kernels/grouped-attention";
import { Frame, Label } from "../frame";
import { useLoop } from "../loop";
import { StickyStory, type StoryStep } from "../sticky-story";

const { heads, kvHeads, group, warp } = groupedShape;

export const groupedAboutSizes = { heads, kvHeads, group, warp };

export const groupedAbout: StoryStep = {
  id: "about",
  title: "what grouping the heads means",
  body: (
    <>
      <p>
        While a token is decoded, attention takes that token&apos;s query in each of {heads} query heads, scores it against every key in the KV cache, turns the scores into weights with a softmax and adds up the cached values with those weights. TinyLlama keeps only {kvHeads} heads of keys and values: each one is shared by a group of {group} query heads, which is what grouped-query attention means. It makes the KV cache {group} times smaller.
      </p>
      <p>
        The decode attention kernels so far give every query head its own thread block. With grouped-query attention that means {group} blocks read the same keys and values, each converting every value for itself. The cache holds each key once, but the kernel reads it {group} times.
      </p>
      <p>
        Grouping turns that around: one block per KV head reads each key and value once, puts them in shared memory, and runs one warp for each of the {group} query heads of the group. The price is {group} times fewer blocks, which only pays when there are enough rows to keep the GPU busy.
      </p>
    </>
  ),
};

export const groupedAboutCaption = `illustrative: one row of TinyLlama's attention, ${heads} query heads in ${kvHeads} groups of ${group}, each group sharing one KV head`;

const left = 20;
const width = 512;
const qW = width / heads;
const gW = width / kvHeads;
const qY = 52;
const kvY = 112;
const blockY = 186;

export function GroupedAboutFigure() {
  const { on } = useLoop(14);
  return (
    <Frame label={`One row: ${heads} query heads share ${kvHeads} KV heads, ${group} to one. v2 launches ${heads} blocks, one per query head, so each KV head's keys and values are read ${group} times. The grouped kernel launches ${kvHeads} blocks, one per KV head, reads each once and runs ${group} warps, one per query head`}>
      <Label x={left} y={24} className="fill-text">{`one row: ${heads} query heads, ${kvHeads} KV heads, ${group} query heads to one`}</Label>
      {Array.from({ length: heads }, (_, i) => (
        <rect key={i} x={left + i * qW} y={qY} width={qW - 3} height={14} rx={2} className={Math.floor(i / group) % 2 ? "fill-accent/40" : "fill-accent/70"} />
      ))}
      <Label x={left} y={qY - 6}>query heads</Label>
      {Array.from({ length: kvHeads }, (_, g) => (
        <g key={g}>
          {Array.from({ length: group }, (_, j) => {
            const i = g * group + j;
            return <line key={j} x1={left + i * qW + (qW - 3) / 2} y1={qY + 14} x2={left + g * gW + gW / 2} y2={kvY} className="stroke-border" />;
          })}
          <rect x={left + g * gW + 8} y={kvY} width={gW - 16} height={24} rx={3} className="fill-surface stroke-border" />
          <Label x={left + g * gW + gW / 2} y={kvY + 16} anchor="middle" className="fill-text">{`KV head ${g}`}</Label>
        </g>
      ))}
      <motion.g {...on(0.02, 0.48, false)}>
        <Label x={left} y={blockY - 14} className="fill-text">{`v2: ${heads} blocks, one per query head`}</Label>
        {Array.from({ length: heads }, (_, i) => {
          const g = Math.floor(i / group);
          return (
            <g key={i}>
              <line x1={left + g * gW + gW / 2} y1={kvY + 24} x2={left + i * qW + (qW - 3) / 2} y2={blockY} className="stroke-baseline" strokeDasharray="2 2" />
              <rect x={left + i * qW} y={blockY} width={qW - 3} height={28} rx={2} className="fill-baseline/60" />
            </g>
          );
        })}
        <Label x={left} y={250}>{`each KV head's keys and values: ${group} reads, one per block`}</Label>
      </motion.g>
      <motion.g {...on(0.5, 0.97)}>
        <Label x={left} y={blockY - 14} className="fill-text">{`grouped: ${kvHeads} blocks, one per KV head`}</Label>
        {Array.from({ length: kvHeads }, (_, g) => (
          <g key={g}>
            <line x1={left + g * gW + gW / 2} y1={kvY + 24} x2={left + g * gW + gW / 2} y2={blockY} className="stroke-accent" strokeWidth={2} />
            <rect x={left + g * gW + 8} y={blockY} width={gW - 16} height={56} rx={3} className="fill-accent/10 stroke-accent" />
            {Array.from({ length: group }, (_, w) => (
              <rect key={w} x={left + g * gW + 14} y={blockY + 4 + w * 6} width={gW - 28} height={4} rx={1} className="fill-accent/70" />
            ))}
          </g>
        ))}
        <Label x={left} y={blockY + 76}>{`each block: one read of its KV head, ${group} warps of ${warp} threads, one per query head`}</Label>
      </motion.g>
      <motion.g {...on(0.62, 0.97)}>
        <Label x={left} y={blockY + 104} className="fill-accent">{`${group} times fewer reads, and ${group} times fewer blocks to fill the GPU with`}</Label>
      </motion.g>
      <Label x={left} y={378}>the keys and values live in the paged KV cache, one copy per KV head</Label>
    </Frame>
  );
}

export function GroupedAboutStory() {
  return <StickyStory kicker="the idea" steps={[groupedAbout]} caption={() => groupedAboutCaption} figure={() => <GroupedAboutFigure />} />;
}
