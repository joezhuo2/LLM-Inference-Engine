"use client";

import { motion } from "motion/react";
import { Frame, Label } from "@/components/kernels/frame";
import { useLoop } from "@/components/kernels/loop";
import { Key } from "@/components/scene-figures";
import { costScene, expertsScene, groupedScene, layersScene, mappedScene, soakScene, streamedScene } from "@/content/build-log";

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

const tileWindow = (k: number) => [0.04 + k * 0.15, 0.04 + (k + 1) * 0.15] as const;
const groupedTiles = 4;

export function GroupedFigure() {
  const { on, grow } = useLoop(14);
  const { groupSize, kvHeads, tile, rows, v2Us, groupedUs, v2Share, groupedShare } = groupedScene;
  const panels = [
    { x: 20, title: `v2: ${groupSize} reads of a tile`, note: `${groupSize} query heads, a block each`, tone: "fill-text", shared: false },
    { x: 296, title: "grouped: 1 read of a tile", note: `${groupSize} query heads, warps of one block`, tone: "fill-accent", shared: true },
  ];
  const bars = [
    { name: "v2", us: v2Us, share: v2Share, tone: "fill-baseline", text: "fill-text" },
    { name: "grouped", us: groupedUs, share: groupedShare, tone: "fill-accent", text: "fill-accent" },
  ];
  const headX = (x: number, q: number) => x + 13 + q * (218 / (groupSize - 1));
  return (
    <Frame label={`${groupSize} query heads score against the same keys and values. In v2 each head's block reads every tile of ${tile} tokens itself, ${groupSize} reads; the grouped kernel reads the tile once into shared memory and ${groupSize} warps score from that copy. At ${rows} rows attention went from ${count(v2Us)} to ${count(groupedUs)} µs of a step`}>
      {panels.map((p) => (
        <g key={p.title}>
          <Key x={p.x} y={22} className={p.tone}>{p.title}</Key>
          <Label x={p.x} y={42}>{`keys and values in VRAM, ${tile} tokens a tile`}</Label>
          {indices(groupedTiles).map((k) => {
            const [from, to] = tileWindow(k);
            const last = k === groupedTiles - 1;
            const x = p.x + k * 62;
            const end = last ? 0.94 : to;
            return (
              <g key={k}>
                <rect x={x} y={50} width={58} height={26} rx={3} className="fill-series-2/20 stroke-series-2" />
                <motion.g {...on(from, end, last)}>
                  <rect x={x} y={50} width={58} height={26} rx={3} className="fill-series-2" />
                  {p.shared ? (
                    <line x1={x + 29} y1={77} x2={p.x + 122} y2={118} strokeWidth={3} className="stroke-series-2" />
                  ) : (
                    indices(groupSize).map((q) => <line key={q} x1={x + 29} y1={77} x2={headX(p.x, q)} y2={194} strokeWidth={1.5} className="stroke-series-2" />)
                  )}
                </motion.g>
                {p.shared && (
                  <motion.g {...on(from + 0.04, end, last)}>
                    <rect x={p.x + 42} y={120} width={160} height={28} rx={3} className="fill-series-2/40" />
                    {indices(groupSize).map((q) => <line key={q} x1={p.x + 62 + q * (120 / (groupSize - 1))} y1={149} x2={headX(p.x, q)} y2={194} strokeWidth={1.5} className="stroke-accent" />)}
                  </motion.g>
                )}
              </g>
            );
          })}
          {p.shared && (
            <>
              <rect x={p.x + 42} y={120} width={160} height={28} rx={3} className="fill-none stroke-series-2" />
              <Key size={12} x={p.x + 122} y={138} anchor="middle">copy in shared memory</Key>
            </>
          )}
          {indices(groupSize).map((q) => (
            <g key={q}>
              <rect x={headX(p.x, q) - 13} y={196} width={26} height={24} rx={3} className="fill-surface" />
              <rect x={headX(p.x, q) - 13} y={196} width={26} height={24} rx={3} className="fill-accent/20 stroke-accent" />
              <Key size={12} x={headX(p.x, q)} y={212} anchor="middle">{`q${q}`}</Key>
            </g>
          ))}
          <Key size={12} x={p.x} y={240} className="fill-muted">{p.note}</Key>
        </g>
      ))}
      <Key x={20} y={280}>{`attention in a ${rows}-row decode step, measured`}</Key>
      {bars.map((b, k) => {
        const y = 292 + k * 28;
        const w = (290 * b.us) / v2Us;
        return (
          <g key={b.name}>
            <Key x={20} y={y + 14} className={b.text}>{b.name}</Key>
            <motion.rect x={90} y={y} width={w} height={18} rx={3} className={b.tone} {...grow(0.66 + k * 0.05, 0.74 + k * 0.05)} />
            <motion.g {...on(0.74 + k * 0.05)}>
              <Key size={12} x={98 + w} y={y + 14} className={b.text}>{`${count(b.us)} µs, ${b.share}% of the GPU time`}</Key>
            </motion.g>
          </g>
        );
      })}
      <Label x={20} y={388}>{`the drawing shows one row and one of its ${kvHeads} key heads`}</Label>
    </Frame>
  );
}

const pageCols = 5;
const pageRows = 8;
const pageX = (file: number, page: number) => 24 + file * 75 + (page % pageCols) * 12;
const pageY = (page: number) => 134 + Math.floor(page / pageCols) * 12;
const touches = [
  { file: 2, pages: [11, 12, 13] },
  { file: 4, pages: [27, 28] },
  { file: 5, pages: [6, 7, 8] },
];
const touched = touches.flatMap((t, k) => t.pages.map((page, i) => ({ file: t.file, page, at: 0.42 + k * 0.13 + i * 0.012 })));

export function MappedFigure() {
  const { on, move } = useLoop(14);
  const { gb, files, vramGb } = mappedScene;
  return (
    <Frame label={`A ${gb} GB model in ${files} files beside ${vramGb.toFixed(1)} GB of GPU memory. Opening it reads the header of each file and maps the rest, so no weight is read; when something touches a weight, only the pages that hold it are read from disk`}>
      <Key x={20} y={22}>{`${gb} GB of weights`}</Key>
      <rect x={20} y={30} width={520} height={14} rx={2} className="fill-baseline" />
      <rect x={20} y={52} width={(520 * vramGb) / gb} height={14} rx={2} className="fill-accent" />
      <Key x={28 + (520 * vramGb) / gb} y={64} className="fill-accent">{`${vramGb.toFixed(1)} GB on the GPU, to the same scale`}</Key>
      <Key x={20} y={104}>{`open: read ${files} headers, map the rest`}</Key>
      {indices(files).map((file) => (
        <g key={file}>
          <rect x={20 + file * 75} y={114} width={66} height={118} rx={3} className="fill-surface stroke-border" />
          <rect x={24 + file * 75} y={118} width={58} height={10} rx={1} className="fill-none stroke-accent" />
          <motion.rect x={24 + file * 75} y={118} width={58} height={10} rx={1} className="fill-accent" {...on(0.05 + file * 0.03)} />
          {indices(pageCols * pageRows).map((page) => (
            <rect key={page} x={pageX(file, page)} y={pageY(page)} width={10} height={10} rx={1} className="fill-baseline/25" />
          ))}
          <Label x={53 + file * 75} y={248} anchor="middle">{`file ${file + 1}`}</Label>
        </g>
      ))}
      <Key x={20} y={284}>touch a weight: only its pages are read</Key>
      <rect x={20} y={294} width={520} height={36} rx={3} className="fill-none stroke-border" />
      <Label x={530} y={316} anchor="end">in memory</Label>
      {touched.map((p, i) => (
        <g key={i}>
          <motion.rect x={pageX(p.file, p.page)} y={pageY(p.page)} width={10} height={10} rx={1} className="fill-series-2" {...on(p.at)} />
          <motion.rect x={pageX(p.file, p.page)} y={pageY(p.page)} width={10} height={10} rx={1} className="fill-series-2" {...move(p.at + 0.02, p.at + 0.1, 34 + i * 16 - pageX(p.file, p.page), 307 - pageY(p.page), true, 0.94)} />
        </g>
      ))}
      <rect x={20} y={346} width={10} height={10} rx={1} className="fill-accent" />
      <Key size={12} x={36} y={356}>header: shape, tokenizer, tensor list</Key>
      <rect x={300} y={346} width={10} height={10} rx={1} className="fill-baseline/25" />
      <Key size={12} x={316} y={356}>mapped, still on disk</Key>
      <Label x={20} y={388}>illustrative: which pages are touched; the files are not drawn to size</Label>
    </Frame>
  );
}

const picks = [[3, 0], [0, 1], [3, 1], [0, 4], [1, 3], [4, 0]];
const drawnExperts = 5;
const sorted = indices(drawnExperts).map((e) => picks.flatMap((p, token) => p.flatMap((x, slot) => (x === e ? [{ token, slot }] : []))));
const tokenY = (token: number) => 66 + token * 43;
const groupTop = sorted.map((_, e) => 64 + sorted.slice(0, e).reduce((y, g) => y + Math.max(1, g.length) * 18 + 9, 0));
const toWrite = [
  { name: "pick", x: 62, w: 76 },
  { name: "gather", x: 182, w: 48 },
  { name: "add back", x: 432, w: 60 },
];

export function ExpertsFigure() {
  const { on, move } = useLoop(14);
  const { experts, perToken } = expertsScene;
  const moves = sorted.flatMap((g, e) => g.map((r, i) => ({ ...r, e, y: groupTop[e] + i * 18 })));
  return (
    <Frame label={`${picks.length} tokens each pick ${picks[0].length} of ${drawnExperts} experts. The picks are sorted by expert, so each expert runs one matrix product over the rows of all its tokens, an expert nobody picked is skipped, and the results are added back to each token. Picking, gathering and adding back are the three kernels still to be written`}>
      <Key x={20} y={22}>token rows sorted by expert</Key>
      {toWrite.map((k) => (
        <g key={k.name}>
          <rect x={k.x} y={36} width={k.w} height={294} rx={4} strokeDasharray="4 3" className="fill-warn/5 stroke-warn" />
          <Key size={12} x={k.x + k.w / 2} y={52} anchor="middle" className="fill-warn">{k.name}</Key>
        </g>
      ))}
      <Key size={12} x={242} y={52}>one product per expert</Key>
      {picks.map((p, token) => (
        <g key={token}>
          {[20, 504].map((x) => (
            <g key={x}>
              <rect x={x} y={tokenY(token)} width={36} height={24} rx={3} className="fill-accent/15 stroke-accent" />
              <Key size={12} x={x + 18} y={tokenY(token) + 16} anchor="middle">{`t${token}`}</Key>
            </g>
          ))}
          {p.map((e, slot) => (
            <motion.g key={slot} {...on(0.05 + token * 0.02)}>
              <rect x={68 + slot * 34} y={tokenY(token)} width={30} height={24} rx={3} className="fill-text/10" />
              <Key size={12} x={83 + slot * 34} y={tokenY(token) + 16} anchor="middle">{`e${e}`}</Key>
            </motion.g>
          ))}
        </g>
      ))}
      {moves.map((m, i) => {
        const x = 68 + m.slot * 34;
        const y = tokenY(m.token) + 4;
        return (
          <motion.g key={i} {...move(0.2 + i * 0.02, 0.3 + i * 0.02, 189 - x, m.y - y, true, 0.94)}>
            <rect x={x} y={y} width={34} height={16} rx={2} className="fill-surface" />
            <rect x={x} y={y} width={34} height={16} rx={2} className="fill-accent/15 stroke-accent" />
            <Key size={12} x={x + 17} y={y + 12.5} anchor="middle">{`t${m.token}`}</Key>
          </motion.g>
        );
      })}
      {sorted.map((g, e) => {
        const h = Math.max(1, g.length) * 18 - 2;
        const t = 0.56 + e * 0.04;
        return (
          <g key={e}>
            <rect x={242} y={groupTop[e]} width={150} height={h} rx={3} className="fill-none stroke-border" strokeDasharray={g.length ? undefined : "3 3"} />
            {g.length > 0 && <motion.rect x={242} y={groupTop[e]} width={150} height={h} rx={3} className="fill-accent/25 stroke-accent" {...on(t)} />}
            <Key size={12} x={317} y={groupTop[e] + h / 2 + 4.5} anchor="middle" className={g.length ? "fill-text" : "fill-muted"}>{g.length ? `expert ${e}: ${g.length} rows` : `expert ${e}: skipped`}</Key>
          </g>
        );
      })}
      {moves.map((m, i) => (
        <motion.line key={i} x1={394} y1={m.y + 8} x2={502} y2={tokenY(m.token) + 12} strokeWidth={1.5} className="stroke-accent" {...on(0.78)} />
      ))}
      <rect x={20} y={344} width={18} height={12} rx={2} strokeDasharray="4 3" className="fill-warn/5 stroke-warn" />
      <Key size={12} x={46} y={355} className="fill-warn">the three kernels still to be written by hand</Key>
      <Label x={20} y={388}>{`illustrative picks: OLMoE has ${experts} experts a layer and a token picks ${perToken}`}</Label>
    </Frame>
  );
}

const gridCols = 48;
const gridPitch = 520 / gridCols;
const streamedTokens = [
  { from: 0.04, to: 0.32, stride: 61, start: 17 },
  { from: 0.34, to: 0.62, stride: 67, start: 5 },
  { from: 0.64, to: 0.94, stride: 59, start: 38 },
];

export function StreamedFigure() {
  const { on, move, grow } = useLoop(15);
  const { experts, perToken, gb, cacheMib, without, cached, readGib, replyTokens } = streamedScene;
  const hits = Math.floor(perToken / 3);
  const bars = [
    { name: "no cache", v: without, tone: "fill-baseline", text: "fill-text" },
    { name: `${count(cacheMib)} MiB cache`, v: cached, tone: "fill-accent", text: "fill-accent" },
  ];
  return (
    <Frame label={`One layer has ${experts} experts and a token uses ${perToken}. A few of them are already in a ${count(cacheMib)} MiB cache on the GPU; the others are read from the ${gb} GB on disk first. llama.cpp writes ${without} tokens per second without the cache and ${cached} with it, and read ${readGib.toFixed(0)} GiB from disk for one ${replyTokens}-token answer`}>
      <Key x={20} y={22}>{`one layer: ${experts} experts, a token uses ${perToken}`}</Key>
      {indices(experts).map((i) => (
        <rect key={i} x={20 + (i % gridCols) * gridPitch} y={32 + Math.floor(i / gridCols) * 11} width={gridPitch - 2} height={9} rx={1} className="fill-baseline/30" />
      ))}
      <rect x={20} y={148} width={190} height={50} rx={4} className="fill-warn/10 stroke-warn" />
      <Key x={32} y={169}>disk</Key>
      <Key size={12} x={32} y={187}>{`${gb} GB, all experts`}</Key>
      <rect x={350} y={148} width={190} height={50} rx={4} className="fill-accent/10 stroke-accent" />
      <Key x={362} y={169}>cache on the GPU</Key>
      <Key size={12} x={362} y={187}>{`${count(cacheMib)} MiB, a few experts`}</Key>
      <line x1={214} x2={346} y1={173} y2={173} strokeDasharray="3 4" className="stroke-muted" />
      {streamedTokens.map((t, k) => {
        const last = k === streamedTokens.length - 1;
        return (
          <g key={k}>
            <motion.g {...on(t.from, t.to, last)}>
              <Key x={540} y={22} anchor="end" className="fill-accent">{`token ${k + 1}`}</Key>
              {indices(perToken).map((i) => {
                const e = (t.start + i * t.stride) % experts;
                return <rect key={i} x={19 + (e % gridCols) * gridPitch} y={31 + Math.floor(e / gridCols) * 11} width={gridPitch} height={11} rx={1} className={i < hits ? "fill-accent" : "fill-warn"} />;
              })}
            </motion.g>
            {indices(perToken - hits).map((i) => (
              <motion.rect key={i} x={216} y={168} width={10} height={10} rx={1} className="fill-warn" {...move(t.from + 0.04 + i * 0.03, t.from + 0.13 + i * 0.03, 118, 0, false)} />
            ))}
          </g>
        );
      })}
      <rect x={20} y={212} width={10} height={10} rx={1} className="fill-warn" />
      <Key size={12} x={36} y={222}>read from disk first</Key>
      <rect x={350} y={212} width={10} height={10} rx={1} className="fill-accent" />
      <Key size={12} x={366} y={222}>already on the GPU</Key>
      <Key x={20} y={260}>tokens per second in llama.cpp, measured</Key>
      {bars.map((b, k) => {
        const y = 270 + k * 26;
        const w = (330 * b.v) / cached;
        return (
          <g key={b.name}>
            <Key size={12} x={20} y={y + 13} className={b.text}>{b.name}</Key>
            <motion.rect x={136} y={y} width={w} height={18} rx={3} className={b.tone} {...grow(0.2 + k * 0.06, 0.3 + k * 0.06)} />
            <motion.g {...on(0.3 + k * 0.06)}>
              <Key x={144 + w} y={y + 14} className={b.text}>{b.v}</Key>
            </motion.g>
          </g>
        );
      })}
      <motion.g {...on(0.48)}>
        <Key x={20} y={346}>{`${readGib.toFixed(0)} GiB read from disk for one ${replyTokens}-token answer`}</Key>
      </motion.g>
      <Label x={20} y={370}>each bar is one short run, with the same settings but the cache</Label>
      <Label x={20} y={388}>illustrative: which experts a token uses, and how many are in the cache</Label>
    </Frame>
  );
}

export function LayersFigure() {
  const { on } = useLoop(14);
  const { layers, firstPct, pct, tinyKb, gb } = layersScene;
  const pitch = 520 / layers;
  const rows = [
    { name: "llama.cpp", y: 52, tone: "fill-baseline", text: "fill-text" },
    { name: "engine", y: 122, tone: "fill-accent", text: "fill-accent" },
  ];
  return (
    <Frame label={`The same tokens go through TinyLlama's ${layers} layers in llama.cpp and in the engine. After every layer the two outputs are compared: at most ${firstPct}% apart after the first layer and ${pct}% after the others. For DeepSeek V4.1 Flash, ${gb} GB, a ${tinyKb} KB model with random weights and the same architecture is kept in the repository`}>
      <Key x={20} y={22}>{`TinyLlama, one box per layer: ${layers}`}</Key>
      {rows.map((r) => (
        <g key={r.name}>
          <Key size={12} x={20} y={r.y - 7} className={r.text}>{r.name}</Key>
          {indices(layers).map((i) => (
            <g key={i}>
              <rect x={20 + i * pitch} y={r.y} width={pitch - 4} height={28} rx={2} className="fill-baseline/20" />
              <motion.rect x={20 + i * pitch} y={r.y} width={pitch - 4} height={28} rx={2} className={r.tone} {...on(0.04 + i * 0.022)} />
            </g>
          ))}
        </g>
      ))}
      {indices(layers).map((i) => (
        <motion.line key={i} x1={18 + (i + 0.5) * pitch} x2={18 + (i + 0.5) * pitch} y1={84} y2={104} strokeWidth={2} className="stroke-accent" {...on(0.055 + i * 0.022)} />
      ))}
      <Key size={12} x={20} y={176}>{`largest difference allowed: ${firstPct}% after the first layer, ${pct}% after the others`}</Key>
      <Key x={20} y={222}>DeepSeek V4.1 Flash, before it has a runner</Key>
      <rect x={20} y={234} width={250} height={92} rx={4} className="fill-warn/10 stroke-warn" />
      <Key x={34} y={260}>{`${gb} GB`}</Key>
      <Key size={12} x={34} y={280}>the real weights</Key>
      <Key size={12} x={34} y={298}>only on the laptop</Key>
      <motion.g {...on(0.6)}>
        <rect x={290} y={234} width={250} height={92} rx={4} className="fill-accent/10 stroke-accent" />
        <Key x={304} y={260} className="fill-accent">{`${tinyKb} KB`}</Key>
        <Key size={12} x={304} y={280}>random weights, same architecture</Key>
        <Key size={12} x={304} y={298}>read by the checks on every change</Key>
      </motion.g>
      <Label x={20} y={388}>illustrative: the boxes show the order of the checks, not measured differences</Label>
    </Frame>
  );
}
