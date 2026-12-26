"use client";

import clsx from "clsx";
import { cellKey, type Deck, laneTotal, partOf } from "@/lib/dashboard/layer-times";
import { FREE, RESERVED } from "@/lib/dashboard/model";
import { type Feed, slotColor } from "../feed";
import type { Picked } from "./scene";

const fmt = (v: number) => v.toLocaleString("en-US");
export const micros = (v: number) => `${v >= 100 ? fmt(Math.round(v)) : v.toFixed(1)} µs`;

export function describe(part: Picked, deck: Deck, timed: boolean, feed: Feed): string {
  if (part.kind === "request") return `request ${part.id}`;
  if (part.kind === "blocks") return part.count === 1 ? `block ${fmt(part.first)}` : `blocks ${fmt(part.first)} to ${fmt(Math.min(part.first + part.count, feed.model.totalBlocks) - 1)}`;
  const us = usOf(deck, part.op, part.layer);
  return `${part.layer === null ? "" : `layer ${part.layer} · `}${partOf(part.op).name}${timed ? ` · ${micros(us)}` : ""}`;
}

function usOf(deck: Deck, op: string, layer: number | null): number {
  return layer === null ? laneTotal(deck, op) : (deck.cells.get(cellKey(op, layer)) ?? 0);
}

function Row({ label, value }: { label: string; value: React.ReactNode }) {
  return (
    <div className="flex justify-between gap-3 border-t border-border py-1.5">
      <dt className="text-muted">{label}</dt>
      <dd className="min-w-0 truncate text-right text-text">{value}</dd>
    </div>
  );
}

function Back({ onBack }: { onBack: () => void }) {
  return (
    <button type="button" onClick={onBack} className="pressable link-hover rounded border border-border px-2 py-1 text-accent">
      ‹ all kernels
    </button>
  );
}

function Kernels({ deck, color, pick }: { deck: Deck; color: string; pick: (p: Picked) => void }) {
  const ops: { op: string; layer: number | null }[] = [...deck.first.map(([op]) => ({ op, layer: null })), ...deck.lanes.map((op) => ({ op, layer: 0 })), ...deck.last.map(([op]) => ({ op, layer: null }))];
  const most = Math.max(...ops.map(({ op }) => laneTotal(deck, op)), 1);
  return (
    <ul className="space-y-0.5">
      {ops.map(({ op, layer }) => {
        const us = laneTotal(deck, op);
        return (
          <li key={op}>
            <button type="button" onClick={() => pick({ kind: "op", op, layer })} className="pressable grid w-full grid-cols-[6rem_1fr_4.5rem_2.75rem] items-center gap-2 rounded px-1.5 py-1 text-left hover:bg-accent-dim">
              <span className="truncate text-text">{partOf(op).name}</span>
              <span aria-hidden className="h-1.5 overflow-hidden rounded-sm bg-border">
                <span className="block h-full origin-left rounded-sm transition-transform duration-200 motion-reduce:transition-none" style={{ background: color, transform: `scaleX(${us / most})` }} />
              </span>
              <span className="text-right text-text">{micros(us)}</span>
              <span className="text-right text-muted">{((100 * us) / (deck.total || 1)).toFixed(us / deck.total < 0.1 ? 1 : 0)}%</span>
            </button>
          </li>
        );
      })}
    </ul>
  );
}

function Kernel({ deck, op, layer, timed, color, pick }: { deck: Deck; op: string; layer: number | null; timed: boolean; color: string; pick: (p: Picked) => void }) {
  const us = usOf(deck, op, layer);
  const all = laneTotal(deck, op);
  const layers = Array.from({ length: deck.layers }, (_, i) => usOf(deck, op, i));
  const most = Math.max(...layers, 1e-6);
  const go = (d: number) => pick({ kind: "op", op, layer: Math.min(deck.layers - 1, Math.max(0, (layer ?? 0) + d)) });
  return (
    <div className="space-y-3">
      <div>
        <p className="text-sm text-text">
          {partOf(op).name}
          {layer !== null && <span className="text-muted">, layer {layer}</span>}
        </p>
        <p className="mt-1 leading-relaxed text-muted">{partOf(op).does}</p>
      </div>
      {timed && (
        <dl>
          {layer !== null && <Row label="this layer" value={micros(us)} />}
          {layer !== null && <Row label={`all ${deck.layers} layers`} value={micros(all)} />}
          {layer === null && <Row label="once per step" value={micros(all)} />}
          <Row label="share of the step's kernels" value={`${((100 * all) / (deck.total || 1)).toFixed(1)}%`} />
        </dl>
      )}
      {layer !== null && (
        <div className="space-y-2">
          {timed && (
            <div aria-hidden className="flex h-14 items-end gap-px">
              {layers.map((v, i) => (
                <button key={i} type="button" tabIndex={-1} title={`layer ${i}: ${micros(v)}`} onClick={() => pick({ kind: "op", op, layer: i })} className="flex h-full min-w-0 flex-1 items-end">
                  <span className={clsx("w-full rounded-t-sm transition-[height] duration-200 motion-reduce:transition-none", i !== layer && "opacity-45 hover:opacity-80")} style={{ background: color, height: `${Math.max(2, (100 * v) / most)}%` }} />
                </button>
              ))}
            </div>
          )}
          <div className="flex items-center gap-2">
            <button type="button" onClick={() => go(-1)} disabled={layer === 0} aria-label="layer before" className="pressable rounded border border-border px-2 py-1 text-text disabled:opacity-40">
              ‹
            </button>
            <button type="button" onClick={() => go(1)} disabled={layer === deck.layers - 1} aria-label="layer after" className="pressable rounded border border-border px-2 py-1 text-text disabled:opacity-40">
              ›
            </button>
            <span className="text-muted">
              layer {layer} of 0 to {deck.layers - 1}
            </span>
          </div>
        </div>
      )}
    </div>
  );
}

function Request({ feed, id }: { feed: Feed; id: number }) {
  const seq = feed.model.seqs.get(id);
  if (!seq) return <p className="text-muted">Request {id} has not started at this step.</p>;
  return (
    <div className="space-y-3">
      <p className="flex items-center gap-2 text-sm text-text">
        <span aria-hidden className="size-2.5 rounded-sm" style={{ background: slotColor(seq.running ? seq.slot : -1) }} />
        request {id}
      </p>
      <dl>
        <Row label="state" value={seq.running ? "in the batch" : seq.finished >= 0 ? "finished" : "waiting"} />
        {seq.prompt !== null && <Row label="prompt" value={`${fmt(seq.prompt)} tokens`} />}
        <Row label="written so far" value={`${fmt(seq.outputs.length)} tokens`} />
        <Row label="KV blocks held" value={fmt(seq.blocks.length)} />
      </dl>
      <p className="line-clamp-6 whitespace-pre-wrap break-words leading-relaxed text-text">{seq.text.slice(-400) || "no text yet"}</p>
    </div>
  );
}

function Blocks({ feed, first, count, label, pick }: { feed: Feed; first: number; count: number; label: string; pick: (p: Picked) => void }) {
  const { model } = feed;
  const ids = Array.from({ length: Math.max(0, Math.min(count, model.totalBlocks - first)) }, (_, i) => first + i);
  const held = ids.filter((b) => model.owner[b] !== FREE && model.owner[b] !== RESERVED);
  const owners = [...new Set(held.map((b) => model.owner[b]).filter((o) => o >= 0))];
  const owner = owners.length === 1 ? model.seqs.get(owners[0]) : undefined;
  const at = owner && count === 1 ? owner.blocks.indexOf(first) : -1;
  return (
    <div className="space-y-3">
      <div>
        <p className="text-sm text-text">{label}</p>
        <p className="mt-1 leading-relaxed text-muted">A block holds the keys and values of {model.blockSize} tokens, in every layer.</p>
      </div>
      <dl>
        {count === 1 ? (
          <Row label="state" value={model.owner[first] === RESERVED ? "reserved for padding" : held.length ? "held" : "free"} />
        ) : (
          <Row label="held" value={`${held.length} of ${ids.length}`} />
        )}
        {owner && at >= 0 && <Row label="tokens in it" value={`${model.filled(owner, at)} of ${model.blockSize}`} />}
        {owner && at >= 0 && <Row label="place in the request" value={`block ${at + 1} of ${owner.blocks.length}`} />}
        {owners.length > 1 && <Row label="requests" value={owners.join(", ")} />}
      </dl>
      {owner && (
        <button type="button" onClick={() => pick({ kind: "request", id: owner.id })} className="pressable flex items-center gap-2 rounded border border-border px-2 py-1 text-text">
          <span aria-hidden className="size-2.5 rounded-sm" style={{ background: slotColor(owner.slot) }} />
          request {owner.id}
        </button>
      )}
    </div>
  );
}

export function PartPanel({ feed, deck, timed, prefill, picked, pick, empty }: { feed: Feed; deck: Deck; timed: boolean; prefill: boolean; picked: Picked | null; pick: (p: Picked | null) => void; empty: React.ReactNode }) {
  const color = prefill ? "var(--series-2)" : "var(--series-1)";
  if (!picked) return timed ? <Kernels deck={deck} color={color} pick={pick} /> : <div className="leading-relaxed text-muted">{empty}</div>;
  return (
    <div className="space-y-3">
      <Back onBack={() => pick(null)} />
      {picked.kind === "op" && <Kernel deck={deck} op={picked.op} layer={picked.layer} timed={timed} color={color} pick={pick} />}
      {picked.kind === "request" && <Request feed={feed} id={picked.id} />}
      {picked.kind === "blocks" && <Blocks feed={feed} first={picked.first} count={picked.count} label={describe(picked, deck, timed, feed)} pick={pick} />}
    </div>
  );
}
