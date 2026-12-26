"use client";

import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { type Deck, deckOf, type GpuTimes, type LayerTimes, partOf, profileFor } from "@/lib/dashboard/layer-times";
import { usePrefersReducedMotion } from "@/lib/reduced-motion";
import { Key, Panel } from "../dashboard";
import type { Feed } from "../feed";
import { poolWindow } from "../kv-pool";
import { describe, PartPanel } from "./part-panel";
import type { Picked, Scene } from "./scene";

const WAVE_MIN_S = 0.25;
const PANEL_MS = 200;
const plainOps = ["qkv", "rope", "write_kv", "attention", "o_proj", "add1_norm2", "gate_up", "swiglu", "down", "add2_norm1"];

type Shown = { deck: Deck; timed: boolean; prefill: boolean; source: string };

function flatTimes(layers: number): GpuTimes {
  const zero = (n: number) => Array.from({ length: n }, () => 0);
  return { embedding: [0], norm1: [0], ...Object.fromEntries(plainOps.map((op) => [op, zero(layers)])), final_norm: [0], lm_head: [0] };
}

const plural = (n: number, word: string) => `${n.toLocaleString("en-US")} ${word}${n === 1 ? "" : "s"}`;

function reader(times: LayerTimes | null, layers: number) {
  const cache = new Map<string, Shown>();
  const flat: Shown = { deck: deckOf(flatTimes(layers)), timed: false, prefill: false, source: "" };
  const most = { peak: 0, warmest: 0 };
  const widen = (deck: Deck) => {
    most.peak = Math.max(most.peak, deck.peak);
    most.warmest = Math.max(most.warmest, deck.warmest);
  };
  if (times) for (const p of [times.prefill, ...Object.values(times.decode)]) widen(deckOf(p.us));
  return (feed: Feed): Shown & { peak: number; warmest: number } => {
    const step = feed.pending ?? feed.model.last;
    if (feed.live) {
      const at = feed.timed;
      if (!at?.gpu_us) return { ...flat, prefill: step?.kind === "prefill", ...most };
      const key = `step ${at.index}`;
      let shown = cache.get(key);
      if (!shown) {
        cache.clear();
        shown = { deck: deckOf(at.gpu_us), timed: true, prefill: at.kind === "prefill", source: `step ${at.index.toLocaleString("en-US")}, ${at.kind}, ${plural(at.seqs.length, "row")}, timed on this GPU` };
        cache.set(key, shown);
      }
      return { ...shown, peak: shown.deck.peak, warmest: shown.deck.warmest };
    }
    if (!times) return { ...flat, prefill: step?.kind === "prefill", ...most };
    const kind = step?.kind ?? "decode";
    const { profile, rows } = profileFor(times, kind, step?.seqs.length ?? 1);
    const key = `${kind} ${rows}`;
    let shown = cache.get(key);
    if (!shown) {
      shown = { deck: deckOf(profile.us), timed: true, prefill: rows === null, source: rows === null ? `median of ${plural(profile.steps, "prefill step")}` : `median of ${plural(profile.steps, "decode step")} with ${plural(rows, "row")}` };
      cache.set(key, shown);
    }
    return { ...shown, ...most };
  };
}

export function Xray({ feed, times, layers, highWater, speed, caption, untimed, onFail }: { feed: Feed; times: LayerTimes | null; layers: number; highWater: number; speed: number; caption: React.ReactNode; untimed: React.ReactNode; onFail: () => void }) {
  const reduced = usePrefersReducedMotion();
  const host = useRef<HTMLDivElement>(null);
  const canvas = useRef<HTMLCanvasElement>(null);
  const overlay = useRef<HTMLDivElement>(null);
  const tag = useRef<HTMLDivElement>(null);
  const wrote = useRef<HTMLUListElement>(null);
  const scene = useRef<Scene | null>(null);
  const read = useMemo(() => reader(times, layers), [times, layers]);
  const [picked, setPicked] = useState<Picked | null>(null);
  const [shown, setShown] = useState<Shown>(() => read(feed));
  const [, setTick] = useState(0);
  const [ready, setReady] = useState(false);
  const [turned, setTurned] = useState(false);
  const hovered = useRef<Picked | null>(null);
  const windowSize = useRef(0);
  const slow = useRef(false);
  const args = useRef({ picked, speed, highWater, read });

  const place = useCallback((s: Scene) => {
    for (const el of overlay.current?.querySelectorAll<HTMLElement>("[data-spot]") ?? []) {
      const at = s.project(el.dataset.spot!);
      el.style.visibility = at ? "visible" : "hidden";
      if (at) el.style.transform = `translate(${at.x.toFixed(1)}px, ${at.y.toFixed(1)}px)`;
    }
    const el = tag.current;
    if (!el) return;
    const span = s.current();
    const part: Picked | null = hovered.current ?? (span ? { kind: "op", op: span.op, layer: span.layer } : null);
    const at = hovered.current ? s.over(hovered.current) : s.ahead();
    el.style.opacity = at ? "1" : "0";
    if (!part || !at) return;
    const { read } = args.current;
    const now = read(feed);
    el.textContent = describe(part, now.deck, now.timed, feed);
    const half = el.offsetWidth / 2 + 6;
    el.style.transform = `translate(${Math.min(s.width - half, Math.max(half, at.x)).toFixed(1)}px, ${Math.max(28, at.y).toFixed(1)}px) translate(-50%, -100%)`;
  }, [feed]);

  const push = useCallback(() => {
    const s = scene.current;
    if (!s) return;
    const { picked, speed, highWater, read } = args.current;
    const now = read(feed);
    const step = feed.pending ?? feed.model.last;
    const length = step ? step.end_s - step.start_s : 0;
    slow.current = !feed.live && !!feed.pending && now.timed && (!feed.playing || length / speed >= WAVE_MIN_S);
    windowSize.current = Math.max(windowSize.current, poolWindow(Math.max(highWater, feed.model.highWater)));
    s.show({
      deck: now.deck,
      peak: now.peak,
      warmest: now.warmest,
      prefill: now.prefill,
      progress: slow.current ? feed.progress : null,
      rows: step?.seqs ?? [],
      model: feed.model,
      blocks: windowSize.current,
      picked,
    });
    const list = wrote.current;
    const last = feed.model.last;
    if (!list) return;
    const readable = !!last && !feed.live && (!feed.playing || slow.current);
    list.style.opacity = readable ? "1" : "0";
    if (!readable || list.dataset.step === String(last.index)) return;
    list.dataset.step = String(last.index);
    list.replaceChildren(
      ...last.seqs.slice(0, 8).map((id, i) => {
        const li = document.createElement("li");
        li.className = "flex items-center gap-1.5 whitespace-pre";
        const dot = document.createElement("span");
        dot.className = "size-2 shrink-0 rounded-full";
        const slot = feed.model.stepSlots.at(-1)?.[i] ?? -1;
        dot.style.background = slot >= 0 ? `var(--req-${slot + 1})` : "var(--baseline)";
        const word = document.createElement("span");
        word.className = "max-w-24 truncate";
        word.textContent = last.tokens[i]?.text.replaceAll("\n", "↵").trim() || "␣";
        li.append(dot, word);
        return li;
      }),
    );
  }, [feed]);

  useEffect(() => {
    args.current = { picked, speed, highWater, read };
    push();
  }, [picked, speed, highWater, read, push, ready]);

  useEffect(() => {
    let timer = 0;
    const refresh = () => {
      timer = 0;
      const now = args.current.read(feed);
      setShown((was) => (was.deck === now.deck && was.source === now.source ? was : now));
      if (args.current.picked && args.current.picked.kind !== "op") setTick((n) => n + 1);
    };
    const unsubscribe = feed.subscribe(() => {
      push();
      timer ||= window.setTimeout(refresh, PANEL_MS);
    });
    refresh();
    return () => {
      unsubscribe();
      clearTimeout(timer);
    };
  }, [feed, push, read]);

  const fail = useRef(onFail);
  useEffect(() => {
    fail.current = onFail;
  }, [onFail]);

  useEffect(() => {
    let alive = true;
    void import("./scene")
      .then(({ Scene: Make }) => {
        if (!alive || !canvas.current || !host.current) return;
        scene.current = new Make({ canvas: canvas.current, host: host.current, reduced: matchMedia("(prefers-reduced-motion: reduce)").matches, onFrame: place, onLost: () => fail.current() });
        setReady(true);
      })
      .catch(() => alive && fail.current());
    return () => {
      alive = false;
      scene.current?.dispose();
      scene.current = null;
    };
  }, [place]);

  useEffect(() => scene.current?.still(reduced), [reduced, ready]);

  const drag = useRef<{ x: number; y: number; moved: boolean; touch: boolean } | null>(null);
  const local = (e: React.PointerEvent) => {
    const box = host.current!.getBoundingClientRect();
    return { x: e.clientX - box.left, y: e.clientY - box.top };
  };
  const point = (part: Picked | null) => {
    hovered.current = part;
    scene.current?.point(part);
    if (host.current) host.current.style.cursor = part ? "pointer" : "grab";
  };

  const { deck, timed, prefill, source } = shown;
  return (
    <>
      <Panel
        title="X-ray"
        className="md:col-span-2"
        legend={
          <span className="flex gap-3">
            <Key color="var(--series-2)" label="prefill" />
            <Key color="var(--series-1)" label="decode" />
          </span>
        }
      >
        <div
          ref={host}
          className="relative h-[27rem] touch-pan-y select-none overflow-hidden lg:h-[27rem]"
          onPointerDown={(e) => {
            if (e.button !== 0) return;
            drag.current = { ...local(e), moved: false, touch: e.pointerType === "touch" };
            e.currentTarget.setPointerCapture(e.pointerId);
          }}
          onPointerMove={(e) => {
            const at = local(e);
            const d = drag.current;
            if (!d) return e.pointerType === "touch" ? undefined : point(scene.current?.hit(at.x, at.y) ?? null);
            const [dx, dy] = [at.x - d.x, at.y - d.y];
            if (!d.moved && Math.hypot(dx, dy) < 5) return;
            point(null);
            drag.current = { ...at, moved: true, touch: d.touch };
            scene.current?.turnBy(-dx * 0.3, d.touch ? 0 : dy * 0.2);
            setTurned(true);
          }}
          onPointerUp={(e) => {
            const at = local(e);
            if (drag.current && !drag.current.moved) setPicked(scene.current?.hit(at.x, at.y, e.pointerType === "touch" ? 14 : 6) ?? null);
            drag.current = null;
          }}
          onPointerCancel={() => {
            drag.current = null;
          }}
          onPointerLeave={() => point(null)}
        >
          <canvas ref={canvas} aria-hidden className="absolute inset-0 size-full" />
          <div ref={overlay} aria-hidden className={`pointer-events-none absolute inset-0 text-[11px] leading-none text-muted transition-opacity duration-300 motion-reduce:transition-none ${ready ? "" : "opacity-0"}`}>
            {deck.lanes.map((op) => (
              <span key={op} data-spot={`lane:${op}`} className="absolute left-0 top-0 hidden md:block">
                <span className="block -translate-x-full -translate-y-1/2 whitespace-nowrap">{partOf(op).name}</span>
              </span>
            ))}
            {Array.from({ length: deck.layers }, (_, i) => i)
              .filter((i) => i === deck.layers - 1 || (i % 5 === 0 && i < deck.layers - 2))
              .map((i) => (
                <span key={i} data-spot={`layer:${i}`} className="absolute left-0 top-0">
                  <span className="block -translate-x-1/2 -translate-y-1/2 whitespace-nowrap">{i === 0 ? "layer 0" : i}</span>
                </span>
              ))}
            {[
              ["first", "embedding"],
              ["last", "LM head"],
              ["batch", "batch"],
              ["pool", "KV blocks"],
            ].map(([spot, label]) => (
              <span key={spot} data-spot={spot} className="absolute left-0 top-0">
                <span className="block -translate-x-1/2 -translate-y-1/2 whitespace-nowrap text-text">{label}</span>
              </span>
            ))}
            <span data-spot="out" className="absolute left-0 top-0">
              <ul ref={wrote} className="-translate-y-full space-y-1 text-text transition-opacity duration-200 motion-reduce:transition-none" />
            </span>
            <div ref={tag} className="absolute left-0 top-0 whitespace-nowrap rounded border border-border bg-bg/90 px-1.5 py-1 text-text opacity-0" />
          </div>
          {!ready && <p className="absolute inset-0 grid place-items-center text-muted">loading the 3D view</p>}
          {turned && (
            <button
              type="button"
              onPointerDown={(e) => e.stopPropagation()}
              onClick={() => {
                scene.current?.straighten();
                setTurned(false);
              }}
              className="pressable absolute right-0 top-0 rounded border border-border bg-surface px-2 py-1 text-accent"
            >
              reset view
            </button>
          )}
        </div>
        <p className="mt-2 leading-relaxed text-muted">{caption}</p>
      </Panel>
      <Panel title={picked ? "part" : "kernels"} legend={timed ? <span className="text-muted">{source}</span> : undefined} className="md:col-span-2 lg:col-span-1">
        <div className="min-h-64 lg:h-[27rem] lg:overflow-y-auto">
          <PartPanel feed={feed} deck={deck} timed={timed} prefill={prefill} picked={picked} pick={setPicked} empty={untimed} />
        </div>
      </Panel>
    </>
  );
}
