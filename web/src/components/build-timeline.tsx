"use client";

import { motion } from "motion/react";
import { memo, type PointerEvent as ReactPointerEvent, type RefObject, useCallback, useEffect, useId, useMemo, useRef, useState, useSyncExternalStore } from "react";
import { Scramble } from "@/components/scramble";
import { type Entry, type Metric, type Milestone, milestones, repoUrl } from "@/content/build-log";
import { type PartNote, type Station, stepJobs, stepParts, tour } from "@/content/engine-parts";
import { usePrefersReducedMotion } from "@/lib/reduced-motion";
import { type Rest, restWindows, scrollFor, stickTop, stopAt } from "@/lib/rest-windows";
import { preferredTraceFile, type Trace } from "@/lib/trace";
import styles from "./engine/engine.module.css";
import { Explorer, nextRun, type Run, running, samePart } from "./engine/explorer";
import type { Stage } from "./engine/stage";
import { entries, stopOfChapter, stopOfStep, stops } from "./engine/steps";
import { Label, type LabelItem, placeLabels } from "./engine/label";
import { Tag, type TagHandle, type TagItem } from "./engine/tag";
import { Way } from "./engine/way";
import { gloss } from "./glossed";

const ease = [0.23, 1, 0.32, 1] as const;
const inView = { once: true, margin: "0px 0px -15% 0px" };
const starts = milestones.map((m) => entries.indexOf(m.entries[0]));
const HEADER = 48;
const milestoneOf = (step: number) => milestones[starts.filter((s) => s <= step).length - 1];

export function MetricView({ metric, reduced }: { metric: Metric; reduced: boolean }) {
  if (metric.kind === "value") {
    return (
      <div className="tabular-nums">
        <div className="text-2xl text-accent tabular-nums">
          <Scramble text={metric.value} trigger="view" durationMs={1200} />
        </div>
        <div className="mt-1 text-xs text-muted">{metric.label}</div>
      </div>
    );
  }
  const max = Math.max(...metric.bars.map((b) => b.value));
  return (
    <figure className="tabular-nums text-xs">
      <figcaption className="mb-2 text-muted">{metric.label}</figcaption>
      <div className="space-y-1.5">
        {metric.bars.map((bar, i) => (
          <div key={bar.label} className="grid grid-cols-[7.5rem_1fr] items-center gap-3 sm:grid-cols-[9rem_1fr]">
            <span className={bar.highlight ? "truncate text-text" : "truncate text-muted"}>{bar.label}</span>
            <div className="flex items-center gap-2">
              <div className="h-2 min-w-0 flex-1">
                <motion.div
                  className={bar.highlight ? "h-full rounded-sm bg-accent" : "h-full rounded-sm bg-baseline/60"}
                  style={{ width: `${max ? (100 * bar.value) / max : 0}%`, transformOrigin: "left" }}
                  initial={reduced ? false : { transform: "scaleX(0)" }}
                  whileInView={{ transform: "scaleX(1)" }}
                  viewport={inView}
                  transition={{ duration: 0.7, delay: 0.15 + i * 0.08, ease }}
                />
              </div>
              <span className={bar.highlight ? "w-20 text-right text-accent tabular-nums" : "w-20 text-right text-muted tabular-nums"}>
                <Scramble
                  text={`${bar.value.toFixed(metric.digits)}${metric.unit ? ` ${metric.unit}` : ""}`}
                  trigger="view"
                  delayMs={150 + i * 80}
                  durationMs={900}
                />
              </span>
            </div>
          </div>
        ))}
      </div>
    </figure>
  );
}

type Picked = { step: number; note: number; pinned?: boolean };
type Pick = (picked: Picked | null) => void;

const anchorOf = (step: number, note: PartNote) => (note.at === "bench" ? `bench${step}` : note.at);
const latest = (active: number) => {
  const seen = new Map<string, Picked>();
  for (let step = 0; step <= active; step++) stepParts[step].notes.forEach((n, note) => seen.get(anchorOf(step, n))?.step !== step && seen.set(anchorOf(step, n), { step, note }));
  return seen;
};
const whole = new Map(tour.flatMap((t) => t.parts).map((p) => [anchorOf(p.step, stepParts[p.step].notes[p.note]), p] as const));
type Spot = Omit<LabelItem, "open"> & { part?: Picked; group?: number };
const noteSpot = (part: Picked, name: string, dated: boolean): Spot => {
  const note = stepParts[part.step].notes[part.note];
  return { at: anchorOf(part.step, note), name, text: note.text, from: dated ? `${entries[part.step].date}: ${entries[part.step].title}` : undefined, part };
};
const stageSpot = (at: string, name: string, id: Station): Spot => {
  const group = tour.findIndex((t) => t.id === id);
  return { at, name, text: tour[group].text, group };
};
const prompt = { ...stageSpot("feed", "a prompt goes in", "prompt"), main: true };
const reply = { ...stageSpot("paper", "text comes out", "text"), main: true };
const callouts: Record<"intro" | "end", Spot[]> = {
  intro: [prompt, noteSpot(whole.get("plates")!, "memory: what the model has learned", true), stageSpot("rack", "the operations", "kernels"), noteSpot(whole.get("batch")!, "the layers of the model", true), reply],
  end: [prompt, reply],
};
const canDraw = () => {
  try {
    return !!document.createElement("canvas").getContext("webgl2");
  } catch {
    return false;
  }
};

function PartInfo({ step, flat, picked, locked, pick }: { step: number; flat: boolean; picked: Picked | null; locked: boolean; pick: Pick }) {
  const part = stepParts[step];
  const id = useId();
  return (
    <div className="mt-5 border-t border-border pt-4 text-[13px] leading-relaxed text-muted">
      <p>
        <span className="text-text">{part.name[0].toUpperCase() + part.name.slice(1)}.</span> {part.text}
        {part.caveat && ` ${part.caveat}`}
      </p>
      <p className={flat ? "mt-2" : "sr-only"}>{stepJobs[step].text}</p>
      <ul className={flat ? "mt-3 space-y-2" : "mt-3 flex flex-wrap gap-2"}>
        {part.notes.map((n, note) => {
          const on = picked?.note === note;
          return (
            <li key={n.name}>
              {flat ? (
                <span className="text-text">{n.name}: </span>
              ) : (
                <button
                  type="button"
                  aria-describedby={`${id}-${note}`}
                  onPointerEnter={(e) => e.pointerType === "mouse" && !locked && pick({ step, note })}
                  onPointerLeave={(e) => e.pointerType === "mouse" && !locked && pick(null)}
                  onFocus={(e) => e.currentTarget.matches(":focus-visible") && pick({ step, note })}
                  onBlur={() => pick(null)}
                  onClick={() => pick(on && picked.pinned ? null : { step, note, pinned: true })}
                  className={`pressable rounded-full border px-3 py-1 text-xs max-sm:px-4 max-sm:py-2.5 transition-colors duration-200 ${on ? "border-accent bg-accent-dim text-text" : "border-border text-text hover:border-accent"}`}
                >
                  {n.name}
                </button>
              )}
              <span id={`${id}-${note}`} className={flat ? undefined : "sr-only"}>
                {n.text}
              </span>
            </li>
          );
        })}
      </ul>
    </div>
  );
}

const EntryCard = memo(function EntryCard({ entry, milestone, step, reduced, flat, picked, locked, pick }: { entry: Entry; milestone: Milestone; step: number; reduced: boolean; flat: boolean; picked: Picked | null; locked: boolean; pick: Pick }) {
  return (
    <div data-card className={`${styles.card} rounded border border-border bg-surface p-5`}>
      <div className="text-xs text-muted">
        {milestone.id} · {milestone.name} · {milestone.dates}
      </div>
      <h3 className="mt-2 font-serif text-2xl leading-tight text-text">
        <Scramble text={entry.title} trigger="view" durationMs={700} />
      </h3>
      <div className="mt-2 flex flex-wrap items-baseline gap-x-3 gap-y-1 tabular-nums text-xs text-muted">
        <span>{entry.date}</span>
        <span className="break-all text-accent">{entry.branch}</span>
        <span>
          {entry.prs.map((n, i) => (
            <span key={n}>
              {i > 0 && " "}
              <a href={`${repoUrl}/pull/${n}`} className="link-hover tabular-nums">
                #{n}
              </a>
            </span>
          ))}
        </span>
      </div>
      <p className="mt-3 text-[15px] leading-normal text-muted">{gloss(entry.text)}</p>
      {entry.metric && (
        <div className="mt-4">
          <MetricView metric={entry.metric} reduced={reduced} />
        </div>
      )}
      <PartInfo step={step} flat={flat} picked={picked} locked={locked} pick={pick} />
    </div>
  );
});

const icons = {
  left: "M9 3 4 8l5 5M4 8h9",
  right: "M7 3l5 5-5 5M12 8H3",
  closer: "M8 3v10M3 8h10",
  farther: "M3 8h10",
  back: "M4 6a5 5 0 1 1-.6 4M4 2v4h4",
};

function Turn({ icon, label, onClick }: { icon: keyof typeof icons; label: string; onClick: () => void }) {
  return (
    <button type="button" aria-label={label} data-hint={label} onClick={onClick} className={`${styles.hint} pressable relative grid size-9 place-items-center rounded-full border border-border text-text transition-colors duration-200 hover:border-accent max-sm:size-11`}>
      <svg aria-hidden="true" viewBox="0 0 16 16" className="size-4" fill="none" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round" strokeLinejoin="round">
        <path d={icons[icon]} />
      </svg>
    </button>
  );
}

type ScrubberProps = { stop: number; station: Station | null; turn: (az: number, el: number, zoom?: number) => void; straighten: () => void; go: (stop: number) => void };

function Scrubber({ stop, station, turn, straighten, go }: ScrubberProps) {
  const { kind, step, milestone: chapter } = stops[stop];
  const ahead = kind === "chapter" || kind === "intro";
  const last = entries.length - 1;
  const [ghost, setGhost] = useState<number | null>(null);
  const aim = useRef({ step: 0, at: 0 });
  const along = (i: number, unit: string) => `calc(${(100 * i) / last}${unit} + ${8 - (16 * i) / last}px)`;
  const left = (i: number) => along(i, "%");
  const to = (next: number) => {
    aim.current = { step: next, at: performance.now() };
    go(stopOfStep(next));
  };
  const at = ghost ?? (kind === "step" ? step : null);
  const milestone = at === null ? milestones[chapter] : milestoneOf(at);
  const [title, job] =
    at !== null
      ? [entries[at].title, stepJobs[at].text]
      : kind === "chapter"
        ? [milestone.name, chapter ? "The machine so far. The thin lines are the parts still to come." : "The raw parts. The thin lines show the machine they will become."]
        : ["", kind === "intro" ? "The finished machine. Scroll to take it apart and see it built." : "Drag to turn the machine, choose a part to go to it."];
  return (
    <div>
      <div className="mb-3 flex items-end gap-6 max-sm:gap-3">
        <Way station={at === null ? station : stepJobs[at].station} spare={kind === "end" && ghost === null} />
        <div aria-hidden="true" className={`${styles.job} min-w-0 text-xs leading-snug text-muted`} data-end={kind === "end" || undefined}>
          {title && (
            <div className={ghost === null ? "truncate max-sm:hidden" : "truncate"}>
              <span className="text-accent">{milestone.id}</span> {title}
            </div>
          )}
          <div className="mt-0.5 text-[13px] text-text max-sm:text-xs">{job}</div>
        </div>
        {kind === "end" && ghost === null && (
          <div role="group" aria-label="turn the machine" className="ml-auto flex shrink-0 gap-1.5">
            <Turn icon="left" label="turn left" onClick={() => turn(-30, 0)} />
            <Turn icon="right" label="turn right" onClick={() => turn(30, 0)} />
            <Turn icon="closer" label="closer" onClick={() => turn(0, 0, 0.75)} />
            <Turn icon="farther" label="farther" onClick={() => turn(0, 0, 1.33)} />
            <Turn icon="back" label="back to the front" onClick={straighten} />
          </div>
        )}
      </div>
      <div
        className={`${styles.bed} relative h-6`}
        onPointerMove={(e) => {
          const r = e.currentTarget.getBoundingClientRect();
          if (e.pointerType === "mouse") setGhost(Math.max(0, Math.min(last, Math.round(((e.clientX - r.left - 8) / (r.width - 16)) * last))));
        }}
        onPointerLeave={() => setGhost(null)}
      >
        <div aria-hidden="true" className="absolute inset-x-0 bottom-0 h-px bg-border" />
        {entries.map((e, i) => (
          <span key={e.branch} aria-hidden="true" className={styles.tick} style={{ left: left(i) }} data-first={starts.includes(i) || undefined} data-past={(kind !== "intro" && i <= step) || undefined} data-near={i === ghost || undefined} />
        ))}
        <svg aria-hidden="true" viewBox="0 0 20 20" className={styles.head} style={{ translate: along(step, "cqw"), transform: `rotate(${step * 36}deg)` }}>
          <circle cx="10" cy="10" r="8.5" className="fill-surface stroke-accent" strokeWidth="2.5" />
          <path d="M10 2.5v7.5" className="stroke-accent" strokeWidth="2.5" strokeLinecap="round" />
        </svg>
        <input
          type="range"
          min={0}
          max={last}
          step={1}
          value={step}
          onChange={(e) => to(Number(e.target.value))}
          onKeyDown={(e) => {
            const by = { ArrowRight: 1, ArrowUp: 1, ArrowLeft: -1, ArrowDown: -1 }[e.key];
            if (!by) return;
            e.preventDefault();
            const from = performance.now() - aim.current.at < 900 ? aim.current.step : ahead && by > 0 ? step - 1 : step;
            to(Math.max(0, Math.min(last, from + by)));
          }}
          aria-label="timeline position"
          aria-valuetext={`${milestoneOf(step).id}: ${entries[step].title}`}
          className={styles.range}
        />
      </div>
      <div className="relative mt-2 h-6 tabular-nums text-xs text-muted">
        {milestones.map((m, i) => (
          <button key={m.id} type="button" data-hint={m.name} data-edge={i ? undefined : "left"} aria-label={`${m.id} ${m.name}`} onClick={() => go(stopOfChapter(i))} className={`${styles.hint} link-hover pressable absolute -translate-x-1/2 px-1 py-1 tabular-nums max-sm:py-3`} style={{ left: left(starts[i]) }}>
            {m.id}
          </button>
        ))}
        <button type="button" data-hint="the finished engine" data-edge="right" aria-label="end: the finished engine" onClick={() => go(stops.length - 1)} className={`${styles.hint} link-hover pressable absolute right-0 px-1 py-1 max-sm:py-3`}>
          end
        </button>
      </div>
    </div>
  );
}

function useStops(root: RefObject<HTMLDivElement | null>, stage: RefObject<Stage | null>, flat: boolean) {
  const rests = useRef<Rest[]>([]);
  const [stop, setStop] = useState(0);
  useEffect(() => {
    const el = root.current;
    if (!el || flat) return;
    const list = [...el.querySelectorAll<HTMLElement>("[data-stop]")];
    const cards = list.map((s) => s.querySelector<HTMLElement>("[data-card]")!);
    let frame = 0;
    const read = () => {
      frame = 0;
      const u = stopAt(window.scrollY, rests.current);
      stage.current?.go(u);
      setStop(Math.round(u));
    };
    const onScroll = () => {
      if (!frame) frame = requestAnimationFrame(read);
    };
    const measure = () => {
      const pinned = getComputedStyle(cards[0]).position === "sticky";
      const ceiling = pinned ? HEADER : HEADER + (el.querySelector<HTMLElement>("[data-stage]")?.offsetHeight ?? 0);
      const view = { height: window.innerHeight, ceiling, pinned };
      const boxes = list.map((s, i) => {
        const r = s.getBoundingClientRect();
        return { top: r.top + window.scrollY, bottom: r.bottom + window.scrollY, card: cards[i].offsetHeight, stick: pinned && i === list.length - 1 ? HEADER + 24 : undefined };
      });
      rests.current = restWindows(boxes, view);
      if (pinned) cards.forEach((c, i) => c.style.setProperty("--stick", `${Math.round(boxes[i].stick ?? stickTop(boxes[i].card, view))}px`));
      read();
    };
    const observer = new ResizeObserver(measure);
    observer.observe(document.body);
    cards.forEach((c) => observer.observe(c));
    window.addEventListener("resize", measure);
    window.addEventListener("scroll", onScroll, { passive: true });
    measure();
    return () => {
      cancelAnimationFrame(frame);
      observer.disconnect();
      window.removeEventListener("resize", measure);
      window.removeEventListener("scroll", onScroll);
    };
  }, [root, stage, flat]);
  return { rests, stop };
}

const STACKED = "(max-width: 1023px) and (orientation: portrait), (max-width: 639px)";
const NARROW = "(max-width: 960px)";
const useMedia = (query: string) =>
  useSyncExternalStore(
    (change) => {
      const media = matchMedia(query);
      media.addEventListener("change", change);
      return () => media.removeEventListener("change", change);
    },
    () => matchMedia(query).matches,
    () => false,
  );

export function BuildTimeline() {
  const reduced = usePrefersReducedMotion();
  const root = useRef<HTMLDivElement>(null);
  const host = useRef<HTMLDivElement>(null);
  const canvas = useRef<HTMLCanvasElement>(null);
  const controls = useRef<HTMLDivElement>(null);
  const markers = useRef<(HTMLDivElement | null)[]>([]);
  const tag = useRef<TagHandle>(null);
  const drag = useRef<{ x: number; y: number; far: number } | null>(null);
  const dragged = useRef(false);
  const stage = useRef<Stage | null>(null);
  const [flat, setFlat] = useState(false);
  const [ready, setReady] = useState(false);
  const [held, setHeld] = useState<{ stop: number; picked: Picked | null; over?: { at: string; pinned?: boolean } }>({ stop: 0, picked: null });
  const [group, setGroup] = useState(0);
  const [run, setRun] = useState<Run | null>(null);
  const { rests, stop } = useStops(root, stage, flat);
  const { kind, step: active } = stops[stop];
  const picked = held.stop === stop ? held.picked : null;
  const over = held.stop === stop ? held.over : undefined;
  const pinned = !!(picked?.pinned || over?.pinned);
  const stacked = useMedia(STACKED);
  const narrow = useMedia(NARROW);
  const setPicked = useCallback((next: Picked | null) => setHeld({ stop: Number(host.current?.dataset.now), picked: next }), []);
  const wide = kind === "intro" || kind === "end";
  const busy = kind === "end" && running(run);
  const part = tour[busy ? run.at : group];
  const spots: Spot[] = busy ? [] : wide ? callouts[kind].filter((l) => !(stacked || narrow) || l.main) : kind === "step" && !stacked ? stepParts[active].notes.map((n, note) => noteSpot({ step: active, note }, n.name, false)) : [];
  const isOpen = (l: Spot) => (l.part ? samePart(picked, l.part) : over?.at === l.at);
  const labels = wide && picked?.pinned ? spots.filter(isOpen) : spots;
  const labelled = labels.some(isOpen);
  const known = useMemo<Map<string, Picked>>(() => (wide ? whole : latest(active)), [active, wide]);
  const names = useMemo(() => new Set(known.keys()), [known]);
  const prs = new Set(entries.flatMap((e) => e.prs)).size;
  const shown = picked && stepParts[picked.step].notes[picked.note];
  const lit = busy ? part.lead : over ? over.at : shown ? anchorOf(picked.step, shown) : null;
  const view = kind === "end" && picked?.pinned ? picked.step : null;
  const item = ((): TagItem | null => {
    if (busy) return { key: part.name, at: part.lead, name: part.name, text: part.text };
    if (!picked || !shown || labelled) return null;
    const from = wide || picked.step !== active ? `${entries[picked.step].date}: ${entries[picked.step].title}` : undefined;
    return { key: `${picked.step}-${picked.note}`, at: anchorOf(picked.step, shown), name: shown.name, text: shown.text, from, brief: kind === "end" && picked.pinned };
  })();

  const place = useCallback((s: Stage, dt: number) => {
    const el = host.current;
    if (!el) return;
    const moving = Math.abs(s.at - Math.round(s.at)) > 0.06;
    const on = !moving && el.dataset.now === String(Math.round(s.at));
    const c = controls.current;
    const room = { right: c ? c.offsetLeft + c.offsetWidth : el.clientWidth, floor: (c?.offsetTop ?? el.clientHeight) - 8 };
    const at = tag.current?.at();
    const p = at && s.spot(at);
    if (p) tag.current!.place(p, room, dt);
    placeLabels(markers.current, (name) => s.spot(name), room, on, tag.current?.box() ?? null);
  }, []);

  useEffect(() => {
    const el = host.current;
    if (!el || !canvas.current) return;
    let alive = true;
    const load = async () => {
      if (!canDraw()) return setFlat(true);
      const file = preferredTraceFile();
      const [{ Stage: Make }, trace] = await Promise.all([import("./engine/stage"), file ? fetch(file).then((r) => (r.ok ? (r.json() as Promise<Trace>) : null), () => null) : null]);
      if (!alive || !canvas.current) return;
      const region = () => {
        const c = controls.current;
        if (!c) return { left: 0, top: 0, width: el.clientWidth, height: el.clientHeight };
        return { left: c.offsetLeft, top: 8, width: c.offsetWidth, height: Math.max(80, c.offsetTop - 32) };
      };
      let made: Stage;
      try {
        made = new Make({ canvas: canvas.current, host: el, trace, reduced: matchMedia("(prefers-reduced-motion: reduce)").matches, region, onFrame: place });
        stage.current = made;
        await made.start();
      } catch {
        return alive ? setFlat(true) : undefined;
      }
      if (!alive) return;
      made.go(stopAt(window.scrollY, rests.current));
      setReady(true);
    };
    const near = new IntersectionObserver(
      ([e]) => {
        if (!e.isIntersecting) return;
        near.disconnect();
        void load();
      },
      { rootMargin: "20% 0px" },
    );
    near.observe(el);
    return () => {
      alive = false;
      near.disconnect();
      stage.current?.dispose();
      stage.current = null;
    };
  }, [place, rests]);

  useEffect(() => stage.current?.still(reduced), [reduced, ready]);
  useEffect(() => stage.current?.focus(lit), [lit, ready]);
  useEffect(() => stage.current?.look(view), [view, ready]);
  useEffect(() => stage.current?.carry(busy), [busy, ready]);
  useEffect(() => {
    if (!busy) return;
    if (run.words > 1) stage.current?.kick();
    const t = setTimeout(() => setRun(nextRun(run)), run.words > 1 ? 450 : 3400);
    return () => clearTimeout(t);
  }, [busy, run]);

  const go = (i: number) => {
    setPicked(null);
    if (rests.current[i]) window.scrollTo({ top: scrollFor(i, rests.current), behavior: reduced ? "instant" : "smooth" });
  };
  const choose = (part: { step: number; note: number } | null) => {
    setRun(null);
    setPicked(part && { ...part, pinned: true });
    const i = tour.findIndex((t) => t.parts.some((p) => samePart(part, p)));
    if (i >= 0) setGroup(i);
  };
  const under = (e: { clientX: number; clientY: number }) => {
    const r = host.current!.getBoundingClientRect();
    return known.get(stage.current?.hit(e.clientX - r.left, e.clientY - r.top, names) ?? "") ?? null;
  };
  const onMove = (e: ReactPointerEvent) => {
    if (!stage.current) return;
    const d = drag.current;
    if (d) {
      const [dx, dy] = [e.clientX - d.x, e.clientY - d.y];
      drag.current = { x: e.clientX, y: e.clientY, far: d.far + Math.abs(dx) + Math.abs(dy) };
      if (drag.current.far < 6) return;
      if (!dragged.current && e.pointerType === "mouse") e.currentTarget.setPointerCapture(e.pointerId);
      dragged.current = true;
      if (picked && !picked.pinned) setPicked(null);
      return stage.current.turn(-dx * 0.35, e.pointerType === "mouse" ? dy * 0.25 : 0);
    }
    if (e.pointerType !== "mouse") return;
    const r = host.current!.getBoundingClientRect();
    stage.current.lean((e.clientX - r.left) / r.width - 0.5, (e.clientY - r.top) / r.height - 0.5);
    if (pinned || busy) return;
    const next = under(e);
    if (next?.step !== picked?.step || next?.note !== picked?.note) setPicked(next);
  };

  return (
    <div ref={root} className={`${styles.root} ${flat ? styles.flat : ""} ${ready ? styles.ready : ""}`} onKeyDown={(e) => e.key === "Escape" && setPicked(null)}>
      <noscript>
        <style>{`.${styles.stage}{display:none}.${styles.cards}{width:auto;max-width:42rem;margin:0 auto;padding:0 1rem}.${styles.stop}{padding-bottom:1.5rem}.${styles.card}{position:static}.${styles.drawn}{display:none}.${styles.card} ul .sr-only{position:static;margin-left:.5rem;width:auto;height:auto;clip-path:none;white-space:normal;overflow:visible}`}</style>
      </noscript>
      <div ref={host} data-stage data-now={stop} className={styles.stage}>
        <canvas
          ref={canvas}
          aria-hidden="true"
          className={styles.canvas}
          data-turn={kind === "end" || undefined}
          style={{ cursor: picked ? "pointer" : undefined }}
          onPointerDown={(e) => {
            dragged.current = false;
            drag.current = kind === "end" && e.button === 0 ? { x: e.clientX, y: e.clientY, far: 0 } : null;
          }}
          onPointerUp={() => (drag.current = null)}
          onPointerCancel={() => (drag.current = null)}
          onPointerMove={onMove}
          onPointerLeave={() => !pinned && setPicked(null)}
          onClick={(e) => {
            if (dragged.current) return;
            const next = under(e);
            stage.current?.kick();
            const part = next && !(picked?.pinned && samePart(picked, next)) ? next : null;
            if (kind === "end") choose(part);
            else setPicked(part && { ...part, pinned: true });
          }}
        />
        {labels.map((l, i) => (
          <Label
            key={`${stop}-${l.name}`}
            ref={(el) => {
              markers.current[i] = el;
            }}
            item={{ ...l, open: isOpen(l), brief: kind === "end" && picked?.pinned }}
            onOver={(on) => {
              if (pinned) return;
              if (!on) setPicked(null);
              else if (l.part) setPicked(l.part);
              else setHeld({ stop, picked: null, over: { at: l.at } });
            }}
            onPress={() => {
              const close = pinned && isOpen(l);
              if (l.group !== undefined) setGroup(l.group);
              if (l.part && kind === "end") choose(close ? null : l.part);
              else if (l.part) setPicked(close ? null : { ...l.part, pinned: true });
              else setHeld({ stop, picked: null, over: close ? undefined : { at: l.at, pinned: true } });
            }}
          />
        ))}
        <Tag ref={tag} item={item} quick={labelled} reduced={reduced} />
        <div ref={controls} className={styles.controls}>
          <Scrubber stop={stop} station={kind === "end" && (busy || group >= 0) ? part.id : null} turn={(...by) => stage.current?.turn(...by)} straighten={() => stage.current?.straighten()} go={go} />
        </div>
      </div>
      <div className={styles.cards}>
        <div data-stop className={`${styles.stop} ${styles.intro}`}>
          <header data-card className={`${styles.card} rounded bg-bg/90 p-5`}>
            <div className="text-xs text-muted">what is being built</div>
            <h2 className="mt-1 font-serif text-4xl leading-tight text-text">an engine that turns a prompt into text</h2>
            <p className="mt-3 text-muted">
              An inference engine is the program that runs a language model. A prompt goes in. The engine works out the next word from what the model has learned, prints it, and starts again until the reply is complete.
            </p>
            <p className="mt-3 text-muted">This one is written from scratch in C++ and CUDA, and runs on one GPU.</p>
            <p className={`${styles.drawn} mt-3 text-muted`}>Here it is drawn as a calculating machine, finished and at work. Scroll, and it comes apart into the pieces it was built from.</p>
          </header>
        </div>
        {milestones.map((m, k) => (
          <section key={m.id} aria-labelledby={`milestone-${m.id}`}>
            <div data-stop className={`${styles.stop} ${styles.chapter}`}>
              <header data-card className={`${styles.card} rounded bg-bg/90 p-5`}>
                <div className="tabular-nums text-xs text-muted">
                  {m.id} · {m.dates}
                </div>
                <h2 id={`milestone-${m.id}`} className="mt-1 font-serif text-4xl leading-tight text-text">
                  <Scramble text={m.name} trigger="view" durationMs={900} />
                </h2>
                <p className="mt-2 text-muted">{gloss(m.goal)}</p>
              </header>
            </div>
            <ol>
              {m.entries.map((entry, i) => (
                <li key={entry.branch} id={`step-${starts[k] + i + 1}`} data-stop className={styles.stop}>
                  <EntryCard entry={entry} milestone={m} step={starts[k] + i} reduced={reduced} flat={flat} picked={picked?.step === starts[k] + i ? picked : null} locked={!!picked?.pinned} pick={setPicked} />
                </li>
              ))}
            </ol>
          </section>
        ))}
        <div data-stop className={`${styles.stop} ${styles.last}`}>
          <div data-card className={styles.card}>
            <Explorer flat={flat} picked={picked?.pinned ? picked : null} group={group} run={run} choose={choose} open={setGroup} go={go} start={() => {
              setPicked(null);
              setRun(busy ? null : { at: 0, words: 0 });
            }} />
            <p className="p-5 tabular-nums text-xs text-muted">
            {prs} of the pull requests shown;{" "}
            <a href={`${repoUrl}/pulls?q=is%3Apr+is%3Amerged`} className="link-underline text-text">
              all of them on GitHub
            </a>
            </p>
          </div>
        </div>
      </div>
    </div>
  );
}
