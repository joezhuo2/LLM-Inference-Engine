import { bookOrder, bookParts, chapterNumber } from "@/content/book-order";
import { type DeadEnd, deadEnds, kindLabel } from "@/content/dead-ends";
import { compareCommand, type Exercise, exerciseCommands, chapterExercises, cloneCommand, implLabel, numpyCommand, numpyOf, numpyUrl, openTag, runsLabel } from "@/content/exercises";
import { type BeyondTopic, beyondIntro, beyondTitle, beyondTopics } from "@/content/beyond";
import { engineHref, engineKeys, engineRows, engines, enginesChecked, enginesIntro, enginesTitle } from "@/content/engines-map";
import { type Estimate, estimates, estimatesIntro, estimatesTitle } from "@/content/estimates";
import { kernelStory, layerOps } from "@/content/kernels";
import { chunked, peakGoodput } from "@/content/kernels/chunked-prefill";
import { measured } from "@/content/kernels/types";
import { chapterReview } from "@/content/reviews";
import { roundMinutes, shortPathName, shortRoute } from "@/content/short-path";
import type { ChapterReview } from "@/content/reviews/types";
import { loadSlo } from "@/lib/data";
import { type GlossEntry, glossary, glossaryEntries } from "@/lib/glossary";
import { type LinkLine, PAGE_D, PAGE_W, type PageLink, type Stop } from "./book-scene";
import { type ChapterDef, chapterTitles, flat, frames, stepNumber } from "./chapter";
import type { BookPalette } from "./ink";
import { listRows } from "./fit";
import { bookHref } from "./paths";
import { type Fonts, fitFont } from "./typeset";

export { bookOrder, bookParts };

export const chapterTitle = (slug: string) => kernelStory(slug)?.title ?? slug;
const firstPage: Record<string, number> = {};
export const chapterPage = (key: string): number | undefined => firstPage[key];
export const leftPage = (spread: number | undefined) => (spread === undefined ? undefined : 2 * spread - 2);

const sections = ["start", "contents", ...bookOrder, "beyond", "engines", "estimates", "errata", "glossary"];
let endPage = 0;

export function numberPages(spreads: Record<string, number>): number {
  let page = 2;
  for (const key of sections.filter((k) => !bookOrder.includes(k) || spreads[k] !== undefined)) {
    firstPage[key] = page;
    page += key === "start" ? startSpreads : key === "contents" ? contentsSpreads : key === "beyond" ? beyondSpreads.length : key === "engines" ? 2 : key === "estimates" ? estimateSpreads : key === "errata" ? errataSpreads.length : key === "glossary" ? glossarySpreads.length : spreads[key];
  }
  endPage = page;
  return page - 1;
}

export const errataTitle = "what didn't work";
export const errataIntro = `${deadEnds.length} changes that did not do what they were meant to, from the profiling notes, the changelog and the PRs. Each one says what was tried, what the measurement or the test showed, and what was kept. Numbers are as measured at the time.`;

const W = 1200;
const H = (W * PAGE_D) / PAGE_W;
type Side = "left" | "right";
type Ctx = CanvasRenderingContext2D;

function begin(canvas: HTMLCanvasElement, side: Side) {
  const ctx = canvas.getContext("2d")!;
  ctx.setTransform(1, 0, 0, 1, 0, 0);
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  const unit = canvas.width / W;
  ctx.setTransform(unit, 0, 0, unit, 0, 0);
  ctx.textBaseline = "alphabetic";
  ctx.textAlign = "left";
  const x0 = side === "left" ? 130 : 170;
  const x1 = side === "left" ? W - 170 : W - 130;
  return { ctx, x0, x1 };
}

function lines(ctx: Ctx, text: string, width: number): string[] {
  const out: string[] = [];
  let line = "";
  for (const word of text.split(/\s+/)) {
    const next = line ? `${line} ${word}` : word;
    if (line && ctx.measureText(next).width > width) {
      out.push(line);
      line = word;
    } else line = next;
  }
  if (line) out.push(line);
  return out;
}

function paragraph(ctx: Ctx, text: string, x: number, y: number, width: number, lineHeight: number, draw = true): number {
  for (const line of lines(ctx, text, width)) {
    if (draw) ctx.fillText(line, x, y);
    y += lineHeight;
  }
  return y;
}

const under = (ctx: Ctx, text: string, x: number, y: number, size: number): LinkLine => ({ x, y, width: ctx.measureText(text).width, size });

const ROW = 92;
const toBox = (x0: number, x1: number, y: number, pitch: number): [number, number, number, number] => [x0 / W, (y - pitch * 0.61) / H, x1 / W, (y + pitch * 0.39) / H];

type RouteStop = { key: string; local: number };
let route: { order: RouteStop[]; chapters: string[]; minutes: number } = { order: [], chapters: [], minutes: 0 };
const routeLink = `Read the ${shortPathName} →`;
export const startRouteLink = `The ${shortPathName} →`;
export const bookRoute = () => route;
export const routeLine = () => `${route.chapters.length} chapters, ${route.order.length} spreads, about ${roundMinutes(route.minutes)} minutes`;
const rank = (key: string, local: number) => sections.indexOf(key) * 1000 + local + 1;
export const routeIndex = (key: string, local: number, order = route.order) => order.findIndex((o) => o.key === key && o.local === local);
export const routePage = (key: string, local: number) => (chapterPage(key) ?? 0) + local + (bookOrder.includes(key) ? 1 : 0);

export function routeStep(key: string, local: number, delta: 1 | -1, order = route.order): RouteStop | undefined {
  const here = rank(key, local);
  const side = order.filter((o) => (delta > 0 ? rank(o.key, o.local) > here : rank(o.key, o.local) < here));
  return delta > 0 ? side[0] : side[side.length - 1];
}

export function routeSection(key: string, delta: 1 | -1, short: boolean): string | undefined {
  const here = sections.indexOf(key);
  const side = sections.filter((k) => (delta > 0 ? sections.indexOf(k) > here : sections.indexOf(k) < here) && (bookOrder.includes(k) ? chapterPage(k) !== undefined : true) && (!short || k === "start" || route.chapters.includes(k)));
  return delta > 0 ? side[0] : side[side.length - 1];
}

export const deepGroup = "how it got built";
const deepNote = "deep dive, skip on a first read";
let deep = new Set<string>();
let ideasView = true;
export const setIdeasView = (on: boolean) => void (ideasView = on);
export const isDeep = (key: string, local: number) => deep.has(`${key}:${local}`);
export function ideasRoute(): RouteStop[] {
  const keys = sections.filter((k) => firstPage[k] !== undefined);
  return keys.flatMap((key, i) => Array.from({ length: (firstPage[keys[i + 1]] ?? endPage) - firstPage[key] }, (_, j) => ({ key, local: bookOrder.includes(key) ? j - 1 : j }))).filter((o) => !isDeep(o.key, o.local));
}

function routeDot(ctx: Ctx, x: number, y: number, palette: BookPalette) {
  ctx.fillStyle = palette.blue;
  ctx.beginPath();
  ctx.arc(x, y, 7, 0, Math.PI * 2);
  ctx.fill();
}

const CONTENTS_TOP = 380;
const CONTENTS_ROW = 100;
export const contentsSpreads = 2;

type ContentsEntry = { text: string; number?: string; key: string; href: string; slug?: string };
type ContentsBlock = { head: string; entries: ContentsEntry[] };
type ContentsSheet = { side: Side; blocks: ContentsBlock[]; bottom: number; title?: string; route?: boolean; note?: boolean };

const chapterEntry = (slug: string): ContentsEntry => ({ text: chapterTitle(slug), number: String(bookOrder.indexOf(slug) + 1), key: slug, href: bookHref(slug), slug });
const partHead = (p: (typeof bookParts)[number], more = false) => `Part ${p.numeral} · ${p.title}${more ? ", continued" : ""}`;

function halves(parts: typeof bookParts): [ContentsBlock[], ContentsBlock[]] {
  const cut = Math.floor(parts.reduce((n, p) => n + p.slugs.length, 0) / 2);
  const left: ContentsBlock[] = [];
  const right: ContentsBlock[] = [];
  let seen = 0;
  for (const p of parts) {
    const k = Math.max(0, Math.min(p.slugs.length, cut - seen));
    if (k > 0) left.push({ head: partHead(p), entries: p.slugs.slice(0, k).map(chapterEntry) });
    if (k < p.slugs.length) right.push({ head: partHead(p, k > 0), entries: p.slugs.slice(k).map(chapterEntry) });
    seen += p.slugs.length;
  }
  return [left, right];
}

function contentsSheets(): ContentsSheet[][] {
  const stepEnd = bookParts.findIndex((p) => p.title === "one step") + 1;
  const [l1, r1] = halves(bookParts.slice(0, stepEnd));
  const back: ContentsBlock = {
    head: "the back of the book",
    entries: [
      { text: "Beyond this engine", key: "beyond", href: "#beyond" },
      { text: "Where this lives in other engines", key: "engines", href: "#engines" },
      { text: "Estimate it yourself", key: "estimates", href: "#estimates" },
      { text: `Errata: ${errataTitle}`, key: "errata", href: "#errata" },
      { text: glossaryTitle, key: "glossary", href: "#glossary" },
    ],
  };
  return [
    [
      { side: "left", blocks: l1, bottom: H - 330, title: "Contents", route: true },
      { side: "right", blocks: r1, bottom: H - 220, note: true },
    ],
    [
      { side: "left", blocks: bookParts.slice(stepEnd).map((p) => ({ head: partHead(p), entries: p.slugs.map(chapterEntry) })), bottom: H - 220, title: "Contents, continued" },
      { side: "right", blocks: [back], bottom: H - 220, note: true },
    ],
  ];
}

function sheetRows(sheet: ContentsSheet, max: number) {
  const entries = sheet.blocks.flatMap((b) => b.entries);
  const starts: number[] = [];
  sheet.blocks.reduce((k, b) => (starts.push(k), k + b.entries.length), 0);
  const fit = listRows(entries.length, starts, CONTENTS_TOP, sheet.bottom, max);
  return { step: fit.step, rows: fit.rows.map((r) => (r.head !== undefined ? { y: r.y, head: sheet.blocks[starts.indexOf(r.head)].head } : { y: r.y, entry: entries[r.k!] })) };
}

export const contentsStep = () => Math.min(...contentsSheets().flat().map((s) => sheetRows(s, CONTENTS_ROW).step));

function contentsPage(sheet: ContentsSheet, step: number) {
  const { side } = sheet;
  const x0 = side === "left" ? 130 : 170;
  const x1 = side === "left" ? W - 170 : W - 130;
  const links: PageLink[] = sheetRows(sheet, step).rows.flatMap((r) => (r.entry ? [{ side, box: toBox(x0, x1, r.y, step), href: r.entry.href, label: r.entry.number ? `chapter ${r.entry.number}, ${r.entry.text}` : r.entry.text }] : []));
  if (sheet.route) links.push({ side, box: [x0 / W, (H - 215) / H, x1 / W, (H - 145) / H], href: "#path", label: routeLink });
  const paint = (canvas: HTMLCanvasElement, palette: BookPalette, fonts: Fonts) => {
    const { ctx, x0, x1 } = begin(canvas, side);
    const k = step / ROW;
    if (sheet.title) {
      ctx.fillStyle = palette.faint;
      ctx.font = `26px ${fonts.sans}`;
      ctx.fillText("Every Byte", x0, 150);
      ctx.fillStyle = palette.ink;
      fitFont(ctx, sheet.title, 92, x1 - x0, fonts.serif);
      ctx.fillText(sheet.title, x0, 260);
    }
    if (sheet.note) {
      ctx.fillStyle = palette.blue;
      ctx.font = `40px ${fonts.serif}`;
      paragraph(ctx, ideasView ? "Click a chapter to open it. Learning mode adds the reviews, exercises and deep dives." : "Click a chapter to open it.", x0, 230, x1 - x0, 48);
    }
    for (const row of sheetRows(sheet, step).rows) {
      if (!row.entry) {
        ctx.fillStyle = palette.faint;
        ctx.font = `${Math.round(28 * k)}px ${fonts.sans}`;
        ctx.fillText(row.head, x0, row.y);
        continue;
      }
      const e = row.entry;
      if (e.slug && route.chapters.includes(e.slug)) routeDot(ctx, x0 - 28, row.y - 13 * k, palette);
      ctx.fillStyle = palette.faint;
      ctx.font = `${40 * k}px ${fonts.serif}`;
      if (e.number) ctx.fillText(e.number, x0, row.y);
      const tx = x0 + 70 * k;
      ctx.font = `${30 * k}px ${fonts.sans}`;
      const first = chapterPage(e.key);
      const page = first === undefined ? "" : String(leftPage(first));
      const pw = ctx.measureText(page).width;
      if (page) {
        ctx.fillText(page, x1 - pw, row.y);
      }
      ctx.fillStyle = palette.ink;
      fitFont(ctx, e.text, 46 * k, x1 - pw - 40 - tx, fonts.serif);
      ctx.fillText(e.text, tx, row.y);
      const link = links.find((l) => l.href === e.href);
      if (link) link.lines = [under(ctx, e.text, tx, row.y, parseFloat(ctx.font))];
      if (!page) continue;
      ctx.fillStyle = palette.faint;
      for (let x = tx + ctx.measureText(e.text).width + 18; x < x1 - pw - 22; x += 16) ctx.fillRect(x, row.y - 4, 3, 3);
    }
    if (sheet.route && route.chapters.length) {
      routeDot(ctx, x0 + 8, H - 249, palette);
      ctx.fillStyle = palette.faint;
      ctx.font = `28px ${fonts.sans}`;
      ctx.fillText(`on the ${shortPathName}: ${routeLine()}`, x0 + 30, H - 240);
      ctx.fillStyle = palette.blue;
      ctx.font = `40px ${fonts.serif}`;
      ctx.fillText(routeLink, x0, H - 180);
      links[links.length - 1].lines = [under(ctx, routeLink, x0, H - 180, 40)];
    }
  };
  return { paint, links };
}

function errataTitlePage(canvas: HTMLCanvasElement, palette: BookPalette, fonts: Fonts) {
  const { ctx, x0, x1 } = begin(canvas, "left");
  ctx.fillStyle = palette.faint;
  ctx.font = `26px ${fonts.sans}`;
  ctx.fillText("Every Byte · errata", x0, 150);
  ctx.fillStyle = palette.ink;
  ctx.font = `92px ${fonts.serif}`;
  ctx.fillText("Errata", x0, 260);
  ctx.fillStyle = palette.faint;
  ctx.font = `44px ${fonts.serif}`;
  ctx.fillText(errataTitle, x0, 330);
  ctx.fillStyle = palette.ink;
  ctx.font = `36px ${fonts.sans}`;
  paragraph(ctx, errataIntro, x0, 450, x1 - x0, 54);
}

function deadEndPage(d: DeadEnd, side: Side) {
  const link: PageLink = { side, box: [0, 0, 0, 0], href: bookOrder.includes(d.slug) ? bookHref(d.slug) : `/kernels/${d.slug}`, label: d.kernel };
  const paint = (canvas: HTMLCanvasElement, palette: BookPalette, fonts: Fonts) => {
    const { ctx, x0, x1 } = begin(canvas, side);
    const width = x1 - x0;
    ctx.fillStyle = palette.faint;
    ctx.font = `26px ${fonts.sans}`;
    ctx.fillText(`errata · ${kindLabel[d.kind]}`, x0, 150);
    ctx.fillStyle = palette.ink;
    ctx.font = `68px ${fonts.serif}`;
    let y = paragraph(ctx, d.title, x0, 240, width, 74) + 6;
    ctx.font = `28px ${fonts.sans}`;
    const lead = `${d.date} · `;
    ctx.fillStyle = palette.faint;
    ctx.fillText(lead, x0, y);
    const kx = x0 + ctx.measureText(lead).width;
    ctx.fillStyle = palette.blue;
    ctx.fillText(d.kernel, kx, y);
    link.box = [(kx - 8) / W, (y - 40) / H, (kx + ctx.measureText(d.kernel).width + 8) / W, (y + 14) / H];
    link.lines = [under(ctx, d.kernel, kx, y, 28)];
    y += 40;
    const parts: [string, string][] = [
      ["tried", d.tried],
      ["happened", d.happened],
      ["kept", d.kept],
    ];
    const bottom = H - 170;
    let size = 36;
    const layout = (draw: boolean) => {
      let cy = y + 30;
      for (const [label, text] of parts) {
        ctx.fillStyle = palette.faint;
        ctx.font = `24px ${fonts.sans}`;
        cy += 34;
        if (draw) ctx.fillText(label, x0, cy);
        cy += size * 1.3;
        ctx.fillStyle = palette.ink;
        ctx.font = `${size}px ${fonts.sans}`;
        cy = paragraph(ctx, text, x0, cy, width, size * 1.42, draw) + size * 0.3;
      }
      return cy;
    };
    while (size > 24 && layout(false) > bottom) size -= 1;
    layout(true);
  };
  return { paint, link };
}

const pageText = (title: string, paragraphs: string[]) => ({ kicker: "Every Byte", title, paragraphs: paragraphs.map((text) => [{ text, accent: false }]) });

const flatStop = (spread: number, caption: string, title: string, paragraphs: string[]): Stop => ({
  exhibit: null,
  spread,
  page: pageText(title, paragraphs),
  figure: "",
  caption: "",
  overlay: null,
  beats: [{ caption, frame: frames.spread }],
});

export function contentsStops(): Stop[] {
  const step = contentsStep();
  return contentsSheets().map(([l, r], i) => {
    const left = contentsPage(l, step);
    const right = contentsPage(r, step);
    const titles = [...l.blocks, ...r.blocks].flatMap((b) => b.entries.map((e) => e.text));
    return { ...flatStop(i, `Contents, ${i + 1} of ${contentsSpreads}: click a chapter to open it`, i === 0 ? "Contents" : "Contents, continued", titles), paint: { left: left.paint, right: right.paint }, links: [...left.links, ...right.links] };
  });
}

export type ErrataSpread = { left: DeadEnd | null; right: DeadEnd | null };

export const errataSpreads: ErrataSpread[] = Array.from({ length: Math.ceil((deadEnds.length + 1) / 2) }, (_, k) => ({
  left: k === 0 ? null : deadEnds[2 * k - 1],
  right: deadEnds[2 * k] ?? null,
}));

export function errataStops(firstSpread: number): Stop[] {
  return errataSpreads.map(({ left, right }, k) => {
    const l = left ? deadEndPage(left, "left") : null;
    const r = right ? deadEndPage(right, "right") : null;
    const shown = [left, right].filter((d): d is DeadEnd => d !== null);
    return {
      ...flatStop(firstSpread + k, k === 0 ? `Errata: ${errataTitle}` : `Errata: ${shown.map((d) => d.kernel).join(" and ")}`, left?.title ?? "Errata", left ? [left.tried, left.happened, left.kept] : [errataIntro]),
      paint: { left: l?.paint ?? errataTitlePage, right: r?.paint ?? ((canvas) => void begin(canvas, "right")) },
      links: [l?.link, r?.link].filter((x): x is PageLink => !!x),
    };
  });
}

export const reviewTitles = ["what to remember"];
export const reviewOverlay = "review";

export const reviewCount = (slug: string) => (chapterReview(slug) ? reviewTitles.length : 0);

export const bookTitles = (def: ChapterDef) => [...chapterTitles(def), ...(chapterReview(def.slug) ? reviewTitles : []), ...chapterExercises(def.slug).map((e) => e.title)];

function introRows(def: ChapterDef) {
  const titles = bookTitles(def);
  const steps = def.steps.length;
  const reviewed = steps + def.workbench.length;
  const built = reviewed + reviewCount(def.slug);
  const starts: Record<number, string> = {};
  def.steps.forEach((s, k) => {
    if (s.group && s.group !== def.steps[k - 1]?.group) starts[k] = s.group;
  });
  if (def.workbench.length > 0 && def.steps[steps - 1]?.group !== "try it yourself") starts[steps] = "try it yourself";
  if (built > reviewed) starts[reviewed] = "review";
  if (titles.length > built) starts[built] = "build it yourself";
  const fit = listRows(titles.length, Object.keys(starts).map(Number), 380, H - 270, ROW);
  const rows = fit.rows.map(({ y, k, head }) => (head !== undefined ? { y, text: starts[head] } : { y, text: titles[k!], number: stepNumber(def, k!) || undefined, kind: k! >= built ? ("build" as const) : k! >= reviewed ? ("review" as const) : k! >= steps ? ("bench" as const) : undefined, k }));
  return { rows, step: fit.step, size: fit.size };
}

export function introStop(def: ChapterDef): Stop {
  const part = bookParts.find((p) => p.slugs.includes(def.slug));
  const title = chapterTitle(def.slug);
  const summary = kernelStory(def.slug)?.short ?? "";
  const { rows, step, size: titleSize } = introRows(def);
  const page = (k: number) => leftPage((chapterPage(def.slug) ?? 0) + k);
  const left = (canvas: HTMLCanvasElement, palette: BookPalette, fonts: Fonts) => {
    const { ctx, x0, x1 } = begin(canvas, "left");
    ctx.fillStyle = palette.faint;
    ctx.font = `26px ${fonts.sans}`;
    ctx.fillText(part ? `Part ${part.numeral} · ${part.title}` : "Every Byte", x0, 150);
    ctx.font = `44px ${fonts.serif}`;
    ctx.fillText(`Chapter ${def.number}`, x0, 420);
    ctx.fillStyle = palette.ink;
    ctx.font = `92px ${fonts.serif}`;
    const y = paragraph(ctx, title, x0, 530, x1 - x0, 100);
    ctx.font = `36px ${fonts.sans}`;
    paragraph(ctx, summary, x0, y + 50, x1 - x0, 54);
  };
  const right = (canvas: HTMLCanvasElement, palette: BookPalette, fonts: Fonts) => {
    const { ctx, x0, x1 } = begin(canvas, "right");
    ctx.fillStyle = palette.faint;
    ctx.font = `26px ${fonts.sans}`;
    ctx.fillText(`chapter ${def.number} · ${title}`, x0, 150);
    ctx.fillStyle = palette.ink;
    ctx.font = `92px ${fonts.serif}`;
    ctx.fillText("in this chapter", x0, 260);
    let entry = 0;
    for (const row of rows) {
      if (row.k === undefined) {
        ctx.fillStyle = palette.faint;
        ctx.font = `26px ${fonts.sans}`;
        ctx.fillText(row.text, x0, row.y);
        if (row.text === deepGroup) {
          ctx.fillStyle = palette.blue;
          ctx.fillText(`· ${deepNote}`, x0 + ctx.measureText(`${row.text} `).width, row.y);
        }
        continue;
      }
      ctx.globalAlpha = ideasView && isDeep(def.slug, row.k) ? 0.35 : 1;
      ctx.fillStyle = palette.faint;
      ctx.font = `${Math.round(titleSize * 0.86)}px ${fonts.serif}`;
      if (row.number) ctx.fillText(row.number, x0, row.y);
      const target = String(page(row.k + 1));
      ctx.font = `30px ${fonts.sans}`;
      const pw = ctx.measureText(target).width;
      ctx.fillText(target, x1 - pw, row.y);
      const tx = x0 + 70;
      let size = titleSize;
      ctx.font = `${size}px ${fonts.serif}`;
      while (size > 26 && ctx.measureText(row.text).width > x1 - pw - 40 - tx) ctx.font = `${--size}px ${fonts.serif}`;
      ctx.fillStyle = palette.ink;
      ctx.fillText(row.text, tx, row.y);
      links[entry++].lines = [under(ctx, row.text, tx, row.y, size)];
      ctx.fillStyle = palette.faint;
      for (let x = tx + ctx.measureText(row.text).width + 18; x < x1 - pw - 22; x += 16) ctx.fillRect(x, row.y - 4, 3, 3);
      ctx.globalAlpha = 1;
    }
    ctx.fillStyle = palette.blue;
    ctx.font = `40px ${fonts.serif}`;
    paragraph(ctx, "Click a step to turn to it.", x0, H - 180, x1 - x0, 48);
  };
  const entries = rows.filter((r) => r.k !== undefined);
  const links: PageLink[] = entries.map((r, i) => ({
      side: "right",
      box: [170 / W, (r.y - step * 0.63) / H, (W - 130) / W, (r.y + step * (i === entries.length - 1 ? 0.75 : 0.37)) / H],
      href: `${bookHref(def.slug)}#${r.k}`, label: r.number ? `step ${r.number}, ${r.text}` : r.kind === "bench" ? `try it yourself, ${r.text}` : r.kind === "build" ? `build it yourself, ${r.text}` : r.kind === "review" ? `review, ${r.text}` : r.text }));
  return {
    ...flatStop(0, `Chapter ${def.number}: ${title}`, title, [summary]),
    paint: { left, right },
    links,
  };
}

const MONO_INDENT = 28;

function monoLines(ctx: Ctx, command: string, width: number): string[] {
  const out: string[] = [];
  let line = "";
  for (const word of command.split(" ")) {
    const next = line ? `${line} ${word}` : word;
    if (line && ctx.measureText(next).width > width - (out.length ? MONO_INDENT : 0)) {
      out.push(line);
      line = word;
    } else line = next;
  }
  if (line) out.push(line);
  return out;
}

type ExerciseStep = { title: string; text?: string; commands?: string[] };

function exerciseSteps(e: Exercise): ExerciseStep[] {
  if (e.kind === "open") {
    return [
      e.write ?? { title: "Write it from scratch", text: "A single .cu file built with nvcc is enough; nothing in the engine changes.", commands: ["nvcc -O3 -arch=native copy.cu -o copy && ./copy"] },
      { title: "Check it", text: e.check },
      { title: "Compare", text: e.compare.map((c) => `${c.path}: ${c.label}.`).join(" ") },
    ];
  }
  const [checkout, build, test] = exerciseCommands(e);
  return [
    { title: "Go back to the day the stub landed", text: `Commit ${e.start}: the function throws, the tests are written.`, commands: [cloneCommand, checkout, build] },
    { title: "Run the tests and watch them fail", commands: [test] },
    { title: "Make them pass", text: `Write it in ${e.file}, from the spec and the tests in ${e.tests}.` },
    { title: "Compare", text: e.implPrs.length ? `Then read ${implLabel(e)} in PR ${e.implPrs.join(", PR ")}, or diff it against the stub:` : `Then diff ${implLabel(e)} against the stub:`, commands: [compareCommand(e)] },
  ];
}

const NUMPY_Y = H - 260;

function exerciseLeft(def: ChapterDef, e: Exercise, link?: PageLink) {
  return (canvas: HTMLCanvasElement, palette: BookPalette, fonts: Fonts) => {
    const { ctx, x0, x1 } = begin(canvas, "left");
    const width = x1 - x0;
    ctx.fillStyle = palette.faint;
    ctx.font = `26px ${fonts.sans}`;
    ctx.fillText(`chapter ${def.number} · ${chapterTitle(def.slug)} · build it yourself`, x0, 150);
    ctx.fillStyle = palette.ink;
    fitFont(ctx, e.title, 92, width, fonts.serif);
    ctx.fillText(e.title, x0, 260);
    ctx.fillStyle = palette.faint;
    ctx.font = `28px ${fonts.sans}`;
    const tags = [runsLabel[e.runs], e.kind === "stub" && e.model ? "some tests load TinyLlama" : e.kind === "open" ? openTag(e) : ""].filter(Boolean);
    ctx.fillText(tags.join(" · "), x0, 320);
    ctx.fillStyle = palette.ink;
    ctx.font = `36px ${fonts.sans}`;
    let y = paragraph(ctx, e.task, x0, 410, width, 54) + 40;
    ctx.fillStyle = palette.faint;
    ctx.font = `24px ${fonts.sans}`;
    ctx.fillText("a nudge, if you are stuck", x0, y);
    ctx.fillStyle = palette.ink;
    ctx.font = `32px ${fonts.sans}`;
    y = paragraph(ctx, e.nudge, x0, y + 48, width, 46);
    const numpy = numpyOf(e);
    if (numpy) {
      ctx.fillStyle = palette.faint;
      ctx.font = `24px ${fonts.sans}`;
      ctx.fillText("try it in NumPy first, on any machine", x0, NUMPY_Y);
      ctx.fillStyle = palette.blue;
      ctx.font = `25px ${fonts.mono}`;
      ctx.fillText(numpyCommand(numpy), x0, NUMPY_Y + 48);
      if (link) link.lines = [under(ctx, numpyCommand(numpy), x0, NUMPY_Y + 48, 25)];
    }
  };
}

const LINK_TEXT = "The full spec, with commands to copy →";

function exerciseRight(e: Exercise, link: PageLink) {
  return (canvas: HTMLCanvasElement, palette: BookPalette, fonts: Fonts) => {
    const { ctx, x0, x1 } = begin(canvas, "right");
    const width = x1 - x0;
    ctx.fillStyle = palette.faint;
    ctx.font = `26px ${fonts.sans}`;
    ctx.fillText(e.kind === "stub" ? "four steps" : "three steps", x0, 150);
    const steps = exerciseSteps(e);
    const bottom = H - 300;
    const layout = (scale: number, draw: boolean) => {
      let y = 230;
      steps.forEach((st, i) => {
        const head = 40 * scale;
        ctx.font = `${head}px ${fonts.serif}`;
        if (draw) {
          ctx.fillStyle = palette.faint;
          ctx.fillText(String(i + 1), x0, y);
          ctx.fillStyle = palette.ink;
          ctx.fillText(st.title, x0 + 50, y);
        }
        y += head * 0.5;
        if (st.text) {
          ctx.font = `${28 * scale}px ${fonts.sans}`;
          ctx.fillStyle = palette.ink;
          y = paragraph(ctx, st.text, x0 + 50, y + 34 * scale, width - 50, 40 * scale, draw) - 40 * scale;
        }
        for (const command of st.commands ?? []) {
          ctx.font = `${23 * scale}px ${fonts.mono}`;
          const lines = monoLines(ctx, command, width - 74);
          const top = y + 22 * scale;
          const lh = 34 * scale;
          if (draw) {
            ctx.fillStyle = palette.blue;
            ctx.fillRect(x0 + 50, top, 3, lines.length * lh + 6 * scale);
            ctx.fillStyle = palette.ink;
            lines.forEach((line, k) => ctx.fillText(line, x0 + 70 + (k ? MONO_INDENT : 0), top + lh * (k + 0.8)));
          }
          y = top + lines.length * lh;
        }
        y += 70 * scale;
      });
      return y;
    };
    let scale = 1;
    while (scale > 0.6 && layout(scale, false) > bottom) scale -= 0.02;
    layout(scale, true);
    ctx.fillStyle = palette.blue;
    ctx.font = `38px ${fonts.serif}`;
    ctx.fillText(LINK_TEXT, x0, H - 200);
    link.lines = [under(ctx, LINK_TEXT, x0, H - 200, 38)];
  };
}

export function exerciseStops(def: ChapterDef): Stop[] {
  const first = def.steps.length + def.workbench.length + reviewCount(def.slug);
  return chapterExercises(def.slug).map((e, j) => {
    const local = first + j;
    const numpy = numpyOf(e);
    const links: PageLink[] = [{ side: "right", box: [170 / W, (H - 250) / H, (W - 130) / W, (H - 180) / H], href: `/exercises#${e.id}`, label: `${e.title}: ${LINK_TEXT}` }];
    if (numpy) links.push({ side: "left", box: [130 / W, (NUMPY_Y + 48 - 40) / H, (W - 170) / W, (NUMPY_Y + 48 + 16) / H], href: numpyUrl(numpy), label: `${e.title}: the NumPy version on GitHub, ${numpyCommand(numpy)}` });
    const left = exerciseLeft(def, e, links[1]);
    return {
      exhibit: null,
      spread: local,
      page: { kicker: `chapter ${def.number} · build it yourself`, title: e.title, paragraphs: [[{ text: e.task, accent: false }]] },
      figure: "",
      caption: "",
      overlay: null,
      beats: [flat(`Build it yourself: ${e.title}`)],
      paint: { left, right: exerciseRight(e, links[0]) },
      links,
    };
  });
}

const wholeStepMs = (rows: number) => measured("roofline", { "whole decode step": "engine + graphs", rows: String(rows) }, "TPOT us", 1, "results") / 1000;
const batchRows = [1, 16];
const tpotMs = batchRows.map(wholeStepMs);
const tokensPerSecond = batchRows.map((rows, i) => (rows * 1000) / tpotMs[i]);
const bestGoodput = { engine: peakGoodput("engine + graphs").value, chunked: peakGoodput(chunked).value, vllm: peakGoodput("vLLM").value };
const slo = loadSlo();
const whole = (v: number) => Math.round(v).toLocaleString("en-US");

const serving = [
  "Two times decide how serving feels. TTFT, time to first token, is the wait in the queue plus prefill. TPOT, time per output token, is one decode step.",
  `Batching raises throughput because every row in a step shares each weight read: in the measured whole decode step, 1 row takes ${tpotMs[0].toFixed(2)} ms and 16 rows take ${tpotMs[1].toFixed(2)} ms, so decode alone goes from ${whole(tokensPerSecond[0])} to ${whole(tokensPerSecond[1])} tokens per second (calculated). The cost is that every request waits for the longer step, and one long prompt's prefill step stalls the others.`,
  `That is why a serving engine is judged on goodput and not on tokens per second alone: the requests per second that meet both a TTFT target and a TPOT target, here ${slo.ttft_ms} ms and ${slo.tpot_ms} ms.`,
  `Under the same Poisson arrivals the engine's best goodput over the offered rates is ${bestGoodput.engine.toFixed(2)} requests per second, ${bestGoodput.chunked.toFixed(2)} with a token budget, and vLLM's is ${bestGoodput.vllm.toFixed(2)} (measured). Chapter ${chapterNumber("chunked-prefill")}, chunked prefill, is about the stalls that are part of that gap.`,
];

const servingFigure = [
  "Three requests share one engine, drawn as a timeline (illustrative, not measured). Every engine step is all prefill or all decode. TTFT runs from a request's arrival to its first token. TPOT is the gap between two tokens.",
  "Request C has a long prompt. Its prefill step is wide, and A and B get no token until it ends.",
  `Batching, to scale for the engine with CUDA Graphs: TPOT is ${tpotMs[0].toFixed(2)} ms at 1 row and ${tpotMs[1].toFixed(2)} ms at 16 rows (measured), and decode alone gives ${whole(tokensPerSecond[0])} and ${whole(tokensPerSecond[1])} tokens per second (calculated).`,
];

type ServingKind = "prefill" | "decode";

const servingPlan: { kind: ServingKind; req?: number; width: number }[] = [
  { kind: "prefill", req: 0, width: 5 },
  { kind: "decode", width: 3 },
  { kind: "prefill", req: 1, width: 5 },
  { kind: "decode", width: 4 },
  { kind: "decode", width: 4 },
  { kind: "prefill", req: 2, width: 16 },
  { kind: "decode", width: 5 },
  { kind: "decode", width: 5 },
  { kind: "decode", width: 5 },
];

const servingArrivals = [0, 6, 18];
const servingNames = ["A", "B", "C"];

const servingSteps = servingPlan.reduce<{ kind: ServingKind; req?: number; start: number; end: number }[]>((all, step) => {
  const start = all.length ? all[all.length - 1].end : 0;
  return [...all, { kind: step.kind, req: step.req, start, end: start + step.width }];
}, []);

const servingEnd = servingSteps[servingSteps.length - 1].end;

const servingLanes = servingArrivals.map((arrive, r) => {
  const prefill = servingSteps.find((s) => s.req === r)!;
  const ticks = [prefill.end, ...servingSteps.filter((s) => s.kind === "decode" && s.start >= prefill.end).map((s) => s.end)];
  return { name: servingNames[r], arrive, prefill, ticks };
});

function servingPage(canvas: HTMLCanvasElement, palette: BookPalette, fonts: Fonts) {
  const { ctx, x0, x1 } = begin(canvas, "right");
  ctx.fillStyle = palette.faint;
  ctx.font = `26px ${fonts.sans}`;
  ctx.fillText("Every Byte · start here", x0, 150);
  ctx.fillStyle = palette.ink;
  ctx.font = `92px ${fonts.serif}`;
  ctx.fillText("three requests", x0, 260);
  const tx0 = x0 + 70;
  const unit = (x1 - tx0) / servingEnd;
  const at = (t: number) => tx0 + t * unit;
  const centered = (text: string, x: number, y: number, color: string) => {
    ctx.fillStyle = color;
    ctx.textAlign = "center";
    ctx.fillText(text, x, y);
    ctx.textAlign = "left";
  };
  const bracket = (from: number, to: number, y: number, color: string) => {
    ctx.strokeStyle = color;
    ctx.lineWidth = 3;
    ctx.beginPath();
    ctx.moveTo(at(from), y);
    ctx.lineTo(at(to), y);
    ctx.moveTo(at(from), y - 9);
    ctx.lineTo(at(from), y + 9);
    ctx.moveTo(at(to), y - 9);
    ctx.lineTo(at(to), y + 9);
    ctx.stroke();
  };
  const stripY = 330;
  ctx.fillStyle = palette.faint;
  ctx.font = `24px ${fonts.sans}`;
  ctx.fillText("steps", x0, stripY + 32);
  for (const step of servingSteps) {
    ctx.beginPath();
    ctx.roundRect(at(step.start) + 1, stripY, (step.end - step.start) * unit - 2, 48, 6);
    if (step.kind === "prefill") {
      ctx.fillStyle = palette.blue;
      ctx.fill();
      ctx.font = `28px ${fonts.sans}`;
      centered(servingNames[step.req!], at((step.start + step.end) / 2), stripY + 34, palette.paper);
    } else {
      ctx.strokeStyle = palette.faint;
      ctx.lineWidth = 2;
      ctx.stroke();
    }
  }
  servingLanes.forEach((lane, r) => {
    const base = 520 + r * 150;
    ctx.fillStyle = palette.ink;
    ctx.font = `44px ${fonts.serif}`;
    ctx.fillText(lane.name, x0, base + 14);
    ctx.setLineDash([10, 8]);
    ctx.strokeStyle = palette.faint;
    ctx.lineWidth = 3;
    ctx.beginPath();
    ctx.moveTo(at(lane.arrive), base);
    ctx.lineTo(at(lane.prefill.start), base);
    ctx.stroke();
    ctx.setLineDash([]);
    ctx.fillStyle = palette.blue;
    ctx.beginPath();
    ctx.roundRect(at(lane.prefill.start), base - 13, (lane.prefill.end - lane.prefill.start) * unit, 26, 6);
    ctx.fill();
    ctx.strokeStyle = palette.ink;
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.moveTo(at(lane.ticks[0]), base);
    ctx.lineTo(at(lane.ticks[lane.ticks.length - 1]), base);
    ctx.stroke();
    ctx.beginPath();
    ctx.arc(at(lane.arrive), base, 8, 0, Math.PI * 2);
    ctx.fillStyle = palette.paper;
    ctx.fill();
    ctx.stroke();
    lane.ticks.forEach((t, k) => {
      ctx.beginPath();
      ctx.arc(at(t), base, k === 0 ? 12 : 8, 0, Math.PI * 2);
      ctx.fillStyle = k === 0 ? palette.pink : palette.ink;
      ctx.fill();
    });
    bracket(lane.arrive, lane.prefill.end, base - 44, palette.blue);
    ctx.font = `26px ${fonts.sans}`;
    centered("TTFT", at((lane.arrive + lane.prefill.end) / 2), base - 56, palette.blue);
    if (r === 0) {
      ctx.font = `24px ${fonts.sans}`;
      ctx.fillStyle = palette.faint;
      ctx.fillText("arrives", at(lane.arrive), base + 46);
      const gapFrom = lane.ticks[lane.ticks.length - 4];
      const gapTo = lane.ticks[lane.ticks.length - 3];
      bracket(gapFrom, gapTo, base + 72, palette.pink);
      ctx.font = `26px ${fonts.sans}`;
      ctx.fillStyle = palette.pink;
      ctx.fillText("A and B wait while C is prefilled", at(gapFrom), base + 108);
    }
    if (r === 1) {
      const from = lane.ticks[lane.ticks.length - 3];
      const to = lane.ticks[lane.ticks.length - 2];
      bracket(from, to, base + 46, palette.ink);
      ctx.font = `26px ${fonts.sans}`;
      centered("TPOT", at((from + to) / 2), base + 84, palette.ink);
    }
  });
  ctx.fillStyle = palette.faint;
  ctx.font = `28px ${fonts.sans}`;
  paragraph(ctx, "Pink dot: the first token. Dark dots: later tokens, one per decode step. TTFT is the wait from arrival to the first token; TPOT is the gap between two dots. Widths are illustrative, not measured.", x0, 960, x1 - x0, 40);
  ctx.fillStyle = palette.ink;
  ctx.font = `44px ${fonts.serif}`;
  ctx.fillText("batching, to scale", x0, 1110);
  ctx.fillStyle = palette.faint;
  ctx.font = `26px ${fonts.sans}`;
  ctx.fillText("engine with CUDA Graphs, whole decode step, results.md", x0, 1148);
  const barX = x0 + 150;
  const barMax = x1 - 170 - barX;
  const bars = (title: string, y: number, values: number[], text: (v: number) => string) => {
    ctx.fillStyle = palette.faint;
    ctx.font = `26px ${fonts.sans}`;
    ctx.fillText(title, x0, y);
    values.forEach((v, i) => {
      const top = y + 24 + i * 52;
      const width = (barMax * v) / Math.max(...values);
      ctx.fillStyle = palette.ink;
      ctx.font = `28px ${fonts.sans}`;
      ctx.fillText(i === 0 ? "1 row" : `${batchRows[i]} rows`, x0, top + 25);
      ctx.fillStyle = i === 0 ? palette.faint : palette.blue;
      ctx.beginPath();
      ctx.roundRect(barX, top, width, 34, 5);
      ctx.fill();
      ctx.fillStyle = palette.ink;
      ctx.fillText(text(v), barX + width + 16, top + 26);
    });
  };
  bars("time per output token, measured", 1210, tpotMs, (v) => `${v.toFixed(2)} ms`);
  bars("tokens per second, decode alone, calculated", 1370, tokensPerSecond, (v) => whole(v));
}


const forWho = [
  "This book follows one token through an inference engine written from scratch in C++ and CUDA, kernel by kernel. The model is TinyLlama 1.1B and the hardware is one laptop GPU, an RTX 5060, and every number in the book was measured on it.",
  "It is for you if you have used a language model through PyTorch or an API and want to know what happens underneath: why generating text is slow, where the time goes, and what engines like vLLM and llama.cpp do about it.",
  "It is not about training, about how transformers were designed, or about serving across many GPUs. It covers one small engine in depth and says when something is left out.",
];

const needFirst = [
  "Python and a little PyTorch: tensors, shapes and a matrix multiply.",
  "A transformer at the level of a diagram: tokens become vectors, attention mixes information between them, and an MLP transforms each one. Chapter 1 and the first spread of every chapter explain the rest as they go.",
  "Neither C++ nor a GPU is needed to read the book. Reading the code takes some C++, and the GPU exercises take an NVIDIA GPU with CUDA.",
  "If transformers are new to you, start with Andrej Karpathy's video Let's build GPT or Jay Alammar's The Illustrated Transformer, then come back.",
];

const tokenLife = [
  "A prompt arrives as text. The tokenizer cuts it into tokens, numbers from a vocabulary of 32,000, and each token becomes a vector of 2,048 values, copied from one row of the embedding table.",
  "Prefill runs the whole prompt through the model at once. Decode then writes the answer one token at a time: the newest token goes through all 22 layers, and its last vector becomes 32,000 scores, one for every possible next token. Sampling picks one and the loop starts again.",
  `Every layer does the same ten things, shown in the map of one decode step. Most of the time goes to reading weights and cached keys and values from memory, not to arithmetic. Chapter ${chapterNumber("foundations")} shows why, and the rest of the book is about moving fewer bytes and wasting less time between kernels.`,
  "Read it in order the first time, because the parts follow the token. Each chapter says what its piece is, walks through how it works, and ends with something to try and an exercise to build.",
];

function textPage(side: Side, kicker: string, title: string, paragraphs: string[], size = 34) {
  return (canvas: HTMLCanvasElement, palette: BookPalette, fonts: Fonts) => {
    const { ctx, x0, x1 } = begin(canvas, side);
    ctx.fillStyle = palette.faint;
    ctx.font = `26px ${fonts.sans}`;
    ctx.fillText(kicker, x0, 150);
    ctx.fillStyle = palette.ink;
    fitFont(ctx, title, 92, x1 - x0, fonts.serif);
    ctx.fillText(title, x0, 260);
    let px = size;
    const fit = (draw: boolean) => {
      ctx.font = `${px}px ${fonts.sans}`;
      let y = 360;
      for (const text of paragraphs) y = paragraph(ctx, text, x0, y, x1 - x0, px * 1.5, draw) + px * 0.8;
      return y;
    };
    while (px > 26 && fit(false) > H - 170) px -= 1;
    ctx.fillStyle = palette.ink;
    fit(true);
  };
}

type MapRow = { y: number; label: string; slugs: string[]; inLayer: boolean };

function mapRows(): { rows: MapRow[]; layerTop: number; layerBottom: number } {
  const rows: MapRow[] = [];
  let y = 360;
  const add = (label: string, slugs: string[], inLayer = false, gap = 64) => {
    rows.push({ y, label, slugs, inLayer });
    y += gap;
  };
  add("token in, its embedding row read", [], false, 92);
  const layerTop = y - 50;
  for (const op of layerOps) add(op.label, op.slug === "paged-attention" ? ["paged-attention", "attention-v2", "split-attention", "grouped-attention"] : [op.slug], true);
  const layerBottom = y - 26;
  y += 46;
  add("final RMSNorm", ["add-rmsnorm"]);
  add("LM head: 32,000 scores", ["gemm"]);
  add("sampling: the next token", ["sampling"]);
  return { rows, layerTop, layerBottom };
}

const tokenMapPage = (links: PageLink[]) => (canvas: HTMLCanvasElement, palette: BookPalette, fonts: Fonts) => {
  const { ctx, x0, x1 } = begin(canvas, "right");
  ctx.fillStyle = palette.faint;
  ctx.font = `26px ${fonts.sans}`;
  ctx.fillText("Every Byte · start here", x0, 150);
  ctx.fillStyle = palette.ink;
  ctx.font = `92px ${fonts.serif}`;
  ctx.fillText("one decode step", x0, 260);
  const { rows, layerTop, layerBottom } = mapRows();
  ctx.strokeStyle = palette.faint;
  ctx.lineWidth = 2;
  ctx.beginPath();
  ctx.roundRect(x0, layerTop, x1 - x0, layerBottom - layerTop, 14);
  ctx.stroke();
  ctx.fillStyle = palette.faint;
  ctx.font = `26px ${fonts.sans}`;
  ctx.textAlign = "right";
  ctx.fillText("× 22 layers", x1 - 20, layerTop - 14);
  ctx.textAlign = "left";
  let entry = 0;
  for (const row of rows) {
    const x = row.inLayer ? x0 + 30 : x0;
    ctx.fillStyle = palette.ink;
    ctx.font = `36px ${fonts.serif}`;
    ctx.fillText(row.label, x, row.y);
    if (row.slugs.length) {
      links[entry++].lines = [under(ctx, row.label, x, row.y, 36)];
      ctx.fillStyle = palette.blue;
      ctx.font = `28px ${fonts.sans}`;
      const text = `ch ${row.slugs.map(chapterNumber).join(", ")}`;
      ctx.textAlign = "right";
      ctx.fillText(text, x1 - (row.inLayer ? 30 : 0), row.y);
      ctx.textAlign = "left";
    }
  }
  ctx.fillStyle = palette.faint;
  ctx.font = `28px ${fonts.sans}`;
  paragraph(ctx, `Around the whole step: CUDA Graphs (ch ${chapterNumber("cuda-graphs")}) replay it with one launch, and the scheduler with chunked prefill (ch ${chapterNumber("chunked-prefill")}) decides which requests share it. Prefill has its own attention kernel (ch ${chapterNumber("flash-prefill")}). Click a row to open its chapter.`, x0, H - 250, x1 - x0, 40);
};

function mapLinks(): PageLink[] {
  const { rows } = mapRows();
  return rows
    .filter((r) => r.slugs.length)
    .map((r) => ({ side: "right" as const, box: [170 / W, (r.y - 46) / H, (W - 130) / W, (r.y + 16) / H] as [number, number, number, number], href: bookHref(r.slugs[0]), label: `${r.label}, chapter ${chapterNumber(r.slugs[0])}` }));
}

const startRight = (link: PageLink) => (canvas: HTMLCanvasElement, palette: BookPalette, fonts: Fonts) => {
  textPage("right", "Every Byte · start here", "what you need first", needFirst, 34)(canvas, palette, fonts);
  if (!route.chapters.length) return;
  const x0 = 170;
  const ctx = canvas.getContext("2d")!;
  ctx.fillStyle = palette.faint;
  ctx.font = `28px ${fonts.sans}`;
  ctx.fillText(`if you have an hour: ${routeLine()}`, x0, H - 262);
  ctx.fillStyle = palette.blue;
  ctx.font = `40px ${fonts.serif}`;
  ctx.fillText(startRouteLink, x0, H - 200);
  link.lines = [under(ctx, startRouteLink, x0, H - 200, 40)];
};

export const startText = { forWho, needFirst, tokenLife, serving, servingFigure, map: () => mapRows().rows };

export function startStops(): Stop[] {
  const links = mapLinks();
  const hour: PageLink = { side: "right", box: [170 / W, (H - 250) / H, (W - 130) / W, (H - 180) / H], href: "#path", label: startRouteLink };
  return [
    {
      ...flatStop(0, "Start here: who this book is for", "start here", [...forWho, ...needFirst]),
      paint: { left: textPage("left", "Every Byte", "start here", forWho, 36), right: startRight(hour) },
      links: [hour],
    },
    {
      ...flatStop(1, "Start here: the life of a token", "the life of a token", tokenLife),
      paint: { left: textPage("left", "Every Byte · start here", "the life of a token", tokenLife, 32), right: tokenMapPage(links) },
      links,
    },
    {
      ...flatStop(2, "Start here: serving in one spread", "serving in one spread", serving),
      paint: { left: textPage("left", "Every Byte · start here", "serving in one spread", serving, 32), right: servingPage },
    },
  ];
}

const startSpreads = startStops().length;
function fitLayout(layout: (scale: number, draw: boolean) => number, bottom: number) {
  let scale = 1;
  while (scale > 0.6 && layout(scale, false) > bottom) scale -= 0.02;
  layout(scale, true);
}

function reviewLeft(def: ChapterDef, r: ChapterReview) {
  const story = kernelStory(def.slug);
  return (canvas: HTMLCanvasElement, palette: BookPalette, fonts: Fonts) => {
    const { ctx, x0, x1 } = begin(canvas, "left");
    const width = x1 - x0;
    ctx.fillStyle = palette.faint;
    ctx.font = `26px ${fonts.sans}`;
    ctx.fillText(`chapter ${def.number} · ${chapterTitle(def.slug)} · review`, x0, 150);
    ctx.fillStyle = palette.ink;
    ctx.font = `92px ${fonts.serif}`;
    ctx.fillText("what to remember", x0, 260);
    fitLayout((scale, draw) => {
      let y = 300;
      ctx.fillStyle = palette.blue;
      ctx.font = `${44 * scale}px ${fonts.serif}`;
      y = paragraph(ctx, r.lesson, x0, y + 30 * scale, width, 54 * scale, draw) + 40 * scale;
      ctx.fillStyle = palette.faint;
      ctx.font = `${24 * scale}px ${fonts.sans}`;
      if (draw) ctx.fillText("the number that matters", x0, y + 10);
      y += 40 * scale;
      if (story) {
        ctx.fillStyle = palette.blue;
        ctx.font = `${76 * scale}px ${fonts.serif}`;
        if (draw) ctx.fillText(story.headline.value, x0, y + 60 * scale);
        y += 100 * scale;
        ctx.fillStyle = palette.ink;
        ctx.font = `${28 * scale}px ${fonts.sans}`;
        y = paragraph(ctx, story.headline.label, x0, y, width, 40 * scale, draw) + 6 * scale;
      }
      ctx.fillStyle = palette.faint;
      ctx.font = `${28 * scale}px ${fonts.sans}`;
      y = paragraph(ctx, r.why, x0, y + 10 * scale, width, 40 * scale, draw) + 50 * scale;
      r.takeaways.forEach((t, i) => {
        ctx.fillStyle = palette.blue;
        ctx.font = `${40 * scale}px ${fonts.serif}`;
        if (draw) ctx.fillText(String(i + 1), x0, y + 30 * scale);
        ctx.fillStyle = palette.ink;
        ctx.font = `${31 * scale}px ${fonts.sans}`;
        y = paragraph(ctx, t, x0 + 50, y + 30 * scale, width - 50, 45 * scale, draw) + 24 * scale;
      });
      return y;
    }, H - 170);
  };
}

export function reviewStops(def: ChapterDef): Stop[] {
  const r = chapterReview(def.slug);
  if (!r) return [];
  const first = def.steps.length + def.workbench.length;
  const base = (local: number, title: string, caption: string, paragraphs: string[]): Stop => ({
    exhibit: null,
    spread: local,
    page: { kicker: `chapter ${def.number} · review`, title, paragraphs: paragraphs.map((text) => [{ text, accent: false }]) },
    figure: "",
    caption: "",
    overlay: null,
    beats: [flat(caption)],
  });
  return [{ ...base(first, reviewTitles[0], "Review: what to remember, then open each answer", [r.lesson, r.why, ...r.takeaways]), overlay: reviewOverlay, paint: { left: reviewLeft(def, r) } }];
}

export const estimateSpreads = 1 + estimates.length;

const estimatePage = (k: number) => leftPage((chapterPage("estimates") ?? 0) + k);

function estimateListPage(canvas: HTMLCanvasElement, palette: BookPalette, fonts: Fonts) {
  const { ctx, x0, x1 } = begin(canvas, "right");
  ctx.fillStyle = palette.faint;
  ctx.font = `26px ${fonts.sans}`;
  ctx.fillText(`Every Byte · ${estimatesTitle}`, x0, 150);
  ctx.fillStyle = palette.ink;
  ctx.font = `92px ${fonts.serif}`;
  ctx.fillText("the problems", x0, 260);
  estimates.forEach((e, k) => {
    const y = 380 + k * ROW;
    ctx.fillStyle = palette.faint;
    ctx.font = `40px ${fonts.serif}`;
    ctx.fillText(String(k + 1), x0, y);
    const target = String(estimatePage(k + 1));
    ctx.font = `30px ${fonts.sans}`;
    const pw = ctx.measureText(target).width;
    ctx.fillText(target, x1 - pw, y);
    const tx = x0 + 70;
    let size = 46;
    ctx.font = `${size}px ${fonts.serif}`;
    while (size > 26 && ctx.measureText(e.title).width > x1 - pw - 40 - tx) ctx.font = `${--size}px ${fonts.serif}`;
    ctx.fillStyle = palette.ink;
    ctx.fillText(e.title, tx, y);
    ctx.fillStyle = palette.faint;
    for (let x = tx + ctx.measureText(e.title).width + 18; x < x1 - pw - 22; x += 16) ctx.fillRect(x, y - 4, 3, 3);
  });
  ctx.fillStyle = palette.blue;
  ctx.font = `40px ${fonts.serif}`;
  paragraph(ctx, "Work each one out on paper, then turn the page for the working.", x0, H - 250, x1 - x0, 48);
}

function estimateQuestion(e: Estimate, k: number) {
  return (canvas: HTMLCanvasElement, palette: BookPalette, fonts: Fonts) => {
    const { ctx, x0, x1 } = begin(canvas, "left");
    const width = x1 - x0;
    ctx.fillStyle = palette.faint;
    ctx.font = `26px ${fonts.sans}`;
    ctx.fillText(`${estimatesTitle} · problem ${k + 1} of ${estimates.length}`, x0, 150);
    ctx.fillStyle = palette.ink;
    fitFont(ctx, e.title, 92, width, fonts.serif);
    ctx.fillText(e.title, x0, 260);
    fitLayout((scale, draw) => {
      ctx.fillStyle = palette.ink;
      ctx.font = `${38 * scale}px ${fonts.sans}`;
      let y = paragraph(ctx, e.question, x0, 370, width, 56 * scale, draw) + 40 * scale;
      ctx.fillStyle = palette.blue;
      ctx.font = `${40 * scale}px ${fonts.serif}`;
      y = paragraph(ctx, e.first, x0, y, width, 56 * scale, draw) + 50 * scale;
      ctx.fillStyle = palette.faint;
      ctx.font = `${24 * scale}px ${fonts.sans}`;
      if (draw) ctx.fillText("sources", x0, y);
      y += 14 * scale;
      for (const source of e.sources) {
        ctx.font = `${26 * scale}px ${fonts.sans}`;
        y = paragraph(ctx, source, x0, y + 28 * scale, width, 36 * scale, draw) - 6 * scale;
      }
      return y;
    }, H - 170);
  };
}

const beyondLinkText = (e: Estimate) => `Beyond this engine: ${beyondTopics.find((t) => t.id === e.beyond)?.title ?? beyondTitle} →`;

function estimateWorking(e: Estimate, k: number, link?: PageLink) {
  return (canvas: HTMLCanvasElement, palette: BookPalette, fonts: Fonts) => {
    const { ctx, x0, x1 } = begin(canvas, "right");
    const width = x1 - x0;
    ctx.fillStyle = palette.faint;
    ctx.font = `26px ${fonts.sans}`;
    ctx.fillText(`problem ${k + 1} · the working`, x0, 150);
    ctx.fillStyle = palette.ink;
    ctx.font = `92px ${fonts.serif}`;
    ctx.fillText("working", x0, 260);
    fitLayout((scale, draw) => {
      let y = 340;
      e.steps.forEach((step, i) => {
        ctx.fillStyle = palette.blue;
        ctx.font = `${36 * scale}px ${fonts.serif}`;
        if (draw) ctx.fillText(String(i + 1), x0, y + 28 * scale);
        ctx.fillStyle = palette.ink;
        ctx.font = `${29 * scale}px ${fonts.sans}`;
        y = paragraph(ctx, step, x0 + 50, y + 28 * scale, width - 50, 42 * scale, draw) + 14 * scale;
      });
      ctx.fillStyle = palette.faint;
      ctx.font = `${24 * scale}px ${fonts.sans}`;
      y += 30 * scale;
      if (draw) ctx.fillText("the answer", x0, y);
      ctx.fillStyle = palette.blue;
      ctx.font = `${40 * scale}px ${fonts.serif}`;
      y = paragraph(ctx, e.answer, x0, y + 46 * scale, width, 52 * scale, draw) + 16 * scale;
      ctx.fillStyle = palette.ink;
      ctx.font = `${30 * scale}px ${fonts.sans}`;
      return paragraph(ctx, e.teaches, x0, y + 20 * scale, width, 44 * scale, draw);
    }, link ? H - 270 : H - 170);
    if (link) {
      ctx.fillStyle = palette.blue;
      ctx.font = `38px ${fonts.serif}`;
      ctx.fillText(beyondLinkText(e), x0, H - 200);
      link.lines = [under(ctx, beyondLinkText(e), x0, H - 200, 38)];
    }
  };
}

export function estimateStops(firstSpread: number): Stop[] {
  const intro: Stop = {
    ...flatStop(firstSpread, `Estimate it yourself: ${estimates.length} problems`, estimatesTitle, estimatesIntro),
    paint: { left: textPage("left", "Every Byte", estimatesTitle, estimatesIntro, 34), right: estimateListPage },
  };
  return [
    intro,
    ...estimates.map((e, k): Stop => {
      const link: PageLink | undefined = e.beyond ? { side: "right", box: [170 / W, (H - 250) / H, (W - 130) / W, (H - 180) / H], href: `#beyond:${beyondTopics.findIndex((t) => t.id === e.beyond)}`, label: beyondLinkText(e) } : undefined;
      return {
        ...flatStop(firstSpread + 1 + k, `Estimate ${k + 1}: ${e.title}`, e.title, [e.question, e.first, ...e.steps, e.answer, e.teaches]),
        paint: { left: estimateQuestion(e, k), right: estimateWorking(e, k, link) },
        links: link ? [link] : undefined,
      };
    }),
  ];
}

export type BeyondPage = { kind: "intro" } | { kind: "topic"; topic: BeyondTopic } | { kind: "units" };
export type BeyondSpread = { left: BeyondPage; right: BeyondPage };

const beyondPages: BeyondPage[] = [{ kind: "intro" }, ...beyondTopics.map((topic): BeyondPage => ({ kind: "topic", topic })), { kind: "units" }];

export const beyondSpreads: BeyondSpread[] = Array.from({ length: Math.ceil(beyondPages.length / 2) }, (_, k) => ({ left: beyondPages[2 * k], right: beyondPages[2 * k + 1] ?? { kind: "units" } }));

export const beyondSpreadOf = (topic: number) => Math.floor((topic + 1) / 2);

export const beyondUnitsTitle = "in bytes per token";
export const beyondUnitsNote = "None of the four is measured in bytes per token in this engine.";


export const estimateOf = (topic: BeyondTopic) => {
  const index = estimates.findIndex((e) => e.id === topic.estimate);
  return index < 0 ? undefined : { index, href: `#estimates:${index + 1}`, text: `Estimate ${index + 1}: ${estimates[index].title} →` };
};

function beyondTopicPage(topic: BeyondTopic, side: Side) {
  const left = side === "left" ? 130 : 170;
  const right = side === "left" ? W - 170 : W - 130;
  const estimate = estimateOf(topic);
  const source: PageLink = { side, box: [left / W, (H - 300) / H, right / W, (H - 130) / H], href: topic.source.href, label: topic.source.label };
  const inside: PageLink | undefined = estimate ? { side, box: [left / W, (H - 420) / H, right / W, (H - 350) / H], href: estimate.href, label: estimate.text } : undefined;
  const paint = (canvas: HTMLCanvasElement, palette: BookPalette, fonts: Fonts) => {
    const { ctx, x0, x1 } = begin(canvas, side);
    const width = x1 - x0;
    ctx.fillStyle = palette.faint;
    ctx.font = `26px ${fonts.sans}`;
    ctx.fillText(`${beyondTitle} · ${topic.unit}`, x0, 150);
    ctx.fillStyle = palette.ink;
    fitFont(ctx, topic.title, 92, width, fonts.serif);
    ctx.fillText(topic.title, x0, 260);
    let px = 34;
    const fit = (draw: boolean) => {
      ctx.font = `${px}px ${fonts.sans}`;
      let y = 360;
      for (const text of topic.paragraphs) y = paragraph(ctx, text, x0, y, width, px * 1.5, draw) + px * 0.8;
      return y - px * 2.3;
    };
    while (px > 24 && fit(false) > (inside ? H - 450 : H - 350)) px -= 1;
    fit(true);
    if (inside && estimate) {
      ctx.fillStyle = palette.blue;
      ctx.font = `38px ${fonts.serif}`;
      ctx.fillText(estimate.text, x0, H - 370);
      inside.lines = [under(ctx, estimate.text, x0, H - 370, 38)];
    }
    ctx.fillStyle = palette.faint;
    ctx.font = `24px ${fonts.sans}`;
    ctx.fillText("the source to read", x0, H - 290);
    ctx.fillStyle = palette.blue;
    ctx.font = `28px ${fonts.sans}`;
    const sourceLines = lines(ctx, topic.source.label, width);
    sourceLines.forEach((line, i) => ctx.fillText(line, x0, H - 244 + i * 40));
    source.lines = sourceLines.map((line, i) => under(ctx, line, x0, H - 244 + i * 40, 28));
  };
  return { paint, links: inside ? [inside, source] : [source] };
}

function beyondUnitsPage(side: Side) {
  return (canvas: HTMLCanvasElement, palette: BookPalette, fonts: Fonts) => {
    const { ctx, x0, x1 } = begin(canvas, side);
    ctx.fillStyle = palette.faint;
    ctx.font = `26px ${fonts.sans}`;
    ctx.fillText(beyondTitle, x0, 150);
    ctx.fillStyle = palette.ink;
    ctx.font = `92px ${fonts.serif}`;
    ctx.fillText(beyondUnitsTitle, x0, 260);
    let y = 420;
    for (const topic of beyondTopics) {
      ctx.fillStyle = palette.ink;
      fitFont(ctx, topic.title, 52, x1 - x0, fonts.serif);
      ctx.fillText(topic.title, x0, y);
      ctx.fillStyle = palette.blue;
      ctx.font = `34px ${fonts.sans}`;
      y = paragraph(ctx, topic.unit, x0, y + 58, x1 - x0, 48) + 80;
    }
    ctx.fillStyle = palette.faint;
    ctx.font = `30px ${fonts.sans}`;
    paragraph(ctx, beyondUnitsNote, x0, y + 10, x1 - x0, 44);
  };
}

export function beyondStops(firstSpread: number): Stop[] {
  return beyondSpreads.map((spread, k) => {
    const sides = (["left", "right"] as const).map((side) => {
      const page = spread[side];
      if (page.kind === "topic") return beyondTopicPage(page.topic, side);
      if (page.kind === "units") return { paint: beyondUnitsPage(side), links: [] as PageLink[] };
      return { paint: textPage(side, "Every Byte", beyondTitle, beyondIntro, 36), links: [] as PageLink[] };
    });
    const topics = [spread.left, spread.right].flatMap((p) => (p.kind === "topic" ? [p.topic] : []));
    const title = spread.left.kind === "topic" ? spread.left.topic.title : beyondTitle;
    return {
      ...flatStop(firstSpread + k, `Beyond this engine: ${topics.map((t) => t.title).join(" and ")}`, title, topics.flatMap((t) => t.paragraphs)),
      paint: { left: sides[0].paint, right: sides[1].paint },
      links: [...sides[0].links, ...sides[1].links],
    };
  });
}

export function engineStops(firstSpread: number): Stop[] {
  const perPage = [4, 5, 5, 6];
  const tags = `${engineKeys.map((k) => `${engines[k].name} ${engines[k].tag}`).join(" · ")} · checked ${enginesChecked}`;
  const page = (p: number) => {
    const side: Side = p % 2 === 0 ? "left" : "right";
    const x0 = side === "left" ? 130 : 170;
    const x1 = side === "left" ? W - 170 : W - 130;
    const start = perPage.slice(0, p).reduce((a, b) => a + b, 0);
    const rows = engineRows.slice(start, start + perPage[p]);
    const top = p === 0 ? 560 : 300;
    const pitch = Math.min(236, (H - 170 - 176 - top) / (rows.length - 1));
    const fit = pitch / 236;
    const tx = x0 + 60;
    const sx = x0 + 200;
    const links: PageLink[] = rows.flatMap((r, i) => {
      const y = top + i * pitch;
      const chapter: PageLink = { side, box: toBox(tx - 60, x1, y, 60), href: bookHref(r.slug), label: `chapter ${chapterNumber(r.slug)}, ${chapterTitle(r.slug)}` };
      const cells = engineKeys.flatMap((k, j): PageLink[] => {
        const href = engineHref(k, r[k]);
        const sy = y + (80 + j * 68) * fit;
        return href ? [{ side, box: [sx / W, (sy - 32) / H, x1 / W, (sy + 36) / H], href, label: `${engines[k].name}: ${"none" in r[k] ? "" : r[k].symbol}` }] : [];
      });
      return [chapter, ...cells];
    });
    const paint = (canvas: HTMLCanvasElement, palette: BookPalette, fonts: Fonts) => {
      const { ctx } = begin(canvas, side);
      ctx.fillStyle = palette.faint;
      ctx.font = `26px ${fonts.sans}`;
      ctx.fillText(p === 0 ? `Every Byte · ${beyondTitle}` : enginesTitle, x0, 150);
      if (p === 0) {
        ctx.fillStyle = palette.ink;
        fitFont(ctx, enginesTitle, 92, x1 - x0, fonts.serif);
        ctx.fillText(enginesTitle, x0, 260);
        ctx.font = `30px ${fonts.sans}`;
        const y = paragraph(ctx, "For each chapter, the file and the function to open next in vLLM and llama.cpp. The links open the code at the version named here.", x0, 350, x1 - x0, 44);
        ctx.fillStyle = palette.faint;
        fitFont(ctx, tags, 24, x1 - x0, fonts.sans);
        ctx.fillText(tags, x0, y + 20);
      }
      let linkAt = 0;
      rows.forEach((r, i) => {
        const y = top + i * pitch;
        ctx.fillStyle = palette.faint;
        ctx.font = `34px ${fonts.serif}`;
        ctx.fillText(String(chapterNumber(r.slug)), x0, y);
        ctx.fillStyle = palette.ink;
        fitFont(ctx, chapterTitle(r.slug), 40, x1 - tx, fonts.serif);
        ctx.fillText(chapterTitle(r.slug), tx, y);
        links[linkAt++].lines = [under(ctx, chapterTitle(r.slug), tx, y, 40)];
        ctx.fillStyle = palette.faint;
        fitFont(ctx, r.idea, 25, x1 - tx, fonts.sans);
        ctx.fillText(r.idea, tx, y + 36 * fit);
        engineKeys.forEach((k, j) => {
          const cell = r[k];
          const sy = y + (80 + j * 68) * fit;
          ctx.fillStyle = palette.faint;
          ctx.font = `23px ${fonts.sans}`;
          ctx.fillText(engines[k].name, tx, sy);
          if ("none" in cell) {
            fitFont(ctx, cell.none, 24, x1 - sx, fonts.sans);
            ctx.fillText(cell.none, sx, sy);
            return;
          }
          ctx.fillStyle = palette.blue;
          fitFont(ctx, cell.symbol, 27, x1 - sx, fonts.mono);
          ctx.fillText(cell.symbol, sx, sy);
          links[linkAt++].lines = [under(ctx, cell.symbol, sx, sy, 27)];
          ctx.fillStyle = palette.faint;
          const path = `${cell.path}:${cell.line}`;
          fitFont(ctx, path, 20, x1 - sx, fonts.mono);
          ctx.fillText(path, sx, sy + 28 * fit);
        });
      });
    };
    return { paint, links, rows };
  };
  return [0, 1].map((k) => {
    const [left, right] = [page(2 * k), page(2 * k + 1)];
    const shown = [...left.rows, ...right.rows];
    return {
      ...flatStop(firstSpread + k, `${enginesTitle}: chapters ${chapterNumber(shown[0].slug)} to ${chapterNumber(shown.at(-1)!.slug)}`, enginesTitle, k === 0 ? enginesIntro : shown.map((r) => `${chapterTitle(r.slug)}: ${r.idea}`)),
      paint: { left: left.paint, right: right.paint },
      links: [...left.links, ...right.links],
    };
  });
}

const countWords = (texts: string[]) => texts.join(" ").split(/\s+/).filter(Boolean).length;
export const startWords = countWords([...forWho, ...needFirst, ...tokenLife, ...serving, ...servingFigure]);
export const startSpreadCount = startSpreads;

export function setBookRoute(defs: ChapterDef[]) {
  // skipped outside learning mode: deep dives, then the review and exercise spreads after the sandboxes
  deep = new Set(defs.flatMap((d) => [...d.steps.flatMap((s, i) => (s.group === deepGroup ? [`${d.slug}:${i}`] : [])), ...Array.from({ length: reviewCount(d.slug) + chapterExercises(d.slug).length }, (_, j) => `${d.slug}:${d.steps.length + d.workbench.length + j}`)]));
  const found = shortRoute(defs.map((d) => ({ slug: d.slug, steps: d.steps.slice(d.lead ?? 0) })), startWords, startSpreads);
  const chapterStopsOf = (c: { slug: string; picks: number[] }) => {
    const lead = defs.find((d) => d.slug === c.slug)?.lead ?? 0;
    return [-1, ...Array.from({ length: lead }, (_, i) => i), ...c.picks.map((i) => i + lead)].map((local) => ({ key: c.slug, local }));
  };
  route = { order: [...Array.from({ length: startSpreads }, (_, local) => ({ key: "start", local })), ...found.chapters.flatMap(chapterStopsOf)], chapters: found.chapters.map((c) => c.slug), minutes: found.minutes };
}

type Measure = (text: string, px: number, family: "serif" | "sans") => number;
export type GlossaryPage = { kind: "title" } | { kind: "terms"; keys: string[] } | { kind: "blank" };
export type GlossarySpread = { left: GlossaryPage; right: GlossaryPage };

export const glossaryTitle = "Glossary";
export const glossaryIntro = [`The ${glossaryEntries.length} terms the chapters explain when you point at them, in alphabetical order. Each one gives what the abbreviation stands for or what the word means, then why it matters in this engine.`, "The scroll site has the same list at /kernels/glossary, with a filter and the chapter that first uses each term."];
const glossarySorted = [...glossaryEntries].sort((a, b) => a.term.localeCompare(b.term, "en", { sensitivity: "base" }));
const glossaryLetter = (term: string) => (/^[a-z]/i.test(term) ? term[0].toUpperCase() : "#");
const GLOSSARY_TOP = 210;
const GLOSSARY_BOTTOM = H - 170;
const GLOSSARY_WIDTH = W - 300;

function measureLines(measure: Measure, text: string, px: number, family: "serif" | "sans", width: number, first = width): string[] {
  const out: string[] = [];
  let line = "";
  for (const word of text.split(/\s+/)) {
    const next = line ? `${line} ${word}` : word;
    if (line && measure(next, px, family) > (out.length ? width : first)) {
      out.push(line);
      line = word;
    } else line = next;
  }
  if (line) out.push(line);
  return out;
}

function glossaryEntryLayout(measure: Measure, e: GlossEntry, s: number, width = GLOSSARY_WIDTH) {
  const termWidth = measure(e.term, 46 * s, "serif");
  const tail = width - termWidth - 24 * s;
  const fullLines = measureLines(measure, e.full, 28 * s, "sans", width, tail);
  const sameLine = measure(fullLines[0], 28 * s, "sans") <= tail;
  const whyLines = measureLines(measure, e.why, 30 * s, "sans", width);
  const height = 46 * s + (fullLines.length - (sameLine ? 1 : 0)) * 38 * s + 46 * s + (whyLines.length - 1) * 42 * s + 44 * s;
  return { termWidth, fullLines, sameLine, whyLines, height };
}

const estimate: Measure = (text, px, family) => text.length * px * (family === "serif" ? 0.45 : 0.5);
const GLOSSARY_LETTER_H = 96;

const glossaryTermPages: string[][] = [];
for (let k = 0, y = GLOSSARY_TOP, page: string[] = []; k < glossarySorted.length; k++) {
  const e = glossarySorted[k];
  const head = k === 0 || glossaryLetter(e.term) !== glossaryLetter(glossarySorted[k - 1].term) ? GLOSSARY_LETTER_H : 0;
  const need = head + glossaryEntryLayout(estimate, e, 1).height;
  if (page.length && y + need > GLOSSARY_BOTTOM) {
    glossaryTermPages.push(page);
    page = [];
    y = GLOSSARY_TOP;
  }
  page.push(e.key);
  y += need;
  if (k === glossarySorted.length - 1) glossaryTermPages.push(page);
}

const glossaryPages: GlossaryPage[] = [{ kind: "title" }, ...glossaryTermPages.map((keys): GlossaryPage => ({ kind: "terms", keys }))];
export const glossarySpreads: GlossarySpread[] = Array.from({ length: Math.ceil(glossaryPages.length / 2) }, (_, k) => ({ left: glossaryPages[2 * k], right: glossaryPages[2 * k + 1] ?? { kind: "blank" } }));

function glossaryTermsPage(keys: string[], side: Side) {
  return (canvas: HTMLCanvasElement, palette: BookPalette, fonts: Fonts) => {
    const { ctx, x0, x1 } = begin(canvas, side);
    const width = x1 - x0;
    const family = (f: "serif" | "sans") => (f === "serif" ? fonts.serif : fonts.sans);
    const measure: Measure = (text, px, f) => {
      ctx.font = `${px}px ${family(f)}`;
      return ctx.measureText(text).width;
    };
    const entries = keys.map((key) => glossary[key]);
    const letters = [...new Set(entries.map((e) => glossaryLetter(e.term)))];
    ctx.fillStyle = palette.faint;
    ctx.font = `26px ${fonts.sans}`;
    ctx.fillText(`Every Byte · glossary · ${letters.length > 1 ? `${letters[0]} to ${letters.at(-1)}` : letters[0]}`, x0, 150);
    fitLayout((s, draw) => {
      let y = GLOSSARY_TOP;
      entries.forEach((e, i) => {
        const before = i === 0 ? glossarySorted[glossarySorted.indexOf(e) - 1] : entries[i - 1];
        if (!before || glossaryLetter(before.term) !== glossaryLetter(e.term)) {
          if (draw) {
            ctx.fillStyle = palette.blue;
            ctx.font = `${64 * s}px ${fonts.serif}`;
            ctx.fillText(glossaryLetter(e.term), x0, y + 64 * s);
          }
          y += GLOSSARY_LETTER_H * s;
        }
        const l = glossaryEntryLayout(measure, e, s, width);
        let base = y + 46 * s;
        if (draw) {
          ctx.fillStyle = palette.ink;
          ctx.font = `${46 * s}px ${fonts.serif}`;
          ctx.fillText(e.term, x0, base);
          ctx.fillStyle = palette.faint;
          ctx.font = `${28 * s}px ${fonts.sans}`;
          l.fullLines.forEach((line, j) => {
            if (j === 0 && l.sameLine) ctx.fillText(line, x0 + l.termWidth + 24 * s, base);
            else ctx.fillText(line, x0, base + (j + (l.sameLine ? 0 : 1)) * 38 * s);
          });
          ctx.fillStyle = palette.ink;
          ctx.font = `${30 * s}px ${fonts.sans}`;
          const whyTop = base + (l.fullLines.length - (l.sameLine ? 1 : 0)) * 38 * s + 46 * s;
          l.whyLines.forEach((line, j) => ctx.fillText(line, x0, whyTop + j * 42 * s));
        }
        base += l.height;
        y = base - 46 * s;
      });
      return y - 44 * s + 12 * s;
    }, GLOSSARY_BOTTOM);
  };
}

export function glossaryStops(firstSpread: number): Stop[] {
  return glossarySpreads.map((spread, k) => {
    const paint = (page: GlossaryPage, side: Side) => (page.kind === "title" ? textPage(side, "Every Byte · glossary", glossaryTitle, glossaryIntro, 36) : page.kind === "terms" ? glossaryTermsPage(page.keys, side) : (canvas: HTMLCanvasElement) => void begin(canvas, side));
    const terms = [spread.left, spread.right].flatMap((p) => (p.kind === "terms" ? p.keys.map((key) => glossary[key]) : []));
    const caption = terms.length ? `Glossary: ${terms[0].term} to ${terms.at(-1)!.term}` : glossaryTitle;
    return {
      ...flatStop(firstSpread + k, caption, glossaryTitle, terms.length ? terms.map((e) => `${e.term}, ${e.full}. ${e.why}`) : glossaryIntro),
      paint: { left: paint(spread.left, "left"), right: paint(spread.right, "right") },
    };
  });
}
