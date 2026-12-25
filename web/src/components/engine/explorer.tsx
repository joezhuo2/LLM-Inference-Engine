"use client";

import { entries, stopOfStep } from "./steps";
import { example, stepParts, tour, type TourPart } from "@/content/engine-parts";
import styles from "./engine.module.css";

export type Run = { at: number; words: number };
export const WAY = tour.findIndex((t) => t.id === "text");
export const samePart = (a: TourPart | null, b: TourPart) => a?.step === b.step && a.note === b.note;
export const nextRun = (run: Run): Run => (run.at < WAY ? { at: run.at + 1, words: run.at + 1 === WAY ? 1 : 0 } : { at: run.words < example.reply.length ? WAY : WAY + 1, words: Math.min(run.words + 1, example.reply.length) });
export const running = (run: Run | null): run is Run => !!run && run.at <= WAY;

type Props = { flat: boolean; picked: TourPart | null; group: number; run: Run | null; choose: (part: TourPart | null) => void; open: (group: number) => void; start: () => void; go: (stop: number) => void };

export function Explorer({ flat, picked, group, run, choose, open, start, go }: Props) {
  const busy = running(run);
  const step = (part: TourPart) => (
    <a
      href={`#step-${part.step + 1}`}
      className="link-underline text-text"
      onClick={(e) => {
        if (flat) return;
        e.preventDefault();
        go(stopOfStep(part.step));
      }}
    >
      {entries[part.step].title}
    </a>
  );
  return (
    <div className="rounded border border-border bg-surface p-5">
      <h2 className="font-serif text-3xl leading-tight text-text">the finished engine</h2>
      <div className="mt-3 text-[13px] leading-relaxed">
        <p className="text-muted">
          prompt <span className="ml-2 text-text">{example.prompt}</span>
        </p>
        <p className="text-muted">
          text <span className="ml-2 text-accent">{(flat || !run ? example.reply : example.reply.slice(0, run.words)).join("")}</span>
          {busy && <span className={styles.caret} />}
        </p>
        {!flat && (
          <button type="button" onClick={start} className="pressable mt-3 rounded-full border border-accent bg-accent-dim px-4 py-1.5 text-text transition-colors duration-200 hover:bg-accent hover:text-bg max-sm:py-3">
            {busy ? "stop" : run ? "run it again" : "run the prompt"}
          </button>
        )}
        <span className="ml-3 text-xs text-muted">The sentence is an example.</span>
        <span role="status" className="sr-only">
          {busy ? `${tour[run.at].name}. ${tour[run.at].text}` : run ? example.reply.join("") : ""}
        </span>
      </div>
      <div className="mt-4 border-t border-border">
        {tour.map((t, i) => {
          const chosen = t.parts.find((p) => samePart(picked, p));
          return (
            <details key={t.name} open={flat || i === group} className={styles.group} data-now={(busy && run.at === i) || undefined}>
              <summary
                className="flex cursor-pointer items-baseline gap-3 py-1.5 text-[15px] text-text max-sm:py-3"
                onClick={(e) => {
                  e.preventDefault();
                  if (!flat) open(i === group ? -1 : i);
                }}
              >
                <span aria-hidden="true" className="w-3 shrink-0 text-xs tabular-nums text-muted">
                  {i <= WAY ? i + 1 : "+"}
                </span>
                {t.name}
              </summary>
              <div className="pb-3 pl-6 text-[13px] leading-relaxed text-muted">
                <p>{t.text}</p>
                <ul className={flat ? "mt-2 space-y-2" : "mt-2 flex flex-wrap gap-1.5"}>
                  {t.parts.map((p) => {
                    const note = stepParts[p.step].notes[p.note];
                    const on = samePart(picked, p);
                    return (
                      <li key={`${p.step}-${p.note}`}>
                        {flat ? (
                          <>
                            <span className="text-text">{note.name}: </span>
                            {note.text} {step(p)}
                          </>
                        ) : (
                          <>
                            <button type="button" aria-pressed={on} onClick={() => choose(on ? null : p)} className={`pressable rounded-full border px-2.5 py-1 text-xs transition-colors duration-200 max-sm:px-4 max-sm:py-2.5 ${on ? "border-accent bg-accent-dim text-text" : "border-border text-text hover:border-accent"}`}>
                              {note.name}
                            </button>
                            <span className="sr-only">{note.text}</span>
                          </>
                        )}
                      </li>
                    );
                  })}
                </ul>
                {!flat && chosen && (
                  <p key={`${chosen.step}-${chosen.note}`} className={`${styles.reading} mt-3`}>
                    <span className="text-text">{stepParts[chosen.step].notes[chosen.note].text}</span>
                    <span className="mt-1 block">Added in the step {step(chosen)}</span>
                  </p>
                )}
              </div>
            </details>
          );
        })}
      </div>
    </div>
  );
}
