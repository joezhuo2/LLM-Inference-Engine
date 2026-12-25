"use client";

import { AnimatePresence, motion } from "motion/react";
import { type Ref, useEffect, useImperativeHandle, useRef, useState } from "react";
import styles from "./engine.module.css";

export type TagItem = { key: string; at: string; name: string; text?: string; from?: string; brief?: boolean };
export type TagHandle = { at: () => string | undefined; box: () => { x: number; y: number; w: number; h: number } | null; place: (part: { x: number; y: number }, room: { right: number; floor: number }, dt: number) => void };

const ease = [0.23, 1, 0.32, 1] as const;
const spring = (p: number[], goal: number, k: number, c: number, dt: number) => {
  p[1] += (k * (goal - p[0]) - c * p[1]) * dt;
  p[0] += p[1] * dt;
};

export function Tag({ item, quick, reduced, ref }: { item: TagItem | null; quick: boolean; reduced: boolean; ref: Ref<TagHandle> }) {
  const [held, setHeld] = useState(item);
  const [open, setOpen] = useState(false);
  const [height, setHeight] = useState<number>();
  const root = useRef<HTMLDivElement>(null);
  const rod = useRef<HTMLDivElement>(null);
  const paper = useRef<HTMLDivElement>(null);
  const words = useRef<HTMLDivElement>(null);
  const body = useRef({ x: [0, 0], y: [0, 0], px: [0, 0], py: [0, 0], shut: 1 });
  if (item && (item.key !== held?.key || item.brief !== held.brief)) setHeld(item);
  const shown = !!item;

  useEffect(() => {
    const t = setTimeout(() => setOpen(shown), shown || quick || reduced ? 0 : 120);
    return () => clearTimeout(t);
  }, [shown, quick, reduced]);

  useEffect(() => {
    if (!words.current) return;
    const o = new ResizeObserver(([e]) => setHeight(e.borderBoxSize[0].blockSize));
    o.observe(words.current);
    return () => o.disconnect();
  }, []);

  useImperativeHandle(ref, () => ({
    at: () => root.current?.dataset.at,
    box: () => (root.current?.hasAttribute("data-open") && paper.current ? { x: body.current.x[0], y: body.current.y[0], w: paper.current.offsetWidth, h: paper.current.offsetHeight } : null),
    place(part, room, dt) {
      const [el, r, p] = [root.current, rod.current, paper.current];
      if (!el || !r || !p) return;
      const b = body.current;
      const shut = !el.hasAttribute("data-open");
      const [w, h] = [p.offsetWidth, p.offsetHeight];
      const tight = room.right < 480;
      const left = tight ? part.x > room.right / 2 : part.x + 44 + w > room.right;
      const beside = left ? part.x - 44 - w : part.x + 44;
      const x = tight ? (left ? 8 : room.right - w) : Math.max(8, Math.min(beside, room.right - w));
      const y = tight ? (part.y > room.floor / 2 ? 8 : room.floor - h) : Math.max(8, Math.min(part.y - h / 2 - 18, room.floor - h));
      if (reduced || !dt || (b.shut > 0.2 && !shut)) [b.x, b.y, b.px, b.py] = [[x, 0], [y, 0], [part.x, 0], [part.y, 0]];
      else
        for (let i = 0; i < 4; i++) {
          spring(b.x, x, 150, 21, dt / 4);
          spring(b.y, y, 150, 21, dt / 4);
          spring(b.px, part.x, 420, 38, dt / 4);
          spring(b.py, part.y, 420, 38, dt / 4);
        }
      b.shut = shut ? b.shut + dt : 0;
      const side = b.x[0] + w / 2 < b.px[0];
      el.dataset.side = side ? "left" : "right";
      const [ex, ey] = [side ? b.x[0] + w : b.x[0], Math.max(b.y[0] + 16, Math.min(b.py[0], b.y[0] + h - 16))];
      const [dx, dy] = [ex - b.px[0], ey - b.py[0]];
      r.style.width = `${Math.hypot(dx, dy).toFixed(1)}px`;
      r.style.transform = `translate(${b.px[0].toFixed(1)}px, ${b.py[0].toFixed(1)}px) rotate(${Math.atan2(dy, dx).toFixed(4)}rad)`;
      p.style.transform = `translate(${b.x[0].toFixed(1)}px, ${b.y[0].toFixed(1)}px) rotate(${Math.max(-4, Math.min(4, b.x[1] * 0.005)).toFixed(2)}deg)`;
    },
  }), [reduced]);

  return (
    <div ref={root} aria-hidden="true" data-at={held?.at} data-open={(open && !!held) || undefined} data-brief={held?.brief || undefined} className={styles.tag}>
      <div ref={rod} className={styles.rod}>
        <i />
        <b />
      </div>
      <div ref={paper} className={styles.tip}>
        <div className={`${styles.sheet} rounded-md border border-border bg-surface text-[13px] leading-snug`} style={{ height }}>
          <div ref={words} className="relative">
            <AnimatePresence mode="popLayout" initial={false}>
              {held && (
                <motion.div
                  key={held.key}
                  className="w-full px-3 py-2.5"
                  initial={reduced ? false : { opacity: 0, transform: "translateY(8px)" }}
                  animate={{ opacity: 1, transform: "translateY(0px)" }}
                  exit={{ opacity: 0, transform: reduced ? "translateY(0px)" : "translateY(-6px)" }}
                  transition={{ duration: reduced ? 0 : 0.24, ease }}
                >
                  <div className="text-text">{held.name}</div>
                  {held.text && <p className="mt-1 text-xs leading-relaxed text-muted">{held.text}</p>}
                  {held.from && <p className="mt-1.5 text-xs text-accent">{held.from}</p>}
                </motion.div>
              )}
            </AnimatePresence>
          </div>
        </div>
      </div>
    </div>
  );
}
