import type { Ref } from "react";
import styles from "./engine.module.css";

export type LabelItem = { at: string; name: string; text: string; from?: string; main?: boolean; open: boolean; brief?: boolean };
type Box = { x: number; y: number; w: number; h: number };

const GAP = 12;
const meet = (a: Box, b: Box) => a.x < b.x + b.w && b.x < a.x + a.w && a.y < b.y + b.h && b.y < a.y + a.h;

export function Label({ item, onOver, onPress, ref }: { item: LabelItem; onOver: (on: boolean) => void; onPress: () => void; ref: Ref<HTMLDivElement> }) {
  return (
    <div ref={ref} aria-hidden="true" data-at={item.at} data-main={item.main} data-open={item.open || undefined} data-brief={(item.open && item.brief) || undefined} className={`${styles.label} text-xs`}>
      <span className={styles.dot} />
      <div className={styles.fold}>
        <div className={styles.name} onPointerEnter={(e) => e.pointerType === "mouse" && onOver(true)} onPointerLeave={(e) => e.pointerType === "mouse" && onOver(false)} onClick={onPress}>
          {item.name}
        </div>
        <div className={`${styles.more} leading-relaxed text-muted`}>
          <p>{item.text}</p>
          {item.from && <p className="mt-1.5 text-accent">{item.from}</p>}
        </div>
      </div>
    </div>
  );
}

export function placeLabels(all: (HTMLDivElement | null)[], spot: (at: string) => { x: number; y: number } | null, room: { right: number; floor: number }, on: boolean, tag: Box | null) {
  const list = all.flatMap((el) => {
    const p = el && spot(el.dataset.at!);
    if (!el || !p) {
      el?.removeAttribute("data-on");
      return [];
    }
    const fold = el.lastElementChild as HTMLElement;
    const name = fold.firstElementChild as HTMLElement;
    return [{ el, fold, p, w: name.offsetWidth, h: name.offsetHeight, W: fold.offsetWidth, H: fold.offsetHeight, name: { x: 0, y: 0, w: 0, h: 0 }, full: { x: 0, y: 0, w: 0, h: 0 } }];
  });
  for (const [i, l] of list.entries()) {
    const { p, w, h, W, H } = l;
    const left = p.x + GAP + w > room.right ? Math.max(8 - p.x, -GAP - w) : GAP;
    l.name = { x: p.x + left, y: p.y - h / 2, w, h };
    while (list.slice(0, i).some((o) => meet({ ...l.name, h: h + 3 }, { ...o.name, h: o.h + 3 }))) l.name.y = (p.y += 4) - h / 2;
    const open = l.el.hasAttribute("data-open");
    const up = open ? l.el.hasAttribute("data-up") : l.name.y + H > room.floor && l.name.y + h > room.floor - l.name.y;
    const x = Math.max(0, Math.min(W - w, l.name.x + W - room.right));
    const y = up ? H - h : 0;
    const top = l.name.y - y;
    const slip = open ? Math.max(8, Math.min(top, room.floor - H)) - top : 0;
    l.full = { x: l.name.x - x, y: top + slip, w: W, h: H };
    l.el.toggleAttribute("data-up", up);
    l.el.style.transform = `translate(${p.x.toFixed(1)}px, ${p.y.toFixed(1)}px)`;
    l.fold.style.transform = `translate(${Math.round(left - x)}px, ${Math.round(-h / 2 - y + slip)}px)`;
    for (const [side, v] of Object.entries({ t: y, r: W - x - w, b: H - y - h, l: x })) l.fold.style.setProperty(`--${side}`, `${Math.round(v)}px`);
  }
  const top = list.find((l) => l.el.hasAttribute("data-open") && !l.el.hasAttribute("data-brief"));
  for (const l of list) {
    l.el.toggleAttribute("data-on", on);
    l.el.toggleAttribute("data-under", l !== top && ((!!top && meet(top.full, l.name)) || (!!tag && meet(tag, l.name))));
  }
}
