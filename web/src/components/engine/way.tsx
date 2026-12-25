import type { Station } from "@/content/engine-parts";
import styles from "./engine.module.css";

const slots = [0, 1, 2, 3, 4, 5];
const columns = [0, 1, 2, 3, 4, 5, 6, 7];

export function Way({ station, spare }: { station: Station | null; spare: boolean }) {
  const on = (id: Station) => ({ className: styles.station, "data-on": station === id || undefined });
  return (
    <div aria-hidden="true" className={`${styles.way} ${spare ? "max-sm:hidden" : ""} flex shrink-0 items-end gap-2 text-xs text-muted`}>
      <span className="max-sm:hidden" data-on={station === "prompt" || undefined}>prompt</span>
      <svg viewBox="0 0 190 64" className="h-[4.5rem] w-auto overflow-visible max-sm:h-11" fill="none" strokeWidth="1.25">
        <g {...on("memory")}>
          <rect x="14" y="8" width="34" height="42" rx="1" />
          <path d="M14 18H48M14 28H48M20 28V50M26 28V50M31 28V50M37 28V50M43 28V50M14 39H48" />
        </g>
        <g {...on("kernels")}>
          {slots.map((k) => (
            <rect key={k} x="60" y={10 + k * 6.8} width="14" height="5" rx="1" />
          ))}
        </g>
        <g {...on("layers")}>
          {columns.map((c) => (
            <rect key={c} x={84 + c * 7} y="14" width="4.5" height="32" rx="1" />
          ))}
        </g>
        <g {...on("queue")}>
          <path d="M82 4H150" />
          {columns.map((c) => (
            <rect key={c} x={88 + c * 8} y="4" width="4" height="6" />
          ))}
        </g>
        <g {...on("drive")}>
          <rect x="148" y="15" width="15" height="24" rx="1" />
          <path d="M153 15V39M158 15V39M78 50H172" />
          <circle cx="172" cy="46" r="8" />
        </g>
        <g {...on("prompt")}>
          <rect x="58" y="53" width="12" height="7" rx="1" />
        </g>
        <g {...on("text")}>
          <path d="M82 53H142L148 62H88Z" />
        </g>
        <path className={styles.path} d="M0 57H67V30H112V57H190" />
        <path className={styles.pulse} pathLength="100" d="M0 57H67V30H112V57H190" />
        <g {...on("bench")}>
          <circle cx="181" cy="22" r="7" />
          <path d="M181 22L185 18M181 29V34" />
        </g>
      </svg>
      <span className="max-sm:hidden" data-on={station === "text" || undefined}>text</span>
    </div>
  );
}
