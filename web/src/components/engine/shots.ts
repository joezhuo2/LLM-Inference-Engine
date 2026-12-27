import { S, stops } from "./steps";

export type Shot = { c: [number, number, number]; w: number; h: number; az: number; el: number };

const shot = (x: number, y: number, z: number, w: number, h: number, az: number, el: number): Shot => ({ c: [x, y, z], w, h, az, el });

const steps: Record<number, Shot> = {
  [S.store]: shot(-3.3, 2, 0, 5, 5, 24, 14),
  [S.sum]: shot(0.35, 0.85, 0.5, 5.4, 2.4, -8, 16),
  [S.model]: shot(-4.6, 0.8, 2.4, 2.4, 1.9, 20, 18),
  [S.frame]: shot(-0.2, 2, 0.4, 11, 5.4, -24, 18),
  [S.gemm]: shot(3.5, 1.2, 0.4, 3.8, 2.7, 22, 24),
  [S.load]: shot(-4.8, 2.3, 0.4, 5.2, 5, 26, 14),
  [S.check]: shot(-4.2, 3.2, 0.5, 3.3, 3, 18, 10),
  [S.cutter]: shot(-2.7, 0.9, 1, 3.6, 2, 18, 28),
  [S.kernels]: shot(-1.2, 2.2, 0.5, 3.4, 4.6, 24, 12),
  [S.print]: shot(-0.6, 1.6, 1.3, 3, 4, 44, 26),
  [S.dial]: shot(2.65, 0.95, 1.1, 1.8, 1.5, 14, 10),
  [S.pool]: shot(-4.1, 1.5, 0.4, 3.4, 3, 20, 14),
  [S.table]: shot(-3.7, 1.5, 0.7, 3.2, 2.5, 26, 16),
  [S.tickets]: shot(0.9, 2.9, 0.2, 5.8, 5.6, -20, 12),
  [S.shaft]: shot(0.9, 2.1, 0.6, 9, 5.8, 32, 16),
  [S.baseline]: shot(0, 1.4, 2.6, 8.4, 4.6, -8, 34),
  [S.recorder]: shot(-2.1, 3, 0.4, 3, 4.6, 26, 14),
  [S.fused]: shot(-1.9, 2.2, -0.2, 3.4, 4.6, 40, 14),
  [S.chains]: shot(3.4, 3.1, 0.1, 3.2, 3.2, 20, 8),
  [S.online]: shot(-2, 2.9, 0.6, 2.3, 1.9, 30, 14),
  [S.jaw]: shot(-2, 1.4, 0.6, 2.4, 2, 28, 12),
  [S.split]: shot(-1.9, 2.95, 0.8, 1.9, 1.7, 26, 20),
  [S.llama]: shot(0, 1.4, 2.6, 8.4, 4.6, 10, 34),
  [S.roof]: shot(-0.3, 4.6, -0.6, 11.6, 6.6, -10, 6),
  [S.roll]: shot(4.2, 0.9, 2.5, 3, 2.2, -12, 14),
  [S.gate]: shot(0.6, 4.4, 0.4, 4.4, 2.2, -12, 24),
  [S.ladder]: shot(2.2, 2.8, 0.1, 5.6, 4.2, 18, 12),
  [S.sweep]: shot(0.4, 1.6, 0.2, 9.4, 7, -30, 34),
  [S.embed]: shot(-2.1, 2, 0.5, 2.8, 4, 26, 12),
  [S.tiles]: shot(-4.2, 5.2, 0.1, 2.8, 2.3, 20, 8),
  [S.guess]: shot(-0.2, 2.6, 0.9, 4.8, 5.4, -30, 14),
  [S.shard]: shot(-6.4, 1.6, -0.4, 5.2, 3.6, -14, 18),
  [S.ranks]: shot(-4.8, 2.9, -0.4, 7.4, 5.2, -18, 14),
  [S.prefix]: shot(-3.7, 1.35, 0.8, 3.2, 2.5, 28, 14),
  [S.servers]: shot(0, 1.4, 2.6, 8.4, 4.6, -10, 34),
  [S.bolted]: shot(0.6, 4.4, 0.4, 4.4, 2.2, 14, 22),
  [S.qwen]: shot(-3, 3, 0.4, 5, 3.4, 26, 12),
  [S.coins]: shot(-2.5, 0.85, 2.6, 2.4, 2, 14, 16),
  [S.soak]: shot(3.6, 4.2, 0.4, 5.6, 3.6, 16, 10),
  [S.grouped]: shot(-2, 2.95, 0.6, 2.2, 1.8, 28, 14),
  [S.crates]: shot(0, 1.7, -3, 15, 6.4, 152, 24),
  [S.experts]: shot(5.7, 1.5, 0.2, 3.4, 3.2, 14, 12),
  [S.cache]: shot(-2, 2.6, -2.6, 11, 6, -14, 46),
  [S.layers]: shot(-0.9, 2.2, 0.6, 2.8, 4.7, -34, 12),
  [S.fp8]: shot(-4.15, 1.4, 0.6, 3.5, 2.5, -10, 22),
  [S.light]: shot(-4.15, 3.2, 0.6, 3.6, 2.9, -14, 16),
};

const chapters: Shot[] = [
  shot(0.4, 0.3, 1.6, 8, 3.4, -18, 38),
  shot(-1.2, 1.6, 0.6, 10.4, 5, -20, 22),
  shot(-0.8, 2, 0.4, 11.5, 5.8, 20, 16),
  shot(-0.6, 2.2, 0.6, 11, 5.8, -18, 16),
  shot(-0.2, 2.4, 0.4, 12, 6.4, 24, 16),
  shot(-0.2, 2.5, 0.4, 12, 6.6, -26, 14),
  shot(-0.2, 3.2, 0.2, 12.4, 8, 20, 12),
  shot(-1.2, 3, -0.4, 15, 8.2, -26, 16),
];

const intro = shot(-1, 2.45, 0.8, 14, 7.6, -16, 12);
const end = shot(-0.6, 2.65, -0.8, 15.4, 8.6, -20, 13);

export const shots: Shot[] = stops.map((s) => (s.kind === "intro" ? intro : s.kind === "chapter" ? chapters[s.milestone] : s.kind === "end" ? end : (steps[s.step] ?? chapters[s.milestone])));
