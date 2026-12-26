export type GpuTimes = Record<string, number[]>;

export type Profile = { steps: number; us: GpuTimes };

export type LayerTimes = {
  format: string;
  version: number;
  meta: { commit: string; tool: string; date: string; gpu: string; model: string; max_batch: number; num_requests: number; request_rate: number; graphs: boolean };
  decode: Record<string, Profile>;
  prefill: Profile;
};

export type Part = { op: string; layer: number | null };

export type Span = Part & { from: number; to: number };

export type Deck = { lanes: string[]; layers: number; cells: Map<string, number>; first: [string, number][]; last: [string, number][]; spans: Span[]; total: number; peak: number; warmest: number };

const before = ["embedding", "norm1"];
const after = ["final_norm", "lm_head"];
const order = ["qkv", "qk_norm", "rope", "write_kv", "attention", "o_proj", "add1_norm2", "gate_up", "swiglu", "experts", "down", "add2_norm1"];

export const cellKey = (op: string, layer: number) => `${op}:${layer}`;

export const parts: Record<string, { name: string; does: string }> = {
  embedding: { name: "embedding", does: "Looks up the vector of every token in the batch." },
  norm1: { name: "first norm", does: "RMSNorm before the first layer. Every later layer gets it from the add at the end of the layer before." },
  qkv: { name: "QKV", does: "One matrix product makes the query, key and value of every row." },
  qk_norm: { name: "QK norm", does: "Normalizes the queries and keys." },
  rope: { name: "RoPE", does: "Rotates queries and keys by their position." },
  write_kv: { name: "write KV", does: "Writes the new keys and values into the block each request holds." },
  attention: { name: "attention", does: "Every row reads the keys and values of its own KV blocks." },
  o_proj: { name: "output", does: "The matrix product after attention." },
  add1_norm2: { name: "add + norm", does: "Adds attention's result to the row and normalizes it for the MLP." },
  gate_up: { name: "gate + up", does: "One matrix product makes both inputs of the MLP." },
  swiglu: { name: "SwiGLU", does: "Multiplies the two halves through the activation." },
  experts: { name: "experts", does: "Routes every token to its experts and runs them." },
  down: { name: "down", does: "The matrix product back to the model's width." },
  add2_norm1: { name: "add + norm", does: "Adds the MLP's result to the row and normalizes it for the next layer." },
  final_norm: { name: "last norm", does: "RMSNorm after the last layer." },
  lm_head: { name: "LM head", does: "Scores every word of the vocabulary for each row." },
};

export const partOf = (op: string) => parts[op] ?? { name: op, does: "" };

function median(values: number[]): number {
  return [...values].sort((a, b) => a - b)[values.length >> 1] ?? 0;
}

function layerOps(us: GpuTimes, layers: number): GpuTimes {
  const out: GpuTimes = {};
  for (const [op, values] of Object.entries(us)) {
    if (before.includes(op) || after.includes(op) || op === "add2") continue;
    out[op] = values;
  }
  if (us.add2 && out.add2_norm1?.length === layers - 1) out.add2_norm1 = [...out.add2_norm1, us.add2[0]];
  return out;
}

export function deckOf(us: GpuTimes): Deck {
  const layers = us.qkv?.length ?? 0;
  const ops = layerOps(us, layers);
  const lanes = Object.keys(ops).sort((a, b) => order.indexOf(a) - order.indexOf(b));
  const ends = (names: string[]) => names.filter((op) => us[op]).map((op): [string, number] => [op, us[op][0]]);
  const first = ends(before);
  const last = ends(after);
  const cells = new Map<string, number>();
  const spans: Span[] = [];
  let at = 0;
  const add = (op: string, layer: number | null, v: number) => {
    spans.push({ op, layer, from: at, to: at + v });
    at += v;
  };
  first.forEach(([op, v]) => add(op, null, v));
  for (let layer = 0; layer < layers; layer++) {
    for (const op of lanes) {
      const v = ops[op][layer];
      if (v === undefined) continue;
      cells.set(cellKey(op, layer), v);
      add(op, layer, v);
    }
  }
  last.forEach(([op, v]) => add(op, null, v));
  const total = at || 1;
  spans.forEach((s) => {
    s.from /= total;
    s.to /= total;
  });
  const warmest = Math.max(0, ...lanes.map((op) => median(ops[op])));
  return { lanes, layers, cells, first, last, spans, total: at, peak: Math.max(warmest, ...last.map(([, v]) => v)), warmest };
}

export function spanAt(deck: Deck, progress: number): number {
  let lo = 0;
  let hi = deck.spans.length - 1;
  while (lo < hi) {
    const mid = (lo + hi) >> 1;
    if (deck.spans[mid].to <= progress) lo = mid + 1;
    else hi = mid;
  }
  return deck.spans.length ? lo : -1;
}

export function laneTotal(deck: Deck, op: string): number {
  const end = [...deck.first, ...deck.last].find(([name]) => name === op);
  if (end) return end[1];
  let sum = 0;
  for (let layer = 0; layer < deck.layers; layer++) sum += deck.cells.get(cellKey(op, layer)) ?? 0;
  return sum;
}

export function nearestRows(times: LayerTimes, rows: number): number {
  let best = 0;
  for (const key of Object.keys(times.decode)) {
    const k = Number(key);
    if (!best || Math.abs(k - rows) < Math.abs(best - rows)) best = k;
  }
  return best;
}

export function profileFor(times: LayerTimes, kind: "prefill" | "decode", rows: number): { profile: Profile; rows: number | null } {
  if (kind === "prefill" && times.prefill.steps > 0) return { profile: times.prefill, rows: null };
  const k = nearestRows(times, rows);
  return { profile: times.decode[k], rows: k };
}
