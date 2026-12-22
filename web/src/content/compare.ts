import compareJson from "@/data/compare.json";
import type { Provenance, Series, Tone } from "./results";

type Cell = { median: number; min: number; max: number; runs: number } | null;
type BySystem<T> = Record<string, T>;
export type CompareSummary = {
  environment: { date: string; commit: string; gpu: string; vllm: string; sglang: string; power_scheme: string; runs: number };
  systems: string[];
  slo: { ttft_ms: number; tpot_ms: number; target_attainment: number };
  t1: BySystem<Record<string, { output_throughput: Cell; tpot_s_p50: Cell }>>;
  t2: BySystem<Record<string, Record<"output_throughput" | "ttft_s_p50" | "ttft_s_p99" | "tpot_s_p50" | "tpot_s_p99" | "goodput", Cell>>>;
  t3: BySystem<Cell>;
  t4: BySystem<Record<"default" | "nocache", { ttft_s_p50: Cell }>>;
  t5: BySystem<Record<"long_ttft_s" | "gap_s_p99" | "gap_s_max", Cell>>;
  t6: BySystem<Record<"kv_tokens" | "peak_running" | "preemptions" | "footprint_mib", Cell>>;
  t7: BySystem<Record<"ready_s" | "load_s" | "graphs_s", Cell>>;
  t8: BySystem<Record<string, Record<"attainment" | "attainment_loose" | "output_throughput" | "tpot_s_p50", Cell>>>;
  business: BySystem<{ rate: string; output_throughput: Cell; usd_per_mtok: number } | null>;
  price: { gpu_hour_usd: number; kwh_usd: number };
  prefill: Record<"whole" | "chunked", {
    t1: Record<string, { output_throughput: Cell }>;
    t2: Record<string, Record<"ttft_s_p50" | "ttft_s_p99" | "tpot_s_p50" | "tpot_s_p99", Cell>>;
    t3: Cell;
    t5: Record<"long_ttft_s" | "gap_s_p99" | "gap_s_max", Cell>;
  }>;
};

export const compare = (Object.keys(compareJson).length ? compareJson : null) as unknown as CompareSummary | null;

const look: Record<string, { label: string; tone: Tone; dash?: string }> = {
  engine: { label: "engine", tone: "accent" },
  vllm: { label: "vLLM", tone: "baseline", dash: "6 4" },
  sglang: { label: "SGLang", tone: "baseline", dash: "2 4" },
};

export const cell = (c: Cell | undefined, scale = 1) => (c ? c.median * scale : undefined);

export function compareSeries(at: (system: string) => (number | undefined)[], notes?: (system: string) => (string | undefined)[]): Series[] {
  return (compare?.systems ?? []).map((id) => ({ id, ...(look[id] ?? { label: id, tone: "series-3" as Tone }), values: at(id), notes: notes?.(id) }));
}

export function compareValue(series: Series[], id: string, i: number): number {
  const v = series.find((s) => s.id === id)?.values[i];
  if (v === undefined) throw new Error(`no ${id} comparison value at ${i}`);
  return v;
}

export function prefillMs(mode: "whole" | "chunked", at: (p: CompareSummary["prefill"]["whole"]) => Cell | undefined): number {
  const v = compare && cell(at(compare.prefill[mode]), 1e3);
  if (!v) throw new Error(`results/compare/summary.json: no ${mode} prefill value`);
  return v;
}

export function insideTarget(system: string) {
  const b = compare?.business[system];
  const tokens = cell(b?.output_throughput);
  if (!b || !tokens) throw new Error(`results/compare/summary.json: ${system} has no rate inside the target`);
  return { rate: Number(b.rate), tokens, usd: b.usd_per_mtok };
}

export const concurrency = ["1", "4", "16", "64"];
export const compareRates = compare ? Object.keys(compare.t2[compare.systems[0]]) : [];

export const compareRun: Provenance | null = compare && {
  gpu: compare.environment.gpu.split(",")[0].replace(/^NVIDIA GeForce /, ""),
  commit: compare.environment.commit,
  date: compare.environment.date.slice(0, 10),
  source: "results/compare/summary.json, docs/comparison.md",
  command: "scripts/compare.py run && scripts/compare.py report",
};
