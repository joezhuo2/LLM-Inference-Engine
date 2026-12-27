import { milestones } from "@/content/build-log";

export const entries = milestones.flatMap((m) => m.entries);

const at = (branch: string) => {
  const i = entries.findIndex((e) => e.branch === branch);
  if (i < 0) throw new Error(`engine: no step "${branch}" in the build log`);
  return i;
};

export const S = {
  store: at("exercises"),
  sum: at("practice/reduction"),
  model: at("practice/tinyllama"),
  frame: at("build/m1-scaffolding"),
  gemm: at("kernel/cublas-gemm"),
  load: at("loader/safetensors-parser"),
  check: at("tools/checksum"),
  cutter: at("tokenizer/sentencepiece"),
  kernels: at("kernel/naive-oracles"),
  print: at("model/forward"),
  dial: at("sampling/temperature"),
  pool: at("kv/block-manager"),
  table: at("kernel/paged-attention-impl"),
  tickets: at("sched/scheduler-impl"),
  shaft: at("model/paged-runner"),
  baseline: at("tools/baselines"),
  recorder: at("tools/profiling"),
  fused: at("runtime/wire-fast-kernels"),
  chains: at("runtime/cuda-graphs-impl"),
  online: at("kernel/paged-attention-v2-impl"),
  jaw: at("kernel/add-rmsnorm-tune"),
  split: at("runtime/graphs-split-attention"),
  llama: at("tools/llamacpp-baseline"),
  roof: at("tools/roofline"),
  roll: at("bench/chat-prompts"),
  gate: at("bench/chunked-prefill"),
  ladder: at("runtime/graph-steps-default"),
  sweep: at("runtime/graph-buckets-wiring"),
  embed: at("kernel/embedding-lookup"),
  tiles: at("runtime/flash-prefill-wiring"),
  guess: at("sched/speculative-wire"),
  shard: at("loader/tensor-parallel-wire"),
  ranks: at("runtime/tensor-parallel-forward"),
  prefix: at("kv/prefix-cache-impl"),
  servers: at("bench/compare-vllm-sglang"),
  bolted: at("sched/chunked-default"),
  qwen: at("model/qwen2.5"),
  coins: at("bench/business-metrics"),
  soak: at("server/hardening"),
  grouped: at("kernels/paged-attention-grouped"),
  crates: at("loader/gguf"),
  experts: at("model/olmoe"),
  cache: at("bench/llamacpp-v41"),
  layers: at("tests/llamacpp-layers"),
  fp8: at("kernels/fp8-kv-cache"),
  light: at("kernels/fp8-weights"),
} as const;

export const FINAL = entries.length;

export type Stop = { kind: "intro" | "chapter" | "step" | "end"; milestone: number; step: number; build: number };

export const stops: Stop[] = [
  { kind: "intro", milestone: 0, step: 0, build: FINAL },
  ...milestones.flatMap((m, k): Stop[] => {
    const first = entries.indexOf(m.entries[0]);
    return [{ kind: "chapter", milestone: k, step: first, build: first - 1 }, ...m.entries.map((_, i): Stop => ({ kind: "step", milestone: k, step: first + i, build: first + i }))];
  }),
  { kind: "end", milestone: milestones.length - 1, step: entries.length - 1, build: FINAL },
];

export const stopOfStep = (step: number) => stops.findIndex((s) => s.kind === "step" && s.step === step);
export const stopOfChapter = (milestone: number) => stops.findIndex((s) => s.kind === "chapter" && s.milestone === milestone);
