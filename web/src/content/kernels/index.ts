import { addRmsnorm } from "./add-rmsnorm";
import { attentionV2 } from "./attention-v2";
import { chunkedPrefill } from "./chunked-prefill";
import { cudaGraphs } from "./cuda-graphs";
import { flashPrefill } from "./flash-prefill";
import { foundations } from "./foundations";
import { gemm } from "./gemm";
import { groupedAttention } from "./grouped-attention";
import { memoryBudget } from "./memory-budget";
import { oneToken } from "./one-token";
import { pagedAttention } from "./paged-attention";
import { pagedKv } from "./paged-kv";
import { prefixCaching } from "./prefix-caching";
import { quantization } from "./quantization";
import { rope } from "./rope";
import { sampling } from "./sampling";
import { serving } from "./serving";
import { speculativeDecoding } from "./speculative-decoding";
import { splitAttention } from "./split-attention";
import { swiglu } from "./swiglu";
import { tensorParallelism } from "./tensor-parallelism";
import { whereTheTimeWent } from "./where-the-time-went";
import { deadEnds } from "../dead-ends";
import { beyondTitle, bookOrder, chapterNumber } from "../book-order";
import type { KernelStory } from "./types";

const stories = [oneToken, foundations, pagedAttention, addRmsnorm, rope, swiglu, gemm, cudaGraphs, pagedKv, splitAttention, groupedAttention, attentionV2, sampling, chunkedPrefill, prefixCaching, flashPrefill, memoryBudget, serving, speculativeDecoding, tensorParallelism, whereTheTimeWent, quantization];

if (stories.length !== bookOrder.length || stories.some((k) => !bookOrder.includes(k.slug))) throw new Error("content/kernels: every story needs a place in bookOrder (content/book-order.ts)");

export const kernelStories: KernelStory[] = [...stories].sort((a, b) => bookOrder.indexOf(a.slug) - bookOrder.indexOf(b.slug)).map((k) => ({ ...k, index: chapterNumber(k.slug) }));

export function kernelStory(slug: string): KernelStory | undefined {
  return kernelStories.find((k) => k.slug === slug);
}

export type KernelCard = { slug: string; index: number; title: string; short: string; dates: string; ready: boolean };

export const kernelCards: KernelCard[] = kernelStories.map((k) => {
  const first = k.timeline[0]?.date;
  const last = k.timeline[k.timeline.length - 1]?.date;
  return { slug: k.slug, index: k.index, title: k.title, short: k.short, dates: first === last ? (first ?? "") : `${first} – ${last}`, ready: true };
}).concat({ slug: "beyond", index: kernelStories.length + 1, title: beyondTitle, short: "What the engine leaves out, in bytes per token: quantization, a draft model that pays for speculative decoding, prefix caching past whole blocks and multiple GPUs.", dates: "", ready: true }, {
  slug: "dead-ends",
  index: kernelStories.length + 2,
  title: "what didn't work",
  short: "Slower drafts, a broken bit, rules with a cliff and a profile read wrong, each with what was kept.",
  dates: `${deadEnds[0].date} – ${deadEnds[deadEnds.length - 1].date}`,
  ready: true,
});

export type LayerOp = { op: string; label: string; slug: string; note?: string };

export const layerOps: LayerOp[] = [
  { op: "add2_norm1", label: "add + RMSNorm", slug: "add-rmsnorm", note: "from the previous MLP" },
  { op: "qkv", label: "QKV projection", slug: "gemm" },
  { op: "rope", label: "RoPE", slug: "rope" },
  { op: "write_kv", label: "write_kv", slug: "paged-kv" },
  { op: "attention", label: "paged attention", slug: "paged-attention" },
  { op: "o_proj", label: "output projection", slug: "gemm" },
  { op: "add1_norm2", label: "add + RMSNorm", slug: "add-rmsnorm", note: "after attention" },
  { op: "gate_up", label: "gate/up projection", slug: "gemm" },
  { op: "swiglu", label: "SwiGLU", slug: "swiglu" },
  { op: "down", label: "down projection", slug: "gemm" },
];
