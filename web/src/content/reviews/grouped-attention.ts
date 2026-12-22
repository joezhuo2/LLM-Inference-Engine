import { counters, gpuSlots, groupedShape, loopUs, nsightRanges, skewRow, stepAt } from "@/content/kernels/grouped-attention";
import { about } from "@/lib/round";
import type { ChapterReview } from "./types";

const { heads, kvHeads, group, ratio } = groupedShape;
const { slots } = gpuSlots;
const v2 = counters("64", "2,048", "v2");
const grouped = counters("64", "2,048", "grouped");
const narrow = counters("16", "2,048", "grouped");
const narrowV2 = counters("16", "2,048", "v2");
const skewed = skewRow(16, 2048, 64);
const step64 = stepAt("64");
const fmt = (n: number) => n.toLocaleString("en-US");

export const review: ChapterReview = {
  lesson: "When several workers read the same data, let one read it and share it.",
  why: "It shows that a kernel can waste work without wasting DRAM traffic, because the L2 cache hides repeated reads but not the loads and conversions behind them, and that fewer, bigger blocks pay only when there are enough of them to fill the GPU.",
  takeaways: [
    `TinyLlama's ${heads} query heads share ${kvHeads} heads of keys and values. One block per query head makes ${group} blocks read the same keys and values: L2 catches most of the repeats (${about(v2.l2)}% of v2's sectors are hits), but every block still issues every load and converts every value.`,
    `One block per KV head copies each tile of keys and values into shared memory once, and ${group} warps, one per query head, score their queries against that copy with the softmax state in registers. It executes ${Math.round(nsightRanges.fewerInstructionsPct.low)}% to ${Math.round(nsightRanges.fewerInstructionsPct.high)}% fewer instructions and, at ${step64.batch} rows, takes ${(step64.v2Us / step64.groupedUs).toFixed(1)} times less attention time per decode step.`,
    `The grid is ${group} times smaller, so it fills the GPU only with many rows, and one long row sets the time of the whole launch. The runner uses it only when the decode contexts add up to at least ${ratio} times the longest; otherwise v2 and the split kernel stay.`,
  ],
  questions: [
    {
      question: `16 rows at 2,048 tokens. v2 launches ${narrowV2.blocks} blocks, the grouped kernel ${narrow.blocks}. The GPU holds ${slots} at once. Is the grouped kernel slower because it fills less of the GPU?`,
      answer: "No, it is still faster, but it leaves room unused.",
      why: `It runs ${narrow.blocks} blocks, ${narrow.waves} of a wave, with ${about(narrow.warps)}% of warp slots busy, and still takes ${loopUs("16", "2,048", "grouped").toFixed(1)} µs against ${loopUs("16", "2,048", "v2").toFixed(1)} for v2 in the bench loop, because each block does the work of ${group} of v2's. The empty slots are the gain it leaves on the table below about ${Math.ceil(slots / kvHeads)} rows.`,
    },
    {
      question: `One row of ${fmt(skewed.longest)} tokens and ${skewed.rows - 1} rows of ${skewed.others}. The contexts add up to ${skewed.sumOverLongest} times the longest. Which kernel does the runner pick, and why?`,
      answer: "v2, because the sum is under the threshold.",
      why: `A grouped block walks its own row, so ${kvHeads} blocks do all the work of the long row while the others finish early: ${skewed.grouped.toFixed(1)} µs, against ${skewed.v2.toFixed(1)} for v2, whose ${heads} blocks for that row spread over the SMs. The sum against ${ratio} times the longest is how the rule spots such a batch.`,
    },
    {
      recall: "attention-v2",
      question: "Each warp of the grouped kernel keeps a running maximum and sum for its own query head. What happens to its accumulated values when a new key's score is larger than the maximum so far?",
      answer: "They are scaled by exp(old maximum − new maximum) before the new key's weighted value is added.",
      why: `It is the online softmax of attention v2, kept in registers per warp instead of in shared memory per block. Rescaling keeps every weight measured against the current maximum, so the sum never overflows and no array of scores is needed. At ${grouped.rows} rows the kernel still runs two exponentials per key in every lane, which is part of why it is bound by instructions, not memory.`,
    },
  ],
};
