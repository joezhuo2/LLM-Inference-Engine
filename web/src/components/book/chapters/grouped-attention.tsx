"use client";

import { chapterNumber } from "@/content/book-order";
import { createPortal } from "react-dom";
import { groupedAbout, groupedAboutCaption, groupedAboutSizes } from "@/components/kernels/grouped-attention/about";
import { GroupedPicker, groupedCaptions, groupedNumbers, groupedSteps } from "@/components/kernels/grouped-attention/story";
import type { Beat } from "../book-scene";
import { type ChapterDef, close, flat, type OverlayProps, overview, withLead } from "../chapter";
import { createGroupedAboutModel } from "./grouped-attention-about-model";
import { createGroupedModel } from "./grouped-attention-model";

const { heads, kvHeads, group, tile, warp, shuffles, slots, ratio, groupedNarrow, groupedWide, gemm64 } = groupedNumbers;

const beats: Beat[][] = [
  [
    overview(`v2: ${group} blocks read the same tile of keys and values`),
    close("Close up: one packet from DRAM, the rest from L2", [0.5, 0.03, -0.3], 0.95, 0.6, -22, 36),
    close("The readout: L2 hits from Nsight Compute", [0.5, 0.03, 0.04], 1.0, 0.5, 0, 46),
  ],
  [
    overview(`Grouped: one block, ${group} warps, one per query head`),
    close("Close up: the warps take turns on the shared tile", [0.5, 0.03, -0.18], 0.95, 0.55, 22, 32),
    close("The readout: blocks per row", [0.5, 0.03, 0.04], 1.0, 0.5, 0, 46),
  ],
  [
    overview(`One read of ${tile} tokens into shared memory`),
    close("Close up: the copy lands, then every warp reads it", [0.55, 0.03, -0.3], 0.85, 0.55, -20, 36),
    close("The readout: pieces of 16 bytes", [0.5, 0.03, 0.04], 1.0, 0.5, 0, 46),
  ],
  [
    overview("One key at a time, no array of scores"),
    close("Close up: the pink ruler is the running maximum", [0.37, 0.06, -0.36], 0.75, 0.5, -22, 30),
    close(`The lanes: ${warp} products, ${shuffles} shuffles`, [0.5, 0.02, -0.16], 0.95, 0.4, 0, 44),
    close("The readout: m and l after each key", [0.5, 0.03, 0.04], 1.0, 0.5, 0, 46),
  ],
  [
    overview("Four counters, two kernels"),
    close("Close up: L2 hits and instructions", [0.5, 0.03, -0.42], 0.95, 0.4, -18, 40),
    close("Close up: DRAM and the time", [0.5, 0.03, -0.16], 0.95, 0.4, 18, 40),
  ],
  [
    overview(`${slots} slots, ${groupedNarrow.blocks} or ${groupedWide.blocks} blocks`),
    close("Close up: blocks land in the SMs", [0.4, 0.04, -0.36], 0.95, 0.6, -24, 34),
    close("The rail and the readout: drag between the row counts", [0.5, 0.03, 0.12], 1.0, 0.55, 0, 46),
  ],
  [
    overview(`The rule: the sum of the contexts against ${ratio} times the longest`),
    close("Close up: equal rows pass the rule", [0.26, 0.04, -0.3], 0.6, 0.5, -20, 32),
    close("Close up: one long row fails it", [0.74, 0.04, -0.3], 0.6, 0.5, 20, 32),
  ],
  [
    overview("Attention per decode step, before and after"),
    close("Close up: the bars for each max batch", [0.5, 0.03, -0.3], 1.0, 0.55, -18, 38),
    close(`The share: GEMMs at ${gemm64}% of a wide step`, [0.5, 0.03, 0.12], 1.0, 0.45, 0, 46),
  ],
  [flat("Pick rows and a context")],
];

const instructions = [
  `Watch ${group} packets leave the same tile, one for each block.`,
  `Watch the ${group} warps of one block light up in turn.`,
  "Watch one packet fill the shared tray before any warp starts.",
  "Watch the pink ruler rise only when a key beats the running maximum.",
  "Compare each blue bar with the pink one below it.",
  "Drag the pink ball between the row counts and watch the second wave.",
  "Compare the blue column with the pink one in each batch.",
  "Watch the pink bars come in shorter at every max batch.",
];

const captions = groupedCaptions.map((c, i) =>
  groupedSteps[i].id === "counters" ? `${c}; each pair drawn to its larger value` : groupedSteps[i].id === "rule" ? `${c}; bars and columns drawn to scale` : groupedSteps[i].id === "softmax" ? `${c}; the lane pulse is a sketch` : c,
);

function GroupedOverlay({ kind, target, narrow }: OverlayProps) {
  return (
    <>
      {kind === "picker" &&
        target &&
        createPortal(
          <div className={narrow ? undefined : "h-[34rem]"}>
            <GroupedPicker />
          </div>,
          target,
        )}
    </>
  );
}

const chapter: ChapterDef = {
  slug: "grouped-attention",
  number: chapterNumber("grouped-attention"),
  title: "grouped attention",
  formula: "out[h] = softmax(q[h] · Kᵀ / √d) · V",
  steps: groupedSteps,
  captions,
  exhibits: [0, 0, 0, 1, 2, 3, 4, 5, null],
  overlays: [null, null, null, null, null, null, null, null, "picker"],
  instructions,
  beats,
  workbench: [],
  buildModel: (kit, fonts) => createGroupedModel(kit, fonts, groupedNumbers),
  Overlay: GroupedOverlay,
};

export const groupedAttentionChapter = withLead(chapter, {
  step: groupedAbout,
  caption: groupedAboutCaption,
  instruction: "Drag the pink ball from v2 to grouped and count the reads of each KV head.",
  beats: [
    overview(`${heads} query heads, ${kvHeads} KV heads, ${groupedAboutSizes.group} to one`),
    close("Close up: each group of query heads wired to its KV head", [0.5, 0.02, -0.38], 0.9, 0.36, -20, 40),
    close("From the side: the blocks that read the keys and values", [0.5, 0.03, -0.18], 0.9, 0.4, 24, 30),
    close("The rail: drag from v2 to grouped", [0.5, 0.02, 0.1], 0.9, 0.36, 0, 46),
  ],
  buildModel: createGroupedAboutModel,
});
