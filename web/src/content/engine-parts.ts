import { bucketScene, costScene, expertsScene, fp8Scene, fp8WeightScene, groupedScene, layersScene, lookup, mappedScene, milestones, rankScene, soakScene, streamedScene, sweepScene, tilesScene } from "@/content/build-log";
import { flashShape } from "@/content/kernels/flash-prefill";
import { gemmOps, roofline } from "@/content/kernels/gemm";
import { spec, specFmt } from "@/content/kernels/speculative-decoding";
import { rankShare, shardedForward, tpShape } from "@/content/kernels/tensor-parallelism";
import { ceilings, modelShape } from "@/lib/data";

export type PartNote = { at: string; name: string; text: string };
export type EnginePart = { name: string; text: string; caveat?: string; notes: PartNote[] };

const count = (n: number) => n.toLocaleString("en-US");
const shape = modelShape();
const { gbs, tflops } = ceilings();
const pctRange = (rows: string) => {
  const pcts = gemmOps.map((op) => roofline(op, rows, "% of roof"));
  return `${Math.min(...pcts)} to ${Math.max(...pcts)}%`;
};
const [coarse, fine] = bucketScene.ladders;
const points = sweepScene.points;
const kneeAt = points.findIndex((p) => p.batch === sweepScene.knee);
const afterKnee = sweepScene.gains.slice(kneeAt + 1).map((g) => `${g < 1 ? "" : "+"}${((g - 1) * 100).toFixed(0)}%`);
const profiled = points.filter((p) => p.share !== undefined);
const miss = spec.missStep;
const half = rankShare(2);
const ranks = shardedForward();

export const engineParts: Record<string, EnginePart> = {
  exercises: {
    name: "the store and its bus",
    text: "The empty frame is the store, the GPU's global memory. Test slugs run from it over the bus to the bare die, and the dial shows how many bytes a second get across.",
    notes: [
      { at: "store", name: "store", text: "Global VRAM. The weights and the KV cache will live here, so every kernel has to fetch from it." },
      { at: "gauge", name: "dial", text: "Streams from global VRAM into the SMs, the GPU's processors, at the measured read speed: the most any later kernel can get." },
    ],
  },
  "practice/reduction": {
    name: "three adding racks",
    text: "The same row of beads is added three ways. On the first rack every bead waits for one slot, on the second they meet in a tree, on the third neighbours pass their sums along by hand.",
    caveat: "The speeds are illustrative, not measured.",
    notes: [
      { at: "rack0", name: "global atomics", text: "Every thread adds into one global counter, so they queue. Last to finish." },
      { at: "rack1", name: "shared memory", text: "A tree inside each block, then one atomic per block." },
      { at: "rack2", name: "warp shuffles", text: "Lanes pass registers directly and need no shared memory. First to finish." },
    ],
  },
  "practice/tinyllama": {
    name: "a paper model of the engine",
    text: "Before any metal is cut there is a model on a stand: slow, small and right. Every part that follows is held against it.",
    notes: [{ at: "model", name: "paper model", text: "The PyTorch version. It has the same layers and gives the answers the engine has to reproduce." }],
  },
  "build/m1-scaffolding": {
    name: "the bed and the frame",
    text: "A bed plate, four posts and a top beam. Nothing turns yet, but every later part is bolted to these.",
    notes: [{ at: "bed", name: "bed", text: "Tensor, DType and the buffers: the types everything else stands on." }],
  },
  "kernel/cublas-gemm": {
    name: "the press",
    text: "Tiles of A and B go into the tensor cores and come out as a tile of C. The sheets are turned before they go in, never copied.",
    notes: [
      { at: "press", name: "tensor cores", text: "The units that multiply small BF16 matrices. One tile of A and one of B go in, one tile of C comes out." },
      { at: "sheet", name: "turned sheet", text: "cuBLAS is column-major, so the engine asks for Cᵀ = Bᵀ · Aᵀ: the same row-major memory, read in place, nothing copied." },
    ],
  },
  "loader/safetensors-parser": {
    name: "the weight plates",
    text: "Two lifts carry the plates from the disk crate into the store. While one is being filled the other is unloading, so neither the disk nor the GPU waits.",
    notes: [
      { at: "crate", name: "disk", text: "The safetensors file on the host. It is memory-mapped, and its JSON header says where every tensor starts." },
      { at: "lifts", name: "two lifts", text: "The two pinned buffers. Reading the next chunk overlaps copying the last one over PCIe." },
      { at: "plates", name: "plates", text: "One plate per tensor, in global VRAM." },
    ],
  },
  "tools/checksum": {
    name: "the checking bar",
    text: "A bar runs along the shelves and tests every plate. A plate that matches PyTorch's checksum gets a blue seal.",
    notes: [{ at: "bar", name: "checking bar", text: "The checksum is computed on the device, over the bytes that arrived, and compared with the one PyTorch computed." }],
  },
  "tokenizer/sentencepiece": {
    name: "the cutter",
    text: "The prompt comes in as a strip of paper, already wrapped in TinyLlama's chat template. The cutter makes SentencePiece pieces of it, and each piece becomes an integer id.",
    caveat: "The words on the strip are an example.",
    notes: [
      { at: "strip", name: "strip", text: "“What is the capital of France?” between the marks <|user|>, </s> and <|assistant|>." },
      { at: "cutter", name: "cutter", text: "Cuts text into pieces; ▁ marks the start of a word. Each id then picks one row of the embedding table." },
    ],
  },
  "kernel/naive-oracles": {
    name: "six plain cartridges and the first column",
    text: `One cartridge for each operation goes into the rack. The ${shape.layers} loose wheels go onto a shaft, one for each layer of the model.`,
    notes: [
      { at: "rack", name: "kernel rack", text: "Embedding, RMSNorm, RoPE, attention, SwiGLU and residual add. Plain on purpose: they are the reference for every faster one." },
      { at: "column", name: "column", text: `${shape.layers} wheels, one per layer. A token passes all of them on its way to the printer.` },
    ],
  },
  "model/forward": {
    name: "the printer",
    text: "A turn runs down the column, wheel after wheel, and one word falls onto the paper. Then the word goes back in and the next turn starts, until the reply is complete.",
    caveat: "The sentence is an example.",
    notes: [
      { at: "printer", name: "printer", text: "Greedy decoding: of all next tokens the one with the highest probability is printed, every time." },
      { at: "column", name: "one turn", text: "One decode step: the whole forward pass, for one token." },
    ],
  },
  "sampling/temperature": {
    name: "the dial with a key",
    text: "Temperature reshapes the scores, a little noise is added to each, and the largest sum is printed. The key is the seed: the same key makes the same choices again.",
    caveat: "The bars on the dial are illustrative, not measured.",
    notes: [
      { at: "dial", name: "dial", text: "Dividing the logits by a temperature under 1 pulls them apart; above 1 it levels them." },
      { at: "noise", name: "noise", text: "One Gumbel draw per token, added to its score. Taking the largest sum is the same as drawing from the softmax." },
      { at: "key", name: "key", text: "The seed for Philox. The same seed replays the run." },
    ],
  },
  "kv/block-manager": {
    name: "the drawers",
    text: "Under the weight plates the store gets one pool of equal drawers. The manager's arm opens a free one when a request needs it and takes it back when the request is done.",
    notes: [
      { at: "pool", name: "drawers", text: "KV blocks: each holds the keys and values of a fixed number of tokens." },
      { at: "arm", name: "block manager", text: "Keeps the list of free blocks. A request owns only the drawers its tokens fill." },
    ],
  },
  "kernel/paged-attention-impl": {
    name: "the block table",
    text: "A board with one rod for each drawer a request owns. The drawers lie anywhere in the pool; the rods say in which order to read them.",
    caveat: "Which drawers are taken is illustrative.",
    notes: [
      { at: "table", name: "block table", text: "write_kv_kernel looks up the table and writes each new key and value into the next free slot of the request's last block." },
      { at: "fresh", name: "new drawer", text: "When a block is full the request gets a fresh one from the pool and the table gets one more entry." },
    ],
  },
  "sched/scheduler-impl": {
    name: "the ticket rail and fifteen more columns",
    text: "Requests wait as tickets on the rail. As soon as a column is free the next ticket drops in, while its neighbours keep turning.",
    notes: [
      { at: "rail", name: "ticket rail", text: "The waiting queue. A ticket is admitted at the next step, not at the end of the batch." },
      { at: "batch", name: "columns", text: "One column is one row of the batch: one request. When the drawers run out, the newest request gives its drawers back and starts again later." },
    ],
  },
  "model/paged-runner": {
    name: "the drive shaft",
    text: "One shaft now drives the store, the rack, all columns and the printer. Sixteen strips come out side by side, word for word what each request gets when it runs alone.",
    notes: [{ at: "shaft", name: "drive shaft", text: "The paged runner: scheduler, block manager and kernels in one step." }],
  },
  "tools/baselines": {
    name: "the test bench",
    text: "Paper in front of the machine, as long as the measured tokens per second. The darker strips belong to the others or to a smaller batch.",
    notes: [{ at: "bench", name: "test bench", text: "The strips are to scale with the bars on the card." }],
  },
  "tools/profiling": {
    name: "the recorder",
    text: "A pen on a drum makes one mark for every kernel launch of a step. The gaps between the marks are time in which the GPU does nothing.",
    notes: [
      { at: "recorder", name: "recorder", text: "Nsight Systems: one mark per launch, one turn of the drum per decode step." },
      { at: "pipe", name: "return pipe", text: "The plain norm sends its row out to global VRAM and reads it back, twice. The pipe shows that detour." },
    ],
  },
  "runtime/wire-fast-kernels": {
    name: "fused cartridges",
    text: "The adder slides into the norm and the two become one blue cartridge; RoPE and SwiGLU are exchanged as well. The plain ones go to the shelf behind the rack, where they stay as the reference.",
    notes: [
      { at: "norm", name: "add + norm", text: "The row is read into one SM once. Its sum of squares stays in registers and shared memory instead of a trip through VRAM: read once, write once." },
      { at: "shelf", name: "shelf", text: "The naive oracles. A fast kernel replaces one only after a test has shown the same output." },
      { at: "recorder", name: "recorder", text: "Fewer launches, fewer marks." },
    ],
  },
  "runtime/cuda-graphs-impl": {
    name: "the card chains",
    text: "Every launch of a step is punched into a chain of cards. From now on one pull of the lever plays the whole chain. There is one chain for each batch size.",
    notes: [
      { at: "chains", name: "card chain", text: `A CUDA graph, captured for a fixed number of rows. The chains here are for ${coarse.sizes.join(", ")} rows.` },
      { at: "lever", name: "lever", text: "One launch from the CPU instead of hundreds. The gaps on the recorder close." },
    ],
  },
  "kernel/paged-attention-v2-impl": {
    name: "a new attention cartridge",
    text: "The old one had to lay out all scores on a long tray before it could add. The new one reads the drawers a chunk at a time and keeps only two numbers.",
    notes: [
      { at: "attention", name: "online softmax", text: "Warps keep a running maximum m and a running sum l in registers, and correct the sum whenever the maximum grows." },
      { at: "tray", name: "short tray", text: "Shared memory holds one chunk, never the whole context, so the context has no cap any more." },
    ],
  },
  "kernel/add-rmsnorm-tune": {
    name: "a wider jaw for the norm",
    text: "The norm cartridge now takes sixteen bytes in one bite and holds the row while it works. The return pipe is taken off.",
    notes: [{ at: "norm", name: "add + norm", text: "The row stays in registers between the sum of squares and the scaling." }],
  },
  "runtime/graphs-split-attention": {
    name: "four slices and a merging bar",
    text: "A long context is laid over several slices of the attention cartridge at once. Each adds up its part, and the bar merges the parts.",
    caveat: "Four slices are drawn; the number depends on the context.",
    notes: [
      { at: "slices", name: "slices", text: "Each is a thread block with its own running maximum and sum over its share of the keys." },
      { at: "merge", name: "merging bar", text: "Partial softmaxes can be merged because each carries its maximum with it." },
    ],
  },
  "tools/llamacpp-baseline": {
    name: "the test bench, again",
    text: "Three papers from the same workload on the same GPU, as long as their tokens per second.",
    notes: [{ at: "bench", name: "test bench", text: "The strips are to scale with the bars on the card." }],
  },
  "tools/roofline": {
    name: "the roof",
    text: "The two limits of the hardware as one bent bar over the machine: the slope is memory bandwidth, the level part is compute. A lamp hangs under it for every measured matrix product, and the closer to the bar the better.",
    notes: [
      { at: "slope", name: "bandwidth roof", text: `${gbs} GB/s. The batch-1 matrix-vector products sit at ${pctRange("1")} of it, so there is little left to win.` },
      { at: "level", name: "compute roof", text: `${tflops} TFLOP/s. The two meet at about ${Math.round((tflops * 1000) / gbs)} FLOP per byte; both scales are logarithmic.` },
      { at: "lamps", name: "lamps", text: `Measured points from the profiled decode step. At batch 16 the products reach ${pctRange("16")} of the roof above them.` },
    ],
  },
  "bench/chat-prompts": {
    name: "the music roll",
    text: "Every scheduler step is punched into a paper roll, one line for each request. The holes are the recorded run itself: where a line starts, that request got its first token.",
    notes: [{ at: "roll", name: "music roll", text: "24 chat requests, drawn from the trace file the rain at the top of the page is played from." }],
  },
  "bench/chunked-prefill": {
    name: "the gate",
    text: "A gate of fixed width in front of the columns. The blue tokens of running requests go through first; a long pink prompt is cut in chunks and takes the room that is left.",
    caveat: "An illustration of the mechanism, not a measurement.",
    notes: [
      { at: "gate", name: "token budget", text: "Before, the prompt went first and the decoders stood still until all of it was through." },
      { at: "prompt", name: "chunks", text: "The prompt needs more steps, but the running requests never stop." },
    ],
  },
  "runtime/graph-steps-default": {
    name: "chains between the chains",
    text: `A step plays the smallest chain that fits its rows, and turns the columns it does not need for nothing. With ${fine.steps} chains per power of two, ${bucketScene.rows} requests play the chain for ${fine.size} where they used to play the one for ${coarse.size}.`,
    notes: [
      { at: "chains", name: "chains", text: `At max batch ${bucketScene.maxBatch} there were ${coarse.sizes.length} (${coarse.sizes.join(", ")}) and now there are ${fine.sizes.length} (${fine.sizes.join(", ")}).` },
      { at: "padding", name: "pink columns", text: `Padded rows: computed and thrown away. ${coarse.size - bucketScene.rows} with the chain for ${coarse.size}, ${fine.size - bucketScene.rows} with the one for ${fine.size}: ${coarse.ms.toFixed(2)} against ${fine.ms.toFixed(2)} ms per token.` },
    ],
  },
  "runtime/graph-buckets-wiring": {
    name: "ranks of columns behind the first",
    text: `The mill grows to ${points[points.length - 1].batch} columns to see where it stops paying. Up to ${sweepScene.knee} the paper gets longer every time; the ranks past that go down again.`,
    notes: [
      { at: "ranks", name: "more columns", text: `${sweepScene.toKnee.toFixed(2)} times the tokens per second from ${points[0].batch} to ${sweepScene.knee}, then ${afterKnee.join(" and ")} per doubling.` },
      { at: "attention", name: "attention", text: `Its share of a step's GPU time keeps growing: ${profiled.map((p) => `${p.share}% at ${p.batch}`).join(", ")} (measured in eager profiles).` },
    ],
  },
  "kernel/embedding-lookup": {
    name: "a new embedding cartridge",
    text: `Each token id picks one row of a table, and the row is copied out. The blue cartridge copies ${lookup.bytesPerThread} bytes at a time. The needle on the output meter does not move.`,
    notes: [
      { at: "embed", name: "embedding", text: `${count(shape.vocab)} rows of ${count(shape.hidden)} values, one row for each token id.` },
      { at: "recorder", name: "output meter", text: `The step spends under ${lookup.underPct}% of its time in this cartridge, with the old one and with the new one.` },
    ],
  },
  "runtime/flash-prefill-wiring": {
    name: "the triangle of tiles",
    text: `A prompt's rows only look back, so its scores fill a triangle. A bar holds ${flashShape.tile} rows and the keys pass it ${flashShape.tile} at a time: ${count(tilesScene.tiled)} ms to the first token of a ${tilesScene.prompt}-token prompt, where one row at a time took ${count(tilesScene.paged)} (measured).`,
    notes: [
      { at: "tiles", name: "tiles", text: `One tile of ${flashShape.tile} × ${flashShape.tile} scores is computed, used and dropped. Keys that come after their query are masked: the pink corner. Eight by eight tiles are drawn, a ${8 * flashShape.tile}-token prompt.` },
      { at: "warpbar", name: "bar", text: `One warp. For each of its rows it keeps m, the largest score so far, l, the running sum, and the running weighted values. A thread block is ${flashShape.warps} warps, one head each.` },
      { at: "tiles", name: "where keys come from", text: "Keys that are already in the KV cache are read through the chunk's row of the block table, keys of this chunk straight from qkv, and past the tile's last row there are zeros." },
    ],
  },
  "sched/speculative-wire": {
    name: "the copying arm",
    text: `The last tokens appeared earlier in the text, so the arm copies the ${miss.draft.length} that followed them into idle columns as guesses. The model agrees with ${miss.kept}; the first wrong one and those after it are dropped, and the step writes ${miss.kept + 1} tokens.`,
    notes: [
      { at: "copyarm", name: "copying arm", text: `Looks for the last ${miss.ngram} tokens earlier in the context and copies what came next, at most ${spec.maxDraft} guesses a step.` },
      { at: "guesses", name: "guesses", text: `Pink until checked. This is step ${miss.index} of a run recorded ${spec.date}; on prompts that repeat a step yields ${specFmt(spec.best.tokensPerStep, 2)} tokens (measured).` },
    ],
  },
  "loader/tensor-parallel-wire": {
    name: "plates cut in two",
    text: `Each plate is cut and the halves go to two racks. The embedding and the LM head stay whole in both, so one rack holds ${rankScene.pct}% of the model and not half.`,
    notes: [
      { at: "ranks2", name: `rank 0 of ${rankScene.n}`, text: `The fused QKV weight is cut by rows and the output projection by columns, so each rank gets ${half.qHeads} of ${tpShape.heads} query heads.` },
      { at: "wholeplates", name: "whole plates", text: "Embedding, LM head and norms: every rank keeps all of them." },
    ],
  },
  "runtime/tensor-parallel-forward": {
    name: "the summing rail",
    text: "The two racks take turns on the one mill. Each leaves a partial result on the rail, and the rail adds them into the residual stream, once after attention and once after the MLP.",
    caveat: "The turns are not drawn to scale.",
    notes: [
      { at: "sumrail", name: "summing rail", text: `${tpShape.sums} sums in a token: 2 in each of ${tpShape.layers} layers.` },
      { at: "ranks2", name: "ranks", text: `A token took ${ranks.msPerToken[ranks.ranks.indexOf(2)].toFixed(2)} ms with 2 ranks in turn and ${ranks.wholeMsPerToken.toFixed(2)} ms whole (measured). With one GPU it cannot be faster.` },
    ],
  },
  "kv/prefix-cache-impl": {
    name: "a second table on the same drawers",
    text: "The second request starts with the first one's prompt, so its rods go to the same four drawers. Each of them counts two holders. Only its own last drawer is new.",
    caveat: "The drawer numbers are illustrative.",
    notes: [
      { at: "table2", name: "table of B", text: "B reads the shared keys through its own table and prefills only what follows them." },
      { at: "shared", name: "shared drawers", text: "Each counts the sequences that hold it. A drawer nobody holds can be reused, the oldest first." },
    ],
  },
  "bench/compare-vllm-sglang": {
    name: "the test bench against vLLM and SGLang",
    text: "Three papers with 64 requests in flight. This time the engine's is the shortest.",
    notes: [{ at: "bench", name: "test bench", text: `The strips are to scale. The sweep of November shows the same limit from the inside: past ${sweepScene.knee} columns the curve is flat, and attention's share keeps growing.` }],
  },
  "sched/chunked-default": {
    name: "the gate, bolted on",
    text: "The gate opens to 512 tokens and stays on for every step. Decode rows go first and prompts pass beside them in chunks, so a long prompt never stops the columns.",
    caveat: "An illustration of the mechanism, not a measurement.",
    notes: [{ at: "gate", name: "gate at 512", text: "Until now it was a flag. The prompt itself finishes a little later; everything else keeps moving." }],
  },
  "model/qwen2.5": {
    name: "a second set of plates and a finer scale",
    text: "Qwen's plates go into the same store. Its scores are too large for the coarse rack in the attention cartridge: neighbouring scores fall into the same tooth. The fine rack keeps them apart.",
    caveat: "The scores in the note are illustrative.",
    notes: [
      { at: "teeth", name: "coarse and fine teeth", text: "Around 3,000 a BF16 number can only change in steps of 16. The scores 3,001, 3,004 and 3,007 all become 3,008 and share the weight equally; in FP32 the largest takes almost all of it." },
      { at: "plates", name: "second model", text: "The same shelves, rack and drawers. The scheduler and the paged cache did not change." },
    ],
  },
  "bench/business-metrics": {
    name: "the coin meter",
    text: `Stacks of coins, as high as the price of a million tokens. The target: ${costScene.target}% of the requests get a first token in ${costScene.ttftMs} ms and then one every ${costScene.tpotMs} ms.`,
    notes: [
      { at: "coins", name: "coins", text: `One GPU hour at $${costScene.gpuHour} makes ${costScene.systems.map((s) => `${s.mtokPerHour.toFixed(1)} million tokens on ${s.own ? "the engine" : s.label}`).join(", ")}, at the highest rate each can hold (calculated from the measured tokens per second).` },
      { at: "rates", name: "rates", text: `The target holds up to ${costScene.systems.map((s) => `${s.best} requests per second on ${s.own ? "the engine" : s.label}`).join(", ")}. ${Math.max(...costScene.rates)} is the highest rate tried.` },
    ],
  },
  "server/hardening": {
    name: "the turnstile",
    text: `When a client walks away its strip is cut and the column goes to the next ticket. When ${soakScene.maxQueue} tickets wait, the turnstile closes and new ones are sent back.`,
    caveat: "The tickets show the idea; the counts are measured.",
    notes: [
      { at: "turnstile", name: "turnstile", text: `${count(soakScene.finished)} requests finished, ${count(soakScene.quit)} were left by the client, ${count(soakScene.rejected)} were told to come back (429), ${soakScene.failed} failed. There were ${soakScene.bursts.length} bursts of ${soakScene.burst}.` },
      { at: "pool", name: "memory", text: `Level for ${soakScene.length}: ${soakScene.rss.settled} MiB after ten minutes, ${soakScene.rss.last} at the end, and ${soakScene.blocksLeft} drawers left behind.` },
    ],
  },
  "kernels/paged-attention-grouped": {
    name: "one intake for four heads",
    text: `The attention cartridge used to have an intake for each of the ${groupedScene.groupSize} heads in a group, all reading the same drawer. The new one reads the drawer once and lets all ${groupedScene.groupSize} work from that copy.`,
    caveat: `One row and one of its ${groupedScene.kvHeads} key heads are drawn.`,
    notes: [
      { at: "attention", name: "grouped attention", text: `One block per row and key head copies a tile of ${groupedScene.tile} tokens into shared memory; ${groupedScene.groupSize} warps, one per query head, score from it.` },
      { at: "attention", name: "before", text: `${groupedScene.groupSize} blocks, ${groupedScene.groupSize} reads of the same tile: ${count(groupedScene.v2Us)} µs of a ${groupedScene.rows}-row step instead of ${count(groupedScene.groupedUs)}.` },
    ],
  },
  "loader/gguf": {
    name: "seven crates",
    text: `The crates behind the machine hold ${mappedScene.gb} GB. To the same scale, all of the GPU's memory is the small blue block in front of them. Opening them means reading ${mappedScene.files} labels; a page leaves its crate only when something touches it.`,
    caveat: "Which pages are touched is illustrative, and the crates are drawn equal although the files are not.",
    notes: [
      { at: "crates", name: "crates", text: "The files are mapped, not read: they have addresses in memory while the bytes stay on the disk." },
      { at: "vramblock", name: "GPU memory", text: `${mappedScene.vramGb.toFixed(1)} GB, drawn to the same scale as the crates together.` },
      { at: "crates", name: "labels", text: "The header of each file: the model's shape, its tokenizer and the list of tensors." },
    ],
  },
  "model/olmoe": {
    name: "the expert rack and three empty sockets",
    text: "Rows of tokens are sorted by expert, so that each expert runs one matrix product over all its tokens, and an expert nobody picked is skipped. The three sockets around the rack are still empty.",
    caveat: `Which experts are picked is illustrative; a token picks ${expertsScene.perToken} of ${expertsScene.experts}.`,
    notes: [
      { at: "experts", name: "experts", text: `${expertsScene.experts} small MLPs, one drawer front for each. The lit ones have work.` },
      { at: "sockets", name: "empty sockets", text: "Pick the experts, gather their tokens, add the results back: the three kernels still to be written by hand." },
    ],
  },
  "bench/llamacpp-v41": {
    name: "the expert cache",
    text: `llama.cpp shows what is possible. A layer has ${streamedScene.experts} experts and a token uses ${streamedScene.perToken}. A few are already in the small blue cache at the store; the others come from the crates first.`,
    caveat: "Which experts are used, and how many are in the cache, is illustrative.",
    notes: [
      { at: "cache", name: "cache on the GPU", text: `${count(streamedScene.cacheMib)} MiB. llama.cpp writes ${streamedScene.cached} tokens a second with it and ${streamedScene.without} without: one short run each, with the same settings but the cache.` },
      { at: "crates", name: "disk", text: `${streamedScene.readGib.toFixed(0)} GiB read for one ${streamedScene.replyTokens}-token answer.` },
    ],
  },
  "tests/llamacpp-layers": {
    name: "llama.cpp's column beside ours",
    text: `The same tokens go down both columns. After every wheel a link compares the two; it lights when they agree.`,
    caveat: "The links show the order of the checks, not measured differences.",
    notes: [
      { at: "reference", name: "links", text: `Largest difference allowed: ${layersScene.firstPct}% after the first layer and ${layersScene.pct}% after the others.` },
      { at: "tiny", name: "tiny model", text: `${layersScene.tinyKb} KB with random weights and the architecture of the ${layersScene.gb} GB model. The real weights are only on the laptop; this one is read by the checks on every change.` },
    ],
  },
  "kernels/fp8-kv-cache": {
    name: "a switch for half-size drawers",
    text: "The new switch on the store splits every drawer in two, and each half holds as many tokens as the whole one did. Keys and values are cut to one byte on their way in. After this step the switch is back at two bytes.",
    caveat: "Which drawers are taken is illustrative.",
    notes: [
      { at: "bytes", name: "switch", text: "--kv-dtype fp8. A number is divided by a fixed scale, one for all keys and one for all values, and rounded to the nearest of the few values a byte can hold." },
      { at: "pool", name: "half drawers", text: `With 16 requests the engine writes ${count(Math.round(fp8Scene.fp8))} tokens a second from them, and ${count(Math.round(fp8Scene.bf16))} from whole ones: every byte has to become a full number again before attention can use it.` },
    ],
  },
  "kernels/fp8-weights": {
    name: "half-size weight plates",
    text: "A blade passes along the store and halves every plate. The same weights now take one byte each instead of two, so there is half as much to carry over the bus for every word. After this step the plates are whole again.",
    notes: [
      { at: "blade", name: "blade", text: "--weight-dtype fp8. Every row of a weight matrix is divided by its own scale, so that its largest weight lands on the largest number a byte can hold, and rounded. This happens once, while the model loads." },
      { at: "light", name: "half plates", text: `One request alone waits ${fp8WeightScene.token.fp8.toFixed(1)} ms for its next token with them, and ${fp8WeightScene.token.bf16.toFixed(1)} with whole ones. 64 requests get ${count(Math.round(fp8WeightScene.many.fp8))} tokens a second, and ${count(Math.round(fp8WeightScene.many.bf16))} with whole ones: the tensor cores only take whole plates here, so the ordinary cores do the multiplying.` },
    ],
  },
};

const entries = milestones.flatMap((m) => m.entries);
export const partOf = (branch: string): EnginePart => {
  const part = engineParts[branch];
  if (!part) throw new Error(`engine-parts: no part for the step "${branch}"`);
  return part;
};
export const stepParts = entries.map((e) => partOf(e.branch));

export type Station = "prompt" | "queue" | "memory" | "kernels" | "layers" | "text" | "drive" | "bench";
export type TourPart = { step: number; note: number };
export type TourStop = { id: Station; name: string; text: string; lead: string; parts: TourPart[] };

const jobs: Record<string, [Station, string]> = {
  "exercises": ["memory", "The memory holds the model. This bus feeds everything that computes."],
  "practice/reduction": ["kernels", "Practice in adding up a row fast: every layer has to do it for every word."],
  "practice/tinyllama": ["bench", "The one to match: the engine has to write the same text as this model."],
  "build/m1-scaffolding": ["drive", "Holds every part between the prompt and the text."],
  "kernel/cublas-gemm": ["kernels", "Multiplies matrices, the heavy work behind each word."],
  "loader/safetensors-parser": ["memory", "Puts what the model has learned into memory. Every word is worked out from it."],
  "tools/checksum": ["memory", "A wrong plate would mean wrong words, so each one is checked."],
  "tokenizer/sentencepiece": ["prompt", "Here the prompt goes in: words become numbers the machine can work with."],
  "kernel/naive-oracles": ["layers", "The numbers go down this column, and the next word is worked out on the way."],
  "model/forward": ["text", "Here the text comes out, one word after the other."],
  "sampling/temperature": ["text", "Chooses which word is printed next."],
  "kv/block-manager": ["memory", "Keeps what was worked out for the words so far, so it is not done again."],
  "kernel/paged-attention-impl": ["memory", "Finds the words so far, wherever in the memory they lie."],
  "sched/scheduler-impl": ["queue", "Lets many prompts in: each waits here for a free column."],
  "model/paged-runner": ["drive", "Turns everything together: many prompts in, many texts out."],
  "tools/baselines": ["bench", "Measures how fast the text comes out."],
  "tools/profiling": ["bench", "Shows where the time for a word goes."],
  "runtime/wire-fast-kernels": ["kernels", "The same words, sooner: less fetching from memory for each one."],
  "runtime/cuda-graphs-impl": ["drive", "Starts all the work for the next word with one pull."],
  "kernel/paged-attention-v2-impl": ["kernels", "Looks back over the words so far, now in longer texts too."],
  "kernel/add-rmsnorm-tune": ["kernels", "The same words, sooner: a part that every layer uses gets quicker."],
  "runtime/graphs-split-attention": ["kernels", "Looks back over a long text in several places at once."],
  "tools/llamacpp-baseline": ["bench", "Measures how fast the text comes out, next to other engines."],
  "tools/roofline": ["bench", "Shows how close the work for a word is to the most this GPU can do."],
  "bench/chat-prompts": ["bench", "Records when each prompt gets its first word and its last."],
  "bench/chunked-prefill": ["queue", "Lets a long prompt in bit by bit, so the other texts keep coming."],
  "runtime/graph-steps-default": ["drive", "Turns fewer columns for nothing when only some have a prompt."],
  "runtime/graph-buckets-wiring": ["layers", "More prompts at once, each in a column of its own."],
  "kernel/embedding-lookup": ["kernels", "Turns each piece of the prompt into the values the layers work on."],
  "runtime/flash-prefill-wiring": ["kernels", "Reads a long prompt quicker, so its first word comes sooner."],
  "sched/speculative-wire": ["layers", "Guesses the next words ahead, so several can be printed at once."],
  "loader/tensor-parallel-wire": ["memory", "Shares one model between two memories."],
  "runtime/tensor-parallel-forward": ["memory", "Adds the work of the two halves together before the next word."],
  "kv/prefix-cache-impl": ["memory", "Prompts that begin alike share what is already worked out."],
  "bench/compare-vllm-sglang": ["bench", "Measures how fast the text comes out, next to two larger projects."],
  "sched/chunked-default": ["queue", "Long prompts now always come in bit by bit."],
  "model/qwen2.5": ["memory", "A second model: the same machine now writes its text too."],
  "bench/business-metrics": ["bench", "Says what the text costs."],
  "server/hardening": ["queue", "Keeps the texts coming when prompts pile up or someone leaves."],
  "kernels/paged-attention-grouped": ["kernels", "The same words, sooner: one trip to the memory serves a whole group of heads."],
  "loader/gguf": ["memory", "Opens a model far larger than the memory of the GPU."],
  "model/olmoe": ["kernels", "For models that use only a few of their parts for each word."],
  "bench/llamacpp-v41": ["memory", "Keeps some parts of a very large model close at hand."],
  "tests/llamacpp-layers": ["layers", "Checks each layer on the way to the word against another engine."],
  "kernels/fp8-kv-cache": ["memory", "Finds room for twice as many words so far, when asked to."],
  "kernels/fp8-weights": ["memory", "Halves what has to be read for every word, when asked to."],
};
export const stepJobs = entries.map((e) => {
  const job = jobs[e.branch];
  if (!job) throw new Error(`engine-parts: no job for the step "${e.branch}"`);
  return { station: job[0], text: job[1] };
});

const pick = (branch: string, name: string): TourPart => {
  const step = entries.findIndex((e) => e.branch === branch);
  const note = step < 0 ? -1 : stepParts[step].notes.findIndex((n) => n.name === name);
  if (note < 0) throw new Error(`engine-parts: no part "${name}" in the step "${branch}"`);
  return { step, note };
};

export const example = { prompt: "What is the capital of France?", reply: ["The", " capital", " of", " France", " is", " Paris", "."] };

export const tour: TourStop[] = [
  {
    id: "prompt",
    name: "the prompt goes in",
    text: "The cutter makes pieces of it, and each piece becomes a number.",
    lead: "cutter",
    parts: [pick("tokenizer/sentencepiece", "cutter")],
  },
  {
    id: "queue",
    name: "it waits for a column",
    text: "Prompts hang on the rail as tickets. When a column is free, the next one drops in.",
    lead: "rail",
    parts: [pick("sched/scheduler-impl", "ticket rail"), pick("sched/chunked-default", "gate at 512"), pick("server/hardening", "turnstile")],
  },
  {
    id: "memory",
    name: "the memory is read",
    text: "It holds what the model has learned, and what was worked out for the words so far.",
    lead: "store",
    parts: [pick("loader/safetensors-parser", "plates"), pick("kv/block-manager", "drawers"), pick("kernel/paged-attention-impl", "block table"), pick("kv/prefix-cache-impl", "shared drawers"), pick("kernels/fp8-kv-cache", "switch"), pick("exercises", "dial"), pick("loader/safetensors-parser", "disk"), pick("loader/safetensors-parser", "two lifts"), pick("runtime/tensor-parallel-forward", "summing rail")],
  },
  {
    id: "kernels",
    name: "the kernels compute",
    text: "Each cartridge does one operation on the numbers. A layer uses them one after the other.",
    lead: "rack",
    parts: [pick("kernel/embedding-lookup", "embedding"), pick("kernel/add-rmsnorm-tune", "add + norm"), pick("kernels/paged-attention-grouped", "grouped attention"), pick("model/qwen2.5", "coarse and fine teeth"), pick("kernel/cublas-gemm", "tensor cores"), pick("runtime/flash-prefill-wiring", "tiles")],
  },
  {
    id: "layers",
    name: `it passes ${shape.layers} layers`,
    text: "One wheel is one layer. What comes out at the end is a score for every possible next word.",
    lead: "batch",
    parts: [pick("sched/scheduler-impl", "columns"), pick("sched/speculative-wire", "copying arm"), pick("tests/llamacpp-layers", "links")],
  },
  {
    id: "text",
    name: "a word is printed",
    text: "One word is chosen and printed. Then it goes back in, and the next one is worked out.",
    lead: "printer",
    parts: [pick("model/forward", "printer"), pick("sampling/temperature", "dial")],
  },
  {
    id: "drive",
    name: "what turns it",
    text: "One shaft drives all of it, and the card chains tell it what to do.",
    lead: "shaft",
    parts: [pick("model/paged-runner", "drive shaft"), pick("runtime/cuda-graphs-impl", "card chain"), pick("runtime/cuda-graphs-impl", "lever")],
  },
  {
    id: "bench",
    name: "what checks and measures it",
    text: "Not on the way from prompt to text, but every other part was held against these.",
    lead: "recorder",
    parts: [pick("practice/tinyllama", "paper model"), pick("runtime/wire-fast-kernels", "shelf"), pick("tools/profiling", "recorder"), pick("tools/roofline", "lamps"), pick("bench/chat-prompts", "music roll"), pick("bench/business-metrics", "coins")],
  },
  {
    id: "bench",
    name: "what it is growing into",
    text: "Models larger than the GPU's memory. Still being built.",
    lead: "experts",
    parts: [pick("loader/gguf", "crates"), pick("loader/gguf", "GPU memory"), pick("model/olmoe", "experts"), pick("model/olmoe", "empty sockets"), pick("bench/llamacpp-v41", "cache on the GPU")],
  },
];
