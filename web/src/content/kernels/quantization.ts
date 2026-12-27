import { ceilings, hardware, modelShape } from "@/lib/data";
import { published } from "../published";
import { budget } from "./memory-budget";
import { type KernelStory, measured } from "./types";

export const qFmt = (v: number, d = 0) => v.toLocaleString("en-US", { minimumFractionDigits: d, maximumFractionDigits: d });
export const qGb = (bytes: number, d = 2) => `${qFmt(bytes / 1e9, d)} GB`;
export const qMs = (ms: number, d = 2) => `${qFmt(ms, d)} ms`;

const shape = modelShape();
const peak = ceilings();
const hw = hardware();
const headDim = shape.hidden / shape.heads;
const fraction = budget.fractionPct / 100;

export const e4m3 = { sign: 1, exponent: 4, mantissa: 3, bias: 7, max: 448, minNormalExp: -6, minSubExp: -9, perPower: 8, topStep: 32 };
export const bf16Bits = { sign: 1, exponent: 8, mantissa: 7, perPower: 128 };
export const normalReach = e4m3.max * 2 ** -e4m3.minNormalExp;
export const zeroReach = e4m3.max * 2 ** (1 - e4m3.minSubExp);

export const widths = [
  { bits: 16, bytes: 2, name: "BF16", long: "BF16, 2 bytes a weight", tone: "ink" as const },
  { bits: 8, bytes: 1, name: "FP8 E4M3", long: "FP8 E4M3, 1 byte a weight", tone: "blue" as const },
  { bits: 4, bytes: 0.5, name: "4-bit", long: "4-bit, half a byte a weight", tone: "blue" as const },
];

export const matrices = [
  { id: "qkv", label: "QKV", rows: shape.hidden + 2 * shape.kv_heads * headDim, cols: shape.hidden, count: shape.layers },
  { id: "o_proj", label: "o_proj", rows: shape.hidden, cols: shape.hidden, count: shape.layers },
  { id: "gate_up", label: "gate/up", rows: 2 * shape.intermediate, cols: shape.hidden, count: shape.layers },
  { id: "down", label: "down", rows: shape.hidden, cols: shape.intermediate, count: shape.layers },
  { id: "lm_head", label: "LM head", rows: shape.vocab, cols: shape.hidden, count: 1 },
].map((m) => ({ ...m, weights: m.rows * m.cols * m.count }));

export const readWeights = matrices.reduce((s, m) => s + m.weights, 0);
export const floorMs = (bytes: number, gbs = peak.gbs) => (bytes / (gbs * 1e9)) * 1e3;
export const floors = widths.map((w) => ({ ...w, gb: (readWeights * w.bytes) / 1e9, ms: floorMs(readWeights * w.bytes) }));
export const [bf16Floor, fp8Floor, q4Floor] = floors;

export const ridge = (peak.tflops * 1e12) / (peak.gbs * 1e9);
export const rowsBig = budget.maxBatch;
export const intensity = (rows: number, bytes: number) => (2 * rows) / bytes;
export const mathUs = (rows: number) => ((2 * rows * readWeights) / (peak.tflops * 1e12)) * 1e6;
export const arithmetic = [1, rowsBig].flatMap((rows) => widths.map((w) => ({ rows, name: w.name, bytes: w.bytes, intensity: intensity(rows, w.bytes), pct: (intensity(rows, w.bytes) / ridge) * 100, readMs: floorMs(readWeights * w.bytes), mathUs: mathUs(rows) })));
export const mostIntensity = Math.max(...arithmetic.map((a) => a.intensity));
if (mostIntensity >= ridge) throw new Error("quantization: a width and batch now reach the ridge; rewrite the step that says the arithmetic is still free");

export const binade = Array.from({ length: e4m3.perPower }, (_, i) => ({ lo: 1 + i / e4m3.perPower, hi: 1 + (i + 1) / e4m3.perPower }));
export const fp8Error = 1 / (2 * e4m3.perPower);
export const bf16Error = 1 / (2 * bf16Bits.perPower);

const pow = (e: number) => (e >= 0 ? qFmt(2 ** e) : `2^${e}`);
export const ladder = [
  { label: "256 to 448", lo: 256, values: 7, step: `${e4m3.topStep}`, tone: "blue" as const },
  ...Array.from({ length: 8 - e4m3.minNormalExp }, (_, k) => {
    const e = 7 - k;
    return { label: `${pow(e)} to ${pow(e + 1)}`, lo: 2 ** e, values: e4m3.perPower, step: pow(e - 3), tone: "blue" as const };
  }),
  { label: `below 2^${e4m3.minNormalExp}`, lo: 0, values: 7, step: `2^${e4m3.minSubExp}`, tone: "ink" as const },
];

export const kvToken = { bf16: 2 * shape.layers * shape.kv_heads * headDim * 2, fp8: 2 * shape.layers * shape.kv_heads * headDim };
const tokensIn = (pool: number, perToken: number) => Math.max(0, Math.floor(pool / (perToken * budget.blockTokens)) - 1) * budget.blockTokens;
export const kvPool = { bytes: budget.pool, bf16: budget.poolTokens, fp8: tokensIn(budget.pool, kvToken.fp8), contextsBf16: budget.reservedFit, contextsFp8: Math.floor(tokensIn(budget.pool, kvToken.fp8) / budget.fullContext) };
if (tokensIn(budget.pool, kvToken.bf16) !== budget.poolTokens) throw new Error("quantization: the calculated BF16 pool no longer matches the engine's; check the reserved block in serving.ts");

const fp8Section = "fp8-kv-cache";
const weightSection = "fp8-weights";
const agreement = (model: string, cache: string) => ({
  match: measured(fp8Section, { model, cache }, "argmax match %", 0, "results"),
  error: measured(fp8Section, { model, cache }, "mean logit error", 0, "results"),
});
const weightAgreement = (model: string, weights: string) => ({
  match: measured(weightSection, { model, weights }, "argmax match %", 0, "results"),
  perplexity: measured(weightSection, { model, weights }, "perplexity", 0, "results"),
});
const gemmsAt = (rows: string) => ({ bf16: measured(weightSection, { rows }, "BF16 ms", 1, "results"), fp8: measured(weightSection, { rows }, "FP8 ms", 1, "results") });
const attentionAt = (rows: string, context: string) => {
  const us = (kernel: string) => measured(fp8Section, { rows, context }, kernel, 1, "results");
  return { v2: us("v2"), grouped: us("grouped"), fp8: us("FP8"), slower: us("FP8") / us("v2") };
};
const runIn = (section: string) => (run: string) => ({ bf16: measured(section, { run }, "BF16", 2, "results"), fp8: measured(section, { run }, "FP8", 2, "results") });
const runOf = runIn(fp8Section);
const weightRun = runIn(weightSection);
export const fp8Kv = {
  tiny: { bf16: agreement("TinyLlama 1.1B", "BF16"), fp8: agreement("TinyLlama 1.1B", "FP8") },
  qwen: { bf16: agreement("Qwen2.5-1.5B", "BF16"), fp8: agreement("Qwen2.5-1.5B", "FP8") },
  attention: attentionAt("16", "2,048"),
  blocks: runOf("KV blocks in the pool"),
  single: runOf("tokens/s, max batch 1"),
  many: runOf("tokens/s, max batch 64"),
  firstToken: runOf("ms to first token, 2,000-token prompt"),
};
if (fp8Kv.blocks.fp8 !== 2 * fp8Kv.blocks.bf16) throw new Error("quantization: the FP8 pool no longer holds exactly twice the blocks; rewrite the cache step");
export const fp8Weights = {
  tiny: { bf16: weightAgreement("TinyLlama 1.1B", "BF16"), fp8: weightAgreement("TinyLlama 1.1B", "FP8") },
  qwen: { bf16: weightAgreement("Qwen2.5-1.5B", "BF16"), fp8: weightAgreement("Qwen2.5-1.5B", "FP8") },
  gemms: { one: gemmsAt("1"), many: gemmsAt("64"), prompt: gemmsAt("512") },
  token: weightRun("ms per token, max batch 1"),
  many: weightRun("tokens/s, max batch 64"),
  firstToken: weightRun("ms to first token, 2,000-token prompt"),
};
if (fp8Weights.token.fp8 >= fp8Weights.token.bf16 || fp8Weights.many.fp8 >= fp8Weights.many.bf16) throw new Error("quantization: FP8 weights no longer win at batch 1 and lose at 64; rewrite the floor and arithmetic steps");

export type QModel = { id: string; name: string; params: number; read: number; layers: number; kvHeads: number; headDim: number; source: string };
export const qModels: QModel[] = [
  { id: "tiny", name: "TinyLlama", params: budget.params, read: readWeights, layers: shape.layers, kvHeads: shape.kv_heads, headDim, source: "TinyLlama config.json" },
  ...[published.llama3, published.llama2].map((m) => ({ id: m.model, name: m.model, params: m.params, read: m.params, layers: m.layers, kvHeads: m.kvHeads, headDim: m.headDim, source: m.source })),
];

export type QGpu = { id: string; name: string; memory: number; rest: number; gbs: number; source: string };
const h = published.h100;
export const qGpus: QGpu[] = [
  { id: "here", name: "this GPU", memory: budget.vram, rest: budget.rest, gbs: peak.gbs, source: `${hw.gpu}: VRAM from hardware.md, bandwidth measured in results.md` },
  { id: "h100", name: h.model, memory: h.memoryGB * 1e9, rest: 0, gbs: h.bandwidthTBs * 1e3, source: h.source },
];

export function qFit(model: QModel, gpu: QGpu, bits: number, kvBytes: 1 | 2) {
  const weights = (model.params * bits) / 8;
  const room = gpu.memory - gpu.rest;
  const pool = Math.max(0, (room - weights) * fraction);
  const perToken = 2 * model.layers * model.kvHeads * model.headDim * kvBytes;
  const tokens = weights > room ? 0 : tokensIn(pool, perToken);
  return { weights, room, fits: weights <= room, over: Math.max(0, weights - room), pool, perToken, tokens, contexts: Math.floor(tokens / budget.fullContext), floorMs: floorMs((model.read * bits) / 8, gpu.gbs) };
}

export const sandboxBits = [16, 8, 4];

export const quantization: KernelStory = {
  slug: "quantization",
  index: 20,
  book: true,
  about: true,
  title: "quantization",
  short: `The next lever after the floor: store each weight in fewer bytes, and a decoded token reads fewer of them. FP8 takes TinyLlama's batch-1 floor from ${qMs(bf16Floor.ms)} to ${qMs(fp8Floor.ms)}, and the measured token from ${qMs(fp8Weights.token.bf16)} to ${qMs(fp8Weights.token.fp8)}. The KV cache can be FP8 too.`,
  formula: "floor per token = weights read × bytes per weight ÷ bandwidth",
  headline: {
    value: qMs(fp8Weights.token.fp8),
    label: `per token after the first with FP8 weights and one request, where BF16 takes ${qMs(fp8Weights.token.bf16)} (measured)`,
  },
  sandbox: {
    title: "fit it yourself",
    intro: "Pick the bits per weight, the bytes per cached value, a model and a GPU. Every number is calculated from the model's shape, the GPU's memory and bandwidth, and the engine's rule of a 90% pool. Of these choices the engine runs TinyLlama in BF16 or FP8, with the cache in either width.",
  },
  sources: [
    { path: "src/kernels/gemm_fp8.cu", label: "gemm_fp8: the FP8 weight product" },
    { path: "src/kernels/fp8_kv.cu", label: "write_kv_fp8 and paged_attention_decode_fp8: the FP8 cache's write and read" },
    { path: "include/engine/kernels/gemm_fp8.h", label: "the weight product's interface" },
    { path: "include/engine/kernels/fp8_kv.h", label: "the cache's write and read" },
    { path: "src/runtime/quantize.cpp", label: "quantize_matrices: each row's scale, and the rounding at load" },
    { path: "src/runtime/paged_runner.cpp", label: "the runner picks the FP8 kernels when the weights or the cache are FP8" },
    { path: "include/engine/core/tensor.h", label: "DType::F8E4M3, one byte per element" },
  ],
  tests: [
    { path: "tests/gpu/test_gemm_fp8.cpp", label: "the FP8 weight product" },
    { path: "tests/gpu/test_quantize.cpp", label: "the scales and the rounding of the weights" },
    { path: "tests/gpu/test_fp8_kv.cpp", label: "the FP8 cache's write and read" },
    { path: "tests/gpu/test_paged_runner.cpp", label: "the whole model with FP8 weights or an FP8 cache, against HuggingFace" },
    { path: "tests/support/fp8.h", label: "the host's reference rounding" },
    { path: "tests/unit/test_tensor.cpp", label: "the new dtype's size and name" },
  ],
  testing: "",
  excerpts: [
    { file: "include/engine/kernels/gemm_fp8.h", from: "void gemm_fp8(", to: "Stream stream);", caption: "The weight product: BF16 activations, FP8 weights, one FP32 scale per output row" },
    { file: "src/kernels/fp8_kv.cu", from: "const float k_f32 =", to: "v_cache[cache_idx] =", caption: "The cache's write: divide by the scale, round to the nearest E4M3 value, hold at 448" },
  ],
  measurements: [
    { section: weightSection, table: 0, doc: "results", caption: "teacher-forced on the reference prompts against HuggingFace, and perplexity on the WikiText-2 test text", command: "/tmp/perplexity models/tinyllama fp8 wiki.test.raw" },
    { section: weightSection, table: 1, doc: "results", caption: "ms for every weight product of one TinyLlama step, by the rows in the step", command: "/tmp/gemm_fp8_bench" },
    { section: weightSection, table: 2, doc: "results", caption: "the engine with CUDA Graphs, the same runs with each width of weight", command: "engine bench --graphs --weight-dtype fp8" },
    { section: fp8Section, table: 0, doc: "results", caption: "teacher-forced on the reference prompts: the share of tokens where the engine and HuggingFace pick the same one, and the mean difference of a logit", command: "build/debug/bin/gpu_tests --gtest_filter='*TeacherForced*'" },
    { section: fp8Section, table: 1, doc: "results", caption: "µs per launch of decode attention, every row at the full context", command: "/tmp/pa_bench" },
    { section: fp8Section, table: 2, doc: "results", caption: "the engine with CUDA Graphs, the same runs with each cache", command: "engine bench --graphs --kv-dtype fp8" },
  ],
  timeline: [],
};
