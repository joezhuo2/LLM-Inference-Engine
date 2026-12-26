import { execFileSync } from "node:child_process";
import { copyFileSync, mkdirSync, readFileSync, readdirSync, statSync, writeFileSync, existsSync } from "node:fs";
import { basename, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { replayKv } from "./kv-replay.mjs";
import { parseFlashKernel, parseGraphRule, parseModelShape, parseRooflineContext } from "./model-shape.mjs";
import { parseLaunchGaps, parsePrefillStep, parseProfiling } from "./profiling.mjs";
import { prefixRows, prefixRun } from "./prefix-runs.mjs";
import { parseGroupedTile, parseLayerChecks, parseOlmoe, parseSoak, parseV41 } from "./timeline-scenes.mjs";

const web = resolve(fileURLToPath(import.meta.url), "../..");
const results = resolve(web, "../results");
const dataDir = join(web, "src/data");
const tracesOut = join(web, "public/traces");

function parseCsv(text) {
  const rows = [];
  let row = [];
  let field = "";
  let quoted = false;
  for (let i = 0; i < text.length; i++) {
    const c = text[i];
    if (quoted) {
      if (c === '"' && text[i + 1] === '"') {
        field += '"';
        i++;
      } else if (c === '"') {
        quoted = false;
      } else {
        field += c;
      }
    } else if (c === '"') {
      quoted = true;
    } else if (c === ",") {
      row.push(field);
      field = "";
    } else if (c === "\n" || c === "\r") {
      if (c === "\r" && text[i + 1] === "\n") i++;
      row.push(field);
      if (row.some((f) => f !== "")) rows.push(row);
      row = [];
      field = "";
    } else {
      field += c;
    }
  }
  row.push(field);
  if (row.some((f) => f !== "")) rows.push(row);
  return rows;
}

function value(text) {
  return text !== "" && Number.isFinite(Number(text)) ? Number(text) : text;
}

function readSummaries() {
  const pattern = /^(.+)_b(\d+)_r(\d+)_summary\.csv$/;
  const summaries = [];
  for (const name of readdirSync(results).sort()) {
    const match = pattern.exec(name);
    if (!match) continue;
    const [header, ...rows] = parseCsv(readFileSync(join(results, name), "utf8"));
    for (const row of rows) {
      const entry = { system: match[1], batch: Number(match[2]), run: Number(match[3]), file: name };
      header.forEach((key, i) => {
        entry[key] = value(row[i] ?? "");
      });
      summaries.push(entry);
    }
  }
  return summaries;
}

function readEnvironment() {
  const path = join(results, "environment.txt");
  if (!existsSync(path)) return {};
  const env = {};
  for (const line of readFileSync(path, "utf8").split("\n")) {
    const eq = line.indexOf("=");
    if (eq > 0) env[line.slice(0, eq).trim()] = value(line.slice(eq + 1).trim());
  }
  return env;
}

function parseHardware(text) {
  const number = (pattern) => {
    const match = pattern.exec(text);
    return match ? Number(match[1]) : undefined;
  };
  return {
    gpu: text.split("\n")[0].trim(),
    compute_capability: number(/compute capability: ([\d.]+)/),
    sms: number(/SMs: (\d+)/),
    vram_gb: number(/VRAM: ([\d.]+) GB/),
    l2_kb: number(/L2: (\d+) KB/),
    shared_kb_per_sm: number(/shared mem per SM: (\d+) KB/),
  };
}

function readOnchip() {
  const path = join(results, "onchip/onchip.csv");
  if (!existsSync(path)) return [];
  const [header, ...rows] = parseCsv(readFileSync(path, "utf8"));
  return rows.map((row) => Object.fromEntries(header.map((key, i) => [key, value(row[i] ?? "")])));
}

function readPrefix() {
  const dir = join(results, "prefix");
  if (!existsSync(dir)) return { rows: [] };
  const table = (path) => {
    const [header, ...rows] = parseCsv(readFileSync(path, "utf8"));
    return rows.map((row) => Object.fromEntries(header.map((key, i) => [key, value(row[i] ?? "")])));
  };
  const runs = readdirSync(dir)
    .filter((name) => name.endsWith("_summary.csv"))
    .sort()
    .map((name) => prefixRun(name, table(join(dir, name))[0], table(join(dir, name.replace("_summary", "")))));
  return { date: runs[0]?.date, gpu: runs[0]?.gpu, commit: recordedIn(dir), rows: prefixRows(runs) };
}

function git(...args) {
  return execFileSync("git", args, { cwd: web, encoding: "utf8", stdio: ["ignore", "pipe", "ignore"] }).trim();
}

function recordedIn(path) {
  try {
    if (git("rev-parse", "--is-shallow-repository") === "true") return null;
    return git("log", "-1", "--format=%h", "--", path) || null;
  } catch {
    return null;
  }
}

function syncTraces() {
  mkdirSync(tracesOut, { recursive: true });
  const dir = join(results, "traces");
  if (!existsSync(dir)) return [];
  const index = [];
  for (const name of readdirSync(dir).sort()) {
    if (!name.endsWith(".json")) continue;
    copyFileSync(join(dir, name), join(tracesOut, name));
    const trace = JSON.parse(readFileSync(join(dir, name), "utf8"));
    const steps = trace.steps ?? [];
    index.push({
      file: `/traces/${basename(name)}`,
      version: trace.version,
      meta: trace.meta,
      requests: (trace.requests ?? []).length,
      steps: steps.length,
      duration_s: steps.length ? steps[steps.length - 1].end_s : 0,
      max_batch_seen: steps.reduce((m, s) => Math.max(m, s.seqs.length), 0),
      commit: recordedIn(join(dir, name)),
    });
  }
  return index;
}

mkdirSync(dataDir, { recursive: true });
const summaries = readSummaries();
const environment = readEnvironment();
const traces = syncTraces();
const layerTimesPath = join(results, "layer_times.json");
if (existsSync(layerTimesPath)) copyFileSync(layerTimesPath, join(tracesOut, "layer_times.json"));
const profilingPath = resolve(web, "../profiling.md");
const profiling = existsSync(profilingPath) ? parseProfiling(readFileSync(profilingPath, "utf8")) : [];
const resultsPath = resolve(web, "../results.md");
const resultsText = existsSync(resultsPath) ? readFileSync(resultsPath, "utf8") : "";
const ceilings = /Ceilings: ([\d.]+) GB\/s and ([\d.]+) TFLOP\/s/.exec(resultsText);
const loadRun = /Engine runs measured ([\d-]+(?: to [\d-]+)?) at commit (\w+) on ([^;.]+)/.exec(resultsText);
const slo = /SLO: TTFT at most ([\d.]+) ms and TPOT at most ([\d.]+) ms/.exec(resultsText);
const loadTrace = /In the whole-prompt run at (\d+) QPS[^)]*\), ([\d,]+) prefill steps take ([\d.]+) of the ([\d.]+) seconds, ([\d.]+) ms per prompt token, and the ([\d,]+) decode steps average ([\d.]+) ms/.exec(resultsText);
const prefixSame = /bit-identical, in all (\d+) layers[\s\S]*?(\d+) of (\d+) outputs are identical and the other (\d+) split at a near tie, within (\d+) BF16 ulps/.exec(resultsText);
const prefixBudget = /admits as many whole prompts as fit in ([\d,]+) tokens before anything is published/.exec(resultsText);
const num = (text) => Number(text.replaceAll(",", ""));
const resultsDoc = {
  sections: parseProfiling(resultsText),
  ceilings: ceilings ? { gbs: Number(ceilings[1]), tflops: Number(ceilings[2]) } : null,
  load: loadRun ? { date: loadRun[1], commit: loadRun[2], gpu: loadRun[3] } : null,
  slo: slo ? { ttft_ms: Number(slo[1]), tpot_ms: Number(slo[2]) } : null,
  load_trace: loadTrace ? { qps: num(loadTrace[1]), prefill_steps: num(loadTrace[2]), prefill_s: num(loadTrace[3]), run_s: num(loadTrace[4]), ms_per_prompt_token: num(loadTrace[5]), decode_steps: num(loadTrace[6]), decode_ms: num(loadTrace[7]) } : null,
  prefix_same: prefixSame ? { layers: num(prefixSame[1]), same: num(prefixSame[2]), outputs: num(prefixSame[3]), split: num(prefixSame[4]), ulps: num(prefixSame[5]) } : null,
  prefix_budget: prefixBudget ? num(prefixBudget[1]) : null,
};
const modelShape = { ...parseModelShape(readFileSync(resolve(web, "../tests/unit/test_config.cpp"), "utf8")), roofline_context: parseRooflineContext(resultsText) };
const repoText = (path) => readFileSync(resolve(web, "..", path), "utf8");
const graphRule = parseGraphRule(repoText("src/app/bench_command.cpp"), repoText("include/engine/sched/paged_batch.h"), repoText("src/sched/paged_batch.cpp"));
const flashKernel = parseFlashKernel(repoText("src/kernels/flash_prefill.cu"), repoText("tests/gpu/test_flash_prefill.cpp"));
const hardwarePath = resolve(web, "../hardware.md");
const hardware = existsSync(hardwarePath) ? parseHardware(readFileSync(hardwarePath, "utf8")) : {};
const decodeSteps = {};
for (const [key, name] of [["b1", "decode_step.md"], ["b16", "decode_step_b16.md"], ["graphs", "decode_step_graphs.md"]]) {
  const path = join(results, name);
  if (!existsSync(path)) continue;
  const ops = parseProfiling(readFileSync(path, "utf8")).find((s) => s.id === "gpu-time-per-op-in-a-decode-step");
  if (ops?.tables[0]) decodeSteps[key] = { file: `results/${name}`, ...ops.tables[0] };
}
const launchGaps = {};
for (const [key, name] of [["eager", "decode_step.md"], ["graphs", "decode_step_graphs.md"], ["b16", "decode_step_b16.md"]]) {
  const path = join(results, name);
  if (!existsSync(path)) continue;
  const gaps = parseLaunchGaps(readFileSync(path, "utf8"));
  if (gaps.decode) launchGaps[key] = { file: `results/${name}`, ...gaps.decode };
}
const prefillPath = join(results, "decode_step_b16.md");
const prefillStep = existsSync(prefillPath) ? { file: "results/decode_step_b16.md", ...parsePrefillStep(readFileSync(prefillPath, "utf8")) } : {};
const kvTrace = join(results, "traces/chat_b16_rate4.json");
const kvReplay = existsSync(kvTrace) ? replayKv(JSON.parse(readFileSync(kvTrace, "utf8")), "results/traces/chat_b16_rate4.json") : {};
writeFileSync(join(dataDir, "summaries.json"), JSON.stringify(summaries));
writeFileSync(join(dataDir, "environment.json"), JSON.stringify(environment));
writeFileSync(join(dataDir, "traces.json"), JSON.stringify(traces));
writeFileSync(join(dataDir, "profiling.json"), JSON.stringify(profiling));
writeFileSync(join(dataDir, "decode_steps.json"), JSON.stringify(decodeSteps));
writeFileSync(join(dataDir, "model_shape.json"), JSON.stringify(modelShape));
writeFileSync(join(dataDir, "hardware.json"), JSON.stringify(hardware));
writeFileSync(join(dataDir, "graph_rule.json"), JSON.stringify(graphRule));
writeFileSync(join(dataDir, "flash_kernel.json"), JSON.stringify(flashKernel));
writeFileSync(join(dataDir, "results_doc.json"), JSON.stringify(resultsDoc));
writeFileSync(join(dataDir, "launch_gaps.json"), JSON.stringify(launchGaps));
writeFileSync(join(dataDir, "prefill_step.json"), JSON.stringify(prefillStep));
writeFileSync(join(dataDir, "kv_replay.json"), JSON.stringify(kvReplay));
const onchip = readOnchip();
writeFileSync(join(dataDir, "onchip.json"), JSON.stringify(onchip));
const kvDemoFile = join(results, "kv_demo.json");
const kvDemo = existsSync(kvDemoFile) ? JSON.parse(readFileSync(kvDemoFile, "utf8")) : {};
writeFileSync(join(dataDir, "kv_demo.json"), JSON.stringify(kvDemo));
const samplingLogitsFile = join(results, "sampling_logits.json");
const samplingLogits = existsSync(samplingLogitsFile) ? JSON.parse(readFileSync(samplingLogitsFile, "utf8")) : {};
writeFileSync(join(dataDir, "sampling_logits.json"), JSON.stringify(samplingLogits));
const speculativeFile = join(results, "speculative_example.json");
const speculativeExample = existsSync(speculativeFile) ? JSON.parse(readFileSync(speculativeFile, "utf8")) : {};
writeFileSync(join(dataDir, "speculative_example.json"), JSON.stringify(speculativeExample));
const prefix = readPrefix();
writeFileSync(join(dataDir, "prefix.json"), JSON.stringify(prefix));
const compareFile = join(results, "compare/summary.json");
writeFileSync(join(dataDir, "compare.json"), existsSync(compareFile) ? readFileSync(compareFile, "utf8") : "{}");
const csvRows = (path) => {
  const [header, ...rows] = parseCsv(repoText(path));
  return rows.map((row) => Object.fromEntries(header.map((key, i) => [key, value(row[i] ?? "")])));
};
const timelineScenes = {
  soak: parseSoak(JSON.parse(repoText("results/soak/summary.json")), csvRows("results/soak/samples.csv"), resultsText),
  v41: parseV41(JSON.parse(repoText("results/llamacpp_v41.json")), repoText("baselines.md"), repoText("reproduce.md"), repoText("tests/unit/test_gguf_golden.cpp")),
  olmoe: parseOlmoe(repoText("tests/unit/test_config.cpp")),
  layer_checks: parseLayerChecks(repoText("tests/gpu/test_model_runner.cpp"), statSync(resolve(web, "../tests/data/tiny-v41.gguf")).size),
  grouped_tile: parseGroupedTile(repoText("src/kernels/paged_attention_grouped.cu")),
};
writeFileSync(join(dataDir, "timeline_scenes.json"), JSON.stringify(timelineScenes));
console.log(`sync-data: ${summaries.length} summaries, ${traces.length} traces, ${profiling.length} profiling sections, ${resultsDoc.sections.length} results sections, ${Object.keys(decodeSteps).length} decode step profiles, ${Object.keys(launchGaps).length} launch gap lines, KV replay ${kvReplay.steps?.length ?? 0} steps, KV demo ${kvDemo.requests?.length ?? 0} requests, sampling logits ${samplingLogits.contexts?.length ?? 0} contexts, ${onchip.length} on-chip rows, prefix cache ${prefix.rows.length} settings, environment ${environment.commit ?? "missing"}`);
