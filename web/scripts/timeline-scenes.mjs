import { number, parseProfiling } from "./profiling.mjs";

function find(text, pattern, what) {
  const match = pattern.exec(text);
  if (!match) throw new Error(`no ${what}`);
  return Number(match[1].replaceAll(",", ""));
}

function highest(values, size) {
  return Array.from({ length: Math.ceil(values.length / size) }, (_, i) => Math.max(...values.slice(i * size, (i + 1) * size)));
}

export function parseSoak(summary, samples, resultsText) {
  const end = samples.at(-1).time_s;
  const section = resultsText.slice(resultsText.indexOf("## Hours of chat traffic"));
  const { quit, finished, rejected } = summary.outcomes;
  return {
    sent: quit + finished + rejected,
    quit,
    finished,
    rejected,
    failed: summary.errors.length,
    blocks_left: summary.left_behind.blocks,
    rss: { settled: summary.rss_mib.settled, last: summary.rss_mib.last, series: highest(samples.map((s) => s.rss_mib), 6) },
    burst: summary.burst,
    bursts: samples.filter((s, i) => i > 0 && s.rejected_total > samples[i - 1].rejected_total).map((s) => Number((s.time_s / end).toFixed(4))),
    max_queue: find(section, /`--max-queue (\d+)`/, "--max-queue in results.md, Hours of chat traffic"),
    hours: find(section, /the run really took (\d+) hours and \d+ minutes/, "real length of the soak in results.md"),
    minutes: find(section, /the run really took \d+ hours and (\d+) minutes/, "real length of the soak in results.md"),
  };
}

export function parseV41(run, baselinesText, reproduceText, goldenText) {
  const rows = parseProfiling(baselinesText).find((s) => s.id === "deepseek-v4-1-flash")?.tables[1]?.rows ?? [];
  const speed = (pattern) => {
    const row = rows.find((r) => pattern.test(r[0]));
    if (!row) throw new Error(`baselines.md, DeepSeek V4.1 Flash: no settings row for ${pattern}`);
    return { label: row[0], tokens_per_s: number(row[1]) };
  };
  const cached = speed(/^the same with a [\d,]+ MiB expert cache/);
  const reply = run.replies.find((r) => r.name === "explain");
  return {
    gb: find(baselinesText, /a ([\d.]+) GB GGUF/, "size of the V4.1 GGUF in baselines.md"),
    files: find(reproduceText, /-00001-of-(\d+)\.gguf/, "file count of the V4.1 GGUF in reproduce.md"),
    experts: find(goldenText, /c\.experts, (\d+)\)/, "experts in tests/unit/test_gguf_golden.cpp"),
    per_token: find(goldenText, /c\.experts_per_token, (\d+)\)/, "experts_per_token in tests/unit/test_gguf_golden.cpp"),
    cache_mib: find(cached.label, /([\d,]+) MiB/, "expert cache size in baselines.md"),
    tokens_per_s: { without: speed(/--cpu-moe/).tokens_per_s, cached: cached.tokens_per_s },
    reply: { tokens: reply.output_ids.length, read_gib: reply.read_gib },
  };
}

export function parseOlmoe(configText) {
  return {
    experts: find(configText, /"num_experts": (\d+)/, "num_experts in tests/unit/test_config.cpp"),
    per_token: find(configText, /"num_experts_per_tok": (\d+)/, "num_experts_per_tok in tests/unit/test_config.cpp"),
  };
}

export function parseLayerChecks(testText, tinyBytes) {
  const limit = (name) => find(testText, new RegExp(`constexpr double ${name} = ([\\d.]+);`), `${name} in tests/gpu/test_model_runner.cpp`);
  return { first_limit: limit("kLayer0RelativeL2"), limit: limit("kLayerRelativeL2"), tiny_kb: Math.round(tinyBytes / 1000) };
}

export function parseGroupedTile(kernelText) {
  return find(kernelText, /kTileTokens = (\d+);/, "kTileTokens in src/kernels/paged_attention_grouped.cu");
}
