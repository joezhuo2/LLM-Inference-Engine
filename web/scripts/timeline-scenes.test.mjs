import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test } from "node:test";
import { parseGroupedTile, parseLayerChecks, parseOlmoe, parseSoak, parseV41 } from "./timeline-scenes.mjs";

const read = (path) => readFileSync(new URL(`../../${path}`, import.meta.url), "utf8");

test("the soak run is reduced to its outcomes, bursts and highest memory", () => {
  const summary = { burst: 5, outcomes: { quit: 2, finished: 7, rejected: 3 }, errors: [], left_behind: { blocks: 0 }, rss_mib: { settled: 10, last: 11 } };
  const samples = [0, 0, 1, 1, 1, 1, 3, 3].map((rejected_total, i) => ({ time_s: (i + 1) * 10, rss_mib: 100 + i, rejected_total }));
  const text = "## Hours of chat traffic\nthe default `--max-queue 256` and the run really took 3 hours and 42 minutes";
  const soak = parseSoak(summary, samples, text);
  assert.equal(soak.sent, 12);
  assert.deepEqual(soak.bursts, [0.375, 0.875]);
  assert.deepEqual(soak.rss.series, [105, 107]);
  assert.deepEqual([soak.max_queue, soak.hours, soak.minutes], [256, 3, 42]);
  assert.throws(() => parseSoak(summary, samples, "## Hours of chat traffic"), /max-queue/);
});

test("the V4.1, OLMoE and grouped kernel facts are read from the repository", () => {
  const run = JSON.parse(read("results/llamacpp_v41.json"));
  const v41 = parseV41(run, read("baselines.md"), read("reproduce.md"), read("tests/unit/test_gguf_golden.cpp"));
  assert.ok(v41.gb > 100 && v41.files > 1 && v41.per_token < v41.experts);
  assert.ok(v41.tokens_per_s.cached > v41.tokens_per_s.without && v41.reply.read_gib > 0);
  assert.throws(() => parseV41(run, "a 304 GB GGUF", "", ""), /settings row/);
  const olmoe = parseOlmoe(read("tests/unit/test_config.cpp"));
  assert.ok(olmoe.per_token < olmoe.experts);
  assert.ok(parseGroupedTile(read("src/kernels/paged_attention_grouped.cu")) > 0);
  assert.throws(() => parseGroupedTile("nothing"), /kTileTokens/);
  const checks = parseLayerChecks(read("tests/gpu/test_model_runner.cpp"), 736992);
  assert.ok(checks.first_limit > 0 && checks.first_limit < checks.limit && checks.tiny_kb === 737);
  assert.throws(() => parseLayerChecks("nothing", 1), /kLayer0RelativeL2/);
});
