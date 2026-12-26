import assert from "node:assert/strict";
import { existsSync, readFileSync } from "node:fs";
import { test } from "node:test";
import { cellKey, deckOf, laneTotal, profileFor, spanAt } from "../src/lib/dashboard/layer-times.ts";

const us = { embedding: [2], norm1: [1], qkv: [10, 12], attention: [20, 30], add2_norm1: [3], add2: [4], final_norm: [1], lm_head: [17] };

test("the deck runs the kernels in order and gives the last layer its plain add", () => {
  const d = deckOf(us);
  assert.deepEqual(d.lanes, ["qkv", "attention", "add2_norm1"]);
  assert.equal(d.layers, 2);
  assert.equal(d.cells.get(cellKey("add2_norm1", 1)), 4);
  assert.equal(d.total, 100);
  assert.equal(d.peak, 30);
  assert.equal(d.warmest, 30);
  assert.deepEqual(d.spans.map((s) => [s.op, s.layer]), [["embedding", null], ["norm1", null], ["qkv", 0], ["attention", 0], ["add2_norm1", 0], ["qkv", 1], ["attention", 1], ["add2_norm1", 1], ["final_norm", null], ["lm_head", null]]);
  assert.equal(laneTotal(d, "attention"), 50);
  assert.equal(laneTotal(d, "lm_head"), 17);
});

test("one slow kernel does not flatten the others", () => {
  const d = deckOf({ qkv: [10, 11, 4000, 12, 10], lm_head: [17] });
  assert.equal(d.warmest, 11);
  assert.equal(d.peak, 17);
});

test("a point in the step falls on the kernel that runs there", () => {
  const d = deckOf(us);
  const at = (p) => d.spans[spanAt(d, p)];
  assert.equal(at(0).op, "embedding");
  assert.deepEqual([at(0.14).op, at(0.14).layer], ["attention", 0]);
  assert.equal(at(0.999).op, "lm_head");
  assert.equal(at(1).op, "lm_head");
  assert.equal(spanAt(deckOf({}), 0.5), -1);
});

test("a step takes the profile of the nearest batch size measured", () => {
  const p = (steps) => ({ steps, us });
  const times = { decode: { 1: p(1), 2: p(2), 8: p(8) }, prefill: p(3) };
  assert.equal(profileFor(times, "decode", 4).rows, 2);
  assert.equal(profileFor(times, "decode", 16).rows, 8);
  assert.equal(profileFor(times, "prefill", 4).profile.steps, 3);
  assert.equal(profileFor({ ...times, prefill: { steps: 0, us: {} } }, "prefill", 1).rows, 1);
});

const path = new URL("../../results/layer_times.json", import.meta.url);

test("the measured profile covers every layer at every batch size of the recorded run", { skip: !existsSync(path) }, () => {
  const times = JSON.parse(readFileSync(path, "utf8"));
  for (const [rows, profile] of Object.entries(times.decode)) {
    const d = deckOf(profile.us);
    assert.equal(d.layers, 22, `${rows} rows`);
    assert.equal(d.lanes.length, 10, `${rows} rows`);
    assert.equal(d.cells.size, 220, `${rows} rows`);
    assert.ok(profile.steps > 0);
  }
  const trace = JSON.parse(readFileSync(new URL("../../results/traces/chat_b16_rate4.json", import.meta.url), "utf8"));
  const replayed = new Set(trace.steps.filter((s) => s.kind === "decode").map((s) => s.seqs.length));
  for (const rows of replayed) assert.equal(profileFor(times, "decode", rows).rows, rows, `${rows} rows were not measured`);
});
