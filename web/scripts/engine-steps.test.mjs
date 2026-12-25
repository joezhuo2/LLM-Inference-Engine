import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test } from "node:test";

const read = (file) => readFileSync(new URL(`../src/${file}`, import.meta.url), "utf8");

test("every timeline entry changes the engine and has a camera", () => {
  const branches = [...read("content/build-log.ts").matchAll(/^\s*branch: "([^"]+)"/gm)].map((m) => m[1]);
  const keys = new Map([...read("components/engine/steps.ts").matchAll(/(\w+): at\("([^"]+)"\)/g)].map((m) => [m[2], m[1]]));
  const machine = read("components/engine/machine.ts");
  const shots = read("components/engine/shots.ts");
  assert.ok(branches.length > 40);
  for (const branch of branches) {
    const key = keys.get(branch);
    assert.ok(key, `steps.ts has no key for "${branch}"`);
    assert.match(machine, new RegExp(`\\bS\\.${key}\\b`), `machine.ts does nothing at S.${key}`);
    assert.match(shots, new RegExp(`\\[S\\.${key}\\]:`), `shots.ts has no camera for S.${key}`);
  }
});
