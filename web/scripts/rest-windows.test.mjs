import assert from "node:assert/strict";
import { test } from "node:test";
import { restWindows, scrollFor, stickTop, stopAt } from "../src/lib/rest-windows.ts";

const cards = [180, 420, 760, 1100, 300];
const boxes = (rest) => {
  let y = 900;
  return cards.map((card) => {
    const top = y;
    y += card + rest;
    return { top, bottom: y, card };
  });
};

for (const view of [
  { height: 900, ceiling: 48, pinned: true },
  { height: 560, ceiling: 48, pinned: true },
  { height: 844, ceiling: 420, pinned: false },
]) {
  test(`windows are in order and every stop rests at ${view.height}px, ${view.pinned ? "beside" : "below"} the machine`, () => {
    const rests = restWindows(boxes(260), view);
    rests.forEach((r, i) => {
      assert.ok(r.to >= r.from);
      if (i) assert.ok(r.from > rests[i - 1].to);
      assert.equal(stopAt(scrollFor(i, rests), rests), i);
    });
  });

  test(`time never runs backwards at ${view.height}px`, () => {
    const rests = restWindows(boxes(260), view);
    let last = 0;
    for (let y = 0; y < 5000; y += 7) {
      const u = stopAt(y, rests);
      assert.ok(u >= last && u <= cards.length - 1);
      last = u;
    }
    assert.equal(last, cards.length - 1);
  });
}

test("a card that fits is centred, a taller one stops with its last line in view", () => {
  const view = { height: 900, ceiling: 48, pinned: true };
  assert.equal(stickTop(400, view), 48 + 226);
  assert.equal(stickTop(1000, view) + 1000, 900 - 24);
});

test("a card with its own place rests there whatever its height", () => {
  const view = { height: 900, ceiling: 48, pinned: true };
  const from = (card) => restWindows([{ top: 2000, bottom: 4000, card, stick: 72 }], view)[0].from;
  assert.equal(from(500), 2000 - 72);
  assert.equal(from(700), 2000 - 72);
});
