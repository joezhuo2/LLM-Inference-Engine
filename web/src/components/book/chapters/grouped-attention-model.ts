import * as THREE from "three";
import { exampleScores, onlineSoftmax } from "@/components/kernels/grouped-attention/figures";
import type { GroupedNumbers } from "@/components/kernels/grouped-attention/story";
import { gainPct, tileBytes } from "@/content/kernels/grouped-attention";
import type { BookModel } from "../book-scene";
import { createCard, type Kit, washPlane } from "../ink";
import type { Fonts } from "../typeset";

export const GROUPED_STOP = { shared: 0, block: 1, tile: 2, softmax: 3, counters: 4, fill: 5, rule: 6, step: 7 };

const placed = <T extends THREE.Object3D>(object: T, x: number, y: number, z: number): T => {
  object.position.set(x, y, z);
  return object;
};
const smooth = (a: number, b: number, x: number) => {
  const t = Math.min(1, Math.max(0, (x - a) / (b - a)));
  return t * t * (3 - 2 * t);
};
const lerp = (a: number, b: number, t: number) => a + (b - a) * t;
const fmt = (n: number) => n.toLocaleString("en-US");
const fmt1 = (n: number) => n.toLocaleString("en-US", { minimumFractionDigits: 1, maximumFractionDigits: 1 });

type Pen = (text: string, x: number, y: number, size: number, color: string, serif?: boolean) => void;
const pen =
  (ctx: CanvasRenderingContext2D, fonts: Fonts, w: number, h: number): Pen =>
  (text, x, y, size, color, serif = false) => {
    ctx.fillStyle = color;
    ctx.font = `${h * size}px ${serif ? fonts.serif : fonts.sans}`;
    ctx.fillText(text, w * x, h * y);
  };

function noteCard(kit: Kit, fonts: Fonts, text: string, z: number, width = 0.86) {
  const card = createCard(kit, width, 0.036, (ctx, w, h) => pen(ctx, fonts, w, h)(text, 0.01, 0.68, 0.52, kit.palette.faint), -0.6);
  card.group.position.set(0.5, 0, z);
  return card.group;
}

function groupExhibit(kit: Kit, fonts: Fonts, n: GroupedNumbers) {
  const root = new THREE.Group();
  const { group, tile, headDim, pieces, kvHeads, heads } = n;
  const tiles = 8;
  const stripZ = -0.44;
  const trayZ = -0.3;
  const blockZ = -0.16;
  const tileX = (k: number) => 0.12 + k * 0.1 + 0.04;
  const blockX = (i: number) => 0.12 + i * 0.1 + 0.04;
  root.add(placed(washPlane(kit.palette.blue, 1, 0.5, 0.12), 0.5, 0.002, -0.3));

  let mode: "v2" | "grouped" = "v2";
  const title = createCard(kit, 0.86, 0.045, (ctx, w, h) => {
    const write = pen(ctx, fonts, w, h);
    write(mode === "v2" ? `v2: ${group} blocks for the ${group} query heads of one KV head` : `grouped: one block for the KV head, ${group} warps, one per query head`, 0.01, 0.7, 0.55, kit.palette.ink, true);
  }, -0.5);
  title.group.position.set(0.5, 0, -0.6);
  root.add(title.group);

  for (let k = 0; k < tiles; k++) root.add(placed(kit.solid(new THREE.BoxGeometry(0.084, 0.012, 0.05)), tileX(k), 0.006, stripZ));
  const cursor = new THREE.Mesh(new THREE.BoxGeometry(0.086, 0.004, 0.052), kit.pink);
  cursor.position.set(tileX(0), 0.014, stripZ);
  root.add(cursor);
  const stripCard = createCard(kit, 0.6, 0.03, (ctx, w, h) => pen(ctx, fonts, w, h)(`one KV head's keys and values in the paged cache, ${tile} tokens per tile`, 0.01, 0.7, 0.55, kit.palette.faint), -0.7);
  stripCard.group.position.set(0.42, 0, stripZ + 0.045);
  root.add(stripCard.group);

  const v2Blocks = new THREE.Group();
  for (let i = 0; i < group; i++) v2Blocks.add(placed(kit.solid(new THREE.BoxGeometry(0.07, 0.04, 0.05), { material: kit.blue }), blockX(i), 0.02, blockZ));
  root.add(v2Blocks);

  const groupedBlock = new THREE.Group();
  groupedBlock.add(placed(kit.solid(new THREE.BoxGeometry(0.78, 0.02, 0.07)), 0.5, 0.01, blockZ));
  const warps = Array.from({ length: group }, (_, w) => {
    const slab = new THREE.Mesh(new THREE.BoxGeometry(0.08, 0.012, 0.05), kit.blue);
    slab.position.set(blockX(w), 0.026, blockZ);
    slab.castShadow = true;
    groupedBlock.add(slab);
    return slab;
  });
  const tray = new THREE.Mesh(new THREE.BoxGeometry(0.3, 0.02, 0.05), kit.glass);
  tray.position.set(0.5, 0.01, trayZ);
  const trayFill = new THREE.Mesh(new THREE.BoxGeometry(0.29, 1, 0.044), kit.pink);
  trayFill.position.set(0.5, 0.0, trayZ);
  groupedBlock.add(tray, trayFill);
  const trayCard = createCard(kit, 0.34, 0.03, (ctx, w, h) => pen(ctx, fonts, w, h)(`shared memory: ${fmt(tileBytes)} bytes`, 0.02, 0.7, 0.55, kit.palette.faint), -0.7);
  trayCard.group.position.set(0.82, 0, trayZ);
  groupedBlock.add(trayCard.group);
  root.add(groupedBlock);

  const packets = Array.from({ length: group }, (_, i) => {
    const p = new THREE.Mesh(new THREE.BoxGeometry(0.02, 0.02, 0.02), i === 0 ? kit.pink : kit.blue);
    p.castShadow = true;
    p.visible = false;
    root.add(p);
    return p;
  });

  const readout = createCard(kit, 0.86, 0.11, (ctx, w, h) => {
    const write = pen(ctx, fonts, w, h);
    if (mode === "v2") {
      write(`reads of this tile: ${group}, one per block`, 0.03, 0.34, 0.28, kit.palette.pink, true);
      write(`the first block's sectors come from DRAM; the other ${group - 1} find them in L2`, 0.03, 0.64, 0.2, kit.palette.ink);
      write(`${n.v2Narrow.l2}% of v2's L2 sectors are hits (Nsight Compute, ${n.v2Narrow.rows} rows × ${n.v2Narrow.context} tokens)`, 0.03, 0.9, 0.18, kit.palette.faint);
    } else {
      write(`reads of this tile: 1, then ${group} warps share the copy`, 0.03, 0.34, 0.28, kit.palette.pink, true);
      write(`${pieces} pieces of 16 bytes for the keys and ${pieces} for the values, ${tile} tokens × ${headDim} values each`, 0.03, 0.64, 0.2, kit.palette.ink);
      write(`${kvHeads} of these blocks per row, where v2 launches ${heads}`, 0.03, 0.9, 0.18, kit.palette.faint);
    }
  });
  readout.group.position.set(0.5, 0, 0.02);
  root.add(readout.group);
  root.add(noteCard(kit, fonts, `illustrative: ${tiles} tiles of one KV head's context; which v2 block reads first is a sketch`, 0.3));

  const period = 1.6;
  let time = 0;
  const apply = () => {
    v2Blocks.visible = mode === "v2";
    groupedBlock.visible = mode === "grouped";
    title.redraw();
    readout.redraw();
  };
  apply();
  return {
    root,
    setMode: (next: "v2" | "grouped") => {
      mode = next;
      time = 0;
      apply();
    },
    update: (dt: number, reduced: boolean) => {
      time = reduced ? 0.9 : time + dt;
      const k = Math.floor(time / period) % tiles;
      const t = (time % period) / period;
      cursor.position.x = tileX(k);
      if (mode === "v2") {
        packets.forEach((p, i) => {
          const go = smooth(0.05 + i * 0.03, 0.55 + i * 0.03, t);
          p.visible = reduced || (go > 0 && go < 1);
          p.position.set(lerp(tileX(k), blockX(i), reduced ? 1 : go), 0.05 + Math.sin(go * Math.PI) * 0.05, lerp(stripZ, blockZ, reduced ? 1 : go));
        });
        return;
      }
      const copy = reduced ? 1 : smooth(0.05, 0.35, t);
      const p = packets[0];
      p.visible = !reduced && copy > 0 && copy < 1;
      p.position.set(lerp(tileX(k), 0.5, copy), 0.05 + Math.sin(copy * Math.PI) * 0.04, lerp(stripZ, trayZ, copy));
      packets.forEach((q, i) => {
        if (i > 0) q.visible = false;
      });
      const full = reduced ? 1 : copy >= 1 ? 1 - smooth(0.9, 0.98, t) : 0;
      trayFill.scale.y = Math.max(0.0001, 0.016 * full);
      trayFill.position.y = 0.002 + (0.016 * full) / 2;
      warps.forEach((w, i) => {
        const on = reduced || (t > 0.38 + i * 0.06 && t < 0.92);
        w.material = on ? kit.pink : kit.blue;
      });
    },
  };
}

function softmaxExhibit(kit: Kit, fonts: Fonts, n: GroupedNumbers) {
  const root = new THREE.Group();
  const steps = onlineSoftmax(exampleScores);
  const unit = 0.04;
  const keyX = (i: number) => 0.14 + i * 0.09;
  const keyZ = -0.36;
  const sumX = 0.82;
  root.add(placed(washPlane(kit.palette.pink, 1, 0.5, 0.1), 0.5, 0.002, -0.3));
  const title = createCard(kit, 0.86, 0.045, (ctx, w, h) => pen(ctx, fonts, w, h)("one warp, one query head, one key at a time", 0.01, 0.7, 0.55, kit.palette.ink, true), -0.5);
  title.group.position.set(0.5, 0, -0.6);
  root.add(title.group);

  const pillars = steps.map((s, i) => {
    const pivot = new THREE.Group();
    const body = kit.solid(new THREE.BoxGeometry(0.05, 1, 0.05), { material: s.rose ? kit.pink : kit.blue });
    body.position.y = 0.5;
    pivot.add(body);
    pivot.position.set(keyX(i), 0, keyZ);
    pivot.scale.y = 0.0001;
    root.add(pivot);
    return pivot;
  });
  const ruler = new THREE.Mesh(new THREE.BoxGeometry(0.56, 0.003, 0.07), kit.pink);
  ruler.position.set(0.365, 0.001, keyZ);
  const sum = new THREE.Group();
  const sumBody = kit.solid(new THREE.BoxGeometry(0.06, 1, 0.06), { material: kit.blue });
  sumBody.position.y = 0.5;
  sum.add(sumBody);
  sum.position.set(sumX, 0, keyZ);
  sum.scale.y = 0.0001;
  root.add(ruler, sum);
  const keysCard = createCard(kit, 0.56, 0.03, (ctx, w, h) => pen(ctx, fonts, w, h)("scores of the keys; pink raised the running maximum m (the pink ruler)", 0.01, 0.7, 0.5, kit.palette.faint), -0.7);
  keysCard.group.position.set(0.37, 0, keyZ + 0.06);
  const sumCard = createCard(kit, 0.2, 0.03, (ctx, w, h) => pen(ctx, fonts, w, h)("l, the running sum", 0.02, 0.7, 0.55, kit.palette.faint), -0.7);
  sumCard.group.position.set(sumX, 0, keyZ + 0.06);
  root.add(keysCard.group, sumCard.group);

  const lanes = Array.from({ length: n.warp }, (_, j) => {
    const cube = new THREE.Mesh(new THREE.BoxGeometry(0.016, 0.016, 0.016), kit.blue);
    cube.position.set(0.13 + j * 0.0235, 0.008, -0.17);
    cube.castShadow = true;
    root.add(cube);
    return cube;
  });
  const laneCard = createCard(kit, 0.8, 0.03, (ctx, w, h) => pen(ctx, fonts, w, h)(`${n.warp} lanes: ${n.perLane} products each, then ${n.shuffles} xor shuffles put the dot product in every lane`, 0.01, 0.7, 0.5, kit.palette.faint), -0.7);
  laneCard.group.position.set(0.5, 0, -0.13);
  root.add(laneCard.group);

  let shown = -1;
  const readout = createCard(kit, 0.86, 0.1, (ctx, w, h) => {
    const write = pen(ctx, fonts, w, h);
    const s = steps[Math.max(0, shown)];
    write(`key ${Math.max(0, shown)}: score ${s.s.toFixed(1)}, m = ${s.m.toFixed(1)}, l = ${s.l.toFixed(2)}`, 0.03, 0.36, 0.3, kit.palette.pink, true);
    write(shown <= 0 ? "the first key sets m and l" : s.rose ? `a larger score: the old sum and values are scaled by exp(old m − new m) = ${s.alpha.toFixed(2)}` : "no new maximum: the old sum stays, the new weight is added", 0.03, 0.66, 0.21, kit.palette.ink);
    write("after the last key each lane divides its values by l and writes them, rounded to BF16 once", 0.03, 0.9, 0.18, kit.palette.faint);
  });
  readout.group.position.set(0.5, 0, 0.04);
  root.add(readout.group);
  root.add(noteCard(kit, fonts, "illustrative scores; m, l and the weighted values stay in FP32 registers, no array of scores", 0.3));

  const per = 1.3;
  const loop = per * steps.length + 2;
  let time = 0;
  return {
    root,
    update: (dt: number, reduced: boolean) => {
      time = reduced ? loop - 0.5 : (time + dt) % loop;
      const at = Math.min(steps.length - 1, Math.floor(time / per));
      const t = (time % per) / per;
      pillars.forEach((p, i) => {
        const grow = i < at ? 1 : i === at ? smooth(0.3, 0.6, t) : 0;
        p.scale.y = Math.max(0.0001, steps[i].s * unit * (reduced ? 1 : grow));
      });
      const s = steps[at];
      const prev = at > 0 ? steps[at - 1] : { m: 0, l: 0 };
      const ready = reduced ? 1 : smooth(0.6, 0.9, t);
      ruler.position.y = lerp(prev.m, s.m, ready) * unit;
      sum.scale.y = Math.max(0.0001, lerp(prev.l, s.l, ready) * unit);
      lanes.forEach((c) => {
        c.material = !reduced && t < 0.3 ? kit.pink : kit.blue;
      });
      if (at !== shown) {
        shown = at;
        readout.redraw();
      }
    },
  };
}

function countersExhibit(kit: Kit, fonts: Fonts, n: GroupedNumbers) {
  const root = new THREE.Group();
  const v2 = n.v2Wide;
  const g = n.groupedWide;
  const rows = [
    { label: "L2 sector hits", unit: "%", a: v2.l2, b: g.l2 },
    { label: "instructions executed", unit: " million", a: v2.instructions, b: g.instructions },
    { label: "DRAM throughput, share of the peak", unit: "%", a: v2.dram, b: g.dram },
    { label: "time of the launch", unit: " µs", a: v2.us, b: g.us },
  ];
  const barX = 0.36;
  const full = 0.4;
  const rowZ = (k: number) => -0.48 + k * 0.13;
  root.add(placed(washPlane(kit.palette.blue, 1, 0.5, 0.12), 0.5, 0.002, -0.3));
  const title = createCard(kit, 0.86, 0.045, (ctx, w, h) => pen(ctx, fonts, w, h)(`Nsight Compute, ${v2.rows} rows × ${v2.context} tokens: v2 (blue) against grouped (pink)`, 0.01, 0.7, 0.5, kit.palette.ink, true), -0.5);
  title.group.position.set(0.5, 0, -0.62);
  root.add(title.group);
  const bars = rows.flatMap((r, k) => {
    const max = Math.max(r.a, r.b);
    const card = createCard(kit, 0.28, 0.07, (ctx, w, h) => {
      const write = pen(ctx, fonts, w, h);
      write(r.label, 0.03, 0.32, 0.24, kit.palette.ink);
      write(`v2 ${fmt1(r.a)}${r.unit}`, 0.03, 0.62, 0.22, kit.palette.blue);
      write(`grouped ${fmt1(r.b)}${r.unit}`, 0.03, 0.9, 0.22, kit.palette.pink);
    }, -0.6);
    card.group.position.set(0.17, 0, rowZ(k) + 0.02);
    root.add(card.group);
    return [
      { mesh: kit.solid(new THREE.BoxGeometry(1, 0.02, 0.03), { material: kit.blue }), length: Math.max(0.004, (full * r.a) / max), z: rowZ(k), delay: k * 0.4 },
      { mesh: kit.solid(new THREE.BoxGeometry(1, 0.02, 0.03), { material: kit.pink }), length: Math.max(0.004, (full * r.b) / max), z: rowZ(k) + 0.045, delay: k * 0.4 + 0.2 },
    ];
  });
  for (const b of bars) {
    b.mesh.position.set(barX, 0.01, b.z);
    root.add(b.mesh);
  }
  root.add(noteCard(kit, fonts, "measured: one launch each after 3 warm-up launches, clocks locked and caches cold; each pair scaled to its larger value", 0.1));
  let time = 0;
  return {
    root,
    update: (dt: number, reduced: boolean) => {
      time = reduced ? 9 : (time + dt) % 9;
      const fade = reduced ? 1 : 1 - smooth(8.2, 8.9, time);
      for (const b of bars) {
        const length = Math.max(0.001, b.length * (reduced ? 1 : smooth(b.delay, b.delay + 1, time)) * fade);
        b.mesh.scale.x = length;
        b.mesh.position.x = barX + length / 2;
      }
    },
  };
}

function fillExhibit(kit: Kit, fonts: Fonts, n: GroupedNumbers) {
  const root = new THREE.Group();
  const { perSm, sms, slots } = n;
  const cols = Math.ceil(sms / 2);
  const smW = 0.064;
  const smD = 0.15;
  const gridX = 0.06;
  const rowZ = [-0.45, -0.28];
  const smCenter = (sm: number) => ({ x: gridX + (sm % cols) * 0.068 + smW / 2, z: rowZ[Math.floor(sm / cols)] });
  const slotAt = (j: number) => {
    const sm = j % sms;
    const k = Math.floor(j / sms) % perSm;
    const c = smCenter(sm);
    return { x: c.x + ((k % 2) - 0.5) * 0.03, z: c.z + (Math.floor(k / 2) - 1) * 0.045 };
  };
  root.add(placed(washPlane(kit.palette.blue, 1, 0.5, 0.14), 0.5, 0.002, -0.36));
  for (let sm = 0; sm < sms; sm++) {
    const c = smCenter(sm);
    root.add(placed(kit.solid(new THREE.BoxGeometry(smW, 0.008, smD)), c.x, 0.004, c.z));
  }
  const sockets: number[] = [];
  for (let j = 0; j < slots; j++) {
    const p = slotAt(j);
    const hw = 0.012;
    const hd = 0.019;
    const y = 0.0085;
    sockets.push(p.x - hw, y, p.z - hd, p.x + hw, y, p.z - hd, p.x + hw, y, p.z - hd, p.x + hw, y, p.z + hd, p.x + hw, y, p.z + hd, p.x - hw, y, p.z + hd, p.x - hw, y, p.z + hd, p.x - hw, y, p.z - hd);
  }
  const socketGeometry = new THREE.BufferGeometry();
  socketGeometry.setAttribute("position", new THREE.Float32BufferAttribute(sockets, 3));
  root.add(new THREE.LineSegments(socketGeometry, new THREE.LineDashedMaterial({ color: kit.palette.faint, dashSize: 0.004, gapSize: 0.003 })).computeLineDistances());
  const titleCard = createCard(kit, 0.62, 0.04, (ctx, w, h) => pen(ctx, fonts, w, h)(`${sms} SMs × ${perSm} slots = ${slots} blocks resident at once`, 0.01, 0.66, 0.5, kit.palette.ink), -0.5);
  titleCard.group.position.set(0.37, 0, -0.16);
  root.add(titleCard.group);

  const states = [
    { grouped: n.groupedNarrow, v2: n.v2Narrow },
    { grouped: n.groupedWide, v2: n.v2Wide },
  ];
  const most = Math.max(...states.map((s) => s.grouped.blocks));
  const blocks = new THREE.InstancedMesh(new THREE.BoxGeometry(0.022, 1, 0.034), kit.pink, most);
  blocks.castShadow = true;
  root.add(blocks);

  const railZ = 0.03;
  const stopX = [0.3, 0.7];
  const bar = kit.solid(new THREE.BoxGeometry(0.5, 0.016, 0.02));
  bar.position.set(0.5, 0.008, railZ);
  const ticks: number[] = [];
  for (const x of stopX) ticks.push(x, 0.017, railZ - 0.02, x, 0.017, railZ + 0.02);
  const tickGeometry = new THREE.BufferGeometry();
  tickGeometry.setAttribute("position", new THREE.Float32BufferAttribute(ticks, 3));
  const knob = new THREE.Mesh(new THREE.SphereGeometry(0.028, 28, 22), kit.pink);
  knob.castShadow = true;
  const stopCard = createCard(kit, 0.78, 0.036, (ctx, w, h) => {
    ctx.fillStyle = kit.palette.faint;
    ctx.font = `${h * 0.52}px ${fonts.sans}`;
    ctx.textAlign = "center";
    states.forEach((s, i) => ctx.fillText(`${s.grouped.rows} rows`, ((stopX[i] - 0.11) / 0.78) * w, h * 0.68));
    ctx.textAlign = "left";
  }, -0.6);
  stopCard.group.position.set(0.5, 0, railZ + 0.035);
  root.add(bar, new THREE.LineSegments(tickGeometry, new THREE.LineBasicMaterial({ color: kit.palette.ink })), knob, stopCard.group);

  let choice = 0;
  let held = false;
  let knobX = stopX[choice];
  const readout = createCard(kit, 0.66, 0.13, (ctx, w, h) => {
    const { grouped: g, v2 } = states[choice];
    const write = pen(ctx, fonts, w, h);
    write(`grouped: ${g.rows} rows × ${n.kvHeads} KV heads, every row at ${g.context} tokens`, 0.03, 0.2, 0.15, kit.palette.faint);
    write(`${fmt(g.blocks)} blocks · ${g.waves} waves`, 0.03, 0.54, 0.3, kit.palette.ink, true);
    write(`warps active ${g.warps}%, v2 ${v2.warps}% with ${fmt(v2.blocks)} blocks`, 0.03, 0.85, 0.15, kit.palette.pink);
  });
  readout.group.position.set(0.5, 0, 0.2);
  root.add(readout.group);
  root.add(noteCard(kit, fonts, "measured with Nsight Compute; where each block lands and how long it runs are a sketch", 0.36, 0.7));

  const dummy = new THREE.Object3D();
  const launch = 0.9;
  const run = 1.6;
  const hop = 0.8;
  let time = 0;
  const total = () => launch + run + (states[choice].grouped.blocks > slots ? hop + run : 0) + 1.6;
  const layout = (reduced: boolean) => {
    const count = states[choice].grouped.blocks;
    const two = count > slots;
    const t = reduced ? launch : time;
    const grow = smooth(0, launch, t);
    const left1 = 1 - smooth(launch, launch + run, t);
    const hopT = smooth(launch + run, launch + run + hop, t);
    const left2 = 1 - smooth(launch + run + hop, launch + 2 * run + hop, t);
    const height = 0.05;
    for (let i = 0; i < most; i++) {
      let scale = 0.0001;
      let x = 0;
      let z = 0;
      let y = 0.009;
      if (i < count && i < slots) {
        const p = slotAt(i);
        x = p.x;
        z = p.z;
        scale = Math.max(0.0001, height * grow * left1);
      } else if (i < count && two) {
        const q = i - slots;
        const from = { x: 0.07 + q * 0.0086, z: -0.085 };
        const to = slotAt(q);
        x = lerp(from.x, to.x, hopT);
        z = lerp(from.z, to.z, hopT);
        y = 0.009 + Math.sin(hopT * Math.PI) * 0.06;
        scale = Math.max(0.0001, height * grow * (hopT < 1 ? 0.5 : left2));
      }
      dummy.position.set(x, y + scale / 2, z);
      if (i < count) dummy.scale.set(1, scale, 1);
      else dummy.scale.set(0.0001, 0.0001, 0.0001);
      dummy.updateMatrix();
      blocks.setMatrixAt(i, dummy.matrix);
    }
    blocks.instanceMatrix.needsUpdate = true;
  };
  const setChoice = (next: number) => {
    if (next === choice) return;
    choice = next;
    time = 0;
    readout.redraw();
  };
  knob.position.set(stopX[choice], 0.044, railZ);
  layout(false);
  return {
    root,
    knob,
    setHeld: (value: boolean) => {
      held = value;
      if (!value) knobX = stopX[choice];
    },
    drag: (x: number) => {
      knobX = Math.min(stopX[1], Math.max(stopX[0], x));
      setChoice(Math.abs(knobX - stopX[0]) < Math.abs(knobX - stopX[1]) ? 0 : 1);
    },
    update: (dt: number, reduced: boolean) => {
      const target = held ? knobX : stopX[choice];
      knob.position.set(knob.position.x + (target - knob.position.x) * Math.min(1, dt * 8), 0.044, railZ);
      if (!reduced) time = (time + dt) % total();
      layout(reduced);
    },
  };
}

function ruleExhibit(kit: Kit, fonts: Fonts, n: GroupedNumbers) {
  const root = new THREE.Group();
  const { ratio, ruleBatches } = n;
  const longest = Math.max(...ruleBatches.flatMap((b) => b.contexts));
  const panelX = [0.06, 0.54];
  const panelW = 0.4;
  const unit = 0.005;
  root.add(placed(washPlane(kit.palette.pink, 1, 0.5, 0.1), 0.5, 0.002, -0.3));
  const title = createCard(kit, 0.86, 0.045, (ctx, w, h) => pen(ctx, fonts, w, h)(`the sum of the contexts (blue) against ${ratio} times the longest (pink)`, 0.01, 0.7, 0.55, kit.palette.ink, true), -0.5);
  title.group.position.set(0.5, 0, -0.62);
  root.add(title.group);
  const grows: { mesh: THREE.Object3D; length: number; x: number; delay: number }[] = [];
  const rises: { pivot: THREE.Group; height: number; delay: number }[] = [];
  ruleBatches.forEach((b, j) => {
    const x0 = panelX[j];
    b.contexts.forEach((c, i) => {
      const mesh = kit.solid(new THREE.BoxGeometry(1, 0.008, 0.012), { material: kit.blue, edges: false });
      mesh.position.set(x0, 0.004, -0.52 + i * 0.016);
      root.add(mesh);
      grows.push({ mesh, length: Math.max(0.004, (panelW * c) / longest), x: x0, delay: 0.2 + i * 0.03 });
    });
    const column = (x: number, height: number, material: THREE.Material, delay: number) => {
      const pivot = new THREE.Group();
      const body = kit.solid(new THREE.BoxGeometry(0.05, 1, 0.05), { material });
      body.position.y = 0.5;
      pivot.add(body);
      pivot.position.set(x, 0, -0.2);
      pivot.scale.y = 0.0001;
      root.add(pivot);
      rises.push({ pivot, height, delay });
    };
    column(x0 + 0.1, b.sumOverLongest * unit, kit.blue, 1.4);
    column(x0 + 0.2, ratio * unit, kit.pink, 1.8);
    const pick = b.sumOverLongest >= ratio ? "grouped" : "v2";
    const card = createCard(kit, 0.42, 0.1, (ctx, w, h) => {
      const write = pen(ctx, fonts, w, h);
      write(b.title, 0.03, 0.26, 0.2, kit.palette.ink);
      write(`sum / longest = ${b.sumOverLongest.toFixed(1)}: the rule picks ${pick}`, 0.03, 0.56, 0.2, kit.palette.pink, true);
      write(`v2 ${fmt1(b.v2)} µs · grouped ${fmt1(b.grouped)} µs`, 0.03, 0.86, 0.19, kit.palette.faint);
    }, -0.6);
    card.group.position.set(x0 + 0.2, 0, -0.06);
    root.add(card.group);
  });
  root.add(noteCard(kit, fonts, "context bars and columns drawn to scale from the contexts (calculated); times measured in the bench loop", 0.16));
  root.add(noteCard(kit, fonts, "a grouped block walks its own row, so the longest row sets the time of the launch", 0.24));
  const loop = 7;
  let time = 0;
  return {
    root,
    update: (dt: number, reduced: boolean) => {
      time = reduced ? 5 : (time + dt) % loop;
      const fade = reduced ? 1 : 1 - smooth(6.3, 6.9, time);
      for (const g of grows) {
        const length = Math.max(0.001, g.length * (reduced ? 1 : smooth(g.delay, g.delay + 0.6, time)) * fade);
        g.mesh.scale.x = length;
        g.mesh.position.x = g.x + length / 2;
      }
      for (const r of rises) r.pivot.scale.y = Math.max(0.0001, r.height * (reduced ? 1 : smooth(r.delay, r.delay + 0.8, time)) * fade);
    },
  };
}

function stepExhibit(kit: Kit, fonts: Fonts, n: GroupedNumbers) {
  const root = new THREE.Group();
  const rows = n.stepRows;
  const max = Math.max(...rows.map((r) => r.v2Us));
  const barX = 0.3;
  const full = 0.46;
  const rowZ = (i: number) => -0.5 + i * 0.1;
  root.add(placed(washPlane(kit.palette.blue, 1, 0.5, 0.12), 0.5, 0.002, -0.3));
  const title = createCard(kit, 0.86, 0.045, (ctx, w, h) => pen(ctx, fonts, w, h)("attention, GPU µs per decode step: v2 (blue) against grouped (pink)", 0.01, 0.7, 0.55, kit.palette.ink, true), -0.5);
  title.group.position.set(0.5, 0, -0.63);
  root.add(title.group);
  const bars = rows.flatMap((r, i) => {
    const card = createCard(kit, 0.2, 0.06, (ctx, w, h) => {
      const write = pen(ctx, fonts, w, h);
      write(`max batch ${r.batch}`, 0.04, 0.42, 0.34, kit.palette.ink, true);
      const gain = gainPct(r);
      write(`tokens/s ${gain >= 0 ? "+" : ""}${gain}%`, 0.04, 0.86, 0.28, kit.palette.pink);
    }, -0.6);
    card.group.position.set(0.15, 0, rowZ(i) + 0.01);
    root.add(card.group);
    const values = createCard(kit, 0.2, 0.05, (ctx, w, h) => {
      const write = pen(ctx, fonts, w, h);
      write(`v2 ${fmt(r.v2Us)}`, 0.04, 0.42, 0.34, kit.palette.blue);
      write(`grouped ${fmt(r.groupedUs)}`, 0.04, 0.88, 0.34, kit.palette.pink);
    }, -0.6);
    values.group.position.set(0.88, 0, rowZ(i) + 0.01);
    root.add(values.group);
    return [
      { mesh: kit.solid(new THREE.BoxGeometry(1, 0.02, 0.026), { material: kit.blue }), length: (full * r.v2Us) / max, z: rowZ(i), delay: i * 0.25 },
      { mesh: kit.solid(new THREE.BoxGeometry(1, 0.02, 0.026), { material: kit.pink }), length: (full * r.groupedUs) / max, z: rowZ(i) + 0.035, delay: i * 0.25 + 0.15 },
    ];
  });
  for (const b of bars) {
    b.mesh.position.set(barX, 0.01, b.z);
    root.add(b.mesh);
  }
  const share = n.gemm64;
  const shareCard = createCard(kit, 0.86, 0.07, (ctx, w, h) => {
    const write = pen(ctx, fonts, w, h);
    write(`at max batch 64 the GEMMs are now ${share}% of the busy time`, 0.02, 0.42, 0.34, kit.palette.ink, true);
    write("the next gain for a wide step comes from fewer bytes per weight, not from attention", 0.02, 0.84, 0.24, kit.palette.faint);
  }, -0.5);
  shareCard.group.position.set(0.5, 0, 0.04);
  root.add(shareCard.group);
  const gemmBar = kit.solid(new THREE.BoxGeometry(1, 0.016, 0.03), { material: kit.blue });
  gemmBar.position.set(0.07, 0.008, 0.2);
  root.add(gemmBar);
  root.add(noteCard(kit, fonts, "measured: nsys GPU µs per decode step (eager); tokens/s with CUDA Graphs, median of 3 runs; 64-token prompts", 0.3));
  let time = 0;
  return {
    root,
    update: (dt: number, reduced: boolean) => {
      time = reduced ? 9 : (time + dt) % 10;
      const fade = reduced ? 1 : 1 - smooth(9.2, 9.9, time);
      for (const b of bars) {
        const length = Math.max(0.001, b.length * (reduced ? 1 : smooth(b.delay, b.delay + 1, time)) * fade);
        b.mesh.scale.x = length;
        b.mesh.position.x = barX + length / 2;
      }
      const g = Math.max(0.001, 0.86 * (share / 100) * (reduced ? 1 : smooth(2.4, 3.6, time)) * fade);
      gemmBar.scale.x = g;
      gemmBar.position.x = 0.07 + g / 2;
    },
  };
}

export function createGroupedModel(kit: Kit, fonts: Fonts, numbers: GroupedNumbers): BookModel {
  const shared = groupExhibit(kit, fonts, numbers);
  const softmax = softmaxExhibit(kit, fonts, numbers);
  const counters = countersExhibit(kit, fonts, numbers);
  const fill = fillExhibit(kit, fonts, numbers);
  const rule = ruleExhibit(kit, fonts, numbers);
  const step = stepExhibit(kit, fonts, numbers);
  return {
    exhibits: [shared.root, softmax.root, counters.root, fill.root, rule.root, step.root],
    handles: [fill.knob],
    dragStart: () => fill.setHeld(true),
    drag: (x) => fill.drag(x),
    dragEnd: () => fill.setHeld(false),
    enter: (stop) => {
      if (stop === GROUPED_STOP.shared) shared.setMode("v2");
      if (stop === GROUPED_STOP.block || stop === GROUPED_STOP.tile) shared.setMode("grouped");
    },
    update: (dt, exhibit, _stop, reduced) => {
      if (exhibit === 0) shared.update(dt, reduced);
      if (exhibit === 1) softmax.update(dt, reduced);
      if (exhibit === 2) counters.update(dt, reduced);
      if (exhibit === 3) fill.update(dt, reduced);
      if (exhibit === 4) rule.update(dt, reduced);
      if (exhibit === 5) step.update(dt, reduced);
    },
  };
}
