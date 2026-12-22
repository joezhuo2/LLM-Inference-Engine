import * as THREE from "three";
import { groupedAboutSizes } from "@/components/kernels/grouped-attention/about";
import type { BookModel } from "../book-scene";
import { createCard, type Kit, washPlane } from "../ink";
import type { Fonts } from "../typeset";

const { heads, kvHeads, group, warp } = groupedAboutSizes;
const LEFT = 0.1;
const WIDTH = 0.8;
const Q_W = WIDTH / heads;
const G_W = WIDTH / kvHeads;
const Q_Z = -0.42;
const KV_Z = -0.3;
const BLOCK_Z = -0.15;
const SEND = 1.4;
const WORK = 1.6;
const FADE = 0.6;

const smooth = (a: number, b: number, x: number) => {
  const t = Math.min(1, Math.max(0, (x - a) / (b - a)));
  return t * t * (3 - 2 * t);
};
const approach = (value: number, goal: number, dt: number, reduced: boolean) => (reduced ? goal : value + (goal - value) * Math.min(1, dt * 4));
const lerp = (a: number, b: number, t: number) => a + (b - a) * t;

type Pen = (text: string, x: number, y: number, size: number, color: string, serif?: boolean) => void;
const pen =
  (ctx: CanvasRenderingContext2D, fonts: Fonts, w: number, h: number): Pen =>
  (text, x, y, size, color, serif = false) => {
    ctx.fillStyle = color;
    ctx.font = `${h * size}px ${serif ? fonts.serif : fonts.sans}`;
    ctx.fillText(text, w * x, h * y);
  };

const qX = (i: number) => LEFT + i * Q_W + Q_W / 2;
const kvX = (g: number) => LEFT + g * G_W + G_W / 2;

export function createGroupedAboutModel(kit: Kit, fonts: Fonts): BookModel {
  const root = new THREE.Group();
  const wash = washPlane(kit.palette.blue, 1, 0.5, 0.12);
  wash.position.set(0.5, 0.002, -0.3);
  root.add(wash);

  const title = createCard(kit, 0.86, 0.08, (ctx, w, h) => {
    const write = pen(ctx, fonts, w, h);
    write(`grouped-query attention: ${group} query heads share one head of keys and values`, 0.03, 0.42, 0.3, kit.palette.ink, true);
    write(`warp: ${warp} threads of a block that run in step`, 0.03, 0.84, 0.24, kit.palette.faint);
  });
  title.group.position.set(0.5, 0, -0.57);
  root.add(title.group);

  for (let i = 0; i < heads; i++) {
    const cube = kit.solid(new THREE.BoxGeometry(Q_W * 0.8, 0.016, 0.03), { material: Math.floor(i / group) % 2 ? kit.blue : kit.pink });
    cube.position.set(qX(i), 0.008, Q_Z);
    root.add(cube);
  }
  const wires: number[] = [];
  for (let i = 0; i < heads; i++) wires.push(qX(i), 0.004, Q_Z + 0.016, kvX(Math.floor(i / group)), 0.004, KV_Z - 0.026);
  const wireGeometry = new THREE.BufferGeometry();
  wireGeometry.setAttribute("position", new THREE.Float32BufferAttribute(wires, 3));
  root.add(new THREE.LineSegments(wireGeometry, new THREE.LineBasicMaterial({ color: kit.palette.faint })));
  for (let g = 0; g < kvHeads; g++) {
    const slab = kit.solid(new THREE.BoxGeometry(G_W - 0.04, 0.02, 0.05));
    slab.position.set(kvX(g), 0.01, KV_Z);
    root.add(slab);
  }

  const label = (x: number, z: number, width: number, text: string) => {
    const card = createCard(kit, width, 0.03, (ctx, w, h) => pen(ctx, fonts, w, h)(text, 0.01, 0.7, 0.55, kit.palette.faint), -0.7);
    card.group.position.set(x, 0, z);
    root.add(card.group);
  };
  label(0.42, Q_Z - 0.04, 0.64, `${heads} query heads, one row's token`);
  label(0.42, KV_Z + 0.045, 0.64, `${kvHeads} KV heads in the paged cache, one copy each`);

  const v2Blocks = Array.from({ length: heads }, (_, i) => {
    const pivot = new THREE.Group();
    const body = kit.solid(new THREE.BoxGeometry(Q_W * 0.75, 0.03, 0.04), { material: kit.blue });
    body.position.y = 0.015;
    pivot.add(body);
    pivot.position.set(qX(i), 0, BLOCK_Z);
    root.add(pivot);
    return { pivot, mesh: body.children[0] as THREE.Mesh };
  });
  const groupedBlocks = Array.from({ length: kvHeads }, (_, g) => {
    const pivot = new THREE.Group();
    const body = kit.solid(new THREE.BoxGeometry(G_W - 0.04, 0.012, 0.08), { edges: true });
    body.position.y = 0.006;
    pivot.add(body);
    const warps = Array.from({ length: group }, (_, w) => {
      const slab = new THREE.Mesh(new THREE.BoxGeometry((G_W - 0.06) / group - 0.003, 0.014, 0.06), kit.blue);
      slab.position.set(-(G_W - 0.06) / 2 + ((w + 0.5) * (G_W - 0.06)) / group, 0.019, 0);
      slab.castShadow = true;
      pivot.add(slab);
      return slab;
    });
    pivot.position.set(kvX(g), 0, BLOCK_Z);
    root.add(pivot);
    return { pivot, warps };
  });

  const packets = Array.from({ length: heads }, () => {
    const p = new THREE.Mesh(new THREE.BoxGeometry(0.014, 0.014, 0.014), kit.pink);
    p.castShadow = true;
    p.visible = false;
    root.add(p);
    return p;
  });

  let grouped = false;
  const readout = createCard(kit, 0.86, 0.1, (ctx, w, h) => {
    const write = pen(ctx, fonts, w, h);
    if (grouped) {
      write(`grouped: ${kvHeads} blocks, one per KV head`, 0.03, 0.36, 0.3, kit.palette.pink, true);
      write(`each block reads its KV head once into shared memory, then ${group} warps share it`, 0.03, 0.64, 0.21, kit.palette.ink);
      write(`${kvHeads} reads instead of ${heads}, and ${group} times fewer blocks to fill the GPU with`, 0.03, 0.9, 0.21, kit.palette.ink);
    } else {
      write(`v2: ${heads} blocks, one per query head`, 0.03, 0.36, 0.3, kit.palette.pink, true);
      write(`every block reads its group's keys and values for itself`, 0.03, 0.64, 0.21, kit.palette.ink);
      write(`${heads} reads of ${kvHeads} KV heads: each is read ${group} times`, 0.03, 0.9, 0.21, kit.palette.ink);
    }
  });
  readout.group.position.set(0.5, 0, 0.0);
  root.add(readout.group);

  const railZ = 0.17;
  const stopX = [0.3, 0.7];
  const rail = kit.solid(new THREE.BoxGeometry(stopX[1] - stopX[0] + 0.04, 0.016, 0.02));
  rail.position.set(0.5, 0.008, railZ);
  const ticks: number[] = [];
  stopX.forEach((x) => ticks.push(x, 0.017, railZ - 0.018, x, 0.017, railZ + 0.018));
  const tickGeometry = new THREE.BufferGeometry();
  tickGeometry.setAttribute("position", new THREE.Float32BufferAttribute(ticks, 3));
  const knob = new THREE.Mesh(new THREE.SphereGeometry(0.028, 28, 22), kit.pink);
  knob.castShadow = true;
  knob.position.set(stopX[0], 0.045, railZ);
  const railCard = createCard(kit, 0.78, 0.045, (ctx, w, h) => {
    const write = pen(ctx, fonts, w, h);
    ctx.textAlign = "center";
    ["v2", "grouped"].forEach((c, i) => write(c, (stopX[i] - 0.11) / 0.78, 0.7, 0.5, kit.palette.faint));
    ctx.textAlign = "left";
  });
  railCard.group.position.set(0.5, 0, railZ + 0.06);
  const note = createCard(kit, 0.86, 0.04, (ctx, w, h) => {
    pen(ctx, fonts, w, h)(`illustrative: one row of TinyLlama's attention, ${heads} query heads in ${kvHeads} groups of ${group}; times not to scale`, 0.03, 0.7, 0.5, kit.palette.faint);
  });
  note.group.position.set(0.5, 0, 0.36);
  root.add(rail, new THREE.LineSegments(tickGeometry, new THREE.LineBasicMaterial({ color: kit.palette.ink })), knob, railCard.group, note.group);

  const cycle = SEND + WORK + FADE;
  let time = 0;
  let show = 0;
  const setGrouped = (next: boolean) => {
    if (next === grouped) return;
    grouped = next;
    time = 0;
    readout.redraw();
  };

  let held = false;
  let knobX = knob.position.x;
  return {
    exhibits: [root],
    handles: [knob],
    dragStart: () => {
      held = true;
    },
    drag: (x) => {
      knobX = Math.min(stopX[1], Math.max(stopX[0], x));
      setGrouped(knobX > (stopX[0] + stopX[1]) / 2);
    },
    dragEnd: () => {
      held = false;
    },
    enter: () => {
      time = 0;
    },
    update: (dt, _exhibit, _stop, reduced) => {
      knob.position.x = held ? knobX : approach(knob.position.x, stopX[grouped ? 1 : 0], dt * 0.7, reduced);
      show = approach(show, grouped ? 1 : 0, dt * 0.8, reduced);
      v2Blocks.forEach((b) => {
        b.pivot.scale.y = Math.max(0.0001, 1 - show);
        b.pivot.visible = show < 0.99;
      });
      groupedBlocks.forEach((b) => {
        b.pivot.scale.y = Math.max(0.0001, show);
        b.pivot.visible = show > 0.01;
      });

      time = reduced ? SEND + WORK / 2 : (time + dt) % cycle;
      const fade = reduced ? 1 : 1 - smooth(cycle - FADE, cycle, time);
      const count = grouped ? kvHeads : heads;
      packets.forEach((p, i) => {
        if (i >= count) {
          p.visible = false;
          return;
        }
        const g = grouped ? i : Math.floor(i / group);
        const toX = grouped ? kvX(i) : qX(i);
        const start = grouped ? 0.1 * i : 0.03 * i;
        const go = reduced ? 1 : smooth(start, start + SEND * 0.6, time);
        p.visible = !reduced && go > 0 && go < 1;
        p.position.set(lerp(kvX(g), toX, go), 0.03 + Math.sin(go * Math.PI) * 0.05, lerp(KV_Z, BLOCK_Z, go));
      });

      const work = (reduced ? 0.5 : smooth(SEND, SEND + WORK, time)) * fade;
      groupedBlocks.forEach((b) =>
        b.warps.forEach((w, j) => {
          w.material = grouped && work > (j + 0.5) / (group + 1) * 0.6 && work < 0.98 ? kit.pink : kit.blue;
        }),
      );
      v2Blocks.forEach((b, i) => {
        const lit = !grouped && work > 0.05 + (i % group) * 0.01 && work < 0.98;
        b.mesh.material = lit ? kit.pink : kit.blue;
      });
    },
  };
}
