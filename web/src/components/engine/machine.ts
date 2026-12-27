import * as THREE from "three";
import { bucketScene, expertsScene, groupedScene, mappedScene, type Metric, streamedScene, sweepScene } from "@/content/build-log";
import { gemmOps, roofline } from "@/content/kernels/gemm";
import { spec } from "@/content/kernels/speculative-decoding";
import { ceilings, modelShape } from "@/lib/data";
import type { Trace } from "@/lib/trace";
import { clamp01, type Frame, hash, type Kit, mix, smooth, type Tone, type V3 } from "./kit";
import { entries, FINAL, S } from "./steps";

const TAU = Math.PI * 2;
const { layers: LAYERS } = modelShape();
const COLS = 8;
const FRONT = 16;
const PITCH = 0.13;
const colX = (c: number) => -0.95 + (c % COLS) * 0.42;
const colZ = (c: number) => (c < COLS ? 0.36 : -0.32);
const wheelY = (l: number) => 1 + (LAYERS - 1 - l) * PITCH;
const slotY = (k: number) => 0.68 + k * 0.56;
const RACK_X = -1.9;
const metricAt = (i: number): Metric | undefined => entries[i].metric;
const firstNumber = (i: number) => {
  const m = metricAt(i);
  return m?.kind === "value" ? Number(m.value.replace(/,/g, "").match(/[\d.]+/)?.[0] ?? 0) : 0;
};
const barsAt = (i: number) => {
  const m = metricAt(i);
  if (m?.kind !== "bars") throw new Error(`engine: step ${i} has no bars`);
  return m;
};
const PLATES = firstNumber(S.check);
const SHELVES = 3;
const PER_SHELF = Math.ceil(PLATES / SHELVES);
const ladder = bucketScene.ladders[1].sizes;
const coarse = new Set(bucketScene.ladders[0].sizes);
const RANK = 16;
const maxBatch = Number(sweepScene.points[sweepScene.points.length - 1].batch);
const BACK = (maxBatch - FRONT) / RANK;
const KEEP = (Number(sweepScene.knee) - FRONT) / RANK;
const SENTENCE = "The capital of France is Paris.";
const QUESTION = "What is the capital of France?";

type Ease = { a?: number; b?: number };
type Move = { o: THREE.Object3D; step: number; bench: boolean; base: THREE.Vector3; turn: THREE.Euler; in: number; from: V3; spin: V3; a: number; b: number; out: number; to: V3; stay: boolean; oa: number; ob: number };
type PutOptions = Ease & { from?: V3; spin?: V3; out?: number; to?: V3; stay?: boolean; oa?: number; ob?: number };
export type Anchor = { box: THREE.Box3; in: number; out: number };

const BEADS = 900;
const watch = () => {
  let last: number[] = [];
  return (...now: number[]) => {
    if (now.length === last.length && now.every((v, i) => v === last[i])) return false;
    last = now;
    return true;
  };
};
const at = (T: number, step: number, a = 0, b = 1) => smooth((T - (step - 1) - a) / (b - a));
const frac = (x: number) => x - Math.floor(x);
const UP: V3 = [0, 7, 0];
const DOWN: V3 = [0, -3.4, 0];

export class Machine {
  readonly root = new THREE.Group();
  readonly anchors = new Map<string, Anchor>();
  private moves: Move[] = [];
  private ticks: ((T: number, time: number, on: (step: number) => number) => void)[] = [];
  private beads: THREE.InstancedMesh;
  private bead = 0;
  private tint = 0;
  private moved = true;
  private shifted = watch();
  private m = new THREE.Matrix4();
  private q = new THREE.Quaternion();
  private e = new THREE.Euler();
  private p = new THREE.Vector3();
  private s = new THREE.Vector3();
  private c = new THREE.Color();
  private lift: THREE.Group;
  private lines = { T: { value: 0 }, tint: { value: new THREE.Color() }, strength: { value: 0 } };
  readonly courier: THREE.Vector3[] = [];

  constructor(private kit: Kit, private trace: Trace | null) {
    this.beads = kit.many(this.root, kit.box(1, 1, 1, 0.14), "enamel", BEADS);
    this.lift = this.live(new THREE.Group());
    this.root.add(this.lift);
  }

  *assemble() {
    const { kit } = this;
    for (const part of [this.store, this.addingRacks, this.paperModel, this.frame, this.press, this.plates, this.cutter, this.cartridges, this.columns, this.printer, this.dial, this.pool, this.tickets, this.shaft, this.recorder, this.chains, this.roof, this.roll, this.gate, this.backRanks, this.tiles, this.copyArm, this.shards, this.coins, this.bigModels, this.reference, ...[S.baseline, S.llama, S.sweep, S.servers].map((step) => () => this.bench(step)), this.feed]) {
      const known = new Set(this.root.children);
      part.call(this);
      for (const o of this.root.children) if (!known.has(o) && o instanceof THREE.Group) kit.fuse(o);
      yield;
    }
    kit.fuse(this.lift);
    yield;
    this.drawing();
    this.root.traverse((o) => {
      if (o.userData.live) return;
      o.updateMatrix();
      o.matrixAutoUpdate = false;
    });
  }

  ink(color: string) {
    this.lines.tint.value.set(color);
    this.tint++;
  }

  sketch(strength: number) {
    this.lines.strength.value = strength;
  }

  private anchor(name: string, at: V3, size: V3, from: number, out = Infinity) {
    this.anchors.set(name, { box: new THREE.Box3().setFromCenterAndSize(new THREE.Vector3(...at), new THREE.Vector3(...size)), in: from, out });
  }

  private group(at: V3 = [0, 0, 0], parent: THREE.Object3D = this.root) {
    const g = new THREE.Group();
    g.position.set(...at);
    parent.add(g);
    return g;
  }

  private put<T extends THREE.Object3D>(o: T, step: number, { from = UP, spin = [0, 0, 0], a = 0, b = 1, out = Infinity, to = UP, stay = false, oa = 0, ob = 0.8 }: PutOptions = {}): T {
    this.moves.push({ o, step, bench: false, base: o.position.clone(), turn: o.rotation.clone(), in: step, from, spin, a, b, out, to, stay, oa, ob });
    return o;
  }

  private live<T extends THREE.Object3D>(o: T): T {
    o.userData.live = true;
    return o;
  }

  private emit(x: number, y: number, z: number, sx: number, sy: number, sz: number, color: THREE.Color, turn = 0) {
    if (this.bead >= BEADS || sx <= 0.001) return;
    this.set(this.beads, this.bead++, x, y, z, sx, sy, sz, 0, turn, 0);
    this.beads.setColorAt(this.bead - 1, color);
  }

  private set(mesh: THREE.InstancedMesh, i: number, x: number, y: number, z: number, sx = 1, sy = 1, sz = 1, rx = 0, ry = 0, rz = 0) {
    if (sx === 0) sy = sz = 0;
    if (!rx && !rz) {
      const [cos, sin] = ry ? [Math.cos(ry), Math.sin(ry)] : [1, 0];
      const m = mesh.instanceMatrix.array;
      const o = i * 16;
      m[o] = cos * sx;
      m[o + 2] = -sin * sx;
      m[o + 5] = sy;
      m[o + 8] = sin * sz;
      m[o + 10] = cos * sz;
      m[o + 12] = x;
      m[o + 13] = y;
      m[o + 14] = z;
      m[o + 15] = 1;
      m[o + 1] = m[o + 3] = m[o + 4] = m[o + 6] = m[o + 7] = m[o + 9] = m[o + 11] = 0;
      return;
    }
    this.q.setFromEuler(this.e.set(rx, ry, rz));
    mesh.setMatrixAt(i, this.m.compose(this.p.set(x, y, z), this.q, this.s.set(sx, sy, sz)));
  }

  private flush(...meshes: THREE.InstancedMesh[]) {
    for (const mesh of meshes) mesh.instanceMatrix.needsUpdate = true;
    this.paint(...meshes);
  }

  private paint(...meshes: THREE.InstancedMesh[]) {
    for (const mesh of meshes) mesh.instanceColor!.needsUpdate = true;
  }

  private settle(...meshes: THREE.InstancedMesh[]) {
    for (const mesh of meshes) {
      mesh.frustumCulled = true;
      mesh.boundingSphere = null;
    }
    this.flush(...meshes);
  }

  update(T: number, time: number, rewind = false) {
    this.bead = 0;
    this.lines.T.value = T;
    const on = (step: number) => (rewind ? 0 : clamp01(1.12 - Math.abs(T - step) * 2.6));
    this.lift.position.y = -0.3 * (1 - at(T, S.frame, 0, 0.5));
    this.moved = this.shifted(T, rewind ? 1 : 0);
    if (this.moved) for (const m of this.moves) {
      const p = m.in < 0 ? 1 : smooth((T - (m.in - 1) - m.a) / (m.b - m.a));
      const q = m.out === Infinity ? 0 : smooth((T - (m.out - 1) - m.oa) / (m.ob - m.oa));
      m.o.visible = p > 0.0005 && (m.stay || q < 0.9995) && !(rewind && m.bench);
      if (!m.o.visible) continue;
      const r = 1 - p;
      m.o.position.set(m.base.x + m.from[0] * r + m.to[0] * q, m.base.y + m.from[1] * r + m.to[1] * q, m.base.z + m.from[2] * r + m.to[2] * q);
      m.o.rotation.set(m.turn.x + m.spin[0] * r, m.turn.y + m.spin[1] * r, m.turn.z + m.spin[2] * r);
      m.o.updateMatrix();
    }
    for (const tick of this.ticks) tick(T, time, on);
    this.courier.forEach((v, i) => {
      const s = 0.2 * (1 - i / this.courier.length);
      this.emit(v.x, v.y, v.z, s, s, s, i ? this.kit.color.blue : this.kit.color.pink, time * 2);
    });
    this.beads.count = this.bead;
    this.beads.instanceMatrix.addUpdateRange(0, this.bead * 16);
    this.beads.instanceColor!.addUpdateRange(0, this.bead * 3);
    this.flush(this.beads);
  }

  private store() {
    const { kit } = this;
    const g = this.group([-4.2, 0, 0], this.lift);
    for (const x of [-1.2, 1.2]) for (const z of [-0.72, 0.72]) kit.mesh(g, kit.box(0.09, 4.2, 0.09), "dark", [x, 2.4, z]);
    for (const y of [0.36, 2.18, 2.94, 3.7, 4.46]) kit.mesh(g, kit.box(2.5, 0.05, 1.52), "enamel", [0, y, 0]);
    kit.mesh(g, kit.box(2.4, 4.1, 0.03), "enamel", [0, 2.4, -0.74]);
    kit.mesh(g, kit.box(0.96, 0.18, 0.03), "dark", [0, 4.46, 0.78]);
    kit.fuse(g);
    kit.text(g, "GPU memory", 0.1, [0, 4.46, 0.8], { color: "#f2eee4" });
    this.anchor("store", [-4.2, 2.4, 0], [2.5, 4.3, 1.5], S.store);
    this.anchor("plates", [-4.2, 3.3, 0], [2.4, 2.2, 1.4], S.load);

    const bus = this.group([-2.62, 2.5, 0], this.lift);
    for (const y of [-0.13, 0.13]) for (const z of [-0.3, 0.3]) kit.mesh(bus, kit.rod(0.035, 0.86), "steel", [0, y, z], [0, 0, Math.PI / 2]);
    for (const x of [-0.36, 0.36]) kit.mesh(bus, kit.box(0.07, 0.42, 0.8), "dark", [x, 0, 0]);
    kit.fuse(bus);

    const gauge = this.group([-2.62, 3.36, 0.62], this.lift);
    kit.mesh(gauge, kit.rod(0.035, 0.75), "steel", [0, -0.5, -0.12]);
    kit.mesh(gauge, kit.rod(0.42, 0.14, 48), "dark", [0, 0, 0], [Math.PI / 2, 0, 0]);
    kit.mesh(gauge, kit.rod(0.37, 0.15, 48), "enamel", [0, 0, 0.01], [Math.PI / 2, 0, 0]);
    const value = metricAt(S.store);
    const tick = kit.canvas(256, 256, (c, w) => {
      c.translate(w / 2, w / 2);
      c.strokeStyle = "#2b2a24";
      for (let i = 0; i <= 30; i++) {
        const a = -Math.PI * 1.25 + (i / 30) * Math.PI * 1.5;
        const inner = i % 5 ? 104 : 92;
        c.lineWidth = i % 5 ? 2 : 4;
        c.beginPath();
        c.moveTo(Math.cos(a) * inner, Math.sin(a) * inner);
        c.lineTo(Math.cos(a) * 114, Math.sin(a) * 114);
        c.stroke();
      }
      c.fillStyle = "#2b2a24";
      c.textAlign = "center";
      c.font = `600 38px ${kit.fonts.mono}`;
      c.fillText(value?.kind === "value" ? value.value.split(" ")[0] : "", 0, 66);
      c.font = `500 24px ${kit.fonts.mono}`;
      c.fillText("GB/s", 0, 94);
    });
    const face = kit.ink.clone();
    face.map = tick;
    const plane = new THREE.Mesh(new THREE.PlaneGeometry(0.72, 0.72), face);
    plane.position.z = 0.092;
    gauge.add(plane);
    const needle = this.live(this.group([0, 0, 0.11], gauge));
    kit.mesh(needle, kit.box(0.025, 0.3, 0.02), "pink", [0, 0.11, 0]);
    kit.mesh(gauge, kit.rod(0.045, 0.06), "dark", [0, 0, 0.11], [Math.PI / 2, 0, 0]);
    this.anchor("gauge", [-2.62, 3.36, 0.7], [0.86, 0.86, 0.4], S.store);

    const die = this.group([RACK_X, 0.36, 0], this.lift);
    kit.mesh(die, kit.box(0.92, 0.07, 1.2), "dark");
    kit.mesh(die, kit.box(0.5, 0.06, 0.62), "steel", [0, 0.06, 0]);

    this.ticks.push((T, time, on) => {
      const w = on(S.store);
      const flow = Math.max(w, 0.5 * at(T, S.kernels));
      needle.rotation.z = mix(2.2, -1.5, clamp01(at(T, S.store, -0.2, 0.9)) * (0.98 + 0.02 * Math.sin(time * 5)));
      const n = 16;
      for (let i = 0; i < n; i++) {
        const t = frac(time * 0.42 + i / n);
        const y = this.lift.position.y + 2.5 + (T < S.kernels - 0.5 ? -smooth((t - 0.62) / 0.38) * 2.05 : 0);
        const x = mix(-3.2, RACK_X, clamp01(t / 0.66));
        const s = 0.1 * flow * smooth(t * 9) * smooth((1 - t) * 9);
        this.emit(x, y, i % 2 ? 0.16 : -0.16, s * 1.7, s, s, this.kit.color.blue);
      }
    });
  }

  private addingRacks() {
    const { kit } = this;
    const racks = [0, 1, 2].map((r) => {
      const g = this.group([-1.1 + r * 1.42, 0, 0.5]);
      kit.mesh(g, kit.box(1.36, 0.1, 0.5), "dark", [0, 0.05, 0]);
      for (const x of [-0.62, 0.62]) kit.mesh(g, kit.box(0.06, 1.75, 0.1), "steel", [x, 0.9, 0]);
      for (const y of [0.42, 0.78, 1.14, 1.5]) kit.mesh(g, kit.rod(0.014, 1.26), "steel", [0, y, 0], [0, 0, Math.PI / 2]);
      kit.text(g, ["atomics", "shared memory", "warp shuffles"][r], 0.09, [0, 0.06, 0.262], { color: "#f2eee4" });
      this.anchor(`rack${r}`, [-1.1 + r * 1.42, 0.9, 0.5], [1.3, 1.8, 0.5], S.sum, S.sum + 1);
      if (r < 2) this.put(g, S.sum, { from: DOWN, a: r * 0.12, b: 0.7 + r * 0.12, out: S.model, to: DOWN });
      else this.put(g, S.sum, { from: DOWN, a: 0.24, b: 0.94, out: S.kernels, to: [-4.4, 0.2, -0.6], oa: 0, ob: 0.7 });
      return g;
    });
    this.ticks.push((T, time, on) => {
      const end = [0.9, 0.52, 0.3];
      const t = frac(time / 6);
      racks.forEach((g, r) => {
        const show = r === 2 ? at(T, S.sum, 0.3, 1) * (1 - at(T, S.kernels, 0, 0.5)) : on(S.sum);
        if (!g.visible || show < 0.01) return;
        const p = r === 2 && T > S.sum + 0.6 ? 1 : clamp01((t - 0.04) / (end[r] - 0.04));
        for (let i = 0; i < 8; i++) {
          let row = 0;
          let x = -0.5 + i * 0.143;
          if (r === 0) {
            const mine = clamp01(p * 8 - i);
            row = smooth(mine) * 3;
            x = mix(x, 0, smooth(mine));
          } else {
            const level = p * 3;
            for (let k = 0; k < 3; k++) {
              const q = smooth(level - k);
              const span = 2 ** (k + 1);
              const goal = -0.5 + (Math.floor(i / span) * span + (r === 1 ? (span - 1) / 2 : 0)) * 0.143;
              x = mix(x, goal, q);
              row += q;
            }
          }
          const s = 0.115 * show;
          this.emit(g.position.x + x, g.position.y + 1.5 - row * 0.36, g.position.z, s, s, s, p >= 1 ? (r === 2 ? kit.color.blue : kit.color.steel) : kit.color.enamel);
        }
      });
    });
  }

  private paperModel() {
    const { kit } = this;
    const g = this.group([-4.7, 0, 2.5]);
    kit.mesh(g, kit.box(1.3, 0.62, 0.7), "dark", [0, 0.31, 0]);
    const tiny = this.group([0, 0.64, 0], g);
    kit.mesh(tiny, kit.box(1.06, 0.04, 0.46), "paper", [0, 0.02, 0]);
    kit.mesh(tiny, kit.box(0.26, 0.46, 0.24), "paper", [-0.36, 0.27, 0]);
    kit.mesh(tiny, kit.box(0.08, 0.38, 0.2), "paper", [-0.13, 0.23, 0]);
    for (let l = 0; l < LAYERS; l++) for (let c = 0; c < 4; c++) if (l % 2 === 0) kit.mesh(tiny, kit.rod(0.035, 0.022, 12), "paper", [0.02 + c * 0.1, 0.1 + l * 0.016, 0.02]);
    kit.mesh(tiny, kit.box(0.46, 0.03, 0.24), "paper", [0.17, 0.48, 0]);
    kit.mesh(tiny, kit.box(0.07, 0.4, 0.2), "paper", [0.43, 0.24, 0]);
    kit.fuse(tiny);
    kit.text(g, "PyTorch model", 0.1, [0, 0.32, 0.36], { color: "#f2eee4" });
    this.put(g, S.model, { from: DOWN });
    this.anchor("model", [-4.7, 0.7, 2.5], [1.3, 1.4, 0.7], S.model);
  }

  private frame() {
    const { kit } = this;
    const bed = this.group();
    kit.mesh(bed, kit.box(10.7, 0.3, 3, 0.05), "enamel", [-0.35, 0.15, 0]);
    kit.mesh(bed, kit.box(10.74, 0.06, 3.04, 0.02), "dark", [-0.35, 0.05, 0]);
    kit.text(bed, "llmie", 0.16, [4.55, 0.17, 1.503], { align: "left" });
    this.put(bed, S.frame, { from: DOWN, a: 0, b: 0.5 });
    this.anchor("bed", [0, 0.15, 0.6], [10, 0.3, 2.4], S.frame);
    const posts: V3[] = [[-1.3, 2.2, 0.72], [2.3, 2.2, 0.72], [-1.3, 2.2, -0.72], [2.3, 2.2, -0.72]];
    posts.forEach(([x, y, z], i) => {
      const post = kit.mesh(this.root, kit.rod(0.05, 3.9), "steel", [x, y, z]);
      this.put(post, S.frame, { from: [0.5 - x, 0.06 - y, 3.05 + i * 0.16 - z], spin: [0, 0, Math.PI / 2], a: 0.15 + i * 0.07, b: 0.7 + i * 0.07 });
      this.raw(post, S.frame);
    });
    const top = this.group([0.5, 4.2, 0]);
    kit.mesh(top, kit.box(3.9, 0.12, 1.75), "enamel");
    this.put(top, S.frame, { a: 0.4 });
    const rack = this.group([RACK_X, 0, 0]);
    for (const x of [-0.4, 0.4]) for (const z of [-0.5, 0.5]) kit.mesh(rack, kit.box(0.06, 3.7, 0.06), "dark", [x, 2.15, z]);
    for (let k = 0; k <= 6; k++) kit.mesh(rack, kit.box(0.86, 0.035, 1.06), "dark", [0, slotY(k) - 0.27, 0]);
    this.put(rack, S.frame, { a: 0.3 });
    this.anchor("rack", [RACK_X, 2.1, 0.1], [0.9, 3.5, 1.2], S.kernels);
  }

  private raw(o: THREE.Object3D, step: number) {
    const m = this.moves.find((v) => v.o === o)!;
    const { a, b } = m;
    m.in = -1;
    const base = m.base.clone();
    this.ticks.push((T) => {
      if (!this.moved) return;
      const r = 1 - smooth((T - (step - 1) - a) / (b - a));
      o.position.set(base.x + m.from[0] * r, base.y + m.from[1] * r + Math.sin(r * Math.PI) * 0.8, base.z + m.from[2] * r);
      o.rotation.set(m.turn.x + m.spin[0] * r, m.turn.y + m.spin[1] * r, m.turn.z + m.spin[2] * r);
      o.updateMatrix();
    });
  }

  private press() {
    const { kit } = this;
    const g = this.group([3.55, 0.3, 0]);
    kit.mesh(g, kit.box(1.5, 0.42, 1.3), "dark", [0, 0.21, 0]);
    kit.mesh(g, kit.box(0.86, 0.08, 0.86), "steel", [0, 0.46, 0]);
    for (const x of [-0.6, 0.6]) for (const z of [-0.5, 0.5]) kit.mesh(g, kit.rod(0.04, 1.3), "steel", [x, 1.05, z]);
    kit.mesh(g, kit.box(1.5, 0.16, 1.3), "enamel", [0, 1.72, 0]);
    kit.text(g, "tensor cores", 0.11, [0, 1.72, 0.655]);
    const platen = this.live(this.group([0, 1.2, 0], g));
    kit.mesh(platen, kit.box(0.9, 0.18, 0.9), "blue");
    kit.mesh(platen, kit.rod(0.09, 0.5), "steel", [0, 0.3, 0]);
    this.put(g, S.gemm);
    this.anchor("press", [3.55, 1.3, 0], [1.6, 2, 1.3], S.gemm);
    this.anchor("sheet", [2.62, 0.95, 0.8], [0.6, 0.6, 0.6], S.gemm, S.gemm + 1);
    this.ticks.push((T, time, on) => {
      const w = on(S.gemm);
      const t = frac(time * 0.32);
      const hit = Math.max(0, Math.sin(t * TAU)) ** 3;
      platen.position.y = 1.2 - 0.52 * hit;
      if (!g.visible || w < 0.01) return;
      const y = g.position.y;
      for (let i = 0; i < 9; i++) {
        const [a, b] = [i % 3, Math.floor(i / 3)];
        const s = 0.24 * w;
        const go = smooth(t * 4);
        const back = smooth((t - 0.42) * 3);
        const turn = (1 - go) * Math.PI * 0.5;
        const [dx, dz] = [(a - 1) * 0.27, (b - 1) * 0.27];
        const [rx, rz] = [dx * Math.cos(turn) - dz * Math.sin(turn), dx * Math.sin(turn) + dz * Math.cos(turn)];
        if (t < 0.4) {
          this.emit(mix(2.3, 3.55, go) + rx, y + mix(0.86, 0.56, go), mix(1.35, 0, go) + rz, s, 0.05 * w, s, kit.color.enamel, -turn);
          this.emit(mix(4.9, 3.55, go) + rx, y + mix(1.0, 0.62, go), mix(1.35, 0, go) + rz, s, 0.05 * w, s, kit.color.pink, -turn);
        } else this.emit(3.55 + dx, y + mix(0.58, 0.66, back), dz + back * 1.35, s, 0.07 * w, s, kit.color.blue);
      }
    });
  }

  private plates() {
    const { kit } = this;
    const crate = this.group([-6.6, 0, 1]);
    kit.mesh(crate, kit.box(1.2, 0.08, 1.3), "dark", [0, 0.06, 0]);
    for (const x of [-0.58, 0.58]) kit.mesh(crate, kit.box(0.06, 0.8, 1.3), "enamel", [x, 0.45, 0]);
    for (const z of [-0.63, 0.63]) kit.mesh(crate, kit.box(1.2, 0.8, 0.06), "enamel", [0, 0.45, z]);
    kit.text(crate, "disk", 0.18, [0, 0.45, 0.668]);
    this.put(crate, S.load, { from: DOWN, b: 0.45 });
    this.anchor("crate", [-6.6, 0.45, 1], [1.2, 0.9, 1.3], S.load);
    const mast = this.group([-5.75, 0, 0]);
    const lifts = [0.32, -0.32].map((z) => {
      kit.mesh(mast, kit.box(0.08, 4.3, 0.08), "steel", [0, 2.15, z]);
      return this.live(kit.mesh(mast, kit.box(0.5, 0.06, 0.5), "blue", [0.02, 1, z]));
    });
    this.put(mast, S.load, { from: DOWN, b: 0.45 });
    this.anchor("lifts", [-5.75, 2.1, 0], [0.6, 4.2, 1.1], S.load);

    const plates = kit.many(this.root, kit.box(0.02, 0.58, 1.2, 0.006), "enamel", PLATES);
    const seals = kit.many(this.root, kit.box(0.022, 0.07, 0.03, 0.006), "enamel", PLATES, false);
    const spot = (i: number) => [-5.34 + (i % PER_SHELF) * (2.28 / (PER_SHELF - 1)), 2.52 + (SHELVES - 1 - Math.floor(i / PER_SHELF)) * 0.76] as const;
    const bar = this.live(this.group([-5.4, 3.32, 0.86]));
    kit.mesh(bar, kit.box(0.09, 2.3, 0.1), "blue");
    for (const y of [-0.78, 0, 0.78]) kit.mesh(bar, kit.box(0.16, 0.1, 0.2), "dark", [0, y, -0.04]);
    this.put(bar, S.check, { from: [0, 6, 0], b: 0.3 });
    this.anchor("bar", [-3.02, 3.3, 0.9], [0.24, 2.3, 0.2], S.check, S.check + 1);
    const blade = this.live(this.group([-5.62, 3.32, 0.86]));
    kit.mesh(blade, kit.rod(0.025, 2.36), "steel", [0, 0, -0.04]);
    for (let shelf = 0; shelf < SHELVES; shelf++) kit.mesh(blade, kit.box(0.2, 0.035, 0.24), "pink", [0, 0.76 - shelf * 0.76, -0.02]);
    this.put(blade, S.light, { from: [0, 6, 0], b: 0.3, out: S.light + 1, to: [0, 6, 0], oa: 0.4 });
    this.anchor("blade", [-3.02, 3.3, 0.9], [0.24, 2.3, 0.2], S.light, S.light + 1);
    this.anchor("light", [-4.2, 3.1, 0.62], [2.3, 1.9, 0.2], S.light, S.light + 1);
    const lagoon = new THREE.Color();
    const changed = watch();
    this.ticks.push((T, time, on) => {
      const load = at(T, S.load, 0.25, 1);
      const check = at(T, S.check, 0.25, 1);
      plates.visible = load > 0;
      seals.visible = check > 0;
      const work = Math.max(on(S.load), 0);
      lifts.forEach((lift, i) => (lift.position.y = 1 + 2.2 * (0.5 + 0.5 * Math.sin(time * 1.3 * work + i * Math.PI + T * 9 * (1 - work)))));
      bar.position.x = mix(-5.36, -3.02, check) - 2.34 * at(T, S.cutter, 0, 0.8);
      const swap = at(T, S.qwen, 0.1, 1) * (1 - at(T, S.qwen + 1, 0, 0.9));
      const cut = at(T, S.light, 0.3, 1) * (1 - at(T, S.light + 1, 0, 0.7));
      if (blade.visible) {
        blade.position.x = mix(-5.62, -3.02, at(T, S.light, 0.3, 1));
        blade.updateMatrix();
      }
      lagoon.copy(kit.requests[2]);
      const fresh = changed(load, check, swap, cut, this.tint);
      for (let i = 0; i < PLATES && fresh; i++) {
        const [x, y] = spot(i);
        const p = smooth(load * 1.35 - (i / PLATES) * 0.35 - (1 - load) * (i / PLATES));
        const hop = swap * 1.4 - (i / PLATES) * 0.4;
        const q = smooth(hop);
        const jump = Math.sin(clamp01(hop) * Math.PI);
        const shade = 0.86 + 0.14 * hash(i, 3);
        const trim = clamp01((cut * 2.6 - (x + 5.62)) * 8);
        this.set(plates, i, mix(-6.6, x, p), mix(0.5, y, p) - 0.145 * trim + Math.sin(p * Math.PI) * 1.1 + jump * 0.1, mix(1, 0, p) + jump * 0.5, p > 0 ? 1 : 0, 1 - trim / 2, 1);
        this.c.copy(kit.color.enamel).lerp(lagoon, q * 0.75).multiplyScalar(shade);
        plates.setColorAt(i, this.c);
        const done = clamp01((check * 2.34 - (x + 5.36)) * 8);
        this.set(seals, i, x, y + 0.2 - 0.27 * trim + jump * 0.1, 0.612 + jump * 0.5, done, done, done);
        seals.setColorAt(i, kit.color.blue);
      }
      if (fresh) this.settle(plates, seals);
      const w = on(S.load);
      for (let i = 0; i < 10; i++) {
        const t = frac(time * 0.3 + i / 10);
        this.emit(mix(-6.6, -5.75, smooth(t * 2)), mix(0.7, lifts[i % 2].position.y + 0.3, smooth(t * 2 - 0.4)), mix(1, i % 2 ? -0.32 : 0.32, smooth(t * 2)), 0.03 * w * smooth((1 - t) * 6), 0.4, 0.4, kit.color.blue);
      }
    });
  }

  private cutter() {
    const { kit } = this;
    const g = this.group([-1.9, 0.3, 1.12]);
    kit.mesh(g, kit.box(0.6, 0.16, 0.56), "dark", [0, 0.08, 0]);
    for (const y of [0.24, 0.42]) kit.mesh(g, kit.rod(0.07, 0.44), "steel", [-0.18, y, 0], [Math.PI / 2, 0, 0]);
    for (const z of [-0.24, 0.24]) kit.mesh(g, kit.box(0.5, 0.44, 0.05), "enamel", [0, 0.32, z]);
    const blade = this.live(kit.mesh(g, kit.box(0.04, 0.36, 0.42, 0.01), "pink", [0.12, 0.6, 0]));
    this.put(g, S.cutter);
    this.anchor("cutter", [-1.9, 0.6, 1.12], [0.7, 0.7, 0.6], S.cutter);
    const words = "<|user|> What is the capital of France? </s> <|assistant|>  ";
    const tex = kit.canvas(1024, 64, (c, w, h) => {
      c.fillStyle = "#fbf8f4";
      c.fillRect(0, 0, w, h);
      c.fillStyle = "#2b2a24";
      c.font = `500 34px ${kit.fonts.mono}`;
      c.letterSpacing = "0.5px";
      c.textBaseline = "middle";
      c.fillText(words, 8, h / 2 + 2, w - 16);
    });
    tex.wrapS = THREE.RepeatWrapping;
    const paper = new THREE.MeshStandardMaterial({ map: tex, roughness: 0.9, side: THREE.DoubleSide });
    const strip = kit.mesh(this.root, new THREE.PlaneGeometry(4.2, 0.27), paper, [-4.1, 0.63, 1.12], [-Math.PI / 2 + 0.35, 0, 0]);
    this.put(strip, S.cutter, { from: [-5, 0, 0], a: 0.3, out: S.pool, to: [-5, 0, 0] });
    this.anchor("strip", [-3.8, 0.63, 1.12], [3.4, 0.3, 0.4], S.cutter, S.pool);
    this.ticks.push((T, time, on) => {
      const beat = time * 1.1;
      const go = Math.max(on(S.cutter), on(S.kernels), on(S.print), on(S.dial));
      tex.offset.x = -(Math.floor(beat) + smooth(frac(beat) * 2)) * 0.06 * (go > 0 ? 1 : 0);
      const chop = T > S.cutter - 0.3 ? Math.max(0, 1 - Math.abs(frac(beat) - 0.75) * 9) : 0;
      blade.position.y = 0.6 - 0.24 * chop;
      const w = Math.max(on(S.cutter), 0.6 * at(T, S.cutter));
      for (let i = 0; i < 7; i++) {
        const t = (i + frac(beat)) / 7;
        const up = smooth((t - 0.55) / 0.45);
        this.emit(mix(-1.72, -1.4, clamp01(t * 1.8)), mix(0.64, slotY(0), up), mix(1.12, 0.7, up), 0.13 * w * smooth((1 - t) * 8), 0.05, 0.2, i % 3 ? kit.color.blue : kit.color.pink);
      }
    });
  }

  private cartridge(label: string, tone: Tone, y: number, tall = 0.46) {
    const { kit } = this;
    const g = this.group([RACK_X, y, 0.04]);
    kit.mesh(g, kit.box(0.72, tall, 1.2, 0.05), tone);
    kit.mesh(g, kit.box(0.6, Math.min(0.2, tall * 0.42), 0.03), "enamel", [0, tall * 0.16, 0.6]);
    kit.text(g, label, 0.095, [0, tall * 0.16, 0.62]);
    kit.mesh(g, kit.rod(0.022, 0.34), "steel", [0, -tall * 0.24, 0.65], [0, 0, Math.PI / 2]);
    for (const x of [-0.15, 0.15]) kit.mesh(g, kit.rod(0.016, 0.07), "steel", [x, -tall * 0.24, 0.615], [Math.PI / 2, 0, 0]);
    return kit.fuse(g);
  }

  private cartridges() {
    const { kit } = this;
    const shelfZ = -1.55;
    const shelf = this.group([RACK_X, 0, shelfZ]);
    for (const x of [-0.42, 0.42]) kit.mesh(shelf, kit.box(0.05, 3.7, 0.05), "steel", [x, 2.15, -0.4]);
    for (let k = 0; k <= 6; k++) kit.mesh(shelf, kit.box(0.9, 0.03, 0.9), "steel", [0, slotY(k) - 0.26, 0]);
    this.put(kit.fuse(shelf), S.fused, { from: DOWN, b: 0.5 });
    this.anchor("shelf", [RACK_X, 2.1, shelfZ], [0.9, 3.5, 0.9], S.fused);

    const names = ["embedding", "RMSNorm", "add", "RoPE", "attention", "SwiGLU"];
    const outs = [S.embed, S.fused, S.fused, S.fused, S.online, S.fused];
    names.forEach((name, k) => {
      const g = this.cartridge(name, "enamel", slotY(k));
      this.put(g, S.kernels, { from: [3 - RACK_X + (k % 3) * 0.95, 0.24 - slotY(k), 2.3 + Math.floor(k / 3) * 0.75], a: 0.05 + k * 0.06, b: 0.6 + k * 0.06, out: outs[k], to: [0, 0, shelfZ - 0.04], stay: true, oa: k * 0.05, ob: 0.5 + k * 0.05 });
      this.raw2(g, k);
    });
    const attnTray = this.group([RACK_X, slotY(4) - 0.18, 1.1]);
    kit.mesh(attnTray, kit.box(0.62, 0.04, 1.1), "steel");
    for (const x of [-0.3, 0.3]) kit.mesh(attnTray, kit.box(0.03, 0.1, 1.1), "steel", [x, 0.04, 0]);
    this.put(attnTray, S.table, { from: [0, 0, 3], out: S.online, to: [0, 0, 5] });

    const fused = this.cartridge("add + norm", "blue", (slotY(1) + slotY(2)) / 2, 1.02);
    for (let i = 0; i < 4; i++) kit.mesh(fused, kit.box(0.05, 0.12, 0.16), "steel", [-0.21 + i * 0.14, -0.42, 0.66]);
    this.put(fused, S.fused, { from: [0, 0, 6], a: 0.35, out: S.jaw, to: [0, 0, 7] });
    const tuned = this.cartridge("add + norm", "blue", (slotY(1) + slotY(2)) / 2, 1.02);
    for (let i = 0; i < 16; i++) kit.mesh(tuned, kit.box(0.026, 0.12, 0.2, 0.006), "steel", [-0.3 + i * 0.04, -0.42, 0.68]);
    kit.mesh(tuned, kit.box(0.68, 0.05, 0.24), "dark", [0, -0.35, 0.68]);
    this.put(kit.fuse(tuned), S.jaw, { from: [0, 0, 7], a: 0.3 });
    this.anchor("norm", [RACK_X, slotY(1.5), 0.2], [0.8, 1.1, 1.3], S.fused);
    for (const [k, name] of [[3, "RoPE"], [5, "SwiGLU"]] as const) this.put(this.cartridge(name, "blue", slotY(k)), S.fused, { from: [0, 0, 6], a: 0.4 });
    this.put(this.cartridge("embedding", "blue", slotY(0)), S.embed, { from: [0, 0, 6], a: 0.35 });
    this.anchor("embed", [RACK_X, slotY(0), 0.2], [0.8, 0.5, 1.2], S.embed);

    const v2 = this.cartridge("attention", "blue", slotY(4));
    kit.mesh(v2, kit.box(0.5, 0.05, 0.3), "steel", [0, -0.2, 0.76]);
    this.put(v2, S.online, { from: [0, 0, 6], a: 0.35, out: S.grouped, to: [0, 0, 7] });
    this.anchor("attention", [RACK_X, slotY(4), 0.2], [0.8, 0.5, 1.4], S.online);
    this.anchor("tray", [RACK_X, slotY(4) - 0.2, 0.9], [0.6, 0.12, 0.4], S.online, S.online + 1);

    const slices = this.group([RACK_X, slotY(4) + 0.02, 1.02]);
    for (let i = 0; i < 4; i++) kit.mesh(slices, kit.box(0.12, 0.4, 0.34), "blue", [-0.27 + i * 0.18, 0, 0]);
    kit.mesh(slices, kit.box(0.74, 0.07, 0.1), "pink", [0, -0.26, 0.12]);
    this.put(kit.fuse(slices), S.split, { from: [0, 0, 6], out: S.grouped, to: [0, 0, 8] });
    this.anchor("slices", [RACK_X, slotY(4) + 0.06, 1.05], [0.75, 0.36, 0.4], S.split, S.grouped);
    this.anchor("merge", [RACK_X, slotY(4) - 0.25, 1.15], [0.8, 0.1, 0.2], S.split, S.grouped);

    const grouped = this.cartridge("attention", "blue", slotY(4));
    kit.mesh(grouped, kit.box(0.66, 0.1, 0.3), "steel", [0, 0.24, 0.8]);
    const heads = groupedScene.groupSize;
    for (let q = 0; q < heads; q++) {
      const x = -0.27 + (q * 0.54) / (heads - 1);
      kit.mesh(grouped, kit.rod(0.02, 0.26), "steel", [x, 0.08, 0.84]);
      kit.mesh(grouped, kit.box(0.09, 0.09, 0.09), "pink", [x, -0.08, 0.84]);
    }
    this.put(kit.fuse(grouped), S.grouped, { from: [0, 0, 7], a: 0.35 });

    const teeth = [
      { n: 4, step: S.table, out: S.qwen, tone: "steel" as Tone },
      { n: 22, step: S.qwen, out: Infinity, tone: "blue" as Tone },
    ];
    for (const { n, step, out, tone } of teeth) {
      const g = this.group([RACK_X + 0.42, slotY(4), 0.86]);
      kit.mesh(g, kit.box(0.05, 0.5, 0.1), "dark");
      for (let i = 0; i < n; i++) kit.mesh(g, kit.box(0.14, (0.42 / n) * 0.55, 0.08, 0.004), tone, [0.08, -0.21 + ((i + 0.5) * 0.42) / n, 0]);
      this.put(g, step, { from: [0, 0, 5], a: step === S.qwen ? 0.3 : 0, out, to: [0, 0, 6] });
    }
    this.anchor("teeth", [RACK_X + 0.48, slotY(4), 0.86], [0.26, 0.5, 0.2], S.qwen);

    const pipe = (y: number, out: number, z: number) => {
      const g = this.group();
      kit.tube(g, [[RACK_X - 0.1, y, 0.6], [RACK_X - 0.2, y, z], [-2.5, y + 0.12, z + 0.06], [-2.95, y + 0.5, z - 0.1], [-3.05, 2.1, 0.6]], 0.045, "pink");
      this.put(g, S.recorder, { from: [0, 0, 5], a: 0.2, out, to: [0, 0, 6], ob: 0.6 });
    };
    pipe(slotY(1) - 0.14, S.fused, 1.05);
    pipe(slotY(1) + 0.1, S.jaw, 0.95);
    this.anchor("pipe", [-2.6, slotY(1) + 0.3, 1], [0.7, 0.9, 0.3], S.recorder, S.jaw);

    this.ticks.push((T, time, on) => {
      const w = on(S.split);
      for (let i = 0; i < 4 && w > 0; i++) {
        const t = frac(time * 0.5);
        this.emit(RACK_X - 0.27 + i * 0.18, slotY(4) + mix(0.7, 0.2, smooth(t * 1.6)), 1.02, 0.1 * w, 0.1, 0.24, kit.color.enamel);
      }
      const o = on(S.online);
      for (let i = 0; i < 6; i++) {
        const t = frac(time * 0.35 + i / 6);
        this.emit(mix(-3, RACK_X, smooth(t * 1.2)), mix(1.4, slotY(4) - 0.12, smooth(t * 1.2)), 0.9 + Math.sin(t * Math.PI) * 0.3, 0.22 * o * smooth((1 - t) * 8), 0.07, 0.16, kit.color.blue);
      }
      const g = on(S.grouped);
      for (let i = 0; i < 5; i++) {
        const t = frac(time * 0.4 + i / 5);
        this.emit(mix(-3, RACK_X, smooth(t * 1.3)), mix(1.5, slotY(4) + 0.3, smooth(t * 1.3)), 0.84 + Math.sin(t * Math.PI) * 0.4, 0.4 * g * smooth((1 - t) * 8), 0.06, 0.18, kit.color.pink);
      }
      const s = on(S.qwen);
      if (s > 0) [3001, 3004, 3007].forEach((v, i) => this.emit(RACK_X + 0.62, slotY(4) - 0.14 + i * 0.13 + 0.01 * Math.sin(time * 2 + i), 0.86, 0.1 * s, 0.05, 0.1, kit.color.pink));
      const n = Math.max(on(S.jaw), on(S.fused));
      for (let i = 0; i < 4; i++) {
        const t = frac(time * 0.6);
        const wide = T > S.jaw - 0.4 ? 1 : 0;
        this.emit(RACK_X + (wide ? -0.225 + i * 0.15 : (i - 1.5) * 0.14), slotY(1.5) - 0.42, 1.1 - 0.3 * smooth(t * 1.5), (wide ? 0.14 : 0.05) * n * smooth((1 - t) * 6), 0.05, 0.1, kit.color.blue);
      }
    });
  }

  private raw2(g: THREE.Object3D, k: number) {
    const m = this.moves.find((v) => v.o === g)!;
    const { a, b } = m;
    m.in = -1;
    const base = m.base.clone();
    this.ticks.push((T) => {
      const r = 1 - smooth((T - (S.kernels - 1) - a) / (b - a));
      if (r <= 0 || !this.moved) return;
      g.position.set(base.x + m.from[0] * r, base.y + m.from[1] * r + Math.sin(r * Math.PI) * 0.6, base.z + m.from[2] * r + Math.sin(r * Math.PI) * (0.6 + k * 0.05));
      g.updateMatrix();
    });
  }

  private columns() {
    const { kit } = this;
    const digits = kit.canvas(640, 160, (c, w, h) => {
      c.fillStyle = "#fff";
      c.fillRect(0, 0, w, h);
      c.fillStyle = "#2b2a24";
      c.font = `600 34px ${kit.fonts.mono}`;
      c.textAlign = "center";
      c.textBaseline = "middle";
      for (let i = 0; i < 20; i++) {
        if (i % 2) c.fillRect(i * 32 + 15, h * 0.42, 2, h * 0.16);
        else c.fillText(String(i / 2), i * 32 + 16, h / 2 + 2);
      }
    });
    const wheels = kit.many(this.root, kit.rod(0.17, 0.105, 40), "enamel", FRONT * LAYERS);
    (wheels.material as THREE.MeshStandardMaterial).map = digits;
    const shafts = kit.many(this.root, kit.rod(0.035, 3.2), "steel", FRONT);
    const gears = kit.many(this.root, kit.rod(0.13, 0.08, 14), "steel", FRONT);
    this.anchor("column", [colX(0), 2.4, colZ(0)], [0.36, 2.9, 0.36], S.kernels, S.tickets);
    this.anchor("batch", [0.52, 2.4, 0.1], [3.4, 2.9, 1.1], S.tickets);
    this.anchor("padding", [1.6, 2.4, -0.3], [1, 2.9, 0.4], S.ladder, S.ladder + 1);
    this.anchor("guesses", [0.4, 2.4, 0.36], [1.9, 2.9, 0.4], S.guess, S.guess + 1);
    const glow = new THREE.Color();
    const rest = new THREE.Color();
    const { rows } = bucketScene;
    const changed = watch();
    const big = bucketScene.ladders[0].size;
    const small = bucketScene.ladders[1].size;
    this.ticks.push((T, time, on) => {
      wheels.visible = shafts.visible = gears.visible = true;
      const build = at(T, S.kernels, 0.1, 1);
      const beat = time * 0.45;
      const batch = on(S.tickets);
      const pad = on(S.ladder);
      const guess = on(S.guess);
      const leave = on(S.soak);
      const usePad = frac(time / 7) < 0.5 ? big : small;
      const fresh = changed(T, this.tint);
      for (let c = 0; c < FRONT; c++) {
        const come = c === 0 ? 1 : at(T, S.tickets, 0.1 + c * 0.03, 0.55 + c * 0.03);
        const drop = (1 - come) * 6;
        const shaftIn = c === 0 ? smooth(build * 2) : come;
        const [x, z] = [colX(c), colZ(c)];
        const lie = c === 0 ? 1 - shaftIn : 0;
        if (fresh) {
          this.set(shafts, c, mix(x, -0.4, lie), mix(2.35, 0.05, lie) + drop, mix(z, 2.86, lie), come > 0.001 ? 1 : 0, 1, 1, 0, 0, lie * Math.PI / 2);
          shafts.setColorAt(c, kit.color.steel);
        }
        const g = c === 0 ? at(T, S.kernels, 0.4, 1) : come;
        const local = beat - c * 0.075;
        const n = Math.floor(local);
        const f = local - n;
        this.set(gears, c, x, 0.8 + drop, z, g, g, g, 0, -beat * 1.4);
        gears.setColorAt(c, kit.color.steel);

        const stay = 5 + hash(c, 9) * 6;
        const life = frac(time / stay + hash(c, 4));
        let alive = T < S.kernels + 0.6 ? 0.45 * at(T, S.kernels, 0.8, 1) : 1;
        glow.copy(kit.color.blue);
        if (batch > 0) {
          glow.lerp(kit.requests[Math.floor(time / stay + hash(c, 4) + c) % kit.requests.length], batch);
          alive = mix(alive, life < 0.12 ? 0 : 1, batch);
        }
        if (pad > 0) {
          alive = mix(alive, c < usePad ? 1 : 0, pad);
          if (c >= rows) glow.lerp(kit.color.pink, pad);
        }
        if (guess > 0) {
          const t = frac(time / 6);
          const drafts = spec.missStep.draft.length;
          const kept = c <= spec.missStep.kept;
          alive = mix(alive, c > drafts ? 0 : t > 0.6 && !kept ? 0 : 1, guess);
          if (c > 0 && (t < 0.5 || !kept)) glow.lerp(kit.color.pink, guess);
        }
        if (leave > 0 && c === 3) {
          const t = frac(time / 7);
          alive = mix(alive, t > 0.4 && t < 0.6 ? 0 : 1, leave);
          if (t >= 0.6) glow.lerp(kit.color.pink, leave);
        }
        for (let l = 0; l < LAYERS; l++) {
          const i = c * LAYERS + l;
          const turn = smooth((f * 1.55 - (l / LAYERS) * 0.9) * 2.6);
          const lit = (1 - Math.abs(turn * 2 - 1)) * alive;
          const trail = clamp01(f * 1.55 - (l / LAYERS) * 0.9) * clamp01(1.25 - f * 1.25) * alive;
          const angle = ((n + turn * alive) / 10) * TAU + c;
          let [px, py, pz, tilt] = [x, wheelY(l) + drop, z, 0];
          rest.copy(kit.color.enamel);
          if (c === 0) {
            const p = smooth(build * 2.1 - 0.35 - (l / LAYERS) * 0.75);
            const [fx, fz] = [-2.3 + (l % 11) * 0.4, 2.02 + Math.floor(l / 11) * 0.42];
            const up = Math.sin(p * Math.PI) * 1.4;
            [px, py, pz, tilt] = [mix(fx, x, p), mix(0.056, wheelY(l), p) + up, mix(fz, z, smooth(p * 1.4)), 0];
            rest.lerp(kit.color.steel, (1 - p) * 0.35);
          }
          this.set(wheels, i, px, py, pz, come > 0.001 ? 1 : 0, 1, 1, tilt, angle, 0);
          wheels.setColorAt(i, this.c.copy(rest).lerp(glow, clamp01(lit * 0.95 + trail * 0.55)));
        }
      }
      this.flush(wheels, gears);
      if (fresh) {
        this.settle(shafts);
        wheels.frustumCulled = true;
        wheels.boundingSphere = null;
      }
    });
  }

  private printer() {
    const { kit } = this;
    const g = this.group([0.52, 0.72, 0.98]);
    kit.mesh(g, kit.box(3.5, 0.26, 0.26, 0.06), "dark");
    kit.mesh(g, kit.rod(0.09, 3.4), "steel", [0, -0.02, 0.2], [0, 0, Math.PI / 2]);
    for (const x of [-1.72, 1.72]) kit.mesh(g, kit.box(0.09, 0.62, 0.42), "enamel", [x, -0.12, 0.05]);
    this.put(g, S.print, { from: [0, 0, 5] });
    this.anchor("printer", [0.52, 0.65, 1.2], [3.6, 0.5, 0.7], S.print);
    const lanes = FRONT + 1;
    const lane = 64;
    const requests = this.trace?.requests.map((r) => r.id) ?? [];
    const said = new Map<number, string>();
    for (const step of this.trace?.steps ?? []) step.seqs.forEach((seq, j) => (said.get(seq) ?? "").length < 120 && said.set(seq, (said.get(seq) ?? "") + step.tokens[j].text));
    const texture = kit.canvas(2048, lanes * lane, (c, w) => {
      c.fillStyle = "#fbf8f4";
      c.fillRect(0, 0, w, lanes * lane);
      c.fillStyle = "#2b2a24";
      c.font = `500 36px ${kit.fonts.mono}`;
      c.textBaseline = "middle";
      for (let i = 0; i < lanes; i++) {
        const words = i === FRONT ? "" : (said.get(requests[i]) ?? "").replace(/\s+/g, " ").trim();
        c.save();
        c.beginPath();
        c.rect(0, i * lane, w, lane);
        c.clip();
        c.fillText(words ? words.repeat(4) : `${SENTENCE}   ${SENTENCE}   ${SENTENCE}   ${SENTENCE}`, 12, (i + 0.5) * lane + 2);
        c.restore();
      }
    });
    texture.wrapS = THREE.RepeatWrapping;
    const paper = new THREE.MeshStandardMaterial({ map: texture, roughness: 0.92, side: THREE.DoubleSide });
    const path = new THREE.CatmullRomCurve3([[0.7, 1.12], [0.68, 1.35], [0.4, 1.62], [0.1, 1.9], [0.025, 2.25], [0.022, 3.1]].map(([y, z]) => new THREE.Vector3(0, y, z)));
    const length = path.getLength();
    const samples = 40;
    const wide = 0.18;
    const ribbon = (row: number, x: number) => {
      const position: number[] = [];
      const uv: number[] = [];
      const index: number[] = [];
      for (let i = 0; i <= samples; i++) {
        const p = path.getPointAt(i / samples);
        const u = -((i / samples) * length) / ((2048 / lane) * wide);
        const v = 1 - row / lanes;
        position.push(x - wide / 2, p.y, p.z, x + wide / 2, p.y, p.z);
        uv.push(u, v, u, v - 1 / lanes);
        if (i < samples) index.push(i * 2, i * 2 + 2, i * 2 + 1, i * 2 + 1, i * 2 + 2, i * 2 + 3);
      }
      const geometry = new THREE.BufferGeometry();
      geometry.setAttribute("position", new THREE.Float32BufferAttribute(position, 3));
      geometry.setAttribute("uv", new THREE.Float32BufferAttribute(uv, 2));
      geometry.setIndex(index);
      geometry.computeVertexNormals();
      return this.live(kit.mesh(this.root, geometry, paper));
    };
    const example = ribbon(FRONT, colX(0));
    const strips = Array.from({ length: FRONT }, (_, c) => ribbon(c, colX(c) + (c < COLS ? 0 : 0.2)));
    this.ticks.push((T, time) => {
      const beat = time * 0.45 - 0.6;
      texture.offset.x = (Math.floor(beat) + smooth(frac(beat) * 2.4)) * 0.045;
      const first = at(T, S.print, 0.45, 1);
      example.visible = first > 0 && T <= S.tickets - 0.5;
      example.position.z = -1.2 * (1 - first);
      strips.forEach((s, c) => {
        const p = c === 0 ? (T > S.tickets - 0.5 ? 1 : 0) : at(T, c < COLS ? S.tickets : S.shaft, 0.25 + (c % COLS) * 0.05, 0.6 + (c % COLS) * 0.05);
        s.visible = p > 0.001;
        s.position.z = -1.2 * (1 - p);
        s.position.y = -0.3 * (1 - p);
      });
    });
  }

  private dial() {
    const { kit } = this;
    const g = this.group([2.62, 0.98, 1.12]);
    kit.mesh(g, kit.rod(0.05, 0.6), "steel", [0, -0.42, 0]);
    kit.mesh(g, kit.rod(0.44, 0.12, 48), "dark", [0, 0, 0], [Math.PI / 2, 0, 0]);
    kit.mesh(g, kit.rod(0.39, 0.13, 48), "enamel", [0, 0, 0.01], [Math.PI / 2, 0, 0]);
    const key = this.live(this.group([0.46, -0.2, 0.05], g));
    kit.mesh(key, kit.rod(0.02, 0.2), "steel", [0, 0, 0], [0, 0, Math.PI / 2]);
    kit.mesh(key, new THREE.TorusGeometry(0.075, 0.02, 10, 28), "pink", [0.17, 0, 0]);
    this.put(g, S.dial);
    this.anchor("dial", [2.62, 0.98, 1.15], [0.8, 0.8, 0.3], S.dial);
    this.anchor("noise", [2.52, 1.12, 1.2], [0.4, 0.2, 0.2], S.dial, S.dial + 1);
    this.anchor("key", [3.12, 0.78, 1.17], [0.35, 0.25, 0.2], S.dial, S.dial + 1);
    const logits = [3.1, 2.6, 2.2, 1.4, 0.9, 0.3];
    const noise = [0.2, 1.6, 0.5, 0.1, 0.9, 1.2];
    const best = logits.map((l, i) => l / 0.7 + noise[i]).reduce((b, v, i, all) => (v > all[b] ? i : b), 0);
    this.ticks.push((T, time, on) => {
      if (!g.visible) return;
      const w = on(S.dial);
      const t = w > 0 ? frac(time / 6) : 1;
      const cold = smooth((t - 0.15) * 5);
      const grow = smooth((t - 0.4) * 5);
      key.rotation.x = smooth((t - 0.85) * 7) * Math.PI;
      logits.forEach((l, i) => {
        const a = l * mix(1, 1 / 0.7, cold) * 0.085;
        const b = noise[i] * grow * 0.085;
        const x = g.position.x - 0.25 + i * 0.1;
        const y = g.position.y - 0.24;
        this.emit(x, y + a / 2, g.position.z + 0.09, 0.07, a, 0.04, i === best && t > 0.65 ? kit.color.blue : kit.color.steel);
        this.emit(x, y + a + b / 2, g.position.z + 0.09, b > 0.004 ? 0.07 : 0, b, 0.04, kit.color.pink);
      });
    });
  }

  private pool() {
    const { kit } = this;
    const [nx, ny] = [10, 5];
    const drawers = kit.many(this.root, kit.box(0.215, 0.3, 1.3, 0.02), "enamel", nx * ny * 2);
    const knobs = kit.many(this.root, kit.box(0.07, 0.03, 0.04, 0.01), "steel", nx * ny * 2, false);
    const spot = (i: number) => [-5.27 + (i % nx) * 0.238, 1.94 - Math.floor(i / nx) * 0.345] as const;
    this.anchor("pool", [-4.2, 1.25, 0], [2.4, 1.75, 1.5], S.pool);
    const arm = this.live(this.group([-4.2, 0, 0.94]));
    const jib = this.live(this.group([0, 1.2, 0], arm));
    kit.mesh(arm, kit.rod(0.035, 1.8), "steel", [0, 1.25, 0]);
    kit.mesh(jib, kit.box(0.3, 0.09, 0.12), "blue");
    kit.mesh(jib, kit.box(0.06, 0.06, 0.2), "dark", [0, 0, -0.08]);
    this.put(arm, S.pool, { from: [0, 6, 0] });
    this.anchor("arm", [-4.2, 1.25, 1], [0.4, 1.6, 0.3], S.pool, S.table);

    const owned = [18, 22, 36, 13, 47];
    const second = [18, 22, 36, 13, 29];
    const boards = [
      { list: owned, y: 1.62, step: S.table, tone: "blue" as Tone, name: "A" },
      { list: second, y: 0.82, step: S.prefix, tone: "pink" as Tone, name: "B" },
    ];
    for (const { list, y, step, tone, name } of boards) {
      const g = this.group([-2.72, y, 1]);
      kit.mesh(g, kit.box(0.42, 0.7, 0.07), "dark");
      kit.text(g, name, 0.12, [0.12, 0.24, 0.04], { color: "#f2eee4" });
      list.forEach((b, k) => {
        const [x, dy] = spot(b);
        kit.mesh(g, kit.box(0.2, 0.09, 0.05), "enamel", [-0.06, 0.18 - k * 0.12, 0.045]);
        const end: V3 = [x + 2.72, dy - y, -0.24];
        const start: V3 = [-0.16, 0.18 - k * 0.12, 0.05];
        kit.tube(g, [start, [start[0] - 0.25, start[1], 0.2 + k * 0.03], [mix(start[0], end[0], 0.6), mix(start[1], end[1], 0.7), 0.22 + k * 0.03], [end[0], end[1], 0.02], end], 0.017, step === S.prefix && k < 4 ? "blue" : tone);
      });
      this.put(kit.fuse(g), step, { from: [0, 0, 5] });
    }
    this.anchor("table", [-2.72, 1.62, 1], [0.5, 0.75, 0.2], S.table);
    this.anchor("table2", [-2.72, 0.82, 1], [0.5, 0.75, 0.2], S.prefix);
    const [fx, fy] = spot(owned[4]);
    this.anchor("fresh", [fx, fy, 0.75], [0.26, 0.34, 0.3], S.table, S.table + 1);
    const [hx, hy] = spot(owned[1]);
    this.anchor("shared", [hx, hy, 0.8], [0.26, 0.34, 0.3], S.prefix);
    owned.slice(0, 4).forEach((b) => {
      const [x, y] = spot(b);
      const g = this.group([x + 0.02, y + 0.06, 0.93]);
      kit.mesh(g, kit.rod(0.085, 0.04, 24), "pink", [0, 0, 0], [Math.PI / 2, 0, 0]);
      kit.text(g, "2", 0.11, [0, 0, 0.026], { color: "#fbf8f4" });
      this.put(g, S.prefix, { from: [0, 0, 5], a: 0.4 });
    });
    const bytes = this.group([-5.47, 1.28, 0.9]);
    kit.mesh(bytes, kit.box(0.24, 0.82, 0.07), "dark");
    kit.mesh(bytes, kit.box(0.07, 0.26, 0.03), "steel", [0, 0, 0.035]);
    for (const [n, y] of [["2 B", 0.32], ["1 B", -0.32]] as const) kit.text(bytes, n, 0.085, [0, y, 0.04], { color: "#f2eee4" });
    const throwOver = this.live(this.group([0, 0, 0.04], bytes));
    kit.mesh(throwOver, kit.rod(0.02, 0.24), "steel", [0, 0, 0.12], [Math.PI / 2, 0, 0]);
    kit.mesh(throwOver, new THREE.SphereGeometry(0.05, 20, 14), "pink", [0, 0, 0.25]);
    this.put(bytes, S.fp8, { from: [0, 0, 5], b: 0.5 });
    this.anchor("bytes", [-5.47, 1.28, 1], [0.28, 0.86, 0.4], S.fp8);
    const changed = watch();
    this.ticks.push((T, time, on) => {
      const p = at(T, S.pool, 0, 1);
      drawers.visible = knobs.visible = p > 0;
      if (!drawers.visible) return;
      const deal = on(S.pool);
      const reach = Math.floor(time / 1.1);
      const goal = (k: number) => Math.floor(hash(k, 2) * nx * ny);
      const t = smooth(frac(time / 1.1) * 1.6);
      const [ax, ay] = spot(goal(reach - 1));
      const [bx, by] = spot(goal(reach));
      const sweep = deal > 0 ? 1 : 0;
      arm.position.x = mix(-4.2, mix(ax, bx, t), sweep * deal);
      jib.position.y = mix(1.2, mix(ay, by, t), sweep * deal);
      const last = on(S.table);
      const lots = at(T, S.tickets, 0.3, 1);
      const busy = Math.floor(time * 0.7);
      const cut = at(T, S.fp8, 0.45, 1) * (1 - at(T, S.fp8 + 1, 0.1, 0.7));
      throwOver.rotation.x = mix(-0.5, 0.5, at(T, S.fp8, 0.4, 0.6) * (1 - at(T, S.fp8 + 1, 0, 0.2)));
      const fresh = changed(T, busy, deal > 0 ? reach : 0, last > 0 ? time : 0, this.tint);
      const taken = (k: number, i: number) => lots * (hash(k, 5 + Math.floor((busy + i * 3) / 26)) < 0.5 ? 1 : 0);
      for (let i = 0; i < nx * ny && fresh; i++) {
        const [x, y] = spot(i);
        const come = smooth(p * 1.6 - (i / (nx * ny)) * 0.6);
        let own = 0;
        if (deal > 0) for (let k = 0; k < 9; k++) if (goal(reach - 1 - k) === i) own = 1;
        const mine = owned.indexOf(i);
        if (T > S.pool + 0.5 && mine >= 0) own = mine < 4 ? 1 : last > 0 ? smooth(frac(time / 5) * 4 - 1) : 1;
        if (T > S.prefix - 0.5 && i === second[4]) own = 1;
        const other = taken(i, i);
        const pull = own * 0.13;
        const half = smooth(cut * 1.6 - (i / (nx * ny)) * 0.6);
        const [rise, tall] = half > 0 ? [0.075 + 0.005 * half, 0.5 - half / 30] : [0, 1];
        const low = nx * ny + i;
        this.set(drawers, i, x, y + rise - (1 - come) * 3.4, pull, come, come * tall, come);
        this.set(drawers, low, x, y - rise, 0, half > 0 ? 1 : 0, tall, 1);
        this.c.copy(kit.color.enamel);
        if (half > 0 && taken(low, i)) this.c.lerp(kit.requests[low % kit.requests.length], 0.4 * half);
        drawers.setColorAt(low, this.c);
        this.c.copy(kit.color.enamel);
        if (own) this.c.lerp(i === second[4] && T > S.prefix - 0.5 ? kit.color.pink : kit.color.blue, own);
        else if (other && !kit.requests.length) this.c.copy(kit.color.steel);
        else if (other) this.c.lerp(kit.requests[i % kit.requests.length], 0.4);
        drawers.setColorAt(i, this.c);
        this.set(knobs, i, x, y - 0.06 + 0.1 * half - (1 - come) * 3.4, 0.665 + pull, come, come, come);
        this.set(knobs, low, x, y - 0.06 - 0.055 * half, 0.665, half > 0 ? 1 : 0);
        knobs.setColorAt(i, kit.color.steel);
        knobs.setColorAt(low, kit.color.steel);
      }
      if (fresh) this.settle(drawers, knobs);
      const store = on(S.fp8);
      for (let i = 0; i < 9 && store > 0; i++) {
        const t = frac(time * 0.22 + i / 9);
        const [x, y] = spot(Math.floor(hash(i, Math.floor(time * 0.22 + i / 9)) * nx * ny));
        const go = smooth(t * 1.3);
        this.emit(mix(-2.15, x, go), mix(slotY(1.5), y + 0.08, go), mix(1.2, 0.74, smooth(t * 2.4 - 1.2)) + Math.sin(go * Math.PI) * 0.25, mix(0.15, 0.075, smooth((t - 0.25) * 6)) * store * smooth(t * 10) * smooth((1 - t) * 8), 0.075, 0.075, kit.color.pink);
      }
    });
  }

  private tickets() {
    const { kit } = this;
    const rail = this.group([1.7, 5.12, 0.36]);
    kit.mesh(rail, kit.rod(0.035, 6.2), "steel", [0, 0, 0], [0, 0, Math.PI / 2]);
    for (const x of [-2.9, 0.4, 3]) kit.mesh(rail, kit.rod(0.03, x > 2 ? 4.84 : 0.9), "dark", [x, x > 2 ? -2.42 : -0.45, -0.1]);
    this.put(rail, S.tickets, { b: 0.7 });
    this.anchor("rail", [2.6, 5.05, 0.36], [4, 0.5, 0.2], S.tickets);
    const n = 12;
    const cards = kit.many(this.root, kit.box(0.17, 0.27, 0.02, 0.008), "enamel", n);
    const stile = this.group([4.55, 4.98, 0.36]);
    kit.mesh(stile, kit.rod(0.07, 0.9), "dark", [0, -0.1, 0]);
    const arms = this.live(this.group([0, 0, 0], stile));
    for (let i = 0; i < 4; i++) kit.mesh(arms, kit.box(0.42, 0.05, 0.05), "pink", [Math.cos((i / 4) * TAU) * 0.22, 0, Math.sin((i / 4) * TAU) * 0.22], [0, (-i / 4) * TAU, 0]);
    this.put(stile, S.soak);
    this.anchor("turnstile", [4.55, 4.98, 0.36], [0.9, 0.9, 0.9], S.soak);
    this.ticks.push((T, time, on) => {
      const p = at(T, S.tickets, 0.3, 1);
      const crowd = on(S.soak);
      cards.visible = p > 0;
      arms.rotation.y = crowd > 0 && frac(time / 5) > 0.5 ? 0.2 : time * 0.9;
      const s = time * 0.55;
      const gap = mix(0.3, 0.24, crowd);
      for (let i = 0; i < n; i++) {
        const k = Math.floor(s) + i;
        const x = -0.95 + (i + 1 - smooth(frac(s) * 2)) * gap * 1.15;
        const fall = i === 0 ? smooth(frac(s) * 2 - 0.6) : 0;
        this.set(cards, i, i === 0 ? mix(x + 0.1, colX(k % COLS), fall) : x, 4.94 - fall * 0.9 + (1 - p) * 6, 0.36, 1 - fall, 1 - fall, 1, 0, 0, Math.sin(time * 3 + i) * 0.05);
        cards.setColorAt(i, kit.requests[k % kit.requests.length]);
      }
      this.flush(cards);
      for (let i = 0; i < 5 && crowd > 0; i++) {
        const t = frac(time * 0.4 + i / 5);
        this.emit(4.7 + t * 1.6, 4.9 - t * t * 4.2, 0.6 + t * 0.8, 0.15 * crowd, 0.24, 0.02, kit.color.pink, t * 6);
      }
    });
  }

  private shaft() {
    const { kit } = this;
    const g = this.group([0, 0.56, 0]);
    const spin = this.live(this.group([0, 0, 0], g));
    kit.mesh(spin, kit.rod(0.05, 7.4), "steel", [1.1, 0, 0], [0, 0, Math.PI / 2]);
    for (let c = 0; c < COLS; c++) kit.mesh(spin, kit.rod(0.12, 0.07, 14), "steel", [colX(c) + 0.14, 0, 0], [0, 0, Math.PI / 2]);
    const wheel = this.group([4.72, 0.52, 0], g);
    const turn = this.live(this.group([0, 0, 0], wheel));
    kit.mesh(turn, new THREE.TorusGeometry(0.72, 0.06, 14, 64), "blue", [0, 0, 0], [0, Math.PI / 2, 0]);
    for (let i = 0; i < 3; i++) kit.mesh(turn, kit.rod(0.03, 1.4), "steel", [0, 0, 0], [(i / 3) * Math.PI, 0, 0]);
    kit.mesh(turn, kit.rod(0.12, 0.24), "dark", [0, 0, 0], [0, 0, Math.PI / 2]);
    this.put(g, S.shaft, { from: [9, 0, 0] });
    this.anchor("shaft", [4.72, 1.08, 0], [0.4, 1.6, 1.6], S.shaft);
    this.ticks.push((T, time) => {
      spin.rotation.x = time * 0.8;
      turn.rotation.x = time * 0.8;
    });
  }

  private recorder() {
    const { kit } = this;
    const g = this.group([RACK_X, 4.62, 0.1]);
    kit.mesh(g, kit.box(1.2, 0.1, 0.8), "dark", [0, -0.44, 0]);
    for (const x of [-0.56, 0.56]) kit.mesh(g, kit.box(0.06, 0.66, 0.3), "enamel", [x, -0.12, 0]);
    const bars = barsAt(S.fused).bars.map((b) => b.value);
    const marks = (n: number, idle: number) =>
      kit.canvas(1024, 512, (c, w, h) => {
        c.fillStyle = "#fbf8f4";
        c.fillRect(0, 0, w, h);
        const [rows, per] = [8, Math.ceil(n / 8)];
        for (let i = 0; i < n; i++) {
          const row = i % rows;
          const slot = w / per;
          const x = Math.floor(i / rows) * slot;
          c.fillStyle = "#c4708b";
          if (hash(i, 7) < idle * 3) c.fillRect(x + slot * 0.68, h * 0.2 + row * h * 0.075, slot * 0.32, h * 0.05);
          c.fillStyle = "#3d7099";
          c.fillRect(x, h * 0.2 + row * h * 0.075, slot * 0.62, h * 0.05);
        }
      });
    const idle = barsAt(S.chains).bars.map((b) => b.value / 100);
    const sheets = [marks(bars[0], idle[0]), marks(bars[1], idle[0]), marks(bars[1], 0)];
    const paper = new THREE.MeshStandardMaterial({ map: sheets[0], roughness: 0.9 });
    const drum = this.live(kit.mesh(g, new THREE.CylinderGeometry(0.34, 0.34, 1, 48, 1, true), paper, [0, 0, 0], [0, 0, Math.PI / 2]));
    for (const x of [-0.5, 0.5]) kit.mesh(g, kit.rod(0.36, 0.04, 48), "steel", [x, 0, 0], [0, 0, Math.PI / 2]);
    kit.mesh(g, kit.box(0.05, 0.05, 0.3), "pink", [0.1, 0.05, 0.46]);
    kit.mesh(g, kit.rod(0.02, 1.1), "steel", [0, 0.05, 0.6], [0, 0, Math.PI / 2]);
    this.put(g, S.recorder);
    this.anchor("recorder", [RACK_X, 4.6, 0.1], [1.2, 0.8, 0.8], S.recorder);
    this.ticks.push((T, time) => {
      const sheet = sheets[T < S.fused - 0.45 ? 0 : T < S.chains - 0.45 ? 1 : 2];
      if (paper.map !== sheet) paper.map = sheet;
      drum.rotation.x = time * 0.35;
    });
  }

  private chains() {
    const { kit } = this;
    const [top, bottom, r] = [4.05, 2.35, 0.2];
    const g = this.group([3.5, 0, 0.1]);
    kit.mesh(g, kit.rod(0.16, 1.9), "steel", [0, top, 0], [0, 0, Math.PI / 2]);
    for (const x of [-0.92, 0.92]) kit.mesh(g, kit.box(0.07, 2.2, 0.18), "dark", [x, 3.3, 0]);
    kit.mesh(g, kit.box(1.9, 0.06, 0.18), "dark", [0, 2.24, 0]);
    this.put(g, S.chains);
    this.anchor("chains", [3.5, 3.2, 0.1], [1.9, 2, 0.6], S.chains);
    const lever = this.live(this.group([4.52, 2.6, 0.1], g));
    lever.position.set(1.02, 2.7, 0.1);
    kit.mesh(lever, kit.rod(0.03, 0.7), "steel", [0, 0.3, 0]);
    kit.mesh(lever, new THREE.SphereGeometry(0.08, 20, 14), "pink", [0, 0.68, 0]);
    this.anchor("lever", [4.52, 3.1, 0.2], [0.3, 0.9, 0.5], S.chains);
    const straight = top - bottom;
    const loop = 2 * straight + TAU * r;
    const per = Math.floor(loop / 0.125);
    const holes = kit.canvas(128, 72, (c, w, h) => {
      c.fillStyle = "#fff";
      c.fillRect(0, 0, w, h);
      c.fillStyle = "#2b2a24";
      for (let i = 0; i < 24; i++) if (hash(i, 11) < 0.55) {
        c.beginPath();
        c.arc(12 + (i % 8) * 15, 16 + Math.floor(i / 8) * 20, 4.5, 0, 7);
        c.fill();
      }
    });
    const cards = kit.many(this.root, kit.box(0.17, 0.105, 0.014, 0.004), "enamel", per * ladder.length);
    (cards.material as THREE.MeshStandardMaterial).map = holes;
    ladder.forEach((size, k) => {
      const label = kit.text(this.root, String(size), 0.1, [3.5 - 0.77 + k * 0.22, 2.24, 0.2], { color: "#f2eee4" });
      this.put(label, coarse.has(size) ? S.chains : S.ladder, { from: UP });
    });
    const middle = new THREE.Vector3(3.5, (top + bottom) / 2, 0.1);
    const changed = ladder.map(watch);
    this.ticks.push((T, time, on) => {
      const base = at(T, S.chains, 0.1, 1);
      cards.visible = base > 0;
      if (!cards.visible) return;
      const w = on(S.ladder);
      const small = frac(time / 7) < 0.5 ? bucketScene.ladders[0].size : bucketScene.ladders[1].size;
      const playing = w > 0 ? small : ladder[ladder.length - 1];
      lever.rotation.x = 0.5 * Math.max(0, Math.sin(time * 0.45 * TAU)) ** 4;
      ladder.forEach((size, k) => {
        const come = coarse.has(size) ? base : at(T, S.ladder, 0.05 + k * 0.05, 0.6 + k * 0.05);
        const x = 3.5 - 0.77 + k * 0.22;
        const move = size === playing ? time * 0.45 : 0;
        if (!changed[k](come, size === playing ? 1 : 0, move, this.tint)) return;
        for (let i = 0; i < per; i++) {
          let d = frac(i / per + move * 0.12) * loop;
          let [y, z, a] = [0, 0, 0];
          if (d < straight) [y, z, a] = [bottom + d, r, 0];
          else if ((d -= straight) < Math.PI * r) [y, z, a] = [top + Math.sin(d / r) * r, Math.cos(d / r) * r, -d / r];
          else if ((d -= Math.PI * r) < straight) [y, z, a] = [top - d, -r, Math.PI];
          else [y, z, a] = [bottom - Math.sin((d - straight) / r) * r, -Math.cos((d - straight) / r) * r, Math.PI - (d - straight) / r];
          this.set(cards, k * per + i, x, y + (1 - come) * 7, 0.1 + z, come > 0.001 ? 1 : 0, 1, 1, a, 0, 0);
          cards.setColorAt(k * per + i, size === playing ? this.c.copy(kit.color.enamel).lerp(kit.color.blue, 0.55) : kit.color.enamel);
        }
      });
      cards.frustumCulled = base === 1 && at(T, S.ladder, 0.05 + ladder.length * 0.05, 0.6 + ladder.length * 0.05) === 1;
      cards.boundingSphere ??= new THREE.Sphere(middle, 1.9);
      this.flush(cards);
    });
  }

  private roof() {
    const { kit } = this;
    const { gbs, tflops } = ceilings();
    const [lo, hi] = [0.5, 1000];
    const X = (ai: number) => -5.3 + (Math.log10(ai / lo) / Math.log10(hi / lo)) * 10;
    const low = (gbs / 1000) * lo;
    const Y = (t: number) => 5.75 + Math.log10(t / low) * 0.62;
    const ridge = (tflops * 1000) / gbs;
    const g = this.group([0, 0, -0.95]);
    const beam = (a: V3, b: V3) => {
      const d = Math.hypot(b[0] - a[0], b[1] - a[1]);
      kit.mesh(g, kit.box(d + 0.1, 0.12, 0.3, 0.04), "dark", [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2, 0], [0, 0, Math.atan2(b[1] - a[1], b[0] - a[0])]);
    };
    beam([X(lo), Y(low), 0], [X(ridge), Y(tflops), 0]);
    beam([X(ridge), Y(tflops), 0], [X(hi), Y(tflops), 0]);
    for (const [x, y] of [[X(lo) + 0.2, Y(low)], [X(ridge), Y(tflops)], [X(hi) - 0.2, Y(tflops)]]) kit.mesh(g, kit.rod(0.05, y), "steel", [x, y / 2, -0.25]);
    kit.text(g, `${gbs} GB/s`, 0.16, [X(3), Y((gbs / 1000) * 3) + 0.24, 0.12], { turn: [0, 0, Math.atan2(Y(tflops) - Y(low), X(ridge) - X(lo))], color: "#8a836f" });
    kit.text(g, `${tflops} TFLOP/s`, 0.16, [X(330), Y(tflops) + 0.24, 0.12], { color: "#8a836f" });
    const lamps = ["1", "16"].flatMap((rows) => gemmOps.map((op) => [X(roofline(op, rows, "FLOP/byte")), Y(roofline(op, rows, "TFLOP/s")), Y(Math.min((gbs / 1000) * roofline(op, rows, "FLOP/byte"), tflops)), rows === "1" ? 1 : 0] as const));
    lamps.forEach(([x, y, roofY, one], i) => {
      const z = 0.05 + (i % 3) * 0.08;
      kit.mesh(g, kit.rod(0.008, Math.max(0.05, roofY - y + 0.2), 6), "steel", [x, (roofY + y) / 2, z]);
      kit.mesh(g, new THREE.SphereGeometry(0.1, 20, 14), one ? "blue" : "pink", [x, y - 0.1, z]);
    });
    this.put(g, S.roof);
    this.anchor("slope", [X(4), Y((gbs / 1000) * 4), -0.95], [1.8, 0.7, 0.3], S.roof);
    this.anchor("level", [X(330), Y(tflops), -0.95], [2.6, 0.3, 0.3], S.roof);
    this.anchor("lamps", [lamps[0][0], lamps[0][1] - 0.1, -0.8], [0.7, 0.5, 0.4], S.roof);
  }

  private roll() {
    const { kit, trace } = this;
    const g = this.group([4.35, 0, 2.55]);
    kit.mesh(g, kit.box(1.9, 0.1, 0.6), "dark", [0, 0.05, 0]);
    for (const x of [-0.88, 0.88]) kit.mesh(g, kit.box(0.07, 1.5, 0.2), "enamel", [x, 0.8, 0]);
    for (const y of [0.3, 1.4]) kit.mesh(g, kit.rod(0.13, 1.7, 28), "paper", [0, y, 0], [0, 0, Math.PI / 2]);
    const tex = kit.canvas(512, 1024, (c, w, h) => {
      c.fillStyle = "#fbf8f4";
      c.fillRect(0, 0, w, h);
      if (!trace) return;
      const end = trace.steps[trace.steps.length - 1].end_s;
      const lane = w / trace.requests.length;
      const order = new Map(trace.requests.map((r, i) => [r.id, i]));
      for (const step of trace.steps) {
        const y = h - (step.start_s / end) * h;
        c.fillStyle = step.kind === "prefill" ? "#c4708b" : "#3d7099";
        for (const seq of step.seqs) c.fillRect((order.get(seq) ?? 0) * lane + lane * 0.2, y, lane * 0.6, step.kind === "prefill" ? 5 : 2);
      }
    });
    tex.wrapT = THREE.RepeatWrapping;
    tex.repeat.y = 0.45;
    const sheet = new THREE.MeshStandardMaterial({ map: tex, roughness: 0.92, side: THREE.DoubleSide });
    kit.mesh(g, new THREE.PlaneGeometry(1.62, 1.12), sheet, [0, 0.85, 0.13]);
    this.put(g, S.roll, { from: DOWN });
    this.anchor("roll", [4.35, 0.8, 2.6], [1.8, 1.5, 0.4], S.roll);
    this.ticks.push((T, time) => (tex.offset.y = frac(time * 0.03)));
  }

  private gate() {
    const { kit } = this;
    const g = this.group([0.52, 4.5, 0.36]);
    kit.mesh(g, kit.box(3.5, 0.05, 0.42), "dark", [0, -0.1, 0]);
    for (const x of [-1.74, 1.74]) kit.mesh(g, kit.box(0.06, 0.34, 0.42), "enamel", [x, 0.04, 0]);
    kit.mesh(g, kit.box(3.5, 0.12, 0.03), "enamel", [0, -0.06, 0.21]);
    this.put(g, S.gate);
    const label = (n: string, step: number, out = Infinity) => this.put(kit.text(this.root, n, 0.1, [1.6, 4.44, 0.59]), step, { from: UP, out, to: UP });
    const budget = barsAt(S.gate).bars.find((b) => b.highlight)!.label.replace(/\D/g, "");
    const fixed = barsAt(S.bolted).bars.find((b) => b.highlight)!.label.replace(/\D/g, "");
    label(budget, S.gate, S.bolted);
    label(fixed, S.bolted);
    for (const x of [-1.6, -0.55, 0.55, 1.2]) this.put(kit.mesh(this.root, kit.rod(0.045, 0.06, 6), "blue", [0.52 + x, 4.44, 0.6], [Math.PI / 2, 0, 0]), S.bolted, { from: [0, 0, 5], a: 0.4 });
    this.anchor("gate", [0.52, 4.5, 0.4], [3.6, 0.4, 0.5], S.gate);
    this.anchor("prompt", [1.2, 4.55, 0.4], [1.6, 0.25, 0.4], S.gate, S.gate + 1);
    this.ticks.push((T, time, on) => {
      const w = Math.max(on(S.gate), on(S.bolted), 0.8 * at(T, S.gate));
      if (!g.visible) return;
      const slots = 22;
      const decode = 8;
      const beat = time * 0.6;
      const f = smooth(frac(beat) * 1.8);
      for (let i = 0; i < slots; i++) {
        const x = -1.12 + i * 0.156;
        const s = 0.12 * w;
        const fall = smooth(f * 1.5 - (i / slots) * 0.4);
        this.emit(x, g.position.y + mix(0.62, 0, fall), 0.36, s * smooth(fall * 8), 0.12, 0.2, i < decode ? kit.color.blue : kit.color.pink);
      }
    });
  }

  private backRanks() {
    const { kit } = this;
    const count = BACK * RANK * LAYERS;
    const wheels = kit.many(this.root, new THREE.CylinderGeometry(0.16, 0.16, 0.1, 14), "enamel", count, false);
    const rods = kit.many(this.root, kit.rod(0.03, 3.2, 8), "steel", BACK * RANK, false);
    const x = (c: number) => -2.6 + c * 0.42;
    const z = (r: number) => -1.7 - r * 0.46;
    this.anchor("ranks", [0.5, 2.4, z(KEEP / 2)], [6.4, 2.9, 1.6], S.sweep);
    const changed = watch();
    this.ticks.push((T, time) => {
      const p = at(T, S.sweep, 0, 1);
      wheels.visible = rods.visible = p > 0;
      if (!wheels.visible) return;
      const sink = at(T, S.sweep + 1, 0, 0.9);
      const beat = time * 0.45;
      const fresh = changed(p, sink, this.tint);
      const ranks = sink === 1 ? KEEP : BACK;
      wheels.count = ranks * RANK * LAYERS;
      rods.count = ranks * RANK;
      for (let r = 0; r < ranks; r++) {
        const up = smooth(p * 1.7 - (r / BACK) * 0.7) * (r < KEEP ? 1 : 1 - sink);
        const dy = -4.6 * (1 - up);
        const gone = up < 0.002;
        for (let c = 0; c < RANK; c++) {
          const k = r * RANK + c;
          if (fresh) {
            this.set(rods, k, x(c), 2.35 + dy, z(r), gone ? 0 : 1);
            rods.setColorAt(k, kit.color.steel);
          }
          const local = beat - c * 0.05 - (r + 1) * 0.11;
          const f = local - Math.floor(local);
          for (let l = 0; l < LAYERS; l++) {
            const t = clamp01(f * 1.55 - (l / LAYERS) * 0.9);
            const lit = t > 0 ? clamp01(1 - t * 2.6) : 0;
            if (fresh) this.set(wheels, k * LAYERS + l, x(c), wheelY(l) + dy, z(r), gone ? 0 : 1);
            wheels.setColorAt(k * LAYERS + l, this.c.copy(kit.color.enamel).lerp(kit.color.blue, lit * 0.8));
          }
        }
      }
      if (fresh) this.settle(wheels, rods);
      else this.paint(wheels);
    });
  }

  private tiles() {
    const { kit } = this;
    const n = 8;
    const g = this.group([-4.35, 5.35, 0.1]);
    kit.mesh(g, kit.box(1.72, 1.66, 0.07), "dark");
    for (const x of [-0.7, 0.7]) kit.mesh(g, kit.box(0.08, 0.3, 0.5), "steel", [x, -0.8, 0]);
    this.put(g, S.tiles);
    const bar = this.live(this.group([0, 0, 0.1], g));
    kit.mesh(bar, kit.box(1.7, 0.03, 0.05), "pink", [0, 0.1, 0]);
    kit.mesh(bar, kit.box(1.7, 0.03, 0.05), "pink", [0, -0.1, 0]);
    this.anchor("tiles", [-4.35, 5.35, 0.15], [1.7, 1.6, 0.2], S.tiles);
    this.anchor("warpbar", [-3.6, 5.05, 0.2], [0.4, 0.3, 0.2], S.tiles);
    this.ticks.push((T, time) => {
      if (!g.visible) return;
      const t = frac(time / 9) * n;
      const row = Math.min(n - 1, Math.floor(t));
      const inRow = (t - row) * (row + 1) * 1.15;
      const y = (r: number) => 0.68 - r * 0.195;
      bar.position.y = mix(y(Math.max(0, row - 1)), y(row), smooth((t - row) * 5));
      for (let r = 0; r < n; r++)
        for (let c = 0; c <= r; c++) {
          const done = r < row || (r === row && c < inRow);
          const now = r === row && Math.floor(inRow) === c;
          this.emit(g.position.x - 0.68 + c * 0.195, g.position.y + y(r), g.position.z + 0.05 + (now ? 0.05 : 0), 0.17, 0.17, 0.05, now ? kit.color.pink : done ? kit.color.blue : kit.color.enamel);
        }
    });
  }

  private copyArm() {
    const { kit } = this;
    const g = this.group();
    const path: V3[] = [[-1.35, 0.5, 1.75], [-1.42, 1.3, 1.6], [-1.42, 3, 1.35], [-1.38, 4.4, 1], [-1.1, 4.85, 0.6], [-0.75, 4.72, 0.42]];
    kit.tube(g, path, 0.035, "steel", 60);
    kit.mesh(g, kit.box(0.34, 0.14, 0.3), "pink", [-1.2, 0.46, 1.78]);
    this.put(g, S.guess, { from: [0, 0, 5], out: S.shard, to: [3.62, 0, 0], stay: true });
    this.anchor("copyarm", [-1.42, 2.4, 1.45], [0.4, 2.6, 0.4], S.guess);
    const curve = new THREE.CatmullRomCurve3(path.map((p) => new THREE.Vector3(...p)));
    const v = new THREE.Vector3();
    this.ticks.push((T, time, on) => {
      const w = Math.max(on(S.guess), 0.7 * at(T, S.guess));
      if (!g.visible) return;
      for (let i = 0; i < 6; i++) {
        const t = frac(time * 0.22 + i * 0.07);
        curve.getPointAt(t, v);
        this.emit(v.x + g.position.x, v.y, v.z, 0.13 * w * smooth((1 - t) * 12), 0.13, 0.13, kit.color.pink);
      }
    });
  }

  private shards() {
    const { kit } = this;
    const per = 36;
    const halves = kit.many(this.root, kit.box(0.022, 0.29, 0.9, 0.006), "enamel", per * 3 * 2);
    const racks = [-6.55, -7.75].map((x, r) => {
      const g = this.group([x, 0, -0.75]);
      for (const dx of [-0.5, 0.5]) for (const z of [-0.5, 0.5]) kit.mesh(g, kit.box(0.06, 2.2, 0.06), "dark", [dx, 1.1, z]);
      for (const y of [0.2, 0.66, 1.12, 1.58, 2.18]) kit.mesh(g, kit.box(1.06, 0.035, 1.06), "enamel", [0, y, 0]);
      for (const dx of [-0.16, 0.16]) kit.mesh(g, kit.box(0.09, 0.5, 0.92), "blue", [dx, 1.86, 0]);
      kit.text(g, `rank ${r}`, 0.12, [0, 2.32, 0.5], { color: "#8a836f" });
      return this.put(kit.fuse(g), S.shard, { from: DOWN, a: r * 0.1, b: 0.6 + r * 0.1 });
    });
    this.anchor("ranks2", [-7.15, 0.85, -0.75], [2.3, 1.5, 1.1], S.shard);
    this.anchor("wholeplates", [-6.55, 1.86, -0.7], [0.6, 0.5, 1], S.shard, S.ranks);
    const rail = this.group();
    kit.tube(rail, [[-7.75, 2.4, -0.9], [-7.6, 4.75, -0.9], [-6.4, 4.98, -0.9], [-3, 4.98, -0.9], [-1.4, 4.98, -0.9], [-0.9, 4.6, -0.75], [-0.9, 4.3, -0.6]], 0.05, "steel", 90);
    kit.tube(rail, [[-6.55, 2.4, -0.9], [-6.5, 4.4, -0.9], [-6.1, 4.98, -0.9]], 0.05, "steel");
    kit.mesh(rail, new THREE.TorusGeometry(0.2, 0.05, 12, 36), "blue", [-6, 4.98, -0.9]);
    kit.mesh(rail, kit.box(0.24, 0.05, 0.05), "blue", [-6, 4.98, -0.9]);
    kit.mesh(rail, kit.box(0.05, 0.24, 0.05), "blue", [-6, 4.98, -0.9]);
    this.put(rail, S.ranks);
    this.anchor("sumrail", [-6, 4.98, -0.9], [0.7, 0.6, 0.3], S.ranks);
    const changed = watch();
    this.ticks.push((T, time, on) => {
      const p = at(T, S.shard, 0.35, 1);
      halves.visible = p > 0;
      if (!halves.visible) return;
      const w = on(S.ranks);
      const turn = Math.floor(time / 1.6) % 2;
      const fresh = changed(T, w > 0 ? turn : 0, this.tint);
      for (let r = 0; r < 2 && fresh; r++)
        for (let s = 0; s < 3; s++)
          for (let i = 0; i < per; i++) {
            const k = (r * 3 + s) * per + i;
            const q = smooth(p * 1.5 - (i / per) * 0.5);
            this.set(halves, k, mix(-5.2, racks[r].position.x - 0.42 + i * 0.024, q), mix(2.6, 0.4 + s * 0.46, q) + Math.sin(q * Math.PI) * 1.2, mix(-0.4, -0.75, q), q > 0 ? 1 : 0);
            halves.setColorAt(k, this.c.copy(kit.color.enamel).lerp(kit.color.blue, w > 0 && turn === r ? 0.7 * w : 0).multiplyScalar(0.88 + 0.12 * hash(i, r)));
          }
      if (fresh) this.settle(halves);
      for (let i = 0; i < 4 && w > 0; i++) {
        const t = frac(time / 1.6);
        const x = turn ? -7.7 : -6.5;
        this.emit(mix(x, -6, smooth(t * 2 - 0.6)), mix(2.6, 4.98, smooth(t * 1.6)) - i * 0.1, -0.85, 0.12 * w * smooth((1 - t) * 8), 0.08, 0.12, kit.color.pink);
      }
    });
  }

  private coins() {
    const { kit } = this;
    const { bars } = barsAt(S.coins);
    const g = this.group([-2.55, 0, 2.7]);
    kit.mesh(g, kit.box(1.5, 0.24, 0.62), "dark", [0, 0.12, 0]);
    bars.forEach((b, i) => kit.text(g, b.label, 0.095, [-0.48 + i * 0.48, 0.12, 0.316], { color: "#f2eee4" }));
    this.put(g, S.coins, { from: DOWN });
    this.anchor("coins", [-3.03, 0.86, 2.7], [0.4, 1.3, 0.4], S.coins);
    this.anchor("rates", [-2.31, 0.3, 2.7], [1, 0.6, 0.64], S.coins);
    const top = Math.max(...bars.map((b) => b.value));
    const unit = 1.25 / 26;
    const total = bars.map((b) => Math.max(1, Math.round((b.value / top) * 26)));
    const coins = kit.many(this.root, kit.rod(0.17, unit * 0.9, 28), "steel", total.reduce((a, b) => a + b, 0));
    const changed = watch();
    this.ticks.push((T) => {
      const p = at(T, S.coins, 0.3, 1);
      coins.visible = p > 0;
      if (!coins.visible || !changed(p, this.tint)) return;
      let k = 0;
      total.forEach((n, i) => {
        for (let j = 0; j < n; j++, k++) {
          const q = smooth(p * 1.8 - (j / 26) * 0.8);
          this.set(coins, k, -3.03 + i * 0.48 + (hash(j, i) - 0.5) * 0.02, 0.24 + unit * (j + 0.5) + (1 - q) * 5, 2.7 + (hash(i, j) - 0.5) * 0.02, q > 0 ? 1 : 0);
          coins.setColorAt(k, bars[i].highlight ? kit.color.blue : kit.color.enamel);
        }
      });
      this.settle(coins);
    });
  }

  private bigModels() {
    const { kit } = this;
    const { gb, files, vramGb } = mappedScene;
    const small = 0.86;
    const each = (small ** 3 * gb) / vramGb / files;
    const [w, d] = [1.72, 1.2];
    const h = each / (w * d);
    const z = -5.4;
    const crates = Array.from({ length: files }, (_, i) => {
      const g = this.group([-5.6 + i * (w + 0.12), h / 2, z]);
      kit.mesh(g, kit.box(w, h, d, 0.03), "steel");
      for (let k = 0; k < 7; k++) kit.mesh(g, kit.box(0.05, h * 0.96, 0.05), "dark", [-w / 2 + 0.12 + (k * (w - 0.24)) / 6, 0, -d / 2]);
      kit.mesh(g, kit.box(w * 0.7, 0.24, 0.03), "blue", [0, h / 2 - 0.3, -d / 2 - 0.04]);
      kit.text(g, `file ${files - i}`, 0.15, [0, h / 2 - 0.3, -d / 2 - 0.06], { color: "#fbf8f4" }).rotation.y = Math.PI;
      return this.put(kit.fuse(g), S.crates, { from: [0, -h - 1, 0], a: i * 0.06, b: 0.6 + i * 0.06 });
    });
    this.anchor("crates", [-0.1, h * 0.7, z], [files * (w + 0.12), h * 0.6, d], S.crates);
    const cube = kit.mesh(this.root, kit.box(small, small, small, 0.04), "blue", [5.6, small / 2, -2.6]);
    this.put(cube, S.crates, { from: UP });
    this.anchor("vramblock", [5.6, small / 2, -2.6], [small, small, small], S.crates);

    const rack = this.group([5.95, 0, 0.1]);
    const side = Math.sqrt(expertsScene.experts);
    kit.mesh(rack, kit.box(0.4, 0.3, 1.9), "dark", [0, 0.15, 0]);
    kit.mesh(rack, kit.box(0.34, 1.9, 1.84), "enamel", [0, 1.25, 0]);
    rack.rotation.y = -Math.PI / 2;
    this.put(rack, S.experts, { from: DOWN });
    const fronts = kit.many(this.root, kit.box(0.19, 0.19, 0.06, 0.02), "enamel", side * side);
    this.anchor("experts", [5.95, 1.25, 0.3], [1.8, 1.8, 0.3], S.experts);
    for (const [i, name] of ["pick", "gather", "add back"].entries()) {
      const g = this.group([5.32 + i * 0.63, 2.5, 0.16]);
      const [bw, bh] = [0.56, 0.36];
      for (const y of [-bh / 2, bh / 2]) kit.mesh(g, kit.box(bw, 0.035, 0.3), "pink", [0, y, 0]);
      for (const x of [-bw / 2, bw / 2]) kit.mesh(g, kit.box(0.035, bh, 0.3), "pink", [x, 0, 0]);
      kit.text(g, name, 0.085, [0, 0, 0.1], { color: "#8a836f" });
      this.put(g, S.experts, { from: UP, a: 0.2 + i * 0.1, b: 0.8 + i * 0.1 });
    }
    this.anchor("sockets", [5.95, 2.5, 0.2], [1.9, 0.45, 0.4], S.experts);

    const cache = kit.mesh(this.root, kit.box(0.42, 0.34, 0.42, 0.04), "blue", [-3.2, 4.68, -0.2]);
    this.put(cache, S.cache);
    this.anchor("cache", [-3.2, 4.68, -0.2], [0.5, 0.45, 0.5], S.cache);

    this.ticks.push((T, time, on) => {
      const p = at(T, S.experts, 0.2, 1);
      fronts.visible = p > 0;
      if (p > 0) {
        const turn = Math.floor(time / 1.8);
        const f = frac(time / 1.8);
        for (let i = 0; i < side * side; i++) {
          let lit = 0;
          for (let k = 0; k < expertsScene.perToken; k++) if (Math.floor(hash(turn, k) * side * side) === i) lit = Math.sin(f * Math.PI);
          const x = 5.95 - 0.77 + (i % side) * 0.22;
          this.set(fronts, i, x, 0.48 + Math.floor(i / side) * 0.22 - (1 - p) * 3.4, 0.3 + lit * 0.07);
          fronts.setColorAt(i, this.c.copy(kit.color.enamel).lerp(kit.color.blue, lit));
        }
        this.flush(fronts);
      }
      const w = Math.max(on(S.crates) * 0.6, on(S.cache));
      const n = on(S.cache) > on(S.crates) ? streamedScene.perToken * 2 : 4;
      for (let i = 0; i < n && w > 0; i++) {
        const t = frac(time * 0.16 + i / n);
        const from = crates[i % files].position.x;
        const goal: V3 = n > 4 ? [-3.2, 4.8, -0.2] : [5.6, 0.95, -2.6];
        const k = smooth(t);
        this.emit(mix(from, goal[0], k), mix(h, goal[1], k) + Math.sin(k * Math.PI) * 1.7, mix(z, goal[2], k), 0.2 * w * smooth(t * 10) * smooth((1 - t) * 12), 0.05, 0.26, kit.color.pink);
      }
    });
  }

  private reference() {
    const { kit } = this;
    const [x, z] = [-1.28, 0.98];
    const g = this.group([x, 0, z]);
    kit.mesh(g, kit.rod(0.03, 3.4), "steel", [0, 2.05, 0]);
    kit.mesh(g, kit.rod(0.16, 0.1), "dark", [0, 0.36, 0]);
    kit.mesh(g, kit.box(0.86, 0.2, 0.04), "dark", [0, 3.94, 0.14]);
    kit.text(g, "llama.cpp", 0.12, [0, 3.94, 0.17], { color: "#f2eee4" });
    this.put(g, S.layers);
    const wheels = kit.many(this.root, kit.rod(0.13, 0.1, 28), "steel", LAYERS);
    const links = kit.many(this.root, kit.box(0.03, 0.03, 1, 0.01), "enamel", LAYERS);
    this.anchor("reference", [-1.15, 2.4, 0.72], [0.5, 2.9, 0.7], S.layers);
    const tiny = kit.mesh(this.root, kit.box(0.16, 0.16, 0.16, 0.02), "pink", [-1.2, 0.4, 1.75]);
    this.put(tiny, S.layers);
    this.anchor("tiny", [-1.2, 0.4, 1.75], [0.3, 0.3, 0.3], S.layers);
    const [dx, dz] = [colX(0) - x, colZ(0) - z];
    const len = Math.hypot(dx, dz);
    this.ticks.push((T, time) => {
      const p = at(T, S.layers, 0, 0.8);
      wheels.visible = links.visible = p > 0;
      if (!wheels.visible) return;
      const head = T > S.layers - 0.1 ? frac(time / 6) * LAYERS * 1.5 : 0;
      for (let l = 0; l < LAYERS; l++) {
        const y = wheelY(l);
        this.set(wheels, l, x, y + (1 - p) * 7, z, 1, 1, 1, 0, l * 0.7);
        wheels.setColorAt(l, kit.color.steel);
        const lit = clamp01(head - l);
        this.set(links, l, x + dx / 2, y, z + dz / 2, p, p, (len - 0.28) * smooth(p * 2 - 1), 0, Math.atan2(dx, dz));
        links.setColorAt(l, this.c.copy(kit.color.steel).lerp(kit.color.blue, lit));
      }
      this.flush(wheels, links);
    });
  }

  private feed() {
    const { kit } = this;
    const [w, h] = [2048, 64];
    const tall = 0.4;
    const texture = kit.canvas(w, h, (c) => {
      c.fillStyle = "#fbf8f4";
      c.fillRect(0, 0, w, h);
      c.fillStyle = "#2b2a24";
      c.font = `600 40px ${kit.fonts.mono}`;
      c.textBaseline = "middle";
      for (const x of [24, 24 + w / 2]) c.fillText(QUESTION, x, h / 2 + 2, w / 2 - 80);
    });
    texture.wrapS = THREE.RepeatWrapping;
    const path = new THREE.CatmullRomCurve3([[-7.6, 0.34, 3.55], [-5.4, 0.34, 3.6], [-3.2, 0.34, 3.6], [-1.9, 0.38, 3.45], [-1.42, 0.5, 2.9], [-1.42, 0.68, 2.1], [-1.66, 0.8, 1.45]].map((p) => new THREE.Vector3(...(p as V3))));
    const length = path.getLength();
    const position: number[] = [];
    const uv: number[] = [];
    const index: number[] = [];
    const n = 90;
    for (let i = 0; i <= n; i++) {
      const p = path.getPointAt(i / n);
      const u = ((i / n) * length) / ((w / h) * tall);
      position.push(p.x, p.y + tall / 2, p.z, p.x, p.y - tall / 2, p.z);
      uv.push(u, 1, u, 0);
      if (i < n) index.push(i * 2, i * 2 + 1, i * 2 + 2, i * 2 + 1, i * 2 + 3, i * 2 + 2);
    }
    const geometry = new THREE.BufferGeometry();
    geometry.setAttribute("position", new THREE.Float32BufferAttribute(position, 3));
    geometry.setAttribute("uv", new THREE.Float32BufferAttribute(uv, 2));
    geometry.setIndex(index);
    geometry.computeVertexNormals();
    const strip = kit.mesh(this.root, geometry, new THREE.MeshStandardMaterial({ map: texture, roughness: 0.9, side: THREE.DoubleSide }));
    this.put(strip, FINAL, { from: [-9, 0, 0] });
    this.anchor("feed", [-6, -0.02, 4], [3, 0.1, 0.3], FINAL);
    this.anchor("paper", [1.2, 0.1, 2.9], [2.4, 0.3, 0.6], FINAL);
    this.ticks.push((T, time) => {
      const beat = time * 0.45;
      if (strip.visible) texture.offset.x = -(Math.floor(beat) + smooth(frac(beat) * 2)) * 0.02;
    });
  }

  private drawing() {
    this.update(FINAL, 0);
    this.root.updateMatrixWorld(true);
    const position: number[] = [];
    const steps: number[] = [];
    const v = new THREE.Vector3();
    const line = (matrix: THREE.Matrix4, step: number, ...points: V3[]) => {
      for (const p of points) {
        v.set(...p).applyMatrix4(matrix);
        position.push(v.x, v.y, v.z);
        steps.push(step);
      }
    };
    const draw = ({ size: [w, h, d], round, matrix }: Frame, step: number) => {
      if (round) {
        const n = 20;
        for (const y of [-h / 2, h / 2]) for (let i = 0; i < n; i++) line(matrix, step, ...[i, i + 1].map((k): V3 => [Math.cos((k / n) * TAU) * w, y, Math.sin((k / n) * TAU) * w]));
        for (let i = 0; i < 4; i++) line(matrix, step, ...[-h / 2, h / 2].map((y): V3 => [Math.cos((i / 4) * TAU) * w, y, Math.sin((i / 4) * TAU) * w]));
        return;
      }
      for (const a of [-0.5, 0.5]) for (const b of [-0.5, 0.5]) line(matrix, step, [-w / 2, a * h, b * d], [w / 2, a * h, b * d], [a * w, -h / 2, b * d], [a * w, h / 2, b * d], [a * w, b * h, -d / 2], [a * w, b * h, d / 2]);
    };
    for (const m of this.moves) {
      if (m.step > S.roof || m.bench || m.out !== Infinity) continue;
      m.o.traverse((o) => {
        const frames = (o as THREE.Mesh).geometry?.userData.frames as Frame[] | undefined;
        for (const f of frames ?? []) if (Math.max(...f.size) > 0.2) draw({ ...f, matrix: o.matrixWorld.clone().multiply(f.matrix) }, m.step);
      });
    }
    for (let c = 0; c < FRONT; c++)
      for (let l = 0; l < LAYERS; l += c ? 7 : 3) draw({ size: [0.17, 0.105, 0.17], round: true, matrix: new THREE.Matrix4().setPosition(colX(c), wheelY(l), colZ(c)) }, c ? S.tickets : S.kernels);
    const geometry = new THREE.BufferGeometry();
    geometry.setAttribute("position", new THREE.Float32BufferAttribute(position, 3));
    geometry.setAttribute("born", new THREE.Float32BufferAttribute(steps, 1));
    const material = new THREE.ShaderMaterial({
      uniforms: this.lines,
      transparent: true,
      depthWrite: false,
      vertexShader: "attribute float born; uniform float T; varying float a; void main() { a = 1.0 - smoothstep(born - 1.0, born - 0.2, T); gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0); }",
      fragmentShader: "uniform vec3 tint; uniform float strength; varying float a; void main() { if (a < 0.01) discard; gl_FragColor = vec4(tint, a * strength);\n#include <colorspace_fragment>\n}",
    });
    const lines = new THREE.LineSegments(geometry, material);
    lines.frustumCulled = false;
    this.root.add(lines);
  }

  private bench(step: number) {
    const { kit } = this;
    const { bars, digits } = barsAt(step);
    const deep = bars.length * 0.4 + 0.3;
    const g = this.group([0.4, 0, 3.5 + deep / 2]);
    kit.mesh(g, kit.box(7.6, 0.16, deep, 0.04), "dark", [0, 0.08, 0]);
    const max = Math.max(...bars.map((b) => b.value));
    bars.forEach((b, i) => {
      const length = (5.1 * b.value) / max;
      const z = -deep / 2 + 0.35 + i * 0.4;
      kit.mesh(g, kit.box(length, 0.05, 0.27, 0.01), b.highlight ? "blue" : "paper", [-1.6 + length / 2, 0.19, z]);
      kit.text(g, b.label, 0.15, [-1.72, 0.17, z], { turn: [-Math.PI / 2, 0, 0], color: "#f2eee4", align: "right" });
      kit.text(g, b.value.toLocaleString("en-US", { minimumFractionDigits: digits, maximumFractionDigits: digits }), 0.14, [-1.52, 0.222, z], { turn: [-Math.PI / 2, 0, 0], align: "left", color: b.highlight ? "#fbf8f4" : "#2b2a24" });
    });
    this.put(g, step, { from: [0, -1.2, 0], out: step + 1, to: [0, -1.2, 0] });
    this.moves[this.moves.length - 1].bench = true;
    this.anchors.set(`bench${step}`, { box: new THREE.Box3().setFromCenterAndSize(new THREE.Vector3(0.4, 0.2, 3.5 + deep / 2), new THREE.Vector3(7.6, 0.3, deep)), in: step, out: step + 1 });
  }
}
