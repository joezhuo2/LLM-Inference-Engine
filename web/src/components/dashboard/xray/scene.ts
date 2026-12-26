import * as THREE from "three";
import { clamp01, isDark, Kit, mix } from "@/components/engine/kit";
import { FREE, RESERVED, type DashModel } from "@/lib/dashboard/model";
import { cellKey, type Deck, type Span, spanAt } from "@/lib/dashboard/layer-times";
import { SLOTS } from "../feed";

export type Picked = { kind: "op"; op: string; layer: number | null } | { kind: "blocks"; first: number; count: number } | { kind: "request"; id: number };

export type View = {
  deck: Deck;
  peak: number;
  warmest: number;
  prefill: boolean;
  progress: number | null;
  rows: number[];
  model: DashModel;
  blocks: number;
  picked: Picked | null;
};

type Options = { canvas: HTMLCanvasElement; host: HTMLElement; reduced: boolean; onFrame: (scene: Scene) => void; onLost: () => void };
type Bar = { op: string; layer: number | null; x: number; z: number; w: number; d: number; h: number; heat: number; hot: number };
type Tile = { x: number; z: number; fill: number; held: number; slot: number };

const FOV = 24;
const PITCH = 0.5;
const LANE = 0.84;
const GUTTER = 3.3;
const PHONE_GUTTER = 1.7;
const TALL = 1.7;
const MAX_TILES = 2048;
const MAX_ROWS = 64;
const RACK_ROWS = 16;
const rad = THREE.MathUtils.degToRad;

export class Scene {
  readonly spots = new Map<string, THREE.Vector3>();
  width = 1;
  height = 1;
  private renderer: THREE.WebGLRenderer;
  private scene = new THREE.Scene();
  private camera = new THREE.PerspectiveCamera(FOV, 1, 0.5, 120);
  private kit = new Kit();
  private hemi = new THREE.HemisphereLight("#ffffff", "#8c8470", 1);
  private key = new THREE.DirectionalLight("#fff3df", 2);
  private spark = new THREE.PointLight("#ffffff", 0, 3.2, 1.4);
  private shadow = new THREE.ShadowMaterial({ opacity: 0.2 });
  private slab = new THREE.MeshStandardMaterial({ roughness: 0.7 });
  private stage = new THREE.Group();
  private bars: Bar[] = [];
  private barMesh: THREE.InstancedMesh | null = null;
  private tiles: Tile[] = [];
  private tileMesh: THREE.InstancedMesh | null = null;
  private tileSize = 0.3;
  private perTile = 1;
  private chips: THREE.InstancedMesh | null = null;
  private chipIds: number[] = [];
  private beads: THREE.InstancedMesh | null = null;
  private sheet: THREE.Mesh<THREE.PlaneGeometry, THREE.MeshBasicMaterial> | null = null;
  private outline: THREE.LineSegments<THREE.EdgesGeometry, THREE.LineBasicMaterial>;
  private hover: THREE.LineSegments<THREE.EdgesGeometry, THREE.LineBasicMaterial>;
  private shape = "";
  private knots: [number, number][] = [];
  private depth = 1;
  private view: View | null = null;
  private hovered: Picked | null = null;
  private span = -1;
  private raf = 0;
  private last = 0;
  private visible = false;
  private gone = false;
  private corners: THREE.Vector3[] = [];
  private turn = { az: 0, el: 0 };
  private turnGoal = { az: 0, el: 0 };
  private ray = new THREE.Raycaster();
  private m = new THREE.Matrix4();
  private q = new THREE.Quaternion();
  private p = new THREE.Vector3();
  private s = new THREE.Vector3();
  private c = new THREE.Color();
  private undo: (() => void)[] = [];

  constructor(private options: Options) {
    this.renderer = new THREE.WebGLRenderer({ canvas: options.canvas, antialias: true, alpha: true, powerPreference: "high-performance" });
    this.renderer.setClearColor(0, 0);
    this.renderer.toneMapping = THREE.NeutralToneMapping;
    this.renderer.shadowMap.enabled = true;
    this.renderer.shadowMap.type = THREE.PCFShadowMap;
    this.key.position.set(-6, 12, 7);
    this.key.castShadow = true;
    this.key.shadow.mapSize.set(2048, 2048);
    Object.assign(this.key.shadow.camera, { left: -11, right: 11, top: 8, bottom: -8, near: 1, far: 32 });
    this.key.shadow.bias = -0.0005;
    this.key.shadow.normalBias = 0.02;
    const ground = new THREE.Mesh(new THREE.PlaneGeometry(80, 80).rotateX(-Math.PI / 2), this.shadow);
    ground.position.y = -0.1;
    ground.receiveShadow = true;
    const edges = new THREE.EdgesGeometry(new THREE.BoxGeometry(1, 1, 1).translate(0, 0.5, 0));
    this.outline = new THREE.LineSegments(edges, new THREE.LineBasicMaterial({ depthTest: false }));
    this.hover = new THREE.LineSegments(edges, new THREE.LineBasicMaterial({ depthTest: false, transparent: true, opacity: 0.6 }));
    this.outline.renderOrder = this.hover.renderOrder = 4;
    this.scene.add(ground, this.hemi, this.key, this.spark, this.stage, this.outline, this.hover);
    this.theme();

    const resize = new ResizeObserver(() => this.resize());
    resize.observe(options.host);
    const seen = new IntersectionObserver(([e]) => {
      this.visible = e.isIntersecting;
      this.wake();
    });
    seen.observe(options.host);
    const theme = new MutationObserver(() => {
      this.theme();
      this.wake();
    });
    theme.observe(document.documentElement, { attributes: true, attributeFilter: ["data-theme"] });
    const onVisibility = () => this.wake();
    document.addEventListener("visibilitychange", onVisibility);
    const onLost = (e: Event) => {
      e.preventDefault();
      if (!this.gone) options.onLost();
    };
    options.canvas.addEventListener("webglcontextlost", onLost);
    this.undo.push(() => resize.disconnect(), () => seen.disconnect(), () => theme.disconnect(), () => document.removeEventListener("visibilitychange", onVisibility), () => options.canvas.removeEventListener("webglcontextlost", onLost));
    this.resize();
  }

  private theme() {
    const dark = isDark();
    this.kit.retint();
    this.hemi.intensity = dark ? 1.4 : 2.5;
    this.key.intensity = dark ? 2 : 2.4;
    this.shadow.opacity = dark ? 0.5 : 0.18;
    if (dark) this.slab.color.set("#504f4b");
    else this.slab.color.copy(this.kit.color.enamel);
    const accent = getComputedStyle(document.documentElement).getPropertyValue("--accent").trim();
    this.outline.material.color.set(accent);
    this.hover.material.color.set(accent);
  }

  still(reduced: boolean) {
    this.options.reduced = reduced;
    this.wake();
  }

  show(view: View) {
    this.view = view;
    this.build(view);
    this.wake();
  }

  private build({ deck, blocks }: View) {
    const upright = this.width < this.height;
    const shape = [deck.lanes.join(), deck.layers, deck.first.length, deck.last.length, blocks, upright].join("|");
    if (shape === this.shape) return;
    this.shape = shape;
    this.stage.traverse((o) => {
      if (o instanceof THREE.InstancedMesh) o.dispose();
    });
    this.stage.clear();
    this.spots.clear();
    const { kit, stage } = this;
    const x0 = (-(deck.layers - 1) / 2) * PITCH;
    const x1 = -x0;
    const left = x0 - (upright ? PHONE_GUTTER : GUTTER);
    const right = x1 + 1.1;
    this.depth = deck.lanes.length * LANE;
    const deckZ = -1.7 - (this.depth - 6) / 2;
    const laneZ = (j: number) => deckZ + (j - (deck.lanes.length - 1) / 2) * LANE;
    const front = deckZ + this.depth / 2;

    kit.mesh(stage, kit.box(deck.layers * PITCH + 0.3, 0.08, this.depth + 0.3, 0.03), this.slab, [0, -0.05, deckZ]).castShadow = false;
    kit.mesh(stage, kit.box(0.8, 0.08, this.depth + 0.3, 0.03), this.slab, [left, -0.05, deckZ]).castShadow = false;
    kit.mesh(stage, kit.box(0.8, 0.08, this.depth + 0.3, 0.03), this.slab, [right, -0.05, deckZ]).castShadow = false;

    this.bars = [];
    const bar = (op: string, layer: number | null, x: number, z: number, w: number, d: number) => this.bars.push({ op, layer, x, z, w, d, h: 0.02, heat: 0, hot: 0 });
    const ends = (list: [string, number][], x: number) =>
      list.forEach(([op], i) => bar(op, null, x, deckZ + (i - (list.length - 1) / 2) * 2.4, 0.5, 1.9));
    ends(deck.first, left);
    for (let layer = 0; layer < deck.layers; layer++) deck.lanes.forEach((op, j) => bar(op, layer, x0 + layer * PITCH, laneZ(j), 0.36, 0.42));
    ends(deck.last, right);
    this.barMesh = kit.many(stage, new THREE.BoxGeometry(1, 1, 1).translate(0, 0.5, 0), "enamel", this.bars.length);

    this.perTile = Math.max(1, Math.ceil(blocks / MAX_TILES));
    const count = Math.ceil(blocks / this.perTile);
    const span = deck.layers * PITCH;
    const cols = Math.ceil(Math.sqrt((count * span) / 2.3));
    const pitch = span / cols;
    const rows = Math.ceil(count / cols);
    this.tileSize = pitch * 0.84;
    const poolZ = front + 0.95;
    kit.mesh(stage, kit.box(span + 0.3, 0.08, rows * pitch + 0.3, 0.03), this.slab, [0, -0.05, poolZ + (rows * pitch) / 2]).castShadow = false;
    this.tiles = Array.from({ length: count }, (_, i) => ({ x: -span / 2 + ((i % cols) + 0.5) * pitch, z: poolZ + (Math.floor(i / cols) + 0.5) * pitch, fill: 0, held: 0, slot: -1 }));
    this.tileMesh = kit.many(stage, new THREE.BoxGeometry(1, 1, 1).translate(0, 0.5, 0), "enamel", count);

    this.chips = kit.many(stage, new THREE.BoxGeometry(1, 1, 1).translate(0, 0.5, 0), "enamel", MAX_ROWS);
    this.beads = kit.many(stage, new THREE.SphereGeometry(1, 20, 14), "enamel", MAX_ROWS);
    this.sheet = new THREE.Mesh(new THREE.PlaneGeometry(this.depth + 0.3, 1.45).rotateY(Math.PI / 2), new THREE.MeshBasicMaterial({ transparent: true, opacity: 0.2, side: THREE.DoubleSide, depthWrite: false }));
    this.sheet.position.set(0, 0.72, deckZ);
    this.sheet.visible = false;
    stage.add(this.sheet);

    this.knots = [[0, left]];
    deck.spans.forEach((s, i) => {
      const next = deck.spans[i + 1];
      if (s.layer === null && next && next.layer !== null) this.knots.push([s.to, x0 - PITCH / 2]);
      if (s.layer !== null && (!next || next.layer !== s.layer)) this.knots.push([s.to, x0 + (s.layer + 0.5) * PITCH]);
    });
    this.knots.push([1, right + 0.7]);

    deck.lanes.forEach((op, j) => this.spots.set(`lane:${op}`, new THREE.Vector3(x0 - 0.6, 0, laneZ(j))));
    for (let layer = 0; layer < deck.layers; layer++) this.spots.set(`layer:${layer}`, new THREE.Vector3(x0 + layer * PITCH, 0, front + 0.36));
    this.spots.set("first", upright ? new THREE.Vector3(left - 0.95, 0, deckZ) : new THREE.Vector3(left, 0, front + 0.36));
    this.spots.set("last", new THREE.Vector3(right + (upright ? 0.9 : 0), 0, front + (upright ? 1.3 : 0.36)));
    this.spots.set("batch", upright ? new THREE.Vector3(left - 1.2, 0, poolZ + 1.15) : new THREE.Vector3(left, 0, poolZ + 2.62));
    this.spots.set("pool", new THREE.Vector3(0, 0, poolZ + rows * pitch + (upright ? 1.4 : 0.42)));
    this.spots.set("out", new THREE.Vector3(right + 0.8, 0.9, deckZ));
    this.corners = [];
    for (const x of [left - 0.5, right + 1.7]) for (const z of [deckZ - this.depth / 2 - 0.1, poolZ + rows * pitch + 0.5]) for (const y of [0, 1.1]) this.corners.push(new THREE.Vector3(x, y, z));
    this.chipAt = (i, n) => {
      const columns = Math.ceil(n / RACK_ROWS);
      const rowsHere = Math.min(n, RACK_ROWS);
      const step = Math.min(0.42, 2.3 / Math.max(1, rowsHere));
      return { x: left + (Math.floor(i / RACK_ROWS) - (columns - 1) / 2) * 0.32, z: poolZ + ((i % RACK_ROWS) + 0.5) * step, w: columns > 1 ? 0.26 : 0.7, d: step * 0.78 };
    };
    kit.mesh(stage, kit.box(1.3, 0.08, 2.6, 0.03), this.slab, [left, -0.05, poolZ + 1.15]).castShadow = false;
  }

  private chipAt: (i: number, n: number) => { x: number; z: number; w: number; d: number } = () => ({ x: 0, z: 0, w: 0, d: 0 });

  private frontAt(progress: number): number {
    for (let i = 1; i < this.knots.length; i++) {
      const [p1, x1] = this.knots[i];
      const [p0, x0] = this.knots[i - 1];
      if (progress <= p1) return mix(x0, x1, p1 > p0 ? (progress - p0) / (p1 - p0) : 1);
    }
    return this.knots.at(-1)?.[1] ?? 0;
  }

  private slotColor(slot: number, out: THREE.Color): THREE.Color {
    const css = this.slotColors;
    return slot >= 0 ? out.copy(css[slot % css.length]) : out.copy(this.kit.color.steel);
  }

  private slotColors: THREE.Color[] = [];

  private readSlots() {
    const s = getComputedStyle(document.documentElement);
    this.slotColors = Array.from({ length: SLOTS }, (_, i) => new THREE.Color(s.getPropertyValue(`--req-${i + 1}`).trim()));
  }

  current(): Span | null {
    return this.view?.progress != null && this.span >= 0 ? this.view.deck.spans[this.span] : null;
  }

  turnBy(az: number, el: number) {
    const g = this.turnGoal;
    this.turnGoal = { az: Math.min(80, Math.max(-80, g.az + az)), el: Math.min(40, Math.max(-26, g.el + el)) };
    this.wake();
  }

  straighten() {
    this.turnGoal = { az: 0, el: 0 };
    this.wake();
  }

  project(name: string): { x: number; y: number } | null {
    const at = this.spots.get(name);
    return at ? this.screen(at) : null;
  }

  over(part: Picked): { x: number; y: number } | null {
    const box = this.boxOf(part);
    if (!box) return null;
    return this.screen(this.p.set(box.x, box.h + 0.12, box.z));
  }

  ahead(): { x: number; y: number } | null {
    return this.sheet?.visible ? this.screen(this.p.set(this.sheet.position.x, 1.5, this.sheet.position.z - this.depth / 2)) : null;
  }

  private screen(at: THREE.Vector3) {
    const v = this.p.copy(at).project(this.camera);
    return { x: (v.x * 0.5 + 0.5) * this.width, y: (0.5 - v.y * 0.5) * this.height };
  }

  hit(x: number, y: number, reach = 6): Picked | null {
    const exact = this.strike(x, y);
    if (exact) return exact;
    for (const r of [reach / 2, reach]) {
      for (let k = 0; k < 8; k++) {
        const near = this.strike(x + r * Math.cos((k * Math.PI) / 4), y + r * Math.sin((k * Math.PI) / 4));
        if (near) return near;
      }
    }
    return null;
  }

  private strike(x: number, y: number): Picked | null {
    if (!this.barMesh || !this.tileMesh || !this.chips) return null;
    this.ray.setFromCamera(new THREE.Vector2((x / this.width) * 2 - 1, 1 - (y / this.height) * 2), this.camera);
    const [first] = this.ray.intersectObjects([this.barMesh, this.tileMesh, this.chips], false);
    if (first?.instanceId === undefined) return null;
    const i = first.instanceId;
    if (first.object === this.barMesh) return { kind: "op", op: this.bars[i].op, layer: this.bars[i].layer };
    if (first.object === this.tileMesh) return { kind: "blocks", first: i * this.perTile, count: this.perTile };
    return this.chipIds[i] === undefined ? null : { kind: "request", id: this.chipIds[i] };
  }

  point(part: Picked | null) {
    if (JSON.stringify(part) === JSON.stringify(this.hovered)) return;
    this.hovered = part;
    this.wake();
  }

  private boxOf(part: Picked): { x: number; z: number; w: number; d: number; h: number } | null {
    if (part.kind === "op") return this.bars.find((b) => b.op === part.op && b.layer === part.layer) ?? null;
    if (part.kind === "blocks") {
      const t = this.tiles[Math.floor(part.first / this.perTile)];
      return t ? { x: t.x, z: t.z, w: this.tileSize, d: this.tileSize, h: 0.05 + t.fill * 0.3 } : null;
    }
    const i = this.chipIds.indexOf(part.id);
    return i < 0 ? null : { ...this.chipAt(i, this.chipIds.length), h: 0.22 };
  }

  private frame(line: THREE.LineSegments, part: Picked | null) {
    const box = part && this.boxOf(part);
    line.visible = !!box;
    if (!box) return;
    line.position.set(box.x, -0.005, box.z);
    line.scale.set(box.w + 0.05, box.h + 0.03, box.d + 0.05);
  }

  resize() {
    this.width = Math.max(1, this.options.host.clientWidth);
    this.height = Math.max(1, this.options.host.clientHeight);
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    this.renderer.setSize(this.width, this.height, false);
    if (!this.view) return;
    this.build(this.view);
    if (!document.hidden) this.draw(0);
  }

  private wake() {
    if (this.raf || this.gone || !this.view || !this.visible || document.hidden) return;
    this.last = performance.now();
    this.raf = requestAnimationFrame(this.tick);
  }

  private tick = (now: number) => {
    this.raf = 0;
    if (this.gone || !this.visible || document.hidden) return;
    const dt = Math.min(Math.max(0, now - this.last) / 1000, 0.1);
    this.last = now;
    if (this.draw(dt)) this.raf = requestAnimationFrame(this.tick);
  };

  private write(mesh: THREE.InstancedMesh, i: number, x: number, y: number, z: number, w: number, h: number, d: number) {
    mesh.setMatrixAt(i, this.m.compose(this.p.set(x, y, z), this.q, this.s.set(w, h, d)));
  }

  private draw(dt: number): boolean {
    const { view, barMesh, tileMesh, chips, beads, sheet, kit } = this;
    if (!view || !barMesh || !tileMesh || !chips || !beads || !sheet) return false;
    this.readSlots();
    const ease = (tau: number) => (this.options.reduced || dt === 0 ? 1 : 1 - Math.exp(-dt / tau));
    let moving = false;
    const near = (a: number, b: number) => {
      if (Math.abs(a - b) < 0.002) return b;
      moving = true;
      return a;
    };
    const { deck, progress } = view;
    const live = kit.color[view.prefill ? "pink" : "blue"];
    const plain = kit.color.steel;

    const span = progress === null ? -1 : spanAt(deck, progress);
    const from = this.span;
    this.span = span;
    const ran = new Set<string>();
    if (span >= 0) for (let i = from >= 0 && from <= span ? from : 0; i <= span; i++) ran.add(cellKey(deck.spans[i].op, deck.spans[i].layer ?? -1));
    const active = span < 0 ? null : deck.spans[span];
    const values = new Map([...deck.first, ...deck.last]);
    const cool = ease(0.16);
    const grow = ease(0.14);
    this.spark.intensity = 0;
    this.bars.forEach((b, i) => {
      const us = (b.layer === null ? values.get(b.op) : deck.cells.get(cellKey(b.op, b.layer))) ?? 0;
      const goal = view.peak > 0 ? clamp01(us / view.peak) : 0;
      b.h = near(mix(b.h, 0.02 + goal * TALL, grow), 0.02 + goal * TALL);
      const warmth = view.warmest > 0 ? clamp01(us / view.warmest) : 0;
      b.heat = near(mix(b.heat, warmth, grow), warmth);
      const now = active !== null && active.op === b.op && active.layer === b.layer;
      b.hot = now || ran.has(cellKey(b.op, b.layer ?? -1)) ? 1 : near(mix(b.hot, 0, cool), 0);
      const rest = Math.sqrt(b.heat) * (span < 0 ? 0.95 : 0.7);
      this.c.copy(plain).lerp(live, clamp01(rest + b.hot * (1 - rest)));
      if (b.hot > 0) this.c.multiplyScalar(1 + b.hot * (isDark() ? 0.9 : 0.35));
      this.write(barMesh, i, b.x, 0, b.z, b.w, b.h, b.d);
      barMesh.setColorAt(i, this.c);
      if (now) {
        this.spark.position.set(b.x, b.h + 0.4, b.z + 0.1);
        this.spark.color.copy(live);
        this.spark.intensity = isDark() ? 9 : 5;
      }
    });

    const { model } = view;
    const held = new Float32Array(this.tiles.length);
    const fill = new Float32Array(this.tiles.length);
    const slot = new Int16Array(this.tiles.length).fill(-1);
    const windowed = Math.min(model.totalBlocks, this.tiles.length * this.perTile);
    for (let b = 0; b < windowed; b++) {
      const owner = model.owner[b];
      if (owner === FREE || owner === RESERVED) continue;
      const t = Math.floor(b / this.perTile);
      held[t]++;
      if (owner < 0) fill[t]++;
    }
    for (const seq of model.liveSeqs()) {
      seq.blocks.forEach((b, j) => {
        const t = Math.floor(b / this.perTile);
        if (t >= held.length) return;
        fill[t] += model.filled(seq, j) / model.blockSize;
        if (slot[t] < 0) slot[t] = seq.slot;
      });
    }
    const reading = active?.op === "attention" || active?.op === "write_kv";
    const settle = ease(0.18);
    this.tiles.forEach((t, i) => {
      const h = held[i] / this.perTile;
      const f = fill[i] / this.perTile;
      t.held = near(mix(t.held, h, settle), h);
      t.fill = near(mix(t.fill, f, settle), f);
      if (slot[i] >= 0) t.slot = slot[i];
      else if (h > 0) t.slot = -1;
      this.write(tileMesh, i, t.x, 0, t.z, this.tileSize, 0.03 + t.fill * 0.3, this.tileSize);
      this.slotColor(t.slot, this.c);
      if (reading && h > 0) this.c.multiplyScalar(isDark() ? 1.6 : 1.25);
      this.c.lerp(plain, 1 - t.held);
      tileMesh.setColorAt(i, this.c);
    });

    const running = model.liveSeqs().sort((a, b) => a.id - b.id).slice(0, MAX_ROWS);
    this.chipIds = running.map((r) => r.id);
    for (let i = 0; i < MAX_ROWS; i++) {
      const r = running[i];
      const at = this.chipAt(i, Math.max(1, running.length));
      this.write(chips, i, at.x, 0, at.z, r ? at.w : 0, r ? 0.22 : 0, r ? at.d : 0);
      if (r) chips.setColorAt(i, this.slotColor(r.slot, this.c));
    }

    const rows = view.rows.slice(0, MAX_ROWS);
    const step = Math.min(LANE, this.depth / Math.max(1, rows.length));
    const x = progress === null ? 0 : this.frontAt(progress);
    const grown = progress === null ? 0 : clamp01(Math.min(progress / 0.03, (1 - progress) / 0.03));
    for (let i = 0; i < MAX_ROWS; i++) {
      const size = i < rows.length && progress !== null ? Math.min(0.13, step * 0.42) * (0.25 + 0.75 * grown) : 0;
      this.write(beads, i, x, 1.05, sheet.position.z + (i - (rows.length - 1) / 2) * step, size, size, size);
      if (i < rows.length) beads.setColorAt(i, this.slotColor(model.seqs.get(rows[i])?.slot ?? -1, this.c));
    }
    sheet.visible = progress !== null;
    sheet.position.x = x;
    sheet.material.color.copy(live);
    sheet.material.opacity = 0.2 * grown;

    for (const mesh of [barMesh, tileMesh, chips, beads]) {
      mesh.instanceMatrix.needsUpdate = true;
      if (mesh.instanceColor) mesh.instanceColor.needsUpdate = true;
      mesh.boundingSphere = null;
    }
    this.frame(this.outline, view.picked);
    this.frame(this.hover, this.hovered);

    const hand = ease(0.09);
    for (const k of ["az", "el"] as const) this.turn[k] = near(mix(this.turn[k], this.turnGoal[k], hand), this.turnGoal[k]);
    this.aim();
    this.renderer.render(this.scene, this.camera);
    this.options.onFrame(this);
    return moving;
  }

  private aim() {
    const aspect = this.width / this.height;
    const wide = clamp01((aspect - 0.8) / 0.4);
    const az = rad(mix(-64, -19, wide) + this.turn.az);
    const el = rad(mix(40, 50, wide) + this.turn.el);
    const back = new THREE.Vector3(Math.cos(el) * Math.sin(az), Math.sin(el), Math.cos(el) * Math.cos(az));
    const side = new THREE.Vector3(Math.cos(az), 0, -Math.sin(az));
    const up = new THREE.Vector3().crossVectors(back, side);
    const tanV = Math.tan(rad(FOV) / 2) * 0.93;
    const tanH = tanV * aspect;
    const centre = new THREE.Vector3();
    let distance = 1;
    for (let pass = 0; pass < 4; pass++) {
      const reach = { left: -Infinity, right: -Infinity, top: -Infinity, bottom: -Infinity };
      for (const corner of this.corners) {
        const v = corner.clone().sub(centre);
        const b = v.dot(back);
        reach.right = Math.max(reach.right, v.dot(side) / tanH + b);
        reach.left = Math.max(reach.left, -v.dot(side) / tanH + b);
        reach.top = Math.max(reach.top, v.dot(up) / tanV + b);
        reach.bottom = Math.max(reach.bottom, -v.dot(up) / tanV + b);
      }
      centre.addScaledVector(side, ((reach.right - reach.left) * tanH) / 2).addScaledVector(up, ((reach.top - reach.bottom) * tanV) / 2);
      distance = Math.max((reach.left + reach.right) / 2, (reach.top + reach.bottom) / 2);
    }
    this.camera.aspect = aspect;
    this.camera.near = Math.max(0.5, distance - 14);
    this.camera.far = distance + 30;
    this.camera.position.copy(centre).addScaledVector(back, distance);
    this.camera.lookAt(centre);
    this.camera.updateProjectionMatrix();
    this.camera.updateMatrixWorld();
  }

  dispose() {
    this.gone = true;
    cancelAnimationFrame(this.raf);
    this.undo.forEach((f) => f());
    this.slab.dispose();
    this.scene.traverse((o) => {
      const mesh = o as THREE.Mesh;
      mesh.geometry?.dispose?.();
      for (const m of [mesh.material].flat()) m?.dispose?.();
      if (o instanceof THREE.InstancedMesh) o.dispose();
    });
    this.kit.dispose();
    this.renderer.dispose();
  }
}
