import * as THREE from "three";
import type { Trace } from "@/lib/trace";
import { clamp01, isDark, Kit, mix, smooth } from "./kit";
import { Machine } from "./machine";
import { type Shot, shots } from "./shots";
import { stopOfStep, stops } from "./steps";

export type Region = { left: number; top: number; width: number; height: number };
type Options = { canvas: HTMLCanvasElement; host: HTMLElement; trace: Trace | null; reduced: boolean; region: () => Region; onFrame: (stage: Stage, dt: number) => void };

const FOV = 24;
const rad = THREE.MathUtils.degToRad;
const sun = () => (isDark() ? 2.2 : 2.6);
const hemi = () => (isDark() ? 1.5 : 2.7);
const END = stops.length - 1;
const straight = { az: 0, el: 0, zoom: 1 };

export class Stage {
  private renderer: THREE.WebGLRenderer;
  private scene = new THREE.Scene();
  private camera = new THREE.PerspectiveCamera(FOV, 1, 0.5, 90);
  private kit = new Kit();
  private machine: Machine;
  private hemi = new THREE.HemisphereLight("#ffffff", "#8c8470", 1);
  private key = new THREE.DirectionalLight("#fff3df", 2);
  private rim = new THREE.DirectionalLight("#b9d3ea", 1);
  private lamp = new THREE.SpotLight("#fff6e6", 0, 9, 0.32, 0.8, 1);
  private shadow = new THREE.ShadowMaterial({ opacity: 0.2 });
  private raf = 0;
  private last = 0;
  private time = 3;
  private goal = 0;
  private shown = 0;
  private visible = false;
  private compiled = false;
  private gone = false;
  private odd = false;
  private width = 1;
  private height = 1;
  private ratio = 1;
  private slow = 0;
  private boost = 0;
  private tilt = { x: 0, y: 0, tx: 0, ty: 0 };
  private focused: string | null = null;
  private frame: Region = { left: 0, top: 0, width: 1, height: 1 };
  private looked: Shot = shots[END];
  private seen: Shot = shots[END];
  private turned = { ...straight };
  private turnGoal = { ...straight };
  private carrying = false;
  private lampAt = new THREE.Vector3();
  private lampGoal = new THREE.Vector3();
  private v = new THREE.Vector3();
  private ray = new THREE.Raycaster();
  private undo: (() => void)[] = [];
  private reduced: boolean;

  constructor(private options: Options) {
    this.reduced = options.reduced;
    this.renderer = new THREE.WebGLRenderer({ canvas: options.canvas, antialias: true, alpha: true, powerPreference: "high-performance" });
    this.renderer.setClearColor(0, 0);
    this.renderer.debug.checkShaderErrors = false;
    this.renderer.toneMapping = THREE.NeutralToneMapping;
    this.renderer.shadowMap.enabled = true;
    this.renderer.shadowMap.type = THREE.PCFShadowMap;
    this.renderer.shadowMap.autoUpdate = false;

    const floor = new THREE.PlaneGeometry(60, 60).rotateX(-Math.PI / 2);
    const hide = new THREE.Mesh(floor, new THREE.MeshBasicMaterial({ colorWrite: false }));
    hide.position.y = -0.004;
    hide.renderOrder = -2;
    const ground = new THREE.Mesh(floor, this.shadow);
    ground.receiveShadow = true;
    ground.renderOrder = -1;
    this.scene.add(hide, ground);

    this.key.position.set(-5.5, 12, 8);
    this.key.castShadow = true;
    this.key.shadow.mapSize.set(2048, 2048);
    Object.assign(this.key.shadow.camera, { left: -11, right: 9, top: 9, bottom: -9, near: 1, far: 32 });
    this.key.shadow.bias = -0.0005;
    this.key.shadow.normalBias = 0.02;
    this.key.shadow.radius = 5;
    this.rim.position.set(6, 6, -9);
    this.scene.add(this.hemi, this.key, this.key.target, this.rim, this.lamp, this.lamp.target);

    this.machine = new Machine(this.kit, options.trace);
    this.scene.add(this.machine.root);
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
    this.undo.push(() => resize.disconnect(), () => seen.disconnect(), () => theme.disconnect(), () => document.removeEventListener("visibilitychange", onVisibility));
  }

  async start() {
    await Promise.allSettled([500, 600].map((weight) => document.fonts.load(`${weight} 34px ${this.kit.fonts.mono}`)));
    let from = performance.now();
    const parts = this.machine.assemble();
    while (!parts.next().done) {
      if (performance.now() - from < 10) continue;
      await new Promise((next) => setTimeout(next));
      if (this.gone) return;
      from = performance.now();
    }
    this.theme();
    await this.renderer.compileAsync(this.scene, this.camera);
    if (this.gone) return;
    this.compiled = true;
    this.resize();
    this.wake();
  }

  private theme() {
    const dark = isDark();
    this.kit.retint();
    this.hemi.intensity = hemi();
    this.key.intensity = sun();
    this.rim.intensity = dark ? 1.5 : 0.5;
    this.shadow.opacity = dark ? 0.55 : 0.2;
    this.machine.ink(getComputedStyle(document.documentElement).getPropertyValue("--series-1").trim());
  }

  go(u: number) {
    this.goal = u;
    this.wake();
  }

  still(reduced: boolean) {
    this.reduced = reduced;
    this.wake();
  }

  lean(x: number, y: number) {
    this.tilt.tx = x;
    this.tilt.ty = y;
  }

  focus(name: string | null) {
    this.focused = name;
    this.wake();
  }

  look(step: number | null) {
    this.looked = step === null ? shots[END] : shots[stopOfStep(step)];
    if (step !== null) this.turnGoal = { ...straight };
    this.wake();
  }

  turn(az: number, el: number, zoom = 1) {
    const t = this.turnGoal;
    this.turnGoal = { az: t.az + az, el: Math.min(60, Math.max(-9, t.el + el)), zoom: Math.min(1.5, Math.max(0.4, t.zoom * zoom)) };
    this.wake();
  }

  straighten() {
    this.turnGoal = { ...straight };
    this.wake();
  }

  carry(on: boolean) {
    this.carrying = on;
    this.wake();
  }

  kick() {
    if (!this.reduced) this.boost = 3.2;
    this.wake();
  }

  get at() {
    return this.shown;
  }

  private get build() {
    const i = Math.min(Math.floor(this.shown), stops.length - 1);
    const next = stops[Math.min(i + 1, stops.length - 1)].build;
    return mix(stops[i].build, next, this.shown - i);
  }

  spot(name: string): { x: number; y: number } | null {
    const a = this.machine.anchors.get(name);
    if (!a) return null;
    const region = this.frame;
    a.box.getCenter(this.v).project(this.camera);
    const x = (this.v.x * 0.5 + 0.5) * this.width;
    const y = (0.5 - this.v.y * 0.5) * this.height;
    return { x: Math.min(Math.max(x, region.left + 14), region.left + region.width - 14), y: Math.min(Math.max(y, region.top + 14), region.top + region.height - 14) };
  }

  hit(x: number, y: number, names: Set<string>): string | null {
    this.ray.setFromCamera(new THREE.Vector2((x / this.width) * 2 - 1, 1 - (y / this.height) * 2), this.camera);
    const T = this.build;
    let best: string | null = null;
    let score = Infinity;
    for (const [name, a] of this.machine.anchors) {
      if (!names.has(name) || T < a.in - 0.4 || T > a.out - 0.6) continue;
      if (!this.ray.ray.intersectBox(a.box, this.v)) continue;
      const size = a.box.getSize(new THREE.Vector3());
      const s = Math.cbrt(size.x * size.y * size.z) * 4 + this.v.distanceTo(this.camera.position) * 0.4;
      if (s < score) [best, score] = [name, s];
    }
    return best;
  }

  resize() {
    if (!this.compiled) return;
    const { host } = this.options;
    this.width = Math.max(1, host.clientWidth);
    this.height = Math.max(1, host.clientHeight);
    this.ratio = Math.min(this.ratio === 1 ? 2 : this.ratio, window.devicePixelRatio || 1, 2);
    this.renderer.setPixelRatio(this.ratio);
    this.renderer.setSize(this.width, this.height, false);
    this.draw(0);
  }

  private wake() {
    if (this.raf || !this.compiled || !this.visible || document.hidden) return;
    this.last = performance.now();
    this.raf = requestAnimationFrame(this.tick);
  }

  private tick = (now: number) => {
    this.raf = 0;
    if (!this.visible || document.hidden) return;
    const gap = Math.max(0, now - this.last);
    this.last = now;
    this.draw(Math.min(gap / 1000, 0.05));
    const settled = Math.abs(this.goal - this.shown) < 0.001;
    this.slow = settled && gap > 20 && gap < 200 ? this.slow + 1 : Math.max(0, this.slow - 0.5);
    if (this.slow > 45 && this.ratio > 1) {
      this.ratio = Math.max(1, this.ratio - 0.25);
      this.renderer.setPixelRatio(this.ratio);
      this.slow = 0;
    }
    if (!this.reduced || !settled) this.raf = requestAnimationFrame(this.tick);
  };

  private draw(dt: number) {
    const soft = this.reduced || dt === 0 ? 1 : 1 - Math.exp(-dt * 11);
    this.shown = Math.abs(this.goal - this.shown) < 0.0005 ? this.goal : mix(this.shown, this.goal, soft);
    if (this.reduced) this.shown = Math.round(this.goal);
    else {
      this.boost *= Math.exp(-dt * 1.6);
      this.time += dt * (1 + this.boost);
    }
    const last = stops.length - 1;
    this.machine.update(this.build, this.reduced ? 4.4 : this.time, this.shown < 1);

    const i = Math.min(Math.floor(this.shown), last);
    const plain = (k: number) => (stops[k].kind === "step" ? 0.16 : 0.42);
    this.machine.sketch(mix(plain(i), plain(Math.min(i + 1, last)), this.shown - i));
    const drift = this.reduced ? 1 : 1 - Math.exp(-dt * 3.2);
    const { seen, looked } = this;
    this.seen = { c: seen.c.map((v, k) => mix(v, looked.c[k], drift)) as Shot["c"], w: mix(seen.w, looked.w, drift), h: mix(seen.h, looked.h, drift), az: mix(seen.az, looked.az, drift), el: mix(seen.el, looked.el, drift) };
    const [a, b] = [i, Math.min(i + 1, last)].map((k) => (k === last ? this.seen : shots[k]));
    const t = smooth(this.shown - i);
    const free = clamp01(1 - (last - this.shown));
    if (free === 0) this.turnGoal = { ...straight };
    const hand = this.reduced ? 1 : 1 - Math.exp(-dt * 10);
    for (const k of ["az", "el", "zoom"] as const) this.turned[k] = mix(this.turned[k], this.turnGoal[k], hand);
    const region = (this.frame = this.options.region());
    this.camera.aspect = this.width / this.height;
    const tanV = Math.tan(rad(FOV) / 2);
    const far = (s: typeof a) => Math.max((s.w * this.height) / (2 * tanV * region.width), (s.h * this.height) / (2 * tanV * region.height));
    const dist = Math.exp(mix(Math.log(far(a)), Math.log(far(b)), t)) * (1 + 0.1 * Math.sin(t * Math.PI)) * mix(1, this.turned.zoom, free);
    for (const k of ["x", "y"] as const) this.tilt[k] = mix(this.tilt[k], this.reduced ? 0 : this.tilt[k === "x" ? "tx" : "ty"], 1 - Math.exp(-dt * 4));
    const sway = this.reduced ? 0 : Math.sin(this.time * 0.25) * 0.5;
    const az = rad(mix(a.az, b.az, t) + this.tilt.x * 5 + sway + this.turned.az * free);
    const el = rad(mix(a.el, b.el, t) + this.tilt.y * 3 + this.turned.el * free);
    const c = [0, 1, 2].map((k) => mix(a.c[k], b.c[k], t));
    this.camera.position.set(c[0] + dist * Math.cos(el) * Math.sin(az), c[1] + dist * Math.sin(el), c[2] + dist * Math.cos(el) * Math.cos(az));
    this.camera.lookAt(c[0], c[1], c[2]);
    this.camera.near = Math.max(0.3, dist - 14);
    this.camera.far = dist + 40;
    const dx = this.width / 2 - (region.left + region.width / 2);
    const dy = this.height / 2 - (region.top + region.height / 2);
    this.camera.setViewOffset(this.width, this.height, dx, dy, this.width, this.height);
    this.camera.updateMatrixWorld();

    const lit = this.focused ? this.machine.anchors.get(this.focused) : undefined;
    if (lit) lit.box.getCenter(this.lampGoal);
    const swing = this.reduced ? 1 : 1 - Math.exp(-dt * (this.carrying ? 3.4 : 9));
    this.lampAt.lerp(this.lampGoal, swing);
    this.lamp.intensity = mix(this.lamp.intensity, lit ? (isDark() ? 60 : 46) : 0, swing);
    this.lamp.target.position.copy(this.lampAt);
    this.v.copy(this.camera.position).sub(this.lampAt).normalize().multiplyScalar(4.5);
    this.lamp.position.copy(this.lampAt).add(this.v);
    this.lamp.position.y += 2;
    const { courier } = this.machine;
    if (this.carrying && lit && !this.reduced) {
      const spot = this.v.setLength(1.3).add(this.lampAt).clone();
      if (!courier.length || spot.distanceTo(courier[0]) > 0.12) courier.unshift(spot);
      if (courier.length > 12) courier.pop();
    } else courier.length = 0;
    this.hemi.intensity = hemi() * (1 - 0.4 * clamp01(this.lamp.intensity / 40));
    this.key.intensity = sun() * (1 - 0.35 * clamp01(this.lamp.intensity / 40));

    this.odd = dt > 0 && !this.reduced && !this.odd;
    this.renderer.shadowMap.needsUpdate = !this.odd;
    this.renderer.render(this.scene, this.camera);
    this.options.onFrame(this, dt);
  }

  dispose() {
    this.gone = true;
    cancelAnimationFrame(this.raf);
    this.undo.forEach((f) => f());
    this.scene.traverse((o) => {
      const mesh = o as THREE.Mesh;
      mesh.geometry?.dispose?.();
      for (const m of [mesh.material].flat()) m?.dispose?.();
    });
    this.kit.dispose();
    this.renderer.dispose();
  }
}
