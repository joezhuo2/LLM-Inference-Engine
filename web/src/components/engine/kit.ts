import * as THREE from "three";
import { mergeGeometries } from "three/examples/jsm/utils/BufferGeometryUtils.js";
import { RoundedBoxGeometry } from "three/examples/jsm/geometries/RoundedBoxGeometry.js";

export type Tone = "enamel" | "steel" | "dark" | "blue" | "pink" | "paper";
export type V3 = [number, number, number];
export type Frame = { size: V3; round: boolean; matrix: THREE.Matrix4 };

const tones: Tone[] = ["enamel", "steel", "dark", "blue", "pink", "paper"];
const finish: Record<Tone, { roughness: number; metalness: number }> = {
  enamel: { roughness: 0.5, metalness: 0.02 },
  steel: { roughness: 0.34, metalness: 0 },
  dark: { roughness: 0.45, metalness: 0 },
  blue: { roughness: 0.38, metalness: 0.12 },
  pink: { roughness: 0.42, metalness: 0.06 },
  paper: { roughness: 0.92, metalness: 0 },
};

export const isDark = () => document.documentElement.dataset.theme === "dark";

function readTones(): Record<Tone, string> & { ink: string; requests: string[] } {
  const css = getComputedStyle(document.documentElement);
  const v = (name: string) => css.getPropertyValue(name).trim();
  const dark = isDark();
  return {
    enamel: v("--book-paper"),
    steel: dark ? "#b5af9b" : "#a49e8c",
    dark: dark ? v("--baseline") : v("--book-ink"),
    blue: v("--series-1"),
    pink: v("--series-2"),
    paper: v("--on-mark"),
    ink: "#2b2a24",
    requests: [1, 3, 4, 5, 6, 7, 8].map((i) => v(`--req-${i}`)),
  };
}

function speckle(draw: (g: CanvasRenderingContext2D, s: number) => void, repeat: number) {
  const size = 256;
  const canvas = Object.assign(document.createElement("canvas"), { width: size, height: size });
  const g = canvas.getContext("2d")!;
  g.fillStyle = "#808080";
  g.fillRect(0, 0, size, size);
  draw(g, size);
  const texture = new THREE.CanvasTexture(canvas);
  texture.wrapS = texture.wrapT = THREE.RepeatWrapping;
  texture.repeat.set(repeat, repeat);
  return texture;
}

export class Kit {
  readonly mat: Record<Tone, THREE.MeshStandardMaterial>;
  readonly ink = new THREE.MeshBasicMaterial({ transparent: true, depthWrite: false, polygonOffset: true, polygonOffsetFactor: -2 });
  readonly color: Record<Tone, THREE.Color>;
  requests: THREE.Color[] = [];
  readonly fonts: { mono: string; sans: string };
  private boxes = new Map<string, THREE.BufferGeometry>();
  private textures: THREE.Texture[] = [];

  constructor() {
    const css = getComputedStyle(document.documentElement);
    this.fonts = { mono: css.getPropertyValue("--font-jetbrains").trim() || "monospace", sans: css.getPropertyValue("--font-inter").trim() || "sans-serif" };
    const enamelGrain = speckle((g, s) => {
      for (let i = 0; i < 5000; i++) {
        g.fillStyle = `rgba(${i % 2 ? "255,255,255" : "0,0,0"},${Math.random() * 0.12})`;
        g.beginPath();
        g.arc(Math.random() * s, Math.random() * s, Math.random() ** 3 * 4 + 0.4, 0, 7);
        g.fill();
      }
    }, 2);
    const brushed = speckle((g, s) => {
      for (let i = 0; i < 1400; i++) {
        g.fillStyle = `rgba(${i % 2 ? "255,255,255" : "0,0,0"},${Math.random() * 0.16})`;
        g.fillRect(Math.random() * s - 60, Math.random() * s, 40 + Math.random() * 200, 1);
      }
    }, 1);
    this.textures.push(enamelGrain, brushed);
    const make = (tone: Tone) =>
      new THREE.MeshStandardMaterial({ ...finish[tone], bumpMap: tone === "steel" || tone === "dark" ? brushed : enamelGrain, bumpScale: tone === "paper" ? 0.6 : 0.35 });
    this.mat = Object.fromEntries(tones.map((t) => [t, make(t)])) as Record<Tone, THREE.MeshStandardMaterial>;
    this.color = Object.fromEntries(tones.map((t) => [t, new THREE.Color()])) as Record<Tone, THREE.Color>;
    this.retint();
  }

  retint() {
    const read = readTones();
    for (const t of tones) {
      this.color[t].set(read[t]);
      if (isDark()) this.color[t].multiplyScalar({ dark: 0.55, enamel: 0.62, paper: 0.72, steel: 1, blue: 0.9, pink: 0.9 }[t]);
      this.mat[t].color.copy(this.color[t]);
    }
    this.ink.color.set("#ffffff");
    this.requests = read.requests.map((c) => new THREE.Color(c));
  }

  box(w: number, h: number, d: number, r = 0.025): THREE.BufferGeometry {
    const key = [w, h, d, r].join();
    let g = this.boxes.get(key);
    if (!g) {
      this.boxes.set(key, (g = new RoundedBoxGeometry(w, h, d, 2, Math.min(r, w / 2.1, h / 2.1, d / 2.1))));
      g.userData.frames = [{ size: [w, h, d], round: false, matrix: new THREE.Matrix4() }];
    }
    return g;
  }

  rod(r: number, length: number, seg = 20): THREE.BufferGeometry {
    const key = ["rod", r, length, seg].join();
    let g = this.boxes.get(key);
    if (!g) {
      const c = Math.min(r * 0.25, length * 0.2, 0.02);
      g = new THREE.LatheGeometry([[0, -length / 2], [r - c, -length / 2], [r, -length / 2 + c], [r, length / 2 - c], [r - c, length / 2], [0, length / 2]].map(([x, y]) => new THREE.Vector2(x, y)), seg);
      g = g.toNonIndexed();
      g.computeVertexNormals();
      smoothAround(g);
      g.userData.frames = [{ size: [r, length, r], round: true, matrix: new THREE.Matrix4() }];
      this.boxes.set(key, g);
    }
    return g;
  }

  mesh(parent: THREE.Object3D, geometry: THREE.BufferGeometry, tone: Tone | THREE.Material, at: V3 = [0, 0, 0], turn: V3 = [0, 0, 0]): THREE.Mesh {
    const mesh = new THREE.Mesh(geometry, typeof tone === "string" ? this.mat[tone] : tone);
    mesh.position.set(...at);
    mesh.rotation.set(...turn);
    mesh.castShadow = mesh.receiveShadow = true;
    parent.add(mesh);
    return mesh;
  }

  fuse<T extends THREE.Object3D>(group: T): T {
    const sets = new Map<THREE.Material, { mesh: THREE.Mesh; matrix: THREE.Matrix4 }[]>();
    const gather = (from: THREE.Object3D, matrix: THREE.Matrix4) => {
      for (const o of from.children) {
        if (o.userData.live) {
          this.fuse(o);
          continue;
        }
        o.updateMatrix();
        const placed = matrix.clone().multiply(o.matrix);
        if (o instanceof THREE.Mesh && !(o instanceof THREE.InstancedMesh) && !o.children.length && o.castShadow) sets.set(o.material, [...(sets.get(o.material) ?? []), { mesh: o, matrix: placed }]);
        else gather(o, placed);
      }
    };
    gather(group, new THREE.Matrix4());
    for (const [material, set] of sets) {
      if (set.length < 2) continue;
      const frames: Frame[] = [];
      const parts = set.map(({ mesh, matrix }) => {
        const g = (mesh.geometry.index ? mesh.geometry.toNonIndexed() : mesh.geometry.clone()).applyMatrix4(matrix);
        for (const f of (mesh.geometry.userData.frames ?? []) as Frame[]) frames.push({ ...f, matrix: matrix.clone().multiply(f.matrix) });
        for (const name of Object.keys(g.attributes)) if (!["position", "normal", "uv"].includes(name)) g.deleteAttribute(name);
        mesh.removeFromParent();
        return g;
      });
      const merged = mergeGeometries(parts);
      merged.userData = { frames };
      this.mesh(group, merged, material);
    }
    return group;
  }

  tube(parent: THREE.Object3D, points: V3[], r: number, tone: Tone, seg = 48): THREE.Mesh {
    const curve = new THREE.CatmullRomCurve3(points.map((p) => new THREE.Vector3(...p)), false, "centripetal");
    return this.mesh(parent, new THREE.TubeGeometry(curve, seg, r, 10), tone);
  }

  many(parent: THREE.Object3D, geometry: THREE.BufferGeometry, tone: Tone, n: number, shadow = true): THREE.InstancedMesh {
    const material = this.mat[tone].clone();
    material.color.set("#ffffff");
    const mesh = new THREE.InstancedMesh(geometry, material, n);
    mesh.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
    mesh.instanceColor = new THREE.InstancedBufferAttribute(new Float32Array(n * 3).fill(1), 3);
    mesh.instanceColor.setUsage(THREE.DynamicDrawUsage);
    mesh.castShadow = shadow;
    mesh.receiveShadow = true;
    mesh.frustumCulled = false;
    parent.add(mesh);
    return mesh;
  }

  canvas(w: number, h: number, draw: (g: CanvasRenderingContext2D, w: number, h: number) => void): THREE.CanvasTexture {
    const canvas = Object.assign(document.createElement("canvas"), { width: w, height: h });
    draw(canvas.getContext("2d")!, w, h);
    const texture = new THREE.CanvasTexture(canvas);
    texture.colorSpace = THREE.SRGBColorSpace;
    texture.anisotropy = 8;
    this.textures.push(texture);
    return texture;
  }

  text(parent: THREE.Object3D, words: string, height: number, at: V3, options: { turn?: V3; color?: string; align?: "left" | "center" | "right"; mono?: boolean } = {}): THREE.Mesh {
    const { turn = [0, 0, 0], color = "#2b2a24", align = "center", mono = true } = options;
    const px = 64;
    const font = `500 ${px}px ${mono ? this.fonts.mono : this.fonts.sans}`;
    const probe = document.createElement("canvas").getContext("2d")!;
    probe.font = font;
    const width = Math.ceil(probe.measureText(words).width) + 8;
    const map = this.canvas(width, px * 1.4, (g, w, h) => {
      g.font = font;
      g.fillStyle = color;
      g.textBaseline = "middle";
      g.fillText(words, 4, h / 2 + 3);
    });
    const w = (height * width) / px;
    const material = this.ink.clone();
    material.map = map;
    const mesh = new THREE.Mesh(new THREE.PlaneGeometry(w, height * 1.4), material);
    mesh.geometry.translate(align === "left" ? w / 2 : align === "right" ? -w / 2 : 0, 0, 0);
    mesh.position.set(...at);
    mesh.rotation.set(...turn);
    mesh.renderOrder = 2;
    parent.add(mesh);
    return mesh;
  }

  dispose() {
    this.textures.forEach((t) => t.dispose());
    this.boxes.forEach((g) => g.dispose());
    Object.values(this.mat).forEach((m) => m.dispose());
  }
}

function smoothAround(g: THREE.BufferGeometry) {
  const p = g.attributes.position;
  const n = g.attributes.normal;
  for (let i = 0; i < p.count; i++) {
    const flat = Math.abs(n.getY(i));
    const r = Math.hypot(p.getX(i), p.getZ(i));
    if (flat > 0.99 || r < 1e-5) continue;
    const side = Math.sqrt(1 - flat * flat);
    n.setXYZ(i, (p.getX(i) / r) * side, n.getY(i), (p.getZ(i) / r) * side);
  }
}

export const clamp01 = (x: number) => Math.min(1, Math.max(0, x));
export const smooth = (x: number) => {
  const t = clamp01(x);
  return t * t * t * (t * (t * 6 - 15) + 10);
};
export const mix = (a: number, b: number, t: number) => a + (b - a) * t;
export const hash = (a: number, b = 0) => {
  let h = (a * 2654435761) ^ (b * 1597334677);
  h = Math.imul(h ^ (h >>> 15), 2246822519);
  return ((h ^ (h >>> 13)) >>> 0) / 4294967296;
};
