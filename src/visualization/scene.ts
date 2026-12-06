import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { CSS2DObject, CSS2DRenderer } from "three/addons/renderers/CSS2DRenderer.js";
import { ELEMENTS, fromCartesian, toCartesian, type Composition } from "../domain/composition";
import type { LowerHull } from "../thermodynamics/hull";
import { REGION_PALETTE, sequential } from "../app/colors";
import {
  barycentricGradient,
  NEUTRAL_TRIANGLE,
  TETRA_CENTROID,
  TETRA_EDGES,
  TETRA_VERTICES,
  tieLines,
} from "./geometry";

export interface SceneView {
  readonly showFacets: boolean;
  readonly showField: boolean;
  readonly showSamples: boolean;
  readonly showNeutralPlane: boolean;
  readonly showLabels: boolean;
  readonly clipElement: number | null;
  readonly clipValue: number;
}

export interface FieldData {
  /** Compositions, 4 per point. */
  readonly compositions: Float64Array;
  readonly values: Float64Array;
  readonly best: number;
  readonly worst: number;
}

export interface SampleData {
  readonly compositions: Float64Array;
  readonly count: number;
  readonly initialCount: number;
  readonly budget: number;
  readonly bestIndex: number;
  readonly color: string;
}

function cssVar(name: string, fallback: string): string {
  if (typeof getComputedStyle === "undefined") return fallback;
  const v = getComputedStyle(document.documentElement).getPropertyValue(name).trim();
  return v || fallback;
}

function label(text: string, cls = ""): CSS2DObject {
  const div = document.createElement("div");
  div.className = `css2d-label ${cls}`;
  div.textContent = text;
  return new CSS2DObject(div);
}

const v3 = (x: readonly number[]) => new THREE.Vector3(...toCartesian(x));

function disposeObject(obj: THREE.Object3D): void {
  obj.traverse((o) => {
    const m = o as THREE.Mesh;
    m.geometry?.dispose();
    const mat = m.material as THREE.Material | THREE.Material[] | undefined;
    if (Array.isArray(mat)) mat.forEach((x) => x.dispose());
    else mat?.dispose();
    if (o instanceof CSS2DObject) o.element.remove();
  });
}

/**
 * Imperative Three.js scene: renders on demand, holds typed buffers, never
 * per-point React state. Receives data only (no optimizer or oracle access).
 */
export class PhaseScene {
  private readonly renderer: THREE.WebGLRenderer;
  private readonly labelRenderer: CSS2DRenderer;
  private readonly scene = new THREE.Scene();
  private readonly camera: THREE.PerspectiveCamera;
  private readonly controls: OrbitControls;
  private readonly root = new THREE.Group();
  private readonly frame = new THREE.Group();
  private hullGroup = new THREE.Group();
  private fieldGroup = new THREE.Group();
  private sampleGroup = new THREE.Group();
  private markerGroup = new THREE.Group();
  private neutralGroup = new THREE.Group();
  private inspectGroup = new THREE.Group();
  private facetMeshes: THREE.Mesh[] = [];
  private fieldPoints: THREE.Points | null = null;
  private fieldComps: Float64Array | null = null;
  private samplePoints: THREE.Points | null = null;
  private sampleComps: Float64Array | null = null;
  private readonly clipPlane = new THREE.Plane();
  private view: SceneView;
  private raf = 0;
  private readonly resizeObserver: ResizeObserver;
  private readonly media: MediaQueryList;
  private highlightedFacet = -1;
  private pointerDown: { x: number; y: number } | null = null;
  onPick: ((x: Composition) => void) | null = null;

  private readonly container: HTMLElement;

  constructor(container: HTMLElement, view: SceneView) {
    this.container = container;
    this.view = view;
    this.renderer = new THREE.WebGLRenderer({
      antialias: true,
      alpha: true,
      preserveDrawingBuffer: false,
    });
    this.renderer.setPixelRatio(Math.min(2, window.devicePixelRatio || 1));
    this.renderer.localClippingEnabled = true;
    this.renderer.domElement.setAttribute("aria-label", "Quaternary phase diagram (3D)");
    this.renderer.domElement.setAttribute("role", "img");
    container.appendChild(this.renderer.domElement);
    this.labelRenderer = new CSS2DRenderer();
    this.labelRenderer.domElement.style.position = "absolute";
    this.labelRenderer.domElement.style.inset = "0";
    this.labelRenderer.domElement.style.pointerEvents = "none";
    container.appendChild(this.labelRenderer.domElement);

    this.camera = new THREE.PerspectiveCamera(32, 1, 0.01, 50);
    this.controls = new OrbitControls(this.camera, this.renderer.domElement);
    this.controls.enableDamping = false;
    this.controls.target.set(...TETRA_CENTROID);
    this.controls.addEventListener("change", () => this.requestRender());
    this.controls.listenToKeyEvents(this.renderer.domElement);
    this.renderer.domElement.tabIndex = 0;
    this.resetCamera();

    this.scene.add(this.root);
    this.root.add(
      this.frame,
      this.hullGroup,
      this.neutralGroup,
      this.fieldGroup,
      this.sampleGroup,
      this.markerGroup,
      this.inspectGroup,
    );
    this.buildFrame();

    this.renderer.domElement.addEventListener("pointerdown", this.handlePointerDown);
    this.renderer.domElement.addEventListener("pointerup", this.handlePointerUp);
    this.resizeObserver = new ResizeObserver(() => this.resize());
    this.resizeObserver.observe(container);
    this.media = window.matchMedia("(prefers-color-scheme: dark)");
    this.media.addEventListener("change", this.handleScheme);
    this.resize();
  }

  private handleScheme = () => {
    this.root.remove(this.frame);
    disposeObject(this.frame);
    this.frame.clear();
    this.buildFrame();
    this.root.add(this.frame);
    this.requestRender();
  };

  private handlePointerDown = (e: PointerEvent) => {
    this.pointerDown = { x: e.clientX, y: e.clientY };
  };

  private handlePointerUp = (e: PointerEvent) => {
    const d = this.pointerDown;
    this.pointerDown = null;
    if (!d || Math.hypot(e.clientX - d.x, e.clientY - d.y) > 4) return;
    const rect = this.renderer.domElement.getBoundingClientRect();
    const ndc = new THREE.Vector2(
      ((e.clientX - rect.left) / rect.width) * 2 - 1,
      -((e.clientY - rect.top) / rect.height) * 2 + 1,
    );
    const ray = new THREE.Raycaster();
    ray.params.Points = { threshold: 0.012 };
    ray.setFromCamera(ndc, this.camera);
    const targets: THREE.Object3D[] = [];
    if (this.samplePoints && this.view.showSamples) targets.push(this.samplePoints);
    if (this.fieldPoints && this.view.showField) targets.push(this.fieldPoints);
    const hits = ray.intersectObjects(targets, false).filter((h) => !this.isClipped(h.point));
    const hit = hits[0];
    if (hit && hit.index !== undefined) {
      const comps = hit.object === this.samplePoints ? this.sampleComps : this.fieldComps;
      if (comps) {
        const i = hit.index;
        this.onPick?.([comps[4 * i]!, comps[4 * i + 1]!, comps[4 * i + 2]!, comps[4 * i + 3]!]);
      }
      return;
    }
    // Otherwise pick on the nearest point of the ray to the tetrahedron interior (closest approach to centroid).
    const p = new THREE.Vector3();
    ray.ray.closestPointToPoint(new THREE.Vector3(...TETRA_CENTROID), p);
    const x = fromCartesian([p.x, p.y, p.z]);
    if (x.every((v) => v >= -1e-6))
      this.onPick?.(x.map((v) => Math.max(0, v)) as unknown as Composition);
  };

  private isClipped(p: THREE.Vector3): boolean {
    return this.view.clipElement !== null && this.clipPlane.distanceToPoint(p) < 0;
  }

  resetCamera(): void {
    const c = new THREE.Vector3(...TETRA_CENTROID);
    this.camera.position.copy(c).add(new THREE.Vector3(1.2, -2.25, 1.05));
    this.camera.up.set(0, 0, 1);
    this.controls.target.copy(c);
    this.controls.update();
    this.requestRender();
  }

  private buildFrame(): void {
    const fg = cssVar("--fg", "#111");
    const pos: number[] = [];
    for (const [a, b] of TETRA_EDGES) pos.push(...TETRA_VERTICES[a]!, ...TETRA_VERTICES[b]!);
    const g = new THREE.BufferGeometry();
    g.setAttribute("position", new THREE.Float32BufferAttribute(pos, 3));
    this.frame.add(
      new THREE.LineSegments(
        g,
        new THREE.LineBasicMaterial({ color: fg, transparent: true, opacity: 0.85 }),
      ),
    );
    ELEMENTS.forEach((el, i) => {
      const l = label(el, "vertex");
      const v = TETRA_VERTICES[i]!;
      const dir = new THREE.Vector3(...v)
        .sub(new THREE.Vector3(...TETRA_CENTROID))
        .normalize()
        .multiplyScalar(0.06);
      l.position.set(v[0] + dir.x, v[1] + dir.y, v[2] + dir.z);
      this.frame.add(l);
    });
  }

  private clipMaterials(): THREE.Material[] {
    const mats: THREE.Material[] = [];
    for (const grp of [this.hullGroup, this.fieldGroup, this.sampleGroup, this.neutralGroup]) {
      grp.traverse((o) => {
        const m = (o as THREE.Mesh).material as THREE.Material | undefined;
        if (m && !(o instanceof CSS2DObject)) mats.push(m);
      });
    }
    return mats;
  }

  setHull(hull: LowerHull | null): void {
    this.root.remove(this.hullGroup);
    disposeObject(this.hullGroup);
    this.hullGroup = new THREE.Group();
    this.facetMeshes = [];
    this.highlightedFacet = -1;
    this.root.add(this.hullGroup);
    if (!hull) {
      this.applyView();
      return;
    }
    const muted = cssVar("--muted", "#777");
    hull.facets.forEach((f, idx) => {
      const p = f.phases.map((k) => toCartesian(hull.phases[k]!.composition));
      const tri = [
        [0, 1, 2],
        [0, 1, 3],
        [0, 2, 3],
        [1, 2, 3],
      ];
      const pos: number[] = [];
      for (const t of tri) for (const v of t) pos.push(...p[v]!);
      const g = new THREE.BufferGeometry();
      g.setAttribute("position", new THREE.Float32BufferAttribute(pos, 3));
      const mesh = new THREE.Mesh(
        g,
        new THREE.MeshBasicMaterial({
          color: REGION_PALETTE[idx % REGION_PALETTE.length],
          transparent: true,
          opacity: 0.045,
          side: THREE.DoubleSide,
          depthWrite: false,
        }),
      );
      mesh.userData.facet = idx;
      this.facetMeshes.push(mesh);
      this.hullGroup.add(mesh);
    });
    const tl = tieLines(hull);
    const pos: number[] = [];
    for (const [i, j] of tl)
      pos.push(
        ...toCartesian(hull.phases[i]!.composition),
        ...toCartesian(hull.phases[j]!.composition),
      );
    const lg = new THREE.BufferGeometry();
    lg.setAttribute("position", new THREE.Float32BufferAttribute(pos, 3));
    this.hullGroup.add(
      new THREE.LineSegments(
        lg,
        new THREE.LineBasicMaterial({ color: muted, transparent: true, opacity: 0.45 }),
      ),
    );

    // Phase nodes: stable compounds coloured by log10 sigma; metastable as wireframes.
    const stable = new Set(hull.stable);
    hull.phases.forEach((ph, i) => {
      const elemental = ph.counts.filter((c) => c > 0).length === 1;
      if (elemental) return;
      const isStable = stable.has(i);
      const t = (Math.max(-10, Math.min(-2, ph.logSigma)) + 10) / 8;
      const [r, g, b] = sequential(t);
      const mesh = new THREE.Mesh(
        new THREE.SphereGeometry(isStable ? 0.013 : 0.009, 16, 12),
        isStable
          ? new THREE.MeshBasicMaterial({ color: new THREE.Color(r, g, b) })
          : new THREE.MeshBasicMaterial({ color: muted, wireframe: true }),
      );
      mesh.position.copy(v3(ph.composition));
      this.hullGroup.add(mesh);
      const name = ph.id === "lgps" ? `${ph.formula} (LGPS)` : ph.formula;
      const l = label(
        isStable ? name : `${name} · metastable`,
        isStable ? (ph.id === "lgps" ? "phase key" : "phase") : "meta",
      );
      l.position.copy(mesh.position).add(new THREE.Vector3(0, 0, 0.022));
      l.userData.isLabel = true;
      this.hullGroup.add(l);
    });
    this.applyView();
  }

  setNeutralPlane(): void {
    disposeObject(this.neutralGroup);
    this.neutralGroup.clear();
    const p = NEUTRAL_TRIANGLE.map((c) => toCartesian(c));
    const g = new THREE.BufferGeometry();
    g.setAttribute("position", new THREE.Float32BufferAttribute(p.flat(), 3));
    this.neutralGroup.add(
      new THREE.Mesh(
        g,
        new THREE.MeshBasicMaterial({
          color: cssVar("--muted", "#888"),
          transparent: true,
          opacity: 0.16,
          side: THREE.DoubleSide,
          depthWrite: false,
        }),
      ),
    );
    const og = new THREE.BufferGeometry();
    og.setAttribute(
      "position",
      new THREE.Float32BufferAttribute(
        [...p[0]!, ...p[1]!, ...p[1]!, ...p[2]!, ...p[2]!, ...p[0]!],
        3,
      ),
    );
    this.neutralGroup.add(
      new THREE.LineSegments(
        og,
        new THREE.LineBasicMaterial({
          color: cssVar("--fg", "#111"),
          transparent: true,
          opacity: 0.5,
        }),
      ),
    );
    const l = label("charge-neutral section", "meta");
    l.position.copy(
      new THREE.Vector3(...p[0]!).add(new THREE.Vector3(...p[1]!)).multiplyScalar(0.5),
    );
    this.neutralGroup.add(l);
    this.applyView();
  }

  setField(field: FieldData | null, maxPoints = 40_000): void {
    this.root.remove(this.fieldGroup);
    disposeObject(this.fieldGroup);
    this.fieldGroup = new THREE.Group();
    this.root.add(this.fieldGroup);
    this.fieldPoints = null;
    this.fieldComps = null;
    if (!field) {
      this.applyView();
      return;
    }
    const n = field.values.length;
    const stride = Math.max(1, Math.ceil(n / maxPoints));
    const lo = Math.max(field.worst, field.best - 4);
    const keep: number[] = [];
    for (let i = 0; i < n; i++)
      if (i % stride === 0 || field.values[i]! >= field.best - 0.5) keep.push(i);
    const pos = new Float32Array(keep.length * 3);
    const col = new Float32Array(keep.length * 3);
    const comps = new Float64Array(keep.length * 4);
    keep.forEach((i, j) => {
      const x = [
        field.compositions[4 * i]!,
        field.compositions[4 * i + 1]!,
        field.compositions[4 * i + 2]!,
        field.compositions[4 * i + 3]!,
      ];
      comps.set(x, 4 * j);
      pos.set(toCartesian(x), 3 * j);
      const t = (field.values[i]! - lo) / Math.max(1e-9, field.best - lo);
      col.set(sequential(t), 3 * j);
    });
    const g = new THREE.BufferGeometry();
    g.setAttribute("position", new THREE.BufferAttribute(pos, 3));
    g.setAttribute("color", new THREE.BufferAttribute(col, 3));
    this.fieldPoints = new THREE.Points(
      g,
      new THREE.PointsMaterial({
        size: stride > 1 ? 0.011 : 0.016,
        vertexColors: true,
        transparent: true,
        opacity: 0.8,
        depthWrite: false,
      }),
    );
    this.fieldComps = comps;
    this.fieldGroup.add(this.fieldPoints);
    this.applyView();
  }

  setSamples(s: SampleData | null): void {
    this.root.remove(this.sampleGroup);
    disposeObject(this.sampleGroup);
    this.sampleGroup = new THREE.Group();
    this.root.add(this.sampleGroup);
    this.samplePoints = null;
    this.sampleComps = null;
    if (!s || s.count === 0) {
      this.applyView();
      return;
    }
    const pos = new Float32Array(s.count * 3);
    const col = new Float32Array(s.count * 3);
    const grey = new THREE.Color(cssVar("--subtle", "#8f8f8f"));
    for (let i = 0; i < s.count; i++) {
      const x = [
        s.compositions[4 * i]!,
        s.compositions[4 * i + 1]!,
        s.compositions[4 * i + 2]!,
        s.compositions[4 * i + 3]!,
      ];
      pos.set(toCartesian(x), 3 * i);
      if (i < s.initialCount) col.set([grey.r, grey.g, grey.b], 3 * i);
      else
        col.set(
          sequential(
            0.15 + (0.85 * (i - s.initialCount)) / Math.max(1, s.budget - s.initialCount - 1),
          ),
          3 * i,
        );
    }
    const g = new THREE.BufferGeometry();
    g.setAttribute("position", new THREE.BufferAttribute(pos, 3));
    g.setAttribute("color", new THREE.BufferAttribute(col, 3));
    this.samplePoints = new THREE.Points(
      g,
      new THREE.PointsMaterial({ size: 0.024, vertexColors: true, depthTest: true }),
    );
    this.sampleComps = s.compositions.slice(0, s.count * 4);
    this.sampleGroup.add(this.samplePoints);
    if (s.count > s.initialCount + 1) {
      const lg = new THREE.BufferGeometry();
      lg.setAttribute("position", new THREE.BufferAttribute(pos.slice(s.initialCount * 3), 3));
      this.sampleGroup.add(
        new THREE.Line(
          lg,
          new THREE.LineBasicMaterial({ color: s.color, transparent: true, opacity: 0.55 }),
        ),
      );
    }
    const last = s.count - 1;
    const ring = new THREE.Mesh(
      new THREE.SphereGeometry(0.022, 16, 12),
      new THREE.MeshBasicMaterial({ color: s.color, wireframe: true }),
    );
    ring.position.set(pos[3 * last]!, pos[3 * last + 1]!, pos[3 * last + 2]!);
    this.sampleGroup.add(ring);
    if (s.bestIndex >= 0 && s.bestIndex < s.count) {
      const best = new THREE.Mesh(
        new THREE.OctahedronGeometry(0.02),
        new THREE.MeshBasicMaterial({ color: s.color }),
      );
      best.position.set(
        pos[3 * s.bestIndex]!,
        pos[3 * s.bestIndex + 1]!,
        pos[3 * s.bestIndex + 2]!,
      );
      this.sampleGroup.add(best);
      const l = label("best so far");
      l.position.copy(best.position).add(new THREE.Vector3(0, 0, -0.03));
      l.userData.isLabel = true;
      this.sampleGroup.add(l);
    }
    this.applyView();
  }

  setOptimum(points: readonly Composition[]): void {
    disposeObject(this.markerGroup);
    this.markerGroup.clear();
    const color = cssVar("--danger", "#c62828");
    points.slice(0, 8).forEach((x) => {
      const m = new THREE.Mesh(
        new THREE.TorusGeometry(0.026, 0.0035, 8, 32),
        new THREE.MeshBasicMaterial({ color }),
      );
      m.position.copy(v3(x));
      m.lookAt(this.camera.position);
      this.markerGroup.add(m);
    });
    this.applyView();
  }

  setInspect(x: Composition | null, facet: number): void {
    disposeObject(this.inspectGroup);
    this.inspectGroup.clear();
    this.highlightedFacet = facet;
    this.facetMeshes.forEach((m, i) => {
      (m.material as THREE.MeshBasicMaterial).opacity = i === facet ? 0.3 : 0.045;
    });
    if (x) {
      const m = new THREE.Mesh(
        new THREE.SphereGeometry(0.014, 16, 12),
        new THREE.MeshBasicMaterial({ color: cssVar("--fg", "#111") }),
      );
      m.position.copy(v3(x));
      this.inspectGroup.add(m);
      const cross: number[] = [];
      for (let e = 0; e < 4; e++) cross.push(...toCartesian(x), ...TETRA_VERTICES[e]!);
      const g = new THREE.BufferGeometry();
      g.setAttribute("position", new THREE.Float32BufferAttribute(cross, 3));
      this.inspectGroup.add(
        new THREE.LineSegments(
          g,
          new THREE.LineDashedMaterial({
            color: cssVar("--muted", "#777"),
            dashSize: 0.01,
            gapSize: 0.01,
            transparent: true,
            opacity: 0.5,
          }),
        ),
      );
      (this.inspectGroup.children[1] as THREE.LineSegments).computeLineDistances();
    }
    this.requestRender();
  }

  setView(view: SceneView): void {
    this.view = view;
    this.applyView();
  }

  private applyView(): void {
    const v = this.view;
    this.hullGroup.visible = v.showFacets;
    this.fieldGroup.visible = v.showField;
    this.sampleGroup.visible = v.showSamples;
    this.neutralGroup.visible = v.showNeutralPlane;
    for (const grp of [this.hullGroup, this.sampleGroup, this.markerGroup]) {
      grp.traverse((o) => {
        if (o instanceof CSS2DObject && o.userData.isLabel) o.visible = v.showLabels;
      });
    }
    this.facetMeshes.forEach((m, i) => {
      (m.material as THREE.MeshBasicMaterial).opacity = i === this.highlightedFacet ? 0.3 : 0.045;
    });
    if (v.clipElement !== null) {
      const { g, h } = barycentricGradient(v.clipElement);
      const len = Math.hypot(...g);
      // keep x_e <= c  <=>  (c - h - g·p) >= 0
      this.clipPlane.set(
        new THREE.Vector3(-g[0] / len, -g[1] / len, -g[2] / len),
        (v.clipValue - h) / len,
      );
    }
    const planes = v.clipElement !== null ? [this.clipPlane] : [];
    for (const m of this.clipMaterials()) {
      m.clippingPlanes = planes;
      m.needsUpdate = true;
    }
    // CSS labels are not clipped by WebGL; hide labels of clipped phases.
    this.hullGroup.traverse((o) => {
      if (o instanceof CSS2DObject) o.visible = v.showLabels && !this.isClipped(o.position);
    });
    this.requestRender();
  }

  private resize(): void {
    const w = Math.max(1, this.container.clientWidth);
    const h = Math.max(1, this.container.clientHeight);
    this.renderer.setSize(w, h, false);
    this.renderer.domElement.style.width = `${w}px`;
    this.renderer.domElement.style.height = `${h}px`;
    this.labelRenderer.setSize(w, h);
    this.camera.aspect = w / h;
    this.camera.updateProjectionMatrix();
    this.requestRender();
  }

  requestRender(): void {
    if (this.raf) return;
    this.raf = requestAnimationFrame(() => {
      this.raf = 0;
      this.render();
    });
  }

  private render(): void {
    this.markerGroup.children.forEach((m) => {
      if (m instanceof THREE.Mesh) m.lookAt(this.camera.position);
    });
    this.renderer.render(this.scene, this.camera);
    this.labelRenderer.render(this.scene, this.camera);
    this.declutterLabels();
  }

  /** Greedy screen-space declutter: vertices first, then stable phases, then the rest. */
  private declutterLabels(): void {
    const els = Array.from(
      this.labelRenderer.domElement.querySelectorAll<HTMLElement>(".css2d-label"),
    ).filter((el) => el.style.display !== "none");
    const rank = (el: HTMLElement) =>
      el.classList.contains("vertex")
        ? 0
        : el.classList.contains("key")
          ? 0.5
          : el.classList.contains("phase")
            ? 1
            : el.classList.contains("meta")
              ? 3
              : 2;
    els.sort((a, b) => rank(a) - rank(b));
    const placed: DOMRect[] = [];
    for (const el of els) {
      el.style.visibility = "visible";
      const r = el.getBoundingClientRect();
      const overlaps = placed.some(
        (p) => r.left < p.right && r.right > p.left && r.top < p.bottom && r.bottom > p.top,
      );
      if (overlaps) el.style.visibility = "hidden";
      else placed.push(r);
    }
  }

  toPng(): string {
    this.render();
    return this.renderer.domElement.toDataURL("image/png");
  }

  dispose(): void {
    cancelAnimationFrame(this.raf);
    this.resizeObserver.disconnect();
    this.media.removeEventListener("change", this.handleScheme);
    this.renderer.domElement.removeEventListener("pointerdown", this.handlePointerDown);
    this.renderer.domElement.removeEventListener("pointerup", this.handlePointerUp);
    this.controls.dispose();
    disposeObject(this.scene);
    this.renderer.dispose();
    this.renderer.domElement.remove();
    this.labelRenderer.domElement.remove();
  }
}

export function webglAvailable(): boolean {
  try {
    const c = document.createElement("canvas");
    return !!(c.getContext("webgl2") || c.getContext("webgl"));
  } catch {
    return false;
  }
}
