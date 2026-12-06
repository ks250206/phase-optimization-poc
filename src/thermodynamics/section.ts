import { normalize, parseFormula, type Composition } from "../domain/composition";
import { assemblageLabel, type ThermalEquilibrium, type ThermalSystem } from "./thermal";

/**
 * Phase-diagram sections through the Li–P–Ge–S tetrahedron, computed with the
 * temperature-dependent solver (solids + liquid):
 *
 * - pseudo-binary: the join A–B between two end members (mole fraction x of B
 *   in formula units, (1−x)·A + x·B) against temperature;
 * - pseudo-ternary: the triangle A–B–C at a fixed temperature (formula-unit
 *   fractions).
 *
 * Every grid cell stores its stable assemblage (region id), its liquid
 * fraction and an optional value (e.g. the quenched objective).
 */

export interface EndMember {
  /** Formula as entered (display label). */
  readonly label: string;
  /** Atoms per formula unit (Li, P, Ge, S). */
  readonly counts: readonly [number, number, number, number];
}

/** Parse an end-member formula such as "Li3PS4"; throws with a readable message. */
export function parseEndMember(text: string): EndMember {
  const label = text.trim().replace(/\s+/g, "");
  if (!label) throw new Error("Empty formula");
  const counts = parseFormula(label);
  if (!(counts[0] + counts[1] + counts[2] + counts[3] > 0)) throw new Error(`No atoms in ${label}`);
  return { label, counts };
}

/** Composition (atom fractions) of a formula-unit mixture Σ w_i · M_i. */
export function mixEndMembers(members: readonly EndMember[], w: readonly number[]): Composition {
  const c = [0, 0, 0, 0];
  members.forEach((m, i) => {
    for (let e = 0; e < 4; e++) c[e]! += w[i]! * m.counts[e]!;
  });
  return normalize(c);
}

export type SectionSpec =
  | {
      readonly kind: "binary";
      readonly members: readonly [EndMember, EndMember];
      readonly tMin: number;
      readonly tMax: number;
      /** Columns (x from 0 to 1 inclusive). */
      readonly nx: number;
      /** Rows (T from tMin to tMax inclusive). */
      readonly nt: number;
    }
  | {
      readonly kind: "ternary";
      readonly members: readonly [EndMember, EndMember, EndMember];
      readonly temperature: number;
      /** Divisions per triangle side. */
      readonly n: number;
    };

export interface SectionGrid {
  readonly spec: SectionSpec;
  /** Grid width / height (binary: nx × nt; ternary: (n+1) × (n+1), cells with i + j > n unused). */
  readonly width: number;
  readonly height: number;
  /** Region id per cell (index into `names`), -1 = not computed / outside. */
  readonly region: Int32Array;
  /** Liquid atomic fraction per cell. */
  readonly liquid: Float32Array;
  /** Value per cell (NaN when no value function was given). */
  readonly value: Float64Array;
  /** Region labels ("Li3PS4 + L", …) in order of first appearance. */
  readonly names: string[];
  /** Number of liquids of each region (0, 1, 2). */
  readonly liquids: number[];
  /** Cells computed so far. */
  computed: number;
  /** Cells to compute. */
  readonly total: number;
}

/** Composition and temperature of a cell (null for unused ternary cells). */
export function sectionCell(
  spec: SectionSpec,
  i: number,
  j: number,
): { x: Composition; t: number; w: number[] } | null {
  if (spec.kind === "binary") {
    const u = spec.nx > 1 ? i / (spec.nx - 1) : 0;
    const t = spec.nt > 1 ? spec.tMin + ((spec.tMax - spec.tMin) * j) / (spec.nt - 1) : spec.tMin;
    const w = [1 - u, u];
    return { x: mixEndMembers(spec.members, w), t, w };
  }
  // Ternary: i steps toward B, j toward C; A takes the rest.
  if (i + j > spec.n) return null;
  const w = [(spec.n - i - j) / spec.n, i / spec.n, j / spec.n];
  return { x: mixEndMembers(spec.members, w), t: spec.temperature, w };
}

export function createSectionGrid(spec: SectionSpec): SectionGrid {
  const width = spec.kind === "binary" ? spec.nx : spec.n + 1;
  const height = spec.kind === "binary" ? spec.nt : spec.n + 1;
  const size = width * height;
  const total = spec.kind === "binary" ? size : ((spec.n + 1) * (spec.n + 2)) / 2;
  return {
    spec,
    width,
    height,
    region: new Int32Array(size).fill(-1),
    liquid: new Float32Array(size),
    value: new Float64Array(size).fill(Number.NaN),
    names: [],
    liquids: [],
    computed: 0,
    total,
  };
}

export type SectionValue = (eq: ThermalEquilibrium, x: Composition, t: number) => number;

/**
 * Incremental section computation (so a UI can render progressively): each
 * call to `step` solves cells row by row until `budgetMs` has elapsed.
 * Returns true when the grid is complete.
 */
export class SectionJob {
  readonly grid: SectionGrid;
  private readonly system: ThermalSystem;
  private readonly valueOf: SectionValue | null;
  private readonly ids = new Map<string, number>();
  private cursor = 0;

  constructor(system: ThermalSystem, spec: SectionSpec, valueOf: SectionValue | null = null) {
    this.system = system;
    this.grid = createSectionGrid(spec);
    this.valueOf = valueOf;
  }

  get done(): boolean {
    return this.cursor >= this.grid.width * this.grid.height;
  }

  step(budgetMs = 12): boolean {
    const g = this.grid;
    const n = g.width * g.height;
    const t0 = performance.now();
    while (this.cursor < n) {
      const c = this.cursor++;
      const cell = sectionCell(g.spec, c % g.width, Math.floor(c / g.width));
      if (cell) this.solve(c, cell.x, cell.t);
      if ((c & 15) === 15 && performance.now() - t0 > budgetMs) break;
    }
    return this.done;
  }

  private solve(c: number, x: Composition, t: number): void {
    const g = this.grid;
    const eq = this.system.solve(x, t);
    const name = assemblageLabel(eq, this.system.phases);
    let id = this.ids.get(name);
    if (id === undefined) {
      id = g.names.length;
      this.ids.set(name, id);
      g.names.push(name);
      g.liquids.push(eq.phases.filter((p) => p.kind === "liquid").length);
    }
    g.region[c] = id;
    let liq = 0;
    for (const p of eq.phases) if (p.kind === "liquid") liq += p.atomic;
    g.liquid[c] = liq;
    if (this.valueOf) g.value[c] = this.valueOf(eq, x, t);
    g.computed++;
  }
}

/** Solve a whole section synchronously (scripts and tests). */
export function computeSection(
  system: ThermalSystem,
  spec: SectionSpec,
  valueOf: SectionValue | null = null,
): SectionGrid {
  const job = new SectionJob(system, spec, valueOf);
  while (!job.step(Infinity));
  return job.grid;
}

/**
 * Label anchor per region: the region's cell closest to the mean position of
 * its cells (so labels of non-convex regions stay inside), with its cell count.
 */
export function regionAnchors(
  grid: SectionGrid,
): { id: number; i: number; j: number; cells: number }[] {
  const k = grid.names.length;
  const sx = new Float64Array(k);
  const sy = new Float64Array(k);
  const cnt = new Int32Array(k);
  for (let c = 0; c < grid.region.length; c++) {
    const r = grid.region[c]!;
    if (r < 0) continue;
    sx[r]! += c % grid.width;
    sy[r]! += Math.floor(c / grid.width);
    cnt[r]!++;
  }
  const best = new Int32Array(k).fill(-1);
  const bestD = new Float64Array(k).fill(Infinity);
  for (let c = 0; c < grid.region.length; c++) {
    const r = grid.region[c]!;
    if (r < 0) continue;
    // Prefer interior cells: distance to the mean, plus a penalty at region edges.
    const i = c % grid.width;
    const j = Math.floor(c / grid.width);
    let edge = 0;
    for (const [di, dj] of [
      [1, 0],
      [-1, 0],
      [0, 1],
      [0, -1],
    ] as const) {
      const ii = i + di;
      const jj = j + dj;
      if (ii < 0 || jj < 0 || ii >= grid.width || jj >= grid.height) continue;
      if (grid.region[jj * grid.width + ii] !== r) edge = 1;
    }
    const d = (i - sx[r]! / cnt[r]!) ** 2 + (j - sy[r]! / cnt[r]!) ** 2 + edge * 4;
    if (d < bestD[r]!) {
      bestD[r] = d;
      best[r] = c;
    }
  }
  const out: { id: number; i: number; j: number; cells: number }[] = [];
  for (let r = 0; r < k; r++)
    if (best[r]! >= 0)
      out.push({
        id: r,
        i: best[r]! % grid.width,
        j: Math.floor(best[r]! / grid.width),
        cells: cnt[r]!,
      });
  return out;
}
