import { normalize, parseFormula, type Composition } from "../domain/composition";
import {
  assemblageLabel,
  liquidGibbs,
  solidGibbs,
  type ThermalEquilibrium,
  type ThermalSystem,
} from "./thermal";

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

/** One reacting phase of an invariant reaction. */
export interface ReactionPhase {
  /** Formula (solid) or "L". */
  readonly label: string;
  /** Composition (atom fractions). */
  readonly composition: readonly number[];
  /** −1: consumed on heating (stable below T), +1: formed on heating. */
  readonly side: -1 | 1;
  /** Coefficient in formula units (atoms for the liquid), or null when not unique. */
  readonly coefficient: number | null;
}

/**
 * An invariant reaction of a T–x section: the assemblage changes at one
 * temperature over a run of compositions (F = 0 there, by the phase rule).
 */
export interface InvariantReaction {
  /** Reaction temperature (K). */
  readonly t: number;
  /** First and last grid column where the line was found (inclusive). */
  readonly i0: number;
  readonly i1: number;
  readonly phases: readonly ReactionPhase[];
  /** Readable reaction, e.g. "Li3PS4 + 2 Li4GeS4 → Li7PS6 + 2 Li2GeS3". */
  readonly reaction: string;
}

/** Null space of a 4 × k matrix (columns = compositions), by Gauss–Jordan elimination. */
function nullSpace(cols: readonly (readonly number[])[]): number[][] {
  const k = cols.length;
  const a = [0, 1, 2, 3].map((e) => cols.map((c) => c[e]!));
  const pivots: number[] = [];
  let row = 0;
  for (let col = 0; col < k && row < 4; col++) {
    let best = row;
    for (let r = row + 1; r < 4; r++)
      if (Math.abs(a[r]![col]!) > Math.abs(a[best]![col]!)) best = r;
    if (Math.abs(a[best]![col]!) < 1e-9) continue;
    [a[row], a[best]] = [a[best]!, a[row]!];
    const p = a[row]![col]!;
    for (let c = 0; c < k; c++) a[row]![c]! /= p;
    for (let r = 0; r < 4; r++) {
      if (r === row) continue;
      const f = a[r]![col]!;
      if (f !== 0) for (let c = 0; c < k; c++) a[r]![c]! -= f * a[row]![c]!;
    }
    pivots.push(col);
    row++;
  }
  const out: number[][] = [];
  for (let free = 0; free < k; free++) {
    if (pivots.includes(free)) continue;
    const v = new Array<number>(k).fill(0);
    v[free] = 1;
    pivots.forEach((pc, r) => (v[pc] = -a[r]![free]!));
    out.push(v);
  }
  return out;
}

/** Small integer multiple of v (|v| > 0 entries), or null. */
function integerRatio(v: readonly number[]): number[] | null {
  const nz = v.filter((x) => Math.abs(x) > 1e-12);
  const m = Math.min(...nz.map(Math.abs));
  for (let s = 1; s <= 12; s++) {
    const w = v.map((x) => (x / m) * s);
    if (w.every((x) => Math.abs(x - Math.round(x)) < 1e-6 * s)) return w.map(Math.round);
  }
  return null;
}

/**
 * Incremental detection of invariant reactions in a finished T–x section.
 * Between every two rows, the columns whose assemblage changes are refined by
 * bisection on T; a run of adjacent columns that change at the same
 * temperature, whose phases on both sides balance in one reaction with
 * common phase compositions, is an invariant reaction.
 */
export class InvariantJob {
  readonly invariants: InvariantReaction[] = [];
  private readonly system: ThermalSystem;
  private readonly grid: SectionGrid;
  private row = 0;
  /** Bisection tolerance (K). */
  private readonly tol: number;

  constructor(system: ThermalSystem, grid: SectionGrid, tol = 0.02) {
    this.system = system;
    this.grid = grid;
    this.tol = tol;
  }

  get done(): boolean {
    return this.grid.spec.kind !== "binary" || this.row >= this.grid.height - 1;
  }

  step(budgetMs = 12): boolean {
    const t0 = performance.now();
    while (!this.done) {
      this.scanRow(this.row++);
      if (performance.now() - t0 > budgetMs) break;
    }
    return this.done;
  }

  private label(x: Composition, t: number): string {
    return assemblageLabel(this.system.solve(x, t), this.system.phases);
  }

  private scanRow(j: number): void {
    const g = this.grid;
    const spec = g.spec;
    if (spec.kind !== "binary") return;
    const tAt = (jj: number) => spec.tMin + ((spec.tMax - spec.tMin) * jj) / (spec.nt - 1);
    const changed = (i: number) => {
      const a = g.region[j * g.width + i]!;
      const b = g.region[(j + 1) * g.width + i]!;
      return a >= 0 && b >= 0 && a !== b;
    };
    // Only runs of >= 2 adjacent changing columns can hold an invariant line.
    let i = 0;
    while (i < g.width) {
      if (!changed(i)) {
        i++;
        continue;
      }
      let e = i;
      while (e + 1 < g.width && changed(e + 1)) e++;
      if (e > i) {
        const below: string[] = [];
        for (let k = i; k <= e; k++) below.push(g.names[g.region[j * g.width + k]!]!);
        this.refineRun(i, e, tAt(j), tAt(j + 1), below);
      }
      i = e + 1;
    }
  }

  /** Bisection of an assemblage change in (lo, hi) of column i, to width `tol`. */
  private transition(i: number, lo: number, hi: number, tol: number): number {
    const x = sectionCell(this.grid.spec, i, 0)!.x;
    const below = this.label(x, lo);
    while (hi - lo > tol) {
      const mid = 0.5 * (lo + hi);
      if (this.label(x, mid) === below) lo = mid;
      else hi = mid;
    }
    return 0.5 * (lo + hi);
  }

  /**
   * Lockstep bisection of a run of changing columns: all columns of a group
   * are evaluated at the same temperature, and a group splits where its
   * columns disagree. Columns of an invariant line change together; a sloped
   * boundary breaks into single columns at once, which are dropped.
   */
  private refineRun(a: number, b: number, lo: number, hi: number, below: readonly string[]): void {
    const coarse = Math.max(2, 50 * this.tol);
    const xs: Composition[] = [];
    for (let i = a; i <= b; i++) xs.push(sectionCell(this.grid.spec, i, 0)!.x);
    const stack = [{ s: 0, e: b - a, lo, hi }];
    while (stack.length) {
      const gr = stack.pop()!;
      if (gr.hi - gr.lo <= coarse) {
        const rep = a + ((gr.s + gr.e) >> 1);
        const t = this.transition(rep, gr.lo, gr.hi, this.tol);
        const r = this.reaction(a + gr.s, a + gr.e, rep, t);
        if (r) this.merge(r);
        continue;
      }
      const mid = 0.5 * (gr.lo + gr.hi);
      const still: boolean[] = [];
      for (let k = gr.s; k <= gr.e; k++) still.push(this.label(xs[k]!, mid) === below[k]);
      let k = 0;
      while (k < still.length) {
        let e = k;
        while (e + 1 < still.length && still[e + 1] === still[k]) e++;
        if (e > k)
          stack.push({
            s: gr.s + k,
            e: gr.s + e,
            lo: still[k] ? mid : gr.lo,
            hi: still[k] ? gr.hi : mid,
          });
        k = e + 1;
      }
    }
  }

  /**
   * Phases on both sides of t over the run of columns around `rep` that change
   * assemblage within ±delta of t; null unless that run spans two columns and
   * its phases balance in one reaction.
   */
  private reaction(a: number, b: number, rep: number, t: number): InvariantReaction | null {
    const sys = this.system;
    const delta = Math.max(0.1, 5 * this.tol);
    const sides = (i: number) => {
      const x = sectionCell(this.grid.spec, i, 0)!.x;
      return [sys.solve(x, t - delta), sys.solve(x, t + delta)] as const;
    };
    const eqs = new Map<number, readonly [ThermalEquilibrium, ThermalEquilibrium]>();
    const changes = (i: number) => {
      if (!eqs.has(i)) eqs.set(i, sides(i));
      const [lo, hi] = eqs.get(i)!;
      return assemblageLabel(lo, sys.phases) !== assemblageLabel(hi, sys.phases);
    };
    if (!changes(rep)) return null;
    let i0 = rep;
    let i1 = rep;
    while (i0 > a && changes(i0 - 1)) i0--;
    while (i1 < b && changes(i1 + 1)) i1++;
    if (i1 === i0) return null;
    type P = { solid: number; comp: number[]; below: boolean; above: boolean };
    const set: P[] = [];
    for (let i = i0; i <= i1; i++) {
      const pair = eqs.get(i)!;
      for (const [side, eq] of [
        [false, pair[0]],
        [true, pair[1]],
      ] as const) {
        for (const p of eq.phases) {
          const comp =
            p.kind === "solid"
              ? Array.from(sys.phases[p.index]!.composition)
              : Array.from(p.composition);
          const solid = p.kind === "solid" ? p.index : -1;
          let q = set.find((o) =>
            solid >= 0
              ? o.solid === solid
              : o.solid < 0 && Math.hypot(...comp.map((v, k) => v - o.comp[k]!)) < 0.01,
          );
          if (!q) {
            q = { solid, comp, below: false, above: false };
            set.push(q);
          }
          if (side) q.above = true;
          else q.below = true;
        }
      }
    }
    if (set.length < 2) return null;
    const ns = nullSpace(set.map((p) => p.comp));
    if (ns.length !== 1) return null;
    let nu = ns[0]!;
    // Every listed phase must take part, and the reaction must change sign at t.
    if (nu.some((v) => Math.abs(v) < 1e-9)) return null;
    const gOf = (p: P, tt: number) =>
      p.solid >= 0 ? solidGibbs(sys.phases[p.solid]!, tt) : liquidGibbs(sys.liquid, p.comp, tt);
    const dG = (tt: number) => set.reduce((acc, p, k) => acc + nu[k]! * gOf(p, tt), 0);
    if (dG(t + 5) > 0) nu = nu.map((v) => -v);
    if (!(dG(t + 5) < 0 && dG(t - 5) > 0)) return null;
    // Formula units for solids (atoms per formula unit), atoms for the liquid.
    const perFu = set.map((p) =>
      p.solid >= 0 ? sys.phases[p.solid]!.counts.reduce((s, c) => s + c, 0) : 1,
    );
    const fu = nu.map((v, k) => v / perFu[k]!);
    const hasLiquid = set.some((p) => p.solid < 0);
    const ints = hasLiquid ? null : integerRatio(fu.map(Math.abs));
    const phases: ReactionPhase[] = set.map((p, k) => ({
      label: p.solid >= 0 ? sys.phases[p.solid]!.formula : "L",
      composition: p.comp,
      side: nu[k]! < 0 ? -1 : 1,
      coefficient: ints ? ints[k]! : null,
    }));
    const term = (p: ReactionPhase) =>
      p.coefficient && p.coefficient !== 1 ? `${p.coefficient} ${p.label}` : p.label;
    const side = (s: -1 | 1) =>
      phases
        .filter((p) => p.side === s)
        .sort((p, q) => Number(p.label === "L") - Number(q.label === "L"))
        .map(term)
        .join(" + ");
    return { t, i0, i1, phases, reaction: `${side(-1)} → ${side(1)}` };
  }

  /** Same reaction found in an overlapping or adjacent run (e.g. another row): extend. */
  private merge(r: InvariantReaction): void {
    const k = this.invariants.findIndex(
      (o) => o.reaction === r.reaction && Math.abs(o.t - r.t) <= 5 * this.tol,
    );
    if (k < 0) {
      this.invariants.push(r);
      return;
    }
    const o = this.invariants[k]!;
    this.invariants[k] = { ...o, i0: Math.min(o.i0, r.i0), i1: Math.max(o.i1, r.i1) };
  }
}

/** Invariant reactions of a finished T–x section (synchronous; scripts and tests). */
export function findInvariants(
  system: ThermalSystem,
  grid: SectionGrid,
  tol = 0.02,
): InvariantReaction[] {
  const job = new InvariantJob(system, grid, tol);
  while (!job.step(Infinity));
  return job.invariants.sort((a, b) => a.t - b.t);
}
