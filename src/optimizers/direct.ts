import type { GridPoint } from "../domain/composition";
import type { Rng } from "../domain/rng";
import type { SearchDomain } from "../domain/searchDomain";
import { KnownValues, valueOf } from "./common";
import {
  VisitedSet,
  num,
  type Observation,
  type Optimizer,
  type OptimizerContext,
  type OptimizerFactory,
  type OptimizerParams,
} from "./types";

interface Simplex {
  /**
   * Vertices as domain vectors (barycentric weights, plus t ∈ [0, 1] for a
   * temperature axis).
   */
  vertices: number[][];
  /** Longest edge (composition fractions, plus t). */
  size: number;
  /** Whether some edge is still longer than the lattice spacing. */
  divisible: boolean;
  /** Observed value at the repaired centroid (NaN until evaluated). */
  value: number;
}

export interface SizedValue {
  readonly size: number;
  readonly value: number;
}

/**
 * Indices of potentially optimal simplices (maximisation): among the best
 * simplex of each size, those on the upper-right convex hull of (size, value)
 * from the overall best to the largest, with the usual epsilon condition
 * f_j + K d_j >= f_max + eps |f_max| (Jones et al. 1993).
 */
export function potentiallyOptimal(items: readonly SizedValue[], eps = 1e-4): number[] {
  const bySize = new Map<number, number>();
  items.forEach((s, i) => {
    if (!Number.isFinite(s.value)) return;
    const key = Math.round(s.size * 1e9);
    const cur = bySize.get(key);
    if (cur === undefined || s.value > items[cur]!.value) bySize.set(key, i);
  });
  const cand = [...bySize.values()].sort((a, b) => items[a]!.size - items[b]!.size);
  if (cand.length === 0) return [];
  let fMax = -Infinity;
  let start = 0;
  cand.forEach((i, k) => {
    if (items[i]!.value >= fMax) {
      fMax = items[i]!.value;
      start = k;
    }
  });
  const hull: number[] = [];
  for (let k = start; k < cand.length; k++) {
    const p = items[cand[k]!]!;
    while (hull.length >= 2) {
      const a = items[hull[hull.length - 2]!]!;
      const b = items[hull[hull.length - 1]!]!;
      const cross =
        (b.size - a.size) * (p.value - a.value) - (b.value - a.value) * (p.size - a.size);
      if (cross >= 0) hull.pop();
      else break;
    }
    hull.push(cand[k]!);
  }
  // Epsilon test with the largest admissible Lipschitz constant of each hull
  // point (the slope to the next larger hull point; unbounded for the last).
  const target = fMax + eps * Math.abs(fMax);
  return hull.filter((idx, h) => {
    if (h === hull.length - 1) return true;
    const a = items[idx]!;
    const b = items[hull[h + 1]!]!;
    const kHi = (a.value - b.value) / Math.max(1e-300, b.size - a.size);
    return a.value + kHi * a.size >= target;
  });
}

/**
 * Simplicial DIRECT (DISIMPL-C style) on the domain simplex: every simplex is
 * sampled at its centroid (repaired to the lattice); in each iteration the
 * potentially optimal simplices are bisected along their longest edge. A
 * deterministic global/local trade-off without tuning parameters, used as the
 * low-dimensional global baseline. Simplices smaller than the lattice spacing
 * are not divided further; centroids that land on known lattice points reuse
 * the value (noise-free runs).
 */
class SimplicialDirect implements Optimizer {
  private domain!: SearchDomain;
  private rng!: Rng;
  private known!: KnownValues;
  private visited!: VisitedSet;
  private all: Simplex[] = [];
  private queue: Simplex[] = [];
  private pending: Simplex | null = null;
  private readonly eps: number;
  private stats = { iterations: 0, simplices: 0, reused: 0, fallbacks: 0 };

  constructor(params: OptimizerParams) {
    this.eps = num(params, "epsilon", 1e-4);
  }

  initialize(
    domain: SearchDomain,
    initial: readonly Observation[],
    rng: Rng,
    ctx: OptimizerContext,
  ): void {
    this.domain = domain;
    this.rng = rng;
    this.known = new KnownValues(domain, !ctx.noisy);
    this.visited = new VisitedSet(domain);
    for (const o of initial) {
      this.known.add(o);
      this.visited.add(o.point);
    }
    const m = domain.dim + 1;
    const unit = (i: number) => Array.from({ length: m }, (_, j) => (i === j ? 1 : 0));
    if (!domain.temperature) {
      this.enqueue(Array.from({ length: m }, (_, i) => unit(i)));
    } else {
      // Staircase triangulation of the prism simplex × [0, 1] into m
      // simplices: S_k = conv{(e_0,0) … (e_k,0), (e_k,1) … (e_{m-1},1)}.
      for (let k = 0; k < m; k++) {
        const vs: number[][] = [];
        for (let i = 0; i <= k; i++) vs.push([...unit(i), 0]);
        for (let i = k; i < m; i++) vs.push([...unit(i), 1]);
        this.enqueue(vs);
      }
    }
  }

  /** Edge length and whether the lattice still resolves the edge. */
  private edge(
    a: readonly number[],
    b: readonly number[],
  ): { length: number; resolvable: boolean } {
    const d = this.domain;
    const m = d.dim + 1;
    const xa = d.fromWeights(a.slice(0, m));
    const xb = d.fromWeights(b.slice(0, m));
    let dc = 0;
    for (let e = 0; e < 4; e++) dc += (xa[e]! - xb[e]!) ** 2;
    dc = Math.sqrt(dc);
    const dt = d.temperature ? Math.abs(a[m]! - b[m]!) : 0;
    const resolvable = dc * d.resolution >= 1 || (d.levels > 1 && dt * (d.levels - 1) >= 1);
    return { length: Math.hypot(dc, dt), resolvable };
  }

  private enqueue(vertices: number[][]): void {
    let size = 0;
    let divisible = false;
    for (let a = 0; a < vertices.length; a++)
      for (let b = a + 1; b < vertices.length; b++) {
        const e = this.edge(vertices[a]!, vertices[b]!);
        size = Math.max(size, e.length);
        divisible ||= e.resolvable;
      }
    const s: Simplex = { vertices, size, divisible, value: Number.NaN };
    this.all.push(s);
    this.queue.push(s);
    this.stats.simplices++;
  }

  private centroid(s: Simplex): GridPoint {
    const m = s.vertices.length;
    const w = Array.from({ length: m }, (_, j) => {
      let t = 0;
      for (const v of s.vertices) t += v[j]!;
      return t / m;
    });
    return this.domain.decode(w);
  }

  private divide(s: Simplex): void {
    const vs = s.vertices;
    let ia = 0;
    let ib = 1;
    let longest = -1;
    for (let a = 0; a < vs.length; a++)
      for (let b = a + 1; b < vs.length; b++) {
        const e = this.edge(vs[a]!, vs[b]!);
        if (e.resolvable && e.length > longest) {
          longest = e.length;
          ia = a;
          ib = b;
        }
      }
    const mid = vs[ia]!.map((v, j) => 0.5 * (v + vs[ib]![j]!));
    // The parent is replaced by its two halves.
    this.all.splice(this.all.indexOf(s), 1);
    this.enqueue(vs.map((v, k) => (k === ia ? mid : v)));
    this.enqueue(vs.map((v, k) => (k === ib ? mid : v)));
  }

  private iterate(): boolean {
    const divisible = this.all.filter((s) => s.divisible && !Number.isNaN(s.value));
    if (divisible.length === 0) return false;
    const chosen = potentiallyOptimal(divisible, this.eps).map((i) => divisible[i]!);
    if (chosen.length === 0) return false;
    this.stats.iterations++;
    for (const s of chosen) this.divide(s);
    return true;
  }

  ask(): GridPoint {
    for (let guard = 0; guard < 100_000; guard++) {
      const s = this.queue.shift();
      if (!s) {
        if (!this.iterate()) break;
        continue;
      }
      const p = this.centroid(s);
      const known = this.known.get(p);
      if (known === undefined) {
        this.pending = s;
        return p;
      }
      this.stats.reused++;
      s.value = known;
    }
    this.stats.fallbacks++;
    this.pending = null;
    return this.visited.sampleUnvisited(this.rng);
  }

  tell(o: Observation): void {
    this.known.add(o);
    this.visited.add(o.point);
    if (this.pending) this.pending.value = valueOf(o);
    this.pending = null;
  }

  diagnostics() {
    return { ...this.stats, open: this.all.length };
  }
}

export const directFactory: OptimizerFactory = {
  id: "direct",
  label: "Simplicial DIRECT",
  short: "DIR",
  version: "1.0.0",
  priority: "P1",
  description:
    "DISIMPL-style DIRECT: centroid sampling of simplices, bisection of potentially optimal simplices along the longest edge; parameter-free global/local baseline.",
  defaults: { epsilon: 1e-4 },
  paramSpecs: [{ key: "epsilon", label: "ε", kind: "number", min: 0, max: 0.1, step: 0.0001 }],
  create: (params) => new SimplicialDirect(params),
};
