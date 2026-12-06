import type { GridPoint } from "../domain/composition";
import type { Rng } from "../domain/rng";
import type { SearchDomain } from "../domain/searchDomain";
import { KnownValues } from "./common";
import {
  VisitedSet,
  num,
  type Observation,
  type Optimizer,
  type OptimizerContext,
  type OptimizerFactory,
  type OptimizerParams,
} from "./types";

interface Member {
  w: number[];
  point: GridPoint;
  value: number;
}

const valueOf = (o: Observation): number => (o.failed || o.value === null ? -Infinity : o.value);

/**
 * DE/rand/1/bin in barycentric-weight space of the domain simplex. Trial
 * vectors are projected onto the simplex and repaired to the lattice; the
 * repaired composition is what enters the population. In noise-free runs a
 * trial that repeats an observed composition is judged with the remembered
 * value instead of being measured again.
 */
class DifferentialEvolution implements Optimizer {
  private domain!: SearchDomain;
  private rng!: Rng;
  private pop: Member[] = [];
  private target = 0;
  private pending: { w: number[]; point: GridPoint } | null = null;
  private visited!: VisitedSet;
  private readonly f: number;
  private readonly cr: number;
  private fallbacks = 0;
  private reused = 0;
  private known!: KnownValues;

  constructor(params: OptimizerParams) {
    this.f = num(params, "F", 0.7);
    this.cr = num(params, "CR", 0.9);
  }

  initialize(
    domain: SearchDomain,
    initial: readonly Observation[],
    rng: Rng,
    ctx: OptimizerContext,
  ): void {
    this.domain = domain;
    this.rng = rng;
    this.visited = new VisitedSet(domain);
    this.known = new KnownValues(domain, !ctx.noisy);
    for (const o of initial) {
      this.known.add(o);
      this.visited.add(o.point);
      this.pop.push({ w: domain.toWeights(this.comp(o.point)), point: o.point, value: valueOf(o) });
    }
  }

  private comp(p: GridPoint) {
    const n = this.domain.resolution;
    return [p[0] / n, p[1] / n, p[2] / n, p[3] / n];
  }

  ask(): GridPoint {
    for (let k = 0; k < 50 * Math.max(4, this.pop.length); k++) {
      const p = this.trial();
      if (!this.pending) return p;
      const known = this.known.get(p);
      if (known === undefined) return p;
      this.reused++;
      this.select(known);
    }
    this.fallbacks++;
    this.pending = null;
    return this.visited.sampleUnvisited(this.rng);
  }

  private trial(): GridPoint {
    const np = this.pop.length;
    if (np < 4) {
      this.fallbacks++;
      const p = this.visited.sampleUnvisited(this.rng);
      this.pending = null;
      return p;
    }
    const i = this.target;
    const pick = (exclude: number[]): number => {
      for (;;) {
        const r = this.rng.int(np);
        if (!exclude.includes(r)) return r;
      }
    };
    const r1 = pick([i]);
    const r2 = pick([i, r1]);
    const r3 = pick([i, r1, r2]);
    const x = this.pop[i]!.w;
    const a = this.pop[r1]!.w;
    const b = this.pop[r2]!.w;
    const c = this.pop[r3]!.w;
    const d = x.length;
    const jr = this.rng.int(d);
    const u = x.map((xi, j) =>
      this.rng.next() < this.cr || j === jr ? a[j]! + this.f * (b[j]! - c[j]!) : xi,
    );
    const point = this.domain.repairWeights(u);
    this.pending = { w: this.domain.toWeights(this.comp(point)), point };
    return point;
  }

  /** Greedy one-to-one selection of the pending trial against its target. */
  private select(v: number): void {
    if (this.pending && this.pop.length >= 4) {
      const i = this.target;
      if (v >= this.pop[i]!.value)
        this.pop[i] = { w: this.pending.w, point: this.pending.point, value: v };
      this.target = (i + 1) % this.pop.length;
    }
    this.pending = null;
  }

  tell(o: Observation): void {
    this.visited.add(o.point);
    this.known.add(o);
    const v = valueOf(o);
    if (this.pending && this.pop.length >= 4) this.select(v);
    else if (this.pop.length < 4)
      this.pop.push({ w: this.domain.toWeights(this.comp(o.point)), point: o.point, value: v });
    this.pending = null;
  }

  recommend(): GridPoint | null {
    let best: Member | null = null;
    for (const m of this.pop) if (!best || m.value > best.value) best = m;
    return best?.point ?? null;
  }

  diagnostics() {
    return { fallbacks: this.fallbacks, population: this.pop.length, reused: this.reused };
  }
}

export const deFactory: OptimizerFactory = {
  id: "de",
  label: "Differential evolution",
  short: "DE",
  version: "1.1.0",
  priority: "P0",
  description:
    "DE/rand/1/bin on simplex weights, population = shared initial design, simplex projection + lattice repair; known values reused in noise-free runs.",
  defaults: { F: 0.7, CR: 0.9 },
  paramSpecs: [
    { key: "F", label: "F", kind: "number", min: 0.05, max: 2, step: 0.05 },
    { key: "CR", label: "CR", kind: "number", min: 0, max: 1, step: 0.05 },
  ],
  create: (params) => new DifferentialEvolution(params),
};
