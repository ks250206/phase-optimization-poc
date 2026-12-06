import type { GridPoint } from "../domain/composition";
import type { Rng } from "../domain/rng";
import type { SearchDomain } from "../domain/searchDomain";
import { KnownValues, coordsOf, pointFromCoords, projectCoords, valueOf } from "./common";
import {
  VisitedSet,
  num,
  type Observation,
  type Optimizer,
  type OptimizerContext,
  type OptimizerFactory,
  type OptimizerParams,
} from "./types";

interface Particle {
  x: number[];
  v: number[];
  best: number[];
  bestValue: number;
}

/**
 * Global-best particle swarm (constriction coefficients, Clerc & Kennedy) on
 * the `dim` independent simplex coordinates. Positions are projected onto the
 * simplex after each move (absorbing boundary); each particle is evaluated at
 * its repaired lattice point. The swarm is seeded from the shared initial
 * design. Known values are reused in noise-free runs; a particle that keeps
 * landing on known points is re-seeded at an unvisited point.
 */
class ParticleSwarm implements Optimizer {
  private domain!: SearchDomain;
  private rng!: Rng;
  private known!: KnownValues;
  private visited!: VisitedSet;
  private swarm: Particle[] = [];
  private gBest: number[] = [];
  private gBestValue = -Infinity;
  private turn = 0;
  private pending: Particle | null = null;
  private readonly inertia: number;
  private readonly c1: number;
  private readonly c2: number;
  private readonly vMax: number;
  private readonly size: number;
  private stats = { reused: 0, reseeds: 0 };

  constructor(params: OptimizerParams) {
    this.inertia = num(params, "inertia", 0.7298);
    this.c1 = num(params, "c1", 1.4962);
    this.c2 = num(params, "c2", 1.4962);
    this.vMax = num(params, "vMax", 0.2);
    this.size = Math.max(2, Math.round(num(params, "swarm", 16)));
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
    const ranked = [...initial].sort((a, b) => valueOf(b) - valueOf(a));
    for (let i = 0; i < this.size; i++) {
      const o = ranked[i];
      const x = coordsOf(domain, o ? o.point : domain.sample(rng));
      const value = o ? valueOf(o) : -Infinity;
      this.swarm.push({ x, v: this.randomVelocity(x), best: [...x], bestValue: value });
      if (value > this.gBestValue) {
        this.gBestValue = value;
        this.gBest = [...x];
      }
    }
    if (this.gBest.length === 0) this.gBest = [...this.swarm[0]!.x];
  }

  /** SPSO-2011 style initial velocity: half the way to a random point. */
  private randomVelocity(x: number[]): number[] {
    const u = coordsOf(this.domain, this.domain.sample(this.rng));
    return x.map((xi, j) => (u[j]! - xi) / 2);
  }

  private move(p: Particle): void {
    const d = p.x.length;
    const next = new Array<number>(d);
    for (let j = 0; j < d; j++) {
      let v =
        this.inertia * p.v[j]! +
        this.c1 * this.rng.next() * (p.best[j]! - p.x[j]!) +
        this.c2 * this.rng.next() * (this.gBest[j]! - p.x[j]!);
      v = Math.max(-this.vMax, Math.min(this.vMax, v));
      next[j] = p.x[j]! + v;
    }
    const projected = projectCoords(this.domain, next);
    p.v = projected.map((x, j) => x - p.x[j]!);
    p.x = projected;
  }

  private record(p: Particle, value: number): void {
    if (value > p.bestValue) {
      p.bestValue = value;
      p.best = [...p.x];
    }
    if (value > this.gBestValue) {
      this.gBestValue = value;
      this.gBest = [...p.x];
    }
  }

  ask(): GridPoint {
    for (let attempt = 0; attempt < 50 * this.size; attempt++) {
      const p = this.swarm[this.turn]!;
      this.turn = (this.turn + 1) % this.swarm.length;
      this.move(p);
      const point = pointFromCoords(this.domain, p.x);
      const known = this.known.get(point);
      if (known === undefined) {
        this.pending = p;
        return point;
      }
      this.stats.reused++;
      this.record(p, known);
    }
    // Stagnation: re-seed one particle at an unvisited composition.
    this.stats.reseeds++;
    const point = this.visited.sampleUnvisited(this.rng);
    const p = this.swarm[this.turn]!;
    p.x = coordsOf(this.domain, point);
    p.v = this.randomVelocity(p.x);
    this.pending = p;
    return point;
  }

  tell(o: Observation): void {
    this.known.add(o);
    this.visited.add(o.point);
    if (this.pending) this.record(this.pending, valueOf(o));
    this.pending = null;
  }

  diagnostics() {
    return { ...this.stats, gBest: this.gBestValue };
  }
}

export const psoFactory: OptimizerFactory = {
  id: "pso",
  label: "Particle swarm",
  short: "PSO",
  version: "1.0.0",
  priority: "P1",
  description:
    "Global-best PSO with constriction coefficients on independent simplex coordinates; absorbing projection, swarm seeded from the initial design.",
  defaults: { swarm: 16, inertia: 0.7298, c1: 1.4962, c2: 1.4962, vMax: 0.2 },
  paramSpecs: [
    { key: "swarm", label: "Swarm size", kind: "integer", min: 2, max: 128, step: 1 },
    { key: "inertia", label: "Inertia w", kind: "number", min: 0, max: 1.2, step: 0.01 },
    { key: "c1", label: "c1 (cognitive)", kind: "number", min: 0, max: 4, step: 0.05 },
    { key: "c2", label: "c2 (social)", kind: "number", min: 0, max: 4, step: 0.05 },
    { key: "vMax", label: "v max", kind: "number", min: 0.01, max: 1, step: 0.01 },
  ],
  create: (params) => new ParticleSwarm(params),
};
