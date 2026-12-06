import type { GridPoint } from "../domain/composition";
import type { Rng } from "../domain/rng";
import type { SearchDomain } from "../domain/searchDomain";
import {
  num,
  type Observation,
  type Optimizer,
  type OptimizerFactory,
  type OptimizerParams,
} from "./types";

interface Individual {
  point: GridPoint;
  value: number;
}

const valueOf = (o: Observation): number => (o.failed || o.value === null ? -Infinity : o.value);

/**
 * Generational GA: tournament selection, blend (BLX-like) crossover in
 * simplex-weight space + lattice repair, integer move mutation, elitism.
 */
class GeneticAlgorithm implements Optimizer {
  private domain!: SearchDomain;
  private rng!: Rng;
  private pop: Individual[] = [];
  private queue: GridPoint[] = [];
  private children: Individual[] = [];
  private generation = 0;
  private readonly tournament: number;
  private readonly crossover: number;
  private readonly mutation: number;
  private readonly elite: number;
  private readonly mutationSteps: number;

  constructor(params: OptimizerParams) {
    this.tournament = Math.max(2, Math.round(num(params, "tournament", 3)));
    this.crossover = num(params, "crossover", 0.9);
    this.mutation = num(params, "mutation", 0.4);
    this.elite = Math.max(0, Math.round(num(params, "elite", 2)));
    this.mutationSteps = Math.max(1, Math.round(num(params, "mutationSteps", 3)));
  }

  initialize(domain: SearchDomain, initial: readonly Observation[], rng: Rng): void {
    this.domain = domain;
    this.rng = rng;
    this.pop = initial.map((o) => ({ point: o.point, value: valueOf(o) }));
    if (this.pop.length === 0) this.pop.push({ point: domain.sample(rng), value: -Infinity });
  }

  private select(): Individual {
    let best: Individual | null = null;
    for (let k = 0; k < this.tournament; k++) {
      const c = this.pop[this.rng.int(this.pop.length)]!;
      if (!best || c.value > best.value) best = c;
    }
    return best!;
  }

  private comp(p: GridPoint) {
    const n = this.domain.resolution;
    return [p[0] / n, p[1] / n, p[2] / n, p[3] / n];
  }

  private makeChild(): GridPoint {
    const a = this.select();
    let point = a.point;
    if (this.rng.next() < this.crossover) {
      const b = this.select();
      const wa = this.domain.toWeights(this.comp(a.point));
      const wb = this.domain.toWeights(this.comp(b.point));
      const alpha = -0.25 + 1.5 * this.rng.next();
      point = this.domain.repairWeights(wa.map((x, j) => alpha * x + (1 - alpha) * wb[j]!));
    }
    if (this.rng.next() < this.mutation) {
      const steps = 1 + this.rng.int(this.mutationSteps);
      for (let s = 0; s < steps; s++) point = this.domain.neighbor(point, this.rng, 1) ?? point;
    }
    return point;
  }

  private refill(): void {
    const n = Math.max(1, this.pop.length - Math.min(this.elite, this.pop.length - 1));
    for (let i = 0; i < n; i++) this.queue.push(this.makeChild());
  }

  ask(): GridPoint {
    if (this.queue.length === 0) this.refill();
    return this.queue.shift()!;
  }

  tell(o: Observation): void {
    this.children.push({ point: o.point, value: valueOf(o) });
    if (this.queue.length === 0) {
      const sorted = [...this.pop].sort((x, y) => y.value - x.value);
      const keep = Math.min(this.elite, this.pop.length - 1);
      const size = this.pop.length;
      this.pop = [...sorted.slice(0, keep), ...this.children].slice(0, size);
      this.children = [];
      this.generation++;
    }
  }

  recommend(): GridPoint | null {
    let best: Individual | null = null;
    for (const m of [...this.pop, ...this.children]) if (!best || m.value > best.value) best = m;
    return best?.point ?? null;
  }

  diagnostics() {
    return { generation: this.generation };
  }
}

export const gaFactory: OptimizerFactory = {
  id: "ga",
  label: "Genetic algorithm",
  short: "GA",
  version: "1.0.0",
  priority: "P0",
  description:
    "Tournament selection, blend crossover + repair, integer move mutation, elitism (generational).",
  defaults: { tournament: 3, crossover: 0.9, mutation: 0.4, elite: 2, mutationSteps: 3 },
  paramSpecs: [
    { key: "tournament", label: "Tournament", kind: "integer", min: 2, max: 8, step: 1 },
    { key: "crossover", label: "Crossover p", kind: "number", min: 0, max: 1, step: 0.05 },
    { key: "mutation", label: "Mutation p", kind: "number", min: 0, max: 1, step: 0.05 },
    { key: "elite", label: "Elites", kind: "integer", min: 0, max: 8, step: 1 },
    { key: "mutationSteps", label: "Mutation steps", kind: "integer", min: 1, max: 10, step: 1 },
  ],
  create: (params) => new GeneticAlgorithm(params),
};
