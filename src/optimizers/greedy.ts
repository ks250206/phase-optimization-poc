import type { GridPoint } from "../domain/composition";
import type { Rng } from "../domain/rng";
import type { SearchDomain } from "../domain/searchDomain";
import {
  bestOf,
  VisitedSet,
  type Observation,
  type Optimizer,
  type OptimizerFactory,
} from "./types";

/**
 * Greedy first-improvement local search on the unit move graph. When every
 * neighbour of the current point has been evaluated (a local optimum), it
 * restarts from a random unvisited point.
 */
class GreedyLocal implements Optimizer {
  private domain!: SearchDomain;
  private rng!: Rng;
  private visited!: VisitedSet;
  private current: GridPoint | null = null;
  private currentValue = -Infinity;
  private restarting = false;
  private restarts = 0;
  initialize(domain: SearchDomain, initial: readonly Observation[], rng: Rng): void {
    this.domain = domain;
    this.rng = rng;
    this.visited = new VisitedSet(domain);
    for (const o of initial) this.visited.add(o.point);
    const b = bestOf(initial);
    if (b) {
      this.current = b.point;
      this.currentValue = b.value!;
    }
  }
  ask(): GridPoint {
    this.restarting = false;
    if (this.current) {
      const fresh = this.domain.neighbors(this.current).filter((p) => !this.visited.has(p));
      if (fresh.length > 0) return fresh[this.rng.int(fresh.length)]!;
    }
    this.restarting = true;
    this.restarts++;
    return this.visited.sampleUnvisited(this.rng);
  }
  tell(o: Observation): void {
    this.visited.add(o.point);
    const v = o.failed || o.value === null ? -Infinity : o.value;
    if (this.restarting || v > this.currentValue) {
      if (this.restarting && v === -Infinity && this.current) return;
      this.current = o.point;
      this.currentValue = v;
    }
  }
  diagnostics() {
    return { restarts: this.restarts };
  }
}

export const greedyFactory: OptimizerFactory = {
  id: "greedy",
  label: "Greedy local",
  short: "GRD",
  version: "1.0.0",
  priority: "P0",
  description:
    "First-improvement hill climbing over unevaluated unit-move neighbours, random restart at local optima.",
  defaults: {},
  paramSpecs: [],
  create: () => new GreedyLocal(),
};
