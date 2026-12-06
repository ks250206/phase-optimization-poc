import type { GridPoint } from "../domain/composition";
import type { Rng } from "../domain/rng";
import type { SearchDomain } from "../domain/searchDomain";
import { VisitedSet, type Observation, type Optimizer, type OptimizerFactory } from "./types";

/** Uniform sampling of the feasible lattice without replacement. */
class RandomSearch implements Optimizer {
  private visited!: VisitedSet;
  private rng!: Rng;
  initialize(domain: SearchDomain, initial: readonly Observation[], rng: Rng): void {
    this.visited = new VisitedSet(domain);
    this.rng = rng;
    for (const o of initial) this.visited.add(o.point);
  }
  ask(): GridPoint {
    return this.visited.sampleUnvisited(this.rng);
  }
  tell(o: Observation): void {
    this.visited.add(o.point);
  }
}

export const randomFactory: OptimizerFactory = {
  id: "random",
  label: "Random",
  short: "RND",
  version: "1.0.0",
  priority: "P0",
  description: "Uniform sampling from the feasible lattice, no duplicates until exhausted.",
  defaults: {},
  paramSpecs: [],
  create: () => new RandomSearch(),
};
