import { boFactory } from "./bo";
import { deFactory } from "./de";
import { gaFactory } from "./ga";
import { greedyFactory } from "./greedy";
import { randomFactory } from "./random";
import { saFactory } from "./sa";
import { sobolFactory } from "./sobol";
import type { OptimizerFactory, OptimizerId } from "./types";

export const OPTIMIZERS: readonly OptimizerFactory[] = [
  saFactory,
  boFactory,
  randomFactory,
  sobolFactory,
  greedyFactory,
  deFactory,
  gaFactory,
];

/** Default UI selection: SA, BO and Random (DESIGN.md §6). */
export const DEFAULT_SELECTION: readonly OptimizerId[] = ["sa", "bo", "random"];

export function getOptimizer(id: OptimizerId): OptimizerFactory {
  const f = OPTIMIZERS.find((o) => o.id === id);
  if (!f) throw new Error(`Unknown optimizer ${id}`);
  return f;
}
