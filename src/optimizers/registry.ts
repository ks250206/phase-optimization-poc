import { boFactory } from "./bo";
import { cmaesFactory } from "./cmaes";
import { deFactory } from "./de";
import { directFactory } from "./direct";
import { gaFactory } from "./ga";
import { greedyFactory } from "./greedy";
import { mctsFactory } from "./mcts";
import { psoFactory } from "./pso";
import { ptFactory } from "./pt";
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
  cmaesFactory,
  psoFactory,
  ptFactory,
  directFactory,
  mctsFactory,
];

/** Default UI selection: SA, BO and Random (DESIGN.md §6). */
export const DEFAULT_SELECTION: readonly OptimizerId[] = ["sa", "bo", "random"];

export function getOptimizer(id: OptimizerId): OptimizerFactory {
  const f = OPTIMIZERS.find((o) => o.id === id);
  if (!f) throw new Error(`Unknown optimizer ${id}`);
  return f;
}
