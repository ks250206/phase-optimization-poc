import type { GridPoint } from "../domain/composition";
import type { Rng } from "../domain/rng";
import type { SearchDomain } from "../domain/searchDomain";
import {
  bestOf,
  num,
  type Observation,
  type Optimizer,
  type OptimizerContext,
  type OptimizerFactory,
  type OptimizerParams,
} from "./types";

/** Geometric cooling T(t) = T0 (Tend/T0)^(t / max(1, B-1)). */
export function saTemperature(
  t0: number,
  tEnd: number,
  t: number,
  remainingBudget: number,
): number {
  return t0 * Math.pow(tEnd / t0, t / Math.max(1, remainingBudget - 1));
}

/** Metropolis acceptance for maximisation: min(1, exp((f_new - f_old) / T)). */
export function saAcceptance(fNew: number, fOld: number, temperature: number): number {
  if (fNew >= fOld) return 1;
  if (!(temperature > 0)) return 0;
  return Math.exp((fNew - fOld) / temperature);
}

/**
 * Simulated annealing on the integer lattice.
 * Proposal: a uniformly chosen symmetric unit move scaled by a uniform step in
 * 1..maxStep, mixed with a symmetric uniform global jump (prob. jumpProb).
 * Infeasible proposals are self-loops (never sent to the oracle), so the
 * proposal kernel stays symmetric and no Hastings correction is needed.
 * T is a virtual temperature in objective units (log10 S/cm), not physical.
 */
class SimulatedAnnealing implements Optimizer {
  private domain!: SearchDomain;
  private rng!: Rng;
  private current!: GridPoint;
  private currentValue = -Infinity;
  private best: GridPoint | null = null;
  private bestValue = -Infinity;
  private t = 0;
  private remaining = 1;
  private readonly t0: number;
  private readonly tEnd: number;
  private readonly maxStep: number;
  private readonly jumpProb: number;
  private stats = {
    accepted: 0,
    acceptedWorse: 0,
    rejected: 0,
    selfLoops: 0,
    jumps: 0,
    temperature: 0,
  };

  constructor(params: OptimizerParams) {
    this.t0 = num(params, "t0", 0.3);
    this.tEnd = num(params, "tEnd", 0.003);
    this.maxStep = Math.max(1, Math.round(num(params, "maxStep", 2)));
    this.jumpProb = num(params, "jumpProb", 0.02);
  }

  initialize(
    domain: SearchDomain,
    initial: readonly Observation[],
    rng: Rng,
    ctx: OptimizerContext,
  ): void {
    this.domain = domain;
    this.rng = rng;
    this.remaining = Math.max(1, ctx.budget - ctx.initialCount);
    const b = bestOf(initial);
    this.current = b ? b.point : domain.sample(rng);
    this.currentValue = b ? b.value! : -Infinity;
    this.best = b ? b.point : null;
    this.bestValue = this.currentValue;
    this.stats.temperature = this.t0;
  }

  ask(): GridPoint {
    for (let attempt = 0; attempt < 10_000; attempt++) {
      if (this.rng.next() < this.jumpProb) {
        this.stats.jumps++;
        return this.domain.sample(this.rng);
      }
      const p = this.domain.neighbor(this.current, this.rng, this.maxStep);
      if (p) return p;
      this.stats.selfLoops++;
    }
    return this.domain.sample(this.rng);
  }

  tell(o: Observation): void {
    const temperature = saTemperature(this.t0, this.tEnd, this.t, this.remaining);
    this.stats.temperature = temperature;
    this.t++;
    if (o.failed || o.value === null) {
      this.stats.rejected++;
      return;
    }
    if (o.value > this.bestValue) {
      this.bestValue = o.value;
      this.best = o.point;
    }
    const a = saAcceptance(o.value, this.currentValue, temperature);
    if (a >= 1 || this.rng.next() < a) {
      if (o.value < this.currentValue) this.stats.acceptedWorse++;
      this.stats.accepted++;
      this.current = o.point;
      this.currentValue = o.value;
    } else {
      this.stats.rejected++;
    }
  }

  recommend(): GridPoint | null {
    return this.best;
  }

  diagnostics() {
    return { ...this.stats };
  }
}

export const saFactory: OptimizerFactory = {
  id: "sa",
  label: "Simulated annealing",
  short: "SA",
  version: "1.0.0",
  priority: "P0",
  description:
    "Metropolis chain from the best initial point; symmetric integer moves + uniform global jumps; geometric cooling over the remaining budget.",
  defaults: { t0: 0.3, tEnd: 0.003, maxStep: 2, jumpProb: 0.02 },
  paramSpecs: [
    { key: "t0", label: "T0", kind: "number", min: 1e-4, max: 10, step: 0.05 },
    { key: "tEnd", label: "Tend", kind: "number", min: 1e-5, max: 1, step: 0.001 },
    { key: "maxStep", label: "Max step", kind: "integer", min: 1, max: 10, step: 1 },
    { key: "jumpProb", label: "Jump prob.", kind: "number", min: 0, max: 0.5, step: 0.01 },
  ],
  create: (params) => new SimulatedAnnealing(params),
};
