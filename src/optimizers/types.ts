import type { GridPoint } from "../domain/composition";
import type { Rng } from "../domain/rng";
import type { SearchDomain } from "../domain/searchDomain";

/** What an optimizer is told after each evaluation. No truth values ever. */
export interface Observation {
  readonly point: GridPoint;
  /** Observed score (possibly noisy). null when the experiment failed. */
  readonly value: number | null;
  readonly failed: boolean;
}

export interface OptimizerContext {
  /** Total evaluation budget including the shared initial design. */
  readonly budget: number;
  /** Number of initial-design evaluations already performed. */
  readonly initialCount: number;
  /** Whether repeated measurements of the same point can differ. */
  readonly noisy: boolean;
}

export type ParamValue = number | boolean | string;
export type OptimizerParams = Readonly<Record<string, ParamValue>>;

export interface ParamSpec {
  readonly key: string;
  readonly label: string;
  readonly kind: "number" | "integer" | "boolean";
  readonly min?: number;
  readonly max?: number;
  readonly step?: number;
}

/** Common ask/tell interface. Optimizers only see the domain and observations. */
export interface Optimizer {
  initialize(
    domain: SearchDomain,
    initial: readonly Observation[],
    rng: Rng,
    context: OptimizerContext,
  ): void;
  ask(): GridPoint;
  tell(observation: Observation): void;
  /** Recommended point (default: best observed). */
  recommend?(): GridPoint | null;
  /** Optimizer-internal counters for logging (e.g. SA acceptance). */
  diagnostics?(): Readonly<Record<string, number>>;
}

export interface OptimizerFactory {
  readonly id: OptimizerId;
  readonly label: string;
  readonly short: string;
  readonly version: string;
  readonly priority: "P0" | "P1";
  readonly description: string;
  readonly defaults: OptimizerParams;
  readonly paramSpecs: readonly ParamSpec[];
  create(params: OptimizerParams): Optimizer;
}

export type OptimizerId =
  | "random"
  | "sobol"
  | "greedy"
  | "sa"
  | "de"
  | "ga"
  | "bo"
  | "pso"
  | "cmaes"
  | "pt"
  | "direct"
  | "mcts";

export function num(params: OptimizerParams, key: string, fallback: number): number {
  const v = params[key];
  return typeof v === "number" && Number.isFinite(v) ? v : fallback;
}

/** Best non-failed observation (ties: earliest). */
export function bestOf(observations: readonly Observation[]): Observation | null {
  let best: Observation | null = null;
  for (const o of observations) {
    if (o.failed || o.value === null) continue;
    if (!best || o.value > best.value!) best = o;
  }
  return best;
}

/** Tracks visited lattice indices for duplicate-avoiding samplers. */
export class VisitedSet {
  private readonly seen: Uint8Array;
  private count = 0;
  private readonly domain: SearchDomain;
  constructor(domain: SearchDomain) {
    this.domain = domain;
    this.seen = new Uint8Array(domain.size);
  }
  add(point: GridPoint): void {
    const i = this.domain.indexOf(point);
    if (i >= 0 && !this.seen[i]) {
      this.seen[i] = 1;
      this.count++;
    }
  }
  has(point: GridPoint): boolean {
    const i = this.domain.indexOf(point);
    return i >= 0 && this.seen[i] === 1;
  }
  hasIndex(i: number): boolean {
    return this.seen[i] === 1;
  }
  get size(): number {
    return this.count;
  }
  get full(): boolean {
    return this.count >= this.domain.size;
  }
  /** Uniformly random unvisited point (falls back to any point when exhausted). */
  sampleUnvisited(rng: Rng): GridPoint {
    const d = this.domain;
    if (this.full) return d.sample(rng);
    if (this.count < d.size * 0.5) {
      for (let attempt = 0; attempt < 10_000; attempt++) {
        const i = rng.int(d.size);
        if (!this.seen[i]) return d.pointAt(i);
      }
    }
    const remaining = d.size - this.count;
    let target = rng.int(remaining);
    for (let i = 0; i < d.size; i++) {
      if (this.seen[i]) continue;
      if (target-- === 0) return d.pointAt(i);
    }
    return d.sample(rng);
  }
}
