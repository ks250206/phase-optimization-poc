import type { GridPoint } from "../domain/composition";
import type { Rng } from "../domain/rng";
import type { SearchDomain } from "../domain/searchDomain";
import { KnownValues, valueOf } from "./common";
import { saAcceptance } from "./sa";
import {
  VisitedSet,
  num,
  type Observation,
  type Optimizer,
  type OptimizerContext,
  type OptimizerFactory,
  type OptimizerParams,
} from "./types";

interface Chain {
  point: GridPoint;
  value: number;
  temperature: number;
}

/** Replica-exchange swap acceptance for maximisation: min(1, exp((b_i - b_j)(f_j - f_i))). */
export function swapAcceptance(betaI: number, betaJ: number, fI: number, fJ: number): number {
  if (!Number.isFinite(fI) && !Number.isFinite(fJ)) return 0;
  const a = (betaI - betaJ) * (fJ - fI);
  if (Number.isNaN(a)) return 0;
  return a >= 0 ? 1 : Math.exp(a);
}

/**
 * Parallel tempering (replica exchange): K Metropolis chains at fixed,
 * geometrically spaced virtual temperatures share one evaluation budget
 * (round-robin, one evaluation per step). After each round, neighbouring
 * chains attempt a swap (alternating even/odd pairs), which satisfies detailed
 * balance and needs no evaluation. Proposals are the same symmetric integer
 * moves as SA; the hottest chain also makes uniform global jumps. Known values
 * are reused in noise-free runs, as in SA.
 */
class ParallelTempering implements Optimizer {
  private domain!: SearchDomain;
  private rng!: Rng;
  private known!: KnownValues;
  private visited!: VisitedSet;
  private chains: Chain[] = [];
  private turn = 0;
  private parity = 0;
  private readonly k: number;
  private readonly tMin: number;
  private readonly tMax: number;
  private readonly maxStep: number;
  private readonly jumpProb: number;
  private stats = { swapsTried: 0, swapsAccepted: 0, reused: 0, forcedJumps: 0, accepted: 0 };

  constructor(params: OptimizerParams) {
    this.k = Math.max(2, Math.round(num(params, "chains", 3)));
    this.tMin = num(params, "tMin", 0.005);
    this.tMax = num(params, "tMax", 0.15);
    this.maxStep = Math.max(1, Math.round(num(params, "maxStep", 2)));
    this.jumpProb = num(params, "jumpProb", 0.05);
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
    // Coldest chain starts at the best initial point, hotter chains at the next ones.
    const ranked = [...initial].sort((a, b) => valueOf(b) - valueOf(a));
    for (let i = 0; i < this.k; i++) {
      const o = ranked[i % Math.max(1, ranked.length)];
      const temperature = this.tMin * Math.pow(this.tMax / this.tMin, i / (this.k - 1));
      this.chains.push({
        point: o ? o.point : domain.sample(rng),
        value: o ? valueOf(o) : -Infinity,
        temperature,
      });
    }
  }

  private propose(chain: Chain, hottest: boolean): GridPoint {
    for (let attempt = 0; attempt < 1000; attempt++) {
      if (hottest && this.rng.next() < this.jumpProb) return this.domain.sample(this.rng);
      const p = this.domain.neighbor(chain.point, this.rng, this.maxStep);
      if (p) return p;
    }
    return this.domain.sample(this.rng);
  }

  private metropolis(chain: Chain, point: GridPoint, value: number): void {
    if (!Number.isFinite(value)) return;
    const a = saAcceptance(value, chain.value, chain.temperature);
    if (a >= 1 || this.rng.next() < a) {
      chain.point = point;
      chain.value = value;
      this.stats.accepted++;
    }
  }

  private advance(): void {
    this.turn++;
    if (this.turn < this.k) return;
    this.turn = 0;
    for (let i = this.parity; i + 1 < this.k; i += 2) {
      const a = this.chains[i]!;
      const b = this.chains[i + 1]!;
      this.stats.swapsTried++;
      const p = swapAcceptance(1 / a.temperature, 1 / b.temperature, a.value, b.value);
      if (p >= 1 || this.rng.next() < p) {
        this.stats.swapsAccepted++;
        [a.point, b.point] = [b.point, a.point];
        [a.value, b.value] = [b.value, a.value];
      }
    }
    this.parity ^= 1;
  }

  ask(): GridPoint {
    for (let attempt = 0; attempt < 500; attempt++) {
      const chain = this.chains[this.turn]!;
      const p = this.propose(chain, this.turn === this.k - 1);
      const known = this.known.get(p);
      if (known === undefined) return p;
      this.stats.reused++;
      this.metropolis(chain, p, known);
      this.advance();
    }
    this.stats.forcedJumps++;
    return this.visited.sampleUnvisited(this.rng);
  }

  tell(o: Observation): void {
    this.known.add(o);
    this.visited.add(o.point);
    this.metropolis(this.chains[this.turn]!, o.point, valueOf(o));
    this.advance();
  }

  diagnostics() {
    return {
      ...this.stats,
      swapRate: this.stats.swapsTried ? this.stats.swapsAccepted / this.stats.swapsTried : 0,
    };
  }
}

export const ptFactory: OptimizerFactory = {
  id: "pt",
  label: "Parallel tempering",
  short: "PT",
  version: "1.0.0",
  priority: "P1",
  description:
    "K Metropolis chains at geometric virtual temperatures sharing the budget round-robin; detailed-balance replica swaps between neighbours.",
  defaults: { chains: 3, tMin: 0.005, tMax: 0.15, maxStep: 2, jumpProb: 0.05 },
  paramSpecs: [
    { key: "chains", label: "Chains K", kind: "integer", min: 2, max: 16, step: 1 },
    { key: "tMin", label: "T min", kind: "number", min: 1e-4, max: 1, step: 0.005 },
    { key: "tMax", label: "T max", kind: "number", min: 1e-3, max: 10, step: 0.05 },
    { key: "maxStep", label: "Max step", kind: "integer", min: 1, max: 10, step: 1 },
    {
      key: "jumpProb",
      label: "Jump prob. (hottest)",
      kind: "number",
      min: 0,
      max: 0.5,
      step: 0.01,
    },
  ],
  create: (params) => new ParallelTempering(params),
};
