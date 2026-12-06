import type { GridPoint } from "../domain/composition";
import type { Rng } from "../domain/rng";
import type { SearchDomain } from "../domain/searchDomain";
import {
  KnownValues,
  coordsDim,
  coordsOf,
  pointFromCoords,
  projectCoords,
  symmetricEigen,
  valueOf,
} from "./common";
import {
  VisitedSet,
  bestOf,
  num,
  type Observation,
  type Optimizer,
  type OptimizerContext,
  type OptimizerFactory,
  type OptimizerParams,
} from "./types";

interface Sample {
  x: number[];
  /** Ranking key: objective minus a boundary-violation penalty. */
  key: number;
}

function gaussian(rng: Rng): number {
  let u = 0;
  while (u <= 1e-300) u = rng.next();
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * rng.next());
}

/**
 * (mu/mu_w, lambda)-CMA-ES (Hansen 2016 defaults) on the `dim` independent
 * barycentric coordinates of the domain simplex. Samples outside the simplex
 * are evaluated at their repaired lattice point and ranked with a penalty on
 * the distance to the simplex (boundary repair). Values of lattice points
 * already observed are reused in noise-free scenarios. Restarts from an
 * unvisited point when the step size falls below the lattice spacing or a
 * generation yields no new composition.
 */
class CmaEs implements Optimizer {
  private domain!: SearchDomain;
  private rng!: Rng;
  private known!: KnownValues;
  private visited!: VisitedSet;
  private d = 3;
  private lambda = 7;
  private mu = 3;
  private weights: number[] = [];
  private mueff = 1;
  private cc = 0;
  private cs = 0;
  private c1 = 0;
  private cmu = 0;
  private damps = 1;
  private chiN = 1;
  private mean: number[] = [];
  private sigma = 0.15;
  private c: number[] = [];
  private b: number[] = [];
  private diagD: number[] = [];
  private pc: number[] = [];
  private ps: number[] = [];
  private gen: Sample[] = [];
  private pending: number[] | null = null;
  private eigenAge = 0;
  private readonly sigma0: number;
  private readonly lambdaParam: number;
  private readonly penalty: number;
  private stats = { generations: 0, restarts: 0, reused: 0, sigma: 0 };

  constructor(params: OptimizerParams) {
    this.sigma0 = num(params, "sigma0", 0.2);
    this.lambdaParam = Math.round(num(params, "lambda", 0));
    this.penalty = num(params, "penalty", 10);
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
    const d = (this.d = coordsDim(domain));
    this.lambda = this.lambdaParam >= 2 ? this.lambdaParam : 4 + Math.floor(3 * Math.log(d));
    this.mu = Math.floor(this.lambda / 2);
    const raw = Array.from(
      { length: this.mu },
      (_, i) => Math.log(this.mu + 0.5) - Math.log(i + 1),
    );
    const sw = raw.reduce((a, v) => a + v, 0);
    this.weights = raw.map((w) => w / sw);
    this.mueff = 1 / this.weights.reduce((a, w) => a + w * w, 0);
    const me = this.mueff;
    this.cc = (4 + me / d) / (d + 4 + (2 * me) / d);
    this.cs = (me + 2) / (d + me + 5);
    this.c1 = 2 / ((d + 1.3) ** 2 + me);
    this.cmu = Math.min(1 - this.c1, (2 * (me - 2 + 1 / me)) / ((d + 2) ** 2 + me));
    this.damps = 1 + 2 * Math.max(0, Math.sqrt((me - 1) / (d + 1)) - 1) + this.cs;
    this.chiN = Math.sqrt(d) * (1 - 1 / (4 * d) + 1 / (21 * d * d));
    const best = bestOf(initial);
    this.restart(best ? coordsOf(domain, best.point) : coordsOf(domain, domain.sample(rng)), false);
  }

  private restart(mean: number[], count = true): void {
    const d = this.d;
    this.mean = mean;
    this.sigma = this.sigma0;
    this.c = Array.from({ length: d * d }, (_, i) => (i % (d + 1) === 0 ? 1 : 0));
    this.b = [...this.c];
    this.diagD = Array.from({ length: d }, () => 1);
    this.pc = Array.from({ length: d }, () => 0);
    this.ps = Array.from({ length: d }, () => 0);
    this.gen = [];
    this.eigenAge = 0;
    if (count) this.stats.restarts++;
  }

  private sample(): number[] {
    const d = this.d;
    const z = Array.from({ length: d }, () => gaussian(this.rng));
    const x = [...this.mean];
    for (let i = 0; i < d; i++) {
      let y = 0;
      for (let j = 0; j < d; j++) y += this.b[i * d + j]! * this.diagD[j]! * z[j]!;
      x[i]! += this.sigma * y;
    }
    return x;
  }

  private rankKey(x: number[], value: number): number {
    const p = projectCoords(this.domain, x);
    let v2 = 0;
    for (let i = 0; i < x.length; i++) v2 += (x[i]! - p[i]!) ** 2;
    return value - this.penalty * Math.sqrt(v2);
  }

  ask(): GridPoint {
    let reusedInRow = 0;
    for (;;) {
      const x = this.sample();
      const point = pointFromCoords(this.domain, x);
      const known = this.known.get(point);
      if (known === undefined) {
        this.pending = x;
        return point;
      }
      this.stats.reused++;
      this.push({ x, key: this.rankKey(x, known) });
      if (++reusedInRow >= 20 * this.lambda) {
        this.stats.restarts++;
        const p = this.visited.sampleUnvisited(this.rng);
        this.restart(coordsOf(this.domain, p), false);
        this.pending = coordsOf(this.domain, p);
        return p;
      }
    }
  }

  tell(o: Observation): void {
    this.known.add(o);
    this.visited.add(o.point);
    const x = this.pending ?? coordsOf(this.domain, o.point);
    this.pending = null;
    this.push({ x, key: this.rankKey(x, valueOf(o)) });
  }

  private push(s: Sample): void {
    this.gen.push(s);
    if (this.gen.length >= this.lambda) this.update();
  }

  private update(): void {
    const d = this.d;
    const gen = this.gen.sort((a, b) => b.key - a.key);
    this.gen = [];
    this.stats.generations++;
    const old = this.mean;
    const mean = Array.from({ length: d }, () => 0);
    for (let k = 0; k < this.mu; k++)
      for (let i = 0; i < d; i++) mean[i]! += this.weights[k]! * gen[k]!.x[i]!;
    this.mean = mean;
    const step = mean.map((m, i) => (m - old[i]!) / this.sigma);
    // C^{-1/2} step = B D^{-1} B^T step
    const bt = Array.from({ length: d }, (_, j) => {
      let s = 0;
      for (let i = 0; i < d; i++) s += this.b[i * d + j]! * step[i]!;
      return s / this.diagD[j]!;
    });
    const invSqrt = Array.from({ length: d }, (_, i) => {
      let s = 0;
      for (let j = 0; j < d; j++) s += this.b[i * d + j]! * bt[j]!;
      return s;
    });
    const csn = Math.sqrt(this.cs * (2 - this.cs) * this.mueff);
    for (let i = 0; i < d; i++) this.ps[i] = (1 - this.cs) * this.ps[i]! + csn * invSqrt[i]!;
    const psNorm = Math.sqrt(this.ps.reduce((a, v) => a + v * v, 0));
    const gens = this.stats.generations;
    const hsig =
      psNorm / Math.sqrt(1 - (1 - this.cs) ** (2 * gens)) / this.chiN < 1.4 + 2 / (d + 1) ? 1 : 0;
    const ccn = Math.sqrt(this.cc * (2 - this.cc) * this.mueff);
    for (let i = 0; i < d; i++) this.pc[i] = (1 - this.cc) * this.pc[i]! + hsig * ccn * step[i]!;
    const ys = gen.slice(0, this.mu).map((s) => s.x.map((v, i) => (v - old[i]!) / this.sigma));
    const dh = (1 - hsig) * this.cc * (2 - this.cc);
    for (let i = 0; i < d; i++) {
      for (let j = 0; j < d; j++) {
        let rankMu = 0;
        for (let k = 0; k < this.mu; k++) rankMu += this.weights[k]! * ys[k]![i]! * ys[k]![j]!;
        this.c[i * d + j] =
          (1 - this.c1 - this.cmu) * this.c[i * d + j]! +
          this.c1 * (this.pc[i]! * this.pc[j]! + dh * this.c[i * d + j]!) +
          this.cmu * rankMu;
      }
    }
    this.sigma *= Math.exp((this.cs / this.damps) * (psNorm / this.chiN - 1));
    this.sigma = Math.min(this.sigma, 1);
    if (++this.eigenAge >= 1) {
      this.eigenAge = 0;
      for (let i = 0; i < d; i++)
        for (let j = 0; j < i; j++) {
          const s = 0.5 * (this.c[i * d + j]! + this.c[j * d + i]!);
          this.c[i * d + j] = s;
          this.c[j * d + i] = s;
        }
      const { values, vectors } = symmetricEigen(this.c, d);
      this.b = vectors;
      this.diagD = values.map((v) => Math.sqrt(Math.max(1e-20, v)));
    }
    this.stats.sigma = this.sigma;
    // Restart when the search distribution is finer than the lattice spacing.
    const spread = this.sigma * Math.max(...this.diagD);
    if (!(spread > 0.25 / this.domain.resolution) || !Number.isFinite(spread)) {
      this.restart(coordsOf(this.domain, this.visited.sampleUnvisited(this.rng)));
    }
  }

  diagnostics() {
    return { ...this.stats };
  }
}

export const cmaesFactory: OptimizerFactory = {
  id: "cmaes",
  label: "CMA-ES",
  short: "CMA",
  version: "1.0.0",
  priority: "P1",
  description:
    "(mu/mu_w, lambda)-CMA-ES on independent simplex coordinates; penalised boundary repair, reuse of known values, restart below lattice spacing.",
  defaults: { sigma0: 0.2, lambda: 0, penalty: 10 },
  paramSpecs: [
    { key: "sigma0", label: "σ0", kind: "number", min: 0.01, max: 1, step: 0.01 },
    { key: "lambda", label: "λ (0 = auto)", kind: "integer", min: 0, max: 64, step: 1 },
    { key: "penalty", label: "Boundary penalty", kind: "number", min: 0, max: 100, step: 1 },
  ],
  create: (params) => new CmaEs(params),
};
