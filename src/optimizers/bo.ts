import { levelOf, type GridPoint } from "../domain/composition";
import type { Rng } from "../domain/rng";
import type { SearchDomain } from "../domain/searchDomain";
import { expectedImprovement, extendGp, fitGp, fitGpGrid, type GpModel } from "./gp";
import {
  VisitedSet,
  num,
  type Observation,
  type Optimizer,
  type OptimizerContext,
  type OptimizerFactory,
  type OptimizerParams,
} from "./types";

const LENGTHSCALES = [0.02, 0.04, 0.07, 0.12, 0.2, 0.35];
const NOISES_DET = [1e-6, 1e-4, 1e-2];
const NOISES_NOISY = [0.01, 0.05, 0.2, 0.5];

/**
 * Bayesian optimisation: GP (Matérn 5/2) on (x_Li, x_P, x_Ge[, T]) + expected
 * improvement over a candidate set (all feasible points for small domains,
 * else fresh uniform candidates + local candidates around the best points).
 * For large budgets the GP is trained on a subset (best half + most recent),
 * a declared variant controlled by `maxTrain`.
 */
class BayesianOptimization implements Optimizer {
  private domain!: SearchDomain;
  private rng!: Rng;
  private ctx!: OptimizerContext;
  private visited!: VisitedSet;
  private obs: Observation[] = [];
  private model: GpModel | null = null;
  private trainIdx: number[] = [];
  private readonly xi: number;
  private readonly nGlobal: number;
  private readonly nLocal: number;
  private readonly maxTrain: number;
  private readonly refitEvery: number;
  private readonly boundPoints: number;
  private sinceRefit = Infinity;
  private stats = {
    candidates: 0,
    fits: 0,
    lengthscale: 0,
    noise: 0,
    trainSize: 0,
    maxEi: 0,
    fitMs: 0,
    acqMs: 0,
    exactPredictions: 0,
    extensions: 0,
  };

  constructor(params: OptimizerParams) {
    this.xi = num(params, "xi", 0.01);
    this.nGlobal = Math.round(num(params, "candidates", 384));
    this.nLocal = Math.round(num(params, "localCandidates", 128));
    this.maxTrain = Math.round(num(params, "maxTrain", 256));
    this.refitEvery = Math.max(1, Math.round(num(params, "refitEvery", 8)));
    this.boundPoints = Math.max(1, Math.min(16, Math.round(num(params, "boundPoints", 8))));
  }

  initialize(
    domain: SearchDomain,
    initial: readonly Observation[],
    rng: Rng,
    ctx: OptimizerContext,
  ): void {
    this.domain = domain;
    this.rng = rng;
    this.ctx = ctx;
    this.visited = new VisitedSet(domain);
    for (const o of initial) {
      this.obs.push(o);
      this.visited.add(o.point);
    }
  }

  /** Feature dimension: 3 composition coordinates (+ normalised temperature). */
  private get dim(): number {
    return this.domain.temperature ? 4 : 3;
  }

  private feature(p: GridPoint): number[] {
    const n = this.domain.resolution;
    const f = [p[0] / n, p[1] / n, p[2] / n];
    if (this.domain.temperature) f.push(levelOf(p) / (this.domain.levels - 1));
    return f;
  }

  private trainingSet(): number[] {
    const ok: number[] = [];
    for (let i = 0; i < this.obs.length; i++)
      if (!this.obs[i]!.failed && this.obs[i]!.value !== null) ok.push(i);
    if (ok.length <= this.maxTrain) return ok;
    const half = Math.floor(this.maxTrain / 2);
    const byValue = [...ok].sort((a, b) => this.obs[b]!.value! - this.obs[a]!.value! || a - b);
    const chosen = new Set(byValue.slice(0, half));
    for (let i = ok.length - 1; i >= 0 && chosen.size < this.maxTrain; i--) chosen.add(ok[i]!);
    return [...chosen].sort((a, b) => a - b);
  }

  private fit(): void {
    const t0 = performance.now();
    const idx = this.trainingSet();
    const prevIdx = this.trainIdx;
    this.trainIdx = idx;
    const dim = this.dim;
    const xs = new Float64Array(idx.length * dim);
    const ys = new Float64Array(idx.length);
    idx.forEach((oi, j) => {
      xs.set(this.feature(this.obs[oi]!.point), dim * j);
      ys[j] = this.obs[oi]!.value!;
    });
    const refit = this.sinceRefit >= this.refitEvery || idx.length <= 64 || !this.model;
    if (refit) {
      const noises = this.ctx.noisy ? NOISES_NOISY : NOISES_DET;
      // Full ML-II grid while data are few; afterwards a local grid search
      // around the current lengthscale (neighbouring grid values) halves the cost.
      let ls = LENGTHSCALES;
      if (this.model && idx.length > 64) {
        const at = LENGTHSCALES.indexOf(this.model.hyper.lengthscale);
        if (at >= 0) ls = LENGTHSCALES.slice(Math.max(0, at - 1), at + 2);
      }
      this.model =
        fitGpGrid(xs, ys, ls, noises, dim) ?? fitGpGrid(xs, ys, LENGTHSCALES, noises, dim);
      this.sinceRefit = 0;
    } else {
      // Same hyperparameters: extend the Cholesky factor when the training set
      // only grew at the end (always the case while n <= maxTrain).
      const prefix = prevIdx.length <= idx.length && prevIdx.every((v, j) => idx[j] === v);
      const extended = prefix ? extendGp(this.model!, xs, ys) : null;
      if (extended) this.stats.extensions++;
      this.model =
        extended ??
        fitGp(xs, ys, this.model!.hyper, dim) ??
        fitGpGrid(xs, ys, LENGTHSCALES, NOISES_NOISY, dim);
    }
    this.sinceRefit++;
    this.stats.fits++;
    if (this.model) {
      this.stats.lengthscale = this.model.hyper.lengthscale;
      this.stats.noise = this.model.hyper.noise;
      this.stats.trainSize = this.model.n;
    }
    this.stats.fitMs += performance.now() - t0;
  }

  private candidates(): GridPoint[] {
    const d = this.domain;
    const allowRepeat = this.ctx.noisy;
    const out: GridPoint[] = [];
    const seen = new Set<number>();
    const push = (p: GridPoint) => {
      const i = d.indexOf(p);
      if (i < 0 || seen.has(i)) return;
      if (!allowRepeat && this.visited.hasIndex(i)) return;
      seen.add(i);
      out.push(p);
    };
    if (d.size <= this.nGlobal + this.nLocal) {
      for (let i = 0; i < d.size; i++) push(d.pointAt(i));
      return out;
    }
    for (let k = 0; k < this.nGlobal; k++) push(d.sample(this.rng));
    // Local candidates: short random walks from the best observed points.
    const ranked = this.obs
      .map((o, i) => ({ o, i }))
      .filter((e) => !e.o.failed && e.o.value !== null)
      .sort((a, b) => b.o.value! - a.o.value! || a.i - b.i)
      .slice(0, 5);
    if (ranked.length > 0) {
      for (let k = 0; k < this.nLocal; k++) {
        let p = ranked[k % ranked.length]!.o.point;
        const steps = 1 + this.rng.int(4);
        for (let s = 0; s < steps; s++) p = d.neighbor(p, this.rng, 1) ?? p;
        push(p);
      }
    }
    return out;
  }

  ask(): GridPoint {
    this.fit();
    const model = this.model;
    if (!model) return this.visited.sampleUnvisited(this.rng);
    const t0 = performance.now();
    let incumbent = -Infinity;
    if (this.ctx.noisy) {
      const tm = model.trainMean();
      for (let j = 0; j < tm.length; j++) incumbent = Math.max(incumbent, tm[j]!);
    } else {
      for (const o of this.obs)
        if (!o.failed && o.value !== null) incumbent = Math.max(incumbent, o.value);
    }
    const cands = this.candidates();
    this.stats.candidates = cands.length;
    if (cands.length === 0) return this.visited.sampleUnvisited(this.rng);
    // Exact pruning: EI is increasing in sd and the posterior sd is bounded by
    // the sd given only the `boundPoints` most correlated training points, so a
    // candidate whose bound EI cannot beat the best exact EI is skipped.
    const xi = this.xi * model.scale;
    const nC = cands.length;
    const means = new Float64Array(nC);
    const bound = new Float64Array(nC);
    const k = new Float64Array(model.n);
    for (let c = 0; c < nC; c++) {
      means[c] = model.predictMean(this.feature(cands[c]!), k);
      bound[c] = expectedImprovement(
        means[c]!,
        model.sdUpperFromK(k, this.boundPoints),
        incumbent,
        xi,
      );
    }
    const order = Array.from({ length: nC }, (_, c) => c).sort(
      (a, b) => bound[b]! - bound[a]! || a - b,
    );
    let best = -1;
    let bestEi = -Infinity;
    let exact = 0;
    for (const c of order) {
      if (bound[c]! < bestEi) break;
      model.predictMean(this.feature(cands[c]!), k);
      const sd = model.sdFromK(k);
      exact++;
      const ei = expectedImprovement(means[c]!, sd, incumbent, xi);
      if (ei > bestEi || (ei === bestEi && c < best)) {
        bestEi = ei;
        best = c;
      }
    }
    this.stats.exactPredictions += exact;
    this.stats.maxEi = bestEi;
    this.stats.acqMs += performance.now() - t0;
    return cands[best]!;
  }

  tell(o: Observation): void {
    this.obs.push(o);
    this.visited.add(o.point);
  }

  recommend(): GridPoint | null {
    if (!this.ctx.noisy || !this.model) {
      let best: Observation | null = null;
      for (const o of this.obs)
        if (!o.failed && o.value !== null && (!best || o.value > best.value!)) best = o;
      return best?.point ?? null;
    }
    const tm = this.model.trainMean();
    let bj = 0;
    for (let j = 1; j < tm.length; j++) if (tm[j]! > tm[bj]!) bj = j;
    const oi = this.trainIdx[bj];
    return oi === undefined ? null : this.obs[oi]!.point;
  }

  diagnostics() {
    return { ...this.stats };
  }
}

export const boFactory: OptimizerFactory = {
  id: "bo",
  label: "Bayesian optimization",
  short: "BO",
  version: "1.1.0",
  priority: "P0",
  description:
    "GP (Matérn 5/2, standardised y, Cholesky + jitter, ML-II grid) + expected improvement over global + local candidates.",
  defaults: {
    xi: 0.01,
    candidates: 384,
    localCandidates: 128,
    maxTrain: 256,
    refitEvery: 8,
    boundPoints: 8,
  },
  paramSpecs: [
    { key: "xi", label: "EI ξ (std units)", kind: "number", min: 0, max: 1, step: 0.01 },
    {
      key: "candidates",
      label: "Global candidates",
      kind: "integer",
      min: 64,
      max: 8192,
      step: 64,
    },
    {
      key: "localCandidates",
      label: "Local candidates",
      kind: "integer",
      min: 0,
      max: 4096,
      step: 32,
    },
    {
      key: "maxTrain",
      label: "Max training points",
      kind: "integer",
      min: 32,
      max: 1024,
      step: 16,
    },
    { key: "refitEvery", label: "Hyper refit interval", kind: "integer", min: 1, max: 64, step: 1 },
    { key: "boundPoints", label: "EI bound points", kind: "integer", min: 1, max: 16, step: 1 },
  ],
  create: (params) => new BayesianOptimization(params),
};
