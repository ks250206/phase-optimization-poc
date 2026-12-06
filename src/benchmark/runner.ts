import { gridKey, gridToComposition, levelOf, type GridPoint } from "../domain/composition";
import { createRng, hash32 } from "../domain/rng";
import type { DomainSpec, SearchDomain } from "../domain/searchDomain";
import type { TruthModel } from "../property/objective";
import type { ScenarioId } from "../property/scenarios";
import { getOptimizer } from "../optimizers/registry";
import type { Observation, OptimizerId, OptimizerParams } from "../optimizers/types";

export const FLAG_FAILED = 1;
export const FLAG_DUPLICATE = 2;
export const FLAG_INITIAL = 4;

export interface RunConfig {
  readonly scenarioId: ScenarioId;
  readonly scenarioSeed: number;
  readonly domain: DomainSpec;
  readonly optimizerId: OptimizerId;
  readonly params: OptimizerParams;
  readonly budget: number;
  readonly initialCount: number;
  readonly runSeed: number;
}

export interface RunResult {
  readonly config: RunConfig;
  readonly optimizerVersion: string;
  /** Evaluated lattice points, 4 per evaluation. */
  readonly points: Uint16Array;
  /**
   * Temperature level of each evaluation (domains with a temperature axis
   * only); the temperature in K follows from config.domain.temperature.
   */
  readonly levels?: Uint16Array;
  /** Optimizer-visible observations (NaN when failed). */
  readonly observed: Float64Array;
  /** Offline truth (never shown to the optimizer). */
  readonly truth: Float64Array;
  readonly flags: Uint8Array;
  /** Running max of truth over evaluations 1..n. */
  readonly bestTrue: Float64Array;
  /** Truth value of the optimizer's recommended point after each evaluation. */
  readonly recommendedTrue: Float64Array;
  readonly uniquePoints: number;
  readonly duplicates: number;
  readonly failures: number;
  readonly invalidProposals: number;
  readonly repairs: {
    projections: number;
    roundings: number;
    nearestSearches: number;
    selfLoops: number;
  };
  readonly optimizerMs: number;
  readonly oracleMs: number;
  readonly elapsedMs: number;
  readonly diagnostics: Readonly<Record<string, number>>;
  /**
   * Exact lattice optimum of this run's own problem instance (attached by the
   * benchmark worker). Regret uses it when present, so runs on different
   * instances (S6 "instance per run") are each measured against their own f*.
   */
  readonly fStar?: number;
}

/** Seeded initial design shared by all optimizers for a given run seed. */
export function initialDesign(domain: SearchDomain, count: number, runSeed: number): GridPoint[] {
  const rng = createRng(hash32(runSeed, 0x1417));
  const want = Math.min(count, domain.size);
  const chosen = new Set<number>();
  const out: GridPoint[] = [];
  while (out.length < want) {
    const i = rng.int(domain.size);
    if (chosen.has(i)) continue;
    chosen.add(i);
    out.push(domain.pointAt(i));
  }
  return out;
}

/**
 * Observation noise is a pure function of (scenario seed, point, replicate),
 * independent of the optimizer's random stream.
 */
export function observe(
  model: TruthModel,
  scenarioSeed: number,
  point: GridPoint,
  resolution: number,
  replicate: number,
  truth: number,
  levels = 1,
): { value: number | null; failed: boolean } {
  const noise = model.scenario.noise;
  if (!noise) return { value: truth, failed: false };
  const key =
    levels > 1 ? gridKey(point, resolution) * levels + levelOf(point) : gridKey(point, resolution);
  const r = createRng(hash32(0x0b5e, scenarioSeed, resolution, key, replicate));
  if (r.next() < noise.failureRate) return { value: null, failed: true };
  return { value: truth + noise.sd * r.normal(), failed: false };
}

export interface RunHandle {
  /** Advance for at most `maxMs` milliseconds. Returns true when finished. */
  step(maxMs: number): boolean;
  readonly progress: number;
  result(): RunResult;
}

/**
 * Evaluation broker. Enforces canonical lattice points, the budget (every
 * oracle request costs 1, cache hits included), duplicate accounting, noise
 * and logging. The optimizer receives only the domain and observations.
 */
export function createRun(config: RunConfig, domain: SearchDomain, model: TruthModel): RunHandle {
  const t0 = performance.now();
  const factory = getOptimizer(config.optimizerId);
  const budget = config.budget;
  if (!(budget >= 1)) throw new Error("Budget must be >= 1");
  const initialCount = Math.min(config.initialCount, budget, domain.size);
  const n = domain.resolution;
  const points = new Uint16Array(budget * 4);
  const thermalAxis = domain.temperature !== null;
  const levels = thermalAxis ? new Uint16Array(budget) : undefined;
  const observed = new Float64Array(budget).fill(NaN);
  const truth = new Float64Array(budget).fill(NaN);
  const flags = new Uint8Array(budget);
  const bestTrue = new Float64Array(budget).fill(NaN);
  const recommendedTrue = new Float64Array(budget).fill(NaN);
  const truthCache = new Map<number, number>();
  const replicate = new Map<number, number>();
  let evals = 0;
  let oracleMs = 0;
  let optimizerMs = 0;
  let duplicates = 0;
  let failures = 0;
  let invalid = 0;
  let best = -Infinity;
  let bestObservedIdx = -1;
  const statsBefore = { ...domain.stats };

  const evaluate = (p: GridPoint, isInitial: boolean): Observation => {
    if (evals >= budget) throw new Error("Budget exceeded (broker invariant)");
    if (!domain.isValid(p)) throw new Error(`Invalid point reached broker: ${p.join(",")}`);
    const ts = performance.now();
    const key = domain.indexOf(p);
    let f = truthCache.get(key);
    let dup = false;
    if (f === undefined) {
      f = model.evaluate(gridToComposition(p, n), domain.temperatureOf(p));
      truthCache.set(key, f);
    } else {
      dup = true;
      duplicates++;
    }
    const rep = replicate.get(key) ?? 0;
    replicate.set(key, rep + 1);
    const obs = observe(model, config.scenarioSeed, p, n, rep, f, domain.levels);
    oracleMs += performance.now() - ts;
    const i = evals++;
    for (let e = 0; e < 4; e++) points[4 * i + e] = p[e]!;
    if (levels) levels[i] = levelOf(p);
    truth[i] = f;
    observed[i] = obs.value ?? NaN;
    flags[i] =
      (obs.failed ? FLAG_FAILED : 0) | (dup ? FLAG_DUPLICATE : 0) | (isInitial ? FLAG_INITIAL : 0);
    if (obs.failed) failures++;
    best = Math.max(best, f);
    bestTrue[i] = best;
    if (!obs.failed && (bestObservedIdx < 0 || obs.value! > observed[bestObservedIdx]!))
      bestObservedIdx = i;
    return { point: p, value: obs.value, failed: obs.failed };
  };

  const truthOf = (p: GridPoint | null): number => {
    if (!p) return NaN;
    const c = truthCache.get(domain.indexOf(p));
    return c ?? model.evaluate(gridToComposition(p, n), domain.temperatureOf(p));
  };

  const recordRecommendation = (i: number, optimizerRec: GridPoint | null | undefined) => {
    if (optimizerRec !== undefined && optimizerRec !== null)
      recommendedTrue[i] = truthOf(optimizerRec);
    else if (bestObservedIdx >= 0) recommendedTrue[i] = truth[bestObservedIdx]!;
  };

  // Shared initial design (counts against the budget).
  const initial = initialDesign(domain, initialCount, config.runSeed).map((p) => evaluate(p, true));
  for (let i = 0; i < evals; i++) {
    // recommendation during the initial design = best observed so far
    let bi = -1;
    for (let j = 0; j <= i; j++)
      if (!(flags[j]! & FLAG_FAILED) && (bi < 0 || observed[j]! > observed[bi]!)) bi = j;
    recommendedTrue[i] = bi >= 0 ? truth[bi]! : NaN;
  }

  const optimizer = factory.create({ ...factory.defaults, ...config.params });
  const rng = createRng(hash32(config.runSeed, 0x0b7));
  const ctx = { budget, initialCount, noisy: model.scenario.noise !== null };
  const ti = performance.now();
  optimizer.initialize(domain, initial, rng, ctx);
  optimizerMs += performance.now() - ti;
  let done = evals >= budget;
  const noisy = ctx.noisy;

  return {
    get progress() {
      return evals / budget;
    },
    step(maxMs: number): boolean {
      const start = performance.now();
      while (!done) {
        const ta = performance.now();
        let p = optimizer.ask();
        optimizerMs += performance.now() - ta;
        if (!domain.isValid(p)) {
          // Defensive: optimizers must return feasible points; repair and count.
          invalid++;
          p = domain.repair(gridToComposition(p, n), levelOf(p));
        }
        const o = evaluate(p, false);
        const tt = performance.now();
        optimizer.tell(o);
        const rec = noisy && optimizer.recommend ? optimizer.recommend() : undefined;
        optimizerMs += performance.now() - tt;
        recordRecommendation(evals - 1, rec);
        if (evals >= budget) done = true;
        if (performance.now() - start >= maxMs) break;
      }
      return done;
    },
    result(): RunResult {
      if (!done) throw new Error("Run not finished");
      const s = domain.stats;
      return {
        config,
        optimizerVersion: factory.version,
        points,
        ...(levels ? { levels } : {}),
        observed,
        truth,
        flags,
        bestTrue,
        recommendedTrue,
        uniquePoints: truthCache.size,
        duplicates,
        failures,
        invalidProposals: invalid,
        repairs: {
          projections: s.projections - statsBefore.projections,
          roundings: s.roundings - statsBefore.roundings,
          nearestSearches: s.nearestSearches - statsBefore.nearestSearches,
          selfLoops: s.selfLoops - statsBefore.selfLoops,
        },
        optimizerMs,
        oracleMs,
        elapsedMs: performance.now() - t0,
        diagnostics: optimizer.diagnostics ? optimizer.diagnostics() : {},
      };
    },
  };
}

/** Run to completion synchronously (tests, scripts). */
export function runToCompletion(
  config: RunConfig,
  domain: SearchDomain,
  model: TruthModel,
): RunResult {
  const h = createRun(config, domain, model);
  while (!h.step(1e9));
  return h.result();
}
