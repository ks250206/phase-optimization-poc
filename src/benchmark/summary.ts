import type { RunResult } from "./runner";
import {
  bootstrapCi,
  holm,
  mean,
  median,
  pairedBootstrap,
  quantile,
  regretAuc,
  regretTrace,
  timeToTarget,
} from "./statistics";

export const DEFAULT_CHECKPOINTS = [32, 64, 128, 256, 512, 1024] as const;
export const DEFAULT_EPSILON = 0.1;

export interface AlgorithmSummary {
  readonly optimizerId: string;
  readonly runs: number;
  readonly checkpoint: number;
  readonly medianRegret: number;
  readonly q1: number;
  readonly q3: number;
  readonly ci: [number, number];
  readonly medianRecommendedRegret: number;
  readonly successRate: number;
  readonly medianAuc: number;
  /** Median time-to-target over runs; censored runs count as +Infinity. */
  readonly medianTimeToTarget: number;
  readonly reached: number;
  readonly meanUnique: number;
  readonly meanDuplicates: number;
  readonly meanFailures: number;
  readonly meanOptimizerMs: number;
  readonly meanOracleMs: number;
  /** Paired comparison against the best algorithm (by median regret). */
  readonly vsBest: { diff: number; ci: [number, number]; p: number; pHolm: number } | null;
}

export interface SummaryOptions {
  readonly checkpoint: number;
  readonly epsilon: number;
  readonly fStar: number;
}

/** The run's own instance optimum when known, else the shared reference. */
export const runFStar = (r: RunResult, fallback: number): number => r.fStar ?? fallback;

export function finalRegrets(
  runs: readonly RunResult[],
  fStar: number,
  checkpoint: number,
): number[] {
  return runs.map((r) => {
    const i = Math.min(checkpoint, r.bestTrue.length) - 1;
    return Math.max(0, runFStar(r, fStar) - r.bestTrue[i]!);
  });
}

function bySeed(runs: readonly RunResult[]): Map<number, RunResult> {
  return new Map(runs.map((r) => [r.config.runSeed, r]));
}

export function summarize(
  groups: ReadonlyMap<string, readonly RunResult[]>,
  opts: SummaryOptions,
): AlgorithmSummary[] {
  const base: Omit<AlgorithmSummary, "vsBest">[] = [];
  for (const [id, runs] of groups) {
    if (runs.length === 0) continue;
    const cp = Math.min(opts.checkpoint, runs[0]!.bestTrue.length);
    const regrets = finalRegrets(runs, opts.fStar, cp);
    const rec = runs.map((r) => Math.max(0, runFStar(r, opts.fStar) - r.recommendedTrue[cp - 1]!));
    const traces = runs.map((r) => regretTrace(r.bestTrue, runFStar(r, opts.fStar)));
    const ttt = traces.map((t) => timeToTarget(t, opts.epsilon, cp));
    base.push({
      optimizerId: id,
      runs: runs.length,
      checkpoint: cp,
      medianRegret: median(regrets),
      q1: quantile(regrets, 0.25),
      q3: quantile(regrets, 0.75),
      ci: bootstrapCi(regrets, (s) => median(s), { seed: 7 }),
      medianRecommendedRegret: median(rec),
      successRate: regrets.filter((r) => r <= opts.epsilon).length / regrets.length,
      medianAuc: median(traces.map((t) => regretAuc(t, cp))),
      medianTimeToTarget: median(ttt.map((t) => (t === null ? Infinity : t))),
      reached: ttt.filter((t) => t !== null).length,
      meanUnique: mean(runs.map((r) => r.uniquePoints)),
      meanDuplicates: mean(runs.map((r) => r.duplicates)),
      meanFailures: mean(runs.map((r) => r.failures)),
      meanOptimizerMs: mean(runs.map((r) => r.optimizerMs)),
      meanOracleMs: mean(runs.map((r) => r.oracleMs)),
    });
  }
  if (base.length === 0) return [];
  const ranked = [...base].sort(
    (a, b) => a.medianRegret - b.medianRegret || a.medianAuc - b.medianAuc,
  );
  const bestId = ranked[0]!.optimizerId;
  const bestRuns = bySeed(groups.get(bestId)!);
  const comparisons = ranked.slice(1).map((s) => {
    const runs = groups.get(s.optimizerId)!;
    const paired = runs.filter((r) => bestRuns.has(r.config.runSeed));
    if (paired.length < 2) return { id: s.optimizerId, res: null };
    const a = finalRegrets(paired, opts.fStar, s.checkpoint);
    const b = finalRegrets(
      paired.map((r) => bestRuns.get(r.config.runSeed)!),
      opts.fStar,
      s.checkpoint,
    );
    return { id: s.optimizerId, res: pairedBootstrap(a, b, { seed: 99 }) };
  });
  const adj = holm(comparisons.map((c) => c.res?.p ?? 1));
  return ranked.map((s) => {
    const k = comparisons.findIndex((c) => c.id === s.optimizerId);
    if (k < 0 || !comparisons[k]!.res) return { ...s, vsBest: null };
    const r = comparisons[k]!.res!;
    return { ...s, vsBest: { ...r, pHolm: adj[k]! } };
  });
}
