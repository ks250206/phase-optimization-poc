import { createRng, type Rng } from "../domain/rng";

/** Linear-interpolated quantile (type 7) of a sorted copy. NaN-free input expected. */
export function quantile(values: ArrayLike<number>, q: number): number {
  const a = Array.from(values)
    .filter((v) => !Number.isNaN(v))
    .sort((x, y) => x - y);
  if (a.length === 0) return NaN;
  const h = (a.length - 1) * q;
  const lo = Math.floor(h);
  const hi = Math.ceil(h);
  return a[lo]! + (h - lo) * (a[hi]! - a[lo]!);
}

export const median = (v: ArrayLike<number>): number => quantile(v, 0.5);

export function mean(v: ArrayLike<number>): number {
  let s = 0;
  let n = 0;
  for (let i = 0; i < v.length; i++) {
    if (Number.isNaN(v[i]!)) continue;
    s += v[i]!;
    n++;
  }
  return n ? s / n : NaN;
}

/** Percentile bootstrap CI of a statistic (seeded, deterministic). */
export function bootstrapCi(
  values: readonly number[],
  stat: (sample: number[]) => number = (s) => median(s),
  options: { resamples?: number; alpha?: number; seed?: number } = {},
): [number, number] {
  const b = options.resamples ?? 2000;
  const alpha = options.alpha ?? 0.05;
  const rng = createRng(options.seed ?? 12345);
  const n = values.length;
  if (n === 0) return [NaN, NaN];
  const stats = new Float64Array(b);
  const sample = new Array<number>(n);
  for (let r = 0; r < b; r++) {
    for (let i = 0; i < n; i++) sample[i] = values[rng.int(n)]!;
    stats[r] = stat(sample);
  }
  return [quantile(stats, alpha / 2), quantile(stats, 1 - alpha / 2)];
}

/**
 * Paired bootstrap of the mean difference a_i - b_i (same seeds). Returns the
 * mean difference, CI and a two-sided bootstrap p-value.
 */
export function pairedBootstrap(
  a: readonly number[],
  b: readonly number[],
  options: { resamples?: number; seed?: number } = {},
): { diff: number; ci: [number, number]; p: number } {
  if (a.length !== b.length) throw new Error("pairedBootstrap: length mismatch");
  const d = a.map((x, i) => x - b[i]!);
  const n = d.length;
  const obs = mean(d);
  const reps = options.resamples ?? 2000;
  const rng: Rng = createRng(options.seed ?? 54321);
  const stats = new Float64Array(reps);
  for (let r = 0; r < reps; r++) {
    let s = 0;
    for (let i = 0; i < n; i++) s += d[rng.int(n)]!;
    stats[r] = s / n;
  }
  let le = 0;
  let ge = 0;
  for (let r = 0; r < reps; r++) {
    if (stats[r]! <= 0) le++;
    if (stats[r]! >= 0) ge++;
  }
  const p = Math.min(1, (2 * Math.min(le, ge) + 1) / (reps + 1));
  return { diff: obs, ci: [quantile(stats, 0.025), quantile(stats, 0.975)], p };
}

/** Holm–Bonferroni adjusted p-values (same order as input). */
export function holm(pvalues: readonly number[]): number[] {
  const m = pvalues.length;
  const order = pvalues.map((p, i) => ({ p, i })).sort((x, y) => x.p - y.p);
  const adj = new Array<number>(m).fill(1);
  let running = 0;
  order.forEach(({ p, i }, k) => {
    running = Math.max(running, Math.min(1, (m - k) * p));
    adj[i] = running;
  });
  return adj;
}

/** Simple regret trace r_n = f* - max_{i<=n} f_true(x_i) (n = 1..B). */
export function regretTrace(bestTrue: ArrayLike<number>, fStar: number): Float64Array {
  const out = new Float64Array(bestTrue.length);
  for (let i = 0; i < bestTrue.length; i++) out[i] = Math.max(0, fStar - bestTrue[i]!);
  return out;
}

/** Checkpoint-independent normalised AUC: (1/B) sum_{n=1..B} r_n. */
export function regretAuc(regret: ArrayLike<number>, budget = regret.length): number {
  let s = 0;
  const b = Math.min(budget, regret.length);
  for (let i = 0; i < b; i++) s += regret[i]!;
  return s / b;
}

/** First evaluation count n (1-based) with r_n <= epsilon, or null if censored. */
export function timeToTarget(
  regret: ArrayLike<number>,
  epsilon: number,
  budget = regret.length,
): number | null {
  const b = Math.min(budget, regret.length);
  for (let i = 0; i < b; i++) if (regret[i]! <= epsilon) return i + 1;
  return null;
}

/** Median + IQR band of many traces at each evaluation index. */
export function traceBands(traces: readonly ArrayLike<number>[], length: number) {
  const med = new Float64Array(length);
  const q1 = new Float64Array(length);
  const q3 = new Float64Array(length);
  const col = new Float64Array(traces.length);
  for (let i = 0; i < length; i++) {
    for (let t = 0; t < traces.length; t++) col[t] = traces[t]![i]!;
    med[i] = quantile(col, 0.5);
    q1[i] = quantile(col, 0.25);
    q3[i] = quantile(col, 0.75);
  }
  return { median: med, q1, q3 };
}
