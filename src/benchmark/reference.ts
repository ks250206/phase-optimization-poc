import type { SearchDomain } from "../domain/searchDomain";
import type { TruthModel } from "../property/objective";

export interface ReferenceResult {
  /** f* = max over the finite feasible lattice. */
  readonly best: number;
  readonly worst: number;
  /** Feasible-set indices attaining f* within tolerance. */
  readonly argmax: readonly number[];
  /** True objective for every feasible point, in domain index order. */
  readonly field: Float64Array;
  readonly elapsedMs: number;
}

/**
 * Exhaustive enumeration of the true objective on the domain lattice
 * (reference only, never visible to optimizers). Optionally chunked so that
 * workers can report progress / abort.
 */
export function computeReference(
  domain: SearchDomain,
  model: TruthModel,
  options: {
    tolerance?: number;
    onProgress?: (done: number, total: number) => boolean | void;
  } = {},
): ReferenceResult {
  const t0 = performance.now();
  const tol = options.tolerance ?? 1e-12;
  const field = new Float64Array(domain.size);
  let best = -Infinity;
  let worst = Infinity;
  const chunk = 8192;
  for (let i = 0; i < domain.size; i++) {
    const v = model.evaluate(domain.compositionAt(i), domain.temperatureAt(i));
    field[i] = v;
    if (v > best) best = v;
    if (v < worst) worst = v;
    if (options.onProgress && i % chunk === chunk - 1) {
      if (options.onProgress(i + 1, domain.size) === false) throw new Error("reference aborted");
    }
  }
  const argmax: number[] = [];
  for (let i = 0; i < domain.size; i++) if (field[i]! >= best - tol) argmax.push(i);
  return { best, worst, argmax, field, elapsedMs: performance.now() - t0 };
}

/** Basin analysis: number of lattice points within `delta` of f*, grouped into connected regions. */
export function basinSummary(domain: SearchDomain, field: Float64Array, threshold: number) {
  const inSet = new Uint8Array(domain.size);
  for (let i = 0; i < domain.size; i++) if (field[i]! >= threshold) inSet[i] = 1;
  const seen = new Uint8Array(domain.size);
  const regions: { size: number; peak: number; peakIndex: number }[] = [];
  for (let s = 0; s < domain.size; s++) {
    if (!inSet[s] || seen[s]) continue;
    const stack = [s];
    seen[s] = 1;
    let size = 0;
    let peak = -Infinity;
    let peakIndex = s;
    while (stack.length) {
      const i = stack.pop()!;
      size++;
      if (field[i]! > peak) {
        peak = field[i]!;
        peakIndex = i;
      }
      for (const nb of domain.neighbors(domain.pointAt(i))) {
        const j = domain.indexOf(nb);
        if (inSet[j] && !seen[j]) {
          seen[j] = 1;
          stack.push(j);
        }
      }
    }
    regions.push({ size, peak, peakIndex });
  }
  return regions.sort((a, b) => b.peak - a.peak);
}
