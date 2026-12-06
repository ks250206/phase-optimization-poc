import type { Composition } from "../domain/composition";
import { locateFacet, type LowerHull } from "./hull";

export interface PhaseFraction {
  readonly index: number;
  readonly id: string;
  /** Atomic (mole-of-atoms) fraction lambda_j. */
  readonly atomic: number;
  /** Volume fraction phi_j = lambda_j v_j / sum(lambda v). */
  readonly volume: number;
}

export interface Equilibrium {
  /** G_eq(x) in eV/atom. */
  readonly gibbs: number;
  readonly facet: number;
  /** Active phases (lambda > eps), ascending phase index. */
  readonly fractions: readonly PhaseFraction[];
  /** Supporting-plane slope mu (eV/atom), relative to the elemental references. */
  readonly chemicalPotential: Composition;
  /** max |sum lambda_j c_j - x| (mass-balance residual). */
  readonly residual: number;
  /** |sum lambda_j g_j - mu·x| (primal–dual gap). */
  readonly dualityGap: number;
}

export type Result<T, E = string> =
  | { readonly ok: true; readonly value: T }
  | { readonly ok: false; readonly error: E };

export function solveEquilibrium(hull: LowerHull, x: Composition): Result<Equilibrium> {
  const eps = hull.tolerances.composition;
  let s = 0;
  for (let e = 0; e < 4; e++) {
    if (!(x[e]! >= -eps))
      return { ok: false, error: `Composition has negative fraction: ${x.join(", ")}` };
    s += x[e]!;
  }
  if (Math.abs(s - 1) > 1e-9)
    return { ok: false, error: `Composition does not sum to 1 (sum=${s})` };
  const lambda = new Float64Array(4);
  const fi = locateFacet(hull, x, lambda);
  if (fi < 0)
    return {
      ok: false,
      error: "Composition is outside every lower facet (diagnostic: hull coverage).",
    };
  const f = hull.facets[fi]!;
  const phases = hull.phases;
  let primal = 0;
  let vsum = 0;
  const res = [0, 0, 0, 0];
  for (let k = 0; k < 4; k++) {
    const ph = phases[f.phases[k]!]!;
    primal += lambda[k]! * ph.g;
    vsum += lambda[k]! * ph.volume;
    for (let e = 0; e < 4; e++) res[e]! += lambda[k]! * ph.composition[e]!;
  }
  const residual = Math.max(...res.map((r, e) => Math.abs(r - x[e]!)));
  const mu = f.mu;
  const gibbs = mu[0]! * x[0] + mu[1]! * x[1] + mu[2]! * x[2] + mu[3]! * x[3];
  const fractions: PhaseFraction[] = [];
  for (let k = 0; k < 4; k++) {
    if (lambda[k]! <= eps) continue;
    const ph = phases[f.phases[k]!]!;
    fractions.push({
      index: f.phases[k]!,
      id: ph.id,
      atomic: lambda[k]!,
      volume: (lambda[k]! * ph.volume) / vsum,
    });
  }
  fractions.sort((p, q) => p.index - q.index);
  return {
    ok: true,
    value: {
      gibbs,
      facet: fi,
      fractions,
      chemicalPotential: [mu[0]!, mu[1]!, mu[2]!, mu[3]!],
      residual,
      dualityGap: Math.abs(primal - gibbs),
    },
  };
}
