import type { Composition } from "../domain/composition";
import { condInf, invert4, mulVec4, mulVec4T, type Mat4 } from "./matrix";
import type { Phase } from "./phase";

export interface Tolerances {
  /** Composition tolerance (atomic fraction). */
  readonly composition: number;
  /** Energy tolerance (eV/atom). */
  readonly energy: number;
  /** Maximum condition number for a facet matrix. */
  readonly maxCondition: number;
}

export const DEFAULT_TOLERANCES: Tolerances = {
  composition: 1e-9,
  energy: 1e-9,
  maxCondition: 1e10,
};

/** A lower facet of the 4D (composition, g) convex hull: a 4-phase coexistence simplex. */
export interface Facet {
  readonly index: number;
  /** Indices into the phase list, ascending (canonical). */
  readonly phases: readonly [number, number, number, number];
  /** A^-1 where A = [c_a c_b c_c c_d] (rows = elements). Row-major. */
  readonly inverse: Mat4;
  /** Supporting plane slope (chemical potential vector, eV/atom per element fraction). */
  readonly mu: Float64Array;
  /** Composition AABB for fast rejection. */
  readonly min: Float64Array;
  readonly max: Float64Array;
  /** 3D volume in composition space (simplex total = 1/6). */
  readonly volume: number;
}

export type HullDiagnostic =
  | {
      readonly kind: "degenerate-facet";
      readonly phases: readonly string[];
      readonly message: string;
    }
  | { readonly kind: "duplicate-composition"; readonly kept: string; readonly dropped: string }
  | { readonly kind: "coverage"; readonly message: string };

export interface LowerHull {
  readonly phases: readonly Phase[];
  readonly facets: readonly Facet[];
  /** Indices of phases appearing on at least one lower facet. */
  readonly stable: readonly number[];
  /** Energy above hull for each phase (eV/atom); 0 for stable phases. */
  readonly eHull: Float64Array;
  readonly degenerate: boolean;
  readonly diagnostics: readonly HullDiagnostic[];
  readonly tolerances: Tolerances;
  /** Sum of facet volumes / simplex volume (1 for full coverage). */
  readonly coverage: number;
}

function tetraVolume(cs: readonly Composition[]): number {
  const [a, b, c, d] = cs as [Composition, Composition, Composition, Composition];
  const u = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
  const v = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
  const w = [d[0] - a[0], d[1] - a[1], d[2] - a[2]];
  const det =
    u[0]! * (v[1]! * w[2]! - v[2]! * w[1]!) -
    u[1]! * (v[0]! * w[2]! - v[2]! * w[0]!) +
    u[2]! * (v[0]! * w[1]! - v[1]! * w[0]!);
  return Math.abs(det) / 6;
}

/**
 * Exact lower convex hull by enumerating all 4-phase combinations (C(n,4)).
 * A combination is a lower facet iff the supporting plane through its four
 * (c, g) points lies on or below every phase: g_k - mu·c_k >= -eps.
 */
export function computeLowerHull(
  phases: readonly Phase[],
  tolerances: Tolerances = DEFAULT_TOLERANCES,
): LowerHull {
  const n = phases.length;
  const diagnostics: HullDiagnostic[] = [];

  // Duplicate compositions: only the lowest-energy phase is a hull candidate.
  const candidate = new Array<boolean>(n).fill(true);
  for (let i = 0; i < n; i++) {
    for (let j = i + 1; j < n; j++) {
      const ci = phases[i]!.composition;
      const cj = phases[j]!.composition;
      let same = true;
      for (let e = 0; e < 4; e++)
        if (Math.abs(ci[e]! - cj[e]!) > tolerances.composition) same = false;
      if (!same) continue;
      const [keep, drop] = phases[i]!.g <= phases[j]!.g ? [i, j] : [j, i];
      candidate[drop] = false;
      diagnostics.push({
        kind: "duplicate-composition",
        kept: phases[keep]!.id,
        dropped: phases[drop]!.id,
      });
    }
  }
  const idx = phases.map((_, i) => i).filter((i) => candidate[i]);
  const facets: Facet[] = [];
  let degenerate = false;
  const a = new Float64Array(16);
  const gv = new Float64Array(4);

  for (let p = 0; p < idx.length; p++) {
    for (let q = p + 1; q < idx.length; q++) {
      for (let r = q + 1; r < idx.length; r++) {
        for (let s = r + 1; s < idx.length; s++) {
          const quad = [idx[p]!, idx[q]!, idx[r]!, idx[s]!] as const;
          for (let c = 0; c < 4; c++) {
            const ph = phases[quad[c]]!;
            for (let e = 0; e < 4; e++) a[e * 4 + c] = ph.composition[e]!;
            gv[c] = ph.g;
          }
          const inv = invert4(a);
          if (!inv) continue;
          if (condInf(a, inv) > tolerances.maxCondition) continue;
          // A^T mu = g  =>  mu = (A^-1)^T g
          const mu = mulVec4T(inv, gv);
          let supported = true;
          const coplanar: number[] = [];
          for (const k of idx) {
            if (k === quad[0] || k === quad[1] || k === quad[2] || k === quad[3]) continue;
            const c = phases[k]!.composition;
            const gap =
              phases[k]!.g - (mu[0]! * c[0] + mu[1]! * c[1] + mu[2]! * c[2] + mu[3]! * c[3]);
            if (gap < -tolerances.energy) {
              supported = false;
              break;
            }
            if (gap <= tolerances.energy) {
              // On the plane: only degenerate if it lies inside/on the facet simplex.
              const lam = mulVec4(inv, c);
              if (Math.min(lam[0]!, lam[1]!, lam[2]!, lam[3]!) >= -tolerances.composition)
                coplanar.push(k);
            }
          }
          if (!supported) continue;
          if (coplanar.length > 0) {
            degenerate = true;
            diagnostics.push({
              kind: "degenerate-facet",
              phases: [...quad, ...coplanar].map((k) => phases[k]!.id),
              message:
                "Five or more phases share a lower facet (non-simplicial). Fixture rejected for MVP.",
            });
          }
          const min = new Float64Array(4).fill(Infinity);
          const max = new Float64Array(4).fill(-Infinity);
          for (const k of quad) {
            for (let e = 0; e < 4; e++) {
              min[e] = Math.min(min[e]!, phases[k]!.composition[e]!);
              max[e] = Math.max(max[e]!, phases[k]!.composition[e]!);
            }
          }
          facets.push({
            index: facets.length,
            phases: quad,
            inverse: inv,
            mu,
            min,
            max,
            volume: tetraVolume(quad.map((k) => phases[k]!.composition)),
          });
        }
      }
    }
  }

  const totalVolume = facets.reduce((acc, f) => acc + f.volume, 0);
  const coverage = totalVolume / (1 / 6);
  if (Math.abs(coverage - 1) > 1e-8) {
    diagnostics.push({
      kind: "coverage",
      message: `Lower facets cover ${(coverage * 100).toFixed(6)}% of the composition simplex (expected 100%).`,
    });
  }

  const stableSet = new Set<number>();
  for (const f of facets) for (const k of f.phases) stableSet.add(k);
  const stable = [...stableSet].sort((x, y) => x - y);

  const hull: LowerHull = {
    phases,
    facets,
    stable,
    eHull: new Float64Array(n),
    degenerate,
    diagnostics,
    tolerances,
    coverage,
  };
  const lam = new Float64Array(4);
  for (let k = 0; k < n; k++) {
    const fi = locateFacet(hull, phases[k]!.composition, lam);
    if (fi < 0) {
      hull.eHull[k] = NaN;
      continue;
    }
    const mu = facets[fi]!.mu;
    const c = phases[k]!.composition;
    const geq = mu[0]! * c[0] + mu[1]! * c[1] + mu[2]! * c[2] + mu[3]! * c[3];
    const e = phases[k]!.g - geq;
    hull.eHull[k] = e <= tolerances.energy ? 0 : e;
  }
  return hull;
}

/**
 * Find the first (canonical order) lower facet containing x and write the
 * barycentric phase fractions into `lambda`. Returns -1 if none.
 */
export function locateFacet(hull: LowerHull, x: ArrayLike<number>, lambda: Float64Array): number {
  const eps = hull.tolerances.composition;
  const facets = hull.facets;
  for (let i = 0; i < facets.length; i++) {
    const f = facets[i]!;
    if (
      x[0]! < f.min[0]! - eps ||
      x[0]! > f.max[0]! + eps ||
      x[1]! < f.min[1]! - eps ||
      x[1]! > f.max[1]! + eps ||
      x[2]! < f.min[2]! - eps ||
      x[2]! > f.max[2]! + eps ||
      x[3]! < f.min[3]! - eps ||
      x[3]! > f.max[3]! + eps
    ) {
      continue;
    }
    mulVec4(f.inverse, x, lambda);
    if (lambda[0]! >= -eps && lambda[1]! >= -eps && lambda[2]! >= -eps && lambda[3]! >= -eps) {
      // Round tiny negatives within tolerance and renormalise.
      let s = 0;
      for (let k = 0; k < 4; k++) {
        if (lambda[k]! < 0) lambda[k] = 0;
        s += lambda[k]!;
      }
      for (let k = 0; k < 4; k++) lambda[k]! /= s;
      return i;
    }
  }
  return -1;
}
