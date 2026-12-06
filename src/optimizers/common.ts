import type { GridPoint } from "../domain/composition";
import { projectToSimplex, type SearchDomain } from "../domain/searchDomain";
import type { Observation } from "./types";

/**
 * Values the optimizer has already observed, keyed by lattice index. Only
 * enabled for noise-free scenarios: there a repeated proposal would return the
 * same value, so continuous/population methods reuse it instead of spending
 * budget on a duplicate measurement. Failed evaluations are remembered as
 * -Infinity. Disabled (always empty) for noisy scenarios.
 */
export class KnownValues {
  private readonly map = new Map<number, number>();
  private readonly domain: SearchDomain;
  readonly enabled: boolean;
  constructor(domain: SearchDomain, enabled: boolean) {
    this.domain = domain;
    this.enabled = enabled;
  }
  get(point: GridPoint): number | undefined {
    return this.enabled ? this.map.get(this.domain.indexOf(point)) : undefined;
  }
  add(o: Observation): void {
    if (!this.enabled) return;
    this.map.set(this.domain.indexOf(o.point), o.failed || o.value === null ? -Infinity : o.value);
  }
}

export const valueOf = (o: Observation): number =>
  o.failed || o.value === null ? -Infinity : o.value;

/** Composition fractions of a lattice point. */
export function compositionOf(domain: SearchDomain, p: GridPoint): number[] {
  const n = domain.resolution;
  return [p[0] / n, p[1] / n, p[2] / n, p[3] / n];
}

/**
 * Independent coordinates of a lattice point: the first `dim` barycentric
 * weights w.r.t. the domain simplex (the last weight is 1 - sum).
 */
export function coordsOf(domain: SearchDomain, p: GridPoint): number[] {
  return domain.toWeights(compositionOf(domain, p)).slice(0, domain.dim);
}

export function weightsFromCoords(z: readonly number[]): number[] {
  let s = 0;
  for (const v of z) s += v;
  return [...z, 1 - s];
}

/** Euclidean projection of independent coordinates onto the domain simplex. */
export function projectCoords(z: readonly number[]): number[] {
  return projectToSimplex(weightsFromCoords(z)).slice(0, z.length);
}

/** Repair independent coordinates to a feasible lattice point. */
export function pointFromCoords(domain: SearchDomain, z: readonly number[]): GridPoint {
  return domain.repairWeights(weightsFromCoords(z));
}

/** Symmetric eigendecomposition (cyclic Jacobi) of a small d×d row-major matrix. */
export function symmetricEigen(
  a: readonly number[],
  d: number,
): { values: number[]; vectors: number[] } {
  const m = [...a];
  const v: number[] = Array.from({ length: d * d }, (_, i) => (i % (d + 1) === 0 ? 1 : 0));
  for (let sweep = 0; sweep < 50; sweep++) {
    let off = 0;
    for (let p = 0; p < d; p++) for (let q = p + 1; q < d; q++) off += m[p * d + q]! ** 2;
    if (off < 1e-30) break;
    for (let p = 0; p < d; p++) {
      for (let q = p + 1; q < d; q++) {
        const apq = m[p * d + q]!;
        if (Math.abs(apq) < 1e-300) continue;
        const theta = (m[q * d + q]! - m[p * d + p]!) / (2 * apq);
        const t = Math.sign(theta || 1) / (Math.abs(theta) + Math.sqrt(theta * theta + 1));
        const c = 1 / Math.sqrt(t * t + 1);
        const s = t * c;
        for (let k = 0; k < d; k++) {
          const akp = m[k * d + p]!;
          const akq = m[k * d + q]!;
          m[k * d + p] = c * akp - s * akq;
          m[k * d + q] = s * akp + c * akq;
        }
        for (let k = 0; k < d; k++) {
          const apk = m[p * d + k]!;
          const aqk = m[q * d + k]!;
          m[p * d + k] = c * apk - s * aqk;
          m[q * d + k] = s * apk + c * aqk;
        }
        for (let k = 0; k < d; k++) {
          const vkp = v[k * d + p]!;
          const vkq = v[k * d + q]!;
          v[k * d + p] = c * vkp - s * vkq;
          v[k * d + q] = s * vkp + c * vkq;
        }
      }
    }
  }
  return { values: Array.from({ length: d }, (_, i) => m[i * d + i]!), vectors: v };
}
