import {
  fromCartesian,
  normalize,
  parseFormula,
  TETRA_VERTICES,
  toCartesian,
  type Composition,
} from "../domain/composition";
import type { LowerHull } from "../thermodynamics/hull";

export const TETRA_CENTROID: [number, number, number] = [
  0.5,
  Math.sqrt(3) / 6,
  Math.sqrt(2 / 3) / 4,
];

/** Unique phase pairs (tie-lines) across all lower facets, excluding tetrahedron edges. */
export function tieLines(hull: LowerHull): [number, number][] {
  const elemental = new Set(
    hull.phases
      .map((p, i) => (p.counts.filter((c) => c > 0).length === 1 ? i : -1))
      .filter((i) => i >= 0),
  );
  const seen = new Set<string>();
  const out: [number, number][] = [];
  for (const f of hull.facets) {
    for (let a = 0; a < 4; a++) {
      for (let b = a + 1; b < 4; b++) {
        const i = f.phases[a]!;
        const j = f.phases[b]!;
        if (elemental.has(i) && elemental.has(j)) continue;
        const key = `${Math.min(i, j)}-${Math.max(i, j)}`;
        if (seen.has(key)) continue;
        seen.add(key);
        out.push([Math.min(i, j), Math.max(i, j)]);
      }
    }
  }
  return out;
}

/** Affine map x_e(p) = g·p + h for the barycentric coordinate of element e. */
export function barycentricGradient(e: number): { g: [number, number, number]; h: number } {
  const h = fromCartesian([0, 0, 0])[e]!;
  const g: [number, number, number] = [
    fromCartesian([1, 0, 0])[e]! - h,
    fromCartesian([0, 1, 0])[e]! - h,
    fromCartesian([0, 0, 1])[e]! - h,
  ];
  return { g, h };
}

export const NEUTRAL_TRIANGLE: Composition[] = [
  normalize(parseFormula("Li2S")),
  normalize(parseFormula("P2S5")),
  normalize(parseFormula("GeS2")),
];

export const TETRA_EDGES: [number, number][] = [
  [0, 1],
  [0, 2],
  [0, 3],
  [1, 2],
  [1, 3],
  [2, 3],
];

export { TETRA_VERTICES, toCartesian };
