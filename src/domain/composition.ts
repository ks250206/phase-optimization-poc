/** Element order is always [Li, P, Ge, S]. */
export const ELEMENTS = ["Li", "P", "Ge", "S"] as const;
export type Element = (typeof ELEMENTS)[number];
export const NUM_ELEMENTS = 4;

/** Atomic fractions [xLi, xP, xGe, xS], x_i >= 0, sum = 1. */
export type Composition = readonly [number, number, number, number];
/**
 * Integer lattice point k with sum(k) = N; x = k / N. Domains with a
 * temperature axis append the temperature level as a fifth entry.
 */
export type GridPoint = readonly [number, number, number, number, number?];

/** Temperature level of a lattice point (0 when the domain has no temperature axis). */
export const levelOf = (p: GridPoint): number => p[4] ?? 0;

/** Fixed oxidation states used only for the charge-neutral screening section. */
export const OXIDATION_STATES: Composition = [1, 5, 4, -2];

export function gridToComposition(k: GridPoint | readonly number[], n: number): Composition {
  // Only the four composition entries are used (a temperature level may follow).
  return [k[0]! / n, k[1]! / n, k[2]! / n, k[3]! / n];
}

/**
 * Canonical integer key for a grid point at resolution N (N <= 65535).
 * key = ((kLi * (N+1) + kP) * (N+1) + kGe); kS is implied by the sum.
 */
export function gridKey(k: GridPoint, n: number): number {
  const m = n + 1;
  return (k[0] * m + k[1]) * m + k[2];
}

export function keyToGrid(key: number, n: number): GridPoint {
  const m = n + 1;
  const kGe = key % m;
  const r = (key - kGe) / m;
  const kP = r % m;
  const kLi = (r - kP) / m;
  return [kLi, kP, kGe, n - kLi - kP - kGe];
}

export function isOnSimplexGrid(k: readonly number[], n: number): boolean {
  if (k.length !== 4) return false;
  let s = 0;
  for (const v of k) {
    if (!Number.isInteger(v) || v < 0) return false;
    s += v;
  }
  return s === n;
}

/** Number of points of the N-lattice on the 3-simplex: C(N+3, 3). */
export function simplexGridCount(n: number): number {
  return ((n + 1) * (n + 2) * (n + 3)) / 6;
}

/** Enumerate all lattice points in canonical key order into a compact buffer. */
export function enumerateSimplexGrid(n: number): Uint16Array {
  const count = simplexGridCount(n);
  const out = new Uint16Array(count * 4);
  let p = 0;
  for (let a = 0; a <= n; a++) {
    for (let b = 0; b <= n - a; b++) {
      for (let c = 0; c <= n - a - b; c++) {
        out[p++] = a;
        out[p++] = b;
        out[p++] = c;
        out[p++] = n - a - b - c;
      }
    }
  }
  return out;
}

/** Charge (with fixed oxidation states) of integer counts. */
export function charge(k: GridPoint | readonly number[]): number {
  return k[0]! * 1 + k[1]! * 5 + k[2]! * 4 - k[3]! * 2;
}

export function isChargeNeutral(k: GridPoint | readonly number[]): boolean {
  return charge(k) === 0;
}

/** Parse a simple formula like "Li10GeP2S12" into element counts. */
export function parseFormula(formula: string): [number, number, number, number] {
  const counts: [number, number, number, number] = [0, 0, 0, 0];
  const re = /(Li|Ge|P|S)(\d*(?:\.\d+)?)/g;
  let consumed = 0;
  for (const m of formula.matchAll(re)) {
    const idx = ELEMENTS.indexOf(m[1] as Element);
    counts[idx] += m[2] ? Number(m[2]) : 1;
    consumed += m[0].length;
  }
  if (consumed !== formula.length) throw new Error(`Cannot parse formula ${formula}`);
  return counts;
}

export function normalize(counts: readonly number[]): Composition {
  const s = counts[0]! + counts[1]! + counts[2]! + counts[3]!;
  if (!(s > 0)) throw new Error("normalize: zero total");
  return [counts[0]! / s, counts[1]! / s, counts[2]! / s, counts[3]! / s];
}

/** Regular tetrahedron vertices used for 3D display. */
export const TETRA_VERTICES: readonly (readonly [number, number, number])[] = [
  [0, 0, 0],
  [1, 0, 0],
  [0.5, Math.sqrt(3) / 2, 0],
  [0.5, Math.sqrt(3) / 6, Math.sqrt(2 / 3)],
];

export function toCartesian(x: readonly number[]): [number, number, number] {
  let px = 0;
  let py = 0;
  let pz = 0;
  for (let i = 0; i < 4; i++) {
    const v = TETRA_VERTICES[i]!;
    px += x[i]! * v[0];
    py += x[i]! * v[1];
    pz += x[i]! * v[2];
  }
  return [px, py, pz];
}

/** Inverse of toCartesian via barycentric coordinates. */
export function fromCartesian(p: readonly [number, number, number]): Composition {
  // Solve [v1-v0, v2-v0, v3-v0] * (x1,x2,x3) = p - v0 ; v0 = origin.
  const v1 = TETRA_VERTICES[1]!;
  const v2 = TETRA_VERTICES[2]!;
  const v3 = TETRA_VERTICES[3]!;
  // Upper-triangular-ish structure: z only from v3, y from v2,v3, x from all.
  const x3 = p[2] / v3[2];
  const x2 = (p[1] - x3 * v3[1]) / v2[1];
  const x1 = (p[0] - x2 * v2[0] - x3 * v3[0]) / v1[0];
  return [1 - x1 - x2 - x3, x1, x2, x3];
}

export function formatComposition(x: readonly number[], digits = 3): string {
  return ELEMENTS.map((e, i) => `${e}${x[i]!.toFixed(digits)}`).join(" ");
}
