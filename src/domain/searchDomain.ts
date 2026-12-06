import {
  enumerateSimplexGrid,
  gridKey,
  isChargeNeutral,
  normalize,
  parseFormula,
  type Composition,
  type GridPoint,
} from "./composition";
import type { Rng } from "./rng";

export type DomainKind = "full" | "charge-neutral";

export interface ElementBounds {
  /** Lower bounds on atomic fractions [Li, P, Ge, S]. */
  readonly min: Composition;
  /** Upper bounds on atomic fractions [Li, P, Ge, S]. */
  readonly max: Composition;
}

export interface DomainSpec {
  readonly kind: DomainKind;
  readonly resolution: number;
  /** Optional region of interest (element fraction bounds). */
  readonly bounds?: ElementBounds | null;
}

export const NO_BOUNDS: ElementBounds = { min: [0, 0, 0, 0], max: [1, 1, 1, 1] };

export interface RepairStats {
  projections: number;
  roundings: number;
  nearestSearches: number;
  selfLoops: number;
}

/**
 * The search domain is everything an optimizer may know: the finite feasible
 * lattice, how to sample it, repair continuous proposals and make symmetric
 * integer moves. It never has access to phases, properties or the oracle.
 */
export interface SearchDomain {
  readonly spec: DomainSpec;
  readonly resolution: number;
  /** Intrinsic dimension of the generating simplex (3 for full, 2 for neutral). */
  readonly dim: number;
  /** Vertices of the generating simplex in composition space (dim + 1 of them). */
  readonly vertices: readonly Composition[];
  /** Number of feasible lattice points. */
  readonly size: number;
  /** Symmetric unit move set (d and -d both present). */
  readonly moves: readonly GridPoint[];
  readonly stats: RepairStats;
  isValid(point: readonly number[]): boolean;
  indexOf(point: readonly number[]): number;
  pointAt(index: number): GridPoint;
  /** Composition (fractions) of the feasible point with the given index. */
  compositionAt(index: number): Composition;
  sample(rng: Rng): GridPoint;
  /** Repair an arbitrary composition vector to a feasible lattice point. */
  repair(x: readonly number[]): GridPoint;
  /** Barycentric weights (length dim+1) of a composition w.r.t. the vertices. */
  toWeights(x: readonly number[]): number[];
  fromWeights(w: readonly number[]): Composition;
  /** Project weights onto the probability simplex, map to composition and repair. */
  repairWeights(w: readonly number[]): GridPoint;
  /**
   * Symmetric random neighbour: uniformly chosen move d from `moves`, scaled by
   * a uniformly chosen step in 1..maxStep. Returns null for an infeasible move
   * (the caller treats it as a self-loop; nothing is sent to the oracle).
   */
  neighbor(point: GridPoint, rng: Rng, maxStep?: number): GridPoint | null;
  /** All distinct feasible neighbours reachable with one unit move. */
  neighbors(point: GridPoint): GridPoint[];
}

const VERTICES_FULL: Composition[] = [
  [1, 0, 0, 0],
  [0, 1, 0, 0],
  [0, 0, 1, 0],
  [0, 0, 0, 1],
];

const VERTICES_NEUTRAL: Composition[] = [
  normalize(parseFormula("Li2S")),
  normalize(parseFormula("P2S5")),
  normalize(parseFormula("GeS2")),
];

/** 12 single-atom transfers between element pairs. */
function fullMoves(): GridPoint[] {
  const out: GridPoint[] = [];
  for (let i = 0; i < 4; i++) {
    for (let j = 0; j < 4; j++) {
      if (i === j) continue;
      const d = [0, 0, 0, 0];
      d[i] = -1;
      d[j] = 1;
      out.push(d as unknown as GridPoint);
    }
  }
  return out;
}

/**
 * Integer basis of {d in Z^4 : sum d = 0, charge(d) = 0}:
 * d1 = (-2, 0, 1, 1), d2 = (-7, 3, 0, 4). Move set: ±d1, ±d2, ±(d1+d2), ±(d1-d2).
 */
function neutralMoves(): GridPoint[] {
  const d1 = [-2, 0, 1, 1];
  const d2 = [-7, 3, 0, 4];
  const out: GridPoint[] = [];
  for (const [a, b] of [
    [1, 0],
    [-1, 0],
    [0, 1],
    [0, -1],
    [1, 1],
    [-1, -1],
    [1, -1],
    [-1, 1],
  ] as const) {
    out.push([0, 1, 2, 3].map((i) => a * d1[i]! + b * d2[i]!) as unknown as GridPoint);
  }
  return out;
}

/** Euclidean projection onto the probability simplex (Duchi et al. 2008). */
export function projectToSimplex(v: readonly number[]): number[] {
  const n = v.length;
  const u = [...v].sort((a, b) => b - a);
  let css = 0;
  let theta = 0;
  for (let i = 0; i < n; i++) {
    css += u[i]!;
    const t = (css - 1) / (i + 1);
    if (u[i]! - t > 0) theta = t;
  }
  return v.map((x) => Math.max(0, x - theta));
}

/** Largest-remainder rounding of fractions to integers summing to n (tie: lower index first). */
export function largestRemainderRound(x: readonly number[], n: number): number[] {
  const target = x.map((v) => v * n);
  const base = target.map((v) => Math.floor(v + 1e-12));
  let rest = n - base.reduce((a, b) => a + b, 0);
  const order = target
    .map((v, i) => ({ i, r: v - base[i]! }))
    .sort((a, b) => b.r - a.r || a.i - b.i);
  let p = 0;
  while (rest > 0) {
    base[order[p % order.length]!.i]! += 1;
    rest--;
    p++;
  }
  while (rest < 0) {
    // Only possible with floating error; remove from the largest entries.
    const idx = base.indexOf(Math.max(...base));
    base[idx]! -= 1;
    rest++;
  }
  return base;
}

function solveSmall(a: number[][], b: number[]): number[] {
  const n = b.length;
  const m = a.map((row, i) => [...row, b[i]!]);
  for (let c = 0; c < n; c++) {
    let piv = c;
    for (let r = c + 1; r < n; r++) if (Math.abs(m[r]![c]!) > Math.abs(m[piv]![c]!)) piv = r;
    [m[c], m[piv]] = [m[piv]!, m[c]!];
    const d = m[c]![c]!;
    if (Math.abs(d) < 1e-300) throw new Error("singular system");
    for (let r = 0; r < n; r++) {
      if (r === c) continue;
      const f = m[r]![c]! / d;
      for (let k = c; k <= n; k++) m[r]![k]! -= f * m[c]![k]!;
    }
  }
  return m.map((row, i) => row[n]! / row[i]!);
}

export function createSearchDomain(spec: DomainSpec): SearchDomain {
  const n = spec.resolution;
  if (!Number.isInteger(n) || n < 2 || n > 1000) throw new Error(`Unsupported resolution ${n}`);
  const bounds = spec.bounds ?? NO_BOUNDS;
  const neutral = spec.kind === "charge-neutral";
  const vertices = neutral ? VERTICES_NEUTRAL : VERTICES_FULL;
  const moves = neutral ? neutralMoves() : fullMoves();
  const tol = 1e-12;

  const inBounds = (k: readonly number[]): boolean => {
    for (let i = 0; i < 4; i++) {
      const x = k[i]! / n;
      if (x < bounds.min[i]! - tol || x > bounds.max[i]! + tol) return false;
    }
    return true;
  };

  // Candidate lattice points in canonical key order.
  const keepPts: number[] = [];
  if (neutral) {
    // 3 kLi + 7 kP + 6 kGe = 2N  (charge neutrality with fixed oxidation states)
    for (let a = 0; a <= n; a++) {
      for (let b = 0; a + b <= n; b++) {
        const r = 2 * n - 3 * a - 7 * b;
        if (r < 0) break;
        if (r % 6 !== 0) continue;
        const c = r / 6;
        const d = n - a - b - c;
        if (d < 0) continue;
        const k = [a, b, c, d];
        if (!isChargeNeutral(k) || !inBounds(k)) continue;
        keepPts.push(a, b, c, d);
      }
    }
  } else {
    if (n > 200) throw new Error("Full-tetrahedron domain supports N <= 200.");
    const all = enumerateSimplexGrid(n);
    for (let p = 0; p < all.length; p += 4) {
      const k = [all[p]!, all[p + 1]!, all[p + 2]!, all[p + 3]!];
      if (!inBounds(k)) continue;
      keepPts.push(k[0]!, k[1]!, k[2]!, k[3]!);
    }
  }
  if (keepPts.length === 0) {
    throw new Error("Feasible set is empty for the selected domain and bounds.");
  }
  const size = keepPts.length / 4;
  const points = new Uint16Array(keepPts);
  const fractions = new Float64Array(size * 4);
  for (let i = 0; i < size * 4; i++) fractions[i] = points[i]! / n;

  const m = n + 1;
  const useArray = m * m * m <= 1 << 23;
  const lookupArr = useArray ? new Int32Array(m * m * m).fill(-1) : null;
  const lookupMap = useArray ? null : new Map<number, number>();
  for (let i = 0; i < size; i++) {
    const key = gridKey(
      [points[4 * i]!, points[4 * i + 1]!, points[4 * i + 2]!, points[4 * i + 3]!],
      n,
    );
    if (lookupArr) lookupArr[key] = i;
    else lookupMap!.set(key, i);
  }

  const stats: RepairStats = { projections: 0, roundings: 0, nearestSearches: 0, selfLoops: 0 };

  const indexOf = (k: readonly number[]): number => {
    if (k.length !== 4) return -1;
    let s = 0;
    for (let e = 0; e < 4; e++) {
      const v = k[e]!;
      if (!Number.isInteger(v) || v < 0 || v > n) return -1;
      s += v;
    }
    if (s !== n) return -1;
    const key = gridKey(k as GridPoint, n);
    return lookupArr ? lookupArr[key]! : (lookupMap!.get(key) ?? -1);
  };

  const pointAt = (i: number): GridPoint => [
    points[4 * i]!,
    points[4 * i + 1]!,
    points[4 * i + 2]!,
    points[4 * i + 3]!,
  ];

  const nearestValid = (x: readonly number[]): GridPoint => {
    stats.nearestSearches++;
    let best = -1;
    let bestD = Infinity;
    for (let i = 0; i < size; i++) {
      const d0 = fractions[4 * i]! - x[0]!;
      const d1 = fractions[4 * i + 1]! - x[1]!;
      const d2 = fractions[4 * i + 2]! - x[2]!;
      const d3 = fractions[4 * i + 3]! - x[3]!;
      const d = d0 * d0 + d1 * d1 + d2 * d2 + d3 * d3;
      // Points are stored in canonical key order, so strict < keeps the lowest key on ties.
      if (d < bestD - 1e-15) {
        bestD = d;
        best = i;
      }
    }
    return pointAt(best);
  };

  const repair = (x: readonly number[]): GridPoint => {
    let v = [...x];
    const s = v.reduce((a, b) => a + b, 0);
    const onSimplex = v.every((a) => a >= 0) && Math.abs(s - 1) < 1e-12;
    if (!onSimplex) {
      stats.projections++;
      v = projectToSimplex(v);
    }
    stats.roundings++;
    const k = largestRemainderRound(v, n);
    if (indexOf(k) >= 0) return k as unknown as GridPoint;
    return nearestValid(v);
  };

  // Weights <-> composition. V is 4 x m with columns = vertices.
  const mv = vertices.length;
  const vtv: number[][] = [];
  for (let a = 0; a < mv; a++) {
    vtv.push([]);
    for (let b = 0; b < mv; b++) {
      let s = 0;
      for (let e = 0; e < 4; e++) s += vertices[a]![e]! * vertices[b]![e]!;
      vtv[a]!.push(s);
    }
  }
  const toWeights = (x: readonly number[]): number[] => {
    const rhs = vertices.map((v) => v[0] * x[0]! + v[1] * x[1]! + v[2] * x[2]! + v[3] * x[3]!);
    return solveSmall(vtv, rhs);
  };
  const fromWeights = (w: readonly number[]): Composition => {
    const x = [0, 0, 0, 0];
    for (let a = 0; a < mv; a++) for (let e = 0; e < 4; e++) x[e]! += w[a]! * vertices[a]![e]!;
    return x as unknown as Composition;
  };
  const repairWeights = (w: readonly number[]): GridPoint => {
    const s = w.reduce((a, b) => a + b, 0);
    let ww = [...w];
    if (!(ww.every((a) => a >= 0) && Math.abs(s - 1) < 1e-12)) {
      stats.projections++;
      ww = projectToSimplex(ww);
    }
    return repair(fromWeights(ww));
  };

  const neighbor = (point: GridPoint, rng: Rng, maxStep = 1): GridPoint | null => {
    const d = moves[rng.int(moves.length)]!;
    const step = maxStep > 1 ? 1 + rng.int(maxStep) : 1;
    const k = [
      point[0] + step * d[0],
      point[1] + step * d[1],
      point[2] + step * d[2],
      point[3] + step * d[3],
    ];
    if (indexOf(k) < 0) {
      stats.selfLoops++;
      return null;
    }
    return k as unknown as GridPoint;
  };

  const neighbors = (point: GridPoint): GridPoint[] => {
    const out: GridPoint[] = [];
    for (const d of moves) {
      const k = [point[0] + d[0], point[1] + d[1], point[2] + d[2], point[3] + d[3]];
      if (indexOf(k) >= 0) out.push(k as unknown as GridPoint);
    }
    return out;
  };

  return {
    spec,
    resolution: n,
    dim: mv - 1,
    vertices,
    size,
    moves,
    stats,
    isValid: (k) => indexOf(k) >= 0,
    indexOf,
    pointAt,
    compositionAt: (i) => [
      fractions[4 * i]!,
      fractions[4 * i + 1]!,
      fractions[4 * i + 2]!,
      fractions[4 * i + 3]!,
    ],
    sample: (rng) => pointAt(rng.int(size)),
    repair,
    toWeights,
    fromWeights,
    repairWeights,
    neighbor,
    neighbors,
  };
}

/** Number of connected components of the feasible set under the unit move graph. */
export function connectedComponents(domain: SearchDomain): number {
  const seen = new Uint8Array(domain.size);
  let components = 0;
  const stack: number[] = [];
  for (let s = 0; s < domain.size; s++) {
    if (seen[s]) continue;
    components++;
    seen[s] = 1;
    stack.push(s);
    while (stack.length) {
      const i = stack.pop()!;
      for (const nb of domain.neighbors(domain.pointAt(i))) {
        const j = domain.indexOf(nb);
        if (!seen[j]) {
          seen[j] = 1;
          stack.push(j);
        }
      }
    }
  }
  return components;
}
