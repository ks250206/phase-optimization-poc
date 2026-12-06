import { ELEMENTS, type Composition } from "../domain/composition";
import { computeLowerHull, locateFacet, type LowerHull } from "./hull";
import { invert4, mulVec4, type Mat4 } from "./matrix";
import type { Phase } from "./phase";

/**
 * Temperature-dependent synthetic thermodynamics (all values invented).
 *
 * Solids: every line compound keeps its formation energy g at the reference
 * temperature T_REF and gains a synthetic entropy s (meV per atom per K):
 *   G_j(T) = g_j - (T - T_REF) * s_j / 1000          (eV/atom)
 * Elements are the solid reference states (G = 0 at every T).
 *
 * Liquid: one quaternary regular solution
 *   G_L(y, T) = sum_i y_i dHf_i (1 - T / Tm_i) + kB T sum_i y_i ln y_i
 *             + sum_{i<j} Omega_ij y_i y_j
 * whose pure-element ends melt at Tm_i. On quench the liquid becomes a glass
 * whose conductivity proxy is linear in its Li fraction.
 *
 * Equilibrium at (x, T) minimises total Gibbs energy over phase amounts
 * lambda >= 0 with sum_j lambda_j c_j = x: a 4-row linear programme over the
 * solids and a coarse simplex grid of liquid compositions, solved by revised
 * simplex, followed by column generation on the continuous liquid (pricing =
 * Newton minimisation of G_L(y) - mu·y on the simplex), so liquidus and tie
 * lines are not tied to the grid.
 */

/** Reference temperature at which G_j = g_j (fixed-T scenarios are evaluated here). */
export const T_REF = 300;
/** Boltzmann constant (eV/K). */
export const KB = 8.617333262e-5;

export interface GlassModel {
  /** log10 sigma of the quenched glass = a + b * x_Li, clamped to [min, max]. */
  readonly a: number;
  readonly b: number;
  readonly min: number;
  readonly max: number;
  /** Relative atomic volume of the glass. */
  readonly volume: number;
}

export interface LiquidModel {
  /** Synthetic enthalpy of fusion of each pure element (eV/atom), order Li, P, Ge, S. */
  readonly fusion: readonly [number, number, number, number];
  /** Synthetic melting point of each pure element (K). */
  readonly melting: readonly [number, number, number, number];
  /** Binary interaction parameters (eV/atom): Li–P, Li–Ge, Li–S, P–Ge, P–S, Ge–S. */
  readonly omega: readonly [number, number, number, number, number, number];
  /**
   * Ionic bonding of the melt: each unit of cation charge (Li+1, P+5, Ge+4)
   * neutralised by sulfide (S−2) lowers G by eps_i (eV), so the liquid is
   * most stable on the charge-neutral section and metallic or sulfur-rich
   * melts gain nothing. `width` smooths the kink at neutrality.
   */
  readonly ionic: { readonly strength: readonly [number, number, number]; readonly width: number };
  /** Cation–cation interactions inside the sulfide melt: Li–P–S, Li–Ge–S, P–Ge–S (eV/atom). */
  readonly ternary: readonly [number, number, number];
  /** Constant enthalpy added to the whole liquid (eV/atom); see `liquidAboveReference`. */
  readonly offset?: number;
  readonly glass: GlassModel;
}

export const DEFAULT_LIQUID: LiquidModel = {
  fusion: [0.03, 0.06, 0.38, 0.02],
  melting: [455, 860, 1210, 390],
  omega: [0.17, 0.27, 0.22, -0.29, 2.39, 0.21],
  ionic: { strength: [1.18, 0.68, 0.47], width: 0.03 },
  ternary: [-5.55, -5.29, -2.75],
  glass: { a: -7.6, b: 9, min: -10, max: -3.6, volume: 1.2 },
};

const PAIRS: readonly (readonly [number, number])[] = [
  [0, 1],
  [0, 2],
  [0, 3],
  [1, 2],
  [1, 3],
  [2, 3],
];
const CATION_CHARGE = [1, 5, 4, 0];
const ANION_CHARGE = [0, 0, 0, 2];

/** Solid G at temperature T (eV/atom). */
export function solidGibbs(p: Pick<Phase, "g" | "s">, t: number): number {
  return p.g - ((t - T_REF) * (p.s ?? 0)) / 1000;
}

/** Pure-liquid reference G°_i(T) relative to the solid element (eV/atom). */
function liquidRefs(m: LiquidModel, t: number): Float64Array {
  const r = new Float64Array(4);
  for (let i = 0; i < 4; i++) r[i] = m.fusion[i]! * (1 - t / m.melting[i]!);
  return r;
}

/**
 * Liquid Gibbs energy per atom at composition y (any non-negative 4-vector;
 * the formula is used as written, without renormalising) and temperature t:
 *   G_L = sum y_i G°_i(T) + kB T sum y_i ln y_i + sum_{i<j} Omega_ij y_i y_j
 *       + sum_{cation pairs} W_ijS y_i y_j y_S + B(y)
 *   B   = -ebar(y) * softmin(C, A),  C = y_Li + 5 y_P + 4 y_Ge,  A = 2 y_S,
 *   ebar = (sum_i eps_i q_i y_i) / C  (charge-weighted bonding strength).
 * Optionally writes the gradient (4) and Hessian (4×4, row-major) w.r.t. y.
 */
export function liquidEval(
  m: LiquidModel,
  y: ArrayLike<number>,
  t: number,
  grad?: Float64Array,
  hess?: Float64Array,
): number {
  const kt = KB * t;
  let g = m.offset ?? 0;
  if (grad) grad.fill(0);
  if (hess) hess.fill(0);
  for (let i = 0; i < 4; i++) {
    const v = y[i]!;
    const ref = m.fusion[i]! * (1 - t / m.melting[i]!);
    g += v * ref;
    if (v > 0) g += kt * v * Math.log(v);
    if (grad) grad[i]! += ref + (v > 0 ? kt * (Math.log(v) + 1) : -1e3);
    if (hess) hess[i * 5]! += v > 0 ? kt / v : 1e12;
  }
  PAIRS.forEach(([i, j], k) => {
    const w = m.omega[k]!;
    g += w * y[i]! * y[j]!;
    if (grad) {
      grad[i]! += w * y[j]!;
      grad[j]! += w * y[i]!;
    }
    if (hess) {
      hess[i * 4 + j]! += w;
      hess[j * 4 + i]! += w;
    }
  });
  // Cation pairs in the sulfide melt.
  (
    [
      [0, 1],
      [0, 2],
      [1, 2],
    ] as const
  ).forEach(([i, j], k) => {
    const w = m.ternary[k]!;
    const ys = y[3]!;
    g += w * y[i]! * y[j]! * ys;
    if (grad) {
      grad[i]! += w * y[j]! * ys;
      grad[j]! += w * y[i]! * ys;
      grad[3]! += w * y[i]! * y[j]!;
    }
    if (hess) {
      const add = (p: number, q: number, v: number) => {
        hess[p * 4 + q]! += v;
        hess[q * 4 + p]! += v;
      };
      add(i, j, w * ys);
      add(i, 3, w * y[j]!);
      add(j, 3, w * y[i]!);
    }
  });
  // Ionic bonding B = -ebar * softmin(C, A).
  let cc = 0;
  let kk = 0;
  for (let i = 0; i < 3; i++) {
    cc += CATION_CHARGE[i]! * y[i]!;
    kk += m.ionic.strength[i]! * CATION_CHARGE[i]! * y[i]!;
  }
  const aa = ANION_CHARGE[3]! * y[3]!;
  if (cc > 1e-12) {
    const delta = m.ionic.width;
    const diff = cc - aa;
    const r = Math.sqrt(diff * diff + delta * delta);
    const soft = (cc + aa - r) / 2;
    const ebar = kk / cc;
    g -= ebar * soft;
    if (grad || hess) {
      // Linear forms: c = dC/dy, a = dA/dy, k = dK/dy.
      const cv = CATION_CHARGE;
      const av = ANION_CHARGE;
      const kv = [0, 1, 2, 3].map((i) => (i < 3 ? m.ionic.strength[i]! * CATION_CHARGE[i]! : 0));
      const dm = [0, 1, 2, 3].map((i) => (cv[i]! + av[i]! - (diff * (cv[i]! - av[i]!)) / r) / 2);
      const de = [0, 1, 2, 3].map((i) => (kv[i]! - ebar * cv[i]!) / cc);
      if (grad) for (let i = 0; i < 4; i++) grad[i]! -= de[i]! * soft + ebar * dm[i]!;
      if (hess) {
        const c2 = (delta * delta) / (r * r * r);
        for (let i = 0; i < 4; i++)
          for (let j = 0; j < 4; j++) {
            const d2m = -0.5 * c2 * (cv[i]! - av[i]!) * (cv[j]! - av[j]!);
            const d2e = -(de[i]! * cv[j]! + cv[i]! * de[j]!) / cc;
            hess[i * 4 + j]! -= de[i]! * dm[j]! + dm[i]! * de[j]! + ebar * d2m + soft * d2e;
          }
      }
    }
  }
  return g;
}

/** Liquid Gibbs energy per atom at composition y and temperature t. */
export function liquidGibbs(m: LiquidModel, y: ArrayLike<number>, t: number): number {
  return liquidEval(m, y, t);
}

export function glassLogSigma(m: GlassModel, y: ArrayLike<number>): number {
  return Math.min(m.max, Math.max(m.min, m.a + m.b * y[0]!));
}

export type ThermalPhase =
  | {
      readonly kind: "solid";
      /** Index into the system's phase list. */
      readonly index: number;
      readonly id: string;
      readonly atomic: number;
    }
  | {
      readonly kind: "liquid";
      readonly id: string;
      readonly composition: Composition;
      readonly atomic: number;
    };

export interface ThermalEquilibrium {
  readonly gibbs: number;
  /** Phases with lambda > eps; solids in phase order, then liquids by Li fraction. */
  readonly phases: readonly ThermalPhase[];
  readonly chemicalPotential: Composition;
  readonly iterations: number;
  readonly columnsAdded: number;
}

/** Simplex grid of liquid compositions with resolution m (vertices included). */
function liquidGrid(m: number): Float64Array {
  const pts: number[] = [];
  for (let a = 0; a <= m; a++)
    for (let b = 0; a + b <= m; b++)
      for (let c = 0; a + b + c <= m; c++) pts.push(a / m, b / m, c / m, (m - a - b - c) / m);
  return Float64Array.from(pts);
}

/** Everything that depends only on the temperature (cached per T). */
interface Level {
  readonly t: number;
  /** Pure-liquid references G°_i(T). */
  readonly refs: Float64Array;
  /** Solid G_j(T), phase order. */
  readonly solidG: Float64Array;
  /** Lower hull of the solids alone at T. */
  readonly hull: LowerHull;
  /** Liquid grid: compositions (4 per point), G_L and element masks. */
  readonly gridC: Float64Array;
  readonly gridG: Float64Array;
  readonly gridMask: Uint8Array;
}

/** One phase of a candidate assemblage: a solid (index >= 0) or a liquid column (-1). */
interface Entry {
  readonly solid: number;
  readonly comp: readonly number[];
  readonly amount: number;
  readonly g: number;
}

/** Below this Euclidean distance two liquid columns belong to the same liquid. */
const LIQUID_MERGE = 0.06;
/** LP liquid columns closer than this are refined as one liquid. */
const LIQUID_GROUP = 0.2;
const PIVOT_TOL = 1e-11;
const COST_TOL = 1e-10;
/** Reduced-cost tolerance of the optimality certificates (eV/atom). */
const CERT_TOL = 1e-9;
/** Grid basins above the plane by more than this are not refined by Newton. */
const START_GAP = 0.08;
/** Element amount (atoms per atom of x) below which a liquid holds a negligible trace. */
const TRACE = 1e-30;
/** Slope points (not grid minima) start Newton only this close to the plane. */
const SLOPE_GAP = 0.04;

export interface ThermalSystemOptions {
  /** Resolution of the liquid grid used for the first LP and global checks. */
  readonly liquidGrid?: number;
  /** Phase-fraction threshold below which a phase is reported absent. */
  readonly eps?: number;
}

/**
 * Equilibrium solver for line compounds plus one quaternary liquid model
 * (which may split into several coexisting liquids: miscibility gaps).
 *
 * 1. Solid fast path: locate x in the solids-only lower hull at T. If no
 *    liquid composition lies below that facet's supporting plane (grid scan +
 *    Newton pricing from several grid starts), the solid assemblage is the
 *    equilibrium.
 * 2. Otherwise a revised-simplex LP over the solids, the liquid grid and the
 *    homogeneous liquid at x picks an approximate assemblage, which an
 *    active-set Newton step refines to exact liquid compositions (one or
 *    more liquids; a solid or liquid found below the common tangent plane
 *    enters).
 * 3. If that fails its certificate (nothing below the common tangent
 *    plane), column generation on the continuous liquid continues until the
 *    LP duals admit no improving liquid composition.
 */
export class ThermalSystem {
  readonly phases: readonly Phase[];
  readonly liquid: LiquidModel;
  private readonly grid: Float64Array;
  /** Neighbours of each liquid grid point (unit moves between two elements), CSR. */
  private readonly gridNbStart: Int32Array;
  private readonly gridNb: Int32Array;
  private readonly eps: number;
  private readonly cache = new Map<number, Level>();
  private readonly elementPhase: number[];

  constructor(phases: readonly Phase[], liquid: LiquidModel, options: ThermalSystemOptions = {}) {
    this.phases = phases;
    this.liquid = liquid;
    const res = options.liquidGrid ?? 12;
    this.grid = liquidGrid(res);
    {
      const np = this.grid.length / 4;
      const key = (k: ArrayLike<number>) => (k[0]! * (res + 1) + k[1]!) * (res + 1) + k[2]!;
      const at = new Map<number, number>();
      const counts: number[][] = [];
      for (let p = 0; p < np; p++) {
        const k = [0, 1, 2, 3].map((e) => Math.round(this.grid[4 * p + e]! * res));
        counts.push(k);
        at.set(key(k), p);
      }
      const start = new Int32Array(np + 1);
      const nb: number[] = [];
      for (let p = 0; p < np; p++) {
        const k = counts[p]!;
        for (let a = 0; a < 4; a++)
          for (let b = 0; b < 4; b++) {
            if (a === b || k[b]! === 0) continue;
            const q = k.slice();
            q[a]!++;
            q[b]!--;
            nb.push(at.get(key(q))!);
          }
        start[p + 1] = nb.length;
      }
      this.gridNbStart = start;
      this.gridNb = Int32Array.from(nb);
    }
    this.eps = options.eps ?? 1e-7;
    this.elementPhase = ELEMENTS.map((_, e) => {
      const i = phases.findIndex((p) => p.composition[e] === 1);
      if (i < 0) throw new Error(`ThermalSystem needs the pure element ${ELEMENTS[e]}`);
      return i;
    });
  }

  /** Solids-only lower hull at temperature t (cached). */
  solidHull(t: number): LowerHull {
    return this.level(t).hull;
  }

  private level(t: number): Level {
    const hit = this.cache.get(t);
    if (hit) return hit;
    const solidG = Float64Array.from(this.phases, (p) => solidGibbs(p, t));
    const hull = computeLowerHull(this.phases.map((p, j) => ({ ...p, g: solidG[j]! })));
    const nl = this.grid.length / 4;
    const gridG = new Float64Array(nl);
    const gridMask = new Uint8Array(nl);
    for (let k = 0; k < nl; k++) {
      const y = this.grid.subarray(4 * k, 4 * k + 4);
      gridG[k] = liquidGibbs(this.liquid, y, t);
      for (let e = 0; e < 4; e++) if (y[e]! > 0) gridMask[k]! |= 1 << e;
    }
    const lv: Level = {
      t,
      refs: liquidRefs(this.liquid, t),
      solidG,
      hull,
      gridC: this.grid,
      gridG,
      gridMask,
    };
    if (this.cache.size >= 256) this.cache.clear();
    this.cache.set(t, lv);
    return lv;
  }

  /**
   * Equilibrium phase assemblage at composition x and temperature t (K).
   * Solids only when `liquid` is false.
   */
  solve(x: ArrayLike<number>, t: number, liquid = true): ThermalEquilibrium {
    const lv = this.level(t);
    const face: number[] = [];
    let mask = 0;
    for (let e = 0; e < 4; e++)
      if (x[e]! > 1e-12) {
        face.push(e);
        mask |= 1 << e;
      }
    // Solid fast path. When x lies on a shared face of several solid facets
    // (fewer carrying phases than elements), every facet through it offers a
    // supporting plane; the assemblage stands if any of them stays below the liquid.
    const lamF = new Float64Array(4);
    const fi = locateFacet(lv.hull, x, lamF);
    if (fi < 0 && !liquid) throw new Error("Composition outside the solid hull");
    if (fi >= 0) {
      const f0 = lv.hull.facets[fi]!;
      const entries: Entry[] = f0.phases.map((j, k) => ({
        solid: j,
        comp: this.phases[j]!.composition,
        amount: lamF[k]!,
        g: lv.solidG[j]!,
      }));
      if (!liquid) return this.result(entries, f0.mu, 0, 0);
      for (const f of this.facetsContaining(lv.hull, x, fi))
        if (this.liquidAbove(lv, f.mu, face, mask, x)) return this.result(entries, f.mu, 0, 0);
    }
    return this.solveWithLiquid(x, lv, face, mask);
  }

  /** The located facet first, then every other lower facet that contains x. */
  private *facetsContaining(hull: LowerHull, x: ArrayLike<number>, first: number) {
    yield hull.facets[first]!;
    const eps = hull.tolerances.composition;
    const lam = new Float64Array(4);
    for (const f of hull.facets) {
      if (f.index === first) continue;
      let inside = true;
      for (let e = 0; e < 4 && inside; e++)
        if (x[e]! < f.min[e]! - eps || x[e]! > f.max[e]! + eps) inside = false;
      if (!inside) continue;
      mulVec4(f.inverse, x, lam);
      if (lam[0]! >= -eps && lam[1]! >= -eps && lam[2]! >= -eps && lam[3]! >= -eps) yield f;
    }
  }

  /** True when no liquid composition on the face lies below the plane mu. */
  /**
   * Newton starting points for liquid pricing under the plane mu, lowest
   * G_L − mu·y first, on the liquid grid restricted to the face: every grid
   * local minimum within START_GAP of the plane, plus slope points within
   * SLOPE_GAP that no chosen point neighbours (a coarse grid can hide a basin
   * between its points), at most `limit`. Returns null when a grid point
   * already lies below the plane by more than `tol`.
   */
  private gridStarts(
    lv: Level,
    mu: ArrayLike<number>,
    mask: number,
    limit = 8,
    tol = CERT_TOL,
  ): number[] | null {
    const c = lv.gridC;
    const np = lv.gridG.length;
    const r = new Float64Array(np).fill(Infinity);
    for (let k = 0; k < np; k++) {
      if ((lv.gridMask[k]! & ~mask) !== 0) continue;
      r[k] =
        lv.gridG[k]! -
        (mu[0]! * c[4 * k]! +
          mu[1]! * c[4 * k + 1]! +
          mu[2]! * c[4 * k + 2]! +
          mu[3]! * c[4 * k + 3]!);
      if (r[k]! < -tol) return null;
    }
    // Greedy selection in order of r: a point is taken unless a grid neighbour
    // was taken before it. Every grid local minimum is taken (its neighbours
    // all come later); so are points on slopes the coarse grid flattens, which
    // can hide a basin between grid points.
    const order: number[] = [];
    for (let k = 0; k < np; k++) if (r[k]! < START_GAP) order.push(k);
    if (order.length === 0) {
      let best = -1;
      for (let k = 0; k < np; k++) if (best < 0 || r[k]! < r[best]!) best = k;
      return [best];
    }
    order.sort((p, q) => r[p]! - r[q]!);
    const taken = new Uint8Array(np);
    const out: number[] = [];
    for (const k of order) {
      let free = true;
      let isMin = true;
      for (let q = this.gridNbStart[k]!; q < this.gridNbStart[k + 1]! && free; q++) {
        if (taken[this.gridNb[q]!]) free = false;
        if (r[this.gridNb[q]!]! < r[k]!) isMin = false;
      }
      if (!free || (!isMin && r[k]! >= SLOPE_GAP)) continue;
      taken[k] = 1;
      out.push(k);
      if (out.length >= limit) break;
    }
    return out;
  }

  /**
   * Certificate that no liquid lies below the supporting plane mu: a scan of
   * the liquid grid on the face, then Newton pricing from each grid basin and
   * from x itself (G_L − mu·y is not convex, so one start can miss the minimum).
   */
  private liquidAbove(
    lv: Level,
    mu: ArrayLike<number>,
    face: readonly number[],
    mask: number,
    x: ArrayLike<number>,
    found: Float64Array = new Float64Array(4),
    tol = CERT_TOL,
  ): boolean {
    const c = lv.gridC;
    const starts = this.gridStarts(lv, mu, mask, 8, tol);
    if (!starts) {
      // A grid point is already below: report the lowest one, refined.
      let best = -1;
      let bestR = Infinity;
      for (let k = 0; k < lv.gridG.length; k++) {
        if ((lv.gridMask[k]! & ~mask) !== 0) continue;
        const r =
          lv.gridG[k]! -
          (mu[0]! * c[4 * k]! +
            mu[1]! * c[4 * k + 1]! +
            mu[2]! * c[4 * k + 2]! +
            mu[3]! * c[4 * k + 3]!);
        if (r < bestR) {
          bestR = r;
          best = k;
        }
      }
      if (face.length < 2) found.set(c.subarray(4 * best, 4 * best + 4));
      else this.price(lv, mu, face, c.subarray(4 * best, 4 * best + 4), found);
      return false;
    }
    if (face.length < 2) return true;
    for (const k of starts)
      if (this.price(lv, mu, face, c.subarray(4 * k, 4 * k + 4), found) < -tol) return false;
    return this.price(lv, mu, face, x, found) >= -tol;
  }

  private solveWithLiquid(
    x: ArrayLike<number>,
    lv: Level,
    face: readonly number[],
    mask: number,
  ): ThermalEquilibrium {
    const t = lv.t;
    const ns = this.phases.length;
    // Column pool: solids and grid liquids on the face (pure elements always,
    // they form the first basis), the homogeneous liquid at x, generated columns.
    const nGrid = lv.gridG.length;
    const cap = ns + nGrid + 512;
    const cc = new Float64Array(cap * 4);
    const cg = new Float64Array(cap);
    const src = new Int32Array(cap);
    let n = 0;
    const push = (comp: ArrayLike<number>, g: number, solid: number): number => {
      if (n >= cap) return -1;
      for (let e = 0; e < 4; e++) cc[4 * n + e] = comp[e]!;
      cg[n] = g;
      src[n] = solid;
      return n++;
    };
    const elementCol: number[] = [];
    this.phases.forEach((p, j) => {
      const isElement = this.elementPhase.includes(j);
      let pm = 0;
      for (let e = 0; e < 4; e++) if (p.composition[e]! > 0) pm |= 1 << e;
      if (!isElement && (pm & ~mask) !== 0) return;
      const id = push(p.composition, lv.solidG[j]!, j);
      if (isElement) elementCol[this.elementPhase.indexOf(j)] = id;
    });
    for (let k = 0; k < nGrid; k++)
      if ((lv.gridMask[k]! & ~mask) === 0)
        push(lv.gridC.subarray(4 * k, 4 * k + 4), lv.gridG[k]!, -1);
    const xs = [x[0]!, x[1]!, x[2]!, x[3]!];
    push(xs, liquidGibbs(this.liquid, xs, t), -1);

    const basis = [...elementCol];
    const bmat = new Float64Array(16) as Mat4;
    let binv: Mat4 = new Float64Array(16);
    const lam = new Float64Array(4);
    const mu = new Float64Array(4);
    const refresh = (): boolean => {
      for (let k = 0; k < 4; k++)
        for (let e = 0; e < 4; e++) bmat[e * 4 + k] = cc[4 * basis[k]! + e]!;
      const inv = invert4(bmat, 1e-14);
      if (!inv) return false;
      binv = inv;
      for (let k = 0; k < 4; k++) {
        let v = 0;
        for (let e = 0; e < 4; e++) v += binv[k * 4 + e]! * x[e]!;
        lam[k] = v;
      }
      for (let e = 0; e < 4; e++) {
        let v = 0;
        for (let k = 0; k < 4; k++) v += binv[k * 4 + e]! * cg[basis[k]!]!;
        mu[e] = v;
      }
      return true;
    };
    refresh();
    const reducedWith = (m: ArrayLike<number>, j: number) =>
      cg[j]! -
      (m[0]! * cc[4 * j]! +
        m[1]! * cc[4 * j + 1]! +
        m[2]! * cc[4 * j + 2]! +
        m[3]! * cc[4 * j + 3]!);

    let iterations = 0;
    let degenerate = 0;
    let added = 0;
    const d = new Float64Array(4);
    const pivotOn = (j: number): boolean => {
      for (let k = 0; k < 4; k++) {
        let v = 0;
        for (let e = 0; e < 4; e++) v += binv[k * 4 + e]! * cc[4 * j + e]!;
        d[k] = v;
      }
      let leave = -1;
      let theta = Infinity;
      for (let k = 0; k < 4; k++) {
        if (d[k]! <= PIVOT_TOL) continue;
        const r = Math.max(0, lam[k]!) / d[k]!;
        if (r < theta - 1e-15 || (r <= theta + 1e-15 && leave >= 0 && basis[k]! < basis[leave]!)) {
          theta = r;
          leave = k;
        }
      }
      if (leave < 0) return false;
      if (theta < 1e-14) degenerate++;
      iterations++;
      const old = basis[leave]!;
      basis[leave] = j;
      if (refresh()) return true;
      basis[leave] = old;
      refresh();
      return false;
    };
    const lp = () => {
      for (let guard = 0; guard < 500; guard++) {
        // Dantzig pricing; Bland's rule (first improving column) after repeated degenerate pivots.
        const bland = degenerate > 20;
        let enter = -1;
        let best = -COST_TOL;
        for (let j = 0; j < n; j++) {
          if (j === basis[0] || j === basis[1] || j === basis[2] || j === basis[3]) continue;
          const r = reducedWith(mu, j);
          if (r < best) {
            best = r;
            enter = j;
            if (bland) break;
          }
        }
        if (enter < 0 || !pivotOn(enter)) return;
      }
    };
    const current = (): Entry[] => {
      const out: Entry[] = [];
      for (let k = 0; k < 4; k++) {
        const j = basis[k]!;
        out.push({
          solid: src[j]!,
          comp: [cc[4 * j]!, cc[4 * j + 1]!, cc[4 * j + 2]!, cc[4 * j + 3]!],
          amount: Math.max(0, lam[k]!),
          g: cg[j]!,
        });
      }
      return out;
    };

    lp();
    const y = new Float64Array(4);
    // Best new liquid column from the carrying liquid columns and the most
    // negative liquid column, under duals m.
    const priceRound = (m: Float64Array): number => {
      let enter = -1;
      let enterR = -CERT_TOL;
      const tryAt = (y0: ArrayLike<number>) => {
        const r = this.price(lv, m, face, y0, y);
        if (r < enterR) {
          const id = push(y, liquidGibbs(this.liquid, y, t), -1);
          if (id >= 0) {
            enterR = r;
            enter = id;
          }
        }
      };
      let bestJ = -1;
      let bestR = Infinity;
      for (let j = 0; j < n; j++) {
        if (src[j]! >= 0) continue;
        const r = reducedWith(m, j);
        if (r < bestR) {
          bestR = r;
          bestJ = j;
        }
      }
      const tryFrom = (j: number) => tryAt(cc.subarray(4 * j, 4 * j + 4));
      for (let k = 0; k < 4; k++) if (src[basis[k]!]! < 0 && lam[k]! > this.eps) tryFrom(basis[k]!);
      if (bestJ >= 0) tryFrom(bestJ);
      // G_L − m·y is not convex: when no start found a column, also start
      // from every grid basin and from x.
      if (enter < 0) {
        for (const k of this.gridStarts(lv, m, mask) ?? [])
          tryAt(lv.gridC.subarray(4 * k, 4 * k + 4));
        tryAt(x);
      }
      return enter;
    };

    for (let round = 0; round < 40; round++) {
      // Exact refinement of the assemblage (solids + liquids), with certificate.
      const polished = this.polish(x, lv, face, current(), (comp, g) => push(comp, g, -1));
      if (polished.ok) return this.result(polished.entries, polished.mu, iterations, added);
      // Several carrying liquid columns: try the single liquid at their mean.
      let lw = 0;
      let liqCols = 0;
      const yl = [0, 0, 0, 0];
      for (let k = 0; k < 4; k++) {
        if (lam[k]! <= this.eps || src[basis[k]!]! >= 0) continue;
        liqCols++;
        lw += lam[k]!;
        for (let e = 0; e < 4; e++) yl[e]! += lam[k]! * cc[4 * basis[k]! + e]!;
      }
      if (liqCols >= 2) {
        for (let e = 0; e < 4; e++) yl[e]! /= lw;
        const g = liquidGibbs(this.liquid, yl, t);
        const r = g - (mu[0]! * yl[0]! + mu[1]! * yl[1]! + mu[2]! * yl[2]! + mu[3]! * yl[3]!);
        if (r < -1e-12) {
          const id = push(yl, g, -1);
          if (id >= 0 && pivotOn(id)) {
            added++;
            lp();
            continue;
          }
        }
      }
      // Any column the pool already holds that the duals price negatively
      // (e.g. the improved liquid from a failed polish).
      lp();
      const enter = priceRound(mu);
      if (enter < 0) break;
      added++;
      if (!pivotOn(enter)) break;
      lp();
    }
    return this.result(current(), mu, iterations, added);
  }

  /**
   * Active-set refinement of an assemblage with liquids. The LP's carrying
   * liquid columns are grouped into liquids (columns closer than
   * LIQUID_GROUP form one). With z_i the element amounts of liquid i, the
   * first liquid holds the rest of x, z_0 = x − C_S λ_S − Σ_{i>0} z_i, and
   * F(λ_S, z_1..z_k) = g_S·λ_S + Σ_i H(z_i) with H(z) = |z| G_L(z/|z|) is
   * smooth, so projected Newton steps give the exact liquids. Solids whose
   * amount reaches zero leave, liquids that vanish or meet merge away; a solid
   * below the common tangent plane enters, and so does a liquid below it
   * (miscibility gaps). The result is certified when the liquids share one
   * tangent plane and no solid and no liquid composition lies below it. Every
   * attempt adds its liquids to the column pool, which speeds up column
   * generation.
   */
  private polish(
    x: ArrayLike<number>,
    lv: Level,
    face: readonly number[],
    entries: readonly Entry[],
    addLiquid: (comp: ArrayLike<number>, g: number) => number,
  ): { ok: true; entries: Entry[]; mu: Float64Array } | { ok: false } {
    const t = lv.t;
    const m = face.length;
    const mask = face.reduce((acc, e) => acc | (1 << e), 0);
    const carrying = entries.filter((en) => en.amount > this.eps);
    // Liquids: element amounts z (4 entries, face only), grouped by composition.
    const groups: { z: number[]; y: number[]; w: number }[] = [];
    for (const en of carrying) {
      if (en.solid >= 0) continue;
      const g = groups.find(
        (q) => Math.hypot(...[0, 1, 2, 3].map((e) => q.y[e]! / q.w - en.comp[e]!)) < LIQUID_GROUP,
      );
      if (g) {
        g.w += en.amount;
        for (let e = 0; e < 4; e++) {
          g.y[e]! += en.amount * en.comp[e]!;
          g.z[e]! += en.amount * en.comp[e]!;
        }
      } else
        groups.push({
          z: en.comp.map((v) => en.amount * v),
          y: en.comp.map((v) => en.amount * v),
          w: en.amount,
        });
    }
    if (groups.length === 0) return { ok: false };
    // Liquid 0 takes the rest of x, so it must hold every element in bulk
    // (a trace amount would be a difference of large numbers): take the one
    // whose scarcest element is most abundant. The others need every face
    // element (a grid column may lack one), so give them a trace of it.
    const scarcest = (g: { y: number[]; w: number }) => Math.min(...face.map((e) => g.y[e]! / g.w));
    groups.sort((p, q) => scarcest(q) - scarcest(p) || q.w - p.w);
    for (const g of groups.slice(1)) for (const e of face) g.z[e] = Math.max(g.z[e]!, 1e-6 * g.w);
    let act = carrying.filter((en) => en.solid >= 0).map((en) => ({ j: en.solid, l: en.amount }));
    // Liquids 1..k-1 are variables; liquid 0 takes the rest of x.
    let zs: Float64Array[] = groups.slice(1).map((g) => Float64Array.from(g.z));
    if (act.length + zs.length + 1 > m) return { ok: false };
    const comp = (j: number) => this.phases[j]!.composition;
    // Per-liquid state (liquid 0 first).
    const maxLiq = 4;
    const zAll = Array.from({ length: maxLiq }, () => new Float64Array(4));
    const sAll = new Float64Array(maxLiq);
    const gAll = new Float64Array(maxLiq);
    const yAll = Array.from({ length: maxLiq }, () => new Float64Array(4));
    const muAll = Array.from({ length: maxLiq }, () => new Float64Array(4));
    const jacAll = Array.from({ length: maxLiq }, () => new Float64Array(16));
    const lg = new Float64Array(4);
    const lh = new Float64Array(16);
    const ph = new Float64Array(16);
    let nLiq = 0;
    // H(z) = |z| G_L(z/|z|): dH/dz_e = mu_e (tangent plane of G_L at y) and
    // d2H/dz_e dz_f = (P^T hess P)_ef / |z| with P_kl = delta_kl - y_k.
    const evalLiquid = (i: number): boolean => {
      const z = zAll[i]!;
      let sz = 0;
      for (const e of face) {
        if (!(z[e]! > 0)) return false;
        sz += z[e]!;
      }
      const yv = yAll[i]!;
      yv.fill(0);
      for (const e of face) yv[e] = z[e]! / sz;
      const gl = liquidEval(this.liquid, yv, t, lg, lh);
      let yg = 0;
      for (const k of face) yg += yv[k]! * lg[k]!;
      const mu = muAll[i]!;
      for (const e of face) mu[e] = gl + lg[e]! - yg;
      for (const k of face)
        for (const f of face) {
          let v = 0;
          for (const l of face) v += lh[k * 4 + l]! * ((l === f ? 1 : 0) - yv[l]!);
          ph[k * 4 + f] = v;
        }
      const jac = jacAll[i]!;
      for (const e of face)
        for (const f of face) {
          let v = 0;
          for (const k of face) v += ((k === e ? 1 : 0) - yv[k]!) * ph[k * 4 + f]!;
          jac[e * 4 + f] = v / sz;
        }
      for (const e of face)
        for (const f of face)
          if (f > e) jac[e * 4 + f] = jac[f * 4 + e] = 0.5 * (jac[e * 4 + f]! + jac[f * 4 + e]!);
      sAll[i] = sz;
      gAll[i] = gl;
      return true;
    };
    const evalAt = (): boolean => {
      nLiq = zs.length + 1;
      const z0 = zAll[0]!;
      for (let e = 0; e < 4; e++) z0[e] = x[e]!;
      for (const a of act) {
        const c = comp(a.j);
        for (let e = 0; e < 4; e++) z0[e]! -= a.l * c[e]!;
      }
      for (let i = 1; i < nLiq; i++) {
        zAll[i]!.set(zs[i - 1]!);
        for (let e = 0; e < 4; e++) z0[e]! -= zs[i - 1]![e]!;
      }
      for (let i = 0; i < nLiq; i++) if (!evalLiquid(i)) return false;
      return true;
    };
    const objective = () => {
      let f = 0;
      for (const a of act) f += a.l * lv.solidG[a.j]!;
      for (let i = 0; i < nLiq; i++) f += sAll[i]! * gAll[i]!;
      return f;
    };
    // KKT residual: active solids and liquids off liquid 0's tangent plane.
    const resid = () => {
      let r = 0;
      const mu0 = muAll[0]!;
      for (const a of act) {
        let v = lv.solidG[a.j]!;
        for (const e of face) v -= mu0[e]! * comp(a.j)[e]!;
        r = Math.max(r, Math.abs(v));
      }
      for (let i = 1; i < nLiq; i++)
        for (const e of face) {
          const d = muAll[i]![e]! - mu0[e]!;
          // An element down to a negligible trace that would leave further
          // changes F by less than its amount: complementary slackness.
          if (d > 0 && zAll[i]![e]! < TRACE) continue;
          r = Math.max(r, Math.abs(d));
        }
      return r;
    };
    // Liquids that meet, or whose amount vanishes, merge into liquid 0.
    const prune = (): boolean => {
      let changed = false;
      zs = zs.filter((z, p) => {
        const i = p + 1;
        const d = Math.hypot(...face.map((e) => yAll[i]![e]! - yAll[0]![e]!));
        if (sAll[i]! < this.eps || d < 0.5 * LIQUID_MERGE) {
          changed = true;
          return false;
        }
        for (let q = 1; q < i; q++)
          if (Math.hypot(...face.map((e) => yAll[i]![e]! - yAll[q]![e]!)) < 0.5 * LIQUID_MERGE) {
            for (const e of face) zs[q - 1]![e]! += z[e]!;
            changed = true;
            return false;
          }
        return true;
      });
      return !changed || evalAt();
    };
    const newton = (): boolean => {
      // The LP's grid liquid may leave an element at (or below) zero: shrink the solids first.
      const l0 = act.map((a) => a.l);
      const z0 = zs.map((z) => Float64Array.from(z));
      let shrink = 1;
      while (!evalAt()) {
        shrink *= shrink === 1 ? 0.999 : 0.5;
        if (shrink < 1e-6) return false;
        act.forEach((a, p) => (a.l = shrink * l0[p]!));
        zs.forEach((z, p) => {
          for (let e = 0; e < 4; e++) z[e] = shrink * z0[p]![e]!;
        });
      }
      // Dilute elements of liquids 1..k: G_L − mu·y is ≈ kT·y ln y + linear in
      // such a y_e, minimised at y_e·exp(−(mu_ie − mu_0e)/kT). Newton steps,
      // bounded to the boundary, would need many iterations to get there.
      const kT = KB * t;
      const henry = () => {
        if (nLiq < 2) return;
        const r0 = resid();
        const saved = zs.map((z) => Float64Array.from(z));
        let moved = false;
        for (let i = 1; i < nLiq; i++)
          for (const e of face) {
            if (yAll[i]![e]! >= 1e-3) continue;
            const f = Math.exp(Math.max(-40, Math.min(5, -(muAll[i]![e]! - muAll[0]![e]!) / kT)));
            if (Math.abs(f - 1) < 1e-12) continue;
            zs[i - 1]![e] = Math.max(zs[i - 1]![e]! * f, 1e-10 * TRACE);
            moved = true;
          }
        if (!moved) return;
        if (!evalAt() || resid() > r0) {
          zs.forEach((z, i) => z.set(saved[i]!));
          evalAt();
        }
      };
      henry();
      let fCur = objective();
      for (let it = 0; it < 60; it++) {
        const ns = act.length;
        const k = nLiq - 1;
        const n = ns + k * m;
        if (n === 0) break;
        const g = new Float64Array(n);
        const h = new Float64Array(n * n);
        const dir = new Float64Array(n);
        const j0 = jacAll[0]!;
        const mu0 = muAll[0]!;
        for (let p = 0; p < ns; p++) {
          const cp = comp(act[p]!.j);
          let v = lv.solidG[act[p]!.j]!;
          for (const e of face) v -= mu0[e]! * cp[e]!;
          g[p] = v;
          for (let q = 0; q < ns; q++) {
            const cq = comp(act[q]!.j);
            let hv = 0;
            for (const e of face) for (const f of face) hv += cp[e]! * j0[e * 4 + f]! * cq[f]!;
            h[p * n + q] = hv;
          }
          for (let i = 1; i <= k; i++)
            for (let b = 0; b < m; b++) {
              let hv = 0;
              for (const e of face) hv += cp[e]! * j0[e * 4 + face[b]!]!;
              const col = ns + (i - 1) * m + b;
              h[p * n + col] = h[col * n + p] = hv;
            }
        }
        for (let i = 1; i <= k; i++)
          for (let a = 0; a < m; a++) {
            const row = ns + (i - 1) * m + a;
            const ea = face[a]!;
            g[row] = muAll[i]![ea]! - mu0[ea]!;
            for (let i2 = 1; i2 <= k; i2++)
              for (let b = 0; b < m; b++) {
                const eb = face[b]!;
                h[row * n + ns + (i2 - 1) * m + b] =
                  j0[ea * 4 + eb]! + (i2 === i ? jacAll[i]![ea * 4 + eb]! : 0);
              }
          }
        // Negligible traces that would shrink further stay put: otherwise the
        // step bound on them (10% per step) stalls every other coordinate.
        for (let i = 1; i <= k; i++)
          for (let a = 0; a < m; a++) {
            const row = ns + (i - 1) * m + a;
            if (!(zAll[i]![face[a]!]! < TRACE && g[row]! > 0)) continue;
            for (let q = 0; q < n; q++) h[row * n + q] = h[q * n + row] = 0;
            h[row * n + row] = 1;
            g[row] = 0;
          }
        solveSpd(h, g, n, dir);
        let slope = 0;
        for (let p = 0; p < n; p++) slope += dir[p]! * g[p]!;
        if (!(slope < 0)) {
          slope = 0;
          for (let p = 0; p < n; p++) {
            dir[p] = -g[p]!;
            slope -= g[p]! * g[p]!;
          }
        }
        const r0 = resid();
        if (r0 < 1e-11 || !(slope < 0)) break;
        // Step bounds: amounts stay >= 0 (a solid may leave), every liquid keeps
        // at least 10% of each element it holds.
        let alpha = 1;
        let leaving = -1;
        for (let p = 0; p < ns; p++)
          if (dir[p]! < 0 && act[p]!.l + alpha * dir[p]! < 0) {
            alpha = -act[p]!.l / dir[p]!;
            leaving = p;
          }
        for (let a = 0; a < m; a++) {
          const e = face[a]!;
          let dz0 = 0;
          for (let p = 0; p < ns; p++) dz0 -= dir[p]! * comp(act[p]!.j)[e]!;
          for (let i = 1; i <= k; i++) {
            const dz = dir[ns + (i - 1) * m + a]!;
            dz0 -= dz;
            if (dz < 0 && zAll[i]![e]! + alpha * dz < 0.1 * zAll[i]![e]!) {
              alpha = (-0.9 * zAll[i]![e]!) / dz;
              leaving = -1;
            }
          }
          if (dz0 < 0 && zAll[0]![e]! + alpha * dz0 < 0.1 * zAll[0]![e]!) {
            alpha = (-0.9 * zAll[0]![e]!) / dz0;
            leaving = -1;
          }
        }
        const savedL = act.map((a) => a.l);
        const savedZ = zs.map((z) => Float64Array.from(z));
        const apply = (s: number) => {
          act.forEach((a, p) => (a.l = Math.max(0, savedL[p]! + s * dir[p]!)));
          zs.forEach((z, i) => {
            for (let a = 0; a < m; a++)
              z[face[a]!] = savedZ[i]![face[a]!]! + s * dir[ns + i * m + a]!;
          });
        };
        let accepted = false;
        let gain = 0;
        for (let ls = 0; ls < 50; ls++) {
          apply(alpha);
          if (evalAt()) {
            const fn = objective();
            // A trace element's chemical potential moves F below rounding: then
            // the step must reduce the KKT residual instead.
            const tiny = -alpha * slope < 1e-13;
            if (
              fn <= fCur + 1e-4 * alpha * slope ||
              (leaving >= 0 && fn < fCur) ||
              (tiny && fn <= fCur + 1e-14 && resid() < 0.5 * r0)
            ) {
              gain = tiny ? Infinity : fCur - fn;
              fCur = fn;
              accepted = true;
              break;
            }
          }
          alpha *= 0.5;
          leaving = -1;
        }
        if (!accepted) {
          act.forEach((a, p) => (a.l = savedL[p]!));
          zs.forEach((z, i) => z.set(savedZ[i]!));
          evalAt();
          break;
        }
        if (leaving >= 0) {
          act = act.filter((_, p) => p !== leaving);
          if (!evalAt()) return false;
        }
        if (!prune()) return false;
        henry();
        fCur = objective();
        // Converged, or stalled (no gain and the KKT residual barely moves).
        const r1 = resid();
        if (r1 < 1e-11 || (gain < 1e-15 && leaving < 0 && r1 > 0.5 * r0)) break;
      }
      act = act.filter((a) => a.l > this.eps);
      return evalAt() && prune();
    };

    const found = new Float64Array(4);
    const entered: Float64Array[] = [];
    for (let outer = 0; outer < 8; outer++) {
      if (!newton()) return { ok: false };
      for (let i = 0; i < nLiq; i++) addLiquid(yAll[i]!, gAll[i]!);
      const mu0 = muAll[0]!;
      // Certificate: the liquids share one tangent plane ...
      if (resid() > 1e-6) return { ok: false };
      // ... which supports every solid on the face ...
      let worst = -1;
      let worstR = -CERT_TOL;
      let kkt = true;
      this.phases.forEach((p, j) => {
        for (let e = 0; e < 4; e++) if (p.composition[e]! > 0 && !face.includes(e)) return;
        let r = lv.solidG[j]!;
        for (const e of face) r -= mu0[e]! * p.composition[e]!;
        // Active solids must sit on the tangent plane (converged Newton).
        if (act.some((a) => a.j === j)) {
          if (Math.abs(r) > 1e-6) kkt = false;
          return;
        }
        if (r < worstR) {
          worstR = r;
          worst = j;
        }
      });
      if (!kkt) return { ok: false };
      const full = act.length + nLiq >= m;
      if (worst >= 0) {
        // ... else that solid enters (Gibbs phase rule: at most m phases).
        if (full) return { ok: false };
        act.push({ j: worst, l: 0 });
        continue;
      }
      // ... and every liquid composition; a liquid below it enters (miscibility gap).
      const muFull = new Float64Array(4);
      for (const e of face) muFull[e] = mu0[e]!;
      // (Tolerance: the liquids' planes agree to the KKT residual.)
      const tol = Math.max(CERT_TOL, resid());
      if (!this.liquidAbove(lv, muFull, face, mask, yAll[0]!, found, tol)) {
        if (full) return { ok: false };
        // A liquid already present, or one that entered before and merged
        // away, cannot enter again (column generation takes over).
        const near = (y: ArrayLike<number>) =>
          Math.hypot(...face.map((e) => found[e]! - y[e]!)) < 0.5 * LIQUID_MERGE;
        for (let i = 0; i < nLiq; i++) if (near(yAll[i]!)) return { ok: false };
        if (entered.some(near)) return { ok: false };
        entered.push(Float64Array.from(found));
        // Take a small amount of the new liquid from liquid 0.
        let d = Infinity;
        for (const e of face) if (found[e]! > 0) d = Math.min(d, zAll[0]![e]! / found[e]!);
        if (!(d > 0) || !Number.isFinite(d)) return { ok: false };
        const z = new Float64Array(4);
        for (const e of face) z[e] = 0.1 * d * Math.max(found[e]!, 1e-300);
        zs.push(z);
        continue;
      }
      const out: Entry[] = act.map((a) => ({
        solid: a.j,
        comp: comp(a.j),
        amount: a.l,
        g: lv.solidG[a.j]!,
      }));
      for (let i = 0; i < nLiq; i++)
        out.push({ solid: -1, comp: Array.from(yAll[i]!), amount: sAll[i]!, g: gAll[i]! });
      return { ok: true, entries: out, mu: muFull };
    }
    return { ok: false };
  }

  /**
   * Pricing problem: minimise G_L(y) - mu·y over the face of the simplex
   * spanned by `face` (a phase cannot contain an element the bulk lacks).
   * Damped Newton in the face's independent coordinates from y0. Writes the
   * minimiser into `out` and returns its reduced cost.
   */
  private price(
    lv: Level,
    mu: ArrayLike<number>,
    face: readonly number[],
    y0: ArrayLike<number>,
    out: Float64Array,
  ): number {
    const m = face.length;
    const t = lv.t;
    const y = new Float64Array(4);
    const next = new Float64Array(4);
    let s = 0;
    // Start slightly inside the face: from a vertex or edge the entropy term
    // makes Newton steps geometrically small, which would stall the search.
    for (const e of face) {
      y[e] = Math.max(1e-4, y0[e]!);
      s += y[e]!;
    }
    for (const e of face) y[e]! /= s;
    const phi = (v: Float64Array, grad?: Float64Array, hess?: Float64Array) => {
      let f = liquidEval(this.liquid, v, t, grad, hess);
      for (const e of face) {
        f -= mu[e]! * v[e]!;
        if (grad) grad[e]! -= mu[e]!;
      }
      return f;
    };
    const grad = new Float64Array(4);
    const hess = new Float64Array(16);
    let f = phi(y, grad, hess);
    if (m > 1) {
      const h = new Float64Array(9);
      const dir = new Float64Array(4);
      const rg = new Float64Array(3);
      const k = m - 1;
      const last = face[k]!;
      for (let it = 0; it < 80; it++) {
        // Tangent basis e_a - e_last over the face.
        for (let a = 0; a < k; a++) {
          const ea = face[a]!;
          rg[a] = grad[ea]! - grad[last]!;
          for (let b = 0; b < k; b++) {
            const eb = face[b]!;
            h[a * k + b] =
              hess[ea * 4 + eb]! -
              hess[ea * 4 + last]! -
              hess[last * 4 + eb]! +
              hess[last * 4 + last]!;
          }
        }
        solveSpd(h, rg, k, dir);
        let slope = 0;
        for (let a = 0; a < k; a++) slope += dir[a]! * rg[a]!;
        if (!(slope < 0)) {
          slope = 0;
          for (let a = 0; a < k; a++) {
            dir[a] = -rg[a]!;
            slope -= rg[a]! * rg[a]!;
          }
        }
        if (slope > -1e-18) break;
        let dl = 0;
        for (let a = 0; a < k; a++) dl -= dir[a]!;
        dir[k] = dl;
        // Fraction to the boundary: no coordinate drops below 10% of its value.
        let alpha = 1;
        for (let a = 0; a < m; a++)
          if (dir[a]! < 0) alpha = Math.min(alpha, (-0.9 * y[face[a]!]!) / dir[a]!);
        let fn = f;
        for (let ls = 0; ls < 50; ls++) {
          next.fill(0);
          for (let a = 0; a < m; a++) next[face[a]!] = y[face[a]!]! + alpha * dir[a]!;
          fn = phi(next);
          if (fn <= f + 1e-4 * alpha * slope) break;
          alpha *= 0.5;
        }
        if (!(fn < f)) break;
        const gain = f - fn;
        y.set(next);
        f = phi(y, grad, hess);
        if (gain < 1e-14) break;
      }
    }
    out.set(y);
    return f;
  }

  /** Merge liquid columns, drop absent phases and package the result. */
  private result(
    entries: readonly Entry[],
    mu: ArrayLike<number>,
    iterations: number,
    columnsAdded: number,
  ): ThermalEquilibrium {
    let gibbs = 0;
    const solids = new Map<number, number>();
    const liquids: { y: number[]; atomic: number }[] = [];
    for (const en of entries) {
      gibbs += en.amount * en.g;
      if (en.amount <= this.eps) continue;
      if (en.solid >= 0) {
        solids.set(en.solid, (solids.get(en.solid) ?? 0) + en.amount);
        continue;
      }
      const same = liquids.find(
        (l) => Math.hypot(...l.y.map((v, e) => v / l.atomic - en.comp[e]!)) < LIQUID_MERGE,
      );
      if (same) {
        same.atomic += en.amount;
        for (let e = 0; e < 4; e++) same.y[e]! += en.amount * en.comp[e]!;
      } else liquids.push({ y: en.comp.map((v) => en.amount * v), atomic: en.amount });
    }
    let sum = 0;
    for (const a of solids.values()) sum += a;
    for (const l of liquids) sum += l.atomic;
    const out: ThermalPhase[] = [...solids.entries()]
      .sort((p, q) => p[0] - q[0])
      .map(([index, a]) => ({ kind: "solid", index, id: this.phases[index]!.id, atomic: a / sum }));
    liquids
      .map((l) => ({
        comp: l.y.map((v) => v / l.atomic) as unknown as Composition,
        atomic: l.atomic / sum,
      }))
      .sort((p, q) => p.comp[0] - q.comp[0])
      .forEach((l, i, all) =>
        out.push({
          kind: "liquid",
          id: all.length > 1 ? `L${i + 1}` : "L",
          composition: l.comp,
          atomic: l.atomic,
        }),
      );
    return {
      gibbs,
      phases: out,
      chemicalPotential: [mu[0]!, mu[1]!, mu[2]!, mu[3]!],
      iterations,
      columnsAdded,
    };
  }
}

/**
 * Solve H d = -g for a small symmetric k×k matrix (row-major), with Jacobi
 * scaling (trace elements of a liquid make diagonal entries span many orders
 * of magnitude), shifting the diagonal until the Cholesky factorisation
 * succeeds.
 */
function solveSpd(h: Float64Array, g: Float64Array, k: number, out: Float64Array): void {
  const d = new Float64Array(k);
  for (let a = 0; a < k; a++) {
    const v = Math.abs(h[a * k + a]!);
    d[a] = v > 1e-300 && Number.isFinite(v) ? Math.sqrt(v) : 1;
  }
  const l = new Float64Array(k * k);
  const z = new Float64Array(k);
  let shift = 0;
  for (let attempt = 0; attempt < 40; attempt++) {
    let ok = true;
    for (let a = 0; a < k && ok; a++) {
      for (let b = 0; b <= a; b++) {
        let s = h[a * k + b]! / (d[a]! * d[b]!) + (a === b ? shift : 0);
        for (let c = 0; c < b; c++) s -= l[a * k + c]! * l[b * k + c]!;
        if (a === b) {
          if (!(s > 0)) {
            ok = false;
            break;
          }
          l[a * k + a] = Math.sqrt(s);
        } else l[a * k + b] = s / l[b * k + b]!;
      }
    }
    if (ok) {
      for (let a = 0; a < k; a++) {
        let s = -g[a]! / d[a]!;
        for (let c = 0; c < a; c++) s -= l[a * k + c]! * z[c]!;
        z[a] = s / l[a * k + a]!;
      }
      for (let a = k - 1; a >= 0; a--) {
        let s = z[a]!;
        for (let c = a + 1; c < k; c++) s -= l[c * k + a]! * out[c]!;
        out[a] = s / l[a * k + a]!;
      }
      for (let a = 0; a < k; a++) out[a]! /= d[a]!;
      return;
    }
    shift = shift === 0 ? 1e-8 : shift * 10;
  }
  for (let a = 0; a < k; a++) out[a] = -g[a]!;
}

/** Display label of a phase set, e.g. "Li3PS4 + L". */
export function assemblageLabel(eq: ThermalEquilibrium, phases: readonly Phase[]): string {
  return eq.phases.map((p) => (p.kind === "liquid" ? p.id : phases[p.index]!.formula)).join(" + ");
}

/**
 * The liquid lifted (constant `offset`) just enough that it is nowhere stable
 * at T_REF for these solids: fixed-temperature scenarios are evaluated at
 * T_REF with solids only, and their temperature sections must agree. The scan
 * uses a resolution-30 composition grid with a 10 meV/atom margin.
 */
export function liquidAboveReference(
  phases: readonly Phase[],
  base: LiquidModel = DEFAULT_LIQUID,
  margin = 0.01,
): LiquidModel {
  const hull = computeLowerHull(phases.map((p) => ({ ...p, g: solidGibbs(p, T_REF) })));
  const lam = new Float64Array(4);
  const m = 30;
  let worst = Infinity;
  const y = [0, 0, 0, 0];
  for (let a = 0; a <= m; a++)
    for (let b = 0; a + b <= m; b++)
      for (let c = 0; a + b + c <= m; c++) {
        y[0] = a / m;
        y[1] = b / m;
        y[2] = c / m;
        y[3] = (m - a - b - c) / m;
        const f = locateFacet(hull, y, lam);
        if (f < 0) continue;
        const mu = hull.facets[f]!.mu;
        const gs = mu[0]! * y[0] + mu[1]! * y[1] + mu[2]! * y[2] + mu[3]! * y[3];
        worst = Math.min(worst, liquidEval(base, y, T_REF) - gs);
      }
  return worst >= margin ? base : { ...base, offset: (base.offset ?? 0) + margin - worst };
}
