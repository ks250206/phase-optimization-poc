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
const PIVOT_TOL = 1e-11;
const COST_TOL = 1e-10;
/** Reduced-cost tolerance of the optimality certificates (eV/atom). */
const CERT_TOL = 1e-9;
/** Grid basins above the plane by more than this are not refined by Newton. */
const START_GAP = 0.08;

export interface ThermalSystemOptions {
  /** Resolution of the liquid grid used for the first LP and global checks. */
  readonly liquidGrid?: number;
  /** Phase-fraction threshold below which a phase is reported absent. */
  readonly eps?: number;
}

/**
 * Equilibrium solver for line compounds plus one quaternary liquid.
 *
 * 1. Solid fast path: locate x in the solids-only lower hull at T. If no
 *    liquid composition lies below that facet's supporting plane (grid scan +
 *    one Newton pricing run), the solid assemblage is the equilibrium.
 * 2. Otherwise a revised-simplex LP over the solids, the liquid grid and the
 *    homogeneous liquid at x picks an approximate assemblage, which an
 *    active-set Newton step refines to the exact liquid composition.
 * 3. If that fails its certificate (nothing below the liquid's tangent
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
   * Newton starting points for liquid pricing under the plane mu: the local
   * minima of G_L − mu·y on the liquid grid restricted to the face (one per
   * basin the grid resolves), lowest first. Returns null when a grid point
   * already lies below the plane by more than the tolerance.
   */
  private gridStarts(lv: Level, mu: ArrayLike<number>, mask: number, limit = 8): number[] | null {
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
      if (r[k]! < -CERT_TOL) return null;
    }
    const minima: number[] = [];
    for (let k = 0; k < np; k++) {
      if (r[k] === Infinity) continue;
      let isMin = true;
      for (let q = this.gridNbStart[k]!; q < this.gridNbStart[k + 1]! && isMin; q++)
        if (r[this.gridNb[q]!]! < r[k]!) isMin = false;
      if (isMin) minima.push(k);
    }
    minima.sort((p, q) => r[p]! - r[q]!);
    // A basin whose grid minimum sits far above the plane cannot dip below it
    // between grid points (curvature bound of the model on a 1/12 grid).
    let m = 0;
    while (m < minima.length && m < limit && r[minima[m]!]! < START_GAP) m++;
    return minima.slice(0, Math.max(1, m));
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
  ): boolean {
    const starts = this.gridStarts(lv, mu, mask);
    if (!starts) return false;
    if (face.length < 2) return true;
    const c = lv.gridC;
    const y = new Float64Array(4);
    for (const k of starts)
      if (this.price(lv, mu, face, c.subarray(4 * k, 4 * k + 4), y) < -CERT_TOL) return false;
    return this.price(lv, mu, face, x, y) >= -CERT_TOL;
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
      // Exact refinement of a single-liquid assemblage, with certificate.
      const polished = this.polish(
        x,
        lv,
        face,
        current(),
        (comp, g) => push(comp, g, -1),
        (j) => reducedWith(mu, j),
      );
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
   * Active-set refinement of an assemblage with one liquid: with solids S
   * fixed, the liquid holds z = x - C_S lambda_S and the Gibbs energy
   * F(lambda_S) = g_S·lambda_S + |z| G_L(z / |z|) is smooth (convex for a
   * convex liquid), so projected Newton steps give the exact liquid. Solids
   * whose amount reaches zero leave; a solid below the liquid's tangent plane
   * enters. The result is certified when no solid and no liquid composition
   * lies below that plane. A failed attempt still adds its liquid column to
   * the pool, which speeds up column generation.
   */
  private polish(
    x: ArrayLike<number>,
    lv: Level,
    face: readonly number[],
    entries: readonly Entry[],
    addLiquid: (comp: ArrayLike<number>, g: number) => number,
    _reduced: (j: number) => number,
  ): { ok: true; entries: Entry[]; mu: Float64Array } | { ok: false } {
    const t = lv.t;
    const carrying = entries.filter((en) => en.amount > this.eps);
    const liquids = carrying.filter((en) => en.solid < 0);
    if (liquids.length === 0) return { ok: false };
    let lw = 0;
    const ymean = [0, 0, 0, 0];
    for (const l of liquids) {
      lw += l.amount;
      for (let e = 0; e < 4; e++) ymean[e]! += l.amount * l.comp[e]!;
    }
    for (let e = 0; e < 4; e++) ymean[e]! /= lw;
    // Far-apart liquid columns may be a genuine miscibility gap: not handled here.
    for (const l of liquids)
      if (
        Math.hypot(
          l.comp[0]! - ymean[0]!,
          l.comp[1]! - ymean[1]!,
          l.comp[2]! - ymean[2]!,
          l.comp[3]! - ymean[3]!,
        ) > 0.2
      )
        return { ok: false };

    let act = carrying.filter((en) => en.solid >= 0).map((en) => ({ j: en.solid, l: en.amount }));
    const comp = (j: number) => this.phases[j]!.composition;
    const z = [0, 0, 0, 0];
    const yv = new Float64Array(4);
    const lg = new Float64Array(4);
    const lh = new Float64Array(16);
    const muL = new Float64Array(4);
    const jac = new Float64Array(16);
    let sz = 0;
    let gLiq = 0;
    // H(z) = |z| G_L(z/|z|): dH/dz_e = mu_e (tangent plane of G_L at y) and
    // d2H/dz_e dz_f = (P^T hess P)_ef / |z| with P_kl = delta_kl - y_k.
    const evalAt = (): boolean => {
      for (let e = 0; e < 4; e++) z[e] = x[e]!;
      for (const a of act) {
        const c = comp(a.j);
        for (let e = 0; e < 4; e++) z[e]! -= a.l * c[e]!;
      }
      sz = 0;
      for (const e of face) {
        if (!(z[e]! > 0)) return false;
        sz += z[e]!;
      }
      yv.fill(0);
      for (const e of face) yv[e] = z[e]! / sz;
      gLiq = liquidEval(this.liquid, yv, t, lg, lh);
      let yg = 0;
      for (const k of face) yg += yv[k]! * lg[k]!;
      for (const e of face) muL[e] = gLiq + lg[e]! - yg;
      const ph = new Float64Array(16); // (hess P)_kf
      for (const k of face)
        for (const f of face) {
          let v = 0;
          for (const l of face) v += lh[k * 4 + l]! * ((l === f ? 1 : 0) - yv[l]!);
          ph[k * 4 + f] = v;
        }
      for (const e of face)
        for (const f of face) {
          let v = 0;
          for (const k of face) v += ((k === e ? 1 : 0) - yv[k]!) * ph[k * 4 + f]!;
          jac[e * 4 + f] = v / sz;
        }
      return true;
    };
    const objective = () => {
      let f = 0;
      for (const a of act) f += a.l * lv.solidG[a.j]!;
      return f + sz * gLiq;
    };
    const newton = (): boolean => {
      // The LP's grid liquid may leave an element at (or below) zero: shrink the solids first.
      const l0 = act.map((a) => a.l);
      let shrink = 1;
      while (!evalAt()) {
        shrink *= shrink === 1 ? 0.999 : 0.5;
        if (shrink < 1e-6) return false;
        act.forEach((a, p) => (a.l = shrink * l0[p]!));
      }
      let fCur = objective();
      const g = new Float64Array(3);
      const h = new Float64Array(9);
      const dir = new Float64Array(4);
      for (let it = 0; it < 50 && act.length > 0; it++) {
        const k = act.length;
        for (let p = 0; p < k; p++) {
          const cp = comp(act[p]!.j);
          let v = lv.solidG[act[p]!.j]!;
          for (const e of face) v -= muL[e]! * cp[e]!;
          g[p] = v;
          for (let q = 0; q < k; q++) {
            const cq = comp(act[q]!.j);
            let hv = 0;
            for (const e of face)
              for (const f of face)
                hv += 0.5 * cp[e]! * (jac[e * 4 + f]! + jac[f * 4 + e]!) * cq[f]!;
            h[p * k + q] = hv;
          }
        }
        solveSpd(h, g, k, dir);
        let slope = 0;
        for (let p = 0; p < k; p++) slope += dir[p]! * g[p]!;
        if (!(slope < 0)) {
          slope = 0;
          for (let p = 0; p < k; p++) {
            dir[p] = -g[p]!;
            slope -= g[p]! * g[p]!;
          }
        }
        if (slope > -1e-17) break;
        // Step bounds: amounts stay >= 0 (a solid may leave), the liquid stays positive.
        let alpha = 1;
        let leaving = -1;
        for (let p = 0; p < k; p++)
          if (dir[p]! < 0 && act[p]!.l + alpha * dir[p]! < 0) {
            alpha = -act[p]!.l / dir[p]!;
            leaving = p;
          }
        for (const e of face) {
          let dz = 0;
          for (let p = 0; p < k; p++) dz -= dir[p]! * comp(act[p]!.j)[e]!;
          if (dz < 0 && z[e]! + alpha * dz < 0.1 * z[e]!) {
            alpha = (-0.9 * z[e]!) / dz;
            leaving = -1;
          }
        }
        const saved = act.map((a) => a.l);
        let accepted = false;
        let gain = 0;
        for (let ls = 0; ls < 50; ls++) {
          act.forEach((a, p) => (a.l = Math.max(0, saved[p]! + alpha * dir[p]!)));
          if (evalAt()) {
            const fn = objective();
            if (fn <= fCur + 1e-4 * alpha * slope || (leaving >= 0 && fn < fCur)) {
              gain = fCur - fn;
              fCur = fn;
              accepted = true;
              break;
            }
          }
          alpha *= 0.5;
          leaving = -1;
        }
        if (!accepted) {
          act.forEach((a, p) => (a.l = saved[p]!));
          evalAt();
          break;
        }
        if (leaving >= 0) {
          act = act.filter((_, p) => p !== leaving);
          if (!evalAt()) return false;
        }
        if (gain < 1e-15) break;
      }
      act = act.filter((a) => a.l > this.eps);
      return evalAt();
    };

    for (let outer = 0; outer < 4; outer++) {
      if (!newton()) return { ok: false };
      const yl = [0, 0, 0, 0];
      for (const e of face) yl[e] = z[e]! / sz;
      const gl = liquidGibbs(this.liquid, yl, t);
      addLiquid(yl, gl);
      // Certificate: the liquid's tangent plane muL supports every solid on the face ...
      let worst = -1;
      let worstR = -CERT_TOL;
      let kkt = true;
      this.phases.forEach((p, j) => {
        for (let e = 0; e < 4; e++) if (p.composition[e]! > 0 && !face.includes(e)) return;
        let r = lv.solidG[j]!;
        for (const e of face) r -= muL[e]! * p.composition[e]!;
        // Active solids must sit on the liquid's tangent plane (converged Newton).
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
      if (worst >= 0) {
        // ... else that solid enters the assemblage (at most face size - 1 solids next to the liquid).
        if (act.length + 2 > face.length) return { ok: false };
        act.push({ j: worst, l: 0 });
        continue;
      }
      // ... and every liquid composition.
      const muFull = new Float64Array(4);
      for (const e of face) muFull[e] = muL[e]!;
      if (
        !this.liquidAbove(
          lv,
          muFull,
          face,
          face.reduce((acc, e) => acc | (1 << e), 0),
          yl,
        )
      )
        return { ok: false };
      const out: Entry[] = act.map((a) => ({
        solid: a.j,
        comp: comp(a.j),
        amount: a.l,
        g: lv.solidG[a.j]!,
      }));
      out.push({ solid: -1, comp: yl, amount: sz, g: gl });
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
 * Solve H d = -g for a small symmetric k×k matrix (row-major, k <= 3),
 * shifting the diagonal until the Cholesky factorisation succeeds.
 */
function solveSpd(h: Float64Array, g: Float64Array, k: number, out: Float64Array): void {
  let scale = 1e-12;
  for (let a = 0; a < k; a++) scale = Math.max(scale, Math.abs(h[a * k + a]!));
  const l = new Float64Array(9);
  const z = [0, 0, 0];
  let shift = 0;
  for (let attempt = 0; attempt < 40; attempt++) {
    let ok = true;
    for (let a = 0; a < k && ok; a++) {
      for (let b = 0; b <= a; b++) {
        let s = h[a * k + b]! + (a === b ? shift : 0);
        for (let c = 0; c < b; c++) s -= l[a * 3 + c]! * l[b * 3 + c]!;
        if (a === b) {
          if (!(s > 0)) {
            ok = false;
            break;
          }
          l[a * 3 + a] = Math.sqrt(s);
        } else l[a * 3 + b] = s / l[b * 3 + b]!;
      }
    }
    if (ok) {
      for (let a = 0; a < k; a++) {
        let s = -g[a]!;
        for (let c = 0; c < a; c++) s -= l[a * 3 + c]! * z[c]!;
        z[a] = s / l[a * 3 + a]!;
      }
      for (let a = k - 1; a >= 0; a--) {
        let s = z[a]!;
        for (let c = a + 1; c < k; c++) s -= l[c * 3 + a]! * out[c]!;
        out[a] = s / l[a * 3 + a]!;
      }
      return;
    }
    shift = shift === 0 ? scale * 1e-8 : shift * 10;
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
