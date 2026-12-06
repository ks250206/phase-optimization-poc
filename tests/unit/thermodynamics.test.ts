import { describe, expect, it } from "vite-plus/test";
import { normalize, type Composition } from "../../src/domain/composition";
import { createRng } from "../../src/domain/rng";
import { solveEquilibrium } from "../../src/thermodynamics/equilibrium";
import { computeLowerHull } from "../../src/thermodynamics/hull";
import { BASE_PHASES, buildPhases, type PhaseDef } from "../../src/thermodynamics/phase";

const ELEMENTS: PhaseDef[] = [
  { id: "Li", formula: "Li", g: 0, logSigma: -10, volume: 1 },
  { id: "P", formula: "P", g: 0, logSigma: -10, volume: 1 },
  { id: "Ge", formula: "Ge", g: 0, logSigma: -10, volume: 1 },
  { id: "S", formula: "S", g: 0, logSigma: -10, volume: 1 },
];

function randomComposition(rng: ReturnType<typeof createRng>): Composition {
  const e = [0, 0, 0, 0].map(() => -Math.log(1 - rng.next()));
  return normalize(e);
}

function solveLeastSquares(cols: Composition[], x: Composition): number[] | null {
  const m = cols.length;
  const a: number[][] = [];
  const b: number[] = [];
  for (let i = 0; i < m; i++) {
    a.push([]);
    for (let j = 0; j < m; j++) a[i]!.push(cols[i]!.reduce((s, v, e) => s + v * cols[j]![e]!, 0));
    b.push(cols[i]!.reduce((s, v, e) => s + v * x[e]!, 0));
  }
  for (let c = 0; c < m; c++) {
    let piv = c;
    for (let r = c + 1; r < m; r++) if (Math.abs(a[r]![c]!) > Math.abs(a[piv]![c]!)) piv = r;
    if (Math.abs(a[piv]![c]!) < 1e-14) return null;
    [a[c], a[piv]] = [a[piv]!, a[c]!];
    [b[c], b[piv]] = [b[piv]!, b[c]!];
    for (let r = 0; r < m; r++) {
      if (r === c) continue;
      const f = a[r]![c]! / a[c]![c]!;
      for (let k = c; k < m; k++) a[r]![k]! -= f * a[c]![k]!;
      b[r]! -= f * b[c]!;
    }
  }
  return b.map((v, i) => v / a[i]![i]!);
}

/** Independent check: minimum energy over all feasible phase subsets of size 1–4. */
function bruteForceGeq(defs: readonly PhaseDef[], x: Composition): number {
  const phases = buildPhases(defs);
  const n = phases.length;
  let best = Infinity;
  const rec = (start: number, chosen: number[]) => {
    if (chosen.length > 0) {
      const cols = chosen.map((i) => phases[i]!.composition);
      const lam = solveLeastSquares(cols, x);
      if (lam && lam.every((l) => l >= -1e-10)) {
        const res = [0, 1, 2, 3].map(
          (e) => cols.reduce((s, c, k) => s + lam[k]! * c[e]!, 0) - x[e]!,
        );
        if (Math.max(...res.map(Math.abs)) < 1e-9) {
          best = Math.min(
            best,
            lam.reduce((s, l, k) => s + l * phases[chosen[k]!]!.g, 0),
          );
        }
      }
    }
    if (chosen.length === 4) return;
    for (let i = start; i < n; i++) rec(i + 1, [...chosen, i]);
  };
  rec(0, []);
  return best;
}

describe("lower hull and equilibrium", () => {
  const hull = computeLowerHull(buildPhases(BASE_PHASES));

  it("base fixture is non-degenerate and covers the simplex", () => {
    expect(hull.degenerate).toBe(false);
    expect(hull.coverage).toBeCloseTo(1, 10);
    expect(hull.facets.length).toBeGreaterThan(4);
  });

  it("pure endpoints return the elemental phase", () => {
    const ids = ["Li", "P", "Ge", "S"];
    for (let e = 0; e < 4; e++) {
      const x = [0, 0, 0, 0] as number[];
      x[e] = 1;
      const r = solveEquilibrium(hull, x as unknown as Composition);
      expect(r.ok).toBe(true);
      if (!r.ok) return;
      expect(r.value.fractions).toHaveLength(1);
      expect(r.value.fractions[0]!.id).toBe(ids[e]);
      expect(r.value.gibbs).toBeCloseTo(0, 12);
    }
  });

  it("four-corner fixture gives barycentric fractions and exact G_eq", () => {
    const defs = ELEMENTS.map((p, i) => ({ ...p, g: [-0.1, -0.2, -0.3, -0.4][i]! }));
    const h = computeLowerHull(buildPhases(defs));
    expect(h.facets).toHaveLength(1);
    const x: Composition = [0.1, 0.2, 0.3, 0.4];
    const r = solveEquilibrium(h, x);
    expect(r.ok).toBe(true);
    if (!r.ok) return;
    r.value.fractions.forEach((f, i) => expect(f.atomic).toBeCloseTo(x[i]!, 12));
    expect(r.value.gibbs).toBeCloseTo(-(0.01 + 0.04 + 0.09 + 0.16), 12);
  });

  it("analytical binary tie-line and ternary tie-triangle", () => {
    const defs = [...ELEMENTS, { id: "ls", formula: "Li2S", g: -0.9, logSigma: -9, volume: 1 }];
    const h = computeLowerHull(buildPhases(defs));
    // Halfway between Li2S (2/3,0,0,1/3) and S: x = (1/3,0,0,2/3)
    const r = solveEquilibrium(h, [1 / 3, 0, 0, 2 / 3]);
    expect(r.ok).toBe(true);
    if (!r.ok) return;
    expect(r.value.fractions.map((f) => f.id)).toEqual(["S", "ls"]);
    expect(r.value.fractions[1]!.atomic).toBeCloseTo(0.5, 12);
    expect(r.value.gibbs).toBeCloseTo(-0.45, 12);
    // Ternary Li2S–P–S triangle centroid
    const c = [0, 1, 2, 3].map(
      (e) => ([2 / 3, 0, 0, 1 / 3][e]! + [0, 1, 0, 0][e]! + [0, 0, 0, 1][e]!) / 3,
    );
    const t = solveEquilibrium(h, c as unknown as Composition);
    expect(t.ok).toBe(true);
    if (!t.ok) return;
    expect(t.value.fractions.map((f) => f.id)).toEqual(["P", "S", "ls"]);
    t.value.fractions.forEach((f) => expect(f.atomic).toBeCloseTo(1 / 3, 12));
    expect(t.value.gibbs).toBeCloseTo(-0.3, 12);
  });

  it("10,000 seeded compositions satisfy mass balance, support and duality", () => {
    const rng = createRng(2024);
    for (let t = 0; t < 10_000; t++) {
      const x = randomComposition(rng);
      const r = solveEquilibrium(hull, x);
      expect(r.ok).toBe(true);
      if (!r.ok) return;
      const eq = r.value;
      expect(eq.fractions.length).toBeLessThanOrEqual(4);
      expect(eq.fractions.every((f) => f.atomic >= 0)).toBe(true);
      expect(Math.abs(eq.fractions.reduce((s, f) => s + f.atomic, 0) - 1)).toBeLessThan(1e-12);
      expect(eq.residual).toBeLessThanOrEqual(1e-8);
      expect(eq.dualityGap).toBeLessThanOrEqual(1e-8);
      // Support inequality for every phase
      const mu = eq.chemicalPotential;
      for (const ph of hull.phases) {
        const plane = ph.composition.reduce((s, c, e) => s + c * mu[e]!, 0);
        expect(ph.g - plane).toBeGreaterThanOrEqual(-1e-9);
      }
    }
  });

  it("G_eq is convex", () => {
    const rng = createRng(77);
    for (let t = 0; t < 2000; t++) {
      const x = randomComposition(rng);
      const y = randomComposition(rng);
      const a = rng.next();
      const z = x.map((v, e) => a * v + (1 - a) * y[e]!) as unknown as Composition;
      const g = (c: Composition) => {
        const r = solveEquilibrium(hull, c);
        if (!r.ok) throw new Error(r.error);
        return r.value.gibbs;
      };
      expect(g(z)).toBeLessThanOrEqual(a * g(x) + (1 - a) * g(y) + 1e-9);
    }
  });

  it("G_eq is continuous across shared facet boundaries", () => {
    const rng = createRng(5);
    for (let t = 0; t < 2000; t++) {
      const x = randomComposition(rng);
      const r = solveEquilibrium(hull, x);
      if (!r.ok) throw new Error(r.error);
      // every facet that contains x (within tolerance) gives the same G
      for (const f of hull.facets) {
        const lam = [0, 1, 2, 3].map((k) =>
          [0, 1, 2, 3].reduce((s, e) => s + f.inverse[k * 4 + e]! * x[e]!, 0),
        );
        if (Math.min(...lam) < -1e-9) continue;
        const g = f.mu.reduce((s, m, e) => s + m * x[e]!, 0);
        expect(g).toBeCloseTo(r.value.gibbs, 9);
      }
    }
  });

  it("excludes metastable phases and reports E_hull", () => {
    const defs = [
      ...ELEMENTS,
      { id: "ls", formula: "Li2S", g: -0.9, logSigma: -9, volume: 1 },
      { id: "meta", formula: "Li4S2", g: -0.85, logSigma: -1, volume: 1 }, // same composition, higher g
      { id: "above", formula: "LiS", g: -0.5, logSigma: -1, volume: 1 },
    ];
    const h = computeLowerHull(buildPhases(defs));
    const ids = h.stable.map((i) => h.phases[i]!.id);
    expect(ids).not.toContain("meta");
    expect(ids).not.toContain("above");
    const above = h.phases.findIndex((p) => p.id === "above");
    // LiS = (1/2, 1/2 S): hull between Li2S and S at x_Li=0.5 is -0.675
    expect(h.eHull[above]).toBeCloseTo(0.175, 9);
    expect(h.diagnostics.some((d) => d.kind === "duplicate-composition")).toBe(true);
  });

  it("degenerate (five-phase coplanar) fixture produces a diagnostic", () => {
    // Li2S at exactly the energy of the Li–S tie-line plane extended… use a
    // coplanar centre point in the elemental tetrahedron with linear energy.
    const defs = [
      ...ELEMENTS.map((p, i) => ({ ...p, g: [-0.1, -0.2, -0.3, -0.4][i]! })),
      { id: "centre", formula: "LiPGeS", g: -0.25, logSigma: -5, volume: 1 },
    ];
    const h = computeLowerHull(buildPhases(defs));
    expect(h.degenerate).toBe(true);
    expect(h.diagnostics.some((d) => d.kind === "degenerate-facet")).toBe(true);
  });

  it("matches independent enumeration of feasible phase subsets", () => {
    const rng = createRng(11);
    for (let t = 0; t < 60; t++) {
      const x = randomComposition(rng);
      const r = solveEquilibrium(hull, x);
      if (!r.ok) throw new Error(r.error);
      expect(r.value.gibbs).toBeCloseTo(bruteForceGeq(BASE_PHASES, x), 9);
    }
  });
});
