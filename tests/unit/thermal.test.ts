import { describe, expect, it } from "vite-plus/test";
import { normalize, parseFormula, type Composition } from "../../src/domain/composition";
import { createRng } from "../../src/domain/rng";
import { createTruthModel, instanceSeeds, scenarioVariant } from "../../src/property/objective";
import { SCENARIOS, type ScenarioId } from "../../src/property/scenarios";
import { solveEquilibrium } from "../../src/thermodynamics/equilibrium";
import {
  computeSection,
  findInvariants,
  mixEndMembers,
  parseEndMember,
  regionAnchors,
} from "../../src/thermodynamics/section";
import {
  assemblageLabel,
  DEFAULT_LIQUID,
  liquidEval,
  liquidGibbs,
  solidGibbs,
  T_REF,
  type ThermalEquilibrium,
  type ThermalSystem,
} from "../../src/thermodynamics/thermal";

function randomComposition(rng: ReturnType<typeof createRng>, faceProb = 0.25): Composition {
  const e = [0, 0, 0, 0].map(() => -Math.log(1 - rng.next()));
  if (rng.next() < faceProb) e[rng.int(4)] = 0;
  return normalize(e);
}

/** Simplex grid of liquid compositions (independent of the solver's own grid). */
function grid(m: number): number[][] {
  const out: number[][] = [];
  for (let a = 0; a <= m; a++)
    for (let b = 0; a + b <= m; b++)
      for (let c = 0; a + b + c <= m; c++) out.push([a / m, b / m, c / m, (m - a - b - c) / m]);
  return out;
}
const CHECK_GRID = grid(30);

/**
 * Independent optimality check of a thermal equilibrium: mass balance, and no
 * solid or liquid (on a 30-grid) below the returned supporting plane.
 */
function certificateViolation(
  sys: ThermalSystem,
  x: Composition,
  t: number,
  eq: ThermalEquilibrium,
) {
  const mu = eq.chemicalPotential;
  const plane = (c: ArrayLike<number>) =>
    mu[0] * c[0]! + mu[1] * c[1]! + mu[2] * c[2]! + mu[3] * c[3]!;
  const onFace = (c: ArrayLike<number>) => [0, 1, 2, 3].every((e) => c[e]! === 0 || x[e]! > 0);
  let worst = 0;
  for (const p of sys.phases)
    if (onFace(p.composition)) worst = Math.min(worst, solidGibbs(p, t) - plane(p.composition));
  for (const y of CHECK_GRID)
    if (onFace(y)) worst = Math.min(worst, liquidGibbs(sys.liquid, y, t) - plane(y));
  // Mass balance.
  const sum = [0, 0, 0, 0];
  for (const p of eq.phases) {
    const c = p.kind === "solid" ? sys.phases[p.index]!.composition : p.composition;
    for (let e = 0; e < 4; e++) sum[e]! += p.atomic * c[e]!;
  }
  const residual = Math.max(...sum.map((v, e) => Math.abs(v - x[e]!)));
  return { worst, residual };
}

describe("thermal model", () => {
  it("solid Gibbs energy is g at T_REF and shifts with entropy", () => {
    expect(solidGibbs({ g: -0.5, s: 0.05 }, T_REF)).toBe(-0.5);
    expect(solidGibbs({ g: -0.5, s: 0.05 }, T_REF + 1000)).toBeCloseTo(-0.55, 12);
    expect(solidGibbs({ g: -0.5 }, 1200)).toBe(-0.5);
  });

  it("analytic liquid gradient and Hessian match finite differences", () => {
    const rng = createRng(7);
    const h = 1e-6;
    for (let trial = 0; trial < 20; trial++) {
      const y = Array.from(randomComposition(rng, 0));
      const t = 400 + 1000 * rng.next();
      const g = new Float64Array(4);
      const hs = new Float64Array(16);
      liquidEval(DEFAULT_LIQUID, y, t, g, hs);
      for (let e = 0; e < 4; e++) {
        const yp = y.slice();
        const ym = y.slice();
        yp[e]! += h;
        ym[e]! -= h;
        const fd =
          (liquidGibbs(DEFAULT_LIQUID, yp, t) - liquidGibbs(DEFAULT_LIQUID, ym, t)) / (2 * h);
        expect(g[e]).toBeCloseTo(fd, 5);
        const gp = new Float64Array(4);
        const gm = new Float64Array(4);
        liquidEval(DEFAULT_LIQUID, yp, t, gp);
        liquidEval(DEFAULT_LIQUID, ym, t, gm);
        for (let f = 0; f < 4; f++) {
          const fd2 = (gp[f]! - gm[f]!) / (2 * h);
          expect(Math.abs(hs[e * 4 + f]! - fd2)).toBeLessThan(1e-3 * Math.max(1, Math.abs(fd2)));
        }
      }
    }
  });

  it("at T_REF the thermal solver reproduces the fixed-T solid hull (S1)", () => {
    const model = createTruthModel(SCENARIOS.S1);
    const rng = createRng(11);
    for (let i = 0; i < 150; i++) {
      const x = randomComposition(rng);
      const eq = model.thermal!.solve(x, T_REF);
      expect(eq.phases.every((p) => p.kind === "solid")).toBe(true);
      const ref = solveEquilibrium(model.hull!, x);
      if (!ref.ok) throw new Error(ref.error);
      expect(eq.gibbs).toBeCloseTo(ref.value.gibbs, 9);
    }
  });

  it("the liquid is nowhere stable at T_REF in any scenario or random instance", () => {
    const ids: ScenarioId[] = ["S1", "S2", "S3", "S4", "S5", "S7"];
    const models = ids.map((id) => createTruthModel(SCENARIOS[id]));
    for (const id of ["S6", "S8"] as const)
      for (const seed of instanceSeeds(SCENARIOS[id], 0, 3)) {
        const v = scenarioVariant(SCENARIOS[id], seed);
        if (v.ok) models.push(createTruthModel(v.scenario));
      }
    for (const m of models) {
      for (const y of grid(12)) {
        const eq = m.thermal!.solve(y, T_REF);
        expect(eq.phases.some((p) => p.kind === "liquid")).toBe(false);
      }
    }
  });

  it("equilibria are certified: mass balance and no phase below the supporting plane", () => {
    const models = [createTruthModel(SCENARIOS.S7)];
    const v = scenarioVariant(SCENARIOS.S8, instanceSeeds(SCENARIOS.S8, 0, 1)[0]!);
    if (v.ok) models.push(createTruthModel(v.scenario));
    const rng = createRng(2024);
    for (const m of models) {
      for (let i = 0; i < 120; i++) {
        // Sulfide-rich compositions (the region the model is built for).
        const x = randomComposition(rng);
        const xs = normalize([x[0] * 0.6, x[1] * 0.3, x[2] * 0.3, 0.35 + x[3]]);
        const t = 300 + 50 * rng.int(25);
        const eq = m.thermal!.solve(xs, t);
        const { worst, residual } = certificateViolation(m.thermal!, xs, t, eq);
        expect(residual).toBeLessThan(1e-7);
        expect(worst).toBeGreaterThan(-1e-6);
      }
    }
  });

  it("certifies multi-liquid equilibria anywhere in the tetrahedron (S-poor, hot)", () => {
    const sys = createTruthModel(SCENARIOS.S7).thermal!;
    // Formerly missed: a liquid basin no grid minimum resolves, and two or
    // three coexisting liquids where column generation stalled.
    const cases: [number[], number][] = [
      [[0.388938, 0.565081, 0, 0.045981], 974.5],
      [[0.25945, 0.125329, 0.068795, 0.546426], 934.1],
      [[0.046939, 0.206475, 0.207831, 0.538755], 899.2],
      [[0.002947, 0.140788, 0.342113, 0.514152], 1182.4],
    ];
    const rng = createRng(31);
    for (let i = 0; i < 80; i++)
      cases.push([Array.from(randomComposition(rng)), 900 + 1100 * rng.next()]);
    for (const [c, t] of cases) {
      const x = normalize(c);
      const eq = sys.solve(x, t);
      const { worst, residual } = certificateViolation(sys, x, t, eq);
      expect(residual).toBeLessThan(1e-7);
      expect(worst).toBeGreaterThan(-1e-6);
    }
  });

  it("compounds melt: solid at low T, liquid at high T", () => {
    const sys = createTruthModel(SCENARIOS.S7).thermal!;
    for (const f of ["Li3PS4", "Li4GeS4", "Li2S", "GeS2"]) {
      const x = normalize(parseFormula(f));
      const low = sys.solve(x, 400);
      expect(low.phases).toHaveLength(1);
      expect(low.phases[0]!.kind).toBe("solid");
      const high = sys.solve(x, 2000);
      expect(high.phases.map((p) => p.kind)).toEqual(["liquid"]);
    }
  });

  it("S7: LGPS is stable only in a synthesis-temperature window", () => {
    const m = createTruthModel(SCENARIOS.S7);
    const lgps = normalize(parseFormula("Li10GeP2S12"));
    const label = (t: number) =>
      m.thermal!.solve(lgps, t).phases.map((p) => (p.kind === "solid" ? p.id : "L"));
    expect(label(400)).not.toEqual(["lgps"]);
    expect(label(800)).toEqual(["lgps"]);
    expect(label(1400)).toContain("L");
    expect(m.evaluate(lgps, 800)).toBeGreaterThan(m.evaluate(lgps, 400));
  });
});

describe("phase-diagram sections", () => {
  it("parses end members and mixes in formula units", () => {
    expect(parseEndMember(" Li3PS4 ").counts).toEqual([3, 1, 0, 4]);
    expect(() => parseEndMember("Xy2")).toThrow();
    expect(() => parseEndMember("")).toThrow();
    // 3 Li2S + 1 P2S5 = Li6P2S8 = 2 Li3PS4
    const x = mixEndMembers([parseEndMember("Li2S"), parseEndMember("P2S5")], [0.75, 0.25]);
    const ref = normalize([3, 1, 0, 4]);
    for (let e = 0; e < 4; e++) expect(x[e]).toBeCloseTo(ref[e]!, 12);
  });

  it("pseudo-binary T–x section: end members solid at low T, all liquid at high T", () => {
    const sys = createTruthModel(SCENARIOS.S7).thermal!;
    const g = computeSection(sys, {
      kind: "binary",
      members: [parseEndMember("Li3PS4"), parseEndMember("Li4GeS4")],
      tMin: 300,
      tMax: 2000,
      nx: 11,
      nt: 8,
    });
    expect(g.computed).toBe(g.total);
    expect(g.total).toBe(88);
    expect(Array.from(g.region).every((r) => r >= 0)).toBe(true);
    expect(g.names[g.region[0]!]).toBe("Li3PS4");
    expect(g.names[g.region[10]!]).toBe("Li4GeS4");
    // Top row: single liquid everywhere.
    for (let i = 0; i < 11; i++) expect(g.names[g.region[7 * 11 + i]!]).toBe("L");
    for (let i = 0; i < 11; i++) expect(g.liquid[7 * 11 + i]).toBeCloseTo(1, 9);
    const anchors = regionAnchors(g);
    expect(anchors).toHaveLength(g.names.length);
    for (const a of anchors) expect(g.region[a.j * g.width + a.i]).toBe(a.id);
  });

  it("pseudo-ternary isothermal section covers the triangle only", () => {
    const sys = createTruthModel(SCENARIOS.S1).thermal!;
    const g = computeSection(
      sys,
      {
        kind: "ternary",
        members: [parseEndMember("Li2S"), parseEndMember("P2S5"), parseEndMember("GeS2")],
        temperature: T_REF,
        n: 12,
      },
      (eq) => eq.phases.length,
    );
    expect(g.total).toBe((13 * 14) / 2);
    let used = 0;
    for (let j = 0; j <= 12; j++)
      for (let i = 0; i <= 12; i++) {
        const r = g.region[j * g.width + i]!;
        if (i + j > 12) expect(r).toBe(-1);
        else {
          expect(r).toBeGreaterThanOrEqual(0);
          used++;
        }
      }
    expect(used).toBe(g.total);
    // Corners are the end members themselves; no liquid at T_REF.
    expect(g.names[g.region[0]!]).toBe("Li2S");
    expect(g.names[g.region[12]!]).toBe("P2S5");
    expect(g.names[g.region[12 * g.width]!]).toBe("GeS2");
    expect(g.liquids.every((l) => l === 0)).toBe(true);
    expect(g.value[0]).toBe(1);
  });
  it("finds invariant reactions of a T–x section: balanced, at one temperature, resolution-independent", () => {
    const sys = createTruthModel(SCENARIOS.S7).thermal!;
    const section = (nx: number, nt: number) =>
      computeSection(sys, {
        kind: "binary",
        members: [parseEndMember("Li3PS4"), parseEndMember("Li4GeS4")],
        tMin: 300,
        tMax: 1500,
        nx,
        nt,
      });
    const g = section(41, 25);
    const inv = findInvariants(sys, g);
    expect(inv.length).toBeGreaterThanOrEqual(3);
    // LGPS forms from its neighbours in a solid-state reaction (S7's synthesis window).
    const lgps = inv.find((r) => r.reaction.endsWith("→ 2 Li10GeP2S12"));
    expect(lgps).toBeDefined();
    expect(lgps!.reaction).toBe("3 Li3PS4 + Li7PS6 + 2 Li2GeS3 → 2 Li10GeP2S12");
    expect(lgps!.t).toBeGreaterThan(600);
    expect(lgps!.t).toBeLessThan(800);
    for (const r of inv) {
      expect(r.i1).toBeGreaterThan(r.i0);
      // Mass balance in formula units (solid-only reactions carry coefficients).
      if (r.phases.every((p) => p.coefficient !== null)) {
        const sum = [0, 0, 0, 0];
        for (const p of r.phases) {
          const c = parseFormula(p.label);
          for (let e = 0; e < 4; e++) sum[e]! += p.side * p.coefficient! * c[e]!;
        }
        for (const v of sum) expect(Math.abs(v)).toBeLessThan(1e-9);
      }
      // The assemblage of a column on the line changes across t.
      const x = mixEndMembers(g.spec.members, [1 - r.i0 / 40, r.i0 / 40]);
      expect(assemblageLabel(sys.solve(x, r.t - 0.2), sys.phases)).not.toBe(
        assemblageLabel(sys.solve(x, r.t + 0.2), sys.phases),
      );
    }
    // Same reactions and temperatures on a finer grid.
    const fine = findInvariants(sys, section(61, 37));
    for (const r of inv) {
      const m = fine.find((f) => f.reaction === r.reaction);
      expect(m).toBeDefined();
      expect(Math.abs(m!.t - r.t)).toBeLessThan(0.1);
    }
  });

  it("finds the eutectic of a simple join and none in an isothermal section", () => {
    const sys = createTruthModel(SCENARIOS.S7).thermal!;
    const g = computeSection(sys, {
      kind: "binary",
      members: [parseEndMember("Li2S"), parseEndMember("GeS2")],
      tMin: 300,
      tMax: 1500,
      nx: 41,
      nt: 25,
    });
    const inv = findInvariants(sys, g);
    const eutectics = inv.filter((r) => r.phases.length === 3 && r.reaction.endsWith("→ L"));
    expect(eutectics.length).toBeGreaterThanOrEqual(2);
    const ternary = computeSection(sys, {
      kind: "ternary",
      members: [parseEndMember("Li2S"), parseEndMember("P2S5"), parseEndMember("GeS2")],
      temperature: 900,
      n: 10,
    });
    expect(findInvariants(sys, ternary)).toEqual([]);
  });
});
