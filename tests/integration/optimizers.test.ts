import { describe, expect, it } from "vite-plus/test";
import { createSearchDomain } from "../../src/domain/searchDomain";
import { createRng } from "../../src/domain/rng";
import { computeReference } from "../../src/benchmark/reference";
import {
  FLAG_DUPLICATE,
  FLAG_FAILED,
  FLAG_INITIAL,
  initialDesign,
  runToCompletion,
  type RunConfig,
} from "../../src/benchmark/runner";
import { createTruthModel } from "../../src/property/objective";
import { SCENARIOS } from "../../src/property/scenarios";
import { OPTIMIZERS } from "../../src/optimizers/registry";
import { saAcceptance, saTemperature } from "../../src/optimizers/sa";
import { SobolSequence, unitToSimplexWeights } from "../../src/optimizers/sobol";
import { expectedImprovement } from "../../src/optimizers/gp";

const s1 = SCENARIOS.S1;
const model = createTruthModel(s1);
const domain = createSearchDomain({ kind: "full", resolution: 30 });
const neutral = createSearchDomain({ ...SCENARIOS.S4.domain, resolution: 100 });
const s4model = createTruthModel(SCENARIOS.S4);

const config = (id: RunConfig["optimizerId"], over: Partial<RunConfig> = {}): RunConfig => ({
  scenarioId: "S1",
  scenarioSeed: 0,
  domain: domain.spec,
  optimizerId: id,
  params: id === "bo" ? { candidates: 128, localCandidates: 32 } : {},
  budget: 48,
  initialCount: 16,
  runSeed: 3,
  ...over,
});

describe("all MVP optimizers", () => {
  it("includes SA and BO (mandatory)", () => {
    const ids = OPTIMIZERS.map((o) => o.id);
    for (const id of ["random", "sobol", "greedy", "sa", "de", "ga", "bo"])
      expect(ids).toContain(id);
  });

  for (const f of OPTIMIZERS) {
    it(`${f.id}: never exceeds budget, never sends invalid points, deterministic`, () => {
      const a = runToCompletion(config(f.id), domain, model);
      const b = runToCompletion(config(f.id), domain, model);
      expect(a.truth.length).toBe(48);
      expect(Number.isNaN(a.truth[47]!)).toBe(false);
      expect(a.invalidProposals).toBe(0);
      for (let i = 0; i < 48; i++) {
        const p = [
          a.points[4 * i]!,
          a.points[4 * i + 1]!,
          a.points[4 * i + 2]!,
          a.points[4 * i + 3]!,
        ];
        expect(domain.isValid(p)).toBe(true);
      }
      expect(Array.from(a.points)).toEqual(Array.from(b.points));
      // shared initial design counts against budget
      for (let i = 0; i < 16; i++) expect(a.flags[i]! & FLAG_INITIAL).toBeTruthy();
      expect(a.flags[16]! & FLAG_INITIAL).toBe(0);
      // best-so-far is monotone
      for (let i = 1; i < 48; i++)
        expect(a.bestTrue[i]!).toBeGreaterThanOrEqual(a.bestTrue[i - 1]!);
    });

    it(`${f.id}: works on the charge-neutral bounded domain`, () => {
      const r = runToCompletion(
        { ...config(f.id), scenarioId: "S4", domain: neutral.spec, budget: 40 },
        neutral,
        s4model,
      );
      for (let i = 0; i < 40; i++) {
        const p = [
          r.points[4 * i]!,
          r.points[4 * i + 1]!,
          r.points[4 * i + 2]!,
          r.points[4 * i + 3]!,
        ];
        expect(neutral.isValid(p)).toBe(true);
      }
    });
  }

  it("shares the same initial design across optimizers for a run seed", () => {
    const a = runToCompletion(config("sa"), domain, model);
    const b = runToCompletion(config("bo"), domain, model);
    expect(Array.from(a.points.slice(0, 64))).toEqual(Array.from(b.points.slice(0, 64)));
    expect(initialDesign(domain, 16, 3)).toHaveLength(16);
    expect(new Set(initialDesign(domain, 16, 3).map((p) => p.join())).size).toBe(16);
  });

  it("counts duplicate requests against the budget", () => {
    const r = runToCompletion({ ...config("sa"), budget: 200 }, domain, model);
    let dup = 0;
    for (let i = 0; i < 200; i++) if (r.flags[i]! & FLAG_DUPLICATE) dup++;
    expect(dup).toBe(r.duplicates);
    expect(r.uniquePoints + r.duplicates).toBe(200);
  });

  it("noisy scenario: failures consume budget and noise is independent of the optimizer stream", () => {
    const s5 = createTruthModel(SCENARIOS.S5);
    const a = runToCompletion({ ...config("random"), scenarioId: "S5", budget: 200 }, domain, s5);
    let failed = 0;
    for (let i = 0; i < 200; i++) if (a.flags[i]! & FLAG_FAILED) failed++;
    expect(failed).toBe(a.failures);
    expect(failed).toBeGreaterThan(0);
    // initial design observations are identical across optimizers (same noise seeds)
    const b = runToCompletion({ ...config("greedy"), scenarioId: "S5", budget: 32 }, domain, s5);
    for (let i = 0; i < 16; i++) {
      if (Number.isNaN(a.observed[i]!)) expect(Number.isNaN(b.observed[i]!)).toBe(true);
      else expect(b.observed[i]).toBe(a.observed[i]);
    }
  });
});

describe("reference", () => {
  it("matches brute force over the lattice", () => {
    const ref = computeReference(domain, model);
    let best = -Infinity;
    for (let i = 0; i < domain.size; i++)
      best = Math.max(best, model.evaluate(domain.compositionAt(i)));
    expect(ref.best).toBe(best);
    expect(ref.argmax.length).toBeGreaterThan(0);
  });

  it("finds LGPS as the S1 optimum on N=100", () => {
    const d = createSearchDomain({ kind: "full", resolution: 100 });
    const ref = computeReference(d, model);
    expect(d.pointAt(ref.argmax[0]!)).toEqual([40, 8, 4, 48]);
    expect(ref.best).toBeCloseTo(-2.2, 12);
  });
});

describe("algorithm rules", () => {
  it("SA cooling schedule and Metropolis acceptance", () => {
    expect(saTemperature(1, 0.01, 0, 100)).toBeCloseTo(1, 12);
    expect(saTemperature(1, 0.01, 99, 100)).toBeCloseTo(0.01, 12);
    expect(saAcceptance(1, 0, 0.1)).toBe(1);
    expect(saAcceptance(0, 1, 1)).toBeCloseTo(Math.exp(-1), 12);
    expect(saAcceptance(0, 1, 0)).toBe(0);
  });

  it("EI matches the closed form and degenerates to max(0,d)", () => {
    expect(expectedImprovement(1, 0, 0.5, 0)).toBeCloseTo(0.5, 12);
    expect(expectedImprovement(0, 0, 0.5, 0)).toBe(0);
    // d=0 => EI = s * phi(0)
    expect(expectedImprovement(0.5, 2, 0.5, 0)).toBeCloseTo(2 / Math.sqrt(2 * Math.PI), 6);
  });

  it("Sobol points are low-discrepancy and map to the simplex", () => {
    const s = new SobolSequence(3, null);
    const first = [s.next(), s.next(), s.next()];
    expect(first[0]).toEqual([0, 0, 0]);
    expect(first[1]).toEqual([0.5, 0.5, 0.5]);
    const w = unitToSimplexWeights([0.2, 0.9, 0.5]);
    expect(w.reduce((a, b) => a + b, 0)).toBeCloseTo(1, 12);
    expect(w.every((v) => v >= 0)).toBe(true);
    const rng = createRng(1);
    const t = new SobolSequence(2, rng);
    for (let i = 0; i < 100; i++) t.next().forEach((u) => expect(u >= 0 && u < 1).toBe(true));
  });

  it("optimizers cannot reach the truth model through the domain", () => {
    const keys = Object.keys(domain);
    for (const k of ["evaluate", "hull", "scenario", "field", "phases"])
      expect(keys).not.toContain(k);
  });
});
