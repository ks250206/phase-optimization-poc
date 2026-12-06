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
import { expectedImprovement, extendGp, fitGp } from "../../src/optimizers/gp";
import { swapAcceptance } from "../../src/optimizers/pt";
import { potentiallyOptimal } from "../../src/optimizers/direct";
import { symmetricEigen } from "../../src/optimizers/common";

const s1 = SCENARIOS.S1;
const model = createTruthModel(s1);
const domain = createSearchDomain({ kind: "full", resolution: 30 });
const neutral = createSearchDomain({ ...SCENARIOS.S4.domain, resolution: 100 });
const s4model = createTruthModel(SCENARIOS.S4);
const thermalDomain = createSearchDomain({
  ...SCENARIOS.S7.domain,
  resolution: 60,
  temperature: { min: 400, max: 1200, levels: 5 },
});
const s7model = createTruthModel(SCENARIOS.S7);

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

    it(`${f.id}: searches composition and temperature (thermal domain)`, () => {
      const cfg = {
        ...config(f.id),
        scenarioId: "S7" as const,
        domain: thermalDomain.spec,
        budget: 32,
      };
      const r = runToCompletion(cfg, thermalDomain, s7model);
      const again = runToCompletion(cfg, thermalDomain, s7model);
      expect(r.invalidProposals).toBe(0);
      expect(r.levels).toBeDefined();
      expect(Array.from(r.levels!)).toEqual(Array.from(again.levels!));
      const seen = new Set<number>();
      for (let i = 0; i < 32; i++) {
        const p = [
          r.points[4 * i]!,
          r.points[4 * i + 1]!,
          r.points[4 * i + 2]!,
          r.points[4 * i + 3]!,
          r.levels![i]!,
        ];
        expect(thermalDomain.isValid(p)).toBe(true);
        // The oracle value is the thermal objective at that temperature.
        expect(r.truth[i]).toBe(
          s7model.evaluate(
            thermalDomain.compositionAt(thermalDomain.indexOf(p)),
            thermalDomain.temperatureAt(thermalDomain.indexOf(p)),
          ),
        );
        seen.add(p[4]!);
      }
      expect(seen.size).toBeGreaterThan(1);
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

describe("P1 optimizers and shared machinery", () => {
  it("registers CMA-ES, PSO, parallel tempering, DIRECT and MCTS", () => {
    const ids = OPTIMIZERS.map((o) => o.id);
    for (const id of ["cmaes", "pso", "pt", "direct", "mcts"]) expect(ids).toContain(id);
  });

  it("noise-free runs never re-measure a composition (known values are reused)", () => {
    for (const id of ["sa", "pso", "cmaes", "pt", "direct", "mcts", "greedy", "bo"] as const) {
      const r = runToCompletion({ ...config(id), budget: 150 }, domain, model);
      expect(r.duplicates, id).toBe(0);
    }
    // Disabling SA memoisation brings duplicates back (plain Metropolis chain).
    const plain = runToCompletion(
      { ...config("sa"), budget: 150, params: { memoize: false } },
      domain,
      model,
    );
    expect(plain.duplicates).toBeGreaterThan(0);
  });

  it("noisy runs may re-measure (memoisation is disabled)", () => {
    const s5 = createTruthModel(SCENARIOS.S5);
    for (const id of ["sa", "pt", "pso", "cmaes"] as const) {
      const r = runToCompletion({ ...config(id), scenarioId: "S5", budget: 120 }, domain, s5);
      expect(r.truth.length).toBe(120);
    }
  });

  it("replica-exchange swap acceptance follows min(1, exp((b_i - b_j)(f_j - f_i)))", () => {
    expect(swapAcceptance(10, 1, -3, -2)).toBe(1);
    expect(swapAcceptance(10, 1, -2, -3)).toBeCloseTo(Math.exp(-9), 12);
    expect(swapAcceptance(2, 2, -2, -3)).toBe(1);
  });

  it("DIRECT selects the potentially optimal simplices on the upper-right hull", () => {
    const items = [
      { size: 0.1, value: 1.0 }, // best value
      { size: 0.1, value: 0.5 }, // dominated in its size class
      { size: 0.2, value: 0.95 }, // on the hull
      { size: 0.3, value: 0.4 }, // below the hull
      { size: 0.5, value: 0.6 }, // largest: always potentially optimal
    ];
    expect(potentiallyOptimal(items).sort((a, b) => a - b)).toEqual([0, 2, 4]);
  });

  it("symmetric eigendecomposition reconstructs the matrix", () => {
    const a = [4, 1, 0.5, 1, 3, 0.2, 0.5, 0.2, 2];
    const { values, vectors } = symmetricEigen(a, 3);
    for (let i = 0; i < 3; i++)
      for (let j = 0; j < 3; j++) {
        let s = 0;
        for (let k = 0; k < 3; k++) s += vectors[i * 3 + k]! * values[k]! * vectors[j * 3 + k]!;
        expect(s).toBeCloseTo(a[i * 3 + j]!, 10);
      }
  });

  it("GP: Cholesky extension equals a full refit; subset sd is an upper bound", () => {
    const rng = createRng(11);
    const n = 40;
    const xs = new Float64Array(n * 3);
    const ys = new Float64Array(n);
    for (let i = 0; i < n; i++) {
      xs[3 * i] = rng.next() * 0.5;
      xs[3 * i + 1] = rng.next() * 0.3;
      xs[3 * i + 2] = rng.next() * 0.2;
      ys[i] = Math.sin(7 * xs[3 * i]!) - xs[3 * i + 1]!;
    }
    const hyper = { lengthscale: 0.15, noise: 1e-4 };
    const small = fitGp(xs.slice(0, 3 * 30), ys.slice(0, 30), hyper)!;
    const extended = extendGp(small, xs, ys)!;
    const full = fitGp(xs, ys, hyper)!;
    expect(extended.n).toBe(n);
    expect(extended.logMarginal).toBeCloseTo(full.logMarginal, 6);
    const k = new Float64Array(n);
    for (let t = 0; t < 50; t++) {
      const x = [rng.next() * 0.5, rng.next() * 0.3, rng.next() * 0.2];
      const a = extended.predict(x);
      const b = full.predict(x);
      expect(a.mean).toBeCloseTo(b.mean, 8);
      expect(a.sd).toBeCloseTo(b.sd, 8);
      full.predictMean(x, k);
      const k2 = Float64Array.from(k);
      const exact = full.sdFromK(k2);
      for (const m of [1, 4, 8, 16])
        expect(full.sdUpperFromK(k, m)).toBeGreaterThanOrEqual(exact - 1e-12);
      expect(full.sdUpperFromK(k, 8)).toBeLessThanOrEqual(full.sdUpperFromK(k, 1) + 1e-12);
    }
  });
});
