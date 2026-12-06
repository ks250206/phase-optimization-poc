import { describe, expect, it } from "vite-plus/test";
import { charge, parseFormula } from "../../src/domain/composition";
import { createSearchDomain } from "../../src/domain/searchDomain";
import { computeReference } from "../../src/benchmark/reference";
import { summarize } from "../../src/benchmark/summary";
import { runToCompletion, type RunResult } from "../../src/benchmark/runner";
import { deserializeRun, serializeRun } from "../../src/benchmark/export";
import { drawRandomPhases, neutralStoichiometries } from "../../src/property/generator";
import { createTruthModel, instanceSeeds, scenarioVariant } from "../../src/property/objective";
import { SCENARIOS } from "../../src/property/scenarios";
import { buildRunConfigs, DEFAULT_CONFIG } from "../../src/app/state";

const S6 = SCENARIOS.S6;

describe("S6 random phase systems", () => {
  it("candidate compounds are charge-balanced and exactly representable on N = 100", () => {
    const pool = neutralStoichiometries();
    expect(pool.length).toBeGreaterThan(40);
    for (const s of pool) {
      expect(charge(s.counts)).toBe(0);
      for (const v of s.x) expect(Math.abs(v * 100 - Math.round(v * 100))).toBeLessThan(1e-9);
    }
  });

  it("is deterministic per seed and differs between seeds", () => {
    const a = scenarioVariant(S6, 3);
    const b = scenarioVariant(S6, 3);
    const c = scenarioVariant(S6, 4);
    expect(a.ok && b.ok && c.ok).toBe(true);
    if (!a.ok || !b.ok || !c.ok) return;
    expect(a.scenario.phases).toEqual(b.scenario.phases);
    expect(a.scenario.phases).not.toEqual(c.scenario.phases);
    expect(createTruthModel(a.scenario).fixtureHash).not.toBe(
      createTruthModel(c.scenario).fixtureHash,
    );
  });

  it("accepted instances pass the structural checks and move the optimum", () => {
    const d = createSearchDomain({ kind: "full", resolution: 100 });
    const optima = new Set<string>();
    for (let seed = 0; seed < 12; seed++) {
      const v = scenarioVariant(S6, seed);
      expect(v.ok).toBe(true);
      if (!v.ok) continue;
      const model = createTruthModel(v.scenario);
      const hull = model.hull!;
      expect(hull.degenerate).toBe(false);
      expect(hull.coverage).toBeCloseTo(1, 8);
      const stable = hull.stable.map((i) => hull.phases[i]!).filter((p) => p.synthetic);
      expect(stable.length).toBeGreaterThanOrEqual(2);
      expect(stable.some((p) => p.logSigma >= -4)).toBe(true);
      for (const p of v.scenario.phases) expect(() => parseFormula(p.formula)).not.toThrow();
      const ref = computeReference(d, model);
      optima.add(d.pointAt(ref.argmax[0]!).join());
    }
    expect(optima.size).toBeGreaterThanOrEqual(6);
  });

  it("draws 5–9 generated compounds per candidate system", () => {
    for (let s = 0; s < 20; s++) {
      const n = drawRandomPhases(s, 0).filter((p) => p.synthetic).length;
      expect(n).toBeGreaterThanOrEqual(5);
      expect(n).toBeLessThanOrEqual(9);
    }
  });
});

describe("instance per run", () => {
  it("instanceSeeds returns accepted seeds in order", () => {
    const seeds = instanceSeeds(SCENARIOS.S1, 0, 5);
    expect(seeds).toHaveLength(5);
    for (const s of seeds) expect(scenarioVariant(SCENARIOS.S1, s).ok).toBe(true);
    expect([...seeds].sort((a, b) => a - b)).toEqual(seeds);
  });

  it("run configs share one instance per run seed across algorithms", () => {
    const cfg = {
      ...DEFAULT_CONFIG,
      scenarioId: "S6" as const,
      scenarioSeed: 10,
      instancePerRun: true,
      seeds: 4,
      algorithms: ["sa", "bo"] as const,
    };
    const runs = buildRunConfigs({ ...cfg, algorithms: [...cfg.algorithms] });
    expect(runs).toHaveLength(8);
    const bySeed = new Map<number, Set<number>>();
    for (const r of runs) {
      const set = bySeed.get(r.runSeed) ?? new Set();
      set.add(r.scenarioSeed);
      bySeed.set(r.runSeed, set);
    }
    for (const set of bySeed.values()) expect(set.size).toBe(1);
    expect(new Set(runs.map((r) => r.scenarioSeed)).size).toBe(4);
    const fixed = buildRunConfigs({ ...cfg, algorithms: ["sa"], instancePerRun: false });
    expect(new Set(fixed.map((r) => r.scenarioSeed))).toEqual(new Set([10]));
  });

  it("regret uses each run's own f* and survives export", () => {
    const d = createSearchDomain({ kind: "full", resolution: 30 });
    const runs: RunResult[] = [];
    for (const seed of [1, 2, 3]) {
      const v = scenarioVariant(S6, seed);
      if (!v.ok) throw new Error(v.reason);
      const model = createTruthModel(v.scenario);
      const fStar = computeReference(d, model).best;
      const r = runToCompletion(
        {
          scenarioId: "S6",
          scenarioSeed: seed,
          domain: d.spec,
          optimizerId: "random",
          params: {},
          budget: 40,
          initialCount: 16,
          runSeed: seed,
        },
        d,
        model,
      );
      runs.push({ ...r, fStar });
    }
    const [s] = summarize(new Map([["random", runs]]), {
      checkpoint: 40,
      epsilon: 0.1,
      fStar: 1e9, // fallback must not be used when runs carry their own f*
    });
    expect(s!.medianRegret).toBeLessThan(10);
    for (const r of runs) expect(deserializeRun(serializeRun(r)).fStar).toBe(r.fStar);
  });
});
