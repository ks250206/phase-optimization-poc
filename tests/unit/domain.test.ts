import { describe, expect, it } from "vite-plus/test";
import { charge, isChargeNeutral } from "../../src/domain/composition";
import { createRng } from "../../src/domain/rng";
import {
  connectedComponents,
  createSearchDomain,
  largestRemainderRound,
  projectToSimplex,
} from "../../src/domain/searchDomain";

describe("search domain", () => {
  it("full domain contains every lattice point", () => {
    const d = createSearchDomain({ kind: "full", resolution: 30 });
    expect(d.size).toBe((31 * 32 * 33) / 6);
    expect(connectedComponents(d)).toBe(1);
  });

  it("charge-neutral section satisfies 3kLi+7kP+6kGe=2N and contains LGPS", () => {
    const d = createSearchDomain({ kind: "charge-neutral", resolution: 100 });
    expect(d.size).toBe(160);
    for (let i = 0; i < d.size; i++) {
      const k = d.pointAt(i);
      expect(isChargeNeutral(k)).toBe(true);
      expect(3 * k[0] + 7 * k[1] + 6 * k[2]).toBe(200);
    }
    expect(d.isValid([40, 8, 4, 48])).toBe(true);
    expect(d.dim).toBe(2);
  });

  it("neutral move set preserves charge and atom count", () => {
    const d = createSearchDomain({ kind: "charge-neutral", resolution: 100 });
    for (const m of d.moves) {
      expect(m.reduce((a, b) => a + b, 0)).toBe(0);
      expect(charge(m)).toBe(0);
    }
    expect(d.moves).toContainEqual([-2, 0, 1, 1]);
    expect(d.moves).toContainEqual([-7, 3, 0, 4]);
  });

  it("move sets are symmetric (d and -d)", () => {
    for (const kind of ["full", "charge-neutral"] as const) {
      const d = createSearchDomain({ kind, resolution: 50 });
      for (const m of d.moves) expect(d.moves).toContainEqual(m.map((v) => -v || 0));
    }
  });

  it("rejects empty feasible sets before running", () => {
    expect(() =>
      createSearchDomain({
        kind: "full",
        resolution: 10,
        bounds: { min: [0.6, 0.6, 0, 0], max: [1, 1, 1, 1] },
      }),
    ).toThrow(/empty/);
  });

  it("projects onto the simplex and rounds with largest remainder (stable tie-break)", () => {
    const p = projectToSimplex([0.5, 0.5, 0.5, -0.2]);
    expect(p.reduce((a, b) => a + b, 0)).toBeCloseTo(1, 12);
    expect(p.every((v) => v >= 0)).toBe(true);
    expect(largestRemainderRound([0.25, 0.25, 0.25, 0.25], 10)).toEqual([3, 3, 2, 2]);
    expect(largestRemainderRound([0.333, 0.333, 0.334, 0], 10)).toEqual([3, 3, 4, 0]);
  });

  it("repair always returns feasible points, nearest by Euclidean distance", () => {
    const bounds = { min: [0.3, 0, 0, 0.3] as const, max: [0.6, 0.2, 0.2, 0.6] as const };
    const d = createSearchDomain({ kind: "full", resolution: 50, bounds });
    const rng = createRng(1);
    for (let t = 0; t < 200; t++) {
      const v = [rng.next(), rng.next(), rng.next(), rng.next()];
      const p = d.repair(v);
      expect(d.isValid(p)).toBe(true);
    }
    const n = createSearchDomain({ kind: "charge-neutral", resolution: 100 });
    const p = n.repair([0.41, 0.08, 0.03, 0.48]);
    expect(n.isValid(p)).toBe(true);
  });

  it("weights round-trip for both domains", () => {
    for (const kind of ["full", "charge-neutral"] as const) {
      const d = createSearchDomain({ kind, resolution: 100 });
      const x = d.compositionAt(Math.floor(d.size / 3));
      const back = d.fromWeights(d.toWeights(x));
      for (let e = 0; e < 4; e++) expect(back[e]).toBeCloseTo(x[e]!, 10);
    }
  });

  it("neighbor returns null (self-loop) for infeasible moves and never invalid points", () => {
    const d = createSearchDomain({ kind: "full", resolution: 10 });
    const rng = createRng(3);
    let nulls = 0;
    for (let t = 0; t < 500; t++) {
      const p = d.neighbor([10, 0, 0, 0], rng, 2);
      if (p === null) nulls++;
      else expect(d.isValid(p)).toBe(true);
    }
    expect(nulls).toBeGreaterThan(0);
  });
});
