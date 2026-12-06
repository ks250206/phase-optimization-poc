import { describe, expect, it } from "vite-plus/test";
import {
  enumerateSimplexGrid,
  fromCartesian,
  gridKey,
  keyToGrid,
  parseFormula,
  simplexGridCount,
  toCartesian,
} from "../../src/domain/composition";

describe("composition lattice", () => {
  it("has the exact grid counts from DESIGN §3", () => {
    expect(simplexGridCount(50)).toBe(23_426);
    expect(simplexGridCount(100)).toBe(176_851);
    expect(simplexGridCount(200)).toBe(1_373_701);
    expect(enumerateSimplexGrid(100).length / 4).toBe(176_851);
  });

  it("produces unique canonical keys in ascending order", () => {
    const n = 40;
    const g = enumerateSimplexGrid(n);
    let prev = -1;
    for (let p = 0; p < g.length; p += 4) {
      const k = [g[p]!, g[p + 1]!, g[p + 2]!, g[p + 3]!] as const;
      const key = gridKey(k, n);
      expect(key).toBeGreaterThan(prev);
      expect(keyToGrid(key, n)).toEqual(k);
      prev = key;
    }
  });

  it("represents LGPS exactly at N=100", () => {
    const lgps = parseFormula("Li10GeP2S12");
    expect(lgps).toEqual([10, 2, 1, 12]);
    expect(lgps.map((c) => (c / 25) * 100)).toEqual([40, 8, 4, 48]);
  });

  it("maps barycentric ↔ cartesian consistently", () => {
    const x = [0.4, 0.08, 0.04, 0.48] as const;
    const back = fromCartesian(toCartesian(x));
    for (let i = 0; i < 4; i++) expect(back[i]).toBeCloseTo(x[i], 12);
  });
});
