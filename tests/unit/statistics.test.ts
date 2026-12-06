import { describe, expect, it } from "vite-plus/test";
import {
  bootstrapCi,
  holm,
  median,
  pairedBootstrap,
  quantile,
  regretAuc,
  regretTrace,
  timeToTarget,
  traceBands,
} from "../../src/benchmark/statistics";

describe("statistics", () => {
  it("quantiles and median", () => {
    expect(median([3, 1, 2])).toBe(2);
    expect(quantile([1, 2, 3, 4], 0.25)).toBeCloseTo(1.75, 12);
  });
  it("regret, AUC and time-to-target", () => {
    const r = regretTrace([-3, -2.5, -2.2, -2.2], -2.2);
    [0.8, 0.3, 0, 0].forEach((v, i) => expect(r[i]).toBeCloseTo(v, 12));
    expect(regretAuc(r)).toBeCloseTo((0.8 + 0.3) / 4, 12);
    expect(timeToTarget(r, 0.1)).toBe(3);
    expect(timeToTarget(r, 0.1, 2)).toBeNull();
  });
  it("bootstrap CI contains the median for constant data and is deterministic", () => {
    expect(bootstrapCi([1, 1, 1])).toEqual([1, 1]);
    const v = [1, 2, 3, 4, 5, 6, 7, 8, 9];
    expect(bootstrapCi(v)).toEqual(bootstrapCi(v));
  });
  it("paired bootstrap detects a consistent difference", () => {
    const a = Array.from({ length: 30 }, (_, i) => 1 + (i % 3) * 0.01);
    const b = Array.from({ length: 30 }, (_, i) => (i % 3) * 0.01);
    const r = pairedBootstrap(a, b);
    expect(r.diff).toBeCloseTo(1, 12);
    expect(r.p).toBeLessThan(0.01);
  });
  it("Holm correction", () => {
    const adj = holm([0.01, 0.04, 0.03]);
    expect(adj[0]).toBeCloseTo(0.03, 12);
    expect(adj[2]).toBeCloseTo(0.06, 12);
    expect(adj[1]).toBeCloseTo(0.06, 12);
  });
  it("trace bands", () => {
    const b = traceBands(
      [
        [1, 2],
        [3, 4],
        [5, 6],
      ],
      2,
    );
    expect(Array.from(b.median)).toEqual([3, 4]);
  });
});
