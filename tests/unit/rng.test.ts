import { describe, expect, it } from "vite-plus/test";
import { createRng, hash32 } from "../../src/domain/rng";

describe("seeded PRNG", () => {
  it("is deterministic and in [0,1)", () => {
    const a = createRng(42);
    const b = createRng(42);
    for (let i = 0; i < 1000; i++) {
      const x = a.next();
      expect(x).toBe(b.next());
      expect(x).toBeGreaterThanOrEqual(0);
      expect(x).toBeLessThan(1);
    }
  });
  it("has a reasonable mean and distinct streams", () => {
    const r = createRng(7);
    let s = 0;
    for (let i = 0; i < 20000; i++) s += r.next();
    expect(s / 20000).toBeCloseTo(0.5, 1);
    expect(createRng(1).next()).not.toBe(createRng(2).next());
    expect(hash32(1, 2, 3)).toBe(hash32(1, 2, 3));
    expect(hash32(1, 2, 3)).not.toBe(hash32(1, 2, 4));
  });
});
