import type { GridPoint } from "../domain/composition";
import type { Rng } from "../domain/rng";
import type { SearchDomain } from "../domain/searchDomain";
import { VisitedSet, type Observation, type Optimizer, type OptimizerFactory } from "./types";

/**
 * Sobol direction numbers (Joe & Kuo, new-joe-kuo-6.21201) for dimensions 1–3.
 * dim 1: van der Corput; dim 2: s=1,a=0,m=[1]; dim 3: s=2,a=1,m=[1,3].
 */
const BITS = 32;
function directionNumbers(dim: number): Uint32Array[] {
  const out: Uint32Array[] = [];
  const v1 = new Uint32Array(BITS);
  for (let i = 0; i < BITS; i++) v1[i] = (1 << (31 - i)) >>> 0;
  out.push(v1);
  const params: { s: number; a: number; m: number[] }[] = [
    { s: 1, a: 0, m: [1] },
    { s: 2, a: 1, m: [1, 3] },
  ];
  for (let d = 1; d < dim; d++) {
    const { s, a, m } = params[d - 1]!;
    const v = new Uint32Array(BITS);
    for (let i = 0; i < s; i++) v[i] = (m[i]! << (31 - i)) >>> 0;
    for (let i = s; i < BITS; i++) {
      let x = (v[i - s]! ^ (v[i - s]! >>> s)) >>> 0;
      for (let k = 1; k < s; k++) {
        if ((a >>> (s - 1 - k)) & 1) x = (x ^ v[i - k]!) >>> 0;
      }
      v[i] = x;
    }
    out.push(v);
  }
  return out;
}

/** Gray-code Sobol generator with a seeded random digital shift (XOR scrambling). */
export class SobolSequence {
  private readonly v: Uint32Array[];
  private readonly x: Uint32Array;
  private readonly shift: Uint32Array;
  private index = 0;
  readonly dim: number;
  constructor(dim: number, rng: Rng | null) {
    this.dim = dim;
    if (dim < 1 || dim > 3) throw new Error("SobolSequence supports 1–3 dimensions");
    this.v = directionNumbers(dim);
    this.x = new Uint32Array(dim);
    this.shift = new Uint32Array(dim);
    if (rng) for (let d = 0; d < dim; d++) this.shift[d] = rng.nextU32();
  }
  next(): number[] {
    const out: number[] = [];
    for (let d = 0; d < this.dim; d++) out.push(((this.x[d]! ^ this.shift[d]!) >>> 0) / 4294967296);
    // advance (Gray code: flip the direction number of the lowest zero bit of index)
    let c = 0;
    let i = this.index;
    while (i & 1) {
      i >>>= 1;
      c++;
    }
    for (let d = 0; d < this.dim; d++) this.x[d] = (this.x[d]! ^ this.v[d]![c]!) >>> 0;
    this.index++;
    return out;
  }
}

/** Map u in [0,1)^d to uniform barycentric weights on the d-simplex (sorted spacings). */
export function unitToSimplexWeights(u: readonly number[]): number[] {
  const s = [...u].sort((a, b) => a - b);
  const w: number[] = [s[0]!];
  for (let i = 1; i < s.length; i++) w.push(s[i]! - s[i - 1]!);
  w.push(1 - s[s.length - 1]!);
  return w;
}

class SobolSearch implements Optimizer {
  private visited!: VisitedSet;
  private seq!: SobolSequence;
  private domain!: SearchDomain;
  private rng!: Rng;
  private resamples = 0;
  private fallbacks = 0;
  initialize(domain: SearchDomain, initial: readonly Observation[], rng: Rng): void {
    this.domain = domain;
    this.rng = rng;
    this.visited = new VisitedSet(domain);
    // One extra dimension for the normalised temperature when the domain has an axis.
    this.seq = new SobolSequence(domain.dim + (domain.temperature ? 1 : 0), rng.fork(1));
    for (const o of initial) this.visited.add(o.point);
  }
  ask(): GridPoint {
    for (let attempt = 0; attempt < 64; attempt++) {
      const u = this.seq.next();
      const w = unitToSimplexWeights(u.slice(0, this.domain.dim));
      if (this.domain.temperature) w.push(u[this.domain.dim]!);
      const p = this.domain.decode(w);
      if (!this.visited.has(p) || this.visited.full) return p;
      this.resamples++;
    }
    this.fallbacks++;
    return this.visited.sampleUnvisited(this.rng);
  }
  tell(o: Observation): void {
    this.visited.add(o.point);
  }
  diagnostics() {
    return { resamples: this.resamples, fallbacks: this.fallbacks };
  }
}

export const sobolFactory: OptimizerFactory = {
  id: "sobol",
  label: "Sobol (quasi-random)",
  short: "SOB",
  version: "1.0.0",
  priority: "P0",
  description:
    "Digitally shifted Sobol sequence mapped to the simplex by sorted spacings, then rounded/repaired to the lattice; duplicates are skipped (counted).",
  defaults: {},
  paramSpecs: [],
  create: () => new SobolSearch(),
};
