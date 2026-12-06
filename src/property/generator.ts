import { createRng, hash32, type Rng } from "../domain/rng";
import { normalize } from "../domain/composition";
import type { PhaseDef } from "../thermodynamics/phase";

/**
 * Random synthetic phase systems (scenario S6). Every instance seed yields a
 * different set of line compounds: their number, stoichiometry, formation
 * energy, conductivity and relative volume are all drawn from the seed, so the
 * location and shape of the optimum change between instances. All values are
 * invented; nothing here describes the real Li–P–Ge–S system.
 *
 * Compounds are drawn from charge-balanced Li(+1)/P(+5)/Ge(+4)/S(−2)
 * stoichiometries (sulfide-like, on the Li2S–P2S5–GeS2 plane) whose formula
 * unit has 5, 10, 20, 25 or 50 atoms, so every compound is exactly representable
 * on the N = 100 / 200 / 400 lattices. Energies are drawn relative to the
 * binary reference line (lever rule over Li2S, P2S5, GeS2) so that a varying
 * subset becomes stable.
 */

const ATOM_TOTALS = [5, 10, 20, 25, 50];
const MIN_SEPARATION = 0.03;

interface Stoichiometry {
  readonly counts: readonly [number, number, number, number];
  readonly x: readonly [number, number, number, number];
}

let candidates: Stoichiometry[] | null = null;

/** All distinct charge-balanced ternary/quaternary stoichiometries (cached). */
export function neutralStoichiometries(): readonly Stoichiometry[] {
  if (candidates) return candidates;
  const seen = new Set<string>();
  const out: Stoichiometry[] = [];
  for (const t of ATOM_TOTALS) {
    for (let a = 1; a < t; a++)
      for (let b = 0; a + b < t; b++)
        for (let c = 0; a + b + c < t; c++) {
          const d = t - a - b - c;
          if (a + 5 * b + 4 * c !== 2 * d) continue;
          if (b === 0 && c === 0) continue; // Li2S itself (binary)
          const x = normalize([a, b, c, d]) as [number, number, number, number];
          const key = x.map((v) => v.toFixed(9)).join();
          if (seen.has(key)) continue;
          seen.add(key);
          out.push({ counts: [a, b, c, d], x });
        }
  }
  candidates = out;
  return out;
}

const formulaOf = (k: readonly number[]): string =>
  ["Li", "P", "Ge", "S"].map((e, i) => (k[i]! > 0 ? `${e}${k[i]}` : "")).join("");

const uniform = (rng: Rng, lo: number, hi: number) => lo + (hi - lo) * rng.next();

/** Draw one candidate system for (seed, attempt). Validation is the caller's job. */
export function drawRandomPhases(seed: number, attempt: number): PhaseDef[] {
  const rng = createRng(hash32(0x5ec6a11d, seed, attempt));
  const gLi2S = -0.8 + uniform(rng, -0.05, 0.05);
  const gP2S5 = -0.55 + uniform(rng, -0.05, 0.05);
  const gGeS2 = -0.65 + uniform(rng, -0.05, 0.05);
  const phases: PhaseDef[] = [
    { id: "Li", formula: "Li", g: 0, logSigma: -10, volume: 1 },
    { id: "P", formula: "P", g: 0, logSigma: -10, volume: 1 },
    { id: "Ge", formula: "Ge", g: 0, logSigma: -10, volume: 1 },
    { id: "S", formula: "S", g: 0, logSigma: -10, volume: 1 },
    { id: "li2s", formula: "Li2S", g: gLi2S, logSigma: -9, volume: 1 },
    { id: "p2s5", formula: "P2S5", g: gP2S5, logSigma: -10, volume: 1 },
    { id: "ges2", formula: "GeS2", g: gGeS2, logSigma: -10, volume: 1 },
  ];
  const pool = neutralStoichiometries();
  const count = 5 + rng.int(5);
  const chosen: Stoichiometry[] = [];
  for (let tries = 0; chosen.length < count && tries < 500; tries++) {
    const c = pool[rng.int(pool.length)]!;
    const far = chosen.every((o) => {
      let d2 = 0;
      for (let e = 0; e < 4; e++) d2 += (o.x[e] - c.x[e]) ** 2;
      return Math.sqrt(d2) >= MIN_SEPARATION;
    });
    if (far) chosen.push(c);
  }
  chosen.forEach((c, i) => {
    // Lever rule on the Li2S–P2S5–GeS2 plane: x_Li = 2/3 l1, x_P = 2/7 l2, x_Ge = 1/3 l3.
    const gRef = 1.5 * c.x[0] * gLi2S + 3.5 * c.x[1] * gP2S5 + 3 * c.x[2] * gGeS2;
    const g = gRef - uniform(rng, -0.02, 0.12);
    const conductor = rng.next() < 0.3;
    const logSigma = conductor ? uniform(rng, -3.2, -1.8) : uniform(rng, -7, -3.5);
    const volume = Math.exp(uniform(rng, Math.log(0.6), Math.log(2)));
    phases.push({
      id: `x${i + 1}`,
      formula: formulaOf(c.counts),
      g: Math.round(g * 1e6) / 1e6,
      logSigma: Math.round(logSigma * 1e4) / 1e4,
      volume: Math.round(volume * 1e4) / 1e4,
      synthetic: true,
    });
  });
  return phases;
}

/**
 * Synthetic entropies for a thermal instance (S8): each generated compound
 * gets s ~ U(-0.02, 0.07) meV/(atom K), from its own random stream so the
 * compound draw itself is the same as in S6. Positive s favours a compound at
 * high temperature, so stability windows differ between compounds.
 */
export function drawEntropies(
  phases: readonly PhaseDef[],
  seed: number,
  attempt: number,
): PhaseDef[] {
  const rng = createRng(hash32(0x7e3a5011, seed, attempt));
  return phases.map((p) =>
    p.synthetic ? { ...p, s: Math.round(uniform(rng, -0.02, 0.07) * 1e4) / 1e4 } : p,
  );
}
