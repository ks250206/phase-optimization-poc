import { normalize, parseFormula, type Composition } from "../domain/composition";

/** A stoichiometric (line) phase. All numeric values are synthetic. */
export interface PhaseDef {
  readonly id: string;
  readonly formula: string;
  /** Free energy per atom (eV/atom), synthetic. */
  readonly g: number;
  /** log10 of synthetic Li-ion conductivity (S/cm). */
  readonly logSigma: number;
  /** Relative atomic volume (per atom), synthetic. */
  readonly volume: number;
  /**
   * Synthetic entropy relative to the elements (meV per atom per K). G(T) =
   * g - (T - T_REF) s / 1000; 0 when omitted. Only temperature-dependent views
   * and scenarios use it.
   */
  readonly s?: number;
  /** Marks phases invented for a scenario (not inspired by a known compound). */
  readonly synthetic?: boolean;
}

export interface Phase extends PhaseDef {
  readonly counts: readonly [number, number, number, number];
  readonly composition: Composition;
}

export function buildPhase(def: PhaseDef): Phase {
  const counts = parseFormula(def.formula);
  return { ...def, counts, composition: normalize(counts) };
}

export function buildPhases(defs: readonly PhaseDef[]): Phase[] {
  const ids = new Set<string>();
  for (const d of defs) {
    if (ids.has(d.id)) throw new Error(`Duplicate phase id ${d.id}`);
    ids.add(d.id);
  }
  return defs.map(buildPhase);
}

/** Initial phase library from DESIGN.md §4.2 (all values synthetic). */
export const BASE_PHASES: readonly PhaseDef[] = [
  { id: "Li", formula: "Li", g: 0, logSigma: -10, volume: 1 },
  { id: "P", formula: "P", g: 0, logSigma: -10, volume: 1 },
  { id: "Ge", formula: "Ge", g: 0, logSigma: -10, volume: 1 },
  { id: "S", formula: "S", g: 0, logSigma: -10, volume: 1 },
  { id: "li2s", formula: "Li2S", g: -0.8, logSigma: -9, volume: 1 },
  { id: "p2s5", formula: "P2S5", g: -0.55, logSigma: -10, volume: 1 },
  { id: "ges2", formula: "GeS2", g: -0.65, logSigma: -10, volume: 1 },
  { id: "li3ps4", formula: "Li3PS4", g: -0.9, logSigma: -3.8, volume: 1 },
  { id: "li4ges4", formula: "Li4GeS4", g: -0.88, logSigma: -4.0, volume: 1 },
  { id: "li7ps6", formula: "Li7PS6", g: -0.93, logSigma: -3.2, volume: 1 },
  { id: "li4p2s7", formula: "Li4P2S7", g: -0.82, logSigma: -5.0, volume: 1 },
  { id: "li2ges3", formula: "Li2GeS3", g: -0.86, logSigma: -4.5, volume: 1 },
  { id: "lgps", formula: "Li10GeP2S12", g: -1.0, logSigma: -2.2, volume: 1 },
];
