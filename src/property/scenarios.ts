import type { Composition } from "../domain/composition";
import type { DomainSpec, TemperatureAxis } from "../domain/searchDomain";
import { BASE_PHASES, type PhaseDef } from "../thermodynamics/phase";
import { DEFAULT_LIQUID, type LiquidModel } from "../thermodynamics/thermal";

export type ScenarioId = "S0" | "S1" | "S2" | "S3" | "S4" | "S5" | "S6" | "S7" | "S8";

/**
 * Temperature as a search variable: the experiment is a synthesis at
 * temperature T followed by a quench, so the assemblage stable at T (solids,
 * and liquid that becomes glass) sets the conductivity proxy.
 */
export interface ThermalScenario {
  readonly liquid: LiquidModel;
  /** Default synthesis-temperature axis of the search domain. */
  readonly temperature: TemperatureAxis;
}

export interface InterfaceBonus {
  readonly a: string;
  readonly b: string;
  /** Synthetic bonus gamma * phi_a * phi_b (log10 S/cm). */
  readonly gamma: number;
}

export interface NoiseModel {
  /** Std. dev. of Gaussian observation noise on log10 sigma. */
  readonly sd: number;
  /** Probability that an experiment fails (no value; still consumes budget). */
  readonly failureRate: number;
}

export interface SmoothModel {
  readonly center: Composition;
  readonly peak: number;
  readonly curvature: number;
}

export interface ScenarioDef {
  readonly id: ScenarioId;
  readonly name: string;
  readonly description: string;
  readonly kind: "phase" | "smooth";
  readonly phases: readonly PhaseDef[];
  /** Interface penalty beta (log10 units). */
  readonly beta: number;
  readonly interfaces: readonly InterfaceBonus[];
  readonly smooth: SmoothModel | null;
  readonly noise: NoiseModel | null;
  /** Default search domain for this scenario. */
  readonly domain: Omit<DomainSpec, "resolution">;
  /** Floor on log10 sigma to avoid log(0). */
  readonly logSigmaFloor: number;
  /** Default lattice resolution N for this scenario. */
  readonly defaultResolution: number;
  /** Phase-derived (S1–S6) vs. analytic control (S0). */
  readonly phaseDerived: boolean;
  /**
   * "random-phases": the compound set itself is generated from the scenario
   * seed (S6); `phases` then only holds the elemental/binary frame for display
   * before an instance is built.
   */
  readonly generator?: "random-phases";
  /** Present for temperature-dependent scenarios (S7, S8). */
  readonly thermal?: ThermalScenario;
}

const S2_PHASES: PhaseDef[] = [
  ...BASE_PHASES,
  // A broad, distant, slightly worse high-conductivity decoy (20-atom formula so
  // that it is exactly representable on N = 100 / 200 / 400 lattices). Its
  // larger relative volume dominates mixtures and flattens the landscape around
  // LGPS, leaving LGPS as an isolated peak with little gradient towards it.
  { id: "x-lpgs", formula: "Li5PGe3S11", g: -0.94, logSigma: -2.45, volume: 1.5, synthetic: true },
];

// S4: a sharper variant for the sparse charge-neutral section. LGPS is barely
// stable with a small relative volume (narrow basin) and the decoy is more
// voluminous, so the bounded section keeps a deceptive landscape.
const S4_PHASES: PhaseDef[] = [
  ...BASE_PHASES.map((p) => (p.id === "lgps" ? { ...p, g: -0.958, volume: 0.6 } : p)),
  { id: "x-lpgs", formula: "Li5PGe3S11", g: -0.94, logSigma: -2.45, volume: 2.5, synthetic: true },
];

// S7: an entropy-stabilised LGPS-type phase. At the reference temperature it
// lies 14 meV/atom above the Li3PS4–Li4GeS4 tie line; its larger synthetic
// entropy makes it stable from about 650 K until the liquid takes over, so
// the optimum needs both the right composition and the right synthesis
// temperature. Li7PS6 decomposes into Li2S + Li3PS4 below about 550 K.
const S7_PHASES: PhaseDef[] = BASE_PHASES.map((p) => {
  switch (p.id) {
    case "lgps":
      return { ...p, g: -0.8785, s: 0.05 };
    case "li7ps6":
      return { ...p, g: -0.905, s: 0.04 };
    case "li4p2s7":
      return { ...p, s: 0.02 };
    case "li2ges3":
      return { ...p, s: 0.015 };
    default:
      return p;
  }
});

const THERMAL_AXIS: TemperatureAxis = { min: 400, max: 1200, levels: 17 };

export const SCENARIOS: Readonly<Record<ScenarioId, ScenarioDef>> = {
  S0: {
    id: "S0",
    name: "S0 · Smooth control",
    description:
      "Analytic unimodal function on the simplex (not phase-derived). Sanity check for solvers and optimizers.",
    kind: "smooth",
    phases: BASE_PHASES,
    beta: 0,
    interfaces: [],
    smooth: { center: [0.36, 0.1, 0.06, 0.48], peak: -2.0, curvature: 9 },
    noise: null,
    domain: { kind: "full", bounds: null },
    logSigmaFloor: -12,
    defaultResolution: 100,
    phaseDerived: false,
  },
  S1: {
    id: "S1",
    name: "S1 · Phase competition",
    description:
      "Equilibrium phase assemblage from the synthetic lower hull; volume-fraction log-mixing with interface penalty beta=0.5.",
    kind: "phase",
    phases: BASE_PHASES,
    beta: 0.5,
    interfaces: [],
    smooth: null,
    noise: null,
    domain: { kind: "full", bounds: null },
    logSigmaFloor: -12,
    defaultResolution: 100,
    phaseDerived: true,
  },
  S2: {
    id: "S2",
    name: "S2 · Narrow basin",
    description:
      "A synthetic, voluminous Li5PGe3S11 decoy gives a broad, slightly worse plateau (regret 0.25) that surrounds an isolated LGPS optimum with little gradient towards it.",
    kind: "phase",
    phases: S2_PHASES,
    beta: 0.5,
    interfaces: [],
    smooth: null,
    noise: null,
    domain: { kind: "full", bounds: null },
    logSigmaFloor: -12,
    defaultResolution: 100,
    phaseDerived: true,
  },
  S3: {
    id: "S3",
    name: "S3 · Interface-assisted proxy",
    description:
      "S1 plus a synthetic interface bonus gamma·phi_a·phi_b between LGPS and Li7PS6, creating an optimum inside a mixed-phase region.",
    kind: "phase",
    phases: BASE_PHASES,
    beta: 0.5,
    interfaces: [{ a: "lgps", b: "li7ps6", gamma: 4 }],
    smooth: null,
    noise: null,
    domain: { kind: "full", bounds: null },
    logSigmaFloor: -12,
    defaultResolution: 100,
    phaseDerived: true,
  },
  S4: {
    id: "S4",
    name: "S4 · Charge-neutral and bounded",
    description:
      "Narrow-basin landscape (LGPS barely stable, small volume; voluminous Li5PGe3S11 decoy) restricted to the Li(+1)/P(+5)/Ge(+4)/S(−2) charge-neutral section with 0.25 ≤ x_Li ≤ 0.60.",
    kind: "phase",
    phases: S4_PHASES,
    beta: 0.5,
    interfaces: [],
    smooth: null,
    noise: null,
    domain: {
      kind: "charge-neutral",
      bounds: { min: [0.25, 0, 0, 0], max: [0.6, 1, 1, 1] },
    },
    logSigmaFloor: -12,
    defaultResolution: 400,
    phaseDerived: true,
  },
  S5: {
    id: "S5",
    name: "S5 · Noisy experiments",
    description:
      "S1 truth with seeded Gaussian observation noise (sd 0.15 log10 S/cm) and 5% failed experiments that still consume budget.",
    kind: "phase",
    phases: BASE_PHASES,
    beta: 0.5,
    interfaces: [],
    smooth: null,
    noise: { sd: 0.15, failureRate: 0.05 },
    domain: { kind: "full", bounds: null },
    logSigmaFloor: -12,
    defaultResolution: 100,
    phaseDerived: true,
  },
  S6: {
    id: "S6",
    name: "S6 · Random phase system",
    description:
      "Each scenario seed generates a different synthetic compound set (5–9 charge-balanced line compounds with random stoichiometry, energy, conductivity and volume), so the optimum moves between instances. Use 'instance per run' to average over many problems.",
    kind: "phase",
    phases: BASE_PHASES.filter((p) =>
      ["Li", "P", "Ge", "S", "li2s", "p2s5", "ges2"].includes(p.id),
    ),
    beta: 0.5,
    interfaces: [],
    smooth: null,
    noise: null,
    domain: { kind: "full", bounds: null },
    logSigmaFloor: -12,
    defaultResolution: 100,
    phaseDerived: true,
    generator: "random-phases",
  },
  S7: {
    id: "S7",
    name: "S7 · Synthesis temperature",
    description:
      "Temperature is a search variable (400–1200 K). An entropy-stabilised LGPS-type phase is stable only inside a temperature window; above it the melt quenches to a modest glass. Charge-neutral section × 17 temperature levels.",
    kind: "phase",
    phases: S7_PHASES,
    beta: 0.5,
    interfaces: [],
    smooth: null,
    noise: null,
    domain: { kind: "charge-neutral", bounds: null },
    logSigmaFloor: -12,
    defaultResolution: 200,
    phaseDerived: true,
    thermal: { liquid: DEFAULT_LIQUID, temperature: THERMAL_AXIS },
  },
  S8: {
    id: "S8",
    name: "S8 · Random thermal system",
    description:
      "S6-style random compound sets with random synthetic entropies, a liquid and temperature as a search variable: every instance has its own stability windows and liquidus.",
    kind: "phase",
    phases: BASE_PHASES.filter((p) =>
      ["Li", "P", "Ge", "S", "li2s", "p2s5", "ges2"].includes(p.id),
    ),
    beta: 0.5,
    interfaces: [],
    smooth: null,
    noise: null,
    domain: { kind: "charge-neutral", bounds: null },
    logSigmaFloor: -12,
    defaultResolution: 200,
    phaseDerived: true,
    generator: "random-phases",
    thermal: { liquid: DEFAULT_LIQUID, temperature: THERMAL_AXIS },
  },
};

export const SCENARIO_IDS = Object.keys(SCENARIOS) as ScenarioId[];
