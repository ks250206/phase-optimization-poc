import type { Composition } from "../domain/composition";
import type { DomainSpec } from "../domain/searchDomain";
import { BASE_PHASES, type PhaseDef } from "../thermodynamics/phase";

export type ScenarioId = "S0" | "S1" | "S2" | "S3" | "S4" | "S5";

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
  /** Phase-derived (S1–S5) vs. analytic control (S0). */
  readonly phaseDerived: boolean;
}

const S2_PHASES: PhaseDef[] = [
  ...BASE_PHASES.map((p) => {
    // Narrow basin: LGPS barely stable (small coexistence region) ...
    if (p.id === "lgps") return { ...p, g: -0.958, volume: 0.6 };
    return p;
  }),
  // ... and a broad, distant, slightly worse high-conductivity candidate
  // (20-atom formula so that it is exactly representable on N = 100 / 200 / 400 lattices).
  { id: "x-lpgs", formula: "Li5PGe3S11", g: -0.94, logSigma: -2.45, volume: 2.5, synthetic: true },
];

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
      "LGPS made barely stable with a small relative volume (narrow basin) while a synthetic, voluminous Li5PGe3S11 phase gives a broad, distant, slightly worse basin.",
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
      "S2 landscape restricted to the Li(+1)/P(+5)/Ge(+4)/S(−2) charge-neutral section with 0.25 ≤ x_Li ≤ 0.60.",
    kind: "phase",
    phases: S2_PHASES,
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
};

export const SCENARIO_IDS = Object.keys(SCENARIOS) as ScenarioId[];
