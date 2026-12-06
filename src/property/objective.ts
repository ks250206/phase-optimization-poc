import { hash32, createRng } from "../domain/rng";
import type { Composition } from "../domain/composition";
import { computeLowerHull, locateFacet, type LowerHull } from "../thermodynamics/hull";
import { buildPhases, type Phase, type PhaseDef } from "../thermodynamics/phase";
import {
  glassLogSigma,
  liquidAboveReference,
  solidGibbs,
  T_REF,
  ThermalSystem,
  type ThermalEquilibrium,
} from "../thermodynamics/thermal";
import { drawRandomPhases, drawEntropies } from "./generator";
import type { ScenarioDef } from "./scenarios";

/**
 * The truth model ("oracle internals"). Optimizers never receive this object:
 * the evaluation broker calls it and hands back only observations.
 */
export interface TruthModel {
  readonly scenario: ScenarioDef;
  /** Solid lower hull at the reference temperature (null for the smooth control). */
  readonly hull: LowerHull | null;
  /**
   * Temperature-dependent solver (solids + liquid). Thermal scenarios evaluate
   * with it; for the others it only drives temperature sections (the oracle
   * stays the fixed-T solid hull, which it reproduces at T_REF).
   */
  readonly thermal: ThermalSystem | null;
  /** Hash of the fixture used for manifests. */
  readonly fixtureHash: string;
  /**
   * Deterministic true objective f(x, T) (log10 S/cm, synthetic). The
   * temperature (K) is used by thermal scenarios only (default T_REF).
   */
  evaluate(x: ArrayLike<number>, temperature?: number): number;
}

export interface MixDetails {
  readonly logSigmaMix: number;
  readonly penalty: number;
  readonly bonus: number;
  readonly value: number;
}

/** Stable fixture hash (FNV-style over a canonical JSON string). */
export function fixtureHash(value: unknown): string {
  const s = JSON.stringify(value);
  let h1 = 0x811c9dc5;
  let h2 = 0x01000193;
  for (let i = 0; i < s.length; i++) {
    const c = s.charCodeAt(i);
    h1 = Math.imul(h1 ^ c, 0x01000193) >>> 0;
    h2 = Math.imul(h2 ^ c, 0x5bd1e995) >>> 0;
  }
  return h1.toString(16).padStart(8, "0") + h2.toString(16).padStart(8, "0");
}

/**
 * Scenario generator: seed 0 returns the fixture unchanged; other seeds
 * perturb compound energies (±0.02 eV/atom) and log10 sigma (sd 0.15) of
 * non-elemental phases. Variants with a degenerate or non-covering hull are
 * rejected with a reason (never selected by optimizer performance).
 */
export function scenarioVariant(
  def: ScenarioDef,
  scenarioSeed: number,
): { ok: true; scenario: ScenarioDef } | { ok: false; reason: string } {
  if (def.generator === "random-phases") return randomInstance(def, scenarioSeed);
  if (scenarioSeed === 0) return { ok: true, scenario: def };
  const rng = createRng(hash32(0x5ce7a710, scenarioSeed));
  const phases: PhaseDef[] = def.phases.map((p) => {
    const elemental = p.formula.match(/[A-Z]/g)!.length === 1;
    const dg = (rng.next() * 2 - 1) * 0.02;
    const ds = rng.normal() * 0.15;
    if (elemental) return p;
    return { ...p, g: p.g + dg, logSigma: p.logSigma + ds };
  });
  const scenario: ScenarioDef = {
    ...def,
    phases,
    smooth: def.smooth
      ? {
          ...def.smooth,
          center: perturbCenter(def.smooth.center, rng.next(), rng.next(), rng.next()),
        }
      : null,
  };
  if (scenario.kind === "phase") {
    const hull = computeLowerHull(buildPhases(phases));
    if (hull.degenerate) return { ok: false, reason: "degenerate lower facet" };
    if (Math.abs(hull.coverage - 1) > 1e-8)
      return { ok: false, reason: "hull does not cover the simplex" };
  }
  return { ok: true, scenario };
}

/**
 * The first `count` accepted instance seeds at or after `start` (rejected
 * variants are skipped deterministically, never by optimizer performance).
 */
export function instanceSeeds(def: ScenarioDef, start: number, count: number): number[] {
  const out: number[] = [];
  for (let s = Math.max(0, start); out.length < count && s < start + 20 * count + 100; s++)
    if (scenarioVariant(def, s).ok) out.push(s);
  return out;
}

const GENERATOR_ATTEMPTS = 50;

/**
 * S6 instance: draw compound sets for (seed, attempt = 0, 1, ...) and keep the
 * first that passes the structural checks — non-degenerate hull covering the
 * simplex, at least two stable generated compounds, and at least one stable
 * compound with log10 sigma >= -4 (so the landscape has a real peak). The
 * checks never look at optimizer performance.
 */
function randomInstance(
  def: ScenarioDef,
  seed: number,
): { ok: true; scenario: ScenarioDef } | { ok: false; reason: string } {
  let last = "no attempt";
  for (let attempt = 0; attempt < GENERATOR_ATTEMPTS; attempt++) {
    const drawn = drawRandomPhases(seed, attempt);
    const phases = def.thermal ? drawEntropies(drawn, seed, attempt) : drawn;
    const hull = computeLowerHull(buildPhases(phases));
    if (hull.degenerate) {
      last = "degenerate lower facet";
      continue;
    }
    if (Math.abs(hull.coverage - 1) > 1e-8) {
      last = "hull does not cover the simplex";
      continue;
    }
    // Thermal instances: stability anywhere on the temperature axis counts.
    const built = buildPhases(phases);
    const temps = def.thermal
      ? [
          def.thermal.temperature.min,
          (def.thermal.temperature.min + def.thermal.temperature.max) / 2,
          def.thermal.temperature.max,
        ]
      : [T_REF];
    const stableIds = new Set<string>();
    for (const t of temps) {
      const h =
        t === T_REF ? hull : computeLowerHull(built.map((p) => ({ ...p, g: solidGibbs(p, t) })));
      for (const i of h.stable) stableIds.add(h.phases[i]!.id);
    }
    const stable = built.filter((p) => p.synthetic && stableIds.has(p.id));
    if (stable.length < 2) {
      last = "fewer than two stable generated compounds";
      continue;
    }
    if (!stable.some((p) => p.logSigma >= -4)) {
      last = "no stable conducting compound";
      continue;
    }
    return { ok: true, scenario: { ...def, phases } };
  }
  return { ok: false, reason: `generator: ${last} after ${GENERATOR_ATTEMPTS} attempts` };
}

function perturbCenter(c: Composition, a: number, b: number, d: number): Composition {
  const v = [c[0] + (a - 0.5) * 0.08, c[1] + (b - 0.5) * 0.04, c[2] + (d - 0.5) * 0.04];
  const s = 1 - v[0]! - v[1]! - v[2]!;
  return [v[0]!, v[1]!, v[2]!, s];
}

export function createTruthModel(scenario: ScenarioDef): TruthModel {
  const hash = fixtureHash({
    id: scenario.id,
    phases: scenario.phases,
    beta: scenario.beta,
    interfaces: scenario.interfaces,
    smooth: scenario.smooth,
    floor: scenario.logSigmaFloor,
    ...(scenario.thermal ? { thermal: scenario.thermal } : {}),
  });
  if (scenario.kind === "smooth") {
    const sm = scenario.smooth!;
    return {
      scenario,
      hull: null,
      thermal: null,
      fixtureHash: hash,
      evaluate(x) {
        let d2 = 0;
        for (let e = 0; e < 4; e++) {
          const d = x[e]! - sm.center[e]!;
          d2 += d * d;
        }
        return Math.max(scenario.logSigmaFloor, sm.peak - sm.curvature * d2);
      },
    };
  }
  const phases = buildPhases(scenario.phases);
  const hull = computeLowerHull(phases);
  if (hull.degenerate) throw new Error(`Scenario ${scenario.id}: degenerate hull`);
  const logSigma = phases.map((p) => Math.max(scenario.logSigmaFloor, p.logSigma));
  const volume = phases.map((p) => p.volume);
  const bonusPairs = scenario.interfaces.map((ib) => ({
    a: phases.findIndex((p) => p.id === ib.a),
    b: phases.findIndex((p) => p.id === ib.b),
    gamma: ib.gamma,
  }));
  const thermal = new ThermalSystem(phases, liquidAboveReference(phases, scenario.thermal?.liquid));
  const lambda = new Float64Array(4);
  const phi = new Float64Array(4);
  const fixedT = (x: ArrayLike<number>) => {
    const fi = locateFacet(hull, x, lambda);
    if (fi < 0)
      throw new Error(`Composition outside hull: ${Array.from(x as ArrayLike<number>).join(",")}`);
    return mixObjective(
      scenario,
      hull.facets[fi]!.phases,
      lambda,
      logSigma,
      volume,
      bonusPairs,
      phi,
    ).value;
  };
  return {
    scenario,
    hull,
    thermal,
    fixtureHash: hash,
    evaluate: scenario.thermal
      ? (x, temperature = T_REF) =>
          thermalObjective(scenario, phases, thermal.solve(x, temperature)).value
      : fixedT,
  };
}

/** Phase list of a thermal equilibrium as mixing items (liquid = quenched glass). */
export function thermalItems(
  scenario: ScenarioDef,
  phases: readonly Phase[],
  eq: ThermalEquilibrium,
  glass = scenario.thermal?.liquid.glass,
): { id: string; atomic: number; logSigma: number; volume: number }[] {
  const g = glass ?? { a: -7.6, b: 9, min: -10, max: -3.6, volume: 1.2 };
  return eq.phases.map((p) =>
    p.kind === "solid"
      ? {
          id: p.id,
          atomic: p.atomic,
          logSigma: Math.max(scenario.logSigmaFloor, phases[p.index]!.logSigma),
          volume: phases[p.index]!.volume,
        }
      : {
          id: "L",
          atomic: p.atomic,
          logSigma: Math.max(scenario.logSigmaFloor, glassLogSigma(g, p.composition)),
          volume: g.volume,
        },
  );
}

/**
 * Conductivity proxy of a quenched assemblage: the same volume-fraction
 * log-mixing, interface penalty and bonuses as the fixed-T model, with each
 * liquid counted as one glass phase.
 */
export function thermalObjective(
  scenario: ScenarioDef,
  phases: readonly Phase[],
  eq: ThermalEquilibrium,
): MixDetails {
  const items = thermalItems(scenario, phases, eq);
  let vs = 0;
  for (const it of items) vs += it.atomic * it.volume;
  let mix = 0;
  let sq = 0;
  const phiOf = new Map<string, number>();
  for (const it of items) {
    const phi = (it.atomic * it.volume) / vs;
    mix += phi * it.logSigma;
    sq += phi * phi;
    phiOf.set(it.id, (phiOf.get(it.id) ?? 0) + phi);
  }
  const penalty = scenario.beta * (1 - sq);
  let bonus = 0;
  for (const ib of scenario.interfaces) {
    const a = phiOf.get(ib.a);
    const b = phiOf.get(ib.b);
    if (a !== undefined && b !== undefined) bonus += ib.gamma * a * b;
  }
  return { logSigmaMix: mix, penalty, bonus, value: mix - penalty + bonus };
}

export function mixObjective(
  scenario: ScenarioDef,
  facetPhases: readonly number[],
  lambda: ArrayLike<number>,
  logSigma: readonly number[],
  volume: readonly number[],
  bonusPairs: readonly { a: number; b: number; gamma: number }[],
  phi = new Float64Array(4),
): MixDetails {
  let vs = 0;
  for (let k = 0; k < 4; k++) vs += lambda[k]! * volume[facetPhases[k]!]!;
  let mix = 0;
  let sq = 0;
  for (let k = 0; k < 4; k++) {
    phi[k] = (lambda[k]! * volume[facetPhases[k]!]!) / vs;
    mix += phi[k]! * logSigma[facetPhases[k]!]!;
    sq += phi[k]! * phi[k]!;
  }
  const penalty = scenario.beta * (1 - sq);
  let bonus = 0;
  for (const bp of bonusPairs) {
    const ia = facetPhases.indexOf(bp.a);
    const ib = facetPhases.indexOf(bp.b);
    if (ia >= 0 && ib >= 0) bonus += bp.gamma * phi[ia]! * phi[ib]!;
  }
  return { logSigmaMix: mix, penalty, bonus, value: mix - penalty + bonus };
}

/** Detailed objective breakdown for the inspector (display only). */
export function objectiveDetails(
  model: TruthModel,
  x: Composition,
  temperature?: number,
): MixDetails | null {
  const sc = model.scenario;
  if (!model.hull) {
    const v = model.evaluate(x);
    return { logSigmaMix: v, penalty: 0, bonus: 0, value: v };
  }
  if (sc.thermal && model.thermal)
    return thermalObjective(sc, model.thermal.phases, model.thermal.solve(x, temperature ?? T_REF));
  const hull = model.hull;
  const lambda = new Float64Array(4);
  const fi = locateFacet(hull, x, lambda);
  if (fi < 0) return null;
  const phases = hull.phases;
  return mixObjective(
    sc,
    hull.facets[fi]!.phases,
    lambda,
    phases.map((p) => Math.max(sc.logSigmaFloor, p.logSigma)),
    phases.map((p) => p.volume),
    sc.interfaces.map((ib) => ({
      a: phases.findIndex((p) => p.id === ib.a),
      b: phases.findIndex((p) => p.id === ib.b),
      gamma: ib.gamma,
    })),
  );
}
